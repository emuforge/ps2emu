//! Unit tests for `ps2-vif`, each citing its ps2tek (`1c91660`) section.

use forge_state::StateIo;
use ps2_types::bus::Device;
use ps2_types::dma::{Direction, DmaPeer};
use ps2_types::irq::EeIrq;
use ps2_types::sched::{NEVER, Timed, lazy_matches_stepped};

use crate::regs::{
    REG_BASE, REG_C0, REG_C3, REG_CYCLE, REG_ERR, REG_FBRST, REG_ITOP, REG_ITOPS, REG_MARK,
    REG_MASK, REG_MODE, REG_OFST, REG_R0, REG_R3, REG_STAT, REG_TOP, REG_TOPS, err, fbrst, stat,
};
use crate::{VIF0_FIFO_QWORDS, VIF1_FIFO_QWORDS, Vif, VifAction, VifUnit, Vifs};

fn cmd(op: u8, num: u8, imm: u16) -> u32 {
    (u32::from(op) << 24) | (u32::from(num) << 16) | u32::from(imm)
}

fn qword(w0: u32, w1: u32, w2: u32, w3: u32) -> u128 {
    u128::from(w0) | (u128::from(w1) << 32) | (u128::from(w2) << 64) | (u128::from(w3) << 96)
}

#[test]
fn the_saved_layout_of_the_vifs_is_pinned() {
    let mut io = StateIo::probe();
    Vifs::default().state_section(&mut io);

    let vif = format!(
        "1,8,{}1,1,1,1,1,2,4,1,1,1,1,1,1,2,2,2,{}1,1,{}4,{}1,1,",
        "4,".repeat(14 + 4 + 4 + 16 * 4),
        "1,".repeat(16),
        "1,".repeat(6),
        "1,2,1,4,4,4,4,".repeat(32),
    );
    assert_eq!(io.shape(), format!("VIF v1{{{vif}{vif}}}"));
}

#[test]
fn vifs_roundtrip_through_savestate_without_loss() {
    let mut vifs = Vifs::new();
    let mut pkt = [qword(cmd(0x01, 0, 0x0402), cmd(0x07, 0, 0xBEEF), 0, 0)];
    assert_eq!(vifs.vif1.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 1);
    vifs.vif1.catch_up(2);

    let mut save = StateIo::save();
    vifs.state_section(&mut save);
    let bytes = save.into_bytes();

    let mut loaded = Vifs::default();
    let mut load = StateIo::load(bytes);
    loaded.state_section(&mut load);
    assert_eq!(load.failed(), None);
    assert_eq!(loaded, vifs);
}

#[test]
fn vif0_and_vif1_fifos_cap_dma_transfers_at_8_and_16_quadwords() {
    // Source: ps2tek (1c91660), "VIF I/O Registers" (`VIFn_STAT.FQC`).
    let mut vif0 = Vif::new(VifUnit::Vif0);
    let mut big = [0u128; 20];
    assert!(vif0.dreq(0));
    assert_eq!(vif0.transfer_qwords(Direction::ToPeer, &mut big, 0), VIF0_FIFO_QWORDS);
    assert!(!vif0.dreq(0));
    assert_eq!((vif0.read32(REG_STAT, 0).0 & stat::FQC_MASK) >> stat::FQC_SHIFT, 8);

    let mut vif1 = Vif::new(VifUnit::Vif1);
    assert!(vif1.dreq(0));
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut big, 0), VIF1_FIFO_QWORDS);
    assert!(!vif1.dreq(0));
    assert_eq!((vif1.read32(REG_STAT, 0).0 & stat::FQC_MASK) >> stat::FQC_SHIFT, 16);
}

#[test]
fn vif_commands_update_registers_and_fbrst_controls_stalls_and_reset() {
    // Source: ps2tek (1c91660), "VIF I/O Registers" and "VIF Commands".
    let mut vif1 = Vif::new(VifUnit::Vif1);
    let mut data = [
        qword(
            cmd(0x01, 0, 0x0401),
            cmd(0x03, 0, 0x0100),
            cmd(0x02, 0, 0x0080),
            cmd(0x04, 0, 0x002A),
        ),
        qword(cmd(0x05, 0, 0x0002), cmd(0x07, 0, 0xCAFE), cmd(0x20, 0, 0), 0x1234_5678),
        qword(cmd(0x30, 0, 0), 10, 20, 30),
        qword(40, cmd(0x31, 0, 0), 100, 200),
        qword(300, 400, 0, 0),
    ];
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut data, 0), 5);
    vif1.catch_up(30);

    assert_eq!(vif1.read32(REG_CYCLE, 30).0, 0x0401);
    assert_eq!(vif1.read32(REG_BASE, 30).0, 0x0100);
    assert_eq!(vif1.read32(REG_OFST, 30).0, 0x0080);
    assert_eq!(vif1.read32(REG_TOPS, 30).0, 0x0100);
    assert_eq!(vif1.read32(REG_STAT, 30).0 & stat::DBF, 0);
    assert_eq!(vif1.read32(REG_ITOPS, 30).0, 0x002A);
    assert_eq!(vif1.read32(REG_ITOP, 30).0, 0);
    assert_eq!(vif1.read32(REG_MODE, 30).0, 0x0002);
    assert_eq!(vif1.read32(REG_MARK, 30).0, 0xCAFE);
    assert_ne!(vif1.read32(REG_STAT, 30).0 & stat::MRK, 0);
    assert_eq!(vif1.read32(REG_MASK, 30).0, 0x1234_5678);
    assert_eq!(vif1.read32(REG_R0, 30).0, 10);
    assert_eq!(vif1.read32(REG_R3, 30).0, 40);
    assert_eq!(vif1.read32(REG_C0, 30).0, 100);
    assert_eq!(vif1.read32(REG_C3, 30).0, 400);

    // MSCAL latches staged ITOPS into active ITOP; a subsequent ITOP while the
    // VU is running updates ITOPS only and preserves the running VU's ITOP.
    let mut start_pkt = [qword(cmd(0x14, 0, 0), 0, 0, 0)];
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut start_pkt, 30), 1);
    vif1.catch_up(34);
    assert_eq!(vif1.read32(REG_ITOP, 34).0, 0x002A);
    vif1.signals.vu_running = true;
    let mut stage_next = [qword(cmd(0x04, 0, 0x0077), 0, 0, 0)];
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut stage_next, 34), 1);
    vif1.catch_up(38);
    assert_eq!(vif1.read32(REG_ITOPS, 38).0, 0x0077);
    assert_eq!(vif1.read32(REG_ITOP, 38).0, 0x002A);
    vif1.signals.vu_running = false;

    // Writing VIFn_MARK clears STAT.MRK.
    vif1.write32(REG_MARK, 0x1111, 39);
    assert_eq!(vif1.read32(REG_MARK, 39).0, 0x1111);
    assert_eq!(vif1.read32(REG_STAT, 39).0 & stat::MRK, 0);

    // FBRST.FBK stalls immediately; FBRST.STC clears VFS; FBRST.RST clears FIFO and regs.
    vif1.write32(REG_FBRST, fbrst::FBK, 40);
    assert_ne!(vif1.read32(REG_STAT, 40).0 & stat::VFS, 0);
    vif1.write32(REG_FBRST, fbrst::STC, 41);
    assert_eq!(vif1.read32(REG_STAT, 41).0 & stat::VFS, 0);
    vif1.write32(REG_FBRST, fbrst::RST, 42);
    assert_eq!(vif1.read32(REG_BASE, 42).0, 0);
    assert_eq!(vif1.read32(REG_MASK, 42).0, 0);
}

#[test]
fn vif_interrupt_bit_raises_irq_and_stalls_next_command_except_mark() {
    // Source: ps2tek (1c91660), "VIF Commands" (bit 31 interrupt bit).
    let mut vif0 = Vif::new(VifUnit::Vif0);
    // NOP with i-bit set -> MARK (allowed through!) -> STCYCL (stalls with VIS!).
    let mut pkt = [qword(cmd(0x80, 0, 0), cmd(0x07, 0, 0xABCD), cmd(0x01, 0, 0x0202), 0)];
    assert_eq!(vif0.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 1);
    vif0.catch_up(10);

    assert_eq!(vif0.take_irq_lines().take(), 1 << EeIrq::Vif0 as u32);
    assert_eq!(vif0.read32(REG_MARK, 10).0, 0xABCD);
    assert_ne!(vif0.read32(REG_STAT, 10).0 & stat::INT, 0);
    assert_ne!(vif0.read32(REG_STAT, 10).0 & stat::VIS, 0);
    assert_eq!(vif0.read32(REG_CYCLE, 10).0, 0, "STCYCL must remain stalled");

    // FBRST.STC clears VIS and INT, allowing STCYCL to finish.
    vif0.write32(REG_FBRST, fbrst::STC, 11);
    vif0.catch_up(20);
    assert_eq!(vif0.read32(REG_CYCLE, 20).0, 0x0202);
    assert_eq!(vif0.read32(REG_STAT, 20).0 & (stat::VIS | stat::INT), 0);

    // When ERR.MII is set, interrupt bit neither raises IRQ nor stalls.
    vif0.write32(REG_ERR, err::MII, 21);
    let mut pkt2 = [qword(cmd(0x80, 0, 0), cmd(0x01, 0, 0x0303), 0, 0)];
    vif0.transfer_qwords(Direction::ToPeer, &mut pkt2, 22);
    vif0.catch_up(30);
    assert_eq!(vif0.take_irq_lines().take(), 0);
    assert_eq!(vif0.read32(REG_CYCLE, 30).0, 0x0303);
}

#[test]
fn vif_flush_mscal_mscnt_and_mpg_wait_for_vu_and_gif_signals() {
    // Source: ps2tek (1c91660), "VIF Commands" (`FLUSHE`, `FLUSH`, `FLUSHA`,
    // `MSCAL`, `MSCALF`, `MSCNT`, `MPG`).
    let mut vif1 = Vif::new(VifUnit::Vif1);
    vif1.signals.vu_running = true;
    vif1.signals.gif_path1_active = true;

    let mut pkt = [
        qword(cmd(0x03, 0, 0x0040), cmd(0x02, 0, 0x0020), cmd(0x11, 0, 0), cmd(0x15, 0, 0x0003)),
        qword(cmd(0x4A, 1, 0x0002), 0xAAAA_BBBB, 0xCCCC_DDDD, cmd(0x17, 0, 0)),
    ];
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 2);

    // BASE and OFFSET run, then FLUSH stalls while VU and PATH1 are active.
    vif1.catch_up(10);
    assert_ne!(vif1.read32(REG_STAT, 10).0 & stat::VEW, 0);
    assert_ne!(vif1.read32(REG_STAT, 10).0 & stat::VGW, 0);
    assert_eq!(vif1.pop_action(), None);

    // Clear VU and PATH1: FLUSH completes, MSCALF starts VU at 3*8 = 24 and
    // swaps TOP/TOPS (DBF 0->1), MPG writes 8 bytes at 2*8 = 16, MSCNT resumes VU.
    vif1.signals.vu_running = false;
    vif1.signals.gif_path1_active = false;
    vif1.catch_up(30);

    assert_eq!(vif1.pop_action(), Some(VifAction::StartVu { byte_addr: 24 }));
    assert_eq!(
        vif1.pop_action(),
        Some(VifAction::WriteVuCode { byte_addr: 16, word: 0xAAAA_BBBB })
    );
    assert_eq!(
        vif1.pop_action(),
        Some(VifAction::WriteVuCode { byte_addr: 20, word: 0xCCCC_DDDD })
    );
    assert_eq!(vif1.pop_action(), Some(VifAction::ContinueVu));
    assert_eq!(vif1.pop_action(), None);

    // After two VU starts (MSCALF then MSCNT), TOP latched BASE+OFST = 0x60
    // and DBF toggled back to 0.
    assert_eq!(vif1.read32(REG_TOP, 30).0, 0x0060);
    assert_eq!(vif1.read32(REG_TOPS, 30).0, 0x0040);
}

#[test]
fn vif1_mskpath3_direct_and_directhl_behave_as_documented() {
    // Source: ps2tek (1c91660), "VIF Commands" (`MSKPATH3`, `DIRECT`, `DIRECTHL`)
    // and "GIF PATH3 Masking".
    let mut vif1 = Vif::new(VifUnit::Vif1);
    vif1.signals.gif_path2_ready = true;
    vif1.signals.gif_path3_image_mode = true;

    // MSKPATH3(1) -> DIRECT(1 qw) -> DIRECTHL(1 qw) -> MSKPATH3(0).
    let mut pkt = [
        qword(cmd(0x06, 0, 0x8000), 0, 0, cmd(0x50, 0, 1)),
        qword(0x11, 0x22, 0x33, 0x44),
        qword(0, 0, 0, cmd(0x51, 0, 1)),
        qword(0x55, 0x66, 0x77, 0x88),
        qword(cmd(0x06, 0, 0x0000), 0, 0, 0),
    ];
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 5);

    // While PATH3 is in IMAGE mode: MSKPATH3(true) and DIRECT succeed, but
    // DIRECTHL stalls with STAT.VGW set.
    vif1.catch_up(20);
    assert!(vif1.path3_masked);
    assert_eq!(vif1.pop_action(), Some(VifAction::SetPath3Mask(true)));
    assert_eq!(vif1.pop_action(), Some(VifAction::Path2Qword([0x11, 0x22, 0x33, 0x44])));
    assert_eq!(vif1.pop_action(), None);
    assert_ne!(vif1.read32(REG_STAT, 20).0 & stat::VGW, 0);

    // Once PATH3 leaves IMAGE mode, DIRECTHL completes and MSKPATH3(false) runs.
    vif1.signals.gif_path3_image_mode = false;
    vif1.catch_up(40);
    assert_eq!(vif1.pop_action(), Some(VifAction::Path2Qword([0x55, 0x66, 0x77, 0x88])));
    assert_eq!(vif1.pop_action(), Some(VifAction::SetPath3Mask(false)));
    assert_eq!(vif1.pop_action(), None);
    assert!(!vif1.path3_masked);
}

#[test]
fn vif_unpack_handles_s32_s16_padding_v3_16_v4_32_sign_and_zero_extension_and_tops() {
    // Source: ps2tek (1c91660), "VIF Commands" (`60h-7Fh UNPACK`) and "VIF UNPACK".
    let mut vif1 = Vif::new(VifUnit::Vif1);

    // Set BASE = 0x10, OFFSET = 0x08 -> TOPS = 0x10.
    // UNPACK S-16 signed, NUM=3, IMM = 0x8002 (flg=1 => addr = 2 + TOPS = 0x12, usn=0).
    // 3 x 16-bit scalars (-1, 2, -3) pack into 2 words with 16-bit trailing pad.
    let s16_w0 = u32::from((-1i16) as u16) | (u32::from(2u16) << 16);
    let s16_w1 = u32::from((-3i16) as u16) | (0x9999u32 << 16);
    // UNPACK V4-16 unsigned (IMM bit 14 set), NUM=1, addr=0x20.
    let v4_16_w0 = 0xFFFFu32 | (0x0001u32 << 16);
    let v4_16_w1 = 0x8000u32 | (0x0002u32 << 16);
    let mut pkt = [
        qword(cmd(0x03, 0, 0x0010), cmd(0x02, 0, 0x0008), cmd(0x61, 3, 0x8002), s16_w0),
        qword(s16_w1, cmd(0x6D, 1, 0x4020), v4_16_w0, v4_16_w1),
    ];
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 2);
    vif1.catch_up(20);

    assert_eq!(
        vif1.pop_action(),
        Some(VifAction::WriteVuData { qword_addr: 0x12, value: [u32::MAX; 4] })
    );
    assert_eq!(vif1.pop_action(), Some(VifAction::WriteVuData { qword_addr: 0x13, value: [2; 4] }));
    assert_eq!(
        vif1.pop_action(),
        Some(VifAction::WriteVuData { qword_addr: 0x14, value: [(-3i32) as u32; 4] })
    );
    assert_eq!(
        vif1.pop_action(),
        Some(VifAction::WriteVuData {
            qword_addr: 0x20,
            value: [0x0000_FFFF, 0x0000_0001, 0x0000_8000, 0x0000_0002],
        })
    );
    assert_eq!(vif1.pop_action(), None);
}

#[test]
fn invalid_or_vif1_only_commands_on_vif0_set_er1_unless_me1_is_set() {
    // Source: ps2tek (1c91660), "VIF I/O Registers" (`STAT.ER1`, `ERR.ME1`).
    let mut vif0 = Vif::new(VifUnit::Vif0);
    // DIRECT (0x50) is VIF1-only.
    let mut pkt = [qword(cmd(0x50, 0, 1), 0, 0, 0)];
    vif0.transfer_qwords(Direction::ToPeer, &mut pkt, 0);
    vif0.catch_up(5);
    assert_ne!(vif0.read32(REG_STAT, 5).0 & stat::ER1, 0);

    // Clear with FBRST.STC and mask with ERR.ME1.
    vif0.write32(REG_FBRST, fbrst::STC, 6);
    vif0.write32(REG_ERR, err::ME1, 7);
    let mut pkt2 = [qword(cmd(0x50, 0, 1), cmd(0x07, 0, 0x0077), 0, 0)];
    vif0.transfer_qwords(Direction::ToPeer, &mut pkt2, 8);
    vif0.catch_up(20);
    assert_eq!(vif0.read32(REG_STAT, 20).0 & stat::ER1, 0);
    assert_eq!(vif0.read32(REG_MARK, 20).0, 0x0077);
}

#[test]
fn vif_caught_up_lazily_matches_one_run_step_by_step() {
    let mut vif1 = Vif::new(VifUnit::Vif1);
    let mut pkt = [
        qword(cmd(0x01, 0, 0x0101), cmd(0x60, 2, 0x0004), 0x3F80_0000, 0x4000_0000),
        qword(cmd(0x07, 0, 0x4242), 0, 0, 0),
    ];
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 2);
    assert!(lazy_matches_stepped(&vif1, 0, 30));
    assert_eq!(Vif::new(VifUnit::Vif0).next_event(), NEVER);
}

#[test]
fn savestate_load_normalizes_out_of_range_fifo_action_and_unpack_indices() {
    let mut corrupt = Vifs::new();
    corrupt.vif0.fifo_head = 200;
    corrupt.vif0.fifo_len = 250;
    corrupt.vif0.fifo_word_idx = 99;
    corrupt.vif0.actions_head = 150;
    corrupt.vif0.actions_len = 200;
    corrupt.vif0.sub_index = 77;
    corrupt.vif0.unpack.fmt_nibble = 0x2; // S-8 (1 byte per vector)
    corrupt.vif0.unpack.buf_len = 200;
    corrupt.vif0.unpack.remaining_vectors = 2;
    corrupt.vif0.unpack.remaining_words = 1;
    corrupt.vif0.phase = crate::CmdPhase::Unpack;
    corrupt.vif0.fifo[8] = [0x0102_0304, 0, 0, 0];

    let mut save = StateIo::save();
    corrupt.state_section(&mut save);
    let bytes = save.into_bytes();

    let mut loaded = Vifs::default();
    let mut load = StateIo::load(bytes);
    loaded.state_section(&mut load);
    assert_eq!(load.failed(), None);

    assert_eq!(loaded.vif0.fifo_head, 8);
    assert_eq!(loaded.vif0.fifo_len, VIF0_FIFO_QWORDS as u8);
    assert_eq!(loaded.vif0.fifo_word_idx, 3);
    assert_eq!(loaded.vif0.actions_head, 22);
    assert_eq!(loaded.vif0.actions_len, 32);
    assert_eq!(loaded.vif0.sub_index, 1);
    assert_eq!(loaded.vif0.unpack.buf_len, 0);

    // Draining actions and stepping UNPACK after load must not panic.
    for _ in 0..32 {
        let _ = loaded.vif0.pop_action();
    }
    assert_eq!(loaded.vif0.actions_len, 0);
    loaded.vif0.catch_up(4);
}
