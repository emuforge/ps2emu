//! Unit tests for `ps2-vif`, each citing its ps2tek (`1c91660`) section.

use forge_state::StateIo;
use ps2_types::Cycle;
use ps2_types::bus::Device;
use ps2_types::dma::{Direction, DmaPeer};
use ps2_types::irq::EeIrq;
use ps2_types::sched::{NEVER, Timed, lazy_matches_stepped};

use crate::regs::{
    REG_BASE, REG_C0, REG_C3, REG_CODE, REG_CYCLE, REG_ERR, REG_FBRST, REG_ITOP, REG_ITOPS,
    REG_MARK, REG_MASK, REG_MODE, REG_NUM, REG_OFST, REG_R0, REG_R1, REG_R2, REG_R3, REG_STAT,
    REG_TOP, REG_TOPS, err, fbrst, stat,
};
use crate::{
    CmdPhase, VIF0_FIFO_QWORDS, VIF1_FIFO_QWORDS, Vif, VifAction, VifDirectSink, VifUnit, Vifs,
    refill_cycles,
};

fn cmd(op: u8, num: u8, imm: u16) -> u32 {
    (u32::from(op) << 24) | (u32::from(num) << 16) | u32::from(imm)
}

fn qword(w0: u32, w1: u32, w2: u32, w3: u32) -> u128 {
    u128::from(w0) | (u128::from(w1) << 32) | (u128::from(w2) << 64) | (u128::from(w3) << 96)
}

fn upper64(w2: u32, w3: u32) -> u64 {
    u64::from(w2) | (u64::from(w3) << 32)
}

#[test]
fn the_saved_layout_of_the_vifs_is_pinned() {
    let mut io = StateIo::probe();
    Vifs::default().state_section(&mut io);

    let vif = format!(
        "1,8,{}1,1,4,4,4,4,1,1,1,2,4,1,1,1,1,1,1,2,2,2,{}1,{}4,{}1,1,",
        "4,".repeat(14 + 4 + 4 + 16 * 4),
        "1,".repeat(3 + 16 + 1 + 4 + 1),
        "1,".repeat(6),
        "1,2,1,1,4,4,4,4,".repeat(32),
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
    // swaps TOP/TOPS (DBF 0->1), latching `vu_running = true` so the following
    // MPG stalls until the VU finishes.
    vif1.signals.vu_running = false;
    vif1.signals.gif_path1_active = false;
    vif1.catch_up(20);

    assert_eq!(vif1.pop_action(), Some(VifAction::StartVu { byte_addr: 24 }));
    assert_eq!(vif1.pop_action(), None);
    assert!(vif1.signals.vu_running);
    assert_ne!(vif1.read32(REG_STAT, 20).0 & stat::VEW, 0);

    // Once the VU finishes, MPG writes 8 bytes at 2*8 = 16 and MSCNT resumes VU.
    vif1.signals.vu_running = false;
    vif1.catch_up(30);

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
    assert!(vif1.signals.vu_running);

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
    corrupt.vif0.cur_qw_rem = 99;
    corrupt.vif0.actions_head = 150;
    corrupt.vif0.actions_len = 200;
    corrupt.vif0.actions[0].lane_mask = 0xFF;
    corrupt.vif0.sub_index = 77;
    corrupt.vif0.unpack.fmt_nibble = 0x2; // S-8 (1 byte per vector)
    corrupt.vif0.unpack.buf_len = 200;
    corrupt.vif0.unpack.word_rem = 99;
    corrupt.vif0.unpack.wl = 4;
    corrupt.vif0.unpack.cycle_idx = 11;
    corrupt.vif0.unpack.remaining_outputs = 2;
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
    assert_eq!(loaded.vif0.cur_qw_rem, 4);
    assert_eq!(loaded.vif0.actions_head, 22);
    assert_eq!(loaded.vif0.actions_len, 32);
    assert_eq!(loaded.vif0.actions[0].lane_mask, 0x0F);
    assert_eq!(loaded.vif0.sub_index, 1);
    assert_eq!(loaded.vif0.unpack.buf_len, 0);
    assert_eq!(loaded.vif0.unpack.word_rem, 4);
    assert_eq!(loaded.vif0.unpack.cycle_idx, 3);

    // Draining actions and stepping UNPACK after load must not panic.
    for _ in 0..32 {
        let _ = loaded.vif0.pop_action();
    }
    assert_eq!(loaded.vif0.actions_len, 0);
    loaded.vif0.catch_up(4);
}

#[test]
fn vif_intstall_mark_does_not_stall_and_vis_reports_vps_decoding_and_fqc_zero() {
    // Source: `ps2autotests` (`97469ff`), `dma/vif/intstall.elf`.
    for unit in [VifUnit::Vif0, VifUnit::Vif1] {
        // 1. NOP (I): sets INT and VIS with VPS=2 and FQC=0; skips padding NOPs
        // and stalls before the following STMASK.
        let mut vif = Vif::new(unit);
        let mut pkt_nop = [
            qword(cmd(0x20, 0, 0), 0xAAAA_AAAA, cmd(0x80, 0, 0), 0),
            qword(0, 0, 0, 0),
            qword(cmd(0x20, 0, 0), 0xCCCC_CCCC, 0, 0),
        ];
        assert_eq!(vif.transfer_qwords(Direction::ToPeer, &mut pkt_nop, 0), 3);
        vif.catch_up(30);
        assert_eq!(vif.read32(REG_MASK, 30).0, 0xAAAA_AAAA);
        assert_eq!(vif.read32(REG_STAT, 30).0, 0x0000_0C02);

        // Clearing stall with FBRST.STC resumes and executes the stalled STMASK.
        vif.write32(REG_FBRST, fbrst::STC, 31);
        vif.catch_up(40);
        assert_eq!(vif.read32(REG_MASK, 40).0, 0xCCCC_CCCC);
        assert_eq!(vif.read32(REG_STAT, 40).0, 0);

        // 2. MARK (I): sets INT and MRK, raises IRQ, and does NOT stall (VIS=0).
        vif.write32(REG_FBRST, fbrst::RST, 41);
        let mut pkt_mark = [
            qword(cmd(0x20, 0, 0), 0xAAAA_AAAA, cmd(0x87, 0, 0x1234), 0),
            qword(0, 0, 0, 0),
            qword(cmd(0x20, 0, 0), 0xCCCC_CCCC, 0, 0),
        ];
        assert_eq!(vif.transfer_qwords(Direction::ToPeer, &mut pkt_mark, 42), 3);
        vif.catch_up(70);
        assert_eq!(vif.read32(REG_MASK, 70).0, 0xCCCC_CCCC);
        assert_eq!(vif.read32(REG_STAT, 70).0, 0x0000_0840);
        assert_eq!(vif.take_irq_lines().take(), 1 << unit.irq() as u32);

        // 3. STMASK (I): executes STMASK (0xFFFFFFFF), then stalls before next STMASK.
        vif.write32(REG_FBRST, fbrst::RST, 71);
        let mut pkt_stmask = [
            qword(cmd(0x20, 0, 0), 0xAAAA_AAAA, cmd(0xA0, 0, 0), 0xFFFF_FFFF),
            qword(0, 0, 0, 0),
            qword(cmd(0x20, 0, 0), 0xCCCC_CCCC, 0, 0),
        ];
        assert_eq!(vif.transfer_qwords(Direction::ToPeer, &mut pkt_stmask, 72), 3);
        vif.catch_up(100);
        assert_eq!(vif.read32(REG_MASK, 100).0, 0xFFFF_FFFF);
        assert_eq!(vif.read32(REG_STAT, 100).0, 0x0000_0C02);
    }
}

#[test]
fn vif_intstall_exact_packet_sequences_report_fqc_zero_on_vis_and_resume_on_stc() {
    // Source: `ps2autotests` (`97469ff`), `tests/dma/vif/intstall.cpp` and
    // `intstall.expected`. Mirrors all three 3-quadword packets on VIF0 and VIF1
    // where the stalled `STMASK 0xBBBBBBBB` immediately follows the `(I)` command,
    // leaving 2 (`NOP (I)`) or 1 (`STMASK (I)`) quadwords still buffered in FIFO.
    for unit in [VifUnit::Vif0, VifUnit::Vif1] {
        // 1. NOP (I): STMASK(0xAAAAAAAA), NOP(I), STMASK(0xBBBBBBBB), NOP, NOP, STMASK(0xCCCCCCCC).
        let mut vif = Vif::new(unit);
        let mut pkt_nop = [
            qword(cmd(0x20, 0, 0), 0xAAAA_AAAA, cmd(0x80, 0, 0), cmd(0x20, 0, 0)),
            qword(0xBBBB_BBBB, cmd(0x00, 0, 0), cmd(0x00, 0, 0), cmd(0x20, 0, 0)),
            qword(0xCCCC_CCCC, 0, 0, 0),
        ];
        assert_eq!(vif.transfer_qwords(Direction::ToPeer, &mut pkt_nop, 0), 3);
        assert!(lazy_matches_stepped(&vif, 0, 30));
        vif.catch_up(30);
        assert_eq!(vif.fifo_len, 2);
        assert_eq!(vif.read32(REG_MASK, 30).0, 0xAAAA_AAAA);
        assert_eq!(vif.read32(REG_STAT, 30).0, 0x0000_0C02);
        assert_eq!(vif.take_irq_lines().take(), 1 << unit.irq() as u32);

        // Clearing stall with FBRST.STC exposes buffered FQC and resumes remaining commands.
        vif.write32(REG_FBRST, fbrst::STC, 31);
        assert_eq!((vif.read32(REG_STAT, 31).0 & stat::FQC_MASK) >> stat::FQC_SHIFT, 2);
        vif.catch_up(60);
        assert_eq!(vif.read32(REG_MASK, 60).0, 0xCCCC_CCCC);
        assert_eq!(vif.read32(REG_STAT, 60).0, 0);

        // 2. MARK (I): STMASK(0xAAAAAAAA), MARK(I, 0xBEEF), STMASK(0xBBBBBBBB),
        // NOP, NOP, STMASK(0xCCCCCCCC).
        vif.write32(REG_FBRST, fbrst::RST, 61);
        let mut pkt_mark = [
            qword(cmd(0x20, 0, 0), 0xAAAA_AAAA, cmd(0x87, 0, 0xBEEF), cmd(0x20, 0, 0)),
            qword(0xBBBB_BBBB, cmd(0x00, 0, 0), cmd(0x00, 0, 0), cmd(0x20, 0, 0)),
            qword(0xCCCC_CCCC, 0, 0, 0),
        ];
        assert_eq!(vif.transfer_qwords(Direction::ToPeer, &mut pkt_mark, 62), 3);
        assert!(lazy_matches_stepped(&vif, 62, 92));
        vif.catch_up(92);
        assert_eq!(vif.fifo_len, 0);
        assert_eq!(vif.read32(REG_MARK, 92).0, 0xBEEF);
        assert_eq!(vif.read32(REG_MASK, 92).0, 0xCCCC_CCCC);
        assert_eq!(vif.read32(REG_STAT, 92).0, 0x0000_0840);
        assert_eq!(vif.take_irq_lines().take(), 1 << unit.irq() as u32);

        // 3. STMASK (I): STMASK(0xAAAAAAAA), STMASK(I, 0xFFFFFFFF), STMASK(0xBBBBBBBB),
        // NOP, NOP, STMASK(0xCCCCCCCC).
        vif.write32(REG_FBRST, fbrst::RST, 93);
        let mut pkt_stmask = [
            qword(cmd(0x20, 0, 0), 0xAAAA_AAAA, cmd(0xA0, 0, 0), 0xFFFF_FFFF),
            qword(cmd(0x20, 0, 0), 0xBBBB_BBBB, cmd(0x00, 0, 0), cmd(0x00, 0, 0)),
            qword(cmd(0x20, 0, 0), 0xCCCC_CCCC, 0, 0),
        ];
        assert_eq!(vif.transfer_qwords(Direction::ToPeer, &mut pkt_stmask, 94), 3);
        assert!(lazy_matches_stepped(&vif, 94, 124));
        vif.catch_up(124);
        assert_eq!(vif.fifo_len, 1);
        assert_eq!(vif.read32(REG_MASK, 124).0, 0xFFFF_FFFF);
        assert_eq!(vif.read32(REG_STAT, 124).0, 0x0000_0C02);
        assert_eq!(vif.take_irq_lines().take(), 1 << unit.irq() as u32);

        // Clearing stall with FBRST.STC exposes buffered FQC and resumes remaining commands.
        vif.write32(REG_FBRST, fbrst::STC, 125);
        assert_eq!((vif.read32(REG_STAT, 125).0 & stat::FQC_MASK) >> stat::FQC_SHIFT, 1);
        vif.catch_up(160);
        assert_eq!(vif.read32(REG_MASK, 160).0, 0xCCCC_CCCC);
        assert_eq!(vif.read32(REG_STAT, 160).0, 0);
    }
}

#[test]
fn vif_unpack_v2_replicates_xy_v4_5_expands_5551_and_no_data_reports_vps1_and_num() {
    // Source: `ps2autotests` (`97469ff`), `dma/vif/unpack.elf`.
    let mut vif0 = Vif::new(VifUnit::Vif0);
    // V2-8 signed (0x66), V2-8 unsigned (0x66 + bit14), V2-16 signed (0x65),
    // V2-32 (0x64), V4-5 (0x6F).
    let mut pkt = [
        qword(cmd(0x66, 1, 0x0000), 0x0000_9988, cmd(0x66, 1, 0x4001), 0x0000_9988),
        qword(cmd(0x65, 1, 0x0002), 0x9999_8888, cmd(0x64, 1, 0x0003), 0x8888_8888),
        qword(0x9999_9999, cmd(0x6F, 1, 0x0004), 0x0000_FFFF, 0),
    ];
    assert_eq!(vif0.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 3);
    vif0.catch_up(40);

    assert_eq!(
        vif0.pop_action(),
        Some(VifAction::WriteVuData {
            qword_addr: 0,
            value: [0xFFFF_FF88, 0xFFFF_FF99, 0xFFFF_FF88, 0xFFFF_FF99],
        })
    );
    assert_eq!(
        vif0.pop_action(),
        Some(VifAction::WriteVuData {
            qword_addr: 1,
            value: [0x0000_0088, 0x0000_0099, 0x0000_0088, 0x0000_0099],
        })
    );
    assert_eq!(
        vif0.pop_action(),
        Some(VifAction::WriteVuData {
            qword_addr: 2,
            value: [0xFFFF_8888, 0xFFFF_9999, 0xFFFF_8888, 0xFFFF_9999],
        })
    );
    assert_eq!(
        vif0.pop_action(),
        Some(VifAction::WriteVuData {
            qword_addr: 3,
            value: [0x8888_8888, 0x9999_9999, 0x8888_8888, 0x9999_9999],
        })
    );
    assert_eq!(
        vif0.pop_action(),
        Some(VifAction::WriteVuData {
            qword_addr: 4,
            value: [0x0000_00F8, 0x0000_00F8, 0x0000_00F8, 0x0000_0080],
        })
    );
    assert_eq!(vif0.pop_action(), None);

    // No-data UNPACK (NUM=1, 255, 0=256): VPS=1 (WAIT_DATA), VIF0 NUM wraps at 8 bits
    // while VIF1 NUM reports 256.
    for (unit, expected_num_256) in [(VifUnit::Vif0, 0u32), (VifUnit::Vif1, 256u32)] {
        for (raw_num, want_num) in [(1u8, 1u32), (255u8, 255u32), (0u8, expected_num_256)] {
            let mut vif = Vif::new(unit);
            assert_eq!(vif.read32(REG_STAT, 0).0 & stat::VPS_MASK, stat::VPS_IDLE);
            let mut nodata = [qword(0, 0, 0, cmd(0x62, raw_num, 0))];
            assert_eq!(vif.transfer_qwords(Direction::ToPeer, &mut nodata, 0), 1);
            vif.catch_up(10);
            assert_eq!(vif.read32(REG_STAT, 10).0 & stat::VPS_MASK, stat::VPS_WAIT_DATA);
            assert_eq!(vif.read32(REG_CODE, 10).0, cmd(0x62, raw_num, 0));
            assert_eq!(vif.read32(REG_NUM, 10).0, want_num);
        }
    }

    // Set 4096 bytes UNPACK via CL=0, WL=1 filling write with NUM=0 (256 qwords) and 0 payload.
    let mut fill_vif = Vif::new(VifUnit::Vif0);
    let mut fill_pkt = [
        qword(cmd(0x30, 0, 0), 0xFFEE_DDCC, 0xFFEE_DDCC, 0x3322_1100),
        qword(0x3322_1100, cmd(0x01, 0, 0x0100), cmd(0x6C, 0, 0), 0),
    ];
    assert_eq!(fill_vif.transfer_qwords(Direction::ToPeer, &mut fill_pkt, 0), 2);
    let mut emitted = 0usize;
    let mut first = None;
    let mut last = None;
    let mut t = 0u64;
    while emitted < 256 && t < 600 {
        t += 10;
        fill_vif.catch_up(t);
        while let Some(action) = fill_vif.pop_action() {
            if let VifAction::WriteVuData { qword_addr, value } = action {
                if first.is_none() {
                    first = Some((qword_addr, value));
                }
                last = Some((qword_addr, value));
                emitted += 1;
            }
        }
    }
    assert_eq!(emitted, 256);
    assert_eq!(first, Some((0, [0xFFEE_DDCC, 0xFFEE_DDCC, 0x3322_1100, 0x3322_1100])));
    assert_eq!(last, Some((255, [0xFFEE_DDCC, 0xFFEE_DDCC, 0x3322_1100, 0x3322_1100])));
    assert_eq!(fill_vif.read32(REG_STAT, t).0 & stat::VPS_MASK, stat::VPS_IDLE);

    // Set 4096 bytes UNPACK via CL=1, WL=0 filling write (`STCOL` + `STMASK=0xAAAA_AAAA` +
    // masked `UNPACK S-8 NUM=0`): consumes 1 input byte for cycle 0 (`COL[0]`), fills cycles
    // 1..=255 (`COL[1]`, `COL[2]`, then `COL[3]` for 3..=255; `dma/vif/unpack.elf`).
    let mut wl0_vif = Vif::new(VifUnit::Vif0);
    let mut wl0_pkt = [
        qword(cmd(0x31, 0, 0), 0xFFEE_DDCC, 0xBBAA_9988, 0x7766_5544),
        qword(0x3322_1100, cmd(0x20, 0, 0), 0xAAAA_AAAA, cmd(0x01, 0, 0x0001)),
        qword(cmd(0x72, 0, 0), 0, 0, 0),
    ];
    assert_eq!(wl0_vif.transfer_qwords(Direction::ToPeer, &mut wl0_pkt, 0), 3);
    let mut wl0_emitted = 0usize;
    let mut wl0_first = None;
    let mut wl0_last = None;
    let mut wl0_t = 0u64;
    while wl0_emitted < 256 && wl0_t < 600 {
        wl0_t += 10;
        wl0_vif.catch_up(wl0_t);
        while let Some(action) = wl0_vif.pop_action() {
            if let VifAction::WriteVuData { qword_addr, value } = action {
                if wl0_first.is_none() {
                    wl0_first = Some((qword_addr, value));
                }
                wl0_last = Some((qword_addr, value));
                wl0_emitted += 1;
            }
        }
    }
    assert_eq!(wl0_emitted, 256);
    assert_eq!(wl0_first, Some((0, [0xFFEE_DDCC; 4])));
    assert_eq!(wl0_last, Some((255, [0x3322_1100; 4])));
    assert_eq!(wl0_vif.read32(REG_STAT, wl0_t).0 & stat::VPS_MASK, stat::VPS_IDLE);
}

#[test]
fn vif_stcycl_skipping_and_filling_writes_match_ps2autotests() {
    // Source: `ps2autotests` (`97469ff`), `dma/vif/stcycl.elf`.
    // Helper: runs STCOL=[1,2,3,4], STMASK=0xAAAA_AAAA (all COL), STCYCL(cl, wl),
    // masked UNPACK S-32 NUM=8 into a 256-qword VU0 mirror and returns first 16 qwords' X lane.
    let run_case = |cl: u8, wl: u8| -> [u32; 16] {
        let mut vif = Vif::new(VifUnit::Vif0);
        let cycle_imm = u16::from(cl) | (u16::from(wl) << 8);
        let mut setup = [
            qword(cmd(0x31, 0, 0), 1, 2, 3),
            qword(4, cmd(0x20, 0, 0), 0xAAAA_AAAA, cmd(0x01, 0, cycle_imm)),
            qword(cmd(0x70, 8, 0), 0, 0, 0),
            qword(0, 0, 0, 0),
            qword(0, 0, 0, 0),
        ];
        // For CL=0, WL>0, UNPACK consumes 0 payload words, so trailing 0s are NOPs.
        assert_eq!(vif.transfer_qwords(Direction::ToPeer, &mut setup, 0), 5);
        let mut vumem = [0u32; 256];
        vif.catch_up(80);
        while let Some(action) = vif.pop_action() {
            if let VifAction::WriteVuData { qword_addr, value } = action {
                vumem[usize::from(qword_addr & 0xFF)] = value[0];
            }
        }
        let mut out = [0u32; 16];
        out.copy_from_slice(&vumem[..16]);
        out
    };

    // WL == 0: contiguous writes, cycle counter does not reset (12344444...).
    assert_eq!(run_case(0, 0), [1, 2, 3, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(run_case(8, 0), [1, 2, 3, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0]);
    // Skipping write (CL=4, WL=3): 1230123012000000.
    assert_eq!(run_case(4, 3), [1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 0, 0, 0, 0, 0, 0]);
    // Skipping write with VU0 256-qword wrap (CL=255, WL=4): 23440000...
    assert_eq!(run_case(255, 4), [2, 3, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    // Filling write (CL=0, WL=5): 12344123... (0 input words consumed).
    assert_eq!(run_case(0, 5), [1, 2, 3, 4, 4, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
    // Filling write (CL=1, WL=4): 12341234... (only 2 input vectors consumed).
    assert_eq!(run_case(1, 4), [1, 2, 3, 4, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn vif_stmod_modes_0_to_3_and_write_mask_codes_0_to_3_match_ps2autotests() {
    // Source: `ps2autotests` (`97469ff`), `dma/vif/stmod.elf`.
    // Diagonal ROW mask (code 1 on lane == cycle):
    // cyc0: x=1 (0x01), cyc1: y=1 (0x04), cyc2: z=1 (0x10), cyc3: w=1 (0x40).
    let diag_mask: u32 = 0x4010_0401;

    let run_mode = |mode: u16, masked: bool| -> ([[u32; 4]; 4], [u32; 4]) {
        let mut vif = Vif::new(VifUnit::Vif0);
        let unpack_op = if masked { 0x7C } else { 0x6C };
        let mut pkt = [
            qword(cmd(0x30, 0, 0), 0x1000, 0x1000, 0x1000),
            qword(0x1000, cmd(0x20, 0, 0), diag_mask, cmd(0x05, 0, mode)),
            qword(cmd(0x01, 0, 0x0404), 0, 0, cmd(unpack_op, 4, 0)),
            qword(0, 1, 2, 3),
            qword(4, 5, 6, 7),
            qword(8, 9, 10, 11),
            qword(12, 13, 14, 15),
        ];
        assert_eq!(vif.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 7);
        vif.catch_up(100);
        let mut mem = [[0u32; 4]; 4];
        while let Some(action) = vif.pop_action() {
            if let VifAction::WriteVuData { qword_addr, value } = action {
                mem[usize::from(qword_addr)] = value;
            }
        }
        let row = [
            vif.read32(REG_R0, 100).0,
            vif.read32(REG_R1, 100).0,
            vif.read32(REG_R2, 100).0,
            vif.read32(REG_R3, 100).0,
        ];
        (mem, row)
    };

    // Mode 0 (normal) with diagonal mask.
    let (m0, r0) = run_mode(0, true);
    assert_eq!(
        m0,
        [[0x1000, 1, 2, 3], [4, 0x1000, 6, 7], [8, 9, 0x1000, 11], [12, 13, 14, 0x1000]]
    );
    assert_eq!(r0, [0x1000; 4]);

    // Mode 1 (offset) unmasked and masked.
    let (m1u, r1u) = run_mode(1, false);
    assert_eq!(
        m1u,
        [
            [0x1000, 0x1001, 0x1002, 0x1003],
            [0x1004, 0x1005, 0x1006, 0x1007],
            [0x1008, 0x1009, 0x100A, 0x100B],
            [0x100C, 0x100D, 0x100E, 0x100F],
        ]
    );
    assert_eq!(r1u, [0x1000; 4]);
    let (m1m, _) = run_mode(1, true);
    assert_eq!(m1m[1], [0x1004, 0x1000, 0x1006, 0x1007]);

    // Mode 2 (difference) unmasked and masked.
    let (m2u, r2u) = run_mode(2, false);
    assert_eq!(m2u[3], [0x1018, 0x101C, 0x1020, 0x1024]);
    assert_eq!(r2u, [0x1018, 0x101C, 0x1020, 0x1024]);
    let (m2m, r2m) = run_mode(2, true);
    assert_eq!(
        m2m,
        [
            [0x1000, 0x1001, 0x1002, 0x1003],
            [0x1004, 0x1001, 0x1008, 0x100A],
            [0x100C, 0x100A, 0x1008, 0x1015],
            [0x1018, 0x1017, 0x1016, 0x1015],
        ]
    );
    assert_eq!(r2m, [0x1018, 0x1017, 0x1016, 0x1015]);

    // Mode 3 unmasked and masked.
    let (m3u, r3u) = run_mode(3, false);
    assert_eq!(m3u[3], [12, 13, 14, 15]);
    assert_eq!(r3u, [12, 13, 14, 15]);
    let (m3m, r3m) = run_mode(3, true);
    assert_eq!(m3m, [[0x1000, 1, 2, 3], [4, 1, 6, 7], [8, 9, 6, 11], [12, 13, 14, 11]]);
    assert_eq!(r3m, [12, 13, 14, 11]);

    // Write-protect (mask code 3): partial lane mask and full-quadword skip.
    let mut wp = Vif::new(VifUnit::Vif0);
    // cyc0: x=DATA(0), y=WP(3), z=DATA(0), w=WP(3) -> 0b11_00_11_00 = 0xCC
    // cyc1: all WP(3) -> 0xFF
    let mut wp_pkt = [
        qword(cmd(0x20, 0, 0), 0x0000_FFCC, cmd(0x01, 0, 0x0202), cmd(0x7C, 2, 0x0005)),
        qword(0x11, 0x22, 0x33, 0x44),
        qword(0x55, 0x66, 0x77, 0x88),
    ];
    assert_eq!(wp.transfer_qwords(Direction::ToPeer, &mut wp_pkt, 0), 3);
    wp.catch_up(30);
    // Cycle 0 emits with lane_mask = 0b0101 (lanes x and z writable, y and w write-protected).
    assert_eq!(
        wp.pop_action_with_mask(),
        Some((VifAction::WriteVuData { qword_addr: 5, value: [0x11, 0, 0x33, 0] }, 0b0101))
    );
    // Cycle 1 had all 4 lanes write-protected, so no WriteVuData action is emitted.
    assert_eq!(wp.pop_action_with_mask(), None);
}

#[test]
fn vif_fifo_device_direct_writes_and_mutated_savestate_roundtrip() {
    let mut vifs = Vifs::new();
    // 32-bit, 64-bit, and 128-bit direct writes to VIF0 FIFO (`10004000h`).
    {
        let mut dev = vifs.vif0.fifo_device();
        dev.write32(0, cmd(0x01, 0, 0x0401), 0);
        dev.write64(0, u64::from(cmd(0x20, 0, 0)) | (0x1234_5678u64 << 32), 5);
        dev.write128(0, qword(cmd(0x30, 0, 0), 10, 20, 30), 10);
        dev.write128(0, qword(40, cmd(0x70, 4, 0), 0x0000_0001, 0), 15);
    }
    // Pause mid-UNPACK so `cur_qw`, `unpack`, and `actions` are all populated.
    vifs.vif0.catch_up(19);

    let mut save = StateIo::save();
    vifs.state_section(&mut save);
    let bytes = save.into_bytes();

    let mut loaded = Vifs::default();
    let mut load = StateIo::load(bytes);
    loaded.state_section(&mut load);
    assert_eq!(load.failed(), None);
    assert_eq!(loaded, vifs);

    loaded.vif0.catch_up(60);
    assert_eq!(loaded.vif0.read32(REG_CYCLE, 60).0, 0x0401);
    assert_eq!(loaded.vif0.read32(REG_MASK, 60).0, 0x1234_5678);
    assert_eq!(loaded.vif0.read32(REG_R0, 60).0, 10);
    assert_eq!(loaded.vif0.read32(REG_R3, 60).0, 40);
}

#[test]
fn transfer_tag_upper_feeds_tte_vif_commands_before_payload() {
    // Source: EE DMAC CHCR.TTE = 1 transfers the upper 64 bits of a source-chain
    // DMAtag (`word2`, `word3`) to VIF0/VIF1 before the tag's payload quadwords.
    let mut vif0 = Vif::new(VifUnit::Vif0);
    let upper = u64::from(0u32) | (u64::from(cmd(0x4A, 2, 0)) << 32); // NOP + MPG(num=2, addr=0)
    assert!(vif0.transfer_tag_upper(upper, 0));
    let mut payload = [qword(0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444)];
    assert_eq!(vif0.transfer_qwords(Direction::ToPeer, &mut payload, 0), 1);

    vif0.catch_up(20);
    assert_eq!(vif0.read32(REG_STAT, 20).0 & stat::VPS_MASK, stat::VPS_IDLE);
    assert_eq!(vif0.pop_action(), Some(VifAction::WriteVuCode { byte_addr: 0, word: 0x1111_1111 }));
    assert_eq!(vif0.pop_action(), Some(VifAction::WriteVuCode { byte_addr: 4, word: 0x2222_2222 }));
    assert_eq!(vif0.pop_action(), Some(VifAction::WriteVuCode { byte_addr: 8, word: 0x3333_3333 }));
    assert_eq!(
        vif0.pop_action(),
        Some(VifAction::WriteVuCode { byte_addr: 12, word: 0x4444_4444 })
    );
    assert_eq!(vif0.pop_action(), None);
}

#[test]
fn transfer_tag_upper_mid_unpack_packs_cur_qw_and_backpressures_fifo() {
    // Part A: mid-UNPACK with cur_qw_rem == 2 and cur_qw_rem == 1 on an empty
    // FIFO packs [w2, w3] directly behind unread words without zero padding.
    let mut vif0 = Vif::new(VifUnit::Vif0);
    let mut first = [qword(cmd(0x6C, 2, 0x0004), 0x1111_1111, 0x2222_2222, 0x3333_3333)];
    assert_eq!(vif0.transfer_qwords(Direction::ToPeer, &mut first, 0), 1);
    vif0.catch_up(2);
    assert_eq!(vif0.phase, CmdPhase::Unpack);
    assert_eq!(vif0.fifo_len, 0);
    assert_eq!(vif0.cur_qw_rem, 2);

    assert!(vif0.transfer_tag_upper(upper64(0x4444_4444, 0x5555_5555), 2));
    assert_eq!(vif0.fifo_len, 0);
    assert_eq!(vif0.cur_qw_rem, 4);
    assert_eq!(vif0.cur_qw, [0x2222_2222, 0x3333_3333, 0x4444_4444, 0x5555_5555]);

    // Advance 3 cycles to consume 0x2222_2222..0x4444_4444, leaving cur_qw_rem == 1.
    vif0.catch_up(5);
    assert_eq!(vif0.fifo_len, 0);
    assert_eq!(vif0.cur_qw_rem, 1);
    assert!(vif0.transfer_tag_upper(upper64(0x6666_6666, 0x7777_7777), 5));
    assert_eq!(vif0.fifo_len, 0);
    assert_eq!(vif0.cur_qw_rem, 3);

    let mut tail = [qword(0x8888_8888, cmd(0x07, 0, 0x55AA), 0, 0)];
    assert_eq!(vif0.transfer_qwords(Direction::ToPeer, &mut tail, 5), 1);
    assert!(lazy_matches_stepped(&vif0, 5, 25));
    vif0.catch_up(25);

    assert_eq!(
        vif0.pop_action(),
        Some(VifAction::WriteVuData {
            qword_addr: 4,
            value: [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444],
        })
    );
    assert_eq!(
        vif0.pop_action(),
        Some(VifAction::WriteVuData {
            qword_addr: 5,
            value: [0x5555_5555, 0x6666_6666, 0x7777_7777, 0x8888_8888],
        })
    );
    assert_eq!(vif0.pop_action(), None);
    assert_eq!(vif0.read32(REG_MARK, 25).0, 0x55AA);
    assert_eq!(vif0.read32(REG_STAT, 25).0 & stat::VPS_MASK, stat::VPS_IDLE);

    // Part B: mid-UNPACK with non-empty FIFO backpressures until FIFO drains
    // and cur_qw_rem <= 2, even when a payload word's top byte is 0x50.
    let mut vif1 = Vif::new(VifUnit::Vif1);
    let mut pkt =
        [qword(cmd(0x6C, 3, 0x0010), 0xA0, 0xA1, 0xA2), qword(0xA3, 0xB0, 0x5000_00B1, 0xB2)];
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 2);
    let upper = upper64(0xB3, 0xC0);

    let mut accepted_at = None;
    for t in 1..=10 {
        if vif1.transfer_tag_upper(upper, t) {
            accepted_at = Some(t);
            break;
        }
    }
    assert_eq!(accepted_at, Some(6));
    assert_eq!(vif1.fifo_len, 0);
    assert_eq!(vif1.cur_qw_rem, 4);

    let mut tail1 = [qword(0xC1, 0xC2, 0xC3, cmd(0x07, 0, 0x7777))];
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut tail1, 6), 1);
    assert!(lazy_matches_stepped(&vif1, 6, 30));
    vif1.catch_up(30);

    assert_eq!(
        vif1.pop_action(),
        Some(VifAction::WriteVuData { qword_addr: 0x10, value: [0xA0, 0xA1, 0xA2, 0xA3] })
    );
    assert_eq!(
        vif1.pop_action(),
        Some(VifAction::WriteVuData { qword_addr: 0x11, value: [0xB0, 0x5000_00B1, 0xB2, 0xB3] })
    );
    assert_eq!(
        vif1.pop_action(),
        Some(VifAction::WriteVuData { qword_addr: 0x12, value: [0xC0, 0xC1, 0xC2, 0xC3] })
    );
    assert_eq!(vif1.pop_action(), None);
    assert_eq!(vif1.read32(REG_MARK, 30).0, 0x7777);
    assert_eq!(vif1.read32(REG_STAT, 30).0 & stat::VPS_MASK, stat::VPS_IDLE);
}

#[test]
fn transfer_tag_upper_mid_mpg_handles_non_empty_fifo_without_zero_words() {
    let mut vif0 = Vif::new(VifUnit::Vif0);
    let mut pkt = [
        qword(cmd(0x4A, 4, 0x0002), 0x1000_0001, 0x1000_0002, 0x1000_0003),
        qword(0x1000_0004, 0x1000_0005, 0x1000_0006, 0x1000_0007),
    ];
    assert_eq!(vif0.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 2);
    let upper = upper64(0x1000_0008, cmd(0x07, 0, 0xBEEF));

    assert!(!vif0.transfer_tag_upper(upper, 1));
    assert_eq!(vif0.phase, CmdPhase::MpgData);
    assert_eq!(vif0.fifo_len, 1);

    let mut accepted_at = None;
    for t in 2..=12 {
        if vif0.transfer_tag_upper(upper, t) {
            accepted_at = Some(t);
            break;
        }
    }
    assert_eq!(accepted_at, Some(6));
    assert_eq!(vif0.fifo_len, 0);
    assert_eq!(vif0.cur_qw_rem, 4);
    assert!(lazy_matches_stepped(&vif0, 6, 20));
    vif0.catch_up(20);

    for i in 0..8u16 {
        let byte_addr = 16 + i * 4;
        let word = 0x1000_0001 + u32::from(i);
        assert_eq!(vif0.pop_action(), Some(VifAction::WriteVuCode { byte_addr, word }));
    }
    assert_eq!(vif0.pop_action(), None);
    assert_eq!(vif0.read32(REG_MARK, 20).0, 0xBEEF);
    assert_eq!(vif0.read32(REG_STAT, 20).0 & stat::VPS_MASK, stat::VPS_IDLE);
}

#[test]
fn transfer_tag_upper_during_direct_preserves_path2_and_post_direct_commands() {
    // Part A: DIRECT(2) with queued PATH2 quadwords backpressures until DIRECT
    // completes, then executes the tag's VIF commands without corrupting PATH2.
    let mut vif1 = Vif::new(VifUnit::Vif1);
    let mut pkt = [
        qword(0, 0, 0, cmd(0x50, 0, 2)),
        qword(0x11, 0x22, 0x33, 0x44),
        qword(0x55, 0x66, 0x77, 0x88),
    ];
    assert_eq!(vif1.transfer_qwords(Direction::ToPeer, &mut pkt, 0), 3);
    vif1.catch_up(4);
    assert_eq!(vif1.phase, CmdPhase::Direct);
    assert_eq!(vif1.fifo_len, 2);

    let post_cmd = upper64(cmd(0x07, 0, 0xCAFE), cmd(0x01, 0, 0x0404));
    assert!(!vif1.transfer_tag_upper(post_cmd, 4));
    assert!(!vif1.transfer_tag_upper(post_cmd, 5));
    assert!(vif1.transfer_tag_upper(post_cmd, 6));
    assert!(lazy_matches_stepped(&vif1, 6, 12));
    vif1.catch_up(12);

    assert_eq!(vif1.pop_action(), Some(VifAction::Path2Qword([0x11, 0x22, 0x33, 0x44])));
    assert_eq!(vif1.pop_action(), Some(VifAction::Path2Qword([0x55, 0x66, 0x77, 0x88])));
    assert_eq!(vif1.pop_action(), None);
    assert_eq!(vif1.read32(REG_MARK, 12).0, 0xCAFE);
    assert_eq!(vif1.read32(REG_CYCLE, 12).0, 0x0404);
    assert_eq!(vif1.read32(REG_STAT, 12).0 & stat::VPS_MASK, stat::VPS_IDLE);

    // Part B: split-tag DIRECT(2) on an empty FIFO accepts without injecting a
    // zero-padded quadword into PATH2 or deadlocking DMAC.
    let mut split = Vif::new(VifUnit::Vif1);
    let mut part1 = [qword(0, 0, 0, cmd(0x50, 0, 2)), qword(0xAA, 0xBB, 0xCC, 0xDD)];
    assert_eq!(split.transfer_qwords(Direction::ToPeer, &mut part1, 0), 2);
    split.catch_up(5);
    assert_eq!(split.phase, CmdPhase::Direct);
    assert_eq!(split.fifo_len, 0);

    assert!(split.transfer_tag_upper(0, 5));
    assert_eq!(split.fifo_len, 0);
    assert_eq!(split.cur_qw_rem, 0);

    let mut part2 = [qword(0xEE, 0xFF, 0x12, 0x34)];
    assert_eq!(split.transfer_qwords(Direction::ToPeer, &mut part2, 5), 1);
    split.catch_up(10);
    assert_eq!(split.pop_action(), Some(VifAction::Path2Qword([0xAA, 0xBB, 0xCC, 0xDD])));
    assert_eq!(split.pop_action(), Some(VifAction::Path2Qword([0xEE, 0xFF, 0x12, 0x34])));
    assert_eq!(split.pop_action(), None);
    assert_eq!(split.read32(REG_STAT, 10).0 & stat::VPS_MASK, stat::VPS_IDLE);

    // Part C: unread DIRECTHL in cur_qw (cur_qw_rem == 2, fifo_len == 0) is not
    // packed ahead of [w2, w3], and stalled DIRECTHL backpressures until clear.
    let mut directhl = Vif::new(VifUnit::Vif1);
    directhl.signals.gif_path3_image_mode = true;
    let mut hdr = [qword(0, 0, cmd(0x07, 0, 0x1234), cmd(0x51, 0, 1))];
    assert_eq!(directhl.transfer_qwords(Direction::ToPeer, &mut hdr, 0), 1);
    directhl.catch_up(2);
    assert_eq!(directhl.fifo_len, 0);
    assert_eq!(directhl.cur_qw_rem, 2);

    let follow = upper64(cmd(0x01, 0, 0x0202), 0);
    assert!(!directhl.transfer_tag_upper(follow, 2));
    directhl.catch_up(4);
    assert_eq!(directhl.phase, CmdPhase::DirectHl);

    let mut body = [qword(0x10, 0x20, 0x30, 0x40)];
    assert_eq!(directhl.transfer_qwords(Direction::ToPeer, &mut body, 4), 1);
    assert!(!directhl.transfer_tag_upper(follow, 6));

    directhl.signals.gif_path3_image_mode = false;
    assert!(directhl.transfer_tag_upper(follow, 8));
    directhl.catch_up(12);
    assert_eq!(directhl.pop_action(), Some(VifAction::Path2Qword([0x10, 0x20, 0x30, 0x40])));
    assert_eq!(directhl.pop_action(), None);
    assert_eq!(directhl.read32(REG_MARK, 12).0, 0x1234);
    assert_eq!(directhl.read32(REG_CYCLE, 12).0, 0x0202);
    assert_eq!(directhl.read32(REG_STAT, 12).0 & stat::VPS_MASK, stat::VPS_IDLE);
}

#[test]
fn reverse_fdr_catch_up_and_fifo_reads_preserve_all_qwords() {
    // Regression: when VIF1_STAT.FDR == 1 (GS -> EE reverse transfer), calling
    // `Vif::catch_up` (from `read32(REG_STAT)` or `VifFifoDevice::read128`) must
    // never load reverse-FIFO quadwords into `cur_qw` or skip zero-high-byte
    // pixel/Z-buffer words as VIF NOPs.
    let mut vif1 = Vif::new(VifUnit::Vif1);
    vif1.write32(REG_STAT, stat::FDR, 0);

    let expected = [
        qword(0x0000_0000, 0x0012_3456, 0x0000_0001, 0x00AB_CDEF),
        qword(0x0000_0002, 0x0000_0000, 0x00DE_AD00, 0x00BE_EF01),
        qword(0x0011_2233, 0x0044_5566, 0x0077_8899, 0x00AA_BBCC),
        qword(0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000),
        qword(0x00FF_0001, 0x00FF_0002, 0x00FF_0003, 0x00FF_0004),
        qword(0x0055_AA55, 0x0066_BB66, 0x0077_CC77, 0x0088_DD88),
    ];
    for &qw in &expected {
        assert!(vif1.push_reverse_qword(qw));
    }

    let mut now = 10u64;
    for (i, &want) in expected.iter().enumerate() {
        let stat_val = vif1.read32(REG_STAT, now).0;
        let fqc = (stat_val & stat::FQC_MASK) >> stat::FQC_SHIFT;
        assert_eq!(fqc, (expected.len() - i) as u32, "FQC before read {i}");
        now += 10;
        let got = vif1.fifo_device().read128(0, now).0;
        assert_eq!(got, want, "reverse FIFO qword {i} corrupted or dropped");
        now += 10;
    }
    assert_eq!((vif1.read32(REG_STAT, now).0 & stat::FQC_MASK) >> stat::FQC_SHIFT, 0);

    // Also verify `catch_up` does not skip NOP words while stalled (`STAT.VSS`).
    let mut stalled = Vif::new(VifUnit::Vif1);
    stalled.write32(REG_FBRST, fbrst::STP, 0);
    let mut nops = [qword(0, 0, 0, 0)];
    assert_eq!(stalled.transfer_qwords(Direction::ToPeer, &mut nops, 0), 1);
    stalled.catch_up(50);
    assert_eq!(stalled.fifo_len, 1);
    assert_eq!(stalled.cur_qw_rem, 0);
}

#[test]
fn catch_up_direct_and_push_bytes_fast_match_stepped_across_stmask_col_and_filling_writes() {
    // Differential test: verify `push_bytes_fast` + `catch_up_direct` inline
    // commands, uniform STMASK (with ROW/COL/write-protect), non-uniform COL
    // across cycles, and `WL > CL` filling writes match exact `catch_up`
    // byte-for-byte in VU memory and savestate.
    let words: Vec<u32> = vec![
        // STCYCL CL=1, WL=1; STROW; STCOL (distinct per cycle); STMASK (XYZ=DATA, W=ROW)
        cmd(0x01, 0, 0x0101),
        cmd(0x30, 0, 0),
        0x1111_0000,
        0x2222_0000,
        0x3333_0000,
        0x3F80_0000,
        cmd(0x31, 0, 0),
        0xC000_0000,
        0xC111_1111,
        0xC222_2222,
        0xC333_3333,
        cmd(0x20, 0, 0),
        0x4040_4040, // lanes 0..2=DATA(0), lane 3=ROW(1) for all 4 cycles
        // Masked V3-32 UNPACK (2 vectors at qw 0)
        cmd(0x78, 2, 0x0000),
        10,
        20,
        30,
        40,
        50,
        60,
        // STMASK with lane 3=COL(2) and WL=4, CL=4 (distinct col[0..3] must not collapse!)
        cmd(0x01, 0, 0x0404),
        cmd(0x20, 0, 0),
        0x8080_8080, // lanes 0..2=DATA(0), lane 3=COL(2)
        cmd(0x78, 4, 0x0004),
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        // STMASK with W write-protect (code 3) on V4-8 unsigned at qw 8
        cmd(0x01, 0, 0x0101),
        cmd(0x20, 0, 0),
        0xC0C0_C0C0, // lanes 0..2=DATA, lane 3=write-protect
        cmd(0x7E, 2, 0x4008),
        0xFF03_0201,
        0xEE06_0504,
        // Filling write: WL=4, CL=2 (2 data vectors + 2 ROW fill vectors) at qw 12
        cmd(0x01, 0, 0x0402),
        cmd(0x6E, 6, 0x400C),
        0x0403_0201,
        0x0807_0605,
        0x0C0B_0A09,
        0x100F_0E0D,
        // Pad to multiple of 4 words
        0,
        0,
        0,
        0,
    ];
    assert_eq!(words.len() % 4, 0);

    let mut qwords = Vec::with_capacity(words.len() / 4);
    let mut raw_bytes = Vec::with_capacity(words.len() * 4);
    for c in words.as_chunks::<4>().0 {
        qwords.push(qword(c[0], c[1], c[2], c[3]));
        for &w in c {
            raw_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }

    // Reference: step-by-step via `transfer_qwords` + `catch_up` + `pop_action_with_mask`.
    let mut ref_vif = Vif::new(VifUnit::Vif1);
    let mut ref_vu = vec![0xAAu8; 4096];
    let mut ref_pos = 0usize;
    let mut now = 0u64;
    while ref_pos < qwords.len() || ref_vif.fifo_len > 0 || ref_vif.cur_qw_rem > 0 {
        if ref_pos < qwords.len() {
            let moved = ref_vif.transfer_qwords(Direction::ToPeer, &mut qwords[ref_pos..], now);
            ref_pos += moved;
        }
        now += 16;
        ref_vif.catch_up(now);
        while let Some((act, mask)) = ref_vif.pop_action_with_mask() {
            if let VifAction::WriteVuData { qword_addr, value } = act {
                let off = (usize::from(qword_addr) & 0xFF) * 16;
                for (lane, &w) in value.iter().enumerate() {
                    if ((mask >> lane) & 1) != 0 {
                        ref_vu[off + lane * 4..off + lane * 4 + 4]
                            .copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
    }

    // Fast path: `push_bytes_fast` + `catch_up_direct`.
    let mut fast_vif = Vif::new(VifUnit::Vif1);
    let mut fast_vu = vec![0xAAu8; 4096];
    let mut fast_pos = 0usize;
    let mut fnow = 0u64;
    while fast_pos < qwords.len() || fast_vif.fifo_len > 0 || fast_vif.cur_qw_rem > 0 {
        if fast_pos < qwords.len() {
            let moved = fast_vif.push_bytes_fast(&raw_bytes[fast_pos * 16..]);
            fast_pos += moved;
        }
        fnow += 16;
        fast_vif.catch_up_direct(fnow, &mut fast_vu, |_, _, _| true);
    }

    assert_eq!(fast_vu, ref_vu, "VU memory diverged between catch_up_direct and stepped catch_up");
    // Verify distinct COL words landed at qw 4..7 lane 3.
    for i in 0..4usize {
        let off = (4 + i) * 16 + 12;
        let got = u32::from_le_bytes(fast_vu[off..off + 4].try_into().unwrap());
        assert_eq!(got, [0xC000_0000, 0xC111_1111, 0xC222_2222, 0xC333_3333][i]);
    }
    // Verify W write-protect preserved 0xAAAA_AAAA at qw 8..9 lane 3.
    for i in 8..10usize {
        let off = i * 16 + 12;
        let got = u32::from_le_bytes(fast_vu[off..off + 4].try_into().unwrap());
        assert_eq!(got, 0xAAAA_AAAA);
    }
    // Verify savestate matches (including refreshed STAT).
    assert_eq!(fast_vif.read32(REG_STAT, fnow).0, ref_vif.read32(REG_STAT, now).0);
    assert_eq!(fast_vif.read32(REG_CYCLE, fnow).0, ref_vif.read32(REG_CYCLE, now).0);
}

#[test]
fn bulk_unpack_direct_vu1_16kb_v4_16_and_v4_8_quadword_batches_match_stepped() {
    // Differential test covering the 16 KB VU1 (`vu_is_1024`) `write_qw_fast`
    // path and the quadword-batched `V4_16` / `V4_8` loops in `bulk_unpack_direct`
    // across signed/unsigned, even/odd/remainder counts, `cur_qw_rem == 0` vs
    // `cur_qw_rem != 0`, skipping `STCYCL`, and 10-bit VU1 address wraparound.
    let mut words: Vec<u32> = vec![
        // STCYCL CL=1, WL=1
        cmd(0x01, 0, 0x0101),
        0,
        0,
        // Aligned (cur_qw_rem == 0 on payload): V4-16 unsigned, num=5 (2 pairs + 1 rem),
        // wrapping across VU1 qword 0x03FE -> 0x0002.
        cmd(0x6D, 5, 0x43FE),
        0x8001_FFFF,
        0x7FFF_0002,
        0xABCD_1234,
        0x0000_FFFF,
        0x9999_8888,
        0x7777_6666,
        0x5555_4444,
        0x3333_2222,
        0xFEDC_BA98,
        0x0102_0304,
        // Unaligned (cur_qw_rem == 2): V4-16 signed, num=3 at qw 0x0010.
        cmd(0x6D, 3, 0x0010),
        0xFFFF_8000,
        0x7FFF_FFFE,
        0x8001_0001,
        0x9000_0002,
        0xFF00_00FF,
        0x8000_7FFF,
        // Re-align to qword boundary, then V4-16 signed, num=4 (2 full pairs) at qw 0x0020.
        0,
        0,
        cmd(0x6D, 4, 0x0020),
        0x8000_FFFF,
        0x0001_7FFF,
        0xFFFE_8001,
        0x1234_ABCD,
        0xF000_0F00,
        0x8080_7070,
        0xAAAA_5555,
        0xCCCC_3333,
        // Aligned: V4-8 unsigned, num=10 (2 full quads + 2 rem) at qw 0x0030.
        0,
        0,
        0,
        cmd(0x6E, 10, 0x4030),
        0xFF80_7F01,
        0x0203_0405,
        0x8182_8384,
        0xFEFD_FCFB,
        0x1122_3344,
        0x5566_7788,
        0x99AA_BBCC,
        0xDDEE_FF00,
        0x1020_3040,
        0x8090_A0B0,
        // Unaligned (cur_qw_rem == 2): V4-8 signed, num=7 at qw 0x0040 with skipping CL=3, WL=2.
        cmd(0x01, 0, 0x0203),
        cmd(0x6E, 7, 0x0040),
        0x807F_FF01,
        0xFE02_817E,
        0x90A0_B0C0,
        0x1020_3040,
        0xF0E0_D0C0,
        0x0506_0708,
        0x8899_AABB,
        // Re-align and run aligned V4-8 signed, num=9 (2 full quads + 1 rem) with CL=3, WL=2.
        0,
        0,
        0,
        cmd(0x6E, 9, 0x0060),
        0x8001_FF7F,
        0x8102_FE7E,
        0x8203_FD7D,
        0x8304_FC7C,
        0x8405_FB7B,
        0x8506_FA7A,
        0x8607_F979,
        0x8708_F878,
        0x8809_F777,
    ];
    while !words.len().is_multiple_of(4) {
        words.push(0);
    }

    let mut qwords = Vec::with_capacity(words.len() / 4);
    let mut raw_bytes = Vec::with_capacity(words.len() * 4);
    for c in words.as_chunks::<4>().0 {
        qwords.push(qword(c[0], c[1], c[2], c[3]));
        for &w in c {
            raw_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }

    let mut ref_vif = Vif::new(VifUnit::Vif1);
    let mut ref_vu = vec![0x5Au8; 16 * 1024];
    let mut ref_pos = 0usize;
    let mut now = 0u64;
    while ref_pos < qwords.len() || ref_vif.fifo_len > 0 || ref_vif.cur_qw_rem > 0 {
        if ref_pos < qwords.len() {
            let moved = ref_vif.transfer_qwords(Direction::ToPeer, &mut qwords[ref_pos..], now);
            ref_pos += moved;
        }
        now += 32;
        ref_vif.catch_up(now);
        while let Some((act, mask)) = ref_vif.pop_action_with_mask() {
            if let VifAction::WriteVuData { qword_addr, value } = act {
                let off = (usize::from(qword_addr) & 0x03FF) * 16;
                for (lane, &w) in value.iter().enumerate() {
                    if ((mask >> lane) & 1) != 0 {
                        ref_vu[off + lane * 4..off + lane * 4 + 4]
                            .copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
    }

    let mut fast_vif = Vif::new(VifUnit::Vif1);
    let mut fast_vu = vec![0x5Au8; 16 * 1024];
    let mut fast_pos = 0usize;
    let mut fnow = 0u64;
    while fast_pos < qwords.len() || fast_vif.fifo_len > 0 || fast_vif.cur_qw_rem > 0 {
        if fast_pos < qwords.len() {
            let moved = fast_vif.push_bytes_fast(&raw_bytes[fast_pos * 16..]);
            fast_pos += moved;
        }
        fnow += 32;
        fast_vif.catch_up_direct(fnow, &mut fast_vu, |_, _, _| true);
    }

    assert_eq!(fast_vu, ref_vu, "16 KB VU1 memory diverged in bulk_unpack_direct");
    assert_eq!(fast_vif.read32(REG_STAT, fnow).0, ref_vif.read32(REG_STAT, now).0);
    assert_eq!(fast_vif.read32(REG_CYCLE, fnow).0, ref_vif.read32(REG_CYCLE, now).0);
}

#[test]
fn transfer_tag_upper_fast_matches_transfer_tag_upper() {
    // Parity check across empty cur_qw, cur_qw_rem == 1/2, FIFO backpressure,
    // pending DIRECT in cur_qw, split-tag DIRECT, and reverse FDR == 1.
    let mut a = Vif::new(VifUnit::Vif1);
    let mut b = Vif::new(VifUnit::Vif1);

    // 1. Empty cur_qw: both accept and produce identical cur_qw + cur_qw_rem.
    let u1 = upper64(cmd(0x01, 0, 0x0404), cmd(0x07, 0, 0x1234));
    assert_eq!(a.transfer_tag_upper(u1, 0), b.transfer_tag_upper_fast(u1));
    a.catch_up(10);
    b.catch_up(10);
    assert_eq!(a.read32(REG_CYCLE, 10).0, b.read32(REG_CYCLE, 10).0);
    assert_eq!(a.read32(REG_MARK, 10).0, b.read32(REG_MARK, 10).0);

    // 2. cur_qw_rem == 2 and cur_qw_rem == 1 mid-UNPACK.
    let mut pkt = [qword(cmd(0x6C, 2, 0x0002), 0x11, 0x22, 0x33)];
    assert_eq!(a.transfer_qwords(Direction::ToPeer, &mut pkt, 10), 1);
    assert_eq!(b.transfer_qwords(Direction::ToPeer, &mut pkt, 10), 1);
    a.catch_up(12);
    b.catch_up(12);
    let u2 = upper64(0x44, 0x55);
    assert!(a.transfer_tag_upper(u2, 12));
    assert!(b.transfer_tag_upper_fast(u2));
    assert_eq!(a.cur_qw, b.cur_qw);
    assert_eq!(a.cur_qw_rem, b.cur_qw_rem);

    a.catch_up(15);
    b.catch_up(15);
    let u3 = upper64(0x66, 0x77);
    assert!(a.transfer_tag_upper(u3, 15));
    assert!(b.transfer_tag_upper_fast(u3));
    assert_eq!(a.cur_qw, b.cur_qw);
    assert_eq!(a.cur_qw_rem, b.cur_qw_rem);

    // 3. Pending DIRECT command in cur_qw rejects on both.
    let mut da = Vif::new(VifUnit::Vif1);
    let mut db = Vif::new(VifUnit::Vif1);
    let mut hdr = [qword(0, 0, cmd(0x07, 0, 0xBEEF), cmd(0x50, 0, 1))];
    da.transfer_qwords(Direction::ToPeer, &mut hdr, 0);
    db.transfer_qwords(Direction::ToPeer, &mut hdr, 0);
    da.catch_up(2);
    db.catch_up(2);
    assert!(!da.transfer_tag_upper(u1, 2));
    assert!(!db.transfer_tag_upper_fast(u1));

    // 4. Reverse FDR == 1 rejects on both.
    let mut fa = Vif::new(VifUnit::Vif1);
    let mut fb = Vif::new(VifUnit::Vif1);
    fa.write32(REG_STAT, stat::FDR, 0);
    fb.write32(REG_STAT, stat::FDR, 0);
    assert!(!fa.transfer_tag_upper(u1, 1));
    assert!(!fb.transfer_tag_upper_fast(u1));
}

#[test]
fn catch_up_direct_inline_cmds_unaligned_and_odd_tail_unpacks_match_stepped() {
    // Differential test exercising:
    // - inline MSKPATH3, MARK, FLUSHE, FLUSH, FLUSHA, MPG, MSCAL, MSCNT, DIRECT
    // - unaligned cur_qw_rem (1, 2, 3) V4-32, V2-32, S-32, V4-16, V2-16, V4-8
    // - odd/remainder tails for V3-16 (3 vecs), V3-8 (5, 6, 7 vecs), S-16/V2-8/V4-5 (3 vecs), S-8 (5 vecs)
    // - WL=1, CL=3 const-stride and branchless uniform STMASK (DATA + ROW + COL + WP)
    let mut words: Vec<u32> = vec![
        cmd(0x06, 0, 0x8000), // MSKPATH3(true)
        cmd(0x07, 0, 0x4242), // MARK
        cmd(0x10, 0, 0),      // FLUSHE (vu idle)
        cmd(0x11, 0, 0),      // FLUSH (idle)
        cmd(0x13, 0, 0),      // FLUSHA (idle)
        // MPG 2 instructions (4 words) at byte addr 0x10
        cmd(0x4A, 2, 0x0002),
        0x1111_1111,
        0x2222_2222,
        0x3333_3333,
        0x4444_4444,
        // Setup STROW/STCOL/STMASK (lane0=DATA, lane1=ROW, lane2=COL, lane3=WP)
        cmd(0x30, 0, 0),
        0xAAAA_0001,
        0xAAAA_0002,
        0xAAAA_0003,
        0xAAAA_0004,
        cmd(0x31, 0, 0),
        0xCCCC_1234,
        0xCCCC_1234,
        0xCCCC_1234,
        0xCCCC_1234,
        cmd(0x20, 0, 0),
        0xE4E4_E4E4, // 0b11_10_01_00 repeated -> l0=0(DATA), l1=1(ROW), l2=2(COL), l3=3(WP)
        // STCYCL CL=3, WL=1 (const_stride = 3)
        cmd(0x01, 0, 0x0103),
        // Unaligned V4-32 unmasked (header at word 1 of qword -> cur_qw_rem == 2!)
        cmd(0x6C, 3, 0x0010),
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        // Masked V4-32 with uniform STMASK at odd alignment
        cmd(0x7C, 2, 0x0020),
        0x10,
        0x20,
        0x30,
        0x40,
        0x50,
        0x60,
        0x70,
        0x80,
        // Unaligned V4-16 signed + unsigned, unmasked + masked
        cmd(0x6D, 5, 0x0030),
        0xFFFE_0001,
        0x0004_FFFD,
        0x0005_0006,
        0x0007_0008,
        0x8001_7FFF,
        0x000A_000B,
        0x000C_000D,
        0x000E_000F,
        0x0010_0011,
        0x0012_0013,
        cmd(0x7D, 3, 0x4050),
        0x0102_0304,
        0x0506_0708,
        0x090A_0B0C,
        0x0D0E_0F10,
        0x1112_1314,
        0x1516_1718,
        // Unaligned V4-8 signed + masked
        cmd(0x7E, 7, 0x0070),
        0xFE_01_80_7F,
        0x02_03_04_05,
        0xF0_F1_F2_F3,
        0x11_22_33_44,
        0x55_66_77_88,
        0x99_AA_BB_CC,
        0xDD_EE_FF_00,
        // Odd V3-16 (3 vecs = 5 words) unmasked and masked
        cmd(0x69, 3, 0x00A0),
        0x0002_FFFF,
        0x0004_0003,
        0x0006_0005,
        0x0008_0007,
        0x0000_0009,
        cmd(0x79, 3, 0x40B0),
        0x0011_0010,
        0x0013_0012,
        0x0015_0014,
        0x0017_0016,
        0x0000_0018,
        // V3-8 with remainders 5, 6, 7 (non-filling)
        cmd(0x6A, 5, 0x00C0),
        0x04_03_02_01,
        0x08_07_06_05,
        0x0C_0B_0A_09,
        0x00_0F_0E_0D,
        cmd(0x7A, 6, 0x40E0),
        0x14_13_12_11,
        0x18_17_16_15,
        0x1C_1B_1A_19,
        0x20_1F_1E_1D,
        0x00_00_22_21,
        cmd(0x6A, 7, 0x0100),
        0x34_33_32_31,
        0x38_37_36_35,
        0x3C_3B_3A_39,
        0x40_3F_3E_3D,
        0x44_43_42_41,
        0x00_00_00_45,
        // Odd S-16 (3 vecs = 2 words), V2-8 (3 vecs), V4-5 (3 vecs), S-8 (5 vecs)
        cmd(0x61, 3, 0x0130),
        0x0002_FFFE,
        0x0000_0003,
        cmd(0x76, 3, 0x4140),
        0x04_03_02_01,
        0x00_00_06_05,
        cmd(0x6F, 3, 0x0150),
        0x83E0_001F,
        0x0000_7C00,
        cmd(0x72, 5, 0x0160),
        0xFC_02_FE_01,
        0x00_00_00_7F,
        // Unaligned V2-32 + S-32 + V2-16
        cmd(0x64, 3, 0x0180),
        0x101,
        0x102,
        0x103,
        0x104,
        0x105,
        0x106,
        cmd(0x60, 5, 0x0190),
        0x201,
        0x202,
        0x203,
        0x204,
        0x205,
        cmd(0x65, 5, 0x41A8),
        0x0002_0001,
        0x0004_0003,
        0x0006_0005,
        0x0008_0007,
        0x000A_0009,
        // MSCAL + MSCNT + MSKPATH3(false)
        cmd(0x14, 0, 0x0004),
        cmd(0x17, 0, 0),
        cmd(0x06, 0, 0x0000),
    ];
    while !words.len().is_multiple_of(4) {
        words.push(0);
    }
    // Append a 2-qword DIRECT packet aligned to a qword boundary.
    words.extend_from_slice(&[
        0,
        0,
        0,
        cmd(0x50, 0, 2),
        0xDEAD_0001,
        0xDEAD_0002,
        0xDEAD_0003,
        0xDEAD_0004,
        0xBEEF_0001,
        0xBEEF_0002,
        0xBEEF_0003,
        0xBEEF_0004,
    ]);

    let mut qwords = Vec::with_capacity(words.len() / 4);
    let mut raw_bytes = Vec::with_capacity(words.len() * 4);
    for c in words.as_chunks::<4>().0 {
        qwords.push(qword(c[0], c[1], c[2], c[3]));
        for &w in c {
            raw_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }

    // Reference stepped run.
    let mut ref_vif = Vif::new(VifUnit::Vif1);
    let mut ref_vu = vec![0x5Au8; 16 * 1024];
    let mut ref_actions: Vec<(VifAction, u64)> = Vec::new();
    let mut ref_pos = 0usize;
    let mut now = 0u64;
    while ref_pos < qwords.len()
        || ref_vif.fifo_len > 0
        || ref_vif.cur_qw_rem > 0
        || ref_vif.phase != CmdPhase::Idle
    {
        if ref_pos < qwords.len() {
            let moved = ref_vif.transfer_qwords(Direction::ToPeer, &mut qwords[ref_pos..], now);
            ref_pos += moved;
        }
        // Step 1 cycle at a time so VU completion after MSCAL/MSCNT is deterministic.
        now += 1;
        ref_vif.catch_up(now);
        while let Some((act, mask)) = ref_vif.pop_action_with_mask() {
            match act {
                VifAction::WriteVuData { qword_addr, value } => {
                    let off = (usize::from(qword_addr) & 0x03FF) * 16;
                    for (lane, &w) in value.iter().enumerate() {
                        if ((mask >> lane) & 1) != 0 {
                            ref_vu[off + lane * 4..off + lane * 4 + 4]
                                .copy_from_slice(&w.to_le_bytes());
                        }
                    }
                }
                VifAction::StartVu { .. } | VifAction::ContinueVu => {
                    ref_actions.push((act, now));
                    // Simulate VU completing immediately so subsequent MSCNT unblocks.
                    ref_vif.signals.vu_running = false;
                }
                other => ref_actions.push((other, now)),
            }
        }
    }

    // Fast path with varied chunk sizes (forcing partial-budget / WaitMscnt paths too).
    let mut fast_vif = Vif::new(VifUnit::Vif1);
    let mut fast_vu = vec![0x5Au8; 16 * 1024];
    let mut fast_actions: Vec<(VifAction, u64)> = Vec::new();
    let mut fast_pos = 0usize;
    let mut fnow = 0u64;
    let step_pattern = [17u64, 3, 29, 7, 11, 23];
    let mut step_idx = 0usize;
    while fast_pos < qwords.len()
        || fast_vif.fifo_len > 0
        || fast_vif.cur_qw_rem > 0
        || fast_vif.phase != CmdPhase::Idle
    {
        if fast_pos < qwords.len() {
            let moved = fast_vif.push_bytes_fast(&raw_bytes[fast_pos * 16..]);
            fast_pos += moved;
        }
        fnow += step_pattern[step_idx % step_pattern.len()];
        step_idx += 1;
        let mut saw_vu_cmd = false;
        fast_vif.catch_up_direct(fnow, &mut fast_vu, |act, _mask, at| match act {
            VifAction::StartVu { .. } | VifAction::ContinueVu => {
                saw_vu_cmd = true;
                false
            }
            other => {
                fast_actions.push((other, at));
                true
            }
        });
        if saw_vu_cmd {
            while let Some((act, _)) = fast_vif.pop_action_with_mask() {
                fast_actions.push((act, fast_vif.at));
                if matches!(act, VifAction::StartVu { .. } | VifAction::ContinueVu) {
                    fast_vif.signals.vu_running = false;
                }
            }
        }
    }

    assert_eq!(fast_vu, ref_vu, "VU1 memory diverged between catch_up_direct and stepped");
    assert_eq!(
        fast_actions.iter().map(|(a, _)| *a).collect::<Vec<_>>(),
        ref_actions.iter().map(|(a, _)| *a).collect::<Vec<_>>(),
        "non-data VIF actions diverged"
    );
    assert_eq!(fast_vif.read32(REG_MARK, fnow).0, ref_vif.read32(REG_MARK, now).0);
    assert_eq!(fast_vif.read32(REG_CYCLE, fnow).0, ref_vif.read32(REG_CYCLE, now).0);
    assert_eq!(fast_vif.read32(REG_STAT, fnow).0, ref_vif.read32(REG_STAT, now).0);
}

#[test]
fn catch_up_direct_streaming_mpg_direct_and_chained_unpacks_match_stepped() {
    // Differential test exercising:
    // 1. Aligned + unaligned MPG microcode uploads written straight into `vu_code`
    // 2. Contiguous DIRECT PATH2 slices delivered via `on_path2_words`
    // 3. Back-to-back Idle -> UNPACK -> Idle chaining without outer re-entry
    let mut words: Vec<u32> = Vec::new();
    // STCYCL CL=1 WL=1
    words.push(cmd(0x01, 0, 0x0101));
    // First small UNPACK V4-32 (2 qwords at addr 0)
    words.push(cmd(0x6C, 2, 0x0000));
    for i in 0..8u32 {
        words.push(0x1000_0000 + i);
    }
    // Second chained UNPACK V4-32 (1 qword at addr 4) right after first
    words.push(cmd(0x6C, 1, 0x0004));
    for i in 0..4u32 {
        words.push(0x2000_0000 + i);
    }
    // MPG: 5 instructions (10 words) starting at byte addr 0x3FF0 (wraps 16 KiB VU1 code!)
    words.push(cmd(0x4A, 5, 0x07FE));
    for i in 0..10u32 {
        words.push(0xCAFE_0000 + i);
    }
    // Pad to qword boundary, then DIRECT 3 qwords to PATH2
    while !words.len().is_multiple_of(4) {
        words.push(0);
    }
    if let Some(last) = words.last_mut() {
        *last = cmd(0x50, 0, 3);
    }
    for i in 0..12u32 {
        words.push(0xBEEF_0000 + i);
    }
    while !words.len().is_multiple_of(4) {
        words.push(0);
    }

    let qwords: Vec<u128> =
        words.as_chunks::<4>().0.iter().map(|w| qword(w[0], w[1], w[2], w[3])).collect();
    let mut raw_bytes = Vec::with_capacity(qwords.len() * 16);
    for &q in &qwords {
        raw_bytes.extend_from_slice(&q.to_le_bytes());
    }

    // Reference: cycle-stepped `Timed::catch_up`.
    let mut ref_vif = Vif::new(VifUnit::Vif1);
    let mut ref_vu_data = vec![0u8; 16 * 1024];
    let mut ref_vu_code = vec![0u8; 16 * 1024];
    let mut ref_p2: Vec<[u32; 4]> = Vec::new();
    let mut now = 0u64;
    let mut pos = 0usize;
    for _ in 0..200 {
        if pos < qwords.len() {
            let mut tmp = qwords[pos..].to_vec();
            pos += ref_vif.transfer_qwords(Direction::ToPeer, &mut tmp, now);
        }
        now += 7;
        ref_vif.catch_up(now);
        while let Some((act, mask)) = ref_vif.pop_action_with_mask() {
            match act {
                VifAction::WriteVuData { qword_addr, value } => {
                    let off = (usize::from(qword_addr) & 0x3FF) * 16;
                    for (lane, &w) in value.iter().enumerate() {
                        if (mask & (1 << lane)) != 0 {
                            ref_vu_data[off + lane * 4..off + lane * 4 + 4]
                                .copy_from_slice(&w.to_le_bytes());
                        }
                    }
                }
                VifAction::WriteVuCode { byte_addr, word } => {
                    let off = (usize::from(byte_addr) & !3) % ref_vu_code.len();
                    ref_vu_code[off..off + 4].copy_from_slice(&word.to_le_bytes());
                }
                VifAction::Path2Qword(qw) => ref_p2.push(qw),
                _ => {}
            }
        }
    }

    struct TestSink {
        p2: Vec<[u32; 4]>,
    }
    impl crate::VifDirectSink for TestSink {
        fn on_path2_words(&mut self, qwords: &[[u32; 4]], _at: u64) -> usize {
            self.p2.extend_from_slice(qwords);
            qwords.len()
        }
        fn on_action(&mut self, action: VifAction, _mask: u8, _at: u64) -> bool {
            if let VifAction::Path2Qword(qw) = action {
                self.p2.push(qw);
            }
            true
        }
    }

    // Fast path: `catch_up_direct_streaming`.
    let mut fast_vif = Vif::new(VifUnit::Vif1);
    let mut fast_vu_data = vec![0u8; 16 * 1024];
    let mut fast_vu_code = vec![0u8; 16 * 1024];
    let mut sink = TestSink { p2: Vec::new() };
    let mut saw_code_written = false;
    let mut fnow = 0u64;
    let mut fpos = 0usize;
    for _ in 0..200 {
        if fpos < qwords.len() {
            fpos += fast_vif.push_bytes_fast(&raw_bytes[fpos * 16..]);
        }
        fnow += 7;
        saw_code_written |= fast_vif.catch_up_direct_streaming(
            fnow,
            &mut fast_vu_data,
            &mut fast_vu_code,
            &mut sink,
        );
    }

    assert!(saw_code_written);
    assert_eq!(fast_vu_data, ref_vu_data);
    assert_eq!(fast_vu_code, ref_vu_code);
    assert_eq!(sink.p2, ref_p2);
    assert_eq!(fast_vif.read32(REG_STAT, fnow).0, ref_vif.read32(REG_STAT, now).0);
}

#[test]
fn bulk_unpack_direct_quadword_batched_v4_32_v3_32_v2_32_s32_v2_16_v3_16_match_stepped() {
    // Exercise unmasked contiguous V4-32 (including VU1 16 KiB wraparound at 0x3FB..0x004)
    // and quadword-batched V3-32, V2-32, S32, V2-16, and V3-16 (both signed and unsigned,
    // aligned and with odd tail remainders).
    let mut words: Vec<u32> = vec![
        // STCYCL CL=1, WL=1
        cmd(0x01, 0, 0x0101),
        0,
        0,
        // Aligned V4-32 num=10 wrapping across VU1 1024-qw boundary (0x03FB..0x0004).
        cmd(0x6C, 10, 0x03FB),
    ];
    for i in 0..40u32 {
        words.push(0x1000_0000 + i * 0x0101);
    }
    // Re-align and run V3-32 num=9 (2 full 3-qw quads + 1 rem) at 0x0020.
    words.extend_from_slice(&[0, 0, 0, cmd(0x68, 9, 0x0020)]);
    for i in 0..27u32 {
        words.push(0x2000_0000 + i * 17);
    }
    // Align to qword boundary, then V2-32 num=7 (3 pairs + 1 rem) at 0x0040.
    while (words.len() % 4) != 3 {
        words.push(0);
    }
    words.push(cmd(0x64, 7, 0x0040));
    for i in 0..14u32 {
        words.push(0x3000_0000 + i * 29);
    }
    // Align, then S32 num=9 (2 quads + 1 rem) at 0x0060.
    while (words.len() % 4) != 3 {
        words.push(0);
    }
    words.push(cmd(0x60, 9, 0x0060));
    for i in 0..9u32 {
        words.push(0x4000_0000 + i * 31);
    }
    // Align, then V2-16 signed num=11 (2 quads + 3 rem) at 0x0080.
    while (words.len() % 4) != 3 {
        words.push(0);
    }
    words.push(cmd(0x65, 11, 0x0080));
    for i in 0..11u32 {
        words.push(0x8000_7FFF ^ (i * 0x1111_0101));
    }
    // Align, then V3-16 unsigned num=19 (2 blocks of 8 + 1 pair + 1 tail) at 0x00A0.
    while (words.len() % 4) != 3 {
        words.push(0);
    }
    words.push(cmd(0x69, 19, 0x40A0));
    for i in 0..29u32 {
        words.push(0xF001_8002 ^ (i * 0x0305_070B));
    }
    while !words.len().is_multiple_of(4) {
        words.push(0);
    }

    let mut qwords = Vec::with_capacity(words.len() / 4);
    let mut raw_bytes = Vec::with_capacity(words.len() * 4);
    for c in words.as_chunks::<4>().0 {
        qwords.push(qword(c[0], c[1], c[2], c[3]));
        for &w in c {
            raw_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }

    let mut ref_vif = Vif::new(VifUnit::Vif1);
    let mut ref_vu = vec![0xA5u8; 16 * 1024];
    let mut ref_pos = 0usize;
    let mut now = 0u64;
    while ref_pos < qwords.len() || ref_vif.fifo_len > 0 || ref_vif.cur_qw_rem > 0 {
        if ref_pos < qwords.len() {
            ref_pos += ref_vif.transfer_qwords(Direction::ToPeer, &mut qwords[ref_pos..], now);
        }
        now += 40;
        ref_vif.catch_up(now);
        while let Some((act, mask)) = ref_vif.pop_action_with_mask() {
            if let VifAction::WriteVuData { qword_addr, value } = act {
                let off = (usize::from(qword_addr) & 0x03FF) * 16;
                for (lane, &w) in value.iter().enumerate() {
                    if ((mask >> lane) & 1) != 0 {
                        ref_vu[off + lane * 4..off + lane * 4 + 4]
                            .copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
        }
    }

    struct NoopSink;
    impl crate::VifDirectSink for NoopSink {
        fn on_path2_words(&mut self, _qwords: &[[u32; 4]], _at: u64) -> usize {
            0
        }
        fn on_action(&mut self, _action: VifAction, _mask: u8, _at: u64) -> bool {
            true
        }
    }

    let mut fast_vif = Vif::new(VifUnit::Vif1);
    let mut fast_vu = vec![0xA5u8; 16 * 1024];
    let mut fast_code = vec![0u8; 16 * 1024];
    let mut fpos = 0usize;
    let mut fnow = 0u64;
    let mut sink = NoopSink;
    while fpos < qwords.len() || fast_vif.fifo_len > 0 || fast_vif.cur_qw_rem > 0 {
        if fpos < qwords.len() {
            fpos += fast_vif.push_bytes_fast(&raw_bytes[fpos * 16..]);
        }
        fnow += 40;
        fast_vif.catch_up_direct_streaming(fnow, &mut fast_vu, &mut fast_code, &mut sink);
    }

    assert_eq!(fast_vu, ref_vu);
    assert_eq!(fast_vif.read32(REG_STAT, fnow).0, ref_vif.read32(REG_STAT, now).0);
}

/// Commands that [`Vif::run_stream`] takes, with their data, in an arbitrary order.
fn stream_of_commands(next: &mut impl FnMut(u32) -> u32) -> Vec<u8> {
    let mut words = Vec::new();
    let (mut cl, mut wl) = (0, 0);
    while words.len() < 1200 {
        let immediate = next(1 << 16);
        match next(20) {
            0..=2 => words.push(0),
            3 => words.push(0x0200_0000 | immediate),
            4 => words.push(0x0300_0000 | immediate),
            5 => words.push(0x0400_0000 | immediate),
            6 => words.push(0x0500_0000 | (next(8) == 0) as u32),
            7 => words.push(0x0700_0000 | immediate),
            8 => words.extend([
                0x2000_0000,
                [0, 0xC0C0_C0C0, 0x1212_1212, 0x1B2D_4E93][next(4) as usize],
            ]),
            9 => words.extend([0x3000_0000, next(!0), next(!0), next(!0), next(!0)]),
            10 => {
                let c = next(!0);
                words.extend([0x3100_0000, c, c, c, if next(2) == 0 { c } else { !c }]);
            }
            11..=13 => {
                (cl, wl) =
                    [(1, 1), (4, 4), (4, 1), (3, 2), (5, 1), (2, 3), (4, 0)][next(7) as usize];
                words.push(0x0100_0000 | (u32::from(wl) << 8) | u32::from(cl));
            }
            _ => {
                let nibble = [0u32, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 15][next(13) as usize];
                let most = if next(4) == 0 { 255 } else { 20 };
                let count = 1 + next(most);
                let masked = (next(4) == 0) as u32 * 0x10;
                words.push((0x60 | masked | nibble) << 24 | count << 16 | immediate);
                let fmt = crate::unpack::UnpackFormat::from_low_nibble(nibble as u8).unwrap();
                let data =
                    crate::unpack::UnpackState::start(fmt, false, false, 0, count as u16, cl, wl);
                words.extend((0..data.remaining_words).map(|_| next(!0)));
            }
        }
    }
    words.truncate(1200);
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// A [`Vif`] without what no later command can see.
fn without_leftovers(vif: &Vif) -> Vif {
    let mut v = vif.clone();
    let live = |i: usize| (i + 16 - usize::from(vif.fifo_head)) % 16 < usize::from(vif.fifo_len);
    for (i, qw) in v.fifo.iter_mut().enumerate().filter(|(i, _)| !live(*i)) {
        *qw = [i as u32; 4];
    }
    v.cur_qw[..4 - usize::from(vif.cur_qw_rem)].fill(0);
    v.unpack.buf[usize::from(vif.unpack.buf_len)..].fill(0);
    v.unpack.word_bytes[..4 - usize::from(vif.unpack.word_rem)].fill(0);
    if v.phase != CmdPhase::Unpack {
        v.unpack = Default::default();
    }
    v
}

#[test]
fn a_stream_is_the_same_as_filling_the_fifo_step_by_step() {
    struct NoSink;
    impl VifDirectSink for NoSink {
        fn on_path2_words(&mut self, _: &[[u32; 4]], _: Cycle) -> usize {
            unreachable!("no DIRECT")
        }
        fn on_action(&mut self, _: VifAction, _: u8, _: Cycle) -> bool {
            unreachable!("nothing but registers and memory")
        }
    }
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move |below: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 32) % u64::from(below)) as u32
    };
    let (mut cycles, mut refills, mut formats) = (0, 0, std::collections::BTreeSet::new());
    for round in 0..600 {
        let input = stream_of_commands(&mut next);
        let mut vif = Vif::new(VifUnit::Vif1);
        let mut data = vec![0xAAu8; 0x4000];
        let mut at = 0;
        while at < input.len() {
            // A command that does not exist stops VIF1 until `FBRST`.
            assert_eq!(vif.stat & (stat::ER0 | stat::ER1), 0, "round {round}");
            let room = vif.fifo_free_qwords();
            at += vif.push_bytes_fast(&input[at..][..(input.len() - at).min(room * 16)]) * 16;
            if vif.can_stream() {
                let ready = if vif.fifo_len == 16 { next(60) as usize * 16 } else { 0 };
                let more = &input[at..][..ready.min(input.len() - at)];
                let limit = 1 + Cycle::from(next(400));
                let (mut fast, mut fast_data) = (vif.clone(), data.clone());
                let (took, refill) = fast.run_stream(
                    more,
                    limit,
                    fast_data.as_chunks_mut::<16>().0.try_into().unwrap(),
                );
                assert!(fast.at <= vif.at + limit && fast.at <= refill, "round {round}");
                let (mut slow, mut slow_data) = (vif.clone(), data.clone());
                let mut fed = 0;
                let mut step = slow.at + refill_cycles(slow.fifo_len);
                while step < fast.at {
                    slow.catch_up_direct_streaming(step, &mut slow_data, &mut [], &mut NoSink);
                    fed += slow.push_bytes_fast(&more[fed..]) * 16;
                    step += refill_cycles(slow.fifo_len);
                    refills += 1;
                }
                slow.catch_up_direct_streaming(fast.at, &mut slow_data, &mut [], &mut NoSink);
                assert_eq!((took * 16, refill), (fed, step), "round {round}");
                assert!(fast_data == slow_data, "round {round}: VU memory");
                assert_eq!(without_leftovers(&fast), without_leftovers(&slow), "round {round}");
                cycles += fast.at - vif.at;
                if fast.at > vif.at {
                    formats.insert((fast.unpack.fmt_nibble, fast.unpack.masked));
                }
                (vif, data) = (fast, fast_data);
                at += took * 16;
            }
            // Past what a stream leaves alone, and to any place within a quadword.
            let to = vif.at + 1 + Cycle::from(next(24));
            vif.catch_up_direct_streaming(to, &mut data, &mut [], &mut NoSink);
        }
    }
    assert!(cycles > 200_000 && refills > 5_000, "{cycles} cycles, {refills} refills");
    assert_eq!(formats.len(), 26);
}

struct TakesAll;

impl VifDirectSink for TakesAll {
    fn on_path2_words(&mut self, qwords: &[[u32; 4]], _: Cycle) -> usize {
        qwords.len()
    }
    fn on_action(&mut self, _: VifAction, _: u8, _: Cycle) -> bool {
        true
    }
}

#[test]
fn an_unpack_with_nothing_left_does_not_hold_the_stream() {
    let mut vif = Vif::new(VifUnit::Vif1);
    let mut memory = [[0; 16]; 1024];
    vif.phase = CmdPhase::Unpack;
    vif.unpack.wl = 1;
    vif.unpack.cl = 1;
    vif.push_bytes_fast(&[0; 32]);
    assert!(vif.can_stream());
    vif.run_stream(&[], 100, &mut memory);
    vif.catch_up_direct_streaming(vif.at + 1, memory.as_flattened_mut(), &mut [], &mut TakesAll);
    assert_eq!(vif.phase, CmdPhase::Idle);
}

#[test]
fn any_words_in_any_cuts_come_to_an_end() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |below: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 32) % u64::from(below)) as u32
    };
    let (mut streamed, mut stalls) = (0, 0);
    for round in 0..2000 {
        // From commands that fit together to words that mean nothing.
        let mut input = stream_of_commands(&mut next);
        let one_in = [2, 8, 40, 400][round % 4];
        for word in input.as_chunks_mut::<4>().0 {
            if next(one_in) == 0 {
                *word = next(!0).to_le_bytes();
            }
        }
        let mut vif = Vif::new(VifUnit::Vif1);
        if round % 8 >= 4 {
            // Commands that do not exist are passed over.
            vif.write32(REG_ERR, err::ME1, 0);
        }
        let mut data = vec![0u8; 0x4000];
        let mut code = vec![0u8; 0x4000];
        let (mut fed, mut turns) = (0, 0);
        while fed < input.len() || vif.fifo_len > 0 {
            turns += 1;
            assert!(
                turns < 100_000,
                "round {round} does not end: {:?} {:08X}",
                vif.phase,
                vif.code
            );
            // What it waits for comes at some time.
            vif.signals.vu_running &= next(3) == 0;
            vif.signals.gif_path2_ready = next(3) != 0;
            if vif.stat & stat::STALL_MASK != 0 {
                stalls += 1;
                vif.write32(REG_FBRST, fbrst::STC, vif.at);
            }
            let room = vif.fifo_free_qwords() * 16;
            fed += vif.push_bytes_fast(&input[fed..][..(input.len() - fed).min(room)]) * 16;
            let from = vif.at;
            if vif.can_stream() {
                let ready = if vif.fifo_len == 16 { next(60) as usize * 16 } else { 0 };
                let more = &input[fed..][..ready.min(input.len() - fed)];
                let limit = 1 + Cycle::from(next(400));
                let memory = data.as_chunks_mut::<16>().0.try_into().unwrap();
                let (took, _) = vif.run_stream(more, limit, memory);
                assert!((from..=from + limit).contains(&vif.at), "round {round}");
                streamed += vif.at - from;
                fed += took * 16;
            }
            let to = vif.at + 1 + Cycle::from(next(24));
            vif.catch_up_direct_streaming(to, &mut data, &mut code, &mut TakesAll);
        }
    }
    assert!(streamed > 100_000 && stalls > 1_000, "{streamed} cycles, {stalls} stalls");
}
