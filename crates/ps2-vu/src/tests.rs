//! Unit tests for `ps2-vu`, each citing its ps2tek (`1c91660`) section.

use forge_state::StateIo;
use ps2_types::bus::Device;
use ps2_types::irq::EeIrq;
use ps2_types::sched::{NEVER, Timed, lazy_matches_stepped};

use crate::float::{
    MAX_MAGNITUDE, NEG_ZERO, ONE, POS_ZERO, ps2_add, ps2_div, ps2_ftoi, ps2_itof, ps2_mul,
    ps2_rsqrt, ps2_sqrt, ps2_sub,
};
use crate::isa::{Bc, Cop2Instr, EfuOp, FieldMask, LowerOp, UpperCtrl, UpperOp, decode_cop2};
use crate::{Cop2, Cop2Outcome, Unit, Vu, Vus};

fn f(v: f32) -> u32 {
    v.to_bits()
}

/// Encodes a micro-mode upper `ADD` (`fd = fs + ft`) word with optional control bits.
fn enc_upper_add(ctrl: UpperCtrl, dest: FieldMask, fd: u8, fs: u8, ft: u8) -> u32 {
    ctrl.to_bits()
        | (u32::from(dest.0) << 21)
        | (u32::from(ft & 0x1F) << 16)
        | (u32::from(fs & 0x1F) << 11)
        | (u32::from(fd & 0x1F) << 6)
        | 0x28
}

/// Encodes a micro-mode upper `ADDi` (`fd = fs + I`) word with optional control bits.
fn enc_upper_addi(ctrl: UpperCtrl, dest: FieldMask, fd: u8, fs: u8) -> u32 {
    ctrl.to_bits()
        | (u32::from(dest.0) << 21)
        | (u32::from(fs & 0x1F) << 11)
        | (u32::from(fd & 0x1F) << 6)
        | 0x22
}

/// Encodes a micro-mode upper `NOP` (Special2 opcode `0x2F`: `fhi = 0x0B, flo = 0x03`).
fn enc_upper_nop(ctrl: UpperCtrl) -> u32 {
    ctrl.to_bits() | (0x0B << 6) | 0x3F
}

/// Encodes an EE COP2 instruction word (`opcode = 0x12`).
fn enc_cop2(fmt: u8, rt: u8, rd: u8, sa: u8, func: u8) -> u32 {
    (0x12 << 26)
        | (u32::from(fmt & 0x1F) << 21)
        | (u32::from(rt & 0x1F) << 16)
        | (u32::from(rd & 0x1F) << 11)
        | (u32::from(sa & 0x1F) << 6)
        | u32::from(func & 0x3F)
}

#[test]
fn the_saved_layout_of_the_vector_units_is_pinned() {
    let mut io = StateIo::probe();
    Vus::default().state_section(&mut io);

    let xgkick_qwords = "4,".repeat(16 * 4);
    let vu = format!(
        "1,8,seq(1,)seq(1,){}{}{}{}{}{}{}{}1,2,1,4,1,1,2,1,{}1,1,1,2,2,4,8,",
        "4,".repeat(32 * 4),
        "2,".repeat(16),
        "4,".repeat(8),
        "2,2,2,4,2,1,1,1,2,1,",
        "1,1,1,".repeat(6),
        "1,1,2,1,1,".repeat(4),
        "1,1,4,1,1,",
        "1,1,4,",
        xgkick_qwords,
    );
    assert_eq!(io.shape(), format!("VU  v1{{{vu}{vu}}}"));
}

#[test]
fn vector_units_roundtrip_through_savestate_without_loss() {
    let mut vus = Vus::new();
    vus.vu0.vf[3] = [f(1.5), f(-2.25), f(3.0), f(4.5)];
    vus.vu0.vi[5] = 0x1234;
    vus.vu0.q = f(0.5);
    vus.vu1.p = f(2.0);
    vus.vu1.tpc = 0x40;
    vus.vu1.running = true;

    let mut save = StateIo::save();
    vus.state_section(&mut save);
    let bytes = save.into_bytes();

    let mut loaded = Vus::default();
    let mut load = StateIo::load(bytes);
    loaded.state_section(&mut load);
    assert_eq!(load.failed(), None);
    assert_eq!(loaded, vus);
}

#[test]
fn ps2_float_flushes_denormals_treats_exp_255_as_finite_and_truncates_toward_zero() {
    // Source: ps2tek (1c91660), "EE COP1 Floating Point Format".
    // Denormal (exp = 0, mant = 1) flushes to zero on arithmetic.
    let (res, fl) = ps2_add(0x0000_0001, ONE);
    assert_eq!(res, ONE);
    assert!(!fl.zero && !fl.overflow && !fl.underflow);

    // Exponent 0xFF is finite (2^128), NOT NaN or Infinity.
    let exp255 = 0x7F80_0000u32; // 1.0 * 2^128
    let (half, fl_half) = ps2_mul(exp255, f(0.5));
    assert_eq!(half, 0x7F00_0000); // 1.0 * 2^127
    assert!(!fl_half.overflow);

    // Exponent 0xFF result sets MAC overflow flag O.
    let (ov, fl_ov) = ps2_mul(0x7F00_0000, f(2.0));
    assert_eq!(ov, 0x7F80_0000);
    assert!(fl_ov.overflow && !fl_ov.zero);

    // Round-towards-zero: 1.0 - 2^-30 truncates down by 1 ULP to 0x3F7F_FFFF.
    let tiny = 0x3080_0000u32; // 2^-30
    let (sub, _) = ps2_sub(ONE, tiny);
    assert_eq!(sub, 0x3F7F_FFFF);

    // Fixed-point conversions round-trip exact values.
    assert_eq!(ps2_itof(16, 4), ONE);
    assert_eq!(ps2_ftoi(ONE, 12), 4096);
    assert_eq!(ps2_ftoi(f(-1.75), 0), (-1i32) as u32);
}

#[test]
fn fdiv_sets_invalid_and_div_zero_flags_as_documented() {
    // Source: ps2tek (1c91660), "VU Registers", "Status Flags".
    let (q_zero_div_zero, fl_zz) = ps2_div(POS_ZERO, POS_ZERO);
    assert_eq!(q_zero_div_zero, MAX_MAGNITUDE);
    assert!(fl_zz.invalid && !fl_zz.div_zero);

    let (q_x_div_zero, fl_xz) = ps2_div(f(-2.0), POS_ZERO);
    assert_eq!(q_x_div_zero, 0x8000_0000 | MAX_MAGNITUDE);
    assert!(!fl_xz.invalid && fl_xz.div_zero);

    let (_, fl_sqrt_neg) = ps2_sqrt(f(-4.0));
    assert!(fl_sqrt_neg.invalid && !fl_sqrt_neg.div_zero);

    let (q_sqrt, fl_sqrt) = ps2_sqrt(f(9.0));
    assert_eq!(q_sqrt, f(3.0));
    assert!(!fl_sqrt.invalid && !fl_sqrt.div_zero);

    let (q_rsqrt, fl_rsqrt) = ps2_rsqrt(f(6.0), f(4.0));
    assert_eq!(q_rsqrt, f(3.0));
    assert!(!fl_rsqrt.invalid && !fl_rsqrt.div_zero);

    let (_, fl_rsqrt_zero) = ps2_rsqrt(ONE, NEG_ZERO);
    assert!(!fl_rsqrt_zero.invalid && fl_rsqrt_zero.div_zero);
}

#[test]
fn vf00_and_vi00_are_hardwired_and_ignore_writes() {
    // Source: ps2tek (1c91660), "VU Registers".
    let mut vu = Vu::new(Unit::Vu0);
    vu.write_vf(0, FieldMask::XYZW, [f(9.0); 4]);
    vu.write_vi(0, 0x5555);
    assert_eq!(vu.read_vf(0), [POS_ZERO, POS_ZERO, POS_ZERO, ONE]);
    assert_eq!(vu.read_vi(0), 0);
}

#[test]
fn fmac_raw_hazard_stalls_three_cycles_only_on_overlapping_vf_fields() {
    // Source: ps2tek (1c91660), "VU Pipelining", "FMAC Pipeline".
    let mut vu = Vu::new(Unit::Vu0);
    vu.running = true;
    vu.vf[2] = [f(1.0), f(2.0), f(3.0), f(4.0)];

    // Cycle 0: write vf01.y = vf02.y + vf02.y.
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Add { dest: FieldMask::Y, fd: 1, fs: 2, ft: 2 },
        LowerOp::Nop,
    ));

    // Cycle 1: reading vf01.x (non-overlapping field) must NOT stall.
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Add { dest: FieldMask::X, fd: 3, fs: 1, ft: 2 },
        LowerOp::Nop,
    ));

    // Cycles 2 and 3: reading vf01.y stalls for remaining 2 cycles of the 3-cycle hazard.
    let read_y = UpperOp::Add { dest: FieldMask::Y, fd: 4, fs: 1, ft: 2 };
    assert!(!vu.step_typed(UpperCtrl::default(), read_y, LowerOp::Nop));
    assert!(!vu.step_typed(UpperCtrl::default(), read_y, LowerOp::Nop));
    // Cycle 4: hazard cleared, issues immediately.
    assert!(vu.step_typed(UpperCtrl::default(), read_y, LowerOp::Nop));
    assert_eq!(vu.vf[4][1], f(6.0));
}

#[test]
fn mac_and_clip_flags_take_four_cycles_to_become_visible() {
    // Source: ps2tek (1c91660), "VU Registers" ("MAC Flags", "Clip Flags").
    let mut vu = Vu::new(Unit::Vu0);
    vu.running = true;
    vu.vf[1] = [f(-1.0), f(0.0), f(2.0), f(1.0)];
    vu.vf[2] = [f(0.0), f(0.0), f(-2.0), f(0.0)];
    vu.vi[1] = 0xFFFF;

    // Cycle 0: ADD vf3, vf1, vf2 -> x=-1 (S), y=0 (Z), z=0 (Z), w=1 (none).
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Add { dest: FieldMask::XYZW, fd: 3, fs: 1, ft: 2 },
        LowerOp::Nop,
    ));
    // Cycle 1: CLIP vf1, vf1 -> x=-1, y=0, z=2 against |w|=1 => +z (bit 4) set.
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Clip { fs: 1, ft: 1 },
        LowerOp::Fmand { it: 2, is: 1 },
    ));
    // After 1 cycle, FMAND still reads old MAC flags (0).
    assert_eq!(vu.read_vi(2), 0);

    // Cycles 2 and 3: MAC flags still delayed.
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Fmand { it: 2, is: 1 }));
    assert_eq!(vu.read_vi(2), 0);
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Fmand { it: 2, is: 1 }));
    assert_eq!(vu.read_vi(2), 0);

    // Cycle 4 (4 cycles after cycle 0): MAC flags are now visible to FMAND!
    // Expected: Sx (bit 7 = 0x0080) | Zy (bit 2 = 0x0004) | Zz (bit 1 = 0x0002) = 0x0086.
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Fmand { it: 2, is: 1 }));
    assert_eq!(vu.read_vi(2), 0x0086);
    // Status Z (bit 0), S (bit 1), ZS (bit 6), SS (bit 7) set.
    assert_eq!(vu.status_flags & 0x00CF, 0x00C3);

    // Cycle 5 (4 cycles after cycle 1): CLIP flag (+z = 0x10) has committed.
    assert_eq!(vu.clip_flags, 0x10);
}

#[test]
fn fdiv_has_7_cycle_div_and_13_cycle_rsqrt_latency_and_returns_old_q_in_flight() {
    // Source: ps2tek (1c91660), "VU Pipelining", "FDIV Pipeline".
    let mut vu = Vu::new(Unit::Vu0);
    vu.running = true;
    vu.q = f(99.0);
    vu.vf[1] = [f(10.0), f(2.0), f(9.0), ONE];

    // Cycle 0: issue DIV Q = vf1.x / vf1.y = 5.0 (7 cycles).
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Div { fs: 1, fsf: Bc::X, ft: 1, ftf: Bc::Y },
    ));
    // Cycle 1: reading Q mid-flight via ADDq sees old Q (99.0).
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::AddQ { dest: FieldMask::X, fd: 2, fs: 0 },
        LowerOp::Nop,
    ));
    assert_eq!(vu.vf[2][0], f(99.0));

    // Remaining 5 cycles of DIV stall WAITQ (6 total max stall minus 1 cycle already spent).
    let mut waitq_stalls = 0;
    while !vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::WaitQ) {
        waitq_stalls += 1;
    }
    assert_eq!(waitq_stalls, 5);
    assert_eq!(vu.q, f(5.0));

    // RSQRT has 13-cycle latency (max stall 12 cycles when immediately followed by WAITQ).
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Rsqrt { fs: 1, fsf: Bc::X, ft: 1, ftf: Bc::Z },
    ));
    let mut rsqrt_stalls = 0;
    while !vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::WaitQ) {
        rsqrt_stalls += 1;
    }
    assert_eq!(rsqrt_stalls, 12);
}

#[test]
fn vu1_efu_latencies_match_ps2tek_and_stall_one_cycle_less_than_fdiv() {
    // Source: ps2tek (1c91660), "VU Pipelining", "EFU Pipeline".
    let cases = [
        (EfuOp::Eatan, 54u8),
        (EfuOp::EatanXy, 54),
        (EfuOp::EatanXz, 54),
        (EfuOp::Eexp, 44),
        (EfuOp::Eleng, 18),
        (EfuOp::Ercpr, 12),
        (EfuOp::Erleng, 24),
        (EfuOp::Ersadd, 18),
        (EfuOp::Ersqrt, 18),
        (EfuOp::Esadd, 11),
        (EfuOp::Esin, 29),
        (EfuOp::Esqrt, 12),
        (EfuOp::Esum, 12),
    ];

    for (op, expected_latency) in cases {
        assert_eq!(op.latency(), expected_latency);
        let mut vu = Vu::new(Unit::Vu1);
        vu.running = true;
        vu.vf[1] = [f(1.0), f(2.0), f(2.0), f(3.0)];

        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::Nop,
            LowerOp::Efu { op, fs: 1, fsf: Bc::X },
        ));
        let mut stalls = 0u8;
        while !vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::WaitP) {
            stalls += 1;
        }
        // Writeback stage does not stall (ps2tek: "one cycle less than usual").
        assert_eq!(stalls, expected_latency - 2, "{op:?}");
    }
}

#[test]
fn vu1_xgkick_streams_path1_and_second_xgkick_stalls_the_following_instruction() {
    // Source: ps2tek (1c91660), "VU Pipelining" ("XGKICK Pipeline") and "GIFtags".
    let mut vu = Vu::new(Unit::Vu1);
    vu.running = true;

    // Packet 1 at qword 0: PACKED, EOP=1, NLOOP=2, NREGS=1 => 1 tag + 2 data qwords = 3 qwords.
    let tag1_lo: u64 = 2 | (1 << 15) | (1u64 << 60);
    vu.write_data_qword(0, [tag1_lo as u32, (tag1_lo >> 32) as u32, 0x0E, 0]);
    vu.write_data_qword(1, [0x1111, 0, 0, 0]);
    vu.write_data_qword(2, [0x2222, 0, 0, 0]);

    // Packet 2 at qword 4: NLOOP=0, EOP=1 => 1 tag qword only.
    let tag2_lo: u64 = 1 << 15;
    vu.write_data_qword(4, [tag2_lo as u32, (tag2_lo >> 32) as u32, 0, 0]);

    vu.vi[1] = 0;
    vu.vi[2] = 4;

    // Cycle 0: first XGKICK starts Packet 1 and streams qword 0 (tag).
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::XgKick { is: 1 }));
    // Cycle 1: second XGKICK queues Packet 2 and does NOT stall itself; streams qword 1.
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::XgKick { is: 2 }));
    // Cycle 2: instruction *after* second XGKICK stalls while qword 2 finishes Packet 1.
    assert!(!vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Nop));
    // Cycle 3: Packet 1 finished and promoted Packet 2; next instruction issues.
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Nop));

    assert_eq!(vu.pop_path1_qword(), Some([tag1_lo as u32, (tag1_lo >> 32) as u32, 0x0E, 0]));
    assert_eq!(vu.pop_path1_qword(), Some([0x1111, 0, 0, 0]));
    assert_eq!(vu.pop_path1_qword(), Some([0x2222, 0, 0, 0]));
    assert_eq!(vu.pop_path1_qword(), Some([tag2_lo as u32, (tag2_lo >> 32) as u32, 0, 0]));
    assert_eq!(vu.pop_path1_qword(), None);
}

#[test]
fn upper_control_bits_handle_i_load_e_delay_slot_m_interlock_and_d_interrupt() {
    // Source: ps2tek (1c91660), "VU Instruction Format and Decoding" ("Upper Instructions").
    let mut vu = Vu::new(Unit::Vu0);
    // Instruction 0: I-bit loads 3.0f, M-bit releases interlock, E-bit ends after delay slot.
    let ctrl0 = UpperCtrl { i: true, e: true, m: true, d: false, t: false };
    vu.write_micro_pair(0, enc_upper_nop(ctrl0), f(3.0));
    // Instruction 1 (E-bit delay slot): ADDi vf1.x, vf0.x, I -> vf1.x = 0.0 + 3.0 = 3.0.
    vu.write_micro_pair(1, enc_upper_addi(UpperCtrl::default(), FieldMask::X, 1, 0), 0);
    // Instruction 2: must NOT execute because E-bit stopped after delay slot.
    vu.write_micro_pair(2, enc_upper_addi(UpperCtrl::default(), FieldMask::Y, 1, 0), 0);

    vu.start_micro(0);
    vu.catch_up(10);
    assert!(!vu.running);
    assert!(vu.interlock_released);
    assert_eq!(vu.i, f(3.0));
    assert_eq!(vu.vf[1][0], f(3.0));
    assert_eq!(vu.vf[1][1], POS_ZERO);

    // D-bit halts immediately and raises VU0 interrupt line.
    let mut vu_dbg = Vu::new(Unit::Vu0);
    let ctrl_d = UpperCtrl { d: true, ..UpperCtrl::default() };
    vu_dbg.write_micro_pair(0, enc_upper_nop(ctrl_d), 0);
    vu_dbg.start_micro(0);
    vu_dbg.catch_up(5);
    assert!(!vu_dbg.running);
    assert_eq!(vu_dbg.take_irq_lines().take(), 1 << EeIrq::Vu0 as u32);
}

#[test]
fn cop2_macro_mode_decodes_and_executes_ps2tek_table_entries() {
    // Source: ps2tek (1c91660), "EE Instruction Decoding" (COP2, BC2, Special1, Special2).
    let mut vu0 = Vu::new(Unit::Vu0);

    // QMTC2 vf1 = {1.0, 2.0, 3.0, 4.0}.
    let qmtc2 = enc_cop2(0x05, 4, 1, 0, 0);
    assert_eq!(vu0.exec_cop2(qmtc2, [f(1.0), f(2.0), f(3.0), f(4.0)], 0), Cop2Outcome::Completed);
    // LQC2 vf2 = {10.0, 20.0, 30.0, 40.0}.
    vu0.lqc2(2, [f(10.0), f(20.0), f(30.0), f(40.0)], 1);

    // Special1 VADD.xyzw vf3, vf1, vf2 (fmt = 0x1F => dest = 0xF, func = 0x28).
    let vadd = enc_cop2(0x1F, 2, 1, 3, 0x28);
    assert_eq!(vu0.exec_cop2(vadd, [0; 4], 2), Cop2Outcome::Completed);

    // QMFC2 rt=5, rd=3 reads back {11.0, 22.0, 33.0, 44.0}.
    let qmfc2 = enc_cop2(0x01, 5, 3, 0, 0);
    assert_eq!(
        vu0.exec_cop2(qmfc2, [0; 4], 3),
        Cop2Outcome::WriteGpr { rt: 5, value: [f(11.0), f(22.0), f(33.0), f(44.0)] }
    );
    assert_eq!(vu0.sqc2(3, 4), [f(11.0), f(22.0), f(33.0), f(44.0)]);

    // Special2 VMR32.xyzw vf4, vf1 (fhi = 0x0C, flo = 0x01 => opcode = 0x31).
    let vmr32 = enc_cop2(0x1F, 4, 1, 0x0C, 0x3D);
    assert_eq!(vu0.exec_cop2(vmr32, [0; 4], 5), Cop2Outcome::Completed);
    assert_eq!(vu0.read_vf(4), [f(2.0), f(3.0), f(4.0), f(1.0)]);

    // CTC2/CFC2 integer register vi5, and Special1 VIADD vi6, vi5, vi5.
    let ctc2 = enc_cop2(0x06, 1, 5, 0, 0);
    assert_eq!(vu0.exec_cop2(ctc2, [7, 0, 0, 0], 6), Cop2Outcome::Completed);
    let viadd = enc_cop2(0x10, 5, 5, 6, 0x30);
    assert_eq!(vu0.exec_cop2(viadd, [0; 4], 7), Cop2Outcome::Completed);
    let cfc2 = enc_cop2(0x02, 2, 6, 0, 0);
    assert_eq!(
        vu0.exec_cop2(cfc2, [0; 4], 8),
        Cop2Outcome::WriteGpr { rt: 2, value: [14, 0, 0, 0] }
    );

    // BC2F taken when VU0 is idle; VCALLMS starts microprogram, then BC2T is taken.
    let bc2f = enc_cop2(0x08, 0, 0, 0, 4);
    assert_eq!(
        vu0.exec_cop2(bc2f, [0; 4], 9),
        Cop2Outcome::Branch { taken: true, likely: false, offset: 4 }
    );
    let vcallms = enc_cop2(0x10, 0, 0, 2, 0x38); // imm15 = 2 -> byte addr 16
    assert_eq!(vu0.exec_cop2(vcallms, [0; 4], 10), Cop2Outcome::Completed);
    assert!(vu0.running);
    assert_eq!(vu0.tpc, 16);

    // QMTC2.I stalls until VU0 hits an M-bit.
    let qmtc2_i = enc_cop2(0x05, 1, 1, 0, 1);
    assert_eq!(decode_cop2(qmtc2_i), Cop2Instr::Qmtc2 { rt: 1, rd: 1, interlock: true });
    assert_eq!(vu0.exec_cop2(qmtc2_i, [0; 4], 10), Cop2Outcome::Stalled);
}

#[test]
fn bus_device_reads_and_writes_catch_up_the_vu_before_accessing_memory() {
    let mut vu = Vu::new(Unit::Vu0);
    vu.write_micro_pair(0, enc_upper_nop(UpperCtrl { e: true, ..UpperCtrl::default() }), 0);
    vu.write_micro_pair(1, enc_upper_nop(UpperCtrl::default()), 0);
    vu.start_micro(0);

    let cost = vu.data_bus().write32(0x10, 0xDEAD_BEEF, 20);
    assert_eq!(cost, 0);
    assert_eq!(vu.at, 20);
    assert!(!vu.running);
    assert_eq!(vu.data_bus().read32(0x10, 20), (0xDEAD_BEEF, 0));
}

#[test]
fn vu_caught_up_lazily_matches_one_run_step_by_step() {
    let mut vu = Vu::new(Unit::Vu0);
    vu.vf[2] = [f(1.0), f(2.0), f(3.0), f(4.0)];
    vu.write_micro_pair(0, enc_upper_add(UpperCtrl::default(), FieldMask::XYZW, 1, 2, 2), 0);
    vu.write_micro_pair(1, enc_upper_add(UpperCtrl::default(), FieldMask::XYZW, 3, 1, 2), 0);
    vu.write_micro_pair(2, enc_upper_nop(UpperCtrl { e: true, ..UpperCtrl::default() }), 0);
    vu.write_micro_pair(3, enc_upper_nop(UpperCtrl::default()), 0);
    vu.start_micro(0);

    assert!(lazy_matches_stepped(&vu, 0, 40));
    assert_eq!(Vu::new(Unit::Vu0).next_event(), NEVER);
}

#[test]
fn slice_length_keeps_vu_state_identical_and_bounds_interrupt_visibility_latency() {
    // Gate check for `docs/architecture.md`: measure what changing slice_cycles
    // does to internal state and to deadline-driven interrupt observation.
    let mut base = Vu::new(Unit::Vu0);
    base.vf[2] = [f(1.0), f(2.0), f(3.0), f(4.0)];
    for i in 0..10 {
        base.write_micro_pair(i, enc_upper_nop(UpperCtrl::default()), 0);
    }
    base.write_micro_pair(10, enc_upper_nop(UpperCtrl { d: true, ..UpperCtrl::default() }), 0);
    base.start_micro(0);

    let mut reference = base.clone();
    reference.slice_cycles = 1;
    reference.catch_up(64);
    assert_eq!(reference.take_irq_lines().take(), 1 << EeIrq::Vu0 as u32);

    for slice in [1u64, 4, 16, 64, 256] {
        let mut vu = base.clone();
        vu.slice_cycles = slice;
        assert!(lazy_matches_stepped(&vu, 0, 64), "slice={slice}");

        // Simulate a core polling `next_event()` deadlines without an EE bus access.
        let mut now = 0u64;
        let mut irq_seen_at = None;
        while now < 64 {
            let next = vu.next_event().clamp(now + 1, 64);
            vu.catch_up(next);
            now = next;
            if vu.take_irq_lines().take() != 0 {
                irq_seen_at = Some(now);
                break;
            }
        }
        // D-bit executes on cycle 10 -> finishes at cycle 11.
        let seen = irq_seen_at.expect("D-bit interrupt must be observed");
        assert!(seen >= 11, "slice={slice}, seen={seen}");
        assert!(
            seen - 11 < slice,
            "visibility lag must stay strictly below slice={slice}: seen={seen}"
        );
    }
}

#[test]
fn savestate_load_normalizes_out_of_range_indices_and_hardwired_regs() {
    let mut corrupt = Vus::new();
    corrupt.vu0.vf[0] = [f(9.0); 4];
    corrupt.vu0.vi[0] = 0x1234;
    corrupt.vu0.code.clear();
    corrupt.vu0.data.resize(3, 0);
    corrupt.vu0.tpc = 4095;
    corrupt.vu0.running = true;
    corrupt.vu1.xgkick.out_head = 200;
    corrupt.vu1.xgkick.out_len = 250;
    corrupt.vu1.xgkick.out_qwords[8] = [1, 2, 3, 4];

    let mut save = StateIo::save();
    corrupt.state_section(&mut save);
    let bytes = save.into_bytes();

    let mut loaded = Vus::default();
    let mut load = StateIo::load(bytes);
    loaded.state_section(&mut load);
    assert_eq!(load.failed(), None);

    assert_eq!(loaded.vu0.vf[0], [POS_ZERO, POS_ZERO, POS_ZERO, ONE]);
    assert_eq!(loaded.vu0.vi[0], 0);
    assert_eq!(loaded.vu0.code.len(), Unit::Vu0.mem_len());
    assert_eq!(loaded.vu0.data.len(), Unit::Vu0.mem_len());
    assert_eq!(loaded.vu0.tpc & 7, 0);
    assert_eq!(loaded.vu1.xgkick.out_head, 8);
    assert_eq!(loaded.vu1.xgkick.out_len, 16);

    assert_eq!(loaded.vu1.pop_path1_qword(), Some([1, 2, 3, 4]));
    loaded.vu0.catch_up(4);
}

#[test]
fn cop2_macro_mode_lower_ops_do_not_leak_fmac_hazards() {
    let mut vu0 = Vu::new(Unit::Vu0);
    vu0.vf[1] = [f(1.0), f(2.0), f(3.0), f(4.0)];

    // Special2 VMOVE.xyzw vf2, vf1 (fhi = 0x0C, flo = 0x00 => opcode = 0x30).
    let vmove = enc_cop2(0x1F, 2, 1, 0x0C, 0x3C);
    assert_eq!(vu0.exec_cop2(vmove, [0; 4], 0), Cop2Outcome::Completed);
    assert_eq!(vu0.read_vf(2), [f(1.0), f(2.0), f(3.0), f(4.0)]);
    assert!(!vu0.fmac.is_active());
    assert!(vu0.is_completely_idle());
    assert_eq!(vu0.next_event(), NEVER);

    // Special2 VMR32.xyzw vf3, vf2 (fhi = 0x0C, flo = 0x01 => opcode = 0x31).
    let vmr32 = enc_cop2(0x1F, 3, 2, 0x0C, 0x3D);
    assert_eq!(vu0.exec_cop2(vmr32, [0; 4], 1), Cop2Outcome::Completed);
    assert_eq!(vu0.read_vf(3), [f(2.0), f(3.0), f(4.0), f(1.0)]);
    assert!(!vu0.fmac.is_active());
    assert!(vu0.is_completely_idle());
}

#[test]
fn vu1_back_to_back_efu_on_writeback_cycle_commits_first_result() {
    // Source: ps2tek (1c91660), "VU Pipelining", "EFU Pipeline".
    let mut vu = Vu::new(Unit::Vu1);
    vu.running = true;
    vu.vf[1] = [f(1.0), f(2.0), f(2.0), POS_ZERO];
    vu.vf[2] = [f(1.0), f(2.0), f(3.0), f(4.0)];

    // Cycle 0: ESADD (1^2 + 2^2 + 2^2 = 9.0, latency 11).
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Efu { op: EfuOp::Esadd, fs: 1, fsf: Bc::X },
    ));
    // Cycles 1..=9 stall; cycle 10 (writeback stage of ESADD) issues ESUM (10.0, latency 12).
    let mut stalls = 0u8;
    let second = LowerOp::Efu { op: EfuOp::Esum, fs: 2, fsf: Bc::X };
    while !vu.step_typed(UpperCtrl::default(), UpperOp::Nop, second) {
        stalls += 1;
    }
    assert_eq!(stalls, 9);
    assert_eq!(vu.p, f(9.0));

    // Cycle 11: MFP reads the first EFU result (9.0) while ESUM is still in flight.
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Mfp { dest: FieldMask::X, ft: 3 },
    ));
    assert_eq!(vu.vf[3][0], f(9.0));

    // Finish ESUM via WAITP and verify P receives 10.0.
    let mut waitp_stalls = 0u8;
    while !vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::WaitP) {
        waitp_stalls += 1;
    }
    assert_eq!(waitp_stalls, 9);
    assert_eq!(vu.p, f(10.0));
}
