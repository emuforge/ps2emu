//! Unit tests for `ps2-vu`, each citing its ps2tek (`1c91660`) section.

use forge_state::StateIo;
use ps2_types::bus::Device;
use ps2_types::irq::EeIrq;
use ps2_types::sched::{NEVER, Timed, lazy_matches_stepped};

use crate::float::{
    MAX_MAGNITUDE, NEG_ZERO, ONE, POS_ZERO, clip_flags, ps2_add, ps2_div, ps2_ftoi, ps2_itof,
    ps2_mul, ps2_rsqrt, ps2_sqrt, ps2_sub,
};
use crate::isa::{
    Bc, Cop2Instr, EfuOp, FieldMask, LowerOp, UpperCtrl, UpperOp, decode_cop2, decode_lower,
};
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
        "1,8,seq(1,)seq(1,){}{}{}{}{}{}{}{}1,2,1,4,1,1,2,1,{}1,1,1,2,2,4,8,1,1,",
        "4,".repeat(32 * 4),
        "2,".repeat(16),
        "4,".repeat(8),
        "2,2,2,2,4,2,1,1,1,2,1,",
        "1,1,1,".repeat(6),
        "1,1,2,1,1,".repeat(4),
        "1,1,4,1,1,",
        "1,1,4,",
        xgkick_qwords,
    );
    assert_eq!(io.shape(), format!("VU  v3{{{vu}{vu}1,2,1,2,{}}}", "1,2,".repeat(8)));
}

#[test]
fn vector_units_roundtrip_through_savestate_without_loss() {
    let mut vus = Vus::new();
    vus.vu0.vf[3] = [f(1.5), f(-2.25), f(3.0), f(4.5)];
    vus.vu0.vi[5] = 0x1234;
    vus.vu0.q = f(0.5);
    vus.vu0.cmsar0 = 0x0024;
    vus.vu0.cmsar1 = 0x0180;
    vus.vu0.clip_flags = 0x0012_3456;
    vus.vu0.status_flags = 0x0FC3;
    vus.vu0.vu1_running = true;
    vus.vu0.vu1_fbrst_pending = 0x02;
    vus.vu0.vi_branch_delay_reg = 4;
    vus.vu0.vi_branch_delay_val = 0xBEEF;
    vus.vu0.fmac.flags[0] = crate::pipeline::FlagWrite {
        cycles_left: 3,
        update_mac: true,
        mac: 0x0081,
        update_clip: false,
        clip_bits: 0,
        update_status: true,
        status_sticky: 0x0140,
    };
    vus.vu1.p = f(2.0);
    vus.vu1.tpc = 0x40;
    vus.vu1.running = true;
    vus.vu1.vi_branch_delay_reg = 8;
    vus.vu1.vi_branch_delay_val = 0x028F;
    vus.vu1.fmac.flags[2] = crate::pipeline::FlagWrite {
        cycles_left: 2,
        update_mac: false,
        mac: 0,
        update_clip: false,
        clip_bits: 0,
        update_status: true,
        status_sticky: 0x0000,
    };

    let mut save = StateIo::save();
    vus.state_section(&mut save);
    let bytes = save.into_bytes();

    let mut loaded = Vus::default();
    let mut load = StateIo::load(bytes);
    loaded.state_section(&mut load);
    assert_eq!(load.failed(), None);
    assert_eq!(loaded, vus);

    // Loading a v1 section (without branch-delay or FSSET fields) must
    // succeed and default those fields to 0 / false.
    let mut v1_save = StateIo::save();
    v1_save.section(crate::SECTION, 1, |io, _| io.io(&mut vus));
    let mut from_v1 = Vus::new();
    from_v1.vu0.vi_branch_delay_reg = 9;
    from_v1.vu0.vi_branch_delay_val = 0x1234;
    from_v1.vu0.fmac.flags[0].update_status = true;
    from_v1.vu0.fmac.flags[0].status_sticky = 0x0FC0;
    from_v1.vu1.vi_branch_delay_reg = 7;
    from_v1.vu1.vi_branch_delay_val = 0x5678;
    from_v1.vu1.fmac.flags[2].update_status = true;
    from_v1.vu1.fmac.flags[2].status_sticky = 0x0080;
    let mut load_v1 = StateIo::load(v1_save.into_bytes());
    from_v1.state_section(&mut load_v1);
    assert_eq!(load_v1.failed(), None);
    assert_eq!(from_v1.vu0.vi_branch_delay_reg, 0);
    assert_eq!(from_v1.vu0.vi_branch_delay_val, 0);
    assert_eq!(from_v1.vu1.vi_branch_delay_reg, 0);
    assert_eq!(from_v1.vu1.vi_branch_delay_val, 0);
    assert!(!from_v1.vu0.fmac.flags[0].update_status);
    assert_eq!(from_v1.vu0.fmac.flags[0].status_sticky, 0);
    assert!(!from_v1.vu1.fmac.flags[2].update_status);
    assert_eq!(from_v1.vu1.fmac.flags[2].status_sticky, 0);
    assert_eq!(from_v1.vu1.tpc, 0x40);

    // Loading a v2 section (with branch-delay fields but without trailing
    // FSSET fields) must preserve branch-delay fields and clear FSSET fields.
    let mut v2_save = StateIo::save();
    v2_save.section(crate::SECTION, 2, |io, _| {
        io.io(&mut vus);
        io.io(&mut vus.vu0.vi_branch_delay_reg);
        io.io(&mut vus.vu0.vi_branch_delay_val);
        io.io(&mut vus.vu1.vi_branch_delay_reg);
        io.io(&mut vus.vu1.vi_branch_delay_val);
    });
    let mut from_v2 = Vus::new();
    from_v2.vu0.fmac.flags[0].update_status = true;
    from_v2.vu0.fmac.flags[0].status_sticky = 0x0FC0;
    from_v2.vu1.fmac.flags[2].update_status = true;
    from_v2.vu1.fmac.flags[2].status_sticky = 0x0080;
    let mut load_v2 = StateIo::load(v2_save.into_bytes());
    from_v2.state_section(&mut load_v2);
    assert_eq!(load_v2.failed(), None);
    assert_eq!(from_v2.vu0.vi_branch_delay_reg, 4);
    assert_eq!(from_v2.vu0.vi_branch_delay_val, 0xBEEF);
    assert_eq!(from_v2.vu1.vi_branch_delay_reg, 8);
    assert_eq!(from_v2.vu1.vi_branch_delay_val, 0x028F);
    assert!(!from_v2.vu0.fmac.flags[0].update_status);
    assert_eq!(from_v2.vu0.fmac.flags[0].status_sticky, 0);
    assert!(!from_v2.vu1.fmac.flags[2].update_status);
    assert_eq!(from_v2.vu1.fmac.flags[2].status_sticky, 0);
    assert_eq!(from_v2.vu0.fmac.flags[0].mac, 0x0081);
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

    // Finite 1-guard-bit alignment shifter: `1.0 - 2^-24` (diff = 24) truncates
    // down by 1 ULP to `0x3F7F_FFFF`, while `diff >= 25` shifts the smaller
    // significand to zero (`ps2autotests` `97469ff` `vu/games/triace.elf`).
    let eps24 = 0x3380_0000u32; // 2^-24
    let (sub, _) = ps2_sub(ONE, eps24);
    assert_eq!(sub, 0x3F7F_FFFF);
    let (triace_x, _) = ps2_add(0x4254_6666, 0xB3E2_A618);
    assert_eq!(triace_x, 0x4254_6666);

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
    assert_eq!(vu0.exec_cop2(cfc2, [0; 4], 8), Cop2Outcome::WriteGpr32 { rt: 2, value: 14 });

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
    corrupt.vu0.clip_flags = 0xFF12_3456;
    corrupt.vu0.status_flags = 0xFFFF;
    corrupt.vu0.vu1_fbrst_pending = 0xFF;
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
    assert_eq!(loaded.vu0.clip_flags, 0x0012_3456);
    assert_eq!(loaded.vu0.status_flags, 0x0FFF);
    assert_eq!(loaded.vu0.vu1_fbrst_pending, 0x07);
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

#[test]
fn cfc2_and_ctc2_control_register_map_matches_transfer_elf() {
    // Sources: ps2tek (1c91660), "VU Registers"; `ps2autotests` (`97469ff`),
    // `cpu/vu0_macro/transfer.elf` and `cpu/vu0_macro/integer.elf`.
    let mut vu0 = Vu::new(Unit::Vu0);

    let write_all_ones = |vu: &mut Vu, rd: u8, now: u64| -> i32 {
        let ctc2 = enc_cop2(0x06, 1, rd, 0, 0);
        assert_eq!(vu.exec_cop2(ctc2, [0xFFFF_FFFF, 0, 0, 0], now), Cop2Outcome::Completed);
        let cfc2 = enc_cop2(0x02, 2, rd, 0, 0);
        match vu.exec_cop2(cfc2, [0; 4], now) {
            Cop2Outcome::WriteGpr32 { rt: 2, value } => value,
            other => panic!("unexpected CFC2 outcome for rd={rd}: {other:?}"),
        }
    };

    assert_eq!(write_all_ones(&mut vu0, 0, 0), 0x0000_0000);
    // vi01..=vi15 zero-extend 16-bit values to 32-bit.
    assert_eq!(write_all_ones(&mut vu0, 1, 0), 0x0000_FFFF);
    assert_eq!(write_all_ones(&mut vu0, 16, 0), 0x0000_0FC0);
    assert_eq!(write_all_ones(&mut vu0, 17, 0), 0x0000_0000);
    assert_eq!(write_all_ones(&mut vu0, 18, 0), 0x00FF_FFFF);
    assert_eq!(write_all_ones(&mut vu0, 19, 0), 0x0000_2E30);
    assert_eq!(write_all_ones(&mut vu0, 20, 0), 0x007F_FFFF);
    assert_eq!(write_all_ones(&mut vu0, 21, 0), -1);
    assert_eq!(write_all_ones(&mut vu0, 22, 0), -1);
    assert_eq!(write_all_ones(&mut vu0, 23, 0), 0x0000_0000);
    assert_eq!(write_all_ones(&mut vu0, 24, 0), 0x0000_0C0C);
    assert_eq!(write_all_ones(&mut vu0, 25, 0), 0x0000_0000);
    assert_eq!(write_all_ones(&mut vu0, 27, 0), 0x0000_FFFF);
    assert_eq!(write_all_ones(&mut vu0, 28, 0), 0x0000_0000);
    assert_eq!(vu0.take_vu1_fbrst(), 0x03);
    assert_eq!(write_all_ones(&mut vu0, 29, 0), 0x0000_0000);
    assert_eq!(write_all_ones(&mut vu0, 31, 0), 0x0000_FFFF);

    // Clearing CLIP (`vi18`) via CTC2 leaves it 0.
    let ctc2_clip_zero = enc_cop2(0x06, 1, 18, 0, 0);
    let cfc2_clip = enc_cop2(0x02, 2, 18, 0, 0);
    assert_eq!(vu0.exec_cop2(ctc2_clip_zero, [0; 4], 1), Cop2Outcome::Completed);
    assert_eq!(vu0.exec_cop2(cfc2_clip, [0; 4], 1), Cop2Outcome::WriteGpr32 { rt: 2, value: 0 });

    // VCALLMSR uses CMSAR0 in 8-byte instruction units; TPC (`vi26`) returns `tpc >> 3`.
    vu0.write_micro_pair(29, enc_upper_nop(UpperCtrl { e: true, ..UpperCtrl::default() }), 0);
    vu0.write_micro_pair(30, enc_upper_nop(UpperCtrl::default()), 0);
    let ctc2_cmsar0 = enc_cop2(0x06, 1, 27, 0, 0);
    assert_eq!(vu0.exec_cop2(ctc2_cmsar0, [29, 0, 0, 0], 2), Cop2Outcome::Completed);
    let vcallmsr = enc_cop2(0x10, 0, 0, 0, 0x39);
    assert_eq!(vu0.exec_cop2(vcallmsr, [0; 4], 2), Cop2Outcome::Completed);
    // While running, VPU-STAT (`vi29`) reports VBS0 (bit 0) and VBS1 (bit 8).
    vu0.vu1_running = true;
    let cfc2_stat = enc_cop2(0x02, 3, 29, 0, 0);
    assert_eq!(
        vu0.exec_cop2(cfc2_stat, [0; 4], 2),
        Cop2Outcome::WriteGpr32 { rt: 3, value: 0x0101 }
    );
    // After VU0 completes the E-bit delay slot at instruction 30, TPC reads 31 (`0x1F`).
    let cfc2_tpc = enc_cop2(0x02, 4, 26, 0, 0);
    assert_eq!(vu0.exec_cop2(cfc2_tpc, [0; 4], 10), Cop2Outcome::WriteGpr32 { rt: 4, value: 0x1F });
    assert!(!vu0.running);
}

#[test]
fn decode_lower_decodes_special1_and_special2_and_executes_in_micro_mode() {
    // Source: ps2tek (1c91660), "EE Instruction Decoding" (COP2 Special1/Special2).
    let enc_low_s1 = |dest: u8, ft: u8, fs: u8, fd: u8, func: u8| -> u32 {
        (0x40 << 25)
            | (u32::from(dest & 0x0F) << 21)
            | (u32::from(ft & 0x1F) << 16)
            | (u32::from(fs & 0x1F) << 11)
            | (u32::from(fd & 0x1F) << 6)
            | u32::from(func & 0x3F)
    };
    let enc_low_s2 = |dest: u8, ft: u8, fs: u8, op: u8| -> u32 {
        let fhi = (op >> 2) & 0x1F;
        let flo = op & 0x03;
        enc_low_s1(dest, ft, fs, fhi, 0x3C | flo)
    };

    assert_eq!(decode_lower(enc_low_s1(0, 2, 1, 3, 0x30)), LowerOp::Iadd { id: 3, is: 1, it: 2 });
    assert_eq!(decode_lower(enc_low_s1(0, 2, 1, 3, 0x31)), LowerOp::Isub { id: 3, is: 1, it: 2 });
    assert_eq!(
        decode_lower(enc_low_s1(0, 2, 1, 0x10, 0x32)),
        LowerOp::Iaddi { it: 2, is: 1, imm: -16 }
    );
    assert_eq!(decode_lower(enc_low_s1(0, 2, 1, 3, 0x34)), LowerOp::Iand { id: 3, is: 1, it: 2 });
    assert_eq!(decode_lower(enc_low_s1(0, 2, 1, 3, 0x35)), LowerOp::Ior { id: 3, is: 1, it: 2 });
    assert_eq!(
        decode_lower(enc_low_s2(0x0F, 4, 5, 0x30)),
        LowerOp::Move { dest: FieldMask::XYZW, ft: 4, fs: 5 }
    );
    assert_eq!(
        decode_lower(enc_low_s2(0x0F, 4, 5, 0x31)),
        LowerOp::Mr32 { dest: FieldMask::XYZW, ft: 4, fs: 5 }
    );
    assert_eq!(
        decode_lower(enc_low_s2(0x0F, 2, 1, 0x34)),
        LowerOp::Lqi { dest: FieldMask::XYZW, ft: 2, is: 1 }
    );
    assert_eq!(
        decode_lower(enc_low_s2(0x0F, 3, 2, 0x35)),
        LowerOp::Sqi { dest: FieldMask::XYZW, fs: 2, it: 3 }
    );
    assert_eq!(
        decode_lower(enc_low_s2(0x06, 2, 1, 0x38)),
        LowerOp::Div { fs: 1, fsf: Bc::Z, ft: 2, ftf: Bc::Y }
    );
    assert_eq!(decode_lower(enc_low_s2(0, 0, 0, 0x3B)), LowerOp::WaitQ);
    assert_eq!(
        decode_lower(enc_low_s2(0x0F, 6, 0, 0x40)),
        LowerOp::Rnext { dest: FieldMask::XYZW, ft: 6 }
    );
    assert_eq!(decode_lower(enc_low_s2(0, 0, 0, 0x2F)), LowerOp::Nop);
    assert_eq!(decode_lower(0xFE00_0000), LowerOp::Unknown(0xFE00_0000));

    // Execute raw encoded lower words in micro mode: load qword 0 into vf1, store to qword 2.
    let mut vu = Vu::new(Unit::Vu0);
    vu.write_data_qword(0, [f(1.0), f(2.0), f(3.0), f(4.0)]);
    let nop_u = enc_upper_nop(UpperCtrl::default());
    let end_u = enc_upper_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
    // 0: IADDI vi2, vi0, 2
    vu.write_micro_pair(0, nop_u, enc_low_s1(0, 2, 0, 2, 0x32));
    // 1: LQI.xyzw vf1, (vi1++)  (vi1 = 0 -> reads qword 0, vi1 becomes 1)
    vu.write_micro_pair(1, nop_u, enc_low_s2(0x0F, 1, 1, 0x34));
    // 2: SQI.xyzw vf1, (vi2++)  (stalls 3 cycles on FMAC RAW, then writes qword 2)
    vu.write_micro_pair(2, end_u, enc_low_s2(0x0F, 2, 1, 0x35));
    // 3: E-bit delay slot
    vu.write_micro_pair(3, nop_u, enc_low_s2(0, 0, 0, 0x2F));

    vu.start_micro(0);
    vu.catch_up(20);
    assert!(!vu.running);
    assert_eq!(vu.read_vi(1), 1);
    assert_eq!(vu.read_vi(2), 3);
    assert_eq!(vu.read_data_qword(2), [f(1.0), f(2.0), f(3.0), f(4.0)]);
}

#[test]
fn rnext_23_bit_lfsr_matches_random_elf_sequences() {
    // Source: `ps2autotests` (`97469ff`), `vu/lower/random.elf`.
    let cases: &[(u32, [u32; 4])] = &[
        (0x0000_0000, [0x3F80_0000, 0x3F80_0000, 0x3F80_0000, 0x3F80_0000]),
        (0x007F_FFFF, [0x3FFF_FFFE, 0x3FFF_FFFC, 0x3FFF_FFF8, 0x3FFF_FFF0]),
        (0x0023_4567, [0x3FC6_8ACE, 0x3F8D_159D, 0x3F9A_2B3B, 0x3FB4_5677]),
        (0x002B_CDEF, [0x3FD7_9BDE, 0x3FAF_37BC, 0x3FDE_6F79, 0x3FBC_DEF2]),
        (0x005C_BA98, [0x3FB9_7530, 0x3FF2_EA61, 0x3FE5_D4C3, 0x3FCB_A987]),
        (0x0054_3210, [0x3FA8_6420, 0x3FD0_C840, 0x3FA1_9081, 0x3FC3_2102]),
    ];

    for &(seed, expected) in cases {
        let mut vu = Vu::new(Unit::Vu0);
        vu.running = true;
        vu.vf[1][0] = seed;
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::Nop,
            LowerOp::Rinit { fs: 1, fsf: Bc::X },
        ));
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::Nop,
            LowerOp::Rget { dest: FieldMask::XYZW, ft: 2 },
        ));
        assert_eq!(vu.vf[2], [0x3F80_0000 | (seed & 0x007F_FFFF); 4]);

        for &exp in &expected {
            assert!(vu.step_typed(
                UpperCtrl::default(),
                UpperOp::Nop,
                LowerOp::Rnext { dest: FieldMask::XYZW, ft: 3 },
            ));
            assert_eq!(vu.vf[3], [exp; 4], "seed={seed:#08x}");
        }
    }

    // Verify RXOR sequence from `vu/lower/random.elf`.
    let mut vu = Vu::new(Unit::Vu0);
    vu.running = true;
    vu.vf[1] = [0x0023_4567, 0x002B_CDEF, 0x005C_BA98, 0x0054_3210];
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Rinit { fs: 1, fsf: Bc::X },
    ));
    assert_eq!(vu.r, 0x3FA3_4567);
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Rxor { fs: 1, fsf: Bc::Y }));
    assert_eq!(vu.r, 0x3F88_8888);
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Rxor { fs: 1, fsf: Bc::Z }));
    assert_eq!(vu.r, 0x3FD4_3210);
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Rxor { fs: 1, fsf: Bc::W }));
    assert_eq!(vu.r, 0x3F80_0000);
}

#[test]
fn clip_flags_strict_bounds_and_fcget_12_bit_delay_match_clip_elf() {
    // Source: ps2tek (1c91660), "VU Registers" ("Clip Flags");
    // `ps2autotests` (`97469ff`), `vu/upper/clip.elf`.
    let full_pos = [f(2.0), f(2.0), f(2.0), f(2.0)];
    let full_neg = [f(-2.0), f(-2.0), f(-2.0), f(-2.0)];
    let half_pos = [f(2.0), f(-2.0), f(2.0), f(2.0)];
    let half_neg = [f(-2.0), f(2.0), f(-2.0), f(-2.0)];
    let min_v = [0xFFFF_FFFF; 4];
    let max_v = [MAX_MAGNITUDE; 4];

    assert_eq!(clip_flags(full_pos, f(-1.0)), 0x15);
    assert_eq!(clip_flags(full_neg, f(-1.0)), 0x2A);
    assert_eq!(clip_flags(half_pos, f(-1.0)), 0x19);
    assert_eq!(clip_flags(half_neg, f(-1.0)), 0x26);
    assert_eq!(clip_flags([POS_ZERO; 4], NEG_ZERO), 0x00);
    assert_eq!(clip_flags([NEG_ZERO; 4], POS_ZERO), 0x00);
    assert_eq!(clip_flags(full_pos, f(2.0)), 0x00);
    assert_eq!(clip_flags(min_v, POS_ZERO), 0x2A);
    assert_eq!(clip_flags(max_v, POS_ZERO), 0x15);
    assert_eq!(clip_flags([POS_ZERO; 4], 0xFFFF_FFFF), 0x00);
    assert_eq!(clip_flags([POS_ZERO; 4], MAX_MAGNITUDE), 0x00);

    // Multi test: 4 consecutive CLIPs + FCGET every cycle reads low 12 bits with 4-cycle delay.
    let mut vu = Vu::new(Unit::Vu0);
    vu.running = true;
    vu.vf[1] = full_pos;
    vu.vf[2] = full_neg;
    vu.vf[3] = half_pos;
    vu.vf[4] = half_neg;
    vu.vf[5] = [POS_ZERO, POS_ZERO, POS_ZERO, f(-1.0)];

    let uppers = [
        UpperOp::Clip { fs: 1, ft: 5 },
        UpperOp::Clip { fs: 2, ft: 5 },
        UpperOp::Clip { fs: 3, ft: 5 },
        UpperOp::Clip { fs: 4, ft: 5 },
        UpperOp::Nop,
        UpperOp::Nop,
        UpperOp::Nop,
        UpperOp::Nop,
        UpperOp::Nop,
        UpperOp::Nop,
    ];
    let mut seen = [0u16; 10];
    for (i, &up) in uppers.iter().enumerate() {
        assert!(vu.step_typed(UpperCtrl::default(), up, LowerOp::Fcget { it: 1 }));
        seen[i] = vu.read_vi(1);
    }
    assert_eq!(
        seen,
        [0x0000, 0x0000, 0x0000, 0x0000, 0x0015, 0x056A, 0x0A99, 0x0666, 0x0666, 0x0666]
    );
}

#[test]
fn lower_offset_memory_integer_immediate_flag_ops_and_jalr_same_reg_work() {
    // Source: `ps2autotests` (`97469ff`), `vu/lower/integer.elf` and `vu/lower/branch.elf`.
    let mut vu = Vu::new(Unit::Vu0);
    vu.running = true;

    // IADDIU / ISUBIU use 15-bit unsigned immediates modulo 2^16.
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Isubiu { it: 1, is: 0, imm: 0xFFFF },
    ));
    assert_eq!(vu.read_vi(1), 0x8001);
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Iaddiu { it: 2, is: 1, imm: 0x7FFF },
    ));
    assert_eq!(vu.read_vi(2), 0x0000);

    // LQ/SQ and ILW/ISW offset addressing.
    vu.vf[1] = [f(5.0), f(6.0), f(7.0), f(8.0)];
    vu.vi[3] = 4;
    vu.vi[4] = 0xABCD;
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Sq { dest: FieldMask::XYZW, fs: 1, it: 3, offset: -1 },
    ));
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Lq { dest: FieldMask::XYZW, ft: 2, is: 3, offset: -1 },
    ));
    assert_eq!(vu.vf[2], [f(5.0), f(6.0), f(7.0), f(8.0)]);
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Isw { dest: FieldMask::Y, it: 4, is: 3, offset: 2 },
    ));
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Ilw { dest: FieldMask::Y, it: 5, is: 3, offset: 2 },
    ));
    assert_eq!(vu.read_vi(5), 0xABCD);

    // JALR with same register (`it == is`) reads old target before writing return link.
    vu.tpc = 2 * 8;
    vu.vi[6] = 6;
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Jalr { it: 6, is: 6 }));
    assert_eq!(vu.read_vi(6), 4);
    assert!(vu.branch_pending);
    assert_eq!(vu.branch_target, 6 * 8);
    // Delay slot completes and jumps to instruction 6.
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Nop));
    assert_eq!(vu.tpc, 6 * 8);
}

/// Encodes a micro-mode upper `MULi` (`fd = fs * I`) word with optional control bits.
fn enc_upper_muli(ctrl: UpperCtrl, dest: FieldMask, fd: u8, fs: u8) -> u32 {
    ctrl.to_bits()
        | (u32::from(dest.0) << 21)
        | (u32::from(fs & 0x1F) << 11)
        | (u32::from(fd & 0x1F) << 6)
        | 0x1E
}

/// Encodes a micro-mode upper `MULq` (`fd = fs * Q`) word.
fn enc_upper_mulq(ctrl: UpperCtrl, dest: FieldMask, fd: u8, fs: u8) -> u32 {
    ctrl.to_bits()
        | (u32::from(dest.0) << 21)
        | (u32::from(fs & 0x1F) << 11)
        | (u32::from(fd & 0x1F) << 6)
        | 0x1C
}

/// Encodes a micro-mode upper `CLIPw` (`fs.xyz` vs `|ft.w|`) word.
fn enc_upper_clip(ctrl: UpperCtrl, fs: u8, ft: u8) -> u32 {
    ctrl.to_bits()
        | (u32::from(FieldMask::XYZ.0) << 21)
        | (u32::from(ft & 0x1F) << 16)
        | (u32::from(fs & 0x1F) << 11)
        | 0x1FF
}

/// Encodes a micro-mode lower Type 3/4 instruction (`bit 31 = 1`).
fn enc_lower_sp2(dest_or_fsf: u8, ftf: u8, ft: u8, fs: u8, op11: u32) -> u32 {
    0x8000_0000
        | (u32::from(ftf & 0x03) << 23)
        | (u32::from(dest_or_fsf & 0x0F) << 21)
        | (u32::from(ft & 0x1F) << 16)
        | (u32::from(fs & 0x1F) << 11)
        | op11
}

/// Encodes a micro-mode lower Type 7 instruction (`LQ`/`SQ`/`ILW`/`ISW`/branches).
fn enc_lower_t7(op7: u8, dest: FieldMask, ft: u8, fs: u8, simm11: i16) -> u32 {
    (u32::from(op7 & 0x7F) << 25)
        | (u32::from(dest.0) << 21)
        | (u32::from(ft & 0x1F) << 16)
        | (u32::from(fs & 0x1F) << 11)
        | (u32::from(simm11 as u16) & 0x07FF)
}

/// Encodes a micro-mode lower Type 8 instruction (`IADDIU`/`ISUBIU`/`FS*`/`FM*`/`FCGET`).
fn enc_lower_t8(op7: u8, ft: u8, fs: u8, imm15: u16) -> u32 {
    let split = u32::from(imm15 & 0x07FF) | (u32::from(imm15 & 0x7800) << 10);
    (u32::from(op7 & 0x7F) << 25)
        | (u32::from(ft & 0x1F) << 16)
        | (u32::from(fs & 0x1F) << 11)
        | split
}

/// Encodes a micro-mode lower Type 9 instruction (`FCEQ`/`FCSET`/`FCAND`/`FCOR`).
fn enc_lower_t9(op7: u8, imm24: u32) -> u32 {
    (u32::from(op7 & 0x7F) << 25) | (imm24 & 0x00FF_FFFF)
}

#[test]
fn decode_lower_covers_all_non_0x40_and_vu1_special2_encodings() {
    // Source: `ps2autotests` (`97469ff`), `tests/vu/assemble/{types.h,encoding.h,ops.cpp}`.
    // Offset loads/stores (`LQ`, `SQ`, `ILW`, `ISW`).
    assert_eq!(
        decode_lower(enc_lower_t7(0x00, FieldMask::XYZW, 5, 2, -4)),
        LowerOp::Lq { dest: FieldMask::XYZW, ft: 5, is: 2, offset: -4 }
    );
    assert_eq!(
        decode_lower(enc_lower_t7(0x01, FieldMask::XYZ, 3, 6, 12)),
        LowerOp::Sq { dest: FieldMask::XYZ, fs: 6, it: 3, offset: 12 }
    );
    assert_eq!(
        decode_lower(enc_lower_t7(0x04, FieldMask::Y, 4, 7, -1)),
        LowerOp::Ilw { dest: FieldMask::Y, it: 4, is: 7, offset: -1 }
    );
    assert_eq!(
        decode_lower(enc_lower_t7(0x05, FieldMask::W, 8, 9, 2)),
        LowerOp::Isw { dest: FieldMask::W, it: 8, is: 9, offset: 2 }
    );

    // Split IMM15 (`IADDIU`, `ISUBIU`) and 12-bit status flag ops.
    assert_eq!(
        decode_lower(enc_lower_t8(0x08, 3, 2, 0x7A5B)),
        LowerOp::Iaddiu { it: 3, is: 2, imm: 0x7A5B }
    );
    assert_eq!(
        decode_lower(enc_lower_t8(0x09, 4, 1, 0x5123)),
        LowerOp::Isubiu { it: 4, is: 1, imm: 0x5123 }
    );
    assert_eq!(
        decode_lower(enc_lower_t8(0x14, 1, 0, 0x0ABC)),
        LowerOp::Fseq { it: 1, imm12: 0x0ABC }
    );
    assert_eq!(decode_lower(enc_lower_t8(0x15, 0, 0, 0x0FC0)), LowerOp::Fsset { imm12: 0x0FC0 });
    assert_eq!(
        decode_lower(enc_lower_t8(0x16, 2, 0, 0x003F)),
        LowerOp::Fsand { it: 2, imm12: 0x003F }
    );
    assert_eq!(
        decode_lower(enc_lower_t8(0x17, 5, 0, 0x0000)),
        LowerOp::Fsor { it: 5, imm12: 0x0000 }
    );
    assert_eq!(decode_lower(enc_lower_t8(0x18, 6, 7, 0)), LowerOp::Fmeq { it: 6, is: 7 });
    assert_eq!(decode_lower(enc_lower_t8(0x1A, 6, 7, 0)), LowerOp::Fmand { it: 6, is: 7 });
    assert_eq!(decode_lower(enc_lower_t8(0x1B, 6, 7, 0)), LowerOp::Fmor { it: 6, is: 7 });
    assert_eq!(decode_lower(enc_lower_t8(0x1C, 9, 0, 0)), LowerOp::Fcget { it: 9 });

    // 24-bit clip flag ops.
    assert_eq!(decode_lower(enc_lower_t9(0x10, 0x12_3456)), LowerOp::Fceq { imm24: 0x12_3456 });
    assert_eq!(decode_lower(enc_lower_t9(0x11, 0xAB_CDEF)), LowerOp::Fcset { imm24: 0xAB_CDEF });
    assert_eq!(decode_lower(enc_lower_t9(0x12, 0x00_003F)), LowerOp::Fcand { imm24: 0x00_003F });
    assert_eq!(decode_lower(enc_lower_t9(0x13, 0xFF_FF00)), LowerOp::Fcor { imm24: 0xFF_FF00 });

    // Branches and jumps.
    assert_eq!(
        decode_lower(enc_lower_t7(0x20, FieldMask::NONE, 0, 0, -5)),
        LowerOp::Branch { offset: -5 }
    );
    assert_eq!(
        decode_lower(enc_lower_t7(0x21, FieldMask::NONE, 15, 0, 3)),
        LowerOp::BranchAndLink { it: 15, offset: 3 }
    );
    assert_eq!(decode_lower(enc_lower_t7(0x24, FieldMask::NONE, 0, 6, 0)), LowerOp::Jr { is: 6 });
    assert_eq!(
        decode_lower(enc_lower_t7(0x25, FieldMask::NONE, 7, 6, 0)),
        LowerOp::Jalr { it: 7, is: 6 }
    );
    assert_eq!(
        decode_lower(enc_lower_t7(0x28, FieldMask::NONE, 3, 2, 4)),
        LowerOp::Ibeq { is: 2, it: 3, offset: 4 }
    );
    assert_eq!(
        decode_lower(enc_lower_t7(0x29, FieldMask::NONE, 3, 2, -2)),
        LowerOp::Ibne { is: 2, it: 3, offset: -2 }
    );
    assert_eq!(
        decode_lower(enc_lower_t7(0x2C, FieldMask::NONE, 0, 4, 1)),
        LowerOp::Ibltz { is: 4, offset: 1 }
    );
    assert_eq!(
        decode_lower(enc_lower_t7(0x2D, FieldMask::NONE, 0, 4, 2)),
        LowerOp::Ibgtz { is: 4, offset: 2 }
    );
    assert_eq!(
        decode_lower(enc_lower_t7(0x2E, FieldMask::NONE, 0, 4, 3)),
        LowerOp::Iblez { is: 4, offset: 3 }
    );
    assert_eq!(
        decode_lower(enc_lower_t7(0x2F, FieldMask::NONE, 0, 4, 4)),
        LowerOp::Ibgez { is: 4, offset: 4 }
    );

    // VU micro-mode/VU1 Special2 extensions (`MFP`, `XTOP`, `XITOP`, `XGKICK`, `WAITP`, EFU).
    assert_eq!(
        decode_lower(enc_lower_sp2(FieldMask::XYZW.0, 0, 2, 0, 0x67C)),
        LowerOp::Mfp { dest: FieldMask::XYZW, ft: 2 }
    );
    assert_eq!(decode_lower(enc_lower_sp2(0, 0, 5, 0, 0x6BC)), LowerOp::Xtop { it: 5 });
    assert_eq!(decode_lower(enc_lower_sp2(0, 0, 6, 0, 0x6BD)), LowerOp::Xitop { it: 6 });
    assert_eq!(decode_lower(enc_lower_sp2(0, 0, 0, 7, 0x6FC)), LowerOp::XgKick { is: 7 });
    assert_eq!(decode_lower(enc_lower_sp2(0, 0, 0, 0, 0x7BF)), LowerOp::WaitP);

    let efu_vec: &[(u32, EfuOp)] = &[
        (0x73C, EfuOp::Esadd),
        (0x73D, EfuOp::Ersadd),
        (0x73E, EfuOp::Eleng),
        (0x73F, EfuOp::Erleng),
        (0x77C, EfuOp::EatanXy),
        (0x77D, EfuOp::EatanXz),
        (0x77E, EfuOp::Esum),
    ];
    for &(op11, expected) in efu_vec {
        assert_eq!(
            decode_lower(enc_lower_sp2(FieldMask::XYZ.0, 0, 0, 3, op11)),
            LowerOp::Efu { op: expected, fs: 3, fsf: Bc::X }
        );
    }
    let efu_scalar: &[(u32, EfuOp)] = &[
        (0x7BC, EfuOp::Esqrt),
        (0x7BD, EfuOp::Ersqrt),
        (0x7BE, EfuOp::Ercpr),
        (0x7FC, EfuOp::Esin),
        (0x7FD, EfuOp::Eatan),
        (0x7FE, EfuOp::Eexp),
    ];
    for &(op11, expected) in efu_scalar {
        assert_eq!(
            decode_lower(enc_lower_sp2(Bc::Z as u8, 0, 0, 1, op11)),
            LowerOp::Efu { op: expected, fs: 1, fsf: Bc::Z }
        );
    }

    // EE COP2 macro mode must still keep VU1-only Special2 extensions Reserved.
    let cop2_waitp = enc_cop2(0x10, 0, 0, 0x1E, 0x3F);
    assert_eq!(decode_cop2(cop2_waitp), Cop2Instr::Reserved(cop2_waitp));
}

#[test]
fn triace_binary_microprogram_matches_expected_quadwords() {
    // Source: `ps2autotests` (`97469ff`), `tests/vu/games/triace.{cpp,expected}`.
    let mut vu = Vu::new(Unit::Vu0);
    let init = [0xB063_B75Bu32, 0x8701_CE82, 0x46FC_C888, 0x793C_C535];
    for (i, &w) in init.iter().enumerate() {
        vu.data[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }

    let i_ctrl = UpperCtrl { i: true, ..UpperCtrl::default() };
    let e_ctrl = UpperCtrl { e: true, ..UpperCtrl::default() };
    let lower_nop = enc_lower_sp2(0, 0, 0, 0, 0x2FF);
    let program: &[(u32, u32)] = &[
        (enc_upper_nop(UpperCtrl::default()), enc_lower_t7(0x00, FieldMask::XYZW, 1, 0, 0)),
        (enc_upper_nop(i_ctrl), 0x42FE_CCCD),
        (enc_upper_muli(i_ctrl, FieldMask::X, 2, 1), 0x4254_6666),
        (enc_upper_addi(i_ctrl, FieldMask::X, 3, 2), 0x43D8_0D3E),
        (enc_upper_muli(i_ctrl, FieldMask::Y, 2, 1), 0xC7F0_79B3),
        (enc_upper_addi(i_ctrl, FieldMask::Y, 3, 2), 0x43A0_DA10),
        (enc_upper_muli(i_ctrl, FieldMask::Z, 2, 1), 0x43A0_2666),
        (enc_upper_addi(i_ctrl, FieldMask::Z, 3, 2), 0x4354_6E14),
        (enc_upper_muli(i_ctrl, FieldMask::W, 2, 1), 0x42F2_3333),
        (enc_upper_addi(i_ctrl, FieldMask::W, 3, 2), 0x3DD3_DD98),
        (enc_upper_nop(e_ctrl), lower_nop),
        (enc_upper_nop(UpperCtrl::default()), lower_nop),
    ];
    for (idx, &(upper, lower)) in program.iter().enumerate() {
        vu.write_micro_pair(idx, upper, lower);
    }

    vu.start_micro(0);
    vu.catch_up(64);
    assert!(!vu.running);
    assert_eq!(vu.read_vf(1), init);
    assert_eq!(vu.read_vf(2), [0xB3E2_A618, 0x8B5B_19E9, 0x4B1E_D4A7, 0x7D1C_A47B]);
    assert_eq!(vu.read_vf(3), [0x4254_6666, 0xC7F0_79B3, 0x4B1E_D5E7, 0x7D1C_A47B]);
}

#[test]
fn fsor_reads_status_flags_bitwise_and_binary_branch_jalr_works() {
    // Source: `ps2autotests` (`97469ff`), `tests/vu/test_runner.cpp` (`FSOR`),
    // `tests/vu/lower/branch.elf` (`JALR` same-reg and diff-reg).
    let mut vu = Vu::new(Unit::Vu0);
    vu.status_flags = 0x05A3;

    // 0: FSOR vi01, 0x0000  -> vi01 = 0x05A3
    // 1: IADDIU vi02, vi00, 5
    // 2: JALR vi02, vi02     -> link = 4, target = 5 (delay slot at 3 runs)
    // 3: IADDIU vi03, vi00, 0x0011
    // 4: IADDIU vi03, vi00, 0x00FF (skipped)
    // 5: NOP[E] | FSOR vi04, 0x0004 -> vi04 = 0x05A7
    // 6: NOP | NOP (E delay slot)
    let nop = enc_upper_nop(UpperCtrl::default());
    let e_nop = enc_upper_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
    let lower_nop = enc_lower_sp2(0, 0, 0, 0, 0x2FF);
    let pairs: &[(u32, u32)] = &[
        (nop, enc_lower_t8(0x17, 1, 0, 0x0000)),
        (nop, enc_lower_t8(0x08, 2, 0, 5)),
        (nop, enc_lower_t7(0x25, FieldMask::NONE, 2, 2, 0)),
        (nop, enc_lower_t8(0x08, 3, 0, 0x0011)),
        (nop, enc_lower_t8(0x08, 3, 0, 0x00FF)),
        (e_nop, enc_lower_t8(0x17, 4, 0, 0x0004)),
        (nop, lower_nop),
    ];
    for (idx, &(u, l)) in pairs.iter().enumerate() {
        vu.write_micro_pair(idx, u, l);
    }
    vu.start_micro(0);
    vu.catch_up(32);
    assert!(!vu.running);
    assert_eq!(vu.read_vi(1), 0x05A3);
    assert_eq!(vu.read_vi(2), 4);
    assert_eq!(vu.read_vi(3), 0x0011);
    assert_eq!(vu.read_vi(4), 0x05A7);
}

#[test]
fn fdivdelay_and_clip_multi2_binary_programs_match_expected() {
    // Source: `ps2autotests` (`97469ff`), `vu/lower/fdivdelay.elf` and `vu/upper/clip.elf`.
    // 1. DIV single delayed: VF01..=VF06 see old Q (1.0), VF07 sees new Q (0.25).
    let mut vu = Vu::new(Unit::Vu0);
    vu.q = ONE;
    vu.vf[16] = [POS_ZERO, POS_ZERO, POS_ZERO, f(4.0)];
    let nop = enc_upper_nop(UpperCtrl::default());
    let e_nop = enc_upper_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
    let lower_nop = enc_lower_sp2(0, 0, 0, 0, 0x2FF);
    let div_w = enc_lower_sp2(Bc::W as u8, Bc::W as u8, 16, 0, 0x3BC);
    vu.write_micro_pair(0, nop, div_w);
    for i in 1..=8u8 {
        vu.write_micro_pair(
            usize::from(i),
            enc_upper_mulq(UpperCtrl::default(), FieldMask::XYZW, i, 0),
            lower_nop,
        );
    }
    vu.write_micro_pair(9, e_nop, lower_nop);
    vu.write_micro_pair(10, nop, lower_nop);
    vu.start_micro(0);
    vu.catch_up(64);
    assert!(!vu.running);
    for i in 1..=6u8 {
        assert_eq!(vu.read_vf(i)[3], ONE, "VF{i:02} should still see old Q");
    }
    assert_eq!(vu.read_vf(7)[3], f(0.25));
    assert_eq!(vu.read_vf(8)[3], f(0.25));

    // 2. CLIP Multi test 2: 5 LQs (inducing VF05 RAW stall on 2nd CLIP) + 8 CLIPs + 4 FCGETs.
    let mut vu2 = Vu::new(Unit::Vu0);
    let vecs: [[u32; 4]; 5] = [
        [f(2.0), f(2.0), f(2.0), f(2.0)],
        [f(-2.0), f(-2.0), f(-2.0), f(-2.0)],
        [f(2.0), f(-2.0), f(2.0), f(2.0)],
        [f(-2.0), f(2.0), f(-2.0), f(-2.0)],
        [POS_ZERO, POS_ZERO, POS_ZERO, f(-1.0)],
    ];
    for (qi, qw) in vecs.iter().enumerate() {
        for (wi, &w) in qw.iter().enumerate() {
            let off = qi * 16 + wi * 4;
            vu2.data[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    let clip_prog: &[(u32, u32)] = &[
        (nop, enc_lower_t7(0x00, FieldMask::XYZW, 1, 0, 0)),
        (nop, enc_lower_t7(0x00, FieldMask::XYZW, 2, 0, 1)),
        (nop, enc_lower_t7(0x00, FieldMask::XYZW, 3, 0, 2)),
        (nop, enc_lower_t7(0x00, FieldMask::XYZW, 4, 0, 3)),
        (nop, enc_lower_t7(0x00, FieldMask::XYZW, 5, 0, 4)),
        (enc_upper_clip(UpperCtrl::default(), 1, 0), lower_nop),
        (enc_upper_clip(UpperCtrl::default(), 1, 5), lower_nop),
        (enc_upper_clip(UpperCtrl::default(), 2, 0), lower_nop),
        (enc_upper_clip(UpperCtrl::default(), 2, 5), lower_nop),
        (enc_upper_clip(UpperCtrl::default(), 3, 0), lower_nop),
        (enc_upper_clip(UpperCtrl::default(), 3, 5), enc_lower_t8(0x1C, 1, 0, 0)),
        (enc_upper_clip(UpperCtrl::default(), 4, 0), lower_nop),
        (enc_upper_clip(UpperCtrl::default(), 4, 5), enc_lower_t8(0x1C, 2, 0, 0)),
        (nop, lower_nop),
        (nop, enc_lower_t8(0x1C, 3, 0, 0)),
        (nop, lower_nop),
        (nop, enc_lower_t8(0x1C, 4, 0, 0)),
        (e_nop, lower_nop),
        (nop, lower_nop),
    ];
    for (idx, &(u, l)) in clip_prog.iter().enumerate() {
        vu2.write_micro_pair(idx, u, l);
    }
    vu2.start_micro(0);
    vu2.catch_up(64);
    assert!(!vu2.running);
    assert_eq!(vu2.read_vi(1), 0x0555);
    assert_eq!(vu2.read_vi(2), 0x0AAA);
    assert_eq!(vu2.read_vi(3), 0x0659);
    assert_eq!(vu2.read_vi(4), 0x09A6);
}

#[test]
fn vu1_efu_binary_microprogram_matches_efu_expected_vectors() {
    // Source: `ps2autotests` (`97469ff`), `tests/vu/lower/efu.{cpp,expected}`.
    let nop = enc_upper_nop(UpperCtrl::default());
    let e_nop = enc_upper_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
    let lower_nop = enc_lower_sp2(0, 0, 0, 0, 0x2FF);
    let waitp = enc_lower_sp2(0, 0, 0, 0, 0x7BF);
    let mfp = enc_lower_sp2(FieldMask::XYZW.0, 0, 2, 0, 0x67C);

    let run_efu = |lower_op: u32, vf1: [u32; 4]| -> u32 {
        let mut vu = Vu::new(Unit::Vu1);
        vu.vf[1] = vf1;
        vu.write_micro_pair(0, nop, lower_op);
        vu.write_micro_pair(1, nop, waitp);
        vu.write_micro_pair(2, nop, mfp);
        vu.write_micro_pair(3, e_nop, lower_nop);
        vu.write_micro_pair(4, nop, lower_nop);
        vu.start_micro(0);
        vu.catch_up(128);
        assert!(!vu.running);
        vu.read_vf(2)[0]
    };

    let inc = [0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000];
    let dec = [0x4080_0000, 0x4040_0000, 0x4000_0000, 0x3F80_0000];
    let max_mant = [0x3FFF_FFFF; 4];
    let pi = [0x4049_0FDB; 4];
    let three_pi_2 = [0x4096_CBE4; 4];
    let neg_one = [0xBF80_0000; 4];
    let zero = [0x0000_0000; 4];

    // EATAN (0x7FD, FIELD_Z)
    let eatan_z = enc_lower_sp2(Bc::Z as u8, 0, 0, 1, 0x7FD);
    assert_eq!(run_efu(eatan_z, zero), 0x33E6_0000);
    assert_eq!(run_efu(eatan_z, neg_one), 0xFFC9_0FD7);
    assert_eq!(run_efu(eatan_z, three_pi_2), 0x3FAE_4BE7);
    assert_eq!(run_efu(eatan_z, pi), 0x3FA1_9DC4);

    // EATANxy (0x77C) & EATANxz (0x77D)
    assert_eq!(run_efu(enc_lower_sp2(FieldMask::XYZW.0, 0, 0, 1, 0x77C), dec), 0x3F24_BC7D);
    assert_eq!(run_efu(enc_lower_sp2(FieldMask::XYZW.0, 0, 0, 1, 0x77D), dec), 0x3EED_6339);

    // EEXP (0x7FE, FIELD_Z)
    let eexp_z = enc_lower_sp2(Bc::Z as u8, 0, 0, 1, 0x7FE);
    assert_eq!(run_efu(eexp_z, dec), 0x3E0A_9554);
    assert_eq!(run_efu(eexp_z, neg_one), 0x402D_F0AA);
    assert_eq!(run_efu(eexp_z, pi), 0x3D31_0121);

    // ESQRT (0x7BC, FIELD_Z) & ELENG (0x73E)
    let esqrt_z = enc_lower_sp2(Bc::Z as u8, 0, 0, 1, 0x7BC);
    assert_eq!(run_efu(esqrt_z, pi), 0x3FE2_DFC4);
    assert_eq!(run_efu(esqrt_z, [0x7F80_0001; 4]), 0x5F80_0000);
    assert_eq!(run_efu(enc_lower_sp2(FieldMask::XYZ.0, 0, 0, 1, 0x73E), inc), 0x406F_7750);

    // ESADD (0x73C), ERSADD (0x73D), ESUM (0x77E)
    assert_eq!(run_efu(enc_lower_sp2(FieldMask::XYZ.0, 0, 0, 1, 0x73C), max_mant), 0x413F_FFFE);
    assert_eq!(run_efu(enc_lower_sp2(FieldMask::XYZ.0, 0, 0, 1, 0x73D), max_mant), 0x3DAA_AAAC);
    assert_eq!(run_efu(enc_lower_sp2(FieldMask::XYZW.0, 0, 0, 1, 0x77E), max_mant), 0x40FF_FFFE);

    // ESIN (0x7FC, FIELD_Z). The last four need the carry that the multiplier loses.
    let esin_z = enc_lower_sp2(Bc::Z as u8, 0, 0, 1, 0x7FC);
    assert_eq!(run_efu(esin_z, pi), 0x3B56_5DE0);
    assert_eq!(run_efu(esin_z, three_pi_2), 0xBF1A_9934);
    assert_eq!(run_efu(esin_z, [0x3F80_0000; 4]), 0x3F57_6AA4);
    assert_eq!(run_efu(esin_z, neg_one), 0xBF57_6AA4);
    assert_eq!(run_efu(esin_z, dec), 0x3F68_C815);
    assert_eq!(run_efu(esin_z, max_mant), 0x3F68_C816);

    // Verify lazy catch-up matches single-cycle stepping on a binary VU1 EFU microprogram.
    let mut vu = Vu::new(Unit::Vu1);
    vu.vf[1] = pi;
    vu.write_micro_pair(0, nop, eatan_z);
    vu.write_micro_pair(1, nop, waitp);
    vu.write_micro_pair(2, nop, mfp);
    vu.write_micro_pair(3, e_nop, lower_nop);
    vu.write_micro_pair(4, nop, lower_nop);
    vu.start_micro(0);
    assert!(lazy_matches_stepped(&vu, 0, 80));
}

#[test]
fn catch_up_until_vif_ready_stops_at_exact_completion_cycle() {
    let nop = 0x0000_02FFu32;
    let e_nop = 0x4000_02FFu32;
    let lower_nop = 0x8000_033Cu32;

    let mut vu = Vu::new(Unit::Vu1);
    vu.write_micro_pair(0, nop, lower_nop);
    vu.write_micro_pair(1, nop, lower_nop);
    vu.write_micro_pair(2, e_nop, lower_nop);
    vu.write_micro_pair(3, nop, lower_nop);
    vu.at = 100;
    vu.start_micro(0);

    // Microprogram runs 4 cycles (pairs 0, 1, 2 with E-bit, and delay slot pair 3)
    // and must stop at cycle 104 without fast-forwarding `at` to the 1000 limit.
    vu.catch_up_until_vif_ready(1000, false);
    assert!(!vu.running);
    assert_eq!(vu.at, 104);
}

#[test]
fn efu_mul_closed_form_matches_13_row_radix4_booth_reference() {
    fn add3([a, b, c]: [u64; 3]) -> [u64; 2] {
        [a ^ b ^ c, ((a & b) | (a & c) | (b & c)) << 1]
    }
    fn add4([a, b, c, d]: [u64; 4]) -> [u64; 2] {
        let [s, c] = add3([a, b, c]);
        add3([s, c, d])
    }
    // All 13 rows in 64 columns, the whole tree, and a last adder without the low 9 columns.
    fn efu_mul_ref(a: u32, b: u32) -> u32 {
        let sign_bit = (a ^ b) & 0x8000_0000;
        let ea = ((a >> 23) & 0xFF) as i32;
        let eb = ((b >> 23) & 0xFF) as i32;
        if ea == 0 || eb == 0 {
            return sign_bit;
        }
        let ma = i64::from((1u32 << 23) | (a & 0x007F_FFFF));
        let mb = (1u32 << 23) | (b & 0x007F_FFFF);
        let mut rows = [0u64; 13];
        for i in 0..13 {
            let digit = [0, 1, 1, 2, -2, -1, -1, 0][(((mb << 1) >> (2 * i)) & 7) as usize];
            // The complement of a negative row, and its +1 in the next row.
            rows[i] |= ((digit * ma - i64::from(digit < 0)) << (2 * i)) as u64;
            if digit < 0 {
                rows[i + 1] |= 1 << (2 * i);
            }
        }
        let exact = (ma * i64::from(mb)) as u64;
        assert_eq!(rows.iter().fold(0u64, |sum, &row| sum.wrapping_add(row)), exact);

        let [a0, a1] = add4([rows[0], rows[1], rows[2], rows[3]]);
        let [b0, b1] = add4([rows[5], rows[6], rows[7], rows[8]]);
        let [c0, c1] = add4([rows[9], rows[10], rows[11], rows[12]]);
        let [d0, d1] = add4([a0, a1, b0, b1]);
        let [e0, e1] = add3([c0, c1, rows[4]]);
        let [s, c] = add4([d0, d1, e0, e1]);
        assert_eq!(s.wrapping_add(c), exact);
        let total = (s & !0x1FF).wrapping_add(c & !0x1FF);

        let mut exp = ea + eb - 127;
        let sig = if total >= (1u64 << 47) {
            exp += 1;
            (total >> 24) as u32
        } else {
            (total >> 23) as u32
        };
        if exp <= 0 {
            return sign_bit;
        }
        if exp > 255 {
            return sign_bit | 0x7FFF_FFFF;
        }
        sign_bit | ((exp as u32) << 23) | (sig & 0x007F_FFFF)
    }

    let same =
        |a, b| assert_eq!(crate::float::efu_mul(a, b), efu_mul_ref(a, b), "{a:08X} x {b:08X}");
    // Exhaustive over all 16x16 low-4-bit mantissa patterns around key boundaries.
    let bases = [0x3F80_0000u32, 0x3FFF_FFF0, 0xBF80_0000, 0x4000_0000, 0x7F7F_FFF0, 0x0080_0000];
    for &ba in &bases {
        for &bb in &bases {
            for lo_a in 0..16u32 {
                for lo_b in 0..16u32 {
                    same(ba | lo_a, bb | lo_b);
                }
            }
        }
    }
    // Fractions that end in zeros: the lost carry shows in their products.
    for a in [0x3F80_0000, 0x3FA0_0000, 0x3FC0_0000, 0x3FFF_F000] {
        for low in 0..0x4000 {
            same(a, 0x3F80_0000 | low);
            same(0x3F80_0000 | low, a);
        }
    }
    // Deterministic pseudo-random pairs spanning signs, exponents, denormals, exp=255.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u32 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    for _ in 0..4096 {
        let (a, b) = (next_u32(), next_u32());
        same(a, b);
        same(a & 0xFFFF_F000, b & 0xFF80_0FFF);
    }
}

#[test]
fn fmac_pipe_advance_by_matches_single_cycle_tick_for_all_steps() {
    use crate::pipeline::{FlagWrite, FmacPipe, FmacWrite};

    let mut base = FmacPipe::default();
    base.hazards[0] = FmacWrite { reg: 3, mask: 0xF, cycles_left: 4 };
    base.hazards[1] = FmacWrite { reg: 7, mask: 0x3, cycles_left: 2 };
    // Intentionally out-of-order cycles_left to verify ascending commit order,
    // including a paired MAC+FSSET slot and an FSSET-only slot.
    base.flags[0] = FlagWrite {
        cycles_left: 4,
        update_mac: true,
        mac: 0x0081,
        update_clip: false,
        clip_bits: 0,
        update_status: false,
        status_sticky: 0,
    };
    base.flags[1] = FlagWrite {
        cycles_left: 1,
        update_mac: true,
        mac: 0x0014,
        update_clip: true,
        clip_bits: 0x2A,
        update_status: true,
        status_sticky: 0x0000,
    };
    base.flags[2] = FlagWrite {
        cycles_left: 3,
        update_mac: false,
        mac: 0,
        update_clip: true,
        clip_bits: 0x15,
        update_status: true,
        status_sticky: 0x0140,
    };
    base.flags[3] = FlagWrite {
        cycles_left: 2,
        update_mac: true,
        mac: 0x0042,
        update_clip: false,
        clip_bits: 0,
        update_status: false,
        status_sticky: 0,
    };

    for steps in 0..=6u64 {
        let mut p_tick = base;
        let mut mac_t = 0u16;
        let mut clip_t = 0x0000_003Fu32;
        let mut st_t = 0x0010u16;
        let mut active_ticks = 0u64;
        for _ in 0..steps {
            if p_tick.is_active() {
                p_tick.tick(&mut mac_t, &mut clip_t, &mut st_t);
                active_ticks += 1;
            }
        }

        let mut p_adv = base;
        let mut mac_a = 0u16;
        let mut clip_a = 0x0000_003Fu32;
        let mut st_a = 0x0010u16;
        let taken = p_adv.advance_by(steps, &mut mac_a, &mut clip_a, &mut st_a);

        assert_eq!(taken, active_ticks, "taken mismatch at steps={steps}");
        assert_eq!(p_adv, p_tick, "pipe state mismatch at steps={steps}");
        assert_eq!(mac_a, mac_t, "mac mismatch at steps={steps}");
        assert_eq!(clip_a, clip_t, "clip mismatch at steps={steps}");
        assert_eq!(st_a, st_t, "status mismatch at steps={steps}");
    }
}

#[test]
fn efu_div_gives_the_recorded_quotients() {
    let mantissa = |num: u32, den: u32| {
        crate::float::efu_div(0x3F80_0000 | (num & 0x7F_FFFF), 0x3F80_0000 | (den & 0x7F_FFFF))
            & 0x7F_FFFF
            | 0x80_0000
    };
    // `ps2autotests` (`97469ff`), `vu/lower/efu.elf`: mantissas of the divisor and of 1.0 / divisor.
    const RECIPROCALS: [(u32, u32); 31] = [
        (0xFF_FFFF, 0x80_0001), // ERCPR MAX_MANTISSA
        (0xAD_BEEF, 0xBC_98EB), // ERCPR GARBAGE2
        (0xC0_0000, 0xAA_AAAB), // ERCPR INCREASING
        (0xC9_0FDB, 0xA2_F983), // ERCPR PI_OVER2
        (0x96_CBE4, 0xD9_4CB0), // ERCPR 3PI_OVER2
        (0xBF_FFFE, 0xAA_AAAC), // ERSADD MAX_MANTISSA
        (0xE0_0000, 0x92_4925), // ERSADD INCREASING
        (0xE8_0000, 0x8D_3DCB), // ERSADD DECREASING
        (0xEC_DED9, 0x8A_5652), // ERSADD PI_OVER2
        (0x85_3D5A, 0xF5_EECB), // ERSADD 3PI_OVER2
        (0xEC_7327, 0x8A_9554), // EEXP MAX_MANTISSA
        (0xAD_F848, 0xBC_5ABF), // EEXP ONE
        (0xBC_62FF, 0xAD_F0AA), // EEXP NEGONE
        (0xA0_AF34, 0xCB_ED7F), // EEXP INCREASING
        (0x99_EF62, 0xD4_DE73), // EEXP PI_OVER2
        (0xB9_2016, 0xB1_0121), // EEXP PI
        (0xDE_A1F5, 0x93_2F25), // EEXP 3PI_OVER2
        (0xB5_04F3, 0xB5_04F3), // ERSQRT MAX
        (0x80_0000, 0x80_0000), // ERSQRT MAX_EXP
        (0x95_2108, 0xDB_BAAC), // ERSQRT GARBAGE2
        (0xDD_B3D7, 0x93_CD3A), // ERSQRT INCREASING
        (0xB5_04F3, 0xB5_04F3), // ERSQRT DECREASING
        (0xA0_6C99, 0xCC_4229), // ERSQRT PI_OVER2
        (0xE2_DFC4, 0x90_6EBB), // ERSQRT PI
        (0x8A_EE73, 0xEB_DB7A), // ERSQRT 3PI_OVER2
        (0xDD_B3D6, 0x93_CD3B), // ERLENG MAX_MANTISSA
        (0x96_77E2, 0xD9_C601), // ERLENG GARBAGE2
        (0xEF_7750, 0x88_D677), // ERLENG INCREASING
        (0xAC_5345, 0xBE_26EB), // ERLENG DECREASING
        (0xAE_1FEF, 0xBC_2FDA), // ERLENG PI_OVER2
        (0x82_97F3, 0xFA_EA7A), // ERLENG 3PI_OVER2
    ];
    for (den, want) in RECIPROCALS {
        assert_eq!(mantissa(0x80_0000, den), want, "1.0 / {den:06X}");
    }
    // The last three are the EE FPU's (`cpu/ee_fpu/muldiv.elf`, `sqrt.elf`).
    const QUOTIENTS: [(u32, u32, u32); 10] = [
        (0xFF_FFFE, 0xBF_FFFF, 0xAA_AAAA),
        (0x80_0000, 0xC0_0000, 0xAA_AAAB),
        (0x92_1FB6, 0xA4_87ED, 0xE3_5C16),
        (0x89_0FDB, 0x84_87ED, 0x84_6046),
        (0xED_97C8, 0xB6_CBE4, 0xA6_5EC8),
        (0x80_0000, 0xE0_0000, 0x92_4925),
        (0xFF_FFFF, 0xFF_FFFF, 0x80_0000),
        (0x80_0000, 0xA0_0000, 0xCC_CCCD),
        (0xC0_0000, 0xDD_B3D7, 0xDD_B3D7),
        (0xFF_FFFF, 0xB5_04F3, 0xB5_04F2),
    ];
    for (num, den, want) in QUOTIENTS {
        assert_eq!(mantissa(num, den), want, "{num:06X} / {den:06X}");
    }
}

#[test]
fn efu_div_is_within_one_and_exact_where_the_quotient_is() {
    use crate::float::efu_quotient;
    let mut seed = 0x1234_5678u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for _ in 0..200_000 {
        let [num, den] = [next(), next()].map(|word| 0x80_0000 | (word >> 9));
        // 25 digits against the exact quotient: less than one unit away.
        let error = i64::from(efu_quotient(num, den)) * i64::from(den) - (i64::from(num) << 24);
        assert!(error.abs() <= i64::from(den), "{num:06X} / {den:06X}");
        assert_eq!(efu_quotient(den, den), 1 << 24);
        assert_eq!(efu_quotient(den, 0x80_0000) >> 1, den);
    }
}

#[test]
fn integer_write_to_conditional_branch_reads_old_value_without_intervening_cycle() {
    // Source: Sony EE VU User's Manual (1-cycle integer-write-to-conditional-branch hazard).
    // 1. LQD (vi08) immediately followed by IBEQ vi04, vi08:
    //    vi04 == vi08 == 10 before LQD decrements vi08 to 9 -> IBEQ MUST see old vi08 == 10
    //    and take the branch, while vi08 retains its decremented value 9.
    let mut vu = Vu::new(Unit::Vu1);
    vu.vi[4] = 10;
    vu.vi[8] = 10;
    vu.start_micro(0);
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Lqd { dest: FieldMask::XYZW, ft: 1, is: 8 },
    ));
    assert_eq!(vu.vi[8], 9);
    assert_eq!(vu.vi_branch_delay_reg, 8);
    assert_eq!(vu.vi_branch_delay_val, 10);
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Ibeq { is: 4, it: 8, offset: 5 },
    ));
    assert!(vu.branch_pending, "IBEQ immediately after LQD must evaluate pre-decrement vi08");
    assert_eq!(vu.branch_target, 0x38);
    assert_eq!(vu.vi[8], 9);

    // 2. IAND clearing sign bit immediately followed by IBLTZ:
    //    vi07 = 0x8001 (negative), vi06 = 0x7FFF -> IAND clears bit 15 to 1,
    //    but IBLTZ on the very next cycle sees old 0x8001 (< 0) and takes the branch.
    let mut vu = Vu::new(Unit::Vu1);
    vu.vi[6] = 0x7FFF;
    vu.vi[7] = 0x8001;
    vu.start_micro(0);
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Iand { id: 7, is: 7, it: 6 },
    ));
    assert_eq!(vu.vi[7], 1);
    assert!(
        vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Ibltz { is: 7, offset: 3 },)
    );
    assert!(vu.branch_pending, "IBLTZ immediately after IAND must see pre-write negative vi07");

    // 3. Flag-check instructions (FCAND / FMAND) are explicitly exempt:
    //    IBNE immediately after FCAND must see the NEW vi01 value.
    let mut vu = Vu::new(Unit::Vu1);
    vu.clip_flags = 0x0000_0001;
    vu.vi[1] = 0;
    vu.start_micro(0);
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Fcand { imm24: 0x1 }));
    assert_eq!(vu.vi[1], 1);
    assert_eq!(vu.vi_branch_delay_reg, 0);
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Ibne { is: 1, it: 0, offset: 2 },
    ));
    assert!(vu.branch_pending, "FCAND -> IBNE must read the new vi01 value");

    // 4. An FMAC RAW stall cycle between LQD and IBEQ clears the 1-cycle hazard,
    //    so IBEQ reads the NEW (decremented) vi08 value and does NOT branch.
    let mut vu = Vu::new(Unit::Vu1);
    vu.vi[4] = 10;
    vu.vi[8] = 10;
    vu.start_micro(0);
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Add { dest: FieldMask::XYZW, fd: 2, fs: 0, ft: 0 },
        LowerOp::Lqd { dest: FieldMask::XYZW, ft: 1, is: 8 },
    ));
    assert_eq!(vu.vi[8], 9);
    // Next pair reads vf02 (written 1 cycle ago -> 3-cycle FMAC stall).
    let ibeq_with_fmac_read = (
        UpperOp::Add { dest: FieldMask::XYZW, fd: 3, fs: 2, ft: 0 },
        LowerOp::Ibeq { is: 4, it: 8, offset: 5 },
    );
    assert!(!vu.step_typed(UpperCtrl::default(), ibeq_with_fmac_read.0, ibeq_with_fmac_read.1));
    assert_eq!(vu.vi_branch_delay_reg, 0, "FMAC stall cycle must clear vi_branch_delay_reg");
    while !vu.step_typed(UpperCtrl::default(), ibeq_with_fmac_read.0, ibeq_with_fmac_read.1) {}
    assert!(!vu.branch_pending, "after FMAC stall, IBEQ must read decremented vi08 (9 != 10)");

    // 5. Unconditional JR immediately after IADDIU reads the NEW vi value.
    let mut vu = Vu::new(Unit::Vu1);
    vu.vi[5] = 1;
    vu.start_micro(0);
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Nop,
        LowerOp::Iaddiu { it: 5, is: 0, imm: 7 },
    ));
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Jr { is: 5 }));
    assert!(vu.branch_pending);
    assert_eq!(vu.branch_target, 7 * 8);
}

#[test]
fn fsset_pipelines_through_4_cycle_fmac_flag_writeback() {
    // Radiata Stories VU0 6-plane frustum-sphere culling pattern:
    // - T-3..T-1: negative FMAC ops still in flight
    // - T+0: MulQ.xy (negative) paired with FSSET 0
    // - T+1: Addw.xyz vf00, vf17, vf05w (commits before T+6)
    // - T+2: Addw.xyz vf00, vf18, vf05w (commits before T+6)
    // - T+3: Subw.yz vf00, vf18, vf05w (negative; commits between T+6 and T+7)
    // - T+6: FSAND vi02, 0x80 reads sticky Sign (SS) from T+1..T+2 only
    // - T+7: FSAND vi03, 0x02 reads non-sticky Sign (S) of T+3
    let run_cull = |vf17_x: f32| -> (u16, u16) {
        let mut vu = Vu::new(Unit::Vu0);
        vu.vf[1] = [f(-1.0), f(-2.0), f(-3.0), f(1.0)];
        vu.vf[2] = [f(-4.0), f(-5.0), f(-6.0), f(1.0)];
        vu.vf[5] = [f(0.0), f(0.0), f(0.0), f(2.0)]; // sphere radius = 2.0 in w
        vu.vf[6] = [f(-10.0), f(-20.0), f(5.0), f(1.0)]; // negative x, y
        vu.vf[17] = [f(vf17_x), f(1.0), f(1.0), f(0.0)];
        vu.vf[18] = [f(1.0), f(0.5), f(0.5), f(0.0)];
        vu.q = f(0.5); // MulQ.xy produces (-5.0, -10.0) -> negative!
        vu.start_micro(0);

        // T-3..T-1: three negative FMAC ops occupy the 4-cycle queue.
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::Add { dest: FieldMask::XYZ, fd: 10, fs: 1, ft: 2 },
            LowerOp::Nop,
        ));
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::Add { dest: FieldMask::XYZ, fd: 11, fs: 1, ft: 2 },
            LowerOp::Nop,
        ));
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::Add { dest: FieldMask::XYZ, fd: 12, fs: 1, ft: 2 },
            LowerOp::Nop,
        ));
        // T+0: MulQ.xy (negative) paired with FSSET 0.
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::MulQ { dest: FieldMask(0b1100), fd: 6, fs: 6 },
            LowerOp::Fsset { imm12: 0 },
        ));
        // T+1: Addw.xyz vf00, vf17, vf05w -> commits before T+6.
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::AddBc { dest: FieldMask::XYZ, fd: 0, fs: 17, ft: 5, bc: Bc::W },
            LowerOp::Nop,
        ));
        // T+2: Addw.xyz vf00, vf18, vf05w -> commits before T+6.
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::AddBc { dest: FieldMask::XYZ, fd: 0, fs: 18, ft: 5, bc: Bc::W },
            LowerOp::Nop,
        ));
        // T+3: Subw.yz vf00, vf18, vf05w (0.5 - 2.0 = -1.5 -> S=1) -> commits before T+7.
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::SubBc { dest: FieldMask(0b0110), fd: 0, fs: 18, ft: 5, bc: Bc::W },
            LowerOp::Nop,
        ));
        // T+4: Nop.
        assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Nop));
        // T+5: Subw.z vf08, vf06, vf05w.
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::SubBc { dest: FieldMask::Z, fd: 8, fs: 6, ft: 5, bc: Bc::W },
            LowerOp::Nop,
        ));
        // T+6: [E] Addw.z vf09, vf06, vf05w | FSAND vi02, 0x80.
        assert!(vu.step_typed(
            UpperCtrl { e: true, ..UpperCtrl::default() },
            UpperOp::AddBc { dest: FieldMask::Z, fd: 9, fs: 6, ft: 5, bc: Bc::W },
            LowerOp::Fsand { it: 2, imm12: 0x0080 },
        ));
        // T+7: delay slot Nop | FSAND vi03, 0x02.
        assert!(vu.step_typed(
            UpperCtrl::default(),
            UpperOp::Nop,
            LowerOp::Fsand { it: 3, imm12: 0x0002 },
        ));
        assert!(!vu.running);
        (vu.vi[2], vu.vi[3])
    };

    // Inside frustum: vf17 + 2.0 > 0 and vf18 + 2.0 > 0 -> SS must be 0 despite
    // prior T-3..T-1 negative FMACs and same-cycle negative MulQ!
    assert_eq!(run_cull(1.0), (0x0000, 0x0002));
    // Outside frustum: vf17.x = -5.0 -> -5.0 + 2.0 = -3.0 < 0 -> SS must be 0x80!
    assert_eq!(run_cull(-5.0), (0x0080, 0x0002));
}

#[test]
fn fsset_nonzero_sticky_mask_ors_later_fmac_and_cop2_ctc2_clears_pending() {
    let mut vu = Vu::new(Unit::Vu0);
    vu.vf[1] = [f(-2.0), f(3.0), f(1.0), f(1.0)];
    vu.vf[2] = [f(2.0), f(1.0), f(1.0), f(1.0)];
    vu.vf[3] = [f(2.0), f(-3.0), f(1.0), f(1.0)];
    vu.start_micro(0);

    // Cycle 0: Mul (negative x -> S=1, SS=1) paired with FSSET 0x0140 (US | ZS).
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Mul { dest: FieldMask::XYZW, fd: 4, fs: 1, ft: 2 },
        LowerOp::Fsset { imm12: 0x0140 },
    ));
    // Cycle 1: Add vf1 + vf3 = (0.0, 0.0, 2.0, 2.0) -> Z=1, S=0 (ORs ZS=0x40).
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Add { dest: FieldMask::XYZW, fd: 5, fs: 1, ft: 3 },
        LowerOp::Nop,
    ));
    // Cycle 2: Sub vf0 - vf2 = (-2.0, -1.0, -1.0, 0.0) -> Z=1, S=1 (ORs ZS|SS=0xC0).
    assert!(vu.step_typed(
        UpperCtrl::default(),
        UpperOp::Sub { dest: FieldMask::XYZW, fd: 6, fs: 0, ft: 2 },
        LowerOp::Nop,
    ));
    // Cycle 3: Nop -> commits Cycle 0 at end of this cycle!
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Nop));
    // After Cycle 0 commits: Mul set S=0x02 (current), then FSSET overwrote sticky
    // bits 11..6 to 0x0140 (clearing Mul's SS=0x80) while preserving current S=0x02.
    assert_eq!(vu.status_flags, 0x0142);

    // Cycle 4: Nop -> commits Cycle 1 (Z=1, S=0, ORs ZS=0x40 into 0x0140 -> 0x0141).
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Nop));
    assert_eq!(vu.status_flags, 0x0141);

    // Cycle 5: Nop -> commits Cycle 2 (Z=1, S=1, ORs ZS|SS=0xC0 into 0x0140 -> 0x01C3).
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Nop));
    assert_eq!(vu.status_flags, 0x01C3);

    // End microprogram with a pending FSSET 0 in flight, then verify CTC2 vi16
    // clears the pending FSSET so it cannot overwrite the EE's CTC2 write.
    assert!(vu.step_typed(
        UpperCtrl { e: true, ..UpperCtrl::default() },
        UpperOp::Nop,
        LowerOp::Nop,
    ));
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Fsset { imm12: 0 }));
    assert!(!vu.running);
    assert!(vu.fmac.is_active());
    let now = vu.at + 1;
    // CTC2 $t0, vi16 (fmt=0x06, rd=16) writing 0x0280 (OS | SS).
    let ctc2_status = (0x12u32 << 26) | (0x06u32 << 21) | (16u32 << 11);
    assert_eq!(vu.exec_cop2(ctc2_status, [0x0280, 0, 0, 0], now), Cop2Outcome::Completed);
    // Advance 4 more cycles via CFC2 vi16: sticky bits must remain 0x0280!
    let cfc2_status = (0x12u32 << 26) | (0x02u32 << 21) | (1u32 << 16) | (16u32 << 11);
    let out = vu.exec_cop2(cfc2_status, [0; 4], now + 4);
    assert_eq!(out, Cop2Outcome::WriteGpr32 { rt: 1, value: 0x0283 });

    // Verify FBRST reset clears any pending FSSET entry cleanly.
    vu.start_micro(0);
    assert!(vu.step_typed(UpperCtrl::default(), UpperOp::Nop, LowerOp::Fsset { imm12: 0x0FC0 }));
    assert!(vu.fmac.is_active());
    vu.apply_fbrst(0x01);
    assert!(!vu.fmac.is_active());
    assert_eq!(vu.status_flags, 0);
}
