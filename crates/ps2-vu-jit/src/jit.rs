//! Native x86_64/SSE2 dynamic recompiler for VU0 and VU1 microprograms.
//!
//! All `unsafe` code in `ps2-vu-jit` is isolated in this module:
//! - Entering compiled x86_64/SSE2 machine code in `forge_jit_memory::CodeMemory`.
//! - Passing raw pointers to `Vu::vf`, `Vu::vi`, `Vu::data`, and the dispatch
//!   table that stay valid for the synchronous duration of one [`VuJit::catch_up`].
#![allow(unsafe_code)]

use core::mem::offset_of;

use forge_jit_memory::CodeMemory;
use ps2_code_parts::{CodeParts, Dropped};
use ps2_types::Cycle;
use ps2_types::bus::{
    VU0_DIRECT_PENDING, VU0_FLAGS_DUE, Vu0DirectBridge, Vu0DirectReq, Vu0DirectSlot,
};
use ps2_types::sched::Timed;
use ps2_vu::float;
use ps2_vu::float::{ONE, POS_ZERO};
use ps2_vu::isa::{Bc, EfuOp, FieldMask, LowerOp, UpperCtrl, UpperOp, decode_lower, decode_upper};
use ps2_vu::pipeline::{FmacWrite, update_status_from_mac};
use ps2_vu::{FMAC_LATENCY, Unit, Vu, eval_efu, for_each_fmac_read, for_each_fmac_write};

use crate::VuJitStats;
use crate::x64::{Asm, Cc, Label, Reg, V, Xmm};

/// The memory for the compiled code of a unit ([`CodeParts`]).
const CODE_PARTS: usize = 8;
const CODE_PART_BYTES: usize = 1024 * 1024;

/// How many contents of the program memory have compiled code. One more takes the place of the
/// one that was not run for longest.
const MAX_CACHED_PROGRAMS: usize = 64;

/// Maximum 64-bit VU instruction pairs compiled into one basic block.
const MAX_BLOCK_PAIRS: usize = 64;
/// The longest block in cycles: its pairs, and its stalls for FMAC results.
const MAX_BLOCK_CYCLES: usize = 192;

/// Host MXCSR for PS2 VU arithmetic: FTZ (bit 15) | RTZ (bits 14..13 = 3) |
/// all exceptions masked (bits 12..7 = 0x3F) | DAZ (bit 6).
const VU_MXCSR: u32 = 0xFFC0;

const EXIT_LIMIT: u32 = 0;
const EXIT_UNCOMPILED: u32 = 1;
const EXIT_INTERP: u32 = 2;
const EXIT_NEAR_LIMIT: u32 = 3;
const EXIT_XGKICK: u32 = 4;
const EXIT_EBIT_DONE: u32 = 5;

/// Bit 31 of a `mac_p_val` entry: also applies 4-cycle pipelined `FSSET`
/// (`sticky = (entry >> 16) & 0x0FC0`) after any same-cycle MAC update.
const MAC_ENTRY_FSSET: u32 = 0x8000_0000;
/// Bit 30 of a `mac_p_val` entry: `FSSET`-only slot (no MAC flag write).
const MAC_ENTRY_NO_MAC: u32 = 0x4000_0000;

/// Shared control and constant table pinned in `RBP` while running compiled VU code.
#[repr(C, align(16))]
struct VuJitContext {
    /// 16-entry lane blend masks for `FieldMask(0..16)` (`bit 3=x .. bit 0=w`).
    lane_masks: [[u32; 4]; 16],
    /// `[0x7FFF_FFFF; 4]` for `ABS`, `MAX`/`MINI`, `FTOI`, and overflow clamping.
    abs_mask: [u32; 4],
    /// `[0x8000_0000; 4]` for sign-bit and `i32::MIN` checks.
    sign_mask: [u32; 4],
    /// `[0x7F80_0000; 4]` for exponent `0x00` / `0xFF` detection.
    exp_mask: [u32; 4],
    /// `[0x0080_0000; 4]`: one step of the exponent.
    exp_lsb_mask: [u32; 4],
    /// `[0x7F7F_FFFE; 4]`: a magnitude above it is not one that IEEE arithmetic can be
    /// trusted with (exponent 255, or a result that saturated).
    ieee_limit: [u32; 4],
    /// 2 and 64 as exponents.
    exp_2: [u32; 4],
    exp_64: [u32; 4],
    ieee_max: [u32; 4],
    ieee_min: [u32; 4],
    exp_24: [u32; 4],
    /// Operands and results of `jit_float_helper`, and the registers its thunk keeps.
    float_x: [u32; 4],
    float_y: [u32; 4],
    float_acc: [u32; 4],
    float_result: [u32; 4],
    float_saved: [[u32; 4]; 10],
    /// `ITOF4/12/15` scale factors (`2^-4`, `2^-12`, `2^-15`).
    itof4_scale: [u32; 4],
    itof12_scale: [u32; 4],
    itof15_scale: [u32; 4],
    /// `FTOI4/12/15` scale factors (`2^4`, `2^12`, `2^15`).
    ftoi4_scale: [u32; 4],
    ftoi12_scale: [u32; 4],
    ftoi15_scale: [u32; 4],
    /// 16-entry LUT reversing SSE `movmskps` bit order (`[w,z,y,x]`) to VU
    /// `FieldMask`/MAC order (`[x,y,z,w]`).
    /// 256-entry LUT mapping low byte of `mac_flags` (`Z`/`S`) to `Status`
    /// current + sticky bits (`cur | (cur << 6)`).
    mac_to_status_lut: [u16; 256],
    /// Pre-upper snapshot of a single VF register when lower reads upper's dest VF.
    snap_vf: [u32; 4],
    vf_ptr: *mut [u32; 4],
    vi_ptr: *mut u16,
    data_ptr: *mut u8,
    acc_ptr: *mut [u32; 4],
    dispatch_ptr: *const *const u8,
    short_dispatch_ptr: *const *const u8,
    exit_trampoline: *const u8,
    efu_helper: *const u8,
    float_helper: *const u8,
    float_thunk: *const u8,
    xgkick_helper: *const u8,
    xgkick_thunk: *const u8,
    xgkick_pipe_ptr: *mut (),
    xgkick_ready_ptr: *mut bool,
    xgkick_data_len: usize,
    xgkick_sink_fn: *const u8,
    xgkick_sink_data: *mut (),
    scaled_mul: *const u8,
    scaled_add: *const u8,
    cycles: u64,
    limit: u64,
    fdiv_ready_at: u64,
    efu_ready_at: u64,
    saved_r8: u64,
    saved_vi_regs: [u64; 3],
    clip_p_at: [u64; 4],
    clip_p_bits: [u32; 4],
    mac_p_at: [u64; 4],
    mac_p_val: [u32; 4],
    /// `Q`, and the bits [`FDIV_FLAGS`] of the status register, which compiled code changes only
    /// when a division ends.
    q_and_flags: [u32; 2],
    /// What `q_and_flags` becomes when the running division ends, or its value when none runs.
    pending_q_and_flags: [u32; 2],
    p_reg: u32,
    pending_p: u32,
    i_reg: u32,
    clip_flags: u32,
    mac_flags: u32,
    status_flags: u32,
    tpc: u32,
    br_target: u32,
    exit_reason: u32,
    vu_mxcsr: u32,
    /// Overflow bits of the MAC flags (15..12) from `jit_float_helper`.
    float_overflow: u32,
    /// The MXCSR that Rust code runs with.
    rust_mxcsr: u32,
    vif_itop: u16,
    vif_top: u16,
    xgkick_addr: u16,
    /// Vector registers written shortly before an exit ([`pack_write`]), 0 for none, and
    /// the time from which their cycles count.
    exit_writes: [u32; 3],
    exit_writes_at: u64,
    /// `R13` before the last pair that may have waited for FDIV or the EFU.
    before_wait: u64,
    /// Cycle (`R13 + idx + 1`) at which a 1-cycle integer-branch delay hazard
    /// applies (`u64::MAX` when none).
    vi_branch_delay_at: u64,
    /// Pre-write value of `vi[vi_branch_delay_reg]` for the 1-cycle branch hazard.
    vi_branch_delay_val: u16,
    /// Non-zero `vi` register (`1..=15`) with an active 1-cycle branch hazard, or `0`.
    vi_branch_delay_reg: u8,
    branch_pending: u8,
    interlock_released: u8,
    /// Direct EE->VU0 bridge: cached `enter_from_ee_fn` pointer and `Vu` field pointers.
    enter_from_ee_ptr: *const u8,
    vu_direct_slots_ptr: *const Vu0DirectSlot,
    vu_at_ptr: *mut u64,
    vu_tpc_ptr: *mut u16,
    vu_mac_ptr: *mut u16,
    vu_status_ptr: *mut u16,
    vu_q_ptr: *mut u32,
    vu_i_ptr: *mut u32,
    vu_clip_ptr: *mut u32,
    vu_interlock_released_ptr: *mut u8,
    vu_stats_entries_ptr: *mut u64,
    vu_deadline_ptr: *mut u64,
    vu_slice_cycles: u64,
    /// Non-zero when a direct EE->VU0 call left uncommitted `exit_writes`/`mac_p`/`clip_p`
    /// in this `VuJitContext` (ending at `vu_deferred_end_at`).
    vu_deferred_end_at: u64,
    vu_deferred_commit_at: u64,
    vu_deferred_exit_mask: u32,
    vu_deferred_flags: u8,
    /// `1` when VU0 is clean and eligible for direct EE->VU0 assembly dispatch.
    vu_direct_ready: u8,
}

const OFF_LANE_MASKS: i32 = offset_of!(VuJitContext, lane_masks) as i32;
const OFF_ABS_MASK: i32 = offset_of!(VuJitContext, abs_mask) as i32;
const OFF_SIGN_MASK: i32 = offset_of!(VuJitContext, sign_mask) as i32;
const OFF_EXP_MASK: i32 = offset_of!(VuJitContext, exp_mask) as i32;
const OFF_EXP_LSB_MASK: i32 = offset_of!(VuJitContext, exp_lsb_mask) as i32;
const OFF_IEEE_LIMIT: i32 = offset_of!(VuJitContext, ieee_limit) as i32;
const OFF_EXP_2: i32 = offset_of!(VuJitContext, exp_2) as i32;
const OFF_EXP_64: i32 = offset_of!(VuJitContext, exp_64) as i32;
const OFF_IEEE_MAX: i32 = offset_of!(VuJitContext, ieee_max) as i32;
const OFF_IEEE_MIN: i32 = offset_of!(VuJitContext, ieee_min) as i32;
const OFF_EXP_24: i32 = offset_of!(VuJitContext, exp_24) as i32;
const OFF_ITOF4_SCALE: i32 = offset_of!(VuJitContext, itof4_scale) as i32;
const OFF_ITOF12_SCALE: i32 = offset_of!(VuJitContext, itof12_scale) as i32;
const OFF_ITOF15_SCALE: i32 = offset_of!(VuJitContext, itof15_scale) as i32;
const OFF_FTOI4_SCALE: i32 = offset_of!(VuJitContext, ftoi4_scale) as i32;
const OFF_FTOI12_SCALE: i32 = offset_of!(VuJitContext, ftoi12_scale) as i32;
const OFF_FTOI15_SCALE: i32 = offset_of!(VuJitContext, ftoi15_scale) as i32;
const OFF_MAC_TO_STATUS_LUT: i32 = offset_of!(VuJitContext, mac_to_status_lut) as i32;
const OFF_SNAP_VF: i32 = offset_of!(VuJitContext, snap_vf) as i32;
const OFF_VF_PTR: i32 = offset_of!(VuJitContext, vf_ptr) as i32;
const OFF_VI_PTR: i32 = offset_of!(VuJitContext, vi_ptr) as i32;
const OFF_DATA_PTR: i32 = offset_of!(VuJitContext, data_ptr) as i32;
const OFF_ACC_PTR: i32 = offset_of!(VuJitContext, acc_ptr) as i32;
const OFF_DISPATCH_PTR: i32 = offset_of!(VuJitContext, dispatch_ptr) as i32;
const OFF_SHORT_DISPATCH_PTR: i32 = offset_of!(VuJitContext, short_dispatch_ptr) as i32;
const OFF_EXIT_TRAMPOLINE: i32 = offset_of!(VuJitContext, exit_trampoline) as i32;
const OFF_FLOAT_X: i32 = offset_of!(VuJitContext, float_x) as i32;
const OFF_FLOAT_Y: i32 = offset_of!(VuJitContext, float_y) as i32;
const OFF_FLOAT_ACC: i32 = offset_of!(VuJitContext, float_acc) as i32;
const OFF_FLOAT_RESULT: i32 = offset_of!(VuJitContext, float_result) as i32;
const OFF_FLOAT_SAVED: i32 = offset_of!(VuJitContext, float_saved) as i32;
const OFF_FLOAT_HELPER: i32 = offset_of!(VuJitContext, float_helper) as i32;
const OFF_FLOAT_THUNK: i32 = offset_of!(VuJitContext, float_thunk) as i32;
const OFF_XGKICK_HELPER: i32 = offset_of!(VuJitContext, xgkick_helper) as i32;
const OFF_XGKICK_THUNK: i32 = offset_of!(VuJitContext, xgkick_thunk) as i32;
const OFF_SCALED_MUL: i32 = offset_of!(VuJitContext, scaled_mul) as i32;
const OFF_SCALED_ADD: i32 = offset_of!(VuJitContext, scaled_add) as i32;
const OFF_RUST_MXCSR: i32 = offset_of!(VuJitContext, rust_mxcsr) as i32;
const OFF_FLOAT_OVERFLOW: i32 = offset_of!(VuJitContext, float_overflow) as i32;
const OFF_EFU_HELPER: i32 = offset_of!(VuJitContext, efu_helper) as i32;
const OFF_CYCLES: i32 = offset_of!(VuJitContext, cycles) as i32;
const OFF_LIMIT: i32 = offset_of!(VuJitContext, limit) as i32;
const OFF_FDIV_READY_AT: i32 = offset_of!(VuJitContext, fdiv_ready_at) as i32;
const OFF_EFU_READY_AT: i32 = offset_of!(VuJitContext, efu_ready_at) as i32;
const OFF_SAVED_R8: i32 = offset_of!(VuJitContext, saved_r8) as i32;
const OFF_SAVED_VI_REGS: i32 = offset_of!(VuJitContext, saved_vi_regs) as i32;
const OFF_CLIP_P_AT: i32 = offset_of!(VuJitContext, clip_p_at) as i32;
const OFF_CLIP_P_BITS: i32 = offset_of!(VuJitContext, clip_p_bits) as i32;
const OFF_MAC_P_AT: i32 = offset_of!(VuJitContext, mac_p_at) as i32;
const OFF_MAC_P_VAL: i32 = offset_of!(VuJitContext, mac_p_val) as i32;
const OFF_Q: i32 = offset_of!(VuJitContext, q_and_flags) as i32;
const OFF_PENDING_Q: i32 = offset_of!(VuJitContext, pending_q_and_flags) as i32;
const OFF_PENDING_FDIV_FLAGS: i32 = OFF_PENDING_Q + 4;
const OFF_P_REG: i32 = offset_of!(VuJitContext, p_reg) as i32;
const OFF_PENDING_P: i32 = offset_of!(VuJitContext, pending_p) as i32;
const OFF_I_REG: i32 = offset_of!(VuJitContext, i_reg) as i32;
const OFF_CLIP_FLAGS: i32 = offset_of!(VuJitContext, clip_flags) as i32;
const OFF_MAC_FLAGS: i32 = offset_of!(VuJitContext, mac_flags) as i32;
const OFF_STATUS_FLAGS: i32 = offset_of!(VuJitContext, status_flags) as i32;
const OFF_TPC: i32 = offset_of!(VuJitContext, tpc) as i32;
const OFF_BR_TARGET: i32 = offset_of!(VuJitContext, br_target) as i32;
const OFF_EXIT_REASON: i32 = offset_of!(VuJitContext, exit_reason) as i32;
const OFF_VU_MXCSR: i32 = offset_of!(VuJitContext, vu_mxcsr) as i32;
const OFF_VIF_ITOP: i32 = offset_of!(VuJitContext, vif_itop) as i32;
const OFF_VIF_TOP: i32 = offset_of!(VuJitContext, vif_top) as i32;
const OFF_XGKICK_ADDR: i32 = offset_of!(VuJitContext, xgkick_addr) as i32;
const OFF_EXIT_WRITES: i32 = offset_of!(VuJitContext, exit_writes) as i32;
const OFF_EXIT_WRITES_AT: i32 = offset_of!(VuJitContext, exit_writes_at) as i32;
const OFF_BEFORE_WAIT: i32 = offset_of!(VuJitContext, before_wait) as i32;
const OFF_VI_BRANCH_DELAY_AT: i32 = offset_of!(VuJitContext, vi_branch_delay_at) as i32;
const OFF_VI_BRANCH_DELAY_VAL: i32 = offset_of!(VuJitContext, vi_branch_delay_val) as i32;
const OFF_VI_BRANCH_DELAY_REG: i32 = offset_of!(VuJitContext, vi_branch_delay_reg) as i32;
const OFF_BRANCH_PENDING: i32 = offset_of!(VuJitContext, branch_pending) as i32;
const OFF_INTERLOCK_RELEASED: i32 = offset_of!(VuJitContext, interlock_released) as i32;
const OFF_ENTER_FROM_EE_PTR: i32 = offset_of!(VuJitContext, enter_from_ee_ptr) as i32;
const OFF_VU_DIRECT_SLOTS_PTR: i32 = offset_of!(VuJitContext, vu_direct_slots_ptr) as i32;
const OFF_VU_AT_PTR: i32 = offset_of!(VuJitContext, vu_at_ptr) as i32;
const OFF_VU_TPC_PTR: i32 = offset_of!(VuJitContext, vu_tpc_ptr) as i32;
const OFF_VU_MAC_PTR: i32 = offset_of!(VuJitContext, vu_mac_ptr) as i32;
const OFF_VU_STATUS_PTR: i32 = offset_of!(VuJitContext, vu_status_ptr) as i32;
const OFF_VU_Q_PTR: i32 = offset_of!(VuJitContext, vu_q_ptr) as i32;
const OFF_VU_I_PTR: i32 = offset_of!(VuJitContext, vu_i_ptr) as i32;
const OFF_VU_CLIP_PTR: i32 = offset_of!(VuJitContext, vu_clip_ptr) as i32;
const OFF_VU_INTERLOCK_RELEASED_PTR: i32 =
    offset_of!(VuJitContext, vu_interlock_released_ptr) as i32;
const OFF_VU_STATS_ENTRIES_PTR: i32 = offset_of!(VuJitContext, vu_stats_entries_ptr) as i32;
const OFF_VU_DEADLINE_PTR: i32 = offset_of!(VuJitContext, vu_deadline_ptr) as i32;
const OFF_VU_SLICE_CYCLES: i32 = offset_of!(VuJitContext, vu_slice_cycles) as i32;
const OFF_VU_DEFERRED_END_AT: i32 = offset_of!(VuJitContext, vu_deferred_end_at) as i32;
const OFF_VU_DEFERRED_COMMIT_AT: i32 = offset_of!(VuJitContext, vu_deferred_commit_at) as i32;
const OFF_VU_DEFERRED_EXIT_MASK: i32 = offset_of!(VuJitContext, vu_deferred_exit_mask) as i32;
const OFF_VU_DEFERRED_FLAGS: i32 = offset_of!(VuJitContext, vu_deferred_flags) as i32;
const OFF_VU_DIRECT_READY: i32 = offset_of!(VuJitContext, vu_direct_ready) as i32;

const SLOT_CODE: i32 = offset_of!(Vu0DirectSlot, code) as i32;
const SLOT_DELAY_USES: i32 = offset_of!(Vu0DirectSlot, delay_uses) as i32;
const SLOT_ENTRY_READS: i32 = offset_of!(Vu0DirectSlot, entry_reads) as i32;
const SLOT_EXIT_WRITES: i32 = offset_of!(Vu0DirectSlot, exit_writes) as i32;
const SLOT_CYCLES: i32 = offset_of!(Vu0DirectSlot, cycles) as i32;
const SLOT_EARLY: i32 = offset_of!(Vu0DirectSlot, early) as i32;
const SLOT_FLAGS: i32 = offset_of!(Vu0DirectSlot, flags) as i32;
const _: () = assert!(core::mem::size_of::<Vu0DirectSlot>() == 32);

const REQ_CALL_AT: i32 = offset_of!(Vu0DirectReq, call_at) as i32;
const REQ_NOW: i32 = offset_of!(Vu0DirectReq, now) as i32;
const REQ_END: i32 = offset_of!(Vu0DirectReq, end) as i32;
const REQ_STALL_DELTA: i32 = offset_of!(Vu0DirectReq, stall_delta) as i32;
const REQ_CALL_ADDR: i32 = offset_of!(Vu0DirectReq, call_addr) as i32;
const REQ_IS_QMTC2_I: i32 = offset_of!(Vu0DirectReq, is_qmtc2_i) as i32;
const REQ_RD: i32 = offset_of!(Vu0DirectReq, rd) as i32;
const REQ_OUT_VU0_BUSY: i32 = offset_of!(Vu0DirectReq, out_vu0_busy) as i32;
const REQ_CALL_DUE: i32 = offset_of!(Vu0DirectReq, call_due) as i32;

/// Host C ABI integer argument registers (`System V` on Unix, `Win64` on Windows).
#[cfg(unix)]
const ABI_ARG0: Reg = Reg::Rdi;
#[cfg(unix)]
const ABI_ARG1: Reg = Reg::Rsi;
#[cfg(unix)]
const ABI_ARG2: Reg = Reg::Rdx;

#[cfg(windows)]
const ABI_ARG0: Reg = Reg::Rcx;
#[cfg(windows)]
const ABI_ARG1: Reg = Reg::Rdx;
#[cfg(windows)]
const ABI_ARG2: Reg = Reg::R8;

type EnterFn = unsafe extern "C" fn(*mut VuJitContext, *const u8);

#[derive(Clone, Copy)]
struct VuLinkSite {
    site: *const u8,
    /// The jump there while the block that it leads to is not compiled.
    unlinked: [u8; 5],
}

#[derive(Clone, Copy)]
struct VuPendingLink {
    site_off: usize,
    target_tpc: u16,
}

#[inline]
fn make_jmp_rel32(site: *const u8, target: *const u8) -> [u8; 5] {
    let rel = (target as isize).wrapping_sub((site as isize).wrapping_add(5)) as i32;
    let b = rel.to_le_bytes();
    [0xE9, b[0], b[1], b[2], b[3]]
}

#[inline]
const fn efu_op_tag(op: EfuOp) -> u32 {
    match op {
        EfuOp::Eatan => 0,
        EfuOp::EatanXy => 1,
        EfuOp::EatanXz => 2,
        EfuOp::Eexp => 3,
        EfuOp::Eleng => 4,
        EfuOp::Ercpr => 5,
        EfuOp::Erleng => 6,
        EfuOp::Ersadd => 7,
        EfuOp::Ersqrt => 8,
        EfuOp::Esadd => 9,
        EfuOp::Esin => 10,
        EfuOp::Esqrt => 11,
        EfuOp::Esum => 12,
    }
}

/// Evaluates a VU1 EFU operation from compiled x86_64 code via `ps2_vu::eval_efu`
/// (pure integer arithmetic; zero host MXCSR dependence).
///
/// # Safety
/// `src_vf` must point to a valid aligned/readable `[u32; 4]` (either `&vu.vf[fs]`
/// or `&ctx.snap_vf`), `op_tag` must be `0..=12`, and `fsf` must be `0..=3`.
unsafe extern "C" fn jit_efu_helper(src_vf: *const [u32; 4], op_tag: u32, fsf: u32) -> u32 {
    let op = match op_tag {
        0 => EfuOp::Eatan,
        1 => EfuOp::EatanXy,
        2 => EfuOp::EatanXz,
        3 => EfuOp::Eexp,
        4 => EfuOp::Eleng,
        5 => EfuOp::Ercpr,
        6 => EfuOp::Erleng,
        7 => EfuOp::Ersadd,
        8 => EfuOp::Ersqrt,
        9 => EfuOp::Esadd,
        10 => EfuOp::Esin,
        11 => EfuOp::Esqrt,
        _ => EfuOp::Esum,
    };
    let bc = match fsf & 3 {
        0 => Bc::X,
        1 => Bc::Y,
        2 => Bc::Z,
        _ => Bc::W,
    };
    // SAFETY: Caller guarantees `src_vf` points to a valid `[u32; 4]` inside
    // `Vu::vf` or `VuJitContext::snap_vf` for the synchronous duration of this call.
    let fs = unsafe { *src_vf };
    eval_efu(op, fs, bc)
}

/// Type-erased trampoline for invoking a `&mut F` PATH1 slice sink from `jit_xgkick_helper`.
///
/// # Safety
/// `data` must point to a valid, exclusively borrowed `F` for the duration of the call.
unsafe fn invoke_path1_sink<F: FnMut(&[u8]) -> usize>(data: *mut (), bytes: &[u8]) -> usize {
    // SAFETY: Caller guarantees `data` is a live `&mut F` set by `catch_up_inner`.
    let f = unsafe { &mut *(data.cast::<F>()) };
    f(bytes)
}

/// Executes a VU1 `XGKICK` from inside compiled x86_64 code, streaming the entire
/// GIF packet straight from VU1 data memory into the PATH1 sink without exiting JIT.
///
/// # Safety
/// `ctx` must be the active `VuJitContext` with valid `data_ptr`, `xgkick_pipe_ptr`,
/// `xgkick_ready_ptr`, and (when `xgkick_sink_fn` is non-null) matching `xgkick_sink_data`.
unsafe extern "C" fn jit_xgkick_helper(ctx: *mut VuJitContext, addr: u32) {
    // SAFETY: `catch_up_inner` initializes these pointers to disjoint fields of `Vu`
    // and the local `path1_sink` before entering compiled code and clears them on return.
    let ctx = unsafe { &mut *ctx };
    if ctx.xgkick_pipe_ptr.is_null() {
        return;
    }
    // SAFETY: `xgkick_pipe_ptr` points to `vu.xgkick`, disjoint from `vf`/`vi`/`acc`/`data`.
    let xgkick = unsafe { &mut *ctx.xgkick_pipe_ptr.cast::<ps2_vu::pipeline::XgKickPipe>() };
    // SAFETY: `data_ptr` and `xgkick_data_len` describe `vu.data` (read-only during this call).
    let data = unsafe { core::slice::from_raw_parts(ctx.data_ptr, ctx.xgkick_data_len) };
    // SAFETY: `xgkick_ready_ptr` points to `vu.signals.gif_path1_ready`, disjoint from other ptrs.
    let ready = unsafe { &mut *ctx.xgkick_ready_ptr };
    if !ctx.xgkick_sink_fn.is_null() {
        // SAFETY: `xgkick_sink_fn` was set to `invoke_path1_sink::<F>` in `catch_up_inner`.
        let sink_fn: unsafe fn(*mut (), &[u8]) -> usize =
            unsafe { core::mem::transmute(ctx.xgkick_sink_fn) };
        let sink_data = ctx.xgkick_sink_data;
        let mut call_sink = |bytes: &[u8]| {
            // SAFETY: `sink_data` matches `F` of `sink_fn` and stays borrowed during `enter_fn`.
            unsafe { sink_fn(sink_data, bytes) }
        };
        if xgkick.active {
            let _ = xgkick.stream_direct_bytes(data, 16384, &mut call_sink);
        }
        xgkick.kick(addr as u16);
        if xgkick.active {
            let spent = xgkick.stream_direct_bytes(data, 16384, &mut call_sink);
            if spent == 0 && xgkick.active {
                *ready = false;
            }
        }
    } else {
        xgkick.kick(addr as u16);
        if xgkick.active {
            xgkick.tick(data, *ready);
        }
    }
}

/// Fast 64-bit content hash over 8-byte aligned VU microcode memory (4 KiB VU0 / 16 KiB VU1).
#[inline]
fn hash_vu_code(code: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for chunk in code.as_chunks::<8>().0 {
        let w = u64::from_le_bytes(*chunk);
        h = (h.rotate_left(5) ^ w).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    h
}

/// A register, its fields, and the cycles left until they are ready.
type PendingWrite = (u8, u8, i32);

/// Per-block register/flag usage bitmask for [`ReleaseAtEnd`].
const REL_USES_I: u8 = 1 << 0;
const REL_USES_Q: u8 = 1 << 1;
const REL_USES_CLIP: u8 = 1 << 2;
const REL_USES_FS: u8 = 1 << 3;
const REL_USES_XITOP: u8 = 1 << 4;

/// What [`VuJit::run_to_end_with_release`] has to know of a block.
#[derive(Clone, Copy, Default)]
struct ReleaseAtEnd {
    /// Total cycles of the single-block program (`0` means not eligible).
    cycles: u8,
    /// `1` when the `E`-bit pair carries the first `M` bit (releases at `end - 1`),
    /// `0` when the single-block program has no `M` bit at all (releases at `end`).
    early: u8,
    /// Bitmask of `REL_USES_*` resources touched by this block (`0` means completely clean).
    flags: u8,
    /// Vector registers that the delay slot reads or writes, a bit for each
    /// (only checked when `early == 1`).
    delay_uses: u32,
}

/// One content-hashed compiled VU microprogram sharing the parent `CodeMemory`.
struct CachedProgram {
    /// When it was last chosen, for [`VuJit::select_or_create_program`].
    chosen: u64,
    hash: u64,
    code_snapshot: Vec<u8>,
    dispatch: Vec<*const u8>,
    block_cycles: Vec<u8>,
    /// Conservative bitmask of VF registers read in the first `FMAC_LATENCY - 1`
    /// cycles from each slot (matching `waits_for(..., after_branch = false)`),
    /// or `u32::MAX` for uncompiled slots or cycle-0 indirect branches.
    entry_reads: Vec<u32>,
    /// Flat per-slot table (VU0 only) of single-block programs eligible for
    /// [`VuJit::run_to_end_with_release`] (`cycles == 0` means ineligible).
    release_at_end: Vec<ReleaseAtEnd>,
    /// Flat per-slot direct-call table (VU0 only) read by the EE->VU0 ASM bridge.
    direct_slots: Vec<Vu0DirectSlot>,
    /// VU0 only: whether any upper instruction in `code_snapshot` has the `M` bit set.
    code_has_m_bit: bool,
    short_dispatch: Vec<*const u8>,
    incoming_links: Vec<Vec<VuLinkSite>>,
    /// For each address, a bit for each vector register that one of the next pairs reads
    /// ([`first_reads`]). Empty until a block ends in `JR` or `JALR`.
    first_reads: Vec<u32>,
    /// The stall at each address after the given writes, for [`emit_chain_dispatch`]. Compiled
    /// code has the address of the bytes.
    jump_stalls: Vec<(Vec<PendingWrite>, Box<[u8]>)>,
    /// Whether this microprogram (or VU0 external `CFC2`) can read 4-cycle FMAC
    /// `MAC` flags (`FMAND`, `FMEQ`, `FMOR`).
    code_reads_mac: bool,
    /// Whether this microprogram (or VU0 external `CFC2`) can read sticky FMAC
    /// `Status` flags (`FSAND`, `FSEQ`, `FSOR`) or executes `FSSET`.
    code_reads_status: bool,
    /// Whether this microprogram contains `FSSET` (keeps every block in
    /// `MacAndStatus` so pending `FSSET` entries are never dropped across blocks).
    code_has_fsset: bool,
}

/// Native x86_64/SSE2 dynamic recompiler for one PlayStation 2 Vector Unit.
pub struct VuJit {
    unit: Unit,
    slots: usize,
    code_mask: u16,
    data_qw_mask: u32,
    code: CodeParts,
    enter_fn: EnterFn,
    enter_from_ee_fn: EnterFn,
    direct_from_ee_trampoline: *const u8,
    exit_trampoline: *const u8,
    exit_uncompiled_trampoline: *const u8,
    exit_interp_trampoline: *const u8,
    exit_near_limit_trampoline: *const u8,
    programs: Vec<CachedProgram>,
    active_prog: usize,
    /// Counts the times that another program was chosen.
    chosen: u64,
    active_reads_mac: bool,
    active_reads_status: bool,
    fast_math: bool,
    ctx: Box<VuJitContext>,
    asm: Asm,
    cached_code_gen: u64,
    stats: VuJitStats,
}

// SAFETY: `VuJit` exclusively owns its `CodeMemory`, dispatch table, and
// `VuJitContext`; raw pointers into `Vu` are refreshed synchronously inside
// `catch_up` and never escape.
unsafe impl Send for VuJit {}

impl core::fmt::Debug for VuJit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VuJit")
            .field("unit", &self.unit)
            .field("code_used", &self.code.memory.used())
            .field("stats", &self.stats)
            .finish()
    }
}

fn build_lane_masks() -> [[u32; 4]; 16] {
    let mut masks = [[0u32; 4]; 16];
    for (m, slot) in masks.iter_mut().enumerate() {
        let fm = FieldMask(m as u8);
        for (lane, word) in slot.iter_mut().enumerate() {
            *word = if fm.lane(lane) { u32::MAX } else { 0 };
        }
    }
    masks
}

fn build_mac_to_status_lut() -> [u16; 256] {
    let mut lut = [0u16; 256];
    for (mac, slot) in lut.iter_mut().enumerate() {
        let z = u16::from((mac & 0x0F) != 0);
        let s = u16::from((mac & 0xF0) != 0);
        let cur = z | (s << 1);
        *slot = cur | (cur << 6);
    }
    lut
}

/// What is known about the queue of MAC flags when an FMAC's flags are ready.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MacQueue {
    Empty,
    /// All entries are due, and the newest is entry 0.
    Due,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MacTrackMode {
    None,
    MacOnly,
    MacAndStatus,
    /// Nothing looks at the flags before they are due: straight into `mac_flags`.
    Now(MacQueue),
    /// Into this entry of the queue, where the FMACs that follow leave it.
    Entry(u8, MacQueue),
}

/// Scans VU microcode once per `code_gen` to determine whether any instruction
/// reads FMAC `MAC` flags (`FMAND`/`FMEQ`/`FMOR`), reads `Status` flags
/// (`FSAND`/`FSEQ`/`FSOR`), or writes sticky `Status` flags (`FSSET`).
fn scan_code_flag_reads(code: &[u8]) -> (bool, bool, bool) {
    let mut reads_mac = false;
    let mut reads_status = false;
    let mut has_fsset = false;
    for chunk in code.as_chunks::<8>().0 {
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if (hi & 0x8000_0000) != 0 {
            continue;
        }
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        match decode_lower(lo) {
            LowerOp::Fmand { .. } | LowerOp::Fmeq { .. } | LowerOp::Fmor { .. } => {
                reads_mac = true;
            }
            LowerOp::Fsand { .. } | LowerOp::Fseq { .. } | LowerOp::Fsor { .. } => {
                reads_status = true;
            }
            LowerOp::Fsset { .. } => {
                reads_status = true;
                has_fsset = true;
            }
            _ => {}
        }
        if reads_mac && reads_status && has_fsset {
            break;
        }
    }
    (reads_mac, reads_status, has_fsset)
}

#[inline]
const fn is_fmac_upper(op: UpperOp) -> bool {
    matches!(
        op,
        UpperOp::Add { .. }
            | UpperOp::AddBc { .. }
            | UpperOp::AddI { .. }
            | UpperOp::AddQ { .. }
            | UpperOp::Adda { .. }
            | UpperOp::AddaBc { .. }
            | UpperOp::AddaI { .. }
            | UpperOp::AddaQ { .. }
            | UpperOp::Sub { .. }
            | UpperOp::SubBc { .. }
            | UpperOp::SubI { .. }
            | UpperOp::SubQ { .. }
            | UpperOp::Suba { .. }
            | UpperOp::SubaBc { .. }
            | UpperOp::SubaI { .. }
            | UpperOp::SubaQ { .. }
            | UpperOp::Mul { .. }
            | UpperOp::MulBc { .. }
            | UpperOp::MulI { .. }
            | UpperOp::MulQ { .. }
            | UpperOp::Mula { .. }
            | UpperOp::MulaBc { .. }
            | UpperOp::MulaI { .. }
            | UpperOp::MulaQ { .. }
            | UpperOp::Madd { .. }
            | UpperOp::MaddBc { .. }
            | UpperOp::MaddI { .. }
            | UpperOp::MaddQ { .. }
            | UpperOp::Madda { .. }
            | UpperOp::MaddaBc { .. }
            | UpperOp::MaddaI { .. }
            | UpperOp::MaddaQ { .. }
            | UpperOp::Msub { .. }
            | UpperOp::MsubBc { .. }
            | UpperOp::MsubI { .. }
            | UpperOp::MsubQ { .. }
            | UpperOp::Msuba { .. }
            | UpperOp::MsubaBc { .. }
            | UpperOp::MsubaI { .. }
            | UpperOp::MsubaQ { .. }
            | UpperOp::Opmula { .. }
            | UpperOp::Opmsub { .. }
    )
}

/// Static CFG reachability walk from `start_tpc` to check whether any reachable
/// instruction before microprogram halt (`E`/`D`/`T`) can read `MAC` or `Status`
/// flags. Conservatively returns `(code_reads_mac, code_reads_status)` on
/// indirect jumps (`JR`/`JALR`) or on VU0 (where EE `CFC2` can read flags).
fn block_can_reach_flag_read(
    code: &[u8],
    start_tpc: u16,
    mask: u16,
    is_vu1: bool,
    code_reads_mac: bool,
    code_reads_status: bool,
    code_has_fsset: bool,
) -> (bool, bool) {
    if !is_vu1 {
        return (true, true);
    }
    if code_has_fsset {
        return (code_reads_mac, true);
    }
    if !code_reads_mac && !code_reads_status {
        return (false, false);
    }
    let mut visited = [0u64; 32]; // 2048 8-byte slots (16 KiB VU1 max)
    let mut stack = [0u16; 128];
    let mut sp = 1usize;
    stack[0] = start_tpc & mask;
    let mut reaches_mac = false;
    let mut reaches_status = false;

    let check_lower = |op: LowerOp, rm: &mut bool, rs: &mut bool| match op {
        LowerOp::Fmand { .. } | LowerOp::Fmeq { .. } | LowerOp::Fmor { .. } => *rm = true,
        LowerOp::Fsand { .. } | LowerOp::Fseq { .. } | LowerOp::Fsor { .. } => *rs = true,
        _ => {}
    };

    while sp > 0 {
        sp -= 1;
        let pc = stack[sp];
        let slot = usize::from(pc >> 3);
        let w = slot >> 6;
        let b = 1u64 << (slot & 63);
        if (visited[w] & b) != 0 {
            continue;
        }
        visited[w] |= b;

        let off = usize::from(pc);
        let lw = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
        let uw = u32::from_le_bytes([code[off + 4], code[off + 5], code[off + 6], code[off + 7]]);
        let (ctrl, _) = decode_upper(uw);
        let lower = if ctrl.i { LowerOp::Loi(lw) } else { decode_lower(lw) };
        check_lower(lower, &mut reaches_mac, &mut reaches_status);
        if reaches_mac == code_reads_mac && reaches_status == code_reads_status {
            return (reaches_mac, reaches_status);
        }
        if ctrl.d || ctrl.t {
            continue;
        }
        if ctrl.e {
            // Inspect E-bit delay slot before halting this path.
            let ds_pc = pc.wrapping_add(8) & mask;
            let ds_off = usize::from(ds_pc);
            let dlw = u32::from_le_bytes([
                code[ds_off],
                code[ds_off + 1],
                code[ds_off + 2],
                code[ds_off + 3],
            ]);
            let duw = u32::from_le_bytes([
                code[ds_off + 4],
                code[ds_off + 5],
                code[ds_off + 6],
                code[ds_off + 7],
            ]);
            let (dctrl, _) = decode_upper(duw);
            let dlower = if dctrl.i { LowerOp::Loi(dlw) } else { decode_lower(dlw) };
            check_lower(dlower, &mut reaches_mac, &mut reaches_status);
            continue;
        }
        if matches!(lower, LowerOp::Jr { .. } | LowerOp::Jalr { .. }) {
            // Indirect jump: conservatively assume any flag reader in `code` is reachable.
            return (code_reads_mac, code_reads_status);
        }
        let mut push = |target: u16| -> bool {
            if sp < stack.len() {
                stack[sp] = target & mask;
                sp += 1;
                true
            } else {
                false
            }
        };
        if is_lower_branch(lower) {
            // Inspect delay slot too.
            let ds_pc = pc.wrapping_add(8) & mask;
            let ds_off = usize::from(ds_pc);
            let dlw = u32::from_le_bytes([
                code[ds_off],
                code[ds_off + 1],
                code[ds_off + 2],
                code[ds_off + 3],
            ]);
            let duw = u32::from_le_bytes([
                code[ds_off + 4],
                code[ds_off + 5],
                code[ds_off + 6],
                code[ds_off + 7],
            ]);
            let (dctrl, _) = decode_upper(duw);
            let dlower = if dctrl.i { LowerOp::Loi(dlw) } else { decode_lower(dlw) };
            check_lower(dlower, &mut reaches_mac, &mut reaches_status);
            if dctrl.e || dctrl.d || dctrl.t {
                continue;
            }
            if let Some(target) = static_branch_target(lower, pc, mask)
                && !push(target)
            {
                return (code_reads_mac, code_reads_status);
            }
            // Conditional branches and BAL (via JR return) can continue at fallthrough.
            if !matches!(lower, LowerOp::Branch { .. }) && !push(pc.wrapping_add(16)) {
                return (code_reads_mac, code_reads_status);
            }
        } else if !push(pc.wrapping_add(8)) {
            return (code_reads_mac, code_reads_status);
        }
    }
    (reaches_mac, reaches_status)
}

/// Computes per-pair MAC tracking mode inside a compiled block using exact
/// backward liveness when `reaches_mac && !reaches_status` (skipping provably
/// overwritten/dead FMAC MAC computations).
fn compute_block_mac_modes(
    pairs: &[(u16, UpperCtrl, UpperOp, LowerOp)],
    reaches_mac: bool,
    reaches_status: bool,
    exit_reaches_mac: bool,
    ebit_at: Option<usize>,
) -> [MacTrackMode; MAX_BLOCK_CYCLES] {
    let mut modes = [MacTrackMode::None; MAX_BLOCK_CYCLES];
    if !reaches_mac && !reaches_status {
        return modes;
    }
    let count = pairs.len();
    if reaches_status {
        for mode in modes.iter_mut().take(count) {
            *mode = MacTrackMode::MacAndStatus;
        }
        return modes;
    }

    // Exact dead-MAC-flag elision (only `MAC` is live; sticky `Status` is dead):
    let mark_exit_live = |n: usize, modes: &mut [MacTrackMode; MAX_BLOCK_CYCLES]| {
        // Latest FMAC at `j <= n - 4` becomes `ctx.mac_flags` by exit `n`.
        if n >= 4 {
            for j in (0..=n - 4).rev() {
                if is_fmac_upper(pairs[j].2) {
                    modes[j] = MacTrackMode::MacOnly;
                    break;
                }
            }
        }
        // Any FMAC in the last 3 cycles before exit `n` remains in `mac_p_at`.
        for j in n.saturating_sub(3)..n {
            if is_fmac_upper(pairs[j].2) {
                modes[j] = MacTrackMode::MacOnly;
            }
        }
    };

    let mut has_later_fm = [false; MAX_BLOCK_CYCLES];
    let mut seen_fm = false;
    for k in (0..count).rev() {
        if matches!(pairs[k].3, LowerOp::Fmand { .. } | LowerOp::Fmeq { .. } | LowerOp::Fmor { .. })
        {
            seen_fm = true;
        }
        has_later_fm[k] = seen_fm;
    }

    let mut last_fdiv_w: Option<usize> = None;
    for (k, &(_, _, _, lower)) in pairs.iter().enumerate() {
        let is_pipe_stall = matches!(
            lower,
            LowerOp::WaitQ
                | LowerOp::Div { .. }
                | LowerOp::Sqrt { .. }
                | LowerOp::Rsqrt { .. }
                | LowerOp::WaitP
                | LowerOp::Efu { .. }
        );
        if is_pipe_stall {
            last_fdiv_w = Some(k);
            // Any early FDIV/EFU stall exit at pair `k` can exit the block at cycle `k`
            // (and later resume at `k`), so keep in-flight MAC flags live whenever
            // either block exit OR a later pair in `k..count` reads MAC flags.
            if exit_reaches_mac || has_later_fm[k] {
                mark_exit_live(k, &mut modes);
            }
        }
        // Direct MAC readers inside the block:
        // - Without an intervening FDIV fast-forward, only the latest FMAC at
        //   `j <= k - 4` is visible at cycle `k`.
        // - If an FDIV-stalling lower op executed at `w <= k`, `emit_fdiv_pair_guard`
        //   may fast-forward `R13` by 1..13 cycles at `w`, causing any FMAC in
        //   `k.saturating_sub(3)..w` to commit before cycle `k`.
        if matches!(lower, LowerOp::Fmand { .. } | LowerOp::Fmeq { .. } | LowerOp::Fmor { .. }) {
            if k >= 4 {
                for j in (0..=k - 4).rev() {
                    if is_fmac_upper(pairs[j].2) {
                        modes[j] = MacTrackMode::MacOnly;
                        break;
                    }
                }
            }
            if let Some(w) = last_fdiv_w {
                for j in k.saturating_sub(3)..w {
                    if is_fmac_upper(pairs[j].2) {
                        modes[j] = MacTrackMode::MacOnly;
                    }
                }
            }
        }
    }

    if let Some(at) = ebit_at
        && (exit_reaches_mac || has_later_fm[at])
    {
        // The E-bit pair can exit early near the limit.
        mark_exit_live(at, &mut modes);
    }
    if exit_reaches_mac {
        mark_exit_live(count, &mut modes);
    }
    modes
}

/// Gives the FMACs of a block that is not step checked their places in the queue, so that
/// nothing has to be shifted at run time. One slot of `pairs` is one cycle or, at a wait for
/// FDIV or the EFU, more.
fn place_mac_flags(
    pairs: &[(u16, UpperCtrl, UpperOp, LowerOp)],
    ebit_at: Option<usize>,
    modes: &mut [MacTrackMode; MAX_BLOCK_CYCLES],
) {
    // Slots in which the queue is read, or in which the block can end early.
    let looks = |from: usize, to: usize| {
        (from..=to).any(|k| {
            Some(k) == ebit_at
                || matches!(
                    pairs[k].3,
                    LowerOp::Fmand { .. }
                        | LowerOp::Fmeq { .. }
                        | LowerOp::Fmor { .. }
                        | LowerOp::WaitQ
                        | LowerOp::WaitP
                        | LowerOp::Div { .. }
                        | LowerOp::Sqrt { .. }
                        | LowerOp::Rsqrt { .. }
                        | LowerOp::Efu { .. }
                )
        })
    };
    let tracked: Vec<usize> =
        (0..pairs.len()).filter(|&k| modes[k] == MacTrackMode::MacOnly).collect();
    // The slot from which on every entry is due. Those of earlier blocks are due in 3 cycles.
    let mut due = 3;
    let mut empty = false;
    let mut i = 0;
    while let Some(&at) = tracked.get(i) {
        let queue = match (empty, at >= due) {
            (true, _) => MacQueue::Empty,
            (_, true) => MacQueue::Due,
            _ => MacQueue::Unknown,
        };
        if at + 4 <= pairs.len() && !looks(at, at + 3) {
            modes[at] = MacTrackMode::Now(queue);
            empty = true;
            i += 1;
            continue;
        }
        if queue == MacQueue::Unknown {
            i += 1;
            due = at + 4;
            continue;
        }
        let group = tracked[i..].iter().take(4).take_while(|&&k| k == at || !looks(at, k));
        let group: Vec<usize> = group.copied().collect();
        for (n, &k) in group.iter().enumerate() {
            let queue = if n == 0 { queue } else { MacQueue::Empty };
            modes[k] = MacTrackMode::Entry((group.len() - 1 - n) as u8, queue);
        }
        due = group[group.len() - 1] + 4;
        empty = false;
        i += group.len();
    }
}

type Pair = (u16, UpperCtrl, UpperOp, LowerOp);

/// See [`ReleaseAtEnd`]. `None` too when a pair may stall for FDIV or leave FDIV running
/// past the release cycle.
fn release_at_end(block: &[Pair], schedule: &Schedule) -> Option<ReleaseAtEnd> {
    let [before @ .., end, delay] = block else { return None };
    let total_cycles = schedule.pairs.len();
    if before.iter().any(|p| p.1.m) || !schedule.waited.is_empty() {
        return None;
    }
    let mut q_ready = 0usize;
    let mut has_fdiv = false;
    for (slot, &(_, _, _, lower)) in schedule.pairs.iter().enumerate() {
        match lower {
            LowerOp::WaitQ => {
                has_fdiv = true;
                if q_ready > slot {
                    return None;
                }
                q_ready = 0;
            }
            LowerOp::Div { .. } | LowerOp::Sqrt { .. } => {
                has_fdiv = true;
                if q_ready > slot {
                    return None;
                }
                q_ready = slot + 7;
            }
            LowerOp::Rsqrt { .. } => {
                has_fdiv = true;
                if q_ready > slot {
                    return None;
                }
                q_ready = slot + 13;
            }
            _ => {}
        }
    }
    let mut flags = u8::from(has_fdiv) * REL_USES_Q;
    for &(_, ctrl, upper, lower) in block {
        if ctrl.i
            || matches!(
                upper,
                UpperOp::AddI { .. }
                    | UpperOp::AddaI { .. }
                    | UpperOp::SubI { .. }
                    | UpperOp::SubaI { .. }
                    | UpperOp::MulI { .. }
                    | UpperOp::MulaI { .. }
                    | UpperOp::MaddI { .. }
                    | UpperOp::MaddaI { .. }
                    | UpperOp::MsubI { .. }
                    | UpperOp::MsubaI { .. }
                    | UpperOp::MaxI { .. }
                    | UpperOp::MiniI { .. }
            )
            || matches!(lower, LowerOp::Loi(_))
        {
            flags |= REL_USES_I;
        }
        if matches!(
            upper,
            UpperOp::AddQ { .. }
                | UpperOp::AddaQ { .. }
                | UpperOp::SubQ { .. }
                | UpperOp::SubaQ { .. }
                | UpperOp::MulQ { .. }
                | UpperOp::MulaQ { .. }
                | UpperOp::MaddQ { .. }
                | UpperOp::MaddaQ { .. }
                | UpperOp::MsubQ { .. }
                | UpperOp::MsubaQ { .. }
        ) {
            flags |= REL_USES_Q;
        }
        if matches!(upper, UpperOp::Clip { .. })
            || matches!(
                lower,
                LowerOp::Fcset { .. }
                    | LowerOp::Fcget { .. }
                    | LowerOp::Fcand { .. }
                    | LowerOp::Fcor { .. }
                    | LowerOp::Fceq { .. }
            )
        {
            flags |= REL_USES_CLIP;
        }
        if matches!(
            lower,
            LowerOp::Fsset { .. }
                | LowerOp::Fsand { .. }
                | LowerOp::Fsor { .. }
                | LowerOp::Fseq { .. }
        ) {
            flags |= REL_USES_FS;
        }
        if matches!(lower, LowerOp::Xitop { .. }) {
            flags |= REL_USES_XITOP;
        }
    }
    if end.1.m {
        if total_cycles != block.len() || q_ready > total_cycles - 1 {
            return None;
        }
        let mut delay_uses = 0;
        for_each_fmac_read(delay.2, delay.3, |reg, _| delay_uses |= 1 << (reg & 0x1F));
        for_each_fmac_write(delay.2, delay.3, |reg, _| delay_uses |= 1 << (reg & 0x1F));
        Some(ReleaseAtEnd { cycles: block.len() as u8, early: 1, flags, delay_uses })
    } else if !delay.1.m && total_cycles <= u8::MAX as usize && q_ready <= total_cycles {
        Some(ReleaseAtEnd { cycles: total_cycles as u8, early: 0, flags, delay_uses: 0 })
    } else {
        None
    }
}

/// The pairs of a block with their stalls for FMAC results, one slot for each cycle.
struct Schedule {
    pairs: Vec<Pair>,
    /// The slot of each pair of the program.
    at: Vec<usize>,
    /// What the block wrote: register, fields, slot.
    writes: Vec<(u8, u8, usize)>,
    /// `(slot, cycles)`: a stall starts in this slot, and so many of its cycles are over
    /// already if the pair in slot `wait` had to wait that long for FDIV or the EFU.
    undo: Vec<(usize, i32)>,
    /// Slots of pairs before which `R13` has to be kept for `undo`.
    waits: Vec<usize>,
    /// Waits for an FDIV of this block, which are no slots: the slot, and the cycles.
    waited: Vec<(usize, usize)>,
}

impl Schedule {
    fn new(block: &[Pair]) -> Self {
        let mut s = Self {
            pairs: Vec::with_capacity(MAX_BLOCK_CYCLES),
            at: Vec::with_capacity(block.len()),
            writes: Vec::new(),
            undo: Vec::new(),
            waits: Vec::new(),
            waited: Vec::new(),
        };
        let mut wait = None;
        let mut q_ready = 0;
        for (i, &(pc, ctrl, upper, lower)) in block.iter().enumerate() {
            let now = s.pairs.len();
            // Results from before the last wait, and from after it.
            let (mut early, mut late) = (now, now);
            for_each_fmac_read(upper, lower, |reg, mask| {
                for &(_, _, at) in s.writes.iter().filter(|w| w.0 == reg && w.1 & mask != 0) {
                    let ready = at + FMAC_LATENCY;
                    if wait.is_some_and(|w| at < w) {
                        early = early.max(ready);
                    } else {
                        late = late.max(ready);
                    }
                }
            });
            let mut stall = early.max(late) - now;
            if now + stall + block.len() - i > MAX_BLOCK_CYCLES {
                stall = 0;
            } else if early > late
                && let Some(w) = wait
            {
                s.undo.push((now, (early - late) as i32));
                s.waits.push(w);
            }
            s.pairs.extend(std::iter::repeat_n(
                (pc, UpperCtrl::default(), UpperOp::Nop, LowerOp::Nop),
                stall,
            ));
            let at = now + stall;
            s.at.push(at);
            s.pairs.push((pc, ctrl, upper, lower));
            for_each_fmac_write(upper, lower, |reg, mask| {
                if reg & 0x1F != 0 {
                    s.writes.push((reg, mask, at));
                }
            });
            if matches!(
                lower,
                LowerOp::WaitQ
                    | LowerOp::WaitP
                    | LowerOp::Div { .. }
                    | LowerOp::Sqrt { .. }
                    | LowerOp::Rsqrt { .. }
                    | LowerOp::Efu { .. }
            ) {
                wait = Some(at);
                if !matches!(lower, LowerOp::WaitP | LowerOp::Efu { .. }) {
                    if q_ready > at {
                        s.waited.push((at, q_ready - at));
                    }
                    q_ready = match lower {
                        LowerOp::WaitQ => 0,
                        LowerOp::Rsqrt { .. } => at + 13,
                        _ => at + 7,
                    };
                }
            }
        }
        s
    }

    /// Emitted before slot `slot`. A stall counts from the write, so a wait for FDIV or the
    /// EFU in between is part of it, and `R13` goes back by what the stall has too many.
    fn emit_wait(&self, a: &mut Asm, slot: usize, step_checked: bool) {
        if let Some(&(_, cycles)) = self.undo.iter().find(|u| u.0 == slot) {
            let lbl_ok = a.new_label();
            a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_BEFORE_WAIT);
            a.mov_rr64(Reg::Rax, Reg::Rcx);
            a.add_ri64(Reg::Rcx, cycles);
            a.cmp_rr64(Reg::R13, Reg::Rcx);
            a.jcc(Cc::B, lbl_ok);
            a.lea_mem(Reg::Rax, Reg::R13, -cycles);
            a.bind(lbl_ok);
            if step_checked {
                a.add_rr64(Reg::R8, Reg::R13);
                a.sub_rr64(Reg::R8, Reg::Rax);
            }
            a.mov_rr64(Reg::R13, Reg::Rax);
        }
        if self.waits.contains(&slot) {
            a.mov_mr64(Reg::Rbp, OFF_BEFORE_WAIT, Reg::R13);
        }
    }

    /// The writes that a pair in slot `slot` may have to wait for: register, fields and the
    /// slots left. What a wait for FDIV or the EFU has covered is left out.
    fn writes_before(&self, slot: usize) -> Vec<(u8, u8, i32)> {
        let writes = self.writes.iter().filter(|w| w.2 < slot && w.2 + FMAC_LATENCY > slot);
        writes
            .filter_map(|&(reg, mask, at)| {
                let waited = self.waited.iter().filter(|w| w.0 > at && w.0 < slot);
                let over = slot - at + waited.map(|w| w.1).sum::<usize>();
                (over < FMAC_LATENCY).then(|| (reg, mask, (FMAC_LATENCY - over) as i32))
            })
            .collect()
    }

    /// Cycles that the program at `tpc` has to wait for the results of this block.
    fn stall_before(&self, code: &[u8], tpc: u16) -> i32 {
        stall_for_writes(code, tpc, &self.writes_before(self.pairs.len()))
    }

    /// Emitted before this block goes on at `tpc`, `R13` being the time there: when the program
    /// ends within two pairs, the next one can start before the last results are ready.
    fn emit_writes_past_end(&self, a: &mut Asm, code: &[u8], tpc: u16) {
        let ends = |at: u16| {
            let off = usize::from(tpc.wrapping_add(at)) % code.len() + 4;
            let upper = [code[off], code[off + 1], code[off + 2], code[off + 3]];
            decode_upper(u32::from_le_bytes(upper)).0.e
        };
        if ends(0) || ends(8) {
            self.emit_exit_writes(a, self.pairs.len(), 0);
        }
    }

    /// Emitted where compiled code stops before slot `slot`, `R13 + done` being the time of
    /// that slot: `VuJit` hands the writes on to [`Vu::fmac`].
    fn emit_exit_writes(&self, a: &mut Asm, slot: usize, done: i32) -> bool {
        let mut words = [0u32; 3];
        let writes = self.writes_before(slot);
        for (i, &(reg, mask, left)) in writes.iter().rev().take(6).enumerate() {
            words[i / 2] |= pack_write(reg, mask, left) << (16 * (i % 2));
        }
        if words[0] == 0 {
            return false;
        }
        for (i, &word) in words.iter().enumerate() {
            a.mov_mi32(Reg::Rbp, OFF_EXIT_WRITES + 4 * i as i32, word);
        }
        a.lea_mem(Reg::Rax, Reg::R13, done);
        a.mov_mr64(Reg::Rbp, OFF_EXIT_WRITES_AT, Reg::Rax);
        true
    }
}

/// `mask` and the cycles left (1 to 3) of a write in 16 bits, with the register.
fn pack_write(reg: u8, mask: u8, left: i32) -> u32 {
    u32::from(reg & 0x1F) | u32::from(mask & 0xF) << 5 | (left as u32 & 7) << 9
}

/// Whether the pair at `tpc`, which issues in `i` cycles, reads a register that is not ready
/// then, and its lower operation. `left` gives the cycles left for a register and its fields.
fn waits_at(code: &[u8], tpc: u16, i: i32, left: impl Fn(u8, u8) -> i32) -> (bool, LowerOp) {
    let off = usize::from(tpc) % code.len();
    let word = |o: usize| u32::from_le_bytes([code[o], code[o + 1], code[o + 2], code[o + 3]]);
    let (ctrl, upper) = decode_upper(word(off + 4));
    let lower = if ctrl.i { LowerOp::Nop } else { decode_lower(word(off)) };
    let mut waits = false;
    for_each_fmac_read(upper.unwrap_or(UpperOp::Nop), lower, |reg, mask| {
        waits |= left(reg, mask) > i;
    });
    (waits, lower)
}

/// Whether one of the next pairs reads a register that is not ready when they issue one a
/// cycle: from `tpc` on, which is the pair after a branch if `after_branch`.
fn waits_for(code: &[u8], tpc: u16, after_branch: bool, left: impl Fn(u8, u8) -> i32) -> bool {
    let mask = (code.len() - 1) as u16;
    let waits = |tpc, i| waits_at(code, tpc, i, &left);
    let target_waits = |br, pc, i: i32| {
        static_branch_target(br, pc, mask).is_none_or(|target| {
            (i..FMAC_LATENCY as i32 - 1)
                .any(|n| waits(target.wrapping_add((n - i) as u16 * 8), n).0)
        })
    };
    let (first, lower) = waits(tpc, 0);
    let before = tpc.wrapping_sub(8) & mask;
    first
        || (1..FMAC_LATENCY as i32 - 1).any(|i| waits(tpc.wrapping_add(i as u16 * 8), i).0)
        || is_lower_branch(lower) && target_waits(lower, tpc, 2)
        || after_branch && target_waits(waits(before, 0).1, before, 1)
}

/// Cycles that the next pairs at `tpc` take longer because of `writes` (register, fields,
/// cycles left).
fn stall_for_writes(code: &[u8], tpc: u16, writes: &[(u8, u8, i32)]) -> i32 {
    if writes.is_empty() {
        return 0;
    }
    // The pairs' own writes delay the same pairs with and without `writes`.
    let mut own: [Vec<(u8, u8, i32)>; 2] = [writes.to_vec(), Vec::new()];
    let mut now = [0i32; 2];
    let mut last = false;
    for i in 0..FMAC_LATENCY - 1 {
        let off = (usize::from(tpc) + i * 8) % code.len();
        let word = |o: usize| u32::from_le_bytes([code[o], code[o + 1], code[o + 2], code[o + 3]]);
        let (ctrl, upper) = decode_upper(word(off + 4));
        let upper = upper.unwrap_or(UpperOp::Nop);
        let lower = if ctrl.i { LowerOp::Nop } else { decode_lower(word(off)) };
        for (now, own) in now.iter_mut().zip(&mut own) {
            let mut at = *now;
            for_each_fmac_read(upper, lower, |reg, mask| {
                for w in own.iter().filter(|w| w.0 == reg && w.1 & mask != 0) {
                    at = at.max(w.2);
                }
            });
            for_each_fmac_write(upper, lower, |reg, mask| {
                if reg != 0 {
                    own.push((reg, mask, at + FMAC_LATENCY as i32));
                }
            });
            *now = at + 1;
        }
        if last {
            break;
        }
        last = ctrl.e || is_lower_branch(lower);
    }
    now[0] - now[1]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopMode {
    None,
    Cop2Ready { wait_fdiv: bool },
    VifReady { wait_path1: bool },
}

/// Union of VF register indices read in the first `FMAC_LATENCY - 1` cycles starting at `tpc`
/// (matching `waits_for(..., after_branch = false)`). Returns `u32::MAX` if a cycle-0 indirect
/// branch (`JR`/`JALR`) can reach an unknown target at cycle 2.
fn entry_reads_mask(code: &[u8], tpc: u16) -> u32 {
    let mask = (code.len() - 1) as u16;
    let mut reads = 0u32;
    let mut add_pair = |pc: u16| -> LowerOp {
        let off = usize::from(pc & mask);
        let lw = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
        let uw = u32::from_le_bytes([code[off + 4], code[off + 5], code[off + 6], code[off + 7]]);
        let (ctrl, upper) = decode_upper(uw);
        let lower = if ctrl.i { LowerOp::Nop } else { decode_lower(lw) };
        for_each_fmac_read(upper.unwrap_or(UpperOp::Nop), lower, |reg, m| {
            if m != 0 {
                reads |= 1u32 << (reg & 0x1F);
            }
        });
        lower
    };
    let lower0 = add_pair(tpc);
    for i in 1..(FMAC_LATENCY as u16 - 1) {
        let _ = add_pair(tpc.wrapping_add(i * 8));
    }
    if is_lower_branch(lower0) {
        match static_branch_target(lower0, tpc, mask) {
            Some(target) => {
                let _ = add_pair(target);
            }
            None => return u32::MAX,
        }
    }
    reads
}

/// Cycles that the pairs at `tpc` have to wait for what `vu` wrote before, using a precomputed
/// `reads_mask` from [`entry_reads_mask`] to skip decoding when no active hazard register overlaps.
#[inline]
fn entry_stall_with_mask(vu: &Vu, tpc: u16, reads_mask: u32) -> (bool, u64) {
    let hs = &vu.fmac.hazards;
    if (hs[0].cycles_left
        | hs[1].cycles_left
        | hs[2].cycles_left
        | hs[3].cycles_left
        | hs[4].cycles_left
        | hs[5].cycles_left)
        == 0
    {
        return (false, 0);
    }
    let mut haz_mask = 0u32;
    for h in hs {
        if h.cycles_left != 0 {
            haz_mask |= 1u32 << (h.reg & 0x1F);
        }
    }
    if (haz_mask & reads_mask) == 0 {
        return (true, 0);
    }
    (true, entry_stall(vu, tpc))
}

/// Cycles that the pairs at `tpc` have to wait for what `vu` wrote before.
fn entry_stall(vu: &Vu, tpc: u16) -> u64 {
    let hazards = &vu.fmac.hazards;
    if hazards.iter().fold(0, |any, h| any | h.cycles_left) == 0 {
        return 0;
    }
    if !waits_for(&vu.code, tpc, false, |reg, mask| i32::from(vu.fmac.hazard_stall(reg, mask))) {
        return 0;
    }
    let writes: Vec<_> = hazards
        .iter()
        .filter(|h| h.cycles_left > 0)
        .map(|h| (h.reg, h.mask, i32::from(h.cycles_left)))
        .collect();
    stall_for_writes(&vu.code, tpc, &writes) as u64
}

impl VuJit {
    /// Hands the writes of [`Schedule::emit_exit_writes`] on to `vu`, whose time is `now`.
    #[inline]
    fn take_exit_writes(&mut self, vu: &mut Vu, now: Cycle) {
        if self.ctx.exit_writes[0] == 0 {
            return;
        }
        let words = std::mem::take(&mut self.ctx.exit_writes);
        let elapsed = now.saturating_sub(self.ctx.exit_writes_at);
        if elapsed >= 4 {
            return;
        }
        let mut slot_idx = 0usize;
        for &w in &words {
            if w == 0 {
                break;
            }
            for half in [w & 0xFFFF, w >> 16] {
                if half == 0 {
                    break;
                }
                let left = u64::from(half >> 9).saturating_sub(elapsed) as u8;
                if left > 0 {
                    while slot_idx < vu.fmac.hazards.len()
                        && vu.fmac.hazards[slot_idx].cycles_left != 0
                    {
                        slot_idx += 1;
                    }
                    if slot_idx < vu.fmac.hazards.len() {
                        vu.fmac.hazards[slot_idx] = FmacWrite {
                            reg: (half & 0x1F) as u8,
                            mask: (half >> 5 & 0xF) as u8,
                            cycles_left: left,
                        };
                        slot_idx += 1;
                    }
                }
            }
        }
    }

    /// Allocates W^X code memory via `forge-jit-memory` and emits entry/exit
    /// trampolines for the given vector unit (`Unit::Vu0` or `Unit::Vu1`).
    pub fn new(unit: Unit) -> Result<Self, String> {
        Self::with_code_parts(unit, CODE_PARTS, CODE_PART_BYTES)
    }

    /// With a memory for compiled code of another size.
    fn with_code_parts(unit: Unit, count: usize, part_len: usize) -> Result<Self, String> {
        let mem_len = unit.mem_len();
        let slots = mem_len / 8;
        let code_mask = ((mem_len - 1) & !7) as u16;
        let data_qw_mask = ((mem_len / 16) - 1) as u32;

        let mut code = CodeParts::new(count, part_len)
            .map_err(|e| format!("forge-jit-memory allocation failed: {e}"))?;
        let mut asm = Asm::new();
        let [float_thunk, xgkick_thunk, scaled_mul, scaled_add] =
            push_float_routines(&mut code.memory, &mut asm)?;
        let (
            enter_fn,
            enter_from_ee_fn,
            enter_from_ee_ptr,
            direct_from_ee_trampoline,
            exit_trampoline,
            exit_uncompiled_trampoline,
            exit_interp_trampoline,
            exit_near_limit_trampoline,
        ) = emit_trampolines(&mut code.memory, &mut asm)?;
        code.begin();

        let ctx = Box::new(VuJitContext {
            lane_masks: build_lane_masks(),
            abs_mask: [0x7FFF_FFFF; 4],
            sign_mask: [0x8000_0000; 4],
            exp_mask: [0x7F80_0000; 4],
            exp_lsb_mask: [0x0080_0000; 4],
            ieee_limit: [0x7F7F_FFFE; 4],
            exp_2: [2 << 23; 4],
            exp_64: [64 << 23; 4],
            ieee_max: [0x7F7F_FFFF; 4],
            ieee_min: [0xFF7F_FFFF; 4],
            exp_24: [24 << 23; 4],
            float_x: [0; 4],
            float_y: [0; 4],
            float_acc: [0; 4],
            float_result: [0; 4],
            float_saved: [[0; 4]; 10],
            itof4_scale: [f32::to_bits(1.0 / 16.0); 4],
            itof12_scale: [f32::to_bits(1.0 / 4096.0); 4],
            itof15_scale: [f32::to_bits(1.0 / 32768.0); 4],
            ftoi4_scale: [f32::to_bits(16.0); 4],
            ftoi12_scale: [f32::to_bits(4096.0); 4],
            ftoi15_scale: [f32::to_bits(32768.0); 4],
            mac_to_status_lut: build_mac_to_status_lut(),
            snap_vf: [0; 4],
            vf_ptr: core::ptr::null_mut(),
            vi_ptr: core::ptr::null_mut(),
            data_ptr: core::ptr::null_mut(),
            acc_ptr: core::ptr::null_mut(),
            dispatch_ptr: core::ptr::null(),
            short_dispatch_ptr: core::ptr::null(),
            exit_trampoline,
            efu_helper: jit_efu_helper as *const () as *const u8,
            float_helper: jit_float_helper as *const () as *const u8,
            float_thunk,
            xgkick_helper: jit_xgkick_helper as *const () as *const u8,
            xgkick_thunk,
            xgkick_pipe_ptr: core::ptr::null_mut(),
            xgkick_ready_ptr: core::ptr::null_mut(),
            xgkick_data_len: 0,
            xgkick_sink_fn: core::ptr::null(),
            xgkick_sink_data: core::ptr::null_mut(),
            scaled_mul,
            scaled_add,
            cycles: 0,
            limit: 0,
            fdiv_ready_at: u64::MAX,
            efu_ready_at: u64::MAX,
            saved_r8: 0,
            saved_vi_regs: [0; 3],
            clip_p_at: [u64::MAX; 4],
            clip_p_bits: [0; 4],
            mac_p_at: [u64::MAX; 4],
            mac_p_val: [0; 4],
            q_and_flags: [0; 2],
            pending_q_and_flags: [0; 2],
            p_reg: 0,
            pending_p: 0,
            i_reg: 0,
            clip_flags: 0,
            mac_flags: 0,
            status_flags: 0,
            tpc: 0,
            br_target: 0,
            exit_reason: EXIT_LIMIT,
            vu_mxcsr: VU_MXCSR,
            float_overflow: 0,
            rust_mxcsr: 0x1F80,
            vif_itop: 0,
            vif_top: 0,
            xgkick_addr: 0,
            exit_writes: [0; 3],
            exit_writes_at: 0,
            before_wait: 0,
            vi_branch_delay_at: u64::MAX,
            vi_branch_delay_val: 0,
            vi_branch_delay_reg: 0,
            branch_pending: 0,
            interlock_released: 0,
            enter_from_ee_ptr,
            vu_direct_slots_ptr: core::ptr::null(),
            vu_at_ptr: core::ptr::null_mut(),
            vu_tpc_ptr: core::ptr::null_mut(),
            vu_mac_ptr: core::ptr::null_mut(),
            vu_status_ptr: core::ptr::null_mut(),
            vu_q_ptr: core::ptr::null_mut(),
            vu_i_ptr: core::ptr::null_mut(),
            vu_clip_ptr: core::ptr::null_mut(),
            vu_interlock_released_ptr: core::ptr::null_mut(),
            vu_stats_entries_ptr: core::ptr::null_mut(),
            vu_deadline_ptr: core::ptr::null_mut(),
            vu_slice_cycles: 0,
            vu_deferred_end_at: 0,
            vu_deferred_commit_at: 0,
            vu_deferred_exit_mask: 0,
            vu_deferred_flags: 0,
            vu_direct_ready: 0,
        });

        Ok(Self {
            unit,
            slots,
            code_mask,
            data_qw_mask,
            code,
            enter_fn,
            enter_from_ee_fn,
            direct_from_ee_trampoline,
            exit_trampoline,
            exit_uncompiled_trampoline,
            exit_interp_trampoline,
            exit_near_limit_trampoline,
            programs: Vec::with_capacity(MAX_CACHED_PROGRAMS),
            active_prog: 0,
            chosen: 0,
            active_reads_mac: unit == Unit::Vu0,
            active_reads_status: unit == Unit::Vu0,
            fast_math: false,
            ctx,
            asm,
            cached_code_gen: u64::MAX,
            stats: VuJitStats::default(),
        })
    }

    /// Returns diagnostic counters accumulated by this VU JIT instance.
    #[must_use]
    pub const fn stats(&self) -> VuJitStats {
        self.stats
    }

    /// Enables or disables fast approximate IEEE+clamp arithmetic, expanded
    /// XMM register allocation, and inline VU1 `XGKICK` packet streaming.
    pub fn set_fast_math(&mut self, on: bool) {
        if self.fast_math != on {
            self.fast_math = on;
            self.invalidate_all();
        }
    }

    /// Returns whether fast approximate math mode is currently enabled.
    #[must_use]
    pub const fn fast_math(&self) -> bool {
        self.fast_math
    }

    /// Invalidates all compiled microprogram blocks and resets the code cache.
    pub fn invalidate_all(&mut self) {
        self.code.memory.reset();
        let (
            enter_fn,
            enter_from_ee_fn,
            enter_from_ee_ptr,
            direct_from_ee_trampoline,
            exit_trampoline,
            exit_uncompiled_trampoline,
            exit_interp_trampoline,
            exit_near_limit_trampoline,
        ) = emit_trampolines(&mut self.code.memory, &mut self.asm)
            .expect("vu-jit trampolines fit in code cache");
        [self.ctx.float_thunk, self.ctx.xgkick_thunk, self.ctx.scaled_mul, self.ctx.scaled_add] =
            push_float_routines(&mut self.code.memory, &mut self.asm)
                .expect("vu-jit routines fit in code cache");
        self.code.begin();
        self.enter_fn = enter_fn;
        self.enter_from_ee_fn = enter_from_ee_fn;
        self.direct_from_ee_trampoline = direct_from_ee_trampoline;
        self.exit_trampoline = exit_trampoline;
        self.exit_uncompiled_trampoline = exit_uncompiled_trampoline;
        self.exit_interp_trampoline = exit_interp_trampoline;
        self.exit_near_limit_trampoline = exit_near_limit_trampoline;
        self.ctx.enter_from_ee_ptr = enter_from_ee_ptr;
        self.ctx.exit_trampoline = exit_trampoline;
        self.ctx.dispatch_ptr = core::ptr::null();
        self.ctx.short_dispatch_ptr = core::ptr::null();
        self.ctx.vu_direct_slots_ptr = core::ptr::null();
        self.ctx.vu_direct_ready = 0;
        self.ctx.vu_deferred_end_at = 0;
        self.ctx.vu_deferred_commit_at = 0;
        self.ctx.mac_p_at = [u64::MAX; 4];
        self.ctx.clip_p_at = [u64::MAX; 4];
        self.programs.clear();
        self.active_prog = 0;
        self.active_reads_mac = self.unit == Unit::Vu0;
        self.active_reads_status = self.unit == Unit::Vu0;
        self.cached_code_gen = u64::MAX;
        self.stats.flushes += 1;
    }

    /// The key of an address of the active program in [`CodeParts`], and of a block there.
    fn key(&self, tpc: u16, short: bool) -> u32 {
        (self.active_prog as u32) << 16 | u32::from(tpc) | u32::from(short)
    }

    /// Takes away all that leads to the blocks of a part of the memory.
    fn drop_part(&mut self, old: &Dropped) {
        for &key in &old.targets {
            if let Some(prog) = self.programs.get_mut((key >> 16) as usize) {
                prog.incoming_links[(key & 0xFFFF) as usize >> 3].retain(|l| !old.contains(l.site));
            }
        }
        // The number of a program can have gone to another one: only what is in the part counts.
        for &(key, code) in &old.blocks {
            let Some(prog) = self.programs.get_mut((key >> 16) as usize) else { continue };
            let slot = (key & 0xFFFF) as usize >> 3;
            if key & 1 != 0 {
                if prog.short_dispatch[slot] == code {
                    prog.short_dispatch[slot] = self.exit_near_limit_trampoline;
                }
                continue;
            }
            if prog.dispatch[slot] != code {
                continue;
            }
            prog.dispatch[slot] = self.exit_uncompiled_trampoline;
            prog.block_cycles[slot] = 0;
            prog.entry_reads[slot] = u32::MAX;
            if let Some(rel) = prog.release_at_end.get_mut(slot) {
                *rel = ReleaseAtEnd::default();
            }
            if let Some(ds) = prog.direct_slots.get_mut(slot) {
                *ds = Vu0DirectSlot::EMPTY;
            }
            for link in &prog.incoming_links[slot] {
                // SAFETY: compiled code does not run while blocks are compiled, and `site` is a
                // jump in a block that stays.
                unsafe {
                    let _ = self.code.memory.patch(link.site, &link.unlinked);
                }
            }
        }
        self.stats.parts_dropped += 1;
    }

    /// Selects an existing content-hashed `CachedProgram` matching `code`, or
    /// creates a new cache entry.
    fn select_or_create_program(&mut self, code: &[u8]) {
        let hash = hash_vu_code(code);
        if !self.programs.is_empty() {
            let cur = &self.programs[self.active_prog];
            if cur.hash == hash && cur.code_snapshot.as_slice() == code {
                self.ctx.dispatch_ptr = cur.dispatch.as_ptr();
                self.ctx.short_dispatch_ptr = cur.short_dispatch.as_ptr();
                self.ctx.vu_direct_slots_ptr = if self.unit == Unit::Vu0 {
                    cur.direct_slots.as_ptr()
                } else {
                    core::ptr::null()
                };
                return;
            }
            if let Some(idx) = self
                .programs
                .iter()
                .position(|p| p.hash == hash && p.code_snapshot.as_slice() == code)
            {
                self.active_prog = idx;
                self.chosen += 1;
                let prog = &mut self.programs[idx];
                prog.chosen = self.chosen;
                self.active_reads_mac = prog.code_reads_mac;
                self.active_reads_status = prog.code_reads_status;
                self.ctx.dispatch_ptr = prog.dispatch.as_ptr();
                self.ctx.short_dispatch_ptr = prog.short_dispatch.as_ptr();
                self.ctx.vu_direct_slots_ptr = if self.unit == Unit::Vu0 {
                    prog.direct_slots.as_ptr()
                } else {
                    core::ptr::null()
                };
                return;
            }
        }
        let (code_reads_mac, code_reads_status, code_has_fsset) =
            if self.unit == Unit::Vu1 { scan_code_flag_reads(code) } else { (true, true, true) };
        let code_has_m_bit = if self.unit == Unit::Vu0 {
            code.as_chunks::<8>().0.iter().any(|pair| {
                let upper = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]);
                UpperCtrl::from_word(upper).m
            })
        } else {
            false
        };
        self.chosen += 1;
        let prog = CachedProgram {
            chosen: self.chosen,
            hash,
            code_snapshot: code.to_vec(),
            dispatch: vec![self.exit_uncompiled_trampoline; self.slots],
            block_cycles: vec![0u8; self.slots],
            entry_reads: vec![u32::MAX; self.slots],
            release_at_end: if self.unit == Unit::Vu0 {
                vec![ReleaseAtEnd::default(); self.slots]
            } else {
                Vec::new()
            },
            direct_slots: if self.unit == Unit::Vu0 {
                vec![Vu0DirectSlot::EMPTY; self.slots]
            } else {
                Vec::new()
            },
            code_has_m_bit,
            short_dispatch: vec![self.exit_near_limit_trampoline; self.slots],
            incoming_links: vec![Vec::new(); self.slots],
            first_reads: Vec::new(),
            jump_stalls: Vec::new(),
            code_reads_mac,
            code_reads_status,
            code_has_fsset,
        };
        let idx = if self.programs.len() < MAX_CACHED_PROGRAMS {
            self.programs.push(prog);
            self.programs.len() - 1
        } else {
            let oldest = |i: &usize| self.programs[*i].chosen;
            let idx = (0..MAX_CACHED_PROGRAMS).min_by_key(oldest).unwrap_or(0);
            // Its code stays until its part is dropped, but nothing leads there any more.
            self.programs[idx] = prog;
            idx
        };
        self.active_prog = idx;
        let prog = &self.programs[idx];
        self.active_reads_mac = prog.code_reads_mac;
        self.active_reads_status = prog.code_reads_status;
        self.ctx.dispatch_ptr = prog.dispatch.as_ptr();
        self.ctx.short_dispatch_ptr = prog.short_dispatch.as_ptr();
        self.ctx.vu_direct_slots_ptr =
            if self.unit == Unit::Vu0 { prog.direct_slots.as_ptr() } else { core::ptr::null() };
    }

    /// Advances `vu` to `to` using native x86_64/SSE2 compiled blocks whenever
    /// possible, falling back cleanly to `vu.step_one_cycle()` for `E`/`D`/`T`/`M`
    /// bits, `XGKICK`, `EFU`, flag-delay edge cases, or idle pipelines.
    pub fn catch_up(&mut self, vu: &mut Vu, to: Cycle) {
        if self.unit == Unit::Vu1 {
            self.catch_up_inner::<true, _>(vu, to, None::<fn(&[u8]) -> usize>, StopMode::None);
            return;
        }
        self.flush_direct_deferred(vu);
        if to <= vu.at {
            return;
        }
        if vu.is_completely_idle() {
            vu.at = to;
            return;
        }
        if self.run_vu0_fast(vu, to, to, false) && !vu.fdiv.busy {
            if vu.at < to {
                let taken = vu.fmac.advance_by(
                    to - vu.at,
                    &mut vu.mac_flags,
                    &mut vu.clip_flags,
                    &mut vu.status_flags,
                );
                vu.at += taken;
            }
            if !vu.fmac.is_active() {
                vu.at = to;
            }
            return;
        }
        self.catch_up_inner::<false, _>(vu, to, None::<fn(&[u8]) -> usize>, StopMode::None);
    }

    /// Returns whether the VU0 microprogram has any upper `M` bit, populating
    /// program metadata on demand so cold caches match warm caches after reload.
    #[inline]
    pub fn vu0_has_m_bit(&mut self, vu: &Vu) -> bool {
        if vu.code.len() != self.unit.mem_len() {
            return true;
        }
        if self.cached_code_gen != vu.code_gen.0 || self.programs.is_empty() {
            self.select_or_create_program(&vu.code);
            self.cached_code_gen = vu.code_gen.0;
        }
        self.programs.get(self.active_prog).is_none_or(|p| p.code_has_m_bit)
    }

    /// Advances VU0 up to `to`, stopping immediately at the exact cycle VU0
    /// finishes running micro-mode and FDIV (`!vu.running && !vu.fdiv.busy`)
    /// so stalled EE COP2 interlocks (`QMFC2.I`, `CFC2.I`, `VWAITQ`) resume
    /// without single-stepping 1 cycle at a time.
    pub fn catch_up_until_cop2_ready(&mut self, vu: &mut Vu, to: Cycle) {
        self.catch_up_until_cop2_ready_ex(vu, to, true);
    }

    /// Advances VU0 up to `to`, stopping immediately at the exact cycle VU0
    /// finishes running micro-mode (and optionally FDIV if `wait_fdiv` is true).
    pub fn catch_up_until_cop2_ready_ex(&mut self, vu: &mut Vu, to: Cycle, wait_fdiv: bool) {
        self.catch_up_until_cop2_ready_at(vu, 0, to, wait_fdiv);
    }

    /// Same as [`Self::catch_up_until_cop2_ready_ex`], additionally advancing
    /// post-exit FMAC hazards/MAC flags directly to `min_commit_at` when VU0
    /// finishes before `min_commit_at` with `!fdiv.busy` and no pending clip flags.
    pub fn catch_up_until_cop2_ready_at(
        &mut self,
        vu: &mut Vu,
        min_commit_at: Cycle,
        to: Cycle,
        wait_fdiv: bool,
    ) {
        self.flush_direct_deferred(vu);
        if to <= vu.at || (!vu.running && (!wait_fdiv || !vu.fdiv.busy)) {
            return;
        }
        if self.run_vu0_fast(vu, min_commit_at, to, wait_fdiv) {
            return;
        }
        self.catch_up_inner::<false, _>(
            vu,
            to,
            None::<fn(&[u8]) -> usize>,
            StopMode::Cop2Ready { wait_fdiv },
        );
    }

    /// Runs VU0 to its program's end when that is one block, and a waiting `QMTC2.I` to register
    /// `vf` can go on after the pair with the `E` bit (or after the block ends when it has no `M`
    /// bit). Returns the cycle in which it can. `None`, with nothing done, in other cases.
    pub fn run_to_end_with_release(&mut self, vu: &mut Vu, vf: u8, limit: Cycle) -> Option<Cycle> {
        self.run_to_end_with_release_at(vu, vf, 0, limit)
    }

    /// Same as [`Self::run_to_end_with_release`], advancing post-exit FMAC state
    /// directly to `min_commit_at` when `min_commit_at > end`.
    pub fn run_to_end_with_release_at(
        &mut self,
        vu: &mut Vu,
        vf: u8,
        min_commit_at: Cycle,
        limit: Cycle,
    ) -> Option<Cycle> {
        self.run_to_end_with_release_at_inner(vu, vf, min_commit_at, limit, false)
    }

    /// Same as [`Self::run_to_end_with_release_at`], called directly from
    /// compiled `EeJit` code where host `MXCSR` is already `VU_MXCSR` (`0xFFC0`).
    pub fn run_to_end_with_release_at_from_ee(
        &mut self,
        vu: &mut Vu,
        vf: u8,
        min_commit_at: Cycle,
        limit: Cycle,
    ) -> Option<Cycle> {
        #[cfg(debug_assertions)]
        {
            let mut mxcsr = 0u32;
            // SAFETY: `stmxcsr` stores the calling thread's 32-bit SSE MXCSR
            // register into `mxcsr`; all x86_64 CPUs support SSE.
            unsafe {
                std::arch::asm!(
                    "stmxcsr [{}]",
                    in(reg) &mut mxcsr,
                    options(nostack, preserves_flags),
                );
            }
            debug_assert_eq!(
                mxcsr & !0x3F,
                VU_MXCSR,
                "run_to_end_with_release_at_from_ee requires host MXCSR == VU_MXCSR"
            );
        }
        self.run_to_end_with_release_at_inner(vu, vf, min_commit_at, limit, true)
    }

    /// Prepares raw direct-bridge handles for `EeJit` to run compiled single-block
    /// VU0 microprograms directly in assembly without crossing back into Rust.
    #[inline]
    pub fn prepare_direct_bridge(
        &mut self,
        vu: &mut Vu,
        deadline_ptr: *mut u64,
        slice_cycles: Cycle,
        clean: bool,
    ) -> Option<Vu0DirectBridge> {
        if self.unit != Unit::Vu0
            || vu.code.len() != self.unit.mem_len()
            || vu.data.len() != self.unit.mem_len()
        {
            return None;
        }
        if self.cached_code_gen != vu.code_gen.0 || self.programs.is_empty() {
            self.select_or_create_program(&vu.code);
            self.cached_code_gen = vu.code_gen.0;
        }
        let slots_ptr = self.programs[self.active_prog].direct_slots.as_ptr();
        let entries_ptr: *mut u64 = &raw mut self.stats.entries;
        let ready = clean
            && !vu.running
            && !vu.fdiv.busy
            && !vu.efu.busy
            && !vu.e_delay
            && !vu.branch_pending
            && vu.vi_branch_delay_reg == 0
            && !vu.fmac.is_active();
        let ctx = &mut *self.ctx;
        let vf_ptr = vu.vf.as_mut_ptr();
        let data_ptr = vu.data.as_mut_ptr();
        if ctx.vf_ptr != vf_ptr || ctx.data_ptr != data_ptr || ctx.vu_at_ptr != &raw mut vu.at {
            ctx.vf_ptr = vf_ptr;
            ctx.vi_ptr = vu.vi.as_mut_ptr();
            ctx.acc_ptr = &raw mut vu.acc;
            ctx.data_ptr = data_ptr;
            ctx.vu_at_ptr = &raw mut vu.at;
            ctx.vu_tpc_ptr = &raw mut vu.tpc;
            ctx.vu_mac_ptr = &raw mut vu.mac_flags;
            ctx.vu_status_ptr = &raw mut vu.status_flags;
            ctx.vu_q_ptr = &raw mut vu.q;
            ctx.vu_i_ptr = &raw mut vu.i;
            ctx.vu_clip_ptr = &raw mut vu.clip_flags;
            ctx.vu_interlock_released_ptr = (&raw mut vu.interlock_released).cast::<u8>();
            ctx.vu_stats_entries_ptr = entries_ptr;
        }
        ctx.vu_deadline_ptr = deadline_ptr;
        ctx.vu_slice_cycles = slice_cycles;
        ctx.vu_direct_slots_ptr = slots_ptr;
        ctx.vu_direct_ready = u8::from(ready);
        Some(Vu0DirectBridge {
            vu_ctx: (&raw mut *self.ctx).cast::<()>(),
            trampoline: self.direct_from_ee_trampoline,
        })
    }

    /// Marks the direct EE->VU0 bridge ineligible until the next `prepare_direct_bridge`.
    #[inline]
    pub fn clear_direct_ready(&mut self) {
        self.ctx.vu_direct_ready = 0;
    }

    /// Drains any deferred FMAC/MAC/CLIP pipeline state left in `VuJitContext`
    /// by a direct EE->VU0 microprogram call into `vu.fmac` (bit-identical to
    /// [`Self::run_vu0_release_fast`] + post-call `fmac.advance_by`).
    #[inline]
    pub fn flush_direct_deferred(&mut self, vu: &mut Vu) {
        let end_at = self.ctx.vu_deferred_end_at;
        if end_at == 0 {
            return;
        }
        let cur_now = self.ctx.vu_deferred_commit_at;
        let flags = self.ctx.vu_deferred_flags;
        self.ctx.vu_deferred_end_at = 0;
        self.ctx.vu_deferred_commit_at = 0;
        let has_clip_pending = (flags & REL_USES_CLIP) != 0 && self.ctx.clip_p_at[0] != u64::MAX;
        let commit_at = if !has_clip_pending && cur_now > end_at { cur_now } else { end_at };
        vu.at = commit_at;
        if self.ctx.exit_writes[0] != 0 {
            self.take_exit_writes(vu, commit_at);
        }
        if self.ctx.mac_p_at[0] != u64::MAX {
            if self.ctx.mac_p_at[1] == u64::MAX {
                let at = self.ctx.mac_p_at[0];
                let val = self.ctx.mac_p_val[0] as u16;
                self.ctx.mac_p_at[0] = u64::MAX;
                if at <= commit_at {
                    vu.mac_flags = val;
                    update_status_from_mac(&mut vu.status_flags, val);
                } else {
                    let s = &mut vu.fmac.flags[0];
                    s.cycles_left = (at - commit_at).min(4) as u8;
                    s.update_mac = true;
                    s.mac = val;
                    s.update_clip = false;
                    s.clip_bits = 0;
                    s.update_status = false;
                    s.status_sticky = 0;
                }
            } else {
                let mut next_slot = 0usize;
                for k in (0..4).rev() {
                    let at = self.ctx.mac_p_at[k];
                    if at == u64::MAX {
                        continue;
                    }
                    let val = self.ctx.mac_p_val[k] as u16;
                    if at <= commit_at {
                        vu.mac_flags = val;
                        update_status_from_mac(&mut vu.status_flags, val);
                    } else if next_slot < 4 {
                        let s = &mut vu.fmac.flags[next_slot];
                        s.cycles_left = (at - commit_at).min(4) as u8;
                        s.update_mac = true;
                        s.mac = val;
                        s.update_clip = false;
                        s.clip_bits = 0;
                        s.update_status = false;
                        s.status_sticky = 0;
                        next_slot += 1;
                    }
                }
                self.ctx.mac_p_at = [u64::MAX; 4];
                self.ctx.mac_p_val = [0; 4];
            }
        }
        if has_clip_pending {
            if self.ctx.clip_p_at[1] == u64::MAX {
                let at = self.ctx.clip_p_at[0];
                let bits = (self.ctx.clip_p_bits[0] & 0x3F) as u8;
                self.ctx.clip_p_at[0] = u64::MAX;
                if at <= end_at {
                    vu.clip_flags = ((vu.clip_flags << 6) | u32::from(bits)) & 0x00FF_FFFF;
                } else {
                    let rem = (at - end_at).min(4) as u8;
                    let idx = vu
                        .fmac
                        .flags
                        .iter()
                        .position(|e| e.cycles_left == rem && !e.update_clip)
                        .or_else(|| vu.fmac.flags.iter().position(|e| e.cycles_left == 0));
                    if let Some(idx) = idx {
                        let s = &mut vu.fmac.flags[idx];
                        s.cycles_left = rem;
                        s.update_clip = true;
                        s.clip_bits = bits;
                    }
                }
            } else {
                for k in (0..4).rev() {
                    let at = self.ctx.clip_p_at[k];
                    if at == u64::MAX {
                        continue;
                    }
                    let bits = (self.ctx.clip_p_bits[k] & 0x3F) as u8;
                    if at <= end_at {
                        vu.clip_flags = ((vu.clip_flags << 6) | u32::from(bits)) & 0x00FF_FFFF;
                    } else {
                        let rem = (at - end_at).min(4) as u8;
                        let idx = vu
                            .fmac
                            .flags
                            .iter()
                            .position(|e| e.cycles_left == rem && !e.update_clip)
                            .or_else(|| vu.fmac.flags.iter().position(|e| e.cycles_left == 0));
                        if let Some(idx) = idx {
                            let s = &mut vu.fmac.flags[idx];
                            s.cycles_left = rem;
                            s.update_clip = true;
                            s.clip_bits = bits;
                        }
                    }
                }
                self.ctx.clip_p_at = [u64::MAX; 4];
                self.ctx.clip_p_bits = [0; 4];
            }
        }
        if cur_now > vu.at {
            if vu.fmac.is_active() {
                let steps = (cur_now - vu.at).min(4);
                vu.fmac.advance_by(
                    steps,
                    &mut vu.mac_flags,
                    &mut vu.clip_flags,
                    &mut vu.status_flags,
                );
            }
            vu.at = cur_now;
        }
        if vu.fmac.is_active() {
            self.ctx.vu_direct_ready = 0;
        }
    }

    #[inline]
    fn run_to_end_with_release_at_inner(
        &mut self,
        vu: &mut Vu,
        vf: u8,
        min_commit_at: Cycle,
        limit: Cycle,
        from_ee_jit: bool,
    ) -> Option<Cycle> {
        self.flush_direct_deferred(vu);
        if !vu.running
            || vu.interlock_released
            || vu.e_delay
            || vu.branch_pending
            || vu.fdiv.busy
            || vu.code.len() != self.unit.mem_len()
            || vu.data.len() != self.unit.mem_len()
        {
            return None;
        }
        if self.cached_code_gen != vu.code_gen.0 || self.programs.is_empty() {
            self.select_or_create_program(&vu.code);
            self.cached_code_gen = vu.code_gen.0;
        }
        let tpc = vu.tpc & self.code_mask;
        let slot = usize::from(tpc >> 3);
        if self.programs[self.active_prog].dispatch[slot] == self.exit_uncompiled_trampoline {
            let _ = self.compile_block(&vu.code, tpc);
        }
        let prog = self.programs.get(self.active_prog)?;
        let block = *prog.release_at_end.get(slot)?;
        if block.cycles == 0 {
            return None;
        }
        let start_at = vu.at;
        let end = start_at + u64::from(block.cycles);
        let release_at = end - u64::from(block.early);
        if end > limit
            || release_at >= limit
            || (block.early != 0 && (block.delay_uses >> (vf & 0x1F)) & 1 != 0)
        {
            return None;
        }
        let (any_haz, stall) = entry_stall_with_mask(vu, tpc, prog.entry_reads[slot]);
        if stall != 0 {
            return None;
        }
        let any_flags = (vu.fmac.flags[0].cycles_left
            | vu.fmac.flags[1].cycles_left
            | vu.fmac.flags[2].cycles_left
            | vu.fmac.flags[3].cycles_left)
            != 0;
        let any_clip = any_flags
            && (vu.fmac.flags[0].update_clip
                | vu.fmac.flags[1].update_clip
                | vu.fmac.flags[2].update_clip
                | vu.fmac.flags[3].update_clip);
        let any_status = any_flags
            && (vu.fmac.flags[0].update_status
                | vu.fmac.flags[1].update_status
                | vu.fmac.flags[2].update_status
                | vu.fmac.flags[3].update_status);
        if !any_clip {
            let ptr = prog.dispatch[slot];
            if ptr != self.exit_uncompiled_trampoline && ptr != self.exit_interp_trampoline {
                if (block.flags & REL_USES_FS) == 0 && !any_status {
                    if any_flags {
                        self.load_pending_mac_flags(vu, start_at);
                    }
                    self.run_vu0_release_fast(
                        vu,
                        ptr,
                        block.flags,
                        start_at,
                        end,
                        min_commit_at,
                        any_haz,
                        block.early != 0,
                        from_ee_jit,
                    );
                } else {
                    if any_flags {
                        self.load_pending_mac_flags(vu, start_at);
                    }
                    self.run_vu0_single_block_fast(
                        vu,
                        ptr,
                        tpc,
                        start_at,
                        stall,
                        end,
                        min_commit_at,
                        any_haz,
                    );
                }
                debug_assert!(!vu.running && vu.at >= end);
                return Some(release_at);
            }
        }
        self.catch_up_until_cop2_ready_at(vu, min_commit_at, end, false);
        debug_assert!(!vu.running && vu.at >= end);
        Some(release_at)
    }

    #[inline]
    fn load_pending_mac_flags(&mut self, vu: &mut Vu, start_at: Cycle) {
        // Fast path for the common single pending MAC flag in slot 0 without
        // `FSSET` status override (avoids sort and clearing untouched slots).
        if vu.fmac.flags[0].cycles_left > 0
            && (vu.fmac.flags[1].cycles_left
                | vu.fmac.flags[2].cycles_left
                | vu.fmac.flags[3].cycles_left)
                == 0
            && vu.fmac.flags[0].update_mac
            && !vu.fmac.flags[0].update_status
        {
            let f = vu.fmac.flags[0];
            vu.fmac.flags[0] = ps2_vu::pipeline::FlagWrite::default();
            self.ctx.mac_p_at[0] = start_at.saturating_add(u64::from(f.cycles_left));
            self.ctx.mac_p_val[0] = u32::from(f.mac);
            return;
        }
        let mut pending = [(0u8, 0u32); 4];
        let mut n = 0usize;
        for f in &mut vu.fmac.flags {
            if f.cycles_left > 0 {
                if f.update_mac || f.update_status {
                    let mut encoded =
                        if f.update_mac { u32::from(f.mac) } else { MAC_ENTRY_NO_MAC };
                    if f.update_status {
                        encoded |= MAC_ENTRY_FSSET | (u32::from(f.status_sticky & 0x0FC0) << 16);
                    }
                    pending[n] = (f.cycles_left, encoded);
                    n += 1;
                }
                *f = ps2_vu::pipeline::FlagWrite::default();
            }
        }
        if n > 0 {
            for i in 1..n {
                let cur = pending[i];
                let mut j = i;
                while j > 0 && pending[j - 1].0 < cur.0 {
                    pending[j] = pending[j - 1];
                    j -= 1;
                }
                pending[j] = cur;
            }
            self.ctx.mac_p_at = [u64::MAX; 4];
            self.ctx.mac_p_val = [0; 4];
            for (i, &(rem, val)) in pending.iter().take(n).enumerate() {
                self.ctx.mac_p_at[i] = start_at.saturating_add(u64::from(rem));
                self.ctx.mac_p_val[i] = val;
            }
        }
    }

    /// Zero-marshalling fast path for compiled VU0 microprograms (single-block
    /// or directly-chained multi-block) when `!fdiv.busy`, `!e_delay`, and
    /// `!branch_pending` (handling pending FMAC write hazards and delayed MAC
    /// flags without clips). Returns `true` when VU0 stopped with `!vu.running`
    /// and satisfied `wait_fdiv`.
    #[inline]
    fn run_vu0_fast(
        &mut self,
        vu: &mut Vu,
        min_commit_at: Cycle,
        to: Cycle,
        wait_fdiv: bool,
    ) -> bool {
        if self.unit != Unit::Vu0
            || to <= vu.at
            || !vu.running
            || vu.e_delay
            || vu.branch_pending
            || vu.fdiv.busy
            || self.cached_code_gen != vu.code_gen.0
            || self.programs.is_empty()
            || vu.code.len() != self.unit.mem_len()
            || vu.data.len() != self.unit.mem_len()
        {
            return false;
        }
        let any_flags = (vu.fmac.flags[0].cycles_left
            | vu.fmac.flags[1].cycles_left
            | vu.fmac.flags[2].cycles_left
            | vu.fmac.flags[3].cycles_left)
            != 0;
        if any_flags
            && (vu.fmac.flags[0].update_clip
                | vu.fmac.flags[1].update_clip
                | vu.fmac.flags[2].update_clip
                | vu.fmac.flags[3].update_clip)
        {
            return false;
        }
        let tpc = vu.tpc & self.code_mask;
        let slot = usize::from(tpc >> 3);
        let prog = &self.programs[self.active_prog];
        let ptr = prog.dispatch[slot];
        if ptr == self.exit_uncompiled_trampoline || ptr == self.exit_interp_trampoline {
            return false;
        }
        let (any_haz, stall) = entry_stall_with_mask(vu, tpc, prog.entry_reads[slot]);
        let start_at = vu.at;
        if start_at.saturating_add(stall).saturating_add(u64::from(prog.block_cycles[slot])) > to {
            return false;
        }
        let any_status = any_flags
            && (vu.fmac.flags[0].update_status
                | vu.fmac.flags[1].update_status
                | vu.fmac.flags[2].update_status
                | vu.fmac.flags[3].update_status);
        if stall == 0 && !any_status && !vu.interlock_released {
            let block = prog.release_at_end[slot];
            if block.cycles != 0 && (block.flags & REL_USES_FS) == 0 {
                let end = start_at + u64::from(block.cycles);
                if end <= to {
                    if any_flags {
                        self.load_pending_mac_flags(vu, start_at);
                    }
                    self.run_vu0_release_fast(
                        vu,
                        ptr,
                        block.flags,
                        start_at,
                        end,
                        min_commit_at,
                        any_haz,
                        block.early != 0,
                        false,
                    );
                    return true;
                }
            }
        }
        if any_flags {
            self.load_pending_mac_flags(vu, start_at);
        }
        self.run_vu0_single_block_fast(vu, ptr, tpc, start_at, stall, to, min_commit_at, any_haz);
        !vu.running && (!wait_fdiv || !vu.fdiv.busy)
    }

    /// Minimal-marshalling entry for single-block VU0 microprograms guaranteed
    /// by [`ReleaseAtEnd`] (`(flags & REL_USES_FS) == 0`) to end at `E`-bit
    /// with no branches, no `FS*` status ops, and any FDIV finishing on or
    /// before `end`. Marshals only the exact resources listed in `flags`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run_vu0_release_fast(
        &mut self,
        vu: &mut Vu,
        ptr: *const u8,
        flags: u8,
        start_at: Cycle,
        end: Cycle,
        min_commit_at: Cycle,
        any_haz: bool,
        early: bool,
        from_ee_jit: bool,
    ) {
        debug_assert_eq!(vu.vf[0], [POS_ZERO, POS_ZERO, POS_ZERO, ONE]);
        debug_assert_eq!(vu.vi[0], 0);
        {
            let ctx = &mut *self.ctx;
            let vf_ptr = vu.vf.as_mut_ptr();
            let data_ptr = vu.data.as_mut_ptr();
            if ctx.vf_ptr != vf_ptr || ctx.data_ptr != data_ptr {
                ctx.vf_ptr = vf_ptr;
                ctx.vi_ptr = vu.vi.as_mut_ptr();
                ctx.acc_ptr = &raw mut vu.acc;
                ctx.data_ptr = data_ptr;
            }
            ctx.cycles = start_at;
            ctx.limit = end;
            ctx.mac_flags = u32::from(vu.mac_flags);
            ctx.status_flags = u32::from(vu.status_flags);
            if (flags & REL_USES_Q) != 0 {
                ctx.q_and_flags[0] = vu.q;
                ctx.pending_q_and_flags[0] = vu.fdiv.pending_q;
                let fdiv_bits = u32::from(vu.status_flags) & FDIV_FLAGS;
                ctx.q_and_flags[1] = fdiv_bits;
                ctx.pending_q_and_flags[1] = fdiv_bits;
            }
            if (flags & REL_USES_I) != 0 {
                ctx.i_reg = vu.i;
            }
            if (flags & REL_USES_CLIP) != 0 {
                ctx.clip_flags = vu.clip_flags & 0x00FF_FFFF;
            }
            if (flags & REL_USES_XITOP) != 0 {
                ctx.vif_itop = vu.signals.vif_itop;
            }
        }
        self.stats.entries += 1;
        let ctx_ptr: *mut VuJitContext = &mut *self.ctx;
        let enter = if from_ee_jit { self.enter_from_ee_fn } else { self.enter_fn };
        // SAFETY: `enter` and `ptr` are valid compiled x86_64/SSE2 code for this
        // program and all pointers in `ctx_ptr` remain uniquely borrowed until return.
        unsafe {
            enter(ctx_ptr, ptr);
        }
        debug_assert_eq!(self.ctx.exit_reason, EXIT_EBIT_DONE);
        let end_at = self.ctx.cycles;
        vu.tpc = (self.ctx.tpc as u16) & self.code_mask;
        vu.mac_flags = self.ctx.mac_flags as u16;
        if (flags & REL_USES_I) != 0 {
            vu.i = self.ctx.i_reg;
        }
        if (flags & REL_USES_CLIP) != 0 {
            vu.clip_flags = self.ctx.clip_flags & 0x00FF_FFFF;
        }
        if (flags & REL_USES_Q) != 0 {
            vu.q = self.ctx.q_and_flags[0];
            vu.status_flags = (self.ctx.status_flags as u16 & !FDIV_FLAGS as u16)
                | (self.ctx.q_and_flags[1] as u16 & FDIV_FLAGS as u16);
            if self.ctx.fdiv_ready_at != u64::MAX {
                debug_assert!(self.ctx.fdiv_ready_at <= end_at);
                self.ctx.fdiv_ready_at = u64::MAX;
                vu.fdiv.busy = false;
                vu.fdiv.cycles_left = 0;
                vu.q = self.ctx.pending_q_and_flags[0];
                let cur = self.ctx.pending_q_and_flags[1] as u16 & FDIV_CURRENT as u16;
                vu.status_flags = (vu.status_flags & !(FDIV_CURRENT as u16)) | cur | (cur << 6);
            }
        } else {
            vu.status_flags = (self.ctx.status_flags as u16 & !FDIV_FLAGS as u16)
                | (vu.status_flags & FDIV_FLAGS as u16);
        }
        vu.running = false;
        vu.e_delay = false;
        vu.interlock_released = early;
        if vu.vi_branch_delay_reg != 0 {
            vu.vi_branch_delay_reg = 0;
            vu.vi_branch_delay_val = 0;
        }
        let has_clip_pending = (flags & REL_USES_CLIP) != 0 && self.ctx.clip_p_at[0] != u64::MAX;
        let commit_at =
            if !has_clip_pending && min_commit_at > end_at { min_commit_at } else { end_at };
        vu.at = commit_at;
        if any_haz {
            let delta = commit_at.saturating_sub(start_at);
            if delta >= 4 {
                vu.fmac.hazards = [FmacWrite::default(); 6];
            } else if delta > 0 {
                let d = delta as u8;
                for h in &mut vu.fmac.hazards {
                    if h.cycles_left <= d {
                        *h = FmacWrite::default();
                    } else {
                        h.cycles_left -= d;
                    }
                }
            }
        }
        if self.ctx.exit_writes[0] != 0 {
            self.take_exit_writes(vu, commit_at);
        }
        if self.ctx.mac_p_at[0] != u64::MAX {
            if self.ctx.mac_p_at[1] == u64::MAX {
                let at = self.ctx.mac_p_at[0];
                let val = self.ctx.mac_p_val[0] as u16;
                self.ctx.mac_p_at[0] = u64::MAX;
                if at <= commit_at {
                    vu.mac_flags = val;
                    update_status_from_mac(&mut vu.status_flags, val);
                } else {
                    let s = &mut vu.fmac.flags[0];
                    s.cycles_left = (at - commit_at).min(4) as u8;
                    s.update_mac = true;
                    s.mac = val;
                    s.update_clip = false;
                    s.clip_bits = 0;
                    s.update_status = false;
                    s.status_sticky = 0;
                }
            } else {
                let mut next_slot = 0usize;
                for k in (0..4).rev() {
                    let at = self.ctx.mac_p_at[k];
                    if at == u64::MAX {
                        continue;
                    }
                    let val = self.ctx.mac_p_val[k] as u16;
                    if at <= commit_at {
                        vu.mac_flags = val;
                        update_status_from_mac(&mut vu.status_flags, val);
                    } else if next_slot < 4 {
                        let s = &mut vu.fmac.flags[next_slot];
                        s.cycles_left = (at - commit_at).min(4) as u8;
                        s.update_mac = true;
                        s.mac = val;
                        s.update_clip = false;
                        s.clip_bits = 0;
                        s.update_status = false;
                        s.status_sticky = 0;
                        next_slot += 1;
                    }
                }
                self.ctx.mac_p_at = [u64::MAX; 4];
                self.ctx.mac_p_val = [0; 4];
            }
        }
        if has_clip_pending {
            if self.ctx.clip_p_at[1] == u64::MAX {
                let at = self.ctx.clip_p_at[0];
                let bits = (self.ctx.clip_p_bits[0] & 0x3F) as u8;
                self.ctx.clip_p_at[0] = u64::MAX;
                if at <= end_at {
                    vu.clip_flags = ((vu.clip_flags << 6) | u32::from(bits)) & 0x00FF_FFFF;
                } else {
                    let rem = (at - end_at).min(4) as u8;
                    let idx = vu
                        .fmac
                        .flags
                        .iter()
                        .position(|e| e.cycles_left == rem && !e.update_clip)
                        .or_else(|| vu.fmac.flags.iter().position(|e| e.cycles_left == 0));
                    if let Some(idx) = idx {
                        let s = &mut vu.fmac.flags[idx];
                        s.cycles_left = rem;
                        s.update_clip = true;
                        s.clip_bits = bits;
                    }
                }
            } else {
                for k in (0..4).rev() {
                    let at = self.ctx.clip_p_at[k];
                    if at == u64::MAX {
                        continue;
                    }
                    let bits = (self.ctx.clip_p_bits[k] & 0x3F) as u8;
                    if at <= end_at {
                        vu.clip_flags = ((vu.clip_flags << 6) | u32::from(bits)) & 0x00FF_FFFF;
                    } else {
                        let rem = (at - end_at).min(4) as u8;
                        let idx = vu
                            .fmac
                            .flags
                            .iter()
                            .position(|e| e.cycles_left == rem && !e.update_clip)
                            .or_else(|| vu.fmac.flags.iter().position(|e| e.cycles_left == 0));
                        if let Some(idx) = idx {
                            let s = &mut vu.fmac.flags[idx];
                            s.cycles_left = rem;
                            s.update_clip = true;
                            s.clip_bits = bits;
                        }
                    }
                }
                self.ctx.clip_p_at = [u64::MAX; 4];
                self.ctx.clip_p_bits = [0; 4];
            }
        }
    }

    /// Zero-marshalling fast entry for clean compiled VU0 microprograms
    /// (`!fdiv.busy`, no pending clip flags, `!e_delay`, `!branch_pending`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run_vu0_single_block_fast(
        &mut self,
        vu: &mut Vu,
        ptr: *const u8,
        tpc: u16,
        start_at: Cycle,
        stall: Cycle,
        end: Cycle,
        min_commit_at: Cycle,
        any_haz: bool,
    ) {
        debug_assert_eq!(vu.vf[0], [POS_ZERO, POS_ZERO, POS_ZERO, ONE]);
        debug_assert_eq!(vu.vi[0], 0);
        {
            let ctx = &mut *self.ctx;
            let vf_ptr = vu.vf.as_mut_ptr();
            let data_ptr = vu.data.as_mut_ptr();
            if ctx.vf_ptr != vf_ptr || ctx.data_ptr != data_ptr {
                ctx.vf_ptr = vf_ptr;
                ctx.vi_ptr = vu.vi.as_mut_ptr();
                ctx.acc_ptr = &raw mut vu.acc;
                ctx.data_ptr = data_ptr;
            }
            ctx.cycles = start_at + stall;
            ctx.limit = end;
            ctx.q_and_flags[0] = vu.q;
            ctx.pending_q_and_flags[0] = vu.fdiv.pending_q;
            let flags = u32::from(vu.status_flags) & FDIV_FLAGS;
            ctx.q_and_flags[1] = flags;
            ctx.pending_q_and_flags[1] = flags;
            ctx.i_reg = vu.i;
            ctx.clip_flags = vu.clip_flags & 0x00FF_FFFF;
            ctx.mac_flags = u32::from(vu.mac_flags);
            ctx.status_flags = u32::from(vu.status_flags);
            ctx.tpc = u32::from(tpc);
            ctx.vif_itop = vu.signals.vif_itop;
            if vu.vi_branch_delay_reg != 0 && stall == 0 {
                ctx.vi_branch_delay_at = start_at;
                ctx.vi_branch_delay_reg = vu.vi_branch_delay_reg;
                ctx.vi_branch_delay_val = vu.vi_branch_delay_val;
            }
            ctx.interlock_released = u8::from(vu.interlock_released);
        }
        self.stats.entries += 1;
        let ctx_ptr: *mut VuJitContext = &mut *self.ctx;
        // SAFETY: `enter_fn` and `ptr` are valid compiled x86_64/SSE2 code for this
        // program and all pointers in `ctx_ptr` remain uniquely borrowed until return.
        unsafe {
            (self.enter_fn)(ctx_ptr, ptr);
        }
        let end_at = self.ctx.cycles;
        vu.at = end_at;
        vu.tpc = (self.ctx.tpc as u16) & self.code_mask;
        vu.q = self.ctx.q_and_flags[0];
        vu.i = self.ctx.i_reg;
        vu.clip_flags = self.ctx.clip_flags & 0x00FF_FFFF;
        vu.mac_flags = self.ctx.mac_flags as u16;
        vu.interlock_released = self.ctx.interlock_released != 0;
        if self.ctx.branch_pending != 0 {
            vu.branch_pending = true;
            vu.branch_target = (self.ctx.br_target as u16) & self.code_mask;
            self.ctx.branch_pending = 0;
        }
        let fdiv_at = self.ctx.fdiv_ready_at;
        let mut fdiv_commit_pending = false;
        if fdiv_at != u64::MAX {
            self.ctx.fdiv_ready_at = u64::MAX;
            if fdiv_at <= end_at {
                vu.fdiv.busy = false;
                vu.fdiv.cycles_left = 0;
                fdiv_commit_pending = true;
            } else {
                vu.fdiv.busy = true;
                vu.fdiv.pending_q = self.ctx.pending_q_and_flags[0];
                vu.fdiv.pending_invalid =
                    self.ctx.pending_q_and_flags[1] & FDIV_CURRENT & FDIV_INVALID != 0;
                vu.fdiv.pending_div_zero =
                    self.ctx.pending_q_and_flags[1] & FDIV_CURRENT & FDIV_BY_ZERO != 0;
                vu.fdiv.cycles_left = (fdiv_at - end_at).min(255) as u8;
            }
        }
        vu.status_flags = (self.ctx.status_flags as u16 & !FDIV_FLAGS as u16)
            | (self.ctx.q_and_flags[1] as u16 & FDIV_FLAGS as u16);
        let commit_fdiv = |vu: &mut Vu, ctx: &VuJitContext, pending: &mut bool| {
            if *pending {
                vu.q = ctx.pending_q_and_flags[0];
                let cur = ctx.pending_q_and_flags[1] as u16 & FDIV_CURRENT as u16;
                vu.status_flags = (vu.status_flags & !(FDIV_CURRENT as u16)) | cur | (cur << 6);
                *pending = false;
            }
        };
        if self.ctx.exit_reason == EXIT_EBIT_DONE {
            vu.running = false;
            vu.e_delay = false;
        }
        if self.ctx.vi_branch_delay_at != u64::MAX {
            if vu.running && self.ctx.vi_branch_delay_at == end_at {
                vu.vi_branch_delay_reg = self.ctx.vi_branch_delay_reg;
                vu.vi_branch_delay_val = self.ctx.vi_branch_delay_val;
            } else {
                vu.vi_branch_delay_reg = 0;
                vu.vi_branch_delay_val = 0;
            }
            self.ctx.vi_branch_delay_at = u64::MAX;
        } else if vu.vi_branch_delay_reg != 0 {
            vu.vi_branch_delay_reg = 0;
            vu.vi_branch_delay_val = 0;
        }
        // When VU0 has already finished before `min_commit_at` with no active FDIV
        // or pending CLIP flags, advance FMAC hazards and MAC flags directly to
        // `min_commit_at` so callers skip `take_exit_writes` + `FmacPipe::advance_by`.
        let commit_at = if min_commit_at > end_at
            && !vu.running
            && !vu.fdiv.busy
            && self.ctx.clip_p_at[0] == u64::MAX
        {
            vu.at = min_commit_at;
            min_commit_at
        } else {
            end_at
        };
        if any_haz {
            let delta = commit_at.saturating_sub(start_at);
            if delta >= 4 {
                vu.fmac.hazards = [FmacWrite::default(); 6];
            } else if delta > 0 {
                let d = delta as u8;
                for h in &mut vu.fmac.hazards {
                    if h.cycles_left <= d {
                        *h = FmacWrite::default();
                    } else {
                        h.cycles_left -= d;
                    }
                }
            }
        }
        self.take_exit_writes(vu, commit_at);
        if self.ctx.mac_p_at[0] != u64::MAX {
            let mut next_slot = 0usize;
            for k in (0..4).rev() {
                let at = self.ctx.mac_p_at[k];
                if at == u64::MAX {
                    continue;
                }
                let raw = self.ctx.mac_p_val[k];
                let has_mac = (raw & MAC_ENTRY_NO_MAC) == 0;
                let val = raw as u16;
                let has_status = (raw & MAC_ENTRY_FSSET) != 0;
                let sticky = ((raw >> 16) as u16) & 0x0FC0;
                if at <= commit_at {
                    if fdiv_commit_pending && fdiv_at < at {
                        commit_fdiv(vu, &self.ctx, &mut fdiv_commit_pending);
                    }
                    if has_mac {
                        vu.mac_flags = val;
                        update_status_from_mac(&mut vu.status_flags, val);
                    }
                    if has_status {
                        vu.status_flags = (vu.status_flags & 0x003F) | sticky;
                    }
                    if fdiv_commit_pending && fdiv_at == at {
                        commit_fdiv(vu, &self.ctx, &mut fdiv_commit_pending);
                    }
                } else if next_slot < 4 {
                    let s = &mut vu.fmac.flags[next_slot];
                    s.cycles_left = (at - commit_at).min(4) as u8;
                    s.update_mac = has_mac;
                    s.mac = if has_mac { val } else { 0 };
                    s.update_clip = false;
                    s.clip_bits = 0;
                    s.update_status = has_status;
                    s.status_sticky = if has_status { sticky } else { 0 };
                    next_slot += 1;
                }
            }
            self.ctx.mac_p_at = [u64::MAX; 4];
            self.ctx.mac_p_val = [0; 4];
        }
        commit_fdiv(vu, &self.ctx, &mut fdiv_commit_pending);
        if self.ctx.clip_p_at[0] != u64::MAX {
            for k in (0..4).rev() {
                let at = self.ctx.clip_p_at[k];
                if at == u64::MAX {
                    continue;
                }
                let bits = (self.ctx.clip_p_bits[k] & 0x3F) as u8;
                if at <= end_at {
                    vu.clip_flags = ((vu.clip_flags << 6) | u32::from(bits)) & 0x00FF_FFFF;
                } else {
                    let rem = (at - end_at).min(4) as u8;
                    let idx = vu
                        .fmac
                        .flags
                        .iter()
                        .position(|e| e.cycles_left == rem && !e.update_clip)
                        .or_else(|| vu.fmac.flags.iter().position(|e| e.cycles_left == 0));
                    if let Some(idx) = idx {
                        let s = &mut vu.fmac.flags[idx];
                        s.cycles_left = rem;
                        s.update_clip = true;
                        s.clip_bits = bits;
                    }
                }
            }
            self.ctx.clip_p_at = [u64::MAX; 4];
            self.ctx.clip_p_bits = [0; 4];
        }
    }

    /// Advances VU1 to `to`, streaming `XGKICK` PATH1 quadwords in contiguous
    /// 16-byte-aligned slices directly into `on_path1_bytes` (which returns the
    /// number of quadwords consumed).
    pub fn catch_up_with_path1_bytes_sink(
        &mut self,
        vu: &mut Vu,
        to: Cycle,
        on_path1_bytes: impl FnMut(&[u8]) -> usize,
    ) {
        if self.unit == Unit::Vu1 {
            self.catch_up_inner::<true, _>(vu, to, Some(on_path1_bytes), StopMode::None);
        } else {
            self.catch_up_inner::<false, _>(vu, to, Some(on_path1_bytes), StopMode::None);
        }
    }

    /// Advances VU1 up to `to` with direct slice PATH1 streaming, stopping at the
    /// exact cycle VIF1 can resume (`!vu.running` and, if `wait_path1` is set,
    /// `!vu.xgkick.active && vu.xgkick.out_len == 0`) without fast-forwarding
    /// `vu.at` to `to`.
    pub fn catch_up_with_path1_bytes_sink_until_vif_ready(
        &mut self,
        vu: &mut Vu,
        to: Cycle,
        wait_path1: bool,
        on_path1_bytes: impl FnMut(&[u8]) -> usize,
    ) {
        if self.unit == Unit::Vu1 {
            self.catch_up_inner::<true, _>(
                vu,
                to,
                Some(on_path1_bytes),
                StopMode::VifReady { wait_path1 },
            );
        } else {
            self.catch_up_inner::<false, _>(
                vu,
                to,
                Some(on_path1_bytes),
                StopMode::VifReady { wait_path1 },
            );
        }
    }

    /// Advances VU1 to `to`, streaming `XGKICK` PATH1 quadwords directly into
    /// `on_path1_qw` without 16-qword staging buffer round-trips or 16-cycle
    /// chunking. If `on_path1_qw` returns `false`, PATH1 backpressure stalls
    /// cleanly without dropping any quadword.
    pub fn catch_up_with_path1_sink(
        &mut self,
        vu: &mut Vu,
        to: Cycle,
        mut on_path1_qw: impl FnMut([u32; 4]) -> bool,
    ) {
        self.catch_up_with_path1_bytes_sink(vu, to, |bytes: &[u8]| {
            let mut n = 0usize;
            for chunk in bytes.as_chunks::<16>().0 {
                let qw = [
                    u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                    u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                    u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                    u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
                ];
                if !on_path1_qw(qw) {
                    break;
                }
                n += 1;
            }
            n
        });
    }

    /// Advances VU1 up to `to` with direct PATH1 streaming, stopping at the
    /// exact cycle VIF1 can resume (`!vu.running` and, if `wait_path1` is set,
    /// `!vu.xgkick.active && vu.xgkick.out_len == 0`) without fast-forwarding
    /// `vu.at` to `to`.
    pub fn catch_up_with_path1_sink_until_vif_ready(
        &mut self,
        vu: &mut Vu,
        to: Cycle,
        wait_path1: bool,
        mut on_path1_qw: impl FnMut([u32; 4]) -> bool,
    ) {
        self.catch_up_with_path1_bytes_sink_until_vif_ready(
            vu,
            to,
            wait_path1,
            |bytes: &[u8]| {
                let mut n = 0usize;
                for chunk in bytes.as_chunks::<16>().0 {
                    let qw = [
                        u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                        u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                        u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                        u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
                    ];
                    if !on_path1_qw(qw) {
                        break;
                    }
                    n += 1;
                }
                n
            },
        );
    }

    fn catch_up_inner<const IS_VU1: bool, F: FnMut(&[u8]) -> usize>(
        &mut self,
        vu: &mut Vu,
        to: Cycle,
        mut path1_sink: Option<F>,
        stop_mode: StopMode,
    ) {
        if to <= vu.at {
            return;
        }
        if vu.code.len() != self.unit.mem_len() || vu.data.len() != self.unit.mem_len() {
            match stop_mode {
                StopMode::VifReady { wait_path1 } => vu.catch_up_until_vif_ready(to, wait_path1),
                _ => vu.catch_up(to),
            }
            return;
        }
        // Defer `vf[0]/vi[0]` invariant enforcement, `code_gen` check, and
        // `JitContext` pointer setup until the first JIT entry so idle or
        // non-running catch-ups avoid touching `self.ctx` entirely.
        let mut ctx_ptrs_ready = false;

        while vu.at < to {
            match stop_mode {
                StopMode::Cop2Ready { wait_fdiv }
                    if !vu.running && (!wait_fdiv || !vu.fdiv.busy) =>
                {
                    break;
                }
                StopMode::VifReady { wait_path1 }
                    if !vu.running
                        && (!wait_path1 || (!vu.xgkick.active && vu.xgkick.out_len == 0)) =>
                {
                    break;
                }
                _ => {}
            }
            if vu.is_completely_idle() {
                if !matches!(stop_mode, StopMode::VifReady { .. }) {
                    vu.at = to;
                }
                break;
            }

            // Fast-path: VU0/VU1 is not running and has no E-bit delay, EFU, or
            // XGKICK. Drain <= 4 cycles of FMAC tail alongside FDIV in O(1), then
            // advance any remaining FDIV cycles in O(1) without calling `step_one_cycle`.
            if !vu.running && !vu.e_delay && (!IS_VU1 || (!vu.efu.busy && !vu.xgkick.active)) {
                let stop_on_fdiv_done = matches!(stop_mode, StopMode::Cop2Ready { .. });
                if !vu.fdiv.busy {
                    if !stop_on_fdiv_done && vu.at < to {
                        let taken = vu.fmac.advance_by(
                            to - vu.at,
                            &mut vu.mac_flags,
                            &mut vu.clip_flags,
                            &mut vu.status_flags,
                        );
                        vu.at += taken;
                    }
                } else {
                    while vu.at < to && vu.fmac.is_active() {
                        if stop_on_fdiv_done && !vu.fdiv.busy {
                            break;
                        }
                        vu.fmac.tick(&mut vu.mac_flags, &mut vu.clip_flags, &mut vu.status_flags);
                        vu.fdiv.tick(&mut vu.q, &mut vu.status_flags);
                        vu.at += 1;
                    }
                    if vu.at < to && vu.fdiv.busy {
                        let taken = vu.fdiv.advance(to - vu.at, &mut vu.q, &mut vu.status_flags);
                        vu.at += taken;
                    }
                }
                if !vu.fmac.is_active()
                    && !vu.fdiv.busy
                    && !matches!(stop_mode, StopMode::VifReady { .. } | StopMode::Cop2Ready { .. })
                {
                    vu.at = to;
                }
                break;
            }

            // Fast-path: VU1 finished running (after E-bit) and is only draining
            // XGKICK PATH1 (and/or at most 4 cycles of FMAC tail). Stream all
            // remaining XGKICK quadwords straight into the sink in one loop!
            if IS_VU1
                && !vu.running
                && !vu.e_delay
                && !vu.fdiv.busy
                && !vu.efu.busy
                && let Some(sink) = path1_sink.as_mut()
            {
                // Drain any <= 4-cycle FMAC tail first.
                while vu.at < to && vu.fmac.is_active() {
                    vu.fmac.tick(&mut vu.mac_flags, &mut vu.clip_flags, &mut vu.status_flags);
                    if vu.xgkick.active {
                        let spent = vu.xgkick.stream_direct_bytes(&vu.data, 1, &mut *sink);
                        if spent == 0 && vu.xgkick.active {
                            vu.signals.gif_path1_ready = false;
                        }
                    }
                    vu.at += 1;
                }
                if vu.at >= to {
                    break;
                }
                if vu.xgkick.active {
                    let budget = to.saturating_sub(vu.at);
                    let spent = vu.xgkick.stream_direct_bytes(&vu.data, budget, &mut *sink);
                    vu.at += spent;
                    if vu.xgkick.active && vu.at < to {
                        // Backpressured by GIF PATH1; advance clock in O(1).
                        vu.signals.gif_path1_ready = false;
                        vu.at = to;
                    }
                    continue;
                }
                if !matches!(stop_mode, StopMode::VifReady { .. }) {
                    vu.at = to;
                }
                break;
            }

            // Fast-path XGKICK double-kick stall: stream xgkick directly without
            // full VU instruction fetch/decode when no other pipelines are busy.
            if IS_VU1
                && vu.xgkick.stall_after_second
                && !vu.fmac.is_active()
                && !vu.fdiv.busy
                && !vu.efu.busy
            {
                if let Some(sink) = path1_sink.as_mut() {
                    while vu.at < to && vu.xgkick.stall_after_second {
                        let spent = vu.xgkick.stream_direct_bytes(&vu.data, 1, &mut *sink);
                        if spent == 0 {
                            vu.signals.gif_path1_ready = false;
                            vu.at = to;
                            break;
                        }
                        vu.at += spent;
                    }
                    continue;
                }
                if !vu.signals.gif_path1_ready
                    || usize::from(vu.xgkick.out_len) >= ps2_vu::pipeline::PATH1_QUEUE_QWORDS
                {
                    // Stalled waiting for GIF PATH1 drain; advance clock in O(1)!
                    vu.at = to;
                    break;
                }
                while vu.at < to
                    && vu.xgkick.stall_after_second
                    && usize::from(vu.xgkick.out_len) < ps2_vu::pipeline::PATH1_QUEUE_QWORDS
                {
                    vu.xgkick.tick(&vu.data, true);
                    vu.at += 1;
                }
                continue;
            }

            // Use the exact interpreter for non-running pipelines, pending E-bit
            // delay slots, branch delay slots, or XGKICK double-kick stall.
            if !vu.running
                || vu.e_delay
                || vu.branch_pending
                || (IS_VU1 && vu.xgkick.stall_after_second)
            {
                vu.step_one_cycle();
                if IS_VU1
                    && vu.xgkick.out_len > 0
                    && let Some(sink) = path1_sink.as_mut()
                {
                    let _ = vu.xgkick.stream_direct_bytes(&vu.data, 0, &mut *sink);
                }
                self.stats.interp_cycles += 1;
                continue;
            }

            if !ctx_ptrs_ready {
                if self.cached_code_gen != vu.code_gen.0 || self.programs.is_empty() {
                    self.select_or_create_program(&vu.code);
                    self.cached_code_gen = vu.code_gen.0;
                }
                vu.vf[0] = [POS_ZERO, POS_ZERO, POS_ZERO, ONE];
                vu.vi[0] = 0;
                let ctx = &mut *self.ctx;
                ctx.vf_ptr = vu.vf.as_mut_ptr();
                ctx.vi_ptr = vu.vi.as_mut_ptr();
                ctx.data_ptr = vu.data.as_mut_ptr();
                ctx.acc_ptr = &raw mut vu.acc;
                ctx.limit = to;
                ctx_ptrs_ready = true;
            }

            let has_pending_status = (vu.fmac.flags[0].cycles_left > 0
                && vu.fmac.flags[0].update_status)
                || (vu.fmac.flags[1].cycles_left > 0 && vu.fmac.flags[1].update_status)
                || (vu.fmac.flags[2].cycles_left > 0 && vu.fmac.flags[2].update_status)
                || (vu.fmac.flags[3].cycles_left > 0 && vu.fmac.flags[3].update_status);
            if !self.active_reads_status && has_pending_status {
                vu.step_one_cycle();
                if IS_VU1
                    && vu.xgkick.out_len > 0
                    && let Some(sink) = path1_sink.as_mut()
                {
                    let _ = vu.xgkick.stream_direct_bytes(&vu.data, 0, &mut *sink);
                }
                self.stats.interp_cycles += 1;
                continue;
            }

            let tpc = (vu.tpc & self.code_mask) as usize;
            let slot = tpc >> 3;
            let mut ptr = self.programs[self.active_prog].dispatch[slot];
            if ptr == self.exit_uncompiled_trampoline {
                ptr = self.compile_block(&vu.code, tpc as u16);
            }
            if ptr == self.exit_interp_trampoline {
                self.stats.last_interp_tpc = tpc as u16;
                self.stats.last_interp_lower = u32::from_le_bytes([
                    vu.code[tpc],
                    vu.code[tpc + 1],
                    vu.code[tpc + 2],
                    vu.code[tpc + 3],
                ]);
                self.stats.last_interp_upper = u32::from_le_bytes([
                    vu.code[tpc + 4],
                    vu.code[tpc + 5],
                    vu.code[tpc + 6],
                    vu.code[tpc + 7],
                ]);
                vu.step_one_cycle();
                if IS_VU1
                    && vu.xgkick.out_len > 0
                    && let Some(sink) = path1_sink.as_mut()
                {
                    let _ = vu.xgkick.stream_direct_bytes(&vu.data, 0, &mut *sink);
                }
                self.stats.interp_cycles += 1;
                continue;
            }
            let (_, stall) = entry_stall_with_mask(
                vu,
                tpc as u16,
                self.programs[self.active_prog].entry_reads[slot],
            );
            if vu.at + stall >= to {
                vu.step_one_cycle();
                if IS_VU1
                    && vu.xgkick.out_len > 0
                    && let Some(sink) = path1_sink.as_mut()
                {
                    let _ = vu.xgkick.stream_direct_bytes(&vu.data, 0, &mut *sink);
                }
                self.stats.interp_cycles += 1;
                continue;
            }
            if vu.at + stall + u64::from(self.programs[self.active_prog].block_cycles[slot]) > to {
                let mut sptr = self.programs[self.active_prog].short_dispatch[slot];
                if sptr == self.exit_near_limit_trampoline {
                    sptr = self.compile_block_inner(&vu.code, tpc as u16, true);
                }
                if sptr == self.exit_interp_trampoline {
                    vu.step_one_cycle();
                    if IS_VU1
                        && vu.xgkick.out_len > 0
                        && let Some(sink) = path1_sink.as_mut()
                    {
                        let _ = vu.xgkick.stream_direct_bytes(&vu.data, 0, &mut *sink);
                    }
                    self.stats.interp_cycles += 1;
                    continue;
                }
                ptr = sptr;
            }

            let start_at = vu.at;
            let fdiv_ready_at = if vu.fdiv.busy {
                start_at.saturating_add(u64::from(vu.fdiv.cycles_left))
            } else {
                u64::MAX
            };
            let efu_ready_at = if IS_VU1 && vu.efu.busy {
                start_at.saturating_add(u64::from(vu.efu.cycles_left))
            } else {
                u64::MAX
            };

            let track_mac = self.active_reads_mac || self.active_reads_status;
            let track_status = self.active_reads_status;
            let fmac_flags_drained;
            {
                let ctx = &mut *self.ctx;
                ctx.cycles = start_at + stall;
                ctx.fdiv_ready_at = fdiv_ready_at;
                if IS_VU1 {
                    ctx.efu_ready_at = efu_ready_at;
                }

                // Transfer any pending 4-cycle FMAC CLIP (and MAC when tracked)
                // updates into the JIT FIFOs (newest at slot 0, oldest at highest
                // occupied slot). Fast 4-byte OR check skips `hazards` entirely.
                let any_flags = (vu.fmac.flags[0].cycles_left
                    | vu.fmac.flags[1].cycles_left
                    | vu.fmac.flags[2].cycles_left
                    | vu.fmac.flags[3].cycles_left)
                    != 0;
                if any_flags {
                    let mut pending_clips = [(0u8, 0u8); 4];
                    let mut n_clips = 0usize;
                    let mut pending_macs = [(0u8, 0u32); 4];
                    let mut n_macs = 0usize;
                    let mut any_left = false;
                    for f in &mut vu.fmac.flags {
                        if f.cycles_left > 0 {
                            if f.update_clip {
                                pending_clips[n_clips] = (f.cycles_left, f.clip_bits & 0x3F);
                                n_clips += 1;
                                f.update_clip = false;
                            }
                            if track_mac && (f.update_mac || (track_status && f.update_status)) {
                                let mut encoded =
                                    if f.update_mac { u32::from(f.mac) } else { MAC_ENTRY_NO_MAC };
                                if track_status && f.update_status {
                                    encoded |= MAC_ENTRY_FSSET
                                        | (u32::from(f.status_sticky & 0x0FC0) << 16);
                                }
                                pending_macs[n_macs] = (f.cycles_left, encoded);
                                n_macs += 1;
                                f.update_mac = false;
                                if track_status {
                                    f.update_status = false;
                                    f.status_sticky = 0;
                                }
                            }
                            if !f.update_mac && !f.update_clip && !f.update_status {
                                f.cycles_left = 0;
                            } else {
                                any_left = true;
                            }
                        }
                    }
                    fmac_flags_drained = !any_left;
                    if n_clips > 0 {
                        // Tiny inline descending insertion sort (at most 4 items).
                        for i in 1..n_clips {
                            let cur = pending_clips[i];
                            let mut j = i;
                            while j > 0 && pending_clips[j - 1].0 < cur.0 {
                                pending_clips[j] = pending_clips[j - 1];
                                j -= 1;
                            }
                            pending_clips[j] = cur;
                        }
                        ctx.clip_p_at = [u64::MAX; 4];
                        ctx.clip_p_bits = [0; 4];
                        for (i, &(rem, bits)) in pending_clips.iter().take(n_clips).enumerate() {
                            ctx.clip_p_at[i] = start_at.saturating_add(u64::from(rem));
                            ctx.clip_p_bits[i] = u32::from(bits);
                        }
                    }
                    if n_macs > 0 {
                        for i in 1..n_macs {
                            let cur = pending_macs[i];
                            let mut j = i;
                            while j > 0 && pending_macs[j - 1].0 < cur.0 {
                                pending_macs[j] = pending_macs[j - 1];
                                j -= 1;
                            }
                            pending_macs[j] = cur;
                        }
                        ctx.mac_p_at = [u64::MAX; 4];
                        ctx.mac_p_val = [0; 4];
                        for (i, &(rem, val)) in pending_macs.iter().take(n_macs).enumerate() {
                            ctx.mac_p_at[i] = start_at.saturating_add(u64::from(rem));
                            ctx.mac_p_val[i] = val;
                        }
                    }
                } else {
                    fmac_flags_drained = true;
                }

                ctx.q_and_flags[0] = vu.q;
                ctx.pending_q_and_flags[0] = vu.fdiv.pending_q;
                let flags = u32::from(vu.status_flags) & FDIV_FLAGS;
                ctx.q_and_flags[1] = flags;
                ctx.pending_q_and_flags[1] = if vu.fdiv.busy {
                    (flags & !FDIV_CURRENT)
                        | (u32::from(vu.fdiv.pending_invalid) * FDIV_INVALID)
                        | (u32::from(vu.fdiv.pending_div_zero) * FDIV_BY_ZERO)
                } else {
                    flags
                };
                if IS_VU1 {
                    ctx.p_reg = vu.p;
                    ctx.pending_p = vu.efu.pending_p;
                    ctx.vif_top = vu.signals.vif_top;
                } else {
                    ctx.interlock_released = u8::from(vu.interlock_released);
                }
                ctx.i_reg = vu.i;
                ctx.clip_flags = vu.clip_flags & 0x00FF_FFFF;
                if track_mac {
                    ctx.mac_flags = u32::from(vu.mac_flags);
                    if track_status {
                        ctx.status_flags = u32::from(vu.status_flags);
                    }
                }
                ctx.tpc = tpc as u32;
                ctx.br_target = 0;
                ctx.exit_reason = EXIT_LIMIT;
                ctx.vif_itop = vu.signals.vif_itop;
                if vu.vi_branch_delay_reg != 0 && stall == 0 {
                    ctx.vi_branch_delay_at = start_at;
                    ctx.vi_branch_delay_reg = vu.vi_branch_delay_reg;
                    ctx.vi_branch_delay_val = vu.vi_branch_delay_val;
                } else {
                    ctx.vi_branch_delay_at = u64::MAX;
                    ctx.vi_branch_delay_reg = 0;
                    ctx.vi_branch_delay_val = 0;
                }
                ctx.branch_pending = 0;
            }

            let mut start_at = start_at;
            loop {
                self.stats.entries += 1;
                if IS_VU1 && self.fast_math {
                    self.ctx.xgkick_pipe_ptr = (&raw mut vu.xgkick).cast::<()>();
                    self.ctx.xgkick_ready_ptr = &raw mut vu.signals.gif_path1_ready;
                    self.ctx.xgkick_data_len = vu.data.len();
                    if let Some(sink) = path1_sink.as_mut() {
                        self.ctx.xgkick_sink_fn = invoke_path1_sink::<F> as *const () as *const u8;
                        self.ctx.xgkick_sink_data = (sink as *mut F).cast::<()>();
                    } else {
                        self.ctx.xgkick_sink_fn = core::ptr::null();
                        self.ctx.xgkick_sink_data = core::ptr::null_mut();
                    }
                }
                let ctx_ptr: *mut VuJitContext = &mut *self.ctx;
                // SAFETY: `enter_fn` and `ptr` are valid x86_64/SSE2 machine code in
                // `self.code`, and all pointers inside `ctx_ptr` remain uniquely
                // borrowed and valid until `enter_fn` returns synchronously.
                unsafe {
                    (self.enter_fn)(ctx_ptr, ptr);
                }
                if IS_VU1 && self.fast_math {
                    self.ctx.xgkick_pipe_ptr = core::ptr::null_mut();
                    self.ctx.xgkick_ready_ptr = core::ptr::null_mut();
                    self.ctx.xgkick_data_len = 0;
                    self.ctx.xgkick_sink_fn = core::ptr::null();
                    self.ctx.xgkick_sink_data = core::ptr::null_mut();
                }

                let end_at = self.ctx.cycles;
                let delta = end_at.saturating_sub(start_at);
                let reason = self.ctx.exit_reason;

                // Fast-path VU1 `EXIT_XGKICK` re-entry: stream elapsed + kick cycle
                // and jump straight back into compiled code without tearing down/reloading
                // `ctx` state (`q`, `i`, `clip_flags`, `fdiv`, `vif_itop`, `vif_top`).
                let mut xgkick_handled = false;
                if IS_VU1 && reason == EXIT_XGKICK && end_at < to {
                    if delta > 0 && vu.fmac.is_active() {
                        if track_mac {
                            vu.fmac.advance_by(delta, &mut 0u16, &mut 0u32, &mut 0u16);
                        } else {
                            vu.fmac.advance_by(
                                delta,
                                &mut vu.mac_flags,
                                &mut 0u32,
                                &mut vu.status_flags,
                            );
                        }
                    }
                    let pre_kick_cycles = delta.saturating_sub(1);
                    if vu.xgkick.active && pre_kick_cycles > 0 {
                        if let Some(sink) = path1_sink.as_mut() {
                            let spent = vu.xgkick.stream_direct_bytes(
                                &vu.data,
                                pre_kick_cycles,
                                &mut *sink,
                            );
                            if spent < pre_kick_cycles && vu.xgkick.active {
                                vu.signals.gif_path1_ready = false;
                            }
                        } else {
                            for _ in 0..pre_kick_cycles {
                                if !vu.xgkick.active {
                                    break;
                                }
                                vu.xgkick.tick(&vu.data, vu.signals.gif_path1_ready);
                            }
                        }
                    }
                    vu.xgkick.kick(self.ctx.xgkick_addr);
                    if vu.xgkick.active {
                        if let Some(sink) = path1_sink.as_mut() {
                            let spent = vu.xgkick.stream_direct_bytes(&vu.data, 1, &mut *sink);
                            if spent == 0 && vu.xgkick.active {
                                vu.signals.gif_path1_ready = false;
                            }
                        } else {
                            vu.xgkick.tick(&vu.data, vu.signals.gif_path1_ready);
                        }
                    }
                    self.take_exit_writes(vu, end_at);
                    let next_tpc = (self.ctx.tpc as u16) & self.code_mask;
                    let next_slot = usize::from(next_tpc >> 3);
                    let (_, stall) = entry_stall_with_mask(
                        vu,
                        next_tpc,
                        self.programs[self.active_prog].entry_reads[next_slot],
                    );
                    if !vu.xgkick.stall_after_second && end_at + stall < to {
                        let mut next_ptr = self.programs[self.active_prog].dispatch[next_slot];
                        if next_ptr == self.exit_uncompiled_trampoline {
                            next_ptr = self.compile_block(&vu.code, next_tpc);
                        }
                        if next_ptr != self.exit_interp_trampoline {
                            let resume_at = end_at + stall;
                            let target_ptr = if resume_at.saturating_add(u64::from(
                                self.programs[self.active_prog].block_cycles[next_slot],
                            )) <= to
                            {
                                next_ptr
                            } else {
                                let mut sptr =
                                    self.programs[self.active_prog].short_dispatch[next_slot];
                                if sptr == self.exit_near_limit_trampoline {
                                    sptr = self.compile_block_inner(&vu.code, next_tpc, true);
                                }
                                sptr
                            };
                            if target_ptr != self.exit_interp_trampoline {
                                ptr = target_ptr;
                                start_at = end_at;
                                self.ctx.cycles = resume_at;
                                self.ctx.tpc = u32::from(next_tpc);
                                self.ctx.exit_reason = EXIT_LIMIT;
                                continue;
                            }
                        }
                    }
                    xgkick_handled = true;
                }

                vu.at = end_at;
                vu.tpc = (self.ctx.tpc as u16) & self.code_mask;
                vu.q = self.ctx.q_and_flags[0];
                vu.i = self.ctx.i_reg;
                vu.clip_flags = self.ctx.clip_flags & 0x00FF_FFFF;
                if !IS_VU1 {
                    vu.interlock_released = self.ctx.interlock_released != 0;
                }
                if self.ctx.branch_pending != 0 {
                    vu.branch_pending = true;
                    vu.branch_target = (self.ctx.br_target as u16) & self.code_mask;
                    self.ctx.branch_pending = 0;
                }
                if reason != EXIT_EBIT_DONE && self.ctx.vi_branch_delay_at == end_at {
                    vu.vi_branch_delay_reg = self.ctx.vi_branch_delay_reg;
                    vu.vi_branch_delay_val = self.ctx.vi_branch_delay_val;
                } else {
                    vu.vi_branch_delay_reg = 0;
                    vu.vi_branch_delay_val = 0;
                }
                self.ctx.vi_branch_delay_at = u64::MAX;

                // Sync FDIV pipeline completion state back to `vu.fdiv`.
                let fdiv_at = self.ctx.fdiv_ready_at;
                self.ctx.fdiv_ready_at = u64::MAX;
                let mut fdiv_commit_pending = false;
                if fdiv_at == u64::MAX {
                    vu.fdiv.busy = false;
                    vu.fdiv.cycles_left = 0;
                } else if fdiv_at <= end_at {
                    vu.fdiv.busy = false;
                    vu.fdiv.cycles_left = 0;
                    fdiv_commit_pending = true;
                } else {
                    vu.fdiv.busy = true;
                    vu.fdiv.pending_q = self.ctx.pending_q_and_flags[0];
                    vu.fdiv.pending_invalid =
                        self.ctx.pending_q_and_flags[1] & FDIV_CURRENT & FDIV_INVALID != 0;
                    vu.fdiv.pending_div_zero =
                        self.ctx.pending_q_and_flags[1] & FDIV_CURRENT & FDIV_BY_ZERO != 0;
                    vu.fdiv.cycles_left = (fdiv_at - end_at).min(255) as u8;
                }

                vu.status_flags =
                    (vu.status_flags & !FDIV_FLAGS as u16) | self.ctx.q_and_flags[1] as u16;
                let commit_fdiv = |vu: &mut Vu, ctx: &VuJitContext, pending: &mut bool| {
                    if *pending {
                        vu.q = ctx.pending_q_and_flags[0];
                        let cur = ctx.pending_q_and_flags[1] as u16 & FDIV_CURRENT as u16;
                        vu.status_flags =
                            (vu.status_flags & !(FDIV_CURRENT as u16)) | cur | (cur << 6);
                        *pending = false;
                    }
                };

                // Sync VU1 EFU pipeline completion state back to `vu.efu`.
                if IS_VU1 {
                    vu.p = self.ctx.p_reg;
                    if self.ctx.efu_ready_at == u64::MAX {
                        vu.efu.busy = false;
                        vu.efu.cycles_left = 0;
                    } else if self.ctx.efu_ready_at <= end_at {
                        vu.p = self.ctx.pending_p;
                        vu.efu.busy = false;
                        vu.efu.cycles_left = 0;
                    } else {
                        vu.efu.busy = true;
                        vu.efu.pending_p = self.ctx.pending_p;
                        vu.efu.cycles_left = (self.ctx.efu_ready_at - end_at).min(255) as u8;
                    }
                }

                // Advance any remaining FMAC hazard or untracked MAC-flag slots.
                if !xgkick_handled && delta > 0 {
                    let any_haz = (vu.fmac.hazards[0].cycles_left
                        | vu.fmac.hazards[1].cycles_left
                        | vu.fmac.hazards[2].cycles_left
                        | vu.fmac.hazards[3].cycles_left
                        | vu.fmac.hazards[4].cycles_left
                        | vu.fmac.hazards[5].cycles_left)
                        != 0;
                    if any_haz || !fmac_flags_drained {
                        if track_mac {
                            vu.fmac.advance_by(delta, &mut 0u16, &mut 0u32, &mut 0u16);
                        } else {
                            vu.fmac.advance_by(
                                delta,
                                &mut vu.mac_flags,
                                &mut 0u32,
                                &mut vu.status_flags,
                            );
                        }
                    }
                }

                self.take_exit_writes(vu, end_at);

                // Drain 4-cycle JIT MAC/Status FIFO when tracked (oldest slot 3 down to 0).
                let mut next_flag_slot = 0usize;
                if track_mac {
                    vu.mac_flags = self.ctx.mac_flags as u16;
                    if track_status {
                        vu.status_flags = (vu.status_flags & FDIV_FLAGS as u16)
                            | (self.ctx.status_flags as u16 & !FDIV_FLAGS as u16);
                    }
                    if self.ctx.mac_p_at[0] != u64::MAX {
                        for k in (0..4).rev() {
                            let at = self.ctx.mac_p_at[k];
                            if at == u64::MAX {
                                continue;
                            }
                            let raw = self.ctx.mac_p_val[k];
                            let has_mac = (raw & MAC_ENTRY_NO_MAC) == 0;
                            let val = raw as u16;
                            let has_status = (raw & MAC_ENTRY_FSSET) != 0;
                            let sticky = ((raw >> 16) as u16) & 0x0FC0;
                            if at <= end_at {
                                if fdiv_commit_pending && fdiv_at < at {
                                    commit_fdiv(vu, &self.ctx, &mut fdiv_commit_pending);
                                }
                                if has_mac {
                                    vu.mac_flags = val;
                                    if track_status {
                                        update_status_from_mac(&mut vu.status_flags, val);
                                    }
                                }
                                if has_status && track_status {
                                    vu.status_flags = (vu.status_flags & 0x003F) | sticky;
                                }
                                if fdiv_commit_pending && fdiv_at == at {
                                    commit_fdiv(vu, &self.ctx, &mut fdiv_commit_pending);
                                }
                            } else {
                                let rem = (at - end_at).min(4) as u8;
                                if fmac_flags_drained && next_flag_slot < 4 {
                                    let slot = &mut vu.fmac.flags[next_flag_slot];
                                    slot.cycles_left = rem;
                                    slot.update_mac = has_mac;
                                    slot.mac = if has_mac { val } else { 0 };
                                    slot.update_clip = false;
                                    slot.clip_bits = 0;
                                    slot.update_status = has_status && track_status;
                                    slot.status_sticky =
                                        if has_status && track_status { sticky } else { 0 };
                                    next_flag_slot += 1;
                                } else {
                                    let idx = vu
                                        .fmac
                                        .flags
                                        .iter()
                                        .position(|e| {
                                            e.cycles_left == rem
                                                && (!has_mac || !e.update_mac)
                                                && (!(has_status && track_status)
                                                    || !e.update_status)
                                        })
                                        .or_else(|| {
                                            vu.fmac.flags.iter().position(|e| e.cycles_left == 0)
                                        });
                                    if let Some(idx) = idx {
                                        let slot = &mut vu.fmac.flags[idx];
                                        slot.cycles_left = rem;
                                        if has_mac {
                                            slot.update_mac = true;
                                            slot.mac = val;
                                        }
                                        if has_status && track_status {
                                            slot.update_status = true;
                                            slot.status_sticky = sticky;
                                        }
                                    }
                                }
                            }
                        }
                        self.ctx.mac_p_at = [u64::MAX; 4];
                        self.ctx.mac_p_val = [0; 4];
                    }
                }
                commit_fdiv(vu, &self.ctx, &mut fdiv_commit_pending);

                // Drain 4-cycle JIT CLIP FIFO (oldest slot 3 down to newest slot 0):
                // commit entries due by `end_at` and return future entries to `vu.fmac`.
                if self.ctx.clip_p_at[0] != u64::MAX {
                    for k in (0..4).rev() {
                        let at = self.ctx.clip_p_at[k];
                        if at == u64::MAX {
                            continue;
                        }
                        let bits = (self.ctx.clip_p_bits[k] & 0x3F) as u8;
                        if at <= end_at {
                            vu.clip_flags = ((vu.clip_flags << 6) | u32::from(bits)) & 0x00FF_FFFF;
                        } else {
                            let rem = (at - end_at).min(4) as u8;
                            if fmac_flags_drained {
                                if let Some(slot) = vu.fmac.flags[..next_flag_slot]
                                    .iter_mut()
                                    .find(|e| e.cycles_left == rem && !e.update_clip)
                                {
                                    slot.update_clip = true;
                                    slot.clip_bits = bits;
                                } else if next_flag_slot < 4 {
                                    let slot = &mut vu.fmac.flags[next_flag_slot];
                                    slot.cycles_left = rem;
                                    slot.update_mac = false;
                                    slot.mac = 0;
                                    slot.update_clip = true;
                                    slot.clip_bits = bits;
                                    slot.update_status = false;
                                    slot.status_sticky = 0;
                                    next_flag_slot += 1;
                                }
                            } else if let Some(idx) = vu
                                .fmac
                                .flags
                                .iter()
                                .position(|e| e.cycles_left == rem && !e.update_clip)
                                .or_else(|| vu.fmac.flags.iter().position(|e| e.cycles_left == 0))
                            {
                                let slot = &mut vu.fmac.flags[idx];
                                slot.cycles_left = rem;
                                slot.update_clip = true;
                                slot.clip_bits = bits;
                            }
                        }
                    }
                    // Keep `clip_p_at` clean (`[u64::MAX; 4]`) so normal entries without
                    // pending CLIP flags skip clearing it.
                    self.ctx.clip_p_at = [u64::MAX; 4];
                    self.ctx.clip_p_bits = [0; 4];
                }

                if xgkick_handled {
                    break;
                }

                // Advance active VU1 XGKICK streaming for the elapsed cycles.
                // On EXIT_XGKICK, `delta - 1` cycles elapsed before `kick()` and
                // 1 cycle elapses on the `XGKICK` cycle itself after `kick()`.
                if IS_VU1 && vu.xgkick.active {
                    let is_xgkick_exit = reason == EXIT_XGKICK;
                    let pre_kick_cycles =
                        if is_xgkick_exit { delta.saturating_sub(1) } else { delta };
                    if pre_kick_cycles > 0 {
                        if let Some(sink) = path1_sink.as_mut() {
                            let spent = vu.xgkick.stream_direct_bytes(
                                &vu.data,
                                pre_kick_cycles,
                                &mut *sink,
                            );
                            if spent < pre_kick_cycles && vu.xgkick.active {
                                vu.signals.gif_path1_ready = false;
                            }
                        } else {
                            for _ in 0..pre_kick_cycles {
                                if !vu.xgkick.active {
                                    break;
                                }
                                vu.xgkick.tick(&vu.data, vu.signals.gif_path1_ready);
                            }
                        }
                    }
                }

                match reason {
                    EXIT_LIMIT => return,
                    EXIT_UNCOMPILED => {
                        // Outer loop immediately compiles the target PC and re-enters JIT.
                    }
                    EXIT_XGKICK => {
                        if IS_VU1 {
                            vu.xgkick.kick(self.ctx.xgkick_addr);
                            if vu.xgkick.active {
                                if let Some(sink) = path1_sink.as_mut() {
                                    let spent =
                                        vu.xgkick.stream_direct_bytes(&vu.data, 1, &mut *sink);
                                    if spent == 0 && vu.xgkick.active {
                                        vu.signals.gif_path1_ready = false;
                                    }
                                } else {
                                    vu.xgkick.tick(&vu.data, vu.signals.gif_path1_ready);
                                }
                            }
                        }
                    }
                    EXIT_EBIT_DONE => {
                        vu.running = false;
                        vu.e_delay = false;
                        if let StopMode::Cop2Ready { wait_fdiv } = stop_mode
                            && (!wait_fdiv || !vu.fdiv.busy)
                        {
                            return;
                        }
                    }
                    EXIT_NEAR_LIMIT => {
                        // Fewer than `block_cycles[slot]` cycles remain before `to`;
                        // the outer loop immediately dispatches the step-checked
                        // `short_dispatch[slot]` block natively with zero interp steps.
                    }
                    EXIT_INTERP => {
                        if vu.at < to {
                            let itpc = (vu.tpc & self.code_mask) as usize;
                            self.stats.last_interp_tpc = itpc as u16;
                            self.stats.last_interp_lower = u32::from_le_bytes([
                                vu.code[itpc],
                                vu.code[itpc + 1],
                                vu.code[itpc + 2],
                                vu.code[itpc + 3],
                            ]);
                            self.stats.last_interp_upper = u32::from_le_bytes([
                                vu.code[itpc + 4],
                                vu.code[itpc + 5],
                                vu.code[itpc + 6],
                                vu.code[itpc + 7],
                            ]);
                            vu.step_one_cycle();
                            if IS_VU1
                                && vu.xgkick.out_len > 0
                                && let Some(sink) = path1_sink.as_mut()
                            {
                                let _ = vu.xgkick.stream_direct_bytes(&vu.data, 0, &mut *sink);
                            }
                            self.stats.interp_cycles += 1;
                        }
                    }
                    _ => return,
                }
                break;
            }
        }
    }

    fn compile_block(&mut self, code: &[u8], start_tpc: u16) -> *const u8 {
        self.compile_block_inner(code, start_tpc, false)
    }

    fn compile_block_inner(
        &mut self,
        code: &[u8],
        start_tpc: u16,
        step_checked: bool,
    ) -> *const u8 {
        if let Some(old) = self.code.make_room() {
            self.drop_part(&old);
        }

        let mask = self.code_mask;
        let is_vu1 = self.unit == Unit::Vu1;
        let fast_math = self.fast_math;
        let inline_xgkick = is_vu1 && fast_math;

        // Decode up to MAX_BLOCK_PAIRS instruction pairs starting at start_tpc.
        let mut pairs: [(u16, UpperCtrl, UpperOp, LowerOp); MAX_BLOCK_PAIRS] =
            [(0, UpperCtrl::default(), UpperOp::Nop, LowerOp::Nop); MAX_BLOCK_PAIRS];
        let mut count = 0usize;
        let mut ends_with_branch = false;
        let mut ends_with_xgkick = false;
        let mut ends_with_ebit = false;
        let mut stopped_interp = false;

        let mut pc = start_tpc;
        while count < MAX_BLOCK_PAIRS {
            let off = usize::from(pc);
            let lower_w =
                u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
            let upper_w =
                u32::from_le_bytes([code[off + 4], code[off + 5], code[off + 6], code[off + 7]]);
            let (ctrl, upper_opt) = decode_upper(upper_w);
            let upper = upper_opt.unwrap_or(UpperOp::Nop);
            let lower = if ctrl.i { LowerOp::Loi(lower_w) } else { decode_lower(lower_w) };

            if ctrl.d || ctrl.t || !can_inline_upper(upper) {
                stopped_interp = true;
                break;
            }
            if ctrl.e {
                // Inline E-bit pair + its delay-slot pair natively when both are inlineable.
                if count + 2 <= MAX_BLOCK_PAIRS
                    && !is_lower_branch(lower)
                    && can_inline_lower(lower, is_vu1, inline_xgkick)
                {
                    let ds_pc = pc.wrapping_add(8) & mask;
                    let ds_off = usize::from(ds_pc);
                    let ds_lw = u32::from_le_bytes([
                        code[ds_off],
                        code[ds_off + 1],
                        code[ds_off + 2],
                        code[ds_off + 3],
                    ]);
                    let ds_uw = u32::from_le_bytes([
                        code[ds_off + 4],
                        code[ds_off + 5],
                        code[ds_off + 6],
                        code[ds_off + 7],
                    ]);
                    let (ds_ctrl, ds_uopt) = decode_upper(ds_uw);
                    let ds_u = ds_uopt.unwrap_or(UpperOp::Nop);
                    let ds_l = if ds_ctrl.i { LowerOp::Loi(ds_lw) } else { decode_lower(ds_lw) };
                    if !ds_ctrl.d
                        && !ds_ctrl.t
                        && can_inline_upper(ds_u)
                        && !is_lower_branch(ds_l)
                        && can_inline_lower(ds_l, is_vu1, inline_xgkick)
                    {
                        pairs[count] = (pc, ctrl, upper, lower);
                        pairs[count + 1] = (ds_pc, ds_ctrl, ds_u, ds_l);
                        count += 2;
                        ends_with_ebit = true;
                        break;
                    }
                }
                stopped_interp = true;
                break;
            }
            if is_vu1 && !inline_xgkick && matches!(lower, LowerOp::XgKick { .. }) {
                pairs[count] = (pc, ctrl, upper, lower);
                count += 1;
                ends_with_xgkick = true;
                break;
            }
            if is_lower_branch(lower) {
                // Include branch + delay slot if delay slot fits and is inlineable.
                if count + 2 <= MAX_BLOCK_PAIRS {
                    let ds_pc = pc.wrapping_add(8) & mask;
                    let ds_off = usize::from(ds_pc);
                    let ds_lw = u32::from_le_bytes([
                        code[ds_off],
                        code[ds_off + 1],
                        code[ds_off + 2],
                        code[ds_off + 3],
                    ]);
                    let ds_uw = u32::from_le_bytes([
                        code[ds_off + 4],
                        code[ds_off + 5],
                        code[ds_off + 6],
                        code[ds_off + 7],
                    ]);
                    let (ds_ctrl, ds_uopt) = decode_upper(ds_uw);
                    let ds_u = ds_uopt.unwrap_or(UpperOp::Nop);
                    let ds_l = if ds_ctrl.i { LowerOp::Loi(ds_lw) } else { decode_lower(ds_lw) };
                    pairs[count] = (pc, ctrl, upper, lower);
                    pairs[count + 1] = (ds_pc, ds_ctrl, ds_u, ds_l);
                    count += 2;
                    ends_with_branch = true;
                } else {
                    stopped_interp = true;
                }
                break;
            }
            if !can_inline_lower(lower, is_vu1, inline_xgkick) {
                stopped_interp = true;
                break;
            }
            pairs[count] = (pc, ctrl, upper, lower);
            count += 1;
            pc = pc.wrapping_add(8) & mask;
        }

        let slot = usize::from(start_tpc >> 3);
        if count == 0 {
            let prog = &mut self.programs[self.active_prog];
            if step_checked {
                prog.short_dispatch[slot] = self.exit_interp_trampoline;
            } else {
                prog.dispatch[slot] = self.exit_interp_trampoline;
                prog.block_cycles[slot] = 0;
            }
            return self.exit_interp_trampoline;
        }

        self.asm.clear();
        let mut slow_exits: Vec<(Label, u16, i32, u32, u16, VfSnap)> = Vec::new();
        let mut colds: Vec<ColdFloat> = Vec::new();
        let mut stall_limit_exits: Vec<LimitExitEntry> = Vec::new();
        // `(label, pc_at, slot, delay_fallthrough, commit_fdiv, dirty_vf, dirty_vi, vf_snap)`
        let mut fdiv_near_limit_exits: Vec<FdivNearLimitExitEntry> = Vec::new();
        let mut mid_limit_exits: Vec<LimitExitEntry> = Vec::new();
        let mut pending_links: Vec<VuPendingLink> = Vec::new();

        // From here on `pairs` has a slot for each cycle: a stall is an empty pair at the
        // address of the pair that waits.
        let schedule = Schedule::new(&pairs[..count]);
        let release_at_end = (!is_vu1 && ends_with_ebit)
            .then(|| release_at_end(&pairs[..count], &schedule))
            .flatten();
        let body_len = if ends_with_branch || ends_with_ebit {
            schedule.at[count - 2]
        } else if ends_with_xgkick {
            schedule.at[count - 1]
        } else {
            schedule.pairs.len()
        };
        let pairs = &schedule.pairs[..];
        let count = pairs.len();
        let last_pc = pairs[count - 1].0;

        // Detect direct self-loops (conditional/unconditional branch back to `start_tpc`
        // with inlineable non-E-bit delay slot) so loop back-edges jump directly without
        // an indirect dispatch lookup and keep loop-invariant VF rows pinned in Xmm12..Xmm15.
        let is_self_loop = if !step_checked && ends_with_branch {
            let (br_pc, _, _, br_lower) = pairs[body_len];
            let (_, ds_ctrl, ds_upper, ds_lower) = pairs[count - 1];
            let ds_ok = !ds_ctrl.e
                && !ds_ctrl.d
                && !ds_ctrl.t
                && can_inline_upper(ds_upper)
                && !is_lower_branch(ds_lower)
                && can_inline_lower(ds_lower, is_vu1, inline_xgkick);
            ds_ok && static_branch_target(br_lower, br_pc, mask) == Some(start_tpc)
        } else {
            false
        };

        let prog_reads_mac = self.programs[self.active_prog].code_reads_mac;
        let prog_reads_status = self.programs[self.active_prog].code_reads_status;
        let prog_has_fsset = self.programs[self.active_prog].code_has_fsset;
        let (reaches_mac, reaches_status) = block_can_reach_flag_read(
            code,
            start_tpc,
            mask,
            is_vu1,
            prog_reads_mac,
            prog_reads_status,
            prog_has_fsset,
        );
        // For VU1 blocks ending with E-bit, no successor executes in the same
        // microprogram so exit-live MAC flags are dead unless a flag reader exists
        // inside this block itself.
        let exit_reaches_mac = if !is_vu1 {
            true
        } else if !reaches_mac || ends_with_ebit {
            false
        } else if is_self_loop {
            let body_has_fm = pairs[..count].iter().any(|p| {
                matches!(p.3, LowerOp::Fmand { .. } | LowerOp::Fmeq { .. } | LowerOp::Fmor { .. })
            });
            if body_has_fm {
                true
            } else {
                let fallthrough_tpc = last_pc.wrapping_add(8) & mask;
                block_can_reach_flag_read(
                    code,
                    fallthrough_tpc,
                    mask,
                    is_vu1,
                    prog_reads_mac,
                    prog_reads_status,
                    prog_has_fsset,
                )
                .0
            }
        } else {
            true
        };
        let branch_ds_inlineable = if ends_with_branch {
            let (_, ds_ctrl, ds_upper, ds_lower) = pairs[count - 1];
            !ds_ctrl.e
                && !ds_ctrl.d
                && !ds_ctrl.t
                && can_inline_upper(ds_upper)
                && !is_lower_branch(ds_lower)
                && can_inline_lower(ds_lower, is_vu1, inline_xgkick)
        } else {
            false
        };
        let effective_count =
            if ends_with_branch && !branch_ds_inlineable { body_len + 1 } else { count };
        let any_mac = (step_checked && exit_reaches_mac) || !schedule.undo.is_empty();
        let mut mac_modes = if any_mac && reaches_mac && !reaches_status {
            let mut m = [MacTrackMode::None; MAX_BLOCK_CYCLES];
            for (k, mode) in m.iter_mut().enumerate().take(effective_count) {
                if is_fmac_upper(pairs[k].2) {
                    *mode = MacTrackMode::MacOnly;
                }
            }
            m
        } else {
            compute_block_mac_modes(
                &pairs[..effective_count],
                reaches_mac,
                reaches_status,
                exit_reaches_mac,
                ends_with_ebit.then_some(body_len),
            )
        };
        let commit_status = reaches_status;
        if !step_checked && !any_mac && !reaches_status {
            let ebit_at = ends_with_ebit.then_some(body_len);
            place_mac_flags(&pairs[..effective_count], ebit_at, &mut mac_modes);
        }

        let mut undo_hazard_writer: Option<usize> = None;
        let br_hazard = if ends_with_branch && pairs[body_len].3.is_cond_branch() {
            let br_lower = pairs[body_len].3;
            if body_len == 0 {
                BranchViHazard::Dynamic(0)
            } else if let Some(r) = vi_branch_hazard_reg_for(pairs[body_len - 1].3, is_vu1) {
                if cond_branch_reads(br_lower, r) {
                    BranchViHazard::Static(r)
                } else {
                    BranchViHazard::None
                }
            } else if !schedule.undo.is_empty() {
                // Check if an FMAC stall right before `body_len` can be collapsed
                // to 0 cycles by `Schedule::undo` after a preceding FDIV/EFU wait.
                let mut k = body_len;
                let mut has_undo = false;
                while k > 0
                    && matches!(pairs[k - 1].2, UpperOp::Nop)
                    && matches!(pairs[k - 1].3, LowerOp::Nop)
                {
                    k -= 1;
                    if schedule.undo.iter().any(|u| u.0 == k) {
                        has_undo = true;
                    }
                }
                if has_undo
                    && k > 0
                    && let Some(r) = vi_branch_hazard_reg_for(pairs[k - 1].3, is_vu1)
                    && cond_branch_reads(br_lower, r)
                {
                    undo_hazard_writer = Some(k - 1);
                    BranchViHazard::Dynamic(body_len as i32)
                } else {
                    BranchViHazard::None
                }
            } else {
                BranchViHazard::None
            }
        } else {
            BranchViHazard::None
        };

        let mut record_vi_delay = [None; MAX_BLOCK_CYCLES];
        for (idx, slot_rec) in record_vi_delay.iter_mut().enumerate().take(effective_count) {
            if let Some(r) = vi_branch_hazard_reg_for(pairs[idx].3, is_vu1) {
                let needed = (step_checked && !(ends_with_ebit && idx + 1 == effective_count))
                    || (ends_with_branch
                        && br_hazard == BranchViHazard::Static(r)
                        && idx + 1 == body_len)
                    || undo_hazard_writer == Some(idx)
                    || (!ends_with_ebit && !ends_with_xgkick && idx + 1 == effective_count);
                if needed {
                    *slot_rec = Some(r);
                }
            }
        }

        let wide_xmm = fast_math && self.asm.avx2;
        let alloc = select_block_alloc(
            &pairs[..effective_count],
            &record_vi_delay[..effective_count],
            is_self_loop,
            step_checked,
            wide_xmm,
        );
        let mut vfc = VuVfCache::new(&alloc, wide_xmm);
        let mut dirty_vf: u32 = if is_self_loop { alloc.vf_written_mask } else { 0 };
        let mut dirty_vi: u16 = if is_self_loop { alloc.vi_written_mask } else { 0 };
        let lbl_near_limit = self.asm.new_label();
        if !step_checked {
            // Guard against overshooting `limit` (`R14`): if fewer than
            // `effective_count` cycles remain (`R13 + effective_count > R14`),
            // exit with `EXIT_NEAR_LIMIT` before loading pinned regs so `vu.at`
            // never exceeds the caller's `to` boundary.
            self.asm.lea_mem(Reg::Rax, Reg::R13, effective_count as i32);
            self.asm.cmp_rr64(Reg::Rax, Reg::R14);
            self.asm.jcc(Cc::A, lbl_near_limit);
        } else {
            // Track exact remaining cycle budget (`R8 = R14 - R13 >= 1`) so
            // partial-slice tails finish natively at `vu.at == to`.
            self.asm.mov_rr64(Reg::R8, Reg::R14);
            self.asm.sub_rr64(Reg::R8, Reg::R13);
        }
        for &(reg, xmm, _written, live_in) in alloc.vf_entries() {
            if live_in || is_self_loop {
                self.asm.movups_xm(xmm, Reg::Rbx, vf_off(reg));
            }
        }
        for &(reg, hreg, _written, live_in) in alloc.vi_entries() {
            if live_in || is_self_loop {
                self.asm.movzx_rm16(hreg, Reg::R12, vi_off(reg));
            }
        }
        let lbl_loop_head = self.asm.new_label();
        if is_self_loop {
            self.asm.bind(lbl_loop_head);
        }

        for (idx, &(cur_pc, ctrl, upper, lower)) in pairs.iter().enumerate().take(body_len) {
            schedule.emit_wait(&mut self.asm, idx, step_checked);
            emit_pair(
                &mut self.asm,
                upper,
                lower,
                cur_pc,
                idx as i32,
                (effective_count - idx) as i32,
                step_checked,
                None,
                record_vi_delay[idx],
                self.data_qw_mask,
                is_vu1,
                fast_math,
                mac_modes[idx],
                commit_status,
                &alloc,
                &mut dirty_vf,
                &mut dirty_vi,
                &mut vfc,
                &mut colds,
                &mut stall_limit_exits,
                &mut fdiv_near_limit_exits,
            );
            if !is_vu1 && ctrl.m {
                self.asm.mov_mi8(Reg::Rbp, OFF_INTERLOCK_RELEASED, 1);
            }
            if step_checked
                && (idx + 1 < body_len
                    || ends_with_ebit
                    || ends_with_xgkick
                    || ends_with_branch
                    || stopped_interp)
            {
                let lbl_mid = self.asm.new_label();
                let next_pc = pairs.get(idx + 1).map_or(cur_pc.wrapping_add(8) & mask, |p| p.0);
                mid_limit_exits.push((
                    lbl_mid,
                    next_pc,
                    idx + 1,
                    None,
                    dirty_vf,
                    dirty_vi,
                    vfc.dirty_snapshot(),
                ));
                self.asm.sub_ri64(Reg::R8, 1);
                self.asm.jcc(Cc::E, lbl_mid);
            }
        }

        if ends_with_ebit {
            let e_idx = body_len;
            let (e_pc, e_ctrl, e_upper, e_lower) = pairs[e_idx];
            let ds_idx = count - 1;
            let (ds_pc, ds_ctrl, ds_upper, ds_lower) = pairs[ds_idx];
            // Only complete E-bit + delay slot together if their cycles remain before `limit`.
            // If exactly 0 cycles remain (`R13 + e_idx >= R14`), exit cleanly with `EXIT_LIMIT`
            // so the next call executes the E-bit + delay slot natively in JIT (zero interp!).
            let lbl_ebit_ok = self.asm.new_label();
            let lbl_need_interp = self.asm.new_label();
            let pre_ebit_snap = vfc.dirty_snapshot();
            slow_exits.push((
                lbl_need_interp,
                e_pc,
                e_idx as i32,
                dirty_vf,
                dirty_vi,
                pre_ebit_snap,
            ));
            self.asm.lea_mem(Reg::Rax, Reg::R13, count as i32);
            self.asm.cmp_rr64(Reg::Rax, Reg::R14);
            self.asm.jcc(Cc::Be, lbl_ebit_ok);
            // If R13 + e_idx >= R14, exit cleanly at limit without forcing interpreter step.
            self.asm.lea_mem(Reg::Rax, Reg::R13, e_idx as i32);
            self.asm.cmp_rr64(Reg::Rax, Reg::R14);
            self.asm.jcc(Cc::B, lbl_need_interp);
            emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi, pre_ebit_snap);
            schedule.emit_exit_writes(&mut self.asm, e_idx, e_idx as i32);
            self.asm.add_ri64(Reg::R13, e_idx as i32);
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(e_pc));
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            self.asm.bind(lbl_ebit_ok);
            schedule.emit_wait(&mut self.asm, e_idx, false);

            emit_pair(
                &mut self.asm,
                e_upper,
                e_lower,
                e_pc,
                e_idx as i32,
                (effective_count - e_idx) as i32,
                false,
                None,
                record_vi_delay[e_idx],
                self.data_qw_mask,
                is_vu1,
                fast_math,
                mac_modes[e_idx],
                commit_status,
                &alloc,
                &mut dirty_vf,
                &mut dirty_vi,
                &mut vfc,
                &mut colds,
                &mut stall_limit_exits,
                &mut fdiv_near_limit_exits,
            );
            if !is_vu1 && e_ctrl.m {
                self.asm.mov_mi8(Reg::Rbp, OFF_INTERLOCK_RELEASED, 1);
            }
            schedule.emit_wait(&mut self.asm, e_idx + 1, false);
            emit_pair(
                &mut self.asm,
                ds_upper,
                ds_lower,
                ds_pc,
                ds_idx as i32,
                (effective_count - ds_idx) as i32,
                false,
                None,
                record_vi_delay[ds_idx],
                self.data_qw_mask,
                is_vu1,
                fast_math,
                mac_modes[ds_idx],
                commit_status,
                &alloc,
                &mut dirty_vf,
                &mut dirty_vi,
                &mut vfc,
                &mut colds,
                &mut stall_limit_exits,
                &mut fdiv_near_limit_exits,
            );
            if !is_vu1 && ds_ctrl.m {
                self.asm.mov_mi8(Reg::Rbp, OFF_INTERLOCK_RELEASED, 1);
            }
            // The next program can start before the last results are ready.
            emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi, vfc.dirty_snapshot());
            schedule.emit_exit_writes(&mut self.asm, count, count as i32);
            let next_pc = ds_pc.wrapping_add(8) & mask;
            self.asm.add_ri64(Reg::R13, count as i32);
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(next_pc));
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_EBIT_DONE);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        } else if ends_with_xgkick {
            let x_idx = body_len;
            let (x_pc, _x_ctrl, x_upper, x_lower) = pairs[x_idx];
            let LowerOp::XgKick { is } = x_lower else { unreachable!() };
            emit_upper(
                &mut self.asm,
                x_upper,
                x_idx as i32,
                None,
                fast_math,
                mac_modes[x_idx],
                &alloc,
                &mut dirty_vf,
                &mut vfc,
                &mut colds,
            );
            let r = is & 0x0F;
            if r == 0 {
                self.asm.xor_rr32(Reg::Rax, Reg::Rax);
            } else {
                emit_read_vi_into(&mut self.asm, Reg::Rax, r, &alloc);
                self.asm.and_ri32(Reg::Rax, 0x03FF);
                self.asm.shl_ri32(Reg::Rax, 4);
            }
            self.asm.mov_mr16(Reg::Rbp, OFF_XGKICK_ADDR, Reg::Rax);
            emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi, vfc.dirty_snapshot());
            let next_pc = x_pc.wrapping_add(8) & mask;
            if schedule.stall_before(code, next_pc) > 0 {
                schedule.emit_exit_writes(&mut self.asm, count, count as i32);
            }
            self.asm.add_ri64(Reg::R13, count as i32);
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(next_pc));
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_XGKICK);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        } else if ends_with_branch {
            let br_idx = body_len;
            let (br_pc, br_ctrl, br_upper, br_lower) = pairs[br_idx];
            let ds_idx = count - 1;
            let (ds_pc, ds_ctrl, ds_upper, ds_lower) = pairs[ds_idx];

            // Execute the branch pair's upper op first (upper never modifies vi[]).
            emit_upper(
                &mut self.asm,
                br_upper,
                br_idx as i32,
                None,
                fast_math,
                mac_modes[br_idx],
                &alloc,
                &mut dirty_vf,
                &mut vfc,
                &mut colds,
            );
            if !is_vu1 && br_ctrl.m {
                self.asm.mov_mi8(Reg::Rbp, OFF_INTERLOCK_RELEASED, 1);
            }
            // Evaluate branch condition and target into `ctx.br_target` (and link vi[]).
            emit_branch_target(
                &mut self.asm,
                br_lower,
                br_pc,
                mask,
                br_hazard,
                &alloc,
                &mut dirty_vi,
            );

            let ds_inlineable = !ds_ctrl.e
                && !ds_ctrl.d
                && !ds_ctrl.t
                && can_inline_upper(ds_upper)
                && !is_lower_branch(ds_lower)
                && can_inline_lower(ds_lower, is_vu1, inline_xgkick);

            if ds_inlineable {
                let fallthrough_tpc = ds_pc.wrapping_add(8) & mask;
                if step_checked {
                    let lbl_br_lim = self.asm.new_label();
                    mid_limit_exits.push((
                        lbl_br_lim,
                        ds_pc,
                        br_idx + 1,
                        Some(fallthrough_tpc),
                        dirty_vf,
                        dirty_vi,
                        vfc.dirty_snapshot(),
                    ));
                    schedule.emit_wait(&mut self.asm, br_idx + 1, true);
                    self.asm.sub_ri64(Reg::R8, (ds_idx - br_idx) as i32);
                    self.asm.jcc(Cc::Be, lbl_br_lim);
                } else {
                    schedule.emit_wait(&mut self.asm, br_idx + 1, false);
                }
                emit_pair(
                    &mut self.asm,
                    ds_upper,
                    ds_lower,
                    ds_pc,
                    ds_idx as i32,
                    (effective_count - ds_idx) as i32,
                    step_checked,
                    Some(fallthrough_tpc),
                    record_vi_delay[ds_idx],
                    self.data_qw_mask,
                    is_vu1,
                    fast_math,
                    mac_modes[ds_idx],
                    commit_status,
                    &alloc,
                    &mut dirty_vf,
                    &mut dirty_vi,
                    &mut vfc,
                    &mut colds,
                    &mut stall_limit_exits,
                    &mut fdiv_near_limit_exits,
                );
                if !is_vu1 && ds_ctrl.m {
                    self.asm.mov_mi8(Reg::Rbp, OFF_INTERLOCK_RELEASED, 1);
                }
                self.asm.add_ri64(Reg::R13, count as i32);
                let static_taken = static_branch_target(br_lower, br_pc, mask);
                if matches!(br_lower, LowerOp::Branch { .. } | LowerOp::BranchAndLink { .. })
                    && let Some(target_tpc) = static_taken
                {
                    emit_flush_alloc(
                        &mut self.asm,
                        &alloc,
                        dirty_vf,
                        dirty_vi,
                        vfc.dirty_snapshot(),
                    );
                    schedule.emit_writes_past_end(&mut self.asm, code, target_tpc);
                    emit_chain_dispatch_const(
                        &mut self.asm,
                        target_tpc,
                        schedule.stall_before(code, target_tpc),
                        &schedule,
                        &mut pending_links,
                    );
                } else {
                    if is_self_loop {
                        // Flush non-pinned dynamic VF cache entries before the back-edge
                        // while keeping all pinned VFs (`Xmm12..Xmm15`) and pinned VIs
                        // (`R9..R11, R8`) resident across loop iterations!
                        vfc.flush_all(&mut self.asm);
                        self.asm.mov_rm32(Reg::Rdi, Reg::Rbp, OFF_BR_TARGET);
                        let lbl_loop_exit = self.asm.new_label();
                        self.asm.cmp_ri32(Reg::Rdi, i32::from(start_tpc));
                        self.asm.jcc(Cc::Ne, lbl_loop_exit);
                        let stall = schedule.stall_before(code, start_tpc);
                        let lbl_no_room = self.asm.new_label();
                        self.asm.lea_mem(Reg::Rax, Reg::R13, effective_count as i32 + stall);
                        self.asm.cmp_rr64(Reg::Rax, Reg::R14);
                        if stall == 0 {
                            self.asm.jcc(Cc::Be, lbl_loop_head);
                        } else {
                            self.asm.jcc(Cc::A, lbl_no_room);
                            self.asm.add_ri64(Reg::R13, stall);
                            self.asm.jmp(lbl_loop_head);
                        }
                        self.asm.bind(lbl_no_room);
                        emit_flush_alloc(
                            &mut self.asm,
                            &alloc,
                            alloc.vf_written_mask,
                            alloc.vi_written_mask,
                            VfSnap::empty(),
                        );
                        self.asm.mov_mr32(Reg::Rbp, OFF_TPC, Reg::Rdi);
                        if stall == 0 {
                            self.asm.cmp_rr64(Reg::R13, Reg::R14);
                            self.asm.jcc(Cc::B, lbl_near_limit);
                            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
                        } else {
                            schedule.emit_exit_writes(&mut self.asm, count, 0);
                            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_NEAR_LIMIT);
                        }
                        self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
                        self.asm.bind(lbl_loop_exit);
                        emit_flush_alloc(
                            &mut self.asm,
                            &alloc,
                            alloc.vf_written_mask,
                            alloc.vi_written_mask,
                            VfSnap::empty(),
                        );
                        schedule.emit_writes_past_end(&mut self.asm, code, fallthrough_tpc);
                        emit_chain_dispatch_const(
                            &mut self.asm,
                            fallthrough_tpc,
                            schedule.stall_before(code, fallthrough_tpc),
                            &schedule,
                            &mut pending_links,
                        );
                    } else if let Some(taken_tpc) = static_taken {
                        emit_flush_alloc(
                            &mut self.asm,
                            &alloc,
                            dirty_vf,
                            dirty_vi,
                            vfc.dirty_snapshot(),
                        );
                        self.asm.mov_rm32(Reg::Rdi, Reg::Rbp, OFF_BR_TARGET);
                        emit_chain_dispatch_pair(
                            &mut self.asm,
                            code,
                            [taken_tpc, fallthrough_tpc]
                                .map(|tpc| (tpc, schedule.stall_before(code, tpc))),
                            &schedule,
                            &mut pending_links,
                        );
                    } else {
                        emit_flush_alloc(
                            &mut self.asm,
                            &alloc,
                            dirty_vf,
                            dirty_vi,
                            vfc.dirty_snapshot(),
                        );
                        self.asm.mov_rm32(Reg::Rdi, Reg::Rbp, OFF_BR_TARGET);
                        let prog = &mut self.programs[self.active_prog];
                        let stalls = prog.stalls_at_targets(code, &schedule);
                        emit_chain_dispatch(&mut self.asm, &schedule, stalls);
                    }
                }
            } else {
                // Hand delay slot to interpreter with branch_pending = 1.
                emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi, vfc.dirty_snapshot());
                schedule.emit_exit_writes(&mut self.asm, br_idx + 1, (br_idx + 1) as i32);
                self.asm.add_ri64(Reg::R13, (br_idx + 1) as i32);
                self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(ds_pc));
                self.asm.mov_mi8(Reg::Rbp, OFF_BRANCH_PENDING, 1);
                self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP);
                self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            }
        } else if stopped_interp {
            emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi, vfc.dirty_snapshot());
            let next_pc = last_pc.wrapping_add(8) & mask;
            schedule.emit_exit_writes(&mut self.asm, count, count as i32);
            self.asm.add_ri64(Reg::R13, count as i32);
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(next_pc));
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        } else {
            emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi, vfc.dirty_snapshot());
            let next_pc = last_pc.wrapping_add(8) & mask;
            self.asm.add_ri64(Reg::R13, count as i32);
            let stall = schedule.stall_before(code, next_pc);
            schedule.emit_writes_past_end(&mut self.asm, code, next_pc);
            emit_chain_dispatch_const(&mut self.asm, next_pc, stall, &schedule, &mut pending_links);
        }

        // Cold near-limit jump into `short_dispatch[slot]` (regular blocks only):
        // once compiled, chained partial-slice tails execute natively with zero
        // trampoline exit; if uncompiled, `exit_near_limit_trampoline` triggers
        // lazy compilation of `short_dispatch[slot]`.
        if !step_checked {
            self.asm.bind(lbl_near_limit);
            self.asm.mov_rm64(Reg::Rax, Reg::Rbp, OFF_SHORT_DISPATCH_PTR);
            self.asm.mov_ri32(Reg::Rdi, u32::from(start_tpc));
            self.asm.jmp_mem(Reg::Rax, i32::from(start_tpc));
        }

        // Cold mid-block exact-limit exits (step-checked tail blocks only).
        for (lbl, pc_at, slot, delay_fallthrough, dvf, dvi, snap) in mid_limit_exits {
            self.asm.bind(lbl);
            emit_flush_alloc(&mut self.asm, &alloc, dvf, dvi, snap);
            let writes = schedule.writes_before(slot);
            let left = |reg, mask| {
                let same = writes.iter().filter(|w| w.0 == reg && w.1 & mask != 0);
                same.map(|w| w.2).max().unwrap_or(0)
            };
            // Another program can start when this one ends.
            if ends_with_ebit || waits_for(code, pc_at, delay_fallthrough.is_some(), left) {
                schedule.emit_exit_writes(&mut self.asm, slot, slot as i32);
            }
            self.asm.mov_rr64(Reg::R13, Reg::R14);
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(pc_at));
            if let Some(fallthrough) = delay_fallthrough {
                self.asm.mov_rm32(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
                self.asm.cmp_ri32(Reg::Rax, i32::from(fallthrough));
                self.asm.setcc(Cc::Ne, Reg::Rax);
                self.asm.mov_mr8(Reg::Rbp, OFF_BRANCH_PENDING, Reg::Rax);
            }
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        }

        emit_cold_floats(&mut self.asm, colds);

        // Cold slow exits.
        for (lbl, pc_at, cycles_done, dvf, dvi, snap) in slow_exits {
            self.asm.bind(lbl);
            emit_flush_alloc(&mut self.asm, &alloc, dvf, dvi, snap);
            schedule.emit_exit_writes(&mut self.asm, cycles_done as usize, cycles_done);
            if cycles_done > 0 {
                self.asm.add_ri64(Reg::R13, cycles_done);
            }
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(pc_at));
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        }

        // Cold FDIV-stall-to-limit exits (fast-forward straight to `r14` without
        // dropping to `Vu::step_one_cycle`).
        for (lbl, pc_at, slot, delay_fallthrough, dvf, dvi, snap) in stall_limit_exits {
            self.asm.bind(lbl);
            emit_flush_alloc(&mut self.asm, &alloc, dvf, dvi, snap);
            schedule.emit_exit_writes(&mut self.asm, slot, slot as i32);
            self.asm.mov_rr64(Reg::R13, Reg::R14);
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(pc_at));
            if let Some(fallthrough) = delay_fallthrough {
                self.asm.mov_rm32(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
                self.asm.cmp_ri32(Reg::Rax, i32::from(fallthrough));
                self.asm.setcc(Cc::Ne, Reg::Rax);
                self.asm.mov_mr8(Reg::Rbp, OFF_BRANCH_PENDING, Reg::Rax);
            }
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        }

        // Cold FDIV/EFU-stall near-limit exits: fast-forward `R13` to `RDX < R14`.
        // When not in a branch delay slot, jump directly into `short_dispatch[pc_at >> 3]`
        // (committing completed FDIV `Q` first) to avoid a Rust trampoline round-trip!
        for (lbl, pc_at, slot, delay_fallthrough, commit_fdiv, dvf, dvi, snap) in
            fdiv_near_limit_exits
        {
            self.asm.bind(lbl);
            emit_flush_alloc(&mut self.asm, &alloc, dvf, dvi, snap);
            let writes = schedule.emit_exit_writes(&mut self.asm, slot, slot as i32);
            self.asm.mov_rr64(Reg::R13, Reg::Rdx);
            if let Some(fallthrough) = delay_fallthrough {
                self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(pc_at));
                self.asm.mov_rm32(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
                self.asm.cmp_ri32(Reg::Rax, i32::from(fallthrough));
                self.asm.setcc(Cc::Ne, Reg::Rax);
                self.asm.mov_mr8(Reg::Rbp, OFF_BRANCH_PENDING, Reg::Rax);
                self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_NEAR_LIMIT);
                self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            } else if writes {
                self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(pc_at));
                self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_NEAR_LIMIT);
                self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            } else {
                if commit_fdiv {
                    emit_fdiv_end(&mut self.asm);
                    self.asm.mov_mi32(Reg::Rbp, OFF_FDIV_READY_AT, u32::MAX);
                    self.asm.mov_mi32(Reg::Rbp, OFF_FDIV_READY_AT + 4, u32::MAX);
                }
                self.asm.mov_rm64(Reg::Rax, Reg::Rbp, OFF_SHORT_DISPATCH_PTR);
                self.asm.mov_ri32(Reg::Rdi, u32::from(pc_at));
                self.asm.jmp_mem(Reg::Rax, i32::from(pc_at));
            }
        }

        let bytes = self.asm.finish();
        let Some(ptr) = self.code.push(bytes) else {
            return self.exit_interp_trampoline;
        };
        let unlinked = |site_off: usize| std::array::from_fn(|i| bytes[site_off + i]);
        let links: Vec<_> = pending_links
            .iter()
            .map(|pl| {
                let site = ptr.wrapping_add(pl.site_off);
                (VuLinkSite { site, unlinked: unlinked(pl.site_off) }, pl.target_tpc)
            })
            .collect();
        self.stats.blocks_compiled += 1;
        let key = self.key(start_tpc, step_checked);
        let first = self.key(0, false);
        let targets = links.iter().map(|l| first | u32::from(l.1));
        self.code.note(key, ptr, targets);

        let prog = &mut self.programs[self.active_prog];
        if step_checked {
            prog.short_dispatch[slot] = ptr;
            for (link, target_tpc) in links {
                let tslot = usize::from(target_tpc >> 3);
                prog.incoming_links[tslot].push(link);
                let tptr = prog.dispatch[tslot];
                if tptr != self.exit_uncompiled_trampoline && tptr != self.exit_interp_trampoline {
                    let patch = make_jmp_rel32(link.site, tptr);
                    // SAFETY: Nothing executes in `self.code` during compilation,
                    // and `link.site` points to the 5-byte `0xE9 rel32` just pushed.
                    unsafe {
                        let _ = self.code.memory.patch(link.site, &patch);
                    }
                }
            }
            return ptr;
        }

        prog.dispatch[slot] = ptr;
        prog.block_cycles[slot] = effective_count as u8;
        let entry_reads = entry_reads_mask(code, start_tpc);
        prog.entry_reads[slot] = entry_reads;
        if let Some(release) = release_at_end
            && let Some(dst) = prog.release_at_end.get_mut(slot)
        {
            *dst = release;
            if (release.flags & (REL_USES_FS | REL_USES_XITOP)) == 0
                && let Some(ds) = prog.direct_slots.get_mut(slot)
            {
                let mut exit_writes = 0u32;
                for &(reg, _, at) in &schedule.writes {
                    if reg & 0x1F != 0 && at + FMAC_LATENCY > count {
                        exit_writes |= 1u32 << (reg & 0x1F);
                    }
                }
                *ds = Vu0DirectSlot {
                    code: ptr,
                    delay_uses: release.delay_uses,
                    entry_reads,
                    exit_writes,
                    cycles: release.cycles,
                    early: release.early,
                    flags: release.flags,
                    _pad: [0; 9],
                };
            }
        }

        for (link, target_tpc) in links {
            let tslot = usize::from(target_tpc >> 3);
            prog.incoming_links[tslot].push(link);
            let tptr = prog.dispatch[tslot];
            if tptr != self.exit_uncompiled_trampoline && tptr != self.exit_interp_trampoline {
                let patch = make_jmp_rel32(link.site, tptr);
                // SAFETY: Nothing executes in `self.code` during `compile_block`,
                // and `link.site` points to the 5-byte `0xE9 rel32` just pushed.
                unsafe {
                    let _ = self.code.memory.patch(link.site, &patch);
                }
            }
        }
        for &ls in &prog.incoming_links[slot] {
            let patch = make_jmp_rel32(ls.site, ptr);
            // SAFETY: Nothing executes in `self.code` during `compile_block`,
            // and `ls.site` is a valid 5-byte `jmp rel32` site in `self.code`.
            unsafe {
                let _ = self.code.memory.patch(ls.site, &patch);
            }
        }
        ptr
    }
}

#[allow(clippy::type_complexity)]
fn emit_trampolines(
    code: &mut CodeMemory,
    asm: &mut Asm,
) -> Result<
    (EnterFn, EnterFn, *const u8, *const u8, *const u8, *const u8, *const u8, *const u8),
    String,
> {
    // Pinned XMM registers live across all chained VU JIT blocks:
    //   Xmm8  = ctx.abs_mask     ([0x7FFF_FFFF; 4])
    //   Xmm9  = ctx.exp_24       ([24 << 23; 4]) with AVX2, else ctx.ieee_limit ([0x7F7F_FFFE; 4])
    //   Xmm10 = ctx.exp_mask     ([0x7F80_0000; 4])
    //   Xmm11 = ctx.acc          (live VU accumulator)
    // 1. Exit trampoline: save R13 -> ctx.cycles, Xmm11 -> *ctx.acc_ptr, restore host MXCSR & callee-saved regs, ret.
    asm.clear();
    asm.mov_mr64(Reg::Rbp, OFF_CYCLES, Reg::R13);
    asm.mov_rm64(Reg::Rax, Reg::Rbp, OFF_ACC_PTR);
    asm.movups_mx(Reg::Rax, 0, Xmm::Xmm11);
    #[cfg(unix)]
    {
        let lbl_skip_restore = asm.new_label();
        asm.mov_rm32(Reg::Rax, Reg::Rsp, 0);
        asm.test_rr32(Reg::Rax, Reg::Rax);
        asm.jcc(Cc::E, lbl_skip_restore);
        asm.ldmxcsr(Reg::Rsp, 0);
        asm.bind(lbl_skip_restore);
        asm.add_ri64(Reg::Rsp, 8);
        asm.pop(Reg::R15);
        asm.pop(Reg::R14);
        asm.pop(Reg::R13);
        asm.pop(Reg::R12);
        asm.pop(Reg::Rbp);
        asm.pop(Reg::Rbx);
    }
    #[cfg(windows)]
    {
        // Stack frame (200 B, RSP 16B-aligned after 8 pushes + return addr):
        //   [rsp +   0.. 32]: 32-byte Win64 shadow space for C helper calls
        //   [rsp +  32..192]: saved Win64 callee-saved XMM6..XMM15
        //   [rsp + 192..200]: saved host MXCSR
        const WIN_CALLEE_XMMS: [Xmm; 10] = [
            Xmm::Xmm6,
            Xmm::Xmm7,
            Xmm::Xmm8,
            Xmm::Xmm9,
            Xmm::Xmm10,
            Xmm::Xmm11,
            Xmm::Xmm12,
            Xmm::Xmm13,
            Xmm::Xmm14,
            Xmm::Xmm15,
        ];
        for (i, &xmm) in WIN_CALLEE_XMMS.iter().enumerate() {
            asm.movups_xm(xmm, Reg::Rsp, 32 + (i as i32) * 16);
        }
        let lbl_skip_restore = asm.new_label();
        asm.mov_rm32(Reg::Rax, Reg::Rsp, 192);
        asm.test_rr32(Reg::Rax, Reg::Rax);
        asm.jcc(Cc::E, lbl_skip_restore);
        asm.ldmxcsr(Reg::Rsp, 192);
        asm.bind(lbl_skip_restore);
        asm.add_ri64(Reg::Rsp, 200);
        asm.pop(Reg::R15);
        asm.pop(Reg::R14);
        asm.pop(Reg::R13);
        asm.pop(Reg::R12);
        asm.pop(Reg::Rsi);
        asm.pop(Reg::Rdi);
        asm.pop(Reg::Rbp);
        asm.pop(Reg::Rbx);
    }
    asm.ret();
    code.align(16);
    let exit_ptr = code.push(asm.finish()).ok_or("failed to allocate vu exit trampoline")?;

    // 2. Uncompiled target trampoline (EDI = next_tpc).
    asm.clear();
    asm.mov_mr32(Reg::Rbp, OFF_TPC, Reg::Rdi);
    asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_UNCOMPILED);
    asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    code.align(16);
    let uncompiled_ptr =
        code.push(asm.finish()).ok_or("failed to allocate vu uncompiled trampoline")?;

    // 3. Non-inlineable target trampoline (EDI = next_tpc).
    asm.clear();
    asm.mov_mr32(Reg::Rbp, OFF_TPC, Reg::Rdi);
    asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP);
    asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    code.align(16);
    let interp_ptr = code.push(asm.finish()).ok_or("failed to allocate vu interp trampoline")?;

    // 4. Uncompiled step-checked tail trampoline (EDI = next_tpc).
    asm.clear();
    asm.mov_mr32(Reg::Rbp, OFF_TPC, Reg::Rdi);
    asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_NEAR_LIMIT);
    asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    code.align(16);
    let near_limit_ptr =
        code.push(asm.finish()).ok_or("failed to allocate vu near-limit trampoline")?;

    // 5. Entry trampoline: ABI_ARG0 = ctx, ABI_ARG1 = block_ptr.
    asm.clear();
    asm.push(Reg::Rbx);
    asm.push(Reg::Rbp);
    #[cfg(windows)]
    {
        asm.push(Reg::Rdi);
        asm.push(Reg::Rsi);
    }
    asm.push(Reg::R12);
    asm.push(Reg::R13);
    asm.push(Reg::R14);
    asm.push(Reg::R15);
    #[cfg(unix)]
    {
        asm.sub_ri64(Reg::Rsp, 8);
        asm.stmxcsr(Reg::Rsp, 0);
        asm.mov_rr64(Reg::Rbp, ABI_ARG0);
        // Skip both serializing `ldmxcsr` pipeline flushes when caller (e.g. EE JIT)
        // already has control bits == `VU_MXCSR` (`0xFFC0`).
        let lbl_mxcsr_ok = asm.new_label();
        let lbl_mxcsr_done = asm.new_label();
        asm.mov_rm32(Reg::Rax, Reg::Rsp, 0);
        asm.and_ri32(Reg::Rax, !0x3F);
        asm.cmp_ri32(Reg::Rax, VU_MXCSR as i32);
        asm.jcc(Cc::E, lbl_mxcsr_ok);
        asm.ldmxcsr(Reg::Rbp, OFF_VU_MXCSR);
        asm.jmp(lbl_mxcsr_done);
        asm.bind(lbl_mxcsr_ok);
        asm.mov_mi32(Reg::Rsp, 0, 0);
        asm.bind(lbl_mxcsr_done);
    }
    #[cfg(windows)]
    {
        asm.sub_ri64(Reg::Rsp, 200);
        const WIN_CALLEE_XMMS: [Xmm; 10] = [
            Xmm::Xmm6,
            Xmm::Xmm7,
            Xmm::Xmm8,
            Xmm::Xmm9,
            Xmm::Xmm10,
            Xmm::Xmm11,
            Xmm::Xmm12,
            Xmm::Xmm13,
            Xmm::Xmm14,
            Xmm::Xmm15,
        ];
        for (i, &xmm) in WIN_CALLEE_XMMS.iter().enumerate() {
            asm.movups_mx(Reg::Rsp, 32 + (i as i32) * 16, xmm);
        }
        asm.stmxcsr(Reg::Rsp, 192);
        asm.mov_rr64(Reg::Rbp, ABI_ARG0);
        let lbl_mxcsr_ok = asm.new_label();
        let lbl_mxcsr_done = asm.new_label();
        asm.mov_rm32(Reg::Rax, Reg::Rsp, 192);
        asm.and_ri32(Reg::Rax, !0x3F);
        asm.cmp_ri32(Reg::Rax, VU_MXCSR as i32);
        asm.jcc(Cc::E, lbl_mxcsr_ok);
        asm.ldmxcsr(Reg::Rbp, OFF_VU_MXCSR);
        asm.jmp(lbl_mxcsr_done);
        asm.bind(lbl_mxcsr_ok);
        asm.mov_mi32(Reg::Rsp, 192, 0);
        asm.bind(lbl_mxcsr_done);
    }
    asm.mov_rm64(Reg::Rbx, Reg::Rbp, OFF_VF_PTR);
    asm.mov_rm64(Reg::R12, Reg::Rbp, OFF_VI_PTR);
    asm.mov_rm64(Reg::R13, Reg::Rbp, OFF_CYCLES);
    asm.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
    asm.mov_rm64(Reg::R15, Reg::Rbp, OFF_DATA_PTR);
    asm.movups_xm(Xmm::Xmm8, Reg::Rbp, OFF_ABS_MASK);
    emit_load_exp_constants(asm);
    asm.mov_rm64(Reg::Rax, Reg::Rbp, OFF_ACC_PTR);
    asm.movups_xm(Xmm::Xmm11, Reg::Rax, 0);
    asm.jmp_reg(ABI_ARG1);
    code.align(16);
    let enter_ptr = code.push(asm.finish()).ok_or("failed to allocate vu enter trampoline")?;

    // 6. Fast EE-JIT entry trampoline: caller already runs with `VU_MXCSR` (`0xFFC0`),
    // so skip `stmxcsr` and `ldmxcsr` completely and mark saved MXCSR slot = 0.
    asm.clear();
    asm.push(Reg::Rbx);
    asm.push(Reg::Rbp);
    #[cfg(windows)]
    {
        asm.push(Reg::Rdi);
        asm.push(Reg::Rsi);
    }
    asm.push(Reg::R12);
    asm.push(Reg::R13);
    asm.push(Reg::R14);
    asm.push(Reg::R15);
    #[cfg(unix)]
    {
        asm.sub_ri64(Reg::Rsp, 8);
        asm.mov_mi32(Reg::Rsp, 0, 0);
        asm.mov_rr64(Reg::Rbp, ABI_ARG0);
    }
    #[cfg(windows)]
    {
        asm.sub_ri64(Reg::Rsp, 200);
        const WIN_CALLEE_XMMS: [Xmm; 10] = [
            Xmm::Xmm6,
            Xmm::Xmm7,
            Xmm::Xmm8,
            Xmm::Xmm9,
            Xmm::Xmm10,
            Xmm::Xmm11,
            Xmm::Xmm12,
            Xmm::Xmm13,
            Xmm::Xmm14,
            Xmm::Xmm15,
        ];
        for (i, &xmm) in WIN_CALLEE_XMMS.iter().enumerate() {
            asm.movups_mx(Reg::Rsp, 32 + (i as i32) * 16, xmm);
        }
        asm.mov_mi32(Reg::Rsp, 192, 0);
        asm.mov_rr64(Reg::Rbp, ABI_ARG0);
    }
    asm.mov_rm64(Reg::Rbx, Reg::Rbp, OFF_VF_PTR);
    asm.mov_rm64(Reg::R12, Reg::Rbp, OFF_VI_PTR);
    asm.mov_rm64(Reg::R13, Reg::Rbp, OFF_CYCLES);
    asm.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
    asm.mov_rm64(Reg::R15, Reg::Rbp, OFF_DATA_PTR);
    asm.movups_xm(Xmm::Xmm8, Reg::Rbp, OFF_ABS_MASK);
    emit_load_exp_constants(asm);
    asm.mov_rm64(Reg::Rax, Reg::Rbp, OFF_ACC_PTR);
    asm.movups_xm(Xmm::Xmm11, Reg::Rax, 0);
    asm.jmp_reg(ABI_ARG1);
    code.align(16);
    let enter_from_ee_ptr =
        code.push(asm.finish()).ok_or("failed to allocate vu ee-entry trampoline")?;

    // 7. Zero-Rust direct EE->VU0 microprogram bridge trampoline:
    //    `extern "C" fn(vu_ctx: *mut VuJitContext, req: *mut Vu0DirectReq) -> u32`
    //    Returns `0` on direct completion (or deferred-FMAC flush), `1` to fall back to Rust.
    let direct_from_ee_ptr = emit_direct_from_ee_trampoline(code, asm)?;

    // SAFETY: `enter_ptr` points to the host-ABI entry trampoline just emitted
    // into W^X executable memory in `code`.
    let enter_fn: EnterFn = unsafe { core::mem::transmute(enter_ptr) };
    // SAFETY: `enter_from_ee_ptr` points to the host-ABI EE-entry trampoline
    // just emitted into W^X executable memory in `code`.
    let enter_from_ee_fn: EnterFn = unsafe { core::mem::transmute(enter_from_ee_ptr) };
    Ok((
        enter_fn,
        enter_from_ee_fn,
        enter_from_ee_ptr,
        direct_from_ee_ptr,
        exit_ptr,
        uncompiled_ptr,
        interp_ptr,
        near_limit_ptr,
    ))
}

/// Emits inline x86_64 code committing 16-bit MAC value in `Eax` into `*vu_mac_ptr`
/// and updating `*vu_status_ptr` via `mac_to_status_lut` (bit-identical to
/// `ps2_vu::pipeline::update_status_from_mac`). Clobbers `Rax`, `Rcx`, `Rdx`, `R10`.
fn emit_commit_vu_mac_eax(a: &mut Asm) {
    a.mov_rm64(Reg::R10, Reg::Rbp, OFF_VU_MAC_PTR);
    a.mov_mr16(Reg::R10, 0, Reg::Rax);
    a.mov_rr32(Reg::Rdx, Reg::Rax);
    a.and_ri32(Reg::Rdx, 0x00FF);
    a.movzx_rm16_sib(Reg::Rdx, Reg::Rbp, Reg::Rdx, 1, OFF_MAC_TO_STATUS_LUT);
    let lbl_no_uo = a.new_label();
    a.test_ri32(Reg::Rax, 0xFF00);
    a.jcc(Cc::E, lbl_no_uo);
    let lbl_no_u = a.new_label();
    a.test_ri32(Reg::Rax, 0x0F00);
    a.jcc(Cc::E, lbl_no_u);
    a.or_ri32(Reg::Rdx, 0x0104);
    a.bind(lbl_no_u);
    let lbl_no_o = a.new_label();
    a.test_ri32(Reg::Rax, 0xF000);
    a.jcc(Cc::E, lbl_no_o);
    a.or_ri32(Reg::Rdx, 0x0208);
    a.bind(lbl_no_o);
    a.bind(lbl_no_uo);
    a.mov_rm64(Reg::R10, Reg::Rbp, OFF_VU_STATUS_PTR);
    a.movzx_rm16(Reg::Rcx, Reg::R10, 0);
    a.and_ri32(Reg::Rcx, !0x000F);
    a.or_rr32(Reg::Rcx, Reg::Rdx);
    a.mov_mr16(Reg::R10, 0, Reg::Rcx);
}

/// Emits inline x86_64 code committing all expired (`at < cur`) pending
/// `exit_writes`, `mac_p_at[3..0]`, and `clip_p_at[3..0]` in `Rbp = vu_ctx`
/// directly into `Vu` and resetting the queues.
/// Clobbers `Rax`, `Rcx`, `Rdx`, `R8`, `R9`, `R10`; preserves `Rbp`, `Rbx`, `R12..R14`, `Rsi`, `Rdi`.
fn emit_commit_all_pending(a: &mut Asm) {
    a.mov_mi32(Reg::Rbp, OFF_EXIT_WRITES, 0);

    // MAC pending queue.
    let lbl_no_mac = a.new_label();
    let lbl_multi_mac = a.new_label();
    a.cmp_mi64(Reg::Rbp, OFF_MAC_P_AT, -1);
    a.jcc(Cc::E, lbl_no_mac);
    a.cmp_mi64(Reg::Rbp, OFF_MAC_P_AT + 8, -1);
    a.jcc(Cc::Ne, lbl_multi_mac);
    // Fast 1-entry case.
    a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_MAC_P_VAL);
    a.mov_mi64_sext32(Reg::Rbp, OFF_MAC_P_AT, -1);
    emit_commit_vu_mac_eax(a);
    a.jmp(lbl_no_mac);

    a.bind(lbl_multi_mac);
    for k in (0..4i32).rev() {
        let lbl_skip = a.new_label();
        a.cmp_mi64(Reg::Rbp, OFF_MAC_P_AT + k * 8, -1);
        a.jcc(Cc::E, lbl_skip);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_MAC_P_VAL + k * 4);
        emit_commit_vu_mac_eax(a);
        a.bind(lbl_skip);
    }
    for k in 0..4i32 {
        a.mov_mi64_sext32(Reg::Rbp, OFF_MAC_P_AT + k * 8, -1);
        a.mov_mi32(Reg::Rbp, OFF_MAC_P_VAL + k * 4, 0);
    }
    a.bind(lbl_no_mac);

    // CLIP pending queue.
    let lbl_no_clip = a.new_label();
    a.cmp_mi64(Reg::Rbp, OFF_CLIP_P_AT, -1);
    a.jcc(Cc::E, lbl_no_clip);
    a.mov_rm64(Reg::R9, Reg::Rbp, OFF_VU_CLIP_PTR);
    a.mov_rm32(Reg::Rax, Reg::R9, 0);
    for k in (0..4i32).rev() {
        let lbl_skip = a.new_label();
        a.cmp_mi64(Reg::Rbp, OFF_CLIP_P_AT + k * 8, -1);
        a.jcc(Cc::E, lbl_skip);
        a.shl_ri32(Reg::Rax, 6);
        a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_CLIP_P_BITS + k * 4);
        a.and_ri32(Reg::Rcx, 0x3F);
        a.or_rr32(Reg::Rax, Reg::Rcx);
        a.bind(lbl_skip);
    }
    a.and_ri32(Reg::Rax, 0x00FF_FFFF);
    a.mov_mr32(Reg::R9, 0, Reg::Rax);
    for k in 0..4i32 {
        a.mov_mi64_sext32(Reg::Rbp, OFF_CLIP_P_AT + k * 8, -1);
        a.mov_mi32(Reg::Rbp, OFF_CLIP_P_BITS + k * 4, 0);
    }
    a.bind(lbl_no_clip);
}

/// Emits inline x86_64 code draining `mac_p_at[k] <= R9` and all pending
/// `clip_p_at[3..0]` in `Rbp = vu_ctx` into `Vu`, resetting drained slots.
/// Clobbers `Rax`, `Rcx`, `Rdx`, `R8`, `R10`; preserves `Rbp`, `Rbx`, `R9`, `R12..R14`, `Rsi`, `Rdi`.
fn emit_drain_pending_le_r9(a: &mut Asm) {
    a.mov_mi32(Reg::Rbp, OFF_EXIT_WRITES, 0);

    let lbl_no_mac = a.new_label();
    a.cmp_mi64(Reg::Rbp, OFF_MAC_P_AT, -1);
    a.jcc(Cc::E, lbl_no_mac);
    for k in (0..4i32).rev() {
        let lbl_skip = a.new_label();
        a.mov_rm64(Reg::R8, Reg::Rbp, OFF_MAC_P_AT + k * 8);
        a.cmp_ri64(Reg::R8, -1);
        a.jcc(Cc::E, lbl_skip);
        a.cmp_rr64(Reg::R8, Reg::R9);
        a.jcc(Cc::A, lbl_skip);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_MAC_P_VAL + k * 4);
        a.mov_mi64_sext32(Reg::Rbp, OFF_MAC_P_AT + k * 8, -1);
        a.mov_mi32(Reg::Rbp, OFF_MAC_P_VAL + k * 4, 0);
        emit_commit_vu_mac_eax(a);
        a.bind(lbl_skip);
    }
    a.bind(lbl_no_mac);

    let lbl_no_clip = a.new_label();
    a.cmp_mi64(Reg::Rbp, OFF_CLIP_P_AT, -1);
    a.jcc(Cc::E, lbl_no_clip);
    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_VU_CLIP_PTR);
    a.mov_rm32(Reg::Rax, Reg::R8, 0);
    for k in (0..4i32).rev() {
        let lbl_skip = a.new_label();
        a.cmp_mi64(Reg::Rbp, OFF_CLIP_P_AT + k * 8, -1);
        a.jcc(Cc::E, lbl_skip);
        a.shl_ri32(Reg::Rax, 6);
        a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_CLIP_P_BITS + k * 4);
        a.and_ri32(Reg::Rcx, 0x3F);
        a.or_rr32(Reg::Rax, Reg::Rcx);
        a.bind(lbl_skip);
    }
    a.and_ri32(Reg::Rax, 0x00FF_FFFF);
    a.mov_mr32(Reg::R8, 0, Reg::Rax);
    for k in 0..4i32 {
        a.mov_mi64_sext32(Reg::Rbp, OFF_CLIP_P_AT + k * 8, -1);
        a.mov_mi32(Reg::Rbp, OFF_CLIP_P_BITS + k * 4, 0);
    }
    a.bind(lbl_no_clip);
}

/// Emits the zero-Rust direct EE->VU0 microprogram bridge trampoline.
fn emit_direct_from_ee_trampoline(code: &mut CodeMemory, a: &mut Asm) -> Result<*const u8, String> {
    a.clear();
    let lbl_fail_fast = a.new_label();
    let lbl_flush_only = a.new_label();
    let lbl_deferred_ok = a.new_label();
    let lbl_check_release_end = a.new_label();

    // Fast pre-checks (touching only caller-saved `Rax, R8..R11` on Unix & Win64).
    a.cmp_mi8(ABI_ARG0, OFF_VU_DIRECT_READY, 0);
    a.jcc(Cc::E, lbl_fail_fast);
    a.cmp_mi8(ABI_ARG1, REQ_CALL_DUE, 0);
    a.jcc(Cc::E, lbl_flush_only);

    // Lookup 32-byte `Vu0DirectSlot` at `((call_addr & 0xFF8) << 2)`.
    a.mov_rm32(Reg::Rax, ABI_ARG1, REQ_CALL_ADDR);
    a.and_ri32(Reg::Rax, 0x0FF8);
    a.shl_ri32(Reg::Rax, 2);
    a.mov_rm64(Reg::R8, ABI_ARG0, OFF_VU_DIRECT_SLOTS_PTR);
    a.test_rr64(Reg::R8, Reg::R8);
    a.jcc(Cc::E, lbl_fail_fast);
    a.add_rr64(Reg::R8, Reg::Rax);
    a.mov_rm64(Reg::R9, Reg::R8, SLOT_CODE);
    a.test_rr64(Reg::R9, Reg::R9);
    a.jcc(Cc::E, lbl_fail_fast);

    // `end_at = call_at + slot.cycles`, require `end_at <= req.end`.
    a.mov_rm64(Reg::R10, ABI_ARG1, REQ_CALL_AT);
    a.movzx_rm8(Reg::Rax, Reg::R8, SLOT_CYCLES);
    a.mov_rr64(Reg::R11, Reg::R10);
    a.add_rr64(Reg::R11, Reg::Rax);
    a.cmp_rm64(Reg::R11, ABI_ARG1, REQ_END);
    a.jcc(Cc::A, lbl_fail_fast);

    // Check deferred FMAC state from a previous direct call.
    // - If `call_at >= deferred_end_at + 4`: all hazards & flags expired.
    // - If `call_at < deferred_end_at + 4`: still eligible when no pending CLIP,
    //   `end_at >= deferred_end_at + 4` (old exit_writes expire before this block ends),
    //   and `(vu_deferred_exit_mask & slot.entry_reads) == 0` (proven zero RAW stall).
    a.mov_rm64(Reg::Rax, ABI_ARG0, OFF_VU_DEFERRED_END_AT);
    a.test_rr64(Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, lbl_deferred_ok);
    a.add_ri64(Reg::Rax, 4);
    a.cmp_rr64(Reg::R10, Reg::Rax);
    a.jcc(Cc::Ae, lbl_deferred_ok);
    a.cmp_rr64(Reg::R11, Reg::Rax);
    a.jcc(Cc::B, lbl_fail_fast);
    a.cmp_mi64(ABI_ARG0, OFF_CLIP_P_AT, -1);
    a.jcc(Cc::Ne, lbl_fail_fast);
    a.mov_rm32(Reg::Rax, ABI_ARG0, OFF_VU_DEFERRED_EXIT_MASK);
    a.and_rr32(Reg::Rax, Reg::Rax); // keep Rax in 32-bit
    a.mov_rm32(Reg::R10, Reg::R8, SLOT_ENTRY_READS);
    a.test_rr32(Reg::Rax, Reg::R10);
    a.jcc(Cc::Ne, lbl_fail_fast);
    a.bind(lbl_deferred_ok);

    // `release_at = end_at - (is_qmtc2_i && early ? 1 : 0)`, checking `delay_uses`.
    a.mov_rr64(Reg::Rax, Reg::R11);
    a.cmp_mi8(ABI_ARG1, REQ_IS_QMTC2_I, 0);
    a.jcc(Cc::E, lbl_check_release_end);
    a.cmp_mi8(Reg::R8, SLOT_EARLY, 0);
    a.jcc(Cc::E, lbl_check_release_end);
    a.movzx_rm8(Reg::Rax, ABI_ARG1, REQ_RD);
    a.and_ri32(Reg::Rax, 31);
    a.bt_mr32(Reg::R8, SLOT_DELAY_USES, Reg::Rax);
    a.jcc(Cc::B, lbl_fail_fast); // CF == 1 (`Cc::B` == `JB`/`JC`) -> delay slot uses `rd`!
    a.lea_mem(Reg::Rax, Reg::R11, -1);

    a.bind(lbl_check_release_end);
    // Require `release_at < req.end`.
    a.cmp_rm64(Reg::Rax, ABI_ARG1, REQ_END);
    a.jcc(Cc::Ae, lbl_fail_fast);

    // Committed to fast path! Save callee-saved regs (16-byte aligned RSP).
    a.push(Reg::Rbp);
    a.push(Reg::Rbx);
    a.push(Reg::R12);
    a.push(Reg::R13);
    a.push(Reg::R14);
    #[cfg(windows)]
    {
        a.push(Reg::Rdi);
        a.push(Reg::Rsi);
        a.sub_ri64(Reg::Rsp, 32);
    }
    a.mov_rr64(Reg::Rbp, ABI_ARG0); // vu_ctx
    a.mov_rr64(Reg::R12, ABI_ARG1); // req
    a.mov_rr64(Reg::R13, Reg::R8); // &slot
    a.mov_rr64(Reg::R14, Reg::Rax); // release_at
    a.mov_rr64(Reg::Rbx, Reg::R9); // slot.code

    // 1. Drain any due (`<= call_at`) deferred MAC/CLIP flags from a previous direct VU0 call,
    //    leaving `mac_p_at[k] > call_at` live in `vu_ctx` for the next compiled block.
    let lbl_deferred_clean = a.new_label();
    a.cmp_mi64(Reg::Rbp, OFF_VU_DEFERRED_END_AT, 0);
    a.jcc(Cc::E, lbl_deferred_clean);
    a.mov_rm64(Reg::R9, Reg::R12, REQ_CALL_AT);
    emit_drain_pending_le_r9(a);
    a.mov_mi64_sext32(Reg::Rbp, OFF_VU_DEFERRED_END_AT, 0);
    a.mov_mi64_sext32(Reg::Rbp, OFF_VU_DEFERRED_COMMIT_AT, 0);
    a.mov_mi32(Reg::Rbp, OFF_VU_DEFERRED_EXIT_MASK, 0);
    a.bind(lbl_deferred_clean);

    // 2. Keep `Machine::deadline` in lockstep (`deadline.earlier(call_at + slice)`).
    let lbl_deadline_ok = a.new_label();
    a.mov_rm64(Reg::Rax, Reg::R12, REQ_CALL_AT);
    a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_VU_SLICE_CYCLES);
    a.add_rr64(Reg::Rax, Reg::Rcx);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_DEADLINE_PTR);
    a.cmp_rm64(Reg::Rax, Reg::Rdx, 0);
    a.jcc(Cc::Ae, lbl_deadline_ok);
    a.mov_mr64(Reg::Rdx, 0, Reg::Rax);
    a.bind(lbl_deadline_ok);

    // 3. Marshal minimal `slot.flags` state into `vu_ctx`.
    a.mov_rm64(Reg::Rax, Reg::R12, REQ_CALL_AT);
    a.mov_mr64(Reg::Rbp, OFF_CYCLES, Reg::Rax);
    a.movzx_rm8(Reg::Rcx, Reg::R13, SLOT_CYCLES);
    a.add_rr64(Reg::Rax, Reg::Rcx);
    a.mov_mr64(Reg::Rbp, OFF_LIMIT, Reg::Rax);

    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_MAC_PTR);
    a.movzx_rm16(Reg::Rax, Reg::Rdx, 0);
    a.mov_mr32(Reg::Rbp, OFF_MAC_FLAGS, Reg::Rax);

    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_STATUS_PTR);
    a.movzx_rm16(Reg::Rcx, Reg::Rdx, 0);
    a.mov_mr32(Reg::Rbp, OFF_STATUS_FLAGS, Reg::Rcx);

    a.movzx_rm8(Reg::Rsi, Reg::R13, SLOT_FLAGS);
    let lbl_no_in_q = a.new_label();
    a.test_ri32(Reg::Rsi, u32::from(REL_USES_Q));
    a.jcc(Cc::E, lbl_no_in_q);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_Q_PTR);
    a.mov_rm32(Reg::Rax, Reg::Rdx, 0);
    a.mov_mr32(Reg::Rbp, OFF_Q, Reg::Rax);
    a.and_ri32(Reg::Rcx, FDIV_FLAGS);
    a.mov_mr32(Reg::Rbp, OFF_Q + 4, Reg::Rcx);
    a.mov_mr32(Reg::Rbp, OFF_PENDING_FDIV_FLAGS, Reg::Rcx);
    a.bind(lbl_no_in_q);

    let lbl_no_in_i = a.new_label();
    a.test_ri32(Reg::Rsi, u32::from(REL_USES_I));
    a.jcc(Cc::E, lbl_no_in_i);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_I_PTR);
    a.mov_rm32(Reg::Rax, Reg::Rdx, 0);
    a.mov_mr32(Reg::Rbp, OFF_I_REG, Reg::Rax);
    a.bind(lbl_no_in_i);

    let lbl_no_in_clip = a.new_label();
    a.test_ri32(Reg::Rsi, u32::from(REL_USES_CLIP));
    a.jcc(Cc::E, lbl_no_in_clip);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_CLIP_PTR);
    a.mov_rm32(Reg::Rax, Reg::Rdx, 0);
    a.and_ri32(Reg::Rax, 0x00FF_FFFF);
    a.mov_mr32(Reg::Rbp, OFF_CLIP_FLAGS, Reg::Rax);
    a.bind(lbl_no_in_clip);

    // Increment `vu0_jit.stats.entries += 1`.
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_STATS_ENTRIES_PTR);
    a.add_mi64_i8(Reg::Rdx, 0, 1);

    // 4. Enter compiled VU0 block directly (MXCSR already `VU_MXCSR`).
    a.mov_rr64(ABI_ARG0, Reg::Rbp);
    a.mov_rr64(ABI_ARG1, Reg::Rbx);
    a.call_mem(Reg::Rbp, OFF_ENTER_FROM_EE_PTR);

    // 5. Commit VU0 architectural registers back into `Vu`.
    a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_TPC);
    a.and_ri32(Reg::Rax, 0x0FF8);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_TPC_PTR);
    a.mov_mr16(Reg::Rdx, 0, Reg::Rax);

    a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_MAC_FLAGS);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_MAC_PTR);
    a.mov_mr16(Reg::Rdx, 0, Reg::Rax);

    a.movzx_rm8(Reg::Rsi, Reg::R13, SLOT_FLAGS);
    let lbl_no_out_i = a.new_label();
    a.test_ri32(Reg::Rsi, u32::from(REL_USES_I));
    a.jcc(Cc::E, lbl_no_out_i);
    a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_I_REG);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_I_PTR);
    a.mov_mr32(Reg::Rdx, 0, Reg::Rax);
    a.bind(lbl_no_out_i);

    let lbl_no_out_clip = a.new_label();
    a.test_ri32(Reg::Rsi, u32::from(REL_USES_CLIP));
    a.jcc(Cc::E, lbl_no_out_clip);
    a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_FLAGS);
    a.and_ri32(Reg::Rax, 0x00FF_FFFF);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_CLIP_PTR);
    a.mov_mr32(Reg::Rdx, 0, Reg::Rax);
    a.bind(lbl_no_out_clip);

    let lbl_no_out_q = a.new_label();
    let lbl_out_status_store = a.new_label();
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_STATUS_PTR);
    a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_STATUS_FLAGS);
    a.and_ri32(Reg::Rax, !FDIV_FLAGS);
    a.test_ri32(Reg::Rsi, u32::from(REL_USES_Q));
    a.jcc(Cc::E, lbl_no_out_q);
    a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_Q + 4);
    a.and_ri32(Reg::Rcx, FDIV_FLAGS);
    a.or_rr32(Reg::Rax, Reg::Rcx);
    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_VU_Q_PTR);
    a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_Q);
    a.mov_mr32(Reg::R8, 0, Reg::Rcx);
    a.cmp_mi64(Reg::Rbp, OFF_FDIV_READY_AT, -1);
    a.jcc(Cc::E, lbl_out_status_store);
    a.mov_mi64_sext32(Reg::Rbp, OFF_FDIV_READY_AT, -1);
    a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_PENDING_Q);
    a.mov_mr32(Reg::R8, 0, Reg::Rcx);
    a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_PENDING_FDIV_FLAGS);
    a.and_ri32(Reg::Rcx, FDIV_CURRENT);
    a.and_ri32(Reg::Rax, !FDIV_CURRENT);
    a.or_rr32(Reg::Rax, Reg::Rcx);
    a.shl_ri32(Reg::Rcx, 6);
    a.or_rr32(Reg::Rax, Reg::Rcx);
    a.jmp(lbl_out_status_store);

    a.bind(lbl_no_out_q);
    a.movzx_rm16(Reg::Rcx, Reg::Rdx, 0);
    a.and_ri32(Reg::Rcx, FDIV_FLAGS);
    a.or_rr32(Reg::Rax, Reg::Rcx);
    a.bind(lbl_out_status_store);
    a.mov_mr16(Reg::Rdx, 0, Reg::Rax);

    // `vu.interlock_released = if is_qmtc2_i != 0 { 0 } else { slot.early }`.
    let lbl_store_interlock = a.new_label();
    a.xor_rr32(Reg::Rax, Reg::Rax);
    a.cmp_mi8(Reg::R12, REQ_IS_QMTC2_I, 0);
    a.jcc(Cc::Ne, lbl_store_interlock);
    a.movzx_rm8(Reg::Rax, Reg::R13, SLOT_EARLY);
    a.bind(lbl_store_interlock);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_INTERLOCK_RELEASED_PTR);
    a.mov_mr8(Reg::Rdx, 0, Reg::Rax);

    // `cur_now = max(req.now, release_at)` in `Rax`, `stall_delta = cur_now - req.now` in `Rcx`.
    let lbl_has_stall = a.new_label();
    let lbl_got_cur_now = a.new_label();
    a.mov_rm64(Reg::Rax, Reg::R12, REQ_NOW);
    a.mov_rr64(Reg::Rcx, Reg::R14);
    a.cmp_rr64(Reg::Rcx, Reg::Rax);
    a.jcc(Cc::A, lbl_has_stall);
    a.xor_rr32(Reg::Rcx, Reg::Rcx);
    a.jmp(lbl_got_cur_now);
    a.bind(lbl_has_stall);
    a.sub_rr64(Reg::Rcx, Reg::Rax);
    a.mov_rr64(Reg::Rax, Reg::R14);
    a.bind(lbl_got_cur_now);
    a.mov_mr64(Reg::R12, REQ_STALL_DELTA, Reg::Rcx);

    // Check if any pending `exit_writes` / `mac_p` / `clip_p` remain in `vu_ctx`.
    let lbl_has_pending = a.new_label();
    let lbl_no_pending = a.new_label();
    let lbl_defer_pending = a.new_label();
    let lbl_success = a.new_label();
    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_CYCLES); // r8 = end_at
    a.cmp_mi32(Reg::Rbp, OFF_EXIT_WRITES, 0);
    a.jcc(Cc::Ne, lbl_has_pending);
    a.cmp_mi64(Reg::Rbp, OFF_MAC_P_AT, -1);
    a.jcc(Cc::Ne, lbl_has_pending);
    a.test_ri32(Reg::Rsi, u32::from(REL_USES_CLIP));
    a.jcc(Cc::E, lbl_no_pending);
    a.cmp_mi64(Reg::Rbp, OFF_CLIP_P_AT, -1);
    a.jcc(Cc::Ne, lbl_has_pending);

    a.bind(lbl_no_pending);
    a.mov_rr64(Reg::Rcx, Reg::R8);
    a.cmp_rr64(Reg::Rax, Reg::Rcx);
    a.cmovcc64(Cc::A, Reg::Rcx, Reg::Rax);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_AT_PTR);
    a.mov_mr64(Reg::Rdx, 0, Reg::Rcx);
    a.mov_mi8(Reg::R12, REQ_OUT_VU0_BUSY, 0);
    a.jmp(lbl_success);

    a.bind(lbl_has_pending);
    a.lea_mem(Reg::Rcx, Reg::R8, 4);
    a.cmp_rr64(Reg::Rax, Reg::Rcx);
    a.jcc(Cc::B, lbl_defer_pending);
    // `cur_now >= end_at + 4`: commit all expired pending state right now -> busy = 0!
    a.mov_rr64(Reg::R14, Reg::Rax);
    emit_commit_all_pending(a);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_AT_PTR);
    a.mov_mr64(Reg::Rdx, 0, Reg::R14);
    a.mov_mi8(Reg::R12, REQ_OUT_VU0_BUSY, 0);
    a.jmp(lbl_success);

    a.bind(lbl_defer_pending);
    a.mov_mr64(Reg::Rbp, OFF_VU_DEFERRED_END_AT, Reg::R8);
    a.mov_mr64(Reg::Rbp, OFF_VU_DEFERRED_COMMIT_AT, Reg::Rax);
    a.mov_rm32(Reg::Rcx, Reg::R13, SLOT_EXIT_WRITES);
    a.mov_mr32(Reg::Rbp, OFF_VU_DEFERRED_EXIT_MASK, Reg::Rcx);
    a.mov_mr8(Reg::Rbp, OFF_VU_DEFERRED_FLAGS, Reg::Rsi);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_AT_PTR);
    a.mov_mr64(Reg::Rdx, 0, Reg::R8);
    a.mov_mi8(Reg::R12, REQ_OUT_VU0_BUSY, VU0_FLAGS_DUE | VU0_DIRECT_PENDING);

    a.bind(lbl_success);
    a.xor_rr32(Reg::Rax, Reg::Rax);
    #[cfg(windows)]
    {
        a.add_ri64(Reg::Rsp, 32);
        a.pop(Reg::Rsi);
        a.pop(Reg::Rdi);
    }
    a.pop(Reg::R14);
    a.pop(Reg::R13);
    a.pop(Reg::R12);
    a.pop(Reg::Rbx);
    a.pop(Reg::Rbp);
    a.ret();

    // Flush-only path (`req.call_due == 0`): commit expired deferred FMAC state if `now >= end + 4`.
    a.bind(lbl_flush_only);
    a.mov_rm64(Reg::R10, ABI_ARG0, OFF_VU_DEFERRED_END_AT);
    a.test_rr64(Reg::R10, Reg::R10);
    a.jcc(Cc::E, lbl_fail_fast);
    a.add_ri64(Reg::R10, 4);
    a.mov_rm64(Reg::R11, ABI_ARG1, REQ_NOW);
    a.cmp_rr64(Reg::R11, Reg::R10);
    a.jcc(Cc::B, lbl_fail_fast);
    a.push(Reg::Rbp);
    a.push(Reg::Rbx);
    a.push(Reg::R12);
    a.push(Reg::R13);
    a.push(Reg::R14);
    #[cfg(windows)]
    {
        a.push(Reg::Rdi);
        a.push(Reg::Rsi);
        a.sub_ri64(Reg::Rsp, 32);
    }
    a.mov_rr64(Reg::Rbp, ABI_ARG0);
    a.mov_rr64(Reg::R12, ABI_ARG1);
    a.mov_rr64(Reg::R14, Reg::R11); // req.now
    emit_commit_all_pending(a);
    a.mov_mi64_sext32(Reg::Rbp, OFF_VU_DEFERRED_END_AT, 0);
    a.mov_mi64_sext32(Reg::Rbp, OFF_VU_DEFERRED_COMMIT_AT, 0);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU_AT_PTR);
    a.mov_mr64(Reg::Rdx, 0, Reg::R14);
    a.mov_mi64_sext32(Reg::R12, REQ_STALL_DELTA, 0);
    a.mov_mi8(Reg::R12, REQ_OUT_VU0_BUSY, 0);
    a.jmp(lbl_success);

    a.bind(lbl_fail_fast);
    a.mov_ri32(Reg::Rax, 1);
    a.ret();

    code.align(16);
    code.push(a.finish())
        .ok_or_else(|| "failed to allocate vu direct bridge trampoline".to_string())
}

/// Direct O(1) constant-target `jmp rel32` block chaining for `target_tpc` (8-byte aligned).
fn emit_chain_dispatch_const(
    a: &mut Asm,
    target_tpc: u16,
    stall: i32,
    schedule: &Schedule,
    pending_links: &mut Vec<VuPendingLink>,
) {
    if stall > 0 {
        a.add_ri64(Reg::R13, stall);
    }
    let lbl_limit = a.new_label();
    let lbl_fallback = a.new_label();
    a.cmp_rr64(Reg::R13, Reg::R14);
    a.jcc(Cc::Ae, lbl_limit);
    let site_off = a.jmp_patchable(lbl_fallback);
    pending_links.push(VuPendingLink { site_off, target_tpc });

    a.bind(lbl_fallback);
    a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_DISPATCH_PTR);
    // `exit_uncompiled_trampoline` / `exit_interp_trampoline` expect `EDI = target_tpc`.
    a.mov_ri32(Reg::Rdi, u32::from(target_tpc));
    a.jmp_mem(Reg::Rax, i32::from(target_tpc));

    a.bind(lbl_limit);
    if stall > 0 {
        schedule.emit_exit_writes(a, schedule.pairs.len(), -stall);
        a.mov_rr64(Reg::R13, Reg::R14);
    }
    a.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(target_tpc));
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
    a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
}

/// 2-way static direct `jmp rel32` chaining for a VU conditional branch (`EDI`
/// already holds either `taken_tpc` or `fallthrough_tpc`).
fn emit_chain_dispatch_pair(
    a: &mut Asm,
    code: &[u8],
    [taken, fallthrough]: [(u16, i32); 2],
    schedule: &Schedule,
    pending_links: &mut Vec<VuPendingLink>,
) {
    let lbl_limit = a.new_label();
    let lbl_taken = a.new_label();
    a.cmp_rr64(Reg::R13, Reg::R14);
    a.jcc(Cc::Ae, lbl_limit);
    a.cmp_ri32(Reg::Rdi, i32::from(taken.0));
    a.jcc(Cc::E, lbl_taken);
    let mut fallbacks = [(a.new_label(), fallthrough.0), (a.new_label(), taken.0)];
    for (i, (target_tpc, stall)) in [fallthrough, taken].into_iter().enumerate() {
        if i == 1 {
            a.bind(lbl_taken);
        }
        schedule.emit_writes_past_end(a, code, target_tpc);
        if stall > 0 {
            a.lea_mem(Reg::Rax, Reg::R13, stall);
            a.cmp_rr64(Reg::Rax, Reg::R14);
            a.jcc(Cc::Ae, lbl_limit);
            a.mov_rr64(Reg::R13, Reg::Rax);
        }
        let site_off = a.jmp_patchable(fallbacks[i].0);
        pending_links.push(VuPendingLink { site_off, target_tpc });
    }
    for (label, target_tpc) in &mut fallbacks {
        a.bind(*label);
        a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_DISPATCH_PTR);
        a.jmp_mem(Reg::Rax, i32::from(*target_tpc));
    }

    a.bind(lbl_limit);
    if taken.1 > 0 || fallthrough.1 > 0 {
        schedule.emit_exit_writes(a, schedule.pairs.len(), 0);
        a.mov_rr64(Reg::R13, Reg::R14);
    }
    a.mov_mr32(Reg::Rbp, OFF_TPC, Reg::Rdi);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
    a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
}

/// Direct O(1) block-to-block dispatch for `EDI = next_tpc` (8-byte aligned!). `stalls` has the
/// cycles that the program waits at each address, when it can wait at all.
fn emit_chain_dispatch(a: &mut Asm, schedule: &Schedule, stalls: Option<*const u8>) {
    let lbl_limit = a.new_label();
    a.cmp_rr64(Reg::R13, Reg::R14);
    a.jcc(Cc::Ae, lbl_limit);
    if let Some(stalls) = stalls {
        a.mov_ri64(Reg::Rcx, stalls as u64);
        a.mov_rr32(Reg::Rax, Reg::Rdi);
        a.shr_ri32(Reg::Rax, 3);
        a.movzx_rm8_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 0, 0);
        a.add_rr64(Reg::Rax, Reg::R13);
        a.cmp_rr64(Reg::Rax, Reg::R14);
        a.jcc(Cc::Ae, lbl_limit);
        a.mov_rr64(Reg::R13, Reg::Rax);
    }
    a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_DISPATCH_PTR);
    // `EDI` is already `slot * 8`, which is the exact byte offset into `[*const u8]`.
    a.jmp_sib(Reg::Rax, Reg::Rdi, 0, 0);

    a.bind(lbl_limit);
    if stalls.is_some() {
        schedule.emit_exit_writes(a, schedule.pairs.len(), 0);
        a.mov_rr64(Reg::R13, Reg::R14);
    }
    a.mov_mr32(Reg::Rbp, OFF_TPC, Reg::Rdi);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
    a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
}

impl CachedProgram {
    /// The stall at each address of `code` after the block of `schedule`, or `None` when the
    /// program waits nowhere.
    fn stalls_at_targets(&mut self, code: &[u8], schedule: &Schedule) -> Option<*const u8> {
        let writes = schedule.writes_before(schedule.pairs.len());
        if writes.is_empty() {
            return None;
        }
        let known = self.jump_stalls.iter().position(|(w, _)| *w == writes);
        let index = known.unwrap_or_else(|| {
            if self.first_reads.is_empty() {
                self.first_reads = first_reads(code);
            }
            let written = writes.iter().fold(0u32, |set, w| set | 1 << (w.0 & 0x1F));
            let reads = self.first_reads.iter().enumerate();
            let stalls = reads.map(|(slot, &reads)| match reads & written {
                0 => 0,
                _ => stall_for_writes(code, (slot * 8) as u16, &writes) as u8,
            });
            let stalls = stalls.collect();
            self.jump_stalls.push((writes, stalls));
            self.jump_stalls.len() - 1
        });
        let stalls = &self.jump_stalls[index].1;
        stalls.iter().any(|&s| s != 0).then_some(stalls.as_ptr())
    }
}

/// For each pair of `code`, a bit for each vector register that it or one of the next two reads.
fn first_reads(code: &[u8]) -> Vec<u32> {
    let own: Vec<u32> = code
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| {
            let (ctrl, upper) = decode_upper(u32::from_le_bytes([c[4], c[5], c[6], c[7]]));
            let lower = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let lower = if ctrl.i { LowerOp::Nop } else { decode_lower(lower) };
            let mut set = 0;
            for_each_fmac_read(upper.unwrap_or(UpperOp::Nop), lower, |reg, mask| {
                set |= u32::from(mask != 0) << (reg & 0x1F);
            });
            set
        })
        .collect();
    (0..own.len())
        .map(|i| (0..FMAC_LATENCY - 1).fold(0, |set, n| set | own[(i + n) % own.len()]))
        .collect()
}

#[inline]
const fn can_inline_upper(op: UpperOp) -> bool {
    // All VU upper instructions are inlineable in native SSE2!
    let _ = op;
    true
}

#[inline]
const fn is_lower_branch(op: LowerOp) -> bool {
    op.is_branch()
}

#[inline]
const fn can_inline_lower(op: LowerOp, is_vu1: bool, inline_xgkick: bool) -> bool {
    match op {
        LowerOp::Nop
        | LowerOp::Loi(_)
        | LowerOp::Div { .. }
        | LowerOp::Sqrt { .. }
        | LowerOp::Rsqrt { .. }
        | LowerOp::WaitQ
        | LowerOp::Iadd { .. }
        | LowerOp::Isub { .. }
        | LowerOp::Iaddi { .. }
        | LowerOp::Iaddiu { .. }
        | LowerOp::Isubiu { .. }
        | LowerOp::Iand { .. }
        | LowerOp::Ior { .. }
        | LowerOp::Move { .. }
        | LowerOp::Mr32 { .. }
        | LowerOp::Lqi { .. }
        | LowerOp::Sqi { .. }
        | LowerOp::Lqd { .. }
        | LowerOp::Sqd { .. }
        | LowerOp::Lq { .. }
        | LowerOp::Sq { .. }
        | LowerOp::Mtir { .. }
        | LowerOp::Mfir { .. }
        | LowerOp::Ilwr { .. }
        | LowerOp::Iswr { .. }
        | LowerOp::Ilw { .. }
        | LowerOp::Isw { .. }
        | LowerOp::Fcset { .. }
        | LowerOp::Fcget { .. }
        | LowerOp::Fcand { .. }
        | LowerOp::Fcor { .. }
        | LowerOp::Fceq { .. }
        | LowerOp::Fmand { .. }
        | LowerOp::Fmeq { .. }
        | LowerOp::Fmor { .. }
        | LowerOp::Fsset { .. }
        | LowerOp::Fsand { .. }
        | LowerOp::Fseq { .. }
        | LowerOp::Fsor { .. }
        | LowerOp::Xitop { .. }
        | LowerOp::Xtop { .. } => true,
        LowerOp::Mfp { .. } | LowerOp::WaitP | LowerOp::Efu { .. } => is_vu1,
        LowerOp::XgKick { .. } => inline_xgkick,
        _ => false,
    }
}

/// Returns the non-zero VF register written by `upper`, if any.
const fn upper_dest_vf(op: UpperOp) -> Option<u8> {
    let reg = match op {
        UpperOp::Add { fd, .. }
        | UpperOp::AddBc { fd, .. }
        | UpperOp::AddI { fd, .. }
        | UpperOp::AddQ { fd, .. }
        | UpperOp::Sub { fd, .. }
        | UpperOp::SubBc { fd, .. }
        | UpperOp::SubI { fd, .. }
        | UpperOp::SubQ { fd, .. }
        | UpperOp::Mul { fd, .. }
        | UpperOp::MulBc { fd, .. }
        | UpperOp::MulI { fd, .. }
        | UpperOp::MulQ { fd, .. }
        | UpperOp::Madd { fd, .. }
        | UpperOp::MaddBc { fd, .. }
        | UpperOp::MaddI { fd, .. }
        | UpperOp::MaddQ { fd, .. }
        | UpperOp::Msub { fd, .. }
        | UpperOp::MsubBc { fd, .. }
        | UpperOp::MsubI { fd, .. }
        | UpperOp::MsubQ { fd, .. }
        | UpperOp::Opmsub { fd, .. }
        | UpperOp::Max { fd, .. }
        | UpperOp::MaxBc { fd, .. }
        | UpperOp::MaxI { fd, .. }
        | UpperOp::Mini { fd, .. }
        | UpperOp::MiniBc { fd, .. }
        | UpperOp::MiniI { fd, .. } => fd,
        UpperOp::Abs { ft, .. } | UpperOp::Itof { ft, .. } | UpperOp::Ftoi { ft, .. } => ft,
        _ => 0,
    };
    let r = reg & 0x1F;
    if r == 0 { None } else { Some(r) }
}

/// Returns whether `lower` reads VF register `vf_reg` (`1..=31`).
const fn lower_reads_vf(op: LowerOp, vf_reg: u8) -> bool {
    match op {
        LowerOp::Move { fs, .. }
        | LowerOp::Mr32 { fs, .. }
        | LowerOp::Sqi { fs, .. }
        | LowerOp::Sqd { fs, .. }
        | LowerOp::Sq { fs, .. }
        | LowerOp::Mtir { fs, .. } => (fs & 0x1F) == vf_reg,
        LowerOp::Div { fs, ft, .. } | LowerOp::Rsqrt { fs, ft, .. } => {
            (fs & 0x1F) == vf_reg || (ft & 0x1F) == vf_reg
        }
        LowerOp::Sqrt { ft, .. } => (ft & 0x1F) == vf_reg,
        LowerOp::Efu { fs, .. } => (fs & 0x1F) == vf_reg,
        _ => false,
    }
}

#[inline]
const fn vf_off(r: u8) -> i32 {
    ((r & 0x1F) as i32) * 16
}

#[inline]
const fn vi_off(r: u8) -> i32 {
    ((r & 0x0F) as i32) * 2
}

#[inline]
const fn bc_shuf(bc: Bc) -> u8 {
    let i = bc.index() as u8;
    i | (i << 2) | (i << 4) | (i << 6)
}

/// Puts the lanes of `old` that `written` (bit 3 = x) leaves out into `v`. Uses `Xmm2`.
fn emit_keep_lanes(a: &mut Asm, v: Xmm, old: Xmm, written: u8) {
    if a.sse41 {
        // Lane x is bit 0 here.
        a.blendps_xxi(v, old, !written.reverse_bits() >> 4);
    } else {
        a.movups_xm(Xmm::Xmm2, Reg::Rbp, OFF_LANE_MASKS + i32::from(written) * 16);
        a.andps_xx(v, Xmm::Xmm2);
        a.andnps_xx(Xmm::Xmm2, old);
        a.orps_xx(v, Xmm::Xmm2);
    }
}

/// Emits masked write of `src_xmm` to `[base + index + disp]` using `Xmm2`/`Xmm3`.
fn emit_masked_store_sib(
    a: &mut Asm,
    base: Reg,
    index: Reg,
    disp: i32,
    dest: FieldMask,
    src_xmm: Xmm,
) {
    let m = dest.0 & 0x0F;
    if m == 0 {
        return;
    }
    if m == 0x0F {
        a.movups_mx_sib(base, index, 0, disp, src_xmm);
        return;
    }
    a.movups_xm_sib(Xmm::Xmm3, base, index, 0, disp);
    emit_keep_lanes(a, src_xmm, Xmm::Xmm3, m);
    a.movups_mx_sib(base, index, 0, disp, src_xmm);
}

/// I and IS in the status register, which a division of 0 by 0 or a negative root sets.
const FDIV_INVALID: u32 = 0x410;
/// D and DS, which any other division by 0 sets.
const FDIV_BY_ZERO: u32 = 0x820;
/// I and D. A division that ends sets or clears both.
const FDIV_CURRENT: u32 = 0x030;
const FDIV_FLAGS: u32 = FDIV_INVALID | FDIV_BY_ZERO;

/// Ends a division: `Q` and the status flags take its results. Clobbers `Rcx`.
fn emit_fdiv_end(a: &mut Asm) {
    a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_PENDING_Q);
    a.mov_mr64(Reg::Rbp, OFF_Q, Reg::Rcx);
}

/// The flags of a division that starts, before those that it sets.
fn emit_fdiv_clear_flags(a: &mut Asm) {
    a.and_mi32(Reg::Rbp, OFF_PENDING_FDIV_FLAGS, !FDIV_CURRENT);
}

/// The flags of a division by zero, where `num` is what is divided. Clobbers `Rsi`.
fn emit_fdiv_by_zero_flags(a: &mut Asm, num: Reg) {
    let lbl_by_zero = a.new_label();
    a.mov_ri32(Reg::Rsi, FDIV_BY_ZERO);
    a.test_ri32(num, 0x7F80_0000);
    a.jcc(Cc::Ne, lbl_by_zero);
    a.mov_ri32(Reg::Rsi, FDIV_INVALID);
    a.bind(lbl_by_zero);
    a.or_mr32(Reg::Rbp, OFF_PENDING_FDIV_FLAGS, Reg::Rsi);
}

/// Puts the flags of a root of `val`, when that is not zero, into `Rsi`.
fn emit_fdiv_root_flags(a: &mut Asm, val: Reg) {
    a.mov_rr32(Reg::Rsi, val);
    a.sar_ri32(Reg::Rsi, 31);
    a.and_ri32(Reg::Rsi, FDIV_INVALID);
}

/// Commits `pending_q -> q` if `fdiv_ready_at <= r13 + cycle_idx`.
fn emit_fdiv_check_commit(a: &mut Asm, cycle_idx: i32, commit_status: bool) {
    let lbl_done = a.new_label();
    a.lea_mem(Reg::Rax, Reg::R13, cycle_idx);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_FDIV_READY_AT);
    a.cmp_rr64(Reg::Rax, Reg::Rdx);
    a.jcc(Cc::B, lbl_done);
    if commit_status {
        emit_commit_mac(a, cycle_idx, true);
    }
    emit_fdiv_end(a);
    // Set fdiv_ready_at = u64::MAX (-1).
    a.mov_mi32(Reg::Rbp, OFF_FDIV_READY_AT, u32::MAX);
    a.mov_mi32(Reg::Rbp, OFF_FDIV_READY_AT + 4, u32::MAX);
    a.bind(lbl_done);
}

/// Commits any pending 4-cycle FMAC CLIP updates whose `ready_at <= r13 + cycle_idx`,
/// from oldest (slot 3) to newest (slot 0). Clobbers `Rax`, `Rcx`, `Rdx`, `Rsi`.
fn emit_commit_clip(a: &mut Asm, cycle_idx: i32) {
    a.lea_mem(Reg::Rsi, Reg::R13, cycle_idx);
    for k in (0..4).rev() {
        let lbl_skip = a.new_label();
        let off_at = OFF_CLIP_P_AT + k * 8;
        let off_bits = OFF_CLIP_P_BITS + k * 4;
        a.mov_rm64(Reg::Rdx, Reg::Rbp, off_at);
        a.cmp_rr64(Reg::Rsi, Reg::Rdx);
        a.jcc(Cc::B, lbl_skip);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_FLAGS);
        a.shl_ri32(Reg::Rax, 6);
        a.mov_rm32(Reg::Rcx, Reg::Rbp, off_bits);
        a.or_rr32(Reg::Rax, Reg::Rcx);
        a.and_ri32(Reg::Rax, 0x00FF_FFFF);
        a.mov_mr32(Reg::Rbp, OFF_CLIP_FLAGS, Reg::Rax);
        a.mov_mi32(Reg::Rbp, off_at, u32::MAX);
        a.mov_mi32(Reg::Rbp, off_at + 4, u32::MAX);
        a.bind(lbl_skip);
    }
}

/// Updates `ctx.status_flags` (current `Z/S/U/O` bits 3..0 and sticky `ZS/SS/US/OS`
/// bits 9..6, preserving `I/D` and existing sticky bits) from 16-bit `mac` in `EAX`.
/// Clobbers `RAX` and `RDX`; preserves `RCX`, `RSI`, and all XMM registers.
fn emit_update_status_from_mac_rax(a: &mut Asm) {
    a.mov_rr32(Reg::Rdx, Reg::Rax);
    a.and_ri32(Reg::Rdx, 0x00FF);
    a.movzx_rm16_sib(Reg::Rdx, Reg::Rbp, Reg::Rdx, 1, OFF_MAC_TO_STATUS_LUT);
    let lbl_no_uo = a.new_label();
    a.test_ri32(Reg::Rax, 0xFF00);
    a.jcc(Cc::E, lbl_no_uo);
    let lbl_no_u = a.new_label();
    a.test_ri32(Reg::Rax, 0x0F00);
    a.jcc(Cc::E, lbl_no_u);
    a.or_ri32(Reg::Rdx, 0x0104); // U (bit 2) | US (bit 8)
    a.bind(lbl_no_u);
    let lbl_no_o = a.new_label();
    a.test_ri32(Reg::Rax, 0xF000);
    a.jcc(Cc::E, lbl_no_o);
    a.or_ri32(Reg::Rdx, 0x0208); // O (bit 3) | OS (bit 9)
    a.bind(lbl_no_o);
    a.bind(lbl_no_uo);
    a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_STATUS_FLAGS);
    a.and_ri32(Reg::Rax, !0x000F);
    a.or_rr32(Reg::Rax, Reg::Rdx);
    a.mov_mr32(Reg::Rbp, OFF_STATUS_FLAGS, Reg::Rax);
}

/// Commits one encoded `mac_p_val` entry in `EAX` (from `[rbp + off_val]`) whose
/// commit cycle is in `RDI`, updating `mac_flags`, `status_flags`, and (when
/// `MAC_ENTRY_FSSET` is set) `q_and_flags[1]`/`pending_q_and_flags[1]` in exact
/// cycle order relative to `fdiv_ready_at`.
/// Clobbers `RAX`, `RDX`, `RDI`; preserves `RCX`, `RSI`, and all XMM registers.
fn emit_commit_mac_entry(a: &mut Asm, off_val: i32, update_status: bool) {
    if !update_status {
        let lbl_skip_mac = a.new_label();
        a.test_ri32(Reg::Rax, MAC_ENTRY_NO_MAC);
        a.jcc(Cc::Ne, lbl_skip_mac);
        a.and_ri32(Reg::Rax, 0xFFFF);
        a.mov_mr32(Reg::Rbp, OFF_MAC_FLAGS, Reg::Rax);
        a.bind(lbl_skip_mac);
        return;
    }

    let lbl_has_fsset = a.new_label();
    let lbl_done = a.new_label();
    a.test_ri32(Reg::Rax, MAC_ENTRY_FSSET);
    a.jcc(Cc::Ne, lbl_has_fsset);
    a.mov_mr32(Reg::Rbp, OFF_MAC_FLAGS, Reg::Rax);
    emit_update_status_from_mac_rax(a);
    a.jmp(lbl_done);

    a.bind(lbl_has_fsset);
    let lbl_skip_mac = a.new_label();
    a.test_ri32(Reg::Rax, MAC_ENTRY_NO_MAC);
    a.jcc(Cc::Ne, lbl_skip_mac);
    a.and_ri32(Reg::Rax, 0xFFFF);
    a.mov_mr32(Reg::Rbp, OFF_MAC_FLAGS, Reg::Rax);
    emit_update_status_from_mac_rax(a);
    a.mov_rm32(Reg::Rax, Reg::Rbp, off_val);
    a.bind(lbl_skip_mac);

    // Extract sticky Status bits 11..6 (`0x0FC0`) into `EAX`.
    a.shr_ri32(Reg::Rax, 16);
    a.and_ri32(Reg::Rax, 0x0FC0);
    // Update `ctx.status_flags` sticky bits while preserving current bits 5..0.
    a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_STATUS_FLAGS);
    a.and_ri32(Reg::Rdx, 0x003F);
    a.or_rr32(Reg::Rdx, Reg::Rax);
    a.mov_mr32(Reg::Rbp, OFF_STATUS_FLAGS, Reg::Rdx);

    // Sync `IS`/`DS` (`0x0C00`) with `q_and_flags[1]` / `pending_q_and_flags[1]`.
    a.and_ri32(Reg::Rax, 0x0C00);
    let lbl_fdiv_not_before = a.new_label();
    let lbl_fdiv_done = a.new_label();
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_FDIV_READY_AT);
    a.cmp_rr64(Reg::Rdx, Reg::Rdi);
    a.jcc(Cc::Ae, lbl_fdiv_not_before);
    // `fdiv_ready_at < at`: FDIV completed strictly before `FSSET`; commit FDIV
    // first (preserving `RCX`), then overwrite `IS`/`DS` with `FSSET`.
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_PENDING_Q);
    a.mov_mr64(Reg::Rbp, OFF_Q, Reg::Rdx);
    a.mov_mi32(Reg::Rbp, OFF_FDIV_READY_AT, u32::MAX);
    a.mov_mi32(Reg::Rbp, OFF_FDIV_READY_AT + 4, u32::MAX);
    a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_Q + 4);
    a.and_ri32(Reg::Rdx, FDIV_CURRENT);
    a.or_rr32(Reg::Rdx, Reg::Rax);
    a.mov_mr32(Reg::Rbp, OFF_Q + 4, Reg::Rdx);
    a.mov_mr32(Reg::Rbp, OFF_PENDING_FDIV_FLAGS, Reg::Rdx);
    a.jmp(lbl_fdiv_done);

    a.bind(lbl_fdiv_not_before);
    a.mov_rr64(Reg::Rdi, Reg::Rdx);
    a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_Q + 4);
    a.and_ri32(Reg::Rdx, FDIV_CURRENT);
    a.or_rr32(Reg::Rdx, Reg::Rax);
    a.mov_mr32(Reg::Rbp, OFF_Q + 4, Reg::Rdx);
    let lbl_fdiv_inflight = a.new_label();
    a.add_ri64(Reg::Rdi, 1);
    a.jcc(Cc::Ne, lbl_fdiv_inflight);
    // No FDIV in flight: mirror `q_and_flags[1]` into `pending_q_and_flags[1]`.
    a.mov_mr32(Reg::Rbp, OFF_PENDING_FDIV_FLAGS, Reg::Rdx);
    a.jmp(lbl_fdiv_done);

    a.bind(lbl_fdiv_inflight);
    // FDIV completes at `>= at`: apply `FSSET` sticky bits before FDIV's `I`/`D`
    // sticky OR when it finishes.
    a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_PENDING_FDIV_FLAGS);
    a.and_ri32(Reg::Rdx, FDIV_CURRENT);
    a.mov_rr32(Reg::Rdi, Reg::Rdx);
    a.shl_ri32(Reg::Rdi, 6);
    a.or_rr32(Reg::Rdx, Reg::Rdi);
    a.or_rr32(Reg::Rdx, Reg::Rax);
    a.mov_mr32(Reg::Rbp, OFF_PENDING_FDIV_FLAGS, Reg::Rdx);

    a.bind(lbl_fdiv_done);
    a.bind(lbl_done);
}

/// Commits all pending 4-cycle FMAC MAC (and optionally Status) updates whose
/// timestamp is `<= R13 + cycle_idx` (oldest slot 3 down to newest slot 0).
fn emit_commit_mac(a: &mut Asm, cycle_idx: i32, update_status: bool) {
    a.lea_mem(Reg::Rsi, Reg::R13, cycle_idx);
    for k in (0..4).rev() {
        let lbl_skip = a.new_label();
        let off_at = OFF_MAC_P_AT + k * 8;
        let off_val = OFF_MAC_P_VAL + k * 4;
        a.mov_rm64(Reg::Rdi, Reg::Rbp, off_at);
        a.cmp_rr64(Reg::Rsi, Reg::Rdi);
        a.jcc(Cc::B, lbl_skip);
        a.mov_rm32(Reg::Rax, Reg::Rbp, off_val);
        emit_commit_mac_entry(a, off_val, update_status);
        a.mov_mi32(Reg::Rbp, off_at, u32::MAX);
        a.mov_mi32(Reg::Rbp, off_at + 4, u32::MAX);
        a.bind(lbl_skip);
    }
}

/// Pushes an encoded MAC/FSSET entry in `ECX` into slot 0 of the 4-cycle FIFO
/// ready at `R13 + cycle_idx + 4`, evicting and committing slot 3 if occupied.
/// Preserves all XMM registers.
fn emit_push_mac_entry_rcx(a: &mut Asm, cycle_idx: i32, update_status: bool) {
    // If slot 3 is occupied (guaranteed >= 4 cycles old), commit it first.
    let lbl_slot3_empty = a.new_label();
    a.mov_rm64(Reg::Rdi, Reg::Rbp, OFF_MAC_P_AT + 24);
    a.lea_mem(Reg::Rsi, Reg::Rdi, 1); // u64::MAX + 1 == 0
    a.xor_rr32(Reg::Rax, Reg::Rax);
    a.cmp_rr64(Reg::Rsi, Reg::Rax);
    a.jcc(Cc::E, lbl_slot3_empty);
    a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_MAC_P_VAL + 12);
    emit_commit_mac_entry(a, OFF_MAC_P_VAL + 12, update_status);
    a.bind(lbl_slot3_empty);

    // Shift slots 2->3, 1->2, 0->1.
    for src in (0..3).rev() {
        let dst = src + 1;
        a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_MAC_P_AT + src * 8);
        a.mov_mr64(Reg::Rbp, OFF_MAC_P_AT + dst * 8, Reg::Rdx);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_MAC_P_VAL + src * 4);
        a.mov_mr32(Reg::Rbp, OFF_MAC_P_VAL + dst * 4, Reg::Rax);
    }
    // Push new entry into slot 0 ready at `r13 + cycle_idx + 4`.
    a.lea_mem(Reg::Rax, Reg::R13, cycle_idx + 4);
    a.mov_mr64(Reg::Rbp, OFF_MAC_P_AT, Reg::Rax);
    a.mov_mr32(Reg::Rbp, OFF_MAC_P_VAL, Reg::Rcx);
}

/// Computes FMAC `MAC` flags (`Z` bits 3..0, `S` bits 7..4 masked by `dest`)
/// from the 4-lane SSE2 FMAC result in `val` and schedules it into the 4-cycle
/// FIFO (`mac_p_at` / `mac_p_val`) at `R13 + cycle_idx + 4`.
/// Preserves `val` (`Xmm0`/`Xmm1`), `Xmm5..Xmm7`, `Xmm11..Xmm15`.
fn emit_schedule_mac(a: &mut Asm, val: Xmm, dest: u8, cycle_idx: i32, mode: MacTrackMode) {
    let update_status = mode == MacTrackMode::MacAndStatus;
    let d = u32::from(dest & 0x0F);
    if d == 0 {
        a.xor_rr32(Reg::Rcx, Reg::Rcx);
    } else {
        // x is the highest bit of each four.
        a.movaps_xx(Xmm::Xmm2, val);
        a.shufps_xxi(Xmm::Xmm2, Xmm::Xmm2, 0x1B);
        a.movmskps_rx(Reg::Rcx, Xmm::Xmm2);
        a.shl_ri32(Reg::Rcx, 4);
        // `VU_MXCSR` has DAZ, so a denormal equals zero.
        a.pxor_xx(Xmm::Xmm3, Xmm::Xmm3);
        a.cmpeqps_xx(Xmm::Xmm3, Xmm::Xmm2);
        a.movmskps_rx(Reg::Rax, Xmm::Xmm3);
        a.or_rr32(Reg::Rcx, Reg::Rax);
        if d != 0x0F {
            a.and_ri32(Reg::Rcx, d << 4 | d);
        }
        a.or_rr32(Reg::Rcx, Reg::Rdi);
    }

    if let MacTrackMode::Now(queue) | MacTrackMode::Entry(_, queue) = mode {
        if queue == MacQueue::Due && matches!(mode, MacTrackMode::Entry(..)) {
            // Entry 0 is the newest one.
            let lbl_none = a.new_label();
            a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_MAC_P_AT);
            a.add_ri64(Reg::Rax, 1);
            a.jcc(Cc::E, lbl_none);
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_MAC_P_VAL);
            a.mov_mr32(Reg::Rbp, OFF_MAC_FLAGS, Reg::Rax);
            a.bind(lbl_none);
        }
        if queue != MacQueue::Empty {
            a.pcmpeqd_xx(Xmm::Xmm2, Xmm::Xmm2);
            a.movups_mx(Reg::Rbp, OFF_MAC_P_AT, Xmm::Xmm2);
            a.movups_mx(Reg::Rbp, OFF_MAC_P_AT + 16, Xmm::Xmm2);
        }
        if let MacTrackMode::Entry(entry, _) = mode {
            a.lea_mem(Reg::Rax, Reg::R13, cycle_idx + 4);
            a.mov_mr64(Reg::Rbp, OFF_MAC_P_AT + i32::from(entry) * 8, Reg::Rax);
            a.mov_mr32(Reg::Rbp, OFF_MAC_P_VAL + i32::from(entry) * 4, Reg::Rcx);
        } else {
            a.mov_mr32(Reg::Rbp, OFF_MAC_FLAGS, Reg::Rcx);
        }
        return;
    }

    emit_push_mac_entry_rcx(a, cycle_idx, update_status);
}

/// Block-level allocation of up to 7 VF registers (`Xmm12..Xmm15`, plus `Xmm9`,
/// `Xmm10`, `Xmm7` in fast-math AVX2 mode) and up to 4 VI registers (`R9, R10, R11`,
/// plus `R8` when `!step_checked` on non-Windows) for one compiled VU basic block.
struct VuBlockAlloc {
    /// `(vf_reg, xmm, written, live_in)`
    vf_entries: [(u8, Xmm, bool, bool); 7],
    vf_len: usize,
    vf_written_mask: u32,
    /// `(vi_reg, host_reg, written, live_in)`
    vi_entries: [(u8, Reg, bool, bool); 4],
    vi_len: usize,
    vi_written_mask: u16,
}

impl VuBlockAlloc {
    const fn empty() -> Self {
        Self {
            vf_entries: [(0, Xmm::Xmm12, false, false); 7],
            vf_len: 0,
            vf_written_mask: 0,
            vi_entries: [(0, Reg::R9, false, false); 4],
            vi_len: 0,
            vi_written_mask: 0,
        }
    }

    #[inline]
    fn vf_entries(&self) -> &[(u8, Xmm, bool, bool)] {
        &self.vf_entries[..self.vf_len]
    }

    #[inline]
    fn vi_entries(&self) -> &[(u8, Reg, bool, bool)] {
        &self.vi_entries[..self.vi_len]
    }

    #[inline]
    fn get_vf(&self, reg: u8) -> Option<Xmm> {
        let r = reg & 0x1F;
        for &(pr, xmm, _, _) in &self.vf_entries[..self.vf_len] {
            if pr == r {
                return Some(xmm);
            }
        }
        None
    }

    #[inline]
    fn get_vi(&self, reg: u8) -> Option<Reg> {
        let r = reg & 0x0F;
        for &(pr, hreg, _, _) in &self.vi_entries[..self.vi_len] {
            if pr == r {
                return Some(hreg);
            }
        }
        None
    }
}

/// Snapshot of currently dirty dynamic [`VuVfCache`] entries at a cold exit point.
#[derive(Clone, Copy)]
struct VfSnap {
    entries: [(u8, Xmm); 9],
    len: usize,
}

type LimitExitEntry = (Label, u16, usize, Option<u16>, u32, u16, VfSnap);
type FdivNearLimitExitEntry = (Label, u16, usize, Option<u16>, bool, u32, u16, VfSnap);

impl VfSnap {
    const fn empty() -> Self {
        Self { entries: [(0, Xmm::Xmm6); 9], len: 0 }
    }
}

/// Returns the static taken target PC of a relative branch, or `None` for indirect `JR`/`JALR`.
const fn static_branch_target(br: LowerOp, br_pc: u16, code_mask: u16) -> Option<u16> {
    let offset = match br {
        LowerOp::Branch { offset }
        | LowerOp::BranchAndLink { offset, .. }
        | LowerOp::Ibeq { offset, .. }
        | LowerOp::Ibne { offset, .. }
        | LowerOp::Ibltz { offset, .. }
        | LowerOp::Ibgtz { offset, .. }
        | LowerOp::Iblez { offset, .. }
        | LowerOp::Ibgez { offset, .. } => offset,
        _ => return None,
    };
    let pc_after = br_pc.wrapping_add(8) & code_mask;
    Some(pc_after.wrapping_add(offset.wrapping_mul(8) as u16) & code_mask)
}

/// Selects up to 7 VF registers (`Xmm12..Xmm15`, plus `Xmm9`, `Xmm10`, `Xmm7`
/// when `wide_xmm`) and up to 4 VI registers (`R9..R11`, plus `R8` when
/// `!step_checked` on non-Windows) to keep live in host registers across one
/// compiled VU basic block (and across all iterations of a self-loop).
fn select_block_alloc(
    pairs: &[(u16, UpperCtrl, UpperOp, LowerOp)],
    record_vi_delay: &[Option<u8>],
    is_self_loop: bool,
    step_checked: bool,
    wide_xmm: bool,
) -> VuBlockAlloc {
    // Blocks invoking `jit_efu_helper` clobber caller-saved XMMs and GPRs.
    if pairs.iter().any(|p| matches!(p.3, LowerOp::Efu { .. })) {
        return VuBlockAlloc::empty();
    }

    struct RegStats<const N: usize> {
        uses: [u16; N],
        written: [bool; N],
        live_in: [bool; N],
        defined: [bool; N],
    }
    impl<const N: usize> RegStats<N> {
        fn new() -> Self {
            Self { uses: [0; N], written: [false; N], live_in: [false; N], defined: [false; N] }
        }
        fn read(&mut self, r: u8, mask: u8) {
            let r = (r & mask) as usize;
            if r == 0 {
                return;
            }
            self.uses[r] += 1;
            if !self.defined[r] {
                self.live_in[r] = true;
            }
        }
        fn write(&mut self, r: u8, mask: u8, partial: bool) {
            let r = (r & mask) as usize;
            if r == 0 {
                return;
            }
            self.uses[r] += 1;
            self.written[r] = true;
            if partial && !self.defined[r] {
                self.live_in[r] = true;
            }
            self.defined[r] = true;
        }
    }

    let mut vf = RegStats::<32>::new();
    let mut vi = RegStats::<16>::new();

    for (idx, &(_, _, upper, lower)) in pairs.iter().enumerate() {
        // If this slot snapshots pre-write `vi[r]` for the 1-cycle branch hazard
        // before `r` has been defined in this block, `r` must be live-in when pinned.
        if let Some(r) = record_vi_delay[idx] {
            let ri = (r & 0x0F) as usize;
            if ri != 0 && !vi.defined[ri] {
                vi.live_in[ri] = true;
            }
        }
        // 1. All reads happen before any writes in the pair.
        match upper {
            UpperOp::Add { fs, ft, .. }
            | UpperOp::AddBc { fs, ft, .. }
            | UpperOp::Adda { fs, ft, .. }
            | UpperOp::AddaBc { fs, ft, .. }
            | UpperOp::Sub { fs, ft, .. }
            | UpperOp::SubBc { fs, ft, .. }
            | UpperOp::Suba { fs, ft, .. }
            | UpperOp::SubaBc { fs, ft, .. }
            | UpperOp::Mul { fs, ft, .. }
            | UpperOp::MulBc { fs, ft, .. }
            | UpperOp::Mula { fs, ft, .. }
            | UpperOp::MulaBc { fs, ft, .. }
            | UpperOp::Madd { fs, ft, .. }
            | UpperOp::MaddBc { fs, ft, .. }
            | UpperOp::Madda { fs, ft, .. }
            | UpperOp::MaddaBc { fs, ft, .. }
            | UpperOp::Msub { fs, ft, .. }
            | UpperOp::MsubBc { fs, ft, .. }
            | UpperOp::Msuba { fs, ft, .. }
            | UpperOp::MsubaBc { fs, ft, .. }
            | UpperOp::Opmula { fs, ft }
            | UpperOp::Opmsub { fs, ft, .. }
            | UpperOp::Max { fs, ft, .. }
            | UpperOp::MaxBc { fs, ft, .. }
            | UpperOp::Mini { fs, ft, .. }
            | UpperOp::MiniBc { fs, ft, .. }
            | UpperOp::Clip { fs, ft } => {
                vf.read(fs, 0x1F);
                vf.read(ft, 0x1F);
            }
            UpperOp::AddI { fs, .. }
            | UpperOp::AddQ { fs, .. }
            | UpperOp::AddaI { fs, .. }
            | UpperOp::AddaQ { fs, .. }
            | UpperOp::SubI { fs, .. }
            | UpperOp::SubQ { fs, .. }
            | UpperOp::SubaI { fs, .. }
            | UpperOp::SubaQ { fs, .. }
            | UpperOp::MulI { fs, .. }
            | UpperOp::MulQ { fs, .. }
            | UpperOp::MulaI { fs, .. }
            | UpperOp::MulaQ { fs, .. }
            | UpperOp::MaddI { fs, .. }
            | UpperOp::MaddQ { fs, .. }
            | UpperOp::MaddaI { fs, .. }
            | UpperOp::MaddaQ { fs, .. }
            | UpperOp::MsubI { fs, .. }
            | UpperOp::MsubQ { fs, .. }
            | UpperOp::MsubaI { fs, .. }
            | UpperOp::MsubaQ { fs, .. }
            | UpperOp::MaxI { fs, .. }
            | UpperOp::MiniI { fs, .. }
            | UpperOp::Abs { fs, .. }
            | UpperOp::Itof { fs, .. }
            | UpperOp::Ftoi { fs, .. } => {
                vf.read(fs, 0x1F);
            }
            UpperOp::Nop => {}
        }
        match lower {
            LowerOp::Move { fs, .. }
            | LowerOp::Mr32 { fs, .. }
            | LowerOp::Sq { fs, .. }
            | LowerOp::Sqi { fs, .. }
            | LowerOp::Sqd { fs, .. }
            | LowerOp::Mtir { fs, .. } => {
                vf.read(fs, 0x1F);
            }
            LowerOp::Div { fs, ft, .. } | LowerOp::Rsqrt { fs, ft, .. } => {
                vf.read(fs, 0x1F);
                vf.read(ft, 0x1F);
            }
            LowerOp::Sqrt { ft, .. } => {
                vf.read(ft, 0x1F);
            }
            _ => {}
        }
        match lower {
            LowerOp::Iadd { is, it, .. }
            | LowerOp::Isub { is, it, .. }
            | LowerOp::Iand { is, it, .. }
            | LowerOp::Ior { is, it, .. }
            | LowerOp::Isw { is, it, .. }
            | LowerOp::Iswr { is, it, .. }
            | LowerOp::Ibeq { is, it, .. }
            | LowerOp::Ibne { is, it, .. } => {
                vi.read(is, 0x0F);
                vi.read(it, 0x0F);
            }
            LowerOp::Iaddi { is, .. }
            | LowerOp::Iaddiu { is, .. }
            | LowerOp::Isubiu { is, .. }
            | LowerOp::Lq { is, .. }
            | LowerOp::Lqi { is, .. }
            | LowerOp::Lqd { is, .. }
            | LowerOp::Mfir { is, .. }
            | LowerOp::Ilw { is, .. }
            | LowerOp::Ilwr { is, .. }
            | LowerOp::Fmand { is, .. }
            | LowerOp::Fmeq { is, .. }
            | LowerOp::Fmor { is, .. }
            | LowerOp::XgKick { is }
            | LowerOp::Jr { is }
            | LowerOp::Jalr { is, .. }
            | LowerOp::Ibltz { is, .. }
            | LowerOp::Ibgtz { is, .. }
            | LowerOp::Iblez { is, .. }
            | LowerOp::Ibgez { is, .. } => {
                vi.read(is, 0x0F);
            }
            LowerOp::Sq { it, .. } | LowerOp::Sqi { it, .. } | LowerOp::Sqd { it, .. } => {
                vi.read(it, 0x0F);
            }
            _ => {}
        }

        // 2. Record all writes.
        let mut write_vf = |r: u8, mask: FieldMask| {
            let m = mask.0 & 0x0F;
            if m != 0 {
                vf.write(r, 0x1F, m != 0x0F);
            }
        };
        match upper {
            UpperOp::Add { dest, fd, .. }
            | UpperOp::AddBc { dest, fd, .. }
            | UpperOp::AddI { dest, fd, .. }
            | UpperOp::AddQ { dest, fd, .. }
            | UpperOp::Sub { dest, fd, .. }
            | UpperOp::SubBc { dest, fd, .. }
            | UpperOp::SubI { dest, fd, .. }
            | UpperOp::SubQ { dest, fd, .. }
            | UpperOp::Mul { dest, fd, .. }
            | UpperOp::MulBc { dest, fd, .. }
            | UpperOp::MulI { dest, fd, .. }
            | UpperOp::MulQ { dest, fd, .. }
            | UpperOp::Madd { dest, fd, .. }
            | UpperOp::MaddBc { dest, fd, .. }
            | UpperOp::MaddI { dest, fd, .. }
            | UpperOp::MaddQ { dest, fd, .. }
            | UpperOp::Msub { dest, fd, .. }
            | UpperOp::MsubBc { dest, fd, .. }
            | UpperOp::MsubI { dest, fd, .. }
            | UpperOp::MsubQ { dest, fd, .. }
            | UpperOp::Max { dest, fd, .. }
            | UpperOp::MaxBc { dest, fd, .. }
            | UpperOp::MaxI { dest, fd, .. }
            | UpperOp::Mini { dest, fd, .. }
            | UpperOp::MiniBc { dest, fd, .. }
            | UpperOp::MiniI { dest, fd, .. } => write_vf(fd, dest),
            UpperOp::Opmsub { fd, .. } => write_vf(fd, FieldMask::XYZ),
            UpperOp::Abs { dest, ft, .. }
            | UpperOp::Itof { dest, ft, .. }
            | UpperOp::Ftoi { dest, ft, .. } => write_vf(ft, dest),
            _ => {}
        }
        match lower {
            LowerOp::Lq { dest, ft, .. }
            | LowerOp::Lqi { dest, ft, .. }
            | LowerOp::Lqd { dest, ft, .. }
            | LowerOp::Move { dest, ft, .. }
            | LowerOp::Mr32 { dest, ft, .. }
            | LowerOp::Mfir { dest, ft, .. }
            | LowerOp::Mfp { dest, ft } => write_vf(ft, dest),
            _ => {}
        }
        match lower {
            LowerOp::Iadd { id, .. }
            | LowerOp::Isub { id, .. }
            | LowerOp::Iand { id, .. }
            | LowerOp::Ior { id, .. } => vi.write(id, 0x0F, false),
            LowerOp::Iaddi { it, .. }
            | LowerOp::Iaddiu { it, .. }
            | LowerOp::Isubiu { it, .. }
            | LowerOp::Sqi { it, .. }
            | LowerOp::Sqd { it, .. }
            | LowerOp::Mtir { it, .. }
            | LowerOp::Ilw { it, .. }
            | LowerOp::Ilwr { it, .. }
            | LowerOp::Fcget { it }
            | LowerOp::Fmand { it, .. }
            | LowerOp::Fmeq { it, .. }
            | LowerOp::Fmor { it, .. }
            | LowerOp::Fsand { it, .. }
            | LowerOp::Fseq { it, .. }
            | LowerOp::Fsor { it, .. }
            | LowerOp::Xitop { it }
            | LowerOp::Xtop { it }
            | LowerOp::BranchAndLink { it, .. }
            | LowerOp::Jalr { it, .. } => vi.write(it, 0x0F, false),
            LowerOp::Lqi { is, .. } | LowerOp::Lqd { is, .. } => vi.write(is, 0x0F, false),
            LowerOp::Fcand { .. } | LowerOp::Fcor { .. } | LowerOp::Fceq { .. } => {
                vi.write(1, 0x0F, false);
            }
            _ => {}
        }
    }

    let min_uses = if is_self_loop { 1u16 } else { 2u16 };
    let mut out = VuBlockAlloc::empty();

    let vf_xmms: &[Xmm] = if wide_xmm {
        &[Xmm::Xmm12, Xmm::Xmm13, Xmm::Xmm14, Xmm::Xmm15, Xmm::Xmm9, Xmm::Xmm10, Xmm::Xmm7]
    } else {
        &[Xmm::Xmm12, Xmm::Xmm13, Xmm::Xmm14, Xmm::Xmm15]
    };
    let mut vf_picked = [false; 32];
    for &xmm in vf_xmms {
        let mut best_reg = 0usize;
        let mut best_cnt = 0u16;
        for r in 1..32usize {
            if !vf_picked[r] && vf.uses[r] >= min_uses && vf.uses[r] > best_cnt {
                best_reg = r;
                best_cnt = vf.uses[r];
            }
        }
        if best_reg == 0 {
            break;
        }
        vf_picked[best_reg] = true;
        out.vf_entries[out.vf_len] =
            (best_reg as u8, xmm, vf.written[best_reg], vf.live_in[best_reg]);
        out.vf_len += 1;
        if vf.written[best_reg] {
            out.vf_written_mask |= 1u32 << best_reg;
        }
    }

    let vi_regs: &[Reg] = if !step_checked && cfg!(not(windows)) {
        &[Reg::R9, Reg::R10, Reg::R11, Reg::R8]
    } else {
        &[Reg::R9, Reg::R10, Reg::R11]
    };
    let mut vi_picked = [false; 16];
    for &hreg in vi_regs {
        let mut best_reg = 0usize;
        let mut best_cnt = 0u16;
        for r in 1..16usize {
            if !vi_picked[r] && vi.uses[r] >= min_uses && vi.uses[r] > best_cnt {
                best_reg = r;
                best_cnt = vi.uses[r];
            }
        }
        if best_reg == 0 {
            break;
        }
        vi_picked[best_reg] = true;
        out.vi_entries[out.vi_len] =
            (best_reg as u8, hreg, vi.written[best_reg], vi.live_in[best_reg]);
        out.vi_len += 1;
        if vi.written[best_reg] {
            out.vi_written_mask |= 1u16 << best_reg;
        }
    }

    out
}

/// Flushes all dirty pinned VF/VI registers and dirty dynamic VF cache entries to `Vu`.
/// Preserves all GPRs and EFLAGS.
fn emit_flush_alloc(
    a: &mut Asm,
    alloc: &VuBlockAlloc,
    dirty_vf: u32,
    dirty_vi: u16,
    vf_snap: VfSnap,
) {
    for &(reg, xmm, _written, _live_in) in alloc.vf_entries() {
        if (dirty_vf >> reg) & 1 != 0 {
            a.movups_mx(Reg::Rbx, vf_off(reg), xmm);
        }
    }
    for &(reg, xmm) in &vf_snap.entries[..vf_snap.len] {
        a.movups_mx(Reg::Rbx, vf_off(reg), xmm);
    }
    for &(reg, hreg, _written, _live_in) in alloc.vi_entries() {
        if (dirty_vi >> reg) & 1 != 0 {
            a.mov_mr16(Reg::R12, vi_off(reg), hreg);
        }
    }
}

/// Write-back dynamic cache of non-pinned VF registers in spare SSE registers
/// (`Xmm6`, `Xmm7`, plus unpinned `Xmm12..Xmm15`, and `Xmm5`, `Xmm9`, `Xmm10`
/// in fast-math AVX2 mode). Dirty slots are written back to `vf[]` lazily on
/// eviction or block exit.
struct VuVfCache {
    /// `(xmm, vf_reg, last_used, dirty)`
    slots: [(Xmm, Option<u8>, u32, bool); 9],
    len: usize,
    now: u32,
}

impl VuVfCache {
    fn new(alloc: &VuBlockAlloc, wide_xmm: bool) -> Self {
        let all: &[Xmm] = if wide_xmm {
            &[
                Xmm::Xmm5,
                Xmm::Xmm6,
                Xmm::Xmm7,
                Xmm::Xmm9,
                Xmm::Xmm10,
                Xmm::Xmm12,
                Xmm::Xmm13,
                Xmm::Xmm14,
                Xmm::Xmm15,
            ]
        } else {
            &[Xmm::Xmm6, Xmm::Xmm7, Xmm::Xmm12, Xmm::Xmm13, Xmm::Xmm14, Xmm::Xmm15]
        };
        let mut cache = Self { slots: [(Xmm::Xmm6, None, 0, false); 9], len: 0, now: 0 };
        for &xmm in all {
            if alloc.vf_entries().iter().all(|e| e.1 != xmm) {
                cache.slots[cache.len].0 = xmm;
                cache.len += 1;
            }
        }
        cache
    }

    fn dirty_snapshot(&self) -> VfSnap {
        let mut snap = VfSnap::empty();
        for &(xmm, reg, _, dirty) in &self.slots[..self.len] {
            if dirty && let Some(r) = reg {
                snap.entries[snap.len] = (r, xmm);
                snap.len += 1;
            }
        }
        snap
    }

    fn flush_all(&mut self, a: &mut Asm) {
        for slot in &mut self.slots[..self.len] {
            if slot.3
                && let Some(r) = slot.1
            {
                a.movups_mx(Reg::Rbx, vf_off(r), slot.0);
                slot.3 = false;
            }
        }
    }

    fn flush_and_clear(&mut self, a: &mut Asm) {
        self.flush_all(a);
        for slot in &mut self.slots[..self.len] {
            slot.1 = None;
            slot.3 = false;
        }
    }

    fn flush_reg(&mut self, a: &mut Asm, r: u8) {
        let r = r & 0x1F;
        if let Some(slot) = self.slots[..self.len].iter_mut().find(|s| s.1 == Some(r))
            && slot.3
        {
            a.movups_mx(Reg::Rbx, vf_off(r), slot.0);
            slot.3 = false;
        }
    }

    fn get(&mut self, r: u8) -> Option<Xmm> {
        let r = r & 0x1F;
        self.now += 1;
        let slot = self.slots[..self.len].iter_mut().find(|s| s.1 == Some(r))?;
        slot.2 = self.now;
        Some(slot.0)
    }

    fn mark_dirty(&mut self, r: u8) {
        let r = r & 0x1F;
        if let Some(slot) = self.slots[..self.len].iter_mut().find(|s| s.1 == Some(r)) {
            slot.3 = true;
        }
    }

    /// Returns the SSE register for `r`, evicting (and flushing if dirty) the LRU slot.
    fn take(&mut self, a: &mut Asm, r: u8, dirty_on_assign: bool) -> Xmm {
        let r = r & 0x1F;
        if let Some(xmm) = self.get(r) {
            if dirty_on_assign {
                self.mark_dirty(r);
            }
            return xmm;
        }
        let slot = self.slots[..self.len]
            .iter_mut()
            .min_by_key(|s| (s.1.is_some(), s.2))
            .expect("two registers are never pinned");
        if slot.3
            && let Some(old_r) = slot.1
        {
            a.movups_mx(Reg::Rbx, vf_off(old_r), slot.0);
        }
        (slot.1, slot.2, slot.3) = (Some(r), self.now, dirty_on_assign);
        slot.0
    }

    /// Like [`Self::take`], but avoids evicting any register in `avoid`, returning `None`
    /// if all dynamic slots are occupied by `avoid`.
    fn take_avoiding(
        &mut self,
        a: &mut Asm,
        r: u8,
        avoid: (Option<Xmm>, Option<Xmm>),
    ) -> Option<Xmm> {
        let r = r & 0x1F;
        if let Some(xmm) = self.get(r) {
            return Some(xmm);
        }
        let slot = self.slots[..self.len]
            .iter_mut()
            .filter(|s| Some(s.0) != avoid.0 && Some(s.0) != avoid.1)
            .min_by_key(|s| (s.1.is_some(), s.2))?;
        if slot.3
            && let Some(old_r) = slot.1
        {
            a.movups_mx(Reg::Rbx, vf_off(old_r), slot.0);
        }
        (slot.1, slot.2, slot.3) = (Some(r), self.now, false);
        Some(slot.0)
    }
}

/// Ensures `vf[r]` in memory is up-to-date before a memory-based lane read (`CLIP`, `DIV`,
/// `SQRT`, `RSQRT`, `MTIR`).
fn emit_flush_vf_reg(
    a: &mut Asm,
    r: u8,
    alloc: &VuBlockAlloc,
    dirty_vf: &mut u32,
    vfc: &mut VuVfCache,
) {
    let r = r & 0x1F;
    if r == 0 {
        return;
    }
    if let Some(xmm) = alloc.get_vf(r) {
        if (*dirty_vf >> r) & 1 != 0 {
            a.movups_mx(Reg::Rbx, vf_off(r), xmm);
            *dirty_vf &= !(1u32 << r);
        }
    } else {
        vfc.flush_reg(a, r);
    }
}

/// Returns a register containing the zero-extended 16-bit value of `vi[r]`.
/// Callers must NOT modify the returned register when it is a pinned host register.
fn emit_read_vi(a: &mut Asm, scratch: Reg, r: u8, alloc: &VuBlockAlloc) -> Reg {
    let r = r & 0x0F;
    if r == 0 {
        a.xor_rr32(scratch, scratch);
        return scratch;
    }
    if let Some(hreg) = alloc.get_vi(r) {
        return hreg;
    }
    a.movzx_rm16(scratch, Reg::R12, vi_off(r));
    scratch
}

/// Loads the zero-extended 16-bit value of `vi[r]` into `dst`.
fn emit_read_vi_into(a: &mut Asm, dst: Reg, r: u8, alloc: &VuBlockAlloc) {
    let r = r & 0x0F;
    if r == 0 {
        a.xor_rr32(dst, dst);
        return;
    }
    if let Some(hreg) = alloc.get_vi(r) {
        if dst != hreg {
            a.mov_rr32(dst, hreg);
        }
    } else {
        a.movzx_rm16(dst, Reg::R12, vi_off(r));
    }
}

/// Loads the sign-extended 16-bit value of `vi[r]` into 32-bit `dst`.
fn emit_read_vi_sext32(a: &mut Asm, dst: Reg, r: u8, alloc: &VuBlockAlloc) {
    let r = r & 0x0F;
    if r == 0 {
        a.xor_rr32(dst, dst);
        return;
    }
    if let Some(hreg) = alloc.get_vi(r) {
        a.movsx_rr16_32(dst, hreg);
    } else {
        a.movsx_rm16_32(dst, Reg::R12, vi_off(r));
    }
}

/// Writes the low 16 bits of `src` to `vi[r]`, keeping pinned VI registers zero-extended.
fn emit_write_vi(a: &mut Asm, r: u8, src: Reg, alloc: &VuBlockAlloc, dirty_vi: &mut u16) {
    let r = r & 0x0F;
    if r == 0 {
        return;
    }
    if let Some(hreg) = alloc.get_vi(r) {
        a.movzx_rr16_32(hreg, src);
        *dirty_vi |= 1u16 << r;
    } else {
        a.mov_mr16(Reg::R12, vi_off(r), src);
    }
}

/// Writes a 16-bit immediate to `vi[r]`.
fn emit_write_vi_imm16(a: &mut Asm, r: u8, imm: u16, alloc: &VuBlockAlloc, dirty_vi: &mut u16) {
    let r = r & 0x0F;
    if r == 0 {
        return;
    }
    if let Some(hreg) = alloc.get_vi(r) {
        a.mov_ri32(hreg, u32::from(imm));
        *dirty_vi |= 1u16 << r;
    } else {
        a.mov_mi16(Reg::R12, vi_off(r), imm);
    }
}

/// The SSE register that has `vf[r]`, loading it if none has.
fn emit_read_vf(a: &mut Asm, r: u8, alloc: &VuBlockAlloc, vfc: &mut VuVfCache) -> Xmm {
    let r = r & 0x1F;
    if let Some(xmm) = alloc.get_vf(r).or_else(|| vfc.get(r)) {
        return xmm;
    }
    let xmm = vfc.take(a, r, false);
    a.movups_xm(xmm, Reg::Rbx, vf_off(r));
    xmm
}

/// [`emit_read_vf`] for the lower instruction of a pair whose upper one has written `saved_vf`.
fn emit_read_vf_lower(
    a: &mut Asm,
    r: u8,
    saved_vf: Option<u8>,
    alloc: &VuBlockAlloc,
    vfc: &mut VuVfCache,
) -> Xmm {
    if saved_vf == Some(r & 0x1F) {
        a.movups_xm(Xmm::Xmm0, Reg::Rbp, OFF_SNAP_VF);
        return Xmm::Xmm0;
    }
    emit_read_vf(a, r, alloc, vfc)
}

/// Writes the lanes `dest` of `src` to `vf[r]` (write-back: no memory store until
/// eviction or block exit). Clobbers `Xmm0`, `Xmm2`, and `Xmm3` when `!a.avx2`.
fn emit_write_vf(
    a: &mut Asm,
    r: u8,
    dest: FieldMask,
    src: Xmm,
    alloc: &VuBlockAlloc,
    dirty_vf: &mut u32,
    vfc: &mut VuVfCache,
) {
    let (r, m) = (r & 0x1F, dest.0 & 0x0F);
    if r == 0 || m == 0 {
        return;
    }
    if let Some(dst) = alloc.get_vf(r) {
        if m == 0x0F {
            if dst != src {
                a.movaps_xx(dst, src);
            }
        } else if a.avx2 {
            let keep = !m.reverse_bits() >> 4;
            a.vblendps_xxxi(dst, src, dst, keep);
        } else {
            if src != Xmm::Xmm0 {
                a.movaps_xx(Xmm::Xmm0, src);
            }
            emit_keep_lanes(a, Xmm::Xmm0, dst, m);
            a.movaps_xx(dst, Xmm::Xmm0);
        }
        *dirty_vf |= 1u32 << r;
        return;
    }
    if m == 0x0F {
        let xmm = vfc.take(a, r, true);
        if xmm != src {
            a.movaps_xx(xmm, src);
        }
        return;
    }
    let old = vfc.get(r);
    let xmm = vfc.take(a, r, true);
    if a.avx2 {
        let keep = !m.reverse_bits() >> 4;
        match old {
            Some(old) => a.vblendps_xxxi(xmm, src, old, keep),
            None => a.vblendps_xxmi(xmm, src, Reg::Rbx, vf_off(r), keep),
        }
    } else {
        if old.is_none() {
            a.movups_xm(xmm, Reg::Rbx, vf_off(r));
        }
        if src != Xmm::Xmm0 {
            a.movaps_xx(Xmm::Xmm0, src);
        }
        emit_keep_lanes(a, Xmm::Xmm0, xmm, m);
        a.movaps_xx(xmm, Xmm::Xmm0);
    }
}

/// Loads the lanes `dest` of `vf[r]` from VU memory at `Rax`.
fn emit_lq(
    a: &mut Asm,
    r: u8,
    dest: FieldMask,
    alloc: &VuBlockAlloc,
    dirty_vf: &mut u32,
    vfc: &mut VuVfCache,
) {
    let r = r & 0x1F;
    if r == 0 || dest.0 & 0x0F == 0 {
        return;
    }
    if dest.0 & 0x0F == 0x0F {
        if let Some(xmm) = alloc.get_vf(r) {
            a.movups_xm_sib(xmm, Reg::R15, Reg::Rax, 0, 0);
            *dirty_vf |= 1u32 << r;
        } else {
            let xmm = vfc.take(a, r, true);
            a.movups_xm_sib(xmm, Reg::R15, Reg::Rax, 0, 0);
        }
    } else {
        a.movups_xm_sib(Xmm::Xmm0, Reg::R15, Reg::Rax, 0, 0);
        emit_write_vf(a, r, dest, Xmm::Xmm0, alloc, dirty_vf, vfc);
    }
}

/// Stores the lanes `dest` of `src` to VU memory at `Rax`.
fn emit_sq(a: &mut Asm, dest: FieldMask, src: Xmm) {
    let mut src = src;
    if dest.0 & 0x0F != 0x0F && src != Xmm::Xmm0 {
        a.movaps_xx(Xmm::Xmm0, src);
        src = Xmm::Xmm0;
    }
    emit_masked_store_sib(a, Reg::R15, Reg::Rax, 0, dest, src);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BranchViHazard {
    None,
    Static(u8),
    Dynamic(i32),
}

#[inline]
const fn cond_branch_reads(op: LowerOp, reg: u8) -> bool {
    let r = reg & 0x0F;
    if r == 0 {
        return false;
    }
    match op {
        LowerOp::Ibeq { is, it, .. } | LowerOp::Ibne { is, it, .. } => {
            (is & 0x0F) == r || (it & 0x0F) == r
        }
        LowerOp::Ibltz { is, .. }
        | LowerOp::Ibgtz { is, .. }
        | LowerOp::Iblez { is, .. }
        | LowerOp::Ibgez { is, .. } => (is & 0x0F) == r,
        _ => false,
    }
}

#[inline]
const fn vi_branch_hazard_reg_for(op: LowerOp, is_vu1: bool) -> Option<u8> {
    if !is_vu1 && matches!(op, LowerOp::Xtop { .. }) { None } else { op.vi_branch_hazard_reg() }
}

/// Records the pre-write value of `vi[r]` for the PS2 VU 1-cycle conditional
/// branch hazard, valid on cycle `R13 + cycle_idx + 1`. Clobbers `Rax`.
fn emit_record_vi_branch_delay(a: &mut Asm, r: u8, cycle_idx: i32, alloc: &VuBlockAlloc) {
    emit_read_vi_into(a, Reg::Rax, r, alloc);
    a.mov_mr16(Reg::Rbp, OFF_VI_BRANCH_DELAY_VAL, Reg::Rax);
    a.mov_mi8(Reg::Rbp, OFF_VI_BRANCH_DELAY_REG, r);
    a.lea_mem(Reg::Rax, Reg::R13, cycle_idx + 1);
    a.mov_mr64(Reg::Rbp, OFF_VI_BRANCH_DELAY_AT, Reg::Rax);
}

/// Emits one upper + lower instruction pair preserving exact simultaneous read semantics.
#[allow(clippy::too_many_arguments)]
fn emit_pair(
    a: &mut Asm,
    upper: UpperOp,
    lower: LowerOp,
    cur_pc: u16,
    cycle_idx: i32,
    remaining_cycles: i32,
    step_checked: bool,
    delay_fallthrough: Option<u16>,
    record_vi_delay: Option<u8>,
    data_qw_mask: u32,
    is_vu1: bool,
    fast_math: bool,
    mac_mode: MacTrackMode,
    commit_status: bool,
    alloc: &VuBlockAlloc,
    dirty_vf: &mut u32,
    dirty_vi: &mut u16,
    vfc: &mut VuVfCache,
    colds: &mut Vec<ColdFloat>,
    stall_limit_exits: &mut Vec<LimitExitEntry>,
    fdiv_near_limit_exits: &mut Vec<FdivNearLimitExitEntry>,
) {
    // Hardware checks FDIV structural/WAITQ stall BEFORE issuing either the upper
    // or lower instruction of the pair. Running this guard before `emit_upper`
    // ensures `emit_upper` never executes twice on a stall and sees the newly
    // committed `Q` on `WAITQ`!
    if matches!(
        lower,
        LowerOp::WaitQ | LowerOp::Div { .. } | LowerOp::Sqrt { .. } | LowerOp::Rsqrt { .. }
    ) {
        emit_fdiv_pair_guard(
            a,
            cur_pc,
            cycle_idx,
            remaining_cycles,
            step_checked,
            delay_fallthrough,
            matches!(lower, LowerOp::WaitQ),
            commit_status,
            *dirty_vf,
            *dirty_vi,
            vfc.dirty_snapshot(),
            stall_limit_exits,
            fdiv_near_limit_exits,
        );
    } else if is_vu1 && matches!(lower, LowerOp::WaitP | LowerOp::Efu { .. }) {
        emit_efu_pair_guard(
            a,
            cur_pc,
            cycle_idx,
            remaining_cycles,
            step_checked,
            delay_fallthrough,
            matches!(lower, LowerOp::Efu { .. }),
            *dirty_vf,
            *dirty_vi,
            vfc.dirty_snapshot(),
            stall_limit_exits,
            fdiv_near_limit_exits,
        );
    }
    let saved_vf = upper_dest_vf(upper).filter(|&u_fd| lower_reads_vf(lower, u_fd));
    if let Some(u_fd) = saved_vf {
        let old = emit_read_vf(a, u_fd, alloc, vfc);
        a.movups_mx(Reg::Rbp, OFF_SNAP_VF, old);
    }
    emit_upper(a, upper, cycle_idx, saved_vf, fast_math, mac_mode, alloc, dirty_vf, vfc, colds);
    if let Some(haz_reg) = record_vi_delay {
        emit_record_vi_branch_delay(a, haz_reg, cycle_idx, alloc);
    }
    let same_cycle_fmac = is_fmac_upper(upper) && mac_mode != MacTrackMode::None;
    emit_lower(
        a,
        lower,
        cur_pc,
        cycle_idx,
        saved_vf,
        data_qw_mask,
        is_vu1,
        fast_math,
        step_checked,
        commit_status,
        same_cycle_fmac,
        alloc,
        dirty_vf,
        dirty_vi,
        vfc,
        colds,
    );
}

/// Loads raw 32-bit lane `lane` of `vf[reg]` into `dst`, using `OFF_SNAP_VF` if saved.
#[allow(clippy::too_many_arguments)]
fn emit_load_vf_lane_u32(
    a: &mut Asm,
    dst: Reg,
    reg: u8,
    lane: usize,
    saved_vf: Option<u8>,
    alloc: &VuBlockAlloc,
    dirty_vf: &mut u32,
    vfc: &mut VuVfCache,
) {
    let r = reg & 0x1F;
    if saved_vf == Some(r) {
        a.mov_rm32(dst, Reg::Rbp, OFF_SNAP_VF + (lane as i32) * 4);
    } else {
        emit_flush_vf_reg(a, r, alloc, dirty_vf, vfc);
        a.mov_rm32(dst, Reg::Rbx, vf_off(r) + (lane as i32) * 4);
    }
}

/// Leaves for `cold` when a lane of `v` that `dest` writes is above `ieee_limit`: an operand
/// had exponent 255 (it stays Inf or NaN through SSE2 arithmetic), or the result saturated.
/// So it does for the product under a sum. `Rax` has the lanes then, x in bit 0; clobbers
/// `Xmm2` and `Xmm4`.
fn emit_ieee_guard(a: &mut Asm, v: Xmm, product: Option<Xmm>, dest: FieldMask, cold: Label) {
    a.movaps_xx(Xmm::Xmm2, v);
    a.andps_xx(Xmm::Xmm2, Xmm::Xmm8);
    if let Some(p) = product {
        // `maxps` gives its source when either is NaN, and a NaN product makes `v` NaN.
        a.movaps_xx(Xmm::Xmm4, p);
        a.andps_xx(Xmm::Xmm4, Xmm::Xmm8);
        a.maxps_xx(Xmm::Xmm4, Xmm::Xmm2);
        a.movaps_xx(Xmm::Xmm2, Xmm::Xmm4);
    }
    a.pcmpgtd_xx(Xmm::Xmm2, Xmm::Xmm9);
    a.movmskps_rx(Reg::Rax, Xmm::Xmm2);
    a.and_ri32(Reg::Rax, u32::from((dest.0 & 0x0F).reverse_bits() >> 4));
    a.jcc(Cc::Ne, cold);
}

/// Adds or subtracts `x` and `y` as `ps2_vu::float::ps2_add` does, into `Xmm3`, for lanes
/// with exponents below 255. Keeps `x` and `y`; clobbers `Xmm2`, `Xmm4`, `Xmm5`.
///
/// The FMAC's aligner keeps one bit of the smaller operand below the larger one's last
/// place. With `C` one exponent below the larger operand's, `(|v| + C) - C` truncates `|v|`
/// there, and the truncating SSE2 sum of the two is then the FMAC's. A lane that is not
/// below `C` has nothing to drop and adds zero instead.
fn emit_ps2_addsub(a: &mut Asm, x: Xmm, y: Xmm, subtract: bool) {
    let (ux, uy, c, k) = (Xmm::Xmm3, Xmm::Xmm2, Xmm::Xmm4, Xmm::Xmm5);
    a.movaps_xx(ux, x);
    a.andps_xx(ux, Xmm::Xmm8);
    a.movaps_xx(uy, y);
    a.andps_xx(uy, Xmm::Xmm8);
    a.movaps_xx(c, ux);
    a.maxps_xx(c, uy);
    a.andps_xx(c, Xmm::Xmm10);
    a.movups_xm(k, Reg::Rbp, OFF_EXP_LSB_MASK);
    a.psubd_xx(c, k);
    for (v, u) in [(x, ux), (y, uy)] {
        a.movaps_xx(k, c);
        a.pcmpgtd_xx(k, u);
        a.andps_xx(k, c);
        a.addps_xx(u, k);
        a.subps_xx(u, k);
        a.movaps_xx(k, Xmm::Xmm8);
        a.pandn_xx(k, v);
        a.orps_xx(u, k);
    }
    if subtract {
        a.subps_xx(ux, uy);
    } else {
        a.addps_xx(ux, uy);
    }
}

/// Leaves for `cold` when a lane of `v` that `dest` writes has its sign bit set.
fn emit_leave_on_signs(a: &mut Asm, v: Xmm, dest: FieldMask, cold: Label) {
    let m = dest.0 & 0x0F;
    if m == 0x0F {
        a.v_xxx(V::TestSigns, Xmm::Xmm0, v, v);
    } else {
        a.v_xxm(V::TestSigns, Xmm::Xmm0, v, Reg::Rbp, OFF_LANE_MASKS + i32::from(m) * 16);
    }
    a.jcc(Cc::Ne, cold);
}

/// [`emit_ieee_guard`] for a result without a sum, with AVX2. Clobbers `Xmm3`.
fn emit_ieee_guard_avx(a: &mut Asm, v: Xmm, dest: FieldMask, cold: Label) {
    a.v_xxx(V::And, Xmm::Xmm3, v, Xmm::Xmm8);
    a.v_xxm(V::CmpGtI, Xmm::Xmm3, Xmm::Xmm3, Reg::Rbp, OFF_IEEE_LIMIT);
    emit_leave_on_signs(a, Xmm::Xmm3, dest, cold);
}

/// Truncates `Xmm3` and `Xmm4`, the magnitudes of `x` and `y`, as [`emit_ps2_addsub`]
/// says, `Xmm5` being `C`, and gives them their signs. Clobbers `k`.
fn emit_align_avx(a: &mut Asm, x: Xmm, y: Xmm, k: Xmm) {
    for (v, u) in [(x, Xmm::Xmm3), (y, Xmm::Xmm4)] {
        a.v_xxx(V::CmpGtI, k, Xmm::Xmm5, u);
        a.v_xxx(V::And, k, k, Xmm::Xmm5);
        a.v_xxx(V::Add, u, u, k);
        a.v_xxx(V::Sub, u, u, k);
        a.v_xxx(V::AndNot, k, Xmm::Xmm8, v);
        a.v_xxx(V::Or, u, u, k);
    }
}

/// [`emit_ps2_addsub`] with AVX2, into `to`, which may be `x` or `y`. Leaves for `cold` when the larger operand of
/// a lane that `dest` writes has exponent 254 or 255, before `x` and `y` are changed: with
/// smaller ones the sum is an IEEE number. Clobbers `Xmm3` to `Xmm5` and `k`.
///
/// An operand whose exponent is `d` below the other's loses its lowest `d - 1` bits, and is
/// zero from 24 bits on.
fn emit_ps2_addsub_avx2(
    a: &mut Asm,
    (x, y): (Xmm, Xmm),
    (k, to): (Xmm, Xmm),
    subtract: bool,
    dest: FieldMask,
    cold: Label,
) {
    let (ex, ey, m) = (Xmm::Xmm3, Xmm::Xmm4, Xmm::Xmm5);
    a.v_xxx(V::And, ex, x, Xmm::Xmm10);
    a.v_xxx(V::And, ey, y, Xmm::Xmm10);
    a.v_xxx(V::MaxI, m, ex, ey);
    a.v_xxm(V::AddI, m, m, Reg::Rbp, OFF_EXP_2);
    emit_leave_on_signs(a, m, dest, cold);
    let d = Xmm::Xmm3;
    a.v_xxx(V::SubI, d, ex, ey);
    let (mut y, small, large) = (y, Xmm::Xmm4, k);
    if subtract {
        a.v_xxm(V::Xor, Xmm::Xmm5, y, Reg::Rbp, OFF_SIGN_MASK);
        y = Xmm::Xmm5;
    }
    a.vblendvps_xxxx(small, y, x, d);
    a.vblendvps_xxxx(large, x, y, d);
    // How many bits go, in the place of the exponent.
    a.vpabsd_xx(d, d);
    a.v_xxm(V::SubSatW, d, d, Reg::Rbp, OFF_EXP_LSB_MASK);
    let keep = Xmm::Xmm5;
    a.v_xxx(V::CmpGtI, keep, Xmm::Xmm9, d);
    a.psrad_xi(d, 23);
    a.v_xxx(V::Shl, keep, keep, d);
    a.v_xxx(V::And, small, small, keep);
    a.v_xxx(V::Add, to, large, small);
}

/// The end of [`emit_scaled_mul`] and [`emit_scaled_add`]. `Xmm2` has the magnitudes with
/// their exponents scaled back, which carry into the sign bit above 255, and the sign bits
/// of `Xmm0` are the signs.
fn emit_scaled_end(a: &mut Asm) {
    a.movaps_xx(Xmm::Xmm3, Xmm::Xmm2);
    a.psrad_xi(Xmm::Xmm3, 31);
    a.v_xxx(V::Or, Xmm::Xmm2, Xmm::Xmm2, Xmm::Xmm3);
    a.v_xxx(V::And, Xmm::Xmm2, Xmm::Xmm2, Xmm::Xmm8);
    a.v_xxx(V::AndNot, Xmm::Xmm0, Xmm::Xmm8, Xmm::Xmm0);
    a.v_xxx(V::Or, Xmm::Xmm0, Xmm::Xmm0, Xmm::Xmm2);
    // Overflow is a result with exponent 255.
    a.v_xxm(V::AddI, Xmm::Xmm3, Xmm::Xmm2, Reg::Rbp, OFF_EXP_LSB_MASK);
    a.shufps_xxi(Xmm::Xmm3, Xmm::Xmm3, 0x1B);
    a.movmskps_rx(Reg::Rdi, Xmm::Xmm3);
    a.shl_ri32(Reg::Rdi, 12);
    a.ret();
}

/// Multiplies `Xmm0` and `Xmm1` as `ps2_vu::float::ps2_mul` does, into `Xmm0`, with the
/// overflow bits of the MAC flags in `Rdi`. Where the IEEE product is no number or the
/// largest, the larger operand is at least 2^64 and is taken 2^64 smaller. Clobbers `Xmm2`
/// to `Xmm4`.
fn emit_scaled_mul(a: &mut Asm) {
    a.v_xxx(V::Mul, Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm1);
    a.v_xxx(V::And, Xmm::Xmm2, Xmm::Xmm2, Xmm::Xmm8);
    a.v_xxm(V::CmpGtI, Xmm::Xmm2, Xmm::Xmm2, Reg::Rbp, OFF_IEEE_LIMIT);
    a.v_xxm(V::And, Xmm::Xmm2, Xmm::Xmm2, Reg::Rbp, OFF_EXP_64);
    a.v_xxx(V::And, Xmm::Xmm3, Xmm::Xmm0, Xmm::Xmm8);
    a.v_xxx(V::And, Xmm::Xmm4, Xmm::Xmm1, Xmm::Xmm8);
    a.v_xxx(V::Xor, Xmm::Xmm0, Xmm::Xmm0, Xmm::Xmm1);
    a.v_xxx(V::MaxI, Xmm::Xmm1, Xmm::Xmm3, Xmm::Xmm4);
    a.v_xxx(V::MinI, Xmm::Xmm3, Xmm::Xmm3, Xmm::Xmm4);
    a.v_xxx(V::SubI, Xmm::Xmm1, Xmm::Xmm1, Xmm::Xmm2);
    // With two exponents of 255 the product is too large in any case.
    a.v_xxm(V::MinI, Xmm::Xmm3, Xmm::Xmm3, Reg::Rbp, OFF_IEEE_MAX);
    a.v_xxx(V::Mul, Xmm::Xmm4, Xmm::Xmm1, Xmm::Xmm3);
    a.v_xxm(V::CmpGtI, Xmm::Xmm3, Xmm::Xmm4, Reg::Rbp, OFF_LANE_MASKS);
    a.v_xxx(V::And, Xmm::Xmm3, Xmm::Xmm3, Xmm::Xmm2);
    a.v_xxx(V::AddI, Xmm::Xmm2, Xmm::Xmm4, Xmm::Xmm3);
    emit_scaled_end(a);
}

/// Adds `Xmm0` and `Xmm1` as `ps2_vu::float::ps2_add` does, into `Xmm0`, with the overflow
/// bits of the MAC flags in `Rdi`. Where an exponent is 254 or 255, both operands are taken
/// 4 times smaller. What gets too small for that is dropped by the aligner. Preserves `Xmm5`
/// and does not rely on `Xmm10`; clobbers `Xmm2` to `Xmm4` and `float_x`/`float_saved[0]`.
fn emit_scaled_add(a: &mut Asm) {
    a.movups_mx(Reg::Rbp, OFF_FLOAT_SAVED, Xmm::Xmm5);
    a.v_xxx(V::And, Xmm::Xmm3, Xmm::Xmm0, Xmm::Xmm8);
    a.v_xxx(V::And, Xmm::Xmm4, Xmm::Xmm1, Xmm::Xmm8);
    a.v_xxx(V::MaxI, Xmm::Xmm5, Xmm::Xmm3, Xmm::Xmm4);
    a.v_xxm(V::AddI, Xmm::Xmm2, Xmm::Xmm5, Reg::Rbp, OFF_EXP_2);
    a.psrad_xi(Xmm::Xmm2, 31);
    a.v_xxm(V::And, Xmm::Xmm2, Xmm::Xmm2, Reg::Rbp, OFF_EXP_2);
    a.movups_mx(Reg::Rbp, OFF_FLOAT_X, Xmm::Xmm2);
    for u in [Xmm::Xmm3, Xmm::Xmm4] {
        a.v_xxx(V::SubI, u, u, Xmm::Xmm2);
        a.v_xxm(V::MaxI, u, u, Reg::Rbp, OFF_LANE_MASKS);
    }
    a.v_xxx(V::SubI, Xmm::Xmm5, Xmm::Xmm5, Xmm::Xmm2);
    a.v_xxm(V::And, Xmm::Xmm5, Xmm::Xmm5, Reg::Rbp, OFF_EXP_MASK);
    a.v_xxm(V::SubI, Xmm::Xmm5, Xmm::Xmm5, Reg::Rbp, OFF_EXP_LSB_MASK);
    emit_align_avx(a, Xmm::Xmm0, Xmm::Xmm1, Xmm::Xmm2);
    a.v_xxx(V::Add, Xmm::Xmm0, Xmm::Xmm3, Xmm::Xmm4);
    a.v_xxx(V::And, Xmm::Xmm2, Xmm::Xmm0, Xmm::Xmm8);
    a.v_xxm(V::CmpGtI, Xmm::Xmm3, Xmm::Xmm2, Reg::Rbp, OFF_LANE_MASKS);
    a.v_xxm(V::And, Xmm::Xmm3, Xmm::Xmm3, Reg::Rbp, OFF_FLOAT_X);
    a.v_xxx(V::AddI, Xmm::Xmm2, Xmm::Xmm2, Xmm::Xmm3);
    a.movups_xm(Xmm::Xmm5, Reg::Rbp, OFF_FLOAT_SAVED);
    emit_scaled_end(a);
}

/// What [`jit_float_helper`] computes. `Madd` and `Msub` take the accumulator too.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum FloatOp {
    Add,
    Sub,
    Mul,
    Madd,
    Msub,
    Div,
    Sqrt,
    Rsqrt,
}

/// Where a cold call to [`jit_float_helper`] takes its operands and leaves its result.
#[derive(Clone, Copy)]
enum FloatRegs {
    /// FMAC lanes. Without `x` that operand is in `float_x` already.
    Vec { x: Option<Xmm>, y: Xmm, result: Xmm },
    /// FMAC lanes with AVX2: the lanes, the operands' registers, and the result's.
    Avx(FieldMask, Xmm, Xmm, Xmm),
    /// `FDIV`: numerator in `Rax`, divisor in `Rdx`, result in `Rax`.
    Fdiv,
}

/// A cold call to [`jit_float_helper`], emitted after the block's body.
struct ColdFloat {
    entry: Label,
    back: Label,
    op: FloatOp,
    regs: FloatRegs,
}

/// Emits the cold calls of a block. `Rdi` receives the overflow bits of the MAC flags.
fn emit_cold_floats(a: &mut Asm, colds: Vec<ColdFloat>) {
    for c in colds {
        a.bind(c.entry);
        if let FloatRegs::Avx(dest, x, y, result) = c.regs {
            if x != Xmm::Xmm0 {
                a.movaps_xx(Xmm::Xmm0, x);
            }
            if y != Xmm::Xmm1 {
                a.movaps_xx(Xmm::Xmm1, y);
            }
            if matches!(c.op, FloatOp::Mul | FloatOp::Madd | FloatOp::Msub) {
                a.call_mem(Reg::Rbp, OFF_SCALED_MUL);
            }
            if matches!(c.op, FloatOp::Madd | FloatOp::Msub) {
                a.movaps_xx(Xmm::Xmm1, Xmm::Xmm0);
                a.movaps_xx(Xmm::Xmm0, Xmm::Xmm11);
            }
            if matches!(c.op, FloatOp::Sub | FloatOp::Msub) {
                a.v_xxm(V::Xor, Xmm::Xmm1, Xmm::Xmm1, Reg::Rbp, OFF_SIGN_MASK);
            }
            if c.op != FloatOp::Mul {
                a.call_mem(Reg::Rbp, OFF_SCALED_ADD);
            }
            if result != Xmm::Xmm0 {
                a.movaps_xx(result, Xmm::Xmm0);
            }
            a.and_ri32(Reg::Rdi, u32::from(dest.0 & 0x0F) << 12);
            a.jmp(c.back);
            continue;
        }
        match c.regs {
            FloatRegs::Vec { x, y, result } => {
                if let Some(x) = x {
                    a.movups_mx(Reg::Rbp, OFF_FLOAT_X, x);
                }
                a.movups_mx(Reg::Rbp, OFF_FLOAT_Y, y);
                a.movups_mx(Reg::Rbp, OFF_FLOAT_RESULT, result);
                a.mov_rr32(ABI_ARG2, Reg::Rax);
            }
            FloatRegs::Avx(..) => unreachable!("computed above"),
            FloatRegs::Fdiv => {
                a.mov_mr32(Reg::Rbp, OFF_FLOAT_X, Reg::Rax);
                a.mov_mr32(Reg::Rbp, OFF_FLOAT_Y, Reg::Rdx);
            }
        }
        a.mov_ri32(ABI_ARG1, c.op as u32);
        a.call_mem(Reg::Rbp, OFF_FLOAT_THUNK);
        match c.regs {
            FloatRegs::Vec { result, .. } => {
                a.movups_xm(result, Reg::Rbp, OFF_FLOAT_RESULT);
                a.mov_rm32(Reg::Rdi, Reg::Rbp, OFF_FLOAT_OVERFLOW);
            }
            FloatRegs::Avx(..) => {}
            FloatRegs::Fdiv => a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_FLOAT_RESULT),
        }
        a.jmp(c.back);
    }
}

/// Puts the routines that compiled code calls through the context in the code cache, and returns
/// [`emit_float_thunk`]'s, [`emit_xgkick_thunk`]'s, [`emit_scaled_mul`]'s and [`emit_scaled_add`]'s addresses.
fn push_float_routines(
    code: &mut CodeMemory,
    asm: &mut Asm,
) -> Result<[*const u8; 4], &'static str> {
    let mut at = [core::ptr::null(); 4];
    for (at, emit) in
        at.iter_mut().zip([emit_float_thunk, emit_xgkick_thunk, emit_scaled_mul, emit_scaled_add])
    {
        asm.clear();
        emit(asm);
        code.align(16);
        *at = code.push(asm.finish()).ok_or("failed to allocate a vu float routine")?;
    }
    Ok(at)
}

/// Loads `Xmm9` and `Xmm10`, which compiled code never writes in exact mode.
fn emit_load_exp_constants(a: &mut Asm) {
    a.movups_xm(Xmm::Xmm9, Reg::Rbp, if a.avx2 { OFF_EXP_24 } else { OFF_IEEE_LIMIT });
    a.movups_xm(Xmm::Xmm10, Reg::Rbp, OFF_EXP_MASK);
}

const THUNK_LIVE_XMMS: [Xmm; 10] = [
    Xmm::Xmm5,
    Xmm::Xmm6,
    Xmm::Xmm7,
    Xmm::Xmm9,
    Xmm::Xmm10,
    Xmm::Xmm11,
    Xmm::Xmm12,
    Xmm::Xmm13,
    Xmm::Xmm14,
    Xmm::Xmm15,
];
const THUNK_LIVE_VI: [Reg; 3] = [Reg::R9, Reg::R10, Reg::R11];

/// Emits the thunk through which compiled blocks call [`jit_float_helper`]: it keeps every
/// register that is live inside a block (including `Xmm5`/`Xmm9`/`Xmm10`).
fn emit_float_thunk(a: &mut Asm) {
    // The return address, and Win64's 32 bytes of shadow space.
    a.sub_ri64(Reg::Rsp, 40);
    a.mov_mr64(Reg::Rbp, OFF_SAVED_R8, Reg::R8);
    for (i, &r) in THUNK_LIVE_VI.iter().enumerate() {
        a.mov_mr64(Reg::Rbp, OFF_SAVED_VI_REGS + i as i32 * 8, r);
    }
    for (i, &xmm) in THUNK_LIVE_XMMS.iter().enumerate() {
        a.movups_mx(Reg::Rbp, OFF_FLOAT_SAVED + i as i32 * 16, xmm);
    }
    a.movups_mx(Reg::Rbp, OFF_FLOAT_ACC, Xmm::Xmm11);
    a.mov_rr64(ABI_ARG0, Reg::Rbp);
    a.ldmxcsr(Reg::Rbp, OFF_RUST_MXCSR);
    a.call_mem(Reg::Rbp, OFF_FLOAT_HELPER);
    a.ldmxcsr(Reg::Rbp, OFF_VU_MXCSR);
    for (i, &xmm) in THUNK_LIVE_XMMS.iter().enumerate() {
        a.movups_xm(xmm, Reg::Rbp, OFF_FLOAT_SAVED + i as i32 * 16);
    }
    a.movups_xm(Xmm::Xmm8, Reg::Rbp, OFF_ABS_MASK);
    for (i, &r) in THUNK_LIVE_VI.iter().enumerate() {
        a.mov_rm64(r, Reg::Rbp, OFF_SAVED_VI_REGS + i as i32 * 8);
    }
    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_SAVED_R8);
    a.add_ri64(Reg::Rsp, 40);
    a.ret();
}

/// Emits the thunk through which compiled VU1 blocks call [`jit_xgkick_helper`]
/// (`ABI_ARG1` = aligned byte address) without flushing or exiting the block.
fn emit_xgkick_thunk(a: &mut Asm) {
    a.sub_ri64(Reg::Rsp, 40);
    a.mov_mr64(Reg::Rbp, OFF_SAVED_R8, Reg::R8);
    for (i, &r) in THUNK_LIVE_VI.iter().enumerate() {
        a.mov_mr64(Reg::Rbp, OFF_SAVED_VI_REGS + i as i32 * 8, r);
    }
    for (i, &xmm) in THUNK_LIVE_XMMS.iter().enumerate() {
        a.movups_mx(Reg::Rbp, OFF_FLOAT_SAVED + i as i32 * 16, xmm);
    }
    a.mov_rr64(ABI_ARG0, Reg::Rbp);
    a.ldmxcsr(Reg::Rbp, OFF_RUST_MXCSR);
    a.call_mem(Reg::Rbp, OFF_XGKICK_HELPER);
    a.ldmxcsr(Reg::Rbp, OFF_VU_MXCSR);
    for (i, &xmm) in THUNK_LIVE_XMMS.iter().enumerate() {
        a.movups_xm(xmm, Reg::Rbp, OFF_FLOAT_SAVED + i as i32 * 16);
    }
    a.movups_xm(Xmm::Xmm8, Reg::Rbp, OFF_ABS_MASK);
    for (i, &r) in THUNK_LIVE_VI.iter().enumerate() {
        a.mov_rm64(r, Reg::Rbp, OFF_SAVED_VI_REGS + i as i32 * 8);
    }
    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_SAVED_R8);
    a.add_ri64(Reg::Rsp, 40);
    a.ret();
}

/// Computes what SSE2 cannot, with the interpreter's arithmetic (`ps2_vu::float`).
///
/// # Safety
/// `ctx` is the running block's context, `op` a [`FloatOp`] and `lanes` has a bit for each
/// lane that SSE2 could not compute, x in bit 0 (unused for `FDIV`).
unsafe extern "C" fn jit_float_helper(ctx: *mut VuJitContext, op: u32, lanes: u32) {
    // SAFETY: the thunk passes the context that the running block has in `Rbp`, and
    // nothing else refers to it until the call returns.
    let ctx = unsafe { &mut *ctx };
    let (x, y, acc) = (ctx.float_x, ctx.float_y, ctx.float_acc);
    if op >= FloatOp::Div as u32 {
        ctx.float_result[0] = if op == FloatOp::Div as u32 {
            float::ps2_div(x[0], y[0]).0
        } else if op == FloatOp::Sqrt as u32 {
            float::ps2_sqrt(y[0]).0
        } else {
            float::ps2_rsqrt(x[0], y[0]).0
        };
        return;
    }
    let mut overflow = 0;
    for i in 0..4 {
        if lanes >> i & 1 == 0 {
            continue;
        }
        let (bits, flags) = if op == FloatOp::Add as u32 {
            float::ps2_add(x[i], y[i])
        } else if op == FloatOp::Sub as u32 {
            float::ps2_sub(x[i], y[i])
        } else if op == FloatOp::Mul as u32 {
            float::ps2_mul(x[i], y[i])
        } else if op == FloatOp::Madd as u32 {
            float::ps2_madd(acc[i], x[i], y[i])
        } else {
            float::ps2_msub(acc[i], x[i], y[i])
        };
        ctx.float_result[i] = bits;
        if flags.overflow {
            overflow |= 0x8000 >> i;
        }
    }
    ctx.float_overflow = overflow;
}

/// Exact branchless PS2 float `MAX` (`is_min == false`) or `MINI` (`is_min == true`)
/// over `Xmm0` (`a`) and `Xmm1` (`b`), returning the result in `Xmm0`.
///
/// Matches `ps2_vu::float::{ps2_max, ps2_min}` bit-for-bit across all 2^32 patterns,
/// including PS2 finite `0x7FFF_FFFF`/`0xFFFF_FFFF`, denormals, and `-0.0`/`+0.0` ties.
/// Clobbers `Xmm1..Xmm5`.
///
/// `VU_MXCSR` has DAZ, so `maxps` and `minps` take denormals as signed zeros, and of two
/// equal operands they give the second one. Only the numbers that are NaNs to them need
/// the integer path.
fn emit_ps2_minmax(a: &mut Asm, is_min: bool) {
    let (fast, done) = (a.new_label(), a.new_label());
    a.movaps_xx(Xmm::Xmm2, Xmm::Xmm0);
    a.cmpunordps_xx(Xmm::Xmm2, Xmm::Xmm1);
    a.movmskps_rx(Reg::Rax, Xmm::Xmm2);
    a.test_rr32(Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, fast);
    // `VuVfCache` keeps registers there.
    a.movups_mx(Reg::Rbp, OFF_FLOAT_SAVED, Xmm::Xmm6);
    a.movups_mx(Reg::Rbp, OFF_FLOAT_SAVED + 16, Xmm::Xmm7);
    emit_ps2_minmax_integer(a, is_min);
    a.movups_xm(Xmm::Xmm6, Reg::Rbp, OFF_FLOAT_SAVED);
    a.movups_xm(Xmm::Xmm7, Reg::Rbp, OFF_FLOAT_SAVED + 16);
    a.jmp(done);
    a.bind(fast);
    if is_min {
        a.minps_xx(Xmm::Xmm1, Xmm::Xmm0);
    } else {
        a.maxps_xx(Xmm::Xmm1, Xmm::Xmm0);
    }
    a.movaps_xx(Xmm::Xmm0, Xmm::Xmm1);
    a.bind(done);
}

/// [`emit_ps2_minmax`] for every number, with integer comparisons.
/// Uses `Xmm8` (`abs_mask`) so `Xmm5` stays preserved for `VuVfCache`.
fn emit_ps2_minmax_integer(a: &mut Asm, is_min: bool) {
    a.pxor_xx(Xmm::Xmm6, Xmm::Xmm6);
    a.movups_xm(Xmm::Xmm7, Reg::Rbp, OFF_EXP_MASK);

    // Flush denormals (exp == 0 -> signed zero) in Xmm0 and Xmm1.
    a.movaps_xx(Xmm::Xmm2, Xmm::Xmm0);
    a.pand_xx(Xmm::Xmm2, Xmm::Xmm7);
    a.pcmpeqd_xx(Xmm::Xmm2, Xmm::Xmm6);
    a.pand_xx(Xmm::Xmm2, Xmm::Xmm8);
    a.pandn_xx(Xmm::Xmm2, Xmm::Xmm0);
    a.movaps_xx(Xmm::Xmm0, Xmm::Xmm2);

    a.movaps_xx(Xmm::Xmm2, Xmm::Xmm1);
    a.pand_xx(Xmm::Xmm2, Xmm::Xmm7);
    a.pcmpeqd_xx(Xmm::Xmm2, Xmm::Xmm6);
    a.pand_xx(Xmm::Xmm2, Xmm::Xmm8);
    a.pandn_xx(Xmm::Xmm2, Xmm::Xmm1);
    a.movaps_xx(Xmm::Xmm1, Xmm::Xmm2);

    // Map flushed sign-magnitude float to order-preserving signed i32 key:
    //   k(x) = if sign(x) { -(x & 0x7FFF_FFFF) } else { x & 0x7FFF_FFFF }
    // Note k(+0.0) == k(-0.0) == 0, so ties pick `a` (matching ps2_max / ps2_min).
    a.movaps_xx(Xmm::Xmm4, Xmm::Xmm0);
    a.psrad_xi(Xmm::Xmm4, 31);
    a.movaps_xx(Xmm::Xmm2, Xmm::Xmm0);
    a.pand_xx(Xmm::Xmm2, Xmm::Xmm8);
    a.pxor_xx(Xmm::Xmm2, Xmm::Xmm4);
    a.psubd_xx(Xmm::Xmm2, Xmm::Xmm4);

    a.movaps_xx(Xmm::Xmm4, Xmm::Xmm1);
    a.psrad_xi(Xmm::Xmm4, 31);
    a.movaps_xx(Xmm::Xmm3, Xmm::Xmm1);
    a.pand_xx(Xmm::Xmm3, Xmm::Xmm8);
    a.pxor_xx(Xmm::Xmm3, Xmm::Xmm4);
    a.psubd_xx(Xmm::Xmm3, Xmm::Xmm4);

    // Pick b iff (is_min ? ka > kb : kb > ka), else a.
    let mask_reg = if is_min {
        a.pcmpgtd_xx(Xmm::Xmm2, Xmm::Xmm3);
        Xmm::Xmm2
    } else {
        a.pcmpgtd_xx(Xmm::Xmm3, Xmm::Xmm2);
        Xmm::Xmm3
    };
    a.pand_xx(Xmm::Xmm1, mask_reg);
    a.pandn_xx(mask_reg, Xmm::Xmm0);
    a.por_xx(Xmm::Xmm1, mask_reg);
    a.movaps_xx(Xmm::Xmm0, Xmm::Xmm1);
}

#[allow(clippy::too_many_arguments)]
fn emit_upper(
    a: &mut Asm,
    op: UpperOp,
    cycle_idx: i32,
    _saved_vf: Option<u8>,
    fast_math: bool,
    mac_mode: MacTrackMode,
    alloc: &VuBlockAlloc,
    dirty_vf: &mut u32,
    vfc: &mut VuVfCache,
    colds: &mut Vec<ColdFloat>,
) {
    enum Rhs {
        Vec(u8),
        Bc(u8, Bc),
        ImmI,
        RegQ,
    }
    // Where the two operands are: with AVX2 in any registers, and else in `Xmm0` and `Xmm1`.
    let operands = core::cell::Cell::new((Xmm::Xmm0, Xmm::Xmm1));
    let set = |a: &mut Asm, first: bool, xmm: Xmm| {
        let scratch = if first { Xmm::Xmm0 } else { Xmm::Xmm1 };
        let at = if a.avx2 { xmm } else { scratch };
        if at != xmm {
            a.movaps_xx(at, xmm);
        }
        let (x, y) = operands.get();
        operands.set(if first { (at, y) } else { (x, at) });
    };
    // These load the operands, and return whether one is known to be zero in every lane of
    // `dest` (`vf00`).
    let load_lhs = |a: &mut Asm, fs: u8, vfc: &mut VuVfCache, dest: FieldMask| -> bool {
        let xmm = emit_read_vf(a, fs, alloc, vfc);
        set(a, true, xmm);
        fs & 0x1F == 0 && dest.0 & 1 == 0
    };
    let load_rhs = |a: &mut Asm, rhs: Rhs, dest: FieldMask, vfc: &mut VuVfCache| -> bool {
        match rhs {
            Rhs::Vec(ft) => {
                let xmm = emit_read_vf(a, ft, alloc, vfc);
                set(a, false, xmm);
                ft & 0x1F == 0 && dest.0 & 1 == 0
            }
            Rhs::Bc(ft, bc) => {
                let xmm = emit_read_vf(a, ft, alloc, vfc);
                if a.avx2 {
                    a.vpermilps_xxi(Xmm::Xmm1, xmm, bc_shuf(bc));
                } else {
                    a.movaps_xx(Xmm::Xmm1, xmm);
                    a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, bc_shuf(bc));
                }
                set(a, false, Xmm::Xmm1);
                ft & 0x1F == 0 && bc.index() < 3
            }
            Rhs::ImmI | Rhs::RegQ => {
                let mut from = OFF_I_REG;
                if matches!(rhs, Rhs::RegQ) {
                    emit_fdiv_check_commit(a, cycle_idx, mac_mode == MacTrackMode::MacAndStatus);
                    from = OFF_Q;
                }
                if a.avx2 {
                    a.vbroadcastss_xm(Xmm::Xmm1, Reg::Rbp, from);
                } else {
                    a.movss_xm(Xmm::Xmm1, Reg::Rbp, from);
                    a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0x00);
                }
                set(a, false, Xmm::Xmm1);
                false
            }
        }
    };
    // Puts the operands into `Xmm0` and `Xmm1`.
    let to_scratch = |a: &mut Asm| {
        let (x, y) = operands.get();
        if x != Xmm::Xmm0 {
            a.movaps_xx(Xmm::Xmm0, x);
        }
        if y != Xmm::Xmm1 {
            a.movaps_xx(Xmm::Xmm1, y);
        }
        operands.set((Xmm::Xmm0, Xmm::Xmm1));
    };

    let dirty_vf_cell = core::cell::Cell::new(*dirty_vf);
    let write_vf_or_acc =
        |a: &mut Asm, dest: FieldMask, fd: Option<u8>, src: Xmm, vfc: &mut VuVfCache| {
            if let Some(reg) = fd {
                let mut dvf = dirty_vf_cell.get();
                emit_write_vf(a, reg, dest, src, alloc, &mut dvf, vfc);
                dirty_vf_cell.set(dvf);
            } else {
                let m = dest.0 & 0x0F;
                if m == 0x0F {
                    if src != Xmm::Xmm11 {
                        a.movaps_xx(Xmm::Xmm11, src);
                    }
                } else if m != 0 {
                    if a.avx2 {
                        let keep = !m.reverse_bits() >> 4;
                        a.vblendps_xxxi(Xmm::Xmm11, src, Xmm::Xmm11, keep);
                    } else {
                        emit_keep_lanes(a, src, Xmm::Xmm11, m);
                        a.movaps_xx(Xmm::Xmm11, src);
                    }
                }
            }
        };

    let colds = core::cell::RefCell::new(colds);
    let track = mac_mode != MacTrackMode::None;
    // Checks `result` and lets `jit_float_helper` do `op` where SSE2 could not. Then it
    // schedules the MAC flags and writes the result.
    let finish = |a: &mut Asm,
                  op: FloatOp,
                  dest: FieldMask,
                  fd: Option<u8>,
                  regs: FloatRegs,
                  (result, product): (Xmm, Option<Xmm>),
                  vfc: &mut VuVfCache| {
        if track {
            a.xor_rr32(Reg::Rdi, Reg::Rdi);
        }
        if dest.0 & 0x0F != 0 {
            let (entry, back) = (a.new_label(), a.new_label());
            emit_ieee_guard(a, result, product, dest, entry);
            a.bind(back);
            colds.borrow_mut().push(ColdFloat { entry, back, op, regs });
        }
        // What follows uses `Xmm2` and `Xmm3`.
        a.movaps_xx(Xmm::Xmm0, result);
        if track {
            emit_schedule_mac(a, Xmm::Xmm0, dest.0, cycle_idx, mac_mode);
        }
        write_vf_or_acc(a, dest, fd, Xmm::Xmm0, vfc);
    };
    // `op` with AVX2, `zero` being a sum with nothing to align.
    let emit_fmac_avx = |a: &mut Asm,
                         op: FloatOp,
                         dest: FieldMask,
                         fd: Option<u8>,
                         zero: bool,
                         vfc: &mut VuVfCache| {
        if track {
            a.xor_rr32(Reg::Rdi, Reg::Rdi);
        }
        let (entry, back) = (a.new_label(), a.new_label());
        let subtract = matches!(op, FloatOp::Sub | FloatOp::Msub);
        let (x, y) = operands.get();
        // Where a result that replaces the whole register goes at once.
        let whole = match fd.map(|r| r & 0x1F) {
            _ if dest.0 & 0x0F != 0x0F => None,
            None => Some(Xmm::Xmm11),
            Some(0) => None,
            Some(r) => alloc.get_vf(r).or_else(|| vfc.take_avoiding(a, r, (Some(x), Some(y)))),
        };
        if fast_math {
            // Keep `x`, `y`, and (for `Madd`/`Msub`) `Xmm11` intact for the rare
            // cold path when an operand/result hits exp == 255 / Inf / NaN.
            let result = whole
                .filter(|&to| {
                    to != x
                        && to != y
                        && (!matches!(op, FloatOp::Madd | FloatOp::Msub) || to != Xmm::Xmm11)
                })
                .unwrap_or(Xmm::Xmm4);
            match op {
                FloatOp::Add => a.v_xxx(V::Add, result, x, y),
                FloatOp::Sub => a.v_xxx(V::Sub, result, x, y),
                FloatOp::Mul => a.v_xxx(V::Mul, result, x, y),
                FloatOp::Madd => {
                    a.v_xxx(V::Mul, Xmm::Xmm2, x, y);
                    a.v_xxx(V::Add, result, Xmm::Xmm11, Xmm::Xmm2);
                }
                FloatOp::Msub => {
                    a.v_xxx(V::Mul, Xmm::Xmm2, x, y);
                    a.v_xxx(V::Sub, result, Xmm::Xmm11, Xmm::Xmm2);
                }
                _ => unreachable!(),
            }
            emit_ieee_guard_avx(a, result, dest, entry);
            a.bind(back);
            let regs = FloatRegs::Avx(dest, x, y, result);
            colds.borrow_mut().push(ColdFloat { entry, back, op, regs });
            write_vf_or_acc(a, dest, fd, result, vfc);
            if track {
                emit_schedule_mac(a, whole.unwrap_or(result), dest.0, cycle_idx, mac_mode);
            }
            return;
        }
        let result;
        if op == FloatOp::Mul || zero {
            let plain = match op {
                FloatOp::Mul => V::Mul,
                FloatOp::Sub => V::Sub,
                _ => V::Add,
            };
            // The cold path needs the operands.
            result = whole.filter(|&to| to != x && to != y).unwrap_or(Xmm::Xmm2);
            a.v_xxx(plain, result, x, y);
            emit_ieee_guard_avx(a, result, dest, entry);
        } else {
            result = whole.unwrap_or(Xmm::Xmm0);
            if matches!(op, FloatOp::Madd | FloatOp::Msub) {
                a.v_xxx(V::Mul, Xmm::Xmm2, x, y);
                let (xy, to) = ((Xmm::Xmm11, Xmm::Xmm2), (Xmm::Xmm0, result));
                emit_ps2_addsub_avx2(a, xy, to, subtract, dest, entry);
            } else {
                emit_ps2_addsub_avx2(a, (x, y), (Xmm::Xmm2, result), subtract, dest, entry);
            }
        }
        a.bind(back);
        let regs = FloatRegs::Avx(dest, x, y, result);
        colds.borrow_mut().push(ColdFloat { entry, back, op, regs });
        write_vf_or_acc(a, dest, fd, result, vfc);
        if track {
            emit_schedule_mac(a, whole.unwrap_or(result), dest.0, cycle_idx, mac_mode);
        }
    };
    let emit_fmac_addsub = |a: &mut Asm,
                            dest: FieldMask,
                            fd: Option<u8>,
                            zero: bool,
                            vfc: &mut VuVfCache,
                            subtract: bool| {
        if a.avx2 {
            let op = if subtract { FloatOp::Sub } else { FloatOp::Add };
            return emit_fmac_avx(a, op, dest, fd, zero, vfc);
        }
        if zero || fast_math {
            // Nothing to align (or fast-math direct SSE2 with IEEE exp==255 guard).
            a.movaps_xx(Xmm::Xmm3, Xmm::Xmm0);
            if subtract {
                a.subps_xx(Xmm::Xmm3, Xmm::Xmm1);
            } else {
                a.addps_xx(Xmm::Xmm3, Xmm::Xmm1);
            }
        } else {
            emit_ps2_addsub(a, Xmm::Xmm0, Xmm::Xmm1, subtract);
        }
        let regs = FloatRegs::Vec { x: Some(Xmm::Xmm0), y: Xmm::Xmm1, result: Xmm::Xmm3 };
        let op = if subtract { FloatOp::Sub } else { FloatOp::Add };
        finish(a, op, dest, fd, regs, (Xmm::Xmm3, None), vfc);
    };
    let emit_fmac_add =
        |a: &mut Asm, dest: FieldMask, fd: Option<u8>, zero: bool, vfc: &mut VuVfCache| {
            emit_fmac_addsub(a, dest, fd, zero, vfc, false);
        };
    let emit_fmac_sub =
        |a: &mut Asm, dest: FieldMask, fd: Option<u8>, zero: bool, vfc: &mut VuVfCache| {
            emit_fmac_addsub(a, dest, fd, zero, vfc, true);
        };
    let emit_fmac_mul = |a: &mut Asm, dest: FieldMask, fd: Option<u8>, vfc: &mut VuVfCache| {
        if a.avx2 {
            return emit_fmac_avx(a, FloatOp::Mul, dest, fd, false, vfc);
        }
        a.movaps_xx(Xmm::Xmm3, Xmm::Xmm0);
        a.mulps_xx(Xmm::Xmm3, Xmm::Xmm1);
        let regs = FloatRegs::Vec { x: Some(Xmm::Xmm0), y: Xmm::Xmm1, result: Xmm::Xmm3 };
        finish(a, FloatOp::Mul, dest, fd, regs, (Xmm::Xmm3, None), vfc);
    };
    let emit_fmac_macc =
        |a: &mut Asm, dest: FieldMask, fd: Option<u8>, vfc: &mut VuVfCache, subtract: bool| {
            if a.avx2 {
                let op = if subtract { FloatOp::Msub } else { FloatOp::Madd };
                return emit_fmac_avx(a, op, dest, fd, false, vfc);
            }
            // No register is free to keep the first operand for the helper.
            a.movups_mx(Reg::Rbp, OFF_FLOAT_X, Xmm::Xmm0);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            if fast_math {
                a.movaps_xx(Xmm::Xmm3, Xmm::Xmm11);
                if subtract {
                    a.subps_xx(Xmm::Xmm3, Xmm::Xmm0);
                } else {
                    a.addps_xx(Xmm::Xmm3, Xmm::Xmm0);
                }
            } else {
                emit_ps2_addsub(a, Xmm::Xmm11, Xmm::Xmm0, subtract);
            }
            let regs = FloatRegs::Vec { x: None, y: Xmm::Xmm1, result: Xmm::Xmm3 };
            let op = if subtract { FloatOp::Msub } else { FloatOp::Madd };
            finish(a, op, dest, fd, regs, (Xmm::Xmm3, Some(Xmm::Xmm0)), vfc);
        };
    let emit_minmax = |a: &mut Asm, dest: FieldMask, fd: u8, is_min: bool, vfc: &mut VuVfCache| {
        to_scratch(a);
        emit_ps2_minmax(a, is_min);
        write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0, vfc);
    };
    let emit_fmac_madd = |a: &mut Asm, dest: FieldMask, fd: Option<u8>, vfc: &mut VuVfCache| {
        emit_fmac_macc(a, dest, fd, vfc, false);
    };
    let emit_fmac_msub = |a: &mut Asm, dest: FieldMask, fd: Option<u8>, vfc: &mut VuVfCache| {
        emit_fmac_macc(a, dest, fd, vfc, true);
    };

    match op {
        UpperOp::Nop => {}
        UpperOp::Add { dest, fd, fs, ft } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_fmac_add(a, dest, Some(fd), x0 || y0, vfc);
        }
        UpperOp::AddBc { dest, fd, fs, ft, bc } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_fmac_add(a, dest, Some(fd), x0 || y0, vfc);
        }
        UpperOp::AddI { dest, fd, fs } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_fmac_add(a, dest, Some(fd), x0 || y0, vfc);
        }
        UpperOp::AddQ { dest, fd, fs } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::RegQ, dest, vfc);
            emit_fmac_add(a, dest, Some(fd), x0 || y0, vfc);
        }
        UpperOp::Adda { dest, fs, ft } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_fmac_add(a, dest, None, x0 || y0, vfc);
        }
        UpperOp::AddaBc { dest, fs, ft, bc } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_fmac_add(a, dest, None, x0 || y0, vfc);
        }
        UpperOp::AddaI { dest, fs } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_fmac_add(a, dest, None, x0 || y0, vfc);
        }
        UpperOp::AddaQ { dest, fs } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::RegQ, dest, vfc);
            emit_fmac_add(a, dest, None, x0 || y0, vfc);
        }
        UpperOp::Sub { dest, fd, fs, ft } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_fmac_sub(a, dest, Some(fd), x0 || y0, vfc);
        }
        UpperOp::SubBc { dest, fd, fs, ft, bc } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_fmac_sub(a, dest, Some(fd), x0 || y0, vfc);
        }
        UpperOp::SubI { dest, fd, fs } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_fmac_sub(a, dest, Some(fd), x0 || y0, vfc);
        }
        UpperOp::SubQ { dest, fd, fs } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::RegQ, dest, vfc);
            emit_fmac_sub(a, dest, Some(fd), x0 || y0, vfc);
        }
        UpperOp::Suba { dest, fs, ft } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_fmac_sub(a, dest, None, x0 || y0, vfc);
        }
        UpperOp::SubaBc { dest, fs, ft, bc } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_fmac_sub(a, dest, None, x0 || y0, vfc);
        }
        UpperOp::SubaI { dest, fs } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_fmac_sub(a, dest, None, x0 || y0, vfc);
        }
        UpperOp::SubaQ { dest, fs } => {
            let x0 = load_lhs(a, fs, vfc, dest);
            let y0 = load_rhs(a, Rhs::RegQ, dest, vfc);
            emit_fmac_sub(a, dest, None, x0 || y0, vfc);
        }
        UpperOp::Mul { dest, fd, fs, ft } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_fmac_mul(a, dest, Some(fd), vfc);
        }
        UpperOp::MulBc { dest, fd, fs, ft, bc } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_fmac_mul(a, dest, Some(fd), vfc);
        }
        UpperOp::MulI { dest, fd, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_fmac_mul(a, dest, Some(fd), vfc);
        }
        UpperOp::MulQ { dest, fd, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::RegQ, dest, vfc);
            emit_fmac_mul(a, dest, Some(fd), vfc);
        }
        UpperOp::Mula { dest, fs, ft } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_fmac_mul(a, dest, None, vfc);
        }
        UpperOp::MulaBc { dest, fs, ft, bc } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_fmac_mul(a, dest, None, vfc);
        }
        UpperOp::MulaI { dest, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_fmac_mul(a, dest, None, vfc);
        }
        UpperOp::MulaQ { dest, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::RegQ, dest, vfc);
            emit_fmac_mul(a, dest, None, vfc);
        }
        UpperOp::Madd { dest, fd, fs, ft } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_fmac_madd(a, dest, Some(fd), vfc);
        }
        UpperOp::MaddBc { dest, fd, fs, ft, bc } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_fmac_madd(a, dest, Some(fd), vfc);
        }
        UpperOp::MaddI { dest, fd, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_fmac_madd(a, dest, Some(fd), vfc);
        }
        UpperOp::MaddQ { dest, fd, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::RegQ, dest, vfc);
            emit_fmac_madd(a, dest, Some(fd), vfc);
        }
        UpperOp::Madda { dest, fs, ft } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_fmac_madd(a, dest, None, vfc);
        }
        UpperOp::MaddaBc { dest, fs, ft, bc } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_fmac_madd(a, dest, None, vfc);
        }
        UpperOp::MaddaI { dest, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_fmac_madd(a, dest, None, vfc);
        }
        UpperOp::MaddaQ { dest, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::RegQ, dest, vfc);
            emit_fmac_madd(a, dest, None, vfc);
        }
        UpperOp::Msub { dest, fd, fs, ft } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_fmac_msub(a, dest, Some(fd), vfc);
        }
        UpperOp::MsubBc { dest, fd, fs, ft, bc } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_fmac_msub(a, dest, Some(fd), vfc);
        }
        UpperOp::MsubI { dest, fd, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_fmac_msub(a, dest, Some(fd), vfc);
        }
        UpperOp::MsubQ { dest, fd, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::RegQ, dest, vfc);
            emit_fmac_msub(a, dest, Some(fd), vfc);
        }
        UpperOp::Msuba { dest, fs, ft } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_fmac_msub(a, dest, None, vfc);
        }
        UpperOp::MsubaBc { dest, fs, ft, bc } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_fmac_msub(a, dest, None, vfc);
        }
        UpperOp::MsubaI { dest, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_fmac_msub(a, dest, None, vfc);
        }
        UpperOp::MsubaQ { dest, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::RegQ, dest, vfc);
            emit_fmac_msub(a, dest, None, vfc);
        }
        UpperOp::Opmula { fs, ft } => {
            // a = [s.y, s.z, s.x, ?] (0xC9), b = [t.z, t.x, t.y, ?] (0xD2)
            load_lhs(a, fs, vfc, FieldMask::XYZ);
            load_rhs(a, Rhs::Vec(ft), FieldMask::XYZ, vfc);
            to_scratch(a);
            a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xC9);
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0xD2);
            emit_fmac_mul(a, FieldMask::XYZ, None, vfc);
        }
        UpperOp::Opmsub { fd, fs, ft } => {
            load_lhs(a, fs, vfc, FieldMask::XYZ);
            load_rhs(a, Rhs::Vec(ft), FieldMask::XYZ, vfc);
            to_scratch(a);
            a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xC9);
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0xD2);
            emit_fmac_msub(a, FieldMask::XYZ, Some(fd), vfc);
        }
        UpperOp::Max { dest, fd, fs, ft } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_minmax(a, dest, fd, false, vfc);
        }
        UpperOp::MaxBc { dest, fd, fs, ft, bc } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_minmax(a, dest, fd, false, vfc);
        }
        UpperOp::MaxI { dest, fd, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_minmax(a, dest, fd, false, vfc);
        }
        UpperOp::Mini { dest, fd, fs, ft } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Vec(ft), dest, vfc);
            emit_minmax(a, dest, fd, true, vfc);
        }
        UpperOp::MiniBc { dest, fd, fs, ft, bc } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::Bc(ft, bc), dest, vfc);
            emit_minmax(a, dest, fd, true, vfc);
        }
        UpperOp::MiniI { dest, fd, fs } => {
            load_lhs(a, fs, vfc, dest);
            load_rhs(a, Rhs::ImmI, dest, vfc);
            emit_minmax(a, dest, fd, true, vfc);
        }
        UpperOp::Abs { dest, ft, fs } => {
            let from = emit_read_vf(a, fs, alloc, vfc);
            let r = ft & 0x1F;
            if a.avx2 {
                let whole = if (dest.0 & 0x0F) == 0x0F && r != 0 {
                    alloc.get_vf(r).or_else(|| vfc.take_avoiding(a, r, (Some(from), None)))
                } else {
                    None
                };
                let dst = whole.unwrap_or(Xmm::Xmm0);
                a.v_xxx(V::And, dst, from, Xmm::Xmm8);
                write_vf_or_acc(a, dest, Some(ft), dst, vfc);
            } else {
                a.movaps_xx(Xmm::Xmm0, from);
                a.andps_xx(Xmm::Xmm0, Xmm::Xmm8);
                write_vf_or_acc(a, dest, Some(ft), Xmm::Xmm0, vfc);
            }
        }
        UpperOp::Itof { dest, ft, fs, frac_bits } => {
            let from = emit_read_vf(a, fs, alloc, vfc);
            a.cvtdq2ps_xx(Xmm::Xmm0, from);
            match frac_bits {
                4 => {
                    a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ITOF4_SCALE);
                    a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
                }
                12 => {
                    a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ITOF12_SCALE);
                    a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
                }
                15 => {
                    a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ITOF15_SCALE);
                    a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
                }
                _ => {}
            }
            write_vf_or_acc(a, dest, Some(ft), Xmm::Xmm0, vfc);
        }
        UpperOp::Ftoi { dest, ft, fs, frac_bits } => {
            let from = emit_read_vf(a, fs, alloc, vfc);
            a.movaps_xx(Xmm::Xmm0, from);
            a.movaps_xx(Xmm::Xmm4, Xmm::Xmm0);
            match frac_bits {
                4 => {
                    a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_FTOI4_SCALE);
                    a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
                }
                12 => {
                    a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_FTOI12_SCALE);
                    a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
                }
                15 => {
                    a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_FTOI15_SCALE);
                    a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
                }
                _ => {}
            }
            a.cvttps2dq_xx(Xmm::Xmm0, Xmm::Xmm0);
            // cvttps2dq returns 0x8000_0000 on overflow/NaN; saturate non-negative
            // inputs to i32::MAX (0x7FFF_FFFF) to match `ps2_vu::float::ps2_ftoi`.
            a.movups_xm(Xmm::Xmm2, Reg::Rbp, OFF_SIGN_MASK);
            a.movaps_xx(Xmm::Xmm3, Xmm::Xmm0);
            a.pcmpeqd_xx(Xmm::Xmm3, Xmm::Xmm2);
            a.psrad_xi(Xmm::Xmm4, 31);
            a.pandn_xx(Xmm::Xmm4, Xmm::Xmm3);
            a.paddd_xx(Xmm::Xmm0, Xmm::Xmm4);
            write_vf_or_acc(a, dest, Some(ft), Xmm::Xmm0, vfc);
        }
        UpperOp::Clip { fs, ft } => {
            // Exact branchless SSE2 6-bit CLIP flags directly on cached XMMs
            // (matches PS2's non-IEEE `0x7FFF_FFFF`/`0xFFFF_FFFF` finite max floats
            // and denormal-to-zero semantics with zero memory flushes and zero branches):
            //   +k: sign(v)==0 && |v| > |w|   (bits 0, 2, 4)
            //   -k: sign(v)==1 && |v| > |w|   (bits 1, 3, 5)
            let from_fs = emit_read_vf(a, fs, alloc, vfc);
            if from_fs != Xmm::Xmm0 {
                a.movaps_xx(Xmm::Xmm0, from_fs);
            }
            let from_ft = emit_read_vf(a, ft, alloc, vfc);
            if a.avx2 {
                a.vpermilps_xxi(Xmm::Xmm1, from_ft, 0xFF);
            } else {
                a.movaps_xx(Xmm::Xmm1, from_ft);
                a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0xFF);
            }
            // Flush denormal |w| (exp == 0) to 0 in Xmm1.
            a.andps_xx(Xmm::Xmm1, Xmm::Xmm8);
            a.movups_xm(Xmm::Xmm3, Reg::Rbp, OFF_EXP_MASK);
            a.movaps_xx(Xmm::Xmm2, Xmm::Xmm1);
            a.andps_xx(Xmm::Xmm2, Xmm::Xmm3);
            a.pxor_xx(Xmm::Xmm4, Xmm::Xmm4);
            a.pcmpeqd_xx(Xmm::Xmm4, Xmm::Xmm2);
            a.pandn_xx(Xmm::Xmm4, Xmm::Xmm1);
            a.movaps_xx(Xmm::Xmm1, Xmm::Xmm4);
            // Xmm2 = (|v| > |w|), then mask out denormal/zero v (exp(v) == 0) into Xmm4.
            a.movaps_xx(Xmm::Xmm2, Xmm::Xmm0);
            a.andps_xx(Xmm::Xmm2, Xmm::Xmm8);
            a.pcmpgtd_xx(Xmm::Xmm2, Xmm::Xmm1);
            a.andps_xx(Xmm::Xmm3, Xmm::Xmm0);
            a.pxor_xx(Xmm::Xmm4, Xmm::Xmm4);
            a.pcmpeqd_xx(Xmm::Xmm4, Xmm::Xmm3);
            a.pandn_xx(Xmm::Xmm4, Xmm::Xmm2);
            // Split active lanes by sign(v) and interleave [+x,-x,+y,-y] / [+z,-z].
            a.psrad_xi(Xmm::Xmm0, 31);
            a.movaps_xx(Xmm::Xmm1, Xmm::Xmm0);
            a.pandn_xx(Xmm::Xmm1, Xmm::Xmm4);
            a.pand_xx(Xmm::Xmm0, Xmm::Xmm4);
            a.movaps_xx(Xmm::Xmm2, Xmm::Xmm1);
            a.punpckldq_xx(Xmm::Xmm1, Xmm::Xmm0);
            a.punpckhdq_xx(Xmm::Xmm2, Xmm::Xmm0);
            a.movmskps_rx(Reg::Rcx, Xmm::Xmm1);
            a.movmskps_rx(Reg::Rax, Xmm::Xmm2);
            a.and_ri32(Reg::Rax, 3);
            a.shl_ri32(Reg::Rax, 4);
            a.or_rr32(Reg::Rcx, Reg::Rax);
            // Schedule 6-bit CLIP result in the 4-cycle FMAC CLIP FIFO (newest at slot 0,
            // oldest at slot 3). If slot 3 is occupied (4+ cycles old), commit it first.
            let lbl_slot3_empty = a.new_label();
            a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_CLIP_P_AT + 24);
            a.lea_mem(Reg::Rsi, Reg::Rdx, 1); // u64::MAX + 1 == 0
            a.xor_rr32(Reg::Rax, Reg::Rax);
            a.cmp_rr64(Reg::Rsi, Reg::Rax);
            a.jcc(Cc::E, lbl_slot3_empty);
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_FLAGS);
            a.shl_ri32(Reg::Rax, 6);
            a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_CLIP_P_BITS + 12);
            a.or_rr32(Reg::Rax, Reg::Rdx);
            a.and_ri32(Reg::Rax, 0x00FF_FFFF);
            a.mov_mr32(Reg::Rbp, OFF_CLIP_FLAGS, Reg::Rax);
            a.bind(lbl_slot3_empty);

            // Shift slots 2->3, 1->2, 0->1.
            for src in (0..3).rev() {
                let dst = src + 1;
                a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_CLIP_P_AT + src * 8);
                a.mov_mr64(Reg::Rbp, OFF_CLIP_P_AT + dst * 8, Reg::Rdx);
                a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_P_BITS + src * 4);
                a.mov_mr32(Reg::Rbp, OFF_CLIP_P_BITS + dst * 4, Reg::Rax);
            }
            // Push new CLIP into slot 0 ready at `r13 + cycle_idx + 4`.
            a.lea_mem(Reg::Rax, Reg::R13, cycle_idx + 4);
            a.mov_mr64(Reg::Rbp, OFF_CLIP_P_AT, Reg::Rax);
            a.mov_mr32(Reg::Rbp, OFF_CLIP_P_BITS, Reg::Rcx);
        }
    }
    *dirty_vf = dirty_vf_cell.get();
}

#[allow(clippy::too_many_arguments)]
fn emit_lower(
    a: &mut Asm,
    op: LowerOp,
    _cur_pc: u16,
    cycle_idx: i32,
    saved_vf: Option<u8>,
    data_qw_mask: u32,
    is_vu1: bool,
    fast_math: bool,
    step_checked: bool,
    commit_status: bool,
    same_cycle_fmac: bool,
    alloc: &VuBlockAlloc,
    dirty_vf: &mut u32,
    dirty_vi: &mut u16,
    vfc: &mut VuVfCache,
    colds: &mut Vec<ColdFloat>,
) {
    match op {
        LowerOp::Nop => {}
        LowerOp::Loi(word) => {
            a.mov_mi32(Reg::Rbp, OFF_I_REG, word);
        }
        LowerOp::WaitQ => {
            // FDIV stall/fast-forward and `pending_q -> q` commit already handled
            // by `emit_fdiv_pair_guard` at the start of `emit_pair`.
        }
        LowerOp::Div { fs, fsf, ft, ftf } => {
            emit_load_vf_lane_u32(a, Reg::Rax, fs, fsf.index(), saved_vf, alloc, dirty_vf, vfc);
            emit_load_vf_lane_u32(a, Reg::Rdx, ft, ftf.index(), saved_vf, alloc, dirty_vf, vfc);
            // Result sign = (num ^ den) & 0x8000_0000 in Rcx.
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.xor_rr32(Reg::Rcx, Reg::Rdx);
            a.and_ri32(Reg::Rcx, 0x8000_0000);
            emit_fdiv_clear_flags(a);

            let lbl_den_nz = a.new_label();
            let lbl_num_nz = a.new_label();
            let lbl_div_done = a.new_label();
            a.test_ri32(Reg::Rdx, 0x7F80_0000);
            a.jcc(Cc::Ne, lbl_den_nz);
            // Denominator is 0: result = sign | 0x7FFF_FFFF.
            emit_fdiv_by_zero_flags(a, Reg::Rax);
            a.mov_rr32(Reg::Rax, Reg::Rcx);
            a.or_ri32(Reg::Rax, 0x7FFF_FFFF);
            a.mov_mr32(Reg::Rbp, OFF_PENDING_Q, Reg::Rax);
            a.jmp(lbl_div_done);

            a.bind(lbl_den_nz);
            a.test_ri32(Reg::Rax, 0x7F80_0000);
            a.jcc(Cc::Ne, lbl_num_nz);
            // Numerator is 0, denominator non-zero: result = signed zero.
            a.mov_mr32(Reg::Rbp, OFF_PENDING_Q, Reg::Rcx);
            a.jmp(lbl_div_done);

            a.bind(lbl_num_nz);
            if fast_math && a.avx2 {
                a.movd_xr32(Xmm::Xmm0, Reg::Rax);
                a.movd_xr32(Xmm::Xmm1, Reg::Rdx);
                a.divss_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.v_xxm(V::Min, Xmm::Xmm0, Xmm::Xmm0, Reg::Rbp, OFF_IEEE_MAX);
                a.v_xxm(V::Max, Xmm::Xmm0, Xmm::Xmm0, Reg::Rbp, OFF_IEEE_MIN);
                a.movd_r32x(Reg::Rax, Xmm::Xmm0);
            } else {
                let (lbl_cold, lbl_back) = (a.new_label(), a.new_label());
                // Exponent 255 is no IEEE number.
                for reg in [Reg::Rax, Reg::Rdx] {
                    a.mov_rr32(Reg::Rsi, reg);
                    a.and_ri32(Reg::Rsi, 0x7FFF_FFFF);
                    a.cmp_ri32(Reg::Rsi, 0x7F80_0000);
                    a.jcc(Cc::Ge, lbl_cold);
                }
                // Nor is a quotient of 2^128 or more: leave at 2^126 by the exponents.
                a.mov_rr32(Reg::Rsi, Reg::Rax);
                a.and_ri32(Reg::Rsi, 0x7FFF_FFFF);
                a.mov_rr32(Reg::Rdi, Reg::Rdx);
                a.and_ri32(Reg::Rdi, 0x7FFF_FFFF);
                a.sub_rr32(Reg::Rsi, Reg::Rdi);
                a.cmp_ri32(Reg::Rsi, 0x3F00_0000);
                a.jcc(Cc::Ge, lbl_cold);
                colds.push(ColdFloat {
                    entry: lbl_cold,
                    back: lbl_back,
                    op: FloatOp::Div,
                    regs: FloatRegs::Fdiv,
                });
                a.movd_xr32(Xmm::Xmm0, Reg::Rax);
                a.movd_xr32(Xmm::Xmm1, Reg::Rdx);
                a.divss_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                a.bind(lbl_back);
            }
            a.mov_mr32(Reg::Rbp, OFF_PENDING_Q, Reg::Rax);

            a.bind(lbl_div_done);
            a.lea_mem(Reg::Rax, Reg::R13, cycle_idx + 7);
            a.mov_mr64(Reg::Rbp, OFF_FDIV_READY_AT, Reg::Rax);
        }
        LowerOp::Sqrt { ft, ftf } => {
            emit_load_vf_lane_u32(a, Reg::Rdx, ft, ftf.index(), saved_vf, alloc, dirty_vf, vfc);
            emit_fdiv_clear_flags(a);
            emit_fdiv_root_flags(a, Reg::Rdx);
            a.and_ri32(Reg::Rdx, 0x7FFF_FFFF);
            let lbl_nz = a.new_label();
            let lbl_done = a.new_label();
            a.test_ri32(Reg::Rdx, 0x7F80_0000);
            a.jcc(Cc::Ne, lbl_nz);
            a.mov_mi32(Reg::Rbp, OFF_PENDING_Q, 0);
            a.jmp(lbl_done);

            a.bind(lbl_nz);
            a.or_mr32(Reg::Rbp, OFF_PENDING_FDIV_FLAGS, Reg::Rsi);
            if fast_math && a.avx2 {
                a.movd_xr32(Xmm::Xmm0, Reg::Rdx);
                a.sqrtss_xx(Xmm::Xmm0, Xmm::Xmm0);
                a.v_xxm(V::Min, Xmm::Xmm0, Xmm::Xmm0, Reg::Rbp, OFF_IEEE_MAX);
                a.movd_r32x(Reg::Rax, Xmm::Xmm0);
            } else {
                let (lbl_cold, lbl_back) = (a.new_label(), a.new_label());
                a.cmp_ri32(Reg::Rdx, 0x7F80_0000);
                a.jcc(Cc::Ge, lbl_cold);
                colds.push(ColdFloat {
                    entry: lbl_cold,
                    back: lbl_back,
                    op: FloatOp::Sqrt,
                    regs: FloatRegs::Fdiv,
                });
                a.movd_xr32(Xmm::Xmm0, Reg::Rdx);
                a.sqrtss_xx(Xmm::Xmm0, Xmm::Xmm0);
                a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                a.bind(lbl_back);
            }
            a.mov_mr32(Reg::Rbp, OFF_PENDING_Q, Reg::Rax);

            a.bind(lbl_done);
            a.lea_mem(Reg::Rax, Reg::R13, cycle_idx + 7);
            a.mov_mr64(Reg::Rbp, OFF_FDIV_READY_AT, Reg::Rax);
        }
        LowerOp::Rsqrt { fs, fsf, ft, ftf } => {
            emit_load_vf_lane_u32(a, Reg::Rax, fs, fsf.index(), saved_vf, alloc, dirty_vf, vfc);
            emit_load_vf_lane_u32(a, Reg::Rdx, ft, ftf.index(), saved_vf, alloc, dirty_vf, vfc);
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.and_ri32(Reg::Rcx, 0x8000_0000);
            emit_fdiv_clear_flags(a);
            emit_fdiv_root_flags(a, Reg::Rdx);
            a.and_ri32(Reg::Rdx, 0x7FFF_FFFF);

            let lbl_den_nz = a.new_label();
            let lbl_num_nz = a.new_label();
            let lbl_done = a.new_label();
            a.test_ri32(Reg::Rdx, 0x7F80_0000);
            a.jcc(Cc::Ne, lbl_den_nz);
            emit_fdiv_by_zero_flags(a, Reg::Rax);
            a.mov_rr32(Reg::Rax, Reg::Rcx);
            a.or_ri32(Reg::Rax, 0x7FFF_FFFF);
            a.mov_mr32(Reg::Rbp, OFF_PENDING_Q, Reg::Rax);
            a.jmp(lbl_done);

            a.bind(lbl_den_nz);
            a.or_mr32(Reg::Rbp, OFF_PENDING_FDIV_FLAGS, Reg::Rsi);
            a.test_ri32(Reg::Rax, 0x7F80_0000);
            a.jcc(Cc::Ne, lbl_num_nz);
            a.mov_mr32(Reg::Rbp, OFF_PENDING_Q, Reg::Rcx);
            a.jmp(lbl_done);

            a.bind(lbl_num_nz);
            if fast_math {
                a.movd_xr32(Xmm::Xmm0, Reg::Rax);
                a.movd_xr32(Xmm::Xmm1, Reg::Rdx);
                a.sqrtss_xx(Xmm::Xmm1, Xmm::Xmm1);
                a.divss_xx(Xmm::Xmm0, Xmm::Xmm1);
                if a.avx2 {
                    a.v_xxm(V::Min, Xmm::Xmm0, Xmm::Xmm0, Reg::Rbp, OFF_IEEE_MAX);
                    a.v_xxm(V::Max, Xmm::Xmm0, Xmm::Xmm0, Reg::Rbp, OFF_IEEE_MIN);
                }
                a.movd_r32x(Reg::Rax, Xmm::Xmm0);
            } else {
                // The root is not rounded to a PS2 float before the division, so this is one for
                // the helper.
                let (lbl_cold, lbl_back) = (a.new_label(), a.new_label());
                a.jmp(lbl_cold);
                colds.push(ColdFloat {
                    entry: lbl_cold,
                    back: lbl_back,
                    op: FloatOp::Rsqrt,
                    regs: FloatRegs::Fdiv,
                });
                a.movd_xr32(Xmm::Xmm0, Reg::Rax);
                a.movd_xr32(Xmm::Xmm1, Reg::Rdx);
                a.sqrtss_xx(Xmm::Xmm1, Xmm::Xmm1);
                a.divss_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                a.bind(lbl_back);
            }
            a.mov_mr32(Reg::Rbp, OFF_PENDING_Q, Reg::Rax);

            a.bind(lbl_done);
            a.lea_mem(Reg::Rax, Reg::R13, cycle_idx + 13);
            a.mov_mr64(Reg::Rbp, OFF_FDIV_READY_AT, Reg::Rax);
        }
        LowerOp::Iadd { id, is, it } => {
            if (id & 0x0F) != 0 {
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                let rt = emit_read_vi(a, Reg::Rdx, it, alloc);
                a.add_rr32(Reg::Rax, rt);
                emit_write_vi(a, id, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Isub { id, is, it } => {
            if (id & 0x0F) != 0 {
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                let rt = emit_read_vi(a, Reg::Rdx, it, alloc);
                a.sub_rr32(Reg::Rax, rt);
                emit_write_vi(a, id, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Iaddi { it, is, imm } => {
            if (it & 0x0F) != 0 {
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                if imm != 0 {
                    a.add_ri32(Reg::Rax, i32::from(imm));
                }
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Iaddiu { it, is, imm } => {
            if (it & 0x0F) != 0 {
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                let v = i32::from(imm & 0x7FFF);
                if v != 0 {
                    a.add_ri32(Reg::Rax, v);
                }
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Isubiu { it, is, imm } => {
            if (it & 0x0F) != 0 {
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                let v = i32::from(imm & 0x7FFF);
                if v != 0 {
                    a.sub_ri32(Reg::Rax, v);
                }
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Iand { id, is, it } => {
            if (id & 0x0F) != 0 {
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                let rt = emit_read_vi(a, Reg::Rdx, it, alloc);
                a.and_rr32(Reg::Rax, rt);
                emit_write_vi(a, id, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Ior { id, is, it } => {
            if (id & 0x0F) != 0 {
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                let rt = emit_read_vi(a, Reg::Rdx, it, alloc);
                a.or_rr32(Reg::Rax, rt);
                emit_write_vi(a, id, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Move { dest, ft, fs } => {
            if (ft & 0x1F) != 0 {
                let from = emit_read_vf_lower(a, fs, saved_vf, alloc, vfc);
                if from != Xmm::Xmm0 && !a.avx2 {
                    a.movaps_xx(Xmm::Xmm0, from);
                    emit_write_vf(a, ft, dest, Xmm::Xmm0, alloc, dirty_vf, vfc);
                } else {
                    emit_write_vf(a, ft, dest, from, alloc, dirty_vf, vfc);
                }
            }
        }
        LowerOp::Mr32 { dest, ft, fs } => {
            if (ft & 0x1F) != 0 {
                let from = emit_read_vf_lower(a, fs, saved_vf, alloc, vfc);
                if from != Xmm::Xmm0 {
                    a.movaps_xx(Xmm::Xmm0, from);
                }
                a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0x39); // [y, z, w, x]
                emit_write_vf(a, ft, dest, Xmm::Xmm0, alloc, dirty_vf, vfc);
            }
        }
        LowerOp::Lq { dest, ft, is, offset } => {
            if (ft & 0x1F) != 0 {
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                if offset != 0 {
                    a.add_ri32(Reg::Rax, i32::from(offset));
                }
                a.and_ri32(Reg::Rax, data_qw_mask);
                a.shl_ri32(Reg::Rax, 4);
                emit_lq(a, ft, dest, alloc, dirty_vf, vfc);
            }
        }
        LowerOp::Sq { dest, fs, it, offset } => {
            emit_read_vi_into(a, Reg::Rax, it, alloc);
            if offset != 0 {
                a.add_ri32(Reg::Rax, i32::from(offset));
            }
            a.and_ri32(Reg::Rax, data_qw_mask);
            a.shl_ri32(Reg::Rax, 4);
            let from = emit_read_vf_lower(a, fs, saved_vf, alloc, vfc);
            emit_sq(a, dest, from);
        }
        LowerOp::Lqi { dest, ft, is } => {
            emit_read_vi_into(a, Reg::Rax, is, alloc);
            if (is & 0x0F) != 0 {
                a.mov_rr32(Reg::Rdx, Reg::Rax);
                a.add_ri32(Reg::Rdx, 1);
                emit_write_vi(a, is, Reg::Rdx, alloc, dirty_vi);
            }
            if (ft & 0x1F) != 0 {
                a.and_ri32(Reg::Rax, data_qw_mask);
                a.shl_ri32(Reg::Rax, 4);
                emit_lq(a, ft, dest, alloc, dirty_vf, vfc);
            }
        }
        LowerOp::Sqi { dest, fs, it } => {
            emit_read_vi_into(a, Reg::Rax, it, alloc);
            if (it & 0x0F) != 0 {
                a.mov_rr32(Reg::Rdx, Reg::Rax);
                a.add_ri32(Reg::Rdx, 1);
                emit_write_vi(a, it, Reg::Rdx, alloc, dirty_vi);
            }
            a.and_ri32(Reg::Rax, data_qw_mask);
            a.shl_ri32(Reg::Rax, 4);
            let from = emit_read_vf_lower(a, fs, saved_vf, alloc, vfc);
            emit_sq(a, dest, from);
        }
        LowerOp::Lqd { dest, ft, is } => {
            emit_read_vi_into(a, Reg::Rax, is, alloc);
            a.sub_ri32(Reg::Rax, 1);
            if (is & 0x0F) != 0 {
                emit_write_vi(a, is, Reg::Rax, alloc, dirty_vi);
            }
            if (ft & 0x1F) != 0 {
                a.and_ri32(Reg::Rax, data_qw_mask);
                a.shl_ri32(Reg::Rax, 4);
                emit_lq(a, ft, dest, alloc, dirty_vf, vfc);
            }
        }
        LowerOp::Sqd { dest, fs, it } => {
            emit_read_vi_into(a, Reg::Rax, it, alloc);
            a.sub_ri32(Reg::Rax, 1);
            if (it & 0x0F) != 0 {
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
            a.and_ri32(Reg::Rax, data_qw_mask);
            a.shl_ri32(Reg::Rax, 4);
            let from = emit_read_vf_lower(a, fs, saved_vf, alloc, vfc);
            emit_sq(a, dest, from);
        }
        LowerOp::Mtir { it, fs, fsf } => {
            if (it & 0x0F) != 0 {
                let r = fs & 0x1F;
                if saved_vf == Some(r) {
                    a.movzx_rm16(Reg::Rax, Reg::Rbp, OFF_SNAP_VF + (fsf.index() as i32) * 4);
                } else {
                    emit_flush_vf_reg(a, r, alloc, dirty_vf, vfc);
                    a.movzx_rm16(Reg::Rax, Reg::Rbx, vf_off(r) + (fsf.index() as i32) * 4);
                }
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Mfir { dest, ft, is } => {
            if (ft & 0x1F) != 0 {
                emit_read_vi_sext32(a, Reg::Rax, is, alloc);
                a.movd_xr32(Xmm::Xmm0, Reg::Rax);
                a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0x00);
                emit_write_vf(a, ft, dest, Xmm::Xmm0, alloc, dirty_vf, vfc);
            }
        }
        LowerOp::Ilw { dest, it, is, offset } => {
            if (it & 0x0F) != 0 {
                let lane = first_mask_lane(dest);
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                if offset != 0 {
                    a.add_ri32(Reg::Rax, i32::from(offset));
                }
                a.and_ri32(Reg::Rax, data_qw_mask);
                a.shl_ri32(Reg::Rax, 4);
                a.movzx_rm16_sib(Reg::Rdx, Reg::R15, Reg::Rax, 0, (lane as i32) * 4);
                emit_write_vi(a, it, Reg::Rdx, alloc, dirty_vi);
            }
        }
        LowerOp::Ilwr { dest, it, is } => {
            if (it & 0x0F) != 0 {
                let lane = first_mask_lane(dest);
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                a.and_ri32(Reg::Rax, data_qw_mask);
                a.shl_ri32(Reg::Rax, 4);
                a.movzx_rm16_sib(Reg::Rdx, Reg::R15, Reg::Rax, 0, (lane as i32) * 4);
                emit_write_vi(a, it, Reg::Rdx, alloc, dirty_vi);
            }
        }
        LowerOp::Isw { dest, it, is, offset } => {
            emit_read_vi_into(a, Reg::Rax, is, alloc);
            if offset != 0 {
                a.add_ri32(Reg::Rax, i32::from(offset));
            }
            a.and_ri32(Reg::Rax, data_qw_mask);
            a.shl_ri32(Reg::Rax, 4);
            let rt = emit_read_vi(a, Reg::Rdx, it, alloc);
            for lane in 0..4 {
                if dest.lane(lane) {
                    a.mov_mr32_sib(Reg::R15, Reg::Rax, 0, (lane as i32) * 4, rt);
                }
            }
        }
        LowerOp::Iswr { dest, it, is } => {
            emit_read_vi_into(a, Reg::Rax, is, alloc);
            a.and_ri32(Reg::Rax, data_qw_mask);
            a.shl_ri32(Reg::Rax, 4);
            let rt = emit_read_vi(a, Reg::Rdx, it, alloc);
            for lane in 0..4 {
                if dest.lane(lane) {
                    a.mov_mr32_sib(Reg::R15, Reg::Rax, 0, (lane as i32) * 4, rt);
                }
            }
        }
        LowerOp::Fcset { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.mov_mi32(Reg::Rbp, OFF_CLIP_FLAGS, imm24 & 0x00FF_FFFF);
        }
        LowerOp::Fcget { it } => {
            emit_commit_clip(a, cycle_idx);
            if (it & 0x0F) != 0 {
                a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_FLAGS);
                a.and_ri32(Reg::Rax, 0x0FFF);
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Fcand { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_FLAGS);
            a.test_ri32(Reg::Rax, imm24 & 0x00FF_FFFF);
            a.setcc(Cc::Ne, Reg::Rax);
            a.movzx_rr8_32(Reg::Rax, Reg::Rax);
            emit_write_vi(a, 1, Reg::Rax, alloc, dirty_vi);
        }
        LowerOp::Fcor { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_FLAGS);
            a.or_ri32(Reg::Rax, imm24 & 0x00FF_FFFF);
            a.and_ri32(Reg::Rax, 0x00FF_FFFF);
            a.cmp_ri32(Reg::Rax, 0x00FF_FFFF);
            a.setcc(Cc::E, Reg::Rax);
            a.movzx_rr8_32(Reg::Rax, Reg::Rax);
            emit_write_vi(a, 1, Reg::Rax, alloc, dirty_vi);
        }
        LowerOp::Fceq { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_FLAGS);
            a.and_ri32(Reg::Rax, 0x00FF_FFFF);
            a.cmp_ri32(Reg::Rax, (imm24 & 0x00FF_FFFF) as i32);
            a.setcc(Cc::E, Reg::Rax);
            a.movzx_rr8_32(Reg::Rax, Reg::Rax);
            emit_write_vi(a, 1, Reg::Rax, alloc, dirty_vi);
        }
        LowerOp::Fmand { it, is } => {
            emit_commit_mac(a, cycle_idx, commit_status);
            if (it & 0x0F) != 0 {
                if (is & 0x0F) == 0 {
                    a.xor_rr32(Reg::Rax, Reg::Rax);
                } else {
                    emit_read_vi_into(a, Reg::Rax, is, alloc);
                    a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_MAC_FLAGS);
                    a.and_rr32(Reg::Rax, Reg::Rdx);
                }
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Fmeq { it, is } => {
            emit_commit_mac(a, cycle_idx, commit_status);
            if (it & 0x0F) != 0 {
                emit_read_vi_into(a, Reg::Rax, is, alloc);
                a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_MAC_FLAGS);
                a.and_ri32(Reg::Rdx, 0xFFFF);
                a.cmp_rr32(Reg::Rax, Reg::Rdx);
                a.setcc(Cc::E, Reg::Rax);
                a.movzx_rr8_32(Reg::Rax, Reg::Rax);
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Fmor { it, is } => {
            emit_commit_mac(a, cycle_idx, commit_status);
            if (it & 0x0F) != 0 {
                a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_MAC_FLAGS);
                if (is & 0x0F) != 0 {
                    let rs = emit_read_vi(a, Reg::Rdx, is, alloc);
                    a.or_rr32(Reg::Rax, rs);
                }
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Fsset { imm12 } => {
            if commit_status {
                let sticky = u32::from(imm12 & 0x0FC0);
                if same_cycle_fmac {
                    a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_MAC_P_VAL);
                    a.or_ri32(Reg::Rax, MAC_ENTRY_FSSET | (sticky << 16));
                    a.mov_mr32(Reg::Rbp, OFF_MAC_P_VAL, Reg::Rax);
                } else {
                    a.mov_ri32(Reg::Rcx, MAC_ENTRY_FSSET | MAC_ENTRY_NO_MAC | (sticky << 16));
                    emit_push_mac_entry_rcx(a, cycle_idx, true);
                }
            }
        }
        LowerOp::Fsand { it, imm12 }
        | LowerOp::Fsor { it, imm12 }
        | LowerOp::Fseq { it, imm12 } => {
            emit_commit_mac(a, cycle_idx, commit_status);
            emit_fdiv_check_commit(a, cycle_idx, false);
            if (it & 0x0F) != 0 {
                a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_STATUS_FLAGS);
                a.and_ri32(Reg::Rax, !FDIV_FLAGS & 0x0FFF);
                a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_Q + 4);
                a.and_ri32(Reg::Rdx, FDIV_FLAGS);
                a.or_rr32(Reg::Rax, Reg::Rdx);
                let mask = u32::from(imm12 & 0x0FFF);
                match op {
                    LowerOp::Fsand { .. } => a.and_ri32(Reg::Rax, mask),
                    LowerOp::Fsor { .. } => a.or_ri32(Reg::Rax, mask),
                    LowerOp::Fseq { .. } => {
                        a.cmp_ri32(Reg::Rax, mask as i32);
                        a.setcc(Cc::E, Reg::Rax);
                        a.movzx_rr8_32(Reg::Rax, Reg::Rax);
                    }
                    _ => unreachable!(),
                }
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Xitop { it } => {
            if (it & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::Rbp, OFF_VIF_ITOP);
                a.and_ri32(Reg::Rax, 0x03FF);
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::Xtop { it } => {
            if is_vu1 && (it & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::Rbp, OFF_VIF_TOP);
                a.and_ri32(Reg::Rax, 0x03FF);
                emit_write_vi(a, it, Reg::Rax, alloc, dirty_vi);
            }
        }
        LowerOp::WaitP => {
            // EFU stall/fast-forward already handled by `emit_efu_pair_guard`.
        }
        LowerOp::Mfp { dest, ft } => {
            emit_efu_check_commit(a, cycle_idx);
            if (ft & 0x1F) != 0 {
                a.movss_xm(Xmm::Xmm0, Reg::Rbp, OFF_P_REG);
                a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0x00);
                emit_write_vf(a, ft, dest, Xmm::Xmm0, alloc, dirty_vf, vfc);
            }
        }
        LowerOp::Efu { op, fs, fsf } => {
            if fast_math
                && matches!(
                    op,
                    EfuOp::Ercpr
                        | EfuOp::Esqrt
                        | EfuOp::Ersqrt
                        | EfuOp::Esadd
                        | EfuOp::Ersadd
                        | EfuOp::Eleng
                        | EfuOp::Erleng
                        | EfuOp::Esum
                )
            {
                let clamp_max = |a: &mut Asm, xmm: Xmm, scratch: Xmm| {
                    if a.avx2 {
                        a.v_xxm(V::Min, xmm, xmm, Reg::Rbp, OFF_IEEE_MAX);
                    } else {
                        a.movups_xm(scratch, Reg::Rbp, OFF_IEEE_MAX);
                        a.minps_xx(xmm, scratch);
                    }
                };
                let clamp_both = |a: &mut Asm, xmm: Xmm, scratch: Xmm| {
                    clamp_max(a, xmm, scratch);
                    if a.avx2 {
                        a.v_xxm(V::Max, xmm, xmm, Reg::Rbp, OFF_IEEE_MIN);
                    } else {
                        a.movups_xm(scratch, Reg::Rbp, OFF_IEEE_MIN);
                        a.maxps_xx(xmm, scratch);
                    }
                };
                match op {
                    EfuOp::Ercpr => {
                        emit_load_vf_lane_u32(
                            a,
                            Reg::Rax,
                            fs,
                            fsf.index(),
                            saved_vf,
                            alloc,
                            dirty_vf,
                            vfc,
                        );
                        let lbl_nz = a.new_label();
                        let lbl_fin = a.new_label();
                        let lbl_done = a.new_label();
                        a.test_ri32(Reg::Rax, 0x7F80_0000);
                        a.jcc(Cc::Ne, lbl_nz);
                        // Zero input: return finite `±FLT_MAX` (never IEEE NaN) in fast-math.
                        a.and_ri32(Reg::Rax, 0x8000_0000);
                        a.or_ri32(Reg::Rax, 0x7F7F_FFFF);
                        a.jmp(lbl_done);
                        a.bind(lbl_nz);
                        // PS2 `exp == 0xFF` (`±3.4e38..±6.8e38`, IEEE Inf/NaN): reciprocal
                        // underflows to signed zero (`±0.0`) under FTZ rather than NaN.
                        a.mov_rr32(Reg::Rdx, Reg::Rax);
                        a.and_ri32(Reg::Rdx, 0x7F80_0000);
                        a.cmp_ri32(Reg::Rdx, 0x7F80_0000);
                        a.jcc(Cc::Ne, lbl_fin);
                        a.and_ri32(Reg::Rax, 0x8000_0000);
                        a.jmp(lbl_done);
                        a.bind(lbl_fin);
                        a.mov_ri32(Reg::Rdx, ONE);
                        a.movd_xr32(Xmm::Xmm0, Reg::Rdx);
                        a.movd_xr32(Xmm::Xmm1, Reg::Rax);
                        a.divss_xx(Xmm::Xmm0, Xmm::Xmm1);
                        clamp_both(a, Xmm::Xmm0, Xmm::Xmm1);
                        a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                        a.bind(lbl_done);
                        a.mov_mr32(Reg::Rbp, OFF_PENDING_P, Reg::Rax);
                    }
                    EfuOp::Esqrt => {
                        emit_load_vf_lane_u32(
                            a,
                            Reg::Rax,
                            fs,
                            fsf.index(),
                            saved_vf,
                            alloc,
                            dirty_vf,
                            vfc,
                        );
                        a.and_ri32(Reg::Rax, 0x7FFF_FFFF);
                        let lbl_nz = a.new_label();
                        let lbl_fin = a.new_label();
                        let lbl_done = a.new_label();
                        a.test_ri32(Reg::Rax, 0x7F80_0000);
                        a.jcc(Cc::Ne, lbl_nz);
                        a.xor_rr32(Reg::Rax, Reg::Rax);
                        a.jmp(lbl_done);
                        a.bind(lbl_nz);
                        a.cmp_ri32(Reg::Rax, 0x7F80_0000);
                        a.jcc(Cc::B, lbl_fin);
                        a.mov_ri32(Reg::Rax, 0x7F7F_FFFF);
                        a.bind(lbl_fin);
                        a.movd_xr32(Xmm::Xmm0, Reg::Rax);
                        a.sqrtss_xx(Xmm::Xmm0, Xmm::Xmm0);
                        clamp_max(a, Xmm::Xmm0, Xmm::Xmm1);
                        a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                        a.bind(lbl_done);
                        a.mov_mr32(Reg::Rbp, OFF_PENDING_P, Reg::Rax);
                    }
                    EfuOp::Ersqrt => {
                        emit_load_vf_lane_u32(
                            a,
                            Reg::Rax,
                            fs,
                            fsf.index(),
                            saved_vf,
                            alloc,
                            dirty_vf,
                            vfc,
                        );
                        a.and_ri32(Reg::Rax, 0x7FFF_FFFF);
                        let lbl_nz = a.new_label();
                        let lbl_fin = a.new_label();
                        let lbl_done = a.new_label();
                        a.test_ri32(Reg::Rax, 0x7F80_0000);
                        a.jcc(Cc::Ne, lbl_nz);
                        a.mov_ri32(Reg::Rax, 0x7F7F_FFFF);
                        a.jmp(lbl_done);
                        a.bind(lbl_nz);
                        a.cmp_ri32(Reg::Rax, 0x7F80_0000);
                        a.jcc(Cc::B, lbl_fin);
                        a.mov_ri32(Reg::Rax, 0x7F7F_FFFF);
                        a.bind(lbl_fin);
                        a.movd_xr32(Xmm::Xmm1, Reg::Rax);
                        a.sqrtss_xx(Xmm::Xmm1, Xmm::Xmm1);
                        a.mov_ri32(Reg::Rdx, ONE);
                        a.movd_xr32(Xmm::Xmm0, Reg::Rdx);
                        a.divss_xx(Xmm::Xmm0, Xmm::Xmm1);
                        clamp_max(a, Xmm::Xmm0, Xmm::Xmm1);
                        a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                        a.bind(lbl_done);
                        a.mov_mr32(Reg::Rbp, OFF_PENDING_P, Reg::Rax);
                    }
                    EfuOp::Esadd | EfuOp::Ersadd | EfuOp::Eleng | EfuOp::Erleng => {
                        let src = emit_read_vf_lower(a, fs, saved_vf, alloc, vfc);
                        if src != Xmm::Xmm0 {
                            a.movaps_xx(Xmm::Xmm0, src);
                        }
                        a.mulps_xx(Xmm::Xmm0, Xmm::Xmm0); // [x^2, y^2, z^2, w^2]
                        a.movaps_xx(Xmm::Xmm1, Xmm::Xmm0);
                        a.movaps_xx(Xmm::Xmm2, Xmm::Xmm0);
                        a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0x55); // y^2
                        a.addps_xx(Xmm::Xmm0, Xmm::Xmm1); // x^2 + y^2
                        a.shufps_xxi(Xmm::Xmm2, Xmm::Xmm2, 0xAA); // z^2
                        a.addps_xx(Xmm::Xmm0, Xmm::Xmm2); // x^2 + y^2 + z^2
                        clamp_max(a, Xmm::Xmm0, Xmm::Xmm1);
                        match op {
                            EfuOp::Esadd => {
                                a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                                a.mov_mr32(Reg::Rbp, OFF_PENDING_P, Reg::Rax);
                            }
                            EfuOp::Eleng => {
                                a.sqrtss_xx(Xmm::Xmm0, Xmm::Xmm0);
                                a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                                a.mov_mr32(Reg::Rbp, OFF_PENDING_P, Reg::Rax);
                            }
                            EfuOp::Ersadd | EfuOp::Erleng => {
                                a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                                let lbl_nz = a.new_label();
                                let lbl_done = a.new_label();
                                a.test_ri32(Reg::Rax, 0x7F80_0000);
                                a.jcc(Cc::Ne, lbl_nz);
                                a.mov_ri32(Reg::Rax, 0x7F7F_FFFF);
                                a.jmp(lbl_done);
                                a.bind(lbl_nz);
                                if matches!(op, EfuOp::Erleng) {
                                    a.sqrtss_xx(Xmm::Xmm0, Xmm::Xmm0);
                                }
                                a.movaps_xx(Xmm::Xmm1, Xmm::Xmm0);
                                a.mov_ri32(Reg::Rdx, ONE);
                                a.movd_xr32(Xmm::Xmm0, Reg::Rdx);
                                a.divss_xx(Xmm::Xmm0, Xmm::Xmm1);
                                clamp_max(a, Xmm::Xmm0, Xmm::Xmm1);
                                a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                                a.bind(lbl_done);
                                a.mov_mr32(Reg::Rbp, OFF_PENDING_P, Reg::Rax);
                            }
                            _ => unreachable!(),
                        }
                    }
                    EfuOp::Esum => {
                        let src = emit_read_vf_lower(a, fs, saved_vf, alloc, vfc);
                        if src != Xmm::Xmm0 {
                            a.movaps_xx(Xmm::Xmm0, src);
                        }
                        a.movaps_xx(Xmm::Xmm2, Xmm::Xmm0);
                        a.movaps_xx(Xmm::Xmm1, Xmm::Xmm2);
                        a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0x55);
                        a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
                        a.movaps_xx(Xmm::Xmm1, Xmm::Xmm2);
                        a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0xAA);
                        a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
                        a.shufps_xxi(Xmm::Xmm2, Xmm::Xmm2, 0xFF);
                        a.addps_xx(Xmm::Xmm0, Xmm::Xmm2);
                        clamp_both(a, Xmm::Xmm0, Xmm::Xmm1);
                        a.movd_r32x(Reg::Rax, Xmm::Xmm0);
                        a.mov_mr32(Reg::Rbp, OFF_PENDING_P, Reg::Rax);
                    }
                    _ => unreachable!(),
                }
                a.lea_mem(Reg::Rcx, Reg::R13, cycle_idx + i32::from(op.latency()));
                a.mov_mr64(Reg::Rbp, OFF_EFU_READY_AT, Reg::Rcx);
            } else {
                // Flush all dirty dynamic VF slots before calling `jit_efu_helper`, which
                // reads `vf[fs]` from memory and clobbers caller-saved XMMs.
                vfc.flush_and_clear(a);
                // Save live `Xmm11` (`acc`) and optional step-checked `R8` before calling
                // `jit_efu_helper(src_vf_ptr, op_tag, fsf)` (`Rsp % 16 == 0`).
                a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_ACC_PTR);
                a.movups_mx(Reg::Rax, 0, Xmm::Xmm11);
                if step_checked {
                    a.mov_mr64(Reg::Rbp, OFF_SAVED_R8, Reg::R8);
                }
                let r = fs & 0x1F;
                if saved_vf == Some(r) {
                    a.lea_mem(ABI_ARG0, Reg::Rbp, OFF_SNAP_VF);
                } else {
                    a.lea_mem(ABI_ARG0, Reg::Rbx, vf_off(r));
                }
                a.mov_ri32(ABI_ARG1, efu_op_tag(op));
                a.mov_ri32(ABI_ARG2, fsf.index() as u32);
                a.call_mem(Reg::Rbp, OFF_EFU_HELPER);
                a.mov_mr32(Reg::Rbp, OFF_PENDING_P, Reg::Rax);
                // Restore pinned XMM constants, live `acc` (`Xmm11`), and optional `R8`.
                a.movups_xm(Xmm::Xmm8, Reg::Rbp, OFF_ABS_MASK);
                emit_load_exp_constants(a);
                a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_ACC_PTR);
                a.movups_xm(Xmm::Xmm11, Reg::Rax, 0);
                if step_checked {
                    a.mov_rm64(Reg::R8, Reg::Rbp, OFF_SAVED_R8);
                }
                a.lea_mem(Reg::Rcx, Reg::R13, cycle_idx + i32::from(op.latency()));
                a.mov_mr64(Reg::Rbp, OFF_EFU_READY_AT, Reg::Rcx);
            }
        }
        LowerOp::XgKick { is } => {
            let r = is & 0x0F;
            if r == 0 {
                a.xor_rr32(ABI_ARG1, ABI_ARG1);
            } else {
                emit_read_vi_into(a, ABI_ARG1, r, alloc);
                a.and_ri32(ABI_ARG1, 0x03FF);
                a.shl_ri32(ABI_ARG1, 4);
            }
            a.call_mem(Reg::Rbp, OFF_XGKICK_THUNK);
        }
        _ => unreachable!("non-inlineable lower op"),
    }
}

/// Commits `pending_p -> p_reg` if `efu_ready_at <= r13 + cycle_idx`.
fn emit_efu_check_commit(a: &mut Asm, cycle_idx: i32) {
    let lbl_done = a.new_label();
    a.lea_mem(Reg::Rax, Reg::R13, cycle_idx);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_EFU_READY_AT);
    a.cmp_rr64(Reg::Rax, Reg::Rdx);
    a.jcc(Cc::B, lbl_done);
    a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_PENDING_P);
    a.mov_mr32(Reg::Rbp, OFF_P_REG, Reg::Rcx);
    a.mov_mi32(Reg::Rbp, OFF_EFU_READY_AT, u32::MAX);
    a.mov_mi32(Reg::Rbp, OFF_EFU_READY_AT + 4, u32::MAX);
    a.bind(lbl_done);
}

/// Guards VU1 `WAITP` and `EFU` ops: stalls while `cycles_left > 1`
/// (`r13 + cycle_idx < efu_ready_at - 1`), and when `is_efu == true` commits any
/// completing writeback (`cycles_left <= 1`) into `ctx.p_reg` before starting
/// the new EFU operation.
#[allow(clippy::too_many_arguments)]
fn emit_efu_pair_guard(
    a: &mut Asm,
    cur_pc: u16,
    cycle_idx: i32,
    remaining_cycles: i32,
    step_checked: bool,
    delay_fallthrough: Option<u16>,
    is_efu: bool,
    dirty_vf: u32,
    dirty_vi: u16,
    vf_snap: VfSnap,
    stall_limit_exits: &mut Vec<LimitExitEntry>,
    fdiv_near_limit_exits: &mut Vec<FdivNearLimitExitEntry>,
) {
    let lbl_ok = a.new_label();
    let lbl_ready = a.new_label();
    let lbl_stall_limit = a.new_label();
    stall_limit_exits.push((
        lbl_stall_limit,
        cur_pc,
        cycle_idx as usize,
        delay_fallthrough,
        dirty_vf,
        dirty_vi,
        vf_snap,
    ));
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_EFU_READY_AT);
    // If efu_ready_at == u64::MAX (idle), rdx + 1 == 0.
    a.lea_mem(Reg::Rcx, Reg::Rdx, 1);
    a.xor_rr32(Reg::Rax, Reg::Rax);
    a.cmp_rr64(Reg::Rcx, Reg::Rax);
    a.jcc(Cc::E, lbl_ok);
    // `rdx = stall_until = efu_ready_at - 1` (writeback stage does not stall).
    a.sub_ri64(Reg::Rdx, 1);
    // If `r13 + cycle_idx >= stall_until`, no stall needed.
    a.lea_mem(Reg::Rax, Reg::R13, cycle_idx);
    a.cmp_rr64(Reg::Rax, Reg::Rdx);
    a.jcc(Cc::Ae, lbl_ready);
    // Still stalling: if `stall_until >= r14`, fast-forward to `r14` and exit EXIT_LIMIT.
    a.cmp_rr64(Reg::Rdx, Reg::R14);
    a.jcc(Cc::Ae, lbl_stall_limit);
    if !step_checked {
        let lbl_efu_near = a.new_label();
        fdiv_near_limit_exits.push((
            lbl_efu_near,
            cur_pc,
            cycle_idx as usize,
            delay_fallthrough,
            false,
            dirty_vf,
            dirty_vi,
            vf_snap,
        ));
        a.lea_mem(Reg::Rax, Reg::Rdx, remaining_cycles);
        a.cmp_rr64(Reg::Rax, Reg::R14);
        a.jcc(Cc::A, lbl_efu_near);
    } else {
        a.mov_rr64(Reg::R8, Reg::R14);
        a.sub_rr64(Reg::R8, Reg::Rdx);
    }
    // Fast-forward `r13 = stall_until - cycle_idx` so `r13 + cycle_idx == efu_ready_at - 1`.
    a.mov_rr64(Reg::R13, Reg::Rdx);
    if cycle_idx != 0 {
        a.sub_ri64(Reg::R13, cycle_idx);
    }
    a.bind(lbl_ready);
    if is_efu {
        a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_PENDING_P);
        a.mov_mr32(Reg::Rbp, OFF_P_REG, Reg::Rcx);
    }
    a.bind(lbl_ok);
}

/// Guards starting a new FDIV op (`DIV`/`SQRT`/`RSQRT`): commits any completed
/// FDIV or exits to interpreter if a previous FDIV is still in flight.
#[allow(clippy::too_many_arguments)]
fn emit_fdiv_pair_guard(
    a: &mut Asm,
    cur_pc: u16,
    cycle_idx: i32,
    remaining_cycles: i32,
    step_checked: bool,
    delay_fallthrough: Option<u16>,
    clear_ready_at: bool,
    commit_status: bool,
    dirty_vf: u32,
    dirty_vi: u16,
    vf_snap: VfSnap,
    stall_limit_exits: &mut Vec<LimitExitEntry>,
    fdiv_near_limit_exits: &mut Vec<FdivNearLimitExitEntry>,
) {
    let lbl_ok = a.new_label();
    let lbl_commit = a.new_label();
    let lbl_stall_limit = a.new_label();
    stall_limit_exits.push((
        lbl_stall_limit,
        cur_pc,
        cycle_idx as usize,
        delay_fallthrough,
        dirty_vf,
        dirty_vi,
        vf_snap,
    ));
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_FDIV_READY_AT);
    // If fdiv_ready_at == u64::MAX (idle), rdx + 1 == 0 (64-bit).
    a.lea_mem(Reg::Rcx, Reg::Rdx, 1);
    a.xor_rr32(Reg::Rax, Reg::Rax);
    a.cmp_rr64(Reg::Rcx, Reg::Rax);
    a.jcc(Cc::E, lbl_ok);
    // If `r13 + cycle_idx >= rdx`, already ready -> commit without advancing.
    a.lea_mem(Reg::Rax, Reg::R13, cycle_idx);
    a.cmp_rr64(Reg::Rax, Reg::Rdx);
    a.jcc(Cc::Ae, lbl_commit);
    // Still in flight: if `rdx >= r14`, fast-forward to `r14` and exit with EXIT_LIMIT.
    a.cmp_rr64(Reg::Rdx, Reg::R14);
    a.jcc(Cc::Ae, lbl_stall_limit);
    if !step_checked {
        // If fast-forwarding to `rdx` would leave fewer than `remaining_cycles`
        // before `r14`, jump straight into `short_dispatch[cur_pc >> 3]` with
        // `R13 = rdx` so the rest of this block never overshoots `r14`.
        let lbl_fdiv_near = a.new_label();
        fdiv_near_limit_exits.push((
            lbl_fdiv_near,
            cur_pc,
            cycle_idx as usize,
            delay_fallthrough,
            true,
            dirty_vf,
            dirty_vi,
            vf_snap,
        ));
        a.lea_mem(Reg::Rax, Reg::Rdx, remaining_cycles);
        a.cmp_rr64(Reg::Rax, Reg::R14);
        a.jcc(Cc::A, lbl_fdiv_near);
    } else {
        // Refresh step-checked budget `R8 = R14 - rdx` (`>= 1` since `rdx < r14`).
        a.mov_rr64(Reg::R8, Reg::R14);
        a.sub_rr64(Reg::R8, Reg::Rdx);
    }
    // Fast-forward `r13 = rdx - cycle_idx` so `r13 + cycle_idx == fdiv_ready_at`.
    a.mov_rr64(Reg::R13, Reg::Rdx);
    if cycle_idx != 0 {
        a.sub_ri64(Reg::R13, cycle_idx);
    }
    a.bind(lbl_commit);
    if commit_status {
        emit_commit_mac(a, cycle_idx, true);
    }
    emit_fdiv_end(a);
    if clear_ready_at {
        a.mov_mi32(Reg::Rbp, OFF_FDIV_READY_AT, u32::MAX);
        a.mov_mi32(Reg::Rbp, OFF_FDIV_READY_AT + 4, u32::MAX);
    }
    a.bind(lbl_ok);
}

fn emit_branch_target(
    a: &mut Asm,
    br: LowerOp,
    br_pc: u16,
    code_mask: u16,
    hazard: BranchViHazard,
    alloc: &VuBlockAlloc,
    dirty_vi: &mut u16,
) {
    let pc_after = br_pc.wrapping_add(8) & code_mask;
    let fallthrough = pc_after.wrapping_add(8) & code_mask;
    let rel_target = |offset: i16| -> u32 {
        u32::from(pc_after.wrapping_add(offset.wrapping_mul(8) as u16) & code_mask)
    };

    let emit_cmp_two_vi = |a: &mut Asm, is: u8, it: u8, cc: Cc, offset: i16| {
        let is_r = is & 0x0F;
        let it_r = it & 0x0F;
        match hazard {
            BranchViHazard::None => {
                a.mov_ri32(Reg::Rcx, u32::from(fallthrough));
                a.mov_ri32(Reg::Rsi, rel_target(offset));
                let rs = emit_read_vi(a, Reg::Rax, is_r, alloc);
                if it_r == 0 {
                    a.cmp_ri32(rs, 0);
                } else {
                    let rt = emit_read_vi(a, Reg::Rdx, it_r, alloc);
                    a.cmp_rr32(rs, rt);
                }
                a.cmovcc32(cc, Reg::Rcx, Reg::Rsi);
                a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rcx);
            }
            BranchViHazard::Static(haz_reg) => {
                a.mov_ri32(Reg::Rcx, u32::from(fallthrough));
                a.mov_ri32(Reg::Rsi, rel_target(offset));
                let rs = if is_r == haz_reg {
                    a.movzx_rm16(Reg::Rax, Reg::Rbp, OFF_VI_BRANCH_DELAY_VAL);
                    Reg::Rax
                } else {
                    emit_read_vi(a, Reg::Rax, is_r, alloc)
                };
                if it_r == 0 {
                    a.cmp_ri32(rs, 0);
                } else {
                    let rt = if it_r == haz_reg {
                        a.movzx_rm16(Reg::Rdx, Reg::Rbp, OFF_VI_BRANCH_DELAY_VAL);
                        Reg::Rdx
                    } else {
                        emit_read_vi(a, Reg::Rdx, it_r, alloc)
                    };
                    a.cmp_rr32(rs, rt);
                }
                a.cmovcc32(cc, Reg::Rcx, Reg::Rsi);
                a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rcx);
            }
            BranchViHazard::Dynamic(br_cycle_idx) => {
                emit_read_vi_into(a, Reg::Rax, is_r, alloc);
                if it_r != 0 {
                    emit_read_vi_into(a, Reg::Rdx, it_r, alloc);
                }
                if is_r != 0 || it_r != 0 {
                    let lbl_no_delay = a.new_label();
                    a.mov_rm64(Reg::Rsi, Reg::Rbp, OFF_VI_BRANCH_DELAY_AT);
                    if br_cycle_idx == 0 {
                        a.cmp_rr64(Reg::R13, Reg::Rsi);
                    } else {
                        a.lea_mem(Reg::Rcx, Reg::R13, br_cycle_idx);
                        a.cmp_rr64(Reg::Rcx, Reg::Rsi);
                    }
                    a.jcc(Cc::Ne, lbl_no_delay);
                    a.movzx_rm8(Reg::Rsi, Reg::Rbp, OFF_VI_BRANCH_DELAY_REG);
                    a.movzx_rm16(Reg::Rcx, Reg::Rbp, OFF_VI_BRANCH_DELAY_VAL);
                    if is_r != 0 {
                        a.cmp_ri32(Reg::Rsi, i32::from(is_r));
                        a.cmovcc32(Cc::E, Reg::Rax, Reg::Rcx);
                    }
                    if it_r != 0 {
                        a.cmp_ri32(Reg::Rsi, i32::from(it_r));
                        a.cmovcc32(Cc::E, Reg::Rdx, Reg::Rcx);
                    }
                    a.bind(lbl_no_delay);
                }
                a.mov_ri32(Reg::Rcx, u32::from(fallthrough));
                a.mov_ri32(Reg::Rsi, rel_target(offset));
                if it_r == 0 {
                    a.cmp_ri32(Reg::Rax, 0);
                } else {
                    a.cmp_rr32(Reg::Rax, Reg::Rdx);
                }
                a.cmovcc32(cc, Reg::Rcx, Reg::Rsi);
                a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rcx);
            }
        }
    };

    let emit_cmp_zero_vi = |a: &mut Asm, is: u8, cc: Cc, offset: i16| {
        let is_r = is & 0x0F;
        match hazard {
            BranchViHazard::None => {
                a.mov_ri32(Reg::Rcx, u32::from(fallthrough));
                a.mov_ri32(Reg::Rsi, rel_target(offset));
                emit_read_vi_sext32(a, Reg::Rax, is_r, alloc);
                a.cmp_ri32(Reg::Rax, 0);
                a.cmovcc32(cc, Reg::Rcx, Reg::Rsi);
                a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rcx);
            }
            BranchViHazard::Static(haz_reg) => {
                a.mov_ri32(Reg::Rcx, u32::from(fallthrough));
                a.mov_ri32(Reg::Rsi, rel_target(offset));
                if is_r == haz_reg {
                    a.movsx_rm16_32(Reg::Rax, Reg::Rbp, OFF_VI_BRANCH_DELAY_VAL);
                } else {
                    emit_read_vi_sext32(a, Reg::Rax, is_r, alloc);
                }
                a.cmp_ri32(Reg::Rax, 0);
                a.cmovcc32(cc, Reg::Rcx, Reg::Rsi);
                a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rcx);
            }
            BranchViHazard::Dynamic(br_cycle_idx) => {
                emit_read_vi_into(a, Reg::Rax, is_r, alloc);
                if is_r != 0 {
                    let lbl_no_delay = a.new_label();
                    a.mov_rm64(Reg::Rsi, Reg::Rbp, OFF_VI_BRANCH_DELAY_AT);
                    if br_cycle_idx == 0 {
                        a.cmp_rr64(Reg::R13, Reg::Rsi);
                    } else {
                        a.lea_mem(Reg::Rcx, Reg::R13, br_cycle_idx);
                        a.cmp_rr64(Reg::Rcx, Reg::Rsi);
                    }
                    a.jcc(Cc::Ne, lbl_no_delay);
                    a.movzx_rm8(Reg::Rsi, Reg::Rbp, OFF_VI_BRANCH_DELAY_REG);
                    a.movzx_rm16(Reg::Rcx, Reg::Rbp, OFF_VI_BRANCH_DELAY_VAL);
                    a.cmp_ri32(Reg::Rsi, i32::from(is_r));
                    a.cmovcc32(Cc::E, Reg::Rax, Reg::Rcx);
                    a.bind(lbl_no_delay);
                }
                a.movsx_rr16_32(Reg::Rax, Reg::Rax);
                a.mov_ri32(Reg::Rcx, u32::from(fallthrough));
                a.mov_ri32(Reg::Rsi, rel_target(offset));
                a.cmp_ri32(Reg::Rax, 0);
                a.cmovcc32(cc, Reg::Rcx, Reg::Rsi);
                a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rcx);
            }
        }
    };

    match br {
        LowerOp::Branch { offset } => {
            a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, rel_target(offset));
        }
        LowerOp::BranchAndLink { it, offset } => {
            if (it & 0x0F) != 0 {
                let link = fallthrough >> 3;
                emit_write_vi_imm16(a, it, link, alloc, dirty_vi);
            }
            a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, rel_target(offset));
        }
        LowerOp::Ibeq { is, it, offset } => emit_cmp_two_vi(a, is, it, Cc::E, offset),
        LowerOp::Ibne { is, it, offset } => emit_cmp_two_vi(a, is, it, Cc::Ne, offset),
        LowerOp::Ibltz { is, offset } => emit_cmp_zero_vi(a, is, Cc::L, offset),
        LowerOp::Ibgtz { is, offset } => emit_cmp_zero_vi(a, is, Cc::G, offset),
        LowerOp::Iblez { is, offset } => emit_cmp_zero_vi(a, is, Cc::Le, offset),
        LowerOp::Ibgez { is, offset } => emit_cmp_zero_vi(a, is, Cc::Ge, offset),
        LowerOp::Jr { is } => {
            emit_read_vi_into(a, Reg::Rax, is, alloc);
            a.shl_ri32(Reg::Rax, 3);
            a.and_ri32(Reg::Rax, u32::from(code_mask));
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
        }
        LowerOp::Jalr { it, is } => {
            // Read `is` BEFORE writing `it` in case `it == is`.
            emit_read_vi_into(a, Reg::Rax, is, alloc);
            a.shl_ri32(Reg::Rax, 3);
            a.and_ri32(Reg::Rax, u32::from(code_mask));
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
            if (it & 0x0F) != 0 {
                let link = fallthrough >> 3;
                emit_write_vi_imm16(a, it, link, alloc, dirty_vi);
            }
        }
        _ => unreachable!("non-branch passed to emit_branch_target"),
    }
}

fn first_mask_lane(mask: FieldMask) -> usize {
    for lane in 0..4 {
        if mask.lane(lane) {
            return lane;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(v: f32) -> u32 {
        v.to_bits()
    }

    fn enc_u_nop(ctrl: UpperCtrl) -> u32 {
        ctrl.to_bits() | 0x0000_02FF
    }

    fn enc_u_mulabc(dest: FieldMask, fs: u8, ft: u8, bc: Bc) -> u32 {
        (u32::from(dest.0) << 21)
            | (u32::from(ft) << 16)
            | (u32::from(fs) << 11)
            | (0x18 << 2)
            | (bc.index() as u32)
            | 0x3C
            | (((0x18u32 >> 2) & 0x1F) << 6)
    }

    #[test]
    fn vu_jit_matches_interpreter_on_transform_clip_div_and_loop() {
        // Test matrix-vector transform loop + DIV/WAITQ + CLIP/FCAND + LQI/SQI + IBNE
        // using verified binary encodings from ps2-vu ISA.
        let mut vu_i = Vu::new(Unit::Vu1);
        // Load 4x4 translation/scale matrix into data[0..4] and 4 input vectors into data[4..8].
        vu_i.write_data_qword(0, [f(2.0), f(0.0), f(0.0), f(0.0)]);
        vu_i.write_data_qword(1, [f(0.0), f(3.0), f(0.0), f(0.0)]);
        vu_i.write_data_qword(2, [f(0.0), f(0.0), f(4.0), f(0.0)]);
        vu_i.write_data_qword(3, [f(10.0), f(20.0), f(30.0), f(2.0)]);
        for k in 0..4usize {
            let v = (k + 1) as f32;
            vu_i.write_data_qword(4 + k, [f(v), f(v * 2.0), f(v * 3.0), f(1.0)]);
        }

        // Encode upper/lower instructions cleanly:
        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        // Special2: bits 5..0 = 0x3C | sub[1:0], bits 10..6 = sub[6:2]
        let s2_upper = |dest: FieldMask, ft: u8, fs: u8, op_hi: u32, op_lo: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (op_hi << 6)
                | 0x3C
                | op_lo
        };
        let s1_upper = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        // Lower encodings (from ps2-vu/src/isa.rs):
        let l_nop = 0x8000_033Cu32; // NOP
        // IADDIU it, is, imm15: op=0x08 (bits 31..25)
        let l_iaddiu = |it: u8, is: u8, imm: u16| -> u32 {
            (0x08u32 << 25)
                | (((u32::from(imm) >> 11) & 0xF) << 21)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | (u32::from(imm) & 0x7FF)
        };
        // IADDI it, is, imm5 (bits 31..25 = 0x40, funct = 0x32)
        let l_iaddi = |it: u8, is: u8, imm5: i8| -> u32 {
            (0x40u32 << 25)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | ((u32::from(imm5 as u8) & 0x1F) << 6)
                | 0x32
        };
        // LQI.xyzw ft, (is++) : bits 31..25 = 0x40, dest=0xF, Special2 0x34 (hi=0x0D, lo=0)
        let l_lqi = |ft: u8, is: u8| -> u32 {
            (0x40u32 << 25)
                | (0x0Fu32 << 21)
                | (u32::from(ft) << 16)
                | (u32::from(is) << 11)
                | (0x0Du32 << 6)
                | 0x3C
        };
        // SQI.xyzw fs, (it++) : Special2 0x35 (hi=0x0D, lo=1)
        let l_sqi = |fs: u8, it: u8| -> u32 {
            (0x40u32 << 25)
                | (0x0Fu32 << 21)
                | (u32::from(it) << 16)
                | (u32::from(fs) << 11)
                | (0x0Du32 << 6)
                | 0x3D
        };
        // DIV Q, fs.fsf, ft.ftf : bits 31..25 = 0x40, ftf in 24..23, fsf in 22..21, Special2 0x38 (hi=0x0E, lo=0)
        let l_div = |fs: u8, fsf: Bc, ft: u8, ftf: Bc| -> u32 {
            (0x40u32 << 25)
                | ((ftf.index() as u32) << 23)
                | ((fsf.index() as u32) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (0x0Eu32 << 6)
                | 0x3C
        };
        // WAITQ : Special2 0x3B (hi=0x0E, lo=3)
        let l_waitq = (0x40u32 << 25) | (0x0Eu32 << 6) | 0x3F;
        // IBNE is, it, offset11 : bits 31..25 = 0x29
        let l_ibne = |is: u8, it: u8, off: i16| -> u32 {
            (0x29u32 << 25)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | (u32::from(off as u16) & 0x7FF)
        };
        // MULAx.xyzw vf01, vf05x (Special2 0x18 = hi=6, lo=0)
        let u_mulax = s2_upper(FieldMask::XYZW, 5, 1, 0x06, 0);
        // MADDAy.xyzw vf02, vf05y (Special2 0x08+1 = hi=2, lo=1)
        let u_madday = s2_upper(FieldMask::XYZW, 5, 2, 0x02, 1);
        // MADDAz.xyzw vf03, vf05z (Special2 0x08+2 = hi=2, lo=2)
        let u_maddaz = s2_upper(FieldMask::XYZW, 5, 3, 0x02, 2);
        // MADDw.xyzw vf06, vf04, vf05w (Special1 0x0B)
        let u_maddw = s1_upper(FieldMask::XYZW, 5, 4, 6, 0x0B);
        // MULq.xyz vf07, vf06, Q (Special1 0x1C)
        let u_mulq = s1_upper(FieldMask::XYZ, 0, 6, 7, 0x1C);
        // FTOI4.xyzw vf07, vf07 (Special2 0x15 = hi=5, lo=1)
        let u_ftoi4 = s2_upper(FieldMask::XYZW, 7, 7, 0x05, 1);
        let _ = enc_u_mulabc;

        // Load matrix into vf01..vf04 using vi01 = 0, then transform 4 vertices from data[4..8] -> data[16..20].
        let prog: &[(u32, u32)] = &[
            (u_nop, l_iaddiu(1, 0, 0)),  // 0: vi01 = 0 (src ptr)
            (u_nop, l_iaddiu(2, 0, 16)), // 1: vi02 = 16 (dst ptr)
            (u_nop, l_iaddiu(3, 0, 4)),  // 2: vi03 = 4 (count)
            (u_nop, l_lqi(1, 1)),        // 3: vf01 = data[0], vi01++
            (u_nop, l_lqi(2, 1)),        // 4: vf02 = data[1], vi01++
            (u_nop, l_lqi(3, 1)),        // 5: vf03 = data[2], vi01++
            (u_nop, l_lqi(4, 1)),        // 6: vf04 = data[3], vi01++
            // loop (idx 7):
            (u_nop, l_lqi(5, 1)),               // 7: vf05 = *vi01++
            (u_mulax, l_nop),                   // 8: ACC = vf01 * vf05.x
            (u_madday, l_nop),                  // 9: ACC += vf02 * vf05.y
            (u_maddaz, l_nop),                  // 10: ACC += vf03 * vf05.z
            (u_maddw, l_nop),                   // 11: vf06 = ACC + vf04 * vf05.w
            (u_nop, l_div(0, Bc::W, 6, Bc::W)), // 12: Q = 1.0 / vf06.w
            (u_nop, l_waitq),                   // 13: WAITQ
            (u_mulq, l_nop),                    // 14: vf07.xyz = vf06.xyz * Q
            (u_ftoi4, l_iaddi(3, 3, -1)),       // 15: vf07 = ftoi4(vf07); vi03--
            (u_nop, l_ibne(3, 0, -10)),         // 16: if vi03 != 0 goto 7 (pc_after=17, 17-10=7)
            (u_nop, l_sqi(7, 2)),               // 17: (delay slot) *vi02++ = vf07
            (u_nop_e, l_nop),                   // 18: E-bit
            (u_nop, l_nop),                     // 19: E delay slot
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);

        let mut vu_j = vu_i.clone();
        vu_i.catch_up(500);

        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes on x86_64");
        jit.catch_up(&mut vu_j, 500);

        assert!(!vu_i.running, "interpreter should halt at E-bit");
        assert!(!vu_j.running, "JIT should halt at E-bit");
        for k in 0..4usize {
            assert_eq!(
                vu_j.read_data_qword(16 + k),
                vu_i.read_data_qword(16 + k),
                "transformed vertex {k} mismatch"
            );
        }
        assert!(jit.stats().blocks_compiled > 0);
    }

    #[test]
    fn vu_jit_matches_interpreter_on_cross_product_clip_and_simultaneous_rw() {
        let mut vu_i = Vu::new(Unit::Vu1);
        vu_i.vf[1] = [f(1.0), f(2.0), f(3.0), f(1.0)];
        vu_i.vf[2] = [f(4.0), f(5.0), f(6.0), f(2.0)];
        vu_i.vf[3] = [f(3.0), f(-5.0), f(1.5), f(2.0)];

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let s2_u = |dest: FieldMask, ft: u8, fs: u8, op_hi: u32, op_lo: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (op_hi << 6)
                | 0x3C
                | op_lo
        };
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        let l_nop = 0x8000_033Cu32;
        // OPMULA.xyz vf01, vf02 (Special2 0x2E = hi=0x0B, lo=2)
        let u_opmula = s2_u(FieldMask::XYZ, 2, 1, 0x0B, 2);
        // OPMSUB.xyz vf04, vf02, vf01 (Special1 0x2E) -> vf01 x vf02 = [-3, 6, -3]
        let u_opmsub = s1_u(FieldMask::XYZ, 1, 2, 4, 0x2E);
        // ADD.xyzw vf01, vf01, vf02 (Special1 0x28) paired with MOVE.xyzw vf05, vf01 (Special2 0x30)
        // Simultaneous R/W hazard: MOVE must see OLD vf01, while ADD writes NEW vf01!
        let u_add_vf1 = s1_u(FieldMask::XYZW, 2, 1, 1, 0x28);
        let l_move_5_1 =
            (0x40u32 << 25) | (0x0Fu32 << 21) | (5u32 << 16) | (1u32 << 11) | (0x0Cu32 << 6) | 0x3C;
        // CLIPw.xyz vf03, vf03 (Special2 0x1F = hi=7, lo=3)
        let u_clip = s2_u(FieldMask::XYZ, 3, 3, 0x07, 3);
        // FCAND vi01, 0x3F (op=0x12, imm24=0x3F)
        let l_fcand = (0x12u32 << 25) | 0x3F;
        // FCGET vi02 (op=0x1C, it=2)
        let l_fcget = (0x1Cu32 << 25) | (2u32 << 16);

        let prog: &[(u32, u32)] = &[
            (u_opmula, l_nop),
            (u_opmsub, l_nop),
            (u_add_vf1, l_move_5_1),
            (u_clip, l_nop),
            (u_nop, l_nop),
            (u_nop, l_nop),
            (u_nop, l_nop),
            (u_nop, l_nop),
            (u_nop, l_fcand),
            (u_nop, l_fcget),
            (u_nop_e, l_nop),
            (u_nop, l_nop),
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        vu_i.catch_up(100);
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        jit.catch_up(&mut vu_j, 100);

        assert_eq!(vu_j.vf[4], vu_i.vf[4], "cross product mismatch");
        assert_eq!(vu_j.vf[1], vu_i.vf[1], "ADD vf01 mismatch");
        assert_eq!(vu_j.vf[5], vu_i.vf[5], "simultaneous MOVE vf05 must read pre-ADD vf01");
        assert_eq!(vu_j.vi[1], vu_i.vi[1], "FCAND mismatch");
        assert_eq!(vu_j.vi[2], vu_i.vi[2], "FCGET mismatch");
        assert_eq!(vu_j.clip_flags, vu_i.clip_flags, "CLIP flags mismatch");
    }

    #[test]
    fn every_write_mask_matches_the_interpreter_with_and_without_sse41() {
        let mut start = Vu::new(Unit::Vu1);
        start.vf[1] = [f(1.0), f(2.0), f(3.0), f(4.0)];
        start.vf[2] = [f(0.5), f(-5.0), f(6.0), f(-7.0)];
        let l_nop = 0x8000_033Cu32;
        let mut pc = 0;
        for mask in 0..16u32 {
            let fd = 3 + mask;
            // ADD.mask vf[fd], vf01, vf02, then ADDA.mask ACC, vf[fd], vf01, then
            // MADD vf[fd + 1] to have the sum read, and SQ.mask vf02 to its own address.
            let add = mask << 21 | 2 << 16 | 1 << 11 | fd << 6 | 0x28;
            let adda = mask << 21 | 1 << 16 | fd << 11 | 0x0A << 6 | 0x3C;
            let madd = 0xF << 21 | 1 << 16 | 2 << 11 | 20 << 6 | 0x29;
            let sq = 1 << 25 | mask << 21 | 2 << 11 | mask;
            for (upper, lower) in [(add, l_nop), (adda, sq), (madd, l_nop)] {
                start.write_micro_pair(pc, upper, lower);
                pc += 1;
            }
        }
        start.write_micro_pair(pc, enc_u_nop(UpperCtrl { e: true, ..Default::default() }), l_nop);
        start.write_micro_pair(pc + 1, enc_u_nop(UpperCtrl::default()), l_nop);
        start.data.fill(0x5A);
        for (i, r) in start.vf.iter_mut().enumerate().skip(3) {
            *r = [f(i as f32); 4];
        }
        start.start_micro(0);
        let mut reference = start.clone();
        reference.catch_up(400);
        assert!(!reference.running);
        for sse41 in [false, std::arch::is_x86_feature_detected!("sse4.1")] {
            let mut vu = start.clone();
            let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
            jit.asm.sse41 = sse41;
            jit.catch_up(&mut vu, 400);
            assert!(jit.stats().blocks_compiled > 0 && !vu.running);
            assert_eq!((vu.vf, vu.acc), (reference.vf, reference.acc), "SSE4.1: {sse41}");
            assert!(vu.data == reference.data, "SSE4.1: {sse41}");
        }
    }

    #[test]
    fn vu_jit_clip_matches_interpreter_on_latency_and_max_float() {
        let mut vu_i = Vu::new(Unit::Vu1);
        // vf01: IEEE NaN bit patterns (PS2 finite max +max/-max) against finite w = 2.0.
        vu_i.vf[1] = [0x7FFF_FFFF, 0xFFFF_FFFF, 0x7F80_0000, f(2.0)];
        // vf02: denormals and negative zero against denormal w (flushed to +0.0).
        vu_i.vf[2] = [0x0000_0001, 0x8000_0001, 0x8000_0000, 0x0000_0001];
        // vf03: finite values against w = 0xFFFF_FFFF (-max, |w| = 0x7FFF_FFFF).
        vu_i.vf[3] = [0x7FFF_FFFF, 0xFFFF_FFFF, f(1.0), 0xFFFF_FFFF];

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let s2_u = |dest: FieldMask, ft: u8, fs: u8, op_hi: u32, op_lo: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (op_hi << 6)
                | 0x3C
                | op_lo
        };
        let l_nop = 0x8000_033Cu32;
        let u_clip = |fs: u8, ft: u8| s2_u(FieldMask::XYZ, ft, fs, 0x07, 3);
        let l_fcset = |imm24: u32| (0x10u32 << 25) | (imm24 & 0x00FF_FFFF);
        let l_fcget = |it: u8| (0x1Cu32 << 25) | (u32::from(it) << 16);

        let prog: &[(u32, u32)] = &[
            (u_nop, l_fcset(0x0000_0015)), // 0: seed known initial clip_flags
            (u_clip(1, 1), l_nop),         // 1: CLIP vf01 (IEEE NaN/+Inf bit patterns)
            (u_clip(2, 2), l_fcget(1)),    // 2: +1 cycle -> must still read 0x15
            (u_clip(3, 3), l_fcget(2)),    // 3: +2 cycles -> must still read 0x15
            (u_nop, l_fcget(3)),           // 4: +3 cycles -> must still read 0x15
            (u_nop, l_fcget(4)),           // 5: +4 cycles -> vf01 committed
            (u_nop, l_fcget(5)),           // 6: +5 cycles -> vf02 committed
            (u_nop, l_fcget(6)),           // 7: +6 cycles -> vf03 committed
            (u_nop_e, l_nop),
            (u_nop, l_nop),
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        vu_i.catch_up(100);
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        jit.catch_up(&mut vu_j, 100);

        for r in 1..=6usize {
            assert_eq!(vu_j.vi[r], vu_i.vi[r], "vi{r:02} CLIP latency/bit mismatch");
        }
        assert_eq!(vu_j.clip_flags, vu_i.clip_flags, "final CLIP flags mismatch");
        // Verify vf01's 0x7FFF_FFFF/0xFFFF_FFFF/0x7F80_0000 actually triggered +X, -Y, +Z clip bits!
        assert_eq!(vu_j.vi[4] & 0x3F, 0b01_10_01, "PS2 finite max bits must clip");
    }

    /// Random upper instructions, `DIV`, `SQRT` and `RSQRT` on values that reach the edges of
    /// the PS2's range give what the interpreter gives, wherever the block is cut.
    #[test]
    fn random_float_programs_match_the_interpreter() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 16) as u32
        };
        // Mostly exponents close together, so that sums cancel; also 0, 254 and 255.
        fn value(next: &mut impl FnMut() -> u32) -> u32 {
            let (kind, bits) = (next() % 16, next());
            let exp = match kind {
                0 => 0,
                1 => 255,
                2 => 254,
                3 => bits >> 24,
                4 => return [0, 0x8000_0000, 0x7FFF_FFFF, 0xFFFF_FFFF][(bits % 4) as usize],
                _ => 120 + (bits >> 24) % 28,
            };
            (bits & 0x807F_FFFF) | (exp << 23)
        }
        let l_nop = 0x8000_033Cu32;
        let l_waitq = (0x40u32 << 25) | (0x0E << 6) | 0x3F;
        for round in 0..20_000u32 {
            let unit = if round % 2 == 0 { Unit::Vu0 } else { Unit::Vu1 };
            let mut vu_i = Vu::new(unit);
            for vf in &mut vu_i.vf[1..] {
                *vf = core::array::from_fn(|_| value(&mut next));
            }
            vu_i.acc = core::array::from_fn(|_| value(&mut next));
            vu_i.i = value(&mut next);
            vu_i.q = value(&mut next);
            let mut words = Vec::new();
            // Products for the accumulator, with a sum or a move of their operands after them.
            let (mut want_mula, mut want_sum) = (false, false);
            while words.len() < 1 + round as usize % 16 {
                let upper = next() & 0x01FF_FFFF;
                let Some(op) = decode_upper(upper).1 else { continue };
                if op == UpperOp::Nop || !can_inline_upper(op) {
                    continue;
                }
                let mula = matches!(op, UpperOp::Mula { .. } | UpperOp::MulaBc { .. });
                let sum = matches!(
                    op,
                    UpperOp::Madd { .. }
                        | UpperOp::MaddBc { .. }
                        | UpperOp::MaddaBc { .. }
                        | UpperOp::MsubBc { .. }
                );
                if want_mula && !mula || want_sum && !sum {
                    continue;
                }
                want_mula = !mula && next() % 4 == 0;
                want_sum = mula && next() % 4 != 0;
                // MOVE.xyzw
                let mov = (0x40u32 << 25) | (0xF << 21) | (next() & 0x001F_F800) | (0x0C << 6);
                let fdiv = (0x40u32 << 25) | (next() & 0x01FF_F800) | (0x0E << 6) | 0x3C;
                match next() % 8 {
                    k @ 0..3 => {
                        words.push((upper, fdiv + k));
                        words.push((0x2FF, l_waitq));
                    }
                    3 => words.push((upper, mov | 0x3C)),
                    _ => words.push((upper, l_nop)),
                }
            }
            words.push((0x4000_02FF, l_nop));
            words.push((0x2FF, l_nop));
            for (idx, &(u, l)) in words.iter().enumerate() {
                vu_i.write_micro_pair(idx, u, l);
            }
            let before = vu_i.clone();
            vu_i.start_micro(0);
            let started = vu_i.clone();
            vu_i.catch_up(400);
            let cut = u64::from(next() % 40);
            for avx2 in [true, false] {
                let mut vu_j = started.clone();
                let mut jit = VuJit::new(unit).expect("VuJit initializes");
                jit.asm.avx2 &= avx2;
                // The trampolines load constants by it.
                jit.invalidate_all();
                jit.catch_up(&mut vu_j, cut);
                // A savestate or a full cache throws the code away between two blocks.
                if round % 4 < 2 {
                    jit.invalidate_all();
                }
                jit.catch_up(&mut vu_j, 400);
                for r in 0..32 {
                    assert_eq!(
                        vu_j.vf[r], vu_i.vf[r],
                        "vf{r}, round {round}: {words:X?}, from {:X?}, q {:X?}",
                        before.vf, before.q
                    );
                }
                assert_eq!(vu_j.acc, vu_i.acc, "round {round}: {words:X?}");
                assert_eq!(vu_j.q, vu_i.q, "round {round}: {words:X?}");
                if unit == Unit::Vu0 {
                    // The recompiler does not report underflow (bits 11..8).
                    assert_eq!(vu_j.mac_flags & 0xF0FF, vu_i.mac_flags & 0xF0FF, "round {round}");
                }
            }
        }
    }

    /// The sums of `vu/games/triace.elf` (`ps2autotests` `97469ff`) as a console printed them.
    /// The first drops `0xB3E2_A618` whole, where an IEEE sum gives `0x4254_6665`.
    #[test]
    fn compiled_sums_match_the_console() {
        for unit in [Unit::Vu0, Unit::Vu1] {
            let mut vu = Vu::new(unit);
            vu.vf[1] = [0xB3E2_A618, 0x8B5B_19E9, 0x4B1E_D4A7, 0x7D1C_A47B];
            vu.vf[2] = [0x4254_6666, 0xC7F0_79B3, 0x43A0_2666, 0x42F2_3333];
            // ADD.xyzw vf03, vf01, vf02
            let add = (0xF << 21) | (2 << 16) | (1 << 11) | (3 << 6) | 0x28;
            for (idx, upper) in [add, 0x2FF, 0x4000_02FF, 0x2FF].into_iter().enumerate() {
                vu.write_micro_pair(idx, upper, 0x8000_033C);
            }
            vu.start_micro(0);
            let mut jit = VuJit::new(unit).expect("VuJit initializes");
            jit.catch_up(&mut vu, 100);
            assert_eq!(jit.stats().interp_cycles, 0);
            assert_eq!(vu.vf[3], [0x4254_6666, 0xC7F0_79B3, 0x4B1E_D5E7, 0x7D1C_A47B]);
        }
    }

    #[test]
    fn max_and_mini_match_the_interpreter_for_all_kinds_of_numbers() {
        let mut kinds = vec![0u32, 1, 0x007F_FFFF, 0x0080_0000, 0x3F80_0000, 0x3F80_0001];
        kinds.extend([0x7F7F_FFFF, 0x7F80_0000, 0x7F80_0001, 0x7FC0_0000, 0x7FFF_FFFF]);
        kinds.extend(kinds.clone().iter().map(|k| k | 0x8000_0000));
        // One lane at a time has the pair, so that each kind meets each path.
        let mut vu = Vu::new(Unit::Vu1);
        let word = |funct: u32, fd: u32| 0xF << 21 | 2 << 16 | 1 << 11 | fd << 6 | funct;
        let nop = enc_u_nop(UpperCtrl::default());
        let end = enc_u_nop(UpperCtrl { e: true, ..Default::default() });
        for (i, upper) in [word(0x2B, 3), word(0x2F, 4), end, nop].into_iter().enumerate() {
            vu.write_micro_pair(i, upper, 0x8000_033C);
        }
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        for &x in &kinds {
            for &y in &kinds {
                for others in [f(1.5), 0x7FFF_FFFE] {
                    vu.vf[1] = [others, x, f(-2.0), y];
                    vu.vf[2] = [f(1.0), y, others, x];
                    vu.start_micro(0);
                    let to = vu.at + 40;
                    jit.catch_up(&mut vu, to);
                    assert!(!vu.running);
                    for i in 0..4 {
                        let (a, b) = (vu.vf[1][i], vu.vf[2][i]);
                        let want = (ps2_vu::float::ps2_max(a, b), ps2_vu::float::ps2_min(a, b));
                        assert_eq!((vu.vf[3][i], vu.vf[4][i]), want, "{a:08x} {b:08x}");
                    }
                }
            }
        }
        assert!(jit.stats().blocks_compiled > 0);
    }

    #[test]
    fn vu_jit_float_parity_minmax_ftoi_fdiv_and_fmac_overflow() {
        let mut vu_i = Vu::new(Unit::Vu1);
        // vf01 / vf02: PS2 finite max/min, signed zeros, denormals for MAX/MINI.
        vu_i.vf[1] = [0x7FFF_FFFF, 0xFFFF_FFFF, 0x8000_0001, f(-3.5)];
        vu_i.vf[2] = [f(1.0), f(-1.0), 0x0000_0001, f(2.5)];
        // vf03: positive/negative overflow & normal floats for FTOI0/FTOI4.
        vu_i.vf[3] = [0x7FFF_FFFF, 0xFFFF_FFFF, f(2_147_483_648.0), f(-12.75)];
        // vf04 / vf05: overflow & zero inputs for MUL/MADD/DIV/SQRT/RSQRT.
        vu_i.vf[4] = [f(1e30), f(-1e30), f(0.0), f(1e-30)];
        vu_i.vf[5] = [f(1e30), f(0.0), f(-10.0), f(5.0)];
        // vf06: perspective guardband bounds [-2048.0, +2048.0].
        vu_i.vf[6] = [f(-2048.0), f(-2048.0), f(-2048.0), f(2048.0)];

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        let s2_u = |dest: FieldMask, ft: u8, fs: u8, op_hi: u32, op_lo: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (op_hi << 6)
                | 0x3C
                | op_lo
        };
        let l_nop = 0x8000_033Cu32;
        let l_div = |fs: u8, fsf: Bc, ft: u8, ftf: Bc| -> u32 {
            (0x40u32 << 25)
                | ((ftf.index() as u32) << 23)
                | ((fsf.index() as u32) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (0x0Eu32 << 6)
                | 0x3C
        };
        let l_sqrt = |ft: u8, ftf: Bc| -> u32 {
            (0x40u32 << 25)
                | ((ftf.index() as u32) << 23)
                | (u32::from(ft) << 16)
                | (0x0Eu32 << 6)
                | 0x3D
        };
        let l_rsqrt = |fs: u8, fsf: Bc, ft: u8, ftf: Bc| -> u32 {
            (0x40u32 << 25)
                | ((ftf.index() as u32) << 23)
                | ((fsf.index() as u32) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (0x0Eu32 << 6)
                | 0x3E
        };
        let l_waitq = (0x40u32 << 25) | (0x0Eu32 << 6) | 0x3F;

        let u_max = |fd, fs, ft| s1_u(FieldMask::XYZW, ft, fs, fd, 0x2B);
        let u_mini = |fd, fs, ft| s1_u(FieldMask::XYZW, ft, fs, fd, 0x2F);
        let u_ftoi0 = |ft, fs| s2_u(FieldMask::XYZW, ft, fs, 0x05, 0);
        let u_ftoi4 = |ft, fs| s2_u(FieldMask::XYZW, ft, fs, 0x05, 1);
        let u_mul = |fd, fs, ft| s1_u(FieldMask::XYZW, ft, fs, fd, 0x2A);
        let u_mulq = |fd, fs| s1_u(FieldMask::XYZW, 0, fs, fd, 0x1C);
        let u_addq = |fd, fs| s1_u(FieldMask::XYZW, 0, fs, fd, 0x20);
        let u_mula = |fs, ft| s2_u(FieldMask::XYZW, ft, fs, 0x0A, 2);
        let u_madd = |fd, fs, ft| s1_u(FieldMask::XYZW, ft, fs, fd, 0x29);

        let prog: &[(u32, u32)] = &[
            // 0..1: MAX & MINI with 0x7FFF_FFFF, 0xFFFF_FFFF, denormals
            (u_max(7, 1, 2), l_nop),
            (u_mini(8, 1, 2), l_nop),
            // 2..3: FTOI0 & FTOI4 saturation on positive/negative overflow
            (u_ftoi0(9, 3), l_nop),
            (u_ftoi4(10, 3), l_nop),
            // 4: MUL overflow (1e30 * 1e30 -> 0x7FFF_FFFF, -1e30 * 0 -> -0.0)
            (u_mul(11, 4, 5), l_nop),
            // 5..6: MULA (-1e30 * 1e30 = -MAX) + MADD (1e30 * 1e30) -> must stay finite (no NaN)
            (u_mula(4, 5), l_nop),
            (u_madd(12, 4, 5), l_nop),
            // 7..11: Perspective divide by 0 -> Q = 0x7FFF_FFFF, then MULq vf05, Q + guardband MAX/MINI + FTOI4
            (u_nop, l_div(0, Bc::W, 4, Bc::Z)), // 1.0 / 0.0 -> 0x7FFF_FFFF
            (u_nop, l_waitq),
            (u_mulq(13, 5), l_nop), // [1e30, 0.0, -10.0, 5.0] * 0x7FFF_FFFF -> [+MAX, +0, -MAX, +MAX]
            (u_max(14, 13, 6), l_nop), // clamp >= -2048.0
            (u_ftoi4(15, 14), l_nop),
            // 12..14: DIV overflow (1e30 / 1e-30 -> 0x7FFF_FFFF) -> add to vf00 (+0) -> vf16
            (u_nop, l_div(4, Bc::X, 4, Bc::W)),
            (u_nop, l_waitq),
            (u_addq(16, 0), l_nop),
            // 15..17: SQRT(-0.0 / denormal) -> 0.0 -> vf17
            (u_nop, l_sqrt(1, Bc::Z)),
            (u_nop, l_waitq),
            (u_addq(17, 0), l_nop),
            // 18..20: RSQRT(0.0, 0x7FFF_FFFF) -> +0.0 -> vf18
            (u_nop, l_rsqrt(4, Bc::Z, 1, Bc::X)),
            (u_nop, l_waitq),
            (u_addq(18, 0), l_nop),
            // 21..23: RSQRT(-10.0, 0.0) -> 0xFFFF_FFFF -> vf19
            (u_nop, l_rsqrt(5, Bc::Z, 4, Bc::Z)),
            (u_nop, l_waitq),
            (u_addq(19, 0), l_nop),
            (u_nop_e, l_nop),
            (u_nop, l_nop),
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        vu_i.catch_up(300);
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        jit.catch_up(&mut vu_j, 300);

        assert_eq!(vu_j.vf[7], vu_i.vf[7], "MAX parity mismatch");
        assert_eq!(vu_j.vf[8], vu_i.vf[8], "MINI parity mismatch");
        assert_eq!(vu_j.vf[9], vu_i.vf[9], "FTOI0 parity mismatch");
        assert_eq!(vu_j.vf[10], vu_i.vf[10], "FTOI4 parity mismatch");
        assert_eq!(vu_i.vf[11][0], 0x7FFF_FFFF, "MUL overflow");
        for r in 11..20 {
            assert_eq!(vu_j.vf[r], vu_i.vf[r], "vf{r} mismatch");
        }
        assert_eq!(vu_j.q, vu_i.q, "RSQRT -10/0 Q register must match bit-exact");
    }

    #[test]
    fn vu0_jit_compiles_mbit_microprogram_bit_exact() {
        let mut vu_i = Vu::new(Unit::Vu0);
        vu_i.vf[1] = [f(1.5), f(-2.0), f(3.25), f(4.0)];
        vu_i.vf[2] = [f(0.5), f(6.0), f(-1.25), f(2.0)];

        let u_nop_m = enc_u_nop(UpperCtrl { m: true, ..UpperCtrl::default() });
        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        let u_add_m = s1_u(FieldMask::XYZW, 2, 1, 3, 0x28) | (1 << 29); // ADD + M-bit
        let l_nop = 0x8000_033Cu32;

        let prog: &[(u32, u32)] =
            &[(u_add_m, l_nop), (u_nop_m, l_nop), (u_nop_e, l_nop), (u_nop, l_nop)];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        vu_i.catch_up(40);
        let mut jit = VuJit::new(Unit::Vu0).expect("VuJit initializes");
        jit.catch_up(&mut vu_j, 40);

        assert_eq!(vu_j.vf[3], vu_i.vf[3], "VU0 M-bit ADD mismatch");
        assert_eq!(vu_j.interlock_released, vu_i.interlock_released);
        assert!(vu_j.interlock_released, "VU0 M-bit must set interlock_released");
        assert_eq!(vu_j.running, vu_i.running);
        assert_eq!(jit.stats().interp_cycles, 0, "VU0 M-bit microprogram must compile natively");
    }

    #[test]
    fn vu0_jit_drains_idle_fdiv_in_o1_without_interp() {
        let mut vu_i = Vu::new(Unit::Vu0);
        vu_i.vf[1] = [f(12.0), f(4.0), f(2.0), f(1.0)];
        vu_i.vf[2] = [f(3.0), f(2.0), f(1.0), f(1.0)];

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        let u_add = s1_u(FieldMask::XYZW, 2, 1, 3, 0x28);
        let u_sub = s1_u(FieldMask::XYZW, 2, 1, 4, 0x2C);
        let l_nop = 0x8000_033Cu32;
        // DIV Q, vf01.x, vf02.x (Special2 op 0x38, fs=1, ft=2, fsf=0, ftf=0)
        let l_div = (0x40u32 << 25) | (2u32 << 16) | (1u32 << 11) | (0x0Eu32 << 6) | 0x3C;

        // 4-cycle program: [0]=NOP+DIV, [1]=ADD, [2]=NOP[E], [3]=SUB (E-bit delay slot).
        // E-bit terminates at cycle 4 while DIV (7-cycle latency) is still busy until cycle 7.
        let prog: &[(u32, u32)] =
            &[(u_nop, l_div), (u_add, l_nop), (u_nop_e, l_nop), (u_sub, l_nop)];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        let mut jit = VuJit::new(Unit::Vu0).expect("VuJit initializes");

        // Finish microprogram at cycle 4, then drain idle FDIV in O(1) across cycles 6..20.
        for &target in &[4u64, 6, 10, 20] {
            vu_i.catch_up(target);
            jit.catch_up(&mut vu_j, target);
            assert_eq!(vu_j.at, vu_i.at, "at mismatch at target {target}");
            assert_eq!(vu_j.running, vu_i.running, "running mismatch at target {target}");
            assert_eq!(vu_j.e_delay, vu_i.e_delay, "e_delay mismatch at target {target}");
            assert_eq!(vu_j.tpc, vu_i.tpc, "tpc mismatch at target {target}");
            assert_eq!(vu_j.vf[3], vu_i.vf[3], "vf3 mismatch at target {target}");
            assert_eq!(vu_j.vf[4], vu_i.vf[4], "vf4 mismatch at target {target}");
            assert_eq!(vu_j.q, vu_i.q, "Q mismatch at target {target}");
            assert_eq!(vu_j.fdiv.busy, vu_i.fdiv.busy, "fdiv.busy mismatch at target {target}");
        }
        assert_eq!(
            jit.stats().interp_cycles,
            0,
            "E-bit completion and idle FDIV O(1) drain must run with zero interp cycles"
        );
    }

    #[test]
    fn vu0_jit_handles_branch_with_ebit_in_delay_slot_bit_exact() {
        let mut vu_i = Vu::new(Unit::Vu0);
        vu_i.vf[1] = [f(1.0), f(2.0), f(3.0), f(4.0)];
        vu_i.vf[2] = [f(10.0), f(20.0), f(30.0), f(40.0)];

        let u_nop = enc_u_nop(UpperCtrl::default());
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        let u_add_e = s1_u(FieldMask::XYZW, 2, 1, 3, 0x28) | (1 << 30); // ADD + E-bit
        let u_sub = s1_u(FieldMask::XYZW, 1, 2, 4, 0x2C);
        let l_nop = 0x8000_033Cu32;
        // B +2 -> skips pair 2, lands on pair 3 (pc = (0 + 8 + 2*8) = 24 = pair 3).
        let l_branch = (0x20u32 << 25) | 2u32;

        let prog: &[(u32, u32)] = &[
            (u_nop, l_branch), // [0] B +2
            (u_add_e, l_nop),  // [1] branch delay slot with E-bit
            (u_nop, l_nop),    // [2] skipped
            (u_sub, l_nop),    // [3] branch target = E-bit delay slot
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        let mut jit = VuJit::new(Unit::Vu0).expect("VuJit initializes");
        vu_i.catch_up(30);
        jit.catch_up(&mut vu_j, 30);

        assert_eq!(vu_j.vf[3], vu_i.vf[3], "branch delay slot E-bit ADD mismatch");
        assert_eq!(vu_j.vf[4], vu_i.vf[4], "branch target E-bit delay slot SUB mismatch");
        assert_eq!(vu_j.tpc, vu_i.tpc, "final tpc mismatch");
        assert!(!vu_j.running && !vu_j.e_delay);
    }

    #[test]
    fn vu1_jit_self_loop_with_pinned_matrix_and_loi_matches_interpreter() {
        let mut vu_i = Vu::new(Unit::Vu1);
        // 4x4 transformation matrix in read-only vf01..vf04 (including a PS2 exp=255
        // entry in vf04.w? Keep finite normals so both interpreter and JIT agree bit-exact).
        vu_i.vf[1] = [f(1.5), f(0.25), f(-0.5), f(0.0)];
        vu_i.vf[2] = [f(-0.25), f(2.0), f(0.5), f(0.0)];
        vu_i.vf[3] = [f(0.5), f(-0.5), f(1.25), f(0.0)];
        vu_i.vf[4] = [f(10.0), f(-20.0), f(30.0), f(1.0)];
        vu_i.vi[1] = 0; // input qword index
        vu_i.vi[2] = 16; // output qword index
        vu_i.vi[3] = 8; // 8 vertices

        // Write 8 input vertices in VU1 data memory [0..8].
        for k in 0..8usize {
            let v = [f((k as f32) + 1.0), f(-0.5 * (k as f32)), f(2.0 * (k as f32) - 3.0), f(1.0)];
            for (lane, bits) in v.iter().enumerate() {
                let off = k * 16 + lane * 4;
                vu_i.data[off..off + 4].copy_from_slice(&bits.to_le_bytes());
            }
        }

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_i = enc_u_nop(UpperCtrl { i: true, ..UpperCtrl::default() });
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let l_nop = 0x8000_033Cu32;
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        let s2_u = |dest: FieldMask, ft: u8, fs: u8, op2: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | ((op2 >> 2) << 6)
                | 0x3C
                | (op2 & 3)
        };
        // LQI vf10, (vi01++) -> Special2 op 0x34 (fs=1, ft=10)
        let l_lqi_10_1 = (0x40u32 << 25)
            | (u32::from(FieldMask::XYZW.0) << 21)
            | (10u32 << 16)
            | (1u32 << 11)
            | (0x0Du32 << 6)
            | 0x3C;
        // SQI vf11, (vi02++) -> Special2 op 0x35 (fs=11, ft=2)
        let l_sqi_11_2 = (0x40u32 << 25)
            | (u32::from(FieldMask::XYZW.0) << 21)
            | (2u32 << 16)
            | (11u32 << 11)
            | (0x0Du32 << 6)
            | 0x3D;
        // ISUBIU vi03, vi03, 1 (op7 = 0x09)
        let l_sub_vi3_1 = (0x09u32 << 25) | (3u32 << 16) | (3u32 << 11) | 1u32;
        // IBNE vi03, vi00, -7 (pc=6 -> pc_after=7 -> target=0)
        let l_ibne_loop = (0x29u32 << 25) | (3u32 << 11) | ((-7i16 as u16) & 0x07FF) as u32;

        let prog: &[(u32, u32)] = &[
            (u_nop_i, f(0.5)),                                     // [0] LOI 0.5
            (u_nop, l_lqi_10_1),                                   // [1] LQI vf10, (vi01++)
            (s2_u(FieldMask::XYZW, 10, 1, 0x18), l_nop),           // [2] MULAx ACC, vf01, vf10x
            (s2_u(FieldMask::XYZW, 10, 2, 0x09), l_nop),           // [3] MADDAy ACC, vf02, vf10y
            (s2_u(FieldMask::XYZW, 10, 3, 0x0A), l_nop),           // [4] MADDAz ACC, vf03, vf10z
            (s1_u(FieldMask::XYZW, 10, 4, 11, 0x0B), l_sub_vi3_1), // [5] MADDw vf11, vf04, vf10w | ISUBIU vi03, 1
            (s1_u(FieldMask::XYZW, 0, 11, 11, 0x1E), l_ibne_loop), // [6] MULi vf11, vf11, I | IBNE vi03, vi00, loop
            (u_nop, l_sqi_11_2), // [7] delay slot: SQI vf11, (vi02++)
            (u_nop_e, l_nop),    // [8] NOP[E]
            (u_nop, l_nop),      // [9] delay slot
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        // Test with mid-loop slice limits as well as full run.
        for &target in &[20u64, 45, 200] {
            vu_i.catch_up(target);
            jit.catch_up(&mut vu_j, target);
        }
        assert_eq!(vu_j.data[16 * 16..24 * 16], vu_i.data[16 * 16..24 * 16]);
        assert_eq!(vu_j.vi[1..4], vu_i.vi[1..4]);
        assert!(!vu_j.running && !vu_i.running);
        assert_eq!(jit.stats().interp_cycles, 0);
    }

    #[test]
    fn vu1_jit_direct_link_and_vf_cache_invalidation_matches_interpreter() {
        // Exercises direct `jmp rel32` linking across multiple VU1 blocks (`B` +
        // `IBNE`), intra-block `VuVfCache` exact (`Xmm6`) and broadcast (`Xmm7`)
        // caching, lower-op invalidation (`MR32`/`LQ`), upper `MAX` invalidation,
        // and `code_gen` flush (`invalidate_all`).
        let mut vu_i = Vu::new(Unit::Vu1);
        vu_i.vf[1] = [f(2.0), f(-1.0), f(0.5), f(1.0)];
        vu_i.vf[2] = [f(1.0), f(3.0), f(-2.0), f(0.25)];
        vu_i.vf[3] = [f(-0.5), f(0.25), f(4.0), f(1.0)];
        vu_i.vi[1] = 0;
        vu_i.vi[2] = 4;
        vu_i.vi[3] = 3;
        for k in 0..4usize {
            let v = [f((k as f32) + 0.5), f(-2.0 + (k as f32)), f(1.5), f(1.0)];
            for (lane, bits) in v.iter().enumerate() {
                let off = k * 16 + lane * 4;
                vu_i.data[off..off + 4].copy_from_slice(&bits.to_le_bytes());
            }
        }

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let l_nop = 0x8000_033Cu32;
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        let s2_u = |dest: FieldMask, ft: u8, fs: u8, op2: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | ((op2 >> 2) << 6)
                | 0x3C
                | (op2 & 3)
        };
        let l_lqi_10_1 = (0x40u32 << 25)
            | (u32::from(FieldMask::XYZW.0) << 21)
            | (10u32 << 16)
            | (1u32 << 11)
            | (0x0Du32 << 6)
            | 0x3C;
        let l_sqi_12_2 = (0x40u32 << 25)
            | (u32::from(FieldMask::XYZW.0) << 21)
            | (2u32 << 16)
            | (12u32 << 11)
            | (0x0Du32 << 6)
            | 0x3D;
        // MR32.xyzw vf11, vf11 (lower special2 op2=0x31)
        let l_mr32_11 = (0x40u32 << 25)
            | (u32::from(FieldMask::XYZW.0) << 21)
            | (11u32 << 16)
            | (11u32 << 11)
            | (0x0Cu32 << 6)
            | 0x3D;
        // B +2 (from pc=5 -> pc_after=6 -> target=8)
        let l_b_to_8 = (0x20u32 << 25) | 2u32;
        let l_sub_vi3_1 = (0x09u32 << 25) | (3u32 << 16) | (3u32 << 11) | 1u32;
        // IBNE vi03, vi00, -10 (from pc=9 -> pc_after=10 -> target=0)
        let l_ibne_to_0 = (0x29u32 << 25) | (3u32 << 11) | ((-10i16 as u16) & 0x07FF) as u32;

        let prog: &[(u32, u32)] = &[
            (u_nop, l_lqi_10_1),                                   // [0] LQI vf10, (vi01++)
            (s2_u(FieldMask::XYZW, 10, 1, 0x18), l_nop),           // [1] MULAx ACC, vf01, vf10x
            (s2_u(FieldMask::XYZW, 10, 2, 0x09), l_nop),           // [2] MADDAy ACC, vf02, vf10y
            (s1_u(FieldMask::XYZW, 10, 3, 11, 0x0A), l_nop), // [3] MADDz vf11, vf03, vf10z (populates Xmm6=vf11)
            (s1_u(FieldMask::XYZW, 1, 11, 12, 0x28), l_mr32_11), // [4] ADD vf12, vf11, vf01 | MR32 vf11, vf11 (invalidates Xmm6)
            (s1_u(FieldMask::XYZW, 11, 12, 12, 0x2B), l_b_to_8), // [5] MAX vf12, vf12, vf11 | B 8 (direct link to block @ 8)
            (u_nop, l_nop),                                      // [6] delay slot
            (u_nop, l_nop),                                      // [7] skipped
            (s1_u(FieldMask::XYZW, 1, 12, 12, 0x28), l_sub_vi3_1), // [8] ADD vf12, vf12, vf01 | ISUBIU vi03, 1
            (u_nop, l_ibne_to_0), // [9] IBNE vi03, vi00, 0 (direct link back to block @ 0)
            (u_nop, l_sqi_12_2),  // [10] delay slot: SQI vf12, (vi02++)
            (u_nop_e, l_nop),     // [11] NOP[E]
            (u_nop, l_nop),       // [12] delay slot
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        vu_i.catch_up(200);
        jit.catch_up(&mut vu_j, 200);
        assert_eq!(vu_j.data[4 * 16..7 * 16], vu_i.data[4 * 16..7 * 16]);
        assert_eq!(vu_j.vf[11], vu_i.vf[11]);
        assert_eq!(vu_j.vf[12], vu_i.vf[12]);
        assert_eq!(jit.stats().interp_cycles, 0);

        // Mutate microprogram (bumps `code_gen`) and verify `invalidate_all()` clears
        // all direct `jmp rel32` links cleanly and matches the interpreter again.
        vu_i.vi[1] = 0;
        vu_i.vi[2] = 4;
        vu_i.vi[3] = 2;
        vu_j.vi[1] = 0;
        vu_j.vi[2] = 4;
        vu_j.vi[3] = 2;
        vu_i.write_micro_pair(8, s1_u(FieldMask::XYZW, 2, 12, 12, 0x2C), l_sub_vi3_1); // SUB vf12, vf12, vf02
        vu_j.write_micro_pair(8, s1_u(FieldMask::XYZW, 2, 12, 12, 0x2C), l_sub_vi3_1);
        vu_i.start_micro(0);
        vu_j.start_micro(0);
        vu_i.catch_up(400);
        jit.catch_up(&mut vu_j, 400);
        assert_eq!(vu_j.data[4 * 16..6 * 16], vu_i.data[4 * 16..6 * 16]);
        assert_eq!(vu_j.vf[12], vu_i.vf[12]);
        assert_eq!(jit.stats().flushes, 0);
    }

    #[test]
    fn vu1_jit_mac_flags_4_cycle_latency_fmand_fmeq_fmor_and_dead_elision_match_interpreter() {
        // Exercises 4-cycle FMAC MAC flag latency, inline FMAND/FMEQ/FMOR,
        // partial-mask Z/S bits, intra-block dead-MAC elision, and cross-block
        // pending MAC carry-over (including across mid-run slice boundaries).
        let mut vu_i = Vu::new(Unit::Vu1);
        vu_i.vf[1] = [f(-2.0), f(0.0), f(3.0), f(-0.0)];
        vu_i.vf[2] = [f(1.0), f(0.0), f(-3.0), f(0.0)];
        vu_i.vf[3] = [f(5.0), f(-4.0), f(0.0), f(2.0)];
        vu_i.vi[2] = 0x00FF; // full Z/S mask
        vu_i.vi[3] = 0x00C0; // S_x | S_y mask (THPS3 clipper pattern)
        vu_i.vi[4] = 0x0052; // expected MAC for SUB.xyzw vf1, vf2: [-3, 0, +6, -0] -> Sx=0x80, Sw=0x10, Zy=0x04, Zw=0x01 -> 0x95

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let l_nop = 0x8000_033Cu32;
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        // FMAND it, is -> op7 = 0x1A
        let l_fmand = |it: u32, is: u32| -> u32 { (0x1Au32 << 25) | (it << 16) | (is << 11) };
        // FMEQ it, is -> op7 = 0x18
        let l_fmeq = |it: u32, is: u32| -> u32 { (0x18u32 << 25) | (it << 16) | (is << 11) };
        // FMOR it, is -> op7 = 0x1B
        let l_fmor = |it: u32, is: u32| -> u32 { (0x1Bu32 << 25) | (it << 16) | (is << 11) };
        // B +1 (from pc=7 -> pc_after=8 -> target=9)
        let l_b_skip1 = (0x20u32 << 25) | 1u32;

        let prog: &[(u32, u32)] = &[
            // [0] Dead FMAC (overwritten by [1] before any FM* read)
            (s1_u(FieldMask::XYZW, 1, 3, 10, 0x28), l_nop),
            // [1] ADD.xyzw vf11, vf1, vf2 = [-1.0, 0.0, 0.0, 0.0] -> Z=y,z,w(0x7), S=x(0x80) -> MAC=0x87 (ready at [5])
            (s1_u(FieldMask::XYZW, 2, 1, 11, 0x28), l_nop),
            // [2] SUB.xy vf12, vf1, vf3 = [-7.0, +4.0, -, -] -> S=x(0x80), Z=0 -> MAC=0x80 (ready at [6])
            (s1_u(FieldMask(0xC), 3, 1, 12, 0x2C), l_nop),
            // [3] FMAND at cycle 3 (too early for [1] -> reads initial MAC=0)
            (u_nop, l_fmand(5, 2)),
            // [4] NOP
            (u_nop, l_nop),
            // [5] FMAND vi6, vi2 (reads [1]'s MAC=0x87); also SUB.y vf13, vf3, vf1 = [-4.0] -> S=y(0x40) (ready at [9] across branch!)
            (s1_u(FieldMask::Y, 1, 3, 13, 0x2C), l_fmand(6, 2)),
            // [6] FMEQ vi7, vi3 (reads [2]'s MAC=0x80 vs vi3=0xC0 -> 0); FMOR tests below
            (u_nop, l_fmeq(7, 3)),
            // [7] B +1 -> jumps to [9] (block boundary right while [5]'s MAC is still in flight!)
            (u_nop, l_b_skip1),
            // [8] delay slot: FMOR vi8, vi3 (still sees [2]'s MAC=0x80 -> 0x80 | 0xC0 = 0xC0)
            (u_nop, l_fmor(8, 3)),
            // [9] Block 2 entry: FMAND vi9, vi3 (now [5]'s MAC=0x40 has committed -> 0x40 & 0xC0 = 0x40!)
            (u_nop, l_fmand(9, 3)),
            // [10] FMEQ vi10, vi9 (0x40 == 0x40 -> 1!)
            (u_nop, l_fmeq(10, 9)),
            // [11] NOP[E]
            (u_nop_e, l_nop),
            // [12] delay slot
            (u_nop, l_nop),
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        // Split execution mid-flight across the 4-cycle FIFO and branch boundary.
        for &target in &[4u64, 7, 10, 40] {
            vu_i.catch_up(target);
            jit.catch_up(&mut vu_j, target);
        }
        assert_eq!(vu_j.vi[5], 0x0000);
        assert_eq!(vu_j.vi[6], 0x0087);
        assert_eq!(vu_j.vi[7], 0x0000);
        assert_eq!(vu_j.vi[8], 0x00C0);
        assert_eq!(vu_j.vi[9], 0x0040);
        assert_eq!(vu_j.vi[10], 0x0001);
        assert_eq!(vu_j.vi, vu_i.vi);
        assert_eq!(vu_j.vf[10..14], vu_i.vf[10..14]);
        assert_eq!(vu_j.mac_flags, vu_i.mac_flags);
        assert_eq!(jit.stats().interp_cycles, 0);
    }

    #[test]
    fn vu0_jit_mac_and_status_sticky_flags_match_interpreter() {
        // VU0 external EE `CFC2` can observe both `mac_flags` and sticky `status_flags`
        // after micro-mode completes (including MAC updates committed during post-E-bit drain).
        let mut vu_i = Vu::new(Unit::Vu0);
        vu_i.vf[1] = [f(-1.0), f(2.0), f(3.0), f(4.0)];
        vu_i.vf[2] = [f(1.0), f(2.0), f(3.0), f(4.0)];
        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let l_nop = 0x8000_033Cu32;
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        let prog: &[(u32, u32)] = &[
            // [0] ADD.xyzw vf3, vf1, vf2 = [0.0, 4.0, 6.0, 8.0] -> Z=x(0x8), S=0 -> sets sticky ZS!
            (s1_u(FieldMask::XYZW, 2, 1, 3, 0x28), l_nop),
            // [1] SUB.x vf4, vf1, vf2 = [-2.0] -> Z=0, S=x(0x80) -> sets sticky SS!
            (s1_u(FieldMask::X, 2, 1, 4, 0x2C), l_nop),
            // [2] ADD.xyzw vf5, vf2, vf2 = [2.0, 4.0, 6.0, 8.0] -> MAC=0 (clears cur Z/S, keeps sticky ZS|SS!)
            (s1_u(FieldMask::XYZW, 2, 2, 5, 0x28), l_nop),
            // [3] NOP[E]
            (u_nop_e, l_nop),
            // [4] delay slot
            (u_nop, l_nop),
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        let mut jit = VuJit::new(Unit::Vu0).expect("VuJit initializes");
        vu_i.catch_up(20);
        jit.catch_up(&mut vu_j, 20);
        assert_eq!(vu_j.mac_flags, vu_i.mac_flags);
        assert_eq!(vu_j.status_flags, vu_i.status_flags);
        // Cur Z=0, S=0; sticky ZS (bit 6 = 0x40) | SS (bit 7 = 0x80) = 0x00C0.
        assert_eq!(vu_j.mac_flags, 0x0000);
        assert_eq!(vu_j.status_flags, 0x00C0);
        assert_eq!(jit.stats().interp_cycles, 0);
    }

    #[test]
    fn vu1_jit_waitq_fast_forward_commits_mac_before_fmand_in_ebit_block() {
        // Exercises an E-bit VU1 block (`exit_reaches_mac == false`) where `WAITQ`
        // fast-forwards `R13` mid-block so an FMAC < 4 pairs before `FMAND` commits
        // before `FMAND` executes, tested both uninterrupted and with a mid-WAITQ
        // slice limit (`stall_limit_exits`).
        let mut vu_i = Vu::new(Unit::Vu1);
        vu_i.vf[1] = [f(-2.0), f(3.0), f(0.0), f(4.0)];
        vu_i.vf[2] = [f(1.0), f(-5.0), f(0.0), f(2.0)];
        vu_i.vi[2] = 0x00FF;

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let l_nop = 0x8000_033Cu32;
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        // DIV Q, vf00w, vf02w (7-cycle FDIV latency): special2 op2=0x38, fs=0(w), ft=2(w)
        let l_div =
            (0x40u32 << 25) | (3u32 << 23) | (3u32 << 21) | (2u32 << 16) | (0x0Eu32 << 6) | 0x3C;
        // WAITQ: special2 op2=0x3B
        let l_waitq = (0x40u32 << 25) | (0x0Eu32 << 6) | 0x3F;
        // FMAND vi5, vi2
        let l_fmand_5_2 = (0x1Au32 << 25) | (5u32 << 16) | (2u32 << 11);

        let prog: &[(u32, u32)] = &[
            (u_nop, l_div), // [0] DIV Q, vf00w, vf02w (ready at cycle 7)
            (s1_u(FieldMask::XYZW, 2, 1, 3, 0x28), l_nop), // [1] ADD vf3, vf1, vf2 = [-1, -2, 0, 6]
            (s1_u(FieldMask(0xC), 1, 2, 4, 0x2C), l_nop), // [2] SUB.xy vf4, vf2, vf1 = [+3, -8] -> S_y (0x40) (ready at cycle 6)
            (u_nop, l_waitq), // [3] WAITQ stalls cycles 3..7 -> commits [1] & [2] before [4]!
            (u_nop, l_fmand_5_2), // [4] FMAND vi5, vi2 (only 2 pairs after [2], must see 0x40!)
            (u_nop_e, l_nop), // [5] NOP[E]
            (u_nop, l_nop),   // [6] delay slot
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);

        // Case 1: full uninterrupted run (tests mid-block `WAITQ` fast-forward).
        let mut vu_i1 = vu_i.clone();
        let mut vu_j1 = vu_i.clone();
        let mut jit1 = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        vu_i1.catch_up(40);
        jit1.catch_up(&mut vu_j1, 40);
        assert_eq!(vu_j1.vi[5], 0x0040);
        assert_eq!(vu_j1.vi, vu_i1.vi);
        assert_eq!(jit1.stats().interp_cycles, 0);

        // Case 2: split right inside `WAITQ` (`target = 5` hits `stall_limit_exits`).
        let mut vu_i2 = vu_i.clone();
        let mut vu_j2 = vu_i;
        let mut jit2 = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        for &target in &[5u64, 40] {
            vu_i2.catch_up(target);
            jit2.catch_up(&mut vu_j2, target);
        }
        assert_eq!(vu_j2.vi[5], 0x0040);
        assert_eq!(vu_j2.vi, vu_i2.vi);
        assert_eq!(jit2.stats().interp_cycles, 0);
    }

    #[test]
    fn vu_jit_never_overshoots_cycle_limit_and_matches_interpreter_step_by_step() {
        // Exercises regular blocks chaining into `short_dispatch` step-checked tail
        // blocks across prime-sized slices (3, 5, 7 cycles), verifying `vu.at <= to`
        // strictly at every boundary with zero interpreter fallback and bit-exact
        // VF/VI/ACC/MAC parity.
        let mut vu_i = Vu::new(Unit::Vu1);
        vu_i.vf[1] = [f(1.5), f(-2.0), f(3.0), f(4.0)];
        vu_i.vf[2] = [f(0.5), f(1.0), f(-1.5), f(2.0)];
        vu_i.vi[1] = 6; // loop iterations
        vu_i.vi[2] = 0x00FF;

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let l_nop = 0x8000_033Cu32;
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        // IADDI vi1, vi1, -1 (it=1, is=1, imm5=-1)
        let l_dec_vi1 = (0x40u32 << 25) | (1u32 << 16) | (1u32 << 11) | (0x1Fu32 << 6) | 0x32;
        // IBNE vi1, vi0, -6 (jumps from pair 5 back to pair 0)
        let l_ibne_m6 = (0x29u32 << 25) | (1u32 << 11) | ((-6i16 as u16) as u32 & 0x07FF);
        // FMAND vi5, vi2
        let l_fmand_5_2 = (0x1Au32 << 25) | (5u32 << 16) | (2u32 << 11);

        let prog: &[(u32, u32)] = &[
            (s1_u(FieldMask::XYZW, 2, 1, 3, 0x28), l_nop), // [0] ADD vf3, vf1, vf2
            (s1_u(FieldMask::XYZW, 1, 2, 4, 0x2C), l_nop), // [1] SUB vf4, vf2, vf1
            (s1_u(FieldMask::XYZW, 2, 1, 5, 0x28), l_nop), // [2] ADD vf5, vf1, vf2
            (u_nop, l_nop),                                // [3] NOP
            (u_nop, l_dec_vi1),                            // [4] IADDI vi1, vi1, -1
            (u_nop, l_ibne_m6),                            // [5] IBNE vi1, vi0, -> [0]
            (u_nop, l_fmand_5_2),                          // [6] delay slot: FMAND vi5, vi2
            (u_nop_e, l_nop),                              // [7] NOP[E]
            (u_nop, l_nop),                                // [8] delay slot
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);

        let mut vu_j = vu_i.clone();
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        let slices = [3u64, 5, 7, 3, 4, 1, 2, 5, 7, 11, 20];
        let mut cursor = 0u64;
        for &step in &slices {
            cursor += step;
            vu_i.catch_up(cursor);
            jit.catch_up(&mut vu_j, cursor);
            assert!(
                vu_j.at <= cursor,
                "VU JIT overshot limit: vu.at={} > cursor={cursor}",
                vu_j.at
            );
            assert_eq!(vu_j.at, vu_i.at);
            assert_eq!(vu_j.tpc, vu_i.tpc);
            assert_eq!(vu_j.running, vu_i.running);
            assert_eq!(vu_j.branch_pending, vu_i.branch_pending);
            if vu_j.branch_pending {
                assert_eq!(vu_j.branch_target, vu_i.branch_target);
            }
            assert_eq!(vu_j.vi, vu_i.vi);
            assert_eq!(vu_j.vf, vu_i.vf);
            assert_eq!(vu_j.mac_flags, vu_i.mac_flags);
        }
        assert!(!vu_j.running);
        assert_eq!(jit.stats().interp_cycles, 0);
    }

    #[test]
    fn vu_jit_fdiv_stall_near_limit_and_in_delay_slot_never_overshoots() {
        // Tests FDIV `WAITQ` both mid-block and inside a branch delay slot when
        // `fdiv_ready_at < to < fdiv_ready_at + remaining_cycles`, asserting strict
        // `vu.at <= to` and bit-exact parity across every slice.
        let mut vu_i = Vu::new(Unit::Vu1);
        vu_i.vf[1] = [f(10.0), f(20.0), f(30.0), f(2.0)];
        vu_i.vf[2] = [f(1.0), f(1.0), f(1.0), f(4.0)];
        vu_i.vi[1] = 2;

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let l_nop = 0x8000_033Cu32;
        // DIV Q, vf01w (2.0), vf02w (4.0) => Q = 0.5, 7 cycles.
        let l_div = (0x40u32 << 25)
            | (3u32 << 23)
            | (3u32 << 21)
            | (2u32 << 16)
            | (1u32 << 11)
            | (0x0Eu32 << 6)
            | 0x3C;
        let l_waitq = (0x40u32 << 25) | (0x0Eu32 << 6) | 0x3F;
        // IADDI vi1, vi1, -1 (it=1, is=1, imm5=-1)
        let l_dec_vi1 = (0x40u32 << 25) | (1u32 << 16) | (1u32 << 11) | (0x1Fu32 << 6) | 0x32;
        // IBNE vi1, vi0, -4 (jumps from pair 3 back to pair 0)
        let l_ibne_m4 = (0x29u32 << 25) | (1u32 << 11) | ((-4i16 as u16) as u32 & 0x07FF);
        // MULq.xyzw vf3, vf1, Q (funct 0x1C)
        let u_mulq = (u32::from(FieldMask::XYZW.0) << 21) | (1u32 << 11) | (3u32 << 6) | 0x1C;

        let prog: &[(u32, u32)] = &[
            (u_nop, l_div),     // [0] DIV Q, vf1w, vf2w (ready at cycle +7)
            (u_nop, l_nop),     // [1]
            (u_nop, l_dec_vi1), // [2] vi1 -= 1
            (u_nop, l_ibne_m4), // [3] IBNE vi1, vi0, -> [0]
            (u_mulq, l_waitq),  // [4] delay slot: WAITQ + MULq vf3, vf1, Q!
            (u_nop_e, l_nop),   // [5] NOP[E]
            (u_nop, l_nop),     // [6] delay slot
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);

        let mut vu_j = vu_i.clone();
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        // Stop right inside delay-slot WAITQ stall (at cycle 6), then just past
        // fdiv_ready_at (at cycle 8), then run to completion.
        for &target in &[6u64, 8, 12, 16, 40] {
            vu_i.catch_up(target);
            jit.catch_up(&mut vu_j, target);
            assert!(
                vu_j.at <= target,
                "VU JIT overshot limit: vu.at={} > target={target}",
                vu_j.at
            );
            assert_eq!(vu_j.at, vu_i.at);
            assert_eq!(vu_j.tpc, vu_i.tpc);
            assert_eq!(vu_j.q, vu_i.q);
            assert_eq!(vu_j.vf[3], vu_i.vf[3]);
            assert_eq!(vu_j.vi, vu_i.vi);
            assert_eq!(vu_j.branch_pending, vu_i.branch_pending);
        }
        assert!(!vu_j.running);
        assert_eq!(vu_j.vf[3], [f(5.0), f(10.0), f(15.0), f(1.0)]);
    }

    #[test]
    fn vu1_jit_multi_program_cache_avoids_flush_on_mpg_swap() {
        // Simulates repeated `VIF1 MPG` shader swaps across 3 distinct VU1
        // microprograms and verifies content-hashed caching hits with zero
        // code-cache flushes or recompilation after warmup.
        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let l_nop = 0x8000_033Cu32;
        let l_iaddiu = |it: u32, imm: u32| -> u32 { (0x08u32 << 25) | (it << 16) | (imm & 0x7FFF) };

        let load_prog = |vu: &mut Vu, imm: u32| {
            vu.write_micro_pair(0, u_nop, l_iaddiu(1, imm));
            vu.write_micro_pair(1, u_nop_e, l_nop);
            vu.write_micro_pair(2, u_nop, l_nop);
            vu.start_micro(0);
        };

        let mut vu_i = Vu::new(Unit::Vu1);
        let mut vu_j = Vu::new(Unit::Vu1);
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        let mut cursor = 0u64;
        let mut blocks_after_warmup = 0u64;

        for round in 0..8u32 {
            for imm in [11u32, 29, 73] {
                load_prog(&mut vu_i, imm);
                load_prog(&mut vu_j, imm);
                cursor += 16;
                vu_i.catch_up(cursor);
                jit.catch_up(&mut vu_j, cursor);
                assert_eq!(vu_j.vi[1], imm as u16);
                assert_eq!(vu_j.vi, vu_i.vi);
                assert!(!vu_j.running);
            }
            if round == 0 {
                blocks_after_warmup = jit.stats().blocks_compiled;
            }
        }
        assert_eq!(jit.stats().flushes, 0);
        assert_eq!(jit.stats().blocks_compiled, blocks_after_warmup);
        assert_eq!(jit.stats().interp_cycles, 0);
    }

    #[test]
    fn vu1_jit_efu_waitp_mfp_and_back_to_back_writeback_match_interpreter() {
        // Tests VU1 EFU (`ESADD` latency 11, `ERLENG` latency 24), early `MFP`
        // reading old `P`, `WAITP` stalling 1 cycle less than latency, back-to-back
        // EFU on the writeback cycle (`commit_writeback`), and mid-stall slicing.
        let mut vu_i = Vu::new(Unit::Vu1);
        vu_i.vf[1] = [f(3.0), f(4.0), f(0.0), f(1.0)]; // ESADD = 25.0, ERLENG = 0.2
        vu_i.vf[2] = [f(1.0), f(2.0), f(2.0), f(1.0)]; // ESADD = 9.0
        vu_i.p = f(77.0);

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let l_nop = 0x8000_033Cu32;
        // Special2 lower encoding: op1=0x40 (bits 31..25), dest=bits 24..21,
        // ft=bits 20..16, fs=bits 15..11, op_hi=bits 10..6, 0x3C | op_lo.
        let l_s2 = |dest: u32, ft: u32, fs: u32, op2: u32| -> u32 {
            (0x40u32 << 25)
                | (dest << 21)
                | (ft << 16)
                | (fs << 11)
                | (((op2 >> 2) & 0x1F) << 6)
                | 0x3C
                | (op2 & 3)
        };
        let l_esadd_vf1 = l_s2(0, 0, 1, 0x70); // ESADD P, vf1 (11 cycles)
        let l_esadd_vf2 = l_s2(0, 0, 2, 0x70); // ESADD P, vf2 (11 cycles)
        let l_erleng_vf1 = l_s2(0, 0, 1, 0x73); // ERLENG P, vf1 (24 cycles)
        let l_waitp = l_s2(0, 0, 0, 0x7B); // WAITP
        let l_mfp = |ft: u32| l_s2(0xF, ft, 0, 0x64); // MFP.xyzw vf[ft], P

        let prog: &[(u32, u32)] = &[
            (u_nop, l_esadd_vf1),  // [0] start ESADD(vf1)=25.0 (ready at cycle 11)
            (u_nop, l_mfp(3)),     // [1] early MFP -> must read old P = 77.0
            (u_nop, l_waitp),      // [2] WAITP stalls cycles 2..10, issues at cycle 10
            (u_nop, l_mfp(4)),     // [3] MFP at cycle 11 -> must read 25.0
            (u_nop, l_esadd_vf2),  // [4] start ESADD(vf2)=9.0 (ready at cycle 23)
            (u_nop, l_erleng_vf1), // [5] back-to-back EFU stalls until writeback cycle 22,
            //     commits 9.0 into P, then starts ERLENG(vf1)=0.2 (ready at 46)
            (u_nop, l_mfp(5)), // [6] early MFP -> must see committed 9.0!
            (u_nop, l_waitp),  // [7] WAITP stalls until cycle 45
            (u_nop, l_mfp(6)), // [8] MFP at cycle 46 -> must see ERLENG(vf1)
            (u_nop_e, l_nop),  // [9] NOP[E]
            (u_nop, l_nop),    // [10] delay slot
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);

        let mut vu_j = vu_i.clone();
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        for &target in &[5u64, 11, 18, 23, 35, 45, 60] {
            vu_i.catch_up(target);
            jit.catch_up(&mut vu_j, target);
            assert!(vu_j.at <= target);
            assert_eq!(vu_j.at, vu_i.at);
            assert_eq!(vu_j.tpc, vu_i.tpc);
            assert_eq!(vu_j.p, vu_i.p);
            assert_eq!(vu_j.efu, vu_i.efu);
            assert_eq!(vu_j.vf[3..=6], vu_i.vf[3..=6]);
        }
        assert!(!vu_j.running);
        assert_eq!(vu_j.vf[3], [f(77.0); 4]);
        assert_eq!(vu_j.vf[4], [f(25.0); 4]);
        assert_eq!(vu_j.vf[5], [f(9.0); 4]);
        assert_eq!(vu_j.vf[6], vu_i.vf[6]);
        assert_eq!(jit.stats().interp_cycles, 0);
    }

    #[test]
    fn vu1_fast_math_inline_efu_matches_interpreter() {
        let mut vu_i = Vu::new(Unit::Vu1);
        vu_i.vf[1] = [f(3.0), f(4.0), f(12.0), f(-5.0)]; // x^2+y^2+z^2=169, len=13, sum=14
        // Negative, +0.0, -0.0, and PS2 -MAX (`exp == 0xFF`) inputs.
        vu_i.vf[2] = [f(-9.0), f(0.0), 0x8000_0000, 0xFFFF_FFFF];

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let l_nop = 0x8000_033Cu32;
        let l_s2 = |dest: u32, ft: u32, fs: u32, op2: u32| -> u32 {
            (0x40u32 << 25)
                | (dest << 21)
                | (ft << 16)
                | (fs << 11)
                | (((op2 >> 2) & 0x1F) << 6)
                | 0x3C
                | (op2 & 3)
        };
        let l_waitp = l_s2(0, 0, 0, 0x7B);
        let l_mfp = |ft: u32| l_s2(0xF, ft, 0, 0x64);

        let prog: &[(u32, u32)] = &[
            (u_nop, l_s2(0, 0, 1, 0x70)), // ESADD(vf1) = 169
            (u_nop, l_waitp),
            (u_nop, l_mfp(3)),
            (u_nop, l_s2(0, 0, 1, 0x71)), // ERSADD(vf1) = 1/169
            (u_nop, l_waitp),
            (u_nop, l_mfp(4)),
            (u_nop, l_s2(0, 0, 1, 0x72)), // ELENG(vf1) = 13
            (u_nop, l_waitp),
            (u_nop, l_mfp(5)),
            (u_nop, l_s2(0, 0, 1, 0x73)), // ERLENG(vf1) = 1/13
            (u_nop, l_waitp),
            (u_nop, l_mfp(6)),
            (u_nop, l_s2(0, 0, 1, 0x76)), // ESUM(vf1) = 14
            (u_nop, l_waitp),
            (u_nop, l_mfp(7)),
            (u_nop, l_s2(0, 0, 2, 0x78)), // ESQRT(|-9|) = 3
            (u_nop, l_waitp),
            (u_nop, l_mfp(8)),
            (u_nop, l_s2(0, 0, 2, 0x79)), // ERSQRT(|-9|) = 1/3
            (u_nop, l_waitp),
            (u_nop, l_mfp(9)),
            (u_nop, l_s2(0, 0, 2, 0x7A)), // ERCPR(-9) = -1/9
            (u_nop, l_waitp),
            (u_nop, l_mfp(10)),
            (u_nop, l_s2(1, 0, 2, 0x7A)), // ERCPR(+0.0) = +FLT_MAX (fsf=Y)
            (u_nop, l_waitp),
            (u_nop, l_mfp(11)),
            (u_nop, l_s2(1, 0, 2, 0x79)), // ERSQRT(+0.0) = +FLT_MAX (fsf=Y)
            (u_nop, l_waitp),
            (u_nop, l_mfp(12)),
            (u_nop, l_s2(2, 0, 2, 0x7A)), // ERCPR(-0.0) = -FLT_MAX (fsf=Z)
            (u_nop, l_waitp),
            (u_nop, l_mfp(13)),
            (u_nop, l_s2(3, 0, 2, 0x7A)), // ERCPR(0xFFFF_FFFF) = -0.0 (fsf=W)
            (u_nop, l_waitp),
            (u_nop, l_mfp(14)),
            (u_nop, l_s2(3, 0, 2, 0x78)), // ESQRT(|0xFFFF_FFFF|) = sqrt(FLT_MAX) (fsf=W)
            (u_nop, l_waitp),
            (u_nop, l_mfp(15)),
            (u_nop_e, l_nop),
            (u_nop, l_nop),
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        while vu_i.running {
            vu_i.step_one_cycle();
        }
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        jit.set_fast_math(true);
        jit.catch_up(&mut vu_j, vu_i.at);
        assert!(!vu_j.running, "VU1 must halt by interpreter completion cycle");
        assert_eq!(jit.stats().interp_cycles, 0);
        for reg in 3..=10usize {
            let a = vu_j.vf[reg][0];
            let b = vu_i.vf[reg][0];
            let ulp = a.abs_diff(b);
            assert!(
                ulp <= 2,
                "vf[{reg}] fast-math EFU diverged: jit={a:#010x} ({}) vs interp={b:#010x} ({})",
                f32::from_bits(a),
                f32::from_bits(b)
            );
        }
        // Zero-input EFU clamps to finite IEEE `±FLT_MAX` (never IEEE NaN `0x7FFF_FFFF`).
        assert_eq!(vu_j.vf[11][0], 0x7F7F_FFFF, "ERCPR(+0.0) must return +FLT_MAX");
        assert_eq!(vu_j.vf[12][0], 0x7F7F_FFFF, "ERSQRT(+0.0) must return +FLT_MAX");
        assert_eq!(vu_j.vf[13][0], 0xFF7F_FFFF, "ERCPR(-0.0) must return -FLT_MAX");
        // Negative PS2 `exp == 0xFF` reciprocal underflows to signed `-0.0` (not `+FLT_MAX`).
        assert_eq!(vu_j.vf[14][0], 0x8000_0000, "ERCPR(-MAX) must return -0.0");
        assert!(
            f32::from_bits(vu_j.vf[15][0]).is_finite() && f32::from_bits(vu_j.vf[15][0]) > 1e19,
            "ESQRT(|-MAX|) must return finite sqrt(FLT_MAX), got {:#010x}",
            vu_j.vf[15][0]
        );
    }

    #[test]
    fn vu1_jit_writeback_preserves_interleaved_mac_and_clip_slots() {
        // Exercises exiting a VU1 JIT slice with all 4 `vu.fmac.flags` slots occupied
        // by interleaved MAC and CLIP updates (`rem = 1, 2, 3, 4`), then resuming across
        // a mid-drain slice boundary so neither MAC nor CLIP updates are ever dropped.
        let mut vu_i = Vu::new(Unit::Vu1);
        vu_i.vf[1] = [f(-2.0), f(0.0), f(3.0), f(1.0)]; // CLIP vs w=1 -> -x and +z out-of-bounds
        vu_i.vf[2] = [f(0.0), f(-5.0), f(0.0), f(1.0)]; // CLIP vs w=1 -> -y out-of-bounds
        vu_i.vf[3] = [f(1.0), f(-1.0), f(0.0), f(2.0)];
        vu_i.vi[2] = 0xFFFF;

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let u_add = |dest: u32, ft: u32, fs: u32, fd: u32| -> u32 {
            (dest << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x28
        };
        // CLIPw.xyz vf[fs], vf[ft]w (upper Special2: dest=0xE, op_hi=7, op_lo=3 -> 0x3F).
        let u_clip = |fs: u32, ft: u32| -> u32 {
            (0xEu32 << 21) | (ft << 16) | (fs << 11) | (7u32 << 6) | 0x3F
        };
        let l_nop = 0x8000_033Cu32;
        // FMAND vi[it], vi[is]: op1=0x1A -> forces `code_reads_mac = true`.
        let l_fmand = |it: u32, is: u32| -> u32 { (0x1Au32 << 25) | (it << 16) | (is << 11) };
        // FCGET vi[it]: op1=0x1C -> reads low 12 bits of CLIP.
        let l_fcget = |it: u32| -> u32 { (0x1Cu32 << 25) | (it << 16) };

        let prog: &[(u32, u32)] = &[
            // Cycles 0..3: interleaved MAC + CLIP filling all 4 4-cycle slots at t=4.
            (u_add(0xF, 3, 1, 4), l_nop), // [0] t=0: MAC due at 4 (rem=1)
            (u_clip(1, 1), l_nop),        // [1] t=1: CLIP due at 5 (rem=2)
            (u_add(0xF, 3, 2, 5), l_nop), // [2] t=2: MAC due at 6 (rem=3)
            (u_clip(2, 2), l_nop),        // [3] t=3: CLIP due at 7 (rem=4)
            // After slicing right at t=4 and t=6, read MAC & CLIP as each lands.
            (u_nop, l_fmand(5, 2)), // [4] vi5 reads [0]'s MAC (keeping [0] live!)
            (u_nop, l_fcget(6)),    // [5] vi6 reads [1]'s CLIP
            (u_nop, l_fmand(3, 2)), // [6] vi3 reads [2]'s MAC (keeping [2] live!)
            (u_nop, l_fcget(4)),    // [7] vi4 reads [3]'s CLIP
            (u_nop_e, l_nop),       // [8]
            (u_nop, l_nop),         // [9]
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);

        let mut vu_j = vu_i.clone();
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        for &target in &[4u64, 6, 8, 16] {
            vu_i.catch_up(target);
            jit.catch_up(&mut vu_j, target);
            assert_eq!(vu_j.at, vu_i.at);
            assert_eq!(vu_j.mac_flags, vu_i.mac_flags);
            assert_eq!(vu_j.clip_flags, vu_i.clip_flags);
            assert_eq!(vu_j.vi, vu_i.vi);
        }
        assert!(!vu_j.running);
        assert_ne!(vu_j.clip_flags, 0);
        assert_ne!(vu_j.mac_flags, 0);
        assert_eq!(vu_j.vi[3], vu_i.vi[3]);
        assert_eq!(vu_j.vi[4], vu_i.vi[4]);
        assert_eq!(jit.stats().interp_cycles, 0);
    }

    /// Random programs with a hazard in most pairs do what the interpreter does, and take its
    /// time: always as one block without FDIV, and else within 4 cycles.
    #[test]
    fn mac_flags_of_random_programs_match_the_interpreter() {
        let mut seed = 0x1234_5679u32;
        let mut rnd = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) % n
        };
        let mut read = 0;
        for case in 0..3000u32 {
            let mut vu_i = Vu::new(Unit::Vu1);
            vu_i.vf[1] = [f(-2.0), f(0.0), f(3.0), 0x8000_0001];
            vu_i.vf[2] = [f(1.0), f(-0.0), f(-3.0), f(4.0)];
            vu_i.vf[3] = [f(2.0), f(-4.0), f(3.0), f(-4.0)];
            vu_i.vf[4] = [0x0000_0001, f(5.0), f(-1.0), f(0.0)];
            vu_i.vi[1] = 3;
            vu_i.vi[2] = 0xFF;
            let nop = enc_u_nop(UpperCtrl::default());
            let count = 6 + rnd(26) as usize;
            for idx in 0..count {
                // The sources are never written, so that no pair waits for an FMAC.
                let (d, ft, fs) = (1 + rnd(15), 1 + rnd(4), 1 + rnd(4));
                let s1 = d << 21 | ft << 16 | fs << 11 | (10 + rnd(5)) << 6;
                let mut u = match rnd(5) {
                    0 => s1 | 0x28, // ADD
                    1 => s1 | 0x2C, // SUB
                    2 => s1 | 0x2A, // MUL
                    _ => nop,
                };
                let to = 5 + rnd(10);
                let l = match rnd(if case % 3 == 0 { 12 } else { 9 }) {
                    0 => 0x1A << 25 | to << 16 | 2 << 11,              // FMAND
                    1 => 0x1B << 25 | to << 16 | to << 11,             // FMOR
                    2 if idx + 4 < count => 0x20 << 25 | (1 + rnd(2)), // B
                    9 => 0x40 << 25 | 3 << 16 | 1 << 11 | 0x3BC,       // DIV
                    10 => 0x40 << 25 | 0x3BF,                          // WAITQ
                    _ => 0x8000_033C,
                };
                if idx + 1 == count {
                    u |= 1 << 30;
                }
                vu_i.write_micro_pair(idx, u, l);
            }
            if case % 2 != 0 {
                // IADDI vi1, vi1, -1; two pairs on, IBNE vi1, vi0, and a delay slot.
                let at = 2 + rnd(count as u32 - 5) as usize;
                let back = -(at as i32 + 1);
                let l_dec = 0x40u32 << 25 | 1 << 16 | 1 << 11 | 0x1F << 6 | 0x32;
                vu_i.write_micro_pair(at - 2, nop, l_dec);
                vu_i.write_micro_pair(at - 1, nop, 0x8000_033C);
                vu_i.write_micro_pair(at, nop, 0x29 << 25 | 1 << 11 | back as u32 & 0x7FF);
                vu_i.write_micro_pair(at + 1, nop, 0x8000_033C);
            }
            vu_i.start_micro(0);
            let start = vu_i.clone();
            vu_i.catch_up(2000);
            for slice in [2000, 1 + u64::from(rnd(23))] {
                let mut vu_j = start.clone();
                let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
                let mut to = 0;
                while to < 2000 {
                    to += slice;
                    jit.catch_up(&mut vu_j, to.min(2000));
                }
                assert_eq!(vu_j.running, vu_i.running, "case {case}, slice {slice}");
                assert_eq!((vu_j.vf, vu_j.vi), (vu_i.vf, vu_i.vi), "case {case}, slice {slice}");
            }
            read += usize::from(vu_i.vi[5..15].iter().any(|&v| v != 0));
        }
        assert!(read > 1500, "only {read} programs read a flag");
    }

    /// ps2tek, "Status Flags": a division sets I or D with its sticky bit when it ends, or
    /// clears both, and leaves the sticky bits.
    #[test]
    fn divisions_set_the_status_flags_as_in_the_interpreter() {
        const NOP: (u32, u32) = (0x0000_02FF, 0x8000_033C);
        // vf1 = (0, 1, -4, 0.0 with a sign)
        let values = [0, 0x3F80_0000, 0xC080_0000, 0x8000_0000];
        // Q = vf1[fsf] / vf1[ftf], the root of vf1[ftf], and vf1[fsf] / that root
        let operations = (0..16).flat_map(|n| [0x3BC, 0x3BD, 0x3BE].map(|op| (n, op)));
        let operations: Vec<u32> =
            operations.map(|(n, op)| 0x40 << 25 | n << 21 | 1 << 16 | 1 << 11 | op).collect();
        for unit in [Unit::Vu0, Unit::Vu1] {
            let mut seen = 0;
            for first in 0..operations.len() {
                let mut a = Vu::new(unit);
                a.vf[1] = values;
                // The second one ends after the first, and the last one is never waited for.
                for (i, k) in [0, 7, 20].into_iter().enumerate() {
                    let lower = operations[(first + k) % operations.len()];
                    a.write_micro_pair(i, NOP.0, lower);
                }
                a.write_micro_pair(3, NOP.0 | 1 << 30, NOP.1);
                a.write_micro_pair(4, NOP.0, NOP.1);
                a.start_micro(0);
                let mut b = a.clone();
                let mut jit = VuJit::new(unit).unwrap();
                for step in [3, 9, 5, 2, 3, 30] {
                    let to = b.at + step;
                    a.catch_up(to);
                    jit.catch_up(&mut b, to);
                    assert_eq!(b.at, a.at, "{unit:?} {first}");
                    assert_eq!((b.q, b.status_flags), (a.q, a.status_flags), "{unit:?} {first}");
                    assert_eq!(b.fdiv, a.fdiv, "{unit:?} {first}");
                    seen |= a.status_flags;
                }
                assert!(jit.stats().entries > 0);
            }
            assert_eq!(seen & 0xC30, 0xC30);
        }
    }

    #[test]
    fn stalls_for_fmac_results_match_the_interpreter() {
        let mut seed = 0x2545_F491u32;
        let mut rnd = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) % n
        };
        // Off, by: jumps, looped, sliced, with DIV and WAITQ.
        let (mut inexact, mut classes) = (0, [0; 12]);
        for case in 0..3000u32 {
            let mut vu_i = Vu::new(Unit::Vu1);
            vu_i.vf[1..8].fill([f(1.5), f(2.0), f(3.0), f(0.5)]);
            vu_i.vi[1] = 3;
            let count = 6 + rnd(18) as usize;
            for idx in 0..count {
                let vf = |x: u32| x + 1;
                let (d, ft, fs, fd) = (1 + rnd(15), vf(rnd(5)), vf(rnd(5)), vf(rnd(5)));
                let s1 = d << 21 | ft << 16 | fs << 11 | fd << 6;
                let nop = enc_u_nop(UpperCtrl::default());
                let mut u = match rnd(6) {
                    0 => s1 | 0x28,                               // ADD
                    1 => s1 | 0x2C,                               // SUB
                    2 => s1 | 0x2B,                               // MAX
                    3 => 0xE << 21 | ft << 16 | fs << 11 | 0x1FF, // CLIP
                    _ => nop,
                };
                let l = match rnd(9) {
                    0 => 0x40 << 25 | d << 21 | ft << 16 | fs << 11 | 0x33C, // MOVE
                    1 => 0x40 << 25 | d << 21 | ft << 16 | fs << 11 | 0x33D, // MR32
                    2 if case % 2 == 0 => 0x40 << 25 | ft << 16 | fs << 11 | 0x3BC, // DIV
                    3 if case % 2 == 0 => 0x40 << 25 | 0x3BF,                // WAITQ
                    4 => d << 21 | ft << 16 | 7,                             // LQ
                    5 => 0x01 << 25 | d << 21 | fs << 11 | 9,                // SQ
                    _ => 0x8000_033C,
                };
                if idx + 1 == count {
                    u |= 1 << 30;
                }
                vu_i.write_micro_pair(idx, u, l);
            }
            // A loop: IADDI vi1, vi1, -1; two pairs on, IBNE vi1, vi0.
            let l_dec = 0x40u32 << 25 | 1 << 16 | 1 << 11 | 0x1F << 6 | 0x32;
            let looped = case % 3 != 0 && case < 2000;
            if looped {
                let at = 2 + rnd(count as u32 - 5) as usize;
                let back = -(1 + at as i32 + 1);
                let nop = enc_u_nop(UpperCtrl::default());
                vu_i.write_micro_pair(at - 2, nop, l_dec);
                vu_i.write_micro_pair(at, nop, 0x29 << 25 | 1 << 11 | (back + 1) as u32 & 0x7FF);
            }
            // A jump over some pairs: JR vi2, or JALR vi3, vi2.
            let jumps = case >= 2000;
            if jumps {
                let at = rnd(count as u32 - 4);
                let l = [0x24 << 25, 0x25 << 25 | 3 << 16][rnd(2) as usize] | 2 << 11;
                vu_i.vi[2] = (at + 2 + rnd(count as u32 - at - 2)) as u16;
                vu_i.write_micro_pair(at as usize, enc_u_nop(UpperCtrl::default()), l);
            }
            vu_i.start_micro(0);
            let start = vu_i.clone();
            while vu_i.running {
                vu_i.step_one_cycle();
            }
            for slice in [400, 1 + u64::from(rnd(23))] {
                let mut vu_j = start.clone();
                let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
                let mut to = 0;
                while vu_j.running && to < 4000 {
                    to += slice;
                    jit.catch_up_until_cop2_ready_ex(&mut vu_j, to, false);
                }
                assert_eq!((vu_j.vf, vu_j.vi), (vu_i.vf, vu_i.vi), "case {case}");
                assert_eq!(vu_j.data, vu_i.data, "case {case}");
                let off = vu_j.at.abs_diff(vu_i.at);
                assert!(off <= 4, "case {case}, slice {slice}: {} not {}", vu_j.at, vu_i.at);
                if off != 0 {
                    inexact += 1;
                    classes[usize::from(jumps) * 8
                        + usize::from(looped) * 4
                        + usize::from(slice != 400) * 2
                        + usize::from(case % 2 == 0)] += 1;
                    let one_block = !looped && !jumps && slice == 400;
                    assert!(!one_block || case % 2 == 0, "case {case} has no DIV or WAITQ");
                }
            }
        }
        // The runs that take another time than the interpreter's:
        // - 9 whole runs without FDIV, loops and jumps. Where a block ends, the stall comes before
        //   the next three pairs and not between them, so a later pair counts from a write that
        //   came at another time. They are exact when the interpreter runs the pairs that wait.
        // - 36 runs in slices without FDIV. The same happens where a slice ends, but some of them
        //   stay off with the interpreter there; what else they lose is not known.
        // - 90 runs with FDIV, not traced one by one. The length of a wait for FDIV that began in
        //   an earlier block is not known when a block is compiled.
        // JR and JALR are in 30 of them, and in 581 if such a jump does not look at its target.
        assert!(inexact <= 135, "{inexact} of 6000 runs take another time: {classes:?}");
    }

    /// More blocks than fit, over and over, of programs that change places in memory: only a
    /// part of them goes at a time, and nothing leads to what is gone.
    #[test]
    fn a_full_memory_loses_one_part_at_a_time() {
        let mut seed = 0x6C07_8965u32;
        let mut rnd = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) % n
        };
        const PART: usize = 64 * 1024;
        let mut jit = VuJit::with_code_parts(Unit::Vu1, 3, PART).expect("VuJit initializes");
        let mut programs = Vec::new();
        for _ in 0..3 {
            let mut vu = Vu::new(Unit::Vu1);
            vu.vf[1..8].fill([f(1.5), f(-2.0), f(0.25), f(0.5)]);
            let count = 1200;
            for idx in 0..count {
                let (d, ft, fs, fd) = (1 + rnd(15), 1 + rnd(5), 1 + rnd(5), 1 + rnd(5));
                let s1 = d << 21 | ft << 16 | fs << 11 | fd << 6;
                let mut u = match rnd(4) {
                    0 => s1 | 0x28, // ADD
                    1 => s1 | 0x2C, // SUB
                    2 => s1 | 0x2B, // MAX
                    _ => enc_u_nop(UpperCtrl::default()),
                };
                let vi = 1 + rnd(3);
                let l = match rnd(8) {
                    0 if idx + 8 < count => 0x20 << 25 | (1 + rnd(5)), // B
                    // IBNE and IBEQ, over some pairs
                    1 if idx + 8 < count => 0x29 << 25 | vi << 11 | (1 + rnd(5)),
                    2 if idx + 8 < count => 0x28 << 25 | vi << 11 | (1 + rnd(5)),
                    3 => 0x40 << 25 | vi << 16 | vi << 11 | 1 << 6 | 0x32, // IADDI
                    4 => d << 21 | ft << 16 | rnd(64),                     // LQ
                    5 => 0x01 << 25 | d << 21 | fs << 11 | rnd(64),        // SQ
                    _ => 0x8000_033C,
                };
                if idx + 1 == count {
                    u |= 1 << 30;
                }
                vu.write_micro_pair(idx as usize, u, l);
            }
            programs.push(vu);
        }
        let mut before = jit.stats();
        for round in 0..60 {
            let n = rnd(3) as usize;
            let mut a = programs[n].clone();
            a.code_gen.0 = 1 + round;
            a.vi[1..4].fill(rnd(4) as u16);
            a.start_micro(0);
            let mut b = a.clone();
            while a.running {
                a.step_one_cycle();
            }
            while b.running {
                let to = b.at + 1 + u64::from(rnd(40));
                jit.catch_up_until_cop2_ready_ex(&mut b, to, false);
                let now = jit.stats();
                assert!(now.parts_dropped - before.parts_dropped <= 1, "round {round}");
                before = now;
            }
            assert_eq!((a.vf, a.vi), (b.vf, b.vi), "round {round}");
            assert_eq!(a.data, b.data, "round {round}");
        }
        assert_eq!(before.flushes, 0);
        assert!(before.parts_dropped > 20, "{}", before.parts_dropped);
    }

    /// More contents of the program memory than places for them: the one that was not run for
    /// longest gives its place away, and the others keep their code.
    #[test]
    fn a_new_program_takes_the_place_of_the_oldest() {
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        let mut run = |n: u16| {
            let mut vu = Vu::new(Unit::Vu1);
            // IADDIU vi1, vi0, n
            let l = 0x08 << 25 | 1 << 16 | u32::from(n);
            vu.write_micro_pair(0, enc_u_nop(UpperCtrl { e: true, ..Default::default() }), l);
            vu.write_micro_pair(1, enc_u_nop(UpperCtrl::default()), 0x8000_033C);
            vu.code_gen.0 = 100 + u64::from(n);
            vu.start_micro(0);
            jit.catch_up(&mut vu, 50);
            assert_eq!((vu.running, vu.vi[1]), (false, n));
            jit.stats()
        };
        let most = MAX_CACHED_PROGRAMS as u16;
        for n in 0..most {
            run(n);
        }
        let full = run(0).blocks_compiled;
        // It takes the place of program 1.
        assert_eq!(run(most).blocks_compiled, full + 1);
        assert_eq!(run(0).blocks_compiled, full + 1);
        assert_eq!(run(2).blocks_compiled, full + 1);
        let end = run(1);
        assert_eq!((end.blocks_compiled, end.flushes), (full + 2, 0));
    }

    #[test]
    fn vu0_fast_entry_handles_pending_hazards_mac_flags_and_matches_interpreter() {
        let mut jit = VuJit::new(Unit::Vu0).expect("VuJit initializes");
        let mut vu_ref = Vu::new(Unit::Vu0);
        // Microprogram 0 (TPC 0): exercises write-back VF+VI regalloc in a 3-iter loop
        // and ends with M+E so `run_to_end_with_release` and `take_exit_writes` both run.
        let add = |fd: u32, fs: u32, ft: u32, ctrl: UpperCtrl| {
            let mut w = (0xF << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x28;
            if ctrl.e {
                w |= 1 << 30;
            }
            if ctrl.m {
                w |= 1 << 29;
            }
            w
        };
        let mul =
            |fd: u32, fs: u32, ft: u32| (0xF << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x2A;
        let sub =
            |fd: u32, fs: u32, ft: u32| (0xF << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x2C;
        let nop_l = 0x8000_033Cu32;
        vu_ref.write_micro_pair(0, enc_u_nop(UpperCtrl::default()), (0x08 << 25) | (1 << 16) | 3);
        vu_ref.write_micro_pair(
            1,
            add(1, 1, 2, UpperCtrl::default()),
            (0x40 << 25) | (1 << 16) | (1 << 11) | (0x1F << 6) | 0x32,
        );
        vu_ref.write_micro_pair(2, mul(3, 1, 4), (0x29 << 25) | (1 << 11) | (0x7FE & 0x7FF));
        vu_ref.write_micro_pair(3, enc_u_nop(UpperCtrl::default()), nop_l);
        vu_ref.write_micro_pair(
            4,
            add(5, 3, 2, UpperCtrl { e: true, m: true, ..Default::default() }),
            nop_l,
        );
        vu_ref.write_micro_pair(5, sub(6, 5, 4), nop_l);
        // Microprogram 1 (TPC 48, slot 6): immediately reads vf06 (hazard overlap with prog 0).
        vu_ref.write_micro_pair(
            6,
            add(7, 6, 1, UpperCtrl { e: true, ..Default::default() }),
            nop_l,
        );
        vu_ref.write_micro_pair(7, enc_u_nop(UpperCtrl::default()), nop_l);
        vu_ref.vf[1] = [f(1.0), f(-2.0), f(0.5), f(4.0)];
        vu_ref.vf[2] = [f(0.25), f(0.5), f(-1.0), f(2.0)];
        vu_ref.vf[4] = [f(2.0), f(3.0), f(4.0), f(0.5)];
        vu_ref.code_gen.0 = 42;

        let mut vu_jit = vu_ref.clone();
        for _ in 0..2 {
            vu_ref.start_micro(0);
            vu_jit.start_micro(0);
            while vu_ref.running {
                vu_ref.step_one_cycle();
            }
            let limit = vu_jit.at + 200;
            jit.catch_up_until_cop2_ready_ex(&mut vu_jit, limit, false);
            assert_eq!(vu_jit.at, vu_ref.at, "prog 0 cycle count");
            assert_eq!(vu_jit.vf, vu_ref.vf, "prog 0 vf parity");
            assert_eq!(vu_jit.vi, vu_ref.vi, "prog 0 vi parity");
            assert_eq!(vu_jit.mac_flags, vu_ref.mac_flags, "prog 0 mac_flags");

            // Start prog 1 immediately (0 idle cycles) so prog 0's vf06 hazard & MAC flags are live.
            vu_ref.start_micro(48);
            vu_jit.start_micro(48);
            while vu_ref.running {
                vu_ref.step_one_cycle();
            }
            jit.catch_up(&mut vu_jit, vu_ref.at);
            assert_eq!(vu_jit.at, vu_ref.at, "prog 1 cycle count with live hazard");
            assert_eq!(vu_jit.vf, vu_ref.vf, "prog 1 vf parity");
            assert_eq!(vu_jit.mac_flags, vu_ref.mac_flags, "prog 1 mac_flags");
            assert_eq!(vu_jit.status_flags, vu_ref.status_flags, "prog 1 status_flags");
        }
    }

    #[test]
    fn vu0_release_at_end_no_mbit_and_min_commit_at_match_interpreter() {
        let mut jit = VuJit::new(Unit::Vu0).expect("VuJit initializes");
        let mut vu_ref = Vu::new(Unit::Vu0);
        let add = |fd: u32, fs: u32, ft: u32, ctrl: UpperCtrl| {
            let mut w = (0xF << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x28;
            if ctrl.e {
                w |= 1 << 30;
            }
            if ctrl.m {
                w |= 1 << 29;
            }
            w
        };
        let nop_l = 0x8000_033Cu32;
        // Single-block program with NO M-bit anywhere (ends at cycle +2).
        vu_ref.write_micro_pair(
            0,
            add(3, 1, 2, UpperCtrl { e: true, ..Default::default() }),
            nop_l,
        );
        vu_ref.write_micro_pair(1, add(4, 3, 2, UpperCtrl::default()), nop_l);
        vu_ref.vf[1] = [f(1.5), f(-3.0), f(0.25), f(2.0)];
        vu_ref.vf[2] = [f(0.5), f(1.0), f(0.75), f(-1.0)];
        vu_ref.code_gen.0 = 77;

        let mut vu_jit = vu_ref.clone();
        // Warm compilation first.
        vu_ref.start_micro(0);
        vu_jit.start_micro(0);
        vu_ref.catch_up(20);
        jit.catch_up(&mut vu_jit, 20);
        assert!(
            !jit.vu0_has_m_bit(&vu_jit),
            "program without M-bit must report vu0_has_m_bit=false"
        );
        assert_eq!(vu_jit.vf, vu_ref.vf);
        assert_eq!(vu_jit.mac_flags, vu_ref.mac_flags);
        assert_eq!(vu_jit.status_flags, vu_ref.status_flags);

        // Now run via `run_to_end_with_release_at` with `min_commit_at > end + 4`
        // so post-exit FMAC hazards and MAC flags commit directly at `min_commit_at`.
        vu_ref.start_micro(0);
        vu_jit.start_micro(0);
        while vu_ref.running {
            vu_ref.step_one_cycle();
        }
        let ref_end = vu_ref.at;
        let min_commit = vu_jit.at + 10;
        let limit = vu_jit.at + 50;
        vu_ref.catch_up(min_commit);
        let rel = jit
            .run_to_end_with_release_at(&mut vu_jit, 4, min_commit, limit)
            .expect("no-M-bit single-block program must use flat release_at_end");
        assert_eq!(
            rel, ref_end,
            "no-M-bit program releases at exact interpreter end (incl. FMAC stall)"
        );
        assert_eq!(vu_jit.at, min_commit);
        assert!(
            !vu_jit.fmac.is_active(),
            "FMAC hazards/flags must already be drained by min_commit"
        );
        assert_eq!(vu_jit.vf, vu_ref.vf);
        assert_eq!(vu_jit.mac_flags, vu_ref.mac_flags);
        assert_eq!(vu_jit.status_flags, vu_ref.status_flags);

        // After `invalidate_all()` (savestate reload), both `vu0_has_m_bit` and
        // `run_to_end_with_release_at` must match the warm cache identically.
        let mut vu_warm = vu_jit.clone();
        vu_warm.start_micro(0);
        let mut vu_cold = vu_warm.clone();
        let mut jit_cold = VuJit::new(Unit::Vu0).expect("VuJit initializes");
        jit_cold.invalidate_all();

        assert_eq!(
            jit_cold.vu0_has_m_bit(&vu_cold),
            jit.vu0_has_m_bit(&vu_warm),
            "cold-cache vu0_has_m_bit must match warm cache"
        );
        // Re-invalidate to also test cold `run_to_end_with_release_at` before any prior query.
        jit_cold.invalidate_all();
        let min_commit2 = vu_warm.at + 10;
        let limit2 = vu_warm.at + 50;
        let rel_warm = jit.run_to_end_with_release_at(&mut vu_warm, 4, min_commit2, limit2);
        let rel_cold = jit_cold.run_to_end_with_release_at(&mut vu_cold, 4, min_commit2, limit2);
        assert_eq!(rel_cold, rel_warm, "cold-cache release_at must match warm cache");
        assert!(rel_cold.is_some());
        assert_eq!(vu_cold.at, vu_warm.at);
        assert_eq!(vu_cold.running, vu_warm.running);
        assert_eq!(vu_cold.vf, vu_warm.vf);
        assert_eq!(vu_cold.mac_flags, vu_warm.mac_flags);
        assert_eq!(vu_cold.status_flags, vu_warm.status_flags);
    }

    #[test]
    fn vu0_release_at_end_allows_non_stalling_fdiv_and_rejects_late_or_stalling_fdiv() {
        let mut jit = VuJit::new(Unit::Vu0).expect("VuJit initializes");
        let nop_u = |ctrl: UpperCtrl| enc_u_nop(ctrl);
        let nop_l = 0x8000_033Cu32;
        // DIV Q, vf0.w, vf2.w (7 cycles)
        let div_l = (1u32 << 31) | (3 << 23) | (3 << 21) | (2 << 16) | 0x3BC;
        // MULq.xyzw vf3, vf1, Q
        let mulq_u = (0xF << 21) | (1 << 11) | (3 << 6) | 0x1C;
        // ADD.xyzw vf4, vf4, vf5
        let add_u = |fd: u32, fs: u32, ft: u32, ctrl: UpperCtrl| {
            let mut w = (0xF << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0x28;
            if ctrl.e {
                w |= 1 << 30;
            }
            if ctrl.m {
                w |= 1 << 29;
            }
            w
        };

        // 1) Non-stalling DIV at cycle 0 (ready at cycle 7), MULq at cycle 8,
        //    E+M at cycle 9, delay slot at cycle 10 -> eligible (releases at cycle 10).
        let mut vu_ref = Vu::new(Unit::Vu0);
        vu_ref.write_micro_pair(0, nop_u(UpperCtrl::default()), div_l);
        for i in 1..=7 {
            vu_ref.write_micro_pair(i, nop_u(UpperCtrl::default()), nop_l);
        }
        vu_ref.write_micro_pair(8, mulq_u, nop_l);
        vu_ref.write_micro_pair(
            9,
            add_u(5, 1, 2, UpperCtrl { e: true, m: true, ..Default::default() }),
            nop_l,
        );
        vu_ref.write_micro_pair(10, add_u(6, 1, 2, UpperCtrl::default()), nop_l);
        vu_ref.vf[1] = [f(6.0), f(-4.0), f(2.0), f(8.0)];
        vu_ref.vf[2] = [f(1.0), f(2.0), f(3.0), f(4.0)];
        vu_ref.code_gen.0 = 501;

        let mut vu_jit = vu_ref.clone();
        vu_ref.start_micro(0);
        vu_jit.start_micro(0);
        while vu_ref.running {
            vu_ref.step_one_cycle();
        }
        let rel = jit
            .run_to_end_with_release_at(&mut vu_jit, 7, 0, 50)
            .expect("non-stalling DIV finishing before E+M release must use release_at_end");
        assert_eq!(rel, 10, "E+M at cycle 9 releases at cycle 10 (end - 1)");
        assert!(!vu_jit.running && !vu_jit.fdiv.busy);
        assert_eq!(vu_jit.at, vu_ref.at);
        assert_eq!(vu_jit.vf, vu_ref.vf);
        assert_eq!(vu_jit.q, vu_ref.q);
        assert_eq!(vu_jit.mac_flags, vu_ref.mac_flags);
        assert_eq!(vu_jit.status_flags, vu_ref.status_flags);

        // 2) DIV at cycle 5 finishing at cycle 12 (> release cycle 10) must be rejected.
        let mut vu_late = Vu::new(Unit::Vu0);
        for i in 0..=8 {
            let l = if i == 5 { div_l } else { nop_l };
            vu_late.write_micro_pair(i, nop_u(UpperCtrl::default()), l);
        }
        vu_late.write_micro_pair(
            9,
            nop_u(UpperCtrl { e: true, m: true, ..Default::default() }),
            nop_l,
        );
        vu_late.write_micro_pair(10, nop_u(UpperCtrl::default()), nop_l);
        vu_late.vf[2] = [f(1.0), f(2.0), f(3.0), f(4.0)];
        vu_late.code_gen.0 = 502;
        vu_late.start_micro(0);
        assert!(
            jit.run_to_end_with_release_at(&mut vu_late, 7, 0, 50).is_none(),
            "DIV finishing after release cycle must not use release_at_end"
        );
    }

    #[test]
    fn vu1_fast_math_wide_xmm_ieee_guard_and_inline_xgkick() {
        let mut vu_i = Vu::new(Unit::Vu1);
        // Seed 8 live VF registers (exercises 7 pinned + dynamic cache in wide_xmm)
        // plus PS2 finite 0x7FFF_FFFF * 0.0 = 0.0 IEEE-guard fallback.
        for (r, slot) in vu_i.vf.iter_mut().enumerate().take(9).skip(1) {
            let v = r as f32;
            *slot = [f(v), f(-v * 0.5), f(v * 2.0), f(1.0)];
        }
        vu_i.vf[9] = [0x7FFF_FFFF, f(2.0), f(4.0), f(9.0)];
        vu_i.vf[10] = [f(0.0), f(3.0), f(0.5), f(1.0)];
        // Stage a 2-qword GIF packet at VU1 data qword 16 (EOP=1, NLOOP=1, NREGS=1, PACKED)
        // and another 2-qword packet at qword 20 for delay-slot XGKICK.
        vu_i.write_data_qword(16, [0x0000_8001, 0x1000_0000, 0x0000_000E, 0]);
        vu_i.write_data_qword(17, [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00]);
        vu_i.write_data_qword(20, [0x0000_8001, 0x1000_0000, 0x0000_000E, 0]);
        vu_i.write_data_qword(21, [0xDEAD_BEEF, 0xCAFE_BABE, 0x0123_4567, 0x89AB_CDEF]);

        let u_nop = enc_u_nop(UpperCtrl::default());
        let u_nop_e = enc_u_nop(UpperCtrl { e: true, ..UpperCtrl::default() });
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, funct: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | funct
        };
        let s2_u = |dest: FieldMask, ft: u8, fs: u8, op_hi: u32, op_lo: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (op_hi << 6)
                | 0x3C
                | op_lo
        };
        let l_nop = 0x8000_033Cu32;
        let l_iaddiu = |it: u8, is: u8, imm: u16| -> u32 {
            (0x08u32 << 25)
                | (((u32::from(imm) >> 11) & 0xF) << 21)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | (u32::from(imm) & 0x7FF)
        };
        let l_iaddi = |it: u8, is: u8, imm5: i8| -> u32 {
            (0x40u32 << 25)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | ((u32::from(imm5 as u8) & 0x1F) << 6)
                | 0x32
        };
        // XGKICK is: bits 31..25 = 0x40, Special2 0x6C (hi=0x1B, lo=0)
        let l_xgkick =
            |is: u8| -> u32 { (0x40u32 << 25) | (u32::from(is) << 11) | (0x1Bu32 << 6) | 0x3C };
        // RSQRT Q, fs.fsf, ft.ftf: Special2 0x3A (hi=0x0E, lo=2)
        let l_rsqrt = |fs: u8, fsf: Bc, ft: u8, ftf: Bc| -> u32 {
            (0x40u32 << 25)
                | ((ftf.index() as u32) << 23)
                | ((fsf.index() as u32) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (0x0Eu32 << 6)
                | 0x3E
        };
        let l_waitq = (0x40u32 << 25) | (0x0Eu32 << 6) | 0x3F;
        let l_ibne = |is: u8, it: u8, off: i16| -> u32 {
            (0x29u32 << 25)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | (u32::from(off as u16) & 0x7FF)
        };
        let u_add = |fd, fs, ft| s1_u(FieldMask::XYZW, ft, fs, fd, 0x28);
        let u_sub = |fd, fs, ft| s1_u(FieldMask::XYZW, ft, fs, fd, 0x2C);
        let u_mul = |fd, fs, ft| s1_u(FieldMask::XYZW, ft, fs, fd, 0x2A);
        let u_mula = |fs, ft| s2_u(FieldMask::XYZW, ft, fs, 0x0A, 2);
        let u_madd = |fd, fs, ft| s1_u(FieldMask::XYZW, ft, fs, fd, 0x29);
        let u_mulq = |fd, fs| s1_u(FieldMask::XYZW, 0, fs, fd, 0x1C);

        let prog: &[(u32, u32)] = &[
            (u_nop, l_iaddiu(1, 0, 16)),          // 0: vi01 = 16
            (u_nop, l_iaddiu(2, 0, 20)),          // 1: vi02 = 20
            (u_nop, l_iaddiu(3, 0, 2)),           // 2: vi03 = 2
            (u_mul(11, 9, 10), l_xgkick(1)),      // 3: 0x7FFF_FFFF*0.0=0.0 + inline body XGKICK
            (u_nop, l_rsqrt(0, Bc::W, 9, Bc::W)), // 4: Q = 1.0 / sqrt(9.0) = 1/3
            (u_nop, l_waitq),                     // 5: WAITQ
            // loop (idx 6): touch vf01..vf08 across 2 iterations + delay-slot XGKICK
            (u_add(1, 1, 2), l_nop),              // 6
            (u_sub(3, 3, 4), l_nop),              // 7
            (u_mula(5, 6), l_nop),                // 8
            (u_madd(7, 7, 8), l_iaddi(3, 3, -1)), // 9
            (u_mulq(12, 7), l_ibne(3, 0, -5)),    // 10: loop back to 6
            (u_nop, l_xgkick(2)),                 // 11: delay-slot XGKICK (runs 2x)
            (u_nop_e, l_nop),                     // 12: E-bit
            (u_nop, l_nop),                       // 13: E delay slot
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);

        let mut vu_j = vu_i.clone();
        let mut ref_qwords: Vec<[u32; 4]> = Vec::new();
        while vu_i.running || vu_i.xgkick.active || vu_i.xgkick.out_len > 0 {
            vu_i.step_one_cycle();
            while let Some(qw) = vu_i.pop_path1_qword() {
                ref_qwords.push(qw);
            }
        }

        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        jit.set_fast_math(true);
        assert!(jit.fast_math());
        let mut jit_qwords: Vec<[u32; 4]> = Vec::new();
        jit.catch_up_with_path1_bytes_sink(&mut vu_j, 500, |bytes| {
            for chunk in bytes.as_chunks::<16>().0 {
                jit_qwords.push([
                    u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                    u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                    u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
                    u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]),
                ]);
            }
            bytes.len() / 16
        });

        assert!(!vu_j.running);
        assert_eq!(jit.stats().interp_cycles, 0, "inline body & delay-slot XGKICK need 0 interp");
        assert_eq!(jit_qwords, ref_qwords, "inline XGKICK packets must match interpreter");
        assert_eq!(vu_j.vf[11][0], 0, "0.0 * 0x7FFF_FFFF must guard-fallback to 0.0, not NaN");
        assert_eq!(vu_j.vf[1], vu_i.vf[1]);
        assert_eq!(vu_j.vf[3], vu_i.vf[3]);
        assert_eq!(vu_j.vf[7], vu_i.vf[7]);
        assert!((f32::from_bits(vu_j.q) - (1.0 / 3.0)).abs() < 1e-6);
    }

    #[test]
    fn vu1_inline_fsand_fsor_fseq_and_branchless_clip_match_interpreter() {
        let mut vu_i = Vu::new(Unit::Vu1);
        vu_i.vf[1] = [f32::to_bits(-2.0), f32::to_bits(0.0), f32::to_bits(3.0), f32::to_bits(1.0)];
        vu_i.vf[2] = [f32::to_bits(2.0), f32::to_bits(0.0), f32::to_bits(1.0), f32::to_bits(1.0)];
        vu_i.vf[3] = [f32::to_bits(-5.0), f32::to_bits(1.5), f32::to_bits(0.5), f32::to_bits(2.0)];

        let u_nop: u32 = 0x0000_02FF;
        let u_nop_e: u32 = 0x4000_02FF;
        let l_nop: u32 = 0x8000_033C;
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, op: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | op
        };
        let s2_u = |dest: FieldMask, ft: u8, fs: u8, hi5: u32, lo2: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (hi5 << 6)
                | 0x3C
                | (lo2 & 3)
        };
        let u_add = |fd, fs, ft| s1_u(FieldMask::XYZW, ft, fs, fd, 0x28);
        let u_clip = |fs, ft| s2_u(FieldMask::XYZ, ft, fs, 0x07, 3);
        let l_fsand =
            |it: u8, imm12: u16| (0x16u32 << 25) | (u32::from(it) << 16) | u32::from(imm12 & 0xFFF);
        let l_fsor =
            |it: u8, imm12: u16| (0x17u32 << 25) | (u32::from(it) << 16) | u32::from(imm12 & 0xFFF);
        let l_fseq =
            |it: u8, imm12: u16| (0x14u32 << 25) | (u32::from(it) << 16) | u32::from(imm12 & 0xFFF);
        let l_fcget = |it: u8| (0x1Cu32 << 25) | (u32::from(it) << 16);

        let prog: &[(u32, u32)] = &[
            (u_add(4, 1, 2), l_nop),     // 0: Z on x,y; S=0 -> ready at 4
            (u_clip(3, 3), l_nop),       // 1: |-5| > 2 -> -x clip; ready at 5
            (u_nop, l_nop),              // 2
            (u_nop, l_nop),              // 3
            (u_nop, l_fsand(1, 0x0FFF)), // 4: reads updated status flags
            (u_nop, l_fsor(2, 0x0100)),  // 5: OR with 0x100
            (u_nop, l_fseq(3, 0x0041)),  // 6: exact equality check
            (u_nop, l_fcget(4)),         // 7: reads updated CLIP flags
            (u_nop_e, l_nop),            // 8
            (u_nop, l_nop),              // 9
        ];
        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);
        let mut vu_j = vu_i.clone();
        while vu_i.running {
            vu_i.step_one_cycle();
        }
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        jit.catch_up(&mut vu_j, 500);
        assert_eq!(jit.stats().interp_cycles, 0, "FSAND/FSOR/FSEQ/CLIP must run fully inline");
        assert_eq!(vu_j.vi[1..=4], vu_i.vi[1..=4]);
        assert_eq!(vu_j.clip_flags, vu_i.clip_flags);
        assert_eq!(vu_j.status_flags, vu_i.status_flags);
    }

    #[test]
    fn vu_jit_integer_branch_delay_hazard_matches_interpreter() {
        let u_nop: u32 = 0x0000_02FF;
        let u_nop_e: u32 = 0x4000_02FF;
        let l_nop: u32 = 0x8000_033C;
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, op: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | op
        };
        let u_add = |fd, fs, ft| s1_u(FieldMask::XYZW, ft, fs, fd, 0x28);
        let l_lqd = |ft: u8, is: u8| -> u32 {
            (0x40u32 << 25)
                | (0xFu32 << 21)
                | (u32::from(ft) << 16)
                | (u32::from(is) << 11)
                | ((0x36u32 >> 2) << 6)
                | 0x3C
                | (0x36 & 3)
        };
        let l_iand = |id: u8, is: u8, it: u8| -> u32 {
            (0x40u32 << 25)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | (u32::from(id) << 6)
                | 0x34
        };
        let l_iaddiu = |it: u8, is: u8, imm: u16| -> u32 {
            let lo = u32::from(imm & 0x07FF);
            let hi = u32::from((imm >> 11) & 0x0F);
            (0x08u32 << 25) | (hi << 21) | (u32::from(it) << 16) | (u32::from(is) << 11) | lo
        };
        let l_iaddi = |it: u8, is: u8, imm5: i8| -> u32 {
            (0x40u32 << 25)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | (u32::from((imm5 as u8) & 0x1F) << 6)
                | 0x32
        };
        let l_fcand = |imm24: u32| -> u32 { (0x12u32 << 25) | (imm24 & 0x00FF_FFFF) };
        let l_b = |off: i16| -> u32 { (0x20u32 << 25) | (u32::from(off as u16) & 0x07FF) };
        let l_ibeq = |is: u8, it: u8, off: i16| -> u32 {
            (0x28u32 << 25)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | (u32::from(off as u16) & 0x07FF)
        };
        let l_ibne = |is: u8, it: u8, off: i16| -> u32 {
            (0x29u32 << 25)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | (u32::from(off as u16) & 0x07FF)
        };
        let l_ibltz = |is: u8, off: i16| -> u32 {
            (0x2Cu32 << 25) | (u32::from(is) << 11) | (u32::from(off as u16) & 0x07FF)
        };

        // Exercises all 5 hazard paths in one microprogram:
        //  (1) Intra-block Static hazard: LQD (vi08) -> IBEQ vi04, vi08 (must take branch!).
        //  (2) Cross-block Dynamic hazard at br_idx == 0: B delay slot writes vi07 via IAND,
        //      next block starts with IBLTZ vi07 (must take branch on pre-IAND 0x8001!).
        //  (3) Flag-check exemption: FCAND -> IBNE vi01, vi00 (must read NEW vi01 == 1!).
        //  (4) FMAC RAW stall clearing hazard: ADD vf02 + LQD (vi09) -> ADD vf03, vf02 | IBEQ vi04, vi09
        //      (3-cycle FMAC stall clears hazard -> must NOT take branch!).
        //  (5) Self-loop starting at br_idx == 0 with delay-slot IADDI modifying loop counter vi10.
        let prog: &[(u32, u32)] = &[
            // 0..2: (1) Intra-block LQD -> IBEQ (vi04 == vi08 == 10; LQD sets vi08=9, IBEQ sees 10 -> jump to 4)
            (u_nop, l_lqd(1, 8)),           // 0
            (u_nop, l_ibeq(4, 8, 2)),       // 1: taken -> pc=4
            (u_nop, l_nop),                 // 2: delay slot
            (u_nop, l_iaddiu(11, 0, 0xEE)), // 3: skipped!
            // 4..5: (2) Cross-block B + delay slot IAND vi07 -> pc=6 starts with IBLTZ vi07
            (u_nop, l_b(1)),                // 4: jump to pc=6
            (u_nop, l_iand(7, 7, 6)),       // 5: delay slot clears bit 15 of vi07 (0x8001 -> 1)
            (u_nop, l_ibltz(7, 2)),         // 6: br_idx==0! sees old 0x8001 (<0) -> jump to pc=9
            (u_nop, l_nop),                 // 7: delay slot
            (u_nop, l_iaddiu(12, 0, 0xEE)), // 8: skipped!
            // 9..12: (3) Flag-check exemption: FCAND sets vi01=1 -> IBNE vi01, vi00 takes branch to 13
            (u_nop, l_fcand(1)),            // 9
            (u_nop, l_ibne(1, 0, 2)),       // 10: taken -> pc=13
            (u_nop, l_nop),                 // 11: delay slot
            (u_nop, l_iaddiu(13, 0, 0xEE)), // 12: skipped!
            // 13..16: (4) FMAC stall clears hazard: ADD vf02 + LQD (vi09=10->9), then ADD vf03,vf02 | IBEQ vi04,vi09
            (u_add(2, 0, 0), l_lqd(1, 9)),     // 13
            (u_add(3, 2, 0), l_ibeq(4, 9, 2)), // 14: stalls 3 cycles -> sees NEW vi09==9 != 10 -> NOT taken!
            (u_nop, l_nop),                    // 15: delay slot
            (u_nop, l_iaddiu(14, 0, 0x42)),    // 16: MUST execute!
            // 17..18: (5) Self-loop at br_idx==0 with delay-slot IADDI modifying vi10 (3 -> 2 -> 1 -> 0 -> 0xFFFF)
            (u_nop, l_ibne(10, 0, -1)), // 17: self-loop back to 17 while old vi10 != 0
            (u_nop, l_iaddi(10, 10, -1)), // 18: delay slot decrements vi10
            (u_nop_e, l_nop),           // 19
            (u_nop, l_nop),             // 20
        ];

        let make_vu = || {
            let mut vu = Vu::new(Unit::Vu1);
            vu.clip_flags = 1;
            vu.vi[4] = 10;
            vu.vi[6] = 0x7FFF;
            vu.vi[7] = 0x8001;
            vu.vi[8] = 10;
            vu.vi[9] = 10;
            vu.vi[10] = 3;
            for (idx, &(u, l)) in prog.iter().enumerate() {
                vu.write_micro_pair(idx, u, l);
            }
            vu.start_micro(0);
            vu
        };

        // Compare full-slice JIT vs interpreter.
        let mut vu_i = make_vu();
        while vu_i.running {
            vu_i.step_one_cycle();
        }
        assert_eq!(vu_i.vi[8], 9);
        assert_eq!(vu_i.vi[9], 9);
        assert_eq!(vu_i.vi[7], 1);
        assert_eq!(vu_i.vi[11], 0, "intra-block LQD->IBEQ should have skipped pc=3");
        assert_eq!(vu_i.vi[12], 0, "cross-block IAND->IBLTZ should have skipped pc=8");
        assert_eq!(vu_i.vi[13], 0, "FCAND->IBNE should have skipped pc=12");
        assert_eq!(vu_i.vi[14], 0x42, "FMAC-stalled LQD->IBEQ should have executed pc=16");
        assert_eq!(
            vu_i.vi[10], 0xFFFE,
            "self-loop delay-slot IADDI exits when old vi10 == 0, then final delay slot runs (0xFFFF -> 0xFFFE)"
        );

        let mut vu_j = make_vu();
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        jit.catch_up(&mut vu_j, 500);
        assert_eq!(jit.stats().interp_cycles, 0);
        assert_eq!(vu_j.vi, vu_i.vi);
        assert_eq!(vu_j.tpc, vu_i.tpc);
        assert_eq!(vu_j.running, vu_i.running);

        // Also compare 1-cycle-at-a-time step_checked slices bit-for-bit!
        let mut vu_i_step = make_vu();
        let mut vu_j_step = make_vu();
        let mut jit_step = VuJit::new(Unit::Vu1).expect("VuJit initializes");
        for cyc in 1..=vu_i.at {
            vu_i_step.step_one_cycle();
            jit_step.catch_up(&mut vu_j_step, cyc);
            assert_eq!(vu_j_step.vi, vu_i_step.vi, "vi mismatch at cycle {cyc}");
            assert_eq!(vu_j_step.tpc, vu_i_step.tpc, "tpc mismatch at cycle {cyc}");
            assert_eq!(
                (vu_j_step.vi_branch_delay_reg, vu_j_step.vi_branch_delay_val),
                (vu_i_step.vi_branch_delay_reg, vu_i_step.vi_branch_delay_val),
                "branch delay state mismatch at cycle {cyc}"
            );
        }
    }

    #[test]
    fn vu_jit_pipelined_fsset_matches_interpreter() {
        let f = f32::to_bits;
        let u_nop: u32 = 0x0000_02FF;
        let u_nop_e: u32 = 0x4000_02FF;
        let l_nop: u32 = 0x8000_033C;
        let s1_u = |dest: FieldMask, ft: u8, fs: u8, fd: u8, op: u32| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | op
        };
        let u_add = |dest: FieldMask, fd: u8, fs: u8, ft: u8| s1_u(dest, ft, fs, fd, 0x28);
        let u_addw = |dest: FieldMask, fd: u8, fs: u8, ft: u8| s1_u(dest, ft, fs, fd, 0x03);
        let u_subw = |dest: FieldMask, fd: u8, fs: u8, ft: u8| s1_u(dest, ft, fs, fd, 0x07);
        let u_mulq = |dest: FieldMask, fd: u8, fs: u8| s1_u(dest, 0, fs, fd, 0x1C);
        let enc_imm12 = |imm12: u16| u32::from(imm12 & 0x07FF) | (u32::from(imm12 & 0x0800) << 10);
        let l_fsset = |imm12: u16| (0x15u32 << 25) | enc_imm12(imm12);
        let l_fsand =
            |it: u8, imm12: u16| (0x16u32 << 25) | (u32::from(it) << 16) | enc_imm12(imm12);
        let l_b = |off: i16| (0x20u32 << 25) | (u32::from(off as u16) & 0x07FF);
        let l_div = |fs: u8, fsf: u8, ft: u8, ftf: u8| -> u32 {
            (0x40u32 << 25)
                | (u32::from(ftf & 3) << 23)
                | (u32::from(fsf & 3) << 21)
                | (u32::from(ft & 0x1F) << 16)
                | (u32::from(fs & 0x1F) << 11)
                | ((0x38u32 >> 2) << 6)
                | 0x3C
        };
        let l_waitq: u32 = (0x40u32 << 25) | ((0x3Bu32 >> 2) << 6) | 0x3C | (0x3B & 3);

        // 1. Exact Radiata Stories frustum-cull sequence + cross-block FSSET + non-FMAC FSSET.
        let prog_cull: &[(u32, u32)] = &[
            (u_add(FieldMask::XYZ, 10, 1, 2), l_nop), // 0 (T-3): neg
            (u_add(FieldMask::XYZ, 11, 1, 2), l_nop), // 1 (T-2): neg
            (u_add(FieldMask::XYZ, 12, 1, 2), l_nop), // 2 (T-1): neg
            (u_mulq(FieldMask(0b1100), 6, 6), l_fsset(0)), // 3 (T+0): neg MulQ | FSSET 0
            (u_addw(FieldMask::XYZ, 0, 17, 5), l_nop), // 4 (T+1): pos (or neg)
            (u_addw(FieldMask::XYZ, 0, 18, 5), l_nop), // 5 (T+2): pos
            (u_subw(FieldMask(0b0110), 0, 18, 5), l_nop), // 6 (T+3): neg (-1.5)
            (u_nop, l_nop),                           // 7 (T+4)
            (u_subw(FieldMask::Z, 8, 6, 5), l_nop),   // 8 (T+5)
            (u_addw(FieldMask::Z, 9, 6, 5), l_fsand(2, 0x0080)), // 9 (T+6): SS of T+1..T+2
            (u_nop, l_fsand(3, 0x0002)),              // 10 (T+7): S of T+3
            // Cross-block FSSET (Radiata 0x0e08 pattern): FSSET 0 stays in flight across
            // the branch at pc=13 + delay slot at pc=14 and commits inside target block pc=15!
            (u_add(FieldMask::XYZ, 10, 1, 2), l_nop), // 11: neg FMAC before FSSET
            (u_mulq(FieldMask(0b1100), 6, 6), l_fsset(0)), // 12: neg MulQ | FSSET 0
            (u_addw(FieldMask::XYZ, 0, 18, 5), l_b(1)), // 13: pos | jump to 15
            (u_addw(FieldMask::XYZ, 0, 18, 5), l_nop), // 14: delay slot (pos)
            (u_nop, l_nop),                           // 15: pc=12 FSSET commits here
            (u_nop, l_nop),                           // 16: pc=13 Addw commits here
            (u_nop, l_fsand(4, 0x0080)),              // 17: must be 0
            // Non-FMAC upper + non-zero sticky mask + later FMAC OR.
            (u_nop, l_fsset(0x0140)),                     // 18: US | ZS
            (u_subw(FieldMask(0b0110), 0, 18, 5), l_nop), // 19: neg -> ORs SS
            (u_nop, l_nop),                               // 20
            (u_nop, l_nop),                               // 21
            (u_nop, l_fsand(5, 0x0FFF)),                  // 22: sees 0x0140 | current
            (u_nop_e, l_nop),                             // 23
            (u_nop, l_fsand(6, 0x0FFF)),                  // 24: sees 0x01C0 | S
        ];

        for unit in [Unit::Vu0, Unit::Vu1] {
            for vf17_x in [1.0f32, -5.0f32] {
                let make_vu = || {
                    let mut vu = Vu::new(unit);
                    vu.vf[1] = [f(-1.0), f(-2.0), f(-3.0), f(1.0)];
                    vu.vf[2] = [f(-4.0), f(-5.0), f(-6.0), f(1.0)];
                    vu.vf[5] = [f(0.0), f(0.0), f(0.0), f(2.0)];
                    vu.vf[6] = [f(-10.0), f(-20.0), f(5.0), f(1.0)];
                    vu.vf[17] = [f(vf17_x), f(1.0), f(1.0), f(0.0)];
                    vu.vf[18] = [f(1.0), f(0.5), f(0.5), f(0.0)];
                    vu.q = f(0.5);
                    for (idx, &(u, l)) in prog_cull.iter().enumerate() {
                        vu.write_micro_pair(idx, u, l);
                    }
                    vu.start_micro(0);
                    vu
                };

                let mut vu_i = make_vu();
                while vu_i.running {
                    vu_i.step_one_cycle();
                }
                let want_vi2 = if vf17_x < 0.0 { 0x0080 } else { 0x0000 };
                assert_eq!(vu_i.vi[2], want_vi2);
                assert_eq!(vu_i.vi[3], 0x0002);
                assert_eq!(vu_i.vi[4], 0x0000);

                let mut vu_j = make_vu();
                let mut jit = VuJit::new(unit).expect("VuJit initializes");
                jit.catch_up(&mut vu_j, 500);
                assert_eq!(jit.stats().interp_cycles, 0, "FSSET must run inline");
                assert_eq!(vu_j.vi[1..=6], vu_i.vi[1..=6], "{unit:?} vf17_x={vf17_x}");
                assert_eq!(vu_j.mac_flags, vu_i.mac_flags, "{unit:?} vf17_x={vf17_x}");
                assert_eq!(vu_j.status_flags, vu_i.status_flags, "{unit:?} vf17_x={vf17_x}");

                // 1-cycle step_checked parity across every single cycle.
                let mut vu_i_s = make_vu();
                let mut vu_j_s = make_vu();
                let mut jit_s = VuJit::new(unit).expect("VuJit initializes");
                for cyc in 1..=vu_i.at {
                    vu_i_s.step_one_cycle();
                    jit_s.catch_up(&mut vu_j_s, cyc);
                    assert_eq!(vu_j_s.vi[1..=6], vu_i_s.vi[1..=6], "vi at cyc {cyc}");
                    assert_eq!(vu_j_s.status_flags, vu_i_s.status_flags, "status at cyc {cyc}");
                    assert_eq!(vu_j_s.mac_flags, vu_i_s.mac_flags, "mac at cyc {cyc}");
                }
            }
        }

        // 2. FDIV (0/0 -> I|IS) interleaved with FSSET 0 both before and after FDIV completion.
        let prog_fdiv: &[(u32, u32)] = &[
            (u_nop, l_div(0, 0, 0, 0)), // 0: 0/0 -> finishes at cycle 7 (I|IS = 0x0410)
            (u_nop, l_fsset(0)),        // 1: commits at cycle 5 (BEFORE DIV -> IS stays set)
            (u_nop, l_waitq),           // 2: stalls until cycle 7
            (u_nop, l_fsand(1, 0x0FFF)), // 3 (cyc 8): must see I|IS (0x0410)
            (u_nop, l_div(0, 0, 0, 0)), // 4 (cyc 9): 0/0 -> finishes at cyc 16
            (u_nop, l_nop),             // 5 (cyc 10)
            (u_nop, l_nop),             // 6 (cyc 11)
            (u_nop, l_nop),             // 7 (cyc 12)
            (u_nop, l_fsset(0)),        // 8 (cyc 13): commits at cyc 17 (AFTER DIV!)
            (u_nop, l_nop),             // 9 (cyc 14)
            (u_nop, l_nop),             // 10 (cyc 15)
            (u_nop, l_nop),             // 11 (cyc 16): DIV commits (0x0410)
            (u_nop, l_nop),             // 12 (cyc 17): FSSET 0 commits (clears IS -> 0x0010)
            (u_nop_e, l_fsand(2, 0x0FFF)), // 13 (cyc 18): must see I=1, IS=0 (0x0010)
            (u_nop, l_nop),             // 14
        ];
        let make_fdiv_vu = || {
            let mut vu = Vu::new(Unit::Vu0);
            for (idx, &(u, l)) in prog_fdiv.iter().enumerate() {
                vu.write_micro_pair(idx, u, l);
            }
            vu.start_micro(0);
            vu
        };
        let mut vu_i = make_fdiv_vu();
        while vu_i.running {
            vu_i.step_one_cycle();
        }
        assert_eq!(vu_i.vi[1], 0x0410);
        assert_eq!(vu_i.vi[2], 0x0010);
        let mut vu_j = make_fdiv_vu();
        let mut jit = VuJit::new(Unit::Vu0).expect("VuJit initializes");
        jit.catch_up(&mut vu_j, 500);
        assert_eq!(jit.stats().interp_cycles, 0);
        assert_eq!(vu_j.vi[1..=2], vu_i.vi[1..=2]);
        assert_eq!(vu_j.status_flags, vu_i.status_flags);
    }
}
