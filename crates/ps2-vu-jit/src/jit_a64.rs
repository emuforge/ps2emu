//! Native AArch64 / 128-bit NEON dynamic recompiler for VU0 and VU1 microprograms.
//!
//! All `unsafe` code in `ps2-vu-jit` on AArch64 is isolated in this module:
//! - Entering compiled ARMv8-A/NEON machine code in `forge_jit_memory::CodeMemory`.
//! - Patching 4-byte `b rel26` direct block links inside `CodeMemory`.
//! - Passing raw pointers to `Vu::vf`, `Vu::vi`, `Vu::data`, and the dispatch
//!   table that stay valid for the synchronous duration of one [`VuJit::catch_up`].
#![allow(unsafe_code)]

use core::mem::offset_of;

use forge_jit_memory::CodeMemory;
use ps2_code_parts::{CodeParts, Dropped};
use ps2_types::Cycle;
use ps2_types::sched::Timed;
use ps2_vu::float::{ONE, POS_ZERO};
use ps2_vu::isa::{Bc, EfuOp, FieldMask, LowerOp, UpperCtrl, UpperOp, decode_lower, decode_upper};
use ps2_vu::pipeline::{FmacWrite, update_status_from_mac};
use ps2_vu::{Unit, Vu, eval_efu, for_each_fmac_read, for_each_fmac_write};

use crate::VuJitStats;
use crate::a64::{Asm, Cond, Label, Reg, VReg, encode_b_rel26};

/// The memory for the compiled code of a unit ([`CodeParts`]).
const CODE_PARTS: usize = 8;
const CODE_PART_BYTES: usize = 1024 * 1024;

/// How many contents of the program memory have compiled code. One more takes the place of the
/// one that was not run for longest.
const MAX_CACHED_PROGRAMS: usize = 64;

/// Maximum 64-bit VU instruction pairs compiled into one basic block.
const MAX_BLOCK_PAIRS: usize = 64;

/// ARMv8-A FPCR for PS2 VU arithmetic:
/// - `DN` (bit 25): Default NaN
/// - `FZ` (bit 24): Flush-to-Zero on both inputs and outputs (FTZ + DAZ)
/// - `RMode` (bits 23:22 = 0b11): Round towards Zero (RTZ)
const VU_FPCR: u32 = 0x03C0_0000;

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

/// Shared control and constant table pinned in `X19` while running compiled VU code.
#[repr(C, align(16))]
struct VuJitContext {
    /// 16-entry lane blend masks for `FieldMask(0..16)` (`bit 3=x .. bit 0=w`).
    lane_masks: [[u32; 4]; 16],
    /// `[0x7F80_0000; 4]` for exponent `0x00` / `0xFF` detection (`V8`).
    exp_mask: [u32; 4],
    /// `[0x7F7F_FFFF; 4]` max IEEE finite float magnitude (`V9`).
    max_finite_mask: [u32; 4],
    /// `[0x8000_0000; 4]` sign-bit mask (`V10`).
    sign_mask: [u32; 4],
    /// `[0x7FFF_FFFF; 4]` magnitude mask (`V11`).
    abs_mask: [u32; 4],
    /// `[0x08, 0x04, 0x02, 0x01]` lane weights for `ADDV` MAC Z extraction (`V13`).
    mac_z_weights: [u32; 4],
    /// `[0x80, 0x40, 0x20, 0x10]` lane weights for `ADDV` MAC S extraction (`V14`).
    mac_s_weights: [u32; 4],
    /// `ITOF4/12/15` scale factors (`2^-4`, `2^-12`, `2^-15`).
    itof4_scale: [u32; 4],
    itof12_scale: [u32; 4],
    itof15_scale: [u32; 4],
    /// `FTOI4/12/15` scale factors (`2^4`, `2^12`, `2^15`).
    ftoi4_scale: [u32; 4],
    ftoi12_scale: [u32; 4],
    ftoi15_scale: [u32; 4],
    /// Pre-upper snapshot of a single VF register when lower reads upper's dest VF.
    snap_vf: [u32; 4],
    vf_ptr: *mut [u32; 4],
    vi_ptr: *mut u16,
    data_ptr: *mut u8,
    acc_ptr: *mut [u32; 4],
    dispatch_ptr: *const *const u8,
    exit_trampoline: *const u8,
    short_dispatch_ptr: *const *const u8,
    efu_helper: *const u8,
    xgkick_helper: *const u8,
    xgkick_thunk: *const u8,
    xgkick_pipe_ptr: *mut (),
    xgkick_ready_ptr: *mut bool,
    xgkick_data_len: usize,
    xgkick_sink_fn: *const u8,
    xgkick_sink_data: *mut (),
    cycles: u64,
    limit: u64,
    fdiv_ready_at: u64,
    efu_ready_at: u64,
    clip_p_at: [u64; 4],
    clip_p_bits: [u32; 4],
    mac_p_at: [u64; 4],
    mac_p_val: [u32; 4],
    q: u32,
    pending_q: u32,
    p_reg: u32,
    pending_p: u32,
    i_reg: u32,
    clip_flags: u32,
    mac_flags: u32,
    status_flags: u32,
    tpc: u32,
    br_target: u32,
    exit_reason: u32,
    vif_itop: u16,
    vif_top: u16,
    xgkick_addr: u16,
    vi_branch_delay_val: u16,
    vi_branch_delay_reg: u16,
    vi_branch_delay_at: u64,
    branch_pending: u8,
    interlock_released: u8,
    /// 256-entry LUT mapping low byte of `mac_flags` (`Z`/`S`) to `Status`
    /// current + sticky bits (`cur | (cur << 6)`).
    mac_to_status_lut: [u16; 256],
}

const OFF_LANE_MASKS: u32 = offset_of!(VuJitContext, lane_masks) as u32;
const OFF_EXP_MASK: u32 = offset_of!(VuJitContext, exp_mask) as u32;
const OFF_MAX_FINITE_MASK: u32 = offset_of!(VuJitContext, max_finite_mask) as u32;
const OFF_SIGN_MASK: u32 = offset_of!(VuJitContext, sign_mask) as u32;
const OFF_ABS_MASK: u32 = offset_of!(VuJitContext, abs_mask) as u32;
const OFF_MAC_Z_WEIGHTS: u32 = offset_of!(VuJitContext, mac_z_weights) as u32;
const OFF_MAC_S_WEIGHTS: u32 = offset_of!(VuJitContext, mac_s_weights) as u32;
const OFF_ITOF4_SCALE: u32 = offset_of!(VuJitContext, itof4_scale) as u32;
const OFF_ITOF12_SCALE: u32 = offset_of!(VuJitContext, itof12_scale) as u32;
const OFF_ITOF15_SCALE: u32 = offset_of!(VuJitContext, itof15_scale) as u32;
const OFF_FTOI4_SCALE: u32 = offset_of!(VuJitContext, ftoi4_scale) as u32;
const OFF_FTOI12_SCALE: u32 = offset_of!(VuJitContext, ftoi12_scale) as u32;
const OFF_FTOI15_SCALE: u32 = offset_of!(VuJitContext, ftoi15_scale) as u32;
const OFF_SNAP_VF: u32 = offset_of!(VuJitContext, snap_vf) as u32;
const OFF_MAC_TO_STATUS_LUT: u32 = offset_of!(VuJitContext, mac_to_status_lut) as u32;
const OFF_VF_PTR: u32 = offset_of!(VuJitContext, vf_ptr) as u32;
const OFF_VI_PTR: u32 = offset_of!(VuJitContext, vi_ptr) as u32;
const OFF_DATA_PTR: u32 = offset_of!(VuJitContext, data_ptr) as u32;
const OFF_ACC_PTR: u32 = offset_of!(VuJitContext, acc_ptr) as u32;
const OFF_DISPATCH_PTR: u32 = offset_of!(VuJitContext, dispatch_ptr) as u32;
const OFF_EXIT_TRAMPOLINE: u32 = offset_of!(VuJitContext, exit_trampoline) as u32;
const OFF_SHORT_DISPATCH_PTR: u32 = offset_of!(VuJitContext, short_dispatch_ptr) as u32;
const _: () = {
    assert!(OFF_VI_PTR == OFF_VF_PTR + 8);
    assert!(OFF_ACC_PTR == OFF_DATA_PTR + 8);
    assert!(OFF_EXIT_TRAMPOLINE == OFF_DISPATCH_PTR + 8);
    assert!(OFF_MAX_FINITE_MASK == OFF_EXP_MASK + 16);
    assert!(OFF_ABS_MASK == OFF_SIGN_MASK + 16);
    assert!(OFF_MAC_S_WEIGHTS == OFF_MAC_Z_WEIGHTS + 16);
};
const OFF_EFU_HELPER: u32 = offset_of!(VuJitContext, efu_helper) as u32;
const OFF_XGKICK_HELPER: u32 = offset_of!(VuJitContext, xgkick_helper) as u32;
const OFF_XGKICK_THUNK: u32 = offset_of!(VuJitContext, xgkick_thunk) as u32;
const OFF_CYCLES: u32 = offset_of!(VuJitContext, cycles) as u32;
const OFF_LIMIT: u32 = offset_of!(VuJitContext, limit) as u32;
const OFF_FDIV_READY_AT: u32 = offset_of!(VuJitContext, fdiv_ready_at) as u32;
const OFF_EFU_READY_AT: u32 = offset_of!(VuJitContext, efu_ready_at) as u32;
const OFF_CLIP_P_AT: u32 = offset_of!(VuJitContext, clip_p_at) as u32;
const OFF_CLIP_P_BITS: u32 = offset_of!(VuJitContext, clip_p_bits) as u32;
const OFF_MAC_P_AT: u32 = offset_of!(VuJitContext, mac_p_at) as u32;
const OFF_MAC_P_VAL: u32 = offset_of!(VuJitContext, mac_p_val) as u32;
const OFF_Q: u32 = offset_of!(VuJitContext, q) as u32;
const OFF_PENDING_Q: u32 = offset_of!(VuJitContext, pending_q) as u32;
const OFF_P_REG: u32 = offset_of!(VuJitContext, p_reg) as u32;
const OFF_PENDING_P: u32 = offset_of!(VuJitContext, pending_p) as u32;
const OFF_I_REG: u32 = offset_of!(VuJitContext, i_reg) as u32;
const OFF_CLIP_FLAGS: u32 = offset_of!(VuJitContext, clip_flags) as u32;
const OFF_MAC_FLAGS: u32 = offset_of!(VuJitContext, mac_flags) as u32;
const OFF_STATUS_FLAGS: u32 = offset_of!(VuJitContext, status_flags) as u32;
const OFF_TPC: u32 = offset_of!(VuJitContext, tpc) as u32;
const OFF_BR_TARGET: u32 = offset_of!(VuJitContext, br_target) as u32;
const OFF_EXIT_REASON: u32 = offset_of!(VuJitContext, exit_reason) as u32;
const OFF_VIF_ITOP: u32 = offset_of!(VuJitContext, vif_itop) as u32;
const OFF_VIF_TOP: u32 = offset_of!(VuJitContext, vif_top) as u32;
const OFF_XGKICK_ADDR: u32 = offset_of!(VuJitContext, xgkick_addr) as u32;
const OFF_VI_BRANCH_DELAY_VAL: u32 = offset_of!(VuJitContext, vi_branch_delay_val) as u32;
const OFF_VI_BRANCH_DELAY_REG: u32 = offset_of!(VuJitContext, vi_branch_delay_reg) as u32;
const OFF_VI_BRANCH_DELAY_AT: u32 = offset_of!(VuJitContext, vi_branch_delay_at) as u32;
const OFF_BRANCH_PENDING: u32 = offset_of!(VuJitContext, branch_pending) as u32;
const OFF_INTERLOCK_RELEASED: u32 = offset_of!(VuJitContext, interlock_released) as u32;

// Pinned AAPCS64 GPRs:
const REG_CTX: Reg = Reg::X19;
const REG_VF: Reg = Reg::X20;
const REG_VI: Reg = Reg::X21;
const REG_CYCLES: Reg = Reg::X22;
const REG_LIMIT: Reg = Reg::X23;
const REG_DATA: Reg = Reg::X24;
const REG_DISPATCH: Reg = Reg::X25;
const REG_EXIT: Reg = Reg::X26;
const REG_SAVED_FPCR: Reg = Reg::X27;
const REG_STEP_REM: Reg = Reg::X28;

// Pinned 128-bit NEON registers:
const V_EXACT: VReg = VReg::V6;
const V_SAN: VReg = VReg::V7;
const V_EXP_MASK: VReg = VReg::V8;
const V_MAX_FINITE: VReg = VReg::V9;
const V_SIGN_MASK: VReg = VReg::V10;
const V_ABS_MASK: VReg = VReg::V11;
const V_ACC: VReg = VReg::V12;
const V_MAC_Z_W: VReg = VReg::V13;
const V_MAC_S_W: VReg = VReg::V14;

type EnterFn = unsafe extern "C" fn(*mut VuJitContext, *const u8);

type StallLimitExit = (Label, u16, Option<u16>, u32, u16);
type FdivNearLimitExit = (Label, u16, Option<u16>, bool, u32, u16);

#[derive(Clone, Copy)]
struct VuLinkSite {
    site: *const u8,
    /// The jump there while the block that it leads to is not compiled.
    unlinked: [u8; 4],
}

#[derive(Clone, Copy)]
struct VuPendingLink {
    site_off: usize,
    target_tpc: u16,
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

/// Evaluates a VU1 EFU operation from compiled AArch64 code via `ps2_vu::eval_efu`
/// (pure integer arithmetic; zero host FPCR dependence).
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

/// Executes a VU1 `XGKICK` from inside compiled AArch64 code, streaming the entire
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

/// What [`VuJit::run_to_end_with_release`] has to know of a block.
#[derive(Clone, Copy, Default)]
struct ReleaseAtEnd {
    /// Total cycles of the single-block program (`0` means ineligible).
    cycles: u8,
    /// `1` when `M` sits on the `E`-bit pair (releases 1 cycle early), `0` when no `M` bit.
    early: u8,
    delay_uses: u32,
}

/// Union of VF register indices read in the first `FMAC_LATENCY - 1` cycles starting at `tpc`.
/// Returns `u32::MAX` if a cycle-0 indirect branch (`JR`/`JALR`) can reach an unknown target.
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
    for i in 1..3u16 {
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

/// Checks whether `vu` has any pending FMAC write hazards and whether any of them
/// touch a VF register in `reads_mask`. Returns `(any_haz, conflicts)`.
#[inline]
fn entry_hazard_conflicts(vu: &Vu, reads_mask: u32) -> (bool, bool) {
    let hs = &vu.fmac.hazards;
    if (hs[0].cycles_left
        | hs[1].cycles_left
        | hs[2].cycles_left
        | hs[3].cycles_left
        | hs[4].cycles_left
        | hs[5].cycles_left)
        == 0
    {
        return (false, false);
    }
    let mut haz_mask = 0u32;
    for h in hs {
        if h.cycles_left != 0 {
            haz_mask |= 1u32 << (h.reg & 0x1F);
        }
    }
    (true, (haz_mask & reads_mask) != 0)
}

/// One content-hashed compiled VU microprogram sharing the parent `CodeMemory`.
struct CachedProgram {
    /// When it was last chosen, for [`VuJit::select_or_create_program`].
    chosen: u64,
    hash: u64,
    code_snapshot: Vec<u8>,
    dispatch: Vec<*const u8>,
    block_cycles: Vec<u8>,
    /// Union of VF register indices read in the first `FMAC_LATENCY - 1` cycles of each slot
    /// (`u32::MAX` when uncompiled or unknown indirect branch), so VU0 fast paths skip
    /// `catch_up_inner` when pending FMAC hazards do not collide with entry reads.
    entry_reads: Vec<u32>,
    /// Flat per-slot table (VU0 only) of single-block programs eligible for
    /// [`VuJit::run_to_end_with_release`] (`cycles == 0` means ineligible).
    release_at_end: Vec<ReleaseAtEnd>,
    /// VU0 only: whether any upper instruction in `code_snapshot` has the `M` bit set.
    code_has_m_bit: bool,
    short_dispatch: Vec<*const u8>,
    incoming_links: Vec<Vec<VuLinkSite>>,
    code_reads_mac: bool,
    code_reads_status: bool,
    code_has_fsset: bool,
}

/// Native AArch64 / 128-bit NEON dynamic recompiler for one PlayStation 2 Vector Unit.
pub struct VuJit {
    unit: Unit,
    slots: usize,
    code_mask: u16,
    data_qw_mask: u32,
    code: CodeParts,
    enter_fn: EnterFn,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MacTrackMode {
    None,
    MacOnly,
    MacAndStatus,
    /// Accumulate Z/S bits into `REG_STEP_REM` (`W28`) with a single `ORR`.
    StickyAccum,
    /// Final committed FMAC (`k <= N - 4`) with prior `StickyAccum` in `W28`.
    CommitFinalStatus,
    /// Single committed FMAC (`k <= N - 4`) with no prior `StickyAccum`.
    CommitSingleStatus,
    /// Final committed FMAC (`k <= N - 4`) when only `mac_flags` is live.
    CommitFinalMacOnly,
    /// Final 3 cycles (`k > N - 4`): write directly into static FIFO slot `0..=2`.
    StaticTail(u8),
}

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
    let mut visited = [0u64; 32];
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
            if !matches!(lower, LowerOp::Branch { .. }) && !push(pc.wrapping_add(16)) {
                return (code_reads_mac, code_reads_status);
            }
        } else if !push(pc.wrapping_add(8)) {
            return (code_reads_mac, code_reads_status);
        }
    }
    (reaches_mac, reaches_status)
}

fn compute_block_mac_modes(
    pairs: &[(u16, UpperCtrl, UpperOp, LowerOp)],
    reaches_mac: bool,
    reaches_status: bool,
    exit_reaches_mac: bool,
    ends_with_ebit: bool,
) -> [MacTrackMode; MAX_BLOCK_PAIRS] {
    let mut modes = [MacTrackMode::None; MAX_BLOCK_PAIRS];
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

    let mark_exit_live = |n: usize, modes: &mut [MacTrackMode; MAX_BLOCK_PAIRS]| {
        if n >= 4 {
            for j in (0..=n - 4).rev() {
                if is_fmac_upper(pairs[j].2) {
                    modes[j] = MacTrackMode::MacOnly;
                    break;
                }
            }
        }
        for j in n.saturating_sub(3)..n {
            if is_fmac_upper(pairs[j].2) {
                modes[j] = MacTrackMode::MacOnly;
            }
        }
    };

    let mut has_later_fm = [false; MAX_BLOCK_PAIRS];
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
            if exit_reaches_mac || has_later_fm[k] {
                mark_exit_live(k, &mut modes);
            }
        }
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

    if ends_with_ebit && count >= 2 && (exit_reaches_mac || has_later_fm[count - 2]) {
        mark_exit_live(count - 2, &mut modes);
    }
    if exit_reaches_mac {
        mark_exit_live(count, &mut modes);
    }
    modes
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopMode {
    None,
    Cop2Ready { wait_fdiv: bool },
    VifReady { wait_path1: bool },
}

impl VuJit {
    /// Allocates W^X code memory via `forge-jit-memory` and emits AArch64/NEON
    /// entry/exit trampolines for the given vector unit (`Unit::Vu0` or `Unit::Vu1`).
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
        let (
            enter_fn,
            exit_trampoline,
            exit_uncompiled_trampoline,
            exit_interp_trampoline,
            exit_near_limit_trampoline,
            xgkick_thunk,
        ) = emit_trampolines(&mut code.memory, &mut asm)?;
        code.begin();

        let ctx = Box::new(VuJitContext {
            lane_masks: build_lane_masks(),
            exp_mask: [0x7F80_0000; 4],
            max_finite_mask: [0x7F7F_FFFF; 4],
            sign_mask: [0x8000_0000; 4],
            abs_mask: [0x7FFF_FFFF; 4],
            mac_z_weights: [0x08, 0x04, 0x02, 0x01],
            mac_s_weights: [0x80, 0x40, 0x20, 0x10],
            itof4_scale: [f32::to_bits(1.0 / 16.0); 4],
            itof12_scale: [f32::to_bits(1.0 / 4096.0); 4],
            itof15_scale: [f32::to_bits(1.0 / 32768.0); 4],
            ftoi4_scale: [f32::to_bits(16.0); 4],
            ftoi12_scale: [f32::to_bits(4096.0); 4],
            ftoi15_scale: [f32::to_bits(32768.0); 4],
            snap_vf: [0; 4],
            mac_to_status_lut: build_mac_to_status_lut(),
            vf_ptr: core::ptr::null_mut(),
            vi_ptr: core::ptr::null_mut(),
            data_ptr: core::ptr::null_mut(),
            acc_ptr: core::ptr::null_mut(),
            dispatch_ptr: core::ptr::null(),
            short_dispatch_ptr: core::ptr::null(),
            exit_trampoline,
            efu_helper: jit_efu_helper as *const () as *const u8,
            xgkick_helper: jit_xgkick_helper as *const () as *const u8,
            xgkick_thunk,
            xgkick_pipe_ptr: core::ptr::null_mut(),
            xgkick_ready_ptr: core::ptr::null_mut(),
            xgkick_data_len: 0,
            xgkick_sink_fn: core::ptr::null(),
            xgkick_sink_data: core::ptr::null_mut(),
            cycles: 0,
            limit: 0,
            fdiv_ready_at: u64::MAX,
            efu_ready_at: u64::MAX,
            clip_p_at: [u64::MAX; 4],
            clip_p_bits: [0; 4],
            mac_p_at: [u64::MAX; 4],
            mac_p_val: [0; 4],
            q: 0,
            pending_q: 0,
            p_reg: 0,
            pending_p: 0,
            i_reg: 0,
            clip_flags: 0,
            mac_flags: 0,
            status_flags: 0,
            tpc: 0,
            br_target: 0,
            exit_reason: EXIT_LIMIT,
            vif_itop: 0,
            vif_top: 0,
            xgkick_addr: 0,
            vi_branch_delay_val: 0,
            vi_branch_delay_reg: 0,
            vi_branch_delay_at: u64::MAX,
            branch_pending: 0,
            interlock_released: 0,
        });

        Ok(Self {
            unit,
            slots,
            code_mask,
            data_qw_mask,
            code,
            enter_fn,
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

    /// Enables or disables fast approximate math and inline VU1 `XGKICK`.
    pub fn set_fast_math(&mut self, on: bool) {
        if self.fast_math != on {
            self.fast_math = on;
            self.invalidate_all();
        }
    }

    /// Returns whether fast approximate math is enabled.
    #[must_use]
    pub const fn fast_math(&self) -> bool {
        self.fast_math
    }

    /// Invalidates all compiled microprogram blocks and resets the code cache.
    pub fn invalidate_all(&mut self) {
        self.code.memory.reset();
        let (
            enter_fn,
            exit_trampoline,
            exit_uncompiled_trampoline,
            exit_interp_trampoline,
            exit_near_limit_trampoline,
            xgkick_thunk,
        ) = emit_trampolines(&mut self.code.memory, &mut self.asm)
            .expect("vu-jit a64 trampolines fit in code cache");
        self.code.begin();
        self.enter_fn = enter_fn;
        self.exit_trampoline = exit_trampoline;
        self.exit_uncompiled_trampoline = exit_uncompiled_trampoline;
        self.exit_interp_trampoline = exit_interp_trampoline;
        self.exit_near_limit_trampoline = exit_near_limit_trampoline;
        self.ctx.exit_trampoline = exit_trampoline;
        self.ctx.xgkick_thunk = xgkick_thunk;
        self.ctx.dispatch_ptr = core::ptr::null();
        self.ctx.short_dispatch_ptr = core::ptr::null();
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

    fn select_or_create_program(&mut self, code: &[u8]) {
        let hash = hash_vu_code(code);
        if !self.programs.is_empty() {
            let cur = &self.programs[self.active_prog];
            if cur.hash == hash && cur.code_snapshot.as_slice() == code {
                self.ctx.dispatch_ptr = cur.dispatch.as_ptr();
                self.ctx.short_dispatch_ptr = cur.short_dispatch.as_ptr();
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
            code_has_m_bit,
            short_dispatch: vec![self.exit_near_limit_trampoline; self.slots],
            incoming_links: vec![Vec::new(); self.slots],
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
    }

    /// Advances `vu` to `to` using native AArch64/NEON compiled blocks whenever possible.
    pub fn catch_up(&mut self, vu: &mut Vu, to: Cycle) {
        if self.unit == Unit::Vu1 {
            self.catch_up_inner::<true, _>(vu, to, None::<fn(&[u8]) -> usize>, StopMode::None);
        } else {
            if self.run_vu0_fast(vu, to, to, true) {
                if vu.at < to {
                    if vu.fmac.is_active() {
                        vu.fmac.advance_by(
                            to - vu.at,
                            &mut vu.mac_flags,
                            &mut vu.clip_flags,
                            &mut vu.status_flags,
                        );
                    }
                    vu.at = to;
                }
                return;
            }
            self.catch_up_inner::<false, _>(vu, to, None::<fn(&[u8]) -> usize>, StopMode::None);
        }
    }

    /// Advances VU0 up to `to`, stopping immediately when VU0 micro-mode and FDIV are idle.
    pub fn catch_up_until_cop2_ready(&mut self, vu: &mut Vu, to: Cycle) {
        self.catch_up_until_cop2_ready_ex(vu, to, true);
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

    /// Same as [`Self::catch_up_until_cop2_ready_ex`], additionally advancing
    /// post-exit FMAC MAC flags directly to `min_commit_at` when VU0 finishes
    /// before `min_commit_at` with `!fdiv.busy` and no pending clip flags.
    pub fn catch_up_until_cop2_ready_at(
        &mut self,
        vu: &mut Vu,
        min_commit_at: Cycle,
        to: Cycle,
        wait_fdiv: bool,
    ) {
        if to <= vu.at || (!vu.running && (!wait_fdiv || !vu.fdiv.busy)) {
            return;
        }
        if !vu.running && vu.fdiv.busy && wait_fdiv && !vu.fmac.is_active() {
            let need = u64::from(vu.fdiv.cycles_left).max(1);
            let avail = to - vu.at;
            let step = avail.min(need);
            if step > 0 {
                vu.fdiv.advance(step, &mut vu.q, &mut vu.status_flags);
                vu.at += step;
            }
            return;
        }
        if self.run_vu0_fast(vu, min_commit_at, to, wait_fdiv) {
            return;
        }
        if !vu.running && vu.fdiv.busy && wait_fdiv && !vu.fmac.is_active() && to > vu.at {
            let need = u64::from(vu.fdiv.cycles_left).max(1);
            let step = (to - vu.at).min(need);
            if step > 0 {
                vu.fdiv.advance(step, &mut vu.q, &mut vu.status_flags);
                vu.at += step;
            }
            return;
        }
        self.catch_up_inner::<false, _>(
            vu,
            to,
            None::<fn(&[u8]) -> usize>,
            StopMode::Cop2Ready { wait_fdiv },
        );
    }

    /// Runs VU0 to its program's end when that is one block and a waiting `QMTC2.I` to `vf`
    /// can proceed after the `E`-bit pair (or after the block ends when it has no `M` bit).
    /// Returns the cycle at which `QMTC2.I` may proceed.
    pub fn run_to_end_with_release(&mut self, vu: &mut Vu, vf: u8, limit: Cycle) -> Option<Cycle> {
        self.run_to_end_with_release_at(vu, vf, 0, limit)
    }

    /// Same as [`Self::run_to_end_with_release`], advancing post-exit FMAC state
    /// directly to `min_commit_at` when `min_commit_at > end`.
    pub fn run_to_end_with_release_at_from_ee(
        &mut self,
        vu: &mut Vu,
        vf: u8,
        min_commit_at: Cycle,
        limit: Cycle,
    ) -> Option<Cycle> {
        self.run_to_end_with_release_at(vu, vf, min_commit_at, limit)
    }

    /// `None`: direct EE->VU0 bridge is currently implemented on x86-64 only.
    pub fn prepare_direct_bridge(
        &mut self,
        _vu: &mut Vu,
        _deadline_ptr: *mut u64,
        _slice_cycles: Cycle,
        _clean: bool,
    ) -> Option<ps2_types::bus::Vu0DirectBridge> {
        None
    }

    /// No-op on AArch64.
    pub fn flush_direct_deferred(&mut self, _vu: &mut Vu) {}

    /// No-op on AArch64.
    pub fn clear_direct_ready(&mut self) {}

    /// Same as [`Self::run_to_end_with_release`], advancing post-exit FMAC state
    /// directly to `min_commit_at` when `min_commit_at > end`.
    pub fn run_to_end_with_release_at(
        &mut self,
        vu: &mut Vu,
        vf: u8,
        min_commit_at: Cycle,
        limit: Cycle,
    ) -> Option<Cycle> {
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
            || (block.early != 0 && ((block.delay_uses >> (vf & 0x1F)) & 1) != 0)
        {
            return None;
        }
        let (any_haz, haz_conflicts) = entry_hazard_conflicts(vu, prog.entry_reads[slot]);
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
        if !haz_conflicts && !any_clip {
            let ptr = prog.dispatch[slot];
            if ptr != self.exit_uncompiled_trampoline && ptr != self.exit_interp_trampoline {
                if any_flags {
                    self.load_pending_mac_flags(vu, start_at);
                }
                self.run_vu0_single_block_fast(vu, ptr, tpc, start_at, end, min_commit_at, any_haz);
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
    /// `!branch_pending` (also handling pending delayed MAC flags without hazards
    /// or clips). Returns `true` when VU0 stopped with `!vu.running` and
    /// satisfied `wait_fdiv`.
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
        let (any_haz, haz_conflicts) = entry_hazard_conflicts(vu, prog.entry_reads[slot]);
        if haz_conflicts {
            return false;
        }
        let start_at = vu.at;
        if start_at.saturating_add(u64::from(prog.block_cycles[slot])) > to {
            return false;
        }
        if any_flags {
            self.load_pending_mac_flags(vu, start_at);
        }
        self.run_vu0_single_block_fast(vu, ptr, tpc, start_at, to, min_commit_at, any_haz);
        !vu.running && (!wait_fdiv || !vu.fdiv.busy)
    }

    /// Zero-marshalling fast entry for clean compiled VU0 microprograms
    /// (`!fdiv.busy`, no colliding hazards or clip flags, `!e_delay`, `!branch_pending`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run_vu0_single_block_fast(
        &mut self,
        vu: &mut Vu,
        ptr: *const u8,
        tpc: u16,
        start_at: Cycle,
        end: Cycle,
        min_commit_at: Cycle,
        any_haz: bool,
    ) {
        vu.vf[0] = [POS_ZERO, POS_ZERO, POS_ZERO, ONE];
        vu.vi[0] = 0;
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
            ctx.cycles = vu.at;
            ctx.limit = end;
            ctx.fdiv_ready_at = u64::MAX;
            ctx.q = vu.q;
            ctx.pending_q = vu.fdiv.pending_q;
            ctx.i_reg = vu.i;
            ctx.clip_flags = vu.clip_flags & 0x00FF_FFFF;
            ctx.mac_flags = u32::from(vu.mac_flags);
            ctx.status_flags = u32::from(vu.status_flags);
            ctx.tpc = u32::from(tpc);
            ctx.br_target = 0;
            ctx.exit_reason = EXIT_LIMIT;
            ctx.vif_itop = vu.signals.vif_itop;
            if vu.vi_branch_delay_reg != 0 {
                ctx.vi_branch_delay_at = vu.at;
                ctx.vi_branch_delay_reg = u16::from(vu.vi_branch_delay_reg);
                ctx.vi_branch_delay_val = vu.vi_branch_delay_val;
            } else {
                ctx.vi_branch_delay_at = u64::MAX;
                ctx.vi_branch_delay_reg = 0;
                ctx.vi_branch_delay_val = 0;
            }
            ctx.branch_pending = 0;
            ctx.interlock_released = u8::from(vu.interlock_released);
        }
        self.stats.entries += 1;
        let ctx_ptr: *mut VuJitContext = &mut *self.ctx;
        // SAFETY: `ptr` is valid compiled AArch64 code for this program and all
        // pointers in `ctx_ptr` remain uniquely borrowed for the synchronous call.
        unsafe {
            (self.enter_fn)(ctx_ptr, ptr);
        }
        let end_at = self.ctx.cycles;
        vu.at = end_at;
        vu.tpc = (self.ctx.tpc as u16) & self.code_mask;
        vu.q = self.ctx.q;
        vu.i = self.ctx.i_reg;
        vu.clip_flags = self.ctx.clip_flags & 0x00FF_FFFF;
        vu.mac_flags = self.ctx.mac_flags as u16;
        vu.status_flags = self.ctx.status_flags as u16;
        vu.interlock_released = self.ctx.interlock_released != 0;
        if self.ctx.branch_pending != 0 {
            vu.branch_pending = true;
            vu.branch_target = (self.ctx.br_target as u16) & self.code_mask;
        }
        if self.ctx.fdiv_ready_at != u64::MAX {
            if self.ctx.fdiv_ready_at <= end_at {
                vu.q = self.ctx.pending_q;
                vu.fdiv.busy = false;
                vu.fdiv.cycles_left = 0;
            } else {
                vu.fdiv.busy = true;
                vu.fdiv.pending_q = self.ctx.pending_q;
                vu.fdiv.cycles_left = (self.ctx.fdiv_ready_at - end_at).min(255) as u8;
            }
            self.ctx.fdiv_ready_at = u64::MAX;
        }
        if self.ctx.exit_reason == EXIT_EBIT_DONE {
            vu.running = false;
            vu.e_delay = false;
        }
        if vu.running && self.ctx.vi_branch_delay_at == end_at {
            vu.vi_branch_delay_reg = self.ctx.vi_branch_delay_reg as u8;
            vu.vi_branch_delay_val = self.ctx.vi_branch_delay_val;
        } else {
            vu.vi_branch_delay_reg = 0;
            vu.vi_branch_delay_val = 0;
        }
        // When VU0 has already finished before `min_commit_at` with no active FDIV
        // or pending CLIP flags, advance MAC flags directly to `min_commit_at` so
        // callers skip `FmacPipe::advance_by`.
        let commit_at = if min_commit_at > end_at
            && !vu.running
            && !vu.fdiv.busy
            && self.ctx.clip_p_at[0] == u64::MAX
        {
            vu.at = min_commit_at;
            vu.fmac.flags = [ps2_vu::pipeline::FlagWrite::default(); 4];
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
                    if has_mac {
                        vu.mac_flags = val;
                        update_status_from_mac(&mut vu.status_flags, val);
                    }
                    if has_status {
                        vu.status_flags = (vu.status_flags & 0x003F) | sticky;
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

    /// Advances VU0 up to `to`, stopping when VU0 micro-mode (and optionally FDIV) finishes.
    pub fn catch_up_until_cop2_ready_ex(&mut self, vu: &mut Vu, to: Cycle, wait_fdiv: bool) {
        self.catch_up_until_cop2_ready_at(vu, 0, to, wait_fdiv);
    }

    /// Advances VU1 to `to`, streaming `XGKICK` PATH1 quadwords as contiguous slices.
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

    /// Advances VU1 up to `to` with direct slice PATH1 streaming, stopping when VIF1 can resume.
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

    /// Advances VU1 to `to`, streaming `XGKICK` PATH1 quadwords directly into `on_path1_qw`.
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

    /// Advances VU1 up to `to` with direct PATH1 streaming, stopping when VIF1 can resume.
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

            if IS_VU1
                && !vu.running
                && !vu.e_delay
                && !vu.fdiv.busy
                && !vu.efu.busy
                && let Some(sink) = path1_sink.as_mut()
            {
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
            if vu.at.saturating_add(u64::from(self.programs[self.active_prog].block_cycles[slot]))
                > to
            {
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
                ctx.cycles = start_at;
                ctx.fdiv_ready_at = fdiv_ready_at;
                if IS_VU1 {
                    ctx.efu_ready_at = efu_ready_at;
                }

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
                                *f = ps2_vu::pipeline::FlagWrite::default();
                            } else {
                                any_left = true;
                            }
                        }
                    }
                    fmac_flags_drained = !any_left;
                    if n_clips > 0 {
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

                ctx.q = vu.q;
                ctx.pending_q = vu.fdiv.pending_q;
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
                if vu.vi_branch_delay_reg != 0 {
                    ctx.vi_branch_delay_at = start_at;
                    ctx.vi_branch_delay_reg = u16::from(vu.vi_branch_delay_reg);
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
                // SAFETY: `enter_fn` and `ptr` are valid AArch64/NEON machine code in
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
                    if !vu.xgkick.stall_after_second {
                        let next_tpc = (self.ctx.tpc as u16) & self.code_mask;
                        let next_slot = usize::from(next_tpc >> 3);
                        let mut next_ptr = self.programs[self.active_prog].dispatch[next_slot];
                        if next_ptr == self.exit_uncompiled_trampoline {
                            next_ptr = self.compile_block(&vu.code, next_tpc);
                        }
                        if next_ptr != self.exit_interp_trampoline {
                            let target_ptr = if end_at.saturating_add(u64::from(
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
                                self.ctx.cycles = end_at;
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
                vu.q = self.ctx.q;
                vu.i = self.ctx.i_reg;
                vu.clip_flags = self.ctx.clip_flags & 0x00FF_FFFF;
                if !IS_VU1 {
                    vu.interlock_released = self.ctx.interlock_released != 0;
                }
                if self.ctx.branch_pending != 0 {
                    vu.branch_pending = true;
                    vu.branch_target = (self.ctx.br_target as u16) & self.code_mask;
                }
                if reason != EXIT_EBIT_DONE && self.ctx.vi_branch_delay_at == end_at {
                    vu.vi_branch_delay_reg = self.ctx.vi_branch_delay_reg as u8;
                    vu.vi_branch_delay_val = self.ctx.vi_branch_delay_val;
                } else {
                    vu.vi_branch_delay_reg = 0;
                    vu.vi_branch_delay_val = 0;
                }

                if self.ctx.fdiv_ready_at == u64::MAX {
                    vu.fdiv.busy = false;
                    vu.fdiv.cycles_left = 0;
                } else if self.ctx.fdiv_ready_at <= end_at {
                    vu.q = self.ctx.pending_q;
                    vu.fdiv.busy = false;
                    vu.fdiv.cycles_left = 0;
                } else {
                    vu.fdiv.busy = true;
                    vu.fdiv.pending_q = self.ctx.pending_q;
                    vu.fdiv.cycles_left = (self.ctx.fdiv_ready_at - end_at).min(255) as u8;
                }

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

                let mut next_flag_slot = 0usize;
                if track_mac {
                    vu.mac_flags = self.ctx.mac_flags as u16;
                    if track_status {
                        vu.status_flags = self.ctx.status_flags as u16;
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
                                if has_mac {
                                    vu.mac_flags = val;
                                    if track_status {
                                        update_status_from_mac(&mut vu.status_flags, val);
                                    }
                                }
                                if has_status && track_status {
                                    vu.status_flags = (vu.status_flags & 0x003F) | sticky;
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
                    self.ctx.clip_p_at = [u64::MAX; 4];
                    self.ctx.clip_p_bits = [0; 4];
                }

                if xgkick_handled {
                    break;
                }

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
                    EXIT_UNCOMPILED | EXIT_NEAR_LIMIT => {}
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
        let inline_xgkick = is_vu1 && self.fast_math;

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
        let mut slow_exits: Vec<(Label, u16, u16, u32, u16)> = Vec::new();
        let mut stall_limit_exits: Vec<StallLimitExit> = Vec::new();
        let mut fdiv_near_limit_exits: Vec<FdivNearLimitExit> = Vec::new();
        let mut mid_limit_exits: Vec<(Label, u16, u16, Option<u16>, u32, u16)> = Vec::new();
        let mut pending_links: Vec<VuPendingLink> = Vec::new();

        let release_at_end = (!is_vu1 && !step_checked && ends_with_ebit)
            .then(|| compute_release_at_end(&pairs[..count]))
            .flatten();

        let body_len = if ends_with_branch || ends_with_ebit {
            count - 2
        } else if ends_with_xgkick {
            count - 1
        } else {
            count
        };

        let is_self_loop = if !step_checked && ends_with_branch {
            let (br_pc, _, _, br_lower) = pairs[body_len];
            let (_, ds_ctrl, ds_upper, ds_lower) = pairs[body_len + 1];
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
                let fallthrough_tpc = pairs[body_len + 1].0.wrapping_add(8) & mask;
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
            let (_, ds_ctrl, ds_upper, ds_lower) = pairs[body_len + 1];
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
            if ends_with_branch && !branch_ds_inlineable { count - 1 } else { count };
        let can_fast_mac = !step_checked
            && !is_self_loop
            && (reaches_mac || reaches_status)
            && effective_count >= 4
            && !pairs[..effective_count].iter().any(|p| {
                matches!(
                    p.3,
                    LowerOp::Fmand { .. }
                        | LowerOp::Fmeq { .. }
                        | LowerOp::Fmor { .. }
                        | LowerOp::Fsand { .. }
                        | LowerOp::Fseq { .. }
                        | LowerOp::Fsor { .. }
                        | LowerOp::Fsset { .. }
                        | LowerOp::WaitQ
                        | LowerOp::Div { .. }
                        | LowerOp::Sqrt { .. }
                        | LowerOp::Rsqrt { .. }
                        | LowerOp::WaitP
                        | LowerOp::Efu { .. }
                )
            });
        let mut has_sticky_accum = false;
        let mac_modes = if can_fast_mac {
            let mut m = [MacTrackMode::None; MAX_BLOCK_PAIRS];
            let last_committed =
                (0..=effective_count - 4).rev().find(|&k| is_fmac_upper(pairs[k].2));
            if reaches_status {
                if let Some(lc) = last_committed {
                    for k in 0..lc {
                        if is_fmac_upper(pairs[k].2) {
                            m[k] = MacTrackMode::StickyAccum;
                            has_sticky_accum = true;
                        }
                    }
                    m[lc] = if has_sticky_accum {
                        MacTrackMode::CommitFinalStatus
                    } else {
                        MacTrackMode::CommitSingleStatus
                    };
                }
            } else if exit_reaches_mac && let Some(lc) = last_committed {
                m[lc] = MacTrackMode::CommitFinalMacOnly;
            }
            if reaches_status || exit_reaches_mac {
                let mut tail = [0usize; 3];
                let mut tail_len = 0usize;
                for (k, p) in
                    pairs.iter().enumerate().take(effective_count).skip(effective_count - 3)
                {
                    if is_fmac_upper(p.2) {
                        tail[tail_len] = k;
                        tail_len += 1;
                    }
                }
                for (i, &k) in tail.iter().take(tail_len).enumerate() {
                    m[k] = MacTrackMode::StaticTail((tail_len - 1 - i) as u8);
                }
            }
            m
        } else if step_checked && reaches_mac && exit_reaches_mac && !reaches_status {
            let mut m = [MacTrackMode::None; MAX_BLOCK_PAIRS];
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
                ends_with_ebit,
            )
        };
        let commit_status = reaches_status;

        let br_hazard = if ends_with_branch && pairs[body_len].3.is_cond_branch() {
            let br_lower = pairs[body_len].3;
            if body_len == 0 {
                BranchViHazard::Dynamic
            } else if let Some(r) = vi_branch_hazard_reg_for(pairs[body_len - 1].3, is_vu1) {
                if cond_branch_reads(br_lower, r) {
                    BranchViHazard::Static(r)
                } else {
                    BranchViHazard::None
                }
            } else {
                BranchViHazard::None
            }
        } else {
            BranchViHazard::None
        };

        let mut record_vi_delay = [None; MAX_BLOCK_PAIRS];
        for (idx, slot_rec) in record_vi_delay.iter_mut().enumerate().take(effective_count) {
            if let Some(r) = vi_branch_hazard_reg_for(pairs[idx].3, is_vu1) {
                let needed = (step_checked && !(ends_with_ebit && idx + 1 == effective_count))
                    || (ends_with_branch
                        && br_hazard == BranchViHazard::Static(r)
                        && idx + 1 == body_len)
                    || (!ends_with_ebit && !ends_with_xgkick && idx + 1 == effective_count);
                if needed {
                    *slot_rec = Some(r);
                }
            }
        }

        let alloc = select_reg_alloc(
            &pairs[..effective_count],
            &record_vi_delay[..effective_count],
            is_self_loop,
            is_vu1,
        );
        let mut san = SanTrack::new();
        let mut vfc = VuVfCache::new();
        let mut dirty_vf: u32 = if is_self_loop { u32::MAX } else { 0 };
        let mut dirty_vi: u16 = if is_self_loop { u16::MAX } else { 0 };
        let lbl_near_limit = self.asm.new_label();
        if !step_checked {
            self.asm.add_imm64(Reg::X0, REG_CYCLES, effective_count as u16);
            self.asm.cmp_reg64(Reg::X0, REG_LIMIT);
            self.asm.b_cond(Cond::Hi, lbl_near_limit);
            if can_fast_mac {
                let lbl_no_pre_mac = self.asm.new_label();
                self.asm.ldr64_imm(Reg::X1, REG_CTX, OFF_MAC_P_AT);
                self.asm.cmn_imm64(Reg::X1, 1);
                self.asm.b_cond(Cond::Eq, lbl_no_pre_mac);
                emit_commit_mac(&mut self.asm, effective_count as u16, reaches_status);
                self.asm.bind(lbl_no_pre_mac);
                if has_sticky_accum {
                    self.asm.mov_imm32(REG_STEP_REM, 0);
                }
            }
        } else {
            self.asm.sub_reg64(REG_STEP_REM, REG_LIMIT, REG_CYCLES);
        }
        for &(reg, vreg, kind, _written, live_in) in alloc.vf_entries() {
            match kind {
                VfPinKind::RoFmac => {
                    self.asm.ldr_q_imm(vreg, REG_VF, vf_off(reg));
                    emit_sanitize_f32_vec(&mut self.asm, vreg);
                    san.mark_vf(reg, 0x0F, true);
                }
                VfPinKind::Rw => {
                    if live_in || is_self_loop {
                        self.asm.ldr_q_imm(vreg, REG_VF, vf_off(reg));
                    }
                }
            }
        }
        for &(reg, hreg, _written, live_in) in alloc.vi_entries() {
            if live_in || is_self_loop {
                self.asm.ldrh_imm(hreg, REG_VI, vi_off(reg));
            }
        }
        let lbl_loop_head = self.asm.new_label();
        if is_self_loop {
            self.asm.bind(lbl_loop_head);
        }

        for (idx, &(cur_pc, ctrl, upper, lower)) in pairs.iter().enumerate().take(body_len) {
            emit_pair(
                &mut self.asm,
                upper,
                lower,
                cur_pc,
                idx as u16,
                (effective_count - idx) as u16,
                step_checked,
                None,
                record_vi_delay[idx],
                self.data_qw_mask,
                is_vu1,
                mac_modes[idx],
                commit_status,
                &alloc,
                &mut san,
                &mut vfc,
                &mut dirty_vf,
                &mut dirty_vi,
                &mut stall_limit_exits,
                &mut fdiv_near_limit_exits,
            );
            if !is_vu1 && ctrl.m {
                self.asm.mov_imm32(Reg::X0, 1);
                self.asm.strb_imm(Reg::X0, REG_CTX, OFF_INTERLOCK_RELEASED);
            }
            if step_checked
                && (idx + 1 < body_len
                    || ends_with_ebit
                    || ends_with_xgkick
                    || ends_with_branch
                    || stopped_interp)
            {
                let lbl_mid = self.asm.new_label();
                let next_pc = cur_pc.wrapping_add(8) & mask;
                mid_limit_exits.push((
                    lbl_mid,
                    next_pc,
                    (idx + 1) as u16,
                    None,
                    dirty_vf,
                    dirty_vi,
                ));
                self.asm.subs_imm64(REG_STEP_REM, REG_STEP_REM, 1);
                self.asm.b_cond(Cond::Eq, lbl_mid);
            }
        }

        if ends_with_ebit {
            let e_idx = body_len;
            let (e_pc, e_ctrl, e_upper, e_lower) = pairs[e_idx];
            let (ds_pc, ds_ctrl, ds_upper, ds_lower) = pairs[e_idx + 1];
            let lbl_ebit_ok = self.asm.new_label();
            let lbl_need_interp = self.asm.new_label();
            slow_exits.push((lbl_need_interp, e_pc, e_idx as u16, dirty_vf, dirty_vi));
            self.asm.add_imm64(Reg::X0, REG_CYCLES, (e_idx + 2) as u16);
            self.asm.cmp_reg64(Reg::X0, REG_LIMIT);
            self.asm.b_cond(Cond::Ls, lbl_ebit_ok);
            self.asm.add_imm64(Reg::X0, REG_CYCLES, e_idx as u16);
            self.asm.cmp_reg64(Reg::X0, REG_LIMIT);
            self.asm.b_cond(Cond::Lo, lbl_need_interp);
            emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi);
            self.asm.mov_reg64(REG_CYCLES, Reg::X0);
            self.asm.mov_imm32(Reg::X0, u32::from(e_pc));
            self.asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
            self.asm.mov_imm32(Reg::X1, EXIT_LIMIT);
            self.asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
            self.asm.br(REG_EXIT);
            self.asm.bind(lbl_ebit_ok);

            emit_pair(
                &mut self.asm,
                e_upper,
                e_lower,
                e_pc,
                e_idx as u16,
                (effective_count - e_idx) as u16,
                false,
                None,
                record_vi_delay[e_idx],
                self.data_qw_mask,
                is_vu1,
                mac_modes[e_idx],
                commit_status,
                &alloc,
                &mut san,
                &mut vfc,
                &mut dirty_vf,
                &mut dirty_vi,
                &mut stall_limit_exits,
                &mut fdiv_near_limit_exits,
            );
            if !is_vu1 && e_ctrl.m {
                self.asm.mov_imm32(Reg::X0, 1);
                self.asm.strb_imm(Reg::X0, REG_CTX, OFF_INTERLOCK_RELEASED);
            }
            emit_pair(
                &mut self.asm,
                ds_upper,
                ds_lower,
                ds_pc,
                (e_idx + 1) as u16,
                (effective_count - (e_idx + 1)) as u16,
                false,
                None,
                record_vi_delay[e_idx + 1],
                self.data_qw_mask,
                is_vu1,
                mac_modes[e_idx + 1],
                commit_status,
                &alloc,
                &mut san,
                &mut vfc,
                &mut dirty_vf,
                &mut dirty_vi,
                &mut stall_limit_exits,
                &mut fdiv_near_limit_exits,
            );
            if !is_vu1 && ds_ctrl.m {
                self.asm.mov_imm32(Reg::X0, 1);
                self.asm.strb_imm(Reg::X0, REG_CTX, OFF_INTERLOCK_RELEASED);
            }
            emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi);
            let next_pc = ds_pc.wrapping_add(8) & mask;
            self.asm.add_imm64(REG_CYCLES, REG_CYCLES, count as u16);
            self.asm.mov_imm32(Reg::X0, u32::from(next_pc));
            self.asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
            self.asm.mov_imm32(Reg::X1, EXIT_EBIT_DONE);
            self.asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
            self.asm.br(REG_EXIT);
        } else if ends_with_xgkick {
            let x_idx = body_len;
            let (x_pc, _x_ctrl, x_upper, x_lower) = pairs[x_idx];
            let LowerOp::XgKick { is } = x_lower else { unreachable!() };
            emit_upper(
                &mut self.asm,
                x_upper,
                x_idx as u16,
                mac_modes[x_idx],
                &alloc,
                &mut san,
                &mut vfc,
            );
            if let Some(u_fd) = upper_dest_vf(x_upper) {
                dirty_vf |= 1u32 << u_fd;
            }
            let r = is & 0x0F;
            if r == 0 {
                self.asm.mov_imm32(Reg::X0, 0);
            } else {
                let src = emit_read_vi(&mut self.asm, Reg::X0, r, &alloc);
                self.asm.and_low_bits32(Reg::X0, src, 10);
                self.asm.lsl_imm32(Reg::X0, Reg::X0, 4);
            }
            self.asm.strh_imm(Reg::X0, REG_CTX, OFF_XGKICK_ADDR);
            emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi);
            let next_pc = x_pc.wrapping_add(8) & mask;
            self.asm.add_imm64(REG_CYCLES, REG_CYCLES, count as u16);
            self.asm.mov_imm32(Reg::X0, u32::from(next_pc));
            self.asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
            self.asm.mov_imm32(Reg::X1, EXIT_XGKICK);
            self.asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
            self.asm.br(REG_EXIT);
        } else if ends_with_branch {
            let br_idx = body_len;
            let (br_pc, br_ctrl, br_upper, br_lower) = pairs[br_idx];
            let (ds_pc, ds_ctrl, ds_upper, ds_lower) = pairs[br_idx + 1];

            emit_upper(
                &mut self.asm,
                br_upper,
                br_idx as u16,
                mac_modes[br_idx],
                &alloc,
                &mut san,
                &mut vfc,
            );
            if let Some(u_fd) = upper_dest_vf(br_upper) {
                dirty_vf |= 1u32 << u_fd;
            }
            if !is_vu1 && br_ctrl.m {
                self.asm.mov_imm32(Reg::X0, 1);
                self.asm.strb_imm(Reg::X0, REG_CTX, OFF_INTERLOCK_RELEASED);
            }
            emit_branch_target(
                &mut self.asm,
                br_lower,
                br_pc,
                mask,
                br_hazard,
                &alloc,
                &mut dirty_vi,
            );

            if branch_ds_inlineable {
                let fallthrough_tpc = ds_pc.wrapping_add(8) & mask;
                if step_checked {
                    let lbl_br_lim = self.asm.new_label();
                    mid_limit_exits.push((
                        lbl_br_lim,
                        ds_pc,
                        (br_idx + 1) as u16,
                        Some(fallthrough_tpc),
                        dirty_vf,
                        dirty_vi,
                    ));
                    self.asm.subs_imm64(REG_STEP_REM, REG_STEP_REM, 1);
                    self.asm.b_cond(Cond::Eq, lbl_br_lim);
                }
                emit_pair(
                    &mut self.asm,
                    ds_upper,
                    ds_lower,
                    ds_pc,
                    (br_idx + 1) as u16,
                    (effective_count - (br_idx + 1)) as u16,
                    step_checked,
                    Some(fallthrough_tpc),
                    record_vi_delay[br_idx + 1],
                    self.data_qw_mask,
                    is_vu1,
                    mac_modes[br_idx + 1],
                    commit_status,
                    &alloc,
                    &mut san,
                    &mut vfc,
                    &mut dirty_vf,
                    &mut dirty_vi,
                    &mut stall_limit_exits,
                    &mut fdiv_near_limit_exits,
                );
                if !is_vu1 && ds_ctrl.m {
                    self.asm.mov_imm32(Reg::X0, 1);
                    self.asm.strb_imm(Reg::X0, REG_CTX, OFF_INTERLOCK_RELEASED);
                }
                self.asm.add_imm64(REG_CYCLES, REG_CYCLES, count as u16);
                let static_taken = static_branch_target(br_lower, br_pc, mask);
                if matches!(br_lower, LowerOp::Branch { .. } | LowerOp::BranchAndLink { .. })
                    && let Some(target_tpc) = static_taken
                {
                    emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi);
                    emit_chain_dispatch_const(&mut self.asm, target_tpc, &mut pending_links);
                } else {
                    self.asm.ldr32_imm(Reg::X0, REG_CTX, OFF_BR_TARGET);
                    if is_self_loop {
                        let lbl_loop_exit = self.asm.new_label();
                        self.asm.mov_imm32(Reg::X1, u32::from(start_tpc));
                        self.asm.cmp_reg32(Reg::X0, Reg::X1);
                        self.asm.b_cond(Cond::Ne, lbl_loop_exit);
                        self.asm.add_imm64(Reg::X1, REG_CYCLES, effective_count as u16);
                        self.asm.cmp_reg64(Reg::X1, REG_LIMIT);
                        self.asm.b_cond(Cond::Ls, lbl_loop_head);
                        emit_flush_alloc(&mut self.asm, &alloc, u32::MAX, u16::MAX);
                        self.asm.cmp_reg64(REG_CYCLES, REG_LIMIT);
                        self.asm.b_cond(Cond::Lo, lbl_near_limit);
                        self.asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
                        self.asm.mov_imm32(Reg::X1, EXIT_LIMIT);
                        self.asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
                        self.asm.br(REG_EXIT);
                        self.asm.bind(lbl_loop_exit);
                        emit_flush_alloc(&mut self.asm, &alloc, u32::MAX, u16::MAX);
                        emit_chain_dispatch_const(
                            &mut self.asm,
                            fallthrough_tpc,
                            &mut pending_links,
                        );
                    } else if let Some(taken_tpc) = static_taken {
                        emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi);
                        emit_chain_dispatch_pair(
                            &mut self.asm,
                            taken_tpc,
                            fallthrough_tpc,
                            &mut pending_links,
                        );
                    } else {
                        emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi);
                        emit_chain_dispatch(&mut self.asm);
                    }
                }
            } else {
                emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi);
                self.asm.add_imm64(REG_CYCLES, REG_CYCLES, (br_idx + 1) as u16);
                self.asm.mov_imm32(Reg::X0, u32::from(ds_pc));
                self.asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
                self.asm.mov_imm32(Reg::X1, 1);
                self.asm.strb_imm(Reg::X1, REG_CTX, OFF_BRANCH_PENDING);
                self.asm.mov_imm32(Reg::X1, EXIT_INTERP);
                self.asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
                self.asm.br(REG_EXIT);
            }
        } else if stopped_interp {
            emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi);
            let next_pc = start_tpc.wrapping_add((count * 8) as u16) & mask;
            self.asm.add_imm64(REG_CYCLES, REG_CYCLES, count as u16);
            self.asm.mov_imm32(Reg::X0, u32::from(next_pc));
            self.asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
            self.asm.mov_imm32(Reg::X1, EXIT_INTERP);
            self.asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
            self.asm.br(REG_EXIT);
        } else {
            emit_flush_alloc(&mut self.asm, &alloc, dirty_vf, dirty_vi);
            let next_pc = start_tpc.wrapping_add((count * 8) as u16) & mask;
            self.asm.add_imm64(REG_CYCLES, REG_CYCLES, count as u16);
            emit_chain_dispatch_const(&mut self.asm, next_pc, &mut pending_links);
        }

        if !step_checked {
            self.asm.bind(lbl_near_limit);
            self.asm.ldr64_imm(Reg::X1, REG_CTX, OFF_SHORT_DISPATCH_PTR);
            self.asm.mov_imm32(Reg::X0, u32::from(start_tpc));
            self.asm.ldr64_reg(Reg::X16, Reg::X1, Reg::X0);
            self.asm.br(Reg::X16);
        }

        for (lbl, pc_at, cycles_done, delay_fallthrough, ex_vf, ex_vi) in mid_limit_exits {
            self.asm.bind(lbl);
            emit_flush_alloc(&mut self.asm, &alloc, ex_vf, ex_vi);
            self.asm.add_imm64(REG_CYCLES, REG_CYCLES, cycles_done);
            self.asm.mov_imm32(Reg::X0, u32::from(pc_at));
            self.asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
            if let Some(fallthrough) = delay_fallthrough {
                self.asm.ldr32_imm(Reg::X0, REG_CTX, OFF_BR_TARGET);
                self.asm.mov_imm32(Reg::X1, u32::from(fallthrough));
                self.asm.cmp_reg32(Reg::X0, Reg::X1);
                self.asm.cset32(Reg::X0, Cond::Ne);
                self.asm.strb_imm(Reg::X0, REG_CTX, OFF_BRANCH_PENDING);
            }
            self.asm.mov_imm32(Reg::X1, EXIT_LIMIT);
            self.asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
            self.asm.br(REG_EXIT);
        }

        for (lbl, pc_at, cycles_done, ex_vf, ex_vi) in slow_exits {
            self.asm.bind(lbl);
            emit_flush_alloc(&mut self.asm, &alloc, ex_vf, ex_vi);
            if cycles_done > 0 {
                self.asm.add_imm64(REG_CYCLES, REG_CYCLES, cycles_done);
            }
            self.asm.mov_imm32(Reg::X0, u32::from(pc_at));
            self.asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
            self.asm.mov_imm32(Reg::X1, EXIT_INTERP);
            self.asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
            self.asm.br(REG_EXIT);
        }

        for (lbl, pc_at, delay_fallthrough, ex_vf, ex_vi) in stall_limit_exits {
            self.asm.bind(lbl);
            emit_flush_alloc(&mut self.asm, &alloc, ex_vf, ex_vi);
            self.asm.mov_reg64(REG_CYCLES, REG_LIMIT);
            self.asm.mov_imm32(Reg::X0, u32::from(pc_at));
            self.asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
            if let Some(fallthrough) = delay_fallthrough {
                self.asm.ldr32_imm(Reg::X0, REG_CTX, OFF_BR_TARGET);
                self.asm.mov_imm32(Reg::X1, u32::from(fallthrough));
                self.asm.cmp_reg32(Reg::X0, Reg::X1);
                self.asm.cset32(Reg::X0, Cond::Ne);
                self.asm.strb_imm(Reg::X0, REG_CTX, OFF_BRANCH_PENDING);
            }
            self.asm.mov_imm32(Reg::X1, EXIT_LIMIT);
            self.asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
            self.asm.br(REG_EXIT);
        }

        for (lbl, pc_at, delay_fallthrough, commit_fdiv, ex_vf, ex_vi) in fdiv_near_limit_exits {
            self.asm.bind(lbl);
            emit_flush_alloc(&mut self.asm, &alloc, ex_vf, ex_vi);
            self.asm.mov_reg64(REG_CYCLES, Reg::X2);
            if let Some(fallthrough) = delay_fallthrough {
                self.asm.mov_imm32(Reg::X0, u32::from(pc_at));
                self.asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
                self.asm.ldr32_imm(Reg::X0, REG_CTX, OFF_BR_TARGET);
                self.asm.mov_imm32(Reg::X1, u32::from(fallthrough));
                self.asm.cmp_reg32(Reg::X0, Reg::X1);
                self.asm.cset32(Reg::X0, Cond::Ne);
                self.asm.strb_imm(Reg::X0, REG_CTX, OFF_BRANCH_PENDING);
                self.asm.mov_imm32(Reg::X1, EXIT_NEAR_LIMIT);
                self.asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
                self.asm.br(REG_EXIT);
            } else {
                if commit_fdiv {
                    self.asm.ldr32_imm(Reg::X1, REG_CTX, OFF_PENDING_Q);
                    self.asm.str32_imm(Reg::X1, REG_CTX, OFF_Q);
                    self.asm.mov_imm64(Reg::X1, u64::MAX);
                    self.asm.str64_imm(Reg::X1, REG_CTX, OFF_FDIV_READY_AT);
                }
                self.asm.ldr64_imm(Reg::X1, REG_CTX, OFF_SHORT_DISPATCH_PTR);
                self.asm.mov_imm32(Reg::X0, u32::from(pc_at));
                self.asm.ldr64_reg(Reg::X16, Reg::X1, Reg::X0);
                self.asm.br(Reg::X16);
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
                    let word = encode_b_rel26(link.site, tptr).to_le_bytes();
                    // SAFETY: Nothing executes in `self.code` during compilation,
                    // and `link.site` points to the 4-byte `b rel26` just pushed.
                    unsafe {
                        let _ = self.code.memory.patch(link.site, &word);
                    }
                }
            }
            return ptr;
        }

        prog.dispatch[slot] = ptr;
        prog.block_cycles[slot] = effective_count as u8;
        prog.entry_reads[slot] = entry_reads_mask(code, (slot as u16) << 3);
        if let Some(release) = release_at_end
            && let Some(dst) = prog.release_at_end.get_mut(slot)
        {
            *dst = release;
        }

        for (link, target_tpc) in links {
            let tslot = usize::from(target_tpc >> 3);
            prog.incoming_links[tslot].push(link);
            let tptr = prog.dispatch[tslot];
            if tptr != self.exit_uncompiled_trampoline && tptr != self.exit_interp_trampoline {
                let word = encode_b_rel26(link.site, tptr).to_le_bytes();
                // SAFETY: Nothing executes in `self.code` during `compile_block`,
                // and `link.site` points to the 4-byte `b rel26` just pushed.
                unsafe {
                    let _ = self.code.memory.patch(link.site, &word);
                }
            }
        }
        for &ls in &prog.incoming_links[slot] {
            let word = encode_b_rel26(ls.site, ptr).to_le_bytes();
            // SAFETY: Nothing executes in `self.code` during `compile_block`,
            // and `ls.site` is a valid 4-byte `b rel26` site in `self.code`.
            unsafe {
                let _ = self.code.memory.patch(ls.site, &word);
            }
        }
        ptr
    }
}

fn emit_reload_pinned_neon(a: &mut Asm) {
    a.ldp_q_imm(V_EXP_MASK, V_MAX_FINITE, REG_CTX, OFF_EXP_MASK as i32);
    a.ldp_q_imm(V_SIGN_MASK, V_ABS_MASK, REG_CTX, OFF_SIGN_MASK as i32);
    a.ldp_q_imm(V_MAC_Z_W, V_MAC_S_W, REG_CTX, OFF_MAC_Z_WEIGHTS as i32);
    a.ldr64_imm(Reg::X0, REG_CTX, OFF_ACC_PTR);
    a.ldr_q_imm(V_ACC, Reg::X0, 0);
}

fn emit_trampolines(
    code: &mut CodeMemory,
    asm: &mut Asm,
) -> Result<(EnterFn, *const u8, *const u8, *const u8, *const u8, *const u8), String> {
    // 1. Exit trampoline: save cycles + live ACC, restore host FPCR (only if changed), D8..D15, X19..X30, ret.
    asm.clear();
    asm.str64_imm(REG_CYCLES, REG_CTX, OFF_CYCLES);
    asm.ldr64_imm(Reg::X0, REG_CTX, OFF_ACC_PTR);
    asm.str_q_imm(V_ACC, Reg::X0, 0);
    asm.mov_imm32(Reg::X0, VU_FPCR);
    let lbl_skip_restore_fpcr = asm.new_label();
    asm.cmp_reg32(REG_SAVED_FPCR, Reg::X0);
    asm.b_cond(Cond::Eq, lbl_skip_restore_fpcr);
    asm.msr_fpcr(REG_SAVED_FPCR);
    asm.bind(lbl_skip_restore_fpcr);
    asm.ldp_d_imm(VReg::V8, VReg::V9, Reg::Sp, 96);
    asm.ldp_d_imm(VReg::V10, VReg::V11, Reg::Sp, 112);
    asm.ldp_d_imm(VReg::V12, VReg::V13, Reg::Sp, 128);
    asm.ldp_d_imm(VReg::V14, VReg::V15, Reg::Sp, 144);
    asm.ldp64_imm(Reg::X19, Reg::X20, Reg::Sp, 16);
    asm.ldp64_imm(Reg::X21, Reg::X22, Reg::Sp, 32);
    asm.ldp64_imm(Reg::X23, Reg::X24, Reg::Sp, 48);
    asm.ldp64_imm(Reg::X25, Reg::X26, Reg::Sp, 64);
    asm.ldp64_imm(Reg::X27, Reg::X28, Reg::Sp, 80);
    asm.ldp64_imm(Reg::X29, Reg::X30, Reg::Sp, 0);
    asm.add_imm64(Reg::Sp, Reg::Sp, 160);
    asm.ret();
    code.align(16);
    let exit_ptr = code.push(asm.finish()).ok_or("failed to allocate vu a64 exit trampoline")?;

    // 2. Uncompiled target trampoline (`W0 = next_tpc`).
    asm.clear();
    asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
    asm.mov_imm32(Reg::X1, EXIT_UNCOMPILED);
    asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
    asm.br(REG_EXIT);
    code.align(16);
    let uncompiled_ptr =
        code.push(asm.finish()).ok_or("failed to allocate vu a64 uncompiled trampoline")?;

    // 3. Non-inlineable target trampoline (`W0 = next_tpc`).
    asm.clear();
    asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
    asm.mov_imm32(Reg::X1, EXIT_INTERP);
    asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
    asm.br(REG_EXIT);
    code.align(16);
    let interp_ptr =
        code.push(asm.finish()).ok_or("failed to allocate vu a64 interp trampoline")?;

    // 4. Uncompiled step-checked tail trampoline (`W0 = next_tpc`).
    asm.clear();
    asm.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
    asm.mov_imm32(Reg::X1, EXIT_NEAR_LIMIT);
    asm.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
    asm.br(REG_EXIT);
    code.align(16);
    let near_limit_ptr =
        code.push(asm.finish()).ok_or("failed to allocate vu a64 near-limit trampoline")?;

    // 5. Entry trampoline: `X0 = ctx`, `X1 = block_ptr`.
    // Stack frame (160 B, 16B-aligned):
    //   [SP +   0.. 16]: (X29, X30)
    //   [SP +  16.. 96]: X19..X28
    //   [SP +  96..160]: D8..D15
    asm.clear();
    asm.sub_imm64(Reg::Sp, Reg::Sp, 160);
    asm.stp64_imm(Reg::X29, Reg::X30, Reg::Sp, 0);
    asm.mov_reg64(Reg::X29, Reg::Sp);
    asm.stp64_imm(Reg::X19, Reg::X20, Reg::Sp, 16);
    asm.stp64_imm(Reg::X21, Reg::X22, Reg::Sp, 32);
    asm.stp64_imm(Reg::X23, Reg::X24, Reg::Sp, 48);
    asm.stp64_imm(Reg::X25, Reg::X26, Reg::Sp, 64);
    asm.stp64_imm(Reg::X27, Reg::X28, Reg::Sp, 80);
    asm.stp_d_imm(VReg::V8, VReg::V9, Reg::Sp, 96);
    asm.stp_d_imm(VReg::V10, VReg::V11, Reg::Sp, 112);
    asm.stp_d_imm(VReg::V12, VReg::V13, Reg::Sp, 128);
    asm.stp_d_imm(VReg::V14, VReg::V15, Reg::Sp, 144);
    asm.mov_reg64(REG_CTX, Reg::X0);
    asm.mov_reg64(Reg::X16, Reg::X1);
    asm.mrs_fpcr(REG_SAVED_FPCR);
    asm.mov_imm32(Reg::X0, VU_FPCR);
    let lbl_skip_set_fpcr = asm.new_label();
    asm.cmp_reg32(REG_SAVED_FPCR, Reg::X0);
    asm.b_cond(Cond::Eq, lbl_skip_set_fpcr);
    asm.msr_fpcr(Reg::X0);
    asm.bind(lbl_skip_set_fpcr);
    asm.ldp64_imm(REG_VF, REG_VI, REG_CTX, OFF_VF_PTR as i32);
    asm.ldp64_imm(REG_DATA, Reg::X0, REG_CTX, OFF_DATA_PTR as i32);
    asm.ldp64_imm(REG_DISPATCH, REG_EXIT, REG_CTX, OFF_DISPATCH_PTR as i32);
    asm.ldr64_imm(REG_CYCLES, REG_CTX, OFF_CYCLES);
    asm.ldr64_imm(REG_LIMIT, REG_CTX, OFF_LIMIT);
    asm.ldp_q_imm(V_EXP_MASK, V_MAX_FINITE, REG_CTX, OFF_EXP_MASK as i32);
    asm.ldp_q_imm(V_SIGN_MASK, V_ABS_MASK, REG_CTX, OFF_SIGN_MASK as i32);
    asm.ldp_q_imm(V_MAC_Z_W, V_MAC_S_W, REG_CTX, OFF_MAC_Z_WEIGHTS as i32);
    asm.ldr_q_imm(V_ACC, Reg::X0, 0);
    asm.br(Reg::X16);
    code.align(16);
    let enter_ptr = code.push(asm.finish()).ok_or("failed to allocate vu a64 enter trampoline")?;

    // SAFETY: `enter_ptr` points to the AAPCS64 entry trampoline just emitted
    // into W^X executable memory in `code`.
    let enter_fn: EnterFn = unsafe { core::mem::transmute(enter_ptr) };

    // 6. Inline VU1 `XGKICK` thunk (`W1 = aligned byte address`): preserves all
    //    live caller-saved VI (`X7..=X15`), VF (`V16..=V31`), `V_ACC`, and
    //    pinned NEON constants (`V8..=V14`) across `jit_xgkick_helper(ctx, addr)`.
    // Stack frame (352 B, 16B-aligned):
    //   [SP +   0.. 80]: X30, X7..=X15
    //   [SP +  80.. 96]: V_ACC (Q12)
    //   [SP +  96..352]: V16..=V31
    asm.clear();
    asm.sub_imm64(Reg::Sp, Reg::Sp, 352);
    asm.stp64_imm(Reg::X30, Reg::X7, Reg::Sp, 0);
    asm.stp64_imm(Reg::X8, Reg::X9, Reg::Sp, 16);
    asm.stp64_imm(Reg::X10, Reg::X11, Reg::Sp, 32);
    asm.stp64_imm(Reg::X12, Reg::X13, Reg::Sp, 48);
    asm.stp64_imm(Reg::X14, Reg::X15, Reg::Sp, 64);
    asm.str_q_imm(V_ACC, Reg::Sp, 80);
    const THUNK_VFS: [VReg; 16] = [
        VReg::V16,
        VReg::V17,
        VReg::V18,
        VReg::V19,
        VReg::V20,
        VReg::V21,
        VReg::V22,
        VReg::V23,
        VReg::V24,
        VReg::V25,
        VReg::V26,
        VReg::V27,
        VReg::V28,
        VReg::V29,
        VReg::V30,
        VReg::V31,
    ];
    for (i, &v) in THUNK_VFS.iter().enumerate() {
        asm.str_q_imm(v, Reg::Sp, 96 + (i as u32) * 16);
    }
    asm.mov_imm32(Reg::X0, VU_FPCR);
    let lbl_skip_host_fpcr = asm.new_label();
    asm.cmp_reg32(REG_SAVED_FPCR, Reg::X0);
    asm.b_cond(Cond::Eq, lbl_skip_host_fpcr);
    asm.msr_fpcr(REG_SAVED_FPCR);
    asm.bind(lbl_skip_host_fpcr);
    asm.mov_reg64(Reg::X0, REG_CTX);
    asm.ldr64_imm(Reg::X16, REG_CTX, OFF_XGKICK_HELPER);
    asm.blr(Reg::X16);
    asm.mov_imm32(Reg::X0, VU_FPCR);
    let lbl_skip_vu_fpcr = asm.new_label();
    asm.cmp_reg32(REG_SAVED_FPCR, Reg::X0);
    asm.b_cond(Cond::Eq, lbl_skip_vu_fpcr);
    asm.msr_fpcr(Reg::X0);
    asm.bind(lbl_skip_vu_fpcr);
    asm.ldr_q_imm(V_EXP_MASK, REG_CTX, OFF_EXP_MASK);
    asm.ldr_q_imm(V_MAX_FINITE, REG_CTX, OFF_MAX_FINITE_MASK);
    asm.ldr_q_imm(V_SIGN_MASK, REG_CTX, OFF_SIGN_MASK);
    asm.ldr_q_imm(V_ABS_MASK, REG_CTX, OFF_ABS_MASK);
    asm.ldr_q_imm(V_MAC_Z_W, REG_CTX, OFF_MAC_Z_WEIGHTS);
    asm.ldr_q_imm(V_MAC_S_W, REG_CTX, OFF_MAC_S_WEIGHTS);
    asm.ldr_q_imm(V_ACC, Reg::Sp, 80);
    for (i, &v) in THUNK_VFS.iter().enumerate() {
        asm.ldr_q_imm(v, Reg::Sp, 96 + (i as u32) * 16);
    }
    asm.ldp64_imm(Reg::X14, Reg::X15, Reg::Sp, 64);
    asm.ldp64_imm(Reg::X12, Reg::X13, Reg::Sp, 48);
    asm.ldp64_imm(Reg::X10, Reg::X11, Reg::Sp, 32);
    asm.ldp64_imm(Reg::X8, Reg::X9, Reg::Sp, 16);
    asm.ldp64_imm(Reg::X30, Reg::X7, Reg::Sp, 0);
    asm.add_imm64(Reg::Sp, Reg::Sp, 352);
    asm.ret();
    code.align(16);
    let xgkick_thunk = code.push(asm.finish()).ok_or("failed to allocate vu a64 xgkick thunk")?;

    Ok((enter_fn, exit_ptr, uncompiled_ptr, interp_ptr, near_limit_ptr, xgkick_thunk))
}

fn emit_chain_dispatch_const(a: &mut Asm, target_tpc: u16, pending_links: &mut Vec<VuPendingLink>) {
    let lbl_limit = a.new_label();
    let lbl_fallback = a.new_label();
    a.cmp_reg64(REG_CYCLES, REG_LIMIT);
    a.b_cond(Cond::Hs, lbl_limit);
    let site_off = a.b_patchable(lbl_fallback);
    pending_links.push(VuPendingLink { site_off, target_tpc });

    a.bind(lbl_fallback);
    a.mov_imm32(Reg::X0, u32::from(target_tpc));
    a.ldr64_reg(Reg::X16, REG_DISPATCH, Reg::X0);
    a.br(Reg::X16);

    a.bind(lbl_limit);
    a.mov_imm32(Reg::X0, u32::from(target_tpc));
    a.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
    a.mov_imm32(Reg::X1, EXIT_LIMIT);
    a.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
    a.br(REG_EXIT);
}

fn emit_chain_dispatch_pair(
    a: &mut Asm,
    taken_tpc: u16,
    fallthrough_tpc: u16,
    pending_links: &mut Vec<VuPendingLink>,
) {
    let lbl_limit = a.new_label();
    let lbl_taken = a.new_label();
    let lbl_fallback_fall = a.new_label();
    let lbl_fallback_taken = a.new_label();
    a.cmp_reg64(REG_CYCLES, REG_LIMIT);
    a.b_cond(Cond::Hs, lbl_limit);
    a.mov_imm32(Reg::X1, u32::from(taken_tpc));
    a.cmp_reg32(Reg::X0, Reg::X1);
    a.b_cond(Cond::Eq, lbl_taken);
    let fall_site = a.b_patchable(lbl_fallback_fall);
    pending_links.push(VuPendingLink { site_off: fall_site, target_tpc: fallthrough_tpc });

    a.bind(lbl_taken);
    let taken_site = a.b_patchable(lbl_fallback_taken);
    pending_links.push(VuPendingLink { site_off: taken_site, target_tpc: taken_tpc });

    a.bind(lbl_fallback_fall);
    a.ldr64_reg(Reg::X16, REG_DISPATCH, Reg::X0);
    a.br(Reg::X16);

    a.bind(lbl_fallback_taken);
    a.ldr64_reg(Reg::X16, REG_DISPATCH, Reg::X0);
    a.br(Reg::X16);

    a.bind(lbl_limit);
    a.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
    a.mov_imm32(Reg::X1, EXIT_LIMIT);
    a.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
    a.br(REG_EXIT);
}

/// Direct O(1) dispatch for `W0 = next_tpc` (already 8-byte aligned = slot * 8).
fn emit_chain_dispatch(a: &mut Asm) {
    let lbl_limit = a.new_label();
    a.cmp_reg64(REG_CYCLES, REG_LIMIT);
    a.b_cond(Cond::Hs, lbl_limit);
    a.ldr64_reg(Reg::X16, REG_DISPATCH, Reg::X0);
    a.br(Reg::X16);

    a.bind(lbl_limit);
    a.str32_imm(Reg::X0, REG_CTX, OFF_TPC);
    a.mov_imm32(Reg::X1, EXIT_LIMIT);
    a.str32_imm(Reg::X1, REG_CTX, OFF_EXIT_REASON);
    a.br(REG_EXIT);
}

#[inline]
const fn can_inline_upper(op: UpperOp) -> bool {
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
        | LowerOp::Xitop { .. }
        | LowerOp::Xtop { .. } => true,
        LowerOp::Mfp { .. } | LowerOp::WaitP | LowerOp::Efu { .. } => is_vu1,
        LowerOp::XgKick { .. } => inline_xgkick,
        _ => false,
    }
}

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
const fn vf_off(r: u8) -> u32 {
    ((r & 0x1F) as u32) * 16
}

#[inline]
const fn vi_off(r: u8) -> u32 {
    ((r & 0x0F) as u32) * 2
}

/// Emits masked write of `src` to `[base + off]` using `V2`/`V3` as scratch.
fn emit_masked_store_vec(a: &mut Asm, base: Reg, off: u32, dest: FieldMask, src: VReg) {
    let m = dest.0 & 0x0F;
    if m == 0 {
        return;
    }
    if m == 0x0F {
        a.str_q_imm(src, base, off);
        return;
    }
    a.ldr_q_imm(VReg::V2, REG_CTX, OFF_LANE_MASKS + u32::from(m) * 16);
    a.ldr_q_imm(VReg::V3, base, off);
    a.v_bit(VReg::V3, src, VReg::V2);
    a.str_q_imm(VReg::V3, base, off);
}

/// Emits masked write of `src` to `[base + index]` using `V2`/`V3` as scratch.
fn emit_masked_store_reg(a: &mut Asm, base: Reg, index: Reg, dest: FieldMask, src: VReg) {
    let m = dest.0 & 0x0F;
    if m == 0 {
        return;
    }
    if m == 0x0F {
        a.str_q_reg(src, base, index);
        return;
    }
    a.ldr_q_imm(VReg::V2, REG_CTX, OFF_LANE_MASKS + u32::from(m) * 16);
    a.ldr_q_reg(VReg::V3, base, index);
    a.v_bit(VReg::V3, src, VReg::V2);
    a.str_q_reg(VReg::V3, base, index);
}

/// Commits `pending_q -> q` if `fdiv_ready_at <= cycles + cycle_idx`.
fn emit_fdiv_check_commit(a: &mut Asm, cycle_idx: u16) {
    let lbl_done = a.new_label();
    a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx);
    a.ldr64_imm(Reg::X1, REG_CTX, OFF_FDIV_READY_AT);
    a.cmp_reg64(Reg::X0, Reg::X1);
    a.b_cond(Cond::Lo, lbl_done);
    a.ldr32_imm(Reg::X2, REG_CTX, OFF_PENDING_Q);
    a.str32_imm(Reg::X2, REG_CTX, OFF_Q);
    a.mov_imm64(Reg::X2, u64::MAX);
    a.str64_imm(Reg::X2, REG_CTX, OFF_FDIV_READY_AT);
    a.bind(lbl_done);
}

/// Commits any pending 4-cycle FMAC CLIP updates whose `ready_at <= cycles + cycle_idx`.
fn emit_commit_clip(a: &mut Asm, cycle_idx: u16) {
    a.add_imm64(Reg::X4, REG_CYCLES, cycle_idx);
    a.mov_imm64(Reg::X5, u64::MAX);
    a.mov_imm32(Reg::X6, 0x00FF_FFFF);
    for k in (0..4u32).rev() {
        let lbl_skip = a.new_label();
        let off_at = OFF_CLIP_P_AT + k * 8;
        let off_bits = OFF_CLIP_P_BITS + k * 4;
        a.ldr64_imm(Reg::X1, REG_CTX, off_at);
        a.cmp_reg64(Reg::X4, Reg::X1);
        a.b_cond(Cond::Lo, lbl_skip);
        a.ldr32_imm(Reg::X0, REG_CTX, OFF_CLIP_FLAGS);
        a.lsl_imm32(Reg::X0, Reg::X0, 6);
        a.ldr32_imm(Reg::X2, REG_CTX, off_bits);
        a.orr_reg32(Reg::X0, Reg::X0, Reg::X2);
        a.and_reg32(Reg::X0, Reg::X0, Reg::X6);
        a.str32_imm(Reg::X0, REG_CTX, OFF_CLIP_FLAGS);
        a.str64_imm(Reg::X5, REG_CTX, off_at);
        a.bind(lbl_skip);
    }
}

/// Updates `ctx.status_flags` from 16-bit `mac` in `W0`.
/// Clobbers `X0`, `X1`, `X2`, `X3`; preserves `X4`, `X5`, `X6` and all NEON regs.
fn emit_update_status_from_mac_w0(a: &mut Asm) {
    a.mov_imm32(Reg::X2, 0x00FF);
    a.and_reg32(Reg::X1, Reg::X0, Reg::X2);
    a.add_imm64(Reg::X3, REG_CTX, OFF_MAC_TO_STATUS_LUT as u16);
    a.ldrh_reg_lsl1(Reg::X1, Reg::X3, Reg::X1);

    let lbl_no_uo = a.new_label();
    a.mov_imm32(Reg::X2, 0xFF00);
    a.tst_reg32(Reg::X0, Reg::X2);
    a.b_cond(Cond::Eq, lbl_no_uo);

    let lbl_no_u = a.new_label();
    a.mov_imm32(Reg::X2, 0x0F00);
    a.tst_reg32(Reg::X0, Reg::X2);
    a.b_cond(Cond::Eq, lbl_no_u);
    a.mov_imm32(Reg::X2, 0x0104);
    a.orr_reg32(Reg::X1, Reg::X1, Reg::X2);
    a.bind(lbl_no_u);

    let lbl_no_o = a.new_label();
    a.mov_imm32(Reg::X2, 0xF000);
    a.tst_reg32(Reg::X0, Reg::X2);
    a.b_cond(Cond::Eq, lbl_no_o);
    a.mov_imm32(Reg::X2, 0x0208);
    a.orr_reg32(Reg::X1, Reg::X1, Reg::X2);
    a.bind(lbl_no_o);
    a.bind(lbl_no_uo);

    a.ldr32_imm(Reg::X0, REG_CTX, OFF_STATUS_FLAGS);
    a.mov_imm32(Reg::X2, 0x000F);
    a.bic_reg32(Reg::X0, Reg::X0, Reg::X2);
    a.orr_reg32(Reg::X0, Reg::X0, Reg::X1);
    a.str32_imm(Reg::X0, REG_CTX, OFF_STATUS_FLAGS);
}

/// Commits one encoded `mac_p_val` entry in `W0` (from `[REG_CTX + off_val]`).
/// Clobbers `X0`, `X1`, `X2`, `X3`; preserves `X4`, `X5`, `X6` and all NEON regs.
fn emit_commit_mac_entry(a: &mut Asm, off_val: u32, update_status: bool) {
    if !update_status {
        let lbl_skip_mac = a.new_label();
        a.tbnz(Reg::X0, 30, lbl_skip_mac);
        a.uxth32(Reg::X0, Reg::X0);
        a.str32_imm(Reg::X0, REG_CTX, OFF_MAC_FLAGS);
        a.bind(lbl_skip_mac);
        return;
    }

    let lbl_has_fsset = a.new_label();
    let lbl_done = a.new_label();
    a.tbnz(Reg::X0, 31, lbl_has_fsset);
    a.str32_imm(Reg::X0, REG_CTX, OFF_MAC_FLAGS);
    emit_update_status_from_mac_w0(a);
    a.b(lbl_done);

    a.bind(lbl_has_fsset);
    let lbl_skip_mac = a.new_label();
    a.tbnz(Reg::X0, 30, lbl_skip_mac);
    a.uxth32(Reg::X0, Reg::X0);
    a.str32_imm(Reg::X0, REG_CTX, OFF_MAC_FLAGS);
    emit_update_status_from_mac_w0(a);
    a.ldr32_imm(Reg::X0, REG_CTX, off_val);
    a.bind(lbl_skip_mac);

    a.lsr_imm32(Reg::X0, Reg::X0, 16);
    a.mov_imm32(Reg::X1, 0x0FC0);
    a.and_reg32(Reg::X0, Reg::X0, Reg::X1);
    a.ldr32_imm(Reg::X2, REG_CTX, OFF_STATUS_FLAGS);
    a.and_low_bits32(Reg::X2, Reg::X2, 6);
    a.orr_reg32(Reg::X2, Reg::X2, Reg::X0);
    a.str32_imm(Reg::X2, REG_CTX, OFF_STATUS_FLAGS);

    a.bind(lbl_done);
}

fn emit_commit_mac(a: &mut Asm, cycle_idx: u16, update_status: bool) {
    a.add_imm64(Reg::X4, REG_CYCLES, cycle_idx);
    a.mov_imm64(Reg::X5, u64::MAX);
    for k in (0..4u32).rev() {
        let lbl_skip = a.new_label();
        let off_at = OFF_MAC_P_AT + k * 8;
        let off_val = OFF_MAC_P_VAL + k * 4;
        a.ldr64_imm(Reg::X1, REG_CTX, off_at);
        a.cmp_reg64(Reg::X4, Reg::X1);
        a.b_cond(Cond::Lo, lbl_skip);
        a.ldr32_imm(Reg::X0, REG_CTX, off_val);
        emit_commit_mac_entry(a, off_val, update_status);
        a.str64_imm(Reg::X5, REG_CTX, off_at);
        a.bind(lbl_skip);
    }
}

/// Pushes an encoded MAC/FSSET entry in `W6` into slot 0 of the 4-cycle FIFO
/// ready at `cycles + cycle_idx + 4`, evicting and committing slot 3 if occupied.
/// Preserves all NEON registers.
fn emit_push_mac_entry_w6(a: &mut Asm, cycle_idx: u16, update_status: bool) {
    let lbl_slot3_empty = a.new_label();
    a.ldr64_imm(Reg::X1, REG_CTX, OFF_MAC_P_AT + 24);
    a.cmn_imm64(Reg::X1, 1);
    a.b_cond(Cond::Eq, lbl_slot3_empty);
    a.ldr32_imm(Reg::X0, REG_CTX, OFF_MAC_P_VAL + 12);
    emit_commit_mac_entry(a, OFF_MAC_P_VAL + 12, update_status);
    a.bind(lbl_slot3_empty);

    for src in (0..3u32).rev() {
        let dst = src + 1;
        a.ldr64_imm(Reg::X1, REG_CTX, OFF_MAC_P_AT + src * 8);
        a.str64_imm(Reg::X1, REG_CTX, OFF_MAC_P_AT + dst * 8);
        a.ldr32_imm(Reg::X0, REG_CTX, OFF_MAC_P_VAL + src * 4);
        a.str32_imm(Reg::X0, REG_CTX, OFF_MAC_P_VAL + dst * 4);
    }
    a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx + 4);
    a.str64_imm(Reg::X0, REG_CTX, OFF_MAC_P_AT);
    a.str32_imm(Reg::X6, REG_CTX, OFF_MAC_P_VAL);
}

/// Computes FMAC `MAC` flags (`Z` bits 3..0, `S` bits 7..4 masked by `dest`)
/// using weighted horizontal `ADDV` (zero LUT loads, exact `[x,y,z,w]` order)
/// and applies `mac_mode` (sticky register accumulation, direct final commit,
/// static tail slot placement, or 4-cycle FIFO push).
/// Preserves `val` (`V0`/`V1`), `V6..V14`, and `V16..V31`.
fn emit_schedule_mac(a: &mut Asm, val: VReg, dest: u8, cycle_idx: u16, mac_mode: MacTrackMode) {
    let d = u32::from(dest & 0x0F);
    if d == 0 {
        a.mov_imm32(Reg::X6, 0);
    } else {
        // Z (bits 3..0): exp == 0 in active lanes -> weight with V_MAC_Z_W.
        a.v_and(VReg::V2, val, V_EXP_MASK);
        a.v_movi_zero(VReg::V3);
        a.v_cmeq_4s(VReg::V2, VReg::V2, VReg::V3);
        a.v_and(VReg::V2, VReg::V2, V_MAC_Z_W);
        // S (bits 7..4): sign bit 31 == 1 -> weight with V_MAC_S_W.
        a.v_sshr_4s_imm(VReg::V3, val, 31);
        a.v_and(VReg::V3, VReg::V3, V_MAC_S_W);
        // Combine and horizontal-sum all 4 lanes in 1 instruction.
        a.v_orr(VReg::V2, VReg::V2, VReg::V3);
        a.v_addv_4s(VReg::V2, VReg::V2);
        a.fmov_s_to_w(Reg::X6, VReg::V2);
        if d != 0x0F {
            a.mov_imm32(Reg::X0, d | (d << 4));
            a.and_reg32(Reg::X6, Reg::X6, Reg::X0);
        }
    }

    match mac_mode {
        MacTrackMode::None => {}
        MacTrackMode::StickyAccum => {
            if d != 0 {
                a.orr_reg32(REG_STEP_REM, REG_STEP_REM, Reg::X6);
            }
        }
        MacTrackMode::CommitFinalStatus => {
            a.str32_imm(Reg::X6, REG_CTX, OFF_MAC_FLAGS);
            a.orr_reg32(REG_STEP_REM, REG_STEP_REM, Reg::X6);
            a.add_imm64(Reg::X3, REG_CTX, OFF_MAC_TO_STATUS_LUT as u16);
            a.ldrh_reg_lsl1(Reg::X1, Reg::X3, Reg::X6);
            a.mov_imm32(Reg::X2, 0x000F);
            a.and_reg32(Reg::X1, Reg::X1, Reg::X2);
            a.ldrh_reg_lsl1(Reg::X2, Reg::X3, REG_STEP_REM);
            a.mov_imm32(Reg::X0, 0x00C0);
            a.and_reg32(Reg::X2, Reg::X2, Reg::X0);
            a.orr_reg32(Reg::X1, Reg::X1, Reg::X2);
            a.ldr32_imm(Reg::X0, REG_CTX, OFF_STATUS_FLAGS);
            a.mov_imm32(Reg::X2, 0x000F);
            a.bic_reg32(Reg::X0, Reg::X0, Reg::X2);
            a.orr_reg32(Reg::X0, Reg::X0, Reg::X1);
            a.str32_imm(Reg::X0, REG_CTX, OFF_STATUS_FLAGS);
        }
        MacTrackMode::CommitSingleStatus => {
            a.str32_imm(Reg::X6, REG_CTX, OFF_MAC_FLAGS);
            a.add_imm64(Reg::X3, REG_CTX, OFF_MAC_TO_STATUS_LUT as u16);
            a.ldrh_reg_lsl1(Reg::X1, Reg::X3, Reg::X6);
            a.ldr32_imm(Reg::X0, REG_CTX, OFF_STATUS_FLAGS);
            a.mov_imm32(Reg::X2, 0x000F);
            a.bic_reg32(Reg::X0, Reg::X0, Reg::X2);
            a.orr_reg32(Reg::X0, Reg::X0, Reg::X1);
            a.str32_imm(Reg::X0, REG_CTX, OFF_STATUS_FLAGS);
        }
        MacTrackMode::CommitFinalMacOnly => {
            a.str32_imm(Reg::X6, REG_CTX, OFF_MAC_FLAGS);
        }
        MacTrackMode::StaticTail(slot) => {
            let s = u32::from(slot);
            a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx + 4);
            a.str64_imm(Reg::X0, REG_CTX, OFF_MAC_P_AT + s * 8);
            a.str32_imm(Reg::X6, REG_CTX, OFF_MAC_P_VAL + s * 4);
        }
        MacTrackMode::MacOnly => emit_push_mac_entry_w6(a, cycle_idx, false),
        MacTrackMode::MacAndStatus => emit_push_mac_entry_w6(a, cycle_idx, true),
    }
}

struct SanTrack {
    vf: [u8; 32],
    acc: u8,
    i_ok: bool,
}

impl SanTrack {
    const fn new() -> Self {
        let mut vf = [0u8; 32];
        vf[0] = 0x0F;
        Self { vf, acc: 0, i_ok: false }
    }

    #[inline]
    const fn vf_lanes_ok(&self, reg: u8, mask: u8) -> bool {
        (self.vf[(reg & 0x1F) as usize] & mask) == mask
    }

    #[inline]
    const fn vf_bc_ok(&self, reg: u8, bc: Bc) -> bool {
        let bit = 8u8 >> (bc.index() as u8);
        (self.vf[(reg & 0x1F) as usize] & bit) != 0
    }

    #[inline]
    const fn acc_lanes_ok(&self, mask: u8) -> bool {
        (self.acc & mask) == mask
    }

    #[inline]
    fn mark_vf(&mut self, reg: u8, mask: u8, ok: bool) {
        let r = (reg & 0x1F) as usize;
        if r == 0 {
            return;
        }
        if ok {
            self.vf[r] |= mask;
        } else {
            self.vf[r] &= !mask;
        }
    }

    #[inline]
    fn mark_acc(&mut self, mask: u8, ok: bool) {
        if ok {
            self.acc |= mask;
        } else {
            self.acc &= !mask;
        }
    }
}

/// How a pinned `vf[1..32]` register in `V16..=V31` is managed across a block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum VfPinKind {
    /// Read-only FMAC-only register: pre-sanitized on entry, never written back.
    RoFmac,
    /// General read-write register: holds raw 128-bit PS2 bits, written back if written.
    Rw,
}

/// Per-block write-back register allocation for `vf[1..32]` (`V16..=V31`) and
/// `vi[1..16]` (`X7..=X15`).
struct VuRegAlloc {
    vf_map: [Option<(VReg, VfPinKind)>; 32],
    /// `(guest_reg, hw_vreg, kind, written, live_in)`.
    vf_entries: [(u8, VReg, VfPinKind, bool, bool); 16],
    vf_len: usize,
    vi_map: [Option<Reg>; 16],
    /// `(guest_reg, hw_reg, written, live_in)`.
    vi_entries: [(u8, Reg, bool, bool); 9],
    vi_len: usize,
}

impl VuRegAlloc {
    const fn empty() -> Self {
        Self {
            vf_map: [None; 32],
            vf_entries: [(0, VReg::V16, VfPinKind::RoFmac, false, false); 16],
            vf_len: 0,
            vi_map: [None; 16],
            vi_entries: [(0, Reg::X7, false, false); 9],
            vi_len: 0,
        }
    }

    #[inline]
    fn vf_entries(&self) -> &[(u8, VReg, VfPinKind, bool, bool)] {
        &self.vf_entries[..self.vf_len]
    }

    #[inline]
    fn vi_entries(&self) -> &[(u8, Reg, bool, bool)] {
        &self.vi_entries[..self.vi_len]
    }

    #[inline]
    fn get_vf(&self, reg: u8) -> Option<(VReg, VfPinKind)> {
        self.vf_map[(reg & 0x1F) as usize]
    }

    #[inline]
    fn get_vi(&self, reg: u8) -> Option<Reg> {
        self.vi_map[(reg & 0x0F) as usize]
    }
}

/// Flushes all dirty write-back VF (`V16..V31`) and VI (`X7..X15`) registers
/// back to `Vu::vf` / `Vu::vi`. Clobbers zero GPRs, zero NEON regs, and zero flags.
fn emit_flush_alloc(a: &mut Asm, alloc: &VuRegAlloc, vf_mask: u32, vi_mask: u16) {
    for &(r, vreg, kind, written, _) in alloc.vf_entries() {
        if kind == VfPinKind::Rw && written && ((vf_mask >> r) & 1) != 0 {
            a.str_q_imm(vreg, REG_VF, vf_off(r));
        }
    }
    for &(r, hreg, written, _) in alloc.vi_entries() {
        if written && ((vi_mask >> r) & 1) != 0 {
            a.strh_imm(hreg, REG_VI, vi_off(r));
        }
    }
}

#[inline]
fn emit_mask_qw_addr(a: &mut Asm, dst: Reg, src: Reg, data_qw_mask: u32) {
    if data_qw_mask == 0x03FF {
        a.and_low_bits32(dst, src, 10);
    } else if data_qw_mask == 0x00FF {
        a.and_low_bits32(dst, src, 8);
    } else {
        a.mov_imm32(Reg::X1, data_qw_mask);
        a.and_reg32(dst, src, Reg::X1);
    }
}

/// Returns a register holding zero-extended 16-bit `vi[reg]` (either its pinned
/// `X7..X15` directly, or loaded into `scratch`).
#[inline]
fn emit_read_vi(a: &mut Asm, scratch: Reg, reg: u8, alloc: &VuRegAlloc) -> Reg {
    let r = reg & 0x0F;
    if r == 0 {
        a.mov_imm32(scratch, 0);
        scratch
    } else if let Some(hw) = alloc.get_vi(r) {
        hw
    } else {
        a.ldrh_imm(scratch, REG_VI, vi_off(r));
        scratch
    }
}

/// Loads sign-extended 16-bit `vi[reg]` into 32-bit `dst`.
#[inline]
fn emit_read_vi_signed(a: &mut Asm, dst: Reg, reg: u8, alloc: &VuRegAlloc) {
    let r = reg & 0x0F;
    if r == 0 {
        a.mov_imm32(dst, 0);
    } else if let Some(hw) = alloc.get_vi(r) {
        a.sxth32(dst, hw);
    } else {
        a.ldrsh32_imm(dst, REG_VI, vi_off(r));
    }
}

/// Writes `src` into `vi[reg]` (keeping pinned `X7..X15` zero-extended to 16 bits).
#[inline]
fn emit_write_vi(a: &mut Asm, reg: u8, src: Reg, already_u16: bool, alloc: &VuRegAlloc) {
    let r = reg & 0x0F;
    if r == 0 {
        return;
    }
    if let Some(hw) = alloc.get_vi(r) {
        if already_u16 {
            if hw != src {
                a.mov_reg32(hw, src);
            }
        } else {
            a.uxth32(hw, src);
        }
    } else {
        a.strh_imm(src, REG_VI, vi_off(r));
    }
}

/// Writes `src` into `vf[reg]` with `dest` lane mask (directly into pinned `V16..V31`
/// when write-back allocated, or into `[REG_VF + off]`).
#[inline]
fn emit_store_vf(a: &mut Asm, reg: u8, dest: FieldMask, src: VReg, alloc: &VuRegAlloc) {
    let r = reg & 0x1F;
    if r == 0 {
        return;
    }
    if let Some((vreg, VfPinKind::Rw)) = alloc.get_vf(r) {
        let m = dest.0 & 0x0F;
        if m == 0x0F {
            if vreg != src {
                a.v_mov(vreg, src);
            }
        } else if m != 0 {
            a.ldr_q_imm(VReg::V2, REG_CTX, OFF_LANE_MASKS + u32::from(m) * 16);
            a.v_bit(vreg, src, VReg::V2);
        }
    } else {
        emit_masked_store_vec(a, REG_VF, vf_off(r), dest, src);
    }
}

/// Returns `ReleaseAtEnd` metadata for a single-block VU0 program with no
/// FDIV/WaitQ stalls or internal FMAC RAW stalls whose first `M` bit sits on
/// the `E`-bit pair (early release) or that has no `M` bit at all.
fn compute_release_at_end(block: &[(u16, UpperCtrl, UpperOp, LowerOp)]) -> Option<ReleaseAtEnd> {
    let [before @ .., end, delay] = block else { return None };
    let is_fdiv = |lower| {
        matches!(
            lower,
            LowerOp::WaitQ | LowerOp::Div { .. } | LowerOp::Sqrt { .. } | LowerOp::Rsqrt { .. }
        )
    };
    if before.iter().any(|p| p.1.m) || block.iter().any(|p| is_fdiv(p.3)) {
        return None;
    }
    if end.1.m {
        // Reject blocks with internal 4-cycle FMAC RAW stalls so `end` matches exact cycles.
        for i in 0..block.len() {
            let mut w_mask = [0u8; 32];
            for_each_fmac_write(block[i].2, block[i].3, |reg, m| {
                let r = usize::from(reg & 0x1F);
                if r != 0 {
                    w_mask[r] |= m;
                }
            });
            for next in &block[(i + 1)..(i + 4).min(block.len())] {
                let mut haz = false;
                for_each_fmac_read(next.2, next.3, |reg, m| {
                    let r = usize::from(reg & 0x1F);
                    if r != 0 && (w_mask[r] & m) != 0 {
                        haz = true;
                    }
                });
                if haz {
                    return None;
                }
            }
        }
        let mut delay_uses = 0u32;
        for_each_fmac_read(delay.2, delay.3, |reg, _| delay_uses |= 1u32 << (reg & 0x1F));
        for_each_fmac_write(delay.2, delay.3, |reg, _| delay_uses |= 1u32 << (reg & 0x1F));
        Some(ReleaseAtEnd { cycles: block.len() as u8, early: 1, delay_uses })
    } else if !delay.1.m && block.len() <= u8::MAX as usize {
        Some(ReleaseAtEnd { cycles: block.len() as u8, early: 0, delay_uses: 0 })
    } else {
        None
    }
}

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

fn select_reg_alloc(
    pairs: &[(u16, UpperCtrl, UpperOp, LowerOp)],
    record_vi_delay: &[Option<u8>],
    is_self_loop: bool,
    is_vu1: bool,
) -> VuRegAlloc {
    // Blocks invoking `jit_efu_helper` clobber caller-saved X7..X15 and V16..V31.
    if is_vu1 && pairs.iter().any(|p| matches!(p.3, LowerOp::Efu { .. })) {
        return VuRegAlloc::empty();
    }
    let mut vf_uses = [0u16; 32];
    let mut vf_written = [false; 32];
    let mut vf_non_fmac_read = [false; 32];
    let mut vf_def_full = [false; 32];
    let mut vf_live_in = [false; 32];

    let mut vi_uses = [0u16; 16];
    let mut vi_written = [false; 16];
    let mut vi_def = [false; 16];
    let mut vi_live_in = [false; 16];

    let rd_vf = |r: u8,
                 non_fmac: bool,
                 uses: &mut [u16; 32],
                 nfr: &mut [bool; 32],
                 def: &[bool; 32],
                 live: &mut [bool; 32]| {
        let r = (r & 0x1F) as usize;
        if r == 0 {
            return;
        }
        uses[r] = uses[r].saturating_add(1);
        if non_fmac {
            nfr[r] = true;
        }
        if !def[r] {
            live[r] = true;
        }
    };
    let wr_vf = |r: u8,
                 dest: FieldMask,
                 uses: &mut [u16; 32],
                 written: &mut [bool; 32],
                 def: &mut [bool; 32],
                 live: &mut [bool; 32]| {
        let r = (r & 0x1F) as usize;
        if r == 0 || dest.0 == 0 {
            return;
        }
        uses[r] = uses[r].saturating_add(1);
        written[r] = true;
        if dest.0 == 0x0F {
            def[r] = true;
        } else if !def[r] {
            live[r] = true;
        }
    };
    let rd_vi = |r: u8, uses: &mut [u16; 16], def: &[bool; 16], live: &mut [bool; 16]| {
        let r = (r & 0x0F) as usize;
        if r == 0 {
            return;
        }
        uses[r] = uses[r].saturating_add(1);
        if !def[r] {
            live[r] = true;
        }
    };
    let wr_vi = |r: u8, uses: &mut [u16; 16], written: &mut [bool; 16], def: &mut [bool; 16]| {
        let r = (r & 0x0F) as usize;
        if r == 0 {
            return;
        }
        uses[r] = uses[r].saturating_add(1);
        written[r] = true;
        def[r] = true;
    };

    for (idx, &(_, _, upper, lower)) in pairs.iter().enumerate() {
        if let Some(r) = record_vi_delay[idx] {
            let ri = (r & 0x0F) as usize;
            if ri != 0 && !vi_def[ri] {
                vi_live_in[ri] = true;
            }
        }
        // Upper reads (before upper write)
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
            | UpperOp::Opmsub { fs, ft, .. } => {
                rd_vf(
                    fs,
                    false,
                    &mut vf_uses,
                    &mut vf_non_fmac_read,
                    &vf_def_full,
                    &mut vf_live_in,
                );
                rd_vf(
                    ft,
                    false,
                    &mut vf_uses,
                    &mut vf_non_fmac_read,
                    &vf_def_full,
                    &mut vf_live_in,
                );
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
            | UpperOp::MsubaQ { fs, .. } => {
                rd_vf(
                    fs,
                    false,
                    &mut vf_uses,
                    &mut vf_non_fmac_read,
                    &vf_def_full,
                    &mut vf_live_in,
                );
            }
            UpperOp::Max { fs, ft, .. }
            | UpperOp::MaxBc { fs, ft, .. }
            | UpperOp::Mini { fs, ft, .. }
            | UpperOp::MiniBc { fs, ft, .. }
            | UpperOp::Clip { fs, ft } => {
                rd_vf(fs, true, &mut vf_uses, &mut vf_non_fmac_read, &vf_def_full, &mut vf_live_in);
                rd_vf(ft, true, &mut vf_uses, &mut vf_non_fmac_read, &vf_def_full, &mut vf_live_in);
            }
            UpperOp::MaxI { fs, .. }
            | UpperOp::MiniI { fs, .. }
            | UpperOp::Abs { fs, .. }
            | UpperOp::Itof { fs, .. }
            | UpperOp::Ftoi { fs, .. } => {
                rd_vf(fs, true, &mut vf_uses, &mut vf_non_fmac_read, &vf_def_full, &mut vf_live_in);
            }
            UpperOp::Nop => {}
        }

        // Lower reads of VF happen conceptually simultaneously with upper (seeing pre-upper value).
        match lower {
            LowerOp::Move { fs, .. }
            | LowerOp::Mr32 { fs, .. }
            | LowerOp::Sq { fs, .. }
            | LowerOp::Sqi { fs, .. }
            | LowerOp::Sqd { fs, .. }
            | LowerOp::Mtir { fs, .. } => {
                rd_vf(fs, true, &mut vf_uses, &mut vf_non_fmac_read, &vf_def_full, &mut vf_live_in);
            }
            LowerOp::Div { fs, ft, .. } | LowerOp::Rsqrt { fs, ft, .. } => {
                rd_vf(fs, true, &mut vf_uses, &mut vf_non_fmac_read, &vf_def_full, &mut vf_live_in);
                rd_vf(ft, true, &mut vf_uses, &mut vf_non_fmac_read, &vf_def_full, &mut vf_live_in);
            }
            LowerOp::Sqrt { ft, .. } => {
                rd_vf(ft, true, &mut vf_uses, &mut vf_non_fmac_read, &vf_def_full, &mut vf_live_in);
            }
            _ => {}
        }

        // Upper VF write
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
            | UpperOp::MiniI { dest, fd, .. } => {
                wr_vf(fd, dest, &mut vf_uses, &mut vf_written, &mut vf_def_full, &mut vf_live_in);
            }
            UpperOp::Opmsub { fd, .. } => {
                wr_vf(
                    fd,
                    FieldMask::XYZ,
                    &mut vf_uses,
                    &mut vf_written,
                    &mut vf_def_full,
                    &mut vf_live_in,
                );
            }
            UpperOp::Abs { dest, ft, .. }
            | UpperOp::Itof { dest, ft, .. }
            | UpperOp::Ftoi { dest, ft, .. } => {
                wr_vf(ft, dest, &mut vf_uses, &mut vf_written, &mut vf_def_full, &mut vf_live_in);
            }
            _ => {}
        }

        // Lower VF writes & VI reads/writes
        match lower {
            LowerOp::Lq { dest, ft, is, .. } => {
                rd_vi(is, &mut vi_uses, &vi_def, &mut vi_live_in);
                wr_vf(ft, dest, &mut vf_uses, &mut vf_written, &mut vf_def_full, &mut vf_live_in);
            }
            LowerOp::Lqi { dest, ft, is } | LowerOp::Lqd { dest, ft, is } => {
                rd_vi(is, &mut vi_uses, &vi_def, &mut vi_live_in);
                wr_vi(is, &mut vi_uses, &mut vi_written, &mut vi_def);
                wr_vf(ft, dest, &mut vf_uses, &mut vf_written, &mut vf_def_full, &mut vf_live_in);
            }
            LowerOp::Sq { it, .. } => {
                rd_vi(it, &mut vi_uses, &vi_def, &mut vi_live_in);
            }
            LowerOp::Sqi { it, .. } | LowerOp::Sqd { it, .. } => {
                rd_vi(it, &mut vi_uses, &vi_def, &mut vi_live_in);
                wr_vi(it, &mut vi_uses, &mut vi_written, &mut vi_def);
            }
            LowerOp::Move { dest, ft, .. }
            | LowerOp::Mr32 { dest, ft, .. }
            | LowerOp::Mfp { dest, ft } => {
                wr_vf(ft, dest, &mut vf_uses, &mut vf_written, &mut vf_def_full, &mut vf_live_in);
            }
            LowerOp::Mfir { dest, ft, is } => {
                rd_vi(is, &mut vi_uses, &vi_def, &mut vi_live_in);
                wr_vf(ft, dest, &mut vf_uses, &mut vf_written, &mut vf_def_full, &mut vf_live_in);
            }
            LowerOp::Mtir { it, .. }
            | LowerOp::Fcget { it }
            | LowerOp::Xtop { it }
            | LowerOp::Xitop { it }
            | LowerOp::BranchAndLink { it, .. } => {
                wr_vi(it, &mut vi_uses, &mut vi_written, &mut vi_def);
            }
            LowerOp::Fcand { .. } | LowerOp::Fcor { .. } | LowerOp::Fceq { .. } => {
                wr_vi(1, &mut vi_uses, &mut vi_written, &mut vi_def);
            }
            LowerOp::Iadd { id, is, it }
            | LowerOp::Isub { id, is, it }
            | LowerOp::Iand { id, is, it }
            | LowerOp::Ior { id, is, it } => {
                rd_vi(is, &mut vi_uses, &vi_def, &mut vi_live_in);
                rd_vi(it, &mut vi_uses, &vi_def, &mut vi_live_in);
                wr_vi(id, &mut vi_uses, &mut vi_written, &mut vi_def);
            }
            LowerOp::Iaddi { it, is, .. }
            | LowerOp::Iaddiu { it, is, .. }
            | LowerOp::Isubiu { it, is, .. }
            | LowerOp::Ilw { it, is, .. }
            | LowerOp::Ilwr { it, is, .. }
            | LowerOp::Fmand { it, is }
            | LowerOp::Fmeq { it, is }
            | LowerOp::Fmor { it, is }
            | LowerOp::Jalr { it, is } => {
                rd_vi(is, &mut vi_uses, &vi_def, &mut vi_live_in);
                wr_vi(it, &mut vi_uses, &mut vi_written, &mut vi_def);
            }
            LowerOp::Isw { it, is, .. }
            | LowerOp::Iswr { it, is, .. }
            | LowerOp::Ibeq { is, it, .. }
            | LowerOp::Ibne { is, it, .. } => {
                rd_vi(is, &mut vi_uses, &vi_def, &mut vi_live_in);
                rd_vi(it, &mut vi_uses, &vi_def, &mut vi_live_in);
            }
            LowerOp::Ibltz { is, .. }
            | LowerOp::Ibgtz { is, .. }
            | LowerOp::Iblez { is, .. }
            | LowerOp::Ibgez { is, .. }
            | LowerOp::Jr { is }
            | LowerOp::XgKick { is } => {
                rd_vi(is, &mut vi_uses, &vi_def, &mut vi_live_in);
            }
            _ => {}
        }
    }

    let min_uses = if is_self_loop { 1u16 } else { 2u16 };
    const VREGS: [VReg; 16] = [
        VReg::V16,
        VReg::V17,
        VReg::V18,
        VReg::V19,
        VReg::V20,
        VReg::V21,
        VReg::V22,
        VReg::V23,
        VReg::V24,
        VReg::V25,
        VReg::V26,
        VReg::V27,
        VReg::V28,
        VReg::V29,
        VReg::V30,
        VReg::V31,
    ];
    const VI_REGS: [Reg; 9] =
        [Reg::X7, Reg::X8, Reg::X9, Reg::X10, Reg::X11, Reg::X12, Reg::X13, Reg::X14, Reg::X15];
    let mut out = VuRegAlloc::empty();

    let mut picked_vf = [false; 32];
    for vreg in VREGS {
        let mut best_reg = 0usize;
        let mut best_cnt = 0u16;
        for r in 1..32usize {
            if !picked_vf[r] && vf_uses[r] >= min_uses && vf_uses[r] > best_cnt {
                best_reg = r;
                best_cnt = vf_uses[r];
            }
        }
        if best_reg == 0 {
            break;
        }
        picked_vf[best_reg] = true;
        let kind = if !vf_written[best_reg] && !vf_non_fmac_read[best_reg] {
            VfPinKind::RoFmac
        } else {
            VfPinKind::Rw
        };
        out.vf_map[best_reg] = Some((vreg, kind));
        out.vf_entries[out.vf_len] =
            (best_reg as u8, vreg, kind, vf_written[best_reg], vf_live_in[best_reg]);
        out.vf_len += 1;
    }

    let mut picked_vi = [false; 16];
    for hreg in VI_REGS {
        let mut best_reg = 0usize;
        let mut best_cnt = 0u16;
        for r in 1..16usize {
            if !picked_vi[r] && vi_uses[r] >= min_uses && vi_uses[r] > best_cnt {
                best_reg = r;
                best_cnt = vi_uses[r];
            }
        }
        if best_reg == 0 {
            break;
        }
        picked_vi[best_reg] = true;
        out.vi_map[best_reg] = Some(hreg);
        out.vi_entries[out.vi_len] =
            (best_reg as u8, hreg, vi_written[best_reg], vi_live_in[best_reg]);
        out.vi_len += 1;
    }
    out
}

struct VuVfCache {
    exact_reg: u8,
    san_reg: u8,
}

impl VuVfCache {
    const fn new() -> Self {
        Self { exact_reg: 0, san_reg: 0 }
    }

    #[inline]
    fn clear_all(&mut self) {
        self.exact_reg = 0;
        self.san_reg = 0;
    }

    #[inline]
    fn invalidate(&mut self, reg: u8) {
        let r = reg & 0x1F;
        if r == 0 {
            return;
        }
        if self.exact_reg == r {
            self.exact_reg = 0;
        }
        if self.san_reg == r {
            self.san_reg = 0;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BranchViHazard {
    None,
    Static(u8),
    Dynamic,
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
/// branch hazard, valid on cycle `REG_CYCLES + cycle_idx + 1`. Clobbers `X0`.
fn emit_record_vi_branch_delay(a: &mut Asm, r: u8, cycle_idx: u16, alloc: &VuRegAlloc) {
    let src = emit_read_vi(a, Reg::X0, r, alloc);
    a.strh_imm(src, REG_CTX, OFF_VI_BRANCH_DELAY_VAL);
    a.mov_imm32(Reg::X0, u32::from(r));
    a.strh_imm(Reg::X0, REG_CTX, OFF_VI_BRANCH_DELAY_REG);
    a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx + 1);
    a.str64_imm(Reg::X0, REG_CTX, OFF_VI_BRANCH_DELAY_AT);
}

#[allow(clippy::too_many_arguments)]
fn emit_pair(
    a: &mut Asm,
    upper: UpperOp,
    lower: LowerOp,
    cur_pc: u16,
    cycle_idx: u16,
    remaining_cycles: u16,
    step_checked: bool,
    delay_fallthrough: Option<u16>,
    record_vi_delay: Option<u8>,
    data_qw_mask: u32,
    is_vu1: bool,
    mac_mode: MacTrackMode,
    commit_status: bool,
    alloc: &VuRegAlloc,
    san: &mut SanTrack,
    vfc: &mut VuVfCache,
    dirty_vf: &mut u32,
    dirty_vi: &mut u16,
    stall_limit_exits: &mut Vec<StallLimitExit>,
    fdiv_near_limit_exits: &mut Vec<FdivNearLimitExit>,
) {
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
            *dirty_vf,
            *dirty_vi,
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
            stall_limit_exits,
            fdiv_near_limit_exits,
        );
    }
    let saved_vf = upper_dest_vf(upper).filter(|&u_fd| lower_reads_vf(lower, u_fd));
    let saved_vf_san = saved_vf.map_or(0, |r| san.vf[(r & 0x1F) as usize]);
    if let Some(u_fd) = saved_vf {
        if let Some((vreg, _)) = alloc.get_vf(u_fd) {
            a.str_q_imm(vreg, REG_CTX, OFF_SNAP_VF);
        } else {
            a.ldr_q_imm(VReg::V5, REG_VF, vf_off(u_fd));
            a.str_q_imm(VReg::V5, REG_CTX, OFF_SNAP_VF);
        }
    }
    emit_upper(a, upper, cycle_idx, mac_mode, alloc, san, vfc);
    if let Some(u_fd) = upper_dest_vf(upper) {
        *dirty_vf |= 1u32 << u_fd;
    }
    if let Some(haz_reg) = record_vi_delay {
        emit_record_vi_branch_delay(a, haz_reg, cycle_idx, alloc);
    }
    let same_cycle_fmac = is_fmac_upper(upper) && mac_mode != MacTrackMode::None;
    emit_lower(
        a,
        lower,
        cycle_idx,
        saved_vf,
        data_qw_mask,
        is_vu1,
        commit_status,
        same_cycle_fmac,
        alloc,
    );
    match lower {
        LowerOp::Loi(imm) => {
            san.i_ok = (imm & 0x7F80_0000) != 0x7F80_0000;
        }
        LowerOp::Lq { dest, ft, .. }
        | LowerOp::Mfir { dest, ft, .. }
        | LowerOp::Mfp { dest, ft } => {
            san.mark_vf(ft, dest.0, false);
            vfc.invalidate(ft);
            let r = ft & 0x1F;
            if r != 0 {
                *dirty_vf |= 1u32 << r;
            }
        }
        LowerOp::Lqi { dest, ft, is } | LowerOp::Lqd { dest, ft, is } => {
            san.mark_vf(ft, dest.0, false);
            vfc.invalidate(ft);
            let r = ft & 0x1F;
            if r != 0 {
                *dirty_vf |= 1u32 << r;
            }
            let ir = is & 0x0F;
            if ir != 0 {
                *dirty_vi |= 1u16 << ir;
            }
        }
        LowerOp::Sqi { it, .. } | LowerOp::Sqd { it, .. } => {
            let ir = it & 0x0F;
            if ir != 0 {
                *dirty_vi |= 1u16 << ir;
            }
        }
        LowerOp::Efu { .. } | LowerOp::XgKick { .. } => {
            vfc.clear_all();
        }
        LowerOp::Move { dest, ft, fs } => {
            let src_mask = if saved_vf == Some(fs & 0x1F) {
                saved_vf_san
            } else {
                san.vf[(fs & 0x1F) as usize]
            };
            let ok = (src_mask & dest.0) == dest.0;
            san.mark_vf(ft, dest.0, ok);
            vfc.invalidate(ft);
            let r = ft & 0x1F;
            if r != 0 {
                *dirty_vf |= 1u32 << r;
            }
        }
        LowerOp::Mr32 { dest, ft, fs } => {
            let src_mask = if saved_vf == Some(fs & 0x1F) {
                saved_vf_san
            } else {
                san.vf[(fs & 0x1F) as usize]
            };
            san.mark_vf(ft, dest.0, src_mask == 0x0F);
            vfc.invalidate(ft);
            let r = ft & 0x1F;
            if r != 0 {
                *dirty_vf |= 1u32 << r;
            }
        }
        LowerOp::Iadd { id, .. }
        | LowerOp::Isub { id, .. }
        | LowerOp::Iand { id, .. }
        | LowerOp::Ior { id, .. } => {
            let ir = id & 0x0F;
            if ir != 0 {
                *dirty_vi |= 1u16 << ir;
            }
        }
        LowerOp::Iaddi { it, .. }
        | LowerOp::Iaddiu { it, .. }
        | LowerOp::Isubiu { it, .. }
        | LowerOp::Mtir { it, .. }
        | LowerOp::Ilw { it, .. }
        | LowerOp::Ilwr { it, .. }
        | LowerOp::Fcget { it }
        | LowerOp::Fmand { it, .. }
        | LowerOp::Fmeq { it, .. }
        | LowerOp::Fmor { it, .. }
        | LowerOp::Xitop { it }
        | LowerOp::Xtop { it } => {
            let ir = it & 0x0F;
            if ir != 0 {
                *dirty_vi |= 1u16 << ir;
            }
        }
        LowerOp::Fcand { .. } | LowerOp::Fcor { .. } | LowerOp::Fceq { .. } => {
            *dirty_vi |= 1u16 << 1;
        }
        _ => {}
    }
}

fn emit_load_vf(a: &mut Asm, dst: VReg, reg: u8, saved_vf: Option<u8>, alloc: &VuRegAlloc) {
    let r = reg & 0x1F;
    if saved_vf == Some(r) {
        a.ldr_q_imm(dst, REG_CTX, OFF_SNAP_VF);
    } else if let Some((vreg, _)) = alloc.get_vf(r) {
        if dst != vreg {
            a.v_mov(dst, vreg);
        }
    } else {
        a.ldr_q_imm(dst, REG_VF, vf_off(r));
    }
}

fn emit_load_vf_lane_u32(
    a: &mut Asm,
    dst: Reg,
    reg: u8,
    lane: usize,
    saved_vf: Option<u8>,
    alloc: &VuRegAlloc,
) {
    let r = reg & 0x1F;
    if saved_vf == Some(r) {
        a.ldr32_imm(dst, REG_CTX, OFF_SNAP_VF + (lane as u32) * 4);
    } else if let Some((vreg, _)) = alloc.get_vf(r) {
        a.v_umov_w(dst, vreg, lane as u8);
    } else {
        a.ldr32_imm(dst, REG_VF, vf_off(r) + (lane as u32) * 4);
    }
}

/// Sanitizes lanes in `v` with PS2 exponent `0xFF` to IEEE finite `sign | 0x7F7F_FFFF`
/// in 5 NEON instructions using pinned `V_EXP_MASK`, `V_MAX_FINITE`, `V_SIGN_MASK`.
/// Clobbers `V2`, `V3`.
fn emit_sanitize_f32_vec(a: &mut Asm, v: VReg) {
    a.v_and(VReg::V3, v, V_EXP_MASK);
    a.v_cmeq_4s(VReg::V3, VReg::V3, V_EXP_MASK);
    a.v_and(VReg::V2, v, V_SIGN_MASK);
    a.v_orr(VReg::V2, VReg::V2, V_MAX_FINITE);
    a.v_bit(v, VReg::V2, VReg::V3);
}

/// Sanitizes a scalar 32-bit PS2 float in `reg` if `exp == 0xFF` -> `sign | 0x7F7F_FFFF`.
fn emit_sanitize_f32_gpr(a: &mut Asm, reg: Reg, scratch: Reg, mask_tmp: Reg) {
    let lbl_ok = a.new_label();
    a.mov_imm32(mask_tmp, 0x7F80_0000);
    a.and_reg32(scratch, reg, mask_tmp);
    a.cmp_reg32(scratch, mask_tmp);
    a.b_cond(Cond::Ne, lbl_ok);
    a.mov_imm32(mask_tmp, 0x8000_0000);
    a.and_reg32(reg, reg, mask_tmp);
    a.mov_imm32(mask_tmp, 0x7F7F_FFFF);
    a.orr_reg32(reg, reg, mask_tmp);
    a.bind(lbl_ok);
}

/// Exact branchless PS2 float `MAX` (`is_min == false`) or `MINI` (`is_min == true`)
/// over `V0` (`a`) and `V1` (`b`), returning the result in `V0`.
/// Clobbers `V1..V5`; preserves `V6..V14` and `V16..V31`.
fn emit_ps2_minmax(a: &mut Asm, is_min: bool) {
    a.v_movi_zero(VReg::V5);

    // Flush denormals (exp == 0 -> signed zero) in V0 and V1.
    a.v_and(VReg::V2, VReg::V0, V_EXP_MASK);
    a.v_cmeq_4s(VReg::V2, VReg::V2, VReg::V5);
    a.v_and(VReg::V2, VReg::V2, V_ABS_MASK);
    a.v_bic(VReg::V0, VReg::V0, VReg::V2);

    a.v_and(VReg::V2, VReg::V1, V_EXP_MASK);
    a.v_cmeq_4s(VReg::V2, VReg::V2, VReg::V5);
    a.v_and(VReg::V2, VReg::V2, V_ABS_MASK);
    a.v_bic(VReg::V1, VReg::V1, VReg::V2);

    // Map flushed sign-magnitude float to order-preserving signed i32 key.
    a.v_sshr_4s_imm(VReg::V4, VReg::V0, 31);
    a.v_and(VReg::V2, VReg::V0, V_ABS_MASK);
    a.v_eor(VReg::V2, VReg::V2, VReg::V4);
    a.v_sub_4s(VReg::V2, VReg::V2, VReg::V4);

    a.v_sshr_4s_imm(VReg::V4, VReg::V1, 31);
    a.v_and(VReg::V3, VReg::V1, V_ABS_MASK);
    a.v_eor(VReg::V3, VReg::V3, VReg::V4);
    a.v_sub_4s(VReg::V3, VReg::V3, VReg::V4);

    // Pick b iff (is_min ? ka > kb : kb > ka), else a.
    if is_min {
        a.v_cmgt_4s(VReg::V2, VReg::V2, VReg::V3);
        a.v_bit(VReg::V0, VReg::V1, VReg::V2);
    } else {
        a.v_cmgt_4s(VReg::V3, VReg::V3, VReg::V2);
        a.v_bit(VReg::V0, VReg::V1, VReg::V3);
    }
}

fn emit_upper(
    a: &mut Asm,
    op: UpperOp,
    cycle_idx: u16,
    mac_mode: MacTrackMode,
    alloc: &VuRegAlloc,
    san: &mut SanTrack,
    vfc: &mut VuVfCache,
) {
    enum Rhs {
        Vec(u8),
        Bc(u8, Bc),
        ImmI,
        RegQ,
    }

    let load_fmac_lhs =
        |a: &mut Asm, fs: u8, san: &SanTrack, vfc: &VuVfCache, dest: FieldMask| -> bool {
            let r = fs & 0x1F;
            if let Some((vreg, kind)) = alloc.get_vf(r) {
                a.v_mov(VReg::V0, vreg);
                kind == VfPinKind::RoFmac || san.vf_lanes_ok(r, dest.0)
            } else if r != 0 && vfc.exact_reg == r {
                a.v_mov(VReg::V0, V_EXACT);
                true
            } else if r != 0 && vfc.san_reg == r {
                a.v_mov(VReg::V0, V_SAN);
                true
            } else {
                a.ldr_q_imm(VReg::V0, REG_VF, vf_off(r));
                san.vf_lanes_ok(r, dest.0)
            }
        };

    let load_rhs_fmac = |a: &mut Asm,
                         rhs: Rhs,
                         dest: FieldMask,
                         san: &SanTrack,
                         vfc: &mut VuVfCache,
                         cycle_idx: u16|
     -> bool {
        match rhs {
            Rhs::Vec(ft) => {
                let r = ft & 0x1F;
                if let Some((vreg, kind)) = alloc.get_vf(r) {
                    a.v_mov(VReg::V1, vreg);
                    kind == VfPinKind::RoFmac || san.vf_lanes_ok(r, dest.0)
                } else if r != 0 && vfc.exact_reg == r {
                    a.v_mov(VReg::V1, V_EXACT);
                    true
                } else if r != 0 && vfc.san_reg == r {
                    a.v_mov(VReg::V1, V_SAN);
                    true
                } else {
                    a.ldr_q_imm(VReg::V1, REG_VF, vf_off(r));
                    san.vf_lanes_ok(r, dest.0)
                }
            }
            Rhs::Bc(ft, bc) => {
                let r = ft & 0x1F;
                let idx = bc.index() as u8;
                if let Some((vreg, kind)) = alloc.get_vf(r) {
                    if kind == VfPinKind::RoFmac || san.vf_bc_ok(r, bc) {
                        a.v_dup_4s_elem(VReg::V1, vreg, idx);
                        true
                    } else if vfc.san_reg == r {
                        a.v_dup_4s_elem(VReg::V1, V_SAN, idx);
                        true
                    } else {
                        a.v_mov(V_SAN, vreg);
                        emit_sanitize_f32_vec(a, V_SAN);
                        vfc.san_reg = r;
                        a.v_dup_4s_elem(VReg::V1, V_SAN, idx);
                        true
                    }
                } else if r != 0 && vfc.exact_reg == r {
                    a.v_dup_4s_elem(VReg::V1, V_EXACT, idx);
                    true
                } else if r != 0 && vfc.san_reg == r {
                    a.v_dup_4s_elem(VReg::V1, V_SAN, idx);
                    true
                } else if r != 0 && !san.vf_bc_ok(r, bc) {
                    a.ldr_q_imm(V_SAN, REG_VF, vf_off(r));
                    emit_sanitize_f32_vec(a, V_SAN);
                    vfc.san_reg = r;
                    a.v_dup_4s_elem(VReg::V1, V_SAN, idx);
                    true
                } else {
                    a.ldr_q_imm(VReg::V1, REG_VF, vf_off(r));
                    a.v_dup_4s_elem(VReg::V1, VReg::V1, idx);
                    san.vf_bc_ok(r, bc)
                }
            }
            Rhs::ImmI => {
                a.ldr32_imm(Reg::X0, REG_CTX, OFF_I_REG);
                a.v_dup_4s_gpr(VReg::V1, Reg::X0);
                san.i_ok
            }
            Rhs::RegQ => {
                emit_fdiv_check_commit(a, cycle_idx);
                a.ldr32_imm(Reg::X0, REG_CTX, OFF_Q);
                a.v_dup_4s_gpr(VReg::V1, Reg::X0);
                false
            }
        }
    };

    let load_lhs_raw = |a: &mut Asm, fs: u8, vfc: &VuVfCache| {
        let r = fs & 0x1F;
        if let Some((vreg, _)) = alloc.get_vf(r) {
            a.v_mov(VReg::V0, vreg);
        } else if r != 0 && vfc.exact_reg == r {
            a.v_mov(VReg::V0, V_EXACT);
        } else {
            a.ldr_q_imm(VReg::V0, REG_VF, vf_off(r));
        }
    };

    let load_rhs_raw =
        |a: &mut Asm, rhs: Rhs, dest: FieldMask, san: &SanTrack, vfc: &VuVfCache| -> bool {
            match rhs {
                Rhs::Vec(ft) => {
                    let r = ft & 0x1F;
                    if let Some((vreg, kind)) = alloc.get_vf(r) {
                        a.v_mov(VReg::V1, vreg);
                        kind == VfPinKind::RoFmac || san.vf_lanes_ok(r, dest.0)
                    } else if r != 0 && vfc.exact_reg == r {
                        a.v_mov(VReg::V1, V_EXACT);
                        true
                    } else {
                        a.ldr_q_imm(VReg::V1, REG_VF, vf_off(r));
                        san.vf_lanes_ok(r, dest.0)
                    }
                }
                Rhs::Bc(ft, bc) => {
                    let r = ft & 0x1F;
                    let idx = bc.index() as u8;
                    if let Some((vreg, kind)) = alloc.get_vf(r) {
                        a.v_dup_4s_elem(VReg::V1, vreg, idx);
                        kind == VfPinKind::RoFmac || san.vf_bc_ok(r, bc)
                    } else if r != 0 && vfc.exact_reg == r {
                        a.v_dup_4s_elem(VReg::V1, V_EXACT, idx);
                        true
                    } else {
                        a.ldr_q_imm(VReg::V1, REG_VF, vf_off(r));
                        a.v_dup_4s_elem(VReg::V1, VReg::V1, idx);
                        san.vf_bc_ok(r, bc)
                    }
                }
                Rhs::ImmI => {
                    a.ldr32_imm(Reg::X0, REG_CTX, OFF_I_REG);
                    a.v_dup_4s_gpr(VReg::V1, Reg::X0);
                    san.i_ok
                }
                Rhs::RegQ => unreachable!(),
            }
        };

    let write_vf_or_acc = |a: &mut Asm,
                           dest: FieldMask,
                           fd: Option<u8>,
                           src: VReg,
                           cache_san: bool,
                           vfc: &mut VuVfCache| {
        if let Some(reg) = fd {
            let r = reg & 0x1F;
            if r != 0 {
                if let Some((vreg, VfPinKind::Rw)) = alloc.get_vf(r) {
                    let m = dest.0 & 0x0F;
                    if m == 0x0F {
                        if vreg != src {
                            a.v_mov(vreg, src);
                        }
                    } else if m != 0 {
                        a.ldr_q_imm(VReg::V2, REG_CTX, OFF_LANE_MASKS + u32::from(m) * 16);
                        a.v_bit(vreg, src, VReg::V2);
                    }
                    vfc.invalidate(r);
                } else {
                    emit_masked_store_vec(a, REG_VF, vf_off(r), dest, src);
                    if cache_san && (dest.0 & 0x0F) == 0x0F {
                        a.v_mov(V_EXACT, src);
                        vfc.exact_reg = r;
                        if vfc.san_reg == r {
                            vfc.san_reg = 0;
                        }
                    } else {
                        vfc.invalidate(r);
                    }
                }
            }
        } else {
            let m = dest.0 & 0x0F;
            if m == 0x0F {
                a.v_mov(V_ACC, src);
            } else if m != 0 {
                a.ldr_q_imm(VReg::V2, REG_CTX, OFF_LANE_MASKS + u32::from(m) * 16);
                a.v_bit(V_ACC, src, VReg::V2);
            }
        }
    };

    // Under `VU_FPCR` (DN + FZ + RTZ), once operands are sanitized to `exp <= 0xFE`,
    // unfused `fadd`/`fsub`/`fmul` saturate finite overflows to `+/-0x7F7F_FFFF`
    // and match PS2 VU rounding bit-for-bit (never fused `fmla`/`fmls`).
    let emit_fmac_add = |a: &mut Asm,
                         dest: FieldMask,
                         fd: Option<u8>,
                         lhs_ok: bool,
                         rhs_ok: bool,
                         san: &mut SanTrack,
                         vfc: &mut VuVfCache| {
        if !lhs_ok {
            emit_sanitize_f32_vec(a, VReg::V0);
        }
        if !rhs_ok {
            emit_sanitize_f32_vec(a, VReg::V1);
        }
        a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1);
        if mac_mode != MacTrackMode::None {
            emit_schedule_mac(a, VReg::V0, dest.0, cycle_idx, mac_mode);
        }
        write_vf_or_acc(a, dest, fd, VReg::V0, true, vfc);
        if let Some(r) = fd {
            san.mark_vf(r, dest.0, true);
        } else {
            san.mark_acc(dest.0, true);
        }
    };
    let emit_fmac_sub = |a: &mut Asm,
                         dest: FieldMask,
                         fd: Option<u8>,
                         lhs_ok: bool,
                         rhs_ok: bool,
                         san: &mut SanTrack,
                         vfc: &mut VuVfCache| {
        if !lhs_ok {
            emit_sanitize_f32_vec(a, VReg::V0);
        }
        if !rhs_ok {
            emit_sanitize_f32_vec(a, VReg::V1);
        }
        a.v_fsub_4s(VReg::V0, VReg::V0, VReg::V1);
        if mac_mode != MacTrackMode::None {
            emit_schedule_mac(a, VReg::V0, dest.0, cycle_idx, mac_mode);
        }
        write_vf_or_acc(a, dest, fd, VReg::V0, true, vfc);
        if let Some(r) = fd {
            san.mark_vf(r, dest.0, true);
        } else {
            san.mark_acc(dest.0, true);
        }
    };
    let emit_fmac_mul = |a: &mut Asm,
                         dest: FieldMask,
                         fd: Option<u8>,
                         lhs_ok: bool,
                         rhs_ok: bool,
                         san: &mut SanTrack,
                         vfc: &mut VuVfCache| {
        if !lhs_ok {
            emit_sanitize_f32_vec(a, VReg::V0);
        }
        if !rhs_ok {
            emit_sanitize_f32_vec(a, VReg::V1);
        }
        a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
        if mac_mode != MacTrackMode::None {
            emit_schedule_mac(a, VReg::V0, dest.0, cycle_idx, mac_mode);
        }
        write_vf_or_acc(a, dest, fd, VReg::V0, true, vfc);
        if let Some(r) = fd {
            san.mark_vf(r, dest.0, true);
        } else {
            san.mark_acc(dest.0, true);
        }
    };
    let emit_fmac_madd = |a: &mut Asm,
                          dest: FieldMask,
                          fd: Option<u8>,
                          lhs_ok: bool,
                          rhs_ok: bool,
                          san: &mut SanTrack,
                          vfc: &mut VuVfCache| {
        if !lhs_ok {
            emit_sanitize_f32_vec(a, VReg::V0);
        }
        if !rhs_ok {
            emit_sanitize_f32_vec(a, VReg::V1);
        }
        a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
        if san.acc_lanes_ok(dest.0) {
            a.v_fadd_4s(VReg::V0, VReg::V0, V_ACC);
        } else {
            a.v_mov(VReg::V1, V_ACC);
            emit_sanitize_f32_vec(a, VReg::V1);
            a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1);
        }
        if mac_mode != MacTrackMode::None {
            emit_schedule_mac(a, VReg::V0, dest.0, cycle_idx, mac_mode);
        }
        write_vf_or_acc(a, dest, fd, VReg::V0, true, vfc);
        if let Some(r) = fd {
            san.mark_vf(r, dest.0, true);
        } else {
            san.mark_acc(dest.0, true);
        }
    };
    let emit_fmac_msub = |a: &mut Asm,
                          dest: FieldMask,
                          fd: Option<u8>,
                          lhs_ok: bool,
                          rhs_ok: bool,
                          san: &mut SanTrack,
                          vfc: &mut VuVfCache| {
        if !lhs_ok {
            emit_sanitize_f32_vec(a, VReg::V0);
        }
        if !rhs_ok {
            emit_sanitize_f32_vec(a, VReg::V1);
        }
        a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
        if san.acc_lanes_ok(dest.0) {
            a.v_fsub_4s(VReg::V1, V_ACC, VReg::V0);
        } else {
            a.v_mov(VReg::V1, V_ACC);
            emit_sanitize_f32_vec(a, VReg::V1);
            a.v_fsub_4s(VReg::V1, VReg::V1, VReg::V0);
        }
        if mac_mode != MacTrackMode::None {
            emit_schedule_mac(a, VReg::V1, dest.0, cycle_idx, mac_mode);
        }
        write_vf_or_acc(a, dest, fd, VReg::V1, true, vfc);
        if let Some(r) = fd {
            san.mark_vf(r, dest.0, true);
        } else {
            san.mark_acc(dest.0, true);
        }
    };

    match op {
        UpperOp::Nop => {}
        UpperOp::Add { dest, fd, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), dest, san, vfc, cycle_idx);
            emit_fmac_add(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::AddBc { dest, fd, fs, ft, bc } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Bc(ft, bc), dest, san, vfc, cycle_idx);
            emit_fmac_add(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::AddI { dest, fd, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::ImmI, dest, san, vfc, cycle_idx);
            emit_fmac_add(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::AddQ { dest, fd, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::RegQ, dest, san, vfc, cycle_idx);
            emit_fmac_add(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Adda { dest, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), dest, san, vfc, cycle_idx);
            emit_fmac_add(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::AddaBc { dest, fs, ft, bc } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Bc(ft, bc), dest, san, vfc, cycle_idx);
            emit_fmac_add(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::AddaI { dest, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::ImmI, dest, san, vfc, cycle_idx);
            emit_fmac_add(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::AddaQ { dest, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::RegQ, dest, san, vfc, cycle_idx);
            emit_fmac_add(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Sub { dest, fd, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), dest, san, vfc, cycle_idx);
            emit_fmac_sub(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::SubBc { dest, fd, fs, ft, bc } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Bc(ft, bc), dest, san, vfc, cycle_idx);
            emit_fmac_sub(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::SubI { dest, fd, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::ImmI, dest, san, vfc, cycle_idx);
            emit_fmac_sub(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::SubQ { dest, fd, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::RegQ, dest, san, vfc, cycle_idx);
            emit_fmac_sub(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Suba { dest, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), dest, san, vfc, cycle_idx);
            emit_fmac_sub(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::SubaBc { dest, fs, ft, bc } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Bc(ft, bc), dest, san, vfc, cycle_idx);
            emit_fmac_sub(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::SubaI { dest, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::ImmI, dest, san, vfc, cycle_idx);
            emit_fmac_sub(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::SubaQ { dest, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::RegQ, dest, san, vfc, cycle_idx);
            emit_fmac_sub(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Mul { dest, fd, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), dest, san, vfc, cycle_idx);
            emit_fmac_mul(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MulBc { dest, fd, fs, ft, bc } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Bc(ft, bc), dest, san, vfc, cycle_idx);
            emit_fmac_mul(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MulI { dest, fd, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::ImmI, dest, san, vfc, cycle_idx);
            emit_fmac_mul(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MulQ { dest, fd, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::RegQ, dest, san, vfc, cycle_idx);
            emit_fmac_mul(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Mula { dest, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), dest, san, vfc, cycle_idx);
            emit_fmac_mul(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MulaBc { dest, fs, ft, bc } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Bc(ft, bc), dest, san, vfc, cycle_idx);
            emit_fmac_mul(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MulaI { dest, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::ImmI, dest, san, vfc, cycle_idx);
            emit_fmac_mul(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MulaQ { dest, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::RegQ, dest, san, vfc, cycle_idx);
            emit_fmac_mul(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Madd { dest, fd, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), dest, san, vfc, cycle_idx);
            emit_fmac_madd(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MaddBc { dest, fd, fs, ft, bc } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Bc(ft, bc), dest, san, vfc, cycle_idx);
            emit_fmac_madd(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MaddI { dest, fd, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::ImmI, dest, san, vfc, cycle_idx);
            emit_fmac_madd(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MaddQ { dest, fd, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::RegQ, dest, san, vfc, cycle_idx);
            emit_fmac_madd(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Madda { dest, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), dest, san, vfc, cycle_idx);
            emit_fmac_madd(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MaddaBc { dest, fs, ft, bc } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Bc(ft, bc), dest, san, vfc, cycle_idx);
            emit_fmac_madd(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MaddaI { dest, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::ImmI, dest, san, vfc, cycle_idx);
            emit_fmac_madd(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MaddaQ { dest, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::RegQ, dest, san, vfc, cycle_idx);
            emit_fmac_madd(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Msub { dest, fd, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), dest, san, vfc, cycle_idx);
            emit_fmac_msub(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MsubBc { dest, fd, fs, ft, bc } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Bc(ft, bc), dest, san, vfc, cycle_idx);
            emit_fmac_msub(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MsubI { dest, fd, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::ImmI, dest, san, vfc, cycle_idx);
            emit_fmac_msub(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MsubQ { dest, fd, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::RegQ, dest, san, vfc, cycle_idx);
            emit_fmac_msub(a, dest, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Msuba { dest, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), dest, san, vfc, cycle_idx);
            emit_fmac_msub(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MsubaBc { dest, fs, ft, bc } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::Bc(ft, bc), dest, san, vfc, cycle_idx);
            emit_fmac_msub(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MsubaI { dest, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::ImmI, dest, san, vfc, cycle_idx);
            emit_fmac_msub(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::MsubaQ { dest, fs } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, dest);
            let rhs_ok = load_rhs_fmac(a, Rhs::RegQ, dest, san, vfc, cycle_idx);
            emit_fmac_msub(a, dest, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Opmula { fs, ft } => {
            // a = [s.y, s.z, s.x, ?], b = [t.z, t.x, t.y, ?]
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, FieldMask::XYZ);
            a.v_ext(VReg::V2, VReg::V0, VReg::V0, 4);
            a.v_ins_4s_elem(VReg::V2, 2, VReg::V0, 0);
            a.v_mov(VReg::V0, VReg::V2);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), FieldMask::XYZ, san, vfc, cycle_idx);
            a.v_ext(VReg::V3, VReg::V1, VReg::V1, 8);
            a.v_ins_4s_elem(VReg::V3, 1, VReg::V1, 0);
            a.v_ins_4s_elem(VReg::V3, 2, VReg::V1, 1);
            a.v_mov(VReg::V1, VReg::V3);
            emit_fmac_mul(a, FieldMask::XYZ, None, lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Opmsub { fd, fs, ft } => {
            let lhs_ok = load_fmac_lhs(a, fs, san, vfc, FieldMask::XYZ);
            a.v_ext(VReg::V2, VReg::V0, VReg::V0, 4);
            a.v_ins_4s_elem(VReg::V2, 2, VReg::V0, 0);
            a.v_mov(VReg::V0, VReg::V2);
            let rhs_ok = load_rhs_fmac(a, Rhs::Vec(ft), FieldMask::XYZ, san, vfc, cycle_idx);
            a.v_ext(VReg::V3, VReg::V1, VReg::V1, 8);
            a.v_ins_4s_elem(VReg::V3, 1, VReg::V1, 0);
            a.v_ins_4s_elem(VReg::V3, 2, VReg::V1, 1);
            a.v_mov(VReg::V1, VReg::V3);
            emit_fmac_msub(a, FieldMask::XYZ, Some(fd), lhs_ok, rhs_ok, san, vfc);
        }
        UpperOp::Max { dest, fd, fs, ft } => {
            load_lhs_raw(a, fs, vfc);
            let rhs_ok = load_rhs_raw(a, Rhs::Vec(ft), dest, san, vfc);
            emit_ps2_minmax(a, false);
            write_vf_or_acc(a, dest, Some(fd), VReg::V0, false, vfc);
            san.mark_vf(fd, dest.0, san.vf_lanes_ok(fs, dest.0) && rhs_ok);
        }
        UpperOp::MaxBc { dest, fd, fs, ft, bc } => {
            load_lhs_raw(a, fs, vfc);
            let rhs_ok = load_rhs_raw(a, Rhs::Bc(ft, bc), dest, san, vfc);
            emit_ps2_minmax(a, false);
            write_vf_or_acc(a, dest, Some(fd), VReg::V0, false, vfc);
            san.mark_vf(fd, dest.0, san.vf_lanes_ok(fs, dest.0) && rhs_ok);
        }
        UpperOp::MaxI { dest, fd, fs } => {
            load_lhs_raw(a, fs, vfc);
            let rhs_ok = load_rhs_raw(a, Rhs::ImmI, dest, san, vfc);
            emit_ps2_minmax(a, false);
            write_vf_or_acc(a, dest, Some(fd), VReg::V0, false, vfc);
            san.mark_vf(fd, dest.0, san.vf_lanes_ok(fs, dest.0) && rhs_ok);
        }
        UpperOp::Mini { dest, fd, fs, ft } => {
            load_lhs_raw(a, fs, vfc);
            let rhs_ok = load_rhs_raw(a, Rhs::Vec(ft), dest, san, vfc);
            emit_ps2_minmax(a, true);
            write_vf_or_acc(a, dest, Some(fd), VReg::V0, false, vfc);
            san.mark_vf(fd, dest.0, san.vf_lanes_ok(fs, dest.0) && rhs_ok);
        }
        UpperOp::MiniBc { dest, fd, fs, ft, bc } => {
            load_lhs_raw(a, fs, vfc);
            let rhs_ok = load_rhs_raw(a, Rhs::Bc(ft, bc), dest, san, vfc);
            emit_ps2_minmax(a, true);
            write_vf_or_acc(a, dest, Some(fd), VReg::V0, false, vfc);
            san.mark_vf(fd, dest.0, san.vf_lanes_ok(fs, dest.0) && rhs_ok);
        }
        UpperOp::MiniI { dest, fd, fs } => {
            load_lhs_raw(a, fs, vfc);
            let rhs_ok = load_rhs_raw(a, Rhs::ImmI, dest, san, vfc);
            emit_ps2_minmax(a, true);
            write_vf_or_acc(a, dest, Some(fd), VReg::V0, false, vfc);
            san.mark_vf(fd, dest.0, san.vf_lanes_ok(fs, dest.0) && rhs_ok);
        }
        UpperOp::Abs { dest, ft, fs } => {
            load_lhs_raw(a, fs, vfc);
            a.v_and(VReg::V0, VReg::V0, V_ABS_MASK);
            write_vf_or_acc(a, dest, Some(ft), VReg::V0, false, vfc);
            san.mark_vf(ft, dest.0, san.vf_lanes_ok(fs, dest.0));
        }
        UpperOp::Itof { dest, ft, fs, frac_bits } => {
            load_lhs_raw(a, fs, vfc);
            a.v_scvtf_4s(VReg::V0, VReg::V0);
            match frac_bits {
                4 => {
                    a.ldr_q_imm(VReg::V1, REG_CTX, OFF_ITOF4_SCALE);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                12 => {
                    a.ldr_q_imm(VReg::V1, REG_CTX, OFF_ITOF12_SCALE);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                15 => {
                    a.ldr_q_imm(VReg::V1, REG_CTX, OFF_ITOF15_SCALE);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                _ => {}
            }
            write_vf_or_acc(a, dest, Some(ft), VReg::V0, true, vfc);
            san.mark_vf(ft, dest.0, true);
        }
        UpperOp::Ftoi { dest, ft, fs, frac_bits } => {
            let r = fs & 0x1F;
            let src_ok = if let Some((vreg, kind)) = alloc.get_vf(r) {
                a.v_mov(VReg::V0, vreg);
                kind == VfPinKind::RoFmac || san.vf_lanes_ok(r, dest.0)
            } else if r != 0 && vfc.exact_reg == r {
                a.v_mov(VReg::V0, V_EXACT);
                true
            } else {
                a.ldr_q_imm(VReg::V0, REG_VF, vf_off(r));
                san.vf_lanes_ok(r, dest.0)
            };
            // On ARMv8-A, `FCVTZS` returns 0 for IEEE NaN (`exp == 0xFF`) instead of
            // saturating like PS2 finite max floats. Sanitizing `exp == 0xFF` to
            // `sign | 0x7F7F_FFFF` first guarantees `FCVTZS` saturates directly to
            // `i32::MAX` (0x7FFF_FFFF) / `i32::MIN` (0x8000_0000) in one instruction.
            if !src_ok {
                emit_sanitize_f32_vec(a, VReg::V0);
            }
            match frac_bits {
                4 => {
                    a.ldr_q_imm(VReg::V1, REG_CTX, OFF_FTOI4_SCALE);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                12 => {
                    a.ldr_q_imm(VReg::V1, REG_CTX, OFF_FTOI12_SCALE);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                15 => {
                    a.ldr_q_imm(VReg::V1, REG_CTX, OFF_FTOI15_SCALE);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                _ => {}
            }
            a.v_fcvtzs_4s(VReg::V0, VReg::V0);
            san.mark_vf(ft, dest.0, false);
            write_vf_or_acc(a, dest, Some(ft), VReg::V0, false, vfc);
        }
        UpperOp::Clip { fs, ft } => {
            // Load |w| into W2, flushing denormals (exp == 0) to 0.
            a.mov_imm32(Reg::X4, 0x7FFF_FFFF);
            a.mov_imm32(Reg::X5, 0x7F80_0000);
            if let Some((vreg, _)) = alloc.get_vf(ft) {
                a.v_umov_w(Reg::X2, vreg, 3);
            } else {
                a.ldr32_imm(Reg::X2, REG_VF, vf_off(ft) + 12);
            }
            a.and_reg32(Reg::X2, Reg::X2, Reg::X4);
            let lbl_w_ok = a.new_label();
            a.tst_reg32(Reg::X2, Reg::X5);
            a.b_cond(Cond::Ne, lbl_w_ok);
            a.mov_imm32(Reg::X2, 0);
            a.bind(lbl_w_ok);

            let fs_pin = alloc.get_vf(fs).map(|(v, _)| v);
            a.mov_imm32(Reg::X3, 0);
            for lane in 0..3u32 {
                let lbl_next = a.new_label();
                let lbl_neg = a.new_label();
                if let Some(vreg) = fs_pin {
                    a.v_umov_w(Reg::X0, vreg, lane as u8);
                } else {
                    a.ldr32_imm(Reg::X0, REG_VF, vf_off(fs) + lane * 4);
                }
                a.and_reg32(Reg::X1, Reg::X0, Reg::X4);
                a.tst_reg32(Reg::X1, Reg::X5);
                a.b_cond(Cond::Eq, lbl_next);
                a.cmp_reg32(Reg::X1, Reg::X2);
                a.b_cond(Cond::Le, lbl_next);
                a.tbnz(Reg::X0, 31, lbl_neg);
                a.mov_imm32(Reg::X1, 1u32 << (lane * 2));
                a.orr_reg32(Reg::X3, Reg::X3, Reg::X1);
                a.b(lbl_next);
                a.bind(lbl_neg);
                a.mov_imm32(Reg::X1, 1u32 << (lane * 2 + 1));
                a.orr_reg32(Reg::X3, Reg::X3, Reg::X1);
                a.bind(lbl_next);
            }

            let lbl_slot3_empty = a.new_label();
            a.ldr64_imm(Reg::X1, REG_CTX, OFF_CLIP_P_AT + 24);
            a.cmn_imm64(Reg::X1, 1);
            a.b_cond(Cond::Eq, lbl_slot3_empty);
            a.ldr32_imm(Reg::X0, REG_CTX, OFF_CLIP_FLAGS);
            a.lsl_imm32(Reg::X0, Reg::X0, 6);
            a.ldr32_imm(Reg::X1, REG_CTX, OFF_CLIP_P_BITS + 12);
            a.orr_reg32(Reg::X0, Reg::X0, Reg::X1);
            a.mov_imm32(Reg::X1, 0x00FF_FFFF);
            a.and_reg32(Reg::X0, Reg::X0, Reg::X1);
            a.str32_imm(Reg::X0, REG_CTX, OFF_CLIP_FLAGS);
            a.bind(lbl_slot3_empty);

            for src in (0..3u32).rev() {
                let dst = src + 1;
                a.ldr64_imm(Reg::X1, REG_CTX, OFF_CLIP_P_AT + src * 8);
                a.str64_imm(Reg::X1, REG_CTX, OFF_CLIP_P_AT + dst * 8);
                a.ldr32_imm(Reg::X0, REG_CTX, OFF_CLIP_P_BITS + src * 4);
                a.str32_imm(Reg::X0, REG_CTX, OFF_CLIP_P_BITS + dst * 4);
            }
            a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx + 4);
            a.str64_imm(Reg::X0, REG_CTX, OFF_CLIP_P_AT);
            a.str32_imm(Reg::X3, REG_CTX, OFF_CLIP_P_BITS);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_lower(
    a: &mut Asm,
    op: LowerOp,
    cycle_idx: u16,
    saved_vf: Option<u8>,
    data_qw_mask: u32,
    is_vu1: bool,
    commit_status: bool,
    same_cycle_fmac: bool,
    alloc: &VuRegAlloc,
) {
    match op {
        LowerOp::Nop | LowerOp::WaitQ | LowerOp::WaitP => {}
        LowerOp::Loi(word) => {
            a.mov_imm32(Reg::X0, word);
            a.str32_imm(Reg::X0, REG_CTX, OFF_I_REG);
        }
        LowerOp::Div { fs, fsf, ft, ftf } => {
            emit_load_vf_lane_u32(a, Reg::X0, fs, fsf.index(), saved_vf, alloc);
            emit_load_vf_lane_u32(a, Reg::X1, ft, ftf.index(), saved_vf, alloc);
            // Result sign = (num ^ den) & 0x8000_0000 in W2.
            a.eor_reg32(Reg::X2, Reg::X0, Reg::X1);
            a.mov_imm32(Reg::X3, 0x8000_0000);
            a.and_reg32(Reg::X2, Reg::X2, Reg::X3);

            let lbl_den_nz = a.new_label();
            let lbl_num_nz = a.new_label();
            let lbl_done = a.new_label();
            a.mov_imm32(Reg::X4, 0x7F80_0000);
            a.tst_reg32(Reg::X1, Reg::X4);
            a.b_cond(Cond::Ne, lbl_den_nz);
            a.mov_imm32(Reg::X3, 0x7FFF_FFFF);
            a.orr_reg32(Reg::X0, Reg::X2, Reg::X3);
            a.str32_imm(Reg::X0, REG_CTX, OFF_PENDING_Q);
            a.b(lbl_done);

            a.bind(lbl_den_nz);
            a.tst_reg32(Reg::X0, Reg::X4);
            a.b_cond(Cond::Ne, lbl_num_nz);
            a.str32_imm(Reg::X2, REG_CTX, OFF_PENDING_Q);
            a.b(lbl_done);

            a.bind(lbl_num_nz);
            emit_sanitize_f32_gpr(a, Reg::X0, Reg::X3, Reg::X5);
            emit_sanitize_f32_gpr(a, Reg::X1, Reg::X3, Reg::X5);
            a.fmov_w_to_s(VReg::V0, Reg::X0);
            a.fmov_w_to_s(VReg::V1, Reg::X1);
            a.fdiv_s(VReg::V0, VReg::V0, VReg::V1);
            a.fmov_s_to_w(Reg::X0, VReg::V0);
            let lbl_no_ovf = a.new_label();
            a.and_reg32(Reg::X3, Reg::X0, Reg::X4);
            a.cmp_reg32(Reg::X3, Reg::X4);
            a.b_cond(Cond::Ne, lbl_no_ovf);
            a.mov_imm32(Reg::X3, 0x7FFF_FFFF);
            a.orr_reg32(Reg::X0, Reg::X2, Reg::X3);
            a.bind(lbl_no_ovf);
            a.str32_imm(Reg::X0, REG_CTX, OFF_PENDING_Q);

            a.bind(lbl_done);
            a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx + 7);
            a.str64_imm(Reg::X0, REG_CTX, OFF_FDIV_READY_AT);
        }
        LowerOp::Sqrt { ft, ftf } => {
            emit_load_vf_lane_u32(a, Reg::X1, ft, ftf.index(), saved_vf, alloc);
            a.mov_imm32(Reg::X3, 0x7FFF_FFFF);
            a.and_reg32(Reg::X1, Reg::X1, Reg::X3);
            let lbl_nz = a.new_label();
            let lbl_done = a.new_label();
            a.mov_imm32(Reg::X4, 0x7F80_0000);
            a.tst_reg32(Reg::X1, Reg::X4);
            a.b_cond(Cond::Ne, lbl_nz);
            a.mov_imm32(Reg::X0, 0);
            a.str32_imm(Reg::X0, REG_CTX, OFF_PENDING_Q);
            a.b(lbl_done);

            a.bind(lbl_nz);
            emit_sanitize_f32_gpr(a, Reg::X1, Reg::X3, Reg::X5);
            a.fmov_w_to_s(VReg::V0, Reg::X1);
            a.fsqrt_s(VReg::V0, VReg::V0);
            a.str_s_imm(VReg::V0, REG_CTX, OFF_PENDING_Q);

            a.bind(lbl_done);
            a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx + 7);
            a.str64_imm(Reg::X0, REG_CTX, OFF_FDIV_READY_AT);
        }
        LowerOp::Rsqrt { fs, fsf, ft, ftf } => {
            emit_load_vf_lane_u32(a, Reg::X0, fs, fsf.index(), saved_vf, alloc);
            emit_load_vf_lane_u32(a, Reg::X1, ft, ftf.index(), saved_vf, alloc);
            a.mov_imm32(Reg::X3, 0x8000_0000);
            a.and_reg32(Reg::X2, Reg::X0, Reg::X3);
            a.mov_imm32(Reg::X3, 0x7FFF_FFFF);
            a.and_reg32(Reg::X1, Reg::X1, Reg::X3);

            let lbl_den_nz = a.new_label();
            let lbl_num_nz = a.new_label();
            let lbl_done = a.new_label();
            a.mov_imm32(Reg::X4, 0x7F80_0000);
            a.tst_reg32(Reg::X1, Reg::X4);
            a.b_cond(Cond::Ne, lbl_den_nz);
            a.orr_reg32(Reg::X0, Reg::X2, Reg::X3);
            a.str32_imm(Reg::X0, REG_CTX, OFF_PENDING_Q);
            a.b(lbl_done);

            a.bind(lbl_den_nz);
            a.tst_reg32(Reg::X0, Reg::X4);
            a.b_cond(Cond::Ne, lbl_num_nz);
            a.str32_imm(Reg::X2, REG_CTX, OFF_PENDING_Q);
            a.b(lbl_done);

            a.bind(lbl_num_nz);
            emit_sanitize_f32_gpr(a, Reg::X0, Reg::X3, Reg::X5);
            emit_sanitize_f32_gpr(a, Reg::X1, Reg::X3, Reg::X5);
            a.fmov_w_to_s(VReg::V0, Reg::X0);
            a.fmov_w_to_s(VReg::V1, Reg::X1);
            a.fsqrt_s(VReg::V1, VReg::V1);
            a.fdiv_s(VReg::V0, VReg::V0, VReg::V1);
            a.fmov_s_to_w(Reg::X0, VReg::V0);
            let lbl_no_ovf = a.new_label();
            a.and_reg32(Reg::X3, Reg::X0, Reg::X4);
            a.cmp_reg32(Reg::X3, Reg::X4);
            a.b_cond(Cond::Ne, lbl_no_ovf);
            a.mov_imm32(Reg::X3, 0x7FFF_FFFF);
            a.orr_reg32(Reg::X0, Reg::X2, Reg::X3);
            a.bind(lbl_no_ovf);
            a.str32_imm(Reg::X0, REG_CTX, OFF_PENDING_Q);

            a.bind(lbl_done);
            a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx + 13);
            a.str64_imm(Reg::X0, REG_CTX, OFF_FDIV_READY_AT);
        }
        LowerOp::Iadd { id, is, it } => {
            if (id & 0x0F) != 0 {
                let rs = emit_read_vi(a, Reg::X0, is, alloc);
                let rt = emit_read_vi(a, Reg::X1, it, alloc);
                a.add_reg32(Reg::X0, rs, rt);
                emit_write_vi(a, id, Reg::X0, false, alloc);
            }
        }
        LowerOp::Isub { id, is, it } => {
            if (id & 0x0F) != 0 {
                let rs = emit_read_vi(a, Reg::X0, is, alloc);
                let rt = emit_read_vi(a, Reg::X1, it, alloc);
                a.sub_reg32(Reg::X0, rs, rt);
                emit_write_vi(a, id, Reg::X0, false, alloc);
            }
        }
        LowerOp::Iaddi { it, is, imm } => {
            if (it & 0x0F) != 0 {
                let rs = emit_read_vi(a, Reg::X0, is, alloc);
                if imm > 0 {
                    a.add_imm32(Reg::X0, rs, imm as u16);
                    emit_write_vi(a, it, Reg::X0, false, alloc);
                } else if imm < 0 {
                    a.sub_imm32(Reg::X0, rs, (-imm) as u16);
                    emit_write_vi(a, it, Reg::X0, false, alloc);
                } else {
                    emit_write_vi(a, it, rs, true, alloc);
                }
            }
        }
        LowerOp::Iaddiu { it, is, imm } => {
            if (it & 0x0F) != 0 {
                let v = u32::from(imm & 0x7FFF);
                if (is & 0x0F) == 0 {
                    if let Some(hw) = alloc.get_vi(it) {
                        a.mov_imm32(hw, v);
                    } else {
                        a.mov_imm32(Reg::X0, v);
                        a.strh_imm(Reg::X0, REG_VI, vi_off(it));
                    }
                } else {
                    let rs = emit_read_vi(a, Reg::X0, is, alloc);
                    if v != 0 {
                        if v < 4096 {
                            a.add_imm32(Reg::X0, rs, v as u16);
                        } else {
                            a.mov_imm32(Reg::X1, v);
                            a.add_reg32(Reg::X0, rs, Reg::X1);
                        }
                        emit_write_vi(a, it, Reg::X0, false, alloc);
                    } else {
                        emit_write_vi(a, it, rs, true, alloc);
                    }
                }
            }
        }
        LowerOp::Isubiu { it, is, imm } => {
            if (it & 0x0F) != 0 {
                let rs = emit_read_vi(a, Reg::X0, is, alloc);
                let v = u32::from(imm & 0x7FFF);
                if v != 0 {
                    if v < 4096 {
                        a.sub_imm32(Reg::X0, rs, v as u16);
                    } else {
                        a.mov_imm32(Reg::X1, v);
                        a.sub_reg32(Reg::X0, rs, Reg::X1);
                    }
                    emit_write_vi(a, it, Reg::X0, false, alloc);
                } else {
                    emit_write_vi(a, it, rs, true, alloc);
                }
            }
        }
        LowerOp::Iand { id, is, it } => {
            if (id & 0x0F) != 0 {
                let rs = emit_read_vi(a, Reg::X0, is, alloc);
                let rt = emit_read_vi(a, Reg::X1, it, alloc);
                let dst = alloc.get_vi(id).unwrap_or(Reg::X0);
                a.and_reg32(dst, rs, rt);
                if alloc.get_vi(id).is_none() {
                    a.strh_imm(dst, REG_VI, vi_off(id));
                }
            }
        }
        LowerOp::Ior { id, is, it } => {
            if (id & 0x0F) != 0 {
                let rs = emit_read_vi(a, Reg::X0, is, alloc);
                let rt = emit_read_vi(a, Reg::X1, it, alloc);
                let dst = alloc.get_vi(id).unwrap_or(Reg::X0);
                a.orr_reg32(dst, rs, rt);
                if alloc.get_vi(id).is_none() {
                    a.strh_imm(dst, REG_VI, vi_off(id));
                }
            }
        }
        LowerOp::Move { dest, ft, fs } => {
            if (ft & 0x1F) != 0 {
                emit_load_vf(a, VReg::V0, fs, saved_vf, alloc);
                emit_store_vf(a, ft, dest, VReg::V0, alloc);
            }
        }
        LowerOp::Mr32 { dest, ft, fs } => {
            if (ft & 0x1F) != 0 {
                emit_load_vf(a, VReg::V0, fs, saved_vf, alloc);
                a.v_ext(VReg::V0, VReg::V0, VReg::V0, 4);
                emit_store_vf(a, ft, dest, VReg::V0, alloc);
            }
        }
        LowerOp::Lq { dest, ft, is, offset } => {
            if (ft & 0x1F) != 0 {
                let base = emit_read_vi(a, Reg::X0, is, alloc);
                let addr_src = if offset > 0 {
                    a.add_imm32(Reg::X0, base, offset as u16);
                    Reg::X0
                } else if offset < 0 {
                    a.sub_imm32(Reg::X0, base, (-offset) as u16);
                    Reg::X0
                } else {
                    base
                };
                emit_mask_qw_addr(a, Reg::X0, addr_src, data_qw_mask);
                a.lsl_imm32(Reg::X0, Reg::X0, 4);
                if dest.0 == 0x0F
                    && let Some((vreg, VfPinKind::Rw)) = alloc.get_vf(ft)
                {
                    a.ldr_q_reg(vreg, REG_DATA, Reg::X0);
                } else {
                    a.ldr_q_reg(VReg::V0, REG_DATA, Reg::X0);
                    emit_store_vf(a, ft, dest, VReg::V0, alloc);
                }
            }
        }
        LowerOp::Sq { dest, fs, it, offset } => {
            let base = emit_read_vi(a, Reg::X0, it, alloc);
            let addr_src = if offset > 0 {
                a.add_imm32(Reg::X0, base, offset as u16);
                Reg::X0
            } else if offset < 0 {
                a.sub_imm32(Reg::X0, base, (-offset) as u16);
                Reg::X0
            } else {
                base
            };
            emit_mask_qw_addr(a, Reg::X0, addr_src, data_qw_mask);
            a.lsl_imm32(Reg::X0, Reg::X0, 4);
            let r = fs & 0x1F;
            if saved_vf != Some(r)
                && let Some((vreg, _)) = alloc.get_vf(r)
            {
                emit_masked_store_reg(a, REG_DATA, Reg::X0, dest, vreg);
            } else {
                emit_load_vf(a, VReg::V0, fs, saved_vf, alloc);
                emit_masked_store_reg(a, REG_DATA, Reg::X0, dest, VReg::V0);
            }
        }
        LowerOp::Lqi { dest, ft, is } => {
            let base = emit_read_vi(a, Reg::X0, is, alloc);
            let addr_src = if (is & 0x0F) != 0 {
                if let Some(hw) = alloc.get_vi(is) {
                    a.mov_reg32(Reg::X0, hw);
                    a.add_imm32(hw, hw, 1);
                    a.uxth32(hw, hw);
                    Reg::X0
                } else {
                    a.add_imm32(Reg::X1, base, 1);
                    a.strh_imm(Reg::X1, REG_VI, vi_off(is));
                    base
                }
            } else {
                base
            };
            if (ft & 0x1F) != 0 {
                emit_mask_qw_addr(a, Reg::X0, addr_src, data_qw_mask);
                a.lsl_imm32(Reg::X0, Reg::X0, 4);
                if dest.0 == 0x0F
                    && let Some((vreg, VfPinKind::Rw)) = alloc.get_vf(ft)
                {
                    a.ldr_q_reg(vreg, REG_DATA, Reg::X0);
                } else {
                    a.ldr_q_reg(VReg::V0, REG_DATA, Reg::X0);
                    emit_store_vf(a, ft, dest, VReg::V0, alloc);
                }
            }
        }
        LowerOp::Sqi { dest, fs, it } => {
            let base = emit_read_vi(a, Reg::X0, it, alloc);
            let addr_src = if (it & 0x0F) != 0 {
                if let Some(hw) = alloc.get_vi(it) {
                    a.mov_reg32(Reg::X0, hw);
                    a.add_imm32(hw, hw, 1);
                    a.uxth32(hw, hw);
                    Reg::X0
                } else {
                    a.add_imm32(Reg::X1, base, 1);
                    a.strh_imm(Reg::X1, REG_VI, vi_off(it));
                    base
                }
            } else {
                base
            };
            emit_mask_qw_addr(a, Reg::X0, addr_src, data_qw_mask);
            a.lsl_imm32(Reg::X0, Reg::X0, 4);
            let r = fs & 0x1F;
            if saved_vf != Some(r)
                && let Some((vreg, _)) = alloc.get_vf(r)
            {
                emit_masked_store_reg(a, REG_DATA, Reg::X0, dest, vreg);
            } else {
                emit_load_vf(a, VReg::V0, fs, saved_vf, alloc);
                emit_masked_store_reg(a, REG_DATA, Reg::X0, dest, VReg::V0);
            }
        }
        LowerOp::Lqd { dest, ft, is } => {
            let base = emit_read_vi(a, Reg::X0, is, alloc);
            let addr_src = if (is & 0x0F) != 0 {
                if let Some(hw) = alloc.get_vi(is) {
                    a.sub_imm32(hw, hw, 1);
                    a.uxth32(hw, hw);
                    hw
                } else {
                    a.sub_imm32(Reg::X0, base, 1);
                    a.strh_imm(Reg::X0, REG_VI, vi_off(is));
                    Reg::X0
                }
            } else {
                a.sub_imm32(Reg::X0, base, 1);
                Reg::X0
            };
            if (ft & 0x1F) != 0 {
                emit_mask_qw_addr(a, Reg::X0, addr_src, data_qw_mask);
                a.lsl_imm32(Reg::X0, Reg::X0, 4);
                if dest.0 == 0x0F
                    && let Some((vreg, VfPinKind::Rw)) = alloc.get_vf(ft)
                {
                    a.ldr_q_reg(vreg, REG_DATA, Reg::X0);
                } else {
                    a.ldr_q_reg(VReg::V0, REG_DATA, Reg::X0);
                    emit_store_vf(a, ft, dest, VReg::V0, alloc);
                }
            }
        }
        LowerOp::Sqd { dest, fs, it } => {
            let base = emit_read_vi(a, Reg::X0, it, alloc);
            let addr_src = if (it & 0x0F) != 0 {
                if let Some(hw) = alloc.get_vi(it) {
                    a.sub_imm32(hw, hw, 1);
                    a.uxth32(hw, hw);
                    hw
                } else {
                    a.sub_imm32(Reg::X0, base, 1);
                    a.strh_imm(Reg::X0, REG_VI, vi_off(it));
                    Reg::X0
                }
            } else {
                a.sub_imm32(Reg::X0, base, 1);
                Reg::X0
            };
            emit_mask_qw_addr(a, Reg::X0, addr_src, data_qw_mask);
            a.lsl_imm32(Reg::X0, Reg::X0, 4);
            let r = fs & 0x1F;
            if saved_vf != Some(r)
                && let Some((vreg, _)) = alloc.get_vf(r)
            {
                emit_masked_store_reg(a, REG_DATA, Reg::X0, dest, vreg);
            } else {
                emit_load_vf(a, VReg::V0, fs, saved_vf, alloc);
                emit_masked_store_reg(a, REG_DATA, Reg::X0, dest, VReg::V0);
            }
        }
        LowerOp::Mtir { it, fs, fsf } => {
            if (it & 0x0F) != 0 {
                emit_load_vf_lane_u32(a, Reg::X0, fs, fsf.index(), saved_vf, alloc);
                emit_write_vi(a, it, Reg::X0, false, alloc);
            }
        }
        LowerOp::Mfir { dest, ft, is } => {
            if (ft & 0x1F) != 0 {
                emit_read_vi_signed(a, Reg::X0, is, alloc);
                a.v_dup_4s_gpr(VReg::V0, Reg::X0);
                emit_store_vf(a, ft, dest, VReg::V0, alloc);
            }
        }
        LowerOp::Ilw { dest, it, is, offset } => {
            if (it & 0x0F) != 0 {
                let lane = first_mask_lane(dest) as u16;
                let base = emit_read_vi(a, Reg::X0, is, alloc);
                let addr_src = if offset > 0 {
                    a.add_imm32(Reg::X0, base, offset as u16);
                    Reg::X0
                } else if offset < 0 {
                    a.sub_imm32(Reg::X0, base, (-offset) as u16);
                    Reg::X0
                } else {
                    base
                };
                emit_mask_qw_addr(a, Reg::X0, addr_src, data_qw_mask);
                a.lsl_imm32(Reg::X0, Reg::X0, 4);
                if lane != 0 {
                    a.add_imm32(Reg::X0, Reg::X0, lane * 4);
                }
                if let Some(hw) = alloc.get_vi(it) {
                    a.ldrh_reg(hw, REG_DATA, Reg::X0);
                } else {
                    a.ldrh_reg(Reg::X1, REG_DATA, Reg::X0);
                    a.strh_imm(Reg::X1, REG_VI, vi_off(it));
                }
            }
        }
        LowerOp::Ilwr { dest, it, is } => {
            if (it & 0x0F) != 0 {
                let lane = first_mask_lane(dest) as u16;
                let base = emit_read_vi(a, Reg::X0, is, alloc);
                emit_mask_qw_addr(a, Reg::X0, base, data_qw_mask);
                a.lsl_imm32(Reg::X0, Reg::X0, 4);
                if lane != 0 {
                    a.add_imm32(Reg::X0, Reg::X0, lane * 4);
                }
                if let Some(hw) = alloc.get_vi(it) {
                    a.ldrh_reg(hw, REG_DATA, Reg::X0);
                } else {
                    a.ldrh_reg(Reg::X1, REG_DATA, Reg::X0);
                    a.strh_imm(Reg::X1, REG_VI, vi_off(it));
                }
            }
        }
        LowerOp::Isw { dest, it, is, offset } => {
            let base = emit_read_vi(a, Reg::X0, is, alloc);
            let addr_src = if offset > 0 {
                a.add_imm32(Reg::X0, base, offset as u16);
                Reg::X0
            } else if offset < 0 {
                a.sub_imm32(Reg::X0, base, (-offset) as u16);
                Reg::X0
            } else {
                base
            };
            emit_mask_qw_addr(a, Reg::X0, addr_src, data_qw_mask);
            a.lsl_imm32(Reg::X0, Reg::X0, 4);
            let val_reg = emit_read_vi(a, Reg::X2, it, alloc);
            for lane in 0..4usize {
                if dest.lane(lane) {
                    if lane == 0 {
                        a.str32_reg(val_reg, REG_DATA, Reg::X0);
                    } else {
                        a.add_imm32(Reg::X1, Reg::X0, (lane * 4) as u16);
                        a.str32_reg(val_reg, REG_DATA, Reg::X1);
                    }
                }
            }
        }
        LowerOp::Iswr { dest, it, is } => {
            let base = emit_read_vi(a, Reg::X0, is, alloc);
            emit_mask_qw_addr(a, Reg::X0, base, data_qw_mask);
            a.lsl_imm32(Reg::X0, Reg::X0, 4);
            let val_reg = emit_read_vi(a, Reg::X2, it, alloc);
            for lane in 0..4usize {
                if dest.lane(lane) {
                    if lane == 0 {
                        a.str32_reg(val_reg, REG_DATA, Reg::X0);
                    } else {
                        a.add_imm32(Reg::X1, Reg::X0, (lane * 4) as u16);
                        a.str32_reg(val_reg, REG_DATA, Reg::X1);
                    }
                }
            }
        }
        LowerOp::Fcset { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.mov_imm32(Reg::X0, imm24 & 0x00FF_FFFF);
            a.str32_imm(Reg::X0, REG_CTX, OFF_CLIP_FLAGS);
        }
        LowerOp::Fcget { it } => {
            emit_commit_clip(a, cycle_idx);
            if (it & 0x0F) != 0 {
                a.ldr32_imm(Reg::X0, REG_CTX, OFF_CLIP_FLAGS);
                a.and_low_bits32(Reg::X0, Reg::X0, 12);
                emit_write_vi(a, it, Reg::X0, true, alloc);
            }
        }
        LowerOp::Fcand { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.ldr32_imm(Reg::X0, REG_CTX, OFF_CLIP_FLAGS);
            a.mov_imm32(Reg::X1, imm24 & 0x00FF_FFFF);
            a.tst_reg32(Reg::X0, Reg::X1);
            a.cset32(Reg::X0, Cond::Ne);
            emit_write_vi(a, 1, Reg::X0, true, alloc);
        }
        LowerOp::Fcor { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.ldr32_imm(Reg::X0, REG_CTX, OFF_CLIP_FLAGS);
            a.mov_imm32(Reg::X1, imm24 & 0x00FF_FFFF);
            a.orr_reg32(Reg::X0, Reg::X0, Reg::X1);
            a.mov_imm32(Reg::X1, 0x00FF_FFFF);
            a.and_reg32(Reg::X0, Reg::X0, Reg::X1);
            a.cmp_reg32(Reg::X0, Reg::X1);
            a.cset32(Reg::X0, Cond::Eq);
            emit_write_vi(a, 1, Reg::X0, true, alloc);
        }
        LowerOp::Fceq { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.ldr32_imm(Reg::X0, REG_CTX, OFF_CLIP_FLAGS);
            a.mov_imm32(Reg::X1, 0x00FF_FFFF);
            a.and_reg32(Reg::X0, Reg::X0, Reg::X1);
            a.mov_imm32(Reg::X1, imm24 & 0x00FF_FFFF);
            a.cmp_reg32(Reg::X0, Reg::X1);
            a.cset32(Reg::X0, Cond::Eq);
            emit_write_vi(a, 1, Reg::X0, true, alloc);
        }
        LowerOp::Fmand { it, is } => {
            emit_commit_mac(a, cycle_idx, commit_status);
            if (it & 0x0F) != 0 {
                if (is & 0x0F) == 0 {
                    a.mov_imm32(Reg::X0, 0);
                } else {
                    let rs = emit_read_vi(a, Reg::X0, is, alloc);
                    a.ldr32_imm(Reg::X1, REG_CTX, OFF_MAC_FLAGS);
                    a.and_reg32(Reg::X0, rs, Reg::X1);
                }
                emit_write_vi(a, it, Reg::X0, true, alloc);
            }
        }
        LowerOp::Fmeq { it, is } => {
            emit_commit_mac(a, cycle_idx, commit_status);
            if (it & 0x0F) != 0 {
                let rs = emit_read_vi(a, Reg::X0, is, alloc);
                a.ldr32_imm(Reg::X1, REG_CTX, OFF_MAC_FLAGS);
                a.uxth32(Reg::X1, Reg::X1);
                a.cmp_reg32(rs, Reg::X1);
                a.cset32(Reg::X0, Cond::Eq);
                emit_write_vi(a, it, Reg::X0, true, alloc);
            }
        }
        LowerOp::Fmor { it, is } => {
            emit_commit_mac(a, cycle_idx, commit_status);
            if (it & 0x0F) != 0 {
                a.ldr32_imm(Reg::X0, REG_CTX, OFF_MAC_FLAGS);
                if (is & 0x0F) != 0 {
                    let rs = emit_read_vi(a, Reg::X1, is, alloc);
                    a.orr_reg32(Reg::X0, Reg::X0, rs);
                }
                emit_write_vi(a, it, Reg::X0, false, alloc);
            }
        }
        LowerOp::Fsset { imm12 } => {
            if commit_status {
                let sticky = u32::from(imm12 & 0x0FC0);
                if same_cycle_fmac {
                    a.ldr32_imm(Reg::X0, REG_CTX, OFF_MAC_P_VAL);
                    a.mov_imm32(Reg::X1, MAC_ENTRY_FSSET | (sticky << 16));
                    a.orr_reg32(Reg::X0, Reg::X0, Reg::X1);
                    a.str32_imm(Reg::X0, REG_CTX, OFF_MAC_P_VAL);
                } else {
                    a.mov_imm32(Reg::X6, MAC_ENTRY_FSSET | MAC_ENTRY_NO_MAC | (sticky << 16));
                    emit_push_mac_entry_w6(a, cycle_idx, true);
                }
            }
        }
        LowerOp::Xitop { it } => {
            if (it & 0x0F) != 0 {
                a.ldrh_imm(Reg::X0, REG_CTX, OFF_VIF_ITOP);
                a.and_low_bits32(Reg::X0, Reg::X0, 10);
                emit_write_vi(a, it, Reg::X0, true, alloc);
            }
        }
        LowerOp::Xtop { it } => {
            if is_vu1 && (it & 0x0F) != 0 {
                a.ldrh_imm(Reg::X0, REG_CTX, OFF_VIF_TOP);
                a.and_low_bits32(Reg::X0, Reg::X0, 10);
                emit_write_vi(a, it, Reg::X0, true, alloc);
            }
        }
        LowerOp::Mfp { dest, ft } => {
            emit_efu_check_commit(a, cycle_idx);
            if (ft & 0x1F) != 0 {
                a.ldr32_imm(Reg::X0, REG_CTX, OFF_P_REG);
                a.v_dup_4s_gpr(VReg::V0, Reg::X0);
                emit_store_vf(a, ft, dest, VReg::V0, alloc);
            }
        }
        LowerOp::Efu { op, fs, fsf } => {
            // Save live `V_ACC` and restore host FPCR around `jit_efu_helper(src_vf, op_tag, fsf)`.
            // Callee-saved `REG_STEP_REM` (`X28`) and `X19..X27` survive `BLR` automatically.
            a.ldr64_imm(Reg::X0, REG_CTX, OFF_ACC_PTR);
            a.str_q_imm(V_ACC, Reg::X0, 0);
            a.msr_fpcr(REG_SAVED_FPCR);

            let r = fs & 0x1F;
            if saved_vf == Some(r) {
                a.add_imm64(Reg::X0, REG_CTX, OFF_SNAP_VF as u16);
            } else {
                a.add_imm64(Reg::X0, REG_VF, vf_off(r) as u16);
            }
            a.mov_imm32(Reg::X1, efu_op_tag(op));
            a.mov_imm32(Reg::X2, fsf.index() as u32);
            a.ldr64_imm(Reg::X16, REG_CTX, OFF_EFU_HELPER);
            a.blr(Reg::X16);
            a.str32_imm(Reg::X0, REG_CTX, OFF_PENDING_P);

            a.mov_imm32(Reg::X0, VU_FPCR);
            a.msr_fpcr(Reg::X0);
            emit_reload_pinned_neon(a);
            a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx + u16::from(op.latency()));
            a.str64_imm(Reg::X0, REG_CTX, OFF_EFU_READY_AT);
        }
        LowerOp::XgKick { is } => {
            let src = emit_read_vi(a, Reg::X1, is, alloc);
            a.mov_imm32(Reg::X2, data_qw_mask);
            a.and_reg32(Reg::X1, src, Reg::X2);
            a.lsl_imm32(Reg::X1, Reg::X1, 4);
            a.ldr64_imm(Reg::X16, REG_CTX, OFF_XGKICK_THUNK);
            a.blr(Reg::X16);
        }
        _ => unreachable!("non-inlineable lower op"),
    }
}

fn emit_efu_check_commit(a: &mut Asm, cycle_idx: u16) {
    let lbl_done = a.new_label();
    a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx);
    a.ldr64_imm(Reg::X1, REG_CTX, OFF_EFU_READY_AT);
    a.cmp_reg64(Reg::X0, Reg::X1);
    a.b_cond(Cond::Lo, lbl_done);
    a.ldr32_imm(Reg::X2, REG_CTX, OFF_PENDING_P);
    a.str32_imm(Reg::X2, REG_CTX, OFF_P_REG);
    a.mov_imm64(Reg::X2, u64::MAX);
    a.str64_imm(Reg::X2, REG_CTX, OFF_EFU_READY_AT);
    a.bind(lbl_done);
}

#[allow(clippy::too_many_arguments)]
fn emit_efu_pair_guard(
    a: &mut Asm,
    cur_pc: u16,
    cycle_idx: u16,
    remaining_cycles: u16,
    step_checked: bool,
    delay_fallthrough: Option<u16>,
    is_efu: bool,
    dirty_vf: u32,
    dirty_vi: u16,
    stall_limit_exits: &mut Vec<StallLimitExit>,
    fdiv_near_limit_exits: &mut Vec<FdivNearLimitExit>,
) {
    let lbl_ok = a.new_label();
    let lbl_ready = a.new_label();
    let lbl_stall_limit = a.new_label();
    stall_limit_exits.push((lbl_stall_limit, cur_pc, delay_fallthrough, dirty_vf, dirty_vi));
    // `X2` holds `stall_until` (passed into `fdiv_near_limit_exits`).
    a.ldr64_imm(Reg::X2, REG_CTX, OFF_EFU_READY_AT);
    a.cmn_imm64(Reg::X2, 1);
    a.b_cond(Cond::Eq, lbl_ok);
    a.sub_imm64(Reg::X2, Reg::X2, 1);
    a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx);
    a.cmp_reg64(Reg::X0, Reg::X2);
    a.b_cond(Cond::Hs, lbl_ready);
    a.cmp_reg64(Reg::X2, REG_LIMIT);
    a.b_cond(Cond::Hs, lbl_stall_limit);
    if !step_checked {
        let lbl_efu_near = a.new_label();
        fdiv_near_limit_exits.push((
            lbl_efu_near,
            cur_pc,
            delay_fallthrough,
            false,
            dirty_vf,
            dirty_vi,
        ));
        a.add_imm64(Reg::X0, Reg::X2, remaining_cycles);
        a.cmp_reg64(Reg::X0, REG_LIMIT);
        a.b_cond(Cond::Hi, lbl_efu_near);
    } else {
        a.sub_reg64(REG_STEP_REM, REG_LIMIT, Reg::X2);
    }
    a.mov_reg64(REG_CYCLES, Reg::X2);
    if cycle_idx != 0 {
        a.sub_imm64(REG_CYCLES, REG_CYCLES, cycle_idx);
    }
    a.bind(lbl_ready);
    if is_efu {
        a.ldr32_imm(Reg::X1, REG_CTX, OFF_PENDING_P);
        a.str32_imm(Reg::X1, REG_CTX, OFF_P_REG);
    }
    a.bind(lbl_ok);
}

#[allow(clippy::too_many_arguments)]
fn emit_fdiv_pair_guard(
    a: &mut Asm,
    cur_pc: u16,
    cycle_idx: u16,
    remaining_cycles: u16,
    step_checked: bool,
    delay_fallthrough: Option<u16>,
    clear_ready_at: bool,
    dirty_vf: u32,
    dirty_vi: u16,
    stall_limit_exits: &mut Vec<StallLimitExit>,
    fdiv_near_limit_exits: &mut Vec<FdivNearLimitExit>,
) {
    let lbl_ok = a.new_label();
    let lbl_commit = a.new_label();
    let lbl_stall_limit = a.new_label();
    stall_limit_exits.push((lbl_stall_limit, cur_pc, delay_fallthrough, dirty_vf, dirty_vi));
    // `X2` holds `fdiv_ready_at` (passed into `fdiv_near_limit_exits`).
    a.ldr64_imm(Reg::X2, REG_CTX, OFF_FDIV_READY_AT);
    a.cmn_imm64(Reg::X2, 1);
    a.b_cond(Cond::Eq, lbl_ok);
    a.add_imm64(Reg::X0, REG_CYCLES, cycle_idx);
    a.cmp_reg64(Reg::X0, Reg::X2);
    a.b_cond(Cond::Hs, lbl_commit);
    a.cmp_reg64(Reg::X2, REG_LIMIT);
    a.b_cond(Cond::Hs, lbl_stall_limit);
    if !step_checked {
        let lbl_fdiv_near = a.new_label();
        fdiv_near_limit_exits.push((
            lbl_fdiv_near,
            cur_pc,
            delay_fallthrough,
            true,
            dirty_vf,
            dirty_vi,
        ));
        a.add_imm64(Reg::X0, Reg::X2, remaining_cycles);
        a.cmp_reg64(Reg::X0, REG_LIMIT);
        a.b_cond(Cond::Hi, lbl_fdiv_near);
    } else {
        a.sub_reg64(REG_STEP_REM, REG_LIMIT, Reg::X2);
    }
    a.mov_reg64(REG_CYCLES, Reg::X2);
    if cycle_idx != 0 {
        a.sub_imm64(REG_CYCLES, REG_CYCLES, cycle_idx);
    }
    a.bind(lbl_commit);
    a.ldr32_imm(Reg::X1, REG_CTX, OFF_PENDING_Q);
    a.str32_imm(Reg::X1, REG_CTX, OFF_Q);
    if clear_ready_at {
        a.mov_imm64(Reg::X1, u64::MAX);
        a.str64_imm(Reg::X1, REG_CTX, OFF_FDIV_READY_AT);
    }
    a.bind(lbl_ok);
}

fn emit_branch_target(
    a: &mut Asm,
    br: LowerOp,
    br_pc: u16,
    code_mask: u16,
    hazard: BranchViHazard,
    alloc: &VuRegAlloc,
    dirty_vi: &mut u16,
) {
    let pc_after = br_pc.wrapping_add(8) & code_mask;
    let fallthrough = pc_after.wrapping_add(8) & code_mask;
    let rel_target = |offset: i16| -> u32 {
        u32::from(pc_after.wrapping_add(offset.wrapping_mul(8) as u16) & code_mask)
    };

    let emit_read_vi_into = |a: &mut Asm, dst: Reg, reg: u8| {
        let r = reg & 0x0F;
        if r == 0 {
            a.mov_imm32(dst, 0);
        } else if let Some(hw) = alloc.get_vi(r) {
            if dst != hw {
                a.mov_reg32(dst, hw);
            }
        } else {
            a.ldrh_imm(dst, REG_VI, vi_off(r));
        }
    };

    let emit_cmp_two_vi = |a: &mut Asm, is: u8, it: u8, cond: Cond, offset: i16| {
        let is_r = is & 0x0F;
        let it_r = it & 0x0F;
        match hazard {
            BranchViHazard::None => {
                a.mov_imm32(Reg::X2, u32::from(fallthrough));
                a.mov_imm32(Reg::X3, rel_target(offset));
                let rs = emit_read_vi(a, Reg::X0, is_r, alloc);
                let rt = emit_read_vi(a, Reg::X1, it_r, alloc);
                a.cmp_reg32(rs, rt);
                a.csel32(Reg::X2, Reg::X3, Reg::X2, cond);
                a.str32_imm(Reg::X2, REG_CTX, OFF_BR_TARGET);
            }
            BranchViHazard::Static(haz_reg) => {
                a.mov_imm32(Reg::X2, u32::from(fallthrough));
                a.mov_imm32(Reg::X3, rel_target(offset));
                let rs = if is_r == haz_reg {
                    a.ldrh_imm(Reg::X0, REG_CTX, OFF_VI_BRANCH_DELAY_VAL);
                    Reg::X0
                } else {
                    emit_read_vi(a, Reg::X0, is_r, alloc)
                };
                let rt = if it_r == haz_reg {
                    a.ldrh_imm(Reg::X1, REG_CTX, OFF_VI_BRANCH_DELAY_VAL);
                    Reg::X1
                } else {
                    emit_read_vi(a, Reg::X1, it_r, alloc)
                };
                a.cmp_reg32(rs, rt);
                a.csel32(Reg::X2, Reg::X3, Reg::X2, cond);
                a.str32_imm(Reg::X2, REG_CTX, OFF_BR_TARGET);
            }
            BranchViHazard::Dynamic => {
                emit_read_vi_into(a, Reg::X0, is_r);
                emit_read_vi_into(a, Reg::X1, it_r);
                if is_r != 0 || it_r != 0 {
                    let lbl_no_delay = a.new_label();
                    a.ldr64_imm(Reg::X4, REG_CTX, OFF_VI_BRANCH_DELAY_AT);
                    a.cmp_reg64(REG_CYCLES, Reg::X4);
                    a.b_cond(Cond::Ne, lbl_no_delay);
                    a.ldrh_imm(Reg::X4, REG_CTX, OFF_VI_BRANCH_DELAY_REG);
                    a.ldrh_imm(Reg::X5, REG_CTX, OFF_VI_BRANCH_DELAY_VAL);
                    if is_r != 0 {
                        a.cmp_imm32(Reg::X4, u16::from(is_r));
                        a.csel32(Reg::X0, Reg::X5, Reg::X0, Cond::Eq);
                    }
                    if it_r != 0 {
                        a.cmp_imm32(Reg::X4, u16::from(it_r));
                        a.csel32(Reg::X1, Reg::X5, Reg::X1, Cond::Eq);
                    }
                    a.bind(lbl_no_delay);
                }
                a.mov_imm32(Reg::X2, u32::from(fallthrough));
                a.mov_imm32(Reg::X3, rel_target(offset));
                a.cmp_reg32(Reg::X0, Reg::X1);
                a.csel32(Reg::X2, Reg::X3, Reg::X2, cond);
                a.str32_imm(Reg::X2, REG_CTX, OFF_BR_TARGET);
            }
        }
    };

    let emit_cmp_zero_vi = |a: &mut Asm, is: u8, cond: Cond, offset: i16| {
        let is_r = is & 0x0F;
        match hazard {
            BranchViHazard::None => {
                a.mov_imm32(Reg::X2, u32::from(fallthrough));
                a.mov_imm32(Reg::X3, rel_target(offset));
                emit_read_vi_signed(a, Reg::X0, is_r, alloc);
                a.cmp_imm32(Reg::X0, 0);
                a.csel32(Reg::X2, Reg::X3, Reg::X2, cond);
                a.str32_imm(Reg::X2, REG_CTX, OFF_BR_TARGET);
            }
            BranchViHazard::Static(haz_reg) => {
                a.mov_imm32(Reg::X2, u32::from(fallthrough));
                a.mov_imm32(Reg::X3, rel_target(offset));
                if is_r == haz_reg {
                    a.ldrsh32_imm(Reg::X0, REG_CTX, OFF_VI_BRANCH_DELAY_VAL);
                } else {
                    emit_read_vi_signed(a, Reg::X0, is_r, alloc);
                }
                a.cmp_imm32(Reg::X0, 0);
                a.csel32(Reg::X2, Reg::X3, Reg::X2, cond);
                a.str32_imm(Reg::X2, REG_CTX, OFF_BR_TARGET);
            }
            BranchViHazard::Dynamic => {
                emit_read_vi_into(a, Reg::X0, is_r);
                if is_r != 0 {
                    let lbl_no_delay = a.new_label();
                    a.ldr64_imm(Reg::X4, REG_CTX, OFF_VI_BRANCH_DELAY_AT);
                    a.cmp_reg64(REG_CYCLES, Reg::X4);
                    a.b_cond(Cond::Ne, lbl_no_delay);
                    a.ldrh_imm(Reg::X4, REG_CTX, OFF_VI_BRANCH_DELAY_REG);
                    a.ldrh_imm(Reg::X5, REG_CTX, OFF_VI_BRANCH_DELAY_VAL);
                    a.cmp_imm32(Reg::X4, u16::from(is_r));
                    a.csel32(Reg::X0, Reg::X5, Reg::X0, Cond::Eq);
                    a.bind(lbl_no_delay);
                }
                a.sxth32(Reg::X0, Reg::X0);
                a.mov_imm32(Reg::X2, u32::from(fallthrough));
                a.mov_imm32(Reg::X3, rel_target(offset));
                a.cmp_imm32(Reg::X0, 0);
                a.csel32(Reg::X2, Reg::X3, Reg::X2, cond);
                a.str32_imm(Reg::X2, REG_CTX, OFF_BR_TARGET);
            }
        }
    };

    match br {
        LowerOp::Branch { offset } => {
            a.mov_imm32(Reg::X0, rel_target(offset));
            a.str32_imm(Reg::X0, REG_CTX, OFF_BR_TARGET);
        }
        LowerOp::BranchAndLink { it, offset } => {
            let ir = it & 0x0F;
            if ir != 0 {
                a.mov_imm32(Reg::X0, u32::from(fallthrough >> 3));
                emit_write_vi(a, ir, Reg::X0, true, alloc);
                *dirty_vi |= 1u16 << ir;
            }
            a.mov_imm32(Reg::X0, rel_target(offset));
            a.str32_imm(Reg::X0, REG_CTX, OFF_BR_TARGET);
        }
        LowerOp::Ibeq { is, it, offset } => emit_cmp_two_vi(a, is, it, Cond::Eq, offset),
        LowerOp::Ibne { is, it, offset } => emit_cmp_two_vi(a, is, it, Cond::Ne, offset),
        LowerOp::Ibltz { is, offset } => emit_cmp_zero_vi(a, is, Cond::Lt, offset),
        LowerOp::Ibgtz { is, offset } => emit_cmp_zero_vi(a, is, Cond::Gt, offset),
        LowerOp::Iblez { is, offset } => emit_cmp_zero_vi(a, is, Cond::Le, offset),
        LowerOp::Ibgez { is, offset } => emit_cmp_zero_vi(a, is, Cond::Ge, offset),
        LowerOp::Jr { is } => {
            let rs = emit_read_vi(a, Reg::X0, is, alloc);
            a.lsl_imm32(Reg::X0, rs, 3);
            a.mov_imm32(Reg::X1, u32::from(code_mask));
            a.and_reg32(Reg::X0, Reg::X0, Reg::X1);
            a.str32_imm(Reg::X0, REG_CTX, OFF_BR_TARGET);
        }
        LowerOp::Jalr { it, is } => {
            let rs = emit_read_vi(a, Reg::X0, is, alloc);
            a.lsl_imm32(Reg::X0, rs, 3);
            a.mov_imm32(Reg::X1, u32::from(code_mask));
            a.and_reg32(Reg::X0, Reg::X0, Reg::X1);
            a.str32_imm(Reg::X0, REG_CTX, OFF_BR_TARGET);
            let ir = it & 0x0F;
            if ir != 0 {
                a.mov_imm32(Reg::X0, u32::from(fallthrough >> 3));
                emit_write_vi(a, ir, Reg::X0, true, alloc);
                *dirty_vi |= 1u16 << ir;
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

        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes on aarch64");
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
        // Under AArch64 NEON RTZ, FP overflow saturates to +/-0x7F7F_FFFF (finite max, never Inf/NaN),
        // while exact zeros and normal lanes match bit-for-bit.
        assert_eq!(vu_j.vf[11][0], 0x7F7F_FFFF, "MUL +overflow must saturate finite");
        assert_eq!(vu_j.vf[11][1..], vu_i.vf[11][1..], "MUL non-overflow lanes mismatch");
        assert_eq!(vu_j.vf[12][0], 0x7F7F_FFFF, "MADD +overflow must stay finite (no NaN)");
        assert_eq!(vu_j.vf[12][1..], vu_i.vf[12][1..], "MADD non-overflow lanes mismatch");
        // Perspective divide-by-0 -> MULq -> guardband MAX -> FTOI4 must match bit-for-bit!
        assert_eq!(vu_j.vf[13], [0x7F7F_FFFF, 0x0000_0000, 0xFF7F_FFFF, 0x7F7F_FFFF]);
        assert_eq!(vu_j.vf[14][1..3], vu_i.vf[14][1..3], "guardband zero/neg clamp mismatch");
        assert_eq!(vu_j.vf[15], vu_i.vf[15], "guardband -> FTOI4 must be bit-exact");
        assert_eq!(vu_j.vf[16][0], 0x7F7F_FFFF, "DIV overflow must saturate finite");
        assert_eq!(vu_j.vf[17][0], vu_i.vf[17][0], "SQRT denormal parity mismatch");
        assert_eq!(vu_j.vf[18][0], vu_i.vf[18][0], "RSQRT 0/max parity mismatch");
        assert_eq!(vu_j.vf[19][0], 0xFF7F_FFFF, "RSQRT -10/0 -> ADDq must stay negative finite");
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
        // Exercises direct `b rel26` linking across multiple VU1 blocks (`B` +
        // `IBNE`), intra-block `VuVfCache` exact (`V6`) and broadcast (`V7`)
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
            (s1_u(FieldMask::XYZW, 10, 3, 11, 0x0A), l_nop), // [3] MADDz vf11, vf03, vf10z (populates V6=vf11)
            (s1_u(FieldMask::XYZW, 1, 11, 12, 0x28), l_mr32_11), // [4] ADD vf12, vf11, vf01 | MR32 vf11, vf11 (invalidates V6)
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
        // all direct `b rel26` links cleanly and matches the interpreter again.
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
        // fast-forwards `REG_CYCLES` mid-block so an FMAC < 4 pairs before `FMAND` commits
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

    #[test]
    fn vu1_jit_a64_16_pinned_vfs_itof_abs_xgkick_and_neg_offsets_match_interpreter() {
        // Exercises all 16 AArch64 NEON pinned FMAC slots (`V16..=V31`),
        // `ITOF4`/`FTOI4`/`ABS`, negative `LQ`/`SQ`/`ILW`/`ISW` offsets, and
        // `XGKICK` PATH1 byte streaming with zero interpreter cycles.
        let mut vu_i = Vu::new(Unit::Vu1);
        // Populate 16 read-only VF inputs (vf01..=vf16) to saturate all 16 V16..=V31 slots.
        for (r, vf) in vu_i.vf[1..=16].iter_mut().enumerate() {
            let base = (r + 1) as f32;
            *vf = [f(base * 0.25), f(-base * 0.5), f(base * 0.125), f(1.0)];
        }
        // vf17: integer values for ITOF4, vf18: negative / -max / -0.0 values for ABS.
        vu_i.vf[17] = [32, (-48i32) as u32, 0, 160];
        vu_i.vf[18] = [f(-3.5), 0xFFFF_FFFF, 0x8000_0000, f(7.25)];
        vu_i.vi[1] = 10; // base pointer for negative offsets (-2 -> qw 8, -1 -> qw 9)
        vu_i.vi[2] = 0x1234;
        vu_i.vi[4] = 20; // XGKICK GIFtag at qw 20
        // Seed data[8] for negative-offset LQ/ILW.
        vu_i.write_data_qword(8, [f(1.25), f(-2.5), f(3.75), f(4.0)]);
        // Seed a minimal 1-qword GIFtag (EOP=1, NLOOP=0) at qw 20 for XGKICK.
        vu_i.write_data_qword(20, [0x0000_8000, 0, 0, 0]);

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
        let l_lq = |dest: FieldMask, ft: u8, is: u8, off: i16| -> u32 {
            (u32::from(dest.0) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(is) << 11)
                | (u32::from(off as u16) & 0x7FF)
        };
        let l_sq = |dest: FieldMask, fs: u8, it: u8, off: i16| -> u32 {
            (0x01u32 << 25)
                | (u32::from(dest.0) << 21)
                | (u32::from(it) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(off as u16) & 0x7FF)
        };
        let l_ilw = |dest: FieldMask, it: u8, is: u8, off: i16| -> u32 {
            (0x04u32 << 25)
                | (u32::from(dest.0) << 21)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | (u32::from(off as u16) & 0x7FF)
        };
        let l_isw = |dest: FieldMask, it: u8, is: u8, off: i16| -> u32 {
            (0x05u32 << 25)
                | (u32::from(dest.0) << 21)
                | (u32::from(it) << 16)
                | (u32::from(is) << 11)
                | (u32::from(off as u16) & 0x7FF)
        };
        let l_xgkick = |fs: u8| -> u32 {
            (0x40u32 << 25) | (u32::from(fs) << 11) | ((0x6Cu32 >> 2) << 6) | 0x3C
        };

        // Accumulate all 16 pinned VFs (vf01..=vf16) using broadcast MADDA + final MADD,
        // interleaved with ITOF4, ABS, negative-offset LQ/SQ/ILW/ISW, and XGKICK.
        let mut prog: Vec<(u32, u32)> = Vec::new();
        // [0] MULAx ACC, vf01, vf02.x (uses vf01 & vf02)
        prog.push((s2_u(FieldMask::XYZW, 2, 1, 0x18), l_lq(FieldMask::XYZW, 20, 1, -2)));
        // [1..8] MADDAx..w across vf03..=vf16
        for k in 0..7u8 {
            let fs = 3 + k * 2;
            let ft = 4 + k * 2;
            let bc = u32::from(k & 3);
            prog.push((s2_u(FieldMask::XYZW, ft, fs, 0x08 + bc), l_nop));
        }
        // Re-read all 16 pinned VFs so each has >= 2 FMAC reads (eligible for pinning!).
        for k in 0..8u8 {
            let fs = 1 + k * 2;
            let ft = 2 + k * 2;
            let bc = u32::from((k + 1) & 3);
            prog.push((s2_u(FieldMask::XYZW, ft, fs, 0x08 + bc), l_nop));
        }
        // Final MADDx vf21, vf01, vf16.x + ISW.x vi02, -1(vi01)
        prog.push((s1_u(FieldMask::XYZW, 16, 1, 21, 0x08), l_isw(FieldMask::X, 2, 1, -1)));
        // ITOF4 vf22, vf17 | ILW.x vi03, -1(vi01)
        prog.push((s2_u(FieldMask::XYZW, 22, 17, 0x11), l_ilw(FieldMask::X, 3, 1, -1)));
        // ABS vf23, vf18 | SQ.xyzw vf21, -3(vi01)
        prog.push((s2_u(FieldMask::XYZW, 23, 18, 0x1D), l_sq(FieldMask::XYZW, 21, 1, -3)));
        // XGKICK vi04
        prog.push((u_nop, l_xgkick(4)));
        prog.push((u_nop_e, l_nop));
        prog.push((u_nop, l_nop));

        for (idx, &(u, l)) in prog.iter().enumerate() {
            vu_i.write_micro_pair(idx, u, l);
        }
        vu_i.start_micro(0);

        let mut vu_j = vu_i.clone();
        let mut path1_i: Vec<u8> = Vec::new();
        let mut path1_j: Vec<u8> = Vec::new();

        // Run interpreter with PATH1 sink.
        while vu_i.at < 120 {
            if vu_i.is_completely_idle() {
                vu_i.at = 120;
                break;
            }
            vu_i.step_one_cycle();
            if vu_i.xgkick.out_len > 0 {
                let _ = vu_i.xgkick.stream_direct_bytes(&vu_i.data, 0, |b| {
                    path1_i.extend_from_slice(b);
                    b.len() / 16
                });
            }
        }

        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes on aarch64");
        jit.catch_up_with_path1_bytes_sink(&mut vu_j, 120, |b| {
            path1_j.extend_from_slice(b);
            b.len() / 16
        });

        assert_eq!(vu_j.vf[20], vu_i.vf[20], "negative-offset LQ mismatch");
        assert_eq!(vu_j.vf[21], vu_i.vf[21], "16 pinned VF MADDA/MADD mismatch");
        assert_eq!(vu_j.vf[22], vu_i.vf[22], "ITOF4 mismatch");
        assert_eq!(vu_j.vf[23], vu_i.vf[23], "ABS mismatch");
        assert_eq!(vu_j.vi[3], 0x1234, "negative-offset ISW/ILW mismatch");
        assert_eq!(vu_j.vi[3], vu_i.vi[3]);
        assert_eq!(vu_j.read_data_qword(7), vu_i.read_data_qword(7), "negative-offset SQ mismatch");
        assert_eq!(path1_j, path1_i, "XGKICK PATH1 bytes mismatch");
        assert_eq!(path1_j.len(), 16, "expected 1 GIFtag qword streamed");
        assert_eq!(jit.stats().interp_cycles, 0);
    }

    #[test]
    fn vu_jit_integer_branch_delay_hazard_matches_interpreter() {
        let u_nop: u32 = 0x0000_02FF;
        let u_nop_e: u32 = 0x4000_02FF;
        let l_nop: u32 = 0x8000_033C;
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

        let prog: &[(u32, u32)] = &[
            (u_nop, l_lqd(1, 8)),
            (u_nop, l_ibeq(4, 8, 2)),
            (u_nop, l_nop),
            (u_nop, l_iaddiu(11, 0, 0xEE)),
            (u_nop, l_b(1)),
            (u_nop, l_iand(7, 7, 6)),
            (u_nop, l_ibltz(7, 2)),
            (u_nop, l_nop),
            (u_nop, l_iaddiu(12, 0, 0xEE)),
            (u_nop, l_fcand(1)),
            (u_nop, l_ibne(1, 0, 2)),
            (u_nop, l_nop),
            (u_nop, l_iaddiu(13, 0, 0xEE)),
            (u_nop, l_ibne(10, 0, -1)),
            (u_nop, l_iaddi(10, 10, -1)),
            (u_nop_e, l_nop),
            (u_nop, l_nop),
        ];

        let make_vu = || {
            let mut vu = Vu::new(Unit::Vu1);
            vu.clip_flags = 1;
            vu.vi[4] = 10;
            vu.vi[6] = 0x7FFF;
            vu.vi[7] = 0x8001;
            vu.vi[8] = 10;
            vu.vi[10] = 3;
            for (idx, &(u, l)) in prog.iter().enumerate() {
                vu.write_micro_pair(idx, u, l);
            }
            vu.start_micro(0);
            vu
        };

        let mut vu_i = make_vu();
        while vu_i.running {
            vu_i.step_one_cycle();
        }
        let mut vu_j = make_vu();
        let mut jit = VuJit::new(Unit::Vu1).expect("VuJit initializes on aarch64");
        jit.catch_up(&mut vu_j, 500);
        assert_eq!(jit.stats().interp_cycles, 0);
        assert_eq!(vu_j.vi, vu_i.vi);
        assert_eq!(vu_j.tpc, vu_i.tpc);
        assert_eq!(vu_j.running, vu_i.running);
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

        let prog: &[(u32, u32)] = &[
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
            (u_add(FieldMask::XYZ, 10, 1, 2), l_nop), // 11: neg FMAC before FSSET
            (u_mulq(FieldMask(0b1100), 6, 6), l_fsset(0)), // 12: cross-block FSSET 0
            (u_addw(FieldMask::XYZ, 0, 18, 5), l_b(1)), // 13: pos | jump to 15
            (u_addw(FieldMask::XYZ, 0, 18, 5), l_nop), // 14: delay slot (pos)
            (u_nop, l_nop),                           // 15: pc=12 FSSET commits here
            (u_nop, l_nop),                           // 16: pc=13 Addw commits here
            (u_nop, l_fsand(4, 0x0080)),              // 17: must be 0
            (u_nop, l_fsset(0x0140)),                 // 18: non-FMAC FSSET US|ZS
            (u_subw(FieldMask(0b0110), 0, 18, 5), l_nop), // 19: neg -> ORs SS
            (u_nop, l_nop),                           // 20
            (u_nop, l_nop),                           // 21
            (u_nop, l_fsand(5, 0x0FFF)),              // 22: sees 0x0140 | current
            (u_nop_e, l_nop),                         // 23
            (u_nop, l_fsand(6, 0x0FFF)),              // 24: sees 0x01C0 | S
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
                    for (idx, &(u, l)) in prog.iter().enumerate() {
                        vu.write_micro_pair(idx, u, l);
                    }
                    vu.start_micro(0);
                    vu
                };

                let mut vu_i = make_vu();
                while vu_i.running {
                    vu_i.step_one_cycle();
                }
                let mut vu_j = make_vu();
                let mut jit = VuJit::new(unit).expect("VuJit initializes on aarch64");
                jit.catch_up(&mut vu_j, 500);
                assert!(jit.stats().entries > 0);
                assert_eq!(vu_j.vi[1..=6], vu_i.vi[1..=6], "{unit:?} vf17_x={vf17_x}");
                assert_eq!(vu_j.mac_flags, vu_i.mac_flags, "{unit:?} vf17_x={vf17_x}");
                assert_eq!(vu_j.status_flags, vu_i.status_flags, "{unit:?} vf17_x={vf17_x}");

                // 1-cycle step_checked parity across every single cycle.
                let mut vu_i_s = make_vu();
                let mut vu_j_s = make_vu();
                let mut jit_s = VuJit::new(unit).expect("VuJit initializes on aarch64");
                for cyc in 1..=vu_i.at {
                    vu_i_s.step_one_cycle();
                    jit_s.catch_up(&mut vu_j_s, cyc);
                    assert_eq!(vu_j_s.vi[1..=6], vu_i_s.vi[1..=6], "vi at cyc {cyc}");
                    assert_eq!(vu_j_s.status_flags, vu_i_s.status_flags, "status at cyc {cyc}");
                    assert_eq!(vu_j_s.mac_flags, vu_i_s.mac_flags, "mac at cyc {cyc}");
                }
            }
        }
    }
}
