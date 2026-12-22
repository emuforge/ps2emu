//! Native x86_64/SSE2 dynamic recompiler for VU0 and VU1 microprograms.
//!
//! All `unsafe` code in `ps2-vu-jit` is isolated in this module:
//! - Entering compiled x86_64/SSE2 machine code in `forge_jit_memory::CodeMemory`.
//! - Passing raw pointers to `Vu::vf`, `Vu::vi`, `Vu::data`, and the dispatch
//!   table that stay valid for the synchronous duration of one [`VuJit::catch_up`].
#![allow(unsafe_code)]

use core::mem::offset_of;

use forge_jit_memory::CodeMemory;
use ps2_types::Cycle;
use ps2_types::sched::Timed;
use ps2_vu::float::{ONE, POS_ZERO};
use ps2_vu::isa::{Bc, FieldMask, LowerOp, UpperCtrl, UpperOp, decode_lower, decode_upper};
use ps2_vu::{Unit, Vu};

use crate::VuJitStats;
use crate::x64::{Asm, Cc, Label, Reg, Xmm};

/// Executable code cache capacity per VU (4 MiB virtual; demand-paged).
const CODE_CACHE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum 64-bit VU instruction pairs compiled into one basic block.
const MAX_BLOCK_PAIRS: usize = 64;

/// Host MXCSR for PS2 VU arithmetic: FTZ (bit 15) | RTZ (bits 14..13 = 3) |
/// all exceptions masked (bits 12..7 = 0x3F) | DAZ (bit 6).
const VU_MXCSR: u32 = 0xFFC0;

const EXIT_LIMIT: u32 = 0;
const EXIT_UNCOMPILED: u32 = 1;
const EXIT_INTERP: u32 = 2;
const EXIT_NEAR_LIMIT: u32 = 3;
const EXIT_XGKICK: u32 = 4;
const EXIT_EBIT_DONE: u32 = 5;

/// Shared control and constant table pinned in `RBP` while running compiled VU code.
#[repr(C, align(16))]
struct VuJitContext {
    /// 16-entry lane blend masks for `FieldMask(0..16)` (`bit 3=x .. bit 0=w`).
    lane_masks: [[u32; 4]; 16],
    /// `[0x7FFF_FFFF; 4]` for `ABS`.
    abs_mask: [u32; 4],
    /// `ITOF4/12/15` scale factors (`2^-4`, `2^-12`, `2^-15`).
    itof4_scale: [u32; 4],
    itof12_scale: [u32; 4],
    itof15_scale: [u32; 4],
    /// `FTOI4/12/15` scale factors (`2^4`, `2^12`, `2^15`).
    ftoi4_scale: [u32; 4],
    ftoi12_scale: [u32; 4],
    ftoi15_scale: [u32; 4],
    /// VU accumulator `ACC` (`{x, y, z, w}`).
    acc: [u32; 4],
    /// Pre-upper snapshot of a single VF register when lower reads upper's dest VF.
    snap_vf: [u32; 4],
    vf_ptr: *mut [u32; 4],
    vi_ptr: *mut u16,
    data_ptr: *mut u8,
    dispatch_ptr: *const *const u8,
    exit_trampoline: *const u8,
    cycles: u64,
    limit: u64,
    fdiv_ready_at: u64,
    clip_p_at: [u64; 4],
    clip_p_bits: [u32; 4],
    q: u32,
    pending_q: u32,
    i_reg: u32,
    clip_flags: u32,
    tpc: u32,
    br_target: u32,
    exit_reason: u32,
    vu_mxcsr: u32,
    vif_itop: u16,
    vif_top: u16,
    xgkick_addr: u16,
    branch_pending: u8,
    interlock_released: u8,
}

const OFF_LANE_MASKS: i32 = offset_of!(VuJitContext, lane_masks) as i32;
const OFF_ABS_MASK: i32 = offset_of!(VuJitContext, abs_mask) as i32;
const OFF_ITOF4_SCALE: i32 = offset_of!(VuJitContext, itof4_scale) as i32;
const OFF_ITOF12_SCALE: i32 = offset_of!(VuJitContext, itof12_scale) as i32;
const OFF_ITOF15_SCALE: i32 = offset_of!(VuJitContext, itof15_scale) as i32;
const OFF_FTOI4_SCALE: i32 = offset_of!(VuJitContext, ftoi4_scale) as i32;
const OFF_FTOI12_SCALE: i32 = offset_of!(VuJitContext, ftoi12_scale) as i32;
const OFF_FTOI15_SCALE: i32 = offset_of!(VuJitContext, ftoi15_scale) as i32;
const OFF_ACC: i32 = offset_of!(VuJitContext, acc) as i32;
const OFF_SNAP_VF: i32 = offset_of!(VuJitContext, snap_vf) as i32;
const OFF_VF_PTR: i32 = offset_of!(VuJitContext, vf_ptr) as i32;
const OFF_VI_PTR: i32 = offset_of!(VuJitContext, vi_ptr) as i32;
const OFF_DATA_PTR: i32 = offset_of!(VuJitContext, data_ptr) as i32;
const OFF_DISPATCH_PTR: i32 = offset_of!(VuJitContext, dispatch_ptr) as i32;
const OFF_EXIT_TRAMPOLINE: i32 = offset_of!(VuJitContext, exit_trampoline) as i32;
const OFF_CYCLES: i32 = offset_of!(VuJitContext, cycles) as i32;
const OFF_LIMIT: i32 = offset_of!(VuJitContext, limit) as i32;
const OFF_FDIV_READY_AT: i32 = offset_of!(VuJitContext, fdiv_ready_at) as i32;
const OFF_CLIP_P_AT: i32 = offset_of!(VuJitContext, clip_p_at) as i32;
const OFF_CLIP_P_BITS: i32 = offset_of!(VuJitContext, clip_p_bits) as i32;
const OFF_Q: i32 = offset_of!(VuJitContext, q) as i32;
const OFF_PENDING_Q: i32 = offset_of!(VuJitContext, pending_q) as i32;
const OFF_I_REG: i32 = offset_of!(VuJitContext, i_reg) as i32;
const OFF_CLIP_FLAGS: i32 = offset_of!(VuJitContext, clip_flags) as i32;
const OFF_TPC: i32 = offset_of!(VuJitContext, tpc) as i32;
const OFF_BR_TARGET: i32 = offset_of!(VuJitContext, br_target) as i32;
const OFF_EXIT_REASON: i32 = offset_of!(VuJitContext, exit_reason) as i32;
const OFF_VU_MXCSR: i32 = offset_of!(VuJitContext, vu_mxcsr) as i32;
const OFF_VIF_ITOP: i32 = offset_of!(VuJitContext, vif_itop) as i32;
const OFF_VIF_TOP: i32 = offset_of!(VuJitContext, vif_top) as i32;
const OFF_XGKICK_ADDR: i32 = offset_of!(VuJitContext, xgkick_addr) as i32;
const OFF_BRANCH_PENDING: i32 = offset_of!(VuJitContext, branch_pending) as i32;
const OFF_INTERLOCK_RELEASED: i32 = offset_of!(VuJitContext, interlock_released) as i32;

type EnterFn = unsafe extern "C" fn(*mut VuJitContext, *const u8);

/// Native x86_64/SSE2 dynamic recompiler for one PlayStation 2 Vector Unit.
pub struct VuJit {
    unit: Unit,
    code_mask: u16,
    data_qw_mask: u32,
    code: CodeMemory,
    enter_fn: EnterFn,
    exit_trampoline: *const u8,
    exit_uncompiled_trampoline: *const u8,
    exit_interp_trampoline: *const u8,
    dispatch: Vec<*const u8>,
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
            .field("code_used", &self.code.used())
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

impl VuJit {
    /// Allocates W^X code memory via `forge-jit-memory` and emits entry/exit
    /// trampolines for the given vector unit (`Unit::Vu0` or `Unit::Vu1`).
    pub fn new(unit: Unit) -> Result<Self, String> {
        let mem_len = unit.mem_len();
        let slots = mem_len / 8;
        let code_mask = ((mem_len - 1) & !7) as u16;
        let data_qw_mask = ((mem_len / 16) - 1) as u32;

        let mut code = CodeMemory::new(CODE_CACHE_BYTES)
            .map_err(|e| format!("forge-jit-memory allocation failed: {e}"))?;
        let mut asm = Asm::new();
        let (enter_fn, exit_trampoline, exit_uncompiled_trampoline, exit_interp_trampoline) =
            emit_trampolines(&mut code, &mut asm)?;

        let dispatch = vec![exit_uncompiled_trampoline; slots];
        let mut ctx = Box::new(VuJitContext {
            lane_masks: build_lane_masks(),
            abs_mask: [0x7FFF_FFFF; 4],
            itof4_scale: [f32::to_bits(1.0 / 16.0); 4],
            itof12_scale: [f32::to_bits(1.0 / 4096.0); 4],
            itof15_scale: [f32::to_bits(1.0 / 32768.0); 4],
            ftoi4_scale: [f32::to_bits(16.0); 4],
            ftoi12_scale: [f32::to_bits(4096.0); 4],
            ftoi15_scale: [f32::to_bits(32768.0); 4],
            acc: [0; 4],
            snap_vf: [0; 4],
            vf_ptr: core::ptr::null_mut(),
            vi_ptr: core::ptr::null_mut(),
            data_ptr: core::ptr::null_mut(),
            dispatch_ptr: dispatch.as_ptr(),
            exit_trampoline,
            cycles: 0,
            limit: 0,
            fdiv_ready_at: u64::MAX,
            clip_p_at: [u64::MAX; 4],
            clip_p_bits: [0; 4],
            q: 0,
            pending_q: 0,
            i_reg: 0,
            clip_flags: 0,
            tpc: 0,
            br_target: 0,
            exit_reason: EXIT_LIMIT,
            vu_mxcsr: VU_MXCSR,
            vif_itop: 0,
            vif_top: 0,
            xgkick_addr: 0,
            branch_pending: 0,
            interlock_released: 0,
        });
        ctx.dispatch_ptr = dispatch.as_ptr();

        Ok(Self {
            unit,
            code_mask,
            data_qw_mask,
            code,
            enter_fn,
            exit_trampoline,
            exit_uncompiled_trampoline,
            exit_interp_trampoline,
            dispatch,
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

    /// Invalidates all compiled microprogram blocks and resets the code cache.
    pub fn invalidate_all(&mut self) {
        self.code.reset();
        let (enter_fn, exit_trampoline, exit_uncompiled_trampoline, exit_interp_trampoline) =
            emit_trampolines(&mut self.code, &mut self.asm)
                .expect("vu-jit trampolines fit in code cache");
        self.enter_fn = enter_fn;
        self.exit_trampoline = exit_trampoline;
        self.exit_uncompiled_trampoline = exit_uncompiled_trampoline;
        self.exit_interp_trampoline = exit_interp_trampoline;
        self.ctx.exit_trampoline = exit_trampoline;
        self.dispatch.fill(exit_uncompiled_trampoline);
        self.stats.flushes += 1;
    }

    /// Advances `vu` to `to` using native x86_64/SSE2 compiled blocks whenever
    /// possible, falling back cleanly to `vu.step_one_cycle()` for `E`/`D`/`T`/`M`
    /// bits, `XGKICK`, `EFU`, flag-delay edge cases, or idle pipelines.
    pub fn catch_up(&mut self, vu: &mut Vu, to: Cycle) {
        self.catch_up_inner(vu, to, None::<fn([u32; 4]) -> bool>, false);
    }

    /// Advances VU0 up to `to`, stopping immediately at the exact cycle VU0
    /// finishes running micro-mode and FDIV (`!vu.running && !vu.fdiv.busy`)
    /// so stalled EE COP2 interlocks (`QMFC2.I`, `CFC2.I`, `VWAITQ`) resume
    /// without single-stepping 1 cycle at a time.
    pub fn catch_up_until_cop2_ready(&mut self, vu: &mut Vu, to: Cycle) {
        self.catch_up_inner(vu, to, None::<fn([u32; 4]) -> bool>, true);
    }

    /// Advances VU1 to `to`, streaming `XGKICK` PATH1 quadwords directly into
    /// `on_path1_qw` without 16-qword staging buffer round-trips or 16-cycle
    /// chunking. If `on_path1_qw` returns `false`, PATH1 backpressure stalls
    /// cleanly without dropping any quadword.
    pub fn catch_up_with_path1_sink(
        &mut self,
        vu: &mut Vu,
        to: Cycle,
        on_path1_qw: impl FnMut([u32; 4]) -> bool,
    ) {
        self.catch_up_inner(vu, to, Some(on_path1_qw), false);
    }

    fn catch_up_inner<F: FnMut([u32; 4]) -> bool>(
        &mut self,
        vu: &mut Vu,
        to: Cycle,
        mut path1_sink: Option<F>,
        stop_on_cop2_ready: bool,
    ) {
        if to <= vu.at {
            return;
        }
        if vu.code.len() != self.unit.mem_len() || vu.data.len() != self.unit.mem_len() {
            vu.catch_up(to);
            return;
        }
        if self.cached_code_gen != vu.code_gen.0 {
            if self.cached_code_gen != u64::MAX {
                self.invalidate_all();
            }
            self.cached_code_gen = vu.code_gen.0;
        }

        while vu.at < to {
            if stop_on_cop2_ready && !vu.running && !vu.fdiv.busy {
                break;
            }
            if vu.is_completely_idle() {
                vu.at = to;
                break;
            }

            // Fast-path: VU0/VU1 is not running and only has <= 4 cycles of
            // FMAC flag tail to drain (no XGKICK/FDIV/EFU active).
            if !vu.running && !vu.e_delay && !vu.fdiv.busy && !vu.efu.busy && !vu.xgkick.active {
                while vu.at < to && vu.fmac.is_active() {
                    vu.fmac.tick(&mut vu.mac_flags, &mut vu.clip_flags, &mut vu.status_flags);
                    vu.at += 1;
                }
                if !vu.fmac.is_active() {
                    vu.at = to;
                }
                break;
            }

            // Fast-path: VU1 finished running (after E-bit) and is only draining
            // XGKICK PATH1 (and/or at most 4 cycles of FMAC tail). Stream all
            // remaining XGKICK quadwords straight into the sink in one loop!
            if self.unit == Unit::Vu1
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
                        let spent = vu.xgkick.stream_direct(&vu.data, 1, &mut *sink);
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
                    let spent = vu.xgkick.stream_direct(&vu.data, budget, &mut *sink);
                    vu.at += spent;
                    if vu.xgkick.active && vu.at < to {
                        // Backpressured by GIF PATH1; advance clock in O(1).
                        vu.signals.gif_path1_ready = false;
                        vu.at = to;
                    }
                    continue;
                }
                vu.at = to;
                break;
            }

            // Fast-path XGKICK double-kick stall: stream xgkick directly without
            // full VU instruction fetch/decode when no other pipelines are busy.
            if self.unit == Unit::Vu1
                && vu.xgkick.stall_after_second
                && !vu.fmac.is_active()
                && !vu.fdiv.busy
                && !vu.efu.busy
            {
                if let Some(sink) = path1_sink.as_mut() {
                    while vu.at < to && vu.xgkick.stall_after_second {
                        let spent = vu.xgkick.stream_direct(&vu.data, 1, &mut *sink);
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

            // Use the exact interpreter for non-running pipelines, delay slots,
            // E-bit delay, EFU, XGKICK double-kick stall, or pending CLIP flag
            // commits left over from an earlier interpreter step.
            if !vu.running
                || vu.e_delay
                || vu.branch_pending
                || vu.efu.busy
                || vu.xgkick.stall_after_second
                || vu.fmac.flags.iter().any(|f| f.cycles_left > 0 && f.update_clip)
            {
                vu.step_one_cycle();
                if self.unit == Unit::Vu1
                    && vu.xgkick.out_len > 0
                    && let Some(sink) = path1_sink.as_mut()
                {
                    let _ = vu.xgkick.stream_direct(&vu.data, 0, &mut *sink);
                }
                self.stats.interp_cycles += 1;
                continue;
            }

            let tpc = (vu.tpc & self.code_mask) as usize;
            let slot = tpc >> 3;
            let mut ptr = self.dispatch[slot];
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
                if self.unit == Unit::Vu1
                    && vu.xgkick.out_len > 0
                    && let Some(sink) = path1_sink.as_mut()
                {
                    let _ = vu.xgkick.stream_direct(&vu.data, 0, &mut *sink);
                }
                self.stats.interp_cycles += 1;
                continue;
            }

            // Ensure vf00 and vi00 invariants before entering compiled code.
            vu.vf[0] = [POS_ZERO, POS_ZERO, POS_ZERO, ONE];
            vu.vi[0] = 0;

            let start_at = vu.at;
            let fdiv_ready_at = if vu.fdiv.busy {
                start_at.saturating_add(u64::from(vu.fdiv.cycles_left))
            } else {
                u64::MAX
            };

            // Transfer any pending 4-cycle FMAC CLIP updates into the JIT FIFO
            // (sorted newest at slot 0, oldest at highest occupied slot).
            let mut pending_clips = [(0u8, 0u8); 4];
            let mut n_clips = 0usize;
            for f in &mut vu.fmac.flags {
                if f.cycles_left > 0 && f.update_clip {
                    pending_clips[n_clips] = (f.cycles_left, f.clip_bits & 0x3F);
                    n_clips += 1;
                    f.update_clip = false;
                    if !f.update_mac {
                        f.cycles_left = 0;
                    }
                }
            }
            // Sort by cycles_left descending (largest = newest at index 0).
            pending_clips[..n_clips].sort_by_key(|a| core::cmp::Reverse(a.0));

            {
                let ctx = &mut *self.ctx;
                ctx.vf_ptr = vu.vf.as_mut_ptr();
                ctx.vi_ptr = vu.vi.as_mut_ptr();
                ctx.data_ptr = vu.data.as_mut_ptr();
                ctx.dispatch_ptr = self.dispatch.as_ptr();
                ctx.exit_trampoline = self.exit_trampoline;
                ctx.acc = vu.acc;
                ctx.cycles = start_at;
                ctx.limit = to;
                ctx.fdiv_ready_at = fdiv_ready_at;
                ctx.clip_p_at = [u64::MAX; 4];
                ctx.clip_p_bits = [0; 4];
                for (i, &(rem, bits)) in pending_clips.iter().take(n_clips).enumerate() {
                    ctx.clip_p_at[i] = start_at.saturating_add(u64::from(rem));
                    ctx.clip_p_bits[i] = u32::from(bits);
                }
                ctx.q = vu.q;
                ctx.pending_q = vu.fdiv.pending_q;
                ctx.i_reg = vu.i;
                ctx.clip_flags = vu.clip_flags & 0x00FF_FFFF;
                ctx.tpc = tpc as u32;
                ctx.br_target = 0;
                ctx.exit_reason = EXIT_LIMIT;
                ctx.vif_itop = vu.signals.vif_itop;
                ctx.vif_top = vu.signals.vif_top;
                ctx.branch_pending = 0;
                ctx.interlock_released = u8::from(vu.interlock_released);
            }

            self.stats.entries += 1;
            let ctx_ptr: *mut VuJitContext = &mut *self.ctx;
            // SAFETY: `enter_fn` and `ptr` are valid x86_64/SSE2 machine code in
            // `self.code`, and all pointers inside `ctx_ptr` remain uniquely
            // borrowed and valid until `enter_fn` returns synchronously.
            unsafe {
                (self.enter_fn)(ctx_ptr, ptr);
            }

            let end_at = self.ctx.cycles;
            let delta = end_at.saturating_sub(start_at);
            vu.at = end_at;
            vu.tpc = (self.ctx.tpc as u16) & self.code_mask;
            vu.acc = self.ctx.acc;
            vu.q = self.ctx.q;
            vu.i = self.ctx.i_reg;
            vu.clip_flags = self.ctx.clip_flags & 0x00FF_FFFF;
            // Drain 4-cycle JIT CLIP FIFO (oldest slot 3 down to newest slot 0):
            // commit entries due by `end_at` and return future entries to `vu.fmac`.
            let mut future_clips = [(0u8, 0u8); 4];
            let mut n_future_clips = 0usize;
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
                    future_clips[n_future_clips] = (rem, bits);
                    n_future_clips += 1;
                }
            }
            vu.interlock_released = self.ctx.interlock_released != 0;
            vu.vf[0] = [POS_ZERO, POS_ZERO, POS_ZERO, ONE];
            vu.vi[0] = 0;
            if self.ctx.branch_pending != 0 {
                vu.branch_pending = true;
                vu.branch_target = (self.ctx.br_target as u16) & self.code_mask;
            }

            // Sync FDIV pipeline completion state back to `vu.fdiv`.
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

            // Advance pending FMAC hazard/MAC-flag slots for elapsed JIT cycles.
            if delta >= 4 {
                for _ in 0..4 {
                    vu.fmac.tick(&mut vu.mac_flags, &mut 0u32, &mut vu.status_flags);
                }
            } else if delta > 0 {
                for _ in 0..delta {
                    vu.fmac.tick(&mut vu.mac_flags, &mut 0u32, &mut vu.status_flags);
                }
            }
            // Restore still-in-flight JIT CLIP updates into `vu.fmac.flags` (after ticking).
            for &(rem, bits) in future_clips.iter().take(n_future_clips) {
                if let Some(slot) = vu.fmac.flags.iter_mut().find(|e| e.cycles_left == 0) {
                    slot.cycles_left = rem;
                    slot.update_mac = false;
                    slot.mac = 0;
                    slot.update_clip = true;
                    slot.clip_bits = bits;
                }
            }

            // Advance active VU1 XGKICK streaming for the elapsed cycles.
            // On EXIT_XGKICK, `delta - 1` cycles elapsed before `kick()` and
            // 1 cycle elapses on the `XGKICK` cycle itself after `kick()`.
            let is_xgkick_exit = self.ctx.exit_reason == EXIT_XGKICK;
            let pre_kick_cycles = if is_xgkick_exit { delta.saturating_sub(1) } else { delta };
            if self.unit == Unit::Vu1 && vu.xgkick.active && pre_kick_cycles > 0 {
                if let Some(sink) = path1_sink.as_mut() {
                    let spent = vu.xgkick.stream_direct(&vu.data, pre_kick_cycles, &mut *sink);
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

            match self.ctx.exit_reason {
                EXIT_LIMIT => break,
                EXIT_UNCOMPILED => {
                    // Loop immediately compiles the target PC and re-enters JIT.
                }
                EXIT_XGKICK => {
                    if self.unit == Unit::Vu1 {
                        vu.xgkick.kick(self.ctx.xgkick_addr);
                        if vu.xgkick.active {
                            if let Some(sink) = path1_sink.as_mut() {
                                let spent = vu.xgkick.stream_direct(&vu.data, 1, &mut *sink);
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
                }
                EXIT_INTERP | EXIT_NEAR_LIMIT => {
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
                        if self.unit == Unit::Vu1
                            && vu.xgkick.out_len > 0
                            && let Some(sink) = path1_sink.as_mut()
                        {
                            let _ = vu.xgkick.stream_direct(&vu.data, 0, &mut *sink);
                        }
                        self.stats.interp_cycles += 1;
                    }
                }
                _ => break,
            }
        }
    }

    fn compile_block(&mut self, code: &[u8], start_tpc: u16) -> *const u8 {
        if self.code.used() + 32_768 > self.code.capacity() {
            self.invalidate_all();
        }

        let mask = self.code_mask;
        let is_vu1 = self.unit == Unit::Vu1;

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

            if ctrl.d || ctrl.t || (ctrl.m && !ctrl.e) || !can_inline_upper(upper) {
                stopped_interp = true;
                break;
            }
            if ctrl.e {
                // Inline E-bit pair + its delay-slot pair natively when both are inlineable.
                if count + 2 <= MAX_BLOCK_PAIRS
                    && !is_lower_branch(lower)
                    && can_inline_lower(lower)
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
                    if !ds_ctrl.e
                        && !ds_ctrl.d
                        && !ds_ctrl.t
                        && can_inline_upper(ds_u)
                        && !is_lower_branch(ds_l)
                        && can_inline_lower(ds_l)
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
            if is_vu1 && matches!(lower, LowerOp::XgKick { .. }) {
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
            if !can_inline_lower(lower) {
                stopped_interp = true;
                break;
            }
            pairs[count] = (pc, ctrl, upper, lower);
            count += 1;
            pc = pc.wrapping_add(8) & mask;
        }

        let slot = usize::from(start_tpc >> 3);
        if count == 0 {
            self.dispatch[slot] = self.exit_interp_trampoline;
            return self.exit_interp_trampoline;
        }

        self.asm.clear();
        let mut slow_exits: Vec<(Label, u16, i32)> = Vec::new();
        let mut stall_limit_exits: Vec<(Label, u16)> = Vec::new();

        let body_len = if ends_with_branch || ends_with_ebit {
            count - 2
        } else if ends_with_xgkick {
            count - 1
        } else {
            count
        };
        for (idx, &(cur_pc, ctrl, upper, lower)) in pairs.iter().enumerate().take(body_len) {
            emit_pair(
                &mut self.asm,
                upper,
                lower,
                cur_pc,
                idx as i32,
                self.data_qw_mask,
                is_vu1,
                &mut slow_exits,
                &mut stall_limit_exits,
            );
            if !is_vu1 && ctrl.m {
                self.asm.mov_mi8(Reg::Rbp, OFF_INTERLOCK_RELEASED, 1);
            }
        }

        if ends_with_ebit {
            let e_idx = body_len;
            let (e_pc, e_ctrl, e_upper, e_lower) = pairs[e_idx];
            let (ds_pc, ds_ctrl, ds_upper, ds_lower) = pairs[e_idx + 1];
            // Only complete E-bit + delay slot together if >= 2 cycles remain before `limit`.
            let lbl_need_interp = self.asm.new_label();
            slow_exits.push((lbl_need_interp, e_pc, e_idx as i32));
            self.asm.lea_mem(Reg::Rax, Reg::R13, (e_idx + 2) as i32);
            self.asm.cmp_rr64(Reg::Rax, Reg::R14);
            self.asm.jcc(Cc::A, lbl_need_interp);

            emit_pair(
                &mut self.asm,
                e_upper,
                e_lower,
                e_pc,
                e_idx as i32,
                self.data_qw_mask,
                is_vu1,
                &mut slow_exits,
                &mut stall_limit_exits,
            );
            if !is_vu1 && e_ctrl.m {
                self.asm.mov_mi8(Reg::Rbp, OFF_INTERLOCK_RELEASED, 1);
            }
            emit_pair(
                &mut self.asm,
                ds_upper,
                ds_lower,
                ds_pc,
                (e_idx + 1) as i32,
                self.data_qw_mask,
                is_vu1,
                &mut slow_exits,
                &mut stall_limit_exits,
            );
            if !is_vu1 && ds_ctrl.m {
                self.asm.mov_mi8(Reg::Rbp, OFF_INTERLOCK_RELEASED, 1);
            }
            let next_pc = ds_pc.wrapping_add(8) & mask;
            self.asm.add_ri64(Reg::R13, count as i32);
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(next_pc));
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_EBIT_DONE);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        } else if ends_with_xgkick {
            let x_idx = body_len;
            let (x_pc, _x_ctrl, x_upper, x_lower) = pairs[x_idx];
            let LowerOp::XgKick { is } = x_lower else { unreachable!() };
            emit_upper(&mut self.asm, x_upper, x_idx as i32, None, &mut slow_exits, x_pc);
            if is == 0 {
                self.asm.xor_rr32(Reg::Rax, Reg::Rax);
            } else {
                self.asm.movzx_rm16(Reg::Rax, Reg::R12, i32::from(is) * 2);
                self.asm.and_ri32(Reg::Rax, 0x03FF);
                self.asm.shl_ri32(Reg::Rax, 4);
            }
            self.asm.mov_mr16(Reg::Rbp, OFF_XGKICK_ADDR, Reg::Rax);
            let next_pc = x_pc.wrapping_add(8) & mask;
            self.asm.add_ri64(Reg::R13, count as i32);
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(next_pc));
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_XGKICK);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        } else if ends_with_branch {
            let br_idx = body_len;
            let (br_pc, br_ctrl, br_upper, br_lower) = pairs[br_idx];
            let (ds_pc, ds_ctrl, ds_upper, ds_lower) = pairs[br_idx + 1];

            // Execute the branch pair's upper op first (upper never modifies vi[]).
            emit_upper(&mut self.asm, br_upper, br_idx as i32, None, &mut slow_exits, br_pc);
            if !is_vu1 && br_ctrl.m {
                self.asm.mov_mi8(Reg::Rbp, OFF_INTERLOCK_RELEASED, 1);
            }
            // Evaluate branch condition and target into `ctx.br_target` (and link vi[]).
            emit_branch_target(&mut self.asm, br_lower, br_pc, mask);

            let ds_inlineable = !ds_ctrl.e
                && !ds_ctrl.d
                && !ds_ctrl.t
                && can_inline_upper(ds_upper)
                && !is_lower_branch(ds_lower)
                && can_inline_lower(ds_lower);

            if ds_inlineable {
                emit_pair(
                    &mut self.asm,
                    ds_upper,
                    ds_lower,
                    ds_pc,
                    (br_idx + 1) as i32,
                    self.data_qw_mask,
                    is_vu1,
                    &mut slow_exits,
                    &mut stall_limit_exits,
                );
                if !is_vu1 && ds_ctrl.m {
                    self.asm.mov_mi8(Reg::Rbp, OFF_INTERLOCK_RELEASED, 1);
                }
                self.asm.add_ri64(Reg::R13, count as i32);
                self.asm.mov_rm32(Reg::Rdi, Reg::Rbp, OFF_BR_TARGET);
                emit_chain_dispatch(&mut self.asm);
            } else {
                // Hand delay slot to interpreter with branch_pending = 1.
                self.asm.add_ri64(Reg::R13, (br_idx + 1) as i32);
                self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(ds_pc));
                self.asm.mov_mi8(Reg::Rbp, OFF_BRANCH_PENDING, 1);
                self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP);
                self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            }
        } else if stopped_interp {
            let next_pc = start_tpc.wrapping_add((count * 8) as u16) & mask;
            self.asm.add_ri64(Reg::R13, count as i32);
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(next_pc));
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        } else {
            let next_pc = start_tpc.wrapping_add((count * 8) as u16) & mask;
            self.asm.add_ri64(Reg::R13, count as i32);
            self.asm.mov_ri32(Reg::Rdi, u32::from(next_pc));
            emit_chain_dispatch(&mut self.asm);
        }

        // Cold slow exits.
        for (lbl, pc_at, cycles_done) in slow_exits {
            self.asm.bind(lbl);
            if cycles_done > 0 {
                self.asm.add_ri64(Reg::R13, cycles_done);
            }
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(pc_at));
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        }

        // Cold FDIV-stall-to-limit exits (fast-forward straight to `r14` without
        // dropping to `Vu::step_one_cycle`).
        for (lbl, pc_at) in stall_limit_exits {
            self.asm.bind(lbl);
            self.asm.mov_rr64(Reg::R13, Reg::R14);
            self.asm.mov_mi32(Reg::Rbp, OFF_TPC, u32::from(pc_at));
            self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        }

        self.code.align(16);
        let bytes = self.asm.finish();
        let Some(ptr) = self.code.push(bytes) else {
            self.invalidate_all();
            return self.exit_interp_trampoline;
        };
        self.dispatch[slot] = ptr;
        self.stats.blocks_compiled += 1;
        ptr
    }
}

fn emit_trampolines(
    code: &mut CodeMemory,
    asm: &mut Asm,
) -> Result<(EnterFn, *const u8, *const u8, *const u8), String> {
    // 1. Exit trampoline: save R13 -> ctx.cycles, restore host MXCSR & callee-saved regs, ret.
    asm.clear();
    asm.mov_mr64(Reg::Rbp, OFF_CYCLES, Reg::R13);
    asm.ldmxcsr(Reg::Rsp, 0);
    asm.add_ri64(Reg::Rsp, 8);
    asm.pop(Reg::R15);
    asm.pop(Reg::R14);
    asm.pop(Reg::R13);
    asm.pop(Reg::R12);
    asm.pop(Reg::Rbp);
    asm.pop(Reg::Rbx);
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

    // 4. Entry trampoline: RDI = ctx, RSI = block_ptr.
    // Pushes 6 callee-saved regs + 8-byte stack slot (aligned 16B) for saved host MXCSR.
    asm.clear();
    asm.push(Reg::Rbx);
    asm.push(Reg::Rbp);
    asm.push(Reg::R12);
    asm.push(Reg::R13);
    asm.push(Reg::R14);
    asm.push(Reg::R15);
    asm.sub_ri64(Reg::Rsp, 8);
    asm.stmxcsr(Reg::Rsp, 0);
    asm.mov_rr64(Reg::Rbp, Reg::Rdi);
    asm.ldmxcsr(Reg::Rbp, OFF_VU_MXCSR);
    asm.mov_rm64(Reg::Rbx, Reg::Rbp, OFF_VF_PTR);
    asm.mov_rm64(Reg::R12, Reg::Rbp, OFF_VI_PTR);
    asm.mov_rm64(Reg::R13, Reg::Rbp, OFF_CYCLES);
    asm.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
    asm.mov_rm64(Reg::R15, Reg::Rbp, OFF_DATA_PTR);
    asm.jmp_reg(Reg::Rsi);
    code.align(16);
    let enter_ptr = code.push(asm.finish()).ok_or("failed to allocate vu enter trampoline")?;

    // SAFETY: `enter_ptr` points to the System V AMD64 entry trampoline just
    // emitted into W^X executable memory in `code`.
    let enter_fn: EnterFn = unsafe { core::mem::transmute(enter_ptr) };
    Ok((enter_fn, exit_ptr, uncompiled_ptr, interp_ptr))
}

/// Direct O(1) block-to-block dispatch for `EDI = next_tpc` (8-byte aligned!).
fn emit_chain_dispatch(a: &mut Asm) {
    let lbl_limit = a.new_label();
    a.cmp_rr64(Reg::R13, Reg::R14);
    a.jcc(Cc::Ae, lbl_limit);
    a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_DISPATCH_PTR);
    // `EDI` is already `slot * 8`, which is the exact byte offset into `[*const u8]`.
    a.jmp_sib(Reg::Rax, Reg::Rdi, 0, 0);

    a.bind(lbl_limit);
    a.mov_mr32(Reg::Rbp, OFF_TPC, Reg::Rdi);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
    a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
}

#[inline]
const fn can_inline_upper(op: UpperOp) -> bool {
    // All VU upper instructions are inlineable in native SSE2!
    let _ = op;
    true
}

#[inline]
const fn is_lower_branch(op: LowerOp) -> bool {
    matches!(
        op,
        LowerOp::Branch { .. }
            | LowerOp::BranchAndLink { .. }
            | LowerOp::Ibeq { .. }
            | LowerOp::Ibne { .. }
            | LowerOp::Ibltz { .. }
            | LowerOp::Ibgtz { .. }
            | LowerOp::Iblez { .. }
            | LowerOp::Ibgez { .. }
            | LowerOp::Jr { .. }
            | LowerOp::Jalr { .. }
    )
}

#[inline]
const fn can_inline_lower(op: LowerOp) -> bool {
    matches!(
        op,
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
            | LowerOp::Xitop { .. }
            | LowerOp::Xtop { .. }
    )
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

/// Emits masked write of `src_xmm` to `[base + disp]` using `Xmm2`/`Xmm3` as scratch.
fn emit_masked_store_vec(a: &mut Asm, base: Reg, disp: i32, dest: FieldMask, src_xmm: Xmm) {
    let m = dest.0 & 0x0F;
    if m == 0 {
        return;
    }
    if m == 0x0F {
        a.movups_mx(base, disp, src_xmm);
        return;
    }
    a.movups_xm(Xmm::Xmm2, Reg::Rbp, OFF_LANE_MASKS + i32::from(m) * 16);
    a.andps_xx(src_xmm, Xmm::Xmm2);
    a.movups_xm(Xmm::Xmm3, base, disp);
    a.andnps_xx(Xmm::Xmm2, Xmm::Xmm3);
    a.orps_xx(src_xmm, Xmm::Xmm2);
    a.movups_mx(base, disp, src_xmm);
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
    a.movups_xm(Xmm::Xmm2, Reg::Rbp, OFF_LANE_MASKS + i32::from(m) * 16);
    a.andps_xx(src_xmm, Xmm::Xmm2);
    a.movups_xm_sib(Xmm::Xmm3, base, index, 0, disp);
    a.andnps_xx(Xmm::Xmm2, Xmm::Xmm3);
    a.orps_xx(src_xmm, Xmm::Xmm2);
    a.movups_mx_sib(base, index, 0, disp, src_xmm);
}

/// Commits `pending_q -> q` if `fdiv_ready_at <= r13 + cycle_idx`.
fn emit_fdiv_check_commit(a: &mut Asm, cycle_idx: i32) {
    let lbl_done = a.new_label();
    a.lea_mem(Reg::Rax, Reg::R13, cycle_idx);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_FDIV_READY_AT);
    a.cmp_rr64(Reg::Rax, Reg::Rdx);
    a.jcc(Cc::B, lbl_done);
    a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_PENDING_Q);
    a.mov_mr32(Reg::Rbp, OFF_Q, Reg::Rcx);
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

/// Emits one upper + lower instruction pair preserving exact simultaneous read semantics.
#[allow(clippy::too_many_arguments)]
fn emit_pair(
    a: &mut Asm,
    upper: UpperOp,
    lower: LowerOp,
    cur_pc: u16,
    cycle_idx: i32,
    data_qw_mask: u32,
    is_vu1: bool,
    slow_exits: &mut Vec<(Label, u16, i32)>,
    stall_limit_exits: &mut Vec<(Label, u16)>,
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
            matches!(lower, LowerOp::WaitQ),
            stall_limit_exits,
        );
    }
    let saved_vf = upper_dest_vf(upper).filter(|&u_fd| lower_reads_vf(lower, u_fd));
    if let Some(u_fd) = saved_vf {
        a.movups_xm(Xmm::Xmm6, Reg::Rbx, vf_off(u_fd));
        a.movups_mx(Reg::Rbp, OFF_SNAP_VF, Xmm::Xmm6);
    }
    emit_upper(a, upper, cycle_idx, saved_vf, slow_exits, cur_pc);
    emit_lower(a, lower, cur_pc, cycle_idx, saved_vf, data_qw_mask, is_vu1, slow_exits);
}

/// Loads `vf[reg]` into `dst`, using `OFF_SNAP_VF` if `saved_vf == Some(reg)`.
fn emit_load_vf(a: &mut Asm, dst: Xmm, reg: u8, saved_vf: Option<u8>) {
    let r = reg & 0x1F;
    if saved_vf == Some(r) {
        a.movups_xm(dst, Reg::Rbp, OFF_SNAP_VF);
    } else {
        a.movups_xm(dst, Reg::Rbx, vf_off(r));
    }
}

/// Loads scalar lane `lane` of `vf[reg]` into `dst` (low 32 bits).
fn emit_load_vf_lane_ss(a: &mut Asm, dst: Xmm, reg: u8, lane: usize, saved_vf: Option<u8>) {
    let r = reg & 0x1F;
    if saved_vf == Some(r) {
        a.movss_xm(dst, Reg::Rbp, OFF_SNAP_VF + (lane as i32) * 4);
    } else {
        a.movss_xm(dst, Reg::Rbx, vf_off(r) + (lane as i32) * 4);
    }
}

fn emit_upper(
    a: &mut Asm,
    op: UpperOp,
    cycle_idx: i32,
    _saved_vf: Option<u8>,
    _slow_exits: &mut Vec<(Label, u16, i32)>,
    _cur_pc: u16,
) {
    // Helper to load the second operand into Xmm1 (vector, broadcast, I, or Q).
    enum Rhs {
        Vec(u8),
        Bc(u8, Bc),
        ImmI,
        RegQ,
    }
    let load_rhs = |a: &mut Asm, rhs: Rhs, cycle_idx: i32| match rhs {
        Rhs::Vec(ft) => a.movups_xm(Xmm::Xmm1, Reg::Rbx, vf_off(ft)),
        Rhs::Bc(ft, bc) => {
            a.movups_xm(Xmm::Xmm1, Reg::Rbx, vf_off(ft));
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, bc_shuf(bc));
        }
        Rhs::ImmI => {
            a.movss_xm(Xmm::Xmm1, Reg::Rbp, OFF_I_REG);
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0x00);
        }
        Rhs::RegQ => {
            emit_fdiv_check_commit(a, cycle_idx);
            a.movss_xm(Xmm::Xmm1, Reg::Rbp, OFF_Q);
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0x00);
        }
    };

    let write_vf_or_acc = |a: &mut Asm, dest: FieldMask, fd: Option<u8>, src: Xmm| {
        if let Some(reg) = fd {
            let r = reg & 0x1F;
            if r != 0 {
                emit_masked_store_vec(a, Reg::Rbx, vf_off(r), dest, src);
            }
        } else {
            emit_masked_store_vec(a, Reg::Rbp, OFF_ACC, dest, src);
        }
    };

    match op {
        UpperOp::Nop => {}
        UpperOp::Add { dest, fd, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::AddBc { dest, fd, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::AddI { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::AddQ { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::RegQ, cycle_idx);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::Adda { dest, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::AddaBc { dest, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::AddaI { dest, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::AddaQ { dest, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::RegQ, cycle_idx);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::Sub { dest, fd, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::SubBc { dest, fd, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::SubI { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::SubQ { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::RegQ, cycle_idx);
            a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::Suba { dest, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::SubaBc { dest, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::SubaI { dest, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::SubaQ { dest, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::RegQ, cycle_idx);
            a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::Mul { dest, fd, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::MulBc { dest, fd, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::MulI { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::MulQ { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::RegQ, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::Mula { dest, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::MulaBc { dest, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::MulaI { dest, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::MulaQ { dest, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::RegQ, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::Madd { dest, fd, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::MaddBc { dest, fd, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::MaddI { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::MaddQ { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::RegQ, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::Madda { dest, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::MaddaBc { dest, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::MaddaI { dest, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::MaddaQ { dest, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::RegQ, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, None, Xmm::Xmm0);
        }
        UpperOp::Msub { dest, fd, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.subps_xx(Xmm::Xmm1, Xmm::Xmm0);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm1);
        }
        UpperOp::MsubBc { dest, fd, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.subps_xx(Xmm::Xmm1, Xmm::Xmm0);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm1);
        }
        UpperOp::MsubI { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.subps_xx(Xmm::Xmm1, Xmm::Xmm0);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm1);
        }
        UpperOp::MsubQ { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::RegQ, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.subps_xx(Xmm::Xmm1, Xmm::Xmm0);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm1);
        }
        UpperOp::Msuba { dest, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.subps_xx(Xmm::Xmm1, Xmm::Xmm0);
            write_vf_or_acc(a, dest, None, Xmm::Xmm1);
        }
        UpperOp::MsubaBc { dest, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.subps_xx(Xmm::Xmm1, Xmm::Xmm0);
            write_vf_or_acc(a, dest, None, Xmm::Xmm1);
        }
        UpperOp::MsubaI { dest, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.subps_xx(Xmm::Xmm1, Xmm::Xmm0);
            write_vf_or_acc(a, dest, None, Xmm::Xmm1);
        }
        UpperOp::MsubaQ { dest, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::RegQ, cycle_idx);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.subps_xx(Xmm::Xmm1, Xmm::Xmm0);
            write_vf_or_acc(a, dest, None, Xmm::Xmm1);
        }
        UpperOp::Opmula { fs, ft } => {
            // a = [s.y, s.z, s.x, ?] (0xC9), b = [t.z, t.x, t.y, ?] (0xD2)
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xC9);
            a.movups_xm(Xmm::Xmm1, Reg::Rbx, vf_off(ft));
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0xD2);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, FieldMask::XYZ, None, Xmm::Xmm0);
        }
        UpperOp::Opmsub { fd, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xC9);
            a.movups_xm(Xmm::Xmm1, Reg::Rbx, vf_off(ft));
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0xD2);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ACC);
            a.subps_xx(Xmm::Xmm1, Xmm::Xmm0);
            write_vf_or_acc(a, FieldMask::XYZ, Some(fd), Xmm::Xmm1);
        }
        UpperOp::Max { dest, fd, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.maxps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::MaxBc { dest, fd, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.maxps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::MaxI { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.maxps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::Mini { dest, fd, fs, ft } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Vec(ft), cycle_idx);
            a.minps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::MiniBc { dest, fd, fs, ft, bc } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::Bc(ft, bc), cycle_idx);
            a.minps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::MiniI { dest, fd, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            load_rhs(a, Rhs::ImmI, cycle_idx);
            a.minps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(fd), Xmm::Xmm0);
        }
        UpperOp::Abs { dest, ft, fs } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ABS_MASK);
            a.andps_xx(Xmm::Xmm0, Xmm::Xmm1);
            write_vf_or_acc(a, dest, Some(ft), Xmm::Xmm0);
        }
        UpperOp::Itof { dest, ft, fs, frac_bits } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
            a.cvtdq2ps_xx(Xmm::Xmm0, Xmm::Xmm0);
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
            write_vf_or_acc(a, dest, Some(ft), Xmm::Xmm0);
        }
        UpperOp::Ftoi { dest, ft, fs, frac_bits } => {
            a.movups_xm(Xmm::Xmm0, Reg::Rbx, vf_off(fs));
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
            write_vf_or_acc(a, dest, Some(ft), Xmm::Xmm0);
        }
        UpperOp::Clip { fs, ft } => {
            // Exact PS2 6-bit CLIP flags using sign-magnitude integer comparisons
            // (matches PS2's non-IEEE `0x7FFF_FFFF`/`0xFFFF_FFFF` finite max floats
            // and denormal-to-zero semantics with zero NaN miscompares):
            //   +k: sign(v)==0 && |v| > |w|   (bits 0, 2, 4)
            //   -k: sign(v)==1 && |v| > |w|   (bits 1, 3, 5)
            // Load |w| into Rdx, flushing denormals (exp == 0) to 0.
            a.mov_rm32(Reg::Rdx, Reg::Rbx, vf_off(ft) + 12);
            a.and_ri32(Reg::Rdx, 0x7FFF_FFFF);
            let lbl_w_ok = a.new_label();
            a.test_ri32(Reg::Rdx, 0x7F80_0000);
            a.jcc(Cc::Ne, lbl_w_ok);
            a.xor_rr32(Reg::Rdx, Reg::Rdx);
            a.bind(lbl_w_ok);

            a.xor_rr32(Reg::Rcx, Reg::Rcx);
            for lane in 0..3i32 {
                let lbl_next = a.new_label();
                let lbl_neg = a.new_label();
                a.mov_rm32(Reg::Rax, Reg::Rbx, vf_off(fs) + lane * 4);
                a.mov_rr32(Reg::Rsi, Reg::Rax);
                a.and_ri32(Reg::Rsi, 0x7FFF_FFFF);
                // Denormal/zero v (exp == 0) can never exceed |w| >= 0.
                a.test_ri32(Reg::Rsi, 0x7F80_0000);
                a.jcc(Cc::E, lbl_next);
                // Both Rsi and Rdx are in 0..=0x7FFF_FFFF, so signed/unsigned order matches.
                a.cmp_rr32(Reg::Rsi, Reg::Rdx);
                a.jcc(Cc::Le, lbl_next);
                a.test_ri32(Reg::Rax, 0x8000_0000);
                a.jcc(Cc::Ne, lbl_neg);
                a.or_ri32(Reg::Rcx, 1u32 << (lane * 2));
                a.jmp(lbl_next);
                a.bind(lbl_neg);
                a.or_ri32(Reg::Rcx, 1u32 << (lane * 2 + 1));
                a.bind(lbl_next);
            }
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
    _slow_exits: &mut Vec<(Label, u16, i32)>,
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
            // Load raw bits to guard zero denominator cleanly without IEEE Inf/NaN.
            let s_r = fs & 0x1F;
            let t_r = ft & 0x1F;
            if saved_vf == Some(s_r) {
                a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_SNAP_VF + (fsf.index() as i32) * 4);
            } else {
                a.mov_rm32(Reg::Rax, Reg::Rbx, vf_off(s_r) + (fsf.index() as i32) * 4);
            }
            if saved_vf == Some(t_r) {
                a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_SNAP_VF + (ftf.index() as i32) * 4);
            } else {
                a.mov_rm32(Reg::Rdx, Reg::Rbx, vf_off(t_r) + (ftf.index() as i32) * 4);
            }
            let lbl_div_norm = a.new_label();
            let lbl_div_done = a.new_label();
            a.test_ri32(Reg::Rdx, 0x7F80_0000);
            a.jcc(Cc::Ne, lbl_div_norm);
            // Denominator is 0: result = ((a ^ b) & 0x8000_0000) | 0x7FFF_FFFF
            a.xor_rr32(Reg::Rax, Reg::Rdx);
            a.and_ri32(Reg::Rax, 0x8000_0000);
            a.or_ri32(Reg::Rax, 0x7FFF_FFFF);
            a.mov_mr32(Reg::Rbp, OFF_PENDING_Q, Reg::Rax);
            a.jmp(lbl_div_done);

            a.bind(lbl_div_norm);
            emit_load_vf_lane_ss(a, Xmm::Xmm0, fs, fsf.index(), saved_vf);
            emit_load_vf_lane_ss(a, Xmm::Xmm1, ft, ftf.index(), saved_vf);
            a.divss_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movss_mx(Reg::Rbp, OFF_PENDING_Q, Xmm::Xmm0);

            a.bind(lbl_div_done);
            a.lea_mem(Reg::Rax, Reg::R13, cycle_idx + 7);
            a.mov_mr64(Reg::Rbp, OFF_FDIV_READY_AT, Reg::Rax);
        }
        LowerOp::Sqrt { ft, ftf } => {
            emit_load_vf_lane_ss(a, Xmm::Xmm0, ft, ftf.index(), saved_vf);
            a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ABS_MASK);
            a.andps_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.sqrtss_xx(Xmm::Xmm0, Xmm::Xmm0);
            a.movss_mx(Reg::Rbp, OFF_PENDING_Q, Xmm::Xmm0);
            a.lea_mem(Reg::Rax, Reg::R13, cycle_idx + 7);
            a.mov_mr64(Reg::Rbp, OFF_FDIV_READY_AT, Reg::Rax);
        }
        LowerOp::Rsqrt { fs, fsf, ft, ftf } => {
            let s_r = fs & 0x1F;
            let t_r = ft & 0x1F;
            if saved_vf == Some(s_r) {
                a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_SNAP_VF + (fsf.index() as i32) * 4);
            } else {
                a.mov_rm32(Reg::Rax, Reg::Rbx, vf_off(s_r) + (fsf.index() as i32) * 4);
            }
            if saved_vf == Some(t_r) {
                a.mov_rm32(Reg::Rdx, Reg::Rbp, OFF_SNAP_VF + (ftf.index() as i32) * 4);
            } else {
                a.mov_rm32(Reg::Rdx, Reg::Rbx, vf_off(t_r) + (ftf.index() as i32) * 4);
            }
            let lbl_norm = a.new_label();
            let lbl_done = a.new_label();
            a.test_ri32(Reg::Rdx, 0x7F80_0000);
            a.jcc(Cc::Ne, lbl_norm);
            a.and_ri32(Reg::Rax, 0x8000_0000);
            a.or_ri32(Reg::Rax, 0x7FFF_FFFF);
            a.mov_mr32(Reg::Rbp, OFF_PENDING_Q, Reg::Rax);
            a.jmp(lbl_done);

            a.bind(lbl_norm);
            emit_load_vf_lane_ss(a, Xmm::Xmm0, fs, fsf.index(), saved_vf);
            emit_load_vf_lane_ss(a, Xmm::Xmm1, ft, ftf.index(), saved_vf);
            a.movups_xm(Xmm::Xmm2, Reg::Rbp, OFF_ABS_MASK);
            a.andps_xx(Xmm::Xmm1, Xmm::Xmm2);
            a.sqrtss_xx(Xmm::Xmm1, Xmm::Xmm1);
            a.divss_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movss_mx(Reg::Rbp, OFF_PENDING_Q, Xmm::Xmm0);

            a.bind(lbl_done);
            a.lea_mem(Reg::Rax, Reg::R13, cycle_idx + 13);
            a.mov_mr64(Reg::Rbp, OFF_FDIV_READY_AT, Reg::Rax);
        }
        LowerOp::Iadd { id, is, it } => {
            if (id & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
                a.movzx_rm16(Reg::Rdx, Reg::R12, vi_off(it));
                a.add_rr32(Reg::Rax, Reg::Rdx);
                a.mov_mr16(Reg::R12, vi_off(id), Reg::Rax);
            }
        }
        LowerOp::Isub { id, is, it } => {
            if (id & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
                a.movzx_rm16(Reg::Rdx, Reg::R12, vi_off(it));
                a.sub_rr32(Reg::Rax, Reg::Rdx);
                a.mov_mr16(Reg::R12, vi_off(id), Reg::Rax);
            }
        }
        LowerOp::Iaddi { it, is, imm } => {
            if (it & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
                if imm != 0 {
                    a.add_ri32(Reg::Rax, i32::from(imm));
                }
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rax);
            }
        }
        LowerOp::Iaddiu { it, is, imm } => {
            if (it & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
                let v = i32::from(imm & 0x7FFF);
                if v != 0 {
                    a.add_ri32(Reg::Rax, v);
                }
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rax);
            }
        }
        LowerOp::Isubiu { it, is, imm } => {
            if (it & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
                let v = i32::from(imm & 0x7FFF);
                if v != 0 {
                    a.sub_ri32(Reg::Rax, v);
                }
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rax);
            }
        }
        LowerOp::Iand { id, is, it } => {
            if (id & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
                a.movzx_rm16(Reg::Rdx, Reg::R12, vi_off(it));
                a.and_rr32(Reg::Rax, Reg::Rdx);
                a.mov_mr16(Reg::R12, vi_off(id), Reg::Rax);
            }
        }
        LowerOp::Ior { id, is, it } => {
            if (id & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
                a.movzx_rm16(Reg::Rdx, Reg::R12, vi_off(it));
                a.or_rr32(Reg::Rax, Reg::Rdx);
                a.mov_mr16(Reg::R12, vi_off(id), Reg::Rax);
            }
        }
        LowerOp::Move { dest, ft, fs } => {
            if (ft & 0x1F) != 0 {
                emit_load_vf(a, Xmm::Xmm0, fs, saved_vf);
                emit_masked_store_vec(a, Reg::Rbx, vf_off(ft), dest, Xmm::Xmm0);
            }
        }
        LowerOp::Mr32 { dest, ft, fs } => {
            if (ft & 0x1F) != 0 {
                emit_load_vf(a, Xmm::Xmm0, fs, saved_vf);
                a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0x39); // [y, z, w, x]
                emit_masked_store_vec(a, Reg::Rbx, vf_off(ft), dest, Xmm::Xmm0);
            }
        }
        LowerOp::Lq { dest, ft, is, offset } => {
            if (ft & 0x1F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
                if offset != 0 {
                    a.add_ri32(Reg::Rax, i32::from(offset));
                }
                a.and_ri32(Reg::Rax, data_qw_mask);
                a.shl_ri32(Reg::Rax, 4);
                a.movups_xm_sib(Xmm::Xmm0, Reg::R15, Reg::Rax, 0, 0);
                emit_masked_store_vec(a, Reg::Rbx, vf_off(ft), dest, Xmm::Xmm0);
            }
        }
        LowerOp::Sq { dest, fs, it, offset } => {
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(it));
            if offset != 0 {
                a.add_ri32(Reg::Rax, i32::from(offset));
            }
            a.and_ri32(Reg::Rax, data_qw_mask);
            a.shl_ri32(Reg::Rax, 4);
            emit_load_vf(a, Xmm::Xmm0, fs, saved_vf);
            emit_masked_store_sib(a, Reg::R15, Reg::Rax, 0, dest, Xmm::Xmm0);
        }
        LowerOp::Lqi { dest, ft, is } => {
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
            if (is & 0x0F) != 0 {
                a.mov_rr32(Reg::Rdx, Reg::Rax);
                a.add_ri32(Reg::Rdx, 1);
                a.mov_mr16(Reg::R12, vi_off(is), Reg::Rdx);
            }
            if (ft & 0x1F) != 0 {
                a.and_ri32(Reg::Rax, data_qw_mask);
                a.shl_ri32(Reg::Rax, 4);
                a.movups_xm_sib(Xmm::Xmm0, Reg::R15, Reg::Rax, 0, 0);
                emit_masked_store_vec(a, Reg::Rbx, vf_off(ft), dest, Xmm::Xmm0);
            }
        }
        LowerOp::Sqi { dest, fs, it } => {
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(it));
            if (it & 0x0F) != 0 {
                a.mov_rr32(Reg::Rdx, Reg::Rax);
                a.add_ri32(Reg::Rdx, 1);
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rdx);
            }
            a.and_ri32(Reg::Rax, data_qw_mask);
            a.shl_ri32(Reg::Rax, 4);
            emit_load_vf(a, Xmm::Xmm0, fs, saved_vf);
            emit_masked_store_sib(a, Reg::R15, Reg::Rax, 0, dest, Xmm::Xmm0);
        }
        LowerOp::Lqd { dest, ft, is } => {
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
            a.sub_ri32(Reg::Rax, 1);
            if (is & 0x0F) != 0 {
                a.mov_mr16(Reg::R12, vi_off(is), Reg::Rax);
            }
            if (ft & 0x1F) != 0 {
                a.and_ri32(Reg::Rax, data_qw_mask);
                a.shl_ri32(Reg::Rax, 4);
                a.movups_xm_sib(Xmm::Xmm0, Reg::R15, Reg::Rax, 0, 0);
                emit_masked_store_vec(a, Reg::Rbx, vf_off(ft), dest, Xmm::Xmm0);
            }
        }
        LowerOp::Sqd { dest, fs, it } => {
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(it));
            a.sub_ri32(Reg::Rax, 1);
            if (it & 0x0F) != 0 {
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rax);
            }
            a.and_ri32(Reg::Rax, data_qw_mask);
            a.shl_ri32(Reg::Rax, 4);
            emit_load_vf(a, Xmm::Xmm0, fs, saved_vf);
            emit_masked_store_sib(a, Reg::R15, Reg::Rax, 0, dest, Xmm::Xmm0);
        }
        LowerOp::Mtir { it, fs, fsf } => {
            if (it & 0x0F) != 0 {
                let r = fs & 0x1F;
                if saved_vf == Some(r) {
                    a.movzx_rm16(Reg::Rax, Reg::Rbp, OFF_SNAP_VF + (fsf.index() as i32) * 4);
                } else {
                    a.movzx_rm16(Reg::Rax, Reg::Rbx, vf_off(r) + (fsf.index() as i32) * 4);
                }
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rax);
            }
        }
        LowerOp::Mfir { dest, ft, is } => {
            if (ft & 0x1F) != 0 {
                a.movsx_rm16_32(Reg::Rax, Reg::R12, vi_off(is));
                a.movd_xr32(Xmm::Xmm0, Reg::Rax);
                a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0x00);
                emit_masked_store_vec(a, Reg::Rbx, vf_off(ft), dest, Xmm::Xmm0);
            }
        }
        LowerOp::Ilw { dest, it, is, offset } => {
            if (it & 0x0F) != 0 {
                let lane = first_mask_lane(dest);
                a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
                if offset != 0 {
                    a.add_ri32(Reg::Rax, i32::from(offset));
                }
                a.and_ri32(Reg::Rax, data_qw_mask);
                a.shl_ri32(Reg::Rax, 4);
                a.movzx_rm16_sib(Reg::Rdx, Reg::R15, Reg::Rax, 0, (lane as i32) * 4);
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rdx);
            }
        }
        LowerOp::Ilwr { dest, it, is } => {
            if (it & 0x0F) != 0 {
                let lane = first_mask_lane(dest);
                a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
                a.and_ri32(Reg::Rax, data_qw_mask);
                a.shl_ri32(Reg::Rax, 4);
                a.movzx_rm16_sib(Reg::Rdx, Reg::R15, Reg::Rax, 0, (lane as i32) * 4);
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rdx);
            }
        }
        LowerOp::Isw { dest, it, is, offset } => {
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
            if offset != 0 {
                a.add_ri32(Reg::Rax, i32::from(offset));
            }
            a.and_ri32(Reg::Rax, data_qw_mask);
            a.shl_ri32(Reg::Rax, 4);
            a.movzx_rm16(Reg::Rdx, Reg::R12, vi_off(it));
            for lane in 0..4 {
                if dest.lane(lane) {
                    a.mov_mr32_sib(Reg::R15, Reg::Rax, 0, (lane as i32) * 4, Reg::Rdx);
                }
            }
        }
        LowerOp::Iswr { dest, it, is } => {
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
            a.and_ri32(Reg::Rax, data_qw_mask);
            a.shl_ri32(Reg::Rax, 4);
            a.movzx_rm16(Reg::Rdx, Reg::R12, vi_off(it));
            for lane in 0..4 {
                if dest.lane(lane) {
                    a.mov_mr32_sib(Reg::R15, Reg::Rax, 0, (lane as i32) * 4, Reg::Rdx);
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
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rax);
            }
        }
        LowerOp::Fcand { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_FLAGS);
            a.test_ri32(Reg::Rax, imm24 & 0x00FF_FFFF);
            a.setcc(Cc::Ne, Reg::Rax);
            a.movzx_rr8_32(Reg::Rax, Reg::Rax);
            a.mov_mr16(Reg::R12, vi_off(1), Reg::Rax);
        }
        LowerOp::Fcor { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_FLAGS);
            a.or_ri32(Reg::Rax, imm24 & 0x00FF_FFFF);
            a.and_ri32(Reg::Rax, 0x00FF_FFFF);
            a.cmp_ri32(Reg::Rax, 0x00FF_FFFF);
            a.setcc(Cc::E, Reg::Rax);
            a.movzx_rr8_32(Reg::Rax, Reg::Rax);
            a.mov_mr16(Reg::R12, vi_off(1), Reg::Rax);
        }
        LowerOp::Fceq { imm24 } => {
            emit_commit_clip(a, cycle_idx);
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_CLIP_FLAGS);
            a.and_ri32(Reg::Rax, 0x00FF_FFFF);
            a.cmp_ri32(Reg::Rax, (imm24 & 0x00FF_FFFF) as i32);
            a.setcc(Cc::E, Reg::Rax);
            a.movzx_rr8_32(Reg::Rax, Reg::Rax);
            a.mov_mr16(Reg::R12, vi_off(1), Reg::Rax);
        }
        LowerOp::Xitop { it } => {
            if (it & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::Rbp, OFF_VIF_ITOP);
                a.and_ri32(Reg::Rax, 0x03FF);
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rax);
            }
        }
        LowerOp::Xtop { it } => {
            if is_vu1 && (it & 0x0F) != 0 {
                a.movzx_rm16(Reg::Rax, Reg::Rbp, OFF_VIF_TOP);
                a.and_ri32(Reg::Rax, 0x03FF);
                a.mov_mr16(Reg::R12, vi_off(it), Reg::Rax);
            }
        }
        _ => unreachable!("non-inlineable lower op"),
    }
}

/// Guards starting a new FDIV op (`DIV`/`SQRT`/`RSQRT`): commits any completed
/// FDIV or exits to interpreter if a previous FDIV is still in flight.
fn emit_fdiv_pair_guard(
    a: &mut Asm,
    cur_pc: u16,
    cycle_idx: i32,
    clear_ready_at: bool,
    stall_limit_exits: &mut Vec<(Label, u16)>,
) {
    let lbl_ok = a.new_label();
    let lbl_commit = a.new_label();
    let lbl_stall_limit = a.new_label();
    stall_limit_exits.push((lbl_stall_limit, cur_pc));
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
    // Fast-forward `r13 = rdx - cycle_idx` so `r13 + cycle_idx == fdiv_ready_at`.
    a.mov_rr64(Reg::R13, Reg::Rdx);
    if cycle_idx != 0 {
        a.sub_ri64(Reg::R13, cycle_idx);
    }
    a.bind(lbl_commit);
    a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_PENDING_Q);
    a.mov_mr32(Reg::Rbp, OFF_Q, Reg::Rcx);
    if clear_ready_at {
        a.mov_mi32(Reg::Rbp, OFF_FDIV_READY_AT, u32::MAX);
        a.mov_mi32(Reg::Rbp, OFF_FDIV_READY_AT + 4, u32::MAX);
    }
    a.bind(lbl_ok);
}

fn emit_branch_target(a: &mut Asm, br: LowerOp, br_pc: u16, code_mask: u16) {
    let pc_after = br_pc.wrapping_add(8) & code_mask;
    let fallthrough = pc_after.wrapping_add(8) & code_mask;
    let rel_target = |offset: i16| -> u32 {
        u32::from(pc_after.wrapping_add(offset.wrapping_mul(8) as u16) & code_mask)
    };

    match br {
        LowerOp::Branch { offset } => {
            a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, rel_target(offset));
        }
        LowerOp::BranchAndLink { it, offset } => {
            if (it & 0x0F) != 0 {
                let link = fallthrough >> 3;
                a.mov_mi16(Reg::R12, vi_off(it), link);
            }
            a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, rel_target(offset));
        }
        LowerOp::Ibeq { is, it, offset } => {
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
            a.movzx_rm16(Reg::Rdx, Reg::R12, vi_off(it));
            a.cmp_rr32(Reg::Rax, Reg::Rdx);
            a.mov_ri32(Reg::Rax, u32::from(fallthrough));
            a.mov_ri32(Reg::Rdx, rel_target(offset));
            a.cmovcc32(Cc::E, Reg::Rax, Reg::Rdx);
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
        }
        LowerOp::Ibne { is, it, offset } => {
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
            a.movzx_rm16(Reg::Rdx, Reg::R12, vi_off(it));
            a.cmp_rr32(Reg::Rax, Reg::Rdx);
            a.mov_ri32(Reg::Rax, u32::from(fallthrough));
            a.mov_ri32(Reg::Rdx, rel_target(offset));
            a.cmovcc32(Cc::Ne, Reg::Rax, Reg::Rdx);
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
        }
        LowerOp::Ibltz { is, offset } => {
            a.movsx_rm16_32(Reg::Rax, Reg::R12, vi_off(is));
            a.cmp_ri32(Reg::Rax, 0);
            a.mov_ri32(Reg::Rax, u32::from(fallthrough));
            a.mov_ri32(Reg::Rdx, rel_target(offset));
            a.cmovcc32(Cc::L, Reg::Rax, Reg::Rdx);
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
        }
        LowerOp::Ibgtz { is, offset } => {
            a.movsx_rm16_32(Reg::Rax, Reg::R12, vi_off(is));
            a.cmp_ri32(Reg::Rax, 0);
            a.mov_ri32(Reg::Rax, u32::from(fallthrough));
            a.mov_ri32(Reg::Rdx, rel_target(offset));
            a.cmovcc32(Cc::G, Reg::Rax, Reg::Rdx);
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
        }
        LowerOp::Iblez { is, offset } => {
            a.movsx_rm16_32(Reg::Rax, Reg::R12, vi_off(is));
            a.cmp_ri32(Reg::Rax, 0);
            a.mov_ri32(Reg::Rax, u32::from(fallthrough));
            a.mov_ri32(Reg::Rdx, rel_target(offset));
            a.cmovcc32(Cc::Le, Reg::Rax, Reg::Rdx);
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
        }
        LowerOp::Ibgez { is, offset } => {
            a.movsx_rm16_32(Reg::Rax, Reg::R12, vi_off(is));
            a.cmp_ri32(Reg::Rax, 0);
            a.mov_ri32(Reg::Rax, u32::from(fallthrough));
            a.mov_ri32(Reg::Rdx, rel_target(offset));
            a.cmovcc32(Cc::Ge, Reg::Rax, Reg::Rdx);
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
        }
        LowerOp::Jr { is } => {
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
            a.shl_ri32(Reg::Rax, 3);
            a.and_ri32(Reg::Rax, u32::from(code_mask));
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
        }
        LowerOp::Jalr { it, is } => {
            // Read `is` BEFORE writing `it` in case `it == is`.
            a.movzx_rm16(Reg::Rax, Reg::R12, vi_off(is));
            a.shl_ri32(Reg::Rax, 3);
            a.and_ri32(Reg::Rax, u32::from(code_mask));
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
            if (it & 0x0F) != 0 {
                let link = fallthrough >> 3;
                a.mov_mi16(Reg::R12, vi_off(it), link);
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
}
