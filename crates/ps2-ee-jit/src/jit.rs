//! Native x86_64 dynamic recompiler for the PlayStation 2 Emotion Engine
//! (R5900).
//!
//! All `unsafe` code in `ps2-ee-jit` is isolated in this module:
//! - Entering compiled x86_64 machine code stored in `forge_jit_memory::CodeMemory`.
//! - Passing raw pointers to `Ee::gpr`, EE main RAM, EE scratchpad, and the
//!   dispatch table that stay valid for the synchronous duration of one
//!   [`EeJit::run_slice`] call.
#![allow(unsafe_code)]

use core::mem::offset_of;
use std::collections::HashMap;

use crate::bases::{self, Group, Region};
use forge_jit_memory::CodeMemory;
use ps2_code_parts::{CodeParts, Dropped};
use ps2_ee::Ee;
use ps2_ee::cache::Caches;
use ps2_ee::cop0::{
    AccessKind, Cop0, Cop0Timer, ExcCode, Level1Kind, Privilege, Translation, pccr,
    reg as cop0_reg, status,
};
use ps2_ee::cop1::Cop1;
use ps2_ee::decode::{Word, decode_mmi, op, regimm, special};
use ps2_ee::mmi::MmiRegs;
use ps2_ee::reg::Reg128;
use ps2_types::Cycle;
use ps2_types::bus::{
    EeBus, VU0_DIRECT_PENDING, VU0_DIVIDES, VU0_FLAGS_DUE, VU0_RUNS, Vu0DirectReq,
};
use ps2_types::map::SCRATCHPAD_LEN;

/// Size of EE Main RAM in bytes (32 MiB).
const RAM_LEN: usize = 32 * 1024 * 1024;
use ps2_types::sched::Timed;

use crate::last_store::LastStore;
use crate::rounds::{Arrival, Rounds};
use crate::scratchpad::{self, IoOrScratchpad};
use crate::x64::{Asm, Cc, Label, Reg, Xmm};
use crate::{FRAME_COPY, JitStats};

/// The code memory: [`CODE_PARTS`] parts of so many bytes. It takes real memory as it is used.
const CODE_PART_BYTES: usize = 1024 * 1024;
const CODE_PARTS: usize = 64;

/// Maximum R5900 instructions compiled into a single basic block.
const MAX_BLOCK_INSNS: usize = 64;

/// Slices of at least this many cycles are looked at for waits.
const WAIT_SLICE: Cycle = 256;

/// Byte distance ahead of `stop_pc0`/`stop_pc1` within which execution drops
/// out to single-stepping so mid-block or delay-slot stop PCs are never skipped.
const STOP_PC_GUARD: u32 = ((MAX_BLOCK_INSNS as u32) + 4) * 4;

/// Number of entries in the tagged direct-mapped PC dispatch table (`1M` entries = 16 MiB
/// virtual, demand-paged; covers 4 MiB of contiguous EE code with zero hash collisions).
const DISPATCH_LEN: usize = 1 << 20;
const DISPATCH_MASK: u32 = (DISPATCH_LEN as u32) - 1;

/// Test switch (`leave-every-block` feature): no block chains into another, and none
/// loops in itself, so every block returns to Rust. The results have to be the same.
const LEAVE_EVERY_BLOCK: bool = cfg!(feature = "leave-every-block");

/// Number of 4 KiB pages in 32 MiB EE Main RAM (`8,192` pages = `128` x `u64`).
const RAM_PAGES: usize = RAM_LEN / 4096;
const CODE_BITMAP_WORDS: usize = RAM_PAGES / 64;
/// Number of `u64` words in the L2 4-byte-word code bitmap (`1 MiB` virtual,
/// `16` x `u64` per 4 KiB page; demand-paged so untouched pages stay unmapped).
const CODE_WORD_BITMAP_WORDS: usize = (RAM_LEN / 4) / 64;

/// Exit reasons written to [`JitContext::exit_reason`] before returning to Rust.
const EXIT_LIMIT: u32 = 0;
const EXIT_UNCOMPILED: u32 = 1;
const EXIT_NEAR_LIMIT: u32 = 2;
const EXIT_INTERP_STEP: u32 = 3;
const EXIT_SMC: u32 = 4;
/// The test for a [`Group`] did not hold. `ctx.refused_pc` is the block.
const EXIT_REFUSED: u32 = 5;
const EXIT_REASONS: usize = 6;

/// [`jit_system_helper`] results: go on at `ctx.pc`, return to Rust at `ctx.pc`
/// because an interrupt is now pending, or leave the instruction to the
/// interpreter with nothing changed.
const SYSTEM_GO_ON: u32 = 0;
const SYSTEM_INTERRUPT: u32 = 1;
const SYSTEM_INTERPRET: u32 = 2;

/// `funct` of `ERET` in the COP0 `CO` group.
const COP0_ERET: u8 = 0x18;

/// Tagged direct-mapped block dispatch entry (`16` bytes, indexed by `(pc >> 2) & DISPATCH_MASK`).
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchEntry {
    /// Virtual PC tag (`u32::MAX` = empty slot).
    pc: u32,
    /// Lower 16 bits: physical 4 KiB page (`0..8192`). Upper 16 bits: compiled
    /// block length in instructions (`block_len`).
    page_and_len: u32,
    /// Executable host code pointer.
    code: *const u8,
}

impl DispatchEntry {
    /// `code` is the exit to the interpreter, as a jump to FFFF_FFFFh finds an empty entry.
    const fn empty(code: *const u8) -> Self {
        Self { pc: u32::MAX, page_and_len: 0xFFFF, code }
    }
}

/// Shared control state pinned in `RBP` while running compiled x86_64 code.
#[repr(C)]
struct JitContext {
    // Blocks use these most: a displacement below 128 takes one byte.
    scratchpad_ptr: *mut u8,
    code_word_bitmap_ptr: *const u64,
    ee_ptr: *mut Ee,
    vu0_vf_ptr: *mut [u32; 4],
    vu0_vi_ptr: *mut u16,
    vu0_acc_ptr: *mut [u32; 4],
    vu0_q_ptr: *mut u32,
    vu0_i_ptr: *mut u32,
    exit_trampoline: *const u8,
    /// [`Trampolines::at_rdi`] and [`Trampolines::address`].
    exits_at_rdi: [*const u8; EXIT_REASONS],
    address_stub: *const u8,
    gpr_ptr: *mut Reg128,
    ram_ptr: *mut u8,
    dispatch_ptr: *const DispatchEntry,
    cop1_helper: *const u8,
    bus_ptr: *mut (),
    cop0_ptr: *mut Cop0,
    caches_ptr: *mut Caches,
    vu0_mac_ptr: *mut u16,
    vu0_status_ptr: *mut u16,
    vu0_clip_ptr: *mut u32,
    cop2_helper: *const u8,
    lqc2_helper: *const u8,
    sqc2_helper: *const u8,
    io_load_helper: *const u8,
    io_store_helper: *const u8,
    mfc0_helper: *const u8,
    mmi_helper: *const u8,
    cache_helper: *const u8,
    system_helper: *const u8,
    lane_masks: [[u32; 4]; 16],
    abs_mask: [u32; 4],
    exp_mask: [u32; 4],
    ovf_guard_max: [u32; 4],
    itof4_scale: [u32; 4],
    itof12_scale: [u32; 4],
    itof15_scale: [u32; 4],
    ftoi4_scale: [u32; 4],
    ftoi12_scale: [u32; 4],
    ftoi15_scale: [u32; 4],
    ftoi0_limit: [u32; 4],
    ftoi4_limit: [u32; 4],
    ftoi12_limit: [u32; 4],
    ftoi15_limit: [u32; 4],
    mac_rev_lut: [u8; 16],
    mac_to_status_lut: [u16; 256],
    tmp_qword: [u32; 4],
    cycles: u64,
    synced_cycles: u64,
    /// Compiled code starts no block from this cycle on. A whole block before `end` when
    /// `end` is exact, so that no block has to test its own length.
    limit: u64,
    /// The cycle to run to.
    end: u64,
    /// Earliest of the caller's `target` and the COP0 timer event; `end` never passes it.
    hard_cap: u64,
    stall_delta: u64,
    poll_last_cycle: u64,
    poll_phys: u32,
    poll_val: u32,
    poll_streak: u32,
    _poll_pad: u32,
    br_target: u32,
    pc: u32,
    next_pc: u32,
    exit_reason: u32,
    smc_phys: u32,
    refused_pc: u32,
    stop_pc0: u32,
    stop_pc1: u32,
    vu_mxcsr: u32,
    tmp_addr: u32,
    in_delay_slot: u8,
    fast_ram_flags: u8,
    cu1_enabled: u8,
    cu2_enabled: u8,
    exact_limit: u8,
    cpcond0: u8,
    cop0_usable: u8,
    ei_di_enabled: u8,
    /// [`EeBus::vu0_busy`].
    vu0_busy: u8,
    no_stop_pc: u8,
    /// Whether compiled code has put off a `VCALLMS`, and [`JitContext::bus`] has to run it.
    vu0_call_due: u8,
    /// Latency (7 or 13) of a deferred inline VU0 `VDIV`/`VSQRT`/`VRSQRT`.
    vu0_fdiv_latency: u8,
    _pad: [u8; 4],
    /// Its address, and the cycle that it belongs to.
    vu0_call_addr: u32,
    /// Computed `Q` result of a deferred inline VU0 FDIV.
    vu0_fdiv_q: u32,
    vu0_call_at: u64,
    /// Cycle when a deferred inline VU0 FDIV was issued, and when it completes (`0` = none).
    vu0_fdiv_start_at: u64,
    vu0_fdiv_ready_at: u64,
    /// [`EeBus::vu0_slice`].
    vu0_slice: u64,
    /// Direct zero-Rust EE->VU0 bridge handles (`VuJitContext` + ASM trampoline + shared EE stub).
    vu0_direct_ctx: *mut (),
    vu0_direct_trampoline: *const u8,
    vu0_direct_stub: *const u8,
    vu0_direct_req: Vu0DirectReq,
    /// 4 KiB physical RAM page bitmap marking pages that hold compiled blocks.
    code_page_bitmap: [u64; CODE_BITMAP_WORDS],
    /// Two-word 128-bit summary mask where bit `w` is set iff `code_page_bitmap[w] != 0`.
    code_page_summary: [u64; 2],
    /// One byte for each page, not 0 for the pages in `code_page_bitmap`: what a store tests.
    /// The last one stands for no page: a [`Group`] tests two at a time.
    code_pages: [u8; RAM_PAGES + 1],
}

impl JitContext {
    /// Sets the flags that compiled code tests in place of `Status`.
    fn set_status_flags(&mut self, cop0: &Cop0) {
        let is_kernel = cop0.privilege() == Privilege::Kernel;
        if is_kernel {
            self.fast_ram_flags |= FAST_KSEG_RAM;
        } else {
            self.fast_ram_flags &= !FAST_KSEG_RAM;
        }
        self.cu1_enabled = u8::from((cop0.status & status::CU1) != 0);
        self.cu2_enabled = u8::from((cop0.status & status::CU2) != 0);
        self.cop0_usable = u8::from(is_kernel || (cop0.status & status::CU0) != 0);
        self.ei_di_enabled = u8::from(cop0.ei_di_enabled());
    }

    /// Moves `limit` when an access at `now` moved the machine's deadline, or ends
    /// the run at the end of the block when it changed `INT0`, `INT1` or `CPCOND0`.
    /// `before` is [`EeBus::jit_signal_state`] from before the access. The caller
    /// has to load the pinned limit register again.
    fn follow_machine<B: EeBus>(&mut self, bus: &B, before: (u8, Cycle), now: Cycle) {
        let after = bus.jit_signal_state();
        if after == before {
            return;
        }
        if after.0 != before.0 {
            self.limit = now;
            self.end = now;
            return;
        }
        self.follow_deadline(after.1);
    }

    /// Moves `limit` to the machine's new deadline.
    fn follow_deadline(&mut self, deadline: Cycle) {
        self.set_end(self.hard_cap.min(deadline));
    }

    /// Sets the cycle to run to. A block may pass it, but neither `hard_cap` nor a stop PC.
    fn set_end(&mut self, end: Cycle) {
        const BLOCK: u64 = MAX_BLOCK_INSNS as u64;
        let exact = self.no_stop_pc == 0 || end.saturating_add(BLOCK) > self.hard_cap;
        self.exact_limit = u8::from(exact);
        self.limit = if exact { end.saturating_sub(BLOCK) } else { end };
        self.end = end;
    }

    /// Moves `limit` to the new `deadline` after an access at `now`, and says whether the
    /// block can go on. Blocks look at the limit only at their start.
    fn goes_on_to(&mut self, deadline: Cycle, now: Cycle) -> bool {
        self.follow_deadline(deadline);
        now + 1 < self.limit
    }

    /// Whether an access leaves compiled code because DMA wrote RAM: when a
    /// 256 KiB region that it wrote also has compiled code, or when the limit
    /// has come.
    fn leaves_for_dma<B: EeBus>(&self, bus: &mut B, now: Cycle) -> bool {
        if !bus.has_dirty_ram_pages() {
            return false;
        }
        let dirty = bus.dirty_ram_summary();
        let code = self.code_page_summary;
        if ((dirty[0] & code[0]) | (dirty[1] & code[1])) != 0 {
            return true;
        }
        bus.clear_dirty_ram_pages();
        now + 1 >= self.limit
    }

    /// Brings `Random`, `Count` and the performance counters up to `now`.
    fn sync_cop0(&mut self, cop0: &mut Cop0, now: Cycle) {
        let delta = now.saturating_sub(self.synced_cycles);
        if delta > 0 {
            cop0.tick_random_n(delta);
            cop0.timer.catch_up(now);
            cop0.tick_perf(delta as u32);
            self.synced_cycles = now;
        }
    }

    /// Notes VU0's state after an access that reached VU0 only, and syncs `end`/`limit`
    /// to the machine's current deadline (also restoring any temporary `emit_vu0_call`
    /// clamp once VU0 finishes). Interrupt lines and scratchpad DMA are not VU0's to change.
    fn follow_vu0<B: EeBus>(&mut self, bus: &mut B, _before: Cycle) {
        self.vu0_busy = bus.vu0_busy();
        self.refresh_vu0_direct(bus);
        let want = self.hard_cap.min(bus.jit_signal_state().1);
        if want != self.end {
            self.set_end(want);
        }
    }

    /// Refreshes the zero-Rust EE->VU0 direct bridge handles from `bus` only
    /// when `vu0_busy == 0` (completely clean), avoiding redundant calls when busy.
    #[inline]
    fn refresh_vu0_direct<B: EeBus>(&mut self, bus: &mut B) {
        if self.vu0_busy != 0 {
            self.vu0_direct_trampoline = core::ptr::null();
            return;
        }
        if let Some(bridge) = bus.vu0_direct_bridge() {
            self.vu0_direct_ctx = bridge.vu_ctx;
            self.vu0_direct_trampoline = bridge.trampoline;
        } else {
            self.vu0_direct_ctx = core::ptr::null_mut();
            self.vu0_direct_trampoline = core::ptr::null();
        }
    }

    /// The bus that compiled code runs on. Every helper takes it from here, as a `VCALLMS` that
    /// was put off runs first: nothing outside compiled code sees VU0 without its program.
    ///
    /// # Safety
    /// `B` is the type that `EeJit::run_slice` runs with, and the bus is not borrowed elsewhere.
    #[inline]
    unsafe fn bus<'a, B: EeBus>(&mut self) -> &'a mut B {
        // SAFETY: `bus_ptr` points to the `B` passed into `EeJit::run_slice`.
        let bus = unsafe { &mut *self.bus_ptr.cast::<B>() };
        self.run_vu0_call(bus);
        bus
    }

    /// Flushes a deferred inline VU0 `VDIV`/`VSQRT`/`VRSQRT` into `bus` before
    /// any external helper or slice exit can observe `vu0.fdiv`.
    #[inline]
    fn flush_vu0_fdiv<B: EeBus>(&mut self, bus: &mut B) {
        if self.vu0_fdiv_ready_at != 0 {
            self.vu0_fdiv_ready_at = 0;
            bus.vu0_start_fdiv(self.vu0_fdiv_start_at, self.vu0_fdiv_latency, self.vu0_fdiv_q);
        }
    }

    /// Runs a `VCALLMS` that compiled code has put off (and flushes any deferred
    /// direct VU0 FMAC state and deferred inline FDIV).
    #[inline]
    fn run_vu0_call<B: EeBus>(&mut self, bus: &mut B) {
        if (self.vu0_busy & VU0_DIRECT_PENDING) != 0 {
            bus.vu0_flush_direct_deferred();
            self.vu0_busy &= !VU0_DIRECT_PENDING;
        }
        self.flush_vu0_fdiv(bus);
        if self.vu0_call_due != 0 {
            self.vu0_call_due = 0;
            let called = bus.vu0_call(self.vu0_call_addr as u16, self.vu0_call_at);
            debug_assert!(called, "VU0 was free when compiled code put the call off");
            self.follow_deadline(bus.jit_signal_state().1);
        }
    }

    /// Points compiled code at VU0's registers.
    fn set_vu0_pointers<B: EeBus>(&mut self, bus: &mut B) {
        if let Some(r) = bus.vu0_regs_mut() {
            // They are all in the same VU0.
            let vf = r.vf.as_mut_ptr();
            if self.vu0_vf_ptr != vf {
                self.vu0_vf_ptr = vf;
                self.vu0_vi_ptr = r.vi.as_mut_ptr();
                self.vu0_acc_ptr = r.acc;
                self.vu0_q_ptr = r.q;
                self.vu0_i_ptr = r.i;
                self.vu0_mac_ptr = r.mac;
                self.vu0_status_ptr = r.status;
                self.vu0_clip_ptr = r.clip;
            }
            self.vu0_busy = bus.vu0_busy();
            self.vu0_slice = bus.vu0_slice();
            self.refresh_vu0_direct(bus);
        } else {
            self.vu0_busy = VU0_RUNS;
            self.vu0_direct_ctx = core::ptr::null_mut();
            self.vu0_direct_trampoline = core::ptr::null();
        }
    }
}

const OFF_GPR_PTR: i32 = offset_of!(JitContext, gpr_ptr) as i32;
const OFF_RAM_PTR: i32 = offset_of!(JitContext, ram_ptr) as i32;
const OFF_SCRATCHPAD_PTR: i32 = offset_of!(JitContext, scratchpad_ptr) as i32;
const OFF_DISPATCH_PTR: i32 = offset_of!(JitContext, dispatch_ptr) as i32;
const OFF_CODE_WORD_BITMAP_PTR: i32 = offset_of!(JitContext, code_word_bitmap_ptr) as i32;
const OFF_EXIT_TRAMPOLINE: i32 = offset_of!(JitContext, exit_trampoline) as i32;
const OFF_EXITS_AT_RDI: i32 = offset_of!(JitContext, exits_at_rdi) as i32;
const OFF_ADDRESS_STUB: i32 = offset_of!(JitContext, address_stub) as i32;
const OFF_COP1_HELPER: i32 = offset_of!(JitContext, cop1_helper) as i32;
const OFF_COP0_PTR: i32 = offset_of!(JitContext, cop0_ptr) as i32;
const OFF_VU0_VF_PTR: i32 = offset_of!(JitContext, vu0_vf_ptr) as i32;
const OFF_VU0_VI_PTR: i32 = offset_of!(JitContext, vu0_vi_ptr) as i32;
const OFF_VU0_CLIP_PTR: i32 = offset_of!(JitContext, vu0_clip_ptr) as i32;
const OFF_VU0_ACC_PTR: i32 = offset_of!(JitContext, vu0_acc_ptr) as i32;
const OFF_VU0_Q_PTR: i32 = offset_of!(JitContext, vu0_q_ptr) as i32;
const OFF_VU0_I_PTR: i32 = offset_of!(JitContext, vu0_i_ptr) as i32;
const OFF_VU0_MAC_PTR: i32 = offset_of!(JitContext, vu0_mac_ptr) as i32;
const OFF_VU0_STATUS_PTR: i32 = offset_of!(JitContext, vu0_status_ptr) as i32;
const OFF_COP2_HELPER: i32 = offset_of!(JitContext, cop2_helper) as i32;
const OFF_LQC2_HELPER: i32 = offset_of!(JitContext, lqc2_helper) as i32;
const OFF_SQC2_HELPER: i32 = offset_of!(JitContext, sqc2_helper) as i32;
const OFF_IO_LOAD_HELPER: i32 = offset_of!(JitContext, io_load_helper) as i32;
const OFF_IO_STORE_HELPER: i32 = offset_of!(JitContext, io_store_helper) as i32;
const OFF_MFC0_HELPER: i32 = offset_of!(JitContext, mfc0_helper) as i32;
const OFF_MMI_HELPER: i32 = offset_of!(JitContext, mmi_helper) as i32;
const OFF_CACHE_HELPER: i32 = offset_of!(JitContext, cache_helper) as i32;
const OFF_SYSTEM_HELPER: i32 = offset_of!(JitContext, system_helper) as i32;
const OFF_LANE_MASKS: i32 = offset_of!(JitContext, lane_masks) as i32;
const OFF_ABS_MASK: i32 = offset_of!(JitContext, abs_mask) as i32;
const OFF_EXP_MASK: i32 = offset_of!(JitContext, exp_mask) as i32;
const OFF_OVF_GUARD_MAX: i32 = offset_of!(JitContext, ovf_guard_max) as i32;
const OFF_ITOF4_SCALE: i32 = offset_of!(JitContext, itof4_scale) as i32;
const OFF_ITOF12_SCALE: i32 = offset_of!(JitContext, itof12_scale) as i32;
const OFF_ITOF15_SCALE: i32 = offset_of!(JitContext, itof15_scale) as i32;
const OFF_FTOI4_SCALE: i32 = offset_of!(JitContext, ftoi4_scale) as i32;
const OFF_FTOI12_SCALE: i32 = offset_of!(JitContext, ftoi12_scale) as i32;
const OFF_FTOI15_SCALE: i32 = offset_of!(JitContext, ftoi15_scale) as i32;
const OFF_FTOI0_LIMIT: i32 = offset_of!(JitContext, ftoi0_limit) as i32;
const OFF_FTOI4_LIMIT: i32 = offset_of!(JitContext, ftoi4_limit) as i32;
const OFF_FTOI12_LIMIT: i32 = offset_of!(JitContext, ftoi12_limit) as i32;
const OFF_FTOI15_LIMIT: i32 = offset_of!(JitContext, ftoi15_limit) as i32;
const OFF_MAC_REV_LUT: i32 = offset_of!(JitContext, mac_rev_lut) as i32;
const OFF_MAC_TO_STATUS_LUT: i32 = offset_of!(JitContext, mac_to_status_lut) as i32;
const OFF_TMP_QWORD: i32 = offset_of!(JitContext, tmp_qword) as i32;
const OFF_CYCLES: i32 = offset_of!(JitContext, cycles) as i32;
const OFF_LIMIT: i32 = offset_of!(JitContext, limit) as i32;
const OFF_END: i32 = offset_of!(JitContext, end) as i32;
const OFF_HARD_CAP: i32 = offset_of!(JitContext, hard_cap) as i32;
const OFF_STALL_DELTA: i32 = offset_of!(JitContext, stall_delta) as i32;
const OFF_BR_TARGET: i32 = offset_of!(JitContext, br_target) as i32;
const OFF_PC: i32 = offset_of!(JitContext, pc) as i32;
const OFF_NEXT_PC: i32 = offset_of!(JitContext, next_pc) as i32;
const OFF_EXIT_REASON: i32 = offset_of!(JitContext, exit_reason) as i32;
const OFF_REFUSED_PC: i32 = offset_of!(JitContext, refused_pc) as i32;
const OFF_SMC_PHYS: i32 = offset_of!(JitContext, smc_phys) as i32;
const OFF_STOP_PC0: i32 = offset_of!(JitContext, stop_pc0) as i32;
const OFF_STOP_PC1: i32 = offset_of!(JitContext, stop_pc1) as i32;
// Registers of [`Ee`] from RBX, which points to the general ones.
const OFF_GPR: i32 = offset_of!(Ee, gpr) as i32;
const OFF_HI: i32 = offset_of!(Ee, hi) as i32 - OFF_GPR;
const OFF_LO: i32 = offset_of!(Ee, lo) as i32 - OFF_GPR;
const OFF_HI1: i32 = offset_of!(Ee, hi1) as i32 - OFF_GPR;
const OFF_LO1: i32 = offset_of!(Ee, lo1) as i32 - OFF_GPR;
const OFF_SA: i32 = offset_of!(Ee, sa) as i32 - OFF_GPR;
const OFF_COP1: i32 = offset_of!(Ee, cop1) as i32 - OFF_GPR;
const OFF_FPR: i32 = OFF_COP1 + offset_of!(Cop1, fpr) as i32;
const OFF_FCR31: i32 = OFF_COP1 + offset_of!(Cop1, fcr31) as i32;
const OFF_FPU_ACC: i32 = OFF_COP1 + offset_of!(Cop1, acc) as i32;
const OFF_VU_MXCSR: i32 = offset_of!(JitContext, vu_mxcsr) as i32;
const OFF_TMP_ADDR: i32 = offset_of!(JitContext, tmp_addr) as i32;
const OFF_IN_DELAY_SLOT: i32 = offset_of!(JitContext, in_delay_slot) as i32;
const OFF_FAST_RAM_FLAGS: i32 = offset_of!(JitContext, fast_ram_flags) as i32;
const OFF_CU1_ENABLED: i32 = offset_of!(JitContext, cu1_enabled) as i32;
const OFF_CU2_ENABLED: i32 = offset_of!(JitContext, cu2_enabled) as i32;
const OFF_EXACT_LIMIT: i32 = offset_of!(JitContext, exact_limit) as i32;
const OFF_CPCOND0: i32 = offset_of!(JitContext, cpcond0) as i32;
const OFF_COP0_USABLE: i32 = offset_of!(JitContext, cop0_usable) as i32;
const OFF_EI_DI_ENABLED: i32 = offset_of!(JitContext, ei_di_enabled) as i32;
const OFF_VU0_BUSY: i32 = offset_of!(JitContext, vu0_busy) as i32;
const OFF_VU0_CALL_DUE: i32 = offset_of!(JitContext, vu0_call_due) as i32;
const OFF_VU0_FDIV_LATENCY: i32 = offset_of!(JitContext, vu0_fdiv_latency) as i32;
const OFF_VU0_CALL_ADDR: i32 = offset_of!(JitContext, vu0_call_addr) as i32;
const OFF_VU0_FDIV_Q: i32 = offset_of!(JitContext, vu0_fdiv_q) as i32;
const OFF_VU0_CALL_AT: i32 = offset_of!(JitContext, vu0_call_at) as i32;
const OFF_VU0_FDIV_START_AT: i32 = offset_of!(JitContext, vu0_fdiv_start_at) as i32;
const OFF_VU0_FDIV_READY_AT: i32 = offset_of!(JitContext, vu0_fdiv_ready_at) as i32;
const OFF_VU0_SLICE: i32 = offset_of!(JitContext, vu0_slice) as i32;
const OFF_VU0_DIRECT_CTX: i32 = offset_of!(JitContext, vu0_direct_ctx) as i32;
const OFF_VU0_DIRECT_TRAMPOLINE: i32 = offset_of!(JitContext, vu0_direct_trampoline) as i32;
const OFF_VU0_DIRECT_STUB: i32 = offset_of!(JitContext, vu0_direct_stub) as i32;
const OFF_VU0_DIRECT_REQ: i32 = offset_of!(JitContext, vu0_direct_req) as i32;
const REQ_CALL_AT: i32 = offset_of!(Vu0DirectReq, call_at) as i32;
const REQ_NOW: i32 = offset_of!(Vu0DirectReq, now) as i32;
const REQ_END: i32 = offset_of!(Vu0DirectReq, end) as i32;
const REQ_STALL_DELTA: i32 = offset_of!(Vu0DirectReq, stall_delta) as i32;
const REQ_CALL_ADDR: i32 = offset_of!(Vu0DirectReq, call_addr) as i32;
const REQ_IS_QMTC2_I: i32 = offset_of!(Vu0DirectReq, is_qmtc2_i) as i32;
const REQ_OUT_VU0_BUSY: i32 = offset_of!(Vu0DirectReq, out_vu0_busy) as i32;
const OFF_NO_STOP_PC: i32 = offset_of!(JitContext, no_stop_pc) as i32;
const OFF_CODE_PAGES: i32 = offset_of!(JitContext, code_pages) as i32;
const OFF_COP0_INDEX: i32 = offset_of!(Cop0, index) as i32;
const OFF_COP0_ENTRY_LO0: i32 = offset_of!(Cop0, entry_lo0) as i32;
const OFF_COP0_ENTRY_LO1: i32 = offset_of!(Cop0, entry_lo1) as i32;
const OFF_COP0_CONTEXT: i32 = offset_of!(Cop0, context) as i32;
const OFF_COP0_PAGE_MASK: i32 = offset_of!(Cop0, page_mask) as i32;
const OFF_COP0_WIRED: i32 = offset_of!(Cop0, wired) as i32;
const OFF_COP0_BAD_VADDR: i32 = offset_of!(Cop0, bad_vaddr) as i32;
const OFF_COP0_TIMER_AT: i32 = (offset_of!(Cop0, timer) + offset_of!(Cop0Timer, at)) as i32;
const OFF_COP0_TIMER_COUNT: i32 = (offset_of!(Cop0, timer) + offset_of!(Cop0Timer, count)) as i32;
const OFF_COP0_TIMER_COMPARE: i32 =
    (offset_of!(Cop0, timer) + offset_of!(Cop0Timer, compare)) as i32;
const OFF_COP0_TIMER_PENDING: i32 =
    (offset_of!(Cop0, timer) + offset_of!(Cop0Timer, pending)) as i32;
const OFF_COP0_ENTRY_HI: i32 = offset_of!(Cop0, entry_hi) as i32;
const OFF_COP0_STATUS: i32 = offset_of!(Cop0, status) as i32;
const OFF_COP0_CAUSE: i32 = offset_of!(Cop0, cause) as i32;
const OFF_COP0_EPC: i32 = offset_of!(Cop0, epc) as i32;
const OFF_COP0_PRID: i32 = offset_of!(Cop0, prid) as i32;
const OFF_COP0_CONFIG: i32 = offset_of!(Cop0, config) as i32;
const OFF_COP0_BAD_PADDR: i32 = offset_of!(Cop0, bad_paddr) as i32;
const OFF_COP0_DEBUG: i32 = offset_of!(Cop0, debug) as i32;
const OFF_COP0_TAG_LO: i32 = offset_of!(Cop0, tag_lo) as i32;
const OFF_COP0_TAG_HI: i32 = offset_of!(Cop0, tag_hi) as i32;
const OFF_COP0_ERROR_EPC: i32 = offset_of!(Cop0, error_epc) as i32;

#[inline]
const fn cop0_direct_field_offset(rd: u8) -> Option<i32> {
    match rd {
        cop0_reg::INDEX => Some(OFF_COP0_INDEX),
        cop0_reg::ENTRY_LO0 => Some(OFF_COP0_ENTRY_LO0),
        cop0_reg::ENTRY_LO1 => Some(OFF_COP0_ENTRY_LO1),
        cop0_reg::CONTEXT => Some(OFF_COP0_CONTEXT),
        cop0_reg::PAGE_MASK => Some(OFF_COP0_PAGE_MASK),
        cop0_reg::WIRED => Some(OFF_COP0_WIRED),
        cop0_reg::BAD_VADDR => Some(OFF_COP0_BAD_VADDR),
        cop0_reg::ENTRY_HI => Some(OFF_COP0_ENTRY_HI),
        cop0_reg::COMPARE => Some(OFF_COP0_TIMER_COMPARE),
        cop0_reg::STATUS => Some(OFF_COP0_STATUS),
        cop0_reg::EPC => Some(OFF_COP0_EPC),
        cop0_reg::PRID => Some(OFF_COP0_PRID),
        cop0_reg::CONFIG => Some(OFF_COP0_CONFIG),
        cop0_reg::BAD_PADDR => Some(OFF_COP0_BAD_PADDR),
        cop0_reg::DEBUG => Some(OFF_COP0_DEBUG),
        cop0_reg::TAG_LO => Some(OFF_COP0_TAG_LO),
        cop0_reg::TAG_HI => Some(OFF_COP0_TAG_HI),
        cop0_reg::ERROR_EPC => Some(OFF_COP0_ERROR_EPC),
        _ => None,
    }
}

/// Host C ABI integer argument registers (`System V` on Unix, `Win64` on Windows).
#[cfg(unix)]
const ABI_ARG0: Reg = Reg::Rdi;
#[cfg(unix)]
const ABI_ARG1: Reg = Reg::Rsi;
#[cfg(unix)]
const ABI_ARG2: Reg = Reg::Rdx;
#[cfg(unix)]
const ABI_ARG3: Reg = Reg::Rcx;

#[cfg(windows)]
const ABI_ARG0: Reg = Reg::Rcx;
#[cfg(windows)]
const ABI_ARG1: Reg = Reg::Rdx;
#[cfg(windows)]
const ABI_ARG2: Reg = Reg::R8;
#[cfg(windows)]
const ABI_ARG3: Reg = Reg::R9;

/// Number of allocatable caller-saved host GPR slots for intra-block and
/// self-loop write-back MIPS GPR register allocation (`R10`, `R11`, `R8`, `R9`).
/// `R14` (`limit`) and `R15` (`dispatch_ptr`) stay dedicated across blocks so
/// block exits, self-loops, and `JR`/`JALR` incur zero extra memory loads.
const MAX_ALLOC_SLOTS: usize = 4;
const ALLOC_REGS: [Reg; MAX_ALLOC_SLOTS] = [Reg::R10, Reg::R11, Reg::R8, Reg::R9];

/// Bitmask of caller-saved slots in [`ALLOC_REGS`] (all 4 slots).
const CALLER_SAVED_SLOT_MASK: u8 = 0b0000_1111;

/// Write-back intra-block and self-loop MIPS GPR register allocator.
///
/// Maps up to 4 hot 64-bit MIPS GPRs (`gpr[r].lo`) into caller-saved host
/// x86_64 registers `[R10, R11, R8, R9]` (`[R10, R11]` when a block uses `R8`/`R9`
/// as scratch). Dirty registers are written back lazily only at block exits,
/// off-path stubs, and helper calls; self-loops keep pinned registers resident
/// across loop back-edges with zero per-iteration GPR memory traffic. Registers
/// touched by 128-bit or partial-merge operations in the block are excluded so
/// upper 64-bit `hi` halves stay 100% bit-exact.
#[derive(Clone, Copy)]
struct EeRegAlloc {
    num_slots: usize,
    slot_gpr: [u8; MAX_ALLOC_SLOTS],
    gpr_slot: [u8; 32],
    valid_mask: u8,
    dirty_mask: u8,
    is_self_loop: bool,
    loop_dirty_mask: u8,
}

impl EeRegAlloc {
    const fn empty() -> Self {
        Self {
            num_slots: 0,
            slot_gpr: [0; MAX_ALLOC_SLOTS],
            gpr_slot: [0xFF; 32],
            valid_mask: 0,
            dirty_mask: 0,
            is_self_loop: false,
            loop_dirty_mask: 0,
        }
    }

    fn analyze(words: &[u32], ends_with_branch: bool, is_self_loop_candidate: bool) -> Self {
        let mut reads = [0u16; 32];
        let mut writes = [0u16; 32];
        let mut base_uses = [0u16; 32];
        let mut excluded = [false; 32];
        excluded[0] = true;
        let mut has_r8_r9_scratch = false;
        let mut has_helper_call = false;

        let body_len = if ends_with_branch { words.len() - 2 } else { words.len() };

        let mut scan_non_branch = |w: Word| {
            if w.0 == 0 {
                return;
            }
            let rs = w.rs();
            let rt = w.rt();
            let rd = w.rd();
            match w.op() {
                op::ADDI
                | op::ADDIU
                | op::DADDI
                | op::DADDIU
                | op::SLTI
                | op::SLTIU
                | op::ANDI
                | op::ORI
                | op::XORI => {
                    reads[rs] += 1;
                    writes[rt] += 1;
                }
                op::LUI => {
                    writes[rt] += 1;
                }
                op::LB | op::LBU | op::LH | op::LHU | op::LW | op::LWU | op::LD => {
                    reads[rs] += 1;
                    base_uses[rs] += 1;
                    writes[rt] += 1;
                }
                op::SB | op::SH | op::SW | op::SD => {
                    reads[rs] += 1;
                    base_uses[rs] += 1;
                    reads[rt] += 1;
                }
                op::LQ | op::SQ => {
                    reads[rs] += 1;
                    base_uses[rs] += 1;
                    excluded[rt] = true;
                }
                op::LWL | op::LWR | op::LDL | op::LDR | op::SWL | op::SWR | op::SDL | op::SDR => {
                    has_r8_r9_scratch = true;
                    reads[rs] += 1;
                    base_uses[rs] += 1;
                    excluded[rt] = true;
                }
                op::LWC1 | op::SWC1 => {
                    reads[rs] += 1;
                    base_uses[rs] += 1;
                }
                op::LQC2 | op::SQC2 => {
                    reads[rs] += 1;
                    base_uses[rs] += 1;
                }
                op::REGIMM => {
                    // MTSAB / MTSAH
                    reads[rs] += 1;
                }
                op::SPECIAL => match w.funct() {
                    special::SYNC => {}
                    special::SLL
                    | special::SRL
                    | special::SRA
                    | special::DSLL
                    | special::DSRL
                    | special::DSRA
                    | special::DSLL32
                    | special::DSRL32
                    | special::DSRA32 => {
                        reads[rt] += 1;
                        writes[rd] += 1;
                    }
                    special::SLLV
                    | special::SRLV
                    | special::SRAV
                    | special::DSLLV
                    | special::DSRLV
                    | special::DSRAV
                    | special::ADD
                    | special::SUB
                    | special::DADD
                    | special::DSUB
                    | special::ADDU
                    | special::SUBU
                    | special::DADDU
                    | special::DSUBU
                    | special::AND
                    | special::OR
                    | special::XOR
                    | special::NOR
                    | special::SLT
                    | special::SLTU
                    | special::MULT
                    | special::MULTU => {
                        reads[rs] += 1;
                        reads[rt] += 1;
                        writes[rd] += 1;
                    }
                    special::MOVZ | special::MOVN => {
                        reads[rs] += 1;
                        reads[rt] += 1;
                        reads[rd] += 1;
                        writes[rd] += 1;
                    }
                    special::DIV | special::DIVU => {
                        reads[rs] += 1;
                        reads[rt] += 1;
                    }
                    special::MFHI | special::MFLO | special::MFSA => {
                        writes[rd] += 1;
                    }
                    special::MTHI | special::MTLO | special::MTSA => {
                        reads[rs] += 1;
                    }
                    _ => {}
                },
                op::MMI => match w.funct() {
                    0x00 | 0x01 | 0x20 | 0x21 | 0x18 | 0x19 => {
                        reads[rs] += 1;
                        reads[rt] += 1;
                        writes[rd] += 1;
                    }
                    0x10 | 0x12 => {
                        writes[rd] += 1;
                    }
                    0x11 | 0x13 => {
                        reads[rs] += 1;
                    }
                    0x1A | 0x1B => {
                        reads[rs] += 1;
                        reads[rt] += 1;
                    }
                    _ => {
                        // 128-bit MMI ops or helper fallback: keep touched regs in memory.
                        excluded[rs] = true;
                        excluded[rt] = true;
                        excluded[rd] = true;
                        if !is_inline_sse2_mmi(w) {
                            has_helper_call = true;
                        }
                    }
                },
                op::COP0 => {
                    if w.rs() == 0x00 {
                        writes[rt] += 1;
                        let cop_rd = w.rd() as u8;
                        if matches!(cop_rd, cop0_reg::RANDOM | cop0_reg::PERF) {
                            has_helper_call = true;
                        }
                    }
                }
                op::CACHE => {
                    reads[rs] += 1;
                    if !matches!(w.rt() as u8, 0x02 | 0x06 | 0x0A | 0x0C) {
                        has_helper_call = true;
                    }
                }
                op::COP1 => match w.rs() {
                    0x00 | 0x02 => writes[rt] += 1,
                    0x04 | 0x06 => reads[rt] += 1,
                    0x10 if !matches!(
                        w.funct(),
                        0x00..=0x07
                            | 0x16
                            | 0x18..=0x1A
                            | 0x1C..=0x1F
                            | 0x24
                            | 0x28
                            | 0x29
                            | 0x30
                            | 0x32
                            | 0x34
                            | 0x36
                    ) =>
                    {
                        has_helper_call = true;
                    }
                    _ => {}
                },
                op::COP2 => {
                    if cop2_inline_unless(w.0).is_none() {
                        has_helper_call = true;
                    }
                    match w.rs() {
                        0x01 | 0x05 => excluded[rt] = true, // QMFC2 / QMTC2 (128-bit)
                        0x02 => writes[rt] += 1,            // CFC2
                        0x06 => reads[rt] += 1,             // CTC2
                        _ => {}
                    }
                }
                _ => {}
            }
        };

        let mut fused_pairs: [Option<UnalignedPair>; MAX_BLOCK_INSNS / 2] =
            [None; MAX_BLOCK_INSNS / 2];
        let mut n_fused = 0usize;
        let mut i = 0usize;
        while i < body_len {
            let w0 = Word(words[i]);
            if i + 1 < body_len
                && let Some(pair) = match_unaligned_pair(w0, Word(words[i + 1]))
            {
                fused_pairs[n_fused] = Some(pair);
                n_fused += 1;
                i += 2;
                continue;
            }
            scan_non_branch(w0);
            i += 1;
        }
        if ends_with_branch {
            let ds = Word(words[body_len + 1]);
            if ds.0 != 0 && !is_branch_or_jump(ds) && can_inline_non_branch(ds) {
                scan_non_branch(ds);
            }
            drop(scan_non_branch);
            let br = Word(words[body_len]);
            match br.op() {
                op::BEQ | op::BEQL | op::BNE | op::BNEL => {
                    if br.rs() != br.rt() {
                        reads[br.rs()] += 1;
                        reads[br.rt()] += 1;
                    }
                }
                op::BLEZ | op::BLEZL | op::BGTZ | op::BGTZL => {
                    reads[br.rs()] += 1;
                }
                op::REGIMM => {
                    reads[br.rs()] += 1;
                    if matches!(
                        br.rt(),
                        regimm::BLTZAL | regimm::BGEZAL | regimm::BLTZALL | regimm::BGEZALL
                    ) {
                        writes[31] += 1;
                    }
                }
                op::JAL => {
                    writes[31] += 1;
                }
                op::SPECIAL => {
                    reads[br.rs()] += 1;
                    if br.funct() == special::JALR {
                        writes[br.rd()] += 1;
                    }
                }
                _ => {}
            }
        } else {
            drop(scan_non_branch);
        }
        for pair in fused_pairs[..n_fused].iter().flatten() {
            reads[pair.rs] += 1;
            base_uses[pair.rs] += 1;
            if pair.is_store {
                reads[pair.rt] += 1;
            } else {
                writes[pair.rt] += 1;
            }
        }

        let is_self_loop = is_self_loop_candidate && !has_helper_call;
        let max_slots = if has_r8_r9_scratch { 2 } else { MAX_ALLOC_SLOTS };
        let mut ra = Self::empty();
        ra.is_self_loop = is_self_loop;

        let mut picked = [false; 32];
        for slot in 0..max_slots {
            let mut best_r = 0usize;
            let mut best_score = 0u16;
            for r in 1..32usize {
                if excluded[r] || picked[r] {
                    continue;
                }
                let r_cnt = reads[r];
                let w_cnt = writes[r];
                let eligible = if is_self_loop {
                    (r_cnt + w_cnt) >= 1
                } else {
                    (r_cnt >= 1 && w_cnt >= 1) || w_cnt >= 2 || base_uses[r] >= 2 || r_cnt >= 3
                };
                if !eligible {
                    continue;
                }
                let score = r_cnt + w_cnt + base_uses[r];
                if score > best_score {
                    best_score = score;
                    best_r = r;
                }
            }
            if best_r == 0 {
                break;
            }
            picked[best_r] = true;
            ra.slot_gpr[slot] = best_r as u8;
            ra.gpr_slot[best_r] = slot as u8;
            if is_self_loop && writes[best_r] > 0 {
                ra.loop_dirty_mask |= 1u8 << slot;
            }
            ra.num_slots = slot + 1;
        }
        ra
    }

    #[inline(always)]
    fn slot_of(&self, gpr: usize) -> Option<usize> {
        let s = self.gpr_slot[gpr];
        if s < MAX_ALLOC_SLOTS as u8 { Some(s as usize) } else { None }
    }

    #[inline(always)]
    fn reg_of(&self, gpr: usize) -> Option<Reg> {
        self.slot_of(gpr).map(|s| ALLOC_REGS[s])
    }

    #[inline(always)]
    fn current_dirty_mask(&self) -> u8 {
        if self.is_self_loop { self.loop_dirty_mask } else { self.dirty_mask }
    }

    #[inline(always)]
    fn all_slots_mask(&self) -> u8 {
        ((1u16 << self.num_slots) - 1) as u8
    }

    /// Preloads all pinned registers before `lbl_loop_top` for self-loop residency.
    fn preload_loop_entries(&mut self, a: &mut Asm) {
        if !self.is_self_loop || self.num_slots == 0 {
            return;
        }
        for s in 0..self.num_slots {
            a.mov_rm64(ALLOC_REGS[s], Reg::Rbx, gpr_lo(self.slot_gpr[s] as usize));
        }
        self.valid_mask = self.all_slots_mask();
        self.dirty_mask = self.loop_dirty_mask;
    }

    #[inline]
    fn ensure_loaded(&mut self, a: &mut Asm, gpr: usize) -> Option<Reg> {
        let s = self.slot_of(gpr)?;
        let bit = 1u8 << s;
        if (self.valid_mask & bit) == 0 {
            a.mov_rm64(ALLOC_REGS[s], Reg::Rbx, gpr_lo(gpr));
            self.valid_mask |= bit;
        }
        Some(ALLOC_REGS[s])
    }

    #[inline]
    fn mark_written(&mut self, gpr: usize) {
        if let Some(s) = self.slot_of(gpr) {
            let bit = 1u8 << s;
            self.valid_mask |= bit;
            self.dirty_mask |= bit;
        }
    }

    #[inline]
    fn dest_reg_or(&self, gpr: usize, fallback: Reg) -> Reg {
        self.reg_of(gpr).unwrap_or(fallback)
    }

    #[inline]
    fn commit_dest(&mut self, a: &mut Asm, gpr: usize, val: Reg) {
        if gpr == 0 {
            return;
        }
        if let Some(h) = self.reg_of(gpr) {
            if h != val {
                a.mov_rr64(h, val);
            }
            self.mark_written(gpr);
        } else {
            a.mov_mr64(Reg::Rbx, gpr_lo(gpr), val);
        }
    }

    #[inline]
    fn load_into_r64(&mut self, a: &mut Asm, dst: Reg, gpr: usize) {
        if gpr == 0 {
            a.xor_rr32(dst, dst);
        } else if let Some(h) = self.ensure_loaded(a, gpr) {
            if h != dst {
                a.mov_rr64(dst, h);
            }
        } else {
            a.mov_rm64(dst, Reg::Rbx, gpr_lo(gpr));
        }
    }

    #[inline]
    fn load_into_r32(&mut self, a: &mut Asm, dst: Reg, gpr: usize) {
        if gpr == 0 {
            a.xor_rr32(dst, dst);
        } else if let Some(h) = self.ensure_loaded(a, gpr) {
            if h != dst {
                a.mov_rr32(dst, h);
            }
        } else {
            a.mov_rm32(dst, Reg::Rbx, gpr_lo(gpr));
        }
    }

    #[inline]
    fn load_into_sext32(&mut self, a: &mut Asm, dst: Reg, gpr: usize) {
        if gpr == 0 {
            a.xor_rr32(dst, dst);
        } else if let Some(h) = self.ensure_loaded(a, gpr) {
            a.movsxd(dst, h);
        } else {
            a.movsxd_rm(dst, Reg::Rbx, gpr_lo(gpr));
        }
    }

    #[inline]
    fn write_imm_sext32(&mut self, a: &mut Asm, gpr: usize, imm: i32) {
        if gpr == 0 {
            return;
        }
        if let Some(h) = self.reg_of(gpr) {
            a.mov_ri64(h, i64::from(imm) as u64);
            self.mark_written(gpr);
        } else {
            a.mov_mi64_sext32(Reg::Rbx, gpr_lo(gpr), imm);
        }
    }

    fn emit_flush_mask(&self, a: &mut Asm, mask: u8) {
        if mask == 0 {
            return;
        }
        for s in 0..self.num_slots {
            if (mask & (1u8 << s)) != 0 {
                a.mov_mr64(Reg::Rbx, gpr_lo(self.slot_gpr[s] as usize), ALLOC_REGS[s]);
            }
        }
    }

    fn emit_reload_mask(&self, a: &mut Asm, mask: u8) {
        if mask == 0 {
            return;
        }
        for s in 0..self.num_slots {
            if (mask & (1u8 << s)) != 0 {
                a.mov_rm64(ALLOC_REGS[s], Reg::Rbx, gpr_lo(self.slot_gpr[s] as usize));
            }
        }
    }

    /// Flushes all dirty slots and invalidates every cached slot (used before
    /// unconditional C helper calls that may inspect/modify `ee.gpr`).
    fn flush_and_invalidate_all(&mut self, a: &mut Asm) {
        let dirty = self.current_dirty_mask();
        self.emit_flush_mask(a, dirty);
        self.valid_mask = 0;
        self.dirty_mask = 0;
    }

    /// Flushes and invalidates only caller-saved slots (`R10`, `R11`, `R8`, `R9`),
    /// preserving callee-saved `R14`/`R15` across C helpers that do not touch `ee.gpr`.
    fn flush_and_invalidate_caller_saved(&mut self, a: &mut Asm) {
        let dirty = self.current_dirty_mask() & CALLER_SAVED_SLOT_MASK;
        self.emit_flush_mask(a, dirty);
        self.valid_mask &= !CALLER_SAVED_SLOT_MASK;
        self.dirty_mask &= !CALLER_SAVED_SLOT_MASK;
    }
}

/// Number of allocatable XMM slots for intra-block and self-loop write-back
/// COP1 FPR + `ACC` register allocation (`Xmm8..=Xmm15`).
const MAX_FPR_SLOTS: usize = 8;
const FPR_ACC: usize = 32;
const FPR_ALLOC_REGS: [Xmm; MAX_FPR_SLOTS] =
    [Xmm::Xmm8, Xmm::Xmm9, Xmm::Xmm10, Xmm::Xmm11, Xmm::Xmm12, Xmm::Xmm13, Xmm::Xmm14, Xmm::Xmm15];

#[inline(always)]
const fn fpr_off(f: usize) -> i32 {
    if f == FPR_ACC { OFF_FPU_ACC } else { fpr(f) }
}

/// Write-back intra-block and self-loop COP1 FPR + `ACC` register allocator in
/// `Xmm8..=Xmm15` (zero trampoline save/restore overhead on System V ABI).
#[derive(Clone, Copy)]
struct EeFprAlloc {
    num_slots: usize,
    slot_fpr: [u8; MAX_FPR_SLOTS],
    fpr_slot: [u8; 33],
    valid_mask: u8,
    dirty_mask: u8,
    is_self_loop: bool,
    loop_dirty_mask: u8,
}

impl Default for EeFprAlloc {
    fn default() -> Self {
        Self::empty()
    }
}

impl EeFprAlloc {
    const fn empty() -> Self {
        Self {
            num_slots: 0,
            slot_fpr: [0; MAX_FPR_SLOTS],
            fpr_slot: [0xFF; 33],
            valid_mask: 0,
            dirty_mask: 0,
            is_self_loop: false,
            loop_dirty_mask: 0,
        }
    }

    fn analyze(words: &[u32], ends_with_branch: bool, is_self_loop: bool, fast_math: bool) -> Self {
        let mut reads = [0u16; 33];
        let mut writes = [0u16; 33];
        let body_len = if ends_with_branch { words.len() - 2 } else { words.len() };

        let mut scan = |w: Word| {
            if w.0 == 0 {
                return;
            }
            match w.op() {
                op::LWC1 => writes[w.rt()] += 1,
                op::SWC1 => reads[w.rt()] += 1,
                op::COP1 => {
                    let fs = w.rd();
                    let ft = w.rt();
                    let fd = w.sa() as usize;
                    match w.rs() {
                        0x00 => reads[fs] += 1,
                        0x04 => writes[fs] += 1,
                        0x10 => match w.funct() {
                            0x05..=0x07 | 0x24 => {
                                reads[fs] += 1;
                                writes[fd] += 1;
                            }
                            0x04 => {
                                // PS2 SQRT.S reads `ft`, writes `fd`.
                                reads[ft] += 1;
                                writes[fd] += 1;
                            }
                            0x00..=0x03 | 0x16 | 0x28 | 0x29 => {
                                reads[fs] += 1;
                                reads[ft] += 1;
                                writes[fd] += 1;
                            }
                            0x18..=0x1A => {
                                reads[fs] += 1;
                                reads[ft] += 1;
                                writes[FPR_ACC] += 1;
                            }
                            0x1C | 0x1D => {
                                reads[fs] += 1;
                                reads[ft] += 1;
                                reads[FPR_ACC] += 1;
                                writes[fd] += 1;
                            }
                            0x1E | 0x1F => {
                                reads[fs] += 1;
                                reads[ft] += 1;
                                reads[FPR_ACC] += 1;
                                writes[FPR_ACC] += 1;
                            }
                            0x32 | 0x34 | 0x36 => {
                                reads[fs] += 1;
                                reads[ft] += 1;
                            }
                            _ => {}
                        },
                        0x14 => {
                            reads[fs] += 1;
                            writes[fd] += 1;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        };

        for &raw in &words[..body_len] {
            scan(Word(raw));
        }
        if ends_with_branch {
            let ds = Word(words[body_len + 1]);
            if ds.0 != 0 && !is_branch_or_jump(ds) && can_inline_non_branch(ds) {
                scan(ds);
            }
        }
        drop(scan);

        let mut fa = Self::empty();
        fa.is_self_loop = is_self_loop;
        let mut picked = [false; 33];
        for slot in 0..MAX_FPR_SLOTS {
            let mut best_f = usize::MAX;
            let mut best_score = 0u16;
            for f in 0..33usize {
                if picked[f] {
                    continue;
                }
                let r_cnt = reads[f];
                let w_cnt = writes[f];
                let eligible = if is_self_loop {
                    (r_cnt + w_cnt) >= 1
                } else if fast_math {
                    (r_cnt >= 1 && w_cnt >= 1) || w_cnt >= 2 || r_cnt >= 2
                } else {
                    (r_cnt >= 1 && w_cnt >= 1) || w_cnt >= 2
                };
                if !eligible {
                    continue;
                }
                let score = r_cnt + w_cnt + u16::from(f == FPR_ACC);
                if score > best_score {
                    best_score = score;
                    best_f = f;
                }
            }
            if best_f == usize::MAX {
                break;
            }
            picked[best_f] = true;
            fa.slot_fpr[slot] = best_f as u8;
            fa.fpr_slot[best_f] = slot as u8;
            if is_self_loop && writes[best_f] > 0 {
                fa.loop_dirty_mask |= 1u8 << slot;
            }
            fa.num_slots = slot + 1;
        }
        fa
    }

    #[inline(always)]
    fn slot_of(&self, f: usize) -> Option<usize> {
        let s = self.fpr_slot[f];
        if s < MAX_FPR_SLOTS as u8 { Some(s as usize) } else { None }
    }

    #[inline(always)]
    fn reg_of(&self, f: usize) -> Option<Xmm> {
        self.slot_of(f).map(|s| FPR_ALLOC_REGS[s])
    }

    #[inline(always)]
    fn current_dirty_mask(&self) -> u8 {
        if self.is_self_loop { self.loop_dirty_mask } else { self.dirty_mask }
    }

    #[inline(always)]
    fn all_slots_mask(&self) -> u8 {
        ((1u16 << self.num_slots) - 1) as u8
    }

    fn preload_loop_entries(&mut self, a: &mut Asm) {
        if !self.is_self_loop || self.num_slots == 0 {
            return;
        }
        let mask = self.all_slots_mask();
        self.emit_reload_mask(a, mask);
        self.valid_mask = mask;
        self.dirty_mask = self.loop_dirty_mask;
    }

    #[inline]
    fn ensure_loaded(&mut self, a: &mut Asm, f: usize) -> Option<Xmm> {
        let s = self.slot_of(f)?;
        let bit = 1u8 << s;
        let x = FPR_ALLOC_REGS[s];
        if (self.valid_mask & bit) == 0 {
            a.movss_xm(x, Reg::Rbx, fpr_off(f));
            self.valid_mask |= bit;
        }
        Some(x)
    }

    #[inline]
    fn mark_written(&mut self, f: usize) {
        if let Some(s) = self.slot_of(f) {
            let bit = 1u8 << s;
            self.valid_mask |= bit;
            self.dirty_mask |= bit;
        }
    }

    #[inline]
    fn load_src_xmm(&mut self, a: &mut Asm, f: usize, scratch: Xmm) -> Xmm {
        if let Some(x) = self.ensure_loaded(a, f) {
            x
        } else {
            a.movss_xm(scratch, Reg::Rbx, fpr_off(f));
            scratch
        }
    }

    #[inline]
    fn load_into_r32(&mut self, a: &mut Asm, dst: Reg, f: usize) {
        if let Some(x) = self.ensure_loaded(a, f) {
            a.movd_rx(dst, x);
        } else {
            a.mov_rm32(dst, Reg::Rbx, fpr_off(f));
        }
    }

    #[inline]
    fn load_into_sext32(&mut self, a: &mut Asm, dst: Reg, f: usize) {
        if let Some(x) = self.ensure_loaded(a, f) {
            a.movd_rx(dst, x);
            a.movsxd(dst, dst);
        } else {
            a.movsxd_rm(dst, Reg::Rbx, fpr_off(f));
        }
    }

    #[inline]
    fn store_from_r32(&mut self, a: &mut Asm, f: usize, src: Reg) {
        if let Some(x) = self.reg_of(f) {
            a.movd_xr(x, src);
            self.mark_written(f);
        } else {
            a.mov_mr32(Reg::Rbx, fpr_off(f), src);
        }
    }

    #[inline]
    fn commit_dest_xmm(&mut self, a: &mut Asm, f: usize, val: Xmm) {
        if let Some(x) = self.reg_of(f) {
            if x != val {
                a.movaps_xx(x, val);
            }
            self.mark_written(f);
        } else {
            a.movss_mx(Reg::Rbx, fpr_off(f), val);
        }
    }

    fn emit_flush_mask(&self, a: &mut Asm, mask: u8) {
        if mask == 0 {
            return;
        }
        for s in 0..self.num_slots {
            if (mask & (1u8 << s)) != 0 {
                a.movss_mx(Reg::Rbx, fpr_off(self.slot_fpr[s] as usize), FPR_ALLOC_REGS[s]);
            }
        }
    }

    fn emit_reload_mask(&self, a: &mut Asm, mask: u8) {
        if mask == 0 {
            return;
        }
        for s in 0..self.num_slots {
            if (mask & (1u8 << s)) != 0 {
                a.movss_xm(FPR_ALLOC_REGS[s], Reg::Rbx, fpr_off(self.slot_fpr[s] as usize));
            }
        }
    }

    fn flush_and_invalidate_all(&mut self, a: &mut Asm) {
        let dirty = self.current_dirty_mask();
        self.emit_flush_mask(a, dirty);
        self.valid_mask = 0;
        self.dirty_mask = 0;
    }
}

const FAST_KUSEG_RAM: u8 = 0x01;
const FAST_UNCACHED_RAM: u8 = 0x02;
const FAST_KSEG_RAM: u8 = 0x04;
const FAST_SCRATCHPAD: u8 = 0x08;
const FAST_UCAB_RAM: u8 = 0x10;
const FAST_IO_DIRECT: u8 = 0x20;

/// Byte offset of `gpr[idx].lo` relative to `RBX`.
#[inline(always)]
const fn gpr_lo(idx: usize) -> i32 {
    (idx as i32) * 16
}

/// Entry trampoline function type (`RDI = ctx`, `RSI = block_code`).
type EnterFn = unsafe extern "C" fn(*mut JitContext, *const u8);

/// One patchable 5-byte `jmp rel32` site inside an emitted EE JIT block.
#[derive(Clone, Copy)]
struct LinkSite {
    site: *const u8,
    fallback: *const u8,
}

/// Pending direct-link record accumulated while assembling one block.
#[derive(Clone, Copy)]
struct PendingLink {
    site_off: usize,
    fallback_label: Label,
    target_pc: u32,
}

#[inline]
fn make_jmp_rel32(site: *const u8, target: *const u8) -> [u8; 5] {
    let rel = (target as isize).wrapping_sub((site as isize).wrapping_add(5)) as i32;
    let b = rel.to_le_bytes();
    [0xE9, b[0], b[1], b[2], b[3]]
}

/// Native x86_64 dynamic recompiler for the PlayStation 2 Emotion Engine.
pub struct EeJit {
    code: CodeParts,
    enter_fn: EnterFn,
    exit_trampoline: *const u8,
    exit_interp_trampoline: *const u8,
    watch_trampoline: *const u8,
    rounds: Rounds,
    dispatch: Vec<DispatchEntry>,
    /// The empty table that compiled code looks in with [`LEAVE_EVERY_BLOCK`].
    _no_chain_dispatch: Vec<DispatchEntry>,
    /// L2 4-byte-word compiled-code bitmap (`16` x `u64` per 4 KiB page) so data
    /// writes sharing a 4 KiB page with code trigger zero false SMC invalidations.
    code_word_bitmap: Vec<u64>,
    /// Per-4KiB-page list of occupied `dispatch` slot indices for O(page) SMC invalidation.
    page_slots: Vec<Vec<u32>>,
    /// Secondary physical pages (delay slot at `0x...000` for a branch at
    /// `0x...ffc`) mapped to `(dispatch_slot, start_pc)` for SMC/DMA invalidation.
    straddle_page_slots: HashMap<usize, Vec<(u32, u32)>>,
    /// Direct `jmp rel32` caller sites keyed by target virtual PC for O(1) linking/unlinking.
    incoming_links: HashMap<u32, Vec<LinkSite>>,
    /// By block, the instructions at which a [`Group`] was refused, and where the address was.
    /// None after a second time: each access has its own test then.
    refused: HashMap<u32, Vec<(u8, Option<Region>)>>,
    ctx: Box<JitContext>,
    asm: Asm,
    cached_tlb_ctx: u64,
    cached_fast_flags: u8,
    has_uncached_blocks: bool,
    has_nonlinear_blocks: bool,
    /// Whether compiled blocks omit `stop_pc0`/`stop_pc1` debugger guard checks.
    compiled_no_stop_pc: bool,
    /// Fast approximate COP1/COP2 arithmetic and dead COP2 flag elision.
    fast_math: bool,
    stats: JitStats,
}

// SAFETY: `EeJit` owns its `CodeMemory`, dispatch table, and `JitContext` exclusively
// with no shared aliasing across threads; all raw pointers in `JitContext` are either
// to owned allocations or refreshed synchronously inside `run_slice`.
unsafe impl Send for EeJit {}

impl core::fmt::Debug for EeJit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EeJit")
            .field("code_used", &self.code.memory.used())
            .field("stats", &self.stats)
            .finish()
    }
}

impl EeJit {
    /// Allocates W^X executable code memory via `forge-jit-memory` and emits
    /// the entry/exit trampolines.
    pub fn new() -> Result<Self, String> {
        Self::with_code_parts(CODE_PARTS, CODE_PART_BYTES)
    }

    /// The same, with `count` parts of `part_len` bytes for compiled code.
    pub(crate) fn with_code_parts(count: usize, part_len: usize) -> Result<Self, String> {
        let mut code = CodeParts::new(count, part_len)
            .map_err(|e| format!("forge-jit-memory allocation failed: {e}"))?;
        let mut asm = Asm::new();
        let Trampolines {
            enter: enter_fn,
            exit: exit_trampoline,
            at_rdi,
            address: address_stub,
            vu0_direct: vu0_direct_stub,
        } = emit_trampolines(&mut code.memory, &mut asm)?;
        code.begin();
        let exit_interp_trampoline = at_rdi[EXIT_INTERP_STEP as usize];
        let watch_trampoline = at_rdi[EXIT_UNCOMPILED as usize];

        let dispatch = vec![DispatchEntry::empty(exit_interp_trampoline); DISPATCH_LEN];
        let code_word_bitmap = vec![0u64; CODE_WORD_BITMAP_WORDS];
        let mut ctx = Box::new(JitContext {
            gpr_ptr: core::ptr::null_mut(),
            ram_ptr: core::ptr::null_mut(),
            scratchpad_ptr: core::ptr::null_mut(),
            dispatch_ptr: dispatch.as_ptr(),
            code_word_bitmap_ptr: code_word_bitmap.as_ptr(),
            exit_trampoline,
            exits_at_rdi: at_rdi,
            address_stub,
            ee_ptr: core::ptr::null_mut(),
            cop1_helper: jit_cop1_helper as *const () as *const u8,
            bus_ptr: core::ptr::null_mut(),
            cop0_ptr: core::ptr::null_mut(),
            caches_ptr: core::ptr::null_mut(),
            vu0_vf_ptr: core::ptr::null_mut(),
            vu0_vi_ptr: core::ptr::null_mut(),
            vu0_acc_ptr: core::ptr::null_mut(),
            vu0_q_ptr: core::ptr::null_mut(),
            vu0_i_ptr: core::ptr::null_mut(),
            vu0_mac_ptr: core::ptr::null_mut(),
            vu0_status_ptr: core::ptr::null_mut(),
            vu0_clip_ptr: core::ptr::null_mut(),
            cop2_helper: core::ptr::null(),
            lqc2_helper: core::ptr::null(),
            sqc2_helper: core::ptr::null(),
            io_load_helper: core::ptr::null(),
            io_store_helper: core::ptr::null(),
            mfc0_helper: jit_mfc0_helper as *const () as *const u8,
            mmi_helper: jit_mmi_helper as *const () as *const u8,
            cache_helper: jit_cache_helper as *const () as *const u8,
            system_helper: jit_system_helper as *const () as *const u8,
            lane_masks: build_vu_lane_masks(),
            abs_mask: [0x7FFF_FFFF; 4],
            exp_mask: [0x7F80_0000; 4],
            ovf_guard_max: [0x7F7F_FFFE; 4],
            itof4_scale: [f32::to_bits(1.0 / 16.0); 4],
            itof12_scale: [f32::to_bits(1.0 / 4096.0); 4],
            itof15_scale: [f32::to_bits(1.0 / 32768.0); 4],
            ftoi4_scale: [f32::to_bits(16.0); 4],
            ftoi12_scale: [f32::to_bits(4096.0); 4],
            ftoi15_scale: [f32::to_bits(32768.0); 4],
            ftoi0_limit: [0x4EFF_FFFF; 4],
            ftoi4_limit: [0x4CFF_FFFF; 4],
            ftoi12_limit: [0x48FF_FFFF; 4],
            ftoi15_limit: [0x477F_FFFF; 4],
            mac_rev_lut: [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15],
            mac_to_status_lut: build_mac_to_status_lut(),
            tmp_qword: [0; 4],
            cycles: 0,
            synced_cycles: 0,
            limit: 0,
            end: 0,
            hard_cap: 0,
            stall_delta: 0,
            poll_last_cycle: 0,
            poll_phys: 0,
            poll_val: 0,
            poll_streak: 0,
            _poll_pad: 0,
            br_target: 0,
            pc: 0,
            next_pc: 0,
            exit_reason: EXIT_LIMIT,
            smc_phys: 0,
            refused_pc: 0,
            stop_pc0: u32::MAX,
            stop_pc1: u32::MAX,
            vu_mxcsr: 0xFFC0,
            tmp_addr: 0,
            in_delay_slot: 0,
            fast_ram_flags: 0,
            cu1_enabled: 0,
            cu2_enabled: 0,
            exact_limit: 0,
            cpcond0: 0,
            cop0_usable: 0,
            ei_di_enabled: 0,
            vu0_busy: VU0_RUNS,
            no_stop_pc: 1,
            vu0_call_due: 0,
            vu0_fdiv_latency: 0,
            _pad: [0; 4],
            vu0_call_addr: 0,
            vu0_fdiv_q: 0,
            vu0_call_at: 0,
            vu0_fdiv_start_at: 0,
            vu0_fdiv_ready_at: 0,
            vu0_slice: 0,
            vu0_direct_ctx: core::ptr::null_mut(),
            vu0_direct_trampoline: core::ptr::null(),
            vu0_direct_stub,
            vu0_direct_req: Vu0DirectReq::default(),
            code_page_bitmap: [0u64; CODE_BITMAP_WORDS],
            code_page_summary: [0; 2],
            code_pages: [0; RAM_PAGES + 1],
        });
        let no_chain_dispatch = if LEAVE_EVERY_BLOCK {
            vec![DispatchEntry::empty(exit_interp_trampoline); DISPATCH_LEN]
        } else {
            Vec::new()
        };
        ctx.dispatch_ptr =
            if LEAVE_EVERY_BLOCK { no_chain_dispatch.as_ptr() } else { dispatch.as_ptr() };
        ctx.code_word_bitmap_ptr = code_word_bitmap.as_ptr();

        Ok(Self {
            code,
            enter_fn,
            exit_trampoline,
            exit_interp_trampoline,
            watch_trampoline,
            rounds: Rounds::new(),
            dispatch,
            _no_chain_dispatch: no_chain_dispatch,
            code_word_bitmap,
            page_slots: vec![Vec::new(); RAM_PAGES],
            straddle_page_slots: HashMap::new(),
            incoming_links: HashMap::new(),
            refused: HashMap::new(),
            ctx,
            asm,
            cached_tlb_ctx: u64::MAX,
            cached_fast_flags: 0,
            has_uncached_blocks: false,
            has_nonlinear_blocks: false,
            compiled_no_stop_pc: true,
            fast_math: false,
            stats: JitStats::default(),
        })
    }

    /// Enables or disables fast approximate COP1/COP2 arithmetic and intra-block
    /// COP2 dead-flag elision (recompiles blocks on change).
    pub fn set_fast_math(&mut self, on: bool) {
        if self.fast_math != on {
            self.fast_math = on;
            self.invalidate_all();
        }
    }

    /// Returns whether fast approximate COP1/COP2 mode is currently enabled.
    #[must_use]
    pub const fn fast_math(&self) -> bool {
        self.fast_math
    }

    /// Installs a frame-scoped fastmem guard (no-op on x86_64).
    pub fn begin_frame_fastmem(&mut self, _arena_base: Option<*mut u8>) {}

    /// Releases any frame-scoped fastmem guard (no-op on x86_64).
    pub fn end_frame_fastmem(&mut self) {}

    /// Runs `f` inside a frame FP-control scope (no-op on x86_64).
    #[inline]
    pub fn with_vu_fpcr_scope<R>(_active: bool, f: impl FnOnce() -> R) -> R {
        f()
    }

    /// Returns diagnostic statistics accumulated by this JIT instance.
    #[must_use]
    pub const fn stats(&self) -> JitStats {
        let mut stats = self.stats;
        stats.rounds_proven = self.rounds.proven;
        stats.round_cycles = self.rounds.skipped;
        stats
    }

    /// Discards all compiled blocks and resets the code cache (preserving the
    /// entry/exit trampolines).
    pub fn invalidate_all(&mut self) {
        self.code.memory.reset();
        let Trampolines {
            enter: enter_fn,
            exit: exit_trampoline,
            at_rdi,
            address: address_stub,
            vu0_direct: vu0_direct_stub,
        } = emit_trampolines(&mut self.code.memory, &mut self.asm)
            .expect("trampolines fit in code cache");
        self.code.begin();
        self.watch_trampoline = at_rdi[EXIT_UNCOMPILED as usize];
        self.enter_fn = enter_fn;
        self.exit_trampoline = exit_trampoline;
        self.exit_interp_trampoline = at_rdi[EXIT_INTERP_STEP as usize];
        self.ctx.exits_at_rdi = at_rdi;
        self.ctx.address_stub = address_stub;
        self.ctx.vu0_direct_stub = vu0_direct_stub;
        self.ctx.exit_trampoline = exit_trampoline;
        self.dispatch.fill(DispatchEntry::empty(self.exit_interp_trampoline));
        for slots in &mut self.page_slots {
            slots.clear();
        }
        self.straddle_page_slots.clear();
        self.incoming_links.clear();
        self.refused.clear();
        self.rounds.clear();
        for (w, bits) in self.ctx.code_page_bitmap.iter().enumerate() {
            let mut b = *bits;
            while b != 0 {
                let page = (w << 6) | (b.trailing_zeros() as usize);
                self.code_word_bitmap[page * 16..page * 16 + 16].fill(0);
                b &= b - 1;
            }
        }
        self.ctx.code_page_bitmap.fill(0);
        self.ctx.code_page_summary = [0; 2];
        self.ctx.code_pages.fill(0);
        self.ctx.poll_last_cycle = 0;
        self.ctx.poll_phys = 0;
        self.ctx.poll_val = 0;
        self.ctx.poll_streak = 0;
        self.cached_tlb_ctx = u64::MAX;
        self.has_uncached_blocks = false;
        self.has_nonlinear_blocks = false;
        self.stats.full_flushes += 1;
    }

    /// Updates cached fastmem TLB flags when `fast_tlb_key()` changes, flushing
    /// the code cache only if an existing compiled block's virtual-to-physical
    /// fetch mapping could have changed.
    #[inline]
    fn sync_tlb_context(&mut self, cop0: &Cop0) {
        let tlb_ctx = cop0.fast_tlb_key();
        if tlb_ctx == self.cached_tlb_ctx {
            return;
        }
        let new_flags = cop0.fast_ram_flags();
        if self.cached_tlb_ctx != u64::MAX {
            // Blocks have it built in whether user addresses are RAM.
            let kuseg_changed = ((self.cached_fast_flags ^ new_flags) & FAST_KUSEG_RAM) != 0;
            let uncached_lost = self.has_uncached_blocks
                && (self.cached_fast_flags & FAST_UNCACHED_RAM) != 0
                && (new_flags & FAST_UNCACHED_RAM) == 0;
            if self.has_nonlinear_blocks || kuseg_changed || uncached_lost {
                self.invalidate_all();
            }
        }
        self.cached_tlb_ctx = tlb_ctx;
        self.cached_fast_flags = new_flags;
    }

    /// Invalidates all compiled blocks residing on physical 4 KiB page `page`.
    fn invalidate_page(&mut self, page: usize) {
        if page >= RAM_PAGES {
            return;
        }
        let word = page >> 6;
        let bit = 1u64 << (page & 63);
        if (self.ctx.code_page_bitmap[word] & bit) == 0 {
            return;
        }
        self.ctx.code_page_bitmap[word] &= !bit;
        self.ctx.code_pages[page] = 0;
        if self.ctx.code_page_bitmap[word] == 0 {
            self.ctx.code_page_summary[word >> 6] &= !(1u64 << (word & 63));
        }
        self.code_word_bitmap[page * 16..page * 16 + 16].fill(0);
        let mut slots = core::mem::take(&mut self.page_slots[page]);
        for &slot in &slots {
            let entry = self.dispatch[slot as usize];
            if (entry.page_and_len & 0xFFFF) as usize == page {
                self.dispatch[slot as usize] = DispatchEntry::empty(self.exit_interp_trampoline);
                self.refused.remove(&entry.pc);
                if entry.pc != u32::MAX && self.is_block(entry.code) {
                    self.unlink_pc(entry.pc);
                }
            }
        }
        slots.clear();
        self.page_slots[page] = slots;
        if let Some(extra) = self.straddle_page_slots.remove(&page) {
            for (slot, expected_pc) in extra {
                let entry = self.dispatch[slot as usize];
                if entry.pc == expected_pc {
                    self.dispatch[slot as usize] =
                        DispatchEntry::empty(self.exit_interp_trampoline);
                    self.refused.remove(&entry.pc);
                    if entry.pc != u32::MAX && self.is_block(entry.code) {
                        self.unlink_pc(entry.pc);
                    }
                }
            }
        }
        self.stats.page_invalidations += 1;
    }

    /// Whether waits are skipped.
    #[cfg(test)]
    pub fn set_skip_rounds(&mut self, on: bool) {
        self.rounds.enabled = on;
    }

    /// Links all direct `jmp rel32` caller sites targeting `pc` to its block.
    fn link_pc(&mut self, pc: u32, ptr: *const u8) {
        if let Some(sites) = self.incoming_links.get(&pc) {
            for &ls in sites {
                let patch = make_jmp_rel32(ls.site, ptr);
                // SAFETY: Nothing executes inside `self.code` here, and `ls.site` is a valid
                // 5-byte `jmp rel32` site in `self.code`.
                unsafe {
                    let _ = self.code.memory.patch(ls.site, &patch);
                }
            }
        }
    }

    /// Makes compiled code leave at `pc`, where the program waits.
    fn watch(&mut self, pc: u32) {
        let slot = ((pc >> 2) & DISPATCH_MASK) as usize;
        let entry = self.dispatch[slot];
        if entry.pc == pc && self.is_block(entry.code) {
            self.rounds.set_code(pc, entry.code);
            self.dispatch[slot].code = self.watch_trampoline;
            self.unlink_pc(pc);
        }
    }

    /// Skips the rounds of a wait at a watched address, and gives the block to go on with.
    fn arrive<B: EeBus>(
        &mut self,
        ee: &mut Ee,
        bus: &mut B,
        slot: usize,
        limit: Cycle,
    ) -> *const u8 {
        let code = self.rounds.code(ee.pc);
        let ram = bus.fast_ram_mut().unwrap_or_default();
        let words = &self.code_word_bitmap;
        let is_code = |quad: u32| (words[quad as usize >> 4] >> ((quad & 15) * 4)) & 15 != 0;
        match self.rounds.arrived(ee, ram, limit, is_code) {
            Arrival::Skip(0) => {}
            Arrival::Skip(cycles) => {
                ee.cop0.tick_random_n(cycles);
                ee.tick_cycles(cycles);
            }
            Arrival::Leave(code) => {
                self.dispatch[slot].code = code;
                self.link_pc(ee.pc, code);
            }
        }
        code.expect("a watched address")
    }

    /// Forgets the block at `pc`, if there is one.
    fn drop_block(&mut self, pc: u32) {
        let slot = ((pc >> 2) & DISPATCH_MASK) as usize;
        let entry = self.dispatch[slot];
        if entry.pc != pc {
            return;
        }
        let slots = &mut self.page_slots[(entry.page_and_len & 0xFFFF) as usize];
        if let Some(n) = slots.iter().position(|&s| s as usize == slot) {
            slots.swap_remove(n);
        }
        self.dispatch[slot] = DispatchEntry::empty(self.exit_interp_trampoline);
        self.unlink_pc(pc);
    }

    /// Forgets the blocks of a part of the code memory that is filled anew.
    fn drop_part(&mut self, old: &Dropped) {
        for pc in &old.targets {
            if let Some(sites) = self.incoming_links.get_mut(pc) {
                sites.retain(|s| !old.contains(s.site));
                if sites.is_empty() {
                    self.incoming_links.remove(pc);
                }
            }
        }
        for &(pc, code) in &old.blocks {
            let slot = ((pc >> 2) & DISPATCH_MASK) as usize;
            let entry = self.dispatch[slot];
            let is_watched = entry.code == self.watch_trampoline;
            let now = if is_watched { self.rounds.code(pc) } else { None }.unwrap_or(entry.code);
            if entry.pc == pc && now == code {
                self.drop_block(pc);
                self.stats.blocks_dropped += 1;
            }
        }
        self.stats.parts_dropped += 1;
    }

    /// Unlinks all direct `jmp rel32` caller sites targeting `pc` back to
    /// their `lbl_uncompiled` fallback.
    fn unlink_pc(&mut self, pc: u32) {
        if let Some(sites) = self.incoming_links.get(&pc) {
            for &ls in sites {
                let bytes = make_jmp_rel32(ls.site, ls.fallback);
                // SAFETY: `EeJit` is not executing compiled code during
                // invalidation or block installation, and `ls.site`/`ls.fallback`
                // are valid offsets inside append-only `self.code`.
                unsafe {
                    let _ = self.code.memory.patch(ls.site, &bytes);
                }
            }
        }
    }

    /// Checks and clears DMA-dirtied physical RAM pages from `bus` in O(1) when
    /// none overlap compiled code pages, invalidating only overlapping pages.
    #[inline]
    fn flush_dma_dirty_pages<B: EeBus>(&mut self, bus: &mut B) {
        if !bus.has_dirty_ram_pages() {
            return;
        }
        let summary = bus.dirty_ram_summary();
        let overlap0 = summary[0] & self.ctx.code_page_summary[0];
        let overlap1 = summary[1] & self.ctx.code_page_summary[1];
        if (overlap0 | overlap1) == 0 {
            bus.clear_dirty_ram_pages();
            return;
        }
        let mut dirty = [0u64; CODE_BITMAP_WORDS];
        if bus.take_dirty_ram_pages(&mut dirty) {
            for (half, mut bits) in [overlap0, overlap1].into_iter().enumerate() {
                let base = half * 64;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let w = base + tz;
                    let mut overlap = dirty[w] & self.ctx.code_page_bitmap[w];
                    while overlap != 0 {
                        let ptz = overlap.trailing_zeros() as usize;
                        let page = (w << 6) | ptz;
                        self.invalidate_page(page);
                        self.stats.dma_invalidations += 1;
                        overlap &= overlap - 1;
                    }
                    bits &= bits - 1;
                }
            }
        }
    }

    /// Invalidates any compiled blocks on 4 KiB pages marked dirty in `dirty`
    /// (called when EE DMA writes into 32 MiB EE Main RAM).
    pub fn invalidate_dirty_pages(&mut self, dirty: &[u64; CODE_BITMAP_WORDS]) {
        for (half, mut bits) in self.ctx.code_page_summary.into_iter().enumerate() {
            let base = half * 64;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let w = base + tz;
                let mut overlap = dirty[w] & self.ctx.code_page_bitmap[w];
                while overlap != 0 {
                    let ptz = overlap.trailing_zeros() as usize;
                    let page = (w << 6) | ptz;
                    self.invalidate_page(page);
                    self.stats.dma_invalidations += 1;
                    overlap &= overlap - 1;
                }
                bits &= bits - 1;
            }
        }
    }

    /// Interprets one instruction and drops the compiled code that it wrote to. The bus
    /// does not mark pages for the stores of the interpreter.
    fn interpret_one<B: EeBus>(&mut self, ee: &mut Ee, bus: &mut B) {
        let _ = self.interpret_one_checked(ee, bus);
    }

    /// Executes one instruction via the interpreter, invalidating any overwritten
    /// code page and flushing DMA dirty pages, and returns whether DMA dirtied RAM.
    fn interpret_one_checked<B: EeBus>(&mut self, ee: &mut Ee, bus: &mut B) -> bool {
        self.rounds.interrupted();
        let mut store = LastStore::default();
        ee.step_observed(bus, &mut store);
        self.stats.interp_steps += 1;
        if store.words().any(|w| (self.code_word_bitmap[w >> 6] >> (w & 63)) & 1 != 0) {
            self.invalidate_page(store.phys as usize >> 12);
        }
        let dma_wrote = bus.has_dirty_ram_pages();
        self.flush_dma_dirty_pages(bus);
        dma_wrote
    }

    /// Finishes the remaining instructions of a compiled block that exited
    /// mid-block for a cache-only reason (`EXIT_REFUSED` or `EXIT_SMC`), so
    /// block-boundary cycle accounting, I/O poll tracking, and slice exits match
    /// a run whose code cache did not trigger that mid-block exit.
    #[allow(clippy::too_many_arguments)]
    fn finish_split_block<B: EeBus>(
        &mut self,
        ee: &mut Ee,
        bus: &mut B,
        block_pc: u32,
        orig_len: u32,
        target: Cycle,
        stop_pc0: u32,
        stop_pc1: u32,
        limit: &mut Cycle,
        next_limit_and_sync: &mut impl FnMut(&mut Cop0, &mut B) -> Cycle,
    ) {
        enum SplitIo {
            None,
            Store,
            OtherLoad,
            FastTimerLoad(u32, u32, Cycle),
            PollableStatusLoad(u32, usize),
        }

        let block_bytes = orig_len.wrapping_mul(4);
        let block_end = block_pc.wrapping_add(block_bytes);
        let at_stop = |pc: u32| pc != u32::MAX && (pc == stop_pc0 || pc == stop_pc1);
        for _ in 0..orig_len {
            if at_stop(ee.pc) || ee.cop0.interrupt_pending() {
                break;
            }
            if !ee.in_delay_slot && ee.pc.wrapping_sub(block_pc) >= block_bytes {
                break;
            }
            let prev_pc = ee.pc;
            let prev_at = ee.at;
            let was_ds = ee.in_delay_slot;
            let prev_word = translate_fetch_ram(&ee.cop0, prev_pc)
                .and_then(|from| bus.fast_ram()?.get(from as usize..)?.first_chunk())
                .map(|&bytes| Word(u32::from_le_bytes(bytes)));
            let split_io = prev_word.map_or(SplitIo::None, |w| {
                let (is_store, align_mask) = match w.op() {
                    op::LB | op::LBU => (false, 0u32),
                    op::LH | op::LHU => (false, 1),
                    op::LW | op::LWU | op::LWC1 => (false, 3),
                    op::LD => (false, 7),
                    op::LQ | op::LQC2 => (false, 15),
                    op::SB => (true, 0),
                    op::SH => (true, 1),
                    op::SW | op::SWC1 => (true, 3),
                    op::SD => (true, 7),
                    op::SQ | op::SQC2 => (true, 15),
                    _ => return SplitIo::None,
                };
                let vaddr = (ee.gpr[w.rs()].lo as u32).wrapping_add_signed(w.simm());
                if (vaddr & align_mask) != 0 {
                    return SplitIo::None;
                }
                let access = if is_store { AccessKind::Store } else { AccessKind::Load };
                match ee.cop0.translate(vaddr, access) {
                    Ok(Translation::Physical { phys, .. })
                        if (0x1000_0000..0x1200_2000).contains(&phys) =>
                    {
                        if is_store {
                            SplitIo::Store
                        } else if matches!(w.op(), op::LW | op::LWU) {
                            if let Some((v, next_tick)) = bus.fast_read32_io(phys, prev_at) {
                                SplitIo::FastTimerLoad(phys, v, next_tick)
                            } else if is_pollable_ee_status_reg(phys) {
                                SplitIo::PollableStatusLoad(phys, w.rt())
                            } else {
                                SplitIo::OtherLoad
                            }
                        } else {
                            SplitIo::OtherLoad
                        }
                    }
                    Ok(Translation::Scratchpad { .. }) if scratchpad::direct_ptr(bus).is_null() => {
                        if is_store {
                            SplitIo::Store
                        } else {
                            SplitIo::OtherLoad
                        }
                    }
                    _ => SplitIo::None,
                }
            });
            let before = bus.jit_signal_state();
            let dma_wrote = self.interpret_one_checked(ee, bus);
            let step_cycles = ee.at.saturating_sub(prev_at);
            let after = bus.jit_signal_state();
            *limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));

            // Mirror `jit_io_load_helper` / `jit_io_store_helper` poll tracking when
            // the instruction completed normally (no exception).
            let mut store_goes_on = true;
            if ee.in_delay_slot || ee.pc == prev_pc.wrapping_add(4) || was_ds {
                match split_io {
                    SplitIo::None => {}
                    SplitIo::Store => {
                        self.ctx.poll_streak = 0;
                        if after.1 != before.1 {
                            store_goes_on = self.ctx.goes_on_to(after.1, prev_at);
                        }
                    }
                    SplitIo::OtherLoad => {
                        self.ctx.poll_streak = 0;
                    }
                    SplitIo::FastTimerLoad(phys, v, next_tick) if step_cycles == 1 => {
                        let ctx = &mut *self.ctx;
                        if phys == ctx.poll_phys
                            && v == ctx.poll_val
                            && prev_at.saturating_sub(ctx.poll_last_cycle) <= 1024
                        {
                            ctx.poll_streak = ctx.poll_streak.saturating_add(1);
                        } else {
                            ctx.poll_phys = phys;
                            ctx.poll_val = v;
                            ctx.poll_streak = 1;
                        }
                        ctx.poll_last_cycle = prev_at;
                        if ctx.poll_streak >= 6
                            && ctx.exact_limit == 0
                            && ctx.no_stop_pc != 0
                            && next_tick > prev_at + 64
                            && ctx.limit > prev_at + 64
                        {
                            let skip_to = next_tick.min(ctx.limit);
                            if skip_to > prev_at + 32 {
                                let delta = skip_to - prev_at;
                                ee.cop0.tick_random_n(delta);
                                ee.tick_cycles(delta);
                                ctx.poll_streak = 0;
                            }
                        }
                    }
                    SplitIo::FastTimerLoad(..) => {
                        self.ctx.poll_streak = 0;
                    }
                    SplitIo::PollableStatusLoad(phys, rt) => {
                        if after != before || dma_wrote {
                            self.ctx.poll_streak = 0;
                        } else {
                            let v = if rt != 0 { ee.gpr[rt].lo as u32 } else { 0 };
                            let ctx = &mut *self.ctx;
                            if phys == ctx.poll_phys
                                && v == ctx.poll_val
                                && prev_at.saturating_sub(ctx.poll_last_cycle) <= 512
                            {
                                ctx.poll_streak = ctx.poll_streak.saturating_add(1);
                            } else {
                                ctx.poll_phys = phys;
                                ctx.poll_val = v;
                                ctx.poll_streak = 1;
                            }
                            ctx.poll_last_cycle = prev_at;
                            if ctx.poll_streak >= 3
                                && ctx.exact_limit == 0
                                && ctx.no_stop_pc != 0
                                && ctx.limit > prev_at + 64
                            {
                                let delta = ctx.limit - prev_at;
                                ee.cop0.tick_random_n(delta);
                                ee.tick_cycles(delta);
                                ctx.poll_streak = 0;
                            }
                        }
                    }
                }
            }

            if was_ds {
                break;
            }
            if !ee.in_delay_slot && (ee.pc != prev_pc.wrapping_add(4) || ee.pc == block_end) {
                break;
            }
            let io_load_signal_exit =
                matches!(split_io, SplitIo::OtherLoad | SplitIo::PollableStatusLoad(..))
                    && after != before;
            if io_load_signal_exit
                || !store_goes_on
                || after.0 != before.0
                || step_cycles > 1
                || (after.1 != before.1 && ee.at >= *limit)
            {
                break;
            }
        }
    }

    /// Runs the Emotion Engine using compiled x86_64 blocks up to `target` or
    /// the dynamic deadline returned by `next_limit_and_sync`, matching
    /// [`Ee::run_slice`] bit-for-bit.
    pub fn run_slice<B: EeBus>(
        &mut self,
        ee: &mut Ee,
        target: Cycle,
        stop_pc0: u32,
        stop_pc1: u32,
        bus: &mut B,
        mut next_limit_and_sync: impl FnMut(&mut Cop0, &mut B) -> Cycle,
    ) -> Cycle {
        // `u32::MAX` means no stop, also when the program jumps there.
        let at_stop = |pc: u32| pc != u32::MAX && (pc == stop_pc0 || pc == stop_pc1);
        let mut limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
        if ee.at >= limit {
            return ee.at;
        }

        let started = ee.at;
        self.rounds.interrupted();

        // Refresh fastmem TLB flags only when TLB/ASID/ERL changes, keeping compiled
        // blocks whenever their virtual->physical fetch windows remain 1:1 linear.
        self.sync_tlb_context(&ee.cop0);

        // Toggle debugger stop-PC guard codegen only when entering/leaving `--until-pc` mode.
        let no_stop_pc = stop_pc0 == u32::MAX && stop_pc1 == u32::MAX;
        if no_stop_pc != self.compiled_no_stop_pc {
            self.invalidate_all();
            self.compiled_no_stop_pc = no_stop_pc;
        }

        // Flush any pages dirtied by DMA or bus writes since the last JIT entry.
        self.flush_dma_dirty_pages(bus);

        // Fall back to exact interpreter when caches are enabled or no fast RAM slice exists.
        if ee.cop0.icache_enabled() || ee.cop0.dcache_enabled() || bus.fast_ram().is_none() {
            return ee.run_slice(target, stop_pc0, stop_pc1, bus, next_limit_and_sync);
        }

        // Hoist slice-invariant helper pointers and stop-PC guards outside the hot loop.
        {
            let ctx = &mut *self.ctx;
            ctx.cop2_helper = jit_cop2_helper::<B> as *const () as *const u8;
            ctx.lqc2_helper = jit_lqc2_helper::<B> as *const () as *const u8;
            ctx.sqc2_helper = jit_sqc2_helper::<B> as *const () as *const u8;
            ctx.io_load_helper = jit_io_load_helper::<B> as *const () as *const u8;
            ctx.io_store_helper = jit_io_store_helper::<B> as *const () as *const u8;
            ctx.stop_pc0 = stop_pc0;
            ctx.stop_pc1 = stop_pc1;
            ctx.no_stop_pc = u8::from(no_stop_pc);
            ctx.poll_last_cycle = 0;
            ctx.poll_phys = 0;
            ctx.poll_val = 0;
            ctx.poll_streak = 0;
        }

        loop {
            if ee.at >= limit || at_stop(ee.pc) {
                break;
            }

            // Interrupts, delay-slot resumes, or unaligned PCs step cleanly via the interpreter.
            if ee.cop0.interrupt_pending() || ee.in_delay_slot || (ee.pc & 3) != 0 {
                self.interpret_one(ee, bus);
                limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                continue;
            }

            // Re-check COP0 TLB/ASID/ERL context if an earlier interpreter step mutated it.
            if ee.cop0.fast_tlb_key() != self.cached_tlb_ctx {
                if ee.cop0.icache_enabled() || ee.cop0.dcache_enabled() {
                    return ee.run_slice(target, stop_pc0, stop_pc1, bus, next_limit_and_sync);
                }
                self.sync_tlb_context(&ee.cop0);
            }

            let is_kernel = ee.cop0.privilege() == Privilege::Kernel;
            let pc = ee.pc;
            let priv_fault = (pc & 0x8000_0000) != 0 && !is_kernel;
            let near_stop = (stop_pc0 != u32::MAX && stop_pc0.wrapping_sub(pc) < STOP_PC_GUARD)
                || (stop_pc1 != u32::MAX && stop_pc1.wrapping_sub(pc) < STOP_PC_GUARD);
            if priv_fault || near_stop {
                self.interpret_one(ee, bus);
                limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                continue;
            }
            // Compute tight cycle cap including COP0 Count/Compare timer event.
            let timer_ev = ee.cop0.timer.next_event();
            let hard_cap = target.min(timer_ev);
            let jit_limit = limit.min(timer_ev);
            if ee.at >= jit_limit {
                self.interpret_one(ee, bus);
                limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                continue;
            }
            // Enforce exact cycle cap only near frame/test `target`, COP0 timer IRQ,
            // or debugger `stop_pc`; normal soft peripheral slices allow a single
            // basic block to finish without thrashing into single-step interpreter.
            let exact_limit = stop_pc0 != u32::MAX
                || stop_pc1 != u32::MAX
                || jit_limit.saturating_add(MAX_BLOCK_INSNS as u64) > hard_cap;

            let slot = ((pc >> 2) & DISPATCH_MASK) as usize;
            let entry = self.dispatch[slot];
            let (code_ptr, block_len) = if entry.pc == pc && !entry.code.is_null() {
                if entry.code == self.exit_interp_trampoline {
                    self.interpret_one(ee, bus);
                    limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                    continue;
                }
                let code = if entry.code == self.watch_trampoline {
                    let limit = if no_stop_pc { jit_limit } else { ee.at };
                    let code = self.arrive(ee, bus, slot, limit);
                    if ee.at >= jit_limit {
                        continue;
                    }
                    code
                } else {
                    entry.code
                };
                (code, u64::from(entry.page_and_len >> 16))
            } else {
                match self.compile_block(ee, pc, bus) {
                    Some((ptr, len)) => (ptr, u64::from(len)),
                    None => {
                        self.stats.compile_none += 1;
                        self.interpret_one(ee, bus);
                        limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                        continue;
                    }
                }
            };

            // Past `ctx.limit` compiled code leaves after one block, and this one has to fit.
            if exact_limit && ee.at.saturating_add(block_len) > jit_limit {
                self.stats.exit_near_limit += 1;
                while ee.at < jit_limit && !at_stop(ee.pc) {
                    self.interpret_one(ee, bus);
                    if target.min(next_limit_and_sync(&mut ee.cop0, bus)) < limit {
                        break;
                    }
                }
                limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                continue;
            }

            // Acquire raw RAM and scratchpad pointers for the synchronous JIT call.
            let scratchpad_ptr = scratchpad::direct_ptr(bus);
            self.ctx.set_vu0_pointers(bus);
            let ram_ptr = {
                let Some(ram) = bus.fast_ram_mut() else {
                    return ee.run_slice(target, stop_pc0, stop_pc1, bus, next_limit_and_sync);
                };
                if ram.len() < RAM_LEN {
                    return ee.run_slice(target, stop_pc0, stop_pc1, bus, next_limit_and_sync);
                }
                ram.as_mut_ptr()
            };

            let start_cycles = ee.at;

            {
                let ctx = &mut *self.ctx;
                // Compiled code reaches the other registers from this pointer as well.
                let ee_ptr: *mut Ee = &mut *ee;
                // SAFETY: a field of `ee`.
                ctx.gpr_ptr = unsafe { &raw mut (*ee_ptr).gpr }.cast();
                ctx.ram_ptr = ram_ptr;
                ctx.scratchpad_ptr = scratchpad_ptr;
                ctx.ee_ptr = ee_ptr;
                ctx.bus_ptr = (bus as *mut B).cast::<()>();
                ctx.cop0_ptr = (&mut ee.cop0) as *mut Cop0;
                ctx.caches_ptr = (&mut ee.caches) as *mut Caches;
                ctx.cycles = start_cycles;
                ctx.synced_cycles = start_cycles;
                ctx.hard_cap = hard_cap;
                ctx.set_end(jit_limit);
                ctx.stall_delta = 0;
                ctx.pc = pc;
                ctx.next_pc = ee.next_pc;
                ctx.in_delay_slot = 0;
                ctx.vu0_fdiv_ready_at = 0;
                ctx.exit_reason = EXIT_LIMIT;
                ctx.smc_phys = 0;
                ctx.fast_ram_flags = self.cached_fast_flags;
                ctx.set_status_flags(&ee.cop0);
                ctx.cpcond0 = u8::from(ee.cop0.cpcond0);
            }

            self.stats.entries += 1;
            let ctx_ptr: *mut JitContext = &mut *self.ctx;
            // SAFETY: `enter_fn` and `code_ptr` are valid x86_64 machine code in
            // `self.code` (W^X executable view), and all pointers inside `ctx_ptr`
            // remain uniquely borrowed and valid until `enter_fn` returns synchronously.
            unsafe {
                (self.enter_fn)(ctx_ptr, code_ptr);
            }

            self.ctx.run_vu0_call(bus);

            // Flush architectural state and exact COP0 Count/Random/Perf deltas back to `ee`.
            let delta = self.ctx.cycles.saturating_sub(self.ctx.synced_cycles);
            ee.pc = self.ctx.pc;
            ee.next_pc = self.ctx.next_pc;
            ee.in_delay_slot = self.ctx.in_delay_slot != 0;
            ee.gpr[0] = Reg128::ZERO;
            ee.at = self.ctx.synced_cycles;
            if delta > 0 {
                ee.cop0.tick_random_n(delta);
                ee.tick_cycles(delta);
            }
            if self.ctx.exit_reason == EXIT_UNCOMPILED && self.rounds.code(ee.pc).is_some() {
                if self.ctx.end != jit_limit {
                    limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                }
                self.stats.exit_uncompiled += 1;
                continue;
            }
            self.flush_dma_dirty_pages(bus);
            // Compiled code may have moved the limit ([`JitContext::follow_machine`]).
            limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
            let jit_limit = self.ctx.end.min(limit);

            match self.ctx.exit_reason {
                EXIT_LIMIT => {
                    self.stats.exit_limit += 1;
                }
                EXIT_UNCOMPILED => {
                    self.stats.exit_uncompiled += 1;
                }
                EXIT_NEAR_LIMIT => {
                    self.stats.exit_near_limit += 1;
                    while ee.at < jit_limit && !at_stop(ee.pc) {
                        self.interpret_one(ee, bus);
                        if target.min(next_limit_and_sync(&mut ee.cop0, bus)) < limit {
                            break;
                        }
                    }
                    limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                }
                EXIT_INTERP_STEP => {
                    self.stats.exit_interp_step += 1;
                    self.stats.last_slow_pc = ee.pc;
                    if let Some(phys) = translate_fetch_ram(&ee.cop0, ee.pc)
                        && let Some(ram) = bus.fast_ram()
                        && (phys as usize) + 4 <= ram.len()
                    {
                        let off = phys as usize;
                        self.stats.last_slow_word = u32::from_le_bytes([
                            ram[off],
                            ram[off + 1],
                            ram[off + 2],
                            ram[off + 3],
                        ]);
                    } else {
                        self.stats.last_slow_word = 0;
                    }
                    if ee.at < jit_limit && !at_stop(ee.pc) {
                        self.interpret_one(ee, bus);
                    }
                    limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                }
                EXIT_REFUSED => {
                    let block = self.ctx.refused_pc;
                    let block_slot = ((block >> 2) & DISPATCH_MASK) as usize;
                    let orig_entry = self.dispatch[block_slot];
                    let orig_len =
                        if orig_entry.pc == block { orig_entry.page_and_len >> 16 } else { 0 };
                    let at = (ee.pc.wrapping_sub(block) >> 2) as u8;
                    let word = translate_fetch_ram(&ee.cop0, ee.pc)
                        .and_then(|from| bus.fast_ram()?.get(from as usize..)?.first_chunk())
                        .map(|&bytes| Word(u32::from_le_bytes(bytes)));
                    let region = word.and_then(|w| {
                        let address = (ee.gpr[w.rs()].lo as u32).wrapping_add_signed(w.simm());
                        Region::of(address, ee.pc)
                    });
                    let seen = self.refused.entry(block).or_default();
                    match seen.iter_mut().find(|(n, _)| *n == at) {
                        Some((_, region)) => *region = None,
                        None => seen.push((at, region)),
                    }
                    self.drop_block(block);
                    self.stats.groups_refused += 1;
                    if at > 0 && orig_len > 0 {
                        self.finish_split_block(
                            ee,
                            bus,
                            block,
                            orig_len,
                            target,
                            stop_pc0,
                            stop_pc1,
                            &mut limit,
                            &mut next_limit_and_sync,
                        );
                    }
                }
                EXIT_SMC => {
                    let phys = self.ctx.smc_phys as usize;
                    let block = self.ctx.refused_pc;
                    let block_slot = ((block >> 2) & DISPATCH_MASK) as usize;
                    let orig_entry = self.dispatch[block_slot];
                    let orig_len =
                        if orig_entry.pc == block { orig_entry.page_and_len >> 16 } else { 0 };
                    let was_ds = ee.in_delay_slot;
                    let prev_pc = ee.pc;
                    let block_end = block.wrapping_add(orig_len.wrapping_mul(4));
                    self.stats.smc_hits += 1;
                    self.invalidate_page(phys >> 12);
                    self.interpret_one(ee, bus);
                    limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                    if !was_ds
                        && orig_len > 0
                        && (ee.in_delay_slot
                            || (ee.pc == prev_pc.wrapping_add(4) && ee.pc != block_end))
                    {
                        self.finish_split_block(
                            ee,
                            bus,
                            block,
                            orig_len,
                            target,
                            stop_pc0,
                            stop_pc1,
                            &mut limit,
                            &mut next_limit_and_sync,
                        );
                    }
                }
                _ => {
                    limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                }
            }
        }
        if ee.at - started >= WAIT_SLICE
            && self.rounds.looks()
            && let Some(ram) = bus.fast_ram()
            && let Some(pc) = self.rounds.stopped(ee, ram)
        {
            self.watch(pc);
        }
        ee.at
    }

    /// Translates `pc` into physical EE main RAM and compiles a basic block
    /// starting at `pc`. Returns `None` if `pc` is not in main RAM (e.g. BIOS
    /// ROM or scratchpad) or if the very first instruction is not inlineable.
    fn compile_block<B: EeBus>(
        &mut self,
        ee: &mut Ee,
        start_pc: u32,
        bus: &B,
    ) -> Option<(*const u8, u16)> {
        let phys_start = translate_fetch_ram(&ee.cop0, start_pc)?;
        let ram = bus.fast_ram()?;
        if (phys_start as usize) + 4 > ram.len() {
            return None;
        }
        let phys_page = (phys_start as usize) >> 12;
        if phys_page >= RAM_PAGES {
            return None;
        }
        // Track whether this block relies on uncached or non-linear TLB fetch mapping.
        if start_pc < RAM_LEN as u32 {
            if (self.cached_fast_flags & FAST_KUSEG_RAM) == 0 || phys_start != start_pc {
                self.has_nonlinear_blocks = true;
            }
        } else if start_pc >= 0x2000_0000 && start_pc < 0x2000_0000 + RAM_LEN as u32 {
            if (self.cached_fast_flags & FAST_UNCACHED_RAM) != 0
                && phys_start == start_pc - 0x2000_0000
            {
                self.has_uncached_blocks = true;
            } else {
                self.has_nonlinear_blocks = true;
            }
        } else if !(0x8000_0000..0xC000_0000).contains(&start_pc) {
            self.has_nonlinear_blocks = true;
        }

        if let Some(old) = self.code.make_room() {
            self.drop_part(&old);
        }

        let page_end_off = ((phys_start as usize) & !0x0FFF) + 0x1000;
        let max_words = ((page_end_off - (phys_start as usize)) / 4).min(MAX_BLOCK_INSNS);
        if max_words == 0 {
            return None;
        }

        // Read raw words for this block (staying inside a single 4 KiB page so
        // SMC invalidation is strictly single-page!).
        let mut words = [0u32; MAX_BLOCK_INSNS];
        for (i, slot) in words.iter_mut().enumerate().take(max_words) {
            let off = (phys_start as usize) + i * 4;
            *slot = u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
        }

        // Special-case pure 2-instruction idle self-loops (`beq $0,$0,-1; nop`
        // or `j self; nop`) for O(1) fast-forward right inside the JIT!
        if max_words >= 2
            && words[1] == 0
            && (words[0] == 0x1000_FFFF
                || words[0] == (0x0800_0000 | ((start_pc >> 2) & 0x03FF_FFFF)))
        {
            self.asm.clear();
            let lbl_near = self.asm.new_label();
            // If r13 + 2 > end, exit near-limit to let interpreter finish 1 cycle.
            self.asm.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_END);
            self.asm.lea_mem(Reg::Rax, Reg::R13, 2);
            self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
            self.asm.jcc(Cc::A, lbl_near);
            // rax = (end - r13) & !1; r13 += rax
            self.asm.mov_rr64(Reg::Rax, Reg::Rcx);
            self.asm.sub_rr64(Reg::Rax, Reg::R13);
            self.asm.and_ri64(Reg::Rax, !1);
            self.asm.add_rr64(Reg::R13, Reg::Rax);
            emit_exit_at(&mut self.asm, start_pc, EXIT_LIMIT);

            self.asm.bind(lbl_near);
            emit_exit_at(&mut self.asm, start_pc, EXIT_NEAR_LIMIT);

            return self.install_block(
                start_pc,
                phys_start,
                phys_page,
                2,
                phys_start,
                2,
                None,
                &[],
            );
        }

        // Special-case pure 2-instruction `bc0f -1; nop` / `bc0t -1; nop` DMA
        // wait loops (`0x4100_FFFF` / `0x4101_FFFF` / likely variants): since
        // `CPCOND0` cannot change without exiting the EE slice, O(1) fast-forward
        // `r13` straight to `end` when looping, or chain directly to `start_pc + 8`!
        if max_words >= 2
            && words[1] == 0
            && (words[0] == 0x4100_FFFF
                || words[0] == 0x4101_FFFF
                || words[0] == 0x4102_FFFF
                || words[0] == 0x4103_FFFF)
        {
            let is_bc0t = (words[0] & 0x0001_0000) != 0;
            let is_likely = (words[0] & 0x0002_0000) != 0;
            self.asm.clear();
            let mut pending_links: Vec<PendingLink> = Vec::new();
            let lbl_exit_loop = self.asm.new_label();
            let lbl_near = self.asm.new_label();
            self.asm.test_mi8(Reg::Rbp, OFF_CPCOND0, 1);
            // Jump out of spin loop when condition is NOT satisfied.
            self.asm.jcc(if is_bc0t { Cc::E } else { Cc::Ne }, lbl_exit_loop);
            // Spinning: if r13 + 2 > end, exit near-limit to let interpreter finish 1 cycle.
            self.asm.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_END);
            self.asm.lea_mem(Reg::Rax, Reg::R13, 2);
            self.asm.cmp_rr64(Reg::Rax, Reg::Rcx);
            self.asm.jcc(Cc::A, lbl_near);
            self.asm.mov_rr64(Reg::Rax, Reg::Rcx);
            self.asm.sub_rr64(Reg::Rax, Reg::R13);
            self.asm.and_ri64(Reg::Rax, !1);
            self.asm.add_rr64(Reg::R13, Reg::Rax);
            emit_exit_at(&mut self.asm, start_pc, EXIT_LIMIT);

            self.asm.bind(lbl_exit_loop);
            self.asm.add_ri64(Reg::R13, if is_likely { 1 } else { 2 });
            emit_chain_dispatch_const(
                &mut self.asm,
                start_pc.wrapping_add(8),
                self.compiled_no_stop_pc,
                &mut pending_links,
            );

            self.asm.bind(lbl_near);
            emit_exit_at(&mut self.asm, start_pc, EXIT_NEAR_LIMIT);

            return self.install_block(
                start_pc,
                phys_start,
                phys_page,
                2,
                phys_start,
                2,
                None,
                &pending_links,
            );
        }

        if is_system_op(Word(words[0])) {
            let mut pending_links: Vec<PendingLink> = Vec::new();
            self.asm.clear();
            emit_system_block(
                &mut self.asm,
                Word(words[0]),
                start_pc,
                self.compiled_no_stop_pc,
                &mut pending_links,
            );
            return self.install_block(
                start_pc,
                phys_start,
                phys_page,
                1,
                phys_start,
                1,
                None,
                &pending_links,
            );
        }

        // First scan how many instructions this block will cover so we can emit
        // a single exact budget check at block entry (`r13 + max_insns > r14`).
        let mut block_len = 0usize;
        let mut ends_with_branch = false;
        let mut stopped_uninlineable = false;
        let mut ds_extra_phys: Option<u32> = None;
        for (i, &raw) in words.iter().enumerate().take(max_words) {
            let w = Word(raw);
            if is_branch_or_jump(w) {
                if i + 1 < max_words {
                    block_len = i + 2;
                    ends_with_branch = true;
                } else if i + 1 < MAX_BLOCK_INSNS {
                    let ds_pc = start_pc.wrapping_add(((i + 1) * 4) as u32);
                    if let Some(ds_phys) = translate_fetch_ram(&ee.cop0, ds_pc) {
                        let ds_page = (ds_phys as usize) >> 12;
                        if (ds_phys as usize) + 4 <= ram.len() && ds_page < RAM_PAGES {
                            if ds_pc < RAM_LEN as u32 {
                                if (self.cached_fast_flags & FAST_KUSEG_RAM) == 0
                                    || ds_phys != ds_pc
                                {
                                    self.has_nonlinear_blocks = true;
                                }
                            } else if ds_pc >= 0x2000_0000 && ds_pc < 0x2000_0000 + RAM_LEN as u32 {
                                if (self.cached_fast_flags & FAST_UNCACHED_RAM) != 0
                                    && ds_phys == ds_pc - 0x2000_0000
                                {
                                    self.has_uncached_blocks = true;
                                } else {
                                    self.has_nonlinear_blocks = true;
                                }
                            } else if !(0x8000_0000..0xC000_0000).contains(&ds_pc) {
                                self.has_nonlinear_blocks = true;
                            }
                            let off = ds_phys as usize;
                            words[i + 1] = u32::from_le_bytes([
                                ram[off],
                                ram[off + 1],
                                ram[off + 2],
                                ram[off + 3],
                            ]);
                            block_len = i + 2;
                            ends_with_branch = true;
                            ds_extra_phys = Some(ds_phys);
                        } else {
                            stopped_uninlineable = true;
                        }
                    } else {
                        stopped_uninlineable = true;
                    }
                } else {
                    stopped_uninlineable = true;
                }
                break;
            }
            if is_system_op(w) {
                // A system instruction is a block of its own, and this one chains into it.
                break;
            }
            if !can_inline_non_branch(w) {
                stopped_uninlineable = true;
                break;
            }
            block_len = i + 1;
        }
        if block_len == 0 {
            self.stats.last_cnone_pc = start_pc;
            self.stats.last_cnone_word = words[0];
            // Cache this non-inlineable RAM PC as pointing to the shared
            // `exit_interp_trampoline` so subsequent hits skip `compile_block`
            // completely (zero code-cache allocation; invalidated on SMC/DMA).
            let slot = ((start_pc >> 2) & DISPATCH_MASK) as usize;
            let evicted = self.dispatch[slot];
            if evicted.pc != u32::MAX && self.is_block(evicted.code) {
                self.unlink_pc(evicted.pc);
            }
            let page_and_len = (phys_page as u32) | (1u32 << 16);
            self.dispatch[slot] =
                DispatchEntry { pc: start_pc, page_and_len, code: self.exit_interp_trampoline };
            let w = phys_page >> 6;
            let bit = 1u64 << (phys_page & 63);
            self.ctx.code_page_bitmap[w] |= bit;
            self.ctx.code_pages[phys_page] = 1;
            self.ctx.code_page_summary[w >> 6] |= 1u64 << (w & 63);
            let w_idx = (phys_start >> 2) as usize;
            self.code_word_bitmap[w_idx >> 6] |= 1u64 << (w_idx & 63);
            self.page_slots[phys_page].push(slot as u32);
            return None;
        }

        self.asm.clear();
        let mut slow_stubs: Vec<SlowStub> = Vec::new();
        let mut cold_mem_stubs: Vec<ColdMemStub> = Vec::new();
        let mut cold_unaligned_stubs: Vec<ColdUnalignedPairStub> = Vec::new();
        let mut pending_links: Vec<PendingLink> = Vec::new();
        let lbl_loop_preload = self.asm.new_label();
        let lbl_loop_top = self.asm.new_label();

        if start_pc >= 0x8000_0000
            && words.starts_with(&FRAME_COPY)
            && (self.cached_fast_flags & FAST_KUSEG_RAM) != 0
            && !LEAVE_EVERY_BLOCK
        {
            emit_frame_copy(&mut self.asm, self.compiled_no_stop_pc);
        }

        let body_len = if ends_with_branch { block_len - 2 } else { block_len };

        // Detect self-loop candidates so write-back register allocation keeps
        // pinned MIPS GPRs resident in host registers across loop back-edges.
        let is_self_loop_candidate = if ends_with_branch {
            let br = Word(words[body_len]);
            let ds = Word(words[body_len + 1]);
            let ds_pc = start_pc.wrapping_add(((body_len + 1) * 4) as u32);
            let rel_target = ds_pc.wrapping_add((br.simm() as u32) << 2);
            let is_uncond_beq = matches!(br.op(), op::BEQ | op::BEQL) && br.rs() == br.rt();
            let is_never_bne = br.op() == op::BNE && br.rs() == br.rt();
            let is_cond = !matches!(br.op(), op::J | op::JAL | op::SPECIAL)
                && !is_uncond_beq
                && !is_never_bne;
            let ds_ok = ds.0 == 0 || (!is_branch_or_jump(ds) && can_inline_non_branch(ds));
            is_cond && rel_target == start_pc && ds_ok && !LEAVE_EVERY_BLOCK
        } else {
            false
        };
        let mut ra =
            EeRegAlloc::analyze(&words[..block_len], ends_with_branch, is_self_loop_candidate);

        // Per-block invariant guard tracker: avoids repeating block-invariant
        // `CU1`/`CU2`/`COP0` and KUSEG `FAST_KUSEG_RAM` checks within one block.
        let cop2_skip_flags =
            if self.fast_math { compute_cop2_skip_flags(&words[..body_len]) } else { 0 };
        let cop1_skip_fcr31_clear = compute_cop1_skip_fcr31_clear(&words[..body_len]);
        let fpr = EeFprAlloc::analyze(
            &words[..block_len],
            ends_with_branch,
            ra.is_self_loop,
            self.fast_math,
        );
        let mut guards = BlockGuards {
            kuseg_ram: (self.cached_fast_flags & FAST_KUSEG_RAM) != 0,
            fast_math: self.fast_math,
            cop2_skip_flags,
            cop1_skip_fcr31_clear,
            fpr,
            ..BlockGuards::default()
        };
        let refused = self.refused.get(&start_pc).map_or(&[][..], |r| r);
        let registers = core::array::from_fn(|r| ee.gpr[r].lo as u32);
        guards.groups = bases::groups(&words[..block_len], registers, start_pc, refused);
        guards.groups.retain(|g| g.region != bases::RAM || guards.kuseg_ram);

        // Exact 1 cycle/insn across both exact and fast_math modes so
        // EE-to-IOP RPC/VBlank timing (e.g. retail PADMAN handshakes) stays
        // in lockstep with slow-stub `cycles_before` accounting.
        let (block_cycles, br_not_taken_cycles) = (block_len as i32, (body_len + 1) as i32);

        // Generalized O(1) fast-forward for pure-ALU countdown self-loops
        // (e.g. `pref; addiu $v0, +0x40; addiu $v1, -1; nop; nop; bgtz $v1, self; nop`).
        if ends_with_branch
            && (3..=16).contains(&block_len)
            && words[block_len - 1] == 0
            && let Some(loop_info) =
                analyze_countdown_loop(&words[..body_len], Word(words[body_len]), start_pc)
        {
            emit_countdown_fast_forward(
                &mut self.asm,
                &loop_info,
                block_cycles as u32,
                start_pc,
                start_pc.wrapping_add((block_len * 4) as u32),
                lbl_loop_preload,
                self.compiled_no_stop_pc,
                &mut pending_links,
            );
        }

        self.asm.bind(lbl_loop_preload);
        ra.preload_loop_entries(&mut self.asm);
        guards.fpr.preload_loop_entries(&mut self.asm);
        self.asm.bind(lbl_loop_top);

        let mut i = 0usize;
        while i < body_len {
            let cur_pc = start_pc.wrapping_add((i * 4) as u32);
            let raw = words[i];
            let w = Word(raw);
            if i + 1 < body_len
                && let Some(pair) = match_unaligned_pair(w, Word(words[i + 1]))
            {
                emit_fused_unaligned_pair(
                    &mut self.asm,
                    pair,
                    cur_pc,
                    cur_pc.wrapping_add(4),
                    i as i32,
                    &mut ra,
                    &guards,
                    &mut slow_stubs,
                    &mut cold_unaligned_stubs,
                );
                i += 2;
                continue;
            }
            if raw != 0 {
                emit_inline_insn(
                    &mut self.asm,
                    w,
                    cur_pc,
                    cur_pc.wrapping_add(4),
                    false,
                    i as i32,
                    &mut ra,
                    &mut guards,
                    &mut slow_stubs,
                    &mut cold_mem_stubs,
                );
            }
            i += 1;
        }

        let mut mark_phys_start = phys_start;
        let mut mark_words = if ds_extra_phys.is_some() { block_len - 1 } else { block_len };
        if ends_with_branch {
            let br_idx = body_len;
            let br_pc = start_pc.wrapping_add((br_idx * 4) as u32);
            let ds_pc = br_pc.wrapping_add(4);
            let br_word = Word(words[br_idx]);
            let ds_word = Word(words[br_idx + 1]);
            let poll_loop_cycles = if ds_extra_phys.is_some() {
                None
            } else {
                analyze_idempotent_poll_loop(ram, phys_start, start_pc, br_word, br_pc, ds_pc)
            };
            if let Some(n_insns) = poll_loop_cycles {
                let rel_target = ds_pc.wrapping_add((br_word.simm() as u32) << 2);
                let back_bytes = start_pc.wrapping_sub(rel_target);
                mark_phys_start = phys_start.wrapping_sub(back_bytes);
                mark_words = n_insns as usize;
            }
            emit_branch_and_delay(
                &mut self.asm,
                br_word,
                ds_word,
                br_pc,
                ds_pc,
                br_idx as i32,
                block_cycles,
                br_not_taken_cycles,
                start_pc,
                lbl_loop_top,
                poll_loop_cycles,
                self.compiled_no_stop_pc,
                &mut ra,
                &mut guards,
                &mut slow_stubs,
                &mut cold_mem_stubs,
                &mut pending_links,
            );
        } else if stopped_uninlineable {
            let next_pc = start_pc.wrapping_add((block_len * 4) as u32);
            ra.emit_flush_mask(&mut self.asm, ra.current_dirty_mask());
            guards.fpr.emit_flush_mask(&mut self.asm, guards.fpr.current_dirty_mask());
            self.asm.add_ri64(Reg::R13, block_cycles);
            emit_exit_at(&mut self.asm, next_pc, EXIT_INTERP_STEP);
        } else {
            let next_pc = start_pc.wrapping_add((block_len * 4) as u32);
            ra.emit_flush_mask(&mut self.asm, ra.current_dirty_mask());
            guards.fpr.emit_flush_mask(&mut self.asm, guards.fpr.current_dirty_mask());
            self.asm.add_ri64(Reg::R13, block_cycles);
            emit_chain_dispatch_const(
                &mut self.asm,
                next_pc,
                self.compiled_no_stop_pc,
                &mut pending_links,
            );
        }

        // Out-of-line non-KUSEG memory dispatch stubs (scratchpad, uncached, UCAB, KSEG, EE I/O)
        // kept separate from hot KUSEG RAM code for compact L1 instruction-cache footprint.
        for mstub in cold_mem_stubs {
            emit_cold_mem_stub(&mut self.asm, mstub, &ra, &guards.fpr);
        }
        for ustub in cold_unaligned_stubs {
            emit_cold_unaligned_pair_stub(&mut self.asm, ustub);
        }

        // Out-of-line COP2 slow-path helper stubs (VU0 busy / exp==255 fallback).
        for cstub in core::mem::take(&mut guards.cop2_cold) {
            let lbl_helper_post_flush = self.asm.new_label();
            if let Some(ds) = cstub.direct_sync {
                let callee_dirty = cstub.dirty_before & !CALLER_SAVED_SLOT_MASK;
                self.asm.bind(ds.lbl_sync);
                ra.emit_flush_mask(&mut self.asm, cstub.dirty_before & CALLER_SAVED_SLOT_MASK);
                guards.fpr.emit_flush_mask(&mut self.asm, cstub.fpr_dirty_before);
                let lbl_callee_flush_helper =
                    if callee_dirty != 0 { self.asm.new_label() } else { lbl_helper_post_flush };
                let lbl_direct_fallback =
                    if ds.vnop_fallback { self.asm.new_label() } else { lbl_callee_flush_helper };

                // Zero-Rust direct EE->VU0 microprogram bridge attempt via shared stub
                // (keeps per-block `ColdCop2Stub` compact in L1i).
                let packed_arg = (cstub.cycles_before as u32 & 0xFFFF)
                    | (u32::from(ds.is_qmtc2_i) << 16)
                    | (u32::from(ds.rd) << 24);
                self.asm.mov_ri32(Reg::Rsi, packed_arg);
                self.asm.call_mem(Reg::Rbp, OFF_VU0_DIRECT_STUB);
                self.asm.test_rr32(Reg::Rax, Reg::Rax);
                self.asm.jcc(Cc::Ne, lbl_direct_fallback);

                // Direct bridge succeeded: check if inline retry condition is now satisfied.
                self.asm.test_mi8(Reg::Rbp, OFF_VU0_BUSY, ds.inline_unless);
                self.asm.jcc(Cc::Ne, lbl_callee_flush_helper);
                ra.emit_reload_mask(&mut self.asm, cstub.valid_after & CALLER_SAVED_SLOT_MASK);
                guards.fpr.emit_reload_mask(&mut self.asm, cstub.fpr_valid_after);
                self.asm.jmp(ds.lbl_inline);

                if ds.vnop_fallback {
                    // Drain VU0 via `VNOP` (`0x4A00_02FF`) and jump back into the
                    // inline SSE2 path instead of executing the vector op in the
                    // Rust software float interpreter.
                    self.asm.bind(lbl_direct_fallback);
                    ra.emit_flush_mask(&mut self.asm, callee_dirty);
                    self.asm.mov_rr64(ABI_ARG0, Reg::Rbp);
                    self.asm.mov_ri32(ABI_ARG1, 0x4A00_02FF);
                    self.asm.lea_mem(ABI_ARG2, Reg::R13, cstub.cycles_before);
                    self.asm.call_mem(Reg::Rbp, OFF_COP2_HELPER);
                    self.asm.cmp_ri32(Reg::Rax, 1);
                    self.asm.jcc(Cc::E, cstub.slow_helper);
                    self.asm.cmp_ri32(Reg::Rax, 2);
                    self.asm.jcc(Cc::E, cstub.stall_limit);
                    self.asm.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_STALL_DELTA);
                    self.asm.add_rr64(Reg::R13, Reg::Rdx);
                    self.asm.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
                    self.asm.test_mi8(Reg::Rbp, OFF_VU0_BUSY, ds.inline_unless);
                    self.asm.jcc(Cc::Ne, lbl_helper_post_flush);
                    ra.emit_reload_mask(&mut self.asm, cstub.valid_after & CALLER_SAVED_SLOT_MASK);
                    guards.fpr.emit_reload_mask(&mut self.asm, cstub.fpr_valid_after);
                    self.asm.jmp(ds.lbl_inline);
                }
                if callee_dirty != 0 {
                    self.asm.bind(lbl_callee_flush_helper);
                    ra.emit_flush_mask(&mut self.asm, callee_dirty);
                    self.asm.jmp(lbl_helper_post_flush);
                }
            }
            self.asm.bind(cstub.label);
            ra.emit_flush_mask(&mut self.asm, cstub.dirty_before);
            guards.fpr.emit_flush_mask(&mut self.asm, cstub.fpr_dirty_before);
            self.asm.bind(lbl_helper_post_flush);
            self.asm.mov_rr64(ABI_ARG0, Reg::Rbp);
            self.asm.mov_ri32(ABI_ARG1, cstub.word);
            self.asm.lea_mem(ABI_ARG2, Reg::R13, cstub.cycles_before);
            self.asm.call_mem(Reg::Rbp, OFF_COP2_HELPER);
            self.asm.cmp_ri32(Reg::Rax, 1);
            self.asm.jcc(Cc::E, cstub.slow_helper);
            self.asm.cmp_ri32(Reg::Rax, 2);
            self.asm.jcc(Cc::E, cstub.stall_limit);
            self.asm.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_STALL_DELTA);
            self.asm.add_rr64(Reg::R13, Reg::Rdx);
            self.asm.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
            ra.emit_reload_mask(&mut self.asm, cstub.valid_after);
            guards.fpr.emit_reload_mask(&mut self.asm, cstub.fpr_valid_after);
            self.asm.jmp(cstub.lbl_done);
        }

        // Cold slow-path / SMC / post-IO-exit / stall-to-limit stubs.
        for cold in core::mem::take(&mut guards.fpu_cold) {
            emit_fpu_cold(&mut self.asm, cold, &ra, &guards.fpr);
        }
        for stub in core::mem::take(&mut guards.refused) {
            self.asm.bind(stub.label);
            ra.emit_flush_mask(&mut self.asm, stub.dirty_mask);
            guards.fpr.emit_flush_mask(&mut self.asm, stub.fpr_dirty_mask);
            if stub.cycles_before > 0 {
                self.asm.add_ri64(Reg::R13, stub.cycles_before);
            }
            self.asm.mov_mi32(Reg::Rbp, OFF_REFUSED_PC, start_pc);
            let pc = start_pc.wrapping_add(4 * stub.cycles_before as u32);
            emit_exit_at(&mut self.asm, pc, EXIT_REFUSED);
        }
        for stub in slow_stubs {
            self.asm.bind(stub.label);
            ra.emit_flush_mask(&mut self.asm, stub.dirty_mask);
            guards.fpr.emit_flush_mask(&mut self.asm, stub.fpr_dirty_mask);
            if stub.post_io_exit {
                self.asm.add_ri64(Reg::R13, stub.cycles_before + 1);
                if stub.in_delay_slot {
                    self.asm.mov_rm32(Reg::Rdi, Reg::Rbp, OFF_BR_TARGET);
                } else {
                    self.asm.mov_ri32(Reg::Rdi, stub.next_pc);
                }
                self.asm.jmp_mem(Reg::Rbp, exit_at_rdi(EXIT_LIMIT));
                continue;
            }
            if stub.stall_limit_exit {
                if stub.cycles_before > 0 {
                    self.asm.add_ri64(Reg::R13, stub.cycles_before);
                }
                self.asm.mov_rm64(Reg::Rax, Reg::Rbp, OFF_STALL_DELTA);
                self.asm.add_rr64(Reg::R13, Reg::Rax);
                self.asm.mov_mi32(Reg::Rbp, OFF_PC, stub.pc);
                if stub.next_pc_from_br_target {
                    self.asm.mov_rm32(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
                    self.asm.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
                } else {
                    self.asm.mov_mi32(Reg::Rbp, OFF_NEXT_PC, stub.next_pc);
                }
                self.asm.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, u8::from(stub.in_delay_slot));
                self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
                self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
                continue;
            }
            if stub.cycles_before > 0 {
                self.asm.add_ri64(Reg::R13, stub.cycles_before);
            }
            if !stub.in_delay_slot && stub.next_pc == stub.pc.wrapping_add(4) {
                let reason = if stub.is_smc { EXIT_SMC } else { EXIT_INTERP_STEP };
                if stub.is_smc {
                    self.asm.mov_mr32(Reg::Rbp, OFF_SMC_PHYS, Reg::Rax);
                    self.asm.mov_mi32(Reg::Rbp, OFF_REFUSED_PC, start_pc);
                }
                emit_exit_at(&mut self.asm, stub.pc, reason);
                continue;
            }
            self.asm.mov_mi32(Reg::Rbp, OFF_PC, stub.pc);
            if stub.next_pc_from_br_target {
                self.asm.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_BR_TARGET);
                self.asm.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rcx);
            } else {
                self.asm.mov_mi32(Reg::Rbp, OFF_NEXT_PC, stub.next_pc);
            }
            self.asm.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, u8::from(stub.in_delay_slot));
            if stub.is_smc {
                self.asm.mov_mr32(Reg::Rbp, OFF_SMC_PHYS, Reg::Rax);
                self.asm.mov_mi32(Reg::Rbp, OFF_REFUSED_PC, start_pc);
                self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_SMC);
            } else {
                self.asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP_STEP);
            }
            self.asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        }

        self.install_block(
            start_pc,
            phys_start,
            phys_page,
            block_cycles as u16,
            mark_phys_start,
            mark_words,
            ds_extra_phys,
            &pending_links,
        )
    }

    /// Whether the code of a dispatch entry is a block that others may jump to.
    fn is_block(&self, code: *const u8) -> bool {
        !code.is_null() && code != self.exit_interp_trampoline && code != self.watch_trampoline
    }

    #[allow(clippy::too_many_arguments)]
    fn install_block(
        &mut self,
        start_pc: u32,
        _phys_start: u32,
        phys_page: usize,
        block_len: u16,
        mark_phys_start: u32,
        mark_words: usize,
        ds_extra_phys: Option<u32>,
        pending_links: &[PendingLink],
    ) -> Option<(*const u8, u16)> {
        let bytes = self.asm.finish();
        let ptr = self.code.push(bytes)?;
        let slot = ((start_pc >> 2) & DISPATCH_MASK) as usize;
        let evicted = self.dispatch[slot];
        if evicted.pc != u32::MAX && evicted.pc != start_pc && self.is_block(evicted.code) {
            self.unlink_pc(evicted.pc);
        }
        let page_and_len = (phys_page as u32) | (u32::from(block_len) << 16);
        self.dispatch[slot] = DispatchEntry { pc: start_pc, page_and_len, code: ptr };
        let w = phys_page >> 6;
        let bit = 1u64 << (phys_page & 63);
        self.ctx.code_page_bitmap[w] |= bit;
        self.ctx.code_pages[phys_page] = 1;
        self.ctx.code_page_summary[w >> 6] |= 1u64 << (w & 63);
        let first_word = (mark_phys_start >> 2) as usize;
        for w_idx in first_word..first_word.saturating_add(mark_words) {
            if (w_idx >> 6) < CODE_WORD_BITMAP_WORDS {
                self.code_word_bitmap[w_idx >> 6] |= 1u64 << (w_idx & 63);
            }
        }
        self.page_slots[phys_page].push(slot as u32);
        if let Some(ds_phys) = ds_extra_phys {
            let ds_page = (ds_phys as usize) >> 12;
            let dw = ds_page >> 6;
            self.ctx.code_page_bitmap[dw] |= 1u64 << (ds_page & 63);
            self.ctx.code_pages[ds_page] = 1;
            self.ctx.code_page_summary[dw >> 6] |= 1u64 << (dw & 63);
            let ds_word = (ds_phys >> 2) as usize;
            if (ds_word >> 6) < CODE_WORD_BITMAP_WORDS {
                self.code_word_bitmap[ds_word >> 6] |= 1u64 << (ds_word & 63);
            }
            if ds_page != phys_page {
                self.straddle_page_slots.entry(ds_page).or_default().push((slot as u32, start_pc));
            }
        }
        self.stats.blocks_compiled += 1;
        self.code.note(start_pc, ptr, pending_links.iter().map(|pl| pl.target_pc));

        // Register outgoing static `jmp rel32` sites from this block and patch any
        // whose target is already compiled.
        let pending_links = if LEAVE_EVERY_BLOCK { &[] } else { pending_links };
        for &pl in pending_links {
            let site = ptr.wrapping_add(pl.site_off);
            let fallback = ptr.wrapping_add(self.asm.label_offset(pl.fallback_label));
            self.incoming_links.entry(pl.target_pc).or_default().push(LinkSite { site, fallback });
            let tslot = ((pl.target_pc >> 2) & DISPATCH_MASK) as usize;
            let tentry = self.dispatch[tslot];
            if tentry.pc == pl.target_pc && self.is_block(tentry.code) {
                let patch = make_jmp_rel32(site, tentry.code);
                // SAFETY: Nothing executes inside `self.code` during `install_block`,
                // and `site` points to the 5-byte `0xE9 rel32` just pushed into `self.code`.
                unsafe {
                    let _ = self.code.memory.patch(site, &patch);
                }
            }
        }

        if self.rounds.set_code(start_pc, ptr) {
            self.dispatch[slot].code = self.watch_trampoline;
            self.unlink_pc(start_pc);
        } else {
            self.link_pc(start_pc, ptr);
        }

        Some((ptr, block_len))
    }
}

#[derive(Default)]
struct BlockGuards {
    cu1_checked: bool,
    cu2_checked: bool,
    cop0_checked: bool,
    /// Whether user addresses below [`RAM_LEN`] are RAM. A change drops all blocks.
    kuseg_ram: bool,
    /// Fast approximate COP1/COP2 arithmetic and dead COP2 flag elision.
    fast_math: bool,
    /// Bit `i` set when COP2 FMAC at instruction `i` has dead MAC/Status flags.
    cop2_skip_flags: u64,
    /// Bit `i` set when COP1 arithmetic at instruction `i` has dead FCR31 cause clear.
    cop1_skip_fcr31_clear: u64,
    fpr: EeFprAlloc,
    groups: Vec<Group>,
    fpu_cold: Vec<FpuCold>,
    cop2_cold: Vec<ColdCop2Stub>,
    refused: Vec<RefusedStub>,
}

#[derive(Clone, Copy)]
struct DirectVu0Sync {
    lbl_sync: Label,
    lbl_inline: Label,
    inline_unless: u8,
    is_qmtc2_i: bool,
    rd: u8,
    vnop_fallback: bool,
}

struct ColdCop2Stub {
    label: Label,
    /// Optional direct EE->VU0 sync/retry entry for interlocked COP2 instructions
    /// (`QMTC2.I`, `QMFC2.I`, `VNOP`, and VU0 macro ops).
    direct_sync: Option<DirectVu0Sync>,
    lbl_done: Label,
    slow_helper: Label,
    stall_limit: Label,
    word: u32,
    cycles_before: i32,
    dirty_before: u8,
    valid_after: u8,
    fpr_dirty_before: u8,
    fpr_valid_after: u8,
}

impl BlockGuards {
    fn group(&self, cycles_before: i32) -> Option<Group> {
        self.groups.iter().find(|g| (g.all >> cycles_before) & 1 != 0).copied()
    }
}

/// Where the test for a [`Group`] leaves the block, before the access at `cycles_before`.
struct RefusedStub {
    label: Label,
    cycles_before: i32,
    dirty_mask: u8,
    fpr_dirty_mask: u8,
}

struct SlowStub {
    label: Label,
    pc: u32,
    next_pc: u32,
    next_pc_from_br_target: bool,
    in_delay_slot: bool,
    cycles_before: i32,
    is_smc: bool,
    post_io_exit: bool,
    stall_limit_exit: bool,
    dirty_mask: u8,
    fpr_dirty_mask: u8,
}

struct ColdMemStub {
    align_mask: u32,
    label: Label,
    lbl_ram: Label,
    lbl_done: Label,
    lbl_slow: Label,
    lbl_io_exit: Label,
    smc_check: Option<(Label, Label, Label)>,
    opc: u8,
    rt: usize,
    cycles_before: i32,
    is_store: bool,
    /// The address is an offset in the scratchpad already.
    only_io: bool,
    dirty_mask: u8,
    reload_mask: u8,
    fpr_dirty_mask: u8,
    fpr_reload_mask: u8,
}

/// Detects a small (<= 16 insns) single-page idempotent RAM-polling loop
/// `[rel_target ..= ds_pc]` ending in a non-linking conditional backward branch
/// to `rel_target <= start_pc`.
///
/// Soundness: every register written in the loop is either unconditionally
/// overwritten before any read on every iteration, or only written in the delay
/// slot and overwritten before first read at the top of the next iteration; any
/// store targets an invariant `$sp` stack slot not skipped by forward branches
/// and never read before being stored in the same iteration; and every `LW`/`LWU`
/// is statically provably in main RAM (`$sp` or `LUI < 0x0200`) so a hardware
/// timer polling loop (`0x1000_0000`) can never be misclassified.
///
/// Returns `Some(iter_cycles)` (the straight-line cycle count of one iteration)
/// when safe to fast-forward `R13` in multiples of `iter_cycles` up to `R14`.
fn analyze_idempotent_poll_loop(
    ram: &[u8],
    phys_start: u32,
    start_pc: u32,
    br: Word,
    br_pc: u32,
    ds_pc: u32,
) -> Option<u32> {
    // Only non-likely, non-linking conditional relative branches.
    let is_cond_br = match br.op() {
        op::BEQ | op::BNE | op::BLEZ | op::BGTZ => true,
        op::REGIMM => matches!(br.rt(), regimm::BLTZ | regimm::BGEZ),
        _ => false,
    };
    if !is_cond_br {
        return None;
    }
    let rel_target = ds_pc.wrapping_add((br.simm() as u32) << 2);
    if rel_target > start_pc {
        return None;
    }
    let back_bytes = start_pc.wrapping_sub(rel_target);
    let total_bytes = ds_pc.wrapping_sub(rel_target).checked_add(4)?;
    let n_insns = (total_bytes / 4) as usize;
    if !(2..=16).contains(&n_insns) {
        return None;
    }
    // Must stay inside the same 4 KiB physical page as `phys_start`.
    let page_base = (phys_start as usize) & !0x0FFF;
    let phys_rel = (phys_start as usize).checked_sub(back_bytes as usize)?;
    if phys_rel < page_base || phys_rel + (total_bytes as usize) > page_base + 0x1000 {
        return None;
    }
    if phys_rel + (total_bytes as usize) > ram.len() {
        return None;
    }

    let mut insns = [Word(0); 16];
    for (i, slot) in insns.iter_mut().enumerate().take(n_insns) {
        let off = phys_rel + i * 4;
        *slot = Word(u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]));
    }

    // Pass 1: classify every instruction, collect written regs, forward branch targets,
    // and check that all instructions are pure ALU / RAM loads / `$sp` stores / fwd branches.
    let mut written_regs = 0u32;
    let mut max_fwd_target_idx = 0usize;
    let mut any_store = false;
    let mut sp_store_indices: [(usize, i32); 4] = [(0, 0); 4];
    let mut sp_store_count = 0usize;

    for (i, &w) in insns.iter().enumerate().take(n_insns) {
        if i == n_insns - 2 {
            // The final backward branch itself (already validated above).
            continue;
        }
        if w.0 == 0 || w.op() == op::PREF {
            continue;
        }
        let opc = w.op();
        match opc {
            op::LUI => {
                if w.rt() != 0 {
                    written_regs |= 1u32 << w.rt();
                }
            }
            op::ADDIU | op::ORI | op::ANDI | op::XORI | op::SLTI | op::SLTIU => {
                if w.rt() != 0 {
                    written_regs |= 1u32 << w.rt();
                }
            }
            op::SPECIAL => {
                let ok = matches!(
                    w.funct(),
                    special::SLL
                        | special::SRL
                        | special::SRA
                        | special::SLLV
                        | special::SRLV
                        | special::SRAV
                        | special::MOVZ
                        | special::MOVN
                        | special::ADD
                        | special::ADDU
                        | special::SUB
                        | special::SUBU
                        | special::AND
                        | special::OR
                        | special::XOR
                        | special::NOR
                        | special::SLT
                        | special::SLTU
                );
                if !ok {
                    return None;
                }
                if w.rd() != 0 {
                    written_regs |= 1u32 << w.rd();
                }
            }
            op::LB | op::LBU | op::LH | op::LHU | op::LW | op::LWU | op::LD => {
                if w.rt() != 0 {
                    written_regs |= 1u32 << w.rt();
                }
            }
            op::SB | op::SH | op::SW | op::SD => {
                // Only allow invariant `$sp` stack spill slots; reject delay-slot stores.
                if i == n_insns - 1 || w.rs() != 29 || sp_store_count >= sp_store_indices.len() {
                    return None;
                }
                any_store = true;
                sp_store_indices[sp_store_count] = (i, w.simm());
                sp_store_count += 1;
            }
            op::BEQ | op::BNE | op::BLEZ | op::BGTZ | op::REGIMM => {
                if i == n_insns - 1 {
                    return None;
                }
                if opc == op::REGIMM && !matches!(w.rt(), regimm::BLTZ | regimm::BGEZ) {
                    return None;
                }
                let f_ds_pc = rel_target.wrapping_add(((i + 1) * 4) as u32);
                let f_target = f_ds_pc.wrapping_add((w.simm() as u32) << 2);
                if f_target <= f_ds_pc || f_target > br_pc {
                    return None;
                }
                let tidx = ((f_target.wrapping_sub(rel_target)) / 4) as usize;
                max_fwd_target_idx = max_fwd_target_idx.max(tidx);
            }
            _ => return None,
        }
    }

    if any_store {
        // `$sp` (r29) must be loop-invariant, and no `$sp` store may be skipped by a fwd branch.
        if (written_regs & (1u32 << 29)) != 0 {
            return None;
        }
        for &(s_idx, _) in &sp_store_indices[..sp_store_count] {
            if s_idx < max_fwd_target_idx {
                return None;
            }
        }
    }

    // Pass 2: verify every read of any `written_reg` occurs strictly AFTER it was
    // unconditionally defined in this iteration (before any forward branch), AND
    // every `LW`/`LWU` is provably in main RAM (`$sp` or `LUI < 0x0200`) so we
    // never fast-forward a hardware timer poll (`0x1000_0000`), AND every `$sp` load
    // matches a prior `$sp` store in the same iteration.
    let mut uncond_def = 0u32;
    let mut known_ram_base = 1u32 << 29; // `$sp` is stack in RAM
    let mut seen_branch = false;
    let mut sp_stored_offsets = [i32::MIN; 4];
    let mut sp_stored_len = 0usize;

    let check_read = |reg: usize, written: u32, def: u32| -> bool {
        if reg == 0 {
            return true;
        }
        let bit = 1u32 << reg;
        (written & bit) == 0 || (def & bit) != 0
    };

    for &w in &insns[..n_insns] {
        if w.0 == 0 || w.op() == op::PREF {
            continue;
        }
        let opc = w.op();
        let in_uncond_prefix = !seen_branch;
        match opc {
            op::LUI => {
                let rt = w.rt();
                if rt != 0 {
                    if in_uncond_prefix {
                        uncond_def |= 1u32 << rt;
                    }
                    let imm = w.imm();
                    if (imm & 0x1FFF) < 0x0200 {
                        known_ram_base |= 1u32 << rt;
                    } else {
                        known_ram_base &= !(1u32 << rt);
                    }
                }
            }
            op::ADDIU | op::ORI | op::ANDI | op::XORI | op::SLTI | op::SLTIU => {
                if !check_read(w.rs(), written_regs, uncond_def) {
                    return None;
                }
                let rt = w.rt();
                if rt != 0 {
                    if in_uncond_prefix {
                        uncond_def |= 1u32 << rt;
                    }
                    if opc == op::ADDIU && (known_ram_base & (1u32 << w.rs())) != 0 {
                        known_ram_base |= 1u32 << rt;
                    } else {
                        known_ram_base &= !(1u32 << rt);
                    }
                }
            }
            op::SPECIAL => {
                let reads_rs = !matches!(w.funct(), special::SLL | special::SRL | special::SRA);
                if reads_rs && !check_read(w.rs(), written_regs, uncond_def) {
                    return None;
                }
                if !check_read(w.rt(), written_regs, uncond_def) {
                    return None;
                }
                let rd = w.rd();
                if rd != 0 {
                    if in_uncond_prefix {
                        uncond_def |= 1u32 << rd;
                    }
                    known_ram_base &= !(1u32 << rd);
                }
            }
            op::LB | op::LBU | op::LH | op::LHU | op::LW | op::LWU | op::LD => {
                if !check_read(w.rs(), written_regs, uncond_def) {
                    return None;
                }
                // Guard against hardware timer polling (`fast_read32_io` only fires on LW/LWU).
                if matches!(opc, op::LW | op::LWU) && (known_ram_base & (1u32 << w.rs())) == 0 {
                    return None;
                }
                if any_store
                    && w.rs() == 29
                    && !sp_stored_offsets[..sp_stored_len].contains(&w.simm())
                {
                    return None;
                }
                let rt = w.rt();
                if rt != 0 {
                    if in_uncond_prefix {
                        uncond_def |= 1u32 << rt;
                    }
                    known_ram_base &= !(1u32 << rt);
                }
            }
            op::SB | op::SH | op::SW | op::SD => {
                if !check_read(w.rs(), written_regs, uncond_def)
                    || !check_read(w.rt(), written_regs, uncond_def)
                {
                    return None;
                }
                sp_stored_offsets[sp_stored_len] = w.simm();
                sp_stored_len += 1;
            }
            op::BEQ | op::BNE | op::BLEZ | op::BGTZ | op::REGIMM => {
                if !check_read(w.rs(), written_regs, uncond_def) {
                    return None;
                }
                if matches!(opc, op::BEQ | op::BNE) && !check_read(w.rt(), written_regs, uncond_def)
                {
                    return None;
                }
                seen_branch = true;
            }
            _ => return None,
        }
    }

    Some(n_insns as u32)
}

/// Emits what goes before the block of [`FRAME_COPY`]: it does the passes that end before
/// `r14` two at a time. The last pass of the loop is never among them, so the block after it
/// leaves the loop and stops where it does without this. Whatever is not a plain copy within
/// RAM, to pages without compiled code, is left to the block.
fn emit_frame_copy(a: &mut Asm, no_stop_pc: bool) {
    const TO: usize = 8;
    const FROM: usize = 10;
    const END: usize = 11;
    const PASS: u32 = FRAME_COPY.len() as u32;
    /// Longer copies are left to the block, which keeps the target within two pages.
    const MOST: u32 = 1024;
    const OUTSIDE: u32 = !(RAM_LEN as u32 - 1) & 0x7FFF_FFFF;

    let lbl_block = a.new_label();
    let lbl_in_time = a.new_label();
    let lbl_copy = a.new_label();

    if !no_stop_pc {
        a.test_mi8(Reg::Rbp, OFF_NO_STOP_PC, 1);
        a.jcc(Cc::E, lbl_block);
    }
    // rcx = the bytes of all passes but the last. The loop does not meet every end, but none
    // before that.
    a.mov_rm32(Reg::Rsi, Reg::Rbx, gpr_lo(FROM));
    a.mov_rm32(Reg::Rcx, Reg::Rbx, gpr_lo(END));
    a.sub_rr32(Reg::Rcx, Reg::Rsi);
    a.add_ri32(Reg::Rcx, -8);
    a.cmp_ri32(Reg::Rcx, MOST as i32);
    a.jcc(Cc::A, lbl_block);
    // rsi, rdi = the places in RAM.
    a.mov_rm32(Reg::Rdi, Reg::Rbx, gpr_lo(TO));
    for place in [Reg::Rsi, Reg::Rdi] {
        a.test_ri32(place, OUTSIDE | 7);
        a.jcc(Cc::Ne, lbl_block);
        a.and_ri32(place, RAM_LEN as u32 - 1);
        a.cmp_ri32(place, (RAM_LEN as u32 - MOST) as i32);
        a.jcc(Cc::A, lbl_block);
    }
    // The second pass of a pair reads what the first one wrote.
    a.lea_mem32(Reg::Rax, Reg::Rsi, 8);
    a.cmp_rr32(Reg::Rax, Reg::Rdi);
    a.jcc(Cc::E, lbl_block);
    for last in [0, MOST as i32 - 1] {
        a.lea_mem32(Reg::Rax, Reg::Rdi, last);
        a.shr_ri32(Reg::Rax, 12);
        a.cmp_mi8_sib(Reg::Rbp, Reg::Rax, 0, OFF_CODE_PAGES, 0);
        a.jcc(Cc::Ne, lbl_block);
    }
    // At most as many passes as end before r14.
    a.mov_rr64(Reg::Rax, Reg::R14);
    a.sub_rr64(Reg::Rax, Reg::R13);
    a.jcc(Cc::Be, lbl_block);
    a.shr_ri32(Reg::Rcx, 3);
    a.mov_ri32(Reg::R8, PASS);
    a.mov_rr64(Reg::Rdx, Reg::Rcx);
    a.imul_rr64(Reg::Rdx, Reg::R8);
    a.cmp_rr64(Reg::Rdx, Reg::Rax);
    a.jcc(Cc::B, lbl_in_time);
    a.add_ri64(Reg::Rax, -1);
    a.xor_rr32(Reg::Rdx, Reg::Rdx);
    a.div_r64(Reg::R8);
    a.mov_rr64(Reg::Rcx, Reg::Rax);
    a.bind(lbl_in_time);
    a.and_ri32(Reg::Rcx, !1);
    a.jcc(Cc::E, lbl_block);

    // rcx = the passes to do. `$12` stays as it is, as the block loads it first.
    a.imul_rr64(Reg::R8, Reg::Rcx);
    a.add_rr64(Reg::R13, Reg::R8);
    a.shl_ri32(Reg::Rcx, 3);
    a.add_rr64(Reg::Rsi, Reg::R12);
    a.add_rr64(Reg::Rdi, Reg::R12);
    a.xor_rr32(Reg::Rdx, Reg::Rdx);
    a.bind(lbl_copy);
    a.movdqu_xm_sib(Xmm::Xmm0, Reg::Rsi, Reg::Rdx, 0, 0);
    a.movdqu_mx_sib(Reg::Rdi, Reg::Rdx, 0, 0, Xmm::Xmm0);
    a.add_ri32(Reg::Rdx, 16);
    a.cmp_rr32(Reg::Rdx, Reg::Rcx);
    a.jcc(Cc::Ne, lbl_copy);
    for gpr in [FROM, TO] {
        a.mov_rm32(Reg::Rax, Reg::Rbx, gpr_lo(gpr));
        a.add_rr32(Reg::Rax, Reg::Rcx);
        a.movsxd(Reg::Rax, Reg::Rax);
        a.mov_mr64(Reg::Rbx, gpr_lo(gpr), Reg::Rax);
    }
    a.bind(lbl_block);
}

struct CountdownLoop {
    ctr: usize,
    /// `(reg_idx, net_delta, is_32bit_addiu)` for all modified registers (`reg_idx != ctr`).
    updates: Vec<(usize, i64, bool)>,
}

/// Detects a pure-ALU countdown self-loop ending in `bgtz $ctr, start_pc; nop`
/// or `bne $ctr, $0, start_pc; nop` whose body contains only `NOP`, `PREF`,
/// `ADDIU $r, $r, imm`, and `DADDIU $r, $r, imm` with net `$ctr` delta `-1`.
fn analyze_countdown_loop(body: &[u32], br: Word, start_pc: u32) -> Option<CountdownLoop> {
    let br_pc = start_pc.wrapping_add((body.len() * 4) as u32);
    let ds_pc = br_pc.wrapping_add(4);
    let rel_target = ds_pc.wrapping_add((br.simm() as u32) << 2);
    if rel_target != start_pc {
        return None;
    }
    let ctr = match br.op() {
        op::BGTZ if br.rt() == 0 && br.rs() != 0 => br.rs(),
        op::BNE if br.rt() == 0 && br.rs() != 0 => br.rs(),
        op::BNE if br.rs() == 0 && br.rt() != 0 => br.rt(),
        _ => return None,
    };

    let mut mode = [0u8; 32]; // 0 = untouched, 1 = ADDIU (32-bit), 2 = DADDIU (64-bit)
    let mut delta = [0i64; 32];
    for &raw in body {
        if raw == 0 {
            continue;
        }
        let w = Word(raw);
        match w.op() {
            op::PREF => {}
            op::ADDIU => {
                let r = w.rt();
                if r == 0 || w.rs() != r {
                    return None;
                }
                if mode[r] == 2 {
                    return None;
                }
                mode[r] = 1;
                delta[r] = delta[r].checked_add(i64::from(w.simm()))?;
            }
            op::DADDIU => {
                let r = w.rt();
                if r == 0 || w.rs() != r {
                    return None;
                }
                if mode[r] == 1 {
                    return None;
                }
                mode[r] = 2;
                delta[r] = delta[r].checked_add(i64::from(w.simm()))?;
            }
            _ => return None,
        }
    }

    if mode[ctr] == 0 || delta[ctr] != -1 {
        return None;
    }

    let mut updates = Vec::new();
    for r in 1..32 {
        if r != ctr && mode[r] != 0 {
            updates.push((r, delta[r], mode[r] == 1));
        }
    }
    Some(CountdownLoop { ctr, updates })
}

/// Emits an O(1) fast-forward preamble for a validated [`CountdownLoop`],
/// advancing either the entire loop (`c0 * block_len <= r14 - r13`) or the
/// maximum whole number of iterations that fits inside `r14 - r13`.
#[allow(clippy::too_many_arguments)]
fn emit_countdown_fast_forward(
    a: &mut Asm,
    info: &CountdownLoop,
    block_len: u32,
    start_pc: u32,
    fallthrough: u32,
    lbl_loop_top: Label,
    no_stop_pc: bool,
    pending_links: &mut Vec<PendingLink>,
) {
    let lbl_partial = a.new_label();
    let lbl_apply_updates = a.new_label();
    let lbl_exit_partial = a.new_label();

    if !no_stop_pc {
        a.test_mi8(Reg::Rbp, OFF_NO_STOP_PC, 1);
        a.jcc(Cc::E, lbl_loop_top);
    }
    a.cmp_rr64(Reg::R14, Reg::R13);
    a.jcc(Cc::Be, lbl_loop_top);
    a.mov_rm64(Reg::Rax, Reg::Rbx, gpr_lo(info.ctr));
    a.cmp_ri64(Reg::Rax, 1);
    a.jcc(Cc::L, lbl_loop_top);
    a.cmp_ri64(Reg::Rax, 0x1000_0000);
    a.jcc(Cc::G, lbl_loop_top);

    // rdx = c0 * block_len; rcx = r14 - r13; if rdx > rcx -> partial fast-forward.
    a.mov_rr64(Reg::Rdx, Reg::Rax);
    a.mov_ri32(Reg::Rcx, block_len);
    a.imul_rr64(Reg::Rdx, Reg::Rcx);
    a.mov_rr64(Reg::Rcx, Reg::R14);
    a.sub_rr64(Reg::Rcx, Reg::R13);
    a.cmp_rr64(Reg::Rdx, Reg::Rcx);
    a.jcc(Cc::A, lbl_partial);

    // Full completion: Rax = c0, Rdx = c0 * block_len, gpr[ctr] = 0.
    a.add_rr64(Reg::R13, Reg::Rdx);
    a.mov_mi64_sext32(Reg::Rbx, gpr_lo(info.ctr), 0);
    a.jmp(lbl_apply_updates);

    // Partial completion: iters = (r14 - r13) / block_len. If 0, fall through to loop body.
    a.bind(lbl_partial);
    a.mov_rr64(Reg::Rsi, Reg::Rax); // save c0
    a.mov_rr64(Reg::Rax, Reg::Rcx); // rem = r14 - r13
    a.xor_rr32(Reg::Rdx, Reg::Rdx);
    a.mov_ri32(Reg::Rcx, block_len);
    a.div_r64(Reg::Rcx); // Rax = iters (< c0), Rdx = rem % block_len
    a.test_rr64(Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, lbl_loop_top);
    // R13 += iters * block_len; gpr[ctr] = c0 - iters (> 0).
    a.mov_rr64(Reg::Rdx, Reg::Rax);
    a.imul_rr64(Reg::Rdx, Reg::Rcx);
    a.add_rr64(Reg::R13, Reg::Rdx);
    a.sub_rr64(Reg::Rsi, Reg::Rax);
    a.mov_mr64(Reg::Rbx, gpr_lo(info.ctr), Reg::Rsi);

    // Shared register update epilogue (`Rax` = iterations advanced).
    a.bind(lbl_apply_updates);
    for &(r, d, is_32) in &info.updates {
        if is_32 {
            a.mov_rm32(Reg::Rdx, Reg::Rbx, gpr_lo(r));
            if d != 0 {
                a.mov_ri64(Reg::Rcx, d as u64);
                a.imul_rr64(Reg::Rcx, Reg::Rax);
                a.add_rr32(Reg::Rdx, Reg::Rcx);
            }
            a.movsxd(Reg::Rdx, Reg::Rdx);
            a.mov_mr64(Reg::Rbx, gpr_lo(r), Reg::Rdx);
        } else if d != 0 {
            a.mov_ri64(Reg::Rcx, d as u64);
            a.imul_rr64(Reg::Rcx, Reg::Rax);
            a.mov_rm64(Reg::Rdx, Reg::Rbx, gpr_lo(r));
            a.add_rr64(Reg::Rdx, Reg::Rcx);
            a.mov_mr64(Reg::Rbx, gpr_lo(r), Reg::Rdx);
        }
    }
    a.mov_rm64(Reg::Rax, Reg::Rbx, gpr_lo(info.ctr));
    a.test_rr64(Reg::Rax, Reg::Rax);
    a.jcc(Cc::Ne, lbl_exit_partial);
    emit_chain_dispatch_const(a, fallthrough, no_stop_pc, pending_links);

    a.bind(lbl_exit_partial);
    emit_chain_dispatch_const(a, start_pc, no_stop_pc, pending_links);
}

/// Translates a fetch PC to a physical offset inside 32 MiB EE Main RAM.
fn translate_fetch_ram(cop0: &Cop0, pc: u32) -> Option<u32> {
    if (pc & 3) != 0 {
        return None;
    }
    let phys = if pc < 0x8000_0000 {
        match cop0.translate(pc, AccessKind::Fetch).ok()? {
            Translation::Physical { phys, .. } => phys,
            Translation::Scratchpad { .. } => return None,
        }
    } else if pc < 0xC000_0000 {
        if cop0.privilege() != ps2_ee::cop0::Privilege::Kernel {
            return None;
        }
        pc & 0x1FFF_FFFF
    } else {
        return None;
    };
    (phys < RAM_LEN as u32).then_some(phys)
}

/// The code between Rust and the blocks.
struct Trampolines {
    enter: EnterFn,
    exit: *const u8,
    /// Leave at the program address in EDI, by reason.
    at_rdi: [*const u8; EXIT_REASONS],
    /// [`emit_address_stub`].
    address: *const u8,
    /// Shared EE->VU0 direct-bridge invocation stub (`Esi = cycles_before | (is_qmtc2_i << 16) | (rd << 24)`).
    vu0_direct: *const u8,
}

/// Emits the shared host-ABI (`System V` on Unix, `Win64` on Windows) entry,
/// exit, and `exit_interp` trampolines into `code`.
fn emit_trampolines(code: &mut CodeMemory, asm: &mut Asm) -> Result<Trampolines, String> {
    // 1. Exit trampoline: save R13 -> ctx.cycles, restore host MXCSR & callee-saved regs, ret.
    asm.clear();
    asm.mov_mr64(Reg::Rbp, OFF_CYCLES, Reg::R13);
    #[cfg(unix)]
    {
        asm.ldmxcsr(Reg::Rsp, 0);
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
        asm.ldmxcsr(Reg::Rsp, 192);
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
    let exit_ptr = code.push(asm.finish()).ok_or("failed to allocate exit trampoline")?;

    // 2. Exits for the program address in EDI, one for each reason. They are where the dispatch
    // table leads for an address without a block, and what blocks use to leave.
    let mut at_rdi = [core::ptr::null(); EXIT_REASONS];
    for (reason, exit) in at_rdi.iter_mut().enumerate() {
        asm.clear();
        asm.mov_mr32(Reg::Rbp, OFF_PC, Reg::Rdi);
        asm.add_ri32(Reg::Rdi, 4);
        asm.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rdi);
        asm.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
        asm.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, reason as u32);
        asm.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        code.align(16);
        *exit = code.push(asm.finish()).ok_or("failed to allocate an exit")?;
    }

    // 3. What an address outside of RAM is.
    asm.clear();
    emit_address_stub(asm);
    code.align(16);
    let address = code.push(asm.finish()).ok_or("failed to allocate the address stub")?;

    // 3b. Shared EE->VU0 direct-bridge stub (`Rbp = ee_ctx`, `R13 = cycles`,
    //     `Esi = cycles_before | (is_qmtc2_i << 16) | (rd << 24)` -> `Eax = 0` on hit).
    asm.clear();
    {
        let lbl_fail = asm.new_label();
        asm.mov_rm64(Reg::Rax, Reg::Rbp, OFF_VU0_DIRECT_TRAMPOLINE);
        asm.test_rr64(Reg::Rax, Reg::Rax);
        asm.jcc(Cc::E, lbl_fail);
        asm.cmp_mi64(Reg::Rbp, OFF_VU0_FDIV_READY_AT, 0);
        asm.jcc(Cc::Ne, lbl_fail);

        asm.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_VU0_CALL_AT);
        asm.mov_mr64(Reg::Rbp, OFF_VU0_DIRECT_REQ + REQ_CALL_AT, Reg::Rcx);
        asm.mov_rr32(Reg::Rdx, Reg::Rsi);
        asm.and_ri32(Reg::Rdx, 0xFFFF);
        asm.add_rr64(Reg::Rdx, Reg::R13);
        asm.mov_mr64(Reg::Rbp, OFF_VU0_DIRECT_REQ + REQ_NOW, Reg::Rdx);
        asm.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_END);
        asm.mov_mr64(Reg::Rbp, OFF_VU0_DIRECT_REQ + REQ_END, Reg::Rcx);
        asm.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_VU0_CALL_ADDR);
        asm.mov_mr32(Reg::Rbp, OFF_VU0_DIRECT_REQ + REQ_CALL_ADDR, Reg::Rcx);
        // Pack `(is_qmtc2_i, rd, out_vu0_busy=0, call_due)`:
        // `Esi >> 16` puts `is_qmtc2_i` in bits 0..7 and `rd` in bits 8..15.
        const {
            assert!(offset_of!(Vu0DirectReq, rd) as i32 == REQ_IS_QMTC2_I + 1);
            assert!(REQ_OUT_VU0_BUSY == REQ_IS_QMTC2_I + 2);
            assert!(offset_of!(Vu0DirectReq, call_due) as i32 == REQ_IS_QMTC2_I + 3);
        }
        asm.shr_ri32(Reg::Rsi, 16);
        asm.movzx_rm8(Reg::Rcx, Reg::Rbp, OFF_VU0_CALL_DUE);
        asm.shl_ri32(Reg::Rcx, 24);
        asm.or_rr32(Reg::Rcx, Reg::Rsi);
        asm.mov_mr32(Reg::Rbp, OFF_VU0_DIRECT_REQ + REQ_IS_QMTC2_I, Reg::Rcx);

        #[cfg(unix)]
        asm.sub_ri64(Reg::Rsp, 8);
        #[cfg(windows)]
        asm.sub_ri64(Reg::Rsp, 40);
        asm.mov_rm64(ABI_ARG0, Reg::Rbp, OFF_VU0_DIRECT_CTX);
        asm.lea_mem(ABI_ARG1, Reg::Rbp, OFF_VU0_DIRECT_REQ);
        asm.call_reg(Reg::Rax);
        #[cfg(unix)]
        asm.add_ri64(Reg::Rsp, 8);
        #[cfg(windows)]
        asm.add_ri64(Reg::Rsp, 40);

        let lbl_ret = asm.new_label();
        asm.test_rr32(Reg::Rax, Reg::Rax);
        asm.jcc(Cc::Ne, lbl_ret);
        asm.mov_mi8(Reg::Rbp, OFF_VU0_CALL_DUE, 0);
        asm.movzx_rm8(Reg::Rcx, Reg::Rbp, OFF_VU0_DIRECT_REQ + REQ_OUT_VU0_BUSY);
        asm.mov_mr8(Reg::Rbp, OFF_VU0_BUSY, Reg::Rcx);
        asm.add_rm64(Reg::R13, Reg::Rbp, OFF_VU0_DIRECT_REQ + REQ_STALL_DELTA);
        asm.bind(lbl_ret);
        asm.ret();

        asm.bind(lbl_fail);
        asm.mov_ri32(Reg::Rax, 1);
        asm.ret();
    }
    code.align(16);
    let vu0_direct = code.push(asm.finish()).ok_or("failed to allocate vu0 direct stub")?;

    // 4. Entry trampoline: ABI_ARG0 = ctx, ABI_ARG1 = block_ptr.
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
        asm.mov_rr64(Reg::Rbp, ABI_ARG0);
        asm.stmxcsr(Reg::Rsp, 0);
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
    }
    asm.ldmxcsr(Reg::Rbp, OFF_VU_MXCSR);
    asm.mov_rm64(Reg::Rbx, Reg::Rbp, OFF_GPR_PTR);
    asm.mov_rm64(Reg::R12, Reg::Rbp, OFF_RAM_PTR);
    asm.mov_rm64(Reg::R13, Reg::Rbp, OFF_CYCLES);
    asm.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
    asm.mov_rm64(Reg::R15, Reg::Rbp, OFF_DISPATCH_PTR);
    asm.jmp_reg(ABI_ARG1);
    code.align(16);
    let enter_ptr = code.push(asm.finish()).ok_or("failed to allocate enter trampoline")?;

    // SAFETY: `enter_ptr` points to the host-ABI entry trampoline just emitted
    // into W^X executable memory inside `code`.
    let enter_fn: EnterFn = unsafe { core::mem::transmute(enter_ptr) };
    Ok(Trampolines { enter: enter_fn, exit: exit_ptr, at_rdi, address, vu0_direct })
}

/// Emits direct block-to-block `jmp rel32` chaining for a compile-time constant
/// `target_pc` (zero 16 MiB dispatch table read, zero tag check, zero indirect jump).
fn emit_chain_dispatch_const(
    a: &mut Asm,
    target_pc: u32,
    no_stop_pc: bool,
    pending_links: &mut Vec<PendingLink>,
) {
    let lbl_limit = a.new_label();
    let lbl_uncompiled = a.new_label();

    if !no_stop_pc {
        let lbl_skip_stop = a.new_label();
        a.test_mi8(Reg::Rbp, OFF_NO_STOP_PC, 1);
        a.jcc(Cc::Ne, lbl_skip_stop);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_STOP_PC0);
        a.add_ri32(Reg::Rax, -(target_pc as i32));
        a.cmp_ri32(Reg::Rax, STOP_PC_GUARD as i32);
        a.jcc(Cc::B, lbl_limit);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_STOP_PC1);
        a.add_ri32(Reg::Rax, -(target_pc as i32));
        a.cmp_ri32(Reg::Rax, STOP_PC_GUARD as i32);
        a.jcc(Cc::B, lbl_limit);
        a.bind(lbl_skip_stop);
    }

    if (target_pc as i32) < 0 {
        a.test_mi8(Reg::Rbp, OFF_FAST_RAM_FLAGS, FAST_KSEG_RAM);
        a.jcc(Cc::E, lbl_limit);
    }

    a.cmp_rr64(Reg::R13, Reg::R14);
    a.jcc(Cc::Ae, lbl_limit);

    let site_off = a.jmp_patchable(lbl_uncompiled);
    pending_links.push(PendingLink { site_off, fallback_label: lbl_uncompiled, target_pc });

    a.bind(lbl_limit);
    emit_exit_at(a, target_pc, EXIT_LIMIT);

    a.bind(lbl_uncompiled);
    emit_exit_at(a, target_pc, EXIT_UNCOMPILED);
}

/// Emits 2-way direct `jmp rel32` chaining for a conditional branch with `EDI`
/// holding either `taken_pc` or `fallthrough_pc` (zero dispatch table read,
/// zero tag compare, zero indirect jump on either arm).
fn emit_chain_dispatch_pair(
    a: &mut Asm,
    taken_pc: u32,
    fallthrough_pc: u32,
    no_stop_pc: bool,
    pending_links: &mut Vec<PendingLink>,
) {
    let lbl_limit = a.new_label();
    let lbl_uncompiled = a.new_label();
    let lbl_taken = a.new_label();

    if !no_stop_pc {
        let lbl_skip_stop = a.new_label();
        a.test_mi8(Reg::Rbp, OFF_NO_STOP_PC, 1);
        a.jcc(Cc::Ne, lbl_skip_stop);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_STOP_PC0);
        a.sub_rr32(Reg::Rax, Reg::Rdi);
        a.cmp_ri32(Reg::Rax, STOP_PC_GUARD as i32);
        a.jcc(Cc::B, lbl_limit);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_STOP_PC1);
        a.sub_rr32(Reg::Rax, Reg::Rdi);
        a.cmp_ri32(Reg::Rax, STOP_PC_GUARD as i32);
        a.jcc(Cc::B, lbl_limit);
        a.bind(lbl_skip_stop);
    }

    if (taken_pc as i32) < 0 || (fallthrough_pc as i32) < 0 {
        let lbl_priv_ok = a.new_label();
        a.cmp_ri32(Reg::Rdi, 0);
        a.jcc(Cc::Ge, lbl_priv_ok);
        a.test_mi8(Reg::Rbp, OFF_FAST_RAM_FLAGS, FAST_KSEG_RAM);
        a.jcc(Cc::E, lbl_limit);
        a.bind(lbl_priv_ok);
    }

    a.cmp_rr64(Reg::R13, Reg::R14);
    a.jcc(Cc::Ae, lbl_limit);

    a.cmp_ri32(Reg::Rdi, taken_pc as i32);
    a.jcc(Cc::E, lbl_taken);

    let fall_site = a.jmp_patchable(lbl_uncompiled);
    pending_links.push(PendingLink {
        site_off: fall_site,
        fallback_label: lbl_uncompiled,
        target_pc: fallthrough_pc,
    });

    a.bind(lbl_taken);
    let taken_site = a.jmp_patchable(lbl_uncompiled);
    pending_links.push(PendingLink {
        site_off: taken_site,
        fallback_label: lbl_uncompiled,
        target_pc: taken_pc,
    });

    a.bind(lbl_limit);
    a.jmp_mem(Reg::Rbp, exit_at_rdi(EXIT_LIMIT));

    a.bind(lbl_uncompiled);
    a.jmp_mem(Reg::Rbp, exit_at_rdi(EXIT_UNCOMPILED));
}

/// Emits direct block-to-block dispatch chaining for `EDI = next_pc` (dynamic `JR`/`JALR`).
fn emit_chain_dispatch(a: &mut Asm, no_stop_pc: bool) {
    let lbl_limit = a.new_label();
    let lbl_uncompiled = a.new_label();

    // Fast skip when no debugger stop PCs are active (almost always true).
    if !no_stop_pc {
        let lbl_skip_stop = a.new_label();
        a.test_mi8(Reg::Rbp, OFF_NO_STOP_PC, 1);
        a.jcc(Cc::Ne, lbl_skip_stop);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_STOP_PC0);
        a.sub_rr32(Reg::Rax, Reg::Rdi);
        a.cmp_ri32(Reg::Rax, STOP_PC_GUARD as i32);
        a.jcc(Cc::B, lbl_limit);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_STOP_PC1);
        a.sub_rr32(Reg::Rax, Reg::Rdi);
        a.cmp_ri32(Reg::Rax, STOP_PC_GUARD as i32);
        a.jcc(Cc::B, lbl_limit);
        a.bind(lbl_skip_stop);
    }

    // Reject chaining to kernel-segment PCs when not in kernel mode.
    let lbl_priv_ok = a.new_label();
    a.cmp_ri32(Reg::Rdi, 0);
    a.jcc(Cc::Ge, lbl_priv_ok);
    a.test_mi8(Reg::Rbp, OFF_FAST_RAM_FLAGS, FAST_KSEG_RAM);
    a.jcc(Cc::E, lbl_limit);
    a.bind(lbl_priv_ok);

    // Check cycle budget.
    a.cmp_rr64(Reg::R13, Reg::R14);
    a.jcc(Cc::Ae, lbl_limit);

    // Direct-mapped tag lookup: slot = (edi >> 2) & DISPATCH_MASK; off = slot << 4.
    a.mov_rr32(Reg::Rax, Reg::Rdi);
    a.shr_ri32(Reg::Rax, 2);
    a.and_ri32(Reg::Rax, DISPATCH_MASK);
    a.shl_ri64(Reg::Rax, 4);
    a.cmp_mr32_sib(Reg::R15, Reg::Rax, 0, 0, Reg::Rdi);
    a.jcc(Cc::Ne, lbl_uncompiled);
    a.jmp_sib(Reg::R15, Reg::Rax, 0, 8);

    a.bind(lbl_limit);
    a.jmp_mem(Reg::Rbp, exit_at_rdi(EXIT_LIMIT));

    a.bind(lbl_uncompiled);
    a.jmp_mem(Reg::Rbp, exit_at_rdi(EXIT_UNCOMPILED));
}

#[inline]
fn is_branch_or_jump(w: Word) -> bool {
    match w.op() {
        op::J
        | op::JAL
        | op::BEQ
        | op::BNE
        | op::BLEZ
        | op::BGTZ
        | op::BEQL
        | op::BNEL
        | op::BLEZL
        | op::BGTZL => true,
        op::SPECIAL => matches!(w.funct(), special::JR | special::JALR),
        op::REGIMM => matches!(
            w.rt(),
            regimm::BLTZ
                | regimm::BGEZ
                | regimm::BLTZL
                | regimm::BGEZL
                | regimm::BLTZAL
                | regimm::BGEZAL
                | regimm::BLTZALL
                | regimm::BGEZALL
        ),
        op::COP1 => w.rs() == 0x08 && matches!(w.rt() & 0x1F, 0..=3),
        op::COP0 => w.rs() == 0x08 && matches!(w.rt() & 0x1F, 0..=3),
        _ => false,
    }
}

#[inline]
fn can_inline_non_branch(w: Word) -> bool {
    if w.0 == 0 {
        return true;
    }
    match w.op() {
        op::ADDI
        | op::ADDIU
        | op::DADDI
        | op::DADDIU
        | op::SLTI
        | op::SLTIU
        | op::ANDI
        | op::ORI
        | op::XORI
        | op::LUI
        | op::LB
        | op::LBU
        | op::LH
        | op::LHU
        | op::LW
        | op::LWU
        | op::LD
        | op::LQ
        | op::LWL
        | op::LWR
        | op::LDL
        | op::LDR
        | op::SB
        | op::SH
        | op::SW
        | op::SD
        | op::SQ
        | op::SWL
        | op::SWR
        | op::SDL
        | op::SDR
        | op::LWC1
        | op::SWC1
        | op::LQC2
        | op::SQC2
        | op::PREF => true,
        op::SPECIAL => matches!(
            w.funct(),
            special::SLL
                | special::SRL
                | special::SRA
                | special::SLLV
                | special::SRLV
                | special::SRAV
                | special::MOVZ
                | special::MOVN
                | special::SYNC
                | special::MFHI
                | special::MTHI
                | special::MFLO
                | special::MTLO
                | special::DSLLV
                | special::DSRLV
                | special::DSRAV
                | special::MULT
                | special::MULTU
                | special::DIV
                | special::DIVU
                | special::ADD
                | special::ADDU
                | special::SUB
                | special::SUBU
                | special::AND
                | special::OR
                | special::XOR
                | special::NOR
                | special::SLT
                | special::SLTU
                | special::DADD
                | special::DADDU
                | special::DSUB
                | special::DSUBU
                | special::DSLL
                | special::DSRL
                | special::DSRA
                | special::DSLL32
                | special::DSRL32
                | special::DSRA32
                | special::MFSA
                | special::MTSA
        ),
        op::REGIMM => matches!(w.rt(), regimm::MTSAB | regimm::MTSAH),
        op::MMI => match decode_mmi(w) {
            Some(ps2_ee::decode::MmiOp::Pmfhl) => w.sa() <= 4,
            Some(ps2_ee::decode::MmiOp::Pmthl) => w.sa() == 0,
            Some(_) => true,
            None => false,
        },
        op::COP0 => w.rs() == 0x00 || (w.rs() == 0x10 && matches!(w.funct(), 0x38 | 0x39)), // MFC0 / MFPS / MFPC / EI / DI
        op::CACHE => (w.rt() as u8) != 0x0E, // All BTAC, I-Cache (except IFL), and D-Cache ops
        op::COP1 => match w.rs() {
            0x00 | 0x02 | 0x04 | 0x06 => true, // MFC1 / CFC1 / MTC1 / CTC1
            0x10 => matches!(
                w.funct(),
                0x00..=0x07
                    | 0x16
                    | 0x18..=0x1A
                    | 0x1C..=0x1F
                    | 0x24
                    | 0x28
                    | 0x29
                    | 0x30
                    | 0x32
                    | 0x34
                    | 0x36
            ),
            0x14 => w.funct() == 0x20, // CVT.S.W
            _ => false,
        },
        op::COP2 => w.rs() != 0x08, // All non-branch COP2 / VU0 macro ops
        _ => false,
    }
}

/// Whether `w` is compiled as a one-instruction block by [`emit_system_block`]:
/// `SYSCALL`, `ERET`, `MTC0 EPC` and `MTC0 Status`. Every other COP0 write and
/// the TLB instructions step through the interpreter.
#[inline]
fn is_system_op(w: Word) -> bool {
    match w.op() {
        op::SPECIAL => w.funct() == special::SYSCALL,
        op::COP0 => match w.rs() {
            0x04 => matches!(w.rd() as u8, cop0_reg::EPC | cop0_reg::STATUS),
            0x10 => w.funct() == COP0_ERET,
            _ => false,
        },
        _ => false,
    }
}

/// Emits a block that holds one system instruction ([`is_system_op`]).
///
/// It takes one cycle and block entry already requires `cycles < limit`, so no
/// budget check is needed. [`jit_system_helper`] changes COP0 and says whether
/// compiled code may go on.
fn emit_system_block(
    a: &mut Asm,
    w: Word,
    pc: u32,
    no_stop_pc: bool,
    pending_links: &mut Vec<PendingLink>,
) {
    let next_pc = pc.wrapping_add(4);
    let lbl_slow = a.new_label();
    let is_mtc0 = w.op() == op::COP0 && w.rs() == 0x04;

    if w.op() == op::COP0 {
        a.test_mi8(Reg::Rbp, OFF_COP0_USABLE, 1);
        a.jcc(Cc::E, lbl_slow);
    }
    if is_mtc0 {
        if w.rt() == 0 {
            a.mov_ri32(ABI_ARG2, 0);
        } else {
            a.mov_rm32(ABI_ARG2, Reg::Rbx, gpr_lo(w.rt()));
        }
    }

    if is_mtc0 && w.rd() as u8 == cop0_reg::EPC {
        a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_COP0_PTR);
        a.mov_mr32(Reg::Rax, OFF_COP0_EPC, ABI_ARG2);
        a.add_ri64(Reg::R13, 1);
        emit_chain_dispatch_const(a, next_pc, no_stop_pc, pending_links);
    } else {
        a.mov_mi32(Reg::Rbp, OFF_PC, pc);
        a.mov_rr64(ABI_ARG0, Reg::Rbp);
        a.mov_ri32(ABI_ARG1, w.0);
        a.mov_rr64(ABI_ARG3, Reg::R13);
        a.call_mem(Reg::Rbp, OFF_SYSTEM_HELPER);
        let lbl_go = a.new_label();
        a.cmp_ri32(Reg::Rax, SYSTEM_INTERPRET as i32);
        a.jcc(Cc::E, lbl_slow);
        a.add_ri64(Reg::R13, 1);
        a.mov_rm32(Reg::Rdi, Reg::Rbp, OFF_PC);
        a.cmp_ri32(Reg::Rax, SYSTEM_GO_ON as i32);
        a.jcc(Cc::E, lbl_go);
        a.add_ri32(Reg::Rdi, 4);
        a.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rdi);
        a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
        a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT);
        a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        a.bind(lbl_go);
        if is_mtc0 {
            emit_chain_dispatch_const(a, next_pc, no_stop_pc, pending_links);
        } else {
            emit_chain_dispatch(a, no_stop_pc);
        }
    }

    a.bind(lbl_slow);
    a.mov_mi32(Reg::Rbp, OFF_PC, pc);
    a.mov_mi32(Reg::Rbp, OFF_NEXT_PC, next_pc);
    a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
    a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP_STEP);
    a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
}

/// Emits one inlineable non-branch R5900 instruction.
#[allow(clippy::too_many_arguments)]
fn emit_inline_insn(
    a: &mut Asm,
    w: Word,
    cur_pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: i32,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
    cold_mem_stubs: &mut Vec<ColdMemStub>,
) {
    let rs = w.rs();
    let rt = w.rt();
    let rd = w.rd();

    match w.op() {
        op::ADDI => {
            let slow = a.new_label();
            let dirty_before = ra.current_dirty_mask();
            slow_stubs.push(SlowStub {
                label: slow,
                pc: cur_pc,
                next_pc,
                next_pc_from_br_target: in_delay_slot,
                in_delay_slot,
                cycles_before,
                is_smc: false,
                post_io_exit: false,
                stall_limit_exit: false,
                dirty_mask: dirty_before,
                fpr_dirty_mask: guards.fpr.current_dirty_mask(),
            });
            ra.load_into_r32(a, Reg::Rax, rs);
            a.add_ri32(Reg::Rax, w.simm());
            a.jcc(Cc::O, slow);
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, Reg::Rax);
                a.movsxd(dst, Reg::Rax);
                ra.commit_dest(a, rt, dst);
            }
        }
        op::DADDI => {
            let slow = a.new_label();
            let dirty_before = ra.current_dirty_mask();
            slow_stubs.push(SlowStub {
                label: slow,
                pc: cur_pc,
                next_pc,
                next_pc_from_br_target: in_delay_slot,
                in_delay_slot,
                cycles_before,
                is_smc: false,
                post_io_exit: false,
                stall_limit_exit: false,
                dirty_mask: dirty_before,
                fpr_dirty_mask: guards.fpr.current_dirty_mask(),
            });
            ra.load_into_r64(a, Reg::Rax, rs);
            a.add_ri64(Reg::Rax, w.simm());
            a.jcc(Cc::O, slow);
            if rt != 0 {
                ra.commit_dest(a, rt, Reg::Rax);
            }
        }
        op::ADDIU => {
            if rt != 0 {
                let simm = w.simm();
                if rs == 0 {
                    ra.write_imm_sext32(a, rt, simm);
                } else if let Some(h_rs) = ra.ensure_loaded(a, rs) {
                    let dst = ra.dest_reg_or(rt, Reg::Rax);
                    if dst == h_rs {
                        if simm != 0 {
                            a.add_ri32(dst, simm);
                        }
                        a.movsxd(dst, dst);
                    } else if simm != 0 {
                        a.lea_mem32(dst, h_rs, simm);
                        a.movsxd(dst, dst);
                    } else {
                        a.movsxd(dst, h_rs);
                    }
                    ra.commit_dest(a, rt, dst);
                } else {
                    let dst = ra.dest_reg_or(rt, Reg::Rax);
                    if simm == 0 {
                        a.movsxd_rm(dst, Reg::Rbx, gpr_lo(rs));
                    } else {
                        a.mov_rm32(dst, Reg::Rbx, gpr_lo(rs));
                        a.add_ri32(dst, simm);
                        a.movsxd(dst, dst);
                    }
                    ra.commit_dest(a, rt, dst);
                }
            }
        }
        op::DADDIU => {
            if rt != 0 {
                let simm = w.simm();
                if rs == 0 {
                    ra.write_imm_sext32(a, rt, simm);
                } else if let Some(h_rs) = ra.ensure_loaded(a, rs) {
                    let dst = ra.dest_reg_or(rt, Reg::Rax);
                    if dst == h_rs {
                        if simm != 0 {
                            a.add_ri64(dst, simm);
                        }
                    } else if simm != 0 {
                        a.lea_mem(dst, h_rs, simm);
                    } else {
                        a.mov_rr64(dst, h_rs);
                    }
                    ra.commit_dest(a, rt, dst);
                } else {
                    let dst = ra.dest_reg_or(rt, Reg::Rax);
                    a.mov_rm64(dst, Reg::Rbx, gpr_lo(rs));
                    if simm != 0 {
                        a.add_ri64(dst, simm);
                    }
                    ra.commit_dest(a, rt, dst);
                }
            }
        }
        op::SLTI => {
            if rt != 0 {
                if let Some(h_rs) = ra.ensure_loaded(a, rs) {
                    a.cmp_ri64(h_rs, w.simm());
                } else {
                    a.cmp_mi64(Reg::Rbx, gpr_lo(rs), w.simm());
                }
                let dst = ra.dest_reg_or(rt, Reg::Rax);
                a.setcc(Cc::L, dst);
                a.movzx_rr8_32(dst, dst);
                ra.commit_dest(a, rt, dst);
            }
        }
        op::SLTIU => {
            if rt != 0 {
                if let Some(h_rs) = ra.ensure_loaded(a, rs) {
                    a.cmp_ri64(h_rs, w.simm());
                } else {
                    a.cmp_mi64(Reg::Rbx, gpr_lo(rs), w.simm());
                }
                let dst = ra.dest_reg_or(rt, Reg::Rax);
                a.setcc(Cc::B, dst);
                a.movzx_rr8_32(dst, dst);
                ra.commit_dest(a, rt, dst);
            }
        }
        op::ANDI => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, Reg::Rax);
                ra.load_into_r64(a, dst, rs);
                a.and_ri64(dst, i32::from(w.imm()));
                ra.commit_dest(a, rt, dst);
            }
        }
        op::ORI => {
            if rt != 0 {
                let imm = i32::from(w.imm());
                if rs == 0 {
                    ra.write_imm_sext32(a, rt, imm);
                } else {
                    let dst = ra.dest_reg_or(rt, Reg::Rax);
                    ra.load_into_r64(a, dst, rs);
                    if imm != 0 {
                        a.or_ri64(dst, imm);
                    }
                    ra.commit_dest(a, rt, dst);
                }
            }
        }
        op::XORI => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, Reg::Rax);
                ra.load_into_r64(a, dst, rs);
                a.xor_ri64(dst, i32::from(w.imm()));
                ra.commit_dest(a, rt, dst);
            }
        }
        op::LUI => {
            if rt != 0 {
                let val = (i32::from(w.imm() as i16)) << 16;
                ra.write_imm_sext32(a, rt, val);
            }
        }
        op::LB
        | op::LBU
        | op::LH
        | op::LHU
        | op::LW
        | op::LWU
        | op::LD
        | op::LQ
        | op::LWL
        | op::LWR
        | op::LDL
        | op::LDR
        | op::LWC1
        | op::LQC2 => {
            emit_load(
                a,
                w,
                cur_pc,
                next_pc,
                in_delay_slot,
                cycles_before,
                ra,
                guards,
                slow_stubs,
                cold_mem_stubs,
            );
        }
        op::SB
        | op::SH
        | op::SW
        | op::SD
        | op::SQ
        | op::SWL
        | op::SWR
        | op::SDL
        | op::SDR
        | op::SWC1
        | op::SQC2 => {
            emit_store(
                a,
                w,
                cur_pc,
                next_pc,
                in_delay_slot,
                cycles_before,
                ra,
                guards,
                slow_stubs,
                cold_mem_stubs,
            );
        }
        op::SPECIAL => emit_special(
            a,
            w,
            rs,
            rt,
            rd,
            cur_pc,
            next_pc,
            in_delay_slot,
            cycles_before,
            ra,
            guards.fpr.current_dirty_mask(),
            slow_stubs,
        ),
        op::REGIMM => {
            // MTSAB (0x18): SA = (GPR[rs][3..0] ^ imm[3..0])
            // MTSAH (0x19): SA = ((GPR[rs][2..0] ^ imm[2..0]) * 2)
            if rs == 0 {
                let imm = u32::from(w.imm());
                let sa = if rt == regimm::MTSAB { imm & 0x0F } else { (imm & 0x07) * 2 };
                a.mov_mi32(Reg::Rbx, OFF_SA, sa);
            } else {
                ra.load_into_r32(a, Reg::Rax, rs);
                let imm = i32::from(w.imm());
                if imm != 0 {
                    a.xor_ri64(Reg::Rax, imm);
                }
                if rt == regimm::MTSAB {
                    a.and_ri32(Reg::Rax, 0x0F);
                } else {
                    a.and_ri32(Reg::Rax, 0x07);
                    a.shl_ri32(Reg::Rax, 1);
                }
                a.mov_mr32(Reg::Rbx, OFF_SA, Reg::Rax);
            }
        }
        op::MMI => emit_mmi(a, w, rs, rt, rd, ra, &mut guards.fpr),
        op::COP0 => {
            if w.rs() == 0x10 && matches!(w.funct(), 0x38 | 0x39) {
                // EI (0x38) / DI (0x39): obey Status.EDI without exiting JIT unless
                // EI unmasks an already-pending interrupt.
                let lbl_done = a.new_label();
                a.test_mi8(Reg::Rbp, OFF_EI_DI_ENABLED, 1);
                a.jcc(Cc::E, lbl_done);
                a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_COP0_PTR);
                a.mov_rm32(Reg::Rax, Reg::Rdx, OFF_COP0_STATUS);
                if w.funct() == 0x38 {
                    a.or_ri32(Reg::Rax, status::EIE);
                    a.mov_mr32(Reg::Rdx, OFF_COP0_STATUS, Reg::Rax);
                    // Exit to take IRQ only if IE=1, EXL=0, ERL=0, and (Status & Cause & 0x8C00) != 0.
                    let lbl_irq_exit = a.new_label();
                    slow_stubs.push(SlowStub {
                        label: lbl_irq_exit,
                        pc: cur_pc,
                        next_pc,
                        next_pc_from_br_target: in_delay_slot,
                        in_delay_slot,
                        cycles_before,
                        is_smc: false,
                        post_io_exit: true,
                        stall_limit_exit: false,
                        dirty_mask: ra.current_dirty_mask(),
                        fpr_dirty_mask: guards.fpr.current_dirty_mask(),
                    });
                    a.test_ri32(Reg::Rax, status::IE);
                    a.jcc(Cc::E, lbl_done);
                    a.test_ri32(Reg::Rax, status::EXL | status::ERL);
                    a.jcc(Cc::Ne, lbl_done);
                    a.mov_rm32(Reg::Rcx, Reg::Rdx, OFF_COP0_CAUSE);
                    a.and_ri32(Reg::Rcx, !ps2_ee::cop0::cause::IP_TIMER);
                    a.movzx_rm8(Reg::Rsi, Reg::Rdx, OFF_COP0_TIMER_PENDING);
                    a.shl_ri32(Reg::Rsi, 15);
                    a.or_rr32(Reg::Rcx, Reg::Rsi);
                    a.and_rr64(Reg::Rax, Reg::Rcx);
                    a.test_ri32(Reg::Rax, 0x8C00);
                    a.jcc(Cc::Ne, lbl_irq_exit);
                } else {
                    a.and_ri32(Reg::Rax, !status::EIE);
                    a.mov_mr32(Reg::Rdx, OFF_COP0_STATUS, Reg::Rax);
                }
                a.bind(lbl_done);
            } else {
                // MFC0 / MFPS / MFPC (rs == 0x00).
                if !guards.cop0_checked {
                    let slow = a.new_label();
                    slow_stubs.push(SlowStub {
                        label: slow,
                        pc: cur_pc,
                        next_pc,
                        next_pc_from_br_target: in_delay_slot,
                        in_delay_slot,
                        cycles_before,
                        is_smc: false,
                        post_io_exit: false,
                        stall_limit_exit: false,
                        dirty_mask: ra.current_dirty_mask(),
                        fpr_dirty_mask: guards.fpr.current_dirty_mask(),
                    });
                    a.test_mi8(Reg::Rbp, OFF_COP0_USABLE, 1);
                    a.jcc(Cc::E, slow);
                    guards.cop0_checked = true;
                }
                let cop_rd = w.rd() as u8;
                if matches!(cop_rd, cop0_reg::RANDOM | cop0_reg::PERF) {
                    // `Random` and `Perf` sync COP0 state via helper; helper does not touch `ee.gpr`.
                    ra.flush_and_invalidate_caller_saved(a);
                    guards.fpr.flush_and_invalidate_all(a);
                    a.mov_rr64(ABI_ARG0, Reg::Rbp);
                    a.mov_ri32(ABI_ARG1, w.0);
                    a.lea_mem(ABI_ARG2, Reg::R13, cycles_before);
                    a.call_mem(Reg::Rbp, OFF_MFC0_HELPER);
                    if rt != 0 {
                        let dst = ra.dest_reg_or(rt, Reg::Rax);
                        a.movsxd(dst, Reg::Rax);
                        ra.commit_dest(a, rt, dst);
                    }
                } else if rt != 0 {
                    if cop_rd == cop0_reg::COUNT {
                        a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_COP0_PTR);
                        a.lea_mem32(Reg::Rax, Reg::R13, cycles_before);
                        a.sub_rm32(Reg::Rax, Reg::Rdx, OFF_COP0_TIMER_AT);
                        a.add_rm32(Reg::Rax, Reg::Rdx, OFF_COP0_TIMER_COUNT);
                        let dst = ra.dest_reg_or(rt, Reg::Rax);
                        a.movsxd(dst, Reg::Rax);
                        ra.commit_dest(a, rt, dst);
                    } else if cop_rd == cop0_reg::CAUSE {
                        a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_COP0_PTR);
                        a.mov_rm32(Reg::Rax, Reg::Rdx, OFF_COP0_CAUSE);
                        a.and_ri32(Reg::Rax, !ps2_ee::cop0::cause::IP_TIMER);
                        a.movzx_rm8(Reg::Rcx, Reg::Rdx, OFF_COP0_TIMER_PENDING);
                        a.shl_ri32(Reg::Rcx, 15);
                        a.or_rr32(Reg::Rax, Reg::Rcx);
                        let dst = ra.dest_reg_or(rt, Reg::Rax);
                        a.movsxd(dst, Reg::Rax);
                        ra.commit_dest(a, rt, dst);
                    } else if let Some(off) = cop0_direct_field_offset(cop_rd) {
                        a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_COP0_PTR);
                        let dst = ra.dest_reg_or(rt, Reg::Rax);
                        a.movsxd_rm(dst, Reg::Rdx, off);
                        ra.commit_dest(a, rt, dst);
                    } else {
                        ra.write_imm_sext32(a, rt, 0);
                    }
                }
            }
        }
        op::CACHE => {
            let slow = a.new_label();
            let is_btac_nop = matches!(w.rt() as u8, 0x02 | 0x06 | 0x0A | 0x0C);
            if !guards.cop0_checked {
                let slow_cop0 = a.new_label();
                slow_stubs.push(SlowStub {
                    label: slow_cop0,
                    pc: cur_pc,
                    next_pc,
                    next_pc_from_br_target: in_delay_slot,
                    in_delay_slot,
                    cycles_before,
                    is_smc: false,
                    post_io_exit: false,
                    stall_limit_exit: false,
                    dirty_mask: ra.current_dirty_mask(),
                    fpr_dirty_mask: guards.fpr.current_dirty_mask(),
                });
                a.test_mi8(Reg::Rbp, OFF_COP0_USABLE, 1);
                a.jcc(Cc::E, slow_cop0);
                guards.cop0_checked = true;
            }
            // BTAC sub-ops (`0x02 | 0x06 | 0x0A | 0x0C`) are no-ops when COP0 is usable;
            // all other non-IFL sub-ops run through zero-exit `jit_cache_helper`.
            if !is_btac_nop {
                ra.flush_and_invalidate_all(a);
                guards.fpr.flush_and_invalidate_all(a);
                slow_stubs.push(SlowStub {
                    label: slow,
                    pc: cur_pc,
                    next_pc,
                    next_pc_from_br_target: in_delay_slot,
                    in_delay_slot,
                    cycles_before,
                    is_smc: false,
                    post_io_exit: false,
                    stall_limit_exit: false,
                    dirty_mask: 0,
                    fpr_dirty_mask: 0,
                });
                a.mov_rr64(ABI_ARG0, Reg::Rbp);
                a.mov_ri32(ABI_ARG1, w.0);
                a.call_mem(Reg::Rbp, OFF_CACHE_HELPER);
                a.test_rr32(Reg::Rax, Reg::Rax);
                a.jcc(Cc::Ne, slow);
            }
        }
        op::COP1 => {
            emit_cop1(a, w, cur_pc, next_pc, in_delay_slot, cycles_before, ra, guards, slow_stubs);
        }
        op::COP2 => {
            let slow_guard = a.new_label();
            let dirty_before_guard = ra.current_dirty_mask();
            if !guards.cu2_checked {
                slow_stubs.push(SlowStub {
                    label: slow_guard,
                    pc: cur_pc,
                    next_pc,
                    next_pc_from_br_target: in_delay_slot,
                    in_delay_slot,
                    cycles_before,
                    is_smc: false,
                    post_io_exit: false,
                    stall_limit_exit: false,
                    dirty_mask: dirty_before_guard,
                    fpr_dirty_mask: guards.fpr.current_dirty_mask(),
                });
                a.test_mi8(Reg::Rbp, OFF_CU2_ENABLED, 1);
                a.jcc(Cc::E, slow_guard);
                guards.cu2_checked = true;
            }

            let slow_helper = a.new_label();
            let stall_limit = a.new_label();
            slow_stubs.push(SlowStub {
                label: slow_helper,
                pc: cur_pc,
                next_pc,
                next_pc_from_br_target: in_delay_slot,
                in_delay_slot,
                cycles_before,
                is_smc: false,
                post_io_exit: false,
                stall_limit_exit: false,
                dirty_mask: 0,
                fpr_dirty_mask: 0,
            });
            slow_stubs.push(SlowStub {
                label: stall_limit,
                pc: cur_pc,
                next_pc,
                next_pc_from_br_target: in_delay_slot,
                in_delay_slot,
                cycles_before,
                is_smc: false,
                post_io_exit: false,
                stall_limit_exit: true,
                dirty_mask: 0,
                fpr_dirty_mask: 0,
            });

            // Fast inline SSE2 path for QMFC2/QMTC2/CFC2/CTC2 and hot VU0 macro
            // ops while VU0 does nothing that touches them (zero extern "C" call overhead).
            if let Some(unless) = cop2_inline_unless(w.0) {
                let fmt = ((w.0 >> 21) & 0x1F) as u8;
                if fmt == 0x06 {
                    // Ensure `CTC2` source is loaded before splitting hot/cold paths.
                    let _ = ra.ensure_loaded(a, rt);
                }
                let dirty_before = ra.current_dirty_mask();
                let fpr_dirty_before = guards.fpr.current_dirty_mask();
                let lbl_helper = a.new_label();
                let lbl_cop2_done = a.new_label();
                let func = (w.0 & 0x3F) as u8;
                let op2 = (func & 3) | ((((w.0 >> 6) & 0x1F) as u8) << 2);
                let is_fdiv_op = fmt >= 0x10 && func >= 0x3C && matches!(op2, 0x38..=0x3A);
                let is_vwaitq = fmt >= 0x10 && func >= 0x3C && op2 == 0x3B;
                let is_vnop = fmt >= 0x10 && func >= 0x3C && op2 == 0x2F;
                let skip_flags =
                    guards.fast_math && ((guards.cop2_skip_flags >> cycles_before) & 1 != 0);
                let is_qmtc2_i = fmt == 0x05 && (w.0 & 1) != 0;
                let is_qmfc2_i = fmt == 0x01 && (w.0 & 1) != 0;
                let is_macro_sync = fmt >= 0x10
                    && !is_vcallms(w.0)
                    && !is_fdiv_op
                    && !is_vwaitq
                    && !is_vnop
                    && (unless == VU0_RUNS || unless == (VU0_RUNS | VU0_DIVIDES));
                let is_macro_flag_writer = is_macro_sync
                    && !skip_flags
                    && !matches!(func, 0x10..=0x17 | 0x1D | 0x1F | 0x2B | 0x2F)
                    && !(func >= 0x3C && matches!(op2, 0x10..=0x17 | 0x1D | 0x2F..=0x31));
                let eff_unless =
                    if is_macro_flag_writer { unless | VU0_DIRECT_PENDING } else { unless };
                let direct_sync = if is_qmtc2_i {
                    Some(DirectVu0Sync {
                        lbl_sync: a.new_label(),
                        lbl_inline: a.new_label(),
                        inline_unless: VU0_RUNS,
                        is_qmtc2_i: true,
                        rd: w.rd() as u8,
                        vnop_fallback: false,
                    })
                } else if is_qmfc2_i {
                    Some(DirectVu0Sync {
                        lbl_sync: a.new_label(),
                        lbl_inline: a.new_label(),
                        inline_unless: VU0_RUNS,
                        is_qmtc2_i: false,
                        rd: 0,
                        vnop_fallback: false,
                    })
                } else if is_vnop {
                    Some(DirectVu0Sync {
                        lbl_sync: a.new_label(),
                        lbl_inline: lbl_cop2_done,
                        inline_unless: VU0_RUNS,
                        is_qmtc2_i: false,
                        rd: 0,
                        vnop_fallback: false,
                    })
                } else if is_macro_sync {
                    Some(DirectVu0Sync {
                        lbl_sync: a.new_label(),
                        lbl_inline: a.new_label(),
                        inline_unless: eff_unless,
                        is_qmtc2_i: false,
                        rd: 0,
                        vnop_fallback: true,
                    })
                } else {
                    None
                };
                let busy_target = direct_sync.map_or(lbl_helper, |ds| ds.lbl_sync);
                if (eff_unless & VU0_DIVIDES) != 0 && !is_vcallms(w.0) && fmt != 0x06 {
                    let other_busy = eff_unless & !VU0_DIVIDES;
                    if other_busy != 0 {
                        a.test_mi8(Reg::Rbp, OFF_VU0_BUSY, other_busy);
                        a.jcc(Cc::Ne, busy_target);
                    }
                    emit_vu0_fdiv_commit_inline(
                        a,
                        cycles_before,
                        is_fdiv_op || is_vwaitq,
                        lbl_helper,
                    );
                } else {
                    a.test_mi8(Reg::Rbp, OFF_VU0_BUSY, eff_unless);
                    a.jcc(Cc::Ne, busy_target);
                }
                if let Some(ds) = direct_sync
                    && ds.lbl_inline != lbl_cop2_done
                {
                    a.bind(ds.lbl_inline);
                }
                if is_vcallms(w.0) {
                    emit_vu0_call(a, w.0, cycles_before, lbl_helper);
                } else if is_fdiv_op {
                    emit_vu0_fdiv_inline(a, w.0, cycles_before, lbl_helper);
                } else {
                    emit_cop2_sse2(a, w.0, lbl_helper, guards.fast_math, skip_flags, ra);
                }
                let valid_after = ra.valid_mask;
                let fpr_valid_after = guards.fpr.valid_mask;
                a.bind(lbl_cop2_done);
                guards.cop2_cold.push(ColdCop2Stub {
                    label: lbl_helper,
                    direct_sync,
                    lbl_done: lbl_cop2_done,
                    slow_helper,
                    stall_limit,
                    word: w.0,
                    cycles_before,
                    dirty_before,
                    valid_after,
                    fpr_dirty_before,
                    fpr_valid_after,
                });
            } else {
                ra.flush_and_invalidate_all(a);
                guards.fpr.flush_and_invalidate_all(a);
                a.mov_rr64(ABI_ARG0, Reg::Rbp);
                a.mov_ri32(ABI_ARG1, w.0);
                a.lea_mem(ABI_ARG2, Reg::R13, cycles_before);
                a.call_mem(Reg::Rbp, OFF_COP2_HELPER);
                a.cmp_ri32(Reg::Rax, 1);
                a.jcc(Cc::E, slow_helper);
                a.cmp_ri32(Reg::Rax, 2);
                a.jcc(Cc::E, stall_limit);
                a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_STALL_DELTA);
                a.add_rr64(Reg::R13, Reg::Rdx);
                a.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
            }
        }
        op::PREF => {}
        _ => unreachable!("non-inlineable op passed to emit_inline_insn"),
    }
}

/// Emits native x86_64 32-bit signed/unsigned division (`DIV`/`DIVU`/`DIV1`/`DIVU1`)
/// matching R5900 zero-divisor and `i32::MIN / -1` edge cases bit-for-bit without
/// an `extern "C"` call.
fn emit_inline_div(
    a: &mut Asm,
    rs: usize,
    rt: usize,
    is_unsigned: bool,
    is_pipe1: bool,
    ra: &mut EeRegAlloc,
) {
    let (off_lo, off_hi) = if is_pipe1 { (OFF_LO1, OFF_HI1) } else { (OFF_LO, OFF_HI) };
    let lbl_div0 = a.new_label();
    let lbl_done = a.new_label();
    ra.load_into_r32(a, Reg::Rax, rs);
    ra.load_into_r32(a, Reg::Rcx, rt);
    a.test_rr32(Reg::Rcx, Reg::Rcx);
    a.jcc(Cc::E, lbl_div0);
    if is_unsigned {
        a.xor_rr32(Reg::Rdx, Reg::Rdx);
        a.div_r32(Reg::Rcx);
        a.movsxd(Reg::Rax, Reg::Rax);
        a.movsxd(Reg::Rdx, Reg::Rdx);
        a.mov_mr64(Reg::Rbx, off_lo, Reg::Rax);
        a.mov_mr64(Reg::Rbx, off_hi, Reg::Rdx);
        a.jmp(lbl_done);

        a.bind(lbl_div0);
        a.mov_mi64_sext32(Reg::Rbx, off_lo, -1);
        a.movsxd(Reg::Rax, Reg::Rax);
        a.mov_mr64(Reg::Rbx, off_hi, Reg::Rax);
        a.bind(lbl_done);
    } else {
        let lbl_normal = a.new_label();
        a.cmp_ri32(Reg::Rcx, -1);
        a.jcc(Cc::Ne, lbl_normal);
        a.cmp_ri32(Reg::Rax, i32::MIN);
        a.jcc(Cc::Ne, lbl_normal);
        a.mov_mi64_sext32(Reg::Rbx, off_lo, i32::MIN);
        a.mov_mi64_sext32(Reg::Rbx, off_hi, 0);
        a.jmp(lbl_done);

        a.bind(lbl_normal);
        a.cdq();
        a.idiv_r32(Reg::Rcx);
        a.movsxd(Reg::Rax, Reg::Rax);
        a.movsxd(Reg::Rdx, Reg::Rdx);
        a.mov_mr64(Reg::Rbx, off_lo, Reg::Rax);
        a.mov_mr64(Reg::Rbx, off_hi, Reg::Rdx);
        a.jmp(lbl_done);

        a.bind(lbl_div0);
        a.movsxd(Reg::Rdx, Reg::Rax);
        a.mov_mr64(Reg::Rbx, off_hi, Reg::Rdx);
        a.mov_ri32(Reg::Rcx, 1);
        a.mov_ri32(Reg::Rdx, u32::MAX);
        a.test_rr32(Reg::Rax, Reg::Rax);
        a.cmovcc32(Cc::Ns, Reg::Rcx, Reg::Rdx);
        a.movsxd(Reg::Rcx, Reg::Rcx);
        a.mov_mr64(Reg::Rbx, off_lo, Reg::Rcx);
        a.bind(lbl_done);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_special(
    a: &mut Asm,
    w: Word,
    rs: usize,
    rt: usize,
    rd: usize,
    cur_pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: i32,
    ra: &mut EeRegAlloc,
    fpr_dirty_mask: u8,
    slow_stubs: &mut Vec<SlowStub>,
) {
    match w.funct() {
        special::SYNC => {}
        special::SLL => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r32(a, dst, rt);
                let sa = w.sa();
                if sa != 0 {
                    a.shl_ri32(dst, sa);
                }
                a.movsxd(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SRL => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r32(a, dst, rt);
                let sa = w.sa();
                if sa != 0 {
                    a.shr_ri32(dst, sa);
                }
                a.movsxd(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SRA => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r32(a, dst, rt);
                let sa = w.sa();
                if sa != 0 {
                    a.sar_ri32(dst, sa);
                }
                a.movsxd(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SLLV => {
            if rd != 0 {
                ra.load_into_r32(a, Reg::Rcx, rs);
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r32(a, dst, rt);
                a.shl_cl32(dst);
                a.movsxd(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SRLV => {
            if rd != 0 {
                ra.load_into_r32(a, Reg::Rcx, rs);
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r32(a, dst, rt);
                a.shr_cl32(dst);
                a.movsxd(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SRAV => {
            if rd != 0 {
                ra.load_into_r32(a, Reg::Rcx, rs);
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r32(a, dst, rt);
                a.sar_cl32(dst);
                a.movsxd(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSLL => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r64(a, dst, rt);
                let sa = w.sa();
                if sa != 0 {
                    a.shl_ri64(dst, sa);
                }
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSRL => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r64(a, dst, rt);
                let sa = w.sa();
                if sa != 0 {
                    a.shr_ri64(dst, sa);
                }
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSRA => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r64(a, dst, rt);
                let sa = w.sa();
                if sa != 0 {
                    a.sar_ri64(dst, sa);
                }
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSLL32 => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r64(a, dst, rt);
                a.shl_ri64(dst, w.sa() + 32);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSRL32 => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r64(a, dst, rt);
                a.shr_ri64(dst, w.sa() + 32);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSRA32 => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r64(a, dst, rt);
                a.sar_ri64(dst, w.sa() + 32);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSLLV => {
            if rd != 0 {
                ra.load_into_r32(a, Reg::Rcx, rs);
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r64(a, dst, rt);
                a.shl_cl64(dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSRLV => {
            if rd != 0 {
                ra.load_into_r32(a, Reg::Rcx, rs);
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r64(a, dst, rt);
                a.shr_cl64(dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSRAV => {
            if rd != 0 {
                ra.load_into_r32(a, Reg::Rcx, rs);
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                ra.load_into_r64(a, dst, rt);
                a.sar_cl64(dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::ADD => {
            let slow = a.new_label();
            let dirty_before = ra.current_dirty_mask();
            slow_stubs.push(SlowStub {
                label: slow,
                pc: cur_pc,
                next_pc,
                next_pc_from_br_target: in_delay_slot,
                in_delay_slot,
                cycles_before,
                is_smc: false,
                post_io_exit: false,
                stall_limit_exit: false,
                dirty_mask: dirty_before,
                fpr_dirty_mask,
            });
            ra.load_into_r32(a, Reg::Rax, rs);
            if let Some(h_rt) = ra.ensure_loaded(a, rt) {
                a.add_rr32(Reg::Rax, h_rt);
            } else if rt != 0 {
                a.add_rm32(Reg::Rax, Reg::Rbx, gpr_lo(rt));
            }
            a.jcc(Cc::O, slow);
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                a.movsxd(dst, Reg::Rax);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SUB => {
            let slow = a.new_label();
            let dirty_before = ra.current_dirty_mask();
            slow_stubs.push(SlowStub {
                label: slow,
                pc: cur_pc,
                next_pc,
                next_pc_from_br_target: in_delay_slot,
                in_delay_slot,
                cycles_before,
                is_smc: false,
                post_io_exit: false,
                stall_limit_exit: false,
                dirty_mask: dirty_before,
                fpr_dirty_mask,
            });
            ra.load_into_r32(a, Reg::Rax, rs);
            if let Some(h_rt) = ra.ensure_loaded(a, rt) {
                a.sub_rr32(Reg::Rax, h_rt);
            } else if rt != 0 {
                a.sub_rm32(Reg::Rax, Reg::Rbx, gpr_lo(rt));
            }
            a.jcc(Cc::O, slow);
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                a.movsxd(dst, Reg::Rax);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DADD => {
            let slow = a.new_label();
            let dirty_before = ra.current_dirty_mask();
            slow_stubs.push(SlowStub {
                label: slow,
                pc: cur_pc,
                next_pc,
                next_pc_from_br_target: in_delay_slot,
                in_delay_slot,
                cycles_before,
                is_smc: false,
                post_io_exit: false,
                stall_limit_exit: false,
                dirty_mask: dirty_before,
                fpr_dirty_mask,
            });
            ra.load_into_r64(a, Reg::Rax, rs);
            if let Some(h_rt) = ra.ensure_loaded(a, rt) {
                a.add_rr64(Reg::Rax, h_rt);
            } else if rt != 0 {
                a.add_rm64(Reg::Rax, Reg::Rbx, gpr_lo(rt));
            }
            a.jcc(Cc::O, slow);
            if rd != 0 {
                ra.commit_dest(a, rd, Reg::Rax);
            }
        }
        special::DSUB => {
            let slow = a.new_label();
            let dirty_before = ra.current_dirty_mask();
            slow_stubs.push(SlowStub {
                label: slow,
                pc: cur_pc,
                next_pc,
                next_pc_from_br_target: in_delay_slot,
                in_delay_slot,
                cycles_before,
                is_smc: false,
                post_io_exit: false,
                stall_limit_exit: false,
                dirty_mask: dirty_before,
                fpr_dirty_mask,
            });
            ra.load_into_r64(a, Reg::Rax, rs);
            if let Some(h_rt) = ra.ensure_loaded(a, rt) {
                a.sub_rr64(Reg::Rax, h_rt);
            } else if rt != 0 {
                a.sub_rm64(Reg::Rax, Reg::Rbx, gpr_lo(rt));
            }
            a.jcc(Cc::O, slow);
            if rd != 0 {
                ra.commit_dest(a, rd, Reg::Rax);
            }
        }
        special::ADDU => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                if rs == 0 {
                    ra.load_into_sext32(a, dst, rt);
                } else if rt == 0 {
                    ra.load_into_sext32(a, dst, rs);
                } else {
                    let (lhs, rhs) = if rd == rt { (rt, rs) } else { (rs, rt) };
                    ra.load_into_r32(a, dst, lhs);
                    if let Some(h_rhs) = ra.ensure_loaded(a, rhs) {
                        a.add_rr32(dst, h_rhs);
                    } else {
                        a.add_rm32(dst, Reg::Rbx, gpr_lo(rhs));
                    }
                    a.movsxd(dst, dst);
                }
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SUBU => {
            if rd != 0 {
                let h_rt = ra.ensure_loaded(a, rt);
                let dst = if ra.reg_of(rd).is_some() && rd != rt {
                    ra.reg_of(rd).unwrap()
                } else {
                    Reg::Rax
                };
                ra.load_into_r32(a, dst, rs);
                if let Some(h) = h_rt {
                    a.sub_rr32(dst, h);
                } else if rt != 0 {
                    a.sub_rm32(dst, Reg::Rbx, gpr_lo(rt));
                }
                a.movsxd(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DADDU => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                if rs == 0 {
                    ra.load_into_r64(a, dst, rt);
                } else if rt == 0 {
                    ra.load_into_r64(a, dst, rs);
                } else {
                    let (lhs, rhs) = if rd == rt { (rt, rs) } else { (rs, rt) };
                    ra.load_into_r64(a, dst, lhs);
                    if let Some(h_rhs) = ra.ensure_loaded(a, rhs) {
                        a.add_rr64(dst, h_rhs);
                    } else {
                        a.add_rm64(dst, Reg::Rbx, gpr_lo(rhs));
                    }
                }
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSUBU => {
            if rd != 0 {
                let h_rt = ra.ensure_loaded(a, rt);
                let dst = if ra.reg_of(rd).is_some() && rd != rt {
                    ra.reg_of(rd).unwrap()
                } else {
                    Reg::Rax
                };
                ra.load_into_r64(a, dst, rs);
                if let Some(h) = h_rt {
                    a.sub_rr64(dst, h);
                } else if rt != 0 {
                    a.sub_rm64(dst, Reg::Rbx, gpr_lo(rt));
                }
                ra.commit_dest(a, rd, dst);
            }
        }
        special::AND => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                if rs == 0 || rt == 0 {
                    ra.write_imm_sext32(a, rd, 0);
                } else {
                    let (lhs, rhs) = if rd == rt { (rt, rs) } else { (rs, rt) };
                    ra.load_into_r64(a, dst, lhs);
                    if let Some(h_rhs) = ra.ensure_loaded(a, rhs) {
                        a.and_rr64(dst, h_rhs);
                    } else {
                        a.and_rm64(dst, Reg::Rbx, gpr_lo(rhs));
                    }
                    ra.commit_dest(a, rd, dst);
                }
            }
        }
        special::OR => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                if rt == 0 {
                    ra.load_into_r64(a, dst, rs);
                } else if rs == 0 {
                    ra.load_into_r64(a, dst, rt);
                } else {
                    let (lhs, rhs) = if rd == rt { (rt, rs) } else { (rs, rt) };
                    ra.load_into_r64(a, dst, lhs);
                    if let Some(h_rhs) = ra.ensure_loaded(a, rhs) {
                        a.or_rr64(dst, h_rhs);
                    } else {
                        a.or_rm64(dst, Reg::Rbx, gpr_lo(rhs));
                    }
                }
                ra.commit_dest(a, rd, dst);
            }
        }
        special::XOR => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                if rs == rt {
                    ra.write_imm_sext32(a, rd, 0);
                } else {
                    let (lhs, rhs) = if rd == rt { (rt, rs) } else { (rs, rt) };
                    ra.load_into_r64(a, dst, lhs);
                    if let Some(h_rhs) = ra.ensure_loaded(a, rhs) {
                        a.xor_rr64(dst, h_rhs);
                    } else if rhs != 0 {
                        a.xor_rm64(dst, Reg::Rbx, gpr_lo(rhs));
                    }
                    ra.commit_dest(a, rd, dst);
                }
            }
        }
        special::NOR => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                let (lhs, rhs) = if rd == rt { (rt, rs) } else { (rs, rt) };
                ra.load_into_r64(a, dst, lhs);
                if let Some(h_rhs) = ra.ensure_loaded(a, rhs) {
                    a.or_rr64(dst, h_rhs);
                } else if rhs != 0 {
                    a.or_rm64(dst, Reg::Rbx, gpr_lo(rhs));
                }
                a.not_r64(dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SLT => {
            if rd != 0 {
                let h_rs = ra.ensure_loaded(a, rs);
                let h_rt = ra.ensure_loaded(a, rt);
                if rt == 0 {
                    if let Some(h) = h_rs {
                        a.cmp_ri64(h, 0);
                    } else {
                        a.cmp_mi64(Reg::Rbx, gpr_lo(rs), 0);
                    }
                } else if let Some(hr) = h_rs {
                    if let Some(ht) = h_rt {
                        a.cmp_rr64(hr, ht);
                    } else {
                        a.cmp_rm64(hr, Reg::Rbx, gpr_lo(rt));
                    }
                } else {
                    ra.load_into_r64(a, Reg::Rax, rs);
                    if let Some(ht) = h_rt {
                        a.cmp_rr64(Reg::Rax, ht);
                    } else {
                        a.cmp_rm64(Reg::Rax, Reg::Rbx, gpr_lo(rt));
                    }
                }
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                a.setcc(Cc::L, dst);
                a.movzx_rr8_32(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SLTU => {
            if rd != 0 {
                let h_rs = ra.ensure_loaded(a, rs);
                let h_rt = ra.ensure_loaded(a, rt);
                let cc = if rs == 0 {
                    if let Some(ht) = h_rt {
                        a.test_rr64(ht, ht);
                    } else {
                        a.cmp_mi64(Reg::Rbx, gpr_lo(rt), 0);
                    }
                    Cc::Ne
                } else if let Some(hr) = h_rs {
                    if let Some(ht) = h_rt {
                        a.cmp_rr64(hr, ht);
                    } else if rt == 0 {
                        a.cmp_ri64(hr, 0);
                    } else {
                        a.cmp_rm64(hr, Reg::Rbx, gpr_lo(rt));
                    }
                    Cc::B
                } else {
                    ra.load_into_r64(a, Reg::Rax, rs);
                    if let Some(ht) = h_rt {
                        a.cmp_rr64(Reg::Rax, ht);
                    } else {
                        a.cmp_rm64(Reg::Rax, Reg::Rbx, gpr_lo(rt));
                    }
                    Cc::B
                };
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                a.setcc(cc, dst);
                a.movzx_rr8_32(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::MOVZ | special::MOVN => {
            if rd != 0 {
                let is_movz = w.funct() == special::MOVZ;
                if let Some(h_rd) = ra.ensure_loaded(a, rd) {
                    let h_rs = ra.ensure_loaded(a, rs);
                    let h_rt = ra.ensure_loaded(a, rt);
                    let src_reg = if let Some(h) = h_rs {
                        Some(h)
                    } else if rs == 0 {
                        a.xor_rr32(Reg::Rax, Reg::Rax);
                        Some(Reg::Rax)
                    } else {
                        None
                    };
                    if let Some(ht) = h_rt {
                        a.test_rr64(ht, ht);
                    } else {
                        a.cmp_mi64(Reg::Rbx, gpr_lo(rt), 0);
                    }
                    if let Some(src) = src_reg {
                        a.cmovcc64(if is_movz { Cc::E } else { Cc::Ne }, h_rd, src);
                    } else {
                        let skip = a.new_label();
                        a.jcc(if is_movz { Cc::Ne } else { Cc::E }, skip);
                        a.mov_rm64(h_rd, Reg::Rbx, gpr_lo(rs));
                        a.bind(skip);
                    }
                    ra.mark_written(rd);
                } else {
                    let h_rt = ra.ensure_loaded(a, rt);
                    let h_rs = ra.ensure_loaded(a, rs);
                    let skip = a.new_label();
                    if let Some(ht) = h_rt {
                        a.test_rr64(ht, ht);
                    } else {
                        a.cmp_mi64(Reg::Rbx, gpr_lo(rt), 0);
                    }
                    a.jcc(if is_movz { Cc::Ne } else { Cc::E }, skip);
                    if let Some(hs) = h_rs {
                        a.mov_mr64(Reg::Rbx, gpr_lo(rd), hs);
                    } else {
                        ra.load_into_r64(a, Reg::Rax, rs);
                        a.mov_mr64(Reg::Rbx, gpr_lo(rd), Reg::Rax);
                    }
                    a.bind(skip);
                }
            }
        }
        special::MFHI => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                a.mov_rm64(dst, Reg::Rbx, OFF_HI);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::MTHI => {
            if let Some(h) = ra.ensure_loaded(a, rs) {
                a.mov_mr64(Reg::Rbx, OFF_HI, h);
            } else {
                ra.load_into_r64(a, Reg::Rax, rs);
                a.mov_mr64(Reg::Rbx, OFF_HI, Reg::Rax);
            }
        }
        special::MFLO => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                a.mov_rm64(dst, Reg::Rbx, OFF_LO);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::MTLO => {
            if let Some(h) = ra.ensure_loaded(a, rs) {
                a.mov_mr64(Reg::Rbx, OFF_LO, h);
            } else {
                ra.load_into_r64(a, Reg::Rax, rs);
                a.mov_mr64(Reg::Rbx, OFF_LO, Reg::Rax);
            }
        }
        special::MULT => {
            ra.load_into_sext32(a, Reg::Rax, rs);
            ra.load_into_sext32(a, Reg::Rdx, rt);
            a.imul_rr64(Reg::Rax, Reg::Rdx);
            a.mov_rr64(Reg::Rdx, Reg::Rax);
            a.movsxd(Reg::Rax, Reg::Rax);
            a.sar_ri64(Reg::Rdx, 32);
            a.mov_mr64(Reg::Rbx, OFF_LO, Reg::Rax);
            a.mov_mr64(Reg::Rbx, OFF_HI, Reg::Rdx);
            if rd != 0 {
                ra.commit_dest(a, rd, Reg::Rax);
            }
        }
        special::MULTU => {
            ra.load_into_r32(a, Reg::Rax, rs);
            ra.load_into_r32(a, Reg::Rdx, rt);
            a.imul_rr64(Reg::Rax, Reg::Rdx);
            a.mov_rr64(Reg::Rdx, Reg::Rax);
            a.movsxd(Reg::Rax, Reg::Rax);
            a.sar_ri64(Reg::Rdx, 32);
            a.mov_mr64(Reg::Rbx, OFF_LO, Reg::Rax);
            a.mov_mr64(Reg::Rbx, OFF_HI, Reg::Rdx);
            if rd != 0 {
                ra.commit_dest(a, rd, Reg::Rax);
            }
        }
        special::DIV | special::DIVU => {
            emit_inline_div(a, rs, rt, w.funct() == special::DIVU, false, ra);
        }
        special::MFSA => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                a.mov_rm32(dst, Reg::Rbx, OFF_SA);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::MTSA => {
            ra.load_into_r32(a, Reg::Rax, rs);
            a.and_ri32(Reg::Rax, 0x0F);
            a.mov_mr32(Reg::Rbx, OFF_SA, Reg::Rax);
        }
        _ => unreachable!("non-inlineable SPECIAL funct"),
    }
}

fn emit_mmi(
    a: &mut Asm,
    w: Word,
    rs: usize,
    rt: usize,
    rd: usize,
    ra: &mut EeRegAlloc,
    fpr: &mut EeFprAlloc,
) {
    match w.funct() {
        0x00 | 0x01 | 0x20 | 0x21 => {
            // MADD (0x00), MADDU (0x01), MADD1 (0x20), MADDU1 (0x21)
            let is_unsigned = (w.funct() & 1) != 0;
            let is_pipe1 = (w.funct() & 0x20) != 0;
            let (off_lo, off_hi) = if is_pipe1 { (OFF_LO1, OFF_HI1) } else { (OFF_LO, OFF_HI) };
            if is_unsigned {
                ra.load_into_r32(a, Reg::Rax, rs);
                ra.load_into_r32(a, Reg::Rdx, rt);
            } else {
                ra.load_into_sext32(a, Reg::Rax, rs);
                ra.load_into_sext32(a, Reg::Rdx, rt);
            }
            a.imul_rr64(Reg::Rax, Reg::Rdx);
            // acc = ((hi as u32 as u64) << 32) | (lo as u32 as u64)
            a.mov_rm32(Reg::Rcx, Reg::Rbx, off_hi);
            a.shl_ri64(Reg::Rcx, 32);
            a.mov_rm32(Reg::Rdx, Reg::Rbx, off_lo);
            a.or_rr64(Reg::Rcx, Reg::Rdx);
            a.add_rr64(Reg::Rax, Reg::Rcx);
            a.mov_rr64(Reg::Rdx, Reg::Rax);
            a.movsxd(Reg::Rax, Reg::Rax);
            a.sar_ri64(Reg::Rdx, 32);
            a.mov_mr64(Reg::Rbx, off_lo, Reg::Rax);
            a.mov_mr64(Reg::Rbx, off_hi, Reg::Rdx);
            if rd != 0 {
                ra.commit_dest(a, rd, Reg::Rax);
            }
        }
        0x10 => {
            // MFHI1
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                a.mov_rm64(dst, Reg::Rbx, OFF_HI1);
                ra.commit_dest(a, rd, dst);
            }
        }
        0x11 => {
            // MTHI1
            if let Some(h) = ra.ensure_loaded(a, rs) {
                a.mov_mr64(Reg::Rbx, OFF_HI1, h);
            } else {
                ra.load_into_r64(a, Reg::Rax, rs);
                a.mov_mr64(Reg::Rbx, OFF_HI1, Reg::Rax);
            }
        }
        0x12 => {
            // MFLO1
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, Reg::Rax);
                a.mov_rm64(dst, Reg::Rbx, OFF_LO1);
                ra.commit_dest(a, rd, dst);
            }
        }
        0x13 => {
            // MTLO1
            if let Some(h) = ra.ensure_loaded(a, rs) {
                a.mov_mr64(Reg::Rbx, OFF_LO1, h);
            } else {
                ra.load_into_r64(a, Reg::Rax, rs);
                a.mov_mr64(Reg::Rbx, OFF_LO1, Reg::Rax);
            }
        }
        0x18 => {
            // MULT1
            ra.load_into_sext32(a, Reg::Rax, rs);
            ra.load_into_sext32(a, Reg::Rdx, rt);
            a.imul_rr64(Reg::Rax, Reg::Rdx);
            a.mov_rr64(Reg::Rdx, Reg::Rax);
            a.movsxd(Reg::Rax, Reg::Rax);
            a.sar_ri64(Reg::Rdx, 32);
            a.mov_mr64(Reg::Rbx, OFF_LO1, Reg::Rax);
            a.mov_mr64(Reg::Rbx, OFF_HI1, Reg::Rdx);
            if rd != 0 {
                ra.commit_dest(a, rd, Reg::Rax);
            }
        }
        0x19 => {
            // MULTU1
            ra.load_into_r32(a, Reg::Rax, rs);
            ra.load_into_r32(a, Reg::Rdx, rt);
            a.imul_rr64(Reg::Rax, Reg::Rdx);
            a.mov_rr64(Reg::Rdx, Reg::Rax);
            a.movsxd(Reg::Rax, Reg::Rax);
            a.sar_ri64(Reg::Rdx, 32);
            a.mov_mr64(Reg::Rbx, OFF_LO1, Reg::Rax);
            a.mov_mr64(Reg::Rbx, OFF_HI1, Reg::Rdx);
            if rd != 0 {
                ra.commit_dest(a, rd, Reg::Rax);
            }
        }
        0x1A | 0x1B => {
            // DIV1 / DIVU1
            emit_inline_div(a, rs, rt, w.funct() == 0x1B, true, ra);
        }
        // --- Parallel immediate halfword/word shifts (PSLLH/PSRLH/PSRAH/PSLLW/PSRLW/PSRAW) ---
        0x34 | 0x36 | 0x37 | 0x3C | 0x3E | 0x3F => {
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
                let sa = w.sa();
                match w.funct() {
                    0x34 => a.psllw_xi(Xmm::Xmm0, sa & 0x0F),
                    0x36 => a.psrlw_xi(Xmm::Xmm0, sa & 0x0F),
                    0x37 => a.psraw_xi(Xmm::Xmm0, sa & 0x0F),
                    0x3C => a.pslld_xi(Xmm::Xmm0, sa & 0x1F),
                    0x3E => a.psrld_xi(Xmm::Xmm0, sa & 0x1F),
                    _ => a.psrad_xi(Xmm::Xmm0, sa & 0x1F),
                }
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        // --- MMI0 (`funct == 0x08`) ---
        0x08 if matches!(
            w.sa(),
            0x00 | 0x01
                | 0x02
                | 0x04
                | 0x05
                | 0x06
                | 0x07
                | 0x08
                | 0x09
                | 0x0A
                | 0x14
                | 0x15
                | 0x18
                | 0x19
        ) =>
        {
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rs));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rt));
                match w.sa() {
                    0x00 => a.paddd_xx(Xmm::Xmm0, Xmm::Xmm1),   // PADDW
                    0x01 => a.psubd_xx(Xmm::Xmm0, Xmm::Xmm1),   // PSUBW
                    0x02 => a.pcmpgtd_xx(Xmm::Xmm0, Xmm::Xmm1), // PCGTW
                    0x04 => a.paddw_xx(Xmm::Xmm0, Xmm::Xmm1),   // PADDH
                    0x05 => a.psubw_xx(Xmm::Xmm0, Xmm::Xmm1),   // PSUBH
                    0x06 => a.pcmpgtw_xx(Xmm::Xmm0, Xmm::Xmm1), // PCGTH
                    0x07 => a.pmaxsw_xx(Xmm::Xmm0, Xmm::Xmm1),  // PMAXH
                    0x08 => a.paddb_xx(Xmm::Xmm0, Xmm::Xmm1),   // PADDB
                    0x09 => a.psubb_xx(Xmm::Xmm0, Xmm::Xmm1),   // PSUBB
                    0x0A => a.pcmpgtb_xx(Xmm::Xmm0, Xmm::Xmm1), // PCGTB
                    0x14 => a.paddsw_xx(Xmm::Xmm0, Xmm::Xmm1),  // PADDSH
                    0x15 => a.psubsw_xx(Xmm::Xmm0, Xmm::Xmm1),  // PSUBSH
                    0x18 => a.paddsb_xx(Xmm::Xmm0, Xmm::Xmm1),  // PADDSB
                    _ => a.psubsb_xx(Xmm::Xmm0, Xmm::Xmm1),     // PSUBSB
                }
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        0x08 if matches!(w.sa(), 0x12 | 0x16 | 0x1A) => {
            // PEXTLW / PEXTLH / PEXTLB: interleave low lanes of rt (even) and rs (odd)
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rs));
                match w.sa() {
                    0x12 => a.punpckldq_xx(Xmm::Xmm0, Xmm::Xmm1),
                    0x16 => a.punpcklwd_xx(Xmm::Xmm0, Xmm::Xmm1),
                    _ => a.punpcklbw_xx(Xmm::Xmm0, Xmm::Xmm1),
                }
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        0x08 if w.sa() == 0x13 => {
            // PPACW: [rt[0], rt[2], rs[0], rs[2]]
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rs));
                a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm1, 0x88);
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        0x08 if w.sa() == 0x17 => {
            // PPACH: [rt[0], rt[2], rt[4], rt[6], rs[0], rs[2], rs[4], rs[6]]
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rs));
                a.pslld_xi(Xmm::Xmm0, 16);
                a.psrad_xi(Xmm::Xmm0, 16);
                a.pslld_xi(Xmm::Xmm1, 16);
                a.psrad_xi(Xmm::Xmm1, 16);
                a.packssdw_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        0x08 if w.sa() == 0x1B => {
            // PPACB: even bytes of rt then even bytes of rs
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rs));
                a.psllw_xi(Xmm::Xmm0, 8);
                a.psrlw_xi(Xmm::Xmm0, 8);
                a.psllw_xi(Xmm::Xmm1, 8);
                a.psrlw_xi(Xmm::Xmm1, 8);
                a.packuswb_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        // --- MMI1 (`funct == 0x28`) ---
        0x28 if matches!(w.sa(), 0x02 | 0x06 | 0x07 | 0x0A | 0x14 | 0x15 | 0x18 | 0x19) => {
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rs));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rt));
                match w.sa() {
                    0x02 => a.pcmpeqd_xx(Xmm::Xmm0, Xmm::Xmm1), // PCEQW
                    0x06 => a.pcmpeqw_xx(Xmm::Xmm0, Xmm::Xmm1), // PCEQH
                    0x07 => a.pminsw_xx(Xmm::Xmm0, Xmm::Xmm1),  // PMINH
                    0x0A => a.pcmpeqb_xx(Xmm::Xmm0, Xmm::Xmm1), // PCEQB
                    0x14 => a.paddusw_xx(Xmm::Xmm0, Xmm::Xmm1), // PADDUH
                    0x15 => a.psubusw_xx(Xmm::Xmm0, Xmm::Xmm1), // PSUBUH
                    0x18 => a.paddusb_xx(Xmm::Xmm0, Xmm::Xmm1), // PADDUB
                    _ => a.psubusb_xx(Xmm::Xmm0, Xmm::Xmm1),    // PSUBUB
                }
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        0x28 if matches!(w.sa(), 0x12 | 0x16 | 0x1A) => {
            // PEXTUW / PEXTUH / PEXTUB: interleave high lanes of rt (even) and rs (odd)
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rs));
                match w.sa() {
                    0x12 => a.punpckhdq_xx(Xmm::Xmm0, Xmm::Xmm1),
                    0x16 => a.punpckhwd_xx(Xmm::Xmm0, Xmm::Xmm1),
                    _ => a.punpckhbw_xx(Xmm::Xmm0, Xmm::Xmm1),
                }
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        // --- MMI2 (`funct == 0x09`) ---
        0x09 if w.sa() == 0x0A => {
            // PINTH: [rt[0], rs[4], rt[1], rs[5], rt[2], rs[6], rt[3], rs[7]]
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rs));
                a.psrldq_xi(Xmm::Xmm1, 8);
                a.punpcklwd_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        0x09 if w.sa() == 0x0E => {
            // PCPYLD: rd.lo = rt.lo, rd.hi = rs.lo
            if rd != 0 {
                a.mov_rm64(Reg::Rax, Reg::Rbx, gpr_lo(rt));
                a.mov_rm64(Reg::Rdx, Reg::Rbx, gpr_lo(rs));
                a.mov_mr64(Reg::Rbx, gpr_lo(rd), Reg::Rax);
                a.mov_mr64(Reg::Rbx, gpr_lo(rd) + 8, Reg::Rdx);
            }
        }
        0x09 if w.sa() == 0x12 => {
            // PAND
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rs));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rt));
                a.pand_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        0x09 if w.sa() == 0x13 => {
            // PXOR
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rs));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rt));
                a.pxor_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        0x09 if matches!(w.sa(), 0x1A | 0x1B | 0x1E | 0x1F) => {
            // PEXEH / PREVH / PEXEW / PROT3W
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
                match w.sa() {
                    0x1A => {
                        a.pshuflw_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xC6);
                        a.pshufhw_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xC6);
                    }
                    0x1B => {
                        a.pshuflw_xxi(Xmm::Xmm0, Xmm::Xmm0, 0x1B);
                        a.pshufhw_xxi(Xmm::Xmm0, Xmm::Xmm0, 0x1B);
                    }
                    0x1E => a.pshufd_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xC6),
                    _ => a.pshufd_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xC9),
                }
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        // --- MMI3 (`funct == 0x29`) ---
        0x29 if w.sa() == 0x0A => {
            // PINTEH: [rt[0], rs[0], rt[2], rs[2], rt[4], rs[4], rt[6], rs[6]]
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rs));
                a.pslld_xi(Xmm::Xmm0, 16);
                a.psrad_xi(Xmm::Xmm0, 16);
                a.pslld_xi(Xmm::Xmm1, 16);
                a.psrad_xi(Xmm::Xmm1, 16);
                a.packssdw_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.movaps_xx(Xmm::Xmm1, Xmm::Xmm0);
                a.psrldq_xi(Xmm::Xmm1, 8);
                a.punpcklwd_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        0x29 if w.sa() == 0x0E => {
            // PCPYUD: rd.lo = rs.hi, rd.hi = rt.hi
            if rd != 0 {
                a.mov_rm64(Reg::Rax, Reg::Rbx, gpr_lo(rs) + 8);
                a.mov_rm64(Reg::Rdx, Reg::Rbx, gpr_lo(rt) + 8);
                a.mov_mr64(Reg::Rbx, gpr_lo(rd), Reg::Rax);
                a.mov_mr64(Reg::Rbx, gpr_lo(rd) + 8, Reg::Rdx);
            }
        }
        0x29 if w.sa() == 0x12 => {
            // POR
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rs));
                a.movdqu_xm(Xmm::Xmm1, Reg::Rbx, gpr_lo(rt));
                a.por_xx(Xmm::Xmm0, Xmm::Xmm1);
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        0x29 if w.sa() == 0x13 => {
            // PNOR
            if rd != 0 {
                a.mov_rm64(Reg::Rax, Reg::Rbx, gpr_lo(rs));
                a.mov_rm64(Reg::Rdx, Reg::Rbx, gpr_lo(rt));
                a.or_rr64(Reg::Rax, Reg::Rdx);
                a.not_r64(Reg::Rax);
                a.mov_mr64(Reg::Rbx, gpr_lo(rd), Reg::Rax);
                a.mov_rm64(Reg::Rax, Reg::Rbx, gpr_lo(rs) + 8);
                a.mov_rm64(Reg::Rdx, Reg::Rbx, gpr_lo(rt) + 8);
                a.or_rr64(Reg::Rax, Reg::Rdx);
                a.not_r64(Reg::Rax);
                a.mov_mr64(Reg::Rbx, gpr_lo(rd) + 8, Reg::Rax);
            }
        }
        0x29 if matches!(w.sa(), 0x1A | 0x1B | 0x1E) => {
            // PEXCH / PCPYH / PEXCW
            if rd != 0 {
                a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
                match w.sa() {
                    0x1A => {
                        a.pshuflw_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xD8);
                        a.pshufhw_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xD8);
                    }
                    0x1B => {
                        a.pshuflw_xxi(Xmm::Xmm0, Xmm::Xmm0, 0x00);
                        a.pshufhw_xxi(Xmm::Xmm0, Xmm::Xmm0, 0x00);
                    }
                    _ => a.pshufd_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xD8),
                }
                a.movdqu_mx(Reg::Rbx, gpr_lo(rd), Xmm::Xmm0);
            }
        }
        _ => {
            // Zero-exit helper for all remaining decoded R5900 MMI instructions.
            ra.flush_and_invalidate_all(a);
            fpr.flush_and_invalidate_all(a);
            a.mov_rr64(ABI_ARG0, Reg::Rbp);
            a.mov_ri32(ABI_ARG1, w.0);
            a.call_mem(Reg::Rbp, OFF_MMI_HELPER);
        }
    }
}

/// Returns whether a 128-bit `op::MMI` instruction is emitted inline in SSE2
/// (zero C helper calls).
#[inline]
const fn is_inline_sse2_mmi(w: Word) -> bool {
    match w.funct() {
        0x34 | 0x36 | 0x37 | 0x3C | 0x3E | 0x3F => true,
        0x08 => matches!(
            w.sa(),
            0x00 | 0x01
                | 0x02
                | 0x04
                | 0x05
                | 0x06
                | 0x07
                | 0x08
                | 0x09
                | 0x0A
                | 0x12
                | 0x13
                | 0x14
                | 0x15
                | 0x16
                | 0x17
                | 0x18
                | 0x19
                | 0x1A
                | 0x1B
        ),
        0x28 => matches!(
            w.sa(),
            0x02 | 0x06 | 0x07 | 0x0A | 0x12 | 0x14 | 0x15 | 0x16 | 0x18 | 0x19 | 0x1A
        ),
        0x09 => matches!(w.sa(), 0x0A | 0x0E | 0x12 | 0x13 | 0x1A | 0x1B | 0x1E | 0x1F),
        0x29 => matches!(w.sa(), 0x0A | 0x0E | 0x12 | 0x13 | 0x1A | 0x1B | 0x1E),
        _ => false,
    }
}

/// Converts a PS2 float bit pattern in `reg` to its signed `i32` total-order
/// comparison key (`-0.0 == +0.0`, denormals flushed to zero, no NaNs).
fn emit_ps2_ordered_key(a: &mut Asm, reg: Reg) {
    let lbl_norm = a.new_label();
    let lbl_done = a.new_label();
    a.test_ri32(reg, 0x7F80_0000);
    a.jcc(Cc::Ne, lbl_norm);
    a.xor_rr32(reg, reg);
    a.jmp(lbl_done);
    a.bind(lbl_norm);
    a.test_rr32(reg, reg);
    a.jcc(Cc::Ns, lbl_done);
    a.and_ri32(reg, 0x7FFF_FFFF);
    a.neg_r32(reg);
    a.bind(lbl_done);
}

#[allow(clippy::too_many_arguments)]
fn emit_cop1(
    a: &mut Asm,
    w: Word,
    cur_pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: i32,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
) {
    let fmt = w.rs();
    let ft = w.rt();
    let fs = w.rd();
    let fd = w.sa() as usize;

    if !guards.cu1_checked {
        let slow = a.new_label();
        slow_stubs.push(SlowStub {
            label: slow,
            pc: cur_pc,
            next_pc,
            next_pc_from_br_target: in_delay_slot,
            in_delay_slot,
            cycles_before,
            is_smc: false,
            post_io_exit: false,
            stall_limit_exit: false,
            dirty_mask: ra.current_dirty_mask(),
            fpr_dirty_mask: guards.fpr.current_dirty_mask(),
        });
        a.test_mi8(Reg::Rbp, OFF_CU1_ENABLED, 1);
        a.jcc(Cc::E, slow);
        guards.cu1_checked = true;
    }

    match fmt {
        0x00 => {
            // MFC1 rt, fs
            if ft != 0 {
                let dst = ra.dest_reg_or(ft, Reg::Rax);
                guards.fpr.load_into_sext32(a, dst, fs);
                ra.commit_dest(a, ft, dst);
            }
        }
        0x02 => {
            // CFC1 rt, fs
            if ft != 0 {
                if fs < 16 {
                    ra.write_imm_sext32(a, ft, ps2_ee::cop1::FCR0_RESET as i32);
                } else {
                    let dst = ra.dest_reg_or(ft, Reg::Rax);
                    a.movsxd_rm(dst, Reg::Rbx, OFF_FCR31);
                    ra.commit_dest(a, ft, dst);
                }
            }
        }
        0x04 => {
            // MTC1 rt, fs
            if let Some(h) = ra.ensure_loaded(a, ft) {
                guards.fpr.store_from_r32(a, fs, h);
            } else {
                ra.load_into_r32(a, Reg::Rax, ft);
                guards.fpr.store_from_r32(a, fs, Reg::Rax);
            }
        }
        0x06 => {
            // CTC1 rt, fs
            if fs >= 16 {
                ra.load_into_r32(a, Reg::Rax, ft);
                a.and_ri32(Reg::Rax, ps2_ee::cop1::FCR31_WRITABLE_MASK);
                a.or_ri32(Reg::Rax, ps2_ee::cop1::FCR31_RESET);
                a.mov_mr32(Reg::Rbx, OFF_FCR31, Reg::Rax);
            }
        }
        0x10 => match w.funct() {
            0x06 => {
                // MOV.S fd, fs
                let xs = guards.fpr.load_src_xmm(a, fs, Xmm::Xmm0);
                guards.fpr.commit_dest_xmm(a, fd, xs);
            }
            0x05 | 0x07 => {
                // ABS.S and NEG.S fd, fs
                guards.fpr.load_into_r32(a, Reg::Rax, fs);
                if w.funct() == 0x05 {
                    a.and_ri32(Reg::Rax, 0x7FFF_FFFF);
                } else {
                    a.xor_ri32(Reg::Rax, 0x8000_0000);
                }
                guards.fpr.store_from_r32(a, fd, Reg::Rax);
            }
            0x00..=0x02 | 0x18..=0x1A | 0x1C..=0x1F => {
                let skip_fcr31 =
                    !in_delay_slot && ((guards.cop1_skip_fcr31_clear >> cycles_before) & 1 != 0);
                emit_fmac(a, w, ra, guards, skip_fcr31);
            }
            0x03 | 0x04 | 0x16 => {
                let skip_fcr31 =
                    !in_delay_slot && ((guards.cop1_skip_fcr31_clear >> cycles_before) & 1 != 0);
                emit_fdiv_x64(a, w, ra, guards, skip_fcr31);
            }
            0x24 => {
                // CVT.W.S fd, fs: truncate toward zero, clamping |x| >= 2^31.
                let lbl_clamp = a.new_label();
                let lbl_done = a.new_label();
                guards.fpr.load_into_r32(a, Reg::Rax, fs);
                a.mov_rr32(Reg::Rcx, Reg::Rax);
                a.and_ri32(Reg::Rcx, 0x7FFF_FFFF);
                a.cmp_ri32(Reg::Rcx, 0x4F00_0000);
                a.jcc(Cc::Ae, lbl_clamp);
                if let Some(xs) = guards.fpr.reg_of(fs) {
                    a.cvttss2si_rx(Reg::Rax, xs);
                } else {
                    a.movd_xr(Xmm::Xmm0, Reg::Rax);
                    a.cvttss2si_rx(Reg::Rax, Xmm::Xmm0);
                }
                a.jmp(lbl_done);
                a.bind(lbl_clamp);
                // Sign bit set -> i32::MIN (0x8000_0000), else i32::MAX (0x7FFF_FFFF).
                a.mov_ri32(Reg::Rcx, 0x7FFF_FFFF);
                a.mov_ri32(Reg::Rsi, 0x8000_0000);
                a.test_rr32(Reg::Rax, Reg::Rax);
                a.cmovcc32(Cc::S, Reg::Rcx, Reg::Rsi);
                a.mov_rr32(Reg::Rax, Reg::Rcx);
                a.bind(lbl_done);
                guards.fpr.store_from_r32(a, fd, Reg::Rax);
            }
            0x28 | 0x29 => {
                // MAX.S (0x28) / MIN.S (0x29): exact sign-magnitude total order (-0.0 < +0.0).
                let is_min = w.funct() == 0x29;
                guards.fpr.load_into_r32(a, Reg::Rdx, fs);
                guards.fpr.load_into_r32(a, Reg::Rsi, ft);
                a.mov_rr32(Reg::Rax, Reg::Rdx);
                emit_ps2_minmax_key(a, Reg::Rax, Reg::Rcx);
                a.mov_rr32(Reg::Rcx, Reg::Rsi);
                emit_ps2_minmax_key(a, Reg::Rcx, Reg::Rdi);
                a.cmp_rr32(Reg::Rax, Reg::Rcx);
                a.cmovcc32(if is_min { Cc::G } else { Cc::L }, Reg::Rdx, Reg::Rsi);
                guards.fpr.store_from_r32(a, fd, Reg::Rdx);
            }
            0x30 => {
                // C.F.S
                a.mov_rm32(Reg::Rax, Reg::Rbx, OFF_FCR31);
                a.and_ri32(Reg::Rax, !ps2_ee::cop1::FCR31_COND);
                a.mov_mr32(Reg::Rbx, OFF_FCR31, Reg::Rax);
            }
            0x32 | 0x34 | 0x36 => {
                // C.EQ.S, C.LT.S, C.LE.S. The host's compare is the same, denormals being zero,
                // but where both or the larger one are no IEEE numbers.
                let (lbl_unordered, lbl_set) = (a.new_label(), a.new_label());
                let xt = guards.fpr.load_src_xmm(a, ft, Xmm::Xmm0);
                if let Some(xs) = guards.fpr.ensure_loaded(a, fs) {
                    a.ucomiss_xx(xt, xs);
                } else {
                    a.ucomiss_xm(xt, Reg::Rbx, fpr(fs));
                }
                a.jcc(Cc::P, lbl_unordered);
                let cc = match w.funct() {
                    0x32 => Cc::E,
                    0x34 => Cc::A,
                    _ => Cc::Ae,
                };
                a.setcc(cc, Reg::Rax);
                a.bind(lbl_set);
                a.movzx_rr8_32(Reg::Rax, Reg::Rax);
                a.shl_ri32(Reg::Rax, 23);
                a.mov_rm32(Reg::Rcx, Reg::Rbx, OFF_FCR31);
                a.and_ri32(Reg::Rcx, !ps2_ee::cop1::FCR31_COND);
                a.or_rr32(Reg::Rcx, Reg::Rax);
                a.mov_mr32(Reg::Rbx, OFF_FCR31, Reg::Rcx);
                guards.fpu_cold.push(FpuCold::Compare { w, lbl_unordered, lbl_set });
            }
            _ => {
                // Exact PS2 FPU.S arithmetic/conversion via zero-exit helper.
                ra.flush_and_invalidate_caller_saved(a);
                guards.fpr.flush_and_invalidate_all(a);
                a.mov_rr64(ABI_ARG0, Reg::Rbp);
                a.mov_ri32(ABI_ARG1, w.0);
                a.call_mem(Reg::Rbp, OFF_COP1_HELPER);
            }
        },
        0x14 => {
            // CVT.S.W fd, fs: exact RTZ signed i32 -> f32 (MXCSR is already RTZ).
            guards.fpr.load_into_r32(a, Reg::Rax, fs);
            let dst = guards.fpr.reg_of(fd).unwrap_or(Xmm::Xmm0);
            a.cvtsi2ss_xr(dst, Reg::Rax);
            guards.fpr.commit_dest_xmm(a, fd, dst);
        }
        _ => unreachable!("non-inlineable COP1 fmt"),
    }
}

/// The place of FPU register `n`, from RBX.
const fn fpr(n: usize) -> i32 {
    OFF_FPR + 4 * n as i32
}

/// Bits of a float without its sign.
const MAGNITUDE: u32 = 0x7FFF_FFFF;
const EXPONENT: u32 = 0x7F80_0000;

/// What sums, products, divisions and compares leave to the end of the block.
enum FpuCold {
    Compare {
        w: Word,
        lbl_unordered: Label,
        lbl_set: Label,
    },
    Fdiv {
        w: Word,
        lbl_helper: Label,
        lbl_clear: Option<Label>,
        lbl_done: Label,
        dirty_mask: u8,
        valid_mask: u8,
        fpr_dirty_mask: u8,
        fpr_valid_mask: u8,
    },
    Fmac(Box<FmacCold>),
}

struct FmacCold {
    w: Word,
    lbl_helper: Label,
    /// `fs` has 22 zeros and bit 1 of `ft` is set, and the way back when `fs` is zero.
    carry: Option<(Label, Label)>,
    /// Clears the cause bits, then goes to `lbl_done`.
    lbl_clear: Option<Label>,
    lbl_done: Label,
    product: Option<Special>,
    sum: Option<(Special, SumCold)>,
    dirty_mask: u8,
    valid_mask: u8,
    fpr_dirty_mask: u8,
    fpr_valid_mask: u8,
}

/// A result in EAX that is zero, or not surely an IEEE number, and where to go on when it is
/// right.
struct Special {
    label: Label,
    lbl_right: Label,
}

struct SumCold {
    /// First operand FPR index (`0..32` or [`FPR_ACC`]). The second is in [`Xmm::Xmm1`].
    first_fpr: usize,
    subtract: bool,
}

/// Emits the test that the result in `x` is a number other than 0 and below the largest: then
/// the host rounded it towards zero as the FPU does, and no operand had exponent 255, which
/// makes the host's result infinite or no number. Leaves its bits in EAX. Changes ECX.
fn emit_ieee_result(a: &mut Asm, x: Xmm) -> Special {
    let special = Special { label: a.new_label(), lbl_right: a.new_label() };
    a.movd_rx(Reg::Rax, x);
    // Twice the magnitude, from 0100_0000h to FEFF_FFFCh.
    a.lea_sib32(Reg::Rcx, Reg::Rax, Reg::Rax, -0x0100_0000);
    a.cmp_ri32(Reg::Rcx, 0xFDFF_FFFCu32 as i32);
    a.jcc(Cc::A, special.label);
    a.bind(special.lbl_right);
    special
}

/// Emits the sum of EAX and ECX into [`Xmm::Xmm0`]. The operand with the smaller exponent
/// loses the bits that the FPU's aligner drops, all but one of those below the last place of
/// the other. Changes EAX, ECX, EDX, ESI and [`Xmm::Xmm2`], and leaves [`Xmm::Xmm1`].
fn emit_aligned_sum(a: &mut Asm) {
    a.lea_sib32(Reg::Rdx, Reg::Rax, Reg::Rax, 0);
    a.lea_sib32(Reg::Rsi, Reg::Rcx, Reg::Rcx, 0);
    a.shr_ri32(Reg::Rdx, 24);
    a.shr_ri32(Reg::Rsi, 24);
    a.sub_rr32(Reg::Rdx, Reg::Rsi);
    // EAX the larger exponent, ESI the smaller one, ECX their distance.
    a.mov_rr32(Reg::Rsi, Reg::Rcx);
    a.cmovcc32(Cc::L, Reg::Rsi, Reg::Rax);
    a.cmovcc32(Cc::L, Reg::Rax, Reg::Rcx);
    a.movd_xr(Xmm::Xmm0, Reg::Rax);
    a.mov_rr32(Reg::Rcx, Reg::Rdx);
    a.neg_r32(Reg::Rcx);
    a.cmovcc32(Cc::L, Reg::Rcx, Reg::Rdx);
    // A mask without the lowest `distance - 1` bits, and 0 from 25 on.
    a.mov_ri32(Reg::Rdx, u32::MAX);
    a.shl_cl32(Reg::Rdx);
    a.sar_ri32(Reg::Rdx, 1);
    a.xor_rr32(Reg::Rax, Reg::Rax);
    a.cmp_ri32(Reg::Rcx, 24);
    a.cmovcc32(Cc::A, Reg::Rdx, Reg::Rax);
    a.and_rr64(Reg::Rsi, Reg::Rdx);
    a.movd_xr(Xmm::Xmm2, Reg::Rsi);
    a.addss_xx(Xmm::Xmm0, Xmm::Xmm2);
}

/// Inline x86_64 hardware `f64` fast path for COP1 `DIV.S` (`0x03`),
/// `SQRT.S` (`0x04`), and `RSQRT.S` (`0x16`).
///
/// Since the JIT runs with `MXCSR = FTZ|DAZ|RTZ`, `divsd`/`sqrtsd` produce
/// exact 53-bit truncated significands; rounding at bit 28 (with a 2-in-2^29
/// near-midpoint guard for division) matches PS2 24-bit RNE bit-for-bit on all
/// normal finite inputs, bailing to `jit_cop1_helper` for zero/denormal/
/// negative-sqrt/overflow/underflow/exp==255/ties.
fn emit_fdiv_x64(
    a: &mut Asm,
    w: Word,
    ra: &EeRegAlloc,
    guards: &mut BlockGuards,
    skip_fcr31: bool,
) {
    const ROUND_REBIAS: u64 = (1u64 << 28).wrapping_sub(896u64 << 52);
    let fs = w.rd();
    let ft = w.rt();
    let fd = w.sa() as usize;
    let funct = w.funct();
    let lbl_helper = a.new_label();
    let lbl_clear = (!skip_fcr31).then(|| a.new_label());
    let lbl_done = a.new_label();

    let fpr_dirty_mask = match funct {
        0x04 => {
            // SQRT.S fd, ft (PS2 R5900 reads `ft`, not `fs`!): guard positive normal `sign == 0 && 1 <= exp <= 254`.
            guards.fpr.load_into_r32(a, Reg::Rax, ft);
            let fpr_dirty = guards.fpr.current_dirty_mask();
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.add_ri32(Reg::Rcx, -0x0080_0000);
            a.cmp_ri32(Reg::Rcx, 0x7F00_0000);
            a.jcc(Cc::Ae, lbl_helper);

            if let Some(xt) = guards.fpr.reg_of(ft) {
                a.cvtss2sd_xx(Xmm::Xmm0, xt);
            } else {
                a.movd_xr(Xmm::Xmm0, Reg::Rax);
                a.cvtss2sd_xx(Xmm::Xmm0, Xmm::Xmm0);
            }
            a.sqrtsd_xx(Xmm::Xmm0, Xmm::Xmm0);
            a.movq_rx(Reg::Rax, Xmm::Xmm0);
            a.mov_ri64(Reg::Rcx, ROUND_REBIAS);
            a.add_rr64(Reg::Rax, Reg::Rcx);
            a.shr_ri64(Reg::Rax, 29);
            guards.fpr.store_from_r32(a, fd, Reg::Rax);
            fpr_dirty
        }
        0x03 => {
            // DIV.S fd, fs, ft: guard both operands normal `1 <= exp <= 254`.
            guards.fpr.load_into_r32(a, Reg::Rax, fs);
            guards.fpr.load_into_r32(a, Reg::Rcx, ft);
            let fpr_dirty = guards.fpr.current_dirty_mask();
            a.mov_rr32(Reg::Rdx, Reg::Rax);
            a.and_ri32(Reg::Rdx, 0x7F80_0000);
            a.add_ri32(Reg::Rdx, -0x0080_0000);
            a.cmp_ri32(Reg::Rdx, 0x7F00_0000);
            a.jcc(Cc::Ae, lbl_helper);
            a.mov_rr32(Reg::Rdx, Reg::Rcx);
            a.and_ri32(Reg::Rdx, 0x7F80_0000);
            a.add_ri32(Reg::Rdx, -0x0080_0000);
            a.cmp_ri32(Reg::Rdx, 0x7F00_0000);
            a.jcc(Cc::Ae, lbl_helper);

            a.mov_rr32(Reg::Rsi, Reg::Rax);
            a.xor_rr32(Reg::Rsi, Reg::Rcx);
            a.and_ri32(Reg::Rsi, 0x8000_0000);
            if let Some(xs) = guards.fpr.reg_of(fs) {
                a.cvtss2sd_xx(Xmm::Xmm0, xs);
            } else {
                a.movd_xr(Xmm::Xmm0, Reg::Rax);
                a.cvtss2sd_xx(Xmm::Xmm0, Xmm::Xmm0);
            }
            if let Some(xt) = guards.fpr.reg_of(ft) {
                a.cvtss2sd_xx(Xmm::Xmm1, xt);
            } else {
                a.movd_xr(Xmm::Xmm1, Reg::Rcx);
                a.cvtss2sd_xx(Xmm::Xmm1, Xmm::Xmm1);
            }
            a.divsd_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movq_rx(Reg::Rax, Xmm::Xmm0);
            // Clear sign bit for unsigned rounding/exponent arithmetic.
            a.shl_ri64(Reg::Rax, 1);
            a.shr_ri64(Reg::Rax, 1);
            // Bail on near-midpoint tails `0x0FFF_FFFF` and `0x1000_0000`.
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.and_ri32(Reg::Rcx, 0x1FFF_FFFF);
            a.add_ri32(Reg::Rcx, -0x0FFF_FFFF);
            a.cmp_ri32(Reg::Rcx, 1);
            a.jcc(Cc::Be, lbl_helper);

            a.mov_ri64(Reg::Rcx, ROUND_REBIAS);
            a.add_rr64(Reg::Rax, Reg::Rcx);
            // Guard result exponent in `1..=254` (catches both overflow and underflow).
            a.mov_rr64(Reg::Rdx, Reg::Rax);
            a.shr_ri64(Reg::Rdx, 52);
            a.add_ri64(Reg::Rdx, -1);
            a.cmp_ri64(Reg::Rdx, 254);
            a.jcc(Cc::Ae, lbl_helper);

            a.shr_ri64(Reg::Rax, 29);
            a.or_rr32(Reg::Rax, Reg::Rsi);
            guards.fpr.store_from_r32(a, fd, Reg::Rax);
            fpr_dirty
        }
        _ => {
            // RSQRT.S fd, fs, ft: `fs * RNE(1.0 / RNE(sqrt(|ft|)))` with RTZ multiply.
            guards.fpr.load_into_r32(a, Reg::Rax, fs);
            guards.fpr.load_into_r32(a, Reg::Rcx, ft);
            let fpr_dirty = guards.fpr.current_dirty_mask();
            a.mov_rr32(Reg::Rdx, Reg::Rax);
            a.and_ri32(Reg::Rdx, 0x7F80_0000);
            a.add_ri32(Reg::Rdx, -0x0080_0000);
            a.cmp_ri32(Reg::Rdx, 0x7F00_0000);
            a.jcc(Cc::Ae, lbl_helper);
            a.mov_rr32(Reg::Rdx, Reg::Rcx);
            a.add_ri32(Reg::Rdx, -0x0080_0000);
            a.cmp_ri32(Reg::Rdx, 0x7F00_0000);
            a.jcc(Cc::Ae, lbl_helper);

            a.movd_xr(Xmm::Xmm2, Reg::Rax); // save fs
            a.movd_xr(Xmm::Xmm0, Reg::Rcx);
            a.cvtss2sd_xx(Xmm::Xmm0, Xmm::Xmm0);
            a.sqrtsd_xx(Xmm::Xmm0, Xmm::Xmm0);
            a.movq_rx(Reg::Rax, Xmm::Xmm0);
            a.mov_ri64(Reg::Rdx, ROUND_REBIAS);
            a.add_rr64(Reg::Rax, Reg::Rdx);
            a.shr_ri64(Reg::Rax, 29); // exact RNE root_f32

            a.movd_xr(Xmm::Xmm1, Reg::Rax);
            a.cvtss2sd_xx(Xmm::Xmm1, Xmm::Xmm1);
            a.mov_ri64(Reg::Rax, 0x3FF0_0000_0000_0000); // 1.0f64
            a.movq_xr(Xmm::Xmm0, Reg::Rax);
            a.divsd_xx(Xmm::Xmm0, Xmm::Xmm1);
            a.movq_rx(Reg::Rax, Xmm::Xmm0);
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.and_ri32(Reg::Rcx, 0x1FFF_FFFF);
            a.add_ri32(Reg::Rcx, -0x0FFF_FFFF);
            a.cmp_ri32(Reg::Rcx, 1);
            a.jcc(Cc::Be, lbl_helper);
            a.add_rr64(Reg::Rax, Reg::Rdx);
            a.shr_ri64(Reg::Rax, 29); // exact RNE inv_f32

            a.movd_xr(Xmm::Xmm1, Reg::Rax);
            a.mulss_xx(Xmm::Xmm2, Xmm::Xmm1);
            a.movd_rx(Reg::Rax, Xmm::Xmm2);
            // Reject zero/underflow and RTZ FLT_MAX overflow (`0 < |res| < 0x7F7F_FFFF`).
            a.lea_sib32(Reg::Rcx, Reg::Rax, Reg::Rax, -0x0100_0000);
            a.cmp_ri32(Reg::Rcx, 0xFDFF_FFFCu32 as i32);
            a.jcc(Cc::A, lbl_helper);
            guards.fpr.store_from_r32(a, fd, Reg::Rax);
            fpr_dirty
        }
    };
    if let Some(lbl_c) = lbl_clear {
        a.test_mi32(Reg::Rbx, OFF_FCR31, ps2_ee::cop1::FCR31_CAUSE_MASK);
        a.jcc(Cc::Ne, lbl_c);
    }
    a.bind(lbl_done);
    guards.fpu_cold.push(FpuCold::Fdiv {
        w,
        lbl_helper,
        lbl_clear,
        lbl_done,
        dirty_mask: ra.current_dirty_mask() & CALLER_SAVED_SLOT_MASK,
        valid_mask: ra.valid_mask & CALLER_SAVED_SLOT_MASK,
        fpr_dirty_mask,
        fpr_valid_mask: guards.fpr.valid_mask,
    });
}

/// Backward liveness over non-exiting ALU/FPU instructions: marks COP1 FMAC/DIV/
/// SQRT/RSQRT ops whose `FCR31_CAUSE_MASK` clear is unconditionally overwritten
/// by a later COP1 arithmetic op before any `CFC1`/`CTC1` or possible block exit.
fn compute_cop1_skip_fcr31_clear(words: &[u32]) -> u64 {
    let mut skip = 0u64;
    let mut cause_live = true;
    for (i, &raw) in words.iter().enumerate().rev() {
        let w = Word(raw);
        match w.op() {
            op::ADDIU
            | op::DADDIU
            | op::SLTI
            | op::SLTIU
            | op::ANDI
            | op::ORI
            | op::XORI
            | op::LUI
            | op::PREF => {}
            op::SPECIAL => {
                if !matches!(
                    w.funct(),
                    special::SLL
                        | special::SRL
                        | special::SRA
                        | special::SLLV
                        | special::SRLV
                        | special::SRAV
                        | special::MOVZ
                        | special::MOVN
                        | special::SYNC
                        | special::MFHI
                        | special::MTHI
                        | special::MFLO
                        | special::MTLO
                        | special::DSLLV
                        | special::DSRLV
                        | special::DSRAV
                        | special::MULT
                        | special::MULTU
                        | special::ADDU
                        | special::SUBU
                        | special::AND
                        | special::OR
                        | special::XOR
                        | special::NOR
                        | special::SLT
                        | special::SLTU
                        | special::DADDU
                        | special::DSUBU
                        | special::MFSA
                        | special::MTSA
                        | special::DSLL
                        | special::DSRL
                        | special::DSRA
                        | special::DSLL32
                        | special::DSRL32
                        | special::DSRA32
                ) {
                    cause_live = true;
                }
            }
            op::COP1 => match w.rs() {
                0x00 | 0x04 | 0x14 => {}
                0x02 | 0x06 => cause_live = true,
                0x10 => match w.funct() {
                    0x00..=0x04 | 0x16 | 0x18..=0x1A | 0x1C..=0x1F => {
                        if !cause_live {
                            skip |= 1u64 << i;
                        }
                        cause_live = false;
                    }
                    0x05..=0x07 | 0x24 | 0x28 | 0x29 | 0x30 | 0x32 | 0x34 | 0x36 => {}
                    _ => cause_live = true,
                },
                _ => cause_live = true,
            },
            _ => cause_live = true,
        }
    }
    skip
}

/// Emits ADD.S, SUB.S, MUL.S, MADD.S, MSUB.S and the same to the accumulator, as
/// `ps2_ee::cop1` computes them (or via direct IEEE SSE2 + exp==255 guard in `fast_math`).
fn emit_fmac(a: &mut Asm, w: Word, ra: &EeRegAlloc, guards: &mut BlockGuards, skip_fcr31: bool) {
    let (fs, ft, fd) = (w.rd(), w.rt(), w.sa() as usize);
    let f = w.funct();
    let to_acc = matches!(f, 0x18..=0x1A | 0x1E | 0x1F);
    let subtract = matches!(f, 0x01 | 0x19 | 0x1D | 0x1F);
    let multiplies = matches!(f, 0x02 | 0x1A | 0x1C..=0x1F);
    let adds = !matches!(f, 0x02 | 0x1A);
    let dst_fpr = if to_acc { FPR_ACC } else { fd };
    let lbl_helper = a.new_label();
    let lbl_clear = (!skip_fcr31).then(|| a.new_label());
    let lbl_done = a.new_label();

    if guards.fast_math {
        let xs = guards.fpr.load_src_xmm(a, fs, Xmm::Xmm0);
        let xt_opt = guards.fpr.ensure_loaded(a, ft);
        let xacc_opt = if multiplies && adds { guards.fpr.ensure_loaded(a, FPR_ACC) } else { None };
        let fpr_dirty_mask = guards.fpr.current_dirty_mask();
        if xs != Xmm::Xmm0 {
            a.movaps_xx(Xmm::Xmm0, xs);
        }
        match (multiplies, adds, subtract) {
            (false, true, false) => {
                if let Some(xt) = xt_opt {
                    a.addss_xx(Xmm::Xmm0, xt);
                } else {
                    a.addss_xm(Xmm::Xmm0, Reg::Rbx, fpr(ft));
                }
            }
            (false, true, true) => {
                if let Some(xt) = xt_opt {
                    a.subss_xx(Xmm::Xmm0, xt);
                } else {
                    a.subss_xm(Xmm::Xmm0, Reg::Rbx, fpr(ft));
                }
            }
            (true, false, _) => {
                if let Some(xt) = xt_opt {
                    a.mulss_xx(Xmm::Xmm0, xt);
                } else {
                    a.mulss_xm(Xmm::Xmm0, Reg::Rbx, fpr(ft));
                }
            }
            (true, true, false) => {
                if let Some(xt) = xt_opt {
                    a.mulss_xx(Xmm::Xmm0, xt);
                } else {
                    a.mulss_xm(Xmm::Xmm0, Reg::Rbx, fpr(ft));
                }
                if let Some(xacc) = xacc_opt {
                    a.addss_xx(Xmm::Xmm0, xacc);
                } else {
                    a.addss_xm(Xmm::Xmm0, Reg::Rbx, OFF_FPU_ACC);
                }
            }
            (true, true, true) => {
                if let Some(xt) = xt_opt {
                    a.mulss_xx(Xmm::Xmm0, xt);
                } else {
                    a.mulss_xm(Xmm::Xmm0, Reg::Rbx, fpr(ft));
                }
                if let Some(xacc) = xacc_opt {
                    a.movaps_xx(Xmm::Xmm1, xacc);
                } else {
                    a.movss_xm(Xmm::Xmm1, Reg::Rbx, OFF_FPU_ACC);
                }
                a.subss_xx(Xmm::Xmm1, Xmm::Xmm0);
                a.movaps_xx(Xmm::Xmm0, Xmm::Xmm1);
            }
            _ => unreachable!(),
        }
        // Guard against exp == 255 / Inf / NaN / overflow without touching normal zeros.
        a.movd_rx(Reg::Rax, Xmm::Xmm0);
        a.lea_sib32(Reg::Rcx, Reg::Rax, Reg::Rax, 0);
        a.cmp_ri32(Reg::Rcx, 0xFEFF_FFFCu32 as i32);
        a.jcc(Cc::A, lbl_helper);
        guards.fpr.commit_dest_xmm(a, dst_fpr, Xmm::Xmm0);
        if let Some(lbl_c) = lbl_clear {
            a.test_mi32(Reg::Rbx, OFF_FCR31, ps2_ee::cop1::FCR31_CAUSE_MASK);
            a.jcc(Cc::Ne, lbl_c);
        }
        a.bind(lbl_done);
        guards.fpu_cold.push(FpuCold::Fmac(Box::new(FmacCold {
            w,
            lbl_helper,
            carry: None,
            lbl_clear,
            lbl_done,
            product: None,
            sum: None,
            dirty_mask: ra.current_dirty_mask() & CALLER_SAVED_SLOT_MASK,
            valid_mask: ra.valid_mask & CALLER_SAVED_SLOT_MASK,
            fpr_dirty_mask,
            fpr_valid_mask: guards.fpr.valid_mask,
        })));
        return;
    }

    guards.fpr.load_into_r32(a, Reg::Rax, fs);
    guards.fpr.load_into_r32(a, Reg::Rcx, ft);
    if multiplies && adds {
        let _ = guards.fpr.ensure_loaded(a, FPR_ACC);
    }
    let fpr_dirty_mask = guards.fpr.current_dirty_mask();
    a.movd_xr(Xmm::Xmm0, Reg::Rax);
    a.movd_xr(Xmm::Xmm1, Reg::Rcx);
    let mut result = Xmm::Xmm0;
    let carry = multiplies.then(|| (a.new_label(), a.new_label()));
    let mut first_fpr = fs;
    let product = carry.map(|(lbl_zeros, lbl_carry)| {
        // The multiplier drops a carry when bit 1 of `ft` is set. That shows only when the
        // bits below the result are all zero, for which `fs` has to have 22 zeros.
        a.test_ri32(Reg::Rcx, 2);
        a.jcc(Cc::E, lbl_carry);
        a.test_ri32(Reg::Rax, 0x003F_FFFF);
        a.jcc(Cc::E, lbl_zeros);
        a.bind(lbl_carry);
        a.mulss_xx(Xmm::Xmm1, Xmm::Xmm0);
        result = Xmm::Xmm1;
        let special = emit_ieee_result(a, Xmm::Xmm1);
        if adds {
            // The accumulator is the first operand, the product the second one.
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            guards.fpr.load_into_r32(a, Reg::Rax, FPR_ACC);
            a.movd_xr(Xmm::Xmm0, Reg::Rax);
            first_fpr = FPR_ACC;
        }
        special
    });
    let sum = adds.then(|| {
        if subtract {
            a.xor_ri32(Reg::Rcx, !MAGNITUDE);
        }
        emit_aligned_sum(a);
        result = Xmm::Xmm0;
        (emit_ieee_result(a, Xmm::Xmm0), SumCold { first_fpr, subtract })
    });
    guards.fpr.commit_dest_xmm(a, dst_fpr, result);
    if let Some(lbl_c) = lbl_clear {
        a.test_mi32(Reg::Rbx, OFF_FCR31, ps2_ee::cop1::FCR31_CAUSE_MASK);
        a.jcc(Cc::Ne, lbl_c);
    }
    a.bind(lbl_done);
    guards.fpu_cold.push(FpuCold::Fmac(Box::new(FmacCold {
        w,
        lbl_helper,
        carry,
        lbl_clear,
        lbl_done,
        product,
        sum,
        dirty_mask: ra.current_dirty_mask() & CALLER_SAVED_SLOT_MASK,
        valid_mask: ra.valid_mask & CALLER_SAVED_SLOT_MASK,
        fpr_dirty_mask,
        fpr_valid_mask: guards.fpr.valid_mask,
    })));
}

fn emit_fpu_cold(a: &mut Asm, cold: FpuCold, ra: &EeRegAlloc, fpr_alloc: &EeFprAlloc) {
    let c = match cold {
        FpuCold::Fmac(c) => c,
        FpuCold::Fdiv {
            w,
            lbl_helper,
            lbl_clear,
            lbl_done,
            dirty_mask,
            valid_mask,
            fpr_dirty_mask,
            fpr_valid_mask,
        } => {
            a.bind(lbl_helper);
            ra.emit_flush_mask(a, dirty_mask);
            fpr_alloc.emit_flush_mask(a, fpr_dirty_mask);
            a.mov_rr64(ABI_ARG0, Reg::Rbp);
            a.mov_ri32(ABI_ARG1, w.0);
            a.call_mem(Reg::Rbp, OFF_COP1_HELPER);
            ra.emit_reload_mask(a, valid_mask);
            fpr_alloc.emit_reload_mask(a, fpr_valid_mask);
            a.jmp(lbl_done);
            if let Some(lbl_c) = lbl_clear {
                a.bind(lbl_c);
                a.and_mi32(Reg::Rbx, OFF_FCR31, !ps2_ee::cop1::FCR31_CAUSE_MASK);
                a.jmp(lbl_done);
            }
            return;
        }
        FpuCold::Compare { w, lbl_unordered, lbl_set } => {
            a.bind(lbl_unordered);
            if let Some(xs) = fpr_alloc.reg_of(w.rd()) {
                a.movd_rx(Reg::Rax, xs);
            } else {
                a.mov_rm32(Reg::Rax, Reg::Rbx, fpr(w.rd()));
            }
            if let Some(xt) = fpr_alloc.reg_of(w.rt()) {
                a.movd_rx(Reg::Rcx, xt);
            } else {
                a.mov_rm32(Reg::Rcx, Reg::Rbx, fpr(w.rt()));
            }
            emit_ps2_ordered_key(a, Reg::Rax);
            emit_ps2_ordered_key(a, Reg::Rcx);
            a.cmp_rr32(Reg::Rax, Reg::Rcx);
            let cc = match w.funct() {
                0x32 => Cc::E,
                0x34 => Cc::L,
                _ => Cc::Le,
            };
            a.setcc(cc, Reg::Rax);
            a.jmp(lbl_set);
            return;
        }
    };
    if let Some((lbl_zeros, lbl_carry)) = c.carry {
        a.bind(lbl_zeros);
        a.test_ri32(Reg::Rax, EXPONENT);
        a.jcc(Cc::E, lbl_carry);
        a.jmp(c.lbl_helper);
    }
    if let Some(special) = c.product {
        // A product of 0 is right when an operand is 0.
        a.bind(special.label);
        a.test_ri32(Reg::Rax, MAGNITUDE);
        a.jcc(Cc::Ne, c.lbl_helper);
        if let Some(xs) = fpr_alloc.reg_of(c.w.rd()) {
            a.movd_rx(Reg::Rdx, xs);
            a.test_ri32(Reg::Rdx, EXPONENT);
        } else {
            a.test_mi32(Reg::Rbx, fpr(c.w.rd()), EXPONENT);
        }
        a.jcc(Cc::E, special.lbl_right);
        if let Some(xt) = fpr_alloc.reg_of(c.w.rt()) {
            a.movd_rx(Reg::Rdx, xt);
            a.test_ri32(Reg::Rdx, EXPONENT);
        } else {
            a.test_mi32(Reg::Rbx, fpr(c.w.rt()), EXPONENT);
        }
        a.jcc(Cc::E, special.lbl_right);
        a.jmp(c.lbl_helper);
    }
    if let Some((special, sum)) = c.sum {
        // A sum of 0 is right when the operands cancel, or are both 0.
        a.bind(special.label);
        a.test_ri32(Reg::Rax, MAGNITUDE);
        a.jcc(Cc::Ne, c.lbl_helper);
        if let Some(xfirst) = fpr_alloc.reg_of(sum.first_fpr) {
            a.movd_rx(Reg::Rax, xfirst);
        } else {
            a.mov_rm32(Reg::Rax, Reg::Rbx, fpr_off(sum.first_fpr));
        }
        a.movd_rx(Reg::Rcx, Xmm::Xmm1);
        if !sum.subtract {
            a.xor_ri32(Reg::Rcx, !MAGNITUDE);
        }
        a.cmp_rr32(Reg::Rax, Reg::Rcx);
        a.jcc(Cc::E, special.lbl_right);
        a.or_rr32(Reg::Rax, Reg::Rcx);
        a.test_ri32(Reg::Rax, EXPONENT);
        a.jcc(Cc::E, special.lbl_right);
    }
    a.bind(c.lbl_helper);
    ra.emit_flush_mask(a, c.dirty_mask);
    fpr_alloc.emit_flush_mask(a, c.fpr_dirty_mask);
    a.mov_rr64(ABI_ARG0, Reg::Rbp);
    a.mov_ri32(ABI_ARG1, c.w.0);
    a.call_mem(Reg::Rbp, OFF_COP1_HELPER);
    ra.emit_reload_mask(a, c.valid_mask);
    fpr_alloc.emit_reload_mask(a, c.fpr_valid_mask);
    a.jmp(c.lbl_done);

    if let Some(lbl_c) = c.lbl_clear {
        a.bind(lbl_c);
        a.and_mi32(Reg::Rbx, OFF_FCR31, !ps2_ee::cop1::FCR31_CAUSE_MASK);
        a.jmp(c.lbl_done);
    }
}

/// Bit-exact PS2 COP1 FPU helper invoked directly from compiled x86_64 blocks
/// with zero JIT exits.
unsafe extern "C" fn jit_cop1_helper(ctx_ptr: *mut JitContext, raw_word: u32) {
    use ps2_ee::cop1;
    // SAFETY: `ctx_ptr` points to uniquely borrowed `JitContext` for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.ee_ptr` is valid for `run_slice`, and nothing else borrows `cop1`.
    let Cop1 { fpr, acc, fcr31, .. } = unsafe { &mut (*ctx.ee_ptr).cop1 };
    let w = Word(raw_word);
    let fmt = w.rs();
    let ft = w.rt();
    let fs = w.rd();
    let fd = w.sa() as usize;

    let set_fmac = |fcr31: &mut u32, ovf: bool, udf: bool| {
        *fcr31 &= !cop1::FCR31_CAUSE_MASK;
        if ovf {
            *fcr31 |= cop1::FCR31_O | cop1::FCR31_SO;
        } else if udf {
            *fcr31 |= cop1::FCR31_U | cop1::FCR31_SU;
        }
    };
    let set_fdiv = |fcr31: &mut u32, inv: bool, div0: bool| {
        *fcr31 &= !cop1::FCR31_CAUSE_MASK;
        if inv {
            *fcr31 |= cop1::FCR31_I | cop1::FCR31_SI;
        } else if div0 {
            *fcr31 |= cop1::FCR31_D | cop1::FCR31_SD;
        }
    };

    if fmt == 0x14 {
        fpr[fd] = cop1::cvt_s_w(fpr[fs]);
        return;
    }

    let a = fpr[fs];
    let b = fpr[ft];
    match w.funct() {
        0x00 => {
            let (res, ovf, udf) = cop1::add_with_flags(a, b);
            fpr[fd] = res;
            set_fmac(fcr31, ovf, udf);
        }
        0x01 => {
            let (res, ovf, udf) = cop1::sub_with_flags(a, b);
            fpr[fd] = res;
            set_fmac(fcr31, ovf, udf);
        }
        0x02 => {
            let (res, ovf, udf) = cop1::mul_with_flags(a, b);
            fpr[fd] = res;
            set_fmac(fcr31, ovf, udf);
        }
        0x03 => {
            let (res, inv, div0) = cop1::div_with_flags(a, b);
            fpr[fd] = res;
            set_fdiv(fcr31, inv, div0);
        }
        0x04 => {
            let (res, inv, div0) = cop1::sqrt_with_flags(b);
            fpr[fd] = res;
            set_fdiv(fcr31, inv, div0);
        }
        0x16 => {
            let (res, inv, div0) = cop1::rsqrt_with_flags(a, b);
            fpr[fd] = res;
            set_fdiv(fcr31, inv, div0);
        }
        0x18 => {
            let (res, ovf, udf) = cop1::add_with_flags(a, b);
            *acc = res;
            set_fmac(fcr31, ovf, udf);
        }
        0x19 => {
            let (res, ovf, udf) = cop1::sub_with_flags(a, b);
            *acc = res;
            set_fmac(fcr31, ovf, udf);
        }
        0x1A => {
            let (res, ovf, udf) = cop1::mul_with_flags(a, b);
            *acc = res;
            set_fmac(fcr31, ovf, udf);
        }
        0x1C => {
            let (res, ovf, udf) = cop1::madd_with_flags(*acc, a, b);
            fpr[fd] = res;
            set_fmac(fcr31, ovf, udf);
        }
        0x1D => {
            let (res, ovf, udf) = cop1::msub_with_flags(*acc, a, b);
            fpr[fd] = res;
            set_fmac(fcr31, ovf, udf);
        }
        0x1E => {
            let (res, ovf, udf) = cop1::madd_with_flags(*acc, a, b);
            *acc = res;
            set_fmac(fcr31, ovf, udf);
        }
        0x1F => {
            let (res, ovf, udf) = cop1::msub_with_flags(*acc, a, b);
            *acc = res;
            set_fmac(fcr31, ovf, udf);
        }
        0x24 => fpr[fd] = cop1::cvt_w_s(a),
        0x28 => fpr[fd] = cop1::max(a, b),
        0x29 => fpr[fd] = cop1::min(a, b),
        _ => {}
    }
}

fn build_vu_lane_masks() -> [[u32; 4]; 16] {
    let mut masks = [[0u32; 4]; 16];
    for (m, slot) in masks.iter_mut().enumerate() {
        for (lane, word) in slot.iter_mut().enumerate() {
            *word = if ((m >> (3 - lane)) & 1) != 0 { u32::MAX } else { 0 };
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

/// Converts a PS2 float bit pattern in `reg` to its signed `i32` total-order
/// key for `MAX.S`/`MIN.S` (`-0.0 < +0.0`, denormals flushed to signed zero).
fn emit_ps2_minmax_key(a: &mut Asm, reg: Reg, tmp: Reg) {
    let lbl_norm = a.new_label();
    a.test_ri32(reg, 0x7F80_0000);
    a.jcc(Cc::Ne, lbl_norm);
    a.and_ri32(reg, 0x8000_0000);
    a.bind(lbl_norm);
    // If negative (bit 31 == 1): `-(mag) - 1 == reg ^ 0x7FFF_FFFF`.
    a.mov_rr32(tmp, reg);
    a.sar_ri32(tmp, 31);
    a.and_ri32(tmp, 0x7FFF_FFFF);
    a.xor_rr32(reg, tmp);
}

/// The bits of [`EeBus::vu0_busy`] with which a COP2 instruction needs the helper. Without
/// them compiled code executes it itself. `None` for the instructions that always need it.
///
/// The results of the FMAC instructions are the same in both. Only those that read Q wait for
/// a division.
fn cop2_inline_unless(word: u32) -> Option<u8> {
    const MOVES: u8 = VU0_RUNS;
    const fn fmac(code: u8) -> u8 {
        match code {
            0x1C | 0x20 | 0x21 | 0x24 | 0x25 => VU0_RUNS | VU0_DIVIDES,
            _ => VU0_RUNS,
        }
    }
    let fmt = ((word >> 21) & 0x1F) as u8;
    let rd = ((word >> 11) & 0x1F) as u8;
    match fmt {
        0x01 | 0x05 => Some(MOVES), // QMFC2 / QMTC2
        // CFC2 of the integer registers and I, of MAC and CLIP, of Status, of Q.
        0x02 => match rd {
            0..=15 | 21 => Some(MOVES),
            17 | 18 => Some(VU0_RUNS | VU0_FLAGS_DUE),
            16 => Some(VU0_RUNS | VU0_FLAGS_DUE | VU0_DIVIDES),
            22 => Some(VU0_RUNS | VU0_DIVIDES),
            _ => None,
        },
        // Non-interlocked CTC2 of I, Status and Q.
        0x06 if (word & 1) == 0 => match rd {
            21 => Some(MOVES),
            16 => Some(VU0_RUNS | VU0_FLAGS_DUE | VU0_DIVIDES),
            22 => Some(VU0_RUNS | VU0_DIVIDES),
            _ => None,
        },
        0x10..=0x1F => {
            let func = (word & 0x3F) as u8;
            match func {
                0x38 => Some(VU0_RUNS | VU0_DIVIDES), // VCALLMS
                0x10..=0x17 | 0x1D | 0x1F | 0x2B | 0x2F => Some(MOVES), // VMAX*, VMINI*
                0x00..=0x2F => Some(fmac(func)),
                0x3C..=0x3F => match (func & 3) | ((((word >> 6) & 0x1F) as u8) << 2) {
                    // VITOF*, VFTOI*, VABS, VNOP, VMOVE, VMR32
                    0x10..=0x17 | 0x1D | 0x2F..=0x31 => Some(MOVES),
                    0x1F => Some(VU0_RUNS | VU0_FLAGS_DUE), // VCLIP
                    0x38..=0x3A => Some(VU0_RUNS | VU0_DIVIDES), // VDIV, VSQRT, VRSQRT
                    0x3B => Some(VU0_RUNS | VU0_DIVIDES),   // VWAITQ
                    code @ (0x00..=0x2A | 0x2C..=0x2E) => Some(fmac(code)),
                    _ => None,
                },
                _ => None,
            }
        }
        _ => None,
    }
}

fn is_vcallms(word: u32) -> bool {
    word >> 25 == 0x25 && word & 0x3F == 0x38
}

/// The address that a `VCALLMS` starts at.
fn vcallms_addr(word: u32) -> u16 {
    ((word >> 6) as u16 & 0x7FFF).wrapping_mul(8)
}

/// Puts a `VCALLMS` off: [`JitContext::bus`] or `vu0_start_and_exec_cop2` runs it
/// with the cycle noted here. Updates `ctx.end`, `ctx.limit`, `ctx.exact_limit`,
/// and live `R14` inline matching [`JitContext::follow_deadline`] so chained blocks
/// and `EXIT_UNCOMPILED` exits observe the exact same deadline.
fn emit_vu0_call(a: &mut Asm, word: u32, cycles_before: i32, lbl_helper: Label) {
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_SLICE);
    a.test_rr64(Reg::Rdx, Reg::Rdx);
    a.jcc(Cc::E, lbl_helper);
    a.lea_mem(Reg::Rax, Reg::R13, cycles_before);
    a.add_rr64(Reg::Rdx, Reg::Rax);
    a.mov_mr64(Reg::Rbp, OFF_VU0_CALL_AT, Reg::Rax);
    a.mov_mi32(Reg::Rbp, OFF_VU0_CALL_ADDR, u32::from(vcallms_addr(word)));
    a.mov_mi8(Reg::Rbp, OFF_VU0_CALL_DUE, 1);
    a.movzx_rm8(Reg::Rcx, Reg::Rbp, OFF_VU0_BUSY);
    a.or_ri32(Reg::Rcx, u32::from(VU0_RUNS));
    a.mov_mr8(Reg::Rbp, OFF_VU0_BUSY, Reg::Rcx);
    let lbl_keep_limit = a.new_label();
    let lbl_exact = a.new_label();
    let lbl_no_underflow = a.new_label();
    a.cmp_rm64(Reg::Rdx, Reg::Rbp, OFF_END);
    a.jcc(Cc::Ae, lbl_keep_limit);
    a.mov_mr64(Reg::Rbp, OFF_END, Reg::Rdx);
    a.test_mi8(Reg::Rbp, OFF_NO_STOP_PC, 1);
    a.jcc(Cc::E, lbl_exact);
    a.lea_mem(Reg::Rcx, Reg::Rdx, MAX_BLOCK_INSNS as i32);
    a.cmp_rm64(Reg::Rcx, Reg::Rbp, OFF_HARD_CAP);
    a.jcc(Cc::A, lbl_exact);
    a.mov_mi8(Reg::Rbp, OFF_EXACT_LIMIT, 0);
    a.mov_mr64(Reg::Rbp, OFF_LIMIT, Reg::Rdx);
    a.mov_rr64(Reg::R14, Reg::Rdx);
    a.jmp(lbl_keep_limit);
    a.bind(lbl_exact);
    a.mov_mi8(Reg::Rbp, OFF_EXACT_LIMIT, 1);
    a.sub_ri64(Reg::Rdx, MAX_BLOCK_INSNS as i32);
    a.jcc(Cc::Ae, lbl_no_underflow);
    a.xor_rr32(Reg::Rdx, Reg::Rdx);
    a.bind(lbl_no_underflow);
    a.mov_mr64(Reg::Rbp, OFF_LIMIT, Reg::Rdx);
    a.mov_rr64(Reg::R14, Reg::Rdx);
    a.bind(lbl_keep_limit);
}

/// Resolves an in-flight deferred inline VU0 FDIV (`VDIV`/`VSQRT`/`VRSQRT`)
/// without calling `jit_cop2_helper`. When `stall` is true (`VWAITQ`, `VDIV`,
/// `VSQRT`, `VRSQRT`), advances `R13` to `vu0_fdiv_ready_at` (as long as it
/// stays strictly below `R14`) before committing `Q` and clearing `I`/`D`.
/// When `stall` is false (Q-reading FMAC / `CFC2`), commits only if already
/// ready (`cur >= ready_at`), falling back to `lbl_helper` otherwise.
fn emit_vu0_fdiv_commit_inline(a: &mut Asm, cycles_before: i32, stall: bool, lbl_helper: Label) {
    let lbl_done = a.new_label();
    a.test_mi8(Reg::Rbp, OFF_VU0_BUSY, VU0_DIVIDES);
    a.jcc(Cc::E, lbl_done);
    a.mov_rm64(Reg::Rax, Reg::Rbp, OFF_VU0_FDIV_READY_AT);
    a.test_rr64(Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, lbl_helper);
    a.lea_mem(Reg::Rcx, Reg::R13, cycles_before);
    if stall {
        let lbl_ready = a.new_label();
        a.cmp_rr64(Reg::Rcx, Reg::Rax);
        a.jcc(Cc::Ae, lbl_ready);
        a.cmp_rr64(Reg::Rax, Reg::R14);
        a.jcc(Cc::Ae, lbl_helper);
        a.sub_rr64(Reg::Rax, Reg::Rcx);
        a.add_rr64(Reg::R13, Reg::Rax);
        a.bind(lbl_ready);
    } else {
        a.cmp_rr64(Reg::Rcx, Reg::Rax);
        a.jcc(Cc::B, lbl_helper);
    }
    // Commit `Q`, clear current `I`/`D` (bits 4..5) while preserving sticky bits,
    // and clear deferred FDIV state + `VU0_DIVIDES`.
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_Q_PTR);
    a.mov_rm32(Reg::Rcx, Reg::Rbp, OFF_VU0_FDIV_Q);
    a.mov_mr32(Reg::Rdx, 0, Reg::Rcx);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_STATUS_PTR);
    a.movzx_rm16(Reg::Rcx, Reg::Rdx, 0);
    a.and_ri32(Reg::Rcx, !0x0030u32);
    a.mov_mr16(Reg::Rdx, 0, Reg::Rcx);
    a.mov_mi64_sext32(Reg::Rbp, OFF_VU0_FDIV_READY_AT, 0);
    a.movzx_rm8(Reg::Rcx, Reg::Rbp, OFF_VU0_BUSY);
    a.and_ri32(Reg::Rcx, !u32::from(VU0_DIVIDES));
    a.mov_mr8(Reg::Rbp, OFF_VU0_BUSY, Reg::Rcx);
    a.bind(lbl_done);
}

/// Emits native SSE2 `VDIV` (`0x38`), `VSQRT` (`0x39`), and `VRSQRT` (`0x3A`)
/// matching `ps2_vu::float::ps2_{div,sqrt,rsqrt}` bit-for-bit on normal
/// non-zero (and strictly positive for sqrt/rsqrt) inputs whose output stays
/// within normal PS2 float exponents `1..=254`, deferring the 7/13-cycle
/// pipeline into `JitContext` with zero `extern "C"` calls.
fn emit_vu0_fdiv_inline(a: &mut Asm, word: u32, cycles_before: i32, lbl_helper: Label) {
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_SLICE);
    a.test_rr64(Reg::Rdx, Reg::Rdx);
    a.jcc(Cc::E, lbl_helper);

    let op2 = ((word & 3) | (((word >> 6) & 0x1F) << 2)) as u8;
    let fs = ((word >> 11) & 0x1F) as usize;
    let ft = ((word >> 16) & 0x1F) as usize;
    let fsf = ((word >> 21) & 3) as usize;
    let ftf = ((word >> 23) & 3) as usize;
    let latency: u8 = if op2 == 0x3A { 13 } else { 7 };

    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_VF_PTR);
    // Load denominator (`ft.ftf`) into `Rcx`.
    if ft == 0 {
        if ftf != 3 {
            // `vf0.xyz == 0.0` (div-by-zero or sqrt(0)): handle via helper.
            a.jmp(lbl_helper);
            return;
        }
        a.mov_ri32(Reg::Rcx, 0x3F80_0000);
    } else {
        a.mov_rm32(Reg::Rcx, Reg::Rdx, (ft as i32) * 16 + (ftf as i32) * 4);
    }

    if op2 == 0x39 {
        // VSQRT: require strictly positive normal (`0x0080_0000..0x7F80_0000`).
        a.mov_rr32(Reg::Rax, Reg::Rcx);
        a.add_ri32(Reg::Rax, -0x0080_0000);
        a.cmp_ri32(Reg::Rax, 0x7F00_0000);
        a.jcc(Cc::Ae, lbl_helper);
        a.movd_xr(Xmm::Xmm0, Reg::Rcx);
        a.cvtss2sd_xx(Xmm::Xmm0, Xmm::Xmm0);
        a.sqrtsd_xx(Xmm::Xmm0, Xmm::Xmm0);
    } else {
        // VDIV (`0x38`) or VRSQRT (`0x3A`): load numerator (`fs.fsf`) into `Rax`.
        if fs == 0 {
            if fsf != 3 {
                a.jmp(lbl_helper);
                return;
            }
            a.mov_ri32(Reg::Rax, 0x3F80_0000);
        } else {
            a.mov_rm32(Reg::Rax, Reg::Rdx, (fs as i32) * 16 + (fsf as i32) * 4);
        }
        // Validate numerator `exp in 1..=254`.
        a.mov_rr32(Reg::Rdx, Reg::Rax);
        a.and_ri32(Reg::Rdx, 0x7F80_0000);
        a.add_ri32(Reg::Rdx, -0x0080_0000);
        a.cmp_ri32(Reg::Rdx, 0x7F00_0000);
        a.jcc(Cc::Ae, lbl_helper);
        // Validate denominator (`exp in 1..=254`, and strictly positive for VRSQRT).
        a.mov_rr32(Reg::Rdx, Reg::Rcx);
        if op2 == 0x38 {
            a.and_ri32(Reg::Rdx, 0x7F80_0000);
        }
        a.add_ri32(Reg::Rdx, -0x0080_0000);
        a.cmp_ri32(Reg::Rdx, 0x7F00_0000);
        a.jcc(Cc::Ae, lbl_helper);

        a.movd_xr(Xmm::Xmm0, Reg::Rax);
        a.movd_xr(Xmm::Xmm1, Reg::Rcx);
        a.cvtss2sd_xx(Xmm::Xmm0, Xmm::Xmm0);
        a.cvtss2sd_xx(Xmm::Xmm1, Xmm::Xmm1);
        if op2 == 0x3A {
            a.sqrtsd_xx(Xmm::Xmm1, Xmm::Xmm1);
        }
        a.divsd_xx(Xmm::Xmm0, Xmm::Xmm1);
    }

    // Validate the exact `f64` exponent BEFORE `cvtsd2ss` (under RZ mode, `cvtsd2ss`
    // would saturate overflow to `FLT_MAX` instead of PS2 `MAX_MAGNITUDE`):
    // `exp32 = exp64 - 896` must stay in `1..=254` (`exp64` in `897..=1150`, i.e.
    // high-word bits `0x3810_0000..=0x47E0_0000`).
    a.pshufd_xxi(Xmm::Xmm1, Xmm::Xmm0, 0x01);
    a.movd_rx(Reg::Rcx, Xmm::Xmm1);
    a.and_ri32(Reg::Rcx, 0x7FF0_0000);
    a.add_ri32(Reg::Rcx, -0x3810_0000);
    a.cmp_ri32(Reg::Rcx, 0x0FE0_0000);
    a.jcc(Cc::Ae, lbl_helper);

    a.cvtsd2ss_xx(Xmm::Xmm0, Xmm::Xmm0);
    a.movd_rx(Reg::Rax, Xmm::Xmm0);

    // Record deferred FDIV completion in `JitContext` and set `VU0_DIVIDES`.
    a.mov_mr32(Reg::Rbp, OFF_VU0_FDIV_Q, Reg::Rax);
    a.lea_mem(Reg::Rcx, Reg::R13, cycles_before);
    a.mov_mr64(Reg::Rbp, OFF_VU0_FDIV_START_AT, Reg::Rcx);
    a.add_ri64(Reg::Rcx, i32::from(latency));
    a.mov_mr64(Reg::Rbp, OFF_VU0_FDIV_READY_AT, Reg::Rcx);
    a.mov_mi8(Reg::Rbp, OFF_VU0_FDIV_LATENCY, latency);
    a.movzx_rm8(Reg::Rcx, Reg::Rbp, OFF_VU0_BUSY);
    a.or_ri32(Reg::Rcx, u32::from(VU0_DIVIDES));
    a.mov_mr8(Reg::Rbp, OFF_VU0_BUSY, Reg::Rcx);
}

/// Computes a bitmask of instruction indices in `words` whose COP2 FMAC
/// `mac_flags`/`status_flags` updates are dead (overwritten by a later COP2 FMAC
/// in the same block before any `CFC2(16/17)`, `CTC2(16)`, `VCALLMS`, non-inlineable
/// COP2 op, or block exit can observe them).
fn compute_cop2_skip_flags(words: &[u32]) -> u64 {
    let mut skip = 0u64;
    let mut flags_live = true;
    for (i, &raw) in words.iter().enumerate().rev() {
        let w = Word(raw);
        if w.op() != op::COP2 {
            continue;
        }
        let fmt = ((raw >> 21) & 0x1F) as u8;
        let rd = ((raw >> 11) & 0x1F) as u8;
        match fmt {
            0x02 if matches!(rd, 16 | 17) => flags_live = true,
            0x06 if rd == 16 => flags_live = true,
            0x01 | 0x02 | 0x05 | 0x06 => {
                if cop2_inline_unless(raw).is_none() {
                    flags_live = true;
                }
            }
            0x10..=0x1F => {
                let func = (raw & 0x3F) as u8;
                let is_fmac = if func < 0x3C {
                    func <= 0x2F && !matches!(func, 0x10..=0x17 | 0x1D | 0x1F | 0x2B | 0x2F)
                } else {
                    let op2 = (func & 3) | ((((raw >> 6) & 0x1F) as u8) << 2);
                    matches!(op2, 0x00..=0x2A | 0x2C..=0x2E)
                };
                if is_fmac {
                    if !flags_live {
                        skip |= 1u64 << i;
                    }
                    flags_live = false;
                } else if is_vcallms(raw) || cop2_inline_unless(raw).is_none() {
                    flags_live = true;
                }
            }
            _ => flags_live = true,
        }
    }
    skip
}

/// Guards an SSE2 FMAC result `val` against IEEE Inf/NaN (`exp == 0xFF`) in any
/// active lane of `dest` (jumping to `lbl_helper` BEFORE mutating `vf`/`acc` so
/// exact `ps2-vu` integer/f64 math handles PS2 finite `0x7FFF_FFFF` without NaN
/// poisoning), and updates `vu0.mac_flags` (`Z`, `S`, `O=0`) + `vu0.status_flags`
/// unless `skip_flags` is set. Leaves `val` and `Rdx` untouched when returning normally.
///
/// `val` is `Xmm0`. A result that is too small for a number has the flag U too, which the
/// helper sets.
fn emit_vu0_guard_and_flags(
    a: &mut Asm,
    result: Vu0Result,
    dest: u8,
    lbl_helper: Label,
    fast_math: bool,
    skip_flags: bool,
) {
    let val = Xmm::Xmm0;
    let d = u32::from(dest & 0x0F);
    if d == 0 {
        if skip_flags {
            return;
        }
        a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_VU0_MAC_PTR);
        a.xor_rr32(Reg::Rax, Reg::Rax);
        a.mov_mr16(Reg::Rcx, 0, Reg::Rax);
        a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_VU0_STATUS_PTR);
        a.movzx_rm16(Reg::Rax, Reg::Rcx, 0);
        a.and_ri32(Reg::Rax, !0x000F);
        a.mov_mr16(Reg::Rcx, 0, Reg::Rax);
        return;
    }

    // Active lanes in SSE movmskps bit order (bit 0=x, 1=y, 2=z, 3=w).
    let dest_sse =
        u32::from(((dest & 8) >> 3) | ((dest & 4) >> 1) | ((dest & 2) << 1) | ((dest & 1) << 3));

    // 1. Guard: if ANY active lane has `|val| >= 0x7F7F_FFFF` (SSE2 RTZ overflow
    //    clamp, Inf, NaN, or PS2 finite `exp == 0xFF`), bail out to exact
    //    `jit_cop2_helper` BEFORE writing `vf`/`acc`!
    a.movaps_xx(Xmm::Xmm3, val);
    a.movups_xm(Xmm::Xmm4, Reg::Rbp, OFF_ABS_MASK);
    a.andps_xx(Xmm::Xmm3, Xmm::Xmm4);
    a.movaps_xx(Xmm::Xmm5, Xmm::Xmm3);
    a.movups_xm(Xmm::Xmm4, Reg::Rbp, OFF_OVF_GUARD_MAX);
    a.pcmpgtd_xx(Xmm::Xmm5, Xmm::Xmm4);
    if matches!(result, Vu0Result::SumOfProduct) {
        a.movups_xm(Xmm::Xmm6, Reg::Rbp, OFF_ABS_MASK);
        a.andps_xx(Xmm::Xmm6, Xmm::Xmm1);
        a.pcmpgtd_xx(Xmm::Xmm6, Xmm::Xmm4);
        a.orps_xx(Xmm::Xmm5, Xmm::Xmm6);
    }
    a.movmskps_rx(Reg::Rax, Xmm::Xmm5);
    a.test_ri32(Reg::Rax, dest_sse);
    a.jcc(Cc::Ne, lbl_helper);

    if skip_flags {
        return;
    }

    // 2. Zero (`Z`, bits 3..0): exp == 0 (exact PS2 zero + FTZ/DAZ).
    a.movups_xm(Xmm::Xmm4, Reg::Rbp, OFF_EXP_MASK);
    a.andps_xx(Xmm::Xmm3, Xmm::Xmm4);
    a.pxor_xx(Xmm::Xmm5, Xmm::Xmm5);
    a.pcmpeqd_xx(Xmm::Xmm5, Xmm::Xmm3);
    a.movmskps_rx(Reg::Rax, Xmm::Xmm5);
    a.movzx_rm8_sib(Reg::Rax, Reg::Rbp, Reg::Rax, 0, OFF_MAC_REV_LUT);
    a.and_ri32(Reg::Rax, d);
    if !fast_math {
        let lbl_no_zero = a.new_label();
        a.jcc(Cc::E, lbl_no_zero);
        // Zeros that are right: of operands that cancel, and of a factor that is zero.
        if let Vu0Result::Product(fs, order) = result {
            a.movups_xm(Xmm::Xmm7, Reg::Rdx, fs as i32 * 16);
            a.shufps_xxi(Xmm::Xmm7, Xmm::Xmm7, order);
            a.andps_xx(Xmm::Xmm7, Xmm::Xmm4);
            a.andps_xx(Xmm::Xmm4, Xmm::Xmm1);
            a.minps_xx(Xmm::Xmm7, Xmm::Xmm4);
            a.pxor_xx(Xmm::Xmm3, Xmm::Xmm3);
            a.pcmpeqd_xx(Xmm::Xmm7, Xmm::Xmm3);
        }
        a.andnps_xx(Xmm::Xmm7, Xmm::Xmm5);
        a.movmskps_rx(Reg::Rcx, Xmm::Xmm7);
        a.test_ri32(Reg::Rcx, dest_sse);
        a.jcc(Cc::Ne, lbl_helper);
        a.bind(lbl_no_zero);
    }

    // 3. Sign (`S`, bits 7..4).
    a.movmskps_rx(Reg::Rcx, val);
    a.movzx_rm8_sib(Reg::Rcx, Reg::Rbp, Reg::Rcx, 0, OFF_MAC_REV_LUT);
    a.and_ri32(Reg::Rcx, d);

    // 4. Store `mac_flags = Z | (S << 4)` and look up `(cur | (cur << 6))`
    //    from `mac_to_status_lut[mac]` in one load.
    a.shl_ri32(Reg::Rcx, 4);
    a.or_rr32(Reg::Rax, Reg::Rcx);
    a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_VU0_MAC_PTR);
    a.mov_mr16(Reg::Rcx, 0, Reg::Rax);
    a.movzx_rm16_sib(Reg::Rsi, Reg::Rbp, Reg::Rax, 1, OFF_MAC_TO_STATUS_LUT);
    a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_VU0_STATUS_PTR);
    a.movzx_rm16(Reg::Rax, Reg::Rcx, 0);
    a.and_ri32(Reg::Rax, !0x000F);
    a.or_rr32(Reg::Rax, Reg::Rsi);
    a.mov_mr16(Reg::Rcx, 0, Reg::Rax);
}

/// What the FMAC's result in `Xmm0` is, and what is left of its operands.
#[derive(Clone, Copy)]
enum Vu0Result {
    /// Of [`emit_vu0_sum`].
    Sum,
    /// The same, with the product in `Xmm1`.
    SumOfProduct,
    /// `vf[.0]`, its lanes in the order `.1`, times `Xmm1`.
    Product(usize, u8),
}

/// `x + y` or `x - y` into `Xmm0`, as `ps2_vu::float::ps2_add` computes them for exponents
/// below 255. `Xmm7` gets the lanes with equal magnitudes. Keeps `x` and `y`, which are not
/// above `Xmm2`, and clobbers `Xmm3` to `Xmm6`.
///
/// The FMAC's aligner keeps one bit of the smaller operand below the larger one's last
/// place. With `C` one exponent below the larger operand's, `(|v| + C) - C` truncates `|v|`
/// there, and the truncating sum of the two is then the FMAC's. A lane that is not below `C`
/// has nothing to drop and adds zero instead.
fn emit_vu0_sum(a: &mut Asm, x: Xmm, y: Xmm, subtract: bool) {
    let (ux, uy, c, k) = (Xmm::Xmm3, Xmm::Xmm4, Xmm::Xmm5, Xmm::Xmm6);
    a.movups_xm(ux, Reg::Rbp, OFF_ABS_MASK);
    a.movaps_xx(uy, ux);
    a.andps_xx(ux, x);
    a.andps_xx(uy, y);
    a.movaps_xx(Xmm::Xmm7, ux);
    a.pcmpeqd_xx(Xmm::Xmm7, uy);
    a.movups_xm(c, Reg::Rbp, OFF_EXP_MASK);
    a.movaps_xx(k, ux);
    a.maxps_xx(k, uy);
    a.andps_xx(c, k);
    a.pcmpeqd_xx(k, k);
    a.psrld_xi(k, 31);
    a.pslld_xi(k, 23);
    a.psubd_xx(c, k);
    for (v, u) in [(x, ux), (y, uy)] {
        a.movaps_xx(k, c);
        a.pcmpgtd_xx(k, u);
        a.andps_xx(k, c);
        a.addps_xx(u, k);
        a.subps_xx(u, k);
        a.movups_xm(k, Reg::Rbp, OFF_ABS_MASK);
        a.andnps_xx(k, v);
        a.orps_xx(u, k);
    }
    if subtract {
        a.subps_xx(ux, uy);
    } else {
        a.addps_xx(ux, uy);
    }
    a.movaps_xx(Xmm::Xmm0, ux);
}

/// The FMAC operation `code`, which has the same numbers with a result in `vf` and in `ACC`,
/// into `Xmm0`, and its flags. `Rdx` points to `vf` and stays.
fn emit_vu0_fmac(
    a: &mut Asm,
    code: u8,
    (fs, ft): (usize, usize),
    dest: u8,
    lbl_helper: Label,
    fast_math: bool,
    skip_flags: bool,
) {
    a.movups_xm(Xmm::Xmm0, Reg::Rdx, fs as i32 * 16);
    match code {
        0x28..=0x2D => a.movups_xm(Xmm::Xmm1, Reg::Rdx, ft as i32 * 16),
        0x1C | 0x1E | 0x20..=0x27 => {
            let q = matches!(code, 0x1C | 0x20 | 0x21 | 0x24 | 0x25);
            a.mov_rm64(Reg::Rcx, Reg::Rbp, if q { OFF_VU0_Q_PTR } else { OFF_VU0_I_PTR });
            a.movss_xm(Xmm::Xmm1, Reg::Rcx, 0);
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0);
        }
        _ => {
            a.movups_xm(Xmm::Xmm1, Reg::Rdx, ft as i32 * 16);
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, (code & 3) * 0x55);
        }
    }
    let result = match code {
        0x18..=0x1B | 0x1C | 0x1E | 0x2A => {
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            Vu0Result::Product(fs, 0xE4)
        }
        0x08..=0x0F | 0x21 | 0x23 | 0x25 | 0x27 | 0x29 | 0x2D => {
            let subtract = matches!(code, 0x0C..=0x0F | 0x25 | 0x27 | 0x2D);
            a.mulps_xx(Xmm::Xmm1, Xmm::Xmm0);
            a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_VU0_ACC_PTR);
            if fast_math {
                a.movups_xm(Xmm::Xmm0, Reg::Rcx, 0);
                if subtract {
                    a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
                } else {
                    a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
                }
            } else {
                a.movups_xm(Xmm::Xmm2, Reg::Rcx, 0);
                emit_vu0_sum(a, Xmm::Xmm2, Xmm::Xmm1, subtract);
            }
            Vu0Result::SumOfProduct
        }
        0x00..=0x07 | 0x20 | 0x22 | 0x24 | 0x26 | 0x28 | 0x2C => {
            let subtract = matches!(code, 0x04..=0x07 | 0x24 | 0x26 | 0x2C);
            if fast_math {
                if subtract {
                    a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
                } else {
                    a.addps_xx(Xmm::Xmm0, Xmm::Xmm1);
                }
            } else {
                emit_vu0_sum(a, Xmm::Xmm0, Xmm::Xmm1, subtract);
            }
            Vu0Result::Sum
        }
        _ => unreachable!("no FMAC operation: {code:02x}"),
    };
    emit_vu0_guard_and_flags(a, result, dest, lbl_helper, fast_math, skip_flags);
}

/// Exact PS2 sign-magnitude vector `VMAX`/`VMIN` on `Xmm0` and `Xmm1` -> `Xmm0`
/// (flushes denormals to signed zero; ties pick `Xmm0`). Clobbers `Xmm1..Xmm7`.
fn emit_cop2_ps2_minmax(a: &mut Asm, is_min: bool) {
    a.pxor_xx(Xmm::Xmm6, Xmm::Xmm6);
    a.movups_xm(Xmm::Xmm7, Reg::Rbp, OFF_EXP_MASK);
    a.movups_xm(Xmm::Xmm5, Reg::Rbp, OFF_ABS_MASK);

    a.movaps_xx(Xmm::Xmm2, Xmm::Xmm0);
    a.pand_xx(Xmm::Xmm2, Xmm::Xmm7);
    a.pcmpeqd_xx(Xmm::Xmm2, Xmm::Xmm6);
    a.pand_xx(Xmm::Xmm2, Xmm::Xmm5);
    a.pandn_xx(Xmm::Xmm2, Xmm::Xmm0);
    a.movaps_xx(Xmm::Xmm0, Xmm::Xmm2);

    a.movaps_xx(Xmm::Xmm2, Xmm::Xmm1);
    a.pand_xx(Xmm::Xmm2, Xmm::Xmm7);
    a.pcmpeqd_xx(Xmm::Xmm2, Xmm::Xmm6);
    a.pand_xx(Xmm::Xmm2, Xmm::Xmm5);
    a.pandn_xx(Xmm::Xmm2, Xmm::Xmm1);
    a.movaps_xx(Xmm::Xmm1, Xmm::Xmm2);

    a.movaps_xx(Xmm::Xmm4, Xmm::Xmm0);
    a.psrad_xi(Xmm::Xmm4, 31);
    a.movaps_xx(Xmm::Xmm2, Xmm::Xmm0);
    a.pand_xx(Xmm::Xmm2, Xmm::Xmm5);
    a.pxor_xx(Xmm::Xmm2, Xmm::Xmm4);
    a.psubd_xx(Xmm::Xmm2, Xmm::Xmm4);

    a.movaps_xx(Xmm::Xmm4, Xmm::Xmm1);
    a.psrad_xi(Xmm::Xmm4, 31);
    a.movaps_xx(Xmm::Xmm3, Xmm::Xmm1);
    a.pand_xx(Xmm::Xmm3, Xmm::Xmm5);
    a.pxor_xx(Xmm::Xmm3, Xmm::Xmm4);
    a.psubd_xx(Xmm::Xmm3, Xmm::Xmm4);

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

/// Emits native x86_64/SSE2 for an inlineable VU0 COP2 macro-mode instruction
/// directly against `ctx.vu0_vf_ptr`, `ctx.vu0_acc_ptr`, `ctx.vu0_q_ptr`,
/// `ctx.vu0_i_ptr`, `ctx.vu0_mac_ptr`, and `ctx.vu0_status_ptr` (called only
/// when `ctx.vu0_busy` has none of the bits that [`cop2_inline_unless`] names). Any FMAC lane producing `exp == 0xFF` jumps to
/// `lbl_helper` before writing state.
fn emit_cop2_sse2(
    a: &mut Asm,
    word: u32,
    lbl_helper: Label,
    fast_math: bool,
    skip_flags: bool,
    ra: &mut EeRegAlloc,
) {
    let fmt = ((word >> 21) & 0x1F) as u8;
    let rt = ((word >> 16) & 0x1F) as usize;
    let rd = ((word >> 11) & 0x1F) as usize;

    if fmt == 0x01 {
        // QMFC2 rt, rd: gpr[rt] = vu0.vf[rd]
        if rt != 0 {
            a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_VF_PTR);
            a.movdqu_xm(Xmm::Xmm0, Reg::Rdx, (rd as i32) * 16);
            a.movdqu_mx(Reg::Rbx, gpr_lo(rt), Xmm::Xmm0);
        }
        return;
    }
    if fmt == 0x02 {
        if rt != 0 {
            let dst = ra.dest_reg_or(rt, Reg::Rax);
            match rd {
                0 => a.xor_rr32(dst, dst),
                1..=15 => {
                    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_VI_PTR);
                    a.movzx_rm16(dst, Reg::Rdx, rd as i32 * 2);
                }
                18 => {
                    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_CLIP_PTR);
                    a.mov_rm32(dst, Reg::Rdx, 0);
                    a.and_ri32(dst, 0x00FF_FFFF);
                }
                16 => {
                    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_STATUS_PTR);
                    a.movzx_rm16(dst, Reg::Rdx, 0);
                    a.and_ri32(dst, 0x0FFF);
                }
                17 => {
                    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_MAC_PTR);
                    a.movzx_rm16(dst, Reg::Rdx, 0);
                }
                21 => {
                    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_I_PTR);
                    a.movsxd_rm(dst, Reg::Rdx, 0);
                }
                22 => {
                    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_Q_PTR);
                    a.movsxd_rm(dst, Reg::Rdx, 0);
                }
                _ => unreachable!("non-inlineable CFC2 rd"),
            }
            ra.commit_dest(a, rt, dst);
        }
        return;
    }
    if fmt == 0x06 {
        // Non-interlocked CTC2 rt, rd (rd in {16=Status, 21=I, 22=Q})
        match rd {
            16 => {
                // Sticky bits 11..6 (0x0FC0) are writable; current flags 5..0 are read-only.
                ra.load_into_r32(a, Reg::Rax, rt);
                a.and_ri32(Reg::Rax, 0x0FC0);
                a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_STATUS_PTR);
                a.movzx_rm16(Reg::Rcx, Reg::Rdx, 0);
                a.and_ri32(Reg::Rcx, 0x003F);
                a.or_rr32(Reg::Rcx, Reg::Rax);
                a.mov_mr16(Reg::Rdx, 0, Reg::Rcx);
            }
            21 => {
                a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_I_PTR);
                if let Some(h) = ra.reg_of(rt) {
                    a.mov_mr32(Reg::Rdx, 0, h);
                } else {
                    ra.load_into_r32(a, Reg::Rax, rt);
                    a.mov_mr32(Reg::Rdx, 0, Reg::Rax);
                }
            }
            22 => {
                a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_Q_PTR);
                if let Some(h) = ra.reg_of(rt) {
                    a.mov_mr32(Reg::Rdx, 0, h);
                } else {
                    ra.load_into_r32(a, Reg::Rax, rt);
                    a.mov_mr32(Reg::Rdx, 0, Reg::Rax);
                }
            }
            _ => unreachable!("non-inlineable CTC2 rd"),
        }
        return;
    }
    if fmt == 0x05 {
        // QMTC2 rt, rd: vu0.vf[rd] = gpr[rt]
        if rd != 0 {
            a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
            a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_VF_PTR);
            a.movdqu_mx(Reg::Rdx, (rd as i32) * 16, Xmm::Xmm0);
        }
        return;
    }

    let dest = ((word >> 21) & 0x0F) as u8;
    let ft = rt;
    let fs = rd;
    let fd = ((word >> 6) & 0x1F) as usize;
    let func = (word & 0x3F) as u8;

    let store_masked = |a: &mut Asm, base: Reg, disp: i32, mask: u8, val: Xmm| {
        if mask == 0 {
            return;
        }
        if mask == 0x0F {
            a.movups_mx(base, disp, val);
        } else {
            a.movups_xm(Xmm::Xmm4, Reg::Rbp, OFF_LANE_MASKS + i32::from(mask) * 16);
            a.movups_xm(Xmm::Xmm5, base, disp);
            a.andps_xx(val, Xmm::Xmm4);
            a.andnps_xx(Xmm::Xmm4, Xmm::Xmm5);
            a.orps_xx(val, Xmm::Xmm4);
            a.movups_mx(base, disp, val);
        }
    };
    let load_rhs_bc = |a: &mut Asm, base: Reg, reg_idx: usize, bc: u8| {
        a.movups_xm(Xmm::Xmm1, base, (reg_idx as i32) * 16);
        let imm = (bc & 3) * 0x55;
        a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, imm);
    };
    let load_rhs_scalar = |a: &mut Asm, ptr_off: i32| {
        a.mov_rm64(Reg::Rcx, Reg::Rbp, ptr_off);
        a.movss_xm(Xmm::Xmm1, Reg::Rcx, 0);
        a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0x00);
    };

    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_VF_PTR);

    if func >= 0x3C && ((word & 3) | (((word >> 6) & 0x1F) << 2)) == 0x1F {
        emit_cop2_clip(a, fs, ft);
        return;
    }
    if func < 0x3C {
        if func == 0x2E {
            // VOPMSUB: fd.xyz = acc.xyz - fs.yzx * ft.zxy
            a.movups_xm(Xmm::Xmm0, Reg::Rdx, (fs as i32) * 16);
            a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xC9);
            a.movups_xm(Xmm::Xmm1, Reg::Rdx, (ft as i32) * 16);
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0xD2);
            a.mulps_xx(Xmm::Xmm1, Xmm::Xmm0);
            a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_VU0_ACC_PTR);
            if fast_math {
                a.movups_xm(Xmm::Xmm0, Reg::Rcx, 0);
                a.subps_xx(Xmm::Xmm0, Xmm::Xmm1);
            } else {
                a.movups_xm(Xmm::Xmm2, Reg::Rcx, 0);
                emit_vu0_sum(a, Xmm::Xmm2, Xmm::Xmm1, true);
            }
            emit_vu0_guard_and_flags(
                a,
                Vu0Result::SumOfProduct,
                0x0E,
                lbl_helper,
                fast_math,
                skip_flags,
            );
            if fd != 0 {
                store_masked(a, Reg::Rdx, (fd as i32) * 16, 0x0E, Xmm::Xmm0);
            }
            return;
        }
        if matches!(func, 0x10..=0x17 | 0x1D | 0x1F | 0x2B | 0x2F) {
            if fd == 0 || dest == 0 {
                return;
            }
            a.movups_xm(Xmm::Xmm0, Reg::Rdx, (fs as i32) * 16);
            let is_min = match func {
                0x10..=0x13 => {
                    load_rhs_bc(a, Reg::Rdx, ft, func & 3);
                    false
                }
                0x14..=0x17 => {
                    load_rhs_bc(a, Reg::Rdx, ft, func & 3);
                    true
                }
                0x1D => {
                    load_rhs_scalar(a, OFF_VU0_I_PTR);
                    false
                }
                0x1F => {
                    load_rhs_scalar(a, OFF_VU0_I_PTR);
                    true
                }
                0x2B => {
                    a.movups_xm(Xmm::Xmm1, Reg::Rdx, (ft as i32) * 16);
                    false
                }
                0x2F => {
                    a.movups_xm(Xmm::Xmm1, Reg::Rdx, (ft as i32) * 16);
                    true
                }
                _ => unreachable!(),
            };
            emit_cop2_ps2_minmax(a, is_min);
            store_masked(a, Reg::Rdx, (fd as i32) * 16, dest, Xmm::Xmm0);
            return;
        }
        if dest == 0 {
            emit_vu0_guard_and_flags(a, Vu0Result::Sum, 0, lbl_helper, fast_math, skip_flags);
            return;
        }
        emit_vu0_fmac(a, func, (fs, ft), dest, lbl_helper, fast_math, skip_flags);
        if fd != 0 {
            store_masked(a, Reg::Rdx, (fd as i32) * 16, dest, Xmm::Xmm0);
        }
        return;
    }

    // Special2 (`func >= 0x3C`).
    let op2 = (func & 3) | ((fd as u8) << 2);
    match op2 {
        0x2F | 0x3B => {} // VNOP / VWAITQ (idle VU0 guarantees !running && !fdiv.busy)
        0x2E => {
            // VOPMULA: acc.xyz = fs.yzx * ft.zxy
            a.movups_xm(Xmm::Xmm0, Reg::Rdx, (fs as i32) * 16);
            a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0xC9);
            a.movups_xm(Xmm::Xmm1, Reg::Rdx, (ft as i32) * 16);
            a.shufps_xxi(Xmm::Xmm1, Xmm::Xmm1, 0xD2);
            a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            emit_vu0_guard_and_flags(
                a,
                Vu0Result::Product(fs, 0xC9),
                0x0E,
                lbl_helper,
                fast_math,
                skip_flags,
            );
            a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_VU0_ACC_PTR);
            store_masked(a, Reg::Rcx, 0, 0x0E, Xmm::Xmm0);
        }
        0x10..=0x13 => {
            if ft == 0 || dest == 0 {
                return;
            }
            a.movups_xm(Xmm::Xmm0, Reg::Rdx, (fs as i32) * 16);
            a.cvtdq2ps_xx(Xmm::Xmm0, Xmm::Xmm0);
            let scale_off = match op2 {
                0x11 => Some(OFF_ITOF4_SCALE),
                0x12 => Some(OFF_ITOF12_SCALE),
                0x13 => Some(OFF_ITOF15_SCALE),
                _ => None,
            };
            if let Some(off) = scale_off {
                a.movups_xm(Xmm::Xmm1, Reg::Rbp, off);
                a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            }
            store_masked(a, Reg::Rdx, (ft as i32) * 16, dest, Xmm::Xmm0);
        }
        0x14..=0x17 => {
            if ft == 0 || dest == 0 {
                return;
            }
            // Guard `|fs| < 2^(31 - frac_bits)` across active lanes before writing
            // `vf[ft]`; out-of-range or `exp == 0xFF` bails to exact `jit_cop2_helper`.
            let dest_sse = u32::from(
                ((dest & 8) >> 3) | ((dest & 4) >> 1) | ((dest & 2) << 1) | ((dest & 1) << 3),
            );
            let (scale_off, limit_off) = match op2 {
                0x14 => (None, OFF_FTOI0_LIMIT),
                0x15 => (Some(OFF_FTOI4_SCALE), OFF_FTOI4_LIMIT),
                0x16 => (Some(OFF_FTOI12_SCALE), OFF_FTOI12_LIMIT),
                _ => (Some(OFF_FTOI15_SCALE), OFF_FTOI15_LIMIT),
            };
            a.movups_xm(Xmm::Xmm0, Reg::Rdx, (fs as i32) * 16);
            a.movaps_xx(Xmm::Xmm2, Xmm::Xmm0);
            a.movups_xm(Xmm::Xmm3, Reg::Rbp, OFF_ABS_MASK);
            a.andps_xx(Xmm::Xmm2, Xmm::Xmm3);
            a.movups_xm(Xmm::Xmm3, Reg::Rbp, limit_off);
            a.pcmpgtd_xx(Xmm::Xmm2, Xmm::Xmm3);
            a.movmskps_rx(Reg::Rax, Xmm::Xmm2);
            a.test_ri32(Reg::Rax, dest_sse);
            a.jcc(Cc::Ne, lbl_helper);
            if let Some(off) = scale_off {
                a.movups_xm(Xmm::Xmm1, Reg::Rbp, off);
                a.mulps_xx(Xmm::Xmm0, Xmm::Xmm1);
            }
            a.cvttps2dq_xx(Xmm::Xmm0, Xmm::Xmm0);
            store_masked(a, Reg::Rdx, (ft as i32) * 16, dest, Xmm::Xmm0);
        }
        0x1D | 0x30 | 0x31 => {
            if ft == 0 || dest == 0 {
                return;
            }
            a.movups_xm(Xmm::Xmm0, Reg::Rdx, (fs as i32) * 16);
            match op2 {
                0x1D => {
                    a.movups_xm(Xmm::Xmm1, Reg::Rbp, OFF_ABS_MASK);
                    a.andps_xx(Xmm::Xmm0, Xmm::Xmm1);
                }
                0x30 => {}                                        // VMOVE
                0x31 => a.shufps_xxi(Xmm::Xmm0, Xmm::Xmm0, 0x39), // VMR32
                _ => unreachable!(),
            }
            store_masked(a, Reg::Rdx, (ft as i32) * 16, dest, Xmm::Xmm0);
        }
        _ => {
            if dest == 0 {
                emit_vu0_guard_and_flags(a, Vu0Result::Sum, 0, lbl_helper, fast_math, skip_flags);
                return;
            }
            emit_vu0_fmac(a, op2, (fs, ft), dest, lbl_helper, fast_math, skip_flags);
            a.mov_rm64(Reg::Rcx, Reg::Rbp, OFF_VU0_ACC_PTR);
            store_masked(a, Reg::Rcx, 0, dest, Xmm::Xmm0);
        }
    }
}

/// Emits `VCLIP`: compares `|x|`, `|y|` and `|z|` of `fs` with `|w|` of `ft` as integers,
/// which orders PS2 numbers of every exponent. Exponent 0 is zero. `Rdx` points to `vf`.
fn emit_cop2_clip(a: &mut Asm, fs: usize, ft: usize) {
    let (v, w, over, mask, zero) = (Xmm::Xmm0, Xmm::Xmm1, Xmm::Xmm2, Xmm::Xmm3, Xmm::Xmm4);
    a.movups_xm(v, Reg::Rdx, (fs as i32) * 16);
    a.movups_xm(w, Reg::Rdx, (ft as i32) * 16);
    a.shufps_xxi(w, w, 0xFF);
    a.movups_xm(mask, Reg::Rbp, OFF_ABS_MASK);
    a.movaps_xx(over, v);
    a.andps_xx(over, mask);
    a.andps_xx(w, mask);
    a.pcmpgtd_xx(over, w);
    a.movups_xm(mask, Reg::Rbp, OFF_EXP_MASK);
    a.andps_xx(mask, v);
    a.pxor_xx(zero, zero);
    a.pcmpeqd_xx(zero, mask);
    a.andnps_xx(zero, over);
    // `zero` has the lanes that are over. Split them by sign, and pair them up.
    a.psrad_xi(v, 31);
    a.movaps_xx(w, v);
    a.andnps_xx(w, zero);
    a.andps_xx(v, zero);
    a.movaps_xx(over, w);
    a.punpckldq_xx(w, v);
    a.punpckhdq_xx(over, v);
    a.movmskps_rx(Reg::Rax, w);
    a.movmskps_rx(Reg::Rcx, over);
    a.and_ri32(Reg::Rcx, 3);
    a.shl_ri32(Reg::Rcx, 4);
    a.or_rr32(Reg::Rax, Reg::Rcx);
    a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_CLIP_PTR);
    a.mov_rm32(Reg::Rcx, Reg::Rdx, 0);
    a.shl_ri32(Reg::Rcx, 6);
    a.or_rr32(Reg::Rax, Reg::Rcx);
    a.and_ri32(Reg::Rax, 0x00FF_FFFF);
    a.mov_mr32(Reg::Rdx, 0, Reg::Rax);
}

/// Zero-exit COP2 (VU0 macro mode) helper invoked directly from compiled EE blocks.
///
/// Return codes:
/// - `0`: completed (with optional VU0 interlock stall cycles stored in `ctx.stall_delta`)
/// - `1`: fall back to exact interpreter (`Reserved`, `Branch`, `UnknownControlReg`, or 0-cycle stall)
/// - `2`: stalled until `ctx.end` (with stall cycles stored in `ctx.stall_delta`; exits cleanly with `EXIT_LIMIT`)
unsafe extern "C" fn jit_cop2_helper<B: EeBus>(
    ctx_ptr: *mut JitContext,
    raw_word: u32,
    now: u64,
) -> u32 {
    use ps2_types::cop2::Cop2Outcome;
    // SAFETY: `ctx_ptr`, `ctx.bus_ptr`, and `ctx.gpr_ptr` are uniquely borrowed
    // for the synchronous duration of `EeJit::run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.gpr_ptr` points to `Ee::gpr` (`[Reg128; 32]`).
    let gprs = unsafe { core::slice::from_raw_parts_mut(ctx.gpr_ptr, 32) };

    // Only `CFC2` and `CTC2` reach other parts than VU0.
    let rs = (raw_word >> 21) & 0x1F;
    let control = matches!(rs, 0x02 | 0x06);
    ctx.stall_delta = 0;

    // Fused deferred `VCALLMS` + COP2 execution: start VU0 and resolve the
    // following COP2 instruction in one call without prematurely shortening
    // the machine deadline when VU0 finishes within `ctx.end`.
    if !control && ctx.vu0_call_due != 0 {
        ctx.vu0_call_due = 0;
        let call_addr = ctx.vu0_call_addr as u16;
        let call_at = ctx.vu0_call_at;
        // SAFETY: `bus_ptr` points to `B` for `run_slice`, and `vu0_call_due` was just consumed.
        let bus = unsafe { &mut *ctx.bus_ptr.cast::<B>() };
        if (ctx.vu0_busy & VU0_DIRECT_PENDING) != 0 {
            bus.vu0_flush_direct_deferred();
            ctx.vu0_busy &= !VU0_DIRECT_PENDING;
        }
        ctx.flush_vu0_fdiv(bus);
        let rt_val = if rs == 5 {
            let rt_idx = Word(raw_word).rt();
            if rt_idx == 0 { [0; 4] } else { gprs[rt_idx].to_u32s() }
        } else {
            [0; 4]
        };
        let eff_end = if ctx.vu0_slice != 0 {
            ctx.end.min(call_at.saturating_add(ctx.vu0_slice))
        } else {
            ctx.end
        };
        let (outcome, cur_now) =
            bus.vu0_start_and_exec_cop2(call_addr, call_at, raw_word, rt_val, now, eff_end);
        let adv = cur_now.saturating_sub(now);
        if adv > 0 {
            ctx.stall_delta = adv;
            if matches!(outcome, Cop2Outcome::Stalled) && cur_now >= eff_end {
                ctx.follow_vu0(bus, 0);
                return 2;
            }
        }
        let status = match outcome {
            Cop2Outcome::Completed => 0,
            Cop2Outcome::WriteGpr { rt, value } => {
                let idx = usize::from(rt) & 0x1F;
                if idx != 0 {
                    gprs[idx] = Reg128::from_u32s(value);
                }
                0
            }
            Cop2Outcome::WriteGpr32 { rt, value } => {
                let idx = usize::from(rt) & 0x1F;
                if idx != 0 {
                    gprs[idx].set_lo_i32(value);
                }
                0
            }
            Cop2Outcome::Stalled => {
                if ctx.stall_delta > 0 {
                    2
                } else {
                    1
                }
            }
            Cop2Outcome::Reserved(_)
            | Cop2Outcome::Branch { .. }
            | Cop2Outcome::UnknownControlReg { .. } => 1,
        };
        ctx.follow_vu0(bus, 0);
        return status;
    }

    // SAFETY: `B` is the bus of `EeJit::run_slice`, and only this helper uses it now.
    let bus = unsafe { ctx.bus::<B>() };

    let before = bus.jit_signal_state();
    // VCALLMS
    if is_vcallms(raw_word) && bus.vu0_call(vcallms_addr(raw_word), now) {
        ctx.follow_vu0(bus, before.1);
        return 0;
    }
    // QMTC2.I, mostly after the end of the program that it waits for
    if raw_word >> 21 == 0x12 << 5 | 5 && raw_word & 1 != 0 && bus.vu0_has_ended(now) {
        let (rt, rd) = (Word(raw_word).rt(), Word(raw_word).rd());
        if rd != 0 {
            let value = if rt == 0 { [0; 4] } else { gprs[rt].to_u32s() };
            // SAFETY: `vu0_vf_ptr` points to the bus's 32 registers, and `rd` is below 32.
            unsafe { *ctx.vu0_vf_ptr.add(rd) = value };
        }
        ctx.follow_vu0(bus, before.1);
        return 0;
    }
    let rt_val = if rs == 5 || rs == 6 {
        let rt_idx = Word(raw_word).rt();
        if rt_idx == 0 { [0; 4] } else { gprs[rt_idx].to_u32s() }
    } else {
        [0; 4]
    };

    let (outcome, cur_now) = bus.exec_cop2_with_limit(raw_word, rt_val, now, ctx.end);
    let adv = cur_now.saturating_sub(now);
    if adv > 0 {
        ctx.stall_delta = adv;
        if matches!(outcome, Cop2Outcome::Stalled) && cur_now >= ctx.end {
            ctx.vu0_busy = bus.vu0_busy();
            return 2;
        }
    }

    let status = match outcome {
        Cop2Outcome::Completed => 0,
        Cop2Outcome::WriteGpr { rt, value } => {
            let idx = usize::from(rt) & 0x1F;
            if idx != 0 {
                gprs[idx] = Reg128::from_u32s(value);
            }
            0
        }
        Cop2Outcome::WriteGpr32 { rt, value } => {
            let idx = usize::from(rt) & 0x1F;
            if idx != 0 {
                gprs[idx].set_lo_i32(value);
            }
            0
        }
        Cop2Outcome::Stalled => {
            if ctx.stall_delta > 0 {
                2
            } else {
                1
            }
        }
        Cop2Outcome::Reserved(_)
        | Cop2Outcome::Branch { .. }
        | Cop2Outcome::UnknownControlReg { .. } => 1,
    };
    if control {
        ctx.vu0_busy = bus.vu0_busy();
        ctx.scratchpad_ptr = scratchpad::direct_ptr(bus);
        ctx.follow_machine(bus, before, cur_now);
    } else {
        ctx.follow_vu0(bus, before.1);
    }
    status
}

/// Zero-exit `LQC2` helper delivering a 128-bit quadword from `ctx.tmp_qword` to VU0.
unsafe extern "C" fn jit_lqc2_helper<B: EeBus>(ctx_ptr: *mut JitContext, ft: u32, now: u64) {
    // SAFETY: `ctx_ptr` and `ctx.bus_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `B` is the bus of `EeJit::run_slice`, and only this helper uses it now.
    let bus = unsafe { ctx.bus::<B>() };
    let before = bus.jit_signal_state().1;
    bus.lqc2(ft as u8, ctx.tmp_qword, now);
    ctx.follow_vu0(bus, before);
}

/// Zero-exit `SQC2` helper fetching a 128-bit quadword from VU0 into `ctx.tmp_qword`.
unsafe extern "C" fn jit_sqc2_helper<B: EeBus>(ctx_ptr: *mut JitContext, ft: u32, now: u64) {
    // SAFETY: `ctx_ptr` and `ctx.bus_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `B` is the bus of `EeJit::run_slice`, and only this helper uses it now.
    let bus = unsafe { ctx.bus::<B>() };
    let before = bus.jit_signal_state().1;
    ctx.tmp_qword = bus.sqc2(ft as u8, now);
    ctx.follow_vu0(bus, before);
}

/// Zero-exit `MFC0` / `MFPS` / `MFPC` helper with exact live `Count`/`Random`/`Perf` sync.
unsafe extern "C" fn jit_mfc0_helper(ctx_ptr: *mut JitContext, raw_word: u32, now: u64) -> u32 {
    // SAFETY: `ctx_ptr` and `ctx.cop0_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.cop0_ptr` points to `Ee::cop0` for the duration of `run_slice`.
    let cop0 = unsafe { &mut *ctx.cop0_ptr };
    ctx.sync_cop0(cop0, now);
    let w = Word(raw_word);
    let rd = w.rd() as u8;
    if rd == ps2_ee::cop0::reg::PERF { cop0.read_perf(w.funct()) } else { cop0.read_reg(rd) }
}

/// Executes `SYSCALL`, `ERET` or `MTC0 Status` (`value` is the new `Status`) at
/// `ctx.pc`, sets `ctx.pc` to the next instruction and refreshes the flags in
/// `ctx` that follow from `Status`. Returns a `SYSTEM_*` result.
unsafe extern "C" fn jit_system_helper(
    ctx_ptr: *mut JitContext,
    raw_word: u32,
    value: u32,
    now: u64,
) -> u32 {
    // SAFETY: `ctx_ptr` is uniquely borrowed for the synchronous duration of `EeJit::run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.cop0_ptr` points to `Ee::cop0` for the duration of `run_slice`.
    let cop0 = unsafe { &mut *ctx.cop0_ptr };
    let w = Word(raw_word);
    let is_mtc0 = w.op() == op::COP0 && w.rs() == 0x04;
    // `ERL` changes the address map.
    if (cop0.status & status::ERL) != 0 || (is_mtc0 && (value & status::ERL) != 0) {
        return SYSTEM_INTERPRET;
    }
    // Running performance counters count by processor mode, up to here in the old one.
    if (cop0.perf & pccr::CTE) != 0 {
        ctx.sync_cop0(cop0, now);
    }
    ctx.pc = if is_mtc0 {
        cop0.write_reg(cop0_reg::STATUS, value);
        ctx.pc.wrapping_add(4)
    } else if w.op() == op::COP0 {
        cop0.eret()
    } else {
        cop0.take_level1(ctx.pc, false, ExcCode::Syscall, Level1Kind::General, None)
    };
    ctx.set_status_flags(cop0);
    if cop0.interrupt_pending() { SYSTEM_INTERRUPT } else { SYSTEM_GO_ON }
}

/// Zero-exit helper executing any decoded R5900 `MMI` instruction that is not
/// natively inlined in x86_64/SSE2.
unsafe extern "C" fn jit_mmi_helper(ctx_ptr: *mut JitContext, raw_word: u32) {
    // SAFETY: `ctx_ptr` and `ctx.gpr_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.gpr_ptr` points to `Ee::gpr` (`[Reg128; 32]`).
    let gpr = unsafe { &mut *(ctx.gpr_ptr.cast::<[Reg128; 32]>()) };
    let word = Word(raw_word);
    if let Some(mmi) = decode_mmi(word) {
        // SAFETY: `ctx.ee_ptr` is valid for `run_slice`, and nothing else borrows these.
        let (hi, lo, hi1, lo1, sa) = unsafe {
            let ee = ctx.ee_ptr;
            (&mut (*ee).hi, &mut (*ee).lo, &mut (*ee).hi1, &mut (*ee).lo1, (*ee).sa)
        };
        let mut regs = MmiRegs { gpr, hi: *hi, lo: *lo, hi1: *hi1, lo1: *lo1, sa };
        regs.exec_decoded(mmi, word);
        (*hi, *lo, *hi1, *lo1) = (regs.hi, regs.lo, regs.hi1, regs.lo1);
    }
}

/// Zero-exit `CACHE` helper for non-IFL I-Cache and D-Cache operations.
///
/// Returns `0` when completed with zero bus cost and no exception, or `1`
/// (before mutating any state) if a TLB fault or dirty D-cache writeback
/// requires falling back to the exact interpreter.
unsafe extern "C" fn jit_cache_helper(ctx_ptr: *mut JitContext, raw_word: u32) -> u32 {
    // SAFETY: `ctx_ptr` is uniquely borrowed for the duration of `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.gpr_ptr` points to `Ee::gpr` (`[Reg128; 32]`), disjoint from `cop0` and `caches`.
    let gprs = unsafe { core::slice::from_raw_parts(ctx.gpr_ptr, 32) };
    // SAFETY: `ctx.cop0_ptr` points to `Ee::cop0`, disjoint from `gpr` and `caches`.
    let cop0 = unsafe { &mut *ctx.cop0_ptr };
    // SAFETY: `ctx.caches_ptr` points to `Ee::caches`, disjoint from `gpr` and `cop0`.
    let caches = unsafe { &mut *ctx.caches_ptr };

    let w = Word(raw_word);
    let rs = w.rs();
    let base = if rs == 0 { 0 } else { gprs[rs].lo_u64() as u32 };
    let vaddr = base.wrapping_add(w.simm() as u32);
    let way = (vaddr & 1) as usize;
    let icache_line = ((vaddr >> 6) & 0x7F) as usize;
    let dcache_line = ((vaddr >> 6) & 0x3F) as usize;

    match w.rt() as u8 {
        0x00 => {
            cop0.tag_lo = caches.icache_index_load_tag(icache_line, way);
            0
        }
        0x01 => {
            cop0.tag_lo = caches.icache_index_load_data(vaddr, way);
            0
        }
        0x04 => {
            caches.icache_index_store_tag(icache_line, way, cop0.tag_lo);
            0
        }
        0x05 => {
            caches.icache_index_store_data(vaddr, way, cop0.tag_lo);
            0
        }
        0x07 => {
            caches.icache_index_invalidate(icache_line, way);
            0
        }
        0x0B => match cop0.translate(vaddr, AccessKind::Load) {
            Ok(Translation::Physical { phys, .. }) => {
                caches.icache_hit_invalidate(vaddr, phys);
                0
            }
            Ok(Translation::Scratchpad { .. }) => 0,
            Err(_) => 1,
        },
        0x10 => {
            cop0.tag_lo = caches.dcache_index_load_tag(dcache_line, way);
            0
        }
        0x11 => {
            cop0.tag_lo = caches.dcache_index_load_data(vaddr, way);
            0
        }
        0x12 => {
            caches.dcache_index_store_tag(dcache_line, way, cop0.tag_lo);
            0
        }
        0x13 => {
            caches.dcache_index_store_data(vaddr, way, cop0.tag_lo);
            0
        }
        0x14 => {
            // DXWBIN: fall back to interpreter only if the way actually has dirty data to write back.
            let tag = &mut caches.dcache_tags[dcache_line][way];
            if tag.valid && tag.dirty {
                return 1;
            }
            tag.valid = false;
            tag.dirty = false;
            tag.locked = false;
            0
        }
        0x16 => {
            // DXIN: invalidate without writeback.
            let tag = &mut caches.dcache_tags[dcache_line][way];
            tag.valid = false;
            tag.dirty = false;
            tag.locked = false;
            0
        }
        0x18 | 0x1A | 0x1C => match cop0.translate(vaddr, AccessKind::Load) {
            Ok(Translation::Physical { phys, .. }) => {
                let writeback = w.rt() != 0x1A;
                let invalidate = w.rt() != 0x1C;
                let pfn = phys >> 12;
                if let Some(hit_way) =
                    caches.dcache_tags[dcache_line].iter().position(|t| t.valid && t.pfn == pfn)
                {
                    let tag = &mut caches.dcache_tags[dcache_line][hit_way];
                    if writeback && tag.dirty {
                        return 1;
                    }
                    if invalidate {
                        tag.valid = false;
                        tag.dirty = false;
                        tag.locked = false;
                    }
                    cop0.set_cache_hit(true);
                } else {
                    cop0.set_cache_hit(false);
                }
                0
            }
            Ok(Translation::Scratchpad { .. }) => {
                cop0.set_cache_hit(false);
                0
            }
            Err(_) => 1,
        },
        0x0E => 1,
        _ => 0,
    }
}

/// Zero-exit EE MMIO load helper for aligned physical EE I/O addresses
/// (`0x1000_0000..0x1200_2000`). Writes the loaded value into `gpr[rt]` (or
/// `fpu_f[rt]` / VU0 `vf[rt]`) and returns `1` only if `INT0`/`INT1`/`CPCOND0`
/// or the machine deadline changed, or [`JitContext::leaves_for_dma`], otherwise `0` to stay
/// inside compiled code.
unsafe extern "C" fn jit_io_load_helper<B: EeBus>(
    ctx_ptr: *mut JitContext,
    phys: u32,
    opc_and_rt: u32,
    now: u64,
) -> u32 {
    // SAFETY: `ctx_ptr` is uniquely borrowed for the synchronous duration of `EeJit::run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `B` is the bus of `EeJit::run_slice`, and only this helper uses it now.
    let bus = unsafe { ctx.bus::<B>() };
    // SAFETY: `ctx.gpr_ptr` points to `Ee::gpr` (`[Reg128; 32]`).
    let gprs = unsafe { core::slice::from_raw_parts_mut(ctx.gpr_ptr, 32) };
    let opc = (opc_and_rt & 0xFF) as u8;
    let rt = ((opc_and_rt >> 8) & 0x1F) as usize;

    // Ultra-fast path for side-effect-free 32-bit timer counter reads (e.g. T3_COUNT polling),
    // with exact O(1) idle-poll fast-forward bounded by both `next_tick` and `ctx.limit`.
    if matches!(opc, op::LW | op::LWU)
        && phys >= SCRATCHPAD_LEN
        && let Some((v, next_tick)) = bus.fast_read32_io(phys, now)
    {
        if rt != 0 {
            gprs[rt].set_lo_u64(if opc == op::LW {
                i64::from(v as i32) as u64
            } else {
                u64::from(v)
            });
        }
        if phys == ctx.poll_phys
            && v == ctx.poll_val
            && now.saturating_sub(ctx.poll_last_cycle) <= 1024
        {
            ctx.poll_streak = ctx.poll_streak.saturating_add(1);
        } else {
            ctx.poll_phys = phys;
            ctx.poll_val = v;
            ctx.poll_streak = 1;
        }
        ctx.poll_last_cycle = now;
        if ctx.poll_streak >= 6
            && ctx.exact_limit == 0
            && ctx.no_stop_pc != 0
            && next_tick > now + 64
            && ctx.limit > now + 64
        {
            let skip_to = next_tick.min(ctx.limit);
            if skip_to > now + 32 {
                ctx.stall_delta = skip_to - now;
                ctx.poll_streak = 0;
                return 2;
            }
        }
        return 0;
    }
    let mut mem = IoOrScratchpad::new(bus, phys, now);
    // Such an access changes nothing but the scratchpad, or VU0 with COP2's.
    let quiet = mem.as_is && !matches!(opc, op::LQC2 | op::SQC2);
    let before = if quiet { Default::default() } else { mem.bus.jit_signal_state() };
    let mut loaded_u32: Option<u32> = None;
    let cost = match opc {
        op::LB => {
            let (v, c) = mem.read8(phys, now);
            if rt != 0 {
                gprs[rt].set_lo_u64(i64::from(v as i8) as u64);
            }
            c
        }
        op::LBU => {
            let (v, c) = mem.read8(phys, now);
            if rt != 0 {
                gprs[rt].set_lo_u64(u64::from(v));
            }
            c
        }
        op::LH => {
            let (v, c) = mem.read16(phys, now);
            if rt != 0 {
                gprs[rt].set_lo_u64(i64::from(v as i16) as u64);
            }
            c
        }
        op::LHU => {
            let (v, c) = mem.read16(phys, now);
            if rt != 0 {
                gprs[rt].set_lo_u64(u64::from(v));
            }
            c
        }
        op::LW => {
            let (v, c) = mem.read32(phys, now);
            loaded_u32 = Some(v);
            if rt != 0 {
                gprs[rt].set_lo_u64(i64::from(v as i32) as u64);
            }
            c
        }
        op::LWU => {
            let (v, c) = mem.read32(phys, now);
            loaded_u32 = Some(v);
            if rt != 0 {
                gprs[rt].set_lo_u64(u64::from(v));
            }
            c
        }
        op::LD => {
            let (v, c) = mem.read64(phys, now);
            if rt != 0 {
                gprs[rt].set_lo_u64(v);
            }
            c
        }
        op::LQ => {
            let (v, c) = mem.read128(phys, now);
            if rt != 0 {
                gprs[rt] = Reg128::from_u128(v);
            }
            c
        }
        op::LWC1 => {
            let (v, c) = mem.read32(phys, now);
            // SAFETY: `ctx.ee_ptr` is valid for `run_slice`, and nothing else borrows `cop1`.
            let fpr = unsafe { &mut (*ctx.ee_ptr).cop1.fpr };
            fpr[rt] = v;
            c
        }
        op::LQC2 => {
            let (v, c) = mem.read128(phys, now);
            let words = [v as u32, (v >> 32) as u32, (v >> 64) as u32, (v >> 96) as u32];
            mem.bus.lqc2(rt as u8, words, now);
            c
        }
        _ => 0,
    };
    if quiet {
        ctx.poll_streak = 0;
        return u32::from(ctx.leaves_for_dma(bus, now));
    }
    ctx.scratchpad_ptr = scratchpad::direct_ptr(bus);
    // VIF0 can have started a program, or VU0 ended one.
    ctx.vu0_busy = bus.vu0_busy();
    let after = bus.jit_signal_state();
    let dma_wrote = bus.has_dirty_ram_pages();
    if after != before || ctx.leaves_for_dma(bus, now) {
        ctx.poll_streak = 0;
        return 1;
    }
    if let Some(v) = loaded_u32
        && !dma_wrote
        && is_pollable_ee_status_reg(phys)
    {
        if phys == ctx.poll_phys
            && v == ctx.poll_val
            && now.saturating_sub(ctx.poll_last_cycle) <= 512
        {
            ctx.poll_streak = ctx.poll_streak.saturating_add(1);
        } else {
            ctx.poll_phys = phys;
            ctx.poll_val = v;
            ctx.poll_streak = 1;
        }
        ctx.poll_last_cycle = now;
        if ctx.poll_streak >= 3
            && ctx.exact_limit == 0
            && ctx.no_stop_pc != 0
            && ctx.limit > now + 64
        {
            ctx.stall_delta = ctx.limit - now;
            ctx.poll_streak = 0;
            return 2;
        }
    } else {
        ctx.poll_streak = 0;
    }
    u32::from(cost != 0)
}

#[inline]
const fn is_pollable_ee_status_reg(phys: u32) -> bool {
    matches!(phys, 0x1000_E010 | 0x1000_F000 | 0x1000_F200..=0x1000_F260 | 0x1200_1000)
        || (phys >= 0x1000_8000 && phys <= 0x1000_D400 && (phys & 0xFF) == 0)
}

/// Zero-exit EE MMIO store helper for aligned physical EE I/O addresses
/// (`0x1000_0000..0x1200_2000`). Returns `1` only if `INT0`/`INT1`/`CPCOND0` changed, the
/// access has a cost, the machine's deadline moved and not [`JitContext::goes_on_to`], or
/// [`JitContext::leaves_for_dma`]. The caller has to load the pinned limit register again.
unsafe extern "C" fn jit_io_store_helper<B: EeBus>(
    ctx_ptr: *mut JitContext,
    phys: u32,
    opc_and_rt: u32,
    now: u64,
) -> u32 {
    // SAFETY: `ctx_ptr` is uniquely borrowed for the synchronous duration of `EeJit::run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `B` is the bus of `EeJit::run_slice`, and only this helper uses it now.
    let bus = unsafe { ctx.bus::<B>() };
    // SAFETY: `ctx.gpr_ptr` points to `Ee::gpr` (`[Reg128; 32]`).
    let gprs = unsafe { core::slice::from_raw_parts(ctx.gpr_ptr, 32) };
    let opc = (opc_and_rt & 0xFF) as u8;
    let rt = ((opc_and_rt >> 8) & 0x1F) as usize;
    ctx.poll_streak = 0;

    let mut mem = IoOrScratchpad::new(bus, phys, now);
    // Such an access changes nothing but the scratchpad, or VU0 with COP2's.
    let quiet = mem.as_is && !matches!(opc, op::LQC2 | op::SQC2);
    let before = if quiet { Default::default() } else { mem.bus.jit_signal_state() };
    let cost = match opc {
        op::SB => mem.write8(phys, gprs[rt].lo_u64() as u8, now),
        op::SH => mem.write16(phys, gprs[rt].lo_u64() as u16, now),
        op::SW => mem.write32(phys, gprs[rt].lo_u64() as u32, now),
        op::SD => mem.write64(phys, gprs[rt].lo_u64(), now),
        op::SQ => mem.write128(phys, gprs[rt].as_u128(), now),
        op::SWC1 => {
            // SAFETY: `ctx.ee_ptr` is valid for `run_slice`, and nothing else borrows `cop1`.
            let fpr = unsafe { &(*ctx.ee_ptr).cop1.fpr };
            mem.write32(phys, fpr[rt], now)
        }
        op::SQC2 => {
            let words = mem.bus.sqc2(rt as u8, now);
            let val = u128::from(words[0])
                | (u128::from(words[1]) << 32)
                | (u128::from(words[2]) << 64)
                | (u128::from(words[3]) << 96);
            mem.write128(phys, val, now)
        }
        _ => 0,
    };
    if quiet {
        return u32::from(ctx.leaves_for_dma(bus, now));
    }
    ctx.scratchpad_ptr = scratchpad::direct_ptr(bus);
    // VIF0 can have started a program, or VU0 ended one.
    ctx.vu0_busy = bus.vu0_busy();
    let after = bus.jit_signal_state();
    let goes_on = after.0 == before.0
        && cost == 0
        && (after.1 == before.1 || ctx.goes_on_to(after.1, now))
        && !ctx.leaves_for_dma(bus, now);
    u32::from(!goes_on)
}

/// Goes to `lbl_cold` unless the address in `EAX` is aligned and in main RAM, with one
/// test, and leaves the physical address in `EAX`. Kernel code (`cur_pc` in `kseg0`, which
/// only runs in kernel mode) reaches RAM through `kseg0` as well as through user addresses.
fn emit_ram_address(a: &mut Asm, cur_pc: u32, align_mask: u32, kuseg_ram: bool, lbl_cold: Label) {
    const OUTSIDE: u32 = !(RAM_LEN as u32 - 1);
    const KSEG0: u32 = 0x8000_0000;
    if cur_pc >= KSEG0 {
        if !kuseg_ram {
            a.test_rr32(Reg::Rax, Reg::Rax);
            a.jcc(Cc::Ns, lbl_cold);
        }
        a.test_ri32(Reg::Rax, (OUTSIDE & !KSEG0) | align_mask);
        a.jcc(Cc::Ne, lbl_cold);
        a.and_ri32(Reg::Rax, RAM_LEN as u32 - 1);
    } else if kuseg_ram {
        a.test_ri32(Reg::Rax, OUTSIDE | align_mask);
        a.jcc(Cc::Ne, lbl_cold);
    } else {
        a.jmp(lbl_cold);
    }
}

/// Where an access of a [`Group`] goes: a register with the start of the memory, an index and a
/// displacement. For the scratchpad the index is EAX, and the label is for when DMA uses it.
struct GroupAddress {
    base: Reg,
    at: (Reg, i32),
    lbl_io: Option<Label>,
}

/// Emits what the access at `cycles_before` needs of its [`Group`], if it is in one: the tests
/// at the first access and at the first store. Changes EAX, ECX, EDX and ESI.
fn emit_group_address(
    a: &mut Asm,
    w: Word,
    in_delay_slot: bool,
    cycles_before: i32,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
) -> Option<GroupAddress> {
    let g = guards.group(cycles_before)?;
    let in_ram = g.region != bases::SCRATCHPAD;
    let at = cycles_before as u32;
    let first = g.all.trailing_zeros() == at;
    let first_store = in_ram && g.stores.trailing_zeros() == at;
    if in_delay_slot && (first || first_store) {
        // The way out does not keep the branch.
        return None;
    }
    let index = ra.ensure_loaded(a, g.base).unwrap_or_else(|| {
        a.mov_rm32(Reg::Rax, Reg::Rbx, gpr_lo(g.base));
        Reg::Rax
    });
    // A KSEG0 address becomes an offset by a wrap of 32 bits. Another one does by a
    // displacement, when the whole register is an address.
    let wraps = g.region == bases::KSEG0;
    let offset = |a: &mut Asm, dst: Reg, simm: i32| {
        if wraps {
            a.lea_mem32(dst, index, simm.wrapping_add(i32::MIN));
        } else {
            a.lea_mem(dst, index, simm - g.region.start as i32);
        }
    };
    if first || first_store {
        let label = a.new_label();
        let dirty_mask = ra.current_dirty_mask();
        let fpr_dirty_mask = guards.fpr.current_dirty_mask();
        guards.refused.push(RefusedStub { label, cycles_before, dirty_mask, fpr_dirty_mask });
        if first {
            if g.region.flag != 0 {
                a.test_mi8(Reg::Rbp, OFF_FAST_RAM_FLAGS, g.region.flag);
                a.jcc(Cc::E, label);
            }
            // Rounded down, both ends are a multiple of the largest access when the base is.
            let (low, high) = (g.low & !(g.align as i32), g.high & !(g.align as i32));
            offset(a, Reg::Rdx, high);
            if low != high {
                offset(a, Reg::Rcx, low);
                a.or_rr64(Reg::Rdx, Reg::Rcx);
            }
            let len = if in_ram { RAM_LEN as i32 } else { SCRATCHPAD_LEN as i32 };
            a.test_ri64(Reg::Rdx, !(len - 1) | g.align as i32);
            a.jcc(Cc::Ne, label);
            if g.region == bases::ACCELERATED {
                // PS2 BIOS leaves 0x3000_0000..0x300F_FFFF unmapped (V = 0); reject < 1 MiB.
                let low_reg = if low == high { Reg::Rdx } else { Reg::Rcx };
                a.cmp_ri32(low_reg, 0x0010_0000);
                a.jcc(Cc::B, label);
            }
        }
        if first_store {
            offset(a, Reg::Rcx, g.store_low);
            a.shr_ri32(Reg::Rcx, 12);
            if g.store_low == g.store_high {
                a.cmp_mi8_sib(Reg::Rbp, Reg::Rcx, 0, OFF_CODE_PAGES, 0);
            } else {
                // The stores span less than a page, so this one and the next hold them all.
                a.cmp_mi16_sib(Reg::Rbp, Reg::Rcx, 0, OFF_CODE_PAGES, 0);
            }
            a.jcc(Cc::Ne, label);
        }
    }
    if !in_ram {
        offset(a, Reg::Rax, w.simm());
        let lbl_io = a.new_label();
        a.mov_rm64(Reg::Rsi, Reg::Rbp, OFF_SCRATCHPAD_PTR);
        a.test_rr64(Reg::Rsi, Reg::Rsi);
        a.jcc(Cc::E, lbl_io);
        return Some(GroupAddress { base: Reg::Rsi, at: (Reg::Rax, 0), lbl_io: Some(lbl_io) });
    }
    if wraps || w.op() == op::SQC2 {
        offset(a, Reg::Rax, w.simm());
        return Some(GroupAddress { base: Reg::R12, at: (Reg::Rax, 0), lbl_io: None });
    }
    let at = (index, w.simm() - g.region.start as i32);
    Some(GroupAddress { base: Reg::R12, at, lbl_io: None })
}

/// Leaves the way through the I/O helper for a scratchpad access while DMA uses it.
#[allow(clippy::too_many_arguments)]
fn push_group_io(
    a: &mut Asm,
    w: Word,
    label: Label,
    pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: i32,
    is_store: bool,
    (dirty_mask, reload_mask): (u8, u8),
    (fpr_dirty_mask, fpr_reload_mask): (u8, u8),
    slow_stubs: &mut Vec<SlowStub>,
    cold_mem_stubs: &mut Vec<ColdMemStub>,
) {
    let [lbl_done, lbl_io_exit] = [(); 2].map(|()| a.new_label());
    a.bind(lbl_done);
    slow_stubs.push(SlowStub {
        label: lbl_io_exit,
        pc,
        next_pc,
        next_pc_from_br_target: in_delay_slot,
        in_delay_slot,
        cycles_before,
        is_smc: false,
        post_io_exit: true,
        stall_limit_exit: false,
        dirty_mask: 0,
        fpr_dirty_mask: 0,
    });
    cold_mem_stubs.push(ColdMemStub {
        align_mask: 0,
        label,
        lbl_ram: label,
        lbl_done,
        lbl_slow: label,
        lbl_io_exit,
        smc_check: None,
        opc: w.op(),
        rt: w.rt(),
        cycles_before,
        is_store,
        only_io: true,
        dirty_mask,
        reload_mask,
        fpr_dirty_mask,
        fpr_reload_mask,
    });
}

/// Leaves the block when the FPU, or else VU0, is off.
#[allow(clippy::too_many_arguments)]
fn emit_cop_enabled(
    a: &mut Asm,
    fpu: bool,
    pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: i32,
    ra: &EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
) {
    let (checked, flag) = if fpu {
        (&mut guards.cu1_checked, OFF_CU1_ENABLED)
    } else {
        (&mut guards.cu2_checked, OFF_CU2_ENABLED)
    };
    if core::mem::replace(checked, true) {
        return;
    }
    let label = a.new_label();
    a.test_mi8(Reg::Rbp, flag, 1);
    a.jcc(Cc::E, label);
    slow_stubs.push(SlowStub {
        label,
        pc,
        next_pc,
        next_pc_from_br_target: in_delay_slot,
        in_delay_slot,
        cycles_before,
        is_smc: false,
        post_io_exit: false,
        stall_limit_exit: false,
        dirty_mask: ra.current_dirty_mask(),
        fpr_dirty_mask: guards.fpr.current_dirty_mask(),
    });
}

/// Emits the function that sorts an address in EAX that is neither in the scratchpad nor taken
/// by [`emit_ram_address`]. It leaves the offset in EAX and flags for
/// [`emit_cold_addr_dispatch`], and changes EDX.
fn emit_address_stub(a: &mut Asm) {
    let [lbl_ram, lbl_io, lbl_slow] = [(); 3].map(|()| a.new_label());

    // Uncached 0x2000_0000..0x2200_0000
    let chk_ucab = a.new_label();
    a.mov_rr32(Reg::Rdx, Reg::Rax);
    a.add_ri32(Reg::Rdx, -(0x2000_0000u32 as i32));
    a.cmp_ri32(Reg::Rdx, RAM_LEN as i32);
    a.jcc(Cc::Ae, chk_ucab);
    a.test_mi8(Reg::Rbp, OFF_FAST_RAM_FLAGS, FAST_UNCACHED_RAM);
    a.jcc(Cc::E, lbl_slow);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.jmp(lbl_ram);

    // Uncached Accelerated 0x3010_0000..0x3200_0000 (31 MiB; first 1 MiB is unmapped in BIOS)
    a.bind(chk_ucab);
    let chk_io = a.new_label();
    a.mov_rr32(Reg::Rdx, Reg::Rax);
    a.add_ri32(Reg::Rdx, -(0x3010_0000u32 as i32));
    a.cmp_ri32(Reg::Rdx, (RAM_LEN - 0x0010_0000) as i32);
    a.jcc(Cc::Ae, chk_io);
    a.test_mi8(Reg::Rbp, OFF_FAST_RAM_FLAGS, FAST_UCAB_RAM);
    a.jcc(Cc::E, lbl_slow);
    a.add_ri32(Reg::Rdx, 0x0010_0000);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.jmp(lbl_ram);

    // Identity-mapped EE I/O: 0x1000_0000..0x1200_2000
    a.bind(chk_io);
    let chk_kseg = a.new_label();
    a.mov_rr32(Reg::Rdx, Reg::Rax);
    a.add_ri32(Reg::Rdx, -(0x1000_0000u32 as i32));
    a.cmp_ri32(Reg::Rdx, 0x0200_2000i32);
    a.jcc(Cc::Ae, chk_kseg);
    a.test_mi8(Reg::Rbp, OFF_FAST_RAM_FLAGS, FAST_IO_DIRECT);
    a.jcc(Cc::Ne, lbl_io);
    a.jmp(lbl_slow);

    // KSEG0/KSEG1: (eax & 0xC000_0000) == 0x8000_0000 -> phys = eax & 0x1FFF_FFFF
    a.bind(chk_kseg);
    a.mov_rr32(Reg::Rdx, Reg::Rax);
    a.and_ri32(Reg::Rdx, 0xC000_0000);
    a.cmp_ri32(Reg::Rdx, 0x8000_0000u32 as i32);
    a.jcc(Cc::Ne, lbl_slow);
    a.test_mi8(Reg::Rbp, OFF_FAST_RAM_FLAGS, FAST_KSEG_RAM);
    a.jcc(Cc::E, lbl_slow);
    a.and_ri32(Reg::Rax, 0x1FFF_FFFF);
    let chk_kseg_io = a.new_label();
    a.cmp_ri32(Reg::Rax, RAM_LEN as i32);
    a.jcc(Cc::Ae, chk_kseg_io);
    a.jmp(lbl_ram);

    a.bind(chk_kseg_io);
    a.mov_rr32(Reg::Rdx, Reg::Rax);
    a.add_ri32(Reg::Rdx, -(0x1000_0000u32 as i32));
    a.cmp_ri32(Reg::Rdx, 0x0200_2000i32);
    a.jcc(Cc::B, lbl_io);
    a.jmp(lbl_slow);

    for (label, kind) in [(lbl_ram, 0), (lbl_io, 1), (lbl_slow, -1)] {
        a.bind(label);
        a.mov_ri32(Reg::Rdx, kind as u32);
        a.cmp_ri32(Reg::Rdx, 1);
        a.ret();
    }
}

/// Emits the jumps for what the address in EAX is, which is then an offset. Changes EDX.
fn emit_cold_addr_dispatch(
    a: &mut Asm,
    lbl_ram: Label,
    lbl_spr: Label,
    lbl_io: Label,
    lbl_slow: Label,
) {
    // Games use the scratchpad so much that its test is worth the bytes in each block.
    let lbl_other = a.new_label();
    a.mov_rr32(Reg::Rdx, Reg::Rax);
    a.add_ri32(Reg::Rdx, -(0x7000_0000u32 as i32));
    a.cmp_ri32(Reg::Rdx, SCRATCHPAD_LEN as i32);
    a.jcc(Cc::Ae, lbl_other);
    a.test_mi8(Reg::Rbp, OFF_FAST_RAM_FLAGS, FAST_SCRATCHPAD);
    a.jcc(Cc::E, lbl_slow);
    a.mov_rr32(Reg::Rax, Reg::Rdx);
    a.jmp(lbl_spr);

    a.bind(lbl_other);
    a.call_mem(Reg::Rbp, OFF_ADDRESS_STUB);
    a.jcc(Cc::B, lbl_ram);
    a.jcc(Cc::S, lbl_slow);
    a.jmp(lbl_io);
}

/// Where the context has the exit for `reason` at the program address in EDI.
const fn exit_at_rdi(reason: u32) -> i32 {
    OFF_EXITS_AT_RDI + 8 * reason as i32
}

/// Leaves compiled code at `pc`.
fn emit_exit_at(a: &mut Asm, pc: u32, reason: u32) {
    a.mov_ri32(Reg::Rdi, pc);
    a.jmp_mem(Reg::Rbp, exit_at_rdi(reason));
}

#[allow(clippy::too_many_arguments)]
fn emit_read_from_base(
    a: &mut Asm,
    opc: u8,
    rt: usize,
    cycles_before: i32,
    base: Reg,
    (index, disp): (Reg, i32),
    ra: &EeRegAlloc,
    fpr_alloc: &EeFprAlloc,
    dirty_mask: u8,
    reload_mask: u8,
    fpr_dirty_mask: u8,
    fpr_reload_mask: u8,
) {
    match opc {
        op::LB => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, Reg::Rcx);
                a.movsx_rm8_64_sib(dst, base, index, 0, disp);
                if ra.reg_of(rt).is_none() {
                    a.mov_mr64(Reg::Rbx, gpr_lo(rt), dst);
                }
            }
        }
        op::LBU => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, Reg::Rcx);
                a.movzx_rm8_sib(dst, base, index, 0, disp);
                if ra.reg_of(rt).is_none() {
                    a.mov_mr64(Reg::Rbx, gpr_lo(rt), dst);
                }
            }
        }
        op::LH => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, Reg::Rcx);
                a.movsx_rm16_64_sib(dst, base, index, 0, disp);
                if ra.reg_of(rt).is_none() {
                    a.mov_mr64(Reg::Rbx, gpr_lo(rt), dst);
                }
            }
        }
        op::LHU => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, Reg::Rcx);
                a.movzx_rm16_sib(dst, base, index, 0, disp);
                if ra.reg_of(rt).is_none() {
                    a.mov_mr64(Reg::Rbx, gpr_lo(rt), dst);
                }
            }
        }
        op::LW => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, Reg::Rcx);
                a.movsxd_rm_sib(dst, base, index, 0, disp);
                if ra.reg_of(rt).is_none() {
                    a.mov_mr64(Reg::Rbx, gpr_lo(rt), dst);
                }
            }
        }
        op::LWU => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, Reg::Rcx);
                a.mov_rm32_sib(dst, base, index, 0, disp);
                if ra.reg_of(rt).is_none() {
                    a.mov_mr64(Reg::Rbx, gpr_lo(rt), dst);
                }
            }
        }
        op::LD => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, Reg::Rcx);
                a.mov_rm64_sib(dst, base, index, 0, disp);
                if ra.reg_of(rt).is_none() {
                    a.mov_mr64(Reg::Rbx, gpr_lo(rt), dst);
                }
            }
        }
        op::LQ => {
            if rt != 0 {
                a.movdqu_xm_sib(Xmm::Xmm0, base, index, 0, disp);
                a.movdqu_mx(Reg::Rbx, gpr_lo(rt), Xmm::Xmm0);
            }
        }
        op::LWL => {
            if rt != 0 {
                // Little-endian LWL: shift = 24 - 8*(addr & 3); merged = (mem << shift) | (old & mask)
                a.mov_rr32(Reg::Rcx, Reg::Rax);
                a.and_ri32(Reg::Rcx, 3);
                a.xor_ri32(Reg::Rcx, 3);
                a.shl_ri32(Reg::Rcx, 3);
                a.and_ri32(Reg::Rax, !3);
                a.mov_rm32_sib(Reg::Rdx, base, Reg::Rax, 0, 0);
                a.shl_cl32(Reg::Rdx);
                a.mov_ri32(Reg::R8, u32::MAX);
                a.shl_cl32(Reg::R8);
                a.not_r64(Reg::R8);
                a.mov_rm32(Reg::R9, Reg::Rbx, gpr_lo(rt));
                a.and_rr64(Reg::R9, Reg::R8);
                a.or_rr32(Reg::Rdx, Reg::R9);
                a.movsxd(Reg::Rdx, Reg::Rdx);
                a.mov_mr64(Reg::Rbx, gpr_lo(rt), Reg::Rdx);
            }
        }
        op::LWR => {
            if rt != 0 {
                // Little-endian LWR: byte == 0 sign-extends all 32 bits; byte 1..=3 merges
                // into low 32 bits and preserves upper 32 bits of GPR[rt].
                let lbl_partial = a.new_label();
                let lbl_lwr_done = a.new_label();
                a.mov_rr32(Reg::Rcx, Reg::Rax);
                a.and_ri32(Reg::Rcx, 3);
                a.and_ri32(Reg::Rax, !3);
                a.mov_rm32_sib(Reg::Rdx, base, Reg::Rax, 0, 0);
                a.test_rr32(Reg::Rcx, Reg::Rcx);
                a.jcc(Cc::Ne, lbl_partial);
                a.movsxd(Reg::Rdx, Reg::Rdx);
                a.mov_mr64(Reg::Rbx, gpr_lo(rt), Reg::Rdx);
                a.jmp(lbl_lwr_done);
                a.bind(lbl_partial);
                a.shl_ri32(Reg::Rcx, 3);
                a.shr_cl32(Reg::Rdx);
                a.mov_ri32(Reg::R8, u32::MAX);
                a.shr_cl32(Reg::R8);
                a.not_r64(Reg::R8);
                a.mov_rm32(Reg::R9, Reg::Rbx, gpr_lo(rt));
                a.and_rr64(Reg::R9, Reg::R8);
                a.or_rr32(Reg::Rdx, Reg::R9);
                a.mov_mr32(Reg::Rbx, gpr_lo(rt), Reg::Rdx);
                a.bind(lbl_lwr_done);
            }
        }
        op::LDL => {
            if rt != 0 {
                // Little-endian LDL: shift = 56 - 8*(addr & 7); merged = (mem << shift) | (old & mask)
                a.mov_rr32(Reg::Rcx, Reg::Rax);
                a.and_ri32(Reg::Rcx, 7);
                a.xor_ri32(Reg::Rcx, 7);
                a.shl_ri32(Reg::Rcx, 3);
                a.and_ri32(Reg::Rax, !7);
                a.mov_rm64_sib(Reg::Rdx, base, Reg::Rax, 0, 0);
                a.shl_cl64(Reg::Rdx);
                a.mov_ri64(Reg::R8, u64::MAX);
                a.shl_cl64(Reg::R8);
                a.not_r64(Reg::R8);
                a.mov_rm64(Reg::R9, Reg::Rbx, gpr_lo(rt));
                a.and_rr64(Reg::R9, Reg::R8);
                a.or_rr64(Reg::Rdx, Reg::R9);
                a.mov_mr64(Reg::Rbx, gpr_lo(rt), Reg::Rdx);
            }
        }
        op::LDR => {
            if rt != 0 {
                // Little-endian LDR: shift = 8*(addr & 7); merged = (old & keep) | (mem >> shift)
                a.mov_rr32(Reg::Rcx, Reg::Rax);
                a.and_ri32(Reg::Rcx, 7);
                a.shl_ri32(Reg::Rcx, 3);
                a.and_ri32(Reg::Rax, !7);
                a.mov_rm64_sib(Reg::Rdx, base, Reg::Rax, 0, 0);
                a.shr_cl64(Reg::Rdx);
                a.mov_ri64(Reg::R8, u64::MAX);
                a.shr_cl64(Reg::R8);
                a.not_r64(Reg::R8);
                a.mov_rm64(Reg::R9, Reg::Rbx, gpr_lo(rt));
                a.and_rr64(Reg::R9, Reg::R8);
                a.or_rr64(Reg::Rdx, Reg::R9);
                a.mov_mr64(Reg::Rbx, gpr_lo(rt), Reg::Rdx);
            }
        }
        op::LWC1 => {
            if let Some(x) = fpr_alloc.reg_of(rt) {
                a.movss_xm_sib(x, base, index, 0, disp);
            } else {
                a.mov_rm32_sib(Reg::Rcx, base, index, 0, disp);
                a.mov_mr32(Reg::Rbx, fpr(rt), Reg::Rcx);
            }
        }
        op::LQC2 => {
            a.movdqu_xm_sib(Xmm::Xmm0, base, index, 0, disp);
            let lbl_helper = a.new_label();
            let lbl_lqc2_done = a.new_label();
            a.test_mi8(Reg::Rbp, OFF_VU0_BUSY, VU0_RUNS);
            a.jcc(Cc::Ne, lbl_helper);
            if rt != 0 {
                a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_VF_PTR);
                a.movdqu_mx(Reg::Rdx, (rt as i32) * 16, Xmm::Xmm0);
            }
            a.jmp(lbl_lqc2_done);
            a.bind(lbl_helper);
            ra.emit_flush_mask(a, dirty_mask & CALLER_SAVED_SLOT_MASK);
            fpr_alloc.emit_flush_mask(a, fpr_dirty_mask);
            a.movdqu_mx(Reg::Rbp, OFF_TMP_QWORD, Xmm::Xmm0);
            a.mov_rr64(ABI_ARG0, Reg::Rbp);
            a.mov_ri32(ABI_ARG1, rt as u32);
            a.lea_mem(ABI_ARG2, Reg::R13, cycles_before);
            a.call_mem(Reg::Rbp, OFF_LQC2_HELPER);
            a.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
            ra.emit_reload_mask(a, reload_mask & CALLER_SAVED_SLOT_MASK);
            fpr_alloc.emit_reload_mask(a, fpr_reload_mask);
            a.bind(lbl_lqc2_done);
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_write_to_base(
    a: &mut Asm,
    opc: u8,
    rt: usize,
    cycles_before: i32,
    base: Reg,
    (index, disp): (Reg, i32),
    ra: &EeRegAlloc,
    fpr_alloc: &EeFprAlloc,
    dirty_mask: u8,
    reload_mask: u8,
    fpr_dirty_mask: u8,
    fpr_reload_mask: u8,
) {
    match opc {
        op::SB => {
            if let Some(h) = ra.reg_of(rt) {
                a.mov_mr8_sib(base, index, 0, disp, h);
            } else {
                if rt == 0 {
                    a.xor_rr32(Reg::Rcx, Reg::Rcx);
                } else {
                    a.mov_rm32(Reg::Rcx, Reg::Rbx, gpr_lo(rt));
                }
                a.mov_mr8_sib(base, index, 0, disp, Reg::Rcx);
            }
        }
        op::SH => {
            if let Some(h) = ra.reg_of(rt) {
                a.mov_mr16_sib(base, index, 0, disp, h);
            } else {
                if rt == 0 {
                    a.xor_rr32(Reg::Rcx, Reg::Rcx);
                } else {
                    a.mov_rm32(Reg::Rcx, Reg::Rbx, gpr_lo(rt));
                }
                a.mov_mr16_sib(base, index, 0, disp, Reg::Rcx);
            }
        }
        op::SW => {
            if let Some(h) = ra.reg_of(rt) {
                a.mov_mr32_sib(base, index, 0, disp, h);
            } else {
                if rt == 0 {
                    a.xor_rr32(Reg::Rcx, Reg::Rcx);
                } else {
                    a.mov_rm32(Reg::Rcx, Reg::Rbx, gpr_lo(rt));
                }
                a.mov_mr32_sib(base, index, 0, disp, Reg::Rcx);
            }
        }
        op::SD => {
            if let Some(h) = ra.reg_of(rt) {
                a.mov_mr64_sib(base, index, 0, disp, h);
            } else {
                if rt == 0 {
                    a.xor_rr32(Reg::Rcx, Reg::Rcx);
                } else {
                    a.mov_rm64(Reg::Rcx, Reg::Rbx, gpr_lo(rt));
                }
                a.mov_mr64_sib(base, index, 0, disp, Reg::Rcx);
            }
        }
        op::SQ => {
            a.movdqu_xm(Xmm::Xmm0, Reg::Rbx, gpr_lo(rt));
            a.movdqu_mx_sib(base, index, 0, disp, Xmm::Xmm0);
        }
        op::SWL => {
            // Little-endian SWL: shift = 24 - 8*(addr & 3); merged = (mem & keep) | (src >> shift)
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.and_ri32(Reg::Rcx, 3);
            a.xor_ri32(Reg::Rcx, 3);
            a.shl_ri32(Reg::Rcx, 3);
            a.and_ri32(Reg::Rax, !3);
            a.mov_rm32(Reg::Rdx, Reg::Rbx, gpr_lo(rt));
            a.shr_cl32(Reg::Rdx);
            a.mov_ri32(Reg::R8, u32::MAX);
            a.shr_cl32(Reg::R8);
            a.not_r64(Reg::R8);
            a.mov_rm32_sib(Reg::R9, base, Reg::Rax, 0, 0);
            a.and_rr64(Reg::R9, Reg::R8);
            a.or_rr32(Reg::R9, Reg::Rdx);
            a.mov_mr32_sib(base, Reg::Rax, 0, 0, Reg::R9);
        }
        op::SWR => {
            // Little-endian SWR: shift = 8*(addr & 3); merged = (mem & keep) | (src << shift)
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.and_ri32(Reg::Rcx, 3);
            a.shl_ri32(Reg::Rcx, 3);
            a.and_ri32(Reg::Rax, !3);
            a.mov_rm32(Reg::Rdx, Reg::Rbx, gpr_lo(rt));
            a.shl_cl32(Reg::Rdx);
            a.mov_ri32(Reg::R8, u32::MAX);
            a.shl_cl32(Reg::R8);
            a.not_r64(Reg::R8);
            a.mov_rm32_sib(Reg::R9, base, Reg::Rax, 0, 0);
            a.and_rr64(Reg::R9, Reg::R8);
            a.or_rr32(Reg::R9, Reg::Rdx);
            a.mov_mr32_sib(base, Reg::Rax, 0, 0, Reg::R9);
        }
        op::SDL => {
            // Little-endian SDL: shift = 56 - 8*(addr & 7); merged = (mem & keep) | (src >> shift)
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.and_ri32(Reg::Rcx, 7);
            a.xor_ri32(Reg::Rcx, 7);
            a.shl_ri32(Reg::Rcx, 3);
            a.and_ri32(Reg::Rax, !7);
            a.mov_rm64(Reg::Rdx, Reg::Rbx, gpr_lo(rt));
            a.shr_cl64(Reg::Rdx);
            a.mov_ri64(Reg::R8, u64::MAX);
            a.shr_cl64(Reg::R8);
            a.not_r64(Reg::R8);
            a.mov_rm64_sib(Reg::R9, base, Reg::Rax, 0, 0);
            a.and_rr64(Reg::R9, Reg::R8);
            a.or_rr64(Reg::R9, Reg::Rdx);
            a.mov_mr64_sib(base, Reg::Rax, 0, 0, Reg::R9);
        }
        op::SDR => {
            // Little-endian SDR: shift = 8*(addr & 7); merged = (mem & keep) | (src << shift)
            a.mov_rr32(Reg::Rcx, Reg::Rax);
            a.and_ri32(Reg::Rcx, 7);
            a.shl_ri32(Reg::Rcx, 3);
            a.and_ri32(Reg::Rax, !7);
            a.mov_rm64(Reg::Rdx, Reg::Rbx, gpr_lo(rt));
            a.shl_cl64(Reg::Rdx);
            a.mov_ri64(Reg::R8, u64::MAX);
            a.shl_cl64(Reg::R8);
            a.not_r64(Reg::R8);
            a.mov_rm64_sib(Reg::R9, base, Reg::Rax, 0, 0);
            a.and_rr64(Reg::R9, Reg::R8);
            a.or_rr64(Reg::R9, Reg::Rdx);
            a.mov_mr64_sib(base, Reg::Rax, 0, 0, Reg::R9);
        }
        op::SWC1 => {
            if let Some(x) = fpr_alloc.reg_of(rt) {
                a.movss_mx_sib(base, index, 0, disp, x);
            } else {
                a.mov_rm32(Reg::Rcx, Reg::Rbx, fpr(rt));
                a.mov_mr32_sib(base, index, 0, disp, Reg::Rcx);
            }
        }
        op::SQC2 => {
            let lbl_helper = a.new_label();
            let lbl_sqc2_write = a.new_label();
            a.test_mi8(Reg::Rbp, OFF_VU0_BUSY, VU0_RUNS);
            a.jcc(Cc::Ne, lbl_helper);
            a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_VU0_VF_PTR);
            a.movdqu_xm(Xmm::Xmm0, Reg::Rdx, (rt as i32) * 16);
            a.jmp(lbl_sqc2_write);
            a.bind(lbl_helper);
            ra.emit_flush_mask(a, dirty_mask & CALLER_SAVED_SLOT_MASK);
            fpr_alloc.emit_flush_mask(a, fpr_dirty_mask);
            a.mov_mr32(Reg::Rbp, OFF_TMP_ADDR, Reg::Rax);
            a.mov_rr64(ABI_ARG0, Reg::Rbp);
            a.mov_ri32(ABI_ARG1, rt as u32);
            a.lea_mem(ABI_ARG2, Reg::R13, cycles_before);
            a.call_mem(Reg::Rbp, OFF_SQC2_HELPER);
            a.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
            ra.emit_reload_mask(a, reload_mask & CALLER_SAVED_SLOT_MASK);
            fpr_alloc.emit_reload_mask(a, fpr_reload_mask);
            a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_TMP_ADDR);
            a.movdqu_xm(Xmm::Xmm0, Reg::Rbp, OFF_TMP_QWORD);
            a.bind(lbl_sqc2_write);
            if base == Reg::R12 {
                a.movdqu_mx_sib(Reg::R12, Reg::Rax, 0, 0, Xmm::Xmm0);
            } else {
                a.mov_rm64(Reg::Rsi, Reg::Rbp, OFF_SCRATCHPAD_PTR);
                a.movdqu_mx_sib(Reg::Rsi, Reg::Rax, 0, 0, Xmm::Xmm0);
            }
        }
        _ => unreachable!(),
    }
}

/// Matched adjacent MIPS little-endian unaligned load/store pair (`LWL+LWR`,
/// `LDL+LDR`, `SWL+SWR`, `SDL+SDR`, in either order) fusable into a single
/// native x86_64 unaligned `mov`/`movsxd`.
#[derive(Clone, Copy)]
struct UnalignedPair {
    is_store: bool,
    is_64: bool,
    rs: usize,
    rt: usize,
    low_imm: i32,
}

#[inline]
fn match_unaligned_pair(w0: Word, w1: Word) -> Option<UnalignedPair> {
    let (op0, op1) = (w0.op(), w1.op());
    let (is_store, is_64, low_word, high_word, span) = match (op0, op1) {
        (op::LWL, op::LWR) => (false, false, w1, w0, 3i32),
        (op::LWR, op::LWL) => (false, false, w0, w1, 3i32),
        (op::LDL, op::LDR) => (false, true, w1, w0, 7i32),
        (op::LDR, op::LDL) => (false, true, w0, w1, 7i32),
        (op::SWL, op::SWR) => (true, false, w1, w0, 3i32),
        (op::SWR, op::SWL) => (true, false, w0, w1, 3i32),
        (op::SDL, op::SDR) => (true, true, w1, w0, 7i32),
        (op::SDR, op::SDL) => (true, true, w0, w1, 7i32),
        _ => return None,
    };
    let rs = low_word.rs();
    let rt = low_word.rt();
    if high_word.rs() != rs || high_word.rt() != rt {
        return None;
    }
    if !is_store && (rt == 0 || rt == rs) {
        return None;
    }
    let low_imm = low_word.simm();
    let high_imm = high_word.simm();
    if high_imm != low_imm.wrapping_add(span) {
        return None;
    }
    Some(UnalignedPair { is_store, is_64, rs, rt, low_imm })
}

/// Out-of-line scratchpad/uncached-RAM handler for [`emit_fused_unaligned_pair`].
struct ColdUnalignedPairStub {
    label: Label,
    lbl_ram: Label,
    lbl_done: Label,
    lbl_slow: Label,
    pair: UnalignedPair,
    /// For loads: destination host register (committed after `lbl_done`).
    /// For stores: host register holding `pair.rt` at emit time, if allocated.
    reg: Option<Reg>,
}

/// Emits a single native x86_64 unaligned RAM/scratchpad load/store for a
/// matched `LWL+LWR` / `LDL+LDR` / `SWL+SWR` / `SDL+SDR` pair. Non-KUSEG RAM
/// (uncached `0x2000_0000`, UCAB `0x3000_0000`, KSEG0/KSEG1, TLB RAM) and
/// scratchpad (`0x7000_0000`) are handled out-of-line via `cold_unaligned_stubs`;
/// only 4 KiB RAM page crossings, non-RAM/non-SPR addresses, DMA-owned SPR, or
/// stores into executable code pages fall back to `lbl_slow`.
#[allow(clippy::too_many_arguments)]
fn emit_fused_unaligned_pair(
    a: &mut Asm,
    pair: UnalignedPair,
    cur_pc: u32,
    next_pc: u32,
    cycles_before: i32,
    ra: &mut EeRegAlloc,
    guards: &BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
    cold_unaligned_stubs: &mut Vec<ColdUnalignedPairStub>,
) {
    let h_rs = ra.ensure_loaded(a, pair.rs);
    if pair.is_store {
        let _ = ra.ensure_loaded(a, pair.rt);
    }
    let lbl_slow = a.new_label();
    let lbl_cold = a.new_label();
    let lbl_ram = a.new_label();
    let lbl_done = a.new_label();
    slow_stubs.push(SlowStub {
        label: lbl_slow,
        pc: cur_pc,
        next_pc,
        next_pc_from_br_target: false,
        in_delay_slot: false,
        cycles_before,
        is_smc: false,
        post_io_exit: false,
        stall_limit_exit: false,
        dirty_mask: ra.current_dirty_mask(),
        fpr_dirty_mask: guards.fpr.current_dirty_mask(),
    });

    if pair.rs == 0 {
        a.mov_ri32(Reg::Rax, pair.low_imm as u32);
    } else if let Some(h) = h_rs {
        a.lea_mem32(Reg::Rax, h, pair.low_imm);
    } else {
        a.mov_rm32(Reg::Rax, Reg::Rbx, gpr_lo(pair.rs));
        if pair.low_imm != 0 {
            a.add_ri32(Reg::Rax, pair.low_imm);
        }
    }
    emit_ram_address(a, cur_pc, 0, guards.kuseg_ram, lbl_cold);
    a.bind(lbl_ram);
    let max_in_page = if pair.is_64 { 0x1000i32 - 8 } else { 0x1000i32 - 4 };
    a.mov_rr32(Reg::Rcx, Reg::Rax);
    a.and_ri32(Reg::Rcx, 0x0FFF);
    a.cmp_ri32(Reg::Rcx, max_in_page);
    a.jcc(Cc::A, lbl_slow);

    if pair.is_store {
        let src_reg = ra.reg_of(pair.rt);
        a.mov_rr32(Reg::Rcx, Reg::Rax);
        a.shr_ri32(Reg::Rcx, 12);
        a.cmp_mi8_sib(Reg::Rbp, Reg::Rcx, 0, OFF_CODE_PAGES, 0);
        a.jcc(Cc::Ne, lbl_slow);
        if let Some(h) = src_reg {
            if pair.is_64 {
                a.mov_mr64_sib(Reg::R12, Reg::Rax, 0, 0, h);
            } else {
                a.mov_mr32_sib(Reg::R12, Reg::Rax, 0, 0, h);
            }
        } else {
            if pair.rt == 0 {
                a.xor_rr32(Reg::Rcx, Reg::Rcx);
            } else if pair.is_64 {
                a.mov_rm64(Reg::Rcx, Reg::Rbx, gpr_lo(pair.rt));
            } else {
                a.mov_rm32(Reg::Rcx, Reg::Rbx, gpr_lo(pair.rt));
            }
            if pair.is_64 {
                a.mov_mr64_sib(Reg::R12, Reg::Rax, 0, 0, Reg::Rcx);
            } else {
                a.mov_mr32_sib(Reg::R12, Reg::Rax, 0, 0, Reg::Rcx);
            }
        }
        a.bind(lbl_done);
        cold_unaligned_stubs.push(ColdUnalignedPairStub {
            label: lbl_cold,
            lbl_ram,
            lbl_done,
            lbl_slow,
            pair,
            reg: src_reg,
        });
    } else {
        let dst = ra.dest_reg_or(pair.rt, Reg::Rcx);
        if pair.is_64 {
            a.mov_rm64_sib(dst, Reg::R12, Reg::Rax, 0, 0);
        } else {
            a.movsxd_rm_sib(dst, Reg::R12, Reg::Rax, 0, 0);
        }
        a.bind(lbl_done);
        ra.commit_dest(a, pair.rt, dst);
        cold_unaligned_stubs.push(ColdUnalignedPairStub {
            label: lbl_cold,
            lbl_ram,
            lbl_done,
            lbl_slow,
            pair,
            reg: Some(dst),
        });
    }
}

fn emit_cold_unaligned_pair_stub(a: &mut Asm, stub: ColdUnalignedPairStub) {
    let lbl_spr = a.new_label();
    a.bind(stub.label);
    emit_cold_addr_dispatch(a, stub.lbl_ram, lbl_spr, stub.lbl_slow, stub.lbl_slow);

    a.bind(lbl_spr);
    a.mov_rm64(Reg::Rsi, Reg::Rbp, OFF_SCRATCHPAD_PTR);
    a.test_rr64(Reg::Rsi, Reg::Rsi);
    a.jcc(Cc::E, stub.lbl_slow);
    let max_spr = SCRATCHPAD_LEN as i32 - if stub.pair.is_64 { 8 } else { 4 };
    a.cmp_ri32(Reg::Rax, max_spr);
    a.jcc(Cc::A, stub.lbl_slow);
    if stub.pair.is_store {
        if let Some(h) = stub.reg {
            if stub.pair.is_64 {
                a.mov_mr64_sib(Reg::Rsi, Reg::Rax, 0, 0, h);
            } else {
                a.mov_mr32_sib(Reg::Rsi, Reg::Rax, 0, 0, h);
            }
        } else {
            if stub.pair.rt == 0 {
                a.xor_rr32(Reg::Rcx, Reg::Rcx);
            } else if stub.pair.is_64 {
                a.mov_rm64(Reg::Rcx, Reg::Rbx, gpr_lo(stub.pair.rt));
            } else {
                a.mov_rm32(Reg::Rcx, Reg::Rbx, gpr_lo(stub.pair.rt));
            }
            if stub.pair.is_64 {
                a.mov_mr64_sib(Reg::Rsi, Reg::Rax, 0, 0, Reg::Rcx);
            } else {
                a.mov_mr32_sib(Reg::Rsi, Reg::Rax, 0, 0, Reg::Rcx);
            }
        }
    } else if let Some(dst) = stub.reg {
        if stub.pair.is_64 {
            a.mov_rm64_sib(dst, Reg::Rsi, Reg::Rax, 0, 0);
        } else {
            a.movsxd_rm_sib(dst, Reg::Rsi, Reg::Rax, 0, 0);
        }
    }
    a.jmp(stub.lbl_done);
}

fn emit_cold_mem_stub(a: &mut Asm, stub: ColdMemStub, ra: &EeRegAlloc, fpr_alloc: &EeFprAlloc) {
    let lbl_spr = a.new_label();
    let is_unaligned = matches!(
        stub.opc,
        op::LWL | op::LWR | op::LDL | op::LDR | op::SWL | op::SWR | op::SDL | op::SDR
    );
    let lbl_io = if is_unaligned { stub.lbl_slow } else { a.new_label() };
    a.bind(stub.label);
    if !stub.only_io {
        if stub.align_mask != 0 {
            a.test_ri32(Reg::Rax, stub.align_mask);
            a.jcc(Cc::Ne, stub.lbl_slow);
        }
        emit_cold_addr_dispatch(a, stub.lbl_ram, lbl_spr, lbl_io, stub.lbl_slow);

        // The pointer is null while DMA uses the scratchpad.
        a.bind(lbl_spr);
        a.mov_rm64(Reg::Rsi, Reg::Rbp, OFF_SCRATCHPAD_PTR);
        a.test_rr64(Reg::Rsi, Reg::Rsi);
        a.jcc(Cc::E, lbl_io);
        if stub.is_store {
            emit_write_to_base(
                a,
                stub.opc,
                stub.rt,
                stub.cycles_before,
                Reg::Rsi,
                (Reg::Rax, 0),
                ra,
                fpr_alloc,
                stub.dirty_mask,
                stub.reload_mask,
                stub.fpr_dirty_mask,
                stub.fpr_reload_mask,
            );
        } else {
            emit_read_from_base(
                a,
                stub.opc,
                stub.rt,
                stub.cycles_before,
                Reg::Rsi,
                (Reg::Rax, 0),
                ra,
                fpr_alloc,
                stub.dirty_mask,
                stub.reload_mask,
                stub.fpr_dirty_mask,
                stub.fpr_reload_mask,
            );
        }
        a.jmp(stub.lbl_done);
    }

    if !is_unaligned {
        a.bind(lbl_io);
        ra.emit_flush_mask(a, stub.dirty_mask);
        fpr_alloc.emit_flush_mask(a, stub.fpr_dirty_mask);
        a.mov_rr64(ABI_ARG0, Reg::Rbp);
        a.mov_rr32(ABI_ARG1, Reg::Rax);
        a.mov_ri32(ABI_ARG2, u32::from(stub.opc) | ((stub.rt as u32) << 8));
        a.lea_mem(ABI_ARG3, Reg::R13, stub.cycles_before);
        a.call_mem(Reg::Rbp, if stub.is_store { OFF_IO_STORE_HELPER } else { OFF_IO_LOAD_HELPER });
        if stub.is_store {
            a.test_rr32(Reg::Rax, Reg::Rax);
            a.jcc(Cc::Ne, stub.lbl_io_exit);
            a.mov_rm64(Reg::R14, Reg::Rbp, OFF_LIMIT);
        } else {
            let lbl_io_rejoin = a.new_label();
            a.cmp_ri32(Reg::Rax, 1);
            a.jcc(Cc::E, stub.lbl_io_exit);
            a.cmp_ri32(Reg::Rax, 2);
            a.jcc(Cc::Ne, lbl_io_rejoin);
            a.mov_rm64(Reg::Rdx, Reg::Rbp, OFF_STALL_DELTA);
            a.add_rr64(Reg::R13, Reg::Rdx);
            a.bind(lbl_io_rejoin);
        }
        ra.emit_reload_mask(a, stub.reload_mask);
        fpr_alloc.emit_reload_mask(a, stub.fpr_reload_mask);
        a.jmp(stub.lbl_done);
    }

    // Cold L2 exact-word SMC check when a RAM store lands inside a 4 KiB page
    // that also holds compiled code (eliminates false invalidations on adjacent data).
    if let Some((lbl_smc_word_check, lbl_smc, lbl_do_write)) = stub.smc_check {
        a.bind(lbl_smc_word_check);
        a.mov_rr32(Reg::Rcx, Reg::Rax);
        if matches!(stub.opc, op::SD | op::SDL | op::SDR) {
            a.and_ri32(Reg::Rcx, !7);
        }
        a.shr_ri32(Reg::Rcx, 2);
        a.mov_rr32(Reg::Rdx, Reg::Rcx);
        a.shr_ri32(Reg::Rdx, 6);
        a.mov_rm64(Reg::Rsi, Reg::Rbp, OFF_CODE_WORD_BITMAP_PTR);
        a.mov_rm64_sib(Reg::Rdx, Reg::Rsi, Reg::Rdx, 3, 0);
        if matches!(stub.opc, op::SQ | op::SQC2) {
            a.shr_cl64(Reg::Rdx);
            a.test_ri32(Reg::Rdx, 0x0F);
            a.jcc(Cc::Ne, lbl_smc);
        } else if matches!(stub.opc, op::SD | op::SDL | op::SDR) {
            a.shr_cl64(Reg::Rdx);
            a.test_ri32(Reg::Rdx, 0x03);
            a.jcc(Cc::Ne, lbl_smc);
        } else {
            a.bt_rr64(Reg::Rdx, Reg::Rcx);
            a.jcc(Cc::B, lbl_smc);
        }
        a.jmp(lbl_do_write);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_load(
    a: &mut Asm,
    w: Word,
    cur_pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: i32,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
    cold_mem_stubs: &mut Vec<ColdMemStub>,
) {
    let rs = w.rs();
    let rt = w.rt();
    let opc = w.op();
    if guards.group(cycles_before).is_some() && (opc == op::LWC1 || opc == op::LQC2) {
        emit_cop_enabled(
            a,
            opc == op::LWC1,
            cur_pc,
            next_pc,
            in_delay_slot,
            cycles_before,
            ra,
            guards,
            slow_stubs,
        );
    }
    if let Some(at) = emit_group_address(a, w, in_delay_slot, cycles_before, ra, guards) {
        let (dirty, valid) = (ra.current_dirty_mask(), ra.valid_mask);
        let (fpr_dirty, fpr_valid) = (guards.fpr.current_dirty_mask(), guards.fpr.valid_mask);
        emit_read_from_base(
            a,
            opc,
            rt,
            cycles_before,
            at.base,
            at.at,
            ra,
            &guards.fpr,
            dirty,
            valid,
            fpr_dirty,
            fpr_valid,
        );
        if opc == op::LWC1 {
            guards.fpr.mark_written(rt);
        } else if !matches!(opc, op::LQ | op::LQC2) && rt != 0 {
            ra.mark_written(rt);
        }
        if let Some(label) = at.lbl_io {
            let masks = (dirty, ra.valid_mask);
            let fpr_masks = (fpr_dirty, guards.fpr.valid_mask);
            push_group_io(
                a,
                w,
                label,
                cur_pc,
                next_pc,
                in_delay_slot,
                cycles_before,
                false,
                masks,
                fpr_masks,
                slow_stubs,
                cold_mem_stubs,
            );
        }
        return;
    }
    let lbl_slow = a.new_label();
    let lbl_io_exit = a.new_label();
    let lbl_cold = a.new_label();
    let lbl_ram = a.new_label();
    let lbl_done = a.new_label();

    let h_rs = ra.ensure_loaded(a, rs);
    let dirty_before = ra.current_dirty_mask();
    let fpr_dirty_before = guards.fpr.current_dirty_mask();

    slow_stubs.push(SlowStub {
        label: lbl_slow,
        pc: cur_pc,
        next_pc,
        next_pc_from_br_target: in_delay_slot,
        in_delay_slot,
        cycles_before,
        is_smc: false,
        post_io_exit: false,
        stall_limit_exit: false,
        dirty_mask: dirty_before,
        fpr_dirty_mask: fpr_dirty_before,
    });
    slow_stubs.push(SlowStub {
        label: lbl_io_exit,
        pc: cur_pc,
        next_pc,
        next_pc_from_br_target: in_delay_slot,
        in_delay_slot,
        cycles_before,
        is_smc: false,
        post_io_exit: true,
        stall_limit_exit: false,
        dirty_mask: 0,
        fpr_dirty_mask: 0,
    });

    if opc == op::LWC1 && !guards.cu1_checked {
        a.test_mi8(Reg::Rbp, OFF_CU1_ENABLED, 1);
        a.jcc(Cc::E, lbl_slow);
        guards.cu1_checked = true;
    } else if opc == op::LQC2 && !guards.cu2_checked {
        a.test_mi8(Reg::Rbp, OFF_CU2_ENABLED, 1);
        a.jcc(Cc::E, lbl_slow);
        guards.cu2_checked = true;
    }

    let simm = w.simm();
    if rs == 0 {
        a.mov_ri32(Reg::Rax, simm as u32);
    } else if let Some(h) = h_rs {
        if simm != 0 {
            a.lea_mem32(Reg::Rax, h, simm);
        } else {
            a.mov_rr32(Reg::Rax, h);
        }
    } else {
        a.mov_rm32(Reg::Rax, Reg::Rbx, gpr_lo(rs));
        if simm != 0 {
            a.add_ri32(Reg::Rax, simm);
        }
    }
    if opc == op::LQ || opc == op::LQC2 {
        a.and_ri32(Reg::Rax, !0xF);
    }

    let align_mask = match opc {
        op::LB | op::LBU | op::LQ | op::LQC2 => 0,
        op::LH | op::LHU => 1,
        op::LW | op::LWU | op::LWC1 => 3,
        op::LD => 7,
        _ => 0,
    };
    emit_ram_address(a, cur_pc, align_mask, guards.kuseg_ram, lbl_cold);

    let valid_before = ra.valid_mask;
    let fpr_valid_before = guards.fpr.valid_mask;
    a.bind(lbl_ram);
    emit_read_from_base(
        a,
        opc,
        rt,
        cycles_before,
        Reg::R12,
        (Reg::Rax, 0),
        ra,
        &guards.fpr,
        dirty_before,
        valid_before,
        fpr_dirty_before,
        fpr_valid_before,
    );
    a.bind(lbl_done);
    if opc == op::LWC1 {
        guards.fpr.mark_written(rt);
    } else if matches!(opc, op::LB | op::LBU | op::LH | op::LHU | op::LW | op::LWU | op::LD)
        && rt != 0
    {
        ra.mark_written(rt);
    }
    cold_mem_stubs.push(ColdMemStub {
        align_mask,
        label: lbl_cold,
        lbl_ram,
        lbl_done,
        lbl_slow,
        lbl_io_exit,
        smc_check: None,
        opc,
        rt,
        cycles_before,
        is_store: false,
        only_io: false,
        dirty_mask: dirty_before,
        reload_mask: ra.valid_mask,
        fpr_dirty_mask: fpr_dirty_before,
        fpr_reload_mask: guards.fpr.valid_mask,
    });
}

#[allow(clippy::too_many_arguments)]
fn emit_store(
    a: &mut Asm,
    w: Word,
    cur_pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: i32,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
    cold_mem_stubs: &mut Vec<ColdMemStub>,
) {
    let rs = w.rs();
    let rt = w.rt();
    let opc = w.op();
    if guards.group(cycles_before).is_some() {
        if matches!(opc, op::SB | op::SH | op::SW | op::SD) {
            let _ = ra.ensure_loaded(a, rt);
        } else if opc == op::SWC1 {
            let _ = guards.fpr.ensure_loaded(a, rt);
        }
        if opc == op::SWC1 || opc == op::SQC2 {
            emit_cop_enabled(
                a,
                opc == op::SWC1,
                cur_pc,
                next_pc,
                in_delay_slot,
                cycles_before,
                ra,
                guards,
                slow_stubs,
            );
        }
    }
    if let Some(at) = emit_group_address(a, w, in_delay_slot, cycles_before, ra, guards) {
        let (dirty, valid) = (ra.current_dirty_mask(), ra.valid_mask);
        let (fpr_dirty, fpr_valid) = (guards.fpr.current_dirty_mask(), guards.fpr.valid_mask);
        emit_write_to_base(
            a,
            opc,
            rt,
            cycles_before,
            at.base,
            at.at,
            ra,
            &guards.fpr,
            dirty,
            valid,
            fpr_dirty,
            fpr_valid,
        );
        if let Some(label) = at.lbl_io {
            push_group_io(
                a,
                w,
                label,
                cur_pc,
                next_pc,
                in_delay_slot,
                cycles_before,
                true,
                (dirty, valid),
                (fpr_dirty, fpr_valid),
                slow_stubs,
                cold_mem_stubs,
            );
        }
        return;
    }
    let lbl_slow = a.new_label();
    let lbl_smc = a.new_label();
    let lbl_smc_word_check = a.new_label();
    let lbl_do_write = a.new_label();
    let lbl_io_exit = a.new_label();
    let lbl_cold = a.new_label();
    let lbl_ram = a.new_label();
    let lbl_done = a.new_label();

    let h_rs = ra.ensure_loaded(a, rs);
    if matches!(opc, op::SB | op::SH | op::SW | op::SD) {
        let _ = ra.ensure_loaded(a, rt);
    } else if opc == op::SWC1 {
        let _ = guards.fpr.ensure_loaded(a, rt);
    }
    let dirty_before = ra.current_dirty_mask();
    let valid_before = ra.valid_mask;
    let fpr_dirty_before = guards.fpr.current_dirty_mask();
    let fpr_valid_before = guards.fpr.valid_mask;

    slow_stubs.push(SlowStub {
        label: lbl_slow,
        pc: cur_pc,
        next_pc,
        next_pc_from_br_target: in_delay_slot,
        in_delay_slot,
        cycles_before,
        is_smc: false,
        post_io_exit: false,
        stall_limit_exit: false,
        dirty_mask: dirty_before,
        fpr_dirty_mask: fpr_dirty_before,
    });
    slow_stubs.push(SlowStub {
        label: lbl_smc,
        pc: cur_pc,
        next_pc,
        next_pc_from_br_target: in_delay_slot,
        in_delay_slot,
        cycles_before,
        is_smc: true,
        post_io_exit: false,
        stall_limit_exit: false,
        dirty_mask: dirty_before,
        fpr_dirty_mask: fpr_dirty_before,
    });
    slow_stubs.push(SlowStub {
        label: lbl_io_exit,
        pc: cur_pc,
        next_pc,
        next_pc_from_br_target: in_delay_slot,
        in_delay_slot,
        cycles_before,
        is_smc: false,
        post_io_exit: true,
        stall_limit_exit: false,
        dirty_mask: 0,
        fpr_dirty_mask: 0,
    });
    let align_mask = match opc {
        op::SB | op::SQ | op::SQC2 => 0,
        op::SH => 1,
        op::SW | op::SWC1 => 3,
        op::SD => 7,
        _ => 0,
    };
    cold_mem_stubs.push(ColdMemStub {
        align_mask,
        label: lbl_cold,
        lbl_ram,
        lbl_done,
        lbl_slow,
        lbl_io_exit,
        smc_check: Some((lbl_smc_word_check, lbl_smc, lbl_do_write)),
        opc,
        rt,
        cycles_before,
        is_store: true,
        only_io: false,
        dirty_mask: dirty_before,
        reload_mask: valid_before,
        fpr_dirty_mask: fpr_dirty_before,
        fpr_reload_mask: fpr_valid_before,
    });

    if opc == op::SWC1 && !guards.cu1_checked {
        a.test_mi8(Reg::Rbp, OFF_CU1_ENABLED, 1);
        a.jcc(Cc::E, lbl_slow);
        guards.cu1_checked = true;
    } else if opc == op::SQC2 && !guards.cu2_checked {
        a.test_mi8(Reg::Rbp, OFF_CU2_ENABLED, 1);
        a.jcc(Cc::E, lbl_slow);
        guards.cu2_checked = true;
    }

    let simm = w.simm();
    if rs == 0 {
        a.mov_ri32(Reg::Rax, simm as u32);
    } else if let Some(h) = h_rs {
        if simm != 0 {
            a.lea_mem32(Reg::Rax, h, simm);
        } else {
            a.mov_rr32(Reg::Rax, h);
        }
    } else {
        a.mov_rm32(Reg::Rax, Reg::Rbx, gpr_lo(rs));
        if simm != 0 {
            a.add_ri32(Reg::Rax, simm);
        }
    }
    if opc == op::SQ || opc == op::SQC2 {
        a.and_ri32(Reg::Rax, !0xF);
    }

    emit_ram_address(a, cur_pc, align_mask, guards.kuseg_ram, lbl_cold);

    // A page without compiled code needs no more than this; the words of one with code
    // are looked up in the cold part.
    a.bind(lbl_ram);
    a.mov_rr32(Reg::Rcx, Reg::Rax);
    a.shr_ri32(Reg::Rcx, 12);
    a.cmp_mi8_sib(Reg::Rbp, Reg::Rcx, 0, OFF_CODE_PAGES, 0);
    a.jcc(Cc::Ne, lbl_smc_word_check);
    a.bind(lbl_do_write);
    emit_write_to_base(
        a,
        opc,
        rt,
        cycles_before,
        Reg::R12,
        (Reg::Rax, 0),
        ra,
        &guards.fpr,
        dirty_before,
        valid_before,
        fpr_dirty_before,
        fpr_valid_before,
    );
    a.bind(lbl_done);
}

/// Emits a branch or jump together with its delay slot and chains directly into
/// the resolved target PC (with a tight direct jump back to `lbl_loop_top` for
/// self-loops when no debugger stop PC is active).
#[allow(clippy::too_many_arguments)]
fn emit_branch_and_delay(
    a: &mut Asm,
    br: Word,
    ds: Word,
    br_pc: u32,
    ds_pc: u32,
    cycles_before_br: i32,
    block_cycles: i32,
    br_not_taken_cycles: i32,
    start_pc: u32,
    lbl_loop_top: Label,
    poll_loop_cycles: Option<u32>,
    no_stop_pc: bool,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
    cold_mem_stubs: &mut Vec<ColdMemStub>,
    pending_links: &mut Vec<PendingLink>,
) {
    let fallthrough = br_pc.wrapping_add(8);
    let rel_target = ds_pc.wrapping_add((br.simm() as u32) << 2);
    let jump_target = (ds_pc & 0xF000_0000) | (br.target() << 2);

    // COP0 BC0* branches: check COP0 usable first.
    if br.op() == op::COP0 && !guards.cop0_checked {
        let lbl_slow = a.new_label();
        slow_stubs.push(SlowStub {
            label: lbl_slow,
            pc: br_pc,
            next_pc: ds_pc,
            next_pc_from_br_target: false,
            in_delay_slot: false,
            cycles_before: cycles_before_br,
            is_smc: false,
            post_io_exit: false,
            stall_limit_exit: false,
            dirty_mask: ra.current_dirty_mask(),
            fpr_dirty_mask: guards.fpr.current_dirty_mask(),
        });
        a.test_mi8(Reg::Rbp, OFF_COP0_USABLE, 1);
        a.jcc(Cc::E, lbl_slow);
        guards.cop0_checked = true;
    }

    // COP1 BC1* branches: check CU1 enabled first.
    if br.op() == op::COP1 && !guards.cu1_checked {
        let lbl_slow = a.new_label();
        slow_stubs.push(SlowStub {
            label: lbl_slow,
            pc: br_pc,
            next_pc: ds_pc,
            next_pc_from_br_target: false,
            in_delay_slot: false,
            cycles_before: cycles_before_br,
            is_smc: false,
            post_io_exit: false,
            stall_limit_exit: false,
            dirty_mask: ra.current_dirty_mask(),
            fpr_dirty_mask: guards.fpr.current_dirty_mask(),
        });
        a.test_mi8(Reg::Rbp, OFF_CU1_ENABLED, 1);
        a.jcc(Cc::E, lbl_slow);
        guards.cu1_checked = true;
    }

    // Determine whether this is a likely branch (nullifies delay slot when not taken).
    let is_likely = matches!(br.op(), op::BEQL | op::BNEL | op::BLEZL | op::BGTZL)
        || (br.op() == op::REGIMM
            && matches!(
                br.rt(),
                regimm::BLTZL | regimm::BGEZL | regimm::BLTZALL | regimm::BGEZALL
            ))
        || (br.op() == op::COP0 && matches!(br.rt() & 0x1F, 2 | 3))
        || (br.op() == op::COP1 && matches!(br.rt() & 0x1F, 2 | 3));

    // Evaluate branch target into `ctx.br_target` BEFORE running the delay slot.
    let lbl_not_taken_likely = a.new_label();
    let rs = br.rs();
    let rt = br.rt();
    let is_uncond_beq = matches!(br.op(), op::BEQ | op::BEQL) && rs == rt;
    let is_never_bne = br.op() == op::BNE && rs == rt;
    let links = br.op() == op::REGIMM
        && matches!(br.rt(), regimm::BLTZAL | regimm::BGEZAL | regimm::BLTZALL | regimm::BGEZALL);
    let is_cond_pair = !(matches!(br.op(), op::J | op::JAL | op::SPECIAL)
        || is_uncond_beq
        || is_likely
        || is_never_bne);
    // The condition is tested after a delay slot that cannot leave the block and that
    // writes nothing that the branch reads, so that no target has to be stored.
    let tests_late = is_cond_pair
        && !links
        && poll_loop_cycles.is_none()
        && plain_alu_dest(ds)
            .is_some_and(|d| d == 0 || br.op() == op::COP1 || (d != rs && d != rt));

    match br.op() {
        op::J => {
            if ds.0 != 0 {
                a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, jump_target);
            }
        }
        op::JAL => {
            ra.write_imm_sext32(a, 31, fallthrough as i32);
            if ds.0 != 0 {
                a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, jump_target);
            }
        }
        op::SPECIAL => {
            // JR / JALR
            ra.load_into_r32(a, Reg::Rax, rs);
            a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
            if br.funct() == special::JALR && br.rd() != 0 {
                ra.write_imm_sext32(a, br.rd(), fallthrough as i32);
            }
        }
        op::BEQ | op::BEQL | op::BNE | op::BNEL if is_uncond_beq || is_never_bne => {
            if ds.0 != 0 {
                let t = if is_uncond_beq { rel_target } else { fallthrough };
                a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, t);
            }
        }
        _ if tests_late => {}
        op::REGIMM if links => {
            ra.load_into_r64(a, Reg::Rax, rs);
            ra.write_imm_sext32(a, 31, fallthrough as i32);
            a.cmp_ri64(Reg::Rax, 0);
            let taken_cc = regimm_cc(br.rt());
            emit_cond_target(a, taken_cc, is_likely, rel_target, fallthrough, lbl_not_taken_likely);
        }
        _ => {
            let taken_cc = emit_condition(a, br, ra);
            emit_cond_target(a, taken_cc, is_likely, rel_target, fallthrough, lbl_not_taken_likely);
        }
    }

    let dirty_before_ds = ra.current_dirty_mask();
    let fpr_dirty_before_ds = guards.fpr.current_dirty_mask();

    let const_target = if matches!(br.op(), op::J | op::JAL) {
        Some(jump_target)
    } else if is_uncond_beq || is_likely {
        Some(rel_target)
    } else if is_never_bne {
        Some(fallthrough)
    } else {
        None
    };
    let can_self_loop = is_cond_pair && rel_target == start_pc;
    let can_likely_self_loop = is_likely && !is_uncond_beq && rel_target == start_pc;
    let mut emit_fast_tail = |a: &mut Asm, ra: &mut EeRegAlloc, fpr_alloc: &EeFprAlloc| {
        let dirty_after_ds = ra.current_dirty_mask();
        let fpr_dirty_after_ds = fpr_alloc.current_dirty_mask();
        a.add_ri64(Reg::R13, block_cycles);
        if !ra.is_self_loop {
            ra.emit_flush_mask(a, dirty_after_ds);
            fpr_alloc.emit_flush_mask(a, fpr_dirty_after_ds);
        }
        if let Some(target_pc) = const_target {
            if can_likely_self_loop && ra.is_self_loop {
                if !no_stop_pc {
                    let lbl_stop_chain = a.new_label();
                    a.test_mi8(Reg::Rbp, OFF_NO_STOP_PC, 1);
                    a.jcc(Cc::E, lbl_stop_chain);
                    a.cmp_rr64(Reg::R13, Reg::R14);
                    a.jcc(Cc::B, lbl_loop_top);
                    a.bind(lbl_stop_chain);
                } else {
                    a.cmp_rr64(Reg::R13, Reg::R14);
                    a.jcc(Cc::B, lbl_loop_top);
                    ra.emit_flush_mask(a, dirty_after_ds);
                    fpr_alloc.emit_flush_mask(a, fpr_dirty_after_ds);
                    emit_exit_at(a, start_pc, EXIT_LIMIT);
                    return;
                }
                ra.emit_flush_mask(a, dirty_after_ds);
                fpr_alloc.emit_flush_mask(a, fpr_dirty_after_ds);
            } else if ra.is_self_loop {
                ra.emit_flush_mask(a, dirty_after_ds);
                fpr_alloc.emit_flush_mask(a, fpr_dirty_after_ds);
            }
            emit_chain_dispatch_const(a, target_pc, no_stop_pc, pending_links);
            return;
        }
        if !tests_late {
            a.mov_rm32(Reg::Rdi, Reg::Rbp, OFF_BR_TARGET);
        }
        if let Some(iter_cycles) = poll_loop_cycles {
            // Idempotent RAM-polling loop: once iteration 1 takes the backward branch
            // to `rel_target` without faulting/MMIO/SMC, all subsequent iterations until
            // `limit` (next hardware event) are identical. Advance `R13` in exact multiples
            // of `iter_cycles` past `limit` and exit `EXIT_LIMIT`.
            let lbl_no_poll_ff = a.new_label();
            a.cmp_ri32(Reg::Rdi, rel_target as i32);
            a.jcc(Cc::Ne, lbl_no_poll_ff);
            if !no_stop_pc {
                a.test_mi8(Reg::Rbp, OFF_NO_STOP_PC, 1);
                a.jcc(Cc::E, lbl_no_poll_ff);
            }
            a.test_mi8(Reg::Rbp, OFF_EXACT_LIMIT, 1);
            a.jcc(Cc::Ne, lbl_no_poll_ff);
            a.cmp_rr64(Reg::R13, Reg::R14);
            a.jcc(Cc::Ae, lbl_no_poll_ff);

            if ra.is_self_loop {
                ra.emit_flush_mask(a, dirty_after_ds);
                fpr_alloc.emit_flush_mask(a, fpr_dirty_after_ds);
            }
            a.mov_rr64(Reg::Rax, Reg::R14);
            a.sub_rr64(Reg::Rax, Reg::R13);
            a.add_ri64(Reg::Rax, (iter_cycles - 1) as i32);
            a.xor_rr32(Reg::Rdx, Reg::Rdx);
            a.mov_ri32(Reg::Rcx, iter_cycles);
            a.div_r64(Reg::Rcx);
            a.imul_rr64(Reg::Rax, Reg::Rcx);
            a.add_rr64(Reg::R13, Reg::Rax);
            emit_exit_at(a, rel_target, EXIT_LIMIT);
            a.bind(lbl_no_poll_ff);
        }
        if can_self_loop {
            let lbl_not_self = a.new_label();
            let taken_cc = if tests_late {
                emit_condition(a, br, ra)
            } else {
                a.cmp_ri32(Reg::Rdi, start_pc as i32);
                Cc::E
            };
            a.jcc(invert_cc(taken_cc), lbl_not_self);
            if !no_stop_pc {
                let lbl_stop_chain = a.new_label();
                a.test_mi8(Reg::Rbp, OFF_NO_STOP_PC, 1);
                a.jcc(Cc::E, lbl_stop_chain);
                a.cmp_rr64(Reg::R13, Reg::R14);
                a.jcc(Cc::B, lbl_loop_top);
                a.bind(lbl_stop_chain);
            } else {
                a.cmp_rr64(Reg::R13, Reg::R14);
                a.jcc(Cc::B, lbl_loop_top);
            }
            if ra.is_self_loop {
                ra.emit_flush_mask(a, dirty_after_ds);
                fpr_alloc.emit_flush_mask(a, fpr_dirty_after_ds);
            }
            if no_stop_pc {
                emit_exit_at(a, start_pc, EXIT_LIMIT);
            } else {
                emit_chain_dispatch_const(a, start_pc, no_stop_pc, pending_links);
            }
            a.bind(lbl_not_self);
            if ra.is_self_loop {
                ra.emit_flush_mask(a, dirty_after_ds);
                fpr_alloc.emit_flush_mask(a, fpr_dirty_after_ds);
            }
            emit_chain_dispatch_const(a, fallthrough, no_stop_pc, pending_links);
        } else if is_cond_pair {
            if ra.is_self_loop {
                ra.emit_flush_mask(a, dirty_after_ds);
                fpr_alloc.emit_flush_mask(a, fpr_dirty_after_ds);
            }
            if tests_late {
                let lbl_taken = a.new_label();
                let taken_cc = emit_condition(a, br, ra);
                a.jcc(taken_cc, lbl_taken);
                emit_chain_dispatch_const(a, fallthrough, no_stop_pc, pending_links);
                a.bind(lbl_taken);
                emit_chain_dispatch_const(a, rel_target, no_stop_pc, pending_links);
            } else {
                emit_chain_dispatch_pair(a, rel_target, fallthrough, no_stop_pc, pending_links);
            }
        } else {
            if ra.is_self_loop {
                ra.emit_flush_mask(a, dirty_after_ds);
                fpr_alloc.emit_flush_mask(a, fpr_dirty_after_ds);
            }
            emit_chain_dispatch(a, no_stop_pc);
        }
    };

    // Execute delay slot instruction if inlineable (and not itself a branch).
    if ds.0 == 0 {
        emit_fast_tail(a, ra, &guards.fpr);
    } else if !is_branch_or_jump(ds) && can_inline_non_branch(ds) {
        // If the delay slot faults/MMIOs/SMCs, the cold stub reads `ctx.br_target`
        // into `ctx.next_pc`, sets `ctx.in_delay_slot = 1`, and advances cycles by
        // `cycles_before_br + 1` (the branch itself already executed!).
        emit_inline_insn(
            a,
            ds,
            ds_pc,
            0,
            true,
            cycles_before_br + 1,
            ra,
            guards,
            slow_stubs,
            cold_mem_stubs,
        );
        emit_fast_tail(a, ra, &guards.fpr);
    } else {
        // Non-inlineable delay slot (e.g. COP0/COP2/SYSCALL/branch-in-delay-slot):
        // branch has completed (`cycles_before_br + 1`), hand delay slot to interpreter.
        ra.emit_flush_mask(a, dirty_before_ds);
        guards.fpr.emit_flush_mask(a, fpr_dirty_before_ds);
        a.add_ri64(Reg::R13, cycles_before_br + 1);
        a.mov_mi32(Reg::Rbp, OFF_PC, ds_pc);
        a.mov_rm32(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
        a.mov_mr32(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
        a.mov_mi8(Reg::Rbp, OFF_IN_DELAY_SLOT, 1);
        a.mov_mi32(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP_STEP);
        a.jmp_mem(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    }

    if is_likely {
        // Likely branch NOT taken: delay slot is nullified, jump to `fallthrough`.
        a.bind(lbl_not_taken_likely);
        ra.emit_flush_mask(a, dirty_before_ds);
        guards.fpr.emit_flush_mask(a, fpr_dirty_before_ds);
        a.add_ri64(Reg::R13, br_not_taken_cycles);
        emit_chain_dispatch_const(a, fallthrough, no_stop_pc, pending_links);
    }
}

/// The register that an instruction writes which only computes and cannot fault.
fn plain_alu_dest(w: Word) -> Option<usize> {
    match w.op() {
        op::ADDIU | op::DADDIU | op::SLTI | op::SLTIU | op::ANDI | op::ORI | op::XORI | op::LUI => {
            Some(w.rt())
        }
        op::SPECIAL
            if matches!(
                w.funct(),
                special::SLL
                    | special::SRL
                    | special::SRA
                    | special::SLLV
                    | special::SRLV
                    | special::SRAV
                    | special::ADDU
                    | special::SUBU
                    | special::DADDU
                    | special::DSUBU
                    | special::AND
                    | special::OR
                    | special::XOR
                    | special::NOR
                    | special::SLT
                    | special::SLTU
                    | special::MOVZ
                    | special::MOVN
            ) =>
        {
            Some(w.rd())
        }
        _ => None,
    }
}

fn regimm_cc(sub: usize) -> Cc {
    if matches!(sub, regimm::BLTZ | regimm::BLTZL | regimm::BLTZAL | regimm::BLTZALL) {
        Cc::L
    } else {
        Cc::Ge
    }
}

/// Compares what a conditional branch without a link reads, and returns the condition under
/// which it is taken.
fn emit_condition(a: &mut Asm, br: Word, ra: &mut EeRegAlloc) -> Cc {
    let (rs, rt) = (br.rs(), br.rt());
    match br.op() {
        op::BEQ | op::BEQL | op::BNE | op::BNEL => {
            if rs == 0 || rt == 0 {
                let r = rs | rt;
                if let Some(h) = ra.ensure_loaded(a, r) {
                    a.test_rr64(h, h);
                } else {
                    a.cmp_mi64(Reg::Rbx, gpr_lo(r), 0);
                }
            } else {
                let h_rs = ra.ensure_loaded(a, rs);
                let h_rt = ra.ensure_loaded(a, rt);
                let h_rs = h_rs.unwrap_or_else(|| {
                    a.mov_rm64(Reg::Rax, Reg::Rbx, gpr_lo(rs));
                    Reg::Rax
                });
                if let Some(h) = h_rt {
                    a.cmp_rr64(h_rs, h);
                } else {
                    a.cmp_rm64(h_rs, Reg::Rbx, gpr_lo(rt));
                }
            }
            if matches!(br.op(), op::BEQ | op::BEQL) { Cc::E } else { Cc::Ne }
        }
        op::BLEZ | op::BLEZL | op::BGTZ | op::BGTZL | op::REGIMM => {
            if let Some(h) = ra.ensure_loaded(a, rs) {
                a.cmp_ri64(h, 0);
            } else {
                a.cmp_mi64(Reg::Rbx, gpr_lo(rs), 0);
            }
            match br.op() {
                op::REGIMM => regimm_cc(rt),
                op::BLEZ | op::BLEZL => Cc::Le,
                _ => Cc::G,
            }
        }
        op::COP0 => {
            a.test_mi8(Reg::Rbp, OFF_CPCOND0, 1);
            if rt & 1 == 0 { Cc::E } else { Cc::Ne }
        }
        op::COP1 => {
            a.test_mi8(Reg::Rbx, OFF_FCR31 + 2, (ps2_ee::cop1::FCR31_COND >> 16) as u8);
            if rt & 1 == 0 { Cc::E } else { Cc::Ne }
        }
        _ => unreachable!("not a conditional branch"),
    }
}

fn emit_cond_target(
    a: &mut Asm,
    taken_cc: Cc,
    is_likely: bool,
    rel_target: u32,
    fallthrough: u32,
    lbl_not_taken_likely: Label,
) {
    if is_likely {
        let inv = invert_cc(taken_cc);
        a.jcc(inv, lbl_not_taken_likely);
        a.mov_mi32(Reg::Rbp, OFF_BR_TARGET, rel_target);
    } else {
        a.mov_ri32(Reg::Rax, fallthrough);
        a.mov_ri32(Reg::Rdx, rel_target);
        a.cmovcc32(taken_cc, Reg::Rax, Reg::Rdx);
        a.mov_mr32(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
    }
}

#[inline]
const fn invert_cc(cc: Cc) -> Cc {
    match cc {
        Cc::O => Cc::No,
        Cc::No => Cc::O,
        Cc::B => Cc::Ae,
        Cc::Ae => Cc::B,
        Cc::E => Cc::Ne,
        Cc::Ne => Cc::E,
        Cc::Be => Cc::A,
        Cc::A => Cc::Be,
        Cc::S => Cc::Ns,
        Cc::Ns => Cc::S,
        Cc::P => Cc::Np,
        Cc::Np => Cc::P,
        Cc::L => Cc::Ge,
        Cc::Ge => Cc::L,
        Cc::Le => Cc::G,
        Cc::G => Cc::Le,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_types::bus::{Cost, Device, Vu0Regs};
    use ps2_types::cop2::Cop2Outcome;

    /// 32 MB of RAM with marked memory behind it. Compiled code reaches RAM by a pointer, so a
    /// store past its end changes the marks, and nothing else would tell.
    struct Ram(Vec<u8>);

    impl Ram {
        const BEHIND: usize = 4096;
        const MARK: u8 = 0xA5;

        fn new() -> Self {
            let mut bytes = vec![0; RAM_LEN];
            bytes.resize(RAM_LEN + Self::BEHIND, Self::MARK);
            Self(bytes)
        }
    }

    impl core::ops::Deref for Ram {
        type Target = [u8];
        fn deref(&self) -> &[u8] {
            &self.0[..RAM_LEN]
        }
    }

    impl core::ops::DerefMut for Ram {
        fn deref_mut(&mut self) -> &mut [u8] {
            &mut self.0[..RAM_LEN]
        }
    }

    impl Drop for Ram {
        fn drop(&mut self) {
            let stand = self.0[RAM_LEN..].iter().all(|&b| b == Self::MARK);
            assert!(stand || std::thread::panicking(), "a store went past the end of RAM");
        }
    }

    struct TestBus {
        ram: Ram,
        scratchpad: Vec<u8>,
    }

    impl TestBus {
        fn new() -> Self {
            Self { ram: Ram::new(), scratchpad: vec![0u8; SCRATCHPAD_LEN as usize] }
        }

        fn write_words(&mut self, addr: u32, words: &[u32]) {
            let mut off = (addr as usize) & (RAM_LEN - 1);
            for &w in words {
                self.ram[off..off + 4].copy_from_slice(&w.to_le_bytes());
                off += 4;
            }
        }
    }

    impl Device for TestBus {
        fn read8(&mut self, offset: u32, _now: Cycle) -> (u8, Cost) {
            let off = offset as usize;
            (self.ram.get(off).copied().unwrap_or(0), 0)
        }
        fn read16(&mut self, offset: u32, _now: Cycle) -> (u16, Cost) {
            let off = offset as usize;
            let b = self.ram.get(off..off + 2).unwrap_or(&[0; 2]);
            (u16::from_le_bytes([b[0], b[1]]), 0)
        }
        fn read32(&mut self, offset: u32, _now: Cycle) -> (u32, Cost) {
            let off = offset as usize;
            let b = self.ram.get(off..off + 4).unwrap_or(&[0; 4]);
            (u32::from_le_bytes([b[0], b[1], b[2], b[3]]), 0)
        }
        fn read64(&mut self, offset: u32, _now: Cycle) -> (u64, Cost) {
            let off = offset as usize;
            let b = self.ram.get(off..off + 8).unwrap_or(&[0; 8]);
            (u64::from_le_bytes(b.try_into().unwrap()), 0)
        }
        fn read128(&mut self, offset: u32, _now: Cycle) -> (u128, Cost) {
            let off = offset as usize;
            let b = self.ram.get(off..off + 16).unwrap_or(&[0; 16]);
            (u128::from_le_bytes(b.try_into().unwrap()), 0)
        }
        fn write8(&mut self, offset: u32, value: u8, _now: Cycle) -> Cost {
            let off = offset as usize;
            if let Some(slot) = self.ram.get_mut(off) {
                *slot = value;
            }
            0
        }
        fn write16(&mut self, offset: u32, value: u16, _now: Cycle) -> Cost {
            let off = offset as usize;
            if let Some(slot) = self.ram.get_mut(off..off + 2) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
            0
        }
        fn write32(&mut self, offset: u32, value: u32, _now: Cycle) -> Cost {
            let off = offset as usize;
            if let Some(slot) = self.ram.get_mut(off..off + 4) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
            0
        }
        fn write64(&mut self, offset: u32, value: u64, _now: Cycle) -> Cost {
            let off = offset as usize;
            if let Some(slot) = self.ram.get_mut(off..off + 8) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
            0
        }
        fn write128(&mut self, offset: u32, value: u128, _now: Cycle) -> Cost {
            let off = offset as usize;
            if let Some(slot) = self.ram.get_mut(off..off + 16) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
            0
        }
    }

    impl EeBus for TestBus {
        fn scratchpad(&mut self, _now: Cycle) -> &mut [u8] {
            &mut self.scratchpad
        }
        fn exec_cop2(&mut self, _word: u32, _rt: [u32; 4], _now: Cycle) -> Cop2Outcome {
            Cop2Outcome::Completed
        }
        fn lqc2(&mut self, _ft: u8, _value: [u32; 4], _now: Cycle) {}
        fn sqc2(&mut self, _ft: u8, _now: Cycle) -> [u32; 4] {
            [0; 4]
        }
        fn fast_ram(&self) -> Option<&[u8]> {
            Some(&self.ram)
        }
        fn fast_ram_mut(&mut self) -> Option<&mut [u8]> {
            Some(&mut self.ram)
        }
    }

    fn run_lockstep(words: &[u32], start_pc: u32, cycles: Cycle) {
        let mut bus_interp = TestBus::new();
        let mut bus_jit = TestBus::new();
        bus_interp.write_words(start_pc, words);
        bus_jit.write_words(start_pc, words);

        let mut ee_interp = Ee::new();
        ee_interp.pc = start_pc;
        ee_interp.next_pc = start_pc + 4;
        let mut ee_jit = ee_interp.clone();

        let mut jit = EeJit::new().expect("EeJit initializes on x86_64 Linux");
        let end_i = ee_interp.run_slice(cycles, u32::MAX, u32::MAX, &mut bus_interp, |_, _| cycles);
        let end_j =
            jit.run_slice(&mut ee_jit, cycles, u32::MAX, u32::MAX, &mut bus_jit, |_, _| cycles);

        assert_eq!(end_j, end_i, "cycle mismatch");
        assert_eq!(ee_jit.pc, ee_interp.pc, "pc mismatch");
        assert_eq!(ee_jit.next_pc, ee_interp.next_pc, "next_pc mismatch");
        assert_eq!(ee_jit.in_delay_slot, ee_interp.in_delay_slot, "delay slot mismatch");
        assert_eq!(ee_jit.gpr, ee_interp.gpr, "GPR mismatch");
        assert_eq!(ee_jit.hi, ee_interp.hi, "HI mismatch");
        assert_eq!(ee_jit.lo, ee_interp.lo, "LO mismatch");
        assert_eq!(ee_jit.hi1, ee_interp.hi1, "HI1 mismatch");
        assert_eq!(ee_jit.lo1, ee_interp.lo1, "LO1 mismatch");
        assert_eq!(ee_jit.sa, ee_interp.sa, "SA mismatch");
        assert_eq!(ee_jit.cop0.timer.count, ee_interp.cop0.timer.count, "COP0.Count mismatch");
        assert_eq!(ee_jit.cop0.random, ee_interp.cop0.random, "COP0.Random mismatch");
        assert_eq!(ee_jit.cop1, ee_interp.cop1, "COP1 mismatch");
        assert!(*bus_jit.ram == *bus_interp.ram, "RAM mismatch");
        assert!(jit.stats().blocks_compiled > 0, "expected compiled blocks");
    }

    #[test]
    fn jit_matches_interpreter_bit_for_bit_on_cop1_fpu_and_mmi() {
        // Test COP1 (MTC1, CVT.S.W, ADD.S, MUL.S, MULA.S, MADD.S, NEG.S, ABS.S,
        // C.LT.S, BC1T, CVT.W.S, MFC1, CFC1, CTC1) + DIV/DIVU/MADD/PCPYLD/PEXTLW/PSUBW.
        let program = [
            0x2401_0007, // addiu $1, $0, 7
            0x2402_FFFD, // addiu $2, $0, -3
            0x4481_0800, // mtc1  $1, $f1
            0x4482_1000, // mtc1  $2, $f2
            0x4680_0860, // cvt.s.w $f1, $f1   (7.0)
            0x4680_10A0, // cvt.s.w $f2, $f2   (-3.0)
            0x4602_08C0, // add.s $f3, $f1, $f2 (4.0)
            0x4602_091A, // mula.s $f1, $f2     (acc = -21.0)
            0x4603_091C, // madd.s $f4, $f1, $f3 (-21 + 28 = 7.0)
            0x4600_2147, // neg.s $f5, $f4      (-7.0)
            0x4600_2985, // abs.s $f6, $f5      (7.0)
            0x4606_2834, // c.lt.s $f5, $f6     (true -> C=1)
            0x4501_0002, // bc1t  +2            (taken)
            0x2403_0001, // addiu $3, $0, 1     (delay slot)
            0x2403_0099, // addiu $3, $0, 0x99  (skipped)
            0x4600_31E4, // cvt.w.s $f7, $f6    (7)
            0x4404_3800, // mfc1  $4, $f7
            0x4445_F800, // cfc1  $5, $31
            0x0022_001A, // div   $1, $2
            0x7022_3000, // madd  $6, $1, $2
            0x7022_3BA9, // pcpyud $7, $1, $2
            0x7022_4389, // pcpyld $8, $1, $2
            0x7022_4C88, // pextlw $9, $1, $2
            0x7022_5048, // psubw  $10, $1, $2
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];
        // Enable CU1 (bit 29) in COP0.Status before running lockstep.
        let mut bus_interp = TestBus::new();
        let mut bus_jit = TestBus::new();
        bus_interp.write_words(0x0010_0000, &program);
        bus_jit.write_words(0x0010_0000, &program);
        let mut ee_interp = Ee::new();
        ee_interp.pc = 0x0010_0000;
        ee_interp.next_pc = 0x0010_0004;
        ee_interp.cop0.status |= status::CU1;
        let mut ee_jit = ee_interp.clone();
        let mut jit = EeJit::new().expect("EeJit initializes");
        let end_i = ee_interp.run_slice(201, u32::MAX, u32::MAX, &mut bus_interp, |_, _| 201);
        let end_j = jit.run_slice(&mut ee_jit, 201, u32::MAX, u32::MAX, &mut bus_jit, |_, _| 201);
        assert_eq!(end_j, end_i);
        assert_eq!(ee_jit.gpr, ee_interp.gpr);
        assert_eq!(ee_jit.hi, ee_interp.hi);
        assert_eq!(ee_jit.lo, ee_interp.lo);
        assert_eq!(ee_jit.cop1, ee_interp.cop1);
        assert_eq!(
            jit.stats().interp_steps,
            0,
            "all COP1/MMI ops should run in JIT without exiting"
        );
    }

    #[test]
    fn jit_matches_interpreter_bit_for_bit_on_alu_loops_loads_stores_and_lq_sq() {
        // Loop summing squares into RAM, testing ADDIU, MULT, MFLO, SW, LW, LQ, SQ, BNE, J, and idle skip.
        let program = [
            0x2401_000A, // addiu $1, $0, 10        (loop count)
            0x2402_0000, // addiu $2, $0, 0         (sum)
            0x3C03_0020, // lui   $3, 0x0020        (base = 0x0020_0000)
            // loop (pc + 12):
            0x0021_2018, // mult  $4, $1, $1        (3-op R5900 MULT -> $4 = i*i)
            0x0044_1021, // addu  $2, $2, $4        (sum += i*i)
            0xAC62_0000, // sw    $2, 0($3)         (store sum to RAM)
            0x8C65_0000, // lw    $5, 0($3)         (reload into $5)
            0x2463_0004, // addiu $3, $3, 4         (ptr += 4)
            0x2421_FFFF, // addiu $1, $1, -1        (i--)
            0x1420_FFF9, // bne   $1, $0, loop      (branch back -7)
            0x0000_0000, // nop
            // 128-bit LQ / SQ round-trip at 0x0020_0000 -> 0x0020_0100:
            0x3C06_0020, // lui   $6, 0x0020
            0x78C7_0000, // lq    $7, 0($6)
            0x7CC7_0100, // sq    $7, 0x100($6)
            // Idle loop:
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];
        run_lockstep(&program, 0x0010_0000, 500);
    }

    #[test]
    fn jit_matches_interpreter_bit_for_bit_on_countdown_fast_forward_loop() {
        // Matches real game countdown delay loops (`pref; addiu $2, +0x40; addiu $3, -1;
        // nop; nop; bgtz $3, self; nop`), both completing inside a slice and crossing a slice.
        let program = [
            0x3C02_0010, // lui   $2, 0x0010
            0x2403_003C, // addiu $3, $0, 60
            // loop (0x0010_0008):
            0xCC40_0000, // pref  0, 0($2)
            0x2442_0040, // addiu $2, $2, 0x40
            0x2463_FFFF, // addiu $3, $3, -1
            0x0000_0000, // nop
            0x0000_0000, // nop
            0x1C60_FFFA, // bgtz  $3, loop (-6)
            0x0000_0000, // nop
            // Also test a bne countdown loop with 64-bit daddiu pointer step:
            0x2404_0014, // addiu $4, $0, 20
            0x64A5_0008, // daddiu $5, $5, 8
            0x2484_FFFF, // addiu $4, $4, -1
            0x1480_FFFD, // bne   $4, $0, -3
            0x0000_0000, // nop
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];
        run_lockstep(&program, 0x0010_0000, 1000);
        // Also verify mid-loop slice cutoff matches bit-for-bit!
        run_lockstep(&program, 0x0010_0000, 150);
    }

    #[test]
    fn jit_detects_and_invalidates_self_modifying_code() {
        // Patch the instruction at `target` from `addiu $2, $0, 1` to `addiu $2, $0, 42`
        // after running it once, then jump back and run it again.
        let program = [
            0x3C01_0010, // lui   $1, 0x0010        ($1 = 0x0010_0000)
            0x2403_0002, // addiu $3, $0, 2         (2 iterations)
            // iter (0x0010_0008):
            0x2402_0001, // addiu $2, $0, 1         <-- patched to `addiu $2, $0, 42`
            0x3C04_2402, // lui   $4, 0x2402
            0x3484_002A, // ori   $4, $4, 0x002A    ($4 = 0x2402_002A)
            0xAC24_0008, // sw    $4, 8($1)         (SMC write to 0x0010_0008!)
            0x2463_FFFF, // addiu $3, $3, -1
            0x1460_FFFA, // bne   $3, $0, iter
            0x0000_0000, // nop
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];
        run_lockstep(&program, 0x0010_0000, 200);
    }

    #[test]
    fn jit_matches_interpreter_on_mtsab_mtsah_extended_mmi_and_cache_ops() {
        // Exercises zero-exit MTSAB, MTSAH, QFSRV, PCGTW, PEXTLH, PREVH, PSRAW,
        // and CACHE DXLTG / DXWBIN / DHWBIN with 0 interpreter exits.
        let program = [
            0x3C01_1234,                // lui   $1, 0x1234
            0x3421_5678,                // ori   $1, $1, 0x5678
            0x3C02_9ABC,                // lui   $2, 0x9ABC
            0x3442_DEF0,                // ori   $2, $2, 0xDEF0
            0x7022_1C88,                // pextlw $3, $1, $2
            0x7041_2488,                // pextlw $4, $2, $1
            0x0420_0005 | (0x18 << 16), // mtsab $1, 5
            0x7064_2EC9,                // qfsrv $5, $3, $4 (MMI1 sa=0x1B)
            0x0440_0003 | (0x19 << 16), // mtsah $2, 3
            0x7064_36C9,                // qfsrv $6, $3, $4
            0x7064_3888,                // pcgtw $7, $3, $4 (MMI0 sa=0x02? Wait: sa=0x02 is PCGTW!)
            0x7064_4588,                // pextlh $8, $3, $4 (MMI0 sa=0x16)
            0x7003_4EE8,                // prevh $9, $3 (MMI2 sa=0x1B)
            0x7003_513E,                // psraw $10, $3, 4 (MMI fn=0x3E)
            0x3C0B_0010,                // lui   $11, 0x0010 (0x0010_0000)
            0xBD70_0000,                // cache 0x10 (DXLTG), 0($11)
            0xBD74_0000,                // cache 0x14 (DXWBIN), 0($11)
            0xBD78_0000,                // cache 0x18 (DHWBIN), 0($11)
            0x1000_FFFF,                // beq   $0, $0, -1
            0x0000_0000,                // nop
        ];
        let mut bus_interp = TestBus::new();
        let mut bus_jit = TestBus::new();
        bus_interp.write_words(0x0010_0000, &program);
        bus_jit.write_words(0x0010_0000, &program);
        let mut ee_interp = Ee::new();
        ee_interp.pc = 0x0010_0000;
        ee_interp.next_pc = 0x0010_0004;
        let mut ee_jit = ee_interp.clone();
        let mut jit = EeJit::new().expect("EeJit initializes");
        let end_i = ee_interp.run_slice(200, u32::MAX, u32::MAX, &mut bus_interp, |_, _| 200);
        let end_j = jit.run_slice(&mut ee_jit, 200, u32::MAX, u32::MAX, &mut bus_jit, |_, _| 200);
        assert_eq!(end_j, end_i);
        assert_eq!(ee_jit.gpr, ee_interp.gpr);
        assert_eq!(ee_jit.sa, ee_interp.sa);
        assert_eq!(ee_jit.cop0.tag_lo, ee_interp.cop0.tag_lo);
        assert_eq!(ee_jit.cop0.status, ee_interp.cop0.status);
        assert_eq!(jit.stats().interp_steps, 0, "MTSAB/MTSAH/MMI/CACHE must not exit JIT");
    }

    #[test]
    fn jit_fast_forwards_idempotent_ram_poll_loop() {
        // Pure RAM-polling loop waiting for a flag at 0x0020_0000 to become non-zero.
        let program = [
            0x3C01_0020, // lui   $1, 0x0020
            0x8C22_0000, // lw    $2, 0($1)
            0x1040_FFFE, // beq   $2, $0, -2 (back to lw $2, 0($1))
            0x0000_0000, // nop
        ];
        let mut bus_interp = TestBus::new();
        let mut bus_jit = TestBus::new();
        bus_interp.write_words(0x0010_0000, &program);
        bus_jit.write_words(0x0010_0000, &program);
        let mut ee_interp = Ee::new();
        ee_interp.pc = 0x0010_0000;
        ee_interp.next_pc = 0x0010_0004;
        let mut ee_jit = ee_interp.clone();
        let mut jit = EeJit::new().expect("EeJit initializes");
        // Soft slice (limit = 10_000 inside target = 50_000) enables poll fast-forward.
        let end_j =
            jit.run_slice(&mut ee_jit, 50_000, u32::MAX, u32::MAX, &mut bus_jit, |_, _| 10_000);
        assert!(end_j >= 10_000);
        assert_eq!(ee_jit.pc, 0x0010_0004);
        // Verify exact lockstep when the flag is already set (exit immediately).
        bus_interp.write_words(0x0020_0000, &[1]);
        bus_jit.write_words(0x0020_0000, &[1]);
        let mut ee_i2 = Ee::new();
        ee_i2.pc = 0x0010_0000;
        ee_i2.next_pc = 0x0010_0004;
        let mut ee_j2 = ee_i2.clone();
        let mut jit2 = EeJit::new().expect("EeJit initializes");
        let _ = ee_i2.run_slice(20, u32::MAX, u32::MAX, &mut bus_interp, |_, _| 20);
        let _ = jit2.run_slice(&mut ee_j2, 20, u32::MAX, u32::MAX, &mut bus_jit, |_, _| 20);
        assert_eq!(ee_j2.gpr, ee_i2.gpr);
        assert_eq!(ee_j2.pc, ee_i2.pc);
    }

    #[test]
    fn jit_inline_sse2_cop1_matches_interpreter_bit_for_bit_on_edge_cases() {
        // Test every inlined COP1 op (`ADD.S`, `SUB.S`, `MUL.S`, `ADDA.S`, `SUBA.S`,
        // `MULA.S`, `MADD.S`, `MSUB.S`, `MADDA.S`, `MSUBA.S`, `CVT.W.S`, `CVT.S.W`,
        // `MAX.S`, `MIN.S`) across normal, zero, denormal, exp=255, Booth carry,
        // large exponent diff (>= 64), overflow, underflow, and cancellation cases.
        let cop1_s = |ft: u32, fs: u32, fd: u32, funct: u32| -> u32 {
            (0x11 << 26) | (0x10 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
        };
        let cvt_s_w = |fs: u32, fd: u32| -> u32 {
            (0x11 << 26) | (0x14 << 21) | (fs << 11) | (fd << 6) | 0x20
        };

        let samples: &[u32] = &[
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // +denormal
            0x8040_0000, // -denormal
            0x3F80_0000, // +1.0
            0xBF80_0000, // -1.0
            0x3FFF_FFFF, // Booth bit-0 carry test (mb & 2 != 0)
            0x4000_0000, // +2.0 (ma & 0x3F_FFFF == 0)
            0x3F00_0000, // +0.5
            0x4049_0FDB, // ~pi
            0xC2C8_0000, // -100.0
            0x1F80_0000, // 2^-64 (|ea-eb| >= 64 vs 1.0)
            0x0C00_0000, // exp = 24 (near underflow threshold)
            0x0B80_0000, // exp = 23
            0x0080_0001, // smallest normal
            0x7F7F_FFFE, // below RTZ overflow guard
            0x7F7F_FFFF, // RTZ max finite
            0x7F80_0000, // PS2 finite exp=255
            0x7FFF_FFFF, // PS2 max positive
            0xFFFF_FFFF, // PS2 max negative
            0x4EFF_FFFF, // just below 2^31
            0x4F00_0000, // +2^31 (CVT.W.S clamp -> i32::MAX)
            0xCF00_0000, // -2^31 (CVT.W.S clamp -> i32::MIN)
        ];

        // Program runs one op on f1, f2 (and acc = f3) into f4, plus CVT.W.S/CVT.S.W.
        let ops: &[u32] = &[
            cop1_s(2, 1, 4, 0x00),  // ADD.S f4, f1, f2
            cop1_s(2, 1, 5, 0x01),  // SUB.S f5, f1, f2
            cop1_s(2, 1, 6, 0x02),  // MUL.S f6, f1, f2
            cop1_s(2, 1, 0, 0x18),  // ADDA.S f1, f2
            cop1_s(2, 1, 7, 0x1C),  // MADD.S f7, f1, f2
            cop1_s(2, 1, 0, 0x19),  // SUBA.S f1, f2
            cop1_s(2, 1, 8, 0x1D),  // MSUB.S f8, f1, f2
            cop1_s(2, 1, 0, 0x1A),  // MULA.S f1, f2
            cop1_s(2, 1, 0, 0x1E),  // MADDA.S f1, f2
            cop1_s(2, 1, 0, 0x1F),  // MSUBA.S f1, f2
            cop1_s(0, 1, 9, 0x24),  // CVT.W.S f9, f1
            cvt_s_w(9, 10),         // CVT.S.W f10, f9
            cop1_s(2, 1, 11, 0x28), // MAX.S f11, f1, f2
            cop1_s(2, 1, 12, 0x29), // MIN.S f12, f1, f2
            0x1000_FFFF,            // beq $0, $0, -1
            0x0000_0000,            // nop
        ];

        let mut bus_i = TestBus::new();
        let mut bus_j = TestBus::new();
        bus_i.write_words(0x0010_0000, ops);
        bus_j.write_words(0x0010_0000, ops);
        let mut jit = EeJit::new().expect("EeJit initializes");

        for &a in samples {
            for &b in samples {
                let mut ee_i = Ee::new();
                ee_i.pc = 0x0010_0000;
                ee_i.next_pc = 0x0010_0004;
                ee_i.cop1.fpr[1] = a;
                ee_i.cop1.fpr[2] = b;
                ee_i.cop1.acc = a ^ 0x0080_0000;
                let mut ee_j = ee_i.clone();

                let _ = ee_i.run_slice(40, u32::MAX, u32::MAX, &mut bus_i, |_, _| 40);
                let _ = jit.run_slice(&mut ee_j, 40, u32::MAX, u32::MAX, &mut bus_j, |_, _| 40);

                assert_eq!(
                    ee_j.cop1.fpr, ee_i.cop1.fpr,
                    "COP1 FPR mismatch for a=0x{a:08x}, b=0x{b:08x}"
                );
                assert_eq!(
                    ee_j.cop1.acc, ee_i.cop1.acc,
                    "COP1 ACC mismatch for a=0x{a:08x}, b=0x{b:08x}"
                );
                assert_eq!(
                    ee_j.cop1.fcr31, ee_i.cop1.fcr31,
                    "COP1 FCR31 mismatch for a=0x{a:08x}, b=0x{b:08x}"
                );
            }
        }
    }

    struct Vu0MockBus {
        ram: Vec<u8>,
        scratchpad: Vec<u8>,
        vf: [[u32; 4]; 32],
        acc: [u32; 4],
        q: u32,
        i_reg: u32,
        mac: u16,
        status: u16,
        vi: [u16; 16],
        clip: u32,
        busy: u8,
        helper_calls: usize,
        /// The machine's deadline, and the one that the next COP2 instruction sets.
        deadline: Cycle,
        cop2_deadline: Option<Cycle>,
        /// [`EeBus::vu0_slice`], and the calls that it allows.
        vu0_slice: Cycle,
        vu0_calls: Vec<(u16, Cycle)>,
        /// DMA uses the scratchpad from the first write to `D9_CHCR`. It leaves the cycle
        /// that it was brought up to in the first word.
        spr_dma: bool,
        spr_caught_up_at: Vec<Cycle>,
        /// The first quadword of the scratchpad that DMA does not use.
        spr_free_from: u32,
        /// The page that DMA writes at each read of `D2_CHCR`, and those written.
        dma_page: Option<u32>,
        dirty: [u64; 2],
    }

    impl Vu0MockBus {
        fn new() -> Self {
            let mut vf = [[0u32; 4]; 32];
            vf[0] = [0, 0, 0, 0x3F80_0000];
            Self {
                ram: vec![0u8; RAM_LEN],
                scratchpad: vec![0u8; SCRATCHPAD_LEN as usize],
                vf,
                acc: [0; 4],
                q: 0x3F80_0000,
                i_reg: 0xBF80_0000, // -1.0
                mac: 0,
                status: 0,
                vi: [0; 16],
                clip: 0,
                busy: 0,
                helper_calls: 0,
                deadline: Cycle::MAX,
                cop2_deadline: None,
                vu0_slice: 0,
                vu0_calls: Vec::new(),
                spr_dma: false,
                spr_caught_up_at: Vec::new(),
                spr_free_from: u32::MAX,
                dma_page: None,
                dirty: [0; 2],
            }
        }

        fn write_words(&mut self, addr: u32, words: &[u32]) {
            let mut off = (addr as usize) & (RAM_LEN - 1);
            for &w in words {
                self.ram[off..off + 4].copy_from_slice(&w.to_le_bytes());
                off += 4;
            }
        }
    }

    impl Device for Vu0MockBus {
        fn read8(&mut self, offset: u32, _now: Cycle) -> (u8, Cost) {
            (self.ram.get(offset as usize).copied().unwrap_or(0), 0)
        }
        fn read16(&mut self, offset: u32, _now: Cycle) -> (u16, Cost) {
            let b = self.ram.get(offset as usize..offset as usize + 2).unwrap_or(&[0; 2]);
            (u16::from_le_bytes([b[0], b[1]]), 0)
        }
        fn read32(&mut self, offset: u32, _now: Cycle) -> (u32, Cost) {
            if let Some(page) = self.dma_page
                && offset == 0x1000_A000
            {
                self.write_words((page << 12) + 12, &[0x2484_0002]); // addiu $4, $4, 2
                self.dirty[(page >> 12) as usize] |= 1 << ((page >> 6) & 63);
            }
            let b = self.ram.get(offset as usize..offset as usize + 4).unwrap_or(&[0; 4]);
            (u32::from_le_bytes([b[0], b[1], b[2], b[3]]), 0)
        }
        fn read64(&mut self, offset: u32, _now: Cycle) -> (u64, Cost) {
            let b = self.ram.get(offset as usize..offset as usize + 8).unwrap_or(&[0; 8]);
            (u64::from_le_bytes(b.try_into().unwrap()), 0)
        }
        fn read128(&mut self, offset: u32, _now: Cycle) -> (u128, Cost) {
            let b = self.ram.get(offset as usize..offset as usize + 16).unwrap_or(&[0; 16]);
            (u128::from_le_bytes(b.try_into().unwrap()), 0)
        }
        fn write8(&mut self, offset: u32, value: u8, _now: Cycle) -> Cost {
            if let Some(s) = self.ram.get_mut(offset as usize) {
                *s = value;
            }
            0
        }
        fn write16(&mut self, offset: u32, value: u16, _now: Cycle) -> Cost {
            if let Some(s) = self.ram.get_mut(offset as usize..offset as usize + 2) {
                s.copy_from_slice(&value.to_le_bytes());
            }
            0
        }
        fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
            self.spr_dma |= offset == 0x1000_D400;
            if offset == 0x1000_2000 {
                self.deadline = now + Cycle::from(value);
            }
            if let Some(s) = self.ram.get_mut(offset as usize..offset as usize + 4) {
                s.copy_from_slice(&value.to_le_bytes());
            }
            0
        }
        fn write64(&mut self, offset: u32, value: u64, _now: Cycle) -> Cost {
            if let Some(s) = self.ram.get_mut(offset as usize..offset as usize + 8) {
                s.copy_from_slice(&value.to_le_bytes());
            }
            0
        }
        fn write128(&mut self, offset: u32, value: u128, _now: Cycle) -> Cost {
            if let Some(s) = self.ram.get_mut(offset as usize..offset as usize + 16) {
                s.copy_from_slice(&value.to_le_bytes());
            }
            0
        }
    }

    impl EeBus for Vu0MockBus {
        fn scratchpad(&mut self, now: Cycle) -> &mut [u8] {
            if self.spr_dma {
                self.spr_caught_up_at.push(now);
                self.scratchpad[..4].copy_from_slice(&(now as u32).to_le_bytes());
            }
            &mut self.scratchpad
        }
        fn scratchpad_dma_can_wait(&self, offset: u32, _now: Cycle) -> bool {
            offset >= self.spr_free_from
        }
        fn scratchpad_as_is(&mut self) -> &mut [u8] {
            &mut self.scratchpad
        }
        fn fast_scratchpad_mut(&mut self) -> Option<&mut [u8]> {
            (!self.spr_dma).then_some(self.scratchpad.as_mut_slice())
        }
        fn exec_cop2(&mut self, _word: u32, _rt: [u32; 4], _now: Cycle) -> Cop2Outcome {
            self.helper_calls += 1;
            if let Some(deadline) = self.cop2_deadline.take() {
                self.deadline = deadline;
            }
            Cop2Outcome::Completed
        }
        fn lqc2(&mut self, _ft: u8, _value: [u32; 4], _now: Cycle) {}
        fn sqc2(&mut self, _ft: u8, _now: Cycle) -> [u32; 4] {
            [0; 4]
        }
        fn fast_ram(&self) -> Option<&[u8]> {
            Some(&self.ram)
        }
        fn fast_ram_mut(&mut self) -> Option<&mut [u8]> {
            Some(&mut self.ram)
        }
        fn jit_signal_state(&self) -> (u8, Cycle) {
            (0, self.deadline)
        }
        fn has_dirty_ram_pages(&self) -> bool {
            self.dirty != [0; 2]
        }
        fn dirty_ram_summary(&self) -> [u64; 2] {
            self.dirty
        }
        fn clear_dirty_ram_pages(&mut self) {
            self.dirty = [0; 2];
        }
        fn take_dirty_ram_pages(&mut self, out: &mut [u64; 128]) -> bool {
            if let Some(page) = self.dma_page {
                out[(page >> 6) as usize] |= 1 << (page & 63);
            }
            std::mem::take(&mut self.dirty) != [0; 2]
        }
        fn vu0_regs_mut(&mut self) -> Option<Vu0Regs<'_>> {
            Some(Vu0Regs {
                vf: &mut self.vf,
                vi: &mut self.vi,
                acc: &mut self.acc,
                q: &mut self.q,
                i: &mut self.i_reg,
                mac: &mut self.mac,
                status: &mut self.status,
                clip: &mut self.clip,
            })
        }
        fn vu0_busy(&self) -> u8 {
            self.busy
        }
        fn vu0_slice(&self) -> Cycle {
            self.vu0_slice
        }
        fn vu0_call(&mut self, addr: u16, now: Cycle) -> bool {
            if self.vu0_slice > 0 {
                self.vu0_calls.push((addr, now));
                self.deadline = self.deadline.min(now + self.vu0_slice);
            }
            self.vu0_slice > 0
        }
    }

    #[test]
    fn jit_inline_sse2_cop2_vmax_vmin_vitof_vwaitq_and_mac_status_lut() {
        let cop2_s1 = |dest: u32, ft: u32, fs: u32, fd: u32, func: u32| -> u32 {
            (0x12 << 26) | (1 << 25) | (dest << 21) | (ft << 16) | (fs << 11) | (fd << 6) | func
        };
        let cop2_s2 = |dest: u32, ft: u32, fs: u32, op2: u32| -> u32 {
            (0x12 << 26)
                | (1 << 25)
                | (dest << 21)
                | (ft << 16)
                | (fs << 11)
                | ((op2 >> 2) << 6)
                | 0x3C
                | (op2 & 3)
        };

        let mut bus = Vu0MockBus::new();
        // vf1: [-0.0, +denormal, -5.0, 0x7FFF_FFFF (PS2 exp=255)]
        bus.vf[1] = [0x8000_0000, 0x0000_0007, f32::to_bits(-5.0), 0x7FFF_FFFF];
        // vf2: [+0.0, -denormal, +2.0, 0xFFFF_FFFF (PS2 -max)]
        bus.vf[2] = [0x0000_0000, 0x8000_0009, f32::to_bits(2.0), 0xFFFF_FFFF];
        // vf3: signed integer test lanes for VITOF0/4/12/15 (including i32::MIN & i32::MAX)
        bus.vf[3] = [0, 16, (-4096i32) as u32, i32::MAX as u32];
        // vf4 & vf5 for VADD MAC/status LUT test: produces [0.0, -1.0, +3.0, -0.0]
        bus.vf[4] = [f32::to_bits(1.0), f32::to_bits(-3.0), f32::to_bits(1.0), 0x8000_0000];
        bus.vf[5] = [f32::to_bits(-1.0), f32::to_bits(2.0), f32::to_bits(2.0), 0x8000_0000];
        // vf13: in-range floats for VFTOI0/4/12/15 (including denormal & negative)
        bus.vf[13] = [0x0000_0005, f32::to_bits(1.5), f32::to_bits(-2.25), f32::to_bits(0.5)];
        // vf14: out-of-range float for VFTOI4 (2^27 -> must bail to helper)
        bus.vf[14] = [f32::to_bits(1.0), 0x4D00_0000, f32::to_bits(0.0), f32::to_bits(0.0)];

        let program = [
            cop2_s1(0x0F, 2, 1, 6, 0x2B),  // VMAX.xyzw vf6, vf1, vf2
            cop2_s1(0x0F, 2, 1, 7, 0x2F),  // VMINI.xyzw vf7, vf1, vf2
            cop2_s2(0x0F, 8, 3, 0x10),     // VITOF0.xyzw vf8, vf3
            cop2_s2(0x0F, 9, 3, 0x11),     // VITOF4.xyzw vf9, vf3
            cop2_s2(0x0F, 10, 3, 0x12),    // VITOF12.xyzw vf10, vf3
            cop2_s2(0x0F, 11, 3, 0x13),    // VITOF15.xyzw vf11, vf3
            cop2_s2(0x0F, 15, 13, 0x14),   // VFTOI0.xyzw vf15, vf13
            cop2_s2(0x0F, 16, 13, 0x15),   // VFTOI4.xyzw vf16, vf13
            cop2_s2(0x0F, 17, 13, 0x16),   // VFTOI12.xyzw vf17, vf13
            cop2_s2(0x0F, 18, 13, 0x17),   // VFTOI15.xyzw vf18, vf13
            cop2_s2(0x00, 0, 0, 0x3B),     // VWAITQ (idle VU0 no-op)
            cop2_s1(0x0F, 5, 4, 12, 0x28), // VADD.xyzw vf12, vf4, vf5 (sets MAC/status)
            cop2_s2(0x0F, 19, 14, 0x15),   // VFTOI4.xyzw vf19, vf14 (overflow -> bails to helper)
            0x1000_FFFF,                   // beq $0, $0, -1
            0x0000_0000,                   // nop
        ];
        bus.write_words(0x0010_0000, &program);

        let mut ee = Ee::new();
        ee.pc = 0x0010_0000;
        ee.next_pc = 0x0010_0004;
        // Enable CU2 so COP2 executes natively.
        ee.cop0.status |= status::CU2;

        let mut jit = EeJit::new().expect("EeJit initializes");
        let _ = jit.run_slice(&mut ee, 40, u32::MAX, u32::MAX, &mut bus, |_, _| 40);

        assert_eq!(bus.helper_calls, 1, "only overflowing VFTOI4 should invoke jit_cop2_helper");
        // VMAX / VMINI match `ps2_max` / `ps2_min`: denormals flush to signed
        // zero, and -0.0 vs +0.0 ties pick the first operand (`fs`).
        assert_eq!(bus.vf[6], [0x8000_0000, 0x0000_0000, f32::to_bits(2.0), 0x7FFF_FFFF]);
        assert_eq!(bus.vf[7], [0x8000_0000, 0x0000_0000, f32::to_bits(-5.0), 0xFFFF_FFFF]);
        // VITOF0/4/12/15 exact RTZ conversions:
        // i32::MAX = 0x7FFF_FFFF -> RTZ f32 = 2^31 - 128 = 0x4EFF_FFFF
        assert_eq!(bus.vf[8], [0, f32::to_bits(16.0), f32::to_bits(-4096.0), 0x4EFF_FFFF]);
        assert_eq!(bus.vf[9], [0, f32::to_bits(1.0), f32::to_bits(-256.0), 0x4CFF_FFFF]);
        assert_eq!(bus.vf[10], [0, f32::to_bits(1.0 / 256.0), f32::to_bits(-1.0), 0x48FF_FFFF]);
        assert_eq!(bus.vf[11], [0, f32::to_bits(1.0 / 2048.0), f32::to_bits(-0.125), 0x477F_FFFF]);
        // VFTOI0/4/12/15 exact RTZ conversions (denormal -> 0):
        assert_eq!(bus.vf[15], [0, 1, (-2i32) as u32, 0]);
        assert_eq!(bus.vf[16], [0, 24, (-36i32) as u32, 8]);
        assert_eq!(bus.vf[17], [0, 6144, (-9216i32) as u32, 2048]);
        assert_eq!(bus.vf[18], [0, 49152, (-73728i32) as u32, 16384]);
        // VADD: [0.0, -1.0, 3.0, -0.0] -> Z lanes x,w (bits 3,0 = 0x9), S lanes y,w (bits 6,4 = 0x50)
        assert_eq!(bus.vf[12], [0x0000_0000, f32::to_bits(-1.0), f32::to_bits(3.0), 0x8000_0000]);
        assert_eq!(bus.mac, 0x0059);
        // Z=1, S=1 -> cur=0x3, sticky=0x3<<6=0xC0 -> status=0x00C3
        assert_eq!(bus.status, 0x00C3);
    }

    #[test]
    fn jit_two_way_branch_chaining_uncond_beq_and_stop_pc_toggle() {
        // Exercises 2-way static conditional branch chaining (`bne`), unconditional
        // `beq $0, $0`, multi-load/store KUSEG guard hoisting, register-bt SMC check,
        // and toggling `stop_pc0` between `u32::MAX` and an active target PC.
        let program = [
            0x2401_0006, // 00: addiu $1, $0, 6
            0x3C02_0020, // 04: lui   $2, 0x0020
            // loop (0x0010_0008):
            0x3023_0001, // 08: andi  $3, $1, 1
            0x1460_0004, // 0C: bne   $3, $0, odd (+4 -> 0x20)
            0x0000_0000, // 10: nop
            0x2484_000A, // 14: addiu $4, $4, 10 (even path)
            0x1000_0002, // 18: beq   $0, $0, join (+2 -> 0x24)
            0xAC44_0000, // 1C: sw    $4, 0($2) (delay slot)
            // odd (0x0010_0020):
            0x2484_0001, // 20: addiu $4, $4, 1
            // join (0x0010_0024):
            0x8C45_0000, // 24: lw    $5, 0($2)
            0xAC45_0004, // 28: sw    $5, 4($2)
            0x2421_FFFF, // 2C: addiu $1, $1, -1
            0x1420_FFF5, // 30: bne   $1, $0, loop (-11 -> 0x08)
            0x0000_0000, // 34: nop
            0x1000_FFFF, // 38: beq   $0, $0, -1
            0x0000_0000, // 3C: nop
        ];
        run_lockstep(&program, 0x0010_0000, 200);

        // Now verify toggling `stop_pc0` from `u32::MAX` -> active PC -> `u32::MAX`.
        let mut bus = TestBus::new();
        bus.write_words(0x0010_0000, &program);
        let mut ee = Ee::new();
        ee.pc = 0x0010_0000;
        ee.next_pc = 0x0010_0004;
        let mut jit = EeJit::new().expect("EeJit initializes");
        let _ = jit.run_slice(&mut ee, 5, u32::MAX, u32::MAX, &mut bus, |_, _| 5);
        assert!(jit.compiled_no_stop_pc);
        let _ = jit.run_slice(&mut ee, 200, 0x0010_0024, u32::MAX, &mut bus, |_, _| 200);
        assert!(!jit.compiled_no_stop_pc);
        assert_eq!(ee.pc, 0x0010_0024, "must stop accurately at stop_pc0 after toggle");
        let _ = jit.run_slice(&mut ee, 200, u32::MAX, u32::MAX, &mut bus, |_, _| 200);
        assert!(jit.compiled_no_stop_pc);
        assert_eq!(ee.gpr[4].lo_u64(), 33);
    }

    #[test]
    fn jit_direct_link_smc_unlink_and_relink() {
        // Block A (page 0x100 @ 0x0010_0000) calls Block B (page 0x101 @ 0x0010_1000)
        // via direct `jmp rel32`. After two iterations establish bidirectional links,
        // Block A overwrites Block B's `addiu $4, $4, 3` with `addiu $4, $4, 100`
        // via `sw`, forcing `invalidate_page(0x101)` to unlink Block A's `jmp rel32`
        // back to `lbl_uncompiled` and re-link to the newly compiled Block B.
        let mut bus_i = TestBus::new();
        let block_a = [
            0x2401_0002, // 00: addiu $1, $0, 2 (loop count before SMC)
            0x3C02_0010, // 04: lui   $2, 0x0010
            0x3442_1000, // 08: ori   $2, $2, 0x1000 (addr of Block B)
            0x3C03_2484, // 0C: lui   $3, 0x2484
            0x3463_0064, // 10: ori   $3, $3, 0x0064 (`addiu $4, $4, 100`)
            // loop1 (0x0010_0014):
            0x0C04_0400, // 14: jal   0x0010_1000 (Block B)
            0x0000_0000, // 18: nop
            0x2421_FFFF, // 1C: addiu $1, $1, -1
            0x1420_FFFC, // 20: bne   $1, $0, loop1 (-4 -> 0x14)
            0x0000_0000, // 24: nop
            // Self-modify Block B on page 0x101 and call it again!
            0xAC43_0000, // 28: sw    $3, 0($2)
            0x0C04_0400, // 2C: jal   0x0010_1000 (must hit unlinked fallback -> recompile!)
            0x0000_0000, // 30: nop
            0x1000_FFFF, // 34: beq   $0, $0, -1
            0x0000_0000, // 38: nop
        ];
        let block_b = [
            0x2484_0003, // 00: addiu $4, $4, 3
            0x03E0_0008, // 04: jr    $ra
            0x0000_0000, // 08: nop
        ];
        bus_i.write_words(0x0010_0000, &block_a);
        bus_i.write_words(0x0010_1000, &block_b);
        let mut bus_j = TestBus::new();
        bus_j.write_words(0x0010_0000, &block_a);
        bus_j.write_words(0x0010_1000, &block_b);

        let mut ee_i = Ee::new();
        ee_i.pc = 0x0010_0000;
        ee_i.next_pc = 0x0010_0004;
        let mut ee_j = ee_i.clone();

        while ee_i.at < 80 {
            ee_i.step(&mut bus_i);
        }
        let mut jit = EeJit::new().expect("EeJit initializes");
        let _ = jit.run_slice(&mut ee_j, 80, u32::MAX, u32::MAX, &mut bus_j, |_, _| 80);

        assert_eq!(ee_j.gpr[4].lo_u64(), 106, "expected 3 + 3 + 100 after SMC unlink/relink");
        assert_eq!(ee_j.gpr[4].lo_u64(), ee_i.gpr[4].lo_u64());
        assert_eq!(ee_j.pc, ee_i.pc);
        assert!(jit.stats().page_invalidations >= 1);
    }

    #[test]
    fn jit_direct_link_slot_collision_eviction_and_smc_unlink() {
        // Exercises 4 MiB dispatch-slot collision eviction in BOTH `install_block`
        // (`B2` at +4 MiB) and the `block_len == 0` `exit_interp_trampoline` path
        // (`B3` at +8 MiB), followed by SMC on the evicted block `B1` while its
        // dispatch slot is occupied by the colliding block.
        let mut bus_i = TestBus::new();
        let block_a = [
            0x2401_0000, // 00: addiu $1, $0, 0 (iter = 0)
            0x3C02_0010, // 04: lui   $2, 0x0010
            0x3442_1000, // 08: ori   $2, $2, 0x1000 (&B1)
            // loop (0x0010_000C):
            0x0C04_0400, // 0C: jal   0x0010_1000 (B1) -- reused direct-link site!
            0x0000_0000, // 10: nop
            0x1420_0009, // 14: bne   $1, $0, check_iter1 (0x18 + 9*4 = 0x3C)
            0x0000_0000, // 18: nop
            // iter 0: evict B1 via compiled B2 (+4 MiB), then SMC B1 -> +100
            0x0C14_0400, // 1C: jal   0x0050_1000 (B2, same slot as B1)
            0x0000_0000, // 20: nop
            0x3C03_2484, // 24: lui   $3, 0x2484
            0x3463_0064, // 28: ori   $3, $3, 0x0064 (`addiu $4, $4, 100`)
            0xAC43_0000, // 2C: sw    $3, 0($2) (SMC B1 while slot holds B2!)
            0x2421_0001, // 30: addiu $1, $1, 1 (iter = 1)
            0x1000_FFF5, // 34: beq   $0, $0, loop (0x38 - 11*4 = 0x0C)
            0x0000_0000, // 38: nop
            // check_iter1 (0x0010_003C):
            0x2405_0001, // 3C: addiu $5, $0, 1
            0x1425_0009, // 40: bne   $1, $5, done (0x44 + 9*4 = 0x68)
            0x0000_0000, // 44: nop
            // iter 1: evict B1 via non-inlineable B3 (+8 MiB, `block_len == 0`), then SMC B1 -> +1000
            0x0C24_0400, // 48: jal   0x0090_1000 (B3, same slot as B1, starts with `tlbr`)
            0x0000_0000, // 4C: nop
            0x3C03_2484, // 50: lui   $3, 0x2484
            0x3463_03E8, // 54: ori   $3, $3, 0x03E8 (`addiu $4, $4, 1000`)
            0xAC43_0000, // 58: sw    $3, 0($2) (SMC B1 while slot holds B3!)
            0x2421_0001, // 5C: addiu $1, $1, 1 (iter = 2)
            0x1000_FFEA, // 60: beq   $0, $0, loop (0x64 - 22*4 = 0x0C)
            0x0000_0000, // 64: nop
            // done (0x0010_0068):
            0x1000_FFFF, // 68: beq   $0, $0, -1
            0x0000_0000, // 6C: nop
        ];
        let block_b1 = [
            0x2484_0003, // addiu $4, $4, 3
            0x03E0_0008, // jr    $ra
            0x0000_0000, // nop
        ];
        let block_b2 = [
            0x2484_000A, // addiu $4, $4, 10
            0x03E0_0008, // jr    $ra
            0x0000_0000, // nop
        ];
        let block_b3 = [
            0x4200_0001, // tlbr (non-inlineable -> caches exit_interp_trampoline in same slot!)
            0x2484_0014, // addiu $4, $4, 20
            0x03E0_0008, // jr    $ra
            0x0000_0000, // nop
        ];
        bus_i.write_words(0x0010_0000, &block_a);
        bus_i.write_words(0x0010_1000, &block_b1);
        bus_i.write_words(0x0050_1000, &block_b2);
        bus_i.write_words(0x0090_1000, &block_b3);
        let mut bus_j = TestBus::new();
        bus_j.write_words(0x0010_0000, &block_a);
        bus_j.write_words(0x0010_1000, &block_b1);
        bus_j.write_words(0x0050_1000, &block_b2);
        bus_j.write_words(0x0090_1000, &block_b3);

        let mut ee_i = Ee::new();
        ee_i.pc = 0x0010_0000;
        ee_i.next_pc = 0x0010_0004;
        let mut ee_j = ee_i.clone();

        while ee_i.at < 120 {
            ee_i.step(&mut bus_i);
        }
        let mut jit = EeJit::new().expect("EeJit initializes");
        let _ = jit.run_slice(&mut ee_j, 120, u32::MAX, u32::MAX, &mut bus_j, |_, _| 120);

        assert_eq!(
            ee_j.gpr[4].lo_u64(),
            1133,
            "expected 3 + 10 + 100 + 20 + 1000 after colliding-slot evictions and SMC"
        );
        assert_eq!(ee_j.gpr[4].lo_u64(), ee_i.gpr[4].lo_u64());
        assert_eq!(ee_j.pc, ee_i.pc);
    }

    #[test]
    fn jit_inline_unaligned_loads_and_stores_match_interpreter_all_alignments() {
        let mut bus_i = TestBus::new();
        // Seed RAM buffer at 0x0020_0000 and Scratchpad at 0x7000_0000 with known bytes.
        for i in 0..64u32 {
            let b = (i.wrapping_mul(0x37).wrapping_add(0x11)) as u8;
            bus_i.ram[0x0020_0000 + i as usize] = b;
            bus_i.scratchpad[i as usize] = b ^ 0xA5;
        }
        let i_ins = |opc: u32, rs: u32, rt: u32, imm: i16| -> u32 {
            (opc << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
        };
        let mut prog: Vec<u32> = Vec::new();
        // $1 = 0x0020_0000 (KUSEG RAM), $2 = 0x8020_0000 (KSEG0 RAM cold path)
        prog.push(i_ins(0x0F, 0, 1, 0x0020)); // lui $1, 0x0020
        prog.push(i_ins(0x0F, 0, 2, 0x8020u16 as i16)); // lui $2, 0x8020
        // Test all 4 alignments for LWL/LWR on KUSEG RAM
        for off in 0..4i16 {
            let dst_l = 3 + off as u32;
            let dst_r = 7 + off as u32;
            prog.push(i_ins(0x22, 1, dst_l, off)); // LWL $dst_l, off($1)
            prog.push(i_ins(0x26, 1, dst_r, off)); // LWR $dst_r, off($1)
        }
        // Store unaligned 32-bit values into KUSEG RAM[0x20..0x30] and KSEG0 RAM[0x40..0x50]
        for off in 0..4i16 {
            prog.push(i_ins(0x2A, 1, 3 + off as u32, 0x20 + off)); // SWL KUSEG
            prog.push(i_ins(0x2E, 1, 7 + off as u32, 0x28 + off)); // SWR KUSEG
            prog.push(i_ins(0x2A, 2, 3 + off as u32, 0x40 + off)); // SWL KSEG0
            prog.push(i_ins(0x2E, 2, 7 + off as u32, 0x48 + off)); // SWR KSEG0
        }
        // Test all 8 alignments for LDL/LDR/SDL/SDR on KUSEG and KSEG0 RAM
        for off in 0..8i16 {
            let reg = 11 + off as u32;
            prog.push(i_ins(0x1A, 1, reg, off)); // LDL
            prog.push(i_ins(0x1B, 2, reg + 8, off)); // LDR (KSEG0)
            prog.push(i_ins(0x2C, 1, reg, 0x30 + off)); // SDL KUSEG
            prog.push(i_ins(0x2D, 2, reg + 8, 0x50 + off)); // SDR KSEG0
        }
        // Self-loop sentinel
        prog.push(0x1000_FFFF); // beq $0, $0, -1
        prog.push(0x0000_0000); // nop

        bus_i.write_words(0x0010_0000, &prog);
        let mut bus_j = TestBus::new();
        bus_j.ram[0x0020_0000..0x0020_0060].copy_from_slice(&bus_i.ram[0x0020_0000..0x0020_0060]);
        bus_j.write_words(0x0010_0000, &prog);

        let mut ee_i = Ee::new();
        ee_i.pc = 0x0010_0000;
        ee_i.next_pc = 0x0010_0004;
        for (r, reg) in ee_i.gpr.iter_mut().enumerate().take(27).skip(3) {
            let v = 0xDEAD_BEEF_0123_4567u64 ^ ((r as u64) << 40) ^ ((r as u64) * 0x0101_0101);
            *reg = Reg128::from_u64(v);
        }
        let mut ee_j = ee_i.clone();

        while ee_i.at < 200 {
            ee_i.step(&mut bus_i);
        }
        let mut jit = EeJit::new().expect("EeJit initializes");
        let _ = jit.run_slice(&mut ee_j, 200, u32::MAX, u32::MAX, &mut bus_j, |_, _| 200);

        for r in 0..32usize {
            assert_eq!(ee_j.gpr[r], ee_i.gpr[r], "GPR ${r} mismatch on unaligned load/store");
        }
        assert_eq!(&bus_j.ram[0x0020_0000..0x0020_0060], &bus_i.ram[0x0020_0000..0x0020_0060]);
        assert_eq!(jit.stats().interp_steps, 0);
    }

    #[test]
    fn jit_inline_cop2_cfc2_and_ctc2_preserve_upper_gpr_and_flags() {
        let cfc2 =
            |rt: u32, rd: u32| -> u32 { (0x12 << 26) | (0x02 << 21) | (rt << 16) | (rd << 11) };
        let ctc2 = |rt: u32, rd: u32, interlock: bool| -> u32 {
            (0x12 << 26) | (0x06 << 21) | (rt << 16) | (rd << 11) | u32::from(interlock)
        };

        let mut bus = Vu0MockBus::new();
        bus.status = 0xF3A5; // bits 15..12 must be masked off on CFC2; bits 5..0 = 0x25 read-only
        bus.mac = 0x9A5F;
        bus.i_reg = 0xBF80_0000; // -1.0f (bit 31 set -> must sign-extend to 64 bits)
        bus.q = 0x3F00_0000; // +0.5f

        let program = [
            cfc2(1, 16),        // $1 = status & 0x0FFF (0x03A5)
            cfc2(2, 17),        // $2 = mac (0x9A5F, zero-extended)
            cfc2(3, 21),        // $3 = sign_ext64(I) (0xFFFF_FFFF_BF80_0000)
            cfc2(4, 22),        // $4 = sign_ext64(Q) (0x0000_0000_3F00_0000)
            cfc2(0, 16),        // $zero ignored
            ctc2(5, 16, false), // status = (status & 0x003F) | ($5 & 0x0FC0)
            ctc2(6, 21, false), // I = $6
            ctc2(7, 22, false), // Q = $7
            cfc2(8, 16),        // read back updated status
            cfc2(9, 22),        // read back updated negative Q
            ctc2(5, 16, true),  // interlocked CTC2.i -> must fall back to jit_cop2_helper
            0x1000_FFFF,        // beq $0, $0, -1
            0x0000_0000,        // nop
        ];
        bus.write_words(0x0010_0000, &program);

        let mut ee = Ee::new();
        ee.pc = 0x0010_0000;
        ee.next_pc = 0x0010_0004;
        ee.cop0.status |= status::CU2;
        for (r, reg) in ee.gpr.iter_mut().enumerate().take(10).skip(1) {
            *reg = Reg128::from_u128((0xCAFE_BABE_0000_0000u128 | r as u128) << 64);
        }
        ee.gpr[5] = Reg128::from_u64(0xFFFF_F555); // sticky bits 11..6 -> 0x0540; low bits ignored
        ee.gpr[6] = Reg128::from_u64(0x4120_0000); // +10.0f
        ee.gpr[7] = Reg128::from_u64(0xC040_0000); // -3.0f

        let mut jit = EeJit::new().expect("EeJit initializes");
        let _ = jit.run_slice(&mut ee, 41, u32::MAX, u32::MAX, &mut bus, |_, _| 41);

        assert_eq!(bus.helper_calls, 1, "only interlocked CTC2.i should call jit_cop2_helper");
        assert_eq!(jit.stats().interp_steps, 0);
        let hi64 = |r: usize| (ee.gpr[r].as_u128() >> 64) as u64;
        assert_eq!(ee.gpr[0], Reg128::ZERO);
        assert_eq!(ee.gpr[1].lo_u64(), 0x03A5);
        assert_eq!(hi64(1), 0xCAFE_BABE_0000_0001);
        assert_eq!(ee.gpr[2].lo_u64(), 0x9A5F);
        assert_eq!(hi64(2), 0xCAFE_BABE_0000_0002);
        assert_eq!(ee.gpr[3].lo_u64(), 0xFFFF_FFFF_BF80_0000);
        assert_eq!(hi64(3), 0xCAFE_BABE_0000_0003);
        assert_eq!(ee.gpr[4].lo_u64(), 0x3F00_0000);
        assert_eq!(hi64(4), 0xCAFE_BABE_0000_0004);
        // status low 6 bits (0x25) preserved, sticky bits 11..6 updated to 0x0540 -> 0x0565
        assert_eq!(bus.status, 0x0565);
        assert_eq!(bus.i_reg, 0x4120_0000);
        assert_eq!(bus.q, 0xC040_0000);
        assert_eq!(ee.gpr[8].lo_u64(), 0x0565);
        assert_eq!(hi64(8), 0xCAFE_BABE_0000_0008);
        assert_eq!(ee.gpr[9].lo_u64(), 0xFFFF_FFFF_C040_0000);
        assert_eq!(hi64(9), 0xCAFE_BABE_0000_0009);
    }

    #[test]
    fn jit_mem_operand_alu_compare_zero_stores_and_linking_branches_match_interpreter() {
        let r_ins = |rs: u32, rt: u32, rd: u32, func: u32| -> u32 {
            (rs << 21) | (rt << 16) | (rd << 11) | func
        };
        let i_ins = |opc: u32, rs: u32, rt: u32, imm: i16| -> u32 {
            (opc << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
        };
        let regimm_ins = |rs: u32, sub: u32, imm: i16| -> u32 {
            (0x01 << 26) | (rs << 21) | (sub << 16) | (imm as u16 as u32)
        };

        let mut bus_i = TestBus::new();
        bus_i.ram[0x0020_0000..0x0020_0020].fill(0xAA);

        let prog = [
            // Base pointer $1 = 0x0020_0000
            i_ins(0x0F, 0, 1, 0x0020),
            // Seed registers with negative, zero, positive, and 64-bit values
            i_ins(0x09, 0, 2, -5),  // $2 = -5
            i_ins(0x09, 0, 3, 7),   // $3 = +7
            i_ins(0x09, 0, 4, 0),   // $4 = 0
            r_ins(0, 2, 5, 0x21),   // ADDU $5, $0, $2 (rs==0)
            r_ins(3, 0, 6, 0x21),   // ADDU $6, $3, $0 (rt==0)
            r_ins(2, 3, 7, 0x21),   // ADDU $7, $2, $3
            r_ins(0, 3, 8, 0x23),   // SUBU $8, $0, $3 (rs==0)
            r_ins(3, 2, 9, 0x23),   // SUBU $9, $3, $2
            r_ins(0, 2, 10, 0x2D),  // DADDU $10, $0, $2
            r_ins(2, 3, 11, 0x2D),  // DADDU $11, $2, $3
            r_ins(0, 2, 12, 0x2F),  // DSUBU $12, $0, $2
            r_ins(2, 3, 13, 0x2F),  // DSUBU $13, $2, $3
            r_ins(2, 3, 14, 0x20),  // ADD $14, $2, $3
            r_ins(3, 2, 15, 0x22),  // SUB $15, $3, $2
            r_ins(2, 3, 16, 0x2C),  // DADD $16, $2, $3
            r_ins(3, 2, 17, 0x2E),  // DSUB $17, $3, $2
            r_ins(2, 3, 18, 0x24),  // AND $18, $2, $3
            r_ins(2, 3, 19, 0x25),  // OR  $19, $2, $3
            r_ins(2, 3, 20, 0x26),  // XOR $20, $2, $3
            r_ins(2, 0, 21, 0x27),  // NOR $21, $2, $0 (rt==0)
            r_ins(2, 3, 22, 0x27),  // NOR $22, $2, $3
            r_ins(2, 0, 23, 0x2A),  // SLT $23, $2, $0 (rt==0, -5 < 0 -> 1)
            r_ins(3, 2, 24, 0x2A),  // SLT $24, $3, $2 (7 < -5 -> 0)
            r_ins(0, 3, 25, 0x2B),  // SLTU $25, $0, $3 (rs==0, 0 < 7 -> 1)
            r_ins(0, 4, 26, 0x2B),  // SLTU $26, $0, $4 (rs==0, 0 < 0 -> 0)
            r_ins(2, 3, 27, 0x2B),  // SLTU $27, $2, $3 (-5u < 7u -> 0)
            i_ins(0x0A, 2, 28, -4), // SLTI  $28, $2, -4 (-5 < -4 -> 1)
            i_ins(0x0B, 2, 29, -4), // SLTIU $29, $2, -4 (0xFFFF..FB < 0xFFFF..FC -> 1)
            // MOVZ / MOVN
            r_ins(3, 4, 28, 0x0A), // MOVZ $28, $3, $4 ($4 == 0 -> $28 = 7)
            r_ins(2, 3, 29, 0x0B), // MOVN $29, $2, $3 ($3 != 0 -> $29 = -5)
            r_ins(4, 3, 28, 0x0A), // MOVZ $28, $4, $3 ($3 != 0 -> unchanged)
            r_ins(4, 4, 29, 0x0B), // MOVN $29, $4, $4 ($4 == 0 -> unchanged)
            // Zero-register stores SB/SH/SW/SD over 0xAA bytes
            i_ins(0x28, 1, 0, 0), // SB $0, 0($1)
            i_ins(0x29, 1, 0, 2), // SH $0, 2($1)
            i_ins(0x2B, 1, 0, 4), // SW $0, 4($1)
            i_ins(0x3F, 1, 0, 8), // SD $0, 8($1)
            // Branches vs $zero (`BEQ`/`BNE` rs==0 & rt==0, `BLEZ`/`BGTZ`/`BLTZ`/`BGEZ`)
            i_ins(0x04, 4, 0, 2),   // BEQ $4, $0, +2 (taken -> skips next addiu)
            0x0000_0000,            // nop
            i_ins(0x09, 3, 3, 100), // skipped
            i_ins(0x05, 0, 3, 2),   // BNE $0, $3, +2 (taken)
            0x0000_0000,            // nop
            i_ins(0x09, 3, 3, 100), // skipped
            i_ins(0x06, 2, 0, 2),   // BLEZ $2, +2 (taken)
            0x0000_0000,            // nop
            i_ins(0x09, 3, 3, 100), // skipped
            i_ins(0x07, 3, 0, 2),   // BGTZ $3, +2 (taken)
            0x0000_0000,            // nop
            i_ins(0x09, 3, 3, 100), // skipped
            regimm_ins(2, 0x00, 2), // BLTZ $2, +2 (taken)
            0x0000_0000,            // nop
            i_ins(0x09, 3, 3, 100), // skipped
            regimm_ins(3, 0x01, 2), // BGEZ $3, +2 (taken)
            0x0000_0000,            // nop
            i_ins(0x09, 3, 3, 100), // skipped
            // BGEZAL with rs == $31: set $31 = -5 first; must test old $31 (<0 -> NOT taken)
            // while still writing fallthrough into $31!
            i_ins(0x09, 0, 31, -5),  // $31 = -5
            regimm_ins(31, 0x11, 2), // BGEZAL $31, +2 (NOT taken, links $31 = fallthrough)
            0x0000_0000,             // nop
            i_ins(0x09, 3, 3, 1),    // MUST execute ($3 becomes 8)
            0x1000_FFFF,             // beq $0, $0, -1
            0x0000_0000,             // nop
        ];
        bus_i.write_words(0x0010_0000, &prog);
        let mut bus_j = TestBus::new();
        bus_j.ram[0x0020_0000..0x0020_0020].fill(0xAA);
        bus_j.write_words(0x0010_0000, &prog);

        let mut ee_i = Ee::new();
        ee_i.pc = 0x0010_0000;
        ee_i.next_pc = 0x0010_0004;
        let mut ee_j = ee_i.clone();

        while ee_i.at < 121 {
            ee_i.step(&mut bus_i);
        }
        let mut jit = EeJit::new().expect("EeJit initializes");
        let _ = jit.run_slice(&mut ee_j, 121, u32::MAX, u32::MAX, &mut bus_j, |_, _| 121);

        for r in 0..32usize {
            assert_eq!(ee_j.gpr[r], ee_i.gpr[r], "GPR ${r} mismatch");
        }
        assert_eq!(ee_j.gpr[3].lo_u64(), 8, "BGEZAL $31 with negative $31 must not branch");
        assert_eq!(&bus_j.ram[0x0020_0000..0x0020_0020], &bus_i.ram[0x0020_0000..0x0020_0020]);
        assert_eq!(jit.stats().interp_steps, 0);
    }

    #[test]
    fn jit_regalloc_self_loop_and_movz_movn_skipped_branch_match_interpreter() {
        let r_ins = |rs: u32, rt: u32, rd: u32, func: u32| -> u32 {
            (rs << 21) | (rt << 16) | (rd << 11) | func
        };
        let i_ins = |opc: u32, rs: u32, rt: u32, imm: i16| -> u32 {
            (opc << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
        };

        let mut bus_i = TestBus::new();
        for idx in 0..16u32 {
            let v = (idx.wrapping_mul(17).wrapping_add(3)) as i32;
            let off = 0x0020_0000 + (idx as usize) * 4;
            bus_i.ram[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }

        let prog = [
            // Block 1: MOVZ / MOVN skipped-branch test with pinned `rs` ($6).
            // $6 is read >= 3 times (pinned), first read is inside a skipped MOVZ,
            // then read again unconditionally afterwards.
            i_ins(0x09, 0, 5, 1),   // $5 = 1 (non-zero -> MOVZ skipped)
            i_ins(0x09, 0, 6, 42),  // $6 = 42
            i_ins(0x09, 0, 7, 100), // $7 = 100
            r_ins(6, 5, 7, 0x0A),   // MOVZ $7, $6, $5 (skipped! $7 stays 100)
            r_ins(6, 0, 8, 0x0B),   // MOVN $8, $6, $0 (skipped! $8 stays 0)
            r_ins(6, 6, 9, 0x21),   // ADDU $9, $6, $6 ($9 = 84)
            r_ins(6, 9, 10, 0x21),  // ADDU $10, $6, $9 ($10 = 126)
            r_ins(6, 7, 11, 0x21),  // ADDU $11, $6, $7 ($11 = 142)
            // Setup self-loop 1 (non-likely BNE): sum 8 words and store running sum.
            i_ins(0x0F, 0, 1, 0x0020), // $1 = 0x0020_0000 (src ptr)
            i_ins(0x09, 0, 2, 8),      // $2 = 8 (count)
            i_ins(0x09, 0, 3, 0),      // $3 = 0 (sum)
            // loop1 (idx 11, 0x0010_002C):
            i_ins(0x23, 1, 4, 0),    // LW $4, 0($1)
            r_ins(3, 4, 3, 0x21),    // ADDU $3, $3, $4
            i_ins(0x2B, 1, 3, 0x40), // SW $3, 0x40($1)
            i_ins(0x09, 1, 1, 4),    // ADDIU $1, $1, 4
            i_ins(0x09, 2, 2, -1),   // ADDIU $2, $2, -1
            i_ins(0x05, 2, 0, -6),   // BNE $2, $0, loop1
            0x0000_0000,             // NOP
            // Setup self-loop 2 (branch-likely BNEL): delay slot modifies pinned $12.
            i_ins(0x09, 0, 2, 6),  // $2 = 6
            i_ins(0x09, 0, 12, 0), // $12 = 0
            // loop2 (idx 20, 0x0010_0050):
            i_ins(0x09, 2, 2, -1),   // ADDIU $2, $2, -1
            i_ins(0x15, 2, 0, -2),   // BNEL $2, $0, loop2 (taken 5x, nullified on exit!)
            i_ins(0x09, 12, 12, 10), // delay slot: ADDIU $12, $12, 10 (runs 5x -> 50)
            0x1000_FFFF,             // beq $0, $0, -1
            0x0000_0000,             // nop
        ];
        bus_i.write_words(0x0010_0000, &prog);
        let mut bus_j = TestBus::new();
        bus_j.ram[0x0020_0000..0x0020_0080].copy_from_slice(&bus_i.ram[0x0020_0000..0x0020_0080]);
        bus_j.write_words(0x0010_0000, &prog);

        let mut ee_i = Ee::new();
        ee_i.pc = 0x0010_0000;
        ee_i.next_pc = 0x0010_0004;
        let mut ee_j = ee_i.clone();

        while ee_i.at < 200 {
            ee_i.step(&mut bus_i);
        }
        let mut jit = EeJit::new().expect("EeJit initializes");
        let _ = jit.run_slice(&mut ee_j, 200, u32::MAX, u32::MAX, &mut bus_j, |_, _| 200);

        for r in 0..32usize {
            assert_eq!(ee_j.gpr[r], ee_i.gpr[r], "GPR ${r} mismatch");
        }
        assert_eq!(ee_j.gpr[7].lo_u64(), 100);
        assert_eq!(ee_j.gpr[11].lo_u64(), 142);
        assert_eq!(ee_j.gpr[12].lo_u64(), 50);
        assert_eq!(&bus_j.ram[0x0020_0000..0x0020_0080], &bus_i.ram[0x0020_0000..0x0020_0080]);
        assert_eq!(jit.stats().interp_steps, 0);
    }

    #[test]
    fn jit_inline_mfc0_and_div_match_interpreter() {
        let mfc0 = |rt: u32, rd: u32| -> u32 { (0x10 << 26) | (rt << 16) | (rd << 11) };
        let r_ins = |rs: u32, rt: u32, rd: u32, func: u32| -> u32 {
            (rs << 21) | (rt << 16) | (rd << 11) | func
        };
        let mmi_div =
            |rs: u32, rt: u32, func: u32| -> u32 { (0x1C << 26) | (rs << 21) | (rt << 16) | func };
        let mmi_rd = |rd: u32, func: u32| -> u32 { (0x1C << 26) | (rd << 11) | func };

        let prog = [
            // Inline MFC0 across direct fields, Count (advancing across instructions),
            // Cause (with timer pending bit 15 merged), and helper-backed Random.
            mfc0(1, 12),  // Status
            mfc0(2, 9),   // Count (at +1)
            mfc0(3, 9),   // Count (at +2)
            mfc0(4, 13),  // Cause
            mfc0(5, 11),  // Compare
            mfc0(6, 14),  // EPC
            mfc0(7, 15),  // PRId
            mfc0(8, 16),  // Config
            mfc0(9, 8),   // BadVAddr
            mfc0(10, 30), // ErrorEPC
            mfc0(11, 1),  // Random (helper path)
            // DIV / DIVU / DIV1 / DIVU1 across normal, zero-divisor, and i32::MIN/-1 cases.
            // $16 = -100, $17 = 7, $18 = 0, $19 = i32::MIN, $20 = -1, $21 = +55
            r_ins(16, 17, 0, 0x1A), // DIV -100 / 7
            r_ins(0, 0, 22, 0x12),  // MFLO $22
            r_ins(0, 0, 23, 0x10),  // MFHI $23
            r_ins(19, 20, 0, 0x1A), // DIV i32::MIN / -1 -> lo=i32::MIN, hi=0
            r_ins(0, 0, 24, 0x12),  // MFLO $24
            r_ins(0, 0, 25, 0x10),  // MFHI $25
            r_ins(16, 18, 0, 0x1A), // DIV -100 / 0 -> lo=1, hi=-100
            r_ins(0, 0, 26, 0x12),  // MFLO $26
            r_ins(0, 0, 27, 0x10),  // MFHI $27
            r_ins(21, 18, 0, 0x1A), // DIV +55 / 0 -> lo=-1, hi=+55
            r_ins(0, 0, 28, 0x12),  // MFLO $28
            r_ins(0, 0, 29, 0x10),  // MFHI $29
            mmi_div(19, 17, 0x1B),  // DIVU1 0x8000_0000 / 7
            mmi_rd(12, 0x12),       // MFLO1 $12
            mmi_rd(13, 0x10),       // MFHI1 $13
            mmi_div(21, 18, 0x1B),  // DIVU1 55 / 0 -> lo1=-1, hi1=55
            mmi_rd(14, 0x12),       // MFLO1 $14
            mmi_rd(15, 0x10),       // MFHI1 $15
            mmi_div(16, 20, 0x1A),  // DIV1 -100 / -1 -> lo1=100, hi1=0
            r_ins(19, 17, 0, 0x1B), // DIVU 0x8000_0000 / 7
            0x1000_FFFF,            // beq $0, $0, -1
            0x0000_0000,            // nop
        ];

        for timer_pending in [false, true] {
            let mut bus_i = TestBus::new();
            let mut bus_j = TestBus::new();
            bus_i.write_words(0x0010_0000, &prog);
            bus_j.write_words(0x0010_0000, &prog);

            let mut ee_i = Ee::new();
            ee_i.pc = 0x0010_0000;
            ee_i.next_pc = 0x0010_0004;
            ee_i.cop0.epc = 0x8001_2340;
            ee_i.cop0.bad_vaddr = 0xDEAD_BEE0;
            ee_i.cop0.error_epc = 0xBFC0_0100;
            ee_i.cop0.timer.count = 0x1000;
            ee_i.cop0.timer.compare = 0x9000;
            ee_i.cop0.timer.pending = timer_pending;
            ee_i.gpr[16] = Reg128::from_u64((-100i64) as u64);
            ee_i.gpr[17] = Reg128::from_u64(7);
            ee_i.gpr[18] = Reg128::from_u64(0);
            ee_i.gpr[19] = Reg128::from_u64(i64::from(i32::MIN) as u64);
            ee_i.gpr[20] = Reg128::from_u64((-1i64) as u64);
            ee_i.gpr[21] = Reg128::from_u64(55);
            let mut ee_j = ee_i.clone();

            while ee_i.at < 81 {
                ee_i.step(&mut bus_i);
            }
            let mut jit = EeJit::new().expect("EeJit initializes");
            let _ = jit.run_slice(&mut ee_j, 81, u32::MAX, u32::MAX, &mut bus_j, |_, _| 81);

            for r in 0..32usize {
                assert_eq!(
                    ee_j.gpr[r], ee_i.gpr[r],
                    "GPR ${r} mismatch (timer_pending={timer_pending})"
                );
            }
            assert_eq!(ee_j.hi, ee_i.hi);
            assert_eq!(ee_j.lo, ee_i.lo);
            assert_eq!(ee_j.hi1, ee_i.hi1);
            assert_eq!(ee_j.lo1, ee_i.lo1);
            assert_eq!(jit.stats().interp_steps, 0);
        }
    }

    #[test]
    fn jit_inline_sse2_mmi_matches_interpreter_bit_for_bit() {
        let mmi = |rs: u32, rt: u32, rd: u32, sa: u32, funct: u32| -> u32 {
            (0x1C << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
        };

        // Cover every single inline SSE2 128-bit MMI op across signed/unsigned
        // saturation boundaries, shifts, packs, interleaves, and shuffles.
        let mut prog: Vec<u32> = Vec::new();
        // MMI0 (`funct = 0x08`)
        let mmi0_sas = [
            0x00, 0x01, 0x02, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x12, 0x13, 0x14, 0x15,
            0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B,
        ];
        // MMI1 (`funct = 0x28`)
        let mmi1_sas = [0x02, 0x06, 0x07, 0x0A, 0x12, 0x14, 0x15, 0x16, 0x18, 0x19, 0x1A];
        // MMI2 (`funct = 0x09`)
        let mmi2_sas = [0x0A, 0x0E, 0x12, 0x13, 0x1A, 0x1B, 0x1E, 0x1F];
        // MMI3 (`funct = 0x29`)
        let mmi3_sas = [0x0A, 0x0E, 0x12, 0x13, 0x1A, 0x1B, 0x1E];
        // Parallel immediate shifts
        let shift_ops = [
            (0x34, 0),
            (0x34, 5),
            (0x34, 15),
            (0x36, 0),
            (0x36, 7),
            (0x36, 15),
            (0x37, 1),
            (0x37, 15),
            (0x3C, 0),
            (0x3C, 13),
            (0x3C, 31),
            (0x3E, 4),
            (0x3E, 31),
            (0x3F, 1),
            (0x3F, 31),
        ];

        // Accumulate every op's result via PXOR into $3 so a single run tests all
        // 45+ inline SSE2 ops across multiple distinct destination registers too.
        let mut dst = 4u32;
        for &sa in &mmi0_sas {
            prog.push(mmi(1, 2, dst, sa, 0x08));
            prog.push(mmi(3, dst, 3, 0x13, 0x09)); // PXOR $3, $3, $dst
            dst = if dst == 27 { 4 } else { dst + 1 };
        }
        for &sa in &mmi1_sas {
            prog.push(mmi(1, 2, dst, sa, 0x28));
            prog.push(mmi(3, dst, 3, 0x13, 0x09));
            dst = if dst == 27 { 4 } else { dst + 1 };
        }
        for &sa in &mmi2_sas {
            prog.push(mmi(1, 2, dst, sa, 0x09));
            prog.push(mmi(3, dst, 3, 0x13, 0x09));
            dst = if dst == 27 { 4 } else { dst + 1 };
        }
        for &sa in &mmi3_sas {
            prog.push(mmi(1, 2, dst, sa, 0x29));
            prog.push(mmi(3, dst, 3, 0x13, 0x09));
            dst = if dst == 27 { 4 } else { dst + 1 };
        }
        for &(funct, sa) in &shift_ops {
            prog.push(mmi(0, 1, dst, sa, funct));
            prog.push(mmi(3, dst, 3, 0x13, 0x09));
            dst = if dst == 27 { 4 } else { dst + 1 };
        }
        prog.push(0x1000_FFFF); // beq $0, $0, -1
        prog.push(0x0000_0000); // nop

        let pairs: &[(u128, u128)] = &[
            (
                0x8000_7FFF_FF00_00FF_8080_7F7F_0001_FFFFu128,
                0x7FFF_8000_0100_FF01_807F_7F80_FFFF_0001u128,
            ),
            (
                0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210u128,
                0x8000_0000_7FFF_FFFF_FFFF_FFFF_0000_0000u128,
            ),
        ];

        let mut bus_i = TestBus::new();
        let mut bus_j = TestBus::new();
        bus_i.write_words(0x0010_0000, &prog);
        bus_j.write_words(0x0010_0000, &prog);
        let mut jit = EeJit::new().expect("EeJit initializes");

        for &(a, b) in pairs {
            let mut ee_i = Ee::new();
            ee_i.pc = 0x0010_0000;
            ee_i.next_pc = 0x0010_0004;
            ee_i.gpr[1] = Reg128::from_u128(a);
            ee_i.gpr[2] = Reg128::from_u128(b);
            let mut ee_j = ee_i.clone();

            let limit = (prog.len() as u64) + 20;
            while ee_i.at < limit {
                ee_i.step(&mut bus_i);
            }
            let _ = jit.run_slice(&mut ee_j, limit, u32::MAX, u32::MAX, &mut bus_j, |_, _| limit);

            for r in 0..32usize {
                assert_eq!(
                    ee_j.gpr[r], ee_i.gpr[r],
                    "MMI GPR ${r} mismatch for a=0x{a:032x}, b=0x{b:032x}"
                );
            }
            assert_eq!(jit.stats().interp_steps, 0);
        }
    }

    #[test]
    fn jit_two_level_smc_ignores_same_page_data_writes_and_catches_code_writes() {
        let i_ins = |opc: u32, rs: u32, rt: u32, imm: i16| -> u32 {
            (opc << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
        };

        // Phase 1: code lives at 0x0010_0000..0x0010_0040 (page 0x100); stores write
        // to 0x0010_0800..0x0010_0830 on the SAME 4 KiB page (0x100) using SB/SH/SW/SD/SQ/SWL/SWR.
        // The 2-level exact-word SMC bitmap must trigger ZERO smc_hits and ZERO invalidations.
        let prog_same_page_data = [
            i_ins(0x0F, 0, 1, 0x0010), // $1 = 0x0010_0000 (same page as code!)
            i_ins(0x09, 0, 2, 0x1234), // $2 = 0x1234
            i_ins(0x28, 1, 2, 0x0800), // SB $2, 0x800($1)
            i_ins(0x29, 1, 2, 0x0802), // SH $2, 0x802($1)
            i_ins(0x2B, 1, 2, 0x0804), // SW $2, 0x804($1)
            i_ins(0x3F, 1, 2, 0x0808), // SD $2, 0x808($1)
            i_ins(0x1F, 1, 2, 0x0810), // SQ $2, 0x810($1)
            i_ins(0x2A, 1, 2, 0x0823), // SWL $2, 0x823($1)
            i_ins(0x2E, 1, 2, 0x0824), // SWR $2, 0x824($1)
            0x1000_FFFF,               // beq $0, $0, -1
            0x0000_0000,               // nop
        ];
        let mut bus_i = TestBus::new();
        let mut bus_j = TestBus::new();
        bus_i.write_words(0x0010_0000, &prog_same_page_data);
        bus_j.write_words(0x0010_0000, &prog_same_page_data);

        let mut ee_i = Ee::new();
        ee_i.pc = 0x0010_0000;
        ee_i.next_pc = 0x0010_0004;
        let mut ee_j = ee_i.clone();
        while ee_i.at < 40 {
            ee_i.step(&mut bus_i);
        }
        let mut jit = EeJit::new().expect("EeJit initializes");
        let _ = jit.run_slice(&mut ee_j, 40, u32::MAX, u32::MAX, &mut bus_j, |_, _| 40);

        assert_eq!(
            jit.stats().smc_hits,
            0,
            "same-page data stores must not trigger false SMC hits"
        );
        assert_eq!(
            jit.stats().page_invalidations,
            0,
            "same-page data stores must not invalidate compiled code"
        );
        assert_eq!(&bus_j.ram[0x0010_0800..0x0010_0830], &bus_i.ram[0x0010_0800..0x0010_0830]);

        // Phase 2: 8-byte SD straddling into a compiled code word (at target - 4) MUST
        // catch the upper 4 bytes hitting compiled code and invalidate cleanly!
        let mut bus2_i = TestBus::new();
        let mut bus2_j = TestBus::new();
        let caller = [
            0x0C04_0401, // 00: jal 0x0010_1004 (call callee at +4 on page 0x101)
            0x0000_0000, // 04: nop
            // Build 64-bit value in $3 whose UPPER 32 bits are `addiu $4, $4, 77` (0x2484_004D)
            // and store with SD to 0x0010_1000 so bytes [4..8] overwrite callee[0x1004]!
            i_ins(0x0F, 0, 1, 0x0010), // $1 = 0x0010_0000
            i_ins(0x0F, 0, 3, 0x2484), // $3 = 0x2484_0000
            i_ins(0x0D, 3, 3, 0x004D), // $3 = 0x2484_004D
            0x0003_183C,               // DSLL32 $3, $3, 0 ($3 = 0x2484_004D_0000_0000)
            i_ins(0x3F, 1, 3, 0x1000), // SD $3, 0x1000($1) -> upper word hits 0x0010_1004!
            0x0C04_0401,               // jal 0x0010_1004 (must see modified +77!)
            0x0000_0000,               // nop
            0x1000_FFFF,               // beq $0, $0, -1
            0x0000_0000,               // nop
        ];
        let callee = [
            0x2484_0005, // 0x0010_1004: addiu $4, $4, 5
            0x03E0_0008, // 0x0010_1008: jr $ra
            0x0000_0000, // 0x0010_100C: nop
        ];
        bus2_i.write_words(0x0010_0000, &caller);
        bus2_i.write_words(0x0010_1004, &callee);
        bus2_j.write_words(0x0010_0000, &caller);
        bus2_j.write_words(0x0010_1004, &callee);

        let mut ee2_i = Ee::new();
        ee2_i.pc = 0x0010_0000;
        ee2_i.next_pc = 0x0010_0004;
        let mut ee2_j = ee2_i.clone();
        while ee2_i.at < 60 {
            ee2_i.step(&mut bus2_i);
        }
        let mut jit2 = EeJit::new().expect("EeJit initializes");
        let _ = jit2.run_slice(&mut ee2_j, 60, u32::MAX, u32::MAX, &mut bus2_j, |_, _| 60);

        assert_eq!(ee2_j.gpr[4].lo_u64(), 82, "expected 5 + 77 after straddling SD SMC");
        assert_eq!(ee2_j.gpr[4].lo_u64(), ee2_i.gpr[4].lo_u64());
        assert!(jit2.stats().smc_hits >= 1);
        assert!(jit2.stats().page_invalidations >= 1);
    }

    const MFC0: u32 = 0x4000_0000;
    const MTC0: u32 = 0x4080_0000;

    /// An `MFC0` or `MTC0` word for GPR `rt` and COP0 register `rd`.
    fn cop0_move(form: u32, rt: u32, rd: u8) -> u32 {
        form | (rt << 16) | (u32::from(rd) << 11)
    }

    /// Kernel code with a system call handler that returns behind the `SYSCALL`, and
    /// a loop at `0x1000` that makes system calls and turns interrupts off and on.
    fn system_call_program(bus: &mut TestBus) {
        const NOP: u32 = 0;
        bus.write_words(
            0x180,
            &[
                cop0_move(MFC0, 26, cop0_reg::EPC),
                0x275A_0004, // addiu $k0, $k0, 4
                cop0_move(MTC0, 26, cop0_reg::EPC),
                0x2442_0001, // addiu $v0, $v0, 1
                0x4200_0018, // eret
                NOP,
            ],
        );
        // Interrupt vector: count it, mask interrupts in the returned-to Status.
        bus.write_words(
            0x200,
            &[
                0x24A5_0001,                          // addiu $a1, $a1, 1
                cop0_move(MTC0, 9, cop0_reg::STATUS), // EXL = 1, IM = 0
                0x4200_0018,                          // eret
                NOP,
            ],
        );
        bus.write_words(
            0x1000,
            &[
                0x0000_000C, // syscall
                0x2463_0003, // addiu $v1, $v1, 3
                cop0_move(MTC0, 8, cop0_reg::STATUS),
                0x0000_000C, // syscall
                cop0_move(MFC0, 10, cop0_reg::STATUS),
                cop0_move(MTC0, 11, cop0_reg::STATUS),
                0x0062_2021, // addu $a0, $v1, $v0
                0x1000_FFF8, // b 0x1000
                NOP,
            ],
        );
    }

    fn assert_same_processor(j: &Ee, i: &Ee, what: &str) {
        assert_eq!((j.at, j.pc, j.next_pc), (i.at, i.pc, i.next_pc), "position: {what}");
        assert_eq!(j.gpr, i.gpr, "GPRs: {what}");
        assert_eq!(j.cop0, i.cop0, "COP0: {what}");
    }

    #[test]
    fn jit_system_instructions_match_interpreter_at_every_stop() {
        use ps2_ee::cop0::pccr;
        let user = status::KSU_MASK & 0x10;
        let on = status::IE | status::EIE;
        // Status inside the loop, Status at its end, PCCR.
        let cases = [
            (on, on, 0),
            (status::CU0 | status::CU1 | user, status::CU0, 0),
            // Counting by mode: event 1 in kernel, exception and user mode.
            (status::CU0 | user, on, pccr::CTE | 0x0000_003E),
            // `MFC0` in user mode without `CU0` faults into the handler.
            (user, on, 0),
            // `ERL` is left to the interpreter.
            (status::ERL, 0, 0),
        ];
        for (n, (inside, end, perf)) in cases.into_iter().enumerate() {
            let mut start = Ee::new();
            start.cop0.status = on;
            start.cop0.perf = perf;
            start.pc = 0x8000_1000;
            start.next_pc = 0x8000_1004;
            start.gpr[8] = Reg128::from_u64(u64::from(inside));
            start.gpr[11] = Reg128::from_u64(u64::from(end));
            for cycles in (1..80).chain([1000, 1013]) {
                let (mut bus_i, mut bus_j) = (TestBus::new(), TestBus::new());
                system_call_program(&mut bus_i);
                system_call_program(&mut bus_j);
                let (mut i, mut j) = (start.clone(), start.clone());
                let mut jit = EeJit::new().expect("EeJit initializes");
                i.run_slice(cycles, u32::MAX, u32::MAX, &mut bus_i, |_, _| cycles);
                jit.run_slice(&mut j, cycles, u32::MAX, u32::MAX, &mut bus_j, |_, _| cycles);
                assert_same_processor(&j, &i, &format!("case {n}, {cycles} cycles"));
            }
        }
    }

    /// The kernel's copy of a thread's frame, stopped at every cycle of it, and in every case
    /// that is not a plain copy within RAM.
    #[test]
    fn the_copy_of_a_frame_matches_the_interpreter() {
        let mut jit = EeJit::new().expect("EeJit initializes");
        let (mut ram_i, mut ram_j) = (TestBus::new(), TestBus::new());
        let mut run = |to: u64, from: u64, end: u64, limits: &[Cycle]| {
            let mut start = Ee::new();
            start.cop0.status = 0;
            crate::random_tests::map_memory(&mut start);
            start.pc = 0x8000_1000;
            start.next_pc = 0x8000_1004;
            start.gpr[8] = Reg128::from_u64(to);
            start.gpr[10] = Reg128::from_u64(from);
            start.gpr[11] = Reg128::from_u64(end);
            for &cycles in limits {
                jit.invalidate_all();
                for ram in [&mut ram_i, &mut ram_j] {
                    for place in [0, from, to] {
                        let page = (place as usize % RAM_LEN) & !0xFFF;
                        ram.ram[page.saturating_sub(4096)..(page + 8192).min(RAM_LEN)].fill(0);
                    }
                    for n in 0..512 {
                        ram.write_words(
                            (from as u32).wrapping_add(n * 4),
                            &[n.wrapping_mul(0x0123_4567)],
                        );
                    }
                    // Leads into the loop, and out of it to: addiu $20, $20, 1; beq $0, $0, -1
                    ram.write_words(0x1000, &[0x2673_0001, 0x1000_0001, 0]);
                    ram.write_words(0x100C, &FRAME_COPY);
                    ram.write_words(0x1024, &[0x2694_0001, 0x1000_FFFF, 0]);
                }
                let (mut i, mut j) = (start.clone(), start.clone());
                i.run_slice(cycles, u32::MAX, u32::MAX, &mut ram_i, |_, _| cycles);
                jit.run_slice(&mut j, cycles, u32::MAX, u32::MAX, &mut ram_j, |_, _| cycles);
                let what = format!("{from:X} to {to:X}, end {end:X}, {cycles} cycles");
                assert_same_processor(&j, &i, &what);
                assert!(jit.cached_fast_flags & FAST_KUSEG_RAM != 0, "the copy is recognised");
                assert!(*ram_i.ram == *ram_j.ram, "RAM: {what}");
            }
        };
        let (from, to) = (0xFFFF_FFFF_8001_9000, 0x0123_4560);
        // Stopped at every cycle of a short copy, and here and there in a frame's.
        run(to, from, from + 72, &(1..60).collect::<Vec<_>>());
        run(to, from, from + 640, &[99, 100, 101, 102, 103, 104, 105, 482, 483, 484, 485, 1000]);
        for length in [8, 16, 24, 1024, 1032, 1040, 2048] {
            run(to, from, from + length, &[3000]);
        }
        // Source and target overlap.
        let near = [-24_i64, -16, -8, 0, 8, 16, 24, 632];
        for by in near {
            run(from.wrapping_add_signed(by), from, from + 640, &[1000]);
        }
        // Across a page, in the page of the loop, over the loop, at the end of RAM, and in the
        // scratchpad and in RAM without the cache.
        let last = RAM_LEN as u64 - 640;
        for to in [0x0123_4F00, 0x1400, 0x0E00, 0x0FF0, last, 0x7000_0000, 0x2012_3000] {
            run(to, from, from + 640, &[250, 1000]);
        }
        run(to, 0xFFFF_FFFF_8000_0000 + last, 0xFFFF_FFFF_8000_0000 + last + 632, &[1000]);
        // Out of RAM at its end.
        run(to, 0xFFFF_FFFF_8000_0000 + last, 0xFFFF_FFFF_8000_0000 + last + 1000, &[1000]);
        run(0xFFFF_FFFF_8000_0000 + last, from, from + 1000, &[1000]);
        // An end that is never met: not a multiple of 8 away, or with another high half.
        for end in [from + 60, (from + 640) & 0xFFFF_FFFF, from + 640 - (1 << 40)] {
            run(to, from, end, &[1000]);
        }
    }

    #[test]
    fn jit_runs_system_calls_without_the_interpreter() {
        let mut bus = TestBus::new();
        system_call_program(&mut bus);
        let mut ee = Ee::new();
        ee.cop0.status = 0;
        ee.pc = 0x8000_1000;
        ee.next_pc = 0x8000_1004;
        let mut jit = EeJit::new().expect("EeJit initializes");
        jit.run_slice(&mut ee, 100_000, u32::MAX, u32::MAX, &mut bus, |_, _| 100_000);
        assert!(ee.gpr[2].lo_u64() > 5_000, "system calls ran");
        let stats = jit.stats();
        assert_eq!(stats.exit_interp_step, 0);
        assert!(stats.interp_steps < 64, "only the end of the slice: {}", stats.interp_steps);
    }

    #[test]
    fn jit_takes_an_interrupt_where_a_status_write_or_eret_enables_it() {
        let on = status::IE | status::EIE | 0x0000_0400;
        for (start_status, inside) in [
            (0, on),               // MTC0 Status enables it
            (on | status::EXL, 0), // ERET enables it
        ] {
            for cycles in 1..60 {
                let (mut bus_i, mut bus_j) = (TestBus::new(), TestBus::new());
                let mut i = Ee::new();
                system_call_program(&mut bus_i);
                system_call_program(&mut bus_j);
                i.cop0.status = start_status;
                i.cop0.epc = 0x8000_1004;
                i.cop0.set_int0(true);
                i.gpr[8] = Reg128::from_u64(u64::from(inside));
                i.gpr[9] = Reg128::from_u64(u64::from(status::EXL));
                let pc = if start_status == 0 { 0x8000_1000 } else { 0x8000_0190 };
                i.pc = pc;
                i.next_pc = pc + 4;
                let mut j = i.clone();
                let mut jit = EeJit::new().expect("EeJit initializes");
                i.run_slice(cycles, u32::MAX, u32::MAX, &mut bus_i, |_, _| cycles);
                jit.run_slice(&mut j, cycles, u32::MAX, u32::MAX, &mut bus_j, |_, _| cycles);
                assert_same_processor(&j, &i, &format!("inside {inside:x}, {cycles} cycles"));
                assert!(cycles < 40 || i.gpr[5].lo_u64() >= 1, "the interrupt was taken");
            }
        }
    }

    #[test]
    fn cop2_runs_in_compiled_code_as_far_as_vu0_allows() {
        let cop2 = |fields: u32| (0x12 << 26) | fields;
        let program = [
            // Only a microprogram can change what these use: CFC2 of vi0 and vi12, VMAXi.
            cop2(0x02 << 21 | 1 << 16),
            cop2(0x02 << 21 | 2 << 16 | 12 << 11 | 1),
            cop2(1 << 25 | 0xF << 21 | 1 << 11 | 6 << 6 | 0x1D),
            // Flags: CFC2 of CLIP and MAC, VCLIP.
            cop2(0x02 << 21 | 3 << 16 | 18 << 11),
            cop2(0x02 << 21 | 4 << 16 | 17 << 11),
            cop2(1 << 25 | 0xE << 21 | 2 << 16 | 1 << 11 | 7 << 6 | 0x3F),
            // Q: CFC2 of it, VWAITQ.
            cop2(0x02 << 21 | 6 << 16 | 22 << 11),
            cop2(1 << 25 | 0x0E << 6 | 0x3F),
            // Both: CFC2 and CTC2 of Status. The FMAC: VMUL, VMULq, VADDAq, VSUB, of which
            // two read Q.
            cop2(0x02 << 21 | 5 << 16 | 16 << 11),
            cop2(0x06 << 21 | 6 << 16 | 16 << 11),
            cop2(1 << 25 | 0xF << 21 | 2 << 16 | 1 << 11 | 5 << 6 | 0x2A),
            cop2(1 << 25 | 0xF << 21 | 1 << 11 | 7 << 6 | 0x1C),
            cop2(1 << 25 | 0xF << 21 | 1 << 11 | 8 << 6 | 0x3C),
            cop2(1 << 25 | 0xF << 21 | 2 << 16 | 1 << 11 | 5 << 6 | 0x2C),
            0x1000_FFFF,
            0,
        ];
        for (busy, helper_calls) in [
            (0, 0),
            (VU0_DIVIDES, 6),
            (VU0_FLAGS_DUE, 5),
            (VU0_DIVIDES | VU0_FLAGS_DUE, 9),
            // On a mock bus that keeps `VU0_RUNS` permanently pinned, the 5
            // `sync_retry` macro ops (`VMAXi`, `VMUL`, `VMULq`, `VADDAq`,
            // `VSUB`) issue a `VNOP` drain probe before falling back to the op.
            (VU0_RUNS, 19),
        ] {
            let mut bus = Vu0MockBus::new();
            bus.busy = busy;
            bus.vi[12] = 0xFEDC;
            bus.clip = 0xFF12_3456;
            bus.mac = 0x8421;
            bus.write_words(0x1000, &program);
            let mut ee = Ee::new();
            ee.cop0.status = status::CU2;
            ee.pc = 0x8000_1000;
            ee.next_pc = 0x8000_1004;
            for r in &mut ee.gpr[1..5] {
                *r = Reg128::from_u128(u128::MAX);
            }
            let mut jit = EeJit::new().expect("EeJit initializes");
            jit.run_slice(&mut ee, 60, u32::MAX, u32::MAX, &mut bus, |_, _| 60);
            assert_eq!(bus.helper_calls, helper_calls, "busy {busy}");
            if busy == 0 {
                let got: Vec<u64> = (1..5).map(|i| ee.gpr[i].lo_u64()).collect();
                assert_eq!(got, [0, 0xFEDC, 0x0012_3456, 0x8421]);
                assert_eq!(ee.gpr[2].as_u128() >> 64, u128::from(u64::MAX));
            }
        }
    }

    #[test]
    fn compiled_vclip_is_the_interpreters() {
        let values = [
            0,
            0x8000_0000,
            1,
            0x807F_FFFF,
            0x0080_0000,
            0x3F80_0000,
            0xBF80_0000,
            0x3F80_0001,
            0xBF80_0001,
            0x7F7F_FFFF,
            0x7F80_0000,
            0xFF80_0000,
            0x7FFF_FFFF,
            0xFFFF_FFFF,
        ];
        let mut bus = Vu0MockBus::new();
        // VCLIPw.xyz vf1, vf2, and a loop.
        let clip = 0x12 << 26 | 1 << 25 | 0xE << 21 | 2 << 16 | 1 << 11 | 7 << 6 | 0x3F;
        bus.write_words(0x1000, &[clip, 0x1000_FFFF, 0]);
        let mut ee = Ee::new();
        ee.cop0.status = status::CU2;
        let mut jit = EeJit::new().expect("EeJit initializes");
        let mut expected = 0;
        for (i, &x) in values.iter().enumerate() {
            for (j, &w) in values.iter().enumerate() {
                bus.vf[1] = [x, values[(i + j) % 14], values[(i + 5 * j + 3) % 14], !0];
                bus.vf[2] = [!0, !0, !0, w];
                (ee.pc, ee.next_pc) = (0x8000_1000, 0x8000_1004);
                ee.in_delay_slot = false;
                let end = ee.at + 400;
                jit.run_slice(&mut ee, end, u32::MAX, u32::MAX, &mut bus, |_, _| end);
                expected = (expected << 6 | ps2_vu::float::clip_flags(bus.vf[1], w)) & 0xFF_FFFF;
                assert_eq!(bus.clip, expected, "{:08X?} against {w:08X}", bus.vf[1]);
            }
        }
        assert_eq!(bus.helper_calls, 0);
    }

    #[test]
    fn jit_stops_at_a_deadline_that_a_cop2_instruction_moved() {
        let mut bus = Vu0MockBus::new();
        // VCALLMS 0, then a loop that never leaves compiled code by itself.
        bus.write_words(0x1000, &[0x4A00_0038, 0x2442_0001, 0x1000_FFFE, 0]);
        let mut ee = Ee::new();
        ee.cop0.status = status::CU2;
        let mut jit = EeJit::new().expect("EeJit initializes");
        // The first run compiles both blocks, so the second stays in them.
        for (start, deadline) in [(0, 500), (1_000, 1_500)] {
            bus.deadline = Cycle::MAX;
            bus.cop2_deadline = Some(deadline);
            ee.at = start;
            ee.cop0.timer.at = start;
            ee.pc = 0x8000_1000;
            ee.next_pc = 0x8000_1004;
            jit.run_slice(&mut ee, 100_000, u32::MAX, u32::MAX, &mut bus, |_, bus| bus.deadline);
            let latest = deadline + MAX_BLOCK_INSNS as u64;
            assert!((deadline..latest).contains(&ee.at), "stopped at {}", ee.at);
        }
        assert_eq!(bus.helper_calls, 2);
    }

    /// A `VCALLMS` that is put off runs with its own cycle when the slice ends, and one that
    /// brings the machine's deadline forward ends the slice there.
    #[test]
    fn a_vcallms_put_off_keeps_its_cycle_and_its_deadline() {
        for (slice, end) in [(500, 500), (5_000, 1_000)] {
            let mut bus = Vu0MockBus::new();
            bus.vu0_slice = slice;
            // addiu $2, $2, 1 twice, VCALLMS 0x40, then a loop.
            let words = [0x2442_0001, 0x2442_0001, 0x4A00_0238, 0x2442_0001, 0x1000_FFFE, 0];
            bus.write_words(0x1000, &words);
            let mut jit = EeJit::new().expect("EeJit initializes");
            // The first run compiles both blocks, so the second stays in them.
            for start in [0, 10_000] {
                bus.deadline = Cycle::MAX;
                let mut ee = Ee::new();
                ee.cop0.status = status::CU2;
                (ee.at, ee.cop0.timer.at) = (start, start);
                (ee.pc, ee.next_pc) = (0x8000_1000, 0x8000_1004);
                let target = start + 1_000;
                jit.run_slice(&mut ee, target, u32::MAX, u32::MAX, &mut bus, |_, b| b.deadline);
                assert_eq!(bus.vu0_calls.pop(), Some((0x40, start + 2)));
                let end = start + end;
                assert!((end..end + 10).contains(&ee.at), "stopped at {}", ee.at);
            }
            assert_eq!(bus.helper_calls, 0);
        }
    }

    #[test]
    fn fused_deferred_vcallms_and_cop2_preserves_deadline() {
        let mut bus = Vu0MockBus::new();
        bus.vu0_slice = 500;
        // VCALLMS 0x40, addiu $2, $2, 1, QMFC2.I $3, $vf01, loop.
        let qmfc2_i = (0x12u32 << 26) | (0x01 << 21) | (3 << 16) | (1 << 11) | 1;
        let words = [0x4A00_0238, 0x2442_0001, qmfc2_i, 0x2442_0001, 0x1000_FFFE, 0];
        bus.write_words(0x1000, &words);
        let mut jit = EeJit::new().expect("EeJit initializes");
        for start in [0, 10_000] {
            bus.deadline = Cycle::MAX;
            let mut ee = Ee::new();
            ee.cop0.status = status::CU2;
            (ee.at, ee.cop0.timer.at) = (start, start);
            (ee.pc, ee.next_pc) = (0x8000_1000, 0x8000_1004);
            let target = start + 1_000;
            jit.run_slice(&mut ee, target, u32::MAX, u32::MAX, &mut bus, |_, b| b.deadline);
            assert_eq!(bus.vu0_calls.pop(), Some((0x40, start)));
            // `VCALLMS` lowered the deadline to `start + vu0_slice`, and the fused
            // `QMFC2.I` path honors that exact deadline identically to non-deferred execution.
            let expected_end = start + 500;
            assert!((expected_end..expected_end + 10).contains(&ee.at), "stopped at {}", ee.at);
        }
    }

    #[test]
    fn jit_inline_sse2_vdiv_vsqrt_vrsqrt_and_vwaitq_match_reference() {
        // COP2 Special2 FDIV encoding:
        // op=0x12, CO=1 (bit 25), ftf (bits 24..23), fsf (bits 22..21),
        // ft (bits 20..16), fs (bits 15..11), op2_hi (bits 10..6), func=0x3C|op2_lo
        let mk_fdiv = |op2: u32, fs: u32, fsf: u32, ft: u32, ftf: u32| -> u32 {
            (0x12 << 26)
                | (1 << 25)
                | ((ftf & 3) << 23)
                | ((fsf & 3) << 21)
                | ((ft & 31) << 16)
                | ((fs & 31) << 11)
                | ((op2 >> 2) << 6)
                | (0x3C | (op2 & 3))
        };
        let vwaitq = mk_fdiv(0x3B, 0, 0, 0, 0);
        // VMULq.xyzw vf3, vf1, Q (dest=0xF, func=0x1C)
        let vmulq = (0x12 << 26) | (1 << 25) | (0x0F << 21) | (1 << 11) | (3 << 6) | 0x1C;
        // Jump to `0x8000_2000` (well past `STOP_PC_GUARD` so the block compiles in JIT).
        let stop_pc = 0x8000_2000u32;
        let jump_stop = 0x0800_0000 | ((stop_pc >> 2) & 0x03FF_FFFF);

        let mut bus = Vu0MockBus::new();
        bus.vu0_slice = 512;
        bus.deadline = Cycle::MAX;
        let mut jit = EeJit::new().expect("EeJit initializes");

        let cases: &[(u32, u32, u32, u64)] = &[
            (0x38, 3.5f32.to_bits(), 1.25f32.to_bits(), 7), // VDIV
            (0x38, (-7.25f32).to_bits(), 0.375f32.to_bits(), 7), // VDIV neg
            (0x39, 0, 17.75f32.to_bits(), 7),               // VSQRT
            (0x3A, 2.5f32.to_bits(), 9.25f32.to_bits(), 13), // VRSQRT
            (0x3A, (-5.0f32).to_bits(), 0.125f32.to_bits(), 13), // VRSQRT neg num
        ];

        for (idx, &(op2, num, den, latency)) in cases.iter().enumerate() {
            let base = 0x1000 + (idx as u32) * 0x40;
            let op = mk_fdiv(op2, 1, 0, 2, 1);
            // Issue FDIV, 2 NOPs, VWAITQ (stalls latency-3 cycles), VMULq, then jump to stop_pc.
            bus.write_words(base, &[op, 0, 0, vwaitq, vmulq, jump_stop, 0]);
            bus.vf[1] = [num, 2.0f32.to_bits(), 3.0f32.to_bits(), 4.0f32.to_bits()];
            bus.vf[2] = [0, den, 0, 0];
            bus.vf[3] = [0; 4];
            bus.q = 0xDEAD_BEEF;
            // Set current I/D (0x0030) and sticky IS/DS (0x0C00): inline commit must
            // clear 0x0030 while preserving 0x0C00.
            bus.status = 0x0C30;
            let mut ee = Ee::new();
            ee.cop0.status = status::CU2;
            ee.pc = 0x8000_0000 | base;
            ee.next_pc = ee.pc + 4;
            jit.run_slice(&mut ee, 200, stop_pc, u32::MAX, &mut bus, |_, b| b.deadline);

            let (expected_q, _) = match op2 {
                0x38 => ps2_vu::float::ps2_div(num, den),
                0x39 => ps2_vu::float::ps2_sqrt(den),
                _ => ps2_vu::float::ps2_rsqrt(num, den),
            };
            assert_eq!(
                bus.q, expected_q,
                "case {idx} op2={op2:#x} Q mismatch (ee.at={} ee.pc={:#x} helper_calls={} vf3={:08x?})",
                ee.at, ee.pc, bus.helper_calls, bus.vf[3]
            );
            assert_eq!(bus.status & 0x0C30, 0x0C00, "case {idx} status I/D flags");
            // 1 (op) + 2 (nops) + (latency - 3) stall + 1 (vwaitq) + 1 (vmulq) + 2 (j + nop) = latency + 4
            assert_eq!(ee.at, latency + 4, "case {idx} exact stall cycles");
            let expected_x = ps2_vu::float::ps2_mul(num, expected_q).0;
            assert_eq!(bus.vf[3][0], expected_x, "case {idx} VMULq result");
        }
        assert_eq!(bus.helper_calls, 0, "normal FDIV + VWAITQ + VMULq must stay 100% inline");

        // Edge cases (div by zero, negative sqrt, overflow) must fall back to helper.
        for (idx, &(op2, num, den)) in [
            (0x38u32, 1.0f32.to_bits(), 0.0f32.to_bits()),
            (0x39, 0, (-4.0f32).to_bits()),
            (0x38, 1e35f32.to_bits(), 1e-20f32.to_bits()),
        ]
        .iter()
        .enumerate()
        {
            let base = 0x1400 + (idx as u32) * 0x40;
            let op = mk_fdiv(op2, 1, 0, 2, 1);
            bus.write_words(base, &[op, jump_stop, 0]);
            bus.vf[1] = [num, 0, 0, 0];
            bus.vf[2] = [0, den, 0, 0];
            let before = bus.helper_calls;
            let mut ee = Ee::new();
            ee.cop0.status = status::CU2;
            ee.pc = 0x8000_0000 | base;
            ee.next_pc = ee.pc + 4;
            jit.run_slice(&mut ee, 200, stop_pc, u32::MAX, &mut bus, |_, b| b.deadline);
            assert_eq!(bus.helper_calls, before + 1, "edge case {idx} must hit helper");
        }
    }

    #[test]
    fn a_store_that_moves_the_deadline_leaves_only_when_it_has_come() {
        // The store sets the deadline to `ahead` cycles after it. Then a loop.
        let run = |compiled: bool, ahead: u32| {
            let mut bus = Vu0MockBus::new();
            bus.write_words(
                0x1000,
                &[
                    0x3C02_B000,         // lui   $2, 0xB000
                    0x3442_2000,         // ori   $2, $2, 0x2000
                    0x2403_0000 | ahead, // addiu $3, $0, ahead
                    0xAC43_0000,         // sw    $3, 0($2)
                    0x2484_0001,         // addiu $4, $4, 1
                    0x1000_FFFE,         // beq   $0, $0, -2
                    0x0000_0000,         // nop
                ],
            );
            let mut ee = Ee::new();
            ee.pc = 0x8000_1000;
            ee.next_pc = 0x8000_1004;
            let mut entries = 0;
            if compiled {
                let mut jit = EeJit::new().expect("EeJit initializes");
                jit.run_slice(&mut ee, 100_000, u32::MAX, u32::MAX, &mut bus, |_, b| b.deadline);
                entries = jit.stats().entries;
            } else {
                ee.run_slice(100_000, u32::MAX, u32::MAX, &mut bus, |_, b| b.deadline);
            }
            (ee.at, ee.gpr[4].lo, entries)
        };
        // The store is the fourth instruction, at cycle 3.
        assert_eq!(run(true, 1), (4, 0, 1));
        assert_eq!(run(false, 1).0, 4);
        for ahead in [2, 5, 500] {
            let (at, rounds, entries) = run(true, ahead);
            let latest = 3 + Cycle::from(ahead) + MAX_BLOCK_INSNS as u64;
            assert!((3 + Cycle::from(ahead)..latest).contains(&at), "{ahead}: stopped at {at}");
            assert_eq!(rounds, (at - 4) / 3 + u64::from((at - 4) % 3 != 0));
            assert!(entries <= 2, "{ahead}: {entries} entries");
        }
    }

    #[test]
    fn compiled_code_goes_on_when_dma_writes_ram_without_code() {
        let run = |compiled: bool, page: u32| {
            let mut bus = Vu0MockBus::new();
            bus.dma_page = Some(page);
            bus.write_words(
                0x1000,
                &[
                    0x3C02_B000, // lui   $2, 0xB000
                    0x3442_A000, // ori   $2, $2, 0xA000
                    0x8C43_0000, // lw    $3, 0($2)     loop:
                    0x2484_0001, // addiu $4, $4, 1     where DMA writes when page is 1
                    0x1000_FFFD, // beq   $0, $0, loop
                    0x0000_0000, // nop
                ],
            );
            let mut ee = Ee::new();
            ee.pc = 0x8000_1000;
            ee.next_pc = 0x8000_1004;
            let mut entries = 0;
            if compiled {
                let mut jit = EeJit::new().expect("EeJit initializes");
                jit.run_slice(&mut ee, 1_000, u32::MAX, u32::MAX, &mut bus, |_, _| 1_000);
                entries = jit.stats().entries;
            } else {
                ee.run_slice(1_000, u32::MAX, u32::MAX, &mut bus, |_, _| 1_000);
            }
            ((ee.at, ee.gpr), entries)
        };
        let (elsewhere, entries) = run(true, 0x800);
        assert!(elsewhere == run(false, 0x800).0);
        // 250 rounds, of which those before the end are one entry each.
        assert!((1..50).contains(&entries), "{entries} entries");
        assert!(run(true, 1).0 == run(false, 1).0);
    }

    #[test]
    fn scratchpad_dma_is_caught_up_at_the_accesses_and_nowhere_else() {
        let run = |compiled: bool, free_from: u32| {
            let mut bus = Vu0MockBus::new();
            bus.spr_free_from = free_from;
            bus.write_words(
                0x1000,
                &[
                    0x3C01_7000, // lui   $1, 0x7000
                    0x3C02_B000, // lui   $2, 0xB000
                    0x3442_D400, // ori   $2, $2, 0xD400
                    0x2405_0010, // addiu $5, $0, 16
                    0x8C26_0000, // lw    $6, 0($1)
                    0xAC40_0000, // sw    $0, 0($2)     starts the DMA
                    0x8C23_0000, // lw    $3, 0($1)     loop:
                    0x00C3_3021, // addu  $6, $6, $3
                    0xAC26_0010, // sw    $6, 16($1)
                    0x2484_0001, // addiu $4, $4, 1
                    0x1485_FFFB, // bne   $4, $5, loop
                    0x7827_0010, // lq    $7, 16($1)
                    0x1000_FFFF, // beq   $0, $0, -1
                    0x0000_0000, // nop
                ],
            );
            let mut ee = Ee::new();
            ee.cop0.status = 0;
            ee.cop0.entry_hi = 0x7000_0000;
            ee.cop0.entry_lo0 = 0x8000_0006; // S, D, V
            ee.cop0.entry_lo1 = 0x0000_0006;
            ee.cop0.tlbwi();
            ee.pc = 0x8000_1000;
            ee.next_pc = 0x8000_1004;
            if compiled {
                let mut jit = EeJit::new().expect("EeJit initializes");
                jit.run_slice(&mut ee, 1_000, u32::MAX, u32::MAX, &mut bus, |_, _| 1_000);
                assert!(jit.stats().interp_steps < 20, "{:?}", jit.stats());
            } else {
                ee.run_slice(1_000, u32::MAX, u32::MAX, &mut bus, |_, _| 1_000);
            }
            (bus.spr_caught_up_at, bus.scratchpad, ee.gpr)
        };
        let interpreter = run(false, u32::MAX);
        assert_eq!(interpreter.0.len(), 3 * 16);
        assert!(run(true, u32::MAX) == interpreter);
        // Two of the three accesses are to a quadword that DMA does not use.
        let compiled = run(true, 16);
        assert_eq!(compiled.0.len(), 16);
        assert!(compiled.1[4..] == interpreter.1[4..] && compiled.2 == interpreter.2);
    }

    #[test]
    fn ee_fast_math_cop1_cop2_dead_flags_self_loop_and_cycle_costs() {
        let cop2 = |raw: u32| (op::COP2 as u32) << 26 | (raw & 0x03FF_FFFF);
        let vmul = |fd: u32, fs: u32, ft: u32| {
            cop2(1 << 25 | 0xF << 21 | ft << 16 | fs << 11 | fd << 6 | 0x2A)
        };
        let vadd = |fd: u32, fs: u32, ft: u32| {
            cop2(1 << 25 | 0xF << 21 | ft << 16 | fs << 11 | fd << 6 | 0x28)
        };
        let vmula =
            |fs: u32, ft: u32| cop2(1 << 25 | 0xF << 21 | ft << 16 | fs << 11 | 0x0A << 6 | 0x3E);
        let vmadd = |fd: u32, fs: u32, ft: u32| {
            cop2(1 << 25 | 0xF << 21 | ft << 16 | fs << 11 | fd << 6 | 0x29)
        };
        let cfc2 = |rt: u32, rd: u32| cop2(0x02 << 21 | rt << 16 | rd << 11);
        let add_s = |fd: u32, fs: u32, ft: u32| {
            (op::COP1 as u32) << 26 | 0x10 << 21 | ft << 16 | fs << 11 | fd << 6
        };
        let mul_s = |fd: u32, fs: u32, ft: u32| {
            (op::COP1 as u32) << 26 | 0x10 << 21 | ft << 16 | fs << 11 | fd << 6 | 0x02
        };

        // Verify dead-flag analysis elides intermediate FMACs while preserving
        // flags before CFC2(17) and block exit.
        let sample = [
            vmul(3, 1, 2),  // 0: overwritten by [1] -> skip
            vadd(4, 3, 2),  // 1: read by CFC2(17) at [2] -> live!
            cfc2(8, 17),    // 2: reads MAC flags
            vmula(1, 2),    // 3: overwritten by [4] -> skip
            vmadd(5, 1, 2), // 4: live at block exit!
        ];
        assert_eq!(compute_cop2_skip_flags(&sample), (1 << 0) | (1 << 3));

        // Execute COP1 (incl. 0x7FFF_FFFF * 0.0 guard fallback) + COP2 + self-loop
        // under both exact and fast_math modes.
        let program = [
            mul_s(3, 1, 2), // 0: f3 = 0x7FFF_FFFF * 0.0 -> 0.0 via guard fallback
            add_s(4, 4, 5), // 1: f4 = f4 + f5
            vmul(3, 1, 2),  // 2: vf3 = vf1 * vf2 (dead flags)
            vadd(4, 3, 2),  // 3: vf4 = vf3 + vf2 (live for CFC2)
            cfc2(8, 17),    // 4: r8 = MAC flags of vf4
            vmula(1, 2),    // 5: ACC = vf1 * vf2 (dead flags)
            vmadd(5, 1, 2), // 6: vf5 = ACC + vf1 * vf2 (live at exit)
            // Self-loop with COP1 + COP2 (3 iterations: r1 = 3 -> 0)
            add_s(6, 6, 5), // 7: loop: f6 += f5
            vadd(6, 6, 1),  // 8: vf6 += vf1
            0x2421_FFFF,    // 9: addiu $1, $1, -1
            0x1420_FFFC,    // 10: bne $1, $0, loop
            0x0000_0000,    // 11: nop
            // Jump >256 bytes away so `STOP_PC_GUARD` doesn't force interpreter stepping.
            0x0800_0480, // 12: j 0x8000_1200
            0x0000_0000, // 13: nop
        ];

        let run_case = |fast_math: bool| {
            let mut bus = Vu0MockBus::new();
            bus.write_words(0x1000, &program);
            bus.write_words(0x1200, &[0x1000_FFFF, 0]);
            bus.vf[1] = [1.0f32.to_bits(), (-2.0f32).to_bits(), 0.0f32.to_bits(), 3.0f32.to_bits()];
            bus.vf[2] = [2.0f32.to_bits(), 2.0f32.to_bits(), 4.0f32.to_bits(), (-1.0f32).to_bits()];
            bus.vf[6] = [0; 4];
            let mut ee = Ee::new();
            ee.cop0.status = status::CU1 | status::CU2;
            ee.pc = 0x8000_1000;
            ee.next_pc = 0x8000_1004;
            ee.gpr[1] = Reg128::from_u64(3);
            ee.cop1.fpr[1] = 0x7FFF_FFFF;
            ee.cop1.fpr[2] = 0.0f32.to_bits();
            ee.cop1.fpr[4] = 1.5f32.to_bits();
            ee.cop1.fpr[5] = 2.25f32.to_bits();
            ee.cop1.fpr[6] = 0.0f32.to_bits();
            let mut jit = EeJit::new().expect("EeJit initializes");
            jit.set_fast_math(fast_math);
            assert_eq!(jit.fast_math(), fast_math);
            jit.run_slice(&mut ee, 200, 0x8000_1200, u32::MAX, &mut bus, |_, _| 200);
            assert!(jit.stats().blocks_compiled > 0, "program must run in compiled JIT blocks");
            (
                ee.at,
                ee.cop1.fpr[3],
                ee.cop1.fpr[4],
                ee.cop1.fpr[6],
                ee.gpr[8].lo_u64(),
                bus.vf[5],
                bus.vf[6],
                bus.mac,
            )
        };

        let exact = run_case(false);
        let fast = run_case(true);
        assert_eq!(fast.1, 0, "COP1 0x7FFF_FFFF * 0.0 must fall back to 0.0");
        assert_eq!(fast.2, exact.2, "COP1 ADD.S mismatch");
        assert_eq!(fast.3, exact.3, "COP1 self-loop ADD.S mismatch");
        assert_eq!(fast.4, exact.4, "mid-block CFC2(17) MAC flags must match");
        assert_eq!(fast.5, exact.5, "COP2 VMULA/VMADD result mismatch");
        assert_eq!(fast.6, exact.6, "COP2 self-loop VADD result mismatch");
        assert_eq!(fast.7, exact.7, "exit-live COP2 MAC flags must match");
        assert_eq!(
            fast.0, exact.0,
            "fast_math must preserve exact 1 cycle/insn timing ({} vs {})",
            fast.0, exact.0
        );
    }

    fn assert_ee_and_ram_identical(a: &Ee, ram_a: &[u8], b: &Ee, ram_b: &[u8], label: &str) {
        assert_eq!(a.at, b.at, "{label}: cycle mismatch");
        assert_eq!(a.pc, b.pc, "{label}: pc mismatch");
        assert_eq!(a.next_pc, b.next_pc, "{label}: next_pc mismatch");
        assert_eq!(a.in_delay_slot, b.in_delay_slot, "{label}: delay-slot mismatch");
        assert_eq!(a.gpr, b.gpr, "{label}: gpr mismatch");
        assert_eq!(
            (a.hi, a.lo, a.hi1, a.lo1, a.sa),
            (b.hi, b.lo, b.hi1, b.lo1, b.sa),
            "{label}: hi/lo/sa mismatch"
        );
        assert_eq!(a.cop0.timer.count, b.cop0.timer.count, "{label}: COP0.Count mismatch");
        assert_eq!(a.cop0.random, b.cop0.random, "{label}: COP0.Random mismatch");
        assert_eq!(a.cop0.status, b.cop0.status, "{label}: COP0.Status mismatch");
        assert_eq!(a.cop0.cause, b.cop0.cause, "{label}: COP0.Cause mismatch");
        assert!(ram_a == ram_b, "{label}: RAM mismatch");
    }

    #[test]
    fn invalidate_all_mid_run_matches_continuous_on_refused_group_and_smc_near_limit() {
        // Part 1: mid-block EXIT_REFUSED near a soft slice limit must finish the
        // original block instead of exiting run_slice early at the refused access.
        let worker = [
            0x2421_0001, // addiu $1, $1, 1
            0x2421_0001, // addiu $1, $1, 1
            0x2421_0001, // addiu $1, $1, 1
            0x2421_0001, // addiu $1, $1, 1
            0x8C82_0000, // lw    $2, 0($4)   (Group base $4 at cycles_before = 4)
            0x8C83_0004, // lw    $3, 4($4)
            0x00A2_2821, // addu  $5, $5, $2
            0x00A3_2821, // addu  $5, $5, $3
            0x03E0_0008, // jr    $31
            0x0000_0000, // nop
        ];
        let idle = [0x1000_FFFF, 0];
        let data = [0x1111_2222u32, 0x3333_4444];

        let mut bus_cont = TestBus::new();
        let mut bus_reload = TestBus::new();
        for bus in [&mut bus_cont, &mut bus_reload] {
            bus.write_words(0x0010_0000, &worker);
            bus.write_words(0x0010_0100, &idle);
            bus.write_words(0x0020_0000, &data);
        }

        let mut ee_cont = Ee::new();
        ee_cont.cop0.timer.compare = 0x1000_0000;
        let mut ee_reload = ee_cont.clone();
        let mut jit_cont = EeJit::new().expect("EeJit initializes");
        let mut jit_reload = EeJit::new().expect("EeJit initializes");

        // Warm up both caches so `worker` refuses the speculative $4 Group twice.
        for addr in [0x0020_0000u64, 0xFFFF_FFFF_8020_0000, 0x0020_0000] {
            for (ee, bus, jit) in [
                (&mut ee_cont, &mut bus_cont, &mut jit_cont),
                (&mut ee_reload, &mut bus_reload, &mut jit_reload),
            ] {
                ee.pc = 0x8010_0000;
                ee.next_pc = 0x8010_0004;
                ee.in_delay_slot = false;
                ee.gpr[4] = Reg128::from_u64(addr);
                ee.gpr[31] = Reg128::from_u64(0xFFFF_FFFF_8010_0100);
                let end = ee.at + 12;
                jit.run_slice(ee, end, u32::MAX, u32::MAX, bus, |_, _| end);
            }
        }
        assert!(jit_cont.stats().groups_refused >= 2);

        // Simulate savestate reload: clear all JIT state on `jit_reload`.
        jit_reload.invalidate_all();

        // First call after reload compiles `worker` with Group($4, RAM) on `jit_reload`.
        for (ee, bus, jit) in [
            (&mut ee_cont, &mut bus_cont, &mut jit_cont),
            (&mut ee_reload, &mut bus_reload, &mut jit_reload),
        ] {
            ee.pc = 0x8010_0000;
            ee.next_pc = 0x8010_0004;
            ee.in_delay_slot = false;
            ee.gpr[4] = Reg128::from_u64(0x0020_0000);
            ee.gpr[31] = Reg128::from_u64(0xFFFF_FFFF_8010_0100);
            let end = ee.at + 12;
            jit.run_slice(ee, end, u32::MAX, u32::MAX, bus, |_, _| end);
        }

        // Second call uses KSEG0 near a soft limit (`limit = start + 3`, `target = start + 1000`),
        // triggering mid-block EXIT_REFUSED at `start + 4 > limit` on `jit_reload` only.
        let refused_before = jit_reload.stats().groups_refused;
        for (ee, bus, jit) in [
            (&mut ee_cont, &mut bus_cont, &mut jit_cont),
            (&mut ee_reload, &mut bus_reload, &mut jit_reload),
        ] {
            ee.pc = 0x8010_0000;
            ee.next_pc = 0x8010_0004;
            ee.in_delay_slot = false;
            ee.gpr[4] = Reg128::from_u64(0xFFFF_FFFF_8020_0000);
            ee.gpr[31] = Reg128::from_u64(0xFFFF_FFFF_8010_0100);
            let soft_limit = ee.at + 3;
            let target = ee.at + 1_000;
            jit.run_slice(ee, target, u32::MAX, u32::MAX, bus, |_, _| soft_limit);
        }
        assert!(jit_reload.stats().groups_refused > refused_before);
        assert_ee_and_ram_identical(
            &ee_cont,
            &bus_cont.ram,
            &ee_reload,
            &bus_reload.ram,
            "EXIT_REFUSED",
        );

        // Part 2: mid-block EXIT_SMC on a stale code word near a soft slice limit
        // must finish the original block to match a freshly invalidated cache.
        let overlay_stub = [0x03E0_0008, 0];
        let writer = [
            0x2421_0001, // addiu $1, $1, 1
            0x2421_0001, // addiu $1, $1, 1
            0x2421_0001, // addiu $1, $1, 1
            0x2421_0001, // addiu $1, $1, 1
            0xAC82_0000, // sw    $2, 0($4)   (hits stale code word at 0x0010_2000)
            0x2421_0001, // addiu $1, $1, 1
            0x2421_0001, // addiu $1, $1, 1
            0x2421_0001, // addiu $1, $1, 1
            0x03E0_0008, // jr    $31
            0x0000_0000, // nop
        ];
        for bus in [&mut bus_cont, &mut bus_reload] {
            bus.write_words(0x0010_2000, &overlay_stub);
            bus.write_words(0x0010_3000, &writer);
        }
        for (ee, bus, jit) in [
            (&mut ee_cont, &mut bus_cont, &mut jit_cont),
            (&mut ee_reload, &mut bus_reload, &mut jit_reload),
        ] {
            ee.pc = 0x8010_2000;
            ee.next_pc = 0x8010_2004;
            ee.in_delay_slot = false;
            ee.gpr[31] = Reg128::from_u64(0xFFFF_FFFF_8010_0100);
            let end = ee.at + 4;
            jit.run_slice(ee, end, u32::MAX, u32::MAX, bus, |_, _| end);
        }

        // Reload clears `code_word_bitmap` on `jit_reload`, while `jit_cont` keeps 0x10_2000.
        jit_reload.invalidate_all();

        let smc_before_cont = jit_cont.stats().smc_hits;
        let smc_before_reload = jit_reload.stats().smc_hits;
        for (ee, bus, jit) in [
            (&mut ee_cont, &mut bus_cont, &mut jit_cont),
            (&mut ee_reload, &mut bus_reload, &mut jit_reload),
        ] {
            ee.pc = 0x8010_3000;
            ee.next_pc = 0x8010_3004;
            ee.in_delay_slot = false;
            ee.gpr[2] = Reg128::from_u64(0x1234_5678);
            ee.gpr[4] = Reg128::from_u64(0x0010_2000);
            ee.gpr[31] = Reg128::from_u64(0xFFFF_FFFF_8010_0100);
            let soft_limit = ee.at + 3;
            let target = ee.at + 1_000;
            jit.run_slice(ee, target, u32::MAX, u32::MAX, bus, |_, _| soft_limit);
        }
        assert!(jit_cont.stats().smc_hits > smc_before_cont);
        assert_eq!(jit_reload.stats().smc_hits, smc_before_reload);
        assert_ee_and_ram_identical(
            &ee_cont,
            &bus_cont.ram,
            &ee_reload,
            &bus_reload.ram,
            "EXIT_SMC",
        );
    }

    #[test]
    fn invalidate_all_mid_run_matches_continuous_on_poll_streak_ei_timer_and_vcallms() {
        // Part 1: poll_streak / poll_last_cycle must not carry across slice boundaries or reloads.
        let poll_prog = [
            0x3C01_B000, // lui   $1, 0xB000
            0x3421_F000, // ori   $1, $1, 0xF000 (phys 0x1000_F000 = INTC_STAT)
            0x8C22_0000, // lw    $2, 0($1)
            0x2463_0001, // addiu $3, $3, 1
            0x1040_FFFD, // beq   $2, $0, -3
            0x0000_0000, // nop
        ];
        let mut bus_cont = TestBus::new();
        let mut bus_reload = TestBus::new();
        bus_cont.write_words(0x0010_0000, &poll_prog);
        bus_reload.write_words(0x0010_0000, &poll_prog);

        let mut ee_cont = Ee::new();
        ee_cont.pc = 0x8010_0000;
        ee_cont.next_pc = 0x8010_0004;
        ee_cont.cop0.timer.compare = 0x1000_0000;
        let mut jit_cont = EeJit::new().expect("EeJit initializes");
        // Slice 1 ends after 2 poll reads (which previously left poll_streak == 2 in ctx).
        jit_cont.run_slice(&mut ee_cont, 10_000, u32::MAX, u32::MAX, &mut bus_cont, |_, _| 10);

        let mut ee_reload = ee_cont.clone();
        let mut jit_reload = EeJit::new().expect("EeJit initializes");
        jit_reload.invalidate_all();

        let soft_limit = ee_cont.at + 200;
        let target = ee_cont.at + 10_000;
        jit_cont
            .run_slice(&mut ee_cont, target, u32::MAX, u32::MAX, &mut bus_cont, |_, _| soft_limit);
        jit_reload.run_slice(
            &mut ee_reload,
            target,
            u32::MAX,
            u32::MAX,
            &mut bus_reload,
            |_, _| soft_limit,
        );
        assert_ee_and_ram_identical(
            &ee_cont,
            &bus_cont.ram,
            &ee_reload,
            &bus_reload.ram,
            "poll_streak",
        );

        // Part 2: EI with COP0 timer.pending == true must exit identically whether
        // the next block is chained (warm) or uncompiled (cold after invalidate_all).
        let ei_block = [
            0x4200_0038, // ei
            0x0804_0008, // j     0x8010_0020
            0x0000_0000, // nop
        ];
        let after_ei = [
            0x2442_0001, // addiu $2, $2, 1
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];
        let irq_handler = [
            0x2403_0077, // addiu $3, $0, 0x77
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];
        let mut bus_ei_cont = TestBus::new();
        let mut bus_ei_reload = TestBus::new();
        for bus in [&mut bus_ei_cont, &mut bus_ei_reload] {
            bus.write_words(0x0010_0000, &ei_block);
            bus.write_words(0x0010_0020, &after_ei);
            bus.write_words(0x0000_0200, &irq_handler);
        }
        let mut jit_ei_cont = EeJit::new().expect("EeJit initializes");
        let mut jit_ei_reload = EeJit::new().expect("EeJit initializes");
        // Warm up `jit_ei_cont` so `ei_block` chains directly to `after_ei` (budget > 64).
        let mut ee_warm = Ee::new();
        ee_warm.pc = 0x8010_0000;
        ee_warm.next_pc = 0x8010_0004;
        ee_warm.cop0.status = status::IE | status::IM_TIMER;
        ee_warm.cop0.timer.compare = 0x1000_0000;
        jit_ei_cont.run_slice(&mut ee_warm, 200, u32::MAX, u32::MAX, &mut bus_ei_cont, |_, _| 200);

        let mut ee_ei_cont = Ee::new();
        ee_ei_cont.pc = 0x8010_0000;
        ee_ei_cont.next_pc = 0x8010_0004;
        ee_ei_cont.cop0.status = status::IE | status::IM_TIMER;
        ee_ei_cont.cop0.timer.compare = 0x1000_0000;
        ee_ei_cont.cop0.timer.pending = true;
        let mut ee_ei_reload = ee_ei_cont.clone();
        jit_ei_reload.invalidate_all();

        jit_ei_cont.run_slice(
            &mut ee_ei_cont,
            200,
            u32::MAX,
            u32::MAX,
            &mut bus_ei_cont,
            |_, _| 200,
        );
        jit_ei_reload.run_slice(
            &mut ee_ei_reload,
            200,
            u32::MAX,
            u32::MAX,
            &mut bus_ei_reload,
            |_, _| 200,
        );
        assert_eq!(
            ee_ei_cont.gpr[2].lo_u64(),
            0,
            "EI must take pending COP0 timer IRQ before chaining"
        );
        assert_eq!(ee_ei_cont.gpr[3].lo_u64(), 0x77, "COP0 timer IRQ handler must execute");
        assert_ee_and_ram_identical(
            &ee_ei_cont,
            &bus_ei_cont.ram,
            &ee_ei_reload,
            &bus_ei_reload.ram,
            "EI timer.pending",
        );

        // Part 3: deferred VCALLMS followed by a chained idle self-loop must honor
        // the shortened `call_at + vu0_slice` deadline identically to EXIT_UNCOMPILED.
        let vcall_block = [
            0x4A00_0238, // vcallms 0x40
            0x0804_0004, // j       0x8010_0010
            0x0000_0000, // nop
        ];
        let idle = [0x1000_FFFF, 0];
        let mut bus_v_cont = Vu0MockBus::new();
        let mut bus_v_reload = Vu0MockBus::new();
        for bus in [&mut bus_v_cont, &mut bus_v_reload] {
            bus.vu0_slice = 200;
            bus.write_words(0x0010_0000, &vcall_block);
            bus.write_words(0x0010_0010, &idle);
        }
        let mut jit_v_cont = EeJit::new().expect("EeJit initializes");
        let mut jit_v_reload = EeJit::new().expect("EeJit initializes");
        // Warm up `jit_v_cont` so `vcall_block` chains directly to `idle`.
        let mut ee_vwarm = Ee::new();
        ee_vwarm.pc = 0x8010_0000;
        ee_vwarm.next_pc = 0x8010_0004;
        ee_vwarm.cop0.status = status::CU2;
        ee_vwarm.cop0.timer.compare = 0x1000_0000;
        bus_v_cont.deadline = Cycle::MAX;
        jit_v_cont.run_slice(&mut ee_vwarm, 1_000, u32::MAX, u32::MAX, &mut bus_v_cont, |_, b| {
            b.deadline
        });

        bus_v_cont.deadline = Cycle::MAX;
        bus_v_cont.vu0_calls.clear();
        bus_v_reload.deadline = Cycle::MAX;
        bus_v_reload.vu0_calls.clear();
        let mut ee_v_cont = Ee::new();
        (ee_v_cont.at, ee_v_cont.cop0.timer.at) = (10_000, 10_000);
        ee_v_cont.pc = 0x8010_0000;
        ee_v_cont.next_pc = 0x8010_0004;
        ee_v_cont.cop0.status = status::CU2;
        ee_v_cont.cop0.timer.compare = 0x1000_0000;
        let mut ee_v_reload = ee_v_cont.clone();
        jit_v_reload.invalidate_all();

        jit_v_cont.run_slice(
            &mut ee_v_cont,
            11_000,
            u32::MAX,
            u32::MAX,
            &mut bus_v_cont,
            |_, b| b.deadline,
        );
        jit_v_reload.run_slice(
            &mut ee_v_reload,
            11_000,
            u32::MAX,
            u32::MAX,
            &mut bus_v_reload,
            |_, b| b.deadline,
        );
        assert_eq!(
            ee_v_cont.at, 10_200,
            "chained idle loop after VCALLMS must stop at call_at + vu0_slice"
        );
        assert_ee_and_ram_identical(
            &ee_v_cont,
            &bus_v_cont.ram,
            &ee_v_reload,
            &bus_v_reload.ram,
            "VCALLMS + idle loop",
        );

        // Part 4: mid-block EXIT_REFUSED on a pollable EE status register must update
        // `poll_streak` identically to `jit_io_load_helper` across `invalidate_all()`.
        let refused_poll = [
            0x2463_0001, // addiu $3, $3, 1   (at = 0)
            0x8C82_0000, // lw    $2, 0($4)   (at = 1: Group base $4 -> EXIT_REFUSED on cold)
            0x8C85_0000, // lw    $5, 0($4)   (second access through $4 forms a bases::Group)
            0x1040_FFFC, // beq   $2, $0, -4  (loop back to 0x8010_0000)
            0x0000_0000, // nop
            0x1000_FFFF, // beq   $0, $0, -1  (exit idle when $2 != 0)
            0x0000_0000, // nop
        ];
        let mut bus_rp_cont = TestBus::new();
        let mut bus_rp_reload = TestBus::new();
        for bus in [&mut bus_rp_cont, &mut bus_rp_reload] {
            bus.write_words(0x0010_0000, &refused_poll);
            bus.write_words(0x0020_0000, &[1]);
        }

        let mut jit_rp_cont = EeJit::new().expect("EeJit initializes");
        let mut jit_rp_reload = EeJit::new().expect("EeJit initializes");

        // Warm up `jit_rp_cont`: compile with RAM ($4 = 0x20_0000), then refuse with I/O.
        for addr in [0x0020_0000u64, 0xFFFF_FFFF_B000_F000] {
            let mut ee_rp_warm = Ee::new();
            ee_rp_warm.pc = 0x8010_0000;
            ee_rp_warm.next_pc = 0x8010_0004;
            ee_rp_warm.gpr[4] = Reg128::from_u64(addr);
            ee_rp_warm.cop0.timer.compare = 0x1000_0000;
            jit_rp_cont.run_slice(
                &mut ee_rp_warm,
                10_000,
                u32::MAX,
                u32::MAX,
                &mut bus_rp_cont,
                |_, _| 200,
            );
        }
        assert!(jit_rp_cont.stats().groups_refused >= 1);

        // Simulate reload, then call once with RAM so `jit_rp_reload` speculates Group($4, RAM).
        jit_rp_reload.invalidate_all();
        let mut ee_rp_cont = Ee::new();
        ee_rp_cont.cop0.timer.compare = 0x1000_0000;
        let mut ee_rp_reload = ee_rp_cont.clone();
        for (ee, bus, jit) in [
            (&mut ee_rp_cont, &mut bus_rp_cont, &mut jit_rp_cont),
            (&mut ee_rp_reload, &mut bus_rp_reload, &mut jit_rp_reload),
        ] {
            ee.pc = 0x8010_0000;
            ee.next_pc = 0x8010_0004;
            ee.in_delay_slot = false;
            ee.gpr[4] = Reg128::from_u64(0x0020_0000);
            let end = ee.at + 8;
            jit.run_slice(ee, end, u32::MAX, u32::MAX, bus, |_, _| end);
        }

        // Poll INTC_STAT (`0xB000_F000`): `jit_rp_reload` hits EXIT_REFUSED at `at = 1`
        // and runs `finish_split_block`, matching `jit_rp_cont`'s `poll_streak` tracking.
        let refused_before = jit_rp_reload.stats().groups_refused;
        for (ee, bus, jit) in [
            (&mut ee_rp_cont, &mut bus_rp_cont, &mut jit_rp_cont),
            (&mut ee_rp_reload, &mut bus_rp_reload, &mut jit_rp_reload),
        ] {
            ee.pc = 0x8010_0000;
            ee.next_pc = 0x8010_0004;
            ee.in_delay_slot = false;
            ee.gpr[4] = Reg128::from_u64(0xFFFF_FFFF_B000_F000);
            let soft_limit = ee.at + 200;
            let target = ee.at + 10_000;
            jit.run_slice(ee, target, u32::MAX, u32::MAX, bus, |_, _| soft_limit);
        }
        assert!(jit_rp_reload.stats().groups_refused > refused_before);
        assert_ee_and_ram_identical(
            &ee_rp_cont,
            &bus_rp_cont.ram,
            &ee_rp_reload,
            &bus_rp_reload.ram,
            "refused poll_streak",
        );
    }

    #[test]
    fn jit_compiles_page_straddling_branch_and_invalidates_on_delay_slot_smc() {
        // Place a hot loop whose branch sits at the final word of page 0x100
        // (`0x0010_0FFC`) and whose delay slot sits at the first word of page
        // 0x101 (`0x0010_1000`).
        let mut bus_jit = TestBus::new();
        let mut bus_int = TestBus::new();
        for bus in [&mut bus_jit, &mut bus_int] {
            bus.write_words(
                0x0010_0FF8,
                &[
                    0x2421_FFFF, // 0x0010_0FF8: addiu $1, $1, -1
                    0x1420_FFFE, // 0x0010_0FFC: bne   $1, $0, -2 (-> 0x0010_0FF8)
                    0x2442_0003, // 0x0010_1000: addiu $2, $2, 3  (delay slot on next page)
                    0x1000_FFFF, // 0x0010_1004: beq   $0, $0, -1
                    0x0000_0000, // 0x0010_1008: nop
                ],
            );
        }

        let mut ee_jit = Ee::new();
        ee_jit.pc = 0x8010_0FF8;
        ee_jit.next_pc = 0x8010_0FFC;
        ee_jit.gpr[1] = Reg128::from_u64(50);
        let mut ee_int = ee_jit.clone();

        let mut jit = EeJit::new().expect("EeJit initializes");
        jit.run_slice(&mut ee_jit, 500, u32::MAX, u32::MAX, &mut bus_jit, |_, _| 500);
        while ee_int.at < ee_jit.at {
            ee_int.step(&mut bus_int);
        }

        assert_eq!(ee_jit.gpr[1].lo_u64(), 0);
        assert_eq!(ee_jit.gpr[2].lo_u64(), 150);
        assert_eq!(
            jit.stats().interp_steps,
            0,
            "page-straddling branch at 0x...FFC must compile without EXIT_INTERP_STEP"
        );
        assert_ee_and_ram_identical(
            &ee_jit,
            &bus_jit.ram,
            &ee_int,
            &bus_int.ram,
            "page-straddling branch initial run",
        );

        // Now self-modify the delay-slot word on page 0x101 (`0x0010_1000`) from
        // `addiu $2, $2, 3` to `addiu $2, $2, 7` via EE store and re-run the loop.
        let smc_prog = [
            0x3C08_8010, // lui   $8, 0x8010
            0x3508_1000, // ori   $8, $8, 0x1000
            0x3C09_2442, // lui   $9, 0x2442
            0x3529_0007, // ori   $9, $9, 0x0007  (addiu $2, $2, 7)
            0xAD09_0000, // sw    $9, 0($8)       (SMC write to delay-slot page)
            0x2401_000A, // addiu $1, $0, 10
            0x0804_03FE, // j     0x8010_0FF8
            0x0000_0000, // nop
        ];
        bus_jit.write_words(0x0010_2000, &smc_prog);
        bus_int.write_words(0x0010_2000, &smc_prog);

        for ee in [&mut ee_jit, &mut ee_int] {
            ee.pc = 0x8010_2000;
            ee.next_pc = 0x8010_2004;
            ee.in_delay_slot = false;
            ee.gpr[2] = Reg128::from_u64(0);
        }
        let target = ee_jit.at + 200;
        jit.run_slice(&mut ee_jit, target, u32::MAX, u32::MAX, &mut bus_jit, |_, _| target);
        while ee_int.at < ee_jit.at {
            ee_int.step(&mut bus_int);
        }

        assert_eq!(
            ee_jit.gpr[2].lo_u64(),
            70,
            "SMC write to delay-slot page 0x101 must invalidate straddling block on page 0x100"
        );
        assert_ee_and_ram_identical(
            &ee_jit,
            &bus_jit.ram,
            &ee_int,
            &bus_int.ram,
            "page-straddling branch after delay-slot SMC",
        );
    }

    #[test]
    fn fused_unaligned_pairs_on_scratchpad_and_uncached_ram_avoid_slow_exits() {
        let mut bus_jit = Vu0MockBus::new();
        let mut bus_int = Vu0MockBus::new();

        // Populate scratchpad (`0x7000_0000`) and KSEG1 uncached RAM (`0xA010_4000`)
        // with distinct unaligned byte patterns.
        for i in 0..64usize {
            let b = (0xA0u8).wrapping_add(i as u8);
            bus_jit.scratchpad[i] = b;
            bus_int.scratchpad[i] = b;
            let c = (0x30u8).wrapping_add(i as u8);
            bus_jit.ram[0x0010_4000 + i] = c;
            bus_int.ram[0x0010_4000 + i] = c;
        }

        let prog = [
            // Load 64-bit unaligned from scratchpad (`$a0 = 0x7000_0003`) via LDL+LDR,
            // store to scratchpad (`0x7000_0025`) via SDL+SDR.
            0x3C04_7000, // lui   $a0, 0x7000
            0x3484_0003, // ori   $a0, $a0, 0x0003
            0x6882_0007, // ldl   $v0, 7($a0)
            0x6C82_0000, // ldr   $v0, 0($a0)
            0xB082_0029, // sdl   $v0, 0x29($a0)  (dst = 0x7000_0025..0x2C)
            0xB482_0022, // sdr   $v0, 0x22($a0)
            // Load 64-bit unaligned from KSEG1 uncached RAM (`$a1 = 0xA010_4005`) via LDL+LDR,
            // store to KSEG1 uncached RAM (`0xA010_4023`) via SDL+SDR.
            0x3C05_A010, // lui   $a1, 0xA010
            0x34A5_4005, // ori   $a1, $a1, 0x4005
            0x68A3_0007, // ldl   $v1, 7($a1)
            0x6CA3_0000, // ldr   $v1, 0($a1)
            0xB0A3_0025, // sdl   $v1, 0x25($a1)  (dst = 0xA010_4023..0x2A)
            0xB4A3_001E, // sdr   $v1, 0x1E($a1)
            // Load/store 32-bit unaligned from scratchpad via LWL+LWR / SWL+SWR.
            0x8886_000B, // lwl   $a2, 0x0B($a0)
            0x9886_0008, // lwr   $a2, 0x08($a0)
            0xA886_0033, // swl   $a2, 0x33($a0)
            0xB886_0030, // swr   $a2, 0x30($a0)
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];
        bus_jit.write_words(0x0010_0000, &prog);
        bus_int.write_words(0x0010_0000, &prog);

        let mut ee_jit = Ee::new();
        ee_jit.pc = 0x8010_0000;
        ee_jit.next_pc = 0x8010_0004;
        // Enable KSEG0/KSEG1 + scratchpad fast path (Status.EXL=0, ERL=0, KSU=0 + SPR TLB).
        ee_jit.cop0.status = 0;
        ee_jit.cop0.entry_hi = 0x7000_0000;
        ee_jit.cop0.entry_lo0 = 0x8000_0006; // S, D, V
        ee_jit.cop0.entry_lo1 = 0x0000_0006;
        ee_jit.cop0.tlbwi();
        let mut ee_int = ee_jit.clone();

        let mut jit = EeJit::new().expect("EeJit initializes");
        jit.run_slice(&mut ee_jit, 200, u32::MAX, u32::MAX, &mut bus_jit, |_, _| 200);
        while ee_int.at < ee_jit.at {
            ee_int.step(&mut bus_int);
        }

        assert_eq!(
            jit.stats().exit_interp_step,
            0,
            "fused unaligned pairs on scratchpad and uncached RAM must not exit to interpreter"
        );
        assert_eq!(bus_jit.scratchpad, bus_int.scratchpad);
        assert_ee_and_ram_identical(
            &ee_jit,
            &bus_jit.ram,
            &ee_int,
            &bus_int.ram,
            "fused unaligned pairs on scratchpad and uncached RAM",
        );
    }
}
