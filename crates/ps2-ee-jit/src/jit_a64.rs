//! Native AArch64 + 128-bit NEON dynamic recompiler for the PlayStation 2
//! Emotion Engine (R5900).
//!
//! All `unsafe` code for AArch64 in `ps2-ee-jit` is isolated in this module:
//! - Entering compiled AArch64 machine code stored in `forge_jit_memory::CodeMemory`.
//! - Passing raw pointers to `Ee::gpr`, EE main RAM, EE scratchpad, and the
//!   dispatch table that stay valid for the synchronous duration of one
//!   [`EeJit::run_slice`] call.
#![allow(unsafe_code)]

use core::mem::offset_of;
use std::collections::HashMap;

use forge_jit_memory::{CodeMemory, FastmemGuard, FaultInfo};
use ps2_code_parts::{CodeParts, Dropped};
use ps2_ee::Ee;
use ps2_ee::cache::Caches;
use ps2_ee::cop0::{
    AccessKind, Cop0, Cop0Timer, ExcCode, Level1Kind, Privilege, Translation, pccr,
    reg as cop0_reg, status,
};
use ps2_ee::decode::{Word, decode_mmi, op, regimm, special};
use ps2_ee::mmi::MmiRegs;
use ps2_ee::reg::Reg128;
use ps2_types::Cycle;
use ps2_types::bus::{EeBus, VU0_DIVIDES, VU0_FLAGS_DUE, VU0_RUNS};
use ps2_types::map::SCRATCHPAD_LEN;
use ps2_types::sched::Timed;

use crate::JitStats;
use crate::a64::{
    Asm, Cond, Label, Reg, Shift, VReg, VecSize, encode_b_rel26, encode_logical_imm32,
};
use crate::bases::{self, Group, Region};
use crate::last_store::LastStore;
use crate::rounds::{Arrival, Rounds};
use crate::scratchpad::{self, IoOrScratchpad};

/// Size of EE Main RAM in bytes (32 MiB).
const RAM_LEN: usize = 32 * 1024 * 1024;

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
/// virtual, demand-paged).
const DISPATCH_LEN: usize = 1 << 20;
const DISPATCH_MASK: u32 = (DISPATCH_LEN as u32) - 1;

/// Number of 4 KiB pages in 32 MiB EE Main RAM (`8,192` pages = `128` x `u64`).
const RAM_PAGES: usize = RAM_LEN / 4096;
const CODE_BITMAP_WORDS: usize = RAM_PAGES / 64;
/// Number of `u64` words in the L2 4-byte-word code bitmap (`16` x `u64` per 4 KiB page).
const CODE_WORD_BITMAP_WORDS: usize = (RAM_LEN / 4) / 64;

/// Exit reasons written to [`JitContext::exit_reason`] before returning to Rust.
const EXIT_LIMIT: u32 = 0;
const EXIT_UNCOMPILED: u32 = 1;
const EXIT_NEAR_LIMIT: u32 = 2;
const EXIT_INTERP_STEP: u32 = 3;
const EXIT_SMC: u32 = 4;
const EXIT_REFUSED: u32 = 5;

const SYSTEM_GO_ON: u32 = 0;
const SYSTEM_INTERRUPT: u32 = 1;
const SYSTEM_INTERPRET: u32 = 2;
const COP0_ERET: u8 = 0x18;

/// Pinned callee-saved host registers across compiled blocks (AAPCS64):
/// - `X19`: `ctx` (`*mut JitContext`)
/// - `X20`: `gpr_ptr` (`*mut Reg128`)
/// - `X21`: `ram_ptr` (`*mut u8`)
/// - `X22`: `cycles` (`u64`)
/// - `X23`: `limit` (`u64`)
/// - `X24`: `dispatch_ptr` (`*const DispatchEntry`)
/// - `X25..=X28`: 4 callee-saved write-back MIPS GPR cache slots
///   (`X18` is NEVER touched: reserved platform register on macOS and Windows ARM64.)
const REG_CTX: Reg = Reg::X19;
const REG_GPR: Reg = Reg::X20;
const REG_RAM: Reg = Reg::X21;
const REG_CYC: Reg = Reg::X22;
const REG_LIM: Reg = Reg::X23;
const REG_DISP: Reg = Reg::X24;

/// Primary caller-saved scratch registers (never overlap `REG_*` or `ALLOC_REGS`).
const SCR0: Reg = Reg::X0;
const SCR1: Reg = Reg::X1;
const SCR2: Reg = Reg::X2;
const SCR3: Reg = Reg::X3;
const SCR4: Reg = Reg::X9;
const SCR5: Reg = Reg::X10;
const SCR_TARGET: Reg = Reg::X12;
const SCR_TMP: Reg = Reg::X16;
/// Scratch base register reserved exclusively for `EeFprAlloc` (`ctx.fpu_f_ptr`),
/// never clobbered by GPR/ALU/load/store scratch `SCR0..SCR5` or `SCR_TARGET`.
const SCR_FPR_BASE: Reg = Reg::X17;

/// Number of MIPS GPR cache slots:
/// - Slots `0..4`: callee-saved `X25..=X28` (survive all Rust helper `BLR` calls)
/// - Slots `4..13`: caller-saved `X4..=X8, X11, X13..=X15` (flushed/reloaded only on helper calls)
const MAX_ALLOC_SLOTS: usize = 13;
const CALLER_SAVED_SLOT_MASK: u16 = 0x1FF0;
const ALLOC_REGS: [Reg; MAX_ALLOC_SLOTS] = [
    Reg::X25,
    Reg::X26,
    Reg::X27,
    Reg::X28,
    Reg::X4,
    Reg::X5,
    Reg::X6,
    Reg::X7,
    Reg::X8,
    Reg::X11,
    Reg::X13,
    Reg::X14,
    Reg::X15,
];

const FAST_KUSEG_RAM: u8 = 0x01;
const FAST_UNCACHED_RAM: u8 = 0x02;
const FAST_KSEG_RAM: u8 = 0x04;
const FAST_ACCEL_RAM: u8 = 0x10;

/// Sorted mapping from one faulting fastmem `ldr`/`str` host PC to its in-block
/// cold recovery stub PC. Searched lock-free inside the Unix signal handler.
#[repr(C)]
#[derive(Clone, Copy)]
struct FaultEntry {
    fault_pc: usize,
    stub_pc: usize,
}

/// Unresolved fastmem fault site recorded during block emission.
#[derive(Clone, Copy)]
struct PendingFault {
    site_off: usize,
    stub_label: Label,
}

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

/// Shared control state pinned in `X19` while running compiled AArch64 code.
#[repr(C, align(16))]
struct JitContext {
    /// Precomputed 4-lane bitmasks indexed by VU0 `dest` (`0..=15`; bit 3=x..bit 0=w).
    lane_masks: [[u32; 4]; 16],
    /// Bitwise `0x7FFF_FFFF` x 4 (clear sign bit / `VABS`).
    abs_mask: [u32; 4],
    /// Bitwise `0x7F80_0000` x 4 (IEEE/PS2 exponent mask).
    exp_mask: [u32; 4],
    /// Maximum safe `|result|` (`0x7F7F_FFFE`, `< FLT_MAX`) for inline NEON FMAC.
    ovf_guard_max: [u32; 4],
    /// PS2 MAC lane weights `[8, 4, 2, 1]` (x=bit3, y=bit2, z=bit1, w=bit0) for `ADDV.4S`.
    mac_bit_weights: [u32; 4],
    /// PS2 `VCLIP` positive-lane weights `[1, 4, 16, 0]` (`+x`, `+y`, `+z`) for `ADDV.4S`.
    clip_pos_weights: [u32; 4],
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
    tmp_qword: [u32; 4],
    gpr_ptr: *mut Reg128,
    ram_ptr: *mut u8,
    arena_ptr: *mut u8,
    scratchpad_ptr: *mut u8,
    dispatch_ptr: *const DispatchEntry,
    code_word_bitmap_ptr: *const u64,
    code_pages_ptr: *const u8,
    code_mem_ptr: *mut CodeMemory,
    fault_table_ptr: *const FaultEntry,
    fault_table_len: usize,
    last_fault_pc: usize,
    last_fault_stub: usize,
    backpatch_helper: *const u8,
    exit_trampoline: *const u8,
    fpu_f_ptr: *mut u32,
    cop1_helper: *const u8,
    bus_ptr: *mut (),
    cop0_ptr: *mut Cop0,
    caches_ptr: *mut Caches,
    vu0_vf_ptr: *mut [u32; 4],
    vu0_vi_ptr: *mut u16,
    vu0_clip_ptr: *mut u32,
    vu0_acc_ptr: *mut [u32; 4],
    vu0_q_ptr: *mut u32,
    vu0_i_ptr: *mut u32,
    vu0_mac_ptr: *mut u16,
    vu0_status_ptr: *mut u16,
    cop2_helper: *const u8,
    lqc2_helper: *const u8,
    sqc2_helper: *const u8,
    io_load_helper: *const u8,
    io_store_helper: *const u8,
    mfc0_helper: *const u8,
    mmi_helper: *const u8,
    cache_helper: *const u8,
    system_helper: *const u8,
    cycles: u64,
    synced_cycles: u64,
    limit: u64,
    /// Unclamped slice deadline before a deferred `VCALLMS` temporarily clamps `limit`/`REG_LIM`.
    end: u64,
    stall_delta: u64,
    poll_last_cycle: u64,
    poll_phys: u32,
    poll_val: u32,
    poll_streak: u32,
    _poll_pad: u32,
    hi: u64,
    lo: u64,
    hi1: u64,
    lo1: u64,
    br_target: u32,
    pc: u32,
    next_pc: u32,
    exit_reason: u32,
    smc_phys: u32,
    refused_pc: u32,
    stop_pc0: u32,
    stop_pc1: u32,
    sa: u32,
    fcr31: u32,
    fpu_acc: u32,
    tmp_addr: u32,
    in_delay_slot: u8,
    fast_ram_flags: u8,
    cu1_enabled: u8,
    cu2_enabled: u8,
    exact_limit: u8,
    cpcond0: u8,
    cop0_usable: u8,
    ei_di_enabled: u8,
    vu0_busy: u8,
    vu0_call_due: u8,
    no_stop_pc: u8,
    _pad: [u8; 5],
    vu0_call_addr: u32,
    _vu0_call_pad: u32,
    vu0_call_at: u64,
    vu0_slice: u64,
    /// Precomputed `(cur_status | (cur_status << 6))` indexed by `mac_flags` (`0..256`).
    mac_to_status_lut: [u16; 256],
    /// 4 KiB physical RAM page bitmap marking pages that hold compiled blocks.
    code_page_bitmap: [u64; CODE_BITMAP_WORDS],
}

impl JitContext {
    /// Sets the flags that compiled code tests in place of `COP0.Status`.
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

    /// Brings `Random`, `Count`, and the performance counters up to `now`.
    fn sync_cop0(&mut self, cop0: &mut Cop0, now: Cycle) {
        let delta = now.saturating_sub(self.synced_cycles);
        if delta > 0 {
            cop0.tick_random_n(delta);
            cop0.timer.catch_up(now);
            cop0.tick_perf(delta as u32);
            self.synced_cycles = now;
        }
    }

    /// Starts any `VCALLMS` that compiled code put off before accessing the bus.
    #[inline]
    fn run_vu0_call<B: EeBus>(&mut self, bus: &mut B) {
        if self.vu0_call_due != 0 {
            self.vu0_call_due = 0;
            let called = bus.vu0_call(self.vu0_call_addr as u16, self.vu0_call_at);
            debug_assert!(called, "VU0 was free when compiled code put the call off");
            let d = bus.jit_signal_state().1;
            if d < self.end {
                self.end = d;
                self.limit = self.limit.min(d);
            }
        }
    }

    /// Refreshes cached VU0 register pointers and busy bitmask from `bus`.
    #[inline]
    fn sync_vu0_fast_ptrs<B: EeBus>(&mut self, bus: &mut B) {
        if let Some(r) = bus.vu0_regs_mut() {
            let vf = r.vf.as_mut_ptr();
            if self.vu0_vf_ptr != vf {
                self.vu0_vf_ptr = vf;
                self.vu0_vi_ptr = r.vi.as_mut_ptr();
                self.vu0_clip_ptr = r.clip;
                self.vu0_acc_ptr = r.acc;
                self.vu0_q_ptr = r.q;
                self.vu0_i_ptr = r.i;
                self.vu0_mac_ptr = r.mac;
                self.vu0_status_ptr = r.status;
            }
            self.vu0_busy = bus.vu0_busy();
            self.vu0_slice = bus.vu0_slice();
        } else {
            self.vu0_vf_ptr = core::ptr::null_mut();
            self.vu0_busy = VU0_RUNS;
        }
    }

    /// Fast in-slice refresh of `vu0_busy` when VU0 register pointers are already valid.
    #[inline(always)]
    fn sync_vu0_busy<B: EeBus>(&mut self, bus: &mut B) {
        self.vu0_busy = if self.vu0_vf_ptr.is_null() { VU0_RUNS } else { bus.vu0_busy() };
    }
}

const OFF_LANE_MASKS: u32 = offset_of!(JitContext, lane_masks) as u32;
const OFF_ABS_MASK: u32 = offset_of!(JitContext, abs_mask) as u32;
const OFF_EXP_MASK: u32 = offset_of!(JitContext, exp_mask) as u32;
const OFF_OVF_GUARD_MAX: u32 = offset_of!(JitContext, ovf_guard_max) as u32;
const OFF_MAC_BIT_WEIGHTS: u32 = offset_of!(JitContext, mac_bit_weights) as u32;
const _: () = {
    assert!(OFF_EXP_MASK == OFF_ABS_MASK + 16);
    assert!(OFF_MAC_BIT_WEIGHTS == OFF_OVF_GUARD_MAX + 16);
};

// Block-local caller-saved NEON registers caching hot COP2 vector constants.
const V_COP2_ABS: VReg = VReg::V28;
const V_COP2_EXP: VReg = VReg::V29;
const V_COP2_OVF: VReg = VReg::V30;
const V_COP2_MAC_W: VReg = VReg::V31;

#[inline]
fn emit_load_cop2_consts(a: &mut Asm) {
    a.ldp_q_imm(V_COP2_ABS, V_COP2_EXP, REG_CTX, OFF_ABS_MASK as i16);
    a.ldp_q_imm(V_COP2_OVF, V_COP2_MAC_W, REG_CTX, OFF_OVF_GUARD_MAX as i16);
}
const OFF_CLIP_POS_WEIGHTS: u32 = offset_of!(JitContext, clip_pos_weights) as u32;
const OFF_ITOF4_SCALE: u32 = offset_of!(JitContext, itof4_scale) as u32;
const OFF_ITOF12_SCALE: u32 = offset_of!(JitContext, itof12_scale) as u32;
const OFF_ITOF15_SCALE: u32 = offset_of!(JitContext, itof15_scale) as u32;
const OFF_FTOI4_SCALE: u32 = offset_of!(JitContext, ftoi4_scale) as u32;
const OFF_FTOI12_SCALE: u32 = offset_of!(JitContext, ftoi12_scale) as u32;
const OFF_FTOI15_SCALE: u32 = offset_of!(JitContext, ftoi15_scale) as u32;
const OFF_FTOI0_LIMIT: u32 = offset_of!(JitContext, ftoi0_limit) as u32;
const OFF_FTOI4_LIMIT: u32 = offset_of!(JitContext, ftoi4_limit) as u32;
const OFF_FTOI12_LIMIT: u32 = offset_of!(JitContext, ftoi12_limit) as u32;
const OFF_FTOI15_LIMIT: u32 = offset_of!(JitContext, ftoi15_limit) as u32;
const OFF_GPR_PTR: u32 = offset_of!(JitContext, gpr_ptr) as u32;
const OFF_RAM_PTR: u32 = offset_of!(JitContext, ram_ptr) as u32;
const OFF_ARENA_PTR: u32 = offset_of!(JitContext, arena_ptr) as u32;
const OFF_SCRATCHPAD_PTR: u32 = offset_of!(JitContext, scratchpad_ptr) as u32;
const OFF_DISPATCH_PTR: u32 = offset_of!(JitContext, dispatch_ptr) as u32;
const OFF_CODE_WORD_BITMAP_PTR: u32 = offset_of!(JitContext, code_word_bitmap_ptr) as u32;
const OFF_CODE_PAGES_PTR: u32 = offset_of!(JitContext, code_pages_ptr) as u32;
const OFF_LAST_FAULT_PC: u32 = offset_of!(JitContext, last_fault_pc) as u32;
const OFF_BACKPATCH_HELPER: u32 = offset_of!(JitContext, backpatch_helper) as u32;
const OFF_EXIT_TRAMPOLINE: u32 = offset_of!(JitContext, exit_trampoline) as u32;
const OFF_FPU_F_PTR: u32 = offset_of!(JitContext, fpu_f_ptr) as u32;
const OFF_COP1_HELPER: u32 = offset_of!(JitContext, cop1_helper) as u32;
const OFF_COP0_PTR: u32 = offset_of!(JitContext, cop0_ptr) as u32;
const OFF_VU0_VF_PTR: u32 = offset_of!(JitContext, vu0_vf_ptr) as u32;
const OFF_VU0_VI_PTR: u32 = offset_of!(JitContext, vu0_vi_ptr) as u32;
const OFF_VU0_CLIP_PTR: u32 = offset_of!(JitContext, vu0_clip_ptr) as u32;
const OFF_VU0_ACC_PTR: u32 = offset_of!(JitContext, vu0_acc_ptr) as u32;
const OFF_VU0_Q_PTR: u32 = offset_of!(JitContext, vu0_q_ptr) as u32;
const OFF_VU0_I_PTR: u32 = offset_of!(JitContext, vu0_i_ptr) as u32;
const OFF_VU0_MAC_PTR: u32 = offset_of!(JitContext, vu0_mac_ptr) as u32;
const OFF_VU0_STATUS_PTR: u32 = offset_of!(JitContext, vu0_status_ptr) as u32;
const OFF_COP2_HELPER: u32 = offset_of!(JitContext, cop2_helper) as u32;
const OFF_LQC2_HELPER: u32 = offset_of!(JitContext, lqc2_helper) as u32;
const OFF_SQC2_HELPER: u32 = offset_of!(JitContext, sqc2_helper) as u32;
const OFF_IO_LOAD_HELPER: u32 = offset_of!(JitContext, io_load_helper) as u32;
const OFF_IO_STORE_HELPER: u32 = offset_of!(JitContext, io_store_helper) as u32;
const OFF_MFC0_HELPER: u32 = offset_of!(JitContext, mfc0_helper) as u32;
const OFF_MMI_HELPER: u32 = offset_of!(JitContext, mmi_helper) as u32;
const OFF_CACHE_HELPER: u32 = offset_of!(JitContext, cache_helper) as u32;
const OFF_SYSTEM_HELPER: u32 = offset_of!(JitContext, system_helper) as u32;
const OFF_TMP_QWORD: u32 = offset_of!(JitContext, tmp_qword) as u32;
const OFF_CYCLES: u32 = offset_of!(JitContext, cycles) as u32;
const OFF_LIMIT: u32 = offset_of!(JitContext, limit) as u32;
const OFF_STALL_DELTA: u32 = offset_of!(JitContext, stall_delta) as u32;
const OFF_HI: u32 = offset_of!(JitContext, hi) as u32;
const OFF_LO: u32 = offset_of!(JitContext, lo) as u32;
const OFF_HI1: u32 = offset_of!(JitContext, hi1) as u32;
const OFF_LO1: u32 = offset_of!(JitContext, lo1) as u32;
const OFF_BR_TARGET: u32 = offset_of!(JitContext, br_target) as u32;
const OFF_PC: u32 = offset_of!(JitContext, pc) as u32;
const OFF_NEXT_PC: u32 = offset_of!(JitContext, next_pc) as u32;
const OFF_EXIT_REASON: u32 = offset_of!(JitContext, exit_reason) as u32;
const OFF_SMC_PHYS: u32 = offset_of!(JitContext, smc_phys) as u32;
const OFF_REFUSED_PC: u32 = offset_of!(JitContext, refused_pc) as u32;
const OFF_STOP_PC0: u32 = offset_of!(JitContext, stop_pc0) as u32;
const OFF_STOP_PC1: u32 = offset_of!(JitContext, stop_pc1) as u32;
const OFF_SA: u32 = offset_of!(JitContext, sa) as u32;
const OFF_FCR31: u32 = offset_of!(JitContext, fcr31) as u32;
const OFF_TMP_ADDR: u32 = offset_of!(JitContext, tmp_addr) as u32;
const OFF_IN_DELAY_SLOT: u32 = offset_of!(JitContext, in_delay_slot) as u32;
const OFF_FAST_RAM_FLAGS: u32 = offset_of!(JitContext, fast_ram_flags) as u32;
const OFF_CU1_ENABLED: u32 = offset_of!(JitContext, cu1_enabled) as u32;
const OFF_CU2_ENABLED: u32 = offset_of!(JitContext, cu2_enabled) as u32;
const OFF_CPCOND0: u32 = offset_of!(JitContext, cpcond0) as u32;
const OFF_COP0_USABLE: u32 = offset_of!(JitContext, cop0_usable) as u32;
const OFF_EI_DI_ENABLED: u32 = offset_of!(JitContext, ei_di_enabled) as u32;
const OFF_VU0_BUSY: u32 = offset_of!(JitContext, vu0_busy) as u32;
const OFF_VU0_CALL_DUE: u32 = offset_of!(JitContext, vu0_call_due) as u32;
const OFF_VU0_CALL_ADDR: u32 = offset_of!(JitContext, vu0_call_addr) as u32;
const OFF_VU0_CALL_AT: u32 = offset_of!(JitContext, vu0_call_at) as u32;
const OFF_VU0_SLICE: u32 = offset_of!(JitContext, vu0_slice) as u32;
const OFF_FPU_ACC: u32 = offset_of!(JitContext, fpu_acc) as u32;
const OFF_EXACT_LIMIT: u32 = offset_of!(JitContext, exact_limit) as u32;
const OFF_NO_STOP_PC: u32 = offset_of!(JitContext, no_stop_pc) as u32;
const OFF_MAC_TO_STATUS_LUT: u32 = offset_of!(JitContext, mac_to_status_lut) as u32;

const OFF_COP0_INDEX: u32 = offset_of!(Cop0, index) as u32;
const OFF_COP0_ENTRY_LO0: u32 = offset_of!(Cop0, entry_lo0) as u32;
const OFF_COP0_ENTRY_LO1: u32 = offset_of!(Cop0, entry_lo1) as u32;
const OFF_COP0_CONTEXT: u32 = offset_of!(Cop0, context) as u32;
const OFF_COP0_PAGE_MASK: u32 = offset_of!(Cop0, page_mask) as u32;
const OFF_COP0_WIRED: u32 = offset_of!(Cop0, wired) as u32;
const OFF_COP0_BAD_VADDR: u32 = offset_of!(Cop0, bad_vaddr) as u32;
const OFF_COP0_TIMER_AT: u32 = (offset_of!(Cop0, timer) + offset_of!(Cop0Timer, at)) as u32;
const OFF_COP0_TIMER_COUNT: u32 = (offset_of!(Cop0, timer) + offset_of!(Cop0Timer, count)) as u32;
const OFF_COP0_TIMER_COMPARE: u32 =
    (offset_of!(Cop0, timer) + offset_of!(Cop0Timer, compare)) as u32;
const OFF_COP0_TIMER_PENDING: u32 =
    (offset_of!(Cop0, timer) + offset_of!(Cop0Timer, pending)) as u32;
const OFF_COP0_ENTRY_HI: u32 = offset_of!(Cop0, entry_hi) as u32;
const OFF_COP0_STATUS: u32 = offset_of!(Cop0, status) as u32;
const OFF_COP0_CAUSE: u32 = offset_of!(Cop0, cause) as u32;
const OFF_COP0_EPC: u32 = offset_of!(Cop0, epc) as u32;
const OFF_COP0_PRID: u32 = offset_of!(Cop0, prid) as u32;
const OFF_COP0_CONFIG: u32 = offset_of!(Cop0, config) as u32;
const OFF_COP0_BAD_PADDR: u32 = offset_of!(Cop0, bad_paddr) as u32;
const OFF_COP0_DEBUG: u32 = offset_of!(Cop0, debug) as u32;
const OFF_COP0_TAG_LO: u32 = offset_of!(Cop0, tag_lo) as u32;
const OFF_COP0_TAG_HI: u32 = offset_of!(Cop0, tag_hi) as u32;
const OFF_COP0_ERROR_EPC: u32 = offset_of!(Cop0, error_epc) as u32;

#[inline]
const fn cop0_direct_field_offset(rd: u8) -> Option<u32> {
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

/// Byte offset of `gpr[idx].lo` relative to `REG_GPR` (`X20`).
#[inline(always)]
const fn gpr_lo(idx: usize) -> u32 {
    (idx * 16) as u32
}

/// Write-back intra-block and self-loop MIPS GPR register allocator using
/// callee-saved `[X25..=X28]` and caller-saved `[X4..=X8, X11, X13..=X15]`.
#[derive(Clone, Copy)]
struct EeRegAlloc {
    num_slots: usize,
    slot_gpr: [u8; MAX_ALLOC_SLOTS],
    gpr_slot: [u8; 32],
    valid_mask: u16,
    dirty_mask: u16,
    is_self_loop: bool,
    loop_dirty_mask: u16,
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
        let mut has_gpr_helper = false;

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
                    reads[rs] += 1;
                    base_uses[rs] += 1;
                    excluded[rt] = true;
                }
                op::LWC1 | op::SWC1 | op::LQC2 | op::SQC2 => {
                    reads[rs] += 1;
                    base_uses[rs] += 1;
                }
                op::REGIMM => {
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
                    0x10 | 0x12 => writes[rd] += 1,
                    0x11 | 0x13 => reads[rs] += 1,
                    0x1A | 0x1B => {
                        reads[rs] += 1;
                        reads[rt] += 1;
                    }
                    _ => {
                        excluded[rs] = true;
                        excluded[rt] = true;
                        excluded[rd] = true;
                        if !is_inline_neon_mmi(w) {
                            has_gpr_helper = true;
                        }
                    }
                },
                op::COP0 => {
                    if w.rs() == 0x00 {
                        writes[rt] += 1;
                    }
                }
                op::CACHE => {
                    reads[rs] += 1;
                    if !matches!(w.rt() as u8, 0x02 | 0x06 | 0x0A | 0x0C) {
                        has_gpr_helper = true;
                    }
                }
                op::COP1 => match w.rs() {
                    0x00 | 0x02 => writes[rt] += 1,
                    0x04 | 0x06 => reads[rt] += 1,
                    _ => {}
                },
                op::COP2 => {
                    if cop2_inline_unless(w.0).is_none() {
                        has_gpr_helper = true;
                    }
                    match w.rs() {
                        0x01 | 0x05 => excluded[rt] = true,
                        0x02 => writes[rt] += 1,
                        0x06 => reads[rt] += 1,
                        _ => {}
                    }
                }
                _ => {}
            }
        };

        for &raw in &words[..body_len] {
            scan_non_branch(Word(raw));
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
                op::JAL => writes[31] += 1,
                op::SPECIAL => {
                    reads[br.rs()] += 1;
                    if br.funct() == special::JALR {
                        writes[br.rd()] += 1;
                    }
                }
                _ => {}
            }
        }

        let is_self_loop = is_self_loop_candidate && !has_gpr_helper;
        let mut ra = Self::empty();
        ra.is_self_loop = is_self_loop;

        let mut picked = [false; 32];
        for slot in 0..MAX_ALLOC_SLOTS {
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
                ra.loop_dirty_mask |= 1u16 << slot;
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
    fn current_dirty_mask(&self) -> u16 {
        if self.is_self_loop { self.loop_dirty_mask } else { self.dirty_mask }
    }

    #[inline(always)]
    fn all_slots_mask(&self) -> u16 {
        ((1u32 << self.num_slots) - 1) as u16
    }

    fn preload_loop_entries(&mut self, a: &mut Asm) {
        if !self.is_self_loop || self.num_slots == 0 {
            return;
        }
        for s in 0..self.num_slots {
            a.ldr64_imm(ALLOC_REGS[s], REG_GPR, gpr_lo(self.slot_gpr[s] as usize));
        }
        self.valid_mask = self.all_slots_mask();
        self.dirty_mask = self.loop_dirty_mask;
    }

    #[inline]
    fn ensure_loaded(&mut self, a: &mut Asm, gpr: usize) -> Option<Reg> {
        let s = self.slot_of(gpr)?;
        let bit = 1u16 << s;
        if (self.valid_mask & bit) == 0 {
            a.ldr64_imm(ALLOC_REGS[s], REG_GPR, gpr_lo(gpr));
            self.valid_mask |= bit;
        }
        Some(ALLOC_REGS[s])
    }

    #[inline]
    fn mark_written(&mut self, gpr: usize) {
        if let Some(s) = self.slot_of(gpr) {
            let bit = 1u16 << s;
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
                a.mov_reg64(h, val);
            }
            self.mark_written(gpr);
        } else {
            a.str64_imm(val, REG_GPR, gpr_lo(gpr));
        }
    }

    #[inline]
    fn load_src64(&mut self, a: &mut Asm, gpr: usize, scratch: Reg) -> Reg {
        if gpr == 0 {
            Reg::Xzr
        } else if let Some(h) = self.ensure_loaded(a, gpr) {
            h
        } else {
            a.ldr64_imm(scratch, REG_GPR, gpr_lo(gpr));
            scratch
        }
    }

    #[inline]
    fn load_into_r32(&mut self, a: &mut Asm, dst: Reg, gpr: usize) {
        if gpr == 0 {
            a.movz32(dst, 0, 0);
        } else if let Some(h) = self.ensure_loaded(a, gpr) {
            if h != dst {
                a.mov_reg32(dst, h);
            }
        } else {
            a.ldr32_imm(dst, REG_GPR, gpr_lo(gpr));
        }
    }

    #[inline]
    fn write_imm_sext32(&mut self, a: &mut Asm, gpr: usize, imm: i32) {
        if gpr == 0 {
            return;
        }
        let dst = self.dest_reg_or(gpr, SCR0);
        a.mov_imm64(dst, i64::from(imm) as u64);
        self.commit_dest(a, gpr, dst);
    }

    fn emit_flush_mask(&self, a: &mut Asm, mask: u16) {
        if mask == 0 {
            return;
        }
        for s in 0..self.num_slots {
            if (mask & (1u16 << s)) != 0 {
                a.str64_imm(ALLOC_REGS[s], REG_GPR, gpr_lo(self.slot_gpr[s] as usize));
            }
        }
    }

    fn emit_reload_mask(&self, a: &mut Asm, mask: u16) {
        if mask == 0 {
            return;
        }
        for s in 0..self.num_slots {
            if (mask & (1u16 << s)) != 0 {
                a.ldr64_imm(ALLOC_REGS[s], REG_GPR, gpr_lo(self.slot_gpr[s] as usize));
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

/// Virtual FPR index representing COP1 `ACC` (`0..=31` are `$f0..=$f31`).
const FPR_ACC: usize = 32;
/// Number of caller-saved scalar FP cache slots (`V16..=V27`).
const MAX_FPR_SLOTS: usize = 12;
const FPR_ALLOC_REGS: [VReg; MAX_FPR_SLOTS] = [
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
];

/// Write-back intra-block and self-loop COP1 FPR + `ACC` register allocator in
/// unused caller-saved `V16..=V27` (zero trampoline save/restore overhead).
#[derive(Clone, Copy)]
struct EeFprAlloc {
    num_slots: usize,
    slot_fpr: [u8; MAX_FPR_SLOTS],
    fpr_slot: [u8; 33],
    valid_mask: u16,
    dirty_mask: u16,
    is_self_loop: bool,
    loop_dirty_mask: u16,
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
                fa.loop_dirty_mask |= 1u16 << slot;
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
    fn reg_of(&self, f: usize) -> Option<VReg> {
        self.slot_of(f).map(|s| FPR_ALLOC_REGS[s])
    }

    #[inline(always)]
    fn current_dirty_mask(&self) -> u16 {
        if self.is_self_loop { self.loop_dirty_mask } else { self.dirty_mask }
    }

    #[inline(always)]
    fn all_slots_mask(&self) -> u16 {
        ((1u32 << self.num_slots) - 1) as u16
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
    fn ensure_base(a: &mut Asm, base_loaded: &mut bool) {
        if !*base_loaded {
            a.ldr64_imm(SCR_FPR_BASE, REG_CTX, OFF_FPU_F_PTR);
            *base_loaded = true;
        }
    }

    #[inline]
    fn ensure_loaded_with_base(
        &mut self,
        a: &mut Asm,
        f: usize,
        base_loaded: &mut bool,
    ) -> Option<VReg> {
        let s = self.slot_of(f)?;
        let bit = 1u16 << s;
        let vf = FPR_ALLOC_REGS[s];
        if (self.valid_mask & bit) == 0 {
            if f == FPR_ACC {
                a.ldr_s_imm(vf, REG_CTX, OFF_FPU_ACC);
            } else {
                Self::ensure_base(a, base_loaded);
                a.ldr_s_imm(vf, SCR_FPR_BASE, (f as u32) * 4);
            }
            self.valid_mask |= bit;
        }
        Some(vf)
    }

    #[inline]
    fn ensure_loaded(&mut self, a: &mut Asm, f: usize) -> Option<VReg> {
        let mut base_loaded = false;
        self.ensure_loaded_with_base(a, f, &mut base_loaded)
    }

    #[inline]
    fn mark_written(&mut self, f: usize) {
        if let Some(s) = self.slot_of(f) {
            let bit = 1u16 << s;
            self.valid_mask |= bit;
            self.dirty_mask |= bit;
        }
    }

    #[inline]
    fn dest_reg_or(&self, f: usize, fallback: VReg) -> VReg {
        self.reg_of(f).unwrap_or(fallback)
    }

    #[inline]
    fn load_src_s_with_base(
        &mut self,
        a: &mut Asm,
        f: usize,
        scratch: VReg,
        base_loaded: &mut bool,
    ) -> VReg {
        if let Some(vf) = self.ensure_loaded_with_base(a, f, base_loaded) {
            vf
        } else if f == FPR_ACC {
            a.ldr_s_imm(scratch, REG_CTX, OFF_FPU_ACC);
            scratch
        } else {
            Self::ensure_base(a, base_loaded);
            a.ldr_s_imm(scratch, SCR_FPR_BASE, (f as u32) * 4);
            scratch
        }
    }

    #[inline]
    fn commit_dest_s_with_base(
        &mut self,
        a: &mut Asm,
        f: usize,
        val: VReg,
        base_loaded: &mut bool,
    ) {
        if let Some(vf) = self.reg_of(f) {
            if vf != val {
                a.fmov_s(vf, val);
            }
            self.mark_written(f);
        } else if f == FPR_ACC {
            a.str_s_imm(val, REG_CTX, OFF_FPU_ACC);
        } else {
            Self::ensure_base(a, base_loaded);
            a.str_s_imm(val, SCR_FPR_BASE, (f as u32) * 4);
        }
    }

    #[inline]
    fn load_into_w32_with_base(&mut self, a: &mut Asm, dst: Reg, f: usize, base_loaded: &mut bool) {
        if let Some(vf) = self.ensure_loaded_with_base(a, f, base_loaded) {
            a.fmov_s_to_w(dst, vf);
        } else if f == FPR_ACC {
            a.ldr32_imm(dst, REG_CTX, OFF_FPU_ACC);
        } else {
            Self::ensure_base(a, base_loaded);
            a.ldr32_imm(dst, SCR_FPR_BASE, (f as u32) * 4);
        }
    }

    /// Reads `f` into `dst` assuming any allocated slot for `f` was already loaded
    /// on the hot path (used in cold stubs where `ensure_loaded` already ran).
    #[inline]
    fn load_into_w32_assumed_valid_with_base(
        &self,
        a: &mut Asm,
        dst: Reg,
        f: usize,
        base_loaded: &mut bool,
    ) {
        if let Some(vf) = self.reg_of(f) {
            a.fmov_s_to_w(dst, vf);
        } else if f == FPR_ACC {
            a.ldr32_imm(dst, REG_CTX, OFF_FPU_ACC);
        } else {
            Self::ensure_base(a, base_loaded);
            a.ldr32_imm(dst, SCR_FPR_BASE, (f as u32) * 4);
        }
    }

    #[inline]
    fn load_into_w32_assumed_valid(&self, a: &mut Asm, dst: Reg, f: usize) {
        let mut base_loaded = false;
        self.load_into_w32_assumed_valid_with_base(a, dst, f, &mut base_loaded);
    }

    #[inline]
    fn store_from_w32_with_base(
        &mut self,
        a: &mut Asm,
        f: usize,
        val: Reg,
        base_loaded: &mut bool,
    ) {
        if let Some(vf) = self.reg_of(f) {
            a.fmov_w_to_s(vf, val);
            self.mark_written(f);
        } else if f == FPR_ACC {
            a.str32_imm(val, REG_CTX, OFF_FPU_ACC);
        } else {
            Self::ensure_base(a, base_loaded);
            a.str32_imm(val, SCR_FPR_BASE, (f as u32) * 4);
        }
    }

    #[inline]
    fn store_from_w32(&mut self, a: &mut Asm, f: usize, val: Reg) {
        let mut base_loaded = false;
        self.store_from_w32_with_base(a, f, val, &mut base_loaded);
    }

    fn emit_flush_mask(&self, a: &mut Asm, mask: u16) {
        if mask == 0 {
            return;
        }
        let mut base_loaded = false;
        for s in 0..self.num_slots {
            if (mask & (1u16 << s)) != 0 {
                let f = self.slot_fpr[s] as usize;
                if f == FPR_ACC {
                    a.str_s_imm(FPR_ALLOC_REGS[s], REG_CTX, OFF_FPU_ACC);
                } else {
                    if !base_loaded {
                        a.ldr64_imm(SCR_FPR_BASE, REG_CTX, OFF_FPU_F_PTR);
                        base_loaded = true;
                    }
                    a.str_s_imm(FPR_ALLOC_REGS[s], SCR_FPR_BASE, (f as u32) * 4);
                }
            }
        }
    }

    fn emit_reload_mask(&self, a: &mut Asm, mask: u16) {
        if mask == 0 {
            return;
        }
        let mut base_loaded = false;
        for s in 0..self.num_slots {
            if (mask & (1u16 << s)) != 0 {
                let f = self.slot_fpr[s] as usize;
                if f == FPR_ACC {
                    a.ldr_s_imm(FPR_ALLOC_REGS[s], REG_CTX, OFF_FPU_ACC);
                } else {
                    if !base_loaded {
                        a.ldr64_imm(SCR_FPR_BASE, REG_CTX, OFF_FPU_F_PTR);
                        base_loaded = true;
                    }
                    a.ldr_s_imm(FPR_ALLOC_REGS[s], SCR_FPR_BASE, (f as u32) * 4);
                }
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

/// Entry trampoline signature: `(ctx_ptr, block_code_ptr)`.
type EnterFn = unsafe extern "C" fn(*mut JitContext, *const u8);

/// One patchable direct `b rel26` link site recorded inside an assembled block.
struct PendingLink {
    site_off: usize,
    fallback_label: Label,
    target_pc: u32,
}

/// Installed direct `b rel26` caller site for O(1) linking/unlinking.
#[derive(Clone, Copy)]
struct LinkSite {
    site: *const u8,
    fallback: *const u8,
}

/// Deferred slow-path stub emitted after the block body.
struct SlowStub {
    label: Label,
    pc: u32,
    next_pc: u32,
    next_pc_from_br_target: bool,
    in_delay_slot: bool,
    cycles_before: u32,
    is_smc: bool,
    post_io_exit: bool,
    stall_limit_exit: bool,
    dirty_mask: u16,
    fpr_dirty_mask: u16,
}

/// Deferred cold memory translation stub (KSEG0/KSEG1/uncached/scratchpad/MMIO).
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
    cycles_before: u32,
    is_store: bool,
    dirty_mask: u16,
    reload_mask: u16,
    fpr_dirty_mask: u16,
    fpr_reload_mask: u16,
    reload_cop2_consts: bool,
}

/// Cold exit when a [`Group`]'s region, alignment, or code-page guard fails.
struct RefusedStub {
    label: Label,
    cycles_before: u32,
    dirty_mask: u16,
    fpr_dirty_mask: u16,
}

/// Cold I/O fallback for a scratchpad [`Group`] access while SPR DMA is active.
struct GroupIoStub {
    label: Label,
    lbl_done: Label,
    lbl_io_exit: Label,
    opc: u8,
    rt: usize,
    cycles_before: u32,
    is_store: bool,
    dirty_mask: u16,
    reload_mask: u16,
    fpr_dirty_mask: u16,
    fpr_reload_mask: u16,
    reload_cop2_consts: bool,
}

/// Out-of-line slow-path stub for an inlineable COP2 instruction (VU0 busy / exp==255).
struct Cop2ColdStub {
    label: Label,
    /// Optional busy-sync entry (`lbl_sync`, `lbl_inline_neon`, `sync_word`, `unless`, `reload_consts_before`)
    /// that drains VU0 via `VNOP`/`VWAITQ` and jumps back to the inline NEON path instead of
    /// executing the vector op in the Rust software float interpreter.
    sync_retry: Option<(Label, Label, u32, u8, bool)>,
    lbl_done: Label,
    slow_helper: Label,
    stall_limit: Label,
    word: u32,
    cycles_before: u32,
    dirty_before: u16,
    valid_after: u16,
    fpr_dirty_before: u16,
    fpr_valid_after: u16,
    reload_cop2_consts: bool,
}

/// Block-local invariant flags so repeated guards inside a block are emitted once.
/// Fastmem base-register group whose alignment and user-space range are verified
/// once at the first access in the group instead of per load/store.
#[derive(Clone, Copy)]
struct FastmemGroup {
    base: usize,
    align: u32,
    min_simm: i32,
    max_simm: i32,
    all: u64,
}

#[derive(Default)]
struct BlockGuards {
    /// Whether user addresses below [`RAM_LEN`] are RAM. A change drops all blocks.
    kuseg_ram: bool,
    /// Whether this block was compiled for kernel privilege (`KSEG0/1` reachable).
    is_kernel: bool,
    /// Whether hardware 4 GiB fastmem + `mprotect` SMC is active for this block.
    use_fastmem: bool,
    /// Base-register access groups hoisted to one test per group.
    groups: Vec<Group>,
    /// Fastmem alignment/range groups hoisted to one check per group.
    fastmem_groups: Vec<FastmemGroup>,
    /// Cold stubs for refused group guards.
    refused: Vec<RefusedStub>,
    /// Cold stubs for scratchpad group accesses during SPR DMA.
    group_io: Vec<GroupIoStub>,
    /// Fastmem faulting instruction sites collected while emitting this block.
    pending_faults: Vec<PendingFault>,
    /// Cold FPU edge-case stubs emitted at the end of the block.
    fpu_cold: Vec<FpuCold>,
    /// Cold COP2 slow-path stubs emitted at the end of the block.
    cop2_cold: Vec<Cop2ColdStub>,
    /// Whether fast approximate COP1/COP2 math is active for this block.
    fast_math: bool,
    /// Bitmask of instruction indices in the block whose COP2 FMAC MAC/Status flags are dead.
    cop2_skip_flags: u64,
    /// Bitmask of instruction indices in the block whose COP1 `FCR31_CAUSE_MASK` clear is dead.
    cop1_skip_fcr31_clear: u64,
    /// Bitmask of `ctx.vu0_busy` flags already verified to be zero at this point in the block.
    vu0_idle_mask: u8,
    /// Whether `V_COP2_ABS..=V_COP2_MAC_W` (`V28..=V31`) hold `ctx`'s COP2 constants.
    cop2_consts_loaded: bool,
    /// Per-block / self-loop COP1 FPR + `ACC` register allocator in `V16..=V27`.
    fpr: EeFprAlloc,
    cu1_checked: bool,
    cu2_checked: bool,
    cop0_checked: bool,
}

impl BlockGuards {
    /// The [`Group`] covering instruction `at`, if any.
    fn group(&self, at: u32) -> Option<Group> {
        self.groups.iter().find(|g| g.all & (1u64 << at) != 0).copied()
    }

    /// The [`FastmemGroup`] covering instruction `at`, if any.
    fn fastmem_group(&self, at: u32) -> Option<FastmemGroup> {
        self.fastmem_groups.iter().find(|g| g.all & (1u64 << at) != 0).copied()
    }
}

/// Native AArch64 dynamic recompiler for the PlayStation 2 Emotion Engine.
pub struct EeJit {
    code: CodeParts,
    enter_fn: EnterFn,
    exit_trampoline: *const u8,
    exit_interp_trampoline: *const u8,
    watch_trampoline: *const u8,
    dispatch: Vec<DispatchEntry>,
    code_word_bitmap: Vec<u64>,
    code_pages: Vec<u8>,
    page_slots: Vec<Vec<u32>>,
    /// Secondary physical pages (delay slot at `0x...000` for a branch at
    /// `0x...ffc`) mapped to `(dispatch_slot, start_pc)` for SMC/DMA invalidation.
    straddle_page_slots: HashMap<usize, Vec<(u32, u32)>>,
    incoming_links: HashMap<u32, Vec<LinkSite>>,
    /// Instructions whose group guess was refused, keyed by block start PC.
    refused: HashMap<u32, Vec<(u8, Option<Region>)>>,
    rounds: Rounds,
    /// Sorted fastmem fault table searched by the Unix signal handler.
    fault_table: Vec<FaultEntry>,
    /// Whether compiled blocks emit hardware fastmem accesses (`REG_RAM = arena_base`).
    use_fastmem: bool,
    /// Host page shift (`14` for 16 KiB Apple Silicon, `12` for 4 KiB Linux).
    host_page_shift: usize,
    /// Number of 4 KiB PS2 code pages inside each host page.
    host_page_code_count: Vec<u16>,
    /// Current OS `mprotect` read-only state per host page.
    host_page_is_ro: Vec<bool>,
    /// Host pages whose desired RO state may differ from `host_page_is_ro`.
    dirty_prot_pages: Vec<usize>,
    /// Currently enabled fastmem alias window mask (`KUSEG|UNCACHED|ACCEL|KSEG|SPR`).
    arena_window_mask: u8,
    /// Optional frame-scoped fastmem fault guard (dropped before `ctx`).
    active_fastmem_guard: Option<(*mut u8, FastmemGuard)>,
    ctx: Box<JitContext>,
    asm: Asm,
    cached_tlb_ctx: u64,
    cached_fast_flags: u8,
    has_uncached_blocks: bool,
    has_nonlinear_blocks: bool,
    compiled_no_stop_pc: bool,
    fast_math: bool,
    code_page_summary: [u64; 2],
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
    /// the AAPCS64 entry/exit trampolines.
    pub fn new() -> Result<Self, String> {
        Self::with_code_parts(CODE_PARTS, CODE_PART_BYTES)
    }

    /// The same, with `count` parts of `part_len` bytes for compiled code.
    pub(crate) fn with_code_parts(count: usize, part_len: usize) -> Result<Self, String> {
        let mut code = CodeParts::new(count, part_len)
            .map_err(|e| format!("forge-jit-memory allocation failed: {e}"))?;
        let mut asm = Asm::new();
        let (enter_fn, exit_trampoline, exit_interp_trampoline, watch_trampoline) =
            emit_trampolines(&mut code.memory, &mut asm)?;
        code.begin();

        let dispatch = vec![DispatchEntry::empty(exit_interp_trampoline); DISPATCH_LEN];
        let code_word_bitmap = vec![0u64; CODE_WORD_BITMAP_WORDS];
        let code_pages = vec![0u8; RAM_PAGES + 1];
        let mut ctx = Box::new(JitContext {
            lane_masks: build_vu_lane_masks(),
            abs_mask: [0x7FFF_FFFF; 4],
            exp_mask: [0x7F80_0000; 4],
            ovf_guard_max: [0x7F7F_FFFE; 4],
            mac_bit_weights: [8, 4, 2, 1],
            clip_pos_weights: [1, 4, 16, 0],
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
            tmp_qword: [0; 4],
            gpr_ptr: core::ptr::null_mut(),
            ram_ptr: core::ptr::null_mut(),
            arena_ptr: core::ptr::null_mut(),
            scratchpad_ptr: core::ptr::null_mut(),
            dispatch_ptr: dispatch.as_ptr(),
            code_word_bitmap_ptr: code_word_bitmap.as_ptr(),
            code_pages_ptr: code_pages.as_ptr(),
            code_mem_ptr: core::ptr::null_mut(),
            fault_table_ptr: core::ptr::null(),
            fault_table_len: 0,
            last_fault_pc: 0,
            last_fault_stub: 0,
            backpatch_helper: jit_backpatch_helper as *const () as *const u8,
            exit_trampoline,
            fpu_f_ptr: core::ptr::null_mut(),
            cop1_helper: jit_cop1_helper as *const () as *const u8,
            bus_ptr: core::ptr::null_mut(),
            cop0_ptr: core::ptr::null_mut(),
            caches_ptr: core::ptr::null_mut(),
            vu0_vf_ptr: core::ptr::null_mut(),
            vu0_vi_ptr: core::ptr::null_mut(),
            vu0_clip_ptr: core::ptr::null_mut(),
            vu0_acc_ptr: core::ptr::null_mut(),
            vu0_q_ptr: core::ptr::null_mut(),
            vu0_i_ptr: core::ptr::null_mut(),
            vu0_mac_ptr: core::ptr::null_mut(),
            vu0_status_ptr: core::ptr::null_mut(),
            cop2_helper: core::ptr::null(),
            lqc2_helper: core::ptr::null(),
            sqc2_helper: core::ptr::null(),
            io_load_helper: core::ptr::null(),
            io_store_helper: core::ptr::null(),
            mfc0_helper: jit_mfc0_helper as *const () as *const u8,
            mmi_helper: jit_mmi_helper as *const () as *const u8,
            cache_helper: jit_cache_helper as *const () as *const u8,
            system_helper: jit_system_helper as *const () as *const u8,
            cycles: 0,
            synced_cycles: 0,
            limit: 0,
            end: 0,
            stall_delta: 0,
            poll_last_cycle: 0,
            poll_phys: 0,
            poll_val: 0,
            poll_streak: 0,
            _poll_pad: 0,
            hi: 0,
            lo: 0,
            hi1: 0,
            lo1: 0,
            br_target: 0,
            pc: 0,
            next_pc: 0,
            exit_reason: EXIT_LIMIT,
            smc_phys: 0,
            refused_pc: 0,
            stop_pc0: u32::MAX,
            stop_pc1: u32::MAX,
            sa: 0,
            fcr31: 0,
            fpu_acc: 0,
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
            vu0_call_due: 0,
            no_stop_pc: 1,
            _pad: [0; 5],
            vu0_call_addr: 0,
            _vu0_call_pad: 0,
            vu0_call_at: 0,
            vu0_slice: 0,
            mac_to_status_lut: build_mac_to_status_lut(),
            code_page_bitmap: [0u64; CODE_BITMAP_WORDS],
        });
        ctx.dispatch_ptr = dispatch.as_ptr();
        ctx.code_word_bitmap_ptr = code_word_bitmap.as_ptr();
        ctx.code_pages_ptr = code_pages.as_ptr();

        Ok(Self {
            code,
            enter_fn,
            exit_trampoline,
            exit_interp_trampoline,
            watch_trampoline,
            dispatch,
            code_word_bitmap,
            code_pages,
            page_slots: vec![Vec::new(); RAM_PAGES],
            straddle_page_slots: HashMap::new(),
            incoming_links: HashMap::new(),
            refused: HashMap::new(),
            rounds: Rounds::new(),
            fault_table: Vec::new(),
            use_fastmem: false,
            host_page_shift: 12,
            host_page_code_count: Vec::new(),
            host_page_is_ro: Vec::new(),
            dirty_prot_pages: Vec::new(),
            arena_window_mask: 0x17,
            active_fastmem_guard: None,
            ctx,
            asm,
            cached_tlb_ctx: u64::MAX,
            cached_fast_flags: 0,
            has_uncached_blocks: false,
            has_nonlinear_blocks: false,
            compiled_no_stop_pc: true,
            fast_math: false,
            code_page_summary: [0; 2],
            stats: JitStats::default(),
        })
    }

    /// Returns diagnostic statistics accumulated by this JIT instance.
    #[must_use]
    pub const fn stats(&self) -> JitStats {
        let mut stats = self.stats;
        stats.rounds_proven = self.rounds.proven;
        stats.round_cycles = self.rounds.skipped;
        stats
    }

    /// Enables or disables fast approximate COP1/COP2 math (direct IEEE NEON +
    /// `exp == 255` guard and dead COP2 MAC/Status flag elimination).
    pub fn set_fast_math(&mut self, on: bool) {
        if self.fast_math != on {
            self.fast_math = on;
            self.invalidate_all();
        }
    }

    /// Returns whether fast approximate COP1/COP2 math is enabled.
    #[must_use]
    pub const fn fast_math(&self) -> bool {
        self.fast_math
    }

    /// Installs a frame-scoped fastmem `SIGSEGV` guard so repeated `run_slice`
    /// calls in a frame avoid per-slice TLS guard churn.
    pub fn begin_frame_fastmem(&mut self, arena_base: Option<*mut u8>) {
        if let Some(base) = arena_base {
            if self.active_fastmem_guard.as_ref().is_some_and(|(b, _)| *b == base) {
                return;
            }
            let ctx_guard_ptr: *mut () = (&raw mut *self.ctx).cast();
            // SAFETY: `self.ctx` is boxed at a stable heap address and declared
            // after `active_fastmem_guard` so the guard always drops before `ctx`.
            self.active_fastmem_guard =
                unsafe { FastmemGuard::enter(base, fastmem_fault_callback, ctx_guard_ptr).ok() }
                    .map(|g| (base, g));
        } else {
            self.active_fastmem_guard = None;
        }
    }

    /// Releases any active frame-scoped fastmem guard.
    pub fn end_frame_fastmem(&mut self) {
        self.active_fastmem_guard = None;
    }

    /// Executes `f` with hardware `VU_FPCR` (`DN|FZ|RTZ`) active on the current
    /// thread when `active` is `true`, restoring the host `FPCR` on exit or panic.
    pub fn with_vu_fpcr_scope<R>(active: bool, f: impl FnOnce() -> R) -> R {
        if !active {
            return f();
        }
        struct FpcrRestore(u64);
        impl Drop for FpcrRestore {
            #[inline]
            fn drop(&mut self) {
                // SAFETY: Restoring the thread's prior `FPCR` only affects local FP state.
                unsafe { core::arch::asm!("msr fpcr, {}", in(reg) self.0, options(nomem, nostack)) }
            }
        }
        let saved: u64;
        // SAFETY: Reading `FPCR` has no side effects.
        unsafe { core::arch::asm!("mrs {}, fpcr", out(reg) saved, options(nomem, nostack)) };
        let vu_fpcr = u64::from(VU_FPCR_HI16) << 16;
        if (saved as u32) != (vu_fpcr as u32) {
            // SAFETY: Switching `FPCR` to `DN|FZ|RTZ` is scoped by `FpcrRestore`.
            unsafe { core::arch::asm!("msr fpcr, {}", in(reg) vu_fpcr, options(nomem, nostack)) };
            let _restore = FpcrRestore(saved);
            f()
        } else {
            f()
        }
    }

    /// Enables or disables automatic wait-loop round skipping (used by tests).
    #[cfg(test)]
    pub fn set_skip_rounds(&mut self, on: bool) {
        self.rounds.enabled = on;
    }

    /// Whether the code of a dispatch entry is a block that others may jump to.
    fn is_block(&self, code: *const u8) -> bool {
        !code.is_null() && code != self.exit_interp_trampoline && code != self.watch_trampoline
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

    /// Links all waiting direct `b rel26` caller sites targeting `pc` to `code_ptr`.
    fn link_pc(&mut self, pc: u32, code_ptr: *const u8) {
        if let Some(waiters) = self.incoming_links.get(&pc) {
            for &ls in waiters {
                let rel = (code_ptr as isize) - (ls.site as isize);
                if let Some(word) = encode_b_rel26(rel) {
                    // SAFETY: Not executing compiled code; `ls.site` is in `self.code`.
                    unsafe {
                        let _ = self.code.memory.patch(ls.site, &word.to_le_bytes());
                    }
                }
            }
        }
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

    /// Discards all compiled blocks and resets the code cache.
    pub fn invalidate_all(&mut self) {
        self.code.memory.reset();
        let (enter_fn, exit_trampoline, exit_interp_trampoline, watch_trampoline) =
            emit_trampolines(&mut self.code.memory, &mut self.asm)
                .expect("trampolines fit in code cache");
        self.code.begin();
        self.enter_fn = enter_fn;
        self.exit_trampoline = exit_trampoline;
        self.exit_interp_trampoline = exit_interp_trampoline;
        self.watch_trampoline = watch_trampoline;
        self.ctx.exit_trampoline = exit_trampoline;
        self.dispatch.fill(DispatchEntry::empty(exit_interp_trampoline));
        for slots in &mut self.page_slots {
            slots.clear();
        }
        self.straddle_page_slots.clear();
        self.incoming_links.clear();
        self.refused.clear();
        self.rounds.clear();
        self.fault_table.clear();
        for (hp, cnt) in self.host_page_code_count.iter_mut().enumerate() {
            if *cnt != 0 {
                *cnt = 0;
                self.dirty_prot_pages.push(hp);
            }
        }
        for (w, bits) in self.ctx.code_page_bitmap.iter().enumerate() {
            let mut b = *bits;
            while b != 0 {
                let page = (w << 6) | (b.trailing_zeros() as usize);
                self.code_word_bitmap[page * 16..page * 16 + 16].fill(0);
                b &= b - 1;
            }
        }
        self.ctx.code_page_bitmap.fill(0);
        self.code_pages.fill(0);
        self.code_page_summary = [0; 2];
        self.cached_tlb_ctx = u64::MAX;
        self.has_uncached_blocks = false;
        self.has_nonlinear_blocks = false;
        self.stats.full_flushes += 1;
    }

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
        self.code_pages[page] = 0;
        if self.ctx.code_page_bitmap[word] == 0 {
            self.code_page_summary[word >> 6] &= !(1u64 << (word & 63));
        }
        if self.use_fastmem {
            let hp = (page << 12) >> self.host_page_shift;
            if let Some(cnt) = self.host_page_code_count.get_mut(hp) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.dirty_prot_pages.push(hp);
                }
            }
        }
        self.code_word_bitmap[page * 16..page * 16 + 16].fill(0);
        let mut slots = core::mem::take(&mut self.page_slots[page]);
        for &slot in &slots {
            let entry = self.dispatch[slot as usize];
            if (entry.page_and_len & 0xFFFF) as usize == page {
                self.dispatch[slot as usize] = DispatchEntry::empty(self.exit_interp_trampoline);
                if entry.pc != u32::MAX && entry.code != self.exit_interp_trampoline {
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
        self.fault_table.retain(|e| !old.contains(e.fault_pc as *const u8));
        self.stats.parts_dropped += 1;
    }

    /// Synchronizes hardware fastmem window protections (only when non-ERL TLB
    /// mappings actually change) and per-host-page `PROT_READ` SMC protections
    /// right before entering compiled AArch64 code.
    #[inline]
    fn sync_fastmem_state<B: EeBus>(&mut self, bus: &B, fast_flags: u8) {
        let mut want: u8 = 0;
        if (fast_flags & FAST_KUSEG_RAM) != 0 {
            want |= 1 << 0;
        }
        if (fast_flags & FAST_UNCACHED_RAM) != 0 {
            want |= 1 << 1;
        }
        if (fast_flags & FAST_ACCEL_RAM) != 0 {
            want |= 1 << 2;
        }
        // Bit 4 (`0x7000_0000` scratchpad) is always kept `PROT_NONE` in `want`
        // so SPR DMA bursts never trigger `mprotect`; scratchpad accesses backpatch
        // once to `lbl_spr`.
        let diff = want ^ self.arena_window_mask;
        if diff != 0 {
            let mut ram_enabled = false;
            if (diff & (1 << 0)) != 0 {
                let on = (want & (1 << 0)) != 0;
                bus.fastmem_set_window_prot(0x0000_0000, RAM_LEN, if on { 2 } else { 0 });
                ram_enabled |= on;
            }
            if (diff & (1 << 1)) != 0 {
                let on = (want & (1 << 1)) != 0;
                bus.fastmem_set_window_prot(0x2000_0000, RAM_LEN, if on { 2 } else { 0 });
                ram_enabled |= on;
            }
            if (diff & (1 << 2)) != 0 {
                let on = (want & (1 << 2)) != 0;
                // PS2 BIOS leaves 0x3000_0000..0x300F_FFFF unmapped (V = 0).
                bus.fastmem_set_window_prot(0x3000_0000, 0x0010_0000, 0);
                bus.fastmem_set_window_prot(
                    0x3010_0000,
                    RAM_LEN - 0x0010_0000,
                    if on { 2 } else { 0 },
                );
                ram_enabled |= on;
            }
            if (diff & (1 << 4)) != 0 {
                bus.fastmem_set_window_prot(0x7000_0000, SCRATCHPAD_LEN as usize, 0);
            }
            self.arena_window_mask = want;
            if ram_enabled {
                let pages_per_host = 1usize << (self.host_page_shift - 12);
                for (hp, &cnt) in self.host_page_code_count.iter().enumerate() {
                    if cnt > 0 {
                        bus.fastmem_protect_ram_page(hp * pages_per_host, true);
                        self.host_page_is_ro[hp] = true;
                    }
                }
            }
        }
        if !self.dirty_prot_pages.is_empty() {
            let pages_per_host = 1usize << (self.host_page_shift - 12);
            for hp in self.dirty_prot_pages.drain(..) {
                let want_ro = self.host_page_code_count[hp] > 0;
                if self.host_page_is_ro[hp] != want_ro {
                    bus.fastmem_protect_ram_page(hp * pages_per_host, want_ro);
                    self.host_page_is_ro[hp] = want_ro;
                }
            }
        }
    }

    fn unlink_pc(&mut self, pc: u32) {
        if let Some(sites) = self.incoming_links.get(&pc) {
            for &ls in sites {
                let rel = (ls.fallback as isize) - (ls.site as isize);
                if let Some(word) = encode_b_rel26(rel) {
                    // SAFETY: `EeJit` is not executing compiled code during invalidation,
                    // and `ls.site`/`ls.fallback` are valid 4-byte aligned pointers in `self.code`.
                    unsafe {
                        let _ = self.code.memory.patch(ls.site, &word.to_le_bytes());
                    }
                }
            }
        }
    }

    #[inline]
    fn flush_dma_dirty_pages<B: EeBus>(&mut self, bus: &mut B) {
        if !bus.has_dirty_ram_pages() {
            return;
        }
        let summary = bus.dirty_ram_summary();
        let overlap0 = summary[0] & self.code_page_summary[0];
        let overlap1 = summary[1] & self.code_page_summary[1];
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

    /// Invalidates any compiled blocks on 4 KiB pages marked dirty in `dirty`.
    pub fn invalidate_dirty_pages(&mut self, dirty: &[u64; CODE_BITMAP_WORDS]) {
        for (half, mut bits) in self.code_page_summary.into_iter().enumerate() {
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
        self.rounds.interrupted();
        let mut store = LastStore::default();
        ee.step_observed(bus, &mut store);
        self.stats.interp_steps += 1;
        if store.words().any(|w| (self.code_word_bitmap[w >> 6] >> (w & 63)) & 1 != 0) {
            self.invalidate_page(store.phys as usize >> 12);
        }
        self.flush_dma_dirty_pages(bus);
    }

    /// Runs the Emotion Engine using compiled AArch64 blocks up to `target` or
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

        self.sync_tlb_context(&ee.cop0);

        let no_stop_pc = stop_pc0 == u32::MAX && stop_pc1 == u32::MAX;
        if no_stop_pc != self.compiled_no_stop_pc {
            self.invalidate_all();
            self.compiled_no_stop_pc = no_stop_pc;
        }

        self.flush_dma_dirty_pages(bus);

        if ee.cop0.icache_enabled() || ee.cop0.dcache_enabled() || bus.fast_ram().is_none() {
            return ee.run_slice(target, stop_pc0, stop_pc1, bus, next_limit_and_sync);
        }

        let arena_base = bus.fastmem_arena_base().filter(|_| bus.fastmem_page_size() <= 4096);
        let want_fastmem = arena_base.is_some();
        if want_fastmem != self.use_fastmem {
            self.use_fastmem = want_fastmem;
            if want_fastmem {
                let ps = bus.fastmem_page_size().max(4096);
                self.host_page_shift = ps.trailing_zeros() as usize;
                let n_hp = RAM_LEN >> self.host_page_shift;
                self.host_page_code_count.clear();
                self.host_page_code_count.resize(n_hp, 0);
                self.host_page_is_ro.clear();
                self.host_page_is_ro.resize(n_hp, false);
                self.dirty_prot_pages.clear();
                self.arena_window_mask = 0x17;
            }
            self.invalidate_all();
        }

        {
            let ctx = &mut *self.ctx;
            let cop2_fn = jit_cop2_helper::<B> as *const () as *const u8;
            if ctx.cop2_helper != cop2_fn {
                ctx.cop2_helper = cop2_fn;
                ctx.lqc2_helper = jit_lqc2_helper::<B> as *const () as *const u8;
                ctx.sqc2_helper = jit_sqc2_helper::<B> as *const () as *const u8;
                ctx.io_load_helper = jit_io_load_helper::<B> as *const () as *const u8;
                ctx.io_store_helper = jit_io_store_helper::<B> as *const () as *const u8;
            }
            ctx.stop_pc0 = stop_pc0;
            ctx.stop_pc1 = stop_pc1;
            ctx.no_stop_pc = u8::from(no_stop_pc);
        }

        // Install the thread-local fastmem fault handler only if no matching
        // frame-scoped guard is already active.
        let ctx_guard_ptr: *mut () = (&raw mut *self.ctx).cast();
        let _fastmem_guard = if let Some(base) = arena_base
            && !self.active_fastmem_guard.as_ref().is_some_and(|(b, _)| *b == base)
        {
            // SAFETY: `self.ctx` is boxed at a stable heap address for the entire
            // duration of `run_slice`, and `fastmem_fault_callback` is async-signal-safe.
            unsafe { FastmemGuard::enter(base, fastmem_fault_callback, ctx_guard_ptr).ok() }
        } else {
            None
        };

        loop {
            if ee.at >= limit || at_stop(ee.pc) {
                break;
            }

            if ee.cop0.interrupt_pending() || ee.in_delay_slot || (ee.pc & 3) != 0 {
                self.interpret_one(ee, bus);
                limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                continue;
            }

            if ee.cop0.fast_tlb_key() != self.cached_tlb_ctx {
                if ee.cop0.icache_enabled() || ee.cop0.dcache_enabled() {
                    return ee.run_slice(target, stop_pc0, stop_pc1, bus, next_limit_and_sync);
                }
                self.sync_tlb_context(&ee.cop0);
            }

            let is_kernel = ee.cop0.privilege() == Privilege::Kernel;
            let pc = ee.pc;
            let priv_fault = (pc & 0x8000_0000) != 0 && !is_kernel;
            let erl_active = self.use_fastmem && (ee.cop0.status & status::ERL) != 0;
            let near_stop = (stop_pc0 != u32::MAX && stop_pc0.wrapping_sub(pc) < STOP_PC_GUARD)
                || (stop_pc1 != u32::MAX && stop_pc1.wrapping_sub(pc) < STOP_PC_GUARD);
            if priv_fault || erl_active || near_stop {
                self.interpret_one(ee, bus);
                limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                continue;
            }

            let timer_ev = ee.cop0.timer.next_event();
            let hard_cap = target.min(timer_ev);
            let jit_limit = limit.min(timer_ev);
            if ee.at >= jit_limit {
                self.interpret_one(ee, bus);
                limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                continue;
            }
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
                    let skip_limit = if no_stop_pc { jit_limit } else { ee.at };
                    let code = self.arrive(ee, bus, slot, skip_limit);
                    if ee.at >= jit_limit {
                        continue;
                    }
                    code
                } else {
                    entry.code
                };
                (code, u64::from(entry.page_and_len >> 16))
            } else {
                if exact_limit && jit_limit.saturating_sub(ee.at) < 16 {
                    while ee.at < jit_limit && !at_stop(ee.pc) {
                        self.interpret_one(ee, bus);
                        if target.min(next_limit_and_sync(&mut ee.cop0, bus)) < limit {
                            break;
                        }
                    }
                    limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                    continue;
                }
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

            let scratchpad_ptr = scratchpad::direct_ptr(bus);
            self.ctx.sync_vu0_fast_ptrs(bus);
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
            let mut fast_flags = self.cached_fast_flags;
            if is_kernel {
                fast_flags |= FAST_KSEG_RAM;
            }
            if self.use_fastmem {
                self.sync_fastmem_state(bus, fast_flags);
            }

            {
                let ctx = &mut *self.ctx;
                ctx.gpr_ptr = ee.gpr.as_mut_ptr();
                ctx.ram_ptr = ram_ptr;
                ctx.arena_ptr = arena_base.unwrap_or(ram_ptr);
                ctx.scratchpad_ptr = scratchpad_ptr;
                ctx.code_mem_ptr = &raw mut self.code.memory;
                ctx.fault_table_ptr = self.fault_table.as_ptr();
                ctx.fault_table_len = self.fault_table.len();
                ctx.last_fault_pc = 0;
                ctx.last_fault_stub = 0;
                ctx.fpu_f_ptr = ee.cop1.fpr.as_mut_ptr();
                ctx.bus_ptr = (bus as *mut B).cast::<()>();
                ctx.cop0_ptr = (&mut ee.cop0) as *mut Cop0;
                ctx.caches_ptr = (&mut ee.caches) as *mut Caches;
                ctx.cycles = start_cycles;
                ctx.synced_cycles = start_cycles;
                ctx.limit = jit_limit;
                ctx.end = jit_limit;
                ctx.stall_delta = 0;
                ctx.hi = ee.hi;
                ctx.lo = ee.lo;
                ctx.hi1 = ee.hi1;
                ctx.lo1 = ee.lo1;
                ctx.pc = pc;
                ctx.next_pc = ee.next_pc;
                ctx.in_delay_slot = 0;
                ctx.exit_reason = EXIT_LIMIT;
                ctx.smc_phys = 0;
                ctx.sa = ee.sa;
                ctx.fcr31 = ee.cop1.fcr31;
                ctx.fpu_acc = ee.cop1.acc;
                ctx.fast_ram_flags = fast_flags;
                ctx.cu1_enabled = u8::from((ee.cop0.status & status::CU1) != 0);
                ctx.cu2_enabled = u8::from((ee.cop0.status & status::CU2) != 0);
                ctx.exact_limit = u8::from(exact_limit);
                ctx.cpcond0 = u8::from(ee.cop0.cpcond0);
                ctx.cop0_usable = u8::from(is_kernel || (ee.cop0.status & status::CU0) != 0);
                ctx.ei_di_enabled = u8::from(ee.cop0.ei_di_enabled());
                ctx.vu0_call_due = 0;
            }

            self.stats.entries += 1;
            let ctx_ptr: *mut JitContext = &mut *self.ctx;
            // SAFETY: `enter_fn` and `code_ptr` are valid AArch64 machine code in
            // `self.code`, and all pointers inside `ctx_ptr` remain uniquely borrowed
            // and valid until `enter_fn` returns synchronously.
            unsafe {
                (self.enter_fn)(ctx_ptr, code_ptr);
            }
            self.ctx.last_fault_pc = 0;
            self.ctx.run_vu0_call(bus);

            let delta = self.ctx.cycles.saturating_sub(self.ctx.synced_cycles);
            ee.hi = self.ctx.hi;
            ee.lo = self.ctx.lo;
            ee.hi1 = self.ctx.hi1;
            ee.lo1 = self.ctx.lo1;
            ee.sa = self.ctx.sa;
            ee.cop1.fcr31 = self.ctx.fcr31;
            ee.cop1.acc = self.ctx.fpu_acc;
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
                if self.ctx.limit != jit_limit {
                    limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                }
                self.stats.exit_uncompiled += 1;
                continue;
            }
            self.flush_dma_dirty_pages(bus);
            let jit_limit = self.ctx.limit;
            limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));

            match self.ctx.exit_reason {
                EXIT_LIMIT => {
                    self.stats.exit_limit += 1;
                }
                EXIT_UNCOMPILED => {
                    let slot = ((ee.pc >> 2) & DISPATCH_MASK) as usize;
                    let entry = self.dispatch[slot];
                    if entry.pc == ee.pc && entry.code == self.exit_interp_trampoline {
                        self.stats.exit_interp_step += 1;
                        if ee.at < jit_limit && !at_stop(ee.pc) {
                            self.interpret_one(ee, bus);
                        }
                        limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
                    } else {
                        self.stats.exit_uncompiled += 1;
                    }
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
                        Some((_, r)) => *r = None,
                        None => seen.push((at, region)),
                    }
                    self.drop_block(block);
                    self.stats.groups_refused += 1;
                }
                EXIT_SMC => {
                    let phys = self.ctx.smc_phys as usize;
                    self.stats.smc_hits += 1;
                    self.invalidate_page(phys >> 12);
                    self.interpret_one(ee, bus);
                    limit = target.min(next_limit_and_sync(&mut ee.cop0, bus));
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

        let mut words = [0u32; MAX_BLOCK_INSNS];
        for (i, slot) in words.iter_mut().enumerate().take(max_words) {
            let off = (phys_start as usize) + i * 4;
            *slot = u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
        }

        // O(1) idle self-loop fast-forward (`beq $0,$0,-1; nop` or `j self; nop`).
        if max_words >= 2
            && words[1] == 0
            && (words[0] == 0x1000_FFFF
                || words[0] == (0x0800_0000 | ((start_pc >> 2) & 0x03FF_FFFF)))
        {
            self.asm.clear();
            let lbl_near = self.asm.new_label();
            self.asm.add_imm64(SCR0, REG_CYC, 2);
            self.asm.cmp_reg64(SCR0, REG_LIM);
            self.asm.b_cond(Cond::Hi, lbl_near);
            self.asm.sub_reg64(SCR0, REG_LIM, REG_CYC);
            let _ = self.asm.try_and_imm64(SCR0, SCR0, !1u64);
            self.asm.add_reg64(REG_CYC, REG_CYC, SCR0);
            emit_exit_const(&mut self.asm, start_pc, EXIT_LIMIT);

            self.asm.bind(lbl_near);
            emit_exit_const(&mut self.asm, start_pc, EXIT_NEAR_LIMIT);
            return self.install_block(start_pc, phys_start, phys_page, 2, None, &[], &[]);
        }

        // O(1) `bc0f -1; nop` / `bc0t -1; nop` DMA wait-loop fast-forward.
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
            let mut pending_links = Vec::new();
            let lbl_exit_loop = self.asm.new_label();
            let lbl_near = self.asm.new_label();
            self.asm.ldrb_imm(SCR0, REG_CTX, OFF_CPCOND0);
            if is_bc0t {
                self.asm.cbz32(SCR0, lbl_exit_loop);
            } else {
                self.asm.cbnz32(SCR0, lbl_exit_loop);
            }
            self.asm.add_imm64(SCR0, REG_CYC, 2);
            self.asm.cmp_reg64(SCR0, REG_LIM);
            self.asm.b_cond(Cond::Hi, lbl_near);
            self.asm.sub_reg64(SCR0, REG_LIM, REG_CYC);
            let _ = self.asm.try_and_imm64(SCR0, SCR0, !1u64);
            self.asm.add_reg64(REG_CYC, REG_CYC, SCR0);
            emit_exit_const(&mut self.asm, start_pc, EXIT_LIMIT);

            self.asm.bind(lbl_exit_loop);
            self.asm.add_imm64(REG_CYC, REG_CYC, if is_likely { 1 } else { 2 });
            emit_chain_dispatch_const(
                &mut self.asm,
                start_pc.wrapping_add(8),
                self.compiled_no_stop_pc,
                &mut pending_links,
            );

            self.asm.bind(lbl_near);
            emit_exit_const(&mut self.asm, start_pc, EXIT_NEAR_LIMIT);
            return self.install_block(
                start_pc,
                phys_start,
                phys_page,
                2,
                None,
                &pending_links,
                &[],
            );
        }

        // Scan up to the first branch/jump (+ delay slot) or non-inlineable instruction.
        let mut count = 0usize;
        let mut ends_with_branch = false;
        let mut stopped_at_non_inline = false;
        let mut ds_extra_phys: Option<u32> = None;
        while count < max_words {
            let w = Word(words[count]);
            if is_branch_or_jump(w) {
                if count + 1 < max_words {
                    count += 2;
                    ends_with_branch = true;
                } else if count + 1 < MAX_BLOCK_INSNS {
                    let ds_pc = start_pc.wrapping_add(((count + 1) * 4) as u32);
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
                            words[count + 1] = u32::from_le_bytes([
                                ram[off],
                                ram[off + 1],
                                ram[off + 2],
                                ram[off + 3],
                            ]);
                            count += 2;
                            ends_with_branch = true;
                            ds_extra_phys = Some(ds_phys);
                        }
                    }
                }
                break;
            }
            if !can_inline_non_branch(w) {
                stopped_at_non_inline = true;
                break;
            }
            count += 1;
        }

        if count == 0 {
            let first = Word(words[0]);
            if is_system_op(first) {
                self.asm.clear();
                let mut pending_links = Vec::new();
                emit_system_block(
                    &mut self.asm,
                    first,
                    start_pc,
                    self.compiled_no_stop_pc,
                    &mut pending_links,
                );
                return self.install_block(
                    start_pc,
                    phys_start,
                    phys_page,
                    1,
                    None,
                    &pending_links,
                    &[],
                );
            }
            self.stats.last_cnone_pc = start_pc;
            self.stats.last_cnone_word = words[0];
            let slot = ((start_pc >> 2) & DISPATCH_MASK) as usize;
            self.dispatch[slot] = DispatchEntry {
                pc: start_pc,
                page_and_len: (phys_page as u32) | (1 << 16),
                code: self.exit_interp_trampoline,
            };
            self.mark_code_page(phys_page, phys_start, 1, slot);
            return None;
        }

        let block_len = count as u32;
        let body_len = if ends_with_branch { count - 2 } else { count };
        let no_stop_pc = self.compiled_no_stop_pc;

        // Detect self-loop back-edge candidate (`branch taken_pc == start_pc`, non-likely,
        // non-link, with inlineable delay slot).
        let is_self_loop_candidate = if ends_with_branch {
            let br = Word(words[body_len]);
            let ds = Word(words[body_len + 1]);
            let ds_ok = ds.0 == 0 || (!is_branch_or_jump(ds) && can_inline_non_branch(ds));
            let br_pc = start_pc.wrapping_add((body_len * 4) as u32);
            let ds_pc = br_pc.wrapping_add(4);
            let rel_target = ds_pc.wrapping_add((br.simm() as u32) << 2);
            let cond_self = matches!(br.op(), op::BEQ | op::BNE | op::BLEZ | op::BGTZ)
                || (br.op() == op::REGIMM && matches!(br.rt(), regimm::BLTZ | regimm::BGEZ))
                || (br.op() == op::COP1 && br.rs() == 0x08 && matches!(br.rt() & 0x1F, 0 | 1));
            ds_ok && cond_self && rel_target == start_pc
        } else {
            false
        };

        let mut ra = EeRegAlloc::analyze(&words[..count], ends_with_branch, is_self_loop_candidate);
        let no_inline_blr = block_has_no_inline_blr(&words[..count]);
        let fpr = if ra.is_self_loop && !no_inline_blr {
            EeFprAlloc::empty()
        } else {
            EeFprAlloc::analyze(
                &words[..count],
                ends_with_branch,
                ra.is_self_loop && no_inline_blr,
                self.fast_math,
            )
        };
        let cop2_skip_flags =
            if self.fast_math { compute_cop2_skip_flags(&words[..body_len]) } else { 0 };
        let cop1_skip_fcr31_clear = compute_cop1_skip_fcr31_clear(&words[..body_len]);
        let mut guards = BlockGuards {
            kuseg_ram: (self.cached_fast_flags & FAST_KUSEG_RAM) != 0,
            is_kernel: start_pc >= 0x8000_0000,
            use_fastmem: self.use_fastmem,
            fast_math: self.fast_math,
            cop2_skip_flags,
            cop1_skip_fcr31_clear,
            fpr,
            ..BlockGuards::default()
        };
        let refused = self.refused.get(&start_pc).map_or(&[][..], Vec::as_slice);
        if !guards.use_fastmem {
            let registers = ee.gpr.map(|r| r.lo as u32);
            guards.groups = bases::groups(&words[..count], registers, start_pc, refused);
            guards.groups.retain(|g| g.region != bases::RAM || guards.kuseg_ram);
        } else {
            guards.fastmem_groups = compute_fastmem_groups(
                &words[..count],
                ends_with_branch,
                guards.is_kernel,
                refused,
            );
        }
        let mut slow_stubs: Vec<SlowStub> = Vec::new();
        let mut cold_mem_stubs: Vec<ColdMemStub> = Vec::new();
        let mut pending_links: Vec<PendingLink> = Vec::new();

        self.asm.clear();
        let lbl_go = self.asm.new_label();
        let lbl_near = self.asm.new_label();
        let lbl_loop_preload = self.asm.new_label();
        let lbl_loop_top = self.asm.new_label();

        // Exact cycle budget guard: when `ctx.exact_limit != 0` (near frame/test
        // target, COP0 timer, or `stop_pc`), drop to interpreter single-stepping
        // instead of overshooting `REG_LIM` via a chained block.
        self.asm.ldrb_imm(SCR0, REG_CTX, OFF_EXACT_LIMIT);
        self.asm.cbz32(SCR0, lbl_go);
        self.asm.add_imm64(SCR0, REG_CYC, block_len as u16);
        self.asm.cmp_reg64(SCR0, REG_LIM);
        self.asm.b_cond(Cond::Hi, lbl_near);
        self.asm.bind(lbl_go);

        // Generalized O(1) fast-forward for pure-ALU countdown self-loops
        // (e.g. `pref; addiu $v0, +0x40; addiu $v1, -1; nop; nop; bgtz $v1, self; nop`).
        if ends_with_branch
            && (3..=16).contains(&count)
            && words[count - 1] == 0
            && let Some(loop_info) =
                analyze_countdown_loop(&words[..body_len], Word(words[body_len]), start_pc)
        {
            emit_countdown_fast_forward(
                &mut self.asm,
                &loop_info,
                block_len,
                start_pc,
                start_pc.wrapping_add(block_len * 4),
                lbl_loop_preload,
                no_stop_pc,
                &mut pending_links,
            );
        }

        self.asm.bind(lbl_loop_preload);
        ra.preload_loop_entries(&mut self.asm);
        guards.fpr.preload_loop_entries(&mut self.asm);
        if ra.is_self_loop && no_inline_blr && block_uses_cop2_consts(&words[..count]) {
            emit_load_cop2_consts(&mut self.asm);
            guards.cop2_consts_loaded = true;
        }
        self.asm.bind(lbl_loop_top);

        // Emit body instructions (fusing adjacent MIPS unaligned load/store pairs into
        // single native AArch64 unaligned LDR/STR instructions).
        let mut i = 0usize;
        while i < body_len {
            let cur_pc = start_pc.wrapping_add((i * 4) as u32);
            let next_pc = cur_pc.wrapping_add(4);
            let w0 = Word(words[i]);
            if i + 1 < body_len
                && let Some(pair) = match_unaligned_pair(w0, Word(words[i + 1]))
            {
                emit_fused_unaligned_pair(
                    &mut self.asm,
                    pair,
                    cur_pc,
                    next_pc,
                    i as u32,
                    &mut ra,
                    &guards,
                    &mut slow_stubs,
                );
                i += 2;
                continue;
            }
            emit_inline_insn(
                &mut self.asm,
                w0,
                cur_pc,
                next_pc,
                false,
                i as u32,
                &mut ra,
                &mut guards,
                &mut slow_stubs,
                &mut cold_mem_stubs,
            );
            i += 1;
        }

        // Emit tail (branch + delay slot, or straight fallthrough).
        let mut mark_phys_start = phys_start;
        let mut mark_words = if ds_extra_phys.is_some() {
            block_len.saturating_sub(1) as u16
        } else {
            block_len as u16
        };
        if ends_with_branch {
            let br = Word(words[body_len]);
            let ds = Word(words[body_len + 1]);
            let br_pc = start_pc.wrapping_add((body_len * 4) as u32);
            let ds_pc = br_pc.wrapping_add(4);
            let poll_loop_cycles = if ds_extra_phys.is_some() {
                None
            } else {
                analyze_idempotent_poll_loop(ram, phys_start, start_pc, br, br_pc, ds_pc)
            };
            if let Some(n_insns) = poll_loop_cycles {
                let rel_target = ds_pc.wrapping_add((br.simm() as u32) << 2);
                let back_bytes = start_pc.wrapping_sub(rel_target);
                mark_phys_start = phys_start.wrapping_sub(back_bytes);
                mark_words = n_insns as u16;
            }
            emit_branch_and_delay(
                &mut self.asm,
                br,
                ds,
                start_pc,
                br_pc,
                ds_pc,
                body_len as u32,
                block_len,
                lbl_loop_top,
                poll_loop_cycles,
                no_stop_pc,
                &mut ra,
                &mut guards,
                &mut slow_stubs,
                &mut cold_mem_stubs,
                &mut pending_links,
            );
        } else {
            ra.emit_flush_mask(&mut self.asm, ra.current_dirty_mask());
            guards.fpr.emit_flush_mask(&mut self.asm, guards.fpr.current_dirty_mask());
            self.asm.add_imm64(REG_CYC, REG_CYC, block_len as u16);
            let fallthrough_pc = start_pc.wrapping_add(block_len * 4);
            if stopped_at_non_inline && !is_system_op(Word(words[count])) {
                emit_exit_const(&mut self.asm, fallthrough_pc, EXIT_INTERP_STEP);
            } else {
                emit_chain_dispatch_const(
                    &mut self.asm,
                    fallthrough_pc,
                    no_stop_pc,
                    &mut pending_links,
                );
            }
        }

        // Emit cold COP2 slow-path stubs (VU0 busy / exp==255 fallback).
        for cstub in guards.cop2_cold {
            let lbl_helper_post_flush = self.asm.new_label();
            if let Some((lbl_sync, lbl_inline, sync_word, unless, reload_consts_before)) =
                cstub.sync_retry
            {
                self.asm.bind(lbl_sync);
                ra.emit_flush_mask(&mut self.asm, cstub.dirty_before);
                guards.fpr.emit_flush_mask(&mut self.asm, cstub.fpr_dirty_before);
                self.asm.mov_reg64(Reg::X0, REG_CTX);
                self.asm.mov_imm32(Reg::X1, sync_word);
                if cstub.cycles_before > 0 {
                    self.asm.add_imm64(Reg::X2, REG_CYC, cstub.cycles_before as u16);
                } else {
                    self.asm.mov_reg64(Reg::X2, REG_CYC);
                }
                self.asm.ldr64_imm(SCR_TMP, REG_CTX, OFF_COP2_HELPER);
                self.asm.blr(SCR_TMP);
                self.asm.cmp_imm32(Reg::X0, 1);
                self.asm.b_cond(Cond::Eq, cstub.slow_helper);
                self.asm.b_cond(Cond::Hi, cstub.stall_limit);
                self.asm.ldr64_imm(REG_LIM, REG_CTX, OFF_LIMIT);
                self.asm.ldr64_imm(SCR1, REG_CTX, OFF_STALL_DELTA);
                self.asm.add_reg64(REG_CYC, REG_CYC, SCR1);
                self.asm.ldrb_imm(SCR0, REG_CTX, OFF_VU0_BUSY);
                if unless == VU0_RUNS {
                    self.asm.tbnz(SCR0, 0, lbl_helper_post_flush);
                } else {
                    emit_tst_mask32(&mut self.asm, SCR0, u32::from(unless), SCR1);
                    self.asm.b_cond(Cond::Ne, lbl_helper_post_flush);
                }
                ra.emit_reload_mask(&mut self.asm, cstub.valid_after & CALLER_SAVED_SLOT_MASK);
                guards.fpr.emit_reload_mask(&mut self.asm, cstub.fpr_valid_after);
                if reload_consts_before {
                    emit_load_cop2_consts(&mut self.asm);
                }
                self.asm.b(lbl_inline);
            }

            self.asm.bind(cstub.label);
            ra.emit_flush_mask(&mut self.asm, cstub.dirty_before);
            guards.fpr.emit_flush_mask(&mut self.asm, cstub.fpr_dirty_before);
            self.asm.bind(lbl_helper_post_flush);
            self.asm.mov_reg64(Reg::X0, REG_CTX);
            self.asm.mov_imm32(Reg::X1, cstub.word);
            if cstub.cycles_before > 0 {
                self.asm.add_imm64(Reg::X2, REG_CYC, cstub.cycles_before as u16);
            } else {
                self.asm.mov_reg64(Reg::X2, REG_CYC);
            }
            self.asm.ldr64_imm(SCR_TMP, REG_CTX, OFF_COP2_HELPER);
            self.asm.blr(SCR_TMP);
            self.asm.cmp_imm32(Reg::X0, 1);
            self.asm.b_cond(Cond::Eq, cstub.slow_helper);
            self.asm.b_cond(Cond::Hi, cstub.stall_limit);
            self.asm.ldr64_imm(REG_LIM, REG_CTX, OFF_LIMIT);
            self.asm.ldr64_imm(SCR1, REG_CTX, OFF_STALL_DELTA);
            self.asm.add_reg64(REG_CYC, REG_CYC, SCR1);
            ra.emit_reload_mask(&mut self.asm, cstub.valid_after);
            guards.fpr.emit_reload_mask(&mut self.asm, cstub.fpr_valid_after);
            if cstub.reload_cop2_consts {
                emit_load_cop2_consts(&mut self.asm);
            }
            self.asm.b(cstub.lbl_done);
        }

        // Emit cold FPU edge-case stubs.
        for cold in guards.fpu_cold {
            emit_fpu_cold(&mut self.asm, cold, &ra, &guards.fpr);
        }

        // Emit cold stubs for refused base-register groups.
        for stub in guards.refused {
            self.asm.bind(stub.label);
            ra.emit_flush_mask(&mut self.asm, stub.dirty_mask);
            guards.fpr.emit_flush_mask(&mut self.asm, stub.fpr_dirty_mask);
            if stub.cycles_before > 0 {
                self.asm.add_imm64(REG_CYC, REG_CYC, stub.cycles_before as u16);
            }
            self.asm.mov_imm32(SCR0, start_pc);
            self.asm.str32_imm(SCR0, REG_CTX, OFF_REFUSED_PC);
            let pc = start_pc.wrapping_add(stub.cycles_before * 4);
            emit_exit_const(&mut self.asm, pc, EXIT_REFUSED);
        }

        // Emit cold I/O stubs for scratchpad groups during SPR DMA.
        for stub in guards.group_io {
            emit_group_io_stub(&mut self.asm, stub, &ra, &guards.fpr);
        }

        // Emit cold memory translation stubs.
        for stub in cold_mem_stubs {
            emit_cold_mem_stub(&mut self.asm, stub, &ra, &guards.fpr, guards.use_fastmem);
        }

        // Emit slow-path exit stubs.
        for stub in slow_stubs {
            emit_slow_stub(&mut self.asm, stub, &ra, &guards.fpr);
        }

        // Exact-limit entry budget guard exit.
        self.asm.bind(lbl_near);
        emit_exit_const(&mut self.asm, start_pc, EXIT_NEAR_LIMIT);

        self.install_block_marked(
            start_pc,
            mark_phys_start,
            phys_page,
            block_len as u16,
            mark_words,
            ds_extra_phys,
            &pending_links,
            &guards.pending_faults,
        )
    }

    fn mark_code_page(&mut self, phys_page: usize, phys_start: u32, block_len: u16, slot: usize) {
        self.mark_code_page_words(phys_page, phys_start, block_len);
        self.page_slots[phys_page].push(slot as u32);
    }

    fn mark_code_page_words(&mut self, phys_page: usize, phys_start: u32, word_count: u16) {
        let word = phys_page >> 6;
        let bit = 1u64 << (phys_page & 63);
        if (self.ctx.code_page_bitmap[word] & bit) == 0 {
            self.ctx.code_page_bitmap[word] |= bit;
            self.code_pages[phys_page] = 1;
            self.code_page_summary[word >> 6] |= 1u64 << (word & 63);
            if self.use_fastmem {
                let hp = (phys_page << 12) >> self.host_page_shift;
                if let Some(cnt) = self.host_page_code_count.get_mut(hp) {
                    let prev = *cnt;
                    *cnt = prev.saturating_add(1);
                    if prev == 0 {
                        self.dirty_prot_pages.push(hp);
                    }
                }
            }
        }
        let first_word = (phys_start as usize) >> 2;
        for i in 0..usize::from(word_count) {
            let w_idx = first_word + i;
            self.code_word_bitmap[w_idx >> 6] |= 1u64 << (w_idx & 63);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn install_block(
        &mut self,
        start_pc: u32,
        phys_start: u32,
        phys_page: usize,
        block_len: u16,
        ds_extra_phys: Option<u32>,
        pending_links: &[PendingLink],
        pending_faults: &[PendingFault],
    ) -> Option<(*const u8, u16)> {
        let mark_words =
            if ds_extra_phys.is_some() { block_len.saturating_sub(1) } else { block_len };
        self.install_block_marked(
            start_pc,
            phys_start,
            phys_page,
            block_len,
            mark_words,
            ds_extra_phys,
            pending_links,
            pending_faults,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn install_block_marked(
        &mut self,
        start_pc: u32,
        mark_phys_start: u32,
        phys_page: usize,
        block_len: u16,
        mark_words: u16,
        ds_extra_phys: Option<u32>,
        pending_links: &[PendingLink],
        pending_faults: &[PendingFault],
    ) -> Option<(*const u8, u16)> {
        let bytes = self.asm.finish();
        let code_ptr = self.code.push(bytes)?;

        if !pending_faults.is_empty() {
            let base = code_ptr as usize;
            let mut need_sort = self
                .fault_table
                .last()
                .is_some_and(|last| last.fault_pc >= base + pending_faults[0].site_off);
            for pf in pending_faults {
                let fault_pc = base + pf.site_off;
                let stub_pc = base + self.asm.label_offset(pf.stub_label);
                if let Some(last) = self.fault_table.last()
                    && last.fault_pc >= fault_pc
                {
                    need_sort = true;
                }
                self.fault_table.push(FaultEntry { fault_pc, stub_pc });
            }
            if need_sort {
                self.fault_table.sort_unstable_by_key(|e| e.fault_pc);
            }
        }

        // Resolve outgoing direct links to already-compiled targets and record link sites.
        for pl in pending_links {
            let site = code_ptr.wrapping_add(pl.site_off);
            let fallback = code_ptr.wrapping_add(self.asm.label_offset(pl.fallback_label));
            let target_slot = ((pl.target_pc >> 2) & DISPATCH_MASK) as usize;
            let target_entry = self.dispatch[target_slot];
            if target_entry.pc == pl.target_pc && self.is_block(target_entry.code) {
                let rel = (target_entry.code as isize) - (site as isize);
                if let Some(word) = encode_b_rel26(rel) {
                    // SAFETY: Not executing compiled code; `site` is in `self.code`.
                    unsafe {
                        let _ = self.code.memory.patch(site, &word.to_le_bytes());
                    }
                }
            }
            self.incoming_links.entry(pl.target_pc).or_default().push(LinkSite { site, fallback });
        }

        let slot = ((start_pc >> 2) & DISPATCH_MASK) as usize;
        let prev = self.dispatch[slot];
        if prev.pc != u32::MAX && prev.pc != start_pc && self.is_block(prev.code) {
            self.unlink_pc(prev.pc);
        }
        self.dispatch[slot] = DispatchEntry {
            pc: start_pc,
            page_and_len: (phys_page as u32) | (u32::from(block_len) << 16),
            code: code_ptr,
        };
        self.mark_code_page(phys_page, mark_phys_start, mark_words, slot);
        if let Some(ds_phys) = ds_extra_phys {
            let ds_page = (ds_phys as usize) >> 12;
            self.mark_code_page_words(ds_page, ds_phys, 1);
            if ds_page != phys_page {
                self.straddle_page_slots.entry(ds_page).or_default().push((slot as u32, start_pc));
            }
        }
        if self.rounds.set_code(start_pc, code_ptr) {
            self.dispatch[slot].code = self.watch_trampoline;
            self.unlink_pc(start_pc);
        } else {
            self.link_pc(start_pc, code_ptr);
        }
        self.stats.blocks_compiled += 1;
        self.code.note(start_pc, code_ptr, pending_links.iter().map(|pl| pl.target_pc));
        Some((code_ptr, block_len))
    }
}

// =============================================================================
// Trampolines, Exit & Chaining Helpers
// =============================================================================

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
        if cop0.privilege() != Privilege::Kernel {
            return None;
        }
        pc & 0x1FFF_FFFF
    } else {
        return None;
    };
    (phys < RAM_LEN as u32).then_some(phys)
}

/// Hardware AArch64 `FPCR` for PS2 VU0 macro-mode NEON math:
/// `DN` (bit 25) | `FZ` (bit 24, flush input and output denormals) | `RTZ` (bits 23..22 = 11).
const VU_FPCR_HI16: u16 = 0x03C0;

fn emit_trampolines(
    code: &mut CodeMemory,
    asm: &mut Asm,
) -> Result<(EnterFn, *const u8, *const u8, *const u8), String> {
    // 1. Exit trampoline: save X22 -> ctx.cycles, restore host FPCR (only if changed) & X19..X30, ret.
    asm.clear();
    asm.str64_imm(REG_CYC, REG_CTX, OFF_CYCLES);
    asm.ldr64_imm(SCR0, Reg::SP, 96);
    asm.movz64(SCR1, VU_FPCR_HI16, 16);
    let lbl_skip_restore_fpcr = asm.new_label();
    asm.cmp_reg32(SCR0, SCR1);
    asm.b_cond(Cond::Eq, lbl_skip_restore_fpcr);
    asm.msr_fpcr(SCR0);
    asm.bind(lbl_skip_restore_fpcr);
    asm.ldp64_imm(Reg::X19, Reg::X20, Reg::SP, 16);
    asm.ldp64_imm(Reg::X21, Reg::X22, Reg::SP, 32);
    asm.ldp64_imm(Reg::X23, Reg::X24, Reg::SP, 48);
    asm.ldp64_imm(Reg::X25, Reg::X26, Reg::SP, 64);
    asm.ldp64_imm(Reg::X27, Reg::X28, Reg::SP, 80);
    asm.ldp64_post(Reg::FP, Reg::LR, Reg::SP, 112);
    asm.ret();
    code.align(16);
    let exit_ptr = code.push(asm.finish()).ok_or("failed to allocate exit trampoline")?;

    // 2. Shared non-inlineable target trampoline (entered with W12 = pc).
    asm.clear();
    asm.str32_imm(SCR_TARGET, REG_CTX, OFF_PC);
    asm.add_imm32(SCR_TARGET, SCR_TARGET, 4);
    asm.str32_imm(SCR_TARGET, REG_CTX, OFF_NEXT_PC);
    asm.strb_imm(Reg::Xzr, REG_CTX, OFF_IN_DELAY_SLOT);
    asm.movz32(SCR0, EXIT_INTERP_STEP as u16, 0);
    asm.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
    asm.ldr64_imm(SCR_TMP, REG_CTX, OFF_EXIT_TRAMPOLINE);
    asm.br(SCR_TMP);
    code.align(16);
    let exit_interp_ptr =
        code.push(asm.finish()).ok_or("failed to allocate exit_interp trampoline")?;

    // 2b. Shared watched-wait trampoline (entered with W12 = pc -> EXIT_UNCOMPILED).
    asm.clear();
    asm.str32_imm(SCR_TARGET, REG_CTX, OFF_PC);
    asm.add_imm32(SCR_TARGET, SCR_TARGET, 4);
    asm.str32_imm(SCR_TARGET, REG_CTX, OFF_NEXT_PC);
    asm.strb_imm(Reg::Xzr, REG_CTX, OFF_IN_DELAY_SLOT);
    asm.movz32(SCR0, EXIT_UNCOMPILED as u16, 0);
    asm.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
    asm.ldr64_imm(SCR_TMP, REG_CTX, OFF_EXIT_TRAMPOLINE);
    asm.br(SCR_TMP);
    code.align(16);
    let watch_ptr = code.push(asm.finish()).ok_or("failed to allocate watch trampoline")?;

    // 3. Entry trampoline: X0 = ctx, X1 = block_ptr (112B 16B-aligned AAPCS64 frame;
    //    [SP, #96] stores saved host FPCR while compiled blocks run under VU_FPCR).
    asm.clear();
    asm.stp64_pre(Reg::FP, Reg::LR, Reg::SP, -112);
    asm.mov_sp(Reg::FP, Reg::SP);
    asm.stp64_imm(Reg::X19, Reg::X20, Reg::SP, 16);
    asm.stp64_imm(Reg::X21, Reg::X22, Reg::SP, 32);
    asm.stp64_imm(Reg::X23, Reg::X24, Reg::SP, 48);
    asm.stp64_imm(Reg::X25, Reg::X26, Reg::SP, 64);
    asm.stp64_imm(Reg::X27, Reg::X28, Reg::SP, 80);
    asm.mrs_fpcr(SCR4);
    asm.str64_imm(SCR4, Reg::SP, 96);
    asm.movz64(SCR5, VU_FPCR_HI16, 16);
    let lbl_skip_set_fpcr = asm.new_label();
    asm.cmp_reg32(SCR4, SCR5);
    asm.b_cond(Cond::Eq, lbl_skip_set_fpcr);
    asm.msr_fpcr(SCR5);
    asm.bind(lbl_skip_set_fpcr);
    asm.mov_reg64(REG_CTX, Reg::X0);
    asm.ldr64_imm(REG_GPR, REG_CTX, OFF_GPR_PTR);
    asm.ldr64_imm(REG_RAM, REG_CTX, OFF_ARENA_PTR);
    asm.ldr64_imm(REG_CYC, REG_CTX, OFF_CYCLES);
    asm.ldr64_imm(REG_LIM, REG_CTX, OFF_LIMIT);
    asm.ldr64_imm(REG_DISP, REG_CTX, OFF_DISPATCH_PTR);
    asm.br(Reg::X1);
    code.align(16);
    let enter_ptr = code.push(asm.finish()).ok_or("failed to allocate enter trampoline")?;

    // SAFETY: `enter_ptr` points to the AAPCS64 entry trampoline in W^X executable memory.
    let enter_fn: EnterFn = unsafe { core::mem::transmute(enter_ptr) };
    Ok((enter_fn, exit_ptr, exit_interp_ptr, watch_ptr))
}

/// Calls a cold Rust helper (`ctx[helper_off]`) with host `FPCR` restored across
/// the `BLR`, then switches back to `VU_FPCR`. Preserves `X0` (return value) and
/// all callee-saved registers (`X19..=X28`).
#[inline]
fn emit_blr_with_host_fpcr(a: &mut Asm, helper_off: u32) {
    let lbl_skip_pre = a.new_label();
    let lbl_skip_post = a.new_label();
    a.ldr64_imm(Reg::X17, Reg::SP, 96);
    a.movz64(SCR_TMP, VU_FPCR_HI16, 16);
    a.cmp_reg32(Reg::X17, SCR_TMP);
    a.b_cond(Cond::Eq, lbl_skip_pre);
    a.msr_fpcr(Reg::X17);
    a.bind(lbl_skip_pre);
    a.ldr64_imm(SCR_TMP, REG_CTX, helper_off);
    a.blr(SCR_TMP);
    a.ldr64_imm(Reg::X17, Reg::SP, 96);
    a.movz64(SCR_TMP, VU_FPCR_HI16, 16);
    a.cmp_reg32(Reg::X17, SCR_TMP);
    a.b_cond(Cond::Eq, lbl_skip_post);
    a.msr_fpcr(SCR_TMP);
    a.bind(lbl_skip_post);
}

#[inline]
fn emit_jump_exit(a: &mut Asm) {
    a.ldr64_imm(SCR_TMP, REG_CTX, OFF_EXIT_TRAMPOLINE);
    a.br(SCR_TMP);
}

#[inline]
fn emit_exit_const(a: &mut Asm, pc: u32, reason: u32) {
    a.mov_imm32(SCR0, pc);
    a.str32_imm(SCR0, REG_CTX, OFF_PC);
    a.mov_imm32(SCR0, pc.wrapping_add(4));
    a.str32_imm(SCR0, REG_CTX, OFF_NEXT_PC);
    a.strb_imm(Reg::Xzr, REG_CTX, OFF_IN_DELAY_SLOT);
    a.movz32(SCR0, reason as u16, 0);
    a.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
    emit_jump_exit(a);
}

#[inline]
fn emit_exit_reg(a: &mut Asm, pc_reg: Reg, reason: u32) {
    a.str32_imm(pc_reg, REG_CTX, OFF_PC);
    a.add_imm32(SCR0, pc_reg, 4);
    a.str32_imm(SCR0, REG_CTX, OFF_NEXT_PC);
    a.strb_imm(Reg::Xzr, REG_CTX, OFF_IN_DELAY_SLOT);
    a.movz32(SCR0, reason as u16, 0);
    a.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
    emit_jump_exit(a);
}

/// Emits direct block-to-block `b rel26` chaining for a compile-time constant `target_pc`.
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
        a.ldrb_imm(SCR0, REG_CTX, OFF_NO_STOP_PC);
        a.cbnz32(SCR0, lbl_skip_stop);
        a.mov_imm32(SCR1, target_pc);
        a.ldr32_imm(SCR0, REG_CTX, OFF_STOP_PC0);
        a.sub_reg32(SCR0, SCR0, SCR1);
        a.cmp_imm32(SCR0, STOP_PC_GUARD as u16);
        a.b_cond(Cond::Cc, lbl_limit);
        a.ldr32_imm(SCR0, REG_CTX, OFF_STOP_PC1);
        a.sub_reg32(SCR0, SCR0, SCR1);
        a.cmp_imm32(SCR0, STOP_PC_GUARD as u16);
        a.b_cond(Cond::Cc, lbl_limit);
        a.bind(lbl_skip_stop);
    }

    if (target_pc as i32) < 0 {
        a.ldrb_imm(SCR0, REG_CTX, OFF_FAST_RAM_FLAGS);
        a.tbz(SCR0, 2, lbl_limit); // FAST_KSEG_RAM = 0x04 = bit 2
    }

    a.cmp_reg64(REG_CYC, REG_LIM);
    a.b_cond(Cond::Cs, lbl_limit);

    let site_off = a.len();
    a.b(lbl_uncompiled);
    pending_links.push(PendingLink { site_off, fallback_label: lbl_uncompiled, target_pc });

    a.bind(lbl_limit);
    emit_exit_const(a, target_pc, EXIT_LIMIT);

    a.bind(lbl_uncompiled);
    emit_exit_const(a, target_pc, EXIT_UNCOMPILED);
}

/// Emits 2-way direct `b rel26` chaining for `SCR_TARGET` holding `taken_pc` or `fallthrough_pc`.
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
        a.ldrb_imm(SCR0, REG_CTX, OFF_NO_STOP_PC);
        a.cbnz32(SCR0, lbl_skip_stop);
        a.ldr32_imm(SCR0, REG_CTX, OFF_STOP_PC0);
        a.sub_reg32(SCR0, SCR0, SCR_TARGET);
        a.cmp_imm32(SCR0, STOP_PC_GUARD as u16);
        a.b_cond(Cond::Cc, lbl_limit);
        a.ldr32_imm(SCR0, REG_CTX, OFF_STOP_PC1);
        a.sub_reg32(SCR0, SCR0, SCR_TARGET);
        a.cmp_imm32(SCR0, STOP_PC_GUARD as u16);
        a.b_cond(Cond::Cc, lbl_limit);
        a.bind(lbl_skip_stop);
    }

    if (taken_pc as i32) < 0 || (fallthrough_pc as i32) < 0 {
        let lbl_priv_ok = a.new_label();
        a.tbz(SCR_TARGET, 31, lbl_priv_ok);
        a.ldrb_imm(SCR0, REG_CTX, OFF_FAST_RAM_FLAGS);
        a.tbz(SCR0, 2, lbl_limit);
        a.bind(lbl_priv_ok);
    }

    a.cmp_reg64(REG_CYC, REG_LIM);
    a.b_cond(Cond::Cs, lbl_limit);

    a.mov_imm32(SCR0, taken_pc);
    a.cmp_reg32(SCR_TARGET, SCR0);
    a.b_cond(Cond::Eq, lbl_taken);

    let fall_site = a.len();
    a.b(lbl_uncompiled);
    pending_links.push(PendingLink {
        site_off: fall_site,
        fallback_label: lbl_uncompiled,
        target_pc: fallthrough_pc,
    });

    a.bind(lbl_taken);
    let taken_site = a.len();
    a.b(lbl_uncompiled);
    pending_links.push(PendingLink {
        site_off: taken_site,
        fallback_label: lbl_uncompiled,
        target_pc: taken_pc,
    });

    a.bind(lbl_limit);
    emit_exit_reg(a, SCR_TARGET, EXIT_LIMIT);

    a.bind(lbl_uncompiled);
    emit_exit_reg(a, SCR_TARGET, EXIT_UNCOMPILED);
}

/// Emits dynamic dispatch chaining for `SCR_TARGET` (`JR`/`JALR`).
fn emit_chain_dispatch(a: &mut Asm, no_stop_pc: bool) {
    let lbl_limit = a.new_label();
    let lbl_uncompiled = a.new_label();

    if !no_stop_pc {
        let lbl_skip_stop = a.new_label();
        a.ldrb_imm(SCR0, REG_CTX, OFF_NO_STOP_PC);
        a.cbnz32(SCR0, lbl_skip_stop);
        a.ldr32_imm(SCR0, REG_CTX, OFF_STOP_PC0);
        a.sub_reg32(SCR0, SCR0, SCR_TARGET);
        a.cmp_imm32(SCR0, STOP_PC_GUARD as u16);
        a.b_cond(Cond::Cc, lbl_limit);
        a.ldr32_imm(SCR0, REG_CTX, OFF_STOP_PC1);
        a.sub_reg32(SCR0, SCR0, SCR_TARGET);
        a.cmp_imm32(SCR0, STOP_PC_GUARD as u16);
        a.b_cond(Cond::Cc, lbl_limit);
        a.bind(lbl_skip_stop);
    }

    let lbl_priv_ok = a.new_label();
    a.tbz(SCR_TARGET, 31, lbl_priv_ok);
    a.ldrb_imm(SCR0, REG_CTX, OFF_FAST_RAM_FLAGS);
    a.tbz(SCR0, 2, lbl_limit);
    a.bind(lbl_priv_ok);

    a.cmp_reg64(REG_CYC, REG_LIM);
    a.b_cond(Cond::Cs, lbl_limit);

    // slot = (W12 >> 2) & DISPATCH_MASK; entry_ptr = REG_DISP + (slot << 4)
    a.ubfx32(SCR0, SCR_TARGET, 2, 20);
    a.add_shifted64(SCR0, REG_DISP, SCR0, Shift::Lsl, 4);
    a.ldr32_imm(SCR1, SCR0, 0);
    a.cmp_reg32(SCR1, SCR_TARGET);
    a.b_cond(Cond::Ne, lbl_uncompiled);
    a.ldr64_imm(SCR_TMP, SCR0, 8);
    a.br(SCR_TMP);

    a.bind(lbl_limit);
    emit_exit_reg(a, SCR_TARGET, EXIT_LIMIT);

    a.bind(lbl_uncompiled);
    emit_exit_reg(a, SCR_TARGET, EXIT_UNCOMPILED);
}

fn emit_slow_stub(a: &mut Asm, stub: SlowStub, ra: &EeRegAlloc, fpr: &EeFprAlloc) {
    a.bind(stub.label);
    ra.emit_flush_mask(a, stub.dirty_mask);
    fpr.emit_flush_mask(a, stub.fpr_dirty_mask);
    if stub.cycles_before > 0 {
        a.add_imm64(REG_CYC, REG_CYC, stub.cycles_before as u16);
    }
    if stub.stall_limit_exit {
        a.ldr64_imm(SCR0, REG_CTX, OFF_STALL_DELTA);
        a.add_reg64(REG_CYC, REG_CYC, SCR0);
    }
    if stub.post_io_exit {
        // Instruction already executed via helper; advance 1 cycle and exit cleanly with EXIT_LIMIT.
        a.add_imm64(REG_CYC, REG_CYC, 1);
        if stub.in_delay_slot {
            a.ldr32_imm(SCR0, REG_CTX, OFF_BR_TARGET);
            a.str32_imm(SCR0, REG_CTX, OFF_PC);
            a.add_imm32(SCR0, SCR0, 4);
            a.str32_imm(SCR0, REG_CTX, OFF_NEXT_PC);
        } else {
            a.mov_imm32(SCR0, stub.next_pc);
            a.str32_imm(SCR0, REG_CTX, OFF_PC);
            a.mov_imm32(SCR0, stub.next_pc.wrapping_add(4));
            a.str32_imm(SCR0, REG_CTX, OFF_NEXT_PC);
        }
        a.strb_imm(Reg::Xzr, REG_CTX, OFF_IN_DELAY_SLOT);
        a.movz32(SCR0, EXIT_LIMIT as u16, 0);
        a.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
        emit_jump_exit(a);
        return;
    }

    a.mov_imm32(SCR0, stub.pc);
    a.str32_imm(SCR0, REG_CTX, OFF_PC);
    if stub.next_pc_from_br_target {
        a.ldr32_imm(SCR0, REG_CTX, OFF_BR_TARGET);
        a.str32_imm(SCR0, REG_CTX, OFF_NEXT_PC);
    } else {
        a.mov_imm32(SCR0, stub.next_pc);
        a.str32_imm(SCR0, REG_CTX, OFF_NEXT_PC);
    }
    if stub.in_delay_slot {
        a.movz32(SCR0, 1, 0);
        a.strb_imm(SCR0, REG_CTX, OFF_IN_DELAY_SLOT);
    } else {
        a.strb_imm(Reg::Xzr, REG_CTX, OFF_IN_DELAY_SLOT);
    }
    let reason = if stub.is_smc {
        EXIT_SMC
    } else if stub.stall_limit_exit {
        EXIT_LIMIT
    } else {
        EXIT_INTERP_STEP
    };
    a.movz32(SCR0, reason as u16, 0);
    a.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
    emit_jump_exit(a);
}

// =============================================================================
// Instruction Classification
// =============================================================================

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
const fn is_inline_neon_mmi(w: Word) -> bool {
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
        0x09 => matches!(w.sa(), 0x0A | 0x0E | 0x12 | 0x13 | 0x1B),
        0x29 => matches!(w.sa(), 0x0A | 0x0E | 0x12 | 0x13),
        _ => false,
    }
}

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

/// Emits a 1-instruction compiled block for `SYSCALL`, `ERET`, `MTC0 EPC`, or `MTC0 Status`,
/// chaining directly to the next target with zero interpreter exits.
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
        a.ldrb_imm(SCR0, REG_CTX, OFF_COP0_USABLE);
        a.cbz32(SCR0, lbl_slow);
    }

    if is_mtc0 && w.rd() as u8 == cop0_reg::EPC {
        if w.rt() == 0 {
            a.movz32(SCR1, 0, 0);
        } else {
            a.ldr32_imm(SCR1, REG_GPR, gpr_lo(w.rt()));
        }
        a.ldr64_imm(SCR0, REG_CTX, OFF_COP0_PTR);
        a.str32_imm(SCR1, SCR0, OFF_COP0_EPC);
        a.add_imm64(REG_CYC, REG_CYC, 1);
        emit_chain_dispatch_const(a, next_pc, no_stop_pc, pending_links);
    } else {
        a.mov_imm32(SCR0, pc);
        a.str32_imm(SCR0, REG_CTX, OFF_PC);
        if is_mtc0 {
            if w.rt() == 0 {
                a.movz32(Reg::X2, 0, 0);
            } else {
                a.ldr32_imm(Reg::X2, REG_GPR, gpr_lo(w.rt()));
            }
        } else {
            a.movz32(Reg::X2, 0, 0);
        }
        a.mov_reg64(Reg::X0, REG_CTX);
        a.mov_imm32(Reg::X1, w.0);
        a.mov_reg64(Reg::X3, REG_CYC);
        a.ldr64_imm(SCR_TMP, REG_CTX, OFF_SYSTEM_HELPER);
        a.blr(SCR_TMP);
        a.cmp_imm32(Reg::X0, SYSTEM_INTERPRET as u16);
        a.b_cond(Cond::Eq, lbl_slow);
        a.add_imm64(REG_CYC, REG_CYC, 1);
        a.ldr32_imm(SCR_TARGET, REG_CTX, OFF_PC);
        let lbl_go = a.new_label();
        a.cmp_imm32(Reg::X0, SYSTEM_GO_ON as u16);
        a.b_cond(Cond::Eq, lbl_go);
        // Interrupt pending: exit cleanly to Rust at `ctx.pc`.
        a.add_imm32(SCR0, SCR_TARGET, 4);
        a.str32_imm(SCR0, REG_CTX, OFF_NEXT_PC);
        a.strb_imm(Reg::Xzr, REG_CTX, OFF_IN_DELAY_SLOT);
        a.movz32(SCR0, EXIT_LIMIT as u16, 0);
        a.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
        emit_jump_exit(a);

        a.bind(lbl_go);
        if is_mtc0 {
            emit_chain_dispatch_const(a, next_pc, no_stop_pc, pending_links);
        } else {
            emit_chain_dispatch(a, no_stop_pc);
        }
    }

    a.bind(lbl_slow);
    a.mov_imm32(SCR0, pc);
    a.str32_imm(SCR0, REG_CTX, OFF_PC);
    a.mov_imm32(SCR0, next_pc);
    a.str32_imm(SCR0, REG_CTX, OFF_NEXT_PC);
    a.strb_imm(Reg::Xzr, REG_CTX, OFF_IN_DELAY_SLOT);
    a.movz32(SCR0, EXIT_INTERP_STEP as u16, 0);
    a.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
    emit_jump_exit(a);
}

#[inline]
const fn is_vcallms(word: u32) -> bool {
    word >> 25 == 0x25 && (word & 0x3F) == 0x38
}

#[inline]
const fn vcallms_addr(word: u32) -> u16 {
    (((word >> 6) as u16) & 0x7FFF).wrapping_mul(8)
}

/// Defers a `VCALLMS` unconditionally when VU0 is idle and `vu0_slice != 0`,
/// clamping live `REG_LIM` and `ctx.limit` to `min(REG_LIM, call_at + vu0_slice)`
/// while leaving `ctx.end` intact so a subsequent fused `vu0_start_and_exec_cop2`
/// avoids phantom deadline shortenings when VU0 finishes within the slice.
fn emit_vu0_call(a: &mut Asm, word: u32, cycles_before: u32, lbl_helper: Label) {
    a.ldr64_imm(SCR1, REG_CTX, OFF_VU0_SLICE);
    a.cbz64(SCR1, lbl_helper);
    if cycles_before > 0 {
        a.add_imm64(SCR0, REG_CYC, cycles_before as u16);
    } else {
        a.mov_reg64(SCR0, REG_CYC);
    }
    a.add_reg64(SCR2, SCR0, SCR1);
    a.str64_imm(SCR0, REG_CTX, OFF_VU0_CALL_AT);
    a.movz32(SCR1, vcallms_addr(word), 0);
    a.str32_imm(SCR1, REG_CTX, OFF_VU0_CALL_ADDR);
    a.movz32(SCR1, 1, 0);
    a.strb_imm(SCR1, REG_CTX, OFF_VU0_CALL_DUE);
    a.movz32(SCR1, u16::from(VU0_RUNS), 0);
    a.strb_imm(SCR1, REG_CTX, OFF_VU0_BUSY);
    let lbl_keep_limit = a.new_label();
    a.cmp_reg64(SCR2, REG_LIM);
    a.b_cond(Cond::Cs, lbl_keep_limit);
    a.mov_reg64(REG_LIM, SCR2);
    a.str64_imm(SCR2, REG_CTX, OFF_LIMIT);
    a.bind(lbl_keep_limit);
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
        op::COP0 => w.rs() == 0x00 || (w.rs() == 0x10 && matches!(w.funct(), 0x38 | 0x39)),
        op::CACHE => (w.rt() as u8) != 0x0E,
        op::COP1 => match w.rs() {
            0x00 | 0x02 | 0x04 | 0x06 => true,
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
            0x14 => w.funct() == 0x20,
            _ => false,
        },
        op::COP2 => w.rs() != 0x08,
        _ => false,
    }
}

// =============================================================================
// Inline Non-Branch Instruction Emission
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn emit_inline_insn(
    a: &mut Asm,
    w: Word,
    cur_pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: u32,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
    cold_mem_stubs: &mut Vec<ColdMemStub>,
) {
    if w.0 == 0 {
        return;
    }
    let rs = w.rs();
    let rt = w.rt();
    let rd = w.rd();

    match w.op() {
        op::PREF => {}
        op::LUI => {
            let val = (i32::from(w.simm() as i16)) << 16;
            ra.write_imm_sext32(a, rt, val);
        }
        op::ADDIU => {
            if rt != 0 {
                let simm = w.simm();
                if rs == 0 {
                    ra.write_imm_sext32(a, rt, simm);
                } else {
                    let s = ra.load_src64(a, rs, SCR0);
                    let dst = ra.dest_reg_or(rt, SCR0);
                    if (0..=0x0FFF).contains(&simm) {
                        a.add_imm32(dst, s, simm as u16);
                    } else if (-0x0FFF..0).contains(&simm) {
                        a.sub_imm32(dst, s, (-simm) as u16);
                    } else {
                        a.mov_imm32(SCR1, simm as u32);
                        a.add_reg32(dst, s, SCR1);
                    }
                    a.sxtw64(dst, dst);
                    ra.commit_dest(a, rt, dst);
                }
            }
        }
        op::ADDI => {
            let simm = w.simm();
            if rs == 0 {
                if rt != 0 {
                    ra.write_imm_sext32(a, rt, simm);
                }
            } else {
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
                let s = ra.load_src64(a, rs, SCR1);
                if (0..=0x0FFF).contains(&simm) {
                    a.adds_imm32(SCR0, s, simm as u16);
                } else if (-0x0FFF..0).contains(&simm) {
                    a.subs_imm32(SCR0, s, (-simm) as u16);
                } else {
                    a.mov_imm32(SCR2, simm as u32);
                    a.adds_reg32(SCR0, s, SCR2);
                }
                a.b_cond(Cond::Vs, slow);
                if rt != 0 {
                    a.sxtw64(SCR0, SCR0);
                    ra.commit_dest(a, rt, SCR0);
                }
            }
        }
        op::DADDIU => {
            if rt != 0 {
                let simm = w.simm();
                if rs == 0 {
                    ra.write_imm_sext32(a, rt, simm);
                } else {
                    let s = ra.load_src64(a, rs, SCR0);
                    let dst = ra.dest_reg_or(rt, SCR0);
                    if (0..=0x0FFF).contains(&simm) {
                        a.add_imm64(dst, s, simm as u16);
                    } else if (-0x0FFF..0).contains(&simm) {
                        a.sub_imm64(dst, s, (-simm) as u16);
                    } else {
                        a.mov_imm64(SCR1, i64::from(simm) as u64);
                        a.add_reg64(dst, s, SCR1);
                    }
                    ra.commit_dest(a, rt, dst);
                }
            }
        }
        op::DADDI => {
            let simm = w.simm();
            if rs == 0 {
                if rt != 0 {
                    ra.write_imm_sext32(a, rt, simm);
                }
            } else {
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
                let s = ra.load_src64(a, rs, SCR1);
                if (0..=0x0FFF).contains(&simm) {
                    a.adds_imm64(SCR0, s, simm as u16);
                } else if (-0x0FFF..0).contains(&simm) {
                    a.subs_imm64(SCR0, s, (-simm) as u16);
                } else {
                    a.mov_imm64(SCR2, i64::from(simm) as u64);
                    a.adds_reg64(SCR0, s, SCR2);
                }
                a.b_cond(Cond::Vs, slow);
                if rt != 0 {
                    ra.commit_dest(a, rt, SCR0);
                }
            }
        }
        op::SLTI => {
            if rt != 0 {
                let simm = w.simm();
                if rs == 0 {
                    ra.write_imm_sext32(a, rt, i32::from(0 < simm));
                } else {
                    let s = ra.load_src64(a, rs, SCR0);
                    if (0..=0x0FFF).contains(&simm) {
                        a.cmp_imm64(s, simm as u16);
                    } else if (-0x0FFF..0).contains(&simm) {
                        a.cmn_imm64(s, (-simm) as u16);
                    } else {
                        a.mov_imm64(SCR1, i64::from(simm) as u64);
                        a.cmp_reg64(s, SCR1);
                    }
                    let dst = ra.dest_reg_or(rt, SCR0);
                    a.cset64(dst, Cond::Lt);
                    ra.commit_dest(a, rt, dst);
                }
            }
        }
        op::SLTIU => {
            if rt != 0 {
                let simm = w.simm();
                if rs == 0 {
                    ra.write_imm_sext32(a, rt, i32::from(simm != 0));
                } else {
                    let s = ra.load_src64(a, rs, SCR0);
                    if (0..=0x0FFF).contains(&simm) {
                        a.cmp_imm64(s, simm as u16);
                    } else {
                        a.mov_imm64(SCR1, i64::from(simm) as u64);
                        a.cmp_reg64(s, SCR1);
                    }
                    let dst = ra.dest_reg_or(rt, SCR0);
                    a.cset64(dst, Cond::Cc);
                    ra.commit_dest(a, rt, dst);
                }
            }
        }
        op::ANDI => {
            if rt != 0 {
                let imm = u64::from(w.imm());
                if rs == 0 || imm == 0 {
                    let dst = ra.dest_reg_or(rt, SCR0);
                    a.movz64(dst, 0, 0);
                    ra.commit_dest(a, rt, dst);
                } else {
                    let s = ra.load_src64(a, rs, SCR0);
                    let dst = ra.dest_reg_or(rt, SCR0);
                    if !a.try_and_imm64(dst, s, imm) {
                        a.movz64(SCR1, w.imm(), 0);
                        a.and_reg64(dst, s, SCR1);
                    }
                    ra.commit_dest(a, rt, dst);
                }
            }
        }
        op::ORI => {
            if rt != 0 {
                let imm = u64::from(w.imm());
                if rs == 0 {
                    let dst = ra.dest_reg_or(rt, SCR0);
                    a.movz64(dst, w.imm(), 0);
                    ra.commit_dest(a, rt, dst);
                } else {
                    let s = ra.load_src64(a, rs, SCR0);
                    let dst = ra.dest_reg_or(rt, SCR0);
                    if imm == 0 {
                        if dst != s {
                            a.mov_reg64(dst, s);
                        }
                    } else if !a.try_orr_imm64(dst, s, imm) {
                        a.movz64(SCR1, w.imm(), 0);
                        a.orr_reg64(dst, s, SCR1);
                    }
                    ra.commit_dest(a, rt, dst);
                }
            }
        }
        op::XORI => {
            if rt != 0 {
                let imm = u64::from(w.imm());
                if rs == 0 {
                    let dst = ra.dest_reg_or(rt, SCR0);
                    a.movz64(dst, w.imm(), 0);
                    ra.commit_dest(a, rt, dst);
                } else {
                    let s = ra.load_src64(a, rs, SCR0);
                    let dst = ra.dest_reg_or(rt, SCR0);
                    if imm == 0 {
                        if dst != s {
                            a.mov_reg64(dst, s);
                        }
                    } else if !a.try_eor_imm64(dst, s, imm) {
                        a.movz64(SCR1, w.imm(), 0);
                        a.eor_reg64(dst, s, SCR1);
                    }
                    ra.commit_dest(a, rt, dst);
                }
            }
        }
        op::SPECIAL => {
            emit_special(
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
            );
        }
        op::REGIMM => {
            // MTSAB / MTSAH: `ee.sa` is stored in bytes (`0..=15`) matching `ps2-ee`
            // (`MTSAB`: `(gpr[rs] ^ imm) & 0xF`, `MTSAH`: `((gpr[rs] ^ imm) & 0x7) * 2`).
            let s = ra.load_src64(a, rs, SCR0);
            let imm = w.imm();
            a.movz32(SCR1, imm, 0);
            a.eor_reg32(SCR0, s, SCR1);
            if w.rt() == regimm::MTSAB {
                let _ = a.try_and_imm32(SCR0, SCR0, 0xF);
            } else {
                let _ = a.try_and_imm32(SCR0, SCR0, 0x7);
                a.lsl_imm32(SCR0, SCR0, 1);
            }
            a.str32_imm(SCR0, REG_CTX, OFF_SA);
        }
        op::MMI => {
            emit_mmi(a, w, rs, rt, rd, ra, guards);
        }
        op::COP0 => {
            emit_cop0(
                a,
                w,
                rt,
                cur_pc,
                next_pc,
                in_delay_slot,
                cycles_before,
                ra,
                guards,
                slow_stubs,
            );
        }
        op::CACHE => {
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
                a.ldrb_imm(SCR0, REG_CTX, OFF_COP0_USABLE);
                a.cbz32(SCR0, slow_cop0);
                guards.cop0_checked = true;
            }
            if !is_btac_nop {
                let slow = a.new_label();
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
                a.mov_reg64(Reg::X0, REG_CTX);
                a.mov_imm32(Reg::X1, w.0);
                a.ldr64_imm(SCR_TMP, REG_CTX, OFF_CACHE_HELPER);
                a.blr(SCR_TMP);
                a.cbnz32(Reg::X0, slow);
                guards.cop2_consts_loaded = false;
            }
        }
        op::COP1 => {
            emit_cop1(a, w, cur_pc, next_pc, in_delay_slot, cycles_before, ra, guards, slow_stubs);
        }
        op::COP2 => {
            if !guards.cu2_checked {
                let slow_guard = a.new_label();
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
                    dirty_mask: ra.current_dirty_mask(),
                    fpr_dirty_mask: guards.fpr.current_dirty_mask(),
                });
                a.ldrb_imm(SCR0, REG_CTX, OFF_CU2_ENABLED);
                a.cbz32(SCR0, slow_guard);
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

            // Fast inline 128-bit NEON path for QMFC2/QMTC2/CFC2/CTC2, VCLIP, and hot
            // VU0 macro-mode vector ops guarded by fine-grained `ctx.vu0_busy` masks,
            // plus deferred `VCALLMS`, with cold helper fallbacks emitted out-of-line.
            if let Some(unless) = cop2_inline_unless(w.0) {
                if is_vcallms(w.0) {
                    let dirty_before = ra.current_dirty_mask();
                    let valid_after = ra.valid_mask;
                    let fpr_dirty_before = guards.fpr.current_dirty_mask();
                    let fpr_valid_after = guards.fpr.valid_mask;
                    let lbl_helper = a.new_label();
                    let lbl_cop2_done = a.new_label();
                    let check_bits = unless & !guards.vu0_idle_mask;
                    if check_bits != 0 {
                        a.ldrb_imm(SCR0, REG_CTX, OFF_VU0_BUSY);
                        emit_tst_mask32(a, SCR0, u32::from(check_bits), SCR1);
                        a.b_cond(Cond::Ne, lbl_helper);
                    }
                    emit_vu0_call(a, w.0, cycles_before, lbl_helper);
                    guards.vu0_idle_mask = 0;
                    a.bind(lbl_cop2_done);
                    guards.cop2_cold.push(Cop2ColdStub {
                        label: lbl_helper,
                        sync_retry: None,
                        lbl_done: lbl_cop2_done,
                        slow_helper,
                        stall_limit,
                        word: w.0,
                        cycles_before,
                        dirty_before,
                        valid_after,
                        fpr_dirty_before,
                        fpr_valid_after,
                        reload_cop2_consts: guards.cop2_consts_loaded,
                    });
                } else {
                    let fmt = ((w.0 >> 21) & 0x1F) as u8;
                    if fmt == 0x06 {
                        // Ensure `CTC2` source is loaded before splitting hot/cold paths.
                        let _ = ra.ensure_loaded(a, rt);
                    }
                    let dirty_before = ra.current_dirty_mask();
                    let fpr_dirty_before = guards.fpr.current_dirty_mask();
                    let fpr_valid_after = guards.fpr.valid_mask;
                    let reload_consts_before = guards.cop2_consts_loaded;
                    let lbl_helper = a.new_label();
                    let lbl_cop2_done = a.new_label();
                    let check_bits = unless & !guards.vu0_idle_mask;
                    // For inlineable VU0 macro-mode vector ops (`fmt >= 0x10`, excluding
                    // `VNOP`/`VWAITQ`), drain VU0 via `VNOP`/`VWAITQ` and jump back to
                    // execute the vector op in hardware NEON instead of Rust software float.
                    let func = (w.0 & 0x3F) as u8;
                    let is_nop_or_waitq = func >= 0x3C
                        && matches!((func & 3) | ((((w.0 >> 6) & 0x1F) as u8) << 2), 0x2F | 0x3B);
                    let sync_retry = if check_bits != 0 && fmt >= 0x10 && !is_nop_or_waitq {
                        let lbl_sync = a.new_label();
                        let lbl_inline = a.new_label();
                        let sync_word = if (unless & VU0_DIVIDES) != 0 {
                            0x4A00_03BFu32 // VWAITQ
                        } else {
                            0x4A00_02FFu32 // VNOP
                        };
                        Some((lbl_sync, lbl_inline, sync_word, unless, reload_consts_before))
                    } else {
                        None
                    };
                    let busy_target = sync_retry.map_or(lbl_helper, |(lbl_sync, ..)| lbl_sync);
                    if check_bits != 0 {
                        a.ldrb_imm(SCR0, REG_CTX, OFF_VU0_BUSY);
                        if check_bits == VU0_RUNS {
                            a.tbnz(SCR0, 0, busy_target);
                        } else {
                            emit_tst_mask32(a, SCR0, u32::from(check_bits), SCR1);
                            a.b_cond(Cond::Ne, busy_target);
                        }
                    }
                    if let Some((_, lbl_inline, ..)) = sync_retry {
                        a.bind(lbl_inline);
                    }
                    let skip_flags = !in_delay_slot
                        && guards.fast_math
                        && ((guards.cop2_skip_flags >> cycles_before) & 1 != 0);
                    emit_cop2_neon(a, w.0, lbl_helper, skip_flags, in_delay_slot, ra, guards);
                    let valid_after = ra.valid_mask;
                    a.bind(lbl_cop2_done);
                    if fmt >= 0x10 || ((w.0 & 1) != 0 && matches!(fmt, 0x01 | 0x02)) {
                        guards.vu0_idle_mask |= unless;
                    } else if fmt == 0x06 {
                        guards.vu0_idle_mask = 0;
                    }
                    guards.cop2_cold.push(Cop2ColdStub {
                        label: lbl_helper,
                        sync_retry,
                        lbl_done: lbl_cop2_done,
                        slow_helper,
                        stall_limit,
                        word: w.0,
                        cycles_before,
                        dirty_before,
                        valid_after,
                        fpr_dirty_before,
                        fpr_valid_after,
                        reload_cop2_consts: guards.cop2_consts_loaded,
                    });
                }
            } else {
                let fmt = ((w.0 >> 21) & 0x1F) as u8;
                guards.vu0_idle_mask = 0;
                guards.cop2_consts_loaded = false;
                if fmt >= 0x10 {
                    // Macro-mode COP2 ops never read or write EE GPRs/FPRs: flush before `BLR`
                    // so `slow_helper`/`stall_limit` see clean state, then reload caller-saved
                    // GPRs and FPRs while keeping callee-saved `X25..=X28` resident.
                    let dirty_ra = ra.current_dirty_mask();
                    let valid_cs = ra.valid_mask & CALLER_SAVED_SLOT_MASK;
                    let dirty_fpr = guards.fpr.current_dirty_mask();
                    let valid_fpr = guards.fpr.valid_mask;
                    ra.emit_flush_mask(a, dirty_ra);
                    guards.fpr.emit_flush_mask(a, dirty_fpr);
                    if !ra.is_self_loop {
                        ra.dirty_mask = 0;
                    }
                    if !guards.fpr.is_self_loop {
                        guards.fpr.dirty_mask = 0;
                    }
                    a.mov_reg64(Reg::X0, REG_CTX);
                    a.mov_imm32(Reg::X1, w.0);
                    if cycles_before > 0 {
                        a.add_imm64(Reg::X2, REG_CYC, cycles_before as u16);
                    } else {
                        a.mov_reg64(Reg::X2, REG_CYC);
                    }
                    a.ldr64_imm(SCR_TMP, REG_CTX, OFF_COP2_HELPER);
                    a.blr(SCR_TMP);
                    a.cmp_imm32(Reg::X0, 1);
                    a.b_cond(Cond::Eq, slow_helper);
                    a.b_cond(Cond::Hi, stall_limit);
                    // Status 0: fold any VU0 interlock stall delta and updated limit.
                    a.ldr64_imm(REG_LIM, REG_CTX, OFF_LIMIT);
                    a.ldr64_imm(SCR1, REG_CTX, OFF_STALL_DELTA);
                    a.add_reg64(REG_CYC, REG_CYC, SCR1);
                    ra.emit_reload_mask(a, valid_cs);
                    guards.fpr.emit_reload_mask(a, valid_fpr);
                } else {
                    ra.flush_and_invalidate_all(a);
                    guards.fpr.flush_and_invalidate_all(a);
                    a.mov_reg64(Reg::X0, REG_CTX);
                    a.mov_imm32(Reg::X1, w.0);
                    if cycles_before > 0 {
                        a.add_imm64(Reg::X2, REG_CYC, cycles_before as u16);
                    } else {
                        a.mov_reg64(Reg::X2, REG_CYC);
                    }
                    a.ldr64_imm(SCR_TMP, REG_CTX, OFF_COP2_HELPER);
                    a.blr(SCR_TMP);
                    a.cmp_imm32(Reg::X0, 1);
                    a.b_cond(Cond::Eq, slow_helper);
                    a.b_cond(Cond::Hi, stall_limit);
                    // Status 0: fold any VU0 interlock stall delta and updated limit.
                    a.ldr64_imm(REG_LIM, REG_CTX, OFF_LIMIT);
                    a.ldr64_imm(SCR1, REG_CTX, OFF_STALL_DELTA);
                    a.add_reg64(REG_CYC, REG_CYC, SCR1);
                }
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
        _ => unreachable!("non-inlineable op passed to emit_inline_insn"),
    }
}

// =============================================================================
// SPECIAL ALU, Multiply & Divide
// =============================================================================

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
    ra.load_into_r32(a, SCR0, rs);
    ra.load_into_r32(a, SCR1, rt);
    a.cbz32(SCR1, lbl_div0);

    if is_unsigned {
        a.udiv32(SCR2, SCR0, SCR1);
        a.msub32(SCR3, SCR2, SCR1, SCR0);
        a.sxtw64(SCR2, SCR2);
        a.sxtw64(SCR3, SCR3);
        a.str64_imm(SCR2, REG_CTX, off_lo);
        a.str64_imm(SCR3, REG_CTX, off_hi);
        a.b(lbl_done);

        a.bind(lbl_div0);
        a.movn64(SCR2, 0, 0); // -1
        a.sxtw64(SCR3, SCR0);
        a.str64_imm(SCR2, REG_CTX, off_lo);
        a.str64_imm(SCR3, REG_CTX, off_hi);
        a.bind(lbl_done);
    } else {
        let lbl_normal = a.new_label();
        a.cmn_imm32(SCR1, 1); // rt == -1?
        a.b_cond(Cond::Ne, lbl_normal);
        a.mov_imm32(SCR2, i32::MIN as u32);
        a.cmp_reg32(SCR0, SCR2);
        a.b_cond(Cond::Ne, lbl_normal);
        a.sxtw64(SCR2, SCR2);
        a.str64_imm(SCR2, REG_CTX, off_lo);
        a.str64_imm(Reg::Xzr, REG_CTX, off_hi);
        a.b(lbl_done);

        a.bind(lbl_normal);
        a.sdiv32(SCR2, SCR0, SCR1);
        a.msub32(SCR3, SCR2, SCR1, SCR0);
        a.sxtw64(SCR2, SCR2);
        a.sxtw64(SCR3, SCR3);
        a.str64_imm(SCR2, REG_CTX, off_lo);
        a.str64_imm(SCR3, REG_CTX, off_hi);
        a.b(lbl_done);

        a.bind(lbl_div0);
        a.sxtw64(SCR3, SCR0);
        a.str64_imm(SCR3, REG_CTX, off_hi);
        // lo = if (rs as i32) < 0 { 1 } else { -1 }
        a.movz64(SCR2, 1, 0);
        a.movn64(SCR3, 0, 0);
        a.cmp_imm32(SCR0, 0);
        a.csel64(SCR2, SCR2, SCR3, Cond::Lt);
        a.str64_imm(SCR2, REG_CTX, off_lo);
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
    cycles_before: u32,
    ra: &mut EeRegAlloc,
    fpr_dirty_mask: u16,
    slow_stubs: &mut Vec<SlowStub>,
) {
    match w.funct() {
        special::SYNC => {}
        special::SLL => {
            if rd != 0 {
                let t = ra.load_src64(a, rt, SCR0);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.lsl_imm32(dst, t, w.sa());
                a.sxtw64(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SRL => {
            if rd != 0 {
                let t = ra.load_src64(a, rt, SCR0);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.lsr_imm32(dst, t, w.sa());
                a.sxtw64(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SRA => {
            if rd != 0 {
                let t = ra.load_src64(a, rt, SCR0);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.asr_imm32(dst, t, w.sa());
                a.sxtw64(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SLLV | special::SRLV | special::SRAV => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR1);
                let t = ra.load_src64(a, rt, SCR0);
                let dst = ra.dest_reg_or(rd, SCR0);
                match w.funct() {
                    special::SLLV => a.lsl_reg32(dst, t, s),
                    special::SRLV => a.lsr_reg32(dst, t, s),
                    _ => a.asr_reg32(dst, t, s),
                }
                a.sxtw64(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSLL | special::DSLL32 => {
            if rd != 0 {
                let t = ra.load_src64(a, rt, SCR0);
                let dst = ra.dest_reg_or(rd, SCR0);
                let sh = w.sa() + if w.funct() == special::DSLL32 { 32 } else { 0 };
                a.lsl_imm64(dst, t, sh);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSRL | special::DSRL32 => {
            if rd != 0 {
                let t = ra.load_src64(a, rt, SCR0);
                let dst = ra.dest_reg_or(rd, SCR0);
                let sh = w.sa() + if w.funct() == special::DSRL32 { 32 } else { 0 };
                a.lsr_imm64(dst, t, sh);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSRA | special::DSRA32 => {
            if rd != 0 {
                let t = ra.load_src64(a, rt, SCR0);
                let dst = ra.dest_reg_or(rd, SCR0);
                let sh = w.sa() + if w.funct() == special::DSRA32 { 32 } else { 0 };
                a.asr_imm64(dst, t, sh);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSLLV | special::DSRLV | special::DSRAV => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR1);
                let t = ra.load_src64(a, rt, SCR0);
                let dst = ra.dest_reg_or(rd, SCR0);
                match w.funct() {
                    special::DSLLV => a.lsl_reg64(dst, t, s),
                    special::DSRLV => a.lsr_reg64(dst, t, s),
                    _ => a.asr_reg64(dst, t, s),
                }
                ra.commit_dest(a, rd, dst);
            }
        }
        special::ADDU => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR0);
                let t = ra.load_src64(a, rt, SCR1);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.add_reg32(dst, s, t);
                a.sxtw64(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SUBU => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR0);
                let t = ra.load_src64(a, rt, SCR1);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.sub_reg32(dst, s, t);
                a.sxtw64(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::ADD | special::SUB => {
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
                fpr_dirty_mask,
            });
            let s = ra.load_src64(a, rs, SCR1);
            let t = ra.load_src64(a, rt, SCR2);
            if w.funct() == special::ADD {
                a.adds_reg32(SCR0, s, t);
            } else {
                a.subs_reg32(SCR0, s, t);
            }
            a.b_cond(Cond::Vs, slow);
            if rd != 0 {
                a.sxtw64(SCR0, SCR0);
                ra.commit_dest(a, rd, SCR0);
            }
        }
        special::DADDU => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR0);
                let t = ra.load_src64(a, rt, SCR1);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.add_reg64(dst, s, t);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DSUBU => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR0);
                let t = ra.load_src64(a, rt, SCR1);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.sub_reg64(dst, s, t);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::DADD | special::DSUB => {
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
                fpr_dirty_mask,
            });
            let s = ra.load_src64(a, rs, SCR1);
            let t = ra.load_src64(a, rt, SCR2);
            if w.funct() == special::DADD {
                a.adds_reg64(SCR0, s, t);
            } else {
                a.subs_reg64(SCR0, s, t);
            }
            a.b_cond(Cond::Vs, slow);
            if rd != 0 {
                ra.commit_dest(a, rd, SCR0);
            }
        }
        special::AND => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR0);
                let t = ra.load_src64(a, rt, SCR1);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.and_reg64(dst, s, t);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::OR => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR0);
                let t = ra.load_src64(a, rt, SCR1);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.orr_reg64(dst, s, t);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::XOR => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR0);
                let t = ra.load_src64(a, rt, SCR1);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.eor_reg64(dst, s, t);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::NOR => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR0);
                let t = ra.load_src64(a, rt, SCR1);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.orr_reg64(dst, s, t);
                a.mvn64(dst, dst);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::SLT | special::SLTU => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR0);
                let t = ra.load_src64(a, rt, SCR1);
                a.cmp_reg64(s, t);
                let dst = ra.dest_reg_or(rd, SCR0);
                a.cset64(dst, if w.funct() == special::SLT { Cond::Lt } else { Cond::Cc });
                ra.commit_dest(a, rd, dst);
            }
        }
        special::MOVZ | special::MOVN => {
            if rd != 0 {
                let s = ra.load_src64(a, rs, SCR0);
                let t = ra.load_src64(a, rt, SCR1);
                let d_cur = ra.load_src64(a, rd, SCR2);
                a.cmp_reg64(t, Reg::Xzr);
                let dst = ra.dest_reg_or(rd, SCR0);
                let cond = if w.funct() == special::MOVZ { Cond::Eq } else { Cond::Ne };
                a.csel64(dst, s, d_cur, cond);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::MULT | special::MULTU => {
            let s = ra.load_src64(a, rs, SCR0);
            let t = ra.load_src64(a, rt, SCR1);
            if w.funct() == special::MULT {
                a.smull(SCR2, s, t);
            } else {
                a.umull(SCR2, s, t);
            }
            a.sxtw64(SCR0, SCR2);
            a.asr_imm64(SCR1, SCR2, 32);
            a.str64_imm(SCR0, REG_CTX, OFF_LO);
            a.str64_imm(SCR1, REG_CTX, OFF_HI);
            if rd != 0 {
                ra.commit_dest(a, rd, SCR0);
            }
        }
        special::DIV | special::DIVU => {
            emit_inline_div(a, rs, rt, w.funct() == special::DIVU, false, ra);
        }
        special::MFHI => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, SCR0);
                a.ldr64_imm(dst, REG_CTX, OFF_HI);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::MTHI => {
            let s = ra.load_src64(a, rs, SCR0);
            a.str64_imm(s, REG_CTX, OFF_HI);
        }
        special::MFLO => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, SCR0);
                a.ldr64_imm(dst, REG_CTX, OFF_LO);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::MTLO => {
            let s = ra.load_src64(a, rs, SCR0);
            a.str64_imm(s, REG_CTX, OFF_LO);
        }
        special::MFSA => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, SCR0);
                a.ldr32_imm(dst, REG_CTX, OFF_SA);
                let _ = a.try_and_imm32(dst, dst, 0x0F);
                ra.commit_dest(a, rd, dst);
            }
        }
        special::MTSA => {
            let s = ra.load_src64(a, rs, SCR0);
            let _ = a.try_and_imm32(SCR1, s, 0x0F);
            a.str32_imm(SCR1, REG_CTX, OFF_SA);
        }
        _ => unreachable!("non-inlineable SPECIAL funct"),
    }
}

// =============================================================================
// 128-bit NEON MMI Emission
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn emit_mmi(
    a: &mut Asm,
    w: Word,
    rs: usize,
    rt: usize,
    rd: usize,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
) {
    match w.funct() {
        0x00 | 0x01 | 0x20 | 0x21 => {
            // MADD / MADDU / MADD1 / MADDU1
            let is_unsigned = (w.funct() & 1) != 0;
            let is_pipe1 = (w.funct() & 0x20) != 0;
            let (off_lo, off_hi) = if is_pipe1 { (OFF_LO1, OFF_HI1) } else { (OFF_LO, OFF_HI) };
            let s = ra.load_src64(a, rs, SCR0);
            let t = ra.load_src64(a, rt, SCR1);
            if is_unsigned {
                a.umull(SCR2, s, t);
            } else {
                a.smull(SCR2, s, t);
            }
            // acc = ((hi as u32 as u64) << 32) | (lo as u32 as u64)
            a.ldr32_imm(SCR0, REG_CTX, off_hi);
            a.ldr32_imm(SCR1, REG_CTX, off_lo);
            a.add_shifted64(SCR0, SCR1, SCR0, Shift::Lsl, 32);
            a.add_reg64(SCR2, SCR2, SCR0);
            a.sxtw64(SCR0, SCR2);
            a.asr_imm64(SCR1, SCR2, 32);
            a.str64_imm(SCR0, REG_CTX, off_lo);
            a.str64_imm(SCR1, REG_CTX, off_hi);
            if rd != 0 {
                ra.commit_dest(a, rd, SCR0);
            }
        }
        0x10 => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, SCR0);
                a.ldr64_imm(dst, REG_CTX, OFF_HI1);
                ra.commit_dest(a, rd, dst);
            }
        }
        0x11 => {
            let s = ra.load_src64(a, rs, SCR0);
            a.str64_imm(s, REG_CTX, OFF_HI1);
        }
        0x12 => {
            if rd != 0 {
                let dst = ra.dest_reg_or(rd, SCR0);
                a.ldr64_imm(dst, REG_CTX, OFF_LO1);
                ra.commit_dest(a, rd, dst);
            }
        }
        0x13 => {
            let s = ra.load_src64(a, rs, SCR0);
            a.str64_imm(s, REG_CTX, OFF_LO1);
        }
        0x18 | 0x19 => {
            let s = ra.load_src64(a, rs, SCR0);
            let t = ra.load_src64(a, rt, SCR1);
            if w.funct() == 0x18 {
                a.smull(SCR2, s, t);
            } else {
                a.umull(SCR2, s, t);
            }
            a.sxtw64(SCR0, SCR2);
            a.asr_imm64(SCR1, SCR2, 32);
            a.str64_imm(SCR0, REG_CTX, OFF_LO1);
            a.str64_imm(SCR1, REG_CTX, OFF_HI1);
            if rd != 0 {
                ra.commit_dest(a, rd, SCR0);
            }
        }
        0x1A | 0x1B => {
            emit_inline_div(a, rs, rt, w.funct() == 0x1B, true, ra);
        }
        // --- Parallel immediate shifts (PSLLH/PSRLH/PSRAH/PSLLW/PSRLW/PSRAW) ---
        0x34 | 0x36 | 0x37 | 0x3C | 0x3E | 0x3F => {
            if rd != 0 {
                a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rt));
                let sa = w.sa();
                match w.funct() {
                    0x34 => a.v_shl_imm(VecSize::H8, VReg::V0, VReg::V0, sa & 0x0F),
                    0x36 => {
                        let sh = sa & 0x0F;
                        if sh > 0 {
                            a.v_ushr_imm(VecSize::H8, VReg::V0, VReg::V0, sh);
                        }
                    }
                    0x37 => {
                        let sh = sa & 0x0F;
                        if sh > 0 {
                            a.v_sshr_imm(VecSize::H8, VReg::V0, VReg::V0, sh);
                        }
                    }
                    0x3C => a.v_shl_imm(VecSize::S4, VReg::V0, VReg::V0, sa & 0x1F),
                    0x3E => {
                        let sh = sa & 0x1F;
                        if sh > 0 {
                            a.v_ushr_imm(VecSize::S4, VReg::V0, VReg::V0, sh);
                        }
                    }
                    _ => {
                        let sh = sa & 0x1F;
                        if sh > 0 {
                            a.v_sshr_imm(VecSize::S4, VReg::V0, VReg::V0, sh);
                        }
                    }
                }
                a.str_q_imm(VReg::V0, REG_GPR, gpr_lo(rd));
            }
        }
        // --- MMI0 (`funct == 0x08`) ---
        0x08 if is_inline_neon_mmi(w) => {
            if rd != 0 {
                a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rs));
                a.ldr_q_imm(VReg::V1, REG_GPR, gpr_lo(rt));
                match w.sa() {
                    0x00 => a.v_add(VecSize::S4, VReg::V0, VReg::V0, VReg::V1),
                    0x01 => a.v_sub(VecSize::S4, VReg::V0, VReg::V0, VReg::V1),
                    0x02 => a.v_cmgt(VecSize::S4, VReg::V0, VReg::V0, VReg::V1),
                    0x04 => a.v_add(VecSize::H8, VReg::V0, VReg::V0, VReg::V1),
                    0x05 => a.v_sub(VecSize::H8, VReg::V0, VReg::V0, VReg::V1),
                    0x06 => a.v_cmgt(VecSize::H8, VReg::V0, VReg::V0, VReg::V1),
                    0x07 => a.v_smax(VecSize::H8, VReg::V0, VReg::V0, VReg::V1),
                    0x08 => a.v_add(VecSize::B16, VReg::V0, VReg::V0, VReg::V1),
                    0x09 => a.v_sub(VecSize::B16, VReg::V0, VReg::V0, VReg::V1),
                    0x0A => a.v_cmgt(VecSize::B16, VReg::V0, VReg::V0, VReg::V1),
                    0x12 => a.v_zip1(VecSize::S4, VReg::V0, VReg::V1, VReg::V0), // PEXTLW
                    0x13 => a.v_uzp1(VecSize::S4, VReg::V0, VReg::V1, VReg::V0), // PPACW
                    0x14 => a.v_sqadd(VecSize::H8, VReg::V0, VReg::V0, VReg::V1),
                    0x15 => a.v_sqsub(VecSize::H8, VReg::V0, VReg::V0, VReg::V1),
                    0x16 => a.v_zip1(VecSize::H8, VReg::V0, VReg::V1, VReg::V0), // PEXTLH
                    0x17 => a.v_uzp1(VecSize::H8, VReg::V0, VReg::V1, VReg::V0), // PPACH
                    0x18 => a.v_sqadd(VecSize::B16, VReg::V0, VReg::V0, VReg::V1),
                    0x19 => a.v_sqsub(VecSize::B16, VReg::V0, VReg::V0, VReg::V1),
                    0x1A => a.v_zip1(VecSize::B16, VReg::V0, VReg::V1, VReg::V0), // PEXTLB
                    0x1B => a.v_uzp1(VecSize::B16, VReg::V0, VReg::V1, VReg::V0), // PPACB
                    _ => unreachable!(),
                }
                a.str_q_imm(VReg::V0, REG_GPR, gpr_lo(rd));
            }
        }
        // --- MMI1 (`funct == 0x28`) ---
        0x28 if is_inline_neon_mmi(w) => {
            if rd != 0 {
                a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rs));
                a.ldr_q_imm(VReg::V1, REG_GPR, gpr_lo(rt));
                match w.sa() {
                    0x02 => a.v_cmeq(VecSize::S4, VReg::V0, VReg::V0, VReg::V1),
                    0x06 => a.v_cmeq(VecSize::H8, VReg::V0, VReg::V0, VReg::V1),
                    0x07 => a.v_smin(VecSize::H8, VReg::V0, VReg::V0, VReg::V1),
                    0x0A => a.v_cmeq(VecSize::B16, VReg::V0, VReg::V0, VReg::V1),
                    0x12 => a.v_zip2(VecSize::S4, VReg::V0, VReg::V1, VReg::V0), // PEXTUW
                    0x14 => a.v_uqadd(VecSize::H8, VReg::V0, VReg::V0, VReg::V1),
                    0x15 => a.v_uqsub(VecSize::H8, VReg::V0, VReg::V0, VReg::V1),
                    0x16 => a.v_zip2(VecSize::H8, VReg::V0, VReg::V1, VReg::V0), // PEXTUH
                    0x18 => a.v_uqadd(VecSize::B16, VReg::V0, VReg::V0, VReg::V1),
                    0x19 => a.v_uqsub(VecSize::B16, VReg::V0, VReg::V0, VReg::V1),
                    0x1A => a.v_zip2(VecSize::B16, VReg::V0, VReg::V1, VReg::V0), // PEXTUB
                    _ => unreachable!(),
                }
                a.str_q_imm(VReg::V0, REG_GPR, gpr_lo(rd));
            }
        }
        // --- MMI2 (`funct == 0x09`) ---
        0x09 if is_inline_neon_mmi(w) => {
            if rd != 0 {
                match w.sa() {
                    0x0A => {
                        // PINTH: [rt[0], rs[4], rt[1], rs[5], rt[2], rs[6], rt[3], rs[7]]
                        a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rt));
                        a.ldr_q_imm(VReg::V1, REG_GPR, gpr_lo(rs));
                        a.v_ext(VReg::V1, VReg::V1, VReg::V1, 8);
                        a.v_zip1(VecSize::H8, VReg::V0, VReg::V0, VReg::V1);
                    }
                    0x0E => {
                        // PCPYLD: [rt.lo, rs.lo]
                        a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rt));
                        a.ldr_q_imm(VReg::V1, REG_GPR, gpr_lo(rs));
                        a.v_zip1(VecSize::D2, VReg::V0, VReg::V0, VReg::V1);
                    }
                    0x12 => {
                        // PAND
                        a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rs));
                        a.ldr_q_imm(VReg::V1, REG_GPR, gpr_lo(rt));
                        a.v_and(VReg::V0, VReg::V0, VReg::V1);
                    }
                    0x13 => {
                        // PXOR
                        a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rs));
                        a.ldr_q_imm(VReg::V1, REG_GPR, gpr_lo(rt));
                        a.v_eor(VReg::V0, VReg::V0, VReg::V1);
                    }
                    0x1B => {
                        // PREVH: reverse halfwords within each 64-bit half
                        a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rt));
                        a.v_rev64(VecSize::H8, VReg::V0, VReg::V0);
                    }
                    _ => unreachable!(),
                }
                a.str_q_imm(VReg::V0, REG_GPR, gpr_lo(rd));
            }
        }
        // --- MMI3 (`funct == 0x29`) ---
        0x29 if is_inline_neon_mmi(w) => {
            if rd != 0 {
                a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rs));
                a.ldr_q_imm(VReg::V1, REG_GPR, gpr_lo(rt));
                match w.sa() {
                    0x0A => a.v_trn1(VecSize::H8, VReg::V0, VReg::V1, VReg::V0), // PINTEH
                    0x0E => a.v_zip2(VecSize::D2, VReg::V0, VReg::V0, VReg::V1), // PCPYUD
                    0x12 => a.v_orr(VReg::V0, VReg::V0, VReg::V1),               // POR
                    0x13 => {
                        // PNOR
                        a.v_orr(VReg::V0, VReg::V0, VReg::V1);
                        a.v_mvn(VReg::V0, VReg::V0);
                    }
                    _ => unreachable!(),
                }
                a.str_q_imm(VReg::V0, REG_GPR, gpr_lo(rd));
            }
        }
        _ => {
            ra.flush_and_invalidate_all(a);
            guards.fpr.flush_and_invalidate_all(a);
            a.mov_reg64(Reg::X0, REG_CTX);
            a.mov_imm32(Reg::X1, w.0);
            a.ldr64_imm(SCR_TMP, REG_CTX, OFF_MMI_HELPER);
            a.blr(SCR_TMP);
            guards.cop2_consts_loaded = false;
        }
    }
}

// =============================================================================
// COP0 (`MFC0`, `EI`, `DI`) & COP1 (FPU)
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn emit_cop0(
    a: &mut Asm,
    w: Word,
    rt: usize,
    cur_pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: u32,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
) {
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
        a.ldrb_imm(SCR0, REG_CTX, OFF_COP0_USABLE);
        a.cbz32(SCR0, slow);
        guards.cop0_checked = true;
    }

    if w.rs() == 0x10 {
        // EI (0x38) / DI (0x39)
        let is_ei = w.funct() == 0x38;
        let lbl_done = a.new_label();
        a.ldrb_imm(SCR0, REG_CTX, OFF_EI_DI_ENABLED);
        a.cbz32(SCR0, lbl_done);
        a.ldr64_imm(SCR1, REG_CTX, OFF_COP0_PTR);
        a.ldr32_imm(SCR0, SCR1, OFF_COP0_STATUS);
        if is_ei {
            let _ = a.try_orr_imm32(SCR0, SCR0, status::EIE);
            a.str32_imm(SCR0, SCR1, OFF_COP0_STATUS);
            // If EI just enabled interrupts while one is pending, exit after this insn.
            let lbl_exit = a.new_label();
            slow_stubs.push(SlowStub {
                label: lbl_exit,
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
            a.b(lbl_exit);
        } else {
            let _ = a.try_and_imm32(SCR0, SCR0, !status::EIE);
            a.str32_imm(SCR0, SCR1, OFF_COP0_STATUS);
        }
        a.bind(lbl_done);
        return;
    }

    // MFC0 / MFPS / MFPC (rs == 0x00)
    if rt == 0 {
        return;
    }
    let cop_rd = w.rd() as u8;
    if cop_rd == cop0_reg::COUNT {
        a.ldr64_imm(SCR1, REG_CTX, OFF_COP0_PTR);
        a.ldr64_imm(SCR2, SCR1, OFF_COP0_TIMER_AT);
        a.ldr32_imm(SCR0, SCR1, OFF_COP0_TIMER_COUNT);
        if cycles_before > 0 {
            a.add_imm64(SCR3, REG_CYC, cycles_before as u16);
            a.sub_reg64(SCR3, SCR3, SCR2);
        } else {
            a.sub_reg64(SCR3, REG_CYC, SCR2);
        }
        a.add_reg32(SCR0, SCR0, SCR3);
        let dst = ra.dest_reg_or(rt, SCR0);
        a.sxtw64(dst, SCR0);
        ra.commit_dest(a, rt, dst);
    } else if cop_rd == cop0_reg::CAUSE {
        a.ldr64_imm(SCR1, REG_CTX, OFF_COP0_PTR);
        a.ldr32_imm(SCR0, SCR1, OFF_COP0_CAUSE);
        let _ = a.try_and_imm32(SCR0, SCR0, !ps2_ee::cop0::cause::IP_TIMER);
        a.ldrb_imm(SCR2, SCR1, OFF_COP0_TIMER_PENDING);
        a.lsl_imm32(SCR2, SCR2, 15);
        a.orr_reg32(SCR0, SCR0, SCR2);
        let dst = ra.dest_reg_or(rt, SCR0);
        a.sxtw64(dst, SCR0);
        ra.commit_dest(a, rt, dst);
    } else if let Some(off) = cop0_direct_field_offset(cop_rd) {
        a.ldr64_imm(SCR1, REG_CTX, OFF_COP0_PTR);
        let dst = ra.dest_reg_or(rt, SCR0);
        a.ldrsw_imm(dst, SCR1, off);
        ra.commit_dest(a, rt, dst);
    } else if matches!(cop_rd, cop0_reg::RANDOM | cop0_reg::PERF) {
        let cs_dirty = ra.current_dirty_mask() & CALLER_SAVED_SLOT_MASK;
        let cs_valid = ra.valid_mask & CALLER_SAVED_SLOT_MASK;
        let fpr_dirty = guards.fpr.current_dirty_mask();
        let fpr_valid = guards.fpr.valid_mask;
        ra.emit_flush_mask(a, cs_dirty);
        guards.fpr.emit_flush_mask(a, fpr_dirty);
        a.mov_reg64(Reg::X0, REG_CTX);
        a.mov_imm32(Reg::X1, w.0);
        if cycles_before > 0 {
            a.add_imm64(Reg::X2, REG_CYC, cycles_before as u16);
        } else {
            a.mov_reg64(Reg::X2, REG_CYC);
        }
        a.ldr64_imm(SCR_TMP, REG_CTX, OFF_MFC0_HELPER);
        a.blr(SCR_TMP);
        guards.cop2_consts_loaded = false;
        let dst = ra.dest_reg_or(rt, SCR0);
        let reload = match ra.slot_of(rt) {
            Some(s) => cs_valid & !(1u16 << s),
            None => cs_valid,
        };
        ra.emit_reload_mask(a, reload);
        guards.fpr.emit_reload_mask(a, fpr_valid);
        a.sxtw64(dst, Reg::X0);
        ra.commit_dest(a, rt, dst);
    } else {
        ra.write_imm_sext32(a, rt, 0);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cop1(
    a: &mut Asm,
    w: Word,
    cur_pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: u32,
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
        a.ldrb_imm(SCR0, REG_CTX, OFF_CU1_ENABLED);
        a.cbz32(SCR0, slow);
        guards.cu1_checked = true;
    }

    match fmt {
        0x00 => {
            // MFC1 rt, fs
            if ft != 0 {
                let dst = ra.dest_reg_or(ft, SCR0);
                if let Some(vf) = guards.fpr.ensure_loaded(a, fs) {
                    a.fmov_s_to_w(dst, vf);
                    a.sxtw64(dst, dst);
                } else {
                    a.ldr64_imm(SCR_FPR_BASE, REG_CTX, OFF_FPU_F_PTR);
                    a.ldrsw_imm(dst, SCR_FPR_BASE, (fs as u32) * 4);
                }
                ra.commit_dest(a, ft, dst);
            }
        }
        0x02 => {
            // CFC1 rt, fs
            if ft != 0 {
                if fs < 16 {
                    ra.write_imm_sext32(a, ft, ps2_ee::cop1::FCR0_RESET as i32);
                } else {
                    let dst = ra.dest_reg_or(ft, SCR0);
                    a.ldrsw_imm(dst, REG_CTX, OFF_FCR31);
                    ra.commit_dest(a, ft, dst);
                }
            }
        }
        0x04 => {
            // MTC1 rt, fs
            let t = ra.load_src64(a, ft, SCR0);
            guards.fpr.store_from_w32(a, fs, t);
        }
        0x06 => {
            // CTC1 rt, fs
            if fs >= 16 {
                ra.load_into_r32(a, SCR0, ft);
                a.mov_imm32(SCR1, ps2_ee::cop1::FCR31_WRITABLE_MASK);
                a.and_reg32(SCR0, SCR0, SCR1);
                a.mov_imm32(SCR1, ps2_ee::cop1::FCR31_RESET);
                a.orr_reg32(SCR0, SCR0, SCR1);
                a.str32_imm(SCR0, REG_CTX, OFF_FCR31);
            }
        }
        0x10 => match w.funct() {
            0x05 => {
                // ABS.S fd, fs (ARMv8 FABS is bitwise sign clear, FPCR-independent).
                let mut base_loaded = false;
                let vs = guards.fpr.load_src_s_with_base(a, fs, VReg::V0, &mut base_loaded);
                let vd = guards.fpr.dest_reg_or(fd, VReg::V0);
                a.fabs_s(vd, vs);
                guards.fpr.commit_dest_s_with_base(a, fd, vd, &mut base_loaded);
            }
            0x06 => {
                // MOV.S fd, fs
                let mut base_loaded = false;
                let vs = guards.fpr.load_src_s_with_base(a, fs, VReg::V0, &mut base_loaded);
                let vd = guards.fpr.dest_reg_or(fd, VReg::V0);
                if vd != vs {
                    a.fmov_s(vd, vs);
                }
                guards.fpr.commit_dest_s_with_base(a, fd, vd, &mut base_loaded);
            }
            0x07 => {
                // NEG.S fd, fs (ARMv8 FNEG is bitwise sign flip, FPCR-independent).
                let mut base_loaded = false;
                let vs = guards.fpr.load_src_s_with_base(a, fs, VReg::V0, &mut base_loaded);
                let vd = guards.fpr.dest_reg_or(fd, VReg::V0);
                a.fneg_s(vd, vs);
                guards.fpr.commit_dest_s_with_base(a, fd, vd, &mut base_loaded);
            }
            0x00..=0x02 | 0x18..=0x1A | 0x1C..=0x1F => {
                // Exact inline AArch64 scalar FP for ADD.S/SUB.S/MUL.S/ADDA.S/SUBA.S/MULA.S/
                // MADD.S/MSUB.S/MADDA.S/MSUBA.S (hardware VU_FPCR is already FZ | RTZ).
                let skip_fcr31 =
                    !in_delay_slot && ((guards.cop1_skip_fcr31_clear >> cycles_before) & 1 != 0);
                emit_fmac(a, w, ra, guards, skip_fcr31);
            }
            0x24 => {
                // CVT.W.S fd, fs: exact RTZ f32 -> i32 with PS2 saturation for |x| >= 2^31
                // or exponent == 0xFF (no NaN, clamped to 0x7FFF_FFFF / 0x8000_0000).
                let lbl_clamp = a.new_label();
                let lbl_done = a.new_label();
                let mut base_loaded = false;
                guards.fpr.load_into_w32_with_base(a, SCR0, fs, &mut base_loaded);
                let _ = a.try_and_imm32(SCR1, SCR0, 0x7FFF_FFFF);
                a.movz32(SCR2, 0x4F00, 16); // 2^31
                a.cmp_reg32(SCR1, SCR2);
                a.b_cond(Cond::Cs, lbl_clamp);
                a.fmov_w_to_s(VReg::V0, SCR0);
                a.fcvtzs_w_s(SCR0, VReg::V0);
                a.b(lbl_done);

                a.bind(lbl_clamp);
                a.mov_imm32(SCR1, 0x7FFF_FFFF);
                a.movz32(SCR2, 0x8000, 16);
                a.cmp_imm32(SCR0, 0);
                a.csel32(SCR0, SCR2, SCR1, Cond::Lt);

                a.bind(lbl_done);
                guards.fpr.store_from_w32_with_base(a, fd, SCR0, &mut base_loaded);
            }
            0x28 | 0x29 => {
                // MAX.S (0x28) / MIN.S (0x29): exact sign-magnitude total order (-0.0 < +0.0),
                // flushing denormal mantissas in the comparison key while preserving original bits.
                let is_min = w.funct() == 0x29;
                let mut base_loaded = false;
                guards.fpr.load_into_w32_with_base(a, SCR0, fs, &mut base_loaded);
                guards.fpr.load_into_w32_with_base(a, SCR1, ft, &mut base_loaded);
                let _ = a.try_and_imm32(SCR4, SCR0, 0x8000_0000);
                let _ = a.try_tst_imm32(SCR0, FPU_EXPONENT);
                a.csel32(SCR2, SCR4, SCR0, Cond::Eq);
                a.asr_imm32(SCR4, SCR2, 31);
                let _ = a.try_and_imm32(SCR4, SCR4, FPU_MAGNITUDE);
                a.eor_reg32(SCR2, SCR2, SCR4);

                let _ = a.try_and_imm32(SCR4, SCR1, 0x8000_0000);
                let _ = a.try_tst_imm32(SCR1, FPU_EXPONENT);
                a.csel32(SCR3, SCR4, SCR1, Cond::Eq);
                a.asr_imm32(SCR4, SCR3, 31);
                let _ = a.try_and_imm32(SCR4, SCR4, FPU_MAGNITUDE);
                a.eor_reg32(SCR3, SCR3, SCR4);

                a.cmp_reg32(SCR2, SCR3);
                a.csel32(SCR0, SCR1, SCR0, if is_min { Cond::Gt } else { Cond::Lt });
                guards.fpr.store_from_w32_with_base(a, fd, SCR0, &mut base_loaded);
            }
            0x30 => {
                // C.F.S
                a.ldr32_imm(SCR0, REG_CTX, OFF_FCR31);
                let _ = a.try_and_imm32(SCR0, SCR0, !ps2_ee::cop1::FCR31_COND);
                a.str32_imm(SCR0, REG_CTX, OFF_FCR31);
            }
            0x32 | 0x34 | 0x36 => {
                // C.EQ.S, C.LT.S, C.LE.S (hardware FZ handles denormals; unordered exp==0xFF
                // falls to cold exact sign-magnitude compare).
                let lbl_unordered = a.new_label();
                let lbl_set = a.new_label();
                let mut base_loaded = false;
                let vs = guards.fpr.load_src_s_with_base(a, fs, VReg::V0, &mut base_loaded);
                let vt = guards.fpr.load_src_s_with_base(a, ft, VReg::V1, &mut base_loaded);
                a.fcmp_s(vs, vt);
                a.b_cond(Cond::Vs, lbl_unordered);
                let cc = match w.funct() {
                    0x32 => Cond::Eq,
                    0x34 => Cond::Mi,
                    _ => Cond::Ls,
                };
                a.cset32(SCR0, cc);
                a.bind(lbl_set);
                a.ldr32_imm(SCR1, REG_CTX, OFF_FCR31);
                a.bfi32(SCR1, SCR0, 23, 1);
                a.str32_imm(SCR1, REG_CTX, OFF_FCR31);
                guards.fpu_cold.push(FpuCold::Compare { w, lbl_unordered, lbl_set });
            }
            0x03 | 0x04 | 0x16 => {
                let skip_fcr31 =
                    !in_delay_slot && ((guards.cop1_skip_fcr31_clear >> cycles_before) & 1 != 0);
                emit_fdiv_a64(a, w, ra, guards, skip_fcr31);
            }
            _ => {
                // Bit-exact PS2 COP1 helper fallback (zero JIT exit).
                let cs_dirty = ra.current_dirty_mask() & CALLER_SAVED_SLOT_MASK;
                let cs_valid = ra.valid_mask & CALLER_SAVED_SLOT_MASK;
                ra.emit_flush_mask(a, cs_dirty);
                guards.fpr.flush_and_invalidate_all(a);
                a.mov_reg64(Reg::X0, REG_CTX);
                a.mov_imm32(Reg::X1, w.0);
                a.ldr64_imm(SCR_TMP, REG_CTX, OFF_COP1_HELPER);
                a.blr(SCR_TMP);
                ra.emit_reload_mask(a, cs_valid);
                guards.cop2_consts_loaded = false;
            }
        },
        0x14 => {
            // CVT.S.W fd, fs: exact RTZ signed i32 -> f32 (VU_FPCR is already RTZ).
            let mut base_loaded = false;
            guards.fpr.load_into_w32_with_base(a, SCR0, fs, &mut base_loaded);
            let vd = guards.fpr.dest_reg_or(fd, VReg::V0);
            a.scvtf_s_w(vd, SCR0);
            guards.fpr.commit_dest_s_with_base(a, fd, vd, &mut base_loaded);
        }
        _ => unreachable!("non-inlineable COP1 fmt"),
    }
}

const FPU_MAGNITUDE: u32 = 0x7FFF_FFFF;
const FPU_EXPONENT: u32 = 0x7F80_0000;

enum FpuCold {
    Compare {
        w: Word,
        lbl_unordered: Label,
        lbl_set: Label,
    },
    Fmac(Box<FmacCold>),
    Fdiv {
        w: Word,
        lbl_helper: Label,
        lbl_clear: Option<Label>,
        lbl_done: Label,
        dirty_mask: u16,
        valid_mask: u16,
        fpr_dirty_mask: u16,
        fpr_valid_mask: u16,
        reload_cop2_consts: bool,
    },
}

/// Inline AArch64 hardware `f64` fast path for COP1 `DIV.S` (`0x03`),
/// `SQRT.S` (`0x04`), and `RSQRT.S` (`0x16`).
///
/// Since the JIT runs with `FPCR = DN|FZ|RTZ`, `FDIV.D`/`FSQRT.D` produce
/// exact 53-bit truncated significands; rounding at bit 28 (with a 2-in-2^29
/// near-midpoint guard for division) matches PS2 24-bit RNE bit-for-bit on all
/// normal finite inputs, bailing to `jit_cop1_helper` for zero/denormal/
/// negative-sqrt/overflow/underflow/exp==255/ties.
fn emit_fdiv_a64(
    a: &mut Asm,
    w: Word,
    ra: &EeRegAlloc,
    guards: &mut BlockGuards,
    skip_fcr31: bool,
) {
    let fs = w.rd();
    let ft = w.rt();
    let fd = w.sa() as usize;
    let funct = w.funct();
    let lbl_helper = a.new_label();
    let lbl_clear = (!skip_fcr31).then(|| a.new_label());
    let lbl_done = a.new_label();

    let mut base_loaded = false;
    let fpr_dirty_mask = match funct {
        0x04 => {
            // SQRT.S fd, ft (PS2 R5900 reads `ft`, not `fs`!): guard positive normal `sign == 0 && 1 <= exp <= 254`.
            guards.fpr.load_into_w32_with_base(a, SCR0, ft, &mut base_loaded);
            let fpr_dirty = guards.fpr.current_dirty_mask();
            a.lsr_imm32(SCR2, SCR0, 23);
            a.sub_imm32(SCR2, SCR2, 1);
            a.cmp_imm32(SCR2, 254);
            a.b_cond(Cond::HS, lbl_helper);

            a.fmov_w_to_s(VReg::V0, SCR0);
            a.fcvt_d_s(VReg::V0, VReg::V0);
            a.fsqrt_d(VReg::V0, VReg::V0);
            a.fmov_d_to_x(SCR0, VReg::V0);
            a.movz64(SCR1, 0x1000, 16); // 1 << 28
            a.add_reg64(SCR0, SCR0, SCR1);
            a.movz64(SCR1, 896 << 4, 48); // (1023 - 127) << 52
            a.sub_reg64(SCR0, SCR0, SCR1);
            a.lsr_imm64(SCR0, SCR0, 29);
            guards.fpr.store_from_w32_with_base(a, fd, SCR0, &mut base_loaded);
            fpr_dirty
        }
        0x03 => {
            // DIV.S fd, fs, ft: guard both operands normal `1 <= exp <= 254`.
            guards.fpr.load_into_w32_with_base(a, SCR0, fs, &mut base_loaded);
            guards.fpr.load_into_w32_with_base(a, SCR1, ft, &mut base_loaded);
            let fpr_dirty = guards.fpr.current_dirty_mask();
            a.ubfx32(SCR2, SCR0, 23, 8);
            a.sub_imm32(SCR2, SCR2, 1);
            a.cmp_imm32(SCR2, 254);
            a.b_cond(Cond::HS, lbl_helper);
            a.ubfx32(SCR3, SCR1, 23, 8);
            a.sub_imm32(SCR3, SCR3, 1);
            a.cmp_imm32(SCR3, 254);
            a.b_cond(Cond::HS, lbl_helper);

            a.eor_reg32(SCR4, SCR0, SCR1);
            let _ = a.try_and_imm32(SCR4, SCR4, 0x8000_0000);
            a.fmov_w_to_s(VReg::V0, SCR0);
            a.fmov_w_to_s(VReg::V1, SCR1);
            a.fcvt_d_s(VReg::V0, VReg::V0);
            a.fcvt_d_s(VReg::V1, VReg::V1);
            a.fdiv_d(VReg::V0, VReg::V0, VReg::V1);
            a.fmov_d_to_x(SCR0, VReg::V0);
            // Clear sign bit for unsigned rounding/exponent arithmetic.
            a.lsl_imm64(SCR0, SCR0, 1);
            a.lsr_imm64(SCR0, SCR0, 1);
            // Bail on near-midpoint tails `0x0FFF_FFFF` and `0x1000_0000`.
            a.ubfx32(SCR2, SCR0, 0, 29);
            a.mov_imm32(SCR3, 0x0FFF_FFFF);
            a.sub_reg32(SCR2, SCR2, SCR3);
            a.cmp_imm32(SCR2, 1);
            a.b_cond(Cond::Ls, lbl_helper);

            a.movz64(SCR1, 0x1000, 16); // 1 << 28
            a.add_reg64(SCR0, SCR0, SCR1);
            a.movz64(SCR1, 896 << 4, 48); // (1023 - 127) << 52
            a.sub_reg64(SCR0, SCR0, SCR1);
            // Guard result exponent in `1..=254` (catches both overflow and underflow).
            a.lsr_imm64(SCR2, SCR0, 52);
            a.sub_imm64(SCR2, SCR2, 1);
            a.cmp_imm64(SCR2, 254);
            a.b_cond(Cond::HS, lbl_helper);

            a.lsr_imm64(SCR0, SCR0, 29);
            a.orr_reg32(SCR0, SCR0, SCR4);
            guards.fpr.store_from_w32_with_base(a, fd, SCR0, &mut base_loaded);
            fpr_dirty
        }
        _ => {
            // RSQRT.S fd, fs, ft: `fs * RNE(1.0 / RNE(sqrt(|ft|)))` with RTZ multiply.
            // Guard `1 <= exp(fs) <= 254` and positive normal `ft` (`sign == 0 && 1 <= exp <= 254`).
            guards.fpr.load_into_w32_with_base(a, SCR0, fs, &mut base_loaded);
            guards.fpr.load_into_w32_with_base(a, SCR1, ft, &mut base_loaded);
            let fpr_dirty = guards.fpr.current_dirty_mask();
            a.ubfx32(SCR2, SCR0, 23, 8);
            a.sub_imm32(SCR2, SCR2, 1);
            a.cmp_imm32(SCR2, 254);
            a.b_cond(Cond::HS, lbl_helper);
            a.lsr_imm32(SCR3, SCR1, 23);
            a.sub_imm32(SCR3, SCR3, 1);
            a.cmp_imm32(SCR3, 254);
            a.b_cond(Cond::HS, lbl_helper);

            a.fmov_w_to_s(VReg::V2, SCR0); // save fs
            a.fmov_w_to_s(VReg::V0, SCR1);
            a.fcvt_d_s(VReg::V0, VReg::V0);
            a.fsqrt_d(VReg::V0, VReg::V0);
            a.fmov_d_to_x(SCR1, VReg::V0);
            a.movz64(SCR2, 0x1000, 16); // 1 << 28
            a.add_reg64(SCR1, SCR1, SCR2);
            a.movz64(SCR3, 896 << 4, 48); // (1023 - 127) << 52
            a.sub_reg64(SCR1, SCR1, SCR3);
            a.lsr_imm64(SCR1, SCR1, 29); // exact RNE root_f32

            a.fmov_w_to_s(VReg::V1, SCR1);
            a.fcvt_d_s(VReg::V1, VReg::V1);
            a.movz64(SCR4, 0x3FF0, 48); // 1.0f64
            a.fmov_x_to_d(VReg::V0, SCR4);
            a.fdiv_d(VReg::V0, VReg::V0, VReg::V1);
            a.fmov_d_to_x(SCR1, VReg::V0);
            a.ubfx32(SCR4, SCR1, 0, 29);
            a.mov_imm32(SCR0, 0x0FFF_FFFF);
            a.sub_reg32(SCR4, SCR4, SCR0);
            a.cmp_imm32(SCR4, 1);
            a.b_cond(Cond::Ls, lbl_helper);
            a.add_reg64(SCR1, SCR1, SCR2);
            a.sub_reg64(SCR1, SCR1, SCR3);
            a.lsr_imm64(SCR1, SCR1, 29); // exact RNE inv_f32 (always normal since root in [2^-63, 2^64))

            a.fmov_w_to_s(VReg::V1, SCR1);
            a.fmul_s(VReg::V0, VReg::V2, VReg::V1);
            a.fmov_s_to_w(SCR0, VReg::V0);
            // Reject zero/underflow and RTZ FLT_MAX overflow (`0 < |res| < 0x7F7F_FFFF`).
            a.lsl_imm32(SCR2, SCR0, 1);
            a.movz32(SCR3, 0x0100, 16);
            a.sub_reg32(SCR2, SCR2, SCR3);
            a.mov_imm32(SCR3, 0xFDFF_FFFC);
            a.cmp_reg32(SCR2, SCR3);
            a.b_cond(Cond::Hi, lbl_helper);
            guards.fpr.store_from_w32_with_base(a, fd, SCR0, &mut base_loaded);
            fpr_dirty
        }
    };
    if let Some(lbl_c) = lbl_clear {
        a.ldr32_imm(SCR2, REG_CTX, OFF_FCR31);
        let _ = a.try_tst_imm32(SCR2, ps2_ee::cop1::FCR31_CAUSE_MASK);
        a.b_cond(Cond::Ne, lbl_c);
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
        reload_cop2_consts: guards.cop2_consts_loaded,
    });
}

struct FmacCold {
    w: Word,
    lbl_helper: Label,
    carry: Option<(Label, Label)>,
    lbl_clear: Option<Label>,
    lbl_done: Label,
    product: Option<FpuSpecial>,
    sum: Option<(FpuSpecial, FpuSumCold)>,
    dirty_mask: u16,
    valid_mask: u16,
    fpr_dirty_mask: u16,
    fpr_valid_mask: u16,
    reload_cop2_consts: bool,
}

struct FpuSpecial {
    label: Label,
    lbl_right: Label,
}

struct FpuSumCold {
    first_is_acc: bool,
    subtract: bool,
}

fn emit_ps2_ordered_key_a64(a: &mut Asm, reg: Reg) {
    let lbl_norm = a.new_label();
    let lbl_done = a.new_label();
    let _ = a.try_tst_imm32(reg, FPU_EXPONENT);
    a.b_cond(Cond::Ne, lbl_norm);
    a.movz32(reg, 0, 0);
    a.b(lbl_done);
    a.bind(lbl_norm);
    a.tbz(reg, 31, lbl_done);
    let _ = a.try_and_imm32(reg, reg, FPU_MAGNITUDE);
    a.neg32(reg, reg);
    a.bind(lbl_done);
}

/// Tests that the scalar result in `v` is non-zero and strictly below `FLT_MAX`
/// (so hardware `FZ|RTZ` matches PS2 FPU and no operand had exponent 255).
/// Leaves the bit pattern in `SCR0`; clobbers `SCR2`, `SCR3`.
fn emit_ieee_result_a64(a: &mut Asm, v: VReg) -> FpuSpecial {
    let special = FpuSpecial { label: a.new_label(), lbl_right: a.new_label() };
    a.fmov_s_to_w(SCR0, v);
    a.lsl_imm32(SCR2, SCR0, 1);
    a.movz32(SCR3, 0x0100, 16);
    a.sub_reg32(SCR2, SCR2, SCR3);
    a.mov_imm32(SCR3, 0xFDFF_FFFC);
    a.cmp_reg32(SCR2, SCR3);
    a.b_cond(Cond::Hi, special.label);
    a.bind(special.lbl_right);
    special
}

/// Exact PS2 FPU sum of `SCR0` and `SCR1` into `V0` (preserving `V1` = second operand).
/// Drops bits below the 1-guard-bit aligner window of the larger-exponent operand.
/// Clobbers `SCR0`, `SCR2`, `SCR3`, `SCR4`, `V2`.
fn emit_aligned_sum_a64(a: &mut Asm) {
    a.lsl_imm32(SCR2, SCR0, 1);
    a.lsr_imm32(SCR2, SCR2, 24);
    a.lsl_imm32(SCR3, SCR1, 1);
    a.lsr_imm32(SCR3, SCR3, 24);
    a.subs_reg32(SCR2, SCR2, SCR3);
    a.csel32(SCR3, SCR0, SCR1, Cond::Lt); // smaller exponent
    a.csel32(SCR0, SCR1, SCR0, Cond::Lt); // larger exponent
    a.fmov_w_to_s(VReg::V0, SCR0);
    a.neg32(SCR4, SCR2);
    a.csel32(SCR2, SCR4, SCR2, Cond::Lt); // |exp_a - exp_b|
    a.movn32(SCR4, 0, 0);
    a.lsl_reg32(SCR4, SCR4, SCR2);
    a.asr_imm32(SCR4, SCR4, 1);
    a.cmp_imm32(SCR2, 24);
    a.csel32(SCR4, Reg::Xzr, SCR4, Cond::Hi);
    a.and_reg32(SCR3, SCR3, SCR4);
    a.fmov_w_to_s(VReg::V2, SCR3);
    a.fadd_s(VReg::V0, VReg::V0, VReg::V2);
}

fn emit_fmac(a: &mut Asm, w: Word, ra: &EeRegAlloc, guards: &mut BlockGuards, skip_fcr31: bool) {
    let fs = w.rd();
    let ft = w.rt();
    let fd = w.sa() as usize;
    let f = w.funct();
    let to_acc = matches!(f, 0x18..=0x1A | 0x1E | 0x1F);
    let subtract = matches!(f, 0x01 | 0x19 | 0x1D | 0x1F);
    let multiplies = matches!(f, 0x02 | 0x1A | 0x1C..=0x1F);
    let adds = !matches!(f, 0x02 | 0x1A);
    let lbl_helper = a.new_label();
    let lbl_clear = (!skip_fcr31).then(|| a.new_label());
    let lbl_done = a.new_label();

    let dst_fpr = if to_acc { FPR_ACC } else { fd };
    let mut base_loaded = false;

    if guards.fast_math {
        let vs = guards.fpr.load_src_s_with_base(a, fs, VReg::V0, &mut base_loaded);
        let vt = guards.fpr.load_src_s_with_base(a, ft, VReg::V1, &mut base_loaded);
        let vacc = if multiplies && adds {
            Some(guards.fpr.load_src_s_with_base(a, FPR_ACC, VReg::V2, &mut base_loaded))
        } else {
            None
        };
        let fpr_dirty_mask = guards.fpr.current_dirty_mask();
        let can_write_direct =
            dst_fpr != fs && dst_fpr != ft && !(multiplies && adds && dst_fpr == FPR_ACC);
        let out_reg =
            if can_write_direct { guards.fpr.dest_reg_or(dst_fpr, VReg::V0) } else { VReg::V0 };
        match (multiplies, adds, subtract) {
            (false, true, false) => a.fadd_s(out_reg, vs, vt),
            (false, true, true) => a.fsub_s(out_reg, vs, vt),
            (true, false, _) => a.fmul_s(out_reg, vs, vt),
            (true, true, false) => {
                a.fmul_s(VReg::V0, vs, vt);
                a.fadd_s(out_reg, VReg::V0, vacc.unwrap());
            }
            (true, true, true) => {
                a.fmul_s(VReg::V1, vs, vt);
                a.fsub_s(out_reg, vacc.unwrap(), VReg::V1);
            }
            _ => unreachable!(),
        }
        // Guard against exp == 255 / Inf / NaN / overflow without touching normal zeros.
        a.fmov_s_to_w(SCR0, out_reg);
        a.add_reg32(SCR1, SCR0, SCR0);
        a.mov_imm32(SCR2, 0xFEFF_FFFC);
        a.cmp_reg32(SCR1, SCR2);
        a.b_cond(Cond::Hi, lbl_helper);
        guards.fpr.commit_dest_s_with_base(a, dst_fpr, out_reg, &mut base_loaded);
        if let Some(lbl_c) = lbl_clear {
            a.ldr32_imm(SCR2, REG_CTX, OFF_FCR31);
            let _ = a.try_tst_imm32(SCR2, ps2_ee::cop1::FCR31_CAUSE_MASK);
            a.b_cond(Cond::Ne, lbl_c);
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
            reload_cop2_consts: guards.cop2_consts_loaded,
        })));
        return;
    }

    guards.fpr.load_into_w32_with_base(a, SCR0, fs, &mut base_loaded);
    guards.fpr.load_into_w32_with_base(a, SCR1, ft, &mut base_loaded);
    if multiplies && adds {
        let _ = guards.fpr.ensure_loaded_with_base(a, FPR_ACC, &mut base_loaded);
    }
    let fpr_dirty_mask = guards.fpr.current_dirty_mask();
    a.fmov_w_to_s(VReg::V0, SCR0);
    a.fmov_w_to_s(VReg::V1, SCR1);
    let mut result = VReg::V0;
    let carry = multiplies.then(|| (a.new_label(), a.new_label()));
    let mut first_is_acc = false;
    let product = carry.map(|(lbl_zeros, lbl_carry)| {
        a.tbz(SCR1, 1, lbl_carry);
        let _ = a.try_tst_imm32(SCR0, 0x003F_FFFF);
        a.b_cond(Cond::Eq, lbl_zeros);
        a.bind(lbl_carry);
        a.fmul_s(VReg::V1, VReg::V0, VReg::V1);
        result = VReg::V1;
        let special = emit_ieee_result_a64(a, VReg::V1);
        if adds {
            a.mov_reg32(SCR1, SCR0);
            guards.fpr.load_into_w32_assumed_valid(a, SCR0, FPR_ACC);
            a.fmov_w_to_s(VReg::V0, SCR0);
            first_is_acc = true;
        }
        special
    });
    let sum = adds.then(|| {
        if subtract {
            let _ = a.try_eor_imm32(SCR1, SCR1, 0x8000_0000);
        }
        emit_aligned_sum_a64(a);
        result = VReg::V0;
        (emit_ieee_result_a64(a, VReg::V0), FpuSumCold { first_is_acc, subtract })
    });
    guards.fpr.commit_dest_s_with_base(a, dst_fpr, result, &mut base_loaded);
    if let Some(lbl_c) = lbl_clear {
        a.ldr32_imm(SCR2, REG_CTX, OFF_FCR31);
        let _ = a.try_tst_imm32(SCR2, ps2_ee::cop1::FCR31_CAUSE_MASK);
        a.b_cond(Cond::Ne, lbl_c);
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
        reload_cop2_consts: guards.cop2_consts_loaded,
    })));
}

fn emit_fpu_cold(a: &mut Asm, cold: FpuCold, ra: &EeRegAlloc, fpr: &EeFprAlloc) {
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
            reload_cop2_consts,
        } => {
            a.bind(lbl_helper);
            ra.emit_flush_mask(a, dirty_mask);
            fpr.emit_flush_mask(a, fpr_dirty_mask);
            a.mov_reg64(Reg::X0, REG_CTX);
            a.mov_imm32(Reg::X1, w.0);
            a.ldr64_imm(SCR_TMP, REG_CTX, OFF_COP1_HELPER);
            a.blr(SCR_TMP);
            ra.emit_reload_mask(a, valid_mask);
            fpr.emit_reload_mask(a, fpr_valid_mask);
            if reload_cop2_consts {
                emit_load_cop2_consts(a);
            }
            a.b(lbl_done);

            if let Some(lbl_c) = lbl_clear {
                a.bind(lbl_c);
                a.ldr32_imm(SCR2, REG_CTX, OFF_FCR31);
                let _ = a.try_and_imm32(SCR2, SCR2, !ps2_ee::cop1::FCR31_CAUSE_MASK);
                a.str32_imm(SCR2, REG_CTX, OFF_FCR31);
                a.b(lbl_done);
            }
            return;
        }
        FpuCold::Compare { w, lbl_unordered, lbl_set } => {
            a.bind(lbl_unordered);
            let mut base_loaded = false;
            fpr.load_into_w32_assumed_valid_with_base(a, SCR0, w.rd(), &mut base_loaded);
            fpr.load_into_w32_assumed_valid_with_base(a, SCR1, w.rt(), &mut base_loaded);
            emit_ps2_ordered_key_a64(a, SCR0);
            emit_ps2_ordered_key_a64(a, SCR1);
            a.cmp_reg32(SCR0, SCR1);
            let cc = match w.funct() {
                0x32 => Cond::Eq,
                0x34 => Cond::Lt,
                _ => Cond::Le,
            };
            a.cset32(SCR0, cc);
            a.b(lbl_set);
            return;
        }
    };
    if let Some((lbl_zeros, lbl_carry)) = c.carry {
        a.bind(lbl_zeros);
        let _ = a.try_tst_imm32(SCR0, FPU_EXPONENT);
        a.b_cond(Cond::Eq, lbl_carry);
        a.b(c.lbl_helper);
    }
    if let Some(special) = c.product {
        a.bind(special.label);
        let _ = a.try_tst_imm32(SCR0, FPU_MAGNITUDE);
        a.b_cond(Cond::Ne, c.lbl_helper);
        fpr.load_into_w32_assumed_valid(a, SCR2, c.w.rd());
        let _ = a.try_tst_imm32(SCR2, FPU_EXPONENT);
        a.b_cond(Cond::Eq, special.lbl_right);
        fpr.load_into_w32_assumed_valid(a, SCR2, c.w.rt());
        let _ = a.try_tst_imm32(SCR2, FPU_EXPONENT);
        a.b_cond(Cond::Eq, special.lbl_right);
        a.b(c.lbl_helper);
    }
    if let Some((special, sum)) = c.sum {
        a.bind(special.label);
        let _ = a.try_tst_imm32(SCR0, FPU_MAGNITUDE);
        a.b_cond(Cond::Ne, c.lbl_helper);
        fpr.load_into_w32_assumed_valid(a, SCR0, if sum.first_is_acc { FPR_ACC } else { c.w.rd() });
        a.fmov_s_to_w(SCR2, VReg::V1);
        if !sum.subtract {
            let _ = a.try_eor_imm32(SCR2, SCR2, 0x8000_0000);
        }
        a.cmp_reg32(SCR0, SCR2);
        a.b_cond(Cond::Eq, special.lbl_right);
        a.orr_reg32(SCR0, SCR0, SCR2);
        let _ = a.try_tst_imm32(SCR0, FPU_EXPONENT);
        a.b_cond(Cond::Eq, special.lbl_right);
    }
    a.bind(c.lbl_helper);
    ra.emit_flush_mask(a, c.dirty_mask);
    fpr.emit_flush_mask(a, c.fpr_dirty_mask);
    a.mov_reg64(Reg::X0, REG_CTX);
    a.mov_imm32(Reg::X1, c.w.0);
    a.ldr64_imm(SCR_TMP, REG_CTX, OFF_COP1_HELPER);
    a.blr(SCR_TMP);
    ra.emit_reload_mask(a, c.valid_mask);
    fpr.emit_reload_mask(a, c.fpr_valid_mask);
    if c.reload_cop2_consts {
        emit_load_cop2_consts(a);
    }
    a.b(c.lbl_done);

    if let Some(lbl_c) = c.lbl_clear {
        a.bind(lbl_c);
        a.ldr32_imm(SCR2, REG_CTX, OFF_FCR31);
        let _ = a.try_and_imm32(SCR2, SCR2, !ps2_ee::cop1::FCR31_CAUSE_MASK);
        a.str32_imm(SCR2, REG_CTX, OFF_FCR31);
        a.b(c.lbl_done);
    }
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

/// Groups runs of 2+ aligned fastmem loads/stores sharing an unmodified base
/// register so alignment and user-space bit-31 checks are emitted once per group.
fn compute_fastmem_groups(
    words: &[u32],
    ends_with_branch: bool,
    is_kernel: bool,
    refused: &[(u8, Option<Region>)],
) -> Vec<FastmemGroup> {
    let mut groups: Vec<FastmemGroup> = Vec::new();
    let mut active: [Option<usize>; 32] = [None; 32];
    let delay_idx = if ends_with_branch { words.len().saturating_sub(1) } else { usize::MAX };

    for (i, &raw) in words.iter().enumerate() {
        let w = Word(raw);
        let opc = w.op();
        let align_opt = match opc {
            op::LB | op::LBU | op::LQ | op::LQC2 | op::SB | op::SQ | op::SQC2 => Some(0u32),
            op::LH | op::LHU | op::SH => Some(1u32),
            op::LW | op::LWU | op::LWC1 | op::SW | op::SWC1 => Some(3u32),
            op::LD | op::SD => Some(7u32),
            _ => None,
        };
        if let Some(align) = align_opt {
            let rs = w.rs();
            let simm = w.simm();
            let is_refused = refused.iter().any(|&(a, _)| a as usize == i);
            if rs != 0
                && ((simm as u32) & align) == 0
                && !is_refused
                && !(i == delay_idx && active[rs].is_none())
            {
                if let Some(gi) = active[rs] {
                    let g = &mut groups[gi];
                    g.align |= align;
                    g.min_simm = g.min_simm.min(simm);
                    g.max_simm = g.max_simm.max(simm);
                    g.all |= 1u64 << i;
                } else {
                    let gi = groups.len();
                    groups.push(FastmemGroup {
                        base: rs,
                        align,
                        min_simm: simm,
                        max_simm: simm,
                        all: 1u64 << i,
                    });
                    active[rs] = Some(gi);
                }
            }
            if matches!(
                opc,
                op::LB | op::LBU | op::LH | op::LHU | op::LW | op::LWU | op::LD | op::LQ
            ) {
                active[w.rt()] = None;
            }
            continue;
        }
        match opc {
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
            | op::LWL
            | op::LWR
            | op::LDL
            | op::LDR => {
                active[w.rt()] = None;
            }
            op::SWL
            | op::SWR
            | op::SDL
            | op::SDR
            | op::PREF
            | op::BEQ
            | op::BNE
            | op::BLEZ
            | op::BGTZ
            | op::BEQL
            | op::BNEL
            | op::BLEZL
            | op::BGTZL
            | op::J => {}
            op::JAL => active[31] = None,
            op::REGIMM => {
                if matches!(
                    w.rt(),
                    regimm::BLTZAL | regimm::BGEZAL | regimm::BLTZALL | regimm::BGEZALL
                ) {
                    active[31] = None;
                }
            }
            op::SPECIAL => match w.funct() {
                special::SYSCALL | special::BREAK => active = [None; 32],
                special::JR
                | special::SYNC
                | special::MTHI
                | special::MTLO
                | special::MTSA
                | special::DIV
                | special::DIVU => {}
                special::JALR => active[w.rd()] = None,
                _ => active[w.rd()] = None,
            },
            op::COP1 => match w.rs() {
                0x00 | 0x02 => active[w.rt()] = None,
                _ => {}
            },
            op::COP2 => match w.rs() {
                0x01 | 0x02 => active[w.rt()] = None,
                0x05 | 0x06 | 0x08 | 0x10..=0x1F => {}
                _ => active = [None; 32],
            },
            op::COP0 => match w.rs() {
                0x00 => active[w.rt()] = None,
                _ => active = [None; 32],
            },
            _ => active = [None; 32],
        }
    }

    groups.retain(|g| {
        g.all.count_ones() >= 2 && (g.align | if is_kernel { 0 } else { 0x8000_0000 }) != 0
    });
    groups
}

/// Emits a single alignment + user-space bit-31 guard covering all accesses in `fg`.
/// Preserves `SCR0` (`vaddr` of the first instruction) and all allocated host GPRs.
fn emit_fastmem_group_guard(
    a: &mut Asm,
    fg: FastmemGroup,
    h_rs: Option<Reg>,
    is_kernel: bool,
    lbl_refused: Label,
) {
    let base_reg = if let Some(h) = h_rs {
        h
    } else {
        a.ldr32_imm(SCR1, REG_GPR, gpr_lo(fg.base));
        SCR1
    };
    if is_kernel {
        let encoded = a.try_tst_imm32(base_reg, fg.align);
        debug_assert!(encoded);
        a.b_cond(Cond::Ne, lbl_refused);
        return;
    }
    let emit_add_simm = |a: &mut Asm, dst: Reg, simm: i32| {
        if simm == 0 {
            a.mov_reg32(dst, base_reg);
        } else if (1..=0x0FFF).contains(&simm) {
            a.add_imm32(dst, base_reg, simm as u16);
        } else if (-0x0FFF..0).contains(&simm) {
            a.sub_imm32(dst, base_reg, (-simm) as u16);
        } else {
            a.mov_imm32(dst, simm as u32);
            a.add_reg32(dst, base_reg, dst);
        }
    };
    emit_add_simm(a, SCR2, fg.min_simm);
    if fg.min_simm != fg.max_simm {
        emit_add_simm(a, SCR3, fg.max_simm);
        a.orr_reg32(SCR2, SCR2, SCR3);
    }
    if fg.align != 0 {
        let _ = a.try_and_imm32(SCR2, SCR2, 0x8000_0000);
        let _ = a.try_and_imm32(SCR3, base_reg, fg.align);
        a.orr_reg32(SCR2, SCR2, SCR3);
        a.cbnz32(SCR2, lbl_refused);
    } else {
        a.tbnz(SCR2, 31, lbl_refused);
    }
}

// =============================================================================
// Inline 128-bit NEON VU0 COP2 Macro-Mode Emission
// =============================================================================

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

/// The bits of [`EeBus::vu0_busy`] with which a COP2 instruction needs the helper.
/// Without them compiled code executes it inline in NEON/AArch64.
#[inline]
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
        // CFC2 of vi00..=vi15 and I, MAC and CLIP, Status, Q.
        0x02 => match rd {
            0..=15 | 21 => Some(MOVES),
            17 | 18 => Some(VU0_RUNS | VU0_FLAGS_DUE),
            16 => Some(VU0_RUNS | VU0_FLAGS_DUE | VU0_DIVIDES),
            22 => Some(VU0_RUNS | VU0_DIVIDES),
            _ => None,
        },
        // Non-interlocked CTC2 of I, Status, and Q.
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

#[inline]
fn emit_tst_mask32(a: &mut Asm, reg: Reg, mask: u32, tmp: Reg) {
    if !a.try_tst_imm32(reg, mask) {
        a.movz32(tmp, mask as u16, 0);
        a.tst_reg32(reg, tmp);
    }
}

#[inline]
fn emit_and_mask32(a: &mut Asm, reg: Reg, mask: u32, tmp: Reg) {
    if !a.try_and_imm32(reg, reg, mask) {
        a.movz32(tmp, mask as u16, 0);
        a.and_reg32(reg, reg, tmp);
    }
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

/// Returns true if the block has no inline `BLR` helpers that would clobber
/// caller-saved `V16..=V31` across a self-loop back-edge.
fn block_has_no_inline_blr(words: &[u32]) -> bool {
    for &raw in words {
        let w = Word(raw);
        match w.op() {
            op::CACHE | op::COP0 => return false,
            op::MMI if !is_inline_neon_mmi(w) => return false,
            op::COP1 => {
                let ok = match w.rs() {
                    0x00 | 0x02 | 0x04 | 0x06 | 0x08 | 0x14 => true,
                    0x10 => matches!(
                        w.funct(),
                        0x00..=0x07 | 0x16 | 0x18..=0x1A | 0x1C..=0x1F | 0x24 | 0x28 | 0x29
                            | 0x30 | 0x32 | 0x34 | 0x36
                    ),
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
            op::COP2 if cop2_inline_unless(raw).is_none() => return false,
            _ => {}
        }
    }
    true
}

/// Returns true if the block uses COP2 NEON constants (`V28..=V31`).
fn block_uses_cop2_consts(words: &[u32]) -> bool {
    for &raw in words {
        let w = Word(raw);
        if w.op() == op::COP2 && cop2_inline_unless(raw).is_some() {
            let fmt = ((raw >> 21) & 0x1F) as u8;
            if fmt >= 0x10 && !is_vcallms(raw) {
                let func = (raw & 0x3F) as u8;
                if func < 0x3C {
                    return true;
                }
                let op2 = (func & 3) | ((((raw >> 6) & 0x1F) as u8) << 2);
                if !matches!(op2, 0x10..=0x13 | 0x2F..=0x31 | 0x3B) {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn ensure_cop2_consts(a: &mut Asm, guards: &mut BlockGuards, in_delay_slot: bool) {
    if !guards.cop2_consts_loaded {
        emit_load_cop2_consts(a);
        if !in_delay_slot {
            guards.cop2_consts_loaded = true;
        }
    }
}

/// Guards a 128-bit NEON FMAC result `val` against IEEE overflow/Inf/NaN or PS2
/// finite `exp == 0xFF` (`|val| > 0x7F7F_FFFE`) in any active lane of `dest`
/// (jumping to `lbl_helper` BEFORE writing `vf`/`acc`), then updates
/// `vu0.mac_flags` (`Z`, `S`, `O=0`) and `vu0.status_flags` unless `skip_flags`.
/// Preserves `val` and `SCR5` (`vu0_vf_ptr`); uses caller-saved `V3..=V6` and
/// cached `V_COP2_*` (`V28..=V31`).
fn emit_vu0_guard_and_flags(
    a: &mut Asm,
    val: VReg,
    dest: u8,
    lbl_helper: Label,
    skip_flags: bool,
    in_delay_slot: bool,
    guards: &mut BlockGuards,
) {
    let d = u32::from(dest & 0x0F);
    if d == 0 {
        if skip_flags {
            return;
        }
        a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_MAC_PTR);
        a.strh_imm(Reg::Xzr, SCR2, 0);
        a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_STATUS_PTR);
        a.ldrh_imm(SCR0, SCR2, 0);
        let _ = a.try_and_imm32(SCR0, SCR0, !0x000Fu32);
        a.strh_imm(SCR0, SCR2, 0);
        return;
    }

    ensure_cop2_consts(a, guards, in_delay_slot);

    // 1. Guard: if ANY active lane has `|val| > 0x7F7F_FFFE` (NEON RTZ overflow
    //    clamp, Inf, NaN, or PS2 finite `exp == 0xFF`), bail to exact `jit_cop2_helper`.
    a.v_and(VReg::V3, val, V_COP2_ABS);
    a.v_cmgt(VecSize::S4, VReg::V5, VReg::V3, V_COP2_OVF);
    a.v_and(VReg::V5, VReg::V5, V_COP2_MAC_W);
    a.v_addv_4s(VReg::V5, VReg::V5);
    a.fmov_s_to_w(SCR0, VReg::V5);
    if d == 0x0F {
        a.cbnz32(SCR0, lbl_helper);
    } else {
        emit_tst_mask32(a, SCR0, d, SCR1);
        a.b_cond(Cond::Ne, lbl_helper);
    }

    if skip_flags {
        return;
    }

    // 2. Zero (`Z`, bits 3..0) and Sign (`S`, bits 7..4) in PS2 x..w order fused into
    //    one `ADDV.4S` + one `FMOV` cross-domain transfer.
    a.v_and(VReg::V3, VReg::V3, V_COP2_EXP);
    a.v_movi_zero(VReg::V5);
    a.v_cmeq(VecSize::S4, VReg::V5, VReg::V3, VReg::V5);
    a.v_and(VReg::V5, VReg::V5, V_COP2_MAC_W);

    a.v_sshr_imm(VecSize::S4, VReg::V3, val, 31);
    a.v_and(VReg::V3, VReg::V3, V_COP2_MAC_W);
    a.v_shl_imm(VecSize::S4, VReg::V3, VReg::V3, 4);
    a.v_orr(VReg::V5, VReg::V5, VReg::V3);
    a.v_addv_4s(VReg::V5, VReg::V5);
    a.fmov_s_to_w(SCR0, VReg::V5);
    if d != 0x0F {
        emit_and_mask32(a, SCR0, d | (d << 4), SCR2);
    }

    // 3. Store `mac_flags = Z | (S << 4)` and update `status_flags` via LUT.
    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_MAC_PTR);
    a.strh_imm(SCR0, SCR2, 0);
    a.add_shifted64(SCR2, REG_CTX, SCR0, Shift::Lsl, 1);
    a.ldrh_imm(SCR2, SCR2, OFF_MAC_TO_STATUS_LUT);
    a.ldr64_imm(SCR1, REG_CTX, OFF_VU0_STATUS_PTR);
    a.ldrh_imm(SCR0, SCR1, 0);
    let _ = a.try_and_imm32(SCR0, SCR0, !0x000Fu32);
    a.orr_reg32(SCR0, SCR0, SCR2);
    a.strh_imm(SCR0, SCR1, 0);
}

/// Exact PS2 sign-magnitude vector `VMAX`/`VMIN` on `V0` and `V1` -> `V0`
/// (flushes denormals to signed zero; ties pick `V0`). Uses `V0..=V6` and cached `V_COP2_*`.
fn emit_cop2_ps2_minmax(a: &mut Asm, is_min: bool, in_delay_slot: bool, guards: &mut BlockGuards) {
    ensure_cop2_consts(a, guards, in_delay_slot);
    a.v_movi_zero(VReg::V6);

    // Flush input denormals in V0 to signed zero (preserve bit 31).
    a.v_and(VReg::V2, VReg::V0, V_COP2_EXP);
    a.v_cmeq(VecSize::S4, VReg::V2, VReg::V2, VReg::V6);
    a.v_and(VReg::V2, VReg::V2, V_COP2_ABS);
    a.v_bic(VReg::V0, VReg::V0, VReg::V2);

    // Flush input denormals in V1 to signed zero (preserve bit 31).
    a.v_and(VReg::V2, VReg::V1, V_COP2_EXP);
    a.v_cmeq(VecSize::S4, VReg::V2, VReg::V2, VReg::V6);
    a.v_and(VReg::V2, VReg::V2, V_COP2_ABS);
    a.v_bic(VReg::V1, VReg::V1, VReg::V2);

    // Sign-magnitude -> signed 2's-complement ordering keys (`-0 == +0 == 0`).
    a.v_sshr_imm(VecSize::S4, VReg::V4, VReg::V0, 31);
    a.v_and(VReg::V2, VReg::V0, V_COP2_ABS);
    a.v_eor(VReg::V2, VReg::V2, VReg::V4);
    a.v_sub(VecSize::S4, VReg::V2, VReg::V2, VReg::V4);

    a.v_sshr_imm(VecSize::S4, VReg::V4, VReg::V1, 31);
    a.v_and(VReg::V3, VReg::V1, V_COP2_ABS);
    a.v_eor(VReg::V3, VReg::V3, VReg::V4);
    a.v_sub(VecSize::S4, VReg::V3, VReg::V3, VReg::V4);

    // Ties pick V0 (`fs`): select V1 only on strict inequality.
    if is_min {
        a.v_cmgt(VecSize::S4, VReg::V2, VReg::V2, VReg::V3);
        a.v_bsl(VReg::V2, VReg::V1, VReg::V0);
        a.v_mov(VReg::V0, VReg::V2);
    } else {
        a.v_cmgt(VecSize::S4, VReg::V3, VReg::V3, VReg::V2);
        a.v_bsl(VReg::V3, VReg::V1, VReg::V0);
        a.v_mov(VReg::V0, VReg::V3);
    }
}

/// Emits native AArch64 + 128-bit NEON for an inlineable VU0 COP2 macro-mode
/// instruction directly against `ctx.vu0_*_ptr` (called only when `vu0_idle != 0`).
/// Uses caller-saved `V0..=V7` and cached `V28..=V31`; never touches `V8..=V15` or `X18`.
fn emit_cop2_neon(
    a: &mut Asm,
    word: u32,
    lbl_helper: Label,
    skip_flags: bool,
    in_delay_slot: bool,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
) {
    let fmt = ((word >> 21) & 0x1F) as u8;
    let rt = ((word >> 16) & 0x1F) as usize;
    let rd = ((word >> 11) & 0x1F) as usize;

    if fmt == 0x01 {
        // QMFC2 rt, rd: gpr[rt] = vu0.vf[rd]
        if rt != 0 {
            a.ldr64_imm(SCR5, REG_CTX, OFF_VU0_VF_PTR);
            a.ldr_q_imm(VReg::V0, SCR5, (rd as u32) * 16);
            a.str_q_imm(VReg::V0, REG_GPR, gpr_lo(rt));
        }
        return;
    }
    if fmt == 0x02 {
        // CFC2 rt, rd (rd in {0..=15=vi, 16=Status, 17=MAC, 18=CLIP, 21=I, 22=Q}).
        if rt != 0 {
            let dst = ra.dest_reg_or(rt, SCR0);
            match rd {
                0 => a.movz32(dst, 0, 0),
                1..=15 => {
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_VI_PTR);
                    a.ldrh_imm(dst, SCR2, (rd as u32) * 2);
                }
                16 => {
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_STATUS_PTR);
                    a.ldrh_imm(dst, SCR2, 0);
                    let _ = a.try_and_imm32(dst, dst, 0x0FFF);
                }
                17 => {
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_MAC_PTR);
                    a.ldrh_imm(dst, SCR2, 0);
                }
                18 => {
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_CLIP_PTR);
                    a.ldr32_imm(dst, SCR2, 0);
                    let _ = a.try_and_imm32(dst, dst, 0x00FF_FFFF);
                }
                21 => {
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_I_PTR);
                    a.ldrsw_imm(dst, SCR2, 0);
                }
                22 => {
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_Q_PTR);
                    a.ldrsw_imm(dst, SCR2, 0);
                }
                _ => unreachable!("non-inlineable CFC2 rd"),
            }
            ra.commit_dest(a, rt, dst);
        }
        return;
    }
    if fmt == 0x06 {
        // Non-interlocked CTC2 rt, rd (rd in {16=Status, 21=I, 22=Q}) when VU0 is idle.
        match rd {
            16 => {
                // Sticky bits 11..6 (0x0FC0) are writable; current flags 5..0 are read-only.
                ra.load_into_r32(a, SCR0, rt);
                let _ = a.try_and_imm32(SCR0, SCR0, 0x0FC0);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_STATUS_PTR);
                a.ldrh_imm(SCR1, SCR2, 0);
                let _ = a.try_and_imm32(SCR1, SCR1, 0x003F);
                a.orr_reg32(SCR1, SCR1, SCR0);
                a.strh_imm(SCR1, SCR2, 0);
            }
            21 => {
                let v = ra.load_src64(a, rt, SCR0);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_I_PTR);
                a.str32_imm(v, SCR2, 0);
            }
            22 => {
                let v = ra.load_src64(a, rt, SCR0);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_Q_PTR);
                a.str32_imm(v, SCR2, 0);
            }
            _ => unreachable!("non-inlineable CTC2 rd"),
        }
        return;
    }
    if fmt == 0x05 {
        // QMTC2 rt, rd: vu0.vf[rd] = gpr[rt]
        if rd != 0 {
            a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rt));
            a.ldr64_imm(SCR5, REG_CTX, OFF_VU0_VF_PTR);
            a.str_q_imm(VReg::V0, SCR5, (rd as u32) * 16);
        }
        return;
    }

    let dest = ((word >> 21) & 0x0F) as u8;
    let ft = rt;
    let fs = rd;
    let fd = ((word >> 6) & 0x1F) as usize;
    let func = (word & 0x3F) as u8;

    let store_masked = |a: &mut Asm, base: Reg, disp: u32, mask: u8, val: VReg| {
        if mask == 0 {
            return;
        }
        if mask == 0x0F {
            a.str_q_imm(val, base, disp);
        } else {
            a.ldr_q_imm(VReg::V4, REG_CTX, OFF_LANE_MASKS + u32::from(mask) * 16);
            a.ldr_q_imm(VReg::V5, base, disp);
            a.v_bsl(VReg::V4, val, VReg::V5);
            a.str_q_imm(VReg::V4, base, disp);
        }
    };
    let load_rhs_bc = |a: &mut Asm, base: Reg, reg_idx: usize, bc: u8| {
        a.ldr_q_imm(VReg::V1, base, (reg_idx as u32) * 16);
        a.v_dup_elem(VecSize::S4, VReg::V1, VReg::V1, bc & 3);
    };
    let load_rhs_scalar = |a: &mut Asm, ptr_off: u32| {
        a.ldr64_imm(SCR2, REG_CTX, ptr_off);
        a.ldr_s_imm(VReg::V1, SCR2, 0);
        a.v_dup_elem(VecSize::S4, VReg::V1, VReg::V1, 0);
    };

    a.ldr64_imm(SCR5, REG_CTX, OFF_VU0_VF_PTR);

    if func < 0x3C {
        if func == 0x2E {
            // VOPMSUB: fd.xyz = acc.xyz - fs.yzx * ft.zxy
            a.ldr_q_imm(VReg::V0, SCR5, (fs as u32) * 16);
            a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
            a.v_ext(VReg::V2, VReg::V0, VReg::V0, 4);
            a.v_ins_elem(VecSize::S4, VReg::V2, 2, VReg::V0, 0);
            a.v_ext(VReg::V3, VReg::V1, VReg::V1, 8);
            a.v_ins_elem(VecSize::S4, VReg::V3, 1, VReg::V1, 0);
            a.v_ins_elem(VecSize::S4, VReg::V3, 2, VReg::V1, 1);
            a.v_fmul_4s(VReg::V0, VReg::V2, VReg::V3);
            a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
            a.ldr_q_imm(VReg::V1, SCR2, 0);
            a.v_fsub_4s(VReg::V0, VReg::V1, VReg::V0);
            emit_vu0_guard_and_flags(
                a,
                VReg::V0,
                0x0E,
                lbl_helper,
                skip_flags,
                in_delay_slot,
                guards,
            );
            if fd != 0 {
                store_masked(a, SCR5, (fd as u32) * 16, 0x0E, VReg::V0);
            }
            return;
        }
        if matches!(func, 0x10..=0x17 | 0x1D | 0x1F | 0x2B | 0x2F) {
            if fd == 0 || dest == 0 {
                return;
            }
            a.ldr_q_imm(VReg::V0, SCR5, (fs as u32) * 16);
            let is_min = match func {
                0x10..=0x13 => {
                    load_rhs_bc(a, SCR5, ft, func & 3);
                    false
                }
                0x14..=0x17 => {
                    load_rhs_bc(a, SCR5, ft, func & 3);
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
                    a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                    false
                }
                0x2F => {
                    a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                    true
                }
                _ => unreachable!(),
            };
            emit_cop2_ps2_minmax(a, is_min, in_delay_slot, guards);
            store_masked(a, SCR5, (fd as u32) * 16, dest, VReg::V0);
            return;
        }
        if dest == 0 {
            emit_vu0_guard_and_flags(a, VReg::V0, 0, lbl_helper, skip_flags, in_delay_slot, guards);
            return;
        }
        a.ldr_q_imm(VReg::V0, SCR5, (fs as u32) * 16);
        match func {
            0x00..=0x03 => {
                load_rhs_bc(a, SCR5, ft, func & 3);
                a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x04..=0x07 => {
                load_rhs_bc(a, SCR5, ft, func & 3);
                a.v_fsub_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x08..=0x0B => {
                // Unfused FMUL elem + FADD (matches PS2 intermediate RTZ rounding).
                a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                a.v_fmul_elem_4s(VReg::V0, VReg::V0, VReg::V1, func & 3);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                a.ldr_q_imm(VReg::V2, SCR2, 0);
                a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V2);
            }
            0x0C..=0x0F => {
                a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                a.v_fmul_elem_4s(VReg::V0, VReg::V0, VReg::V1, func & 3);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                a.ldr_q_imm(VReg::V2, SCR2, 0);
                a.v_fsub_4s(VReg::V0, VReg::V2, VReg::V0);
            }
            0x18..=0x1B => {
                a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                a.v_fmul_elem_4s(VReg::V0, VReg::V0, VReg::V1, func & 3);
            }
            0x1C => {
                load_rhs_scalar(a, OFF_VU0_Q_PTR);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x1E => {
                load_rhs_scalar(a, OFF_VU0_I_PTR);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x20 => {
                load_rhs_scalar(a, OFF_VU0_Q_PTR);
                a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x21 => {
                load_rhs_scalar(a, OFF_VU0_Q_PTR);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                a.ldr_q_imm(VReg::V2, SCR2, 0);
                a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V2);
            }
            0x22 => {
                load_rhs_scalar(a, OFF_VU0_I_PTR);
                a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x23 => {
                load_rhs_scalar(a, OFF_VU0_I_PTR);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                a.ldr_q_imm(VReg::V2, SCR2, 0);
                a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V2);
            }
            0x24 => {
                load_rhs_scalar(a, OFF_VU0_Q_PTR);
                a.v_fsub_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x25 => {
                load_rhs_scalar(a, OFF_VU0_Q_PTR);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                a.ldr_q_imm(VReg::V2, SCR2, 0);
                a.v_fsub_4s(VReg::V0, VReg::V2, VReg::V0);
            }
            0x26 => {
                load_rhs_scalar(a, OFF_VU0_I_PTR);
                a.v_fsub_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x27 => {
                load_rhs_scalar(a, OFF_VU0_I_PTR);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                a.ldr_q_imm(VReg::V2, SCR2, 0);
                a.v_fsub_4s(VReg::V0, VReg::V2, VReg::V0);
            }
            0x28 => {
                a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x29 => {
                a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                a.ldr_q_imm(VReg::V2, SCR2, 0);
                a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V2);
            }
            0x2A => {
                a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x2C => {
                a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                a.v_fsub_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            0x2D => {
                a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                a.ldr_q_imm(VReg::V2, SCR2, 0);
                a.v_fsub_4s(VReg::V0, VReg::V2, VReg::V0);
            }
            _ => unreachable!(),
        }
        emit_vu0_guard_and_flags(a, VReg::V0, dest, lbl_helper, skip_flags, in_delay_slot, guards);
        if fd != 0 {
            store_masked(a, SCR5, (fd as u32) * 16, dest, VReg::V0);
        }
        return;
    }

    // Special2 (`func >= 0x3C`).
    let op2 = (func & 3) | ((fd as u8) << 2);
    match op2 {
        0x2F | 0x3B => {} // VNOP / VWAITQ (guarded by VU0_RUNS / VU0_DIVIDES)
        0x1F => {
            // VCLIP: compares |x|, |y|, |z| of fs with |w| of ft as 32-bit integers.
            // Exponent 0 is zero. SCR5 points to vf.
            ensure_cop2_consts(a, guards, in_delay_slot);
            a.ldr_q_imm(VReg::V0, SCR5, (fs as u32) * 16);
            a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
            a.v_dup_elem(VecSize::S4, VReg::V1, VReg::V1, 3);
            a.v_and(VReg::V2, VReg::V0, V_COP2_ABS);
            a.v_and(VReg::V1, VReg::V1, V_COP2_ABS);
            a.v_cmgt(VecSize::S4, VReg::V3, VReg::V2, VReg::V1);
            a.v_and(VReg::V2, VReg::V2, V_COP2_EXP);
            a.v_movi_zero(VReg::V5);
            a.v_cmeq(VecSize::S4, VReg::V5, VReg::V2, VReg::V5);
            a.v_bic(VReg::V3, VReg::V3, VReg::V5);
            a.v_sshr_imm(VecSize::S4, VReg::V4, VReg::V0, 31);
            a.v_bic(VReg::V5, VReg::V3, VReg::V4);
            a.v_and(VReg::V4, VReg::V3, VReg::V4);
            a.ldr_q_imm(VReg::V6, REG_CTX, OFF_CLIP_POS_WEIGHTS);
            a.v_and(VReg::V5, VReg::V5, VReg::V6);
            a.v_and(VReg::V4, VReg::V4, VReg::V6);
            a.v_shl_imm(VecSize::S4, VReg::V4, VReg::V4, 1);
            a.v_orr(VReg::V5, VReg::V5, VReg::V4);
            a.v_addv_4s(VReg::V5, VReg::V5);
            a.fmov_s_to_w(SCR0, VReg::V5);
            a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_CLIP_PTR);
            a.ldr32_imm(SCR1, SCR2, 0);
            a.lsl_imm32(SCR1, SCR1, 6);
            a.orr_reg32(SCR0, SCR0, SCR1);
            let _ = a.try_and_imm32(SCR0, SCR0, 0x00FF_FFFF);
            a.str32_imm(SCR0, SCR2, 0);
        }
        0x2E => {
            // VOPMULA: acc.xyz = fs.yzx * ft.zxy
            a.ldr_q_imm(VReg::V0, SCR5, (fs as u32) * 16);
            a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
            a.v_ext(VReg::V2, VReg::V0, VReg::V0, 4);
            a.v_ins_elem(VecSize::S4, VReg::V2, 2, VReg::V0, 0);
            a.v_ext(VReg::V3, VReg::V1, VReg::V1, 8);
            a.v_ins_elem(VecSize::S4, VReg::V3, 1, VReg::V1, 0);
            a.v_ins_elem(VecSize::S4, VReg::V3, 2, VReg::V1, 1);
            a.v_fmul_4s(VReg::V0, VReg::V2, VReg::V3);
            emit_vu0_guard_and_flags(
                a,
                VReg::V0,
                0x0E,
                lbl_helper,
                skip_flags,
                in_delay_slot,
                guards,
            );
            a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
            store_masked(a, SCR2, 0, 0x0E, VReg::V0);
        }
        0x10..=0x13 => {
            if ft == 0 || dest == 0 {
                return;
            }
            a.ldr_q_imm(VReg::V0, SCR5, (fs as u32) * 16);
            a.v_scvtf_4s(VReg::V0, VReg::V0);
            let scale_off = match op2 {
                0x11 => Some(OFF_ITOF4_SCALE),
                0x12 => Some(OFF_ITOF12_SCALE),
                0x13 => Some(OFF_ITOF15_SCALE),
                _ => None,
            };
            if let Some(off) = scale_off {
                a.ldr_q_imm(VReg::V1, REG_CTX, off);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            store_masked(a, SCR5, (ft as u32) * 16, dest, VReg::V0);
        }
        0x14..=0x17 => {
            if ft == 0 || dest == 0 {
                return;
            }
            let (scale_off, limit_off) = match op2 {
                0x14 => (None, OFF_FTOI0_LIMIT),
                0x15 => (Some(OFF_FTOI4_SCALE), OFF_FTOI4_LIMIT),
                0x16 => (Some(OFF_FTOI12_SCALE), OFF_FTOI12_LIMIT),
                _ => (Some(OFF_FTOI15_SCALE), OFF_FTOI15_LIMIT),
            };
            ensure_cop2_consts(a, guards, in_delay_slot);
            a.ldr_q_imm(VReg::V0, SCR5, (fs as u32) * 16);
            a.v_and(VReg::V2, VReg::V0, V_COP2_ABS);
            a.ldr_q_imm(VReg::V3, REG_CTX, limit_off);
            a.v_cmgt(VecSize::S4, VReg::V2, VReg::V2, VReg::V3);
            a.v_and(VReg::V2, VReg::V2, V_COP2_MAC_W);
            a.v_addv_4s(VReg::V2, VReg::V2);
            a.fmov_s_to_w(SCR0, VReg::V2);
            let d = u32::from(dest & 0x0F);
            if d == 0x0F {
                a.cbnz32(SCR0, lbl_helper);
            } else {
                emit_tst_mask32(a, SCR0, d, SCR1);
                a.b_cond(Cond::Ne, lbl_helper);
            }
            if let Some(off) = scale_off {
                a.ldr_q_imm(VReg::V1, REG_CTX, off);
                a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
            }
            a.v_fcvtzs_4s(VReg::V0, VReg::V0);
            store_masked(a, SCR5, (ft as u32) * 16, dest, VReg::V0);
        }
        0x1D | 0x30 | 0x31 => {
            if ft == 0 || dest == 0 {
                return;
            }
            if op2 == 0x1D {
                ensure_cop2_consts(a, guards, in_delay_slot);
            }
            a.ldr_q_imm(VReg::V0, SCR5, (fs as u32) * 16);
            match op2 {
                0x1D => {
                    // VABS: pure bitwise sign-bit clear (preserves denormals).
                    a.v_and(VReg::V0, VReg::V0, V_COP2_ABS);
                }
                0x30 => {}                                        // VMOVE
                0x31 => a.v_ext(VReg::V0, VReg::V0, VReg::V0, 4), // VMR32 ([y, z, w, x])
                _ => unreachable!(),
            }
            store_masked(a, SCR5, (ft as u32) * 16, dest, VReg::V0);
        }
        _ => {
            if dest == 0 {
                emit_vu0_guard_and_flags(
                    a,
                    VReg::V0,
                    0,
                    lbl_helper,
                    skip_flags,
                    in_delay_slot,
                    guards,
                );
                return;
            }
            a.ldr_q_imm(VReg::V0, SCR5, (fs as u32) * 16);
            match op2 {
                0x00..=0x03 => {
                    load_rhs_bc(a, SCR5, ft, op2 & 3);
                    a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x04..=0x07 => {
                    load_rhs_bc(a, SCR5, ft, op2 & 3);
                    a.v_fsub_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x08..=0x0B => {
                    a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                    a.v_fmul_elem_4s(VReg::V0, VReg::V0, VReg::V1, op2 & 3);
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                    a.ldr_q_imm(VReg::V2, SCR2, 0);
                    a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V2);
                }
                0x0C..=0x0F => {
                    a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                    a.v_fmul_elem_4s(VReg::V0, VReg::V0, VReg::V1, op2 & 3);
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                    a.ldr_q_imm(VReg::V2, SCR2, 0);
                    a.v_fsub_4s(VReg::V0, VReg::V2, VReg::V0);
                }
                0x18..=0x1B => {
                    a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                    a.v_fmul_elem_4s(VReg::V0, VReg::V0, VReg::V1, op2 & 3);
                }
                0x1C => {
                    load_rhs_scalar(a, OFF_VU0_Q_PTR);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x1E => {
                    load_rhs_scalar(a, OFF_VU0_I_PTR);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x20 => {
                    load_rhs_scalar(a, OFF_VU0_Q_PTR);
                    a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x21 => {
                    load_rhs_scalar(a, OFF_VU0_Q_PTR);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                    a.ldr_q_imm(VReg::V2, SCR2, 0);
                    a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V2);
                }
                0x22 => {
                    load_rhs_scalar(a, OFF_VU0_I_PTR);
                    a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x23 => {
                    load_rhs_scalar(a, OFF_VU0_I_PTR);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                    a.ldr_q_imm(VReg::V2, SCR2, 0);
                    a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V2);
                }
                0x24 => {
                    load_rhs_scalar(a, OFF_VU0_Q_PTR);
                    a.v_fsub_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x25 => {
                    load_rhs_scalar(a, OFF_VU0_Q_PTR);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                    a.ldr_q_imm(VReg::V2, SCR2, 0);
                    a.v_fsub_4s(VReg::V0, VReg::V2, VReg::V0);
                }
                0x26 => {
                    load_rhs_scalar(a, OFF_VU0_I_PTR);
                    a.v_fsub_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x27 => {
                    load_rhs_scalar(a, OFF_VU0_I_PTR);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                    a.ldr_q_imm(VReg::V2, SCR2, 0);
                    a.v_fsub_4s(VReg::V0, VReg::V2, VReg::V0);
                }
                0x28 => {
                    a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                    a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x29 => {
                    a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                    a.ldr_q_imm(VReg::V2, SCR2, 0);
                    a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V2);
                }
                0x2A => {
                    a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x2C => {
                    a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                    a.v_fsub_4s(VReg::V0, VReg::V0, VReg::V1);
                }
                0x2D => {
                    a.ldr_q_imm(VReg::V1, SCR5, (ft as u32) * 16);
                    a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1);
                    a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
                    a.ldr_q_imm(VReg::V2, SCR2, 0);
                    a.v_fsub_4s(VReg::V0, VReg::V2, VReg::V0);
                }
                _ => unreachable!(),
            }
            emit_vu0_guard_and_flags(
                a,
                VReg::V0,
                dest,
                lbl_helper,
                skip_flags,
                in_delay_slot,
                guards,
            );
            a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_ACC_PTR);
            store_masked(a, SCR2, 0, dest, VReg::V0);
        }
    }
}

// =============================================================================
// Fastmem Loads, Stores, 2-Level SMC & Cold Address Dispatch
// =============================================================================

/// Goes to `lbl_cold` unless the address in `W0` is aligned and in main RAM, and leaves the
/// physical address in `W0`. Kernel code (`cur_pc` in `kseg0`, which only runs in kernel
/// mode) reaches RAM through `kseg0` as well as through user addresses.
fn emit_ram_address(a: &mut Asm, cur_pc: u32, align_mask: u32, kuseg_ram: bool, lbl_cold: Label) {
    const OUTSIDE: u32 = !(RAM_LEN as u32 - 1);
    const KSEG0: u32 = 0x8000_0000;
    const {
        assert!(encode_logical_imm32(!KSEG0).is_some());
        assert!(encode_logical_imm32(OUTSIDE).is_some());
        assert!(encode_logical_imm32(OUTSIDE | 1).is_some());
        assert!(encode_logical_imm32(OUTSIDE | 3).is_some());
        assert!(encode_logical_imm32(OUTSIDE | 7).is_some());
    }
    let outside = OUTSIDE | align_mask;
    let encoded = if cur_pc >= KSEG0 {
        if !kuseg_ram {
            a.tbz_far(SCR0, 31, lbl_cold);
        }
        a.try_and_imm32(SCR1, SCR0, !KSEG0) && a.try_tst_imm32(SCR1, outside)
    } else if kuseg_ram {
        a.try_tst_imm32(SCR0, outside)
    } else {
        a.b(lbl_cold);
        return;
    };
    debug_assert!(encoded);
    a.b_cond(Cond::Ne, lbl_cold);
    if cur_pc >= KSEG0 {
        a.mov_reg32(SCR0, SCR1);
    }
}

/// Emits cold-path address translation for `W0 = vaddr` (already verified aligned
/// and not in the part of RAM that [`emit_ram_address`] takes), jumping to `lbl_ram` (`W0 = phys_off` in `0..32 MiB`),
/// `lbl_spr` (`W0 = spr_off` in `0..16 KiB`), `lbl_io` (`W0 = phys_io` in
/// `0x1000_0000..0x1200_2000`), or `lbl_slow`.
fn emit_cold_addr_dispatch(
    a: &mut Asm,
    lbl_ram: Label,
    lbl_spr: Label,
    lbl_io: Label,
    lbl_slow: Label,
) {
    let lbl_check_kseg = a.new_label();
    let lbl_kseg_io = a.new_label();
    let lbl_check_uncached = a.new_label();
    let lbl_check_ucab = a.new_label();
    let lbl_check_spr = a.new_label();

    // 1. Direct KUSEG EE I/O (`0x1000_0000..0x1200_2000`).
    a.mov_imm32(SCR1, 0x1000_0000);
    a.sub_reg32(SCR2, SCR0, SCR1);
    a.mov_imm32(SCR3, 0x0200_2000);
    a.cmp_reg32(SCR2, SCR3);
    a.b_cond(Cond::Cs, lbl_check_kseg);
    a.ldrb_imm(SCR1, REG_CTX, OFF_FAST_RAM_FLAGS);
    a.tbz_far(SCR1, 5, lbl_slow);
    a.b(lbl_io);

    // 2. KSEG0/KSEG1 (`0x8000_0000..0xBFFF_FFFF`, i.e. top 2 bits == 0b10).
    a.bind(lbl_check_kseg);
    a.lsr_imm32(SCR1, SCR0, 30);
    a.cmp_imm32(SCR1, 2);
    a.b_cond(Cond::Ne, lbl_check_uncached);
    a.ldrb_imm(SCR1, REG_CTX, OFF_FAST_RAM_FLAGS);
    a.tbz_far(SCR1, 2, lbl_slow);
    let _ = a.try_and_imm32(SCR2, SCR0, 0x1FFF_FFFF);
    a.mov_imm32(SCR3, RAM_LEN as u32);
    a.cmp_reg32(SCR2, SCR3);
    a.b_cond(Cond::Cs, lbl_kseg_io);
    a.mov_reg32(SCR0, SCR2);
    a.b(lbl_ram);

    a.bind(lbl_kseg_io);
    a.mov_imm32(SCR1, 0x1000_0000);
    a.sub_reg32(SCR3, SCR2, SCR1);
    a.mov_imm32(SCR1, 0x0200_2000);
    a.cmp_reg32(SCR3, SCR1);
    a.b_cond(Cond::Cs, lbl_slow);
    a.mov_reg32(SCR0, SCR2);
    a.b(lbl_io);

    // 3. Uncached RAM (`0x2000_0000..0x2200_0000`).
    a.bind(lbl_check_uncached);
    a.mov_imm32(SCR1, 0x2000_0000);
    a.sub_reg32(SCR2, SCR0, SCR1);
    a.mov_imm32(SCR3, RAM_LEN as u32);
    a.cmp_reg32(SCR2, SCR3);
    a.b_cond(Cond::Cs, lbl_check_ucab);
    a.ldrb_imm(SCR1, REG_CTX, OFF_FAST_RAM_FLAGS);
    a.tbz_far(SCR1, 1, lbl_slow);
    a.mov_reg32(SCR0, SCR2);
    a.b(lbl_ram);

    // 4. Uncached accelerated RAM (`0x3010_0000..0x3200_0000`, 31 MiB).
    a.bind(lbl_check_ucab);
    a.mov_imm32(SCR1, 0x3010_0000);
    a.sub_reg32(SCR2, SCR0, SCR1);
    a.mov_imm32(SCR3, (RAM_LEN - 0x0010_0000) as u32);
    a.cmp_reg32(SCR2, SCR3);
    a.b_cond(Cond::Cs, lbl_check_spr);
    a.ldrb_imm(SCR1, REG_CTX, OFF_FAST_RAM_FLAGS);
    a.tbz_far(SCR1, 4, lbl_slow);
    a.mov_imm32(SCR1, 0x0010_0000);
    a.add_reg32(SCR0, SCR2, SCR1);
    a.b(lbl_ram);

    // 5. Scratchpad (`0x7000_0000..0x7000_4000`).
    a.bind(lbl_check_spr);
    a.mov_imm32(SCR1, 0x7000_0000);
    a.sub_reg32(SCR2, SCR0, SCR1);
    a.mov_imm32(SCR3, SCRATCHPAD_LEN);
    a.cmp_reg32(SCR2, SCR3);
    a.b_cond(Cond::Cs, lbl_slow);
    a.ldrb_imm(SCR1, REG_CTX, OFF_FAST_RAM_FLAGS);
    a.tbz_far(SCR1, 3, lbl_slow); // the TLB maps the scratchpad
    a.mov_reg32(SCR0, SCR2);
    a.b(lbl_spr);
}

#[allow(clippy::too_many_arguments)]
fn emit_read_from_base(
    a: &mut Asm,
    opc: u8,
    rt: usize,
    cycles_before: u32,
    base: Reg,
    ra: &EeRegAlloc,
    fpr: &EeFprAlloc,
    caller_dirty: u16,
    caller_valid: u16,
    fpr_dirty: u16,
    fpr_valid: u16,
    reload_cop2_consts: bool,
) {
    match opc {
        op::LB => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, SCR1);
                a.ldrsb64_reg_uxtw(dst, base, SCR0);
                if ra.reg_of(rt).is_none() {
                    a.str64_imm(dst, REG_GPR, gpr_lo(rt));
                }
            }
        }
        op::LBU => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, SCR1);
                a.ldrb_reg_uxtw(dst, base, SCR0);
                if ra.reg_of(rt).is_none() {
                    a.str64_imm(dst, REG_GPR, gpr_lo(rt));
                }
            }
        }
        op::LH => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, SCR1);
                a.ldrsh64_reg_uxtw(dst, base, SCR0);
                if ra.reg_of(rt).is_none() {
                    a.str64_imm(dst, REG_GPR, gpr_lo(rt));
                }
            }
        }
        op::LHU => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, SCR1);
                a.ldrh_reg_uxtw(dst, base, SCR0);
                if ra.reg_of(rt).is_none() {
                    a.str64_imm(dst, REG_GPR, gpr_lo(rt));
                }
            }
        }
        op::LW => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, SCR1);
                a.ldrsw_reg_uxtw(dst, base, SCR0);
                if ra.reg_of(rt).is_none() {
                    a.str64_imm(dst, REG_GPR, gpr_lo(rt));
                }
            }
        }
        op::LWU => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, SCR1);
                a.ldr32_reg_uxtw(dst, base, SCR0);
                if ra.reg_of(rt).is_none() {
                    a.str64_imm(dst, REG_GPR, gpr_lo(rt));
                }
            }
        }
        op::LD => {
            if rt != 0 {
                let dst = ra.dest_reg_or(rt, SCR1);
                a.ldr64_reg_uxtw(dst, base, SCR0);
                if ra.reg_of(rt).is_none() {
                    a.str64_imm(dst, REG_GPR, gpr_lo(rt));
                }
            }
        }
        op::LQ => {
            if rt != 0 {
                a.ldr_q_reg_uxtw(VReg::V0, base, SCR0);
                a.str_q_imm(VReg::V0, REG_GPR, gpr_lo(rt));
            }
        }
        op::LWL => {
            if rt != 0 {
                // Little-endian LWL: shift = 24 - 8*(addr & 3); merged = (mem << shift) | (old & !(u32::MAX << shift))
                let _ = a.try_and_imm32(SCR1, SCR0, 3);
                let _ = a.try_eor_imm32(SCR1, SCR1, 3);
                a.lsl_imm32(SCR1, SCR1, 3);
                let _ = a.try_and_imm32(SCR0, SCR0, !3u32);
                a.ldr32_reg_uxtw(SCR2, base, SCR0);
                a.lsl_reg32(SCR2, SCR2, SCR1);
                a.movn32(SCR3, 0, 0); // 0xFFFF_FFFF
                a.lsl_reg32(SCR3, SCR3, SCR1);
                a.ldr32_imm(SCR4, REG_GPR, gpr_lo(rt));
                a.bic_reg32(SCR4, SCR4, SCR3);
                a.orr_reg32(SCR2, SCR2, SCR4);
                a.sxtw64(SCR2, SCR2);
                a.str64_imm(SCR2, REG_GPR, gpr_lo(rt));
            }
        }
        op::LWR => {
            if rt != 0 {
                let lbl_partial = a.new_label();
                let lbl_done = a.new_label();
                let _ = a.try_and_imm32(SCR1, SCR0, 3);
                let _ = a.try_and_imm32(SCR0, SCR0, !3u32);
                a.ldr32_reg_uxtw(SCR2, base, SCR0);
                a.cbnz32(SCR1, lbl_partial);
                a.sxtw64(SCR2, SCR2);
                a.str64_imm(SCR2, REG_GPR, gpr_lo(rt));
                a.b(lbl_done);
                a.bind(lbl_partial);
                a.lsl_imm32(SCR1, SCR1, 3);
                a.lsr_reg32(SCR2, SCR2, SCR1);
                a.movn32(SCR3, 0, 0);
                a.lsr_reg32(SCR3, SCR3, SCR1);
                a.ldr32_imm(SCR4, REG_GPR, gpr_lo(rt));
                a.bic_reg32(SCR4, SCR4, SCR3);
                a.orr_reg32(SCR2, SCR2, SCR4);
                a.str32_imm(SCR2, REG_GPR, gpr_lo(rt));
                a.bind(lbl_done);
            }
        }
        op::LDL => {
            if rt != 0 {
                let _ = a.try_and_imm32(SCR1, SCR0, 7);
                let _ = a.try_eor_imm32(SCR1, SCR1, 7);
                a.lsl_imm32(SCR1, SCR1, 3);
                let _ = a.try_and_imm32(SCR0, SCR0, !7u32);
                a.ldr64_reg_uxtw(SCR2, base, SCR0);
                a.lsl_reg64(SCR2, SCR2, SCR1);
                a.movn64(SCR3, 0, 0);
                a.lsl_reg64(SCR3, SCR3, SCR1);
                a.ldr64_imm(SCR4, REG_GPR, gpr_lo(rt));
                a.bic_reg64(SCR4, SCR4, SCR3);
                a.orr_reg64(SCR2, SCR2, SCR4);
                a.str64_imm(SCR2, REG_GPR, gpr_lo(rt));
            }
        }
        op::LDR => {
            if rt != 0 {
                let _ = a.try_and_imm32(SCR1, SCR0, 7);
                a.lsl_imm32(SCR1, SCR1, 3);
                let _ = a.try_and_imm32(SCR0, SCR0, !7u32);
                a.ldr64_reg_uxtw(SCR2, base, SCR0);
                a.lsr_reg64(SCR2, SCR2, SCR1);
                a.movn64(SCR3, 0, 0);
                a.lsr_reg64(SCR3, SCR3, SCR1);
                a.ldr64_imm(SCR4, REG_GPR, gpr_lo(rt));
                a.bic_reg64(SCR4, SCR4, SCR3);
                a.orr_reg64(SCR2, SCR2, SCR4);
                a.str64_imm(SCR2, REG_GPR, gpr_lo(rt));
            }
        }
        op::LWC1 => {
            if let Some(vt) = fpr.reg_of(rt) {
                a.ldr_s_reg_uxtw(vt, base, SCR0);
            } else {
                a.ldr32_reg_uxtw(SCR1, base, SCR0);
                a.ldr64_imm(SCR2, REG_CTX, OFF_FPU_F_PTR);
                a.str32_imm(SCR1, SCR2, (rt as u32) * 4);
            }
        }
        op::LQC2 => {
            a.ldr_q_reg_uxtw(VReg::V0, base, SCR0);
            let lbl_helper = a.new_label();
            let lbl_done = a.new_label();
            a.ldrb_imm(SCR1, REG_CTX, OFF_VU0_BUSY);
            a.tbnz(SCR1, 0, lbl_helper);
            if rt != 0 {
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_VF_PTR);
                a.str_q_imm(VReg::V0, SCR2, (rt as u32) * 16);
            }
            a.b(lbl_done);
            a.bind(lbl_helper);
            ra.emit_flush_mask(a, caller_dirty);
            fpr.emit_flush_mask(a, fpr_dirty);
            a.str_q_imm(VReg::V0, REG_CTX, OFF_TMP_QWORD);
            a.mov_reg64(Reg::X0, REG_CTX);
            a.movz32(Reg::X1, rt as u16, 0);
            if cycles_before > 0 {
                a.add_imm64(Reg::X2, REG_CYC, cycles_before as u16);
            } else {
                a.mov_reg64(Reg::X2, REG_CYC);
            }
            a.ldr64_imm(SCR_TMP, REG_CTX, OFF_LQC2_HELPER);
            a.blr(SCR_TMP);
            ra.emit_reload_mask(a, caller_valid);
            fpr.emit_reload_mask(a, fpr_valid);
            if reload_cop2_consts {
                emit_load_cop2_consts(a);
            }
            a.bind(lbl_done);
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_write_to_base(
    a: &mut Asm,
    opc: u8,
    rt: usize,
    cycles_before: u32,
    base: Reg,
    ra: &EeRegAlloc,
    fpr: &EeFprAlloc,
    caller_dirty: u16,
    caller_valid: u16,
    fpr_dirty: u16,
    fpr_valid: u16,
    reload_cop2_consts: bool,
) {
    emit_write_to_base_with_reload(
        a,
        opc,
        rt,
        cycles_before,
        base,
        OFF_SCRATCHPAD_PTR,
        ra,
        fpr,
        caller_dirty,
        caller_valid,
        fpr_dirty,
        fpr_valid,
        reload_cop2_consts,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_write_to_base_with_reload(
    a: &mut Asm,
    opc: u8,
    rt: usize,
    cycles_before: u32,
    base: Reg,
    reload_off: u32,
    ra: &EeRegAlloc,
    fpr: &EeFprAlloc,
    caller_dirty: u16,
    caller_valid: u16,
    fpr_dirty: u16,
    fpr_valid: u16,
    reload_cop2_consts: bool,
) {
    match opc {
        op::SB => {
            let v = if rt == 0 {
                Reg::Xzr
            } else if let Some(h) = ra.reg_of(rt) {
                h
            } else {
                a.ldr32_imm(SCR1, REG_GPR, gpr_lo(rt));
                SCR1
            };
            a.strb_reg_uxtw(v, base, SCR0);
        }
        op::SH => {
            let v = if rt == 0 {
                Reg::Xzr
            } else if let Some(h) = ra.reg_of(rt) {
                h
            } else {
                a.ldr32_imm(SCR1, REG_GPR, gpr_lo(rt));
                SCR1
            };
            a.strh_reg_uxtw(v, base, SCR0);
        }
        op::SW => {
            let v = if rt == 0 {
                Reg::Xzr
            } else if let Some(h) = ra.reg_of(rt) {
                h
            } else {
                a.ldr32_imm(SCR1, REG_GPR, gpr_lo(rt));
                SCR1
            };
            a.str32_reg_uxtw(v, base, SCR0);
        }
        op::SD => {
            let v = if rt == 0 {
                Reg::Xzr
            } else if let Some(h) = ra.reg_of(rt) {
                h
            } else {
                a.ldr64_imm(SCR1, REG_GPR, gpr_lo(rt));
                SCR1
            };
            a.str64_reg_uxtw(v, base, SCR0);
        }
        op::SQ => {
            a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rt));
            a.str_q_reg_uxtw(VReg::V0, base, SCR0);
        }
        op::SWL => {
            let _ = a.try_and_imm32(SCR1, SCR0, 3);
            let _ = a.try_eor_imm32(SCR1, SCR1, 3);
            a.lsl_imm32(SCR1, SCR1, 3);
            let _ = a.try_and_imm32(SCR0, SCR0, !3u32);
            a.ldr32_imm(SCR2, REG_GPR, gpr_lo(rt));
            a.lsr_reg32(SCR2, SCR2, SCR1);
            a.movn32(SCR3, 0, 0);
            a.lsr_reg32(SCR3, SCR3, SCR1);
            a.ldr32_reg_uxtw(SCR4, base, SCR0);
            a.bic_reg32(SCR4, SCR4, SCR3);
            a.orr_reg32(SCR4, SCR4, SCR2);
            a.str32_reg_uxtw(SCR4, base, SCR0);
        }
        op::SWR => {
            let _ = a.try_and_imm32(SCR1, SCR0, 3);
            a.lsl_imm32(SCR1, SCR1, 3);
            let _ = a.try_and_imm32(SCR0, SCR0, !3u32);
            a.ldr32_imm(SCR2, REG_GPR, gpr_lo(rt));
            a.lsl_reg32(SCR2, SCR2, SCR1);
            a.movn32(SCR3, 0, 0);
            a.lsl_reg32(SCR3, SCR3, SCR1);
            a.ldr32_reg_uxtw(SCR4, base, SCR0);
            a.bic_reg32(SCR4, SCR4, SCR3);
            a.orr_reg32(SCR4, SCR4, SCR2);
            a.str32_reg_uxtw(SCR4, base, SCR0);
        }
        op::SDL => {
            let _ = a.try_and_imm32(SCR1, SCR0, 7);
            let _ = a.try_eor_imm32(SCR1, SCR1, 7);
            a.lsl_imm32(SCR1, SCR1, 3);
            let _ = a.try_and_imm32(SCR0, SCR0, !7u32);
            a.ldr64_imm(SCR2, REG_GPR, gpr_lo(rt));
            a.lsr_reg64(SCR2, SCR2, SCR1);
            a.movn64(SCR3, 0, 0);
            a.lsr_reg64(SCR3, SCR3, SCR1);
            a.ldr64_reg_uxtw(SCR4, base, SCR0);
            a.bic_reg64(SCR4, SCR4, SCR3);
            a.orr_reg64(SCR4, SCR4, SCR2);
            a.str64_reg_uxtw(SCR4, base, SCR0);
        }
        op::SDR => {
            let _ = a.try_and_imm32(SCR1, SCR0, 7);
            a.lsl_imm32(SCR1, SCR1, 3);
            let _ = a.try_and_imm32(SCR0, SCR0, !7u32);
            a.ldr64_imm(SCR2, REG_GPR, gpr_lo(rt));
            a.lsl_reg64(SCR2, SCR2, SCR1);
            a.movn64(SCR3, 0, 0);
            a.lsl_reg64(SCR3, SCR3, SCR1);
            a.ldr64_reg_uxtw(SCR4, base, SCR0);
            a.bic_reg64(SCR4, SCR4, SCR3);
            a.orr_reg64(SCR4, SCR4, SCR2);
            a.str64_reg_uxtw(SCR4, base, SCR0);
        }
        op::SWC1 => {
            if let Some(vt) = fpr.reg_of(rt) {
                a.str_s_reg_uxtw(vt, base, SCR0);
            } else {
                a.ldr64_imm(SCR2, REG_CTX, OFF_FPU_F_PTR);
                a.ldr32_imm(SCR1, SCR2, (rt as u32) * 4);
                a.str32_reg_uxtw(SCR1, base, SCR0);
            }
        }
        op::SQC2 => {
            let lbl_helper = a.new_label();
            let lbl_write = a.new_label();
            a.ldrb_imm(SCR1, REG_CTX, OFF_VU0_BUSY);
            a.tbnz(SCR1, 0, lbl_helper);
            a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_VF_PTR);
            a.ldr_q_imm(VReg::V0, SCR2, (rt as u32) * 16);
            a.b(lbl_write);
            a.bind(lbl_helper);
            ra.emit_flush_mask(a, caller_dirty);
            fpr.emit_flush_mask(a, fpr_dirty);
            a.str32_imm(SCR0, REG_CTX, OFF_TMP_ADDR);
            a.mov_reg64(Reg::X0, REG_CTX);
            a.movz32(Reg::X1, rt as u16, 0);
            if cycles_before > 0 {
                a.add_imm64(Reg::X2, REG_CYC, cycles_before as u16);
            } else {
                a.mov_reg64(Reg::X2, REG_CYC);
            }
            a.ldr64_imm(SCR_TMP, REG_CTX, OFF_SQC2_HELPER);
            a.blr(SCR_TMP);
            ra.emit_reload_mask(a, caller_valid);
            fpr.emit_reload_mask(a, fpr_valid);
            if reload_cop2_consts {
                emit_load_cop2_consts(a);
            }
            a.ldr32_imm(SCR0, REG_CTX, OFF_TMP_ADDR);
            a.ldr_q_imm(VReg::V0, REG_CTX, OFF_TMP_QWORD);
            a.bind(lbl_write);
            if base == REG_RAM {
                a.str_q_reg_uxtw(VReg::V0, REG_RAM, SCR0);
            } else {
                a.ldr64_imm(SCR5, REG_CTX, reload_off);
                a.str_q_reg_uxtw(VReg::V0, SCR5, SCR0);
            }
        }
        _ => unreachable!(),
    }
}

struct GroupAddress {
    base: Reg,
    lbl_io: Option<Label>,
}

/// Emits a [`Group`]'s hoisted base-register check (on its first access / first store)
/// and places the 32-bit region offset for `w` into `SCR0`.
fn emit_group_address(
    a: &mut Asm,
    w: Word,
    in_delay_slot: bool,
    cycles_before: u32,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
) -> Option<GroupAddress> {
    let g = guards.group(cycles_before)?;
    let in_ram = g.region != bases::SCRATCHPAD;
    let first = g.all.trailing_zeros() == cycles_before;
    let first_store = in_ram && g.stores.trailing_zeros() == cycles_before;
    if in_delay_slot && (first || first_store) {
        return None;
    }
    let h_base = ra.ensure_loaded(a, g.base);
    let emit_off = |a: &mut Asm, dst: Reg, simm: i32| {
        let delta = simm.wrapping_sub(g.region.start as i32);
        if let Some(h) = h_base {
            if delta == 0 {
                a.mov_reg32(dst, h);
            } else if (1..=0x0FFF).contains(&delta) {
                a.add_imm32(dst, h, delta as u16);
            } else if (-0x0FFF..0).contains(&delta) {
                a.sub_imm32(dst, h, (-delta) as u16);
            } else {
                a.mov_imm32(SCR4, delta as u32);
                a.add_reg32(dst, h, SCR4);
            }
        } else {
            a.ldr32_imm(dst, REG_GPR, gpr_lo(g.base));
            if (1..=0x0FFF).contains(&delta) {
                a.add_imm32(dst, dst, delta as u16);
            } else if (-0x0FFF..0).contains(&delta) {
                a.sub_imm32(dst, dst, (-delta) as u16);
            } else if delta != 0 {
                a.mov_imm32(SCR4, delta as u32);
                a.add_reg32(dst, dst, SCR4);
            }
        }
    };
    if first || first_store {
        let label = a.new_label();
        guards.refused.push(RefusedStub {
            label,
            cycles_before,
            dirty_mask: ra.current_dirty_mask(),
            fpr_dirty_mask: guards.fpr.current_dirty_mask(),
        });
        if first {
            if g.region.flag != 0 {
                a.ldrb_imm(SCR2, REG_CTX, OFF_FAST_RAM_FLAGS);
                let _ = a.try_tst_imm32(SCR2, u32::from(g.region.flag));
                a.b_cond(Cond::Eq, label);
            }
            let (low, high) = (g.low & !(g.align as i32), g.high & !(g.align as i32));
            emit_off(a, SCR2, high);
            if low != high {
                emit_off(a, SCR3, low);
                a.orr_reg32(SCR2, SCR2, SCR3);
            }
            let len = if in_ram { RAM_LEN as u32 } else { SCRATCHPAD_LEN };
            let mask = !(len - 1) | g.align;
            if !a.try_tst_imm32(SCR2, mask) {
                a.mov_imm32(SCR3, mask);
                a.tst_reg32(SCR2, SCR3);
            }
            a.b_cond(Cond::Ne, label);
            if g.region == bases::ACCELERATED {
                let low_reg = if low == high { SCR2 } else { SCR3 };
                a.mov_imm32(SCR4, 0x0010_0000);
                a.cmp_reg32(low_reg, SCR4);
                a.b_cond(Cond::Cc, label);
            }
        }
        if first_store {
            emit_off(a, SCR1, g.store_low);
            a.lsr_imm32(SCR1, SCR1, 12);
            a.ldr64_imm(SCR2, REG_CTX, OFF_CODE_PAGES_PTR);
            if g.store_low == g.store_high {
                a.ldrb_reg_uxtw(SCR2, SCR2, SCR1);
            } else {
                a.ldrh_reg_uxtw(SCR2, SCR2, SCR1);
            }
            a.cbnz32(SCR2, label);
        }
    }
    emit_off(a, SCR0, w.simm());
    if !in_ram {
        let lbl_io = a.new_label();
        a.ldr64_imm(SCR5, REG_CTX, OFF_SCRATCHPAD_PTR);
        a.cbz64(SCR5, lbl_io);
        return Some(GroupAddress { base: SCR5, lbl_io: Some(lbl_io) });
    }
    Some(GroupAddress { base: REG_RAM, lbl_io: None })
}

fn emit_group_io_stub(a: &mut Asm, stub: GroupIoStub, ra: &EeRegAlloc, fpr: &EeFprAlloc) {
    a.bind(stub.label);
    ra.emit_flush_mask(a, stub.dirty_mask);
    fpr.emit_flush_mask(a, stub.fpr_dirty_mask);
    a.mov_reg32(Reg::X1, SCR0);
    a.mov_reg64(Reg::X0, REG_CTX);
    a.mov_imm32(Reg::X2, u32::from(stub.opc) | ((stub.rt as u32) << 8));
    if stub.cycles_before > 0 {
        a.add_imm64(Reg::X3, REG_CYC, stub.cycles_before as u16);
    } else {
        a.mov_reg64(Reg::X3, REG_CYC);
    }
    let helper_off = if stub.is_store { OFF_IO_STORE_HELPER } else { OFF_IO_LOAD_HELPER };
    emit_blr_with_host_fpcr(a, helper_off);
    ra.emit_reload_mask(a, stub.reload_mask);
    fpr.emit_reload_mask(a, stub.fpr_reload_mask);
    if stub.reload_cop2_consts {
        emit_load_cop2_consts(a);
    }
    a.cbnz32(Reg::X0, stub.lbl_io_exit);
    a.b(stub.lbl_done);
}

#[allow(clippy::too_many_arguments)]
fn emit_load(
    a: &mut Asm,
    w: Word,
    cur_pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: u32,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
    cold_mem_stubs: &mut Vec<ColdMemStub>,
) {
    let rs = w.rs();
    let rt = w.rt();
    let opc = w.op();

    if opc == op::LWC1 && !guards.cu1_checked {
        let lbl_slow = a.new_label();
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
            dirty_mask: ra.current_dirty_mask(),
            fpr_dirty_mask: guards.fpr.current_dirty_mask(),
        });
        a.ldrb_imm(SCR0, REG_CTX, OFF_CU1_ENABLED);
        a.cbz32(SCR0, lbl_slow);
        guards.cu1_checked = true;
    } else if opc == op::LQC2 && !guards.cu2_checked {
        let lbl_slow = a.new_label();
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
            dirty_mask: ra.current_dirty_mask(),
            fpr_dirty_mask: guards.fpr.current_dirty_mask(),
        });
        a.ldrb_imm(SCR0, REG_CTX, OFF_CU2_ENABLED);
        a.cbz32(SCR0, lbl_slow);
        guards.cu2_checked = true;
    }

    if !guards.use_fastmem
        && let Some(ga) = emit_group_address(a, w, in_delay_slot, cycles_before, ra, guards)
    {
        let dirty_before = ra.current_dirty_mask();
        let fpr_dirty_before = guards.fpr.current_dirty_mask();
        let fpr_valid_before = guards.fpr.valid_mask;
        emit_read_from_base(
            a,
            opc,
            rt,
            cycles_before,
            ga.base,
            ra,
            &guards.fpr,
            dirty_before & CALLER_SAVED_SLOT_MASK,
            ra.valid_mask & CALLER_SAVED_SLOT_MASK,
            fpr_dirty_before,
            fpr_valid_before,
            guards.cop2_consts_loaded,
        );
        if matches!(opc, op::LB | op::LBU | op::LH | op::LHU | op::LW | op::LWU | op::LD) && rt != 0
        {
            ra.mark_written(rt);
        } else if opc == op::LWC1 {
            guards.fpr.mark_written(rt);
        }
        if let Some(lbl_io) = ga.lbl_io {
            let lbl_done = a.new_label();
            let lbl_io_exit = a.new_label();
            a.bind(lbl_done);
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
            guards.group_io.push(GroupIoStub {
                label: lbl_io,
                lbl_done,
                lbl_io_exit,
                opc,
                rt,
                cycles_before,
                is_store: false,
                dirty_mask: dirty_before,
                reload_mask: ra.valid_mask,
                fpr_dirty_mask: fpr_dirty_before,
                fpr_reload_mask: guards.fpr.valid_mask,
                reload_cop2_consts: guards.cop2_consts_loaded,
            });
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

    emit_vaddr_into_scr0(a, rs, w.simm(), h_rs);
    if opc == op::LQ || opc == op::LQC2 {
        let _ = a.try_and_imm32(SCR0, SCR0, !0xFu32);
    }

    let align_mask = match opc {
        op::LH | op::LHU => 1u32,
        op::LW | op::LWU | op::LWC1 => 3u32,
        op::LD => 7u32,
        _ => 0u32,
    };
    let is_unaligned = matches!(opc, op::LWL | op::LWR | op::LDL | op::LDR);
    if opc != op::LQC2 {
        guards.vu0_idle_mask = 0;
    }
    if guards.use_fastmem && !is_unaligned {
        let mut group_checked = false;
        if let Some(fg) = guards.fastmem_group(cycles_before) {
            if fg.all.trailing_zeros() == cycles_before {
                let lbl_refused = a.new_label();
                guards.refused.push(RefusedStub {
                    label: lbl_refused,
                    cycles_before,
                    dirty_mask: dirty_before,
                    fpr_dirty_mask: fpr_dirty_before,
                });
                emit_fastmem_group_guard(a, fg, h_rs, guards.is_kernel, lbl_refused);
            }
            group_checked = true;
        }
        // User-space blocks (`start_pc < 0x8000_0000`) may run in either Kernel or
        // User privilege; folding bit 31 into the single `tst` mask rejects KSEG0/1
        // in user mode with zero extra instructions and zero `mprotect` churn on ERET.
        let check_mask = align_mask | if guards.is_kernel { 0 } else { 0x8000_0000 };
        if check_mask != 0 && !group_checked {
            let encoded = a.try_tst_imm32(SCR0, check_mask);
            debug_assert!(encoded);
            a.b_cond(Cond::Ne, lbl_cold);
        }
        let site_off = a.len();
        guards.pending_faults.push(PendingFault { site_off, stub_label: lbl_cold });
        if rt == 0 && !matches!(opc, op::LWC1 | op::LQC2) {
            match opc {
                op::LB | op::LBU => a.ldrb_reg_uxtw(SCR1, REG_RAM, SCR0),
                op::LH | op::LHU => a.ldrh_reg_uxtw(SCR1, REG_RAM, SCR0),
                op::LW | op::LWU => a.ldr32_reg_uxtw(SCR1, REG_RAM, SCR0),
                op::LD => a.ldr64_reg_uxtw(SCR1, REG_RAM, SCR0),
                op::LQ => a.ldr_q_reg_uxtw(VReg::V0, REG_RAM, SCR0),
                _ => unreachable!(),
            }
        } else {
            emit_read_from_base(
                a,
                opc,
                rt,
                cycles_before,
                REG_RAM,
                ra,
                &guards.fpr,
                dirty_before & CALLER_SAVED_SLOT_MASK,
                ra.valid_mask & CALLER_SAVED_SLOT_MASK,
                fpr_dirty_before,
                fpr_valid_before,
                guards.cop2_consts_loaded,
            );
        }
        a.bind(lbl_done);
    } else {
        emit_ram_address(a, cur_pc, align_mask, guards.kuseg_ram, lbl_cold);
        a.bind(lbl_ram);
        let base = if guards.use_fastmem {
            a.ldr64_imm(SCR5, REG_CTX, OFF_RAM_PTR);
            SCR5
        } else {
            REG_RAM
        };
        emit_read_from_base(
            a,
            opc,
            rt,
            cycles_before,
            base,
            ra,
            &guards.fpr,
            dirty_before & CALLER_SAVED_SLOT_MASK,
            ra.valid_mask & CALLER_SAVED_SLOT_MASK,
            fpr_dirty_before,
            fpr_valid_before,
            guards.cop2_consts_loaded,
        );
        a.bind(lbl_done);
    }
    if matches!(opc, op::LB | op::LBU | op::LH | op::LHU | op::LW | op::LWU | op::LD) && rt != 0 {
        ra.mark_written(rt);
    } else if opc == op::LWC1 {
        guards.fpr.mark_written(rt);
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
        dirty_mask: dirty_before,
        reload_mask: ra.valid_mask,
        fpr_dirty_mask: fpr_dirty_before,
        fpr_reload_mask: guards.fpr.valid_mask,
        reload_cop2_consts: guards.cop2_consts_loaded,
    });
}

#[allow(clippy::too_many_arguments)]
fn emit_store(
    a: &mut Asm,
    w: Word,
    cur_pc: u32,
    next_pc: u32,
    in_delay_slot: bool,
    cycles_before: u32,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
    cold_mem_stubs: &mut Vec<ColdMemStub>,
) {
    let rs = w.rs();
    let rt = w.rt();
    let opc = w.op();

    if opc == op::SWC1 && !guards.cu1_checked {
        let lbl_slow = a.new_label();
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
            dirty_mask: ra.current_dirty_mask(),
            fpr_dirty_mask: guards.fpr.current_dirty_mask(),
        });
        a.ldrb_imm(SCR0, REG_CTX, OFF_CU1_ENABLED);
        a.cbz32(SCR0, lbl_slow);
        guards.cu1_checked = true;
    } else if opc == op::SQC2 && !guards.cu2_checked {
        let lbl_slow = a.new_label();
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
            dirty_mask: ra.current_dirty_mask(),
            fpr_dirty_mask: guards.fpr.current_dirty_mask(),
        });
        a.ldrb_imm(SCR0, REG_CTX, OFF_CU2_ENABLED);
        a.cbz32(SCR0, lbl_slow);
        guards.cu2_checked = true;
    }

    if !guards.use_fastmem {
        if matches!(opc, op::SB | op::SH | op::SW | op::SD) {
            let _ = ra.ensure_loaded(a, rt);
        } else if opc == op::SWC1 {
            let _ = guards.fpr.ensure_loaded(a, rt);
        }
        if let Some(ga) = emit_group_address(a, w, in_delay_slot, cycles_before, ra, guards) {
            let dirty_before = ra.current_dirty_mask();
            let valid_before = ra.valid_mask;
            let fpr_dirty_before = guards.fpr.current_dirty_mask();
            let fpr_valid_before = guards.fpr.valid_mask;
            let reload_off = if ga.lbl_io.is_some() { OFF_SCRATCHPAD_PTR } else { OFF_RAM_PTR };
            emit_write_to_base_with_reload(
                a,
                opc,
                rt,
                cycles_before,
                ga.base,
                reload_off,
                ra,
                &guards.fpr,
                dirty_before & CALLER_SAVED_SLOT_MASK,
                valid_before & CALLER_SAVED_SLOT_MASK,
                fpr_dirty_before,
                fpr_valid_before,
                guards.cop2_consts_loaded,
            );
            if let Some(lbl_io) = ga.lbl_io {
                let lbl_done = a.new_label();
                let lbl_io_exit = a.new_label();
                a.bind(lbl_done);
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
                guards.group_io.push(GroupIoStub {
                    label: lbl_io,
                    lbl_done,
                    lbl_io_exit,
                    opc,
                    rt,
                    cycles_before,
                    is_store: true,
                    dirty_mask: dirty_before,
                    reload_mask: valid_before,
                    fpr_dirty_mask: fpr_dirty_before,
                    fpr_reload_mask: fpr_valid_before,
                    reload_cop2_consts: guards.cop2_consts_loaded,
                });
            }
            return;
        }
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
        op::SH => 1u32,
        op::SW | op::SWC1 => 3u32,
        op::SD => 7u32,
        _ => 0u32,
    };
    cold_mem_stubs.push(ColdMemStub {
        align_mask,
        label: lbl_cold,
        lbl_ram,
        lbl_done,
        lbl_slow,
        lbl_io_exit,
        smc_check: Some((lbl_smc_word_check, lbl_do_write, lbl_smc)),
        opc,
        rt,
        cycles_before,
        is_store: true,
        dirty_mask: dirty_before,
        reload_mask: valid_before,
        fpr_dirty_mask: fpr_dirty_before,
        fpr_reload_mask: fpr_valid_before,
        reload_cop2_consts: guards.cop2_consts_loaded,
    });

    emit_vaddr_into_scr0(a, rs, w.simm(), h_rs);
    if opc == op::SQ || opc == op::SQC2 {
        let _ = a.try_and_imm32(SCR0, SCR0, !0xFu32);
    }

    let is_unaligned = matches!(opc, op::SWL | op::SWR | op::SDL | op::SDR);
    if opc != op::SQC2 {
        guards.vu0_idle_mask = 0;
    }
    if guards.use_fastmem && !is_unaligned {
        let mut group_checked = false;
        if let Some(fg) = guards.fastmem_group(cycles_before) {
            if fg.all.trailing_zeros() == cycles_before {
                let lbl_refused = a.new_label();
                guards.refused.push(RefusedStub {
                    label: lbl_refused,
                    cycles_before,
                    dirty_mask: dirty_before,
                    fpr_dirty_mask: fpr_dirty_before,
                });
                emit_fastmem_group_guard(a, fg, h_rs, guards.is_kernel, lbl_refused);
            }
            group_checked = true;
        }
        if opc == op::SQC2 && (guards.vu0_idle_mask & VU0_RUNS) == 0 {
            // Only take the direct arena store when VU0 is not running so a fault
            // never re-invokes `sqc2_helper` with side effects.
            a.ldrb_imm(SCR1, REG_CTX, OFF_VU0_BUSY);
            a.tbnz(SCR1, 0, lbl_cold);
        }
        let check_mask = align_mask | if guards.is_kernel { 0 } else { 0x8000_0000 };
        if check_mask != 0 && !group_checked {
            let encoded = a.try_tst_imm32(SCR0, check_mask);
            debug_assert!(encoded);
            a.b_cond(Cond::Ne, lbl_cold);
        }
        match opc {
            op::SB | op::SH | op::SW | op::SD => {
                let v = if rt == 0 {
                    Reg::Xzr
                } else if let Some(h) = ra.reg_of(rt) {
                    h
                } else if opc == op::SD {
                    a.ldr64_imm(SCR1, REG_GPR, gpr_lo(rt));
                    SCR1
                } else {
                    a.ldr32_imm(SCR1, REG_GPR, gpr_lo(rt));
                    SCR1
                };
                let site_off = a.len();
                guards.pending_faults.push(PendingFault { site_off, stub_label: lbl_cold });
                match opc {
                    op::SB => a.strb_reg_uxtw(v, REG_RAM, SCR0),
                    op::SH => a.strh_reg_uxtw(v, REG_RAM, SCR0),
                    op::SW => a.str32_reg_uxtw(v, REG_RAM, SCR0),
                    op::SD => a.str64_reg_uxtw(v, REG_RAM, SCR0),
                    _ => unreachable!(),
                }
            }
            op::SQ => {
                a.ldr_q_imm(VReg::V0, REG_GPR, gpr_lo(rt));
                let site_off = a.len();
                guards.pending_faults.push(PendingFault { site_off, stub_label: lbl_cold });
                a.str_q_reg_uxtw(VReg::V0, REG_RAM, SCR0);
            }
            op::SWC1 => {
                if let Some(vt) = guards.fpr.reg_of(rt) {
                    let site_off = a.len();
                    guards.pending_faults.push(PendingFault { site_off, stub_label: lbl_cold });
                    a.str_s_reg_uxtw(vt, REG_RAM, SCR0);
                } else {
                    a.ldr64_imm(SCR2, REG_CTX, OFF_FPU_F_PTR);
                    a.ldr32_imm(SCR1, SCR2, (rt as u32) * 4);
                    let site_off = a.len();
                    guards.pending_faults.push(PendingFault { site_off, stub_label: lbl_cold });
                    a.str32_reg_uxtw(SCR1, REG_RAM, SCR0);
                }
            }
            op::SQC2 => {
                a.ldr64_imm(SCR2, REG_CTX, OFF_VU0_VF_PTR);
                a.ldr_q_imm(VReg::V0, SCR2, (rt as u32) * 16);
                let site_off = a.len();
                guards.pending_faults.push(PendingFault { site_off, stub_label: lbl_cold });
                a.str_q_reg_uxtw(VReg::V0, REG_RAM, SCR0);
            }
            _ => unreachable!(),
        }
        a.bind(lbl_done);
    } else {
        emit_ram_address(a, cur_pc, align_mask, guards.kuseg_ram, lbl_cold);

        a.bind(lbl_ram);
        // L1 4 KiB page SMC check via 1-byte `code_pages` array.
        a.lsr_imm32(SCR1, SCR0, 12);
        a.ldr64_imm(SCR2, REG_CTX, OFF_CODE_PAGES_PTR);
        a.ldrb_reg_uxtw(SCR2, SCR2, SCR1);
        a.cbnz32(SCR2, lbl_smc_word_check);

        a.bind(lbl_do_write);
        let base = if guards.use_fastmem {
            a.ldr64_imm(SCR5, REG_CTX, OFF_RAM_PTR);
            SCR5
        } else {
            REG_RAM
        };
        emit_write_to_base_with_reload(
            a,
            opc,
            rt,
            cycles_before,
            base,
            OFF_RAM_PTR,
            ra,
            &guards.fpr,
            dirty_before & CALLER_SAVED_SLOT_MASK,
            valid_before & CALLER_SAVED_SLOT_MASK,
            fpr_dirty_before,
            fpr_valid_before,
            guards.cop2_consts_loaded,
        );
        a.bind(lbl_done);
    }
}

/// Matched adjacent MIPS little-endian unaligned load/store pair (`LWL+LWR`,
/// `LDL+LDR`, `SWL+SWR`, `SDL+SDR`, in either order) fusable into a single
/// native AArch64 unaligned `LDRSW`/`LDR`/`STR`.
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

/// Emits a single native AArch64 unaligned RAM load/store for a matched
/// `LWL+LWR` / `LDL+LDR` / `SWL+SWR` / `SDL+SDR` pair. Falls back cleanly to
/// `lbl_slow` at `cur_pc` for non-RAM addresses, 4 KiB page-crossing accesses,
/// or stores into executable code pages.
#[allow(clippy::too_many_arguments)]
fn emit_fused_unaligned_pair(
    a: &mut Asm,
    pair: UnalignedPair,
    cur_pc: u32,
    next_pc: u32,
    cycles_before: u32,
    ra: &mut EeRegAlloc,
    guards: &BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
) {
    let h_rs = ra.ensure_loaded(a, pair.rs);
    if pair.is_store {
        let _ = ra.ensure_loaded(a, pair.rt);
    }
    let dirty_before = ra.current_dirty_mask();
    let lbl_slow = a.new_label();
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
        dirty_mask: dirty_before,
        fpr_dirty_mask: guards.fpr.current_dirty_mask(),
    });

    emit_vaddr_into_scr0(a, pair.rs, pair.low_imm, h_rs);
    emit_ram_address(a, cur_pc, 0, guards.kuseg_ram, lbl_slow);
    // Reject 4 KiB page-crossing accesses so `phys + size` stays within the same
    // physical RAM page (and within 32 MiB RAM, with one SMC page check for stores).
    let max_in_page = if pair.is_64 { 0x1000u16 - 8 } else { 0x1000u16 - 4 };
    let _ = a.try_and_imm32(SCR1, SCR0, 0x0FFF);
    a.cmp_imm32(SCR1, max_in_page);
    a.b_cond(Cond::Hi, lbl_slow);

    if pair.is_store {
        // L1 4 KiB code-page SMC check (fall back to interpreter on code pages).
        a.lsr_imm32(SCR1, SCR0, 12);
        a.ldr64_imm(SCR2, REG_CTX, OFF_CODE_PAGES_PTR);
        a.ldrb_reg_uxtw(SCR2, SCR2, SCR1);
        a.cbnz32(SCR2, lbl_slow);

        let base = if guards.use_fastmem {
            a.ldr64_imm(SCR5, REG_CTX, OFF_RAM_PTR);
            SCR5
        } else {
            REG_RAM
        };
        let v = ra.load_src64(a, pair.rt, SCR2);
        if pair.is_64 {
            a.str64_reg_uxtw(v, base, SCR0);
        } else {
            a.str32_reg_uxtw(v, base, SCR0);
        }
    } else {
        let base = if guards.use_fastmem {
            a.ldr64_imm(SCR5, REG_CTX, OFF_RAM_PTR);
            SCR5
        } else {
            REG_RAM
        };
        let dst = ra.dest_reg_or(pair.rt, SCR2);
        if pair.is_64 {
            a.ldr64_reg_uxtw(dst, base, SCR0);
        } else {
            a.ldrsw_reg_uxtw(dst, base, SCR0);
        }
        ra.commit_dest(a, pair.rt, dst);
    }
}

#[inline]
fn emit_vaddr_into_scr0(a: &mut Asm, rs: usize, simm: i32, h_rs: Option<Reg>) {
    if rs == 0 {
        a.mov_imm32(SCR0, simm as u32);
    } else if let Some(h) = h_rs {
        if simm == 0 {
            a.mov_reg32(SCR0, h);
        } else if (0..=0x0FFF).contains(&simm) {
            a.add_imm32(SCR0, h, simm as u16);
        } else if (-0x0FFF..0).contains(&simm) {
            a.sub_imm32(SCR0, h, (-simm) as u16);
        } else {
            a.mov_imm32(SCR1, simm as u32);
            a.add_reg32(SCR0, h, SCR1);
        }
    } else {
        a.ldr32_imm(SCR0, REG_GPR, gpr_lo(rs));
        if (1..=0x0FFF).contains(&simm) {
            a.add_imm32(SCR0, SCR0, simm as u16);
        } else if (-0x0FFF..0).contains(&simm) {
            a.sub_imm32(SCR0, SCR0, (-simm) as u16);
        } else if simm != 0 {
            a.mov_imm32(SCR1, simm as u32);
            a.add_reg32(SCR0, SCR0, SCR1);
        }
    }
}

fn emit_cold_mem_stub(
    a: &mut Asm,
    stub: ColdMemStub,
    ra: &EeRegAlloc,
    fpr: &EeFprAlloc,
    use_fastmem: bool,
) {
    let lbl_spr = a.new_label();
    let is_unaligned = matches!(
        stub.opc,
        op::LWL | op::LWR | op::LDL | op::LDR | op::SWL | op::SWR | op::SDL | op::SDR
    );
    let fastmem_direct = use_fastmem && !is_unaligned;
    let lbl_io = if is_unaligned { stub.lbl_slow } else { a.new_label() };
    a.bind(stub.label);
    if stub.align_mask != 0 {
        let encoded = a.try_tst_imm32(SCR0, stub.align_mask);
        debug_assert!(encoded);
        a.b_cond(Cond::Ne, stub.lbl_slow);
    }
    if fastmem_direct {
        // KUSEG RAM (`0x0000_0000..0x0200_0000`) can reach `lbl_cold` on fastmem
        // (e.g., store to a `PROT_READ` code host page, `SQC2` while VU0 busy, or a
        // backpatched polymorphic access).
        let lbl_not_kuseg = a.new_label();
        a.mov_imm32(SCR1, RAM_LEN as u32);
        a.cmp_reg32(SCR0, SCR1);
        a.b_cond(Cond::Cs, lbl_not_kuseg);
        a.ldrb_imm(SCR1, REG_CTX, OFF_FAST_RAM_FLAGS);
        a.tbz_far(SCR1, 0, stub.lbl_slow);
        a.b(stub.lbl_ram);
        a.bind(lbl_not_kuseg);
    }
    emit_cold_addr_dispatch(a, stub.lbl_ram, lbl_spr, lbl_io, stub.lbl_slow);

    if fastmem_direct {
        a.bind(stub.lbl_ram);
        if stub.is_store {
            if let Some((lbl_smc_word_check, _, _)) = stub.smc_check {
                a.b(lbl_smc_word_check);
            }
        } else {
            a.ldr64_imm(SCR5, REG_CTX, OFF_RAM_PTR);
            emit_read_from_base(
                a,
                stub.opc,
                stub.rt,
                stub.cycles_before,
                SCR5,
                ra,
                fpr,
                stub.dirty_mask & CALLER_SAVED_SLOT_MASK,
                stub.reload_mask & CALLER_SAVED_SLOT_MASK,
                stub.fpr_dirty_mask,
                stub.fpr_reload_mask,
                stub.reload_cop2_consts,
            );
            a.b(stub.lbl_done);
        }
    }

    // Scratchpad access (`W0 = spr_off` in `0..16 KiB`). The pointer is null while
    // DMA uses the scratchpad.
    a.bind(lbl_spr);
    if fastmem_direct {
        let lbl_no_spr_bp = a.new_label();
        a.ldr64_imm(SCR1, REG_CTX, OFF_LAST_FAULT_PC);
        a.cbz64(SCR1, lbl_no_spr_bp);
        a.str32_imm(SCR0, REG_CTX, OFF_TMP_ADDR);
        ra.emit_flush_mask(a, stub.dirty_mask & CALLER_SAVED_SLOT_MASK);
        fpr.emit_flush_mask(a, stub.fpr_dirty_mask);
        a.mov_reg64(Reg::X0, REG_CTX);
        emit_blr_with_host_fpcr(a, OFF_BACKPATCH_HELPER);
        ra.emit_reload_mask(a, stub.reload_mask & CALLER_SAVED_SLOT_MASK);
        fpr.emit_reload_mask(a, stub.fpr_reload_mask);
        if stub.reload_cop2_consts {
            emit_load_cop2_consts(a);
        }
        a.ldr32_imm(SCR0, REG_CTX, OFF_TMP_ADDR);
        a.bind(lbl_no_spr_bp);
    }
    a.ldr64_imm(SCR5, REG_CTX, OFF_SCRATCHPAD_PTR);
    a.cbz64(SCR5, lbl_io);
    if stub.is_store {
        emit_write_to_base(
            a,
            stub.opc,
            stub.rt,
            stub.cycles_before,
            SCR5,
            ra,
            fpr,
            stub.dirty_mask & CALLER_SAVED_SLOT_MASK,
            stub.reload_mask & CALLER_SAVED_SLOT_MASK,
            stub.fpr_dirty_mask,
            stub.fpr_reload_mask,
            stub.reload_cop2_consts,
        );
    } else {
        emit_read_from_base(
            a,
            stub.opc,
            stub.rt,
            stub.cycles_before,
            SCR5,
            ra,
            fpr,
            stub.dirty_mask & CALLER_SAVED_SLOT_MASK,
            stub.reload_mask & CALLER_SAVED_SLOT_MASK,
            stub.fpr_dirty_mask,
            stub.fpr_reload_mask,
            stub.reload_cop2_consts,
        );
    }
    a.b(stub.lbl_done);

    // Zero-exit MMIO load/store helper.
    if !is_unaligned {
        a.bind(lbl_io);
        ra.emit_flush_mask(a, stub.dirty_mask);
        fpr.emit_flush_mask(a, stub.fpr_dirty_mask);
        a.mov_reg32(Reg::X1, SCR0);
        a.mov_reg64(Reg::X0, REG_CTX);
        a.mov_imm32(Reg::X2, u32::from(stub.opc) | ((stub.rt as u32) << 8));
        if stub.cycles_before > 0 {
            a.add_imm64(Reg::X3, REG_CYC, stub.cycles_before as u16);
        } else {
            a.mov_reg64(Reg::X3, REG_CYC);
        }
        emit_blr_with_host_fpcr(
            a,
            if stub.is_store { OFF_IO_STORE_HELPER } else { OFF_IO_LOAD_HELPER },
        );
        let lbl_io_ok = a.new_label();
        a.cbz32(Reg::X0, lbl_io_ok);
        let lbl_io_stall = a.new_label();
        a.cmp_imm32(Reg::X0, 2);
        a.b_cond(Cond::Eq, lbl_io_stall);
        a.b(stub.lbl_io_exit);

        a.bind(lbl_io_stall);
        a.ldr64_imm(SCR1, REG_CTX, OFF_STALL_DELTA);
        a.add_reg64(REG_CYC, REG_CYC, SCR1);
        a.b(stub.lbl_io_exit);

        a.bind(lbl_io_ok);
        let reload = if !stub.is_store && stub.rt != 0 {
            stub.reload_mask
        } else {
            stub.reload_mask & CALLER_SAVED_SLOT_MASK
        };
        ra.emit_reload_mask(a, reload);
        fpr.emit_reload_mask(a, stub.fpr_reload_mask);
        if stub.reload_cop2_consts {
            emit_load_cop2_consts(a);
        }
        a.b(stub.lbl_done);
    }

    // L2 4-byte-word SMC check for RAM stores sharing a 4 KiB page with code.
    if let Some((lbl_smc_word_check, lbl_do_write, lbl_smc)) = stub.smc_check {
        a.bind(lbl_smc_word_check);
        let n_words: u32 = match stub.opc {
            op::SD | op::SDL | op::SDR => 2,
            op::SQ | op::SQC2 => 4,
            _ => 1,
        };
        let aligned_mask = match stub.opc {
            op::SDL | op::SDR => !7u32,
            op::SQ | op::SQC2 => !15u32,
            _ => !3u32,
        };
        let _ = a.try_and_imm32(SCR4, SCR0, aligned_mask);
        a.ldr64_imm(SCR5, REG_CTX, OFF_CODE_WORD_BITMAP_PTR);
        let lbl_smc_hit = a.new_label();
        for wi in 0..n_words {
            if wi == 0 {
                a.lsr_imm32(SCR1, SCR4, 2);
            } else {
                a.add_imm32(SCR1, SCR1, 1);
            }
            a.lsr_imm32(SCR2, SCR1, 6);
            a.ldr64_reg_scaled(SCR3, SCR5, SCR2);
            a.lsr_reg64(SCR3, SCR3, SCR1);
            a.tbnz(SCR3, 0, lbl_smc_hit);
        }
        a.b(lbl_do_write);

        if fastmem_direct {
            a.bind(lbl_do_write);
            // If we arrived via a false-sharing fault on a 16 KiB host page, backpatch
            // this store site once so hot `.data` loops sharing a host page with `.text`
            // never take repeated kernel signals.
            let lbl_no_bp = a.new_label();
            a.ldr64_imm(SCR1, REG_CTX, OFF_LAST_FAULT_PC);
            a.cbz64(SCR1, lbl_no_bp);
            a.str32_imm(SCR0, REG_CTX, OFF_TMP_ADDR);
            ra.emit_flush_mask(a, stub.dirty_mask & CALLER_SAVED_SLOT_MASK);
            fpr.emit_flush_mask(a, stub.fpr_dirty_mask);
            a.mov_reg64(Reg::X0, REG_CTX);
            emit_blr_with_host_fpcr(a, OFF_BACKPATCH_HELPER);
            ra.emit_reload_mask(a, stub.reload_mask & CALLER_SAVED_SLOT_MASK);
            fpr.emit_reload_mask(a, stub.fpr_reload_mask);
            if stub.reload_cop2_consts {
                emit_load_cop2_consts(a);
            }
            a.ldr32_imm(SCR0, REG_CTX, OFF_TMP_ADDR);
            a.bind(lbl_no_bp);
            a.ldr64_imm(SCR5, REG_CTX, OFF_RAM_PTR);
            emit_write_to_base_with_reload(
                a,
                stub.opc,
                stub.rt,
                stub.cycles_before,
                SCR5,
                OFF_RAM_PTR,
                ra,
                fpr,
                stub.dirty_mask & CALLER_SAVED_SLOT_MASK,
                stub.reload_mask & CALLER_SAVED_SLOT_MASK,
                stub.fpr_dirty_mask,
                stub.fpr_reload_mask,
                stub.reload_cop2_consts,
            );
            a.b(stub.lbl_done);
        }

        a.bind(lbl_smc_hit);
        a.str32_imm(SCR0, REG_CTX, OFF_SMC_PHYS);
        a.b(lbl_smc);
    }
}

/// Detects a pure-ALU + RAM-load idempotent polling loop whose backward branch
/// stays within the same 4 KiB physical page and whose loads are provably in main
/// RAM (`$sp` or `LUI < 0x0200`) so hardware timer polls (`0x1000_0000`) are never
/// misclassified. Returns `Some(iter_cycles)` when safe to fast-forward `REG_CYC`
/// in multiples of `iter_cycles` up to `REG_LIM`.
fn analyze_idempotent_poll_loop(
    ram: &[u8],
    phys_start: u32,
    start_pc: u32,
    br: Word,
    br_pc: u32,
    ds_pc: u32,
) -> Option<u32> {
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

    let mut written_regs = 0u32;
    let mut max_fwd_target_idx = 0usize;
    let mut any_store = false;
    let mut sp_store_indices: [(usize, i32); 4] = [(0, 0); 4];
    let mut sp_store_count = 0usize;

    for (i, &w) in insns.iter().enumerate().take(n_insns) {
        if i == n_insns - 2 || w.0 == 0 || w.op() == op::PREF {
            continue;
        }
        let opc = w.op();
        match opc {
            op::LUI | op::ADDIU | op::ORI | op::ANDI | op::XORI | op::SLTI | op::SLTIU => {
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
        if (written_regs & (1u32 << 29)) != 0 {
            return None;
        }
        for &(s_idx, _) in &sp_store_indices[..sp_store_count] {
            if s_idx < max_fwd_target_idx {
                return None;
            }
        }
    }

    let mut uncond_def = 0u32;
    let mut known_ram_base = 1u32 << 29;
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
                    if (w.imm() & 0x1FFF) < 0x0200 {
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

struct CountdownLoop {
    ctr: usize,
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

    let mut mode = [0u8; 32];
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
                if r == 0 || w.rs() != r || mode[r] == 2 {
                    return None;
                }
                mode[r] = 1;
                delta[r] = delta[r].checked_add(i64::from(w.simm()))?;
            }
            op::DADDIU => {
                let r = w.rt();
                if r == 0 || w.rs() != r || mode[r] == 1 {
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
/// advancing either the entire loop or the maximum whole number of iterations
/// fitting inside `REG_LIM - REG_CYC`.
#[allow(clippy::too_many_arguments)]
fn emit_countdown_fast_forward(
    a: &mut Asm,
    info: &CountdownLoop,
    block_len: u32,
    start_pc: u32,
    fallthrough: u32,
    lbl_loop_preload: Label,
    no_stop_pc: bool,
    pending_links: &mut Vec<PendingLink>,
) {
    let lbl_partial = a.new_label();
    let lbl_apply_updates = a.new_label();
    let lbl_exit_partial = a.new_label();

    if !no_stop_pc {
        a.ldrb_imm(SCR0, REG_CTX, OFF_NO_STOP_PC);
        a.cbz32(SCR0, lbl_loop_preload);
    }
    a.cmp_reg64(REG_LIM, REG_CYC);
    a.b_cond(Cond::Ls, lbl_loop_preload);
    a.ldr64_imm(SCR0, REG_GPR, gpr_lo(info.ctr));
    a.cmp_imm64(SCR0, 1);
    a.b_cond(Cond::Lt, lbl_loop_preload);
    a.mov_imm64(SCR1, 0x1000_0000);
    a.cmp_reg64(SCR0, SCR1);
    a.b_cond(Cond::Gt, lbl_loop_preload);

    // SCR2 = c0 * block_len; SCR3 = REG_LIM - REG_CYC; if SCR2 > SCR3 -> partial.
    a.movz32(SCR1, block_len as u16, 0);
    a.mul64(SCR2, SCR0, SCR1);
    a.sub_reg64(SCR3, REG_LIM, REG_CYC);
    a.cmp_reg64(SCR2, SCR3);
    a.b_cond(Cond::Hi, lbl_partial);

    // Full completion: SCR0 = c0, SCR2 = c0 * block_len, gpr[ctr] = 0.
    a.add_reg64(REG_CYC, REG_CYC, SCR2);
    a.str64_imm(Reg::Xzr, REG_GPR, gpr_lo(info.ctr));
    a.b(lbl_apply_updates);

    // Partial completion: iters = (REG_LIM - REG_CYC) / block_len.
    a.bind(lbl_partial);
    a.mov_reg64(SCR4, SCR0); // save c0
    a.udiv64(SCR0, SCR3, SCR1);
    a.cbz64(SCR0, lbl_loop_preload);
    a.mul64(SCR2, SCR0, SCR1);
    a.add_reg64(REG_CYC, REG_CYC, SCR2);
    a.sub_reg64(SCR4, SCR4, SCR0);
    a.str64_imm(SCR4, REG_GPR, gpr_lo(info.ctr));

    // Shared register update epilogue (`SCR0` = iterations advanced).
    a.bind(lbl_apply_updates);
    for &(r, d, is_32) in &info.updates {
        if is_32 {
            a.ldr32_imm(SCR2, REG_GPR, gpr_lo(r));
            if d != 0 {
                a.mov_imm64(SCR1, d as u64);
                a.mul64(SCR1, SCR1, SCR0);
                a.add_reg32(SCR2, SCR2, SCR1);
            }
            a.sxtw64(SCR2, SCR2);
            a.str64_imm(SCR2, REG_GPR, gpr_lo(r));
        } else if d != 0 {
            a.mov_imm64(SCR1, d as u64);
            a.mul64(SCR1, SCR1, SCR0);
            a.ldr64_imm(SCR2, REG_GPR, gpr_lo(r));
            a.add_reg64(SCR2, SCR2, SCR1);
            a.str64_imm(SCR2, REG_GPR, gpr_lo(r));
        }
    }
    a.ldr64_imm(SCR0, REG_GPR, gpr_lo(info.ctr));
    a.cbnz64(SCR0, lbl_exit_partial);
    emit_chain_dispatch_const(a, fallthrough, no_stop_pc, pending_links);

    a.bind(lbl_exit_partial);
    emit_chain_dispatch_const(a, start_pc, no_stop_pc, pending_links);
}

// =============================================================================
// Branches & Delay Slots
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn emit_branch_and_delay(
    a: &mut Asm,
    br: Word,
    ds: Word,
    start_pc: u32,
    br_pc: u32,
    ds_pc: u32,
    body_len: u32,
    block_len: u32,
    lbl_loop_top: Label,
    poll_loop_cycles: Option<u32>,
    no_stop_pc: bool,
    ra: &mut EeRegAlloc,
    guards: &mut BlockGuards,
    slow_stubs: &mut Vec<SlowStub>,
    cold_mem_stubs: &mut Vec<ColdMemStub>,
    pending_links: &mut Vec<PendingLink>,
) {
    let fallthrough = ds_pc.wrapping_add(4);
    let ds_inlineable = ds.0 == 0 || (!is_branch_or_jump(ds) && can_inline_non_branch(ds));
    let rel_target = ds_pc.wrapping_add((br.simm() as u32) << 2);

    // Unconditional jumps (`J`, `JAL`, `JR`, `JALR`).
    match br.op() {
        op::J | op::JAL => {
            let target = (ds_pc & 0xF000_0000) | (br.target() << 2);
            if br.op() == op::JAL {
                ra.write_imm_sext32(a, 31, fallthrough as i32);
            }
            if !ds_inlineable {
                emit_delay_slot_fallback(a, target, ds_pc, body_len + 1, ra, &guards.fpr);
                return;
            }
            if ds.0 != 0 {
                a.mov_imm32(SCR0, target);
                a.str32_imm(SCR0, REG_CTX, OFF_BR_TARGET);
                emit_inline_insn(
                    a,
                    ds,
                    ds_pc,
                    target,
                    true,
                    body_len + 1,
                    ra,
                    guards,
                    slow_stubs,
                    cold_mem_stubs,
                );
            }
            ra.emit_flush_mask(a, ra.current_dirty_mask());
            guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
            a.add_imm64(REG_CYC, REG_CYC, block_len as u16);
            emit_chain_dispatch_const(a, target, no_stop_pc, pending_links);
            return;
        }
        op::SPECIAL if matches!(br.funct(), special::JR | special::JALR) => {
            ra.load_into_r32(a, SCR_TARGET, br.rs());
            let lbl_bad_align = a.new_label();
            slow_stubs.push(SlowStub {
                label: lbl_bad_align,
                pc: br_pc,
                next_pc: ds_pc,
                next_pc_from_br_target: false,
                in_delay_slot: false,
                cycles_before: body_len,
                is_smc: false,
                post_io_exit: false,
                stall_limit_exit: false,
                dirty_mask: ra.current_dirty_mask(),
                fpr_dirty_mask: guards.fpr.current_dirty_mask(),
            });
            let _ = a.try_tst_imm32(SCR_TARGET, 3);
            a.b_cond(Cond::Ne, lbl_bad_align);
            a.str32_imm(SCR_TARGET, REG_CTX, OFF_BR_TARGET);

            if br.funct() == special::JALR {
                ra.write_imm_sext32(a, br.rd(), fallthrough as i32);
            }
            if !ds_inlineable {
                ra.emit_flush_mask(a, ra.current_dirty_mask());
                guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
                a.add_imm64(REG_CYC, REG_CYC, (body_len + 1) as u16);
                a.mov_imm32(SCR0, ds_pc);
                a.str32_imm(SCR0, REG_CTX, OFF_PC);
                a.str32_imm(SCR_TARGET, REG_CTX, OFF_NEXT_PC);
                a.movz32(SCR0, 1, 0);
                a.strb_imm(SCR0, REG_CTX, OFF_IN_DELAY_SLOT);
                a.movz32(SCR0, EXIT_INTERP_STEP as u16, 0);
                a.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
                emit_jump_exit(a);
                return;
            }
            if ds.0 != 0 {
                emit_inline_insn(
                    a,
                    ds,
                    ds_pc,
                    fallthrough,
                    true,
                    body_len + 1,
                    ra,
                    guards,
                    slow_stubs,
                    cold_mem_stubs,
                );
                a.ldr32_imm(SCR_TARGET, REG_CTX, OFF_BR_TARGET);
            }
            ra.emit_flush_mask(a, ra.current_dirty_mask());
            guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
            a.add_imm64(REG_CYC, REG_CYC, block_len as u16);
            emit_chain_dispatch(a, no_stop_pc);
            return;
        }
        _ => {}
    }

    // Conditional branches (GPR, COP1 BC1F/BC1T, COP0 BC0F/BC0T).
    let is_likely: bool;
    let mut is_link = false;

    let cond: Cond = match br.op() {
        op::BEQ | op::BEQL | op::BNE | op::BNEL => {
            is_likely = matches!(br.op(), op::BEQL | op::BNEL);
            let is_eq = matches!(br.op(), op::BEQ | op::BEQL);
            if br.rs() == br.rt() {
                if is_eq {
                    // Always taken.
                    if !ds_inlineable {
                        emit_delay_slot_fallback(
                            a,
                            rel_target,
                            ds_pc,
                            body_len + 1,
                            ra,
                            &guards.fpr,
                        );
                        return;
                    }
                    if ds.0 != 0 {
                        a.mov_imm32(SCR0, rel_target);
                        a.str32_imm(SCR0, REG_CTX, OFF_BR_TARGET);
                        emit_inline_insn(
                            a,
                            ds,
                            ds_pc,
                            rel_target,
                            true,
                            body_len + 1,
                            ra,
                            guards,
                            slow_stubs,
                            cold_mem_stubs,
                        );
                    }
                    ra.emit_flush_mask(a, ra.current_dirty_mask());
                    guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
                    a.add_imm64(REG_CYC, REG_CYC, block_len as u16);
                    emit_chain_dispatch_const(a, rel_target, no_stop_pc, pending_links);
                    return;
                } else {
                    // Never taken.
                    if is_likely {
                        ra.emit_flush_mask(a, ra.current_dirty_mask());
                        guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
                        a.add_imm64(REG_CYC, REG_CYC, (body_len + 1) as u16);
                        emit_chain_dispatch_const(a, fallthrough, no_stop_pc, pending_links);
                        return;
                    }
                    if !ds_inlineable {
                        emit_delay_slot_fallback(
                            a,
                            fallthrough,
                            ds_pc,
                            body_len + 1,
                            ra,
                            &guards.fpr,
                        );
                        return;
                    }
                    if ds.0 != 0 {
                        a.mov_imm32(SCR0, fallthrough);
                        a.str32_imm(SCR0, REG_CTX, OFF_BR_TARGET);
                        emit_inline_insn(
                            a,
                            ds,
                            ds_pc,
                            fallthrough,
                            true,
                            body_len + 1,
                            ra,
                            guards,
                            slow_stubs,
                            cold_mem_stubs,
                        );
                    }
                    ra.emit_flush_mask(a, ra.current_dirty_mask());
                    guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
                    a.add_imm64(REG_CYC, REG_CYC, block_len as u16);
                    emit_chain_dispatch_const(a, fallthrough, no_stop_pc, pending_links);
                    return;
                }
            }
            let s = ra.load_src64(a, br.rs(), SCR0);
            let t = ra.load_src64(a, br.rt(), SCR1);
            a.cmp_reg64(s, t);
            if is_eq { Cond::Eq } else { Cond::Ne }
        }
        op::BLEZ | op::BLEZL | op::BGTZ | op::BGTZL => {
            is_likely = matches!(br.op(), op::BLEZL | op::BGTZL);
            let s = ra.load_src64(a, br.rs(), SCR0);
            a.cmp_reg64(s, Reg::Xzr);
            if matches!(br.op(), op::BLEZ | op::BLEZL) { Cond::Le } else { Cond::Gt }
        }
        op::REGIMM => {
            is_likely = matches!(
                br.rt(),
                regimm::BLTZL | regimm::BGEZL | regimm::BLTZALL | regimm::BGEZALL
            );
            is_link = matches!(
                br.rt(),
                regimm::BLTZAL | regimm::BGEZAL | regimm::BLTZALL | regimm::BGEZALL
            );
            let s = ra.load_src64(a, br.rs(), SCR0);
            a.cmp_reg64(s, Reg::Xzr);
            if matches!(br.rt(), regimm::BLTZ | regimm::BLTZL | regimm::BLTZAL | regimm::BLTZALL) {
                Cond::Lt
            } else {
                Cond::Ge
            }
        }
        op::COP1 => {
            if !guards.cu1_checked {
                let slow = a.new_label();
                slow_stubs.push(SlowStub {
                    label: slow,
                    pc: br_pc,
                    next_pc: ds_pc,
                    next_pc_from_br_target: false,
                    in_delay_slot: false,
                    cycles_before: body_len,
                    is_smc: false,
                    post_io_exit: false,
                    stall_limit_exit: false,
                    dirty_mask: ra.current_dirty_mask(),
                    fpr_dirty_mask: guards.fpr.current_dirty_mask(),
                });
                a.ldrb_imm(SCR0, REG_CTX, OFF_CU1_ENABLED);
                a.cbz32(SCR0, slow);
                guards.cu1_checked = true;
            }
            let nd_tf = br.rt() & 0x1F;
            is_likely = nd_tf >= 2;
            let is_true = (nd_tf & 1) != 0;
            a.ldr32_imm(SCR0, REG_CTX, OFF_FCR31);
            let _ = a.try_tst_imm32(SCR0, ps2_ee::cop1::FCR31_COND);
            if is_true { Cond::Ne } else { Cond::Eq }
        }
        op::COP0 => {
            if !guards.cop0_checked {
                let slow = a.new_label();
                slow_stubs.push(SlowStub {
                    label: slow,
                    pc: br_pc,
                    next_pc: ds_pc,
                    next_pc_from_br_target: false,
                    in_delay_slot: false,
                    cycles_before: body_len,
                    is_smc: false,
                    post_io_exit: false,
                    stall_limit_exit: false,
                    dirty_mask: ra.current_dirty_mask(),
                    fpr_dirty_mask: guards.fpr.current_dirty_mask(),
                });
                a.ldrb_imm(SCR0, REG_CTX, OFF_COP0_USABLE);
                a.cbz32(SCR0, slow);
                guards.cop0_checked = true;
            }
            let nd_tf = br.rt() & 0x1F;
            is_likely = nd_tf >= 2;
            let is_true = (nd_tf & 1) != 0;
            a.ldrb_imm(SCR0, REG_CTX, OFF_CPCOND0);
            a.cmp_imm32(SCR0, 0);
            if is_true { Cond::Ne } else { Cond::Eq }
        }
        _ => unreachable!(),
    };

    if is_likely {
        let lbl_untaken = a.new_label();
        // Branch-and-link-likely writes $ra on MIPS regardless of branch outcome;
        // `write_imm_sext32` only emits MOVZ/MOVK/STR so NZCV flags remain intact.
        if is_link {
            ra.write_imm_sext32(a, 31, fallthrough as i32);
        }
        a.b_cond(cond.invert(), lbl_untaken);

        // Taken arm: execute delay slot, then branch to rel_target.
        if !ds_inlineable {
            emit_delay_slot_fallback(a, rel_target, ds_pc, body_len + 1, ra, &guards.fpr);
        } else {
            if ds.0 != 0 {
                a.mov_imm32(SCR0, rel_target);
                a.str32_imm(SCR0, REG_CTX, OFF_BR_TARGET);
                let mut ra_taken = *ra;
                let saved_fpr = guards.fpr;
                emit_inline_insn(
                    a,
                    ds,
                    ds_pc,
                    rel_target,
                    true,
                    body_len + 1,
                    &mut ra_taken,
                    guards,
                    slow_stubs,
                    cold_mem_stubs,
                );
                ra_taken.emit_flush_mask(a, ra_taken.current_dirty_mask());
                guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
                guards.fpr = saved_fpr;
            } else {
                ra.emit_flush_mask(a, ra.current_dirty_mask());
                guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
            }
            a.add_imm64(REG_CYC, REG_CYC, block_len as u16);
            emit_chain_dispatch_const(a, rel_target, no_stop_pc, pending_links);
        }

        // Untaken likely arm: nullify delay slot (only body_len + 1 cycles)!
        a.bind(lbl_untaken);
        ra.emit_flush_mask(a, ra.current_dirty_mask());
        guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
        a.add_imm64(REG_CYC, REG_CYC, (body_len + 1) as u16);
        emit_chain_dispatch_const(a, fallthrough, no_stop_pc, pending_links);
        return;
    }

    // Non-likely conditional branch: compute target into SCR_TARGET, then run delay slot.
    a.mov_imm32(SCR0, rel_target);
    a.mov_imm32(SCR1, fallthrough);
    a.csel32(SCR_TARGET, SCR0, SCR1, cond);
    a.str32_imm(SCR_TARGET, REG_CTX, OFF_BR_TARGET);

    if is_link {
        ra.write_imm_sext32(a, 31, fallthrough as i32);
    }

    if !ds_inlineable {
        ra.emit_flush_mask(a, ra.current_dirty_mask());
        guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
        a.add_imm64(REG_CYC, REG_CYC, (body_len + 1) as u16);
        a.mov_imm32(SCR0, ds_pc);
        a.str32_imm(SCR0, REG_CTX, OFF_PC);
        a.str32_imm(SCR_TARGET, REG_CTX, OFF_NEXT_PC);
        a.movz32(SCR0, 1, 0);
        a.strb_imm(SCR0, REG_CTX, OFF_IN_DELAY_SLOT);
        a.movz32(SCR0, EXIT_INTERP_STEP as u16, 0);
        a.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
        emit_jump_exit(a);
        return;
    }

    if ds.0 != 0 {
        emit_inline_insn(
            a,
            ds,
            ds_pc,
            fallthrough,
            true,
            body_len + 1,
            ra,
            guards,
            slow_stubs,
            cold_mem_stubs,
        );
        a.ldr32_imm(SCR_TARGET, REG_CTX, OFF_BR_TARGET);
    }

    // Fast-forward idempotent RAM polling loops in O(1) multiples of `iter_cycles`
    // up to `REG_LIM`, matching x86_64 bit-for-bit.
    a.add_imm64(REG_CYC, REG_CYC, block_len as u16);
    if !ra.is_self_loop {
        ra.emit_flush_mask(a, ra.current_dirty_mask());
    }
    if !guards.fpr.is_self_loop {
        guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
    }
    if let Some(iter_cycles) = poll_loop_cycles {
        let lbl_no_poll_ff = a.new_label();
        a.mov_imm32(SCR0, rel_target);
        a.cmp_reg32(SCR_TARGET, SCR0);
        a.b_cond(Cond::Ne, lbl_no_poll_ff);
        if !no_stop_pc {
            a.ldrb_imm(SCR0, REG_CTX, OFF_NO_STOP_PC);
            a.cbz32(SCR0, lbl_no_poll_ff);
        }
        a.ldrb_imm(SCR0, REG_CTX, OFF_EXACT_LIMIT);
        a.cbnz32(SCR0, lbl_no_poll_ff);
        a.cmp_reg64(REG_CYC, REG_LIM);
        a.b_cond(Cond::Cs, lbl_no_poll_ff);
        if ra.is_self_loop {
            ra.emit_flush_mask(a, ra.current_dirty_mask());
        }
        if guards.fpr.is_self_loop {
            guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
        }
        a.sub_reg64(SCR0, REG_LIM, REG_CYC);
        if iter_cycles > 1 {
            a.add_imm64(SCR0, SCR0, (iter_cycles - 1) as u16);
        }
        a.movz32(SCR1, iter_cycles as u16, 0);
        a.udiv64(SCR0, SCR0, SCR1);
        a.mul64(SCR0, SCR0, SCR1);
        a.add_reg64(REG_CYC, REG_CYC, SCR0);
        emit_exit_const(a, rel_target, EXIT_LIMIT);
        a.bind(lbl_no_poll_ff);
    }

    // Fast self-loop back-edge keeping `X25..=X28` (and `V16..=V27`) resident across iterations!
    // Check `REG_CYC + block_len <= REG_LIM` so a self-loop never overshoots `REG_LIM`.
    if ra.is_self_loop && rel_target == start_pc {
        let lbl_exit_loop = a.new_label();
        a.mov_imm32(SCR0, start_pc);
        a.cmp_reg32(SCR_TARGET, SCR0);
        a.b_cond(Cond::Ne, lbl_exit_loop);
        a.add_imm64(SCR1, REG_CYC, block_len as u16);
        a.cmp_reg64(SCR1, REG_LIM);
        a.b_cond(Cond::Ls, lbl_loop_top);

        a.bind(lbl_exit_loop);
        ra.emit_flush_mask(a, ra.current_dirty_mask());
        if guards.fpr.is_self_loop {
            guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
        }
        emit_chain_dispatch_pair(a, rel_target, fallthrough, no_stop_pc, pending_links);
        return;
    }

    if ra.is_self_loop {
        ra.emit_flush_mask(a, ra.current_dirty_mask());
    }
    if guards.fpr.is_self_loop {
        guards.fpr.emit_flush_mask(a, guards.fpr.current_dirty_mask());
    }
    emit_chain_dispatch_pair(a, rel_target, fallthrough, no_stop_pc, pending_links);
}

fn emit_delay_slot_fallback(
    a: &mut Asm,
    target_pc: u32,
    ds_pc: u32,
    cycles_before: u32,
    ra: &EeRegAlloc,
    fpr: &EeFprAlloc,
) {
    ra.emit_flush_mask(a, ra.current_dirty_mask());
    fpr.emit_flush_mask(a, fpr.current_dirty_mask());
    a.add_imm64(REG_CYC, REG_CYC, cycles_before as u16);
    a.mov_imm32(SCR0, ds_pc);
    a.str32_imm(SCR0, REG_CTX, OFF_PC);
    a.mov_imm32(SCR0, target_pc);
    a.str32_imm(SCR0, REG_CTX, OFF_NEXT_PC);
    a.movz32(SCR0, 1, 0);
    a.strb_imm(SCR0, REG_CTX, OFF_IN_DELAY_SLOT);
    a.movz32(SCR0, EXIT_INTERP_STEP as u16, 0);
    a.str32_imm(SCR0, REG_CTX, OFF_EXIT_REASON);
    emit_jump_exit(a);
}

// =============================================================================
// Rust Extern "C" Helpers (AAPCS64)
// =============================================================================

unsafe extern "C" fn jit_cop1_helper(ctx_ptr: *mut JitContext, raw_word: u32) {
    use ps2_ee::cop1;
    // SAFETY: `ctx_ptr` and `ctx.fpu_f_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.fpu_f_ptr` points to `Ee::cop1.fpr` (`[u32; 32]`).
    let fpr = unsafe { core::slice::from_raw_parts_mut(ctx.fpu_f_ptr, 32) };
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
            set_fmac(&mut ctx.fcr31, ovf, udf);
        }
        0x01 => {
            let (res, ovf, udf) = cop1::sub_with_flags(a, b);
            fpr[fd] = res;
            set_fmac(&mut ctx.fcr31, ovf, udf);
        }
        0x02 => {
            let (res, ovf, udf) = cop1::mul_with_flags(a, b);
            fpr[fd] = res;
            set_fmac(&mut ctx.fcr31, ovf, udf);
        }
        0x03 => {
            let (res, inv, div0) = cop1::div_with_flags(a, b);
            fpr[fd] = res;
            set_fdiv(&mut ctx.fcr31, inv, div0);
        }
        0x04 => {
            let (res, inv, div0) = cop1::sqrt_with_flags(b);
            fpr[fd] = res;
            set_fdiv(&mut ctx.fcr31, inv, div0);
        }
        0x16 => {
            let (res, inv, div0) = cop1::rsqrt_with_flags(a, b);
            fpr[fd] = res;
            set_fdiv(&mut ctx.fcr31, inv, div0);
        }
        0x18 => {
            let (res, ovf, udf) = cop1::add_with_flags(a, b);
            ctx.fpu_acc = res;
            set_fmac(&mut ctx.fcr31, ovf, udf);
        }
        0x19 => {
            let (res, ovf, udf) = cop1::sub_with_flags(a, b);
            ctx.fpu_acc = res;
            set_fmac(&mut ctx.fcr31, ovf, udf);
        }
        0x1A => {
            let (res, ovf, udf) = cop1::mul_with_flags(a, b);
            ctx.fpu_acc = res;
            set_fmac(&mut ctx.fcr31, ovf, udf);
        }
        0x1C => {
            let (res, ovf, udf) = cop1::madd_with_flags(ctx.fpu_acc, a, b);
            fpr[fd] = res;
            set_fmac(&mut ctx.fcr31, ovf, udf);
        }
        0x1D => {
            let (res, ovf, udf) = cop1::msub_with_flags(ctx.fpu_acc, a, b);
            fpr[fd] = res;
            set_fmac(&mut ctx.fcr31, ovf, udf);
        }
        0x1E => {
            let (res, ovf, udf) = cop1::madd_with_flags(ctx.fpu_acc, a, b);
            ctx.fpu_acc = res;
            set_fmac(&mut ctx.fcr31, ovf, udf);
        }
        0x1F => {
            let (res, ovf, udf) = cop1::msub_with_flags(ctx.fpu_acc, a, b);
            ctx.fpu_acc = res;
            set_fmac(&mut ctx.fcr31, ovf, udf);
        }
        0x24 => fpr[fd] = cop1::cvt_w_s(a),
        0x28 => fpr[fd] = cop1::max(a, b),
        0x29 => fpr[fd] = cop1::min(a, b),
        0x30 => ctx.fcr31 &= !cop1::FCR31_COND,
        0x32 => {
            if cop1::cmp_eq(a, b) {
                ctx.fcr31 |= cop1::FCR31_COND;
            } else {
                ctx.fcr31 &= !cop1::FCR31_COND;
            }
        }
        0x34 => {
            if cop1::cmp_lt(a, b) {
                ctx.fcr31 |= cop1::FCR31_COND;
            } else {
                ctx.fcr31 &= !cop1::FCR31_COND;
            }
        }
        0x36 => {
            if cop1::cmp_le(a, b) {
                ctx.fcr31 |= cop1::FCR31_COND;
            } else {
                ctx.fcr31 &= !cop1::FCR31_COND;
            }
        }
        _ => {}
    }
}

unsafe extern "C" fn jit_cop2_helper<B: EeBus>(
    ctx_ptr: *mut JitContext,
    raw_word: u32,
    now: u64,
) -> u32 {
    use ps2_types::cop2::Cop2Outcome;
    // SAFETY: `ctx_ptr`, `ctx.bus_ptr`, and `ctx.gpr_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.bus_ptr` points to the `B` passed into `EeJit::run_slice`.
    let bus = unsafe { &mut *(ctx.bus_ptr.cast::<B>()) };
    // SAFETY: `ctx.gpr_ptr` points to `Ee::gpr` (`[Reg128; 32]`).
    let gprs = unsafe { core::slice::from_raw_parts_mut(ctx.gpr_ptr, 32) };

    // Only `CFC2` and `CTC2` reach other parts than VU0.
    let control = matches!((raw_word >> 21) & 0x1F, 0x02 | 0x06);
    ctx.stall_delta = 0;

    // Fused deferred `VCALLMS` + COP2 execution: start VU0 and resolve the
    // following COP2 instruction in one call without prematurely shortening
    // the machine deadline when VU0 finishes within `ctx.end`.
    if !control && ctx.vu0_call_due != 0 {
        ctx.vu0_call_due = 0;
        let call_addr = ctx.vu0_call_addr as u16;
        let call_at = ctx.vu0_call_at;
        let before = bus.jit_signal_state();
        let rt_idx = Word(raw_word).rt();
        let rt_val = if rt_idx == 0 { [0; 4] } else { gprs[rt_idx].to_u32s() };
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
                ctx.sync_vu0_busy(bus);
                let after = bus.jit_signal_state();
                if after.1 != before.1 && after.1 < ctx.end {
                    ctx.end = after.1;
                    ctx.limit = after.1;
                }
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
        ctx.sync_vu0_busy(bus);
        let after_deadline = bus.jit_signal_state().1;
        if after_deadline != before.1 && after_deadline < ctx.end {
            ctx.end = after_deadline;
        }
        ctx.limit = ctx.end;
        return status;
    }

    ctx.run_vu0_call(bus);
    let before = bus.jit_signal_state();
    let rt_idx = Word(raw_word).rt();
    let rt_val = if rt_idx == 0 { [0; 4] } else { gprs[rt_idx].to_u32s() };

    if is_vcallms(raw_word) && bus.vu0_call(vcallms_addr(raw_word), now) {
        ctx.sync_vu0_busy(bus);
        let after = bus.jit_signal_state();
        if after.1 != before.1 && after.1 < ctx.end {
            ctx.end = after.1;
            ctx.limit = after.1;
        }
        return 0;
    }

    let (outcome, cur_now) = bus.exec_cop2_with_limit(raw_word, rt_val, now, ctx.end);
    let adv = cur_now.saturating_sub(now);
    if adv > 0 {
        ctx.stall_delta = adv;
        if matches!(outcome, Cop2Outcome::Stalled) && cur_now >= ctx.end {
            ctx.sync_vu0_busy(bus);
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
    ctx.sync_vu0_busy(bus);
    if control {
        ctx.scratchpad_ptr = scratchpad::direct_ptr(bus);
        let after = bus.jit_signal_state();
        if after.0 != before.0 {
            ctx.limit = cur_now;
            ctx.end = cur_now;
        } else if after.1 != before.1 && after.1 < ctx.end {
            ctx.end = after.1;
            ctx.limit = after.1;
        }
    } else {
        let after_deadline = bus.jit_signal_state().1;
        if after_deadline != before.1 && after_deadline < ctx.end {
            ctx.end = after_deadline;
            ctx.limit = after_deadline;
        }
    }
    status
}

unsafe extern "C" fn jit_lqc2_helper<B: EeBus>(ctx_ptr: *mut JitContext, ft: u32, now: u64) {
    // SAFETY: `ctx_ptr` and `ctx.bus_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.bus_ptr` points to `B` for `run_slice`.
    let bus = unsafe { &mut *(ctx.bus_ptr.cast::<B>()) };
    ctx.run_vu0_call(bus);
    bus.lqc2(ft as u8, ctx.tmp_qword, now);
    ctx.scratchpad_ptr = scratchpad::direct_ptr(bus);
    ctx.sync_vu0_busy(bus);
}

unsafe extern "C" fn jit_sqc2_helper<B: EeBus>(ctx_ptr: *mut JitContext, ft: u32, now: u64) {
    // SAFETY: `ctx_ptr` and `ctx.bus_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.bus_ptr` points to `B` for `run_slice`.
    let bus = unsafe { &mut *(ctx.bus_ptr.cast::<B>()) };
    ctx.run_vu0_call(bus);
    ctx.tmp_qword = bus.sqc2(ft as u8, now);
    ctx.sync_vu0_busy(bus);
}

unsafe extern "C" fn jit_system_helper(
    ctx_ptr: *mut JitContext,
    raw_word: u32,
    value: u32,
    now: u64,
) -> u32 {
    // SAFETY: `ctx_ptr` and `ctx.cop0_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.cop0_ptr` points to `Ee::cop0` for the duration of `run_slice`.
    let cop0 = unsafe { &mut *ctx.cop0_ptr };
    let w = Word(raw_word);
    let is_mtc0 = w.op() == op::COP0 && w.rs() == 0x04;
    if (cop0.status & status::ERL) != 0 || (is_mtc0 && (value & status::ERL) != 0) {
        return SYSTEM_INTERPRET;
    }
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

unsafe extern "C" fn jit_mfc0_helper(ctx_ptr: *mut JitContext, raw_word: u32, now: u64) -> u32 {
    // SAFETY: `ctx_ptr` and `ctx.cop0_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.cop0_ptr` points to `Ee::cop0` for the duration of `run_slice`.
    let cop0 = unsafe { &mut *ctx.cop0_ptr };
    let delta = now.saturating_sub(ctx.synced_cycles);
    if delta > 0 {
        cop0.tick_random_n(delta);
        cop0.timer.catch_up(now);
        cop0.tick_perf(delta as u32);
        ctx.synced_cycles = now;
    }
    let w = Word(raw_word);
    let rd = w.rd() as u8;
    if rd == ps2_ee::cop0::reg::PERF { cop0.read_perf(w.funct()) } else { cop0.read_reg(rd) }
}

unsafe extern "C" fn jit_mmi_helper(ctx_ptr: *mut JitContext, raw_word: u32) {
    // SAFETY: `ctx_ptr` and `ctx.gpr_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.gpr_ptr` points to `Ee::gpr` (`[Reg128; 32]`).
    let gpr = unsafe { &mut *(ctx.gpr_ptr.cast::<[Reg128; 32]>()) };
    let word = Word(raw_word);
    if let Some(mmi) = decode_mmi(word) {
        let mut regs =
            MmiRegs { gpr, hi: ctx.hi, lo: ctx.lo, hi1: ctx.hi1, lo1: ctx.lo1, sa: ctx.sa };
        regs.exec_decoded(mmi, word);
        ctx.hi = regs.hi;
        ctx.lo = regs.lo;
        ctx.hi1 = regs.hi1;
        ctx.lo1 = regs.lo1;
    }
}

unsafe extern "C" fn jit_cache_helper(ctx_ptr: *mut JitContext, raw_word: u32) -> u32 {
    // SAFETY: `ctx_ptr` is uniquely borrowed for the duration of `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.gpr_ptr` points to `Ee::gpr` (`[Reg128; 32]`).
    let gprs = unsafe { core::slice::from_raw_parts(ctx.gpr_ptr, 32) };
    // SAFETY: `ctx.cop0_ptr` points to `Ee::cop0`.
    let cop0 = unsafe { &mut *ctx.cop0_ptr };
    // SAFETY: `ctx.caches_ptr` points to `Ee::caches`.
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

unsafe extern "C" fn jit_io_load_helper<B: EeBus>(
    ctx_ptr: *mut JitContext,
    phys: u32,
    opc_and_rt: u32,
    now: u64,
) -> u32 {
    // SAFETY: `ctx_ptr`, `ctx.bus_ptr`, and `ctx.gpr_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.bus_ptr` points to `B`.
    let bus = unsafe { &mut *(ctx.bus_ptr.cast::<B>()) };
    ctx.run_vu0_call(bus);
    // SAFETY: `ctx.gpr_ptr` points to `Ee::gpr` (`[Reg128; 32]`).
    let gprs = unsafe { core::slice::from_raw_parts_mut(ctx.gpr_ptr, 32) };
    let opc = (opc_and_rt & 0xFF) as u8;
    let rt = ((opc_and_rt >> 8) & 0x1F) as usize;
    if ctx.last_fault_pc != 0 {
        try_backpatch_fault_site(ctx);
    }

    if matches!(opc, op::LW | op::LWU)
        && phys >= SCRATCHPAD_LEN
        && let Some((v, next_tick)) = bus.fast_read32_io(phys, now)
    {
        if rt != 0 {
            gprs[rt].lo = if opc == op::LW { i64::from(v as i32) as u64 } else { u64::from(v) };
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
                gprs[rt].lo = i64::from(v as i8) as u64;
            }
            c
        }
        op::LBU => {
            let (v, c) = mem.read8(phys, now);
            if rt != 0 {
                gprs[rt].lo = u64::from(v);
            }
            c
        }
        op::LH => {
            let (v, c) = mem.read16(phys, now);
            if rt != 0 {
                gprs[rt].lo = i64::from(v as i16) as u64;
            }
            c
        }
        op::LHU => {
            let (v, c) = mem.read16(phys, now);
            if rt != 0 {
                gprs[rt].lo = u64::from(v);
            }
            c
        }
        op::LW => {
            let (v, c) = mem.read32(phys, now);
            loaded_u32 = Some(v);
            if rt != 0 {
                gprs[rt].lo = i64::from(v as i32) as u64;
            }
            c
        }
        op::LWU => {
            let (v, c) = mem.read32(phys, now);
            loaded_u32 = Some(v);
            if rt != 0 {
                gprs[rt].lo = u64::from(v);
            }
            c
        }
        op::LD => {
            let (v, c) = mem.read64(phys, now);
            if rt != 0 {
                gprs[rt].lo = v;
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
            // SAFETY: `ctx.fpu_f_ptr` points to `Ee::cop1.fpr` (`[u32; 32]`).
            let fpr = unsafe { core::slice::from_raw_parts_mut(ctx.fpu_f_ptr, 32) };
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
        return u32::from(bus.has_dirty_ram_pages());
    }
    ctx.scratchpad_ptr = scratchpad::direct_ptr(bus);
    ctx.sync_vu0_busy(bus);
    let after = bus.jit_signal_state();
    if after != before || bus.has_dirty_ram_pages() {
        ctx.poll_streak = 0;
        return 1;
    }
    if let Some(v) = loaded_u32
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

unsafe extern "C" fn jit_io_store_helper<B: EeBus>(
    ctx_ptr: *mut JitContext,
    phys: u32,
    opc_and_rt: u32,
    now: u64,
) -> u32 {
    // SAFETY: `ctx_ptr`, `ctx.bus_ptr`, and `ctx.gpr_ptr` are uniquely borrowed for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    // SAFETY: `ctx.bus_ptr` points to `B`.
    let bus = unsafe { &mut *(ctx.bus_ptr.cast::<B>()) };
    ctx.run_vu0_call(bus);
    // SAFETY: `ctx.gpr_ptr` points to `Ee::gpr` (`[Reg128; 32]`).
    let gprs = unsafe { core::slice::from_raw_parts(ctx.gpr_ptr, 32) };
    let opc = (opc_and_rt & 0xFF) as u8;
    let rt = ((opc_and_rt >> 8) & 0x1F) as usize;
    ctx.poll_streak = 0;
    if ctx.last_fault_pc != 0 {
        try_backpatch_fault_site(ctx);
    }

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
            // SAFETY: `ctx.fpu_f_ptr` points to `Ee::cop1.fpr` (`[u32; 32]`).
            let fpr = unsafe { core::slice::from_raw_parts(ctx.fpu_f_ptr, 32) };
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
        return u32::from(bus.has_dirty_ram_pages());
    }
    ctx.scratchpad_ptr = scratchpad::direct_ptr(bus);
    ctx.sync_vu0_busy(bus);
    let after = bus.jit_signal_state();
    u32::from(after != before || cost != 0 || bus.has_dirty_ram_pages())
}

/// Async-signal-safe fault handler registered via [`FastmemGuard`] during `EeJit::run_slice`.
/// Looks up the faulting instruction PC in the sorted `fault_table` and redirects
/// execution to its in-block cold recovery stub.
unsafe fn fastmem_fault_callback(ctx_ptr: *mut (), info: FaultInfo) -> Option<usize> {
    // SAFETY: `ctx_ptr` points to the live `JitContext` for the duration of `FastmemGuard`,
    // and `fault_table_ptr..fault_table_len` is immutable while compiled code executes.
    let ctx = unsafe { &mut *(ctx_ptr.cast::<JitContext>()) };
    if ctx.fault_table_ptr.is_null() || ctx.fault_table_len == 0 {
        return None;
    }
    // SAFETY: `fault_table_ptr` points to `fault_table_len` sorted `FaultEntry` values.
    let table = unsafe { core::slice::from_raw_parts(ctx.fault_table_ptr, ctx.fault_table_len) };
    let idx = table.binary_search_by_key(&info.pc, |e| e.fault_pc).ok()?;
    let entry = table[idx];
    ctx.last_fault_pc = entry.fault_pc;
    ctx.last_fault_stub = entry.stub_pc;
    Some(entry.stub_pc)
}

/// Backpatches the most recent faulting fastmem instruction into an unconditional
/// `b rel26` jump to its in-block cold stub so hot MMIO or false-shared `.data`
/// accesses never incur a second kernel trap.
#[cold]
fn try_backpatch_fault_site(ctx: &mut JitContext) {
    let fault_pc = ctx.last_fault_pc;
    let stub_pc = ctx.last_fault_stub;
    ctx.last_fault_pc = 0;
    ctx.last_fault_stub = 0;
    if fault_pc == 0 || stub_pc == 0 || ctx.code_mem_ptr.is_null() {
        return;
    }
    let rel = (stub_pc as isize) - (fault_pc as isize);
    if let Some(word) = encode_b_rel26(rel) {
        // SAFETY: `code_mem_ptr` points to `EeJit.code.memory` on the executing thread,
        // `fault_pc` is a 4-byte aligned instruction inside a compiled block, and `word`
        // is a valid unconditional branch to the block's own cold stub.
        unsafe {
            let _ = (*ctx.code_mem_ptr).patch_words(fault_pc as *const u8, &[word]);
        }
    }
}

unsafe extern "C" fn jit_backpatch_helper(ctx_ptr: *mut JitContext) {
    // SAFETY: `ctx_ptr` points to the live `JitContext` for `run_slice`.
    let ctx = unsafe { &mut *ctx_ptr };
    try_backpatch_fault_site(ctx);
}

// =============================================================================
// Lockstep AArch64 Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_types::bus::{Cost, Device};
    use ps2_types::cop2::Cop2Outcome;

    struct TestBus {
        ram: Vec<u8>,
        scratchpad: Vec<u8>,
    }

    impl TestBus {
        fn new() -> Self {
            Self { ram: vec![0u8; RAM_LEN], scratchpad: vec![0u8; SCRATCHPAD_LEN as usize] }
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
            (self.ram.get(offset as usize).copied().unwrap_or(0), 0)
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
            if let Some(slot) = self.ram.get_mut(offset as usize) {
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

    fn run_lockstep(words: &[u32], start_pc: u32, cycles: Cycle) -> JitStats {
        let mut bus_interp = TestBus::new();
        let mut bus_jit = TestBus::new();
        bus_interp.write_words(start_pc, words);
        bus_jit.write_words(start_pc, words);

        let mut ee_interp = Ee::new();
        ee_interp.pc = start_pc;
        ee_interp.next_pc = start_pc + 4;
        let mut ee_jit = ee_interp.clone();

        let mut jit = EeJit::new().expect("AArch64 EeJit initializes");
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
        assert_eq!(bus_jit.ram, bus_interp.ram, "RAM mismatch");
        assert!(jit.stats().blocks_compiled > 0, "expected compiled blocks");
        jit.stats()
    }

    #[test]
    fn a64_jit_matches_interpreter_on_alu_loops_branches_and_mem() {
        // Compute sum(1..=20) with self-loop, 64-bit shifts, MUL/DIV, LQ/SQ, LWL/LWR, SWL/SWR.
        let program = [
            0x2401_0014, // addiu $1, $0, 20
            0x2402_0000, // addiu $2, $0, 0
            0x3C03_0001, // lui   $3, 1 (0x0001_0000)
            // loop @ +0x0C:
            0x0041_1021, // addu  $2, $2, $1
            0x2421_FFFF, // addiu $1, $1, -1
            0x1420_FFFD, // bne   $1, $0, -3 (back to +0x0C)
            0x0000_0000, // nop
            // store & reload via SW, LH, LB, LWL/LWR, SQ/LQ:
            0xAC62_0000, // sw    $2, 0($3)
            0x8C64_0000, // lw    $4, 0($3)
            0x8465_0000, // lh    $5, 0($3)
            0x8066_0000, // lb    $6, 0($3)
            0x7C62_0010, // sq    $2, 16($3)
            0x7867_0010, // lq    $7, 16($3)
            // DIV / DIVU edge cases:
            0x2408_FFFB, // addiu $8, $0, -5
            0x2409_0000, // addiu $9, $0, 0
            0x0109_001A, // div   $8, $9  (div by 0)
            0x0000_5012, // mflo  $10
            0x0000_5810, // mfhi  $11
            0x2409_0002, // addiu $9, $0, 2
            0x0109_001A, // div   $8, $9
            0x0000_6012, // mflo  $12
            0x0000_6810, // mfhi  $13
            0x1000_FFFF, // beq   $0, $0, -1 (idle loop)
            0x0000_0000, // nop
        ];
        run_lockstep(&program, 0x0010_0000, 400);
    }

    #[test]
    fn a64_jit_matches_interpreter_on_128bit_neon_mmi_and_cop1() {
        // Build two 128-bit registers via PCPYLD/PEXTLW, run NEON PADDH/PSUBH/PADDSH/
        // PMAXH/PMINH/PPACH/PPACB/PINTEH/PINTH/PREVH/PAND/POR/PXOR/PNOR + COP1 FPU ops.
        let program = [
            0x3C01_1234, // lui   $1, 0x1234
            0x3421_5678, // ori   $1, $1, 0x5678
            0x3C02_9ABC, // lui   $2, 0x9ABC
            0x3442_DEF0, // ori   $2, $2, 0xDEF0
            0x7022_1B89, // pcpyld $3, $1, $2
            0x7041_2389, // pcpyld $4, $2, $1
            0x7064_2908, // paddh $5, $3, $4
            0x7064_3148, // psubh $6, $3, $4
            0x7064_3D08, // paddsh $7, $3, $4
            0x7064_41C8, // pmaxh $8, $3, $4
            0x7064_49E8, // pminh $9, $3, $4
            0x7064_55C8, // ppach $10, $3, $4
            0x7064_5EC8, // ppacb $11, $3, $4
            0x7064_62A9, // pinteh $12, $3, $4
            0x7064_6A89, // pinth $13, $3, $4
            0x7003_76C9, // prevh $14, $3
            0x7064_7C89, // pand  $15, $3, $4
            0x7064_84A9, // por   $16, $3, $4
            0x7064_8CC9, // pxor  $17, $3, $4
            0x7064_94E9, // pnor  $18, $3, $4
            0x7003_98F4, // psllh $19, $3, 3
            0x7003_A0B6, // psrlh $20, $3, 2
            0x7003_A8F7, // psrah $21, $3, 3
            // COP1 ops:
            0x2416_0007, // addiu $22, $0, 7
            0x2417_FFFD, // addiu $23, $0, -3
            0x4496_0800, // mtc1  $22, $f1
            0x4497_1000, // mtc1  $23, $f2
            0x4680_0860, // cvt.s.w $f1, $f1
            0x4680_10A0, // cvt.s.w $f2, $f2
            0x4602_08C0, // add.s $f3, $f1, $f2
            0x4602_0902, // mul.s $f4, $f1, $f2
            0x4600_2164, // cvt.w.s $f5, $f4
            0x4401_2800, // mfc1  $1, $f5
            0x4601_1034, // c.lt.s $f2, $f1
            0x4501_0002, // bc1t +2
            0x2418_0001, // addiu $24, $0, 1 (delay slot)
            0x2419_00AA, // addiu $25, $0, 0xAA (skipped)
            0x241A_00BB, // addiu $26, $0, 0xBB (taken target)
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];
        run_lockstep(&program, 0x0010_0000, 200);
    }

    #[test]
    fn a64_jit_two_level_smc_ignores_same_page_data_writes_and_catches_code_writes() {
        // Code lives at 0x0010_0000..0x0010_0040; data write to 0x0010_0800 (same 4 KiB page)
        // must produce 0 SMC hits, then writing a new instruction at 0x0010_0028 must trigger SMC.
        let program = [
            0x3C01_0010, // lui   $1, 0x0010
            0x2402_0077, // addiu $2, $0, 0x77
            0xAC22_0800, // sw    $2, 0x800($1) -> same page data write (NO SMC!)
            0x3C03_2404, // lui   $3, 0x2404
            0x3463_0099, // ori   $3, $3, 0x0099 -> opcode: addiu $4, $0, 0x99
            0xAC23_0028, // sw    $3, 0x28($1)  -> overwrites instruction below (SMC!)
            0x0000_0000, // nop
            0x0000_0000, // nop
            0x0000_0000, // nop
            0x0000_0000, // nop
            0x2404_0011, // @+0x28: overwritten to addiu $4, $0, 0x99
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];
        let stats = run_lockstep(&program, 0x0010_0000, 120);
        assert_eq!(
            stats.smc_hits, 1,
            "expected exactly 1 SMC hit (code write only, not data write)"
        );
    }

    #[test]
    fn a64_jit_handles_signed_overflow_traps_and_unaligned_loads_stores() {
        let program = [
            0x3C01_0002, // lui   $1, 2 (0x0002_0000)
            0x3C02_1122, // lui   $2, 0x1122
            0x3442_3344, // ori   $2, $2, 0x3344
            0xAC22_0000, // sw    $2, 0($1)
            0x3C03_5566, // lui   $3, 0x5566
            0x3463_7788, // ori   $3, $3, 0x7788
            0xAC23_0004, // sw    $3, 4($1)
            // Unaligned LWL/LWR at offset +1..+4:
            0x2404_0000, // addiu $4, $0, 0
            0x8824_0004, // lwl   $4, 4($1)
            0x9824_0001, // lwr   $4, 1($1)
            // Unaligned SWL/SWR at offset +9..+12:
            0xA824_000C, // swl   $4, 12($1)
            0xB824_0009, // swr   $4, 9($1)
            0x8C25_0008, // lw    $5, 8($1)
            0x8C26_000C, // lw    $6, 12($1)
            // Signed overflow trap (0x7FFF_FFFF + 1 via ADDI -> exception):
            0x3C07_7FFF, // lui   $7, 0x7FFF
            0x34E7_FFFF, // ori   $7, $7, 0xFFFF
            0x20E8_0001, // addi  $8, $7, 1 (traps!)
            0x1000_FFFF, // beq   $0, $0, -1
            0x0000_0000, // nop
        ];
        run_lockstep(&program, 0x0010_0000, 120);
    }

    const fn r_ins(op: u32, rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
    }

    const fn i_ins(op: u32, rs: u32, rt: u32, imm: i16) -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32)
    }

    const fn j_ins(op: u32, target_addr: u32) -> u32 {
        (op << 26) | ((target_addr >> 2) & 0x03FF_FFFF)
    }

    #[test]
    fn a64_jit_matches_interpreter_on_madd_pipe1_div_edge_cases_and_64bit_shifts() {
        let program = [
            i_ins(0x0F, 0, 1, -0x8000i16), // lui   $1, 0x8000 (i32::MIN)
            i_ins(0x09, 0, 2, -1),         // addiu $2, $0, -1
            r_ins(0x00, 1, 2, 0, 0, 0x1A), // div   $1, $2 (i32::MIN / -1 edge case)
            r_ins(0x00, 0, 0, 3, 0, 0x12), // mflo  $3
            r_ins(0x00, 0, 0, 4, 0, 0x10), // mfhi  $4
            r_ins(0x00, 1, 0, 0, 0, 0x1B), // divu  $1, $0 (unsigned / 0)
            r_ins(0x00, 0, 0, 5, 0, 0x12), // mflo  $5
            r_ins(0x00, 0, 0, 6, 0, 0x10), // mfhi  $6
            // Pipe 0 & Pipe 1 MULT/MADD/MADDU + DIV1/DIVU1:
            i_ins(0x09, 0, 7, 1234),        // addiu $7, $0, 1234
            i_ins(0x09, 0, 8, -567),        // addiu $8, $0, -567
            r_ins(0x00, 7, 8, 9, 0, 0x18),  // mult  $9, $7, $8
            r_ins(0x1C, 7, 8, 10, 0, 0x00), // madd  $10, $7, $8
            r_ins(0x1C, 7, 8, 11, 0, 0x01), // maddu $11, $7, $8
            r_ins(0x1C, 7, 8, 12, 0, 0x18), // mult1 $12, $7, $8
            r_ins(0x1C, 7, 8, 13, 0, 0x20), // madd1 $13, $7, $8
            r_ins(0x1C, 7, 8, 14, 0, 0x21), // maddu1 $14, $7, $8
            r_ins(0x1C, 0, 0, 15, 0, 0x12), // mflo1 $15
            r_ins(0x1C, 0, 0, 16, 0, 0x10), // mfhi1 $16
            r_ins(0x1C, 7, 8, 0, 0, 0x1A),  // div1  $7, $8
            r_ins(0x1C, 0, 0, 17, 0, 0x12), // mflo1 $17
            r_ins(0x1C, 0, 0, 18, 0, 0x10), // mfhi1 $18
            // 64-bit shifts, DADDU/DSUBU, MOVZ/MOVN, MTSA/MFSA:
            r_ins(0x00, 0, 7, 19, 3, 0x3C),   // dsll32 $19, $7, 3
            r_ins(0x00, 19, 8, 20, 0, 0x2D),  // daddu  $20, $19, $8
            r_ins(0x00, 20, 19, 21, 0, 0x2F), // dsubu  $21, $20, $19
            r_ins(0x00, 0, 20, 22, 5, 0x3F),  // dsra32 $22, $20, 5
            r_ins(0x00, 7, 0, 23, 0, 0x0A),   // movz   $23, $7, $0 (writes $7)
            r_ins(0x00, 8, 7, 24, 0, 0x0B),   // movn   $24, $8, $7 (writes $8)
            r_ins(0x00, 7, 0, 0, 0, 0x29),    // mtsa   $7
            r_ins(0x00, 0, 0, 25, 0, 0x28),   // mfsa   $25
            // $zero-as-Rn immediate ALU / compare edge cases (must never decode as SP!):
            i_ins(0x08, 0, 26, 42), // addi   $26, $0, 42
            i_ins(0x18, 0, 27, -7), // daddi  $27, $0, -7
            i_ins(0x0A, 0, 28, 5),  // slti   $28, $0, 5  (1)
            i_ins(0x0B, 0, 29, 0),  // sltiu  $29, $0, 0  (0)
            i_ins(0x0B, 0, 30, -1), // sltiu  $30, $0, -1 (1)
            0x1000_FFFF,            // beq $0, $0, -1
            0,                      // nop
        ];
        run_lockstep(&program, 0x0010_0000, 200);
    }

    #[test]
    fn a64_jit_matches_interpreter_on_likely_link_branches_jalr_and_stop_pc() {
        // Test BLTZALL untaken (nullifies delay slot, still sets $ra = PC+8),
        // BGEZALL taken (runs delay slot, sets $ra = PC+8), JAL/JR, JALR, and stop_pc.
        let base = 0x0010_0000u32;
        let program = [
            i_ins(0x09, 0, 1, 5),           // +0x00: addiu $1, $0, 5 (>= 0)
            i_ins(0x01, 1, 0x12, 2),        // +0x04: bltzall $1, +2 (UNTAKEN -> $31 = +0x0C)
            i_ins(0x09, 0, 2, 0x77),        // +0x08: addiu $2, $0, 0x77 (MUST BE NULLIFIED)
            r_ins(0x00, 31, 0, 3, 0, 0x21), // +0x0C: addu  $3, $31, $0 (captures $ra from bltzall)
            i_ins(0x01, 1, 0x13, 2), // +0x10: bgezall $1, +2 (TAKEN -> target +0x1C, $31 = +0x18)
            i_ins(0x09, 0, 4, 0x44), // +0x14: addiu $4, $0, 0x44 (delay slot RUNS)
            i_ins(0x09, 0, 5, 0x55), // +0x18: addiu $5, $0, 0x55 (skipped)
            r_ins(0x00, 31, 0, 6, 0, 0x21), // +0x1C: addu  $6, $31, $0 (captures $ra from bgezall)
            j_ins(0x03, base + 0x30), // +0x20: jal   +0x30 ($31 = +0x28)
            i_ins(0x09, 0, 7, 1),    // +0x24: addiu $7, $0, 1 (delay slot)
            i_ins(0x09, 7, 7, 10),   // +0x28: addiu $7, $7, 10 (return target)
            0x1000_FFFF,             // +0x2C: beq $0, $0, -1
            // subroutine at +0x30:
            r_ins(0x00, 31, 0, 0, 0, 0x08), // +0x30: jr $31
            i_ins(0x09, 7, 7, 100),         // +0x34: addiu $7, $7, 100 (delay slot)
        ];
        run_lockstep(&program, base, 150);

        // Also verify exact `stop_pc` stopping mid-block.
        let mut bus_i = TestBus::new();
        let mut bus_j = TestBus::new();
        bus_i.write_words(base, &program);
        bus_j.write_words(base, &program);
        let mut ee_i = Ee::new();
        ee_i.pc = base;
        ee_i.next_pc = base + 4;
        let mut ee_j = ee_i.clone();
        let mut jit = EeJit::new().expect("init");
        let stop = base + 0x1C;
        let ci = ee_i.run_slice(200, stop, u32::MAX, &mut bus_i, |_, _| 200);
        let cj = jit.run_slice(&mut ee_j, 200, stop, u32::MAX, &mut bus_j, |_, _| 200);
        assert_eq!(cj, ci);
        assert_eq!(ee_j.pc, stop);
        assert_eq!(ee_j.gpr, ee_i.gpr);
    }

    #[test]
    fn a64_jit_matches_interpreter_on_unaligned_64bit_scratchpad_and_cop0() {
        let program = [
            // Scratchpad base 0x7000_0000 and uncached RAM 0x2002_0000:
            i_ins(0x0F, 0, 1, 0x7000),     // lui   $1, 0x7000 (scratchpad)
            i_ins(0x0F, 0, 2, 0x2002),     // lui   $2, 0x2002 (uncached RAM)
            i_ins(0x0F, 0, 3, 0x1234),     // lui   $3, 0x1234
            i_ins(0x0D, 3, 3, 0x5678),     // ori   $3, $3, 0x5678
            r_ins(0x00, 0, 3, 4, 4, 0x3C), // dsll32 $4, $3, 4
            r_ins(0x00, 4, 3, 4, 0, 0x25), // or    $4, $4, $3 (full 64-bit value)
            // Write to scratchpad and uncached RAM, then exercise SDL/SDR/LDL/LDR:
            i_ins(0x3F, 1, 4, 0),  // sd    $4, 0($1)
            i_ins(0x37, 1, 5, 0),  // ld    $5, 0($1)
            i_ins(0x3F, 2, 4, 0),  // sd    $4, 0($2)
            i_ins(0x2C, 1, 4, 15), // sdl   $4, 15($1) (unaligned 64-bit store at +8..+15)
            i_ins(0x2D, 1, 4, 8),  // sdr   $4, 8($1)
            i_ins(0x2C, 1, 4, 21), // sdl   $4, 21($1) (unaligned at +14..+21)
            i_ins(0x2D, 1, 4, 14), // sdr   $4, 14($1)
            i_ins(0x1A, 1, 6, 21), // ldl   $6, 21($1)
            i_ins(0x1B, 1, 6, 14), // ldr   $6, 14($1)
            // COP0 MFC0 COUNT ($9), STATUS ($12), DI:
            r_ins(0x10, 0x00, 7, 9, 0, 0),    // mfc0  $7, $9 (Count)
            r_ins(0x10, 0x00, 8, 12, 0, 0),   // mfc0  $8, $12 (Status)
            r_ins(0x10, 0x10, 0, 0, 0, 0x39), // di
            r_ins(0x10, 0x00, 9, 12, 0, 0),   // mfc0  $9, $12 (Status after DI)
            0x1000_FFFF,                      // beq   $0, $0, -1
            0,                                // nop
        ];
        run_lockstep(&program, 0x0010_0000, 160);
    }

    #[test]
    fn a64_jit_matches_interpreter_on_full_neon_mmi_pack_ext_and_fpu_edge_cases() {
        let program = [
            i_ins(0x0F, 0, 1, 0x7F80),         // lui $1, 0x7F80
            i_ins(0x0D, 1, 1, -0x7FFF),        // ori $1, $1, 0x8001
            i_ins(0x0F, 0, 2, -0x0001),        // lui $2, 0xFFFF
            i_ins(0x0D, 2, 2, 0x0102),         // ori $2, $2, 0x0102
            r_ins(0x1C, 1, 2, 3, 0x0E, 0x09),  // pcpyld $3, $1, $2
            r_ins(0x1C, 2, 1, 4, 0x0E, 0x29),  // pcpyud $4, $2, $1
            r_ins(0x1C, 3, 4, 5, 0x12, 0x08),  // pextlw $5, $3, $4
            r_ins(0x1C, 3, 4, 6, 0x12, 0x28),  // pextuw $6, $3, $4
            r_ins(0x1C, 3, 4, 7, 0x13, 0x08),  // ppacw  $7, $3, $4
            r_ins(0x1C, 3, 4, 8, 0x16, 0x08),  // pextlh $8, $3, $4
            r_ins(0x1C, 3, 4, 9, 0x16, 0x28),  // pextuh $9, $3, $4
            r_ins(0x1C, 3, 4, 10, 0x1A, 0x08), // pextlb $10, $3, $4
            r_ins(0x1C, 3, 4, 11, 0x1A, 0x28), // pextub $11, $3, $4
            r_ins(0x1C, 3, 4, 12, 0x18, 0x08), // paddsb $12, $3, $4
            r_ins(0x1C, 3, 4, 13, 0x19, 0x08), // psubsb $13, $3, $4
            r_ins(0x1C, 3, 4, 14, 0x18, 0x28), // paddub $14, $3, $4
            r_ins(0x1C, 3, 4, 15, 0x19, 0x28), // psubub $15, $3, $4
            r_ins(0x1C, 3, 4, 16, 0x02, 0x08), // pcgtw  $16, $3, $4
            r_ins(0x1C, 3, 4, 17, 0x02, 0x28), // pceqw  $17, $3, $4
            r_ins(0x1C, 0, 3, 18, 0, 0x3E),    // psrlw  $18, $3, 0 (shift-by-0 guard!)
            r_ins(0x1C, 0, 3, 19, 0, 0x3F),    // psraw  $19, $3, 0 (shift-by-0 guard!)
            r_ins(0x1C, 0, 3, 20, 5, 0x3C),    // psllw  $20, $3, 5
            // COP1 FPU edge ops: ABS.S, NEG.S, MOV.S, DIV.S, SQRT.S, ADDA.S, MADD.S, MAX.S, MIN.S, C.LE.S
            i_ins(0x09, 0, 21, 9),             // addiu $21, $0, 9
            i_ins(0x09, 0, 22, -4),            // addiu $22, $0, -4
            r_ins(0x11, 0x04, 21, 1, 0, 0),    // mtc1  $21, $f1
            r_ins(0x11, 0x04, 22, 2, 0, 0),    // mtc1  $22, $f2
            r_ins(0x11, 0x14, 0, 1, 1, 0x20),  // cvt.s.w $f1, $f1 (9.0)
            r_ins(0x11, 0x14, 0, 2, 2, 0x20),  // cvt.s.w $f2, $f2 (-4.0)
            r_ins(0x11, 0x10, 0, 2, 3, 0x05),  // abs.s $f3, $f2 (4.0)
            r_ins(0x11, 0x10, 0, 1, 4, 0x07),  // neg.s $f4, $f1 (-9.0)
            r_ins(0x11, 0x10, 0, 3, 5, 0x06),  // mov.s $f5, $f3 (4.0)
            r_ins(0x11, 0x10, 3, 1, 6, 0x03),  // div.s $f6, $f1, $f3 (2.25)
            r_ins(0x11, 0x10, 1, 0, 7, 0x04),  // sqrt.s $f7, $f1 (3.0)
            r_ins(0x11, 0x10, 3, 7, 0, 0x18),  // adda.s $f7, $f3 (acc = 7.0)
            r_ins(0x11, 0x10, 5, 7, 8, 0x1C),  // madd.s $f8, $f7, $f5 (7 + 3*4 = 19.0)
            r_ins(0x11, 0x10, 2, 1, 9, 0x28),  // max.s $f9, $f1, $f2
            r_ins(0x11, 0x10, 2, 1, 10, 0x29), // min.s $f10, $f1, $f2
            r_ins(0x11, 0x10, 1, 2, 0, 0x36),  // c.le.s $f2, $f1 (true)
            i_ins(0x11, 0x08, 0x03, 2),        // bc1tl +2 (taken)
            i_ins(0x09, 0, 23, 42),            // addiu $23, $0, 42 (delay slot runs)
            i_ins(0x09, 0, 24, 99),            // addiu $24, $0, 99 (skipped)
            0x1000_FFFF,                       // beq $0, $0, -1
            0,                                 // nop
        ];
        run_lockstep(&program, 0x0010_0000, 200);
    }

    #[test]
    fn a64_jit_matches_interpreter_on_mtsab_mtsah_qfsrv_and_exact_cycle_limit() {
        // Exercise MTSAB (byte shift 0..15) and MTSAH (halfword shift 0..14) with QFSRV
        // (128-bit unaligned memcpy funnel shift) and exact cycle-limit stopping inside
        // a tight self-loop (must never overshoot `target`).
        let program = [
            i_ins(0x0F, 0, 1, 0x1122),         // lui    $1, 0x1122
            i_ins(0x0D, 1, 1, 0x3344),         // ori    $1, $1, 0x3344
            i_ins(0x0F, 0, 2, 0x5566),         // lui    $2, 0x5566
            i_ins(0x0D, 2, 2, 0x7788),         // ori    $2, $2, 0x7788
            r_ins(0x1C, 1, 2, 3, 0x0E, 0x09),  // pcpyld $3, $1, $2
            r_ins(0x1C, 2, 1, 4, 0x0E, 0x09),  // pcpyld $4, $2, $1
            i_ins(0x09, 0, 5, 5),              // addiu  $5, $0, 5
            i_ins(0x01, 5, 0x18, 2),           // mtsab  $5, 2  -> sa = (5 ^ 2) & 0xF = 7 bytes
            r_ins(0x00, 0, 0, 6, 0, 0x28),     // mfsa   $6     -> 7
            r_ins(0x1C, 3, 4, 7, 0x1B, 0x28),  // qfsrv  $7, $3, $4
            i_ins(0x01, 5, 0x19, 1),           // mtsah  $5, 1  -> sa = ((5 ^ 1) & 7) * 2 = 8 bytes
            r_ins(0x00, 0, 0, 8, 0, 0x28),     // mfsa   $8     -> 8
            r_ins(0x1C, 3, 4, 9, 0x1B, 0x28),  // qfsrv  $9, $3, $4
            i_ins(0x01, 5, 0x19, 2),           // mtsah  $5, 2  -> sa = ((5 ^ 2) & 7) * 2 = 14 bytes
            r_ins(0x1C, 3, 4, 10, 0x1B, 0x28), // qfsrv $10, $3, $4
            // Tight 4-insn self-loop tested at odd cycle limits (never overshoot):
            i_ins(0x09, 0, 11, 50), // addiu  $11, $0, 50
            // loop @ +0x40:
            i_ins(0x09, 12, 12, 3),  // addiu  $12, $12, 3
            i_ins(0x09, 11, 11, -1), // addiu $11, $11, -1
            i_ins(0x05, 11, 0, -3),  // bne    $11, $0, -3
            0,                       // nop
            0x1000_FFFF,             // beq    $0, $0, -1
            0,                       // nop
        ];
        // Test mid-loop exact cycle limits across all mod-4 remainders.
        for lim in [41u64, 42, 43, 44, 75, 260] {
            run_lockstep(&program, 0x0010_0000, lim);
        }
    }

    struct Vu0TestBus {
        ram: Vec<u8>,
        scratchpad: Vec<u8>,
        vf: [[u32; 4]; 32],
        vi: [u16; 16],
        clip: u32,
        acc: [u32; 4],
        q: u32,
        i: u32,
        mac: u16,
        status: u16,
        helper_calls: usize,
    }

    impl Vu0TestBus {
        fn new() -> Self {
            let mut vf = [[0u32; 4]; 32];
            vf[0] = [0, 0, 0, f32::to_bits(1.0)];
            Self {
                ram: vec![0u8; RAM_LEN],
                scratchpad: vec![0u8; SCRATCHPAD_LEN as usize],
                vf,
                vi: [0; 16],
                clip: 0,
                acc: [0; 4],
                q: f32::to_bits(1.0),
                i: 0,
                mac: 0,
                status: 0,
                helper_calls: 0,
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

    impl Device for Vu0TestBus {
        fn read8(&mut self, _: u32, _: Cycle) -> (u8, Cost) {
            (0, 0)
        }
        fn read16(&mut self, _: u32, _: Cycle) -> (u16, Cost) {
            (0, 0)
        }
        fn read32(&mut self, _: u32, _: Cycle) -> (u32, Cost) {
            (0, 0)
        }
        fn read64(&mut self, _: u32, _: Cycle) -> (u64, Cost) {
            (0, 0)
        }
        fn read128(&mut self, _: u32, _: Cycle) -> (u128, Cost) {
            (0, 0)
        }
        fn write8(&mut self, _: u32, _: u8, _: Cycle) -> Cost {
            0
        }
        fn write16(&mut self, _: u32, _: u16, _: Cycle) -> Cost {
            0
        }
        fn write32(&mut self, _: u32, _: u32, _: Cycle) -> Cost {
            0
        }
        fn write64(&mut self, _: u32, _: u64, _: Cycle) -> Cost {
            0
        }
        fn write128(&mut self, _: u32, _: u128, _: Cycle) -> Cost {
            0
        }
    }

    impl EeBus for Vu0TestBus {
        fn scratchpad(&mut self, _: Cycle) -> &mut [u8] {
            &mut self.scratchpad
        }
        fn exec_cop2(&mut self, _word: u32, _rt: [u32; 4], _now: Cycle) -> Cop2Outcome {
            self.helper_calls += 1;
            Cop2Outcome::Completed
        }
        fn lqc2(&mut self, ft: u8, value: [u32; 4], _: Cycle) {
            if ft != 0 {
                self.vf[usize::from(ft) & 31] = value;
            }
        }
        fn sqc2(&mut self, ft: u8, _: Cycle) -> [u32; 4] {
            self.vf[usize::from(ft) & 31]
        }
        fn fast_ram(&self) -> Option<&[u8]> {
            Some(&self.ram)
        }
        fn fast_ram_mut(&mut self) -> Option<&mut [u8]> {
            Some(&mut self.ram)
        }
        fn vu0_regs_mut(&mut self) -> Option<ps2_types::bus::Vu0Regs<'_>> {
            Some(ps2_types::bus::Vu0Regs {
                vf: &mut self.vf,
                vi: &mut self.vi,
                acc: &mut self.acc,
                q: &mut self.q,
                i: &mut self.i,
                mac: &mut self.mac,
                status: &mut self.status,
                clip: &mut self.clip,
            })
        }
        fn vu0_busy(&self) -> u8 {
            0
        }
    }

    const fn cop2_s1(dest: u32, ft: u32, fs: u32, fd: u32, func: u32) -> u32 {
        (0x12 << 26) | ((0x10 | (dest & 0xF)) << 21) | (ft << 16) | (fs << 11) | (fd << 6) | func
    }

    const fn cop2_s2(dest: u32, ft: u32, fs: u32, op2: u32) -> u32 {
        let fd = (op2 >> 2) & 0x1F;
        let func = 0x3C | (op2 & 3);
        (0x12 << 26) | ((0x10 | (dest & 0xF)) << 21) | (ft << 16) | (fs << 11) | (fd << 6) | func
    }

    #[test]
    fn a64_jit_inline_neon_cop2_vmax_vmin_vitof_ftoi_vwaitq_and_mac_status_lut() {
        let mut bus = Vu0TestBus::new();
        // vf1 / vf2: denormal, -0 vs +0 tie (must pick fs!), signed comparison, PS2 exp=0xFF.
        bus.vf[1] = [0x8000_0001, 0x0000_0001, f32::to_bits(-5.0), 0x7FFF_FFFF];
        bus.vf[2] = [0x0000_0000, 0x8000_0000, f32::to_bits(2.0), 0xFFFF_FFFF];
        bus.vf[3] = [0, 16, (-4096i32) as u32, i32::MAX as u32];
        bus.vf[4] = [f32::to_bits(1.0), f32::to_bits(-2.0), f32::to_bits(1.5), 0x8000_0000];
        bus.vf[5] = [f32::to_bits(-1.0), f32::to_bits(1.0), f32::to_bits(1.5), 0x8000_0000];
        bus.vf[13] = [0x0000_0001, f32::to_bits(1.5), f32::to_bits(-2.25), f32::to_bits(0.5)];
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
            0,                             // nop
        ];
        bus.write_words(0x0010_0000, &program);

        let mut ee = Ee::new();
        ee.pc = 0x0010_0000;
        ee.next_pc = 0x0010_0004;
        ee.cop0.status |= status::CU2;

        let mut jit = EeJit::new().expect("AArch64 EeJit initializes");
        let _ = jit.run_slice(&mut ee, 40, u32::MAX, u32::MAX, &mut bus, |_, _| 40);

        assert_eq!(bus.helper_calls, 1, "only overflowing VFTOI4 should invoke jit_cop2_helper");
        assert_eq!(bus.vf[6], [0x8000_0000, 0x0000_0000, f32::to_bits(2.0), 0x7FFF_FFFF]);
        assert_eq!(bus.vf[7], [0x8000_0000, 0x0000_0000, f32::to_bits(-5.0), 0xFFFF_FFFF]);
        assert_eq!(bus.vf[8], [0, f32::to_bits(16.0), f32::to_bits(-4096.0), 0x4EFF_FFFF]);
        assert_eq!(bus.vf[9], [0, f32::to_bits(1.0), f32::to_bits(-256.0), 0x4CFF_FFFF]);
        assert_eq!(bus.vf[10], [0, f32::to_bits(1.0 / 256.0), f32::to_bits(-1.0), 0x48FF_FFFF]);
        assert_eq!(bus.vf[11], [0, f32::to_bits(1.0 / 2048.0), f32::to_bits(-0.125), 0x477F_FFFF]);
        assert_eq!(bus.vf[15], [0, 1, (-2i32) as u32, 0]);
        assert_eq!(bus.vf[16], [0, 24, (-36i32) as u32, 8]);
        assert_eq!(bus.vf[17], [0, 6144, (-9216i32) as u32, 2048]);
        assert_eq!(bus.vf[18], [0, 49152, (-73728i32) as u32, 16384]);
        assert_eq!(bus.vf[12], [0x0000_0000, f32::to_bits(-1.0), f32::to_bits(3.0), 0x8000_0000]);
        assert_eq!(bus.mac, 0x0059);
        assert_eq!(bus.status, 0x00C3);
    }

    #[test]
    fn a64_jit_inline_neon_cop2_fmac_opmula_opmsub_vmr32_qmfc2_cfc2_ctc2() {
        let mut bus = Vu0TestBus::new();
        // Cross product: (1, 2, 3) x (4, 5, 6) = (-3, 6, -3) via VOPMULA + VOPMSUB!
        bus.vf[1] = [f32::to_bits(1.0), f32::to_bits(2.0), f32::to_bits(3.0), f32::to_bits(4.0)];
        bus.vf[2] = [f32::to_bits(4.0), f32::to_bits(5.0), f32::to_bits(6.0), f32::to_bits(7.0)];
        bus.vf[3] =
            [f32::to_bits(10.0), f32::to_bits(20.0), f32::to_bits(30.0), f32::to_bits(40.0)];
        bus.status = 0x0003; // cur Z|S read-only

        let program = [
            cop2_s2(0x0E, 2, 1, 0x2E),       // VOPMULA.xyz ACC, vf1, vf2
            cop2_s1(0x0E, 1, 2, 4, 0x2E),    // VOPMSUB.xyz vf4, vf2, vf1 -> (-3, 6, -3, 0)
            cop2_s2(0x0F, 5, 1, 0x31),       // VMR32.xyzw vf5, vf1 -> (2, 3, 4, 1)
            cop2_s2(0x05, 6, 4, 0x1D),       // VABS.yw vf6, vf4 (non-contiguous mask 0x05!)
            cop2_s2(0x0F, 2, 1, 0x18),       // VMULA.xyzw ACC, vf1, vf2x -> (4, 8, 12, 16)
            cop2_s1(0x0A, 1, 3, 7, 0x09),    // VMADDy.xz vf7, vf3, vf1y (non-contiguous mask 0x0A!)
            r_ins(0x12, 0x01, 8, 4, 0, 0),   // QMFC2 $8, vf4
            r_ins(0x12, 0x05, 8, 9, 0, 0),   // QMTC2 $8, vf9
            i_ins(0x0D, 0, 10, 0x0FFF),      // ori   $10, $0, 0x0FFF
            r_ins(0x12, 0x06, 10, 16, 0, 0), // CTC2  $10, Status (writes sticky 0x0FC0 only)
            r_ins(0x12, 0x02, 11, 16, 0, 0), // CFC2  $11, Status
            r_ins(0x12, 0x02, 12, 17, 0, 0), // CFC2  $12, MAC
            0x1000_FFFF,                     // beq $0, $0, -1
            0,                               // nop
        ];
        bus.write_words(0x0010_0000, &program);

        let mut ee = Ee::new();
        ee.pc = 0x0010_0000;
        ee.next_pc = 0x0010_0004;
        ee.cop0.status |= status::CU2;
        ee.gpr[11].hi = 0xDEAD_BEEF_CAFE_BABE;

        let mut jit = EeJit::new().expect("AArch64 EeJit initializes");
        let _ = jit.run_slice(&mut ee, 50, u32::MAX, u32::MAX, &mut bus, |_, _| 50);

        assert_eq!(bus.helper_calls, 0, "all COP2 ops must run purely inline in NEON");
        assert_eq!(bus.vf[4], [f32::to_bits(-3.0), f32::to_bits(6.0), f32::to_bits(-3.0), 0]);
        assert_eq!(bus.vf[9], bus.vf[4]);
        assert_eq!(
            bus.vf[5],
            [f32::to_bits(2.0), f32::to_bits(3.0), f32::to_bits(4.0), f32::to_bits(1.0)]
        );
        // VABS.yw (dest = 0x05 = y, w): vf6.y = |6.0| = 6.0, vf6.w = |0.0| = 0.0, x/z untouched (0)
        assert_eq!(bus.vf[6], [0, f32::to_bits(6.0), 0, 0]);
        // VMADDy.xz (dest = 0x0A = x, z): ACC=(4,8,12,16), vf3*2=(20,40,60,80) -> x=24, z=72, y/w=0
        assert_eq!(bus.vf[7], [f32::to_bits(24.0), 0, f32::to_bits(72.0), 0]);
        // CFC2 Status must preserve upper 64 bits of $11 and keep read-only low 6 bits (0 after VMADDy)
        assert_eq!(ee.gpr[11].hi, 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(ee.gpr[11].lo, 0x0FC0);
        assert_eq!(ee.gpr[12].lo, 0);
    }

    #[test]
    fn a64_jit_compiles_page_straddling_branch_and_invalidates_on_delay_slot_smc() {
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

        let mut jit = EeJit::new().expect("AArch64 EeJit initializes");
        jit.run_slice(&mut ee_jit, 500, u32::MAX, u32::MAX, &mut bus_jit, |_, _| 500);
        while ee_int.at < ee_jit.at {
            ee_int.step(&mut bus_int);
        }

        assert_eq!(ee_jit.gpr[1].lo_u64(), 0);
        assert_eq!(ee_jit.gpr[2].lo_u64(), 150);
        assert_eq!(jit.stats().interp_steps, 0);

        let smc_prog = [
            0x3C08_8010, // lui   $8, 0x8010
            0x3508_1000, // ori   $8, $8, 0x1000
            0x3C09_2442, // lui   $9, 0x2442
            0x3529_0007, // ori   $9, $9, 0x0007
            0xAD09_0000, // sw    $9, 0($8)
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
        assert_eq!(ee_jit.gpr[2].lo_u64(), 70);
    }

    #[test]
    fn a64_jit_inline_cop1_div_sqrt_rsqrt_and_fused_unaligned_pairs_match_interpreter() {
        let cop1_s = |ft: u32, fs: u32, fd: u32, funct: u32| -> u32 {
            (0x11u32 << 26) | (0x10u32 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
        };
        let mem = |opc: u32, rs: u32, rt: u32, imm: i16| -> u32 {
            (opc << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
        };
        // Test SQRT.S with distinct fs != ft (PS2 R5900 reads ft!), DIV.S (including
        // exact RNE midpoints and edge cases), RSQRT.S, and fused LWL+LWR/LWR+LWL/
        // LDL+LDR/SWL+SWR/SDL+SDR across alignments 0..7 and page boundary 0x1000.
        let prog = [
            // COP1 DIV.S / SQRT.S / RSQRT.S
            cop1_s(2, 1, 10, 0x04), // sqrt.s f10, f2 (fs=1 != ft=2!)
            cop1_s(3, 1, 11, 0x03), // div.s  f11, f1, f3 (normal)
            cop1_s(4, 1, 12, 0x03), // div.s  f12, f1, f4 (midpoint tie)
            cop1_s(5, 1, 13, 0x04), // sqrt.s f13, f5 (negative -> invalid flag)
            cop1_s(2, 1, 14, 0x16), // rsqrt.s f14, f1, f2 (normal)
            cop1_s(6, 7, 15, 0x16), // rsqrt.s f15, f7, f6 (overflow edge)
            // Fused unaligned store + load pairs across offsets 1, 2, 3, and 4 KiB crossing
            mem(0x2A, 4, 5, 4),  // swl $5, 4($4) -> low addr = $4 + 1
            mem(0x2E, 4, 5, 1),  // swr $5, 1($4)
            mem(0x22, 4, 6, 4),  // lwl $6, 4($4)
            mem(0x26, 4, 6, 1),  // lwr $6, 1($4)
            mem(0x26, 4, 7, 1),  // lwr $7, 1($4) (reversed order)
            mem(0x22, 4, 7, 4),  // lwl $7, 4($4)
            mem(0x2C, 4, 8, 12), // sdl $8, 12($4) -> low addr = $4 + 5
            mem(0x2D, 4, 8, 5),  // sdr $8, 5($4)
            mem(0x1A, 4, 9, 12), // ldl $9, 12($4)
            mem(0x1B, 4, 9, 5),  // ldr $9, 5($4)
            // Page-crossing pair at 0x0011_0FFE (falls back cleanly to interpreter)
            mem(0x2A, 10, 5, 1),   // swl $5, 1($10) -> low = 0x0011_0FFE
            mem(0x2E, 10, 5, -2),  // swr $5, -2($10)
            mem(0x22, 10, 11, 1),  // lwl $11, 1($10)
            mem(0x26, 10, 11, -2), // lwr $11, -2($10)
            0x1000_FFFF,           // beq $0, $0, -1
            0x0000_0000,           // nop
        ];
        let mut bus_jit = TestBus::new();
        let mut bus_int = TestBus::new();
        bus_jit.write_words(0x0010_0000, &prog);
        bus_int.write_words(0x0010_0000, &prog);

        let mut ee_jit = Ee::new();
        ee_jit.pc = 0x8010_0000;
        ee_jit.next_pc = 0x8010_0004;
        ee_jit.cop1.fpr[1] = f32::to_bits(3.0);
        ee_jit.cop1.fpr[2] = f32::to_bits(9.0);
        ee_jit.cop1.fpr[3] = f32::to_bits(7.0);
        ee_jit.cop1.fpr[4] = f32::to_bits(2.0);
        ee_jit.cop1.fpr[5] = f32::to_bits(-4.0);
        ee_jit.cop1.fpr[6] = 0x0080_0000; // 2^-126
        ee_jit.cop1.fpr[7] = 0x7F00_0000; // large finite -> overflow on rsqrt
        ee_jit.gpr[4] = Reg128::from_u64(0x8011_0000);
        ee_jit.gpr[5] = Reg128::from_u64(0xFFFF_FFFF_89AB_CDEF);
        ee_jit.gpr[8] = Reg128::from_u64(0x0123_4567_89AB_CDEF);
        ee_jit.gpr[10] = Reg128::from_u64(0x8011_1000);
        let mut ee_int = ee_jit.clone();

        let mut jit = EeJit::new().expect("AArch64 EeJit initializes");
        jit.run_slice(&mut ee_jit, 60, u32::MAX, u32::MAX, &mut bus_jit, |_, _| 60);
        while ee_int.at < ee_jit.at {
            ee_int.step(&mut bus_int);
        }

        for r in [10, 11, 12, 13, 14, 15] {
            assert_eq!(ee_jit.cop1.fpr[r], ee_int.cop1.fpr[r], "fpr[{r}] mismatch");
        }
        assert_eq!(ee_jit.cop1.fcr31, ee_int.cop1.fcr31, "fcr31 mismatch");
        for r in [6, 7, 9, 11] {
            assert_eq!(ee_jit.gpr[r], ee_int.gpr[r], "gpr[{r}] mismatch");
        }
        assert_eq!(bus_jit.ram[0x11_0000..0x11_1010], bus_int.ram[0x11_0000..0x11_1010]);
    }

    #[test]
    fn a64_jit_inline_cop2_vclip_cfc2_vi_countdown_and_poll_loop() {
        let mut bus = Vu0TestBus::new();
        bus.vi[3] = 0xBEEF;
        bus.clip = 0x0012_3456;
        // vf1 = [+5.0, -3.0, +0.0 (denormal), 1.0], vf2 = [0, 0, 0, -2.0]
        // |x|=5 > 2 (+x -> bit 0), |y|=3 > 2 (-y -> bit 3), z is denormal -> 0
        // clip_bits = 0b001001 = 0x09; shifted clip = ((0x123456 << 6) | 0x09) & 0xFFFFFF = 0x8D1589
        bus.vf[1] = [f32::to_bits(5.0), f32::to_bits(-3.0), 0x0000_0001, f32::to_bits(1.0)];
        bus.vf[2] = [0, 0, 0, f32::to_bits(-2.0)];

        let cfc2 = |rt: u32, rd: u32| (0x12 << 26) | (0x02 << 21) | (rt << 16) | (rd << 11);
        let vclip = cop2_s2(0, 2, 1, 0x1F);
        let prog = [
            cfc2(4, 0),  // $4 = vi00 (0)
            cfc2(5, 3),  // $5 = vi03 (0xBEEF)
            vclip,       // VCLIP vf1, vf2.w
            cfc2(6, 18), // $6 = CLIP (0x8D1589)
            // Countdown self-loop: 500 iterations of `addiu $7, $7, 4; addiu $8, $8, -1; bgtz $8, -3; nop`
            0x24E7_0004, // addiu $7, $7, 4
            0x2508_FFFF, // addiu $8, $8, -1
            0x1D00_FFFD, // bgtz $8, -3
            0x0000_0000, // nop
            // Idempotent RAM poll loop: `lui $9, 0x0011; lw $10, 0($9); beq $10, $0, -3; nop`
            0x3C09_0011, // lui $9, 0x0011
            0x8D2A_0000, // lw $10, 0($9)
            0x1140_FFFD, // beq $10, $0, -3
            0x0000_0000, // nop
        ];
        bus.write_words(0x0010_0000, &prog);

        let mut ee = Ee::new();
        ee.cop0.status |= status::CU2;
        ee.pc = 0x8010_0000;
        ee.next_pc = 0x8010_0004;
        ee.gpr[7] = Reg128::from_u64(0x100);
        ee.gpr[8] = Reg128::from_u64(500);

        let mut jit = EeJit::new().expect("AArch64 EeJit initializes");
        // Run to cycle 10_000 with soft limit 9_000 so poll loop fast-forwards cleanly.
        jit.run_slice(&mut ee, 10_000, u32::MAX, u32::MAX, &mut bus, |_, _| 9_000);

        assert_eq!(bus.helper_calls, 0, "CFC2 vi/clip and VCLIP must execute inline");
        assert_eq!(ee.gpr[4].lo, 0);
        assert_eq!(ee.gpr[5].lo, 0xBEEF);
        assert_eq!(bus.clip, 0x008D_1589);
        assert_eq!(ee.gpr[6].lo, 0x008D_1589);
        assert_eq!(ee.gpr[7].lo, 0x100 + 500 * 4);
        assert_eq!(ee.gpr[8].lo, 0);
        assert!(ee.at >= 9_000, "poll loop must fast-forward past limit, got {}", ee.at);
    }

    #[test]
    fn a64_ee_fast_math_cop1_cop2_dead_flags_and_cycle_costs() {
        let mut bus = Vu0TestBus::new();
        bus.vf[1] = [f32::to_bits(1.5), f32::to_bits(-2.0), f32::to_bits(0.0), f32::to_bits(4.0)];
        bus.vf[2] = [f32::to_bits(0.5), f32::to_bits(2.0), f32::to_bits(3.0), f32::to_bits(-1.0)];

        let cop1 = |ft: u32, fs: u32, fd: u32, funct: u32| {
            (0x11 << 26) | (0x10 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
        };
        let prog = [
            cop1(2, 1, 3, 0x00),         // add.s $f3, $f1, $f2
            cop1(2, 1, 4, 0x02),         // mul.s $f4, $f1, $f2
            cop1(4, 3, 0, 0x18),         // adda.s $f3, $f4
            cop1(2, 1, 5, 0x1C),         // madd.s $f5, $f1, $f2
            cop2_s1(0xF, 2, 1, 3, 0x28), // VADD vf3, vf1, vf2 (dead flags!)
            cop2_s1(0xF, 2, 3, 4, 0x2A), // VMUL vf4, vf3, vf2 (live flags!)
            0x1000_FFFF,                 // beq $0, $0, -1
            0x0000_0000,                 // nop
        ];
        bus.write_words(0x0010_0000, &prog);

        let run_case = |fast_math: bool| {
            let mut b = Vu0TestBus::new();
            b.ram = bus.ram.clone();
            b.vf = bus.vf;
            let mut ee = Ee::new();
            ee.cop0.status |= status::CU1 | status::CU2;
            ee.pc = 0x8010_0000;
            ee.next_pc = 0x8010_0004;
            ee.cop1.fpr[1] = f32::to_bits(2.5);
            ee.cop1.fpr[2] = f32::to_bits(-1.25);
            let mut jit = EeJit::new().expect("AArch64 EeJit initializes");
            jit.set_fast_math(fast_math);
            assert_eq!(jit.fast_math(), fast_math);
            jit.run_slice(&mut ee, 20, u32::MAX, u32::MAX, &mut b, |_, _| 20);
            (ee, b)
        };

        let (ee_exact, b_exact) = run_case(false);
        let (ee_fast, b_fast) = run_case(true);
        assert_eq!(b_fast.helper_calls, 0);
        assert_eq!(ee_fast.at, ee_exact.at, "fast_math must preserve exact cycle count");
        for r in [3, 4, 5] {
            assert_eq!(ee_fast.cop1.fpr[r], ee_exact.cop1.fpr[r], "fpr[{r}]");
        }
        assert_eq!(b_fast.vf[3], b_exact.vf[3]);
        assert_eq!(b_fast.vf[4], b_exact.vf[4]);
        assert_eq!(b_fast.mac, b_exact.mac);
    }
}
