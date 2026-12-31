//! A device on a bus: reads and writes of 8 to 128 bits, each with its cost.
//!
//! Every part that answers on the Emotion Engine's bus is a [`Device`], given
//! offsets from the start of its own region ([`crate::map`]). The bus itself is
//! one too, with whole physical addresses, and the EE uses it through
//! [`EeBus`]. The I/O processor's bus has the same shape, with its own map, and
//! time is always counted in EE cycles on both.
//!
//! Each access says when it happens (`now`). A device that runs late
//! ([`crate::sched::Timed`]) first catches up to `now` if what is read or
//! written could depend on it, and only then answers: that is how a part can
//! be left alone until somebody looks.

use crate::Cycle;
use crate::cop2::Cop2Outcome;

/// What an access costs, in EE cycles, on top of the instruction that made it.
///
/// Not known for most of the console: ps2tek gives a cache miss as at least
/// four bus cycles and a main RAM access as about 40 EE cycles ("EE COP0
/// Caches"), and nothing for the I/O registers. Each device's page in
/// `docs/hw/` says which costs it uses and what they rest on; a timing test
/// program run on a console would settle the rest.
pub type Cost = u32;

/// Borrowed VU0 register pointers (`vf`, `acc`, `q`, `i`, `mac_flags`,
/// `status_flags`) exposed to `ps2-ee-jit` when VU0 is completely idle so COP2
/// macro ops execute inline via SSE2 with exact MAC/Status flag updates.
pub type Vu0FastPtrs<'a> =
    (&'a mut [[u32; 4]; 32], &'a mut [u32; 4], &'a mut u32, &'a mut u32, &'a mut u16, &'a mut u16);

/// VU0's registers, for compiled EE code. What it may do with them follows from
/// [`EeBus::vu0_busy`].
pub struct Vu0Regs<'a> {
    /// `vf00` to `vf31`.
    pub vf: &'a mut [[u32; 4]; 32],
    /// `vi00` to `vi15`.
    pub vi: &'a mut [u16; 16],
    /// The accumulator.
    pub acc: &'a mut [u32; 4],
    /// `Q`.
    pub q: &'a mut u32,
    /// `I`.
    pub i: &'a mut u32,
    /// The MAC flags.
    pub mac: &'a mut u16,
    /// The status flags.
    pub status: &'a mut u16,
    /// The clip flags.
    pub clip: &'a mut u32,
}

/// In [`EeBus::vu0_busy`]: a microprogram runs.
pub const VU0_RUNS: u8 = 1;
/// In [`EeBus::vu0_busy`]: a division runs, which will set `Q` and the status flags `I`,
/// `D`, `IS` and `DS`.
pub const VU0_DIVIDES: u8 = 2;
/// In [`EeBus::vu0_busy`]: MAC, status or clip flags of a microprogram that has ended are
/// on their way.
pub const VU0_FLAGS_DUE: u8 = 4;
/// Internal EE JIT busy bit: a direct EE->VU0 microprogram call left deferred
/// FMAC/MAC/CLIP pipeline state inside `VuJitContext` (not yet drained into
/// `Vu::fmac`). Never returned by [`EeBus::vu0_busy`].
pub const VU0_DIRECT_PENDING: u8 = 8;

/// Per-entry metadata for the direct zero-Rust EE JIT -> VU0 JIT bridge (one
/// 32-byte slot per 8-byte VU0 microprogram PC in `0..512`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Vu0DirectSlot {
    /// Compiled native VU0 block entry pointer, or null if not direct-eligible.
    pub code: *const u8,
    /// VF register bitmask touched in the E-bit delay slot when `early != 0`.
    pub delay_uses: u32,
    /// Conservative VF register bitmask read in the first 3 cycles of the block.
    pub entry_reads: u32,
    /// Conservative VF register bitmask written in the last 3 cycles of the block.
    pub exit_writes: u32,
    /// Total execution cycles of the single-block microprogram (`1..=255`).
    pub cycles: u8,
    /// `1` if the E-bit pair has `M`-bit (early interlock release for `QMTC2.I`).
    pub early: u8,
    /// `REL_USES_*` resource bitmask (`I`, `Q`, `CLIP`; never `FS` or `XITOP`).
    pub flags: u8,
    /// Alignment padding to 32 bytes.
    pub _pad: [u8; 9],
}

impl Vu0DirectSlot {
    /// Empty / ineligible slot sentinel.
    pub const EMPTY: Self = Self {
        code: core::ptr::null(),
        delay_uses: 0,
        entry_reads: u32::MAX,
        exit_writes: 0,
        cycles: 0,
        early: 0,
        flags: 0,
        _pad: [0; 9],
    };
}

/// Request/response packet exchanged between the EE JIT and the VU0 JIT's
/// direct-bridge trampoline without crossing back into Rust.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Vu0DirectReq {
    /// EE cycle at which the deferred `VCALLMS` was issued.
    pub call_at: u64,
    /// EE cycle of the waiting COP2 instruction.
    pub now: u64,
    /// Current EE JIT slice end (`ctx.end`).
    pub end: u64,
    /// Output: interlock stall cycles to add to EE's cycle counter.
    pub stall_delta: u64,
    /// Byte address of the deferred `VCALLMS` target (`0x000..=0xFF8`).
    pub call_addr: u32,
    /// `1` for `QMTC2.I` (eligible for `M`-bit early release), `0` otherwise.
    pub is_qmtc2_i: u8,
    /// Target `vf` register index for `QMTC2.I` delay-slot hazard check.
    pub rd: u8,
    /// Output: new `JitContext::vu0_busy` value (`0` or `VU0_FLAGS_DUE | VU0_DIRECT_PENDING`).
    pub out_vu0_busy: u8,
    /// Input: `1` to run deferred `VCALLMS`, `0` to flush expired deferred FMAC state only.
    pub call_due: u8,
}

/// Raw handles returned by [`EeBus::vu0_direct_bridge`] so the EE JIT can
/// dispatch compiled single-block VU0 microprograms directly in assembly.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Vu0DirectBridge {
    /// Pointer to `VuJitContext` (passed as arg 0 to `trampoline`).
    pub vu_ctx: *mut (),
    /// Compiled direct-bridge trampoline (`extern "C" fn(*mut (), *mut Vu0DirectReq) -> u32`).
    pub trampoline: *const u8,
}

/// A part that answers reads and writes at offsets in its region.
///
/// An access is aligned to its size: the EE raises an address error for one
/// that is not (MIPS IV manual, "Address Error Exception"), so a device never
/// sees it. An offset that the device does not have is the device's to answer,
/// and it logs it.
pub trait Device {
    /// Reads a byte.
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost);
    /// Reads a halfword.
    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost);
    /// Reads a word.
    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost);
    /// Reads a doubleword.
    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost);
    /// Reads a quadword.
    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost);
    /// Writes a byte.
    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost;
    /// Writes a halfword.
    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost;
    /// Writes a word.
    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost;
    /// Writes a doubleword.
    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost;
    /// Writes a quadword.
    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost;
}

/// The Emotion Engine's bus as its processor sees it: a [`Device`] over the
/// whole physical address space, and the scratchpad.
///
/// The scratchpad has no physical address ([`crate::map::SCRATCHPAD_VIRTUAL`]),
/// and the DMAC reaches it too, so the bus owns it.
pub trait EeBus: Device {
    /// The scratchpad's bytes, with every DMA transfer that could change them
    /// done up to `now`.
    fn scratchpad(&mut self, now: Cycle) -> &mut [u8];

    /// Whether an access at `now` within the scratchpad's quadword at `offset` does the
    /// same before DMA is caught up as after. It can then use the scratchpad as it is.
    #[inline]
    fn scratchpad_dma_can_wait(&self, _offset: u32, _now: Cycle) -> bool {
        false
    }

    /// The scratchpad's bytes as they are, with DMA not caught up.
    #[inline]
    fn scratchpad_as_is(&mut self) -> &mut [u8] {
        self.scratchpad(0)
    }

    /// Executes one EE COP2 instruction (`opcode == 0x12`) against VU0 in
    /// macro mode. Standalone bus implementations without VU0 default to a
    /// no-op completion.
    fn exec_cop2(&mut self, _word: u32, _rt_value: [u32; 4], _now: Cycle) -> Cop2Outcome {
        Cop2Outcome::Completed
    }

    /// Writes a 128-bit quadword loaded by `LQC2` into VU0 `vf[ft]`.
    fn lqc2(&mut self, _ft: u8, _value: [u32; 4], _now: Cycle) {}

    /// Reads a 128-bit quadword from VU0 `vf[ft]` for `SQC2`.
    fn sqc2(&mut self, _ft: u8, _now: Cycle) -> [u32; 4] {
        [0; 4]
    }

    /// Direct read-only slice of EE main RAM (`0000_0000h..01FF_FFFFh`) when no
    /// DMA channel is runnable and main RAM access cost is zero. Returning
    /// `None` falls back to [`Device`] reads.
    #[inline]
    fn fast_ram(&self) -> Option<&[u8]> {
        None
    }

    /// Direct writable slice of EE main RAM (`0000_0000h..01FF_FFFFh`) when no
    /// DMA channel is runnable and main RAM access cost is zero. Returning
    /// `None` falls back to [`Device`] writes.
    #[inline]
    fn fast_ram_mut(&mut self) -> Option<&mut [u8]> {
        None
    }

    /// Direct writable slice of the 16 KiB EE scratchpad when no scratchpad
    /// DMA channel is runnable, avoiding unnecessary DMAC catch-up on JIT entry.
    #[inline]
    fn fast_scratchpad_mut(&mut self) -> Option<&mut [u8]> {
        None
    }

    /// Fast O(1) check for whether any physical RAM page has been dirtied since
    /// the last [`Self::take_dirty_ram_pages`] call.
    #[inline(always)]
    fn has_dirty_ram_pages(&self) -> bool {
        false
    }

    /// Two-word 128-bit summary mask where bit `w` is set iff word `w` of the
    /// 128-word dirty page bitmap has at least one dirty page.
    #[inline(always)]
    fn dirty_ram_summary(&self) -> [u64; 2] {
        [u64::MAX; 2]
    }

    /// Clears all dirty RAM page tracking bits without copying the full bitmap.
    #[inline]
    fn clear_dirty_ram_pages(&mut self) {}

    /// Copies and clears the 4 KiB physical RAM page dirty bitmap accumulated
    /// by DMA or bus writes since the last check. Returns `true` if any bit
    /// was set and written into `out`.
    #[inline]
    fn take_dirty_ram_pages(&mut self, _out: &mut [u64; 128]) -> bool {
        false
    }

    /// Advances VU0 while an EE COP2 instruction is stalled on VU0 micro-mode
    /// interlock (`QMFC2.I`, `CFC2.I`, `VCALLMS`, `VWAITQ`, etc.) up to `limit`,
    /// stopping at the exact cycle VU0 becomes ready and returning that cycle.
    #[inline]
    fn cop2_stall_advance(&mut self, now: Cycle, _limit: Cycle) -> Cycle {
        now
    }

    /// Executes a COP2 instruction with an upper cycle `limit` for resolving
    /// VU0 micro-mode interlocks in a single catch-up pass. Returns
    /// `(outcome, resolved_cycle)` where `resolved_cycle >= now`.
    #[inline]
    fn exec_cop2_with_limit(
        &mut self,
        word: u32,
        rt_value: [u32; 4],
        now: Cycle,
        limit: Cycle,
    ) -> (Cop2Outcome, Cycle) {
        let mut cur_now = now;
        let mut outcome = self.exec_cop2(word, rt_value, cur_now);
        if matches!(outcome, Cop2Outcome::Stalled) && limit > cur_now {
            let next_now = self.cop2_stall_advance(cur_now, limit);
            if next_now > cur_now {
                cur_now = next_now;
                if cur_now < limit {
                    outcome = self.exec_cop2(word, rt_value, cur_now);
                }
            }
        }
        (outcome, cur_now)
    }

    /// Starts a deferred `VCALLMS` at `(call_addr, call_at)` and immediately
    /// executes the following COP2 instruction up to `limit`, avoiding
    /// unnecessary deadline shortening when VU0 finishes within `limit`.
    #[inline]
    fn vu0_start_and_exec_cop2(
        &mut self,
        call_addr: u16,
        call_at: Cycle,
        word: u32,
        rt_value: [u32; 4],
        now: Cycle,
        limit: Cycle,
    ) -> (Cop2Outcome, Cycle) {
        let _ = self.vu0_call(call_addr, call_at);
        self.exec_cop2_with_limit(word, rt_value, now, limit)
    }

    /// Fast-path 32-bit read for free-running side-effect-free EE I/O registers
    /// (such as ungated, non-IRQ `T0_COUNT..T3_COUNT` polling loops). Returns
    /// `(value, next_tick_ee_cycle)` where `next_tick_ee_cycle` is the earliest
    /// EE cycle at which the register can change (`<= now` if unknown). Returning
    /// `None` falls back to [`Device::read32`].
    #[inline]
    fn fast_read32_io(&mut self, _phys: u32, _now: Cycle) -> Option<(u32, Cycle)> {
        None
    }

    /// Direct writable access to VU0's `(vf, acc, q, i)` registers when VU0 is
    /// completely idle (not running micro-mode and no pipelines active).
    #[inline]
    fn fast_vu0_ptrs_mut(&mut self) -> Option<Vu0FastPtrs<'_>> {
        None
    }

    /// VU0's registers. They stay where they are while the bus exists, and each at the same
    /// distance from `vf` in every bus.
    #[inline]
    fn vu0_regs_mut(&mut self) -> Option<Vu0Regs<'_>> {
        None
    }

    /// What VU0 still does, of [`VU0_RUNS`], [`VU0_DIVIDES`] and [`VU0_FLAGS_DUE`], at the
    /// cycle that it was last brought up to.
    #[inline]
    fn vu0_busy(&self) -> u8 {
        VU0_RUNS
    }

    /// Executes `VCALLMS` at byte address `addr` when nothing has to end first, and
    /// otherwise does nothing and returns `false`.
    #[inline]
    fn vu0_call(&mut self, _addr: u16, _now: Cycle) -> bool {
        false
    }

    /// Commits a deferred inline VU0 `VDIV`/`VSQRT`/`VRSQRT` into `vu0.fdiv` at
    /// `start_at` when compiled code exits or invokes a bus helper before `VWAITQ`.
    #[inline]
    fn vu0_start_fdiv(&mut self, _start_at: Cycle, _latency: u8, _q: u32) {}

    /// Brings VU0 up to `now` for a `QMTC2.I`, and says whether that can go on without a wait
    /// because no microprogram runs any more. Compiled code then writes the register.
    #[inline]
    fn vu0_has_ended(&mut self, _now: Cycle) -> bool {
        false
    }

    /// The most cycles from [`Self::vu0_call`] to the machine's next deadline. With 0 compiled
    /// code puts no call off.
    #[inline]
    fn vu0_slice(&self) -> Cycle {
        0
    }

    /// Returns direct-call handles allowing the EE JIT to run compiled single-block
    /// VU0 microprograms without crossing back into Rust, or `None` when unavailable.
    #[inline]
    fn vu0_direct_bridge(&mut self) -> Option<Vu0DirectBridge> {
        None
    }

    /// Drains any deferred FMAC/MAC/CLIP pipeline state left in `VuJitContext` by
    /// a direct EE->VU0 microprogram call into `Vu::fmac`.
    #[inline]
    fn vu0_flush_direct_deferred(&mut self) {}

    /// Snapshot of `(irq_and_cpcond0_bits, deadline_cycle)` used by zero-exit
    /// JIT MMIO helpers to detect whether an I/O access changed `INT0`, `INT1`,
    /// `CPCOND0`, or tightened the machine deadline.
    #[inline(always)]
    fn jit_signal_state(&self) -> (u8, Cycle) {
        (0xFF, 0)
    }

    /// Promotes main RAM and scratchpad into a 4 GiB hardware fastmem arena if
    /// supported by the host and returns the arena base pointer (`None` when
    /// unsupported or when DMA makes direct RAM access unsafe).
    #[inline]
    fn fastmem_arena_base(&mut self) -> Option<*mut u8> {
        None
    }

    /// Host virtual memory page size used by the hardware fastmem arena.
    #[inline]
    fn fastmem_page_size(&self) -> usize {
        4096
    }

    /// Sets write protection (`read_only = true` -> `PROT_READ`, `false` -> `PROT_READ | PROT_WRITE`)
    /// on every arena alias overlapping the 4 KiB physical RAM page `phys_page_4k`,
    /// leaving the canonical backing view writable.
    #[inline]
    fn fastmem_protect_ram_page(&self, _phys_page_4k: usize, _read_only: bool) {}

    /// Sets the protection of a guest virtual alias window inside the fastmem
    /// arena (`prot`: `0` = none, `1` = read-only, `2` = read-write).
    #[inline]
    fn fastmem_set_window_prot(&self, _guest_offset: u32, _len: usize, _prot: u8) {}
}
