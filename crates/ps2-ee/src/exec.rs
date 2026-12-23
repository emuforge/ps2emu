//! R5900 instruction interpreter loop and execution semantics.
//!
//! Covers:
//! - All MIPS III and MIPS IV integer, branch, jump, load/store (including
//!   unaligned `LWL`/`LWR`/`SWL`/`SWR`/`LDL`/`LDR`/`SDL`/`SDR`), trap,
//!   multiply/divide and system instructions in ps2tek's tables (MIPS IV
//!   Instruction Set, Revision 3.2)
//! - Quadword `LQ`/`SQ` loads and stores (ps2tek, "EE Instruction Decoding")
//! - COP0 instructions (`MFC0`, `MTC0`, `BC0*`, `TLBR`, `TLBWI`, `TLBWR`,
//!   `TLBP`, `ERET`, `EI`, `DI`) (ps2tek, "EE COP0 Exception Handling" and
//!   "EE COP0 Memory Management"; MIPS R4000 Microprocessor User's Manual)
//! - COP1 instructions (`MFC1`, `MTC1`, `CFC1`, `CTC1`, `BC1*`, `LWC1`,
//!   `SWC1`, and all `FPU.S`/`FPU.W` instructions in ps2tek's tables)
//! - Secondary multiply/divide and MMI dispatch via [`crate::mmi`]
//! - COP2 usability checks (`Status.CU2`) with a clean hook for VU0 macro mode

use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device, EeBus};
use ps2_types::cop2::Cop2Outcome;
use ps2_types::sched::{Deadline, Timed};

use crate::Ee;
use crate::cop0::{AccessKind, CacheMode, ExcCode, Level1Kind, Translation, status};
use crate::cop1;
use crate::decode::{Word, op, regimm, special};
use crate::reg::Reg128;

/// Zero-cost generic hook for observing EE physical data reads and writes
/// during [`Ee::step_observed`] (never invoked on instruction fetches or
/// instruction-cache refills).
///
/// The standard build uses [`NoopObserver`], whose `#[inline(always)]` methods
/// optimize away completely.
pub trait StepObserver {
    /// Called when an EE data load reads `bytes` bytes at physical `phys`.
    #[inline(always)]
    fn on_data_read(&mut self, _phys: u32, _bytes: u8) {}

    /// Called when an EE data store writes `bytes` bytes of little-endian
    /// `value` at physical `phys`.
    #[inline(always)]
    fn on_data_write(&mut self, _phys: u32, _value: u128, _bytes: u8) {}
}

/// Zero-sized default [`StepObserver`] used by [`Ee::step`].
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopObserver;

impl StepObserver for NoopObserver {}

trait InternalBus: EeBus {
    #[inline(always)]
    fn note_data_read(&mut self, _phys: u32, _bytes: u8) {}

    #[inline(always)]
    fn note_data_write(&mut self, _phys: u32, _value: u128, _bytes: u8) {}
}

struct WithObserver<'a, B, O> {
    bus: &'a mut B,
    obs: &'a mut O,
}

impl<B: EeBus, O: StepObserver> Device for WithObserver<'_, B, O> {
    #[inline(always)]
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.bus.read8(offset, now)
    }
    #[inline(always)]
    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.bus.read16(offset, now)
    }
    #[inline(always)]
    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.bus.read32(offset, now)
    }
    #[inline(always)]
    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        self.bus.read64(offset, now)
    }
    #[inline(always)]
    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        self.bus.read128(offset, now)
    }
    #[inline(always)]
    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.bus.write8(offset, value, now)
    }
    #[inline(always)]
    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.bus.write16(offset, value, now)
    }
    #[inline(always)]
    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.bus.write32(offset, value, now)
    }
    #[inline(always)]
    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.bus.write64(offset, value, now)
    }
    #[inline(always)]
    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.bus.write128(offset, value, now)
    }
}

impl<B: EeBus, O: StepObserver> EeBus for WithObserver<'_, B, O> {
    #[inline(always)]
    fn scratchpad(&mut self, now: Cycle) -> &mut [u8] {
        self.bus.scratchpad(now)
    }

    #[inline(always)]
    fn exec_cop2(&mut self, word: u32, rt_value: [u32; 4], now: Cycle) -> Cop2Outcome {
        self.bus.exec_cop2(word, rt_value, now)
    }

    #[inline(always)]
    fn lqc2(&mut self, ft: u8, value: [u32; 4], now: Cycle) {
        self.bus.lqc2(ft, value, now);
    }

    #[inline(always)]
    fn sqc2(&mut self, ft: u8, now: Cycle) -> [u32; 4] {
        self.bus.sqc2(ft, now)
    }

    #[inline(always)]
    fn fast_ram(&self) -> Option<&[u8]> {
        self.bus.fast_ram()
    }

    #[inline(always)]
    fn fast_ram_mut(&mut self) -> Option<&mut [u8]> {
        self.bus.fast_ram_mut()
    }
}

impl<B: EeBus, O: StepObserver> InternalBus for WithObserver<'_, B, O> {
    #[inline(always)]
    fn note_data_read(&mut self, phys: u32, bytes: u8) {
        self.obs.on_data_read(phys, bytes);
    }

    #[inline(always)]
    fn note_data_write(&mut self, phys: u32, value: u128, bytes: u8) {
        self.obs.on_data_write(phys, value, bytes);
    }
}

/// Performs 32-bit signed division for `DIV` and `DIV1` (MIPS IV Instruction
/// Set Rev 3.2, `DIV`).
///
/// Guards against host division-by-zero and `i32::MIN / -1` panics. MIPS IV
/// and TX79 Rev. 2.0 (p. A-38) leave divide-by-zero results undefined; exact
/// R5900 hardware values for divide-by-zero and `i32::MIN / -1` are not known
/// (`ps2autotests` `cpu/` settles them).
#[must_use]
pub(crate) const fn signed_div32(a: i32, b: i32) -> (u64, u64) {
    if b == 0 {
        let lo = if a < 0 { 1i64 as u64 } else { -1i64 as u64 };
        let hi = a as i64 as u64;
        return (lo, hi);
    }
    if a == i32::MIN && b == -1 {
        return (i32::MIN as i64 as u64, 0);
    }
    let q = (a / b) as i64 as u64;
    let r = (a % b) as i64 as u64;
    (q, r)
}

/// Performs 32-bit unsigned division for `DIVU` and `DIVU1` (MIPS IV
/// Instruction Set Rev 3.2, `DIVU`).
///
/// Guards against divide-by-zero panic; MIPS IV and TX79 Rev. 2.0 (p. A-40)
/// leave divide-by-zero undefined. Exact R5900 hardware value on divide by
/// zero is not known (`ps2autotests` `cpu/` settles it).
#[must_use]
pub(crate) const fn unsigned_div32(a: u32, b: u32) -> (u64, u64) {
    if b == 0 {
        return (-1i64 as u64, (a as i32) as i64 as u64);
    }
    let q = ((a / b) as i32) as i64 as u64;
    let r = ((a % b) as i32) as i64 as u64;
    (q, r)
}

impl Ee {
    /// Reads the low 64 bits of GPR `idx` (`$zero` is always 0).
    #[inline]
    #[must_use]
    pub(crate) const fn gpr_u64(&self, idx: usize) -> u64 {
        if idx == 0 { 0 } else { self.gpr[idx].lo_u64() }
    }

    /// Reads the low 64 bits of GPR `idx` as signed (`$zero` is always 0).
    #[inline]
    #[must_use]
    pub(crate) const fn gpr_i64(&self, idx: usize) -> i64 {
        if idx == 0 { 0 } else { self.gpr[idx].lo_i64() }
    }

    /// Reads the low 32 bits of GPR `idx` as unsigned (`$zero` is always 0).
    #[inline]
    #[must_use]
    pub(crate) const fn gpr_u32(&self, idx: usize) -> u32 {
        if idx == 0 { 0 } else { self.gpr[idx].lo_u32() }
    }

    /// Reads the low 32 bits of GPR `idx` as signed (`$zero` is always 0).
    #[inline]
    #[must_use]
    pub(crate) const fn gpr_i32(&self, idx: usize) -> i32 {
        if idx == 0 { 0 } else { self.gpr[idx].lo_i32() }
    }

    /// Writes the low 64 bits of GPR `idx` (writes to `$zero` are ignored).
    #[inline]
    pub(crate) const fn set_gpr_u64(&mut self, idx: usize, value: u64) {
        if idx != 0 {
            self.gpr[idx].set_lo_u64(value);
        }
    }

    /// Writes a 32-bit signed value sign-extended to 64 bits into GPR `idx`
    /// (writes to `$zero` are ignored).
    #[inline]
    pub(crate) const fn set_gpr_i32(&mut self, idx: usize, value: i32) {
        if idx != 0 {
            self.gpr[idx].set_lo_i32(value);
        }
    }

    /// Writes all 128 bits of GPR `idx` (writes to `$zero` are ignored).
    #[inline]
    pub(crate) const fn set_gpr_u128(&mut self, idx: usize, value: u128) {
        if idx != 0 {
            self.gpr[idx].set_u128(value);
        }
    }

    /// Advances the EE clock, COP0's `Count`/`Compare` timer, and COP0's
    /// performance counters (`PCR0`/`PCR1`) by `cycles` (exposed for bit-exact
    /// cycle flushing from `ps2-ee-jit`).
    #[inline]
    pub fn tick_cycles(&mut self, cycles: Cycle) {
        self.tick(cycles);
    }

    /// Advances the EE clock, COP0's `Count`/`Compare` timer, and COP0's
    /// performance counters (`PCR0`/`PCR1`).
    #[inline]
    fn tick(&mut self, cycles: Cycle) {
        self.at = self.at.saturating_add(cycles);
        self.cop0.timer.catch_up(self.at);
        self.cop0.tick_perf(cycles as u32);
    }

    /// Fast 1-cycle specialization of [`Self::tick`] matching `Cop0Timer::catch_up`
    /// and `Cop0::tick_perf(1)` bit-for-bit.
    #[inline(always)]
    fn tick_one(&mut self) {
        self.at = self.at.saturating_add(1);
        let next_count = self.cop0.timer.count.wrapping_add(1);
        self.cop0.timer.count = next_count;
        self.cop0.timer.at = self.at;
        if next_count == self.cop0.timer.compare {
            self.cop0.timer.pending = true;
        }
        if (self.cop0.perf & crate::cop0::pccr::CTE) != 0 {
            self.cop0.tick_perf(1);
        }
    }

    /// Raises a Level 1 exception and redirects `pc`/`next_pc` to the vector.
    pub(crate) fn raise_level1(
        &mut self,
        pc: u32,
        in_delay_slot: bool,
        code: ExcCode,
        kind: Level1Kind,
        cop_err: Option<u8>,
    ) {
        let vector = self.cop0.take_level1(pc, in_delay_slot, code, kind, cop_err);
        self.pc = vector;
        self.next_pc = vector.wrapping_add(4);
        self.in_delay_slot = false;
    }

    /// Executes instructions until `self.at` reaches `deadline`, returning the
    /// cycle reached (`docs/architecture.md`: the EE loop compares its time
    /// only against the one deadline).
    pub fn run_until(&mut self, deadline: Deadline, bus: &mut impl EeBus) -> Cycle {
        while !deadline.reached(self.at) {
            self.step(bus);
        }
        self.at
    }

    /// Executes instructions until `self.at` reaches `target`, the dynamic
    /// deadline returned by `next_limit_and_sync`, or `self.pc` equals either
    /// optional stop address (`stop_pc0` / `stop_pc1`, pass `u32::MAX` to
    /// disable).
    ///
    /// Keeps `bus` live across the whole slice without per-instruction bus-view
    /// reconstruction, maintains a 1-slot instruction-fetch page cache in
    /// registers, and fast-forwards pure two-instruction self-loops
    /// (`beq $zero, $zero, -1; nop` and `j self; nop`) in O(1) while preserving
    /// every architectural bit.
    pub fn run_slice<B: EeBus>(
        &mut self,
        target: Cycle,
        stop_pc0: u32,
        stop_pc1: u32,
        bus: &mut B,
        mut next_limit_and_sync: impl FnMut(&mut crate::cop0::Cop0, &mut B) -> Cycle,
    ) -> Cycle {
        let mut obs = NoopObserver;
        // A program can jump to FFFFFFFFh, so that value has to be told from "none".
        let stops_at = |pc: u32| pc != u32::MAX && (pc == stop_pc0 || pc == stop_pc1);
        let mut fetch_vpage: u32 = u32::MAX;
        let mut fetch_pbase: u32 = 0;
        let mut fetch_ctx: u64 = u64::MAX;

        let mut limit = target.min(next_limit_and_sync(&mut self.cop0, bus));
        loop {
            let current_pc = self.pc;
            let delay = self.in_delay_slot;
            let ctx = self.cop0.tlb_ctx_key();
            let vpage = current_pc >> 12;

            if !self.cop0.interrupt_pending()
                && (current_pc & 3) == 0
                && !self.cop0.icache_enabled()
                && vpage == fetch_vpage
                && ctx == fetch_ctx
                && let Some(ram) = bus.fast_ram()
            {
                let off = (fetch_pbase | (current_pc & 0x0FFF)) as usize;
                if off + 4 <= ram.len() {
                    let raw =
                        u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);

                    // O(1) bit-exact fast-forward on pure 2-instruction self-loops.
                    let delay_pc = current_pc.wrapping_add(4);
                    if (raw == 0x1000_FFFF || (raw >> 26) == 0x02)
                        && !delay
                        && self.next_pc == delay_pc
                        && stop_pc0 != delay_pc
                        && stop_pc1 != delay_pc
                        && (current_pc & 0x0FFF) <= 0x0FF8
                        && off + 8 <= ram.len()
                    {
                        let w1 = u32::from_le_bytes([
                            ram[off + 4],
                            ram[off + 5],
                            ram[off + 6],
                            ram[off + 7],
                        ]);
                        if w1 == 0
                            && (raw == 0x1000_FFFF
                                || raw == (0x0800_0000 | ((current_pc >> 2) & 0x03FF_FFFF)))
                        {
                            let skip_to = limit.min(self.cop0.timer.next_event());
                            if skip_to >= self.at + 2 {
                                let iters = ((skip_to - self.at) / 2).min(u64::from(u32::MAX / 2));
                                let skip_cycles = iters * 2;
                                self.cop0.tick_random_n(skip_cycles);
                                self.tick(skip_cycles);
                                if self.at >= limit {
                                    break;
                                }
                                continue;
                            }
                        }
                    }

                    let next_slot = self.next_pc;
                    self.pc = next_slot;
                    self.next_pc = next_slot.wrapping_add(4);
                    self.in_delay_slot = false;

                    let data_cost = if raw == 0 {
                        0
                    } else {
                        let mut wrapped = WithObserver { bus, obs: &mut obs };
                        self.execute(Word(raw), current_pc, delay, &mut wrapped)
                    };
                    self.cop0.tick_random();
                    if data_cost == 0 {
                        self.tick_one();
                    } else {
                        self.tick(1 + Cycle::from(data_cost));
                    }
                    if stops_at(self.pc) {
                        break;
                    }
                    limit = target.min(next_limit_and_sync(&mut self.cop0, bus));
                    if self.at >= limit {
                        break;
                    }
                    continue;
                }
            }

            // Populate the 1-slot fetch page cache on non-faulting fast RAM pages.
            if !self.cop0.icache_enabled()
                && (current_pc & 3) == 0
                && let Ok(Translation::Physical { phys, .. }) =
                    self.translate_cached(current_pc, AccessKind::Fetch)
                && let Some(ram) = bus.fast_ram()
                && ((phys & !0x0FFF) as usize) + 0x1000 <= ram.len()
            {
                fetch_vpage = vpage;
                fetch_pbase = phys & !0x0FFF;
                fetch_ctx = ctx;
            }

            let mut wrapped = WithObserver { bus, obs: &mut obs };
            self.step_inner(&mut wrapped);
            if stops_at(self.pc) {
                break;
            }
            limit = target.min(next_limit_and_sync(&mut self.cop0, bus));
            if self.at >= limit {
                break;
            }
        }
        self.at
    }

    /// Translates `vaddr` using the derived 4 KB software TLB cache on hot
    /// `kuseg` paths and inlined `kseg0`/`kseg1` direct mapping, falling back
    /// to `Cop0::translate_with_writable` on miss.
    #[inline(always)]
    fn translate_cached(
        &mut self,
        vaddr: u32,
        access: AccessKind,
    ) -> Result<Translation, crate::cop0::TranslationFault> {
        if vaddr < 0x8000_0000 {
            if (self.cop0.status & status::ERL) != 0 {
                return Ok(Translation::Physical { phys: vaddr, cache: CacheMode::Uncached });
            }
            let ctx_key = self.cop0.tlb_ctx_key();
            if let Some(hit) =
                self.tlb_cache.lookup(vaddr, ctx_key, matches!(access, AccessKind::Store))
            {
                return Ok(hit);
            }
            let (target, writable) = self.cop0.translate_with_writable(vaddr, access)?;
            self.tlb_cache.insert(vaddr, ctx_key, target, writable);
            return Ok(target);
        }
        if vaddr < 0xC000_0000 && self.cop0.privilege() == crate::cop0::Privilege::Kernel {
            let cache = if vaddr < 0xA000_0000 {
                match self.cop0.config & crate::cop0::config::K0_MASK {
                    3 => CacheMode::Cached,
                    7 => CacheMode::UncachedAccelerated,
                    _ => CacheMode::Uncached,
                }
            } else {
                CacheMode::Uncached
            };
            return Ok(Translation::Physical { phys: crate::kseg_physical(vaddr), cache });
        }
        self.cop0.translate(vaddr, access)
    }

    /// Executes one instruction (or takes a pending interrupt), advancing
    /// `self.at`, COP0 `Count` and COP0 `Random`, and returning the EE cycles
    /// spent.
    pub fn step(&mut self, bus: &mut impl EeBus) -> Cycle {
        self.step_observed(bus, &mut NoopObserver)
    }

    /// Executes one instruction (or takes a pending interrupt) while notifying
    /// `observer` of physical data reads and writes.
    pub fn step_observed(
        &mut self,
        bus: &mut impl EeBus,
        observer: &mut impl StepObserver,
    ) -> Cycle {
        let mut wrapped = WithObserver { bus, obs: observer };
        self.step_inner(&mut wrapped)
    }

    fn step_inner(&mut self, bus: &mut impl InternalBus) -> Cycle {
        let start = self.at;
        let current_pc = self.pc;
        let delay = self.in_delay_slot;

        // Check for an unmasked pending interrupt before fetching.
        if self.cop0.interrupt_pending() {
            self.raise_level1(current_pc, delay, ExcCode::Interrupt, Level1Kind::Interrupt, None);
            self.tick_one();
            return self.at - start;
        }

        // Instruction fetch alignment check (MIPS IV Rev 3.2: PC must be word-aligned).
        if (current_pc & 3) != 0 {
            self.cop0.record_bad_vaddr(current_pc, false);
            self.raise_level1(
                current_pc,
                delay,
                ExcCode::AddressErrorLoad,
                Level1Kind::General,
                None,
            );
            self.tick_one();
            return self.at - start;
        }

        let (raw, fetch_cost) = match self.translate_cached(current_pc, AccessKind::Fetch) {
            Ok(Translation::Scratchpad { offset }) => {
                let sp = bus.scratchpad(self.at);
                let off = offset as usize;
                let word = if off + 4 <= sp.len() {
                    u32::from_le_bytes([sp[off], sp[off + 1], sp[off + 2], sp[off + 3]])
                } else {
                    0
                };
                (word, 0)
            }
            Ok(Translation::Physical { phys, cache }) => match cache {
                CacheMode::Cached if self.cop0.icache_enabled() => {
                    self.caches.fetch32(current_pc, phys, self.at, bus)
                }
                CacheMode::Cached | CacheMode::Uncached | CacheMode::UncachedAccelerated => {
                    if let Some(ram) = bus.fast_ram() {
                        let off = phys as usize;
                        if off + 4 <= ram.len() {
                            let word = u32::from_le_bytes([
                                ram[off],
                                ram[off + 1],
                                ram[off + 2],
                                ram[off + 3],
                            ]);
                            (word, 0)
                        } else {
                            bus.read32(phys, self.at)
                        }
                    } else {
                        bus.read32(phys, self.at)
                    }
                }
            },
            Err(fault) => {
                self.cop0.record_bad_vaddr(current_pc, fault.is_tlb);
                self.raise_level1(current_pc, delay, fault.code, fault.kind, None);
                self.tick_one();
                return self.at - start;
            }
        };

        // Advance default sequential pipeline before executing the instruction.
        let next_slot = self.next_pc;
        self.pc = next_slot;
        self.next_pc = next_slot.wrapping_add(4);
        self.in_delay_slot = false;

        // Execute instruction; per-instruction base cost is 1 EE cycle
        // (dual-issue pairing and per-instruction latencies are not known from
        // ps2tek; see `docs/hw/ee.md`).
        let data_cost = if raw == 0 { 0 } else { self.execute(Word(raw), current_pc, delay, bus) };
        self.cop0.tick_random();
        let cycles = 1 + Cycle::from(fetch_cost) + Cycle::from(data_cost);
        if cycles == 1 {
            self.tick_one();
        } else {
            self.tick(cycles);
        }
        self.at - start
    }

    /// Reads `N` aligned bytes from virtual address `vaddr`, raising Address
    /// Error or TLB exceptions on fault.
    fn load_bytes<const N: usize>(
        &mut self,
        vaddr: u32,
        pc: u32,
        in_delay_slot: bool,
        bus: &mut impl InternalBus,
    ) -> Option<([u8; N], Cost)> {
        if (vaddr & ((N as u32) - 1)) != 0 {
            self.cop0.record_bad_vaddr(vaddr, false);
            self.raise_level1(
                pc,
                in_delay_slot,
                ExcCode::AddressErrorLoad,
                Level1Kind::General,
                None,
            );
            return None;
        }
        self.load_bytes_checked::<N>(vaddr, pc, in_delay_slot, bus)
    }

    /// Translates `vaddr` for `access`, recording the exact effective `vaddr`
    /// in `BadVAddr` and raising the matching Level 1 exception on fault.
    fn translate_or_fault(
        &mut self,
        vaddr: u32,
        access: AccessKind,
        pc: u32,
        in_delay_slot: bool,
    ) -> Option<Translation> {
        match self.translate_cached(vaddr, access) {
            Ok(target) => Some(target),
            Err(fault) => {
                self.cop0.record_bad_vaddr(vaddr, fault.is_tlb);
                self.raise_level1(pc, in_delay_slot, fault.code, fault.kind, None);
                None
            }
        }
    }

    /// Reads `N` aligned bytes from an already-translated `target` (aligning
    /// `vaddr`, physical address, or scratchpad offset down to `N`).
    fn read_translated<const N: usize>(
        &mut self,
        vaddr: u32,
        target: Translation,
        bus: &mut impl InternalBus,
    ) -> ([u8; N], Cost) {
        let mask = !((N as u32) - 1);
        let aligned_va = vaddr & mask;
        match target {
            Translation::Scratchpad { offset } => {
                let sp = bus.scratchpad(self.at);
                let off = (offset & mask) as usize;
                let mut out = [0u8; N];
                if off + N <= sp.len() {
                    out.copy_from_slice(&sp[off..off + N]);
                }
                (out, 0)
            }
            Translation::Physical { phys, cache } => {
                let aligned_pa = phys & mask;
                bus.note_data_read(aligned_pa, N as u8);
                match cache {
                    CacheMode::Cached if self.cop0.dcache_enabled() => {
                        self.caches.dcache_read::<N>(aligned_va, aligned_pa, self.at, bus)
                    }
                    CacheMode::Cached | CacheMode::Uncached | CacheMode::UncachedAccelerated => {
                        if let Some(ram) = bus.fast_ram() {
                            let off = aligned_pa as usize;
                            if off + N <= ram.len() {
                                let mut out = [0u8; N];
                                out.copy_from_slice(&ram[off..off + N]);
                                return (out, 0);
                            }
                        }
                        let mut out = [0u8; N];
                        let cost = match N {
                            1 => {
                                let (v, c) = bus.read8(aligned_pa, self.at);
                                out[0] = v;
                                c
                            }
                            2 => {
                                let (v, c) = bus.read16(aligned_pa, self.at);
                                out.copy_from_slice(&v.to_le_bytes());
                                c
                            }
                            4 => {
                                let (v, c) = bus.read32(aligned_pa, self.at);
                                out.copy_from_slice(&v.to_le_bytes());
                                c
                            }
                            8 => {
                                let (v, c) = bus.read64(aligned_pa, self.at);
                                out.copy_from_slice(&v.to_le_bytes());
                                c
                            }
                            16 => {
                                let (v, c) = bus.read128(aligned_pa, self.at);
                                out.copy_from_slice(&v.to_le_bytes());
                                c
                            }
                            _ => unreachable!(),
                        };
                        (out, cost)
                    }
                }
            }
        }
    }

    /// Writes `N` aligned bytes to an already-translated `target` (aligning
    /// `vaddr`, physical address, or scratchpad offset down to `N`).
    fn write_translated<const N: usize>(
        &mut self,
        vaddr: u32,
        target: Translation,
        bytes: [u8; N],
        bus: &mut impl InternalBus,
    ) -> Cost {
        let mask = !((N as u32) - 1);
        let aligned_va = vaddr & mask;
        match target {
            Translation::Scratchpad { offset } => {
                let sp = bus.scratchpad(self.at);
                let off = (offset & mask) as usize;
                if off + N <= sp.len() {
                    sp[off..off + N].copy_from_slice(&bytes);
                }
                0
            }
            Translation::Physical { phys, cache } => {
                let aligned_pa = phys & mask;
                let mut full = [0u8; 16];
                full[..N].copy_from_slice(&bytes);
                bus.note_data_write(aligned_pa, u128::from_le_bytes(full), N as u8);
                match cache {
                    CacheMode::Cached if self.cop0.dcache_enabled() => {
                        self.caches.dcache_write::<N>(aligned_va, aligned_pa, bytes, self.at, bus)
                    }
                    CacheMode::Cached | CacheMode::Uncached | CacheMode::UncachedAccelerated => {
                        if let Some(ram) = bus.fast_ram_mut() {
                            let off = aligned_pa as usize;
                            if off + N <= ram.len() {
                                ram[off..off + N].copy_from_slice(&bytes);
                                return 0;
                            }
                        }
                        let slice: &[u8] = &bytes;
                        match N {
                            1 => bus.write8(aligned_pa, slice[0], self.at),
                            2 => {
                                let mut arr = [0u8; 2];
                                arr.copy_from_slice(slice);
                                bus.write16(aligned_pa, u16::from_le_bytes(arr), self.at)
                            }
                            4 => {
                                let mut arr = [0u8; 4];
                                arr.copy_from_slice(slice);
                                bus.write32(aligned_pa, u32::from_le_bytes(arr), self.at)
                            }
                            8 => {
                                let mut arr = [0u8; 8];
                                arr.copy_from_slice(slice);
                                bus.write64(aligned_pa, u64::from_le_bytes(arr), self.at)
                            }
                            16 => {
                                let mut arr = [0u8; 16];
                                arr.copy_from_slice(slice);
                                bus.write128(aligned_pa, u128::from_le_bytes(arr), self.at)
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
        }
    }

    /// Translates and reads `N` already-aligned bytes from `vaddr`.
    fn load_bytes_checked<const N: usize>(
        &mut self,
        vaddr: u32,
        pc: u32,
        in_delay_slot: bool,
        bus: &mut impl InternalBus,
    ) -> Option<([u8; N], Cost)> {
        let target = self.translate_or_fault(vaddr, AccessKind::Load, pc, in_delay_slot)?;
        Some(self.read_translated::<N>(vaddr, target, bus))
    }

    /// Writes `N` aligned bytes to virtual address `vaddr`, raising Address
    /// Error or TLB exceptions on fault.
    fn store_bytes<const N: usize>(
        &mut self,
        vaddr: u32,
        bytes: [u8; N],
        pc: u32,
        in_delay_slot: bool,
        bus: &mut impl InternalBus,
    ) -> Option<Cost> {
        if (vaddr & ((N as u32) - 1)) != 0 {
            self.cop0.record_bad_vaddr(vaddr, false);
            self.raise_level1(
                pc,
                in_delay_slot,
                ExcCode::AddressErrorStore,
                Level1Kind::General,
                None,
            );
            return None;
        }
        self.store_bytes_checked::<N>(vaddr, bytes, pc, in_delay_slot, bus)
    }

    /// Translates and writes `N` already-aligned bytes to `vaddr`.
    fn store_bytes_checked<const N: usize>(
        &mut self,
        vaddr: u32,
        bytes: [u8; N],
        pc: u32,
        in_delay_slot: bool,
        bus: &mut impl InternalBus,
    ) -> Option<Cost> {
        let target = self.translate_or_fault(vaddr, AccessKind::Store, pc, in_delay_slot)?;
        Some(self.write_translated::<N>(vaddr, target, bytes, bus))
    }

    /// Computes a PC-relative branch target (MIPS IV Rev 3.2: `PC + 4 + (simm << 2)`).
    #[inline]
    const fn branch_target(pc: u32, word: Word) -> u32 {
        pc.wrapping_add(4).wrapping_add((word.simm() as u32) << 2)
    }

    /// Applies a normal MIPS delayed branch (delay slot always executes).
    #[inline]
    fn branch(&mut self, taken: bool, pc: u32, word: Word) {
        self.in_delay_slot = true;
        if taken {
            self.next_pc = Self::branch_target(pc, word);
        }
    }

    /// Applies a MIPS Branch Likely (delay slot executes only if taken;
    /// nullified if not taken; MIPS IV Rev 3.2).
    #[inline]
    fn branch_likely(&mut self, taken: bool, pc: u32, word: Word) {
        if taken {
            self.in_delay_slot = true;
            self.next_pc = Self::branch_target(pc, word);
        } else {
            self.pc = self.pc.wrapping_add(4);
            self.next_pc = self.pc.wrapping_add(4);
            self.in_delay_slot = false;
        }
    }

    /// Applies a non-likely COP1 delayed branch (`BC1F`/`BC1T`).
    ///
    /// Both MIPS IV Rev 3.2 and Toshiba TX79 Rev. 2.0 mark placing a branch in
    /// another branch's delay slot as UNPREDICTABLE. On PS2 R5900 hardware
    /// (`ps2autotests` `97469ff` `tests/cpu/ee_fpu/branchdelay.elf`), four
    /// back-to-back taken `BC1T` instructions land at the fourth target
    /// (`00000004`), whereas four back-to-back taken `BC1TL` instructions (and
    /// integer `BEQ` in `tests/cpu/ee/branchdelay.elf`) land at the second
    /// target (`00000002`).
    ///
    /// Integer branches and Branch Likely (`BC1FL`/`BC1TL`, statically
    /// predicted taken) redirect fetch to the first target immediately after
    /// the delay slot, so the first target runs as the second branch's delay
    /// slot before jumping to the second target. A taken non-likely
    /// `BC1F`/`BC1T` in a delay slot instead supersedes the outer pending
    /// branch redirect and advances sequentially to its own delay slot at
    /// `pc + 4` before branching to its own target.
    #[inline]
    fn branch_cop1(&mut self, taken: bool, pc: u32, word: Word, in_delay_slot: bool) {
        self.in_delay_slot = true;
        if taken {
            if in_delay_slot {
                self.pc = pc.wrapping_add(4);
            }
            self.next_pc = Self::branch_target(pc, word);
        }
    }

    /// Dispatches and executes one decoded instruction word, returning any
    /// extra data-memory cycle cost.
    fn execute(
        &mut self,
        word: Word,
        pc: u32,
        in_delay_slot: bool,
        bus: &mut impl InternalBus,
    ) -> Cost {
        match word.op() {
            op::SPECIAL => self.exec_special(word, pc, in_delay_slot),
            op::REGIMM => self.exec_regimm(word, pc, in_delay_slot),
            op::J => {
                let target = (pc.wrapping_add(4) & 0xF000_0000) | (word.target() << 2);
                self.next_pc = target;
                self.in_delay_slot = true;
                0
            }
            op::JAL => {
                let target = (pc.wrapping_add(4) & 0xF000_0000) | (word.target() << 2);
                self.set_gpr_i32(31, pc.wrapping_add(8) as i32);
                self.next_pc = target;
                self.in_delay_slot = true;
                0
            }
            op::BEQ => {
                let taken = self.gpr_u64(word.rs()) == self.gpr_u64(word.rt());
                self.branch(taken, pc, word);
                0
            }
            op::BNE => {
                let taken = self.gpr_u64(word.rs()) != self.gpr_u64(word.rt());
                self.branch(taken, pc, word);
                0
            }
            op::BLEZ => {
                let taken = self.gpr_i64(word.rs()) <= 0;
                self.branch(taken, pc, word);
                0
            }
            op::BGTZ => {
                let taken = self.gpr_i64(word.rs()) > 0;
                self.branch(taken, pc, word);
                0
            }
            op::BEQL => {
                let taken = self.gpr_u64(word.rs()) == self.gpr_u64(word.rt());
                self.branch_likely(taken, pc, word);
                0
            }
            op::BNEL => {
                let taken = self.gpr_u64(word.rs()) != self.gpr_u64(word.rt());
                self.branch_likely(taken, pc, word);
                0
            }
            op::BLEZL => {
                let taken = self.gpr_i64(word.rs()) <= 0;
                self.branch_likely(taken, pc, word);
                0
            }
            op::BGTZL => {
                let taken = self.gpr_i64(word.rs()) > 0;
                self.branch_likely(taken, pc, word);
                0
            }
            op::ADDI => {
                if let Some(res) = self.gpr_i32(word.rs()).checked_add(word.simm()) {
                    self.set_gpr_i32(word.rt(), res);
                } else {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::Overflow,
                        Level1Kind::General,
                        None,
                    );
                }
                0
            }
            op::ADDIU => {
                let res = self.gpr_i32(word.rs()).wrapping_add(word.simm());
                self.set_gpr_i32(word.rt(), res);
                0
            }
            op::SLTI => {
                let res = u64::from(self.gpr_i64(word.rs()) < word.simm64());
                self.set_gpr_u64(word.rt(), res);
                0
            }
            op::SLTIU => {
                let res = u64::from(self.gpr_u64(word.rs()) < (word.simm64() as u64));
                self.set_gpr_u64(word.rt(), res);
                0
            }
            op::ANDI => {
                let res = self.gpr_u64(word.rs()) & u64::from(word.imm());
                self.set_gpr_u64(word.rt(), res);
                0
            }
            op::ORI => {
                let res = self.gpr_u64(word.rs()) | u64::from(word.imm());
                self.set_gpr_u64(word.rt(), res);
                0
            }
            op::XORI => {
                let res = self.gpr_u64(word.rs()) ^ u64::from(word.imm());
                self.set_gpr_u64(word.rt(), res);
                0
            }
            op::LUI => {
                let res = (u32::from(word.imm()) << 16) as i32;
                self.set_gpr_i32(word.rt(), res);
                0
            }
            op::DADDI => {
                if let Some(res) = self.gpr_i64(word.rs()).checked_add(word.simm64()) {
                    self.set_gpr_u64(word.rt(), res as u64);
                } else {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::Overflow,
                        Level1Kind::General,
                        None,
                    );
                }
                0
            }
            op::DADDIU => {
                let res = self.gpr_u64(word.rs()).wrapping_add(word.simm64() as u64);
                self.set_gpr_u64(word.rt(), res);
                0
            }
            op::COP0 => self.exec_cop0(word, pc, in_delay_slot),
            op::COP1 => self.exec_cop1(word, pc, in_delay_slot),
            op::COP2 => {
                if !self.cop0.coprocessor_usable(2) {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::CoprocessorUnusable,
                        Level1Kind::General,
                        Some(2),
                    );
                    return 0;
                }
                let rt_val = self.gpr128(word.rt()).to_u32s();
                match bus.exec_cop2(word.0, rt_val, self.at) {
                    Cop2Outcome::Completed
                    | Cop2Outcome::UnknownControlReg { .. }
                    | Cop2Outcome::Reserved(_) => {}
                    Cop2Outcome::Stalled => {
                        let saved_next = self.pc;
                        self.pc = pc;
                        self.next_pc = saved_next;
                        self.in_delay_slot = in_delay_slot;
                    }
                    Cop2Outcome::WriteGpr { rt, value } => {
                        self.set_gpr_u128(usize::from(rt), Reg128::from_u32s(value).as_u128());
                    }
                    Cop2Outcome::WriteGpr32 { rt, value } => {
                        self.set_gpr_i32(usize::from(rt), value);
                    }
                    Cop2Outcome::Branch { taken, likely, offset: _ } => {
                        if likely {
                            self.branch_likely(taken, pc, word);
                        } else {
                            self.branch(taken, pc, word);
                        }
                    }
                }
                0
            }
            op::LQC2 => {
                if !self.cop0.coprocessor_usable(2) {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::CoprocessorUnusable,
                        Level1Kind::General,
                        Some(2),
                    );
                    return 0;
                }
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32) & !0xF;
                if let Some((bytes, cost)) =
                    self.load_bytes_checked::<16>(vaddr, pc, in_delay_slot, bus)
                {
                    let words = Reg128::from_bytes(bytes).to_u32s();
                    bus.lqc2(word.rt() as u8, words, self.at);
                    cost
                } else {
                    0
                }
            }
            op::SQC2 => {
                if !self.cop0.coprocessor_usable(2) {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::CoprocessorUnusable,
                        Level1Kind::General,
                        Some(2),
                    );
                    return 0;
                }
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32) & !0xF;
                let words = bus.sqc2(word.rt() as u8, self.at);
                let val = Reg128::from_u32s(words).to_bytes();
                self.store_bytes_checked::<16>(vaddr, val, pc, in_delay_slot, bus).unwrap_or(0)
            }
            op::MMI => {
                self.exec_mmi(word, pc, in_delay_slot);
                0
            }
            op::LB => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                if let Some(([b], cost)) = self.load_bytes::<1>(vaddr, pc, in_delay_slot, bus) {
                    self.set_gpr_i32(word.rt(), i32::from(b as i8));
                    cost
                } else {
                    0
                }
            }
            op::LBU => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                if let Some(([b], cost)) = self.load_bytes::<1>(vaddr, pc, in_delay_slot, bus) {
                    self.set_gpr_u64(word.rt(), u64::from(b));
                    cost
                } else {
                    0
                }
            }
            op::LH => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                if let Some((bytes, cost)) = self.load_bytes::<2>(vaddr, pc, in_delay_slot, bus) {
                    self.set_gpr_i32(word.rt(), i32::from(i16::from_le_bytes(bytes)));
                    cost
                } else {
                    0
                }
            }
            op::LHU => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                if let Some((bytes, cost)) = self.load_bytes::<2>(vaddr, pc, in_delay_slot, bus) {
                    self.set_gpr_u64(word.rt(), u64::from(u16::from_le_bytes(bytes)));
                    cost
                } else {
                    0
                }
            }
            op::LW => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                if let Some((bytes, cost)) = self.load_bytes::<4>(vaddr, pc, in_delay_slot, bus) {
                    self.set_gpr_i32(word.rt(), i32::from_le_bytes(bytes));
                    cost
                } else {
                    0
                }
            }
            op::LWU => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                if let Some((bytes, cost)) = self.load_bytes::<4>(vaddr, pc, in_delay_slot, bus) {
                    self.set_gpr_u64(word.rt(), u64::from(u32::from_le_bytes(bytes)));
                    cost
                } else {
                    0
                }
            }
            op::LD => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                if let Some((bytes, cost)) = self.load_bytes::<8>(vaddr, pc, in_delay_slot, bus) {
                    self.set_gpr_u64(word.rt(), u64::from_le_bytes(bytes));
                    cost
                } else {
                    0
                }
            }
            op::LQ => {
                // TX79 Rev. 2.0, Appendix B, p. B-10 (`LQ`): least-significant
                // 4 bits of effective address are masked to zero; no alignment
                // Address Error exception is generated.
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32) & !0xF;
                if let Some((bytes, cost)) =
                    self.load_bytes_checked::<16>(vaddr, pc, in_delay_slot, bus)
                {
                    self.set_gpr_u128(word.rt(), u128::from_le_bytes(bytes));
                    cost
                } else {
                    0
                }
            }
            op::LWL => {
                // MIPS IV Instruction Set Rev 3.2, pp. A-98..A-99 (little-endian).
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let byte = vaddr & 3;
                let Some(target) =
                    self.translate_or_fault(vaddr, AccessKind::Load, pc, in_delay_slot)
                else {
                    return 0;
                };
                let (bytes, cost) = self.read_translated::<4>(vaddr, target, bus);
                let mem = u32::from_le_bytes(bytes);
                let old = self.gpr_u32(word.rt());
                let shift = 24 - 8 * byte;
                let mask = if shift == 0 { 0 } else { (1u32 << shift) - 1 };
                let merged = (mem << shift) | (old & mask);
                self.set_gpr_i32(word.rt(), merged as i32);
                cost
            }
            op::LWR => {
                // MIPS IV Instruction Set Rev 3.2, pp. A-101..A-102 (little-endian).
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let byte = vaddr & 3;
                let Some(target) =
                    self.translate_or_fault(vaddr, AccessKind::Load, pc, in_delay_slot)
                else {
                    return 0;
                };
                let (bytes, cost) = self.read_translated::<4>(vaddr, target, bus);
                let mem = u32::from_le_bytes(bytes);
                let old64 = self.gpr_u64(word.rt());
                if byte == 0 {
                    // All 4 bytes loaded, including bit 31 -> must sign-extend.
                    self.set_gpr_i32(word.rt(), mem as i32);
                } else {
                    let shift = 8 * byte;
                    let keep = !((1u32 << (32 - shift)) - 1);
                    let merged = ((old64 as u32) & keep) | (mem >> shift);
                    self.set_gpr_u64(
                        word.rt(),
                        (old64 & 0xFFFF_FFFF_0000_0000) | u64::from(merged),
                    );
                }
                cost
            }
            op::LDL => {
                // MIPS IV Instruction Set Rev 3.2, p. A-84 (little-endian).
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let byte = vaddr & 7;
                let Some(target) =
                    self.translate_or_fault(vaddr, AccessKind::Load, pc, in_delay_slot)
                else {
                    return 0;
                };
                let (bytes, cost) = self.read_translated::<8>(vaddr, target, bus);
                let mem = u64::from_le_bytes(bytes);
                let old = self.gpr_u64(word.rt());
                let shift = 56 - 8 * byte;
                let mask = if shift == 0 { 0 } else { (1u64 << shift) - 1 };
                let merged = (mem << shift) | (old & mask);
                self.set_gpr_u64(word.rt(), merged);
                cost
            }
            op::LDR => {
                // MIPS IV Instruction Set Rev 3.2, p. A-86 (little-endian).
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let byte = vaddr & 7;
                let Some(target) =
                    self.translate_or_fault(vaddr, AccessKind::Load, pc, in_delay_slot)
                else {
                    return 0;
                };
                let (bytes, cost) = self.read_translated::<8>(vaddr, target, bus);
                let mem = u64::from_le_bytes(bytes);
                let old = self.gpr_u64(word.rt());
                let shift = 8 * byte;
                let keep = if shift == 0 { 0 } else { !((1u64 << (64 - shift)) - 1) };
                let merged = (old & keep) | (mem >> shift);
                self.set_gpr_u64(word.rt(), merged);
                cost
            }
            op::SB => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let val = self.gpr_u32(word.rt()) as u8;
                self.store_bytes::<1>(vaddr, [val], pc, in_delay_slot, bus).unwrap_or(0)
            }
            op::SH => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let val = (self.gpr_u32(word.rt()) as u16).to_le_bytes();
                self.store_bytes::<2>(vaddr, val, pc, in_delay_slot, bus).unwrap_or(0)
            }
            op::SW => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let val = self.gpr_u32(word.rt()).to_le_bytes();
                self.store_bytes::<4>(vaddr, val, pc, in_delay_slot, bus).unwrap_or(0)
            }
            op::SD => {
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let val = self.gpr_u64(word.rt()).to_le_bytes();
                self.store_bytes::<8>(vaddr, val, pc, in_delay_slot, bus).unwrap_or(0)
            }
            op::SQ => {
                // See `LQ` note above regarding 16-byte alignment masking.
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32) & !0xF;
                let val = self.gpr128(word.rt()).as_u128().to_le_bytes();
                self.store_bytes_checked::<16>(vaddr, val, pc, in_delay_slot, bus).unwrap_or(0)
            }
            op::SWL => {
                // MIPS IV Instruction Set Rev 3.2, p. A-150 (little-endian).
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let byte = vaddr & 3;
                let Some(target) =
                    self.translate_or_fault(vaddr, AccessKind::Store, pc, in_delay_slot)
                else {
                    return 0;
                };
                let (bytes, rcost) = self.read_translated::<4>(vaddr, target, bus);
                let mem = u32::from_le_bytes(bytes);
                let src = self.gpr_u32(word.rt());
                let shift = 24 - 8 * byte;
                let keep = if byte == 3 { 0 } else { !((1u32 << (8 * (byte + 1))) - 1) };
                let merged = (mem & keep) | (src >> shift);
                let wcost = self.write_translated::<4>(vaddr, target, merged.to_le_bytes(), bus);
                rcost.saturating_add(wcost)
            }
            op::SWR => {
                // MIPS IV Instruction Set Rev 3.2, p. A-153 (little-endian).
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let byte = vaddr & 3;
                let Some(target) =
                    self.translate_or_fault(vaddr, AccessKind::Store, pc, in_delay_slot)
                else {
                    return 0;
                };
                let (bytes, rcost) = self.read_translated::<4>(vaddr, target, bus);
                let mem = u32::from_le_bytes(bytes);
                let src = self.gpr_u32(word.rt());
                let shift = 8 * byte;
                let keep = if shift == 0 { 0 } else { (1u32 << shift) - 1 };
                let merged = (mem & keep) | (src << shift);
                let wcost = self.write_translated::<4>(vaddr, target, merged.to_le_bytes(), bus);
                rcost.saturating_add(wcost)
            }
            op::SDL => {
                // MIPS IV Instruction Set Rev 3.2, p. A-130 (little-endian).
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let byte = vaddr & 7;
                let Some(target) =
                    self.translate_or_fault(vaddr, AccessKind::Store, pc, in_delay_slot)
                else {
                    return 0;
                };
                let (bytes, rcost) = self.read_translated::<8>(vaddr, target, bus);
                let mem = u64::from_le_bytes(bytes);
                let src = self.gpr_u64(word.rt());
                let shift = 56 - 8 * byte;
                let keep = if byte == 7 { 0 } else { !((1u64 << (8 * (byte + 1))) - 1) };
                let merged = (mem & keep) | (src >> shift);
                let wcost = self.write_translated::<8>(vaddr, target, merged.to_le_bytes(), bus);
                rcost.saturating_add(wcost)
            }
            op::SDR => {
                // MIPS IV Instruction Set Rev 3.2, p. A-132 (little-endian).
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let byte = vaddr & 7;
                let Some(target) =
                    self.translate_or_fault(vaddr, AccessKind::Store, pc, in_delay_slot)
                else {
                    return 0;
                };
                let (bytes, rcost) = self.read_translated::<8>(vaddr, target, bus);
                let mem = u64::from_le_bytes(bytes);
                let src = self.gpr_u64(word.rt());
                let shift = 8 * byte;
                let keep = if shift == 0 { 0 } else { (1u64 << shift) - 1 };
                let merged = (mem & keep) | (src << shift);
                let wcost = self.write_translated::<8>(vaddr, target, merged.to_le_bytes(), bus);
                rcost.saturating_add(wcost)
            }
            op::LWC1 => {
                if !self.cop0.coprocessor_usable(1) {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::CoprocessorUnusable,
                        Level1Kind::General,
                        Some(1),
                    );
                    return 0;
                }
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                if let Some((bytes, cost)) = self.load_bytes::<4>(vaddr, pc, in_delay_slot, bus) {
                    self.cop1.fpr[word.rt()] = u32::from_le_bytes(bytes);
                    cost
                } else {
                    0
                }
            }
            op::SWC1 => {
                if !self.cop0.coprocessor_usable(1) {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::CoprocessorUnusable,
                        Level1Kind::General,
                        Some(1),
                    );
                    return 0;
                }
                let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
                let val = self.cop1.fpr[word.rt()].to_le_bytes();
                self.store_bytes::<4>(vaddr, val, pc, in_delay_slot, bus).unwrap_or(0)
            }
            op::CACHE => self.exec_cache(word, pc, in_delay_slot, bus),
            op::PREF => {
                // MIPS IV Instruction Set Rev 3.2, `PREF`: prefetch hint with
                // no architectural side effects.
                0
            }
            _ => {
                self.raise_level1(
                    pc,
                    in_delay_slot,
                    ExcCode::ReservedInstruction,
                    Level1Kind::General,
                    None,
                );
                0
            }
        }
    }

    /// Executes an `op == 0x00` (`SPECIAL`) instruction.
    fn exec_special(&mut self, word: Word, pc: u32, in_delay_slot: bool) -> Cost {
        match word.funct() {
            special::SLL => {
                let res = (self.gpr_u32(word.rt()) << word.sa()) as i32;
                self.set_gpr_i32(word.rd(), res);
            }
            special::SRL => {
                let res = (self.gpr_u32(word.rt()) >> word.sa()) as i32;
                self.set_gpr_i32(word.rd(), res);
            }
            special::SRA => {
                let res = self.gpr_i32(word.rt()) >> word.sa();
                self.set_gpr_i32(word.rd(), res);
            }
            special::SLLV => {
                let sh = self.gpr_u32(word.rs()) & 0x1F;
                let res = (self.gpr_u32(word.rt()) << sh) as i32;
                self.set_gpr_i32(word.rd(), res);
            }
            special::SRLV => {
                let sh = self.gpr_u32(word.rs()) & 0x1F;
                let res = (self.gpr_u32(word.rt()) >> sh) as i32;
                self.set_gpr_i32(word.rd(), res);
            }
            special::SRAV => {
                let sh = self.gpr_u32(word.rs()) & 0x1F;
                let res = self.gpr_i32(word.rt()) >> sh;
                self.set_gpr_i32(word.rd(), res);
            }
            special::JR => {
                self.next_pc = self.gpr_u32(word.rs());
                self.in_delay_slot = true;
            }
            special::JALR => {
                let target = self.gpr_u32(word.rs());
                self.set_gpr_i32(word.rd(), pc.wrapping_add(8) as i32);
                self.next_pc = target;
                self.in_delay_slot = true;
            }
            special::MOVZ => {
                if self.gpr_u64(word.rt()) == 0 {
                    let v = self.gpr_u64(word.rs());
                    self.set_gpr_u64(word.rd(), v);
                }
            }
            special::MOVN => {
                if self.gpr_u64(word.rt()) != 0 {
                    let v = self.gpr_u64(word.rs());
                    self.set_gpr_u64(word.rd(), v);
                }
            }
            special::SYSCALL => {
                self.raise_level1(pc, in_delay_slot, ExcCode::Syscall, Level1Kind::General, None);
            }
            special::BREAK => {
                self.raise_level1(
                    pc,
                    in_delay_slot,
                    ExcCode::Breakpoint,
                    Level1Kind::General,
                    None,
                );
            }
            special::SYNC => {
                // Ordering barrier: single-threaded interpreter completes every
                // prior access before continuing (MIPS IV Rev 3.2, `SYNC`).
            }
            special::MFHI => self.set_gpr_u64(word.rd(), self.hi),
            special::MTHI => self.hi = self.gpr_u64(word.rs()),
            special::MFLO => self.set_gpr_u64(word.rd(), self.lo),
            special::MTLO => self.lo = self.gpr_u64(word.rs()),
            special::DSLLV => {
                let sh = self.gpr_u32(word.rs()) & 0x3F;
                self.set_gpr_u64(word.rd(), self.gpr_u64(word.rt()) << sh);
            }
            special::DSRLV => {
                let sh = self.gpr_u32(word.rs()) & 0x3F;
                self.set_gpr_u64(word.rd(), self.gpr_u64(word.rt()) >> sh);
            }
            special::DSRAV => {
                let sh = self.gpr_u32(word.rs()) & 0x3F;
                self.set_gpr_u64(word.rd(), (self.gpr_i64(word.rt()) >> sh) as u64);
            }
            special::MULT => {
                // TX79 Rev. 2.0, Appendix B, p. B-23: 3-operand `MULT rd, rs, rt`
                // writes sign-extended low 32 bits to both `LO` and `GPR[rd]`.
                let a = i64::from(self.gpr_i32(word.rs()));
                let b = i64::from(self.gpr_i32(word.rt()));
                let prod = a.wrapping_mul(b);
                let lo = i64::from(prod as i32) as u64;
                self.lo = lo;
                self.hi = i64::from((prod >> 32) as i32) as u64;
                self.set_gpr_u64(word.rd(), lo);
            }
            special::MULTU => {
                // TX79 Rev. 2.0, Appendix B, p. B-25: 3-operand `MULTU rd, rs, rt`.
                let a = u64::from(self.gpr_u32(word.rs()));
                let b = u64::from(self.gpr_u32(word.rt()));
                let prod = a.wrapping_mul(b);
                let lo = i64::from(prod as i32) as u64;
                self.lo = lo;
                self.hi = i64::from((prod >> 32) as i32) as u64;
                self.set_gpr_u64(word.rd(), lo);
            }
            special::DIV => {
                let (lo, hi) = signed_div32(self.gpr_i32(word.rs()), self.gpr_i32(word.rt()));
                self.lo = lo;
                self.hi = hi;
            }
            special::DIVU => {
                let (lo, hi) = unsigned_div32(self.gpr_u32(word.rs()), self.gpr_u32(word.rt()));
                self.lo = lo;
                self.hi = hi;
            }
            special::ADD => {
                if let Some(res) = self.gpr_i32(word.rs()).checked_add(self.gpr_i32(word.rt())) {
                    self.set_gpr_i32(word.rd(), res);
                } else {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::Overflow,
                        Level1Kind::General,
                        None,
                    );
                }
            }
            special::ADDU => {
                let res = self.gpr_i32(word.rs()).wrapping_add(self.gpr_i32(word.rt()));
                self.set_gpr_i32(word.rd(), res);
            }
            special::SUB => {
                if let Some(res) = self.gpr_i32(word.rs()).checked_sub(self.gpr_i32(word.rt())) {
                    self.set_gpr_i32(word.rd(), res);
                } else {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::Overflow,
                        Level1Kind::General,
                        None,
                    );
                }
            }
            special::SUBU => {
                let res = self.gpr_i32(word.rs()).wrapping_sub(self.gpr_i32(word.rt()));
                self.set_gpr_i32(word.rd(), res);
            }
            special::AND => {
                let res = self.gpr_u64(word.rs()) & self.gpr_u64(word.rt());
                self.set_gpr_u64(word.rd(), res);
            }
            special::OR => {
                let res = self.gpr_u64(word.rs()) | self.gpr_u64(word.rt());
                self.set_gpr_u64(word.rd(), res);
            }
            special::XOR => {
                let res = self.gpr_u64(word.rs()) ^ self.gpr_u64(word.rt());
                self.set_gpr_u64(word.rd(), res);
            }
            special::NOR => {
                let res = !(self.gpr_u64(word.rs()) | self.gpr_u64(word.rt()));
                self.set_gpr_u64(word.rd(), res);
            }
            special::MFSA => {
                // TX79 Rev. 2.0 (p. B-17) and `ps2autotests` `97469ff`
                // `cpu/ee_simd/funnel.elf`: `SA` holds a 4-bit byte shift
                // amount (`0..=15`).
                self.set_gpr_u64(word.rd(), u64::from(self.sa & 0x0F));
            }
            special::MTSA => {
                // TX79 Rev. 2.0 (p. B-20) and `ps2autotests` `97469ff`
                // `cpu/ee_simd/funnel.elf`: masks `SA` to bits 3..0 (bytes).
                self.sa = self.gpr_u32(word.rs()) & 0x0F;
            }
            special::SLT => {
                let res = u64::from(self.gpr_i64(word.rs()) < self.gpr_i64(word.rt()));
                self.set_gpr_u64(word.rd(), res);
            }
            special::SLTU => {
                let res = u64::from(self.gpr_u64(word.rs()) < self.gpr_u64(word.rt()));
                self.set_gpr_u64(word.rd(), res);
            }
            special::DADD => {
                if let Some(res) = self.gpr_i64(word.rs()).checked_add(self.gpr_i64(word.rt())) {
                    self.set_gpr_u64(word.rd(), res as u64);
                } else {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::Overflow,
                        Level1Kind::General,
                        None,
                    );
                }
            }
            special::DADDU => {
                let res = self.gpr_u64(word.rs()).wrapping_add(self.gpr_u64(word.rt()));
                self.set_gpr_u64(word.rd(), res);
            }
            special::DSUB => {
                if let Some(res) = self.gpr_i64(word.rs()).checked_sub(self.gpr_i64(word.rt())) {
                    self.set_gpr_u64(word.rd(), res as u64);
                } else {
                    self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::Overflow,
                        Level1Kind::General,
                        None,
                    );
                }
            }
            special::DSUBU => {
                let res = self.gpr_u64(word.rs()).wrapping_sub(self.gpr_u64(word.rt()));
                self.set_gpr_u64(word.rd(), res);
            }
            special::TGE => {
                if self.gpr_i64(word.rs()) >= self.gpr_i64(word.rt()) {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            special::TGEU => {
                if self.gpr_u64(word.rs()) >= self.gpr_u64(word.rt()) {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            special::TLT => {
                if self.gpr_i64(word.rs()) < self.gpr_i64(word.rt()) {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            special::TLTU => {
                if self.gpr_u64(word.rs()) < self.gpr_u64(word.rt()) {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            special::TEQ => {
                if self.gpr_u64(word.rs()) == self.gpr_u64(word.rt()) {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            special::TNE => {
                if self.gpr_u64(word.rs()) != self.gpr_u64(word.rt()) {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            special::DSLL => {
                self.set_gpr_u64(word.rd(), self.gpr_u64(word.rt()) << word.sa());
            }
            special::DSRL => {
                self.set_gpr_u64(word.rd(), self.gpr_u64(word.rt()) >> word.sa());
            }
            special::DSRA => {
                self.set_gpr_u64(word.rd(), (self.gpr_i64(word.rt()) >> word.sa()) as u64);
            }
            special::DSLL32 => {
                self.set_gpr_u64(word.rd(), self.gpr_u64(word.rt()) << (word.sa() + 32));
            }
            special::DSRL32 => {
                self.set_gpr_u64(word.rd(), self.gpr_u64(word.rt()) >> (word.sa() + 32));
            }
            special::DSRA32 => {
                self.set_gpr_u64(word.rd(), (self.gpr_i64(word.rt()) >> (word.sa() + 32)) as u64);
            }
            _ => {
                self.raise_level1(
                    pc,
                    in_delay_slot,
                    ExcCode::ReservedInstruction,
                    Level1Kind::General,
                    None,
                );
            }
        }
        0
    }

    /// Executes an `op == 0x01` (`REGIMM`) instruction.
    fn exec_regimm(&mut self, word: Word, pc: u32, in_delay_slot: bool) -> Cost {
        match word.rt() {
            regimm::BLTZ => {
                let taken = self.gpr_i64(word.rs()) < 0;
                self.branch(taken, pc, word);
            }
            regimm::BGEZ => {
                let taken = self.gpr_i64(word.rs()) >= 0;
                self.branch(taken, pc, word);
            }
            regimm::BLTZL => {
                let taken = self.gpr_i64(word.rs()) < 0;
                self.branch_likely(taken, pc, word);
            }
            regimm::BGEZL => {
                let taken = self.gpr_i64(word.rs()) >= 0;
                self.branch_likely(taken, pc, word);
            }
            regimm::BLTZAL => {
                let taken = self.gpr_i64(word.rs()) < 0;
                self.set_gpr_i32(31, pc.wrapping_add(8) as i32);
                self.branch(taken, pc, word);
            }
            regimm::BGEZAL => {
                let taken = self.gpr_i64(word.rs()) >= 0;
                self.set_gpr_i32(31, pc.wrapping_add(8) as i32);
                self.branch(taken, pc, word);
            }
            regimm::BLTZALL => {
                let taken = self.gpr_i64(word.rs()) < 0;
                self.set_gpr_i32(31, pc.wrapping_add(8) as i32);
                self.branch_likely(taken, pc, word);
            }
            regimm::BGEZALL => {
                let taken = self.gpr_i64(word.rs()) >= 0;
                self.set_gpr_i32(31, pc.wrapping_add(8) as i32);
                self.branch_likely(taken, pc, word);
            }
            regimm::TGEI => {
                if self.gpr_i64(word.rs()) >= word.simm64() {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            regimm::TGEIU => {
                if self.gpr_u64(word.rs()) >= (word.simm64() as u64) {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            regimm::TLTI => {
                if self.gpr_i64(word.rs()) < word.simm64() {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            regimm::TLTIU => {
                if self.gpr_u64(word.rs()) < (word.simm64() as u64) {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            regimm::TEQI => {
                if self.gpr_u64(word.rs()) == (word.simm64() as u64) {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            regimm::TNEI => {
                if self.gpr_u64(word.rs()) != (word.simm64() as u64) {
                    self.raise_level1(pc, in_delay_slot, ExcCode::Trap, Level1Kind::General, None);
                }
            }
            regimm::MTSAB => {
                // TX79 Rev. 2.0, Appendix B, p. B-21; `ps2autotests` `97469ff`
                // `cpu/ee_simd/funnel.elf`: `SA` stores byte count
                // `(GPR[rs][3..0] ^ imm[3..0])` (`0..=15`).
                self.sa = (self.gpr_u32(word.rs()) ^ u32::from(word.imm())) & 0x0F;
            }
            regimm::MTSAH => {
                // TX79 Rev. 2.0, Appendix B, p. B-22; `ps2autotests` `97469ff`
                // `cpu/ee_simd/funnel.elf`: `SA` stores byte count
                // `((GPR[rs][2..0] ^ imm[2..0]) * 2)` (`0, 2, ..., 14`).
                let halfs = (self.gpr_u32(word.rs()) ^ u32::from(word.imm())) & 0x07;
                self.sa = halfs * 2;
            }
            _ => {
                self.raise_level1(
                    pc,
                    in_delay_slot,
                    ExcCode::ReservedInstruction,
                    Level1Kind::General,
                    None,
                );
            }
        }
        0
    }

    /// Executes an `op == 0x10` (`COP0`) instruction.
    fn exec_cop0(&mut self, word: Word, pc: u32, in_delay_slot: bool) -> Cost {
        let fmt = word.rs();
        // `EI` / `DI` obey `Status.EDI` (ps2tek, "EE COP0 Exception Handling").
        if fmt == 0x10 && matches!(word.funct(), 0x38 | 0x39) {
            if self.cop0.ei_di_enabled() {
                if word.funct() == 0x38 {
                    self.cop0.status |= status::EIE;
                } else {
                    self.cop0.status &= !status::EIE;
                }
            }
            return 0;
        }

        if !self.cop0.coprocessor_usable(0) {
            self.raise_level1(
                pc,
                in_delay_slot,
                ExcCode::CoprocessorUnusable,
                Level1Kind::General,
                Some(0),
            );
            return 0;
        }

        match fmt {
            0x00 => {
                // MFC0 rt, rd (and MFPS/MFPC when rd == 25)
                let rd = word.rd() as u8;
                let val = if rd == crate::cop0::reg::PERF {
                    self.cop0.read_perf(word.funct())
                } else {
                    self.cop0.read_reg(rd)
                };
                self.set_gpr_i32(word.rt(), val as i32);
            }
            0x04 => {
                // MTC0 rt, rd (and MTPS/MTPC when rd == 25)
                let rd = word.rd() as u8;
                let val = self.gpr_u32(word.rt());
                if rd == crate::cop0::reg::PERF {
                    self.cop0.write_perf(word.funct(), val);
                } else {
                    self.cop0.write_reg(rd, val);
                }
            }
            0x08 => {
                // BC0
                let cond = self.cop0.cpcond0;
                match word.rt() {
                    0x00 => self.branch(!cond, pc, word),        // BC0F
                    0x01 => self.branch(cond, pc, word),         // BC0T
                    0x02 => self.branch_likely(!cond, pc, word), // BC0FL
                    0x03 => self.branch_likely(cond, pc, word),  // BC0TL
                    _ => self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::ReservedInstruction,
                        Level1Kind::General,
                        None,
                    ),
                }
            }
            0x10 => match word.funct() {
                0x01 => self.cop0.tlbr(),
                0x02 => {
                    self.cop0.tlbwi();
                    self.tlb_cache.invalidate();
                }
                0x06 => {
                    self.cop0.tlbwr();
                    self.tlb_cache.invalidate();
                }
                0x08 => self.cop0.tlbp(),
                0x18 => {
                    let target = self.cop0.eret();
                    self.pc = target;
                    self.next_pc = target.wrapping_add(4);
                    self.in_delay_slot = false;
                }
                _ => self.raise_level1(
                    pc,
                    in_delay_slot,
                    ExcCode::ReservedInstruction,
                    Level1Kind::General,
                    None,
                ),
            },
            _ => self.raise_level1(
                pc,
                in_delay_slot,
                ExcCode::ReservedInstruction,
                Level1Kind::General,
                None,
            ),
        }
        0
    }

    /// Executes an `op == 0x11` (`COP1`) instruction.
    fn exec_cop1(&mut self, word: Word, pc: u32, in_delay_slot: bool) -> Cost {
        if !self.cop0.coprocessor_usable(1) {
            self.raise_level1(
                pc,
                in_delay_slot,
                ExcCode::CoprocessorUnusable,
                Level1Kind::General,
                Some(1),
            );
            return 0;
        }

        let fmt = word.rs();
        let ft = word.rt();
        let fs = word.rd();
        let fd = word.sa() as usize;

        match fmt {
            0x00 => {
                // MFC1 rt, fs (sign-extended to 64 bits; MIPS IV Rev 3.2, `MFC1`).
                let val = self.cop1.fpr[fs];
                self.set_gpr_i32(ft, val as i32);
            }
            0x02 => {
                // CFC1 rt, fs
                let val = self.cop1.read_ctrl(fs as u8);
                self.set_gpr_i32(ft, val as i32);
            }
            0x04 => {
                // MTC1 rt, fs
                self.cop1.fpr[fs] = self.gpr_u32(ft);
            }
            0x06 => {
                // CTC1 rt, fs
                self.cop1.write_ctrl(fs as u8, self.gpr_u32(ft));
            }
            0x08 => {
                // BC1
                let cond = self.cop1.condition();
                match ft {
                    0x00 => self.branch_cop1(!cond, pc, word, in_delay_slot), // BC1F
                    0x01 => self.branch_cop1(cond, pc, word, in_delay_slot),  // BC1T
                    0x02 => self.branch_likely(!cond, pc, word),              // BC1FL
                    0x03 => self.branch_likely(cond, pc, word),               // BC1TL
                    _ => self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::ReservedInstruction,
                        Level1Kind::General,
                        None,
                    ),
                }
            }
            0x10 => {
                // FPU.S (ps2tek, "EE Instruction Decoding", FPU.S table).
                let a = self.cop1.fpr[fs];
                let b = self.cop1.fpr[ft];
                match word.funct() {
                    0x00 => {
                        let (res, ovf, udf) = cop1::add_with_flags(a, b);
                        self.cop1.fpr[fd] = res;
                        self.cop1.set_fmac_flags(ovf, udf);
                    }
                    0x01 => {
                        let (res, ovf, udf) = cop1::sub_with_flags(a, b);
                        self.cop1.fpr[fd] = res;
                        self.cop1.set_fmac_flags(ovf, udf);
                    }
                    0x02 => {
                        let (res, ovf, udf) = cop1::mul_with_flags(a, b);
                        self.cop1.fpr[fd] = res;
                        self.cop1.set_fmac_flags(ovf, udf);
                    }
                    0x03 => {
                        let (res, inv, div0) = cop1::div_with_flags(a, b);
                        self.cop1.fpr[fd] = res;
                        self.cop1.set_fdiv_flags(inv, div0);
                    }
                    0x04 => {
                        // `SQRT.S fd, ft` reads `ft` on the PS2 R5900
                        // (`ps2autotests` `97469ff` `cpu/ee_fpu/sqrt.elf`).
                        let (res, inv, div0) = cop1::sqrt_with_flags(b);
                        self.cop1.fpr[fd] = res;
                        self.cop1.set_fdiv_flags(inv, div0);
                    }
                    0x05 => self.cop1.fpr[fd] = cop1::abs(a),
                    0x06 => self.cop1.fpr[fd] = a,
                    0x07 => self.cop1.fpr[fd] = cop1::neg(a),
                    0x16 => {
                        // `RSQRT.S fd, fs, ft` computes `fs / sqrt(|ft|)` on
                        // the PS2 R5900 (`ps2autotests` `97469ff` `sqrt.elf`).
                        let (res, inv, div0) = cop1::rsqrt_with_flags(a, b);
                        self.cop1.fpr[fd] = res;
                        self.cop1.set_fdiv_flags(inv, div0);
                    }
                    0x18 => {
                        let (res, ovf, udf) = cop1::add_with_flags(a, b);
                        self.cop1.acc = res;
                        self.cop1.set_fmac_flags(ovf, udf);
                    }
                    0x19 => {
                        let (res, ovf, udf) = cop1::sub_with_flags(a, b);
                        self.cop1.acc = res;
                        self.cop1.set_fmac_flags(ovf, udf);
                    }
                    0x1A => {
                        let (res, ovf, udf) = cop1::mul_with_flags(a, b);
                        self.cop1.acc = res;
                        self.cop1.set_fmac_flags(ovf, udf);
                    }
                    0x1C => {
                        let (res, ovf, udf) = cop1::madd_with_flags(self.cop1.acc, a, b);
                        self.cop1.fpr[fd] = res;
                        self.cop1.set_fmac_flags(ovf, udf);
                    }
                    0x1D => {
                        let (res, ovf, udf) = cop1::msub_with_flags(self.cop1.acc, a, b);
                        self.cop1.fpr[fd] = res;
                        self.cop1.set_fmac_flags(ovf, udf);
                    }
                    0x1E => {
                        let (res, ovf, udf) = cop1::madd_with_flags(self.cop1.acc, a, b);
                        self.cop1.acc = res;
                        self.cop1.set_fmac_flags(ovf, udf);
                    }
                    0x1F => {
                        let (res, ovf, udf) = cop1::msub_with_flags(self.cop1.acc, a, b);
                        self.cop1.acc = res;
                        self.cop1.set_fmac_flags(ovf, udf);
                    }
                    0x24 => self.cop1.fpr[fd] = cop1::cvt_w_s(a),
                    0x28 => self.cop1.fpr[fd] = cop1::max(a, b),
                    0x29 => self.cop1.fpr[fd] = cop1::min(a, b),
                    0x30 => self.cop1.set_condition(false),
                    0x32 => self.cop1.set_condition(cop1::cmp_eq(a, b)),
                    0x34 => self.cop1.set_condition(cop1::cmp_lt(a, b)),
                    0x36 => self.cop1.set_condition(cop1::cmp_le(a, b)),
                    _ => self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::ReservedInstruction,
                        Level1Kind::General,
                        None,
                    ),
                }
            }
            0x14 => {
                // FPU.W (ps2tek, "EE Instruction Decoding", FPU.W table).
                match word.funct() {
                    0x20 => self.cop1.fpr[fd] = cop1::cvt_s_w(self.cop1.fpr[fs]),
                    _ => self.raise_level1(
                        pc,
                        in_delay_slot,
                        ExcCode::ReservedInstruction,
                        Level1Kind::General,
                        None,
                    ),
                }
            }
            _ => self.raise_level1(
                pc,
                in_delay_slot,
                ExcCode::ReservedInstruction,
                Level1Kind::General,
                None,
            ),
        }
        0
    }

    /// Executes an `op == 0x2F` (`CACHE`) instruction across all 20 sub-opcodes
    /// defined in Toshiba *TX System RISC: TX79 Core Architecture* (Rev. 2.0,
    /// Appendix C, Table C-1, pp. C-6..C-13: 7 I-Cache, 4 BTAC, 9 D-Cache).
    ///
    /// Cache instructions execute regardless of `Config.ICE` and `Config.DCE`
    /// (TX79 Rev. 2.0, p. C-9). Index sub-operations select way via `VA[0]` and
    /// do not raise TLB exceptions; Hit and Fill sub-operations translate `VA`
    /// via the MMU (never raising TLB Modified; TX79 Rev. 2.0, p. C-8).
    fn exec_cache(
        &mut self,
        word: Word,
        pc: u32,
        in_delay_slot: bool,
        bus: &mut impl EeBus,
    ) -> Cost {
        if !self.cop0.coprocessor_usable(0) {
            self.raise_level1(
                pc,
                in_delay_slot,
                ExcCode::CoprocessorUnusable,
                Level1Kind::General,
                Some(0),
            );
            return 0;
        }

        let vaddr = self.gpr_u32(word.rs()).wrapping_add(word.simm() as u32);
        let way = (vaddr & 1) as usize;
        let icache_line = ((vaddr >> 6) & 0x7F) as usize;
        let dcache_line = ((vaddr >> 6) & 0x3F) as usize;

        match word.rt() as u8 {
            // I-Cache index sub-operations (TX79 Rev. 2.0, Table C-1, pp. C-9..C-10).
            0x00 => {
                // IXLTG: Index Load Tag (I)
                self.cop0.tag_lo = self.caches.icache_index_load_tag(icache_line, way);
                0
            }
            0x01 => {
                // IXLDT: Index Load Data (I)
                self.cop0.tag_lo = self.caches.icache_index_load_data(vaddr, way);
                0
            }
            0x04 => {
                // IXSTG: Index Store Tag (I)
                self.caches.icache_index_store_tag(icache_line, way, self.cop0.tag_lo);
                0
            }
            0x05 => {
                // IXSDT: Index Store Data (I)
                self.caches.icache_index_store_data(vaddr, way, self.cop0.tag_lo);
                0
            }
            0x07 => {
                // IXIN: Index Invalidate (I)
                self.caches.icache_index_invalidate(icache_line, way);
                0
            }
            // BTAC sub-operations (BXLBT, BXSBT, BHINBT, BFH): the interpreter
            // has no branch target address cache state to flush.
            0x02 | 0x06 | 0x0A | 0x0C => 0,

            // I-Cache hit / fill sub-operations (require address translation).
            0x0B | 0x0E => match self.cop0.translate(vaddr, AccessKind::Load) {
                Ok(Translation::Physical { phys, .. }) => {
                    if word.rt() == 0x0B {
                        // IHIN: Hit Invalidate (I). Does not modify Status.CH
                        // (TX79 Rev. 2.0, Table 4-12, p. 4-17).
                        self.caches.icache_hit_invalidate(vaddr, phys);
                        0
                    } else {
                        // IFL: Fill (I)
                        self.caches.icache_fill(vaddr, phys, self.at, bus)
                    }
                }
                Ok(Translation::Scratchpad { .. }) => 0,
                Err(fault) => {
                    self.cop0.record_bad_vaddr(vaddr, fault.is_tlb);
                    self.raise_level1(pc, in_delay_slot, fault.code, fault.kind, None);
                    0
                }
            },

            // D-Cache index sub-operations (TX79 Rev. 2.0, Table C-1, pp. C-11..C-12).
            0x10 => {
                // DXLTG: Index Load Tag (D)
                self.cop0.tag_lo = self.caches.dcache_index_load_tag(dcache_line, way);
                0
            }
            0x11 => {
                // DXLDT: Index Load Data (D)
                self.cop0.tag_lo = self.caches.dcache_index_load_data(vaddr, way);
                0
            }
            0x12 => {
                // DXSTG: Index Store Tag (D)
                self.caches.dcache_index_store_tag(dcache_line, way, self.cop0.tag_lo);
                0
            }
            0x13 => {
                // DXSDT: Index Store Data (D)
                self.caches.dcache_index_store_data(vaddr, way, self.cop0.tag_lo);
                0
            }
            0x14 => {
                // DXWBIN: Index Writeback Invalidate (D)
                self.caches.dcache_index_invalidate(dcache_line, way, true, self.at, bus)
            }
            0x16 => {
                // DXIN: Index Invalidate (D)
                self.caches.dcache_index_invalidate(dcache_line, way, false, self.at, bus)
            }

            // D-Cache hit sub-operations (require address translation; update Status.CH).
            0x18 | 0x1A | 0x1C => match self.cop0.translate(vaddr, AccessKind::Load) {
                Ok(Translation::Physical { phys, .. }) => {
                    let (writeback, invalidate) = match word.rt() {
                        0x18 => (true, true),  // DHWBIN
                        0x1A => (false, true), // DHIN
                        _ => (true, false),    // DHWOIN
                    };
                    let (hit, cost) =
                        self.caches.dcache_hit_op(vaddr, phys, writeback, invalidate, self.at, bus);
                    self.cop0.set_cache_hit(hit);
                    cost
                }
                Ok(Translation::Scratchpad { .. }) => {
                    self.cop0.set_cache_hit(false);
                    0
                }
                Err(fault) => {
                    self.cop0.record_bad_vaddr(vaddr, fault.is_tlb);
                    self.raise_level1(pc, in_delay_slot, fault.code, fault.kind, None);
                    0
                }
            },

            // Undefined op encodings (TX79 Rev. 2.0, p. C-6: undefined; treated as NOP).
            _ => 0,
        }
    }
}
