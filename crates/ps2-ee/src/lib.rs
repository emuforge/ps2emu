//! The Emotion Engine's processor: the R5900 core, its COP0 (exceptions,
//! the TLB, caches and timer) and its COP1 (the single-precision FPU).
//!
//! It leads the machine: its cycle is the time base ([`ps2_types::clock`]),
//! and it runs until the core's one deadline ([`ps2_types::sched::Deadline`]).
//! It turns virtual addresses into physical ones through its MIPS segments and
//! 48-entry TLB, and reaches memory and devices only through
//! [`ps2_types::bus::EeBus`]; scratchpad accesses (`EntryLo0.S == 1`) go
//! through [`ps2_types::bus::EeBus::scratchpad`].
//!
//! Sources: ps2tek at commit `1c9166066c3ab9ad089a4d12088acaa9476df4b6` (for
//! facts only, under the caveat in `ATTRIBUTION.md`), the MIPS IV Instruction
//! Set (Revision 3.2), the MIPS R4000 Microprocessor User's Manual (2nd
//! Edition), and Toshiba's public *TX System RISC: TX79 Core Architecture*
//! (Rev. 2.0, for facts only). Remaining PS2-specific nuances (COP1 LSB
//! rounding quirk, `0/0` / negative `SQRT.S`, exact R5900 `PRId` revision byte,
//! and per-instruction/dual-issue timing) are marked "not known" in code and
//! `docs/hw/ee.md`.
#![forbid(unsafe_code)]

pub mod cache;
pub mod cop0;
pub mod cop1;
pub mod decode;
mod exec;
pub mod mmi;
pub mod reg;

use forge_state::{StateIo, state_struct};
use ps2_types::Cycle;
use ps2_types::sched::Timed;

use crate::cache::Caches;
use crate::cop0::Cop0;
use crate::cop1::Cop1;
use crate::reg::Reg128;

pub use exec::{NoopObserver, StepObserver};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"EE  ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// Where the processor starts after a reset: the MIPS reset vector, which
/// ps2tek ("Memory Map") places in the BIOS ROM, uncached.
pub const RESET_VECTOR: u32 = 0xBFC0_0000;

/// The physical address of an address in kseg0 or kseg1: its low 29 bits
/// (ps2tek, "Memory Map"). Other segments go through the TLB.
#[must_use]
pub const fn kseg_physical(addr: u32) -> u32 {
    addr & 0x1FFF_FFFF
}

/// Number of direct-mapped 4 KB page slots in [`TlbCache`].
const TLB_CACHE_LEN: usize = 256;
const TLB_FLAG_SCRATCHPAD: u8 = 1 << 0;
const TLB_FLAG_WRITABLE: u8 = 1 << 1;
const TLB_CACHE_UNCACHED: u8 = 0 << 2;
const TLB_CACHE_CACHED: u8 = 1 << 2;
const TLB_CACHE_UCAB: u8 = 2 << 2;
const TLB_CACHE_MASK: u8 = 0b11 << 2;

#[derive(Clone, Copy, Debug, Default)]
struct TlbCacheEntry {
    epoch: u32,
    vpage: u32,
    phys_base: u32,
    flags: u8,
}

/// Non-serialized 256-entry direct-mapped 4 KB software TLB cache for hot
/// `kuseg` translations, invalidated in O(1) via an epoch counter.
#[derive(Clone, Debug)]
pub(crate) struct TlbCache {
    epoch: u32,
    ctx_key: u64,
    entries: [TlbCacheEntry; TLB_CACHE_LEN],
}

impl Default for TlbCache {
    fn default() -> Self {
        Self { epoch: 1, ctx_key: u64::MAX, entries: [TlbCacheEntry::default(); TLB_CACHE_LEN] }
    }
}

impl PartialEq for TlbCache {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for TlbCache {}

impl TlbCache {
    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.entries.fill(TlbCacheEntry::default());
            self.epoch = 1;
        }
        self.ctx_key = u64::MAX;
    }

    #[inline]
    fn sync_ctx(&mut self, ctx_key: u64) {
        if self.ctx_key != ctx_key {
            self.epoch = self.epoch.wrapping_add(1);
            if self.epoch == 0 {
                self.entries.fill(TlbCacheEntry::default());
                self.epoch = 1;
            }
            self.ctx_key = ctx_key;
        }
    }

    #[inline]
    pub(crate) fn lookup(
        &mut self,
        vaddr: u32,
        ctx_key: u64,
        is_store: bool,
    ) -> Option<cop0::Translation> {
        self.sync_ctx(ctx_key);
        let vpage = vaddr >> 12;
        let e = self.entries[(vpage as usize) & (TLB_CACHE_LEN - 1)];
        if e.epoch == self.epoch
            && e.vpage == vpage
            && (!is_store || (e.flags & TLB_FLAG_WRITABLE) != 0)
        {
            if (e.flags & TLB_FLAG_SCRATCHPAD) != 0 {
                return Some(cop0::Translation::Scratchpad {
                    offset: vaddr & (ps2_types::map::SCRATCHPAD_LEN - 1),
                });
            }
            let cache = match e.flags & TLB_CACHE_MASK {
                TLB_CACHE_CACHED => cop0::CacheMode::Cached,
                TLB_CACHE_UCAB => cop0::CacheMode::UncachedAccelerated,
                _ => cop0::CacheMode::Uncached,
            };
            return Some(cop0::Translation::Physical {
                phys: e.phys_base | (vaddr & 0x0FFF),
                cache,
            });
        }
        None
    }

    #[inline]
    pub(crate) fn insert(
        &mut self,
        vaddr: u32,
        ctx_key: u64,
        target: cop0::Translation,
        writable: bool,
    ) {
        self.sync_ctx(ctx_key);
        let vpage = vaddr >> 12;
        let mut flags = if writable { TLB_FLAG_WRITABLE } else { 0 };
        let phys_base = match target {
            cop0::Translation::Scratchpad { .. } => {
                flags |= TLB_FLAG_SCRATCHPAD;
                0
            }
            cop0::Translation::Physical { phys, cache } => {
                flags |= match cache {
                    cop0::CacheMode::Cached => TLB_CACHE_CACHED,
                    cop0::CacheMode::UncachedAccelerated => TLB_CACHE_UCAB,
                    cop0::CacheMode::Uncached => TLB_CACHE_UNCACHED,
                };
                phys & !0x0FFF
            }
        };
        self.entries[(vpage as usize) & (TLB_CACHE_LEN - 1)] =
            TlbCacheEntry { epoch: self.epoch, vpage, phys_base, flags };
    }
}

/// Complete architectural state of the Emotion Engine processor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ee {
    /// Current time in EE cycles since power-on.
    pub at: Cycle,
    /// The address of the next instruction to execute.
    pub pc: u32,
    /// The address of the instruction following `pc` (branch target while in a
    /// branch delay slot).
    pub next_pc: u32,
    /// Whether the instruction at `pc` is executing in a branch delay slot.
    pub in_delay_slot: bool,
    /// 32 general-purpose registers of 128 bits (`gpr[0]` is hardwired to 0;
    /// ps2tek, "EE Registers").
    pub gpr: [Reg128; 32],
    /// Primary 64-bit multiply/divide `HI` register (ps2tek, "EE Registers").
    pub hi: u64,
    /// Primary 64-bit multiply/divide `LO` register (ps2tek, "EE Registers").
    pub lo: u64,
    /// Secondary 64-bit `HI1` register used by `MULT1`/`DIV1` (ps2tek, "EE Registers").
    pub hi1: u64,
    /// Secondary 64-bit `LO1` register used by `MULT1`/`DIV1` (ps2tek, "EE Registers").
    pub lo1: u64,
    /// Shift amount register `SA` used by `MFSA`/`MTSA`/`QFSRV` (ps2tek, "EE Registers").
    pub sa: u32,
    /// COP0 system control coprocessor (registers, TLB, timer).
    pub cop0: Cop0,
    /// COP1 single-precision floating-point unit.
    pub cop1: Cop1,
    /// Visible 16 KB instruction cache and 8 KB data cache.
    pub caches: Caches,
    /// Derived 4 KB software TLB cache (never serialized).
    pub(crate) tlb_cache: TlbCache,
}

state_struct!(
    Ee { at, pc, next_pc, in_delay_slot, gpr, hi, lo, hi1, lo1, sa, cop0, cop1, caches }
    skip { tlb_cache }
);

impl Default for Ee {
    fn default() -> Self {
        Self::new()
    }
}

impl Ee {
    /// Creates an Emotion Engine processor in its power-on reset state
    /// (`pc = RESET_VECTOR`, `Status.BEV = 1`, `Status.ERL = 1`, `Random = 47`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            at: 0,
            pc: RESET_VECTOR,
            next_pc: RESET_VECTOR.wrapping_add(4),
            in_delay_slot: false,
            gpr: [Reg128::ZERO; 32],
            hi: 0,
            lo: 0,
            hi1: 0,
            lo1: 0,
            sa: 0,
            cop0: Cop0::new(),
            cop1: Cop1::default(),
            caches: Caches::new(),
            tlb_cache: TlbCache::default(),
        }
    }

    /// Invalidates the derived software TLB cache (must be called after
    /// external direct writes to `cop0.tlb`).
    #[inline]
    pub fn invalidate_tlb_cache(&mut self) {
        self.tlb_cache.invalidate();
    }

    /// Resets the processor to power-on state without reallocating cache buffers.
    pub fn reset(&mut self) {
        self.at = 0;
        self.pc = RESET_VECTOR;
        self.next_pc = RESET_VECTOR.wrapping_add(4);
        self.in_delay_slot = false;
        self.gpr = [Reg128::ZERO; 32];
        self.hi = 0;
        self.lo = 0;
        self.hi1 = 0;
        self.lo1 = 0;
        self.sa = 0;
        self.cop0.reset();
        self.cop1.reset();
        self.caches.reset();
        self.tlb_cache.invalidate();
    }

    /// Returns the earliest EE cycle at which the COP0 `Count`/`Compare` timer
    /// will next raise an interrupt (or [`ps2_types::sched::NEVER`] if already
    /// pending).
    #[must_use]
    pub fn next_timer_event(&self) -> Cycle {
        self.cop0.timer.next_event()
    }

    /// Saves or loads the processor's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| {
            io.io(self);
            if io.loading() {
                self.gpr[0] = Reg128::ZERO;
                self.caches.normalize_after_load();
                self.tlb_cache.invalidate();
            }
        });
    }
}

#[cfg(test)]
mod tests;
