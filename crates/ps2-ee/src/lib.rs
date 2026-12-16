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
mod mmi;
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
}

state_struct!(Ee { at, pc, next_pc, in_delay_slot, gpr, hi, lo, hi1, lo1, sa, cop0, cop1, caches });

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
        }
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
            }
        });
    }
}

#[cfg(test)]
mod tests;
