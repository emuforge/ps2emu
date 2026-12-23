//! The Emotion Engine's interrupt controller (INTC), which drives INT0.
//!
//! `INTC_STAT` sits at 1000F000h (+00h in [`ps2_types::map::IoBlock::Intc`])
//! and `INTC_MASK` at 1000F010h (+10h). Writing 1 bits to `INTC_STAT` clears
//! them; writing 1 bits to `INTC_MASK` toggles them. INT0 is asserted whenever
//! `(INTC_STAT & INTC_MASK) != 0` (ps2tek, "EE Interrupt Controller (INTC)"),
//! after a bus-to-EE propagation delay ([`INT0_PROPAGATION_CYCLES`]).
//!
//! Bits 0 through 14 are the 15 lines in [`EeIrq`]. Not known: whether bits
//! 15 through 31 are forced to 0 on hardware; they are masked to 0 here until
//! a hardware test settles them.

use ps2_types::Cycle;
use ps2_types::irq::{EeIrq, Lines};

/// Offset of `INTC_STAT` in [`ps2_types::map::IoBlock::Intc`] (1000F000h).
pub const INTC_STAT_OFFSET: u32 = 0x00;

/// Offset of `INTC_MASK` in [`ps2_types::map::IoBlock::Intc`] (1000F010h).
pub const INTC_MASK_OFFSET: u32 = 0x10;

/// Mask of the 15 documented interrupt lines, IRQ0 through IRQ14
/// (ps2tek, "EE Interrupt Controller (INTC)").
pub const INTC_LINES_MASK: u32 = 0x0000_7FFF;

/// Propagation delay in EE cycles (4 bus cycles = 8 EE cycles) between
/// `(INTC_STAT & INTC_MASK)` transitioning from 0 to non-zero and INT0 reaching
/// the Emotion Engine's `COP0.Cause.IP2` line.
///
/// On real PS2 silicon, INTC runs on the 147.456 MHz bus clock and INT0 crosses
/// bus-to-EE synchronizer/pipeline stages while an in-flight uncached load from
/// `INTC_STAT` completes. Modeling this 8-cycle window allows tight `INTC_STAT`
/// polling loops (such as Sony `libgraph` `sceGsSyncV(0)` alongside an active
/// `VBlankStart` INTC handler) to observe the raised `INTC_STAT` bit before the
/// kernel `8000_0200h` handler acknowledges it, while still firing INT0 before
/// the post-loop `INTC_STAT` write-1-to-clear.
pub const INT0_PROPAGATION_CYCLES: Cycle = 8;

/// Absorbs any pending lines from `raised` into `intc_stat` and clears `raised`.
pub const fn absorb_raised(intc_stat: &mut u32, raised: &mut u32) {
    let lines = *raised & INTC_LINES_MASK;
    *raised = 0;
    *intc_stat |= lines;
}

/// Raises a single EE interrupt line in `raised`.
pub const fn raise_line(raised: &mut u32, line: EeIrq) {
    *raised |= 1 << (line as u32);
}

/// Takes all raised EE lines from `lines` into `raised` and returns the taken bitmask.
pub const fn take_lines(raised: &mut u32, lines: &mut Lines) -> u32 {
    let taken = lines.take() & INTC_LINES_MASK;
    *raised |= taken;
    taken
}

/// Whether any unmasked interrupt line is currently active in INTC
/// (`((INTC_STAT | raised) & INTC_MASK) != 0`, ps2tek, "EE Interrupt Controller (INTC)").
#[must_use]
pub const fn raw_asserted(intc_stat: u32, intc_mask: u32, raised: u32) -> bool {
    (((intc_stat | raised) & INTC_LINES_MASK) & (intc_mask & INTC_LINES_MASK)) != 0
}

/// Whether the interrupt controller asserts INT0 to the EE at `at`, accounting
/// for the rising-edge propagation timestamp `assert_at`.
#[must_use]
pub const fn int0_asserted(
    intc_stat: u32,
    intc_mask: u32,
    raised: u32,
    at: Cycle,
    assert_at: Cycle,
) -> bool {
    raw_asserted(intc_stat, intc_mask, raised) && at >= assert_at
}

/// Reads a 32-bit register in [`ps2_types::map::IoBlock::Intc`].
///
/// Not known: what offsets other than 00h and 10h return; they return 0.
#[must_use]
pub const fn read32(intc_stat: u32, intc_mask: u32, offset: u32) -> u32 {
    match offset {
        INTC_STAT_OFFSET => intc_stat & INTC_LINES_MASK,
        INTC_MASK_OFFSET => intc_mask & INTC_LINES_MASK,
        _ => 0,
    }
}

/// Writes a 32-bit register in [`ps2_types::map::IoBlock::Intc`].
///
/// Writing 1 bits to `INTC_STAT` acknowledges (clears) them; writing 1 bits to
/// `INTC_MASK` reverses (toggles) them (ps2tek, "EE Interrupt Controller (INTC)").
pub const fn write32(intc_stat: &mut u32, intc_mask: &mut u32, offset: u32, value: u32) {
    match offset {
        INTC_STAT_OFFSET => *intc_stat &= !(value & INTC_LINES_MASK),
        INTC_MASK_OFFSET => *intc_mask ^= value & INTC_LINES_MASK,
        _ => {}
    }
}
