//! I/O processor interrupt controller (`I_STAT`, `I_MASK`, `I_CTRL`).
//!
//! Register offsets and semantics are from ps2tek, "IOP Interrupts":
//! - `1F80_1070h` `I_STAT`: read status (1 = raised); write 0 to clear a bit,
//!   1 has no effect.
//! - `1F80_1074h` `I_MASK`: read/write mask (1 = enabled, 0 = disabled).
//! - `1F80_1078h` `I_CTRL`: bit 0 globally enables interrupts; reading returns
//!   bit 0 and atomically clears it to 0.
//! - Bits 0..=25 correspond to [`ps2_types::irq::IopIrq`]; bits 26..=31 are
//!   unused.

use ps2_types::irq::{IopIrq, Lines};

/// Valid interrupt line mask: bits 0..=25 (ps2tek, "IOP Interrupts").
pub const IRQ_VALID_MASK: u32 = (1 << 26) - 1;

/// Offsets from [`crate::INTC_BASE`] (`0x1F80_1070`).
pub const OFFSET_I_STAT: u32 = 0x0;
/// `I_MASK` offset from [`crate::INTC_BASE`].
pub const OFFSET_I_MASK: u32 = 0x4;
/// `I_CTRL` offset from [`crate::INTC_BASE`].
pub const OFFSET_I_CTRL: u32 = 0x8;

/// Latches any externally raised lines into `i_stat` and clears `raised`.
#[inline]
pub fn latch_raised(i_stat: &mut u32, raised: &mut u32) {
    let mut lines = Lines(*raised);
    let pending = lines.take() & IRQ_VALID_MASK;
    *raised = lines.0;
    *i_stat |= pending;
}

/// Raises a single [`IopIrq`] line directly in `i_stat`.
#[inline]
pub const fn raise_line(i_stat: &mut u32, line: IopIrq) {
    *i_stat |= 1 << (line as u32);
}

/// Returns `true` when an unmasked interrupt is active and `I_CTRL.0 == 1`.
///
/// Per ps2tek, "IOP Interrupts": `I_CTRL && (I_STAT & I_MASK)`.
/// Note: ps2tek writes `COP0.Cause:8` here (the same discrepancy as its EE
/// INTC chapter); MIPS I / R3000A places the first hardware interrupt input at
/// `Cause.IP2` (bit 10), which `forge-r3000` drives via `Bus::irq_pending`.
#[inline]
#[must_use]
pub const fn irq_pending(i_stat: u32, i_mask: u32, i_ctrl: u32) -> bool {
    (i_ctrl & 1) != 0 && (i_stat & i_mask & IRQ_VALID_MASK) != 0
}

/// Reads an INTC register at byte offset `offset` from `0x1F80_1070`.
///
/// Reading `I_CTRL` (`+8h`) returns bit 0 and clears `I_CTRL` to 0
/// (ps2tek, "IOP Interrupts").
#[inline]
pub fn read32(i_stat: u32, i_mask: u32, i_ctrl: &mut u32, offset: u32) -> u32 {
    match offset {
        OFFSET_I_STAT => i_stat & IRQ_VALID_MASK,
        OFFSET_I_MASK => i_mask & IRQ_VALID_MASK,
        OFFSET_I_CTRL => {
            let old = *i_ctrl & 1;
            *i_ctrl = 0;
            old
        }
        _ => 0,
    }
}

/// Writes an INTC register at byte offset `offset` from `0x1F80_1070`.
///
/// Writing `I_STAT` clears bits that are 0 in `value` and leaves bits that are
/// 1 unchanged (ps2tek, "IOP Interrupts").
#[inline]
pub fn write32(i_stat: &mut u32, i_mask: &mut u32, i_ctrl: &mut u32, offset: u32, value: u32) {
    match offset {
        OFFSET_I_STAT => *i_stat &= value & IRQ_VALID_MASK,
        OFFSET_I_MASK => *i_mask = value & IRQ_VALID_MASK,
        OFFSET_I_CTRL => *i_ctrl = value & 1,
        _ => {}
    }
}
