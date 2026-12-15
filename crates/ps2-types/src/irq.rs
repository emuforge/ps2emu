//! Interrupt lines.
//!
//! A part raises a line by setting it in a [`Lines`] that the core gives it; the
//! interrupt controller takes what was raised when it catches up and sets its
//! status bits. Lines are edges, not levels: ps2tek says so of the EE's timers
//! ("EE Timers"), and each part's page in `docs/hw/` says what it rests on for
//! its own.
//!
//! On the Emotion Engine, the interrupt controller drives the processor's INT0
//! and the DMAC its INT1 (ps2tek, "DMAC Interrupts"). Which bits of COP0's
//! Status and Cause they are is in `docs/hw/ee.md`, as ps2tek gives two answers.

/// A line of the Emotion Engine's interrupt controller, by its bit in
/// `INTC_STAT` (ps2tek, "EE Interrupt Controller (INTC)").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EeIrq {
    /// The GS.
    Gs = 0,
    /// SBUS, from the I/O processor's side.
    Sbus = 1,
    /// Vertical blank starts.
    VblankStart = 2,
    /// Vertical blank ends.
    VblankEnd = 3,
    /// VIF0.
    Vif0 = 4,
    /// VIF1.
    Vif1 = 5,
    /// VU0.
    Vu0 = 6,
    /// VU1.
    Vu1 = 7,
    /// The IPU.
    Ipu = 8,
    /// Timer 0.
    Timer0 = 9,
    /// Timer 1.
    Timer1 = 10,
    /// Timer 2.
    Timer2 = 11,
    /// Timer 3.
    Timer3 = 12,
    /// SFIFO.
    Sfifo = 13,
    /// VU0's watchdog.
    Vu0Watchdog = 14,
}

/// A line of the I/O processor's interrupt controller, by its bit in `I_STAT`
/// (ps2tek, "IOP Interrupts"). Lines that it names with a
/// question mark are named here for their bit only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IopIrq {
    /// Vertical blank starts.
    VblankStart = 0,
    /// The GPU (PlayStation mode).
    Gpu = 1,
    /// The CD and DVD drive.
    Cdvd = 2,
    /// DMA.
    Dma = 3,
    /// Timer 0.
    Timer0 = 4,
    /// Timer 1.
    Timer1 = 5,
    /// Timer 2.
    Timer2 = 6,
    /// SIO0.
    Sio0 = 7,
    /// SIO1.
    Sio1 = 8,
    /// SPU2.
    Spu2 = 9,
    /// PIO.
    Pio = 10,
    /// Vertical blank ends.
    VblankEnd = 11,
    /// Bit 12; ps2tek: "DVD?".
    Bit12 = 12,
    /// PCMCIA.
    Pcmcia = 13,
    /// Timer 3.
    Timer3 = 14,
    /// Timer 4.
    Timer4 = 15,
    /// Timer 5.
    Timer5 = 16,
    /// SIO2.
    Sio2 = 17,
    /// Bit 18; ps2tek: "HTR0?".
    Bit18 = 18,
    /// Bit 19; ps2tek: "HTR1?".
    Bit19 = 19,
    /// Bit 20; ps2tek: "HTR2?".
    Bit20 = 20,
    /// Bit 21; ps2tek: "HTR3?".
    Bit21 = 21,
    /// USB.
    Usb = 22,
    /// Bit 23; ps2tek: "EXTR?".
    Bit23 = 23,
    /// FWRE.
    Fwre = 24,
    /// Bit 25; ps2tek: "FDMA?".
    Bit25 = 25,
}

/// Interrupt lines raised since the controller last took them, one bit each.
///
/// Plain data, so that it is saved with the part that holds it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lines(pub u32);

impl Lines {
    /// Raises a line of the Emotion Engine's controller.
    pub const fn raise_ee(&mut self, line: EeIrq) {
        self.0 |= 1 << line as u32;
    }

    /// Raises a line of the I/O processor's controller.
    pub const fn raise_iop(&mut self, line: IopIrq) {
        self.0 |= 1 << line as u32;
    }

    /// The lines raised, which are then cleared.
    #[must_use]
    pub const fn take(&mut self) -> u32 {
        let lines = self.0;
        self.0 = 0;
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_raised_line_is_taken_once() {
        let mut lines = Lines::default();
        lines.raise_ee(EeIrq::Timer0);
        lines.raise_ee(EeIrq::VblankStart);
        assert_eq!(lines.take(), (1 << 9) | (1 << 2));
        assert_eq!(lines.take(), 0);
    }
}
