//! The CD and DVD drive and its controller, on the I/O processor's bus.
//!
//! It gives sectors to the I/O processor's DMA channel 3
//! ([`ps2_types::dma::IopDmaPeer`], [`ps2_types::dma::IopChannel::Cdvd`]) and
//! raises [`ps2_types::irq::IopIrq::Cdvd`]. Discs are read through forge's
//! `forge-disc`; their sectors and file systems are ECMA-130, ECMA-119,
//! ECMA-267 and ECMA-167's.
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here. The registers are ps2tek's ("CDVD I/O Ports"). How long a read or a seek
//! takes is in `docs/hw/cdvd.md`, with what ps2tek says it rests on.
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"CDVD";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// The first of the drive's registers, as the I/O processor sees them.
pub const BASE: u32 = 0x1F40_2004;

/// The drive's state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cdvd {
    /// The cycle the drive has caught up to.
    pub at: u64,
    /// The N command register (1F402004h).
    pub n_command: u8,
    /// `I_STAT` (1F402008h).
    pub i_stat: u8,
    /// The drive's status (1F40200Ah).
    pub status: u8,
    /// Its sticky copy (1F40200Bh).
    pub sticky_status: u8,
    /// The disc's type (1F40200Fh).
    pub disc_type: u8,
    /// The S command register (1F402016h).
    pub s_command: u8,
}

state_struct!(Cdvd { at, n_command, i_stat, status, sticky_status, disc_type, s_command });

impl Cdvd {
    /// Saves or loads the drive's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_the_drive_is_pinned() {
        let mut io = StateIo::probe();
        Cdvd::default().state_section(&mut io);
        assert_eq!(io.shape(), "CDVDv1{8,1,1,1,1,1,1,}");
    }
}
