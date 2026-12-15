//! The SIF, between the Emotion Engine and the I/O processor: its FIFOs, which
//! the two DMA controllers fill and empty, and the mailbox registers that both
//! sides read.
//!
//! On the EE's side SIF0, SIF1 and SIF2 are DMA channels 5, 6 and 7; on the I/O
//! processor's they are 9, 10 and 2 (ps2tek, "SIF DMA"). The SIF is a
//! [`ps2_types::dma::DmaPeer`] to the first and an
//! [`ps2_types::dma::IopDmaPeer`] to the second, so neither DMA controller
//! reaches into the other. Its registers are a [`ps2_types::bus::Device`] on
//! both buses, at the same offsets ([`Register`]). Time is the EE's on both
//! sides.
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here. Not known: how much each FIFO holds (ps2tek does not say) and which
//! interrupt the EE gets when; `docs/hw/sif.md` says what would settle them.
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};
use ps2_types::dma::{EeChannel, IopChannel};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"SIF ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// The SIF's registers as the EE sees them (ps2tek, "SIF Registers").
pub const EE_BASE: u32 = 0x1000_F200;
/// The SIF's registers as the I/O processor sees them.
pub const IOP_BASE: u32 = 0x1D00_0000;

/// One of the SIF's three ways through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Port {
    /// From the I/O processor to the EE.
    Sif0,
    /// From the EE to the I/O processor.
    Sif1,
    /// Either way: PlayStation mode and debugging.
    Sif2,
}

impl Port {
    /// The EE's DMA channel at this port.
    #[must_use]
    pub const fn ee_channel(self) -> EeChannel {
        match self {
            Self::Sif0 => EeChannel::Sif0,
            Self::Sif1 => EeChannel::Sif1,
            Self::Sif2 => EeChannel::Sif2,
        }
    }

    /// The I/O processor's DMA channel at this port.
    #[must_use]
    pub const fn iop_channel(self) -> IopChannel {
        match self {
            Self::Sif0 => IopChannel::Sif0,
            Self::Sif1 => IopChannel::Sif1,
            Self::Sif2 => IopChannel::Sif2,
        }
    }
}

/// A register, by its offset from either side's base (ps2tek, "SIF Registers").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Register {
    /// `MSCOM`: only the EE writes it.
    Mscom = 0x00,
    /// `SMCOM`: only the I/O processor writes it.
    Smcom = 0x10,
    /// `MSFLG`: the I/O processor writes to clear bits.
    Msflg = 0x20,
    /// `SMFLG`: the EE writes to clear bits.
    Smflg = 0x30,
    /// `CTRL`.
    Ctrl = 0x40,
    /// `BD6`: nothing is known of it.
    Bd6 = 0x60,
}

/// The SIF's state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs, reason = "each register field is the register of that name")]
pub struct Sif {
    /// The cycle the SIF has caught up to.
    pub at: u64,
    pub mscom: u32,
    pub smcom: u32,
    pub msflg: u32,
    pub smflg: u32,
    pub ctrl: u32,
    pub bd6: u32,
}

state_struct!(Sif { at, mscom, smcom, msflg, smflg, ctrl, bd6 });

impl Sif {
    /// Saves or loads the SIF's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_the_sif_is_pinned() {
        let mut io = StateIo::probe();
        Sif::default().state_section(&mut io);
        assert_eq!(io.shape(), format!("SIF v1{{8,{}}}", "4,".repeat(6)));
    }

    #[test]
    fn the_sif_ports_meet_the_documented_channels() {
        assert_eq!(Port::Sif0.ee_channel() as u8, 5);
        assert_eq!(Port::Sif1.ee_channel() as u8, 6);
        assert_eq!(Port::Sif2.ee_channel() as u8, 7);
        assert_eq!(Port::Sif0.iop_channel() as u8, 9);
        assert_eq!(Port::Sif1.iop_channel() as u8, 10);
        assert_eq!(Port::Sif2.iop_channel() as u8, 2);
    }
}
