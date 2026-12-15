//! The two VIFs, which unpack what the DMAC brings into the vector units'
//! memories and start their programs.
//!
//! VIF0 feeds VU0 and VIF1 feeds VU1, as ps2tek implies without saying it
//! ("Vector Interface (VIF)"); VIF1 also sends to the GIF's PATH2 with
//! `DIRECT` and `DIRECTHL` (ps2tek, "VIF Commands"). Each takes data from its
//! DMA channel ([`ps2_types::dma::EeChannel::Vif0`], `Vif1`) as a
//! [`ps2_types::dma::DmaPeer`]; its FIFO filling up is what holds the channel up.
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here.
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"VIF ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// VIF0's FIFO holds at most 8 quadwords (ps2tek, `VIF0_STAT.FQC`).
pub const VIF0_FIFO_QWORDS: usize = 8;
/// VIF1's FIFO holds at most 16 quadwords (ps2tek, `VIF1_STAT.FQC`).
pub const VIF1_FIFO_QWORDS: usize = 16;

/// One VIF.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vif {
    /// The cycle the VIF has caught up to.
    pub at: u64,
    /// `VIFn_STAT`.
    pub stat: u32,
}

state_struct!(Vif { at, stat });

/// Both VIFs, saved in one section.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vifs {
    /// VIF0.
    pub vif0: Vif,
    /// VIF1.
    pub vif1: Vif,
}

state_struct!(Vifs { vif0, vif1 });

impl Vifs {
    /// Saves or loads the VIFs' section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_the_vifs_is_pinned() {
        let mut io = StateIo::probe();
        Vifs::default().state_section(&mut io);
        assert_eq!(io.shape(), "VIF v1{8,4,8,4,}");
    }
}
