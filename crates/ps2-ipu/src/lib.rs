//! The image processing unit, which decodes MPEG pictures for the EE.
//!
//! It takes the bit stream from DMA channel 4 and gives pictures to channel 3
//! ([`ps2_types::dma::EeChannel::IpuTo`], `IpuFrom`), both as a
//! [`ps2_types::dma::DmaPeer`]. Its registers are at
//! [`ps2_types::map::IoBlock::Ipu`], and its FIFOs at `IoBlock::IpuFifo`.
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here. The registers are ps2tek's ("I/O Maps", "IPU I/O Registers").
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"IPU ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// The IPU's state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ipu {
    /// The cycle the IPU has caught up to.
    pub at: u64,
    /// `IPU_CMD` (10002000h, 64 bits).
    pub cmd: u64,
    /// `IPU_CTRL` (10002010h).
    pub ctrl: u32,
    /// `IPU_BP` (10002020h).
    pub bp: u32,
    /// The top of the bit stream (10002030h, 64 bits).
    pub top: u64,
}

state_struct!(Ipu { at, cmd, ctrl, bp, top });

impl Ipu {
    /// Saves or loads the IPU's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_the_ipu_is_pinned() {
        let mut io = StateIo::probe();
        Ipu::default().state_section(&mut io);
        assert_eq!(io.shape(), "IPU v1{8,8,4,4,8,}");
    }
}
