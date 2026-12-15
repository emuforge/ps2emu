//! SIO2: the serial interface to the controllers, memory cards and the
//! multitap, on the I/O processor's bus.
//!
//! It moves data with the I/O processor's DMA channels 11 and 12
//! ([`ps2_types::dma::IopDmaPeer`]) and raises
//! [`ps2_types::irq::IopIrq::Sio2`].
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here. The registers are ps2tek's ("I/O Maps", "SIO2 Registers").
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"SIO2";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// The first of SIO2's registers (`SEND3`), as the I/O processor sees them.
pub const BASE: u32 = 0x1F80_8200;

/// SIO2's state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sio2 {
    /// The cycle SIO2 has caught up to.
    pub at: u64,
    /// `SEND3`: 16 words at 1F808200h.
    pub send3: [u32; 16],
    /// `CTRL` (1F808268h).
    pub ctrl: u32,
    /// `RECV1`, `RECV2` and `RECV3` (1F80826Ch, 1F808270h and 1F808274h).
    pub recv: [u32; 3],
}

state_struct!(Sio2 { at, send3, ctrl, recv });

impl Sio2 {
    /// Saves or loads SIO2's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_sio2_is_pinned() {
        let mut io = StateIo::probe();
        Sio2::default().state_section(&mut io);
        assert_eq!(io.shape(), format!("SIO2v1{{8,{}}}", "4,".repeat(20)));
    }
}
