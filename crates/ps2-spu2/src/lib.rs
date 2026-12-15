//! SPU2, the sound processor: two cores of 24 voices each (ps2tek, "I/O
//! Maps"), and 2 MB of sound memory (ps2tek, "Memory Map").
//!
//! It sits on the I/O processor's bus at 1F900000h, core 1 400h after core 0
//! (ps2tek, "I/O Maps"), and moves data with the I/O processor's DMA channels 4 and 7
//! ([`ps2_types::dma::IopDmaPeer`]). It makes samples in its own clock domain
//! ([`SAMPLE_DOMAIN`]).
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here.
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};
use ps2_types::clock::Domain;

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"SPU2";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// Sound memory: 2 MB.
pub const RAM_LEN: usize = 2 << 20;

/// One sample per 6144 EE cycles: 48 kHz in the PlayStation 2's own mode
/// (ps2tek, "BIOS PlayStation Compatibility"), and 294,912,000 / 48,000 is exactly 6144.
pub const SAMPLE_DOMAIN: Domain = Domain { ee: 6144, own: 1 };

/// 44.1 kHz in PlayStation mode (ps2tek, the same section): 294,912,000 to 44,100 is 327,680 to 49.
pub const SAMPLE_DOMAIN_PS1: Domain = Domain { ee: 327_680, own: 49 };

/// SPU2's state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Spu2 {
    /// The cycle SPU2 has caught up to.
    pub at: u64,
    /// Its sound memory.
    pub ram: Vec<u8>,
}

state_struct!(Spu2 { at, ram });

impl Spu2 {
    /// Saves or loads SPU2's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_types::clock::EE_HZ;

    #[test]
    fn the_saved_layout_of_spu2_is_pinned() {
        let mut io = StateIo::probe();
        Spu2::default().state_section(&mut io);
        assert_eq!(io.shape(), "SPU2v1{8,seq(1,)}");
    }

    #[test]
    fn a_second_has_48000_samples_and_44100_in_playstation_mode() {
        assert_eq!(SAMPLE_DOMAIN.own_at(EE_HZ), 48_000);
        assert_eq!(SAMPLE_DOMAIN_PS1.own_at(EE_HZ), 44_100);
    }
}
