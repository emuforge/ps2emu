//! The two vector units, VU0 and VU1, with their code and data memories.
//!
//! Both run at the Emotion Engine's clock (ps2tek, "VU Architecture"). VU0 is
//! also the EE's COP2, in macro mode (ps2tek, "EE Architecture", "Vector Unit
//! (VU)"). In micro mode a unit runs a program on its
//! own, as a [`ps2_types::sched::Timed`] part, and VU1 sends to the GIF's
//! PATH1 with `XGKICK` ([`ps2_types::gif::GifPath::Path1`]). The EE sees their
//! memories at [`ps2_types::map::Region::Vu0Code`] and the three after it.
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here.
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"VU  ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// VU0's code memory and its data memory are 4 KB each (ps2tek, "VU Architecture").
pub const VU0_MEM_LEN: usize = 4 << 10;
/// VU1's code memory and its data memory are 16 KB each (ps2tek, "VU Architecture").
pub const VU1_MEM_LEN: usize = 16 << 10;

/// One vector unit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vu {
    /// The cycle the unit has caught up to.
    pub at: u64,
    /// Its code memory.
    pub code: Vec<u8>,
    /// Its data memory.
    pub data: Vec<u8>,
}

state_struct!(Vu { at, code, data });

/// Both units, saved in one section.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Vus {
    /// VU0.
    pub vu0: Vu,
    /// VU1.
    pub vu1: Vu,
}

state_struct!(Vus { vu0, vu1 });

impl Vus {
    /// Saves or loads the vector units' section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_the_vector_units_is_pinned() {
        let mut io = StateIo::probe();
        Vus::default().state_section(&mut io);
        assert_eq!(io.shape(), "VU  v1{8,seq(1,)seq(1,)8,seq(1,)seq(1,)}");
    }
}
