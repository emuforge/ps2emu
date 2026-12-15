//! The PlayStation 2 as a library.
//!
//! Every mode of the one binary (standalone, `--core`, the C API and libretro)
//! uses it through emuforge's own interface, and so do the lab and the tests.
//! The core has no window, sound device, gamepad, clock or file dialog: a mode
//! gives it input and shows what it makes. The same settings, game and input
//! give the same output on every machine.
//!
//! It is to own every part and keep the one [`Deadline`] that the Emotion
//! Engine's loop compares with (`docs/architecture.md`). For now it has the
//! order of the savestate's sections ([`SECTIONS`], `docs/savestates.md`) and
//! its own section.
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};
pub use ps2_types::sched::Deadline;

/// The savestate section's tag for what the core itself keeps.
pub const SECTION: [u8; 4] = *b"PS2 ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// Every section of a savestate, in the order in which they are saved.
pub const SECTIONS: [[u8; 4]; 13] = [
    SECTION,
    ps2_ee::SECTION,
    ps2_bus::SECTION,
    ps2_vu::SECTION,
    ps2_vif::SECTION,
    ps2_gif::SECTION,
    ps2_gs::SECTION,
    ps2_ipu::SECTION,
    ps2_sif::SECTION,
    ps2_iop::SECTION,
    ps2_spu2::SECTION,
    ps2_cdvd::SECTION,
    ps2_sio2::SECTION,
];

/// What the core itself keeps.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Machine {
    /// The time: the EE cycle that the Emotion Engine has reached.
    pub now: u64,
}

state_struct!(Machine { now });

impl Machine {
    /// Saves or loads the core's own section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

/// What has to be the same for two runs to be the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PowerOn {
    /// What every byte of RAM holds when the console is turned on.
    pub ram_fill: u8,
    /// What the console's random numbers, if it has any, start from.
    pub seed: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_section_has_a_tag_of_its_own() {
        for (i, a) in SECTIONS.iter().enumerate() {
            for b in &SECTIONS[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn the_saved_layout_of_the_core_is_pinned() {
        let mut io = StateIo::probe();
        Machine::default().state_section(&mut io);
        assert_eq!(io.shape(), "PS2 v1{8,}");
    }

    #[test]
    fn two_consoles_are_turned_on_alike_by_default() {
        assert_eq!(PowerOn::default(), PowerOn { ram_fill: 0, seed: 0 });
    }
}
