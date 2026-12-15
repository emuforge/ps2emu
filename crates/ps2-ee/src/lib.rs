//! The Emotion Engine's processor: the R5900 core, its COP0 (exceptions,
//! the TLB and caches) and its COP1 (the floating-point unit).
//!
//! It leads the machine: its cycle is the time base ([`ps2_types::clock`]),
//! and it runs until the core's one deadline ([`ps2_types::sched`]). It turns
//! virtual addresses into physical ones and reaches memory and devices through
//! [`ps2_types::bus::EeBus`]; the scratchpad is the bus's, as the DMAC reaches
//! it too.
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here.
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"EE  ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// Where the processor starts after a reset: the MIPS reset vector, which
/// ps2tek ("Memory Map") places in the BIOS ROM, uncached.
pub const RESET_VECTOR: u32 = 0xBFC0_0000;

/// The physical address of an address in kseg0 or kseg1: its low 29 bits
/// (ps2tek, "Memory Map"). Other segments go through the TLB.
#[must_use]
pub const fn kseg_physical(addr: u32) -> u32 {
    addr & 0x1FFF_FFFF
}

/// The processor's state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ee {
    /// The address of the next instruction.
    pub pc: u32,
}

state_struct!(Ee { pc });

impl Ee {
    /// Saves or loads the processor's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_the_ee_is_pinned() {
        let mut io = StateIo::probe();
        Ee::default().state_section(&mut io);
        assert_eq!(io.shape(), "EE  v1{4,}");
    }

    #[test]
    fn the_reset_vector_is_in_the_bios_rom() {
        assert_eq!(kseg_physical(RESET_VECTOR), 0x1FC0_0000);
    }
}
