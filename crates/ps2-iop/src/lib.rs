//! The I/O processor: its RAM, DMA, interrupt controller and timers. Its
//! processor core is planned to be `ps1-r3000`, from ps1emu, once that is in
//! forge.
//!
//! It is a clock domain of its own ([`ps2_types::clock::Domain::IOP`]), and a
//! [`ps2_types::sched::Timed`] part that the core runs in slices
//! (`docs/architecture.md`). Its DMA moves 32-bit words with the parts at its
//! channels ([`ps2_types::dma::IopDmaPeer`], [`ps2_types::dma::IopChannel`]),
//! and its parts raise [`ps2_types::irq::IopIrq`] lines. The EE sees its RAM at
//! [`ps2_types::map::Region::IopRam`].
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here. The map and registers are ps2tek's ("Memory Map", "I/O Maps",
//! "IOP DMA" and "IOP Timers").
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"IOP ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// The I/O processor's RAM: 2 MB at 00000000h.
pub const RAM_LEN: usize = 2 << 20;
/// The SIF's registers, as the I/O processor sees them.
pub const SIF_BASE: u32 = 0x1D00_0000;
/// The I/O registers: 64 KB.
pub const IO_BASE: u32 = 0x1F80_0000;
/// SPU2's registers: 1 KB per core.
pub const SPU2_BASE: u32 = 0x1F90_0000;
/// The BIOS ROM: 4 MB, the same one that the EE sees.
pub const ROM_BASE: u32 = 0x1FC0_0000;
/// `I_STAT`, `I_MASK` and `I_CTRL`, 4 bytes apart.
pub const INTC_BASE: u32 = 0x1F80_1070;

/// A DMA channel's registers: `MADR` (+0h), `BCR` (+4h), `CHCR` (+8h) and
/// `TADR` (+Ch).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs, reason = "each field is the register of that name")]
pub struct Channel {
    pub madr: u32,
    pub bcr: u32,
    pub chcr: u32,
    pub tadr: u32,
}

state_struct!(Channel { madr, bcr, chcr, tadr });

/// A timer: count (+0h), mode (+4h) and target (+8h). Timers 0 to 2 are 16
/// bits wide and 3 to 5 are 32 bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs, reason = "each field is the register of that name")]
pub struct Timer {
    pub count: u32,
    pub mode: u32,
    pub target: u32,
}

state_struct!(Timer { count, mode, target });

/// The I/O processor's state, but for its processor core's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Iop {
    /// The EE cycle the I/O processor has caught up to.
    pub at: u64,
    /// Its RAM.
    pub ram: Vec<u8>,
    /// `I_STAT`.
    pub i_stat: u32,
    /// `I_MASK`.
    pub i_mask: u32,
    /// `I_CTRL`.
    pub i_ctrl: u32,
    /// Lines raised since the controller last took them ([`ps2_types::irq::Lines`]).
    pub raised: u32,
    /// The 13 DMA channels, by number.
    pub channels: [Channel; 13],
    /// `DPCR`, `DICR`, `DPCR2`, `DICR2`, `DMACEN` and `DMACINTEN`.
    pub dma_control: [u32; 6],
    /// The six timers.
    pub timers: [Timer; 6],
}

state_struct!(Iop { at, ram, i_stat, i_mask, i_ctrl, raised, channels, dma_control, timers });

impl Iop {
    /// Saves or loads the I/O processor's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_the_iop_is_pinned() {
        let mut io = StateIo::probe();
        Iop::default().state_section(&mut io);
        let words = 4 + 13 * 4 + 6 + 6 * 3;
        assert_eq!(io.shape(), format!("IOP v1{{8,seq(1,){}}}", "4,".repeat(words)));
    }
}
