//! The Emotion Engine's bus: main RAM, the scratchpad, the DMAC, the interrupt
//! controller and the timers, and the way to every other device.
//!
//! It finds the part that answers an address with [`ps2_types::map::decode`],
//! and gives it an offset in its region ([`ps2_types::bus::Device`]). The DMAC
//! moves data with the parts at its channels' other ends through
//! [`ps2_types::dma::DmaPeer`] only. Parts raise the interrupt controller's
//! lines through [`ps2_types::irq::Lines`]; the controller drives the EE's
//! INT0 and the DMAC its INT1.
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here. The registers are ps2tek's ("DMAC I/O", "EE Timers", "EE Interrupt
//! Controller (INTC)").
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"EBUS";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// A DMA channel's registers (ps2tek, "DMAC I/O"). `ASR0` and `ASR1` are used
/// by VIF0, VIF1 and the GIF only, and `SADR` by the scratchpad's channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Channel {
    /// `Dn_CHCR`, at +00h.
    pub chcr: u32,
    /// `Dn_MADR`, at +10h.
    pub madr: u32,
    /// `Dn_QWC`, at +20h.
    pub qwc: u32,
    /// `Dn_TADR`, at +30h.
    pub tadr: u32,
    /// `Dn_ASR0`, at +40h.
    pub asr0: u32,
    /// `Dn_ASR1`, at +50h.
    pub asr1: u32,
    /// `Dn_SADR`, at +80h.
    pub sadr: u32,
}

state_struct!(Channel { chcr, madr, qwc, tadr, asr0, asr1, sadr });

/// The DMAC's own registers (ps2tek, "DMAC I/O").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dmac {
    /// `D_CTRL`, at 1000E000h.
    pub ctrl: u32,
    /// `D_STAT`, at 1000E010h.
    pub stat: u32,
    /// `D_PCR`, at 1000E020h.
    pub pcr: u32,
    /// `D_SQWC`, at 1000E030h.
    pub sqwc: u32,
    /// `D_RBSR`, at 1000E040h.
    pub rbsr: u32,
    /// `D_RBOR`, at 1000E050h.
    pub rbor: u32,
    /// `D_STADR`, at 1000E060h.
    pub stadr: u32,
    /// What `D_ENABLER` (1000F520h) reads and `D_ENABLEW` (1000F590h) writes.
    pub enable: u32,
}

state_struct!(Dmac { ctrl, stat, pcr, sqwc, rbsr, rbor, stadr, enable });

/// One of the four timers (ps2tek, "EE Timers"). `HOLD` is there on timers 0
/// and 1 only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timer {
    /// `Tn_COUNT`, at +00h.
    pub count: u32,
    /// `Tn_MODE`, at +10h.
    pub mode: u32,
    /// `Tn_COMP`, at +20h.
    pub comp: u32,
    /// `Tn_HOLD`, at +30h.
    pub hold: u32,
}

state_struct!(Timer { count, mode, comp, hold });

/// The bus and what it holds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bus {
    /// The cycle that the DMAC and timers have caught up to.
    pub at: u64,
    /// Main RAM, 32 MB.
    pub ram: Vec<u8>,
    /// The scratchpad, 16 KB.
    pub scratchpad: Vec<u8>,
    /// `INTC_STAT`.
    pub intc_stat: u32,
    /// `INTC_MASK`.
    pub intc_mask: u32,
    /// Lines raised since the controller last took them ([`ps2_types::irq::Lines`]).
    pub raised: u32,
    /// The DMAC's own registers.
    pub dmac: Dmac,
    /// The ten channels, by number ([`ps2_types::dma::EeChannel`]).
    pub channels: [Channel; 10],
    /// The four timers.
    pub timers: [Timer; 4],
    /// The BIOS ROM, 4 MB: `ps2-bios`'s, and never saved, as it never changes.
    pub rom: Vec<u8>,
}

state_struct!(
    Bus { at, ram, scratchpad, intc_stat, intc_mask, raised, dmac, channels, timers } skip { rom }
);

impl Bus {
    /// Saves or loads the bus's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_the_bus_is_pinned() {
        let mut io = StateIo::probe();
        Bus::default().state_section(&mut io);
        let words = 3 + 8 + 10 * 7 + 4 * 4;
        assert_eq!(io.shape(), format!("EBUSv1{{8,seq(1,)seq(1,){}}}", "4,".repeat(words)));
    }
}
