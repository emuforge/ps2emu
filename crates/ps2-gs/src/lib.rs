//! The Graphics Synthesizer: its memory, its drawing, and the display
//! controller that shows a picture and keeps the video timing.
//!
//! The GS takes register writes and image data from the GIF
//! ([`ps2_types::gif::GsInput`]). Its privileged registers are a
//! [`ps2_types::bus::Device`] at [`ps2_types::map::Region::GsPrivileged`],
//! at the offsets of [`Privileged`]. It raises the EE's GS line
//! ([`ps2_types::irq::EeIrq::Gs`]), and the video timing raises the vertical
//! blank lines on both processors.
//!
//! Not built yet: only the state that other parts and the savestate rely on
//! is here. Not known: the GS's own clock (ps2tek gives only a fill rate) and
//! the bit layouts of `CSR` and `IMR`; `docs/hw/gs.md` keeps the list.
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"GS  ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// The GS's local memory: 4 MB (ps2tek, "Memory Map").
pub const VRAM_LEN: usize = 4 << 20;

/// A privileged register, in the order of their offsets (ps2tek, "I/O Maps").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(missing_docs, reason = "each variant is the register of that name")]
pub enum Privileged {
    Pmode,
    Smode1,
    Smode2,
    Srfsh,
    Synch1,
    Synch2,
    Syncv,
    Dispfb1,
    Display1,
    Dispfb2,
    Display2,
    Extbuf,
    Extdata,
    Extwrite,
    Bgcolor,
    Csr,
    Imr,
    Busdir,
    Siglblid,
}

impl Privileged {
    /// Every register, in the order of their offsets.
    pub const ALL: [Self; 19] = [
        Self::Pmode,
        Self::Smode1,
        Self::Smode2,
        Self::Srfsh,
        Self::Synch1,
        Self::Synch2,
        Self::Syncv,
        Self::Dispfb1,
        Self::Display1,
        Self::Dispfb2,
        Self::Display2,
        Self::Extbuf,
        Self::Extdata,
        Self::Extwrite,
        Self::Bgcolor,
        Self::Csr,
        Self::Imr,
        Self::Busdir,
        Self::Siglblid,
    ];

    /// Its offset in [`ps2_types::map::Region::GsPrivileged`]: 00h to E0h in
    /// steps of 10h up to `BGCOLOR`, then 1000h, 1010h, 1040h and 1080h.
    #[must_use]
    pub const fn offset(self) -> u32 {
        match self {
            Self::Csr => 0x1000,
            Self::Imr => 0x1010,
            Self::Busdir => 0x1040,
            Self::Siglblid => 0x1080,
            other => other as u32 * 0x10,
        }
    }
}

/// A video standard's timing, as ps2tek gives it ("EE Timers").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoTiming {
    /// Lines out of vertical blank.
    pub active_lines: u32,
    /// Lines in vertical blank.
    pub blank_lines: u32,
    /// The EE's bus cycles in a line.
    pub bus_cycles_per_line: u32,
}

impl VideoTiming {
    /// NTSC: 240 and 22 lines, 9370 bus cycles each.
    pub const NTSC: Self = Self { active_lines: 240, blank_lines: 22, bus_cycles_per_line: 9370 };
    /// PAL: 286 and 26 lines, 9436 bus cycles each.
    pub const PAL: Self = Self { active_lines: 286, blank_lines: 26, bus_cycles_per_line: 9436 };

    /// Lines in a frame.
    #[must_use]
    pub const fn lines(self) -> u32 {
        self.active_lines + self.blank_lines
    }
}

/// The GS's state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gs {
    /// The cycle the GS has caught up to.
    pub at: u64,
    /// Its local memory.
    pub vram: Vec<u8>,
    /// The privileged registers, as [`Privileged::ALL`] orders them.
    pub privileged: [u64; 19],
}

state_struct!(Gs { at, vram, privileged });

impl Gs {
    /// Saves or loads the GS's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_saved_layout_of_the_gs_is_pinned() {
        let mut io = StateIo::probe();
        Gs::default().state_section(&mut io);
        assert_eq!(io.shape(), format!("GS  v1{{8,seq(1,){}}}", "8,".repeat(19)));
    }

    #[test]
    fn privileged_registers_are_at_their_documented_offsets() {
        assert_eq!(Privileged::Pmode.offset(), 0x00);
        assert_eq!(Privileged::Dispfb2.offset(), 0x90);
        assert_eq!(Privileged::Bgcolor.offset(), 0xE0);
        assert_eq!(Privileged::Siglblid.offset(), 0x1080);
        for pair in Privileged::ALL.windows(2) {
            assert!(pair[0].offset() < pair[1].offset());
        }
    }

    #[test]
    fn a_frame_has_262_lines_in_ntsc_and_312_in_pal() {
        assert_eq!(VideoTiming::NTSC.lines(), 262);
        assert_eq!(VideoTiming::PAL.lines(), 312);
    }
}
