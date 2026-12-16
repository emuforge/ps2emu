//! Display controller (PCRTC) video timing and picture readout.
//!
//! Vertical and horizontal timing numbers are from ps2tek ("EE Timers"):
//! - NTSC: 262 lines per frame (240 active, 22 vertical blank), 9,370 bus
//!   cycles (18,740 EE cycles) per line.
//! - PAL: 312 lines per frame (286 active, 26 vertical blank), 9,436 bus
//!   cycles (18,872 EE cycles) per line.
//!
//! **Not known yet:** ps2tek lists the PCRTC privileged registers (`PMODE`,
//! `SMODE1`, `SMODE2`, `DISPFB1/2`, `DISPLAY1/2`, `BGCOLOR`) without their bit
//! layouts. [`DisplayCircuit`] lets callers read out a 1x RGBA8888 picture
//! from VRAM without guessing undocumented bit positions in those registers.

use crate::vram::{Psm, read_fb_rgba32};
use forge_state::state_enum;
use ps2_types::Cycle;
use ps2_types::clock::Domain;

/// Video standard selected for the display controller (ps2tek, "EE Timers").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoStandard {
    /// NTSC: 262 lines (240 active, 22 blank), 9,370 bus cycles per line.
    #[default]
    Ntsc,
    /// PAL: 312 lines (286 active, 26 blank), 9,436 bus cycles per line.
    Pal,
}

state_enum!(VideoStandard { Ntsc, Pal });

impl VideoStandard {
    /// Returns the documented [`VideoTiming`] for this video standard.
    #[must_use]
    pub const fn timing(self) -> VideoTiming {
        match self {
            Self::Ntsc => VideoTiming::NTSC,
            Self::Pal => VideoTiming::PAL,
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
    /// NTSC: 240 and 22 lines, 9,370 bus cycles each.
    pub const NTSC: Self = Self { active_lines: 240, blank_lines: 22, bus_cycles_per_line: 9370 };
    /// PAL: 286 and 26 lines, 9,436 bus cycles each.
    pub const PAL: Self = Self { active_lines: 286, blank_lines: 26, bus_cycles_per_line: 9436 };

    /// Lines in a frame.
    #[must_use]
    pub const fn lines(self) -> u32 {
        self.active_lines + self.blank_lines
    }

    /// Emotion Engine cycles in one scanline (`Domain::BUS` is 2 EE cycles per
    /// bus cycle; ps2tek, "DMA Controller (DMAC)" and "EE Timers").
    #[must_use]
    pub const fn ee_cycles_per_line(self) -> Cycle {
        Domain::BUS.ee_at(self.bus_cycles_per_line as u64)
    }

    /// Emotion Engine cycles from start of frame until vertical blank starts.
    #[must_use]
    pub const fn vblank_start_cycle(self) -> Cycle {
        self.ee_cycles_per_line() * (self.active_lines as u64)
    }

    /// Total Emotion Engine cycles in one full frame.
    #[must_use]
    pub const fn frame_cycles(self) -> Cycle {
        self.ee_cycles_per_line() * (self.lines() as u64)
    }
}

/// Explicit readout parameters for one PCRTC display circuit.
///
/// Used to produce an exact 1x RGBA8888 picture from VRAM into a
/// caller-provided buffer with zero allocation while running.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayCircuit {
    /// Display framebuffer base pointer in 2,048-word pages.
    pub fbp_pages: u16,
    /// Display framebuffer width in units of 64 pixels.
    pub fbw_blocks: u8,
    /// Pixel format of the display buffer (`PSMCT32`, `PSMCT24`, `PSMCT16`,
    /// `PSMCT16S`).
    pub psm: Psm,
    /// X offset in pixels into the display buffer.
    pub dbx: u16,
    /// Y offset in pixels into the display buffer.
    pub dby: u16,
    /// Output picture width in pixels.
    pub width: u16,
    /// Output picture height in pixels.
    pub height: u16,
}

/// Reads an exact 1x RGBA8888 frame (4 bytes per pixel, opaque alpha `0xFF`,
/// row-major top-to-bottom) from `vram` into `out_rgba`.
///
/// Returns the number of bytes written (`width * height * 4`), or 0 if
/// `out_rgba` is smaller than `width * height * 4`. Allocates nothing.
pub fn readout_rgba8(vram: &[u8], circuit: DisplayCircuit, out_rgba: &mut [u8]) -> usize {
    let w = usize::from(circuit.width);
    let h = usize::from(circuit.height);
    let needed = w.saturating_mul(h).saturating_mul(4);
    if needed == 0 || out_rgba.len() < needed {
        return 0;
    }
    let base_blocks = u32::from(circuit.fbp_pages) * 32;
    let fbw = u32::from(circuit.fbw_blocks);
    let dbx = u32::from(circuit.dbx);
    let dby = u32::from(circuit.dby);

    let mut dst = 0usize;
    for y in 0..h {
        let sy = dby + (y as u32);
        for x in 0..w {
            let sx = dbx + (x as u32);
            let px = read_fb_rgba32(vram, base_blocks, fbw, circuit.psm, sx, sy);
            out_rgba[dst] = (px & 0xFF) as u8;
            out_rgba[dst + 1] = ((px >> 8) & 0xFF) as u8;
            out_rgba[dst + 2] = ((px >> 16) & 0xFF) as u8;
            out_rgba[dst + 3] = 0xFF;
            dst += 4;
        }
    }
    needed
}
