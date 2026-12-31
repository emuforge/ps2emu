//! Display controller (PCRTC) video timing and picture readout.
//!
//! Vertical and horizontal timing numbers are from ps2tek ("EE Timers"):
//! - NTSC: 262 lines per frame (240 active, 22 vertical blank), 9,370 bus
//!   cycles (18,740 EE cycles) per line.
//! - PAL: 312 lines per frame (286 active, 26 vertical blank), 9,436 bus
//!   cycles (18,872 EE cycles) per line.
//!
//! [`pcrtc_display_circuit`] decodes the active display circuit from `PMODE`
//! (`EN1`/`EN2`), `DISPFB1/2` (`FBP`, `FBW`, `PSM`, `DBX`, `DBY`), and
//! `DISPLAY1/2` (`MAGH`, `MAGV`, `DW`, `DH`) matching `FRAME` page/block/PSM
//! units (ps2tek, "GS Frame and Z Buffers") and game boundary observations.
//!
//! **Not known yet:** remaining PCRTC privileged registers and fields
//! (`SMODE1`, `SMODE2`, `SRFSH`, `SYNCH1/2`, `SYNCV`, two-circuit alpha
//! blending in `PMODE`, `DISPLAY` `DX`/`DY` positioning, `BGCOLOR`, and
//! `EXTBUF`/`EXTDATA`/`EXTWRITE`) are not yet decoded.

use crate::vram::{Psm, RowCt16, RowCt32, VRAM_LEN, read_fb_rgba32};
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

/// Decodes the active PCRTC [`DisplayCircuit`] from `PMODE`, `DISPFB1/2`, and
/// `DISPLAY1/2` privileged registers.
///
/// Circuit selection checks `PMODE.EN1` (bit 0) and `PMODE.EN2` (bit 1):
/// - Circuit 1 (`DISPFB1`/`DISPLAY1`) when `EN1` is set and `DISPFB1.FBW > 0`.
/// - Else circuit 2 (`DISPFB2`/`DISPLAY2`) when `EN2` is set and `DISPFB2.FBW > 0`.
/// - Else when neither `EN1` nor `EN2` is set, circuit 1 if `DISPFB1.FBW > 0`,
///   otherwise circuit 2 if `DISPFB2.FBW > 0`.
/// - Returns `None` if no enabled or fallback circuit has a non-zero `FBW`.
#[must_use]
pub fn pcrtc_display_circuit(
    pmode: u64,
    dispfb1: u64,
    display1: u64,
    dispfb2: u64,
    display2: u64,
    standard: VideoStandard,
) -> Option<DisplayCircuit> {
    let en1 = (pmode & 1) != 0;
    let en2 = ((pmode >> 1) & 1) != 0;
    let fbw1 = ((dispfb1 >> 9) & 0x3F) as u8;
    let fbw2 = ((dispfb2 >> 9) & 0x3F) as u8;

    let (dispfb, display) = if en1 && fbw1 > 0 {
        (dispfb1, display1)
    } else if en2 && fbw2 > 0 {
        (dispfb2, display2)
    } else if !en1 && !en2 && fbw1 > 0 {
        (dispfb1, display1)
    } else if !en1 && !en2 && fbw2 > 0 {
        (dispfb2, display2)
    } else {
        return None;
    };

    let fbp_pages = (dispfb & 0x1FF) as u16;
    let fbw_blocks = ((dispfb >> 9) & 0x3F) as u8;
    let psm = match Psm::from_u8(((dispfb >> 15) & 0x1F) as u8) {
        p @ (Psm::Ct32 | Psm::Ct24 | Psm::Ct16 | Psm::Ct16S) => p,
        _ => Psm::Ct32,
    };
    let dbx = ((dispfb >> 32) & 0x7FF) as u16;
    let dby = ((dispfb >> 43) & 0x7FF) as u16;

    let magh = ((display >> 23) & 0xF) as u32;
    let magv = ((display >> 27) & 0x3) as u32;
    let dw = ((display >> 32) & 0xFFF) as u32;
    let dh = ((display >> 44) & 0x7FF) as u32;

    let default_height = match standard {
        VideoStandard::Ntsc => 448,
        VideoStandard::Pal => 512,
    };
    let width = if dw > 0 {
        ((dw + 1) / (magh + 1)).clamp(64, 1024) as u16
    } else {
        (u32::from(fbw_blocks) * 64).clamp(64, 1024) as u16
    };
    let height =
        if dh > 0 { ((dh + 1) / (magv + 1)).clamp(64, 512) as u16 } else { default_height };

    Some(DisplayCircuit { fbp_pages, fbw_blocks, psm, dbx, dby, width, height })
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

    if vram.len() < VRAM_LEN {
        for px in out_rgba[..needed].as_chunks_mut::<4>().0 {
            *px = [0, 0, 0, 0xFF];
        }
        return needed;
    }

    let vram_words = vram[..VRAM_LEN].as_chunks::<4>().0;
    let out_px = out_rgba[..needed].as_chunks_mut::<4>().0;

    match circuit.psm {
        Psm::Ct32 | Psm::Ct24 => {
            for y in 0..h {
                let row = RowCt32::new(base_blocks, fbw, dby + (y as u32), 0);
                let dst_row = &mut out_px[y * w..(y + 1) * w];
                let mut x = 0usize;
                while x < w && ((dbx + (x as u32)) & 7) != 0 {
                    let p = vram_words[row.word_addr(dbx + (x as u32))];
                    dst_row[x] = [p[0], p[1], p[2], 0xFF];
                    x += 1;
                }
                while x + 8 <= w {
                    let base = row.block_col_base(dbx + (x as u32));
                    for k in 0..8 {
                        let p = vram_words[base + row.col(k)];
                        dst_row[x + k] = [p[0], p[1], p[2], 0xFF];
                    }
                    x += 8;
                }
                while x < w {
                    let p = vram_words[row.word_addr(dbx + (x as u32))];
                    dst_row[x] = [p[0], p[1], p[2], 0xFF];
                    x += 1;
                }
            }
        }
        Psm::Ct16 | Psm::Ct16S => {
            for y in 0..h {
                let row = RowCt16::new(base_blocks, fbw, dby + (y as u32), circuit.psm);
                let dst_row = &mut out_px[y * w..(y + 1) * w];
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let (waddr, shift) = row.word_and_shift(dbx + (x as u32));
                    let word = u32::from_le_bytes(vram_words[waddr]);
                    let c = ((word >> shift) & 0xFFFF) as u16;
                    let r = ((c & 0x001F) as u8) << 3;
                    let g = (((c >> 5) & 0x001F) as u8) << 3;
                    let b = (((c >> 10) & 0x001F) as u8) << 3;
                    *dst = [r, g, b, 0xFF];
                }
            }
        }
        _ => {
            for y in 0..h {
                let sy = dby + (y as u32);
                let dst_row = &mut out_px[y * w..(y + 1) * w];
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let sx = dbx + (x as u32);
                    let px = read_fb_rgba32(vram, base_blocks, fbw, circuit.psm, sx, sy);
                    *dst = [
                        (px & 0xFF) as u8,
                        ((px >> 8) & 0xFF) as u8,
                        ((px >> 16) & 0xFF) as u8,
                        0xFF,
                    ];
                }
            }
        }
    }
    needed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram::{VRAM_LEN, write_pixel_raw};

    #[test]
    fn fast_readout_rgba8_matches_pixel_by_pixel_across_formats_and_wrapping() {
        let mut vram = vec![0u8; VRAM_LEN];
        let mut seed = 0x1357_9BDF_2468_ACE0u64;
        for i in (0..VRAM_LEN).step_by(4) {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let w = (seed >> 32) as u32;
            vram[i..i + 4].copy_from_slice(&w.to_le_bytes());
        }
        // Explicitly write known pixels across page wrap (fbp=0x1f6, dby=32 -> page 0).
        write_pixel_raw(&mut vram, 0, 10, Psm::Ct32, 7, 5, 0x8033_2211);

        let circuits = [
            DisplayCircuit {
                fbp_pages: 0x1F6,
                fbw_blocks: 10,
                psm: Psm::Ct32,
                dbx: 3,
                dby: 32,
                width: 67,
                height: 19,
            },
            DisplayCircuit {
                fbp_pages: 0x10,
                fbw_blocks: 8,
                psm: Psm::Ct24,
                dbx: 0,
                dby: 1,
                width: 64,
                height: 16,
            },
            DisplayCircuit {
                fbp_pages: 0x0,
                fbw_blocks: 10,
                psm: Psm::Ct16,
                dbx: 5,
                dby: 2,
                width: 73,
                height: 15,
            },
            DisplayCircuit {
                fbp_pages: 0x0,
                fbw_blocks: 10,
                psm: Psm::Ct16S,
                dbx: 0,
                dby: 1,
                width: 64,
                height: 17,
            },
        ];

        for circuit in circuits {
            let n = usize::from(circuit.width) * usize::from(circuit.height) * 4;
            let mut fast = vec![0u8; n];
            let mut reference = vec![0u8; n];
            assert_eq!(readout_rgba8(&vram, circuit, &mut fast), n);

            let base_blocks = u32::from(circuit.fbp_pages) * 32;
            let fbw = u32::from(circuit.fbw_blocks);
            let mut dst = 0usize;
            for y in 0..usize::from(circuit.height) {
                for x in 0..usize::from(circuit.width) {
                    let px = read_fb_rgba32(
                        &vram,
                        base_blocks,
                        fbw,
                        circuit.psm,
                        u32::from(circuit.dbx) + x as u32,
                        u32::from(circuit.dby) + y as u32,
                    );
                    reference[dst] = (px & 0xFF) as u8;
                    reference[dst + 1] = ((px >> 8) & 0xFF) as u8;
                    reference[dst + 2] = ((px >> 16) & 0xFF) as u8;
                    reference[dst + 3] = 0xFF;
                    dst += 4;
                }
            }
            assert_eq!(fast, reference, "readout mismatch for {circuit:?}");
        }
    }
}
