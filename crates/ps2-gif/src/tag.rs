//! GIFtag decoding and data formats (`PACKED`, `REGLIST`, `IMAGE`).
//!
//! Every bit field and format rule here is from ps2tek ("GIFtags" and "GIF
//! Data Formats"), at the commit named in `docs/hw/README.md`.

/// The three data formats encoded in bits 58..=59 of a GIFtag (ps2tek,
/// "GIFtags").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GifFormat {
    /// `0`: one quadword per register write, `NLOOP * NREGS` quadwords total.
    Packed = 0,
    /// `1`: one 64-bit doubleword per register write, two per quadword,
    /// `NLOOP * NREGS` doublewords total (trailing doubleword discarded if
    /// odd).
    Reglist = 1,
    /// `2` or `3`: `NLOOP` quadwords of raw image data, each written as two
    /// 64-bit doublewords to `HWREG`.
    Image = 2,
}

impl GifFormat {
    /// Decodes the 2-bit `FLG` field of a GIFtag (`2` and `3` are both
    /// `IMAGE`; ps2tek, "GIFtags").
    #[must_use]
    pub const fn from_flg(flg: u8) -> Self {
        match flg & 0x3 {
            0 => Self::Packed,
            1 => Self::Reglist,
            _ => Self::Image,
        }
    }
}

/// Decoded fields of a 128-bit GIFtag (ps2tek, "GIFtags").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GifTag {
    /// Bits 0..=14: repeat count per register (or quadword count in `IMAGE`
    /// mode). When 0, all other fields except `eop` are ignored.
    pub nloop: u16,
    /// Bit 15: end of packet.
    pub eop: bool,
    /// Bit 46: when set, send `prim` to GS `PRIM` (`0x00`) before the data.
    pub pre: bool,
    /// Bits 47..=57: 11-bit value written to GS `PRIM` when `pre` is set.
    pub prim: u16,
    /// Bits 58..=59: raw 2-bit `FLG` field (`0=PACKED`, `1=REGLIST`,
    /// `2|3=IMAGE`).
    pub flg: u8,
    /// Bits 60..=63: number of register descriptors (`0` encodes `16`).
    pub nregs: u8,
    /// Bits 64..=127: up to 16 four-bit register descriptors, little-endian
    /// (bits 64..=67 first).
    pub regs: u64,
}

impl GifTag {
    /// Decodes a 128-bit GIFtag from its lower and upper 64-bit halves
    /// (ps2tek, "GIFtags").
    #[must_use]
    pub const fn from_halves(lo: u64, hi: u64) -> Self {
        let nregs_raw = ((lo >> 60) & 0xF) as u8;
        Self {
            nloop: (lo & 0x7FFF) as u16,
            eop: ((lo >> 15) & 1) != 0,
            pre: ((lo >> 46) & 1) != 0,
            prim: ((lo >> 47) & 0x7FF) as u16,
            flg: ((lo >> 58) & 0x3) as u8,
            nregs: if nregs_raw == 0 { 16 } else { nregs_raw },
            regs: hi,
        }
    }

    /// Decodes a 128-bit GIFtag from a quadword (ps2tek, "GIFtags").
    #[must_use]
    pub const fn from_qword(qw: u128) -> Self {
        Self::from_halves(qw as u64, (qw >> 64) as u64)
    }

    /// The decoded data format (`FLG`).
    #[must_use]
    pub const fn format(self) -> GifFormat {
        GifFormat::from_flg(self.flg)
    }

    /// Returns the 4-bit register descriptor at `index` (`0..16`), in
    /// little-endian order (bits 64..=67 for `index == 0`; ps2tek, "GIFtags").
    #[must_use]
    pub const fn reg_at(self, index: u8) -> u8 {
        ((self.regs >> ((index & 0xF) * 4)) & 0xF) as u8
    }
}

/// Returns the 4-bit register descriptor at `index` (`0..16`) from raw `REGS`
/// bits (bits 64..=127 of a GIFtag; ps2tek, "GIFtags").
#[must_use]
pub const fn reg_descriptor(regs: u64, index: u8) -> u8 {
    ((regs >> ((index & 0xF) * 4)) & 0xF) as u8
}

/// PACKED register descriptor values with special unpacking (ps2tek, "GIF Data
/// Formats").
pub mod packed_reg {
    /// `0x0`: `PRIM` (bits 0..=10).
    pub const PRIM: u8 = 0x0;
    /// `0x1`: `RGBA` (writes GS `RGBAQ` with internal `Q`).
    pub const RGBA: u8 = 0x1;
    /// `0x2`: `STQ` (writes GS `ST` and updates internal `Q`).
    pub const STQ: u8 = 0x2;
    /// `0x3`: `UV` (bits 0..=13 -> U, bits 32..=45 -> V).
    pub const UV: u8 = 0x3;
    /// `0x4`: `XYZF2` / `XYZF3` (bit 111 selects `XYZF3` when 1).
    pub const XYZF2: u8 = 0x4;
    /// `0x5`: `XYZ2` / `XYZ3` (bit 111 selects `XYZ3` when 1).
    pub const XYZ2: u8 = 0x5;
    /// `0xA`: `FOG` (bits 100..=107 -> F).
    pub const FOG: u8 = 0xA;
    /// `0xC`: `XYZF3` (unpacked vertex without drawing kick).
    pub const XYZF3: u8 = 0xC;
    /// `0xD`: `XYZ3` (unpacked vertex without drawing kick).
    pub const XYZ3: u8 = 0xD;
    /// `0xE`: `A+D` (bits 0..=63 data, bits 64..=71 GS register address).
    pub const AD: u8 = 0xE;
    /// `0xF`: `NOP` (no output to GS).
    pub const NOP: u8 = 0xF;
}

/// GS general register addresses targeted by GIF unpacking (ps2tek, "GS
/// Register List").
pub mod gs_reg {
    /// `0x00`: `PRIM`.
    pub const PRIM: u8 = 0x00;
    /// `0x01`: `RGBAQ`.
    pub const RGBAQ: u8 = 0x01;
    /// `0x02`: `ST`.
    pub const ST: u8 = 0x02;
    /// `0x03`: `UV`.
    pub const UV: u8 = 0x03;
    /// `0x04`: `XYZF2`.
    pub const XYZF2: u8 = 0x04;
    /// `0x05`: `XYZ2`.
    pub const XYZ2: u8 = 0x05;
    /// `0x0A`: `FOG`.
    pub const FOG: u8 = 0x0A;
    /// `0x0C`: `XYZF3`.
    pub const XYZF3: u8 = 0x0C;
    /// `0x0D`: `XYZ3`.
    pub const XYZ3: u8 = 0x0D;
    /// `0x54`: `HWREG`.
    pub const HWREG: u8 = 0x54;
}
