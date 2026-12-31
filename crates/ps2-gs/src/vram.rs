//! GS local memory (4 MB VRAM) and pixel storage formats (`PSM`).
//!
//! Format codes, base-pointer units (`words / 2048` for pages, `words / 64`
//! for blocks) and 8 KB page dimensions follow ps2tek ("Memory Map", "GS Frame
//! and Z Buffers", "GS Transfers", "GS Textures"). It has no tables for the order
//! of pixels in a page, and the source of the ones here is not recorded
//! (`docs/hw/gs.md`, "The order of pixels in memory").

/// Size of the GS's local memory in bytes: 4 MB (ps2tek, "Memory Map").
pub const VRAM_LEN: usize = 4 << 20;

/// Size of the GS's local memory in 32-bit words: 1,048,576 words (4 MB).
pub const VRAM_WORDS: usize = VRAM_LEN / 4;

/// Words in one GS page: 2,048 words (8 KB; `FRAME`/`ZBUF` base unit, ps2tek,
/// "GS Frame and Z Buffers").
pub const WORDS_PER_PAGE: usize = 2048;

/// Words in one GS block: 64 words (256 bytes; `TEX0`/`BITBLTBUF` base unit,
/// ps2tek, "GS Transfers" and "GS Textures").
pub const WORDS_PER_BLOCK: usize = 64;

/// Pixel storage format (`PSM`) values (ps2tek, "GS Frame and Z Buffers", "GS
/// Transfers", "GS Textures").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Psm {
    /// `00h`: 32-bit RGBA8888 color.
    Ct32 = 0x00,
    /// `01h`: 24-bit RGB888 color in bits 0..=23 of a 32-bit word.
    Ct24 = 0x01,
    /// `02h`: 16-bit RGBA5551 color.
    Ct16 = 0x02,
    /// `0Ah`: 16-bit RGBA5551 color (alternate swizzle).
    Ct16S = 0x0A,
    /// `13h`: 8-bit CLUT-indexed color.
    Ct8 = 0x13,
    /// `14h`: 4-bit CLUT-indexed color.
    Ct4 = 0x14,
    /// `1Bh`: 8-bit CLUT-indexed color in bits 24..=31 of a 32-bit word.
    Ct8H = 0x1B,
    /// `24h`: 4-bit CLUT-indexed color in bits 24..=27 of a 32-bit word.
    Ct4Hl = 0x24,
    /// `2Ch`: 4-bit CLUT-indexed color in bits 28..=31 of a 32-bit word.
    Ct4Hh = 0x2C,
    /// `30h`: 32-bit depth.
    Z32 = 0x30,
    /// `31h`: 24-bit depth in bits 0..=23 of a 32-bit word.
    Z24 = 0x31,
    /// `32h`: 16-bit depth.
    Z16 = 0x32,
    /// `3Ah`: 16-bit depth (alternate swizzle).
    Z16S = 0x3A,
}

impl Psm {
    /// Decodes a 6-bit pixel format from `FRAME`, `TEX0`, or `BITBLTBUF`
    /// (ps2tek, "GS Transfers"). Unknown codes fall back to [`Psm::Ct32`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & 0x3F {
            0x00 => Self::Ct32,
            0x01 => Self::Ct24,
            0x02 => Self::Ct16,
            0x0A => Self::Ct16S,
            0x13 => Self::Ct8,
            0x14 => Self::Ct4,
            0x1B => Self::Ct8H,
            0x24 => Self::Ct4Hl,
            0x2C => Self::Ct4Hh,
            0x30 => Self::Z32,
            0x31 => Self::Z24,
            0x32 => Self::Z16,
            0x3A => Self::Z16S,
            _ => Self::Ct32,
        }
    }

    /// Decodes a 4-bit `ZBUF.psm` field (`00h`, `01h`, `02h`, `0Ah`; ps2tek,
    /// "GS Frame and Z Buffers").
    #[must_use]
    pub const fn from_zbuf_u8(raw: u8) -> Self {
        match raw & 0x0F {
            0x00 => Self::Z32,
            0x01 => Self::Z24,
            0x02 => Self::Z16,
            0x0A => Self::Z16S,
            _ => Self::Z32,
        }
    }

    /// Bits per transferred pixel in `HWREG` / `IMAGE` host transfers (ps2tek,
    /// "GS Transfers").
    #[must_use]
    pub const fn transfer_bpp(self) -> u8 {
        match self {
            Self::Ct32 | Self::Z32 => 32,
            Self::Ct24 | Self::Z24 => 24,
            Self::Ct16 | Self::Ct16S | Self::Z16 | Self::Z16S => 16,
            Self::Ct8 | Self::Ct8H => 8,
            Self::Ct4 | Self::Ct4Hl | Self::Ct4Hh => 4,
        }
    }

    /// Width and height in pixels of one 8 KB (2,048-word) VRAM page (derived
    /// from 8 KB page capacity and ps2tek "GS Special Effects": 64x32 for
    /// 32-bit).
    #[must_use]
    pub const fn page_dims(self) -> (u32, u32) {
        match self {
            Self::Ct32
            | Self::Ct24
            | Self::Ct8H
            | Self::Ct4Hl
            | Self::Ct4Hh
            | Self::Z32
            | Self::Z24 => (64, 32),
            Self::Ct16 | Self::Ct16S | Self::Z16 | Self::Z16S => (64, 64),
            Self::Ct8 => (128, 64),
            Self::Ct4 => (128, 128),
        }
    }

    /// Width and height in pixels of one 64-word (256-byte) VRAM block (derived
    /// from 8 KB page = 32 blocks of 64 words; ps2tek "GS Transfers").
    #[must_use]
    pub const fn block_dims(self) -> (u32, u32) {
        match self {
            Self::Ct32
            | Self::Ct24
            | Self::Ct8H
            | Self::Ct4Hl
            | Self::Ct4Hh
            | Self::Z32
            | Self::Z24 => (8, 8),
            Self::Ct16 | Self::Ct16S | Self::Z16 | Self::Z16S => (16, 8),
            Self::Ct8 => (16, 16),
            Self::Ct4 => (32, 16),
        }
    }

    /// Whether this format is a CLUT-indexed texture format.
    #[must_use]
    pub const fn is_indexed(self) -> bool {
        matches!(self, Self::Ct8 | Self::Ct4 | Self::Ct8H | Self::Ct4Hl | Self::Ct4Hh)
    }

    /// Number of CLUT entries used by an indexed format (`256` for 8-bit, `16`
    /// for 4-bit, `0` for direct color).
    #[must_use]
    pub const fn clut_entries(self) -> usize {
        match self {
            Self::Ct8 | Self::Ct8H => 256,
            Self::Ct4 | Self::Ct4Hl | Self::Ct4Hh => 16,
            _ => 0,
        }
    }
}

/// Converts a 16-bit RGBA5551 value into 32-bit RGBA8888 using `TEXA`
/// (`TA0` bits 0..=7, `AEM` bit 15, `TA1` bits 32..=39).
#[inline]
#[must_use]
pub const fn rgba5551_to_rgba32_texa(c: u16, texa: u64) -> u32 {
    let r = ((c & 0x001F) as u32) << 3;
    let g = (((c >> 5) & 0x001F) as u32) << 3;
    let b = (((c >> 10) & 0x001F) as u32) << 3;
    let ta0 = (texa & 0xFF) as u32;
    let aem = ((texa >> 15) & 1) != 0;
    let ta1 = ((texa >> 32) & 0xFF) as u32;
    let a = if (c & 0x8000) != 0 {
        ta1
    } else if aem && (c & 0x7FFF) == 0 {
        0
    } else {
        ta0
    };
    r | (g << 8) | (b << 16) | (a << 24)
}

/// Converts a 24-bit RGB888 value into 32-bit RGBA8888 using `TEXA`
/// (`TA0` bits 0..=7, `AEM` bit 15).
#[inline]
#[must_use]
pub const fn rgb24_to_rgba32_texa(c: u32, texa: u64) -> u32 {
    let rgb = c & 0x00FF_FFFF;
    let ta0 = (texa & 0xFF) as u32;
    let aem = ((texa >> 15) & 1) != 0;
    let a = if aem && rgb == 0 { 0 } else { ta0 };
    rgb | (a << 24)
}

/// Converts a 16-bit RGBA5551 value into 32-bit RGBA8888.
///
/// Bit 15 (the 1-bit alpha) maps to bit 31 (bit 7 of alpha, `0x80`), matching
/// ps2tek's rule ("GS Frame and Z Buffers") that bit 63 of `FRAME` masks bit
/// 15 of a 16-bit color before format conversion.
#[must_use]
pub const fn rgba5551_to_rgba32(c: u16) -> u32 {
    let r = ((c & 0x001F) as u32) << 3;
    let g = (((c >> 5) & 0x001F) as u32) << 3;
    let b = (((c >> 10) & 0x001F) as u32) << 3;
    let a = if (c & 0x8000) != 0 { 0x80u32 } else { 0u32 };
    r | (g << 8) | (b << 16) | (a << 24)
}

/// Converts a 32-bit RGBA8888 value into 16-bit RGBA5551.
#[must_use]
pub const fn rgba32_to_rgba5551(c: u32) -> u16 {
    let r = ((c & 0xFF) >> 3) as u16;
    let g = (((c >> 8) & 0xFF) >> 3) as u16;
    let b = (((c >> 16) & 0xFF) >> 3) as u16;
    let a = (((c >> 24) & 0x80) >> 7) as u16;
    r | (g << 5) | (b << 10) | (a << 15)
}

/// Reads a 32-bit little-endian word from VRAM, wrapping at 4 MB
/// (`VRAM_WORDS`). Returns 0 if `vram` is empty (uninitialized default state).
#[inline]
#[must_use]
pub fn read_word(vram: &[u8], word_addr: usize) -> u32 {
    if vram.len() < VRAM_LEN {
        return 0;
    }
    let off = (word_addr & (VRAM_WORDS - 1)) * 4;
    u32::from_le_bytes([vram[off], vram[off + 1], vram[off + 2], vram[off + 3]])
}

/// Writes a 32-bit little-endian word to VRAM, wrapping at 4 MB.
#[inline]
pub fn write_word(vram: &mut [u8], word_addr: usize, value: u32) {
    if vram.len() < VRAM_LEN {
        return;
    }
    let off = (word_addr & (VRAM_WORDS - 1)) * 4;
    let bytes = value.to_le_bytes();
    vram[off] = bytes[0];
    vram[off + 1] = bytes[1];
    vram[off + 2] = bytes[2];
    vram[off + 3] = bytes[3];
}

/// Hardware 8x4 block index table inside an 8 KB page for `PSMCT32`, `PSMCT24`,
/// `PSMT8`, `PSMT8H`, `PSMT4HL`, and `PSMT4HH`.
const BLOCK_32: [[u8; 8]; 4] = [
    [0, 1, 4, 5, 16, 17, 20, 21],
    [2, 3, 6, 7, 18, 19, 22, 23],
    [8, 9, 12, 13, 24, 25, 28, 29],
    [10, 11, 14, 15, 26, 27, 30, 31],
];

/// Hardware 4x8 block index table inside an 8 KB page for `PSMCT16` and `PSMT4`.
const BLOCK_16: [[u8; 4]; 8] = [
    [0, 2, 8, 10],
    [1, 3, 9, 11],
    [4, 6, 12, 14],
    [5, 7, 13, 15],
    [16, 18, 24, 26],
    [17, 19, 25, 27],
    [20, 22, 28, 30],
    [21, 23, 29, 31],
];

/// Hardware 4x8 block index table inside an 8 KB page for `PSMCT16S`.
const BLOCK_16S: [[u8; 4]; 8] = [
    [0, 2, 16, 18],
    [1, 3, 17, 19],
    [8, 10, 24, 26],
    [9, 11, 25, 27],
    [4, 6, 20, 22],
    [5, 7, 21, 23],
    [12, 14, 28, 30],
    [13, 15, 29, 31],
];

/// Hardware 8x2 32-bit word index table inside one 16-word (64-byte) column.
const COL_32: [[u8; 8]; 2] = [[0, 1, 4, 5, 8, 9, 12, 13], [2, 3, 6, 7, 10, 11, 14, 15]];

#[inline(always)]
pub(crate) const fn block_32(by: usize, bx: usize) -> usize {
    BLOCK_32[by][bx] as usize
}

#[inline(always)]
pub(crate) const fn block_16(by: usize, bx: usize) -> usize {
    BLOCK_16[by][bx] as usize
}

#[inline(always)]
pub(crate) const fn block_16s(by: usize, bx: usize) -> usize {
    BLOCK_16S[by][bx] as usize
}

#[inline(always)]
pub(crate) const fn col_32(row: usize, x: usize) -> usize {
    COL_32[row][x] as usize
}

/// Precomputed per-scanline swizzle offsets for 32-bit VRAM formats
/// (`PSMCT32`, `PSMCT24`, `PSMZ32`, `PSMZ24`, `PSMT8H`, `PSMT4HL`, `PSMT4HH`).
#[derive(Clone, Copy)]
pub(crate) struct RowCt32 {
    row_base: usize,
    blk_off: [usize; 8],
    col_off: [usize; 8],
}

impl RowCt32 {
    /// Builds scanline `y` swizzle offsets for `(base_blocks, bw_blocks)` with
    /// optional Z-buffer block XOR (`24` for Z formats, `0` for color).
    #[inline(always)]
    pub(crate) const fn new(base_blocks: u32, bw_blocks: u32, y: u32, z_xor: usize) -> Self {
        let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
        let page_y = ((y >> 5) * bw_b) as usize;
        let by = ((y & 31) >> 3) as usize;
        let ly = (y & 7) as usize;
        let col = ly >> 1;
        let cr = ly & 1;
        let row_base =
            (base_blocks as usize * WORDS_PER_BLOCK) + (page_y * WORDS_PER_PAGE) + (col << 4);
        let b = BLOCK_32[by];
        let blk_off = [
            ((b[0] as usize) ^ z_xor) * WORDS_PER_BLOCK,
            ((b[1] as usize) ^ z_xor) * WORDS_PER_BLOCK,
            ((b[2] as usize) ^ z_xor) * WORDS_PER_BLOCK,
            ((b[3] as usize) ^ z_xor) * WORDS_PER_BLOCK,
            ((b[4] as usize) ^ z_xor) * WORDS_PER_BLOCK,
            ((b[5] as usize) ^ z_xor) * WORDS_PER_BLOCK,
            ((b[6] as usize) ^ z_xor) * WORDS_PER_BLOCK,
            ((b[7] as usize) ^ z_xor) * WORDS_PER_BLOCK,
        ];
        let c = COL_32[cr];
        let col_off = [
            c[0] as usize,
            c[1] as usize,
            c[2] as usize,
            c[3] as usize,
            c[4] as usize,
            c[5] as usize,
            c[6] as usize,
            c[7] as usize,
        ];
        Self { row_base, blk_off, col_off }
    }

    /// Returns the wrapped 32-bit word address for column `x` on this scanline.
    #[inline(always)]
    pub(crate) const fn word_addr(&self, x: u32) -> usize {
        (self.row_base
            + ((x >> 6) as usize * WORDS_PER_PAGE)
            + self.blk_off[((x & 63) >> 3) as usize]
            + self.col_off[(x & 7) as usize])
            & (VRAM_WORDS - 1)
    }

    /// Returns the wrapped 32-bit word base for the 8-pixel block containing `x`
    /// (add `self.col_off[k]` for `k in 0..8`, wrapping at `VRAM_WORDS - 1`).
    #[inline(always)]
    pub(crate) const fn block_col_base(&self, x: u32) -> usize {
        (self.row_base
            + ((x >> 6) as usize * WORDS_PER_PAGE)
            + self.blk_off[((x & 63) >> 3) as usize])
            & (VRAM_WORDS - 1)
    }

    /// Returns the column word offset (`0..16`) for `lx = x & 7`.
    #[inline(always)]
    pub(crate) const fn col(&self, lx: usize) -> usize {
        self.col_off[lx]
    }
}

/// Precomputed per-scanline swizzle offsets for 16-bit VRAM formats
/// (`PSMCT16`, `PSMCT16S`, `PSMZ16`, `PSMZ16S`).
#[derive(Clone, Copy)]
pub(crate) struct RowCt16 {
    row_base: usize,
    blk_off: [usize; 4],
    col_off: [usize; 8],
}

impl RowCt16 {
    /// Builds scanline `y` swizzle offsets for 16-bit format `psm`.
    #[inline(always)]
    pub(crate) const fn new(base_blocks: u32, bw_blocks: u32, y: u32, psm: Psm) -> Self {
        let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
        let page_y = ((y >> 6) * bw_b) as usize;
        let by = ((y & 63) >> 3) as usize;
        let ly = (y & 7) as usize;
        let col = ly >> 1;
        let cr = ly & 1;
        let row_base =
            (base_blocks as usize * WORDS_PER_BLOCK) + (page_y * WORDS_PER_PAGE) + (col << 4);
        let z_xor = if matches!(psm, Psm::Z16 | Psm::Z16S) { 24usize } else { 0usize };
        let b = if matches!(psm, Psm::Ct16S | Psm::Z16S) { BLOCK_16S[by] } else { BLOCK_16[by] };
        let blk_off = [
            ((b[0] as usize) ^ z_xor) * WORDS_PER_BLOCK,
            ((b[1] as usize) ^ z_xor) * WORDS_PER_BLOCK,
            ((b[2] as usize) ^ z_xor) * WORDS_PER_BLOCK,
            ((b[3] as usize) ^ z_xor) * WORDS_PER_BLOCK,
        ];
        let c = COL_32[cr];
        let col_off = [
            c[0] as usize,
            c[1] as usize,
            c[2] as usize,
            c[3] as usize,
            c[4] as usize,
            c[5] as usize,
            c[6] as usize,
            c[7] as usize,
        ];
        Self { row_base, blk_off, col_off }
    }

    /// Returns `(word_addr, half_shift)` (`0` or `16`) for column `x`.
    #[inline(always)]
    pub(crate) const fn word_and_shift(&self, x: u32) -> (usize, u32) {
        let w = (self.row_base
            + ((x >> 6) as usize * WORDS_PER_PAGE)
            + self.blk_off[((x & 63) >> 4) as usize]
            + self.col_off[(x & 7) as usize])
            & (VRAM_WORDS - 1);
        let shift = ((x & 15) >> 3) * 16;
        (w, shift)
    }
}

/// Precomputed per-scanline swizzle offsets for `PSMT8` textures.
#[derive(Clone, Copy)]
pub(crate) struct RowCt8 {
    row_base: usize,
    blk_off: [usize; 8],
    col_off: [usize; 8],
    sub_base: usize,
}

impl RowCt8 {
    /// Builds scanline `y` swizzle offsets for `PSMT8`.
    #[inline(always)]
    pub(crate) const fn new(base_blocks: u32, bw_blocks: u32, y: u32) -> Self {
        let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
        let ppr_raw = bw_b >> 1;
        let pages_per_row = if ppr_raw == 0 { 1 } else { ppr_raw };
        let page_y = ((y >> 6) * pages_per_row) as usize;
        let by = ((y & 63) >> 4) as usize;
        let ly = (y & 15) as usize;
        let col = ly >> 2;
        let cy = ly & 3;
        let xor = ((col ^ (cy >> 1)) & 1) << 2;
        let cr = cy & 1;
        let row_base =
            (base_blocks as usize * WORDS_PER_BLOCK) + (page_y * WORDS_PER_PAGE) + (col << 4);
        let b = BLOCK_32[by];
        let blk_off = [
            (b[0] as usize) * WORDS_PER_BLOCK,
            (b[1] as usize) * WORDS_PER_BLOCK,
            (b[2] as usize) * WORDS_PER_BLOCK,
            (b[3] as usize) * WORDS_PER_BLOCK,
            (b[4] as usize) * WORDS_PER_BLOCK,
            (b[5] as usize) * WORDS_PER_BLOCK,
            (b[6] as usize) * WORDS_PER_BLOCK,
            (b[7] as usize) * WORDS_PER_BLOCK,
        ];
        let c = COL_32[cr];
        let col_off = [
            c[xor] as usize,
            c[1 ^ xor] as usize,
            c[2 ^ xor] as usize,
            c[3 ^ xor] as usize,
            c[4 ^ xor] as usize,
            c[5 ^ xor] as usize,
            c[6 ^ xor] as usize,
            c[7 ^ xor] as usize,
        ];
        Self { row_base, blk_off, col_off, sub_base: cy >> 1 }
    }

    /// Reads the 8-bit texel index at column `x` from `vram_words`.
    #[inline(always)]
    pub(crate) fn read(&self, vram_words: &[[u8; 4]], x: u32) -> u8 {
        let w = (self.row_base
            + ((x >> 7) as usize * WORDS_PER_PAGE)
            + self.blk_off[((x & 127) >> 4) as usize]
            + self.col_off[(x & 7) as usize])
            & (VRAM_WORDS - 1);
        let byte_idx = ((((x & 15) >> 3) as usize) << 1) | self.sub_base;
        vram_words[w][byte_idx]
    }
}

/// Precomputed per-scanline swizzle offsets for `PSMT4` textures.
#[derive(Clone, Copy)]
pub(crate) struct RowCt4 {
    row_base: usize,
    blk_off: [usize; 4],
    col_off: [usize; 8],
    sub_shift: u32,
}

impl RowCt4 {
    /// Builds scanline `y` swizzle offsets for `PSMT4`.
    #[inline(always)]
    pub(crate) const fn new(base_blocks: u32, bw_blocks: u32, y: u32) -> Self {
        let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
        let ppr_raw = bw_b >> 1;
        let pages_per_row = if ppr_raw == 0 { 1 } else { ppr_raw };
        let page_y = ((y >> 7) * pages_per_row) as usize;
        let by = ((y & 127) >> 4) as usize;
        let ly = (y & 15) as usize;
        let col = ly >> 2;
        let cy = ly & 3;
        let xor = ((col ^ (cy >> 1)) & 1) << 2;
        let cr = cy & 1;
        let row_base =
            (base_blocks as usize * WORDS_PER_BLOCK) + (page_y * WORDS_PER_PAGE) + (col << 4);
        let b = BLOCK_16[by];
        let blk_off = [
            (b[0] as usize) * WORDS_PER_BLOCK,
            (b[1] as usize) * WORDS_PER_BLOCK,
            (b[2] as usize) * WORDS_PER_BLOCK,
            (b[3] as usize) * WORDS_PER_BLOCK,
        ];
        let c = COL_32[cr];
        let col_off = [
            c[xor] as usize,
            c[1 ^ xor] as usize,
            c[2 ^ xor] as usize,
            c[3 ^ xor] as usize,
            c[4 ^ xor] as usize,
            c[5 ^ xor] as usize,
            c[6 ^ xor] as usize,
            c[7 ^ xor] as usize,
        ];
        Self { row_base, blk_off, col_off, sub_shift: (cy as u32 >> 1) * 4 }
    }

    /// Reads the 4-bit texel index at column `x` from `vram_words`.
    #[inline(always)]
    pub(crate) fn read(&self, vram_words: &[[u8; 4]], x: u32) -> u8 {
        let w = (self.row_base
            + ((x >> 7) as usize * WORDS_PER_PAGE)
            + self.blk_off[((x & 127) >> 5) as usize]
            + self.col_off[(x & 7) as usize])
            & (VRAM_WORDS - 1);
        let byte_idx = ((x & 31) >> 3) as usize;
        (vram_words[w][byte_idx] >> self.sub_shift) & 0x0F
    }
}

/// Fast VRAM 32-bit word address for `PSMCT32` / `PSMCT24` / `PSMT8H` / `PSMT4HL` / `PSMT4HH`.
#[inline(always)]
#[must_use]
pub const fn pixel_word_ct32(base_blocks: u32, bw_blocks: u32, x: u32, y: u32) -> usize {
    let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
    let page = (y >> 5) * bw_b + (x >> 6);
    let bx = ((x & 63) >> 3) as usize;
    let by = ((y & 31) >> 3) as usize;
    let block = BLOCK_32[by][bx] as usize;
    let lx = (x & 7) as usize;
    let ly = (y & 7) as usize;
    let word_in_block = ((ly >> 1) << 4) | (COL_32[ly & 1][lx] as usize);
    ((base_blocks as usize * WORDS_PER_BLOCK)
        + (page as usize * WORDS_PER_PAGE)
        + (block * WORDS_PER_BLOCK)
        + word_in_block)
        & (VRAM_WORDS - 1)
}

/// Fast VRAM 32-bit word address for `PSMZ32` / `PSMZ24`.
#[inline(always)]
#[must_use]
pub const fn pixel_word_z32(base_blocks: u32, bw_blocks: u32, x: u32, y: u32) -> usize {
    let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
    let page = (y >> 5) * bw_b + (x >> 6);
    let bx = ((x & 63) >> 3) as usize;
    let by = ((y & 31) >> 3) as usize;
    let block = (BLOCK_32[by][bx] ^ 24) as usize;
    let lx = (x & 7) as usize;
    let ly = (y & 7) as usize;
    let word_in_block = ((ly >> 1) << 4) | (COL_32[ly & 1][lx] as usize);
    ((base_blocks as usize * WORDS_PER_BLOCK)
        + (page as usize * WORDS_PER_PAGE)
        + (block * WORDS_PER_BLOCK)
        + word_in_block)
        & (VRAM_WORDS - 1)
}

/// Computes `(word_addr, sub_index)` in VRAM for pixel `(x, y)` in a buffer
/// starting at `base_blocks` (in units of 64 words) with width `bw_blocks` (in
/// units of 64 pixels), using the PlayStation 2 GS hardware page, block, and
/// column swizzle layout.
#[inline(always)]
#[must_use]
pub const fn pixel_location(
    base_blocks: u32,
    bw_blocks: u32,
    psm: Psm,
    x: u32,
    y: u32,
) -> (usize, u8) {
    let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
    match psm {
        Psm::Ct32 | Psm::Ct24 | Psm::Ct8H | Psm::Ct4Hl | Psm::Ct4Hh => {
            // Page 64x32 (8x4 blocks of 8x8), 4 columns of 8x2 words.
            let pages_per_row = bw_b;
            let page = (y >> 5) * pages_per_row + (x >> 6);
            let bx = ((x & 63) >> 3) as usize;
            let by = ((y & 31) >> 3) as usize;
            let block = BLOCK_32[by][bx] as usize;
            let lx = (x & 7) as usize;
            let ly = (y & 7) as usize;
            let col = ly >> 1;
            let word_in_block = (col << 4) | (COL_32[ly & 1][lx] as usize);
            let word = (base_blocks as usize * WORDS_PER_BLOCK)
                + (page as usize * WORDS_PER_PAGE)
                + (block * WORDS_PER_BLOCK)
                + word_in_block;
            (word & (VRAM_WORDS - 1), 0)
        }
        Psm::Z32 | Psm::Z24 => {
            // Page 64x32 (8x4 blocks of 8x8), Z block table = BLOCK_32 ^ 24.
            let pages_per_row = bw_b;
            let page = (y >> 5) * pages_per_row + (x >> 6);
            let bx = ((x & 63) >> 3) as usize;
            let by = ((y & 31) >> 3) as usize;
            let block = (BLOCK_32[by][bx] ^ 24) as usize;
            let lx = (x & 7) as usize;
            let ly = (y & 7) as usize;
            let col = ly >> 1;
            let word_in_block = (col << 4) | (COL_32[ly & 1][lx] as usize);
            let word = (base_blocks as usize * WORDS_PER_BLOCK)
                + (page as usize * WORDS_PER_PAGE)
                + (block * WORDS_PER_BLOCK)
                + word_in_block;
            (word & (VRAM_WORDS - 1), 0)
        }
        Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => {
            // Page 64x64 (4x8 blocks of 16x8), 4 columns of 16x2 halfwords.
            let pages_per_row = bw_b;
            let page = (y >> 6) * pages_per_row + (x >> 6);
            let bx = ((x & 63) >> 4) as usize;
            let by = ((y & 63) >> 3) as usize;
            let block = match psm {
                Psm::Ct16 => BLOCK_16[by][bx] as usize,
                Psm::Ct16S => BLOCK_16S[by][bx] as usize,
                Psm::Z16 => (BLOCK_16[by][bx] ^ 24) as usize,
                _ => (BLOCK_16S[by][bx] ^ 24) as usize,
            };
            let lx = (x & 15) as usize;
            let ly = (y & 7) as usize;
            let col = ly >> 1;
            let word_in_block = (col << 4) | (COL_32[ly & 1][lx & 7] as usize);
            let sub = (lx >> 3) as u8;
            let word = (base_blocks as usize * WORDS_PER_BLOCK)
                + (page as usize * WORDS_PER_PAGE)
                + (block * WORDS_PER_BLOCK)
                + word_in_block;
            (word & (VRAM_WORDS - 1), sub)
        }
        Psm::Ct8 => {
            // Page 128x64 (8x4 blocks of 16x16), 4 columns of 16x4 bytes.
            let ppr_raw = bw_b >> 1;
            let pages_per_row = if ppr_raw == 0 { 1 } else { ppr_raw };
            let page = (y >> 6) * pages_per_row + (x >> 7);
            let bx = ((x & 127) >> 4) as usize;
            let by = ((y & 63) >> 4) as usize;
            let block = BLOCK_32[by][bx] as usize;
            let lx = (x & 15) as usize;
            let ly = (y & 15) as usize;
            let col = ly >> 2;
            let cy = ly & 3;
            let xor = ((col ^ (cy >> 1)) & 1) << 2;
            let wx = (lx & 7) ^ xor;
            let word_in_block = (col << 4) | (COL_32[cy & 1][wx] as usize);
            let sub = (((lx >> 3) << 1) | (cy >> 1)) as u8;
            let word = (base_blocks as usize * WORDS_PER_BLOCK)
                + (page as usize * WORDS_PER_PAGE)
                + (block * WORDS_PER_BLOCK)
                + word_in_block;
            (word & (VRAM_WORDS - 1), sub)
        }
        Psm::Ct4 => {
            // Page 128x128 (4x8 blocks of 32x16), 4 columns of 32x4 nibbles.
            let ppr_raw = bw_b >> 1;
            let pages_per_row = if ppr_raw == 0 { 1 } else { ppr_raw };
            let page = (y >> 7) * pages_per_row + (x >> 7);
            let bx = ((x & 127) >> 5) as usize;
            let by = ((y & 127) >> 4) as usize;
            let block = BLOCK_16[by][bx] as usize;
            let lx = (x & 31) as usize;
            let ly = (y & 15) as usize;
            let col = ly >> 2;
            let cy = ly & 3;
            let xor = ((col ^ (cy >> 1)) & 1) << 2;
            let wx = (lx & 7) ^ xor;
            let word_in_block = (col << 4) | (COL_32[cy & 1][wx] as usize);
            let sub = (((lx >> 3) << 1) | (cy >> 1)) as u8;
            let word = (base_blocks as usize * WORDS_PER_BLOCK)
                + (page as usize * WORDS_PER_PAGE)
                + (block * WORDS_PER_BLOCK)
                + word_in_block;
            (word & (VRAM_WORDS - 1), sub)
        }
    }
}

/// Computes a conservative 512-bit mask of 8 KiB GS VRAM pages touched by a
/// pixel rectangle `(sx..sx+w, sy..sy+h)` in buffer `(base_blocks, bw_blocks, psm)`.
#[must_use]
pub fn rect_page_mask(
    base_blocks: u32,
    bw_blocks: u32,
    psm: Psm,
    sx: u32,
    sy: u32,
    w: u32,
    h: u32,
) -> [u64; 8] {
    if w == 0 || h == 0 {
        return [0; 8];
    }
    let bw_b = bw_blocks.max(1);
    let (pw, ph) = psm.page_dims();
    let pages_per_row = match psm {
        Psm::Ct8 | Psm::Ct4 => (bw_b >> 1).max(1),
        _ => bw_b,
    };
    let w_clamped = w.min(2048);
    let h_clamped = h.min(2048);
    let x0 = sx & 0x7FF;
    let y0 = sy & 0x7FF;
    let x_start = x0 / pw;
    let y_start = y0 / ph;
    let x_pages = ((x0 + w_clamped - 1) / pw) - x_start + 1;
    let y_pages = ((y0 + h_clamped - 1) / ph) - y_start + 1;
    let max_x_pages = 2048 / pw;
    let max_y_pages = 2048 / ph;
    let base_page = base_blocks / 32;
    let unaligned = (base_blocks & 31) != 0;
    let mut mask = [0u64; 8];
    for dy in 0..y_pages.min(max_y_pages) {
        let py = (y_start + dy) % max_y_pages;
        let row_base = py * pages_per_row;
        for dx in 0..x_pages.min(max_x_pages) {
            let px = (x_start + dx) % max_x_pages;
            let p0 = (base_page + row_base + px) as usize & 511;
            mask[p0 >> 6] |= 1u64 << (p0 & 63);
            if unaligned {
                let p1 = (p0 + 1) & 511;
                mask[p1 >> 6] |= 1u64 << (p1 & 63);
            }
        }
    }
    mask
}

/// Marks the exact 256-byte GS VRAM blocks (and their enclosing 8 KiB pages)
/// touched by transfer rectangle `(sx, sy, w, h)` in `(base_blocks, bw_blocks, psm)`.
///
/// Fully covered 8 KiB pages take an O(1) whole-page fast path; partially covered
/// pages mark only the exact intersecting 256-byte blocks.
#[allow(clippy::too_many_arguments)]
pub fn mark_rect_blocks(
    base_blocks: u32,
    bw_blocks: u32,
    psm: Psm,
    sx: u32,
    sy: u32,
    w: u32,
    h: u32,
    dirty_pages: &mut [u64; 8],
    dirty_blocks: &mut [u32; 512],
) {
    if w == 0 || h == 0 {
        return;
    }
    let bw_b = bw_blocks.max(1);
    let (pw, ph) = psm.page_dims();
    let (bw, bh) = match psm {
        Psm::Ct32 | Psm::Ct24 | Psm::Ct8H | Psm::Ct4Hl | Psm::Ct4Hh | Psm::Z32 | Psm::Z24 => {
            (8u32, 8u32)
        }
        Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => (16u32, 8u32),
        Psm::Ct8 => (16u32, 16u32),
        Psm::Ct4 => (32u32, 16u32),
    };
    let pages_per_row = match psm {
        Psm::Ct8 | Psm::Ct4 => (bw_b >> 1).max(1),
        _ => bw_b,
    };
    let w_clamped = w.min(2048);
    let h_clamped = h.min(2048);
    let x0 = sx & 0x7FF;
    let y0 = sy & 0x7FF;
    let x1 = x0 + w_clamped - 1;
    let y1 = y0 + h_clamped - 1;
    let x_start = x0 / pw;
    let y_start = y0 / ph;
    let x_end = x1 / pw;
    let y_end = y1 / ph;
    let max_x_pages = 2048 / pw;
    let max_y_pages = 2048 / ph;
    let base_page = base_blocks >> 5;
    let base_rem = base_blocks & 31;
    let z_xor = if matches!(psm, Psm::Z32 | Psm::Z24 | Psm::Z16 | Psm::Z16S) { 24u32 } else { 0 };

    for py_unwrapped in y_start..=y_end.min(y_start + max_y_pages - 1) {
        let py = py_unwrapped % max_y_pages;
        let row_base = py * pages_per_row;
        let ly0 = if py_unwrapped == y_start { y0 % ph } else { 0 };
        let ly1 = if py_unwrapped == y_end { y1 % ph } else { ph - 1 };
        let full_y = ly0 == 0 && ly1 == ph - 1;
        let by0 = (ly0 / bh) as usize;
        let by1 = (ly1 / bh) as usize;
        for px_unwrapped in x_start..=x_end.min(x_start + max_x_pages - 1) {
            let px = px_unwrapped % max_x_pages;
            let page_idx = row_base + px;
            let lx0 = if px_unwrapped == x_start { x0 % pw } else { 0 };
            let lx1 = if px_unwrapped == x_end { x1 % pw } else { pw - 1 };
            if full_y && lx0 == 0 && lx1 == pw - 1 {
                let p0 = (base_page + page_idx) as usize & 511;
                if base_rem == 0 {
                    dirty_pages[p0 >> 6] |= 1u64 << (p0 & 63);
                    dirty_blocks[p0] = u32::MAX;
                } else {
                    let lo_mask = u32::MAX << base_rem;
                    let hi_mask = u32::MAX >> (32 - base_rem);
                    dirty_pages[p0 >> 6] |= 1u64 << (p0 & 63);
                    dirty_blocks[p0] |= lo_mask;
                    let p1 = (p0 + 1) & 511;
                    dirty_pages[p1 >> 6] |= 1u64 << (p1 & 63);
                    dirty_blocks[p1] |= hi_mask;
                }
                continue;
            }
            let bx0 = (lx0 / bw) as usize;
            let bx1 = (lx1 / bw) as usize;
            let page_blk_base = base_blocks + page_idx * 32;
            for by in by0..=by1 {
                for bx in bx0..=bx1 {
                    let b_in_page = match psm {
                        Psm::Ct32
                        | Psm::Ct24
                        | Psm::Ct8H
                        | Psm::Ct4Hl
                        | Psm::Ct4Hh
                        | Psm::Z32
                        | Psm::Z24
                        | Psm::Ct8 => u32::from(BLOCK_32[by][bx]) ^ z_xor,
                        Psm::Ct16 | Psm::Z16 | Psm::Ct4 => u32::from(BLOCK_16[by][bx]) ^ z_xor,
                        Psm::Ct16S | Psm::Z16S => u32::from(BLOCK_16S[by][bx]) ^ z_xor,
                    };
                    let blk = (page_blk_base + b_in_page) as usize & 0x3FFF;
                    let p = blk >> 5;
                    dirty_pages[p >> 6] |= 1u64 << (p & 63);
                    dirty_blocks[p] |= 1u32 << (blk & 31);
                }
            }
        }
    }
}

/// Reads the raw pixel value (width according to `psm`) at `(x, y)`.
#[inline(always)]
#[must_use]
pub fn read_pixel_raw(
    vram: &[u8],
    base_blocks: u32,
    bw_blocks: u32,
    psm: Psm,
    x: u32,
    y: u32,
) -> u32 {
    let (word_addr, sub) = pixel_location(base_blocks, bw_blocks, psm, x, y);
    let w = read_word(vram, word_addr);
    match psm {
        Psm::Ct32 | Psm::Z32 => w,
        Psm::Ct24 | Psm::Z24 => w & 0x00FF_FFFF,
        Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => (w >> (u32::from(sub) * 16)) & 0xFFFF,
        Psm::Ct8 => (w >> (u32::from(sub) * 8)) & 0xFF,
        Psm::Ct4 => (w >> (u32::from(sub) * 4)) & 0x0F,
        Psm::Ct8H => (w >> 24) & 0xFF,
        Psm::Ct4Hl => (w >> 24) & 0x0F,
        Psm::Ct4Hh => (w >> 28) & 0x0F,
    }
}

/// Writes a raw pixel value (width according to `psm`) at `(x, y)`, preserving
/// unowned bits of shared 32-bit words (`PSMCT24`, `PSMZ24`, `PSMCT8H`,
/// `PSMCT4HL`, `PSMCT4HH`).
#[inline(always)]
pub fn write_pixel_raw(
    vram: &mut [u8],
    base_blocks: u32,
    bw_blocks: u32,
    psm: Psm,
    x: u32,
    y: u32,
    value: u32,
) {
    let (word_addr, sub) = pixel_location(base_blocks, bw_blocks, psm, x, y);
    match psm {
        Psm::Ct32 | Psm::Z32 => write_word(vram, word_addr, value),
        Psm::Ct24 | Psm::Z24 => {
            let old = read_word(vram, word_addr);
            write_word(vram, word_addr, (old & 0xFF00_0000) | (value & 0x00FF_FFFF));
        }
        Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => {
            let shift = u32::from(sub) * 16;
            let old = read_word(vram, word_addr);
            let updated = (old & !(0xFFFF << shift)) | ((value & 0xFFFF) << shift);
            write_word(vram, word_addr, updated);
        }
        Psm::Ct8 => {
            let shift = u32::from(sub) * 8;
            let old = read_word(vram, word_addr);
            let updated = (old & !(0xFF << shift)) | ((value & 0xFF) << shift);
            write_word(vram, word_addr, updated);
        }
        Psm::Ct4 => {
            let shift = u32::from(sub) * 4;
            let old = read_word(vram, word_addr);
            let updated = (old & !(0x0F << shift)) | ((value & 0x0F) << shift);
            write_word(vram, word_addr, updated);
        }
        Psm::Ct8H => {
            let old = read_word(vram, word_addr);
            write_word(vram, word_addr, (old & 0x00FF_FFFF) | ((value & 0xFF) << 24));
        }
        Psm::Ct4Hl => {
            let old = read_word(vram, word_addr);
            write_word(vram, word_addr, (old & 0xF0FF_FFFF) | ((value & 0x0F) << 24));
        }
        Psm::Ct4Hh => {
            let old = read_word(vram, word_addr);
            write_word(vram, word_addr, (old & 0x0FFF_FFFF) | ((value & 0x0F) << 28));
        }
    }
}

/// Fast paired 32-bit VRAM write for two horizontally adjacent pixels
/// `(x, y)` and `(x + 1, y)` when `(x & 1) == 0` in `PSMCT32` / `PSMZ32`.
#[inline(always)]
pub fn write_ct32_pair(
    vram: &mut [u8],
    base_blocks: u32,
    bw_blocks: u32,
    psm: Psm,
    x: u32,
    y: u32,
    value: u64,
) {
    if vram.len() < VRAM_LEN {
        return;
    }
    let word = if matches!(psm, Psm::Z32) {
        pixel_word_z32(base_blocks, bw_blocks, x, y)
    } else {
        pixel_word_ct32(base_blocks, bw_blocks, x, y)
    };
    let off = word * 4;
    vram[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

/// Fast quad 16-bit VRAM write for four horizontally adjacent pixels
/// `(x..x + 4, y)` when `(x & 3) == 0` in `PSMCT16`/`PSMCT16S`/`PSMZ16`/`PSMZ16S`.
#[inline(always)]
pub fn write_ct16_quad(
    vram: &mut [u8],
    base_blocks: u32,
    bw_blocks: u32,
    psm: Psm,
    x: u32,
    y: u32,
    value: u64,
) {
    if vram.len() < VRAM_LEN {
        return;
    }
    let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
    let page = (y >> 6) * bw_b + (x >> 6);
    let bx = ((x & 63) >> 4) as usize;
    let by = ((y & 63) >> 3) as usize;
    let block = match psm {
        Psm::Ct16 => BLOCK_16[by][bx] as usize,
        Psm::Ct16S => BLOCK_16S[by][bx] as usize,
        Psm::Z16 => (BLOCK_16[by][bx] ^ 24) as usize,
        _ => (BLOCK_16S[by][bx] ^ 24) as usize,
    };
    let lx0 = (x & 7) as usize;
    let ly = (y & 7) as usize;
    let col = ly >> 1;
    let base_col = (base_blocks as usize * WORDS_PER_BLOCK)
        + (page as usize * WORDS_PER_PAGE)
        + (block * WORDS_PER_BLOCK)
        + (col << 4);
    let sub_byte = (((x & 15) >> 3) as usize) * 2;
    let row = &COL_32[ly & 1];
    let bytes = value.to_le_bytes();
    for i in 0..4usize {
        let w = (base_col + usize::from(row[lx0 + i])) & (VRAM_WORDS - 1);
        let off = w * 4 + sub_byte;
        vram[off] = bytes[i * 2];
        vram[off + 1] = bytes[i * 2 + 1];
    }
}

/// Fast 8-pixel VRAM write for eight horizontally adjacent pixels
/// `(x..x + 8, y)` when `(x & 7) == 0` in `PSMT8`.
#[inline(always)]
pub fn write_ct8_oct(
    vram: &mut [u8],
    base_blocks: u32,
    bw_blocks: u32,
    x: u32,
    y: u32,
    value: u64,
) {
    if vram.len() < VRAM_LEN {
        return;
    }
    let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
    let ppr_raw = bw_b >> 1;
    let pages_per_row = if ppr_raw == 0 { 1 } else { ppr_raw };
    let page = (y >> 6) * pages_per_row + (x >> 7);
    let bx = ((x & 127) >> 4) as usize;
    let by = ((y & 63) >> 4) as usize;
    let block = BLOCK_32[by][bx] as usize;
    let ly = (y & 15) as usize;
    let col = ly >> 2;
    let cy = ly & 3;
    let xor = ((col ^ (cy >> 1)) & 1) << 2;
    let sub = ((((x & 15) >> 3) as usize) << 1) | (cy >> 1);
    let base_col = (base_blocks as usize * WORDS_PER_BLOCK)
        + (page as usize * WORDS_PER_PAGE)
        + (block * WORDS_PER_BLOCK)
        + (col << 4);
    let row = &COL_32[cy & 1];
    let bytes = value.to_le_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        let w = (base_col + usize::from(row[i ^ xor])) & (VRAM_WORDS - 1);
        vram[w * 4 + sub] = b;
    }
}

/// Fast 16-pixel VRAM write for sixteen horizontally adjacent pixels
/// `(x..x + 16, y)` when `(x & 15) == 0` in `PSMT4`.
#[inline(always)]
pub fn write_ct4_hex(
    vram: &mut [u8],
    base_blocks: u32,
    bw_blocks: u32,
    x: u32,
    y: u32,
    value: u64,
) {
    if vram.len() < VRAM_LEN {
        return;
    }
    let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
    let ppr_raw = bw_b >> 1;
    let pages_per_row = if ppr_raw == 0 { 1 } else { ppr_raw };
    let page = (y >> 7) * pages_per_row + (x >> 7);
    let bx = ((x & 127) >> 5) as usize;
    let by = ((y & 127) >> 4) as usize;
    let block = BLOCK_16[by][bx] as usize;
    let ly = (y & 15) as usize;
    let col = ly >> 2;
    let cy = ly & 3;
    let xor = ((col ^ (cy >> 1)) & 1) << 2;
    let base_col = (base_blocks as usize * WORDS_PER_BLOCK)
        + (page as usize * WORDS_PER_PAGE)
        + (block * WORDS_PER_BLOCK)
        + (col << 4);
    let row = &COL_32[cy & 1];
    let byte_idx0 = ((x & 31) >> 3) as usize; // 0 or 2
    let byte_idx1 = byte_idx0 + 1; // 1 or 3
    let hi_nib = (cy >> 1) != 0;
    let lo_half = value as u32;
    let hi_half = (value >> 32) as u32;
    if hi_nib {
        for i in 0..8usize {
            let w = (base_col + usize::from(row[i ^ xor])) & (VRAM_WORDS - 1);
            let off = w * 4;
            let n0 = ((lo_half >> (i * 4)) & 0x0F) as u8;
            let n1 = ((hi_half >> (i * 4)) & 0x0F) as u8;
            vram[off + byte_idx0] = (vram[off + byte_idx0] & 0x0F) | (n0 << 4);
            vram[off + byte_idx1] = (vram[off + byte_idx1] & 0x0F) | (n1 << 4);
        }
    } else {
        for i in 0..8usize {
            let w = (base_col + usize::from(row[i ^ xor])) & (VRAM_WORDS - 1);
            let off = w * 4;
            let n0 = ((lo_half >> (i * 4)) & 0x0F) as u8;
            let n1 = ((hi_half >> (i * 4)) & 0x0F) as u8;
            vram[off + byte_idx0] = (vram[off + byte_idx0] & 0xF0) | n0;
            vram[off + byte_idx1] = (vram[off + byte_idx1] & 0xF0) | n1;
        }
    }
}

/// Fast 16-pixel VRAM write for sixteen horizontally adjacent pixels
/// `(x..x + 16, y)` when `(x & 15) == 0` in `PSMT8` (one 128-bit quadword,
/// single page/block swizzle computation).
#[inline(always)]
pub fn write_ct8_16(
    vram: &mut [u8],
    base_blocks: u32,
    bw_blocks: u32,
    x: u32,
    y: u32,
    lo: u64,
    hi: u64,
) {
    if vram.len() < VRAM_LEN {
        return;
    }
    let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
    let ppr_raw = bw_b >> 1;
    let pages_per_row = if ppr_raw == 0 { 1 } else { ppr_raw };
    let page = (y >> 6) * pages_per_row + (x >> 7);
    let bx = ((x & 127) >> 4) as usize;
    let by = ((y & 63) >> 4) as usize;
    let block = BLOCK_32[by][bx] as usize;
    let ly = (y & 15) as usize;
    let col = ly >> 2;
    let cy = ly & 3;
    let xor = ((col ^ (cy >> 1)) & 1) << 2;
    let sub0 = cy >> 1;
    let sub1 = 2 | sub0;
    let base_col = (base_blocks as usize * WORDS_PER_BLOCK)
        + (page as usize * WORDS_PER_PAGE)
        + (block * WORDS_PER_BLOCK)
        + (col << 4);
    let row = &COL_32[cy & 1];
    let b0 = lo.to_le_bytes();
    let b1 = hi.to_le_bytes();
    for i in 0..8usize {
        let w = (base_col + usize::from(row[i ^ xor])) & (VRAM_WORDS - 1);
        let off = w * 4;
        vram[off + sub0] = b0[i];
        vram[off + sub1] = b1[i];
    }
}

/// Fast 32-pixel VRAM write for thirty-two horizontally adjacent pixels
/// `(x..x + 32, y)` when `(x & 31) == 0` in `PSMT4` (one 128-bit quadword,
/// single page/block swizzle computation).
#[inline(always)]
pub fn write_ct4_32(
    vram: &mut [u8],
    base_blocks: u32,
    bw_blocks: u32,
    x: u32,
    y: u32,
    lo: u64,
    hi: u64,
) {
    if vram.len() < VRAM_LEN {
        return;
    }
    let bw_b = if bw_blocks == 0 { 1 } else { bw_blocks };
    let ppr_raw = bw_b >> 1;
    let pages_per_row = if ppr_raw == 0 { 1 } else { ppr_raw };
    let page = (y >> 7) * pages_per_row + (x >> 7);
    let bx = ((x & 127) >> 5) as usize;
    let by = ((y & 127) >> 4) as usize;
    let block = BLOCK_16[by][bx] as usize;
    let ly = (y & 15) as usize;
    let col = ly >> 2;
    let cy = ly & 3;
    let xor = ((col ^ (cy >> 1)) & 1) << 2;
    let base_col = (base_blocks as usize * WORDS_PER_BLOCK)
        + (page as usize * WORDS_PER_PAGE)
        + (block * WORDS_PER_BLOCK)
        + (col << 4);
    let row = &COL_32[cy & 1];
    let hi_nib = (cy >> 1) != 0;
    let w0 = lo as u32;
    let w1 = (lo >> 32) as u32;
    let w2 = hi as u32;
    let w3 = (hi >> 32) as u32;
    if hi_nib {
        for i in 0..8usize {
            let w = (base_col + usize::from(row[i ^ xor])) & (VRAM_WORDS - 1);
            let off = w * 4;
            let sh = i * 4;
            vram[off] = (vram[off] & 0x0F) | ((((w0 >> sh) & 0x0F) as u8) << 4);
            vram[off + 1] = (vram[off + 1] & 0x0F) | ((((w1 >> sh) & 0x0F) as u8) << 4);
            vram[off + 2] = (vram[off + 2] & 0x0F) | ((((w2 >> sh) & 0x0F) as u8) << 4);
            vram[off + 3] = (vram[off + 3] & 0x0F) | ((((w3 >> sh) & 0x0F) as u8) << 4);
        }
    } else {
        for i in 0..8usize {
            let w = (base_col + usize::from(row[i ^ xor])) & (VRAM_WORDS - 1);
            let off = w * 4;
            let sh = i * 4;
            vram[off] = (vram[off] & 0xF0) | (((w0 >> sh) & 0x0F) as u8);
            vram[off + 1] = (vram[off + 1] & 0xF0) | (((w1 >> sh) & 0x0F) as u8);
            vram[off + 2] = (vram[off + 2] & 0xF0) | (((w2 >> sh) & 0x0F) as u8);
            vram[off + 3] = (vram[off + 3] & 0xF0) | (((w3 >> sh) & 0x0F) as u8);
        }
    }
}

/// Reads a framebuffer color pixel as 32-bit RGBA8888.
#[inline]
#[must_use]
pub fn read_fb_rgba32(
    vram: &[u8],
    base_blocks: u32,
    bw_blocks: u32,
    psm: Psm,
    x: u32,
    y: u32,
) -> u32 {
    let raw = read_pixel_raw(vram, base_blocks, bw_blocks, psm, x, y);
    match psm {
        Psm::Ct32 | Psm::Z32 => raw,
        Psm::Ct24 | Psm::Z24 => raw | 0x8000_0000,
        Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => rgba5551_to_rgba32(raw as u16),
        _ => raw,
    }
}

/// Writes a 32-bit RGBA8888 color into the framebuffer, converting to `psm`
/// after `FBMASK` has already been applied (ps2tek, "GS Frame and Z Buffers").
#[inline]
pub fn write_fb_rgba32(
    vram: &mut [u8],
    base_blocks: u32,
    bw_blocks: u32,
    psm: Psm,
    x: u32,
    y: u32,
    rgba32: u32,
) {
    let packed = match psm {
        Psm::Ct32 | Psm::Z32 => rgba32,
        Psm::Ct24 | Psm::Z24 => rgba32 & 0x00FF_FFFF,
        Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => u32::from(rgba32_to_rgba5551(rgba32)),
        _ => rgba32,
    };
    write_pixel_raw(vram, base_blocks, bw_blocks, psm, x, y, packed);
}

/// Masks a 32-bit incoming Z value to the width of `psm` (ps2tek, "GS Frame
/// and Z Buffers").
#[inline]
#[must_use]
pub const fn mask_z_for_psm(z: u32, psm: Psm) -> u32 {
    match psm {
        Psm::Z24 | Psm::Ct24 => z & 0x00FF_FFFF,
        Psm::Z16 | Psm::Z16S | Psm::Ct16 | Psm::Ct16S => z & 0xFFFF,
        _ => z,
    }
}
