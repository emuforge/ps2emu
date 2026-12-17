//! GS local memory (4 MB VRAM) and pixel storage formats (`PSM`).
//!
//! Format codes, base-pointer units (`words / 2048` for pages, `words / 64`
//! for blocks), and 8 KB page dimensions are from ps2tek ("Memory Map", "GS
//! Frame and Z Buffers", "GS Transfers", "GS Textures", "GS Special Effects").
//!
//! **Not known yet:** ps2tek notes that color, depth, 16-bit, 8-bit, and 4-bit
//! formats are swizzled differently inside each 8 KB page, but does not give
//! the block and column lookup tables. Until a public specification or
//! ps2autotests `gs/` settles those tables, pixels inside each 8 KB page are
//! laid out row-major while preserving exact page size, block base alignment,
//! 4 MB wrap-around, and shared 32-bit word packing for 24-bit and high-byte
//! formats (`PSMCT24`, `PSMCT8H`, `PSMCT4HL`, `PSMCT4HH`).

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

/// Computes `(word_addr, sub_index)` in VRAM for pixel `(x, y)` in a buffer
/// starting at `base_blocks` (in units of 64 words) with width `bw_blocks` (in
/// units of 64 pixels).
///
/// Provisional block-tiled intra-page layout: each 8 KB page (2,048 words) is
/// partitioned into 32 blocks of 64 words tiled in 2x2 block quads so single
/// blocks (`8x8` 32-bit, `16x8` 16-bit, `16x16` 8-bit, `32x16` 4-bit) and
/// 4-block (`16x16` 32-bit CLUT) regions remain contiguous and never collide
/// across adjacent `base_blocks`. Exact hardware intra-page block/column
/// swizzle tables are not in ps2tek and remain listed under `Not known yet` in
/// `docs/hw/gs.md`.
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
    let (pw_shift, ph_shift, bw_shift, bh_shift, bx_half_shift, sub_shift) = match psm {
        // page 64x32, block 8x8 -> 8x4 blocks/page (blocks_x/2 = 4 = 1<<2), 1 px/word
        Psm::Ct32 | Psm::Ct24 | Psm::Ct8H | Psm::Ct4Hl | Psm::Ct4Hh | Psm::Z32 | Psm::Z24 => {
            (6u32, 5u32, 3u32, 3u32, 2u32, 0u32)
        }
        // page 64x64, block 16x8 -> 4x8 blocks/page (blocks_x/2 = 2 = 1<<1), 2 px/word
        Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => (6, 6, 4, 3, 1, 1),
        // page 128x64, block 16x16 -> 8x4 blocks/page (blocks_x/2 = 4 = 1<<2), 4 px/word
        Psm::Ct8 => (7, 6, 4, 4, 2, 2),
        // page 128x128, block 32x16 -> 4x8 blocks/page (blocks_x/2 = 2 = 1<<1), 8 px/word
        Psm::Ct4 => (7, 7, 5, 4, 1, 3),
    };
    // `bw_pixels = bw_b << 6`; `pages_per_row = (bw_pixels >> pw_shift).max(1)`.
    let ppr_raw = (bw_b << 6) >> pw_shift;
    let pages_per_row = if ppr_raw == 0 { 1 } else { ppr_raw };
    let page_x = x >> pw_shift;
    let page_y = y >> ph_shift;
    let in_x = x & ((1u32 << pw_shift) - 1);
    let in_y = y & ((1u32 << ph_shift) - 1);
    let bx = in_x >> bw_shift;
    let by = in_y >> bh_shift;
    let block_in_page =
        ((((by >> 1) << bx_half_shift) + (bx >> 1)) << 2) | ((by & 1) << 1) | (bx & 1);
    let block_base = (base_blocks as usize * WORDS_PER_BLOCK)
        + ((page_y * pages_per_row + page_x) as usize * WORDS_PER_PAGE)
        + (block_in_page as usize * WORDS_PER_BLOCK);
    let lx = in_x & ((1u32 << bw_shift) - 1);
    let ly = in_y & ((1u32 << bh_shift) - 1);
    let linear = ((ly << bw_shift) | lx) as usize;
    let sub_mask = (1usize << sub_shift) - 1;
    ((block_base + (linear >> sub_shift)) & (VRAM_WORDS - 1), (linear & sub_mask) as u8)
}

/// Reads the raw pixel value (width according to `psm`) at `(x, y)`.
#[inline]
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
#[inline]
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
