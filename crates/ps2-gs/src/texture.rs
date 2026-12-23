//! GS texture sampling, CLUT cache management, and texture color functions.
//!
//! `TEX0`/`TEX1`/`TEX2` fields, LOD calculation, `STQ` -> `UV` conversion,
//! CLUT cache control (`CLD` 0..=5), `CSM1`/`CSM2` (`TEXCLUT`) CLUT layout,
//! `CLAMP_1/2` coordinate wrap/clamp/region modes, `TEXA` alpha expansion, and
//! the four color functions (`Modulate`, `Decal`, `Highlight`, `Highlight2`)
//! follow ps2tek ("GS Textures") and public PS2 GS register specifications.

use crate::regs::{Context, Tex0Config};
use crate::vram::{
    Psm, VRAM_LEN, VRAM_WORDS, block_32, col_32, read_pixel_raw, rgb24_to_rgba32_texa,
    rgba5551_to_rgba32_texa,
};
use forge_state::state_struct;

/// Precomputed word offsets (within the 4-block CSM1 CT32 CLUT region) for all
/// 256 swizzled CSM1 palette entries (entries 8..15 <-> 16..23 swapped per 32).
const CSM1_256_CT32_WORDS: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let sw = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1);
        let x = sw & 0x0F;
        let y = sw >> 4;
        let blk = block_32(y >> 3, x >> 3);
        let ly = y & 7;
        let wib = ((ly >> 1) << 4) | col_32(ly & 1, x & 7);
        t[i] = (blk * 64 + wib) as u16;
        i += 1;
    }
    t
};

/// Precomputed halfword offsets (`(word << 1) | sub`, within the 2-block CSM1
/// CT16/CT16S CLUT region) for all 256 swizzled CSM1 palette entries.
const CSM1_256_CT16_HALVES: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let sw = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1);
        let x = sw & 0x0F;
        let y = sw >> 4;
        // For x < 16 and y < 16, both BLOCK_16[by][0] and BLOCK_16S[by][0] equal `by` (0 or 1).
        let blk = y >> 3;
        let ly = y & 7;
        let wib = ((ly >> 1) << 4) | col_32(ly & 1, x & 7);
        let word = blk * 64 + wib;
        let sub = x >> 3;
        t[i] = ((word << 1) | sub) as u16;
        i += 1;
    }
    t
};

/// Precomputed word offsets (within block 0) for 16-entry CSM1 CT32 CLUTs (8x2).
const CSM1_16_CT32_WORDS: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut i = 0usize;
    while i < 16 {
        let x = i & 7;
        let y = i >> 3;
        t[i] = col_32(y, x) as u8;
        i += 1;
    }
    t
};

/// Precomputed halfword offsets (within block 0) for 16-entry CSM1 CT16/CT16S CLUTs (8x2).
const CSM1_16_CT16_HALVES: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut i = 0usize;
    while i < 16 {
        let x = i & 7;
        let y = i >> 3;
        t[i] = (col_32(y, x) << 1) as u8;
        i += 1;
    }
    t
};

/// Number of 32-bit entries in the lower half of the GS CLUT cache (256 entries
/// for 32-bit palettes; 512 entries total across `entries` and `entries_hi` for
/// 16-bit palettes).
pub const CLUT_ENTRIES: usize = 256;

/// Decoded `CLAMP_1/2` texture coordinate wrap/clamp configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClampConfig {
    /// Horizontal wrap mode (`0=REPEAT`, `1=CLAMP`, `2=REGION_CLAMP`, `3=REGION_REPEAT`).
    pub wms: u8,
    /// Vertical wrap mode (`0=REPEAT`, `1=CLAMP`, `2=REGION_CLAMP`, `3=REGION_REPEAT`).
    pub wmt: u8,
    /// Lower U bound (`REGION_CLAMP`) or U mask (`REGION_REPEAT`).
    pub minu: u32,
    /// Upper U bound (`REGION_CLAMP`) or U offset (`REGION_REPEAT`).
    pub maxu: u32,
    /// Lower V bound (`REGION_CLAMP`) or V mask (`REGION_REPEAT`).
    pub minv: u32,
    /// Upper V bound (`REGION_CLAMP`) or V offset (`REGION_REPEAT`).
    pub maxv: u32,
}

impl ClampConfig {
    /// Decodes a 64-bit `CLAMP_1/2` register value.
    #[inline]
    #[must_use]
    pub const fn from_u64(v: u64) -> Self {
        Self {
            wms: (v & 0x3) as u8,
            wmt: ((v >> 2) & 0x3) as u8,
            minu: ((v >> 4) & 0x3FF) as u32,
            maxu: ((v >> 14) & 0x3FF) as u32,
            minv: ((v >> 24) & 0x3FF) as u32,
            maxv: ((v >> 34) & 0x3FF) as u32,
        }
    }
}

/// Non-serialized generation counter bumped whenever the CLUT cache contents
/// change, allowing hardware backends to skip per-primitive CLUT hashing.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClutGen(pub u64);

impl PartialEq for ClutGen {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for ClutGen {}

/// On-chip CLUT cache and `CBP0`/`CBP1` tracking registers (ps2tek, "GS
/// Textures", `TEX0` bits 61..=63).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClutCache {
    /// Cached RGBA8888 palette entries `0..256`.
    pub entries: [u32; CLUT_ENTRIES],
    /// `CBP0`: cached CLUT base pointer 0 (`u16::MAX` when uninitialized).
    pub cbp0: u16,
    /// `CBP1`: cached CLUT base pointer 1 (`u16::MAX` when uninitialized).
    pub cbp1: u16,
    /// Cached RGBA8888 palette entries `256..512` (used by 16-bit CLUTs with `CSA >= 16`).
    pub entries_hi: [u32; CLUT_ENTRIES],
    /// Non-serialized generation counter bumped whenever entries are reloaded.
    pub generation: ClutGen,
}

impl Default for ClutCache {
    fn default() -> Self {
        Self {
            entries: [0; CLUT_ENTRIES],
            cbp0: u16::MAX,
            cbp1: u16::MAX,
            entries_hi: [0; CLUT_ENTRIES],
            generation: ClutGen(1),
        }
    }
}

// Keep v1 layout (`entries`, `cbp0`, `cbp1`) in `state_struct!`; `entries_hi`
// is serialized in `Gs::state_section` when `version >= 2`.
state_struct!(ClutCache { entries, cbp0, cbp1 } skip { entries_hi, generation });

impl ClutCache {
    /// Reads a cached RGBA8888 palette entry (`0..512`).
    #[inline]
    #[must_use]
    pub const fn get(&self, idx: usize) -> u32 {
        let i = idx & 0x1FF;
        if i < CLUT_ENTRIES { self.entries[i] } else { self.entries_hi[i - CLUT_ENTRIES] }
    }

    /// Writes a cached RGBA8888 palette entry (`0..512`).
    #[inline]
    pub fn set(&mut self, idx: usize, rgba: u32) {
        let i = idx & 0x1FF;
        if i < CLUT_ENTRIES {
            self.entries[i] = rgba;
        } else {
            self.entries_hi[i - CLUT_ENTRIES] = rgba;
        }
    }

    /// Bumps the non-serialized CLUT generation counter.
    #[inline]
    pub fn bump_generation(&mut self) {
        self.generation.0 = self.generation.0.wrapping_add(1).max(1);
    }

    /// Applies `TEX0`/`TEX2` CLUT cache load control (`CLD` bits 61..=63;
    /// ps2tek, "GS Textures"):
    /// - `0`: do not reload
    /// - `1`: reload cache
    /// - `2`: reload cache and copy `CBP` to `CBP0`
    /// - `3`: reload cache and copy `CBP` to `CBP1`
    /// - `4`: if `CBP != CBP0`, reload cache and copy `CBP` to `CBP0`
    /// - `5`: if `CBP != CBP1`, reload cache and copy `CBP` to `CBP1`
    pub fn maybe_reload(&mut self, vram: &[u8], tex0: Tex0Config, texclut: u64, texa: u64) {
        let cbp = tex0.cbp as u16;
        let should_reload = match tex0.cld {
            1 => true,
            2 => {
                self.cbp0 = cbp;
                true
            }
            3 => {
                self.cbp1 = cbp;
                true
            }
            4 if cbp != self.cbp0 => {
                self.cbp0 = cbp;
                true
            }
            5 if cbp != self.cbp1 => {
                self.cbp1 = cbp;
                true
            }
            _ => false,
        };
        if !should_reload {
            return;
        }
        let count = tex0.psm.clut_entries();
        if count == 0 {
            return;
        }
        let is_16bit = matches!(tex0.cpsm, Psm::Ct16 | Psm::Ct16S);
        let entry_mask = if is_16bit { 0x1FF } else { 0xFF };
        let base_offset = if tex0.csm2 {
            0
        } else {
            let csa = if is_16bit { usize::from(tex0.csa) } else { usize::from(tex0.csa & 0x0F) };
            csa * 16
        };

        let mut changed = false;
        if !tex0.csm2 && vram.len() >= VRAM_LEN {
            const WORD_MASK: usize = VRAM_WORDS - 1;
            const HALF_MASK: usize = VRAM_WORDS * 2 - 1;
            let base_words = (tex0.cbp as usize) << 6;
            if is_16bit {
                let halves = vram[..VRAM_LEN].as_chunks::<2>().0;
                let base_halves = base_words << 1;
                if count == 256 {
                    for (i, &hoff) in CSM1_256_CT16_HALVES.iter().enumerate() {
                        let raw = u16::from_le_bytes(
                            halves[(base_halves + usize::from(hoff)) & HALF_MASK],
                        );
                        let rgba = rgba5551_to_rgba32_texa(raw, texa);
                        let idx = (base_offset + i) & entry_mask;
                        let slot = if idx < CLUT_ENTRIES {
                            &mut self.entries[idx]
                        } else {
                            &mut self.entries_hi[idx - CLUT_ENTRIES]
                        };
                        if *slot != rgba {
                            *slot = rgba;
                            changed = true;
                        }
                    }
                } else {
                    for (i, &hoff) in CSM1_16_CT16_HALVES.iter().enumerate() {
                        let raw = u16::from_le_bytes(
                            halves[(base_halves + usize::from(hoff)) & HALF_MASK],
                        );
                        let rgba = rgba5551_to_rgba32_texa(raw, texa);
                        let idx = (base_offset + i) & entry_mask;
                        let slot = if idx < CLUT_ENTRIES {
                            &mut self.entries[idx]
                        } else {
                            &mut self.entries_hi[idx - CLUT_ENTRIES]
                        };
                        if *slot != rgba {
                            *slot = rgba;
                            changed = true;
                        }
                    }
                }
            } else {
                let words = vram[..VRAM_LEN].as_chunks::<4>().0;
                let mask24 = if matches!(tex0.cpsm, Psm::Ct24) { 0x00FF_FFFFu32 } else { u32::MAX };
                if count == 256 && base_offset == 0 {
                    for (i, &woff) in CSM1_256_CT32_WORDS.iter().enumerate() {
                        let rgba =
                            u32::from_le_bytes(words[(base_words + usize::from(woff)) & WORD_MASK])
                                & mask24;
                        if self.entries[i] != rgba {
                            self.entries[i] = rgba;
                            changed = true;
                        }
                    }
                } else if count == 256 {
                    for (i, &woff) in CSM1_256_CT32_WORDS.iter().enumerate() {
                        let rgba =
                            u32::from_le_bytes(words[(base_words + usize::from(woff)) & WORD_MASK])
                                & mask24;
                        let idx = (base_offset + i) & 0xFF;
                        if self.entries[idx] != rgba {
                            self.entries[idx] = rgba;
                            changed = true;
                        }
                    }
                } else {
                    for (i, &woff) in CSM1_16_CT32_WORDS.iter().enumerate() {
                        let rgba =
                            u32::from_le_bytes(words[(base_words + usize::from(woff)) & WORD_MASK])
                                & mask24;
                        let idx = (base_offset + i) & 0xFF;
                        if self.entries[idx] != rgba {
                            self.entries[idx] = rgba;
                            changed = true;
                        }
                    }
                }
            }
        } else if tex0.csm2 {
            // CSM2: linear 1-row strip at (COU * 16, COV) with buffer width CBW.
            let cbw = (texclut & 0x3F) as u32;
            let cou = (((texclut >> 6) & 0x3F) as u32) * 16;
            let cov = ((texclut >> 12) & 0x3FF) as u32;
            for i in 0..count {
                let raw = read_pixel_raw(vram, tex0.cbp, cbw, tex0.cpsm, cou + (i as u32), cov);
                let rgba = if is_16bit { rgba5551_to_rgba32_texa(raw as u16, texa) } else { raw };
                let idx = i & entry_mask;
                if self.get(idx) != rgba {
                    self.set(idx, rgba);
                    changed = true;
                }
            }
        } else if count == 256 {
            for i in 0..256usize {
                let swizzled = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1);
                let x = (swizzled & 0x0F) as u32;
                let y = (swizzled >> 4) as u32;
                let raw = read_pixel_raw(vram, tex0.cbp, 1, tex0.cpsm, x, y);
                let rgba = if is_16bit { rgba5551_to_rgba32_texa(raw as u16, texa) } else { raw };
                let idx = (base_offset + i) & entry_mask;
                if self.get(idx) != rgba {
                    self.set(idx, rgba);
                    changed = true;
                }
            }
        } else {
            for i in 0..16usize {
                let x = (i & 7) as u32;
                let y = (i >> 3) as u32;
                let raw = read_pixel_raw(vram, tex0.cbp, 1, tex0.cpsm, x, y);
                let rgba = if is_16bit { rgba5551_to_rgba32_texa(raw as u16, texa) } else { raw };
                let idx = (base_offset + i) & entry_mask;
                if self.get(idx) != rgba {
                    self.set(idx, rgba);
                    changed = true;
                }
            }
        }
        if changed {
            self.bump_generation();
        }
    }
}

/// Samples a texel from VRAM/CLUT using `TEX0`, `TEX1`, and `CLAMP` of `ctx`
/// at texel coordinates `(u, v)` and perspective `q` (ps2tek, "GS Textures").
#[must_use]
pub fn sample_texture(
    vram: &[u8],
    clut: &ClutCache,
    ctx: &Context,
    u: f32,
    v: f32,
    q: f32,
) -> [u8; 4] {
    sample_texture_decoded(
        vram,
        clut,
        Tex0Config::from_u64(ctx.tex0),
        ctx.tex1,
        ClampConfig::from_u64(ctx.clamp),
        0x0000_0080_0000_0000,
        u,
        v,
        q,
    )
}

/// Fast branchless floor to `i32` (matches `f32::floor() as i32` for normal texture coords).
#[inline(always)]
fn fast_floor_i32(x: f32) -> i32 {
    let i = x as i32;
    i - i32::from((i as f32) > x)
}

/// Samples a texel using pre-decoded `Tex0Config`, `TEX1`, `ClampConfig`, and `TEXA`.
#[inline]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_texture_decoded(
    vram: &[u8],
    clut: &ClutCache,
    tex0: Tex0Config,
    tex1: u64,
    clamp: ClampConfig,
    texa: u64,
    u: f32,
    v: f32,
    q: f32,
) -> [u8; 4] {
    let bilinear = select_bilinear(tex1, q);
    if !bilinear {
        let tx = clamp_coord(fast_floor_i32(u), tex0.width, clamp.wms, clamp.minu, clamp.maxu);
        let ty = clamp_coord(fast_floor_i32(v), tex0.height, clamp.wmt, clamp.minv, clamp.maxv);
        return fetch_texel(vram, clut, tex0, texa, tx, ty);
    }
    // Bilinear filtering around texel center (u - 0.5, v - 0.5) using 4-bit
    // fractional weights.
    let uf = u - 0.5;
    let vf = v - 0.5;
    let x0_i = fast_floor_i32(uf);
    let y0_i = fast_floor_i32(vf);
    let fx = (((uf - x0_i as f32) * 16.0) as i32).clamp(0, 16) as u32;
    let fy = (((vf - y0_i as f32) * 16.0) as i32).clamp(0, 16) as u32;
    let ix0 = clamp_coord(x0_i, tex0.width, clamp.wms, clamp.minu, clamp.maxu);
    let iy0 = clamp_coord(y0_i, tex0.height, clamp.wmt, clamp.minv, clamp.maxv);
    let ix1 = clamp_coord(x0_i + 1, tex0.width, clamp.wms, clamp.minu, clamp.maxu);
    let iy1 = clamp_coord(y0_i + 1, tex0.height, clamp.wmt, clamp.minv, clamp.maxv);

    let c00 = fetch_texel(vram, clut, tex0, texa, ix0, iy0);
    let c10 = fetch_texel(vram, clut, tex0, texa, ix1, iy0);
    let c01 = fetch_texel(vram, clut, tex0, texa, ix0, iy1);
    let c11 = fetch_texel(vram, clut, tex0, texa, ix1, iy1);

    let w00 = (16 - fx) * (16 - fy);
    let w10 = fx * (16 - fy);
    let w01 = (16 - fx) * fy;
    let w11 = fx * fy;
    [
        (((u32::from(c00[0]) * w00
            + u32::from(c10[0]) * w10
            + u32::from(c01[0]) * w01
            + u32::from(c11[0]) * w11
            + 128)
            >> 8)
            .min(255)) as u8,
        (((u32::from(c00[1]) * w00
            + u32::from(c10[1]) * w10
            + u32::from(c01[1]) * w01
            + u32::from(c11[1]) * w11
            + 128)
            >> 8)
            .min(255)) as u8,
        (((u32::from(c00[2]) * w00
            + u32::from(c10[2]) * w10
            + u32::from(c01[2]) * w01
            + u32::from(c11[2]) * w11
            + 128)
            >> 8)
            .min(255)) as u8,
        (((u32::from(c00[3]) * w00
            + u32::from(c10[3]) * w10
            + u32::from(c01[3]) * w01
            + u32::from(c11[3]) * w11
            + 128)
            >> 8)
            .min(255)) as u8,
    ]
}

/// Computes `LOD` from `TEX1` and `Q` and returns whether bilinear filtering
/// applies (ps2tek, "GS Textures").
#[inline]
#[must_use]
pub fn select_bilinear(tex1: u64, q: f32) -> bool {
    let mmag = ((tex1 >> 5) & 1) != 0;
    let mmin = ((tex1 >> 6) & 0x7) as u8;
    let min_bilinear = matches!(mmin, 1 | 4 | 5);
    if mmag == min_bilinear {
        return mmag;
    }
    let lcm = (tex1 & 1) != 0;
    let l = ((tex1 >> 19) & 0x3) as u32;
    // K is a 12-bit signed fixed-point number (7 whole bits, 4 fractional).
    let k_raw = ((tex1 >> 32) & 0xFFF) as u16;
    let k_signed = ((k_raw as i16) << 4) >> 4;
    let k = f32::from(k_signed) / 16.0;
    let lod = if lcm || q == 0.0 || !q.is_finite() {
        k
    } else {
        (1.0 / q.abs()).log2() * ((1u32 << l) as f32) + k
    };
    if lod < 0.0 { mmag } else { min_bilinear }
}

/// Applies the GS texture color function (`TEX0.tfx` and `TEX0.tcc`; ps2tek,
/// "GS Textures"):
/// - `0` Modulate: `C = (Cv * Ct) >> 7`, `A = Av` (RGB) or `(Av * At) >> 7` (RGBA)
/// - `1` Decal: `C = Ct`, `A = Av` (RGB) or `At` (RGBA)
/// - `2` Highlight: `C = ((Cv * Ct) >> 7) + Av`, `A = Av` (RGB) or `At + Av` (RGBA)
/// - `3` Highlight2: `C = ((Cv * Ct) >> 7) + Av`, `A = Av` (RGB) or `At` (RGBA)
#[must_use]
pub fn apply_color_function(tfx: u8, tcc_rgba: bool, vtx: [u8; 4], tex: [u8; 4]) -> [u8; 4] {
    let rv = u32::from(vtx[0]);
    let gv = u32::from(vtx[1]);
    let bv = u32::from(vtx[2]);
    let av = u32::from(vtx[3]);
    let rt = u32::from(tex[0]);
    let gt = u32::from(tex[1]);
    let bt = u32::from(tex[2]);
    let at = u32::from(tex[3]);

    let (r, g, b, a) = match tfx & 0x3 {
        0 => {
            let a = if tcc_rgba { (av * at) >> 7 } else { av };
            ((rv * rt) >> 7, (gv * gt) >> 7, (bv * bt) >> 7, a)
        }
        1 => {
            let a = if tcc_rgba { at } else { av };
            (rt, gt, bt, a)
        }
        2 => {
            let a = if tcc_rgba { at + av } else { av };
            (((rv * rt) >> 7) + av, ((gv * gt) >> 7) + av, ((bv * bt) >> 7) + av, a)
        }
        _ => {
            let a = if tcc_rgba { at } else { av };
            (((rv * rt) >> 7) + av, ((gv * gt) >> 7) + av, ((bv * bt) >> 7) + av, a)
        }
    };
    [r.min(255) as u8, g.min(255) as u8, b.min(255) as u8, a.min(255) as u8]
}

#[inline(always)]
fn clamp_coord(coord: i32, size: u32, mode: u8, min_v: u32, max_v: u32) -> u32 {
    if size == 0 {
        return 0;
    }
    match mode & 3 {
        0 => wrap_coord(coord, size),
        1 => coord.clamp(0, (size as i32).saturating_sub(1)) as u32,
        2 => coord.clamp(min_v as i32, max_v as i32).max(0) as u32,
        _ => ((coord as u32) & min_v) | max_v,
    }
}

#[inline(always)]
fn wrap_coord(coord: i32, size: u32) -> u32 {
    if size == 0 {
        return 0;
    }
    if size.is_power_of_two() {
        return (coord as u32) & (size - 1);
    }
    coord.rem_euclid(size as i32) as u32
}

#[inline]
fn fetch_texel(
    vram: &[u8],
    clut: &ClutCache,
    tex0: Tex0Config,
    texa: u64,
    x: u32,
    y: u32,
) -> [u8; 4] {
    let raw = read_pixel_raw(vram, tex0.tbp0, tex0.tbw, tex0.psm, x, y);
    let rgba32 = if tex0.psm.is_indexed() {
        let is_16bit = matches!(tex0.cpsm, Psm::Ct16 | Psm::Ct16S);
        let mask = if is_16bit { 0x1FF } else { 0xFF };
        let base_offset = if tex0.csm2 {
            0
        } else {
            let csa = if is_16bit { usize::from(tex0.csa) } else { usize::from(tex0.csa & 0x0F) };
            csa * 16
        };
        let idx = (base_offset + (raw as usize)) & mask;
        clut.get(idx)
    } else {
        match tex0.psm {
            Psm::Ct32 | Psm::Z32 => raw,
            Psm::Ct24 | Psm::Z24 => rgb24_to_rgba32_texa(raw, texa),
            Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => {
                rgba5551_to_rgba32_texa(raw as u16, texa)
            }
            _ => raw,
        }
    };
    [
        (rgba32 & 0xFF) as u8,
        ((rgba32 >> 8) & 0xFF) as u8,
        ((rgba32 >> 16) & 0xFF) as u8,
        ((rgba32 >> 24) & 0xFF) as u8,
    ]
}
