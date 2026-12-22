//! GS internal (general) registers, drawing contexts, vertex attributes, and
//! transfer registers.
//!
//! Register addresses and documented bit layouts are from ps2tek ("GS Register
//! List", "GS Primitives", "GS Vertex Attributes", "GS Frame and Z Buffers",
//! "GS Transfers", "GS Textures", "GS Fog", "GS Alpha Blending", "GS Tests and
//! Pixel Control"), at the commit named in `docs/hw/README.md`.

use crate::vram::Psm;
use forge_state::state_struct;

/// GS internal register addresses written via the GIF (ps2tek, "GS Register
/// List").
pub mod reg {
    /// `00h`: primitive type and drawing attributes.
    pub const PRIM: u8 = 0x00;
    /// `01h`: vertex RGBA color and `Q`.
    pub const RGBAQ: u8 = 0x01;
    /// `02h`: vertex `S` and `T` texture coordinates.
    pub const ST: u8 = 0x02;
    /// `03h`: vertex `U` and `V` texel coordinates.
    pub const UV: u8 = 0x03;
    /// `04h`: vertex X/Y/Z/F with drawing kick.
    pub const XYZF2: u8 = 0x04;
    /// `05h`: vertex X/Y/Z with drawing kick.
    pub const XYZ2: u8 = 0x05;
    /// `06h`: texture information, context 1.
    pub const TEX0_1: u8 = 0x06;
    /// `07h`: texture information, context 2.
    pub const TEX0_2: u8 = 0x07;
    /// `08h`: texture wrap mode, context 1 (bit layout not in ps2tek).
    pub const CLAMP_1: u8 = 0x08;
    /// `09h`: texture wrap mode, context 2 (bit layout not in ps2tek).
    pub const CLAMP_2: u8 = 0x09;
    /// `0Ah`: vertex fog factor (`bits 0..=7`, ps2tek, "GS Fog").
    pub const FOG: u8 = 0x0A;
    /// `0Ch`: vertex X/Y/Z/F without drawing kick.
    pub const XYZF3: u8 = 0x0C;
    /// `0Dh`: vertex X/Y/Z without drawing kick.
    pub const XYZ3: u8 = 0x0D;
    /// `14h`: texture LOD/filter settings, context 1.
    pub const TEX1_1: u8 = 0x14;
    /// `15h`: texture LOD/filter settings, context 2.
    pub const TEX1_2: u8 = 0x15;
    /// `16h`: partial `TEX0` update (format/CLUT), context 1.
    pub const TEX2_1: u8 = 0x16;
    /// `17h`: partial `TEX0` update (format/CLUT), context 2.
    pub const TEX2_2: u8 = 0x17;
    /// `18h`: vertex coordinate offset, context 1.
    pub const XYOFFSET_1: u8 = 0x18;
    /// `19h`: vertex coordinate offset, context 2.
    pub const XYOFFSET_2: u8 = 0x19;
    /// `1Ah`: select `PRIM` (`1`) or `PRMODE` (`0`) for bits 3..=10.
    pub const PRMODECONT: u8 = 0x1A;
    /// `1Bh`: drawing attributes used when `PRMODECONT == 0`.
    pub const PRMODE: u8 = 0x1B;
    /// `1Ch`: CLUT buffer layout for CSM2 (bit layout not in ps2tek).
    pub const TEXCLUT: u8 = 0x1C;
    /// `22h`: scanline mask (bit layout not in ps2tek).
    pub const SCANMSK: u8 = 0x22;
    /// `34h`: mipmap base pointers 1..=3, context 1 (bit layout not in ps2tek).
    pub const MIPTBP1_1: u8 = 0x34;
    /// `35h`: mipmap base pointers 1..=3, context 2.
    pub const MIPTBP1_2: u8 = 0x35;
    /// `36h`: mipmap base pointers 4..=6, context 1.
    pub const MIPTBP2_1: u8 = 0x36;
    /// `37h`: mipmap base pointers 4..=6, context 2.
    pub const MIPTBP2_2: u8 = 0x37;
    /// `3Bh`: texture alpha expansion (bit layout not in ps2tek).
    pub const TEXA: u8 = 0x3B;
    /// `3Dh`: distant fog RGB color.
    pub const FOGCOL: u8 = 0x3D;
    /// `3Fh`: invalidate texture cache.
    pub const TEXFLUSH: u8 = 0x3F;
    /// `40h`: scissor rectangle, context 1.
    pub const SCISSOR_1: u8 = 0x40;
    /// `41h`: scissor rectangle, context 2.
    pub const SCISSOR_2: u8 = 0x41;
    /// `42h`: alpha blending formula, context 1.
    pub const ALPHA_1: u8 = 0x42;
    /// `43h`: alpha blending formula, context 2.
    pub const ALPHA_2: u8 = 0x43;
    /// `44h`: dither matrix (bit layout not in ps2tek).
    pub const DIMX: u8 = 0x44;
    /// `45h`: dithering enable (bit layout not in ps2tek).
    pub const DTHE: u8 = 0x45;
    /// `46h`: color clamping after alpha blend (`1` = clamp, `0` = AND 0xFF).
    pub const COLCLAMP: u8 = 0x46;
    /// `47h`: pixel tests, context 1.
    pub const TEST_1: u8 = 0x47;
    /// `48h`: pixel tests, context 2.
    pub const TEST_2: u8 = 0x48;
    /// `49h`: per-pixel alpha blending enable (bit layout not in ps2tek).
    pub const PABE: u8 = 0x49;
    /// `4Ah`: framebuffer alpha correction, context 1 (bit layout not in ps2tek).
    pub const FBA_1: u8 = 0x4A;
    /// `4Bh`: framebuffer alpha correction, context 2.
    pub const FBA_2: u8 = 0x4B;
    /// `4Ch`: framebuffer pointer, width, format, and mask, context 1.
    pub const FRAME_1: u8 = 0x4C;
    /// `4Dh`: framebuffer pointer, width, format, and mask, context 2.
    pub const FRAME_2: u8 = 0x4D;
    /// `4Eh`: Z-buffer pointer, format, and mask, context 1.
    pub const ZBUF_1: u8 = 0x4E;
    /// `4Fh`: Z-buffer pointer, format, and mask, context 2.
    pub const ZBUF_2: u8 = 0x4F;
    /// `50h`: transfer source and destination buffer descriptors.
    pub const BITBLTBUF: u8 = 0x50;
    /// `51h`: transfer source/destination coordinates and direction.
    pub const TRXPOS: u8 = 0x51;
    /// `52h`: transfer area width and height.
    pub const TRXREG: u8 = 0x52;
    /// `53h`: transfer direction and activation.
    pub const TRXDIR: u8 = 0x53;
    /// `54h`: host-to-local transfer 64-bit data port.
    pub const HWREG: u8 = 0x54;
    /// `60h`: SIGNAL event register (`[31:0]` = ID, `[63:32]` = mask; updates
    /// `SIGLBLID[31:0]` and sets `CSR[SIGNAL]`, `ps2autotests` `gs/signal.elf`).
    pub const SIGNAL: u8 = 0x60;
    /// `61h`: FINISH event register (CSR/IMR bit layout not in ps2tek).
    pub const FINISH: u8 = 0x61;
    /// `62h`: LABEL event register (`[31:0]` = ID, `[63:32]` = mask; updates
    /// `SIGLBLID[63:32]`, `ps2autotests` `gs/label.elf`).
    pub const LABEL: u8 = 0x62;
}

/// Primitive types encoded in `PRIM` bits 0..=2 (ps2tek, "GS Primitives").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PrimType {
    /// `0`: single pixel.
    Point = 0,
    /// `1`: independent line segments (2 vertices each).
    Line = 1,
    /// `2`: connected line strip (1 new vertex per segment after the first).
    LineStrip = 2,
    /// `3`: independent triangles (3 vertices each).
    Triangle = 3,
    /// `4`: triangle strip.
    TriangleStrip = 4,
    /// `5`: triangle fan.
    TriangleFan = 5,
    /// `6`: axis-aligned 2D rectangle defined by two opposite corners.
    Sprite = 6,
    /// `7`: reserved.
    Reserved = 7,
}

impl PrimType {
    /// Decodes `PRIM` bits 0..=2.
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x7 {
            0 => Self::Point,
            1 => Self::Line,
            2 => Self::LineStrip,
            3 => Self::Triangle,
            4 => Self::TriangleStrip,
            5 => Self::TriangleFan,
            6 => Self::Sprite,
            _ => Self::Reserved,
        }
    }
}

/// Active drawing attributes decoded from `PRIM` (when `PRMODECONT & 1 == 1`)
/// or `PRMODE` (when `PRMODECONT & 1 == 0`; ps2tek, "GS Primitives").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawAttrs {
    /// Primitive type (`PRIM` bits 0..=2).
    pub prim_type: PrimType,
    /// Bit 3: Gouraud shading (`true`) vs flat shading (`false`).
    pub gouraud: bool,
    /// Bit 4: texture mapping enabled.
    pub textured: bool,
    /// Bit 5: fogging enabled.
    pub fog: bool,
    /// Bit 6: alpha blending enabled.
    pub alpha_blend: bool,
    /// Bit 7: antialiasing enabled.
    pub antialias: bool,
    /// Bit 8: use `UV` texel coordinates (`true`) vs `STQ` (`false`).
    pub use_uv: bool,
    /// Bit 9: drawing context (`0` = Context 1, `1` = Context 2).
    pub context: usize,
    /// Bit 10: fix fragment value.
    pub fix_fragment: bool,
}

impl Default for DrawAttrs {
    fn default() -> Self {
        Self::decode(0, 0, 1)
    }
}

impl DrawAttrs {
    /// Decodes drawing attributes from `prim`, `prmode`, and `prmodecont`
    /// (ps2tek, "GS Primitives").
    #[must_use]
    pub const fn decode(prim: u64, prmode: u64, prmodecont: u64) -> Self {
        let src = if (prmodecont & 1) != 0 { prim } else { prmode };
        Self {
            prim_type: PrimType::from_u8((prim & 0x7) as u8),
            gouraud: ((src >> 3) & 1) != 0,
            textured: ((src >> 4) & 1) != 0,
            fog: ((src >> 5) & 1) != 0,
            alpha_blend: ((src >> 6) & 1) != 0,
            antialias: ((src >> 7) & 1) != 0,
            use_uv: ((src >> 8) & 1) != 0,
            context: ((src >> 9) & 1) as usize,
            fix_fragment: ((src >> 10) & 1) != 0,
        }
    }
}

/// One of the GS's two drawing contexts (`_1` and `_2`; ps2tek, "GS Register
/// List").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Context {
    /// `TEX0_1/2` (`06h`/`07h`).
    pub tex0: u64,
    /// `CLAMP_1/2` (`08h`/`09h`).
    pub clamp: u64,
    /// `TEX1_1/2` (`14h`/`15h`).
    pub tex1: u64,
    /// `XYOFFSET_1/2` (`18h`/`19h`).
    pub xyoffset: u64,
    /// `MIPTBP1_1/2` (`34h`/`35h`).
    pub miptbp1: u64,
    /// `MIPTBP2_1/2` (`36h`/`37h`).
    pub miptbp2: u64,
    /// `SCISSOR_1/2` (`40h`/`41h`).
    pub scissor: u64,
    /// `ALPHA_1/2` (`42h`/`43h`).
    pub alpha: u64,
    /// `TEST_1/2` (`47h`/`48h`).
    pub test: u64,
    /// `FBA_1/2` (`4Ah`/`4Bh`).
    pub fba: u64,
    /// `FRAME_1/2` (`4Ch`/`4Dh`).
    pub frame: u64,
    /// `ZBUF_1/2` (`4Eh`/`4Fh`).
    pub zbuf: u64,
}

state_struct!(Context {
    tex0,
    clamp,
    tex1,
    xyoffset,
    miptbp1,
    miptbp2,
    scissor,
    alpha,
    test,
    fba,
    frame,
    zbuf,
});

impl Context {
    /// Applies a write to `TEX2_1/2`, updating only the documented subset of
    /// `TEX0` fields (bits 20..=25 format and bits 37..=63 CLUT; ps2tek, "GS
    /// Textures").
    pub fn apply_tex2(&mut self, value: u64) {
        const TEX2_MASK: u64 = (0x3F << 20) | (!0u64 << 37);
        self.tex0 = (self.tex0 & !TEX2_MASK) | (value & TEX2_MASK);
    }

    /// Framebuffer base pointer in 64-word blocks (`FRAME` bits 0..=8 are in
    /// pages of 2,048 words = 32 blocks; ps2tek, "GS Frame and Z Buffers").
    #[must_use]
    pub const fn frame_base_blocks(&self) -> u32 {
        ((self.frame & 0x1FF) as u32) * 32
    }

    /// Framebuffer width in units of 64 pixels (`FRAME` bits 16..=21).
    #[must_use]
    pub const fn frame_width_blocks(&self) -> u32 {
        ((self.frame >> 16) & 0x3F) as u32
    }

    /// Framebuffer pixel format (`FRAME` bits 24..=29).
    #[must_use]
    pub const fn frame_psm(&self) -> Psm {
        Psm::from_u8(((self.frame >> 24) & 0x3F) as u8)
    }

    /// 32-bit framebuffer write mask (`FRAME` bits 32..=63; 1 = bit protected).
    #[must_use]
    pub const fn frame_mask(&self) -> u32 {
        (self.frame >> 32) as u32
    }

    /// Z-buffer base pointer in 64-word blocks (`ZBUF` bits 0..=8 are in
    /// pages of 2,048 words = 32 blocks; ps2tek, "GS Frame and Z Buffers").
    #[must_use]
    pub const fn zbuf_base_blocks(&self) -> u32 {
        ((self.zbuf & 0x1FF) as u32) * 32
    }

    /// Z-buffer pixel format (`ZBUF` bits 24..=27).
    #[must_use]
    pub const fn zbuf_psm(&self) -> Psm {
        Psm::from_zbuf_u8(((self.zbuf >> 24) & 0x0F) as u8)
    }

    /// Whether Z-buffer writes are masked (`ZBUF` bit 32).
    #[must_use]
    pub const fn zbuf_masked(&self) -> bool {
        ((self.zbuf >> 32) & 1) != 0
    }

    /// Inclusive scissor rectangle `(x0, y0, x1, y1)` in pixels (`SCISSOR`
    /// 11-bit unsigned fields; ps2tek, "GS Tests and Pixel Control").
    #[must_use]
    pub const fn scissor_rect(&self) -> (i32, i32, i32, i32) {
        let x0 = (self.scissor & 0x7FF) as i32;
        let x1 = ((self.scissor >> 16) & 0x7FF) as i32;
        let y0 = ((self.scissor >> 32) & 0x7FF) as i32;
        let y1 = ((self.scissor >> 48) & 0x7FF) as i32;
        (x0, y0, x1, y1)
    }

    /// Vertex `XYOFFSET` `(ofx, ofy)` in 12.4 fixed-point units (ps2tek, "GS
    /// Vertex Attributes").
    #[must_use]
    pub const fn xyoffset(&self) -> (i32, i32) {
        let ofx = (self.xyoffset & 0xFFFF) as i32;
        let ofy = ((self.xyoffset >> 32) & 0xFFFF) as i32;
        (ofx, ofy)
    }

    /// Alpha blend selectors `(a, b, c, d, fix)` (`ALPHA_1/2`; `FIX` is in bits
    /// `32..=39`).
    #[must_use]
    pub const fn alpha_params(&self) -> (u8, u8, u8, u8, u8) {
        let a = (self.alpha & 0x3) as u8;
        let b = ((self.alpha >> 2) & 0x3) as u8;
        let c = ((self.alpha >> 4) & 0x3) as u8;
        let d = ((self.alpha >> 6) & 0x3) as u8;
        let fix = ((self.alpha >> 32) & 0xFF) as u8;
        (a, b, c, d, fix)
    }
}

/// Decoded `TEST_1/2` pixel test settings (ps2tek, "GS Tests and Pixel
/// Control").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TestConfig {
    /// Bit 0: alpha test enabled.
    pub ate: bool,
    /// Bits 1..=3: alpha test comparison (`0..=7`).
    pub atst: u8,
    /// Bits 4..=11: alpha reference value.
    pub aref: u8,
    /// Bits 12..=13: failure action (`0=KEEP`, `1=FB_ONLY`, `2=ZB_ONLY`,
    /// `3=RGB_ONLY`).
    pub afail: u8,
    /// Bit 14: destination alpha test enabled.
    pub date: bool,
    /// Bit 15: destination alpha test pass value (`0` or `1`).
    pub datm: u8,
    /// Bit 16: depth test enabled.
    pub zte: bool,
    /// Bits 17..=18: depth test comparison (`0=NEVER`, `1=ALWAYS`,
    /// `2=GEQUAL`, `3=GREATER`).
    pub ztst: u8,
}

impl TestConfig {
    /// Decodes a `TEST_1/2` register value.
    #[must_use]
    pub const fn from_u64(v: u64) -> Self {
        Self {
            ate: (v & 1) != 0,
            atst: ((v >> 1) & 0x7) as u8,
            aref: ((v >> 4) & 0xFF) as u8,
            afail: ((v >> 12) & 0x3) as u8,
            date: ((v >> 14) & 1) != 0,
            datm: ((v >> 15) & 1) as u8,
            zte: ((v >> 16) & 1) != 0,
            ztst: ((v >> 17) & 0x3) as u8,
        }
    }
}

/// Decoded `TEX0_1/2` fields (ps2tek, "GS Textures").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tex0Config {
    /// Bits 0..=13: texture base pointer in 64-word blocks.
    pub tbp0: u32,
    /// Bits 14..=19: texture buffer width in units of 64 pixels.
    pub tbw: u32,
    /// Bits 20..=25: texture pixel format.
    pub psm: Psm,
    /// Texture width in pixels (`min(2^tw, 1024)`).
    pub width: u32,
    /// Texture height in pixels (`min(2^th, 1024)`).
    pub height: u32,
    /// Bit 34: `false` = RGB, `true` = RGBA.
    pub tcc_rgba: bool,
    /// Bits 35..=36: color function (`0=Modulate`, `1=Decal`, `2=Highlight`,
    /// `3=Highlight2`).
    pub tfx: u8,
    /// Bits 37..=50: CLUT base pointer in 64-word blocks.
    pub cbp: u32,
    /// Bits 51..=54: CLUT format (`PSMCT32`, `PSMCT16`, `PSMCT16S`).
    pub cpsm: Psm,
    /// Bit 55: `false` = CSM1, `true` = CSM2.
    pub csm2: bool,
    /// Bits 56..=60: CLUT entry offset in units of 16 entries.
    pub csa: u8,
    /// Bits 61..=63: CLUT cache load control (`0..=5`).
    pub cld: u8,
}

impl Tex0Config {
    /// Decodes a `TEX0_1/2` register value.
    #[must_use]
    pub const fn from_u64(v: u64) -> Self {
        let tw = ((v >> 26) & 0xF) as u32;
        let th = ((v >> 30) & 0xF) as u32;
        let width = if tw >= 10 { 1024 } else { 1u32 << tw };
        let height = if th >= 10 { 1024 } else { 1u32 << th };
        let cpsm_raw = ((v >> 51) & 0xF) as u8;
        let cpsm = match cpsm_raw {
            0x02 => Psm::Ct16,
            0x0A => Psm::Ct16S,
            _ => Psm::Ct32,
        };
        Self {
            tbp0: (v & 0x3FFF) as u32,
            tbw: ((v >> 14) & 0x3F) as u32,
            psm: Psm::from_u8(((v >> 20) & 0x3F) as u8),
            width,
            height,
            tcc_rgba: ((v >> 34) & 1) != 0,
            tfx: ((v >> 35) & 0x3) as u8,
            cbp: ((v >> 37) & 0x3FFF) as u32,
            cpsm,
            csm2: ((v >> 55) & 1) != 0,
            csa: ((v >> 56) & 0x1F) as u8,
            cld: ((v >> 61) & 0x7) as u8,
        }
    }
}

/// One vertex captured on a vertex kick (`XYZ2`, `XYZ3`, `XYZF2`, `XYZF3`;
/// ps2tek, "GS Vertex Attributes").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vertex {
    /// X after subtracting `XYOFFSET.ofx`, in 12.4 signed fixed-point.
    pub sx: i32,
    /// Y after subtracting `XYOFFSET.ofy`, in 12.4 signed fixed-point.
    pub sy: i32,
    /// Z depth value (32-bit from `XYZ2`/`XYZ3`, 24-bit from `XYZF2`/`XYZF3`).
    pub z: u32,
    /// Vertex red (`0..=255`).
    pub r: u8,
    /// Vertex green (`0..=255`).
    pub g: u8,
    /// Vertex blue (`0..=255`).
    pub b: u8,
    /// Vertex alpha (`0..=255`).
    pub a: u8,
    /// Vertex fog factor (`0..=255`).
    pub fog: u8,
    /// Perspective texture coordinate `S` (IEEE 754 `f32` bits, low 8 bits
    /// zeroed on `ST` write).
    pub s_bits: u32,
    /// Perspective texture coordinate `T` (IEEE 754 `f32` bits, low 8 bits
    /// zeroed on `ST` write).
    pub t_bits: u32,
    /// Perspective divisor `Q` (IEEE 754 `f32` bits).
    pub q_bits: u32,
    /// Non-perspective texel coordinate `U` (10.4 unsigned fixed-point).
    pub u: u16,
    /// Non-perspective texel coordinate `V` (10.4 unsigned fixed-point).
    pub v: u16,
}

state_struct!(Vertex { sx, sy, z, r, g, b, a, fog, s_bits, t_bits, q_bits, u, v });

/// Active GS host/local/VRAM transfer registers and cursor (ps2tek, "GS
/// Transfers").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferState {
    /// `BITBLTBUF` (`50h`).
    pub bitbltbuf: u64,
    /// `TRXPOS` (`51h`).
    pub trxpos: u64,
    /// `TRXREG` (`52h`).
    pub trxreg: u64,
    /// `TRXDIR` (`53h`): `0=GIF->VRAM`, `1=VRAM->GIF`, `2=VRAM->VRAM`,
    /// `3=Deactivated`.
    pub trxdir: u8,
    /// Current X offset within the transfer rectangle (`0..rrw`).
    pub tx: u16,
    /// Current Y offset within the transfer rectangle (`0..rrh`).
    pub ty: u16,
    /// Partial pixel byte carry for 24-bit (`PSMCT24`/`PSMZ24`) stream packing
    /// across 64-bit `HWREG` doublewords.
    pub carry: [u8; 3],
    /// Number of valid bytes in `carry` (`0..=2`).
    pub carry_len: u8,
}

impl Default for TransferState {
    fn default() -> Self {
        Self {
            bitbltbuf: 0,
            trxpos: 0,
            trxreg: 0,
            trxdir: 3,
            tx: 0,
            ty: 0,
            carry: [0; 3],
            carry_len: 0,
        }
    }
}

state_struct!(TransferState { bitbltbuf, trxpos, trxreg, trxdir, tx, ty, carry, carry_len });

impl TransferState {
    /// Source base pointer in 64-word blocks (`BITBLTBUF` bits 0..=13).
    #[must_use]
    pub const fn sbp(&self) -> u32 {
        (self.bitbltbuf & 0x3FFF) as u32
    }

    /// Source buffer width in 64-pixel units (`BITBLTBUF` bits 16..=21).
    #[must_use]
    pub const fn sbw(&self) -> u32 {
        ((self.bitbltbuf >> 16) & 0x3F) as u32
    }

    /// Source pixel format (`BITBLTBUF` bits 24..=29).
    #[must_use]
    pub const fn spsm(&self) -> Psm {
        Psm::from_u8(((self.bitbltbuf >> 24) & 0x3F) as u8)
    }

    /// Destination base pointer in 64-word blocks (`BITBLTBUF` bits 32..=45).
    #[must_use]
    pub const fn dbp(&self) -> u32 {
        ((self.bitbltbuf >> 32) & 0x3FFF) as u32
    }

    /// Destination buffer width in 64-pixel units (`BITBLTBUF` bits 48..=53).
    #[must_use]
    pub const fn dbw(&self) -> u32 {
        ((self.bitbltbuf >> 48) & 0x3F) as u32
    }

    /// Destination pixel format (`BITBLTBUF` bits 56..=61).
    #[must_use]
    pub const fn dpsm(&self) -> Psm {
        Psm::from_u8(((self.bitbltbuf >> 56) & 0x3F) as u8)
    }

    /// Source upper-left `(ssax, ssay)` (`TRXPOS` bits 0..=10, 16..=26).
    #[must_use]
    pub const fn src_pos(&self) -> (u32, u32) {
        ((self.trxpos & 0x7FF) as u32, ((self.trxpos >> 16) & 0x7FF) as u32)
    }

    /// Destination upper-left `(dsax, dsay)` (`TRXPOS` bits 32..=42, 48..=58).
    #[must_use]
    pub const fn dst_pos(&self) -> (u32, u32) {
        (((self.trxpos >> 32) & 0x7FF) as u32, ((self.trxpos >> 48) & 0x7FF) as u32)
    }

    /// Local-to-local transmission order (`TRXPOS` bits 59..=60).
    #[must_use]
    pub const fn local_dir(&self) -> u8 {
        ((self.trxpos >> 59) & 0x3) as u8
    }

    /// Transfer area `(width, height)` in pixels (`TRXREG` bits 0..=11,
    /// 32..=43).
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        ((self.trxreg & 0xFFF) as u32, ((self.trxreg >> 32) & 0xFFF) as u32)
    }
}
