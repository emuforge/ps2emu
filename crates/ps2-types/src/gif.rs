//! The GIF's three paths to the GS, and what the GS takes from it.
//!
//! The GS is given register writes and image data by the GIF, never bus
//! writes, except for its privileged registers, which are a
//! [`crate::bus::Device`] at [`crate::map::Region::GsPrivileged`].

use crate::Cycle;

/// A way into the GIF (ps2tek, "Graphics Interface (GIF)").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum GifPath {
    /// From VU1's `XGKICK`. The highest priority.
    Path1 = 1,
    /// From VIF1's `DIRECT` and `DIRECTHL`.
    Path2 = 2,
    /// From DMA channel 2. The lowest priority, and the only one with a FIFO
    /// (16 quadwords).
    Path3 = 3,
}

impl GifPath {
    /// The paths, highest priority first.
    pub const BY_PRIORITY: [Self; 3] = [Self::Path1, Self::Path2, Self::Path3];
}

/// The texture coordinates of a [`VertexLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexTexture {
    /// None: the registers keep theirs.
    None,
    /// `STQ`.
    Stq,
    /// `UV`.
    Uv,
}

/// Where a `PACKED` register list with one `XYZF2` or `XYZ2`, its last register, has the
/// parts of a vertex, in quadwords from the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexLayout {
    /// Quadwords of a vertex. The last one is the position.
    pub qwords: usize,
    /// Which texture coordinates a vertex has.
    pub texture: VertexTexture,
    /// Where they are.
    pub texture_at: usize,
    /// Where `RGBA` is.
    pub rgba_at: usize,
    /// The position is `XYZF2`, not `XYZ2`.
    pub fog: bool,
}

impl VertexLayout {
    /// The layout of a register list (`NREG` and `REGS` of a GIFtag), if it is
    /// a `PACKED` vertex ending in `XYZF2` or `XYZ2` with one `RGBAQ`, optional
    /// `ST` (before `RGBAQ` so GIF's `Q` updates first) or `UV`, and any number
    /// of `NOP` (`0xF`) padding slots.
    #[must_use]
    pub fn of(nregs: u8, regs: u64) -> Option<Self> {
        let n = usize::from(nregs);
        if !(2..=16).contains(&n) {
            return None;
        }
        let fog = match ((regs >> (4 * (n - 1))) & 0xF) as u8 {
            4 => true,
            5 => false,
            _ => return None,
        };
        let mut texture = VertexTexture::None;
        let mut texture_at = 0usize;
        let mut rgba_at = None;
        for i in 0..(n - 1) {
            match ((regs >> (4 * i)) & 0xF) as u8 {
                0xF => {} // NOP padding
                0x1 => {
                    if rgba_at.is_some() {
                        return None;
                    }
                    rgba_at = Some(i);
                }
                0x2 => {
                    // `ST` updates GIF's `internal_q`, which `RGBAQ` consumes,
                    // so `ST` must precede `RGBAQ`.
                    if texture != VertexTexture::None || rgba_at.is_some() {
                        return None;
                    }
                    texture = VertexTexture::Stq;
                    texture_at = i;
                }
                0x3 => {
                    if texture != VertexTexture::None {
                        return None;
                    }
                    texture = VertexTexture::Uv;
                    texture_at = i;
                }
                _ => return None,
            }
        }
        let rgba_at = rgba_at?;
        Some(Self { qwords: n, texture, texture_at, rgba_at, fog })
    }

    /// The register writes of one vertex: `UV` or `ST`, `RGBAQ`, and the position. `q` is
    /// the GIF's Q, which `STQ` sets.
    #[inline(always)]
    #[must_use]
    pub fn registers(self, vertex: &[u8], q: &mut u32) -> VertexRegisters {
        let word = |qword: usize, i: usize| {
            let at = qword * 16 + i * 4;
            vertex[at..].first_chunk::<4>().map_or(0, |b| u32::from_le_bytes(*b))
        };
        let t = self.texture_at;
        let (st, uv) = match self.texture {
            VertexTexture::None => (None, None),
            VertexTexture::Stq => {
                *q = word(t, 2);
                (Some(u64::from(word(t, 0)) | (u64::from(word(t, 1)) << 32)), None)
            }
            VertexTexture::Uv => (
                None,
                Some(u64::from(word(t, 0) & 0x3FFF) | (u64::from(word(t, 1) & 0x3FFF) << 16)),
            ),
        };
        let rgba = u32::from_le_bytes([0, 1, 2, 3].map(|i| word(self.rgba_at, i) as u8));
        let at = self.qwords - 1;
        let (z, w) = (word(at, 2), word(at, 3));
        let xy = u64::from(word(at, 0) & 0xFFFF) | (u64::from(word(at, 1) & 0xFFFF) << 16);
        let zf = if self.fog {
            (u64::from((z >> 4) & 0xFF_FFFF) << 32) | (u64::from((w >> 4) & 0xFF) << 56)
        } else {
            u64::from(z) << 32
        };
        VertexRegisters {
            st,
            uv,
            rgbaq: u64::from(rgba) | (u64::from(*q) << 32),
            xyz: xy | zf,
            draws: w & 0x8000 == 0,
        }
    }
}

/// What a vertex of a [`VertexLayout`] writes to the GS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexRegisters {
    /// `ST`, from `STQ`.
    pub st: Option<u64>,
    /// `UV`.
    pub uv: Option<u64>,
    /// `RGBAQ`, with the GIF's Q.
    pub rgbaq: u64,
    /// `XYZF2`, `XYZ2`, `XYZF3` or `XYZ3`.
    pub xyz: u64,
    /// The position is not `XYZF3` or `XYZ3` (`ADC` is clear).
    pub draws: bool,
}

/// What the GS takes from the GIF.
pub trait GsInput {
    /// A write to one of the GS's general registers, by its address (`0x00` to
    /// `0x7F`), as the GIF makes it from a packed, reglist or A+D write.
    fn write_reg(&mut self, reg: u8, value: u64, now: Cycle);
    /// 64 bits of image data for a transfer into the GS's memory (`HWREG`, and
    /// the GIF's image mode).
    fn write_image(&mut self, value: u64, now: Cycle);
    /// Batched 128-bit image quadwords for a GIF `IMAGE` mode transfer (low 64
    /// bits first, then high 64 bits). Defaults to calling [`Self::write_image`].
    fn write_image_qwords(&mut self, qwords: &[u128], now: Cycle) {
        for &qw in qwords {
            self.write_image(qw as u64, now);
            self.write_image((qw >> 64) as u64, now);
        }
    }
    /// Zero-copy batched 16-byte-aligned image bytes for a GIF `IMAGE` mode
    /// transfer (little-endian low 64 bits then high 64 bits per quadword).
    /// Defaults to chunking into [`Self::write_image_qwords`].
    fn write_image_bytes(&mut self, bytes: &[u8], now: Cycle) {
        let mut buf = [0u128; 64];
        for chunk_group in bytes.as_chunks::<16>().0.chunks(64) {
            for (slot, qw) in buf[..chunk_group.len()].iter_mut().zip(chunk_group) {
                *slot = u128::from_le_bytes(*qw);
            }
            self.write_image_qwords(&buf[..chunk_group.len()], now);
        }
    }
    /// The vertices of one GIFtag, or as many as have come: whole vertices of `layout`.
    /// `q` is the GIF's Q before them.
    fn kick_vertices(&mut self, layout: VertexLayout, vertices: &[u8], mut q: u32, now: Cycle) {
        for vertex in vertices.chunks_exact(layout.qwords * 16) {
            let regs = layout.registers(vertex, &mut q);
            if let Some(st) = regs.st {
                self.write_reg(0x02, st, now);
            }
            if let Some(uv) = regs.uv {
                self.write_reg(0x03, uv, now);
            }
            self.write_reg(0x01, regs.rgbaq, now);
            let reg = match (layout.fog, regs.draws) {
                (true, true) => 0x04,
                (false, true) => 0x05,
                (true, false) => 0x0C,
                (false, false) => 0x0D,
            };
            self.write_reg(reg, regs.xyz, now);
        }
    }
    /// 64 bits of image data from the GS's memory, when the transfer goes the
    /// other way (`BUSDIR`); `None` when there is none yet.
    fn read_image(&mut self, now: Cycle) -> Option<u64>;
}
