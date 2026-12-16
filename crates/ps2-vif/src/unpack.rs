//! VIF `UNPACK` (`60h..7Fh`) format decoding and decompression.
//!
//! Source: ps2tek (`1c91660`), "VIF Commands" (`60h-7Fh UNPACK`) and "VIF UNPACK"
//! (packing diagrams for `S-32`, `S-16`, `V2-32`, `V2-16`, `V3-32`, `V3-16`,
//! `V4-32`, `V4-16`).
//!
//! Not known from ps2tek (`1c91660`):
//! - `S-8`, `V2-8`, `V3-8`, `V4-8` have blank diagrams in ps2tek; they follow
//!   the same sign/zero-extended element expansion as `-16`/`-32`, subject to
//!   verification by `ps2autotests`.
//! - `V4-5` (`6Fh`/`7Fh`) bitfield extraction is blank in ps2tek; marked not
//!   known until `ps2autotests` or an approved VIF reference settles it.
//! - Exact `VIFn_CYCLE` (`CL` vs `WL`) skipping/filling algorithm, `VIFn_MODE`
//!   (`0..=3`) addition formulas, and `VIFn_MASK` 2-bit per-component codes are
//!   not detailed in ps2tek; simple 1:1 unmasked `MODE == 0` unpacking runs
//!   directly while the remaining modes await a cited source or test.

use forge_state::state_struct;

/// Decoded `UNPACK` format from bits `3..0` of the VIF command byte
/// (ps2tek, "VIF Commands", "VIF UNPACK").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum UnpackFormat {
    /// `60h`/`70h` `S-32`: 1 x 32-bit scalar broadcast to `{x, y, z, w}`.
    S32 = 0x0,
    /// `61h`/`71h` `S-16`: 1 x 16-bit scalar extended and broadcast to `{x, y, z, w}`.
    S16 = 0x1,
    /// `62h`/`72h` `S-8`: 1 x 8-bit scalar extended and broadcast to `{x, y, z, w}`.
    S8 = 0x2,
    /// `64h`/`74h` `V2-32`: 2 x 32-bit components (`x, y`; `z, w` indeterminate).
    V2_32 = 0x4,
    /// `65h`/`75h` `V2-16`: 2 x 16-bit components extended (`x, y`; `z, w` indeterminate).
    V2_16 = 0x5,
    /// `66h`/`76h` `V2-8`: 2 x 8-bit components extended (`x, y`; `z, w` indeterminate).
    V2_8 = 0x6,
    /// `68h`/`78h` `V3-32`: 3 x 32-bit components (`x, y, z`; `w` indeterminate).
    V3_32 = 0x8,
    /// `69h`/`79h` `V3-16`: 3 x 16-bit components extended (`x, y, z`; `w` indeterminate).
    V3_16 = 0x9,
    /// `6Ah`/`7Ah` `V3-8`: 3 x 8-bit components extended (`x, y, z`; `w` indeterminate).
    V3_8 = 0xA,
    /// `6Ch`/`7Ch` `V4-32`: 4 x 32-bit components (`x, y, z, w`).
    V4_32 = 0xC,
    /// `6Dh`/`7Dh` `V4-16`: 4 x 16-bit components extended (`x, y, z, w`).
    V4_16 = 0xD,
    /// `6Eh`/`7Eh` `V4-8`: 4 x 8-bit components extended (`x, y, z, w`).
    V4_8 = 0xE,
    /// `6Fh`/`7Fh` `V4-5`: 16-bit packed 4-component format (bit split not known
    /// from ps2tek `1c91660`).
    V4_5 = 0xF,
}

impl UnpackFormat {
    /// Decodes bits `3..0` of an `UNPACK` command (`0x60..=0x7F`).
    ///
    /// Returns `None` for the reserved combinations `0x3`, `0x7`, and `0xB`.
    #[must_use]
    pub const fn from_low_nibble(nibble: u8) -> Option<Self> {
        match nibble & 0x0F {
            0x0 => Some(Self::S32),
            0x1 => Some(Self::S16),
            0x2 => Some(Self::S8),
            0x4 => Some(Self::V2_32),
            0x5 => Some(Self::V2_16),
            0x6 => Some(Self::V2_8),
            0x8 => Some(Self::V3_32),
            0x9 => Some(Self::V3_16),
            0xA => Some(Self::V3_8),
            0xC => Some(Self::V4_32),
            0xD => Some(Self::V4_16),
            0xE => Some(Self::V4_8),
            0xF => Some(Self::V4_5),
            _ => None,
        }
    }

    /// Number of input bytes consumed per unpacked vector.
    #[must_use]
    pub const fn bytes_per_vector(self) -> usize {
        match self {
            Self::S32 => 4,
            Self::S16 | Self::V2_8 | Self::V4_5 => 2,
            Self::S8 => 1,
            Self::V2_32 | Self::V4_16 => 8,
            Self::V2_16 | Self::V4_8 => 4,
            Self::V3_32 => 12,
            Self::V3_16 => 6,
            Self::V3_8 => 3,
            Self::V4_32 => 16,
        }
    }

    /// Total number of 32-bit input words consumed for `count` unpacked vectors,
    /// including trailing padding to a 32-bit word boundary (ps2tek, `S-16` diagram).
    #[must_use]
    pub const fn input_words(self, count: usize) -> usize {
        (count * self.bytes_per_vector()).div_ceil(4)
    }
}

/// Decompresses one vector from `bytes` (which must hold at least
/// `fmt.bytes_per_vector()` bytes) into `[x, y, z, w]`.
///
/// When `unsigned` is `true` (`IMMEDIATE` bit 14 set), narrow elements are
/// zero-extended; otherwise they are sign-extended (ps2tek, "VIF Commands").
#[must_use]
pub fn unpack_vector(fmt: UnpackFormat, bytes: &[u8], unsigned: bool) -> [u32; 4] {
    let ext16 = |lo: u8, hi: u8| -> u32 {
        let raw = u16::from_le_bytes([lo, hi]);
        if unsigned { u32::from(raw) } else { i32::from(raw as i16) as u32 }
    };
    let ext8 = |b: u8| -> u32 { if unsigned { u32::from(b) } else { i32::from(b as i8) as u32 } };
    let u32_at = |i: usize| -> u32 {
        u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
    };

    match fmt {
        UnpackFormat::S32 => [u32_at(0); 4],
        UnpackFormat::S16 => [ext16(bytes[0], bytes[1]); 4],
        UnpackFormat::S8 => [ext8(bytes[0]); 4],
        UnpackFormat::V2_32 => [u32_at(0), u32_at(4), 0, 0],
        UnpackFormat::V2_16 => [ext16(bytes[0], bytes[1]), ext16(bytes[2], bytes[3]), 0, 0],
        UnpackFormat::V2_8 => [ext8(bytes[0]), ext8(bytes[1]), 0, 0],
        UnpackFormat::V3_32 => [u32_at(0), u32_at(4), u32_at(8), 0],
        UnpackFormat::V3_16 => {
            [ext16(bytes[0], bytes[1]), ext16(bytes[2], bytes[3]), ext16(bytes[4], bytes[5]), 0]
        }
        UnpackFormat::V3_8 => [ext8(bytes[0]), ext8(bytes[1]), ext8(bytes[2]), 0],
        UnpackFormat::V4_32 => [u32_at(0), u32_at(4), u32_at(8), u32_at(12)],
        UnpackFormat::V4_16 => [
            ext16(bytes[0], bytes[1]),
            ext16(bytes[2], bytes[3]),
            ext16(bytes[4], bytes[5]),
            ext16(bytes[6], bytes[7]),
        ],
        UnpackFormat::V4_8 => [ext8(bytes[0]), ext8(bytes[1]), ext8(bytes[2]), ext8(bytes[3])],
        UnpackFormat::V4_5 => {
            // Not known: ps2tek (1c91660) lists `6Fh/7Fh UNPACK V4-5` with a
            // blank body and does not state its bit-to-lane extraction layout.
            // `ps2autotests` or an approved public VIF spec would settle it.
            [0, 0, 0, 0]
        }
    }
}

/// Plain-data streaming state for an in-progress `UNPACK` command.
///
/// Uses a fixed 16-byte staging buffer so streaming across arbitrary FIFO
/// boundaries never allocates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnpackState {
    /// Encoded low nibble of `CMD` (`0x0..=0xF`).
    pub fmt_nibble: u8,
    /// Whether `CMD` bit 4 (write masking) is set.
    pub masked: bool,
    /// Whether `IMMEDIATE` bit 14 (zero-extend) is set.
    pub unsigned: bool,
    /// Current target quadword address in VU data memory (`0..=1023`).
    pub addr_qwords: u16,
    /// Remaining vectors to emit (`0` when done).
    pub remaining_vectors: u16,
    /// Remaining 32-bit input words (including trailing alignment padding).
    pub remaining_words: u16,
    /// Staging byte buffer for assembling one vector across 32-bit words.
    pub buf: [u8; 16],
    /// Number of valid bytes currently in `buf`.
    pub buf_len: u8,
}

state_struct!(UnpackState {
    fmt_nibble,
    masked,
    unsigned,
    addr_qwords,
    remaining_vectors,
    remaining_words,
    buf,
    buf_len,
});

impl UnpackState {
    /// Initializes streaming state for an `UNPACK` command.
    #[must_use]
    pub fn start(
        fmt: UnpackFormat,
        masked: bool,
        unsigned: bool,
        start_qword: u16,
        count: u16,
    ) -> Self {
        let words = fmt.input_words(usize::from(count)) as u16;
        Self {
            fmt_nibble: fmt as u8,
            masked,
            unsigned,
            addr_qwords: start_qword & 0x03FF,
            remaining_vectors: count,
            remaining_words: words,
            buf: [0; 16],
            buf_len: 0,
        }
    }

    /// Clamps staging cursor and target address after loading a savestate.
    pub fn normalize(&mut self) {
        let max_buf = UnpackFormat::from_low_nibble(self.fmt_nibble)
            .map_or(0, |fmt| fmt.bytes_per_vector().saturating_sub(1))
            .min(15) as u8;
        self.buf_len = self.buf_len.min(max_buf);
        self.addr_qwords &= 0x03FF;
    }

    /// Feeds one 32-bit little-endian input word and invokes `emit(qword_addr, vector)`
    /// for every complete vector produced (up to 4 vectors for `S-8`).
    ///
    /// Returns `true` when all input words for this `UNPACK` have been consumed.
    pub fn push_word(&mut self, word: u32, mut emit: impl FnMut(u16, [u32; 4])) -> bool {
        let Some(fmt) = UnpackFormat::from_low_nibble(self.fmt_nibble) else {
            self.remaining_vectors = 0;
            self.remaining_words = 0;
            return true;
        };
        let bytes = word.to_le_bytes();
        let vec_bytes = fmt.bytes_per_vector();

        for b in bytes {
            if self.remaining_vectors == 0 {
                break;
            }
            if usize::from(self.buf_len) >= self.buf.len() {
                self.buf_len = 0;
            }
            self.buf[usize::from(self.buf_len)] = b;
            self.buf_len += 1;
            if usize::from(self.buf_len) >= vec_bytes {
                let vec = unpack_vector(fmt, &self.buf[..vec_bytes], self.unsigned);
                emit(self.addr_qwords, vec);
                self.addr_qwords = (self.addr_qwords + 1) & 0x03FF;
                self.remaining_vectors -= 1;
                self.buf_len = 0;
            }
        }
        self.remaining_words = self.remaining_words.saturating_sub(1);
        self.remaining_words == 0
    }
}
