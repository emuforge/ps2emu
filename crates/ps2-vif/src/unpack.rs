//! VIF `UNPACK` (`60h..7Fh`) format decoding, `STCYCL` skipping/filling writes,
//! `STMOD` addition decompression, and `STMASK` write masking.
//!
//! Sources:
//! - ps2tek (`1c91660`), "VIF Commands" (`01h STCYCL`, `05h STMOD`, `20h STMASK`,
//!   `30h STROW`, `31h STCOL`, `60h-7Fh UNPACK`) and "VIF UNPACK".
//! - `ps2autotests` (`97469ff`), `dma/vif/unpack.elf` (`V2-*` Z/W lane
//!   replication, `V3-*` W=0, `V4-5` 5:5:5:1 expansion, `Set 4096 bytes`),
//!   `dma/vif/stmod.elf` (`MODE` `0..=3` with and without masking), and
//!   `dma/vif/stcycl.elf` (`WL == 0`, skipping `0 < WL <= CL`, filling `WL > CL`,
//!   and `COL`/`ROW`/`MASK` cycle indexing).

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
    /// `64h`/`74h` `V2-32`: 2 x 32-bit components replicated to `{x, y, x, y}`
    /// (`ps2autotests` `dma/vif/unpack.elf`).
    V2_32 = 0x4,
    /// `65h`/`75h` `V2-16`: 2 x 16-bit components extended and replicated to `{x, y, x, y}`
    /// (`ps2autotests` `dma/vif/unpack.elf`).
    V2_16 = 0x5,
    /// `66h`/`76h` `V2-8`: 2 x 8-bit components extended and replicated to `{x, y, x, y}`
    /// (`ps2autotests` `dma/vif/unpack.elf`).
    V2_8 = 0x6,
    /// `68h`/`78h` `V3-32`: 3 x 32-bit components `{x, y, z, 0}`
    /// (`ps2autotests` `dma/vif/unpack.elf`).
    V3_32 = 0x8,
    /// `69h`/`79h` `V3-16`: 3 x 16-bit components extended `{x, y, z, 0}`
    /// (`ps2autotests` `dma/vif/unpack.elf`).
    V3_16 = 0x9,
    /// `6Ah`/`7Ah` `V3-8`: 3 x 8-bit components extended `{x, y, z, 0}`
    /// (`ps2autotests` `dma/vif/unpack.elf`).
    V3_8 = 0xA,
    /// `6Ch`/`7Ch` `V4-32`: 4 x 32-bit components `{x, y, z, w}`.
    V4_32 = 0xC,
    /// `6Dh`/`7Dh` `V4-16`: 4 x 16-bit components extended `{x, y, z, w}`.
    V4_16 = 0xD,
    /// `6Eh`/`7Eh` `V4-8`: 4 x 8-bit components extended `{x, y, z, w}`.
    V4_8 = 0xE,
    /// `6Fh`/`7Fh` `V4-5`: 16-bit packed 5:5:5:1 expanded to
    /// `{(r<<3), (g<<3), (b<<3), (a<<7)}` (`ps2autotests` `dma/vif/unpack.elf`).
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
/// `V2-*` replicates `[x, y]` into `[x, y, x, y]`, `V3-*` sets `w = 0`, and
/// `V4-5` expands 16-bit 5:5:5:1 into `[r<<3, g<<3, b<<3, a<<7]`
/// (`ps2autotests` `97469ff`, `dma/vif/unpack.elf`).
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
        UnpackFormat::V2_32 => {
            let x = u32_at(0);
            let y = u32_at(4);
            [x, y, x, y]
        }
        UnpackFormat::V2_16 => {
            let x = ext16(bytes[0], bytes[1]);
            let y = ext16(bytes[2], bytes[3]);
            [x, y, x, y]
        }
        UnpackFormat::V2_8 => {
            let x = ext8(bytes[0]);
            let y = ext8(bytes[1]);
            [x, y, x, y]
        }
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
            let raw = u16::from_le_bytes([bytes[0], bytes[1]]);
            [
                u32::from((raw & 0x001F) << 3),
                u32::from(((raw >> 5) & 0x001F) << 3),
                u32::from(((raw >> 10) & 0x001F) << 3),
                u32::from(((raw >> 15) & 0x0001) << 7),
            ]
        }
    }
}

/// Applies `VIFn_MODE` addition decompression and `VIFn_MASK` (`0` = DATA,
/// `1` = ROW, `2` = COL, `3` = write-protect) to one unpacked or filled vector.
///
/// Returns `(value, lane_mask)` where bit `i` (`0..=3`) of `lane_mask` is `1`
/// when lane `i` is written and `0` when write-protected. Updates `row` on
/// unmasked `DATA` lanes for `MODE == 2` (difference: `row += data`) and
/// `MODE == 3` (`row = data`), leaving `row` unchanged on masked or filling
/// lanes (`ps2autotests` `97469ff`, `dma/vif/stmod.elf` and `dma/vif/stcycl.elf`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn apply_mask_and_mode(
    data: [u32; 4],
    is_fill: bool,
    masked: bool,
    mode: u32,
    mask: u32,
    row: &mut [u32; 4],
    col: [u32; 4],
    cycle_idx: u8,
) -> ([u32; 4], u8) {
    let cyc = usize::from(cycle_idx.min(3));
    let mut out = [0u32; 4];
    let mut lane_mask = 0u8;
    for i in 0..4 {
        let code = if masked { ((mask >> (cyc * 8 + i * 2)) & 0x3) as u8 } else { 0 };
        match code {
            0 => {
                let val = if is_fill {
                    row[i]
                } else {
                    match mode & 0x3 {
                        0 => data[i],
                        1 => data[i].wrapping_add(row[i]),
                        2 => {
                            let sum = data[i].wrapping_add(row[i]);
                            row[i] = sum;
                            sum
                        }
                        _ => {
                            row[i] = data[i];
                            data[i]
                        }
                    }
                };
                out[i] = val;
                lane_mask |= 1 << i;
            }
            1 => {
                out[i] = row[i];
                lane_mask |= 1 << i;
            }
            2 => {
                out[i] = col[cyc];
                lane_mask |= 1 << i;
            }
            _ => {
                // Code 3: write-protect; do not write lane `i` or update `row`.
            }
        }
    }
    (out, lane_mask)
}

/// Result of advancing one `UNPACK` processing step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnpackStep {
    /// Consumed input bytes into the staging buffer; no quadword emitted yet.
    NeedMoreBytes,
    /// Produced one output quadword (with 4-bit write mask) and advanced
    /// address and cycle counters.
    Emit {
        /// Target quadword address in VU data memory (`0..=1023`).
        qword_addr: u16,
        /// Decompressed/masked 128-bit vector `[x, y, z, w]`.
        value: [u32; 4],
        /// 4-bit write mask (`bit i = 1` writes lane `i`, `0` = write-protected).
        lane_mask: u8,
        /// Whether this was the final output quadword of the `UNPACK`.
        done: bool,
    },
    /// `UNPACK` already had zero remaining outputs and finished immediately.
    Finished,
}

/// Plain-data streaming state for an in-progress `UNPACK` command.
///
/// Uses fixed staging buffers so streaming across arbitrary FIFO and action
/// queue boundaries never allocates.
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
    /// Remaining output quadwords to write (`0` when done).
    pub remaining_outputs: u16,
    /// Remaining 32-bit input words expected from the FIFO.
    pub remaining_words: u16,
    /// Latched `VIFn_CYCLE.CL` at command start.
    pub cl: u8,
    /// Latched `VIFn_CYCLE.WL` at command start.
    pub wl: u8,
    /// Current cycle index within the `WL` write cycle (`0..WL`, or saturating
    /// up to `255` when `WL == 0`).
    pub cycle_idx: u8,
    /// Staging byte buffer for assembling one input vector across 32-bit words.
    pub buf: [u8; 16],
    /// Number of valid bytes currently in `buf`.
    pub buf_len: u8,
    /// Bytes of the current 32-bit input word being consumed.
    pub word_bytes: [u8; 4],
    /// Unread bytes remaining in `word_bytes` (`0..=4`; `0` = empty).
    pub word_rem: u8,
}

state_struct!(UnpackState {
    fmt_nibble,
    masked,
    unsigned,
    addr_qwords,
    remaining_outputs,
    remaining_words,
    cl,
    wl,
    cycle_idx,
    buf,
    buf_len,
    word_bytes,
    word_rem,
});

impl UnpackState {
    /// Initializes streaming state for an `UNPACK` command with latched
    /// `VIFn_CYCLE` (`cl`, `wl`).
    #[must_use]
    pub fn start(
        fmt: UnpackFormat,
        masked: bool,
        unsigned: bool,
        start_qword: u16,
        count: u16,
        cl: u8,
        wl: u8,
    ) -> Self {
        let input_vectors = if wl == 0 && cl > 0 {
            usize::from(count.min(u16::from(cl)))
        } else if wl > cl {
            let full = count / u16::from(wl);
            let rem = count % u16::from(wl);
            usize::from(full) * usize::from(cl) + usize::from(rem.min(u16::from(cl)))
        } else {
            usize::from(count)
        };
        let words = fmt.input_words(input_vectors) as u16;
        Self {
            fmt_nibble: fmt as u8,
            masked,
            unsigned,
            addr_qwords: start_qword & 0x03FF,
            remaining_outputs: count,
            remaining_words: words,
            cl,
            wl,
            cycle_idx: 0,
            buf: [0; 16],
            buf_len: 0,
            word_bytes: [0; 4],
            word_rem: 0,
        }
    }

    /// Clamps staging cursors, cycle index, and target address after loading a
    /// savestate.
    pub fn normalize(&mut self) {
        let max_buf = UnpackFormat::from_low_nibble(self.fmt_nibble)
            .map_or(0, |fmt| fmt.bytes_per_vector().saturating_sub(1))
            .min(15) as u8;
        self.buf_len = self.buf_len.min(max_buf);
        self.word_rem = self.word_rem.min(4);
        self.addr_qwords &= 0x03FF;
        if self.wl > 0 && self.cycle_idx >= self.wl {
            self.cycle_idx %= self.wl;
        }
    }

    /// Whether the current output quadword is a filling-write cycle
    /// (`(WL == 0 && CL > 0)` or `WL > CL`, with `cycle_idx >= CL`), consuming
    /// no input stream data.
    #[must_use]
    pub const fn is_fill_cycle(&self) -> bool {
        ((self.wl == 0 && self.cl > 0) || self.wl > self.cl) && self.cycle_idx >= self.cl
    }

    /// Whether `UNPACK` is blocked waiting for a 32-bit word from the VIF FIFO.
    #[must_use]
    pub const fn needs_input_word(&self) -> bool {
        self.remaining_outputs > 0 && !self.is_fill_cycle() && self.word_rem == 0
    }

    /// Whether `UNPACK` can advance one step given whether a FIFO word is ready.
    #[must_use]
    pub const fn can_advance(&self, has_fifo_word: bool) -> bool {
        self.remaining_outputs == 0 || !self.needs_input_word() || has_fifo_word
    }

    fn advance_after_emit(&mut self) {
        self.remaining_outputs = self.remaining_outputs.saturating_sub(1);
        if self.wl == 0 {
            self.addr_qwords = (self.addr_qwords + 1) & 0x03FF;
            self.cycle_idx = self.cycle_idx.saturating_add(1);
        } else if self.wl <= self.cl {
            let next_cyc = self.cycle_idx.wrapping_add(1);
            if next_cyc >= self.wl {
                self.cycle_idx = 0;
                let skip = u16::from(self.cl - self.wl);
                self.addr_qwords = (self.addr_qwords + 1 + skip) & 0x03FF;
            } else {
                self.cycle_idx = next_cyc;
                self.addr_qwords = (self.addr_qwords + 1) & 0x03FF;
            }
        } else {
            self.addr_qwords = (self.addr_qwords + 1) & 0x03FF;
            let next_cyc = self.cycle_idx.wrapping_add(1);
            self.cycle_idx = if next_cyc >= self.wl { 0 } else { next_cyc };
        }
    }

    /// Advances `UNPACK` by at most one 32-bit input word or one emitted output
    /// quadword, applying `STCYCL`, `STMOD`, and `STMASK` (`ROW`/`COL`/write-protect).
    pub fn step(
        &mut self,
        next_word: impl FnOnce() -> Option<u32>,
        mode: u32,
        mask: u32,
        row: &mut [u32; 4],
        col: [u32; 4],
    ) -> UnpackStep {
        if self.remaining_outputs == 0 {
            self.word_rem = 0;
            return UnpackStep::Finished;
        }
        let Some(fmt) = UnpackFormat::from_low_nibble(self.fmt_nibble) else {
            self.remaining_outputs = 0;
            self.remaining_words = 0;
            self.word_rem = 0;
            return UnpackStep::Finished;
        };

        if self.is_fill_cycle() {
            let addr = self.addr_qwords;
            let (value, lane_mask) = apply_mask_and_mode(
                [0; 4],
                true,
                self.masked,
                mode,
                mask,
                row,
                col,
                self.cycle_idx,
            );
            self.advance_after_emit();
            let done = self.remaining_outputs == 0;
            if done {
                self.word_rem = 0;
            }
            return UnpackStep::Emit { qword_addr: addr, value, lane_mask, done };
        }

        if self.word_rem == 0 {
            let Some(word) = next_word() else {
                return UnpackStep::NeedMoreBytes;
            };
            self.word_bytes = word.to_le_bytes();
            self.word_rem = 4;
            self.remaining_words = self.remaining_words.saturating_sub(1);
        }

        let vec_bytes = fmt.bytes_per_vector();
        let mut buf_len = usize::from(self.buf_len);
        if buf_len >= self.buf.len() {
            buf_len = 0;
        }
        let need = vec_bytes.saturating_sub(buf_len);
        let take = usize::from(self.word_rem).min(need);
        if take > 0 {
            let src_start = usize::from(4 - self.word_rem);
            self.buf[buf_len..buf_len + take]
                .copy_from_slice(&self.word_bytes[src_start..src_start + take]);
            self.word_rem -= take as u8;
            buf_len += take;
            self.buf_len = buf_len as u8;
        }

        if buf_len >= vec_bytes {
            let data = unpack_vector(fmt, &self.buf[..vec_bytes], self.unsigned);
            let addr = self.addr_qwords;
            let (value, lane_mask) =
                apply_mask_and_mode(data, false, self.masked, mode, mask, row, col, self.cycle_idx);
            self.buf_len = 0;
            self.advance_after_emit();
            let done = self.remaining_outputs == 0;
            if done {
                self.word_rem = 0;
            }
            UnpackStep::Emit { qword_addr: addr, value, lane_mask, done }
        } else {
            UnpackStep::NeedMoreBytes
        }
    }
}
