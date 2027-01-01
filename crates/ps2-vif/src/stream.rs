//! Runs commands of a VIF1 stream straight from the DMA data.
//!
//! VIF1 reads at most one word in a cycle. The times at which the DMAC refills the FIFO
//! change nothing as long as it does not run dry, so a stretch of commands can read the
//! data where it lies. [`Vif::run_stream`] does that for the commands that only change
//! VIF1's registers and VU memory, and stops at the others.

use ps2_types::Cycle;

use crate::unpack::{UnpackFormat, UnpackState, UnpackStep};
use crate::{CmdPhase, VIF1_FIFO_QWORDS, Vif, VifUnit, stat};

/// Quadwords of VU1 memory.
const VU1_QWORDS: usize = 1024;

/// The cycles from one refill of a FIFO with `len` quadwords to the next. The DMAC moves
/// a quadword in one bus cycle.
#[inline]
#[must_use]
pub fn refill_cycles(len: u8) -> Cycle {
    (Cycle::from(len) * 2).clamp(8, 32)
}

/// The stream from the current quadword on: that one, the FIFO, then the DMA data.
struct Source<'a> {
    current: [u32; 4],
    fifo: &'a [[u32; 4]; VIF1_FIFO_QWORDS],
    head: usize,
    /// Words before `more`.
    len: usize,
    more: &'a [[u8; 4]],
    /// The words that may be read.
    end: usize,
}

impl Source<'_> {
    /// The word at `at`, or 0 after the end.
    #[inline(always)]
    fn word(&self, at: usize) -> u32 {
        if at >= self.len {
            self.more.get(at - self.len).map_or(0, |w| u32::from_le_bytes(*w))
        } else if at >= 4 {
            self.fifo[(self.head + at / 4 - 1) % VIF1_FIFO_QWORDS][at % 4]
        } else {
            self.current[at]
        }
    }

    fn quadword(&self, index: usize) -> [u32; 4] {
        std::array::from_fn(|i| self.word(index * 4 + i))
    }

    /// The words that lie together from `at` on, which is before `more`.
    #[inline(always)]
    fn together(&self, at: usize) -> &[u32] {
        if at < 4 {
            return &self.current[at..];
        }
        let from = (self.head * 4 + at - 4) % (VIF1_FIFO_QWORDS * 4);
        let all = &self.fifo.as_flattened()[from..];
        &all[..all.len().min(self.len - at)]
    }
}

/// How far the stream has run.
struct Progress {
    /// The next word.
    word: usize,
    /// Cycles since the start.
    time: usize,
    /// The first refill that is not before `time`.
    refill: usize,
    /// Quadwords that the refills before `time` took, out of `ready`.
    filled: usize,
    ready: usize,
    /// Quadwords before those.
    len: usize,
}

impl Progress {
    /// Goes on by `words` and `time`. `read(t)` is how many of the words are read in the
    /// first `t` cycles (monotonic, at most 1 word per cycle).
    #[inline(always)]
    fn advance(&mut self, words: usize, time: usize, read: impl Fn(usize) -> usize) {
        let end = self.time + time;
        if self.refill < end {
            // Fast path: while every refill tops the FIFO back to 16 quadwords, each
            // refill advances `self.refill` by exactly 32 cycles and VIF1 consumes at
            // most 8 quadwords per 32 cycles, so all `k` refills resolve in O(1).
            let k = ((end - 1 - self.refill) >> 5) + 1;
            let rd_first = (self.word + read(self.refill - self.time)).div_ceil(4);
            let total = self.len + self.filled;
            if total >= rd_first && total - rd_first <= VIF1_FIFO_QWORDS {
                let r_last = self.refill + ((k - 1) << 5);
                let rd_last = (self.word + read(r_last - self.time)).div_ceil(4);
                let needed_total = rd_last + VIF1_FIFO_QWORDS;
                if needed_total <= self.len + self.ready {
                    self.filled = needed_total - self.len;
                    self.refill += k << 5;
                    self.word += words;
                    self.time = end;
                    return;
                }
            }
            while self.refill < end {
                let read = (self.word + read(self.refill - self.time)).div_ceil(4);
                let left = (self.len + self.filled).saturating_sub(read);
                let fill = (VIF1_FIFO_QWORDS - left).min(self.ready - self.filled);
                self.filled += fill;
                self.refill += refill_cycles((left + fill) as u8) as usize;
            }
        }
        self.word += words;
        self.time = end;
    }
}

/// Rate at which an `UNPACK` format consumes 32-bit words per cycle (division-free).
#[derive(Clone, Copy)]
enum ReadRate {
    /// 1 word per cycle (`S32`, `V2_16`, `V4_8`, `V2_32`, `V4_16`, `V3_32`, `V4_32`).
    OnePer1,
    /// 1 word per 2 cycles (`S16`, `V2_8`, `V4_5`, `V3_8`).
    OnePer2,
    /// 1 word per 4 cycles (`S8`).
    OnePer4,
    /// 3 words per 4 cycles (`V3_16`).
    ThreePer4,
}

impl ReadRate {
    #[inline(always)]
    const fn read(self, t: usize) -> usize {
        match self {
            Self::OnePer1 => t,
            Self::OnePer2 => t.div_ceil(2),
            Self::OnePer4 => t.div_ceil(4),
            Self::ThreePer4 => (t >> 2) * 3 + [0, 1, 2, 2][t & 3],
        }
    }
}

/// The smallest piece of a format that is made of whole words.
#[derive(Clone, Copy)]
struct Unit {
    words: usize,
    vectors: usize,
    cycles: usize,
    rate: ReadRate,
}

impl Unit {
    const fn of(fmt: UnpackFormat) -> Self {
        let (words, vectors, cycles, rate) = match fmt {
            UnpackFormat::S32 | UnpackFormat::V2_16 | UnpackFormat::V4_8 => {
                (1, 1, 1, ReadRate::OnePer1)
            }
            UnpackFormat::S16 | UnpackFormat::V2_8 | UnpackFormat::V4_5 => {
                (1, 2, 2, ReadRate::OnePer2)
            }
            UnpackFormat::S8 => (1, 4, 4, ReadRate::OnePer4),
            UnpackFormat::V2_32 | UnpackFormat::V4_16 => (2, 1, 2, ReadRate::OnePer1),
            UnpackFormat::V3_32 => (3, 1, 3, ReadRate::OnePer1),
            UnpackFormat::V4_32 => (4, 1, 4, ReadRate::OnePer1),
            // A vector that ends within a word leaves a cycle in which only the rest of
            // that word is taken.
            UnpackFormat::V3_16 => (3, 2, 4, ReadRate::ThreePer4),
            UnpackFormat::V3_8 => (3, 4, 6, ReadRate::OnePer2),
        };
        Self { words, vectors, cycles, rate }
    }

    /// Words and cycles of `vectors` at the end, fewer than a unit has.
    const fn tail(self, vectors: usize) -> (usize, usize) {
        match (self.words, vectors) {
            (_, 0) => (0, 0),
            (3, _) if self.vectors == 2 => (2, 2),
            (3, n) => (n, n * 2 - 1),
            (_, n) => (1, n),
        }
    }

    /// Words read in the first `t` cycles.
    #[inline(always)]
    const fn read(self, t: usize) -> usize {
        self.rate.read(t)
    }

    /// `n / self.vectors` without hardware division (`vectors` is always 1, 2, or 4).
    #[inline(always)]
    const fn div_vectors(self, n: usize) -> usize {
        n >> self.vectors.trailing_zeros()
    }

    /// `n / self.words` without hardware division (`words` is 1, 2, 3, or 4).
    #[inline(always)]
    const fn div_words(self, n: usize) -> usize {
        match self.words {
            1 => n,
            2 => n >> 1,
            4 => n >> 2,
            _ => n / 3,
        }
    }

    /// `n / self.cycles` without hardware division (`cycles` is 1, 2, 3, 4, or 6).
    #[inline(always)]
    const fn div_cycles(self, n: usize) -> usize {
        match self.cycles {
            1 => n,
            2 => n >> 1,
            4 => n >> 2,
            3 => n / 3,
            _ => n / 6,
        }
    }
}

/// What a masked write keeps, and what it puts in place of the data.
#[derive(Clone, Copy)]
struct Merge {
    data: [u32; 4],
    fixed: [u32; 4],
    keep: [u32; 4],
}

#[inline(always)]
fn write_vec<const MASKED: bool>(to: &mut [u8; 16], v: [u32; 4], m: Merge) {
    let out = if MASKED {
        let ws = to.as_chunks::<4>().0;
        let cur = [
            u32::from_le_bytes(ws[0]),
            u32::from_le_bytes(ws[1]),
            u32::from_le_bytes(ws[2]),
            u32::from_le_bytes(ws[3]),
        ];
        [
            (cur[0] & m.keep[0]) | (v[0] & m.data[0]) | m.fixed[0],
            (cur[1] & m.keep[1]) | (v[1] & m.data[1]) | m.fixed[1],
            (cur[2] & m.keep[2]) | (v[2] & m.data[2]) | m.fixed[2],
            (cur[3] & m.keep[3]) | (v[3] & m.data[3]) | m.fixed[3],
        ]
    } else {
        v
    };
    let dst = to.as_chunks_mut::<4>().0;
    dst[0] = out[0].to_le_bytes();
    dst[1] = out[1].to_le_bytes();
    dst[2] = out[2].to_le_bytes();
    dst[3] = out[3].to_le_bytes();
}

/// Where the vectors go.
struct Target<'a> {
    memory: &'a mut [[u8; 16]; VU1_QWORDS],
    merge: Merge,
    addr: usize,
    cycle: usize,
    /// What to add after each vector, or 0 when that depends on the cycle.
    stride: usize,
    wl: usize,
    skip: usize,
}

impl Target<'_> {
    #[inline(always)]
    fn put<const MASKED: bool>(&mut self, v: [u32; 4]) {
        write_vec::<MASKED>(&mut self.memory[self.addr & (VU1_QWORDS - 1)], v, self.merge);
        if self.stride > 0 {
            self.addr += self.stride;
        } else {
            self.addr += 1;
            self.cycle += 1;
            if self.cycle >= self.wl {
                self.cycle = 0;
                self.addr += self.skip;
            }
        }
    }

    /// Writes `chunks` of `WORDS` little-endian `u32`s using stride-1 contiguous slices
    /// (splitting at most once on a 1024-qword VU1 memory wrap) so LLVM can auto-vectorize.
    #[inline(always)]
    fn write_chunks_stride1<const MASKED: bool, const WORDS: usize, const VECTORS: usize>(
        &mut self,
        chunks: &[[[u8; 4]; WORDS]],
        vectors: &impl Fn([u32; WORDS]) -> [[u32; 4]; VECTORS],
    ) {
        let merge = self.merge;
        let mut rem = chunks;
        while !rem.is_empty() {
            let start = self.addr & (VU1_QWORDS - 1);
            let fit_vecs = VU1_QWORDS - start;
            let fit_units = (fit_vecs / VECTORS).min(rem.len());
            if fit_units > 0 {
                let (now, later) = rem.split_at(fit_units);
                let dst = &mut self.memory[start..start + fit_units * VECTORS];
                for (out, words) in dst.as_chunks_mut::<VECTORS>().0.iter_mut().zip(now) {
                    let vs = vectors(words.map(u32::from_le_bytes));
                    for i in 0..VECTORS {
                        write_vec::<MASKED>(&mut out[i], vs[i], merge);
                    }
                }
                self.addr += fit_units * VECTORS;
                rem = later;
            } else {
                let (first, later) = rem.split_at(1);
                for v in vectors(first[0].map(u32::from_le_bytes)) {
                    self.put::<MASKED>(v);
                }
                rem = later;
            }
        }
    }

    /// Unpacks `units` units and `tail` vectors from the word `at` on.
    #[inline(always)]
    fn all<const MASKED: bool, const WORDS: usize, const VECTORS: usize>(
        &mut self,
        src: &Source,
        at: usize,
        (units, tail): (usize, usize),
        vectors: impl Fn([u32; WORDS]) -> [[u32; 4]; VECTORS],
    ) {
        let end = at + units * WORDS;
        let mut at = at;
        while at < end && at < src.len {
            let words = src.together(at);
            let words = &words[..words.len().min(end - at)];
            for words in words.as_chunks::<WORDS>().0 {
                for v in vectors(*words) {
                    self.put::<MASKED>(v);
                }
            }
            at += words.len() / WORDS * WORDS;
            if words.len() < WORDS || !words.len().is_multiple_of(WORDS) {
                for v in vectors(std::array::from_fn(|i| src.word(at + i))) {
                    self.put::<MASKED>(v);
                }
                at += WORDS;
            }
        }
        if at < end {
            let chunks = src.more[at - src.len..end - src.len].as_chunks::<WORDS>().0;
            if self.stride == 1 {
                self.write_chunks_stride1::<MASKED, WORDS, VECTORS>(chunks, &vectors);
            } else if self.stride > 1 {
                let stride = self.stride;
                let merge = self.merge;
                let mut addr = self.addr;
                for words in chunks {
                    for v in vectors(words.map(u32::from_le_bytes)) {
                        write_vec::<MASKED>(&mut self.memory[addr & (VU1_QWORDS - 1)], v, merge);
                        addr += stride;
                    }
                }
                self.addr = addr;
            } else {
                let wl = self.wl;
                let skip = self.skip;
                let merge = self.merge;
                let mut addr = self.addr;
                let mut cycle = self.cycle;
                for words in chunks {
                    for v in vectors(words.map(u32::from_le_bytes)) {
                        write_vec::<MASKED>(&mut self.memory[addr & (VU1_QWORDS - 1)], v, merge);
                        addr += 1;
                        cycle += 1;
                        if cycle >= wl {
                            cycle = 0;
                            addr += skip;
                        }
                    }
                }
                self.addr = addr;
                self.cycle = cycle;
            }
        }
        if tail > 0 {
            let last = vectors(std::array::from_fn(|i| src.word(end + i)));
            for &v in &last[..tail] {
                self.put::<MASKED>(v);
            }
        }
    }

    /// Copies whole vectors to one address after the other.
    fn copy(&mut self, words: &[[u8; 4]]) {
        let mut from = words.as_flattened();
        while !from.is_empty() {
            let addr = self.addr % VU1_QWORDS;
            let (now, later) = from.split_at(from.len().min((VU1_QWORDS - addr) * 16));
            self.memory.as_flattened_mut()[addr * 16..][..now.len()].copy_from_slice(now);
            self.addr += now.len() / 16;
            from = later;
        }
    }

    /// One loop for each format, sign and way of writing.
    fn unpack<const MASKED: bool, const UNSIGNED: bool>(
        &mut self,
        fmt: UnpackFormat,
        src: &Source,
        at: usize,
        n: (usize, usize),
    ) {
        let half = |v: u32| if UNSIGNED { v & 0xFFFF } else { i32::from(v as u16 as i16) as u32 };
        let byte = |v: u32| if UNSIGNED { v & 0xFF } else { i32::from(v as u8 as i8) as u32 };
        let five =
            |v: u32| [(v & 31) << 3, (v >> 5 & 31) << 3, (v >> 10 & 31) << 3, (v >> 15 & 1) << 7];
        match fmt {
            UnpackFormat::S32 => self.all::<MASKED, 1, 1>(src, at, n, |[a]| [[a; 4]]),
            UnpackFormat::S16 => {
                self.all::<MASKED, 1, 2>(src, at, n, |[a]| [[half(a); 4], [half(a >> 16); 4]]);
            }
            UnpackFormat::S8 => self.all::<MASKED, 1, 4>(src, at, n, |[a]| {
                [[byte(a); 4], [byte(a >> 8); 4], [byte(a >> 16); 4], [byte(a >> 24); 4]]
            }),
            UnpackFormat::V2_32 => self.all::<MASKED, 2, 1>(src, at, n, |[a, b]| [[a, b, a, b]]),
            UnpackFormat::V2_16 => self.all::<MASKED, 1, 1>(src, at, n, |[a]| {
                let (x, y) = (half(a), half(a >> 16));
                [[x, y, x, y]]
            }),
            UnpackFormat::V2_8 => self.all::<MASKED, 1, 2>(src, at, n, |[a]| {
                let [x, y, z, w] = [byte(a), byte(a >> 8), byte(a >> 16), byte(a >> 24)];
                [[x, y, x, y], [z, w, z, w]]
            }),
            UnpackFormat::V3_32 => self.all::<MASKED, 3, 1>(src, at, n, |[a, b, c]| [[a, b, c, 0]]),
            UnpackFormat::V3_16 => self.all::<MASKED, 3, 2>(src, at, n, |[a, b, c]| {
                [[half(a), half(a >> 16), half(b), 0], [half(b >> 16), half(c), half(c >> 16), 0]]
            }),
            UnpackFormat::V3_8 => self.all::<MASKED, 3, 4>(src, at, n, |[a, b, c]| {
                [
                    [byte(a), byte(a >> 8), byte(a >> 16), 0],
                    [byte(a >> 24), byte(b), byte(b >> 8), 0],
                    [byte(b >> 16), byte(b >> 24), byte(c), 0],
                    [byte(c >> 8), byte(c >> 16), byte(c >> 24), 0],
                ]
            }),
            UnpackFormat::V4_32 if !MASKED && self.stride == 1 => {
                // What is in the FIFO, and the vector that may be partly in it.
                let units = n.0;
                let first = src.len.saturating_sub(at).div_ceil(4).min(units);
                self.all::<MASKED, 4, 1>(src, at, (first, 0), |v| [v]);
                if first < units {
                    let from = at + first * 4 - src.len;
                    self.copy(&src.more[from..][..(units - first) * 4]);
                }
            }
            UnpackFormat::V4_32 => self.all::<MASKED, 4, 1>(src, at, n, |v| [v]),
            UnpackFormat::V4_16 => self.all::<MASKED, 2, 1>(src, at, n, |[a, b]| {
                [[half(a), half(a >> 16), half(b), half(b >> 16)]]
            }),
            UnpackFormat::V4_8 => self.all::<MASKED, 1, 1>(src, at, n, |[a]| {
                [[byte(a), byte(a >> 8), byte(a >> 16), byte(a >> 24)]]
            }),
            UnpackFormat::V4_5 => {
                self.all::<MASKED, 1, 2>(src, at, n, |[a]| [five(a), five(a >> 16)]);
            }
        }
    }
}

/// Disjoint mutable view of the non-FIFO `Vif` registers updated by [`Vif::run_stream`],
/// allowing [`Source`] to borrow `&self.fifo` directly without copying 256 bytes per call.
struct StreamRegs<'a> {
    stat: &'a mut u32,
    mark: &'a mut u32,
    cycle: &'a mut u32,
    mode: &'a mut u32,
    num: &'a mut u32,
    mask: &'a mut u32,
    code: &'a mut u32,
    itops: &'a mut u32,
    base: &'a mut u32,
    ofst: &'a mut u32,
    tops: &'a mut u32,
    row: &'a mut [u32; 4],
    col: &'a mut [u32; 4],
    phase: &'a mut CmdPhase,
    sub_index: &'a mut u8,
    unpack: &'a mut UnpackState,
    signals: crate::VifSignals,
}

impl StreamRegs<'_> {
    /// Runs one command, or returns false.
    #[inline]
    fn stream_command(&mut self, src: &Source, p: &mut Progress, cycles: usize) -> bool {
        let code = src.word(p.word);
        let imm = code & 0xFFFF;
        let values = match code >> 24 {
            0x20 => 1,
            0x30 | 0x31 => 4,
            _ => 0,
        };
        if p.time + 1 + values > cycles || p.word + 1 + values > src.end {
            return false;
        }
        let quad = || std::array::from_fn(|i| src.word(p.word + 1 + i));
        let s = self.signals;
        match code >> 24 {
            0x00 => {}
            0x01 => *self.cycle = imm,
            0x02 => {
                *self.ofst = imm & 0x03FF;
                *self.stat &= !stat::DBF;
                *self.tops = *self.base;
            }
            0x03 => *self.base = imm & 0x03FF,
            0x04 => *self.itops = imm & 0x03FF,
            0x05 => *self.mode = imm & 0x03,
            0x07 => {
                *self.mark = imm;
                *self.stat |= stat::MRK;
            }
            0x10 if !s.vu_running => {}
            0x11 if !s.vu_running && !s.gif_path1_active && !s.gif_path2_active => {}
            0x13 if !s.vu_running
                && !s.gif_path1_active
                && !s.gif_path2_active
                && !s.gif_path3_pending => {}
            0x20 => *self.mask = src.word(p.word + 1),
            0x30 => {
                *self.row = quad();
                *self.sub_index = 0;
            }
            0x31 => {
                *self.col = quad();
                *self.sub_index = 0;
            }
            op @ 0x60..=0x7F => {
                let Some(fmt) = UnpackFormat::from_low_nibble(op as u8) else { return false };
                let tops = if imm & 0x8000 != 0 { *self.tops as u16 } else { 0 };
                let addr = (imm as u16 & 0x03FF) + (tops & 0x03FF);
                let count = match code >> 16 & 0xFF {
                    0 => 256,
                    n => n as u16,
                };
                let (cl, wl) = (*self.cycle as u8, (*self.cycle >> 8) as u8);
                let (masked, unsigned) = (op & 0x10 != 0, imm & 0x4000 != 0);
                *self.num = u32::from(count);
                *self.unpack = UnpackState::start(fmt, masked, unsigned, addr, count, cl, wl);
                *self.phase = CmdPhase::Unpack;
            }
            _ => return false,
        }
        *self.code = code;
        p.advance(1 + values, 1 + values, |t| t);
        true
    }

    /// Goes on with an `UNPACK`. Returns whether it is done, which takes a cycle or more.
    fn stream_unpack(
        &mut self,
        src: &Source,
        p: &mut Progress,
        cycles: usize,
        memory: &mut [[u8; 16]; VU1_QWORDS],
    ) -> bool {
        let Some(fmt) = UnpackFormat::from_low_nibble(self.unpack.fmt_nibble) else {
            return false;
        };
        let Some(merge) = self.stream_merge() else { return false };
        if self.unpack.remaining_outputs == 0 {
            // Only a savestate has this. [`Vif::catch_up_direct_streaming`] ends it.
            return false;
        }
        // The rest of a vector or of a word.
        while self.unpack.buf_len > 0 || self.unpack.word_rem > 0 {
            let words = usize::from(self.unpack.word_rem == 0);
            if p.time >= cycles || p.word + words > src.end {
                return false;
            }
            let word = Some(src.word(p.word));
            let step = self.unpack.step(|| word, 0, *self.mask, self.row, *self.col);
            p.advance(words, 1, |_| 0);
            if let UnpackStep::Emit { qword_addr, value, lane_mask, done } = step {
                let to = &mut memory[usize::from(qword_addr) % VU1_QWORDS];
                for (lane, v) in value.iter().enumerate().filter(|(i, _)| lane_mask >> i & 1 != 0) {
                    to[lane * 4..lane * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
                *self.num = u32::from(self.unpack.remaining_outputs);
                if done {
                    *self.phase = CmdPhase::Idle;
                    return true;
                }
            }
        }

        let unit = Unit::of(fmt);
        let u = &mut *self.unpack;
        let left = usize::from(u.remaining_outputs);
        let (have, time) = (src.end.saturating_sub(p.word), cycles - p.time);
        let units = unit.div_vectors(left).min(unit.div_words(have)).min(unit.div_cycles(time));
        let mut tail = left - units * unit.vectors;
        let (mut tail_words, mut tail_cycles) =
            if tail < unit.vectors { unit.tail(tail) } else { (usize::MAX, usize::MAX) };
        if tail_words > have - units * unit.words || tail_cycles > time - units * unit.cycles {
            (tail, tail_words, tail_cycles) = (0, 0, 0);
        }
        let vectors = units * unit.vectors + tail;
        if vectors == 0 {
            return false;
        }

        let (cl, wl) = (usize::from(u.cl), usize::from(u.wl));
        let mut to = Target {
            memory,
            merge: merge.unwrap_or(Merge { data: [!0; 4], fixed: [0; 4], keep: [0; 4] }),
            addr: usize::from(u.addr_qwords),
            cycle: usize::from(u.cycle_idx),
            stride: match wl {
                _ if wl == cl => 1,
                1 => cl,
                _ => 0,
            },
            wl,
            skip: cl - wl,
        };
        let n = (units, tail);
        match (merge.is_some(), u.unsigned) {
            (false, false) => to.unpack::<false, false>(fmt, src, p.word, n),
            (false, true) => to.unpack::<false, true>(fmt, src, p.word, n),
            (true, false) => to.unpack::<true, false>(fmt, src, p.word, n),
            (true, true) => to.unpack::<true, true>(fmt, src, p.word, n),
        }
        u.cycle_idx = if wl == cl { (to.cycle + vectors) % wl } else { to.cycle } as u8;
        u.addr_qwords = (to.addr % VU1_QWORDS) as u16;
        let words = units * unit.words + tail_words;
        u.remaining_outputs -= vectors as u16;
        u.remaining_words = u.remaining_words.saturating_sub(words as u16);
        *self.num = u32::from(u.remaining_outputs);
        p.advance(words, units * unit.cycles + tail_cycles, |t| unit.read(t));
        if vectors < left {
            return false;
        }
        *self.phase = CmdPhase::Idle;
        true
    }

    /// How the vectors of the current `UNPACK` are written, if each one is written the
    /// same way: `Some(None)` is without a mask.
    fn stream_merge(&self) -> Option<Option<Merge>> {
        let u = &*self.unpack;
        if *self.mode & 3 != 0 || u.wl == 0 || u.wl > u.cl {
            return None;
        }
        if !u.masked {
            return Some(None);
        }
        let mask = *self.mask as u8;
        let mut m = Merge { data: [0; 4], fixed: [0; 4], keep: [0; 4] };
        for lane in 0..4 {
            match mask >> (lane * 2) & 3 {
                0 => m.data[lane] = !0,
                1 => m.fixed[lane] = self.row[lane],
                2 if u.wl == 1 || *self.col == [self.col[0]; 4] => {
                    m.fixed[lane] = self.col[0];
                }
                2 => return None,
                _ => m.keep[lane] = !0,
            }
        }
        (u.wl == 1 || *self.mask == u32::from_le_bytes([mask; 4])).then_some(Some(m))
    }
}

impl Vif {
    /// Whether [`Self::run_stream`] can do anything in this state.
    #[inline]
    #[must_use]
    pub fn can_stream(&self) -> bool {
        matches!(self.phase, CmdPhase::Idle | CmdPhase::Unpack)
            && self.unit == VifUnit::Vif1
            && self.actions_len == 0
            && !self.pending_irq_bit
            && !self.stall_next_on_int
            && !self.stop_after_cmd
            && (self.stat & stat::STALL_MASK) == 0
            && !self.is_reverse_fdr()
    }

    /// Runs commands for up to `cycles`. Returns how many quadwords of `more` have gone
    /// into the FIFO, and the time of the first refill that is not before
    /// [`Self::at`]. It stops before a command that does more than set registers and VU
    /// memory, and before one that goes on longer, unless that is an `UNPACK`.
    ///
    /// The result is that of [`Self::catch_up_direct_streaming`] with a
    /// [`Self::push_bytes_fast`] after each [`refill_cycles`]. `more` is what those can
    /// take: nothing if the FIFO is not full now, and no further data may come before
    /// `cycles` or before the FIFO is empty. [`Self::can_stream`] has to allow it.
    pub fn run_stream(
        &mut self,
        more: &[u8],
        cycles: Cycle,
        memory: &mut [[u8; 16]; VU1_QWORDS],
    ) -> (usize, Cycle) {
        debug_assert!(self.can_stream());
        debug_assert!(more.is_empty() || usize::from(self.fifo_len) == VIF1_FIFO_QWORDS);
        let cycles = cycles as usize;
        let head = usize::from(self.fifo_head);
        let more = more.as_chunks::<4>().0;
        let start = 4 - usize::from(self.cur_qw_rem);
        let len = 1 + usize::from(self.fifo_len);
        let mut p = Progress {
            word: start,
            time: 0,
            refill: refill_cycles(self.fifo_len) as usize,
            filled: 0,
            ready: more.len() / 4,
            len,
        };
        let next_cur_qw = {
            let src = Source {
                current: self.cur_qw,
                fifo: &self.fifo,
                head,
                len: len * 4,
                more,
                // What reads the last quadword leaves the FIFO empty, and more can come then.
                end: (len + p.ready - 1) * 4,
            };
            let mut regs = StreamRegs {
                stat: &mut self.stat,
                mark: &mut self.mark,
                cycle: &mut self.cycle,
                mode: &mut self.mode,
                num: &mut self.num,
                mask: &mut self.mask,
                code: &mut self.code,
                itops: &mut self.itops,
                base: &mut self.base,
                ofst: &mut self.ofst,
                tops: &mut self.tops,
                row: &mut self.row,
                col: &mut self.col,
                phase: &mut self.phase,
                sub_index: &mut self.sub_index,
                unpack: &mut self.unpack,
                signals: self.signals,
            };

            let mut before = None;
            while p.time < cycles {
                debug_assert!(before < Some(p.time), "a turn that takes no time never ends");
                before = Some(p.time);
                if *regs.phase == CmdPhase::Unpack {
                    if !regs.stream_unpack(&src, &mut p, cycles, memory) {
                        break;
                    }
                    continue;
                }
                if p.word >= src.end || !regs.stream_command(&src, &mut p, cycles) {
                    break;
                }
            }

            let read = p.word.div_ceil(4);
            (read > 1).then(|| src.quadword(read - 1))
        };

        // What the refills took and nothing has read yet.
        let read = p.word.div_ceil(4);
        let quads = more.as_chunks::<4>().0;
        for i in read.saturating_sub(len)..p.filled {
            self.fifo[(head + len - 1 + i) % VIF1_FIFO_QWORDS] = quads[i].map(u32::from_le_bytes);
        }
        if let Some(cur_qw) = next_cur_qw {
            self.fifo_head = ((head + read - 1) % VIF1_FIFO_QWORDS) as u8;
            self.fifo_len = (len + p.filled - read) as u8;
            self.cur_qw = cur_qw;
        }
        self.cur_qw_rem = (read.max(1) * 4 - p.word) as u8;
        let from = self.at;
        self.at += p.time as Cycle;
        (p.filled, from + p.refill as Cycle)
    }
}
