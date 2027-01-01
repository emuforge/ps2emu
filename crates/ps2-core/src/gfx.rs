//! VIF1, VU1, the GIF and the GS front end as one part with its own simulated
//! clock, which a worker thread runs while the EE goes on.
//!
//! The EE thread sends [`Batch`]es: what the DMAC read from memory, and register
//! writes, each with its simulated time. [`Pipe`] works through them up to the
//! batch's end and answers with a [`Reply`]. The EE takes the answer to a batch
//! a fixed number of epochs later, so nothing it sees depends on how the host
//! schedules the two threads (`docs/architecture.md`).

use std::collections::VecDeque;
use std::fmt;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::thread::JoinHandle;

use forge_state::StateIo;
use ps2_types::Cycle;
use ps2_types::dma::{Direction, DmaPeer, Qword};
use ps2_types::gif::{GifPath, GsInput, VertexLayout};
use ps2_types::map::{self, IoBlock, Region};
use ps2_types::sched::{NEVER, Timed};

use super::{
    catch_up_vif_to, catch_up_vif_to_presynced, catch_up_vu1_streaming,
    catch_up_vu1_streaming_until_vif_ready, device_read_bytes, device_write_bytes, drain_gif_to_gs,
    pump_gs_to_vif1, refresh_single_vif_signals,
};

/// EE cycles between two batches while there is work.
const EPOCH: Cycle = 8192;
/// How many batches the worker may be behind what the EE asks about, or can be
/// interrupted by (`VIF1` or GS `SIGNAL`).
const LAG: usize = 4;
/// How many batches the worker may be behind when only GS `FINISH` is unmasked
/// (`SIGNAL` and `VIF1` are masked). `FINISH` is a coarse end-of-list marker
/// (~5.3% of an NTSC frame at 32 epochs), and `CSR` reads still settle/join
/// immediately on polling.
const FINISH_LAG: usize = 32;
/// How many it may be behind while the EE neither asks nor can be interrupted.
const FAR_LAG: usize = 64;
/// Maximum number of warm staging buffers kept in `Queue::free` and `Link::spare`
/// (small enough to stay hot in L2 cache on constrained CPUs).
const MAX_SPARE: usize = 4;

/// How many batches the EE keeps back while the worker sleeps, so that one wake-up
/// serves them all. Only the host's time depends on it. It is less than [`LAG`], so
/// that the worker has begun before the EE needs the first answer.
const HOLD: usize = 1;
/// Quadwords that may wait in front of VIF1, and of PATH3, before the DMAC stalls.
const CREDIT: u64 = 65536;
/// How many quadwords of a transfer to the EE one answer brings.
const AHEAD: usize = 4096;
/// Two reads of `CSR` within so many cycles wait for something in it.
const POLL: Cycle = 4096;
/// The longest run of quadwords merged into one item.
const MERGE: u32 = 512;
/// How far VU1 may be behind VIF1 while neither waits for the other.
const VU_SLICE: Cycle = 2048;
/// A status poll joins when the last join is this old: the EE only waits then, so
/// letting it run ahead gains nothing and makes the wait longer.
const POLL_JOIN: Cycle = 2048;

/// A status read so long after the last one is a question of its own, not a wait.
const POLL_GAP: Cycle = 128;

const VIF_STAT_BUSY: u32 = 0x0100_0007;
const GIF_STAT_BUSY: u32 = 0x0100_0C00;
const VIF_FDR: u32 = 1 << 23;

/// How tightly the graphics link must stay behind the EE for interrupts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WatchMode {
    /// `VIF1` or GS `SIGNAL` can interrupt the EE: stay within [`LAG`].
    Tight,
    /// Only GS `FINISH` can interrupt the EE: allow [`FINISH_LAG`] epochs of
    /// overlap while `CSR` reads still settle/join immediately.
    FinishOnly,
    /// Neither `VIF1` nor GS `SIGNAL`/`FINISH` can interrupt the EE: [`FAR_LAG`].
    None,
}

/// How VIF1, VU1 and the GIF are run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GfxMode {
    /// On a worker thread.
    #[default]
    Threaded,
    /// The same work at the same simulated times on the caller's thread. A
    /// developer check: every result equals [`GfxMode::Threaded`]'s.
    Inline,
    /// In lockstep with the DMAC. A developer check.
    Lockstep,
}

/// Counts since power-on, for measurements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GfxStats {
    /// Batches sent.
    pub batches: u64,
    /// Times the EE had to have the worker's state at its own time.
    pub joins: u64,
    /// Times an answer was not there yet when the EE needed it.
    pub waits: u64,
    /// Status polls answered without a join.
    pub polls: u64,
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Data(u32),
    Tag(u64),
    End,
}

/// One piece of a DMA stream.
#[derive(Clone, Copy, Debug)]
struct Item {
    at: Cycle,
    /// How much of the other queue has to be taken first.
    after: u64,
    kind: Kind,
}

/// A DMA stream on its way to VIF1 or PATH3.
#[derive(Clone, Debug, Default)]
struct Queue {
    items: VecDeque<Item>,
    /// The data of the batches they came in. An item is never in two of them.
    blocks: VecDeque<Vec<u8>>,
    /// How much of the first block is taken. There is always some left.
    head: usize,
    taken: u64,
    /// Empty blocks for later batches.
    free: Vec<Vec<u8>>,
}

impl Queue {
    fn append(&mut self, half: &mut Half) {
        if !half.items.is_empty() {
            self.items.reserve(half.items.len());
            self.items.extend(half.items.drain(..));
        }
        if !half.data.is_empty() {
            self.blocks.push_back(std::mem::take(&mut half.data));
        }
    }

    /// What is left of the first block.
    fn bytes(&self) -> &[u8] {
        self.blocks.front().map_or(&[], |b| &b[self.head..])
    }

    fn skip(&mut self, bytes: usize) {
        self.head += bytes;
        if self.blocks.front().is_some_and(|b| b.len() == self.head) {
            self.head = 0;
            if let Some(mut b) = self.blocks.pop_front()
                && self.free.len() < MAX_SPARE
            {
                b.clear();
                self.free.push(b);
            }
        }
    }

    /// Counts `n` quadwords of the first item as taken.
    fn take(&mut self, n: usize) {
        self.skip(n * 16);
        self.taken += n as u64;
        if let Some(Item { kind: Kind::Data(left), .. }) = self.items.front_mut() {
            *left -= n as u32;
            if *left == 0 {
                self.items.pop_front();
            }
        }
    }

    /// Drops what has arrived by `now`. A batch can hold later items already.
    fn clear(&mut self, now: Cycle) {
        while let Some(&it) = self.items.front()
            && it.at <= now
        {
            self.items.pop_front();
            match it.kind {
                Kind::Data(n) => {
                    self.taken += u64::from(n);
                    self.skip(n as usize * 16);
                }
                Kind::Tag(_) => self.taken += 1,
                Kind::End => {}
            }
        }
    }
}

/// One stream's part of a batch.
#[derive(Debug, Default)]
struct Half {
    items: Vec<Item>,
    data: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Write {
        phys: u32,
        bytes: [u8; 16],
        len: u8,
    },
    Fbrst(u8),
    Start(u16),
    /// The EE took this from [`Ahead`]: `before` quadwords, and `last` in its last step.
    Taken {
        before: usize,
        last: usize,
    },
}

/// The next quadwords on their way from the GS to the EE. Only something that is sent can
/// change them, so the EE's end hands them out itself and tells the worker what it took.
#[derive(Debug, Default)]
struct Ahead {
    data: Vec<Qword>,
    at: usize,
    /// Whether nothing comes after them.
    all: bool,
}

impl Ahead {
    fn has(&self, n: usize) -> bool {
        self.all || self.data.len() - self.at >= n
    }
}

#[derive(Clone, Copy, Debug)]
enum Ask {
    Read { phys: u32, len: u8 },
    VuRunning,
    ReverseReady,
    Reverse(usize),
}

#[derive(Debug, Default)]
struct Batch {
    vif: Half,
    gif: Half,
    ops: Vec<(Cycle, Op)>,
    /// Recycled empty GS event buffer returned from previous replies.
    events: Vec<(u8, u64)>,
    to: Cycle,
    ask: Option<Ask>,
    home: bool,
    vu_data_spare: Option<Vec<u8>>,
}

/// What the EE learns from one batch.
#[derive(Debug, Default)]
struct Reply {
    spare: Batch,
    vif_taken: u64,
    gif_taken: u64,
    vif_stat: u32,
    gif_stat: u32,
    /// Writes to SIGNAL, FINISH and LABEL, in order.
    events: Vec<(u8, u64)>,
    vif_irqs: u32,
    vu_irqs: u32,
    vu_running: bool,
    vif_busy: bool,
    busy: bool,
    value: [u8; 16],
    qwords: Vec<Qword>,
    ahead: Option<Ahead>,
    vu_data_snap: Option<Vec<u8>>,
    home: Option<Box<Pipe>>,
}

/// The GS, with a list of the writes that the EE can see.
#[derive(Debug, Default)]
struct Tap {
    gs: ps2_gs::Gs,
    events: Vec<(u8, u64)>,
}

impl GsInput for Tap {
    #[inline]
    fn write_reg(&mut self, reg: u8, value: u64, now: Cycle) {
        // SIGNAL, FINISH and LABEL.
        if matches!(reg, 0x60..=0x62) {
            self.events.push((reg, value));
        }
        self.gs.write_reg(reg, value, now);
    }

    #[inline]
    fn write_image(&mut self, value: u64, now: Cycle) {
        self.gs.write_image(value, now);
    }

    #[inline]
    fn write_image_qwords(&mut self, qwords: &[u128], now: Cycle) {
        self.gs.write_image_qwords(qwords, now);
    }

    #[inline]
    fn write_image_bytes(&mut self, bytes: &[u8], now: Cycle) {
        self.gs.write_image_bytes(bytes, now);
    }

    #[inline]
    fn kick_vertices(&mut self, layout: VertexLayout, vertices: &[u8], q: u32, now: Cycle) {
        self.gs.kick_vertices(layout, vertices, q, now);
    }

    #[inline]
    fn read_image(&mut self, now: Cycle) -> Option<u64> {
        self.gs.read_image(now)
    }
}

/// The parts that run together, and the DMA streams in front of them.
#[derive(Debug, Default)]
pub(crate) struct Pipe {
    vu: ps2_vu::Vu,
    vif: ps2_vif::Vif,
    gif: ps2_gif::Gif,
    gs: Tap,
    jit: Option<Box<ps2_vu_jit::VuJit>>,
    vif_in: Queue,
    gif_in: Queue,
    at: Cycle,
}

impl Pipe {
    fn vu_busy(&self) -> bool {
        self.vu.running || self.vu.xgkick.active || self.vu.xgkick.out_len > 0
    }

    fn sync_vu_signals(&mut self) {
        self.vu.signals = ps2_vu::VuSignals {
            gif_path1_ready: !self.gif.is_paused()
                && !self.gif.dir_gs_to_ee
                && matches!(self.gif.arbiter.active(), None | Some(GifPath::Path1)),
            vif_itop: self.vif.itop as u16,
            vif_top: self.vif.top as u16,
        };
    }

    fn vu_to(&mut self, to: Cycle) {
        if self.vu_busy() && self.vu.at < to {
            self.sync_vu_signals();
            catch_up_vu1_streaming(
                &mut self.vu,
                self.jit.as_deref_mut(),
                &mut self.gif,
                &mut self.gs,
                to,
            );
        }
    }

    /// Whether [`Self::feed_gif`] has something for PATH3. VU1 has to be at `cur` then, as an
    /// `XGKICK` before it takes the GIF first.
    fn path3_waits(&self, cur: Cycle) -> bool {
        self.gif.fifo_len > 0
            || self.gif_in.items.front().is_some_and(|it| {
                it.at <= cur
                    && (self.vif_in.taken >= it.after
                        || self.gif.arbiter.active() == Some(GifPath::Path3))
            })
    }

    /// Gives PATH3 what has arrived by `cur`. Returns whether it took any.
    fn feed_gif(&mut self, cur: Cycle) -> bool {
        let mut any = false;
        if self.gif.fifo_len > 0 && !self.gif.dir_gs_to_ee {
            any = self.gif.drain_path3(&mut self.gs, cur) > 0;
        }
        while let Some(&it) = self.gif_in.items.front() {
            let mid_packet = self.gif.arbiter.active() == Some(GifPath::Path3);
            if it.at > cur || (self.vif_in.taken < it.after && !mid_packet) {
                break;
            }
            match it.kind {
                Kind::Tag(_) => {
                    self.gif_in.items.pop_front();
                    self.gif_in.taken += 1;
                }
                Kind::End => {
                    self.gif.end(cur);
                    self.gif_in.items.pop_front();
                }
                Kind::Data(n) => {
                    let bytes = &self.gif_in.bytes()[..n as usize * 16];
                    let mut took = self.gif.transfer_bytes_path3_direct(bytes, &mut self.gs, cur);
                    if took == 0 && !self.gif.dir_gs_to_ee {
                        for qw in bytes.as_chunks::<16>().0 {
                            if !self.gif.push_path3_fifo(u128::from_le_bytes(*qw)) {
                                break;
                            }
                            took += 1;
                        }
                        if took > 0 {
                            drain_gif_to_gs(&mut self.gif, &mut self.gs, cur);
                        }
                    }
                    if took == 0 {
                        break;
                    }
                    self.gif_in.take(took);
                }
            }
            any = true;
        }
        any
    }

    /// Fills VIF1's FIFO with what has arrived by `cur`. Returns whether it took any.
    fn feed_vif(&mut self, cur: Cycle, force: bool) -> bool {
        let mut any = false;
        while let Some(&it) = self.vif_in.items.front() {
            if it.at > cur {
                break;
            }
            if self.gif_in.taken < it.after && !self.gif.arbiter.path3_masked && !force {
                break;
            }
            match it.kind {
                Kind::End => {
                    self.vif.end(cur);
                    self.vif_in.items.pop_front();
                }
                Kind::Tag(upper) => {
                    if !self.vif.can_accept_tag_upper() || !self.vif.transfer_tag_upper_fast(upper)
                    {
                        break;
                    }
                    self.vif_in.items.pop_front();
                    self.vif_in.taken += 1;
                }
                Kind::Data(n) => {
                    if self.vif.is_reverse_fdr() {
                        break;
                    }
                    let took = self.vif.push_bytes_fast(&self.vif_in.bytes()[..n as usize * 16]);
                    if took == 0 {
                        break;
                    }
                    self.vif_in.take(took);
                    any = true;
                    if took < n as usize {
                        break;
                    }
                }
            }
            any = true;
        }
        any
    }

    #[inline]
    fn vu_slice(&self) -> Cycle {
        if self.jit.as_deref().is_some_and(ps2_vu_jit::VuJit::fast_math) {
            Cycle::MAX / 4
        } else {
            VU_SLICE
        }
    }

    /// Runs VIF1 commands straight from the DMA data over one or more of
    /// [`Self::run_to`]'s steps, and returns the end of the last one. The steps after
    /// the first are those that could only refill the FIFO.
    fn stream(&mut self, cur: Cycle, to: Cycle) -> Cycle {
        let one = (cur + ps2_vif::refill_cycles(self.vif.fifo_len)).min(to);
        if self.vif.at != cur || !self.vif.can_stream() {
            return one;
        }
        let vu_slice = self.vu_slice();
        let Ok(memory) = self.vu.data.as_chunks_mut::<16>().0.try_into() else {
            return one;
        };

        // The time from which a step could do something else.
        let mut until = if self.gif.fifo_len == 0 { to } else { one };
        if self.vu.running || self.vu.xgkick.active || self.vu.xgkick.out_len > 0 {
            until = until.min(self.vu.at.saturating_add(vu_slice));
        }
        if let Some(it) = self.gif_in.items.front() {
            // VIF1 takes a quadword in four cycles at most.
            let free = cur + it.after.saturating_sub(self.vif_in.taken) * 4;
            let mid_packet = self.gif.arbiter.active() == Some(GifPath::Path3);
            until = until.min(if mid_packet { it.at } else { it.at.max(free) });
        }

        // What the refills can take has to have arrived by then.
        let mut have = 0;
        let whole = self.vif_in.bytes().len() as u64 / 16;
        let full = usize::from(self.vif.fifo_len) == ps2_vif::VIF1_FIFO_QWORDS;
        for it in &self.vif_in.items {
            match it.kind {
                // It waits until the FIFO is empty.
                Kind::Tag(_) => break,
                _ if !full => {
                    until = until.min(it.at);
                    break;
                }
                Kind::Data(n) if have < whole => {
                    if self.gif_in.taken < it.after && !self.gif.arbiter.path3_masked {
                        break;
                    }
                    if it.at > cur + (have / 8 + 1) * 32 {
                        until = until.min(it.at);
                        break;
                    }
                    have += u64::from(n);
                    if cur + have * 4 > until + 64 {
                        break;
                    }
                }
                // The refill that takes the last of `have` goes on with this item.
                Kind::Data(_) | Kind::End => {
                    until = until.min(cur + (have.saturating_sub(1) / 8 + 1) * 32);
                    break;
                }
            }
        }
        let until = until.max(one);
        let more = &self.vif_in.bytes()[..have as usize * 16];
        let (mut left, step) = self.vif.run_stream(more, until - cur, memory);
        while left > 0
            && let Some(&Item { kind: Kind::Data(n), .. }) = self.vif_in.items.front()
        {
            let n = left.min(n as usize);
            self.vif_in.take(n);
            left -= n;
        }
        step.min(to)
    }

    /// The next time after `cur` at which something arrives, or `to`.
    fn next_arrival(&self, cur: Cycle, to: Cycle) -> Cycle {
        let mut next = to;
        for q in [&self.vif_in, &self.gif_in] {
            if let Some(it) = q.items.front()
                && it.at > cur
            {
                next = next.min(it.at);
            }
        }
        next
    }

    /// Streams active VIF1 `DIRECT`/`DIRECTHL` quadwords straight from `vif_in`
    /// into GIF PATH2 without copying 16 quadwords at a time through `vif.fifo`.
    fn stream_direct(&mut self, mut cur: Cycle, to: Cycle) -> Cycle {
        if self.vif.at != cur || !self.vif.can_stream_direct() {
            return cur;
        }
        if self.gif.is_paused()
            || self.gif.dir_gs_to_ee
            || (self.vif.is_direct_hl() && self.gif.path3_in_image_mode())
        {
            return cur;
        }
        if self.vu.at < cur && self.gif.arbiter.active() != Some(GifPath::Path2) {
            self.vu_to(cur);
        }
        let mut until = if self.gif.fifo_len == 0 { to } else { cur };
        if self.vu_busy() {
            until = until.min(self.vu.at.saturating_add(self.vu_slice()));
        }
        if let Some(it) = self.gif_in.items.front() {
            let mid_packet = self.gif.arbiter.active() == Some(GifPath::Path3);
            if mid_packet {
                until = until.min(it.at);
            } else if it.at <= cur && self.vif_in.taken >= it.after {
                return cur;
            } else if it.at > cur {
                until = until.min(it.at);
            }
        }
        if until <= cur {
            return cur;
        }
        let mut any = false;
        while cur < until && self.vif.remaining_units > 0 {
            let Some(&it) = self.vif_in.items.front() else { break };
            let Kind::Data(n) = it.kind else { break };
            if it.at > cur || (self.gif_in.taken < it.after && !self.gif.arbiter.path3_masked) {
                break;
            }
            let avail_qw = self.vif_in.bytes().len() >> 4;
            let take = (n as usize)
                .min(avail_qw)
                .min(self.vif.remaining_units as usize)
                .min((until - cur) as usize);
            if take == 0 {
                break;
            }
            let accepted =
                self.gif.feed_path2_bytes(&self.vif_in.bytes()[..take * 16], &mut self.gs, cur);
            if accepted == 0 {
                break;
            }
            self.vif_in.take(accepted);
            self.vif.advance_direct_stream(accepted as u32);
            cur += accepted as Cycle;
            any = true;
            if accepted < take {
                break;
            }
        }
        if any {
            self.gif.finish_burst();
            if self.vu.at.saturating_add(self.vu_slice()) <= cur {
                self.vu_to(cur);
            }
        }
        cur
    }

    /// Runs everything to `to`. All that arrives before `to` has to be queued.
    fn run_to(&mut self, to: Cycle) {
        let mut cur = self.at;
        let mut force = false;
        while cur < to {
            if self.path3_waits(cur) {
                self.vu_to(cur);
            }
            let mut fed = self.feed_gif(cur);
            let direct_end = self.stream_direct(cur, to);
            if direct_end > cur {
                cur = direct_end;
                continue;
            }
            fed |= self.feed_vif(cur, force);
            force = false;
            refresh_single_vif_signals(&mut self.vif, &self.vu, &self.gif);
            if self.vif.can_step() {
                let step = self.stream(cur, to);
                if self.vif.at < step {
                    // The same for PATH2 as in `path3_waits`.
                    if self.vu.at < self.vif.at
                        && self.vif.direct_is_next()
                        && self.gif.arbiter.active() != Some(GifPath::Path2)
                    {
                        self.vu_to(self.vif.at);
                        refresh_single_vif_signals(&mut self.vif, &self.vu, &self.gif);
                    }
                    catch_up_vif_to_presynced(
                        &mut self.vif,
                        &mut self.vu,
                        &mut self.gif,
                        &mut self.gs,
                        step,
                    );
                }
                cur = step;
                if self.vu.at.saturating_add(self.vu_slice()) <= cur {
                    self.vu_to(cur);
                }
                continue;
            }
            if self.vu_busy() {
                let limit = self.next_arrival(cur, to);
                let was_running = self.vu.running;
                if self.vu.at < limit {
                    self.sync_vu_signals();
                    catch_up_vu1_streaming_until_vif_ready(
                        &mut self.vu,
                        self.jit.as_deref_mut(),
                        &mut self.gif,
                        &mut self.gs,
                        limit,
                        !was_running,
                    );
                }
                let changed = was_running != self.vu.running || !self.vu_busy();
                let reached = self.vu.at.clamp(cur, limit);
                cur = if reached == cur && !changed && !fed { limit } else { reached };
                catch_up_vif_to(&mut self.vif, &mut self.vu, &mut self.gif, &mut self.gs, cur);
                continue;
            }
            if fed {
                continue;
            }
            // Nothing runs: only an item held back for the other queue, or the
            // next arrival, can change that.
            if self.vif_in.items.front().is_some_and(|i| i.at <= cur && i.after > self.gif_in.taken)
                && self.feed_vif(cur, true)
            {
                continue;
            }
            cur = self.next_arrival(cur, to);
        }
        self.vu_to(to);
        catch_up_vif_to(&mut self.vif, &mut self.vu, &mut self.gif, &mut self.gs, to);
        self.gif.catch_up(to);
        self.at = self.at.max(to);
    }

    fn read<const N: usize>(&mut self, region: Region, offset: u32, now: Cycle) -> [u8; N] {
        match region {
            Region::Vu1Code => device_read_bytes::<N, _>(&mut self.vu.code_bus(), offset, now).0,
            Region::Vu1Data => device_read_bytes::<N, _>(&mut self.vu.data_bus(), offset, now).0,
            _ => match map::decode_io(offset) {
                Some((IoBlock::Vif1, off)) => {
                    pump_gs_to_vif1(&mut self.vif, &mut self.gif, &mut self.gs, now);
                    device_read_bytes::<N, _>(&mut self.vif, off, now).0
                }
                Some((IoBlock::Vif1Fifo, off)) => {
                    pump_gs_to_vif1(&mut self.vif, &mut self.gif, &mut self.gs, now);
                    device_read_bytes::<N, _>(&mut self.vif.fifo_device(), off, now).0
                }
                Some((IoBlock::Gif, off)) => device_read_bytes::<N, _>(&mut self.gif, off, now).0,
                Some((IoBlock::GifFifo, _)) => {
                    let mut qw = [0u128; 1];
                    if self.gif.dir_gs_to_ee {
                        let _ = self.gif.pump_gs_to_ee(&mut self.gs, now);
                        let _ = self.gif.transfer_qwords(Direction::FromPeer, &mut qw, now);
                    }
                    let mut out = [0u8; N];
                    out.copy_from_slice(&qw[0].to_le_bytes()[..N]);
                    out
                }
                _ => [0; N],
            },
        }
    }

    fn write<const N: usize>(&mut self, phys: u32, bytes: &[u8; 16], now: Cycle) {
        let mut v = [0u8; N];
        v.copy_from_slice(&bytes[..N]);
        let Some((region, offset)) = map::decode(phys) else { return };
        match region {
            Region::Vu1Code => {
                let _ = device_write_bytes::<N, _>(&mut self.vu.code_bus(), offset, v, now);
            }
            Region::Vu1Data => {
                let _ = device_write_bytes::<N, _>(&mut self.vu.data_bus(), offset, v, now);
            }
            Region::GsPrivileged => {
                let _ = device_write_bytes::<N, _>(&mut self.gs.gs, offset, v, now);
                let to_ee = (self.gs.gs.privileged_reg(ps2_gs::Privileged::Busdir) & 1) != 0;
                self.gif.set_direction_gs_to_ee(to_ee);
            }
            _ => match map::decode_io(offset) {
                Some((IoBlock::Vif1, off)) => {
                    // FBRST.RST also drops what waits for the FIFO.
                    if off == 0x10 && (v[0] & 1) != 0 {
                        self.vif_in.clear(now);
                    }
                    let _ = device_write_bytes::<N, _>(&mut self.vif, off, v, now);
                }
                Some((IoBlock::Gif, off)) => {
                    if off == 0 && (v[0] & 1) != 0 {
                        self.gif_in.clear(now);
                    }
                    let _ = device_write_bytes::<N, _>(&mut self.gif, off, v, now);
                }
                _ => {}
            },
        }
    }

    fn pump_back(&mut self, now: Cycle) {
        pump_gs_to_vif1(&mut self.vif, &mut self.gif, &mut self.gs, now);
    }

    /// Takes up to `n` quadwords of a transfer to the EE out of VIF1's FIFO.
    fn take_back(&mut self, n: usize, now: Cycle, mut each: impl FnMut(&[Qword])) {
        let mut left = n;
        while left > 0 {
            self.pump_back(now);
            let mut part = [0; ps2_vif::VIF1_FIFO_QWORDS];
            let most = left.min(part.len());
            let moved = self.vif.transfer_qwords(Direction::FromPeer, &mut part[..most], now);
            if moved == 0 {
                break;
            }
            each(&part[..moved]);
            left -= moved;
        }
    }

    /// What comes next from the GS, unless something here can still change it.
    fn look_ahead(&self) -> Option<Ahead> {
        let still = self.vif.is_reverse_fdr()
            && self.vif.actions_len == 0
            && !self.vu_busy()
            && self.vif_in.items.is_empty()
            && self.gif_in.items.is_empty();
        if !still {
            return None;
        }
        let words = |i| self.vif.fifo[(usize::from(self.vif.fifo_head) + i) % self.vif.fifo.len()];
        let mut data: Vec<Qword> = (0..usize::from(self.vif.fifo_len))
            .map(|i| words(i).iter().rev().fold(0, |q, &w| q << 32 | Qword::from(w)))
            .collect();
        let mut all = true;
        if self.gif.dir_gs_to_ee && !self.gif.is_paused() {
            data.extend(self.gif.path3_fifo());
            all = self.gs.gs.peek_image(&mut data, AHEAD);
        }
        Some(Ahead { data, at: 0, all })
    }

    fn apply(&mut self, op: Op, now: Cycle) {
        if let Op::Taken { before, last } = op {
            self.take_back(before, now, |_| ());
            self.pump_back(now);
            self.take_back(last, now, |_| ());
            return;
        }
        refresh_single_vif_signals(&mut self.vif, &self.vu, &self.gif);
        match op {
            Op::Write { phys, bytes, len } => match len {
                1 => self.write::<1>(phys, &bytes, now),
                2 => self.write::<2>(phys, &bytes, now),
                4 => self.write::<4>(phys, &bytes, now),
                8 => self.write::<8>(phys, &bytes, now),
                _ => self.write::<16>(phys, &bytes, now),
            },
            Op::Fbrst(bits) => self.vu.apply_fbrst(bits),
            Op::Start(addr) => self.vu.start_micro(addr),
            Op::Taken { .. } => {}
        }
        refresh_single_vif_signals(&mut self.vif, &self.vu, &self.gif);
    }

    /// Works through one batch.
    fn run(&mut self, mut batch: Batch) -> Reply {
        let mut r = Reply::default();
        batch.home = false;
        if self.gs.events.capacity() == 0 && batch.events.capacity() > 0 {
            std::mem::swap(&mut self.gs.events, &mut batch.events);
        }
        self.vif_in.append(&mut batch.vif);
        self.gif_in.append(&mut batch.gif);
        for (at, op) in batch.ops.drain(..) {
            self.run_to(at);
            self.apply(op, at);
        }
        let to = batch.to;
        self.run_to(to);
        match batch.ask.take() {
            Some(Ask::Read { phys, len }) => {
                if let Some((region, off)) = map::decode(phys) {
                    r.value = match len {
                        1 => widen(self.read::<1>(region, off, to)),
                        2 => widen(self.read::<2>(region, off, to)),
                        4 => widen(self.read::<4>(region, off, to)),
                        8 => widen(self.read::<8>(region, off, to)),
                        _ => self.read::<16>(region, off, to),
                    };
                    if region == Region::Vu1Data
                        && !self.vu_busy()
                        && !self.vif.can_step()
                        && self.vif_in.items.is_empty()
                    {
                        let mut snap = batch.vu_data_spare.take().unwrap_or_default();
                        snap.clear();
                        snap.extend_from_slice(&self.vu.data);
                        r.vu_data_snap = Some(snap);
                    }
                }
            }
            Some(Ask::VuRunning) => {}
            Some(Ask::ReverseReady) => {
                self.pump_back(to);
                r.value[0] = u8::from(self.vif.dreq(to));
                r.ahead = self.look_ahead();
            }
            Some(Ask::Reverse(n)) => {
                self.take_back(n, to, |part| r.qwords.extend_from_slice(part));
            }
            None => {}
        }
        r.events = std::mem::take(&mut self.gs.events);
        r.vif_irqs = self.vif.take_irq_lines().take();
        r.vu_irqs = self.vu.take_irq_lines().take();
        r.vif_taken = self.vif_in.taken;
        r.gif_taken = self.gif_in.taken;
        r.vu_running = self.vu.running;
        r.vif_busy = self.vu_busy() || self.vif.can_step() || !self.vif_in.items.is_empty();
        r.busy = r.vif_busy || !self.gif_in.items.is_empty();
        r.vif_stat = u32::from_le_bytes(device_read_bytes::<4, _>(&mut self.vif, 0, to).0);
        r.gif_stat = self.gif.stat_value();
        if !self.vif_in.items.is_empty() {
            r.vif_stat |= VIF_STAT_BUSY & !7;
        }
        if !self.gif_in.items.is_empty() {
            r.gif_stat |= GIF_STAT_BUSY & !0xC00;
        }
        // Return warm, already-drained DMA staging buffers back to the EE thread
        // AFTER `run_to(to)` has freed them, preventing `cap == 0` Vec reallocations
        // on the critical EE thread (`Link::vif_data` / `Link::gif_data`).
        if batch.vif.data.capacity() == 0
            && let Some(buf) = self.vif_in.free.pop()
        {
            batch.vif.data = buf;
        }
        if batch.gif.data.capacity() == 0
            && let Some(buf) = self.gif_in.free.pop()
        {
            batch.gif.data = buf;
        }
        r.spare = batch;
        r
    }
}

fn widen<const N: usize>(b: [u8; N]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..N].copy_from_slice(&b);
    out
}

enum Msg {
    Adopt(Box<Pipe>),
    Run(Batch),
}

struct Worker {
    tx: Option<Sender<Msg>>,
    rx: Receiver<Reply>,
    thread: Option<JoinHandle<()>>,
}

/// Receives, and counts the times that nothing was there yet. The thread sleeps then:
/// polling longer than the channel itself does costs CPU time and makes no frame shorter.
fn receive<T>(rx: &Receiver<T>, waited: &mut u64) -> Option<T> {
    match rx.try_recv() {
        Ok(v) => return Some(v),
        Err(TryRecvError::Disconnected) => return None,
        Err(TryRecvError::Empty) => *waited += 1,
    }
    rx.recv().ok()
}

impl Worker {
    fn new() -> Option<Self> {
        let (tx, work) = channel::<Msg>();
        let (done, rx) = channel::<Reply>();
        let thread = std::thread::Builder::new()
            .name("ps2-vu1-gif".into())
            .spawn(move || {
                let mut pipe: Option<Box<Pipe>> = None;
                let mut waited = 0;
                while let Some(msg) = receive(&work, &mut waited) {
                    match msg {
                        Msg::Adopt(p) => pipe = Some(p),
                        Msg::Run(batch) => {
                            let home = batch.home;
                            let Some(p) = pipe.as_deref_mut() else { break };
                            let mut reply = p.run(batch);
                            if home {
                                reply.home = pipe.take();
                            }
                            if done.send(reply).is_err() {
                                break;
                            }
                        }
                    }
                }
            })
            .ok()?;
        Some(Self { tx: Some(tx), rx, thread: Some(thread) })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The EE's end: what it has sent, and what it knows so far.
#[derive(Default)]
pub(crate) struct Link {
    pub(crate) mode: GfxMode,
    /// Whether the parts are away, so that the machine's own fields are stand-ins.
    pub(crate) away: bool,
    pub(crate) stats: GfxStats,
    worker: Option<Worker>,
    /// The parts, while they are home or in [`GfxMode::Inline`].
    pipe: Option<Box<Pipe>>,
    answers: VecDeque<Reply>,
    batch: Batch,
    spare: Vec<Batch>,
    in_flight: usize,
    /// The newest of them, which the worker has not been given yet.
    held: Vec<Batch>,
    /// Batches in a row that had nothing in them.
    quiet: usize,
    last_csr_read: Cycle,
    /// When the EE last read a status, or 0.
    last_poll: Cycle,
    last_join: Cycle,
    /// When the next batch goes out.
    pub(crate) next: Cycle,
    vif_added: u64,
    gif_added: u64,
    vif_ended: u64,
    gif_ended: u64,
    vif_taken: u64,
    gif_taken: u64,
    vif_stat: u32,
    gif_stat: u32,
    vu_running: bool,
    vif_busy: bool,
    busy: bool,
    /// Batches until the answers include the last register write.
    dirty: usize,
    /// Batches until the answers include the last VIF1/VU1 input or register op.
    vif_dirty: usize,
    reverse: bool,
    ahead: Option<Ahead>,
    /// Snapshot of VU1 data memory taken while VU1 and VIF1 were idle, invalidated
    /// before any VIF1/VU1 transfer or write.
    vu_data_cache: Vec<u8>,
    vu_data_valid: bool,
    /// Tracks whether queued/in-flight GIF PATH3 data (with VIF1/VU1 idle and GIF
    /// unmasked/unpaused) ends cleanly on an `EOP = 1` GIFtag boundary.
    gif_track_ok: bool,
    gif_track_in_packet: bool,
    gif_track_eop: bool,
    gif_track_rem_qw: u32,
    /// Whether the next [`Op::Taken`] may be one with the last.
    same_taken: bool,
    vif_irqs: u32,
    vu_irqs: u32,
    /// SIGNAL, FINISH and LABEL writes that the EE has not seen yet.
    events: VecDeque<(u8, u64)>,
}

impl Clone for Link {
    fn clone(&self) -> Self {
        // The parts themselves are home, so only what waits is copied.
        let pipe = self.pipe.as_deref().map(|p| {
            Box::new(Pipe { vif_in: p.vif_in.clone(), gif_in: p.gif_in.clone(), ..Pipe::default() })
        });
        Self {
            mode: self.mode,
            next: NEVER,
            pipe,
            events: self.events.clone(),
            vif_added: self.vif_added,
            gif_added: self.gif_added,
            vif_ended: self.vif_ended,
            gif_ended: self.gif_ended,
            last_csr_read: self.last_csr_read,
            last_join: self.last_join,
            ..Self::default()
        }
    }
}

impl fmt::Debug for Link {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Link({:?})", self.mode)
    }
}

impl PartialEq for Link {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for Link {}

impl Link {
    /// Nothing sent, and nothing due.
    pub(crate) fn new() -> Self {
        Self { next: NEVER, ..Self::default() }
    }

    /// Takes the parts out of the machine and leaves stand-ins.
    pub(crate) fn leave(
        &mut self,
        now: Cycle,
        vu: &mut ps2_vu::Vu,
        vif: &mut ps2_vif::Vif,
        gif: &mut ps2_gif::Gif,
        gs: &mut ps2_gs::Gs,
        jit: &mut Option<Box<ps2_vu_jit::VuJit>>,
    ) {
        let mut pipe = self.pipe.take().unwrap_or_default();
        self.vif_stat = u32::from_le_bytes(device_read_bytes::<4, _>(vif, 0, now).0);
        self.reverse = vif.is_reverse_fdr();
        self.ahead = None;
        self.gif_stat = gif.stat_value();
        self.vu_running = vu.running;
        let stand_in = ps2_vu::Vu { unit: ps2_vu::Unit::Vu1, at: now, ..Default::default() };
        pipe.vu = std::mem::replace(vu, stand_in);
        pipe.vif = std::mem::replace(vif, ps2_vif::Vif::new(ps2_vif::VifUnit::Vif1));
        vif.at = now;
        pipe.gif = std::mem::take(gif);
        gif.at = now;
        pipe.jit = jit.take();
        let away = std::mem::take(gs);
        copy_display(&away, gs);
        pipe.gs.gs = away;
        pipe.at = now;
        // A frame ends whole and a state is saved between frames, so this needs no saving.
        self.last_poll = 0;
        self.quiet = 0;
        self.same_taken = false;
        self.dirty = 0;
        self.vif_dirty = 0;
        self.vu_data_valid = false;
        self.vif_busy = pipe.vu_busy() || pipe.vif.can_step() || !pipe.vif_in.items.is_empty();
        self.busy = self.vif_busy || !pipe.gif_in.items.is_empty();
        self.gif_track_ok = !self.busy && self.gif_stat == 0 && !self.reverse;
        self.gif_track_in_packet = false;
        self.gif_track_eop = false;
        self.gif_track_rem_qw = 0;
        self.vif_taken = pipe.vif_in.taken;
        self.gif_taken = pipe.gif_in.taken;
        self.next = if self.busy { now + EPOCH } else { NEVER };
        self.away = true;
        if self.mode == GfxMode::Threaded && self.worker.is_none() {
            self.worker = Worker::new();
        }
        match self.worker.as_ref().and_then(|w| w.tx.as_ref()) {
            Some(tx) if self.mode == GfxMode::Threaded => {
                let _ = tx.send(Msg::Adopt(pipe));
            }
            _ => self.pipe = Some(pipe),
        }
    }

    /// Runs everything to `now` and puts the parts back.
    pub(crate) fn home(
        &mut self,
        now: Cycle,
        vu: &mut ps2_vu::Vu,
        vif: &mut ps2_vif::Vif,
        gif: &mut ps2_gif::Gif,
        gs: &mut ps2_gs::Gs,
        jit: &mut Option<Box<ps2_vu_jit::VuJit>>,
    ) {
        self.batch.home = true;
        let mut reply = self.join(now, None, gs);
        let mut pipe = reply.home.take().or_else(|| self.pipe.take()).expect("the worker is alive");
        self.away = false;
        self.next = NEVER;
        self.vu_data_valid = false;
        self.gif_track_ok = false;
        copy_display(gs, &mut pipe.gs.gs);
        *gs = std::mem::take(&mut pipe.gs.gs);
        *vu = std::mem::take(&mut pipe.vu);
        let raised = vif.raised_irqs;
        *vif = std::mem::take(&mut pipe.vif);
        vif.raised_irqs |= raised | std::mem::take(&mut self.vif_irqs);
        vu.raised_irqs |= std::mem::take(&mut self.vu_irqs);
        *gif = std::mem::take(&mut pipe.gif);
        *jit = pipe.jit.take();
        self.pipe = Some(pipe);
    }

    /// Goes on with the thread of the link that this one replaces.
    pub(crate) fn adopt_worker(&mut self, old: &mut Self) {
        self.worker = old.worker.take();
        self.stats = old.stats;
    }

    /// Drops everything that waits, for a reset or a loaded state.
    pub(crate) fn forget(&mut self) {
        *self = Self {
            mode: self.mode,
            stats: self.stats,
            worker: self.worker.take(),
            next: NEVER,
            ..Self::default()
        };
    }

    /// Stops and joins the graphics worker thread (called on console power-off).
    pub(crate) fn shutdown(&mut self) {
        self.worker = None;
    }

    /// Saves or loads what waits between two frames: the two DMA streams, and the
    /// GS events that the EE has not seen.
    pub(crate) fn state(&mut self, io: &mut StateIo) {
        let mut pipe = self.pipe.take().unwrap_or_default();
        for q in [&mut pipe.vif_in, &mut pipe.gif_in] {
            let mut items: Vec<(u64, (u64, u8, u64))> = Vec::new();
            for it in &q.items {
                let (kind, value) = match it.kind {
                    Kind::Data(n) => (0, u64::from(n)),
                    Kind::Tag(upper) => (1, upper),
                    Kind::End => (2, 0),
                };
                items.push((it.at, (it.after, kind, value)));
            }
            io.io(&mut items);
            let mut data = q.bytes().to_vec();
            for block in q.blocks.iter().skip(1) {
                data.extend_from_slice(block);
            }
            io.blob(&mut data);
            io.io(&mut q.taken);
            q.items = items
                .iter()
                .map(|&(at, (after, kind, value))| Item {
                    at,
                    after,
                    kind: match kind {
                        0 => Kind::Data(value as u32),
                        1 => Kind::Tag(value),
                        _ => Kind::End,
                    },
                })
                .collect();
            let held: u64 = q
                .items
                .iter()
                .map(|it| if let Kind::Data(n) = it.kind { u64::from(n) } else { 0 })
                .sum();
            if io.loading() && io.failed().is_none() && held * 16 != data.len() as u64 {
                io.fail("a DMA stream's items and data do not match");
            }
            q.head = 0;
            q.blocks.clear();
            if !data.is_empty() {
                q.blocks.push_back(data);
            }
        }
        self.pipe = Some(pipe);
        io.io(&mut self.events);
        for n in [
            &mut self.vif_added,
            &mut self.gif_added,
            &mut self.vif_ended,
            &mut self.gif_ended,
            &mut self.last_csr_read,
            &mut self.last_join,
        ] {
            io.io(n);
        }
    }

    fn outstanding(&self) -> bool {
        self.in_flight > 0
            || !self.batch.vif.items.is_empty()
            || !self.batch.gif.items.is_empty()
            || !self.only_taken()
    }

    /// Whether any VIF1/VU1 input or register operation is queued or in flight.
    fn vif_outstanding(&self) -> bool {
        self.vif_dirty > 0 || !self.batch.vif.items.is_empty() || !self.only_taken()
    }

    /// Advances the EE-side PATH3 GIFtag boundary tracker across contiguous 16-byte
    /// quadwords pushed to `batch.gif` while VIF1/VU1 are idle and GIF is unmasked.
    fn track_gif_bytes(&mut self, bytes: &[u8]) {
        let total_qw = bytes.len() >> 4;
        let mut i = 0usize;
        while i < total_qw {
            if self.gif_track_rem_qw > 0 {
                let skip = (total_qw - i).min(self.gif_track_rem_qw as usize);
                i += skip;
                self.gif_track_rem_qw -= skip as u32;
                if self.gif_track_rem_qw == 0 && self.gif_track_eop {
                    self.gif_track_in_packet = false;
                }
                continue;
            }
            let off = i << 4;
            let lo = u64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
            i += 1;
            let nloop = (lo & 0x7FFF) as u32;
            let eop = ((lo >> 15) & 1) != 0;
            let flg = ((lo >> 58) & 3) as u8;
            let nreg_raw = ((lo >> 60) & 0xF) as u32;
            let nregs = if nreg_raw == 0 { 16 } else { nreg_raw };
            self.gif_track_eop = eop;
            if nloop == 0 {
                self.gif_track_rem_qw = 0;
                self.gif_track_in_packet = !eop;
            } else {
                self.gif_track_rem_qw = match flg {
                    0 => nloop * nregs,
                    1 => (nloop * nregs).div_ceil(2),
                    _ => nloop,
                };
                self.gif_track_in_packet = true;
            }
        }
    }

    /// Whether draining queued/in-flight PATH3 data to `now` is guaranteed to leave
    /// `GIF_STAT == 0` (idle) without blocking on the worker thread.
    fn gif_will_be_idle(&self) -> bool {
        self.gif_track_ok
            && self.gif_track_rem_qw == 0
            && !self.gif_track_in_packet
            && self.gif_stat == 0
            && !self.vif_busy
            && !self.vif_outstanding()
            && self.dirty == 0
            && !self.reverse
    }

    /// Whether the batch has no register writes. What the EE took is not work to wait for.
    fn only_taken(&self) -> bool {
        self.batch.ops.iter().all(|(_, op)| matches!(op, Op::Taken { .. }))
    }

    fn mark(&mut self, now: Cycle) {
        if self.next == NEVER {
            self.next = now + EPOCH;
        }
    }

    fn reclaim_spare(spare_pool: &mut Vec<Batch>, cur_batch: &mut Batch, mut spare: Batch) {
        // Promote freshly-drained hot buffers directly onto the EE thread when
        // `cur_batch` currently holds no queued bytes and no buffer.
        if cur_batch.vif.data.is_empty()
            && cur_batch.vif.data.capacity() == 0
            && spare.vif.data.capacity() > 0
        {
            std::mem::swap(&mut cur_batch.vif.data, &mut spare.vif.data);
        }
        if cur_batch.gif.data.is_empty()
            && cur_batch.gif.data.capacity() == 0
            && spare.gif.data.capacity() > 0
        {
            std::mem::swap(&mut cur_batch.gif.data, &mut spare.gif.data);
        }
        if cur_batch.events.capacity() == 0 && spare.events.capacity() > 0 {
            std::mem::swap(&mut cur_batch.events, &mut spare.events);
        }
        if spare_pool.len() >= MAX_SPARE {
            return;
        }
        if spare.vif.data.capacity() == 0
            && spare.gif.data.capacity() == 0
            && spare.vif.items.capacity() == 0
            && spare.gif.items.capacity() == 0
            && spare.vu_data_spare.is_none()
        {
            return;
        }
        // Bounded LIFO stack keeps hot buffers in L2/L3 without unbounded growth.
        spare_pool.push(spare);
    }

    fn submit(&mut self, to: Cycle, ask: Option<Ask>) {
        let mut next = self.spare.pop().unwrap_or_default();
        // Keep hot unused staging buffers pinned on the EE thread instead of
        // shipping empty `Vec<u8>` allocations to the worker and back.
        if self.batch.vif.data.is_empty()
            && self.batch.vif.data.capacity() > next.vif.data.capacity()
        {
            std::mem::swap(&mut self.batch.vif.data, &mut next.vif.data);
        }
        if self.batch.gif.data.is_empty()
            && self.batch.gif.data.capacity() > next.gif.data.capacity()
        {
            std::mem::swap(&mut self.batch.gif.data, &mut next.gif.data);
        }
        let mut batch = std::mem::replace(&mut self.batch, next);
        batch.to = to;
        batch.ask = ask;
        self.stats.batches += 1;
        self.in_flight += 1;
        if self.mode == GfxMode::Threaded && self.worker.is_some() {
            self.held.push(batch);
        } else if let Some(pipe) = self.pipe.as_deref_mut() {
            let mut r = pipe.run(batch);
            let spare = std::mem::take(&mut r.spare);
            Self::reclaim_spare(&mut self.spare, &mut self.batch, spare);
            self.answers.push_back(r);
        }
    }

    /// Gives the worker what is held.
    fn hand_over(&mut self) {
        if let Some(tx) = self.worker.as_ref().and_then(|w| w.tx.as_ref()) {
            for batch in self.held.drain(..) {
                let _ = tx.send(Msg::Run(batch));
            }
        }
    }

    fn receive(&mut self, gs: &mut ps2_gs::Gs) -> Reply {
        if self.answers.is_empty() && self.held.len() == self.in_flight {
            self.hand_over();
        }
        let mut r = match (self.answers.pop_front(), &self.worker) {
            (Some(r), _) => r,
            (None, Some(w)) => receive(&w.rx, &mut self.stats.waits).expect("the worker is alive"),
            (None, None) => unreachable!("one answer for each batch"),
        };
        self.in_flight -= 1;
        self.dirty = self.dirty.saturating_sub(1);
        self.vif_dirty = self.vif_dirty.saturating_sub(1);
        self.vif_taken = r.vif_taken;
        self.gif_taken = r.gif_taken;
        self.vif_stat = r.vif_stat;
        self.gif_stat = r.gif_stat;
        self.vu_running = r.vu_running;
        self.vif_busy = r.vif_busy;
        self.busy = r.busy;
        if r.vif_busy || r.gif_stat != 0 || self.reverse {
            self.gif_track_ok = false;
        } else if !self.busy
            && self.in_flight == 0
            && self.batch.gif.items.is_empty()
            && self.batch.vif.items.is_empty()
            && self.only_taken()
        {
            self.gif_track_ok = true;
            self.gif_track_in_packet = false;
            self.gif_track_eop = false;
            self.gif_track_rem_qw = 0;
        }
        self.vif_irqs |= r.vif_irqs;
        self.vu_irqs |= r.vu_irqs;
        self.events.extend(r.events.drain(..));
        self.deliver(gs);
        let mut spare = std::mem::take(&mut r.spare);
        if r.events.capacity() > 0 {
            if self.batch.events.capacity() == 0 {
                self.batch.events = std::mem::take(&mut r.events);
            } else if spare.events.capacity() == 0 {
                spare.events = std::mem::take(&mut r.events);
            } else if let Some(top) = self.spare.last_mut()
                && top.events.capacity() == 0
            {
                top.events = std::mem::take(&mut r.events);
            }
        }
        Self::reclaim_spare(&mut self.spare, &mut self.batch, spare);
        r
    }

    /// Gives the stand-in GS the events that have come, which raises the
    /// interrupt by its own IMR. A second SIGNAL waits until the EE has cleared
    /// the first in CSR.
    pub(crate) fn deliver(&mut self, gs: &mut ps2_gs::Gs) {
        while let Some(&(reg, value)) = self.events.front() {
            let csr = gs.privileged_reg(ps2_gs::Privileged::Csr);
            if reg == 0x60 && (csr & ps2_gs::CSR_SIGNAL) != 0 {
                break;
            }
            self.events.pop_front();
            gs.write_reg(reg, value, gs.at);
        }
    }

    /// Sends what has gathered, and takes the answers that are due at `now`.
    /// `watch` sets the maximum epoch lag based on which graphics interrupts
    /// are currently unmasked.
    pub(crate) fn tick(
        &mut self,
        now: Cycle,
        watch: WatchMode,
        vif: &mut ps2_vif::Vif,
        vu: &mut ps2_vu::Vu,
        gs: &mut ps2_gs::Gs,
    ) {
        let lag = match watch {
            WatchMode::Tight => LAG,
            WatchMode::FinishOnly => FINISH_LAG,
            WatchMode::None => FAR_LAG,
        };
        if self.batch.vif.items.is_empty() && self.batch.gif.items.is_empty() && self.only_taken() {
            self.quiet += 1;
        } else {
            self.quiet = 0;
        }
        self.submit(now, None);
        if let Some(w) = &self.worker {
            // Reclaim host-only `r.spare` buffers immediately as replies arrive
            // without altering when guest-visible reply state is applied.
            while let Ok(mut r) = w.rx.try_recv() {
                let spare = std::mem::take(&mut r.spare);
                Self::reclaim_spare(&mut self.spare, &mut self.batch, spare);
                self.answers.push_back(r);
            }
        }
        // A batch costs the least when it does not have to wake the worker.
        let asleep = self.answers.len() + self.held.len() == self.in_flight;
        if !asleep || self.held.len() >= HOLD {
            self.hand_over();
        }
        while self.in_flight > lag {
            let _ = self.receive(gs);
        }
        self.next = now + EPOCH;
        // The answers to all that had work in them are here, and nothing goes on.
        if self.quiet > lag && !self.busy {
            while self.in_flight > 0 {
                let _ = self.receive(gs);
            }
            self.next = NEVER;
        }
        self.raise(vif, vu);
    }

    /// A read of `CSR` on its own has all that was sent until `now`. A loop waits for
    /// something in it, and a `FINISH` it waits for is at most [`POLL_JOIN`] late.
    pub(crate) fn csr_read(&mut self, now: Cycle, gs: &mut ps2_gs::Gs) {
        let first = self.last_csr_read == 0 || now >= self.last_csr_read + POLL;
        self.last_csr_read = now;
        let csr = gs.privileged_reg(ps2_gs::Privileged::Csr);
        let imr = gs.privileged_reg(ps2_gs::Privileged::Imr);
        let pending_irq = ((!imr) >> 8) & csr & (ps2_gs::CSR_SIGNAL | ps2_gs::CSR_FINISH) != 0;
        if !pending_irq {
            self.join_for_poll(first, now, gs);
        }
        self.settle(gs);
    }

    /// Brings the labels of `SIGNAL` and `LABEL` up to date for a read of `SIGLBLID`.
    pub(crate) fn siglblid_read(&mut self, offset: u32, now: Cycle, gs: &mut ps2_gs::Gs) {
        // When an unmasked `SIGNAL` interrupt is active (`CSR.SIGNAL == 1` and
        // `IMR.SIGMSK == 0`), the EE is servicing that interrupt and reading `SIGID`
        // at offset `0x80`. No later `SIGNAL` can overwrite `SIGID` until `CSR.SIGNAL`
        // is cleared, and any preceding `LABEL` was already delivered in order.
        let csr = gs.privileged_reg(ps2_gs::Privileged::Csr);
        let imr = gs.privileged_reg(ps2_gs::Privileged::Imr);
        let lblid = gs.privileged_reg(ps2_gs::Privileged::Siglblid) >> 32;
        if offset == ps2_gs::Privileged::Siglblid.offset()
            && (csr & ps2_gs::CSR_SIGNAL) != 0
            && (imr & ps2_gs::IMR_SIGMSK) == 0
            && lblid == 0
            && !self.events.iter().any(|&(reg, _)| reg == 0x62)
        {
            return;
        }
        if self.busy || self.outstanding() {
            let _ = self.join(now, None, gs);
        }
    }

    /// Takes all answers but the newest [`LAG`], for an access that looks at them.
    fn settle(&mut self, gs: &mut ps2_gs::Gs) {
        while self.in_flight > LAG {
            let _ = self.receive(gs);
        }
    }

    /// Hands interrupt lines to the stand-ins, where the core collects them.
    pub(crate) fn raise(&mut self, vif: &mut ps2_vif::Vif, vu: &mut ps2_vu::Vu) {
        vif.raised_irqs |= std::mem::take(&mut self.vif_irqs);
        vu.raised_irqs |= std::mem::take(&mut self.vu_irqs);
    }

    /// Has the worker reach `now` and waits for it.
    fn join(&mut self, now: Cycle, ask: Option<Ask>, gs: &mut ps2_gs::Gs) -> Reply {
        self.stats.joins += 1;
        self.last_join = now;
        self.submit(now, ask);
        self.hand_over();
        while self.in_flight > 1 {
            let _ = self.receive(gs);
        }
        let r = self.receive(gs);
        self.next = if self.busy { now + EPOCH } else { NEVER };
        r
    }

    fn vif_room(&self) -> usize {
        CREDIT.saturating_sub(self.vif_added - self.vif_taken) as usize
    }

    fn gif_room(&self) -> usize {
        CREDIT.saturating_sub(self.gif_added - self.gif_taken) as usize
    }

    pub(crate) fn vif_dreq(&mut self, now: Cycle, gs: &mut ps2_gs::Gs) -> bool {
        if self.reverse {
            if self.ahead.as_ref().is_none_or(|a| !a.has(1)) {
                return self.ask_ahead(now, gs);
            }
            self.took(0, now);
            return self.ahead.as_ref().is_some_and(|a| a.at < a.data.len());
        }
        self.vif_room() > 0
    }

    /// Asks whether VIF1 has data for the EE, and for what comes next.
    fn ask_ahead(&mut self, now: Cycle, gs: &mut ps2_gs::Gs) -> bool {
        let r = self.join(now, Some(Ask::ReverseReady), gs);
        self.ahead = r.ahead;
        r.value[0] != 0
    }

    /// Tells the worker of a step that [`Self::ahead`] answered. It learns of it before it
    /// has to do anything else.
    fn took(&mut self, n: usize, now: Cycle) {
        if self.same_taken
            && let Some((at, Op::Taken { before, last })) = self.batch.ops.last_mut()
        {
            *at = now;
            *before += *last;
            *last = n;
            return;
        }
        self.batch.ops.push((now, Op::Taken { before: 0, last: n }));
        self.same_taken = true;
    }

    pub(crate) fn gif_dreq(&self) -> bool {
        self.gif_room() > 0
    }

    fn push(half: &mut Half, bytes: &[u8], at: Cycle, after: u64) {
        let n = (bytes.len() / 16) as u32;
        if half.data.capacity() == 0 {
            half.data.reserve(bytes.len().max(16384));
        }
        half.data.extend_from_slice(bytes);
        if let Some(Item { at: from, after: a, kind: Kind::Data(have) }) = half.items.last_mut()
            && *a == after
            && *have + n <= MERGE
            && *from + u64::from(*have) * 2 + 16 >= at
        {
            *have += n;
            return;
        }
        half.items.push(Item { at, after, kind: Kind::Data(n) });
    }

    /// Takes what fits of `bytes` for VIF1, and returns how many quadwords.
    pub(crate) fn vif_data(&mut self, bytes: &[u8], now: Cycle) -> usize {
        let n = if self.reverse { 0 } else { (bytes.len() / 16).min(self.vif_room()) };
        if n > 0 {
            self.ahead = None;
            self.vu_data_valid = false;
            self.gif_track_ok = false;
            Self::push(&mut self.batch.vif, &bytes[..n * 16], now, self.gif_ended);
            self.vif_added += n as u64;
            self.vif_dirty = self.in_flight + 1;
            self.mark(now);
        }
        n
    }

    /// Takes what fits of `bytes` for PATH3, and returns how many quadwords.
    pub(crate) fn gif_data(&mut self, bytes: &[u8], now: Cycle) -> usize {
        let n = (bytes.len() / 16).min(self.gif_room());
        if n > 0 {
            self.ahead = None;
            if self.gif_track_ok {
                if self.vif_busy
                    || self.vif_outstanding()
                    || self.dirty > 0
                    || self.reverse
                    || self.gif_stat != 0
                {
                    self.gif_track_ok = false;
                } else {
                    self.track_gif_bytes(&bytes[..n * 16]);
                }
            }
            Self::push(&mut self.batch.gif, &bytes[..n * 16], now, self.vif_ended);
            self.gif_added += n as u64;
            self.mark(now);
        }
        n
    }

    pub(crate) fn vif_tag(&mut self, upper: u64, now: Cycle) -> bool {
        if self.reverse || self.vif_room() == 0 {
            return false;
        }
        self.vu_data_valid = false;
        self.gif_track_ok = false;
        self.batch.vif.items.push(Item { at: now, after: self.gif_ended, kind: Kind::Tag(upper) });
        self.vif_added += 1;
        self.vif_dirty = self.in_flight + 1;
        self.mark(now);
        true
    }

    pub(crate) fn vif_end(&mut self, now: Cycle) {
        self.vif_ended = self.vif_added;
        self.same_taken = false;
        self.vu_data_valid = false;
        self.gif_track_ok = false;
        self.batch.vif.items.push(Item { at: now, after: 0, kind: Kind::End });
        self.vif_dirty = self.in_flight + 1;
        self.mark(now);
    }

    pub(crate) fn gif_end(&mut self, now: Cycle) {
        self.gif_ended = self.gif_added;
        self.same_taken = false;
        self.batch.gif.items.push(Item { at: now, after: 0, kind: Kind::End });
        self.mark(now);
    }

    pub(crate) fn reverse(&mut self, data: &mut [Qword], now: Cycle, gs: &mut ps2_gs::Gs) -> usize {
        if self.ahead.as_ref().is_some_and(|a| !a.has(data.len())) {
            self.ask_ahead(now, gs);
        }
        if let Some(a) = self.ahead.as_mut().filter(|a| a.has(data.len())) {
            let n = data.len().min(a.data.len() - a.at);
            data[..n].copy_from_slice(&a.data[a.at..a.at + n]);
            a.at += n;
            self.took(n, now);
            return n;
        }
        self.ahead = None;
        let r = self.join(now, Some(Ask::Reverse(data.len())), gs);
        data[..r.qwords.len()].copy_from_slice(&r.qwords);
        r.qwords.len()
    }

    fn op(&mut self, op: Op, now: Cycle) {
        self.ahead = None;
        self.vu_data_valid = false;
        self.gif_track_ok = false;
        self.batch.ops.push((now, op));
        self.dirty = self.in_flight + 1;
        self.vif_dirty = self.in_flight + 1;
        self.mark(now);
    }

    pub(crate) fn fbrst(&mut self, bits: u8, now: Cycle) {
        self.op(Op::Fbrst(bits), now);
    }

    pub(crate) fn start_vu(&mut self, addr: u16, now: Cycle) {
        self.op(Op::Start(addr), now);
    }

    pub(crate) fn write<const N: usize>(&mut self, phys: u32, bytes: [u8; N], now: Cycle) {
        self.ahead = None;
        self.gif_track_ok = false;
        if let Some((Region::Io, off)) = map::decode(phys) {
            match map::decode_io(off) {
                Some((IoBlock::Vif1Fifo, _)) => {
                    self.vu_data_valid = false;
                    Self::push(&mut self.batch.vif, &widen(bytes), now, self.gif_ended);
                    self.vif_added += 1;
                    self.vif_dirty = self.in_flight + 1;
                    self.mark(now);
                    return;
                }
                Some((IoBlock::GifFifo, _)) => {
                    Self::push(&mut self.batch.gif, &widen(bytes), now, self.vif_ended);
                    self.gif_added += 1;
                    self.mark(now);
                    return;
                }
                Some((IoBlock::Vif1, 0)) => {
                    let v = u32::from_le_bytes([bytes[0], 0, *bytes.get(2).unwrap_or(&0), 0]);
                    self.reverse = (v & VIF_FDR) != 0;
                }
                _ => {}
            }
        }
        let dirty = self.dirty;
        self.op(Op::Write { phys, bytes: widen(bytes), len: N as u8 }, now);
        if matches!(map::decode(phys), Some((Region::GsPrivileged, _))) {
            self.dirty = dirty;
        }
    }

    /// Whether VU1 runs, as `VPU_STAT` shows it.
    pub(crate) fn vu_running(&mut self, now: Cycle, gs: &mut ps2_gs::Gs) -> bool {
        if self.dirty > 0 {
            return self.join(now, Some(Ask::VuRunning), gs).vu_running;
        }
        self.refresh_for(self.vif_busy || self.vif_outstanding(), now, gs);
        self.vu_running || self.vif_outstanding()
    }

    /// Brings the status up to date for a read on its own, and in a loop now and then,
    /// when `active` indicates that relevant work is running or queued.
    fn refresh_for(&mut self, active: bool, now: Cycle, gs: &mut ps2_gs::Gs) {
        self.stats.polls += 1;
        if !active {
            return;
        }
        let first = self.last_poll == 0 || now >= self.last_poll + POLL_GAP;
        self.last_poll = now;
        if first || now >= self.last_join + POLL_JOIN {
            let _ = self.join(now, None, gs);
        }
    }

    /// Brings everything up to `now` for the first read of a poll, and then once in
    /// [`POLL_JOIN`] cycles. Nothing can come from an idle pipe, so that costs nothing.
    fn join_for_poll(&mut self, first: bool, now: Cycle, gs: &mut ps2_gs::Gs) {
        if (self.busy || self.outstanding()) && (first || now >= self.last_join + POLL_JOIN) {
            let _ = self.join(now, None, gs);
        }
    }

    /// Reads `VIF1_STAT` or `GIF_STAT` as of the last answer.
    pub(crate) fn poll<const N: usize>(
        &mut self,
        phys: u32,
        now: Cycle,
        gs: &mut ps2_gs::Gs,
    ) -> Option<[u8; N]> {
        // In a readback the program waits for single quadwords in the FIFO.
        if self.dirty > 0 || self.reverse {
            return None;
        }
        let Some((Region::Io, off)) = map::decode(phys) else { return None };
        let block = match map::decode_io(off) {
            Some((IoBlock::Vif1, 0)) => IoBlock::Vif1,
            Some((IoBlock::Gif, 0x20)) => IoBlock::Gif,
            _ => return None,
        };
        let active = if block == IoBlock::Vif1 {
            self.vif_busy || self.vif_outstanding()
        } else {
            !self.gif_will_be_idle() && (self.busy || self.outstanding())
        };
        self.refresh_for(active, now, gs);
        let (stat, busy, out) = if block == IoBlock::Vif1 {
            (self.vif_stat, VIF_STAT_BUSY, self.vif_outstanding())
        } else {
            (self.gif_stat, GIF_STAT_BUSY, !self.gif_will_be_idle() && self.outstanding())
        };
        let v = if out { stat | busy } else { stat };
        let mut out = [0u8; N];
        out.copy_from_slice(&u128::from(v).to_le_bytes()[..N]);
        Some(out)
    }

    pub(crate) fn read<const N: usize>(
        &mut self,
        phys: u32,
        now: Cycle,
        gs: &mut ps2_gs::Gs,
    ) -> [u8; N] {
        if let Some(v) = self.poll::<N>(phys, now, gs) {
            return v;
        }
        if self.vu_data_valid
            && let Some((Region::Vu1Data, off)) = map::decode(phys)
        {
            let idx = off as usize;
            let mut out = [0u8; N];
            if let Some(slice) = idx.checked_add(N).and_then(|end| self.vu_data_cache.get(idx..end))
            {
                out.copy_from_slice(slice);
            }
            return out;
        }
        // A read of a FIFO takes from it.
        if let Some((Region::Io, off)) = map::decode(phys)
            && !matches!(map::decode_io(off), Some((IoBlock::Vif1 | IoBlock::Gif, _)))
        {
            self.ahead = None;
        }
        if matches!(map::decode(phys), Some((Region::Vu1Data, _)))
            && self.vu_data_cache.capacity() > 0
        {
            self.batch.vu_data_spare = Some(std::mem::take(&mut self.vu_data_cache));
        }
        let mut out = [0u8; N];
        let mut r = self.join(now, Some(Ask::Read { phys, len: N as u8 }), gs);
        if let Some(snap) = r.vu_data_snap.take() {
            self.vu_data_cache = snap;
            self.vu_data_valid = true;
        }
        out.copy_from_slice(&r.value[..N]);
        out
    }
}

/// Copies what the EE reads and what the display needs, but not the drawing state.
fn copy_display(from: &ps2_gs::Gs, to: &mut ps2_gs::Gs) {
    to.at = from.at;
    to.privileged = from.privileged;
    to.standard = from.standard;
    to.frame_cycle = from.frame_cycle;
    to.in_vblank = from.in_vblank;
    to.odd_field = from.odd_field;
    to.frame_count = from.frame_count;
    to.ee_irqs = from.ee_irqs;
    to.iop_irqs = from.iop_irqs;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reset_drops_only_what_has_arrived() {
        let mut half = Half::default();
        Link::push(&mut half, &[1; 32], 100, 0);
        Link::push(&mut half, &[2; 16], 900, 0);
        let mut q = Queue::default();
        q.append(&mut half);
        q.clear(500);
        assert_eq!((q.items.len(), q.taken, q.bytes()), (1, 2, &[2; 16][..]));
    }

    #[test]
    fn a_second_signal_waits_until_the_first_is_cleared() {
        let mut link = Link::new();
        let mut gs = ps2_gs::Gs::default();
        link.events.extend([(0x60, 0x1_0000_0001), (0x60, 0x2_0000_0002)]);
        link.deliver(&mut gs);
        assert_eq!(gs.privileged_reg(ps2_gs::Privileged::Siglblid), 1);
        gs.set_privileged_reg(ps2_gs::Privileged::Csr, 0);
        link.deliver(&mut gs);
        assert_eq!(gs.privileged_reg(ps2_gs::Privileged::Siglblid), 3);
    }

    /// What sets `LABEL` to `n`: a packet of one A+D.
    fn label(n: u128) -> Vec<u8> {
        let tag = 1u128 | 1 << 15 | 1 << 60 | 0xE << 64;
        [tag, 0xFF << 32 | n | 0x62 << 64].map(u128::to_le_bytes).concat()
    }

    /// The labels in the order in which the GS gets them. VU1 starts a program at 0 that
    /// kicks label 1 with its first instruction, and runs behind VIF1.
    fn labels_after_a_kick(vif: &[u8], gif: &[u8]) -> Vec<u64> {
        let mut pipe = Pipe {
            vif: ps2_vif::Vif::new(ps2_vif::VifUnit::Vif1),
            vu: ps2_vu::Vu::new(ps2_vu::Unit::Vu1),
            ..Pipe::default()
        };
        pipe.vu.data[..32].copy_from_slice(&label(1));
        // XGKICK VI0, and the E bit in the second instruction.
        let program = [0x8000_06FCu32, 0x2FF, 0x8000_033C, 0x4000_02FF, 0x8000_033C, 0x2FF];
        pipe.vu.code[..24].copy_from_slice(&program.map(u32::to_le_bytes).concat());
        pipe.vu.start_micro(0);
        let [mut to_vif, mut to_gif] = [Half::default(), Half::default()];
        Link::push(&mut to_vif, vif, 0, 0);
        if !gif.is_empty() {
            Link::push(&mut to_gif, gif, 150, 0);
        }
        pipe.vif_in.append(&mut to_vif);
        pipe.gif_in.append(&mut to_gif);
        pipe.run_to(1000);
        pipe.gs.events.iter().map(|&(_, value)| value & 0xFF).collect()
    }

    #[test]
    fn a_kick_goes_before_later_data_for_path3() {
        assert_eq!(labels_after_a_kick(&[0; 64 * 16], &label(2)), [1, 2]);
    }

    #[test]
    fn a_kick_goes_before_a_later_direct() {
        for before in 4..60 {
            // DIRECT is the last word of its quadword, as its data starts with the next.
            let mut vif = vec![0; before * 16 + 12];
            vif.extend(0x5000_0002u32.to_le_bytes());
            vif.extend(label(2));
            assert_eq!(labels_after_a_kick(&vif, &[]), [1, 2], "{before}");
        }
    }

    #[test]
    fn a_loop_on_csr_sees_a_finish_soon() {
        let (mut link, mut gs) = (Link::new(), ps2_gs::Gs::default());
        link.pipe = Some(Box::default());
        let finish = |gs: &ps2_gs::Gs| gs.privileged_reg(ps2_gs::Privileged::Csr) & 2 != 0;
        link.csr_read(1000, &mut gs);
        for qw in [1u128 | 1 << 15 | 1 << 60 | 0xE << 64, 0x61 << 64] {
            link.gif_data(&qw.to_le_bytes(), 1100);
        }
        let seen = (1100..100_000).step_by(8).find(|&now| {
            link.csr_read(now, &mut gs);
            finish(&gs)
        });
        assert!(seen.is_some_and(|at| at <= 1100 + POLL_JOIN), "{seen:?}");
        // The pipe is idle, so the loop goes on without asking it.
        let joins = link.stats.joins;
        for now in (4000..100_000).step_by(8) {
            link.csr_read(now, &mut gs);
        }
        assert_eq!(link.stats.joins, joins);
    }

    #[test]
    fn streams_that_wait_survive_a_savestate() {
        let mut link = Link::new();
        let mut pipe = Pipe::default();
        let mut half = Half::default();
        Link::push(&mut half, &[7; 48], 5, 2);
        half.items.push(Item { at: 9, after: 0, kind: Kind::Tag(3) });
        pipe.vif_in.append(&mut half);
        pipe.vif_in.take(1);
        Link::push(&mut half, &[8; 32], 12, 2);
        pipe.vif_in.append(&mut half);
        link.pipe = Some(Box::new(pipe));
        link.vif_added = 4;
        let mut io = StateIo::save_into(Vec::new());
        link.state(&mut io);
        let mut back = Link::new();
        let mut io = StateIo::load(io.into_bytes());
        back.state(&mut io);
        assert_eq!(io.failed(), None);
        let q = &back.pipe.as_ref().expect("a loaded pipe").vif_in;
        assert_eq!((q.items.len(), q.taken, back.vif_added), (3, 1, 4));
        assert_eq!(q.bytes(), [[7; 32], [8; 32]].concat());
    }

    /// VIF1 commands, some of them sent as DMA tags, and PATH3 data in between, each
    /// at its own time.
    fn a_mixed_batch(mut next: impl FnMut(u64) -> u64) -> [Half; 2] {
        let [mut vif, mut gif] = [Half::default(), Half::default()];
        let (mut at, mut vif_sent, mut gif_sent) = (0, 0, 0);
        for _ in 0..60 {
            at += [0, 9, 40, 700][next(4) as usize];
            let after = if next(6) == 0 { gif_sent } else { 0 };
            // STCYCL and an UNPACK in the tag, or both in the data behind two NOPs.
            let cl = 1 + next(4) as u32;
            let (nibble, words) = [(0xC, 4), (0x8, 3), (0x4, 2), (0xE, 1)][next(4) as usize];
            let count = 4 * (1 + next(60) as u32);
            // The highest address used is 1019: a larger memory would not wrap around.
            let address = next(60) as u32;
            let commands = [0x0100_0100 | cl, (0x60 | nibble) << 24 | count << 16 | address];
            let mut data: Vec<u8> =
                (0..count * words).flat_map(|_| (next(1 << 32) as u32).to_le_bytes()).collect();
            if next(2) == 0 {
                let tag = u64::from(commands[0]) | u64::from(commands[1]) << 32;
                vif.items.push(Item { at, after, kind: Kind::Tag(tag) });
                vif_sent += 1;
            } else {
                let head = [0, 0, commands[0], commands[1]].map(u32::to_le_bytes);
                data.splice(0..0, head.into_iter().flatten());
            }
            vif_sent += data.len() as u64 / 16;
            for part in data.chunks(16 * (1 + next(70) as usize)) {
                Link::push(&mut vif, part, at, after);
                at += next(3) * part.len() as u64 / 16;
            }
            if next(8) == 0 {
                vif.items.push(Item { at, after: 0, kind: Kind::End });
            }
            if next(4) == 0 {
                // An empty GIF tag with EOP, a packet of its own.
                let after = if next(2) == 0 { vif_sent } else { 0 };
                Link::push(&mut gif, &(1u128 << 15).to_le_bytes(), at + next(300), after);
                gif_sent += 1;
            }
        }
        [vif, gif]
    }

    #[test]
    fn a_stream_is_the_same_as_its_steps() {
        for seed in 1..200u64 {
            let run = |single_steps: bool| {
                let mut pipe = Pipe::default();
                pipe.vif.unit = ps2_vif::VifUnit::Vif1;
                pipe.vu = ps2_vu::Vu::new(ps2_vu::Unit::Vu1);
                assert_eq!(pipe.vu.data.len(), 0x4000);
                if single_steps {
                    // No stream runs into a memory of another size.
                    pipe.vu.data.resize(0x8000, 0);
                }
                let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut next = move |below: u64| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 20) % below
                };
                let mut seen = Vec::new();
                let [mut vif, mut gif] = a_mixed_batch(&mut next);
                pipe.vif_in.append(&mut vif);
                pipe.gif_in.append(&mut gif);
                for to in (0..=80).map(|i| i * 1000) {
                    pipe.run_to(to);
                    let [v, g] = [&pipe.vif_in, &pipe.gif_in].map(|q| (q.taken, q.items.len()));
                    let words =
                        usize::from(pipe.vif.fifo_len) * 4 + usize::from(pipe.vif.cur_qw_rem);
                    let vif = (pipe.vif.at, pipe.vif.phase, pipe.vif.num, pipe.vif.code, words);
                    seen.push((v, g, vif, pipe.vu.data[..0x4000].to_vec()));
                }
                seen
            };
            let steps = run(true);
            for (i, (long, step)) in run(false).iter().zip(&steps).enumerate() {
                assert_eq!((long.0, long.1, long.2), (step.0, step.1, step.2), "{seed}: {i}");
                assert!(long.3 == step.3, "{seed}: {i}: VU memory");
            }
            assert_eq!(steps[80].0.1, 0, "{seed}");
        }
    }

    const BUSDIR: u32 = 0x1200_1040;
    const VIF1_STAT: u32 = 0x1000_3C00;
    const VIF1_FBRST: u32 = 0x1000_3C10;
    const GIF_CTRL: u32 = 0x1000_3000;

    /// A machine's link in the middle of a transfer from the GS to the EE.
    fn a_readback(format: u64, width: u64, height: u64) -> (Link, ps2_gs::Gs) {
        let mut link = Link { mode: GfxMode::Inline, ..Link::new() };
        let mut pipe = Pipe {
            vif: ps2_vif::Vif::new(ps2_vif::VifUnit::Vif1),
            vu: ps2_vu::Vu::new(ps2_vu::Unit::Vu1),
            ..Pipe::default()
        };
        let mut seed = 1u32;
        for byte in pipe.gs.gs.vram.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (seed >> 24) as u8;
        }
        link.pipe = Some(Box::new(pipe));
        link.away = true;
        link.write(BUSDIR, 1u32.to_le_bytes(), 10);
        link.write(VIF1_STAT, VIF_FDR.to_le_bytes(), 10);
        let mut gs = ps2_gs::Gs::default();
        let _ = link.join(10, None, &mut gs);
        start_readback(&mut link, format, width, height);
        (link, gs)
    }

    fn start_readback(link: &mut Link, format: u64, width: u64, height: u64) {
        let gs = &mut link.pipe.as_mut().expect("inline").gs.gs;
        gs.write_reg(0x50, 10 << 16 | format << 24, 0);
        gs.write_reg(0x51, 3 | 5 << 16, 0);
        gs.write_reg(0x52, width | height << 32, 0);
        gs.write_reg(0x53, 1, 0);
    }

    #[test]
    fn a_long_readback_asks_the_worker_now_and_then() {
        let (mut link, mut gs) = a_readback(0, 256, 256);
        let before = link.stats.joins;
        let (mut now, mut got) = (100, 0);
        while link.vif_dreq(now, &mut gs) {
            got += link.reverse(&mut [0; 8], now, &mut gs);
            now += 16;
        }
        assert_eq!(got, 256 * 256 / 4);
        assert!(link.stats.joins - before < 10, "{}", link.stats.joins - before);
    }

    /// One link hands out what came with an answer, and the other one asks each time.
    #[test]
    fn a_readback_cut_anywhere_is_the_same_as_one_asked_for_in_steps() {
        for seed in 1..400u64 {
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut next = move |below: u64| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 20) % below
            };
            // PSMCT32, PSMCT24, PSMCT16 and PSMT8, some with an odd number of doublewords.
            let area = |next: &mut dyn FnMut(u64) -> u64| {
                let format = [0, 1, 2, 0x13][next(4) as usize];
                (format, 8 * (1 + next(30)), 1 + next(150))
            };
            let (format, width, height) = area(&mut next);
            let mut links = [0, 1].map(|_| a_readback(format, width, height));
            let mut now = 100;
            for step in 0..400 {
                now += next(40);
                let what = if next(6) == 0 { next(9) } else { 100 };
                let most = if next(8) == 0 { 300 } else { 16 };
                let n = 1 + next(most) as usize;
                let restart = area(&mut next);
                let seen = [0, 1].map(|i| {
                    let (link, gs) = &mut links[i];
                    let one = |link: &mut Link| {
                        if i == 1 {
                            link.ahead = None;
                        }
                    };
                    let mut out = vec![0; n];
                    let mut value = [0; 16];
                    match what {
                        // The FIFO count, and a quadword taken by the EE itself.
                        0 => value = widen(link.read::<4>(VIF1_STAT, now, gs)),
                        1 => value = link.read::<16>(0x1000_5000, now, gs),
                        2 => {
                            link.write(VIF1_FBRST, 1u32.to_le_bytes(), now);
                            link.write(VIF1_STAT, VIF_FDR.to_le_bytes(), now);
                        }
                        3 => link.write(BUSDIR, ((n & 1) as u32).to_le_bytes(), now),
                        4 => link.write(GIF_CTRL, ((n as u32 & 1) << 3).to_le_bytes(), now),
                        5 => link.vif_end(now),
                        // DREQ without a step after it.
                        6 => {
                            one(link);
                            value[0] = u8::from(link.vif_dreq(now, gs));
                        }
                        // The end of a frame, and a savestate that is loaded again.
                        7 => {
                            let mut vu = ps2_vu::Vu::default();
                            let mut vif = ps2_vif::Vif::new(ps2_vif::VifUnit::Vif1);
                            let mut gif = ps2_gif::Gif::default();
                            link.home(now, &mut vu, &mut vif, &mut gif, gs, &mut None);
                            value[0] = vif.fifo_len;
                            let mut back = Link { mode: GfxMode::Inline, ..Link::new() };
                            let mut io = StateIo::save_into(Vec::new());
                            link.state(&mut io);
                            back.state(&mut StateIo::load(io.into_bytes()));
                            back.leave(now, &mut vu, &mut vif, &mut gif, gs, &mut None);
                            *link = back;
                        }
                        // Another transfer through PATH3.
                        8 => {
                            let (format, width, height) = restart;
                            link.write(BUSDIR, 0u32.to_le_bytes(), now);
                            let packet = [
                                4 | 1 << 15 | 1 << 60 | 0xE << 64,
                                u128::from(10 << 16 | format << 24) | 0x50 << 64,
                                0x51 << 64,
                                u128::from(width | height << 32) | 0x52 << 64,
                                1 | 0x53 << 64,
                            ];
                            for qw in packet {
                                link.gif_data(&qw.to_le_bytes(), now);
                            }
                            link.gif_end(now);
                            link.write(BUSDIR, 1u32.to_le_bytes(), now + 200);
                        }
                        _ => {
                            one(link);
                            value[0] = u8::from(link.vif_dreq(now, gs));
                            if value[0] != 0 {
                                one(link);
                                let got = link.reverse(&mut out, now, gs);
                                out.truncate(got);
                            }
                        }
                    }
                    (value, out)
                });
                assert_eq!(seen[0], seen[1], "{seed}: step {step}, {what}");
                if what == 8 {
                    now += 200;
                }
            }
            let ends = links.map(|(mut link, mut gs)| {
                let _ = link.join(now + 1, None, &mut gs);
                let pipe = link.pipe.expect("inline");
                (pipe.vif, pipe.gif, pipe.gs.gs.transfer)
            });
            assert_eq!(ends[0], ends[1], "{seed}");
        }
    }

    /// A state from before the graphics link was saved, loaded by a machine that has played.
    #[test]
    fn an_old_state_leaves_nothing_of_the_graphics_link() {
        const HEAD: usize = 16;
        let state = crate::Machine::new(crate::PowerOn::default(), false).save_state();
        let len = u64::from_le_bytes(state[8..HEAD].try_into().unwrap()) as usize;
        // Version 1 has the first 19 bytes of the section.
        let mut old = [&crate::SECTION[..], &1u32.to_le_bytes(), &19u64.to_le_bytes()].concat();
        old.extend_from_slice(&state[HEAD..HEAD + 19]);
        old.extend_from_slice(&state[HEAD + len..]);
        let mut fresh = crate::Machine::new(crate::PowerOn::default(), false);
        fresh.load_all(&old).expect("an old state loads");
        let mut played = crate::Machine::new(crate::PowerOn::default(), false);
        played.gfx.last_csr_read = 7;
        played.gfx.vif_added = 4;
        assert_ne!(played.save_state(), fresh.save_state());
        played.load_all(&old).expect("an old state loads");
        assert!(played.save_state() == fresh.save_state());
    }

    #[test]
    fn flusha_completes_when_gif_path3_is_masked() {
        let mut pipe = Pipe {
            vif: ps2_vif::Vif::new(ps2_vif::VifUnit::Vif1),
            vu: ps2_vu::Vu::new(ps2_vu::Unit::Vu1),
            ..Pipe::default()
        };
        // Mask PATH3 via VIF1_FIFO before pushing PATH3 data, then send FLUSHA + MSKPATH3(0).
        let msk_on = [0x0600_8000u32, 0, 0, 0].map(u32::to_le_bytes).concat();
        let flusha_and_unmask = [0x1300_0000u32, 0x0600_0000, 0, 0].map(u32::to_le_bytes).concat();
        let mut vif_half = Half::default();
        let mut gif_half = Half::default();
        Link::push(&mut vif_half, &msk_on, 0, 0);
        Link::push(&mut gif_half, &label(1), 16, 0);
        Link::push(&mut vif_half, &flusha_and_unmask, 32, 0);
        pipe.vif_in.append(&mut vif_half);
        pipe.gif_in.append(&mut gif_half);
        pipe.run_to(500);
        // FLUSHA must not deadlock on the masked PATH3 FIFO; MSKPATH3(0) must run and let PATH3 drain.
        assert!(!pipe.gif.arbiter.path3_masked);
        assert_eq!(pipe.vif.fifo_len, 0);
        assert_eq!(pipe.gif.fifo_len, 0);
        assert_eq!(pipe.gs.events.iter().map(|&(_, v)| v & 0xFF).collect::<Vec<_>>(), [1]);
    }

    #[test]
    fn vif1_stat_poll_skips_join_when_only_gif_path3_is_queued() {
        let mut link = Link { mode: GfxMode::Inline, ..Link::new() };
        link.pipe = Some(Box::new(Pipe {
            vif: ps2_vif::Vif::new(ps2_vif::VifUnit::Vif1),
            vu: ps2_vu::Vu::new(ps2_vu::Unit::Vu1),
            ..Pipe::default()
        }));
        link.away = true;
        let mut gs = ps2_gs::Gs::default();
        // Queue GIF PATH3 work while VIF1 and VU1 remain completely idle.
        assert_eq!(link.gif_data(&label(7), 100), 2);
        let joins_before = link.stats.joins;
        let stat = u32::from_le_bytes(link.read::<4>(VIF1_STAT, 300, &mut gs));
        assert_eq!(link.stats.joins, joins_before);
        assert_eq!(stat & VIF_STAT_BUSY, 0);
        // Queuing VIF1 data must still trigger a join on a fresh VIF1_STAT poll.
        assert_eq!(link.vif_data(&[0u8; 16], 320), 1);
        let _ = link.read::<4>(VIF1_STAT, 500, &mut gs);
        assert_eq!(link.stats.joins, joins_before + 1);
    }

    #[test]
    fn vu1_data_read_cache_avoids_repeated_joins_when_idle() {
        const VU1_DATA_BASE: u32 = 0x1100_C000;
        let mut link = Link { mode: GfxMode::Inline, ..Link::new() };
        let mut pipe = Pipe {
            vif: ps2_vif::Vif::new(ps2_vif::VifUnit::Vif1),
            vu: ps2_vu::Vu::new(ps2_vu::Unit::Vu1),
            ..Pipe::default()
        };
        pipe.vu.data[0x2000..0x2004].copy_from_slice(&0x1122_3344u32.to_le_bytes());
        pipe.vu.data[0x2010..0x2014].copy_from_slice(&0x5566_7788u32.to_le_bytes());
        link.pipe = Some(Box::new(pipe));
        link.away = true;
        let mut gs = ps2_gs::Gs::default();

        let joins_before = link.stats.joins;
        let a = u32::from_le_bytes(link.read::<4>(VU1_DATA_BASE + 0x2000, 100, &mut gs));
        let b = u32::from_le_bytes(link.read::<4>(VU1_DATA_BASE + 0x2010, 110, &mut gs));
        assert_eq!((a, b), (0x1122_3344, 0x5566_7788));
        assert_eq!(link.stats.joins, joins_before + 1);

        // A direct VU1 data write invalidates the cache so the next read sees the new word.
        link.write(VU1_DATA_BASE + 0x2010, 0xAABB_CCDDu32.to_le_bytes(), 120);
        let c = u32::from_le_bytes(link.read::<4>(VU1_DATA_BASE + 0x2010, 130, &mut gs));
        assert_eq!(c, 0xAABB_CCDD);
        assert_eq!(link.stats.joins, joins_before + 2);
    }

    #[test]
    fn gif_stat_poll_skips_join_for_complete_path3_packet_when_idle() {
        const GIF_STAT: u32 = 0x1000_3020;
        let mut link = Link { mode: GfxMode::Inline, ..Link::new() };
        link.pipe = Some(Box::new(Pipe {
            vif: ps2_vif::Vif::new(ps2_vif::VifUnit::Vif1),
            vu: ps2_vu::Vu::new(ps2_vu::Unit::Vu1),
            ..Pipe::default()
        }));
        link.away = true;
        link.gif_track_ok = true;
        let mut gs = ps2_gs::Gs::default();

        // Complete EOP=1 PACKED packet: GIF_STAT poll returns 0 without joining.
        let pkt = label(3);
        assert_eq!(link.gif_data(&pkt, 100), 2);
        let joins_before = link.stats.joins;
        let stat = u32::from_le_bytes(link.read::<4>(GIF_STAT, 300, &mut gs));
        assert_eq!(stat, 0);
        assert_eq!(link.stats.joins, joins_before);

        // Partial (mid-packet) transfer: GIF_STAT poll must join and report active PATH3.
        assert_eq!(link.gif_data(&pkt[..16], 320), 1);
        let stat_mid = u32::from_le_bytes(link.read::<4>(GIF_STAT, 500, &mut gs));
        assert_ne!(stat_mid & GIF_STAT_BUSY, 0);
        assert_eq!(link.stats.joins, joins_before + 1);

        // Finishing the packet restores idle tracking after the next idle reply.
        assert_eq!(link.gif_data(&pkt[16..], 520), 1);
        let stat_done = u32::from_le_bytes(link.read::<4>(GIF_STAT, 700, &mut gs));
        assert_eq!(stat_done, 0);
        assert_eq!(link.stats.joins, joins_before + 2);
        assert!(link.gif_track_ok);

        // Next complete EOP=1 packet skips joins again.
        assert_eq!(link.gif_data(&pkt, 720), 2);
        let stat_next = u32::from_le_bytes(link.read::<4>(GIF_STAT, 900, &mut gs));
        assert_eq!(stat_next, 0);
        assert_eq!(link.stats.joins, joins_before + 2);
    }

    #[test]
    fn watch_mode_sets_epoch_lag_and_settles_on_tight_or_csr_read() {
        let mut link = Link { mode: GfxMode::Inline, ..Link::new() };
        link.pipe = Some(Box::new(Pipe {
            vif: ps2_vif::Vif::new(ps2_vif::VifUnit::Vif1),
            vu: ps2_vu::Vu::new(ps2_vu::Unit::Vu1),
            ..Pipe::default()
        }));
        link.away = true;
        let mut vif = ps2_vif::Vif::new(ps2_vif::VifUnit::Vif1);
        let mut vu = ps2_vu::Vu::new(ps2_vu::Unit::Vu1);
        let mut gs = ps2_gs::Gs::default();

        // Tight mode caps in-flight batches at LAG.
        let mut now = EPOCH;
        for _ in 0..10 {
            link.gif_data(&label(1), now - 16);
            link.tick(now, WatchMode::Tight, &mut vif, &mut vu, &mut gs);
            now += EPOCH;
        }
        assert_eq!(link.in_flight, LAG);

        // FinishOnly mode allows up to FINISH_LAG batches in flight.
        for _ in 0..(FINISH_LAG + 4) {
            link.gif_data(&label(2), now - 16);
            link.tick(now, WatchMode::FinishOnly, &mut vif, &mut vu, &mut gs);
            now += EPOCH;
        }
        assert_eq!(link.in_flight, FINISH_LAG);

        // A CSR read immediately settles in-flight batches back down to LAG.
        link.csr_read(now, &mut gs);
        assert!(link.in_flight <= LAG);

        // Rebuild to FINISH_LAG, then switch to Tight: tick drains back to LAG.
        for _ in 0..FINISH_LAG {
            link.gif_data(&label(3), now - 16);
            link.tick(now, WatchMode::FinishOnly, &mut vif, &mut vu, &mut gs);
            now += EPOCH;
        }
        assert_eq!(link.in_flight, FINISH_LAG);
        link.gif_data(&label(4), now - 16);
        link.tick(now, WatchMode::Tight, &mut vif, &mut vu, &mut gs);
        assert_eq!(link.in_flight, LAG);

        // None mode allows up to FAR_LAG batches in flight.
        now += EPOCH;
        for _ in 0..(FAR_LAG + 4) {
            link.gif_data(&label(5), now - 16);
            link.tick(now, WatchMode::None, &mut vif, &mut vu, &mut gs);
            now += EPOCH;
        }
        assert_eq!(link.in_flight, FAR_LAG);
    }
}
