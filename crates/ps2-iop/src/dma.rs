//! I/O processor 13-channel DMA controller.
//!
//! Register map, channel layout, transfer modes, priority arbitration, and
//! interrupt rules are from ps2tek, "IOP DMA":
//! - Channels 0..=6 at `1F80_1080h + n * 10h` (`MDECin`, `MDECout`, `SIF2`,
//!   `CDVD`, `SPU1`, `PIO`, `OTC`).
//! - Channels 7..=12 at `1F80_1500h + (n - 7) * 10h` (`SPU2`, `DEV9`, `SIF0`,
//!   `SIF1`, `SIO2in`, `SIO2out`).
//! - Global registers: `DPCR` (`1F80_10F0h`), `DICR` (`1F80_10F4h`), `DPCR2`
//!   (`1F80_1570h`), `DICR2` (`1F80_1574h`), `DMACEN` (`1F80_1578h`),
//!   `DMACINTEN` (`1F80_157Ch`).
//!
//! Not known:
//! - Per-word DMA transfer timing in IOP cycles (`CYCLES_PER_WORD` is a guess;
//!   a hardware timing test would settle it).
//! - Reset values of `DPCR2`, `DMACEN`, and `DMACINTEN` (ps2tek gives `DPCR`'s
//!   reset values `0x0777_7777` in PS2 mode and `0x0765_4321` in PS1 mode, but
//!   not the new PS2 global registers).
//! - How `DICR.15` (bus error) is cleared by software (implemented as
//!   write-1-to-clear like bits 24..=30; a hardware test would settle it).

use forge_state::state_struct;
use ps2_types::Cycle;
use ps2_types::dma::{Direction, IopChannel};

use crate::{IopPeripherals, RAM_LEN};

/// Index of `DPCR` (`1F80_10F0h`) in `dma_control`.
pub const IDX_DPCR: usize = 0;
/// Index of `DICR` (`1F80_10F4h`) in `dma_control`.
pub const IDX_DICR: usize = 1;
/// Index of `DPCR2` (`1F80_1570h`) in `dma_control`.
pub const IDX_DPCR2: usize = 2;
/// Index of `DICR2` (`1F80_1574h`) in `dma_control`.
pub const IDX_DICR2: usize = 3;
/// Index of `DMACEN` (`1F80_1578h`) in `dma_control`.
pub const IDX_DMACEN: usize = 4;
/// Index of `DMACINTEN` (`1F80_157Ch`) in `dma_control`.
pub const IDX_DMACINTEN: usize = 5;

/// Initial `DPCR` value on PS2 reset (ps2tek, "IOP DMA").
pub const DPCR_RESET_PS2: u32 = 0x0777_7777;
/// Initial `DPCR` value on PS1 reset (ps2tek, "IOP DMA").
pub const DPCR_RESET_PS1: u32 = 0x0765_4321;

/// Guess for IOP cycles per DMA word transferred.
///
/// Not known: ps2tek does not state per-channel IOP DMA throughput. A hardware
/// timing test measuring DMA duration against an IOP timer would settle it.
pub const CYCLES_PER_WORD: u64 = 1;

/// `CHCR` bit 0: transfer direction (`0` = to RAM, `1` = from RAM).
pub const CHCR_FROM_RAM: u32 = 1;
/// `CHCR` bit 1: `MADR` step (`0` = `+4`, `1` = `-4`).
pub const CHCR_DECR: u32 = 1 << 1;
/// `CHCR` bit 8: chopping (burst) / hang (slice) / transfer header words
/// (linked-list & chain).
pub const CHCR_TAG_HEADER: u32 = 1 << 8;
/// `CHCR` bits 9..=10: transfer mode shift.
pub const CHCR_MODE_SHIFT: u32 = 9;
/// `CHCR` bit 24: start / busy.
pub const CHCR_START: u32 = 1 << 24;
/// `CHCR` bit 28: force start without waiting for DREQ.
pub const CHCR_FORCE: u32 = 1 << 28;
/// `CHCR` bit 29: pause in forced burst / keep bit 28 set in other modes.
pub const CHCR_PAUSE_OR_KEEP_FORCE: u32 = 1 << 29;
/// `CHCR` bit 30: PS2 `SIF1` chain-mode selector when paired with mode 1 +
/// `CHCR_TAG_HEADER` (`0x4100_0300` vs `SIO2` slice `0x4100_0200`).
pub const CHCR_CHAIN_BIT30: u32 = 1 << 30;

/// `DICR` bit 15: bus error flag.
pub const DICR_BUS_ERR: u32 = 1 << 15;
/// `DICR` bit 23: master channel interrupt enable.
pub const DICR_MASTER_EN: u32 = 1 << 23;
/// `DICR` bits 24..=30: channels 0..=6 interrupt flags (W1C).
pub const DICR_FLAGS_MASK: u32 = 0x7F00_0000;
/// `DICR` bit 31: computed master interrupt flag.
pub const DICR_MASTER_FLAG: u32 = 1 << 31;

/// `DICR2` bits 0..=12: IQE bits; only channels 4 (SPU1), 9 (SIF0), and 10
/// (SIF1) can be set (ps2tek, "IOP DMA").
pub const DICR2_IQE_MASK: u32 = (1 << 4) | (1 << 9) | (1 << 10);
/// `DICR2` bits 16..=21: channels 7..=12 interrupt mask.
pub const DICR2_MASK_BITS: u32 = 0x003F_0000;
/// `DICR2` bits 24..=29: channels 7..=12 interrupt flags (W1C).
pub const DICR2_FLAGS_MASK: u32 = 0x3F00_0000;

/// `DMACEN` bit 0: global DMA transfer enable.
pub const DMACEN_ENABLE: u32 = 1;
/// `DMACINTEN` bit 0: global channel interrupt enable.
pub const DMACINTEN_ENABLE: u32 = 1;
/// `DMACINTEN` bit 1: when set, IRQ 3 is never sent to INTC.
pub const DMACINTEN_SUPPRESS_IRQ: u32 = 1 << 1;

/// All 13 IOP DMA channels, indexed by channel number.
pub const ALL_CHANNELS: [IopChannel; 13] = [
    IopChannel::MdecIn,
    IopChannel::MdecOut,
    IopChannel::Sif2,
    IopChannel::Cdvd,
    IopChannel::Spu2Core0,
    IopChannel::Pio,
    IopChannel::Otc,
    IopChannel::Spu2Core1,
    IopChannel::Dev9,
    IopChannel::Sif0,
    IopChannel::Sif1,
    IopChannel::Sio2In,
    IopChannel::Sio2Out,
];

/// A single IOP DMA channel's registers (`MADR`, `BCR`, `CHCR`, `TADR`) and
/// in-flight transfer state for backpressure-safe execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs, reason = "madr, bcr, chcr, tadr are the hardware register names")]
pub struct Channel {
    pub madr: u32,
    pub bcr: u32,
    pub chcr: u32,
    pub tadr: u32,
    /// Words remaining in the current burst, slice, linked-list packet, or chain tag.
    pub words_remaining: u32,
    /// Buffered tag/header words for linked-list or chain mode (up to 4 words).
    pub header_words: [u32; 4],
    /// Next index to read/write in `header_words` (`0..=header_len`).
    pub header_pos: u8,
    /// Number of active words in `header_words` (`0..=4`).
    pub header_len: u8,
    /// Whether the channel must fetch its next chain or linked-list tag before data.
    pub need_tag: bool,
    /// Whether the current tag marks the end of the transfer.
    pub tag_end: bool,
    /// Whether the current chain tag has bit 30 (IRQ / IQE) set.
    pub tag_irq: bool,
}

state_struct!(Channel {
    madr,
    bcr,
    chcr,
    tadr,
    words_remaining,
    header_words,
    header_pos,
    header_len,
    need_tag,
    tag_end,
    tag_irq,
});

impl Channel {
    /// Returns the effective 2-bit transfer mode from `CHCR`.
    ///
    /// On PS2 hardware, `SIFMAN` arms `SIF1` (`1F80_1538h`) in destination-chain
    /// mode using `CHCR = 0x4100_0300` (raw mode 1 with `CHCR_TAG_HEADER` and
    /// `CHCR_CHAIN_BIT30`), whereas `SIO2` uses `0x4100_0200` (slice mode, bit 8
    /// clear) and PS1 software without bit 30 treats mode 1 + bit 8 as a hang.
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> u32 {
        let raw = (self.chcr >> CHCR_MODE_SHIFT) & 3;
        if raw == 1 && (self.chcr & CHCR_TAG_HEADER) != 0 && (self.chcr & CHCR_CHAIN_BIT30) != 0 {
            3
        } else {
            raw
        }
    }

    /// Returns whether the channel's `start/busy` bit (`CHCR.24`) is set.
    #[inline]
    #[must_use]
    pub const fn is_busy(&self) -> bool {
        (self.chcr & CHCR_START) != 0
    }

    /// Reads one of the channel's four 32-bit registers (`+0h`, `+4h`, `+8h`, `+Ch`).
    #[inline]
    #[must_use]
    pub const fn read32(&self, reg_offset: u32) -> u32 {
        match reg_offset {
            0x0 => self.madr & 0x00FF_FFFF,
            0x4 => self.bcr,
            0x8 => self.chcr,
            0xC => self.tadr & 0x00FF_FFFF,
            _ => 0,
        }
    }

    /// Writes one of the channel's four 32-bit registers (`+0h`, `+4h`, `+8h`, `+Ch`).
    pub fn write32(&mut self, reg_offset: u32, value: u32) {
        match reg_offset {
            0x0 => self.madr = value & 0x00FF_FFFF,
            0x4 => self.bcr = value,
            0x8 => {
                let was_busy = self.is_busy();
                self.chcr = value;
                if self.is_busy() && !was_busy {
                    self.begin_transfer();
                } else if !self.is_busy() {
                    self.clear_transfer_state();
                }
            }
            0xC => self.tadr = value & 0x00FF_FFFF,
            _ => {}
        }
    }

    /// Initializes internal transfer counters when `CHCR.24` transitions `0 -> 1`.
    fn begin_transfer(&mut self) {
        self.header_words = [0; 4];
        self.header_pos = 0;
        self.header_len = 0;
        self.tag_irq = false;
        match self.mode() {
            0 => {
                // Burst mode: low 16 bits of BCR are word count (0 = 0x10000).
                let bs = self.bcr & 0xFFFF;
                self.words_remaining = if bs == 0 { 0x1_0000 } else { bs };
                self.need_tag = false;
                self.tag_end = true;
            }
            1 => {
                // Slice mode: low 16 bits = block size, high 16 bits = block count.
                let bs = self.bcr & 0xFFFF;
                let ba = (self.bcr >> 16) & 0xFFFF;
                self.words_remaining = if ba == 0 {
                    0
                } else if bs == 0 {
                    0x1_0000
                } else {
                    bs
                };
                self.need_tag = false;
                self.tag_end = false;
            }
            2 | 3 => {
                // Linked-list (2) and Chain (3) modes start by reading a tag.
                self.words_remaining = 0;
                self.need_tag = true;
                self.tag_end = false;
            }
            _ => unreachable!(),
        }
    }

    /// Clears in-flight transfer state when a channel stops.
    fn clear_transfer_state(&mut self) {
        self.words_remaining = 0;
        self.header_pos = 0;
        self.header_len = 0;
        self.need_tag = false;
        self.tag_end = false;
        self.tag_irq = false;
    }
}

/// Returns the default `dma_control` array on power-on reset.
///
/// `DPCR` uses the documented reset value (`0x0777_7777` in PS2 mode,
/// `0x0765_4321` in PS1 mode; ps2tek, "IOP DMA"). Reset values of `DPCR2`,
/// `DMACEN`, and `DMACINTEN` are not stated in ps2tek; `DPCR2` starts disabled
/// (`0`), while `DMACEN` and `DMACINTEN` default to `1` so PS1 software that
/// does not touch PS2-only registers still functions (a hardware test reading
/// those registers after reset would settle their exact power-on values).
#[must_use]
pub const fn reset_control(ps1_mode: bool) -> [u32; 6] {
    [
        if ps1_mode { DPCR_RESET_PS1 } else { DPCR_RESET_PS2 },
        0,
        0,
        0,
        DMACEN_ENABLE,
        DMACINTEN_ENABLE,
    ]
}

/// Returns whether channel `idx` (`0..13`) is enabled in `DPCR` / `DPCR2`.
#[inline]
#[must_use]
pub const fn channel_enabled(dma_control: &[u32; 6], idx: usize) -> bool {
    if idx < 7 {
        let shift = idx * 4 + 3;
        ((dma_control[IDX_DPCR] >> shift) & 1) != 0
    } else if idx < 13 {
        let shift = (idx - 7) * 4 + 3;
        ((dma_control[IDX_DPCR2] >> shift) & 1) != 0
    } else {
        false
    }
}

/// Returns the 3-bit priority (`0` = highest, `7` = lowest) for channel `idx`.
#[inline]
#[must_use]
pub const fn channel_priority(dma_control: &[u32; 6], idx: usize) -> u8 {
    if idx < 7 {
        ((dma_control[IDX_DPCR] >> (idx * 4)) & 7) as u8
    } else {
        ((dma_control[IDX_DPCR2] >> ((idx - 7) * 4)) & 7) as u8
    }
}

/// Recomputes `DICR.31` from `DICR`, `DICR2`, and `DMACINTEN`, returning
/// `true` when `DICR.31` rises `0 -> 1` and `DMACINTEN.1 == 0` (which raises
/// `IopIrq::Dma`).
pub fn recompute_master_irq(dma_control: &mut [u32; 6], dma_irq_prev: &mut bool) -> bool {
    let bus_err = (dma_control[IDX_DICR] & DICR_BUS_ERR) != 0;
    let global_en = (dma_control[IDX_DMACINTEN] & DMACINTEN_ENABLE) != 0;
    let master_en = (dma_control[IDX_DICR] & DICR_MASTER_EN) != 0;
    let any_flag = (dma_control[IDX_DICR] & DICR_FLAGS_MASK) != 0
        || (dma_control[IDX_DICR2] & DICR2_FLAGS_MASK) != 0;
    let master = bus_err || (global_en && master_en && any_flag);
    if master {
        dma_control[IDX_DICR] |= DICR_MASTER_FLAG;
    } else {
        dma_control[IDX_DICR] &= !DICR_MASTER_FLAG;
    }
    let suppressed = (dma_control[IDX_DMACINTEN] & DMACINTEN_SUPPRESS_IRQ) != 0;
    let rising = master && !*dma_irq_prev;
    *dma_irq_prev = master;
    rising && !suppressed
}

/// Writes `DICR` (`1F80_10F4h`), returning whether `IopIrq::Dma` should rise.
pub fn write_dicr(dma_control: &mut [u32; 6], dma_irq_prev: &mut bool, value: u32) -> bool {
    let old = dma_control[IDX_DICR];
    // Bits 0..=6 (slice/LL IRQ mode) and 16..=23 (masks + master enable) are writable.
    let writable = value & 0x00FF_007F;
    // Bits 24..=30 are W1C; bit 15 (bus error) also treated as W1C (exact clear
    // mechanism not stated in ps2tek).
    let w1c = DICR_FLAGS_MASK | DICR_BUS_ERR;
    let cleared = old & w1c & !(value & w1c);
    dma_control[IDX_DICR] = writable | cleared;
    recompute_master_irq(dma_control, dma_irq_prev)
}

/// Writes `DICR2` (`1F80_1574h`), returning whether `IopIrq::Dma` should rise.
pub fn write_dicr2(dma_control: &mut [u32; 6], dma_irq_prev: &mut bool, value: u32) -> bool {
    let old = dma_control[IDX_DICR2];
    let iqe = value & DICR2_IQE_MASK;
    let masks = value & DICR2_MASK_BITS;
    let flags = (old & DICR2_FLAGS_MASK) & !(value & DICR2_FLAGS_MASK);
    dma_control[IDX_DICR2] = iqe | masks | flags;
    recompute_master_irq(dma_control, dma_irq_prev)
}

/// Writes `DMACEN` (`1F80_1578h`).
#[inline]
pub fn write_dmacen(dma_control: &mut [u32; 6], value: u32) {
    dma_control[IDX_DMACEN] = value & DMACEN_ENABLE;
}

/// Writes `DMACINTEN` (`1F80_157Ch`), returning whether `IopIrq::Dma` should rise.
pub fn write_dmacinten(dma_control: &mut [u32; 6], dma_irq_prev: &mut bool, value: u32) -> bool {
    dma_control[IDX_DMACINTEN] = value & (DMACINTEN_ENABLE | DMACINTEN_SUPPRESS_IRQ);
    recompute_master_irq(dma_control, dma_irq_prev)
}

/// Raises channel `idx`'s completion interrupt flag in `DICR`/`DICR2` only if
/// its channel mask bit is set (or unconditionally when `ignore_mask` is true,
/// as for `DICR2` IQE tag interrupts per ps2tek, "IOP DMA").
fn raise_channel_flag(
    dma_control: &mut [u32; 6],
    dma_irq_prev: &mut bool,
    idx: usize,
    ignore_mask: bool,
) -> bool {
    if idx < 7 {
        let mask_bit = 1u32 << (16 + idx);
        let flag_bit = 1u32 << (24 + idx);
        if ignore_mask || (dma_control[IDX_DICR] & mask_bit) != 0 {
            dma_control[IDX_DICR] |= flag_bit;
        }
    } else if idx < 13 {
        let sub = idx - 7;
        let mask_bit = 1u32 << (16 + sub);
        let flag_bit = 1u32 << (24 + sub);
        if ignore_mask || (dma_control[IDX_DICR2] & mask_bit) != 0 {
            dma_control[IDX_DICR2] |= flag_bit;
        }
    }
    recompute_master_irq(dma_control, dma_irq_prev)
}

/// Outcome of stepping the IOP DMA controller over a word budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepOutcome {
    /// Whether `IopIrq::Dma` should be raised in the interrupt controller.
    pub raise_irq: bool,
    /// Whether any channel moved words, advanced a tag, or finished/faulted.
    pub progressed: bool,
}

/// Raises `DICR.15` (bus error) and halts `ch`.
fn raise_bus_error(ch: &mut Channel, dma_control: &mut [u32; 6], dma_irq_prev: &mut bool) -> bool {
    ch.chcr &= !(CHCR_START | CHCR_FORCE);
    ch.clear_transfer_state();
    dma_control[IDX_DICR] |= DICR_BUS_ERR;
    recompute_master_irq(dma_control, dma_irq_prev)
}

/// Returns whether any enabled channel is currently busy (`CHCR.24 == 1`) and
/// not permanently hung/paused.
#[must_use]
pub fn any_channel_active(channels: &[Channel; 13], dma_control: &[u32; 6]) -> bool {
    if (dma_control[IDX_DMACEN] & DMACEN_ENABLE) == 0 {
        return false;
    }
    for (idx, ch) in channels.iter().enumerate() {
        if ch.is_busy() && channel_enabled(dma_control, idx) && !is_channel_halted(ch) {
            return true;
        }
    }
    false
}

/// Returns whether any enabled, busy, non-halted channel is currently ready to
/// transfer (memory-only OTC, forced burst, or its peripheral `dreq` is true).
#[inline]
#[must_use]
pub fn any_channel_ready(
    channels: &[Channel; 13],
    dma_control: &[u32; 6],
    mut dreq: impl FnMut(IopChannel) -> bool,
) -> bool {
    if (dma_control[IDX_DMACEN] & DMACEN_ENABLE) == 0 {
        return false;
    }
    for (idx, ch) in channels.iter().enumerate() {
        if ch.is_busy() && channel_enabled(dma_control, idx) && !is_channel_halted(ch) {
            let forced = (ch.chcr & CHCR_FORCE) != 0;
            if idx == (IopChannel::Otc as usize) || forced || dreq(ALL_CHANNELS[idx]) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when `ch` is paused (forced burst with bit 29) or hung
/// (slice mode with bit 8, per ps2tek "IOP DMA").
#[inline]
const fn is_channel_halted(ch: &Channel) -> bool {
    let mode = ch.mode();
    if mode == 1 && (ch.chcr & CHCR_TAG_HEADER) != 0 {
        return true;
    }
    if mode == 0 && (ch.chcr & CHCR_FORCE) != 0 && (ch.chcr & CHCR_PAUSE_OR_KEEP_FORCE) != 0 {
        return true;
    }
    false
}

/// Picks the highest-priority enabled, busy, ready channel not in `skipped_mask`.
///
/// Per ps2tek, "IOP DMA": lower priority number (0..=7) wins; ties are broken
/// by higher channel number.
fn select_ready_channel<P: IopPeripherals>(
    channels: &[Channel; 13],
    dma_control: &[u32; 6],
    periph: &mut P,
    now: Cycle,
    skipped_mask: u16,
) -> Option<usize> {
    let mut best: Option<(usize, u8)> = None;
    for (idx, ch) in channels.iter().enumerate() {
        if (skipped_mask & (1 << idx)) != 0
            || !ch.is_busy()
            || !channel_enabled(dma_control, idx)
            || is_channel_halted(ch)
        {
            continue;
        }
        let forced = (ch.chcr & CHCR_FORCE) != 0;
        let ready =
            idx == (IopChannel::Otc as usize) || forced || periph.dma_dreq(ALL_CHANNELS[idx], now);
        if !ready {
            continue;
        }
        let prio = channel_priority(dma_control, idx);
        match best {
            None => best = Some((idx, prio)),
            Some((best_idx, best_prio)) => {
                if prio < best_prio || (prio == best_prio && idx > best_idx) {
                    best = Some((idx, prio));
                }
            }
        }
    }
    best.map(|(idx, _)| idx)
}

#[inline]
fn ram_read32(ram: &[u8], addr: u32) -> Option<u32> {
    let a = (addr & !3) as usize;
    let slice = a.checked_add(4).and_then(|end| ram.get(a..end))?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn ram_write32(ram: &mut [u8], dirty_pages: &mut [u64; 8], addr: u32, value: u32) -> bool {
    let a = (addr & !3) as usize;
    let Some(slice) = a.checked_add(4).and_then(|end| ram.get_mut(a..end)) else {
        return false;
    };
    slice.copy_from_slice(&value.to_le_bytes());
    let page = (a >> 12) & 511;
    dirty_pages[page >> 6] |= 1u64 << (page & 63);
    true
}

/// Steps active IOP DMA transfers for up to `max_words` 32-bit words,
/// returning whether `IopIrq::Dma` rose and whether any channel made progress.
#[allow(clippy::too_many_arguments)]
pub fn step_dma<P: IopPeripherals>(
    channels: &mut [Channel; 13],
    dma_control: &mut [u32; 6],
    dma_irq_prev: &mut bool,
    ram: &mut [u8],
    dirty_pages: &mut [u64; 8],
    periph: &mut P,
    now: Cycle,
    mut max_words: u64,
) -> StepOutcome {
    if (dma_control[IDX_DMACEN] & DMACEN_ENABLE) == 0 || max_words == 0 {
        return StepOutcome::default();
    }

    let mut outcome = StepOutcome::default();
    let mut skipped: u16 = 0;
    while max_words > 0 {
        let Some(idx) = select_ready_channel(channels, dma_control, periph, now, skipped) else {
            break;
        };
        let before = channels[idx];
        let (moved, irq) = step_single_channel(
            idx,
            &mut channels[idx],
            dma_control,
            dma_irq_prev,
            ram,
            dirty_pages,
            periph,
            now,
            max_words,
        );
        outcome.raise_irq |= irq;
        let ch_progressed = moved > 0 || channels[idx] != before;
        if ch_progressed {
            outcome.progressed = true;
            // Count at least 1 budget unit on state-advancing 0-word tag steps
            // so degenerate chains cannot loop without bound.
            max_words = max_words.saturating_sub(moved.max(1));
        } else if channels[idx].is_busy() {
            // Skip this stalled channel (for example, a bidirectional FIFO full
            // in the requested direction) so lower-priority ready channels run.
            skipped |= 1 << idx;
        }
    }
    outcome
}

/// Advances a single channel by up to `budget` words, returning `(words_moved, raise_irq)`.
#[allow(clippy::too_many_arguments)]
fn step_single_channel<P: IopPeripherals>(
    idx: usize,
    ch: &mut Channel,
    dma_control: &mut [u32; 6],
    dma_irq_prev: &mut bool,
    ram: &mut [u8],
    dirty_pages: &mut [u64; 8],
    periph: &mut P,
    now: Cycle,
    budget: u64,
) -> (u64, bool) {
    if idx == (IopChannel::Otc as usize) {
        return step_otc(idx, ch, dma_control, dma_irq_prev, ram, dirty_pages, budget);
    }

    match ch.mode() {
        0 => step_burst(idx, ch, dma_control, dma_irq_prev, ram, dirty_pages, periph, now, budget),
        1 => step_slice(idx, ch, dma_control, dma_irq_prev, ram, dirty_pages, periph, now, budget),
        2 => step_linked_list(
            idx,
            ch,
            dma_control,
            dma_irq_prev,
            ram,
            dirty_pages,
            periph,
            now,
            budget,
        ),
        3 => step_chain(idx, ch, dma_control, dma_irq_prev, ram, dirty_pages, periph, now, budget),
        _ => unreachable!(),
    }
}

/// Channel 6 (OTC): writes an ordering table in descending RAM order.
fn step_otc(
    idx: usize,
    ch: &mut Channel,
    dma_control: &mut [u32; 6],
    dma_irq_prev: &mut bool,
    ram: &mut [u8],
    dirty_pages: &mut [u64; 8],
    budget: u64,
) -> (u64, bool) {
    let step_bytes: i32 = if (ch.chcr & CHCR_DECR) != 0 { -4 } else { 4 };
    let count = u64::from(ch.words_remaining).min(budget);
    let mut moved = 0u64;
    while moved < count {
        if ((ch.madr & !3) as usize).checked_add(4).is_none_or(|end| end > RAM_LEN) {
            return (moved, raise_bus_error(ch, dma_control, dma_irq_prev));
        }
        let next_madr = ch.madr.wrapping_add_signed(step_bytes) & 0x00FF_FFFF;
        let val = if ch.words_remaining == 1 { 0x00FF_FFFF } else { next_madr & 0x001F_FFFF };
        if !ram_write32(ram, dirty_pages, ch.madr, val) {
            return (moved, raise_bus_error(ch, dma_control, dma_irq_prev));
        }
        ch.madr = next_madr;
        ch.words_remaining -= 1;
        moved += 1;
    }
    if ch.words_remaining == 0 {
        ch.chcr &= !(CHCR_START | CHCR_FORCE);
        ch.clear_transfer_state();
        let irq = raise_channel_flag(dma_control, dma_irq_prev, idx, false);
        return (moved, irq);
    }
    (moved, false)
}

/// Transfers up to `count` words between RAM at `ch.madr` and `periph`,
/// returning `(words_moved, bus_error_raised)`.
#[allow(clippy::too_many_arguments)]
fn transfer_ram_chunk<P: IopPeripherals>(
    channel: IopChannel,
    ch: &mut Channel,
    dma_control: &mut [u32; 6],
    dma_irq_prev: &mut bool,
    ram: &mut [u8],
    dirty_pages: &mut [u64; 8],
    periph: &mut P,
    now: Cycle,
    count: usize,
) -> (usize, bool) {
    let dir = if (ch.chcr & CHCR_FROM_RAM) != 0 { Direction::ToPeer } else { Direction::FromPeer };
    let step_bytes: i32 = if (ch.chcr & CHCR_DECR) != 0 { -4 } else { 4 };
    let mut buf = [0u32; 32];
    let n = count.min(buf.len());

    match dir {
        Direction::ToPeer => {
            let mut addr = ch.madr;
            for slot in &mut buf[..n] {
                let Some(word) = ram_read32(ram, addr) else {
                    return (0, raise_bus_error(ch, dma_control, dma_irq_prev));
                };
                *slot = word;
                addr = addr.wrapping_add_signed(step_bytes) & 0x00FF_FFFF;
            }
            let moved = periph.dma_transfer_words(channel, Direction::ToPeer, &mut buf[..n], now);
            for _ in 0..moved {
                ch.madr = ch.madr.wrapping_add_signed(step_bytes) & 0x00FF_FFFF;
            }
            ch.words_remaining -= moved as u32;
            (moved, false)
        }
        Direction::FromPeer => {
            let moved = periph.dma_transfer_words(channel, Direction::FromPeer, &mut buf[..n], now);
            let mut written = 0usize;
            for &word in &buf[..moved] {
                if !ram_write32(ram, dirty_pages, ch.madr, word) {
                    return (written, raise_bus_error(ch, dma_control, dma_irq_prev));
                }
                ch.madr = ch.madr.wrapping_add_signed(step_bytes) & 0x00FF_FFFF;
                ch.words_remaining -= 1;
                written += 1;
            }
            (written, false)
        }
    }
}

/// Mode 0: Burst transfer.
#[allow(clippy::too_many_arguments)]
fn step_burst<P: IopPeripherals>(
    idx: usize,
    ch: &mut Channel,
    dma_control: &mut [u32; 6],
    dma_irq_prev: &mut bool,
    ram: &mut [u8],
    dirty_pages: &mut [u64; 8],
    periph: &mut P,
    now: Cycle,
    budget: u64,
) -> (u64, bool) {
    let channel = ALL_CHANNELS[idx];
    let count = u64::from(ch.words_remaining).min(budget) as usize;
    let (moved, err_irq) = transfer_ram_chunk(
        channel,
        ch,
        dma_control,
        dma_irq_prev,
        ram,
        dirty_pages,
        periph,
        now,
        count,
    );
    if err_irq || !ch.is_busy() {
        return (moved as u64, err_irq);
    }
    if ch.words_remaining == 0 {
        ch.chcr &= !(CHCR_START | CHCR_FORCE);
        ch.clear_transfer_state();
        periph.dma_end(channel, now);
        let irq = raise_channel_flag(dma_control, dma_irq_prev, idx, false);
        return (moved as u64, irq);
    }
    (moved as u64, false)
}

/// Mode 1: Slice transfer (`BCR` block size x block count).
#[allow(clippy::too_many_arguments)]
fn step_slice<P: IopPeripherals>(
    idx: usize,
    ch: &mut Channel,
    dma_control: &mut [u32; 6],
    dma_irq_prev: &mut bool,
    ram: &mut [u8],
    dirty_pages: &mut [u64; 8],
    periph: &mut P,
    now: Cycle,
    budget: u64,
) -> (u64, bool) {
    let channel = ALL_CHANNELS[idx];
    if ch.words_remaining == 0 {
        ch.chcr &= !(CHCR_START | CHCR_FORCE);
        ch.clear_transfer_state();
        periph.dma_end(channel, now);
        let irq = raise_channel_flag(dma_control, dma_irq_prev, idx, false);
        return (0, irq);
    }
    let count = u64::from(ch.words_remaining).min(budget) as usize;
    let (moved, err_irq) = transfer_ram_chunk(
        channel,
        ch,
        dma_control,
        dma_irq_prev,
        ram,
        dirty_pages,
        periph,
        now,
        count,
    );
    if err_irq || !ch.is_busy() {
        return (moved as u64, err_irq);
    }
    if ch.words_remaining == 0 {
        if (ch.chcr & CHCR_PAUSE_OR_KEEP_FORCE) == 0 {
            ch.chcr &= !CHCR_FORCE;
        }
        let bs = ch.bcr & 0xFFFF;
        let ba = ((ch.bcr >> 16) & 0xFFFF).saturating_sub(1);
        ch.bcr = (ba << 16) | bs;
        if ba == 0 {
            ch.chcr &= !(CHCR_START | CHCR_FORCE);
            ch.clear_transfer_state();
            periph.dma_end(channel, now);
            let irq = raise_channel_flag(dma_control, dma_irq_prev, idx, false);
            return (moved as u64, irq);
        }
        ch.words_remaining = if bs == 0 { 0x1_0000 } else { bs };
        if idx < 7 && (dma_control[IDX_DICR] & (1 << idx)) != 0 {
            let irq = raise_channel_flag(dma_control, dma_irq_prev, idx, false);
            return (moved as u64, irq);
        }
    }
    (moved as u64, false)
}

/// Mode 2: Linked-list transfer (from RAM to peer).
#[allow(clippy::too_many_arguments)]
fn step_linked_list<P: IopPeripherals>(
    idx: usize,
    ch: &mut Channel,
    dma_control: &mut [u32; 6],
    dma_irq_prev: &mut bool,
    ram: &mut [u8],
    dirty_pages: &mut [u64; 8],
    periph: &mut P,
    now: Cycle,
    budget: u64,
) -> (u64, bool) {
    let channel = ALL_CHANNELS[idx];
    if ch.need_tag {
        let Some(header) = ram_read32(ram, ch.madr) else {
            return (0, raise_bus_error(ch, dma_control, dma_irq_prev));
        };
        let count = header >> 24;
        let next_addr = header & 0x00FF_FFFF;
        ch.tag_end = (next_addr & 0x0080_0000) != 0 || next_addr == 0x00FF_FFFF;
        // Stash `next_addr` in header_words[3] while transferring optional header word.
        ch.header_words[3] = next_addr;
        ch.madr = ch.madr.wrapping_add(4) & 0x00FF_FFFF;
        ch.words_remaining = count;
        if (ch.chcr & CHCR_TAG_HEADER) != 0 {
            ch.header_words[0] = header;
            ch.header_pos = 0;
            ch.header_len = 1;
        } else {
            ch.header_pos = 0;
            ch.header_len = 0;
        }
        ch.need_tag = false;
    }

    let mut total_moved = 0u64;
    if ch.header_pos < ch.header_len {
        let rem = (ch.header_len - ch.header_pos) as usize;
        let n = rem.min(budget as usize);
        let start = ch.header_pos as usize;
        let moved = periph.dma_transfer_words(
            channel,
            Direction::ToPeer,
            &mut ch.header_words[start..start + n],
            now,
        );
        ch.header_pos += moved as u8;
        total_moved += moved as u64;
        if moved == 0 {
            return (total_moved, false);
        }
    }

    if ch.header_pos == ch.header_len && ch.words_remaining > 0 && total_moved < budget {
        let count = u64::from(ch.words_remaining).min(budget - total_moved) as usize;
        let (moved, err_irq) = transfer_ram_chunk(
            channel,
            ch,
            dma_control,
            dma_irq_prev,
            ram,
            dirty_pages,
            periph,
            now,
            count,
        );
        total_moved += moved as u64;
        if err_irq || !ch.is_busy() {
            return (total_moved, err_irq);
        }
    }

    if ch.header_pos == ch.header_len && ch.words_remaining == 0 {
        let mut irq = false;
        if ch.tag_end {
            ch.chcr &= !(CHCR_START | CHCR_FORCE);
            ch.clear_transfer_state();
            periph.dma_end(channel, now);
            irq |= raise_channel_flag(dma_control, dma_irq_prev, idx, false);
        } else {
            if idx < 7 && (dma_control[IDX_DICR] & (1 << idx)) != 0 {
                irq |= raise_channel_flag(dma_control, dma_irq_prev, idx, false);
            }
            ch.madr = ch.header_words[3];
            ch.need_tag = true;
        }
        return (total_moved, irq);
    }

    (total_moved, false)
}

/// Mode 3: Chain mode (SIF0, SIF1, SPU1; ps2tek, "Chain Mode Tag Format").
#[allow(clippy::too_many_arguments)]
fn step_chain<P: IopPeripherals>(
    idx: usize,
    ch: &mut Channel,
    dma_control: &mut [u32; 6],
    dma_irq_prev: &mut bool,
    ram: &mut [u8],
    dirty_pages: &mut [u64; 8],
    periph: &mut P,
    now: Cycle,
    budget: u64,
) -> (u64, bool) {
    let channel = ALL_CHANNELS[idx];
    let from_ram = (ch.chcr & CHCR_FROM_RAM) != 0;
    let mut total_moved = 0u64;

    if from_ram {
        // Source chain mode (e.g., SIF0 IOP -> EE): read 2- or 4-word tag from TADR.
        if ch.need_tag {
            let Some(w0) = ram_read32(ram, ch.tadr) else {
                return (0, raise_bus_error(ch, dma_control, dma_irq_prev));
            };
            let Some(w1) = ram_read32(ram, ch.tadr.wrapping_add(4)) else {
                return (0, raise_bus_error(ch, dma_control, dma_irq_prev));
            };
            ch.madr = w0 & 0x00FF_FFFF;
            ch.tag_irq = (w0 & (1 << 30)) != 0;
            ch.tag_end = (w0 & (1 << 31)) != 0;
            let raw_words = w1 & 0x00FF_FFFF;
            // SIF0 transfers 128-bit (4-word) quadwords to EE DMAC channel 5.
            ch.words_remaining =
                if channel == IopChannel::Sif0 { raw_words.next_multiple_of(4) } else { raw_words };

            if (ch.chcr & CHCR_TAG_HEADER) != 0 {
                // ps2tek, "IOP DMA": if CHCR.8 is set, transfer the tag words
                // at TADR + 8..+12 before the payload. On SIF0, EE DMAC ch 5
                // consumes a full 4-word (128-bit) quadword for the EE DMAtag.
                let Some(h0) = ram_read32(ram, ch.tadr.wrapping_add(8)) else {
                    return (0, raise_bus_error(ch, dma_control, dma_irq_prev));
                };
                let Some(h1) = ram_read32(ram, ch.tadr.wrapping_add(12)) else {
                    return (0, raise_bus_error(ch, dma_control, dma_irq_prev));
                };
                ch.header_words = [h0, h1, 0, 0];
                ch.header_pos = 0;
                ch.header_len = if channel == IopChannel::Sif0 { 4 } else { 2 };
                ch.tadr = ch.tadr.wrapping_add(16) & 0x00FF_FFFF;
            } else {
                ch.header_pos = 0;
                ch.header_len = 0;
                ch.tadr = ch.tadr.wrapping_add(8) & 0x00FF_FFFF;
            }
            ch.need_tag = false;
        }

        // First send any optional 2-word tag header (`TADR + 8`).
        if ch.header_pos < ch.header_len && total_moved < budget {
            let rem = (ch.header_len - ch.header_pos) as usize;
            let n = rem.min((budget - total_moved) as usize);
            let start = ch.header_pos as usize;
            let moved = periph.dma_transfer_words(
                channel,
                Direction::ToPeer,
                &mut ch.header_words[start..start + n],
                now,
            );
            ch.header_pos += moved as u8;
            total_moved += moved as u64;
            if ch.header_pos < ch.header_len {
                return (total_moved, false);
            }
        }

        // Then transfer the tag's payload words from RAM.
        if ch.words_remaining > 0 && total_moved < budget {
            let count = u64::from(ch.words_remaining).min(budget - total_moved) as usize;
            let (moved, err_irq) = transfer_ram_chunk(
                channel,
                ch,
                dma_control,
                dma_irq_prev,
                ram,
                dirty_pages,
                periph,
                now,
                count,
            );
            total_moved += moved as u64;
            if err_irq || !ch.is_busy() {
                return (total_moved, err_irq);
            }
        }
    } else {
        // Destination chain mode (e.g., SIF1 EE -> IOP): read 2- or 4-word tag
        // from the peer FIFO (4 words when CHCR.8 is set, matching 1 quadword).
        if ch.need_tag {
            if ch.header_len == 0 {
                ch.header_len = if (ch.chcr & CHCR_TAG_HEADER) != 0 { 4 } else { 2 };
                ch.header_pos = 0;
            }
            let rem = (ch.header_len - ch.header_pos) as usize;
            let n = rem.min((budget - total_moved) as usize);
            let start = ch.header_pos as usize;
            let moved = periph.dma_transfer_words(
                channel,
                Direction::FromPeer,
                &mut ch.header_words[start..start + n],
                now,
            );
            ch.header_pos += moved as u8;
            total_moved += moved as u64;
            if ch.header_pos < ch.header_len {
                return (total_moved, false);
            }
            let w0 = ch.header_words[0];
            let w1 = ch.header_words[1];
            ch.madr = w0 & 0x00FF_FFFF;
            ch.tag_irq = (w0 & (1 << 30)) != 0;
            ch.tag_end = (w0 & (1 << 31)) != 0;
            let raw_words = w1 & 0x00FF_FFFF;
            // SIF1 receives 128-bit (4-word) quadwords from EE DMAC channel 6.
            ch.words_remaining =
                if channel == IopChannel::Sif1 { raw_words.next_multiple_of(4) } else { raw_words };
            ch.header_pos = 0;
            ch.header_len = 0;
            ch.need_tag = false;
        }

        if ch.words_remaining > 0 && total_moved < budget {
            let count = u64::from(ch.words_remaining).min(budget - total_moved) as usize;
            let (moved, err_irq) = transfer_ram_chunk(
                channel,
                ch,
                dma_control,
                dma_irq_prev,
                ram,
                dirty_pages,
                periph,
                now,
                count,
            );
            total_moved += moved as u64;
            if err_irq || !ch.is_busy() {
                return (total_moved, err_irq);
            }
        }
    }

    // Tag completion check.
    if !ch.need_tag && ch.header_pos == ch.header_len && ch.words_remaining == 0 {
        let mut irq = false;
        // ps2tek, "IOP DMA": DICR2 bits 0..=12 raise an interrupt on an IRQ
        // tag independently of the channel's transfer interrupt mask.
        if ch.tag_irq && (dma_control[IDX_DICR2] & (1 << idx)) != 0 {
            irq |= raise_channel_flag(dma_control, dma_irq_prev, idx, true);
        }
        if ch.tag_end {
            ch.chcr &= !(CHCR_START | CHCR_FORCE);
            ch.clear_transfer_state();
            periph.dma_end(channel, now);
            irq |= raise_channel_flag(dma_control, dma_irq_prev, idx, false);
        } else {
            ch.need_tag = true;
        }
        return (total_moved, irq);
    }

    (total_moved, false)
}
