//! The Emotion Engine's DMA controller (DMAC): ten channels, normal, chain and
//! interleave modes, MFIFO ring buffer, `CPCOND0`, and INT1 interrupts.
//!
//! All documented registers, bit layouts, tag IDs, MFIFO rules and interrupt
//! rules are from ps2tek, "DMA Controller (DMAC)", "DMAC I/O", "DMAC Chain
//! Mode", "DMAC MFIFO" and "DMAC Interrupts".
//!
//! Channels 0 through 7 talk to their peripheral strictly through
//! [`ps2_types::dma::DmaPeer`] via [`DmaPeers`], never reaching into a peer's
//! internals. Channels 8 (`SPR_FROM`) and 9 (`SPR_TO`) move between main RAM
//! and the bus's own scratchpad.
//!
//! Not known (timing tests and ps2autotests `dma/` will settle these):
//! - Cycle stealing (`D_CTRL.RELE` / `RCYC`) and bus arbitration priority
//!   between simultaneously active channels; here the channels that can run take
//!   turns of [`TURN`] bus cycles, at 1 quadword per bus cycle.
//! - Stall control (`D_CTRL.STS` / `STD`, `D_STADR`, `refs`, `cnts`): ps2tek
//!   names the fields without a protocol description or `D_STADR` layout.
//! - Whether starting normal or interleave mode with `QWC == 0` ends
//!   immediately or transfers 65,536 quadwords; it ends on the next bus cycle
//!   here.
//! - Whether out-of-range RAM DMA addresses wrap or raise `BUSERR`; addresses
//!   wrap within 32 MB main RAM here.
//! - `CHCR.TTE` transfers bits 64..127 (64 bits) of a source-chain DMAtag
//!   before `QWC` via [`DmaPeer::transfer_tag_upper`] on external channels
//!   (such as VIF0 and VIF1). On `SPR_TO`, `CHCR.TTE = 1` writes the full
//!   128-bit DMAtag (`bits 0..=127`, preserving `QWC`, `ID`, `IRQ`, and `ADDR`
//!   alongside the upper 64 bits) to scratchpad at `SADR`, allowing the game to
//!   patch copied source-chain tags in scratchpad and scatter them back via
//!   `SPR_FROM` destination-chain mode.

use forge_state::state_struct;
use ps2_types::Cycle;
use ps2_types::clock::Domain;
use ps2_types::dma::{Direction, DmaPeer, EeChannel, Qword};
use ps2_types::map::SCRATCHPAD_LEN;
use ps2_types::sched::NEVER;

/// Size of main RAM in bytes: 32 MB (ps2tek, "Memory Map").
pub const RAM_LEN: usize = 32 << 20;
/// Size of scratchpad RAM in bytes: 16 KB (ps2tek, "Memory Map").
const SPR_LEN: usize = SCRATCHPAD_LEN as usize;

/// Per-channel register offset: `Dn_CHCR` (+00h).
pub const CHCR_OFFSET: u32 = 0x00;
/// Per-channel register offset: `Dn_MADR` (+10h).
pub const MADR_OFFSET: u32 = 0x10;
/// Per-channel register offset: `Dn_QWC` (+20h).
pub const QWC_OFFSET: u32 = 0x20;
/// Per-channel register offset: `Dn_TADR` (+30h).
pub const TADR_OFFSET: u32 = 0x30;
/// Per-channel register offset: `Dn_ASR0` (+40h; VIF0, VIF1, GIF only).
pub const ASR0_OFFSET: u32 = 0x40;
/// Per-channel register offset: `Dn_ASR1` (+50h; VIF0, VIF1, GIF only).
pub const ASR1_OFFSET: u32 = 0x50;
/// Per-channel register offset: `Dn_SADR` (+80h; SPR_FROM, SPR_TO only).
pub const SADR_OFFSET: u32 = 0x80;

/// Global DMAC register offset in `IoBlock::Dmac`: `D_CTRL` (1000E000h).
pub const D_CTRL_OFFSET: u32 = 0x00;
/// Global DMAC register offset in `IoBlock::Dmac`: `D_STAT` (1000E010h).
pub const D_STAT_OFFSET: u32 = 0x10;
/// Global DMAC register offset in `IoBlock::Dmac`: `D_PCR` (1000E020h).
pub const D_PCR_OFFSET: u32 = 0x20;
/// Global DMAC register offset in `IoBlock::Dmac`: `D_SQWC` (1000E030h).
pub const D_SQWC_OFFSET: u32 = 0x30;
/// Global DMAC register offset in `IoBlock::Dmac`: `D_RBSR` (1000E040h).
pub const D_RBSR_OFFSET: u32 = 0x40;
/// Global DMAC register offset in `IoBlock::Dmac`: `D_RBOR` (1000E050h).
pub const D_RBOR_OFFSET: u32 = 0x50;
/// Global DMAC register offset in `IoBlock::Dmac`: `D_STADR` (1000E060h).
pub const D_STADR_OFFSET: u32 = 0x60;

/// Boot value of `D_ENABLER` (1000F520h) expected by SCPH-39001
/// (ps2tek, "DMAC I/O"; ps2tek marks other BIOS versions with a question mark).
pub const D_ENABLER_BOOT: u32 = 0x1201;

/// `D_ENABLER` / `D_ENABLEW` bit 16: DMAC disabled when set (ps2tek, "DMAC I/O").
pub const D_ENABLE_DISABLED: u32 = 1 << 16;

/// `Dn_CHCR` bit 0: direction (0 = to memory, 1 = from memory; VIF1 and SIF2 only).
pub const CHCR_DIR: u32 = 1;
/// `Dn_CHCR` bits 2..=3 shift: transfer mode (0 = normal, 1 = chain, 2 = interleave).
pub const CHCR_MOD_SHIFT: u32 = 2;
/// `Dn_CHCR` bits 4..=5 shift: address stack pointer (0..=2).
pub const CHCR_ASP_SHIFT: u32 = 4;
/// `Dn_CHCR` bit 6: transfer DMAtag upper 64 bits (source chain mode only).
pub const CHCR_TTE: u32 = 1 << 6;
/// `Dn_CHCR` bit 7: enable IRQ bit in DMAtag.
pub const CHCR_TIE: u32 = 1 << 7;
/// `Dn_CHCR` bit 8: start / busy.
pub const CHCR_STR: u32 = 1 << 8;
/// Writable bit mask of `Dn_CHCR` (bits 0, 2..=8, 16..=31; ps2tek, "DMAC I/O").
const CHCR_MASK: u32 = 0xFFFF_01FD;

/// `D_CTRL` bit 0: global DMA enable.
pub const D_CTRL_DMAE: u32 = 1;
/// `D_CTRL` bits 2..=3 shift: MFIFO drain channel (2 = VIF1, 3 = GIF).
pub const D_CTRL_MFD_SHIFT: u32 = 2;
/// Writable bit mask of `D_CTRL` (bits 0..=10; ps2tek, "DMAC I/O").
const D_CTRL_MASK: u32 = 0x0000_07FF;

/// `D_STAT` bit 13: DMA stall interrupt status.
pub const D_STAT_SIS: u32 = 1 << 13;
/// `D_STAT` bit 14: MFIFO empty interrupt status.
pub const D_STAT_MEIS: u32 = 1 << 14;
/// `D_STAT` bit 15: BUSERR interrupt status (unmaskable; ps2tek, "DMAC Interrupts").
pub const D_STAT_BEIS: u32 = 1 << 15;
/// `D_STAT` write-1-to-clear status bits: channels 0..=9, SIS, MEIS, BEIS.
const D_STAT_STATUS_MASK: u32 = 0x0000_E3FF;
/// `D_STAT` maskable status bits: channels 0..=9, SIS, MEIS (all except BEIS).
const D_STAT_MASKABLE_STATUS: u32 = 0x0000_63FF;
/// `D_STAT` write-1-to-toggle mask bits: channels 0..=9 (16..=25), SIM (29), MEIM (30).
const D_STAT_MASK_BITS: u32 = 0x63FF_0000;

/// `D_PCR` bit 31: priority control enable (ps2tek, "DMAC I/O").
pub const D_PCR_PCE: u32 = 1 << 31;
/// Writable bit mask of `D_PCR` (bits 0..=9, 16..=25, 31; ps2tek, "DMAC I/O").
const D_PCR_MASK: u32 = 0x83FF_03FF;

/// Writable bit mask of `D_SQWC` (bits 0..=7, 16..=23; ps2tek, "DMAC I/O").
const D_SQWC_MASK: u32 = 0x00FF_00FF;

/// Address mask for `MADR`, `TADR`, `ASR0`, `ASR1` (lower 4 bits must be 0,
/// bit 31 selects scratchpad; ps2tek, "DMAC I/O").
const ADDR_MASK: u32 = 0xFFFF_FFF0;
/// Address mask for `SPR_FROM` and `SPR_TO` `MADR` (bits 4..=30 only; bit 31
/// is forced to 0 because SPR channels always address main RAM via `MADR` and
/// scratchpad via `SADR`; `ps2autotests` `97469ff` `dma/spr/normal.elf`).
const SPR_MADR_MASK: u32 = 0x7FFF_FFF0;
/// Bit 31 of `MADR`/`TADR`/`ASR` selects scratchpad instead of main RAM.
const ADDR_SPR_BIT: u32 = 0x8000_0000;
/// Address mask for `D_RBSR` and `D_RBOR` (bits 4..=30; ps2tek, "DMAC I/O").
const RING_MASK: u32 = 0x7FFF_FFF0;
/// Address mask for `Dn_SADR` (bits 4..=13; ps2tek, "DMAC I/O").
const SADR_MASK: u32 = 0x0000_3FF0;

/// Stack buffer size for batched peer transfers (no heap allocation).
const BATCH_QWORDS: usize = 256;

/// Bus cycles (quadwords) that one channel has the bus for while another one can run too.
///
/// No source gives the hardware's order or its length of a turn. What is known is that
/// a channel cannot hold the bus for a whole list: the peripherals behind the channels
/// have short FIFOs and take data at their own pace. Turns keep a scratchpad transfer
/// going beside a long VIF1 list even when the VIF1 peer accepts data without a pause.
/// Shorter turns cut the lists into more calls of the peers.
const TURN: u64 = 32;

/// Provides the [`DmaPeer`] for each external EE DMA channel (`Vif0`..=`Sif2`).
///
/// Channels 8 (`SPR_FROM`) and 9 (`SPR_TO`) move between main RAM and the
/// bus's own scratchpad and do not go through an external peer.
pub trait DmaPeers {
    /// Returns the peer at the other end of `channel`, or `None` if detached.
    fn peer(&mut self, _channel: EeChannel) -> Option<&mut dyn DmaPeer> {
        None
    }

    /// Polls whether the peer on `channel` is asserting DREQ at `now`, or
    /// returns `None` if no peer is attached to `channel`.
    fn dreq(&mut self, channel: EeChannel, now: Cycle) -> Option<bool> {
        self.peer(channel).map(|p| p.dreq(now))
    }

    /// Transfers up to `data.len()` quadwords with the peer on `channel`, or
    /// returns `None` if no peer is attached.
    fn transfer_qwords(
        &mut self,
        channel: EeChannel,
        dir: Direction,
        data: &mut [Qword],
        now: Cycle,
    ) -> Option<usize> {
        self.peer(channel).map(|p| p.transfer_qwords(dir, data, now))
    }

    /// Optional zero-copy `ToPeer` fast path delivering a 16-byte-aligned
    /// contiguous little-endian byte slice directly from guest RAM or scratchpad
    /// without staging through a temporary `[Qword]` buffer. Returns `Some(qwords)`
    /// consumed if handled directly, or `None` to fall back to `transfer_qwords`.
    fn transfer_bytes_to_peer(
        &mut self,
        _channel: EeChannel,
        _bytes: &[u8],
        _now: Cycle,
    ) -> Option<usize> {
        None
    }

    /// Polls whether the peer on `channel` can accept a pending `CHCR.TTE`
    /// source-chain upper-64-bit tag transfer at `now`. Defaults to `dreq`.
    fn tte_ready(&mut self, channel: EeChannel, now: Cycle) -> Option<bool> {
        self.dreq(channel, now)
    }

    /// Delivers the upper 64 bits of a source-chain DMAtag when `CHCR.TTE` is
    /// set, or returns `None` if no peer is attached.
    fn transfer_tag_upper(&mut self, channel: EeChannel, upper: u64, now: Cycle) -> Option<bool> {
        self.peer(channel).map(|p| p.transfer_tag_upper(upper, now))
    }

    /// Notifies the peer on `channel` that its transfer has ended.
    fn end(&mut self, channel: EeChannel, now: Cycle) {
        if let Some(p) = self.peer(channel) {
            p.end(now);
        }
    }

    /// If `channel` is currently waiting on `dreq` because a paired unit behind
    /// the peer (such as VU1 behind VIF1) is busy, optionally advances that
    /// unit up to `limit` and returns the earliest EE cycle `<= limit` at which
    /// `dreq` becomes asserted again. Returns `None` if still stalled through
    /// `limit`.
    fn wait_for_dreq(&mut self, _channel: EeChannel, _now: Cycle, _limit: Cycle) -> Option<Cycle> {
        None
    }
}

/// A [`DmaPeers`] with no external peers attached (used for standalone bus and
/// timer/scratchpad tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct NoPeers;

impl DmaPeers for NoPeers {
    fn peer(&mut self, _channel: EeChannel) -> Option<&mut dyn DmaPeer> {
        None
    }
}

/// A DMA channel's registers and plain-data in-flight transfer state
/// (ps2tek, "DMAC I/O" and "DMAC Chain Mode").
///
/// `ASR0` and `ASR1` are used by VIF0, VIF1 and the GIF only, and `SADR` by
/// the scratchpad's channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Channel {
    /// `Dn_CHCR`, at +00h.
    pub chcr: u32,
    /// `Dn_MADR`, at +10h.
    pub madr: u32,
    /// `Dn_QWC`, at +20h.
    pub qwc: u32,
    /// `Dn_TADR`, at +30h.
    pub tadr: u32,
    /// `Dn_ASR0`, at +40h.
    pub asr0: u32,
    /// `Dn_ASR1`, at +50h.
    pub asr1: u32,
    /// `Dn_SADR`, at +80h.
    pub sadr: u32,
    /// In chain mode, whether the transfer stops once the current `QWC` reaches 0.
    pub tag_end: bool,
    /// In source chain mode, whether the current packet is a `cnt` tag (advancing `TADR`).
    pub tag_cnt: bool,
    /// In source chain mode with `TTE`, whether `tte_data` awaits transfer before `QWC`.
    pub tte_pending: bool,
    /// Upper 64 bits of the current DMAtag awaiting `TTE` transfer.
    pub tte_data: u64,
    /// On the MFIFO drain channel, whether `MADR` wraps within `D_RBOR`/`D_RBSR`.
    pub mfifo_packet: bool,
    /// On the MFIFO drain channel, whether stalled waiting for `SPR_FROM.MADR` to advance.
    pub mfifo_stalled: bool,
    /// Whether the channel saw `dreq == false` or a full/empty peer FIFO and awaits wakeup.
    pub waiting_dreq: bool,
    /// In interleave mode, quadwords moved in the current `TQWC` burst.
    pub interleave_transferred: u8,
}

state_struct!(Channel {
    chcr,
    madr,
    qwc,
    tadr,
    asr0,
    asr1,
    sadr,
    tag_end,
    tag_cnt,
    tte_pending,
    tte_data,
    mfifo_packet,
    mfifo_stalled,
    waiting_dreq,
    interleave_transferred,
});

impl Channel {
    /// Whether `CHCR.STR` (bit 8) is set.
    #[must_use]
    pub const fn active(&self) -> bool {
        (self.chcr & CHCR_STR) != 0
    }

    /// Transfer mode from `CHCR.MOD` (0 = normal, 1 = chain, 2 = interleave).
    #[must_use]
    pub const fn mode(&self) -> u32 {
        (self.chcr >> CHCR_MOD_SHIFT) & 0x3
    }

    /// Address stack pointer from `CHCR.ASP` (0..=3).
    #[must_use]
    const fn asp(&self) -> u32 {
        (self.chcr >> CHCR_ASP_SHIFT) & 0x3
    }

    /// Sets `CHCR.ASP` (bits 4..=5).
    const fn set_asp(&mut self, asp: u32) {
        self.chcr = (self.chcr & !(0x3 << CHCR_ASP_SHIFT)) | ((asp & 0x3) << CHCR_ASP_SHIFT);
    }

    /// Clears transient transfer state when a transfer completes.
    const fn clear_transfer_state(&mut self) {
        self.chcr &= !CHCR_STR;
        self.tag_end = false;
        self.tag_cnt = false;
        self.tte_pending = false;
        self.tte_data = 0;
        self.mfifo_packet = false;
        self.mfifo_stalled = false;
        self.waiting_dreq = false;
        self.interleave_transferred = 0;
    }
}

/// The DMAC's own registers (ps2tek, "DMAC I/O").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dmac {
    /// `D_CTRL`, at 1000E000h.
    pub ctrl: u32,
    /// `D_STAT`, at 1000E010h.
    pub stat: u32,
    /// `D_PCR`, at 1000E020h.
    pub pcr: u32,
    /// `D_SQWC`, at 1000E030h.
    pub sqwc: u32,
    /// `D_RBSR`, at 1000E040h.
    pub rbsr: u32,
    /// `D_RBOR`, at 1000E050h.
    pub rbor: u32,
    /// `D_STADR`, at 1000E060h.
    pub stadr: u32,
    /// What `D_ENABLER` (1000F520h) reads and `D_ENABLEW` (1000F590h) writes.
    pub enable: u32,
}

state_struct!(Dmac { ctrl, stat, pcr, sqwc, rbsr, rbor, stadr, enable });

impl Dmac {
    /// Whether the DMAC is globally enabled (`D_CTRL.DMAE == 1` and
    /// `D_ENABLER.16 == 0`; ps2tek, "DMAC I/O").
    #[must_use]
    pub const fn enabled(&self) -> bool {
        (self.ctrl & D_CTRL_DMAE) != 0 && (self.enable & D_ENABLE_DISABLED) == 0
    }

    /// Whether the DMAC asserts INT1 to the EE: `(status & mask) != 0 || BUSERR`
    /// (ps2tek, "DMAC Interrupts").
    #[must_use]
    pub const fn int1_asserted(&self) -> bool {
        let status = self.stat & D_STAT_MASKABLE_STATUS;
        let mask = (self.stat >> 16) & D_STAT_MASKABLE_STATUS;
        (status & mask) != 0 || (self.stat & D_STAT_BEIS) != 0
    }

    /// COP0 condition line `CPCOND0`: `((~D_PCR[9:0] | D_STAT[9:0]) & 0x3FF) == 0x3FF`
    /// (ps2tek, "DMAC I/O").
    #[must_use]
    pub const fn cpcond0(&self) -> bool {
        ((!self.pcr | self.stat) & 0x03FF) == 0x03FF
    }

    /// Whether channel `ch` is permitted to run under `D_PCR`
    /// (`D_PCR.31 == 0` or `D_PCR.(16 + ch) == 1`; ps2tek, "DMAC I/O").
    #[must_use]
    pub const fn channel_permitted(&self, ch: EeChannel) -> bool {
        (self.pcr & D_PCR_PCE) == 0 || (self.pcr & (1 << (16 + ch as u32))) != 0
    }

    /// The configured MFIFO drain channel from `D_CTRL.MFD` (2 = VIF1, 3 = GIF;
    /// ps2tek, "DMAC I/O" and "DMAC MFIFO").
    #[must_use]
    pub const fn mfifo_drain(&self) -> Option<EeChannel> {
        match (self.ctrl >> D_CTRL_MFD_SHIFT) & 0x3 {
            2 => Some(EeChannel::Vif1),
            3 => Some(EeChannel::Gif),
            _ => None,
        }
    }

    /// Wraps `addr` into the MFIFO ring buffer: `D_RBOR | (addr & D_RBSR)`
    /// (ps2tek, "DMAC MFIFO").
    #[must_use]
    pub const fn wrap_mfifo(&self, addr: u32) -> u32 {
        (self.rbor & RING_MASK) | (addr & (self.rbsr & RING_MASK))
    }

    /// Reads a global DMAC register in `IoBlock::Dmac` (1000E000h..1000E060h).
    #[must_use]
    pub const fn read32(&self, offset: u32) -> u32 {
        match offset {
            D_CTRL_OFFSET => self.ctrl & D_CTRL_MASK,
            D_STAT_OFFSET => self.stat & (D_STAT_STATUS_MASK | D_STAT_MASK_BITS),
            D_PCR_OFFSET => self.pcr & D_PCR_MASK,
            D_SQWC_OFFSET => self.sqwc & D_SQWC_MASK,
            D_RBSR_OFFSET => self.rbsr & RING_MASK,
            D_RBOR_OFFSET => self.rbor & RING_MASK,
            D_STADR_OFFSET => self.stadr,
            _ => 0,
        }
    }

    /// Writes a global DMAC register in `IoBlock::Dmac` (1000E000h..1000E060h).
    pub const fn write32(&mut self, offset: u32, value: u32) {
        match offset {
            D_CTRL_OFFSET => self.ctrl = value & D_CTRL_MASK,
            D_STAT_OFFSET => {
                self.stat &= !(value & D_STAT_STATUS_MASK);
                self.stat ^= value & D_STAT_MASK_BITS;
            }
            D_PCR_OFFSET => self.pcr = value & D_PCR_MASK,
            D_SQWC_OFFSET => self.sqwc = value & D_SQWC_MASK,
            D_RBSR_OFFSET => self.rbsr = value & RING_MASK,
            D_RBOR_OFFSET => self.rbor = value & RING_MASK,
            D_STADR_OFFSET => self.stadr = value,
            _ => {}
        }
    }
}

/// Decodes a channel and register offset within [`ps2_types::map::IoBlock::DmacChannels`]
/// (offsets from 10008000h; ps2tek, "I/O Maps").
#[must_use]
pub const fn decode_channel(offset: u32) -> Option<(EeChannel, u32)> {
    let reg = offset & 0x3FF;
    let ch = match offset & !0x3FF {
        0x0000 => EeChannel::Vif0,
        0x1000 => EeChannel::Vif1,
        0x2000 => EeChannel::Gif,
        0x3000 => EeChannel::IpuFrom,
        0x3400 => EeChannel::IpuTo,
        0x4000 => EeChannel::Sif0,
        0x4400 => EeChannel::Sif1,
        0x4800 => EeChannel::Sif2,
        0x5000 => EeChannel::SprFrom,
        0x5400 => EeChannel::SprTo,
        _ => return None,
    };
    Some((ch, reg))
}

/// Whether `ch` has `ASR0` and `ASR1` (VIF0, VIF1 and GIF only; ps2tek, "DMAC I/O").
#[must_use]
pub const fn has_asr(ch: EeChannel) -> bool {
    matches!(ch, EeChannel::Vif0 | EeChannel::Vif1 | EeChannel::Gif)
}

/// Whether `ch` has `SADR` (SPR_FROM and SPR_TO only; ps2tek, "DMAC I/O").
#[must_use]
pub const fn has_sadr(ch: EeChannel) -> bool {
    matches!(ch, EeChannel::SprFrom | EeChannel::SprTo)
}

/// Transfer direction of `ch`: `CHCR.DIR` is only effective for VIF1 and SIF2
/// (ps2tek, "DMAC I/O").
#[must_use]
pub const fn channel_direction(ch: EeChannel, chcr: u32) -> Direction {
    match ch {
        EeChannel::Vif0
        | EeChannel::Gif
        | EeChannel::IpuTo
        | EeChannel::Sif1
        | EeChannel::SprTo => Direction::ToPeer,
        EeChannel::IpuFrom | EeChannel::Sif0 | EeChannel::SprFrom => Direction::FromPeer,
        EeChannel::Vif1 | EeChannel::Sif2 => {
            if (chcr & CHCR_DIR) != 0 {
                Direction::ToPeer
            } else {
                Direction::FromPeer
            }
        }
    }
}

/// Returns the writable/readable `MADR` bit mask for `ch` (`SPR_FROM` and
/// `SPR_TO` mask bit 31 to 0; other channels preserve bit 31).
#[must_use]
const fn madr_mask(ch: EeChannel) -> u32 {
    if has_sadr(ch) { SPR_MADR_MASK } else { ADDR_MASK }
}

/// Reads a 32-bit register of `ch`.
#[must_use]
pub const fn read_channel(ch: EeChannel, state: &Channel, reg: u32) -> u32 {
    match reg {
        CHCR_OFFSET => state.chcr & CHCR_MASK,
        MADR_OFFSET => state.madr & madr_mask(ch),
        QWC_OFFSET => state.qwc & 0xFFFF,
        TADR_OFFSET => state.tadr & ADDR_MASK,
        ASR0_OFFSET if has_asr(ch) => state.asr0 & ADDR_MASK,
        ASR1_OFFSET if has_asr(ch) => state.asr1 & ADDR_MASK,
        SADR_OFFSET if has_sadr(ch) => state.sadr & SADR_MASK,
        _ => 0,
    }
}

/// Writes a 32-bit register of `ch` and updates channel start/MFIFO wake state.
pub fn write_channel(
    dmac: &Dmac,
    channels: &mut [Channel; 10],
    ch: EeChannel,
    reg: u32,
    value: u32,
) {
    let idx = ch as usize;
    match reg {
        CHCR_OFFSET => {
            let was_active = channels[idx].active();
            let new_chcr = value & CHCR_MASK;
            channels[idx].chcr = new_chcr;
            let now_active = (new_chcr & CHCR_STR) != 0;
            if now_active && !was_active {
                let state = &mut channels[idx];
                state.waiting_dreq = false;
                state.mfifo_stalled = false;
                state.tte_pending = false;
                state.tte_data = 0;
                state.mfifo_packet = false;
                state.interleave_transferred = 0;
                // DMA Resuming (ps2tek, "DMAC Chain Mode"): if a source chain
                // transfer starts with QWC > 0, CHCR.TAG is treated as the last
                // read DMAtag (so REFE, END, or IRQ+TIE stops after QWC).
                let is_chain = state.mode() == 1;
                let is_source = channel_direction(ch, new_chcr) == Direction::ToPeer;
                if is_chain && is_source && state.qwc > 0 {
                    let tag_id = (new_chcr >> 28) & 0x7;
                    let tag_irq = (new_chcr >> 31) != 0;
                    let tie = (new_chcr & CHCR_TIE) != 0;
                    state.tag_end = tag_id == 0 || tag_id == 7 || (tag_irq && tie);
                    state.tag_cnt = tag_id == 1;
                    state.mfifo_packet =
                        dmac.mfifo_drain() == Some(ch) && !matches!(tag_id, 0 | 3 | 4);
                } else {
                    state.tag_end = false;
                    state.tag_cnt = false;
                    state.mfifo_packet = false;
                }
            } else if !now_active {
                channels[idx].clear_transfer_state();
            }
        }
        MADR_OFFSET => {
            channels[idx].madr = value & madr_mask(ch);
            if ch == EeChannel::SprFrom {
                wake_mfifo_drain(dmac, channels);
            } else if dmac.mfifo_drain() == Some(ch) {
                channels[idx].mfifo_stalled = false;
            }
        }
        QWC_OFFSET => channels[idx].qwc = value & 0xFFFF,
        TADR_OFFSET => {
            channels[idx].tadr = value & ADDR_MASK;
            if dmac.mfifo_drain() == Some(ch) {
                channels[idx].mfifo_stalled = false;
            }
        }
        ASR0_OFFSET if has_asr(ch) => channels[idx].asr0 = value & ADDR_MASK,
        ASR1_OFFSET if has_asr(ch) => channels[idx].asr1 = value & ADDR_MASK,
        SADR_OFFSET if has_sadr(ch) => channels[idx].sadr = value & SADR_MASK,
        _ => {}
    }
}

/// Active MFIFO read pointer for a drain channel (`MADR` while draining an
/// inline MFIFO packet, `TADR` when fetching the next DMAtag).
#[must_use]
const fn mfifo_read_ptr(dmac: &Dmac, state: &Channel) -> u32 {
    let ptr = if state.qwc > 0 && state.mfifo_packet { state.madr } else { state.tadr };
    dmac.wrap_mfifo(ptr)
}

/// Clears `mfifo_stalled` on the active MFIFO drain channel when `SPR_FROM.MADR`
/// no longer equals the drain channel's wrapped read pointer.
fn wake_mfifo_drain(dmac: &Dmac, channels: &mut [Channel; 10]) {
    if let Some(drain) = dmac.mfifo_drain() {
        let drain_idx = drain as usize;
        let spr_madr = dmac.wrap_mfifo(channels[EeChannel::SprFrom as usize].madr);
        if channels[drain_idx].mfifo_stalled
            && mfifo_read_ptr(dmac, &channels[drain_idx]) != spr_madr
        {
            channels[drain_idx].mfifo_stalled = false;
        }
    }
}

/// Clears `mfifo_stalled` on every channel that is no longer the active MFIFO
/// drain channel (after `D_CTRL.MFD` is disabled or retargeted).
pub fn clear_stale_mfifo_stalls(dmac: &Dmac, channels: &mut [Channel; 10]) {
    let active_drain = dmac.mfifo_drain();
    for ch in EeChannel::ALL {
        if active_drain != Some(ch) {
            channels[ch as usize].mfifo_stalled = false;
        }
    }
}

/// Clears `waiting_dreq` on `ch` so the DMAC will re-query its peer.
pub const fn wake_channel(channels: &mut [Channel; 10], ch: EeChannel) {
    channels[ch as usize].waiting_dreq = false;
}

/// Returns a bitmask of active external channels currently waiting on their
/// peer whose `dreq(now)` is now asserted, without clearing `waiting_dreq`.
#[must_use]
pub fn ready_waiting_mask<P: DmaPeers + ?Sized>(
    channels: &[Channel; 10],
    now: Cycle,
    peers: &mut P,
) -> u16 {
    ready_waiting_mask_hint(channels, 0x00FF, now, peers)
}

/// Same as [`ready_waiting_mask`], restricting polling to channels whose bits
/// are set in `waiting_hint` (bits `0..=7`).
#[must_use]
pub fn ready_waiting_mask_hint<P: DmaPeers + ?Sized>(
    channels: &[Channel; 10],
    waiting_hint: u16,
    now: Cycle,
    peers: &mut P,
) -> u16 {
    let mut cand = waiting_hint & 0x00FF;
    let mut mask = 0u16;
    while cand != 0 {
        let idx = cand.trailing_zeros() as usize;
        cand &= cand - 1;
        let ch = EeChannel::ALL[idx];
        let state = &channels[idx];
        if state.active() && state.waiting_dreq {
            let ready =
                if state.tte_pending { peers.tte_ready(ch, now) } else { peers.dreq(ch, now) };
            if ready == Some(true) {
                mask |= 1 << (idx as u16);
            }
        }
    }
    mask
}

/// Clears `waiting_dreq` on every active channel whose bit is set in `mask`,
/// returning `true` if at least one channel was woken.
pub fn wake_channel_mask(channels: &mut [Channel; 10], mask: u16) -> bool {
    let mut bits = mask & 0x03FF;
    let mut woke = false;
    while bits != 0 {
        let idx = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let state = &mut channels[idx];
        if state.active() && state.waiting_dreq {
            state.waiting_dreq = false;
            woke = true;
        }
    }
    woke
}

/// Whether at least one channel is currently runnable (active, permitted by
/// `D_PCR`, and not stalled on `dreq` or MFIFO empty).
#[must_use]
pub fn has_runnable_channel(dmac: &Dmac, channels: &[Channel; 10]) -> bool {
    EeChannel::ALL.iter().any(|&ch| can_run(dmac, channels, ch))
}

/// Earliest EE cycle after `at` at which the DMAC could make a visible change
/// or raise INT1. Returns [`NEVER`] when idle or when all active channels are
/// stalled waiting on `dreq` or MFIFO data.
#[must_use]
pub fn next_event(dmac: &Dmac, channels: &[Channel; 10], at: Cycle) -> Cycle {
    if !dmac.enabled() {
        return NEVER;
    }
    let mut mask = 0u16;
    for ch in EeChannel::ALL {
        if can_run(dmac, channels, ch) {
            mask |= 1 << (ch as u16);
        }
    }
    next_event_with_mask(dmac, channels, mask, at)
}

/// Fast-path [`next_event`] using a precomputed bitmask of runnable channels
/// (`bits 0..=9`), avoiding a 10-channel scan when the caller caches it.
#[inline]
#[must_use]
pub fn next_event_with_mask(
    dmac: &Dmac,
    channels: &[Channel; 10],
    runnable_mask: u16,
    at: Cycle,
) -> Cycle {
    let mask = runnable_mask & 0x03FF;
    if mask == 0 || !dmac.enabled() {
        return NEVER;
    }
    let mut next = NEVER;
    let mut m = mask;
    while m != 0 {
        let ch = EeChannel::ALL[m.trailing_zeros() as usize];
        m &= m - 1;
        next = next.min(next_event_for_channel(dmac, channels, ch, at));
    }
    next
}

#[inline]
#[must_use]
fn next_event_for_channel(
    dmac: &Dmac,
    channels: &[Channel; 10],
    ch: EeChannel,
    at: Cycle,
) -> Cycle {
    let state = &channels[ch as usize];
    let bus_now = Domain::BUS.own_at(at);
    let bus_ticks = match ch {
        EeChannel::SprFrom | EeChannel::SprTo => {
            let drain_stalled =
                dmac.mfifo_drain().is_some_and(|d| channels[d as usize].mfifo_stalled);
            if ch == EeChannel::SprFrom && drain_stalled {
                // One quadword from SPR_FROM advances MADR and un-stalls the MFIFO drain.
                1
            } else if !state.tte_pending && state.qwc > 0 {
                if state.mode() == 1 && !state.tag_end && (state.chcr & CHCR_TIE) == 0 {
                    // Include the 1-cycle chain tag fetch in the same DMAC wake-up so
                    // chain transfers do not exit EE JIT for 2 cycles on every tag boundary.
                    u64::from(state.qwc) + 1
                } else {
                    u64::from(state.qwc)
                }
            } else {
                1
            }
        }
        EeChannel::Vif0 => {
            let irq_watched = (dmac.stat & (1u32 << (16 + ch as u32))) != 0;
            let cpc_watched = (dmac.pcr & (1u32 << (ch as u32))) != 0;
            if (!irq_watched && !cpc_watched)
                || (state.mode() == 1 && !state.tag_end && (state.chcr & CHCR_TIE) == 0)
            {
                512
            } else if state.qwc > 0 || state.tte_pending {
                (u64::from(state.qwc) + u64::from(state.tte_pending)).min(512)
            } else {
                1
            }
        }
        EeChannel::Vif1 | EeChannel::Gif => {
            let irq_watched = (dmac.stat & (1u32 << (16 + ch as u32))) != 0;
            let cpc_watched = (dmac.pcr & (1u32 << (ch as u32))) != 0;
            if !irq_watched && !cpc_watched {
                2048
            } else if state.mode() == 1 && !state.tag_end && (state.chcr & CHCR_TIE) == 0 {
                512
            } else if state.qwc > 0 || state.tte_pending {
                (u64::from(state.qwc) + u64::from(state.tte_pending)).min(512)
            } else {
                1
            }
        }
        EeChannel::IpuFrom
        | EeChannel::IpuTo
        | EeChannel::Sif0
        | EeChannel::Sif1
        | EeChannel::Sif2 => {
            let irq_watched = (dmac.stat & (1u32 << (16 + ch as u32))) != 0;
            let cpc_watched = (dmac.pcr & (1u32 << (ch as u32))) != 0;
            if (!irq_watched && !cpc_watched)
                || (state.mode() == 1 && !state.tag_end && (state.chcr & CHCR_TIE) == 0)
            {
                256
            } else if !state.tte_pending && state.qwc > 0 {
                u64::from(state.qwc).min(256)
            } else {
                1
            }
        }
    };
    Domain::BUS.ee_at(bus_now.saturating_add(bus_ticks))
}

/// Whether `ch` is active, permitted by `D_PCR` and not waiting for its peer or the MFIFO.
#[inline]
const fn can_run(dmac: &Dmac, channels: &[Channel; 10], ch: EeChannel) -> bool {
    let state = &channels[ch as usize];
    state.active() && dmac.channel_permitted(ch) && !state.waiting_dreq && !state.mfifo_stalled
}

/// The channel whose turn it is at bus cycle `bus` from an already-filtered
/// `runnable_mask` (`can_run == true` for every set bit), and whether another
/// channel can run too.
///
/// Turns follow the bus clock, in the order of the channels' numbers, so they do not
/// depend on how a stretch of time is cut into calls and need no state of their own.
#[inline]
fn channel_on_turn_runnable(mut runnable: u16, bus: u64) -> Option<(EeChannel, bool)> {
    if runnable == 0 {
        return None;
    }
    if runnable.is_power_of_two() {
        return Some((EeChannel::ALL[runnable.trailing_zeros() as usize], false));
    }
    let count = runnable.count_ones();
    if count == 2 {
        if ((bus / TURN) & 1) != 0 {
            runnable &= runnable - 1;
        }
    } else {
        let slot = bus / TURN;
        let skip = if count == 4 { slot & 3 } else { slot % u64::from(count) };
        for _ in 0..skip {
            runnable &= runnable - 1;
        }
    }
    Some((EeChannel::ALL[runnable.trailing_zeros() as usize], true))
}

/// Computes the bitmask of runnable channels within `active_mask`.
#[inline]
fn compute_runnable_mask(active_mask: u16, dmac: &Dmac, channels: &[Channel; 10]) -> u16 {
    let mut runnable = 0u16;
    let mut m = active_mask & 0x03FF;
    while m != 0 {
        let idx = m.trailing_zeros() as usize;
        m &= m - 1;
        if can_run(dmac, channels, EeChannel::ALL[idx]) {
            runnable |= 1 << (idx as u16);
        }
    }
    runnable
}

/// Advances the DMAC from `from` to `to`, transferring at 1 quadword per bus
/// cycle (`Domain::BUS`, 2 EE cycles; ps2tek, "DMA Controller (DMAC)").
///
/// Returns the bitmask of channels that remain active (`CHCR.STR == 1`) after
/// advancing, so callers can refresh runnability caches without rescanning
/// inactive channels.
#[allow(clippy::too_many_arguments)]
pub fn advance<P: DmaPeers + ?Sized>(
    dmac: &mut Dmac,
    channels: &mut [Channel; 10],
    ram: &mut [u8],
    scratchpad: &mut [u8],
    dirty_pages: &mut crate::DmaDirtyPages,
    from: Cycle,
    to: Cycle,
    peers: &mut P,
) -> u16 {
    let mut active_mask = 0u16;
    for (idx, st) in channels.iter().enumerate() {
        if st.active() {
            active_mask |= 1 << (idx as u16);
        }
    }
    advance_with_mask(dmac, channels, active_mask, ram, scratchpad, dirty_pages, from, to, peers)
}

/// Same as [`advance`] using the caller's pre-tracked `active_mask` (`CHCR.STR == 1`).
#[allow(clippy::too_many_arguments)]
pub fn advance_with_mask<P: DmaPeers + ?Sized>(
    dmac: &mut Dmac,
    channels: &mut [Channel; 10],
    active_mask: u16,
    ram: &mut [u8],
    scratchpad: &mut [u8],
    dirty_pages: &mut crate::DmaDirtyPages,
    from: Cycle,
    to: Cycle,
    peers: &mut P,
) -> u16 {
    let runnable_mask = compute_runnable_mask(active_mask, dmac, channels);
    advance_with_masks(
        dmac,
        channels,
        active_mask,
        runnable_mask,
        ram,
        scratchpad,
        dirty_pages,
        from,
        to,
        peers,
    )
    .0
}

/// Same as [`advance_with_mask`], using the caller's pre-tracked `runnable_mask`
/// to avoid rescanning `waiting_dreq` channels (such as idle `SIF0`) on every turn.
///
/// Returns `(remaining_active_mask, cache_dirty)`, where `cache_dirty == false`
/// guarantees none of `Bus`'s cached DMA masks/flags changed.
#[allow(clippy::too_many_arguments)]
pub fn advance_with_masks<P: DmaPeers + ?Sized>(
    dmac: &mut Dmac,
    channels: &mut [Channel; 10],
    mut active_mask: u16,
    mut runnable_mask: u16,
    ram: &mut [u8],
    scratchpad: &mut [u8],
    dirty_pages: &mut crate::DmaDirtyPages,
    from: Cycle,
    to: Cycle,
    peers: &mut P,
) -> (u16, bool) {
    if to <= from || !dmac.enabled() || active_mask == 0 {
        return (active_mask, false);
    }

    let bus_start = Domain::BUS.own_at(from);
    let bus_end = Domain::BUS.own_at(to);
    let mut remaining = bus_end.saturating_sub(bus_start);
    let mut done = 0u64;
    let mut last_wake_bus: Option<u64> = None;
    let mut cache_dirty = false;

    while remaining > 0 && active_mask != 0 {
        if !dmac.enabled() {
            cache_dirty = true;
            break;
        }
        let on_turn =
            channel_on_turn_runnable(runnable_mask, bus_start + done).and_then(|(ch, s)| {
                if can_run(dmac, channels, ch) {
                    Some((ch, s))
                } else {
                    runnable_mask = compute_runnable_mask(active_mask, dmac, channels);
                    cache_dirty = true;
                    channel_on_turn_runnable(runnable_mask, bus_start + done)
                }
            });
        let Some((ch, shared)) = on_turn else {
            let cur_bus = bus_start + done;
            let ee_now = Domain::BUS.ee_at(cur_bus);
            let mut woke_any = false;
            let mut m = active_mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                let cand = EeChannel::ALL[idx];
                let state = &channels[idx];
                if dmac.channel_permitted(cand)
                    && state.waiting_dreq
                    && !state.mfifo_stalled
                    && let Some(ready_at) = peers.wait_for_dreq(cand, ee_now, to)
                {
                    let next_bus = Domain::BUS.own_at(ready_at).clamp(cur_bus, bus_end);
                    if next_bus > cur_bus || last_wake_bus != Some(cur_bus) {
                        last_wake_bus = Some(next_bus);
                        done = next_bus - bus_start;
                        remaining = bus_end - next_bus;
                        channels[idx].waiting_dreq = false;
                        if cand == EeChannel::IpuFrom {
                            channels[EeChannel::IpuTo as usize].waiting_dreq = false;
                        } else if cand == EeChannel::IpuTo {
                            channels[EeChannel::IpuFrom as usize].waiting_dreq = false;
                        }
                        runnable_mask = compute_runnable_mask(active_mask, dmac, channels);
                        cache_dirty = true;
                        woke_any = true;
                        break;
                    }
                }
            }
            if woke_any {
                continue;
            }
            break;
        };

        // Keep serving `ch` across tag, TTE and data until its turn is over (it has no
        // end when no other channel can run). `D_PCR` may change on the way, and
        // `SprFrom` can wake the MFIFO drain channel when MFIFO is configured.
        let mut turn =
            if shared { remaining.min(TURN - (bus_start + done) % TURN) } else { remaining };
        let ch_bit = 1u16 << (ch as u16);
        let spr_wakes_mfifo = ch == EeChannel::SprFrom && dmac.mfifo_drain().is_some();
        loop {
            let old_pcr = dmac.pcr;
            let pre = &channels[ch as usize];
            let may_fetch_tag = !pre.tte_pending && pre.qwc == 0 && pre.mode() == 1 && !pre.tag_end;
            let bus_now = Domain::BUS.ee_at(bus_start + done + 1);
            let consumed = step_channel(
                dmac,
                channels,
                ram,
                scratchpad,
                dirty_pages,
                ch,
                turn,
                bus_start + done,
                bus_now,
                peers,
            );
            done += consumed;
            remaining -= consumed;
            turn -= consumed;
            if may_fetch_tag {
                cache_dirty = true;
            }
            let st = &channels[ch as usize];
            if !st.active() {
                active_mask &= !ch_bit;
                if spr_wakes_mfifo || dmac.pcr != old_pcr {
                    runnable_mask = compute_runnable_mask(active_mask, dmac, channels);
                } else {
                    runnable_mask &= !ch_bit;
                }
                cache_dirty = true;
                break;
            }
            if st.waiting_dreq || st.mfifo_stalled {
                if spr_wakes_mfifo || dmac.pcr != old_pcr {
                    runnable_mask = compute_runnable_mask(active_mask, dmac, channels);
                } else {
                    runnable_mask &= !ch_bit;
                }
                cache_dirty = true;
                break;
            }
            if dmac.pcr != old_pcr || spr_wakes_mfifo {
                runnable_mask = compute_runnable_mask(active_mask, dmac, channels);
                cache_dirty = true;
                break;
            }
            if turn == 0 || !dmac.enabled() {
                break;
            }
        }
    }
    (active_mask, cache_dirty)
}

/// Runs one step or batch on `ch`, returning how many bus cycles were consumed.
#[allow(clippy::too_many_arguments)]
fn step_channel<P: DmaPeers + ?Sized>(
    dmac: &mut Dmac,
    channels: &mut [Channel; 10],
    ram: &mut [u8],
    scratchpad: &mut [u8],
    dirty_pages: &mut crate::DmaDirtyPages,
    ch: EeChannel,
    remaining: u64,
    bus_base: u64,
    now: Cycle,
    peers: &mut P,
) -> u64 {
    let idx = ch as usize;
    let is_chain = channels[idx].mode() == 1;
    let is_interleave = channels[idx].mode() == 2;
    let dir = channel_direction(ch, channels[idx].chcr);

    if channels[idx].tte_pending {
        return step_tte(dmac, channels, scratchpad, ch, now, peers);
    }

    if channels[idx].qwc > 0 {
        return step_data(
            dmac,
            channels,
            ram,
            scratchpad,
            dirty_pages,
            ch,
            dir,
            is_chain,
            is_interleave,
            remaining,
            bus_base,
            now,
            peers,
        );
    }

    if !is_chain || channels[idx].tag_end {
        finish_channel(dmac, channels, ch, now, peers);
        return 1;
    }

    // Chain mode with QWC == 0 and !tag_end: fetch the next DMAtag.
    if dir == Direction::ToPeer {
        step_source_tag(dmac, channels, ram, scratchpad, ch, now, peers)
    } else {
        step_dest_tag(dmac, channels, scratchpad, ch, now, peers)
    }
}

/// Transfers the pending upper 64 bits of a source-chain DMAtag (`CHCR.TTE`;
/// ps2tek, "DMAC Chain Mode").
///
/// External channels deliver those 64 bits through
/// [`ps2_types::dma::DmaPeer::transfer_tag_upper`]. `SPR_TO` writes the full
/// 128-bit DMAtag directly in [`step_source_tag`] (this `SprTo` branch is kept
/// only for backward compatibility with older in-flight savestates).
fn step_tte<P: DmaPeers + ?Sized>(
    dmac: &mut Dmac,
    channels: &mut [Channel; 10],
    scratchpad: &mut [u8],
    ch: EeChannel,
    now: Cycle,
    peers: &mut P,
) -> u64 {
    let idx = ch as usize;
    let upper = channels[idx].tte_data;

    if ch == EeChannel::SprTo {
        write_spr_qword(scratchpad, channels[idx].sadr, u128::from(upper));
        channels[idx].sadr = channels[idx].sadr.wrapping_add(16) & SADR_MASK;
    } else if matches!(ch, EeChannel::Vif0 | EeChannel::Vif1) {
        if peers.transfer_tag_upper(ch, upper, now) != Some(true) {
            channels[idx].waiting_dreq = true;
            return 0;
        }
    } else if peers.dreq(ch, now) != Some(true)
        || peers.transfer_tag_upper(ch, upper, now) != Some(true)
    {
        channels[idx].waiting_dreq = true;
        return 0;
    }

    channels[idx].tte_pending = false;
    channels[idx].tte_data = 0;
    if channels[idx].qwc == 0 && channels[idx].tag_end {
        finish_channel(dmac, channels, ch, now, peers);
    }
    1
}

/// Transfers data quadwords for `ch` (up to `remaining` bus cycles).
#[allow(clippy::too_many_arguments)]
fn step_data<P: DmaPeers + ?Sized>(
    dmac: &mut Dmac,
    channels: &mut [Channel; 10],
    ram: &mut [u8],
    scratchpad: &mut [u8],
    dirty_pages: &mut crate::DmaDirtyPages,
    ch: EeChannel,
    dir: Direction,
    is_chain: bool,
    is_interleave: bool,
    remaining: u64,
    bus_base: u64,
    now: Cycle,
    peers: &mut P,
) -> u64 {
    let idx = ch as usize;
    let limit = remaining.min(u64::from(channels[idx].qwc));

    // Fast path for linear non-interleaved, non-MFIFO scratchpad transfers
    // (`SPR_FROM` / `SPR_TO`), keeping them out of `step_data_slow`.
    if !is_interleave
        && matches!(ch, EeChannel::SprFrom | EeChannel::SprTo)
        && (ch == EeChannel::SprTo || dmac.mfifo_drain().is_none())
    {
        let copied = copy_spr_run(ram, scratchpad, dirty_pages, ch, &channels[idx], limit);
        if copied == limit {
            let bytes = (copied as u32).wrapping_mul(16);
            let tadr = advance_addr(dmac, channels[idx].tadr, bytes, false);
            let st = &mut channels[idx];
            st.sadr = st.sadr.wrapping_add(bytes) & SADR_MASK;
            st.madr = st.madr.wrapping_add(bytes) & 0x7FFF_FFF0;
            if st.tag_cnt {
                st.tadr = tadr;
            }
            st.qwc -= copied as u32;
            if st.qwc == 0 && (!is_chain || st.tag_end) {
                let end_now = Domain::BUS.ee_at(bus_base + limit);
                finish_channel(dmac, channels, ch, end_now, peers);
            }
            return limit;
        }
    }

    // Fast path for the overwhelmingly common external linear RAM `ToPeer`
    // transfer (non-SPR, non-MFIFO, non-interleave): skip SQWC/RBSR/RBOR
    // decoding and keep the hot `dmac::advance_with_masks` body compact in L1i.
    if !is_interleave
        && dir == Direction::ToPeer
        && !matches!(ch, EeChannel::SprFrom | EeChannel::SprTo)
        && !channels[idx].mfifo_packet
    {
        let batch = limit.min(4096) as usize;
        let addr = channels[idx].madr;
        let byte_len = batch * 16;
        if batch > 0
            && (addr & ADDR_SPR_BIT) == 0
            && (addr as usize).checked_add(byte_len).is_some_and(|end| end <= ram.len())
        {
            let base = (addr as usize) & !0xF;
            if let Some(m) = peers.transfer_bytes_to_peer(ch, &ram[base..base + byte_len], now) {
                let moved = m.min(batch);
                if moved == 0 {
                    channels[idx].waiting_dreq = true;
                    return 0;
                }
                let step_bytes = (moved as u32).wrapping_mul(16);
                let st = &mut channels[idx];
                st.madr = advance_addr(dmac, st.madr, step_bytes, false);
                if st.tag_cnt {
                    st.tadr = advance_addr(dmac, st.tadr, step_bytes, false);
                }
                st.qwc -= moved as u32;
                if moved < batch {
                    st.waiting_dreq = true;
                }
                if st.qwc == 0 && (!is_chain || st.tag_end) {
                    let end_now = Domain::BUS.ee_at(bus_base + moved as u64);
                    finish_channel(dmac, channels, ch, end_now, peers);
                }
                return moved as u64;
            }
        }
    }

    step_data_slow(
        dmac,
        channels,
        ram,
        scratchpad,
        dirty_pages,
        ch,
        dir,
        is_chain,
        is_interleave,
        limit,
        bus_base,
        now,
        peers,
    )
}

/// General `step_data` path for `FromPeer`, `SPR`, `MFIFO`, interleaved, or
/// peers without raw-byte streaming. Kept out-of-line from `step_data` so the
/// hot linear `ToPeer` path stays compact in L1i.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn step_data_slow<P: DmaPeers + ?Sized>(
    dmac: &mut Dmac,
    channels: &mut [Channel; 10],
    ram: &mut [u8],
    scratchpad: &mut [u8],
    dirty_pages: &mut crate::DmaDirtyPages,
    ch: EeChannel,
    dir: Direction,
    is_chain: bool,
    is_interleave: bool,
    mut limit: u64,
    bus_base: u64,
    now: Cycle,
    peers: &mut P,
) -> u64 {
    let idx = ch as usize;
    let tqwc = ((dmac.sqwc >> 16) & 0xFF) as u8;
    let sqwc = dmac.sqwc & 0xFF;
    if is_interleave && tqwc > 0 {
        let burst_left = u64::from(tqwc.saturating_sub(channels[idx].interleave_transferred));
        limit = limit.min(burst_left.max(1));
    }

    // Internal scratchpad channels move directly between main RAM and scratchpad.
    if ch == EeChannel::SprFrom || ch == EeChannel::SprTo {
        let mfifo_spr = ch == EeChannel::SprFrom && dmac.mfifo_drain().is_some();
        let drain_stalled =
            mfifo_spr && dmac.mfifo_drain().is_some_and(|d| channels[d as usize].mfifo_stalled);
        if drain_stalled {
            // Wake the MFIFO drain channel as soon as the first quadword lands.
            limit = 1;
        }

        let in_a_row = !(is_interleave && tqwc > 0) && !mfifo_spr;
        let copied = if in_a_row {
            copy_spr_run(ram, scratchpad, dirty_pages, ch, &channels[idx], limit)
        } else {
            0
        };
        if copied > 0 {
            let bytes = (copied as u32).wrapping_mul(16);
            let tadr = advance_addr(dmac, channels[idx].tadr, bytes, false);
            let state = &mut channels[idx];
            state.sadr = state.sadr.wrapping_add(bytes) & SADR_MASK;
            state.madr = state.madr.wrapping_add(bytes) & 0x7FFF_FFF0;
            if state.tag_cnt {
                state.tadr = tadr;
            }
            state.qwc -= copied as u32;
        }
        for _ in copied..limit {
            let madr = channels[idx].madr;
            let sadr = channels[idx].sadr;
            if ch == EeChannel::SprFrom {
                let q = read_spr_qword(scratchpad, sadr);
                write_ram_qword(ram, dirty_pages, madr, q);
            } else {
                let q = read_ram_qword(ram, madr);
                write_spr_qword(scratchpad, sadr, q);
            }
            channels[idx].sadr = sadr.wrapping_add(16) & SADR_MASK;
            channels[idx].madr = if mfifo_spr {
                dmac.wrap_mfifo(madr.wrapping_add(16))
            } else {
                madr.wrapping_add(16) & 0x7FFF_FFF0
            };
            if channels[idx].tag_cnt {
                channels[idx].tadr = advance_addr(dmac, channels[idx].tadr, 16, false);
            }
            channels[idx].qwc -= 1;
            if is_interleave && tqwc > 0 {
                channels[idx].interleave_transferred =
                    channels[idx].interleave_transferred.wrapping_add(1);
                if channels[idx].interleave_transferred >= tqwc {
                    channels[idx].interleave_transferred = 0;
                    let skip_bytes = sqwc.wrapping_mul(16);
                    channels[idx].madr = if mfifo_spr {
                        dmac.wrap_mfifo(channels[idx].madr.wrapping_add(skip_bytes))
                    } else {
                        channels[idx].madr.wrapping_add(skip_bytes) & 0x7FFF_FFF0
                    };
                }
            }
        }

        if mfifo_spr {
            wake_mfifo_drain(dmac, channels);
        }
        if channels[idx].qwc == 0 && (!is_chain || channels[idx].tag_end) {
            let end_now = Domain::BUS.ee_at(bus_base + limit);
            finish_channel(dmac, channels, ch, end_now, peers);
        }
        return limit;
    }

    // External channels 0..=7 talk to their peer through DmaPeer only.
    let max_batch: u64 = match ch {
        EeChannel::Vif0 => 8,
        _ => BATCH_QWORDS as u64,
    };
    let mut batch = limit.min(max_batch) as usize;
    let mfifo_wrap = channels[idx].mfifo_packet;

    let rbsr_mask = dmac.rbsr & RING_MASK;
    let mfifo_pow2 = mfifo_wrap
        && (rbsr_mask + 16).is_power_of_two()
        && ((dmac.rbor & RING_MASK) & rbsr_mask) == 0;

    if mfifo_wrap {
        if peers.dreq(ch, now) != Some(true) {
            channels[idx].waiting_dreq = true;
            return 0;
        }
        let spr_madr = dmac.wrap_mfifo(channels[EeChannel::SprFrom as usize].madr);
        let cur = dmac.wrap_mfifo(channels[idx].madr);
        if cur == spr_madr {
            dmac.stat |= D_STAT_MEIS;
            channels[idx].mfifo_stalled = true;
            return 0;
        }
        let avail = if mfifo_pow2 {
            ((spr_madr.wrapping_sub(cur) & rbsr_mask) >> 4) as usize
        } else {
            let mut a = 0usize;
            let mut probe = cur;
            while a < batch && probe != spr_madr {
                a += 1;
                probe = dmac.wrap_mfifo(probe.wrapping_add(16));
            }
            a
        };
        batch = batch.min(avail);
    }

    // Zero-copy linear `ToPeer` fast path: pass contiguous RAM/scratchpad bytes
    // directly to peers that accept raw bytes (such as VIF1 and GIF), avoiding
    // a redundant `dreq` poll, stack buffer zeroing, and copying of unconsumed
    // tail quadwords. Peers returning `Some(0)` indicate DREQ not ready.
    let direct_moved = if dir == Direction::ToPeer && batch > 0 {
        let addr = channels[idx].madr;
        let byte_len = batch * 16;
        if !mfifo_wrap
            && (addr & ADDR_SPR_BIT) == 0
            && (addr as usize).checked_add(byte_len).is_some_and(|end| end <= ram.len())
        {
            let base = (addr as usize) & !0xF;
            peers.transfer_bytes_to_peer(ch, &ram[base..base + byte_len], now).map(|m| m.min(batch))
        } else if mfifo_pow2 && (addr & ADDR_SPR_BIT) == 0 {
            let ring_base = (dmac.rbor & RING_MASK) as usize;
            let ring_size = (rbsr_mask + 16) as usize;
            let off = (addr & rbsr_mask) as usize;
            let first_qws = ((ring_size - off) >> 4).min(batch);
            if first_qws == batch
                && ring_base.checked_add(ring_size).is_some_and(|end| end <= ram.len())
            {
                let start = ring_base + off;
                peers
                    .transfer_bytes_to_peer(ch, &ram[start..start + byte_len], now)
                    .map(|m| m.min(batch))
            } else {
                None
            }
        } else if (addr & ADDR_SPR_BIT) != 0 && scratchpad.len() >= 16384 {
            let off = (addr & SADR_MASK) as usize;
            let first_qws = ((16384 - off) >> 4).min(batch);
            if first_qws == batch {
                peers
                    .transfer_bytes_to_peer(ch, &scratchpad[off..off + byte_len], now)
                    .map(|m| m.min(batch))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let moved = if let Some(m) = direct_moved {
        m
    } else {
        if !mfifo_wrap && peers.dreq(ch, now) != Some(true) {
            channels[idx].waiting_dreq = true;
            return 0;
        }
        let mut run_transfer = |buf_slice: &mut [u128]| -> usize {
            if dir == Direction::ToPeer {
                let addr = channels[idx].madr;
                let byte_len = batch * 16;
                if !mfifo_wrap
                    && (addr & ADDR_SPR_BIT) == 0
                    && (addr as usize).checked_add(byte_len).is_some_and(|end| end <= ram.len())
                {
                    let base = (addr as usize) & !0xF;
                    let src = &ram[base..base + byte_len];
                    let (chunks, _) = src.as_chunks::<16>();
                    for (slot, chunk) in buf_slice.iter_mut().zip(chunks) {
                        *slot = u128::from_le_bytes(*chunk);
                    }
                } else if mfifo_pow2 && (addr & ADDR_SPR_BIT) == 0 {
                    let ring_base = (dmac.rbor & RING_MASK) as usize;
                    let ring_size = (rbsr_mask + 16) as usize;
                    if ring_base.checked_add(ring_size).is_some_and(|end| end <= ram.len()) {
                        let off = (addr & rbsr_mask) as usize;
                        let first_qws = ((ring_size - off) >> 4).min(batch);
                        let first_bytes = first_qws * 16;
                        let (c0, _) =
                            ram[ring_base + off..ring_base + off + first_bytes].as_chunks::<16>();
                        for (slot, chunk) in buf_slice[..first_qws].iter_mut().zip(c0) {
                            *slot = u128::from_le_bytes(*chunk);
                        }
                        let rem_qws = batch - first_qws;
                        if rem_qws > 0 {
                            let rem_bytes = rem_qws * 16;
                            let (c1, _) = ram[ring_base..ring_base + rem_bytes].as_chunks::<16>();
                            for (slot, chunk) in buf_slice[first_qws..].iter_mut().zip(c1) {
                                *slot = u128::from_le_bytes(*chunk);
                            }
                        }
                    } else {
                        let mut cur = addr;
                        for slot in buf_slice.iter_mut() {
                            *slot = read_dma_qword(ram, scratchpad, cur);
                            cur = advance_addr(dmac, cur, 16, mfifo_wrap);
                        }
                    }
                } else if (addr & ADDR_SPR_BIT) != 0 && scratchpad.len() >= 16384 {
                    let off = (addr & SADR_MASK) as usize;
                    let first_qws = ((16384 - off) >> 4).min(batch);
                    let (c0, _) = scratchpad[off..off + first_qws * 16].as_chunks::<16>();
                    for (slot, chunk) in buf_slice[..first_qws].iter_mut().zip(c0) {
                        *slot = u128::from_le_bytes(*chunk);
                    }
                    let rem_qws = batch - first_qws;
                    if rem_qws > 0 {
                        let (c1, _) = scratchpad[..rem_qws * 16].as_chunks::<16>();
                        for (slot, chunk) in buf_slice[first_qws..].iter_mut().zip(c1) {
                            *slot = u128::from_le_bytes(*chunk);
                        }
                    }
                } else {
                    let mut cur = addr;
                    for slot in buf_slice.iter_mut() {
                        *slot = read_dma_qword(ram, scratchpad, cur);
                        cur = advance_addr(dmac, cur, 16, mfifo_wrap);
                    }
                }
            }

            let moved = peers.transfer_qwords(ch, dir, buf_slice, now).unwrap_or(0).min(batch);
            if moved > 0 && dir == Direction::FromPeer {
                let addr = channels[idx].madr;
                let byte_len = moved * 16;
                if !mfifo_wrap
                    && (addr & ADDR_SPR_BIT) == 0
                    && (addr as usize).checked_add(byte_len).is_some_and(|end| end <= ram.len())
                {
                    let base = (addr as usize) & !0xF;
                    let dst = &mut ram[base..base + byte_len];
                    let (chunks, _) = dst.as_chunks_mut::<16>();
                    for (slot, &q) in chunks.iter_mut().zip(&buf_slice[..moved]) {
                        *slot = q.to_le_bytes();
                    }
                    for page in (base & !0xFFF..base + byte_len).step_by(0x1000) {
                        dirty_pages.mark_offset(page);
                    }
                } else if !mfifo_wrap && (addr & ADDR_SPR_BIT) != 0 && scratchpad.len() >= SPR_LEN {
                    let off = (addr & SADR_MASK) as usize;
                    let first_qws = ((SPR_LEN - off) >> 4).min(moved);
                    let (c0, _) = scratchpad[off..off + first_qws * 16].as_chunks_mut::<16>();
                    for (slot, &q) in c0.iter_mut().zip(&buf_slice[..first_qws]) {
                        *slot = q.to_le_bytes();
                    }
                    let rem_qws = moved - first_qws;
                    if rem_qws > 0 {
                        let (c1, _) = scratchpad[..rem_qws * 16].as_chunks_mut::<16>();
                        for (slot, &q) in c1.iter_mut().zip(&buf_slice[first_qws..moved]) {
                            *slot = q.to_le_bytes();
                        }
                    }
                } else {
                    let mut cur = addr;
                    for &q in &buf_slice[..moved] {
                        write_dma_qword(ram, scratchpad, dirty_pages, cur, q);
                        cur = advance_addr(dmac, cur, 16, mfifo_wrap);
                    }
                }
            }
            moved
        };

        if batch <= 16 {
            let mut small_buf = [0u128; 16];
            run_transfer(&mut small_buf[..batch])
        } else if batch <= 64 {
            let mut med_buf = [0u128; 64];
            run_transfer(&mut med_buf[..batch])
        } else {
            let mut large_buf = [0u128; BATCH_QWORDS];
            run_transfer(&mut large_buf[..batch])
        }
    };
    if moved == 0 {
        channels[idx].waiting_dreq = true;
        return 0;
    }

    if (!mfifo_wrap || mfifo_pow2) && !(is_interleave && tqwc > 0) {
        let step_bytes = (moved as u32).wrapping_mul(16);
        channels[idx].madr = advance_addr(dmac, channels[idx].madr, step_bytes, mfifo_wrap);
        if channels[idx].tag_cnt {
            channels[idx].tadr = advance_addr(dmac, channels[idx].tadr, step_bytes, mfifo_wrap);
        }
        channels[idx].qwc -= moved as u32;
    } else {
        for _ in 0..moved {
            channels[idx].madr = advance_addr(dmac, channels[idx].madr, 16, mfifo_wrap);
            if channels[idx].tag_cnt {
                channels[idx].tadr = advance_addr(dmac, channels[idx].tadr, 16, mfifo_wrap);
            }
            channels[idx].qwc -= 1;
            if is_interleave && tqwc > 0 {
                channels[idx].interleave_transferred =
                    channels[idx].interleave_transferred.wrapping_add(1);
                if channels[idx].interleave_transferred >= tqwc {
                    channels[idx].interleave_transferred = 0;
                    let skip_bytes = sqwc.wrapping_mul(16);
                    channels[idx].madr =
                        advance_addr(dmac, channels[idx].madr, skip_bytes, mfifo_wrap);
                }
            }
        }
    }

    if moved < batch {
        channels[idx].waiting_dreq = true;
    }

    if channels[idx].qwc == 0 && (!is_chain || channels[idx].tag_end) {
        let end_now = Domain::BUS.ee_at(bus_base + moved as u64);
        finish_channel(dmac, channels, ch, end_now, peers);
    }

    moved as u64
}

/// Fetches and decodes one source-chain DMAtag from `TADR` (ps2tek, "DMAC Chain
/// Mode" and "DMAC MFIFO").
fn step_source_tag<P: DmaPeers + ?Sized>(
    dmac: &mut Dmac,
    channels: &mut [Channel; 10],
    ram: &[u8],
    scratchpad: &mut [u8],
    ch: EeChannel,
    now: Cycle,
    peers: &mut P,
) -> u64 {
    let idx = ch as usize;
    let is_mfifo_drain = dmac.mfifo_drain() == Some(ch);

    if is_mfifo_drain {
        channels[idx].tadr = dmac.wrap_mfifo(channels[idx].tadr);
        let spr_madr = dmac.wrap_mfifo(channels[EeChannel::SprFrom as usize].madr);
        if channels[idx].tadr == spr_madr {
            dmac.stat |= D_STAT_MEIS;
            channels[idx].mfifo_stalled = true;
            return 0;
        }
    }

    let tadr = channels[idx].tadr;
    let tag = read_dma_qword(ram, scratchpad, tadr);

    let qwc = (tag & 0xFFFF) as u32;
    let pce = ((tag >> 26) & 0x3) as u8;
    let id = ((tag >> 28) & 0x7) as u8;
    let irq = ((tag >> 31) & 1) != 0;
    let addr = ((tag >> 32) as u32) & ADDR_MASK;

    apply_pce(dmac, pce);

    let state = &mut channels[idx];
    state.chcr = (state.chcr & 0x0000_FFFF) | ((tag as u32) & 0xFFFF_0000);
    state.qwc = qwc;
    state.tag_end = false;
    state.tag_cnt = false;

    let next_after_tag = advance_addr(dmac, tadr, 16, is_mfifo_drain);
    let is_ref_tag = matches!(id, 0 | 3 | 4);

    match id {
        // 0: refe
        0 => {
            state.madr = addr & madr_mask(ch);
            state.tadr = next_after_tag;
            state.tag_end = true;
        }
        // 1: cnt (MADR = TADR + 16; TADR follows MADR past the QWC quadwords)
        1 => {
            state.madr = next_after_tag & madr_mask(ch);
            state.tadr = next_after_tag;
            state.tag_cnt = true;
        }
        // 2: next
        2 => {
            state.madr = next_after_tag & madr_mask(ch);
            state.tadr = addr;
        }
        // 3: ref, 4: refs (stall control protocol for refs is not known from ps2tek)
        3 | 4 => {
            state.madr = addr & madr_mask(ch);
            state.tadr = next_after_tag;
        }
        // 5: call (ASR0/ASR1 exist on VIF0, VIF1 and GIF only)
        5 => {
            state.madr = next_after_tag & madr_mask(ch);
            let saved = advance_addr(dmac, state.madr, qwc.wrapping_mul(16), is_mfifo_drain);
            if has_asr(ch) {
                match state.asp() {
                    0 => {
                        state.asr0 = saved;
                        state.set_asp(1);
                        state.tadr = addr;
                    }
                    1 => {
                        state.asr1 = saved;
                        state.set_asp(2);
                        state.tadr = addr;
                    }
                    _ => {
                        // Stack overflow behavior is not documented in ps2tek; stop cleanly.
                        state.tag_end = true;
                    }
                }
            } else {
                state.tag_end = true;
            }
        }
        // 6: ret
        6 => {
            state.madr = next_after_tag & madr_mask(ch);
            if has_asr(ch) {
                match state.asp() {
                    2 => {
                        state.tadr = state.asr1;
                        state.set_asp(1);
                    }
                    1 => {
                        state.tadr = state.asr0;
                        state.set_asp(0);
                    }
                    _ => state.tag_end = true,
                }
            } else {
                state.tag_end = true;
            }
        }
        // 7: end
        _ => {
            state.madr = next_after_tag & madr_mask(ch);
            state.tag_end = true;
        }
    }

    if irq && (state.chcr & CHCR_TIE) != 0 {
        state.tag_end = true;
    }

    if is_mfifo_drain {
        state.tadr = dmac.wrap_mfifo(state.tadr);
        if !is_ref_tag {
            state.mfifo_packet = true;
            if state.qwc != 0 {
                state.madr = dmac.wrap_mfifo(state.madr);
            }
        } else {
            state.mfifo_packet = false;
            // ps2tek ("DMAC MFIFO"): if REF/REFE/REFS has QWC != 0 and TADR meets
            // SPR_FROM.MADR, MEIS is still raised without stalling the transfer.
            let spr_madr = dmac.wrap_mfifo(channels[EeChannel::SprFrom as usize].madr);
            if channels[idx].qwc != 0 && channels[idx].tadr == spr_madr {
                dmac.stat |= D_STAT_MEIS;
            }
        }
    } else {
        state.mfifo_packet = false;
    }

    if (channels[idx].chcr & CHCR_TTE) != 0 {
        if ch == EeChannel::SprTo {
            // `toSPR` with `CHCR.TTE = 1` transfers the full 128-bit DMAtag
            // into scratchpad at `SADR` (preserving `QWC`/`ID`/`IRQ`/`ADDR` in
            // bits 0..=63 alongside bits 64..=127) so software can patch the
            // tags in scratchpad and scatter them back via `fromSPR` chain mode.
            write_spr_qword(scratchpad, channels[idx].sadr, tag);
            channels[idx].sadr = channels[idx].sadr.wrapping_add(16) & SADR_MASK;
            if channels[idx].qwc == 0 && channels[idx].tag_end {
                finish_channel(dmac, channels, ch, now, peers);
            }
        } else {
            channels[idx].tte_pending = true;
            channels[idx].tte_data = (tag >> 64) as u64;
        }
    } else if channels[idx].qwc == 0 && channels[idx].tag_end {
        finish_channel(dmac, channels, ch, now, peers);
    }

    1
}

/// Fetches and decodes one destination-chain DMAtag from the peer (or scratchpad
/// for `SPR_FROM`; ps2tek, "DMAC Chain Mode").
fn step_dest_tag<P: DmaPeers + ?Sized>(
    dmac: &mut Dmac,
    channels: &mut [Channel; 10],
    scratchpad: &[u8],
    ch: EeChannel,
    now: Cycle,
    peers: &mut P,
) -> u64 {
    let idx = ch as usize;
    let tag = if ch == EeChannel::SprFrom {
        let q = read_spr_qword(scratchpad, channels[idx].sadr);
        channels[idx].sadr = channels[idx].sadr.wrapping_add(16) & SADR_MASK;
        q
    } else {
        if peers.dreq(ch, now) != Some(true) {
            channels[idx].waiting_dreq = true;
            return 0;
        }
        let mut buf = [0u128; 1];
        if peers.transfer_qwords(ch, Direction::FromPeer, &mut buf, now).unwrap_or(0) == 0 {
            channels[idx].waiting_dreq = true;
            return 0;
        }
        buf[0]
    };

    let qwc = (tag & 0xFFFF) as u32;
    let pce = ((tag >> 26) & 0x3) as u8;
    let id = ((tag >> 28) & 0x7) as u8;
    let irq = ((tag >> 31) & 1) != 0;
    let addr = ((tag >> 32) as u32) & ADDR_MASK;

    apply_pce(dmac, pce);

    let state = &mut channels[idx];
    state.chcr = (state.chcr & 0x0000_FFFF) | ((tag as u32) & 0xFFFF_0000);
    state.qwc = qwc;
    state.madr = if ch == EeChannel::SprFrom { addr & 0x7FFF_FFF0 } else { addr };
    state.tag_cnt = false;
    state.mfifo_packet = false;
    // Dest chain tag IDs (ps2tek, "DMAC Chain Mode"): 0 = cnt, 1 = cnts, 7 = end.
    // Other IDs (2..=6) are not documented and treated as continuing.
    state.tag_end = id == 7 || (irq && (state.chcr & CHCR_TIE) != 0);

    if state.qwc == 0 && state.tag_end {
        finish_channel(dmac, channels, ch, now, peers);
    }

    1
}

/// Applies the DMAtag `PCE` field (bits 26..=27) to `D_PCR.31` (ps2tek, "DMAC Chain Mode").
const fn apply_pce(dmac: &mut Dmac, pce: u8) {
    match pce {
        2 => dmac.pcr &= !D_PCR_PCE,
        3 => dmac.pcr |= D_PCR_PCE,
        _ => {}
    }
}

/// Finishes `ch`, clears `STR`, notifies external peer (`DmaPeer::end`), and
/// raises the channel's bit in `D_STAT` (ps2tek, "DMAC Interrupts").
fn finish_channel<P: DmaPeers + ?Sized>(
    dmac: &mut Dmac,
    channels: &mut [Channel; 10],
    ch: EeChannel,
    now: Cycle,
    peers: &mut P,
) {
    channels[ch as usize].clear_transfer_state();
    dmac.stat |= 1 << (ch as u32);
    if !matches!(ch, EeChannel::SprFrom | EeChannel::SprTo) {
        peers.end(ch, now);
    }
}

/// Advances a DMA address by `bytes`, preserving bit 31 (scratchpad selection)
/// or wrapping within the MFIFO ring buffer when `mfifo_wrap` is set.
#[must_use]
const fn advance_addr(dmac: &Dmac, addr: u32, bytes: u32, mfifo_wrap: bool) -> u32 {
    if (addr & ADDR_SPR_BIT) != 0 {
        ADDR_SPR_BIT | (addr.wrapping_add(bytes) & SADR_MASK)
    } else if mfifo_wrap {
        dmac.wrap_mfifo(addr.wrapping_add(bytes))
    } else {
        addr.wrapping_add(bytes) & 0x7FFF_FFF0
    }
}

/// Reads a 128-bit little-endian quadword from RAM or scratchpad per bit 31.
#[inline(always)]
#[must_use]
fn read_dma_qword(ram: &[u8], scratchpad: &[u8], addr: u32) -> Qword {
    if (addr & ADDR_SPR_BIT) != 0 {
        read_spr_qword(scratchpad, addr)
    } else {
        read_ram_qword(ram, addr)
    }
}

/// Writes a 128-bit little-endian quadword to RAM or scratchpad per bit 31.
fn write_dma_qword(
    ram: &mut [u8],
    scratchpad: &mut [u8],
    dirty_pages: &mut crate::DmaDirtyPages,
    addr: u32,
    value: Qword,
) {
    if (addr & ADDR_SPR_BIT) != 0 {
        write_spr_qword(scratchpad, addr, value);
    } else {
        write_ram_qword(ram, dirty_pages, addr, value);
    }
}

/// Copies `count` quadwords that follow each other between main RAM and the scratchpad,
/// and returns how many it copied: all, or none if a memory does not have its usual size.
#[inline]
fn copy_spr_run(
    ram: &mut [u8],
    scratchpad: &mut [u8],
    dirty_pages: &mut crate::DmaDirtyPages,
    ch: EeChannel,
    state: &Channel,
    count: u64,
) -> u64 {
    if ram.len() != RAM_LEN || scratchpad.len() != SPR_LEN {
        return 0;
    }
    let mut ram_at = state.madr as usize & (RAM_LEN - 16);
    let mut spr_at = state.sadr as usize & (SPR_LEN - 16);
    let mut left = count as usize * 16;
    if left <= RAM_LEN - ram_at && left <= SPR_LEN - spr_at {
        let main = &mut ram[ram_at..ram_at + left];
        let spr = &mut scratchpad[spr_at..spr_at + left];
        if ch == EeChannel::SprFrom {
            main.copy_from_slice(spr);
            if left <= 0x1000 {
                dirty_pages.mark_range(ram_at, left);
            } else {
                for page in (ram_at & !0xFFF..ram_at + left).step_by(0x1000) {
                    dirty_pages.mark_offset(page);
                }
            }
        } else {
            spr.copy_from_slice(main);
        }
        return count;
    }
    while left > 0 {
        let len = left.min(RAM_LEN - ram_at).min(SPR_LEN - spr_at);
        let main = &mut ram[ram_at..ram_at + len];
        let spr = &mut scratchpad[spr_at..spr_at + len];
        if ch == EeChannel::SprFrom {
            main.copy_from_slice(spr);
            for page in (ram_at & !0xFFF..ram_at + len).step_by(0x1000) {
                dirty_pages.mark_offset(page);
            }
        } else {
            spr.copy_from_slice(main);
        }
        ram_at = (ram_at + len) & (RAM_LEN - 1);
        spr_at = (spr_at + len) & (SPR_LEN - 1);
        left -= len;
    }
    count
}

/// Reads a 16-byte aligned quadword from main RAM (wrapping within 32 MB).
#[inline]
#[must_use]
fn read_ram_qword(ram: &[u8], addr: u32) -> Qword {
    let off = if ram.len() == RAM_LEN {
        (addr as usize) & (RAM_LEN - 16)
    } else {
        if ram.len() < 16 {
            return 0;
        }
        ((addr as usize) & !0xF) % (ram.len() & !0xF)
    };
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&ram[off..off + 16]);
    Qword::from_le_bytes(bytes)
}

/// Writes a 16-byte aligned quadword to main RAM (wrapping within 32 MB).
#[inline]
fn write_ram_qword(
    ram: &mut [u8],
    dirty_pages: &mut crate::DmaDirtyPages,
    addr: u32,
    value: Qword,
) {
    let off = if ram.len() == RAM_LEN {
        (addr as usize) & (RAM_LEN - 16)
    } else {
        if ram.len() < 16 {
            return;
        }
        ((addr as usize) & !0xF) % (ram.len() & !0xF)
    };
    ram[off..off + 16].copy_from_slice(&value.to_le_bytes());
    dirty_pages.mark_offset(off);
}

/// Reads a 16-byte aligned quadword from scratchpad RAM (wrapping within 16 KB).
#[inline]
#[must_use]
fn read_spr_qword(scratchpad: &[u8], addr: u32) -> Qword {
    let off = if scratchpad.len() == SPR_LEN {
        (addr as usize) & (SPR_LEN - 16)
    } else {
        if scratchpad.len() < 16 {
            return 0;
        }
        ((addr as usize) & (SPR_LEN - 1) & !0xF) % (scratchpad.len() & !0xF)
    };
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&scratchpad[off..off + 16]);
    Qword::from_le_bytes(bytes)
}

/// Writes a 16-byte aligned quadword to scratchpad RAM (wrapping within 16 KB).
#[inline]
fn write_spr_qword(scratchpad: &mut [u8], addr: u32, value: Qword) {
    let off = if scratchpad.len() == SPR_LEN {
        (addr as usize) & (SPR_LEN - 16)
    } else {
        if scratchpad.len() < 16 {
            return;
        }
        ((addr as usize) & (SPR_LEN - 1) & !0xF) % (scratchpad.len() & !0xF)
    };
    scratchpad[off..off + 16].copy_from_slice(&value.to_le_bytes());
}
