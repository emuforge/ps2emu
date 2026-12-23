//! The GIF: the three paths into the GS, which one runs, and the GIFtags it
//! reads.
//!
//! PATH1 comes from VU1's `XGKICK`, PATH2 from VIF1's `DIRECT` and `DIRECTHL`,
//! and PATH3 from DMA channel 2, which reaches it as a
//! [`ps2_types::dma::DmaPeer`]. One path runs at a time; when it stops, the
//! highest-priority path that waits starts ([`Arbiter`]). The GIF reads
//! GIFtags (`PACKED`, `REGLIST`, `IMAGE`) and gives the GS register writes and
//! image data ([`ps2_types::gif::GsInput`]).
//!
//! What ps2tek ("Graphics Interface (GIF)", "GIF I/O", "GIF PATH3 Masking")
//! does not say is not known yet: what intermittent mode (`GIF_MODE` bit 2)
//! does, at which points a running PATH3 can be interrupted, what happens when
//! `A+D` is used on PATH3 while PATH1 runs, and how long the GIF takes per
//! quadword. `docs/hw/gif.md` keeps the list.
#![forbid(unsafe_code)]

pub mod regs;
pub mod tag;

use forge_state::{StateIo, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::dma::{Direction, DmaPeer, Qword};
use ps2_types::gif::{GifPath, GsInput};
use ps2_types::sched::{NEVER, Timed};
use regs::{ctrl, mode, offset, stat};
use tag::{GifFormat, gs_reg, packed_reg, reg_descriptor};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"GIF ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// PATH3's FIFO holds 16 quadwords (ps2tek, "Graphics Interface (GIF)" and
/// `GIF_STAT`'s FIFO count). PATH1 and PATH2 have none.
pub const PATH3_FIFO_QWORDS: usize = 16;

/// IEEE 754 bit pattern for `1.0f32`, used to initialize the GS `Q` register
/// when reading a GIFtag (ps2tek, "GIFtags").
const FLOAT_ONE_BITS: u32 = 1.0_f32.to_bits();

/// Which path runs, and which wait.
///
/// Plain data: the paths as bits (bit 1 for PATH1, and so on), so that it is
/// saved as it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arbiter {
    /// The paths that wait, one bit each.
    pub queued: u8,
    /// The path that runs, or 0.
    pub active: u8,
    /// Whether PATH3 is masked, by `GIF_MODE` bit 0 or VIF1's `MSKPATH3`. A
    /// masked PATH3 is not started; its data waits in its FIFO.
    pub path3_masked: bool,
}

state_struct!(Arbiter { queued, active, path3_masked });

impl Arbiter {
    /// A path has data for the GS.
    pub const fn queue(&mut self, path: GifPath) {
        self.queued |= 1 << path as u8;
    }

    /// Removes `path` from the waiting queue when it has no buffered data left.
    pub const fn unqueue(&mut self, path: GifPath) {
        self.queued &= !(1 << path as u8);
    }

    /// Whether `path` is currently queued waiting to start.
    #[must_use]
    pub const fn is_queued(self, path: GifPath) -> bool {
        (self.queued & (1 << path as u8)) != 0
    }

    /// The path that runs, if one does.
    #[must_use]
    pub const fn active(self) -> Option<GifPath> {
        match self.active {
            1 => Some(GifPath::Path1),
            2 => Some(GifPath::Path2),
            3 => Some(GifPath::Path3),
            _ => None,
        }
    }

    /// The running path has stopped at the end of a packet.
    pub const fn stop(&mut self) {
        self.active = 0;
    }

    /// Clears active and queued paths on GIF reset, preserving `path3_masked`.
    pub const fn reset_paths(&mut self) {
        self.queued = 0;
        self.active = 0;
    }

    /// Starts the highest-priority path that waits, unless one runs, and
    /// returns the one that runs. A running path is never taken over.
    pub fn choose(&mut self) -> Option<GifPath> {
        if self.active().is_none() {
            let masked = if self.path3_masked { 1 << GifPath::Path3 as u8 } else { 0 };
            let ready = self.queued & !masked;
            let waits = |p: &&GifPath| (ready & (1 << **p as u8)) != 0;
            if let Some(&path) = GifPath::BY_PRIORITY.iter().find(waits) {
                self.queued &= !(1 << path as u8);
                self.active = path as u8;
            }
        }
        self.active()
    }
}

/// The GIF's state.
///
/// All fields are fixed-size plain data so the GIF allocates nothing while
/// running and saves directly into its one `forge-state` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gif {
    /// The cycle the GIF has caught up to.
    pub at: u64,
    /// What was last written to `GIF_MODE` (10003010h).
    pub mode: u32,
    /// What was last written to `GIF_CTRL` (10003000h); bit 3 is temporary
    /// stop.
    pub ctrl: u32,
    /// Cached `GIF_STAT` (10003020h), kept in sync with live state.
    pub stat: u32,
    /// `GIF_P3CNT` (10003090h): PATH3 backwards loop counter when interrupted.
    pub p3cnt: u32,
    /// `GIF_P3TAG` (100030A0h): bits 0..=31 of PATH3 GIFtag when interrupted.
    pub p3tag: u32,
    /// `GIF_TAG0`..`GIF_TAG3` (10003040h..10003070h): most recently read
    /// GIFtag, four 32-bit words little-endian.
    pub last_tag: [u32; 4],
    /// Which path runs and which wait.
    pub arbiter: Arbiter,
    /// Whether `GIF_MODE` bit 0 currently masks PATH3 (`GIF_STAT` bit 0).
    pub mode_mask_active: bool,
    /// Whether `GIF_MODE` bit 0 was written while GIF DMA was active and will
    /// take effect when that DMA transfer ends (ps2tek, "GIF I/O").
    pub mode_mask_pending: bool,
    /// Whether VIF1 `MSKPATH3` currently masks PATH3 (`GIF_STAT` bit 1).
    pub vif_mask_active: bool,
    /// Whether DMA channel 2 has an ongoing PATH3 transfer.
    pub path3_dma_active: bool,
    /// Transfer direction (`GIF_STAT` bit 12): `false` = EE->GS,
    /// `true` = GS->EE.
    pub dir_gs_to_ee: bool,
    /// `true` while consuming payload quadwords after a GIFtag; `false` when
    /// expecting the next GIFtag.
    pub in_tag_data: bool,
    /// Backwards loop counter from `NLOOP` (`0..=32767`; decrements to 0).
    pub tag_nloop_rem: u16,
    /// `EOP` bit of the current GIFtag.
    pub tag_eop: bool,
    /// `FLG` bits 58..=59 of the current GIFtag (`0=PACKED`, `1=REGLIST`,
    /// `2|3=IMAGE`).
    pub tag_flg: u8,
    /// Decoded `NREGS` of the current GIFtag (`1..=16`).
    pub tag_nregs: u8,
    /// Current 0-based register descriptor index (`0..tag_nregs`).
    pub tag_reg_idx: u8,
    /// Bits 64..=127 (`REGS`) of the current GIFtag.
    pub tag_regs: u64,
    /// VU1 data address being transferred (`GIF_CNT` bits 20..=29, 10 bits).
    pub vu_addr: u16,
    /// Internal `Q` register (IEEE 754 `f32` bits), initialized to `1.0f` when
    /// reading a GIFtag and updated by PACKED `STQ` (ps2tek, "GIFtags", "GIF
    /// Data Formats").
    pub internal_q: u32,
    /// Lower 64-bit halves of the 16-quadword PATH3 FIFO (stored as two `u64`
    /// arrays because `forge-state` encodes primitives up to 64 bits).
    pub fifo_lo: [u64; PATH3_FIFO_QWORDS],
    /// Upper 64-bit halves of the 16-quadword PATH3 FIFO.
    pub fifo_hi: [u64; PATH3_FIFO_QWORDS],
    /// Index of the oldest quadword in the PATH3 FIFO (`0..16`).
    pub fifo_head: u8,
    /// Number of quadwords currently in the PATH3 FIFO (`0..=16`).
    pub fifo_len: u8,
}

impl Default for Gif {
    fn default() -> Self {
        Self {
            at: 0,
            mode: 0,
            ctrl: 0,
            stat: 0,
            p3cnt: 0,
            p3tag: 0,
            last_tag: [0; 4],
            arbiter: Arbiter::default(),
            mode_mask_active: false,
            mode_mask_pending: false,
            vif_mask_active: false,
            path3_dma_active: false,
            dir_gs_to_ee: false,
            in_tag_data: false,
            tag_nloop_rem: 0,
            tag_eop: false,
            tag_flg: 0,
            tag_nregs: 0,
            tag_reg_idx: 0,
            tag_regs: 0,
            vu_addr: 0,
            internal_q: FLOAT_ONE_BITS,
            fifo_lo: [0; PATH3_FIFO_QWORDS],
            fifo_hi: [0; PATH3_FIFO_QWORDS],
            fifo_head: 0,
            fifo_len: 0,
        }
    }
}

state_struct!(Gif {
    at,
    mode,
    ctrl,
    stat,
    p3cnt,
    p3tag,
    last_tag,
    arbiter,
    mode_mask_active,
    mode_mask_pending,
    vif_mask_active,
    path3_dma_active,
    dir_gs_to_ee,
    in_tag_data,
    tag_nloop_rem,
    tag_eop,
    tag_flg,
    tag_nregs,
    tag_reg_idx,
    tag_regs,
    vu_addr,
    internal_q,
    fifo_lo,
    fifo_hi,
    fifo_head,
    fifo_len,
});

impl Gif {
    /// Creates a new GIF in its power-on state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Saves or loads the GIF's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
        if io.loading() {
            // Clamp indices and bitfields loaded from a stream so no array
            // access can panic or leave inconsistent arbiter/mask state.
            self.fifo_head &= (PATH3_FIFO_QWORDS as u8) - 1;
            self.fifo_len = self.fifo_len.min(PATH3_FIFO_QWORDS as u8);
            self.tag_flg &= 0x3;
            self.tag_nloop_rem &= 0x7FFF;
            self.tag_nregs = self.tag_nregs.min(16);
            if self.in_tag_data && self.tag_nregs == 0 {
                self.tag_nregs = 16;
            }
            let max_reg_idx = if self.in_tag_data { self.tag_nregs.saturating_sub(1) } else { 15 };
            self.tag_reg_idx = self.tag_reg_idx.min(max_reg_idx);
            self.vu_addr &= 0x3FF;
            self.ctrl &= ctrl::PSE;
            self.mode &= mode::M3R | mode::IMT;
            if self.arbiter.active > 3 {
                self.arbiter.active = 0;
            }
            self.arbiter.queued &= 0x0E;
            self.sync_path3_mask();
        }
    }

    /// Whether transfers are paused by `GIF_CTRL` bit 3 (ps2tek, "GIF I/O").
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        (self.ctrl & ctrl::PSE) != 0
    }

    /// Whether PATH3 is currently active in `IMAGE` mode.
    ///
    /// VIF1's `DIRECTHL` command checks this and stalls while PATH3 is
    /// transferring image data (ps2tek, "VIF Commands").
    #[must_use]
    pub const fn path3_in_image_mode(&self) -> bool {
        matches!(self.arbiter.active(), Some(GifPath::Path3))
            && self.in_tag_data
            && matches!(GifFormat::from_flg(self.tag_flg), GifFormat::Image)
    }

    /// Number of quadwords currently buffered in the 16-quadword PATH3 FIFO.
    #[must_use]
    pub const fn fifo_qwords(&self) -> usize {
        self.fifo_len as usize
    }

    /// Sets or clears the VIF1-side PATH3 mask (`MSKPATH3`; ps2tek, "VIF
    /// Commands" and "GIF PATH3 Masking").
    pub fn set_vif_path3_mask(&mut self, masked: bool) {
        self.vif_mask_active = masked;
        self.sync_path3_mask();
    }

    /// Sets the transfer direction reflected in `GIF_STAT` bit 12 (`false` for
    /// EE->GS, `true` for GS->EE; ps2tek, "GIF I/O" and "GS Transfers").
    pub fn set_direction_gs_to_ee(&mut self, gs_to_ee: bool) {
        self.dir_gs_to_ee = gs_to_ee;
        self.refresh_stat();
    }

    /// Sets the 10-bit VU1 data address reported in `GIF_CNT` bits 20..=29
    /// when PATH1 transfers (ps2tek, "GIF I/O").
    pub const fn set_vu_addr(&mut self, addr: u16) {
        self.vu_addr = addr & 0x3FF;
    }

    /// Marks `path` as waiting for the GIF (`GIF_STAT` bits 6..=8).
    pub fn request_path(&mut self, path: GifPath) {
        self.arbiter.queue(path);
        self.refresh_stat();
    }

    /// Pushes one quadword directly into the PATH3 FIFO (as a 128-bit write to
    /// `IoBlock::GifFifo` at `10006000h` does; ps2tek, "I/O Maps"). Returns
    /// `false` if the 16-quadword FIFO is full.
    pub fn push_path3_fifo(&mut self, qw: Qword) -> bool {
        if usize::from(self.fifo_len) >= PATH3_FIFO_QWORDS {
            return false;
        }
        let tail = (usize::from(self.fifo_head) + usize::from(self.fifo_len)) % PATH3_FIFO_QWORDS;
        self.fifo_lo[tail] = qw as u64;
        self.fifo_hi[tail] = (qw >> 64) as u64;
        self.fifo_len += 1;
        if !self.dir_gs_to_ee && self.arbiter.active() != Some(GifPath::Path3) {
            self.arbiter.queue(GifPath::Path3);
        }
        self.refresh_stat();
        true
    }

    /// Pops one quadword from the PATH3 FIFO, or `None` if empty.
    fn pop_path3_fifo(&mut self) -> Option<Qword> {
        if self.fifo_len == 0 {
            return None;
        }
        let idx = usize::from(self.fifo_head);
        let qw = u128::from(self.fifo_lo[idx]) | (u128::from(self.fifo_hi[idx]) << 64);
        self.fifo_head = ((idx + 1) % PATH3_FIFO_QWORDS) as u8;
        self.fifo_len -= 1;
        Some(qw)
    }

    /// Fast streaming variant of [`Self::feed_qword`] for inner PATH1/PATH2
    /// loops that defer [`Self::finish_burst`] (`refresh_stat`) until after
    /// the burst finishes.
    #[inline]
    pub fn feed_qword_fast<G: GsInput>(
        &mut self,
        path: GifPath,
        qw: Qword,
        gs: &mut G,
        now: Cycle,
    ) -> bool {
        if now > self.at {
            self.at = now;
        }
        if self.is_paused() || self.dir_gs_to_ee {
            self.arbiter.queue(path);
            return false;
        }
        if self.arbiter.active() != Some(path) {
            self.arbiter.queue(path);
            if self.arbiter.choose() != Some(path) {
                return false;
            }
        }
        if self.in_tag_data
            && self.tag_flg == 0
            && self.tag_nregs == 1
            && (self.tag_regs & 0xF) == u64::from(packed_reg::AD)
        {
            let lo = qw as u64;
            let addr = ((qw >> 64) & 0xFF) as u8;
            if addr == gs_reg::HWREG {
                gs.write_image(lo, now);
            } else {
                gs.write_reg(addr, lo, now);
            }
            self.tag_nloop_rem = self.tag_nloop_rem.saturating_sub(1);
            if self.tag_nloop_rem == 0 {
                self.finish_tag();
            }
            return true;
        }
        self.process_qword(qw, gs, now);
        true
    }

    /// Batched streaming variant for contiguous 16-byte-aligned PATH1 quadword
    /// slices straight from VU1 data memory (defers `refresh_stat` to caller's
    /// [`Self::finish_burst`]). Returns the number of 16-byte quadwords consumed.
    #[inline]
    pub fn feed_path1_bytes<G: GsInput>(&mut self, bytes: &[u8], gs: &mut G, now: Cycle) -> usize {
        if (bytes.len() >> 4) == 0 {
            return 0;
        }
        if now > self.at {
            self.at = now;
        }
        if self.is_paused() || self.dir_gs_to_ee {
            self.arbiter.queue(GifPath::Path1);
            return 0;
        }
        self.feed_path_bytes_inner(GifPath::Path1, bytes, gs, now)
    }

    /// Batched streaming variant for contiguous `[u32; 4]` PATH2 quadword slices
    /// straight from the VIF1 FIFO (`DIRECT` / `DIRECTHL`; defers `refresh_stat`
    /// to caller's [`Self::finish_burst`]). Returns the number of quadwords consumed.
    #[inline]
    pub fn feed_path2_words<G: GsInput>(
        &mut self,
        qwords: &[[u32; 4]],
        gs: &mut G,
        now: Cycle,
    ) -> usize {
        let total_qw = qwords.len();
        if total_qw == 0 {
            return 0;
        }
        if now > self.at {
            self.at = now;
        }
        if self.is_paused() || self.dir_gs_to_ee {
            self.arbiter.queue(GifPath::Path2);
            return 0;
        }
        let mut consumed = 0usize;
        while consumed < total_qw {
            if self.arbiter.active() != Some(GifPath::Path2) {
                self.arbiter.queue(GifPath::Path2);
                if self.arbiter.choose() != Some(GifPath::Path2) {
                    break;
                }
            }
            let q_now = now.saturating_add(consumed as u64);
            if q_now > self.at {
                self.at = q_now;
            }
            if !self.in_tag_data {
                let w = qwords[consumed];
                let lo = u64::from(w[0]) | (u64::from(w[1]) << 32);
                let hi = u64::from(w[2]) | (u64::from(w[3]) << 32);
                self.begin_tag_parts(lo, hi, gs, q_now);
                consumed += 1;
                continue;
            }
            if self.tag_flg >= 2 {
                let n = (total_qw - consumed).min(usize::from(self.tag_nloop_rem));
                if n > 0 {
                    let mut buf = [0u128; 16];
                    let mut rem = n;
                    let mut pos = consumed;
                    while rem > 0 {
                        let take = rem.min(16);
                        for (slot, w) in buf[..take].iter_mut().zip(&qwords[pos..pos + take]) {
                            let lo = u64::from(w[0]) | (u64::from(w[1]) << 32);
                            let hi = u64::from(w[2]) | (u64::from(w[3]) << 32);
                            *slot = u128::from(lo) | (u128::from(hi) << 64);
                        }
                        let chunk_now = now.saturating_add((pos + take - 1) as u64);
                        if chunk_now > self.at {
                            self.at = chunk_now;
                        }
                        gs.write_image_qwords(&buf[..take], chunk_now);
                        pos += take;
                        rem -= take;
                    }
                    consumed += n;
                    self.tag_nloop_rem -= n as u16;
                    if self.tag_nloop_rem == 0 {
                        self.finish_tag();
                    }
                    continue;
                }
            } else if self.tag_flg == 0
                && self.tag_reg_idx == 0
                && self.tag_nregs == 1
                && (self.tag_regs & 0xF) == u64::from(packed_reg::AD)
            {
                let n = (total_qw - consumed).min(usize::from(self.tag_nloop_rem));
                if n > 0 {
                    for (i, w) in qwords[consumed..consumed + n].iter().enumerate() {
                        let lo = u64::from(w[0]) | (u64::from(w[1]) << 32);
                        let addr = (w[2] & 0xFF) as u8;
                        let item_now = now.saturating_add((consumed + i) as u64);
                        if addr == gs_reg::HWREG {
                            gs.write_image(lo, item_now);
                        } else {
                            gs.write_reg(addr, lo, item_now);
                        }
                    }
                    let end_now = now.saturating_add((consumed + n - 1) as u64);
                    if end_now > self.at {
                        self.at = end_now;
                    }
                    consumed += n;
                    self.tag_nloop_rem -= n as u16;
                    if self.tag_nloop_rem == 0 {
                        self.finish_tag();
                    }
                    continue;
                }
            } else if self.tag_flg == 1 {
                let mut used = 0usize;
                for (i, w) in qwords[consumed..].iter().enumerate() {
                    let item_now = now.saturating_add((consumed + i) as u64);
                    let lo = u64::from(w[0]) | (u64::from(w[1]) << 32);
                    let hi = u64::from(w[2]) | (u64::from(w[3]) << 32);
                    self.emit_reglist_dword(lo, gs, item_now);
                    used += 1;
                    if !self.in_tag_data {
                        break;
                    }
                    self.emit_reglist_dword(hi, gs, item_now);
                    if !self.in_tag_data {
                        break;
                    }
                }
                if used > 0 {
                    let end_now = now.saturating_add((consumed + used - 1) as u64);
                    if end_now > self.at {
                        self.at = end_now;
                    }
                    consumed += used;
                    continue;
                }
            }
            let w = qwords[consumed];
            let lo = u64::from(w[0]) | (u64::from(w[1]) << 32);
            let hi = u64::from(w[2]) | (u64::from(w[3]) << 32);
            self.process_qword(u128::from(lo) | (u128::from(hi) << 64), gs, q_now);
            consumed += 1;
        }
        consumed
    }

    /// Shared batched byte-slice loop for contiguous 16-byte-aligned PATH1 and
    /// PATH3 transfers.
    fn feed_path_bytes_inner<G: GsInput>(
        &mut self,
        path: GifPath,
        bytes: &[u8],
        gs: &mut G,
        now: Cycle,
    ) -> usize {
        let total_qw = bytes.len() >> 4;
        let mut consumed = 0usize;
        while consumed < total_qw {
            if self.arbiter.active() != Some(path) {
                self.arbiter.queue(path);
                if self.arbiter.choose() != Some(path) {
                    break;
                }
            }
            // Ultra-fast inner loops for hot 3D vertex and register layouts:
            // PACKED `STQ+RGBA+XYZF2/XYZ2` (`0x412`/`0x512`), `NOP+STQ+NOP+RGBA+XYZF2/XYZ2`
            // (`0x41F2F`/`0x51F2F`), `UV+RGBA+XYZF2/XYZ2` (`0x413`/`0x513`),
            // `RGBA+XYZF2/XYZ2` (`0x41`/`0x51`), `A+D` (`0xE`), `XYZF2/XYZ2` (`0x4`/`0x5`),
            // `REGLIST`, and `IMAGE`.
            if self.in_tag_data {
                if self.tag_flg == 0 && self.tag_reg_idx == 0 {
                    if self.tag_nregs == 3 && matches!(self.tag_regs & 0xFFF, 0x412 | 0x512) {
                        let has_fog_24z = (self.tag_regs & 0xF00) == 0x400;
                        let avail_verts = (total_qw - consumed) / 3;
                        let verts = avail_verts.min(usize::from(self.tag_nloop_rem));
                        if verts > 0 {
                            let start = consumed << 4;
                            let end = start + verts * 48;
                            let mut last_q = self.internal_q;
                            if has_fog_24z {
                                for chunk in bytes[start..end].as_chunks::<48>().0 {
                                    let st_lo = u64::from_le_bytes([
                                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5],
                                        chunk[6], chunk[7],
                                    ]);
                                    let q_bits = u32::from_le_bytes([
                                        chunk[8], chunk[9], chunk[10], chunk[11],
                                    ]);
                                    last_q = q_bits;
                                    let rgbaq = u64::from(chunk[16])
                                        | (u64::from(chunk[20]) << 8)
                                        | (u64::from(chunk[24]) << 16)
                                        | (u64::from(chunk[28]) << 24)
                                        | (u64::from(q_bits) << 32);
                                    let xyz_lo = u64::from_le_bytes([
                                        chunk[32], chunk[33], chunk[34], chunk[35], chunk[36],
                                        chunk[37], chunk[38], chunk[39],
                                    ]);
                                    let xyz_hi = u64::from_le_bytes([
                                        chunk[40], chunk[41], chunk[42], chunk[43], chunk[44],
                                        chunk[45], chunk[46], chunk[47],
                                    ]);
                                    let x = xyz_lo & 0xFFFF;
                                    let y = (xyz_lo >> 32) & 0xFFFF;
                                    let z = (xyz_hi >> 4) & 0xFF_FFFF;
                                    let f = (xyz_hi >> 36) & 0xFF;
                                    let adc = ((xyz_hi >> 47) & 1) != 0;
                                    let xyz_val = x | (y << 16) | (z << 32) | (f << 56);
                                    gs.kick_packed_vertex(st_lo, rgbaq, xyz_val, true, !adc, now);
                                }
                            } else {
                                for chunk in bytes[start..end].as_chunks::<48>().0 {
                                    let st_lo = u64::from_le_bytes([
                                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5],
                                        chunk[6], chunk[7],
                                    ]);
                                    let q_bits = u32::from_le_bytes([
                                        chunk[8], chunk[9], chunk[10], chunk[11],
                                    ]);
                                    last_q = q_bits;
                                    let rgbaq = u64::from(chunk[16])
                                        | (u64::from(chunk[20]) << 8)
                                        | (u64::from(chunk[24]) << 16)
                                        | (u64::from(chunk[28]) << 24)
                                        | (u64::from(q_bits) << 32);
                                    let xyz_lo = u64::from_le_bytes([
                                        chunk[32], chunk[33], chunk[34], chunk[35], chunk[36],
                                        chunk[37], chunk[38], chunk[39],
                                    ]);
                                    let xyz_hi = u64::from_le_bytes([
                                        chunk[40], chunk[41], chunk[42], chunk[43], chunk[44],
                                        chunk[45], chunk[46], chunk[47],
                                    ]);
                                    let x = xyz_lo & 0xFFFF;
                                    let y = (xyz_lo >> 32) & 0xFFFF;
                                    let z = xyz_hi & 0xFFFF_FFFF;
                                    let adc = ((xyz_hi >> 47) & 1) != 0;
                                    let xyz_val = x | (y << 16) | (z << 32);
                                    gs.kick_packed_vertex(st_lo, rgbaq, xyz_val, false, !adc, now);
                                }
                            }
                            self.internal_q = last_q;
                            consumed += verts * 3;
                            self.tag_nloop_rem -= verts as u16;
                            if self.tag_nloop_rem == 0 {
                                self.finish_tag();
                            }
                            continue;
                        }
                    } else if self.tag_nregs == 5
                        && matches!(self.tag_regs & 0xF_FFFF, 0x41F2F | 0x51F2F)
                    {
                        let has_fog_24z = (self.tag_regs & 0xF_0000) == 0x4_0000;
                        let avail_verts = (total_qw - consumed) / 5;
                        let verts = avail_verts.min(usize::from(self.tag_nloop_rem));
                        if verts > 0 {
                            let start = consumed << 4;
                            let end = start + verts * 80;
                            let mut last_q = self.internal_q;
                            if has_fog_24z {
                                for chunk in bytes[start..end].as_chunks::<80>().0 {
                                    let st_lo = u64::from_le_bytes([
                                        chunk[16], chunk[17], chunk[18], chunk[19], chunk[20],
                                        chunk[21], chunk[22], chunk[23],
                                    ]);
                                    let q_bits = u32::from_le_bytes([
                                        chunk[24], chunk[25], chunk[26], chunk[27],
                                    ]);
                                    last_q = q_bits;
                                    let rgbaq = u64::from(chunk[48])
                                        | (u64::from(chunk[52]) << 8)
                                        | (u64::from(chunk[56]) << 16)
                                        | (u64::from(chunk[60]) << 24)
                                        | (u64::from(q_bits) << 32);
                                    let xyz_lo = u64::from_le_bytes([
                                        chunk[64], chunk[65], chunk[66], chunk[67], chunk[68],
                                        chunk[69], chunk[70], chunk[71],
                                    ]);
                                    let xyz_hi = u64::from_le_bytes([
                                        chunk[72], chunk[73], chunk[74], chunk[75], chunk[76],
                                        chunk[77], chunk[78], chunk[79],
                                    ]);
                                    let x = xyz_lo & 0xFFFF;
                                    let y = (xyz_lo >> 32) & 0xFFFF;
                                    let z = (xyz_hi >> 4) & 0xFF_FFFF;
                                    let f = (xyz_hi >> 36) & 0xFF;
                                    let adc = ((xyz_hi >> 47) & 1) != 0;
                                    let xyz_val = x | (y << 16) | (z << 32) | (f << 56);
                                    gs.kick_packed_vertex(st_lo, rgbaq, xyz_val, true, !adc, now);
                                }
                            } else {
                                for chunk in bytes[start..end].as_chunks::<80>().0 {
                                    let st_lo = u64::from_le_bytes([
                                        chunk[16], chunk[17], chunk[18], chunk[19], chunk[20],
                                        chunk[21], chunk[22], chunk[23],
                                    ]);
                                    let q_bits = u32::from_le_bytes([
                                        chunk[24], chunk[25], chunk[26], chunk[27],
                                    ]);
                                    last_q = q_bits;
                                    let rgbaq = u64::from(chunk[48])
                                        | (u64::from(chunk[52]) << 8)
                                        | (u64::from(chunk[56]) << 16)
                                        | (u64::from(chunk[60]) << 24)
                                        | (u64::from(q_bits) << 32);
                                    let xyz_lo = u64::from_le_bytes([
                                        chunk[64], chunk[65], chunk[66], chunk[67], chunk[68],
                                        chunk[69], chunk[70], chunk[71],
                                    ]);
                                    let xyz_hi = u64::from_le_bytes([
                                        chunk[72], chunk[73], chunk[74], chunk[75], chunk[76],
                                        chunk[77], chunk[78], chunk[79],
                                    ]);
                                    let x = xyz_lo & 0xFFFF;
                                    let y = (xyz_lo >> 32) & 0xFFFF;
                                    let z = xyz_hi & 0xFFFF_FFFF;
                                    let adc = ((xyz_hi >> 47) & 1) != 0;
                                    let xyz_val = x | (y << 16) | (z << 32);
                                    gs.kick_packed_vertex(st_lo, rgbaq, xyz_val, false, !adc, now);
                                }
                            }
                            self.internal_q = last_q;
                            consumed += verts * 5;
                            self.tag_nloop_rem -= verts as u16;
                            if self.tag_nloop_rem == 0 {
                                self.finish_tag();
                            }
                            continue;
                        }
                    } else if self.tag_nregs == 3 && matches!(self.tag_regs & 0xFFF, 0x413 | 0x513)
                    {
                        let has_fog_24z = (self.tag_regs & 0xF00) == 0x400;
                        let avail_verts = (total_qw - consumed) / 3;
                        let verts = avail_verts.min(usize::from(self.tag_nloop_rem));
                        if verts > 0 {
                            let start = consumed << 4;
                            let end = start + verts * 48;
                            let q_hi = u64::from(self.internal_q) << 32;
                            if has_fog_24z {
                                for chunk in bytes[start..end].as_chunks::<48>().0 {
                                    let uv_lo = u64::from_le_bytes([
                                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5],
                                        chunk[6], chunk[7],
                                    ]);
                                    let u = uv_lo & 0x3FFF;
                                    let v = (uv_lo >> 32) & 0x3FFF;
                                    gs.write_reg(gs_reg::UV, u | (v << 16), now);
                                    let rgbaq = u64::from(chunk[16])
                                        | (u64::from(chunk[20]) << 8)
                                        | (u64::from(chunk[24]) << 16)
                                        | (u64::from(chunk[28]) << 24)
                                        | q_hi;
                                    gs.write_reg(gs_reg::RGBAQ, rgbaq, now);
                                    let xyz_lo = u64::from_le_bytes([
                                        chunk[32], chunk[33], chunk[34], chunk[35], chunk[36],
                                        chunk[37], chunk[38], chunk[39],
                                    ]);
                                    let xyz_hi = u64::from_le_bytes([
                                        chunk[40], chunk[41], chunk[42], chunk[43], chunk[44],
                                        chunk[45], chunk[46], chunk[47],
                                    ]);
                                    let x = xyz_lo & 0xFFFF;
                                    let y = (xyz_lo >> 32) & 0xFFFF;
                                    let z = (xyz_hi >> 4) & 0xFF_FFFF;
                                    let f = (xyz_hi >> 36) & 0xFF;
                                    let target = if ((xyz_hi >> 47) & 1) != 0 {
                                        gs_reg::XYZF3
                                    } else {
                                        gs_reg::XYZF2
                                    };
                                    gs.write_reg(
                                        target,
                                        x | (y << 16) | (z << 32) | (f << 56),
                                        now,
                                    );
                                }
                            } else {
                                for chunk in bytes[start..end].as_chunks::<48>().0 {
                                    let uv_lo = u64::from_le_bytes([
                                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5],
                                        chunk[6], chunk[7],
                                    ]);
                                    let u = uv_lo & 0x3FFF;
                                    let v = (uv_lo >> 32) & 0x3FFF;
                                    gs.write_reg(gs_reg::UV, u | (v << 16), now);
                                    let rgbaq = u64::from(chunk[16])
                                        | (u64::from(chunk[20]) << 8)
                                        | (u64::from(chunk[24]) << 16)
                                        | (u64::from(chunk[28]) << 24)
                                        | q_hi;
                                    gs.write_reg(gs_reg::RGBAQ, rgbaq, now);
                                    let xyz_lo = u64::from_le_bytes([
                                        chunk[32], chunk[33], chunk[34], chunk[35], chunk[36],
                                        chunk[37], chunk[38], chunk[39],
                                    ]);
                                    let xyz_hi = u64::from_le_bytes([
                                        chunk[40], chunk[41], chunk[42], chunk[43], chunk[44],
                                        chunk[45], chunk[46], chunk[47],
                                    ]);
                                    let x = xyz_lo & 0xFFFF;
                                    let y = (xyz_lo >> 32) & 0xFFFF;
                                    let z = xyz_hi & 0xFFFF_FFFF;
                                    let target = if ((xyz_hi >> 47) & 1) != 0 {
                                        gs_reg::XYZ3
                                    } else {
                                        gs_reg::XYZ2
                                    };
                                    gs.write_reg(target, x | (y << 16) | (z << 32), now);
                                }
                            }
                            consumed += verts * 3;
                            self.tag_nloop_rem -= verts as u16;
                            if self.tag_nloop_rem == 0 {
                                self.finish_tag();
                            }
                            continue;
                        }
                    } else if self.tag_nregs == 2 && matches!(self.tag_regs & 0xFF, 0x41 | 0x51) {
                        let has_fog_24z = (self.tag_regs & 0xF0) == 0x40;
                        let avail_verts = (total_qw - consumed) >> 1;
                        let verts = avail_verts.min(usize::from(self.tag_nloop_rem));
                        if verts > 0 {
                            let start = consumed << 4;
                            let end = start + verts * 32;
                            let q_hi = u64::from(self.internal_q) << 32;
                            if has_fog_24z {
                                for chunk in bytes[start..end].as_chunks::<32>().0 {
                                    let rgbaq = u64::from(chunk[0])
                                        | (u64::from(chunk[4]) << 8)
                                        | (u64::from(chunk[8]) << 16)
                                        | (u64::from(chunk[12]) << 24)
                                        | q_hi;
                                    gs.write_reg(gs_reg::RGBAQ, rgbaq, now);
                                    let xyz_lo = u64::from_le_bytes([
                                        chunk[16], chunk[17], chunk[18], chunk[19], chunk[20],
                                        chunk[21], chunk[22], chunk[23],
                                    ]);
                                    let xyz_hi = u64::from_le_bytes([
                                        chunk[24], chunk[25], chunk[26], chunk[27], chunk[28],
                                        chunk[29], chunk[30], chunk[31],
                                    ]);
                                    let x = xyz_lo & 0xFFFF;
                                    let y = (xyz_lo >> 32) & 0xFFFF;
                                    let z = (xyz_hi >> 4) & 0xFF_FFFF;
                                    let f = (xyz_hi >> 36) & 0xFF;
                                    let target = if ((xyz_hi >> 47) & 1) != 0 {
                                        gs_reg::XYZF3
                                    } else {
                                        gs_reg::XYZF2
                                    };
                                    gs.write_reg(
                                        target,
                                        x | (y << 16) | (z << 32) | (f << 56),
                                        now,
                                    );
                                }
                            } else {
                                for chunk in bytes[start..end].as_chunks::<32>().0 {
                                    let rgbaq = u64::from(chunk[0])
                                        | (u64::from(chunk[4]) << 8)
                                        | (u64::from(chunk[8]) << 16)
                                        | (u64::from(chunk[12]) << 24)
                                        | q_hi;
                                    gs.write_reg(gs_reg::RGBAQ, rgbaq, now);
                                    let xyz_lo = u64::from_le_bytes([
                                        chunk[16], chunk[17], chunk[18], chunk[19], chunk[20],
                                        chunk[21], chunk[22], chunk[23],
                                    ]);
                                    let xyz_hi = u64::from_le_bytes([
                                        chunk[24], chunk[25], chunk[26], chunk[27], chunk[28],
                                        chunk[29], chunk[30], chunk[31],
                                    ]);
                                    let x = xyz_lo & 0xFFFF;
                                    let y = (xyz_lo >> 32) & 0xFFFF;
                                    let z = xyz_hi & 0xFFFF_FFFF;
                                    let target = if ((xyz_hi >> 47) & 1) != 0 {
                                        gs_reg::XYZ3
                                    } else {
                                        gs_reg::XYZ2
                                    };
                                    gs.write_reg(target, x | (y << 16) | (z << 32), now);
                                }
                            }
                            consumed += verts << 1;
                            self.tag_nloop_rem -= verts as u16;
                            if self.tag_nloop_rem == 0 {
                                self.finish_tag();
                            }
                            continue;
                        }
                    } else if self.tag_nregs == 1
                        && (self.tag_regs & 0xF) == u64::from(packed_reg::AD)
                    {
                        let n = (total_qw - consumed).min(usize::from(self.tag_nloop_rem));
                        if n > 0 {
                            let start = consumed << 4;
                            let end = start + (n << 4);
                            for chunk in bytes[start..end].as_chunks::<16>().0 {
                                let lo = u64::from_le_bytes([
                                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5],
                                    chunk[6], chunk[7],
                                ]);
                                let addr = chunk[8];
                                if addr == gs_reg::HWREG {
                                    gs.write_image(lo, now);
                                } else {
                                    gs.write_reg(addr, lo, now);
                                }
                            }
                            consumed += n;
                            self.tag_nloop_rem -= n as u16;
                            if self.tag_nloop_rem == 0 {
                                self.finish_tag();
                            }
                            continue;
                        }
                    } else if self.tag_nregs == 1 && matches!(self.tag_regs & 0xF, 0x4 | 0x5) {
                        let has_fog_24z = (self.tag_regs & 0xF) == 0x4;
                        let n = (total_qw - consumed).min(usize::from(self.tag_nloop_rem));
                        if n > 0 {
                            let start = consumed << 4;
                            let end = start + (n << 4);
                            if has_fog_24z {
                                for chunk in bytes[start..end].as_chunks::<16>().0 {
                                    let xyz_lo = u64::from_le_bytes([
                                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5],
                                        chunk[6], chunk[7],
                                    ]);
                                    let xyz_hi = u64::from_le_bytes([
                                        chunk[8], chunk[9], chunk[10], chunk[11], chunk[12],
                                        chunk[13], chunk[14], chunk[15],
                                    ]);
                                    let x = xyz_lo & 0xFFFF;
                                    let y = (xyz_lo >> 32) & 0xFFFF;
                                    let z = (xyz_hi >> 4) & 0xFF_FFFF;
                                    let f = (xyz_hi >> 36) & 0xFF;
                                    let target = if ((xyz_hi >> 47) & 1) != 0 {
                                        gs_reg::XYZF3
                                    } else {
                                        gs_reg::XYZF2
                                    };
                                    gs.write_reg(
                                        target,
                                        x | (y << 16) | (z << 32) | (f << 56),
                                        now,
                                    );
                                }
                            } else {
                                for chunk in bytes[start..end].as_chunks::<16>().0 {
                                    let xyz_lo = u64::from_le_bytes([
                                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5],
                                        chunk[6], chunk[7],
                                    ]);
                                    let xyz_hi = u64::from_le_bytes([
                                        chunk[8], chunk[9], chunk[10], chunk[11], chunk[12],
                                        chunk[13], chunk[14], chunk[15],
                                    ]);
                                    let x = xyz_lo & 0xFFFF;
                                    let y = (xyz_lo >> 32) & 0xFFFF;
                                    let z = xyz_hi & 0xFFFF_FFFF;
                                    let target = if ((xyz_hi >> 47) & 1) != 0 {
                                        gs_reg::XYZ3
                                    } else {
                                        gs_reg::XYZ2
                                    };
                                    gs.write_reg(target, x | (y << 16) | (z << 32), now);
                                }
                            }
                            consumed += n;
                            self.tag_nloop_rem -= n as u16;
                            if self.tag_nloop_rem == 0 {
                                self.finish_tag();
                            }
                            continue;
                        }
                    }
                } else if self.tag_flg == 1 {
                    // REGLIST batch loop: 2 doublewords per quadword without u128 packing.
                    let start = consumed << 4;
                    let avail = total_qw - consumed;
                    let mut used = 0usize;
                    for chunk in bytes[start..start + (avail << 4)].as_chunks::<16>().0 {
                        let lo = u64::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                            chunk[7],
                        ]);
                        let hi = u64::from_le_bytes([
                            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13],
                            chunk[14], chunk[15],
                        ]);
                        self.emit_reglist_dword(lo, gs, now);
                        used += 1;
                        if !self.in_tag_data {
                            break;
                        }
                        self.emit_reglist_dword(hi, gs, now);
                        if !self.in_tag_data {
                            break;
                        }
                    }
                    consumed += used;
                    continue;
                } else if self.tag_flg >= 2 {
                    // IMAGE batch loop in 64-qword stack chunks.
                    let n = (total_qw - consumed).min(usize::from(self.tag_nloop_rem));
                    if n > 0 {
                        let mut rem = n;
                        let mut off = consumed << 4;
                        let mut buf = [0u128; 64];
                        while rem > 0 {
                            let take = rem.min(64);
                            for (slot, chunk) in buf[..take]
                                .iter_mut()
                                .zip(bytes[off..off + (take << 4)].as_chunks::<16>().0)
                            {
                                *slot = u128::from_le_bytes(*chunk);
                            }
                            gs.write_image_qwords(&buf[..take], now);
                            off += take << 4;
                            rem -= take;
                        }
                        consumed += n;
                        self.tag_nloop_rem -= n as u16;
                        if self.tag_nloop_rem == 0 {
                            self.finish_tag();
                        }
                        continue;
                    }
                }
            } else {
                let off = consumed << 4;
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
                let hi = u64::from_le_bytes([
                    bytes[off + 8],
                    bytes[off + 9],
                    bytes[off + 10],
                    bytes[off + 11],
                    bytes[off + 12],
                    bytes[off + 13],
                    bytes[off + 14],
                    bytes[off + 15],
                ]);
                self.begin_tag_parts(lo, hi, gs, now);
                consumed += 1;
                continue;
            }
            let off = consumed << 4;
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
            let hi = u64::from_le_bytes([
                bytes[off + 8],
                bytes[off + 9],
                bytes[off + 10],
                bytes[off + 11],
                bytes[off + 12],
                bytes[off + 13],
                bytes[off + 14],
                bytes[off + 15],
            ]);
            let qw = u128::from(lo) | (u128::from(hi) << 64);
            self.process_qword(qw, gs, now);
            consumed += 1;
        }
        consumed
    }

    /// Refreshes cached `GIF_STAT` after a [`Self::feed_qword_fast`] burst.
    #[inline]
    pub fn finish_burst(&mut self) {
        self.refresh_stat();
    }

    /// Feeds one quadword on `path` (`Path1`, `Path2`, or `Path3`) into `gs`.
    ///
    /// Returns `true` if the quadword was accepted and processed, or `false` if
    /// the GIF is paused or another path owns the GIF (in which case `path` is
    /// queued in the arbiter).
    pub fn feed_qword<G: GsInput>(
        &mut self,
        path: GifPath,
        qw: Qword,
        gs: &mut G,
        now: Cycle,
    ) -> bool {
        self.catch_up(now);
        if self.is_paused() || self.dir_gs_to_ee {
            self.arbiter.queue(path);
            self.refresh_stat();
            return false;
        }
        if self.arbiter.active() != Some(path) {
            self.arbiter.queue(path);
            if self.arbiter.choose() != Some(path) {
                self.refresh_stat();
                return false;
            }
        }
        self.process_qword(qw, gs, now);
        self.refresh_stat();
        true
    }

    /// Feeds as many quadwords as accepted from `qwords` on `path` into `gs`,
    /// returning how many were consumed.
    pub fn feed_slice<G: GsInput>(
        &mut self,
        path: GifPath,
        qwords: &[Qword],
        gs: &mut G,
        now: Cycle,
    ) -> usize {
        if qwords.is_empty() {
            return 0;
        }
        self.catch_up(now);
        if self.is_paused() || self.dir_gs_to_ee {
            self.arbiter.queue(path);
            self.refresh_stat();
            return 0;
        }
        let mut consumed = 0;
        while consumed < qwords.len() {
            if self.arbiter.active() != Some(path) {
                self.arbiter.queue(path);
                if self.arbiter.choose() != Some(path) {
                    break;
                }
            }
            if self.in_tag_data && matches!(GifFormat::from_flg(self.tag_flg), GifFormat::Image) {
                let n = (qwords.len() - consumed).min(usize::from(self.tag_nloop_rem));
                for &qw in &qwords[consumed..consumed + n] {
                    gs.write_image(qw as u64, now);
                    gs.write_image((qw >> 64) as u64, now);
                }
                consumed += n;
                self.tag_nloop_rem -= n as u16;
                if self.tag_nloop_rem == 0 {
                    self.finish_tag();
                }
                continue;
            }
            self.process_qword(qwords[consumed], gs, now);
            consumed += 1;
        }
        self.refresh_stat();
        consumed
    }

    /// Drains quadwords waiting in the PATH3 FIFO into `gs` whenever the GIF
    /// is not paused, PATH3 is unmasked, and the arbiter grants PATH3 the bus.
    /// Returns how many quadwords were sent to `gs`.
    pub fn drain_path3<G: GsInput>(&mut self, gs: &mut G, now: Cycle) -> usize {
        self.catch_up(now);
        if self.fifo_len == 0 || self.is_paused() || self.dir_gs_to_ee {
            self.refresh_stat();
            return 0;
        }
        let mut drained = 0;
        while self.fifo_len > 0 {
            if self.arbiter.active() != Some(GifPath::Path3) {
                self.arbiter.queue(GifPath::Path3);
                if self.arbiter.choose() != Some(GifPath::Path3) {
                    break;
                }
            }
            if self.in_tag_data && matches!(GifFormat::from_flg(self.tag_flg), GifFormat::Image) {
                let n = usize::from(self.fifo_len).min(usize::from(self.tag_nloop_rem));
                let mut batch = [0u128; PATH3_FIFO_QWORDS];
                for slot in &mut batch[..n] {
                    let idx = usize::from(self.fifo_head);
                    let lo = self.fifo_lo[idx];
                    let hi = self.fifo_hi[idx];
                    self.fifo_head = ((idx + 1) % PATH3_FIFO_QWORDS) as u8;
                    *slot = u128::from(lo) | (u128::from(hi) << 64);
                }
                gs.write_image_qwords(&batch[..n], now);
                self.fifo_len -= n as u8;
                drained += n;
                self.tag_nloop_rem -= n as u16;
                if self.tag_nloop_rem == 0 {
                    self.finish_tag();
                }
                if self.arbiter.active().is_none() && self.fifo_len > 0 {
                    self.arbiter.queue(GifPath::Path3);
                }
                continue;
            }
            let Some(qw) = self.pop_path3_fifo() else {
                break;
            };
            self.process_qword(qw, gs, now);
            drained += 1;
            // If PATH3 just ended a packet and still has buffered data, re-queue
            // it so a higher-priority waiting path can take the next turn.
            if self.arbiter.active().is_none() && self.fifo_len > 0 {
                self.arbiter.queue(GifPath::Path3);
            }
        }
        if self.fifo_len == 0 && self.arbiter.active() != Some(GifPath::Path3) {
            self.arbiter.unqueue(GifPath::Path3);
        }
        self.refresh_stat();
        drained
    }

    /// Pulls available 64-bit doubleword pairs from `gs` into the PATH3 FIFO
    /// when `dir_gs_to_ee` is set (GS->EE local-to-host transfer; ps2tek, "GS
    /// Transfers" and "GIF I/O"). Returns how many quadwords were buffered.
    pub fn pump_gs_to_ee<G: GsInput>(&mut self, gs: &mut G, now: Cycle) -> usize {
        self.catch_up(now);
        if self.is_paused() || !self.dir_gs_to_ee {
            return 0;
        }
        let mut pulled = 0;
        while usize::from(self.fifo_len) < PATH3_FIFO_QWORDS {
            let Some(lo) = gs.read_image(now) else {
                break;
            };
            let hi = gs.read_image(now).unwrap_or(0);
            let qw = u128::from(lo) | (u128::from(hi) << 64);
            let tail =
                (usize::from(self.fifo_head) + usize::from(self.fifo_len)) % PATH3_FIFO_QWORDS;
            self.fifo_lo[tail] = qw as u64;
            self.fifo_hi[tail] = (qw >> 64) as u64;
            self.fifo_len += 1;
            pulled += 1;
        }
        self.refresh_stat();
        pulled
    }

    /// Direct PATH3 DMA `ToPeer` fast-path that streams GIFtags and `IMAGE` /
    /// `PACKED` / `REGLIST` quadword bursts straight into `gs` without bouncing
    /// through the 16-qword PATH3 FIFO when PATH3 owns the bus and the FIFO is empty.
    pub fn transfer_qwords_path3_direct<G: GsInput>(
        &mut self,
        data: &[Qword],
        gs: &mut G,
        now: Cycle,
    ) -> usize {
        if self.fifo_len != 0 || self.is_paused() || self.dir_gs_to_ee || data.is_empty() {
            return 0;
        }
        if self.arbiter.active() != Some(GifPath::Path3) {
            self.arbiter.queue(GifPath::Path3);
            if self.arbiter.choose() != Some(GifPath::Path3) {
                return 0;
            }
        }
        self.catch_up(now);
        let mut pos = 0usize;
        while pos < data.len() {
            if self.arbiter.active() != Some(GifPath::Path3) {
                self.arbiter.queue(GifPath::Path3);
                if self.arbiter.choose() != Some(GifPath::Path3) {
                    break;
                }
            }
            if self.in_tag_data {
                if matches!(GifFormat::from_flg(self.tag_flg), GifFormat::Image) {
                    let n = (data.len() - pos).min(usize::from(self.tag_nloop_rem));
                    if n > 0 {
                        gs.write_image_qwords(&data[pos..pos + n], now);
                        pos += n;
                        self.tag_nloop_rem -= n as u16;
                        if self.tag_nloop_rem == 0 {
                            self.finish_tag();
                        }
                        continue;
                    }
                } else if self.tag_flg == 0
                    && self.tag_reg_idx == 0
                    && self.tag_nregs == 1
                    && (self.tag_regs & 0xF) == u64::from(packed_reg::AD)
                {
                    let n = (data.len() - pos).min(usize::from(self.tag_nloop_rem));
                    if n > 0 {
                        for &qw in &data[pos..pos + n] {
                            let lo = qw as u64;
                            let addr = ((qw >> 64) & 0xFF) as u8;
                            if addr == gs_reg::HWREG {
                                gs.write_image(lo, now);
                            } else {
                                gs.write_reg(addr, lo, now);
                            }
                        }
                        pos += n;
                        self.tag_nloop_rem -= n as u16;
                        if self.tag_nloop_rem == 0 {
                            self.finish_tag();
                        }
                        continue;
                    }
                }
            }
            self.process_qword(data[pos], gs, now);
            pos += 1;
        }
        if self.arbiter.active() != Some(GifPath::Path3) {
            self.arbiter.unqueue(GifPath::Path3);
        }
        self.refresh_stat();
        pos
    }

    /// Direct zero-copy PATH3 DMA `ToPeer` fast-path from a contiguous
    /// 16-byte-aligned byte slice straight into `gs` when PATH3 owns the bus
    /// and the 16-qword FIFO is empty.
    pub fn transfer_bytes_path3_direct<G: GsInput>(
        &mut self,
        bytes: &[u8],
        gs: &mut G,
        now: Cycle,
    ) -> usize {
        let total_qw = bytes.len() >> 4;
        if self.fifo_len != 0 || self.is_paused() || self.dir_gs_to_ee || total_qw == 0 {
            return 0;
        }
        if self.arbiter.active() != Some(GifPath::Path3) {
            self.arbiter.queue(GifPath::Path3);
            if self.arbiter.choose() != Some(GifPath::Path3) {
                return 0;
            }
        }
        self.catch_up(now);
        let pos = self.feed_path_bytes_inner(GifPath::Path3, bytes, gs, now);
        if self.arbiter.active() != Some(GifPath::Path3) {
            self.arbiter.unqueue(GifPath::Path3);
        }
        self.refresh_stat();
        pos
    }

    /// Reads `GIF_STAT` (`10003020h`) computed from the current state (ps2tek,
    /// "GIF I/O").
    #[must_use]
    pub const fn stat_value(&self) -> u32 {
        let mut s = 0u32;
        if self.mode_mask_active {
            s |= stat::M3R;
        }
        if self.vif_mask_active {
            s |= stat::M3P;
        }
        if (self.mode & mode::IMT) != 0 {
            s |= stat::IMT;
        }
        if self.is_paused() {
            s |= stat::PSE;
        }
        // Bit 5 (IP3: PATH3 interrupted by intermittent mode?) is not known yet.
        if self.arbiter.is_queued(GifPath::Path3) {
            s |= stat::P3Q;
        }
        if self.arbiter.is_queued(GifPath::Path2) {
            s |= stat::P2Q;
        }
        if self.arbiter.is_queued(GifPath::Path1) {
            s |= stat::P1Q;
        }
        if self.arbiter.active().is_some() {
            s |= stat::OPH;
        }
        s |= ((self.arbiter.active & 0x3) as u32) << stat::APU_SHIFT;
        if self.dir_gs_to_ee {
            s |= stat::DIR;
        }
        s |= ((self.fifo_len & 0x1F) as u32) << stat::FQC_SHIFT;
        s
    }

    /// Reads `GIF_CNT` (`10003080h`, ps2tek, "GIF I/O").
    ///
    /// Bits 16..=19 encode the register descriptor in progress: `1` = lowest
    /// (`0`), `2` = 2nd lowest (`1`), ..., `15` = 15th lowest (`14`), `0` =
    /// highest (`15`). Only readable while paused by `GIF_CTRL`.
    #[must_use]
    pub const fn cnt_value(&self) -> u32 {
        if !self.is_paused() {
            return 0;
        }
        let reg_field =
            if self.in_tag_data && !matches!(GifFormat::from_flg(self.tag_flg), GifFormat::Image) {
                ((self.tag_reg_idx + 1) & 0xF) as u32
            } else {
                0
            };
        ((self.tag_nloop_rem & 0x7FFF) as u32)
            | (reg_field << 16)
            | (((self.vu_addr & 0x3FF) as u32) << 20)
    }

    /// Processes a single quadword for the currently active path.
    fn process_qword<G: GsInput>(&mut self, qw: Qword, gs: &mut G, now: Cycle) {
        if !self.in_tag_data {
            self.begin_tag(qw, gs, now);
            return;
        }
        match GifFormat::from_flg(self.tag_flg) {
            GifFormat::Packed => self.process_packed(qw, gs, now),
            GifFormat::Reglist => self.process_reglist(qw, gs, now),
            GifFormat::Image => self.process_image(qw, gs, now),
        }
    }

    /// Parses a GIFtag quadword and sets up payload state (ps2tek, "GIFtags").
    fn begin_tag<G: GsInput>(&mut self, qw: Qword, gs: &mut G, now: Cycle) {
        self.begin_tag_parts(qw as u64, (qw >> 64) as u64, gs, now);
    }

    /// Parses a GIFtag from its `(lo, hi)` 64-bit halves without `u128` packing.
    #[inline]
    fn begin_tag_parts<G: GsInput>(&mut self, lo: u64, hi: u64, gs: &mut G, now: Cycle) {
        self.last_tag = [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32];
        // ps2tek ("GIFtags"): GS Q is initialized to 1.0f when reading a GIFtag.
        self.internal_q = FLOAT_ONE_BITS;
        let nloop = (lo & 0x7FFF) as u16;
        let eop = ((lo >> 15) & 1) != 0;
        let pre = ((lo >> 46) & 1) != 0;
        let prim = ((lo >> 47) & 0x7FF) as u16;
        let flg = ((lo >> 58) & 0x3) as u8;
        let nreg_raw = ((lo >> 60) & 0xF) as u8;
        let nregs = if nreg_raw == 0 { 16 } else { nreg_raw };
        self.tag_eop = eop;
        self.tag_flg = flg;
        self.tag_nregs = nregs;
        self.tag_reg_idx = 0;
        self.tag_regs = hi;
        self.tag_nloop_rem = nloop;

        // ps2tek ("GIFtags"): When NLOOP == 0, all fields are ignored except
        // EOP and no further processing is done.
        if nloop == 0 {
            self.in_tag_data = false;
            if eop {
                self.arbiter.stop();
            }
            return;
        }

        // ps2tek ("GIFtags"): Bits 47..=57 are sent to GS PRIM if bit 46 == 1.
        // Whether PRE takes effect in IMAGE mode is not separately stated in
        // ps2tek; we apply it whenever NLOOP > 0 and PRE == 1.
        if pre {
            gs.write_reg(gs_reg::PRIM, u64::from(prim), now);
        }
        self.in_tag_data = true;
    }

    /// Processes one quadword in `PACKED` format (ps2tek, "GIF Data Formats").
    fn process_packed<G: GsInput>(&mut self, qw: Qword, gs: &mut G, now: Cycle) {
        let reg = reg_descriptor(self.tag_regs, self.tag_reg_idx);
        let lo = qw as u64;
        let hi = (qw >> 64) as u64;
        match reg {
            packed_reg::PRIM => gs.write_reg(gs_reg::PRIM, lo & 0x7FF, now),
            packed_reg::RGBA => {
                let r = lo & 0xFF;
                let g = (lo >> 32) & 0xFF;
                let b = hi & 0xFF;
                let a = (hi >> 32) & 0xFF;
                let val = r | (g << 8) | (b << 16) | (a << 24) | (u64::from(self.internal_q) << 32);
                gs.write_reg(gs_reg::RGBAQ, val, now);
            }
            packed_reg::STQ => {
                // ps2tek: bits 0..=31 S, 32..=63 T, 64..=95 Q.
                self.internal_q = (hi & 0xFFFF_FFFF) as u32;
                gs.write_reg(gs_reg::ST, lo, now);
            }
            packed_reg::UV => {
                let u = lo & 0x3FFF;
                let v = (lo >> 32) & 0x3FFF;
                gs.write_reg(gs_reg::UV, u | (v << 16), now);
            }
            packed_reg::XYZF2 | packed_reg::XYZF3 => {
                // ps2tek: X 0..=15, Y 32..=47, Z 68..=91 (24-bit), F 100..=107,
                // bit 111 disables drawing on XYZF2 (1=XYZF3, 0=XYZF2); XYZF3
                // always disables drawing.
                let x = lo & 0xFFFF;
                let y = (lo >> 32) & 0xFFFF;
                let z = (hi >> 4) & 0xFF_FFFF;
                let f = (hi >> 36) & 0xFF;
                let adc = reg == packed_reg::XYZF3 || ((hi >> 47) & 1) != 0;
                let val = x | (y << 16) | (z << 32) | (f << 56);
                let target = if adc { gs_reg::XYZF3 } else { gs_reg::XYZF2 };
                gs.write_reg(target, val, now);
            }
            packed_reg::XYZ2 | packed_reg::XYZ3 => {
                // ps2tek: X 0..=15, Y 32..=47, Z 64..=95 (32-bit), bit 111
                // disables drawing on XYZ2 (1=XYZ3, 0=XYZ2); XYZ3 always
                // disables drawing.
                let x = lo & 0xFFFF;
                let y = (lo >> 32) & 0xFFFF;
                let z = hi & 0xFFFF_FFFF;
                let adc = reg == packed_reg::XYZ3 || ((hi >> 47) & 1) != 0;
                let val = x | (y << 16) | (z << 32);
                let target = if adc { gs_reg::XYZ3 } else { gs_reg::XYZ2 };
                gs.write_reg(target, val, now);
            }
            packed_reg::FOG => {
                // ps2tek ("GIF Data Formats"): bits 100..=107 -> F; GS FOG
                // register stores F in bits 56..=63.
                let f = (hi >> 36) & 0xFF;
                gs.write_reg(gs_reg::FOG, f << 56, now);
            }
            packed_reg::AD => {
                // ps2tek: bits 0..=63 data, bits 64..=71 register address.
                let addr = (hi & 0xFF) as u8;
                if addr == gs_reg::HWREG {
                    gs.write_image(lo, now);
                } else {
                    gs.write_reg(addr, lo, now);
                }
            }
            packed_reg::NOP => {}
            other => {
                // ps2tek: all other descriptors send the lower 64 bits directly
                // to the register and discard the upper 64 bits.
                gs.write_reg(other, lo, now);
            }
        }
        self.advance_reg();
    }

    /// Processes one quadword (up to two doublewords) in `REGLIST` format
    /// (ps2tek, "GIF Data Formats").
    fn process_reglist<G: GsInput>(&mut self, qw: Qword, gs: &mut G, now: Cycle) {
        let lo = qw as u64;
        let hi = (qw >> 64) as u64;
        self.emit_reglist_dword(lo, gs, now);
        if !self.in_tag_data {
            // ps2tek: when NREGS * NLOOP is odd, the last doubleword is
            // discarded.
            return;
        }
        self.emit_reglist_dword(hi, gs, now);
    }

    /// Emits one 64-bit doubleword in `REGLIST` format and advances the loop.
    fn emit_reglist_dword<G: GsInput>(&mut self, dw: u64, gs: &mut G, now: Cycle) {
        let reg = reg_descriptor(self.tag_regs, self.tag_reg_idx);
        if reg != packed_reg::NOP {
            gs.write_reg(reg, dw, now);
        }
        self.advance_reg();
    }

    /// Processes one quadword (two `HWREG` doublewords) in `IMAGE` format
    /// (ps2tek, "GIF Data Formats").
    fn process_image<G: GsInput>(&mut self, qw: Qword, gs: &mut G, now: Cycle) {
        gs.write_image_qwords(&[qw], now);
        self.tag_nloop_rem = self.tag_nloop_rem.saturating_sub(1);
        if self.tag_nloop_rem == 0 {
            self.finish_tag();
        }
    }

    /// Advances the register descriptor index and `NLOOP` counter.
    fn advance_reg(&mut self) {
        self.tag_reg_idx += 1;
        if self.tag_reg_idx >= self.tag_nregs {
            self.tag_reg_idx = 0;
            self.tag_nloop_rem = self.tag_nloop_rem.saturating_sub(1);
            if self.tag_nloop_rem == 0 {
                self.finish_tag();
            }
        }
    }

    /// Finishes the current GIFtag, stopping the active path on `EOP`.
    fn finish_tag(&mut self) {
        self.in_tag_data = false;
        if self.tag_eop {
            self.arbiter.stop();
        }
    }

    /// Updates `arbiter.path3_masked` from both mask sources and refreshes
    /// `GIF_STAT`.
    fn sync_path3_mask(&mut self) {
        self.arbiter.path3_masked = self.mode_mask_active || self.vif_mask_active;
        self.refresh_stat();
    }

    /// Synchronizes cached `self.stat` with [`Self::stat_value`].
    fn refresh_stat(&mut self) {
        self.stat = self.stat_value();
    }

    /// Handles a write to `GIF_CTRL` (`10003000h`; ps2tek, "GIF I/O").
    fn write_ctrl(&mut self, value: u32) {
        if (value & ctrl::RST) != 0 {
            self.arbiter.reset_paths();
            self.in_tag_data = false;
            self.tag_nloop_rem = 0;
            self.tag_eop = false;
            self.tag_flg = 0;
            self.tag_nregs = 0;
            self.tag_reg_idx = 0;
            self.tag_regs = 0;
            self.vu_addr = 0;
            self.p3cnt = 0;
            self.p3tag = 0;
            self.last_tag = [0; 4];
            self.fifo_head = 0;
            self.fifo_len = 0;
            self.internal_q = FLOAT_ONE_BITS;
        }
        self.ctrl = value & ctrl::PSE;
        self.refresh_stat();
    }

    /// Handles a write to `GIF_MODE` (`10003010h`; ps2tek, "GIF I/O").
    fn write_mode(&mut self, value: u32) {
        self.mode = value & (mode::M3R | mode::IMT);
        if (value & mode::M3R) != 0 {
            if self.path3_dma_active {
                // ps2tek: When PATH3 is masked by GIF_MODE and GIF DMA is
                // ongoing, the mask applies once GIF DMA ends its transfer.
                self.mode_mask_pending = true;
            } else {
                self.mode_mask_active = true;
                self.mode_mask_pending = false;
            }
        } else {
            self.mode_mask_active = false;
            self.mode_mask_pending = false;
        }
        self.sync_path3_mask();
    }

    /// Reads one 32-bit GIF I/O register at `offset` in
    /// [`ps2_types::map::IoBlock::Gif`] (ps2tek, "GIF I/O").
    fn read_reg32(&self, off: u32) -> u32 {
        let paused = self.is_paused();
        match off & !0xF {
            offset::STAT => self.stat_value(),
            offset::TAG0 if paused => self.last_tag[0],
            offset::TAG1 if paused => self.last_tag[1],
            offset::TAG2 if paused => self.last_tag[2],
            offset::TAG3 if paused => self.last_tag[3],
            offset::CNT => self.cnt_value(),
            offset::P3CNT if paused => self.p3cnt,
            offset::P3TAG if paused => self.p3tag,
            _ => 0,
        }
    }

    /// Writes one 32-bit GIF I/O register at `offset` in
    /// [`ps2_types::map::IoBlock::Gif`] (ps2tek, "GIF I/O").
    fn write_reg32(&mut self, off: u32, value: u32) {
        match off & !0xF {
            offset::CTRL => self.write_ctrl(value),
            offset::MODE => self.write_mode(value),
            _ => {}
        }
    }
}

impl Timed for Gif {
    /// The GIF has no autonomous timer or interrupt; its per-quadword cycle
    /// latency is not known (ps2tek gives none; see `docs/hw/gif.md`).
    #[inline]
    fn next_event(&self) -> Cycle {
        NEVER
    }

    fn catch_up(&mut self, to: Cycle) {
        if to > self.at {
            self.at = to;
        }
    }
}

impl Device for Gif {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.catch_up(now);
        let shift = (offset & 3) * 8;
        // Access cost not known (ps2tek gives no I/O register latency).
        (((self.read_reg32(offset) >> shift) & 0xFF) as u8, 0)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.catch_up(now);
        let shift = (offset & 2) * 8;
        (((self.read_reg32(offset) >> shift) & 0xFFFF) as u16, 0)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.catch_up(now);
        (self.read_reg32(offset), 0)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        self.catch_up(now);
        (u64::from(self.read_reg32(offset)), 0)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        self.catch_up(now);
        (u128::from(self.read_reg32(offset)), 0)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.catch_up(now);
        let shift = (offset & 3) * 8;
        self.write_reg32(offset, u32::from(value) << shift);
        0
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.catch_up(now);
        let shift = (offset & 2) * 8;
        self.write_reg32(offset, u32::from(value) << shift);
        0
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg32(offset, value);
        0
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg32(offset, value as u32);
        0
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg32(offset, value as u32);
        0
    }
}

impl DmaPeer for Gif {
    /// PATH3 requests DMA whenever the GIF is not paused and the 16-quadword
    /// FIFO can accept (EE->GS) or provide (GS->EE) data. Even when PATH3 is
    /// masked, the FIFO accepts up to 16 quadwords from DMA (ps2tek, "GIF
    /// PATH3 Masking").
    fn dreq(&mut self, now: Cycle) -> bool {
        self.catch_up(now);
        if self.is_paused() {
            return false;
        }
        if self.dir_gs_to_ee {
            self.fifo_len > 0
        } else {
            usize::from(self.fifo_len) < PATH3_FIFO_QWORDS
        }
    }

    fn transfer_qwords(&mut self, dir: Direction, data: &mut [Qword], now: Cycle) -> usize {
        self.catch_up(now);
        if self.is_paused() || data.is_empty() {
            return 0;
        }
        let mut moved = 0;
        match dir {
            Direction::ToPeer => {
                if self.dir_gs_to_ee {
                    return 0;
                }
                self.path3_dma_active = true;
                for &qw in data.iter() {
                    if !self.push_path3_fifo(qw) {
                        break;
                    }
                    moved += 1;
                }
            }
            Direction::FromPeer => {
                if !self.dir_gs_to_ee {
                    return 0;
                }
                self.path3_dma_active = true;
                for slot in data.iter_mut() {
                    let Some(qw) = self.pop_path3_fifo() else {
                        break;
                    };
                    *slot = qw;
                    moved += 1;
                }
                self.refresh_stat();
            }
        }
        moved
    }

    fn end(&mut self, now: Cycle) {
        self.catch_up(now);
        self.path3_dma_active = false;
        if self.mode_mask_pending {
            self.mode_mask_active = true;
            self.mode_mask_pending = false;
            self.sync_path3_mask();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_types::sched::lazy_matches_stepped;

    /// Records every `GsInput` call from the GIF for assertions.
    #[derive(Default)]
    struct MockGs {
        regs: Vec<(u8, u64)>,
        images: Vec<u64>,
        read_queue: Vec<u64>,
    }

    impl GsInput for MockGs {
        fn write_reg(&mut self, reg: u8, value: u64, _now: Cycle) {
            self.regs.push((reg, value));
        }

        fn write_image(&mut self, value: u64, _now: Cycle) {
            self.images.push(value);
        }

        fn read_image(&mut self, _now: Cycle) -> Option<u64> {
            if self.read_queue.is_empty() { None } else { Some(self.read_queue.remove(0)) }
        }
    }

    fn make_tag(
        nloop: u16,
        eop: bool,
        pre: bool,
        prim: u16,
        flg: u8,
        nregs: u8,
        regs: u64,
    ) -> Qword {
        let lo = u64::from(nloop & 0x7FFF)
            | (u64::from(eop) << 15)
            | (u64::from(pre) << 46)
            | (u64::from(prim & 0x7FF) << 47)
            | (u64::from(flg & 0x3) << 58)
            | (u64::from(nregs & 0xF) << 60);
        u128::from(lo) | (u128::from(regs) << 64)
    }

    #[test]
    fn the_saved_layout_of_the_gif_is_pinned() {
        let mut io = StateIo::probe();
        Gif::default().state_section(&mut io);
        let expected = format!(
            "GIF v1{{8,4,4,4,4,4,4,4,4,4,1,1,1,1,1,1,1,1,1,2,1,1,1,1,8,2,4,{}{}1,1,}}",
            "8,".repeat(PATH3_FIFO_QWORDS),
            "8,".repeat(PATH3_FIFO_QWORDS),
        );
        assert_eq!(io.shape(), expected);
    }

    #[test]
    fn gif_savestate_round_trip_preserves_state() {
        let mut gif = Gif::new();
        gif.at = 12_345;
        gif.write32(offset::MODE, mode::IMT, 100);
        gif.set_vif_path3_mask(true);
        assert!(gif.push_path3_fifo(0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00));
        let mut io = StateIo::save();
        gif.state_section(&mut io);
        let bytes = io.into_bytes();

        let mut loaded = Gif::new();
        let mut load_io = StateIo::load(bytes);
        loaded.state_section(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert_eq!(loaded, gif);
    }

    #[test]
    fn gif_lazy_catch_up_matches_stepped() {
        let gif = Gif::new();
        assert!(lazy_matches_stepped(&gif, 0, 500));
    }

    #[test]
    fn path1_goes_before_path2_and_path3() {
        let mut arbiter = Arbiter::default();
        arbiter.queue(GifPath::Path3);
        arbiter.queue(GifPath::Path1);
        arbiter.queue(GifPath::Path2);
        assert_eq!(arbiter.choose(), Some(GifPath::Path1));
        arbiter.stop();
        assert_eq!(arbiter.choose(), Some(GifPath::Path2));
        arbiter.stop();
        assert_eq!(arbiter.choose(), Some(GifPath::Path3));
        arbiter.stop();
        assert_eq!(arbiter.choose(), None);
    }

    #[test]
    fn a_running_path_is_not_taken_over() {
        let mut arbiter = Arbiter::default();
        arbiter.queue(GifPath::Path3);
        assert_eq!(arbiter.choose(), Some(GifPath::Path3));
        arbiter.queue(GifPath::Path1);
        assert_eq!(arbiter.choose(), Some(GifPath::Path3));
    }

    #[test]
    fn a_masked_path3_waits() {
        let mut arbiter = Arbiter { path3_masked: true, ..Arbiter::default() };
        arbiter.queue(GifPath::Path3);
        assert_eq!(arbiter.choose(), None);
        arbiter.path3_masked = false;
        assert_eq!(arbiter.choose(), Some(GifPath::Path3));
    }

    #[test]
    fn giftag_nloop_zero_ignores_pre_and_respects_eop() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        // NLOOP=0, EOP=true, PRE=true, PRIM=3 (should be ignored per ps2tek).
        let tag = make_tag(0, true, true, 3, 0, 1, 0xE);
        assert!(gif.feed_qword(GifPath::Path1, tag, &mut gs, 10));
        assert!(gs.regs.is_empty());
        assert_eq!(gif.arbiter.active(), None);
    }

    #[test]
    fn packed_mode_unpacks_rgba_stq_uv_xyz2_xyzf2_fog_ad_and_nop() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        // 9 descriptors: STQ(2), RGBA(1), UV(3), XYZF2(4), XYZ2(5), FOG(A),
        // A+D(E), NOP(F), and descriptor 8 = PRIM(0x0) in bits 32..=35.
        let regs = 0x2
            | (0x1 << 4)
            | (0x3 << 8)
            | (0x4 << 12)
            | (0x5 << 16)
            | (0xA << 20)
            | (0xE << 24)
            | (0xF << 28);
        let tag = make_tag(1, true, true, 0x03, 0, 9, regs);
        let q_bits = 2.0_f32.to_bits();
        let s_bits = 0.5_f32.to_bits();
        let t_bits = 0.25_f32.to_bits();
        let stq_qw = u128::from(s_bits) | (u128::from(t_bits) << 32) | (u128::from(q_bits) << 64);
        let rgba_qw = u128::from(0x12u64)
            | (u128::from(0x34u64) << 32)
            | (u128::from(0x56u64) << 64)
            | (u128::from(0x78u64) << 96);
        let uv_qw = u128::from(0x123u64) | (u128::from(0x456u64) << 32);
        // XYZF2 with ADC=1 -> should target XYZF3 (0x0C).
        let xyzf_qw = u128::from(0x0100u64)
            | (u128::from(0x0200u64) << 32)
            | (u128::from(0xAB_CDEFu64) << 68)
            | (u128::from(0x99u64) << 100)
            | (1u128 << 111);
        // XYZ2 with ADC=0 -> targets XYZ2 (0x05).
        let xyz2_qw = u128::from(0x0300u64)
            | (u128::from(0x0400u64) << 32)
            | (u128::from(0x1122_3344u64) << 64);
        let fog_qw = u128::from(0x5Au64) << 100;
        let ad_qw = u128::from(0xDEAD_BEEF_CAFE_BABEu64) | (u128::from(0x4Cu64) << 64);
        let nop_qw = u128::MAX;
        let prim_qw = u128::from(0x06u64);

        let packet =
            [tag, stq_qw, rgba_qw, uv_qw, xyzf_qw, xyz2_qw, fog_qw, ad_qw, nop_qw, prim_qw];
        assert_eq!(gif.feed_slice(GifPath::Path1, &packet, &mut gs, 20), packet.len());
        assert_eq!(gif.arbiter.active(), None);
        assert_eq!(
            gs.regs,
            vec![
                (gs_reg::PRIM, 0x03),
                (gs_reg::ST, u64::from(s_bits) | (u64::from(t_bits) << 32)),
                (gs_reg::RGBAQ, 0x7856_3412 | (u64::from(q_bits) << 32)),
                (gs_reg::UV, 0x0123 | (0x0456 << 16)),
                (gs_reg::XYZF3, 0x0100 | (0x0200 << 16) | (0xAB_CDEF << 32) | (0x99 << 56)),
                (gs_reg::XYZ2, 0x0300 | (0x0400 << 16) | (0x1122_3344 << 32)),
                (gs_reg::FOG, 0x5A << 56),
                (0x4C, 0xDEAD_BEEF_CAFE_BABE),
                (gs_reg::PRIM, 0x06),
            ]
        );
    }

    #[test]
    fn giftag_initializes_q_to_one() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        // Set Q to 5.0 in first tag, then read a second tag that only writes RGBA.
        let tag1 = make_tag(1, true, false, 0, 0, 1, 0x2);
        let stq = u128::from(5.0_f32.to_bits()) << 64;
        let tag2 = make_tag(1, true, false, 0, 0, 1, 0x1);
        let rgba = 0xFFu128;
        assert_eq!(gif.feed_slice(GifPath::Path2, &[tag1, stq, tag2, rgba], &mut gs, 30), 4);
        assert_eq!(gs.regs[1], (gs_reg::RGBAQ, 0xFF | (u64::from(FLOAT_ONE_BITS) << 32)));
    }

    #[test]
    fn reglist_mode_discards_trailing_doubleword_when_count_is_odd() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        // NLOOP=1, NREGS=3 (odd): RGBAQ(1), XYZ2(5), XYZ2(5).
        let tag = make_tag(1, true, false, 0, 1, 3, 0x1 | (0x5 << 4) | (0x5 << 8));
        let qw0 = u128::from(0x1111u64) | (u128::from(0x2222u64) << 64);
        let qw1 = u128::from(0x3333u64) | (u128::from(0x9999u64) << 64);
        assert_eq!(gif.feed_slice(GifPath::Path2, &[tag, qw0, qw1], &mut gs, 40), 3);
        assert_eq!(
            gs.regs,
            vec![(gs_reg::RGBAQ, 0x1111), (gs_reg::XYZ2, 0x2222), (gs_reg::XYZ2, 0x3333)]
        );
        assert_eq!(gif.arbiter.active(), None);
    }

    #[test]
    fn image_mode_sends_two_hwreg_doublewords_per_quadword() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        let tag = make_tag(2, true, false, 0, 2, 0, 0);
        let qw0 =
            u128::from(0xAAAA_BBBB_CCCC_DDDDu64) | (u128::from(0x1111_2222_3333_4444u64) << 64);
        let qw1 =
            u128::from(0x5555_6666_7777_8888u64) | (u128::from(0x9999_0000_EEEE_FFFFu64) << 64);
        assert!(gif.feed_qword(GifPath::Path3, tag, &mut gs, 50));
        assert!(gif.path3_in_image_mode());
        assert_eq!(gif.feed_slice(GifPath::Path3, &[qw0, qw1], &mut gs, 52), 2);
        assert!(!gif.path3_in_image_mode());
        assert_eq!(
            gs.images,
            vec![
                0xAAAA_BBBB_CCCC_DDDD,
                0x1111_2222_3333_4444,
                0x5555_6666_7777_8888,
                0x9999_0000_EEEE_FFFF,
            ]
        );
    }

    #[test]
    fn path3_fifo_accepts_16_qwords_while_masked_and_drains_when_unmasked() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        // Mask PATH3 via VIF1 before DMA starts (ps2tek, "GIF PATH3 Masking").
        gif.set_vif_path3_mask(true);
        assert_ne!(gif.read32(offset::STAT, 0).0 & stat::M3P, 0);

        let tag = make_tag(15, true, false, 0, 2, 0, 0);
        let mut dma_buf = [0u128; 17];
        dma_buf[0] = tag;
        for (i, slot) in dma_buf[1..].iter_mut().enumerate() {
            *slot = u128::from(i as u64 + 1);
        }
        assert!(gif.dreq(10));
        // Only 16 quadwords fit in the PATH3 FIFO.
        assert_eq!(gif.transfer_qwords(Direction::ToPeer, &mut dma_buf, 10), 16);
        assert!(!gif.dreq(10));
        assert_eq!(gif.fifo_qwords(), 16);
        assert_eq!(gif.drain_path3(&mut gs, 12), 0);
        assert!(gs.images.is_empty());

        // Lift mask: all 16 quadwords (1 tag + 15 IMAGE qwords = 30 dwords) drain.
        gif.set_vif_path3_mask(false);
        assert_eq!(gif.drain_path3(&mut gs, 20), 16);
        assert_eq!(gs.images.len(), 30);
        assert_eq!(gif.fifo_qwords(), 0);
        assert!(gif.dreq(20));
    }

    #[test]
    fn gif_mode_path3_mask_waits_until_ongoing_dma_ends() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        let tag = make_tag(1, true, false, 0, 2, 0, 0);
        let mut buf = [tag, 42u128];
        assert_eq!(gif.transfer_qwords(Direction::ToPeer, &mut buf, 10), 2);
        // Mask PATH3 via GIF_MODE while DMA is still active: must defer!
        gif.write32(offset::MODE, mode::M3R, 12);
        assert!(!gif.arbiter.path3_masked);
        assert_eq!(gif.drain_path3(&mut gs, 14), 2);
        assert_eq!(gs.images.len(), 2);

        // When DMA ends, the pending mask activates.
        gif.end(16);
        assert!(gif.arbiter.path3_masked);
        assert_ne!(gif.read32(offset::STAT, 16).0 & stat::M3R, 0);

        // Mismatched direction or empty transfer must not leave path3_dma_active set.
        let mut idle_gif = Gif::new();
        let mut empty: [u128; 0] = [];
        assert_eq!(idle_gif.transfer_qwords(Direction::ToPeer, &mut empty, 0), 0);
        assert_eq!(idle_gif.transfer_qwords(Direction::FromPeer, &mut buf, 2), 0);
        idle_gif.write32(offset::MODE, mode::M3R, 4);
        assert!(idle_gif.arbiter.path3_masked);
    }

    #[test]
    fn path1_waits_for_running_path3_packet_then_wins_before_next_path3_packet() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        // Queue two 2-qword packets on PATH3.
        let p3_tag = make_tag(1, true, false, 0, 0, 1, 0x0);
        let p3_data1 = 1u128;
        let p3_data2 = 2u128;
        assert!(gif.push_path3_fifo(p3_tag));
        assert!(gif.push_path3_fifo(p3_data1));
        assert!(gif.push_path3_fifo(p3_tag));
        assert!(gif.push_path3_fifo(p3_data2));

        // Start PATH3 by consuming its first quadword (the tag).
        assert_eq!(gif.arbiter.choose(), Some(GifPath::Path3));
        let first = gif.pop_path3_fifo().unwrap();
        gif.process_qword(first, &mut gs, 10);

        // VU1 tries PATH1 while PATH3 is mid-packet: PATH1 must wait.
        let p1_tag = make_tag(1, true, false, 0, 0, 1, 0x0);
        let p1_data = 5u128;
        assert!(!gif.feed_qword(GifPath::Path1, p1_tag, &mut gs, 12));
        assert!(gif.arbiter.is_queued(GifPath::Path1));

        // Drain PATH3: finishes packet 1 (EOP), then sees PATH1 queued and stops!
        assert_eq!(gif.drain_path3(&mut gs, 14), 1);
        assert_eq!(gs.regs, vec![(gs_reg::PRIM, 1)]);
        assert_eq!(gif.fifo_qwords(), 2);

        // PATH1 now runs before PATH3's second packet.
        assert_eq!(gif.feed_slice(GifPath::Path1, &[p1_tag, p1_data], &mut gs, 16), 2);
        assert_eq!(gs.regs, vec![(gs_reg::PRIM, 1), (gs_reg::PRIM, 5)]);

        // Now PATH3's second packet drains.
        assert_eq!(gif.drain_path3(&mut gs, 18), 2);
        assert_eq!(gs.regs, vec![(gs_reg::PRIM, 1), (gs_reg::PRIM, 5), (gs_reg::PRIM, 2)]);
    }

    #[test]
    fn gif_tag_and_cnt_registers_are_only_readable_while_paused() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        let tag = make_tag(4, true, false, 0, 0, 2, 0x1 | (0x5 << 4));
        assert!(gif.feed_qword(GifPath::Path1, tag, &mut gs, 10));
        // Not paused: TAG0..3 and CNT read as 0.
        assert_eq!(gif.read32(offset::TAG0, 12).0, 0);
        assert_eq!(gif.read32(offset::CNT, 12).0, 0);

        // Pause via GIF_CTRL bit 3.
        gif.write32(offset::CTRL, ctrl::PSE, 14);
        assert_eq!(gif.read32(offset::TAG0, 16).0, tag as u32);
        assert_eq!(gif.read32(offset::TAG2, 16).0, (tag >> 64) as u32);
        // NLOOP remaining = 4, reg index 0 -> field value 1 (lowest).
        assert_eq!(gif.read32(offset::CNT, 16).0, 4 | (1 << 16));

        // Reset via GIF_CTRL bit 0 clears pause and state.
        gif.write32(offset::CTRL, ctrl::RST, 18);
        assert!(!gif.is_paused());
        assert_eq!(gif.arbiter.active(), None);
    }

    #[test]
    fn gs_to_ee_pump_fills_fifo_for_dma_from_peer() {
        let mut gif = Gif::new();
        let mut gs = MockGs {
            read_queue: vec![0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
            ..MockGs::default()
        };
        gif.set_direction_gs_to_ee(true);
        assert!(!gif.dreq(10));
        assert_eq!(gif.pump_gs_to_ee(&mut gs, 12), 1);
        assert!(gif.dreq(12));
        let mut out = [0u128; 2];
        assert_eq!(gif.transfer_qwords(Direction::FromPeer, &mut out, 14), 1);
        assert_eq!(
            out[0],
            u128::from(0x1111_2222_3333_4444u64) | (u128::from(0x5555_6666_7777_8888u64) << 64)
        );
    }

    #[test]
    fn giftag_nregs_zero_decodes_as_sixteen_registers() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        // 16 descriptors: 15 NOPs (0xF) followed by PRIM (0x0) in the highest nibble.
        let regs = 0x0FFF_FFFF_FFFF_FFFFu64;
        let tag = make_tag(1, true, false, 0, 0, 0, regs);
        let mut packet = [0u128; 17];
        packet[0] = tag;
        packet[16] = 0x04;
        assert_eq!(gif.feed_slice(GifPath::Path1, &packet, &mut gs, 100), 17);
        assert_eq!(gs.regs, vec![(gs_reg::PRIM, 0x04)]);
        assert_eq!(gif.arbiter.active(), None);
    }

    #[test]
    fn multi_tag_packet_holds_path_until_eop_is_set() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        let tag1 = make_tag(1, false, false, 0, 0, 1, 0x0);
        let tag2 = make_tag(1, true, false, 0, 0, 1, 0x0);
        assert_eq!(gif.feed_slice(GifPath::Path2, &[tag1, 1], &mut gs, 10), 2);
        // EOP was false: PATH2 still owns the GIF, so PATH1 must wait.
        assert_eq!(gif.arbiter.active(), Some(GifPath::Path2));
        assert!(!gif.feed_qword(GifPath::Path1, tag2, &mut gs, 12));
        // Second tag with EOP=true finishes PATH2.
        assert_eq!(gif.feed_slice(GifPath::Path2, &[tag2, 2], &mut gs, 14), 2);
        assert_eq!(gif.arbiter.active(), None);
        assert_eq!(gs.regs, vec![(gs_reg::PRIM, 1), (gs_reg::PRIM, 2)]);
    }

    #[test]
    fn packed_ad_to_hwreg_forwards_to_write_image_and_other_regs_pass_lower_64_bits() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        // Two descriptors: A+D (0xE) and TEX0_1 (0x6, passthrough).
        let tag = make_tag(1, true, false, 0, 0, 2, 0xE | (0x6 << 4));
        let ad_hwreg = u128::from(0xCAFE_BABE_1234_5678u64) | (u128::from(gs_reg::HWREG) << 64);
        let tex0_qw = u128::from(0x0011_2233_4455_6677u64) | (u128::from(0xFFFF_FFFFu64) << 64);
        assert_eq!(gif.feed_slice(GifPath::Path1, &[tag, ad_hwreg, tex0_qw], &mut gs, 10), 3);
        assert_eq!(gs.images, vec![0xCAFE_BABE_1234_5678]);
        assert_eq!(gs.regs, vec![(0x06, 0x0011_2233_4455_6677)]);
    }

    #[test]
    fn loading_out_of_range_gif_state_clamps_fifo_and_tag_cursors() {
        let mut bad = Gif::new();
        bad.fifo_head = 0xFF;
        bad.fifo_len = 0xFF;
        bad.tag_flg = 0xFF;
        bad.tag_nloop_rem = 0xFFFF;
        bad.tag_nregs = 0;
        bad.in_tag_data = true;
        bad.tag_reg_idx = 0xFF;
        bad.vu_addr = 0xFFFF;
        bad.arbiter.active = 9;
        bad.arbiter.queued = 0xFF;

        let mut io = StateIo::save();
        bad.state_section(&mut io);
        let bytes = io.into_bytes();

        let mut loaded = Gif::new();
        let mut load_io = StateIo::load(bytes);
        loaded.state_section(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert!(usize::from(loaded.fifo_head) < PATH3_FIFO_QWORDS);
        assert_eq!(usize::from(loaded.fifo_len), PATH3_FIFO_QWORDS);
        assert!(loaded.tag_flg <= 3);
        assert_eq!(loaded.tag_nloop_rem, 0x7FFF);
        assert_eq!(loaded.tag_nregs, 16);
        assert_eq!(loaded.tag_reg_idx, 15);
        assert_eq!(loaded.vu_addr, 0x3FF);
        assert_eq!(loaded.arbiter.active, 0);
        assert_eq!(loaded.arbiter.queued, 0x0E);

        // When in_tag_data with tag_nregs = 3, tag_reg_idx clamps to 2 (0..tag_nregs).
        let mut bad2 = Gif::new();
        bad2.in_tag_data = true;
        bad2.tag_nregs = 3;
        bad2.tag_reg_idx = 0xFF;
        let mut io2 = StateIo::save();
        bad2.state_section(&mut io2);
        let mut loaded2 = Gif::new();
        let mut load_io2 = StateIo::load(io2.into_bytes());
        loaded2.state_section(&mut load_io2);
        assert_eq!(load_io2.failed(), None);
        assert_eq!(loaded2.tag_reg_idx, 2);
    }

    #[test]
    fn path3_fifo_drain_clears_queued_bit_after_active_packet_ends() {
        let mut gif = Gif::new();
        let mut gs = MockGs::default();
        // Start a 2-quadword PATH3 packet (1 tag + 1 A+D data qword, EOP=1).
        let tag = make_tag(1, true, false, 0, 0, 1, 0xE);
        let data = u128::from(0x1234u64) | (u128::from(0x06u64) << 64);
        assert!(gif.push_path3_fifo(tag));
        // Drain tag first so PATH3 becomes active, then push data while PATH3 is active.
        assert_eq!(gif.drain_path3(&mut gs, 10), 1);
        assert_eq!(gif.arbiter.active(), Some(GifPath::Path3));
        assert!(gif.push_path3_fifo(data));
        assert_eq!(gif.drain_path3(&mut gs, 11), 1);
        // After EOP and empty FIFO, PATH3 must be neither active nor queued (so VIF1 FLUSHA never stalls).
        assert_eq!(gif.arbiter.active(), None);
        assert!(!gif.arbiter.is_queued(GifPath::Path3));
    }

    #[test]
    fn feed_path1_bytes_fast_paths_match_process_qword_for_stq_rgba_and_ad() {
        // Multi-tag PATH1 stream exercising A+D (0xE with HWREG), 2-reg RGBA+XYZF2
        // (0x41), and 3-reg STQ+RGBA+XYZ2 (0x512).
        let tag_ad = make_tag(2, false, false, 0, 0, 1, 0xE);
        let ad0 = u128::from(0x0011_2233_4455_6677u64) | (u128::from(0x06u64) << 64);
        let ad1 = u128::from(0xDEAD_BEEF_CAFE_BABEu64) | (u128::from(gs_reg::HWREG) << 64);

        let tag_2reg = make_tag(2, false, true, 0x04, 0, 2, 0x41);
        let rgba0 = u128::from(0x10u64)
            | (u128::from(0x20u64) << 32)
            | (u128::from(0x30u64) << 64)
            | (u128::from(0x80u64) << 96);
        let xyzf0 = u128::from(0x0100u64)
            | (u128::from(0x0200u64) << 32)
            | (u128::from(0x0012_3456u64) << 68)
            | (u128::from(0x7Fu64) << 100);
        let xyzf1 = xyzf0 | (1u128 << 111); // ADC = 1 -> XYZF3

        let tag_3reg = make_tag(2, true, true, 0x1C, 0, 3, 0x512);
        let stq0 = u128::from(0x3F00_0000u64)
            | (u128::from(0x3E80_0000u64) << 32)
            | (u128::from(0x3F80_0000u64) << 64);
        let stq1 = u128::from(0x3F40_0000u64)
            | (u128::from(0x3EC0_0000u64) << 32)
            | (u128::from(0x4000_0000u64) << 64);
        let xyz0 = u128::from(0x0300u64)
            | (u128::from(0x0400u64) << 32)
            | (u128::from(0x00AB_CDEFu64) << 64);

        let qwords = [
            tag_ad, ad0, ad1, tag_2reg, rgba0, xyzf0, rgba0, xyzf1, tag_3reg, stq0, rgba0, xyz0,
            stq1, rgba0, xyz0,
        ];
        let mut bytes = Vec::with_capacity(qwords.len() * 16);
        for &q in &qwords {
            bytes.extend_from_slice(&q.to_le_bytes());
        }

        let mut ref_gif = Gif::new();
        let mut ref_gs = MockGs::default();
        for &q in &qwords {
            assert!(ref_gif.feed_qword(GifPath::Path1, q, &mut ref_gs, 42));
        }

        let mut fast_gif = Gif::new();
        let mut fast_gs = MockGs::default();
        let consumed = fast_gif.feed_path1_bytes(&bytes, &mut fast_gs, 42);
        fast_gif.finish_burst();

        assert_eq!(consumed, qwords.len());
        assert_eq!(fast_gs.regs, ref_gs.regs);
        assert_eq!(fast_gs.images, ref_gs.images);
        assert_eq!(fast_gif.internal_q, ref_gif.internal_q);
        assert_eq!(fast_gif.stat_value(), ref_gif.stat_value());
    }

    #[test]
    fn feed_path1_bytes_uv_xyz_reglist_image_and_path3_bytes_match_process_qword() {
        // 1. PATH1: UV+RGBA+XYZF2 (0x413), UV+RGBA+XYZ2 (0x513), 1-reg XYZF2 (0x4),
        //    1-reg XYZ2 (0x5), REGLIST (odd count = 3 doublewords), and IMAGE (2 qwords).
        let uv0 = u128::from(0x0123u64) | (u128::from(0x0456u64) << 32);
        let rgba0 = u128::from(0x22u64)
            | (u128::from(0x44u64) << 32)
            | (u128::from(0x66u64) << 64)
            | (u128::from(0x80u64) << 96);
        let xyzf0 = u128::from(0x0100u64)
            | (u128::from(0x0200u64) << 32)
            | (u128::from(0x00AB_CDEFu64) << 68)
            | (u128::from(0x55u64) << 100);
        let xyzf1 = xyzf0 | (1u128 << 111);
        let xyz0 = u128::from(0x0300u64)
            | (u128::from(0x0400u64) << 32)
            | (u128::from(0x1234_5678u64) << 64);
        let xyz1 = xyz0 | (1u128 << 111);

        let tag_uv_f = make_tag(2, false, true, 0x15, 0, 3, 0x413);
        let tag_uv_z = make_tag(2, false, false, 0, 0, 3, 0x513);
        let tag_xyzf = make_tag(2, false, false, 0, 0, 1, 0x4);
        let tag_xyz = make_tag(2, false, false, 0, 0, 1, 0x5);
        // REGLIST: flg=1, nloop=1, nregs=3 (PRIM, RGBAQ, XYZ2) -> 2 qwords (4th dw ignored)
        let tag_reglist = make_tag(1, false, false, 0, 1, 3, 0x510);
        let rl0 = u128::from(0x0000_0003u64) | (u128::from(0x3F80_0000_8040_2010u64) << 64);
        let rl1 =
            u128::from(0x0001_0002_0003_0004u64) | (u128::from(0xDEAD_BEEF_CAFE_BABEu64) << 64);
        // IMAGE: flg=2, nloop=2, eop=true
        let tag_img = make_tag(2, true, false, 0, 2, 0, 0);
        let img0 =
            u128::from(0x1111_2222_3333_4444u64) | (u128::from(0x5555_6666_7777_8888u64) << 64);
        let img1 =
            u128::from(0x9999_AAAA_BBBB_CCCCu64) | (u128::from(0xDDDD_EEEE_FFFF_0000u64) << 64);

        let qwords = [
            tag_uv_f,
            uv0,
            rgba0,
            xyzf0,
            uv0,
            rgba0,
            xyzf1,
            tag_uv_z,
            uv0,
            rgba0,
            xyz0,
            uv0,
            rgba0,
            xyz1,
            tag_xyzf,
            xyzf0,
            xyzf1,
            tag_xyz,
            xyz0,
            xyz1,
            tag_reglist,
            rl0,
            rl1,
            tag_img,
            img0,
            img1,
        ];
        let mut bytes = Vec::with_capacity(qwords.len() * 16);
        for &q in &qwords {
            bytes.extend_from_slice(&q.to_le_bytes());
        }

        let mut ref_gif = Gif::new();
        let mut ref_gs = MockGs::default();
        for &q in &qwords {
            assert!(ref_gif.feed_qword(GifPath::Path1, q, &mut ref_gs, 100));
        }

        let mut fast_gif = Gif::new();
        let mut fast_gs = MockGs::default();
        let consumed = fast_gif.feed_path1_bytes(&bytes, &mut fast_gs, 100);
        fast_gif.finish_burst();

        assert_eq!(consumed, qwords.len());
        assert_eq!(fast_gs.regs, ref_gs.regs);
        assert_eq!(fast_gs.images, ref_gs.images);
        assert_eq!(fast_gif.stat_value(), ref_gif.stat_value());

        // 2. PATH3 zero-copy byte path (`transfer_bytes_path3_direct`) vs `transfer_qwords_path3_direct`.
        let p3_tag_ad = make_tag(2, false, false, 0, 0, 1, 0xE);
        let p3_ad0 = u128::from(0x00AA_BBCC_DDEE_FF00u64) | (u128::from(0x50u64) << 64);
        let p3_ad1 = u128::from(0xCAFE_BABE_1234_5678u64) | (u128::from(gs_reg::HWREG) << 64);
        let p3_qwords = [p3_tag_ad, p3_ad0, p3_ad1, tag_img, img0, img1];
        let mut p3_bytes = Vec::with_capacity(p3_qwords.len() * 16);
        for &q in &p3_qwords {
            p3_bytes.extend_from_slice(&q.to_le_bytes());
        }

        let mut p3_ref_gif = Gif::new();
        let mut p3_ref_gs = MockGs::default();
        assert_eq!(
            p3_ref_gif.transfer_qwords_path3_direct(&p3_qwords, &mut p3_ref_gs, 200),
            p3_qwords.len()
        );

        let mut p3_fast_gif = Gif::new();
        let mut p3_fast_gs = MockGs::default();
        assert_eq!(
            p3_fast_gif.transfer_bytes_path3_direct(&p3_bytes, &mut p3_fast_gs, 200),
            p3_qwords.len()
        );
        assert_eq!(p3_fast_gs.regs, p3_ref_gs.regs);
        assert_eq!(p3_fast_gs.images, p3_ref_gs.images);
        assert_eq!(p3_fast_gif.stat_value(), p3_ref_gif.stat_value());
    }

    #[test]
    fn feed_path2_words_and_five_reg_nop_padded_packed_match_stepped() {
        let nop_qw = 0xDEAD_BEEF_CAFE_BABE_1122_3344_5566_7788u128;
        let stq0 = u128::from(0x3F00_0000_3E80_0000u64) | (u128::from(0x3F80_0000u64) << 64);
        let rgba0 = u128::from(0x22u64)
            | (u128::from(0x44u64) << 32)
            | (u128::from(0x66u64) << 64)
            | (u128::from(0x80u64) << 96);
        let xyzf0 = u128::from(0x0120u64)
            | (u128::from(0x0240u64) << 32)
            | (u128::from(0x0012_3450u64) << 64)
            | (u128::from(0x7Au64) << 100);
        let xyzf1 = xyzf0 | (1u128 << 111);
        let xyz0 = u128::from(0x0300u64)
            | (u128::from(0x0400u64) << 32)
            | (u128::from(0x1234_5678u64) << 64);
        let xyz1 = xyz0 | (1u128 << 111);

        // 1. 5-register NOP-padded PACKED (`0x41F2F` and `0x51F2F`) on PATH1 and PATH3.
        let tag_5f = make_tag(2, false, true, 0x15, 0, 5, 0x4_1F2F);
        let tag_5z = make_tag(2, true, false, 0, 0, 5, 0x5_1F2F);
        let p1_qwords = [
            tag_5f, nop_qw, stq0, nop_qw, rgba0, xyzf0, nop_qw, stq0, nop_qw, rgba0, xyzf1, tag_5z,
            nop_qw, stq0, nop_qw, rgba0, xyz0, nop_qw, stq0, nop_qw, rgba0, xyz1,
        ];
        let mut p1_bytes = Vec::with_capacity(p1_qwords.len() * 16);
        for &q in &p1_qwords {
            p1_bytes.extend_from_slice(&q.to_le_bytes());
        }

        let mut ref_gif = Gif::new();
        let mut ref_gs = MockGs::default();
        for &q in &p1_qwords {
            assert!(ref_gif.feed_qword(GifPath::Path1, q, &mut ref_gs, 50));
        }

        let mut fast_gif = Gif::new();
        let mut fast_gs = MockGs::default();
        assert_eq!(fast_gif.feed_path1_bytes(&p1_bytes, &mut fast_gs, 50), p1_qwords.len());
        fast_gif.finish_burst();
        assert_eq!(fast_gs.regs, ref_gs.regs);
        assert_eq!(fast_gs.images, ref_gs.images);
        assert_eq!(fast_gif.stat_value(), ref_gif.stat_value());

        let mut p3_gif = Gif::new();
        let mut p3_gs = MockGs::default();
        assert_eq!(p3_gif.transfer_bytes_path3_direct(&p1_bytes, &mut p3_gs, 50), p1_qwords.len());
        assert_eq!(p3_gs.regs, ref_gs.regs);
        assert_eq!(p3_gs.images, ref_gs.images);

        // 2. PATH2 batched `feed_path2_words` across A+D, REGLIST, IMAGE, and fallback.
        let tag_ad = make_tag(2, false, false, 0, 0, 1, 0xE);
        let ad0 = u128::from(0x0011_2233_4455_6677u64) | (u128::from(0x50u64) << 64);
        let ad1 = u128::from(0x8899_AABB_CCDD_EEFFu64) | (u128::from(gs_reg::HWREG) << 64);
        let tag_rl = make_tag(1, false, false, 0, 1, 3, 0x510);
        let rl0 = u128::from(0x0000_0003u64) | (u128::from(0x3F80_0000_8040_2010u64) << 64);
        let rl1 = u128::from(0x0001_0002_0003_0004u64) | (u128::from(0xAAAA_BBBBu64) << 64);
        let tag_img = make_tag(3, true, false, 0, 2, 0, 0);
        let img0 = 0x1111_2222_3333_4444_5555_6666_7777_8888u128;
        let img1 = 0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000u128;
        let img2 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10u128;
        let p2_qwords = [tag_ad, ad0, ad1, tag_rl, rl0, rl1, tag_img, img0, img1, img2];
        let p2_words: Vec<[u32; 4]> = p2_qwords
            .iter()
            .map(|&q| [q as u32, (q >> 32) as u32, (q >> 64) as u32, (q >> 96) as u32])
            .collect();

        let mut p2_ref_gif = Gif::new();
        let mut p2_ref_gs = MockGs::default();
        for (i, &q) in p2_qwords.iter().enumerate() {
            assert!(p2_ref_gif.feed_qword(GifPath::Path2, q, &mut p2_ref_gs, 300 + i as u64));
        }

        let mut p2_fast_gif = Gif::new();
        let mut p2_fast_gs = MockGs::default();
        assert_eq!(p2_fast_gif.feed_path2_words(&p2_words, &mut p2_fast_gs, 300), p2_words.len());
        p2_fast_gif.finish_burst();
        assert_eq!(p2_fast_gs.regs, p2_ref_gs.regs);
        assert_eq!(p2_fast_gs.images, p2_ref_gs.images);
        assert_eq!(p2_fast_gif.stat_value(), p2_ref_gif.stat_value());
    }
}
