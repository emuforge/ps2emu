//! Plain-data VU pipeline state: FMAC hazards and flag delays, FDIV, EFU, and XGKICK.
//!
//! Source: ps2tek (`1c91660`), "VU Registers" (4-cycle MAC/CLIP flag delay) and
//! "VU Pipelining" (FMAC 6-stage pipeline and 3-cycle RAW stall, FDIV 7/13-cycle
//! latencies, VU1 EFU 11..54-cycle latencies, VU1 XGKICK double-kick stall).
//!
//! All queues are fixed-size arrays so running allocates no heap memory and the
//! entire pipeline state saves cleanly in `forge-state`.

use forge_state::state_struct;

/// Maximum pending FMAC VF writes tracked concurrently (up to 2 per cycle over 3
/// stall cycles).
pub const FMAC_HAZARD_SLOTS: usize = 6;

/// Depth of the 4-cycle FMAC MAC/CLIP flag writeback queue (ps2tek, "VU Registers").
pub const FLAG_DELAY_SLOTS: usize = 4;

/// Fixed capacity (in quadwords) of the staged XGKICK PATH1 output buffer.
///
/// The core drains staged quadwords to `ps2-gif` (`GifPath::Path1`) at each sync
/// boundary; when full, the XGKICK transfer pauses without allocating.
pub const PATH1_QUEUE_QWORDS: usize = 16;

/// One pending VF register write in the FMAC pipeline (ps2tek, "FMAC Pipeline").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FmacWrite {
    /// Target `vf` register (`1..=31`; `0` means slot unused).
    pub reg: u8,
    /// Per-field bitmask (`bit 3 = x, bit 2 = y, bit 1 = z, bit 0 = w`).
    pub mask: u8,
    /// Remaining stall cycles (`0` means writeback completed).
    pub cycles_left: u8,
}

state_struct!(FmacWrite { reg, mask, cycles_left });

/// One pending MAC/CLIP/Status flag writeback in the 4-cycle FMAC pipeline
/// (ps2tek, "VU Registers", "MAC Flags", "Clip Flags", and "Status Flags").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlagWrite {
    /// Remaining cycles until writeback (`0` means slot unused).
    pub cycles_left: u8,
    /// Whether this entry updates MAC flags (and Status Z/S/U/O).
    pub update_mac: bool,
    /// New 16-bit MAC flag value to commit.
    pub mac: u16,
    /// Whether this entry shifts a 6-bit result into the 24-bit CLIP register.
    pub update_clip: bool,
    /// 6-bit CLIP flag result (`bits 5..0 = {-z, +z, -y, +y, -x, +x}`).
    pub clip_bits: u8,
    /// Whether this entry writes sticky bits `11..6` (`0x0FC0`) of Status (`FSSET`).
    pub update_status: bool,
    /// Sticky Status bits `11..6` (`0x0FC0`) written by `FSSET`.
    pub status_sticky: u16,
}

state_struct!(
    FlagWrite { cycles_left, update_mac, mac, update_clip, clip_bits }
    skip { update_status, status_sticky }
);

/// FMAC RAW hazard tracker and 4-cycle MAC/CLIP flag delay queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FmacPipe {
    /// Pending VF writes that can stall subsequent FMAC readers up to 3 cycles.
    pub hazards: [FmacWrite; FMAC_HAZARD_SLOTS],
    /// Pending MAC/CLIP flag updates delayed by 4 cycles.
    pub flags: [FlagWrite; FLAG_DELAY_SLOTS],
}

state_struct!(FmacPipe { hazards, flags });

impl FmacPipe {
    /// Returns the number of stall cycles needed before reading `reg` with field
    /// mask `mask`.
    ///
    /// Hazard checks apply only to `vf01..=vf31` per field; `vf00`, `ACC`, `I`,
    /// `Q`, `P`, and `R` are never hazard-checked (ps2tek, "FMAC Pipeline").
    #[must_use]
    pub fn hazard_stall(&self, reg: u8, mask: u8) -> u8 {
        if reg == 0 || mask == 0 {
            return 0;
        }
        let mut stall = 0u8;
        for entry in &self.hazards {
            if entry.cycles_left > 0 && entry.reg == reg && (entry.mask & mask) != 0 {
                stall = stall.max(entry.cycles_left);
            }
        }
        stall
    }

    /// Records a new VF write that will complete after 3 stall cycles (initial
    /// counter is 4 because the pipeline ticks once at the end of the issue cycle).
    pub fn record_write(&mut self, reg: u8, mask: u8) {
        if reg == 0 || mask == 0 {
            return;
        }
        // Reuse an empty slot or overwrite the oldest slot if full.
        if let Some(slot) = self.hazards.iter_mut().find(|e| e.cycles_left == 0) {
            *slot = FmacWrite { reg, mask, cycles_left: 4 };
            return;
        }
        let mut oldest = 0usize;
        for (i, entry) in self.hazards.iter().enumerate() {
            if entry.cycles_left < self.hazards[oldest].cycles_left {
                oldest = i;
            }
        }
        self.hazards[oldest] = FmacWrite { reg, mask, cycles_left: 4 };
    }

    /// Schedules a MAC flag update to commit 4 cycles from now.
    pub fn schedule_mac(&mut self, mac: u16) {
        if let Some(slot) = self.flags.iter_mut().find(|e| e.cycles_left == 4 && !e.update_mac) {
            slot.update_mac = true;
            slot.mac = mac;
            return;
        }
        self.push_flag(FlagWrite {
            cycles_left: 4,
            update_mac: true,
            mac,
            update_clip: false,
            clip_bits: 0,
            update_status: false,
            status_sticky: 0,
        });
    }

    /// Schedules a 6-bit CLIP flag update to commit 4 cycles from now.
    pub fn schedule_clip(&mut self, clip_bits: u8) {
        let bits = clip_bits & 0x3F;
        if let Some(slot) = self.flags.iter_mut().find(|e| e.cycles_left == 4 && !e.update_clip) {
            slot.update_clip = true;
            slot.clip_bits = bits;
            return;
        }
        self.push_flag(FlagWrite {
            cycles_left: 4,
            update_mac: false,
            mac: 0,
            update_clip: true,
            clip_bits: bits,
            update_status: false,
            status_sticky: 0,
        });
    }

    /// Schedules a 4-cycle pipelined `FSSET` write to Status sticky bits `11..6`
    /// (`0x0FC0`), merging into any same-cycle slot so `FSSET` commits right
    /// after same-cycle `update_mac` while preserving non-sticky bits `5..0`.
    pub fn schedule_status_set(&mut self, sticky: u16) {
        let masked = sticky & 0x0FC0;
        if let Some(slot) = self.flags.iter_mut().find(|e| e.cycles_left == 4 && !e.update_status) {
            slot.update_status = true;
            slot.status_sticky = masked;
            return;
        }
        self.push_flag(FlagWrite {
            cycles_left: 4,
            update_mac: false,
            mac: 0,
            update_clip: false,
            clip_bits: 0,
            update_status: true,
            status_sticky: masked,
        });
    }

    /// Clears any pending pipelined `FSSET` writes (for direct COP2 `CTC2` Status
    /// writes so a stale in-flight `FSSET` cannot overwrite them).
    pub fn clear_pending_status_set(&mut self) {
        for entry in &mut self.flags {
            if entry.cycles_left > 0 && entry.update_status {
                entry.update_status = false;
                entry.status_sticky = 0;
                if !entry.update_mac && !entry.update_clip {
                    *entry = FlagWrite::default();
                }
            }
        }
    }

    fn push_flag(&mut self, write: FlagWrite) {
        if let Some(slot) = self.flags.iter_mut().find(|e| e.cycles_left == 0) {
            *slot = write;
            return;
        }
        let mut oldest = 0usize;
        for (i, entry) in self.flags.iter().enumerate() {
            if entry.cycles_left < self.flags[oldest].cycles_left {
                oldest = i;
            }
        }
        self.flags[oldest] = write;
    }

    /// Advances the FMAC pipeline by one VU cycle, committing any flags whose
    /// 4-cycle delay has elapsed.
    pub fn tick(&mut self, mac_flags: &mut u16, clip_flags: &mut u32, status_flags: &mut u16) {
        for entry in &mut self.hazards {
            if entry.cycles_left > 0 {
                entry.cycles_left -= 1;
                if entry.cycles_left == 0 {
                    entry.reg = 0;
                    entry.mask = 0;
                }
            }
        }
        for entry in &mut self.flags {
            if entry.cycles_left > 0 {
                entry.cycles_left -= 1;
                if entry.cycles_left == 0 {
                    if entry.update_mac {
                        *mac_flags = entry.mac;
                        update_status_from_mac(status_flags, entry.mac);
                    }
                    if entry.update_status {
                        *status_flags = (*status_flags & 0x003F) | (entry.status_sticky & 0x0FC0);
                    }
                    if entry.update_clip {
                        *clip_flags = ((*clip_flags << 6) | u32::from(entry.clip_bits)) & 0xFF_FFFF;
                    }
                    *entry = FlagWrite::default();
                }
            }
        }
    }

    /// Advances the FMAC pipeline by up to `max_steps` cycles in O(1),
    /// committing pending MAC/CLIP flags in exact ascending cycle order and
    /// returning the number of active cycles actually advanced (`0..=4`).
    #[inline]
    pub fn advance_by(
        &mut self,
        max_steps: u64,
        mac_flags: &mut u16,
        clip_flags: &mut u32,
        status_flags: &mut u16,
    ) -> u64 {
        if max_steps == 0 {
            return 0;
        }
        let max_haz = self.hazards[0]
            .cycles_left
            .max(self.hazards[1].cycles_left)
            .max(self.hazards[2].cycles_left)
            .max(self.hazards[3].cycles_left)
            .max(self.hazards[4].cycles_left)
            .max(self.hazards[5].cycles_left);
        let max_flag = self.flags[0]
            .cycles_left
            .max(self.flags[1].cycles_left)
            .max(self.flags[2].cycles_left)
            .max(self.flags[3].cycles_left);
        let max_left = max_haz.max(max_flag);
        if max_left == 0 {
            return 0;
        }
        let taken = max_steps.min(u64::from(max_left)) as u8;
        if max_haz > 0 {
            if max_haz <= taken {
                self.hazards = [FmacWrite::default(); FMAC_HAZARD_SLOTS];
            } else {
                for entry in &mut self.hazards {
                    if entry.cycles_left > 0 {
                        if entry.cycles_left <= taken {
                            entry.cycles_left = 0;
                            entry.reg = 0;
                            entry.mask = 0;
                        } else {
                            entry.cycles_left -= taken;
                        }
                    }
                }
            }
        }
        if max_flag > 0 {
            let any_clip_or_status = self.flags[0].update_clip
                | self.flags[1].update_clip
                | self.flags[2].update_clip
                | self.flags[3].update_clip
                | self.flags[0].update_status
                | self.flags[1].update_status
                | self.flags[2].update_status
                | self.flags[3].update_status;
            if max_flag <= taken && !any_clip_or_status {
                let mut sticky: u16 = 0;
                let mut last_cycle: u8 = 0;
                let mut last_mac: u16 = 0;
                let mut last_cur: u16 = 0;
                for entry in &self.flags {
                    if entry.cycles_left > 0 && entry.update_mac {
                        let m = entry.mac;
                        let cur = u16::from((m & 0x000F) != 0)
                            | (u16::from((m & 0x00F0) != 0) << 1)
                            | (u16::from((m & 0x0F00) != 0) << 2)
                            | (u16::from((m & 0xF000) != 0) << 3);
                        sticky |= cur << 6;
                        if entry.cycles_left >= last_cycle {
                            last_cycle = entry.cycles_left;
                            last_mac = m;
                            last_cur = cur;
                        }
                    }
                }
                if last_cycle > 0 {
                    *mac_flags = last_mac;
                    *status_flags = (*status_flags & !0x000F) | last_cur | sticky;
                }
                self.flags = [FlagWrite::default(); FLAG_DELAY_SLOTS];
            } else {
                for step in 1..=taken {
                    for entry in &mut self.flags {
                        if entry.cycles_left == step {
                            if entry.update_mac {
                                *mac_flags = entry.mac;
                                update_status_from_mac(status_flags, entry.mac);
                            }
                            if entry.update_status {
                                *status_flags =
                                    (*status_flags & 0x003F) | (entry.status_sticky & 0x0FC0);
                            }
                            if entry.update_clip {
                                *clip_flags =
                                    ((*clip_flags << 6) | u32::from(entry.clip_bits)) & 0xFF_FFFF;
                            }
                            *entry = FlagWrite::default();
                        }
                    }
                }
                if max_flag > taken {
                    for entry in &mut self.flags {
                        if entry.cycles_left > taken {
                            entry.cycles_left -= taken;
                        }
                    }
                }
            }
        }
        u64::from(taken)
    }

    /// Returns whether any pending FMAC hazard or delayed flag write is active.
    #[inline(always)]
    #[must_use]
    pub fn is_active(&self) -> bool {
        (self.hazards[0].cycles_left
            | self.hazards[1].cycles_left
            | self.hazards[2].cycles_left
            | self.hazards[3].cycles_left
            | self.hazards[4].cycles_left
            | self.hazards[5].cycles_left
            | self.flags[0].cycles_left
            | self.flags[1].cycles_left
            | self.flags[2].cycles_left
            | self.flags[3].cycles_left)
            != 0
    }

    /// Returns the soonest remaining cycle count for any pending flag commit.
    #[must_use]
    pub fn soonest_event(&self) -> Option<u64> {
        self.flags.iter().filter(|e| e.cycles_left > 0).map(|e| u64::from(e.cycles_left)).min()
    }
}

/// Updates the `Z`, `S`, `U`, `O` status bits and their sticky counterparts
/// `ZS`, `SS`, `US`, `OS` from the 16-bit MAC flag register
/// (ps2tek, "VU Registers", "Status Flags").
pub fn update_status_from_mac(status: &mut u16, mac: u16) {
    let z = u16::from((mac & 0x000F) != 0);
    let s = u16::from((mac & 0x00F0) != 0);
    let u = u16::from((mac & 0x0F00) != 0);
    let o = u16::from((mac & 0xF000) != 0);
    let current = z | (s << 1) | (u << 2) | (o << 3);
    // Preserve I (bit 4), D (bit 5), and all sticky bits (bits 6..11).
    *status = (*status & !0x000F) | current | (current << 6);
}

/// FDIV pipeline state (`DIV`, `SQRT`: 7 cycles; `RSQRT`: 13 cycles; ps2tek,
/// "FDIV Pipeline").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FdivPipe {
    /// Whether an FDIV operation is currently in flight.
    pub busy: bool,
    /// Remaining cycles until `Q` and Status `I`/`D` are updated.
    pub cycles_left: u8,
    /// Result waiting to be written into `Q`.
    pub pending_q: u32,
    /// Pending `I` (invalid) status flag.
    pub pending_invalid: bool,
    /// Pending `D` (division by zero) status flag.
    pub pending_div_zero: bool,
}

state_struct!(FdivPipe { busy, cycles_left, pending_q, pending_invalid, pending_div_zero });

impl FdivPipe {
    /// Latency for `DIV` and `SQRT` in VU cycles (ps2tek, "FDIV Pipeline").
    pub const DIV_SQRT_LATENCY: u8 = 7;
    /// Latency for `RSQRT` in VU cycles (ps2tek, "FDIV Pipeline").
    pub const RSQRT_LATENCY: u8 = 13;

    /// Starts a new FDIV operation. Callers must stall while `self.busy` first.
    pub fn start(&mut self, latency: u8, result: u32, invalid: bool, div_zero: bool) {
        self.busy = true;
        self.cycles_left = latency;
        self.pending_q = result;
        self.pending_invalid = invalid;
        self.pending_div_zero = div_zero;
    }

    /// Advances the FDIV pipeline by one cycle, writing `Q` and Status `I`/`D`
    /// when complete.
    pub fn tick(&mut self, q: &mut u32, status_flags: &mut u16) {
        if !self.busy {
            return;
        }
        self.cycles_left = self.cycles_left.saturating_sub(1);
        if self.cycles_left == 0 {
            *q = self.pending_q;
            let i_bit = u16::from(self.pending_invalid) << 4;
            let d_bit = u16::from(self.pending_div_zero) << 5;
            // Clear current I/D (bits 4..5), set new I/D, OR into sticky IS/DS (bits 10..11).
            *status_flags = (*status_flags & !0x0030) | i_bit | d_bit | ((i_bit | d_bit) << 6);
            self.busy = false;
        }
    }

    /// Advances the FDIV pipeline by up to `max_steps` cycles in O(1),
    /// returning the number of cycles consumed (at most `cycles_left.max(1)`).
    #[inline]
    pub fn advance(&mut self, max_steps: u64, q: &mut u32, status_flags: &mut u16) -> u64 {
        if !self.busy || max_steps == 0 {
            return 0;
        }
        let need = u64::from(self.cycles_left).max(1);
        let taken = max_steps.min(need);
        if taken >= need {
            self.cycles_left = 0;
            *q = self.pending_q;
            let i_bit = u16::from(self.pending_invalid) << 4;
            let d_bit = u16::from(self.pending_div_zero) << 5;
            *status_flags = (*status_flags & !0x0030) | i_bit | d_bit | ((i_bit | d_bit) << 6);
            self.busy = false;
        } else {
            self.cycles_left -= taken as u8;
        }
        taken
    }
}

/// VU1 Elementary Function Unit (EFU) pipeline state (ps2tek, "EFU Pipeline").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EfuPipe {
    /// Whether an EFU operation is currently in flight.
    pub busy: bool,
    /// Remaining cycles until `P` is updated.
    pub cycles_left: u8,
    /// Result waiting to be written into `P`.
    pub pending_p: u32,
}

state_struct!(EfuPipe { busy, cycles_left, pending_p });

impl EfuPipe {
    /// Returns whether issuing another EFU instruction or `WAITP` must stall.
    ///
    /// ps2tek ("EFU Pipeline"): "hazard checks do not occur for the writeback
    /// stage, meaning that a stall lasts for one cycle less than usual."
    #[must_use]
    pub const fn should_stall(&self) -> bool {
        self.busy && self.cycles_left > 1
    }

    /// Commits a completing writeback (`cycles_left == 1`) into `p` before a
    /// back-to-back EFU instruction starts on the same cycle.
    pub fn commit_writeback(&mut self, p: &mut u32) {
        if self.busy && self.cycles_left == 1 {
            *p = self.pending_p;
            self.busy = false;
            self.cycles_left = 0;
        }
    }

    /// Starts a new EFU operation with its documented latency.
    pub fn start(&mut self, latency: u8, result: u32) {
        self.busy = true;
        self.cycles_left = latency;
        self.pending_p = result;
    }

    /// Advances the EFU pipeline by one cycle, writing `P` when complete.
    pub fn tick(&mut self, p: &mut u32) {
        if !self.busy {
            return;
        }
        self.cycles_left = self.cycles_left.saturating_sub(1);
        if self.cycles_left == 0 {
            *p = self.pending_p;
            self.busy = false;
        }
    }
}

/// VU1 `XGKICK` -> GIF PATH1 streaming state (ps2tek, "XGKICK Pipeline", "GIFtags").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XgKickPipe {
    /// Whether a PATH1 transfer is currently active.
    pub active: bool,
    /// Next byte address in VU1 data memory (16-byte aligned, wraps at 16 KB).
    pub addr: u16,
    /// Whether the next quadword read from VU1 data memory is a GIFtag.
    pub reading_tag: bool,
    /// Remaining data quadwords for the current GIFtag primitive.
    pub remaining_qwords: u32,
    /// Whether the current GIFtag has `EOP == 1`.
    pub current_eop: bool,
    /// Whether a second `XGKICK` is queued behind the active transfer.
    pub queued: bool,
    /// Queued start address (byte offset in VU1 data memory).
    pub queued_addr: u16,
    /// Set by a second `XGKICK` while active so the instruction *after* the
    /// second `XGKICK` stalls until the first transfer completes (ps2tek,
    /// "XGKICK Pipeline").
    pub stall_after_second: bool,
    /// Fixed-capacity ring buffer of quadwords staged for `GifPath::Path1`.
    pub out_qwords: [[u32; 4]; PATH1_QUEUE_QWORDS],
    /// Read cursor in `out_qwords`.
    pub out_head: u8,
    /// Number of staged quadwords in `out_qwords`.
    pub out_len: u8,
}

state_struct!(XgKickPipe {
    active,
    addr,
    reading_tag,
    remaining_qwords,
    current_eop,
    queued,
    queued_addr,
    stall_after_second,
    out_qwords,
    out_head,
    out_len,
});

impl XgKickPipe {
    /// Starts or queues an `XGKICK` transfer from byte address `addr` in VU1
    /// data memory (ps2tek, "XGKICK Pipeline").
    pub fn kick(&mut self, addr: u16) {
        let aligned = addr & 0x3FF0;
        if !self.active {
            self.start_transfer(aligned);
        } else {
            self.queued = true;
            self.queued_addr = aligned;
            self.stall_after_second = true;
        }
    }

    fn start_transfer(&mut self, addr: u16) {
        self.active = true;
        self.addr = addr & 0x3FF0;
        self.reading_tag = true;
        self.remaining_qwords = 0;
        self.current_eop = false;
    }

    /// Pops the oldest staged PATH1 quadword for the GIF, if any.
    pub fn pop_qword(&mut self) -> Option<[u32; 4]> {
        if self.out_len == 0 {
            return None;
        }
        let head = usize::from(self.out_head) % PATH1_QUEUE_QWORDS;
        let qw = self.out_qwords[head];
        self.out_head = ((head + 1) % PATH1_QUEUE_QWORDS) as u8;
        self.out_len -= 1;
        Some(qw)
    }

    /// Advances an active `XGKICK` transfer by one quadword if `gif_ready` and
    /// the staging buffer has room.
    ///
    /// GIFtag parsing follows ps2tek (`1c91660`), "GIFtags":
    /// - bits `0..14`: `NLOOP`
    /// - bit `15`: `EOP`
    /// - bits `58..59`: `FLG` (`0` = PACKED, `1` = REGLIST, `2 | 3` = IMAGE)
    /// - bits `60..63`: `NREGS` (`0` means 16)
    ///
    /// Exact quadwords-per-cycle rate of PATH1 is not stated in ps2tek (`1c91660`);
    /// streaming one quadword per VU cycle while ready is a documented placeholder
    /// until a timing test settles it.
    pub fn tick(&mut self, vu1_data: &[u8], gif_ready: bool) {
        if !self.active || !gif_ready || usize::from(self.out_len) >= PATH1_QUEUE_QWORDS {
            return;
        }
        if vu1_data.len() < 16 {
            self.finish_transfer();
            return;
        }
        let base = usize::from(self.addr) % vu1_data.len();
        let qw = read_qword_le(vu1_data, base);
        self.push_qword(qw);
        self.addr = ((base + 16) % vu1_data.len()) as u16;

        if self.reading_tag {
            let lo = u64::from(qw[0]) | (u64::from(qw[1]) << 32);
            let nloop = (lo & 0x7FFF) as u32;
            let eop = ((lo >> 15) & 1) != 0;
            let flg = (lo >> 58) & 0x3;
            let nregs_raw = ((lo >> 60) & 0xF) as u32;
            let nregs = if nregs_raw == 0 { 16 } else { nregs_raw };

            self.current_eop = eop;
            if nloop == 0 {
                // ps2tek, "GIFtags": "When NLOOP == 0, all fields are ignored
                // except EOP and no further processing is done."
                if eop {
                    self.finish_transfer();
                } else {
                    self.reading_tag = true;
                }
            } else {
                let data_qwords = match flg {
                    0 => nloop * nregs,               // PACKED: 1 qw per reg
                    1 => (nloop * nregs).div_ceil(2), // REGLIST: 2 regs per qw
                    _ => nloop,                       // IMAGE: NLOOP qwords
                };
                self.remaining_qwords = data_qwords;
                self.reading_tag = false;
            }
        } else {
            self.remaining_qwords = self.remaining_qwords.saturating_sub(1);
            if self.remaining_qwords == 0 {
                if self.current_eop {
                    self.finish_transfer();
                } else {
                    self.reading_tag = true;
                }
            }
        }
    }

    /// Streams up to `max_cycles` quadwords directly from `vu1_data` into
    /// `on_qword` without staging through the 16-qword ring buffer. Returns
    /// the number of quadword cycles streamed (`0..=max_cycles`).
    ///
    /// If `on_qword` returns `false`, streaming stops immediately without
    /// consuming that quadword.
    pub fn stream_direct(
        &mut self,
        vu1_data: &[u8],
        max_cycles: u64,
        mut on_qword: impl FnMut([u32; 4]) -> bool,
    ) -> u64 {
        // Flush any previously staged quadwords first so ordering stays exact.
        while self.out_len > 0 {
            let head = usize::from(self.out_head) % PATH1_QUEUE_QWORDS;
            let qw = self.out_qwords[head];
            if !on_qword(qw) {
                return 0;
            }
            self.out_head = ((head + 1) % PATH1_QUEUE_QWORDS) as u8;
            self.out_len -= 1;
        }

        if !self.active || max_cycles == 0 {
            return 0;
        }
        let len = vu1_data.len();
        if len < 16 {
            self.finish_transfer();
            return 0;
        }
        let mask = len - 1;
        let is_pow2 = len.is_power_of_two();
        let mut spent = 0u64;

        while spent < max_cycles && self.active {
            let base =
                if is_pow2 { usize::from(self.addr) & mask } else { usize::from(self.addr) % len };
            let qw = if base + 16 <= len {
                let s = &vu1_data[base..base + 16];
                [
                    u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                    u32::from_le_bytes([s[4], s[5], s[6], s[7]]),
                    u32::from_le_bytes([s[8], s[9], s[10], s[11]]),
                    u32::from_le_bytes([s[12], s[13], s[14], s[15]]),
                ]
            } else {
                read_qword_le(vu1_data, base)
            };
            if !on_qword(qw) {
                break;
            }
            self.addr =
                if is_pow2 { ((base + 16) & mask) as u16 } else { ((base + 16) % len) as u16 };
            spent += 1;

            if self.reading_tag {
                let lo = u64::from(qw[0]) | (u64::from(qw[1]) << 32);
                let nloop = (lo & 0x7FFF) as u32;
                let eop = ((lo >> 15) & 1) != 0;
                let flg = (lo >> 58) & 0x3;
                let nregs_raw = ((lo >> 60) & 0xF) as u32;
                let nregs = if nregs_raw == 0 { 16 } else { nregs_raw };

                self.current_eop = eop;
                if nloop == 0 {
                    if eop {
                        self.finish_transfer();
                    } else {
                        self.reading_tag = true;
                    }
                } else {
                    let data_qwords = match flg {
                        0 => nloop * nregs,
                        1 => (nloop * nregs).div_ceil(2),
                        _ => nloop,
                    };
                    self.remaining_qwords = data_qwords;
                    self.reading_tag = false;
                }
            } else {
                self.remaining_qwords = self.remaining_qwords.saturating_sub(1);
                if self.remaining_qwords == 0 {
                    if self.current_eop {
                        self.finish_transfer();
                    } else {
                        self.reading_tag = true;
                    }
                }
            }
        }
        spent
    }

    /// Streams up to `max_cycles` quadwords directly from `vu1_data` in
    /// contiguous 16-byte-aligned chunks into `on_bytes` (which returns the
    /// number of quadwords accepted) without per-qword closure calls or staging.
    pub fn stream_direct_bytes(
        &mut self,
        vu1_data: &[u8],
        max_cycles: u64,
        mut on_bytes: impl FnMut(&[u8]) -> usize,
    ) -> u64 {
        while self.out_len > 0 {
            let head = usize::from(self.out_head) % PATH1_QUEUE_QWORDS;
            let qw = self.out_qwords[head];
            let mut raw = [0u8; 16];
            raw[0..4].copy_from_slice(&qw[0].to_le_bytes());
            raw[4..8].copy_from_slice(&qw[1].to_le_bytes());
            raw[8..12].copy_from_slice(&qw[2].to_le_bytes());
            raw[12..16].copy_from_slice(&qw[3].to_le_bytes());
            if on_bytes(&raw) == 0 {
                return 0;
            }
            self.out_head = ((head + 1) % PATH1_QUEUE_QWORDS) as u8;
            self.out_len -= 1;
        }

        if !self.active || max_cycles == 0 {
            return 0;
        }
        let len = vu1_data.len();
        if len < 16 {
            self.finish_transfer();
            return 0;
        }
        let mask = len - 1;
        let is_pow2 = len.is_power_of_two();
        let mut spent = 0u64;

        while spent < max_cycles && self.active {
            let base =
                if is_pow2 { usize::from(self.addr) & mask } else { usize::from(self.addr) % len };
            if !self.reading_tag && self.remaining_qwords > 0 && base + 16 <= len {
                let budget = (max_cycles - spent) as usize;
                let contig = (len - base) >> 4;
                let want = budget.min(self.remaining_qwords as usize).min(contig);
                if want > 0 {
                    let accepted = on_bytes(&vu1_data[base..base + (want << 4)]).min(want);
                    if accepted == 0 {
                        break;
                    }
                    let next_base = base + (accepted << 4);
                    self.addr =
                        if is_pow2 { (next_base & mask) as u16 } else { (next_base % len) as u16 };
                    spent += accepted as u64;
                    self.remaining_qwords -= accepted as u32;
                    if self.remaining_qwords == 0 {
                        if self.current_eop {
                            self.finish_transfer();
                        } else {
                            self.reading_tag = true;
                        }
                    }
                    if accepted < want {
                        break;
                    }
                    continue;
                }
            }

            let mut raw = [0u8; 16];
            let slice: &[u8] = if base + 16 <= len {
                &vu1_data[base..base + 16]
            } else {
                let qw = read_qword_le(vu1_data, base);
                raw[0..4].copy_from_slice(&qw[0].to_le_bytes());
                raw[4..8].copy_from_slice(&qw[1].to_le_bytes());
                raw[8..12].copy_from_slice(&qw[2].to_le_bytes());
                raw[12..16].copy_from_slice(&qw[3].to_le_bytes());
                &raw
            };
            if on_bytes(slice) == 0 {
                break;
            }
            self.addr =
                if is_pow2 { ((base + 16) & mask) as u16 } else { ((base + 16) % len) as u16 };
            spent += 1;

            if self.reading_tag {
                let lo = u64::from_le_bytes([
                    slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
                ]);
                let nloop = (lo & 0x7FFF) as u32;
                let eop = ((lo >> 15) & 1) != 0;
                let flg = (lo >> 58) & 0x3;
                let nregs_raw = ((lo >> 60) & 0xF) as u32;
                let nregs = if nregs_raw == 0 { 16 } else { nregs_raw };

                self.current_eop = eop;
                if nloop == 0 {
                    if eop {
                        self.finish_transfer();
                    } else {
                        self.reading_tag = true;
                    }
                } else {
                    let data_qwords = match flg {
                        0 => nloop * nregs,
                        1 => (nloop * nregs).div_ceil(2),
                        _ => nloop,
                    };
                    self.remaining_qwords = data_qwords;
                    self.reading_tag = false;
                }
            } else {
                self.remaining_qwords = self.remaining_qwords.saturating_sub(1);
                if self.remaining_qwords == 0 {
                    if self.current_eop {
                        self.finish_transfer();
                    } else {
                        self.reading_tag = true;
                    }
                }
            }
        }
        spent
    }

    fn push_qword(&mut self, qw: [u32; 4]) {
        let tail = (usize::from(self.out_head) + usize::from(self.out_len)) % PATH1_QUEUE_QWORDS;
        self.out_qwords[tail] = qw;
        self.out_len += 1;
    }

    fn finish_transfer(&mut self) {
        self.active = false;
        self.stall_after_second = false;
        if self.queued {
            self.queued = false;
            let next = self.queued_addr;
            self.start_transfer(next);
        }
    }
}

/// Reads a little-endian 128-bit quadword as `[u32; 4]` from `mem` at `offset`.
#[inline]
fn read_qword_le(mem: &[u8], offset: usize) -> [u32; 4] {
    if offset + 16 <= mem.len() {
        let s = &mem[offset..offset + 16];
        return [
            u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            u32::from_le_bytes([s[4], s[5], s[6], s[7]]),
            u32::from_le_bytes([s[8], s[9], s[10], s[11]]),
            u32::from_le_bytes([s[12], s[13], s[14], s[15]]),
        ];
    }
    let mut out = [0u32; 4];
    for (i, lane) in out.iter_mut().enumerate() {
        let p = (offset + i * 4) % mem.len();
        *lane = u32::from_le_bytes([
            mem[p],
            mem[(p + 1) % mem.len()],
            mem[(p + 2) % mem.len()],
            mem[(p + 3) % mem.len()],
        ]);
    }
    out
}
