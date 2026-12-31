//! The image processing unit (IPU), which decodes MPEG pictures and performs
//! color-space / pixel-packing conversions for the Emotion Engine.
//!
//! It takes input data from EE DMA channel 4 ([`ps2_types::dma::EeChannel::IpuTo`])
//! and emits output data to EE DMA channel 3 ([`ps2_types::dma::EeChannel::IpuFrom`]),
//! both via [`DmaPeer`] ([`Ipu::dma_to`], [`Ipu::dma_from`]), and raises
//! [`EeIrq::Ipu`]. Its registers sit at [`ps2_types::map::IoBlock::Ipu`]
//! (`10002000h`) and its FIFOs at [`ps2_types::map::IoBlock::IpuFifo`]
//! (`10007000h`, via [`Ipu::fifo_device`]).
//!
//! Register layouts, FIFO semantics, the `IPU_CMD`/`IPU_TOP` quirks, and all
//! command opcodes/options come from ps2tek ("I/O Maps", "IPU I/O Registers",
//! "IPU Commands"). MPEG-1/MPEG-2 VLC tables, scan matrices, dequantization,
//! and 8x8 IDCT for `IDEC`/`BDEC`/`VDEC` follow ITU-T Rec. H.262
//! (ISO/IEC 13818-2) (`docs/hw/ipu.md`).
#![forbid(unsafe_code)]

mod idct;
mod tables;

use forge_state::{StateIo, state_enum, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::clock::Domain;
use ps2_types::dma::{Direction, DmaPeer, Qword};
use ps2_types::irq::{EeIrq, Lines};
use ps2_types::sched::{NEVER, Timed};

use crate::tables::{
    DEFAULT_IQ_INTRA, DEFAULT_IQ_NON_INTRA, DctToken, QSCALE_NONLINEAR, SCAN_ALTERNATE,
    SCAN_ZIGZAG, VlcMatch, ZIGZAG_INV, decode_cbp, decode_dc_size_chroma, decode_dc_size_luma,
    decode_dct_b14, decode_dct_b15, decode_dmvector, decode_mbai, decode_mbtype_b, decode_mbtype_d,
    decode_mbtype_i, decode_mbtype_p, decode_motion_code,
};
#[cfg(test)]
use crate::tables::{VLC_DC_SIZE_CHROMA, VLC_DC_SIZE_LUMA};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"IPU ";
/// The savestate section's version (`v2` adds MPEG DC predictors and streaming BDEC/IDEC state;
/// `v1` savestates load cleanly with defaulted MPEG state).
pub const VERSION: u32 = 2;

/// Depth of the input and output FIFOs in 128-bit quadwords (`IFC`/`OFC` are 4-bit counts up to 8).
pub const FIFO_QWORDS: usize = 8;

/// Depth of the internal bitstream buffer in quadwords (`FP` in `IPU_BP` bits 16..=17).
pub const INTERNAL_QWORDS: usize = 2;

/// Placeholder cycle cost for completing one IPU command step (1 EE bus cycle = 2 EE cycles).
///
/// **Not known:** ps2tek does not document IPU command durations; a timing test on hardware
/// or ps2autotests would settle them.
pub const STEP_COST_PLACEHOLDER: Cycle = Domain::BUS.ee;

/// Register offsets within `IoBlock::Ipu` (`0x1000_2000`, ps2tek "I/O Maps", "IPU I/O Registers").
pub mod reg {
    /// `10002000h` (64-bit R, 32-bit W): `IPU_CMD`.
    pub const CMD: u32 = 0x00;
    /// `10002010h` (32-bit R/W): `IPU_CTRL`.
    pub const CTRL: u32 = 0x10;
    /// `10002020h` (32-bit R): `IPU_BP`.
    pub const BP: u32 = 0x20;
    /// `10002030h` (64-bit R): `IPU_TOP` (top of bitstream).
    pub const TOP: u32 = 0x30;
}

/// Register offsets within `IoBlock::IpuFifo` (`0x1000_7000`, ps2tek "I/O Maps").
pub mod fifo_reg {
    /// `10007000h` (128-bit R): Out FIFO.
    pub const OUT: u32 = 0x00;
    /// `10007010h` (128-bit W): In FIFO.
    pub const IN: u32 = 0x10;
}

/// `IPU_CTRL` bit definitions (ps2tek, "IPU I/O Registers").
pub mod ctrl_bits {
    /// Bit 14: Error code detected (`ECD`).
    pub const ECD: u32 = 1 << 14;
    /// Bit 15: Start code detected (`SCD`).
    pub const SCD: u32 = 1 << 15;
    /// Bit 30 (write-only): Reset the whole IPU (`RST`).
    pub const RST: u32 = 1 << 30;
    /// Bit 31 (read-only): Busy executing a command (`BUSY`).
    pub const BUSY: u32 = 1 << 31;
    /// Writable configuration bits: `IDP` (16..=17), `AS` (20), `IVF` (21), `QST` (22),
    /// `MP1` (23), `PCT` (24..=26).
    pub const WRITABLE_MASK: u32 = 0x07F3_0000;
}

/// Currently executing IPU command state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActiveCmd {
    /// Idle (no command running).
    #[default]
    Idle,
    /// `01h IDEC`: Intra Slice Decode (MPEG-1/2 intra macroblocks -> CSC until start code).
    Idec,
    /// `02h BDEC`: Macroblock Decode (MPEG-1/2 intra/non-intra -> 768 B `i16` Y/Cb/Cr).
    Bdec,
    /// `03h VDEC`: VLC Decode (`MBAI`, `MBType`, `MotionCode`, or `DMVector`).
    Vdec,
    /// `04h FDEC`: Fixed-length Decode.
    Fdec,
    /// `05h SETIQ`: Load 64-byte intra or non-intra quantization matrix.
    SetIq,
    /// `06h SETVQ`: Load 16-entry RGB555 VQ/CLUT table (mislabeled `SETIQ` in ps2tek).
    SetVq,
    /// `07h CSC`: Color Space Conversion (YCbCr 4:2:0 to RGB32 or RGB16).
    Csc,
    /// `08h PACK`: Pack RGB32 macroblocks to INDX4 or RGB16.
    Pack,
}

state_enum!(ActiveCmd { Idle, Idec, Bdec, Vdec, Fdec, SetIq, SetVq, Csc, Pack });

/// Fixed-capacity quadword ring buffer (stored as `[u64; 16]` for `forge-state` plain-data I/O).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QwordFifo {
    /// Low 64 bits of each slot.
    pub lo: [u64; FIFO_QWORDS],
    /// High 64 bits of each slot.
    pub hi: [u64; FIFO_QWORDS],
    /// Read index (`0..8`).
    pub head: u8,
    /// Number of valid quadwords (`0..=8`).
    pub len: u8,
}

state_struct!(QwordFifo { lo, hi, head, len });

impl QwordFifo {
    /// Clears all entries.
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Number of quadwords currently stored.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether the FIFO is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether the FIFO is full.
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.len as usize >= FIFO_QWORDS
    }

    /// Pushes one quadword; returns `false` if full.
    #[inline]
    pub fn push(&mut self, q: Qword) -> bool {
        self.push_pair(q as u64, (q >> 64) as u64)
    }

    /// Pushes one quadword given as `(lo, hi)` 64-bit halves; returns `false` if full.
    #[inline]
    fn push_pair(&mut self, lo: u64, hi: u64) -> bool {
        if self.is_full() {
            return false;
        }
        let tail = (usize::from(self.head) + usize::from(self.len)) & (FIFO_QWORDS - 1);
        self.lo[tail] = lo;
        self.hi[tail] = hi;
        self.len += 1;
        true
    }

    /// Pops the oldest quadword; returns `None` if empty.
    #[inline]
    pub fn pop(&mut self) -> Option<Qword> {
        let (lo, hi) = self.pop_pair()?;
        Some(u128::from(lo) | (u128::from(hi) << 64))
    }

    /// Pops the oldest quadword as `(lo, hi)` 64-bit halves; returns `None` if empty.
    #[inline]
    fn pop_pair(&mut self) -> Option<(u64, u64)> {
        if self.is_empty() {
            return None;
        }
        let idx = usize::from(self.head);
        let pair = (self.lo[idx], self.hi[idx]);
        self.head = ((idx + 1) & (FIFO_QWORDS - 1)) as u8;
        self.len -= 1;
        Some(pair)
    }

    /// Peeks the `i`-th quadword as `(lo, hi)` without removing it.
    #[inline]
    fn peek_pair(&self, i: usize) -> Option<(u64, u64)> {
        if i >= usize::from(self.len) {
            return None;
        }
        let idx = (usize::from(self.head) + i) & (FIFO_QWORDS - 1);
        Some((self.lo[idx], self.hi[idx]))
    }

    /// Peeks the `i`-th quadword from the front without removing it.
    #[must_use]
    pub fn peek(&self, i: usize) -> Option<Qword> {
        let (lo, hi) = self.peek_pair(i)?;
        Some(u128::from(lo) | (u128::from(hi) << 64))
    }
}

/// The IPU's plain-data state.
///
/// All FIFOs, quantization/VQ tables, and macroblock staging buffers are fixed-size arrays so
/// running the IPU performs zero heap allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ipu {
    /// The EE cycle the IPU has caught up to.
    pub at: Cycle,
    /// Result word of `FDEC`/`VDEC` (low 32 bits of `IPU_CMD`).
    pub cmd_result: u32,
    /// `IPU_CTRL` stored bits (`IDP`, `AS`, `IVF`, `QST`, `MP1`, `PCT`, `CBP`, `ECD`, `SCD`).
    pub ctrl: u32,
    /// Bit position within the current 128-bit quadword (`IPU_BP` bits `0..=6`, `0..=127`).
    pub bp: u8,
    /// Quadwords currently held in `internal_lo`/`internal_hi` (`IPU_BP` bits `16..=17`, `0..=2`).
    pub fp: u8,
    /// Internal 2-quadword bitstream buffer (low 64-bit halves).
    pub internal_lo: [u64; INTERNAL_QWORDS],
    /// Internal 2-quadword bitstream buffer (high 64-bit halves).
    pub internal_hi: [u64; INTERNAL_QWORDS],
    /// Input FIFO (`IPU_TO`, 8 quadwords).
    pub in_fifo: QwordFifo,
    /// Output FIFO (`IPU_FROM`, 8 quadwords).
    pub out_fifo: QwordFifo,
    /// Whether any command has been issued since reset (controls ps2tek's `IPU_CMD` quirk).
    pub has_run_cmd: bool,
    /// Active command currently executing.
    pub active_cmd: ActiveCmd,
    /// Option bits (`0..=27`) of the active command.
    pub active_opt: u32,
    /// Remaining `FB` bits to skip before the active command's main phase.
    pub skip_bits_left: u8,
    /// Byte progress within `SETIQ`, `SETVQ`, `CSC`, or `PACK`.
    pub progress_bytes: u16,
    /// Remaining macroblocks for `CSC` or `PACK`.
    pub mb_remaining: u16,
    /// Pending output bytes in `mb_out` waiting for `out_fifo` space.
    pub mb_out_pos: u16,
    /// Total valid output bytes in `mb_out`.
    pub mb_out_len: u16,
    /// EE cycle at which the active command step fires (`NEVER` when idle or FIFO-stalled).
    pub event_at: Cycle,
    /// Pending EE interrupt lines (`Lines` raw bitmask).
    pub irq_lines: u32,
    /// Intra quantization matrix (`05h SETIQ`, `IQM = 0`).
    pub iq_intra: [u8; 64],
    /// Non-intra quantization matrix (`05h SETIQ`, `IQM = 1`).
    pub iq_non_intra: [u8; 64],
    /// 16-entry RGB555 VQ/CLUT table (`06h SETVQ`, used by `08h PACK` `INDX4`).
    pub vq_clut: [u16; 16],
    /// Transparent alpha threshold `TH0` (`09h SETTH`, bits `0..=8`).
    pub th0: u16,
    /// Translucent alpha threshold `TH1` (`09h SETTH`, bits `16..=24`).
    pub th1: u16,
    /// Fixed staging buffer for one macroblock of input data (`CSC`: 384 B; `PACK`: 1,024 B).
    pub mb_in: [u8; 1024],
    /// Fixed staging buffer for one macroblock of output data (`CSC`: 512/1,024 B; `PACK`: 128/512 B; `BDEC`: 768 B).
    pub mb_out: [u8; 1024],
    /// Intra DC predictors for `[Y, Cb, Cr]` (reset on `RST`, `DCR`, non-intra `BDEC`, or `IDEC` start/skip).
    pub dc_pred: [i16; 3],
    /// Streaming sub-phase for `BDEC` / `IDEC`:
    /// `0` = Start/SkipFB, `1` = ReadCbp, `2` = BlockStart, `3` = BlockDc, `4` = BlockAc,
    /// `5` = FlushOut, `6` = IdecNextMb, `7` = IdecMbType, `8` = IdecDtQsc.
    pub bdec_phase: u8,
    /// Current 6-bit Coded Block Pattern (`CBP`) for `BDEC` / `IDEC`.
    pub bdec_cbp: u8,
    /// Current block index (`0..6`: `Y0, Y1, Y2, Y3, Cb, Cr`).
    pub bdec_block_idx: u8,
    /// Next scan coefficient index (`0..64`) inside the current 8×8 block.
    pub bdec_coeff_idx: u8,
    /// Active quantizer scale code (`0..31`; updated per-MB in `IDEC` when quant bit is set).
    pub bdec_qsc: u8,
    /// Active DCT type (`false` = frame, `true` = field; updated per-MB in `IDEC` when `DTD=1`).
    pub bdec_dt: bool,
    /// Whether the current macroblock is intra-coded (`MBI = 1`).
    pub bdec_mbi: bool,
    /// Whether the current `IDEC` macroblock carries a 5-bit `quantiser_scale_code`.
    pub idec_has_quant: bool,
    /// Whether the active command is waiting for more input bits from `IPU_TO` DMA.
    pub waiting_for_input: bool,
    /// Current 8×8 block DCT coefficients (row-major `[row * 8 + col]`) during `BDEC` / `IDEC`.
    pub bdec_coeffs: [i16; 64],
}

impl Default for Ipu {
    fn default() -> Self {
        Self {
            at: 0,
            cmd_result: 0,
            ctrl: 0,
            bp: 0,
            fp: 0,
            internal_lo: [0; INTERNAL_QWORDS],
            internal_hi: [0; INTERNAL_QWORDS],
            in_fifo: QwordFifo::default(),
            out_fifo: QwordFifo::default(),
            has_run_cmd: false,
            active_cmd: ActiveCmd::Idle,
            active_opt: 0,
            skip_bits_left: 0,
            progress_bytes: 0,
            mb_remaining: 0,
            mb_out_pos: 0,
            mb_out_len: 0,
            event_at: NEVER,
            irq_lines: 0,
            iq_intra: DEFAULT_IQ_INTRA,
            iq_non_intra: DEFAULT_IQ_NON_INTRA,
            vq_clut: [0; 16],
            th0: 0,
            th1: 0,
            mb_in: [0; 1024],
            mb_out: [0; 1024],
            dc_pred: [128; 3],
            bdec_phase: 0,
            bdec_cbp: 0,
            bdec_block_idx: 0,
            bdec_coeff_idx: 0,
            bdec_qsc: 0,
            bdec_dt: false,
            bdec_mbi: false,
            idec_has_quant: false,
            waiting_for_input: false,
            bdec_coeffs: [0; 64],
        }
    }
}

state_struct!(Ipu {
    at,
    cmd_result,
    ctrl,
    bp,
    fp,
    internal_lo,
    internal_hi,
    in_fifo,
    out_fifo,
    has_run_cmd,
    active_cmd,
    active_opt,
    skip_bits_left,
    progress_bytes,
    mb_remaining,
    mb_out_pos,
    mb_out_len,
    event_at,
    irq_lines,
    iq_intra,
    iq_non_intra,
    vq_clut,
    th0,
    th1,
    mb_in,
    mb_out,
    dc_pred,
    bdec_phase,
    bdec_cbp,
    bdec_block_idx,
    bdec_coeff_idx,
    bdec_qsc,
    bdec_dt,
    bdec_mbi,
    idec_has_quant,
    waiting_for_input,
    bdec_coeffs,
});

impl Ipu {
    /// Saves or loads the IPU's section (`v2` current; `v1` loads with default MPEG decode state).
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, version| match version {
            VERSION => io.io(self),
            1 => {
                io.io(&mut self.at);
                io.io(&mut self.cmd_result);
                io.io(&mut self.ctrl);
                io.io(&mut self.bp);
                io.io(&mut self.fp);
                io.io(&mut self.internal_lo);
                io.io(&mut self.internal_hi);
                io.io(&mut self.in_fifo);
                io.io(&mut self.out_fifo);
                io.io(&mut self.has_run_cmd);
                io.io(&mut self.active_cmd);
                io.io(&mut self.active_opt);
                io.io(&mut self.skip_bits_left);
                io.io(&mut self.progress_bytes);
                io.io(&mut self.mb_remaining);
                io.io(&mut self.mb_out_pos);
                io.io(&mut self.mb_out_len);
                io.io(&mut self.event_at);
                io.io(&mut self.irq_lines);
                io.io(&mut self.iq_intra);
                io.io(&mut self.iq_non_intra);
                io.io(&mut self.vq_clut);
                io.io(&mut self.th0);
                io.io(&mut self.th1);
                io.io(&mut self.mb_in);
                io.io(&mut self.mb_out);
                self.dc_pred = [128; 3];
                self.bdec_phase = 0;
                self.bdec_cbp = 0;
                self.bdec_block_idx = 0;
                self.bdec_coeff_idx = 0;
                self.bdec_qsc = 0;
                self.bdec_dt = false;
                self.bdec_mbi = false;
                self.idec_has_quant = false;
                self.waiting_for_input = false;
                self.bdec_coeffs = [0; 64];
            }
            _ => io.fail(format!("unsupported IPU section version {version}")),
        });
        if io.loading() && io.failed().is_none() {
            self.normalize_after_load();
        }
    }

    /// Clamps loaded FIFO, bitstream, and staging indices so a damaged savestate cannot panic.
    fn normalize_after_load(&mut self) {
        self.in_fifo.head %= FIFO_QWORDS as u8;
        self.in_fifo.len = self.in_fifo.len.min(FIFO_QWORDS as u8);
        self.out_fifo.head %= FIFO_QWORDS as u8;
        self.out_fifo.len = self.out_fifo.len.min(FIFO_QWORDS as u8);
        self.bp &= 0x7F;
        self.fp = self.fp.min(INTERNAL_QWORDS as u8);
        self.skip_bits_left = self.skip_bits_left.min(63);
        self.mb_out_len = self.mb_out_len.min(self.mb_out.len() as u16) & !15;
        self.mb_out_pos = self.mb_out_pos.min(self.mb_out_len) & !15;
        self.progress_bytes = match self.active_cmd {
            ActiveCmd::Csc => self.progress_bytes.min(384) & !15,
            ActiveCmd::Pack => self.progress_bytes.min(1024) & !15,
            ActiveCmd::SetIq => self.progress_bytes.min(64),
            ActiveCmd::SetVq => self.progress_bytes.min(32) & !1,
            ActiveCmd::Idle
            | ActiveCmd::Idec
            | ActiveCmd::Bdec
            | ActiveCmd::Vdec
            | ActiveCmd::Fdec => 0,
        };
        self.event_at = if self.is_busy() && self.event_at != NEVER {
            self.event_at.max(self.at)
        } else {
            NEVER
        };
        self.bdec_phase = self.bdec_phase.min(8);
        self.bdec_cbp &= 0x3F;
        self.bdec_block_idx = self.bdec_block_idx.min(6);
        self.bdec_coeff_idx = self.bdec_coeff_idx.min(64);
        self.bdec_qsc &= 0x1F;
        self.refill_internal();
    }

    /// Takes and clears any pending EE interrupt lines raised by the IPU.
    #[must_use]
    pub fn take_irqs(&mut self) -> Lines {
        let mut lines = Lines(self.irq_lines);
        let taken = lines.take();
        self.irq_lines = lines.0;
        Lines(taken)
    }

    /// Returns a [`Device`] view for `IoBlock::IpuFifo` (`10007000h` Out FIFO, `10007010h` In FIFO).
    pub fn fifo_device(&mut self) -> IpuFifoDevice<'_> {
        IpuFifoDevice { ipu: self }
    }

    /// Pushes little-endian 16-byte quadwords from `bytes` directly into the IPU
    /// input path (matching [`IpuToDma::transfer_qwords`] without staging copies).
    #[inline]
    pub fn push_in_bytes_fast(&mut self, bytes: &[u8], now: Cycle) -> usize {
        self.catch_up(now);
        let (chunks, _) = bytes.as_chunks::<16>();
        let mut moved = 0usize;
        while moved < chunks.len() {
            let batch_start = moved;
            if self.in_fifo.is_empty() && usize::from(self.fp) < INTERNAL_QWORDS {
                while moved < chunks.len() && usize::from(self.fp) < INTERNAL_QWORDS {
                    let (halves, _) = chunks[moved].as_chunks::<8>();
                    let idx = usize::from(self.fp);
                    self.internal_lo[idx] = u64::from_le_bytes(halves[0]);
                    self.internal_hi[idx] = u64::from_le_bytes(halves[1]);
                    self.fp += 1;
                    moved += 1;
                }
            }
            let free = FIFO_QWORDS.saturating_sub(self.in_fifo.len());
            let take = (chunks.len() - moved).min(free);
            if take > 0 {
                let mut tail = (usize::from(self.in_fifo.head) + usize::from(self.in_fifo.len))
                    & (FIFO_QWORDS - 1);
                for chunk in &chunks[moved..moved + take] {
                    let (halves, _) = chunk.as_chunks::<8>();
                    self.in_fifo.lo[tail] = u64::from_le_bytes(halves[0]);
                    self.in_fifo.hi[tail] = u64::from_le_bytes(halves[1]);
                    tail = (tail + 1) & (FIFO_QWORDS - 1);
                }
                self.in_fifo.len += take as u8;
                moved += take;
            }
            if moved == batch_start {
                break;
            }
            if usize::from(self.fp) < INTERNAL_QWORDS && !self.in_fifo.is_empty() {
                self.refill_internal();
            }
            self.waiting_for_input = false;
            self.schedule_if_runnable();
            if moved >= chunks.len() {
                break;
            }
            // Catch up through the bus cycles already spent transferring `moved` qwords
            // so the IPU can consume input FIFO space without a 2-cycle DREQ stall.
            let drain_to = now.saturating_add((moved.saturating_sub(1) as u64) * 2);
            if self.event_at > drain_to {
                break;
            }
            self.catch_up(drain_to);
            if self.in_fifo.is_full() {
                break;
            }
        }
        moved
    }

    /// Returns a [`DmaPeer`] handle for `IPU_FROM` (EE DMA channel 3).
    pub fn dma_from(&mut self) -> IpuFromDma<'_> {
        IpuFromDma { ipu: self }
    }

    /// Returns a [`DmaPeer`] handle for `IPU_TO` (EE DMA channel 4).
    pub fn dma_to(&mut self) -> IpuToDma<'_> {
        IpuToDma { ipu: self }
    }

    /// Returns whether a command is currently executing.
    #[must_use]
    pub const fn is_busy(&self) -> bool {
        !matches!(self.active_cmd, ActiveCmd::Idle)
    }

    fn raise_irq(&mut self) {
        let mut lines = Lines(self.irq_lines);
        lines.raise_ee(EeIrq::Ipu);
        self.irq_lines = lines.0;
    }

    /// Resets the IPU (`IPU_CTRL.RST = 1`, ps2tek "IPU I/O Registers").
    /// Raises [`EeIrq::Ipu`] if a command was executing.
    fn reset(&mut self) {
        let was_busy = self.is_busy();
        self.cmd_result = 0;
        self.ctrl = 0;
        self.bp = 0;
        self.fp = 0;
        self.internal_lo = [0; INTERNAL_QWORDS];
        self.internal_hi = [0; INTERNAL_QWORDS];
        self.in_fifo.clear();
        self.out_fifo.clear();
        self.has_run_cmd = false;
        self.active_cmd = ActiveCmd::Idle;
        self.active_opt = 0;
        self.skip_bits_left = 0;
        self.progress_bytes = 0;
        self.mb_remaining = 0;
        self.mb_out_pos = 0;
        self.mb_out_len = 0;
        self.event_at = NEVER;
        self.dc_pred = [128; 3];
        self.bdec_phase = 0;
        self.bdec_cbp = 0;
        self.bdec_block_idx = 0;
        self.bdec_coeff_idx = 0;
        self.bdec_qsc = 0;
        self.bdec_dt = false;
        self.bdec_mbi = false;
        self.idec_has_quant = false;
        self.waiting_for_input = false;
        self.bdec_coeffs = [0; 64];
        if was_busy {
            self.raise_irq();
        }
    }

    /// Moves quadwords from `in_fifo` into the 2-quadword internal buffer while space permits.
    #[inline]
    fn refill_internal(&mut self) {
        while usize::from(self.fp) < INTERNAL_QWORDS {
            let Some((lo, hi)) = self.in_fifo.pop_pair() else {
                break;
            };
            let idx = usize::from(self.fp);
            self.internal_lo[idx] = lo;
            self.internal_hi[idx] = hi;
            self.fp += 1;
        }
    }

    /// Total unread bits available across `internal` and `in_fifo`.
    #[inline]
    #[must_use]
    pub fn available_bits(&self) -> u32 {
        let total = (u32::from(self.fp) + u32::from(self.in_fifo.len)) * 128;
        total.saturating_sub(u32::from(self.bp))
    }

    /// Peeks up to 32 available bits left-aligned in the returned `u32` (unused low bits are `0`),
    /// returning `(bits, avail.min(32))`.
    #[inline]
    #[must_use]
    pub fn peek_bits_left_aligned(&self) -> (u32, u32) {
        let avail = self.available_bits().min(32);
        if avail == 0 {
            return (0, 0);
        }
        let base = u32::from(self.bp);
        let (q0_lo, q0_hi, q1_lo) = if self.fp >= 2 {
            (self.internal_lo[0], self.internal_hi[0], self.internal_lo[1])
        } else if self.fp == 1 {
            let next_lo = self.in_fifo.peek_pair(0).map_or(0, |(lo, _)| lo);
            (self.internal_lo[0], self.internal_hi[0], next_lo)
        } else {
            let (lo0, hi0) = self.in_fifo.peek_pair(0).unwrap_or((0, 0));
            let lo1 = self.in_fifo.peek_pair(1).map_or(0, |(lo, _)| lo);
            (lo0, hi0, lo1)
        };
        let bits64 = if base < 64 {
            let w0 = q0_lo.swap_bytes();
            if base == 0 { w0 } else { (w0 << base) | (q0_hi.swap_bytes() >> (64 - base)) }
        } else {
            let sh = base - 64;
            let w0 = q0_hi.swap_bytes();
            if sh == 0 { w0 } else { (w0 << sh) | (q1_lo.swap_bytes() >> (64 - sh)) }
        };
        let mut bits = (bits64 >> 32) as u32;
        if avail < 32 {
            bits &= !0u32 << (32 - avail);
        }
        (bits, avail)
    }

    /// Peeks `count` bits (`1..=32`, MSB-first within little-endian quadword bytes) without
    /// advancing `bp`. Returns `None` if fewer than `count` bits are available.
    #[inline]
    #[must_use]
    pub fn peek_bits(&self, count: u8) -> Option<u32> {
        if count == 0 || count > 32 {
            return None;
        }
        let (bits, avail) = self.peek_bits_left_aligned();
        if avail < u32::from(count) {
            return None;
        }
        Some(bits >> (32 - u32::from(count)))
    }

    /// Advances the bitstream pointer by `count` bits, consuming quadwords as `bp` crosses 128.
    #[inline]
    fn advance_bits(&mut self, count: u32) -> bool {
        if self.available_bits() < count {
            return false;
        }
        if usize::from(self.fp) < INTERNAL_QWORDS && !self.in_fifo.is_empty() {
            self.refill_internal();
        }
        let mut new_bp = u32::from(self.bp) + count;
        if new_bp < 128 {
            self.bp = new_bp as u8;
            return true;
        }
        while new_bp >= 128 && self.fp > 0 {
            new_bp -= 128;
            self.internal_lo[0] = self.internal_lo[1];
            self.internal_hi[0] = self.internal_hi[1];
            if let Some((lo, hi)) = self.in_fifo.pop_pair() {
                self.internal_lo[1] = lo;
                self.internal_hi[1] = hi;
                // `fp` remains 2 when it was 2; if it was 1 (impossible with non-empty fifo),
                // shift down and keep consistent.
                if self.fp < 2 {
                    self.internal_lo[0] = lo;
                    self.internal_hi[0] = hi;
                    self.internal_lo[1] = 0;
                    self.internal_hi[1] = 0;
                }
            } else {
                self.internal_lo[1] = 0;
                self.internal_hi[1] = 0;
                self.fp -= 1;
            }
        }
        self.bp = (new_bp & 0x7F) as u8;
        if usize::from(self.fp) < INTERNAL_QWORDS && !self.in_fifo.is_empty() {
            self.refill_internal();
        }
        true
    }

    /// Consumes one quadword directly into `dst` when `bp == 0`, or via 4x32-bit reads otherwise.
    #[inline]
    fn pop_bitstream_qword_bytes(&mut self, dst: &mut [u8; 16]) {
        if self.bp == 0 {
            if self.fp == 0 {
                self.refill_internal();
            }
            dst[0..8].copy_from_slice(&self.internal_lo[0].to_le_bytes());
            dst[8..16].copy_from_slice(&self.internal_hi[0].to_le_bytes());
            self.internal_lo[0] = self.internal_lo[1];
            self.internal_hi[0] = self.internal_hi[1];
            if let Some((lo, hi)) = self.in_fifo.pop_pair() {
                if self.fp >= 2 {
                    self.internal_lo[1] = lo;
                    self.internal_hi[1] = hi;
                } else {
                    self.internal_lo[0] = lo;
                    self.internal_hi[0] = hi;
                    self.internal_lo[1] = 0;
                    self.internal_hi[1] = 0;
                }
            } else {
                self.internal_lo[1] = 0;
                self.internal_hi[1] = 0;
                self.fp = self.fp.saturating_sub(1);
            }
        } else {
            for chunk in dst.as_chunks_mut::<4>().0 {
                let w = self.peek_bits(32).unwrap_or(0);
                self.advance_bits(32);
                chunk.copy_from_slice(&w.to_be_bytes());
            }
        }
    }

    /// Reads 1 aligned/unaligned byte (8 bits) from the bitstream if available.
    #[inline]
    fn read_bitstream_byte(&mut self) -> Option<u8> {
        let v = self.peek_bits(8)?;
        self.advance_bits(8);
        Some(v as u8)
    }

    /// Flushes as many quadwords as fit from `mb_out[mb_out_pos..mb_out_len]` into `out_fifo`.
    #[inline]
    fn flush_mb_out_to_fifo(&mut self) {
        let avail_qw = usize::from(self.mb_out_len.saturating_sub(self.mb_out_pos)) >> 4;
        let free_qw = FIFO_QWORDS.saturating_sub(self.out_fifo.len());
        let count = avail_qw.min(free_qw);
        if count == 0 {
            return;
        }
        let pos = usize::from(self.mb_out_pos);
        let byte_len = count << 4;
        let (chunks, _) = self.mb_out[pos..pos + byte_len].as_chunks::<16>();
        let mut tail =
            (usize::from(self.out_fifo.head) + usize::from(self.out_fifo.len)) & (FIFO_QWORDS - 1);
        for chunk in chunks {
            let (halves, _) = chunk.as_chunks::<8>();
            self.out_fifo.lo[tail] = u64::from_le_bytes(halves[0]);
            self.out_fifo.hi[tail] = u64::from_le_bytes(halves[1]);
            tail = (tail + 1) & (FIFO_QWORDS - 1);
        }
        self.out_fifo.len += count as u8;
        self.mb_out_pos += byte_len as u16;
    }

    /// Computes `IPU_TOP` (`10002030h`, ps2tek "IPU I/O Registers"): next 32 bits of the
    /// bitstream (left-aligned with whatever bits are currently available), with bit 63
    /// (`BUSY`) set when a command is executing or fewer than 32 bits are available.
    #[must_use]
    pub fn read_top(&self) -> u64 {
        let (bits, avail) = self.peek_bits_left_aligned();
        if !self.is_busy() && avail == 32 {
            u64::from(bits)
        } else {
            u64::from(bits) | (1u64 << 63)
        }
    }

    /// Computes `IPU_CMD` (`10002000h` read, ps2tek "IPU I/O Registers").
    #[must_use]
    pub fn read_cmd(&self) -> u64 {
        let low = if !self.has_run_cmd {
            // ps2tek quirk (Theme Park Rollercoaster): before any command has been sent,
            // IPU_CMD reflects the first 32 bits of the bitstream in the input FIFO.
            self.peek_bits(32).unwrap_or(self.cmd_result)
        } else {
            self.cmd_result
        };
        let busy = if self.is_busy() { 1u64 << 63 } else { 0 };
        u64::from(low) | busy
    }

    /// Computes `IPU_CTRL` (`10002010h` read, ps2tek "IPU I/O Registers").
    #[must_use]
    pub fn read_ctrl(&self) -> u32 {
        let ifc = u32::from(self.in_fifo.len) & 0x0F;
        let ofc = (u32::from(self.out_fifo.len) & 0x0F) << 4;
        let busy = if self.is_busy() { ctrl_bits::BUSY } else { 0 };
        (self.ctrl & !0xFF & !ctrl_bits::BUSY) | ifc | ofc | busy
    }

    /// Computes `IPU_BP` (`10002020h` read, ps2tek "IPU I/O Registers").
    #[must_use]
    pub fn read_bp(&self) -> u32 {
        u32::from(self.bp & 0x7F)
            | (u32::from(self.in_fifo.len & 0x0F) << 8)
            | (u32::from(self.fp & 0x03) << 16)
    }

    /// Pushes one quadword into the input FIFO (from `IPU_TO` DMA or `10007010h`), refilling
    /// the internal buffer and waking any stalled command.
    pub fn push_in_qword(&mut self, q: Qword) -> bool {
        if !self.in_fifo.push(q) {
            return false;
        }
        self.refill_internal();
        self.waiting_for_input = false;
        self.schedule_if_runnable();
        true
    }

    /// Pops one quadword from the output FIFO (from `IPU_FROM` DMA or `10007000h`), waking any
    /// output-stalled command.
    pub fn pop_out_qword(&mut self) -> Option<Qword> {
        let q = self.out_fifo.pop()?;
        self.schedule_if_runnable();
        Some(q)
    }

    /// Starts an IPU command written to `IPU_CMD` (`10002000h`, ps2tek "IPU Commands").
    fn start_command(&mut self, raw: u32) {
        let code = (raw >> 28) & 0x0F;
        let opt = raw & 0x0FFF_FFFF;
        // ps2tek: "When a command is sent, ECD and SCD are cleared to 0."
        self.ctrl &= !(ctrl_bits::ECD | ctrl_bits::SCD);
        self.has_run_cmd = true;
        self.active_opt = opt;
        self.progress_bytes = 0;
        self.mb_out_pos = 0;
        self.mb_out_len = 0;
        self.waiting_for_input = false;
        self.bdec_phase = 0;

        match code {
            // 00h BCLR - Clear Input FIFO, set BP = opt[0..=7].
            0x00 => {
                self.in_fifo.clear();
                self.fp = 0;
                self.internal_lo = [0; INTERNAL_QWORDS];
                self.internal_hi = [0; INTERNAL_QWORDS];
                self.bp = (opt & 0x7F) as u8;
                self.active_cmd = ActiveCmd::Idle;
                self.event_at = NEVER;
            }
            // 01h IDEC - Slice Decode.
            0x01 => {
                self.skip_bits_left = (opt & 0x3F) as u8;
                self.bdec_qsc = ((opt >> 16) & 0x1F) as u8;
                self.bdec_dt = false;
                self.bdec_mbi = true;
                self.idec_has_quant = false;
                self.active_cmd = ActiveCmd::Idec;
                self.schedule_if_runnable();
            }
            // 02h BDEC - Macroblock Decode.
            0x02 => {
                self.skip_bits_left = (opt & 0x3F) as u8;
                self.bdec_qsc = ((opt >> 16) & 0x1F) as u8;
                self.bdec_dt = ((opt >> 25) & 1) != 0;
                self.bdec_mbi = ((opt >> 27) & 1) != 0;
                self.active_cmd = ActiveCmd::Bdec;
                self.schedule_if_runnable();
            }
            // 03h VDEC - VLC Decode.
            0x03 => {
                self.skip_bits_left = (opt & 0x3F) as u8;
                self.active_cmd = ActiveCmd::Vdec;
                self.schedule_if_runnable();
            }
            // 04h FDEC - Fixed-length Decode.
            0x04 => {
                self.skip_bits_left = (opt & 0x3F) as u8;
                self.active_cmd = ActiveCmd::Fdec;
                self.schedule_if_runnable();
            }
            // 05h SETIQ - Set Intra / Non-Intra Quantization Table (64 bytes).
            0x05 => {
                self.skip_bits_left = (opt & 0x3F) as u8;
                self.active_cmd = ActiveCmd::SetIq;
                self.schedule_if_runnable();
            }
            // 06h SETVQ - Set 16-entry RGB555 VQ/CLUT Table (32 bytes; mislabeled SETIQ in ps2tek).
            0x06 => {
                self.skip_bits_left = 0;
                self.active_cmd = ActiveCmd::SetVq;
                self.schedule_if_runnable();
            }
            // 07h CSC - Color Space Conversion of MBC (0..=10) macroblocks.
            0x07 => {
                self.mb_remaining = (opt & 0x07FF) as u16;
                if self.mb_remaining == 0 {
                    self.active_cmd = ActiveCmd::Idle;
                    self.event_at = NEVER;
                } else {
                    self.active_cmd = ActiveCmd::Csc;
                    self.schedule_if_runnable();
                }
            }
            // 08h PACK - RGB32 -> INDX4/RGB16 conversion of MBC (0..=10) macroblocks.
            0x08 => {
                self.mb_remaining = (opt & 0x07FF) as u16;
                if self.mb_remaining == 0 {
                    self.active_cmd = ActiveCmd::Idle;
                    self.event_at = NEVER;
                } else {
                    self.active_cmd = ActiveCmd::Pack;
                    self.schedule_if_runnable();
                }
            }
            // 09h SETTH - Set Alpha Thresholds TH0 (bits 0..=8) and TH1 (bits 16..=24).
            0x09 => {
                self.th0 = (opt & 0x01FF) as u16;
                self.th1 = ((opt >> 16) & 0x01FF) as u16;
                self.active_cmd = ActiveCmd::Idle;
                self.event_at = NEVER;
            }
            _ => {
                self.ctrl |= ctrl_bits::ECD;
                self.active_cmd = ActiveCmd::Idle;
                self.event_at = NEVER;
            }
        }
    }

    /// Checks whether the currently active command can make forward progress right now.
    #[inline]
    fn can_step(&self) -> bool {
        match self.active_cmd {
            ActiveCmd::Idle => false,
            ActiveCmd::Fdec => self.available_bits() >= u32::from(self.skip_bits_left) + 32,
            ActiveCmd::Vdec => {
                !self.waiting_for_input && self.available_bits() > u32::from(self.skip_bits_left)
            }
            ActiveCmd::Idec | ActiveCmd::Bdec => {
                if self.mb_out_pos < self.mb_out_len {
                    !self.out_fifo.is_full()
                } else {
                    !self.waiting_for_input
                        && self.available_bits() >= u32::from(self.skip_bits_left)
                }
            }
            ActiveCmd::SetIq => {
                if self.skip_bits_left > 0 {
                    self.available_bits() >= u32::from(self.skip_bits_left)
                } else {
                    self.available_bits() >= 8
                }
            }
            ActiveCmd::SetVq => self.available_bits() >= 16,
            ActiveCmd::Csc | ActiveCmd::Pack => {
                if self.mb_out_pos < self.mb_out_len {
                    !self.out_fifo.is_full()
                } else {
                    self.available_bits() >= 128
                }
            }
        }
    }

    #[inline(always)]
    fn schedule_if_runnable(&mut self) {
        if self.can_step() {
            if self.event_at == NEVER {
                self.event_at = self.at.saturating_add(STEP_COST_PLACEHOLDER);
            }
        } else {
            self.event_at = NEVER;
        }
    }

    /// Executes one step of the active command when `self.event_at` is reached.
    fn step_command(&mut self) {
        self.event_at = NEVER;
        match self.active_cmd {
            ActiveCmd::Idle => {}
            ActiveCmd::Fdec => {
                if self.skip_bits_left > 0 {
                    let skip = u32::from(self.skip_bits_left);
                    if !self.advance_bits(skip) {
                        return;
                    }
                    self.skip_bits_left = 0;
                }
                if let Some(bits) = self.peek_bits(32) {
                    self.cmd_result = bits;
                    if (bits >> 8) == 0x00_0001 {
                        self.ctrl |= ctrl_bits::SCD;
                    }
                    self.active_cmd = ActiveCmd::Idle;
                }
            }
            ActiveCmd::Vdec => {
                self.step_vdec();
            }
            ActiveCmd::Bdec => {
                self.step_bdec_or_idec(false);
            }
            ActiveCmd::Idec => {
                self.step_bdec_or_idec(true);
            }
            ActiveCmd::SetIq => {
                if self.skip_bits_left > 0 {
                    let skip = u32::from(self.skip_bits_left);
                    if !self.advance_bits(skip) {
                        return;
                    }
                    self.skip_bits_left = 0;
                }
                let non_intra = ((self.active_opt >> 27) & 1) != 0;
                while usize::from(self.progress_bytes) < 64 {
                    let Some(byte) = self.read_bitstream_byte() else {
                        break;
                    };
                    let idx = usize::from(self.progress_bytes);
                    if non_intra {
                        self.iq_non_intra[idx] = byte;
                    } else {
                        self.iq_intra[idx] = byte;
                    }
                    self.progress_bytes += 1;
                }
                if usize::from(self.progress_bytes) >= 64 {
                    self.active_cmd = ActiveCmd::Idle;
                }
            }
            ActiveCmd::SetVq => {
                while usize::from(self.progress_bytes) < 32 && self.available_bits() >= 16 {
                    let lo = self.read_bitstream_byte().unwrap_or(0);
                    let hi = self.read_bitstream_byte().unwrap_or(0);
                    let entry_idx = usize::from(self.progress_bytes) / 2;
                    self.vq_clut[entry_idx] = u16::from_le_bytes([lo, hi]);
                    self.progress_bytes += 2;
                }
                if usize::from(self.progress_bytes) >= 32 {
                    self.active_cmd = ActiveCmd::Idle;
                }
            }
            ActiveCmd::Csc => {
                self.step_macroblock_converter(384, false);
            }
            ActiveCmd::Pack => {
                self.step_macroblock_converter(1024, true);
            }
        }
        self.schedule_if_runnable();
    }

    /// Executes `03h VDEC`: skips `FB` bits, decodes one VLC symbol from `TBL` (`0=MBAI`,
    /// `1=MBType`, `2=MotionCode`, `3=DMVector`), advances `BP` by the decoded codeword length,
    /// and stores `(bit_len << 16) | (val as u16)` in `IPU_CMD[31:0]`.
    fn step_vdec(&mut self) {
        if self.skip_bits_left > 0 {
            let skip = u32::from(self.skip_bits_left);
            if !self.advance_bits(skip) {
                self.waiting_for_input = true;
                return;
            }
            self.skip_bits_left = 0;
        }
        let tbl = (self.active_opt >> 26) & 3;
        let (bits, avail) = self.peek_bits_left_aligned();
        let matched = match tbl {
            0 => decode_mbai(bits, avail),
            1 => match (self.ctrl >> 24) & 7 {
                1 => decode_mbtype_i(bits, avail),
                2 => decode_mbtype_p(bits, avail),
                3 => decode_mbtype_b(bits, avail),
                4 => decode_mbtype_d(bits, avail),
                _ => {
                    self.ctrl |= ctrl_bits::ECD;
                    self.active_cmd = ActiveCmd::Idle;
                    return;
                }
            },
            2 => decode_motion_code(bits, avail),
            _ => decode_dmvector(bits, avail),
        };
        match matched {
            VlcMatch::Hit(val, len) => {
                self.advance_bits(u32::from(len));
                self.cmd_result = (u32::from(len) << 16) | u32::from(val as u16);
                self.active_cmd = ActiveCmd::Idle;
            }
            VlcMatch::NeedMoreBits => {
                self.waiting_for_input = true;
            }
            VlcMatch::Error => {
                self.ctrl |= ctrl_bits::ECD;
                self.active_cmd = ActiveCmd::Idle;
            }
        }
    }

    #[inline]
    fn reset_dc_predictors(&mut self) {
        let idp = ((self.ctrl >> 16) & 3).min(3);
        let reset_val = (128i32 << idp) as i16;
        self.dc_pred = [reset_val; 3];
    }

    #[inline]
    fn set_ctrl_cbp(&mut self, cbp: u8) {
        self.ctrl = (self.ctrl & !(0x3F << 8)) | (u32::from(cbp & 0x3F) << 8);
    }

    /// Streams `02h BDEC` (single macroblock -> 768 bytes of `i16` Y/Cb/Cr) or
    /// `01h IDEC` (intra slice -> RGB32/RGB16 via CSC until start code `SCD`).
    fn step_bdec_or_idec(&mut self, is_idec: bool) {
        const PHASE_START: u8 = 0;
        const PHASE_READ_CBP: u8 = 1;
        const PHASE_BLOCK_START: u8 = 2;
        const PHASE_BLOCK_DC: u8 = 3;
        const PHASE_BLOCK_AC: u8 = 4;
        const PHASE_FLUSH_OUT: u8 = 5;
        const PHASE_IDEC_NEXT_MB: u8 = 6;
        const PHASE_IDEC_MBTYPE: u8 = 7;
        const PHASE_IDEC_DT_QSC: u8 = 8;

        loop {
            match self.bdec_phase {
                PHASE_START => {
                    if self.skip_bits_left > 0 {
                        let skip = u32::from(self.skip_bits_left);
                        if !self.advance_bits(skip) {
                            self.waiting_for_input = true;
                            return;
                        }
                        self.skip_bits_left = 0;
                    }
                    if is_idec {
                        self.reset_dc_predictors();
                        self.bdec_phase = PHASE_IDEC_NEXT_MB;
                    } else {
                        let dcr = ((self.active_opt >> 26) & 1) != 0;
                        if dcr || !self.bdec_mbi {
                            self.reset_dc_predictors();
                        }
                        self.mb_out[..768].fill(0);
                        self.bdec_block_idx = 0;
                        self.bdec_coeffs = [0; 64];
                        if self.bdec_mbi {
                            self.bdec_cbp = 0x3F;
                            self.set_ctrl_cbp(0x3F);
                            self.bdec_phase = PHASE_BLOCK_START;
                        } else {
                            self.bdec_phase = PHASE_READ_CBP;
                        }
                    }
                }
                PHASE_IDEC_NEXT_MB => {
                    let (bits, avail) = self.peek_bits_left_aligned();
                    if avail < 23 {
                        self.waiting_for_input = true;
                        return;
                    }
                    if (bits >> 9) == 0 {
                        // Start code prefix (23 zero bits): terminate slice and set SCD.
                        self.ctrl |= ctrl_bits::SCD;
                        self.active_cmd = ActiveCmd::Idle;
                        return;
                    }
                    match decode_mbai(bits, avail) {
                        VlcMatch::Hit(val, len) => {
                            self.advance_bits(u32::from(len));
                            if val == 34 {
                                // MPEG-1 macroblock stuffing: ignore and continue.
                            } else if val == 35 {
                                // Macroblock escape (+33): resets DC predictors.
                                self.reset_dc_predictors();
                            } else {
                                if val > 1 {
                                    self.reset_dc_predictors();
                                }
                                self.bdec_phase = PHASE_IDEC_MBTYPE;
                            }
                        }
                        VlcMatch::NeedMoreBits => {
                            self.waiting_for_input = true;
                            return;
                        }
                        VlcMatch::Error => {
                            self.ctrl |= ctrl_bits::ECD;
                            self.active_cmd = ActiveCmd::Idle;
                            return;
                        }
                    }
                }
                PHASE_IDEC_MBTYPE => {
                    let (bits, avail) = self.peek_bits_left_aligned();
                    match decode_mbtype_i(bits, avail) {
                        VlcMatch::Hit(val, len) => {
                            self.advance_bits(u32::from(len));
                            self.idec_has_quant = (val & 0x10) != 0;
                            self.bdec_phase = PHASE_IDEC_DT_QSC;
                        }
                        VlcMatch::NeedMoreBits => {
                            self.waiting_for_input = true;
                            return;
                        }
                        VlcMatch::Error => {
                            self.ctrl |= ctrl_bits::ECD;
                            self.active_cmd = ActiveCmd::Idle;
                            return;
                        }
                    }
                }
                PHASE_IDEC_DT_QSC => {
                    let dtd = ((self.active_opt >> 24) & 1) != 0;
                    let need = u32::from(dtd) + if self.idec_has_quant { 5 } else { 0 };
                    if self.available_bits() < need {
                        self.waiting_for_input = true;
                        return;
                    }
                    if dtd {
                        let dt_bit = self.peek_bits(1).unwrap_or(0);
                        self.advance_bits(1);
                        self.bdec_dt = dt_bit != 0;
                    } else {
                        self.bdec_dt = false;
                    }
                    if self.idec_has_quant {
                        let qsc = self.peek_bits(5).unwrap_or(0) as u8;
                        self.advance_bits(5);
                        self.bdec_qsc = qsc;
                    }
                    self.mb_in[..384].fill(0);
                    self.bdec_mbi = true;
                    self.bdec_cbp = 0x3F;
                    self.set_ctrl_cbp(0x3F);
                    self.bdec_block_idx = 0;
                    self.bdec_coeffs = [0; 64];
                    self.bdec_phase = PHASE_BLOCK_START;
                }
                PHASE_READ_CBP => {
                    let (bits, avail) = self.peek_bits_left_aligned();
                    match decode_cbp(bits, avail) {
                        VlcMatch::Hit(val, len) => {
                            self.advance_bits(u32::from(len));
                            self.bdec_cbp = (val as u8) & 0x3F;
                            self.set_ctrl_cbp(self.bdec_cbp);
                            self.bdec_phase = PHASE_BLOCK_START;
                        }
                        VlcMatch::NeedMoreBits => {
                            self.waiting_for_input = true;
                            return;
                        }
                        VlcMatch::Error => {
                            self.ctrl |= ctrl_bits::ECD;
                            self.active_cmd = ActiveCmd::Idle;
                            return;
                        }
                    }
                }
                PHASE_BLOCK_START => {
                    while self.bdec_block_idx < 6
                        && ((self.bdec_cbp >> (5 - self.bdec_block_idx)) & 1) == 0
                    {
                        self.bdec_block_idx += 1;
                    }
                    if self.bdec_block_idx >= 6 {
                        if is_idec {
                            let ofm = ((self.active_opt >> 27) & 1) != 0;
                            let sgn = ((self.active_opt >> 25) & 1) != 0;
                            self.convert_csc_inner(ofm, sgn);
                        } else {
                            self.mb_out_pos = 0;
                            self.mb_out_len = 768;
                        }
                        self.bdec_phase = PHASE_FLUSH_OUT;
                        continue;
                    }
                    self.bdec_coeffs = [0; 64];
                    if self.bdec_mbi {
                        self.bdec_coeff_idx = 1;
                        self.bdec_phase = PHASE_BLOCK_DC;
                    } else {
                        self.bdec_coeff_idx = 0;
                        self.bdec_phase = PHASE_BLOCK_AC;
                    }
                }
                PHASE_BLOCK_DC => {
                    let cc = if self.bdec_block_idx < 4 {
                        0usize
                    } else {
                        usize::from(self.bdec_block_idx - 3)
                    };
                    let (bits, avail) = self.peek_bits_left_aligned();
                    let matched = if cc == 0 {
                        decode_dc_size_luma(bits, avail)
                    } else {
                        decode_dc_size_chroma(bits, avail)
                    };
                    match matched {
                        VlcMatch::Hit(size, len) => {
                            let size_u = size as u32;
                            let total = u32::from(len) + size_u;
                            if self.available_bits() < total {
                                self.waiting_for_input = true;
                                return;
                            }
                            let diff = if size_u == 0 {
                                self.advance_bits(u32::from(len));
                                0i32
                            } else if total <= avail {
                                let raw = (bits << u32::from(len)) >> (32 - size_u);
                                self.advance_bits(total);
                                if (raw & (1u32 << (size_u - 1))) != 0 {
                                    raw as i32
                                } else {
                                    (raw as i32) - ((1i32 << size_u) - 1)
                                }
                            } else {
                                self.advance_bits(u32::from(len));
                                let raw = self.peek_bits(size as u8).unwrap_or(0);
                                self.advance_bits(size_u);
                                if (raw & (1u32 << (size_u - 1))) != 0 {
                                    raw as i32
                                } else {
                                    (raw as i32) - ((1i32 << size_u) - 1)
                                }
                            };
                            let dc_val = i32::from(self.dc_pred[cc]) + diff;
                            self.dc_pred[cc] = dc_val as i16;
                            let idp = ((self.ctrl >> 16) & 3).min(3);
                            let dc_mult = 8i32 >> idp;
                            self.bdec_coeffs[0] = (dc_val * dc_mult).clamp(-2048, 2047) as i16;
                            self.bdec_coeff_idx = 1;
                            self.bdec_phase = PHASE_BLOCK_AC;
                        }
                        VlcMatch::NeedMoreBits => {
                            self.waiting_for_input = true;
                            return;
                        }
                        VlcMatch::Error => {
                            self.ctrl |= ctrl_bits::ECD;
                            self.active_cmd = ActiveCmd::Idle;
                            return;
                        }
                    }
                }
                PHASE_BLOCK_AC => {
                    let mp1 = ((self.ctrl >> 23) & 1) != 0;
                    let ivf = ((self.ctrl >> 21) & 1) != 0;
                    let alt_scan = ((self.ctrl >> 20) & 1) != 0;
                    let qst = ((self.ctrl >> 22) & 1) != 0;
                    let scan = if alt_scan && !mp1 { &SCAN_ALTERNATE } else { &SCAN_ZIGZAG };
                    let q_scale = if qst && !mp1 {
                        QSCALE_NONLINEAR[usize::from(self.bdec_qsc & 0x1F)]
                    } else {
                        i32::from(self.bdec_qsc & 0x1F) * 2
                    };
                    let mbi = self.bdec_mbi;
                    let use_b15 = mbi && ivf && !mp1;

                    loop {
                        let (bits, avail) = self.peek_bits_left_aligned();
                        let matched = if use_b15 {
                            decode_dct_b15(bits, avail)
                        } else {
                            decode_dct_b14(bits, avail, !mbi && self.bdec_coeff_idx == 0)
                        };
                        let (run, level) = match matched {
                            VlcMatch::NeedMoreBits => {
                                self.waiting_for_input = true;
                                return;
                            }
                            VlcMatch::Error => {
                                self.ctrl |= ctrl_bits::ECD;
                                self.active_cmd = ActiveCmd::Idle;
                                return;
                            }
                            VlcMatch::Hit(DctToken::Eob, len) => {
                                self.advance_bits(u32::from(len));
                                self.finalize_bdec_block(is_idec, mp1);
                                self.bdec_block_idx += 1;
                                self.bdec_phase = PHASE_BLOCK_START;
                                break;
                            }
                            VlcMatch::Hit(DctToken::RunLevel(run, lvl), len) => {
                                self.advance_bits(u32::from(len));
                                (run, i32::from(lvl))
                            }
                            VlcMatch::Hit(DctToken::Escape, len) => {
                                if !mp1 {
                                    let need = u32::from(len) + 18;
                                    if self.available_bits() < need {
                                        self.waiting_for_input = true;
                                        return;
                                    }
                                    if need <= avail {
                                        let payload = (bits << u32::from(len)) >> 14;
                                        self.advance_bits(need);
                                        let run = (payload >> 12) as u8;
                                        let raw12 = payload & 0xFFF;
                                        let lvl = ((raw12 << 20) as i32) >> 20;
                                        (run, lvl)
                                    } else {
                                        self.advance_bits(u32::from(len));
                                        let run = self.peek_bits(6).unwrap_or(0) as u8;
                                        self.advance_bits(6);
                                        let raw12 = self.peek_bits(12).unwrap_or(0);
                                        self.advance_bits(12);
                                        let lvl = ((raw12 << 20) as i32) >> 20;
                                        (run, lvl)
                                    }
                                } else {
                                    let base_need = u32::from(len) + 14;
                                    if self.available_bits() < base_need {
                                        self.waiting_for_input = true;
                                        return;
                                    }
                                    let peek14 = self.peek_bits(len + 14).unwrap_or(0);
                                    let raw8 = (peek14 & 0xFF) as u8;
                                    let extra = if raw8 == 0x00 || raw8 == 0x80 { 8 } else { 0 };
                                    if self.available_bits() < base_need + extra {
                                        self.waiting_for_input = true;
                                        return;
                                    }
                                    self.advance_bits(u32::from(len));
                                    let run = self.peek_bits(6).unwrap_or(0) as u8;
                                    self.advance_bits(6);
                                    let raw8 = self.peek_bits(8).unwrap_or(0) as u8;
                                    self.advance_bits(8);
                                    let lvl = if raw8 == 0x00 {
                                        let ext = self.peek_bits(8).unwrap_or(0) as i32;
                                        self.advance_bits(8);
                                        ext
                                    } else if raw8 == 0x80 {
                                        let ext = self.peek_bits(8).unwrap_or(0) as i32;
                                        self.advance_bits(8);
                                        ext - 256
                                    } else {
                                        i32::from(raw8 as i8)
                                    };
                                    (run, lvl)
                                }
                            }
                        };

                        let k = usize::from(self.bdec_coeff_idx) + usize::from(run);
                        if k >= 64 {
                            self.ctrl |= ctrl_bits::ECD;
                            self.active_cmd = ActiveCmd::Idle;
                            return;
                        }
                        let raster = usize::from(scan[k]);
                        let w_idx = usize::from(ZIGZAG_INV[raster]);
                        let w = i32::from(if mbi {
                            self.iq_intra[w_idx]
                        } else {
                            self.iq_non_intra[w_idx]
                        });
                        let mut val = if mbi {
                            (2 * level * w * q_scale) / 32
                        } else {
                            ((2 * level + level.signum()) * w * q_scale) / 32
                        };
                        if mp1 && val != 0 && (val & 1) == 0 {
                            val -= val.signum();
                        }
                        self.bdec_coeffs[raster] = val.clamp(-2048, 2047) as i16;
                        self.bdec_coeff_idx = (k + 1) as u8;
                    }
                }
                PHASE_FLUSH_OUT => {
                    self.flush_mb_out_to_fifo();
                    if self.mb_out_pos < self.mb_out_len {
                        return;
                    }
                    self.mb_out_pos = 0;
                    self.mb_out_len = 0;
                    if is_idec {
                        self.bdec_phase = PHASE_IDEC_NEXT_MB;
                    } else {
                        self.active_cmd = ActiveCmd::Idle;
                        return;
                    }
                }
                _ => {
                    self.active_cmd = ActiveCmd::Idle;
                    return;
                }
            }
        }
    }

    /// Applies MPEG-2 mismatch control, runs 8×8 IDCT on `bdec_coeffs`, and stores the
    /// clamped block samples into `mb_out` (`BDEC`, 768 B `i16`) or `mb_in` (`IDEC`, 384 B `u8`).
    fn finalize_bdec_block(&mut self, is_idec: bool, mp1: bool) {
        let mut sum = i32::from(self.bdec_coeffs[0]);
        let mut ac_or = 0i16;
        for &c in &self.bdec_coeffs[1..] {
            sum += i32::from(c);
            ac_or |= c;
        }
        if !mp1 && (sum & 1) == 0 {
            self.bdec_coeffs[63] ^= 1;
            ac_or |= self.bdec_coeffs[63];
        }

        let blk = self.bdec_block_idx;
        let dt = self.bdec_dt;
        let (row_base, row_stride): (usize, usize) = match blk {
            0 => (0, if dt { 32 } else { 16 }),
            1 => (8, if dt { 32 } else { 16 }),
            2 => (if dt { 16 } else { 128 }, if dt { 32 } else { 16 }),
            3 => (if dt { 24 } else { 136 }, if dt { 32 } else { 16 }),
            4 => (256, 8),
            _ => (320, 8),
        };

        if ac_or == 0 {
            // Pure DC-only block: exact match to `idct_8x8` (`((dc << 3) + 32) >> 6 == (dc + 4) >> 3`).
            let dc = ((i32::from(self.bdec_coeffs[0]) + 4) >> 3) as i16;
            self.bdec_coeffs.fill(dc);
            if is_idec {
                let s = dc.clamp(0, 255) as u8;
                for r in 0..8usize {
                    let dst = row_base + r * row_stride;
                    self.mb_in[dst..dst + 8].fill(s);
                }
            } else {
                let (lo, hi) = if self.bdec_mbi { (0i16, 255i16) } else { (-256i16, 255i16) };
                let bytes = dc.clamp(lo, hi).to_le_bytes();
                let mut row16 = [0u8; 16];
                for chunk in row16.as_chunks_mut::<2>().0 {
                    chunk.copy_from_slice(&bytes);
                }
                for r in 0..8usize {
                    let off = (row_base + r * row_stride) * 2;
                    self.mb_out[off..off + 16].copy_from_slice(&row16);
                }
            }
            return;
        }

        idct::idct_8x8(&mut self.bdec_coeffs);

        if is_idec {
            for r in 0..8usize {
                let src = &self.bdec_coeffs[r * 8..r * 8 + 8];
                let dst = &mut self.mb_in[row_base + r * row_stride..row_base + r * row_stride + 8];
                for c in 0..8usize {
                    dst[c] = src[c].clamp(0, 255) as u8;
                }
            }
        } else {
            let (lo, hi) = if self.bdec_mbi { (0i16, 255i16) } else { (-256i16, 255i16) };
            for r in 0..8usize {
                let src = &self.bdec_coeffs[r * 8..r * 8 + 8];
                let off = (row_base + r * row_stride) * 2;
                let dst = &mut self.mb_out[off..off + 16];
                for c in 0..8usize {
                    let s = src[c].clamp(lo, hi).to_le_bytes();
                    dst[c * 2] = s[0];
                    dst[c * 2 + 1] = s[1];
                }
            }
        }
    }

    /// Streams input bytes into `mb_in`, runs `CSC` (384 B in) or `PACK` (1,024 B in), and
    /// flushes 16-byte quadwords from `mb_out` into `out_fifo` without heap allocation.
    fn step_macroblock_converter(&mut self, in_size: usize, is_pack: bool) {
        // First flush any pending converted output quadwords.
        if self.mb_out_pos < self.mb_out_len {
            self.flush_mb_out_to_fifo();
        }
        if self.mb_out_pos < self.mb_out_len {
            return;
        }
        if self.mb_out_len > 0 {
            self.mb_out_pos = 0;
            self.mb_out_len = 0;
            self.mb_remaining = self.mb_remaining.saturating_sub(1);
            if self.mb_remaining == 0 {
                self.active_cmd = ActiveCmd::Idle;
                return;
            }
        }

        // Gather input bytes for the next macroblock (16 bytes per quadword).
        if self.bp == 0 {
            let need_qw = (in_size.saturating_sub(usize::from(self.progress_bytes))) >> 4;
            let avail_qw = usize::from(self.fp) + self.in_fifo.len();
            let take_qw = need_qw.min(avail_qw);
            if take_qw > 0 {
                let mut dst = usize::from(self.progress_bytes);
                let mut rem = take_qw;
                let from_internal = rem.min(usize::from(self.fp));
                for i in 0..from_internal {
                    self.mb_in[dst..dst + 8].copy_from_slice(&self.internal_lo[i].to_le_bytes());
                    self.mb_in[dst + 8..dst + 16]
                        .copy_from_slice(&self.internal_hi[i].to_le_bytes());
                    dst += 16;
                }
                if from_internal == 1 && self.fp == 2 {
                    self.internal_lo[0] = self.internal_lo[1];
                    self.internal_hi[0] = self.internal_hi[1];
                    self.internal_lo[1] = 0;
                    self.internal_hi[1] = 0;
                    self.fp = 1;
                } else if from_internal > 0 {
                    self.internal_lo = [0; INTERNAL_QWORDS];
                    self.internal_hi = [0; INTERNAL_QWORDS];
                    self.fp -= from_internal as u8;
                }
                rem -= from_internal;
                if rem > 0 {
                    let mut head = usize::from(self.in_fifo.head);
                    for _ in 0..rem {
                        self.mb_in[dst..dst + 8]
                            .copy_from_slice(&self.in_fifo.lo[head].to_le_bytes());
                        self.mb_in[dst + 8..dst + 16]
                            .copy_from_slice(&self.in_fifo.hi[head].to_le_bytes());
                        head = (head + 1) & (FIFO_QWORDS - 1);
                        dst += 16;
                    }
                    self.in_fifo.head = head as u8;
                    self.in_fifo.len -= rem as u8;
                }
                if usize::from(self.fp) < INTERNAL_QWORDS && !self.in_fifo.is_empty() {
                    self.refill_internal();
                }
                self.progress_bytes = dst as u16;
            }
        } else {
            while usize::from(self.progress_bytes) < in_size && self.available_bits() >= 128 {
                let dst = usize::from(self.progress_bytes);
                let mut q = [0u8; 16];
                self.pop_bitstream_qword_bytes(&mut q);
                self.mb_in[dst..dst + 16].copy_from_slice(&q);
                self.progress_bytes += 16;
            }
        }
        if usize::from(self.progress_bytes) < in_size {
            return;
        }
        self.progress_bytes = 0;

        let ofm = ((self.active_opt >> 27) & 1) != 0;
        if is_pack {
            self.convert_pack(ofm);
        } else {
            self.convert_csc(ofm);
        }

        // Push as many converted quadwords as immediately fit in `out_fifo`.
        self.flush_mb_out_to_fifo();
        if self.mb_out_pos >= self.mb_out_len && self.mb_out_len > 0 {
            self.mb_out_pos = 0;
            self.mb_out_len = 0;
            self.mb_remaining = self.mb_remaining.saturating_sub(1);
            if self.mb_remaining == 0 {
                self.active_cmd = ActiveCmd::Idle;
            }
        }
    }

    /// Converts one 16×16 YCbCr 4:2:0 macroblock in `mb_in[0..384]` into RGB32 (`ofm == false`,
    /// 1,024 bytes) or RGB16 (`ofm == true`, 512 bytes) in `mb_out`.
    ///
    /// Uses standard ITU-R BT.601 YCbCr-to-RGB conversion (`docs/hw/ipu.md`: exact PS2 IPU
    /// fixed-point rounding and `DTE` dither matrix are not known from ps2tek and need
    /// ps2autotests verification).
    fn convert_csc(&mut self, ofm_rgb16: bool) {
        self.convert_csc_inner(ofm_rgb16, false);
    }

    fn convert_csc_inner(&mut self, ofm_rgb16: bool, sgn: bool) {
        self.mb_out_pos = 0;
        self.mb_out_len = if ofm_rgb16 { 512 } else { 1024 };
        let th0 = self.th0;
        let th1 = self.th1;
        let y_plane = &self.mb_in[0..256];
        let cb_plane = &self.mb_in[256..320];
        let cr_plane = &self.mb_in[320..384];
        let mb_out = &mut self.mb_out;

        if !ofm_rgb16 && !sgn {
            let out_pixels = mb_out[..1024].as_chunks_mut::<4>().0;
            if th0 == 0 && th1 == 0 {
                convert_csc_rgba32_fast(y_plane, cb_plane, cr_plane, out_pixels);
            } else {
                convert_csc_rgba32_threshold_fast(
                    y_plane, cb_plane, cr_plane, out_pixels, th0, th1,
                );
            }
            return;
        }

        for cy in 0..8usize {
            let y_row0 = cy * 32;
            let y_row1 = y_row0 + 16;
            let chr_row = cy * 8;
            for cx in 0..8usize {
                let cb = i32::from(cb_plane[chr_row + cx]) - 128;
                let cr = i32::from(cr_plane[chr_row + cx]) - 128;
                let r_chr = 409 * cr + 128;
                let g_chr = -100 * cb - 208 * cr + 128;
                let b_chr = 516 * cb + 128;
                let x = cx * 2;
                let idxs = [y_row0 + x, y_row0 + x + 1, y_row1 + x, y_row1 + x + 1];
                for idx in idxs {
                    let c = (i32::from(y_plane[idx]) - 16).max(0) * 298;
                    let mut r = ((c + r_chr) >> 8).clamp(0, 255) as u8;
                    let mut g = ((c + g_chr) >> 8).clamp(0, 255) as u8;
                    let mut b = ((c + b_chr) >> 8).clamp(0, 255) as u8;
                    let lum = u16::from(r.max(g).max(b));
                    if sgn {
                        r = r.wrapping_sub(128);
                        g = g.wrapping_sub(128);
                        b = b.wrapping_sub(128);
                    }
                    if ofm_rgb16 {
                        let a_bit = if lum < th0 { 0u16 } else { 0x8000u16 };
                        let p16 = rgb888_to_rgb555(r, g, b) | a_bit;
                        let off = idx * 2;
                        let bytes = p16.to_le_bytes();
                        mb_out[off] = bytes[0];
                        mb_out[off + 1] = bytes[1];
                    } else {
                        let alpha = if lum < th0 {
                            0x00u8
                        } else if lum < th1 {
                            0x40u8
                        } else {
                            0x80u8
                        };
                        let off = idx * 4;
                        mb_out[off] = r;
                        mb_out[off + 1] = g;
                        mb_out[off + 2] = b;
                        mb_out[off + 3] = alpha;
                    }
                }
            }
        }
    }
}

/// Auto-vectorized 16-pixel YCbCr -> RGBA32 row kernel (`alpha = 0x80`).
/// Kept out-of-line so LLVM vectorizes the 16-lane `i32` -> `u8` math with
/// AVX2/NEON instead of scalar-unrolling chroma pairs.
#[inline(never)]
fn csc_row_rgba32(
    y_row: &[u8; 16],
    r_chr: &[i32; 16],
    g_chr: &[i32; 16],
    b_chr: &[i32; 16],
    dst_row: &mut [[u8; 4]; 16],
) {
    let mut y_c = [0i32; 16];
    let mut r_row = [0u8; 16];
    let mut g_row = [0u8; 16];
    let mut b_row = [0u8; 16];
    for i in 0..16usize {
        y_c[i] = i32::from(y_row[i].saturating_sub(16)) * 298;
    }
    for i in 0..16usize {
        r_row[i] = ((y_c[i] + r_chr[i]) >> 8).clamp(0, 255) as u8;
    }
    for i in 0..16usize {
        g_row[i] = ((y_c[i] + g_chr[i]) >> 8).clamp(0, 255) as u8;
    }
    for i in 0..16usize {
        b_row[i] = ((y_c[i] + b_chr[i]) >> 8).clamp(0, 255) as u8;
    }
    for i in 0..16usize {
        dst_row[i] = [r_row[i], g_row[i], b_row[i], 0x80];
    }
}

/// Auto-vectorized planar 16x16 YCbCr 4:2:0 to RGBA32 converter
/// (alpha = `0x80`), bit-for-bit identical to the BT.601 scalar reference.
#[inline]
fn convert_csc_rgba32_fast(
    y_plane: &[u8],
    cb_plane: &[u8],
    cr_plane: &[u8],
    out_pixels: &mut [[u8; 4]],
) {
    let (y_rows, _) = y_plane.as_chunks::<16>();
    let (cb_rows, _) = cb_plane.as_chunks::<8>();
    let (cr_rows, _) = cr_plane.as_chunks::<8>();
    let (dst_rows, _) = out_pixels.as_chunks_mut::<16>();
    for cy in 0..8usize {
        let cb_row = &cb_rows[cy];
        let cr_row = &cr_rows[cy];
        let mut r_chr = [0i32; 16];
        let mut g_chr = [0i32; 16];
        let mut b_chr = [0i32; 16];
        for cx in 0..8usize {
            let cb = i32::from(cb_row[cx]) - 128;
            let cr = i32::from(cr_row[cx]) - 128;
            let rc = 409 * cr + 128;
            let gc = -100 * cb - 208 * cr + 128;
            let bc = 516 * cb + 128;
            r_chr[cx * 2] = rc;
            r_chr[cx * 2 + 1] = rc;
            g_chr[cx * 2] = gc;
            g_chr[cx * 2 + 1] = gc;
            b_chr[cx * 2] = bc;
            b_chr[cx * 2 + 1] = bc;
        }
        csc_row_rgba32(&y_rows[cy * 2], &r_chr, &g_chr, &b_chr, &mut dst_rows[cy * 2]);
        csc_row_rgba32(&y_rows[cy * 2 + 1], &r_chr, &g_chr, &b_chr, &mut dst_rows[cy * 2 + 1]);
    }
}

/// Auto-vectorized 16-pixel YCbCr -> RGBA32 row kernel with `SETTH` thresholds.
#[inline(never)]
fn csc_row_rgba32_threshold(
    y_row: &[u8; 16],
    r_chr: &[i32; 16],
    g_chr: &[i32; 16],
    b_chr: &[i32; 16],
    dst_row: &mut [[u8; 4]; 16],
    t0: u16,
    t1: u16,
) {
    let mut y_c = [0i32; 16];
    let mut r_row = [0u8; 16];
    let mut g_row = [0u8; 16];
    let mut b_row = [0u8; 16];
    let mut a_row = [0u8; 16];
    for i in 0..16usize {
        y_c[i] = i32::from(y_row[i].saturating_sub(16)) * 298;
    }
    for i in 0..16usize {
        r_row[i] = ((y_c[i] + r_chr[i]) >> 8).clamp(0, 255) as u8;
    }
    for i in 0..16usize {
        g_row[i] = ((y_c[i] + g_chr[i]) >> 8).clamp(0, 255) as u8;
    }
    for i in 0..16usize {
        b_row[i] = ((y_c[i] + b_chr[i]) >> 8).clamp(0, 255) as u8;
    }
    for i in 0..16usize {
        let lum = u16::from(r_row[i].max(g_row[i]).max(b_row[i]));
        a_row[i] = if lum < t0 {
            0x00
        } else if lum < t1 {
            0x40
        } else {
            0x80
        };
    }
    for i in 0..16usize {
        dst_row[i] = [r_row[i], g_row[i], b_row[i], a_row[i]];
    }
}

/// Auto-vectorized planar 16x16 YCbCr 4:2:0 to RGBA32 converter with `SETTH`
/// alpha thresholds (`th0`/`th1`), bit-for-bit identical to the scalar reference.
#[inline]
fn convert_csc_rgba32_threshold_fast(
    y_plane: &[u8],
    cb_plane: &[u8],
    cr_plane: &[u8],
    out_pixels: &mut [[u8; 4]],
    th0: u16,
    th1: u16,
) {
    let t0 = th0.min(256);
    let t1 = th1.min(256);
    let (y_rows, _) = y_plane.as_chunks::<16>();
    let (cb_rows, _) = cb_plane.as_chunks::<8>();
    let (cr_rows, _) = cr_plane.as_chunks::<8>();
    let (dst_rows, _) = out_pixels.as_chunks_mut::<16>();
    for cy in 0..8usize {
        let cb_row = &cb_rows[cy];
        let cr_row = &cr_rows[cy];
        let mut r_chr = [0i32; 16];
        let mut g_chr = [0i32; 16];
        let mut b_chr = [0i32; 16];
        for cx in 0..8usize {
            let cb = i32::from(cb_row[cx]) - 128;
            let cr = i32::from(cr_row[cx]) - 128;
            let rc = 409 * cr + 128;
            let gc = -100 * cb - 208 * cr + 128;
            let bc = 516 * cb + 128;
            r_chr[cx * 2] = rc;
            r_chr[cx * 2 + 1] = rc;
            g_chr[cx * 2] = gc;
            g_chr[cx * 2 + 1] = gc;
            b_chr[cx * 2] = bc;
            b_chr[cx * 2 + 1] = bc;
        }
        csc_row_rgba32_threshold(
            &y_rows[cy * 2],
            &r_chr,
            &g_chr,
            &b_chr,
            &mut dst_rows[cy * 2],
            t0,
            t1,
        );
        csc_row_rgba32_threshold(
            &y_rows[cy * 2 + 1],
            &r_chr,
            &g_chr,
            &b_chr,
            &mut dst_rows[cy * 2 + 1],
            t0,
            t1,
        );
    }
}

impl Ipu {

    /// Converts one 16×16 RGB32 macroblock in `mb_in[0..1024]` into `RGB16` (`ofm == true`,
    /// 512 bytes) or `INDX4` (`ofm == false`, 128 bytes using `vq_clut`).
    fn convert_pack(&mut self, ofm_rgb16: bool) {
        self.mb_out_pos = 0;
        if ofm_rgb16 {
            self.mb_out_len = 512;
            for idx in 0..256usize {
                let r = self.mb_in[idx * 4];
                let g = self.mb_in[idx * 4 + 1];
                let b = self.mb_in[idx * 4 + 2];
                let a = u16::from(self.mb_in[idx * 4 + 3]);
                let a_bit = if a < self.th0 { 0u16 } else { 0x8000u16 };
                let p16 = rgb888_to_rgb555(r, g, b) | a_bit;
                self.mb_out[idx * 2..idx * 2 + 2].copy_from_slice(&p16.to_le_bytes());
            }
        } else {
            self.mb_out_len = 128;
            for pair in 0..128usize {
                let lo = self.nearest_vq_index(pair * 2);
                let hi = self.nearest_vq_index(pair * 2 + 1);
                self.mb_out[pair] = (lo & 0x0F) | ((hi & 0x0F) << 4);
            }
        }
    }

    fn nearest_vq_index(&self, pixel_idx: usize) -> u8 {
        let r = i32::from(self.mb_in[pixel_idx * 4] >> 3);
        let g = i32::from(self.mb_in[pixel_idx * 4 + 1] >> 3);
        let b = i32::from(self.mb_in[pixel_idx * 4 + 2] >> 3);
        let mut best_idx = 0u8;
        let mut best_dist = i32::MAX;
        for (i, &entry) in self.vq_clut.iter().enumerate() {
            let er = i32::from(entry & 0x1F);
            let eg = i32::from((entry >> 5) & 0x1F);
            let eb = i32::from((entry >> 10) & 0x1F);
            let dr = r - er;
            let dg = g - eg;
            let db = b - eb;
            let dist = dr * dr + dg * dg + db * db;
            if dist < best_dist {
                best_dist = dist;
                best_idx = i as u8;
            }
        }
        best_idx
    }

    /// Applies an 8-bit or 16-bit write: performs proper RMW on `IPU_CTRL` and ignores sub-32-bit
    /// writes to `IPU_CMD` (ps2tek defines `IPU_CMD` as a 32-bit write register).
    fn write_subword(&mut self, offset: u32, value: u32, width_mask: u32, shift: u32, now: Cycle) {
        self.catch_up(now);
        let aligned = offset & !3;
        if aligned != reg::CTRL {
            return;
        }
        let shifted = value << shift;
        if (shifted & ctrl_bits::RST) != 0 {
            self.reset();
            return;
        }
        let lane_mask = (width_mask << shift) & ctrl_bits::WRITABLE_MASK;
        self.ctrl = (self.ctrl & !lane_mask) | (shifted & lane_mask);
    }
}

const fn rgb888_to_rgb555(r: u8, g: u8, b: u8) -> u16 {
    ((r as u16) >> 3) | (((g as u16) >> 3) << 5) | (((b as u16) >> 3) << 10)
}

impl Timed for Ipu {
    fn next_event(&self) -> Cycle {
        self.event_at
    }

    #[inline(always)]
    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        if self.event_at <= to {
            self.catch_up_steps(to);
        }
        self.at = to;
    }
}

impl Ipu {
    #[inline(never)]
    fn catch_up_steps(&mut self, to: Cycle) {
        while self.event_at <= to {
            self.at = self.event_at;
            self.step_command();
        }
    }
}

impl Device for Ipu {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let (word, cost) = self.read32(aligned, now);
        ((word >> shift) as u8, cost)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        let aligned = offset & !3;
        let shift = (offset & 2) * 8;
        let (word, cost) = self.read32(aligned, now);
        ((word >> shift) as u16, cost)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.catch_up(now);
        let val = match offset {
            reg::CMD => self.read_cmd() as u32,
            0x04 => (self.read_cmd() >> 32) as u32,
            reg::CTRL => self.read_ctrl(),
            reg::BP => self.read_bp(),
            reg::TOP => self.read_top() as u32,
            0x34 => (self.read_top() >> 32) as u32,
            _ => 0,
        };
        (val, 0)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        self.catch_up(now);
        let val = match offset {
            reg::CMD => self.read_cmd(),
            reg::CTRL => u64::from(self.read_ctrl()),
            reg::BP => u64::from(self.read_bp()),
            reg::TOP => self.read_top(),
            _ => 0,
        };
        (val, 0)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        let (lo, c0) = self.read64(offset, now);
        let (hi, c1) = self.read64(offset.wrapping_add(8), now);
        (u128::from(lo) | (u128::from(hi) << 64), c0 + c1)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.write_subword(offset, u32::from(value), 0xFF, (offset & 3) * 8, now);
        0
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.write_subword(offset, u32::from(value), 0xFFFF, (offset & 2) * 8, now);
        0
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.catch_up(now);
        match offset {
            reg::CMD => self.start_command(value),
            reg::CTRL => {
                if (value & ctrl_bits::RST) != 0 {
                    self.reset();
                } else {
                    self.ctrl = (self.ctrl & !ctrl_bits::WRITABLE_MASK)
                        | (value & ctrl_bits::WRITABLE_MASK);
                }
            }
            _ => {}
        }
        0
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.write32(offset, value as u32, now)
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.write32(offset, value as u32, now)
    }
}

/// [`Device`] view for `IoBlock::IpuFifo` (`10007000h` Out FIFO, `10007010h` In FIFO).
pub struct IpuFifoDevice<'a> {
    ipu: &'a mut Ipu,
}

impl Device for IpuFifoDevice<'_> {
    fn read8(&mut self, _offset: u32, now: Cycle) -> (u8, Cost) {
        self.ipu.catch_up(now);
        (0, 0)
    }

    fn read16(&mut self, _offset: u32, now: Cycle) -> (u16, Cost) {
        self.ipu.catch_up(now);
        (0, 0)
    }

    fn read32(&mut self, _offset: u32, now: Cycle) -> (u32, Cost) {
        self.ipu.catch_up(now);
        (0, 0)
    }

    fn read64(&mut self, _offset: u32, now: Cycle) -> (u64, Cost) {
        self.ipu.catch_up(now);
        (0, 0)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        self.ipu.catch_up(now);
        if offset == fifo_reg::OUT { (self.ipu.pop_out_qword().unwrap_or(0), 0) } else { (0, 0) }
    }

    fn write8(&mut self, _offset: u32, _value: u8, now: Cycle) -> Cost {
        self.ipu.catch_up(now);
        0
    }

    fn write16(&mut self, _offset: u32, _value: u16, now: Cycle) -> Cost {
        self.ipu.catch_up(now);
        0
    }

    fn write32(&mut self, _offset: u32, _value: u32, now: Cycle) -> Cost {
        self.ipu.catch_up(now);
        0
    }

    fn write64(&mut self, _offset: u32, _value: u64, now: Cycle) -> Cost {
        self.ipu.catch_up(now);
        0
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.ipu.catch_up(now);
        if offset == fifo_reg::IN {
            let _ = self.ipu.push_in_qword(value);
        }
        0
    }
}

/// [`DmaPeer`] handle for `IPU_FROM` (EE DMA channel 3).
pub struct IpuFromDma<'a> {
    ipu: &'a mut Ipu,
}

impl DmaPeer for IpuFromDma<'_> {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.ipu.catch_up(now);
        !self.ipu.out_fifo.is_empty()
    }

    fn transfer_qwords(&mut self, dir: Direction, data: &mut [Qword], now: Cycle) -> usize {
        self.ipu.catch_up(now);
        if dir != Direction::FromPeer {
            return 0;
        }
        let mut moved = 0usize;
        while moved < data.len() {
            let take = (data.len() - moved).min(self.ipu.out_fifo.len());
            if take == 0 {
                break;
            }
            let mut head = usize::from(self.ipu.out_fifo.head);
            for slot in &mut data[moved..moved + take] {
                *slot = u128::from(self.ipu.out_fifo.lo[head])
                    | (u128::from(self.ipu.out_fifo.hi[head]) << 64);
                head = (head + 1) & (FIFO_QWORDS - 1);
            }
            self.ipu.out_fifo.head = head as u8;
            self.ipu.out_fifo.len -= take as u8;
            moved += take;
            self.ipu.schedule_if_runnable();
            if moved >= data.len() {
                break;
            }
            // Advance IPU through the bus cycles already consumed by `moved` qwords
            // so buffered macroblock output refills `out_fifo` in the same burst.
            let drain_to = now.saturating_add((moved.saturating_sub(1) as u64) * 2);
            if self.ipu.event_at > drain_to {
                break;
            }
            self.ipu.catch_up(drain_to);
            if self.ipu.out_fifo.is_empty() {
                break;
            }
        }
        moved
    }

    fn end(&mut self, now: Cycle) {
        self.ipu.catch_up(now);
    }
}

/// [`DmaPeer`] handle for `IPU_TO` (EE DMA channel 4).
pub struct IpuToDma<'a> {
    ipu: &'a mut Ipu,
}

impl DmaPeer for IpuToDma<'_> {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.ipu.catch_up(now);
        !self.ipu.in_fifo.is_full()
    }

    fn transfer_qwords(&mut self, dir: Direction, data: &mut [Qword], now: Cycle) -> usize {
        self.ipu.catch_up(now);
        if dir != Direction::ToPeer {
            return 0;
        }
        let mut moved = 0usize;
        for &q in data.iter() {
            let lo = q as u64;
            let hi = (q >> 64) as u64;
            if usize::from(self.ipu.fp) < INTERNAL_QWORDS && self.ipu.in_fifo.is_empty() {
                let idx = usize::from(self.ipu.fp);
                self.ipu.internal_lo[idx] = lo;
                self.ipu.internal_hi[idx] = hi;
                self.ipu.fp += 1;
                moved += 1;
            } else if self.ipu.in_fifo.push_pair(lo, hi) {
                moved += 1;
            } else {
                break;
            }
        }
        if moved > 0 {
            if usize::from(self.ipu.fp) < INTERNAL_QWORDS && !self.ipu.in_fifo.is_empty() {
                self.ipu.refill_internal();
            }
            self.ipu.waiting_for_input = false;
            self.ipu.schedule_if_runnable();
        }
        moved
    }

    fn end(&mut self, now: Cycle) {
        self.ipu.catch_up(now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_types::sched::lazy_matches_stepped;

    #[test]
    fn the_saved_layout_of_the_ipu_is_pinned() {
        let mut io = StateIo::probe();
        Ipu::default().state_section(&mut io);
        let fifo_shape = format!("{}1,1,", "8,".repeat(FIFO_QWORDS * 2));
        let expected = format!(
            "IPU v2{{8,4,4,1,1,{int}{f}{f}1,1,4,1,2,2,2,2,8,4,{iq}{iq}{vq}2,2,{mb}{mb}2,2,2,1,1,1,1,1,1,1,1,1,{coeffs}}}",
            int = "8,".repeat(INTERNAL_QWORDS * 2),
            f = fifo_shape,
            iq = "1,".repeat(64),
            vq = "2,".repeat(16),
            mb = "1,".repeat(1024),
            coeffs = "2,".repeat(64),
        );
        assert_eq!(io.shape(), expected);
    }

    #[test]
    fn ipu_top_busy_flag_cmd_quirk_fdec_scd_and_bclr_match_ps2tek() {
        let mut ipu = Ipu::default();
        // Less than 32 bits available -> IPU_TOP bit 63 is set.
        assert_eq!(ipu.read64(reg::TOP, 0).0 >> 63, 1);

        // Push a quadword starting with MPEG start code 00 00 01 B3, then 12 34 56 78.
        let mut bytes = [0u8; 16];
        bytes[0..8].copy_from_slice(&[0x00, 0x00, 0x01, 0xB3, 0x12, 0x34, 0x56, 0x78]);
        let mut q = [u128::from_le_bytes(bytes)];
        assert_eq!(ipu.dma_to().transfer_qwords(Direction::ToPeer, &mut q, 0), 1);

        // IPU_TOP bit 63 clears and shows the first 32 bits; IPU_CMD quirk also exposes them.
        assert_eq!(ipu.read64(reg::TOP, 0).0, 0x0000_01B3);
        assert_eq!(ipu.read64(reg::CMD, 0).0, 0x0000_01B3);

        // FDEC with FB = 0 detects start code (SCD = bit 15) and returns 0x0000_01B3.
        ipu.write32(reg::CMD, 0x4000_0000, 0);
        let done = ipu.next_event();
        assert_eq!(ipu.read64(reg::CMD, done).0, 0x0000_01B3);
        assert_ne!(ipu.read32(reg::CTRL, done).0 & ctrl_bits::SCD, 0);

        // FDEC with FB = 32 skips 32 bits and returns 0x1234_5678 (clearing SCD).
        ipu.write32(reg::CMD, 0x4000_0020, done);
        let done2 = ipu.next_event();
        assert_eq!(ipu.read64(reg::CMD, done2).0, 0x1234_5678);
        assert_eq!(ipu.read32(reg::CTRL, done2).0 & ctrl_bits::SCD, 0);
        assert_eq!(ipu.read32(reg::BP, done2).0 & 0x7F, 32);

        // BCLR clears input FIFO and sets BP to 16.
        ipu.write32(reg::CMD, 0x0000_0010, done2);
        assert_eq!(ipu.read32(reg::BP, done2).0 & 0x7F, 16);
        assert_eq!(ipu.read64(reg::TOP, done2).0 >> 63, 1);
    }

    #[test]
    fn setiq_setvq_setth_pack_and_reset_irq_work_deterministically() {
        let mut ipu = Ipu::default();
        // SETTH: TH0 = 0x10, TH1 = 0x80.
        ipu.write32(reg::CMD, 0x9080_0010, 0);
        assert_eq!((ipu.th0, ipu.th1), (0x10, 0x80));

        // SETIQ (intra, 64 bytes = 4 quadwords).
        let mut iq_qwords = [0u128; 4];
        for (qi, slot) in iq_qwords.iter_mut().enumerate() {
            let mut b = [0u8; 16];
            for (bi, byte) in b.iter_mut().enumerate() {
                *byte = (qi * 16 + bi + 1) as u8;
            }
            *slot = u128::from_le_bytes(b);
        }
        assert_eq!(ipu.dma_to().transfer_qwords(Direction::ToPeer, &mut iq_qwords, 0), 4);
        ipu.write32(reg::CMD, 0x5000_0000, 0);
        assert!(lazy_matches_stepped(&ipu, 0, ipu.next_event() + 10));
        let t = ipu.next_event();
        ipu.catch_up(t);
        assert!(!ipu.is_busy());
        assert_eq!(ipu.iq_intra[0], 1);
        assert_eq!(ipu.iq_intra[63], 64);

        // Reset while a command is executing raises EeIrq::Ipu (ps2tek).
        ipu.write32(reg::CMD, 0x4000_0000, t); // FDEC waiting for data -> BUSY
        assert!(ipu.is_busy());
        ipu.write32(reg::CTRL, ctrl_bits::RST, t);
        assert!(!ipu.is_busy());
        assert_eq!(ipu.take_irqs().0, 1 << (EeIrq::Ipu as u32));
    }

    #[test]
    fn savestate_load_normalizes_out_of_range_indices_without_panicking() {
        let mut corrupt = Ipu {
            at: 100,
            in_fifo: QwordFifo { head: 99, len: 99, ..Default::default() },
            out_fifo: QwordFifo { head: 99, len: 99, ..Default::default() },
            bp: 250,
            fp: 50,
            active_cmd: ActiveCmd::Csc,
            progress_bytes: 5000,
            mb_out_pos: 1020,
            mb_out_len: 5000,
            mb_remaining: 1,
            event_at: 2,
            ..Default::default()
        };

        let mut save = StateIo::save();
        corrupt.state_section(&mut save);

        let mut loaded = Ipu::default();
        let mut load = StateIo::load(save.into_bytes());
        loaded.state_section(&mut load);
        assert!(load.failed().is_none());
        assert!(usize::from(loaded.in_fifo.head) < FIFO_QWORDS);
        assert!(usize::from(loaded.out_fifo.head) < FIFO_QWORDS);
        assert!(usize::from(loaded.fp) <= INTERNAL_QWORDS);
        assert!(loaded.bp < 128);
        assert!(loaded.event_at >= loaded.at);

        loaded.catch_up(110);
        let _ = loaded.pop_out_qword();
    }

    /// Streams `input` qwords through `dma_to()` and drains `expected_out` qwords from
    /// `dma_from()` while advancing the IPU through its scheduled events.
    fn run_dma_stream(
        ipu: &mut Ipu,
        input: &[Qword],
        expected_out: usize,
        now: &mut Cycle,
    ) -> Vec<Qword> {
        let mut in_pos = 0usize;
        let mut output = Vec::with_capacity(expected_out);
        for _ in 0..4096 {
            if in_pos < input.len() && ipu.dma_to().dreq(*now) {
                let mut chunk = [0u128; FIFO_QWORDS];
                let n = (input.len() - in_pos).min(FIFO_QWORDS);
                chunk[..n].copy_from_slice(&input[in_pos..in_pos + n]);
                in_pos += ipu.dma_to().transfer_qwords(Direction::ToPeer, &mut chunk[..n], *now);
            }
            if ipu.dma_from().dreq(*now) {
                let mut chunk = [0u128; FIFO_QWORDS];
                let moved = ipu.dma_from().transfer_qwords(Direction::FromPeer, &mut chunk, *now);
                output.extend_from_slice(&chunk[..moved]);
            }
            if !ipu.is_busy() && output.len() >= expected_out {
                break;
            }
            let next = ipu.next_event();
            if next == NEVER {
                break;
            }
            *now = next;
            ipu.catch_up(*now);
        }
        output
    }

    fn bytes_to_qwords(bytes: &[u8]) -> Vec<Qword> {
        bytes.as_chunks::<16>().0.iter().map(|c| u128::from_le_bytes(*c)).collect()
    }

    fn qwords_to_bytes(qwords: &[Qword]) -> Vec<u8> {
        qwords.iter().flat_map(|q| q.to_le_bytes()).collect()
    }

    #[test]
    fn setvq_and_pack_indx4_and_rgb16_work_end_to_end_via_dma() {
        let mut ipu = Ipu::default();
        let mut now = 0;

        // 06h SETVQ: load 16 RGB555 CLUT entries (0=black, 1=red, 2=green, 3=blue, 4..=white).
        let mut clut = [0x7FFFu16; 16];
        clut[0] = 0x0000;
        clut[1] = 0x001F;
        clut[2] = 0x03E0;
        clut[3] = 0x7C00;
        let clut_bytes: Vec<u8> = clut.iter().flat_map(|c| c.to_le_bytes()).collect();
        let clut_qwords = bytes_to_qwords(&clut_bytes);
        ipu.write32(reg::CMD, 0x6000_0000, now);
        let _ = run_dma_stream(&mut ipu, &clut_qwords, 0, &mut now);
        assert!(!ipu.is_busy());
        assert_eq!(ipu.vq_clut, clut);

        // 09h SETTH: TH0 = 0x40, TH1 = 0xC0.
        ipu.write32(reg::CMD, 0x90C0_0040, now);

        // Build one 16x16 RGB32 macroblock (1,024 bytes): even pixels red (a=0x20), odd blue (a=0x80).
        let mut mb = [0u8; 1024];
        for idx in 0..256usize {
            let px = if idx.is_multiple_of(2) { [255, 0, 0, 0x20] } else { [0, 0, 255, 0x80] };
            mb[idx * 4..idx * 4 + 4].copy_from_slice(&px);
        }
        let mb_qwords = bytes_to_qwords(&mb);

        // 08h PACK (OFM = 0 -> INDX4, MBC = 1): 128 output bytes = 8 quadwords.
        ipu.write32(reg::CMD, 0x8000_0001, now);
        let indx4_q = run_dma_stream(&mut ipu, &mb_qwords, 8, &mut now);
        assert!(!ipu.is_busy());
        let indx4 = qwords_to_bytes(&indx4_q);
        assert_eq!(indx4.len(), 128);
        assert!(indx4.iter().all(|&b| b == 0x31));

        // 08h PACK (OFM = 1 -> RGB16, MBC = 1): 512 output bytes = 32 quadwords.
        ipu.write32(reg::CMD, 0x8800_0001, now);
        let rgb16_q = run_dma_stream(&mut ipu, &mb_qwords, 32, &mut now);
        assert!(!ipu.is_busy());
        let rgb16 = qwords_to_bytes(&rgb16_q);
        assert_eq!(rgb16.len(), 512);
        // Even pixel: red (0x001F), alpha 0x20 < TH0 (0x40) -> bit 15 = 0.
        assert_eq!(u16::from_le_bytes([rgb16[0], rgb16[1]]), 0x001F);
        // Odd pixel: blue (0x7C00), alpha 0x80 >= TH0 (0x40) -> bit 15 = 1.
        assert_eq!(u16::from_le_bytes([rgb16[2], rgb16[3]]), 0xFC00);
    }

    #[test]
    fn csc_converts_ycbcr420_to_rgb32_and_rgb16_with_alpha_thresholds() {
        let mut ipu = Ipu::default();
        let mut now = 0;

        // TH0 = 0x20 (32), TH1 = 0xC0 (192).
        ipu.write32(reg::CMD, 0x90C0_0020, now);

        // Build one 384-byte YCbCr 4:2:0 macroblock with neutral chroma (Cb=128, Cr=128):
        // pixel 0: Y=16 (black, lum=0 < TH0), pixel 1: Y=128 (mid gray, TH0 <= lum < TH1),
        // pixel 2..256: Y=235 (white, lum=255 >= TH1).
        let mut ycbcr = [128u8; 384];
        ycbcr[0..256].fill(235);
        ycbcr[0] = 16;
        ycbcr[1] = 128;
        let in_qwords = bytes_to_qwords(&ycbcr);

        // 07h CSC (OFM = 0 -> RGB32, MBC = 1): 1,024 output bytes = 64 quadwords.
        ipu.write32(reg::CMD, 0x7000_0001, now);
        let rgb32_q = run_dma_stream(&mut ipu, &in_qwords, 64, &mut now);
        assert!(!ipu.is_busy());
        let rgb32 = qwords_to_bytes(&rgb32_q);
        assert_eq!(rgb32.len(), 1024);
        assert_eq!(&rgb32[0..4], &[0, 0, 0, 0x00]);
        assert_eq!(rgb32[7], 0x40);
        assert_eq!(&rgb32[8..12], &[255, 255, 255, 0x80]);

        // 07h CSC (OFM = 1 -> RGB16, MBC = 1): 512 output bytes = 32 quadwords.
        ipu.write32(reg::CMD, 0x7800_0001, now);
        let rgb16_q = run_dma_stream(&mut ipu, &in_qwords, 32, &mut now);
        assert!(!ipu.is_busy());
        let rgb16 = qwords_to_bytes(&rgb16_q);
        assert_eq!(rgb16.len(), 512);
        assert_eq!(u16::from_le_bytes([rgb16[0], rgb16[1]]), 0x0000);
        assert_eq!(u16::from_le_bytes([rgb16[4], rgb16[5]]), 0xFFFF);
    }

    #[test]
    fn mutated_savestate_round_trips_and_rejects_truncated_bytes() {
        let mut original = Ipu {
            at: 40_000,
            cmd_result: 0x0000_01B3,
            ctrl: (0x03D2_0000 & ctrl_bits::WRITABLE_MASK) | ctrl_bits::SCD,
            bp: 24,
            fp: 2,
            internal_lo: [0x0123_4567_89AB_CDEF, 0x1111_2222_3333_4444],
            internal_hi: [0xFEDC_BA98_7654_3210, 0x5555_6666_7777_8888],
            in_fifo: QwordFifo { head: 3, len: 5, ..Default::default() },
            out_fifo: QwordFifo { head: 6, len: 4, ..Default::default() },
            has_run_cmd: true,
            active_cmd: ActiveCmd::Csc,
            active_opt: 0x0800_0003,
            skip_bits_left: 17,
            progress_bytes: 128,
            mb_remaining: 3,
            mb_out_pos: 160,
            mb_out_len: 512,
            event_at: 40_500,
            irq_lines: 1 << (EeIrq::Ipu as u32),
            th0: 0x0025,
            th1: 0x0140,
            ..Default::default()
        };
        for i in 0..FIFO_QWORDS {
            original.in_fifo.lo[i] = 0xAAAA_0000_0000_0000 | (i as u64 * 0x101);
            original.in_fifo.hi[i] = 0xBBBB_0000_0000_0000 | (i as u64 * 0x202);
            original.out_fifo.lo[i] = 0xCCCC_0000_0000_0000 | (i as u64 * 0x303);
            original.out_fifo.hi[i] = 0xDDDD_0000_0000_0000 | (i as u64 * 0x404);
        }
        for (i, b) in original.iq_intra.iter_mut().enumerate() {
            *b = (i as u8).wrapping_add(1);
        }
        for (i, b) in original.iq_non_intra.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3).wrapping_add(5);
        }
        for (i, v) in original.vq_clut.iter_mut().enumerate() {
            *v = ((i as u16) << 10) | ((i as u16) << 5) | (i as u16);
        }
        for (i, b) in original.mb_in.iter_mut().enumerate() {
            *b = ((i * 7) ^ 0x55) as u8;
        }
        for (i, b) in original.mb_out.iter_mut().enumerate() {
            *b = ((i * 11) ^ 0xAA) as u8;
        }

        let now = original.at;
        let orig_top = original.read64(reg::TOP, now).0;
        let orig_bp = original.read32(reg::BP, now).0;
        let orig_ctrl = original.read32(reg::CTRL, now).0;
        let orig_to_dreq = original.dma_to().dreq(now);
        let orig_from_dreq = original.dma_from().dreq(now);

        let mut save = StateIo::save();
        original.state_section(&mut save);
        assert_eq!(save.failed(), None);
        let bytes = save.into_bytes();

        // Load into a differently mutated Ipu instance and assert exact equality.
        let mut loaded = Ipu {
            at: 9_999,
            cmd_result: 0xDEAD_BEEF,
            ctrl: ctrl_bits::ECD,
            bp: 64,
            fp: 1,
            internal_lo: [0x9999; INTERNAL_QWORDS],
            internal_hi: [0x8888; INTERNAL_QWORDS],
            in_fifo: QwordFifo { lo: [1; FIFO_QWORDS], hi: [2; FIFO_QWORDS], head: 1, len: 2 },
            out_fifo: QwordFifo { lo: [3; FIFO_QWORDS], hi: [4; FIFO_QWORDS], head: 2, len: 1 },
            has_run_cmd: false,
            active_cmd: ActiveCmd::Pack,
            active_opt: 0x0000_0001,
            skip_bits_left: 5,
            progress_bytes: 64,
            mb_remaining: 1,
            mb_out_pos: 32,
            mb_out_len: 128,
            event_at: 10_200,
            irq_lines: 0,
            iq_intra: [0xFF; 64],
            iq_non_intra: [0xEE; 64],
            vq_clut: [0x7FFF; 16],
            th0: 0x00FF,
            th1: 0x00AA,
            mb_in: [0x11; 1024],
            mb_out: [0x22; 1024],
            ..Ipu::default()
        };
        let mut load = StateIo::load(bytes.clone());
        loaded.state_section(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded, original);
        let loaded_at = loaded.at;
        assert_eq!(loaded.read64(reg::TOP, loaded_at).0, orig_top);
        assert_eq!(loaded.read32(reg::BP, loaded_at).0, orig_bp);
        assert_eq!(loaded.read32(reg::CTRL, loaded_at).0, orig_ctrl);
        assert_eq!(loaded.dma_to().dreq(loaded_at), orig_to_dreq);
        assert_eq!(loaded.dma_from().dreq(loaded_at), orig_from_dreq);

        // Truncated streams fail cleanly without panicking on subsequent operations.
        for cut in [0usize, 8, bytes.len() / 2, bytes.len() - 1] {
            let mut target = Ipu::default();
            let mut trunc_load = StateIo::load(bytes[..cut].to_vec());
            target.state_section(&mut trunc_load);
            assert!(trunc_load.failed().is_some(), "expected error for truncated length {cut}");
            let t = target.at;
            let _ = target.read64(reg::TOP, t);
            target.catch_up(t + 32);
            let _ = target.pop_out_qword();
            let mut q = [0u128; 2];
            let _ = target.dma_from().transfer_qwords(Direction::FromPeer, &mut q, t + 32);
        }
    }

    struct BitWriter {
        bytes: Vec<u8>,
        cur: u8,
        used: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { bytes: Vec::new(), cur: 0, used: 0 }
        }

        fn push_bits(&mut self, value: u32, count: u8) {
            for i in (0..count).rev() {
                let bit = ((value >> i) & 1) as u8;
                self.cur = (self.cur << 1) | bit;
                self.used += 1;
                if self.used == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.used = 0;
                }
            }
        }

        fn push_dc_diff(&mut self, is_chroma: bool, diff: i32) {
            let size = if diff == 0 {
                0usize
            } else {
                (32 - diff.unsigned_abs().leading_zeros()) as usize
            };
            let table = if is_chroma { VLC_DC_SIZE_CHROMA } else { VLC_DC_SIZE_LUMA };
            let entry = table.iter().find(|e| e.val as usize == size).expect("valid DC size");
            self.push_bits(u32::from(entry.code), entry.len);
            if size > 0 {
                let bits =
                    if diff > 0 { diff as u32 } else { (diff + ((1i32 << size) - 1)) as u32 };
                self.push_bits(bits, size as u8);
            }
        }

        fn into_qwords(mut self) -> Vec<Qword> {
            if self.used > 0 {
                self.bytes.push(self.cur << (8 - self.used));
                self.cur = 0;
                self.used = 0;
            }
            while !self.bytes.len().is_multiple_of(16) {
                self.bytes.push(0);
            }
            bytes_to_qwords(&self.bytes)
        }
    }

    fn run_vdec(ipu: &mut Ipu, tbl: u32, fb: u32, now: &mut Cycle) -> u32 {
        let cmd = 0x3000_0000 | ((tbl & 3) << 26) | (fb & 0x3F);
        ipu.write32(reg::CMD, cmd, *now);
        let _ = run_dma_stream(ipu, &[], 0, now);
        ipu.read64(reg::CMD, *now).0 as u32
    }

    #[test]
    fn ipu_top_sets_busy_bit_while_command_is_executing_and_clears_when_idle() {
        let mut ipu = Ipu::default();
        let mut bytes = [0u8; 16];
        bytes[0..8].copy_from_slice(&[0x00, 0x00, 0x01, 0xB3, 0xAA, 0xBB, 0xCC, 0xDD]);
        let mut q = [u128::from_le_bytes(bytes)];
        assert_eq!(ipu.dma_to().transfer_qwords(Direction::ToPeer, &mut q, 0), 1);

        // Idle with >= 32 bits available: BUSY (bit 63) is clear.
        assert_eq!(ipu.read64(reg::TOP, 0).0, 0x0000_01B3);

        // Issue FDEC (FB=32): before scheduled completion, BUSY (bit 63) is set in IPU_TOP.
        ipu.write32(reg::CMD, 0x4000_0020, 0);
        assert!(ipu.is_busy());
        assert_eq!(ipu.read64(reg::TOP, 0).0 >> 63, 1);

        // Once FDEC completes and >= 32 bits remain, BUSY clears and TOP shows next 32 bits.
        let done = ipu.next_event();
        assert_eq!(ipu.read64(reg::TOP, done).0, 0xAABB_CCDD);
    }

    #[test]
    fn vdec_decodes_all_four_tables_advances_bp_and_encodes_len_and_signed_value() {
        let mut bw = BitWriter::new();
        // 3 garbage bits to skip via FB=3.
        bw.push_bits(0b101, 3);
        // TBL=0 MBAI: 1 (`1`), 33 (`00000011000`), stuffing 34 (`00000001111`), escape 35 (`00000001000`).
        bw.push_bits(0b1, 1);
        bw.push_bits(0b00000011000, 11);
        bw.push_bits(0b00000001111, 11);
        bw.push_bits(0b00000001000, 11);
        // TBL=1 MBType: I quant+intra (`01`), P quant+fwd+pattern (`00010`), B fwd+bwd+pattern (`11`), D (`1`).
        bw.push_bits(0b01, 2);
        bw.push_bits(0b00010, 5);
        bw.push_bits(0b11, 2);
        bw.push_bits(0b1, 1);
        // TBL=2 MotionCode: 0 (`1`), +1 (`010`), -1 (`011`), -12 (`00000100001`, 11 bits),
        // +16 (`00000011000`, 11 bits), -16 (`00000011001`, 11 bits).
        bw.push_bits(0b1, 1);
        bw.push_bits(0b010, 3);
        bw.push_bits(0b011, 3);
        bw.push_bits(0b00000100001, 11);
        bw.push_bits(0b00000011000, 11);
        bw.push_bits(0b00000011001, 11);
        // TBL=3 DMVector: 0 (`0`), +1 (`10`), -1 (`11`).
        bw.push_bits(0b0, 1);
        bw.push_bits(0b10, 2);
        bw.push_bits(0b11, 2);
        // Invalid MBAI pattern (11 zero bits) to trigger ECD.
        bw.push_bits(0, 11);

        let qwords = bw.into_qwords();
        let mut ipu = Ipu::default();
        let mut now = 0;
        let mut q0 = [qwords[0]];
        assert_eq!(ipu.dma_to().transfer_qwords(Direction::ToPeer, &mut q0, now), 1);

        // TBL=0 MBAI with FB=3.
        assert_eq!(run_vdec(&mut ipu, 0, 3, &mut now), (1 << 16) | 1);
        assert_eq!(ipu.read32(reg::BP, now).0 & 0x7F, 4);
        assert_eq!(run_vdec(&mut ipu, 0, 0, &mut now), (11 << 16) | 33);
        assert_eq!(run_vdec(&mut ipu, 0, 0, &mut now), (11 << 16) | 34);
        assert_eq!(run_vdec(&mut ipu, 0, 0, &mut now), (11 << 16) | 35);

        // TBL=1 MBType across PCT=1, 2, 3, 4.
        ipu.write32(reg::CTRL, 1 << 24, now);
        assert_eq!(run_vdec(&mut ipu, 1, 0, &mut now), (2 << 16) | 0x11);
        ipu.write32(reg::CTRL, 2 << 24, now);
        assert_eq!(run_vdec(&mut ipu, 1, 0, &mut now), (5 << 16) | 0x1A);
        ipu.write32(reg::CTRL, 3 << 24, now);
        assert_eq!(run_vdec(&mut ipu, 1, 0, &mut now), (2 << 16) | 0x0E);
        ipu.write32(reg::CTRL, 4 << 24, now);
        assert_eq!(run_vdec(&mut ipu, 1, 0, &mut now), (1 << 16) | 0x01);

        // TBL=2 MotionCode (including 0 -> 0x0001_0000 and 11-bit +-11..=+-16).
        assert_eq!(run_vdec(&mut ipu, 2, 0, &mut now), 1 << 16);
        assert_eq!(run_vdec(&mut ipu, 2, 0, &mut now), (3 << 16) | 0x0001);
        assert_eq!(run_vdec(&mut ipu, 2, 0, &mut now), (3 << 16) | (-1i16 as u16 as u32));
        assert_eq!(run_vdec(&mut ipu, 2, 0, &mut now), (11 << 16) | (-12i16 as u16 as u32));
        assert_eq!(run_vdec(&mut ipu, 2, 0, &mut now), (11 << 16) | 16);
        assert_eq!(run_vdec(&mut ipu, 2, 0, &mut now), (11 << 16) | (-16i16 as u16 as u32));

        // TBL=3 DMVector.
        assert_eq!(run_vdec(&mut ipu, 3, 0, &mut now), 1 << 16);
        assert_eq!(run_vdec(&mut ipu, 3, 0, &mut now), (2 << 16) | 0x0001);
        assert_eq!(run_vdec(&mut ipu, 3, 0, &mut now), (2 << 16) | (-1i16 as u16 as u32));
        assert_eq!(ipu.read32(reg::CTRL, now).0 & ctrl_bits::ECD, 0);

        // Invalid MBAI triggers ECD.
        let _ = run_vdec(&mut ipu, 0, 0, &mut now);
        assert_ne!(ipu.read32(reg::CTRL, now).0 & ctrl_bits::ECD, 0);

        // Invalid PCT=0 on TBL=1 triggers ECD.
        ipu.write32(reg::CTRL, 0, now);
        let _ = run_vdec(&mut ipu, 1, 0, &mut now);
        assert_ne!(ipu.read32(reg::CTRL, now).0 & ctrl_bits::ECD, 0);
    }

    #[test]
    fn bdec_intra_handles_dcr_idp_ivf_qst_as_dt_escape_and_mpeg1() {
        let decode_i16_mb =
            |ipu: &mut Ipu, cmd: u32, qwords: &[Qword], now: &mut Cycle| -> [i16; 384] {
                ipu.write32(reg::CMD, cmd, *now);
                let out_q = run_dma_stream(ipu, qwords, 48, now);
                assert!(!ipu.is_busy());
                assert_eq!(ipu.read32(reg::CTRL, *now).0 & ctrl_bits::ECD, 0);
                assert_eq!(out_q.len(), 48);
                let bytes = qwords_to_bytes(&out_q);
                let mut samples = [0i16; 384];
                for (dst, &chunk) in samples.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *dst = i16::from_le_bytes(chunk);
                }
                samples
            };

        // 1) Intra MB0 (DCR=1, IDP=0, IVF=0): Y0..Y3=+20, Cb=-10, Cr=+15, EOB (`10`) each.
        //    Intra MB1 (DCR=0): Y0..Y3=+10 (accumulates to 128+20+10=158), Cb=0 (stays 118), Cr=0 (stays 143).
        let mut bw = BitWriter::new();
        for &(is_c, diff) in
            &[(false, 20), (false, 0), (false, 0), (false, 0), (true, -10), (true, 15)]
        {
            bw.push_dc_diff(is_c, diff);
            bw.push_bits(0b10, 2); // B.14 EOB
        }
        for &(is_c, diff) in
            &[(false, 10), (false, 0), (false, 0), (false, 0), (true, 0), (true, 0)]
        {
            bw.push_dc_diff(is_c, diff);
            bw.push_bits(0b10, 2); // B.14 EOB
        }
        let qwords = bw.into_qwords();
        let mut ipu = Ipu::default();
        let mut now = 0;
        // MBI=1 (bit 27), DCR=1 (bit 26), QSC=4 (bits 16..=20).
        let mb0 = decode_i16_mb(&mut ipu, 0x2C04_0000, &qwords, &mut now);
        assert!(mb0[..256].iter().all(|&s| s == 148));
        assert!(mb0[256..320].iter().all(|&s| s == 118));
        assert!(mb0[320..384].iter().all(|&s| s == 143));
        assert_eq!((ipu.read32(reg::CTRL, now).0 >> 8) & 0x3F, 0x3F);

        // Second MB without DCR resets nothing; DC predictor carries over.
        let mb1 = decode_i16_mb(&mut ipu, 0x2804_0000, &[], &mut now);
        assert!(mb1[..256].iter().all(|&s| s == 158));
        assert!(mb1[256..320].iter().all(|&s| s == 118));
        assert!(mb1[320..384].iter().all(|&s| s == 143));

        // 2) IVF=1 (Table B.15), QST=1 (nonlinear), AS=1 (alternate scan), IDP=2 (10-bit DC),
        //    DT=1 (field DCT): Y0=200 (even rows), Y1=200 (even rows), Y2=50 (odd rows), Y3=50 (odd rows),
        //    plus MPEG-2 escape AC token on Y0 (`000001`, run=0, level=+2).
        let mut bw2 = BitWriter::new();
        // IDP=2 resets dc_pred to 512 (which * dc_mult(2) = 1024 -> 128).
        // Y0: dc=800 (+288 diff -> 800*2=1600 -> 200), then escape (run=0, level=+2), then B.15 EOB (`0110`).
        bw2.push_dc_diff(false, 288);
        bw2.push_bits(0b000001, 6);
        bw2.push_bits(0, 6);
        bw2.push_bits(2, 12);
        bw2.push_bits(0b0110, 4);
        // Y1: diff=0 (stays 800 -> 200), B.15 EOB.
        bw2.push_dc_diff(false, 0);
        bw2.push_bits(0b0110, 4);
        // Y2: dc=200 (-600 diff -> 200*2=400 -> 50), B.15 EOB.
        bw2.push_dc_diff(false, -600);
        bw2.push_bits(0b0110, 4);
        // Y3: diff=0 (stays 200 -> 50), B.15 EOB.
        bw2.push_dc_diff(false, 0);
        bw2.push_bits(0b0110, 4);
        // Cb, Cr: diff=0, B.15 EOB.
        bw2.push_dc_diff(true, 0);
        bw2.push_bits(0b0110, 4);
        bw2.push_dc_diff(true, 0);
        bw2.push_bits(0b0110, 4);

        let mut ipu2 = Ipu::default();
        let mut now2 = 0;
        // IDP=2 (bits 16..=17), AS=1 (bit 20), IVF=1 (bit 21), QST=1 (bit 22).
        ipu2.write32(reg::CTRL, (2 << 16) | (1 << 20) | (1 << 21) | (1 << 22), now2);
        // MBI=1, DCR=1, DT=1 (bit 25), QSC=10 (nonlinear -> 12).
        let field_mb = decode_i16_mb(&mut ipu2, 0x2E0A_0000, &bw2.into_qwords(), &mut now2);
        // DT=1 puts Y1 (200) on even rows cols 8..16 and Y3 (50) on odd rows cols 8..16.
        for r in 0..8usize {
            assert_eq!(field_mb[(r * 2) * 16 + 8], 200);
            assert_eq!(field_mb[(r * 2 + 1) * 16 + 8], 50);
        }
        // Y0 had AC energy on scan[1] = raster 8 (vertical frequency under AS=1), so top vs bottom differ.
        assert!(field_mb[0] > field_mb[14 * 16]);

        // 3) MPEG-1 (`MP1=1`): uses Table B.14, linear QSC, 8-bit/16-bit escape (`0x00`/`0x80`),
        //    and oddification without MPEG-2 mismatch control.
        let mut bw3 = BitWriter::new();
        // Y0: DC=128 (diff=0), MPEG-1 16-bit positive escape (000001, run=0, 0x00, 0x02 => level=+2), B.14 EOB.
        bw3.push_dc_diff(false, 0);
        bw3.push_bits(0b000001, 6);
        bw3.push_bits(0, 6);
        bw3.push_bits(0x00, 8);
        bw3.push_bits(0x02, 8);
        bw3.push_bits(0b10, 2);
        for &is_c in &[false, false, false, true, true] {
            bw3.push_dc_diff(is_c, 0);
            bw3.push_bits(0b10, 2);
        }
        let mut ipu3 = Ipu::default();
        let mut now3 = 0;
        ipu3.write32(reg::CTRL, 1 << 23, now3); // MP1=1
        let mp1_mb = decode_i16_mb(&mut ipu3, 0x2C08_0000, &bw3.into_qwords(), &mut now3);
        // Horizontal AC coefficient at scan[1]=raster 1 makes left brighter than right in Y0.
        assert!(mp1_mb[0] > mp1_mb[7]);
        assert!(mp1_mb[256..320].iter().all(|&s| s == 128));
    }

    #[test]
    fn bdec_non_intra_decodes_cbp_first_coeff_1s_signed_residuals_and_resets_dc() {
        let mut bw = BitWriter::new();
        // CBP = 33 (`0b100001`, Y0 and Cr only): VLC `0010100` (7 bits).
        bw.push_bits(0b0010100, 7);
        // Y0 (first non-intra coeff): `11` -> (run=0, level=-1), then EOB `10`.
        bw.push_bits(0b11, 2);
        bw.push_bits(0b10, 2);
        // Cr (first non-intra coeff): `10` -> (run=0, level=+1), then EOB `10`.
        bw.push_bits(0b10, 2);
        bw.push_bits(0b10, 2);

        let mut ipu = Ipu { dc_pred: [200, 210, 220], ..Default::default() };
        let mut now = 0;
        // MBI=0, DCR=0, DT=0, QSC=8 (linear -> q_scale=16).
        ipu.write32(reg::CMD, 0x2008_0000, now);
        let out_q = run_dma_stream(&mut ipu, &bw.into_qwords(), 48, &mut now);
        assert!(!ipu.is_busy());
        assert_eq!(ipu.read32(reg::CTRL, now).0 & ctrl_bits::ECD, 0);
        assert_eq!((ipu.read32(reg::CTRL, now).0 >> 8) & 0x3F, 33);
        assert_eq!(ipu.dc_pred, [128; 3]);

        let bytes = qwords_to_bytes(&out_q);
        let mut samples = [0i16; 384];
        for (dst, &chunk) in samples.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *dst = i16::from_le_bytes(chunk);
        }
        // Y0 DC = ((2*-1 - 1) * 16 * 16) / 32 = -24 -> IDCT = -3 across 8x8 Y0.
        for r in 0..8usize {
            for c in 0..8usize {
                assert_eq!(samples[r * 16 + c], -3);
                // Uncoded Y1, Y2, Y3 are all 0.
                assert_eq!(samples[r * 16 + 8 + c], 0);
                assert_eq!(samples[(8 + r) * 16 + c], 0);
                assert_eq!(samples[(8 + r) * 16 + 8 + c], 0);
                // Uncoded Cb is 0; coded Cr DC = +24 -> IDCT = +3.
                assert_eq!(samples[256 + r * 8 + c], 0);
                assert_eq!(samples[320 + r * 8 + c], 3);
            }
        }
    }

    #[test]
    fn idec_decodes_intra_slice_with_quant_dtd_ofm_sgn_and_stops_at_start_code() {
        let build_slice = || -> Vec<Qword> {
            let mut bw = BitWriter::new();
            // MB 0: MBAI=1 (`1`), MBTYPE_I quant+intra (`01`), DT=0 (`0`), QSC=6 (`00110`).
            // Neutral white: Y=235 (+107), Cb=128 (0), Cr=128 (0).
            bw.push_bits(0b1, 1);
            bw.push_bits(0b01, 2);
            bw.push_bits(0, 1);
            bw.push_bits(6, 5);
            for &(is_c, diff) in
                &[(false, 107), (false, 0), (false, 0), (false, 0), (true, 0), (true, 0)]
            {
                bw.push_dc_diff(is_c, diff);
                bw.push_bits(0b10, 2);
            }
            // MB 1: MBAI=1 (`1`), MBTYPE_I intra (`1`), DT=1 (`1`).
            // Neutral black: Y=16 (-219 from 235), Cb=128 (0), Cr=128 (0).
            bw.push_bits(0b1, 1);
            bw.push_bits(0b1, 1);
            bw.push_bits(1, 1);
            for &(is_c, diff) in
                &[(false, -219), (false, 0), (false, 0), (false, 0), (true, 0), (true, 0)]
            {
                bw.push_dc_diff(is_c, diff);
                bw.push_bits(0b10, 2);
            }
            // Next slice start code (00 00 01 02): 23 zero bits + 1 + 0x02.
            bw.push_bits(0x0000_0102, 32);
            bw.into_qwords()
        };

        // 1) RGB32 (`OFM=0`), `SGN=0`, `DTD=1` (bit 24), initial `QSC=2`.
        let mut ipu = Ipu::default();
        let mut now = 0;
        ipu.write32(reg::CMD, 0x1102_0000, now);
        let out_q = run_dma_stream(&mut ipu, &build_slice(), 128, &mut now);
        assert!(!ipu.is_busy());
        assert_eq!(ipu.read32(reg::CTRL, now).0 & ctrl_bits::ECD, 0);
        assert_ne!(ipu.read32(reg::CTRL, now).0 & ctrl_bits::SCD, 0);
        assert_eq!(ipu.bdec_qsc, 6);
        assert!(ipu.bdec_dt);
        // Start code was not consumed.
        assert_eq!(ipu.read64(reg::TOP, now).0, 0x0000_0102);

        let rgb32 = qwords_to_bytes(&out_q);
        assert_eq!(rgb32.len(), 2048);
        assert_eq!(&rgb32[0..4], &[255, 255, 255, 0x80]);
        assert_eq!(&rgb32[1024..1028], &[0, 0, 0, 0x80]);

        // 2) RGB16 (`OFM=1`, bit 27) + `SGN=1` (bit 25) + `DTD=1` (bit 24).
        let mut ipu2 = Ipu::default();
        let mut now2 = 0;
        ipu2.write32(reg::CMD, 0x1B02_0000, now2);
        let out16_q = run_dma_stream(&mut ipu2, &build_slice(), 64, &mut now2);
        assert!(!ipu2.is_busy());
        assert_ne!(ipu2.read32(reg::CTRL, now2).0 & ctrl_bits::SCD, 0);
        let rgb16 = qwords_to_bytes(&out16_q);
        assert_eq!(rgb16.len(), 1024);
        // MB0 (255 -> wrapping_sub(128) = 127 -> 5-bit 15 each -> 0x3DEF | alpha 0x8000 = 0xBDEF).
        assert_eq!(u16::from_le_bytes([rgb16[0], rgb16[1]]), 0xBDEF);
        // MB1 (0 -> wrapping_sub(128) = 128 -> 5-bit 16 each -> 0x4210 | alpha 0x8000 = 0xC210).
        assert_eq!(u16::from_le_bytes([rgb16[512], rgb16[513]]), 0xC210);
    }

    #[test]
    fn v1_savestate_loads_cleanly_into_v2_with_defaulted_mpeg_state() {
        let mut src = Ipu {
            at: 12_345,
            cmd_result: 0x1234_5678,
            ctrl: (0x0130_0000 & ctrl_bits::WRITABLE_MASK) | ctrl_bits::SCD,
            bp: 19,
            fp: 1,
            internal_lo: [0xAABB_CCDD_EEFF_0011, 0],
            internal_hi: [0x1122_3344_5566_7788, 0],
            has_run_cmd: true,
            active_cmd: ActiveCmd::Fdec,
            active_opt: 0x0000_0008,
            skip_bits_left: 8,
            event_at: 12_400,
            th0: 0x15,
            th1: 0x90,
            ..Default::default()
        };
        src.iq_intra[0] = 42;
        src.vq_clut[3] = 0x7C00;

        let mut save = StateIo::save();
        save.section(SECTION, 1, |io, _v| {
            io.io(&mut src.at);
            io.io(&mut src.cmd_result);
            io.io(&mut src.ctrl);
            io.io(&mut src.bp);
            io.io(&mut src.fp);
            io.io(&mut src.internal_lo);
            io.io(&mut src.internal_hi);
            io.io(&mut src.in_fifo);
            io.io(&mut src.out_fifo);
            io.io(&mut src.has_run_cmd);
            io.io(&mut src.active_cmd);
            io.io(&mut src.active_opt);
            io.io(&mut src.skip_bits_left);
            io.io(&mut src.progress_bytes);
            io.io(&mut src.mb_remaining);
            io.io(&mut src.mb_out_pos);
            io.io(&mut src.mb_out_len);
            io.io(&mut src.event_at);
            io.io(&mut src.irq_lines);
            io.io(&mut src.iq_intra);
            io.io(&mut src.iq_non_intra);
            io.io(&mut src.vq_clut);
            io.io(&mut src.th0);
            io.io(&mut src.th1);
            io.io(&mut src.mb_in);
            io.io(&mut src.mb_out);
        });
        assert_eq!(save.failed(), None);

        let mut dst = Ipu {
            dc_pred: [999, -50, 42],
            bdec_phase: 4,
            bdec_cbp: 0x2A,
            bdec_block_idx: 3,
            bdec_coeff_idx: 17,
            bdec_qsc: 12,
            bdec_dt: true,
            bdec_mbi: true,
            idec_has_quant: true,
            waiting_for_input: true,
            bdec_coeffs: [7; 64],
            ..Default::default()
        };
        let mut load = StateIo::load(save.into_bytes());
        dst.state_section(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(dst.at, 12_345);
        assert_eq!(dst.cmd_result, 0x1234_5678);
        assert_eq!(dst.bp, 19);
        assert_eq!(dst.fp, 1);
        assert_eq!(dst.iq_intra[0], 42);
        assert_eq!(dst.vq_clut[3], 0x7C00);
        assert_eq!((dst.th0, dst.th1), (0x15, 0x90));
        // All v2 MPEG fields are reset to clean defaults.
        assert_eq!(dst.dc_pred, [128; 3]);
        assert_eq!(dst.bdec_phase, 0);
        assert_eq!(dst.bdec_cbp, 0);
        assert_eq!(dst.bdec_block_idx, 0);
        assert_eq!(dst.bdec_coeff_idx, 0);
        assert_eq!(dst.bdec_qsc, 0);
        assert!(!dst.bdec_dt);
        assert!(!dst.bdec_mbi);
        assert!(!dst.idec_has_quant);
        assert!(!dst.waiting_for_input);
        assert_eq!(dst.bdec_coeffs, [0; 64]);
    }

    #[test]
    fn ipu_top_exposes_left_aligned_partial_bits_when_fewer_than_32_remain() {
        let mut ipu = Ipu::default();
        // Push one quadword whose last 2 bytes are 0xAB, 0xCD (bits 112..128).
        let mut bytes = [0u8; 16];
        bytes[14] = 0xAB;
        bytes[15] = 0xCD;
        let mut q = [u128::from_le_bytes(bytes)];
        assert_eq!(ipu.dma_to().transfer_qwords(Direction::ToPeer, &mut q, 0), 1);

        // Advance to bp = 112 (16 bits left: 0xABCD).
        assert!(ipu.advance_bits(112));
        assert_eq!(ipu.available_bits(), 16);
        assert_eq!(ipu.read64(reg::TOP, 0).0, (1u64 << 63) | 0xABCD_0000);

        // Advance 9 more bits -> bp = 121 (7 bits left: low 7 bits of 0xCD = 0b100_1101 -> 0x9A00_0000).
        assert!(ipu.advance_bits(9));
        assert_eq!(ipu.available_bits(), 7);
        assert_eq!(ipu.read64(reg::TOP, 0).0, (1u64 << 63) | 0x9A00_0000);

        // Advance remaining 7 bits -> 0 bits left: BUSY set and data bits zero.
        assert!(ipu.advance_bits(7));
        assert_eq!(ipu.available_bits(), 0);
        assert_eq!(ipu.read64(reg::TOP, 0).0, 1u64 << 63);
    }

    #[test]
    fn peek_bits_left_aligned_matches_byte_reference_all_positions() {
        let ref_peek = |ipu: &Ipu| -> (u32, u32) {
            let avail = ipu.available_bits().min(32);
            if avail == 0 {
                return (0, 0);
            }
            let q_at = |q_index: usize| -> Option<Qword> {
                let fp = usize::from(ipu.fp);
                if q_index < fp {
                    Some(
                        u128::from(ipu.internal_lo[q_index])
                            | (u128::from(ipu.internal_hi[q_index]) << 64),
                    )
                } else {
                    ipu.in_fifo.peek(q_index - fp)
                }
            };
            let base_bit = usize::from(ipu.bp);
            let start_byte = base_bit / 8;
            let bit_off = (base_bit & 7) as u32;
            let need_bytes = ((bit_off as usize) + (avail as usize)).div_ceil(8);
            let q0 = q_at(0).unwrap_or(0).to_le_bytes();
            let q1 = if start_byte + need_bytes > 16 {
                q_at(1).unwrap_or(0).to_le_bytes()
            } else {
                [0u8; 16]
            };
            let mut acc = 0u64;
            for i in 0..5usize {
                let b = if i < need_bytes {
                    let idx = start_byte + i;
                    if idx < 16 { q0[idx] } else { q1[idx - 16] }
                } else {
                    0
                };
                acc = (acc << 8) | u64::from(b);
            }
            let shifted = (acc << (24 + bit_off)) >> 32;
            let mask = if avail == 32 { u32::MAX } else { !0u32 << (32 - avail) };
            ((shifted as u32) & mask, avail)
        };

        let q0: u128 = 0xFEDC_BA98_7654_3210_0123_4567_89AB_CDEF;
        let q1: u128 = 0xA55A_5AA5_1357_9BDF_2468_ACE0_DEAD_BEEF;
        for fp in 0..=2u8 {
            for fifo_len in 0..=2usize {
                for bp in 0..128u8 {
                    let mut ipu = Ipu { bp, fp, ..Default::default() };
                    if fp >= 1 {
                        ipu.internal_lo[0] = q0 as u64;
                        ipu.internal_hi[0] = (q0 >> 64) as u64;
                    }
                    if fp >= 2 {
                        ipu.internal_lo[1] = q1 as u64;
                        ipu.internal_hi[1] = (q1 >> 64) as u64;
                    }
                    for i in 0..fifo_len {
                        ipu.in_fifo.push(if i == 0 { q1 } else { q0 });
                    }
                    assert_eq!(
                        ipu.peek_bits_left_aligned(),
                        ref_peek(&ipu),
                        "mismatch at fp={fp} fifo_len={fifo_len} bp={bp}"
                    );
                }
            }
        }
    }

    #[test]
    fn convert_csc_inner_matches_scalar_reference_all_modes() {
        let mut ipu = Ipu::default();
        let mut state = 0xCAFE_BABE_1234_5678u64;
        for b in &mut ipu.mb_in[..384] {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (state >> 56) as u8;
        }
        for &(th0, th1) in &[(0u16, 0u16), (0x20, 0xC0), (0x80, 0xFF)] {
            ipu.th0 = th0;
            ipu.th1 = th1;
            for ofm_rgb16 in [false, true] {
                for sgn in [false, true] {
                    ipu.mb_out.fill(0xCC);
                    ipu.convert_csc_inner(ofm_rgb16, sgn);
                    let mut expected = [0xCCu8; 1024];
                    for py in 0..16usize {
                        for px in 0..16usize {
                            let y = i32::from(ipu.mb_in[py * 16 + px]);
                            let chroma_idx = (py / 2) * 8 + (px / 2);
                            let cb = i32::from(ipu.mb_in[256 + chroma_idx]) - 128;
                            let cr = i32::from(ipu.mb_in[320 + chroma_idx]) - 128;
                            let c = (y - 16).max(0) * 298;
                            let mut r = ((c + 409 * cr + 128) >> 8).clamp(0, 255) as u8;
                            let mut g = ((c - 100 * cb - 208 * cr + 128) >> 8).clamp(0, 255) as u8;
                            let mut b = ((c + 516 * cb + 128) >> 8).clamp(0, 255) as u8;
                            let lum = u16::from(r).max(u16::from(g)).max(u16::from(b));
                            if sgn {
                                r = r.wrapping_sub(128);
                                g = g.wrapping_sub(128);
                                b = b.wrapping_sub(128);
                            }
                            let idx = py * 16 + px;
                            if ofm_rgb16 {
                                let a_bit = if lum < th0 { 0u16 } else { 0x8000u16 };
                                let p16 = rgb888_to_rgb555(r, g, b) | a_bit;
                                expected[idx * 2..idx * 2 + 2].copy_from_slice(&p16.to_le_bytes());
                            } else {
                                let alpha = if lum < th0 {
                                    0x00u8
                                } else if lum < th1 {
                                    0x40u8
                                } else {
                                    0x80u8
                                };
                                expected[idx * 4..idx * 4 + 4].copy_from_slice(&[r, g, b, alpha]);
                            }
                        }
                    }
                    assert_eq!(
                        ipu.mb_out, expected,
                        "CSC mismatch th0={th0} th1={th1} ofm_rgb16={ofm_rgb16} sgn={sgn}"
                    );
                }
            }
        }
    }

    #[test]
    fn dc_only_shortcut_matches_full_idct_for_every_dc_value() {
        for dc in -2048i16..=2047i16 {
            let mut full = [0i16; 64];
            full[0] = dc;
            idct::idct_8x8(&mut full);
            let fast = ((i32::from(dc) + 4) >> 3) as i16;
            assert!(
                full.iter().all(|&v| v == fast),
                "DC-only shortcut mismatch for dc={dc}: full[0]={} fast={fast}",
                full[0]
            );
        }
    }
}
