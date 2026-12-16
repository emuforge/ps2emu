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
//! "IPU Commands"). MPEG-1/MPEG-2 VLC/IDCT decode tables for `IDEC`/`BDEC`/`VDEC`
//! await ITU-T Rec. H.262 addition to `ATTRIBUTION.md` (`docs/hw/ipu.md`).
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_enum, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::clock::Domain;
use ps2_types::dma::{Direction, DmaPeer, Qword};
use ps2_types::irq::{EeIrq, Lines};
use ps2_types::sched::{NEVER, Timed};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"IPU ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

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
    /// `01h IDEC`: Slice Decode (MPEG decode tables pending ITU-T H.262).
    Idec,
    /// `02h BDEC`: Macroblock Decode (MPEG decode tables pending ITU-T H.262).
    Bdec,
    /// `03h VDEC`: VLC Decode (MPEG VLC tables pending ITU-T H.262).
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
    pub fn push(&mut self, q: Qword) -> bool {
        if self.is_full() {
            return false;
        }
        let tail = (usize::from(self.head) + usize::from(self.len)) % FIFO_QWORDS;
        self.lo[tail] = q as u64;
        self.hi[tail] = (q >> 64) as u64;
        self.len += 1;
        true
    }

    /// Pops the oldest quadword; returns `None` if empty.
    pub fn pop(&mut self) -> Option<Qword> {
        if self.is_empty() {
            return None;
        }
        let idx = usize::from(self.head);
        let q = u128::from(self.lo[idx]) | (u128::from(self.hi[idx]) << 64);
        self.head = ((idx + 1) % FIFO_QWORDS) as u8;
        self.len -= 1;
        Some(q)
    }

    /// Peeks the `i`-th quadword from the front without removing it.
    #[must_use]
    pub fn peek(&self, i: usize) -> Option<Qword> {
        if i >= usize::from(self.len) {
            return None;
        }
        let idx = (usize::from(self.head) + i) % FIFO_QWORDS;
        Some(u128::from(self.lo[idx]) | (u128::from(self.hi[idx]) << 64))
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
    /// Fixed staging buffer for one macroblock of output data (`CSC`: 512/1,024 B; `PACK`: 128/512 B).
    pub mb_out: [u8; 1024],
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
            iq_intra: [0; 64],
            iq_non_intra: [0; 64],
            vq_clut: [0; 16],
            th0: 0,
            th1: 0,
            mb_in: [0; 1024],
            mb_out: [0; 1024],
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
});

impl Ipu {
    /// Saves or loads the IPU's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
        if io.loading() {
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
        if was_busy {
            self.raise_irq();
        }
    }

    /// Moves quadwords from `in_fifo` into the 2-quadword internal buffer while space permits.
    fn refill_internal(&mut self) {
        while usize::from(self.fp) < INTERNAL_QWORDS {
            let Some(q) = self.in_fifo.pop() else {
                break;
            };
            let idx = usize::from(self.fp);
            self.internal_lo[idx] = q as u64;
            self.internal_hi[idx] = (q >> 64) as u64;
            self.fp += 1;
        }
    }

    /// Total unread bits available across `internal` and `in_fifo`.
    #[must_use]
    pub fn available_bits(&self) -> u32 {
        let total = (u32::from(self.fp) + u32::from(self.in_fifo.len)) * 128;
        total.saturating_sub(u32::from(self.bp))
    }

    /// Fetches the `q_index`-th quadword starting from the front of the internal buffer.
    fn quadword_at(&self, q_index: usize) -> Option<Qword> {
        let fp = usize::from(self.fp);
        if q_index < fp {
            Some(
                u128::from(self.internal_lo[q_index])
                    | (u128::from(self.internal_hi[q_index]) << 64),
            )
        } else {
            self.in_fifo.peek(q_index - fp)
        }
    }

    /// Peeks `count` bits (`1..=32`, MSB-first within little-endian quadword bytes) without
    /// advancing `bp`. Returns `None` if fewer than `count` bits are available.
    #[must_use]
    pub fn peek_bits(&self, count: u8) -> Option<u32> {
        if count == 0 || count > 32 || self.available_bits() < u32::from(count) {
            return None;
        }
        let mut out = 0u32;
        let base_bit = usize::from(self.bp);
        for i in 0..usize::from(count) {
            let abs_bit = base_bit + i;
            let q_idx = abs_bit / 128;
            let bit_in_q = abs_bit % 128;
            let byte_in_q = bit_in_q / 8;
            let bit_in_byte = 7 - (bit_in_q % 8);
            let q = self.quadword_at(q_idx)?;
            let bytes = q.to_le_bytes();
            let bit = (bytes[byte_in_q] >> bit_in_byte) & 1;
            out = (out << 1) | u32::from(bit);
        }
        Some(out)
    }

    /// Advances the bitstream pointer by `count` bits, consuming quadwords as `bp` crosses 128.
    fn advance_bits(&mut self, count: u32) -> bool {
        self.refill_internal();
        if self.available_bits() < count {
            return false;
        }
        let mut new_bp = u32::from(self.bp) + count;
        while new_bp >= 128 && self.fp > 0 {
            new_bp -= 128;
            self.internal_lo[0] = self.internal_lo[1];
            self.internal_hi[0] = self.internal_hi[1];
            self.internal_lo[1] = 0;
            self.internal_hi[1] = 0;
            self.fp -= 1;
            self.refill_internal();
        }
        self.bp = (new_bp & 0x7F) as u8;
        self.refill_internal();
        true
    }

    /// Reads 1 aligned/unaligned byte (8 bits) from the bitstream if available.
    fn read_bitstream_byte(&mut self) -> Option<u8> {
        let v = self.peek_bits(8)?;
        self.advance_bits(8);
        Some(v as u8)
    }

    /// Computes `IPU_TOP` (`10002030h`, ps2tek "IPU I/O Registers"): next 32 bits of the
    /// bitstream, with bit 63 set when fewer than 32 bits are available.
    #[must_use]
    pub fn read_top(&self) -> u64 {
        match self.peek_bits(32) {
            Some(bits) => u64::from(bits),
            None => 1u64 << 63,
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
                self.active_cmd = ActiveCmd::Idec;
                self.schedule_if_runnable();
            }
            // 02h BDEC - Macroblock Decode.
            0x02 => {
                self.skip_bits_left = (opt & 0x3F) as u8;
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
    fn can_step(&self) -> bool {
        match self.active_cmd {
            ActiveCmd::Idle => false,
            ActiveCmd::Fdec => self.available_bits() >= u32::from(self.skip_bits_left) + 32,
            ActiveCmd::Idec | ActiveCmd::Bdec | ActiveCmd::Vdec => {
                self.available_bits() >= u32::from(self.skip_bits_left)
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
            ActiveCmd::Idec | ActiveCmd::Bdec | ActiveCmd::Vdec => {
                if self.skip_bits_left > 0 {
                    let skip = u32::from(self.skip_bits_left);
                    if !self.advance_bits(skip) {
                        return;
                    }
                    self.skip_bits_left = 0;
                }
                // MPEG-1/MPEG-2 VLC tables, scan orders, dequantization, and IDCT await
                // ITU-T H.262 (ISO/IEC 13818-2) approval in `ATTRIBUTION.md` (`docs/hw/ipu.md`).
                // Signal Error Code Detected (`ECD`) and finish cleanly without stalling.
                self.ctrl |= ctrl_bits::ECD;
                self.active_cmd = ActiveCmd::Idle;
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

    /// Streams input bytes into `mb_in`, runs `CSC` (384 B in) or `PACK` (1,024 B in), and
    /// flushes 16-byte quadwords from `mb_out` into `out_fifo` without heap allocation.
    fn step_macroblock_converter(&mut self, in_size: usize, is_pack: bool) {
        // First flush any pending converted output quadwords.
        while self.mb_out_pos < self.mb_out_len && !self.out_fifo.is_full() {
            let p = usize::from(self.mb_out_pos);
            let mut raw = [0u8; 16];
            raw.copy_from_slice(&self.mb_out[p..p + 16]);
            self.out_fifo.push(u128::from_le_bytes(raw));
            self.mb_out_pos += 16;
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
        while usize::from(self.progress_bytes) < in_size && self.available_bits() >= 128 {
            let dst = usize::from(self.progress_bytes);
            let mut q = [0u8; 16];
            for byte in &mut q {
                *byte = self.read_bitstream_byte().unwrap_or(0);
            }
            self.mb_in[dst..dst + 16].copy_from_slice(&q);
            self.progress_bytes += 16;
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
        while self.mb_out_pos < self.mb_out_len && !self.out_fifo.is_full() {
            let p = usize::from(self.mb_out_pos);
            let mut raw = [0u8; 16];
            raw.copy_from_slice(&self.mb_out[p..p + 16]);
            self.out_fifo.push(u128::from_le_bytes(raw));
            self.mb_out_pos += 16;
        }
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
        self.mb_out_pos = 0;
        self.mb_out_len = if ofm_rgb16 { 512 } else { 1024 };
        for py in 0..16usize {
            for px in 0..16usize {
                let y = i32::from(self.mb_in[py * 16 + px]);
                let chroma_idx = (py / 2) * 8 + (px / 2);
                let cb = i32::from(self.mb_in[256 + chroma_idx]) - 128;
                let cr = i32::from(self.mb_in[320 + chroma_idx]) - 128;
                // ITU-R BT.601 integer approximation (scaled by 256).
                let c = (y - 16).max(0) * 298;
                let r = ((c + 409 * cr + 128) >> 8).clamp(0, 255) as u8;
                let g = ((c - 100 * cb - 208 * cr + 128) >> 8).clamp(0, 255) as u8;
                let b = ((c + 516 * cb + 128) >> 8).clamp(0, 255) as u8;
                let lum = u16::from(r).max(u16::from(g)).max(u16::from(b));
                let idx = py * 16 + px;
                if ofm_rgb16 {
                    let a_bit = if lum < self.th0 { 0u16 } else { 0x8000u16 };
                    let p16 = rgb888_to_rgb555(r, g, b) | a_bit;
                    self.mb_out[idx * 2..idx * 2 + 2].copy_from_slice(&p16.to_le_bytes());
                } else {
                    let alpha = if lum < self.th0 {
                        0x00u8
                    } else if lum < self.th1 {
                        0x40u8
                    } else {
                        0x80u8
                    };
                    self.mb_out[idx * 4..idx * 4 + 4].copy_from_slice(&[r, g, b, alpha]);
                }
            }
        }
    }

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

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        while self.event_at <= to {
            self.at = self.event_at;
            self.step_command();
        }
        self.at = to;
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
        for slot in data.iter_mut() {
            let Some(q) = self.ipu.pop_out_qword() else {
                break;
            };
            *slot = q;
            moved += 1;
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
            if !self.ipu.push_in_qword(q) {
                break;
            }
            moved += 1;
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
            "IPU v1{{8,4,4,1,1,{int}{f}{f}1,1,4,1,2,2,2,2,8,4,{iq}{iq}{vq}2,2,{mb}{mb}}}",
            int = "8,".repeat(INTERNAL_QWORDS * 2),
            f = fifo_shape,
            iq = "1,".repeat(64),
            vq = "2,".repeat(16),
            mb = "1,".repeat(1024),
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
}
