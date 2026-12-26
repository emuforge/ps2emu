//! SIO2: the serial interface to the controllers, memory cards and the
//! multitap, on the I/O processor's bus.
//!
//! It sits at `0x1F80_8200` ([`BASE`]), moves data with IOP DMA channels 11
//! (`SIO2in`, [`Sio2InDma`]) and 12 (`SIO2out`, [`Sio2OutDma`]) via
//! [`IopDmaPeer`], and raises [`IopIrq::Sio2`] when a transfer completes.
//!
//! All register offsets, `SEND3` fields, `CTRL` bits, `RECV1`–`RECV3` values,
//! controller commands, and PS2 memory card commands come from ps2tek
//! ("I/O Maps", "SIO2 Registers", "SIO2 PS2 Memcards", "SIO2 Controller Commands").
#![forbid(unsafe_code)]

pub mod memcard;
pub mod multitap;
pub mod pad;

use forge_state::{StateIo, state_struct};
use memcard::{CARD_BYTE_SIZE, MemcardState};
use multitap::Multitap;
use pad::Pad;
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::clock::Domain;
use ps2_types::dma::{Direction, IopDmaPeer};
use ps2_types::irq::{IopIrq, Lines};
use ps2_types::sched::{NEVER, Timed};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"SIO2";
/// The savestate section's version (`v2` expands FIFOs to 8,192 B and adds `dma_in_active`;
/// `v1` states remain readable).
pub const VERSION: u32 = 2;

/// The first of SIO2's registers (`SEND3`), as the I/O processor sees them
/// (ps2tek, "I/O Maps", "SIO2 Registers").
pub const BASE: u32 = 0x1F80_8200;

/// Number of physical controller/memory-card ports on the console.
pub const PORTS: usize = 2;

/// Fixed byte capacity of `FIFOIN` and `FIFOOUT` (16 `SEND3` descriptors x up to 512 B
/// per DMA block, zero runtime heap allocation).
pub const FIFO_CAPACITY: usize = 8192;

/// Legacy `SIO2` v1 FIFO byte capacity preserved for savestate migration.
const V1_FIFO_CAPACITY: usize = 2048;

/// `RECV1` value indicating a connected peripheral (ps2tek, "SIO2 Registers").
pub const RECV1_CONNECTED: u32 = 0x0000_1100;

/// `RECV1` value indicating a disconnected peripheral (ps2tek, "SIO2 Registers").
pub const RECV1_DISCONNECTED: u32 = 0x0001_D100;

/// `RECV2` constant read by `PADMAN` (ps2tek, "SIO2 Registers": "Always equal to 0xF?").
pub const RECV2_DEFAULT: u32 = 0x0000_000F;

/// Placeholder transfer duration per byte in EE cycles (1 IOP cycle = 8 EE cycles).
///
/// **Not known:** ps2tek does not document SIO2 baud rate or transfer duration; a hardware timing
/// test measuring the delay between writing `CTRL.0` and receiving `IopIrq::Sio2` would settle it.
pub const CYCLES_PER_BYTE_PLACEHOLDER: Cycle = Domain::IOP.ee;

/// Register offsets from [`BASE`] (`0x1F80_8200`, ps2tek "I/O Maps", "SIO2 Registers").
pub mod reg {
    /// `1F808200h–1F80823Fh`: `SEND3` (16 × 32-bit command parameters).
    pub const SEND3_END: u32 = 0x40;
    /// `1F808240h–1F80825Fh`: `SEND1` / `SEND2` (8 × 32-bit; bit 2 selects SEND2).
    pub const SEND12_START: u32 = 0x40;
    /// End of `SEND1` / `SEND2`.
    pub const SEND12_END: u32 = 0x60;
    /// `1F808260h`: `FIFOIN` (1-byte write).
    pub const FIFOIN: u32 = 0x60;
    /// `1F808264h`: `FIFOOUT` (1-byte read).
    pub const FIFOOUT: u32 = 0x64;
    /// `1F808268h`: `CTRL`.
    pub const CTRL: u32 = 0x68;
    /// `1F80826Ch`: `RECV1`.
    pub const RECV1: u32 = 0x6C;
    /// `1F808270h`: `RECV2`.
    pub const RECV2: u32 = 0x70;
    /// `1F808274h`: `RECV3`.
    pub const RECV3: u32 = 0x74;
    /// `1F808280h`: `ISTAT` (interrupt flags, W1C; ps2tek "SIO2 Registers").
    pub const ISTAT: u32 = 0x80;
}

/// Peripheral byte for infrared receiver (ps2tek, "SIO2 Registers").
pub const PERIPHERAL_INFRARED: u8 = 0x61;

/// SIO2's plain-data state.
///
/// The 8 MB memory card flash byte buffers (`memcard_data`) are skipped by `state_struct!` so
/// loading a savestate never loses the player's memory card saves (Commandment 6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sio2 {
    /// The EE cycle SIO2 has caught up to.
    pub at: Cycle,
    /// `SEND3`: 16 words at `1F808200h`.
    pub send3: [u32; 16],
    /// `SEND1` / `SEND2`: 8 words at `1F808240h–1F80825Fh`.
    pub send12: [u32; 8],
    /// `CTRL` (`1F808268h`).
    pub ctrl: u32,
    /// `RECV1`, `RECV2`, and `RECV3` (`1F80826Ch`, `1F808270h`, `1F808274h`).
    pub recv: [u32; 3],
    /// `ISTAT` (`1F808280h`, W1C).
    pub istat: u32,
    /// Pending IOP interrupt lines (`Lines` raw bitmask).
    pub irq_lines: u32,
    /// Input FIFO bytes uploaded by PIO (`1F808260h`) or `SIO2in` DMA (channel 11).
    pub fifo_in: [u8; FIFO_CAPACITY],
    /// Number of bytes written to `fifo_in`.
    pub fifo_in_len: u16,
    /// Output FIFO bytes read by PIO (`1F808264h`) or `SIO2out` DMA (channel 12).
    pub fifo_out: [u8; FIFO_CAPACITY],
    /// Read cursor in `fifo_out`.
    pub fifo_out_pos: u16,
    /// Number of valid bytes in `fifo_out`.
    pub fifo_out_len: u16,
    /// Whether a serial transfer started by `CTRL.0` is currently in flight.
    pub transfer_busy: bool,
    /// EE cycle at which the in-flight transfer completes (`NEVER` when idle).
    pub transfer_done_at: Cycle,
    /// Whether `SIO2in` DMA (channel 11) has started pushing words for the current
    /// batch and has not yet called `end()`.
    pub dma_in_active: bool,
    /// Staged `RECV1` value committed when `transfer_done_at` is reached.
    pub pending_recv1: u32,
    /// Physical port controllers (ports 0 and 1).
    pub pads: [Pad; PORTS],
    /// Physical port memory card protocol states (ports 0 and 1).
    pub memcards: [MemcardState; PORTS],
    /// Physical port multitaps (ports 0 and 1).
    pub multitaps: [Multitap; PORTS],
    /// Backing flash bytes for memory cards on ports 0 and 1 (excluded from savestates).
    pub memcard_data: [Vec<u8>; PORTS],
    /// Monotonic counter incremented only when a memory card flash write (`42h`) or
    /// erase (`82h`) modifies `memcard_data[port]` (excluded from savestates).
    pub memcard_write_gen: [u64; PORTS],
}

impl Default for Sio2 {
    fn default() -> Self {
        Self {
            at: 0,
            send3: [0; 16],
            send12: [0; 8],
            ctrl: 0,
            recv: [RECV1_DISCONNECTED, RECV2_DEFAULT, 0],
            istat: 0,
            irq_lines: 0,
            fifo_in: [0; FIFO_CAPACITY],
            fifo_in_len: 0,
            fifo_out: [0; FIFO_CAPACITY],
            fifo_out_pos: 0,
            fifo_out_len: 0,
            transfer_busy: false,
            transfer_done_at: NEVER,
            dma_in_active: false,
            pending_recv1: RECV1_DISCONNECTED,
            pads: [Pad::default(), Pad::default()],
            memcards: [MemcardState::default(), MemcardState::default()],
            multitaps: [Multitap::default(), Multitap::default()],
            memcard_data: [Vec::new(), Vec::new()],
            memcard_write_gen: [0; PORTS],
        }
    }
}

state_struct!(Sio2 {
    at,
    send3,
    send12,
    ctrl,
    recv,
    istat,
    irq_lines,
    fifo_in,
    fifo_in_len,
    fifo_out,
    fifo_out_pos,
    fifo_out_len,
    transfer_busy,
    transfer_done_at,
    dma_in_active,
    pending_recv1,
    pads,
    memcards,
    multitaps,
} skip { memcard_data, memcard_write_gen });

impl Sio2 {
    /// Creates an SIO2 controller with a connected DualShock 2 on port 0 and an erased 8 MB
    /// PS2 memory card on port 0.
    #[must_use]
    pub fn with_default_devices() -> Self {
        let mut sio2 = Self::default();
        sio2.pads[0] = Pad::dualshock2();
        sio2.memcards[0] = MemcardState::standard_8mb();
        sio2.memcard_data[0] = vec![0xFF; CARD_BYTE_SIZE];
        sio2
    }

    /// Saves or loads SIO2's section (`v2` current; `v1` loads legacy 2,048-byte FIFOs with
    /// `dma_in_active = false`, leaving external memory card flash bytes untouched).
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, version| match version {
            VERSION => io.io(self),
            1 => {
                io.io(&mut self.at);
                io.io(&mut self.send3);
                io.io(&mut self.send12);
                io.io(&mut self.ctrl);
                io.io(&mut self.recv);
                io.io(&mut self.istat);
                io.io(&mut self.irq_lines);
                let mut v1_in = [0u8; V1_FIFO_CAPACITY];
                io.io(&mut v1_in);
                self.fifo_in.fill(0);
                self.fifo_in[..V1_FIFO_CAPACITY].copy_from_slice(&v1_in);
                io.io(&mut self.fifo_in_len);
                let mut v1_out = [0u8; V1_FIFO_CAPACITY];
                io.io(&mut v1_out);
                self.fifo_out.fill(0);
                self.fifo_out[..V1_FIFO_CAPACITY].copy_from_slice(&v1_out);
                io.io(&mut self.fifo_out_pos);
                io.io(&mut self.fifo_out_len);
                io.io(&mut self.transfer_busy);
                io.io(&mut self.transfer_done_at);
                self.dma_in_active = false;
                io.io(&mut self.pending_recv1);
                io.io(&mut self.pads);
                io.io(&mut self.memcards);
                io.io(&mut self.multitaps);
            }
            _ => io.fail("unsupported SIO2 section version"),
        });
        if io.loading() {
            self.normalize_after_load();
        }
    }

    /// Clamps loaded FIFO cursors and multitap slot indices so a damaged savestate cannot panic.
    fn normalize_after_load(&mut self) {
        self.fifo_in_len = self.fifo_in_len.min(FIFO_CAPACITY as u16);
        self.fifo_out_len = self.fifo_out_len.min(FIFO_CAPACITY as u16);
        self.fifo_out_pos = self.fifo_out_pos.min(self.fifo_out_len);
        self.transfer_done_at =
            if self.transfer_busy { self.transfer_done_at.max(self.at) } else { NEVER };
        for mt in &mut self.multitaps {
            mt.pad_slot %= multitap::SLOTS as u8;
            mt.memcard_slot %= multitap::SLOTS as u8;
        }
        for pad in &mut self.pads {
            pad.motors = [0, 0];
        }
    }

    /// Takes and clears any pending interrupt lines raised by SIO2.
    #[must_use]
    pub fn take_irqs(&mut self) -> Lines {
        let mut lines = Lines(self.irq_lines);
        let taken = lines.take();
        self.irq_lines = lines.0;
        Lines(taken)
    }

    /// Returns an [`IopDmaPeer`] handle for `SIO2in` (IOP DMA channel 11).
    pub fn dma_in(&mut self) -> Sio2InDma<'_> {
        Sio2InDma { sio2: self }
    }

    /// Returns an [`IopDmaPeer`] handle for `SIO2out` (IOP DMA channel 12).
    pub fn dma_out(&mut self) -> Sio2OutDma<'_> {
        Sio2OutDma { sio2: self }
    }

    fn push_fifo_in(&mut self, byte: u8) {
        let len = usize::from(self.fifo_in_len);
        if len < FIFO_CAPACITY {
            self.fifo_in[len] = byte;
            self.fifo_in_len += 1;
        }
    }

    fn pop_fifo_out(&mut self) -> u8 {
        if self.fifo_out_pos < self.fifo_out_len {
            let b = self.fifo_out[usize::from(self.fifo_out_pos)];
            self.fifo_out_pos += 1;
            b
        } else {
            0
        }
    }

    fn reset_fifos(&mut self) {
        self.fifo_in_len = 0;
        self.fifo_out_pos = 0;
        self.fifo_out_len = 0;
        self.dma_in_active = false;
    }

    /// Returns `(descriptor_count, total_declared_bytes, max_descriptor_bytes)` across
    /// active `SEND3` entries.
    fn send3_stats(&self) -> (usize, usize, usize) {
        let mut count = 0usize;
        let mut total = 0usize;
        let mut max_len = 0usize;
        for desc in self.send3 {
            let cmd_len = ((desc >> 18) & 0x1FF) as usize;
            if cmd_len == 0 {
                break;
            }
            count += 1;
            total += cmd_len;
            max_len = max_len.max(cmd_len);
        }
        (count, total, max_len)
    }

    /// Starts a transfer requested by `CTRL.0`: executes immediately once `SIO2in` DMA
    /// is not mid-flight and `fifo_in` holds at least the declared `SEND3` bytes;
    /// otherwise stays armed (`transfer_busy = true, transfer_done_at = NEVER`) until
    /// `SIO2in` DMA (channel 11) finishes delivering its blocks via `end()`.
    fn start_transfer(&mut self) {
        let (_, expected, _) = self.send3_stats();
        let have = usize::from(self.fifo_in_len);
        if self.dma_in_active || (expected > 0 && have < expected) {
            self.fifo_out_pos = 0;
            self.fifo_out_len = 0;
            self.transfer_busy = true;
            self.transfer_done_at = NEVER;
            return;
        }
        self.execute_send3();
    }

    /// Executes the queued `SEND3` commands against `fifo_in`, populating `fifo_out` and
    /// scheduling the completion interrupt (ps2tek, "SIO2 Registers": "SIO2MAN Program Flow").
    fn execute_send3(&mut self) {
        self.fifo_out_pos = 0;
        self.fifo_out_len = 0;
        let (desc_count, expected, max_cmd_len) = self.send3_stats();
        let have = usize::from(self.fifo_in_len);
        // Retail `SIO2MAN` DMA transfers pack one fixed-size block per `SEND3` descriptor
        // (e.g. 256 bytes in `XMCMAN`, 144 bytes in older `MCMAN`), whereas PIO packs
        // descriptors contiguously.
        let dma_stride = if desc_count > 0 && have > expected && have.is_multiple_of(desc_count) {
            let stride = have / desc_count;
            (stride >= max_cmd_len).then_some(stride)
        } else {
            None
        };
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let mut any_connected = false;
        let mut total_bytes = 0usize;

        for (desc_idx, &desc) in self.send3.iter().take(desc_count).enumerate() {
            // ps2tek "SIO2 Registers": real command length (counting peripheral byte) is a 9-bit
            // field at bits 18..=26 (matching bits 8..=16; ps2tek has a typo writing "18-24",
            // which would truncate 134-byte and 256-byte memory card 42h/43h frames).
            let cmd_len = ((desc >> 18) & 0x1FF) as usize;
            if cmd_len == 0 {
                break;
            }
            if let Some(stride) = dma_stride {
                in_pos = desc_idx.saturating_mul(stride);
                out_pos = in_pos;
            }
            let port = (desc & 0x03) as usize;
            let avail = have.saturating_sub(in_pos);
            let slice_len = cmd_len.min(avail);
            if slice_len == 0 {
                break;
            }
            // Copy command frame into a stack slice to avoid aliasing `self`.
            let mut cmd_buf = [0u8; 512];
            let clamped = slice_len.min(cmd_buf.len());
            cmd_buf[..clamped].copy_from_slice(&self.fifo_in[in_pos..in_pos + clamped]);
            in_pos += slice_len;
            total_bytes += clamped;

            let mut reply_buf = [0xFFu8; 512];
            let replied = match cmd_buf[0] {
                pad::PERIPHERAL_ID if port < PORTS => {
                    self.pads[port].execute(&cmd_buf[..clamped], &mut reply_buf[..clamped])
                }
                memcard::PERIPHERAL_ID => {
                    // Retail `XMCMAN`/`SIO2MAN` addresses Memory Card slots 0/1 using
                    // `SEND3` ports `2`/`3`, while `rom0:MCMAN` uses `0`/`1`; both map
                    // onto physical ports `0`/`1` (`port & 1`).
                    let mc_port = port & 1;
                    let n = self.memcards[mc_port].execute(
                        &mut self.memcard_data[mc_port],
                        &cmd_buf[..clamped],
                        &mut reply_buf[..clamped],
                    );
                    if n > 0 && matches!(cmd_buf.get(1).copied(), Some(0x42 | 0x82)) {
                        self.memcard_write_gen[mc_port] =
                            self.memcard_write_gen[mc_port].wrapping_add(1);
                    }
                    n
                }
                multitap::PERIPHERAL_ID if port < PORTS => {
                    self.multitaps[port].execute(&cmd_buf[..clamped], &mut reply_buf[..clamped])
                }
                // PERIPHERAL_INFRARED (0x61), out-of-range pad/multitap ports, and
                // unknown peripheral IDs report disconnected.
                _ => 0,
            };

            if replied > 0 {
                any_connected = true;
            }
            let write_len = clamped.min(FIFO_CAPACITY.saturating_sub(out_pos));
            self.fifo_out[out_pos..out_pos + write_len].copy_from_slice(&reply_buf[..write_len]);
            if let Some(stride) = dma_stride {
                let pad_end = (out_pos + stride).min(FIFO_CAPACITY);
                if out_pos + write_len < pad_end {
                    self.fifo_out[out_pos + write_len..pad_end].fill(0);
                }
                out_pos = pad_end;
            } else {
                out_pos += write_len;
            }
        }

        self.fifo_in_len = 0;
        self.fifo_out_len = out_pos as u16;
        self.pending_recv1 = if any_connected { RECV1_CONNECTED } else { RECV1_DISCONNECTED };
        let delay = (total_bytes.max(1) as Cycle).saturating_mul(CYCLES_PER_BYTE_PLACEHOLDER);
        self.transfer_busy = true;
        self.transfer_done_at = self.at.saturating_add(delay);
    }

    fn finish_transfer(&mut self) {
        self.transfer_busy = false;
        self.transfer_done_at = NEVER;
        self.ctrl &= !0x01;
        self.recv[0] = self.pending_recv1;
        self.recv[1] = RECV2_DEFAULT;
        self.istat |= 0x01;
        let mut lines = Lines(self.irq_lines);
        lines.raise_iop(IopIrq::Sio2);
        self.irq_lines = lines.0;
    }

    fn read_reg32(&mut self, offset: u32) -> u32 {
        if offset < reg::SEND3_END {
            return self.send3[(offset / 4) as usize];
        }
        if (reg::SEND12_START..reg::SEND12_END).contains(&offset) {
            return self.send12[((offset - reg::SEND12_START) / 4) as usize];
        }
        match offset {
            reg::FIFOOUT => u32::from(self.pop_fifo_out()),
            reg::CTRL => self.ctrl,
            reg::RECV1 => self.recv[0],
            reg::RECV2 => self.recv[1],
            reg::RECV3 => self.recv[2],
            reg::ISTAT => self.istat,
            _ => 0,
        }
    }

    fn write_reg32(&mut self, offset: u32, value: u32) {
        if offset < reg::SEND3_END {
            self.send3[(offset / 4) as usize] = value;
            return;
        }
        if (reg::SEND12_START..reg::SEND12_END).contains(&offset) {
            self.send12[((offset - reg::SEND12_START) / 4) as usize] = value;
            return;
        }
        match offset {
            reg::FIFOIN => self.push_fifo_in(value as u8),
            reg::CTRL => {
                // ps2tek: bits 2 and 3 reset SIO2; bit 0 starts transfer.
                if (value & 0x0C) != 0 {
                    self.reset_fifos();
                }
                self.ctrl = value & !0x0C;
                if (value & 0x01) != 0 {
                    self.start_transfer();
                }
            }
            reg::ISTAT => {
                // ps2tek: SIO2MAN reads ISTAT and writes back the value read (W1C).
                self.istat &= !value;
            }
            _ => {}
        }
    }

    /// Applies an 8-bit or 16-bit write without side-effecting reads on `FIFOOUT` or W1C `ISTAT`.
    fn write_subword(&mut self, aligned: u32, value: u32, mask: u32, shift: u32) {
        match aligned {
            reg::FIFOIN => {
                if shift == 0 {
                    self.push_fifo_in(value as u8);
                }
            }
            reg::FIFOOUT | reg::RECV1 | reg::RECV2 | reg::RECV3 => {}
            reg::ISTAT => {
                self.istat &= !(value << shift);
            }
            _ => {
                let cur = self.read_reg32(aligned);
                self.write_reg32(aligned, (cur & mask) | (value << shift));
            }
        }
    }
}

impl Timed for Sio2 {
    fn next_event(&self) -> Cycle {
        if self.transfer_busy { self.transfer_done_at } else { NEVER }
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        if self.transfer_busy && self.transfer_done_at <= to {
            self.at = self.transfer_done_at;
            self.finish_transfer();
        }
        self.at = to;
    }
}

impl Device for Sio2 {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.catch_up(now);
        if offset == reg::FIFOOUT {
            return (self.pop_fifo_out(), 0);
        }
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        ((self.read_reg32(aligned) >> shift) as u8, 0)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.catch_up(now);
        let aligned = offset & !3;
        let shift = (offset & 2) * 8;
        ((self.read_reg32(aligned) >> shift) as u16, 0)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.catch_up(now);
        (self.read_reg32(offset), 0)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        let (lo, c0) = self.read32(offset, now);
        let (hi, c1) = self.read32(offset.wrapping_add(4), now);
        (u64::from(lo) | (u64::from(hi) << 32), c0 + c1)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        let (lo, c0) = self.read64(offset, now);
        let (hi, c1) = self.read64(offset.wrapping_add(8), now);
        (u128::from(lo) | (u128::from(hi) << 64), c0 + c1)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.catch_up(now);
        if offset == reg::FIFOIN {
            self.push_fifo_in(value);
            return 0;
        }
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        self.write_subword(aligned, u32::from(value), !(0xFFu32 << shift), shift);
        0
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.catch_up(now);
        let aligned = offset & !3;
        let shift = (offset & 2) * 8;
        self.write_subword(aligned, u32::from(value), !(0xFFFFu32 << shift), shift);
        0
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg32(offset, value);
        0
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.write32(offset, value as u32, now)
            + self.write32(offset.wrapping_add(4), (value >> 32) as u32, now)
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.write64(offset, value as u64, now)
            + self.write64(offset.wrapping_add(8), (value >> 64) as u64, now)
    }
}

/// [`IopDmaPeer`] handle for `SIO2in` (IOP DMA channel 11).
pub struct Sio2InDma<'a> {
    sio2: &'a mut Sio2,
}

impl Sio2 {
    /// Non-mutating IOP-side `SIO2in` DMA readiness snapshot.
    #[inline]
    #[must_use]
    pub fn dma_in_ready(&self) -> bool {
        usize::from(self.fifo_in_len) + 4 <= FIFO_CAPACITY
    }

    /// Non-mutating IOP-side `SIO2out` DMA readiness snapshot.
    #[inline]
    #[must_use]
    pub fn dma_out_ready(&self) -> bool {
        !self.transfer_busy && self.fifo_out_len > 0
    }
}

impl IopDmaPeer for Sio2InDma<'_> {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.sio2.catch_up(now);
        usize::from(self.sio2.fifo_in_len) + 4 <= FIFO_CAPACITY
    }

    fn transfer_words(&mut self, dir: Direction, data: &mut [u32], now: Cycle) -> usize {
        self.sio2.catch_up(now);
        if dir != Direction::ToPeer {
            return 0;
        }
        let mut moved = 0usize;
        for &word in data.iter() {
            if usize::from(self.sio2.fifo_in_len) + 4 > FIFO_CAPACITY {
                break;
            }
            for b in word.to_le_bytes() {
                self.sio2.push_fifo_in(b);
            }
            moved += 1;
        }
        if moved > 0 {
            self.sio2.dma_in_active = true;
        }
        moved
    }

    fn end(&mut self, now: Cycle) {
        self.sio2.catch_up(now);
        self.sio2.dma_in_active = false;
        if self.sio2.transfer_busy && self.sio2.transfer_done_at == NEVER {
            self.sio2.execute_send3();
        }
    }
}

/// [`IopDmaPeer`] handle for `SIO2out` (IOP DMA channel 12).
pub struct Sio2OutDma<'a> {
    sio2: &'a mut Sio2,
}

impl IopDmaPeer for Sio2OutDma<'_> {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.sio2.catch_up(now);
        self.sio2.dma_out_ready()
    }

    fn transfer_words(&mut self, dir: Direction, data: &mut [u32], now: Cycle) -> usize {
        self.sio2.catch_up(now);
        if dir != Direction::FromPeer || !self.sio2.dma_out_ready() {
            return 0;
        }
        // Real `SIO2MAN` arms channel 12 with block-padded byte counts larger than
        // `fifo_out_len`; `pop_fifo_out()` pads trailing bytes with `0x00` so the
        // DMA block always completes.
        for slot in data.iter_mut() {
            let b0 = self.sio2.pop_fifo_out();
            let b1 = self.sio2.pop_fifo_out();
            let b2 = self.sio2.pop_fifo_out();
            let b3 = self.sio2.pop_fifo_out();
            *slot = u32::from_le_bytes([b0, b1, b2, b3]);
        }
        data.len()
    }

    fn end(&mut self, now: Cycle) {
        self.sio2.catch_up(now);
        self.sio2.fifo_out_pos = 0;
        self.sio2.fifo_out_len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_types::sched::lazy_matches_stepped;

    /// Helper: runs one SIO2MAN transfer sequence (ps2tek "SIO2 Registers") on `port`.
    fn run_command(sio2: &mut Sio2, port: u32, cmd: &[u8], now: &mut Cycle) -> Vec<u8> {
        sio2.write32(reg::CTRL, 0x3BC, *now);
        sio2.write32(0, (port & 3) | ((cmd.len() as u32) << 18), *now);
        sio2.write32(4, 0, *now);
        for &b in cmd {
            sio2.write8(reg::FIFOIN, b, *now);
        }
        sio2.write32(reg::CTRL, 0x01, *now);
        let done = sio2.next_event();
        assert_ne!(done, NEVER);
        *now = done;
        sio2.catch_up(*now);
        let mut out = Vec::with_capacity(cmd.len());
        for _ in 0..cmd.len() {
            out.push(sio2.read8(reg::FIFOOUT, *now).0);
        }
        out
    }

    #[test]
    fn the_saved_layout_of_sio2_is_pinned() {
        let mut io = StateIo::probe();
        Sio2::default().state_section(&mut io);
        // Pad: connected(1), kind(1), mode(1), config(1), mask(3*1), rumble(6*1),
        //      input(buttons 2, rx/ry/lx/ly 4*1, pressures 12*1) -> 13*1 + 2 + 16*1
        let pad_shape = format!("{}2,{}", "1,".repeat(13), "1,".repeat(16));
        // MemcardState: connected(1), terminator(1), active_page(4), byte_offset(2),
        //               page_size(2), erase_block_pages(2), total_pages(4)
        let mc_shape = "1,1,4,2,2,2,4,";
        // Multitap: connected(1), pad_slot(1), memcard_slot(1)
        let mt_shape = "1,1,1,";
        let expected = format!(
            "SIO2v2{{8,{s3}{s12}4,4,4,4,4,4,{fi}2,{fo}2,2,1,8,1,4,{p}{p}{m}{m}{t}{t}}}",
            s3 = "4,".repeat(16),
            s12 = "4,".repeat(8),
            fi = "1,".repeat(FIFO_CAPACITY),
            fo = "1,".repeat(FIFO_CAPACITY),
            p = pad_shape,
            m = mc_shape,
            t = mt_shape,
        );
        assert_eq!(io.shape(), expected);
    }

    #[test]
    fn dualshock2_config_sequence_and_polling_match_ps2tek() {
        let mut sio2 = Sio2::default();
        sio2.pads[0] = Pad::dualshock2();
        sio2.pads[0].input.buttons &= !pad::buttons::CROSS;
        let mut now = 0;

        // 42h Read Data in digital mode (0x41).
        let r = run_command(&mut sio2, 0, &[0x01, 0x42, 0x00, 0x00, 0x00], &mut now);
        assert_eq!(sio2.read32(reg::RECV1, now).0, RECV1_CONNECTED);
        assert_eq!(sio2.read32(reg::RECV2, now).0, RECV2_DEFAULT);
        assert_eq!(sio2.take_irqs().0, 1 << (IopIrq::Sio2 as u32));
        assert_eq!(r[..3], [0xFF, 0x41, 0x5A]);
        assert_eq!(u16::from_le_bytes([r[3], r[4]]), !pad::buttons::CROSS);

        // 43h Enter Config Mode, then 45h Query Model, 46h Query Act (0/1), 47h, 4Ch (0/1), 4Dh.
        let r_enter = run_command(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x01, 0x00], &mut now);
        assert_eq!(r_enter[1], 0x41);
        let r45 = run_command(
            &mut sio2,
            0,
            &[0x01, 0x45, 0x00, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A],
            &mut now,
        );
        assert_eq!(r45, [0xFF, 0xF3, 0x5A, 0x03, 0x02, 0x00, 0x02, 0x01, 0x00]);
        let r46_0 = run_command(
            &mut sio2,
            0,
            &[0x01, 0x46, 0x00, 0x00, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A],
            &mut now,
        );
        assert_eq!(r46_0, [0xFF, 0xF3, 0x5A, 0x00, 0x00, 0x01, 0x02, 0x00, 0x0A]);
        let r46_1 = run_command(
            &mut sio2,
            0,
            &[0x01, 0x46, 0x00, 0x01, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A],
            &mut now,
        );
        assert_eq!(r46_1, [0xFF, 0xF3, 0x5A, 0x00, 0x00, 0x01, 0x01, 0x01, 0x14]);
        let r47 = run_command(
            &mut sio2,
            0,
            &[0x01, 0x47, 0x00, 0x00, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A],
            &mut now,
        );
        assert_eq!(r47, [0xFF, 0xF3, 0x5A, 0x00, 0x00, 0x02, 0x00, 0x01, 0x00]);
        let r4c_0 = run_command(
            &mut sio2,
            0,
            &[0x01, 0x4C, 0x00, 0x00, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A],
            &mut now,
        );
        assert_eq!(r4c_0, [0xFF, 0xF3, 0x5A, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00]);
        let r4c_1 = run_command(
            &mut sio2,
            0,
            &[0x01, 0x4C, 0x00, 0x01, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A],
            &mut now,
        );
        assert_eq!(r4c_1, [0xFF, 0xF3, 0x5A, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00]);

        // 4Dh Vibration Toggle returns old 0xFFs and stores new map.
        let r4d = run_command(
            &mut sio2,
            0,
            &[0x01, 0x4D, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF],
            &mut now,
        );
        assert_eq!(&r4d[3..9], &[0xFF; 6]);
        assert_eq!(sio2.pads[0].rumble_map, [0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF]);

        // Disconnected port 1 reports RECV1_DISCONNECTED.
        let _ = run_command(&mut sio2, 1, &[0x01, 0x42, 0x00, 0x00, 0x00], &mut now);
        assert_eq!(sio2.read32(reg::RECV1, now).0, RECV1_DISCONNECTED);
    }

    #[test]
    fn dualshock2_rumble_updates_through_sio2_transfers() {
        let mut sio2 = Sio2::default();
        sio2.pads[0] = Pad::dualshock2();
        let mut now = 0;

        // Enter config mode, configure 4Dh vibration mapping (slot 0 = small, slot 1 = large),
        // then exit config mode.
        let _ = run_command(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x01, 0x00], &mut now);
        let _ = run_command(
            &mut sio2,
            0,
            &[0x01, 0x4D, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF],
            &mut now,
        );
        let _ = run_command(
            &mut sio2,
            0,
            &[0x01, 0x43, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
            &mut now,
        );

        // Poll 42h with small motor on (0x01) and large motor at 0xC0.
        let _ = run_command(
            &mut sio2,
            0,
            &[0x01, 0x42, 0x00, 0x01, 0xC0, 0x00, 0x00, 0x00, 0x00],
            &mut now,
        );
        assert_eq!(sio2.pads[0].motors, [0xFF, 0xC0]);
        let norm = sio2.pads[0].motors_normalized();
        assert!((norm[0] - (192.0 / 255.0)).abs() < 1e-6);
        assert!((norm[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn memcard_probe_specs_erase_write_read_and_superblock_match_ps2tek() {
        let mut sio2 = Sio2::default();
        sio2.memcards[0] = MemcardState::standard_8mb();
        // Use 32 pages (2 erase blocks) for a fast test card.
        sio2.memcard_data[0] = vec![0x00; 32 * memcard::RAW_PAGE_SIZE];
        let mut now = 0;

        // 11h Probe: default terminator 0x55 (4 B frame).
        let probe = run_command(&mut sio2, 0, &[0x81, 0x11, 0x00, 0x00], &mut now);
        assert_eq!(probe, [0xFF, 0xFF, 0x2B, 0x55]);
        assert_eq!(sio2.read32(reg::RECV1, now).0 & 0xF000, 0x1000);

        // 26h Get Specs: exact Sony 8 MB vector (13 B frame, checksum = 0x52).
        let mut get_specs = [0u8; 13];
        get_specs[0] = 0x81;
        get_specs[1] = 0x26;
        let specs = run_command(&mut sio2, 0, &get_specs, &mut now);
        assert_eq!(
            specs,
            [0xFF, 0xFF, 0x2B, 0x00, 0x02, 0x10, 0x00, 0x00, 0x40, 0x00, 0x00, 0x52, 0x55]
        );

        // 27h Set Terminator to 0x66 (5 B), then 28h Get Terminator (5 B).
        assert_eq!(
            run_command(&mut sio2, 0, &[0x81, 0x27, 0x66, 0x00, 0x00], &mut now),
            [0xFF, 0xFF, 0xFF, 0x2B, 0x55]
        );
        assert_eq!(
            run_command(&mut sio2, 0, &[0x81, 0x28, 0x00, 0x00, 0x00], &mut now),
            [0xFF, 0xFF, 0x2B, 0x66, 0x55]
        );

        // 21h Start Erase page 0 (9 B) + 82h Erase Block (4 B) -> fills 16 * 528 bytes with 0xFF.
        assert_eq!(
            run_command(&mut sio2, 0, &[0x81, 0x21, 0, 0, 0, 0, 0, 0, 0], &mut now)[7..9],
            [0x2B, 0x66]
        );
        assert_eq!(
            run_command(&mut sio2, 0, &[0x81, 0x82, 0x00, 0x00], &mut now),
            [0xFF, 0xFF, 0x2B, 0x66]
        );
        assert!(sio2.memcard_data[0][..16 * memcard::RAW_PAGE_SIZE].iter().all(|&b| b == 0xFF));

        // 22h Start Write + 42h Write Data (4 bytes, 10 B frame) + 81h End, then 23h + 43h Read Data + XOR.
        let _ = run_command(&mut sio2, 0, &[0x81, 0x22, 1, 0, 0, 0, 1, 0, 0], &mut now);
        let mut wr = [0u8; 10];
        wr[0] = 0x81;
        wr[1] = 0x42;
        wr[2] = 4;
        wr[3..7].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        let wr_r = run_command(&mut sio2, 0, &wr, &mut now);
        assert_eq!((wr_r[2], wr_r[3], wr_r[8], wr_r[9]), (0x2B, 0x66, 0x2B, 0x66));
        let _ = run_command(&mut sio2, 0, &[0x81, 0x81, 0x00, 0x00], &mut now);

        let _ = run_command(&mut sio2, 0, &[0x81, 0x23, 1, 0, 0, 0, 1, 0, 0], &mut now);
        let mut rd = [0u8; 10];
        rd[0] = 0x81;
        rd[1] = 0x43;
        rd[2] = 4;
        let rd_r = run_command(&mut sio2, 0, &rd, &mut now);
        assert_eq!((rd_r[2], rd_r[3]), (0x2B, 0x66));
        assert_eq!(&rd_r[4..8], &[0x12, 0x34, 0x56, 0x78]);
        assert_eq!(rd_r[8], 0x12 ^ 0x34 ^ 0x56 ^ 0x78);
        assert_eq!(rd_r[9], 0x66);

        // Superblock round-trip.
        let mut page = [0u8; memcard::PAGE_DATA_SIZE as usize];
        memcard::Superblock::format_default(&mut page);
        let sb = memcard::Superblock::parse(&page).unwrap();
        assert_eq!(
            (sb.page_size, sb.pages_per_cluster, sb.pages_per_erase_block, sb.total_clusters),
            (512, 2, 16, 8192)
        );
        assert_eq!((sb.card_type, sb.card_flags), (2, memcard::DEFAULT_CARD_FLAGS));

        // Verify Sony superblock byte offsets (0x150 = card_type, 0x151 = card_flags) and
        // inverted Hamming ECC on formatted 8 MB card pages (superblock + root dir).
        let img = memcard::Superblock::format_8mb_image();
        assert_eq!(img[0x150], 2);
        assert_eq!(img[0x151], memcard::DEFAULT_CARD_FLAGS);
        assert_eq!(img[0x180], 0);
        assert_eq!(img[0x181], 0);
        assert_eq!(memcard::compute_ecc_128(&[0u8; 128]), [0x77, 0x7F, 0x7F]);
        for page_idx in [0usize, 16, 17, 18, 82, 83] {
            let base = page_idx * memcard::RAW_PAGE_SIZE;
            let data: &[u8; memcard::PAGE_DATA_SIZE as usize] =
                img[base..base + memcard::PAGE_DATA_SIZE as usize].try_into().unwrap();
            let expected_spare = memcard::compute_page_ecc(data);
            assert_eq!(
                &img[base + memcard::PAGE_DATA_SIZE as usize..base + memcard::RAW_PAGE_SIZE],
                &expected_spare
            );
        }
    }

    #[test]
    fn migrate_legacy_card_fixes_misplaced_fields_and_missing_ecc() {
        let mut legacy = memcard::Superblock::format_8mb_image();
        // Simulate a pre-fix ps2emu card: card_type/card_flags misplaced at 0x180/0x181,
        // 0x52 flags, and erased 0xFF spare areas on page 0 and page 82.
        legacy[0x150] = 0;
        legacy[0x151] = 0;
        legacy[0x180] = 2;
        legacy[0x181] = 0x52;
        legacy[512..528].fill(0xFF);
        legacy[82 * 528 + 512..82 * 528 + 528].fill(0xFF);

        assert!(memcard::Superblock::migrate_legacy_card(&mut legacy));
        assert_eq!(legacy[0x150], 2);
        assert_eq!(legacy[0x151], memcard::DEFAULT_CARD_FLAGS);
        assert_eq!(legacy[0x180], 0);
        assert_eq!(legacy[0x181], 0);
        for page_idx in [0usize, 82] {
            let base = page_idx * memcard::RAW_PAGE_SIZE;
            let data: &[u8; memcard::PAGE_DATA_SIZE as usize] =
                legacy[base..base + memcard::PAGE_DATA_SIZE as usize].try_into().unwrap();
            assert_eq!(
                &legacy[base + memcard::PAGE_DATA_SIZE as usize..base + memcard::RAW_PAGE_SIZE],
                &memcard::compute_page_ecc(data)
            );
        }
        // Idempotent once migrated.
        assert!(!memcard::Superblock::migrate_legacy_card(&mut legacy));
    }

    #[test]
    fn lazy_catch_up_matches_stepped_across_sio2_transfer() {
        let mut sio2 = Sio2::default();
        sio2.pads[0] = Pad::dualshock2();
        sio2.write32(reg::CTRL, 0x3BC, 0);
        sio2.write32(0, 5 << 18, 0);
        for b in [0x01u8, 0x42, 0x00, 0x00, 0x00] {
            sio2.write8(reg::FIFOIN, b, 0);
        }
        sio2.write32(reg::CTRL, 0x01, 0);
        assert!(lazy_matches_stepped(&sio2, 0, sio2.next_event() + 32));
    }

    #[test]
    fn savestate_load_normalizes_out_of_range_indices_without_panicking() {
        let mut corrupt = Sio2 {
            at: 100,
            fifo_in_len: u16::MAX,
            fifo_out_pos: 9000,
            fifo_out_len: u16::MAX,
            transfer_busy: false,
            transfer_done_at: 50,
            ..Default::default()
        };
        corrupt.send3[0] = 5 << 18;

        let mut save = StateIo::save();
        corrupt.state_section(&mut save);

        let mut loaded = Sio2::default();
        let mut load = StateIo::load(save.into_bytes());
        loaded.state_section(&mut load);
        assert!(load.failed().is_none());
        assert!(usize::from(loaded.fifo_in_len) <= FIFO_CAPACITY);
        assert!(usize::from(loaded.fifo_out_len) <= FIFO_CAPACITY);
        assert!(loaded.fifo_out_pos <= loaded.fifo_out_len);
        assert_eq!(loaded.transfer_done_at, NEVER);

        let _ = loaded.read8(reg::FIFOOUT, 100);
        loaded.write32(reg::CTRL, 0x01, 100);
    }

    #[test]
    fn mutated_savestate_round_trips_preserves_8mb_memcard_flash_and_rejects_truncated_bytes() {
        let mut original = Sio2 {
            at: 88_000,
            ctrl: 0x0000_03BC,
            recv: [RECV1_CONNECTED, RECV2_DEFAULT, 0x1234_5678],
            istat: 0x0001,
            irq_lines: 1 << (IopIrq::Sio2 as u32),
            fifo_in_len: 1_536,
            fifo_out_pos: 37,
            fifo_out_len: 1_792,
            transfer_busy: true,
            transfer_done_at: 96_000,
            pending_recv1: RECV1_CONNECTED,
            ..Default::default()
        };
        for (i, w) in original.send3.iter_mut().enumerate() {
            *w = 0x0004_0000 | ((i as u32) << 8) | (i as u32 & 3);
        }
        for (i, w) in original.send12.iter_mut().enumerate() {
            *w = 0x0005_0010 + i as u32 * 0x111;
        }
        for (i, b) in original.fifo_in.iter_mut().enumerate() {
            *b = ((i * 13) ^ 0x3C) as u8;
        }
        for (i, b) in original.fifo_out.iter_mut().enumerate() {
            *b = ((i * 17) ^ 0xC3) as u8;
        }

        // Non-default pad, memory card controller, and multitap state on both ports.
        original.pads[0] = Pad {
            connected: true,
            kind: pad::PadKind::DualShock2,
            mode: pad::PadMode::DualShock2,
            config_mode: true,
            button_mask: [0xAA, 0x55, 0x01],
            rumble_map: [0x00, 0x01, 0x02, 0x03, 0xFF, 0xFE],
            input: pad::PadInput {
                buttons: !(pad::buttons::CROSS | pad::buttons::START),
                rx: 0x10,
                ry: 0xE0,
                lx: 0x40,
                ly: 0xC0,
                pressures: [10, 20, 30, 40, 50, 60, 255, 70, 80, 90, 100, 110],
            },
            motors: [0xFF, 0x80],
        };
        original.pads[1] = Pad {
            connected: true,
            kind: pad::PadKind::DualShock,
            mode: pad::PadMode::Analog,
            config_mode: false,
            button_mask: [0xFF, 0x0F, 0x03],
            rumble_map: [0x01, 0x00, 0xFF, 0xFF, 0xFF, 0xFF],
            input: pad::PadInput {
                buttons: !pad::buttons::CIRCLE,
                rx: 0x70,
                ry: 0x90,
                lx: 0x20,
                ly: 0xD0,
                pressures: [1; 12],
            },
            motors: [0x00, 0x40],
        };
        original.memcards[0] = MemcardState {
            connected: true,
            terminator: 0x66,
            active_page: 4_096,
            byte_offset: 256,
            page_size: memcard::PAGE_DATA_SIZE,
            erase_block_pages: memcard::PAGES_PER_ERASE_BLOCK,
            total_pages: memcard::TOTAL_PAGES,
        };
        original.memcards[1] = MemcardState {
            connected: true,
            terminator: 0x77,
            active_page: 12_345,
            byte_offset: 128,
            page_size: memcard::PAGE_DATA_SIZE,
            erase_block_pages: memcard::PAGES_PER_ERASE_BLOCK,
            total_pages: memcard::TOTAL_PAGES,
        };
        original.multitaps[0] = Multitap { connected: true, pad_slot: 2, memcard_slot: 1 };
        original.multitaps[1] = Multitap { connected: true, pad_slot: 3, memcard_slot: 2 };

        // Attach non-default full 8 MB flash images (528 * 16,384 = 8,650,752 bytes).
        original.memcard_data[0] = vec![0xA1; CARD_BYTE_SIZE];
        original.memcard_data[0][0..4].copy_from_slice(&[0x10, 0x20, 0x30, 0x40]);
        original.memcard_data[0][CARD_BYTE_SIZE - 4..].copy_from_slice(&[0x40, 0x30, 0x20, 0x10]);
        original.memcard_data[1] = vec![0xB2; CARD_BYTE_SIZE];

        let mut save = StateIo::save();
        original.state_section(&mut save);
        assert_eq!(save.failed(), None);
        let bytes = save.into_bytes();
        // The 8 MB flash arrays must not be serialized into the savestate stream.
        assert!(bytes.len() < CARD_BYTE_SIZE);

        // Load into a differently mutated target holding distinct 8 MB flash bytes.
        let mut target = Sio2 {
            at: 12_345,
            send3: [0x9999; 16],
            send12: [0x8888; 8],
            ctrl: 0x0000_0001,
            recv: [RECV1_DISCONNECTED, 0, 0xDEAD_BEEF],
            istat: 0,
            irq_lines: 0,
            fifo_in: [0xEE; FIFO_CAPACITY],
            fifo_in_len: 10,
            fifo_out: [0xDD; FIFO_CAPACITY],
            fifo_out_pos: 2,
            fifo_out_len: 12,
            transfer_busy: false,
            transfer_done_at: NEVER,
            dma_in_active: false,
            pending_recv1: RECV1_DISCONNECTED,
            ..Default::default()
        };
        let mut expected_flash0 = vec![0x5C; CARD_BYTE_SIZE];
        expected_flash0[0..4].copy_from_slice(&[0xDE, 0xAD, 0xC0, 0xDE]);
        expected_flash0[CARD_BYTE_SIZE / 2] = 0x99;
        expected_flash0[CARD_BYTE_SIZE - 4..].copy_from_slice(&[0xFE, 0xED, 0xFA, 0xCE]);
        let expected_flash1 = vec![0x7E; CARD_BYTE_SIZE];
        target.memcard_data[0] = expected_flash0.clone();
        target.memcard_data[1] = expected_flash1.clone();
        target.pads[0].motors = [0xFF, 0xCC];

        let mut load = StateIo::load(bytes.clone());
        target.state_section(&mut load);
        assert_eq!(load.failed(), None);

        // (a) Controller, register, FIFO, pad, memcard controller, and multitap state restored,
        //     while transient rumble motors reset to [0, 0] on load.
        assert_eq!(target.pads[0].motors, [0, 0]);
        assert_eq!(target.pads[1].motors, [0, 0]);
        let mut expected_state = original.clone();
        expected_state.memcard_data = [expected_flash0.clone(), expected_flash1.clone()];
        expected_state.pads[0].motors = [0, 0];
        expected_state.pads[1].motors = [0, 0];
        assert_eq!(target, expected_state);

        // (b) Target 8 MB memcard_data flash bytes remained completely untouched across load.
        assert_eq!(target.memcard_data[0], expected_flash0);
        assert_eq!(target.memcard_data[1], expected_flash1);

        // Also mutate original's 8 MB flash AFTER saving, dirty controller regs, reload, and
        // confirm the post-save flash writes survive savestate load intact.
        original.memcard_data[0][0..4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        original.memcard_data[0][CARD_BYTE_SIZE - 1] = 0x77;
        let post_save_flash0 = original.memcard_data[0].clone();
        let post_save_flash1 = original.memcard_data[1].clone();
        original.ctrl = 0;
        original.fifo_in_len = 0;
        original.memcards[0].terminator = 0x55;
        let mut reload = StateIo::load(bytes.clone());
        original.state_section(&mut reload);
        assert_eq!(reload.failed(), None);
        assert_eq!(original.ctrl, 0x0000_03BC);
        assert_eq!(original.fifo_in_len, 1_536);
        assert_eq!(original.memcards[0].terminator, 0x66);
        assert_eq!(original.memcard_data[0], post_save_flash0);
        assert_eq!(original.memcard_data[1], post_save_flash1);

        // Truncated streams fail cleanly without panicking or disturbing memcard_data.
        for cut in [0usize, 8, bytes.len() / 2, bytes.len() - 1] {
            let mut bad_target = Sio2::default();
            bad_target.memcard_data[0] = vec![0x33; 1024];
            let mut trunc_load = StateIo::load(bytes[..cut].to_vec());
            bad_target.state_section(&mut trunc_load);
            assert!(trunc_load.failed().is_some(), "expected error for truncated length {cut}");
            assert_eq!(bad_target.memcard_data[0], vec![0x33; 1024]);
            let _ = bad_target.read8(reg::FIFOOUT, bad_target.at);
            bad_target.write32(reg::CTRL, 0x01, bad_target.at);
            bad_target.catch_up(bad_target.at + 32);
        }
    }

    #[test]
    fn dma_transfer_started_before_sio2in_completes_and_pads_sio2out_block() {
        let mut sio2 = Sio2::default();
        sio2.pads[0] = Pad::dualshock2();
        let mut now = 0;

        // Arm SEND3 for a 5-byte 42h controller poll, then write CTRL.0 before
        // SIO2in DMA delivers the payload (real Sony SIO2MAN flow).
        sio2.write32(reg::CTRL, 0x3BC, now);
        sio2.write32(0, 5 << 18, now);
        sio2.write32(reg::CTRL, 0x01, now);
        assert!(sio2.transfer_busy);
        assert_eq!(sio2.next_event(), NEVER);
        assert!(!sio2.dma_out_ready());

        // Deliver a 16-byte block-padded SIO2in DMA containing the 5-byte command.
        let mut in_words = [
            u32::from_le_bytes([0x01, 0x42, 0x00, 0x00]),
            u32::from_le_bytes([0x00, 0x00, 0x00, 0x00]),
            0,
            0,
        ];
        assert_eq!(sio2.dma_in().transfer_words(Direction::ToPeer, &mut in_words, now), 4);
        sio2.dma_in().end(now);
        assert_ne!(sio2.next_event(), NEVER);

        now = sio2.next_event();
        sio2.catch_up(now);
        assert!(!sio2.transfer_busy);
        assert_eq!(sio2.read32(reg::RECV1, now).0, RECV1_CONNECTED);
        assert!(sio2.dma_out_ready());

        // Drain via a 16-byte (4-word) block-padded SIO2out DMA (larger than 5-byte reply).
        let mut out_words = [0u32; 4];
        assert_eq!(sio2.dma_out().transfer_words(Direction::FromPeer, &mut out_words, now), 4);
        sio2.dma_out().end(now);
        assert!(!sio2.dma_out_ready());
        let reply = out_words[0].to_le_bytes();
        assert_eq!(reply[0..3], [0xFF, 0x41, 0x5A]);
        assert_eq!(reply[3], 0xFF);
        assert_eq!(out_words[1].to_le_bytes()[0], 0xFF);
    }

    #[test]
    fn memcard_responds_on_send3_ports_2_and_3_and_pad_44h_switches_digital_analog() {
        let mut sio2 = Sio2::with_default_devices();
        let mut now = 0;

        // Retail XMCMAN/SIO2MAN addresses memory card slot 0 via SEND3 port 2
        // (and slot 1 via port 3). Probe 81h 11h on port 2 must succeed!
        let mc_probe = run_command(&mut sio2, 2, &[0x81, 0x11, 0x00, 0x00], &mut now);
        assert_eq!(sio2.read32(reg::RECV1, now).0, RECV1_CONNECTED);
        assert_eq!(mc_probe, [0xFF, 0xFF, 0x2B, 0x55]);

        // Slot 1 (port 3) has no card attached -> RECV1 disconnected.
        let _ = run_command(&mut sio2, 3, &[0x81, 0x11, 0x00, 0x00], &mut now);
        assert_eq!(sio2.read32(reg::RECV1, now).0, RECV1_DISCONNECTED);

        // Enter config mode on DualShock 2 (port 0), switch to Analog (73h) via 44h,
        // exit config mode, verify 42h reports 73h, then switch back to Digital (41h).
        let _ = run_command(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x01, 0x00], &mut now);
        let r44_on =
            run_command(&mut sio2, 0, &[0x01, 0x44, 0x00, 0x01, 0x03, 0, 0, 0, 0], &mut now);
        assert_eq!(&r44_on[0..3], &[0xFF, 0xF3, 0x5A]);
        let _ = run_command(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x00, 0, 0, 0, 0, 0], &mut now);
        let poll_analog = run_command(&mut sio2, 0, &[0x01, 0x42, 0, 0, 0, 0, 0, 0, 0], &mut now);
        assert_eq!(poll_analog[1], 0x73);
        assert_eq!(&poll_analog[5..9], &[0x80, 0x80, 0x80, 0x80]);

        let _ = run_command(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x01, 0x00], &mut now);
        let _ = run_command(&mut sio2, 0, &[0x01, 0x44, 0x00, 0x00, 0x03, 0, 0, 0, 0], &mut now);
        let _ = run_command(&mut sio2, 0, &[0x01, 0x43, 0x00, 0x00, 0, 0, 0, 0, 0], &mut now);
        let poll_digital = run_command(&mut sio2, 0, &[0x01, 0x42, 0, 0, 0], &mut now);
        assert_eq!(poll_digital[1], 0x41);
    }

    #[test]
    fn memcard_ignores_ps1_probe_and_unknown_opcodes_with_no_ack() {
        let mut sio2 = Sio2::default();
        sio2.memcards[0] = MemcardState::standard_8mb();
        let mut now = 0;

        // PS1 memory card probe `81 52 00` must not be ACKed by a PS2 memory card.
        let ps1_reply = run_command(&mut sio2, 2, &[0x81, 0x52, 0x00], &mut now);
        assert_eq!(ps1_reply, vec![0xFF, 0xFF, 0xFF]);
        assert_eq!(sio2.read32(reg::RECV1, now).0, RECV1_DISCONNECTED);

        // PS2 probe `81 11 00 00` on the same slot still replies `FF FF 2B 55` with connected ACK.
        let ps2_reply = run_command(&mut sio2, 2, &[0x81, 0x11, 0x00, 0x00], &mut now);
        assert_eq!(ps2_reply, vec![0xFF, 0xFF, memcard::REPLY_ACK, memcard::DEFAULT_TERMINATOR]);
        assert_eq!(sio2.read32(reg::RECV1, now).0, RECV1_CONNECTED);
    }

    #[test]
    fn strided_dma_multidescriptor_memcard_read_and_pre_ctrl_144b_dma_complete() {
        let mut sio2 = Sio2::with_default_devices();
        sio2.memcard_data[0] = memcard::Superblock::format_8mb_image();
        let mut now = 0;

        // 1. Older retail MCMAN (e.g. IOPRP23) finishes a 144-byte SIO2in DMA before CTRL.0.
        sio2.write32(reg::CTRL, 0x3BC, now);
        sio2.write32(0, (4 << 18) | (4 << 8) | 2, now);
        sio2.write32(4, 0, now);
        let mut dma144 = [0u32; 36];
        dma144[0] = u32::from_le_bytes([0x81, 0x11, 0x00, 0x00]);
        assert_eq!(sio2.dma_in().transfer_words(Direction::ToPeer, &mut dma144, now), 36);
        sio2.dma_in().end(now);
        sio2.write32(reg::CTRL, 0x01, now);
        assert_ne!(sio2.next_event(), NEVER);
        now = sio2.next_event();
        sio2.catch_up(now);
        assert_eq!(sio2.read32(reg::RECV1, now).0, RECV1_CONNECTED);
        let mut out144 = [0u32; 36];
        assert_eq!(sio2.dma_out().transfer_words(Direction::FromPeer, &mut out144, now), 36);
        sio2.dma_out().end(now);
        assert_eq!(out144[0].to_le_bytes(), [0xFF, 0xFF, 0x2B, 0x55]);

        // 2. Retail XMCMAN multi-page read: 11 descriptors at 256-byte DMA stride (2,816 B > 2,048 B)
        //    with CTRL.0 arriving mid-DMA before `Sio2InDma::end()`.
        //    0x23 (9 B) + 8 x 0x43 (250 B -> 256 B frame) + 0x43 (112 B -> 118 B frame) + 0x81 (4 B)
        //    reads 4 full raw pages (4 * 528 = 2,112 B) starting at page 0 (Superblock).
        sio2.write32(reg::CTRL, 0x3BC, now);
        sio2.write32(0, (9 << 18) | (7 << 8) | 2, now);
        for d in 1..=8u32 {
            sio2.write32(d * 4, (256 << 18) | (3 << 8) | 2, now);
        }
        sio2.write32(9 * 4, (118 << 18) | (3 << 8) | 2, now);
        sio2.write32(10 * 4, (4 << 18) | (2 << 8) | 2, now);
        sio2.write32(11 * 4, 0, now);

        let mut dma_in = vec![0u32; 11 * 64]; // 2,816 B = 704 words
        dma_in[0] = u32::from_le_bytes([0x81, 0x23, 0x00, 0x00]);
        for d in 1..=8 {
            dma_in[d * 64] = u32::from_le_bytes([0x81, 0x43, 0xFA, 0x00]);
        }
        dma_in[9 * 64] = u32::from_le_bytes([0x81, 0x43, 0x70, 0x00]);
        dma_in[10 * 64] = u32::from_le_bytes([0x81, 0x81, 0x00, 0x00]);

        // Deliver first 75 words (300 B), then assert CTRL.0 mid-DMA: must wait for end().
        assert_eq!(sio2.dma_in().transfer_words(Direction::ToPeer, &mut dma_in[..75], now), 75);
        sio2.write32(reg::CTRL, 0x01, now);
        assert!(sio2.transfer_busy);
        assert_eq!(sio2.next_event(), NEVER);

        // Deliver remaining 629 words and call end(): executes all 11 descriptors.
        assert_eq!(sio2.dma_in().transfer_words(Direction::ToPeer, &mut dma_in[75..], now), 629);
        sio2.dma_in().end(now);
        assert_ne!(sio2.next_event(), NEVER);
        now = sio2.next_event();
        sio2.catch_up(now);
        assert_eq!(sio2.read32(reg::RECV1, now).0, RECV1_CONNECTED);

        let mut dma_out = vec![0u32; 11 * 64];
        assert_eq!(sio2.dma_out().transfer_words(Direction::FromPeer, &mut dma_out, now), 704);
        sio2.dma_out().end(now);
        let out_bytes: Vec<u8> = dma_out.iter().flat_map(|w| w.to_le_bytes()).collect();
        // Descriptor 0 (0x23) ACK at [7..9].
        assert_eq!(&out_bytes[7..9], &[0x2B, 0x55]);
        // Descriptor 1 (first 250-byte 0x43 chunk) begins with "Sony PS2 Memory Card Format ".
        assert_eq!(&out_bytes[256 + 2..256 + 4], &[0x2B, 0x55]);
        assert_eq!(&out_bytes[256 + 4..256 + 32], memcard::SUPERBLOCK_MAGIC);
        // Descriptor 10 (0x81 End) ACK at [10*256 + 2..10*256 + 4].
        assert_eq!(&out_bytes[10 * 256 + 2..10 * 256 + 4], &[0x2B, 0x55]);
    }

    #[test]
    fn savestate_v1_loads_into_v2_with_legacy_fifo_bytes_preserved() {
        let mut v1_save = StateIo::save();
        v1_save.section(SECTION, 1, |io, _| {
            let mut at: Cycle = 42_000;
            let mut send3 = [0u32; 16];
            send3[0] = 0x0010_0472;
            let mut send12 = [0u32; 8];
            let mut ctrl: u32 = 0x3BC;
            let mut recv = [RECV1_CONNECTED, RECV2_DEFAULT, 0];
            let mut istat: u32 = 1;
            let mut irq_lines: u32 = 0;
            let mut fifo_in = [0u8; V1_FIFO_CAPACITY];
            fifo_in[0..4].copy_from_slice(&[0x81, 0x11, 0x00, 0x00]);
            let mut fifo_in_len: u16 = 4;
            let mut fifo_out = [0u8; V1_FIFO_CAPACITY];
            fifo_out[0..4].copy_from_slice(&[0xFF, 0xFF, 0x2B, 0x55]);
            let mut fifo_out_pos: u16 = 1;
            let mut fifo_out_len: u16 = 4;
            let mut transfer_busy = false;
            let mut transfer_done_at: Cycle = NEVER;
            let mut pending_recv1: u32 = RECV1_CONNECTED;
            let mut pads = [Pad::dualshock2(), Pad::default()];
            let mut memcards = [MemcardState::standard_8mb(), MemcardState::default()];
            let mut multitaps = [Multitap::default(), Multitap::default()];
            io.io(&mut at);
            io.io(&mut send3);
            io.io(&mut send12);
            io.io(&mut ctrl);
            io.io(&mut recv);
            io.io(&mut istat);
            io.io(&mut irq_lines);
            io.io(&mut fifo_in);
            io.io(&mut fifo_in_len);
            io.io(&mut fifo_out);
            io.io(&mut fifo_out_pos);
            io.io(&mut fifo_out_len);
            io.io(&mut transfer_busy);
            io.io(&mut transfer_done_at);
            io.io(&mut pending_recv1);
            io.io(&mut pads);
            io.io(&mut memcards);
            io.io(&mut multitaps);
        });
        assert_eq!(v1_save.failed(), None);

        let mut loaded = Sio2::default();
        let mut load = StateIo::load(v1_save.into_bytes());
        loaded.state_section(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded.at, 42_000);
        assert_eq!(loaded.send3[0], 0x0010_0472);
        assert_eq!(&loaded.fifo_in[0..4], &[0x81, 0x11, 0x00, 0x00]);
        assert_eq!(&loaded.fifo_out[0..4], &[0xFF, 0xFF, 0x2B, 0x55]);
        assert_eq!((loaded.fifo_in_len, loaded.fifo_out_pos, loaded.fifo_out_len), (4, 1, 4));
        assert!(!loaded.dma_in_active);
        assert!(loaded.pads[0].connected);
        assert!(loaded.memcards[0].connected);
    }
}
