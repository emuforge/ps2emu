//! SPU2, the sound processor: two cores of 24 voices each (ps2tek, "I/O
//! Maps"), and 2 MB of sound memory (ps2tek, "Memory Map").
//!
//! It sits on the I/O processor's bus at `0x1F90_0000` ([`BASE`]), with core 1
//! `0x400` bytes after core 0 (`0x1F90_0400`), transfers data over IOP DMA
//! channels 4 and 7 ([`IopDmaPeer`] via [`Spu2::core_dma`]), raises
//! [`IopIrq::Spu2`] on interrupt-address matches, and generates stereo samples
//! in [`SAMPLE_DOMAIN`] (48 kHz) or [`SAMPLE_DOMAIN_PS1`] (44.1 kHz).
//!
//! Implemented from ps2tek: full register map storage, 2 MB sound RAM, manual
//! FIFO and normal DMA transfers with `IRQA` interrupt matching, and double-
//! buffered AutoDMA (`MEMIN`) stereo PCM streaming for both cores. Per-voice
//! ADPCM decoding, ADSR envelopes, pitch/interpolation, and reverb are not
//! documented in ps2tek (`docs/hw/spu2.md`).
#![forbid(unsafe_code)]

use forge_state::{StateIo, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::clock::Domain;
use ps2_types::dma::{Direction, IopDmaPeer};
use ps2_types::irq::{IopIrq, Lines};
use ps2_types::sched::{NEVER, Timed};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"SPU2";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// Base physical address on the I/O processor's bus (ps2tek, "I/O Maps").
pub const BASE: u32 = 0x1F90_0000;

/// Byte stride between Core 0 and Core 1 register banks (ps2tek, "I/O Maps").
pub const CORE_STRIDE: u32 = 0x400;

/// Number of SPU2 cores.
pub const CORES: usize = 2;

/// Number of voices per SPU2 core (ps2tek, "I/O Maps").
pub const VOICES_PER_CORE: usize = 24;

/// Sound memory size in bytes: 2 MB (ps2tek, "Memory Map").
pub const RAM_LEN: usize = 2 << 20;

/// Sound memory size in 16-bit halfwords (`0x10_0000`).
pub const RAM_HALFWORDS: u32 = (RAM_LEN / 2) as u32;

/// One sample per 6144 EE cycles: 48 kHz in the PlayStation 2's own mode
/// (ps2tek, "BIOS PlayStation Compatibility"), and 294,912,000 / 48,000 is exactly 6144.
pub const SAMPLE_DOMAIN: Domain = Domain { ee: 6144, own: 1 };

/// 44.1 kHz in PlayStation mode (ps2tek, the same section): 294,912,000 to 44,100 is 327,680 to 49.
pub const SAMPLE_DOMAIN_PS1: Domain = Domain { ee: 327_680, own: 49 };

/// Stereo samples per AutoDMA half-buffer per channel (ps2tek, "SPU2 AutoDMA":
/// 512 bytes = 256 signed 16-bit samples per channel, 1,024 bytes per full block).
pub const ADMA_BLOCK_SAMPLES: usize = 256;

/// Halfword addresses of the double-buffered `MEMIN` regions in SPU2 RAM
/// (ps2tek, "SPU2 AutoDMA").
pub mod memin {
    /// Core 0 left channel buffer 0 (`2000h–20FFh`, 256 halfwords = 512 bytes).
    pub const CORE0_LEFT_0: u32 = 0x2000;
    /// Core 0 left channel buffer 1 (`2100h–21FFh`).
    pub const CORE0_LEFT_1: u32 = 0x2100;
    /// Core 0 right channel buffer 0 (`2200h–22FFh`).
    pub const CORE0_RIGHT_0: u32 = 0x2200;
    /// Core 0 right channel buffer 1 (`2300h–23FFh`).
    pub const CORE0_RIGHT_1: u32 = 0x2300;
    /// Core 1 left channel buffer 0 (`2400h–24FFh`).
    pub const CORE1_LEFT_0: u32 = 0x2400;
    /// Core 1 left channel buffer 1 (`2500h–25FFh`).
    pub const CORE1_LEFT_1: u32 = 0x2500;
    /// Core 1 right channel buffer 0 (`2600h–26FFh`).
    pub const CORE1_RIGHT_0: u32 = 0x2600;
    /// Core 1 right channel buffer 1 (`2700h–27FFh`).
    pub const CORE1_RIGHT_1: u32 = 0x2700;

    /// Returns `(left_base, right_base)` halfword addresses for `core` (`0` or `1`) and `buf`
    /// (`0` or `1`).
    #[must_use]
    pub const fn bases(core: usize, buf: usize) -> (u32, u32) {
        match (core, buf & 1) {
            (0, 0) => (CORE0_LEFT_0, CORE0_RIGHT_0),
            (0, _) => (CORE0_LEFT_1, CORE0_RIGHT_1),
            (_, 0) => (CORE1_LEFT_0, CORE1_RIGHT_0),
            (_, _) => (CORE1_LEFT_1, CORE1_RIGHT_1),
        }
    }
}

/// Bit masks for `SPU_ADMA_CTRL` (`1F9001B0h + core * 400h`, ps2tek "SPU2 AutoDMA").
pub mod adma_ctrl {
    /// Bit 0: Core 0 start ADMA write / ADMA busy (no effect on Core 1).
    pub const CORE0_WRITE: u16 = 1;
    /// Bit 1: Core 1 start ADMA write / ADMA busy (only works on Core 1).
    pub const CORE1_WRITE: u16 = 1 << 1;
    /// Bit 2: Start ADMA read on this core (ps2tek: unknown how ADMA reads work).
    pub const READ: u16 = 1 << 2;
}

/// Register offsets within one core bank (`0x000..0x400`) and global area (`0x760..0x76C`),
/// from [`BASE`] (ps2tek, "I/O Maps").
pub mod reg {
    /// `0x000..0x180`: 24 voices × 16 bytes of voice registers.
    pub const VOICE_REGS_END: u32 = 0x180;
    /// `0x190`: Key ON low (voices 0–15).
    pub const KON_LO: u32 = 0x190;
    /// `0x192`: Key ON high (voices 16–23).
    pub const KON_HI: u32 = 0x192;
    /// `0x194`: Key OFF low (voices 0–15).
    pub const KOFF_LO: u32 = 0x194;
    /// `0x196`: Key OFF high (voices 16–23).
    pub const KOFF_HI: u32 = 0x196;
    /// `0x19A`: Core attributes (`ATTR`).
    pub const ATTR: u32 = 0x19A;
    /// `0x19C`: Interrupt address high (`IRQA` H).
    pub const IRQA_HI: u32 = 0x19C;
    /// `0x19E`: Interrupt address low (`IRQA` L).
    pub const IRQA_LO: u32 = 0x19E;
    /// `0x1A8`: DMA transfer address high (`TSA` H).
    pub const TSA_HI: u32 = 0x1A8;
    /// `0x1AA`: DMA transfer address low (`TSA` L).
    pub const TSA_LO: u32 = 0x1AA;
    /// `0x1AC`: Internal transfer FIFO (`DATA`).
    pub const DATA: u32 = 0x1AC;
    /// `0x1B0`: AutoDMA control/status (`SPU_ADMA_CTRL`).
    pub const ADMA_CTRL: u32 = 0x1B0;
    /// `0x1C0..0x2E0`: 24 voices × 12 bytes of start/loop/next H/L addresses.
    pub const VOICE_ADDRS_START: u32 = 0x1C0;
    /// End of voice address block (`0x2E0`).
    pub const VOICE_ADDRS_END: u32 = 0x2E0;
    /// `0x340`: `ENDX` low (voices 0–15).
    pub const ENDX_LO: u32 = 0x340;
    /// `0x342`: `ENDX` high (voices 16–23).
    pub const ENDX_HI: u32 = 0x342;
    /// `0x344`: Status register (`STATX`).
    pub const STATX: u32 = 0x344;

    /// `0x760`: Master Volume Left.
    pub const MVOL_L: u32 = 0x760;
    /// `0x762`: Master Volume Right.
    pub const MVOL_R: u32 = 0x762;
    /// `0x764`: Effect Volume Left.
    pub const EVOL_L: u32 = 0x764;
    /// `0x766`: Effect Volume Right.
    pub const EVOL_R: u32 = 0x766;
    /// `0x768`: Core 1 External Input Volume Left.
    pub const AVOL_L: u32 = 0x768;
    /// `0x76A`: Core 1 External Input Volume Right.
    pub const AVOL_R: u32 = 0x76A;
}

/// Capacity of the fixed stereo output ring buffer in `i16` samples (2,048 stereo frames).
pub const SAMPLE_RING_CAPACITY: usize = 4096;

/// State of one SPU2 core (Core 0 or Core 1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Core {
    /// Raw 16-byte register block for each of the 24 voices (`+0x000..0x180`).
    /// Exact bitfield meanings are not documented in ps2tek (`docs/hw/spu2.md`).
    pub voice_regs: [[u16; 8]; VOICES_PER_CORE],
    /// Three 32-bit (H/L) halfword addresses (start, loop, next) per voice (`+0x1C0..0x2E0`).
    pub voice_addrs: [[u32; 3]; VOICES_PER_CORE],
    /// Key ON bitmask for voices 0–23 (`+0x190`).
    pub kon: u32,
    /// Key OFF bitmask for voices 0–23 (`+0x194`).
    pub koff: u32,
    /// Core attributes (`+0x19A`).
    pub attr: u16,
    /// Interrupt halfword address (`+0x19C` H / `+0x19E` L).
    pub irqa: u32,
    /// Normal DMA / FIFO transfer halfword address (`+0x1A8` H / `+0x1AA` L).
    pub tsa: u32,
    /// AutoDMA control/status (`+0x1B0`).
    pub adma_ctrl: u16,
    /// Voice end flags (`+0x340`).
    pub endx: u32,
    /// Status register (`+0x344`).
    pub statx: u16,
    /// Active `MEMIN` buffer being read by the mixer (`0` or `1`).
    pub adma_read_buf: u8,
    /// Sample index within the active `MEMIN` read buffer (`0..256`).
    pub adma_read_pos: u16,
    /// `MEMIN` buffer currently being filled by AutoDMA (`0` or `1`).
    pub adma_write_buf: u8,
    /// Halfword index within the current 512-halfword (1,024-byte) AutoDMA block (`0..512`).
    pub adma_write_pos: u16,
    /// Whether each of the two double buffers has been filled and is ready for playback.
    pub adma_buf_ready: [bool; 2],
    /// Valid sample count in each double buffer (supports partial blocks `< 1024` bytes,
    /// ps2tek "SPU2 AutoDMA").
    pub adma_buf_samples: [u16; 2],
}

state_struct!(Core {
    voice_regs,
    voice_addrs,
    kon,
    koff,
    attr,
    irqa,
    tsa,
    adma_ctrl,
    endx,
    statx,
    adma_read_buf,
    adma_read_pos,
    adma_write_buf,
    adma_write_pos,
    adma_buf_ready,
    adma_buf_samples,
});

impl Core {
    /// Returns whether AutoDMA write streaming is active for this core index (`0` or `1`).
    ///
    /// ps2tek ("SPU2 AutoDMA"): bit 0 controls Core 0 (no effect on Core 1); bit 1 controls Core 1
    /// (no effect on Core 0).
    #[must_use]
    pub const fn adma_write_active(&self, core_idx: usize) -> bool {
        let mask = if core_idx == 0 { adma_ctrl::CORE0_WRITE } else { adma_ctrl::CORE1_WRITE };
        (self.adma_ctrl & mask) != 0
    }

    /// Returns whether AutoDMA needs the IOP DMAC to fill its write buffer.
    #[must_use]
    pub const fn adma_needs_data(&self, core_idx: usize) -> bool {
        self.adma_write_active(core_idx) && !self.adma_buf_ready[(self.adma_write_buf & 1) as usize]
    }
}

/// SPU2's plain-data state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spu2 {
    /// The EE cycle SPU2 has caught up to.
    pub at: Cycle,
    /// Sound memory (2 MB when constructed via [`Spu2::new`]).
    pub ram: Vec<u8>,
    /// Core 0 and Core 1 states.
    pub cores: [Core; CORES],
    /// Global master volume left (`1F900760h`).
    pub mvol_l: u16,
    /// Global master volume right (`1F900762h`).
    pub mvol_r: u16,
    /// Global effect volume left (`1F900764h`).
    pub evol_l: u16,
    /// Global effect volume right (`1F900766h`).
    pub evol_r: u16,
    /// Core 1 external input volume left (`1F900768h`).
    pub avol_l: u16,
    /// Core 1 external input volume right (`1F90076Ah`).
    pub avol_r: u16,
    /// Whether SPU2 runs at PlayStation mode's 44.1 kHz (`true`) or PS2's 48 kHz (`false`).
    /// Note: ps2tek does not document which register bit switches this mode.
    pub ps1_mode: bool,
    /// Total sample periods processed in the active sample domain.
    pub samples_done: u64,
    /// Pending IOP interrupt lines (`Lines` raw bitmask).
    pub irq_lines: u32,
    /// Fixed-size interleaved stereo (`[L, R, ...]`) output ring buffer (no runtime allocation).
    pub sample_ring: [i16; SAMPLE_RING_CAPACITY],
    /// Read cursor in `sample_ring` (in `i16` elements, always even).
    pub sample_head: u16,
    /// Number of buffered `i16` elements in `sample_ring` (always even).
    pub sample_len: u16,
}

impl Default for Spu2 {
    fn default() -> Self {
        Self {
            at: 0,
            ram: Vec::new(),
            cores: [Core::default(), Core::default()],
            mvol_l: 0x3FFF,
            mvol_r: 0x3FFF,
            evol_l: 0,
            evol_r: 0,
            avol_l: 0,
            avol_r: 0,
            ps1_mode: false,
            samples_done: 0,
            irq_lines: 0,
            sample_ring: [0; SAMPLE_RING_CAPACITY],
            sample_head: 0,
            sample_len: 0,
        }
    }
}

state_struct!(Spu2 {
    at,
    ram,
    cores,
    mvol_l,
    mvol_r,
    evol_l,
    evol_r,
    avol_l,
    avol_r,
    ps1_mode,
    samples_done,
    irq_lines,
    sample_ring,
    sample_head,
    sample_len,
});

impl Spu2 {
    /// Creates an SPU2 instance with its full 2 MB sound memory pre-allocated.
    #[must_use]
    pub fn new() -> Self {
        Self { ram: vec![0; RAM_LEN], ..Self::default() }
    }

    /// Saves or loads SPU2's section.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| io.io(self));
        if io.loading() {
            self.normalize_after_load();
        }
    }

    /// Clamps loaded ring/ADMA indices and addresses so a damaged savestate cannot panic.
    fn normalize_after_load(&mut self) {
        self.sample_head = (usize::from(self.sample_head) % SAMPLE_RING_CAPACITY) as u16 & !1;
        self.sample_len = self.sample_len.min(SAMPLE_RING_CAPACITY as u16) & !1;
        for core in &mut self.cores {
            core.adma_read_buf &= 1;
            core.adma_read_pos = core.adma_read_pos.min((ADMA_BLOCK_SAMPLES - 1) as u16);
            core.adma_write_buf &= 1;
            core.adma_write_pos = core.adma_write_pos.min((ADMA_BLOCK_SAMPLES * 2 - 2) as u16) & !1;
            core.adma_buf_samples[0] = core.adma_buf_samples[0].min(ADMA_BLOCK_SAMPLES as u16);
            core.adma_buf_samples[1] = core.adma_buf_samples[1].min(ADMA_BLOCK_SAMPLES as u16);
            core.irqa &= RAM_HALFWORDS - 1;
            core.tsa &= RAM_HALFWORDS - 1;
        }
    }

    /// Returns the active sample clock domain (48 kHz in PS2 mode, 44.1 kHz in PS1 mode).
    #[must_use]
    pub const fn sample_domain(&self) -> Domain {
        if self.ps1_mode { SAMPLE_DOMAIN_PS1 } else { SAMPLE_DOMAIN }
    }

    /// Takes and clears any pending interrupt lines raised by SPU2.
    #[must_use]
    pub fn take_irqs(&mut self) -> Lines {
        let mut lines = Lines(self.irq_lines);
        let taken = lines.take();
        self.irq_lines = lines.0;
        Lines(taken)
    }

    /// Returns an [`IopDmaPeer`] adapter for `core` (`0` = IOP channel 4, `1` = IOP channel 7).
    pub fn core_dma(&mut self, core: usize) -> CoreDma<'_> {
        CoreDma { spu2: self, core: core.min(1) }
    }

    /// Drains up to `out.len()` interleaved stereo `i16` samples (`L, R, ...`) from the output
    /// ring buffer without allocating.
    pub fn drain_samples(&mut self, out: &mut [i16]) -> usize {
        let count = out.len().min(usize::from(self.sample_len)) & !1;
        for slot in out.iter_mut().take(count) {
            let idx = usize::from(self.sample_head);
            *slot = self.sample_ring[idx];
            self.sample_head = ((idx + 1) % SAMPLE_RING_CAPACITY) as u16;
            self.sample_len -= 1;
        }
        count
    }

    /// Raises [`IopIrq::Spu2`] if `halfword_addr` matches either core's `IRQA`.
    ///
    /// Note: `core.irqa != 0` is a temporary guard until `ATTR`'s IRQ-enable bit is settled from
    /// an approved document or test (`docs/hw/spu2.md`).
    fn check_irqa(&mut self, halfword_addr: u32) {
        let masked = halfword_addr & (RAM_HALFWORDS - 1);
        for core in &self.cores {
            if core.irqa != 0 && (core.irqa & (RAM_HALFWORDS - 1)) == masked {
                let mut lines = Lines(self.irq_lines);
                lines.raise_iop(IopIrq::Spu2);
                self.irq_lines = lines.0;
            }
        }
    }

    /// Reads one 16-bit halfword from sound RAM at halfword address `addr` and checks `IRQA`.
    pub fn read_ram16(&mut self, halfword_addr: u32) -> u16 {
        let masked = halfword_addr & (RAM_HALFWORDS - 1);
        self.check_irqa(masked);
        let byte_addr = (masked as usize) * 2;
        if byte_addr.checked_add(1).is_some_and(|end| end < self.ram.len()) {
            u16::from_le_bytes([self.ram[byte_addr], self.ram[byte_addr + 1]])
        } else {
            0
        }
    }

    /// Writes one 16-bit halfword to sound RAM at halfword address `addr` and checks `IRQA`.
    pub fn write_ram16(&mut self, halfword_addr: u32, value: u16) {
        let masked = halfword_addr & (RAM_HALFWORDS - 1);
        self.check_irqa(masked);
        let byte_addr = (masked as usize) * 2;
        if byte_addr.checked_add(1).is_some_and(|end| end < self.ram.len()) {
            let bytes = value.to_le_bytes();
            self.ram[byte_addr] = bytes[0];
            self.ram[byte_addr + 1] = bytes[1];
        }
    }

    fn push_stereo_sample(&mut self, left: i16, right: i16) {
        if usize::from(self.sample_len) + 2 > SAMPLE_RING_CAPACITY {
            // Drop oldest stereo frame if host has not drained the ring.
            self.sample_head = ((usize::from(self.sample_head) + 2) % SAMPLE_RING_CAPACITY) as u16;
            self.sample_len -= 2;
        }
        let tail =
            (usize::from(self.sample_head) + usize::from(self.sample_len)) % SAMPLE_RING_CAPACITY;
        self.sample_ring[tail] = left;
        self.sample_ring[(tail + 1) % SAMPLE_RING_CAPACITY] = right;
        self.sample_len += 2;
    }

    /// Advances SPU2 by one stereo sample period, mixing active AutoDMA streams.
    fn step_sample(&mut self) {
        let mut mix_l = 0i32;
        let mut mix_r = 0i32;

        for core_idx in 0..CORES {
            if !self.cores[core_idx].adma_write_active(core_idx) {
                continue;
            }
            let buf = usize::from(self.cores[core_idx].adma_read_buf & 1);
            if !self.cores[core_idx].adma_buf_ready[buf] {
                continue;
            }
            let pos = self.cores[core_idx].adma_read_pos;
            let limit = self.cores[core_idx].adma_buf_samples[buf];
            let (l_base, r_base) = memin::bases(core_idx, buf);
            if pos < limit {
                let l_sample = self.read_ram16(l_base + u32::from(pos)) as i16;
                let r_sample = self.read_ram16(r_base + u32::from(pos)) as i16;
                mix_l += i32::from(l_sample);
                mix_r += i32::from(r_sample);
            }
            let next_pos = pos + 1;
            if usize::from(next_pos) >= ADMA_BLOCK_SAMPLES {
                let core = &mut self.cores[core_idx];
                core.adma_read_pos = 0;
                core.adma_buf_ready[buf] = false;
                core.adma_buf_samples[buf] = 0;
                core.adma_read_buf = (buf as u8) ^ 1;
            } else {
                self.cores[core_idx].adma_read_pos = next_pos;
            }
        }

        let left = mix_l.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        let right = mix_r.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        self.push_stereo_sample(left, right);
        self.samples_done += 1;
    }

    /// Reads one 16-bit SPU2 register at `offset` from [`BASE`].
    fn read_reg16(&mut self, offset: u32) -> u16 {
        match offset {
            reg::MVOL_L => return self.mvol_l,
            reg::MVOL_R => return self.mvol_r,
            reg::EVOL_L => return self.evol_l,
            reg::EVOL_R => return self.evol_r,
            reg::AVOL_L => return self.avol_l,
            reg::AVOL_R => return self.avol_r,
            _ => {}
        }
        let core_idx = (offset / CORE_STRIDE) as usize;
        if core_idx >= CORES {
            return 0;
        }
        let local = offset % CORE_STRIDE;
        let core = &self.cores[core_idx];
        if local < reg::VOICE_REGS_END {
            let voice = (local / 16) as usize;
            let reg_idx = ((local % 16) / 2) as usize;
            return core.voice_regs[voice][reg_idx];
        }
        if (reg::VOICE_ADDRS_START..reg::VOICE_ADDRS_END).contains(&local) {
            let rel = local - reg::VOICE_ADDRS_START;
            let voice = (rel / 12) as usize;
            let slot = ((rel % 12) / 4) as usize;
            let is_low = (rel % 4) >= 2;
            let val = core.voice_addrs[voice][slot];
            return if is_low { val as u16 } else { (val >> 16) as u16 };
        }
        match local {
            reg::KON_LO => core.kon as u16,
            reg::KON_HI => (core.kon >> 16) as u16,
            reg::KOFF_LO => core.koff as u16,
            reg::KOFF_HI => (core.koff >> 16) as u16,
            reg::ATTR => core.attr,
            reg::IRQA_HI => (core.irqa >> 16) as u16,
            reg::IRQA_LO => core.irqa as u16,
            reg::TSA_HI => (core.tsa >> 16) as u16,
            reg::TSA_LO => core.tsa as u16,
            reg::DATA => {
                let addr = self.cores[core_idx].tsa;
                let val = self.read_ram16(addr);
                self.cores[core_idx].tsa = (addr + 1) & (RAM_HALFWORDS - 1);
                val
            }
            reg::ADMA_CTRL => core.adma_ctrl,
            reg::ENDX_LO => core.endx as u16,
            reg::ENDX_HI => (core.endx >> 16) as u16,
            reg::STATX => core.statx,
            _ => 0,
        }
    }

    /// Writes one 16-bit SPU2 register at `offset` from [`BASE`].
    fn write_reg16(&mut self, offset: u32, value: u16) {
        match offset {
            reg::MVOL_L => {
                self.mvol_l = value;
                return;
            }
            reg::MVOL_R => {
                self.mvol_r = value;
                return;
            }
            reg::EVOL_L => {
                self.evol_l = value;
                return;
            }
            reg::EVOL_R => {
                self.evol_r = value;
                return;
            }
            reg::AVOL_L => {
                self.avol_l = value;
                return;
            }
            reg::AVOL_R => {
                self.avol_r = value;
                return;
            }
            _ => {}
        }
        let core_idx = (offset / CORE_STRIDE) as usize;
        if core_idx >= CORES {
            return;
        }
        let local = offset % CORE_STRIDE;
        if local < reg::VOICE_REGS_END {
            let voice = (local / 16) as usize;
            let reg_idx = ((local % 16) / 2) as usize;
            self.cores[core_idx].voice_regs[voice][reg_idx] = value;
            return;
        }
        if (reg::VOICE_ADDRS_START..reg::VOICE_ADDRS_END).contains(&local) {
            let rel = local - reg::VOICE_ADDRS_START;
            let voice = (rel / 12) as usize;
            let slot = ((rel % 12) / 4) as usize;
            let is_low = (rel % 4) >= 2;
            let cur = self.cores[core_idx].voice_addrs[voice][slot];
            self.cores[core_idx].voice_addrs[voice][slot] = if is_low {
                (cur & 0xFFFF_0000) | u32::from(value)
            } else {
                (cur & 0x0000_FFFF) | (u32::from(value) << 16)
            };
            return;
        }
        match local {
            reg::KON_LO => {
                let c = &mut self.cores[core_idx];
                c.kon = (c.kon & 0x00FF_0000) | u32::from(value);
                c.endx &= !u32::from(value);
            }
            reg::KON_HI => {
                let hi = u32::from(value & 0x00FF) << 16;
                let c = &mut self.cores[core_idx];
                c.kon = (c.kon & 0x0000_FFFF) | hi;
                c.endx &= !hi;
            }
            reg::KOFF_LO => {
                let c = &mut self.cores[core_idx];
                c.koff = (c.koff & 0x00FF_0000) | u32::from(value);
            }
            reg::KOFF_HI => {
                let c = &mut self.cores[core_idx];
                c.koff = (c.koff & 0x0000_FFFF) | (u32::from(value & 0x00FF) << 16);
            }
            reg::ATTR => {
                self.cores[core_idx].attr = value;
            }
            reg::IRQA_HI => {
                let c = &mut self.cores[core_idx];
                c.irqa = ((c.irqa & 0x0000_FFFF) | (u32::from(value) << 16)) & (RAM_HALFWORDS - 1);
            }
            reg::IRQA_LO => {
                let c = &mut self.cores[core_idx];
                c.irqa = ((c.irqa & 0xFFFF_0000) | u32::from(value)) & (RAM_HALFWORDS - 1);
            }
            reg::TSA_HI => {
                let c = &mut self.cores[core_idx];
                c.tsa = ((c.tsa & 0x0000_FFFF) | (u32::from(value) << 16)) & (RAM_HALFWORDS - 1);
            }
            reg::TSA_LO => {
                let c = &mut self.cores[core_idx];
                c.tsa = ((c.tsa & 0xFFFF_0000) | u32::from(value)) & (RAM_HALFWORDS - 1);
            }
            reg::DATA => {
                let addr = self.cores[core_idx].tsa;
                self.write_ram16(addr, value);
                self.cores[core_idx].tsa = (addr + 1) & (RAM_HALFWORDS - 1);
            }
            reg::ADMA_CTRL => {
                let was_active = self.cores[core_idx].adma_write_active(core_idx);
                // ps2tek: bit 0 only affects Core 0; bit 1 only affects Core 1; bit 2 is read.
                let mask = if core_idx == 0 {
                    adma_ctrl::CORE0_WRITE | adma_ctrl::READ
                } else {
                    adma_ctrl::CORE1_WRITE | adma_ctrl::READ
                };
                self.cores[core_idx].adma_ctrl = value & mask;
                let now_active = self.cores[core_idx].adma_write_active(core_idx);
                if !was_active && now_active {
                    let c = &mut self.cores[core_idx];
                    c.adma_read_buf = 0;
                    c.adma_read_pos = 0;
                    c.adma_write_buf = 0;
                    c.adma_write_pos = 0;
                    c.adma_buf_ready = [false; 2];
                    c.adma_buf_samples = [0; 2];
                }
            }
            reg::ENDX_LO => {
                let c = &mut self.cores[core_idx];
                c.endx = (c.endx & 0x00FF_0000) | u32::from(value);
            }
            reg::ENDX_HI => {
                let c = &mut self.cores[core_idx];
                c.endx = (c.endx & 0x0000_FFFF) | (u32::from(value & 0x00FF) << 16);
            }
            reg::STATX => {
                self.cores[core_idx].statx = value;
            }
            _ => {}
        }
    }

    /// Writes `words` into the active AutoDMA double buffer for `core_idx`.
    ///
    /// ps2tek ("SPU2 AutoDMA"): a full block is 1,024 bytes (256 32-bit words = 512 halfwords):
    /// the first 512 bytes (256 halfwords) are left-channel samples and the next 512 bytes are
    /// right-channel samples. Partial blocks (< 1,024 bytes) partially fill the free buffer.
    fn adma_write_words(&mut self, core_idx: usize, words: &[u32]) -> usize {
        let mut moved = 0usize;
        for &word in words {
            let buf = usize::from(self.cores[core_idx].adma_write_buf & 1);
            if self.cores[core_idx].adma_buf_ready[buf] {
                break;
            }
            let (l_base, r_base) = memin::bases(core_idx, buf);
            let lo = word as u16;
            let hi = (word >> 16) as u16;
            for sample in [lo, hi] {
                let pos = usize::from(self.cores[core_idx].adma_write_pos);
                if pos >= ADMA_BLOCK_SAMPLES * 2 {
                    break;
                }
                let addr = if pos < ADMA_BLOCK_SAMPLES {
                    l_base + pos as u32
                } else {
                    r_base + (pos - ADMA_BLOCK_SAMPLES) as u32
                };
                self.write_ram16(addr, sample);
                self.cores[core_idx].adma_write_pos += 1;
            }
            moved += 1;
            if usize::from(self.cores[core_idx].adma_write_pos) >= ADMA_BLOCK_SAMPLES * 2 {
                let c = &mut self.cores[core_idx];
                c.adma_buf_ready[buf] = true;
                c.adma_buf_samples[buf] = ADMA_BLOCK_SAMPLES as u16;
                c.adma_write_pos = 0;
                c.adma_write_buf = (buf as u8) ^ 1;
            }
        }
        moved
    }

    /// Finalizes a partial AutoDMA transfer (< 1,024 bytes) when the DMA channel signals
    /// [`IopDmaPeer::end`].
    fn adma_end(&mut self, core_idx: usize) {
        let c = &mut self.cores[core_idx];
        let buf = usize::from(c.adma_write_buf & 1);
        if c.adma_write_pos > 0 && !c.adma_buf_ready[buf] {
            let halfwords = usize::from(c.adma_write_pos);
            let samples = halfwords.min(ADMA_BLOCK_SAMPLES) as u16;
            c.adma_buf_ready[buf] = true;
            c.adma_buf_samples[buf] = samples;
            c.adma_write_pos = 0;
            c.adma_write_buf = (buf as u8) ^ 1;
        }
    }
}

impl Timed for Spu2 {
    fn next_event(&self) -> Cycle {
        let mut earliest_samples: Option<u64> = None;
        for core_idx in 0..CORES {
            let c = &self.cores[core_idx];
            if !c.adma_write_active(core_idx) {
                continue;
            }
            let buf = usize::from(c.adma_read_buf & 1);
            if !c.adma_buf_ready[buf] {
                continue;
            }
            // If IRQA points into MEMIN (0x2000..0x2800), step one sample at a time so IRQA
            // fires on the exact sample; otherwise wake at the half-buffer flip boundary.
            let irqa_in_memin = self.cores.iter().any(|k| {
                let a = k.irqa & (RAM_HALFWORDS - 1);
                (memin::CORE0_LEFT_0..memin::CORE1_RIGHT_1 + ADMA_BLOCK_SAMPLES as u32).contains(&a)
            });
            let remaining = if irqa_in_memin {
                1u64
            } else {
                (ADMA_BLOCK_SAMPLES as u64).saturating_sub(u64::from(c.adma_read_pos)).max(1)
            };
            earliest_samples = Some(earliest_samples.map_or(remaining, |cur| cur.min(remaining)));
        }
        match earliest_samples {
            Some(delta) => self.sample_domain().ee_at(self.samples_done.saturating_add(delta)),
            None => NEVER,
        }
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        let target_samples = self.sample_domain().own_at(to);
        while self.samples_done < target_samples {
            self.step_sample();
        }
        self.at = to;
    }
}

impl Device for Spu2 {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.catch_up(now);
        let aligned = offset & !1;
        let word = self.read_reg16(aligned);
        let byte = if (offset & 1) == 0 { word as u8 } else { (word >> 8) as u8 };
        (byte, 0)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.catch_up(now);
        (self.read_reg16(offset), 0)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.catch_up(now);
        let lo = self.read_reg16(offset);
        let hi = self.read_reg16(offset.wrapping_add(2));
        (u32::from(lo) | (u32::from(hi) << 16), 0)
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
        let aligned = offset & !1;
        let is_data_reg =
            (aligned / CORE_STRIDE) < CORES as u32 && (aligned % CORE_STRIDE) == reg::DATA;
        if is_data_reg {
            // Avoid a side-effecting read of reg::DATA (which reads RAM and increments TSA).
            let word = if (offset & 1) == 0 { u16::from(value) } else { u16::from(value) << 8 };
            self.write_reg16(aligned, word);
            return 0;
        }
        let cur = self.read_reg16(aligned);
        let next = if (offset & 1) == 0 {
            (cur & 0xFF00) | u16::from(value)
        } else {
            (cur & 0x00FF) | (u16::from(value) << 8)
        };
        self.write_reg16(aligned, next);
        0
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg16(offset, value);
        0
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.catch_up(now);
        self.write_reg16(offset, value as u16);
        self.write_reg16(offset.wrapping_add(2), (value >> 16) as u16);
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

/// [`IopDmaPeer`] handle for one SPU2 core (Core 0 = IOP DMA channel 4, Core 1 = channel 7).
pub struct CoreDma<'a> {
    spu2: &'a mut Spu2,
    core: usize,
}

impl Spu2 {
    /// Non-mutating IOP-side DMA readiness snapshot for `core` (`0` or `1`).
    #[inline]
    #[must_use]
    pub fn core_dma_dreq_ready(&self, core: usize) -> bool {
        if self.cores[core].adma_write_active(core) {
            self.cores[core].adma_needs_data(core)
        } else {
            true
        }
    }
}

impl IopDmaPeer for CoreDma<'_> {
    fn dreq(&mut self, now: Cycle) -> bool {
        self.spu2.catch_up(now);
        if self.spu2.cores[self.core].adma_write_active(self.core) {
            self.spu2.cores[self.core].adma_needs_data(self.core)
        } else {
            // Normal SPU DMA is ready whenever ADMA is not occupying the channel.
            true
        }
    }

    fn transfer_words(&mut self, dir: Direction, data: &mut [u32], now: Cycle) -> usize {
        self.spu2.catch_up(now);
        if self.spu2.cores[self.core].adma_write_active(self.core) {
            // ps2tek: normal SPU DMA and AutoDMA cannot be active simultaneously.
            if dir == Direction::ToPeer {
                return self.spu2.adma_write_words(self.core, data);
            }
            return 0;
        }
        match dir {
            Direction::ToPeer => {
                for &word in data.iter() {
                    let addr0 = self.spu2.cores[self.core].tsa;
                    self.spu2.write_ram16(addr0, word as u16);
                    let addr1 = (addr0 + 1) & (RAM_HALFWORDS - 1);
                    self.spu2.write_ram16(addr1, (word >> 16) as u16);
                    self.spu2.cores[self.core].tsa = (addr1 + 1) & (RAM_HALFWORDS - 1);
                }
                data.len()
            }
            Direction::FromPeer => {
                for slot in data.iter_mut() {
                    let addr0 = self.spu2.cores[self.core].tsa;
                    let lo = self.spu2.read_ram16(addr0);
                    let addr1 = (addr0 + 1) & (RAM_HALFWORDS - 1);
                    let hi = self.spu2.read_ram16(addr1);
                    self.spu2.cores[self.core].tsa = (addr1 + 1) & (RAM_HALFWORDS - 1);
                    *slot = u32::from(lo) | (u32::from(hi) << 16);
                }
                data.len()
            }
        }
    }

    fn end(&mut self, now: Cycle) {
        self.spu2.catch_up(now);
        if self.spu2.cores[self.core].adma_write_active(self.core) {
            self.spu2.adma_end(self.core);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_types::clock::EE_HZ;
    use ps2_types::sched::lazy_matches_stepped;

    #[test]
    fn the_saved_layout_of_spu2_is_pinned() {
        let mut io = StateIo::probe();
        Spu2::default().state_section(&mut io);
        let core_shape = format!(
            "{vr}{va}4,4,2,4,4,2,4,2,1,2,1,2,1,1,2,2,",
            vr = "2,".repeat(VOICES_PER_CORE * 8),
            va = "4,".repeat(VOICES_PER_CORE * 3),
        );
        let expected = format!(
            "SPU2v1{{8,seq(1,){c}{c}2,2,2,2,2,2,1,8,4,{ring}2,2,}}",
            c = core_shape,
            ring = "2,".repeat(SAMPLE_RING_CAPACITY),
        );
        assert_eq!(io.shape(), expected);
    }

    #[test]
    fn a_second_has_48000_samples_and_44100_in_playstation_mode() {
        assert_eq!(SAMPLE_DOMAIN.own_at(EE_HZ), 48_000);
        assert_eq!(SAMPLE_DOMAIN_PS1.own_at(EE_HZ), 44_100);
    }

    #[test]
    fn normal_dma_writes_ram_and_triggers_irqa_interrupt() {
        let mut spu2 = Spu2::new();
        // Set Core 0 TSA = 0x01_0000 and IRQA = 0x01_0002.
        spu2.write16(reg::TSA_HI, 0x0001, 0);
        spu2.write16(reg::TSA_LO, 0x0000, 0);
        spu2.write16(reg::IRQA_HI, 0x0001, 0);
        spu2.write16(reg::IRQA_LO, 0x0002, 0);

        let mut payload = [0x2222_1111u32, 0x4444_3333u32];
        assert_eq!(spu2.core_dma(0).transfer_words(Direction::ToPeer, &mut payload, 0), 2);
        assert_eq!(spu2.take_irqs().0, 1 << (IopIrq::Spu2 as u32));

        // Read back via DMA FromPeer.
        spu2.write16(reg::TSA_HI, 0x0001, 0);
        spu2.write16(reg::TSA_LO, 0x0000, 0);
        let mut read_back = [0u32; 2];
        assert_eq!(spu2.core_dma(0).transfer_words(Direction::FromPeer, &mut read_back, 0), 2);
        assert_eq!(read_back, payload);
    }

    #[test]
    fn autodma_double_buffers_1024_byte_blocks_and_lazy_matches_stepped() {
        let mut spu2 = Spu2::new();
        // Core 0 bit 0 enables Core 0 ADMA; bit 0 has no effect on Core 1 (ps2tek).
        spu2.write16(CORE_STRIDE + reg::ADMA_CTRL, adma_ctrl::CORE0_WRITE, 0);
        assert!(!spu2.cores[1].adma_write_active(1));
        spu2.write16(reg::ADMA_CTRL, adma_ctrl::CORE0_WRITE, 0);
        assert!(spu2.cores[0].adma_write_active(0));
        assert!(spu2.core_dma(0).dreq(0));

        // Build one 1024-byte block (256 words): first 128 words = left (1000), next 128 = right (-1000).
        let mut block = [0u32; ADMA_BLOCK_SAMPLES];
        let l_pair = (1000i16 as u16 as u32) | ((1000i16 as u16 as u32) << 16);
        let r_pair = (-1000i16 as u16 as u32) | ((-1000i16 as u16 as u32) << 16);
        block[..128].fill(l_pair);
        block[128..].fill(r_pair);

        // Fill both double buffers (buf 0 and buf 1), then dreq drops until buf 0 finishes.
        assert_eq!(spu2.core_dma(0).transfer_words(Direction::ToPeer, &mut block, 0), 256);
        assert!(spu2.core_dma(0).dreq(0));
        assert_eq!(spu2.core_dma(0).transfer_words(Direction::ToPeer, &mut block, 0), 256);
        assert!(!spu2.core_dma(0).dreq(0));

        // Verify lazy_matches_stepped over 4 sample periods.
        assert!(lazy_matches_stepped(&spu2, 0, SAMPLE_DOMAIN.ee_at(4) + 50));

        // Advance through all 256 samples of buffer 0 -> buffer flips and dreq re-asserts!
        let flip_cycle = spu2.next_event();
        assert_eq!(flip_cycle, SAMPLE_DOMAIN.ee_at(ADMA_BLOCK_SAMPLES as u64));
        assert!(spu2.core_dma(0).dreq(flip_cycle));

        let mut drained = [0i16; 512];
        assert_eq!(spu2.drain_samples(&mut drained), 512);
        for frame in drained.as_chunks::<2>().0 {
            assert_eq!(*frame, [1000, -1000]);
        }
    }

    #[test]
    fn savestate_load_normalizes_out_of_range_indices_without_panicking() {
        let mut corrupt =
            Spu2 { sample_head: u16::MAX, sample_len: u16::MAX, ..Default::default() };
        corrupt.cores[0].adma_ctrl = adma_ctrl::CORE0_WRITE;
        corrupt.cores[0].adma_read_pos = u16::MAX;
        corrupt.cores[0].adma_write_pos = u16::MAX;
        corrupt.cores[0].adma_buf_ready = [true, false];
        corrupt.cores[0].adma_buf_samples = [9999, 9999];

        let mut save = StateIo::save();
        corrupt.state_section(&mut save);

        let mut loaded = Spu2::default();
        let mut load = StateIo::load(save.into_bytes());
        loaded.state_section(&mut load);
        assert!(load.failed().is_none());
        assert!(usize::from(loaded.sample_head) < SAMPLE_RING_CAPACITY);
        assert!(usize::from(loaded.sample_len) <= SAMPLE_RING_CAPACITY);
        assert!(usize::from(loaded.cores[0].adma_read_pos) < ADMA_BLOCK_SAMPLES);
        assert!(usize::from(loaded.cores[0].adma_write_pos) < ADMA_BLOCK_SAMPLES * 2);

        let mut out = [0i16; 8];
        let _ = loaded.drain_samples(&mut out);
        let t = SAMPLE_DOMAIN.ee_at(2);
        loaded.catch_up(t);
        let mut words = [0u32; 2];
        let _ = loaded.core_dma(0).transfer_words(Direction::ToPeer, &mut words, t);
    }

    #[test]
    fn mutated_savestate_round_trips_and_rejects_truncated_bytes() {
        let mut original = Spu2::new();
        original.at = 49_152;
        original.mvol_l = 0x2468;
        original.mvol_r = 0x1357;
        original.evol_l = 0x0ABC;
        original.evol_r = 0x0DEF;
        original.avol_l = 0x3210;
        original.avol_r = 0x210F;
        original.ps1_mode = true;
        original.samples_done = 1_234;

        // Mutate 2 MB sound RAM across start, middle, and end.
        original.ram[0..4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        original.ram[0x08_0000..0x08_0004].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        original.ram[RAM_LEN - 4..].copy_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE]);

        // Mutate core/voice registers, manual FIFO/DMA state, IRQA, and AutoDMA cursors.
        for (ci, core) in original.cores.iter_mut().enumerate() {
            for (v, regs) in core.voice_regs.iter_mut().enumerate() {
                for (r, slot) in regs.iter_mut().enumerate() {
                    *slot = ((ci as u16 + 1) << 12) | ((v as u16) << 4) | (r as u16);
                }
            }
            for (v, addrs) in core.voice_addrs.iter_mut().enumerate() {
                for (s, slot) in addrs.iter_mut().enumerate() {
                    *slot = (((ci as u32 + 1) << 16) | ((v as u32) << 4) | (s as u32))
                        & (RAM_HALFWORDS - 1);
                }
            }
            core.kon = 0x00A5_5A00 ^ (ci as u32 * 0x0011_1111);
            core.koff = 0x005A_A500 ^ (ci as u32 * 0x0022_2222);
            core.attr = 0xC031 ^ (ci as u16 * 0x0105);
            core.endx = 0x0033_CC11 ^ (ci as u32 * 0x000F_0F0F);
            core.statx = 0x0080 | (ci as u16);
        }

        // Configure IRQA + TSA on Core 0 and write through manual DATA register to trigger IRQA.
        original.write16(reg::IRQA_HI, 0x0002, original.at);
        original.write16(reg::IRQA_LO, 0x0004, original.at);
        original.write16(reg::TSA_HI, 0x0002, original.at);
        original.write16(reg::TSA_LO, 0x0003, original.at);
        original.write16(reg::DATA, 0x4321, original.at);
        original.write16(reg::DATA, 0x8765, original.at);
        assert_eq!(original.irq_lines, 1 << (IopIrq::Spu2 as u32));
        assert_eq!(original.cores[0].tsa, 0x0002_0005);

        // Configure Core 1 normal DMA address and transfer 2 words into sound RAM.
        let now = original.at;
        original.write16(CORE_STRIDE + reg::IRQA_HI, 0x0004, now);
        original.write16(CORE_STRIDE + reg::IRQA_LO, 0x0100, now);
        original.write16(CORE_STRIDE + reg::TSA_HI, 0x0003, now);
        original.write16(CORE_STRIDE + reg::TSA_LO, 0x0010, now);
        let mut dma_words = [0x1122_3344u32, 0x5566_7788u32];
        assert_eq!(original.core_dma(1).transfer_words(Direction::ToPeer, &mut dma_words, now), 2);

        // Populate non-default AutoDMA buffer/cursor state on both cores.
        original.cores[0].adma_ctrl = adma_ctrl::CORE0_WRITE;
        original.cores[0].adma_read_buf = 1;
        original.cores[0].adma_read_pos = 73;
        original.cores[0].adma_write_buf = 0;
        original.cores[0].adma_write_pos = 128;
        original.cores[0].adma_buf_ready = [false, true];
        original.cores[0].adma_buf_samples = [120, 256];

        original.cores[1].adma_ctrl = adma_ctrl::CORE1_WRITE;
        original.cores[1].adma_read_buf = 0;
        original.cores[1].adma_read_pos = 19;
        original.cores[1].adma_write_buf = 1;
        original.cores[1].adma_write_pos = 64;
        original.cores[1].adma_buf_ready = [true, false];
        original.cores[1].adma_buf_samples = [256, 96];

        // Populate non-default output sample ring state with non-zero head.
        original.sample_head = 14;
        original.sample_len = 24;
        for (i, slot) in original.sample_ring.iter_mut().enumerate() {
            *slot = ((i as i32 * 37) - 10_000) as i16;
        }

        let mut save = StateIo::save();
        original.state_section(&mut save);
        assert_eq!(save.failed(), None);
        let bytes = save.into_bytes();

        // Load into a differently mutated Spu2 instance and assert exact equality.
        let mut loaded = Spu2::new();
        loaded.at = 777;
        loaded.ram.fill(0xAA);
        loaded.mvol_l = 0x0001;
        loaded.mvol_r = 0x0002;
        loaded.ps1_mode = false;
        loaded.samples_done = 99_999;
        loaded.irq_lines = 0;
        loaded.sample_head = 6;
        loaded.sample_len = 4;
        loaded.sample_ring.fill(-555);
        loaded.cores[0].irqa = 0x0001_2345;
        loaded.cores[0].tsa = 0x0000_9999;
        loaded.cores[0].adma_read_pos = 5;
        loaded.cores[1].kon = 0x00FF_FFFF;

        let mut load = StateIo::load(bytes.clone());
        loaded.state_section(&mut load);
        assert_eq!(load.failed(), None);
        assert_eq!(loaded, original);

        // Truncated streams fail cleanly without panicking on subsequent operations.
        for cut in [0usize, 8, bytes.len() / 2, bytes.len() - 1] {
            let mut target = Spu2::new();
            let mut trunc_load = StateIo::load(bytes[..cut].to_vec());
            target.state_section(&mut trunc_load);
            assert!(trunc_load.failed().is_some(), "expected error for truncated length {cut}");
            let mut out = [0i16; 8];
            let _ = target.drain_samples(&mut out);
            let t = target.at + SAMPLE_DOMAIN.ee_at(2);
            target.catch_up(t);
            let mut words = [0u32; 2];
            let _ = target.core_dma(0).transfer_words(Direction::ToPeer, &mut words, t);
        }
    }
}
