//! The I/O processor: its R3000A CPU core ([`forge_r3000::Cpu`]), 2 MB RAM,
//! 13-channel DMA controller, 26-line interrupt controller, and six timers.
//!
//! It runs in its own clock domain ([`ps2_types::clock::Domain::IOP`] in PS2
//! mode at 36.864 MHz, [`ps2_types::clock::Domain::IOP_PS1`] in PlayStation
//! mode at 33.8688 MHz) and implements [`ps2_types::sched::Timed`] in slices
//! (`docs/architecture.md`). External peripherals (SIF, CDVD, SPU2, SIO2,
//! BIOS ROM) attach through [`IopPeripherals`] so `ps2-iop` depends only on
//! `ps2-types`, `forge-r3000`, and `forge-state`. The EE's view of IOP RAM at
//! [`ps2_types::map::Region::IopRam`] is exposed through [`IopRamDevice`].
//!
//! Hardware register maps and rules are from ps2tek ("Memory Map", "I/O Maps",
//! "IOP Interrupts", "IOP DMA", "IOP Timers", "BIOS Boot Process", and "BIOS
//! PlayStation Compatibility") and the MIPS I architecture manuals.
#![forbid(unsafe_code)]

pub mod dma;
pub mod intc;
pub mod timers;

pub use dma::Channel;
pub use timers::Timer;

use forge_r3000::{Bus, Cpu};
use forge_state::{StateIo, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device};
use ps2_types::clock::Domain;
use ps2_types::dma::{Direction, IopChannel};
use ps2_types::irq::IopIrq;
use ps2_types::sched::{NEVER, Timed};

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"IOP ";
/// The savestate section's version (`v2` adds the 1 KiB IOP scratchpad; `v1`
/// loads cleanly with zeroed scratchpad).
pub const VERSION: u32 = 2;

/// The I/O processor's RAM: 2 MB at `0000_0000h` (ps2tek, "Memory Map").
pub const RAM_LEN: usize = 2 << 20;
/// The I/O processor's 1 KB fast scratchpad at `1F80_0000h..=1F80_03FFh`
/// (inherited from the R3000A / PS1 memory map; accessed via KUSEG, KSEG0, and KSEG1).
pub const SCRATCHPAD_BASE: u32 = 0x1F80_0000;
/// Size of the I/O processor's scratchpad in bytes (1 KiB).
pub const SCRATCHPAD_LEN: usize = 1024;
/// The SIF's registers, as the I/O processor sees them (ps2tek, "Memory Map").
pub const SIF_BASE: u32 = 0x1D00_0000;
/// The I/O registers: 64 KB (ps2tek, "Memory Map").
pub const IO_BASE: u32 = 0x1F80_0000;
/// SPU2's registers: 1 KB per core (ps2tek, "Memory Map").
pub const SPU2_BASE: u32 = 0x1F90_0000;
/// The BIOS ROM: 4 MB, the same one that the EE sees (ps2tek, "Memory Map").
pub const ROM_BASE: u32 = 0x1FC0_0000;
/// The BIOS ROM's size in bytes: 4 MB (ps2tek, "Memory Map").
pub const ROM_LEN: usize = 4 << 20;
/// `I_STAT`, `I_MASK`, and `I_CTRL`, 4 bytes apart (ps2tek, "IOP Interrupts").
pub const INTC_BASE: u32 = 0x1F80_1070;

/// Guess for the IOP's `COP0.PRId` value in PS2 mode.
///
/// Not known: ps2tek ("BIOS Boot Process") states `PRid < 0x59` selects IOP
/// boot and ("BIOS PlayStation Compatibility") states `PRid < 0x0F` selects
/// PlayStation TBIN mode, placing PS2-mode IOP `PRId` in `0x0F..0x59` without
/// giving the exact revision byte. Reading `COP0.PRId` in a test program on
/// hardware would settle it.
pub const IOP_PRID_PS2: u32 = 0x0000_0010;

/// Default IOP execution slice length in EE cycles (4,096 IOP cycles in PS2 mode).
/// Hardware IRQs, IOP DMA DREQ, IOP timers, and EE SIF accesses still wake the IOP
/// at the exact cycle.
pub const DEFAULT_SLICE_EE_CYCLES: Cycle = 32_768;

/// Extra EE cycles charged when the EE accesses IOP RAM at `1C00_0000h`.
///
/// Not known: ps2tek gives no access cost for EE reads/writes to IOP RAM. A
/// hardware timing test would settle it.
pub const EE_IOP_RAM_COST: Cost = 0;

/// External devices attached to the I/O processor's bus and DMA channels.
///
/// The core (`ps2-core`) implements this trait to connect the SIF, CDVD,
/// SPU2, SIO2, and the shared 4 MB BIOS ROM without coupling `ps2-iop` to
/// those crates.
pub trait IopPeripherals {
    /// Reads a byte from the shared 4 MB BIOS ROM (`offset` in `0..ROM_LEN`).
    fn read_rom8(&mut self, _offset: u32) -> u8 {
        0
    }

    /// Reads a 16-bit little-endian halfword from the shared 4 MB BIOS ROM.
    fn read_rom16(&mut self, offset: u32) -> u16 {
        u16::from_le_bytes([self.read_rom8(offset), self.read_rom8(offset + 1)])
    }

    /// Reads a 32-bit little-endian word from the shared 4 MB BIOS ROM.
    fn read_rom32(&mut self, offset: u32) -> u32 {
        u32::from_le_bytes([
            self.read_rom8(offset),
            self.read_rom8(offset + 1),
            self.read_rom8(offset + 2),
            self.read_rom8(offset + 3),
        ])
    }

    /// Reads an 8-bit external MMIO register at physical address `phys_addr`.
    fn read8(&mut self, _phys_addr: u32, _now: Cycle) -> u8 {
        0
    }

    /// Reads a 16-bit external MMIO register at physical address `phys_addr`.
    fn read16(&mut self, _phys_addr: u32, _now: Cycle) -> u16 {
        0
    }

    /// Reads a 32-bit external MMIO register at physical address `phys_addr`.
    fn read32(&mut self, _phys_addr: u32, _now: Cycle) -> u32 {
        0
    }

    /// Writes an 8-bit external MMIO register at physical address `phys_addr`.
    fn write8(&mut self, _phys_addr: u32, _value: u8, _now: Cycle) {}

    /// Writes a 16-bit external MMIO register at physical address `phys_addr`.
    fn write16(&mut self, _phys_addr: u32, _value: u16, _now: Cycle) {}

    /// Writes a 32-bit external MMIO register at physical address `phys_addr`.
    fn write32(&mut self, _phys_addr: u32, _value: u32, _now: Cycle) {}

    /// Zero-cost hook notified when the IOP CPU reads `bytes` of data (never
    /// instruction fetches) from IOP RAM or BIOS ROM at `phys_addr`.
    #[inline(always)]
    fn on_data_read(&mut self, _phys_addr: u32, _bytes: u8) {}

    /// Returns `true` when [`Self::on_data_read`] is actively observing RAM/ROM reads.
    #[inline(always)]
    fn has_data_read_hook(&self) -> bool {
        false
    }

    /// Polls whether the DMA peer on `channel` is asserting DREQ at `now`.
    fn dma_dreq(&mut self, _channel: IopChannel, _now: Cycle) -> bool {
        false
    }

    /// Transfers up to `data.len()` 32-bit words with the DMA peer on `channel`.
    fn dma_transfer_words(
        &mut self,
        _channel: IopChannel,
        _dir: Direction,
        _data: &mut [u32],
        _now: Cycle,
    ) -> usize {
        0
    }

    /// Notifies the DMA peer on `channel` that its transfer has ended.
    fn dma_end(&mut self, _channel: IopChannel, _now: Cycle) {}
}

/// Stand-in [`IopPeripherals`] with no attached external devices.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoPeripherals;

impl IopPeripherals for NoPeripherals {}

/// Extended R3000A bus view exposed to an [`IopCpuRunner`] (such as a JIT)
/// for direct 2 MiB IOP RAM and 1 KiB scratchpad access plus DMA/EE RAM
/// dirty-page tracking.
pub trait IopJitBus: Bus {
    /// Mutable slice of the 2 MiB IOP Main RAM.
    fn ram_mut(&mut self) -> &mut [u8];

    /// Mutable reference to the 1 KiB IOP scratchpad (`0x1F80_0000..=0x1F80_03FF`).
    fn scratchpad_mut(&mut self) -> &mut [u8; SCRATCHPAD_LEN];

    /// Returns `true` when an external data-read observer is attached and RAM
    /// loads must fall back to [`Bus::read8`]/`read16`/`read32`.
    fn has_data_read_hook(&self) -> bool;

    /// Returns and clears the 512-bit dirty 4 KiB RAM page bitmap written by
    /// IOP DMA, EE `IopRamDevice`, resets, or savestate loads.
    fn take_dirty_ram_pages(&mut self) -> [u64; 8];
}

/// Pluggable R3000A execution backend for [`Iop::catch_up_with_runner`].
pub trait IopCpuRunner {
    /// Runs `cpu` on `bus` until `cpu.cycles >= target_cycle` (or `bus.next_event()`).
    fn run_until<B: IopJitBus>(&mut self, cpu: &mut Cpu, bus: &mut B, target_cycle: u64);
}

struct InterpRunner;

impl IopCpuRunner for InterpRunner {
    #[inline]
    fn run_until<B: IopJitBus>(&mut self, cpu: &mut Cpu, bus: &mut B, target_cycle: u64) {
        cpu.run_until(bus, target_cycle);
    }
}

/// Marks the 4 KiB IOP RAM page containing `offset` as dirty for JIT code invalidation.
#[inline(always)]
fn mark_dirty_page(dirty: &mut [u64; 8], offset: usize) {
    let page = (offset >> 12) & 511;
    dirty[page >> 6] |= 1u64 << (page & 63);
}

/// The I/O processor's complete state: CPU core, 2 MB RAM, INTC, 13-channel
/// DMAC, and six timers.
#[derive(Clone, Debug)]
pub struct Iop {
    /// The EE cycle the I/O processor has caught up to.
    pub at: u64,
    /// The IOP cycle the timers and DMA controller have caught up to.
    pub iop_cycle: u64,
    /// Whether the IOP is running in PlayStation compatibility mode
    /// (`33.8688 MHz` instead of `36.864 MHz`).
    pub ps1_mode: bool,
    /// Whether video line timing is PAL (`18,872` EE cycles/line) rather than
    /// NTSC (`18,740` EE cycles/line), for Timers 1 and 3 HBLANK input.
    pub pal: bool,
    /// MIPS R3000A processor core (`forge-r3000`).
    pub cpu: Cpu,
    /// 2 MB IOP RAM.
    pub ram: Vec<u8>,
    /// 1 KB IOP scratchpad (`0x1F80_0000..=0x1F80_03FF`).
    pub scratchpad: [u8; SCRATCHPAD_LEN],
    /// `I_STAT` (`1F80_1070h`).
    pub i_stat: u32,
    /// `I_MASK` (`1F80_1074h`).
    pub i_mask: u32,
    /// `I_CTRL` (`1F80_1078h`).
    pub i_ctrl: u32,
    /// Lines raised since the controller last took them ([`ps2_types::irq::Lines`]).
    pub raised: u32,
    /// The 13 DMA channels, by number.
    pub channels: [Channel; 13],
    /// `DPCR`, `DICR`, `DPCR2`, `DICR2`, `DMACEN`, and `DMACINTEN`.
    pub dma_control: [u32; 6],
    /// Previous `DICR.31` state for rising-edge `IopIrq::Dma` detection.
    pub dma_irq_prev: bool,
    /// The six timers (0..=2 are 16-bit, 3..=5 are 32-bit).
    pub timers: [Timer; 6],
    /// Non-serialized 512-bit bitmap of 4 KiB IOP RAM pages modified externally
    /// (by IOP DMA, EE writes, reset, or savestate load) since the last JIT sync.
    pub dirty_ram_pages: [u64; 8],
}

impl PartialEq for Iop {
    fn eq(&self, other: &Self) -> bool {
        self.at == other.at
            && self.iop_cycle == other.iop_cycle
            && self.ps1_mode == other.ps1_mode
            && self.pal == other.pal
            && self.cpu == other.cpu
            && self.ram == other.ram
            && self.scratchpad == other.scratchpad
            && self.i_stat == other.i_stat
            && self.i_mask == other.i_mask
            && self.i_ctrl == other.i_ctrl
            && self.raised == other.raised
            && self.channels == other.channels
            && self.dma_control == other.dma_control
            && self.dma_irq_prev == other.dma_irq_prev
            && self.timers == other.timers
    }
}

impl Eq for Iop {}

state_struct!(Iop {
    at,
    iop_cycle,
    ps1_mode,
    pal,
    cpu,
    ram,
    scratchpad,
    i_stat,
    i_mask,
    i_ctrl,
    raised,
    channels,
    dma_control,
    dma_irq_prev,
    timers,
} skip { dirty_ram_pages });

impl Default for Iop {
    fn default() -> Self {
        Self::new()
    }
}

impl Iop {
    /// Creates a freshly reset IOP in PS2 mode (`36.864 MHz`, 2 MB zeroed RAM).
    #[must_use]
    pub fn new() -> Self {
        Self {
            at: 0,
            iop_cycle: 0,
            ps1_mode: false,
            pal: false,
            cpu: Cpu::with_prid(IOP_PRID_PS2),
            ram: vec![0; RAM_LEN],
            scratchpad: [0; SCRATCHPAD_LEN],
            i_stat: 0,
            i_mask: 0,
            i_ctrl: 0,
            raised: 0,
            channels: [Channel::default(); 13],
            dma_control: dma::reset_control(false),
            dma_irq_prev: false,
            timers: [Timer::default(); 6],
            dirty_ram_pages: [u64::MAX; 8],
        }
    }

    /// Resets the IOP into PS2 mode (`ps1_mode = false`) or PlayStation mode
    /// (`ps1_mode = true`), preserving the PAL/NTSC video timing setting.
    pub fn reset(&mut self, ps1_mode: bool) {
        self.at = 0;
        self.iop_cycle = 0;
        self.ps1_mode = ps1_mode;
        self.cpu.set_prid(if ps1_mode { forge_r3000::cop0::PRID_DEFAULT } else { IOP_PRID_PS2 });
        self.cpu.reset();
        if self.ram.len() != RAM_LEN {
            self.ram.resize(RAM_LEN, 0);
        }
        self.ram.fill(0);
        self.scratchpad.fill(0);
        self.i_stat = 0;
        self.i_mask = 0;
        self.i_ctrl = 0;
        self.raised = 0;
        self.channels = [Channel::default(); 13];
        self.dma_control = dma::reset_control(ps1_mode);
        self.dma_irq_prev = false;
        self.timers = [Timer::default(); 6];
        self.dirty_ram_pages = [u64::MAX; 8];
    }

    /// Returns the active clock [`Domain`] (`Domain::IOP` or `Domain::IOP_PS1`).
    #[inline]
    #[must_use]
    pub const fn domain(&self) -> Domain {
        if self.ps1_mode { Domain::IOP_PS1 } else { Domain::IOP }
    }

    /// Raises an external [`IopIrq`] line to be latched into `I_STAT`.
    #[inline]
    pub const fn raise_irq(&mut self, line: IopIrq) {
        self.raised |= 1 << (line as u32);
    }

    /// Returns `true` when an unmasked interrupt is active and `I_CTRL.0 == 1`.
    #[inline]
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        intc::irq_pending(self.i_stat | self.raised, self.i_mask, self.i_ctrl)
    }

    /// Reads a 32-bit little-endian word from IOP RAM at byte offset `offset`.
    #[inline]
    #[must_use]
    pub fn read_ram32(&self, offset: u32) -> u32 {
        let a = (offset as usize) & (RAM_LEN - 4);
        u32::from_le_bytes([self.ram[a], self.ram[a + 1], self.ram[a + 2], self.ram[a + 3]])
    }

    /// Writes a 32-bit little-endian word to IOP RAM at byte offset `offset`.
    #[inline]
    pub fn write_ram32(&mut self, offset: u32, value: u32) {
        let a = (offset as usize) & (RAM_LEN - 4);
        self.ram[a..a + 4].copy_from_slice(&value.to_le_bytes());
        mark_dirty_page(&mut self.dirty_ram_pages, a);
    }

    /// Reads a 32-bit little-endian word from the 1 KB IOP scratchpad at `offset`.
    #[inline]
    #[must_use]
    pub fn read_scratchpad32(&self, offset: u32) -> u32 {
        let a = (offset as usize) & (SCRATCHPAD_LEN - 4);
        u32::from_le_bytes([
            self.scratchpad[a],
            self.scratchpad[a + 1],
            self.scratchpad[a + 2],
            self.scratchpad[a + 3],
        ])
    }

    /// Writes a 32-bit little-endian word to the 1 KB IOP scratchpad at `offset`.
    #[inline]
    pub fn write_scratchpad32(&mut self, offset: u32, value: u32) {
        let a = (offset as usize) & (SCRATCHPAD_LEN - 4);
        self.scratchpad[a..a + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// Returns the Emotion Engine's [`Device`] view of IOP RAM
    /// ([`ps2_types::map::Region::IopRam`] at `1C00_0000h`) with no external
    /// peripherals attached (for standalone tests).
    pub fn ram_device(&mut self) -> IopRamDevice<'_> {
        IopRamDevice { iop: self, periph: None }
    }

    /// Returns the Emotion Engine's [`Device`] view of IOP RAM
    /// ([`ps2_types::map::Region::IopRam`] at `1C00_0000h`) that catches the
    /// IOP up with `periph` attached before reading or writing RAM.
    pub fn ram_device_with<'a, P: IopPeripherals>(
        &'a mut self,
        periph: &'a mut P,
    ) -> IopRamDevice<'a, P> {
        IopRamDevice { iop: self, periph: Some(periph) }
    }

    /// Saves or loads the I/O processor's section (`v2` current; `v1` loads with
    /// zeroed scratchpad), validating lengths and indices on load so a damaged
    /// state can never panic.
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, version| match version {
            VERSION => io.io(self),
            1 => {
                io.io(&mut self.at);
                io.io(&mut self.iop_cycle);
                io.io(&mut self.ps1_mode);
                io.io(&mut self.pal);
                io.io(&mut self.cpu);
                io.io(&mut self.ram);
                self.scratchpad.fill(0);
                io.io(&mut self.i_stat);
                io.io(&mut self.i_mask);
                io.io(&mut self.i_ctrl);
                io.io(&mut self.raised);
                io.io(&mut self.channels);
                io.io(&mut self.dma_control);
                io.io(&mut self.dma_irq_prev);
                io.io(&mut self.timers);
            }
            _ => io.fail(format!("unsupported IOP section version {version}")),
        });
        if io.loading() && io.failed().is_none() {
            self.dirty_ram_pages = [u64::MAX; 8];
            if self.ram.len() != RAM_LEN {
                io.fail("IOP RAM length mismatch");
                self.ram.resize(RAM_LEN, 0);
            }
            for ch in &mut self.channels {
                if ch.header_len > 4 || ch.header_pos > ch.header_len {
                    io.fail("IOP DMA header state out of range");
                    ch.header_pos = 0;
                    ch.header_len = 0;
                }
            }
        }
    }

    /// Earliest IOP cycle at which any timer can raise an interrupt, or `u64::MAX`.
    #[must_use]
    pub fn next_timer_event_iop(&self) -> u64 {
        let mut earliest = u64::MAX;
        for (idx, timer) in self.timers.iter().enumerate() {
            let ev = timer.next_event_iop(idx, self.iop_cycle, self.ps1_mode, self.pal);
            if ev < earliest {
                earliest = ev;
            }
        }
        earliest
    }

    /// Earliest IOP cycle at which any unmasked external IRQ, timer, or ready DMA
    /// channel needs service.
    #[inline]
    #[must_use]
    fn next_hw_event_iop_with(&self, dreq: impl FnMut(IopChannel) -> bool) -> u64 {
        if (self.raised & self.i_mask) != 0 && (self.i_ctrl & 1) != 0 {
            // Advance by 1 IOP cycle (8 EE cycles) so `to > self.at` holds and
            // `catch_up_with_runner` latches and clears `self.raised`.
            return self.iop_cycle.saturating_add(1);
        }
        let mut earliest = self.next_timer_event_iop();
        if dma::any_channel_ready(&self.channels, &self.dma_control, dreq) {
            // Wake the EE in 256-word IOP DMA bursts (2048 EE cycles) instead of every
            // 1 word (8 EE cycles); EE SIF/DMA accesses still catch up IOP immediately.
            earliest = earliest.min(self.iop_cycle.saturating_add(256 * dma::CYCLES_PER_WORD));
        }
        earliest
    }

    /// Earliest EE cycle at which an IOP timer, ready DMA channel (queried via
    /// `dreq`), or the IOP slice expires.
    #[inline]
    #[must_use]
    pub fn next_event_with_dreq(&self, dreq: impl FnMut(IopChannel) -> bool) -> Cycle {
        let domain = self.domain();
        let next_hw_iop = self.next_hw_event_iop_with(dreq);
        let hw_ee = if next_hw_iop == u64::MAX || next_hw_iop > u64::MAX / domain.ee {
            NEVER
        } else {
            domain.ee_at(next_hw_iop)
        };
        let slice_ee = self.at.saturating_add(DEFAULT_SLICE_EE_CYCLES);
        hw_ee.min(slice_ee)
    }

    /// Earliest IOP cycle at which any timer or active DMA channel needs service.
    #[must_use]
    fn next_hw_event_iop(&self, dma_stalled: bool) -> u64 {
        let mut earliest = self.next_timer_event_iop();
        if !dma_stalled && dma::any_channel_active(&self.channels, &self.dma_control) {
            earliest = earliest.min(self.iop_cycle.saturating_add(dma::CYCLES_PER_WORD));
        }
        earliest
    }

    /// Catches the IOP (CPU, timers, INTC, and DMA) up to EE cycle `to` with
    /// external peripherals attached using the built-in R3000A interpreter.
    pub fn catch_up_with(&mut self, to: Cycle, periph: &mut impl IopPeripherals) {
        self.catch_up_with_runner(to, periph, &mut InterpRunner);
    }

    /// Catches the IOP (CPU, timers, INTC, and DMA) up to EE cycle `to` with
    /// external peripherals attached, executing the R3000A CPU via `runner`.
    pub fn catch_up_with_runner(
        &mut self,
        to: Cycle,
        periph: &mut impl IopPeripherals,
        runner: &mut impl IopCpuRunner,
    ) {
        if to <= self.at {
            return;
        }
        intc::latch_raised(&mut self.i_stat, &mut self.raised);
        let domain = self.domain();
        let target_iop = domain.own_at(to);
        let mut dma_stalled = false;

        if target_iop > self.iop_cycle || target_iop > self.cpu.cycles {
            loop {
                let timer_ev = self.next_timer_event_iop();
                let next_hw = if dma_stalled {
                    timer_ev
                } else {
                    let ee_now = domain.ee_at(self.iop_cycle);
                    if dma::any_channel_ready(&self.channels, &self.dma_control, |ch| {
                        periph.dma_dreq(ch, ee_now)
                    }) {
                        timer_ev.min(self.iop_cycle.saturating_add(64 * dma::CYCLES_PER_WORD))
                    } else {
                        dma_stalled = true;
                        timer_ev
                    }
                };
                let step_target = target_iop.min(next_hw);

                if self.cpu.cycles < step_target {
                    let cached_timer_ev = timer_ev;
                    let Self {
                        cpu,
                        ram,
                        scratchpad,
                        i_stat,
                        i_mask,
                        i_ctrl,
                        raised,
                        channels,
                        dma_control,
                        dma_irq_prev,
                        timers,
                        iop_cycle,
                        ps1_mode,
                        pal,
                        dirty_ram_pages,
                        ..
                    } = self;
                    let timer_cycle = *iop_cycle;
                    let mut bus = IopBusView {
                        ram,
                        scratchpad,
                        i_stat,
                        i_mask,
                        i_ctrl,
                        raised,
                        channels,
                        dma_control,
                        dma_irq_prev,
                        timers,
                        iop_cycle,
                        timer_cycle,
                        ps1_mode: *ps1_mode,
                        pal: *pal,
                        dma_stalled: &mut dma_stalled,
                        cached_timer_ev,
                        dirty_ram_pages,
                        periph,
                    };
                    runner.run_until(cpu, &mut bus, step_target);
                    bus.flush_timers();
                }

                let hw_target = self.cpu.cycles.min(target_iop);
                advance_hw_to(
                    hw_target,
                    &mut self.iop_cycle,
                    self.ps1_mode,
                    self.pal,
                    &mut self.timers,
                    &mut self.i_stat,
                    &mut self.raised,
                    &mut self.channels,
                    &mut self.dma_control,
                    &mut self.dma_irq_prev,
                    &mut self.ram,
                    &mut self.dirty_ram_pages,
                    &mut dma_stalled,
                    periph,
                );

                if self.iop_cycle >= target_iop && self.cpu.cycles >= target_iop {
                    break;
                }
            }
        }

        self.at = to;
    }

    /// Steps IOP DMA and timers up to EE cycle `to` without executing CPU
    /// instructions (useful for isolated timer/DMA/SIF tests).
    pub fn catch_up_hw_only(&mut self, to: Cycle, periph: &mut impl IopPeripherals) {
        if to <= self.at {
            return;
        }
        intc::latch_raised(&mut self.i_stat, &mut self.raised);
        let target_iop = self.domain().own_at(to);
        let mut dma_stalled = false;
        advance_hw_to(
            target_iop,
            &mut self.iop_cycle,
            self.ps1_mode,
            self.pal,
            &mut self.timers,
            &mut self.i_stat,
            &mut self.raised,
            &mut self.channels,
            &mut self.dma_control,
            &mut self.dma_irq_prev,
            &mut self.ram,
            &mut self.dirty_ram_pages,
            &mut dma_stalled,
            periph,
        );
        self.cpu.cycles = self.cpu.cycles.max(self.iop_cycle);
        self.at = to;
    }
}

impl Timed for Iop {
    fn next_event(&self) -> Cycle {
        let domain = self.domain();
        let next_hw_iop = self.next_hw_event_iop(false);
        let hw_ee = if next_hw_iop == u64::MAX || next_hw_iop > u64::MAX / domain.ee {
            NEVER
        } else {
            domain.ee_at(next_hw_iop)
        };
        let slice_ee = self.at.saturating_add(DEFAULT_SLICE_EE_CYCLES);
        hw_ee.min(slice_ee)
    }

    fn catch_up(&mut self, to: Cycle) {
        self.catch_up_with(to, &mut NoPeripherals);
    }
}

/// Advances IOP timers and active DMA channels from `*iop_cycle` to `target_iop`.
#[allow(clippy::too_many_arguments)]
fn advance_hw_to<P: IopPeripherals>(
    target_iop: u64,
    iop_cycle: &mut u64,
    ps1_mode: bool,
    pal: bool,
    timers: &mut [Timer; 6],
    i_stat: &mut u32,
    raised: &mut u32,
    channels: &mut [Channel; 13],
    dma_control: &mut [u32; 6],
    dma_irq_prev: &mut bool,
    ram: &mut [u8],
    dirty_ram_pages: &mut [u64; 8],
    dma_stalled: &mut bool,
    periph: &mut P,
) {
    intc::latch_raised(i_stat, raised);
    if target_iop <= *iop_cycle {
        return;
    }
    let delta = target_iop - *iop_cycle;
    *iop_cycle = target_iop;

    for (idx, timer) in timers.iter_mut().enumerate() {
        if timer.advance(idx, delta, ps1_mode, pal) {
            intc::raise_line(i_stat, timers::TIMER_IRQS[idx]);
        }
    }

    if !*dma_stalled {
        let domain = if ps1_mode { Domain::IOP_PS1 } else { Domain::IOP };
        let ee_now = domain.ee_at(target_iop);
        if dma::any_channel_ready(channels, dma_control, |ch| periph.dma_dreq(ch, ee_now)) {
            let word_budget = delta / dma::CYCLES_PER_WORD;
            if word_budget > 0 {
                let outcome = dma::step_dma(
                    channels,
                    dma_control,
                    dma_irq_prev,
                    ram,
                    dirty_ram_pages,
                    periph,
                    ee_now,
                    word_budget,
                );
                if outcome.raise_irq {
                    intc::raise_line(i_stat, IopIrq::Dma);
                }
                if !outcome.progressed && dma::any_channel_active(channels, dma_control) {
                    *dma_stalled = true;
                }
            }
        } else {
            *dma_stalled = true;
        }
    }
}

/// Decodes an internal IOP MMIO address (`1F80_1070h..=1F80_157Fh`).
#[derive(Clone, Copy)]
enum InternalReg {
    Intc(u32),
    DmaChannel(usize, u32),
    DmaControl(usize),
    Timer(usize, u32),
}

#[inline]
const fn decode_internal(phys_addr: u32) -> Option<InternalReg> {
    let aligned = phys_addr & !3;
    match aligned {
        0x1F80_1070..=0x1F80_1078 => Some(InternalReg::Intc(aligned - INTC_BASE)),
        0x1F80_1080..=0x1F80_10EC => {
            let off = aligned - 0x1F80_1080;
            Some(InternalReg::DmaChannel((off >> 4) as usize, off & 0xF))
        }
        0x1F80_10F0 => Some(InternalReg::DmaControl(dma::IDX_DPCR)),
        0x1F80_10F4 => Some(InternalReg::DmaControl(dma::IDX_DICR)),
        0x1F80_1100..=0x1F80_112C => {
            let off = aligned - 0x1F80_1100;
            Some(InternalReg::Timer((off >> 4) as usize, off & 0xF))
        }
        0x1F80_1480..=0x1F80_14AC => {
            let off = aligned - 0x1F80_1480;
            Some(InternalReg::Timer(3 + (off >> 4) as usize, off & 0xF))
        }
        0x1F80_1500..=0x1F80_155C => {
            let off = aligned - 0x1F80_1500;
            Some(InternalReg::DmaChannel(7 + (off >> 4) as usize, off & 0xF))
        }
        0x1F80_1570 => Some(InternalReg::DmaControl(dma::IDX_DPCR2)),
        0x1F80_1574 => Some(InternalReg::DmaControl(dma::IDX_DICR2)),
        0x1F80_1578 => Some(InternalReg::DmaControl(dma::IDX_DMACEN)),
        0x1F80_157C => Some(InternalReg::DmaControl(dma::IDX_DMACINTEN)),
        _ => None,
    }
}

/// Disjoint borrow of [`Iop`]'s memory, INTC, DMA, timers, and peripherals for
/// [`forge_r3000::Cpu::run_until`].
struct IopBusView<'a, P: IopPeripherals> {
    ram: &'a mut [u8],
    scratchpad: &'a mut [u8; SCRATCHPAD_LEN],
    i_stat: &'a mut u32,
    i_mask: &'a mut u32,
    i_ctrl: &'a mut u32,
    raised: &'a mut u32,
    channels: &'a mut [Channel; 13],
    dma_control: &'a mut [u32; 6],
    dma_irq_prev: &'a mut bool,
    timers: &'a mut [Timer; 6],
    iop_cycle: &'a mut u64,
    timer_cycle: u64,
    ps1_mode: bool,
    pal: bool,
    dma_stalled: &'a mut bool,
    cached_timer_ev: u64,
    dirty_ram_pages: &'a mut [u64; 8],
    periph: &'a mut P,
}

impl<P: IopPeripherals> IopBusView<'_, P> {
    #[inline]
    fn ee_now(&self) -> Cycle {
        let domain = if self.ps1_mode { Domain::IOP_PS1 } else { Domain::IOP };
        domain.ee_at(*self.iop_cycle)
    }

    #[inline]
    fn flush_timers(&mut self) {
        let target = *self.iop_cycle;
        if target > self.timer_cycle {
            let delta = target - self.timer_cycle;
            self.timer_cycle = target;
            for (idx, timer) in self.timers.iter_mut().enumerate() {
                if timer.advance(idx, delta, self.ps1_mode, self.pal) {
                    intc::raise_line(self.i_stat, timers::TIMER_IRQS[idx]);
                }
            }
            if target >= self.cached_timer_ev {
                self.refresh_cached_timer_ev();
            }
        }
    }

    fn write_internal_subword(&mut self, reg: InternalReg, shift: u32, value: u32, mask: u32) {
        if matches!(reg, InternalReg::Timer(..) | InternalReg::Intc(..)) {
            self.flush_timers();
        }
        let lane_val = (value & mask) << shift;
        let lane_mask = mask << shift;
        match reg {
            // `I_STAT` is write-0-to-clear: fill unwritten lanes with 1s so
            // subword writes only acknowledge bits in the written lane.
            InternalReg::Intc(intc::OFFSET_I_STAT) => {
                self.write_internal32(reg, (!lane_mask) | lane_val);
            }
            InternalReg::Timer(idx, 0x0) => {
                let current = self.timers[idx].count;
                self.write_internal32(reg, (current & !lane_mask) | lane_val);
            }
            InternalReg::Timer(idx, 0x8) => {
                let current = self.timers[idx].target;
                self.write_internal32(reg, (current & !lane_mask) | lane_val);
            }
            // `I_CTRL` clears on read and timer `mode` clears status flags on
            // read: write directly without a read-modify-write.
            InternalReg::Intc(intc::OFFSET_I_CTRL) | InternalReg::Timer(_, _) => {
                self.write_internal32(reg, lane_val);
            }
            InternalReg::DmaControl(dma::IDX_DICR) => {
                let keep = self.dma_control[dma::IDX_DICR]
                    & !(dma::DICR_FLAGS_MASK | dma::DICR_BUS_ERR)
                    & !lane_mask;
                self.write_internal32(reg, keep | lane_val);
            }
            InternalReg::DmaControl(dma::IDX_DICR2) => {
                let keep = self.dma_control[dma::IDX_DICR2] & !dma::DICR2_FLAGS_MASK & !lane_mask;
                self.write_internal32(reg, keep | lane_val);
            }
            _ => {
                let current = self.read_internal32(reg);
                self.write_internal32(reg, (current & !lane_mask) | lane_val);
            }
        }
    }

    fn read_internal32(&mut self, reg: InternalReg) -> u32 {
        match reg {
            InternalReg::Intc(off) => {
                self.flush_timers();
                intc::read32(*self.i_stat, *self.i_mask, self.i_ctrl, off)
            }
            InternalReg::DmaChannel(idx, off) => self.channels[idx].read32(off),
            InternalReg::DmaControl(idx) => self.dma_control[idx],
            InternalReg::Timer(idx, off) => {
                self.flush_timers();
                self.timers[idx].read32(idx, off)
            }
        }
    }

    fn write_internal32(&mut self, reg: InternalReg, value: u32) {
        match reg {
            InternalReg::Intc(off) => {
                self.flush_timers();
                intc::write32(self.i_stat, self.i_mask, self.i_ctrl, off, value);
            }
            InternalReg::DmaChannel(idx, off) => {
                self.channels[idx].write32(off, value);
                *self.dma_stalled = false;
            }
            InternalReg::DmaControl(idx) => {
                let raise = match idx {
                    dma::IDX_DPCR | dma::IDX_DPCR2 => {
                        self.dma_control[idx] = value;
                        false
                    }
                    dma::IDX_DICR => dma::write_dicr(self.dma_control, self.dma_irq_prev, value),
                    dma::IDX_DICR2 => dma::write_dicr2(self.dma_control, self.dma_irq_prev, value),
                    dma::IDX_DMACEN => {
                        dma::write_dmacen(self.dma_control, value);
                        false
                    }
                    dma::IDX_DMACINTEN => {
                        dma::write_dmacinten(self.dma_control, self.dma_irq_prev, value)
                    }
                    _ => false,
                };
                if raise {
                    intc::raise_line(self.i_stat, IopIrq::Dma);
                }
                *self.dma_stalled = false;
            }
            InternalReg::Timer(idx, off) => {
                self.flush_timers();
                self.timers[idx].write32(idx, off, value);
                self.refresh_cached_timer_ev();
            }
        }
    }

    fn refresh_cached_timer_ev(&mut self) {
        let mut earliest = u64::MAX;
        for (idx, timer) in self.timers.iter().enumerate() {
            let ev = timer.next_event_iop(idx, *self.iop_cycle, self.ps1_mode, self.pal);
            if ev < earliest {
                earliest = ev;
            }
        }
        self.cached_timer_ev = earliest;
    }
}

impl<P: IopPeripherals> Bus for IopBusView<'_, P> {
    #[inline(always)]
    fn ram_mask(&self) -> u32 {
        (RAM_LEN - 1) as u32
    }

    #[inline(always)]
    fn ram_region_end(&self) -> u32 {
        RAM_LEN as u32
    }

    #[inline(always)]
    fn is_scratchpad(&self, phys_addr: u32) -> bool {
        (SCRATCHPAD_BASE..SCRATCHPAD_BASE + SCRATCHPAD_LEN as u32).contains(&phys_addr)
    }

    #[inline(always)]
    fn is_bios_rom(&self, phys_addr: u32) -> bool {
        (ROM_BASE..ROM_BASE + ROM_LEN as u32).contains(&phys_addr)
    }

    #[inline(always)]
    fn is_mmio(&self, phys_addr: u32) -> bool {
        phys_addr >= 0x1000_0000 && !self.is_bios_rom(phys_addr) && !self.is_scratchpad(phys_addr)
    }

    #[inline(always)]
    fn fetch32(&mut self, phys_addr: u32) -> u32 {
        if phys_addr < RAM_LEN as u32 {
            self.ram_read32(phys_addr)
        } else if self.is_bios_rom(phys_addr) {
            self.periph.read_rom32(phys_addr - ROM_BASE)
        } else {
            self.read32(phys_addr)
        }
    }

    #[inline(always)]
    fn ram_read8(&mut self, phys_addr: u32) -> u8 {
        self.ram[(phys_addr as usize) & (RAM_LEN - 1)]
    }

    #[inline(always)]
    fn ram_read16(&mut self, phys_addr: u32) -> u16 {
        let a = (phys_addr as usize) & (RAM_LEN - 2);
        u16::from_le_bytes([self.ram[a], self.ram[a + 1]])
    }

    #[inline(always)]
    fn ram_read32(&mut self, phys_addr: u32) -> u32 {
        let a = (phys_addr as usize) & (RAM_LEN - 4);
        u32::from_le_bytes([self.ram[a], self.ram[a + 1], self.ram[a + 2], self.ram[a + 3]])
    }

    #[inline(always)]
    fn ram_write8(&mut self, phys_addr: u32, value: u8) {
        self.ram[(phys_addr as usize) & (RAM_LEN - 1)] = value;
    }

    #[inline(always)]
    fn ram_write16(&mut self, phys_addr: u32, value: u16) {
        let a = (phys_addr as usize) & (RAM_LEN - 2);
        self.ram[a..a + 2].copy_from_slice(&value.to_le_bytes());
    }

    #[inline(always)]
    fn ram_write32(&mut self, phys_addr: u32, value: u32) {
        let a = (phys_addr as usize) & (RAM_LEN - 4);
        self.ram[a..a + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[inline(always)]
    fn scratchpad_read8(&mut self, phys_addr: u32) -> u8 {
        self.scratchpad[(phys_addr as usize) & (SCRATCHPAD_LEN - 1)]
    }

    #[inline(always)]
    fn scratchpad_read16(&mut self, phys_addr: u32) -> u16 {
        let a = (phys_addr as usize) & (SCRATCHPAD_LEN - 2);
        u16::from_le_bytes([self.scratchpad[a], self.scratchpad[a + 1]])
    }

    #[inline(always)]
    fn scratchpad_read32(&mut self, phys_addr: u32) -> u32 {
        let a = (phys_addr as usize) & (SCRATCHPAD_LEN - 4);
        u32::from_le_bytes([
            self.scratchpad[a],
            self.scratchpad[a + 1],
            self.scratchpad[a + 2],
            self.scratchpad[a + 3],
        ])
    }

    #[inline(always)]
    fn scratchpad_write8(&mut self, phys_addr: u32, value: u8) {
        self.scratchpad[(phys_addr as usize) & (SCRATCHPAD_LEN - 1)] = value;
    }

    #[inline(always)]
    fn scratchpad_write16(&mut self, phys_addr: u32, value: u16) {
        let a = (phys_addr as usize) & (SCRATCHPAD_LEN - 2);
        self.scratchpad[a..a + 2].copy_from_slice(&value.to_le_bytes());
    }

    #[inline(always)]
    fn scratchpad_write32(&mut self, phys_addr: u32, value: u32) {
        let a = (phys_addr as usize) & (SCRATCHPAD_LEN - 4);
        self.scratchpad[a..a + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn read8(&mut self, phys_addr: u32) -> u8 {
        if phys_addr < RAM_LEN as u32 {
            self.periph.on_data_read(phys_addr, 1);
            return self.ram_read8(phys_addr);
        }
        if self.is_scratchpad(phys_addr) {
            return self.scratchpad_read8(phys_addr);
        }
        if self.is_bios_rom(phys_addr) {
            self.periph.on_data_read(phys_addr, 1);
            return self.periph.read_rom8(phys_addr - ROM_BASE);
        }
        if let Some(reg) = decode_internal(phys_addr) {
            let word = self.read_internal32(reg);
            return ((word >> ((phys_addr & 3) * 8)) & 0xFF) as u8;
        }
        let now = self.ee_now();
        self.periph.read8(phys_addr, now)
    }

    fn read16(&mut self, phys_addr: u32) -> u16 {
        if phys_addr < RAM_LEN as u32 {
            self.periph.on_data_read(phys_addr, 2);
            return self.ram_read16(phys_addr);
        }
        if self.is_scratchpad(phys_addr) {
            return self.scratchpad_read16(phys_addr);
        }
        if self.is_bios_rom(phys_addr) {
            self.periph.on_data_read(phys_addr, 2);
            return self.periph.read_rom16(phys_addr - ROM_BASE);
        }
        if let Some(reg) = decode_internal(phys_addr) {
            let word = self.read_internal32(reg);
            return ((word >> ((phys_addr & 2) * 8)) & 0xFFFF) as u16;
        }
        let now = self.ee_now();
        self.periph.read16(phys_addr, now)
    }

    fn read32(&mut self, phys_addr: u32) -> u32 {
        if phys_addr < RAM_LEN as u32 {
            self.periph.on_data_read(phys_addr, 4);
            return self.ram_read32(phys_addr);
        }
        if self.is_scratchpad(phys_addr) {
            return self.scratchpad_read32(phys_addr);
        }
        if self.is_bios_rom(phys_addr) {
            self.periph.on_data_read(phys_addr, 4);
            return self.periph.read_rom32(phys_addr - ROM_BASE);
        }
        if let Some(reg) = decode_internal(phys_addr) {
            return self.read_internal32(reg);
        }
        let now = self.ee_now();
        self.periph.read32(phys_addr, now)
    }

    fn write8(&mut self, phys_addr: u32, value: u8) {
        if phys_addr < RAM_LEN as u32 {
            self.ram_write8(phys_addr, value);
            return;
        }
        if self.is_scratchpad(phys_addr) {
            self.scratchpad_write8(phys_addr, value);
            return;
        }
        if self.is_bios_rom(phys_addr) {
            return;
        }
        if let Some(reg) = decode_internal(phys_addr) {
            self.write_internal_subword(reg, (phys_addr & 3) * 8, u32::from(value), 0xFF);
            return;
        }
        let now = self.ee_now();
        self.periph.write8(phys_addr, value, now);
        *self.dma_stalled = false;
    }

    fn write16(&mut self, phys_addr: u32, value: u16) {
        if phys_addr < RAM_LEN as u32 {
            self.ram_write16(phys_addr, value);
            return;
        }
        if self.is_scratchpad(phys_addr) {
            self.scratchpad_write16(phys_addr, value);
            return;
        }
        if self.is_bios_rom(phys_addr) {
            return;
        }
        if let Some(reg) = decode_internal(phys_addr) {
            self.write_internal_subword(reg, (phys_addr & 2) * 8, u32::from(value), 0xFFFF);
            return;
        }
        let now = self.ee_now();
        self.periph.write16(phys_addr, value, now);
        *self.dma_stalled = false;
    }

    fn write32(&mut self, phys_addr: u32, value: u32) {
        if phys_addr < RAM_LEN as u32 {
            self.ram_write32(phys_addr, value);
            return;
        }
        if self.is_scratchpad(phys_addr) {
            self.scratchpad_write32(phys_addr, value);
            return;
        }
        if self.is_bios_rom(phys_addr) {
            return;
        }
        if let Some(reg) = decode_internal(phys_addr) {
            self.write_internal32(reg, value);
            return;
        }
        let now = self.ee_now();
        self.periph.write32(phys_addr, value, now);
        *self.dma_stalled = false;
    }

    #[inline]
    fn irq_pending(&self) -> bool {
        intc::irq_pending(*self.i_stat, *self.i_mask, *self.i_ctrl)
    }

    #[inline(always)]
    fn next_event(&self) -> u64 {
        let mut earliest = self.cached_timer_ev;
        if !*self.dma_stalled && dma::any_channel_active(self.channels, self.dma_control) {
            earliest = earliest.min(self.iop_cycle.saturating_add(64 * dma::CYCLES_PER_WORD));
        }
        earliest
    }

    fn set_cycle(&mut self, cycle: u64) {
        intc::latch_raised(self.i_stat, self.raised);
        if cycle <= *self.iop_cycle {
            return;
        }
        let delta = cycle - *self.iop_cycle;
        *self.iop_cycle = cycle;
        if cycle >= self.cached_timer_ev {
            self.flush_timers();
        }
        if !*self.dma_stalled {
            let domain = if self.ps1_mode { Domain::IOP_PS1 } else { Domain::IOP };
            let ee_now = domain.ee_at(cycle);
            if dma::any_channel_ready(self.channels, self.dma_control, |ch| {
                self.periph.dma_dreq(ch, ee_now)
            }) {
                let word_budget = delta / dma::CYCLES_PER_WORD;
                if word_budget > 0 {
                    let outcome = dma::step_dma(
                        self.channels,
                        self.dma_control,
                        self.dma_irq_prev,
                        self.ram,
                        self.dirty_ram_pages,
                        self.periph,
                        ee_now,
                        word_budget,
                    );
                    if outcome.raise_irq {
                        intc::raise_line(self.i_stat, IopIrq::Dma);
                    }
                    if !outcome.progressed
                        && dma::any_channel_active(self.channels, self.dma_control)
                    {
                        *self.dma_stalled = true;
                    }
                }
            } else {
                *self.dma_stalled = true;
            }
        }
    }
}

impl<P: IopPeripherals> IopJitBus for IopBusView<'_, P> {
    #[inline(always)]
    fn ram_mut(&mut self) -> &mut [u8] {
        self.ram
    }

    #[inline(always)]
    fn scratchpad_mut(&mut self) -> &mut [u8; SCRATCHPAD_LEN] {
        self.scratchpad
    }

    #[inline(always)]
    fn has_data_read_hook(&self) -> bool {
        self.periph.has_data_read_hook()
    }

    #[inline(always)]
    fn take_dirty_ram_pages(&mut self) -> [u64; 8] {
        let dirty = *self.dirty_ram_pages;
        *self.dirty_ram_pages = [0; 8];
        dirty
    }
}

/// The Emotion Engine's [`Device`] view of IOP RAM
/// ([`ps2_types::map::Region::IopRam`], 2 MB at `1C00_0000h`).
pub struct IopRamDevice<'a, P: IopPeripherals = NoPeripherals> {
    /// The underlying I/O processor.
    pub iop: &'a mut Iop,
    periph: Option<&'a mut P>,
}

impl<P: IopPeripherals> IopRamDevice<'_, P> {
    #[inline]
    fn catch_up(&mut self, now: Cycle) {
        if let Some(periph) = self.periph.as_deref_mut() {
            self.iop.catch_up_with(now, periph);
        } else {
            self.iop.catch_up(now);
        }
    }
}

impl<P: IopPeripherals> Device for IopRamDevice<'_, P> {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.catch_up(now);
        let val = self.iop.ram.get(offset as usize).copied().unwrap_or(0);
        (val, EE_IOP_RAM_COST)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.catch_up(now);
        let a = offset as usize;
        let val = a
            .checked_add(2)
            .and_then(|end| self.iop.ram.get(a..end))
            .map_or(0, |s| u16::from_le_bytes([s[0], s[1]]));
        (val, EE_IOP_RAM_COST)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.catch_up(now);
        let a = offset as usize;
        let val = a
            .checked_add(4)
            .and_then(|end| self.iop.ram.get(a..end))
            .map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
        (val, EE_IOP_RAM_COST)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        self.catch_up(now);
        let a = offset as usize;
        let val = a
            .checked_add(8)
            .and_then(|end| self.iop.ram.get(a..end))
            .map_or(0, |s| u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]));
        (val, EE_IOP_RAM_COST)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        self.catch_up(now);
        let a = offset as usize;
        let val = a.checked_add(16).and_then(|end| self.iop.ram.get(a..end)).map_or(0, |s| {
            let mut buf = [0u8; 16];
            buf.copy_from_slice(s);
            u128::from_le_bytes(buf)
        });
        (val, EE_IOP_RAM_COST)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.catch_up(now);
        let a = offset as usize;
        if let Some(slot) = self.iop.ram.get_mut(a) {
            *slot = value;
            mark_dirty_page(&mut self.iop.dirty_ram_pages, a);
        }
        EE_IOP_RAM_COST
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.catch_up(now);
        let a = offset as usize;
        if let Some(slice) = a.checked_add(2).and_then(|end| self.iop.ram.get_mut(a..end)) {
            slice.copy_from_slice(&value.to_le_bytes());
            mark_dirty_page(&mut self.iop.dirty_ram_pages, a);
        }
        EE_IOP_RAM_COST
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.catch_up(now);
        let a = offset as usize;
        if let Some(slice) = a.checked_add(4).and_then(|end| self.iop.ram.get_mut(a..end)) {
            slice.copy_from_slice(&value.to_le_bytes());
            mark_dirty_page(&mut self.iop.dirty_ram_pages, a);
        }
        EE_IOP_RAM_COST
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.catch_up(now);
        let a = offset as usize;
        if let Some(slice) = a.checked_add(8).and_then(|end| self.iop.ram.get_mut(a..end)) {
            slice.copy_from_slice(&value.to_le_bytes());
            mark_dirty_page(&mut self.iop.dirty_ram_pages, a);
        }
        EE_IOP_RAM_COST
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.catch_up(now);
        let a = offset as usize;
        if let Some(slice) = a.checked_add(16).and_then(|end| self.iop.ram.get_mut(a..end)) {
            slice.copy_from_slice(&value.to_le_bytes());
            mark_dirty_page(&mut self.iop.dirty_ram_pages, a);
        }
        EE_IOP_RAM_COST
    }
}

#[cfg(test)]
mod tests {
    use ps2_types::sched::lazy_matches_stepped;

    use super::*;

    #[test]
    fn the_saved_layout_of_the_iop_is_pinned() {
        let mut io = StateIo::probe();
        Iop::default().state_section(&mut io);
        let cpu_shape = format!(
            "{}1,1,1,4,4,4,8,{}{}4,8,",
            "4,".repeat(34),
            "4,".repeat(11),
            "4,1,4,4,4,4,".repeat(forge_r3000::icache::ICACHE_LINES),
        );
        let channel_shape = format!("{}1,1,1,1,1,", "4,".repeat(9));
        let expected = format!(
            "IOP v2{{8,8,1,1,{cpu_shape}seq(1,){}{}{}{}1,{}}}",
            "1,".repeat(SCRATCHPAD_LEN),
            "4,".repeat(4),
            channel_shape.repeat(13),
            "4,".repeat(6),
            "4,".repeat(6 * 4),
        );
        assert_eq!(io.shape(), expected);
    }

    #[test]
    fn iop_savestate_round_trips_and_rejects_bad_ram_length() {
        let mut iop = Iop::new();
        iop.write_ram32(0x100, 0xCAFE_BABE);
        iop.i_stat = 0x10;
        iop.i_mask = 0x18;
        iop.i_ctrl = 1;
        iop.timers[3].write32(3, 0x8, 123_456);
        iop.timers[3].write32(3, 0x4, timers::MODE_CMP_IRQ | timers::MODE_ZERO_RETURN);

        let mut save = StateIo::save();
        iop.state_section(&mut save);
        let bytes = save.into_bytes();

        let mut loaded = Iop::new();
        let mut load = StateIo::load(bytes);
        loaded.state_section(&mut load);
        assert!(load.failed().is_none());
        assert_eq!(loaded, iop);

        // A state saved with a truncated RAM buffer fails validation on load.
        let mut bad_src = Iop::new();
        bad_src.ram.truncate(16);
        let mut bad_save = StateIo::save();
        bad_src.state_section(&mut bad_save);
        let mut bad_dst = Iop::new();
        let mut bad_load = StateIo::load(bad_save.into_bytes());
        bad_dst.state_section(&mut bad_load);
        assert!(bad_load.failed().is_some());
        assert_eq!(bad_dst.ram.len(), RAM_LEN);
    }

    #[test]
    fn intc_acknowledges_zero_bits_and_clears_i_ctrl_on_read() {
        let mut i_stat = 0u32;
        let mut i_mask = 0u32;
        let mut i_ctrl = 0u32;

        intc::raise_line(&mut i_stat, IopIrq::Timer0);
        intc::raise_line(&mut i_stat, IopIrq::Dma);
        intc::write32(&mut i_stat, &mut i_mask, &mut i_ctrl, intc::OFFSET_I_MASK, 1 << 4);
        assert!(!intc::irq_pending(i_stat, i_mask, i_ctrl));

        intc::write32(&mut i_stat, &mut i_mask, &mut i_ctrl, intc::OFFSET_I_CTRL, 1);
        assert!(intc::irq_pending(i_stat, i_mask, i_ctrl));

        // Reading I_CTRL returns old bit 0 (1) and clears it, disabling IRQs.
        assert_eq!(intc::read32(i_stat, i_mask, &mut i_ctrl, intc::OFFSET_I_CTRL), 1);
        assert_eq!(i_ctrl, 0);
        assert!(!intc::irq_pending(i_stat, i_mask, i_ctrl));

        // Writing I_STAT clears bits that are 0 and keeps bits that are 1.
        intc::write32(&mut i_stat, &mut i_mask, &mut i_ctrl, intc::OFFSET_I_STAT, !(1 << 4));
        assert_eq!(i_stat, 1 << (IopIrq::Dma as u32));
    }

    #[test]
    fn timers_16bit_and_32bit_compare_overflow_prescalers_and_lazy_match_stepped() {
        let mut iop = Iop::new();
        // Put a harmless infinite NOP loop in RAM at 0x8000_0100.
        iop.write_ram32(0x100, 0x0800_0040); // j 0x0000_0100
        iop.write_ram32(0x104, 0x0000_0000); // nop
        iop.cpu.icache.control = 1 << 11;
        iop.cpu.set_pc(0x8000_0100);

        // Timer 0 (16-bit): sysclock, compare at 50, zero-return, repeat pulse IRQ.
        iop.timers[0].write32(0, 0x8, 50);
        iop.timers[0].write32(
            0,
            0x4,
            timers::MODE_ZERO_RETURN | timers::MODE_CMP_IRQ | timers::MODE_REPEAT,
        );

        // Timer 2 (16-bit): /8 prescaler, compare at 10, one-shot IRQ.
        iop.timers[2].write32(2, 0x8, 10);
        iop.timers[2].write32(2, 0x4, timers::MODE_T2_PRESCALE | timers::MODE_CMP_IRQ);

        // Timer 4 (32-bit): /16 prescaler, compare at 20, LEVL toggle repeat IRQ.
        iop.timers[4].write32(4, 0x8, 20);
        iop.timers[4].write32(
            4,
            0x4,
            (2 << timers::MODE_T45_PRESCALE_SHIFT)
                | timers::MODE_ZERO_RETURN
                | timers::MODE_CMP_IRQ
                | timers::MODE_REPEAT
                | timers::MODE_LEVL,
        );

        // Verify lazy catch-up matches single-EE-cycle stepping bit-for-bit.
        assert!(lazy_matches_stepped(&iop, 0, 8 * 400));

        // Verify expected interrupt bits and timer states after 400 IOP cycles (3200 EE cycles).
        iop.catch_up(8 * 400);
        assert_ne!(iop.i_stat & (1 << (IopIrq::Timer0 as u32)), 0);
        assert_ne!(iop.i_stat & (1 << (IopIrq::Timer2 as u32)), 0);
        assert_ne!(iop.i_stat & (1 << (IopIrq::Timer4 as u32)), 0);
        // Timer 2 was one-shot: bit 10 (MODE_IRQ_EN) cleared after firing at tick 10 (80 IOP cycles).
        assert_eq!(iop.timers[2].mode & timers::MODE_IRQ_EN, 0);
        assert_eq!(iop.timers[2].count, 50); // 400 / 8 = 50 ticks
        // Reading mode clears bits 11 and 12.
        let m0 = iop.timers[0].read32(0, 0x4);
        assert_ne!(m0 & timers::MODE_CMP_FLAG, 0);
        assert_eq!(iop.timers[0].mode & (timers::MODE_CMP_FLAG | timers::MODE_OVF_FLAG), 0);
    }

    #[test]
    fn dma_otc_and_bus_error_work_and_lazy_matches_stepped() {
        let mut iop = Iop::new();
        // Idle CPU loop in RAM.
        iop.write_ram32(0x100, 0x0800_0040); // j 0x0000_0100
        iop.write_ram32(0x104, 0x0000_0000); // nop
        iop.cpu.icache.control = 1 << 11;
        iop.cpu.set_pc(0x8000_0100);

        // Enable OTC channel 6 in DPCR (bit 6*4+3 = bit 27) and IRQ mask in DICR.
        iop.dma_control[dma::IDX_DPCR] |= 1 << 27;
        dma::write_dicr(
            &mut iop.dma_control,
            &mut iop.dma_irq_prev,
            dma::DICR_MASTER_EN | (1 << (16 + 6)),
        );
        // Write 4-entry ordering table descending from 0x100C.
        iop.channels[6].write32(0x0, 0x0000_100C);
        iop.channels[6].write32(0x4, 4);
        iop.channels[6].write32(0x8, dma::CHCR_DECR | dma::CHCR_START | dma::CHCR_FORCE);

        assert!(lazy_matches_stepped(&iop, 0, 8 * 64));

        iop.catch_up(8 * 64);
        assert!(!iop.channels[6].is_busy());
        assert_eq!(iop.read_ram32(0x100C), 0x0000_1008);
        assert_eq!(iop.read_ram32(0x1008), 0x0000_1004);
        assert_eq!(iop.read_ram32(0x1004), 0x0000_1000);
        assert_eq!(iop.read_ram32(0x1000), 0x00FF_FFFF);
        assert_ne!(iop.dma_control[dma::IDX_DICR] & (1 << (24 + 6)), 0);
        assert_ne!(iop.dma_control[dma::IDX_DICR] & dma::DICR_MASTER_FLAG, 0);
        assert_ne!(iop.i_stat & (1 << (IopIrq::Dma as u32)), 0);

        // Bus error: address outside 2 MB RAM sets DICR.15 and DICR.31.
        iop.channels[6].write32(0x0, 0x0030_0000);
        iop.channels[6].write32(0x4, 1);
        iop.channels[6].write32(0x8, dma::CHCR_DECR | dma::CHCR_START | dma::CHCR_FORCE);
        iop.catch_up(8 * 128);
        assert!(!iop.channels[6].is_busy());
        assert_ne!(iop.dma_control[dma::IDX_DICR] & dma::DICR_BUS_ERR, 0);
        assert_ne!(iop.dma_control[dma::IDX_DICR] & dma::DICR_MASTER_FLAG, 0);
    }

    #[test]
    fn iop_cpu_executes_program_and_takes_timer_interrupt() {
        let mut iop = Iop::new();
        // Handler at 0x8000_0080: write 0x5A5A to RAM[0x200] and loop.
        let handler: &[u32] = &[
            0x3408_5A5A, // ori  $t0, $0, 0x5A5A
            0xAC08_0200, // sw   $t0, 0x0200($0)
            0x0800_0022, // j    0x0000_0088
            0x0000_0000, // nop
        ];
        for (i, &w) in handler.iter().enumerate() {
            iop.write_ram32(0x0080 + (i as u32) * 4, w);
        }

        // Main program at 0x8000_0100: enable I_MASK.Timer0, I_CTRL=1, configure
        // Timer 0 compare=20 with IRQ, then spin waiting for interrupt.
        let main: &[u32] = &[
            0x3C01_BF80, // lui   $1, 0xBF80
            0x2402_0010, // addiu $2, $0, 0x10     (IopIrq::Timer0 = bit 4)
            0xAC22_1074, // sw    $2, 0x1074($1)   (I_MASK)
            0x2402_0001, // addiu $2, $0, 1
            0xAC22_1078, // sw    $2, 0x1078($1)   (I_CTRL = 1)
            0x2402_0014, // addiu $2, $0, 20
            0xAC22_1108, // sw    $2, 0x1108($1)   (Timer 0 target = 20)
            0x2402_0018, // addiu $2, $0, 0x18     (ZERO_RETURN | CMP_IRQ)
            0xAC22_1104, // sw    $2, 0x1104($1)   (Timer 0 mode)
            0x0800_0049, // j     0x0000_0124      (spin)
            0x0000_0000, // nop
        ];
        for (i, &w) in main.iter().enumerate() {
            iop.write_ram32(0x0100 + (i as u32) * 4, w);
        }

        // Enable IM2 (bit 10) + IEc (bit 0), BEV = 0 (RAM exception vector).
        iop.cpu.cop0.sr = (1 << 10) | forge_r3000::cop0::SR_IEC;
        iop.cpu.icache.control = 1 << 11;
        iop.cpu.set_pc(0x8000_0100);

        // Verify lazy matches stepped across the interrupt boundary!
        assert!(lazy_matches_stepped(&iop, 0, 8 * 120));

        iop.catch_up(8 * 120);
        assert_eq!(iop.read_ram32(0x0200), 0x5A5A);
        assert_ne!(iop.i_stat & (1 << (IopIrq::Timer0 as u32)), 0);
    }

    #[test]
    fn ee_ram_device_reads_and_writes_iop_ram() {
        let mut iop = Iop::new();
        iop.ram_device().write32(0x400, 0x1122_3344, 16);
        assert_eq!(iop.read_ram32(0x400), 0x1122_3344);
        assert_eq!(iop.ram_device().read16(0x402, 24).0, 0x1122);
        assert_eq!(iop.ram_device().read8(0x400, 32).0, 0x44);
        assert_eq!(iop.at, 32);
    }

    #[test]
    fn ee_ram_device_with_peripherals_catches_up_using_attached_peripherals() {
        struct RomPeriph {
            words: [u32; 4],
        }
        impl IopPeripherals for RomPeriph {
            fn read_rom8(&mut self, offset: u32) -> u8 {
                let idx = (offset / 4) as usize;
                let word = self.words.get(idx).copied().unwrap_or(0);
                word.to_le_bytes()[(offset & 3) as usize]
            }
        }

        let mut iop = Iop::new();
        // ROM at 0xBFC0_0000: store 0xABCD to IOP RAM[0x400], then spin.
        let mut periph = RomPeriph {
            words: [
                0x3408_ABCD, // ori $t0, $0, 0xABCD
                0xAC08_0400, // sw  $t0, 0x0400($0)
                0x0BF0_0002, // j   0xBFC0_0008
                0x0000_0000, // nop
            ],
        };
        assert_eq!(iop.ram_device_with(&mut periph).read32(0x400, 8 * 32).0, 0xABCD);
    }

    #[test]
    fn dma_stalled_optimistic_channel_does_not_starve_lower_priority_channel() {
        struct StalledSif2Periph;
        impl IopPeripherals for StalledSif2Periph {
            fn dma_dreq(&mut self, channel: IopChannel, _now: Cycle) -> bool {
                // Simulate bidirectional SIF2 advertising dreq=true while empty
                // in the FromPeer direction.
                channel == IopChannel::Sif2
            }
        }

        let mut iop = Iop::new();
        // Enable ch 2 (SIF2) at priority 0 (highest) and ch 6 (OTC) at priority 7 (lowest).
        iop.dma_control[dma::IDX_DPCR] = (1 << 11) | (0xF << 24);
        // Start SIF2 FromPeer (stalled: dreq returns true, transfer returns 0).
        iop.channels[IopChannel::Sif2 as usize].write32(0x0, 0x0000_2000);
        iop.channels[IopChannel::Sif2 as usize].write32(0x4, 4);
        iop.channels[IopChannel::Sif2 as usize].write32(0x8, dma::CHCR_START);
        // Start OTC (lower priority) for 2 words at 0x1004.
        let otc_chcr = dma::CHCR_DECR | dma::CHCR_START | dma::CHCR_FORCE;
        iop.channels[IopChannel::Otc as usize].write32(0x0, 0x0000_1004);
        iop.channels[IopChannel::Otc as usize].write32(0x4, 2);
        iop.channels[IopChannel::Otc as usize].write32(0x8, otc_chcr);

        let mut periph = StalledSif2Periph;
        iop.catch_up_hw_only(8 * 16, &mut periph);
        assert!(iop.channels[IopChannel::Sif2 as usize].is_busy());
        assert!(!iop.channels[IopChannel::Otc as usize].is_busy());
        assert_eq!(iop.read_ram32(0x1004), 0x0000_1000);
        assert_eq!(iop.read_ram32(0x1000), 0x00FF_FFFF);
    }

    #[test]
    fn dma_zero_word_non_end_source_chain_tag_advances_without_stalling() {
        struct SinkPeriph {
            received: Vec<u32>,
        }
        impl IopPeripherals for SinkPeriph {
            fn dma_dreq(&mut self, channel: IopChannel, _now: Cycle) -> bool {
                channel == IopChannel::Sif0
            }
            fn dma_transfer_words(
                &mut self,
                channel: IopChannel,
                dir: Direction,
                data: &mut [u32],
                _now: Cycle,
            ) -> usize {
                if channel == IopChannel::Sif0 && dir == Direction::ToPeer {
                    self.received.extend_from_slice(data);
                    return data.len();
                }
                0
            }
        }

        let mut iop = Iop::new();
        // Enable SIF0 (ch 9 -> DPCR2 bit 11).
        iop.dma_control[dma::IDX_DPCR2] = 1 << 11;
        // Tag 0 at 0x3000: 0-word non-end tag, CHCR.8 == 0 (8-byte stride -> next tag at 0x3008).
        iop.write_ram32(0x3000, 0x0000_2000);
        iop.write_ram32(0x3004, 0);
        // Tag 1 at 0x3008: 4-word (1 QW) end tag pointing to 0x2000.
        iop.write_ram32(0x3008, 0x0000_2000 | (1 << 31));
        iop.write_ram32(0x300C, 4);
        iop.write_ram32(0x2000, 0x1111_2222);
        iop.write_ram32(0x2004, 0x3333_4444);
        iop.write_ram32(0x2008, 0x5555_6666);
        iop.write_ram32(0x200C, 0x7777_8888);

        let chcr = dma::CHCR_FROM_RAM | (3 << dma::CHCR_MODE_SHIFT) | dma::CHCR_START;
        iop.channels[IopChannel::Sif0 as usize].write32(0xC, 0x0000_3000);
        iop.channels[IopChannel::Sif0 as usize].write32(0x8, chcr);

        let mut periph = SinkPeriph { received: Vec::new() };
        iop.catch_up_hw_only(8 * 16, &mut periph);
        assert!(!iop.channels[IopChannel::Sif0 as usize].is_busy());
        assert_eq!(periph.received, vec![0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888]);
    }

    #[test]
    fn dma_chcr_bit30_distinguishes_sif1_chain_sio2_slice_and_ps1_hang() {
        let mut ch = dma::Channel::default();
        // PS2 SIFMAN arms SIF1 with 0x4100_0300 -> effective chain mode (3), not halted.
        ch.write32(0x8, 0x4100_0300);
        assert_eq!(ch.mode(), 3);
        assert!(ch.need_tag);
        let mut channels = [dma::Channel::default(); 13];
        channels[IopChannel::Sif1 as usize] = ch;
        let mut ctrl = dma::reset_control(false);
        ctrl[dma::IDX_DPCR2] = 1 << 15; // enable ch 10 (SIF1)
        assert!(dma::any_channel_active(&channels, &ctrl));

        // PS2 SIO2 arms ch 11/12 with 0x4100_0200 (bit 8 clear) -> slice mode (1), not halted.
        let mut sio2 = dma::Channel::default();
        sio2.write32(0x4, 0x0001_0004);
        sio2.write32(0x8, 0x4100_0200);
        assert_eq!(sio2.mode(), 1);
        assert!(!sio2.need_tag);
        assert_eq!(sio2.words_remaining, 4);

        // PS1 slice mode with bit 8 set and bit 30 clear (0x0100_0300) remains halted.
        let mut ps1_hang = dma::Channel::default();
        ps1_hang.write32(0x8, 0x0100_0300);
        assert_eq!(ps1_hang.mode(), 1);
        channels[IopChannel::Sif1 as usize] = ps1_hang;
        assert!(!dma::any_channel_active(&channels, &ctrl));
    }

    #[test]
    fn dma_sif0_pads_tag_header_and_payload_to_quadword_boundaries() {
        struct SinkPeriph {
            received: Vec<u32>,
        }
        impl IopPeripherals for SinkPeriph {
            fn dma_dreq(&mut self, channel: IopChannel, _now: Cycle) -> bool {
                channel == IopChannel::Sif0
            }
            fn dma_transfer_words(
                &mut self,
                channel: IopChannel,
                dir: Direction,
                data: &mut [u32],
                _now: Cycle,
            ) -> usize {
                if channel == IopChannel::Sif0 && dir == Direction::ToPeer {
                    self.received.extend_from_slice(data);
                    return data.len();
                }
                0
            }
        }

        let mut iop = Iop::new();
        iop.dma_control[dma::IDX_DPCR2] = 1 << 11; // enable SIF0
        // 6-word (24-byte) payload at 0x2000 with EE DMAtag QWC=2 at TADR+8..+12.
        for i in 0..8u32 {
            iop.write_ram32(0x2000 + i * 4, 0xA000_0000 + i);
        }
        iop.write_ram32(0x3000, 0x0000_2000 | (1 << 31));
        iop.write_ram32(0x3004, 6);
        iop.write_ram32(0x3008, 0x7000_0002); // EE DMAtag: END, QWC=2
        iop.write_ram32(0x300C, 0x0008_C250); // EE dest addr

        let chcr = dma::CHCR_FROM_RAM
            | (3 << dma::CHCR_MODE_SHIFT)
            | dma::CHCR_TAG_HEADER
            | dma::CHCR_START;
        iop.channels[IopChannel::Sif0 as usize].write32(0xC, 0x0000_3000);
        iop.channels[IopChannel::Sif0 as usize].write32(0x8, chcr);

        let mut periph = SinkPeriph { received: Vec::new() };
        iop.catch_up_hw_only(8 * 32, &mut periph);
        assert!(!iop.channels[IopChannel::Sif0 as usize].is_busy());
        // 4-word quadword tag header [h0, h1, 0, 0] + 8-word quadword-rounded payload = 12 words (3 QWs).
        assert_eq!(periph.received.len(), 12);
        assert_eq!(&periph.received[..4], &[0x7000_0002, 0x0008_C250, 0, 0]);
        assert_eq!(
            &periph.received[4..10],
            &[0xA000_0000, 0xA000_0001, 0xA000_0002, 0xA000_0003, 0xA000_0004, 0xA000_0005,]
        );
    }

    #[test]
    fn subword_writes_to_32bit_timer_preserve_unwritten_halfword() {
        let mut iop = Iop::new();
        // Program at 0x8000_0100: write 0x1234_5678 to Timer 3 target (1F80_1488h)
        // in two 16-bit halfword stores (`sh`), then spin.
        let prog: &[u32] = &[
            0x3C01_BF80, // lui   $1, 0xBF80
            0x3402_5678, // ori   $2, $0, 0x5678
            0xA422_1488, // sh    $2, 0x1488($1) (Timer 3 target low halfword)
            0x3402_1234, // ori   $2, $0, 0x1234
            0xA422_148A, // sh    $2, 0x148A($1) (Timer 3 target high halfword)
            0x0800_0045, // j     0x0000_0114
            0x0000_0000, // nop
        ];
        for (i, &w) in prog.iter().enumerate() {
            iop.write_ram32(0x0100 + (i as u32) * 4, w);
        }
        iop.cpu.icache.control = 1 << 11;
        iop.cpu.set_pc(0x8000_0100);
        iop.catch_up(8 * 40);
        assert_eq!(iop.timers[3].target, 0x1234_5678);
    }

    #[test]
    fn dma_sif1_dicr2_iqe_raises_irq_without_mask_and_rearms_cleanly() {
        struct Sif1SourcePeriph {
            words: Vec<u32>,
            pos: usize,
        }
        impl IopPeripherals for Sif1SourcePeriph {
            fn dma_dreq(&mut self, channel: IopChannel, _now: Cycle) -> bool {
                channel == IopChannel::Sif1 && self.pos < self.words.len()
            }
            fn dma_transfer_words(
                &mut self,
                channel: IopChannel,
                dir: Direction,
                data: &mut [u32],
                _now: Cycle,
            ) -> usize {
                if channel == IopChannel::Sif1 && dir == Direction::FromPeer {
                    let avail = self.words.len().saturating_sub(self.pos);
                    let n = avail.min(data.len());
                    data[..n].copy_from_slice(&self.words[self.pos..self.pos + n]);
                    self.pos += n;
                    return n;
                }
                0
            }
        }

        let mut iop = Iop::new();
        // Enable SIF1 (ch 10 -> DPCR2 bit 15), master DMA IRQ (DICR.23),
        // and ch 10 IQE (DICR2.10) with ch 10 mask (DICR2.19) intentionally 0.
        iop.dma_control[dma::IDX_DPCR2] = 1 << 15;
        assert!(!dma::write_dicr(&mut iop.dma_control, &mut iop.dma_irq_prev, dma::DICR_MASTER_EN));
        assert!(!dma::write_dicr2(&mut iop.dma_control, &mut iop.dma_irq_prev, 1 << 10));

        // Packet 1: 4-word destination-chain tag (END | IRQ, dest=0x3000, len=4) + 4 payload words.
        let mut periph = Sif1SourcePeriph {
            words: vec![0xC000_3000, 4, 0, 0, 0x1111_0001, 0x2222_0002, 0x3333_0003, 0x4444_0004],
            pos: 0,
        };
        iop.channels[IopChannel::Sif1 as usize].write32(0x8, 0x0100_0700);
        iop.catch_up_hw_only(8 * 32, &mut periph);

        assert!(!iop.channels[IopChannel::Sif1 as usize].is_busy());
        assert_eq!(iop.read_ram32(0x3000), 0x1111_0001);
        assert_eq!(iop.read_ram32(0x300C), 0x4444_0004);
        assert_ne!(iop.dma_control[dma::IDX_DICR2] & (1 << 27), 0);
        assert_ne!(iop.dma_control[dma::IDX_DICR] & dma::DICR_MASTER_FLAG, 0);
        assert_ne!(iop.i_stat & (1 << (IopIrq::Dma as u32)), 0);

        // Acknowledge I_STAT.3 (W0C) and DICR2.27 (W1C) while preserving IQE bit 10.
        iop.i_stat &= !(1 << (IopIrq::Dma as u32));
        assert!(!dma::write_dicr2(
            &mut iop.dma_control,
            &mut iop.dma_irq_prev,
            (1 << 27) | (1 << 10)
        ));
        assert_eq!(iop.dma_control[dma::IDX_DICR2] & (1 << 27), 0);
        assert_eq!(iop.dma_control[dma::IDX_DICR] & dma::DICR_MASTER_FLAG, 0);

        // Re-arm ch 10 and deliver Packet 2: must produce a fresh IopIrq::Dma rising edge.
        periph.words =
            vec![0xC000_3000, 4, 0, 0, 0x5555_0005, 0x6666_0006, 0x7777_0007, 0x8888_0008];
        periph.pos = 0;
        iop.channels[IopChannel::Sif1 as usize].write32(0x8, 0x0100_0700);
        iop.catch_up_hw_only(8 * 64, &mut periph);

        assert!(!iop.channels[IopChannel::Sif1 as usize].is_busy());
        assert_eq!(iop.read_ram32(0x3000), 0x5555_0005);
        assert_ne!(iop.dma_control[dma::IDX_DICR2] & (1 << 27), 0);
        assert_ne!(iop.dma_control[dma::IDX_DICR] & dma::DICR_MASTER_FLAG, 0);
        assert_ne!(iop.i_stat & (1 << (IopIrq::Dma as u32)), 0);
    }

    #[test]
    fn dma_spu2_ch4_and_ch7_slice_dreq_backpressure_and_irq_ack() {
        struct Spu2SinkPeriph {
            ready: [bool; 2],
            words: [Vec<u32>; 2],
            ended: [u32; 2],
        }
        impl IopPeripherals for Spu2SinkPeriph {
            fn dma_dreq(&mut self, channel: IopChannel, _now: Cycle) -> bool {
                match channel {
                    IopChannel::Spu2Core0 => self.ready[0],
                    IopChannel::Spu2Core1 => self.ready[1],
                    _ => false,
                }
            }
            fn dma_transfer_words(
                &mut self,
                channel: IopChannel,
                dir: Direction,
                data: &mut [u32],
                _now: Cycle,
            ) -> usize {
                if dir != Direction::ToPeer {
                    return 0;
                }
                let core = match channel {
                    IopChannel::Spu2Core0 => 0,
                    IopChannel::Spu2Core1 => 1,
                    _ => return 0,
                };
                if !self.ready[core] {
                    return 0;
                }
                self.words[core].extend_from_slice(data);
                data.len()
            }
            fn dma_end(&mut self, channel: IopChannel, _now: Cycle) {
                match channel {
                    IopChannel::Spu2Core0 => self.ended[0] += 1,
                    IopChannel::Spu2Core1 => self.ended[1] += 1,
                    _ => {}
                }
            }
        }

        let mut iop = Iop::new();
        // Enable ch 4 (DPCR bit 19) and ch 7 (DPCR2 bit 3) + IRQ masks (DICR.23|20, DICR2.16).
        iop.dma_control[dma::IDX_DPCR] |= 1 << 19;
        iop.dma_control[dma::IDX_DPCR2] |= 1 << 3;
        assert!(!dma::write_dicr(
            &mut iop.dma_control,
            &mut iop.dma_irq_prev,
            dma::DICR_MASTER_EN | (1 << 20),
        ));
        assert!(!dma::write_dicr2(&mut iop.dma_control, &mut iop.dma_irq_prev, 1 << 16));

        for i in 0..32u32 {
            iop.write_ram32(0x4000 + i * 4, 0xC000_0000 | i);
            iop.write_ram32(0x5000 + i * 4, 0xC100_0000 | i);
        }

        let mut periph = Spu2SinkPeriph {
            ready: [false, false],
            words: [Vec::new(), Vec::new()],
            ended: [0, 0],
        };

        // Arm ch 4 (Core 0) and ch 7 (Core 1) for 2 slices of 16 words (128 bytes each).
        let ch4 = IopChannel::Spu2Core0 as usize;
        let ch7 = IopChannel::Spu2Core1 as usize;
        iop.channels[ch4].write32(0x0, 0x4000);
        iop.channels[ch4].write32(0x4, (2 << 16) | 16);
        iop.channels[ch4].write32(0x8, 0x0100_0201);
        iop.channels[ch7].write32(0x0, 0x5000);
        iop.channels[ch7].write32(0x4, (2 << 16) | 16);
        iop.channels[ch7].write32(0x8, 0x0100_0201);

        // With both DREQs low, neither channel transfers or raises IRQs.
        iop.catch_up_hw_only(8 * 64, &mut periph);
        assert!(iop.channels[ch4].is_busy());
        assert!(iop.channels[ch7].is_busy());
        assert!(periph.words[0].is_empty() && periph.words[1].is_empty());

        // Raise Core 1 DREQ only: ch 7 completes 32 words and raises DICR2 bit 24 + IopIrq::Dma.
        periph.ready[1] = true;
        iop.catch_up_hw_only(8 * 160, &mut periph);
        assert!(!iop.channels[ch7].is_busy());
        assert!(iop.channels[ch4].is_busy());
        assert_eq!(periph.words[1].len(), 32);
        assert_eq!(periph.words[1][0], 0xC100_0000);
        assert_eq!(periph.words[1][31], 0xC100_001F);
        assert_eq!(periph.ended[1], 1);
        assert_ne!(iop.dma_control[dma::IDX_DICR2] & (1 << 24), 0);
        assert_ne!(iop.i_stat & (1 << (IopIrq::Dma as u32)), 0);

        // Acknowledge Core 1 flag (W1C DICR2.24) and I_STAT.3, then raise Core 0 DREQ.
        iop.i_stat &= !(1 << (IopIrq::Dma as u32));
        assert!(!dma::write_dicr2(
            &mut iop.dma_control,
            &mut iop.dma_irq_prev,
            (1 << 24) | (1 << 16),
        ));
        assert_eq!(iop.dma_control[dma::IDX_DICR2] & (1 << 24), 0);
        assert_eq!(iop.dma_control[dma::IDX_DICR] & dma::DICR_MASTER_FLAG, 0);

        periph.ready[0] = true;
        iop.catch_up_hw_only(8 * 256, &mut periph);
        assert!(!iop.channels[ch4].is_busy());
        assert_eq!(periph.words[0].len(), 32);
        assert_eq!(periph.words[0][0], 0xC000_0000);
        assert_eq!(periph.words[0][31], 0xC000_001F);
        assert_eq!(periph.ended[0], 1);
        assert_ne!(iop.dma_control[dma::IDX_DICR] & (1 << 28), 0);
        assert_ne!(iop.i_stat & (1 << (IopIrq::Dma as u32)), 0);
    }

    #[test]
    fn iop_scratchpad_reads_and_writes_across_kuseg_kseg0_kseg1_without_aliasing_ram() {
        let mut iop = Iop::new();
        // Seed IOP RAM low addresses with known sentinel values to prove scratchpad
        // stores at 0x1F80_0000 / 0x9F80_0000 / 0xBF80_0000 never overwrite RAM.
        iop.write_ram32(0x0000, 0xAAAA_0000);
        iop.write_ram32(0x0080, 0xBBBB_0080);
        iop.write_ram32(0x03FC, 0xCCCC_03FC);

        // Program at 0x8000_0100:
        // - Write word via KUSEG 0x1F80_0080, read back via KSEG0 0x9F80_0080
        // - Write halfword via KSEG0 0x9F80_0102, read back unsigned via KSEG1 0xBF80_0102
        // - Write byte via KSEG1 0xBF80_03FF, read back signed via KUSEG 0x1F80_03FF
        // - Verify KSEG1 word write/read at 0xBF80_0000 and spin.
        let prog: &[u32] = &[
            0x3C01_1F80, // lui   $1, 0x1F80  (KUSEG scratchpad)
            0x3C02_9F80, // lui   $2, 0x9F80  (KSEG0 scratchpad)
            0x3C03_BF80, // lui   $3, 0xBF80  (KSEG1 scratchpad)
            0x3C04_DEAD, // lui   $4, 0xDEAD
            0x3484_BEEF, // ori   $4, $4, 0xBEEF
            0xAC24_0080, // sw    $4, 0x0080($1)
            0x8C45_0080, // lw    $5, 0x0080($2)  -> 0xDEAD_BEEF
            0x3406_CAFE, // ori   $6, $0, 0xCAFE
            0xA446_0102, // sh    $6, 0x0102($2)
            0x9467_0102, // lhu   $7, 0x0102($3)  -> 0x0000_CAFE
            0x2408_00FE, // addiu $8, $0, 0x00FE
            0xA068_03FF, // sb    $8, 0x03FF($3)
            0x8029_03FF, // lb    $9, 0x03FF($1)  -> 0xFFFF_FFFE
            0x3C0A_1234, // lui   $10, 0x1234
            0x354A_5678, // ori   $10, $10, 0x5678
            0xAC6A_0000, // sw    $10, 0x0000($3)
            0x8C2B_0000, // lw    $11, 0x0000($1) -> 0x1234_5678
            0x0800_0051, // j     0x0000_0144 (spin)
            0x0000_0000, // nop
        ];
        for (i, &w) in prog.iter().enumerate() {
            iop.write_ram32(0x0100 + (i as u32) * 4, w);
        }
        iop.cpu.icache.control = 1 << 11;
        iop.cpu.set_pc(0x8000_0100);
        iop.catch_up(8 * 128);

        assert_eq!(iop.cpu.regs[5], 0xDEAD_BEEF);
        assert_eq!(iop.cpu.regs[7], 0x0000_CAFE);
        assert_eq!(iop.cpu.regs[9], 0xFFFF_FFFE);
        assert_eq!(iop.cpu.regs[11], 0x1234_5678);
        assert_eq!(iop.read_scratchpad32(0x0000), 0x1234_5678);
        assert_eq!(iop.read_scratchpad32(0x0080), 0xDEAD_BEEF);
        assert_eq!(iop.scratchpad[0x03FF], 0xFE);
        // Main RAM must remain completely untouched.
        assert_eq!(iop.read_ram32(0x0000), 0xAAAA_0000);
        assert_eq!(iop.read_ram32(0x0080), 0xBBBB_0080);
        assert_eq!(iop.read_ram32(0x03FC), 0xCCCC_03FC);
    }

    #[test]
    fn iop_savestate_v1_loads_cleanly_with_zeroed_scratchpad() {
        let mut src = Iop::new();
        src.write_ram32(0x200, 0x1357_2468);
        src.write_scratchpad32(0x80, 0xABCD_EF01);
        src.i_stat = 0x20;
        src.i_mask = 0x24;
        src.i_ctrl = 1;

        // Synthesize a genuine v1 section payload (same layout as before v2).
        let mut save_v1 = StateIo::save();
        save_v1.section(SECTION, 1, |io, _| {
            io.io(&mut src.at);
            io.io(&mut src.iop_cycle);
            io.io(&mut src.ps1_mode);
            io.io(&mut src.pal);
            io.io(&mut src.cpu);
            io.io(&mut src.ram);
            io.io(&mut src.i_stat);
            io.io(&mut src.i_mask);
            io.io(&mut src.i_ctrl);
            io.io(&mut src.raised);
            io.io(&mut src.channels);
            io.io(&mut src.dma_control);
            io.io(&mut src.dma_irq_prev);
            io.io(&mut src.timers);
        });
        let bytes = save_v1.into_bytes();

        let mut loaded = Iop::new();
        loaded.write_scratchpad32(0x80, 0xFFFF_FFFF);
        let mut load = StateIo::load(bytes);
        loaded.state_section(&mut load);
        assert!(load.failed().is_none(), "v1 load failed: {:?}", load.failed());
        assert_eq!(loaded.read_ram32(0x200), 0x1357_2468);
        assert_eq!(loaded.i_stat, 0x20);
        assert_eq!(loaded.i_mask, 0x24);
        assert_eq!(loaded.i_ctrl, 1);
        assert_eq!(loaded.scratchpad, [0u8; SCRATCHPAD_LEN]);
    }
}
