//! The PlayStation 2 as a library.
//!
//! Every mode of the one binary (standalone, `--core`, the C API and libretro)
//! uses it through emuforge's own interface, and so do the lab and the tests.
//! The core has no window, sound device, gamepad, clock or file dialog: a mode
//! gives it input and shows what it makes. The same settings, game and input
//! give the same output on every machine.
//!
//! [`Machine`] owns every part, keeps the one [`Deadline`] that the Emotion
//! Engine's loop compares with, catches parts up at the deadline in savestate
//! section order ([`SECTIONS`]) and on access, enforces the slice rule for the
//! other processors (the I/O processor and the vector units in micro mode;
//! `docs/architecture.md`), sideloads ELF32 MIPS executables into EE main RAM
//! ([`elf`]), and drives video frame timing ([`frame`]).
#![forbid(unsafe_code)]

pub mod elf;
pub mod frame;

use forge_state::{StateIo, state_struct};
use ps2_bus::{DmaPeers, NoPeers};
use ps2_ee::cop0::{Cop0, TlbEntry, status};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device, EeBus};
use ps2_types::clock::Domain;
use ps2_types::map::{self, IoBlock, Region};
pub use ps2_types::sched::Deadline;
use ps2_types::sched::{NEVER, Timed};

pub use elf::{ElfError, LoadedElf};
pub use frame::{FrameClock, RunSummary, Settings, StopReason, VideoStandard};

/// Default initial EE stack pointer (`$sp`, `$29`) when sideloading an ELF
/// without a BIOS: top of the 32 MB EE main RAM, 16-byte aligned.
///
/// This is a sideload convenience for bare-metal ELFs, not a hardware reset
/// value (callers may override it via [`Machine::load_elf_with_options`]).
pub const DEFAULT_SIDELOAD_SP: u32 = elf::EE_RAM_LEN as u32;

/// The savestate section's tag for what the core itself keeps.
pub const SECTION: [u8; 4] = *b"PS2 ";
/// The savestate section's version.
pub const VERSION: u32 = 1;

/// Default slice length in EE cycles for the other processors (IOP, VU0 and
/// VU1 in micro mode).
///
/// Not known: custom SIF ELFs, ps2autotests' VU tests and games will settle
/// how short a slice must be (`docs/architecture.md`). 256 EE cycles (32 IOP
/// is the initial deterministic slice length.
pub const DEFAULT_PROCESSOR_SLICE: Cycle = 256;

/// Extra bus cost returned for regions routed by the core when the target part
/// has not yet defined its own timing cost (not known; waits on timing tests).
const CORE_ACCESS_COST: Cost = 0;

/// Every section of a savestate, in the order in which they are saved and
/// caught up at a deadline (`docs/architecture.md`, `docs/savestates.md`).
pub const SECTIONS: [[u8; 4]; 13] = [
    SECTION,
    ps2_ee::SECTION,
    ps2_bus::SECTION,
    ps2_vu::SECTION,
    ps2_vif::SECTION,
    ps2_gif::SECTION,
    ps2_gs::SECTION,
    ps2_ipu::SECTION,
    ps2_sif::SECTION,
    ps2_iop::SECTION,
    ps2_spu2::SECTION,
    ps2_cdvd::SECTION,
    ps2_sio2::SECTION,
];

/// What has to be the same for two runs to be the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PowerOn {
    /// What every byte of RAM holds when the console is turned on.
    pub ram_fill: u8,
    /// What the console's random numbers, if it has any, start from.
    pub seed: u64,
}

/// The console: every hardware part, the master EE cycle, the one [`Deadline`]
/// the EE loop compares with, and the slice rule for the other processors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Machine {
    /// The time: the EE cycle that the Emotion Engine has reached.
    pub now: Cycle,
    /// Maximum EE cycles before a running other processor (IOP or a VU in
    /// micro mode) is caught up (`docs/architecture.md`).
    pub slice_cycles: Cycle,
    /// Whether the I/O processor is running and subject to the slice rule.
    pub iop_active: bool,
    /// Whether VU0 is running in micro mode and subject to the slice rule.
    pub vu0_micro_active: bool,
    /// Whether VU1 is running in micro mode and subject to the slice rule.
    pub vu1_micro_active: bool,
    /// The one deadline the Emotion Engine's loop compares its cycle with.
    deadline: Deadline,
    /// Video scanline and vertical-blank clock (derived from `now` and `bus.pal`).
    frame_clock: FrameClock,
    /// Whether host picture/sound rendering is skipped without altering guest state.
    headless: bool,
    /// The Emotion Engine's processor (R5900, COP0, COP1).
    pub ee: ps2_ee::Ee,
    /// The EE's bus: main RAM, scratchpad, DMAC, INTC, timers, BIOS ROM.
    pub bus: ps2_bus::Bus,
    /// VU0 and VU1.
    pub vus: ps2_vu::Vus,
    /// VIF0 and VIF1.
    pub vifs: ps2_vif::Vifs,
    /// The GIF.
    pub gif: ps2_gif::Gif,
    /// The Graphics Synthesizer.
    pub gs: ps2_gs::Gs,
    /// The Image Processing Unit.
    pub ipu: ps2_ipu::Ipu,
    /// The Subsystem Interface.
    pub sif: ps2_sif::Sif,
    /// The I/O processor.
    pub iop: ps2_iop::Iop,
    /// SPU2.
    pub spu2: ps2_spu2::Spu2,
    /// The CD/DVD drive.
    pub cdvd: ps2_cdvd::Cdvd,
    /// SIO2.
    pub sio2: ps2_sio2::Sio2,
}

impl Default for Machine {
    fn default() -> Self {
        Self {
            now: 0,
            slice_cycles: DEFAULT_PROCESSOR_SLICE,
            iop_active: false,
            vu0_micro_active: false,
            vu1_micro_active: false,
            deadline: Deadline::default(),
            frame_clock: FrameClock::new(VideoStandard::Ntsc),
            headless: false,
            ee: ps2_ee::Ee::default(),
            bus: ps2_bus::Bus::default(),
            vus: ps2_vu::Vus::default(),
            vifs: ps2_vif::Vifs::default(),
            gif: ps2_gif::Gif::default(),
            gs: ps2_gs::Gs::default(),
            ipu: ps2_ipu::Ipu::default(),
            sif: ps2_sif::Sif::default(),
            iop: ps2_iop::Iop::default(),
            spu2: ps2_spu2::Spu2::default(),
            cdvd: ps2_cdvd::Cdvd::default(),
            sio2: ps2_sio2::Sio2::default(),
        }
    }
}

state_struct!(
    Machine { now, slice_cycles, iop_active, vu0_micro_active, vu1_micro_active }
    skip { deadline, frame_clock, headless, ee, bus, vus, vifs, gif, gs, ipu, sif, iop, spu2, cdvd, sio2 }
);

/// Borrowed view of every part other than `ee`, implementing [`Device`] and
/// [`EeBus`] so the EE's step function can borrow `Ee` and the bus together.
pub struct BusView<'a> {
    /// The EE's bus (RAM, scratchpad, DMAC, INTC, timers, ROM).
    pub bus: &'a mut ps2_bus::Bus,
    /// VU0 and VU1.
    pub vus: &'a mut ps2_vu::Vus,
    /// VIF0 and VIF1.
    pub vifs: &'a mut ps2_vif::Vifs,
    /// The GIF.
    pub gif: &'a mut ps2_gif::Gif,
    /// The GS.
    pub gs: &'a mut ps2_gs::Gs,
    /// The IPU.
    pub ipu: &'a mut ps2_ipu::Ipu,
    /// The SIF.
    pub sif: &'a mut ps2_sif::Sif,
    /// The IOP.
    pub iop: &'a mut ps2_iop::Iop,
    /// SPU2.
    pub spu2: &'a mut ps2_spu2::Spu2,
    /// CDVD.
    pub cdvd: &'a mut ps2_cdvd::Cdvd,
    /// SIO2.
    pub sio2: &'a mut ps2_sio2::Sio2,
    deadline: &'a mut Deadline,
    slice_cycles: Cycle,
    iop_active: bool,
    vu0_micro_active: bool,
    vu1_micro_active: bool,
    peers: Option<&'a mut dyn DmaPeers>,
}

impl BusView<'_> {
    /// Current deadline that the EE loop compares with.
    #[must_use]
    pub const fn deadline(&self) -> Deadline {
        *self.deadline
    }

    /// Whether INTC asserts INT0 to the EE.
    #[must_use]
    pub const fn int0_asserted(&self) -> bool {
        self.bus.int0_asserted()
    }

    /// Whether the DMAC asserts INT1 to the EE.
    #[must_use]
    pub const fn int1_asserted(&self) -> bool {
        self.bus.int1_asserted()
    }

    /// Current value of COP0 condition line `CPCOND0`.
    #[must_use]
    pub const fn cpcond0(&self) -> bool {
        self.bus.cpcond0()
    }

    /// Catches up the IOP to `now` on access to IOP RAM or SIF registers.
    fn catch_up_iop_on_access(&mut self, now: Cycle) {
        if now > self.iop.at {
            // Compute IOP cycles elapsed in its 8:1 clock domain without drift;
            // the IOP processor core itself is wired in milestone 3.
            let _iop_cycles = Domain::IOP.own_at(now) - Domain::IOP.own_at(self.iop.at);
            self.iop.at = now;
            if self.iop_active {
                self.deadline.earlier(self.iop.at.saturating_add(self.slice_cycles));
            }
        }
    }

    /// Catches up VU0 to `now` on access to VU0 memory or VIF0 registers.
    fn catch_up_vu0_on_access(&mut self, now: Cycle) {
        if now > self.vus.vu0.at {
            self.vus.vu0.at = now;
            if self.vu0_micro_active {
                self.deadline.earlier(self.vus.vu0.at.saturating_add(self.slice_cycles));
            }
        }
    }

    /// Catches up VU1 to `now` on access to VU1 memory or VIF1 registers.
    fn catch_up_vu1_on_access(&mut self, now: Cycle) {
        if now > self.vus.vu1.at {
            self.vus.vu1.at = now;
            if self.vu1_micro_active {
                self.deadline.earlier(self.vus.vu1.at.saturating_add(self.slice_cycles));
            }
        }
    }

    /// Catches up the EE bus (timers and runnable DMAC channels) to `now` when
    /// a DMA channel is runnable, so peripheral status/FIFO reads and writes
    /// never observe stale DMA state on a bus boundary.
    fn catch_up_bus_if_dma_runnable(&mut self, now: Cycle) {
        if self.bus.any_dma_runnable() && now > self.bus.at {
            let mut fallback = NoPeers;
            let peers: &mut dyn DmaPeers = self.peers.as_deref_mut().unwrap_or(&mut fallback);
            self.bus.catch_up_with_peers(now, peers);
        }
    }

    fn read_slice<const N: usize>(buf: &[u8], offset: u32) -> ([u8; N], Cost) {
        let mut out = [0u8; N];
        let off = offset as usize;
        if let Some(slice) = buf.get(off..off + N) {
            out.copy_from_slice(slice);
        }
        (out, CORE_ACCESS_COST)
    }

    fn write_slice<const N: usize>(buf: &mut [u8], offset: u32, bytes: [u8; N]) -> Cost {
        let off = offset as usize;
        if let Some(slice) = buf.get_mut(off..off + N) {
            slice.copy_from_slice(&bytes);
        }
        CORE_ACCESS_COST
    }

    fn read_phys<const N: usize>(&mut self, phys: u32, now: Cycle) -> ([u8; N], Cost) {
        let Some((region, offset)) = map::decode(phys) else {
            return ([0u8; N], CORE_ACCESS_COST);
        };
        match region {
            Region::Ram => {
                let mut fallback = NoPeers;
                let peers: &mut dyn DmaPeers = self.peers.as_deref_mut().unwrap_or(&mut fallback);
                self.bus.read_ram_with_peers::<N>(offset, now, peers)
            }
            Region::Rom => self.bus.read_rom::<N>(offset),
            Region::Io => {
                let Some((block, block_off)) = map::decode_io(offset) else {
                    return ([0u8; N], CORE_ACCESS_COST);
                };
                match block {
                    IoBlock::Timers
                    | IoBlock::DmacChannels
                    | IoBlock::Dmac
                    | IoBlock::Intc
                    | IoBlock::Misc => {
                        let mut fallback = NoPeers;
                        let peers: &mut dyn DmaPeers =
                            self.peers.as_deref_mut().unwrap_or(&mut fallback);
                        let (val, cost) = self
                            .bus
                            .read_local_io(block, block_off, N as u8, now, peers)
                            .unwrap_or((0, CORE_ACCESS_COST));
                        let full = val.to_le_bytes();
                        let mut out = [0u8; N];
                        out.copy_from_slice(&full[..N]);
                        (out, cost)
                    }
                    IoBlock::Sif => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_iop_on_access(now);
                        self.sif.at = self.sif.at.max(now);
                        ([0u8; N], CORE_ACCESS_COST)
                    }
                    IoBlock::Vif0 => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu0_on_access(now);
                        self.vifs.vif0.at = self.vifs.vif0.at.max(now);
                        ([0u8; N], CORE_ACCESS_COST)
                    }
                    IoBlock::Vif1 => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu1_on_access(now);
                        self.vifs.vif1.at = self.vifs.vif1.at.max(now);
                        ([0u8; N], CORE_ACCESS_COST)
                    }
                    IoBlock::Gif | IoBlock::GifFifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.gif.at = self.gif.at.max(now);
                        ([0u8; N], CORE_ACCESS_COST)
                    }
                    IoBlock::Ipu | IoBlock::IpuFifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.ipu.at = self.ipu.at.max(now);
                        ([0u8; N], CORE_ACCESS_COST)
                    }
                }
            }
            Region::Vu0Code => {
                self.catch_up_vu0_on_access(now);
                Self::read_slice::<N>(&self.vus.vu0.code, offset)
            }
            Region::Vu0Data => {
                self.catch_up_vu0_on_access(now);
                Self::read_slice::<N>(&self.vus.vu0.data, offset)
            }
            Region::Vu1Code => {
                self.catch_up_vu1_on_access(now);
                Self::read_slice::<N>(&self.vus.vu1.code, offset)
            }
            Region::Vu1Data => {
                self.catch_up_vu1_on_access(now);
                Self::read_slice::<N>(&self.vus.vu1.data, offset)
            }
            Region::GsPrivileged => {
                self.gs.at = self.gs.at.max(now);
                ([0u8; N], CORE_ACCESS_COST)
            }
            Region::IopRam => {
                self.catch_up_iop_on_access(now);
                Self::read_slice::<N>(&self.iop.ram, offset)
            }
        }
    }

    fn write_phys<const N: usize>(&mut self, phys: u32, bytes: [u8; N], now: Cycle) -> Cost {
        let Some((region, offset)) = map::decode(phys) else {
            return CORE_ACCESS_COST;
        };
        match region {
            Region::Ram => {
                let mut fallback = NoPeers;
                let peers: &mut dyn DmaPeers = self.peers.as_deref_mut().unwrap_or(&mut fallback);
                self.bus.write_ram_with_peers::<N>(offset, bytes, now, peers)
            }
            Region::Rom => CORE_ACCESS_COST,
            Region::Io => {
                let Some((block, block_off)) = map::decode_io(offset) else {
                    return CORE_ACCESS_COST;
                };
                match block {
                    IoBlock::Timers
                    | IoBlock::DmacChannels
                    | IoBlock::Dmac
                    | IoBlock::Intc
                    | IoBlock::Misc => {
                        let mut full = [0u8; 16];
                        full[..N].copy_from_slice(&bytes);
                        let val = u128::from_le_bytes(full);
                        let mut fallback = NoPeers;
                        let peers: &mut dyn DmaPeers =
                            self.peers.as_deref_mut().unwrap_or(&mut fallback);
                        let cost = self
                            .bus
                            .write_local_io(block, block_off, N as u8, val, now, peers)
                            .unwrap_or(CORE_ACCESS_COST);
                        // A write to timers, DMAC, or D_ENABLEW can bring the
                        // bus's next event earlier than the current deadline.
                        self.deadline.earlier(self.bus.next_event());
                        cost
                    }
                    IoBlock::Sif => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_iop_on_access(now);
                        self.sif.at = self.sif.at.max(now);
                        CORE_ACCESS_COST
                    }
                    IoBlock::Vif0 => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu0_on_access(now);
                        self.vifs.vif0.at = self.vifs.vif0.at.max(now);
                        CORE_ACCESS_COST
                    }
                    IoBlock::Vif1 => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu1_on_access(now);
                        self.vifs.vif1.at = self.vifs.vif1.at.max(now);
                        CORE_ACCESS_COST
                    }
                    IoBlock::Gif | IoBlock::GifFifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.gif.at = self.gif.at.max(now);
                        CORE_ACCESS_COST
                    }
                    IoBlock::Ipu | IoBlock::IpuFifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.ipu.at = self.ipu.at.max(now);
                        CORE_ACCESS_COST
                    }
                }
            }
            Region::Vu0Code => {
                self.catch_up_vu0_on_access(now);
                Self::write_slice::<N>(&mut self.vus.vu0.code, offset, bytes)
            }
            Region::Vu0Data => {
                self.catch_up_vu0_on_access(now);
                Self::write_slice::<N>(&mut self.vus.vu0.data, offset, bytes)
            }
            Region::Vu1Code => {
                self.catch_up_vu1_on_access(now);
                Self::write_slice::<N>(&mut self.vus.vu1.code, offset, bytes)
            }
            Region::Vu1Data => {
                self.catch_up_vu1_on_access(now);
                Self::write_slice::<N>(&mut self.vus.vu1.data, offset, bytes)
            }
            Region::GsPrivileged => {
                self.gs.at = self.gs.at.max(now);
                CORE_ACCESS_COST
            }
            Region::IopRam => {
                self.catch_up_iop_on_access(now);
                Self::write_slice::<N>(&mut self.iop.ram, offset, bytes)
            }
        }
    }
}

impl Device for BusView<'_> {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        let (b, c) = self.read_phys::<1>(offset, now);
        (b[0], c)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        let (b, c) = self.read_phys::<2>(offset, now);
        (u16::from_le_bytes(b), c)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        let (b, c) = self.read_phys::<4>(offset, now);
        (u32::from_le_bytes(b), c)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        let (b, c) = self.read_phys::<8>(offset, now);
        (u64::from_le_bytes(b), c)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        let (b, c) = self.read_phys::<16>(offset, now);
        (u128::from_le_bytes(b), c)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.write_phys::<1>(offset, [value], now)
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.write_phys::<2>(offset, value.to_le_bytes(), now)
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.write_phys::<4>(offset, value.to_le_bytes(), now)
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.write_phys::<8>(offset, value.to_le_bytes(), now)
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.write_phys::<16>(offset, value.to_le_bytes(), now)
    }
}

impl EeBus for BusView<'_> {
    fn scratchpad(&mut self, now: Cycle) -> &mut [u8] {
        let mut fallback = NoPeers;
        let peers: &mut dyn DmaPeers = self.peers.as_deref_mut().unwrap_or(&mut fallback);
        self.bus.scratchpad_with_peers(now, peers)
    }
}

impl Machine {
    /// Creates a powered-on console with every memory buffer allocated once at
    /// power-on so nothing allocates while running.
    #[must_use]
    pub fn new(power_on: PowerOn, pal: bool) -> Self {
        let mut m = Self {
            now: 0,
            slice_cycles: DEFAULT_PROCESSOR_SLICE,
            iop_active: true,
            vu0_micro_active: false,
            vu1_micro_active: false,
            deadline: Deadline::default(),
            frame_clock: FrameClock::new(VideoStandard::from_pal(pal)),
            headless: false,
            ee: ps2_ee::Ee::new(),
            bus: ps2_bus::Bus::new(power_on.ram_fill, pal),
            vus: ps2_vu::Vus {
                vu0: ps2_vu::Vu {
                    at: 0,
                    code: vec![0; ps2_vu::VU0_MEM_LEN],
                    data: vec![0; ps2_vu::VU0_MEM_LEN],
                },
                vu1: ps2_vu::Vu {
                    at: 0,
                    code: vec![0; ps2_vu::VU1_MEM_LEN],
                    data: vec![0; ps2_vu::VU1_MEM_LEN],
                },
            },
            vifs: ps2_vif::Vifs::default(),
            gif: ps2_gif::Gif::default(),
            gs: ps2_gs::Gs { at: 0, vram: vec![0; ps2_gs::VRAM_LEN], privileged: [0; 19] },
            ipu: ps2_ipu::Ipu::default(),
            sif: ps2_sif::Sif::default(),
            iop: ps2_iop::Iop {
                ram: vec![power_on.ram_fill; ps2_iop::RAM_LEN],
                ..ps2_iop::Iop::default()
            },
            spu2: ps2_spu2::Spu2 { at: 0, ram: vec![0; ps2_spu2::RAM_LEN] },
            cdvd: ps2_cdvd::Cdvd::default(),
            sio2: ps2_sio2::Sio2::default(),
        };
        m.refresh_deadline();
        m
    }

    /// Creates a powered-on console from [`Settings`].
    #[must_use]
    pub fn with_settings(settings: Settings) -> Self {
        Self::new(settings.power_on, settings.video.is_pal())
    }

    /// Resets every hardware part back to power-on state while reusing
    /// allocated memory buffers (no heap allocation).
    pub fn reset(&mut self, power_on: PowerOn) {
        self.now = 0;
        self.slice_cycles = DEFAULT_PROCESSOR_SLICE;
        self.iop_active = true;
        self.vu0_micro_active = false;
        self.vu1_micro_active = false;
        self.ee.reset();
        self.bus.reset(power_on.ram_fill);
        self.vus.vu0.at = 0;
        self.vus.vu0.code.fill(0);
        self.vus.vu0.data.fill(0);
        self.vus.vu1.at = 0;
        self.vus.vu1.code.fill(0);
        self.vus.vu1.data.fill(0);
        self.vifs = ps2_vif::Vifs::default();
        self.gif = ps2_gif::Gif::default();
        self.gs.at = 0;
        self.gs.vram.fill(0);
        self.gs.privileged = [0; 19];
        self.ipu = ps2_ipu::Ipu::default();
        self.sif = ps2_sif::Sif::default();
        self.iop.at = 0;
        self.iop.ram.fill(power_on.ram_fill);
        self.iop.i_stat = 0;
        self.iop.i_mask = 0;
        self.iop.i_ctrl = 0;
        self.iop.raised = 0;
        self.iop.channels = Default::default();
        self.iop.dma_control = [0; 6];
        self.iop.timers = Default::default();
        self.spu2.at = 0;
        self.spu2.ram.fill(0);
        self.cdvd = ps2_cdvd::Cdvd::default();
        self.sio2 = ps2_sio2::Sio2::default();
        self.frame_clock = FrameClock::new(self.video_standard());
        self.refresh_deadline();
    }

    /// Sideloads an ELF32 little-endian MIPS executable straight into EE main
    /// RAM (no BIOS required) using default power-on RAM fill (`0`) and
    /// [`DEFAULT_SIDELOAD_SP`].
    ///
    /// Validation completes before resetting or writing RAM, so a refused ELF
    /// leaves the console unchanged.
    ///
    /// # Errors
    /// Returns [`ElfError`] if the image is not a valid ELF32 little-endian
    /// MIPS executable targeting EE main RAM.
    pub fn load_elf(&mut self, bytes: &[u8]) -> Result<LoadedElf, ElfError> {
        self.load_elf_with_options(bytes, PowerOn::default(), DEFAULT_SIDELOAD_SP)
    }

    /// Sideloads an ELF32 little-endian MIPS executable straight into EE main
    /// RAM (no BIOS required) with explicit [`PowerOn`] fill and initial `$sp`.
    ///
    /// Configures the Emotion Engine with `pc = e_entry`, `next_pc = e_entry + 4`,
    /// `$sp = initial_sp`, COP0 `Status` in kernel mode with coprocessors 0..2
    /// and `EI`/`DI` enabled, and disjoint TLB entries covering the virtual
    /// windows documented in ps2tek ("Memory Map").
    ///
    /// # Errors
    /// Returns [`ElfError`] if the image is not a valid ELF32 little-endian
    /// MIPS executable targeting EE main RAM.
    pub fn load_elf_with_options(
        &mut self,
        bytes: &[u8],
        power_on: PowerOn,
        initial_sp: u32,
    ) -> Result<LoadedElf, ElfError> {
        let _ = elf::parse(bytes)?;
        self.reset(power_on);
        let loaded = elf::load_into_ram(bytes, &mut self.bus.ram)?;
        self.ee.pc = loaded.entry;
        self.ee.next_pc = loaded.entry.wrapping_add(4);
        self.ee.in_delay_slot = false;
        self.ee.gpr[29].set_lo_u64(u64::from(initial_sp));
        // Sideload harness setup (no BIOS): kernel mode (KSU=0, ERL=0, EXL=0),
        // normal vectors (BEV=0), coprocessors 0..2 usable, EI/DI allowed,
        // interrupts masked until the program enables them.
        self.ee.cop0.status = status::CU0 | status::CU1 | status::CU2 | status::EDI;
        install_sideload_tlb(&mut self.ee.cop0);
        self.refresh_deadline();
        Ok(loaded)
    }

    /// Enables or disables headless mode (skips host picture/sound rendering
    /// without altering guest-visible hardware state).
    pub const fn set_headless(&mut self, headless: bool) {
        self.headless = headless;
    }

    /// Whether headless mode is enabled.
    #[must_use]
    pub const fn is_headless(&self) -> bool {
        self.headless
    }

    /// Video standard configured on the bus and frame clock.
    #[must_use]
    pub const fn video_standard(&self) -> VideoStandard {
        VideoStandard::from_pal(self.bus.pal)
    }

    /// Current scanline and vertical-blank clock.
    #[must_use]
    pub const fn frame_clock(&self) -> &FrameClock {
        &self.frame_clock
    }

    /// Current Emotion Engine program counter.
    #[must_use]
    pub const fn pc(&self) -> u32 {
        self.ee.pc
    }

    /// EE main RAM (32 MB).
    #[must_use]
    pub fn ram(&self) -> &[u8] {
        &self.bus.ram
    }

    /// EE scratchpad RAM (16 KB).
    #[must_use]
    pub fn scratchpad(&self) -> &[u8] {
        &self.bus.scratchpad
    }

    /// Latest rendered picture bytes (empty until `ps2-gs` renders frames).
    #[must_use]
    pub fn picture(&self) -> &[u8] {
        &[]
    }

    /// Latest audio samples (empty until `ps2-spu2` renders samples).
    #[must_use]
    pub fn sound(&self) -> &[i16] {
        &[]
    }

    /// Bytes written to EE `KPUTCHAR` (`0x1000_F180`) since reset or last clear.
    #[must_use]
    pub fn kputchar_output(&self) -> &[u8] {
        self.bus.kputchar_output()
    }

    /// Saves or loads the core's own section (`PS2 `).
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, _version| {
            io.io(self);
            if io.loading() && io.failed().is_none() && self.slice_cycles == 0 {
                io.fail("PS2 slice_cycles must be non-zero");
            }
        });
    }

    /// Saves all 13 sections in [`SECTIONS`] order into `io`.
    pub fn save_all(&mut self, io: &mut StateIo) {
        if !io.loading() {
            let mut no_peers = NoPeers;
            self.catch_up_frame_clock(self.now, &mut no_peers);
        }
        self.state_section(io);
        self.ee.state_section(io);
        self.bus.state_section(io);
        self.vus.state_section(io);
        self.vifs.state_section(io);
        self.gif.state_section(io);
        self.gs.state_section(io);
        self.ipu.state_section(io);
        self.sif.state_section(io);
        self.iop.state_section(io);
        self.spu2.state_section(io);
        self.cdvd.state_section(io);
        self.sio2.state_section(io);
    }

    /// Saves all 13 sections in [`SECTIONS`] order into a newly allocated buffer.
    #[must_use]
    pub fn save_state(&mut self) -> Vec<u8> {
        let mut buf = Vec::new();
        self.save_state_into(&mut buf);
        buf
    }

    /// Saves all 13 sections in [`SECTIONS`] order, reusing `buf`'s capacity.
    pub fn save_state_into(&mut self, buf: &mut Vec<u8>) {
        let mut io = StateIo::save_into(std::mem::take(buf));
        self.save_all(&mut io);
        *buf = io.into_bytes();
    }

    /// Checks and loads a complete 13-section savestate atomically: if the
    /// stream is malformed, out of order, or fails validation, `self` is left
    /// untouched (`docs/savestates.md`).
    ///
    /// # Errors
    /// Returns a description of why the savestate could not be loaded.
    pub fn load_all(&mut self, bytes: &[u8]) -> Result<(), String> {
        let tags = forge_state::check(bytes)?;
        if tags.as_slice() != SECTIONS.as_slice() {
            return Err("the savestate sections do not match this core".into());
        }
        let mut staged = self.clone();
        let mut io = StateIo::load(bytes.to_vec());
        staged.save_all(&mut io);
        if let Some(why) = io.failed() {
            return Err(why.to_owned());
        }
        staged.frame_clock = FrameClock::at_cycle(staged.now, staged.video_standard());
        staged.refresh_deadline();
        *self = staged;
        Ok(())
    }

    /// The one deadline the Emotion Engine's loop compares with.
    #[must_use]
    pub const fn deadline(&self) -> Deadline {
        self.deadline
    }

    /// Whether the interrupt controller asserts INT0 to the EE.
    #[must_use]
    pub const fn int0_asserted(&self) -> bool {
        self.bus.int0_asserted()
    }

    /// Whether the DMAC asserts INT1 to the EE.
    #[must_use]
    pub const fn int1_asserted(&self) -> bool {
        self.bus.int1_asserted()
    }

    /// Current value of COP0 condition line `CPCOND0`.
    #[must_use]
    pub const fn cpcond0(&self) -> bool {
        self.bus.cpcond0()
    }

    /// Sets the slice length for the other processors (must be at least 1 EE
    /// cycle) and refreshes the deadline.
    pub fn set_slice_cycles(&mut self, slice_cycles: Cycle) {
        self.slice_cycles = slice_cycles.max(1);
        self.refresh_deadline();
    }

    /// Next slice deadline for the I/O processor, or [`NEVER`] when inactive.
    #[must_use]
    pub const fn iop_next_event(&self) -> Cycle {
        if self.iop_active { self.iop.at.saturating_add(self.slice_cycles) } else { NEVER }
    }

    /// Next slice deadline for VU0 in micro mode, or [`NEVER`] when idle.
    #[must_use]
    pub const fn vu0_next_event(&self) -> Cycle {
        if self.vu0_micro_active {
            self.vus.vu0.at.saturating_add(self.slice_cycles)
        } else {
            NEVER
        }
    }

    /// Next slice deadline for VU1 in micro mode, or [`NEVER`] when idle.
    #[must_use]
    pub const fn vu1_next_event(&self) -> Cycle {
        if self.vu1_micro_active {
            self.vus.vu1.at.saturating_add(self.slice_cycles)
        } else {
            NEVER
        }
    }

    /// Synchronizes INT0, INT1, and `CPCOND0` from the bus into the EE's COP0.
    #[inline]
    fn sync_ee_signals(&mut self) {
        self.ee.cop0.set_int0(self.bus.int0_asserted());
        self.ee.cop0.set_int1(self.bus.int1_asserted());
        self.ee.cop0.cpcond0 = self.bus.cpcond0();
    }

    /// Catches up the scanline/VBlank clock to `to` and forwards raised VBlank
    /// lines to the EE INTC and IOP INTC.
    fn catch_up_frame_clock(&mut self, to: Cycle, peers: &mut dyn DmaPeers) {
        if to <= self.frame_clock.at() {
            return;
        }
        self.frame_clock.catch_up(to);
        let mut ee_lines = self.frame_clock.take_ee_lines();
        if ee_lines.0 != 0 {
            self.bus.absorb_lines_with_peers(&mut ee_lines, to, peers);
        }
        self.iop.raised |= self.frame_clock.take_iop_irqs();
    }

    /// Recomputes [`Machine::deadline`] as the earliest next event across all
    /// timed parts and active sliced processors.
    pub fn refresh_deadline(&mut self) {
        self.deadline.clear();
        self.deadline.earlier(self.frame_clock.next_event());
        self.deadline.earlier(self.bus.next_event());
        self.deadline.earlier(self.vu0_next_event());
        self.deadline.earlier(self.vu1_next_event());
        self.deadline.earlier(self.iop_next_event());
    }

    /// Catches up every part whose next event has come at `self.now`, in the
    /// order of [`SECTIONS`], then gathers the earliest next event again.
    pub fn catch_up_due(&mut self) {
        let mut no_peers = NoPeers;
        self.catch_up_due_with_peers(&mut no_peers);
    }

    /// Catches up every due part at `self.now` using `peers` for external EE
    /// DMA channels, in the order of [`SECTIONS`], then refreshes the deadline.
    pub fn catch_up_due_with_peers(&mut self, peers: &mut dyn DmaPeers) {
        let now = self.now;

        if self.frame_clock.next_event() <= now {
            self.catch_up_frame_clock(now, peers);
        }

        // 3. EBUS: timers, DMAC, INTC
        if self.bus.next_event() <= now {
            self.bus.catch_up_with_peers(now, peers);
        }

        // 4. VU: VU0 and VU1 (sliced when running in micro mode)
        if self.vu0_next_event() <= now {
            self.vus.vu0.at = self.vus.vu0.at.max(now);
        }
        if self.vu1_next_event() <= now {
            self.vus.vu1.at = self.vus.vu1.at.max(now);
        }

        // 5..=9. VIF, GIF, GS, IPU, SIF (wired as milestones 3 crates land)

        // 10. IOP (sliced at 8:1 EE-to-IOP ratio)
        if self.iop_next_event() <= now {
            let _iop_cycles = Domain::IOP.own_at(now) - Domain::IOP.own_at(self.iop.at);
            self.iop.at = self.iop.at.max(now);
        }

        // 11..=13. SPU2, CDVD, SIO2 (wired as milestone 3 crates land)

        // If any sibling part just became ready for DMA, wake waiting channels.
        self.bus.poll_dma_peers(now, peers);

        self.sync_ee_signals();
        self.refresh_deadline();
    }

    /// Catches up every part unconditionally to `to` in [`SECTIONS`] order
    /// (for frame boundaries, savestates, and inspection) and refreshes the
    /// deadline.
    pub fn catch_up_all(&mut self, to: Cycle) {
        let mut no_peers = NoPeers;
        self.catch_up_all_with_peers(to, &mut no_peers);
    }

    /// Catches up every part unconditionally to `to` using `peers` for external
    /// EE DMA channels, in [`SECTIONS`] order, and refreshes the deadline.
    pub fn catch_up_all_with_peers(&mut self, to: Cycle, peers: &mut dyn DmaPeers) {
        self.now = self.now.max(to);
        let now = self.now;

        self.catch_up_frame_clock(now, peers);
        self.bus.catch_up_with_peers(now, peers);
        self.vus.vu0.at = self.vus.vu0.at.max(now);
        self.vus.vu1.at = self.vus.vu1.at.max(now);
        self.vifs.vif0.at = self.vifs.vif0.at.max(now);
        self.vifs.vif1.at = self.vifs.vif1.at.max(now);
        self.gif.at = self.gif.at.max(now);
        self.gs.at = self.gs.at.max(now);
        self.ipu.at = self.ipu.at.max(now);
        self.sif.at = self.sif.at.max(now);
        self.iop.at = self.iop.at.max(now);
        self.spu2.at = self.spu2.at.max(now);
        self.cdvd.at = self.cdvd.at.max(now);
        self.sio2.at = self.sio2.at.max(now);
        self.bus.poll_dma_peers(now, peers);
        self.sync_ee_signals();
        self.refresh_deadline();
    }

    /// Splits `self.ee` from a [`BusView`] borrowing the rest of the machine.
    pub fn split_ee(&mut self) -> (&mut ps2_ee::Ee, BusView<'_>) {
        (
            &mut self.ee,
            BusView {
                bus: &mut self.bus,
                vus: &mut self.vus,
                vifs: &mut self.vifs,
                gif: &mut self.gif,
                gs: &mut self.gs,
                ipu: &mut self.ipu,
                sif: &mut self.sif,
                iop: &mut self.iop,
                spu2: &mut self.spu2,
                cdvd: &mut self.cdvd,
                sio2: &mut self.sio2,
                deadline: &mut self.deadline,
                slice_cycles: self.slice_cycles,
                iop_active: self.iop_active,
                vu0_micro_active: self.vu0_micro_active,
                vu1_micro_active: self.vu1_micro_active,
                peers: None,
            },
        )
    }

    /// Splits `self.ee` from a [`BusView`] wired to `peers` for external DMA.
    pub fn split_ee_with_peers<'a>(
        &'a mut self,
        peers: &'a mut dyn DmaPeers,
    ) -> (&'a mut ps2_ee::Ee, BusView<'a>) {
        (
            &mut self.ee,
            BusView {
                bus: &mut self.bus,
                vus: &mut self.vus,
                vifs: &mut self.vifs,
                gif: &mut self.gif,
                gs: &mut self.gs,
                ipu: &mut self.ipu,
                sif: &mut self.sif,
                iop: &mut self.iop,
                spu2: &mut self.spu2,
                cdvd: &mut self.cdvd,
                sio2: &mut self.sio2,
                deadline: &mut self.deadline,
                slice_cycles: self.slice_cycles,
                iop_active: self.iop_active,
                vu0_micro_active: self.vu0_micro_active,
                vu1_micro_active: self.vu1_micro_active,
                peers: Some(peers),
            },
        )
    }

    /// Runs the Emotion Engine's main loop until `self.now >= target`.
    ///
    /// The loop invokes `step_ee` for each instruction, adds the returned EE
    /// cycle count (at least 1) to `self.now`, and compares `self.now` against
    /// the single [`Deadline`] only. Parts are never polled per instruction;
    /// they catch up when the deadline is reached or on a bus access.
    pub fn run_until<F>(&mut self, target: Cycle, step_ee: F) -> Cycle
    where
        F: FnMut(&mut ps2_ee::Ee, &mut BusView<'_>, Cycle) -> Cycle,
    {
        let mut no_peers = NoPeers;
        self.run_until_with_peers(target, &mut no_peers, step_ee)
    }

    /// Runs the Emotion Engine's main loop until `self.now >= target`, using
    /// `peers` for external EE DMA channels.
    pub fn run_until_with_peers<F>(
        &mut self,
        target: Cycle,
        peers: &mut dyn DmaPeers,
        mut step_ee: F,
    ) -> Cycle
    where
        F: FnMut(&mut ps2_ee::Ee, &mut BusView<'_>, Cycle) -> Cycle,
    {
        self.refresh_deadline();
        if self.deadline.reached(self.now) {
            self.catch_up_due_with_peers(peers);
        }
        while self.now < target {
            let now = self.now;
            let cycles = {
                let (ee, mut view) = self.split_ee_with_peers(peers);
                step_ee(ee, &mut view, now).max(1)
            };
            self.now = self.now.saturating_add(cycles);
            if self.deadline.reached(self.now) {
                self.catch_up_due_with_peers(peers);
            }
        }
        self.now
    }

    /// Steps the R5900 Emotion Engine interpreter for one complete video frame
    /// (262 scanlines in NTSC, 312 in PAL; ps2tek, "EE Timers").
    pub fn run_frame(&mut self) {
        let mut no_peers = NoPeers;
        self.run_frame_with_peers(&mut no_peers);
    }

    /// Steps the R5900 Emotion Engine interpreter for one complete video frame,
    /// using `peers` for external EE DMA channels.
    pub fn run_frame_with_peers(&mut self, peers: &mut dyn DmaPeers) {
        let frame_end = self.now.saturating_add(self.frame_clock.cycles_per_frame());
        self.run_ee_until_with_peers(frame_end, peers);
    }

    /// Runs the R5900 Emotion Engine interpreter until `self.now >= target`,
    /// keeping `ee.at` synchronized and comparing only against the single
    /// [`Deadline`] inside the instruction loop.
    pub fn run_ee_until_with_peers(&mut self, target: Cycle, peers: &mut dyn DmaPeers) -> Cycle {
        self.ee.at = self.now;
        self.sync_ee_signals();
        self.refresh_deadline();
        if self.deadline.reached(self.now) {
            self.catch_up_due_with_peers(peers);
        }
        while self.now < target {
            let cycles = {
                let (ee, mut view) = self.split_ee_with_peers(peers);
                ee.cop0.set_int0(view.int0_asserted());
                ee.cop0.set_int1(view.int1_asserted());
                ee.cop0.cpcond0 = view.cpcond0();
                ee.step(&mut view).max(1)
            };
            self.now = self.now.saturating_add(cycles);
            self.ee.at = self.now;
            if self.deadline.reached(self.now) {
                self.catch_up_due_with_peers(peers);
            }
        }
        self.now
    }

    /// Runs the R5900 Emotion Engine headlessly for up to `max_frames` frames
    /// (and at most `max_cycles` EE cycles if given), optionally stopping
    /// immediately when `self.ee.pc == target_pc`.
    #[must_use]
    pub fn run_headless(
        &mut self,
        max_frames: usize,
        max_cycles: Option<Cycle>,
        target_pc: Option<u32>,
    ) -> RunSummary {
        let mut no_peers = NoPeers;
        self.run_headless_with_peers(max_frames, max_cycles, target_pc, &mut no_peers)
    }

    /// Runs headlessly for up to `max_frames` frames (and at most `max_cycles`
    /// EE cycles if given), stopping as soon as `self.ee.pc == target_pc`.
    #[must_use]
    pub fn run_until_pc(
        &mut self,
        target_pc: u32,
        max_frames: usize,
        max_cycles: Option<Cycle>,
    ) -> RunSummary {
        self.run_headless(max_frames, max_cycles, Some(target_pc))
    }

    /// Runs the R5900 Emotion Engine headlessly using `peers` for external EE
    /// DMA channels, stopping on `target_pc`, `max_cycles`, or `max_frames`.
    #[must_use]
    pub fn run_headless_with_peers(
        &mut self,
        max_frames: usize,
        max_cycles: Option<Cycle>,
        target_pc: Option<u32>,
        peers: &mut dyn DmaPeers,
    ) -> RunSummary {
        let start_cycle = self.now;
        self.ee.at = self.now;
        self.sync_ee_signals();
        self.refresh_deadline();
        if self.deadline.reached(self.now) {
            self.catch_up_due_with_peers(peers);
        }
        if target_pc == Some(self.ee.pc) {
            return RunSummary {
                stop: StopReason::ReachedPc,
                frames: 0,
                cycles: 0,
                pc: self.ee.pc,
            };
        }
        let cpf = self.frame_clock.cycles_per_frame();
        let cycle_cap = max_cycles.map(|limit| start_cycle.saturating_add(limit));
        let mut frames_done = 0usize;

        while frames_done < max_frames {
            let frame_end = self.now.saturating_add(cpf);
            let segment_end = cycle_cap.map_or(frame_end, |cap| frame_end.min(cap));
            while self.now < segment_end {
                let cycles = {
                    let (ee, mut view) = self.split_ee_with_peers(peers);
                    ee.cop0.set_int0(view.int0_asserted());
                    ee.cop0.set_int1(view.int1_asserted());
                    ee.cop0.cpcond0 = view.cpcond0();
                    ee.step(&mut view).max(1)
                };
                self.now = self.now.saturating_add(cycles);
                self.ee.at = self.now;
                if self.deadline.reached(self.now) {
                    self.catch_up_due_with_peers(peers);
                }
                if target_pc == Some(self.ee.pc) {
                    return RunSummary {
                        stop: StopReason::ReachedPc,
                        frames: frames_done,
                        cycles: self.now - start_cycle,
                        pc: self.ee.pc,
                    };
                }
            }
            if self.now >= frame_end {
                frames_done += 1;
            }
            if let Some(cap) = cycle_cap
                && self.now >= cap
            {
                return RunSummary {
                    stop: StopReason::CycleLimit,
                    frames: frames_done,
                    cycles: self.now - start_cycle,
                    pc: self.ee.pc,
                };
            }
        }

        RunSummary {
            stop: StopReason::FrameLimit,
            frames: frames_done,
            cycles: self.now - start_cycle,
            pc: self.ee.pc,
        }
    }
}

/// Builds a global paired TLB entry covering `[vaddr, vaddr + 2 * page_size)`
/// with both even and odd pages valid and dirty (MIPS R4000 Ch. 4; ps2tek,
/// "EE COP0 Memory Management").
const fn tlb_pair(vaddr: u32, paddr0: u32, paddr1: u32, mask: u16, cache: u8) -> TlbEntry {
    TlbEntry {
        mask,
        vpn2: vaddr >> 13,
        asid: 0,
        global: true,
        scratchpad: false,
        pfn0: paddr0 >> 12,
        c0: cache,
        d0: true,
        v0: true,
        pfn1: paddr1 >> 12,
        c1: cache,
        d1: true,
        v1: true,
    }
}

/// Installs disjoint TLB entries covering the Emotion Engine's documented
/// `kuseg` virtual windows for BIOS-free ELF sideloading (ps2tek, "Memory Map"
/// and "EE COP0 Memory Management"):
/// - `0x0000_0000..0x0200_0000`: 32 MB cached main RAM (`c = 3`)
/// - `0x2000_0000..0x2200_0000`: 32 MB uncached main RAM (`c = 2`)
/// - `0x3010_0000..0x3200_0000`: 31 MB uncached accelerated main RAM (`c = 7`)
/// - `0x1000_0000..0x1400_0000`, `0x1C00_0000..0x2000_0000`: I/O, VU, GS, IOP RAM, ROM (`c = 2`)
/// - `0x7000_0000..0x7000_4000`: 16 KB scratchpad (`EntryLo0.S = 1`)
fn install_sideload_tlb(cop0: &mut Cop0) {
    // PageMask >> 13 values (ps2tek, "EE COP0 Memory Management"):
    // 16 KB = 0x003, 1 MB = 0x0FF, 4 MB = 0x3FF, 16 MB = 0xFFF.
    const MASK_16KB: u16 = 0x003;
    const MASK_1MB: u16 = 0x0FF;
    const MASK_4MB: u16 = 0x3FF;
    const MASK_16MB: u16 = 0xFFF;
    const UNCACHED: u8 = 2;
    const CACHED: u8 = 3;
    const UNCACHED_ACCEL: u8 = 7;

    let entries = [
        // 32 MB cached main RAM (00000000h..01FFFFFFh).
        tlb_pair(0x0000_0000, 0x0000_0000, 0x0100_0000, MASK_16MB, CACHED),
        // 32 MB uncached main RAM (20000000h..21FFFFFFh).
        tlb_pair(0x2000_0000, 0x0000_0000, 0x0100_0000, MASK_16MB, UNCACHED),
        // 31 MB uncached accelerated main RAM (30100000h..31FFFFFFh):
        // 30000000h..300FFFFFh stays invalid (even page v0 = false).
        TlbEntry {
            mask: MASK_1MB,
            vpn2: 0x3000_0000 >> 13,
            asid: 0,
            global: true,
            scratchpad: false,
            pfn0: 0,
            c0: UNCACHED_ACCEL,
            d0: false,
            v0: false,
            pfn1: 0x0010_0000 >> 12,
            c1: UNCACHED_ACCEL,
            d1: true,
            v1: true,
        },
        tlb_pair(0x3020_0000, 0x0020_0000, 0x0030_0000, MASK_1MB, UNCACHED_ACCEL),
        tlb_pair(0x3040_0000, 0x0040_0000, 0x0050_0000, MASK_1MB, UNCACHED_ACCEL),
        tlb_pair(0x3060_0000, 0x0060_0000, 0x0070_0000, MASK_1MB, UNCACHED_ACCEL),
        tlb_pair(0x3080_0000, 0x0080_0000, 0x00C0_0000, MASK_4MB, UNCACHED_ACCEL),
        tlb_pair(0x3100_0000, 0x0100_0000, 0x0140_0000, MASK_4MB, UNCACHED_ACCEL),
        tlb_pair(0x3180_0000, 0x0180_0000, 0x01C0_0000, MASK_4MB, UNCACHED_ACCEL),
        // I/O registers + VU0/VU1 (10000000h..11FFFFFFh).
        tlb_pair(0x1000_0000, 0x1000_0000, 0x1100_0000, MASK_16MB, UNCACHED),
        // GS privileged registers (12000000h..13FFFFFFh).
        tlb_pair(0x1200_0000, 0x1200_0000, 0x1300_0000, MASK_16MB, UNCACHED),
        // IOP RAM (1C000000h..1DFFFFFFh).
        tlb_pair(0x1C00_0000, 0x1C00_0000, 0x1D00_0000, MASK_16MB, UNCACHED),
        // BIOS ROM region (1E000000h..1FFFFFFFh, ROM at 1FC00000h).
        tlb_pair(0x1E00_0000, 0x1E00_0000, 0x1F00_0000, MASK_16MB, UNCACHED),
        // 16 KB scratchpad RAM (70000000h..70003FFFh, EntryLo0.S = 1).
        TlbEntry {
            mask: MASK_16KB,
            vpn2: 0x7000_0000 >> 13,
            asid: 0,
            global: true,
            scratchpad: true,
            pfn0: 0,
            c0: UNCACHED,
            d0: true,
            v0: true,
            pfn1: 0,
            c1: UNCACHED,
            d1: false,
            v1: false,
        },
    ];
    for (slot, entry) in entries.into_iter().enumerate() {
        cop0.tlb[slot] = entry;
    }
}

impl Device for Machine {
    fn read8(&mut self, offset: u32, now: Cycle) -> (u8, Cost) {
        self.split_ee().1.read8(offset, now)
    }

    fn read16(&mut self, offset: u32, now: Cycle) -> (u16, Cost) {
        self.split_ee().1.read16(offset, now)
    }

    fn read32(&mut self, offset: u32, now: Cycle) -> (u32, Cost) {
        self.split_ee().1.read32(offset, now)
    }

    fn read64(&mut self, offset: u32, now: Cycle) -> (u64, Cost) {
        self.split_ee().1.read64(offset, now)
    }

    fn read128(&mut self, offset: u32, now: Cycle) -> (u128, Cost) {
        self.split_ee().1.read128(offset, now)
    }

    fn write8(&mut self, offset: u32, value: u8, now: Cycle) -> Cost {
        self.split_ee().1.write8(offset, value, now)
    }

    fn write16(&mut self, offset: u32, value: u16, now: Cycle) -> Cost {
        self.split_ee().1.write16(offset, value, now)
    }

    fn write32(&mut self, offset: u32, value: u32, now: Cycle) -> Cost {
        self.split_ee().1.write32(offset, value, now)
    }

    fn write64(&mut self, offset: u32, value: u64, now: Cycle) -> Cost {
        self.split_ee().1.write64(offset, value, now)
    }

    fn write128(&mut self, offset: u32, value: u128, now: Cycle) -> Cost {
        self.split_ee().1.write128(offset, value, now)
    }
}

impl EeBus for Machine {
    fn scratchpad(&mut self, now: Cycle) -> &mut [u8] {
        self.bus.scratchpad(now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_bus::dmac;
    use ps2_bus::timer;
    use ps2_types::dma::{Direction, DmaPeer, EeChannel, Qword};
    use ps2_types::irq::EeIrq;

    #[test]
    fn every_section_has_a_tag_of_its_own() {
        for (i, a) in SECTIONS.iter().enumerate() {
            for b in &SECTIONS[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn the_saved_layout_of_the_core_is_pinned() {
        let mut io = StateIo::probe();
        Machine::default().state_section(&mut io);
        assert_eq!(io.shape(), "PS2 v1{8,8,1,1,1,}");
    }

    #[test]
    fn two_consoles_are_turned_on_alike_by_default() {
        assert_eq!(PowerOn::default(), PowerOn { ram_fill: 0, seed: 0 });
    }

    #[test]
    fn the_ee_loop_catches_up_at_the_deadline_and_not_every_instruction() {
        let mut m = Machine::new(PowerOn::default(), false);
        m.iop_active = false;
        // Enable Timer 0: bus clock (2 EE cycles/tick), CUE + CMPE, COMP = 25 -> fires at cycle 50.
        m.write32(0x1000_0020, 25, 0);
        m.write32(0x1000_0010, timer::MODE_CUE | timer::MODE_CMPE, 0);
        // Enable Timer 0 in INTC_MASK (bit 9).
        m.write32(0x1000_F010, 1 << (EeIrq::Timer0 as u32), 0);
        assert_eq!(m.deadline().at(), 50);

        let mut bus_at_during_loop = Vec::new();
        m.run_until(60, |_ee, view, now| {
            if now == 20 || now == 49 || now == 55 {
                bus_at_during_loop.push((now, view.bus.at, view.int0_asserted()));
            }
            1
        });

        // At cycles 20 and 49 the bus has NOT been caught up yet; at cycle 55 it
        // caught up at the deadline (50) and INT0 is now asserted.
        assert_eq!(bus_at_during_loop, vec![(20, 0, false), (49, 0, false), (55, 50, true)]);
        assert!(m.int0_asserted());
    }

    #[test]
    fn writing_an_earlier_timer_moves_the_deadline_earlier_inside_the_loop() {
        let mut m = Machine::new(PowerOn::default(), false);
        m.iop_active = false;
        m.write32(0x1000_F010, 1 << (EeIrq::Timer0 as u32), 0);

        let mut int0_seen_at = None;
        m.run_until(40, |_ee, view, now| {
            if now == 10 {
                // Program Timer 0 for 5 ticks (10 EE cycles -> fires at cycle 20).
                view.write32(0x1000_0020, 5, now);
                view.write32(0x1000_0010, timer::MODE_CUE | timer::MODE_CMPE, now);
                assert_eq!(view.deadline().at(), 20);
            }
            if int0_seen_at.is_none() && view.int0_asserted() {
                int0_seen_at = Some(now);
            }
            1
        });

        // Timer fired at cycle 20, so INT0 is visible immediately at cycle 20.
        assert_eq!(int0_seen_at, Some(20));
    }

    #[test]
    fn iop_and_vus_catch_up_at_their_slice_and_on_shared_access() {
        let mut m = Machine::new(PowerOn::default(), false);
        m.set_slice_cycles(64);
        m.vu0_micro_active = true;
        m.vu1_micro_active = false;

        // First slice deadline is 64.
        assert_eq!(m.deadline().at(), 64);

        // EE accesses IOP RAM at cycle 20 -> catches IOP up to 20 immediately,
        // leaving VU0 untouched until its slice at 64.
        m.write32(0x1C00_0000, 0x1234_5678, 20);
        assert_eq!(m.iop.at, 20);
        assert_eq!(m.vus.vu0.at, 0);
        assert_eq!(m.read32(0x1C00_0000, 20).0, 0x1234_5678);

        // EE accesses VU0 data memory at cycle 30 -> catches VU0 up to 30.
        m.write32(0x1100_4000, 0xDEAD_BEEF, 30);
        assert_eq!(m.vus.vu0.at, 30);
        assert_eq!(m.read32(0x1100_4000, 30).0, 0xDEAD_BEEF);

        // Run to cycle 160 without touching IOP or VU0: slices fire and catch
        // them up at least once per 64 EE cycles.
        m.now = 30;
        m.run_until(160, |_ee, _view, _now| 1);
        assert!(m.iop.at >= 160 - 64 && m.iop.at <= 160);
        assert!(m.vus.vu0.at >= 160 - 64 && m.vus.vu0.at <= 160);
        // Inactive VU1 was not stepped by the slice rule.
        assert_eq!(m.vus.vu1.at, 0);
    }

    #[test]
    fn accessing_sif_catches_up_the_iop_immediately() {
        let mut m = Machine::new(PowerOn::default(), false);
        m.set_slice_cycles(500);
        assert_eq!(m.iop.at, 0);
        let _ = m.read32(0x1000_F200, 123);
        assert_eq!(m.iop.at, 123);
        assert_eq!(m.sif.at, 123);
    }

    struct SinkPeer {
        received: Vec<Qword>,
        ended: bool,
    }

    impl DmaPeer for SinkPeer {
        fn dreq(&mut self, _now: Cycle) -> bool {
            true
        }
        fn transfer_qwords(&mut self, dir: Direction, data: &mut [Qword], _now: Cycle) -> usize {
            assert_eq!(dir, Direction::ToPeer);
            self.received.extend_from_slice(data);
            data.len()
        }
        fn end(&mut self, _now: Cycle) {
            self.ended = true;
        }
    }

    struct OnePeer {
        channel: EeChannel,
        peer: SinkPeer,
    }

    impl DmaPeers for OnePeer {
        fn peer(&mut self, channel: EeChannel) -> Option<&mut dyn DmaPeer> {
            if channel == self.channel { Some(&mut self.peer) } else { None }
        }
    }

    #[test]
    fn dmac_transfer_runs_through_the_core_loop_and_raises_int1() {
        let mut m = Machine::new(PowerOn::default(), false);
        m.iop_active = false;
        // Write 2 quadwords into RAM at 0x100.
        m.write128(0x100, 0x1111_2222_3333_4444_5555_6666_7777_8888, 0);
        m.write128(0x110, 0xAAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000_1111, 0);

        // Enable DMAC and unmask GIF channel (ch 2) interrupt in D_STAT.
        m.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
        m.write32(0x1000_E010, 1 << (16 + EeChannel::Gif as u32), 0);
        // Program GIF channel (1000A000h): MADR=0x100, QWC=2, normal mode, STR=1.
        m.write32(0x1000_A010, 0x100, 0);
        m.write32(0x1000_A020, 2, 0);
        m.write32(0x1000_A000, dmac::CHCR_STR, 0);

        let mut peers = OnePeer {
            channel: EeChannel::Gif,
            peer: SinkPeer { received: Vec::new(), ended: false },
        };

        m.run_until_with_peers(20, &mut peers, |_ee, _view, _now| 1);

        assert_eq!(peers.peer.received.len(), 2);
        assert_eq!(peers.peer.received[0], 0x1111_2222_3333_4444_5555_6666_7777_8888);
        assert_eq!(peers.peer.received[1], 0xAAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000_1111);
        assert!(peers.peer.ended);
        assert!(m.int1_asserted());
    }

    #[test]
    fn a_full_machine_savestate_round_trips_and_rejects_bad_data() {
        let mut original = Machine::new(PowerOn { ram_fill: 0x5A, seed: 0 }, true);
        original.now = 1234;
        original.set_slice_cycles(128);
        original.vu0_micro_active = true;
        original.write32(0x0000_0040, 0xCAFE_BABE, 10);
        original.write32(0x1000_0020, 0x42, 10);

        let mut io = StateIo::save();
        original.save_all(&mut io);
        assert_eq!(io.failed(), None);
        let bytes = io.into_bytes();

        let mut restored = Machine::new(PowerOn::default(), false);
        assert_eq!(restored.load_all(&bytes), Ok(()));
        assert_eq!(restored, original);

        // Truncated state fails and leaves the live machine unchanged.
        let snapshot = restored.clone();
        assert!(restored.load_all(&bytes[..bytes.len() - 8]).is_err());
        assert_eq!(restored, snapshot);
    }

    fn encode_words(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    const fn addiu(rt: u32, rs: u32, imm: i16) -> u32 {
        (9 << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
    }

    const fn ori(rt: u32, rs: u32, imm: u16) -> u32 {
        (13 << 26) | (rs << 21) | (rt << 16) | (imm as u32)
    }

    const fn lui(rt: u32, imm: u16) -> u32 {
        (15 << 26) | (rt << 16) | (imm as u32)
    }

    const fn sw(rt: u32, base: u32, off: i16) -> u32 {
        (43 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
    }

    const fn sb(rt: u32, base: u32, off: i16) -> u32 {
        (40 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
    }

    const fn addu(rd: u32, rs: u32, rt: u32) -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | 33
    }

    const fn bne(rs: u32, rt: u32, off: i16) -> u32 {
        (5 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32)
    }

    const fn beq(rs: u32, rt: u32, off: i16) -> u32 {
        (4 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32)
    }

    #[test]
    fn sideloading_an_elf_copies_it_to_ram_sets_entry_sp_and_tlb_windows() {
        let payload = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let elf = elf::build_test_elf(0x0010_0000, &[(0x0010_0000, &payload, 12)]);
        let mut machine = Machine::with_settings(Settings {
            video: VideoStandard::Ntsc,
            power_on: PowerOn { ram_fill: 0xCC, seed: 0 },
        });
        let loaded = machine
            .load_elf_with_options(&elf, PowerOn { ram_fill: 0xCC, seed: 0 }, 0x01FF_FF00)
            .expect("ELF loads");
        assert_eq!(loaded.entry, 0x0010_0000);
        assert_eq!(machine.pc(), 0x0010_0000);
        assert_eq!(machine.ee.next_pc, 0x0010_0004);
        assert_eq!(machine.ee.gpr[29].lo_u32(), 0x01FF_FF00);
        assert_eq!(&machine.ram()[0x0010_0000..0x0010_0008], &payload);
        assert_eq!(&machine.ram()[0x0010_0008..0x0010_000C], &[0u8; 4]);
        assert_eq!(machine.ram()[0x0010_000C], 0xCC);

        // Verify sideload TLB translates all documented windows and rejects 0x3000_0000.
        use ps2_ee::cop0::{AccessKind, CacheMode, Translation};
        assert_eq!(
            machine.ee.cop0.translate(0x0010_0000, AccessKind::Load),
            Ok(Translation::Physical { phys: 0x0010_0000, cache: CacheMode::Cached })
        );
        assert_eq!(
            machine.ee.cop0.translate(0x2010_0000, AccessKind::Load),
            Ok(Translation::Physical { phys: 0x0010_0000, cache: CacheMode::Uncached })
        );
        assert_eq!(
            machine.ee.cop0.translate(0x3010_0000, AccessKind::Load),
            Ok(Translation::Physical { phys: 0x0010_0000, cache: CacheMode::UncachedAccelerated })
        );
        assert!(machine.ee.cop0.translate(0x3000_0000, AccessKind::Load).is_err());
        assert_eq!(
            machine.ee.cop0.translate(0x7000_0100, AccessKind::Store),
            Ok(Translation::Scratchpad { offset: 0x100 })
        );
        assert_eq!(
            machine.ee.cop0.translate(0x1000_F180, AccessKind::Store),
            Ok(Translation::Physical { phys: 0x1000_F180, cache: CacheMode::Uncached })
        );
    }

    #[test]
    fn sideloaded_r5900_elf_executes_instructions_uses_scratchpad_kputchar_and_reaches_main_loop() {
        // Entry 0x0010_0000:
        //   $t0 = 0 (sum), $t1 = 1 (i), $t2 = 6 (limit)
        // loop (0x0010_000C):
        //   $t0 = $t0 + $t1
        //   $t1 = $t1 + 1
        //   bne $t1, $t2, loop (sum 1..=5 = 15)
        //   nop
        // Store 15 to cached RAM 0x0020_0000, uncached RAM 0x2020_0004,
        // scratchpad 0x7000_0000, emit "OK\n" to KPUTCHAR (0x1000_F180),
        // then spin at main_loop (0x0010_0054).
        let entry = 0x0010_0000u32;
        let program = encode_words(&[
            addiu(8, 0, 0),      // 00: $t0 = 0
            addiu(9, 0, 1),      // 04: $t1 = 1
            addiu(10, 0, 6),     // 08: $t2 = 6
            addu(8, 8, 9),       // 0C: $t0 += $t1
            addiu(9, 9, 1),      // 10: $t1 += 1
            bne(9, 10, -3),      // 14: if $t1 != 6 goto 0x0C
            0,                   // 18: nop (delay slot)
            lui(11, 0x0020),     // 1C: $t3 = 0x0020_0000 (cached RAM)
            sw(8, 11, 0),        // 20: [0x0020_0000] = 15
            lui(12, 0x2020),     // 24: $t4 = 0x2020_0000 (uncached RAM)
            sw(8, 12, 4),        // 28: [0x2020_0004] = 15
            lui(13, 0x7000),     // 2C: $t5 = 0x7000_0000 (scratchpad)
            sw(8, 13, 0),        // 30: [SPR + 0] = 15
            lui(14, 0x1000),     // 34: $t6 = 0x1000_0000
            ori(14, 14, 0xF180), // 38: $t6 = 0x1000_F180 (KPUTCHAR)
            addiu(15, 0, b'O' as i16),
            sb(15, 14, 0), // 40: KPUTCHAR = 'O'
            addiu(15, 0, b'K' as i16),
            sb(15, 14, 0), // 48: KPUTCHAR = 'K'
            addiu(15, 0, b'\n' as i16),
            sb(15, 14, 0), // 50: KPUTCHAR = '\n'
            beq(0, 0, -1), // 54: main_loop: b main_loop
            0,             // 58: nop
        ]);
        let main_loop_pc = entry + 0x54;
        let elf = elf::build_test_elf(entry, &[(entry, &program, program.len() as u32)]);

        let mut machine = Machine::new(PowerOn::default(), false);
        machine.load_elf(&elf).expect("ELF loads");
        let summary = machine.run_until_pc(main_loop_pc, 1, Some(10_000));
        assert_eq!(summary.stop, StopReason::ReachedPc);
        assert_eq!(summary.pc, main_loop_pc);
        assert!(summary.cycles > 0 && summary.cycles < 200);
        assert_eq!(machine.ee.gpr[8].lo_u32(), 15);
        assert_eq!(
            u32::from_le_bytes(machine.ram()[0x0020_0000..0x0020_0004].try_into().unwrap()),
            15
        );
        assert_eq!(
            u32::from_le_bytes(machine.ram()[0x0020_0004..0x0020_0008].try_into().unwrap()),
            15
        );
        assert_eq!(u32::from_le_bytes(machine.scratchpad()[0..4].try_into().unwrap()), 15);
        assert_eq!(machine.kputchar_output(), b"OK\n");
    }

    #[test]
    fn headless_frame_run_and_savestate_reload_are_bit_identical() {
        // Simple R5900 counter loop: increments [0x0020_0000] forever.
        let entry = 0x0010_0000u32;
        let program = encode_words(&[
            lui(8, 0x0020), // 00: $t0 = 0x0020_0000
            addiu(9, 0, 0), // 04: $t1 = 0
            addiu(9, 9, 1), // 08: $t1 += 1
            sw(9, 8, 0),    // 0C: [0x0020_0000] = $t1
            beq(0, 0, -3),  // 10: loop to 0x08
            0,              // 14: nop
        ]);
        let elf = elf::build_test_elf(entry, &[(entry, &program, program.len() as u32)]);

        let mut a = Machine::new(PowerOn::default(), false);
        a.load_elf(&elf).expect("ELF loads");
        // Run 20_000 cycles, save state, run another 20_000 cycles.
        let _ = a.run_headless(1, Some(20_000), None);
        let state = a.save_state();
        let _ = a.run_headless(1, Some(20_000), None);

        let mut b = Machine::new(PowerOn::default(), false);
        b.load_elf(&elf).expect("ELF loads");
        let _ = b.run_headless(1, Some(50_000), None);
        b.load_all(&state).expect("reload succeeds");
        let _ = b.run_headless(1, Some(20_000), None);

        assert_eq!(a.now, b.now);
        assert_eq!(a.pc(), b.pc());
        assert_eq!(a.ram(), b.ram());
        assert_eq!(a.save_state(), b.save_state());
        let counter = u32::from_le_bytes(a.ram()[0x0020_0000..0x0020_0004].try_into().unwrap());
        assert!(counter > 1_000, "R5900 loop should advance counter, got {counter}");
    }
}
