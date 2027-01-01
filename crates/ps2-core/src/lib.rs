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
mod gfx;
pub mod identify;

#[cfg(test)]
mod bios_tests;

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use forge_state::{StateIo, state_struct};
use ps2_bus::DmaPeers;
use ps2_ee::cop0::{Cop0, TlbEntry, status};
use ps2_iop::IopPeripherals;
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device, EeBus};
use ps2_types::cop2::{Cop2, Cop2Outcome};
use ps2_types::dma::{Direction, DmaPeer, EeChannel, IopChannel, IopDmaPeer, Qword};
use ps2_types::gif::{GifPath, GsInput};
use ps2_types::irq::{EeIrq, Lines};
use ps2_types::map::{self, IoBlock, Region};
pub use ps2_types::sched::Deadline;
use ps2_types::sched::{NEVER, Timed};

pub use elf::{ElfError, LoadedElf};
pub use frame::{FrameClock, RunSummary, Settings, StopReason, VideoStandard};
pub use gfx::{GfxMode, GfxStats};
pub use ps2_bus::KPUTCHAR_CAP;
pub use ps2_ee::StepObserver;
pub use ps2_ee::cop0::status as ee_status;
pub use ps2_ee_jit::JitStats;
pub use ps2_iop_jit::IopJitStats;
pub use ps2_vu_jit::VuJitStats;
/// Size of IOP main RAM in bytes (2 MB; `ps2tek`, "Memory Map").
pub const IOP_RAM_LEN: usize = ps2_iop::RAM_LEN;

/// Read-only descriptor of the IOP kernel's stdout ring buffer in IOP RAM.
///
/// Used by [`Machine::run_headless_with_options`] and
/// [`Machine::drain_iop_tty_into`] to stream IOP `IOMAN` `fd=1`/`fd=2` output
/// without ever writing to guest IOP RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IopTtyRing {
    /// Physical IOP RAM address of the monotonically increasing `u32` byte
    /// write counter.
    pub write_pos_addr: u32,
    /// Physical IOP RAM base address of the power-of-two ring buffer.
    pub ring_addr: u32,
    /// Ring buffer size in bytes (must be a non-zero power of two).
    pub ring_size: u32,
}

impl IopTtyRing {
    /// Default IOP TTY ring buffer layout used by `ps2-bios`
    /// (`write_pos = 0x0000_0C00`, `ring = 0x0000_1000`, `size = 0x1000`).
    pub const BIOS_DEFAULT: Self = Self {
        write_pos_addr: ps2_bios::iop_state::STATE_TTY_WRITE_POS as u32,
        ring_addr: ps2_bios::iop_state::IOP_TTY_RING_ADDR,
        ring_size: ps2_bios::iop_state::IOP_TTY_RING_SIZE,
    };
}

/// Options controlling a headless run via [`Machine::run_headless_with_options`].
#[derive(Debug, Default)]
pub struct RunOptions<'a> {
    /// Maximum number of complete video frames to run.
    pub max_frames: usize,
    /// Optional hard EE cycle limit.
    pub max_cycles: Option<Cycle>,
    /// Optional target EE PC that ends the run with [`StopReason::ReachedPc`].
    pub target_pc: Option<u32>,
    /// Optional exit EE PC (e.g. BIOS launcher wait loop) that ends the run
    /// with [`StopReason::Exited`].
    pub exit_pc: Option<u32>,
    /// Optional host sink receiving streamed `KPUTCHAR` (and
    /// [`Self::iop_tty_ring`]) output bytes without truncating at
    /// [`KPUTCHAR_CAP`].
    pub kputchar_sink: Option<&'a mut Vec<u8>>,
    /// Optional read-only IOP kernel TTY ring descriptor drained into
    /// [`Self::kputchar_sink`] whenever both are `Some`.
    pub iop_tty_ring: Option<IopTtyRing>,
}

/// Default initial EE stack pointer (`$sp`, `$29`) when sideloading an ELF
/// without a BIOS: top of the 32 MB EE main RAM, 16-byte aligned.
///
/// This is a sideload convenience for bare-metal ELFs, not a hardware reset
/// value (callers may override it via [`Machine::load_elf_with_options`]).
pub const DEFAULT_SIDELOAD_SP: u32 = elf::EE_RAM_LEN as u32;

/// The savestate section's tag for what the core itself keeps.
pub const SECTION: [u8; 4] = *b"PS2 ";
/// The savestate section's version.
pub const VERSION: u32 = 2;

/// Default slice length in EE cycles for the other processors (IOP, VU0 and
/// VU1 in micro mode).
///
/// Not known: custom SIF ELFs, ps2autotests' VU tests and games will settle
/// how short a slice must be (`docs/architecture.md`).
pub const DEFAULT_PROCESSOR_SLICE: Cycle = 4096;

/// VU1's default slice while it runs with the DMAC ([`GfxMode::Lockstep`] and the
/// interpreters). VIF1 and the GS's interrupts wait for its end, and with 4,096 a list
/// of short programs takes so long that games miss fields.
const DEFAULT_VU1_SLICE: Cycle = 256;

/// Default EE-cycle slice between unsolicited IOP catch-ups (`4,096` IOP cycles
/// at 8:1, matching `ps2-iop`'s `DEFAULT_SLICE_EE_CYCLES`, ~150 slices/frame
/// instead of ~600). Hardware IRQs, IOP DMA DREQ, IOP timers, and any EE SIF
/// access still wake the IOP at the exact cycle. Explicit
/// [`Machine::set_slice_cycles`] overrides remain honored verbatim.
const DEFAULT_IOP_SLICE: Cycle = 32_768;

#[inline]
const fn effective_iop_slice(slice_cycles: Cycle) -> Cycle {
    if slice_cycles == DEFAULT_PROCESSOR_SLICE { DEFAULT_IOP_SLICE } else { slice_cycles }
}

#[inline]
const fn effective_vu1_slice(slice_cycles: Cycle) -> Cycle {
    if slice_cycles == DEFAULT_PROCESSOR_SLICE { DEFAULT_VU1_SLICE } else { slice_cycles }
}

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

/// Emotion Engine CPU execution backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CpuMode {
    /// Use the native dynamic recompiler when available on this host, falling
    /// back transparently to the pure-Rust interpreter otherwise.
    #[default]
    Jit,
    /// Force the pure-Rust R5900 interpreter.
    Interpreter,
}

/// Non-serialized host-local EE JIT slot ignored by savestates and equality.
#[derive(Default)]
struct EeJitSlot {
    jit: Option<Box<ps2_ee_jit::EeJit>>,
    init_attempted: bool,
    fast_math: bool,
}

impl EeJitSlot {
    fn get_or_init(&mut self) -> Option<&mut ps2_ee_jit::EeJit> {
        if !self.init_attempted {
            self.init_attempted = true;
            self.jit = ps2_ee_jit::EeJit::new().ok().map(|mut j| {
                j.set_fast_math(self.fast_math);
                Box::new(j)
            });
        }
        self.jit.as_deref_mut()
    }

    fn set_fast_math(&mut self, on: bool) {
        self.fast_math = on;
        if let Some(jit) = self.jit.as_deref_mut() {
            jit.set_fast_math(on);
        }
    }

    fn invalidate_all(&mut self) {
        if let Some(jit) = self.jit.as_deref_mut() {
            jit.invalidate_all();
        }
    }
}

impl Clone for EeJitSlot {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl fmt::Debug for EeJitSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.jit.is_some() { "EeJitSlot(active)" } else { "EeJitSlot(none)" })
    }
}

impl PartialEq for EeJitSlot {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for EeJitSlot {}

/// Non-serialized host-local IOP R3000A JIT slot ignored by savestates and equality.
#[derive(Default)]
struct IopJitSlot {
    jit: Option<Box<ps2_iop_jit::IopJit>>,
    init_attempted: bool,
}

impl IopJitSlot {
    fn get_or_init(&mut self) -> Option<&mut ps2_iop_jit::IopJit> {
        if !self.init_attempted {
            self.init_attempted = true;
            self.jit = ps2_iop_jit::IopJit::new().ok().map(Box::new);
        }
        self.jit.as_deref_mut()
    }

    fn invalidate_all(&mut self) {
        if let Some(j) = self.jit.as_deref_mut() {
            j.invalidate_all();
        }
    }
}

impl Clone for IopJitSlot {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl fmt::Debug for IopJitSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.jit.is_some() { "IopJitSlot(active)" } else { "IopJitSlot(none)" })
    }
}

impl PartialEq for IopJitSlot {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for IopJitSlot {}

/// Non-serialized host-local VU0/VU1 JIT slot ignored by savestates and equality.
#[derive(Default)]
struct VuJitSlot {
    vu0: Option<Box<ps2_vu_jit::VuJit>>,
    vu1: Option<Box<ps2_vu_jit::VuJit>>,
    init_attempted: bool,
    fast_math: bool,
}

impl VuJitSlot {
    fn ensure_init(&mut self) {
        if !self.init_attempted {
            self.init_attempted = true;
            self.vu0 = ps2_vu_jit::VuJit::new(ps2_vu::Unit::Vu0).ok().map(|mut j| {
                j.set_fast_math(self.fast_math);
                Box::new(j)
            });
            self.vu1 = ps2_vu_jit::VuJit::new(ps2_vu::Unit::Vu1).ok().map(|mut j| {
                j.set_fast_math(self.fast_math);
                Box::new(j)
            });
        }
    }

    fn set_fast_math(&mut self, on: bool) {
        self.fast_math = on;
        if let Some(j) = self.vu0.as_deref_mut() {
            j.set_fast_math(on);
        }
        if let Some(j) = self.vu1.as_deref_mut() {
            j.set_fast_math(on);
        }
    }

    fn invalidate_all(&mut self) {
        if let Some(j) = self.vu0.as_deref_mut() {
            j.invalidate_all();
        }
        if let Some(j) = self.vu1.as_deref_mut() {
            j.invalidate_all();
        }
    }
}

impl Clone for VuJitSlot {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl fmt::Debug for VuJitSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.vu1.is_some() { "VuJitSlot(active)" } else { "VuJitSlot(none)" })
    }
}

impl PartialEq for VuJitSlot {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for VuJitSlot {}

/// Self-validating cache for `Machine::iop_next_event` (excluded from savestates).
#[derive(Clone, Copy, Debug, Default)]
struct CachedIopNext {
    valid: bool,
    iop_active: bool,
    active_dma_mask: u8,
    dreq_mask: u8,
    iop_at: Cycle,
    slice_cycles: Cycle,
    raised: u32,
    next_ev: Cycle,
}

impl PartialEq for CachedIopNext {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for CachedIopNext {}

/// Self-validating cache `(spu2.at, iop.at, next_ev)` for `spu2.next_event()`
/// (excluded from savestates and `Machine` equality).
#[derive(Clone, Copy, Debug, Default)]
struct CachedSpu2Next(Option<(Cycle, Cycle, Cycle)>);

impl PartialEq for CachedSpu2Next {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for CachedSpu2Next {}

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
    /// Selected Emotion Engine CPU backend (excluded from savestates).
    cpu_mode: CpuMode,
    /// Lazily-initialized native EE dynamic recompiler (excluded from savestates).
    ee_jit: EeJitSlot,
    /// Lazily-initialized native VU0/VU1 SSE2 dynamic recompiler (excluded from savestates).
    vu_jits: VuJitSlot,
    /// Lazily-initialized native IOP R3000A dynamic recompiler (excluded from savestates).
    iop_jit: IopJitSlot,
    /// Self-validating cache for `iop_next_event()` (excluded from savestates).
    iop_next_cache: CachedIopNext,
    /// Self-validating cache `(spu2.at, iop.at, next_ev)` for `spu2.next_event()`.
    spu2_next_cache: CachedSpu2Next,
    /// Where VIF1, VU1, the GIF and the GS front end run (excluded from savestates).
    gfx: gfx::Link,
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
    /// Attached optical disc image backing CDVD sector reads (excluded from savestates).
    disc: Option<DiscSource>,
}

/// Number of sequential optical sectors cached per read-ahead refill (~75 KiB).
const DISC_READAHEAD_SECTORS: usize = 32;
/// Maximum byte stride per cached optical sector (`forge_disc::SECTOR` = 2352 B).
const DISC_READAHEAD_STRIDE: usize = forge_disc::SECTOR;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ReadAheadKind {
    #[default]
    None,
    DvdFrame,
    CdUser2048,
    CdRaw2352,
}

/// Sequential read-ahead wrapper around [`forge_disc::Disc`] so FMV and audio
/// streaming avoid per-sector OS syscalls and CHD seeks (excluded from savestates).
struct CachedDisc {
    disc: forge_disc::Disc,
    kind: ReadAheadKind,
    base_lba: u32,
    count: usize,
    buf: Box<[u8]>,
}

impl CachedDisc {
    fn new(disc: forge_disc::Disc) -> Self {
        Self {
            disc,
            kind: ReadAheadKind::None,
            base_lba: 0,
            count: 0,
            buf: vec![0u8; DISC_READAHEAD_SECTORS * DISC_READAHEAD_STRIDE].into_boxed_slice(),
        }
    }

    fn read_one_slot(
        disc: &mut forge_disc::Disc,
        kind: ReadAheadKind,
        lba: u32,
        slot: &mut [u8],
    ) -> bool {
        match kind {
            ReadAheadKind::DvdFrame => slot
                .first_chunk_mut::<{ forge_disc::DVD_DATA_FRAME }>()
                .is_some_and(|arr| disc.read_dvd_frame(lba, arr).is_ok()),
            ReadAheadKind::CdUser2048 => slot
                .first_chunk_mut::<{ forge_disc::DVD_SECTOR }>()
                .is_some_and(|arr| disc.read_user_sector(lba, arr).is_ok()),
            ReadAheadKind::CdRaw2352 => slot
                .first_chunk_mut::<{ forge_disc::SECTOR }>()
                .is_some_and(|arr| disc.read(lba, arr).is_ok()),
            ReadAheadKind::None => false,
        }
    }

    fn read_sector_into(&mut self, kind: ReadAheadKind, lba: u32, dst: &mut [u8]) -> bool {
        let len = dst.len();
        if self.kind == kind && lba >= self.base_lba {
            let delta = (lba - self.base_lba) as usize;
            if delta < self.count {
                let off = delta * DISC_READAHEAD_STRIDE;
                dst.copy_from_slice(&self.buf[off..off + len]);
                return true;
            }
        }
        if !Self::read_one_slot(&mut self.disc, kind, lba, &mut self.buf[..DISC_READAHEAD_STRIDE]) {
            self.kind = ReadAheadKind::None;
            self.count = 0;
            return false;
        }
        let mut filled = 1usize;
        let max_sectors = self.disc.sectors();
        while filled < DISC_READAHEAD_SECTORS {
            let Some(next_lba) = lba.checked_add(filled as u32) else {
                break;
            };
            if max_sectors > 0 && next_lba >= max_sectors {
                break;
            }
            let off = filled * DISC_READAHEAD_STRIDE;
            if !Self::read_one_slot(
                &mut self.disc,
                kind,
                next_lba,
                &mut self.buf[off..off + DISC_READAHEAD_STRIDE],
            ) {
                break;
            }
            filled += 1;
        }
        self.kind = kind;
        self.base_lba = lba;
        self.count = filled;
        dst.copy_from_slice(&self.buf[..len]);
        true
    }
}

/// Backing storage for an attached optical disc (kept outside savestates).
#[derive(Clone)]
enum DiscSource {
    /// A disc image opened via `forge-disc` (ISO, BIN/CUE, CHD) with sequential read-ahead.
    Forge(Arc<Mutex<CachedDisc>>),
    /// An in-memory read-only 2048-byte-sector ISO 9660 / UDF image.
    Memory(Arc<[u8]>),
}

impl fmt::Debug for DiscSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forge(_) => f.write_str("DiscSource::Forge(..)"),
            Self::Memory(bytes) => write!(f, "DiscSource::Memory({} bytes)", bytes.len()),
        }
    }
}

impl PartialEq for DiscSource {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Forge(a), Self::Forge(b)) => Arc::ptr_eq(a, b),
            (Self::Memory(a), Self::Memory(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl Eq for DiscSource {}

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
            cpu_mode: CpuMode::default(),
            ee_jit: EeJitSlot::default(),
            vu_jits: VuJitSlot::default(),
            iop_jit: IopJitSlot::default(),
            iop_next_cache: CachedIopNext::default(),
            spu2_next_cache: CachedSpu2Next::default(),
            gfx: gfx::Link::new(),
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
            disc: None,
        }
    }
}

state_struct!(
    Machine { now, slice_cycles, iop_active, vu0_micro_active, vu1_micro_active }
    skip {
        deadline,
        frame_clock,
        headless,
        cpu_mode,
        ee_jit,
        vu_jits,
        iop_jit,
        iop_next_cache,
        spu2_next_cache,
        gfx,
        ee,
        bus,
        vus,
        vifs,
        gif,
        gs,
        ipu,
        sif,
        iop,
        spu2,
        cdvd,
        sio2,
        disc,
    }
);

/// Internal EE DMA peer router wiring `ps2-bus`'s DMAC channels 0..=7 to the
/// machine's VIF0, VIF1, GIF, GS, IPU, and SIF without heap allocation.
struct MachineDmaPeers<'a> {
    vus: &'a mut ps2_vu::Vus,
    vifs: &'a mut ps2_vif::Vifs,
    gif: &'a mut ps2_gif::Gif,
    gs: &'a mut ps2_gs::Gs,
    ipu: &'a mut ps2_ipu::Ipu,
    sif: &'a mut ps2_sif::Sif,
    vu0_jit: Option<&'a mut ps2_vu_jit::VuJit>,
    vu1_jit: Option<&'a mut ps2_vu_jit::VuJit>,
    /// Set while VIF1, VU1, the GIF and the GS run elsewhere.
    link: Option<&'a mut gfx::Link>,
}

impl MachineDmaPeers<'_> {
    #[inline]
    fn catch_up_vu0_to(&mut self, now: Cycle) {
        if (self.vus.vu0.running || self.vus.vu0.fdiv.busy || self.vus.vu0.efu.busy)
            && self.vus.vu0.at < now
        {
            self.vus.vu0.signals.vif_itop = self.vifs.vif0.itop as u16;
            self.vus.vu0.vu1_running = self.vus.vu1.running;
            if let Some(jit) = self.vu0_jit.as_deref_mut() {
                jit.catch_up(&mut self.vus.vu0, now);
            } else {
                self.vus.vu0.catch_up(now);
            }
        }
    }

    #[inline]
    fn catch_up_vu0_until_vif_ready(&mut self, limit: Cycle) {
        if !self.vus.vu0.running || self.vus.vu0.at >= limit {
            return;
        }
        self.vus.vu0.signals.vif_itop = self.vifs.vif0.itop as u16;
        self.vus.vu0.vu1_running = self.vus.vu1.running;
        if let Some(jit) = self.vu0_jit.as_deref_mut() {
            jit.catch_up_until_cop2_ready_ex(&mut self.vus.vu0, limit, false);
        } else {
            while self.vus.vu0.at < limit && self.vus.vu0.running {
                self.vus.vu0.step_one_cycle();
            }
        }
    }

    #[inline]
    fn sync_vu1_signals(&mut self) {
        let active = self.gif.arbiter.active();
        self.vus.vu1.signals = ps2_vu::VuSignals {
            gif_path1_ready: !self.gif.is_paused()
                && !self.gif.dir_gs_to_ee
                && matches!(active, None | Some(GifPath::Path1)),
            vif_itop: self.vifs.vif1.itop as u16,
            vif_top: self.vifs.vif1.top as u16,
        };
    }

    #[inline]
    fn catch_up_vu1_to(&mut self, now: Cycle) {
        let busy =
            self.vus.vu1.running || self.vus.vu1.xgkick.active || self.vus.vu1.xgkick.out_len > 0;
        if busy && self.vus.vu1.at < now {
            self.sync_vu1_signals();
            catch_up_vu1_streaming(
                &mut self.vus.vu1,
                self.vu1_jit.as_deref_mut(),
                self.gif,
                self.gs,
                now,
            );
        }
    }
}

/// Pumps GS->GIF local-to-host VRAM readback quadwords into VIF1's FIFO when
/// `VIF1_STAT.FDR == 1` and `GS_BUSDIR == 1` (ps2tek, "GS Transfers").
fn pump_gs_to_vif1<G: GsInput>(
    vif1: &mut ps2_vif::Vif,
    gif: &mut ps2_gif::Gif,
    gs: &mut G,
    now: Cycle,
) {
    if vif1.is_reverse_fdr() && gif.dir_gs_to_ee {
        let _ = gif.pump_gs_to_ee(gs, now);
        while vif1.has_reverse_fifo_space() {
            let mut qw = [0u128; 1];
            if gif.transfer_qwords(Direction::FromPeer, &mut qw, now) == 0 {
                break;
            }
            let _ = vif1.push_reverse_qword(qw[0]);
            let _ = gif.pump_gs_to_ee(gs, now);
        }
    }
}

impl DmaPeers for MachineDmaPeers<'_> {
    #[inline(always)]
    fn dreq(&mut self, channel: EeChannel, now: Cycle) -> Option<bool> {
        if let Some(link) = self.link.as_deref_mut() {
            match channel {
                EeChannel::Vif1 => return Some(link.vif_dreq(now, self.gs)),
                EeChannel::Gif => return Some(link.gif_dreq()),
                _ => {}
            }
        }
        match channel {
            EeChannel::Vif0 => {
                if self.vifs.vif0.fifo_free_qwords() > 0 {
                    return Some(true);
                }
                self.catch_up_vu0_to(now);
                if self.vifs.vif0.at < now {
                    catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
                }
                Some(self.vifs.vif0.dreq(now))
            }
            EeChannel::Vif1 => {
                if !self.vifs.vif1.is_reverse_fdr() && self.vifs.vif1.fifo_free_qwords() > 0 {
                    return Some(true);
                }
                self.catch_up_vu1_to(now);
                if self.vifs.vif1.at < now {
                    catch_up_vif_to(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, now);
                }
                pump_gs_to_vif1(&mut self.vifs.vif1, self.gif, self.gs, now);
                Some(self.vifs.vif1.dreq(now))
            }
            EeChannel::Gif => {
                if !self.gif.dreq(now) {
                    drain_gif_to_gs(self.gif, self.gs, now);
                }
                Some(self.gif.dreq(now))
            }
            EeChannel::IpuFrom => Some(self.ipu.dma_from().dreq(now)),
            EeChannel::IpuTo => Some(self.ipu.dma_to().dreq(now)),
            EeChannel::Sif0 => Some(self.sif.ee_dma(ps2_sif::Port::Sif0).dreq(now)),
            EeChannel::Sif1 => Some(self.sif.ee_dma(ps2_sif::Port::Sif1).dreq(now)),
            EeChannel::Sif2 => Some(self.sif.ee_dma(ps2_sif::Port::Sif2).dreq(now)),
            EeChannel::SprFrom | EeChannel::SprTo => None,
        }
    }

    fn transfer_qwords(
        &mut self,
        channel: EeChannel,
        dir: Direction,
        data: &mut [Qword],
        now: Cycle,
    ) -> Option<usize> {
        if let Some(link) = self.link.as_deref_mut()
            && matches!(channel, EeChannel::Vif1 | EeChannel::Gif)
        {
            if dir == Direction::FromPeer {
                return Some(if channel == EeChannel::Vif1 {
                    link.reverse(data, now, self.gs)
                } else {
                    0
                });
            }
            let mut total = 0;
            for qw in data.iter() {
                let bytes = qw.to_le_bytes();
                let took = if channel == EeChannel::Vif1 {
                    link.vif_data(&bytes, now)
                } else {
                    link.gif_data(&bytes, now)
                };
                if took == 0 {
                    break;
                }
                total += 1;
            }
            return Some(total);
        }
        match channel {
            EeChannel::Vif0 => {
                if self.vifs.vif0.at < now {
                    catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
                }
                Some(self.vifs.vif0.transfer_qwords(dir, data, now))
            }
            EeChannel::Vif1 => {
                if dir == Direction::FromPeer {
                    self.catch_up_vu1_to(now);
                    if self.vifs.vif1.at < now {
                        catch_up_vif_to(
                            &mut self.vifs.vif1,
                            &mut self.vus.vu1,
                            self.gif,
                            self.gs,
                            now,
                        );
                    }
                    let mut total = 0usize;
                    while total < data.len() {
                        pump_gs_to_vif1(&mut self.vifs.vif1, self.gif, self.gs, now);
                        let moved = self.vifs.vif1.transfer_qwords(dir, &mut data[total..], now);
                        if moved == 0 {
                            break;
                        }
                        total += moved;
                    }
                    Some(total)
                } else {
                    if self.vifs.vif1.at < now {
                        if !self.vifs.vif1.can_step() {
                            self.catch_up_vu1_to(now);
                        }
                        catch_up_vif_to(
                            &mut self.vifs.vif1,
                            &mut self.vus.vu1,
                            self.gif,
                            self.gs,
                            now,
                        );
                    }
                    let mut total = 0usize;
                    while total < data.len() {
                        let moved = self.vifs.vif1.push_qwords_fast(&data[total..]);
                        total += moved;
                        if moved > 0 {
                            let drain_to = now.saturating_add((total as u64) * 2);
                            refresh_single_vif_signals(
                                &mut self.vifs.vif1,
                                &self.vus.vu1,
                                self.gif,
                            );
                            if !self.vifs.vif1.can_step() {
                                self.catch_up_vu1_to(drain_to);
                                refresh_single_vif_signals(
                                    &mut self.vifs.vif1,
                                    &self.vus.vu1,
                                    self.gif,
                                );
                            }
                            if self.vifs.vif1.can_step() {
                                catch_up_vif_to_presynced(
                                    &mut self.vifs.vif1,
                                    &mut self.vus.vu1,
                                    self.gif,
                                    self.gs,
                                    drain_to,
                                );
                            }
                        }
                        if total >= data.len()
                            || moved == 0
                            || self.vifs.vif1.fifo_free_qwords() < 8
                        {
                            break;
                        }
                    }
                    Some(total)
                }
            }
            EeChannel::Gif => {
                if dir == Direction::ToPeer {
                    let mut total = 0usize;
                    while total < data.len() {
                        let q_now = now.saturating_add((total as u64) * 2);
                        let direct =
                            self.gif.transfer_qwords_path3_direct(&data[total..], self.gs, q_now);
                        if direct > 0 {
                            total += direct;
                            continue;
                        }
                        let moved = self.gif.transfer_qwords(dir, &mut data[total..], q_now);
                        total += moved;
                        if moved > 0 {
                            // Drain PATH3 FIFO immediately after each burst (including full
                            // DMAC batches) so PATH3 transfers at full bus bandwidth
                            // instead of stalling on a full 16-qword FIFO between slices.
                            let drain_to = now.saturating_add((total as u64) * 2);
                            drain_gif_to_gs(self.gif, self.gs, drain_to);
                        }
                        if total >= data.len() || moved == 0 {
                            break;
                        }
                    }
                    Some(total)
                } else {
                    Some(self.gif.transfer_qwords(dir, data, now))
                }
            }
            EeChannel::IpuFrom => Some(self.ipu.dma_from().transfer_qwords(dir, data, now)),
            EeChannel::IpuTo => Some(self.ipu.dma_to().transfer_qwords(dir, data, now)),
            EeChannel::Sif0 => {
                Some(self.sif.ee_dma(ps2_sif::Port::Sif0).transfer_qwords(dir, data, now))
            }
            EeChannel::Sif1 => {
                Some(self.sif.ee_dma(ps2_sif::Port::Sif1).transfer_qwords(dir, data, now))
            }
            EeChannel::Sif2 => {
                Some(self.sif.ee_dma(ps2_sif::Port::Sif2).transfer_qwords(dir, data, now))
            }
            EeChannel::SprFrom | EeChannel::SprTo => None,
        }
    }

    fn transfer_bytes_to_peer(
        &mut self,
        channel: EeChannel,
        bytes: &[u8],
        now: Cycle,
    ) -> Option<usize> {
        if let Some(link) = self.link.as_deref_mut() {
            match channel {
                EeChannel::Vif1 => return Some(link.vif_data(bytes, now)),
                EeChannel::Gif => return Some(link.gif_data(bytes, now)),
                _ => {}
            }
        }
        match channel {
            EeChannel::Vif0 => {
                if self.vifs.vif0.fifo_free_qwords() == 0 {
                    self.catch_up_vu0_to(now);
                    if self.vifs.vif0.at < now {
                        catch_up_vif_to(
                            &mut self.vifs.vif0,
                            &mut self.vus.vu0,
                            self.gif,
                            self.gs,
                            now,
                        );
                    }
                    if self.vifs.vif0.fifo_free_qwords() == 0 {
                        return Some(0);
                    }
                } else if self.vifs.vif0.at < now {
                    if !self.vifs.vif0.can_step() {
                        self.catch_up_vu0_to(now);
                    }
                    catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
                }
                let total_qws = bytes.len() >> 4;
                let mut total = 0usize;
                while total < total_qws {
                    let moved = self.vifs.vif0.push_bytes_fast(&bytes[total << 4..]);
                    total += moved;
                    if moved > 0 {
                        let drain_to = now.saturating_add((total as u64) * 2);
                        refresh_single_vif_signals(&mut self.vifs.vif0, &self.vus.vu0, self.gif);
                        if self.vifs.vif0.can_step() {
                            catch_up_vif_to_presynced(
                                &mut self.vifs.vif0,
                                &mut self.vus.vu0,
                                self.gif,
                                self.gs,
                                drain_to,
                            );
                        } else {
                            self.catch_up_vu0_to(drain_to);
                            refresh_single_vif_signals(
                                &mut self.vifs.vif0,
                                &self.vus.vu0,
                                self.gif,
                            );
                            if self.vifs.vif0.can_step() {
                                catch_up_vif_to_presynced(
                                    &mut self.vifs.vif0,
                                    &mut self.vus.vu0,
                                    self.gif,
                                    self.gs,
                                    drain_to,
                                );
                            }
                        }
                    }
                    if total >= total_qws || moved == 0 || self.vifs.vif0.fifo_free_qwords() < 4 {
                        break;
                    }
                }
                Some(total)
            }
            EeChannel::Vif1 => {
                if self.vifs.vif1.is_reverse_fdr() {
                    return Some(0);
                }
                if self.vifs.vif1.fifo_free_qwords() == 0 {
                    self.catch_up_vu1_to(now);
                    if self.vifs.vif1.at < now {
                        catch_up_vif_to(
                            &mut self.vifs.vif1,
                            &mut self.vus.vu1,
                            self.gif,
                            self.gs,
                            now,
                        );
                    }
                    if self.vifs.vif1.fifo_free_qwords() == 0 {
                        return Some(0);
                    }
                } else if self.vifs.vif1.at < now {
                    if !self.vifs.vif1.can_step() {
                        self.catch_up_vu1_to(now);
                    }
                    catch_up_vif_to(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, now);
                }
                let total_qws = bytes.len() >> 4;
                let mut total = 0usize;
                while total < total_qws {
                    let moved = self.vifs.vif1.push_bytes_fast(&bytes[total << 4..]);
                    total += moved;
                    if moved > 0 {
                        let drain_to = now.saturating_add((total as u64) * 2);
                        refresh_single_vif_signals(&mut self.vifs.vif1, &self.vus.vu1, self.gif);
                        if self.vifs.vif1.can_step() {
                            catch_up_vif_to_presynced(
                                &mut self.vifs.vif1,
                                &mut self.vus.vu1,
                                self.gif,
                                self.gs,
                                drain_to,
                            );
                        } else {
                            self.catch_up_vu1_to(drain_to);
                            refresh_single_vif_signals(
                                &mut self.vifs.vif1,
                                &self.vus.vu1,
                                self.gif,
                            );
                            if self.vifs.vif1.can_step() {
                                catch_up_vif_to_presynced(
                                    &mut self.vifs.vif1,
                                    &mut self.vus.vu1,
                                    self.gif,
                                    self.gs,
                                    drain_to,
                                );
                            }
                        }
                    }
                    if total >= total_qws || moved == 0 || self.vifs.vif1.fifo_free_qwords() < 8 {
                        break;
                    }
                }
                Some(total)
            }
            EeChannel::Gif => {
                if self.gif.fifo_len != 0 || self.gif.is_paused() || self.gif.dir_gs_to_ee {
                    return None;
                }
                let total_qws = bytes.len() >> 4;
                let mut total = 0usize;
                while total < total_qws {
                    let q_now = now.saturating_add((total as u64) * 2);
                    let direct =
                        self.gif.transfer_bytes_path3_direct(&bytes[total << 4..], self.gs, q_now);
                    if direct > 0 {
                        total += direct;
                        continue;
                    }
                    let mut pushed = 0usize;
                    while total + pushed < total_qws {
                        let off = (total + pushed) << 4;
                        let qw =
                            u128::from_le_bytes(bytes[off..off + 16].try_into().unwrap_or([0; 16]));
                        if !self.gif.push_path3_fifo(qw) {
                            break;
                        }
                        pushed += 1;
                    }
                    total += pushed;
                    if pushed > 0 {
                        let drain_to = now.saturating_add((total as u64) * 2);
                        drain_gif_to_gs(self.gif, self.gs, drain_to);
                    }
                    if total >= total_qws || pushed == 0 {
                        break;
                    }
                }
                if total > 0 { Some(total) } else { None }
            }
            EeChannel::IpuTo => Some(self.ipu.push_in_bytes_fast(bytes, now)),
            _ => None,
        }
    }

    fn tte_ready(&mut self, channel: EeChannel, now: Cycle) -> Option<bool> {
        if self.link.is_some() && channel == EeChannel::Vif1 {
            return self.dreq(channel, now);
        }
        match channel {
            EeChannel::Vif0 => {
                if self.vifs.vif0.can_accept_tag_upper() {
                    return Some(true);
                }
                self.catch_up_vu0_to(now);
                if self.vifs.vif0.at < now {
                    catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
                }
                Some(self.vifs.vif0.can_accept_tag_upper())
            }
            EeChannel::Vif1 => {
                if self.vifs.vif1.can_accept_tag_upper() {
                    return Some(true);
                }
                self.catch_up_vu1_to(now);
                if self.vifs.vif1.at < now {
                    catch_up_vif_to(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, now);
                }
                Some(self.vifs.vif1.can_accept_tag_upper())
            }
            _ => self.dreq(channel, now),
        }
    }

    fn transfer_tag_upper(&mut self, channel: EeChannel, upper: u64, now: Cycle) -> Option<bool> {
        if let Some(link) = self.link.as_deref_mut()
            && channel == EeChannel::Vif1
        {
            return Some(link.vif_tag(upper, now));
        }
        match channel {
            EeChannel::Vif0 => {
                self.catch_up_vu0_to(now);
                if self.vifs.vif0.at < now {
                    catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
                }
                Some(self.vifs.vif0.transfer_tag_upper_fast(upper))
            }
            EeChannel::Vif1 => {
                self.catch_up_vu1_to(now);
                if self.vifs.vif1.at < now {
                    catch_up_vif_to(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, now);
                }
                Some(self.vifs.vif1.transfer_tag_upper_fast(upper))
            }
            EeChannel::Gif => Some(self.gif.transfer_tag_upper(upper, now)),
            EeChannel::IpuFrom => Some(self.ipu.dma_from().transfer_tag_upper(upper, now)),
            EeChannel::IpuTo => Some(self.ipu.dma_to().transfer_tag_upper(upper, now)),
            EeChannel::Sif0 => {
                Some(self.sif.ee_dma(ps2_sif::Port::Sif0).transfer_tag_upper(upper, now))
            }
            EeChannel::Sif1 => {
                Some(self.sif.ee_dma(ps2_sif::Port::Sif1).transfer_tag_upper(upper, now))
            }
            EeChannel::Sif2 => {
                Some(self.sif.ee_dma(ps2_sif::Port::Sif2).transfer_tag_upper(upper, now))
            }
            EeChannel::SprFrom | EeChannel::SprTo => None,
        }
    }

    fn end(&mut self, channel: EeChannel, now: Cycle) {
        if let Some(link) = self.link.as_deref_mut() {
            match channel {
                EeChannel::Vif1 => return link.vif_end(now),
                EeChannel::Gif => return link.gif_end(now),
                _ => {}
            }
        }
        match channel {
            EeChannel::Vif0 => self.vifs.vif0.end(now),
            EeChannel::Vif1 => self.vifs.vif1.end(now),
            EeChannel::Gif => self.gif.end(now),
            EeChannel::IpuFrom => self.ipu.dma_from().end(now),
            EeChannel::IpuTo => self.ipu.dma_to().end(now),
            EeChannel::Sif0 => self.sif.ee_dma(ps2_sif::Port::Sif0).end(now),
            EeChannel::Sif1 => self.sif.ee_dma(ps2_sif::Port::Sif1).end(now),
            EeChannel::Sif2 => self.sif.ee_dma(ps2_sif::Port::Sif2).end(now),
            EeChannel::SprFrom | EeChannel::SprTo => {}
        }
    }

    fn wait_for_dreq(&mut self, channel: EeChannel, now: Cycle, limit: Cycle) -> Option<Cycle> {
        if now >= limit {
            return None;
        }
        if matches!(channel, EeChannel::IpuFrom | EeChannel::IpuTo) {
            let want_from = channel == EeChannel::IpuFrom;
            let mut cur = now;
            if self.ipu.at < cur {
                self.ipu.catch_up(cur);
            }
            while cur < limit {
                if self.ipu.irq_lines != 0 {
                    return None;
                }
                let ready = if want_from {
                    !self.ipu.out_fifo.is_empty()
                } else {
                    !self.ipu.in_fifo.is_full()
                };
                if ready {
                    return Some(cur);
                }
                let next = self.ipu.next_event();
                if next > limit {
                    return None;
                }
                let step_to = next.max(cur.saturating_add(1)).min(limit);
                self.ipu.catch_up(step_to);
                cur = self.ipu.at.max(step_to).min(limit);
            }
            return None;
        }
        if channel == EeChannel::Vif0 {
            let mut cur = now;
            while cur < limit {
                refresh_single_vif_signals(&mut self.vifs.vif0, &self.vus.vu0, self.gif);
                if self.vifs.vif0.can_step() {
                    if self.vifs.vif0.fifo_free_qwords() >= 6 {
                        return Some(cur);
                    }
                    let step_to = cur.saturating_add(64).min(limit);
                    catch_up_vif_to_presynced(
                        &mut self.vifs.vif0,
                        &mut self.vus.vu0,
                        self.gif,
                        self.gs,
                        step_to,
                    );
                    cur = self.vifs.vif0.at.max(step_to).min(limit);
                    if self.vifs.vif0.fifo_free_qwords() >= 6
                        || (!self.vifs.vif0.can_step() && self.vifs.vif0.fifo_free_qwords() > 0)
                    {
                        return Some(cur);
                    }
                    continue;
                }
                if self.vifs.vif0.fifo_free_qwords() > 0 {
                    return Some(cur);
                }
                if self.vus.vu0.running && self.vus.vu0.at < limit {
                    self.catch_up_vu0_until_vif_ready(limit);
                    cur = self.vus.vu0.at.max(cur).min(limit);
                    catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, cur);
                    if self.vifs.vif0.fifo_free_qwords() > 0 {
                        return Some(cur);
                    }
                    continue;
                }
                break;
            }
            return None;
        }
        if channel != EeChannel::Vif1 || self.link.is_some() {
            return None;
        }
        if self.vifs.vif1.is_reverse_fdr() {
            return None;
        }
        let mut cur = now;
        while cur < limit {
            if self.gif.arbiter.active() == Some(GifPath::Path3) {
                return None;
            }
            refresh_single_vif_signals(&mut self.vifs.vif1, &self.vus.vu1, self.gif);
            // Case 1: VIF1 itself can step (e.g. unpacking compressed V4-8 / V3-16
            // vertices out of a mostly-full FIFO). Drain in 64-cycle bursts until
            // at least 12 FIFO slots are open (or VIF1 finishes / hits a VU1/GIF stall)
            // so DMAC transfers full bursts and VIF1 stays on `bulk_unpack_direct`.
            if self.vifs.vif1.can_step() {
                if self.vifs.vif1.fifo_free_qwords() >= 12 {
                    return Some(cur);
                }
                let step_to = cur.saturating_add(64).min(limit);
                catch_up_vif_to_presynced(
                    &mut self.vifs.vif1,
                    &mut self.vus.vu1,
                    self.gif,
                    self.gs,
                    step_to,
                );
                cur = self.vifs.vif1.at.max(step_to).min(limit);
                if self.vifs.vif1.fifo_free_qwords() >= 12
                    || (!self.vifs.vif1.can_step() && self.vifs.vif1.fifo_free_qwords() > 0)
                {
                    return Some(cur);
                }
                continue;
            }
            if self.vifs.vif1.fifo_free_qwords() > 0 {
                return Some(cur);
            }
            // Case 2: VIF1 is stalled on VU1 running (`MSCAL`/`MSCNT`/`FLUSH`).
            if self.vus.vu1.running && self.vus.vu1.at < limit {
                self.sync_vu1_signals();
                catch_up_vu1_streaming_until_vif_ready(
                    &mut self.vus.vu1,
                    self.vu1_jit.as_deref_mut(),
                    self.gif,
                    self.gs,
                    limit,
                    false,
                );
                cur = self.vus.vu1.at.max(cur).min(limit);
                catch_up_vif_to(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, cur);
                if self.vifs.vif1.fifo_free_qwords() > 0 {
                    return Some(cur);
                }
                continue;
            }
            // Case 3: VIF1 is stalled on VU1 XGKICK PATH1 (`FLUSH`/`MSCALF`).
            if (self.vus.vu1.xgkick.active || self.vus.vu1.xgkick.out_len > 0)
                && self.vus.vu1.at < limit
                && self.gif.arbiter.active() != Some(GifPath::Path3)
            {
                self.sync_vu1_signals();
                catch_up_vu1_streaming_until_vif_ready(
                    &mut self.vus.vu1,
                    self.vu1_jit.as_deref_mut(),
                    self.gif,
                    self.gs,
                    limit,
                    true,
                );
                cur = self.vus.vu1.at.max(cur).min(limit);
                catch_up_vif_to(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, cur);
                if self.vifs.vif1.fifo_free_qwords() > 0 {
                    return Some(cur);
                }
                continue;
            }
            break;
        }
        None
    }
}

/// Zero-cost observer for single-stepping [`Machine::step_ee_observed`].
///
/// The standard build never instantiates a custom observer; developer tools
/// (such as `apps/ps2emu-dev --features firmware`) implement this trait to
/// capture EE/IOP data reads and EE I/O port writes without adding any Cargo
/// feature to core crates (`docs/hw/bios.md`).
pub trait MachineObserver: StepObserver {
    /// Called when the IOP CPU reads `bytes` of data (never instruction
    /// fetches) from IOP RAM or BIOS ROM at physical `phys_addr`.
    #[inline(always)]
    fn on_iop_data_read(&mut self, _phys_addr: u32, _bytes: u8) {}
}

/// Internal IOP peripheral router wiring `ps2-iop`'s external MMIO, BIOS ROM,
/// and DMA channels to the machine's SIF, CDVD, SPU2, SIO2, and shared ROM.
struct MachineIopPeripherals<'a, 'b> {
    rom: &'a [u8],
    sif: &'a mut ps2_sif::Sif,
    cdvd: &'a mut ps2_cdvd::Cdvd,
    disc: Option<&'a DiscSource>,
    spu2: &'a mut ps2_spu2::Spu2,
    sio2: &'a mut ps2_sio2::Sio2,
    on_read: Option<&'a mut (dyn FnMut(u32, u8) + 'b)>,
}

/// Fills `cdvd.sector_buf` from the attached [`DiscSource`] whenever a CDVD
/// sector read finishes, leaving the deterministic zero-filled fallback when no
/// disc is attached or a sector cannot be read.
fn fill_cdvd_sector(cdvd: &mut ps2_cdvd::Cdvd, disc: Option<&DiscSource>) {
    if !cdvd.needs_sector_fill {
        return;
    }
    cdvd.needs_sector_fill = false;
    let Some(source) = disc else {
        return;
    };
    let lba = cdvd.fill_sector_lba;
    match source {
        DiscSource::Forge(handle) => {
            let mut cached = handle.lock().unwrap_or_else(PoisonError::into_inner);
            match cdvd.read_kind {
                ps2_cdvd::ReadKind::Dvd => {
                    if cached.read_sector_into(
                        ReadAheadKind::DvdFrame,
                        lba,
                        &mut cdvd.sector_buf[..forge_disc::DVD_DATA_FRAME],
                    ) {
                        cdvd.sector_pos = 0;
                        cdvd.sector_len = forge_disc::DVD_DATA_FRAME as u16;
                    }
                }
                ps2_cdvd::ReadKind::Cd => {
                    let block = usize::from(cdvd.block_size);
                    match block {
                        forge_disc::DVD_SECTOR => {
                            if cached.read_sector_into(
                                ReadAheadKind::CdUser2048,
                                lba,
                                &mut cdvd.sector_buf[..forge_disc::DVD_SECTOR],
                            ) {
                                cdvd.sector_pos = 0;
                                cdvd.sector_len = forge_disc::DVD_SECTOR as u16;
                            }
                        }
                        2328 | 2340 => {
                            let mut raw = [0u8; forge_disc::SECTOR];
                            if cached.read_sector_into(ReadAheadKind::CdRaw2352, lba, &mut raw) {
                                let start = if block == 2340 { 12 } else { 24 };
                                cdvd.sector_buf[..block]
                                    .copy_from_slice(&raw[start..start + block]);
                                cdvd.sector_pos = 0;
                                cdvd.sector_len = block as u16;
                            }
                        }
                        _ => {}
                    }
                }
                ps2_cdvd::ReadKind::None | ps2_cdvd::ReadKind::Toc => {}
            }
        }
        DiscSource::Memory(bytes) => {
            let Some(off) = (lba as usize).checked_mul(forge_disc::DVD_SECTOR) else {
                return;
            };
            let Some(user) = bytes.get(off..off + forge_disc::DVD_SECTOR) else {
                return;
            };
            match cdvd.read_kind {
                ps2_cdvd::ReadKind::Dvd => {
                    let frame = &mut cdvd.sector_buf[..forge_disc::DVD_DATA_FRAME];
                    frame[..12].fill(0);
                    let sector_id = 0x0003_0000u32.wrapping_add(lba);
                    frame[0..4].copy_from_slice(&sector_id.to_be_bytes());
                    frame[12..12 + forge_disc::DVD_SECTOR].copy_from_slice(user);
                    frame[12 + forge_disc::DVD_SECTOR..].fill(0);
                    cdvd.sector_pos = 0;
                    cdvd.sector_len = forge_disc::DVD_DATA_FRAME as u16;
                }
                ps2_cdvd::ReadKind::Cd => {
                    if usize::from(cdvd.block_size) == forge_disc::DVD_SECTOR {
                        cdvd.sector_buf[..forge_disc::DVD_SECTOR].copy_from_slice(user);
                        cdvd.sector_pos = 0;
                        cdvd.sector_len = forge_disc::DVD_SECTOR as u16;
                    }
                }
                ps2_cdvd::ReadKind::None | ps2_cdvd::ReadKind::Toc => {}
            }
        }
    }
}

/// Applies optical disc geometry metadata from `source` to `cdvd`.
fn apply_disc_source_metadata(cdvd: &mut ps2_cdvd::Cdvd, source: &DiscSource) {
    match source {
        DiscSource::Forge(handle) => {
            let mut cached = handle.lock().unwrap_or_else(PoisonError::into_inner);
            let kind = cached.disc.kind();
            let sectors = cached.disc.sectors();
            let layer_break = kind.layer_break().unwrap_or(0);
            let is_dvd = kind.is_dvd();
            let disc_type_code = match kind {
                forge_disc::DiscKind::DvdSingleLayer
                | forge_disc::DiscKind::DvdDualLayer { .. } => {
                    let _ = forge_disc::udf::has_udf(&mut cached.disc);
                    ps2_cdvd::disc_type::PS2_DVD
                }
                forge_disc::DiscKind::Cd | forge_disc::DiscKind::GdRom => {
                    ps2_cdvd::disc_type::PS2_CD
                }
            };
            cdvd.set_disc_metadata(disc_type_code, sectors, layer_break, is_dvd);
        }
        DiscSource::Memory(bytes) => {
            let sectors = (bytes.len() / forge_disc::DVD_SECTOR) as u32;
            cdvd.set_disc_metadata(ps2_cdvd::disc_type::PS2_CD, sectors, 0, false);
        }
    }
}

/// Builds a minimal in-memory ISO 9660 (ECMA-119) image containing a single
/// root-directory file `name` (e.g. `"TEST.IRX;1"`) with `payload` bytes.
fn build_single_file_iso(name: &str, payload: &[u8]) -> Vec<u8> {
    const SEC: usize = forge_disc::DVD_SECTOR;
    let root_lba: u32 = 18;
    let file_lba: u32 = 19;
    let file_sectors = payload.len().div_ceil(SEC).max(1) as u32;
    let total_sectors = file_lba + file_sectors;

    let mut image = vec![0u8; total_sectors as usize * SEC];

    // Sector 16: Primary Volume Descriptor.
    let pvd = &mut image[16 * SEC..17 * SEC];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    pvd[40..72].fill(b' ');
    pvd[40..48].copy_from_slice(b"PS2IRX  ");
    pvd[80..84].copy_from_slice(&total_sectors.to_le_bytes());
    pvd[84..88].copy_from_slice(&total_sectors.to_be_bytes());
    pvd[128..130].copy_from_slice(&(SEC as u16).to_le_bytes());
    pvd[130..132].copy_from_slice(&(SEC as u16).to_be_bytes());
    pvd[156] = 34;
    pvd[158..162].copy_from_slice(&root_lba.to_le_bytes());
    pvd[162..166].copy_from_slice(&root_lba.to_be_bytes());
    pvd[166..170].copy_from_slice(&(SEC as u32).to_le_bytes());
    pvd[170..174].copy_from_slice(&(SEC as u32).to_be_bytes());
    pvd[181] = 0x02;
    pvd[188] = 1;
    pvd[189] = 0x00;

    // Sector 17: Volume Descriptor Set Terminator.
    let term = &mut image[17 * SEC..18 * SEC];
    term[0] = 255;
    term[1..6].copy_from_slice(b"CD001");
    term[6] = 1;

    // Sector 18: Root directory (`.`, `..`, and `name`).
    let mut dir = Vec::new();
    let push_rec = |out: &mut Vec<u8>, rec_name: &[u8], lba: u32, size: u32, is_dir: bool| {
        let mut rec_len = 33 + rec_name.len();
        if !rec_len.is_multiple_of(2) {
            rec_len += 1;
        }
        let start = out.len();
        out.resize(start + rec_len, 0);
        let rec = &mut out[start..start + rec_len];
        rec[0] = rec_len as u8;
        rec[2..6].copy_from_slice(&lba.to_le_bytes());
        rec[6..10].copy_from_slice(&lba.to_be_bytes());
        rec[10..14].copy_from_slice(&size.to_le_bytes());
        rec[14..18].copy_from_slice(&size.to_be_bytes());
        rec[25] = if is_dir { 0x02 } else { 0x00 };
        rec[28..30].copy_from_slice(&1u16.to_le_bytes());
        rec[30..32].copy_from_slice(&1u16.to_be_bytes());
        rec[32] = rec_name.len() as u8;
        rec[33..33 + rec_name.len()].copy_from_slice(rec_name);
    };
    push_rec(&mut dir, &[0x00], root_lba, SEC as u32, true);
    push_rec(&mut dir, &[0x01], root_lba, SEC as u32, true);
    push_rec(&mut dir, name.as_bytes(), file_lba, payload.len() as u32, false);
    image[18 * SEC..18 * SEC + dir.len()].copy_from_slice(&dir);

    // Sectors 19..: file payload.
    let dst_off = file_lba as usize * SEC;
    image[dst_off..dst_off + payload.len()].copy_from_slice(payload);
    image
}

/// Builds a tiny EE ELF32 executable that initializes SIFCMD, binds `LOADFILE`
/// (`80000006h`), calls `fno = 00h` for `"cdrom0:\TEST.IRX;1"`, waits for
/// `REND`, and exits cleanly via EE `SYSCALL 04h` (`Exit`).
fn build_irx_loader_ee_elf() -> Vec<u8> {
    use ps2_bios::iop_state::IOP_SIF1_RECV_ADDR;
    use ps2_bios::mips::{Assembler, reg};
    use ps2_bios::sif_rpc::{
        SID_LOADFILE, SifDmaTransfer, SifRpcBindPkt, SifRpcCallPkt, encode_init_pkt,
    };

    const ENTRY: u32 = 0x0010_0000;
    const DATA_BASE: u32 = 0x0020_0000;
    const PKT_INIT: u32 = DATA_BASE;
    const PKT_BIND: u32 = DATA_BASE + 0x0040;
    const PKT_CALL: u32 = DATA_BASE + 0x0080;
    const PAYLOAD_BUF: u32 = DATA_BASE + 0x0100;
    const SDD_INIT: u32 = DATA_BASE + 0x0400;
    const SDD_BIND: u32 = DATA_BASE + 0x0420;
    const SDD_CALL: u32 = DATA_BASE + 0x0440;
    const EE_RX_REND: u32 = 0x0021_0000;
    const EE_RX_REPLY: u32 = 0x0022_0000;

    let mut data = vec![0u8; 0x0500];
    data[0x0000..0x0020].copy_from_slice(&encode_init_pkt(0, EE_RX_REND));
    data[0x0040..0x0070].copy_from_slice(
        &SifRpcBindPkt {
            rec_id: 1,
            pkt_addr: PKT_BIND,
            rpc_id: 1,
            client: 0x0018_0000,
            sid: SID_LOADFILE,
        }
        .to_bytes(),
    );
    data[0x0080..0x00C0].copy_from_slice(
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: PKT_CALL,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 512,
            receive: EE_RX_REPLY,
            recv_size: 16,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );
    let path = b"cdrom0:\\TEST.IRX;1\0";
    data[0x0108..0x0108 + path.len()].copy_from_slice(path);
    data[0x0400..0x0410].copy_from_slice(
        &SifDmaTransfer { src: PKT_INIT, dest: IOP_SIF1_RECV_ADDR, size: 32, attr: 0 }.to_bytes(),
    );
    data[0x0420..0x0430].copy_from_slice(
        &SifDmaTransfer { src: PKT_BIND, dest: IOP_SIF1_RECV_ADDR, size: 48, attr: 0 }.to_bytes(),
    );
    data[0x0440..0x0450].copy_from_slice(
        &SifDmaTransfer { src: PAYLOAD_BUF, dest: 0, size: 512, attr: 0 }.to_bytes(),
    );
    data[0x0450..0x0460].copy_from_slice(
        &SifDmaTransfer { src: PKT_CALL, dest: IOP_SIF1_RECV_ADDR, size: 64, attr: 0 }.to_bytes(),
    );

    let emit_tx = |p: &mut Assembler, sdd_addr: u32, len: i16, wait_sif0: bool| {
        if wait_sif0 {
            p.li32(reg::T0, 0xB000_E010);
            p.addiu(reg::T1, reg::ZERO, 1 << 5);
            p.sw(reg::T1, reg::T0, 0);
            p.addiu(reg::V1, reg::ZERO, 0x78);
            p.syscall();
        }
        p.li32(reg::A0, sdd_addr);
        p.addiu(reg::A1, reg::ZERO, len);
        p.addiu(reg::V1, reg::ZERO, 0x77);
        p.syscall();
        p.mov(reg::S0, reg::V0);
        let wait_tx = p.here();
        p.mov(reg::A0, reg::S0);
        p.addiu(reg::V1, reg::ZERO, 0x76);
        p.syscall();
        p.bgez(reg::V0, wait_tx);
        p.nop();
        if wait_sif0 {
            let wait_rx = p.here();
            p.li32(reg::T0, 0xB000_E010);
            p.lw(reg::T1, reg::T0, 0);
            p.andi(reg::T1, reg::T1, 1 << 5);
            p.beq(reg::T1, reg::ZERO, wait_rx);
            p.nop();
            p.addiu(reg::T1, reg::ZERO, 1 << 5);
            p.sw(reg::T1, reg::T0, 0);
        }
    };

    let mut p = Assembler::new(ENTRY);
    // 1. SIF_CMD_INIT(opt=0, EE_RX_REND) + brief spin for IOP dispatch.
    emit_tx(&mut p, SDD_INIT, 1, false);
    p.addiu(reg::T3, reg::ZERO, 2000);
    let spin_init = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, spin_init);
    p.nop();

    // 2. BIND LOADFILE (`80000006h`) and copy `server`/`buff` from REND.
    emit_tx(&mut p, SDD_BIND, 1, true);
    p.li32(reg::T0, EE_RX_REND | 0x2000_0000);
    p.lw(reg::T1, reg::T0, 36); // server
    p.lw(reg::T2, reg::T0, 40); // buff
    p.li32(reg::T3, PKT_CALL | 0x2000_0000);
    p.sw(reg::T1, reg::T3, 52);
    p.li32(reg::T4, SDD_CALL | 0x2000_0000);
    p.sw(reg::T2, reg::T4, 4);

    // 3. CALL LOADFILE `fno = 00h` (`"cdrom0:\TEST.IRX;1"`) and wait for REND.
    emit_tx(&mut p, SDD_CALL, 2, true);

    // 4. Clean BIOS exit (`SYSCALL 04h` -> `launcher_wait_addr`).
    p.addiu(reg::V1, reg::ZERO, 0x04);
    p.syscall();
    let spin = p.here();
    p.beq(reg::ZERO, reg::ZERO, spin);
    p.nop();
    let code = p.finish();

    // Pack into a 2-segment ELF32 little-endian MIPS executable.
    let segments: [(u32, &[u8]); 2] = [(ENTRY, &code), (DATA_BASE, &data)];
    let phoff = elf::EHDR_SIZE as u32;
    let phnum = segments.len() as u16;
    let mut out = vec![0u8; elf::EHDR_SIZE + segments.len() * elf::PHDR_SIZE];
    out[0..4].copy_from_slice(&elf::ELF_MAGIC);
    out[4] = elf::ELFCLASS32;
    out[5] = elf::ELFDATA2LSB;
    out[6] = elf::EV_CURRENT;
    out[16..18].copy_from_slice(&elf::ET_EXEC.to_le_bytes());
    out[18..20].copy_from_slice(&elf::EM_MIPS.to_le_bytes());
    out[20..24].copy_from_slice(&u32::from(elf::EV_CURRENT).to_le_bytes());
    out[24..28].copy_from_slice(&ENTRY.to_le_bytes());
    out[28..32].copy_from_slice(&phoff.to_le_bytes());
    out[40..42].copy_from_slice(&(elf::EHDR_SIZE as u16).to_le_bytes());
    out[42..44].copy_from_slice(&(elf::PHDR_SIZE as u16).to_le_bytes());
    out[44..46].copy_from_slice(&phnum.to_le_bytes());
    for (idx, &(vaddr, bytes)) in segments.iter().enumerate() {
        let p_offset = out.len() as u32;
        out.extend_from_slice(bytes);
        let base = elf::EHDR_SIZE + idx * elf::PHDR_SIZE;
        out[base..base + 4].copy_from_slice(&elf::PT_LOAD.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&p_offset.to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&vaddr.to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&vaddr.to_le_bytes());
        out[base + 16..base + 20].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        out[base + 20..base + 24].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        out[base + 24..base + 28].copy_from_slice(&7u32.to_le_bytes());
        out[base + 28..base + 32].copy_from_slice(&16u32.to_le_bytes());
    }
    out
}

impl MachineIopPeripherals<'_, '_> {
    const SIF_END: u32 = ps2_sif::IOP_BASE + 0x100;
    const CDVD_END: u32 = ps2_cdvd::BASE + 0x15;
    const SIO2_END: u32 = ps2_sio2::BASE + 0x84;
    const SPU2_END: u32 = ps2_spu2::BASE + 0x800;
}

impl IopPeripherals for MachineIopPeripherals<'_, '_> {
    fn read_rom8(&mut self, offset: u32) -> u8 {
        self.rom.get(offset as usize).copied().unwrap_or(0)
    }

    fn read8(&mut self, phys_addr: u32, now: Cycle) -> u8 {
        if (ps2_sif::IOP_BASE..Self::SIF_END).contains(&phys_addr) {
            self.sif.iop_device().read8(phys_addr - ps2_sif::IOP_BASE, now).0
        } else if (ps2_cdvd::BASE..Self::CDVD_END).contains(&phys_addr) {
            let v = self.cdvd.read8(phys_addr - ps2_cdvd::BASE, now).0;
            fill_cdvd_sector(self.cdvd, self.disc);
            v
        } else if (ps2_sio2::BASE..Self::SIO2_END).contains(&phys_addr) {
            self.sio2.read8(phys_addr - ps2_sio2::BASE, now).0
        } else if (ps2_spu2::BASE..Self::SPU2_END).contains(&phys_addr) {
            self.spu2.read8(phys_addr - ps2_spu2::BASE, now).0
        } else {
            0
        }
    }

    fn read16(&mut self, phys_addr: u32, now: Cycle) -> u16 {
        if (ps2_sif::IOP_BASE..Self::SIF_END).contains(&phys_addr) {
            self.sif.iop_device().read16(phys_addr - ps2_sif::IOP_BASE, now).0
        } else if (ps2_cdvd::BASE..Self::CDVD_END).contains(&phys_addr) {
            let v = self.cdvd.read16(phys_addr - ps2_cdvd::BASE, now).0;
            fill_cdvd_sector(self.cdvd, self.disc);
            v
        } else if (ps2_sio2::BASE..Self::SIO2_END).contains(&phys_addr) {
            self.sio2.read16(phys_addr - ps2_sio2::BASE, now).0
        } else if (ps2_spu2::BASE..Self::SPU2_END).contains(&phys_addr) {
            self.spu2.read16(phys_addr - ps2_spu2::BASE, now).0
        } else {
            0
        }
    }

    fn read32(&mut self, phys_addr: u32, now: Cycle) -> u32 {
        if (ps2_sif::IOP_BASE..Self::SIF_END).contains(&phys_addr) {
            self.sif.iop_device().read32(phys_addr - ps2_sif::IOP_BASE, now).0
        } else if (ps2_cdvd::BASE..Self::CDVD_END).contains(&phys_addr) {
            let v = self.cdvd.read32(phys_addr - ps2_cdvd::BASE, now).0;
            fill_cdvd_sector(self.cdvd, self.disc);
            v
        } else if (ps2_sio2::BASE..Self::SIO2_END).contains(&phys_addr) {
            self.sio2.read32(phys_addr - ps2_sio2::BASE, now).0
        } else if (ps2_spu2::BASE..Self::SPU2_END).contains(&phys_addr) {
            self.spu2.read32(phys_addr - ps2_spu2::BASE, now).0
        } else {
            0
        }
    }

    fn write8(&mut self, phys_addr: u32, value: u8, now: Cycle) {
        if (ps2_sif::IOP_BASE..Self::SIF_END).contains(&phys_addr) {
            let _ = self.sif.iop_device().write8(phys_addr - ps2_sif::IOP_BASE, value, now);
        } else if (ps2_cdvd::BASE..Self::CDVD_END).contains(&phys_addr) {
            let _ = self.cdvd.write8(phys_addr - ps2_cdvd::BASE, value, now);
            fill_cdvd_sector(self.cdvd, self.disc);
        } else if (ps2_sio2::BASE..Self::SIO2_END).contains(&phys_addr) {
            let _ = self.sio2.write8(phys_addr - ps2_sio2::BASE, value, now);
        } else if (ps2_spu2::BASE..Self::SPU2_END).contains(&phys_addr) {
            let _ = self.spu2.write8(phys_addr - ps2_spu2::BASE, value, now);
        }
    }

    fn write16(&mut self, phys_addr: u32, value: u16, now: Cycle) {
        if (ps2_sif::IOP_BASE..Self::SIF_END).contains(&phys_addr) {
            let _ = self.sif.iop_device().write16(phys_addr - ps2_sif::IOP_BASE, value, now);
        } else if (ps2_cdvd::BASE..Self::CDVD_END).contains(&phys_addr) {
            let _ = self.cdvd.write16(phys_addr - ps2_cdvd::BASE, value, now);
            fill_cdvd_sector(self.cdvd, self.disc);
        } else if (ps2_sio2::BASE..Self::SIO2_END).contains(&phys_addr) {
            let _ = self.sio2.write16(phys_addr - ps2_sio2::BASE, value, now);
        } else if (ps2_spu2::BASE..Self::SPU2_END).contains(&phys_addr) {
            let _ = self.spu2.write16(phys_addr - ps2_spu2::BASE, value, now);
        }
    }

    fn write32(&mut self, phys_addr: u32, value: u32, now: Cycle) {
        if (ps2_sif::IOP_BASE..Self::SIF_END).contains(&phys_addr) {
            let _ = self.sif.iop_device().write32(phys_addr - ps2_sif::IOP_BASE, value, now);
        } else if (ps2_cdvd::BASE..Self::CDVD_END).contains(&phys_addr) {
            let _ = self.cdvd.write32(phys_addr - ps2_cdvd::BASE, value, now);
            fill_cdvd_sector(self.cdvd, self.disc);
        } else if (ps2_sio2::BASE..Self::SIO2_END).contains(&phys_addr) {
            let _ = self.sio2.write32(phys_addr - ps2_sio2::BASE, value, now);
        } else if (ps2_spu2::BASE..Self::SPU2_END).contains(&phys_addr) {
            let _ = self.spu2.write32(phys_addr - ps2_spu2::BASE, value, now);
        }
    }

    fn dma_dreq(&mut self, channel: IopChannel, now: Cycle) -> bool {
        match channel {
            IopChannel::Sif2 => self.sif.iop_dma(ps2_sif::Port::Sif2).dreq(now),
            IopChannel::Cdvd => self.cdvd.dreq(now),
            IopChannel::Spu2Core0 => self.spu2.core_dma(0).dreq(now),
            IopChannel::Spu2Core1 => self.spu2.core_dma(1).dreq(now),
            IopChannel::Sif0 => self.sif.iop_dma(ps2_sif::Port::Sif0).dreq(now),
            IopChannel::Sif1 => self.sif.iop_dma(ps2_sif::Port::Sif1).dreq(now),
            IopChannel::Sio2In => self.sio2.dma_in().dreq(now),
            IopChannel::Sio2Out => self.sio2.dma_out().dreq(now),
            _ => false,
        }
    }

    fn dma_transfer_words(
        &mut self,
        channel: IopChannel,
        dir: Direction,
        data: &mut [u32],
        now: Cycle,
    ) -> usize {
        match channel {
            IopChannel::Sif2 => {
                self.sif.iop_dma(ps2_sif::Port::Sif2).transfer_words(dir, data, now)
            }
            IopChannel::Cdvd => {
                fill_cdvd_sector(self.cdvd, self.disc);
                self.cdvd.transfer_words(dir, data, now)
            }
            IopChannel::Spu2Core0 => self.spu2.core_dma(0).transfer_words(dir, data, now),
            IopChannel::Spu2Core1 => self.spu2.core_dma(1).transfer_words(dir, data, now),
            IopChannel::Sif0 => {
                self.sif.iop_dma(ps2_sif::Port::Sif0).transfer_words(dir, data, now)
            }
            IopChannel::Sif1 => {
                self.sif.iop_dma(ps2_sif::Port::Sif1).transfer_words(dir, data, now)
            }
            IopChannel::Sio2In => self.sio2.dma_in().transfer_words(dir, data, now),
            IopChannel::Sio2Out => self.sio2.dma_out().transfer_words(dir, data, now),
            _ => 0,
        }
    }

    fn dma_end(&mut self, channel: IopChannel, now: Cycle) {
        match channel {
            IopChannel::Sif2 => self.sif.iop_dma(ps2_sif::Port::Sif2).end(now),
            IopChannel::Cdvd => self.cdvd.end(now),
            IopChannel::Spu2Core0 => self.spu2.core_dma(0).end(now),
            IopChannel::Spu2Core1 => self.spu2.core_dma(1).end(now),
            IopChannel::Sif0 => self.sif.iop_dma(ps2_sif::Port::Sif0).end(now),
            IopChannel::Sif1 => self.sif.iop_dma(ps2_sif::Port::Sif1).end(now),
            IopChannel::Sio2In => self.sio2.dma_in().end(now),
            IopChannel::Sio2Out => self.sio2.dma_out().end(now),
            _ => {}
        }
    }

    #[inline(always)]
    fn on_data_read(&mut self, phys_addr: u32, bytes: u8) {
        if let Some(cb) = self.on_read.as_deref_mut() {
            cb(phys_addr, bytes);
        }
    }

    #[inline(always)]
    fn has_data_read_hook(&self) -> bool {
        self.on_read.is_some()
    }
}

#[inline]
const fn words_to_qword(words: [u32; 4]) -> Qword {
    (words[0] as u128)
        | ((words[1] as u128) << 32)
        | ((words[2] as u128) << 64)
        | ((words[3] as u128) << 96)
}

/// Refreshes plain-data cross-unit signals between VIF0/VIF1, VU0/VU1, and GIF.
#[inline]
fn sync_vif0_and_vu0_signals(vu0: &mut ps2_vu::Vu, vif0: &mut ps2_vif::Vif) {
    vif0.signals.vu_running = vu0.running;
    vu0.signals.vif_itop = vif0.itop as u16;
    vu0.vu1_running = false;
}

fn sync_vif_and_vu_signals(vus: &mut ps2_vu::Vus, vifs: &mut ps2_vif::Vifs, gif: &ps2_gif::Gif) {
    vifs.vif0.signals.vu_running = vus.vu0.running;
    let active = gif.arbiter.active();
    let gif_paused = gif.is_paused();
    let vu1_xgkick_pending = vus.vu1.xgkick.active || vus.vu1.xgkick.out_len > 0;
    vifs.vif1.signals = ps2_vif::VifSignals {
        vu_running: vus.vu1.running,
        gif_path1_active: active == Some(GifPath::Path1) || vu1_xgkick_pending,
        gif_path2_active: active == Some(GifPath::Path2),
        gif_path2_ready: !gif_paused
            && !gif.dir_gs_to_ee
            && matches!(active, None | Some(GifPath::Path2)),
        gif_path3_pending: active == Some(GifPath::Path3)
            || (gif.arbiter.is_queued(GifPath::Path3) && !gif.arbiter.path3_masked),
        gif_path3_image_mode: gif.path3_in_image_mode(),
    };
    vus.vu0.signals.vif_itop = vifs.vif0.itop as u16;
    vus.vu0.vu1_running = vus.vu1.running;
    vus.vu1.signals = ps2_vu::VuSignals {
        gif_path1_ready: !gif_paused
            && !gif.dir_gs_to_ee
            && matches!(active, None | Some(GifPath::Path1)),
        vif_itop: vifs.vif1.itop as u16,
        vif_top: vifs.vif1.top as u16,
    };
}

/// Refreshes one VIF's cross-unit signals against its paired VU and the GIF.
#[inline(always)]
fn refresh_single_vif_signals(vif: &mut ps2_vif::Vif, vu: &ps2_vu::Vu, gif: &ps2_gif::Gif) {
    vif.signals.vu_running = vu.running;
    if vif.unit == ps2_vif::VifUnit::Vif1 {
        let active = gif.arbiter.active();
        let gif_paused = gif.is_paused();
        let vu1_xgkick_pending = vu.xgkick.active || vu.xgkick.out_len > 0;
        vif.signals.gif_path1_active = active == Some(GifPath::Path1) || vu1_xgkick_pending;
        vif.signals.gif_path2_active = active == Some(GifPath::Path2);
        vif.signals.gif_path2_ready =
            !gif_paused && !gif.dir_gs_to_ee && matches!(active, None | Some(GifPath::Path2));
        vif.signals.gif_path3_pending = active == Some(GifPath::Path3)
            || (gif.arbiter.is_queued(GifPath::Path3) && !gif.arbiter.path3_masked);
        vif.signals.gif_path3_image_mode = gif.path3_in_image_mode();
    }
}

/// Applies pending VIF actions to the paired VU and (for VIF1) to the GIF/GS.
fn drain_vif_actions<G: GsInput>(
    vif: &mut ps2_vif::Vif,
    vu: &mut ps2_vu::Vu,
    gif: &mut ps2_gif::Gif,
    gs: &mut G,
    now: Cycle,
) {
    while let Some(peeked) = vif.peek_action() {
        if matches!(peeked, ps2_vif::VifAction::Path2Qword(_)) {
            let ready = !gif.is_paused()
                && !gif.dir_gs_to_ee
                && matches!(gif.arbiter.active(), None | Some(GifPath::Path2));
            if !ready {
                gif.request_path(GifPath::Path2);
                break;
            }
        }
        let Some((action, lane_mask)) = vif.pop_action_with_mask() else {
            break;
        };
        match action {
            ps2_vif::VifAction::WriteVuCode { byte_addr, word } => {
                let len = vu.code.len();
                if len >= 4 {
                    let off = (usize::from(byte_addr) & !3) % len;
                    vu.code[off..off + 4].copy_from_slice(&word.to_le_bytes());
                    vu.bump_code_gen();
                }
            }
            ps2_vif::VifAction::WriteVuData { qword_addr, value } => {
                let merged = if lane_mask == 0xF {
                    value
                } else {
                    let mut cur = vu.read_data_qword(usize::from(qword_addr));
                    for lane in 0..4 {
                        if ((lane_mask >> lane) & 1) != 0 {
                            cur[lane] = value[lane];
                        }
                    }
                    cur
                };
                vu.write_data_qword(usize::from(qword_addr), merged);
            }
            ps2_vif::VifAction::StartVu { byte_addr } => {
                vu.catch_up(now);
                vu.signals.vif_itop = vif.itop as u16;
                vu.signals.vif_top = vif.top as u16;
                vu.start_micro(byte_addr);
                vif.signals.vu_running = vu.running;
            }
            ps2_vif::VifAction::ContinueVu => {
                vu.catch_up(now);
                vu.signals.vif_itop = vif.itop as u16;
                vu.signals.vif_top = vif.top as u16;
                vu.continue_micro();
                vif.signals.vu_running = vu.running;
            }
            ps2_vif::VifAction::Path2Qword(words) => {
                let _ = gif.feed_qword(GifPath::Path2, words_to_qword(words), gs, now);
            }
            ps2_vif::VifAction::SetPath3Mask(masked) => {
                gif.set_vif_path3_mask(masked);
            }
        }
    }
    refresh_single_vif_signals(vif, vu, gif);
}

/// Catches up a VIF directly to `to`, bypassing the 32-entry action queue for
/// bulk unmasked `UNPACK` and `DIRECT` PATH2 transfers.
#[inline]
fn catch_up_vif_to<G: GsInput>(
    vif: &mut ps2_vif::Vif,
    vu: &mut ps2_vu::Vu,
    gif: &mut ps2_gif::Gif,
    gs: &mut G,
    to: Cycle,
) {
    refresh_single_vif_signals(vif, vu, gif);
    catch_up_vif_to_presynced(vif, vu, gif, gs, to);
}

/// Same as [`catch_up_vif_to`] when the caller has already called
/// [`refresh_single_vif_signals`].
fn catch_up_vif_to_presynced<G: GsInput>(
    vif: &mut ps2_vif::Vif,
    vu: &mut ps2_vu::Vu,
    gif: &mut ps2_gif::Gif,
    gs: &mut G,
    to: Cycle,
) {
    #[derive(Clone, Copy)]
    enum PendingVuCmd {
        Start { byte_addr: u16, at: Cycle },
        Continue { at: Cycle },
    }
    struct CoreVifSink<'a, G> {
        gif: &'a mut ps2_gif::Gif,
        gs: &'a mut G,
        touched_gif: bool,
        pending_vu: Option<PendingVuCmd>,
        stop_for_vu_cmd: bool,
    }
    impl<G: GsInput> ps2_vif::VifDirectSink for CoreVifSink<'_, G> {
        #[inline]
        fn on_path2_words(&mut self, qwords: &[[u32; 4]], at: Cycle) -> usize {
            if self.gif.is_paused() || self.gif.dir_gs_to_ee {
                return 0;
            }
            if !matches!(self.gif.arbiter.active(), None | Some(GifPath::Path2)) {
                self.gif.request_path(GifPath::Path2);
                return 0;
            }
            let accepted = self.gif.feed_path2_words(qwords, self.gs, at);
            if accepted > 0 {
                self.touched_gif = true;
            }
            accepted
        }

        #[inline]
        fn on_action(&mut self, action: ps2_vif::VifAction, _mask: u8, at: Cycle) -> bool {
            match action {
                ps2_vif::VifAction::Path2Qword(words) => {
                    if self.gif.is_paused() || self.gif.dir_gs_to_ee {
                        return false;
                    }
                    if !matches!(self.gif.arbiter.active(), None | Some(GifPath::Path2)) {
                        self.gif.request_path(GifPath::Path2);
                        return false;
                    }
                    let _ = self.gif.feed_qword_fast(
                        GifPath::Path2,
                        words_to_qword(words),
                        self.gs,
                        at,
                    );
                    self.touched_gif = true;
                    true
                }
                ps2_vif::VifAction::WriteVuCode { .. } | ps2_vif::VifAction::WriteVuData { .. } => {
                    true
                }
                ps2_vif::VifAction::StartVu { byte_addr } => {
                    if self.pending_vu.is_none() {
                        self.pending_vu = Some(PendingVuCmd::Start { byte_addr, at });
                        true
                    } else {
                        self.stop_for_vu_cmd = true;
                        false
                    }
                }
                ps2_vif::VifAction::ContinueVu => {
                    if self.pending_vu.is_none() {
                        self.pending_vu = Some(PendingVuCmd::Continue { at });
                        true
                    } else {
                        self.stop_for_vu_cmd = true;
                        false
                    }
                }
                ps2_vif::VifAction::SetPath3Mask(masked) => {
                    self.gif.set_vif_path3_mask(masked);
                    self.touched_gif = true;
                    true
                }
            }
        }
    }

    let mut need_refresh = false;
    loop {
        if need_refresh {
            refresh_single_vif_signals(vif, vu, gif);
        }
        let mut sink =
            CoreVifSink { gif, gs, touched_gif: false, pending_vu: None, stop_for_vu_cmd: false };
        let code_written = vif.catch_up_direct_streaming(to, &mut vu.data, &mut vu.code, &mut sink);
        let touched_gif = sink.touched_gif;
        let pending_vu = sink.pending_vu;
        let stop_for_vu_cmd = sink.stop_for_vu_cmd;
        if touched_gif {
            gif.finish_burst();
        }
        if code_written {
            vu.bump_code_gen();
        }
        if let Some(cmd) = pending_vu {
            match cmd {
                PendingVuCmd::Start { byte_addr, at } => {
                    vu.catch_up(at);
                    vu.signals.vif_itop = vif.itop as u16;
                    vu.signals.vif_top = vif.top as u16;
                    vu.start_micro(byte_addr);
                }
                PendingVuCmd::Continue { at } => {
                    vu.catch_up(at);
                    vu.signals.vif_itop = vif.itop as u16;
                    vu.signals.vif_top = vif.top as u16;
                    vu.continue_micro();
                }
            }
            vif.signals.vu_running = vu.running;
        }
        if stop_for_vu_cmd {
            drain_vif_actions(vif, vu, gif, gs, vif.at);
            if vif.at < to {
                need_refresh = true;
                continue;
            }
            return;
        }
        if touched_gif {
            refresh_single_vif_signals(vif, vu, gif);
        }
        break;
    }
}

/// Runs VU1 up to `now` (via `vu1_jit` if active), streaming `XGKICK` PATH1
/// quadwords straight into `gif`/`gs` in a single JIT call without 16-cycle
/// staging buffer chunking.
fn catch_up_vu1_streaming<G: GsInput>(
    vu1: &mut ps2_vu::Vu,
    vu1_jit: Option<&mut ps2_vu_jit::VuJit>,
    gif: &mut ps2_gif::Gif,
    gs: &mut G,
    now: Cycle,
) {
    if let Some(jit) = vu1_jit {
        jit.catch_up_with_path1_bytes_sink(vu1, now, |bytes| gif.feed_path1_bytes(bytes, gs, now));
        gif.finish_burst();
        drain_vu1_path1(vu1, gif, gs, now);
        vu1.signals.gif_path1_ready = !gif.is_paused()
            && !gif.dir_gs_to_ee
            && matches!(gif.arbiter.active(), None | Some(GifPath::Path1));
        return;
    }
    while vu1.at < now {
        let step_to = if vu1.xgkick.active && vu1.signals.gif_path1_ready {
            let room = ps2_vu::pipeline::PATH1_QUEUE_QWORDS
                .saturating_sub(usize::from(vu1.xgkick.out_len))
                .max(1) as u64;
            vu1.at.saturating_add(room).min(now)
        } else {
            now
        };
        let prev_at = vu1.at;
        vu1.catch_up(step_to);
        drain_vu1_path1(vu1, gif, gs, now);
        vu1.signals.gif_path1_ready = !gif.is_paused()
            && !gif.dir_gs_to_ee
            && matches!(gif.arbiter.active(), None | Some(GifPath::Path1));
        if vu1.at <= prev_at || vu1.is_completely_idle() {
            if vu1.is_completely_idle() {
                vu1.at = now;
            }
            break;
        }
    }
}

/// Runs VU1 up to `limit` (via `vu1_jit` if active), stopping at the exact
/// cycle VU1 becomes ready for a stalled VIF1 (`!running` and, when
/// `wait_path1` is set, also `!xgkick.active && xgkick.out_len == 0`) without
/// fast-forwarding `vu1.at` past that completion cycle.
fn catch_up_vu1_streaming_until_vif_ready<G: GsInput>(
    vu1: &mut ps2_vu::Vu,
    vu1_jit: Option<&mut ps2_vu_jit::VuJit>,
    gif: &mut ps2_gif::Gif,
    gs: &mut G,
    limit: Cycle,
    wait_path1: bool,
) {
    if let Some(jit) = vu1_jit {
        jit.catch_up_with_path1_bytes_sink_until_vif_ready(vu1, limit, wait_path1, |bytes| {
            gif.feed_path1_bytes(bytes, gs, limit)
        });
        gif.finish_burst();
        drain_vu1_path1(vu1, gif, gs, vu1.at);
        vu1.signals.gif_path1_ready = !gif.is_paused()
            && !gif.dir_gs_to_ee
            && matches!(gif.arbiter.active(), None | Some(GifPath::Path1));
        return;
    }
    while vu1.at < limit {
        if !vu1.running && (!wait_path1 || (!vu1.xgkick.active && vu1.xgkick.out_len == 0)) {
            break;
        }
        let step_to = if vu1.xgkick.active && vu1.signals.gif_path1_ready {
            let room = ps2_vu::pipeline::PATH1_QUEUE_QWORDS
                .saturating_sub(usize::from(vu1.xgkick.out_len))
                .max(1) as u64;
            vu1.at.saturating_add(room).min(limit)
        } else {
            limit
        };
        let prev_at = vu1.at;
        vu1.catch_up_until_vif_ready(step_to, wait_path1);
        drain_vu1_path1(vu1, gif, gs, vu1.at);
        vu1.signals.gif_path1_ready = !gif.is_paused()
            && !gif.dir_gs_to_ee
            && matches!(gif.arbiter.active(), None | Some(GifPath::Path1));
        if vu1.at <= prev_at || vu1.is_completely_idle() {
            break;
        }
    }
}

/// Streams ready VU1 `XGKICK` quadwords into GIF PATH1 and onto the GS.
fn drain_vu1_path1<G: GsInput>(
    vu1: &mut ps2_vu::Vu,
    gif: &mut ps2_gif::Gif,
    gs: &mut G,
    now: Cycle,
) {
    if vu1.xgkick.out_len > 0
        && !gif.dir_gs_to_ee
        && !matches!(gif.arbiter.active(), None | Some(GifPath::Path1))
    {
        gif.request_path(GifPath::Path1);
    }
    while !gif.is_paused()
        && !gif.dir_gs_to_ee
        && matches!(gif.arbiter.active(), None | Some(GifPath::Path1))
    {
        let Some(words) = vu1.pop_path1_qword() else {
            break;
        };
        let _ = gif.feed_qword(GifPath::Path1, words_to_qword(words), gs, now);
    }
}

/// Drains GIF PATH3 FIFO into the GS and pumps GS->EE readback when active.
fn drain_gif_to_gs<G: GsInput>(gif: &mut ps2_gif::Gif, gs: &mut G, now: Cycle) {
    let _ = gif.drain_path3(gs, now);
    let _ = gif.pump_gs_to_ee(gs, now);
}

/// Dispatches an `N`-byte read (`1`, `2`, `4`, `8`, or `16`) to any [`Device`].
fn device_read_bytes<const N: usize, D: Device>(
    dev: &mut D,
    offset: u32,
    now: Cycle,
) -> ([u8; N], Cost) {
    let mut out = [0u8; N];
    let cost = match N {
        1 => {
            let (v, c) = dev.read8(offset, now);
            out[0] = v;
            c
        }
        2 => {
            let (v, c) = dev.read16(offset, now);
            out.copy_from_slice(&v.to_le_bytes());
            c
        }
        4 => {
            let (v, c) = dev.read32(offset, now);
            out.copy_from_slice(&v.to_le_bytes());
            c
        }
        8 => {
            let (v, c) = dev.read64(offset, now);
            out.copy_from_slice(&v.to_le_bytes());
            c
        }
        16 => {
            let (v, c) = dev.read128(offset, now);
            out.copy_from_slice(&v.to_le_bytes());
            c
        }
        _ => CORE_ACCESS_COST,
    };
    (out, cost)
}

/// Dispatches an `N`-byte write (`1`, `2`, `4`, `8`, or `16`) to any [`Device`].
fn device_write_bytes<const N: usize, D: Device>(
    dev: &mut D,
    offset: u32,
    bytes: [u8; N],
    now: Cycle,
) -> Cost {
    let mut full = [0u8; 16];
    full[..N].copy_from_slice(&bytes);
    match N {
        1 => dev.write8(offset, full[0], now),
        2 => dev.write16(offset, u16::from_le_bytes([full[0], full[1]]), now),
        4 => dev.write32(offset, u32::from_le_bytes([full[0], full[1], full[2], full[3]]), now),
        8 => dev.write64(offset, u64::from_le_bytes(full[..8].try_into().unwrap_or([0; 8])), now),
        16 => dev.write128(offset, u128::from_le_bytes(full), now),
        _ => CORE_ACCESS_COST,
    }
}

/// Resets a [`ps2_vu::Vu`] in place, reusing its existing code and data buffers.
fn reset_vu_in_place(vu: &mut ps2_vu::Vu, unit: ps2_vu::Unit, slice_cycles: Cycle) {
    let mut code = std::mem::take(&mut vu.code);
    let mut data = std::mem::take(&mut vu.data);
    let len = unit.mem_len();
    code.fill(0);
    if code.len() != len {
        code.resize(len, 0);
    }
    data.fill(0);
    if data.len() != len {
        data.resize(len, 0);
    }
    let mut fresh = ps2_vu::Vu {
        unit,
        code,
        data,
        signals: ps2_vu::VuSignals { gif_path1_ready: true, vif_itop: 0, vif_top: 0 },
        slice_cycles: slice_cycles.max(1),
        ..ps2_vu::Vu::default()
    };
    fresh.vf[0] = [
        ps2_vu::float::POS_ZERO,
        ps2_vu::float::POS_ZERO,
        ps2_vu::float::POS_ZERO,
        ps2_vu::float::ONE,
    ];
    *vu = fresh;
}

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
    disc: Option<&'a DiscSource>,
    deadline: &'a mut Deadline,
    slice_cycles: Cycle,
    iop_active: bool,
    vu0_micro_active: &'a mut bool,
    vu1_micro_active: &'a mut bool,
    signals_dirty: bool,
    peers: Option<&'a mut dyn DmaPeers>,
    vu0_jit: Option<&'a mut ps2_vu_jit::VuJit>,
    vu1_jit: Option<&'a mut ps2_vu_jit::VuJit>,
    /// Set while VIF1, VU1, the GIF and the GS run elsewhere.
    link: Option<&'a mut gfx::Link>,
    iop_jit: Option<&'a mut ps2_iop_jit::IopJit>,
}

impl BusView<'_> {
    /// Syncs `INT0`, `INT1`, and `CPCOND0` into `cop0` only when a bus access
    /// may have changed them, and returns the current deadline cycle.
    #[inline]
    fn sync_signals_and_deadline(&mut self, cop0: &mut Cop0) -> Cycle {
        if self.signals_dirty {
            self.signals_dirty = false;
            cop0.set_int0(self.bus.int0_asserted());
            cop0.set_int1(self.bus.int1_asserted());
            cop0.cpcond0 = self.bus.cpcond0();
        }
        self.deadline.at()
    }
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

    /// Forwards any pending EE interrupt lines from GS/VU/VIF/IPU into `ps2-bus`'s INTC.
    fn forward_ee_irqs(&mut self, now: Cycle) {
        let mut lines = Lines(
            self.vus.vu0.take_irq_lines().take()
                | self.vus.vu1.take_irq_lines().take()
                | self.vifs.vif0.take_irq_lines().take()
                | self.vifs.vif1.take_irq_lines().take()
                | self.gs.take_ee_irqs()
                | self.ipu.take_irqs().take(),
        );
        if lines.0 != 0 {
            if let Some(peers) = self.peers.as_deref_mut() {
                self.bus.absorb_lines_with_peers(&mut lines, now, peers);
            } else {
                let mut internal = MachineDmaPeers {
                    vus: self.vus,
                    vifs: self.vifs,
                    gif: self.gif,
                    gs: self.gs,
                    ipu: self.ipu,
                    sif: self.sif,
                    vu0_jit: self.vu0_jit.as_deref_mut(),
                    vu1_jit: self.vu1_jit.as_deref_mut(),
                    link: self.link.as_deref_mut(),
                };
                self.bus.absorb_lines_with_peers(&mut lines, now, &mut internal);
            }
        }
    }

    /// Forwards any pending IOP interrupt lines from GS/SPU2/CDVD/SIO2 into `ps2-iop`.
    fn forward_iop_irqs(&mut self) {
        let new_lines = self.gs.take_iop_irqs()
            | self.spu2.take_irqs().take()
            | self.cdvd.take_irqs().take()
            | self.sio2.take_irqs().take();
        if new_lines != 0 {
            self.iop.raised |= new_lines;
            if self.iop_active
                && (self.iop.raised & self.iop.i_mask) != 0
                && (self.iop.i_ctrl & 1) != 0
            {
                self.deadline.earlier(self.iop.at.saturating_add(8));
            }
        }
    }

    /// Pumps VIF actions, VU1 PATH1, and GIF PATH3 into the GS and tightens
    /// the deadline for any newly runnable part.
    fn pump_graphics_pipeline(&mut self, now: Cycle) {
        let vu0_code_gen_before = self.vus.vu0.code_gen;
        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
        drain_vif_actions(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
        drain_vif_actions(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, now);
        if (self.vus.vu0.code_gen != vu0_code_gen_before
            || self.vus.vu0.running
            || self.vif0_has_pending_work())
            && let Some(jit) = self.vu0_jit.as_deref_mut()
        {
            jit.clear_direct_ready();
        }
        if self.vus.vu0.running {
            *self.vu0_micro_active = true;
            self.deadline.earlier(self.vus.vu0.at.saturating_add(self.slice_cycles));
        }
        if self.vus.vu1.running {
            *self.vu1_micro_active = true;
            self.deadline
                .earlier(self.vus.vu1.at.saturating_add(effective_vu1_slice(self.slice_cycles)));
        }
        drain_vu1_path1(&mut self.vus.vu1, self.gif, self.gs, now);
        drain_gif_to_gs(self.gif, self.gs, now);
        pump_gs_to_vif1(&mut self.vifs.vif1, self.gif, self.gs, now);
        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
        self.forward_ee_irqs(now);
        self.forward_iop_irqs();
        self.deadline.earlier(self.vifs.vif0.next_event());
        self.deadline.earlier(self.vifs.vif1.next_event());
        self.deadline.earlier(self.gs.next_event());
        self.deadline.earlier(self.ipu.next_event());
        if let Some(link) = self.link.as_deref() {
            self.deadline.earlier(link.next);
        }
    }

    /// Whether `phys` belongs to the parts that `link` runs elsewhere.
    fn is_away(&self, region: Region, offset: u32) -> bool {
        self.link.is_some()
            && match region {
                Region::Vu1Code | Region::Vu1Data => true,
                Region::Io => matches!(
                    map::decode_io(offset),
                    Some((IoBlock::Vif1 | IoBlock::Vif1Fifo | IoBlock::Gif | IoBlock::GifFifo, _))
                ),
                _ => false,
            }
    }

    /// Reads from a part that runs elsewhere.
    #[cold]
    fn read_away<const N: usize>(&mut self, phys: u32, now: Cycle) -> [u8; N] {
        // A loop that waits for the graphics thread polls often, and mostly no
        // DMA runs meanwhile that the answer could depend on.
        if !self.bus.any_dma_runnable()
            && let Some(link) = self.link.as_deref_mut()
            && let Some(v) = link.poll::<N>(phys, now, self.gs)
        {
            link.raise(&mut self.vifs.vif1, &mut self.vus.vu1);
            return v;
        }
        self.catch_up_bus_if_dma_runnable(now);
        let mut out = [0u8; N];
        if let Some(link) = self.link.as_deref_mut() {
            out = link.read::<N>(phys, now, self.gs);
            link.raise(&mut self.vifs.vif1, &mut self.vus.vu1);
        }
        self.pump_graphics_pipeline(now);
        out
    }

    /// Writes to a part that runs elsewhere.
    #[cold]
    fn write_away<const N: usize>(&mut self, phys: u32, bytes: [u8; N], now: Cycle) {
        self.catch_up_bus_if_dma_runnable(now);
        if let Some(link) = self.link.as_deref_mut() {
            link.write::<N>(phys, bytes, now);
        }
        self.pump_graphics_pipeline(now);
    }

    /// Catches up the IOP (with all IOP peripherals attached) to `now` on
    /// access to IOP RAM or SIF registers.
    fn catch_up_iop_on_access(&mut self, now: Cycle) {
        if now > self.iop.at {
            self.forward_iop_irqs();
            let mut periph = MachineIopPeripherals {
                rom: &self.bus.rom,
                sif: self.sif,
                cdvd: self.cdvd,
                disc: self.disc,
                spu2: self.spu2,
                sio2: self.sio2,
                on_read: None,
            };
            if let Some(jit) = self.iop_jit.as_deref_mut() {
                self.iop.catch_up_with_runner(now, &mut periph, jit);
            } else {
                self.iop.catch_up_with(now, &mut periph);
            }
            self.forward_iop_irqs();
            if self.iop_active {
                self.deadline
                    .earlier(self.iop.at.saturating_add(effective_iop_slice(self.slice_cycles)));
            }
        }
    }

    /// Catches up VU0 to `now` on access to VU0 memory or VIF0 registers.
    fn catch_up_vu0_on_access(&mut self, now: Cycle) {
        if now > self.vus.vu0.at {
            let was_running = self.vus.vu0.running;
            self.vus.vu0.signals.vif_itop = self.vifs.vif0.itop as u16;
            self.vus.vu0.vu1_running = self.vus.vu1.running;
            if let Some(jit) = self.vu0_jit.as_deref_mut() {
                jit.catch_up(&mut self.vus.vu0, now);
            } else {
                self.vus.vu0.catch_up(now);
            }
            if was_running && !self.vus.vu0.running {
                *self.vu0_micro_active = false;
                self.vifs.vif0.signals.vu_running = false;
            }
            if *self.vu0_micro_active || self.vus.vu0.running {
                self.deadline.earlier(self.vus.vu0.at.saturating_add(self.slice_cycles));
            }
            if (self.vus.vu0.running
                || self.vus.vu0.fdiv.busy
                || self.vus.vu0.efu.busy
                || self.vus.vu0.fmac.is_active())
                && let Some(jit) = self.vu0_jit.as_deref_mut()
            {
                jit.clear_direct_ready();
            }
        }
    }

    /// Runs VU0 until an `M` bit lets a waiting `QMTC2.I` or `CTC2.I` go on, or its program
    /// ends, and at most to `limit`. Returns the cycle in which `word` goes on.
    fn advance_vu0_to_release(&mut self, word: u32, limit: Cycle, try_release: bool) -> Cycle {
        self.vus.vu0.signals.vif_itop = self.vifs.vif0.itop as u16;
        self.vus.vu0.vu1_running = self.vus.vu1.running;
        let vu0 = &mut self.vus.vu0;
        if try_release
            && (word >> 21) & 0x1F == 5
            && let Some(jit) = self.vu0_jit.as_deref_mut()
            && let Some(at) = jit.run_to_end_with_release(vu0, (word >> 11) as u8 & 0x1F, limit)
        {
            *self.vu0_micro_active = false;
            return at;
        }
        while vu0.running && !vu0.interlock_released && vu0.at < limit {
            if let Some(jit) = self.vu0_jit.as_deref_mut() {
                // Compiled code does not stop at the bit, so it runs no further than that.
                let to = limit.min(vu0.at + vu0.least_cycles_to_release());
                jit.catch_up_until_cop2_ready_ex(vu0, to, false);
            } else {
                vu0.step_one_cycle();
            }
        }
        if !vu0.running {
            *self.vu0_micro_active = false;
        }
        vu0.at
    }

    #[inline]
    fn exec_cop2_with_limit_inner(
        &mut self,
        word: u32,
        rt_value: [u32; 4],
        now: Cycle,
        limit: Cycle,
        skip_vif0_check: bool,
        from_ee_jit: bool,
    ) -> (Cop2Outcome, Cycle) {
        if !skip_vif0_check && self.vif0_has_pending_work() {
            self.catch_up_vif0_before_vu0(now);
        }
        let mut tried_release = false;
        // Single-shot VU0 interlock catch-up: when VU0 is running micro-mode and
        // this COP2 instruction unconditionally interlocks until `!vu0.running`
        // (`QMFC2.I`, `CFC2.I`, `VCALLMS`, `VCALLMSR`, or any CO=1 macro op) or
        // until release (`QMTC2.I`), advance VU0 in ONE call up to `limit`,
        // avoiding a mid-E-bit split and eliminating the second `exec_cop2`.
        if self.vus.vu0.running && limit > now {
            let rs = (word >> 21) & 0x1F;
            if rs == 0x05 && (word & 1) != 0 {
                tried_release = true;
                let rd = ((word >> 11) & 0x1F) as u8;
                self.vus.vu0.signals.vif_itop = self.vifs.vif0.itop as u16;
                self.vus.vu0.vu1_running = self.vus.vu1.running;
                if let Some(jit) = self.vu0_jit.as_deref_mut() {
                    let release = if from_ee_jit {
                        jit.run_to_end_with_release_at_from_ee(&mut self.vus.vu0, rd, now, limit)
                    } else {
                        jit.run_to_end_with_release_at(&mut self.vus.vu0, rd, now, limit)
                    };
                    if let Some(at) = release {
                        *self.vu0_micro_active = false;
                        let cur_now = at.max(now);
                        if cur_now > self.vus.vu0.at {
                            if self.vus.vu0.fmac.is_active() {
                                let steps = (cur_now - self.vus.vu0.at).min(4);
                                self.vus.vu0.fmac.advance_by(
                                    steps,
                                    &mut self.vus.vu0.mac_flags,
                                    &mut self.vus.vu0.clip_flags,
                                    &mut self.vus.vu0.status_flags,
                                );
                            }
                            self.vus.vu0.at = cur_now;
                        }
                        self.vus.vu0.interlock_released = false;
                        if rd != 0 {
                            self.vus.vu0.vf[usize::from(rd)] = rt_value;
                        }
                        return (Cop2Outcome::Completed, cur_now);
                    }
                    if !self.vus.vu0.interlock_released && !jit.vu0_has_m_bit(&self.vus.vu0) {
                        jit.catch_up_until_cop2_ready_at(&mut self.vus.vu0, now, limit, false);
                        if !self.vus.vu0.running {
                            *self.vu0_micro_active = false;
                        }
                        if self.vus.vu0.running {
                            return (Cop2Outcome::Stalled, self.vus.vu0.at.max(now));
                        }
                        let cur_now = self.vus.vu0.at.max(now);
                        if cur_now >= limit {
                            return (Cop2Outcome::Stalled, cur_now);
                        }
                        if self.vus.vu0.fdiv.busy {
                            let outcome = self.exec_cop2(word, rt_value, cur_now);
                            return (outcome, cur_now);
                        }
                        if cur_now > self.vus.vu0.at {
                            if self.vus.vu0.fmac.is_active() {
                                let steps = (cur_now - self.vus.vu0.at).min(4);
                                self.vus.vu0.fmac.advance_by(
                                    steps,
                                    &mut self.vus.vu0.mac_flags,
                                    &mut self.vus.vu0.clip_flags,
                                    &mut self.vus.vu0.status_flags,
                                );
                            }
                            self.vus.vu0.at = cur_now;
                        }
                        self.vus.vu0.interlock_released = false;
                        if rd != 0 {
                            self.vus.vu0.vf[usize::from(rd)] = rt_value;
                        }
                        return (Cop2Outcome::Completed, cur_now);
                    }
                }
            } else if (matches!(rs, 0x01 | 0x02) && (word & 1) != 0) || (rs & 0x10) != 0 {
                let func = word & 0x3F;
                let op2 = (func & 3) | (((word >> 6) & 0x1F) << 2);
                let wait_fdiv = (rs & 0x10) != 0 && func >= 0x3C && matches!(op2, 0x38..=0x3B);
                self.vus.vu0.signals.vif_itop = self.vifs.vif0.itop as u16;
                self.vus.vu0.vu1_running = self.vus.vu1.running;
                if let Some(jit) = self.vu0_jit.as_deref_mut() {
                    jit.catch_up_until_cop2_ready_at(&mut self.vus.vu0, now, limit, wait_fdiv);
                } else {
                    while self.vus.vu0.at < limit
                        && (self.vus.vu0.running || (wait_fdiv && self.vus.vu0.fdiv.busy))
                    {
                        self.vus.vu0.step_one_cycle();
                    }
                }
                if !self.vus.vu0.running {
                    *self.vu0_micro_active = false;
                }
                if self.vus.vu0.running || (wait_fdiv && self.vus.vu0.fdiv.busy) {
                    return (Cop2Outcome::Stalled, self.vus.vu0.at.max(now));
                }
                let cur_now = self.vus.vu0.at.max(now);
                if cur_now >= limit {
                    return (Cop2Outcome::Stalled, cur_now);
                }
                if !self.vus.vu0.fdiv.busy {
                    if cur_now > self.vus.vu0.at {
                        if self.vus.vu0.fmac.is_active() {
                            let steps = (cur_now - self.vus.vu0.at).min(4);
                            self.vus.vu0.fmac.advance_by(
                                steps,
                                &mut self.vus.vu0.mac_flags,
                                &mut self.vus.vu0.clip_flags,
                                &mut self.vus.vu0.status_flags,
                            );
                        }
                        self.vus.vu0.at = cur_now;
                    }
                    if rs == 0x01 {
                        let rd = ((word >> 11) & 0x1F) as usize;
                        let value = if rd == 0 {
                            [
                                ps2_vu::float::POS_ZERO,
                                ps2_vu::float::POS_ZERO,
                                ps2_vu::float::POS_ZERO,
                                ps2_vu::float::ONE,
                            ]
                        } else {
                            self.vus.vu0.vf[rd]
                        };
                        return (
                            Cop2Outcome::WriteGpr { rt: ((word >> 16) & 0x1F) as u8, value },
                            cur_now,
                        );
                    }
                    if rs == 0x02 {
                        let rd = ((word >> 11) & 0x1F) as usize;
                        let val = match rd {
                            0 => Some(0i32),
                            1..=15 => Some(i32::from(self.vus.vu0.vi[rd])),
                            16 => Some(i32::from(self.vus.vu0.status_flags & 0x0FFF)),
                            17 => Some(i32::from(self.vus.vu0.mac_flags)),
                            18 => Some((self.vus.vu0.clip_flags & 0x00FF_FFFF) as i32),
                            21 => Some(self.vus.vu0.i as i32),
                            22 => Some(self.vus.vu0.q as i32),
                            _ => None,
                        };
                        if let Some(value) = val {
                            return (
                                Cop2Outcome::WriteGpr32 { rt: ((word >> 16) & 0x1F) as u8, value },
                                cur_now,
                            );
                        }
                    }
                    if (word >> 25) == 0x25 && func == 0x38 {
                        let byte_addr = (((word >> 6) & 0x7FFF) as u16).wrapping_mul(8);
                        self.vus.vu0.start_micro(byte_addr);
                        self.signals_dirty = true;
                        *self.vu0_micro_active = true;
                        self.deadline.earlier(self.vus.vu0.at.saturating_add(self.slice_cycles));
                        return (Cop2Outcome::Completed, cur_now);
                    }
                    if (rs & 0x10) != 0 && func >= 0x3C && matches!(op2, 0x2F | 0x3B) {
                        return (Cop2Outcome::Completed, cur_now);
                    }
                }
                let outcome = self.exec_cop2(word, rt_value, cur_now);
                return (outcome, cur_now);
            }
        }
        let mut cur_now = now;
        let mut outcome = self.exec_cop2(word, rt_value, cur_now);
        if matches!(outcome, Cop2Outcome::Stalled) && limit > cur_now {
            // `QMTC2.I` and `CTC2.I`
            let until_released = matches!((word >> 21) & 0x1F, 5 | 6) && (word & 1) != 0;
            let next_now = if until_released {
                self.advance_vu0_to_release(word, limit, !tried_release).max(cur_now)
            } else {
                self.cop2_stall_advance(cur_now, limit)
            };
            if next_now > cur_now {
                cur_now = next_now;
                if cur_now < limit {
                    outcome = self.exec_cop2(word, rt_value, cur_now);
                }
            }
        }
        (outcome, cur_now)
    }

    /// Catches up VU1 to `now` on access to VU1 memory or VIF1 registers.
    fn catch_up_vu1_on_access(&mut self, now: Cycle) {
        if now > self.vus.vu1.at {
            let was_running = self.vus.vu1.running;
            self.vus.vu1.signals = ps2_vu::VuSignals {
                gif_path1_ready: !self.gif.is_paused()
                    && !self.gif.dir_gs_to_ee
                    && matches!(self.gif.arbiter.active(), None | Some(GifPath::Path1)),
                vif_itop: self.vifs.vif1.itop as u16,
                vif_top: self.vifs.vif1.top as u16,
            };
            catch_up_vu1_streaming(
                &mut self.vus.vu1,
                self.vu1_jit.as_deref_mut(),
                self.gif,
                self.gs,
                now,
            );
            if was_running && !self.vus.vu1.running {
                *self.vu1_micro_active = false;
            }
            refresh_single_vif_signals(&mut self.vifs.vif1, &self.vus.vu1, self.gif);
            self.forward_ee_irqs(now);
            if *self.vu1_micro_active || self.vus.vu1.running {
                self.deadline.earlier(
                    self.vus.vu1.at.saturating_add(effective_vu1_slice(self.slice_cycles)),
                );
            }
        }
    }

    /// Returns whether DMAC channel 0 (`VIF0`) or `VIF0` itself has pending
    /// work that could write VU0 code/data memory or start/synchronize VU0.
    #[inline(always)]
    fn vif0_has_pending_work(&self) -> bool {
        self.bus.channels[EeChannel::Vif0 as usize].active()
            || self.vifs.vif0.fifo_len > 0
            || self.vifs.vif0.cur_qw_rem > 0
            || self.vifs.vif0.actions_len > 0
    }

    /// Catches up DMAC channel 0 (`VIF0`) and `VIF0` to `now` before a COP2
    /// instruction or `LQC2`/`SQC2` touches VU0, so background `MPG`/`UNPACK`/
    /// `MSCAL` uploads complete before `VCALLMS` or macro instructions run.
    #[cold]
    fn catch_up_vif0_before_vu0(&mut self, now: Cycle) {
        let before_sigs = (self.bus.int0_asserted(), self.bus.int1_asserted(), self.bus.cpcond0());
        let d0 = &self.bus.channels[EeChannel::Vif0 as usize];
        if d0.active() && d0.waiting_dreq {
            self.catch_up_vu0_on_access(now);
            sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
            catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
            if let Some(peers) = self.peers.as_deref_mut() {
                self.bus.poll_dma_peers(now, peers);
            } else {
                let mut internal = MachineDmaPeers {
                    vus: self.vus,
                    vifs: self.vifs,
                    gif: self.gif,
                    gs: self.gs,
                    ipu: self.ipu,
                    sif: self.sif,
                    vu0_jit: self.vu0_jit.as_deref_mut(),
                    vu1_jit: self.vu1_jit.as_deref_mut(),
                    link: self.link.as_deref_mut(),
                };
                self.bus.poll_dma_peers(now, &mut internal);
            }
        }
        self.catch_up_bus_if_dma_runnable(now);
        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
        catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
        if self.vus.vu0.running {
            self.signals_dirty = true;
            *self.vu0_micro_active = true;
            self.deadline.earlier(self.vus.vu0.at.saturating_add(self.slice_cycles));
        }
        let after_sigs = (self.bus.int0_asserted(), self.bus.int1_asserted(), self.bus.cpcond0());
        if after_sigs != before_sigs {
            self.signals_dirty = true;
            self.deadline.earlier(now);
        }
    }

    /// Catches up the EE bus (timers and runnable DMAC channels) to `now` when
    /// a DMA channel is runnable, so peripheral status/FIFO reads and writes
    /// never observe stale DMA state on a bus boundary.
    fn catch_up_bus_if_dma_runnable(&mut self, now: Cycle) {
        if self.bus.any_dma_runnable() && now > self.bus.at {
            if let Some(peers) = self.peers.as_deref_mut() {
                self.bus.catch_up_with_peers(now, peers);
            } else {
                let mut internal = MachineDmaPeers {
                    vus: self.vus,
                    vifs: self.vifs,
                    gif: self.gif,
                    gs: self.gs,
                    ipu: self.ipu,
                    sif: self.sif,
                    vu0_jit: self.vu0_jit.as_deref_mut(),
                    vu1_jit: self.vu1_jit.as_deref_mut(),
                    link: self.link.as_deref_mut(),
                };
                self.bus.catch_up_with_peers(now, &mut internal);
            }
            self.pump_graphics_pipeline(now);
        }
    }

    fn read_phys<const N: usize>(&mut self, phys: u32, now: Cycle) -> ([u8; N], Cost) {
        let Some((region, offset)) = map::decode(phys) else {
            return ([0u8; N], CORE_ACCESS_COST);
        };
        if !matches!(region, Region::Rom) {
            self.signals_dirty = true;
        }
        if self.is_away(region, offset) {
            return (self.read_away::<N>(phys, now), CORE_ACCESS_COST);
        }
        if region == Region::GsPrivileged && self.link.is_some() {
            if offset == ps2_gs::Privileged::Csr.offset() {
                if let Some(link) = self.link.as_deref_mut() {
                    link.csr_read(now, self.gs);
                    link.raise(&mut self.vifs.vif1, &mut self.vus.vu1);
                }
            } else if offset & !7 == ps2_gs::Privileged::Siglblid.offset() {
                self.catch_up_bus_if_dma_runnable(now);
                if let Some(link) = self.link.as_deref_mut() {
                    link.siglblid_read(offset, now, self.gs);
                    link.raise(&mut self.vifs.vif1, &mut self.vus.vu1);
                }
            }
        }
        match region {
            Region::Ram => {
                if let Some(peers) = self.peers.as_deref_mut() {
                    self.bus.read_ram_with_peers::<N>(offset, now, peers)
                } else {
                    let mut internal = MachineDmaPeers {
                        vus: self.vus,
                        vifs: self.vifs,
                        gif: self.gif,
                        gs: self.gs,
                        ipu: self.ipu,
                        sif: self.sif,
                        vu0_jit: self.vu0_jit.as_deref_mut(),
                        vu1_jit: self.vu1_jit.as_deref_mut(),
                        link: self.link.as_deref_mut(),
                    };
                    self.bus.read_ram_with_peers::<N>(offset, now, &mut internal)
                }
            }
            Region::Rom => self.bus.read_rom::<N>(offset),
            Region::Io => {
                self.signals_dirty = true;
                let Some((block, block_off)) = map::decode_io(offset) else {
                    return ([0u8; N], CORE_ACCESS_COST);
                };
                match block {
                    IoBlock::Timers
                    | IoBlock::DmacChannels
                    | IoBlock::Dmac
                    | IoBlock::Intc
                    | IoBlock::Misc => {
                        let (val, cost) = if let Some(peers) = self.peers.as_deref_mut() {
                            self.bus
                                .read_local_io(block, block_off, N as u8, now, peers)
                                .unwrap_or((0, CORE_ACCESS_COST))
                        } else {
                            let mut internal = MachineDmaPeers {
                                vus: self.vus,
                                vifs: self.vifs,
                                gif: self.gif,
                                gs: self.gs,
                                ipu: self.ipu,
                                sif: self.sif,
                                vu0_jit: self.vu0_jit.as_deref_mut(),
                                vu1_jit: self.vu1_jit.as_deref_mut(),
                                link: self.link.as_deref_mut(),
                            };
                            self.bus
                                .read_local_io(block, block_off, N as u8, now, &mut internal)
                                .unwrap_or((0, CORE_ACCESS_COST))
                        };
                        let full = val.to_le_bytes();
                        if block == IoBlock::Timers {
                            self.deadline.earlier(self.bus.next_event());
                        }
                        let mut out = [0u8; N];
                        out.copy_from_slice(&full[..N]);
                        (out, cost)
                    }
                    IoBlock::Sif => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_iop_on_access(now);
                        let mut dev = self.sif.ee_device();
                        device_read_bytes::<N, _>(&mut dev, block_off, now)
                    }
                    IoBlock::Vif0 => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu0_on_access(now);
                        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                        catch_up_vif_to(
                            &mut self.vifs.vif0,
                            &mut self.vus.vu0,
                            self.gif,
                            self.gs,
                            now,
                        );
                        let res = device_read_bytes::<N, _>(&mut self.vifs.vif0, block_off, now);
                        self.pump_graphics_pipeline(now);
                        res
                    }
                    IoBlock::Vif1 => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu1_on_access(now);
                        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                        catch_up_vif_to(
                            &mut self.vifs.vif1,
                            &mut self.vus.vu1,
                            self.gif,
                            self.gs,
                            now,
                        );
                        pump_gs_to_vif1(&mut self.vifs.vif1, self.gif, self.gs, now);
                        let res = device_read_bytes::<N, _>(&mut self.vifs.vif1, block_off, now);
                        self.pump_graphics_pipeline(now);
                        res
                    }
                    IoBlock::Vif0Fifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu0_on_access(now);
                        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                        let mut dev = self.vifs.vif0.fifo_device();
                        let res = device_read_bytes::<N, _>(&mut dev, block_off, now);
                        self.pump_graphics_pipeline(now);
                        res
                    }
                    IoBlock::Vif1Fifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu1_on_access(now);
                        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                        pump_gs_to_vif1(&mut self.vifs.vif1, self.gif, self.gs, now);
                        let mut dev = self.vifs.vif1.fifo_device();
                        let res = device_read_bytes::<N, _>(&mut dev, block_off, now);
                        self.pump_graphics_pipeline(now);
                        res
                    }
                    IoBlock::Gif => {
                        self.catch_up_bus_if_dma_runnable(now);
                        drain_gif_to_gs(self.gif, self.gs, now);
                        device_read_bytes::<N, _>(self.gif, block_off, now)
                    }
                    IoBlock::GifFifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        drain_gif_to_gs(self.gif, self.gs, now);
                        let mut qw = [0u128; 1];
                        if self.gif.dir_gs_to_ee {
                            let _ = self.gif.transfer_qwords(Direction::FromPeer, &mut qw, now);
                        }
                        let full = qw[0].to_le_bytes();
                        let mut out = [0u8; N];
                        out.copy_from_slice(&full[..N]);
                        (out, CORE_ACCESS_COST)
                    }
                    IoBlock::Ipu => {
                        self.catch_up_bus_if_dma_runnable(now);
                        let res = device_read_bytes::<N, _>(self.ipu, block_off, now);
                        self.forward_ee_irqs(now);
                        res
                    }
                    IoBlock::IpuFifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        let mut dev = self.ipu.fifo_device();
                        let res = device_read_bytes::<N, _>(&mut dev, block_off, now);
                        self.forward_ee_irqs(now);
                        res
                    }
                }
            }
            Region::Vu0Code => {
                self.catch_up_bus_if_dma_runnable(now);
                sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
                self.catch_up_vu0_on_access(now);
                let mut dev = self.vus.vu0.code_bus();
                device_read_bytes::<N, _>(&mut dev, offset, now)
            }
            Region::Vu0Data => {
                self.catch_up_bus_if_dma_runnable(now);
                sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
                self.catch_up_vu0_on_access(now);
                let mut dev = self.vus.vu0.data_bus();
                device_read_bytes::<N, _>(&mut dev, offset, now)
            }
            Region::Vu1Code => {
                self.catch_up_bus_if_dma_runnable(now);
                sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                catch_up_vif_to(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, now);
                self.catch_up_vu1_on_access(now);
                let mut dev = self.vus.vu1.code_bus();
                device_read_bytes::<N, _>(&mut dev, offset, now)
            }
            Region::Vu1Data => {
                self.catch_up_bus_if_dma_runnable(now);
                sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                catch_up_vif_to(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, now);
                self.catch_up_vu1_on_access(now);
                let mut dev = self.vus.vu1.data_bus();
                device_read_bytes::<N, _>(&mut dev, offset, now)
            }
            Region::GsPrivileged => {
                self.signals_dirty = true;
                drain_gif_to_gs(self.gif, self.gs, now);
                let res = device_read_bytes::<N, _>(self.gs, offset, now);
                self.forward_ee_irqs(now);
                self.forward_iop_irqs();
                res
            }
            Region::IopRam => {
                self.catch_up_iop_on_access(now);
                let mut periph = MachineIopPeripherals {
                    rom: &self.bus.rom,
                    sif: self.sif,
                    cdvd: self.cdvd,
                    disc: self.disc,
                    spu2: self.spu2,
                    sio2: self.sio2,
                    on_read: None,
                };
                let mut dev = self.iop.ram_device_with(&mut periph);
                device_read_bytes::<N, _>(&mut dev, offset, now)
            }
        }
    }

    fn write_phys<const N: usize>(&mut self, phys: u32, bytes: [u8; N], now: Cycle) -> Cost {
        let Some((region, offset)) = map::decode(phys) else {
            return CORE_ACCESS_COST;
        };
        if !matches!(region, Region::Rom) {
            self.signals_dirty = true;
        }
        if self.is_away(region, offset) {
            self.write_away::<N>(phys, bytes, now);
            return CORE_ACCESS_COST;
        }
        match region {
            Region::Ram => {
                if let Some(peers) = self.peers.as_deref_mut() {
                    self.bus.write_ram_with_peers::<N>(offset, bytes, now, peers)
                } else {
                    let mut internal = MachineDmaPeers {
                        vus: self.vus,
                        vifs: self.vifs,
                        gif: self.gif,
                        gs: self.gs,
                        ipu: self.ipu,
                        sif: self.sif,
                        vu0_jit: self.vu0_jit.as_deref_mut(),
                        vu1_jit: self.vu1_jit.as_deref_mut(),
                        link: self.link.as_deref_mut(),
                    };
                    self.bus.write_ram_with_peers::<N>(offset, bytes, now, &mut internal)
                }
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
                        let cost = if let Some(peers) = self.peers.as_deref_mut() {
                            self.bus
                                .write_local_io(block, block_off, N as u8, val, now, peers)
                                .unwrap_or(CORE_ACCESS_COST)
                        } else {
                            let mut internal = MachineDmaPeers {
                                vus: self.vus,
                                vifs: self.vifs,
                                gif: self.gif,
                                gs: self.gs,
                                ipu: self.ipu,
                                sif: self.sif,
                                vu0_jit: self.vu0_jit.as_deref_mut(),
                                vu1_jit: self.vu1_jit.as_deref_mut(),
                                link: self.link.as_deref_mut(),
                            };
                            self.bus
                                .write_local_io(block, block_off, N as u8, val, now, &mut internal)
                                .unwrap_or(CORE_ACCESS_COST)
                        };
                        // A write to timers, DMAC, or D_ENABLEW can bring the
                        // bus's next event earlier than the current deadline.
                        self.deadline.earlier(self.bus.next_event());
                        if matches!(block, IoBlock::DmacChannels | IoBlock::Dmac) {
                            self.pump_graphics_pipeline(now);
                            if self.vif0_has_pending_work()
                                && let Some(jit) = self.vu0_jit.as_deref_mut()
                            {
                                jit.clear_direct_ready();
                            }
                            if self.iop_active
                                && (self.iop.channels[IopChannel::Sif1 as usize].chcr & 0x0100_0000)
                                    != 0
                                && self.sif.iop_dreq_ready(ps2_sif::Port::Sif1)
                            {
                                self.deadline.earlier(self.iop.at.saturating_add(8));
                            }
                        }
                        cost
                    }
                    IoBlock::Sif => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_iop_on_access(now);
                        let mut dev = self.sif.ee_device();
                        device_write_bytes::<N, _>(&mut dev, block_off, bytes, now)
                    }
                    IoBlock::Vif0 => {
                        if let Some(jit) = self.vu0_jit.as_deref_mut() {
                            jit.clear_direct_ready();
                        }
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu0_on_access(now);
                        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                        let cost =
                            device_write_bytes::<N, _>(&mut self.vifs.vif0, block_off, bytes, now);
                        self.pump_graphics_pipeline(now);
                        cost
                    }
                    IoBlock::Vif1 => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu1_on_access(now);
                        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                        let cost =
                            device_write_bytes::<N, _>(&mut self.vifs.vif1, block_off, bytes, now);
                        self.pump_graphics_pipeline(now);
                        cost
                    }
                    IoBlock::Vif0Fifo => {
                        if let Some(jit) = self.vu0_jit.as_deref_mut() {
                            jit.clear_direct_ready();
                        }
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu0_on_access(now);
                        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                        let mut dev = self.vifs.vif0.fifo_device();
                        let cost = device_write_bytes::<N, _>(&mut dev, block_off, bytes, now);
                        self.pump_graphics_pipeline(now);
                        cost
                    }
                    IoBlock::Vif1Fifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        self.catch_up_vu1_on_access(now);
                        sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                        let mut dev = self.vifs.vif1.fifo_device();
                        let cost = device_write_bytes::<N, _>(&mut dev, block_off, bytes, now);
                        self.pump_graphics_pipeline(now);
                        cost
                    }
                    IoBlock::Gif => {
                        self.catch_up_bus_if_dma_runnable(now);
                        let cost = device_write_bytes::<N, _>(self.gif, block_off, bytes, now);
                        self.pump_graphics_pipeline(now);
                        cost
                    }
                    IoBlock::GifFifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        let mut full = [0u8; 16];
                        full[..N].copy_from_slice(&bytes);
                        self.gif.catch_up(now);
                        let _ = self.gif.push_path3_fifo(u128::from_le_bytes(full));
                        self.pump_graphics_pipeline(now);
                        CORE_ACCESS_COST
                    }
                    IoBlock::Ipu => {
                        self.catch_up_bus_if_dma_runnable(now);
                        let cost = device_write_bytes::<N, _>(self.ipu, block_off, bytes, now);
                        self.forward_ee_irqs(now);
                        self.deadline.earlier(self.ipu.next_event());
                        cost
                    }
                    IoBlock::IpuFifo => {
                        self.catch_up_bus_if_dma_runnable(now);
                        let mut dev = self.ipu.fifo_device();
                        let cost = device_write_bytes::<N, _>(&mut dev, block_off, bytes, now);
                        self.forward_ee_irqs(now);
                        self.deadline.earlier(self.ipu.next_event());
                        cost
                    }
                }
            }
            Region::Vu0Code => {
                if let Some(jit) = self.vu0_jit.as_deref_mut() {
                    jit.clear_direct_ready();
                }
                self.catch_up_bus_if_dma_runnable(now);
                sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
                self.catch_up_vu0_on_access(now);
                let mut dev = self.vus.vu0.code_bus();
                device_write_bytes::<N, _>(&mut dev, offset, bytes, now)
            }
            Region::Vu0Data => {
                self.catch_up_bus_if_dma_runnable(now);
                sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                catch_up_vif_to(&mut self.vifs.vif0, &mut self.vus.vu0, self.gif, self.gs, now);
                self.catch_up_vu0_on_access(now);
                let mut dev = self.vus.vu0.data_bus();
                device_write_bytes::<N, _>(&mut dev, offset, bytes, now)
            }
            Region::Vu1Code => {
                self.catch_up_bus_if_dma_runnable(now);
                sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                catch_up_vif_to(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, now);
                self.catch_up_vu1_on_access(now);
                let mut dev = self.vus.vu1.code_bus();
                device_write_bytes::<N, _>(&mut dev, offset, bytes, now)
            }
            Region::Vu1Data => {
                self.catch_up_bus_if_dma_runnable(now);
                sync_vif_and_vu_signals(self.vus, self.vifs, self.gif);
                catch_up_vif_to(&mut self.vifs.vif1, &mut self.vus.vu1, self.gif, self.gs, now);
                self.catch_up_vu1_on_access(now);
                let mut dev = self.vus.vu1.data_bus();
                device_write_bytes::<N, _>(&mut dev, offset, bytes, now)
            }
            Region::GsPrivileged => {
                self.signals_dirty = true;
                drain_gif_to_gs(self.gif, self.gs, now);
                let cost = device_write_bytes::<N, _>(self.gs, offset, bytes, now);
                let gs_to_ee = (self.gs.privileged_reg(ps2_gs::Privileged::Busdir) & 1) != 0;
                if let Some(link) = self.link.as_deref_mut() {
                    link.write::<N>(phys, bytes, now);
                    link.deliver(self.gs);
                    self.deadline.earlier(link.next);
                } else {
                    self.gif.set_direction_gs_to_ee(gs_to_ee);
                }
                self.forward_ee_irqs(now);
                self.forward_iop_irqs();
                self.deadline.earlier(self.gs.next_event());
                cost
            }
            Region::IopRam => {
                self.catch_up_iop_on_access(now);
                let mut periph = MachineIopPeripherals {
                    rom: &self.bus.rom,
                    sif: self.sif,
                    cdvd: self.cdvd,
                    disc: self.disc,
                    spu2: self.spu2,
                    sio2: self.sio2,
                    on_read: None,
                };
                let mut dev = self.iop.ram_device_with(&mut periph);
                device_write_bytes::<N, _>(&mut dev, offset, bytes, now)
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
        if self.bus.any_dma_runnable() {
            self.signals_dirty = true;
        }
        if let Some(peers) = self.peers.as_deref_mut() {
            self.bus.scratchpad_with_peers(now, peers)
        } else {
            let mut internal = MachineDmaPeers {
                vus: self.vus,
                vifs: self.vifs,
                gif: self.gif,
                gs: self.gs,
                ipu: self.ipu,
                sif: self.sif,
                vu0_jit: self.vu0_jit.as_deref_mut(),
                vu1_jit: self.vu1_jit.as_deref_mut(),
                link: self.link.as_deref_mut(),
            };
            self.bus.scratchpad_with_peers(now, &mut internal)
        }
    }

    #[inline]
    fn scratchpad_dma_can_wait(&self, offset: u32, now: Cycle) -> bool {
        self.bus.scratchpad_dma_can_wait(offset, now)
    }

    #[inline]
    fn scratchpad_as_is(&mut self) -> &mut [u8] {
        &mut self.bus.scratchpad
    }

    #[inline(always)]
    fn exec_cop2(&mut self, word: u32, rt_value: [u32; 4], now: Cycle) -> Cop2Outcome {
        if self.vif0_has_pending_work() {
            self.catch_up_vif0_before_vu0(now);
        }
        let rs = (word >> 21) & 0x1F;
        let is_ctrl = matches!(rs, 0x02 | 0x06); // CFC2 / CTC2
        if !self.vus.vu0.running && !self.vus.vu0.fdiv.busy && !self.vus.vu0.efu.busy {
            if now > self.vus.vu0.at {
                if self.vus.vu0.fmac.is_active() {
                    let steps = (now - self.vus.vu0.at).min(4);
                    self.vus.vu0.fmac.advance_by(
                        steps,
                        &mut self.vus.vu0.mac_flags,
                        &mut self.vus.vu0.clip_flags,
                        &mut self.vus.vu0.status_flags,
                    );
                }
                self.vus.vu0.at = now;
            }
        } else {
            self.catch_up_vu0_on_access(now);
        }
        if is_ctrl {
            if self.vus.vu1.running {
                self.catch_up_vu1_on_access(now);
                self.signals_dirty = true;
            }
            self.vus.vu0.vu1_running = self.vus.vu1.running;
            if rs == 0x02
                && (word >> 11) & 0x1F == 29
                && let Some(link) = self.link.as_deref_mut()
            {
                self.vus.vu0.vu1_running = link.vu_running(now, self.gs);
                self.deadline.earlier(link.next);
            }
        }
        let outcome = self.vus.vu0.exec_cop2(word, rt_value, now);
        if rs == 0x06 {
            let rd = (word >> 11) & 0x1F;
            if rd == 28 {
                let fbrst = self.vus.vu0.take_vu1_fbrst();
                if fbrst != 0
                    && let Some(link) = self.link.as_deref_mut()
                {
                    link.fbrst(fbrst, now);
                    self.deadline.earlier(link.next);
                } else if fbrst != 0 {
                    self.vus.vu1.apply_fbrst(fbrst);
                    if !self.vus.vu1.running {
                        *self.vu1_micro_active = false;
                    }
                }
            } else if rd == 31
                && let Some(byte_addr) = self.vus.vu0.take_vu1_start()
            {
                if let Some(link) = self.link.as_deref_mut() {
                    link.start_vu(byte_addr, now);
                    self.deadline.earlier(link.next);
                    return outcome;
                }
                self.catch_up_vu1_on_access(now);
                self.vus.vu1.start_micro(byte_addr);
                *self.vu1_micro_active = true;
                self.deadline.earlier(
                    self.vus.vu1.at.saturating_add(effective_vu1_slice(self.slice_cycles)),
                );
            }
        }
        if self.vus.vu0.running {
            self.signals_dirty = true;
            *self.vu0_micro_active = true;
            self.deadline.earlier(self.vus.vu0.at.saturating_add(self.slice_cycles));
        }
        outcome
    }

    #[inline]
    fn vu0_start_fdiv(&mut self, start_at: Cycle, latency: u8, q: u32) {
        if let Some(jit) = self.vu0_jit.as_deref_mut() {
            jit.clear_direct_ready();
        }
        let vu0 = &mut self.vus.vu0;
        if start_at > vu0.at {
            if vu0.fmac.is_active() {
                vu0.fmac.advance_by(
                    (start_at - vu0.at).min(4),
                    &mut vu0.mac_flags,
                    &mut vu0.clip_flags,
                    &mut vu0.status_flags,
                );
            }
            vu0.at = start_at;
        }
        vu0.fdiv.start(latency, q, false, false);
    }

    #[inline]
    fn vu0_start_and_exec_cop2(
        &mut self,
        call_addr: u16,
        call_at: Cycle,
        word: u32,
        rt_value: [u32; 4],
        now: Cycle,
        limit: Cycle,
    ) -> (Cop2Outcome, Cycle) {
        let vif0_pending = self.vif0_has_pending_work();
        if vif0_pending {
            self.catch_up_vif0_before_vu0(call_at);
        }
        if self.vus.vu0.running {
            self.catch_up_vu0_on_access(call_at);
        }
        let vu0 = &mut self.vus.vu0;
        if call_at > vu0.at {
            if vu0.fmac.is_active() {
                vu0.fmac.advance_by(
                    (call_at - vu0.at).min(4),
                    &mut vu0.mac_flags,
                    &mut vu0.clip_flags,
                    &mut vu0.status_flags,
                );
            }
            vu0.at = call_at;
        }
        vu0.start_micro(call_addr);
        *self.vu0_micro_active = true;
        self.deadline.earlier(call_at.saturating_add(self.slice_cycles));
        let res = self.exec_cop2_with_limit_inner(word, rt_value, now, limit, !vif0_pending, true);
        if self.vus.vu0.running {
            self.signals_dirty = true;
            self.deadline.earlier(self.vus.vu0.at.saturating_add(self.slice_cycles));
        }
        res
    }

    fn exec_cop2_with_limit(
        &mut self,
        word: u32,
        rt_value: [u32; 4],
        now: Cycle,
        limit: Cycle,
    ) -> (Cop2Outcome, Cycle) {
        self.exec_cop2_with_limit_inner(word, rt_value, now, limit, false, false)
    }

    #[cold]
    fn cop2_stall_advance(&mut self, now: Cycle, limit: Cycle) -> Cycle {
        if limit <= now {
            return now;
        }
        if !self.vus.vu0.running && !self.vus.vu0.fdiv.busy {
            return now;
        }
        if self.vus.vu0.at < now {
            self.catch_up_vu0_on_access(now);
        }
        if !self.vus.vu0.running && !self.vus.vu0.fdiv.busy {
            return self.vus.vu0.at.max(now);
        }
        if let Some(jit) = self.vu0_jit.as_deref_mut() {
            jit.catch_up_until_cop2_ready(&mut self.vus.vu0, limit);
        } else {
            while self.vus.vu0.at < limit && (self.vus.vu0.running || self.vus.vu0.fdiv.busy) {
                self.vus.vu0.step_one_cycle();
            }
        }
        if !self.vus.vu0.running {
            *self.vu0_micro_active = false;
        }
        self.vus.vu0.at.max(now)
    }

    #[inline]
    fn fast_read32_io(&mut self, phys: u32, now: Cycle) -> Option<(u32, Cycle)> {
        match phys {
            0x1000_0000 => self.bus.fast_read_timer_count(0, now),
            0x1000_0800 => self.bus.fast_read_timer_count(1, now),
            0x1000_1000 => self.bus.fast_read_timer_count(2, now),
            0x1000_1800 => self.bus.fast_read_timer_count(3, now),
            _ => None,
        }
    }

    #[inline]
    fn fast_vu0_ptrs_mut(&mut self) -> Option<ps2_types::bus::Vu0FastPtrs<'_>> {
        if !self.vus.vu0.running
            && !self.vus.vu0.fdiv.busy
            && !self.vus.vu0.efu.busy
            && !self.vif0_has_pending_work()
        {
            let vu0 = &mut self.vus.vu0;
            Some((
                &mut vu0.vf,
                &mut vu0.acc,
                &mut vu0.q,
                &mut vu0.i,
                &mut vu0.mac_flags,
                &mut vu0.status_flags,
            ))
        } else {
            None
        }
    }

    #[inline]
    fn vu0_regs_mut(&mut self) -> Option<ps2_types::bus::Vu0Regs<'_>> {
        let vu0 = &mut self.vus.vu0;
        Some(ps2_types::bus::Vu0Regs {
            vf: &mut vu0.vf,
            vi: &mut vu0.vi,
            acc: &mut vu0.acc,
            q: &mut vu0.q,
            i: &mut vu0.i,
            mac: &mut vu0.mac_flags,
            status: &mut vu0.status_flags,
            clip: &mut vu0.clip_flags,
        })
    }

    #[inline]
    fn vu0_busy(&self) -> u8 {
        use ps2_types::bus::{VU0_DIVIDES, VU0_FLAGS_DUE, VU0_RUNS};
        let vu0 = &self.vus.vu0;
        if vu0.running || vu0.efu.busy || self.vif0_has_pending_work() {
            return VU0_RUNS;
        }
        (u8::from(vu0.fdiv.busy) * VU0_DIVIDES) | (u8::from(vu0.fmac.is_active()) * VU0_FLAGS_DUE)
    }

    #[inline]
    fn vu0_call(&mut self, addr: u16, now: Cycle) -> bool {
        if self.vif0_has_pending_work() {
            self.catch_up_vif0_before_vu0(now);
        }
        if self.vus.vu0.running || self.vus.vu0.efu.busy || self.vus.vu0.fdiv.busy {
            return false;
        }
        let vu0 = &mut self.vus.vu0;
        if now > vu0.at {
            vu0.fmac.advance_by(
                (now - vu0.at).min(4),
                &mut vu0.mac_flags,
                &mut vu0.clip_flags,
                &mut vu0.status_flags,
            );
            vu0.at = now;
        }
        vu0.start_micro(addr);
        if let Some(jit) = self.vu0_jit.as_deref_mut() {
            jit.clear_direct_ready();
        }
        self.signals_dirty = true;
        *self.vu0_micro_active = true;
        self.deadline.earlier(vu0.at.saturating_add(self.slice_cycles));
        true
    }

    #[inline]
    fn vu0_has_ended(&mut self, now: Cycle) -> bool {
        #[cfg(test)]
        if tests::VU0_AT_ONCE.get() {
            return false;
        }
        if self.vif0_has_pending_work() {
            return false;
        }
        self.catch_up_vu0_on_access(now);
        let vu0 = &mut self.vus.vu0;
        if vu0.running {
            return false;
        }
        vu0.interlock_released = false;
        true
    }

    #[inline]
    fn fastmem_arena_base(&mut self) -> Option<*mut u8> {
        self.bus.ensure_fastmem()
    }

    #[inline]
    fn fastmem_page_size(&self) -> usize {
        self.bus.fastmem_page_size()
    }

    #[inline]
    fn fastmem_protect_ram_page(&self, phys_page_4k: usize, read_only: bool) {
        self.bus.fastmem_protect_ram_page(phys_page_4k, read_only);
    }

    #[inline]
    fn fastmem_set_window_prot(&self, guest_offset: u32, len: usize, prot: u8) {
        self.bus.fastmem_set_window_prot(guest_offset, len, prot);
    }

    #[inline]
    fn vu0_slice(&self) -> Cycle {
        #[cfg(test)]
        if tests::VU0_AT_ONCE.get() {
            return 0;
        }
        self.slice_cycles
    }

    #[inline]
    fn vu0_direct_bridge(&mut self) -> Option<ps2_types::bus::Vu0DirectBridge> {
        #[cfg(test)]
        if tests::VU0_AT_ONCE.get() {
            return None;
        }
        let clean = !self.vif0_has_pending_work();
        let deadline_ptr: *mut u64 = self.deadline.at_mut();
        let slice_cycles = self.slice_cycles;
        self.vu0_jit.as_deref_mut()?.prepare_direct_bridge(
            &mut self.vus.vu0,
            deadline_ptr,
            slice_cycles,
            clean,
        )
    }

    #[inline]
    fn vu0_flush_direct_deferred(&mut self) {
        if let Some(jit) = self.vu0_jit.as_deref_mut() {
            jit.flush_direct_deferred(&mut self.vus.vu0);
        }
    }

    fn lqc2(&mut self, ft: u8, value: [u32; 4], now: Cycle) {
        if self.vif0_has_pending_work() {
            self.catch_up_vif0_before_vu0(now);
        }
        if self.vus.vu0.running || self.vus.vu0.fdiv.busy || self.vus.vu0.efu.busy {
            self.catch_up_vu0_on_access(now);
        }
        self.vus.vu0.lqc2(ft, value, now);
    }

    fn sqc2(&mut self, ft: u8, now: Cycle) -> [u32; 4] {
        if self.vif0_has_pending_work() {
            self.catch_up_vif0_before_vu0(now);
        }
        if self.vus.vu0.running || self.vus.vu0.fdiv.busy || self.vus.vu0.efu.busy {
            self.catch_up_vu0_on_access(now);
        }
        self.vus.vu0.sqc2(ft, now)
    }

    #[inline]
    fn fast_ram(&self) -> Option<&[u8]> {
        Some(self.bus.ram.as_slice())
    }

    #[inline]
    fn fast_ram_mut(&mut self) -> Option<&mut [u8]> {
        Some(self.bus.ram.as_mut_slice())
    }

    #[inline]
    fn fast_scratchpad_mut(&mut self) -> Option<&mut [u8]> {
        (!self.bus.any_spr_dma_runnable()).then_some(self.bus.scratchpad.as_mut_slice())
    }

    #[inline(always)]
    fn has_dirty_ram_pages(&self) -> bool {
        self.bus.dma_dirty_pages.has_any()
    }

    #[inline(always)]
    fn dirty_ram_summary(&self) -> [u64; 2] {
        self.bus.dma_dirty_pages.summary()
    }

    #[inline]
    fn clear_dirty_ram_pages(&mut self) {
        self.bus.dma_dirty_pages.clear();
    }

    #[inline]
    fn take_dirty_ram_pages(&mut self, out: &mut [u64; 128]) -> bool {
        self.bus.dma_dirty_pages.take_into(out)
    }

    #[inline(always)]
    fn jit_signal_state(&self) -> (u8, Cycle) {
        let bits = u8::from(self.bus.int0_asserted())
            | (u8::from(self.bus.int1_asserted()) << 1)
            | (u8::from(self.bus.cpcond0()) << 2);
        (bits, self.deadline.at())
    }
}

impl Machine {
    /// Creates a powered-on console with every memory buffer allocated once at
    /// power-on so nothing allocates while running.
    #[must_use]
    pub fn new(power_on: PowerOn, pal: bool) -> Self {
        let mut vus = ps2_vu::Vus::new();
        vus.vu0.slice_cycles = DEFAULT_PROCESSOR_SLICE;
        vus.vu1.slice_cycles = DEFAULT_PROCESSOR_SLICE;

        let mut gs = ps2_gs::Gs::new();
        gs.set_standard(if pal { ps2_gs::VideoStandard::Pal } else { ps2_gs::VideoStandard::Ntsc });

        let mut iop = ps2_iop::Iop::new();
        iop.pal = pal;
        iop.ram.fill(power_on.ram_fill);

        let mut bus = ps2_bus::Bus::new(power_on.ram_fill, pal);
        bus.set_rom_shared(ps2_bios::build_rom());

        let mut m = Self {
            now: 0,
            slice_cycles: DEFAULT_PROCESSOR_SLICE,
            iop_active: true,
            vu0_micro_active: false,
            vu1_micro_active: false,
            deadline: Deadline::default(),
            frame_clock: FrameClock::new(VideoStandard::from_pal(pal)),
            headless: false,
            cpu_mode: CpuMode::default(),
            ee_jit: EeJitSlot::default(),
            vu_jits: VuJitSlot::default(),
            iop_jit: IopJitSlot::default(),
            iop_next_cache: CachedIopNext::default(),
            spu2_next_cache: CachedSpu2Next::default(),
            gfx: gfx::Link::new(),
            ee: ps2_ee::Ee::new(),
            bus,
            vus,
            vifs: ps2_vif::Vifs::new(),
            gif: ps2_gif::Gif::new(),
            gs,
            ipu: ps2_ipu::Ipu::default(),
            sif: ps2_sif::Sif::default(),
            iop,
            spu2: ps2_spu2::Spu2::new(),
            cdvd: ps2_cdvd::Cdvd::default(),
            sio2: ps2_sio2::Sio2::default(),
            disc: None,
        };
        m.refresh_deadline();
        m
    }

    /// Attaches an optical disc image to the CDVD drive (kept outside savestates).
    pub fn attach_disc(&mut self, disc: forge_disc::Disc) {
        let source = DiscSource::Forge(Arc::new(Mutex::new(CachedDisc::new(disc))));
        apply_disc_source_metadata(&mut self.cdvd, &source);
        self.disc = Some(source);
    }

    /// Attaches an in-memory read-only 2048-byte-sector ISO 9660 / UDF image
    /// to the CDVD drive (kept outside savestates).
    pub fn attach_iso_bytes(&mut self, iso_bytes: impl Into<Arc<[u8]>>) {
        let source = DiscSource::Memory(iso_bytes.into());
        apply_disc_source_metadata(&mut self.cdvd, &source);
        self.disc = Some(source);
    }

    /// Ejects and detaches any attached optical disc from the CDVD drive.
    pub fn detach_disc(&mut self) {
        self.disc = None;
        self.cdvd.eject(self.now);
    }

    /// Creates a powered-on console from [`Settings`].
    #[must_use]
    pub fn with_settings(settings: Settings) -> Self {
        Self::new(settings.power_on, settings.video.is_pal())
    }

    /// Resets every hardware part back to power-on state while reusing
    /// allocated memory buffers (no heap allocation).
    pub fn reset(&mut self, power_on: PowerOn) {
        self.gfx_home();
        self.now = 0;
        self.slice_cycles = DEFAULT_PROCESSOR_SLICE;
        self.iop_active = true;
        self.vu0_micro_active = false;
        self.vu1_micro_active = false;
        self.iop_next_cache = CachedIopNext::default();
        self.spu2_next_cache = CachedSpu2Next::default();
        self.ee.reset();
        self.bus.reset(power_on.ram_fill);
        self.bus.dma_dirty_pages.clear();
        self.ee_jit.invalidate_all();
        self.vu_jits.invalidate_all();
        self.iop_jit.invalidate_all();
        self.gfx.forget();
        reset_vu_in_place(&mut self.vus.vu0, ps2_vu::Unit::Vu0, self.slice_cycles);
        reset_vu_in_place(&mut self.vus.vu1, ps2_vu::Unit::Vu1, self.slice_cycles);
        self.vifs = ps2_vif::Vifs::new();
        self.gif = ps2_gif::Gif::new();

        let gs_std =
            if self.bus.pal { ps2_gs::VideoStandard::Pal } else { ps2_gs::VideoStandard::Ntsc };
        self.gs.reset(gs_std);

        self.ipu = ps2_ipu::Ipu::default();
        self.sif = ps2_sif::Sif::default();
        self.iop.reset(false);
        self.iop.pal = self.bus.pal;
        self.iop.ram.fill(power_on.ram_fill);

        let mut spu_ram = std::mem::take(&mut self.spu2.ram);
        spu_ram.fill(0);
        if spu_ram.len() != ps2_spu2::RAM_LEN {
            spu_ram.resize(ps2_spu2::RAM_LEN, 0);
        }
        self.spu2 = ps2_spu2::Spu2 { ram: spu_ram, ..ps2_spu2::Spu2::default() };

        self.cdvd = ps2_cdvd::Cdvd::default();
        if let Some(source) = &self.disc {
            apply_disc_source_metadata(&mut self.cdvd, source);
        }
        // Preserve external memory card flash buffers and physical device attachment
        // across reset (Commandment 6), while resetting protocol state to power-on.
        let memcard_data = std::mem::take(&mut self.sio2.memcard_data);
        let memcard_write_gen = self.sio2.memcard_write_gen;
        let mut pads = std::mem::take(&mut self.sio2.pads);
        for pad in &mut pads {
            pad.reset_power_on();
        }
        let mut memcards = std::mem::take(&mut self.sio2.memcards);
        for mc in &mut memcards {
            mc.reset_power_on();
        }
        self.sio2 = ps2_sio2::Sio2 {
            memcard_data,
            memcard_write_gen,
            pads,
            memcards,
            ..ps2_sio2::Sio2::default()
        };

        self.frame_clock = FrameClock::new(self.video_standard());
        self.refresh_deadline();
    }

    /// Stops internal host worker threads and releases any attached hardware GS
    /// backend (used on power-off so a replacement console never overlaps the
    /// previous Vulkan device or worker threads).
    pub fn release_host_resources(&mut self) {
        self.gfx_home();
        self.gfx.shutdown();
        let _ = self.gs.take_backend();
    }

    /// Sideloads an ELF32 little-endian MIPS executable straight into EE main
    /// RAM and scratchpad (no BIOS required) using default power-on RAM fill
    /// (`0`) and [`DEFAULT_SIDELOAD_SP`].
    ///
    /// Validation completes before resetting or writing memory, so a refused
    /// ELF leaves the console unchanged.
    ///
    /// # Errors
    /// Returns [`ElfError`] if the image is not a valid ELF32 little-endian
    /// MIPS executable targeting EE main RAM and scratchpad.
    pub fn load_elf(&mut self, bytes: &[u8]) -> Result<LoadedElf, ElfError> {
        self.load_elf_with_options(bytes, PowerOn::default(), DEFAULT_SIDELOAD_SP)
    }

    /// Sideloads an ELF32 little-endian MIPS executable straight into EE main
    /// RAM and scratchpad (no BIOS required) with explicit [`PowerOn`] fill
    /// and initial `$sp`.
    ///
    /// Configures the Emotion Engine with `pc = e_entry`, `next_pc = e_entry + 4`,
    /// `$sp = initial_sp`, COP0 `Status` in kernel mode with coprocessors 0..2
    /// and `EI`/`DI` enabled, and disjoint TLB entries covering the virtual
    /// windows documented in ps2tek ("Memory Map").
    ///
    /// # Errors
    /// Returns [`ElfError`] if the image is not a valid ELF32 little-endian
    /// MIPS executable targeting EE main RAM and scratchpad.
    pub fn load_elf_with_options(
        &mut self,
        bytes: &[u8],
        power_on: PowerOn,
        initial_sp: u32,
    ) -> Result<LoadedElf, ElfError> {
        let _ = elf::parse(bytes)?;
        self.reset(power_on);
        let loaded = elf::load_into_memory(bytes, &mut self.bus.ram, &mut self.bus.scratchpad)?;
        self.ee_jit.invalidate_all();
        self.bus.dma_dirty_pages.clear();
        self.ee.pc = loaded.entry;
        self.ee.next_pc = loaded.entry.wrapping_add(4);
        self.ee.in_delay_slot = false;
        self.ee.gpr[29].set_lo_u64(u64::from(initial_sp));
        // Sideload harness setup (no BIOS): kernel mode (KSU=0, ERL=0, EXL=0),
        // normal vectors (BEV=0), coprocessors 0..2 usable, EI/DI allowed,
        // interrupts masked until the program enables them.
        self.ee.cop0.status = status::CU0 | status::CU1 | status::CU2 | status::EDI;
        install_sideload_tlb(&mut self.ee.cop0);
        self.ee.invalidate_tlb_cache();
        self.refresh_deadline();
        Ok(loaded)
    }

    /// Boots our built-in `ps2-bios` on both EE and IOP until its launcher wait
    /// loop, then loads an ELF32 little-endian MIPS executable into EE main RAM
    /// and scratchpad with EE kernel vectors, syscall table, TLB, and IOP
    /// services live.
    ///
    /// Validation completes before resetting or mutating console state, so a
    /// refused ELF leaves the console untouched. Returns `(loaded, exit_pc)`
    /// where `exit_pc` is the BIOS launcher wait loop address (also installed
    /// in `$ra` so returning from `e_entry` exits cleanly).
    ///
    /// # Errors
    /// Returns [`ElfError`] if the image is not a valid ELF32 little-endian
    /// MIPS executable targeting EE main RAM and scratchpad.
    ///
    /// # Panics
    /// Panics if the built-in `ps2-bios` fails to reach its launcher wait loop
    /// within its deterministic 15,000,000-cycle boot budget.
    pub fn load_elf_with_bios(
        &mut self,
        bytes: &[u8],
        power_on: PowerOn,
        initial_sp: u32,
    ) -> Result<(LoadedElf, u32), ElfError> {
        const BIOS_BOOT_BUDGET_CYCLES: Cycle = 15_000_000;
        const BIOS_BOOT_MAX_FRAMES: usize = 10;

        let _ = elf::parse(bytes)?;
        self.reset(power_on);
        let bios = ps2_bios::build();
        let boot_ready_pc = bios.ee_kernel.boot_ready_addr;
        let exit_pc = bios.ee_kernel.launcher_wait_addr;
        self.install_bios_rom(Arc::clone(&bios.rom));
        self.iop_active = true;
        self.refresh_deadline();

        let boot =
            self.run_until_pc(boot_ready_pc, BIOS_BOOT_MAX_FRAMES, Some(BIOS_BOOT_BUDGET_CYCLES));
        assert_eq!(
            boot.stop,
            StopReason::ReachedPc,
            "built-in ps2-bios failed to reach boot_ready_addr 0x{boot_ready_pc:08x} \
             (stopped at 0x{:08x}, iop_pc=0x{:08x}, smflg=0x{:08x})",
            boot.pc,
            self.iop.cpu.pc,
            self.sif.smflg,
        );

        let loaded = elf::load_into_memory(bytes, &mut self.bus.ram, &mut self.bus.scratchpad)?;
        self.ee_jit.invalidate_all();
        self.bus.dma_dirty_pages.clear();
        self.ee.pc = loaded.entry;
        self.ee.next_pc = loaded.entry.wrapping_add(4);
        self.ee.in_delay_slot = false;
        self.ee.gpr[29].set_lo_u64(u64::from(initial_sp));
        self.ee.gpr[31].set_lo_u64(u64::from(exit_pc));
        // Enable COP0..2, EI/DI (EDI), master interrupt enable (EIE),
        // INT0 (INTC), INT1 (DMAC), and IE (0x7003_0C01), keeping
        // BEV = DEV = EXL = ERL = 0.
        self.ee.cop0.status = status::CU0
            | status::CU1
            | status::CU2
            | status::EDI
            | status::EIE
            | status::IM_INT0
            | status::IM_INT1
            | status::IE;
        self.refresh_deadline();
        Ok((loaded, exit_pc))
    }

    /// Boots built-in `ps2-bios` and loads/executes an IOP `.irx` module from
    /// an in-memory ISO 9660 image (`cdrom0:\TEST.IRX;1`) via `LOADFILE`
    /// (`80000006h`, `fno = 00h`), returning the EE `exit_pc` reached via
    /// `SYSCALL 04h` once `_start` finishes.
    ///
    /// Validation completes before mutating console state, so an invalid IRX
    /// leaves the console untouched.
    ///
    /// # Errors
    /// Returns an error string (prefixed with `"refused: "` for malformed ELF
    /// headers) if `irx_bytes` is not a valid ELF32 MIPS IRX.
    pub fn load_irx_with_bios(
        &mut self,
        irx_bytes: &[u8],
        power_on: PowerOn,
    ) -> Result<u32, String> {
        if irx_bytes.len() < elf::EHDR_SIZE
            || irx_bytes[0..4] != elf::ELF_MAGIC
            || irx_bytes[4] != elf::ELFCLASS32
            || irx_bytes[5] != elf::ELFDATA2LSB
        {
            return Err("refused: not a valid ELF32 little-endian IRX".into());
        }
        let iso = build_single_file_iso("TEST.IRX;1", irx_bytes);
        self.attach_iso_bytes(iso);
        let loader_elf = build_irx_loader_ee_elf();
        let (_loaded, exit_pc) = self
            .load_elf_with_bios(&loader_elf, power_on, DEFAULT_SIDELOAD_SP)
            .map_err(|e| format!("failed to load built-in IRX loader ELF: {e}"))?;
        // Pre-spin the virtual CDVD drive at sector 16 so synthetic `.irx`
        // test runs do not spend ~98M EE cycles waiting on spindle spin-up.
        self.cdvd.status |= ps2_cdvd::drive_status::SPINNING;
        self.cdvd.head_sector = 16;
        Ok(exit_pc)
    }

    /// Resets the machine and installs our built-in `ps2-bios` ROM for a pure
    /// cold boot starting at `BFC0_0000h` through EE/IOP kernel initialization
    /// and the standalone `rom0:OSDSYS` disc/ELF launcher.
    ///
    /// Returns `bios.ee_kernel.launcher_wait_addr` so callers can pass it to
    /// [`Self::run_until_pc`] to detect clean `SYSCALL 04h` exit or no-disc idle.
    pub fn boot_bios(&mut self, power_on: PowerOn) -> u32 {
        self.reset(power_on);
        let bios = ps2_bios::build();
        let exit_pc = bios.ee_kernel.launcher_wait_addr;
        self.install_bios_rom(Arc::clone(&bios.rom));
        self.iop_active = true;
        self.refresh_deadline();
        exit_pc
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

    /// Returns the active GS display circuit decoded from PCRTC privileged
    /// registers (`PMODE`, `DISPFB1/2`, `DISPLAY1/2`), falling back to
    /// `FRAME_1` and then the video standard's default `640x448`/`640x512`.
    #[must_use]
    pub fn display_circuit(&self) -> ps2_gs::DisplayCircuit {
        self.gs.display_circuit()
    }

    /// Reads an exact 1x RGBA8888 frame from GS VRAM using `circuit` into
    /// `out_rgba` with zero allocation while running.
    pub fn readout_picture(&self, circuit: ps2_gs::DisplayCircuit, out_rgba: &mut [u8]) -> usize {
        self.gs.readout_frame(circuit, out_rgba)
    }

    /// Latest rendered picture bytes (empty until a display circuit is configured
    /// by the front end; use [`Self::readout_picture`] for explicit 1x VRAM readout).
    #[must_use]
    pub fn picture(&self) -> &[u8] {
        &[]
    }

    /// Drains interleaved stereo 16-bit PCM samples generated by SPU2 into `out`
    /// and returns the number of `i16` values written.
    pub fn drain_sound(&mut self, out: &mut [i16]) -> usize {
        self.spu2.catch_up(self.now);
        self.spu2.drain_samples(out)
    }

    /// Latest audio samples (call [`Self::drain_sound`] to consume buffered SPU2 samples).
    #[must_use]
    pub fn sound(&self) -> &[i16] {
        &[]
    }

    /// Bytes written to EE `KPUTCHAR` (`0x1000_F180`) since reset or last clear.
    #[must_use]
    pub fn kputchar_output(&self) -> &[u8] {
        self.bus.kputchar_output()
    }

    /// Appends buffered EE `KPUTCHAR` bytes to `out`, resets the bus buffer,
    /// and returns the number of bytes drained.
    pub fn drain_kputchar_into(&mut self, out: &mut Vec<u8>) -> usize {
        self.bus.drain_kputchar_into(out)
    }

    /// Reads the current guest write cursor from `ring` in IOP RAM without
    /// mutating guest memory.
    #[must_use]
    pub fn iop_tty_pos(&self, ring: IopTtyRing) -> u32 {
        if self.iop.ram.len() < IOP_RAM_LEN {
            return 0;
        }
        self.iop.read_ram32(ring.write_pos_addr)
    }

    /// Copies newly written bytes since `*read_pos` from `ring` in IOP RAM into
    /// `out` without ever modifying guest IOP RAM, advancing `*read_pos` and
    /// returning the number of bytes appended.
    pub fn drain_iop_tty_into(
        &self,
        ring: IopTtyRing,
        read_pos: &mut u32,
        out: &mut Vec<u8>,
    ) -> usize {
        if ring.ring_size == 0
            || !ring.ring_size.is_power_of_two()
            || self.iop.ram.len() < IOP_RAM_LEN
        {
            return 0;
        }
        let new_pos = self.iop.read_ram32(ring.write_pos_addr);
        let written = new_pos.wrapping_sub(*read_pos);
        if written == 0 {
            return 0;
        }
        let count = written.min(ring.ring_size);
        let start = new_pos.wrapping_sub(count);
        let mask = ring.ring_size - 1;
        let mut appended = 0usize;
        for i in 0..count {
            let pos = start.wrapping_add(i);
            let addr = ring.ring_addr.wrapping_add(pos & mask) as usize;
            if let Some(&byte) = self.iop.ram.get(addr) {
                out.push(byte);
                appended += 1;
            }
        }
        *read_pos = new_pos;
        appended
    }

    /// Saves or loads the core's own section (`PS2 `).
    pub fn state_section(&mut self, io: &mut StateIo) {
        io.section(SECTION, VERSION, |io, version| {
            io.io(self);
            if version >= 2 {
                self.gfx.state(io);
            } else if io.loading() {
                // Nothing waited for the graphics thread in these.
                self.gfx.forget();
            }
            if io.loading() && io.failed().is_none() && self.slice_cycles == 0 {
                io.fail("PS2 slice_cycles must be non-zero");
            }
        });
    }

    /// Saves all 13 sections in [`SECTIONS`] order into `io`.
    pub fn save_all(&mut self, io: &mut StateIo) {
        self.gfx_home();
        if !io.loading() {
            self.frame_clock.catch_up(self.now);
            let _ = self.frame_clock.take_ee_lines();
            let _ = self.frame_clock.take_iop_irqs();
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
        self.spu2_next_cache = CachedSpu2Next::default();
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
        self.gfx_home();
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
        staged.iop_next_cache = CachedIopNext::default();
        staged.spu2_next_cache = CachedSpu2Next::default();
        staged.refresh_deadline();
        staged.ee_jit = std::mem::take(&mut self.ee_jit);
        staged.ee_jit.invalidate_all();
        staged.vu_jits = std::mem::take(&mut self.vu_jits);
        staged.vu_jits.invalidate_all();
        staged.iop_jit = std::mem::take(&mut self.iop_jit);
        staged.gfx.adopt_worker(&mut self.gfx);
        staged.iop_jit.invalidate_all();
        staged.iop.dirty_ram_pages = [0; 8];
        staged.bus.dma_dirty_pages.clear();
        // Preserve any attached hardware GS backend (e.g. Vulkan) across state
        // loads and upload the loaded VRAM + CLUT cache to the GPU.
        let gs_backend = self.gs.take_backend();
        staged.gs.set_backend(gs_backend);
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
        let clamped = slice_cycles.max(1);
        self.slice_cycles = clamped;
        self.vus.vu0.slice_cycles = clamped;
        self.vus.vu1.slice_cycles = clamped;
        self.refresh_deadline();
    }

    /// Non-mutating IOP DMA peer readiness check matching [`MachineIopPeripherals::dma_dreq`].
    #[inline]
    fn iop_channel_dreq(&self, channel: IopChannel) -> bool {
        match channel {
            IopChannel::Sif2 => self.sif.iop_dreq_ready(ps2_sif::Port::Sif2),
            IopChannel::Cdvd => self.cdvd.dma_dreq_ready(),
            IopChannel::Spu2Core0 => self.spu2.core_dma_dreq_ready(0),
            IopChannel::Spu2Core1 => self.spu2.core_dma_dreq_ready(1),
            IopChannel::Sif0 => self.sif.iop_dreq_ready(ps2_sif::Port::Sif0),
            IopChannel::Sif1 => self.sif.iop_dreq_ready(ps2_sif::Port::Sif1),
            IopChannel::Sio2In => self.sio2.dma_in_ready(),
            IopChannel::Sio2Out => self.sio2.dma_out_ready(),
            _ => false,
        }
    }

    /// Next slice or hardware deadline for the I/O processor, or [`NEVER`] when inactive.
    #[inline]
    #[must_use]
    pub fn iop_next_event(&self) -> Cycle {
        if self.iop_active {
            self.iop
                .at
                .saturating_add(effective_iop_slice(self.slice_cycles))
                .min(self.iop.next_event_with_dreq(|ch| self.iop_channel_dreq(ch)))
        } else {
            NEVER
        }
    }

    /// Next slice or pipeline deadline for VU0 in micro mode, or [`NEVER`] when idle.
    #[must_use]
    pub fn vu0_next_event(&self) -> Cycle {
        if !self.vu0_micro_active && self.vus.vu0.is_completely_idle() {
            return NEVER;
        }
        self.vus.vu0.at.saturating_add(self.slice_cycles)
    }

    /// Next slice or pipeline deadline for VU1 in micro mode, or [`NEVER`] when idle.
    #[must_use]
    pub fn vu1_next_event(&self) -> Cycle {
        if !self.vu1_micro_active && self.vus.vu1.is_completely_idle() {
            return NEVER;
        }
        self.vus.vu1.at.saturating_add(effective_vu1_slice(self.slice_cycles))
    }

    /// Synchronizes INT0, INT1, and `CPCOND0` from the bus into the EE's COP0.
    #[inline]
    fn sync_ee_signals(&mut self) {
        self.ee.cop0.set_int0(self.bus.int0_asserted());
        self.ee.cop0.set_int1(self.bus.int1_asserted());
        self.ee.cop0.cpcond0 = self.bus.cpcond0();
    }

    /// Advances the scanline/frame counter to `to`; `ps2-gs` owns raising
    /// vertical-blank and GS interrupts on both EE and IOP.
    fn catch_up_frame_clock(&mut self, to: Cycle) {
        if to <= self.frame_clock.at() {
            return;
        }
        self.frame_clock.catch_up(to);
        let _ = self.frame_clock.take_ee_lines();
        let _ = self.frame_clock.take_iop_irqs();
    }

    #[inline]
    fn iop_active_ext_dma_mask(&self) -> u8 {
        const EXT: [(IopChannel, u8); 8] = [
            (IopChannel::Cdvd, 1 << 0),
            (IopChannel::Spu2Core0, 1 << 1),
            (IopChannel::Spu2Core1, 1 << 2),
            (IopChannel::Sif0, 1 << 3),
            (IopChannel::Sif1, 1 << 4),
            (IopChannel::Sio2In, 1 << 5),
            (IopChannel::Sio2Out, 1 << 6),
            (IopChannel::Sif2, 1 << 7),
        ];
        let mut active = 0u8;
        for (ch, bit) in EXT {
            if (self.iop.channels[ch as usize].chcr & 0x0100_0000) != 0 {
                active |= bit;
            }
        }
        active
    }

    #[inline]
    fn iop_dreq_mask_for(&self, active_mask: u8) -> u8 {
        if active_mask == 0 {
            return 0;
        }
        let mut mask = 0u8;
        if (active_mask & (1 << 0)) != 0 && self.iop_channel_dreq(IopChannel::Cdvd) {
            mask |= 1 << 0;
        }
        if (active_mask & (1 << 1)) != 0 && self.iop_channel_dreq(IopChannel::Spu2Core0) {
            mask |= 1 << 1;
        }
        if (active_mask & (1 << 2)) != 0 && self.iop_channel_dreq(IopChannel::Spu2Core1) {
            mask |= 1 << 2;
        }
        if (active_mask & (1 << 3)) != 0 && self.iop_channel_dreq(IopChannel::Sif0) {
            mask |= 1 << 3;
        }
        if (active_mask & (1 << 4)) != 0 && self.iop_channel_dreq(IopChannel::Sif1) {
            mask |= 1 << 4;
        }
        if (active_mask & (1 << 5)) != 0 && self.iop_channel_dreq(IopChannel::Sio2In) {
            mask |= 1 << 5;
        }
        if (active_mask & (1 << 6)) != 0 && self.iop_channel_dreq(IopChannel::Sio2Out) {
            mask |= 1 << 6;
        }
        if (active_mask & (1 << 7)) != 0 && self.iop_channel_dreq(IopChannel::Sif2) {
            mask |= 1 << 7;
        }
        mask
    }

    /// Cached version of [`Self::iop_next_event`] that avoids re-scanning all 6
    /// IOP timers, 13 DMA channels, and inactive peripheral DREQ lines on every
    /// EE/DMA/VIF/VU deadline refresh.
    #[inline]
    fn iop_next_event_cached(&mut self) -> Cycle {
        if !self.iop_active {
            return NEVER;
        }
        let c = self.iop_next_cache;
        if c.valid
            && c.iop_active
            && c.iop_at == self.iop.at
            && c.slice_cycles == self.slice_cycles
            && c.raised == self.iop.raised
        {
            let dreq_mask =
                if c.active_dma_mask == 0 { 0 } else { self.iop_dreq_mask_for(c.active_dma_mask) };
            if c.dreq_mask == dreq_mask {
                return c.next_ev;
            }
            let next_ev = self.iop_next_event();
            self.iop_next_cache.dreq_mask = dreq_mask;
            self.iop_next_cache.next_ev = next_ev;
            return next_ev;
        }
        let active_dma_mask = self.iop_active_ext_dma_mask();
        let dreq_mask = self.iop_dreq_mask_for(active_dma_mask);
        let next_ev = self.iop_next_event();
        self.iop_next_cache = CachedIopNext {
            valid: true,
            iop_active: true,
            active_dma_mask,
            dreq_mask,
            iop_at: self.iop.at,
            slice_cycles: self.slice_cycles,
            raised: self.iop.raised,
            next_ev,
        };
        next_ev
    }

    /// Tightens a VIF's wakeup timestamp when its DMAC channel is stalled on a
    /// pending `CHCR.TTE` upper-tag transfer (`waiting_dreq && tte_pending`) so
    /// the FIFO drains in one exact burst instead of 2-cycle EE ping-pong or a
    /// 4,096-cycle idle delay.
    #[inline]
    fn vif_next_event_for_tte(&self, ch: EeChannel, base_ev: Cycle) -> Cycle {
        let state = &self.bus.channels[ch as usize];
        if state.active() && state.waiting_dreq && state.tte_pending {
            let vif = if ch == EeChannel::Vif0 { &self.vifs.vif0 } else { &self.vifs.vif1 };
            if vif.can_step() {
                let drain = (u64::from(vif.fifo_len) * 4
                    + u64::from(vif.cur_qw_rem.saturating_sub(2)))
                .max(2);
                return base_ev.min(vif.at.saturating_add(drain));
            }
        }
        base_ev
    }

    #[inline]
    fn spu2_next_event_cached(&mut self) -> Cycle {
        let spu2_at = self.spu2.at;
        let iop_at = self.iop.at;
        if let Some((c_spu2, c_iop, ev)) = self.spu2_next_cache.0
            && c_spu2 == spu2_at
            && c_iop == iop_at
        {
            return ev;
        }
        let ev = self.spu2.next_event();
        self.spu2_next_cache = CachedSpu2Next(Some((spu2_at, iop_at, ev)));
        ev
    }

    /// Recomputes [`Machine::deadline`] as the earliest next event across all
    /// timed parts and active sliced processors.
    pub fn refresh_deadline(&mut self) {
        let iop_next = self.iop_next_event_cached();
        let spu2_next = self.spu2.next_event();
        self.spu2_next_cache = CachedSpu2Next(Some((self.spu2.at, self.iop.at, spu2_next)));
        self.deadline.clear();
        self.deadline.earlier(self.frame_clock.next_event());
        self.deadline.earlier(self.bus.next_event());
        self.deadline.earlier(self.vu0_next_event());
        self.deadline
            .earlier(self.vif_next_event_for_tte(EeChannel::Vif0, self.vifs.vif0.next_event()));
        if !self.gfx.away {
            self.deadline.earlier(self.vu1_next_event());
            self.deadline
                .earlier(self.vif_next_event_for_tte(EeChannel::Vif1, self.vifs.vif1.next_event()));
            self.deadline.earlier(self.gif.next_event());
        }
        self.deadline.earlier(self.gs.next_event());
        self.deadline.earlier(self.ipu.next_event());
        self.deadline.earlier(self.sif.next_event());
        self.deadline.earlier(iop_next);
        self.deadline.earlier(spu2_next);
        self.deadline.earlier(self.cdvd.next_event());
        self.deadline.earlier(self.sio2.next_event());
        self.deadline.earlier(self.gfx.next);
    }

    /// Internal catch-up helper shared by due-only, observed, and catch-up-all paths.
    fn catch_up_inner<'a, 'b>(
        &mut self,
        now: Cycle,
        force_all: bool,
        mut external_peers: Option<&mut (dyn DmaPeers + 'a)>,
        on_iop_read: Option<&mut (dyn FnMut(u32, u8) + 'b)>,
    ) {
        let mut fc_ev = self.frame_clock.next_event();
        if force_all || fc_ev <= now {
            self.catch_up_frame_clock(now);
            fc_ev = self.frame_clock.next_event();
        }

        if self.gfx.next <= now {
            let imr = self.gs.privileged_reg(ps2_gs::Privileged::Imr);
            let gs_intc = self.bus.intc_mask & (1 << EeIrq::Gs as u32) != 0;
            let watch = if self.bus.intc_mask & (1 << EeIrq::Vif1 as u32) != 0
                || (gs_intc && (!imr & ps2_gs::IMR_SIGMSK) != 0)
            {
                gfx::WatchMode::Tight
            } else if gs_intc && (!imr & ps2_gs::IMR_FINISHMSK) != 0 {
                gfx::WatchMode::FinishOnly
            } else {
                gfx::WatchMode::None
            };
            self.gfx.tick(now, watch, &mut self.vifs.vif1, &mut self.vus.vu1, &mut self.gs);
        }

        // 3. EBUS: timers, DMAC, INTC
        if self.cpu_mode == CpuMode::Jit {
            self.vu_jits.ensure_init();
        }
        let mut bus_ran = false;
        let bus_ev_before = self.bus.next_event();
        if force_all || bus_ev_before <= now {
            bus_ran = true;
            if let Some(peers) = external_peers.as_deref_mut() {
                self.bus.catch_up_with_peers(now, peers);
            } else {
                let mut internal = MachineDmaPeers {
                    vus: &mut self.vus,
                    vifs: &mut self.vifs,
                    gif: &mut self.gif,
                    gs: &mut self.gs,
                    ipu: &mut self.ipu,
                    sif: &mut self.sif,
                    vu0_jit: if self.cpu_mode == CpuMode::Jit {
                        self.vu_jits.vu0.as_deref_mut()
                    } else {
                        None
                    },
                    vu1_jit: if self.cpu_mode == CpuMode::Jit {
                        self.vu_jits.vu1.as_deref_mut()
                    } else {
                        None
                    },
                    link: self.gfx.away.then_some(&mut self.gfx),
                };
                self.bus.catch_up_with_peers(now, &mut internal);
            }
            if self.vus.vu0.running {
                self.vu0_micro_active = true;
            }
            if self.vus.vu1.running {
                self.vu1_micro_active = true;
            }
            if force_all {
                self.bus.sync_all_timers(now);
            }
        }

        // 4. VU: VU0 and VU1 (sliced when running in micro mode)
        let gfx_away = self.gfx.away && !force_all && external_peers.is_none();
        let vu0_ev_before = self.vu0_next_event();
        let vu1_ev_before = if gfx_away { NEVER } else { self.vu1_next_event() };
        let vu0_due = force_all || vu0_ev_before <= now;
        let vu1_due = !gfx_away && (force_all || vu1_ev_before <= now);
        if vu0_due || vu1_due {
            if gfx_away {
                sync_vif0_and_vu0_signals(&mut self.vus.vu0, &mut self.vifs.vif0);
            } else {
                sync_vif_and_vu_signals(&mut self.vus, &mut self.vifs, &self.gif);
            }
        }
        if vu0_due {
            let was_running = self.vus.vu0.running;
            if self.cpu_mode == CpuMode::Jit
                && let Some(jit) = self.vu_jits.vu0.as_deref_mut()
            {
                jit.catch_up(&mut self.vus.vu0, now);
            } else {
                self.vus.vu0.catch_up(now);
            }
            if was_running && !self.vus.vu0.running {
                self.vu0_micro_active = false;
            }
        }
        if vu1_due {
            let was_running = self.vus.vu1.running;
            let vu1_jit =
                if self.cpu_mode == CpuMode::Jit { self.vu_jits.vu1.as_deref_mut() } else { None };
            catch_up_vu1_streaming(&mut self.vus.vu1, vu1_jit, &mut self.gif, &mut self.gs, now);
            if was_running && !self.vus.vu1.running {
                self.vu1_micro_active = false;
            }
        }
        let mut gfx_pipe_touched = bus_ran || vu0_due || vu1_due;
        if !gfx_away && self.vus.vu1.xgkick.out_len > 0 {
            drain_vu1_path1(&mut self.vus.vu1, &mut self.gif, &mut self.gs, now);
            sync_vif_and_vu_signals(&mut self.vus, &mut self.vifs, &self.gif);
            gfx_pipe_touched = true;
        } else if gfx_pipe_touched {
            if gfx_away {
                sync_vif0_and_vu0_signals(&mut self.vus.vu0, &mut self.vifs.vif0);
            } else {
                sync_vif_and_vu_signals(&mut self.vus, &mut self.vifs, &self.gif);
            }
        }

        // 5. VIF: VIF0 and VIF1 (`catch_up_vif_to` refreshes each VIF's signals)
        let mut vif0_ev = self.vifs.vif0.next_event();
        if force_all || self.vifs.vif0.actions_len > 0 || vif0_ev <= now {
            catch_up_vif_to(
                &mut self.vifs.vif0,
                &mut self.vus.vu0,
                &mut self.gif,
                &mut self.gs,
                now,
            );
            if self.vus.vu0.running {
                self.vu0_micro_active = true;
            }
            vif0_ev = self.vifs.vif0.next_event();
            gfx_pipe_touched = true;
        }
        let mut vif1_ev = if gfx_away { NEVER } else { self.vifs.vif1.next_event() };
        if !gfx_away && (force_all || self.vifs.vif1.actions_len > 0 || vif1_ev <= now) {
            catch_up_vif_to(
                &mut self.vifs.vif1,
                &mut self.vus.vu1,
                &mut self.gif,
                &mut self.gs,
                now,
            );
            if self.vus.vu0.running {
                self.vu0_micro_active = true;
            }
            if self.vus.vu1.running {
                self.vu1_micro_active = true;
            }
            vif1_ev = self.vifs.vif1.next_event();
            gfx_pipe_touched = true;
        }

        // 6. GIF
        let mut gif_ev = if gfx_away { NEVER } else { self.gif.next_event() };
        if !gfx_away {
            if force_all || gif_ev <= now {
                self.gif.catch_up(now);
                gif_ev = self.gif.next_event();
                gfx_pipe_touched = true;
            }
            if self.gif.fifo_len > 0 || self.gif.dir_gs_to_ee {
                drain_gif_to_gs(&mut self.gif, &mut self.gs, now);
                gif_ev = self.gif.next_event();
                gfx_pipe_touched = true;
            }
        }

        // 7. GS (CRT timing and VBlank IRQs)
        let mut gs_ev = self.gs.next_event();
        let mut gs_ran = false;
        if force_all || gs_ev <= now {
            self.gs.catch_up(now);
            gs_ev = self.gs.next_event();
            gs_ran = true;
        }

        // 8. IPU
        let mut ipu_ev = self.ipu.next_event();
        if force_all || ipu_ev <= now {
            self.ipu.catch_up(now);
            ipu_ev = self.ipu.next_event();
        }

        // 9. SIF
        let mut sif_ev = self.sif.next_event();
        if force_all || sif_ev <= now {
            self.sif.catch_up(now);
            sif_ev = self.sif.next_event();
        }

        // 11..=13. SPU2, CDVD, SIO2 (catch up before IOP so IOP sees due IRQs)
        let mut spu2_ev = self.spu2_next_event_cached();
        let mut iop_periph_ran = gs_ran;
        if force_all || spu2_ev <= now {
            self.spu2.catch_up(now);
            self.spu2_next_cache = CachedSpu2Next::default();
            spu2_ev = self.spu2_next_event_cached();
            iop_periph_ran = true;
        }
        let mut cdvd_ev = self.cdvd.next_event();
        if force_all || cdvd_ev <= now {
            self.cdvd.catch_up(now);
            fill_cdvd_sector(&mut self.cdvd, self.disc.as_ref());
            cdvd_ev = self.cdvd.next_event();
            iop_periph_ran = true;
        }
        let mut sio2_ev = self.sio2.next_event();
        if force_all || sio2_ev <= now {
            self.sio2.catch_up(now);
            sio2_ev = self.sio2.next_event();
            iop_periph_ran = true;
        }

        if iop_periph_ran {
            self.iop.raised |= self.gs.take_iop_irqs()
                | self.spu2.take_irqs().take()
                | self.cdvd.take_irqs().take()
                | self.sio2.take_irqs().take();
        }

        // 10. IOP (sliced at 8:1 EE-to-IOP ratio, with SIF/CDVD/SPU2/SIO2/ROM attached)
        let mut iop_ev = self.iop_next_event_cached();
        let mut iop_ran = false;
        if force_all || iop_ev <= now {
            iop_ran = true;
            let mut periph = MachineIopPeripherals {
                rom: &self.bus.rom,
                sif: &mut self.sif,
                cdvd: &mut self.cdvd,
                disc: self.disc.as_ref(),
                spu2: &mut self.spu2,
                sio2: &mut self.sio2,
                on_read: on_iop_read,
            };
            if self.cpu_mode == CpuMode::Jit && periph.on_read.is_none() {
                if let Some(jit) = self.iop_jit.get_or_init() {
                    self.iop.catch_up_with_runner(now, &mut periph, jit);
                } else {
                    self.iop.catch_up_with(now, &mut periph);
                }
            } else {
                self.iop.catch_up_with(now, &mut periph);
            }
            self.iop_next_cache.valid = false;
            // Forward any IOP IRQs raised during IOP peripheral accesses and
            // refresh IOP-side peripheral deadlines.
            self.iop.raised |= self.spu2.take_irqs().take()
                | self.cdvd.take_irqs().take()
                | self.sio2.take_irqs().take();
            sif_ev = self.sif.next_event();
            self.spu2_next_cache = CachedSpu2Next::default();
            spu2_ev = self.spu2_next_event_cached();
            cdvd_ev = self.cdvd.next_event();
            sio2_ev = self.sio2.next_event();
            iop_ev = self.iop_next_event_cached();
        }

        // Forward all EE interrupt lines raised by GS/VU/VIF/IPU into EE INTC,
        // and wake any EE DMA channel whose peer just became ready.
        let mut ee_lines = Lines(
            self.vus.vu0.take_irq_lines().take()
                | self.vus.vu1.take_irq_lines().take()
                | self.vifs.vif0.take_irq_lines().take()
                | self.vifs.vif1.take_irq_lines().take()
                | self.gs.take_ee_irqs()
                | self.ipu.take_irqs().take(),
        );
        let waiting_mask = self.bus.dma_waiting_mask();
        let need_poll = if waiting_mask == 0 {
            false
        } else if external_peers.is_none() && waiting_mask == (1u16 << (EeChannel::Sif0 as u16)) {
            // Fast-skip polling when only SIF0 is parked waiting on IOP->EE RPCs
            // and the SIF0 FIFO is still empty (avoids redundant peer construction
            // and deadline recomputation on every IOP/gfx/VU0 catch-up).
            self.sif.ee_dreq_ready(ps2_sif::Port::Sif0)
        } else {
            true
        };
        let mut bus_touched = bus_ran || ee_lines.0 != 0;
        if ee_lines.0 != 0 || need_poll {
            let mut woke = false;
            if let Some(peers) = external_peers {
                if ee_lines.0 != 0 {
                    self.bus.absorb_lines_with_peers(&mut ee_lines, now, peers);
                }
                if need_poll {
                    woke = self.bus.poll_dma_peers(now, peers);
                }
            } else {
                let mut internal = MachineDmaPeers {
                    vus: &mut self.vus,
                    vifs: &mut self.vifs,
                    gif: &mut self.gif,
                    gs: &mut self.gs,
                    ipu: &mut self.ipu,
                    sif: &mut self.sif,
                    vu0_jit: if self.cpu_mode == CpuMode::Jit {
                        self.vu_jits.vu0.as_deref_mut()
                    } else {
                        None
                    },
                    vu1_jit: if self.cpu_mode == CpuMode::Jit {
                        self.vu_jits.vu1.as_deref_mut()
                    } else {
                        None
                    },
                    link: self.gfx.away.then_some(&mut self.gfx),
                };
                if ee_lines.0 != 0 {
                    self.bus.absorb_lines_with_peers(&mut ee_lines, now, &mut internal);
                }
                if need_poll {
                    woke = self.bus.poll_dma_peers(now, &mut internal);
                }
            }
            let polled_gfx = need_poll && (waiting_mask & ((1 << 0) | (1 << 1) | (1 << 2))) != 0;
            if woke {
                bus_touched = true;
            }
            if woke || ee_lines.0 != 0 || polled_gfx {
                gfx_pipe_touched = true;
                // `poll_dma_peers` may have caught up VIF/VU/GIF/IPU/SIF.
                vif0_ev = self.vifs.vif0.next_event();
                if !gfx_away {
                    vif1_ev = self.vifs.vif1.next_event();
                    gif_ev = self.gif.next_event();
                }
                ipu_ev = self.ipu.next_event();
                sif_ev = self.sif.next_event();
            }
        }

        if !gfx_away && (self.gif.fifo_len > 0 || self.gif.dir_gs_to_ee) {
            drain_gif_to_gs(&mut self.gif, &mut self.gs, now);
            gif_ev = self.gif.next_event();
            gfx_pipe_touched = true;
        }
        if gfx_pipe_touched {
            if gfx_away {
                sync_vif0_and_vu0_signals(&mut self.vus.vu0, &mut self.vifs.vif0);
            } else {
                sync_vif_and_vu_signals(&mut self.vus, &mut self.vifs, &self.gif);
            }
        }
        self.sync_ee_signals();

        // Fused deadline refresh reusing already-computed event timestamps.
        let bus_ev = if bus_touched { self.bus.next_event() } else { bus_ev_before };
        let vu0_ev = if gfx_pipe_touched { self.vu0_next_event() } else { vu0_ev_before };
        let vu1_ev = if gfx_away {
            NEVER
        } else if gfx_pipe_touched {
            self.vu1_next_event()
        } else {
            vu1_ev_before
        };
        if !iop_ran && (bus_touched || iop_periph_ran) {
            iop_ev = self.iop_next_event_cached();
        }
        self.deadline.clear();
        self.deadline.earlier(fc_ev);
        self.deadline.earlier(bus_ev);
        self.deadline.earlier(vu0_ev);
        self.deadline.earlier(vu1_ev);
        self.deadline.earlier(self.vif_next_event_for_tte(EeChannel::Vif0, vif0_ev));
        if !gfx_away {
            self.deadline.earlier(self.vif_next_event_for_tte(EeChannel::Vif1, vif1_ev));
            self.deadline.earlier(gif_ev);
        }
        self.deadline.earlier(gs_ev);
        self.deadline.earlier(ipu_ev);
        self.deadline.earlier(sif_ev);
        self.deadline.earlier(iop_ev);
        self.deadline.earlier(spu2_ev);
        self.deadline.earlier(cdvd_ev);
        self.deadline.earlier(sio2_ev);
        self.deadline.earlier(self.gfx.next);
    }

    /// Lets VIF1, VU1, the GIF and the GS front end run on their own.
    fn gfx_leave(&mut self) {
        if self.gfx.away || self.gfx.mode == GfxMode::Lockstep || self.cpu_mode != CpuMode::Jit {
            return;
        }
        self.vu_jits.ensure_init();
        self.gfx.leave(
            self.now,
            &mut self.vus.vu1,
            &mut self.vifs.vif1,
            &mut self.gif,
            &mut self.gs,
            &mut self.vu_jits.vu1,
        );
        self.vu1_micro_active = false;
    }

    /// Brings them to `self.now` and back into the machine.
    fn gfx_home(&mut self) {
        if !self.gfx.away {
            return;
        }
        self.gfx.home(
            self.now,
            &mut self.vus.vu1,
            &mut self.vifs.vif1,
            &mut self.gif,
            &mut self.gs,
            &mut self.vu_jits.vu1,
        );
        self.vu1_micro_active = self.vus.vu1.running;
        sync_vif_and_vu_signals(&mut self.vus, &mut self.vifs, &self.gif);
        self.refresh_deadline();
    }

    /// Selects how VIF1, VU1 and the GIF are run, for developer checks.
    pub fn set_gfx_mode(&mut self, mode: GfxMode) {
        self.gfx.mode = mode;
    }

    /// Enables or disables fast approximate EE/VU JIT arithmetic, expanded VU
    /// XMM allocation, COP2 dead-flag elision, and inline VU1 `XGKICK` streaming.
    pub fn set_fast_math(&mut self, on: bool) {
        self.gfx_home();
        self.ee_jit.set_fast_math(on);
        self.vu_jits.set_fast_math(on);
    }

    /// Returns whether fast approximate VU JIT mode is enabled.
    #[must_use]
    pub const fn fast_math(&self) -> bool {
        self.vu_jits.fast_math
    }

    /// Counts of the work handed to the graphics thread.
    #[must_use]
    pub const fn gfx_stats(&self) -> GfxStats {
        self.gfx.stats
    }

    /// Installs an already-allocated read-only 4 MB BIOS ROM image into the
    /// bus without copying.
    pub fn install_bios_rom(&mut self, rom: Arc<[u8]>) {
        self.bus.set_rom_shared(rom);
    }

    /// Overlays our built-in `ps2-bios` EE kernel code, exception vectors, and
    /// syscall table onto EE kernel RAM (`0000_0000h`..`000F_FFFFh`), skipping
    /// any physical `[start, end)` ranges in `preserve_ranges`.
    pub fn install_builtin_ee_kernel(&mut self, preserve_ranges: &[(u32, u32)]) {
        let bios = ps2_bios::build();
        self.bus.set_rom_shared(Arc::clone(&bios.rom));
        ps2_bios::overlay_ee_kernel(&mut self.bus.ram, &bios, preserve_ranges);
        self.ee_jit.invalidate_all();
        self.bus.dma_dirty_pages.clear();
    }

    /// Selects the Emotion Engine execution backend (`CpuMode::Jit` or
    /// `CpuMode::Interpreter`).
    pub fn set_cpu_mode(&mut self, mode: CpuMode) {
        self.cpu_mode = mode;
    }

    /// Returns the currently selected Emotion Engine execution backend.
    #[must_use]
    pub const fn cpu_mode(&self) -> CpuMode {
        self.cpu_mode
    }

    /// Invalidates all compiled EE and VU JIT blocks (e.g. after direct host RAM edits).
    pub fn invalidate_jit(&mut self) {
        self.ee_jit.invalidate_all();
        self.vu_jits.invalidate_all();
        self.iop_jit.invalidate_all();
        self.iop.dirty_ram_pages = [0; 8];
        self.bus.dma_dirty_pages.clear();
    }

    /// Returns EE JIT diagnostic counters if the JIT has been initialized.
    #[must_use]
    pub fn ee_jit_stats(&self) -> Option<JitStats> {
        self.ee_jit.jit.as_deref().map(ps2_ee_jit::EeJit::stats)
    }

    /// Returns VU0 JIT diagnostic counters if the JIT has been initialized.
    #[must_use]
    pub fn vu0_jit_stats(&self) -> Option<VuJitStats> {
        self.vu_jits.vu0.as_deref().map(ps2_vu_jit::VuJit::stats)
    }

    /// Returns VU1 JIT diagnostic counters if the JIT has been initialized.
    #[must_use]
    pub fn vu1_jit_stats(&self) -> Option<VuJitStats> {
        self.vu_jits.vu1.as_deref().map(ps2_vu_jit::VuJit::stats)
    }

    /// Returns IOP JIT diagnostic counters if the JIT has been initialized.
    #[must_use]
    pub fn iop_jit_stats(&self) -> Option<IopJitStats> {
        self.iop_jit.jit.as_deref().map(ps2_iop_jit::IopJit::stats)
    }

    /// Runs one EE slice up to `target` (stopping early at `stop_pc0` or
    /// `stop_pc1`) using either the native EE JIT or the interpreter.
    fn run_ee_slice<'a>(
        &'a mut self,
        target: Cycle,
        stop_pc0: u32,
        stop_pc1: u32,
        peers: Option<&'a mut dyn DmaPeers>,
    ) -> Cycle {
        let jit = match self.cpu_mode {
            CpuMode::Jit => {
                self.vu_jits.ensure_init();
                self.ee_jit.get_or_init()
            }
            CpuMode::Interpreter => None,
        };
        let (vu0_jit, vu1_jit, iop_jit) = if self.cpu_mode == CpuMode::Jit {
            (
                self.vu_jits.vu0.as_deref_mut(),
                self.vu_jits.vu1.as_deref_mut(),
                self.iop_jit.get_or_init(),
            )
        } else {
            (None, None, None)
        };
        let link = self.gfx.away.then_some(&mut self.gfx);
        let mut view = BusView {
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
            disc: self.disc.as_ref(),
            deadline: &mut self.deadline,
            slice_cycles: self.slice_cycles,
            iop_active: self.iop_active,
            vu0_micro_active: &mut self.vu0_micro_active,
            vu1_micro_active: &mut self.vu1_micro_active,
            signals_dirty: true,
            peers,
            vu0_jit,
            vu1_jit,
            link,
            iop_jit,
        };
        if let Some(jit) = jit {
            jit.run_slice(&mut self.ee, target, stop_pc0, stop_pc1, &mut view, |cop0, v| {
                v.sync_signals_and_deadline(cop0)
            })
        } else {
            self.ee.run_slice(target, stop_pc0, stop_pc1, &mut view, |cop0, v| {
                v.sync_signals_and_deadline(cop0)
            })
        }
    }

    /// Executes one Emotion Engine instruction (or takes a pending EE
    /// interrupt) while notifying `observer` of EE physical data reads/writes
    /// and IOP data reads. Returns `(cycles_spent, interrupt_taken)`.
    pub fn step_ee_observed<O: MachineObserver>(&mut self, observer: &mut O) -> (Cycle, bool) {
        self.ee.at = self.now;
        let (cycles, irq_taken) = {
            let (ee, mut view) = self.split_ee();
            ee.cop0.set_int0(view.int0_asserted());
            ee.cop0.set_int1(view.int1_asserted());
            ee.cop0.cpcond0 = view.cpcond0();
            let irq = ee.cop0.interrupt_pending();
            let c = ee.step_observed(&mut view, observer).max(1);
            (c, irq)
        };
        self.now = self.now.saturating_add(cycles);
        self.ee.at = self.now;
        if self.deadline.reached(self.now) {
            let mut on_read = |phys: u32, bytes: u8| observer.on_iop_data_read(phys, bytes);
            self.catch_up_inner(self.now, false, None, Some(&mut on_read));
        }
        (cycles, irq_taken)
    }

    /// Catches up every part whose next event has come at `self.now`, in the
    /// order of [`SECTIONS`], using the machine's own hardware DMA peers, then
    /// gathers the earliest next event again.
    pub fn catch_up_due(&mut self) {
        self.catch_up_inner(self.now, false, None, None);
    }

    /// Catches up every due part at `self.now` using `peers` for external EE
    /// DMA channels, in the order of [`SECTIONS`], then refreshes the deadline.
    pub fn catch_up_due_with_peers(&mut self, peers: &mut dyn DmaPeers) {
        self.catch_up_inner(self.now, false, Some(peers), None);
    }

    /// Catches up every part unconditionally to `to` in [`SECTIONS`] order
    /// (for frame boundaries, savestates, and inspection) using the machine's
    /// own hardware DMA peers and refreshes the deadline.
    pub fn catch_up_all(&mut self, to: Cycle) {
        self.now = self.now.max(to);
        self.catch_up_inner(self.now, true, None, None);
    }

    /// Catches up every part unconditionally to `to` using `peers` for external
    /// EE DMA channels, in [`SECTIONS`] order, and refreshes the deadline.
    pub fn catch_up_all_with_peers(&mut self, to: Cycle, peers: &mut dyn DmaPeers) {
        self.now = self.now.max(to);
        self.catch_up_inner(self.now, true, Some(peers), None);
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
                disc: self.disc.as_ref(),
                deadline: &mut self.deadline,
                slice_cycles: self.slice_cycles,
                iop_active: self.iop_active,
                vu0_micro_active: &mut self.vu0_micro_active,
                vu1_micro_active: &mut self.vu1_micro_active,
                signals_dirty: true,
                peers: None,
                vu0_jit: None,
                vu1_jit: None,
                link: None,
                iop_jit: None,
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
                disc: self.disc.as_ref(),
                deadline: &mut self.deadline,
                slice_cycles: self.slice_cycles,
                iop_active: self.iop_active,
                vu0_micro_active: &mut self.vu0_micro_active,
                vu1_micro_active: &mut self.vu1_micro_active,
                signals_dirty: true,
                peers: Some(peers),
                vu0_jit: None,
                vu1_jit: None,
                link: None,
                iop_jit: None,
            },
        )
    }

    /// Runs the Emotion Engine's main loop until `self.now >= target`, using
    /// the machine's own hardware DMA peers.
    ///
    /// The loop invokes `step_ee` for each instruction, adds the returned EE
    /// cycle count (at least 1) to `self.now`, and compares `self.now` against
    /// the single [`Deadline`] only. Parts are never polled per instruction;
    /// they catch up when the deadline is reached or on a bus access.
    pub fn run_until<F>(&mut self, target: Cycle, mut step_ee: F) -> Cycle
    where
        F: FnMut(&mut ps2_ee::Ee, &mut BusView<'_>, Cycle) -> Cycle,
    {
        self.refresh_deadline();
        if self.deadline.reached(self.now) {
            self.catch_up_due();
        }
        while self.now < target {
            let now = self.now;
            let cycles = {
                let (ee, mut view) = self.split_ee();
                step_ee(ee, &mut view, now).max(1)
            };
            self.now = self.now.saturating_add(cycles);
            if self.deadline.reached(self.now) {
                self.catch_up_due();
            }
        }
        self.now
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
    /// (262 scanlines in NTSC, 312 in PAL; ps2tek, "EE Timers"), using the
    /// machine's own hardware DMA peers.
    pub fn run_frame(&mut self) {
        let frame_end = self.now.saturating_add(self.frame_clock.cycles_per_frame());
        self.run_ee_until(frame_end);
        self.spu2.catch_up(self.now);
    }

    /// Steps the R5900 Emotion Engine interpreter for one complete video frame,
    /// using `peers` for external EE DMA channels.
    pub fn run_frame_with_peers(&mut self, peers: &mut dyn DmaPeers) {
        let frame_end = self.now.saturating_add(self.frame_clock.cycles_per_frame());
        self.run_ee_until_with_peers(frame_end, peers);
        self.spu2.catch_up(self.now);
    }

    /// Runs the R5900 Emotion Engine interpreter until `self.now >= target`
    /// using the machine's own hardware DMA peers.
    pub fn run_ee_until(&mut self, target: Cycle) -> Cycle {
        self.gfx_leave();
        let arena_base = (self.cpu_mode == CpuMode::Jit && self.bus.fastmem_page_size() <= 4096)
            .then(|| ps2_types::bus::EeBus::fastmem_arena_base(&mut self.bus))
            .flatten();
        if self.cpu_mode == CpuMode::Jit
            && let Some(jit) = self.ee_jit.get_or_init()
        {
            jit.begin_frame_fastmem(arena_base);
        }
        let keep_fpcr =
            self.cpu_mode == CpuMode::Jit && self.gfx.away && self.gfx.mode == GfxMode::Threaded;
        ps2_ee_jit::EeJit::with_vu_fpcr_scope(keep_fpcr, || {
            self.ee.at = self.now;
            self.sync_ee_signals();
            self.refresh_deadline();
            if self.deadline.reached(self.now) {
                self.catch_up_due();
            }
            while self.now < target {
                let reached = self.run_ee_slice(target, u32::MAX, u32::MAX, None);
                self.now = reached;
                self.ee.at = self.now;
                if self.deadline.reached(self.now) {
                    self.catch_up_due();
                }
            }
        });
        if let Some(jit) = self.ee_jit.jit.as_deref_mut() {
            jit.end_frame_fastmem();
        }
        self.gfx_home();
        self.now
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
            let reached = self.run_ee_slice(target, u32::MAX, u32::MAX, Some(peers));
            self.now = reached;
            self.ee.at = self.now;
            if self.deadline.reached(self.now) {
                self.catch_up_due_with_peers(peers);
            }
        }
        self.now
    }

    /// Runs the R5900 Emotion Engine headlessly for up to `max_frames` frames
    /// (and at most `max_cycles` EE cycles if given), optionally stopping
    /// immediately when `self.ee.pc == target_pc`, using the machine's own
    /// hardware DMA peers.
    #[must_use]
    pub fn run_headless(
        &mut self,
        max_frames: usize,
        max_cycles: Option<Cycle>,
        target_pc: Option<u32>,
    ) -> RunSummary {
        self.run_headless_with_options(RunOptions {
            max_frames,
            max_cycles,
            target_pc,
            exit_pc: None,
            kputchar_sink: None,
            iop_tty_ring: None,
        })
    }

    /// Runs the R5900 Emotion Engine headlessly using [`RunOptions`], supporting
    /// clean BIOS exit detection (`exit_pc` -> [`StopReason::Exited`]),
    /// non-truncating `KPUTCHAR` streaming (`kputchar_sink`), and read-only
    /// IOP kernel TTY ring draining (`iop_tty_ring`).
    #[must_use]
    pub fn run_headless_with_options(&mut self, opts: RunOptions<'_>) -> RunSummary {
        self.run_headless_inner(opts, None)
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
        self.run_headless_inner(
            RunOptions {
                max_frames,
                max_cycles,
                target_pc,
                exit_pc: None,
                kputchar_sink: None,
                iop_tty_ring: None,
            },
            Some(peers),
        )
    }

    fn run_headless_inner<'a>(
        &mut self,
        opts: RunOptions<'_>,
        external_peers: Option<&mut (dyn DmaPeers + 'a)>,
    ) -> RunSummary {
        if external_peers.is_none() {
            self.gfx_leave();
        }
        let arena_base = (self.cpu_mode == CpuMode::Jit && self.bus.fastmem_page_size() <= 4096)
            .then(|| ps2_types::bus::EeBus::fastmem_arena_base(&mut self.bus))
            .flatten();
        if self.cpu_mode == CpuMode::Jit
            && let Some(jit) = self.ee_jit.get_or_init()
        {
            jit.begin_frame_fastmem(arena_base);
        }
        let keep_fpcr =
            self.cpu_mode == CpuMode::Jit && self.gfx.away && self.gfx.mode == GfxMode::Threaded;
        let summary = ps2_ee_jit::EeJit::with_vu_fpcr_scope(keep_fpcr, || {
            self.run_headless_loop(opts, external_peers)
        });
        if let Some(jit) = self.ee_jit.jit.as_deref_mut() {
            jit.end_frame_fastmem();
        }
        self.gfx_home();
        summary
    }

    fn run_headless_loop<'a>(
        &mut self,
        mut opts: RunOptions<'_>,
        mut external_peers: Option<&mut (dyn DmaPeers + 'a)>,
    ) -> RunSummary {
        let start_cycle = self.now;
        self.ee.at = self.now;
        self.sync_ee_signals();
        self.refresh_deadline();
        if self.deadline.reached(self.now) {
            self.catch_up_inner(self.now, false, external_peers.as_deref_mut(), None);
        }
        let mut tty_read_pos = opts.iop_tty_ring.map_or(0, |ring| self.iop_tty_pos(ring));
        if opts.target_pc == Some(self.ee.pc) {
            drain_run_sinks(self, &mut opts.kputchar_sink, opts.iop_tty_ring, &mut tty_read_pos);
            return RunSummary {
                stop: StopReason::ReachedPc,
                frames: 0,
                cycles: 0,
                pc: self.ee.pc,
            };
        }
        if opts.exit_pc == Some(self.ee.pc) {
            drain_run_sinks(self, &mut opts.kputchar_sink, opts.iop_tty_ring, &mut tty_read_pos);
            return RunSummary { stop: StopReason::Exited, frames: 0, cycles: 0, pc: self.ee.pc };
        }
        let cpf = self.frame_clock.cycles_per_frame();
        let cycle_cap = opts.max_cycles.map(|limit| start_cycle.saturating_add(limit));
        let mut frames_done = 0usize;

        let stop_pc0 = opts.target_pc.unwrap_or(u32::MAX);
        let stop_pc1 = opts.exit_pc.unwrap_or(u32::MAX);
        let streaming = opts.kputchar_sink.is_some();
        // Without recompilers the output is streamed from single instructions.
        let fast_slice = !streaming || self.cpu_mode == CpuMode::Jit;

        while frames_done < opts.max_frames {
            let frame_end = self.now.saturating_add(cpf);
            let segment_end = cycle_cap.map_or(frame_end, |cap| frame_end.min(cap));
            if fast_slice {
                while self.now < segment_end {
                    // Too short for the EE to fill the KPUTCHAR buffer: a store takes a cycle.
                    let slice_end = if streaming {
                        segment_end.min(self.now.saturating_add(KPUTCHAR_CAP as Cycle))
                    } else {
                        segment_end
                    };
                    let reached = if let Some(peers) = external_peers.as_deref_mut() {
                        self.run_ee_slice(slice_end, stop_pc0, stop_pc1, Some(peers))
                    } else {
                        self.run_ee_slice(slice_end, stop_pc0, stop_pc1, None)
                    };
                    self.now = reached;
                    self.ee.at = self.now;
                    if self.deadline.reached(self.now) {
                        self.catch_up_inner(self.now, false, external_peers.as_deref_mut(), None);
                    }
                    drain_run_sinks(
                        self,
                        &mut opts.kputchar_sink,
                        opts.iop_tty_ring,
                        &mut tty_read_pos,
                    );
                    if opts.target_pc == Some(self.ee.pc) {
                        return RunSummary {
                            stop: StopReason::ReachedPc,
                            frames: frames_done,
                            cycles: self.now - start_cycle,
                            pc: self.ee.pc,
                        };
                    }
                    if opts.exit_pc == Some(self.ee.pc) {
                        return RunSummary {
                            stop: StopReason::Exited,
                            frames: frames_done,
                            cycles: self.now - start_cycle,
                            pc: self.ee.pc,
                        };
                    }
                }
            } else {
                while self.now < segment_end {
                    let cycles = if let Some(peers) = external_peers.as_deref_mut() {
                        let (ee, mut view) = self.split_ee_with_peers(peers);
                        ee.cop0.set_int0(view.int0_asserted());
                        ee.cop0.set_int1(view.int1_asserted());
                        ee.cop0.cpcond0 = view.cpcond0();
                        ee.step(&mut view).max(1)
                    } else {
                        let (ee, mut view) = self.split_ee();
                        ee.cop0.set_int0(view.int0_asserted());
                        ee.cop0.set_int1(view.int1_asserted());
                        ee.cop0.cpcond0 = view.cpcond0();
                        ee.step(&mut view).max(1)
                    };
                    self.now = self.now.saturating_add(cycles);
                    self.ee.at = self.now;
                    if self.deadline.reached(self.now) {
                        self.catch_up_inner(self.now, false, external_peers.as_deref_mut(), None);
                        drain_run_sinks(
                            self,
                            &mut opts.kputchar_sink,
                            opts.iop_tty_ring,
                            &mut tty_read_pos,
                        );
                    } else if self.bus.kputchar_len() >= ps2_bus::KPUTCHAR_CAP / 2
                        && let Some(out) = opts.kputchar_sink.as_deref_mut()
                    {
                        let _ = self.bus.drain_kputchar_into(out);
                    }
                    if opts.target_pc == Some(self.ee.pc) {
                        drain_run_sinks(
                            self,
                            &mut opts.kputchar_sink,
                            opts.iop_tty_ring,
                            &mut tty_read_pos,
                        );
                        return RunSummary {
                            stop: StopReason::ReachedPc,
                            frames: frames_done,
                            cycles: self.now - start_cycle,
                            pc: self.ee.pc,
                        };
                    }
                    if opts.exit_pc == Some(self.ee.pc) {
                        drain_run_sinks(
                            self,
                            &mut opts.kputchar_sink,
                            opts.iop_tty_ring,
                            &mut tty_read_pos,
                        );
                        return RunSummary {
                            stop: StopReason::Exited,
                            frames: frames_done,
                            cycles: self.now - start_cycle,
                            pc: self.ee.pc,
                        };
                    }
                }
            }
            if self.now >= frame_end {
                frames_done += 1;
                // Every frame ends whole, however many are run in one call.
                if self.gfx.away {
                    self.gfx_home();
                    self.gfx_leave();
                }
            }
            drain_run_sinks(self, &mut opts.kputchar_sink, opts.iop_tty_ring, &mut tty_read_pos);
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

        drain_run_sinks(self, &mut opts.kputchar_sink, opts.iop_tty_ring, &mut tty_read_pos);
        RunSummary {
            stop: StopReason::FrameLimit,
            frames: frames_done,
            cycles: self.now - start_cycle,
            pc: self.ee.pc,
        }
    }
}

/// Drains buffered EE `KPUTCHAR` bytes and (when configured) read-only IOP TTY
/// ring bytes into `sink`.
fn drain_run_sinks(
    machine: &mut Machine,
    sink: &mut Option<&mut Vec<u8>>,
    ring: Option<IopTtyRing>,
    tty_read_pos: &mut u32,
) {
    if let Some(out) = sink.as_deref_mut() {
        let _ = machine.bus.drain_kputchar_into(out);
        if let Some(r) = ring {
            let _ = machine.drain_iop_tty_into(r, tty_read_pos, out);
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
        assert_eq!(
            io.shape(),
            "PS2 v2{8,8,1,1,1,seq(8,8,1,8,)blob,8,seq(8,8,1,8,)blob,8,seq(1,8,)8,8,8,8,8,8,}"
        );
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
        m.run_until(62, |_ee, view, now| {
            if now == 20 || now == 49 || now == 55 || now == 60 {
                bus_at_during_loop.push((now, view.bus.at, view.int0_asserted()));
            }
            1
        });

        // At cycles 20 and 49 the bus has NOT been caught up yet; at cycle 50
        // the timer fires into INTC_STAT and schedules INT0 propagation at
        // 50 + 8 = 58, so INT0 is false at 55 and true by cycle 60.
        assert_eq!(
            bus_at_during_loop,
            vec![(20, 0, false), (49, 0, false), (55, 50, false), (60, 58, true)]
        );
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

        // Timer fired at cycle 20, and INT0 reaches the EE after the 8 EE-cycle
        // (4 bus-cycle) propagation delay at cycle 28.
        assert_eq!(int0_seen_at, Some(20 + ps2_bus::intc::INT0_PROPAGATION_CYCLES));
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
    fn elf_with_scratchpad_pt_load_and_overlapping_bss_executes_on_interpreter_and_jit() {
        // Entry at 0x0010_0000 calls a helper at 0x0020_1000 that sits inside a
        // trailing filesz=0 BSS segment (0x0020_0000..0x0020_2000). The helper
        // reads an initialized word from scratchpad 0x7000_0000, adds a zeroed
        // BSS word at 0x7000_0004, writes the sum to 0x0020_0000, and returns.
        let entry = 0x0010_0000u32;
        let helper = 0x0020_1000u32;
        let jal = |target: u32| -> u32 { (3u32 << 26) | ((target >> 2) & 0x03FF_FFFF) };
        let lw = |rt: u32, rs: u32, imm: i16| -> u32 {
            (0x23u32 << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
        };
        let jr = |rs: u32| -> u32 { (rs << 21) | 8 };

        let main_code = encode_words(&[
            jal(helper),   // 00: call helper inside overlapped RAM segment
            0,             // 04: nop
            beq(0, 0, -1), // 08: spin
            0,             // 0C: nop
        ]);
        let helper_code = encode_words(&[
            lui(8, 0x7000),  // $t0 = 0x7000_0000 (scratchpad)
            lw(9, 8, 0),     // $t1 = [0x7000_0000] (initialized = 0x1234_5678)
            lw(10, 8, 4),    // $t2 = [0x7000_0004] (BSS = 0)
            addu(11, 9, 10), // $t3 = $t1 + $t2
            lui(12, 0x0020), // $t4 = 0x0020_0000
            sw(11, 12, 0),   // [0x0020_0000] = $t3
            jr(31),          // return
            0,               // nop
        ]);
        let spr_init = 0x1234_5678u32.to_le_bytes();
        let elf = elf::build_test_elf(
            entry,
            &[
                (entry, &main_code, main_code.len() as u32),
                (helper, &helper_code, helper_code.len() as u32),
                (0x0020_0000, &[], 0x2000),
                (0x7000_0000, &spr_init, 0x100),
            ],
        );

        for mode in [CpuMode::Interpreter, CpuMode::Jit] {
            let mut m = Machine::new(PowerOn { ram_fill: 0xAA, seed: 0 }, false);
            m.set_cpu_mode(mode);
            m.load_elf_with_options(&elf, PowerOn { ram_fill: 0xAA, seed: 0 }, DEFAULT_SIDELOAD_SP)
                .expect("ELF with scratchpad + overlapping BSS loads");
            let summary = m.run_until_pc(entry + 8, 1, Some(10_000));
            assert_eq!(summary.stop, StopReason::ReachedPc, "mode={mode:?}");
            assert_eq!(m.ee.gpr[9].lo_u32(), 0x1234_5678, "mode={mode:?}");
            assert_eq!(m.ee.gpr[10].lo_u32(), 0, "mode={mode:?}");
            assert_eq!(
                u32::from_le_bytes(m.ram()[0x0020_0000..0x0020_0004].try_into().unwrap()),
                0x1234_5678,
                "mode={mode:?}"
            );
            assert_eq!(
                u32::from_le_bytes(m.ram()[0x0020_0004..0x0020_0008].try_into().unwrap()),
                0,
                "surrounding BSS zeroed, mode={mode:?}"
            );
        }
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

    #[test]
    fn ee_dmac_path3_renders_a_sprite_in_gs_and_reads_back_rgba_pixels() {
        let mut m = Machine::new(PowerOn::default(), false);
        m.iop_active = false;

        // Build an A+D GIFtag (NLOOP=9, EOP=1, FLG=PACKED, NREGS=1, REGS=0xE)
        // followed by 9 (value, addr) quadwords drawing a 4x4 red sprite at (0,0)-(4,4).
        let ad_tag: u128 = 9u128 | (1u128 << 15) | (1u128 << 60) | (0xEu128 << 64);
        let ad = |addr: u64, val: u64| -> u128 { u128::from(val) | (u128::from(addr) << 64) };
        let packet: [u128; 10] = [
            ad_tag,
            // FRAME_1 (0x4C): FBP=0, FBW=1 (64 px), PSM=PSMCT32 (0), FBMSK=0
            ad(0x4C, 1u64 << 16),
            // ZBUF_1 (0x4E): ZBP=10, PSMZ32 (0), ZMSK=1 (disable Z writes)
            ad(0x4E, 10u64 | (1u64 << 32)),
            // TEST_1 (0x47): ZTE=1, ZTST=ALWAYS (1)
            ad(0x47, (1u64 << 16) | (1u64 << 17)),
            // SCISSOR_1 (0x40): X0=0, X1=63, Y0=0, Y1=63
            ad(0x40, (63u64 << 16) | (63u64 << 48)),
            // XYOFFSET_1 (0x18): OFX=0, OFY=0
            ad(0x18, 0),
            // PRIM (0x00): Sprite (6)
            ad(0x00, 6),
            // RGBAQ (0x01): R=0xFF, G=0x22, B=0x44, A=0x80
            ad(0x01, 0x8044_22FF),
            // XYZ2 (0x05): (0, 0) in 12.4 fixed-point
            ad(0x05, 0),
            // XYZ2 (0x05): (4, 4) in 12.4 fixed-point
            ad(0x05, (4u64 << 4) | ((4u64 << 4) << 16)),
        ];
        for (i, &qw) in packet.iter().enumerate() {
            m.write128(0x1000 + (i as u32) * 16, qw, 0);
        }

        // Enable DMAC and start GIF channel (channel 2, 1000A000h) in normal mode.
        m.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
        m.write32(0x1000_A010, 0x1000, 0);
        m.write32(0x1000_A020, packet.len() as u32, 0);
        m.write32(0x1000_A000, dmac::CHCR_STR, 0);

        m.run_until(200, |_ee, _view, _now| 1);
        m.catch_up_all(200);

        let circuit = ps2_gs::DisplayCircuit {
            fbp_pages: 0,
            fbw_blocks: 1,
            psm: ps2_gs::vram::Psm::Ct32,
            dbx: 0,
            dby: 0,
            width: 8,
            height: 8,
        };
        let mut rgba = [0u8; 8 * 8 * 4];
        let written = m.readout_picture(circuit, &mut rgba);
        assert_eq!(written, rgba.len());
        // Pixel (2, 2) inside sprite is (0xFF, 0x22, 0x44, 0xFF).
        let inside = (2 * 8 + 2) * 4;
        assert_eq!(&rgba[inside..inside + 4], &[0xFF, 0x22, 0x44, 0xFF]);
        // Pixel (6, 6) outside sprite remains black with opaque alpha.
        let outside = (6 * 8 + 6) * 4;
        assert_eq!(&rgba[outside..outside + 4], &[0x00, 0x00, 0x00, 0xFF]);
    }

    #[test]
    fn ee_and_iop_exchange_messages_through_sif_mailboxes_and_iop_rom() {
        let mut m = Machine::new(PowerOn::default(), false);
        m.set_slice_cycles(64);

        // Place a small MIPS I program at BIOS ROM offset 0 (physical 0x1FC0_0000,
        // IOP reset vector 0xBFC0_0000):
        //   $t0 = 0xBD00_0000 (SIF IOP base, uncached kseg1)
        //   $t1 = [0xBD00_0000] (read MSCOM)
        //   $t1 = $t1 + 1
        //   [0xBD00_0010] = $t1 (write SMCOM)
        //   $t2 = 0x0001_0000
        //   [0xBD00_0030] = $t2 (set SMFLG)
        //   loop: b loop; nop
        let lw = |rt: u32, base: u32, off: i16| -> u32 {
            (35 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
        };
        let iop_prog = encode_words(&[
            lui(8, 0xBD00),  // $t0 = 0xBD00_0000
            lw(9, 8, 0x00),  // $t1 = MSCOM
            0,               // load delay nop
            addiu(9, 9, 1),  // $t1 += 1
            sw(9, 8, 0x10),  // SMCOM = $t1
            lui(10, 0x0001), // $t2 = 0x0001_0000
            sw(10, 8, 0x30), // SMFLG = 0x0001_0000
            beq(0, 0, -1),   // spin
            0,               // delay slot nop
        ]);
        m.bus.load_rom(&iop_prog);

        // EE writes MSCOM = 0x1234_5678 at cycle 0.
        m.write32(0x1000_F200, 0x1234_5678, 0);

        // Advance long enough for IOP (8:1 clock ratio) to execute the ROM program.
        m.run_until(512, |_ee, _view, _now| 1);

        // EE reads SMCOM (0x1000_F210) and SMFLG (0x1000_F230).
        let (smcom, _) = m.read32(0x1000_F210, 512);
        let (smflg, _) = m.read32(0x1000_F230, 512);
        assert_eq!(smcom, 0x1234_5679);
        assert_eq!(smflg, 0x0001_0000);
    }

    #[test]
    fn ee_vif1_direct_delivers_path2_packet_to_gs_and_spu2_produces_samples() {
        let mut m = Machine::new(PowerOn::default(), false);
        m.iop_active = false;

        // VIF1 command word: NOP, NOP, NOP, DIRECT (0x50) with IMM=8 quadwords.
        let vif_hdr: u128 = u128::from(0x5000_0008u32) << 96;
        let ad_tag: u128 = 7u128 | (1u128 << 15) | (1u128 << 60) | (0xEu128 << 64);
        let ad = |addr: u64, val: u64| -> u128 { u128::from(val) | (u128::from(addr) << 64) };
        let packet: [u128; 9] = [
            vif_hdr,
            ad_tag,
            ad(0x4C, 1u64 << 16),           // FRAME_1: FBP=0, FBW=1, PSMCT32
            ad(0x4E, 10u64 | (1u64 << 32)), // ZBUF_1: ZBP=10, ZMSK=1
            ad(0x47, (1u64 << 16) | (1u64 << 17)), // TEST_1: ZTE=1, ZTST=ALWAYS
            ad(0x40, (63u64 << 16) | (63u64 << 48)), // SCISSOR_1: 64x64
            ad(0x00, 0),                    // PRIM: Point (0)
            ad(0x01, 0x8011_9933),          // RGBAQ: R=0x33, G=0x99, B=0x11
            ad(0x05, (3u64 << 4) | ((5u64 << 4) << 16)), // XYZ2: (3, 5)
        ];
        for (i, &qw) in packet.iter().enumerate() {
            m.write128(0x2000 + (i as u32) * 16, qw, 0);
        }

        // Start EE DMAC channel 1 (VIF1, 10009000h) in normal mode, DIR=1 (RAM -> VIF1).
        m.write32(0x1000_E000, dmac::D_CTRL_DMAE, 0);
        m.write32(0x1000_9010, 0x2000, 0);
        m.write32(0x1000_9020, packet.len() as u32, 0);
        m.write32(0x1000_9000, dmac::CHCR_STR | dmac::CHCR_DIR, 0);

        // Run past 2 SPU2 48 kHz sample periods (2 * 6144 = 12288 EE cycles).
        m.run_until(12_300, |_ee, _view, _now| 1);
        m.catch_up_all(12_300);

        let circuit = ps2_gs::DisplayCircuit {
            fbp_pages: 0,
            fbw_blocks: 1,
            psm: ps2_gs::vram::Psm::Ct32,
            dbx: 0,
            dby: 0,
            width: 8,
            height: 8,
        };
        let mut rgba = [0u8; 8 * 8 * 4];
        assert_eq!(m.readout_picture(circuit, &mut rgba), rgba.len());
        let px = (5 * 8 + 3) * 4;
        assert_eq!(&rgba[px..px + 4], &[0x33, 0x99, 0x11, 0xFF]);

        let mut audio = [0i16; 16];
        let samples = m.drain_sound(&mut audio);
        assert!(samples >= 4, "expected at least 2 stereo sample frames, got {samples}");
    }

    #[test]
    fn ps2_bios_boots_ee_and_iop_to_sif_sync_and_launcher() {
        let bios = ps2_bios::build();
        let mut m = Machine::new(PowerOn::default(), false);
        assert_eq!(m.ee.pc, ps2_bios::RESET_VECTOR);

        // Run both EE (R5900) and IOP (R3000A) from BFC0_0000h through IOPBOOT,
        // SYSMEM, LOADCORE, all 14 boot-resident IRXs, EESYNC post-boot callback,
        // and EE SIF sync into the minimal launcher wait loop.
        let summary = m.run_until_pc(bios.ee_kernel.launcher_wait_addr, 1, Some(15_000_000));
        assert_eq!(
            summary.stop,
            StopReason::ReachedPc,
            "EE stopped at 0x{:08X} (iop_pc=0x{:08X}, smflg=0x{:08X})",
            summary.pc,
            m.iop.cpu.pc,
            m.sif.smflg,
        );
        assert_eq!(m.ee.cop0.status & (status::BEV | status::DEV | status::ERL | status::EXL), 0);

        // Verify SIF boot flags and SMCOM set by EE and IOP (`SIFMAN`, `SIFCMD`, `EESYNC`).
        let (msflg, _) = m.read32(0x1000_F220, m.now);
        let (smflg, _) = m.read32(0x1000_F230, m.now);
        let (smcom, _) = m.read32(0x1000_F210, m.now);
        assert_eq!(msflg & 0x0003_0000, 0x0003_0000, "EE MSFLG = 0x{msflg:08X}");
        assert_eq!(smflg & 0x0007_0000, 0x0007_0000, "IOP SMFLG = 0x{smflg:08X}");
        assert_eq!(smcom, ps2_bios::iop_state::IOP_SIF1_RECV_ADDR);

        // Verify EENULL idle stub at 0008_1FC0h and reserved patch regions untouched.
        let (null_word, _) = m.read32(ps2_bios::ee_kernel::EE_NULL_PHYS, m.now);
        assert_eq!(null_word, 0x1000_FFFF);
        assert_eq!(m.bus.ram[0x0007_6000], 0);
        assert_eq!(m.bus.ram[0x0008_2000], 0);

        // Verify IOP cleared BEV and EXCEPMAN installed `j dispatch` at 0040h and 0080h.
        assert_eq!(m.iop.cpu.cop0.sr & (1 << 22), 0);
        assert_eq!(m.iop.read_ram32(0x0040) >> 26, 0x02, "EXCEPMAN J at 0040h");
        assert_eq!(m.iop.read_ram32(0x0080) >> 26, 0x02, "EXCEPMAN J at 0080h");

        // Walk LOADCORE export list in IOP RAM and verify core resident libraries registered.
        let mut exp_names = Vec::new();
        let mut cur = m.iop.read_ram32(ps2_bios::iop_state::STATE_LC_EXPORT_HEAD as u32);
        while cur != 0 && exp_names.len() < 32 {
            assert_eq!(m.iop.read_ram32(cur), ps2_bios::irx::EXPORT_MAGIC);
            let off = (cur as usize + 12) & (IOP_RAM_LEN - 1);
            let raw = &m.iop.ram[off..off + 8];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(8);
            exp_names.push(String::from_utf8_lossy(&raw[..end]).into_owned());
            cur = m.iop.read_ram32(cur + 4);
        }
        for name in [
            "sysmem", "loadcore", "excepman", "intrman", "dmacman", "timrman", "ioman", "modload",
            "sifman", "sifcmd",
        ] {
            assert!(
                exp_names.iter().any(|n| n == name),
                "missing export `{name}` in {exp_names:?}"
            );
        }

        // Walk SIFCMD RPC server list and verify LOADFILE + FILEIO servers registered.
        let mut sids = Vec::new();
        let mut srv = m.iop.read_ram32(ps2_bios::iop_state::STATE_SIF_RPC_HEAD as u32);
        while srv != 0 && sids.len() < 32 {
            sids.push(m.iop.read_ram32(srv));
            srv = m.iop.read_ram32(srv + 0x3C);
        }
        assert!(sids.contains(&ps2_bios::sif_rpc::SID_LOADFILE));
        assert!(sids.contains(&ps2_bios::sif_rpc::SID_FILEIO_80000001));
        assert!(sids.contains(&ps2_bios::sif_rpc::SID_FILEIO_80000003));
    }

    /// Helper: locates a registered IOP export function address by library name and index.
    fn find_iop_export(iop: &ps2_iop::Iop, lib_name: &str, export_idx: u32) -> u32 {
        let mut cur = iop.read_ram32(ps2_bios::iop_state::STATE_LC_EXPORT_HEAD as u32);
        let mut hops = 0;
        while cur != 0 && hops < 64 {
            let off = (cur as usize + 12) & (IOP_RAM_LEN - 1);
            let raw = &iop.ram[off..off + 8];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(8);
            if &raw[..end] == lib_name.as_bytes() {
                return iop.read_ram32(cur + 20 + export_idx * 4);
            }
            cur = iop.read_ram32(cur + 4);
            hops += 1;
        }
        panic!("IOP export `{lib_name}`[{export_idx:#x}] not registered");
    }

    #[test]
    fn ps2_bios_dynamic_irx_load_relocation_and_import_linking_on_iop() {
        use ps2_bios::irx::{
            EXPORT_NAME_LOADCORE, EXPORT_NAME_MODLOAD, EXPORT_NAME_SYSMEM, EXPORT_NAME_TIMRMAN,
            IrxBuilder,
        };
        use ps2_bios::mips::{Assembler, reg};

        let bios = ps2_bios::build();
        let mut m = Machine::new(PowerOn::default(), false);
        let summary = m.run_until_pc(bios.ee_kernel.launcher_wait_addr, 1, Some(15_000_000));
        assert_eq!(summary.stop, StopReason::ReachedPc);

        // Build a custom relocatable ELF32 MIPS I IRX exercising R_MIPS_32,
        // R_MIPS_26, R_MIPS_HI16/LO16, export registration, and import-stub linking.
        let mut b = IrxBuilder::new();
        let lbl_start = b.asm.new_label();
        let lbl_helper = b.asm.new_label();
        let lbl_magic = b.asm.new_label();

        let exp_tbl = b.emit_export_table("custmod", 0x0101, &[Some(lbl_start), Some(lbl_helper)]);
        let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x06]);
        let imp_query_mem = sm_stubs[0];
        let tm_stubs = b.emit_import_table(EXPORT_NAME_TIMRMAN, 0x0101, &[0x10]);
        let imp_tmr_irq = tm_stubs[0];
        let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
        let imp_reg_lib = lc_stubs[0];

        b.asm.bind(lbl_start);
        b.asm.addiu(reg::SP, reg::SP, -16);
        b.asm.sw(reg::RA, reg::SP, 0);
        // 1. Call linked SYSMEM::QueryMemSize -> store at IOP 0x0010_0000.
        b.jal_reloc(imp_query_mem);
        b.asm.nop();
        b.asm.li32(reg::T0, 0x0010_0000);
        b.asm.sw(reg::V0, reg::T0, 0);
        // 2. Call linked TIMEMANI::GetTimerIrqCode(4) -> store at IOP 0x0010_0004 (15).
        b.asm.addiu(reg::A0, reg::ZERO, 4);
        b.jal_reloc(imp_tmr_irq);
        b.asm.nop();
        b.asm.li32(reg::T0, 0x0010_0000);
        b.asm.sw(reg::V0, reg::T0, 4);
        // 3. Call relocated local helper reading `lbl_magic` via R_MIPS_HI16/LO16.
        b.jal_reloc(lbl_helper);
        b.asm.nop();
        b.asm.li32(reg::T0, 0x0010_0000);
        b.asm.sw(reg::V0, reg::T0, 8);
        // 4. Register own `"custmod"` export table via linked LOADCORE export 06h.
        b.la_reloc(reg::A0, exp_tbl);
        b.jal_reloc(imp_reg_lib);
        b.asm.nop();
        b.asm.mov(reg::V0, reg::ZERO);
        b.asm.lw(reg::RA, reg::SP, 0);
        b.asm.addiu(reg::SP, reg::SP, 16);
        b.asm.jr(reg::RA);
        b.asm.nop();

        b.asm.bind(lbl_helper);
        b.la_reloc(reg::T0, lbl_magic);
        b.asm.lw(reg::V0, reg::T0, 0);
        b.asm.nop();
        b.asm.jr(reg::RA);
        b.asm.nop();

        b.asm.bind(lbl_magic);
        b.asm.emit(0xC0DE_51A2);

        let custom_elf = b.finish_elf(lbl_start);
        let elf_addr = 0x0012_0000u32;
        m.iop.ram[elf_addr as usize..elf_addr as usize + custom_elf.len()]
            .copy_from_slice(&custom_elf);

        // Run a tiny IOP caller stub at 0x0011_0000 invoking MODLOAD::LoadModuleBuffer
        // (0Ah) and MODLOAD::StartModule (08h), then writing done marker at 0x0010_000C.
        let load_buf_fn = find_iop_export(&m.iop, EXPORT_NAME_MODLOAD, 0x0A);
        let start_mod_fn = find_iop_export(&m.iop, EXPORT_NAME_MODLOAD, 0x08);
        let stub_addr = 0x0011_0000u32;
        let mut s = Assembler::new(stub_addr);
        s.li32(reg::A0, elf_addr);
        s.jal_abs(load_buf_fn);
        s.nop();
        s.mov(reg::A0, reg::V0);
        s.mov(reg::A1, reg::ZERO);
        s.mov(reg::A2, reg::ZERO);
        s.mov(reg::A3, reg::ZERO);
        s.jal_abs(start_mod_fn);
        s.nop();
        s.li32(reg::T0, 0x0010_0000);
        s.sw(reg::V0, reg::T0, 12); // mod_id (> 0)
        let spin = s.here();
        s.beq(reg::ZERO, reg::ZERO, spin);
        s.nop();
        let stub_bytes = s.finish();
        m.iop.ram[stub_addr as usize..stub_addr as usize + stub_bytes.len()]
            .copy_from_slice(&stub_bytes);
        m.iop.cpu.set_pc(stub_addr);

        m.run_ee_until(m.now + 200_000);

        assert_eq!(m.iop.read_ram32(0x0010_0000), 0x0020_0000, "SYSMEM::QueryMemSize");
        assert_eq!(m.iop.read_ram32(0x0010_0004), 15, "TIMEMANI::GetTimerIrqCode(4)");
        assert_eq!(m.iop.read_ram32(0x0010_0008), 0xC0DE_51A2, "relocated HI16/LO16 data");
        assert!(m.iop.read_ram32(0x0010_000C) >= 1, "MODLOAD assigned positive module ID");
        assert_ne!(find_iop_export(&m.iop, "custmod", 1), 0, "custmod registered in LOADCORE");
    }

    /// Emits EE R5900 code to send `len` `SifDmaTransfer` entries at `sdd_addr`
    /// via syscall `77h` (`SifSetDma`) and wait until `76h` (`SifDmaStat`) < 0.
    fn emit_ee_sif_send_and_wait(p: &mut ps2_bios::mips::Assembler, sdd_addr: u32, len: i16) {
        use ps2_bios::mips::reg;
        p.li32(reg::A0, sdd_addr);
        p.addiu(reg::A1, reg::ZERO, len);
        p.addiu(reg::V1, reg::ZERO, 0x77);
        p.syscall();
        p.mov(reg::S7, reg::V0);
        let wait_tx = p.here();
        p.mov(reg::A0, reg::S7);
        p.addiu(reg::V1, reg::ZERO, 0x76);
        p.syscall();
        p.bgez(reg::V0, wait_tx);
        p.nop();
    }

    /// Emits EE R5900 code to arm SIF0 (`78h`), clear `D_STAT` bit 5, run
    /// `emit_tx`, and poll `D_STAT` bit 5 until the IOP's SIF0 reply lands.
    fn emit_ee_sif_rpc_roundtrip(p: &mut ps2_bios::mips::Assembler, sdd_addr: u32, len: i16) {
        use ps2_bios::mips::reg;
        // Clear D_STAT bit 5 (W1C) and arm SIF0 destination chain (`78h`).
        p.li32(reg::T0, 0xB000_E010);
        p.addiu(reg::T1, reg::ZERO, 1 << 5);
        p.sw(reg::T1, reg::T0, 0);
        p.addiu(reg::V1, reg::ZERO, 0x78);
        p.syscall();
        emit_ee_sif_send_and_wait(p, sdd_addr, len);
        // Wait for D_STAT bit 5 (SIF0 completion from IOP REND).
        let wait_rx = p.here();
        p.li32(reg::T0, 0xB000_E010);
        p.lw(reg::T1, reg::T0, 0);
        p.andi(reg::T1, reg::T1, 1 << 5);
        p.beq(reg::T1, reg::ZERO, wait_rx);
        p.nop();
        p.sw(reg::T1, reg::T0, 0);
    }

    #[test]
    fn ps2_bios_sif_rpc_bind_call_and_rend_end_to_end() {
        use ps2_bios::mips::{Assembler, reg};
        use ps2_bios::sif_rpc::{
            SID_LOADFILE, SIF_CMD_RPC_BIND, SIF_CMD_RPC_CALL, SIF_CMD_RPC_END, SifDmaTransfer,
            SifRpcBindPkt, SifRpcCallPkt, SifRpcRendPkt, encode_init_pkt, encode_sreg_pkt,
        };

        let bios = ps2_bios::build();
        let mut m = Machine::new(PowerOn::default(), false);
        let summary = m.run_until_pc(bios.ee_kernel.launcher_wait_addr, 1, Some(15_000_000));
        assert_eq!(summary.stop, StopReason::ReachedPc);

        let iop_recv = m.read32(0x1000_F210, m.now).0; // SMCOM = 0x0000_3000
        assert_eq!(iop_recv, ps2_bios::iop_state::IOP_SIF1_RECV_ADDR);

        let entry = 0x0010_0000u32;
        let ee_rx_rend = 0x0021_0000u32;
        let ee_rx_reply = 0x0022_0000u32;
        let pkt_init_addr = 0x0020_0000u32;
        let pkt_sreg_addr = 0x0020_0040u32;
        let pkt_bind_addr = 0x0020_0080u32;
        let pkt_call1_addr = 0x0020_0100u32;
        let pkt_call2_addr = 0x0020_0180u32;
        let payload1_addr = 0x0020_0200u32;
        let payload2_addr = 0x0020_0240u32;
        let sdd_init_addr = 0x0020_0300u32;
        let sdd_sreg_addr = 0x0020_0320u32;
        let sdd_bind_addr = 0x0020_0340u32;
        let sdd_call1_addr = 0x0020_0360u32;
        let sdd_call2_addr = 0x0020_03A0u32;

        let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
            let a = addr as usize;
            ram[a..a + bytes.len()].copy_from_slice(bytes);
        };

        // Pre-build static SIF CMD / RPC packets in EE user RAM.
        wr(&mut m.bus.ram, pkt_init_addr, &encode_init_pkt(0, ee_rx_rend));
        wr(&mut m.bus.ram, pkt_sreg_addr, &encode_sreg_pkt(3, 0x1234_5678));
        wr(
            &mut m.bus.ram,
            pkt_bind_addr,
            &SifRpcBindPkt {
                rec_id: 1,
                pkt_addr: pkt_bind_addr,
                rpc_id: 10,
                client: 0x0018_0000,
                sid: SID_LOADFILE,
            }
            .to_bytes(),
        );
        // Payload 1 for LOADFILE fno=2 (SifIopSetAddr): write 0xBEEF_CAFE to IOP 0x0010_0100.
        wr(&mut m.bus.ram, payload1_addr, &0x0010_0100u32.to_le_bytes());
        wr(&mut m.bus.ram, payload1_addr + 4, &0xBEEF_CAFEu32.to_le_bytes());
        // Payload 2 for LOADFILE fno=3 (SifIopGetAddr): read IOP 0x0010_0100 back to EE.
        wr(&mut m.bus.ram, payload2_addr, &0x0010_0100u32.to_le_bytes());

        wr(
            &mut m.bus.ram,
            pkt_call1_addr,
            &SifRpcCallPkt {
                rec_id: 2,
                pkt_addr: pkt_call1_addr,
                rpc_id: 11,
                client: 0x0018_0000,
                rpc_number: 2,
                send_size: 16,
                receive: ee_rx_reply,
                recv_size: 16,
                rmode: 0,
                server: 0, // filled at runtime from BIND REND!
            }
            .to_bytes(),
        );
        wr(
            &mut m.bus.ram,
            pkt_call2_addr,
            &SifRpcCallPkt {
                rec_id: 3,
                pkt_addr: pkt_call2_addr,
                rpc_id: 12,
                client: 0x0018_0000,
                rpc_number: 3,
                send_size: 16,
                receive: ee_rx_reply,
                recv_size: 16,
                rmode: 0,
                server: 0, // filled at runtime from BIND REND!
            }
            .to_bytes(),
        );

        // SifDmaTransfer descriptors (call1/call2 dest[0] filled at runtime from REND.buff).
        wr(
            &mut m.bus.ram,
            sdd_init_addr,
            &SifDmaTransfer { src: pkt_init_addr, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
        );
        wr(
            &mut m.bus.ram,
            sdd_sreg_addr,
            &SifDmaTransfer { src: pkt_sreg_addr, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
        );
        wr(
            &mut m.bus.ram,
            sdd_bind_addr,
            &SifDmaTransfer { src: pkt_bind_addr, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
        );
        wr(
            &mut m.bus.ram,
            sdd_call1_addr,
            &SifDmaTransfer { src: payload1_addr, dest: 0, size: 16, attr: 0 }.to_bytes(),
        );
        wr(
            &mut m.bus.ram,
            sdd_call1_addr + 16,
            &SifDmaTransfer { src: pkt_call1_addr, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
        );
        wr(
            &mut m.bus.ram,
            sdd_call2_addr,
            &SifDmaTransfer { src: payload2_addr, dest: 0, size: 16, attr: 0 }.to_bytes(),
        );
        wr(
            &mut m.bus.ram,
            sdd_call2_addr + 16,
            &SifDmaTransfer { src: pkt_call2_addr, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
        );

        // Assemble EE program running INIT -> SET_SREG -> BIND -> CALL(SetAddr) -> CALL(GetAddr).
        let mut p = Assembler::new(entry);
        // 1. SIFCMD_INIT(opt=0, ee_rx_rend) and SET_SREG(3, 0x1234_5678).
        emit_ee_sif_send_and_wait(&mut p, sdd_init_addr, 1);
        // Short delay so IOP processes INIT before SREG overwrites the receive buffer.
        p.li32(reg::T0, 2_000);
        let d1 = p.here();
        p.addiu(reg::T0, reg::T0, -1);
        p.bne(reg::T0, reg::ZERO, d1);
        p.nop();
        emit_ee_sif_send_and_wait(&mut p, sdd_sreg_addr, 1);
        p.li32(reg::T0, 2_000);
        let d2 = p.here();
        p.addiu(reg::T0, reg::T0, -1);
        p.bne(reg::T0, reg::ZERO, d2);
        p.nop();

        // 2. BIND LOADFILE (80000006h) and capture `server` (+36) and `buff` (+40) from REND!
        emit_ee_sif_rpc_roundtrip(&mut p, sdd_bind_addr, 1);
        p.li32(reg::T0, ee_rx_rend | 0x2000_0000); // uncached view of DMA-written REND
        p.lw(reg::S0, reg::T0, 36); // bound server ptr
        p.lw(reg::S1, reg::T0, 40); // server IOP buff ptr
        // Save BIND REND trigger_cid (+32) at 0x0023_0000 for assertion.
        p.lw(reg::T1, reg::T0, 32);
        p.li32(reg::T2, 0x2023_0000);
        p.sw(reg::T1, reg::T2, 0);
        p.sw(reg::S0, reg::T2, 4);

        // Patch call1/call2 packets (`server` at +52) and sdd[0].dest (+4 = `buff`).
        p.li32(reg::T2, pkt_call1_addr | 0x2000_0000);
        p.sw(reg::S0, reg::T2, 52);
        p.li32(reg::T2, pkt_call2_addr | 0x2000_0000);
        p.sw(reg::S0, reg::T2, 52);
        p.li32(reg::T2, sdd_call1_addr | 0x2000_0000);
        p.sw(reg::S1, reg::T2, 4);
        p.li32(reg::T2, sdd_call2_addr | 0x2000_0000);
        p.sw(reg::S1, reg::T2, 4);

        // 3. CALL fno=2 (SifIopSetAddr) then CALL fno=3 (SifIopGetAddr).
        emit_ee_sif_rpc_roundtrip(&mut p, sdd_call1_addr, 2);
        emit_ee_sif_rpc_roundtrip(&mut p, sdd_call2_addr, 2);

        let done_pc = p.current_addr();
        let done_lbl = p.here();
        p.beq(reg::ZERO, reg::ZERO, done_lbl);
        p.nop();
        let prog_bytes = p.finish();

        m.bus.ram[entry as usize..entry as usize + prog_bytes.len()].copy_from_slice(&prog_bytes);
        m.ee.pc = entry;
        m.ee.next_pc = entry + 4;
        m.ee.gpr[29].set_lo_u64(0x01FF_FF00);

        let res = m.run_until_pc(done_pc, 1, Some(1_000_000));
        assert_eq!(res.stop, StopReason::ReachedPc, "EE stopped at 0x{:08X}", res.pc);

        // Verify SET_SREG[3] on IOP.
        assert_eq!(
            m.iop.read_ram32(ps2_bios::iop_state::STATE_SIF_SREG_BASE as u32 + 12),
            0x1234_5678
        );
        // Verify BIND REND.
        assert_eq!(m.read32(0x0023_0000, m.now).0, SIF_CMD_RPC_BIND);
        assert_ne!(m.read32(0x0023_0004, m.now).0, 0);
        // Verify final CALL REND landed at `ee_rx_rend`.
        let rend_raw: [u8; 48] =
            m.bus.ram[ee_rx_rend as usize..ee_rx_rend as usize + 48].try_into().unwrap();
        let rend = SifRpcRendPkt::from_bytes(&rend_raw);
        assert_eq!(rend.header.cid, SIF_CMD_RPC_END);
        assert_eq!(rend.trigger_cid, SIF_CMD_RPC_CALL);
        // Verify IOP RAM write and SIF0 reply readback to EE RAM!
        assert_eq!(m.iop.read_ram32(0x0010_0100), 0xBEEF_CAFE);
        assert_eq!(m.read32(ee_rx_reply, m.now).0, 0xBEEF_CAFE);
    }

    #[test]
    fn ps2_bios_rom0_modules_drive_real_sio2_cdvd_and_spu2_hardware() {
        use ps2_bios::irx::{
            EXPORT_NAME_CDVDMAN, EXPORT_NAME_LIBSD, EXPORT_NAME_MCMAN, IrxBuilder,
        };
        use ps2_bios::mips::{Assembler, reg};
        use ps2_bios::sif_rpc::{
            SID_CDVDFSV_DISKREADY, SID_CDVDFSV_INIT, SID_CDVDFSV_SCMD, SID_LOADFILE, SID_MCSERV,
            SID_PADMAN_0, SifDmaTransfer, SifRpcBindPkt, SifRpcCallPkt, encode_init_pkt,
        };

        let bios = ps2_bios::build();
        let mut m = Machine::new(PowerOn::default(), false);
        // Attach real DualShock 2 (with CROSS pressed) + 8 MB memory card with known page 1 data.
        m.sio2 = ps2_sio2::Sio2::with_default_devices();
        m.sio2.pads[0].input.buttons &= !ps2_sio2::pad::buttons::CROSS;
        let page1_off = ps2_sio2::memcard::RAW_PAGE_SIZE;
        m.sio2.memcard_data[0][page1_off..page1_off + 4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        // Configure real PS2 DVD disc metadata on `ps2-cdvd`.
        m.cdvd.set_disc_metadata(ps2_cdvd::disc_type::PS2_DVD, 256, 0, true);

        let summary = m.run_until_pc(bios.ee_kernel.boot_ready_addr, 1, Some(15_000_000));
        assert_eq!(summary.stop, StopReason::ReachedPc);
        let iop_recv = m.read32(0x1000_F210, m.now).0;

        // EE program:
        // 1. INIT SIFCMD (`ee_rx_rend = 0x0021_0000`).
        // 2. BIND LOADFILE (`80000006h`) and load all 7 `rom0:` modules by name:
        //    SIO2MAN, PADMAN, MCMAN, MCSERV, CDVDMAN, CDVDFSV, LIBSD.
        // 3. BIND & CALL PADMAN (`80000100h`) -> EE `0x0022_0000`.
        // 4. BIND & CALL MCSERV (`80000400h`) -> EE `0x0022_0040`.
        // 5. BIND & CALL CDVDFSV Init (`80000592h`), DiskReady (`8000059Ah`),
        //    and SCmd (`80000593h` `08h ReadClock`) -> EE `0x0022_0080`..`0x0022_0100`.
        let entry = 0x0010_0000u32;
        let ee_rx_rend = 0x0021_0000u32;
        let mut cursor = 0x0020_0000u32;
        fn alloc_ee(ram: &mut [u8], cursor: &mut u32, data: &[u8]) -> u32 {
            let addr = *cursor;
            ram[addr as usize..addr as usize + data.len()].copy_from_slice(data);
            *cursor = (addr + data.len() as u32 + 15) & !15;
            addr
        }

        let pkt_init = alloc_ee(&mut m.bus.ram, &mut cursor, &encode_init_pkt(0, ee_rx_rend));
        let sdd_init = alloc_ee(
            &mut m.bus.ram,
            &mut cursor,
            &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
        );

        let mut p = Assembler::new(entry);
        emit_ee_sif_send_and_wait(&mut p, sdd_init, 1);
        p.li32(reg::T0, 2_000);
        let d0 = p.here();
        p.addiu(reg::T0, reg::T0, -1);
        p.bne(reg::T0, reg::ZERO, d0);
        p.nop();

        // Helper: emits EE BIND for `sid` -> stores `(server, buff)` in `($s0, $s1)`.
        let emit_bind = |p: &mut Assembler, ram: &mut [u8], cursor: &mut u32, sid: u32| {
            let pkt = alloc_ee(
                ram,
                cursor,
                &SifRpcBindPkt { rec_id: 1, pkt_addr: 0, rpc_id: 1, client: 0x0018_0000, sid }
                    .to_bytes(),
            );
            let sdd = alloc_ee(
                ram,
                cursor,
                &SifDmaTransfer { src: pkt, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
            );
            emit_ee_sif_rpc_roundtrip(p, sdd, 1);
            p.li32(reg::T0, ee_rx_rend | 0x2000_0000);
            p.lw(reg::S0, reg::T0, 36);
            p.lw(reg::S1, reg::T0, 40);
        };

        // Helper: emits EE CALL to currently bound `($s0, $s1)` with `fno`,
        // `payload`, and `ee_dst` reply buffer (`recv_size`).
        let emit_call = |p: &mut Assembler,
                         ram: &mut [u8],
                         cursor: &mut u32,
                         fno: u32,
                         payload: &[u8],
                         ee_dst: u32,
                         recv_size: u32| {
            let mut pay_aligned = payload.to_vec();
            let sz = pay_aligned.len().div_ceil(16).max(1) * 16;
            pay_aligned.resize(sz, 0);
            let pay_addr = alloc_ee(ram, cursor, &pay_aligned);
            let call_pkt = alloc_ee(
                ram,
                cursor,
                &SifRpcCallPkt {
                    rec_id: 2,
                    pkt_addr: 0,
                    rpc_id: 2,
                    client: 0x0018_0000,
                    rpc_number: fno,
                    send_size: sz as u32,
                    receive: ee_dst,
                    recv_size,
                    rmode: 0,
                    server: 0,
                }
                .to_bytes(),
            );
            let mut sdd_bytes = [0u8; 32];
            sdd_bytes[0..16].copy_from_slice(
                &SifDmaTransfer { src: pay_addr, dest: 0, size: sz as u32, attr: 0 }.to_bytes(),
            );
            sdd_bytes[16..32].copy_from_slice(
                &SifDmaTransfer { src: call_pkt, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
            );
            let sdd = alloc_ee(ram, cursor, &sdd_bytes);
            // Patch server ptr (+52) and sdd[0].dest (+4 = buff).
            p.li32(reg::T2, call_pkt | 0x2000_0000);
            p.sw(reg::S0, reg::T2, 52);
            p.li32(reg::T2, sdd | 0x2000_0000);
            p.sw(reg::S1, reg::T2, 4);
            emit_ee_sif_rpc_roundtrip(p, sdd, 2);
        };

        // Load all 7 core `rom0:` modules via LOADFILE RPC (`80000006h`, fno=0).
        emit_bind(&mut p, &mut m.bus.ram, &mut cursor, SID_LOADFILE);
        for (i, path) in [
            b"rom0:SIO2MAN\0".as_slice(),
            b"rom0:PADMAN\0",
            b"rom0:MCMAN\0",
            b"rom0:MCSERV\0",
            b"rom0:CDVDMAN\0",
            b"rom0:CDVDFSV\0",
            b"rom0:LIBSD\0",
        ]
        .into_iter()
        .enumerate()
        {
            emit_call(
                &mut p,
                &mut m.bus.ram,
                &mut cursor,
                0,
                path,
                0x0023_0000 + (i as u32) * 16,
                16,
            );
        }

        // Call PADMAN (80000100h) on port 0.
        emit_bind(&mut p, &mut m.bus.ram, &mut cursor, SID_PADMAN_0);
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 0, &0u32.to_le_bytes(), 0x0022_0000, 16);

        // Call MCSERV (80000400h) on port 0, slot 0.
        emit_bind(&mut p, &mut m.bus.ram, &mut cursor, SID_MCSERV);
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 0, &[0u8; 8], 0x0022_0040, 16);

        // Call CDVDFSV Init (80000592h), DiskReady (8000059Ah), and SCmd (80000593h, 08h ReadClock).
        emit_bind(&mut p, &mut m.bus.ram, &mut cursor, SID_CDVDFSV_INIT);
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 0, &0u32.to_le_bytes(), 0x0022_0080, 16);

        emit_bind(&mut p, &mut m.bus.ram, &mut cursor, SID_CDVDFSV_DISKREADY);
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 0, &0u32.to_le_bytes(), 0x0022_00C0, 16);

        let mut scmd_req = [0u8; 16];
        scmd_req[0..4].copy_from_slice(&0x08u32.to_le_bytes()); // ReadClock S-command
        emit_bind(&mut p, &mut m.bus.ram, &mut cursor, SID_CDVDFSV_SCMD);
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 0, &scmd_req, 0x0022_0100, 32);

        let done_pc = p.current_addr();
        let done_lbl = p.here();
        p.beq(reg::ZERO, reg::ZERO, done_lbl);
        p.nop();
        let prog_bytes = p.finish();

        m.bus.ram[entry as usize..entry as usize + prog_bytes.len()].copy_from_slice(&prog_bytes);
        m.ee.pc = entry;
        m.ee.next_pc = entry + 4;
        m.ee.gpr[29].set_lo_u64(0x01FF_FF00);

        let res = m.run_until_pc(done_pc, 1, Some(3_000_000));
        assert_eq!(res.stop, StopReason::ReachedPc, "EE stopped at 0x{:08X}", res.pc);

        // 1. All 7 `rom0:` modules loaded with positive module IDs.
        for i in 0..7u32 {
            let mod_id = m.read32(0x0023_0000 + i * 16, m.now).0 as i32;
            assert!(mod_id >= 1, "rom0 module {i} failed to load: mod_id={mod_id}");
        }

        // 2. PADMAN returned live DualShock 2 state (`RECV1 = 0x1100`, `[0xFF, 0x41, 0x5A, buttons]`).
        assert_eq!(m.read32(0x0022_0000, m.now).0, ps2_sio2::RECV1_CONNECTED);
        let pad_w1 = m.read32(0x0022_0004, m.now).0.to_le_bytes();
        let pad_b4 = m.read32(0x0022_0008, m.now).0 as u8;
        assert_eq!(&pad_w1[0..3], &[0xFF, 0x41, 0x5A]);
        assert_eq!(u16::from_le_bytes([pad_w1[3], pad_b4]), !ps2_sio2::pad::buttons::CROSS);

        // 3. MCSERV -> MCMAN -> SIO2MAN detected our 8 MB PS2 memory card (`detect=0, type=2`).
        assert_eq!(m.read32(0x0022_0040, m.now).0, 0);
        assert_eq!(m.read32(0x0022_0044, m.now).0, 2);

        // 4. CDVDFSV -> CDVDMAN observed real `ps2-cdvd` PS2_DVD type, DiskReady=2, and RTC reply!
        assert_eq!(m.read32(0x0022_0080, m.now).0, 1);
        assert_eq!(m.read32(0x0022_0084, m.now).0, u32::from(ps2_cdvd::disc_type::PS2_DVD));
        assert_eq!(m.read32(0x0022_00C0, m.now).0, 2);
        assert_eq!(m.read32(0x0022_0100, m.now).0, 1);
        assert_eq!(m.bus.ram[0x0022_0110], 0x00, "ReadClock status byte 0 == 0");

        // 5. Now exercise IOP-side exported APIs of MCMAN (`12h McReadPage`),
        //    CDVDMAN (`09h sceCdGetToc` + `0Bh sceCdSync`), and LIBSD (`04h sceSdInit`,
        //    `07h sceSdSetSwitch`, `11h sceSdVoiceTrans`, `13h sceSdVoiceTransStatus`)
        //    through a dynamically loaded IOP IRX!
        let mut hb = IrxBuilder::new();
        let hb_start = hb.asm.new_label();
        let mc_stubs = hb.emit_import_table(EXPORT_NAME_MCMAN, 0x0101, &[0x12]);
        let imp_mc_read = mc_stubs[0];
        let cd_stubs = hb.emit_import_table(EXPORT_NAME_CDVDMAN, 0x0101, &[0x09, 0x0B]);
        let imp_cd_toc = cd_stubs[0];
        let imp_cd_sync = cd_stubs[1];
        let sd_stubs = hb.emit_import_table(EXPORT_NAME_LIBSD, 0x0101, &[0x04, 0x07, 0x11, 0x13]);
        let imp_sd_init = sd_stubs[0];
        let imp_sd_switch = sd_stubs[1];
        let imp_sd_vtrans = sd_stubs[2];
        let imp_sd_vstat = sd_stubs[3];

        hb.asm.bind(hb_start);
        hb.asm.addiu(reg::SP, reg::SP, -32);
        hb.asm.sw(reg::RA, reg::SP, 28);
        // MCMAN::McReadPage(0, 0, 1, 0x0013_0000)
        hb.asm.mov(reg::A0, reg::ZERO);
        hb.asm.mov(reg::A1, reg::ZERO);
        hb.asm.addiu(reg::A2, reg::ZERO, 1);
        hb.asm.li32(reg::A3, 0x0013_0000);
        hb.jal_reloc(imp_mc_read);
        hb.asm.nop();
        // CDVDMAN::sceCdGetToc(0x0013_1000) + sceCdSync(0)
        hb.asm.li32(reg::A0, 0x0013_1000);
        hb.jal_reloc(imp_cd_toc);
        hb.asm.nop();
        hb.asm.mov(reg::A0, reg::ZERO);
        hb.jal_reloc(imp_cd_sync);
        hb.asm.nop();
        // LIBSD::sceSdInit(0), sceSdSetSwitch(0 (Core0 KON), 0x0000_0005),
        // sceSdVoiceTrans(0, 0 (write), 0x0013_2000, 0x4000, 16) + wait.
        hb.asm.mov(reg::A0, reg::ZERO);
        hb.jal_reloc(imp_sd_init);
        hb.asm.nop();
        hb.asm.mov(reg::A0, reg::ZERO);
        hb.asm.addiu(reg::A1, reg::ZERO, 0x0005);
        hb.jal_reloc(imp_sd_switch);
        hb.asm.nop();
        hb.asm.mov(reg::A0, reg::ZERO); // chan 0 (Core 0)
        hb.asm.mov(reg::A1, reg::ZERO); // mode 0 (write)
        hb.asm.li32(reg::A2, 0x0013_2000); // IOP src
        hb.asm.li32(reg::A3, 0x0000_4000); // SPU2 byte addr 0x4000 (halfword 0x2000)
        hb.asm.addiu(reg::T0, reg::ZERO, 16);
        hb.asm.sw(reg::T0, reg::SP, 16);
        hb.jal_reloc(imp_sd_vtrans);
        hb.asm.nop();
        hb.asm.mov(reg::A0, reg::ZERO);
        hb.asm.addiu(reg::A1, reg::ZERO, 1); // blocking wait
        hb.jal_reloc(imp_sd_vstat);
        hb.asm.nop();
        // Mark completion at IOP 0x0013_3000.
        hb.asm.li32(reg::T0, 0x0013_3000);
        hb.asm.addiu(reg::T1, reg::ZERO, 1);
        hb.asm.sw(reg::T1, reg::T0, 0);
        hb.asm.mov(reg::V0, reg::ZERO);
        hb.asm.lw(reg::RA, reg::SP, 28);
        hb.asm.addiu(reg::SP, reg::SP, 32);
        hb.asm.jr(reg::RA);
        hb.asm.nop();

        let hw_irx = hb.finish_elf(hb_start);
        m.iop.ram[0x0014_0000..0x0014_0000 + hw_irx.len()].copy_from_slice(&hw_irx);
        // Seed 16 bytes of PCM data at IOP 0x0013_2000 for LIBSD DMA into SPU2 RAM.
        m.iop.write_ram32(0x0013_2000, 0x1122_3344);
        m.iop.write_ram32(0x0013_2004, 0x5566_7788);

        let load_buf_fn = find_iop_export(&m.iop, ps2_bios::irx::EXPORT_NAME_MODLOAD, 0x0A);
        let start_mod_fn = find_iop_export(&m.iop, ps2_bios::irx::EXPORT_NAME_MODLOAD, 0x08);
        let stub_addr = 0x0015_0000u32;
        let mut s = Assembler::new(stub_addr);
        s.li32(reg::A0, 0x0014_0000);
        s.jal_abs(load_buf_fn);
        s.nop();
        s.mov(reg::A0, reg::V0);
        s.mov(reg::A1, reg::ZERO);
        s.mov(reg::A2, reg::ZERO);
        s.mov(reg::A3, reg::ZERO);
        s.jal_abs(start_mod_fn);
        s.nop();
        let spin = s.here();
        s.beq(reg::ZERO, reg::ZERO, spin);
        s.nop();
        let stub_bytes = s.finish();
        m.iop.ram[stub_addr as usize..stub_addr as usize + stub_bytes.len()]
            .copy_from_slice(&stub_bytes);
        m.iop.cpu.set_pc(stub_addr);

        m.run_ee_until(m.now + 2_000_000);

        assert_eq!(
            m.iop.read_ram32(0x0013_3000),
            1,
            "IOP hardware-driver test IRX completed (iop_pc=0x{:08X})",
            m.iop.cpu.pc
        );
        // Verify MCMAN::McReadPage read page 1 from real `ps2-sio2` flash!
        assert_eq!(&m.iop.ram[0x0013_0000..0x0013_0004], &[0x11, 0x22, 0x33, 0x44]);
        // Verify CDVDMAN::sceCdGetToc transferred DVD TOC over real IOP DMA ch 3!
        assert_eq!(m.iop.ram[0x0013_1000], 0x04, "single-layer DVD TOC header byte");
        // Verify LIBSD wrote Core 0 KON and DMA'd PCM words into real `ps2-spu2` RAM at 0x4000!
        assert_eq!(m.spu2.cores[0].kon, 0x0000_0005);
        assert_eq!(u32::from_le_bytes(m.spu2.ram[0x4000..0x4004].try_into().unwrap()), 0x1122_3344);
        assert_eq!(u32::from_le_bytes(m.spu2.ram[0x4004..0x4008].try_into().unwrap()), 0x5566_7788);
    }

    #[test]
    fn ps2_bios_stage1_ee_syscalls_work_end_to_end() {
        use ps2_bios::mips::{Assembler, reg};

        let mut m = Machine::new(PowerOn::default(), false);
        let entry = 0x0010_0000u32;
        let out_base = 0x0020_0000u32;
        let vsync_flag_addr = 0x0020_0100u32;
        let vsync_csr_addr = 0x0020_0104u32;
        let custom_handler_addr = 0x0010_1000u32;

        // Custom patched syscall handler at 0x0010_1000: returns 0x1337.
        let mut custom = Assembler::new(custom_handler_addr);
        custom.li32(reg::V0, 0x1337);
        custom.jr(reg::RA);
        custom.nop();
        let custom_bytes = custom.finish();

        // Main R5900 test program calling Stage 1 syscalls and storing results.
        let mut p = Assembler::new(entry);
        p.li32(reg::S0, out_base);

        // 1. Syscall 7Fh (GetMemorySize -> 0x0200_0000)
        p.addiu(reg::V1, reg::ZERO, 0x7F);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x00);

        // 2. Negative syscall -7Fh (interrupt-context dispatch preserves $sp)
        p.mov(reg::S1, reg::SP);
        p.addiu(reg::V1, reg::ZERO, -0x7F);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x04);
        p.subu(reg::T0, reg::SP, reg::S1);
        p.sw(reg::T0, reg::S0, 0x08);

        // 3. Syscall 3Ch (stack=-1, size=0x10000 -> 0x01FF_ED60), 3Dh (heap=-1 -> 0x01FE_F000), 3Eh
        p.addiu(reg::A1, reg::ZERO, -1);
        p.li32(reg::A2, 0x0001_0000);
        p.addiu(reg::V1, reg::ZERO, 0x3C);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x0C);

        p.addiu(reg::A0, reg::ZERO, -1);
        p.addiu(reg::A1, reg::ZERO, -1);
        p.addiu(reg::V1, reg::ZERO, 0x3D);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x10);

        p.addiu(reg::V1, reg::ZERO, 0x3E);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x14);

        // 4. Syscalls 14h / 15h (INTC mask enable/disable + idempotent 0 return)
        p.addiu(reg::A0, reg::ZERO, 2); // VBlankStart
        p.addiu(reg::V1, reg::ZERO, 0x14);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x18); // 1 (changed)
        p.addiu(reg::A0, reg::ZERO, 2);
        p.addiu(reg::V1, reg::ZERO, 0x14);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x1C); // 0 (already enabled)
        p.addiu(reg::A0, reg::ZERO, 2);
        p.addiu(reg::V1, reg::ZERO, 0x15);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x20); // 1 (changed back)

        // 5. Syscalls 16h / 17h (DMAC D_STAT mask enable/disable)
        p.addiu(reg::A0, reg::ZERO, 5); // SIF0
        p.addiu(reg::V1, reg::ZERO, 0x16);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x24); // 1
        p.addiu(reg::A0, reg::ZERO, 5);
        p.addiu(reg::V1, reg::ZERO, 0x17);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x28); // 1

        // 6. Syscalls 70h / 71h (GS_IMR get/put) and 02h (GS SMODE2)
        p.li32(reg::A0, 0x0000_0F00);
        p.addiu(reg::V1, reg::ZERO, 0x71);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x2C); // previous IMR = 0
        p.addiu(reg::V1, reg::ZERO, 0x70);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x30); // current IMR = 0xF00

        p.addiu(reg::A0, reg::ZERO, 1); // interlaced = 1
        p.addiu(reg::A1, reg::ZERO, 2); // NTSC
        p.addiu(reg::A2, reg::ZERO, 1); // frame = 1
        p.addiu(reg::V1, reg::ZERO, 0x02);
        p.syscall();

        // 7. Syscall 78h (arm SIF0 chain: D5_QWC=0, D5_CHCR=0x184)
        p.addiu(reg::V1, reg::ZERO, 0x78);
        p.syscall();

        // 8. Syscall 64h (FlushCache modes 0, 1, 2, 3)
        for mode in 0..=3i16 {
            p.addiu(reg::A0, reg::ZERO, mode);
            p.addiu(reg::V1, reg::ZERO, 0x64);
            p.syscall();
        }

        // 9. Syscall 74h (patch syscall 5Ah -> custom_handler_addr) & call 5Ah
        p.addiu(reg::A0, reg::ZERO, 0x5A);
        p.li32(reg::A1, custom_handler_addr);
        p.addiu(reg::V1, reg::ZERO, 0x74);
        p.syscall();
        p.addiu(reg::V1, reg::ZERO, 0x5A);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x34); // 0x1337

        // 10. Unimplemented syscall 55h returns -1
        p.addiu(reg::V1, reg::ZERO, 0x55);
        p.syscall();
        p.sw(reg::V0, reg::S0, 0x38); // 0xFFFF_FFFF

        // 11. Syscall 01h (reset INTC + DMAC)
        p.addiu(reg::A0, reg::ZERO, 1);
        p.addiu(reg::V1, reg::ZERO, 0x01);
        p.syscall();

        // 12. Syscall 73h (register VSync flag & CSR pointers) + enable VBlankStart IRQ
        p.li32(reg::A0, vsync_flag_addr);
        p.li32(reg::A1, vsync_csr_addr);
        p.addiu(reg::V1, reg::ZERO, 0x73);
        p.syscall();
        p.addiu(reg::A0, reg::ZERO, 2);
        p.addiu(reg::V1, reg::ZERO, 0x14);
        p.syscall();

        let done_pc = p.current_addr();
        let done_lbl = p.here();
        p.beq(reg::ZERO, reg::ZERO, done_lbl);
        p.nop();
        let prog_bytes = p.finish();

        // Boot/install kernel, load our test program into user RAM, and run it.
        m.iop_active = false;
        m.install_builtin_ee_kernel(&[]);
        install_sideload_tlb(&mut m.ee.cop0);
        m.ee.cop0.status = status::CU0 | status::CU1 | status::CU2 | status::EDI;
        m.ee.pc = entry;
        m.ee.next_pc = entry + 4;
        m.ee.gpr[29].set_lo_u64(0x01FF_FF00);
        m.bus.ram[entry as usize..entry as usize + prog_bytes.len()].copy_from_slice(&prog_bytes);
        m.bus.ram[custom_handler_addr as usize..custom_handler_addr as usize + custom_bytes.len()]
            .copy_from_slice(&custom_bytes);

        let summary = m.run_until_pc(done_pc, 1, Some(100_000));
        assert_eq!(summary.stop, StopReason::ReachedPc, "stopped at 0x{:08X}", summary.pc);

        let rd = |m: &mut Machine, off: u32| m.read32(out_base + off, m.now).0;
        assert_eq!(rd(&mut m, 0x00), 0x0200_0000); // 7Fh
        assert_eq!(rd(&mut m, 0x04), 0x0200_0000); // -7Fh
        assert_eq!(rd(&mut m, 0x08), 0); // $sp unchanged
        assert_eq!(rd(&mut m, 0x0C), 0x01FF_ED60); // 3Ch (RDRAM_END - 0x1000 - 0x2A0)
        assert_eq!(rd(&mut m, 0x10), 0x01FE_F000); // 3Dh (RDRAM_END - 0x1000 - 0x10000)
        assert_eq!(rd(&mut m, 0x14), 0x01FE_F000); // 3Eh
        assert_eq!(rd(&mut m, 0x18), 1); // 14h first enable
        assert_eq!(rd(&mut m, 0x1C), 0); // 14h already enabled
        assert_eq!(rd(&mut m, 0x20), 1); // 15h disable
        assert_eq!(rd(&mut m, 0x24), 1); // 16h enable
        assert_eq!(rd(&mut m, 0x28), 1); // 17h disable
        assert_eq!(rd(&mut m, 0x2C), 0); // 71h previous GS_IMR
        assert_eq!(rd(&mut m, 0x30), 0x0000_0F00); // 70h current GS_IMR
        assert_eq!(rd(&mut m, 0x34), 0x1337); // 74h patched 5Ah
        assert_eq!(rd(&mut m, 0x38), 0xFFFF_FFFF); // unimplemented 55h

        // Hardware side effects of 02h and 78h.
        assert_eq!(m.read64(0x1200_0020, m.now).0 & 0b11, 0b11);
        assert_eq!(m.bus.channels[5].chcr, 0x0184);
        assert_eq!(m.bus.channels[5].qwc, 0);

        // Enable EE INT0 interrupts and raise VBlankStart to exercise 8000_0200h + 73h.
        m.ee.cop0.status |= status::IM_INT0 | status::EIE | status::IE;
        m.bus.intc_stat |= 1 << 2;
        m.run_ee_until(m.now + 200);
        assert_eq!(m.read32(vsync_flag_addr, m.now).0, 1);
    }

    #[test]
    fn step_ee_observed_records_data_reads_writes_and_excludes_fetches() {
        use ps2_bios::mips::{Assembler, reg};

        #[derive(Default)]
        struct Log {
            reads: Vec<(u32, u8)>,
            writes: Vec<(u32, u128, u8)>,
        }
        impl ps2_ee::StepObserver for Log {
            fn on_data_read(&mut self, phys: u32, bytes: u8) {
                self.reads.push((phys, bytes));
            }
            fn on_data_write(&mut self, phys: u32, value: u128, bytes: u8) {
                self.writes.push((phys, value, bytes));
            }
        }
        impl MachineObserver for Log {}

        let mut m = Machine::new(PowerOn::default(), false);
        m.iop_active = false;
        let entry = 0x0010_0000u32;
        let mut p = Assembler::new(entry);
        // Read word from ROM offset 0 (physical 0x1FC0_0000), write 64-bit to GS_IMR (0x1200_1010).
        p.li32(reg::T0, 0xBFC0_0000);
        p.lw(reg::T1, reg::T0, 0);
        p.li32(reg::T2, 0xB200_1010);
        p.li32(reg::T3, 0x0000_0A00);
        p.sd(reg::T3, reg::T2, 0);
        let bytes = p.finish();

        install_sideload_tlb(&mut m.ee.cop0);
        m.ee.cop0.status = status::CU0 | status::CU1 | status::CU2 | status::EDI;
        m.ee.pc = entry;
        m.ee.next_pc = entry + 4;
        m.bus.ram[entry as usize..entry as usize + bytes.len()].copy_from_slice(&bytes);

        let mut log = Log::default();
        for _ in 0..8 {
            let _ = m.step_ee_observed(&mut log);
        }
        assert_eq!(log.reads, vec![(0x1FC0_0000, 4)], "only data read recorded, never fetches");
        assert_eq!(log.writes, vec![(0x1200_1010, 0x0000_0A00, 8)]);
    }

    #[test]
    fn load_elf_with_bios_boots_bios_and_syscall_exit_stops_with_exited() {
        use ps2_bios::mips::{Assembler, reg};

        let entry = 0x0010_0000u32;
        let mut p = Assembler::new(entry);
        // Call SYSCALL 7Fh (GetMemorySize -> 0x0200_0000) and record result at 0x0020_0000.
        p.addiu(reg::V1, reg::ZERO, 0x7F);
        p.syscall();
        p.li32(reg::T0, 0x0020_0000);
        p.sw(reg::V0, reg::T0, 0);
        // Call SYSCALL 04h (Exit -> launcher_wait_addr).
        p.addiu(reg::V1, reg::ZERO, 0x04);
        p.syscall();
        let spin = p.here();
        p.beq(reg::ZERO, reg::ZERO, spin);
        p.nop();
        let prog = p.finish();

        let elf = elf::build_test_elf(entry, &[(entry, &prog, prog.len() as u32)]);
        let mut m = Machine::new(PowerOn::default(), false);

        // Invalid ELF must be refused without mutating machine state.
        let snapshot = m.clone();
        assert!(
            m.load_elf_with_bios(b"not an elf", PowerOn::default(), DEFAULT_SIDELOAD_SP).is_err()
        );
        assert_eq!(m, snapshot);

        let (loaded, exit_pc) = m
            .load_elf_with_bios(&elf, PowerOn::default(), 0x01FF_FF00)
            .expect("ELF loads with BIOS");
        assert_eq!(loaded.entry, entry);
        assert_eq!(m.pc(), entry);
        assert_eq!(m.ee.next_pc, entry + 4);
        assert!(!m.ee.in_delay_slot);
        assert_eq!(m.ee.gpr[29].lo_u32(), 0x01FF_FF00);
        assert_eq!(m.ee.gpr[31].lo_u32(), exit_pc);
        assert_eq!(m.ee.cop0.status, 0x7003_0C01);
        assert!(m.iop_active);

        let summary = m.run_headless_with_options(RunOptions {
            max_frames: 1,
            max_cycles: Some(200_000),
            exit_pc: Some(exit_pc),
            ..RunOptions::default()
        });
        assert_eq!(summary.stop, StopReason::Exited);
        assert_eq!(summary.pc, exit_pc);
        assert_eq!(m.read32(0x0020_0000, m.now).0, 0x0200_0000);
    }

    #[test]
    fn streaming_kputchar_captures_over_6000_bytes_in_tight_loop_without_truncation() {
        use ps2_bios::mips::{Assembler, reg};

        const COUNT: usize = 6144;
        // Recompiled code needs no TLB entry in KSEG0.
        let entry = 0x8010_0000u32;
        let mut p = Assembler::new(entry);
        p.li32(reg::T0, 0x1000_F180); // KPUTCHAR
        p.mov(reg::T1, reg::ZERO); // i = 0
        p.li32(reg::T2, COUNT as u32);
        let loop_lbl = p.here();
        p.andi(reg::T3, reg::T1, 0x1F);
        p.addiu(reg::T3, reg::T3, i16::from(b'A'));
        p.sb(reg::T3, reg::T0, 0);
        p.addiu(reg::T1, reg::T1, 1);
        p.bne(reg::T1, reg::T2, loop_lbl);
        p.nop();
        // Code close to the stop address is interpreted.
        for _ in 0..256 {
            p.nop();
        }
        let done_pc = p.current_addr();
        let done_lbl = p.here();
        p.beq(reg::ZERO, reg::ZERO, done_lbl);
        p.nop();
        let prog = p.finish();

        let elf = elf::build_test_elf(entry, &[(entry, &prog, prog.len() as u32)]);
        let mut m = Machine::new(PowerOn::default(), false);
        m.load_elf(&elf).expect("ELF loads");
        m.iop_active = false;

        let mut sink = Vec::new();
        let summary = m.run_headless_with_options(RunOptions {
            max_frames: 1,
            max_cycles: Some(200_000),
            target_pc: Some(done_pc),
            kputchar_sink: Some(&mut sink),
            ..RunOptions::default()
        });
        assert_eq!(summary.stop, StopReason::ReachedPc);
        assert_eq!(sink.len(), COUNT);
        assert!(m.ee_jit_stats().is_some_and(|s| s.entries > 0), "the recompilers ran");
        assert_eq!(m.bus.kputchar_len(), 0);
        let expected: Vec<u8> = (0..COUNT).map(|i| b'A' + (i as u8 & 0x1F)).collect();
        assert_eq!(sink, expected);
    }

    #[test]
    fn vu0_call_does_what_vcallms_does() {
        use ps2_types::bus::EeBus;

        for late in [0, 2, 9] {
            for divides in [false, true] {
                let run = |short: bool| {
                    let mut m = Machine::new(PowerOn::default(), false);
                    m.vus.vu0.at = 100;
                    m.vus.vu0.fmac.schedule_mac(0x0081);
                    m.vus.vu0.fmac.schedule_clip(0x15);
                    if divides {
                        m.vus.vu0.fdiv.start(7, 5, false, false);
                    }
                    let now = 100 + late;
                    let done = {
                        let (_, mut view) = m.split_ee();
                        let done = short && view.vu0_call(0x40, now);
                        if !done {
                            // VCALLMS 8
                            view.exec_cop2(0x4A00_0238, [0; 4], now);
                        }
                        done
                    };
                    assert_eq!(done, short && !divides);
                    (m.vus.vu0.clone(), m.vu0_micro_active, m.deadline.at())
                };
                assert_eq!(run(true), run(false), "{late} cycles later, dividing: {divides}");
            }
        }
    }

    thread_local! {
        /// Compiled code starts each microprogram at once, and the bus makes every transfer.
        pub(super) static VU0_AT_ONCE: core::cell::Cell<bool> =
            const { core::cell::Cell::new(false) };
    }

    #[test]
    fn a_transfer_after_the_end_of_a_microprogram_leaves_vu0_as_the_bus_does() {
        use ps2_types::bus::EeBus;

        // QMTC2.I vf9
        let run = |short: bool| {
            let mut m = Machine::new(PowerOn::default(), false);
            let vu0 = &mut m.vus.vu0;
            for (i, upper) in [0x2FF | 1 << 29, 0x2FF | 1 << 30, 0x2FF].into_iter().enumerate() {
                vu0.write_micro_pair(i, upper, 0x8000_033C);
            }
            vu0.at = 100;
            vu0.start_micro(0);
            m.vu0_micro_active = true;
            let (_, mut view) = m.split_ee();
            if short {
                assert!(!view.vu0_has_ended(102), "it runs in cycle 102");
                assert!(view.vu0_has_ended(110));
                view.vus.vu0.vf[9] = [7; 4];
            } else {
                view.exec_cop2(0x48A0_4801, [7; 4], 110);
            }
            (m.vus.vu0.clone(), m.vu0_micro_active, m.vifs.vif0.signals.vu_running)
        };
        assert_eq!(run(true), run(false));
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 33) as u32 % n
        }
    }

    /// Eight microprograms, 16 pairs apart: with sums that wait, a loop, a division, and the
    /// `M`, `D` and `T` bits.
    fn vu0_programs() -> Vec<Vec<(u32, u32)>> {
        const NOP: (u32, u32) = (0x0000_02FF, 0x8000_033C);
        const E: u32 = 1 << 30;
        const M: u32 = 1 << 29;
        const D: u32 = 1 << 28;
        const T: u32 = 1 << 27;
        // vf[d] = vf[s] + vf[t] and vf[s] * vf[t], of vf1 to vf4
        let sum = |d: u32, s: u32, t: u32, mul: bool| {
            0xF << 21 | t << 16 | s << 11 | d << 6 | if mul { 0x2A } else { 0x28 }
        };
        let store = 1 << 25 | 0xF << 21 | 2 << 11; // SQ vf2, 0(vi0)
        let load = 0xF << 21 | 3 << 16 | 1; // LQ vf3, 1(vi0)
        let divide = 0x40 << 25 | 3 << 16 | 2 << 11 | 0x0E << 6 | 0x3C; // DIV Q, vf2x, vf3x
        let less = 0x40 << 25 | 1 << 16 | 1 << 11 | 0x1F << 6 | 0x32; // IADDI vi1, vi1, -1
        let again = 0x29 << 25 | 1 << 11 | 0x7FD; // IBNE vi1, vi0, -3
        let start = 0x40 << 25 | 1 << 16 | 3 << 6 | 0x32; // IADDI vi1, vi0, 3
        vec![
            vec![(sum(1, 1, 2, false) | E, NOP.1), NOP],
            vec![(sum(2, 1, 3, false), load), (sum(3, 2, 2, true), store), (NOP.0 | E, NOP.1), NOP],
            vec![
                (sum(4, 1, 2, true), NOP.1),
                (NOP.0 | M, NOP.1),
                (sum(1, 4, 3, false), store),
                NOP,
                (NOP.0 | E, NOP.1),
                (sum(2, 1, 1, false), NOP.1),
            ],
            vec![NOP, NOP, (sum(3, 1, 4, false) | E | M, NOP.1), (sum(2, 1, 1, false), NOP.1)],
            vec![
                (NOP.0, start),
                NOP,
                (NOP.0, less),
                NOP,
                (NOP.0, again),
                (sum(2, 1, 3, false), NOP.1),
                (NOP.0 | E, NOP.1),
                NOP,
            ],
            vec![(NOP.0, divide), (sum(2, 3, 4, false), NOP.1), (NOP.0 | E, NOP.1), NOP],
            vec![NOP, (NOP.0 | D, NOP.1), (sum(4, 3, 3, false), NOP.1), (NOP.0 | E, NOP.1), NOP],
            vec![NOP, NOP, (NOP.0 | T, NOP.1), (sum(1, 3, 3, false) | E, NOP.1), NOP],
        ]
    }

    /// A program of the EE that starts [`vu0_programs`] and looks at VU0 in every way, and
    /// with `vif0` lets VIF0's DMA start them too. It ends in a loop, with Count in `$15`.
    fn program_with_vu0(random: &mut Random, length: usize, vif0: bool) -> Vec<u32> {
        let mut code = Vec::new();
        if vif0 {
            // D_CTRL.DMAE
            code.extend([0x3C0E_B000, 0x35CE_E000, 0x3417_0001, 0xADD7_0000]);
        }
        while code.len() < length {
            let (rt, vf, i) = (8 + random.below(4), 1 + random.below(4), random.below(2));
            let cop2 = |rs: u32, rt: u32, rd: u32, i: u32| {
                0x4800_0000 | rs << 21 | rt << 16 | rd << 11 | i
            };
            match random.below(if vif0 { 25 } else { 24 }) {
                0..=4 => code.push(0x4A00_0038 | (random.below(8) * 16) << 6),
                5 | 6 => code.push(cop2(5, rt, vf, 1)),
                7 => code.push(cop2(5, rt, vf, 0)),
                8 | 9 => code.push(cop2(1, rt, vf, i)),
                10 => code.push(cop2(2, rt, [1, 16, 17, 22, 26, 29][random.below(6) as usize], i)),
                11 => code.push(cop2(6, rt, [1, 16, 21, 22][random.below(4) as usize], i)),
                // CTC2 of FBRST: stops at the D bit from now on, or not
                12 => code.push(cop2(6, 12 + random.below(2), 28, 0)),
                // LQC2 and SQC2 in RAM, by $16
                13 => code.push(0xDA00_0000 | vf << 16 | (random.below(4) * 16)),
                14 => code.push(0xFA00_0000 | vf << 16 | (random.below(4) * 16)),
                // LW and SW in VU0's data memory, by $17, and LW of VIF0_STAT, by $18
                15 => code.push(0x8E20_0000 | rt << 16 | (random.below(8) * 4)),
                16 => code.push(0xAE20_0000 | rt << 16 | (random.below(8) * 4)),
                17 => code.push(0x8E40_0000 | rt << 16),
                // VWAITQ, VDIV Q, vf1x, vf2x, VMAX vf3, vf1, vf2, VCALLMSR
                18 => code.push(0x4A00_03BF),
                19 => code.push(0x4A02_0BBC),
                20 => code.push(0x4BE2_08EB),
                21 => code.push(0x4A00_0039),
                // A block ends.
                22 => code.extend([0x1000_0001, 0]),
                // VIF0's channel, by $19: MADR, QWC and CHCR
                24 => code.extend([0xAE74_0010, 0xAE75_0020, 0xAE76_0000]),
                _ => code.extend((0..random.below(12)).map(|_| 0x2508_0001)),
            }
        }
        code.extend([0x400F_4800, 0x1000_FFFF, 0]);
        code
    }

    fn machine_with_vu0(code: &[u32], mode: CpuMode, slice: Cycle) -> Machine {
        let mut m = Machine::new(PowerOn::default(), false);
        m.set_cpu_mode(mode);
        m.iop_active = false;
        // A call moves the end of a slice in every second program.
        m.set_slice_cycles(slice);
        for (n, pairs) in vu0_programs().iter().enumerate() {
            for (i, &(upper, lower)) in pairs.iter().enumerate() {
                m.vus.vu0.write_micro_pair(n * 16 + i, upper, lower);
            }
        }
        for (i, vf) in m.vus.vu0.vf[1..5].iter_mut().enumerate() {
            *vf = [(i as f32 + 1.5).to_bits(); 4];
        }
        for (i, word) in code.iter().enumerate() {
            m.bus.ram[0x10_0000 + i * 4..][..4].copy_from_slice(&word.to_le_bytes());
        }
        for (r, value) in [
            (8, 0x3F80_0000u64),
            (9, 0x4000_0000),
            (10, 2),
            (11, 0x4040_0000),
            (12, 0xC),
            (13, 0),
            (20, 0x21_0000),
            (21, 2),
            (22, 0x101),
        ] {
            m.ee.gpr[r].lo = value;
        }
        m.ee.gpr[16].lo = 0xFFFF_FFFF_8020_0000;
        m.ee.gpr[17].lo = 0xFFFF_FFFF_B100_4000;
        m.ee.gpr[18].lo = 0xFFFF_FFFF_B000_3800;
        m.ee.gpr[19].lo = 0xFFFF_FFFF_B000_8000;
        // FLUSHE, UNPACK of one V4-32 to address 1, MSCAL 16 and NOPs
        let packet = [
            0x1000_0000,
            0x6C01_0001,
            0x3F80_0000,
            0x4000_0000,
            0x4040_0000,
            0x4080_0000,
            0x1400_0010,
            0,
        ];
        for (i, word) in packet.iter().enumerate() {
            m.bus.ram[0x21_0000 + i * 4..][..4].copy_from_slice(&u32::to_le_bytes(*word));
        }
        m.ee.cop0.status = 1 << 30;
        (m.ee.pc, m.ee.next_pc) = (0x8010_0000, 0x8010_0004);
        m
    }

    fn run_cycles(m: &mut Machine, cycles: Cycle) {
        let _ = m.run_headless_with_options(RunOptions {
            max_frames: 1,
            max_cycles: Some(cycles),
            ..RunOptions::default()
        });
    }

    /// Compiled code puts the start of a microprogram off, and nothing may show it, wherever
    /// it stops.
    #[test]
    fn nothing_shows_that_the_start_of_a_microprogram_is_put_off() {
        let mut random = Random(0x2545_F491_4F6C_DD1D);
        for round in 0..60 {
            let code = program_with_vu0(&mut random, 600, round % 4 > 1);
            // A call moves the end of a slice in every second program.
            let slice = if round % 2 == 0 { DEFAULT_PROCESSOR_SLICE } else { 24 };
            let mut compiled = machine_with_vu0(&code, CpuMode::Jit, slice);
            let mut at_once = machine_with_vu0(&code, CpuMode::Jit, slice);
            for n in 0..40 {
                let cut = 1 + Cycle::from(random.below(90));
                run_cycles(&mut compiled, cut);
                VU0_AT_ONCE.set(true);
                run_cycles(&mut at_once, cut);
                VU0_AT_ONCE.set(false);
                let what = format!("program {round}, stop {n}");
                assert_eq!((compiled.now, compiled.ee.pc), (at_once.now, at_once.ee.pc), "{what}");
                assert_eq!(compiled.vus.vu0, at_once.vus.vu0, "{what}");
                assert_eq!(compiled.deadline.at(), at_once.deadline.at(), "{what}");
                assert_eq!(compiled.ee.gpr, at_once.ee.gpr, "{what}");
                assert!(compiled.bus.ram == at_once.bus.ram, "{what}");
            }
            assert!(compiled.ee_jit_stats().is_some_and(|s| s.entries > 0));
        }
    }

    /// Compiled code of the EE and of VU0 against the interpreters: the same registers, memory
    /// and flags at the same cycle. Without VIF0's DMA, whose events compiled code sees where a
    /// block ends.
    #[test]
    #[cfg_attr(
        target_arch = "aarch64",
        ignore = "compiled VU code on AArch64 does not wait for FMAC results (docs/hw/vu.md)"
    )]
    fn programs_with_vu0_run_as_in_the_interpreter() {
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        let mut differ = Vec::new();
        for round in 0..400 {
            let code = program_with_vu0(&mut random, 100, false);
            let [compiled, interpreted] = [CpuMode::Jit, CpuMode::Interpreter].map(|mode| {
                let mut m = machine_with_vu0(&code, mode, DEFAULT_PROCESSOR_SLICE);
                run_cycles(&mut m, 6000);
                let now = m.now;
                m.catch_up_inner(now, true, None, None);
                m
            });
            let (a, b) = (&compiled.vus.vu0, &interpreted.vus.vu0);
            let same = [
                ("time", compiled.ee.gpr[15] == interpreted.ee.gpr[15]),
                ("gpr", compiled.ee.gpr[8..14] == interpreted.ee.gpr[8..14]),
                ("vf", a.vf == b.vf),
                ("vi", a.vi == b.vi),
                ("flags", (a.mac_flags, a.status_flags) == (b.mac_flags, b.status_flags)),
                ("q", a.q == b.q),
                ("running", a.running == b.running),
                ("data", a.data == b.data),
                ("ram", compiled.bus.ram == interpreted.bus.ram),
            ];
            let kinds: Vec<_> = same.iter().filter(|s| !s.1).map(|s| s.0).collect();
            if !kinds.is_empty() {
                differ.push((round, kinds));
            }
        }
        assert!(differ.is_empty(), "{differ:?}");
    }

    /// Every FMAC operation of macro mode on random numbers: its result and flags.
    #[test]
    #[cfg_attr(
        target_arch = "aarch64",
        ignore = "compiled VU sums on AArch64 are plain NEON sums (docs/hw/vu.md)"
    )]
    fn compiled_macro_arithmetic_is_the_interpreters() {
        const POOL: usize = 0x20_0000;
        const OUT: usize = 0x20_8000;
        let mut random = Random(0x1357_9BDF_2468_ACE1);
        for round in 0..24 {
            let mut code = Vec::new();
            for n in 0..400u32 {
                // LQC2 vf1, vf2 and the operation into vf3 or ACC, with I and Q as they are
                code.push(0xDA01_0000 | random.below(1024) << 4);
                code.push(0xDA02_0000 | random.below(1024) << 4);
                let (dest, field) = (1 + random.below(15), random.below(0x2F));
                let field = if (0x10..0x18).contains(&field) { field + 0x18 } else { field };
                let field = match field {
                    0x1D | 0x1F | 0x2B => 0x28,
                    code => code,
                };
                let to_acc = random.below(3) == 0;
                let low =
                    if to_acc { (field & 0x7C) << 4 | 0x3C | field & 3 } else { 0xC0 | field };
                code.push(0x4A00_0000 | dest << 21 | 2 << 16 | 1 << 11 | low);
                // CFC2 of MAC and Status, SW of both, and SQC2
                code.extend([0x4848_8800, 0x4849_8000]);
                code.extend([0xAE28_0000 | (n * 32), 0xAE29_0000 | (n * 32 + 4)]);
                code.push(0xFA23_0000 | (n * 32 + 16));
            }
            code.extend([0x1000_FFFF, 0]);
            let pool: Vec<u32> = (0..4096)
                .map(|i| {
                    let exponent = match random.below(8) {
                        0 => [0, 1, 2, 253, 254, 255][random.below(6) as usize],
                        1 => random.below(256),
                        // Lanes with a small and a large product
                        2 => 60 + random.below(10),
                        3 => 185 + random.below(12),
                        _ => 120 + random.below(30),
                    };
                    let fraction = random.below(1 << 23) & if i % 3 == 0 { 0x70_0000 } else { !0 };
                    random.below(2) << 31 | exponent << 23 | fraction
                })
                .collect();
            let [compiled, interpreted] = [CpuMode::Jit, CpuMode::Interpreter].map(|mode| {
                let mut m = machine_with_vu0(&code, mode, DEFAULT_PROCESSOR_SLICE);
                m.ee.gpr[17].lo = 0xFFFF_FFFF_8000_0000 | OUT as u64;
                m.vus.vu0.i = pool[round];
                m.vus.vu0.q = pool[round + 100];
                for (i, word) in pool.iter().enumerate() {
                    m.bus.ram[POOL + i * 4..][..4].copy_from_slice(&word.to_le_bytes());
                }
                run_cycles(&mut m, 60_000);
                m
            });
            let end = 0xFFFF_FFFF_8010_0000 + (code.len() as u64 - 2) * 4;
            for m in [&compiled, &interpreted] {
                assert!((end..end + 8).contains(&(m.ee.pc as i32 as u64)), "{:08X}", m.ee.pc);
            }
            for n in 0..400 {
                let row = |m: &Machine| m.bus.ram[OUT + n * 32..][..32].to_vec();
                let operation = code[n * 8 + 2];
                assert_eq!(row(&compiled), row(&interpreted), "{round}: {n}, {operation:08X}");
            }
            assert_eq!(compiled.vus.vu0.acc, interpreted.vus.vu0.acc);
        }
    }

    /// ps2tek, "Upper Instructions": the `M` bit ends the wait of one `QMTC2.I` or `CTC2.I`.
    /// Those that find no bit wait for the program's end.
    #[test]
    fn an_m_bit_ends_the_wait_of_one_transfer_to_vu0() {
        use ps2_types::bus::EeBus;

        const NOP: (u32, u32) = (0x0000_02FF, 0x8000_033C);
        // vf2 = vf1 + vf1, and the same into vf3 from vf2, which waits 3 cycles.
        let add = |fd: u32, fs: u32| (0xF << 21 | fs << 16 | fs << 11 | fd << 6 | 0x28, NOP.1);
        let looped = [
            (NOP.0, 0x40 << 25 | 1 << 16 | 1 << 11 | 0x1F << 6 | 0x32), // IADDI vi1, vi1, -1
            NOP,
            (NOP.0, 0x29 << 25 | 1 << 11 | 0x7FD), // IBNE vi1, vi0, -3
            NOP,
        ];
        let qmtc2_i = |vf: u32| 0x48A0_0001 | vf << 11;
        for compiled in [false, true] {
            // The pairs before the one with the bit, and the cycles that they take.
            for (before, cycles) in [
                (vec![], 0),
                (vec![NOP; 9], 9),
                (vec![add(2, 1), add(3, 2)], 5),
                (looped.to_vec(), 12),
            ] {
                // Compiled code on AArch64 does not wait for FMAC results (docs/hw/vu.md).
                if compiled && cycles == 5 && cfg!(target_arch = "aarch64") {
                    continue;
                }
                let mut m = Machine::new(PowerOn::default(), false);
                m.vus.vu0.vi[1] = 3;
                let mut pairs = before.clone();
                pairs.push((NOP.0 | 1 << 29, NOP.1));
                pairs.extend([NOP; 20]);
                pairs.extend([(NOP.0 | 1 << 30, NOP.1), NOP]);
                for (i, &(upper, lower)) in pairs.iter().enumerate() {
                    m.vus.vu0.write_micro_pair(i, upper, lower);
                }
                m.vus.vu0.at = 100;
                m.vus.vu0.start_micro(0);
                m.vu0_micro_active = true;
                let mut jit = ps2_vu_jit::VuJit::new(ps2_vu::Unit::Vu0).unwrap();
                let (_, mut view) = m.split_ee();
                view.vu0_jit = compiled.then_some(&mut jit);
                let (done, at) = view.exec_cop2_with_limit(qmtc2_i(9), [7; 4], 100, 10_000);
                assert_eq!((done, at), (Cop2Outcome::Completed, 101 + cycles), "{compiled}");
                let (done, at) = view.exec_cop2_with_limit(qmtc2_i(10), [8; 4], at, 10_000);
                assert_eq!((done, at), (Cop2Outcome::Completed, 123 + cycles), "{compiled}");
                assert_eq!(jit.stats().entries > 0, compiled);
                assert_eq!((m.vus.vu0.vf[9], m.vus.vu0.vf[10]), ([7; 4], [8; 4]));
            }
        }
    }

    /// The bit in the program's last pair but one: the delay slot is still to come when the
    /// transfer goes on, and reads the register before or after it as on the console.
    #[test]
    fn an_m_bit_with_the_e_bit_lets_the_delay_slot_see_the_transfer() {
        use ps2_types::bus::EeBus;

        const NOP: (u32, u32) = (0x0000_02FF, 0x8000_033C);
        // vf5 = vf + vf
        let add = |vf: u32| (0xF << 21 | vf << 16 | vf << 11 | 5 << 6 | 0x28, NOP.1);
        let two = 2.0f32.to_bits();
        for (delay, stalls, steps) in [(add(1), false, 0), (add(9), false, 2), (add(1), true, 2)] {
            let run = |compiled: bool| {
                let mut m = Machine::new(PowerOn::default(), false);
                m.vus.vu0.vf[1] = [1.0f32.to_bits(); 4];
                m.vus.vu0.vf[9] = [3.0f32.to_bits(); 4];
                // MOVE vf1, vf1 just before the delay slot makes it wait.
                let last = if stalls { 0x81E1_0B3C } else { NOP.1 };
                for (i, (upper, lower)) in
                    [NOP, NOP, NOP, (NOP.0 | 3 << 29, last), delay].into_iter().enumerate()
                {
                    m.vus.vu0.write_micro_pair(i, upper, lower);
                }
                let mut jit = ps2_vu_jit::VuJit::new(ps2_vu::Unit::Vu0).unwrap();
                let (_, mut view) = m.split_ee();
                view.vu0_jit = compiled.then_some(&mut jit);
                let mut seen = Vec::new();
                let mut steps = 0;
                // The second time the block is compiled already.
                for start in [100, 200] {
                    view.vus.vu0.at = start;
                    view.vus.vu0.start_micro(0);
                    *view.vu0_micro_active = true;
                    let before = view.vu0_jit.as_ref().map_or(0, |j| j.stats().interp_cycles);
                    // QMTC2.I vf9, and QMFC2 vf5 a cycle and more later
                    let done = view.exec_cop2_with_limit(0x48A0_4801, [two; 4], start, 10_000);
                    let next = view.exec_cop2_with_limit(0x4820_2800, [0; 4], done.1 + 1, 10_000);
                    steps = view.vu0_jit.as_ref().map_or(0, |j| j.stats().interp_cycles) - before;
                    view.exec_cop2(0x4820_2800, [0; 4], start + 50);
                    let vu0 = &view.vus.vu0;
                    seen.push((done, next, vu0.vf, vu0.running, vu0.at, vu0.mac_flags));
                }
                (seen, steps)
            };
            let (interpreted, _) = run(false);
            let (compiled, compiled_steps) = run(true);
            assert_eq!(compiled, interpreted);
            assert_eq!(interpreted[1].0, (Cop2Outcome::Completed, 204));
            // AArch64 leaves the delay slot to the interpreter each time.
            if cfg!(target_arch = "x86_64") {
                assert_eq!(compiled_steps, steps, "delay slot {delay:x?}, stalls: {stalls}");
            }
        }
    }

    /// What `ps2autotests` `gs/signal`, `gs/label` and `dma/vif/unpack` do: send, wait for
    /// the DMA's end and read once.
    #[test]
    fn one_read_after_a_dma_sees_what_the_dma_did() {
        use ps2_bios::mips::{Assembler, reg};

        const OUT: u32 = 0x0021_0000;
        let entry = 0x0010_0000u32;
        // A packet for VIF1 or PATH3 each, and then registers read once.
        let sends: [(u32, u32, u32, &[u32]); 3] = [
            (0x1000_9000, 0x0020_0000, 1, &[0x1000_3C00]),
            (0x1000_A000, 0x0020_0100, 2, &[0x1200_1000]),
            (0x1000_A000, 0x0020_0200, 2, &[0x1200_1084, 0x1200_1080]),
        ];
        let mut p = Assembler::new(entry);
        p.li32(reg::S0, OUT);
        p.li32(reg::T0, 0x1000_E000);
        p.addiu(reg::T1, reg::ZERO, 1);
        p.sw(reg::T1, reg::T0, 0);
        let mut slot = 0;
        for (channel, packet, qwords, reads) in sends {
            p.li32(reg::T0, channel);
            p.li32(reg::T1, packet);
            p.sw(reg::T1, reg::T0, 0x10);
            p.li32(reg::T1, qwords);
            p.sw(reg::T1, reg::T0, 0x20);
            p.li32(reg::T1, 0x101);
            p.sw(reg::T1, reg::T0, 0);
            let wait = p.here();
            p.lw(reg::T1, reg::T0, 0);
            p.andi(reg::T1, reg::T1, 0x100);
            p.bne(reg::T1, reg::ZERO, wait);
            p.nop();
            for &from in reads {
                p.li32(reg::T0, from);
                p.lw(reg::T1, reg::T0, 0);
                p.sw(reg::T1, reg::S0, slot);
                slot += 4;
            }
        }
        let done_pc = p.current_addr();
        let done = p.here();
        p.beq(reg::ZERO, reg::ZERO, done);
        p.nop();
        let prog = p.finish();
        // UNPACK V4-32 of two vectors, without its data.
        let vif: Vec<u8> =
            [0, 0, 0x0100_0101, 0x6C02_0000u32].iter().flat_map(|w| w.to_le_bytes()).collect();
        // One A+D write each: SIGNAL and LABEL.
        let [signal, label] = [[0xFFFF_FFFF_7654_3210u64, 0x60], [0xFFFF_FFFF_89AB_CDEF, 0x62]]
            .map(|[value, to]| {
                [0x1000_0000_0000_8001, 0xE, value, to]
                    .iter()
                    .flat_map(|w: &u64| w.to_le_bytes())
                    .collect::<Vec<u8>>()
            });
        let elf = elf::build_test_elf(
            entry,
            &[
                (entry, &prog, prog.len() as u32),
                (0x0020_0000, &vif, vif.len() as u32),
                (0x0020_0100, &signal, signal.len() as u32),
                (0x0020_0200, &label, label.len() as u32),
            ],
        );
        for mode in [GfxMode::Lockstep, GfxMode::Inline, GfxMode::Threaded] {
            let mut m = Machine::new(PowerOn::default(), false);
            m.set_gfx_mode(mode);
            m.load_elf(&elf).expect("ELF loads");
            m.iop_active = false;
            let summary = m.run_headless_with_options(RunOptions {
                max_frames: 1,
                max_cycles: Some(200_000),
                target_pc: Some(done_pc),
                ..RunOptions::default()
            });
            assert_eq!(summary.stop, StopReason::ReachedPc, "{mode:?}");
            let got: Vec<u32> = (0..4).map(|i| m.read32(OUT + i * 4, m.now).0).collect();
            assert_eq!(got[0] & 3, 1, "{mode:?}: VPS waits for data");
            assert_eq!(got[1] & 1, 1, "{mode:?}: CSR.SIGNAL");
            assert_eq!(got[2..], [0x89AB_CDEF, 0x7654_3210], "{mode:?}: SIGLBLID");
        }
    }

    #[test]
    fn iop_tty_ring_drains_across_wraparound_without_modifying_iop_ram() {
        use ps2_bios::mips::{Assembler, reg};

        let ring = IopTtyRing::BIOS_DEFAULT;
        let start_pos: u32 = 0x0FF0;
        const COUNT: u32 = 48;

        let entry = 0x0010_0000u32;
        let mut p = Assembler::new(entry);
        p.li32(reg::S0, 0xBC00_0000 + ring.ring_addr);
        p.li32(reg::T0, start_pos);
        p.mov(reg::T1, reg::ZERO);
        p.li32(reg::T2, COUNT);
        let loop_lbl = p.here();
        p.andi(reg::T3, reg::T0, (ring.ring_size - 1) as u16);
        p.addu(reg::T3, reg::S0, reg::T3);
        p.addiu(reg::T4, reg::T1, i16::from(b'0'));
        p.sb(reg::T4, reg::T3, 0);
        p.addiu(reg::T0, reg::T0, 1);
        p.addiu(reg::T1, reg::T1, 1);
        p.bne(reg::T1, reg::T2, loop_lbl);
        p.nop();
        p.li32(reg::T5, 0xBC00_0000 + ring.write_pos_addr);
        p.sw(reg::T0, reg::T5, 0);
        let done_pc = p.current_addr();
        let done_lbl = p.here();
        p.beq(reg::ZERO, reg::ZERO, done_lbl);
        p.nop();
        let prog = p.finish();

        let elf = elf::build_test_elf(entry, &[(entry, &prog, prog.len() as u32)]);
        let mut m = Machine::new(PowerOn::default(), false);
        m.load_elf(&elf).expect("ELF loads");
        m.iop_active = false;

        let ring_start = ring.ring_addr as usize;
        let ring_end = ring_start + ring.ring_size as usize;
        m.iop.ram[ring_start..ring_end].fill(0xEE);
        m.iop.write_ram32(ring.write_pos_addr, start_pos);

        let mut sink = Vec::new();
        let summary = m.run_headless_with_options(RunOptions {
            max_frames: 1,
            max_cycles: Some(100_000),
            target_pc: Some(done_pc),
            kputchar_sink: Some(&mut sink),
            iop_tty_ring: Some(ring),
            ..RunOptions::default()
        });
        assert_eq!(summary.stop, StopReason::ReachedPc);

        let expected: Vec<u8> = (0..COUNT as u8).map(|i| b'0' + i).collect();
        assert_eq!(sink, expected);
        // Guest IOP RAM and write cursor must remain completely untouched by host drain.
        assert_eq!(m.iop.read_ram32(ring.write_pos_addr), start_pos + COUNT);
        assert!(m.iop.ram[0x1020..0x1FF0].iter().all(|&b| b == 0xEE));
        assert_eq!(&m.iop.ram[0x1FF0..0x2000], &expected[0..16]);
        assert_eq!(&m.iop.ram[0x1000..0x1020], &expected[16..48]);

        // Overrun clamp (> ring_size bytes) reads most recent ring_size bytes read-only.
        let iop_ram_before = m.iop.ram.clone();
        let mut overrun_out = Vec::new();
        let mut rp = 0u32;
        let drained = m.drain_iop_tty_into(ring, &mut rp, &mut overrun_out);
        assert_eq!(drained, ring.ring_size as usize);
        assert_eq!(rp, start_pos + COUNT);
        assert_eq!(&overrun_out[overrun_out.len() - COUNT as usize..], expected.as_slice());
        assert_eq!(m.iop.ram, iop_ram_before);
    }

    #[test]
    fn ps2_bios_boot_tlb_places_scratchpad_at_index_0_and_survives_index_0_overwrite() {
        use ps2_bios::mips::{Assembler, cop0, reg};

        let entry = 0x0010_0000u32;
        let handler_addr = 0x0010_1000u32;
        let out_addr = 0x0020_0000u32;

        // Custom `SYSCALL 56h($a0=index, $a1=mask, $a2=entry_hi, $a3=entry_lo0)`
        // mimicking the `ps2autotests` shutdown TLB write to index 0.
        let mut h = Assembler::new(handler_addr);
        h.mtc0(reg::A0, cop0::INDEX);
        h.mtc0(reg::A1, cop0::PAGE_MASK);
        h.mtc0(reg::A2, cop0::ENTRY_HI);
        h.mtc0(reg::A3, cop0::ENTRY_LO0);
        h.mtc0(reg::ZERO, cop0::ENTRY_LO1);
        h.sync();
        h.tlbwi();
        h.mov(reg::V0, reg::ZERO);
        h.jr(reg::RA);
        h.nop();
        let handler_bytes = h.finish();

        // Main program in cached user RAM (`0x0010_0000`):
        // 1. Install `SYSCALL 56h` via `SYSCALL 74h`.
        // 2. Overwrite TLB index 0 with `(0, 0, 0x7000_0000, 0x8000_0007)`.
        // 3. Continue executing in cached user RAM, write sentinels to user RAM
        //    and scratchpad, flush D-cache (`SYSCALL 64h(0)`), and exit (`04h`).
        let mut p = Assembler::new(entry);
        p.addiu(reg::A0, reg::ZERO, 0x56);
        p.li32(reg::A1, handler_addr);
        p.addiu(reg::V1, reg::ZERO, 0x74);
        p.syscall();

        p.mov(reg::A0, reg::ZERO);
        p.mov(reg::A1, reg::ZERO);
        p.li32(reg::A2, 0x7000_0000);
        p.li32(reg::A3, 0x8000_0007);
        p.addiu(reg::V1, reg::ZERO, 0x56);
        p.syscall();

        // Also mimic the post-`TEST END` index-1 overwrite (`0xFFFF8000`).
        p.addiu(reg::A0, reg::ZERO, 1);
        p.addiu(reg::A1, reg::ZERO, 0x6000);
        p.li32(reg::A2, 0xFFFF_8000);
        p.addiu(reg::A3, reg::ZERO, 0x1E1F);
        p.addiu(reg::V1, reg::ZERO, 0x56);
        p.syscall();

        p.li32(reg::T0, out_addr);
        p.li32(reg::T1, 0x1234_5678);
        p.sw(reg::T1, reg::T0, 0);
        p.li32(reg::T0, 0x7000_0000);
        p.li32(reg::T1, 0xCAFE_BABE);
        p.sw(reg::T1, reg::T0, 0);
        p.mov(reg::A0, reg::ZERO);
        p.addiu(reg::V1, reg::ZERO, 0x64);
        p.syscall();

        p.addiu(reg::V1, reg::ZERO, 0x04);
        p.syscall();
        let spin = p.here();
        p.beq(reg::ZERO, reg::ZERO, spin);
        p.nop();
        let prog_bytes = p.finish();

        let elf = elf::build_test_elf(
            entry,
            &[
                (entry, &prog_bytes, prog_bytes.len() as u32),
                (handler_addr, &handler_bytes, handler_bytes.len() as u32),
            ],
        );
        let mut m = Machine::new(PowerOn::default(), false);
        let (_, exit_pc) = m
            .load_elf_with_bios(&elf, PowerOn::default(), 0x01FF_FF00)
            .expect("ELF loads with BIOS");

        // Verify boot TLB layout: Scratchpad at index 0, 32 MB cached main RAM
        // at `EE_BOOT_TLB_CACHED_RAM_INDEX` (34), `COP0.Wired = EE_BOOT_TLB_WIRED` (47).
        let ram_idx = ps2_bios::ee_kernel::EE_BOOT_TLB_CACHED_RAM_INDEX as usize;
        assert_eq!(m.ee.cop0.wired, ps2_bios::ee_kernel::EE_BOOT_TLB_WIRED);
        assert!(m.ee.cop0.tlb[0].scratchpad, "TLB index 0 must be Scratchpad");
        assert_eq!(m.ee.cop0.tlb[0].vpn2, 0x7000_0000 >> 13);
        assert_eq!(m.ee.cop0.tlb[0].mask, 0x003);
        assert!(m.ee.cop0.tlb[0].v0 && m.ee.cop0.tlb[0].d0 && !m.ee.cop0.tlb[0].v1);
        assert!(!m.ee.cop0.tlb[ram_idx].scratchpad, "boot RAM slot must be cached main RAM");
        assert_eq!(m.ee.cop0.tlb[ram_idx].vpn2, 0);
        assert_eq!(m.ee.cop0.tlb[ram_idx].mask, 0xFFF);
        assert_eq!(m.ee.cop0.tlb[ram_idx].pfn0, 0);
        assert_eq!(m.ee.cop0.tlb[ram_idx].pfn1, 0x0100_0000 >> 12);
        assert!(m.ee.cop0.tlb[ram_idx].v0 && m.ee.cop0.tlb[ram_idx].v1);

        let summary = m.run_headless_with_options(RunOptions {
            max_frames: 1,
            max_cycles: Some(200_000),
            exit_pc: Some(exit_pc),
            ..RunOptions::default()
        });
        assert_eq!(summary.stop, StopReason::Exited, "stopped at 0x{:08X}", summary.pc);
        assert_eq!(m.read32(out_addr, m.now).0, 0x1234_5678);
        assert_eq!(u32::from_le_bytes(m.scratchpad()[0..4].try_into().unwrap()), 0xCAFE_BABE);
        assert!(m.ee.cop0.tlb[0].scratchpad);
        assert_eq!(m.ee.cop0.tlb[0].mask, 0);
        assert_eq!(m.ee.cop0.tlb[0].vpn2, 0x7000_0000 >> 13);
        assert_eq!(m.ee.cop0.tlb[1].vpn2, 0xFFFF_8000 >> 13);
        assert_eq!(m.ee.cop0.tlb[ram_idx].vpn2, 0);
        assert_eq!(m.ee.cop0.tlb[ram_idx].mask, 0xFFF);
    }

    #[test]
    fn ps2_bios_fileio_write_and_sifcmd_get_other_data_end_to_end() {
        use ps2_bios::mips::{Assembler, reg};
        use ps2_bios::sif_rpc::{
            SID_FILEIO_80000001, SIF_CMD_RPC_CALL, SIF_CMD_RPC_END, SIF_CMD_RPC_OTHER_DATA,
            SifDmaTransfer, SifRpcBindPkt, SifRpcCallPkt, SifRpcRendPkt, encode_init_pkt,
        };

        let entry = 0x0010_0000u32;
        let handler_addr = 0x0010_1000u32;
        let ee_rx_rend = 0x0021_0000u32;
        let ee_rx_replies = 0x0022_0000u32;
        let rend_flag_addr = 0x0023_0000u32;
        let captured_rend0_addr = 0x0023_0100u32;

        let pkt_init_addr = 0x0020_0000u32;
        let pkt_bind_addr = 0x0020_0040u32;
        let sdd_init_addr = 0x0020_0080u32;
        let sdd_bind_addr = 0x0020_00A0u32;
        let other_rend_pkt_addr = 0x0020_0100u32;
        let other_sdd_addr = 0x0020_0140u32;
        let call_base = 0x0020_0200u32;

        const CASE0_TEXT: &[u8] = b"ALIGNED_WRITE_24_BYTES!\n";
        const CASE1_TEXT: &[u8] = b"UNALIGN_TAIL_IN_EE_RAM_29B!!\n";
        const CASE2_TEXT: &[u8] = b"TINY";
        const CASE3_TEXT: &[u8] = b"STDERR_OK!\n";
        const CASE4_TEXT: &[u8] = b"MUST_NOT_APPEAR!";

        // Assemble EE INT1 (DMAC ch 5 / SIF0) handler handling `0x8000_0008`
        // (`REND`) and `0x8000_000C` (`OTHER_DATA` via `-0x77` `iSifSetDma`).
        let mut h = Assembler::new(handler_addr);
        h.addiu(reg::SP, reg::SP, -32);
        h.sw(reg::S0, reg::SP, 0);
        h.sw(reg::S1, reg::SP, 4);
        h.sw(reg::S2, reg::SP, 8);
        h.sw(reg::S3, reg::SP, 12);
        h.sw(reg::RA, reg::SP, 16);

        h.li32(reg::T0, ee_rx_rend | 0x2000_0000);
        h.lw(reg::T1, reg::T0, 8); // cid
        let h_try_other = h.new_label();
        let h_rearm_only = h.new_label();
        let h_done = h.new_label();

        // `SIF_CMD_RPC_END` (`0x8000_0008`): re-arm SIF0 (`-0x78`) and set flag.
        h.li32(reg::T2, SIF_CMD_RPC_END);
        h.bne(reg::T1, reg::T2, h_try_other);
        h.nop();
        h.addiu(reg::V1, reg::ZERO, -0x78);
        h.syscall();
        h.li32(reg::T0, rend_flag_addr | 0x2000_0000);
        h.addiu(reg::T1, reg::ZERO, 1);
        h.sw(reg::T1, reg::T0, 0);
        h.beq(reg::ZERO, reg::ZERO, h_done);
        h.nop();

        // `SIF_CMD_RPC_OTHER_DATA` (`0x8000_000C`): read `rd`/`src`/`dest`/`size`,
        // re-arm SIF0, and DMA `[data -> dest, REND -> SMCOM]` via `-0x77`.
        h.bind(h_try_other);
        h.li32(reg::T2, SIF_CMD_RPC_OTHER_DATA);
        h.bne(reg::T1, reg::T2, h_rearm_only);
        h.nop();
        h.lw(reg::S0, reg::T0, 28); // rd
        h.lw(reg::S1, reg::T0, 32); // src (EE RAM)
        h.lw(reg::S2, reg::T0, 36); // dest (IOP RAM)
        h.lw(reg::S3, reg::T0, 40); // size
        h.addiu(reg::V1, reg::ZERO, -0x78);
        h.syscall();

        // Populate `OTHER_DATA`'s `REND` with sentinel `rec_id`/`pkt_addr`/`rpc_id`
        // to prove `SIFCMD` `try_call` preserves the outer `CALL`'s header on stack.
        h.li32(reg::T0, other_rend_pkt_addr | 0x2000_0000);
        h.addiu(reg::T1, reg::ZERO, 48);
        h.sw(reg::T1, reg::T0, 0);
        h.sw(reg::ZERO, reg::T0, 4);
        h.li32(reg::T1, SIF_CMD_RPC_END);
        h.sw(reg::T1, reg::T0, 8);
        h.sw(reg::ZERO, reg::T0, 12);
        h.li32(reg::T1, 0xDEAD_0001);
        h.sw(reg::T1, reg::T0, 16);
        h.li32(reg::T1, 0xDEAD_0002);
        h.sw(reg::T1, reg::T0, 20);
        h.li32(reg::T1, 0xDEAD_0003);
        h.sw(reg::T1, reg::T0, 24);
        h.sw(reg::S0, reg::T0, 28);
        h.li32(reg::T1, SIF_CMD_RPC_OTHER_DATA);
        h.sw(reg::T1, reg::T0, 32);
        h.sw(reg::ZERO, reg::T0, 36);
        h.sw(reg::ZERO, reg::T0, 40);
        h.sw(reg::ZERO, reg::T0, 44);

        h.li32(reg::T0, other_sdd_addr | 0x2000_0000);
        h.sw(reg::S1, reg::T0, 0);
        h.sw(reg::S2, reg::T0, 4);
        h.sw(reg::S3, reg::T0, 8);
        h.sw(reg::ZERO, reg::T0, 12);
        h.li32(reg::T1, other_rend_pkt_addr);
        h.sw(reg::T1, reg::T0, 16);
        h.li32(reg::T1, ps2_bios::iop_state::IOP_SIF1_RECV_ADDR);
        h.sw(reg::T1, reg::T0, 20);
        h.addiu(reg::T1, reg::ZERO, 48);
        h.sw(reg::T1, reg::T0, 24);
        h.sw(reg::ZERO, reg::T0, 28);

        h.mov(reg::A0, reg::T0);
        h.addiu(reg::A1, reg::ZERO, 2);
        h.addiu(reg::V1, reg::ZERO, -0x77);
        h.syscall();
        h.beq(reg::ZERO, reg::ZERO, h_done);
        h.nop();

        h.bind(h_rearm_only);
        h.addiu(reg::V1, reg::ZERO, -0x78);
        h.syscall();

        h.bind(h_done);
        h.mov(reg::V0, reg::ZERO);
        h.lw(reg::S0, reg::SP, 0);
        h.lw(reg::S1, reg::SP, 4);
        h.lw(reg::S2, reg::SP, 8);
        h.lw(reg::S3, reg::SP, 12);
        h.lw(reg::RA, reg::SP, 16);
        h.addiu(reg::SP, reg::SP, 32);
        h.jr(reg::RA);
        h.nop();
        let handler_bytes = h.finish();

        // Assemble main EE program: install INT1 SIF0 handler, INIT, BIND
        // `SID_FILEIO_80000001`, run all 5 `FILEIO` `fno=3` calls, and exit.
        let mut p = Assembler::new(entry);
        // Install DMAC ch 5 (SIF0) handler, clear D_STAT.5, arm SIF0, enable DMAC ch 5.
        p.addiu(reg::A0, reg::ZERO, 5);
        p.li32(reg::A1, handler_addr);
        p.mov(reg::A2, reg::ZERO);
        p.mov(reg::A3, reg::ZERO);
        p.addiu(reg::V1, reg::ZERO, 0x12);
        p.syscall();
        p.li32(reg::T0, 0xB000_E010);
        p.addiu(reg::T1, reg::ZERO, 1 << 5);
        p.sw(reg::T1, reg::T0, 0);
        p.addiu(reg::V1, reg::ZERO, 0x78);
        p.syscall();
        p.addiu(reg::A0, reg::ZERO, 5);
        p.addiu(reg::V1, reg::ZERO, 0x16);
        p.syscall();

        // 1. SIFCMD_INIT(opt=0, ee_rx_rend) and brief delay for IOP dispatch.
        emit_ee_sif_send_and_wait(&mut p, sdd_init_addr, 1);
        p.li32(reg::T0, 2_000);
        let d_init = p.here();
        p.addiu(reg::T0, reg::T0, -1);
        p.bne(reg::T0, reg::ZERO, d_init);
        p.nop();

        // 2. BIND `SID_FILEIO_80000001` and wait for INT1 `REND` flag.
        p.li32(reg::T0, rend_flag_addr | 0x2000_0000);
        p.sw(reg::ZERO, reg::T0, 0);
        emit_ee_sif_send_and_wait(&mut p, sdd_bind_addr, 1);
        let wait_bind = p.here();
        p.li32(reg::T0, rend_flag_addr | 0x2000_0000);
        p.lw(reg::T1, reg::T0, 0);
        p.beq(reg::T1, reg::ZERO, wait_bind);
        p.nop();

        // Read `server` (+36) and `buff` (+40) from BIND `REND` and patch all 5 calls.
        p.li32(reg::T0, ee_rx_rend | 0x2000_0000);
        p.lw(reg::S0, reg::T0, 36);
        p.lw(reg::S1, reg::T0, 40);
        for i in 0..5u32 {
            let pkt_addr = call_base + i * 0x100;
            let sdd_addr = pkt_addr + 0x80;
            p.li32(reg::T2, pkt_addr | 0x2000_0000);
            p.sw(reg::S0, reg::T2, 52);
            p.li32(reg::T2, sdd_addr | 0x2000_0000);
            p.sw(reg::S1, reg::T2, 4);
        }

        // 3. Execute all 5 `FILEIO` `fno=3` calls sequentially via INT1 `REND`.
        for i in 0..5u32 {
            let sdd_addr = (call_base + i * 0x100 + 0x80) | 0x2000_0000;
            p.li32(reg::T0, rend_flag_addr | 0x2000_0000);
            p.sw(reg::ZERO, reg::T0, 0);
            emit_ee_sif_send_and_wait(&mut p, sdd_addr, 2);
            let wait_call = p.here();
            p.li32(reg::T0, rend_flag_addr | 0x2000_0000);
            p.lw(reg::T1, reg::T0, 0);
            p.beq(reg::T1, reg::ZERO, wait_call);
            p.nop();

            if i == 0 {
                // Capture Case 0's `CALL` `REND` (48 bytes) right after it lands.
                p.li32(reg::T0, ee_rx_rend | 0x2000_0000);
                p.li32(reg::T1, captured_rend0_addr | 0x2000_0000);
                for off in (0..48i16).step_by(4) {
                    p.lw(reg::T2, reg::T0, off);
                    p.sw(reg::T2, reg::T1, off);
                }
            }
        }

        // 4. Clean BIOS exit (`SYSCALL 04h`).
        p.addiu(reg::V1, reg::ZERO, 0x04);
        p.syscall();
        let spin = p.here();
        p.beq(reg::ZERO, reg::ZERO, spin);
        p.nop();
        let prog_bytes = p.finish();

        let elf = elf::build_test_elf(
            entry,
            &[
                (entry, &prog_bytes, prog_bytes.len() as u32),
                (handler_addr, &handler_bytes, handler_bytes.len() as u32),
            ],
        );
        let mut m = Machine::new(PowerOn::default(), false);
        let (_, exit_pc) = m
            .load_elf_with_bios(&elf, PowerOn::default(), 0x01FF_FF00)
            .expect("ELF loads with BIOS");
        let iop_recv = m.read32(0x1000_F210, m.now).0;
        assert_eq!(iop_recv, ps2_bios::iop_state::IOP_SIF1_RECV_ADDR);

        let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
            let a = addr as usize;
            ram[a..a + bytes.len()].copy_from_slice(bytes);
        };

        // Pre-fill reply slots with 0xCC so clean zeroing of words +4..+12 is verified.
        m.bus.ram[ee_rx_replies as usize..ee_rx_replies as usize + 0x50].fill(0xCC);

        // Write INIT and BIND packets and descriptors.
        wr(&mut m.bus.ram, pkt_init_addr, &encode_init_pkt(0, ee_rx_rend));
        wr(
            &mut m.bus.ram,
            pkt_bind_addr,
            &SifRpcBindPkt {
                rec_id: 1,
                pkt_addr: pkt_bind_addr,
                rpc_id: 1,
                client: 0x0018_0000,
                sid: SID_FILEIO_80000001,
            }
            .to_bytes(),
        );
        wr(
            &mut m.bus.ram,
            sdd_init_addr,
            &SifDmaTransfer { src: pkt_init_addr, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
        );
        wr(
            &mut m.bus.ram,
            sdd_bind_addr,
            &SifDmaTransfer { src: pkt_bind_addr, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
        );

        // Seed EE RAM text buffers with sentinel trailing bytes past exact lengths.
        m.bus.ram[0x0024_0000..0x0024_0020].fill(b'X');
        wr(&mut m.bus.ram, 0x0024_0000, CASE0_TEXT);
        m.bus.ram[0x0024_0040..0x0024_0070].fill(b'Y');
        wr(&mut m.bus.ram, 0x0024_0048, CASE1_TEXT);
        m.bus.ram[0x0024_0080..0x0024_00A0].fill(b'Z');
        m.bus.ram[0x0024_00C0..0x0024_00D0].fill(b'Q');
        wr(&mut m.bus.ram, 0x0024_00C0, CASE3_TEXT);
        wr(&mut m.bus.ram, 0x0024_0100, CASE4_TEXT);

        fn fio_write_arg(fd: u32, ee_ptr: u32, size: u32, mis: u32, inline: &[u8]) -> [u8; 32] {
            let mut buf = [0u8; 32];
            buf[0..4].copy_from_slice(&fd.to_le_bytes());
            buf[4..8].copy_from_slice(&ee_ptr.to_le_bytes());
            buf[8..12].copy_from_slice(&size.to_le_bytes());
            buf[12..16].copy_from_slice(&mis.to_le_bytes());
            buf[16..16 + inline.len()].copy_from_slice(inline);
            buf
        }

        // Case 0: 16-byte-aligned write (mis=0, stale inline junk must be ignored).
        let mut case0 = fio_write_arg(1, 0x0024_0000, CASE0_TEXT.len() as u32, 0, &[]);
        case0[16..32].fill(0xAA);
        let cases: [[u8; 32]; 5] = [
            case0,
            // 1: unaligned write (mis=8, head inline + 21-byte tail in EE RAM at +8)
            fio_write_arg(1, 0x0024_0048, CASE1_TEXT.len() as u32, 8, &CASE1_TEXT[..8]),
            // 2: small fully-inline write (mis=4, size=4)
            fio_write_arg(1, 0x0024_008C, CASE2_TEXT.len() as u32, 4, CASE2_TEXT),
            // 3: stderr write (fd=2, mis=0)
            fio_write_arg(2, 0x0024_00C0, CASE3_TEXT.len() as u32, 0, &[]),
            // 4: non-TTY fd=99 (returns -1, emits 0 bytes)
            fio_write_arg(99, 0x0024_0100, CASE4_TEXT.len() as u32, 0, &[]),
        ];

        for (idx, arg_bytes) in cases.iter().enumerate() {
            let i = idx as u32;
            let pkt_addr = call_base + i * 0x100;
            let arg_addr = pkt_addr + 0x40;
            let sdd_addr = pkt_addr + 0x80;
            wr(
                &mut m.bus.ram,
                pkt_addr,
                &SifRpcCallPkt {
                    rec_id: 0x100 + i,
                    pkt_addr,
                    rpc_id: 0x200 + i,
                    client: 0x0018_0000,
                    rpc_number: 3,
                    send_size: 32,
                    receive: ee_rx_replies + i * 0x10,
                    recv_size: 4,
                    rmode: 1,
                    server: 0,
                }
                .to_bytes(),
            );
            wr(&mut m.bus.ram, arg_addr, arg_bytes);
            wr(
                &mut m.bus.ram,
                sdd_addr,
                &SifDmaTransfer { src: arg_addr, dest: 0, size: 32, attr: 0 }.to_bytes(),
            );
            wr(
                &mut m.bus.ram,
                sdd_addr + 16,
                &SifDmaTransfer { src: pkt_addr, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
            );
        }

        let mut sink = Vec::new();
        let summary = m.run_headless_with_options(RunOptions {
            max_frames: 2,
            max_cycles: Some(5_000_000),
            exit_pc: Some(exit_pc),
            kputchar_sink: Some(&mut sink),
            iop_tty_ring: Some(IopTtyRing::BIOS_DEFAULT),
            ..RunOptions::default()
        });
        assert_eq!(summary.stop, StopReason::Exited, "stopped at 0x{:08X}", summary.pc);

        // Verify exact byte-for-byte `IopTtyRing::BIOS_DEFAULT` output.
        let mut expected_out = Vec::new();
        expected_out.extend_from_slice(CASE0_TEXT);
        expected_out.extend_from_slice(CASE1_TEXT);
        expected_out.extend_from_slice(CASE2_TEXT);
        expected_out.extend_from_slice(CASE3_TEXT);
        assert_eq!(sink, expected_out);

        // Verify exact `i32` return values and clean zeroed padding words in EE `receive`.
        let expected_rets = [24i32, 29, 4, 11, -1];
        for (idx, &expected_ret) in expected_rets.iter().enumerate() {
            let base = ee_rx_replies + (idx as u32) * 0x10;
            let got = m.read32(base, m.now).0 as i32;
            assert_eq!(got, expected_ret, "FILEIO write case {idx} return value");
            assert_eq!(m.read32(base + 4, m.now).0, 0);
            assert_eq!(m.read32(base + 8, m.now).0, 0);
            assert_eq!(m.read32(base + 12, m.now).0, 0);
        }

        // Verify Case 0's `CALL` `REND` preserved original `rec_id`/`pkt_addr`/`rpc_id`/`client`
        // despite `sceSifGetOtherData`'s `REND` overwriting `SMCOM` with `0xDEAD_000x`!
        let r0 = captured_rend0_addr as usize;
        let rend0_raw: [u8; 48] = m.bus.ram[r0..r0 + 48].try_into().unwrap();
        let rend0 = SifRpcRendPkt::from_bytes(&rend0_raw);
        assert_eq!(rend0.header.cid, SIF_CMD_RPC_END);
        assert_eq!(rend0.rec_id, 0x100);
        assert_eq!(rend0.pkt_addr, call_base);
        assert_eq!(rend0.rpc_id, 0x200);
        assert_eq!(rend0.client, 0x0018_0000);
        assert_eq!(rend0.trigger_cid, SIF_CMD_RPC_CALL);
    }

    /// Builds a minimal ELF32 MIPS IRX that includes a `PT_IOPMOD` (`0x7000_0080`)
    /// program header at `PH[0]` before `PT_LOAD` at `PH[1]`, verifying that
    /// `MODLOAD`/`LOADCORE` skip `PT_IOPMOD` and set `$gp = load_base + gp_off`.
    fn build_iopmod_gp_test_irx(sentinel_addr: u32, gp_off: u32) -> Vec<u8> {
        use ps2_bios::mips::{Assembler, reg};
        // Code: stores `($gp - gp_off)` + `0x5544_0000`? Even better: stores
        // `($gp)` at `sentinel_addr` and `0x5544_4631` at `sentinel_addr + 4`,
        // then returns 1.
        let mut a = Assembler::new(0);
        a.li32(reg::T0, sentinel_addr);
        a.sw(reg::GP, reg::T0, 0);
        a.li32(reg::T1, 0x5544_4631);
        a.sw(reg::T1, reg::T0, 4);
        a.addiu(reg::V0, reg::ZERO, 1);
        a.jr(reg::RA);
        a.nop();
        let code = a.finish();

        // Layout:
        //   0x00..0x34: Elf32_Ehdr (52 B)
        //   0x34..0x54: PH[0] PT_IOPMOD (32 B)
        //   0x54..0x74: PH[1] PT_LOAD (32 B)
        //   0x74..0x94: iopmod struct (32 B): id=0, entry=0, gp=gp_off, ...
        //   0x94..    : code
        let iopmod_off: u32 = 52 + 64;
        let code_off: u32 = iopmod_off + 32;
        let mut out = vec![0u8; code_off as usize + code.len()];
        out[0..4].copy_from_slice(b"\x7FELF");
        out[4] = 1;
        out[5] = 1;
        out[6] = 1;
        out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        out[18..20].copy_from_slice(&8u16.to_le_bytes()); // EM_MIPS
        out[20..24].copy_from_slice(&1u32.to_le_bytes());
        out[24..28].copy_from_slice(&0u32.to_le_bytes()); // e_entry = 0
        out[28..32].copy_from_slice(&52u32.to_le_bytes()); // e_phoff
        out[40..42].copy_from_slice(&52u16.to_le_bytes());
        out[42..44].copy_from_slice(&32u16.to_le_bytes());
        out[44..46].copy_from_slice(&2u16.to_le_bytes()); // e_phnum = 2

        // PH[0]: PT_IOPMOD
        let ph0 = 52;
        out[ph0..ph0 + 4].copy_from_slice(&0x7000_0080u32.to_le_bytes());
        out[ph0 + 4..ph0 + 8].copy_from_slice(&iopmod_off.to_le_bytes());
        out[ph0 + 16..ph0 + 20].copy_from_slice(&32u32.to_le_bytes());
        out[ph0 + 20..ph0 + 24].copy_from_slice(&32u32.to_le_bytes());

        // PH[1]: PT_LOAD
        let ph1 = 52 + 32;
        out[ph1..ph1 + 4].copy_from_slice(&1u32.to_le_bytes());
        out[ph1 + 4..ph1 + 8].copy_from_slice(&code_off.to_le_bytes());
        out[ph1 + 16..ph1 + 20].copy_from_slice(&(code.len() as u32).to_le_bytes());
        out[ph1 + 20..ph1 + 24].copy_from_slice(&(code.len() as u32).to_le_bytes());
        out[ph1 + 24..ph1 + 28].copy_from_slice(&7u32.to_le_bytes());
        out[ph1 + 28..ph1 + 32].copy_from_slice(&16u32.to_le_bytes());

        // iopmod struct at `iopmod_off`: { id (+0), entry (+4), gp (+8), text (+12) }
        let im = iopmod_off as usize;
        out[im + 8..im + 12].copy_from_slice(&gp_off.to_le_bytes());
        out[im + 12..im + 16].copy_from_slice(&(code.len() as u32).to_le_bytes());

        out[code_off as usize..].copy_from_slice(&code);
        out
    }

    #[test]
    fn ps2_bios_udnl_ioprp_reboot_replaces_module_and_preserves_version_and_smflg() {
        use ps2_bios::irx::{EXPORT_NAME_LOADCORE, EXPORT_NAME_SIFMAN, IrxBuilder};
        use ps2_bios::mips::{Assembler, reg};
        use ps2_bios::romdir::align16;
        use ps2_bios::sif_rpc::{
            SID_LOADFILE, SIF_CMD_RESET, SifCmdHeader, SifDmaTransfer, SifRpcBindPkt,
            SifRpcCallPkt, encode_init_pkt,
        };

        // 1. Build replacement `EESYNC` IRX: writes 0x5544_4E4C ("UDNL") to IOP
        //    RAM 0x001E_1000 and installs the standard SMFLG |= 0x40000 callback.
        let custom_eesync = {
            let mut b = IrxBuilder::new();
            let lbl_start = b.asm.new_label();
            let lbl_cb = b.asm.new_label();
            let lc = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x14]);
            let sm = b.emit_import_table(EXPORT_NAME_SIFMAN, 0x0101, &[0x18]);
            b.asm.bind(lbl_start);
            b.asm.addiu(reg::SP, reg::SP, -16);
            b.asm.sw(reg::RA, reg::SP, 0);
            b.asm.li32(reg::T0, 0x001E_1000);
            b.asm.li32(reg::T1, 0x5544_4E4C);
            b.asm.sw(reg::T1, reg::T0, 0);
            b.la_reloc(reg::A0, lbl_cb);
            b.asm.addiu(reg::A1, reg::ZERO, 2);
            b.asm.mov(reg::A2, reg::ZERO);
            b.jal_reloc(lc[0]);
            b.asm.nop();
            b.asm.mov(reg::V0, reg::ZERO);
            b.asm.lw(reg::RA, reg::SP, 0);
            b.asm.addiu(reg::SP, reg::SP, 16);
            b.asm.jr(reg::RA);
            b.asm.nop();
            b.asm.bind(lbl_cb);
            b.asm.addiu(reg::SP, reg::SP, -16);
            b.asm.sw(reg::RA, reg::SP, 0);
            b.asm.li32(reg::A0, 0x0004_0000);
            b.jal_reloc(sm[0]);
            b.asm.nop();
            b.asm.mov(reg::V0, reg::ZERO);
            b.asm.lw(reg::RA, reg::SP, 0);
            b.asm.addiu(reg::SP, reg::SP, 16);
            b.asm.jr(reg::RA);
            b.asm.nop();
            b.finish_elf(lbl_start)
        };

        // 2. Build replacement on-demand `SIO2MAN` IRX: writes 0x4F56_4C59 ("OVLY")
        //    to IOP RAM 0x001E_1004 when loaded via `MODLOAD 06h` after reboot.
        let custom_sio2man = {
            let mut b = IrxBuilder::new();
            let lbl_start = b.asm.new_label();
            b.asm.bind(lbl_start);
            b.asm.li32(reg::T0, 0x001E_1004);
            b.asm.li32(reg::T1, 0x4F56_4C59);
            b.asm.sw(reg::T1, reg::T0, 0);
            b.asm.mov(reg::V0, reg::ZERO);
            b.asm.jr(reg::RA);
            b.asm.nop();
            b.finish_elf(lbl_start)
        };

        // 3. Pack synthetic `IOPRP250.IMG` with ROMDIR starting at offset 0.
        let romdir_entries: [(&str, u32); 6] = [
            ("RESET", 0),
            ("ROMDIR", 6 * 16),
            ("EXTINFO", 0),
            ("EESYNC", custom_eesync.len() as u32),
            ("SIO2MAN", custom_sio2man.len() as u32),
            ("", 0),
        ];
        let mut ioprp = Vec::new();
        for (name, size) in romdir_entries {
            let mut rec = [0u8; 16];
            rec[..name.len()].copy_from_slice(name.as_bytes());
            rec[12..16].copy_from_slice(&size.to_le_bytes());
            ioprp.extend_from_slice(&rec);
        }
        ioprp.extend_from_slice(&custom_eesync);
        ioprp.resize(align16(ioprp.len()), 0);
        ioprp.extend_from_slice(&custom_sio2man);
        ioprp.resize(align16(ioprp.len()), 0);

        let iso = build_single_file_iso("IOPRP250.IMG;1", &ioprp);

        // 4. EE program: clear SMFLG, send SIF_CMD_RESET for IOPRP250.IMG, wait
        //    for SMFLG |= 0x70000, SIF_CMD_INIT, bind LOADFILE, query FFh
        //    ("2500"), load `rom0:SIO2MAN` (hits IOPRP overlay!), and exit.
        let entry = 0x0010_0000u32;
        let data_base = 0x0020_0000u32;
        let pkt_reset = data_base;
        let pkt_init = data_base + 0x80;
        let pkt_bind = data_base + 0xC0;
        let pkt_call = data_base + 0x100;
        let payload_buf = data_base + 0x140;
        let sdd_reset = data_base + 0x400;
        let sdd_init = data_base + 0x420;
        let sdd_bind = data_base + 0x440;
        let sdd_call = data_base + 0x460;
        let ee_rx_rend = 0x0021_0000u32;
        let ee_rx_reply = 0x0022_0000u32;
        let out_ver = 0x0023_0000u32;
        let out_mod = 0x0023_0004u32;

        let mut data = vec![0u8; 0x500];
        let mut reset_pkt = [0u8; 96];
        reset_pkt[0..16].copy_from_slice(
            &SifCmdHeader { psize: 96, dsize: 0, dest: 0, cid: SIF_CMD_RESET, opt: 0 }.to_bytes(),
        );
        let reset_cmd = b"rom0:UDNL cdrom0:\\IOPRP250.IMG;1\0";
        reset_pkt[16..20].copy_from_slice(&(reset_cmd.len() as u32).to_le_bytes());
        reset_pkt[24..24 + reset_cmd.len()].copy_from_slice(reset_cmd);
        data[0x000..0x060].copy_from_slice(&reset_pkt);
        data[0x080..0x0A0].copy_from_slice(&encode_init_pkt(0, ee_rx_rend));
        data[0x0C0..0x0F0].copy_from_slice(
            &SifRpcBindPkt {
                rec_id: 1,
                pkt_addr: pkt_bind,
                rpc_id: 1,
                client: 0x0018_0000,
                sid: SID_LOADFILE,
            }
            .to_bytes(),
        );
        data[0x100..0x140].copy_from_slice(
            &SifRpcCallPkt {
                rec_id: 2,
                pkt_addr: pkt_call,
                rpc_id: 2,
                client: 0x0018_0000,
                rpc_number: 0xFF,
                send_size: 16,
                receive: ee_rx_reply,
                recv_size: 16,
                rmode: 0,
                server: 0,
            }
            .to_bytes(),
        );
        let sio_path = b"rom0:SIO2MAN\0";
        data[0x140..0x140 + sio_path.len()].copy_from_slice(sio_path);
        let iop_recv = ps2_bios::iop_state::IOP_SIF1_RECV_ADDR;
        data[0x400..0x410].copy_from_slice(
            &SifDmaTransfer { src: pkt_reset, dest: iop_recv, size: 96, attr: 0 }.to_bytes(),
        );
        data[0x420..0x430].copy_from_slice(
            &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
        );
        data[0x440..0x450].copy_from_slice(
            &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
        );
        data[0x460..0x470].copy_from_slice(
            &SifDmaTransfer { src: payload_buf, dest: 0, size: 32, attr: 0 }.to_bytes(),
        );
        data[0x470..0x480].copy_from_slice(
            &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
        );

        let emit_tx = |p: &mut Assembler, sdd_addr: u32, len: i16, wait_sif0: bool| {
            if wait_sif0 {
                p.li32(reg::T0, 0xB000_E010);
                p.addiu(reg::T1, reg::ZERO, 1 << 5);
                p.sw(reg::T1, reg::T0, 0);
                p.addiu(reg::V1, reg::ZERO, 0x78);
                p.syscall();
            }
            p.li32(reg::A0, sdd_addr);
            p.addiu(reg::A1, reg::ZERO, len);
            p.addiu(reg::V1, reg::ZERO, 0x77);
            p.syscall();
            p.mov(reg::S0, reg::V0);
            let wt = p.here();
            p.mov(reg::A0, reg::S0);
            p.addiu(reg::V1, reg::ZERO, 0x76);
            p.syscall();
            p.bgez(reg::V0, wt);
            p.nop();
            if wait_sif0 {
                let wrx = p.here();
                p.li32(reg::T0, 0xB000_E010);
                p.lw(reg::T1, reg::T0, 0);
                p.andi(reg::T1, reg::T1, 1 << 5);
                p.beq(reg::T1, reg::ZERO, wrx);
                p.nop();
                p.addiu(reg::T1, reg::ZERO, 1 << 5);
                p.sw(reg::T1, reg::T0, 0);
            }
        };

        let mut p = Assembler::new(entry);
        // Clear EE SMFLG 0x70000 (W1C) and send SIF_CMD_RESET.
        p.li32(reg::T0, 0xB000_F230);
        p.li32(reg::T1, 0x0007_0000);
        p.sw(reg::T1, reg::T0, 0);
        emit_tx(&mut p, sdd_reset, 1, false);

        // Wait until full UDNL/IOPRP reboot re-asserts SMFLG |= 0x70000!
        let wait_smflg = p.here();
        p.li32(reg::T0, 0xB000_F230);
        p.lw(reg::T1, reg::T0, 0);
        p.li32(reg::T2, 0x0007_0000);
        p.and(reg::T1, reg::T1, reg::T2);
        p.bne(reg::T1, reg::T2, wait_smflg);
        p.nop();

        // SIF_CMD_INIT + BIND LOADFILE + CALL FFh + CALL 00h ("rom0:SIO2MAN").
        emit_tx(&mut p, sdd_init, 1, false);
        p.addiu(reg::T3, reg::ZERO, 2000);
        let sp_init = p.here();
        p.addiu(reg::T3, reg::T3, -1);
        p.bne(reg::T3, reg::ZERO, sp_init);
        p.nop();
        emit_tx(&mut p, sdd_bind, 1, true);
        p.li32(reg::T0, ee_rx_rend | 0x2000_0000);
        p.lw(reg::T1, reg::T0, 36);
        p.lw(reg::T2, reg::T0, 40);
        p.li32(reg::T3, pkt_call | 0x2000_0000);
        p.sw(reg::T1, reg::T3, 52);
        p.li32(reg::T4, sdd_call | 0x2000_0000);
        p.sw(reg::T2, reg::T4, 4);

        // Call LOADFILE FFh (version word).
        emit_tx(&mut p, sdd_call, 2, true);
        p.li32(reg::T0, ee_rx_reply | 0x2000_0000);
        p.lw(reg::T1, reg::T0, 0);
        p.li32(reg::T2, out_ver | 0x2000_0000);
        p.sw(reg::T1, reg::T2, 0);

        // Call LOADFILE 00h ("rom0:SIO2MAN" -> hits IOPRP250.IMG overlay!).
        p.li32(reg::T0, pkt_call | 0x2000_0000);
        p.sw(reg::ZERO, reg::T0, 32); // fno = 0
        p.addiu(reg::T1, reg::ZERO, 32);
        p.sw(reg::T1, reg::T0, 36); // send_size = 32
        emit_tx(&mut p, sdd_call, 2, true);
        p.li32(reg::T0, ee_rx_reply | 0x2000_0000);
        p.lw(reg::T1, reg::T0, 0);
        p.li32(reg::T2, out_mod | 0x2000_0000);
        p.sw(reg::T1, reg::T2, 0);

        p.addiu(reg::V1, reg::ZERO, 0x04);
        p.syscall();
        let spin = p.here();
        p.beq(reg::ZERO, reg::ZERO, spin);
        p.nop();
        let code = p.finish();

        let elf_bytes = elf::build_test_elf(
            entry,
            &[(entry, &code, code.len() as u32), (data_base, &data, data.len() as u32)],
        );
        let mut m = Machine::new(PowerOn::default(), false);
        m.attach_iso_bytes(iso);
        let (_, exit_pc) = m
            .load_elf_with_bios(&elf_bytes, PowerOn::default(), DEFAULT_SIDELOAD_SP)
            .expect("bios boot");
        let summary = m.run_headless_with_options(RunOptions {
            max_frames: 60,
            max_cycles: Some(300_000_000),
            exit_pc: Some(exit_pc),
            ..RunOptions::default()
        });
        assert_eq!(
            summary.stop,
            StopReason::Exited,
            "stopped at ee_pc=0x{:08X} iop_pc=0x{:08X} smflg=0x{:08X} udnl_cnt={} img0=(0x{:08X},0x{:08X},0x{:08X}) boot_mode={} eesync=0x{:08X}",
            summary.pc,
            m.iop.cpu.pc,
            m.sif.smflg,
            m.iop.read_ram32(0x0884),
            m.iop.read_ram32(0x0888),
            m.iop.read_ram32(0x088C),
            m.iop.read_ram32(0x0890),
            m.iop.read_ram32(0x0710),
            m.iop.read_ram32(0x001E_1000),
        );
        assert_eq!(m.sif.smflg & 0x0007_0000, 0x0007_0000, "SMFLG |= 70000h after UDNL reboot");
        assert_eq!(
            m.read32(out_ver, m.now).0,
            u32::from_le_bytes(*b"2500"),
            "STATE_IOP_RP_VERSION preserved across reboot"
        );
        assert!(
            (m.read32(out_mod, m.now).0 as i32) > 0,
            "MODLOAD 06h loaded replacement SIO2MAN from IOPRP"
        );
        assert_eq!(
            m.iop.read_ram32(0x001E_1000),
            0x5544_4E4C,
            "replacement EESYNC from IOPRP250.IMG ran during overlay boot"
        );
        assert_eq!(
            m.iop.read_ram32(0x001E_1004),
            0x4F56_4C59,
            "replacement SIO2MAN from IOPRP250.IMG ran via MODLOAD 06h"
        );
    }

    #[test]
    fn ps2_bios_cdvdman_udf_lookup_loadfile_elf_and_no_disc_fast_return() {
        use ps2_bios::mips::{Assembler, reg};
        use ps2_bios::sif_rpc::{
            SID_LOADFILE, SifDmaTransfer, SifRpcBindPkt, SifRpcCallPkt, encode_init_pkt,
        };

        const SEC: usize = forge_disc::DVD_SECTOR;

        // Build a valid ECMA-167 / OSTA UDF image (no ISO 9660 PVD at sector 16):
        //   - Root dir (block 1 FE, block 2 extent) has subdir "MODULES" (CS0-8) and "HELLO.ELF" (CS0-8)
        //   - Subdir "MODULES" (block 3 FE, inline ad_type=3) has "TEST.IRX" (CS0-16)
        //   - "TEST.IRX" (block 4 FE, block 5 data) has PT_IOPMOD with gp_off = 0x1234
        //   - "HELLO.ELF" (block 6 FE, block 7 data) is a valid EE ELF at 0x0015_0000
        let test_irx = build_iopmod_gp_test_irx(0x001E_2000, 0x1234);
        let ee_payload: [u8; 16] = [
            0x78, 0x56, 0x34, 0x12, 0xEF, 0xBE, 0xAD, 0xDE, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
            0x77, 0x88,
        ];
        let hello_elf = elf::build_test_elf(0x0015_0000, &[(0x0015_0000, &ee_payload, 32)]);

        let mut udf = vec![0u8; 280 * SEC];
        let write_tag = |sec: &mut [u8], id: u16, loc: u32| {
            sec[0..2].copy_from_slice(&id.to_le_bytes());
            sec[2..4].copy_from_slice(&2u16.to_le_bytes());
            sec[12..16].copy_from_slice(&loc.to_le_bytes());
        };
        let push_fid = |buf: &mut Vec<u8>, is_dir: bool, icb_blk: u32, cs0: &[u8]| {
            let fid_len = (38 + cs0.len() + 3) & !3;
            let start = buf.len();
            buf.resize(start + fid_len, 0);
            let f = &mut buf[start..start + fid_len];
            f[0..2].copy_from_slice(&257u16.to_le_bytes()); // TAG_FILE_IDENTIFIER
            f[18] = if is_dir { 0x02 } else { 0x00 };
            f[19] = cs0.len() as u8;
            f[20..24].copy_from_slice(&2048u32.to_le_bytes());
            f[24..28].copy_from_slice(&icb_blk.to_le_bytes());
            f[38..38 + cs0.len()].copy_from_slice(cs0);
        };

        // VRS at sectors 16..18 (BEA01, NSR02, TEA01; no ISO 9660 CD001).
        udf[16 * SEC + 1..16 * SEC + 6].copy_from_slice(b"BEA01");
        udf[17 * SEC + 1..17 * SEC + 6].copy_from_slice(b"NSR02");
        udf[18 * SEC + 1..18 * SEC + 6].copy_from_slice(b"TEA01");

        // AVDP at sector 256 -> MVDS at sector 32 (len = 4 * 2048).
        {
            let s = &mut udf[256 * SEC..257 * SEC];
            write_tag(s, 2, 256);
            s[16..20].copy_from_slice(&(4 * SEC as u32).to_le_bytes());
            s[20..24].copy_from_slice(&32u32.to_le_bytes());
        }
        // MVDS[0] (sector 32): Partition Descriptor (tag 5, part_start = 260).
        {
            let s = &mut udf[32 * SEC..33 * SEC];
            write_tag(s, 5, 32);
            s[188..192].copy_from_slice(&260u32.to_le_bytes());
            s[192..196].copy_from_slice(&20u32.to_le_bytes());
        }
        // MVDS[1] (sector 33): Logical Volume Descriptor (tag 6, FSD block = 0).
        {
            let s = &mut udf[33 * SEC..34 * SEC];
            write_tag(s, 6, 33);
            s[212..216].copy_from_slice(&(SEC as u32).to_le_bytes());
            s[248..252].copy_from_slice(&(SEC as u32).to_le_bytes());
            s[252..256].copy_from_slice(&0u32.to_le_bytes()); // FSD block 0
        }
        // MVDS[2] (sector 34): Terminating Descriptor (tag 8).
        write_tag(&mut udf[34 * SEC..35 * SEC], 8, 34);

        // Partition block 0 (sector 260): File Set Descriptor (tag 256, root ICB = block 1).
        {
            let s = &mut udf[260 * SEC..261 * SEC];
            write_tag(s, 256, 0);
            s[400..404].copy_from_slice(&(SEC as u32).to_le_bytes());
            s[404..408].copy_from_slice(&1u32.to_le_bytes());
        }
        // Partition block 2 (sector 262): Root directory FIDs (extent-backed).
        let mut root_fids = Vec::new();
        push_fid(&mut root_fids, true, 3, b"\x08MODULES");
        push_fid(&mut root_fids, false, 6, b"\x08HELLO.ELF");
        udf[262 * SEC..262 * SEC + root_fids.len()].copy_from_slice(&root_fids);

        // Partition block 1 (sector 261): Root directory File Entry (tag 261, ad_type=0).
        {
            let s = &mut udf[261 * SEC..262 * SEC];
            write_tag(s, 261, 1);
            s[27] = 4; // directory
            s[34..36].copy_from_slice(&0u16.to_le_bytes()); // short_ad
            s[56..60].copy_from_slice(&(root_fids.len() as u32).to_le_bytes());
            s[172..176].copy_from_slice(&8u32.to_le_bytes());
            s[176..180].copy_from_slice(&(root_fids.len() as u32).to_le_bytes());
            s[180..184].copy_from_slice(&2u32.to_le_bytes()); // block 2
        }
        // Partition block 3 (sector 263): MODULES dir FE (inline ad_type=3, CS0-16 name "TEST.IRX").
        {
            let mut cs16 = vec![16u8];
            for &ch in b"TEST.IRX" {
                cs16.push(0);
                cs16.push(ch);
            }
            let mut sub_fids = Vec::new();
            push_fid(&mut sub_fids, false, 4, &cs16);
            let s = &mut udf[263 * SEC..264 * SEC];
            write_tag(s, 261, 3);
            s[27] = 4;
            s[34..36].copy_from_slice(&3u16.to_le_bytes()); // inline ad_type = 3
            s[56..60].copy_from_slice(&(sub_fids.len() as u32).to_le_bytes());
            s[172..176].copy_from_slice(&(sub_fids.len() as u32).to_le_bytes());
            s[176..176 + sub_fids.len()].copy_from_slice(&sub_fids);
        }
        // Partition block 4 (sector 264): TEST.IRX File Entry (block 5).
        {
            let s = &mut udf[264 * SEC..265 * SEC];
            write_tag(s, 261, 4);
            s[27] = 5;
            s[34..36].copy_from_slice(&0u16.to_le_bytes());
            s[56..60].copy_from_slice(&(test_irx.len() as u32).to_le_bytes());
            s[172..176].copy_from_slice(&8u32.to_le_bytes());
            s[176..180].copy_from_slice(&(test_irx.len() as u32).to_le_bytes());
            s[180..184].copy_from_slice(&5u32.to_le_bytes());
        }
        udf[265 * SEC..265 * SEC + test_irx.len()].copy_from_slice(&test_irx);

        // Partition block 6 (sector 266): HELLO.ELF File Entry (block 7).
        {
            let s = &mut udf[266 * SEC..267 * SEC];
            write_tag(s, 261, 6);
            s[27] = 5;
            s[34..36].copy_from_slice(&0u16.to_le_bytes());
            s[56..60].copy_from_slice(&(hello_elf.len() as u32).to_le_bytes());
            s[172..176].copy_from_slice(&8u32.to_le_bytes());
            s[176..180].copy_from_slice(&(hello_elf.len() as u32).to_le_bytes());
            s[180..184].copy_from_slice(&7u32.to_le_bytes());
        }
        udf[267 * SEC..267 * SEC + hello_elf.len()].copy_from_slice(&hello_elf);

        // EE test program: bind LOADFILE, call fno=00h for `cdrom0:\MODULES\TEST.IRX;1`,
        // then call fno=01h (SifLoadElf) for `cdrom0:\HELLO.ELF;1`, and exit.
        let entry = 0x0010_0000u32;
        let data_base = 0x0020_0000u32;
        let pkt_init = data_base;
        let pkt_bind = data_base + 0x40;
        let pkt_call = data_base + 0x80;
        let payload_irx = data_base + 0x100;
        let payload_elf = data_base + 0x180;
        let sdd_init = data_base + 0x400;
        let sdd_bind = data_base + 0x420;
        let sdd_call = data_base + 0x440;
        let ee_rx_rend = 0x0021_0000u32;
        let ee_rx_reply = 0x0022_0000u32;
        let out_mod = 0x0023_0000u32;
        let out_entry = 0x0023_0004u32;

        let mut data = vec![0u8; 0x500];
        let iop_recv = ps2_bios::iop_state::IOP_SIF1_RECV_ADDR;
        data[0x000..0x020].copy_from_slice(&encode_init_pkt(0, ee_rx_rend));
        data[0x040..0x070].copy_from_slice(
            &SifRpcBindPkt {
                rec_id: 1,
                pkt_addr: pkt_bind,
                rpc_id: 1,
                client: 0x0018_0000,
                sid: SID_LOADFILE,
            }
            .to_bytes(),
        );
        data[0x080..0x0C0].copy_from_slice(
            &SifRpcCallPkt {
                rec_id: 2,
                pkt_addr: pkt_call,
                rpc_id: 2,
                client: 0x0018_0000,
                rpc_number: 0,
                send_size: 64,
                receive: ee_rx_reply,
                recv_size: 16,
                rmode: 0,
                server: 0,
            }
            .to_bytes(),
        );
        let p_irx = b"cdrom0:\\MODULES\\TEST.IRX;1\0";
        data[0x100..0x100 + p_irx.len()].copy_from_slice(p_irx);
        let p_elf = b"cdrom0:\\HELLO.ELF;1\0";
        data[0x180..0x180 + p_elf.len()].copy_from_slice(p_elf);
        data[0x400..0x410].copy_from_slice(
            &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
        );
        data[0x420..0x430].copy_from_slice(
            &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
        );
        data[0x440..0x450].copy_from_slice(
            &SifDmaTransfer { src: payload_irx, dest: 0, size: 64, attr: 0 }.to_bytes(),
        );
        data[0x450..0x460].copy_from_slice(
            &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
        );

        let emit_tx = |p: &mut Assembler, sdd_addr: u32, len: i16, wait_sif0: bool| {
            if wait_sif0 {
                p.li32(reg::T0, 0xB000_E010);
                p.addiu(reg::T1, reg::ZERO, 1 << 5);
                p.sw(reg::T1, reg::T0, 0);
                p.addiu(reg::V1, reg::ZERO, 0x78);
                p.syscall();
            }
            p.li32(reg::A0, sdd_addr);
            p.addiu(reg::A1, reg::ZERO, len);
            p.addiu(reg::V1, reg::ZERO, 0x77);
            p.syscall();
            p.mov(reg::S0, reg::V0);
            let wt = p.here();
            p.mov(reg::A0, reg::S0);
            p.addiu(reg::V1, reg::ZERO, 0x76);
            p.syscall();
            p.bgez(reg::V0, wt);
            p.nop();
            if wait_sif0 {
                let wrx = p.here();
                p.li32(reg::T0, 0xB000_E010);
                p.lw(reg::T1, reg::T0, 0);
                p.andi(reg::T1, reg::T1, 1 << 5);
                p.beq(reg::T1, reg::ZERO, wrx);
                p.nop();
                p.addiu(reg::T1, reg::ZERO, 1 << 5);
                p.sw(reg::T1, reg::T0, 0);
            }
        };

        let mut p = Assembler::new(entry);
        emit_tx(&mut p, sdd_init, 1, false);
        p.addiu(reg::T3, reg::ZERO, 2000);
        let sp = p.here();
        p.addiu(reg::T3, reg::T3, -1);
        p.bne(reg::T3, reg::ZERO, sp);
        p.nop();
        emit_tx(&mut p, sdd_bind, 1, true);
        p.li32(reg::T0, ee_rx_rend | 0x2000_0000);
        p.lw(reg::T1, reg::T0, 36);
        p.lw(reg::T2, reg::T0, 40);
        p.li32(reg::T3, pkt_call | 0x2000_0000);
        p.sw(reg::T1, reg::T3, 52);
        p.li32(reg::T4, sdd_call | 0x2000_0000);
        p.sw(reg::T2, reg::T4, 4);

        // Call LOADFILE fno=00h (`cdrom0:\MODULES\TEST.IRX;1`).
        emit_tx(&mut p, sdd_call, 2, true);
        p.li32(reg::T0, ee_rx_reply | 0x2000_0000);
        p.lw(reg::T1, reg::T0, 0);
        p.li32(reg::T2, out_mod | 0x2000_0000);
        p.sw(reg::T1, reg::T2, 0);

        // Call LOADFILE fno=01h (`SifLoadElf` for `cdrom0:\HELLO.ELF;1`).
        p.li32(reg::T0, pkt_call | 0x2000_0000);
        p.addiu(reg::T1, reg::ZERO, 1);
        p.sw(reg::T1, reg::T0, 32); // fno = 1
        p.li32(reg::T0, sdd_call | 0x2000_0000);
        p.li32(reg::T1, payload_elf);
        p.sw(reg::T1, reg::T0, 0);
        emit_tx(&mut p, sdd_call, 2, true);
        p.li32(reg::T0, ee_rx_reply | 0x2000_0000);
        p.lw(reg::T1, reg::T0, 0);
        p.li32(reg::T2, out_entry | 0x2000_0000);
        p.sw(reg::T1, reg::T2, 0);

        p.addiu(reg::V1, reg::ZERO, 0x04);
        p.syscall();
        let halt = p.here();
        p.beq(reg::ZERO, reg::ZERO, halt);
        p.nop();
        let code = p.finish();

        let elf_bytes = elf::build_test_elf(
            entry,
            &[(entry, &code, code.len() as u32), (data_base, &data, data.len() as u32)],
        );

        // Run with UDF disc attached.
        let mut m = Machine::new(PowerOn::default(), false);
        m.attach_iso_bytes(udf);
        let (_, exit_pc) = m
            .load_elf_with_bios(&elf_bytes, PowerOn::default(), DEFAULT_SIDELOAD_SP)
            .expect("bios boot");
        let summary = m.run_headless_with_options(RunOptions {
            max_frames: 60,
            max_cycles: Some(300_000_000),
            exit_pc: Some(exit_pc),
            ..RunOptions::default()
        });
        let dbg_mod =
            u32::from_le_bytes(m.ram()[out_mod as usize..out_mod as usize + 4].try_into().unwrap());
        let dbg_ent = u32::from_le_bytes(
            m.ram()[out_entry as usize..out_entry as usize + 4].try_into().unwrap(),
        );
        assert_eq!(
            summary.stop,
            StopReason::Exited,
            "UDF run stopped at ee_pc=0x{:08X} iop_pc=0x{:08X} out_mod=0x{:08X} out_entry=0x{:08X} gp=0x{:08X} sent=0x{:08X}",
            summary.pc,
            m.iop.cpu.pc,
            dbg_mod,
            dbg_ent,
            m.iop.read_ram32(0x001E_2000),
            m.iop.read_ram32(0x001E_2004),
        );
        let mod_id = m.read32(out_mod, m.now).0;
        assert!((mod_id as i32) > 0, "UDF TEST.IRX loaded");
        assert_eq!(m.iop.read_ram32(0x001E_2004), 0x5544_4631, "UDF TEST.IRX executed");
        let load_base =
            m.iop.read_ram32(ps2_bios::iop_state::STATE_MODLOAD_TABLE as u32 + (mod_id - 1) * 8);
        let observed_gp = m.iop.read_ram32(0x001E_2000);
        assert_eq!(
            observed_gp,
            load_base + 0x1234,
            "PT_IOPMOD $gp (0x{observed_gp:08X}) must equal load_base (0x{load_base:08X}) + 0x1234"
        );
        assert_eq!(m.read32(out_entry, m.now).0, 0x0015_0000, "LOADFILE 01h returned e_entry");
        assert_eq!(
            &m.ram()[0x0015_0000..0x0015_0010],
            &ee_payload,
            "LOADFILE 01h DMA'd HELLO.ELF payload into EE RAM"
        );
        assert_eq!(&m.ram()[0x0015_0010..0x0015_0020], &[0u8; 16], "LOADFILE 01h zeroed BSS tail");

        // Verify no-disc fast return: with no disc attached, CDVDMAN 0Ah returns
        // 0 immediately (never stalls DMA ch 3) and LOADFILE returns -203 / 0.
        let mut m_nodisc = Machine::new(PowerOn::default(), false);
        let (_, exit_pc2) = m_nodisc
            .load_elf_with_bios(&elf_bytes, PowerOn::default(), DEFAULT_SIDELOAD_SP)
            .expect("bios boot without disc");
        let summary2 = m_nodisc.run_headless_with_options(RunOptions {
            max_frames: 2,
            max_cycles: Some(5_000_000),
            exit_pc: Some(exit_pc2),
            ..RunOptions::default()
        });
        assert_eq!(summary2.stop, StopReason::Exited, "no-disc run must not block");
        assert_eq!(m_nodisc.read32(out_mod, m_nodisc.now).0 as i32, -203);
        assert_eq!(m_nodisc.read32(out_entry, m_nodisc.now).0, 0);
    }

    #[test]
    fn padman_libpad_vblank_dma_delivers_live_dualshock2_state() {
        use ps2_bios::mips::{Assembler, reg};
        use ps2_bios::sif_rpc::{
            SID_LOADFILE, SID_PADMAN_0, SifDmaTransfer, SifRpcBindPkt, SifRpcCallPkt,
            encode_init_pkt,
        };
        use ps2_sio2::pad::buttons as pad_buttons;

        let bios = ps2_bios::build();
        let mut m = Machine::new(PowerOn::default(), false);
        m.sio2 = ps2_sio2::Sio2::with_default_devices();
        m.sio2.pads[0].input.buttons = !pad_buttons::CROSS;
        m.sio2.pads[0].input.lx = 0x22;
        m.sio2.pads[0].input.pressures[6] = 0xE0; // Cross pressure

        let boot = m.run_until_pc(bios.ee_kernel.launcher_wait_addr, 3, Some(15_000_000));
        assert_eq!(boot.stop, StopReason::ReachedPc);

        let iop_recv = m.read32(0x1000_F210, m.now).0;
        let ee_rx_rend = 0x0021_0000u32;
        let ee_pad_buf = 0x0024_0000u32;
        let ee_reply = 0x0024_1000u32;
        let entry = 0x0010_0000u32;
        let mut cursor = 0x0020_0000u32;
        let alloc = |ram: &mut [u8], cur: &mut u32, data: &[u8]| -> u32 {
            let addr = *cur;
            ram[addr as usize..addr as usize + data.len()].copy_from_slice(data);
            *cur = (*cur + data.len() as u32 + 15) & !15;
            addr
        };
        let pkt_init = alloc(&mut m.bus.ram, &mut cursor, &encode_init_pkt(0, ee_rx_rend));
        let sdd_init = alloc(
            &mut m.bus.ram,
            &mut cursor,
            &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
        );
        let mut p = Assembler::new(entry);
        emit_ee_sif_send_and_wait(&mut p, sdd_init, 1);
        p.li32(reg::T0, 2_000);
        let d0 = p.here();
        p.addiu(reg::T0, reg::T0, -1);
        p.bne(reg::T0, reg::ZERO, d0);
        p.nop();

        let emit_bind = |p: &mut Assembler, ram: &mut [u8], cur: &mut u32, sid: u32| {
            let pkt = alloc(
                ram,
                cur,
                &SifRpcBindPkt { rec_id: 1, pkt_addr: 0, rpc_id: 1, client: 0x0018_0000, sid }
                    .to_bytes(),
            );
            let sdd = alloc(
                ram,
                cur,
                &SifDmaTransfer { src: pkt, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
            );
            emit_ee_sif_rpc_roundtrip(p, sdd, 1);
            p.li32(reg::T0, ee_rx_rend | 0x2000_0000);
            p.lw(reg::S0, reg::T0, 36); // server
            p.lw(reg::S1, reg::T0, 40); // buff
        };
        let emit_call = |p: &mut Assembler,
                         ram: &mut [u8],
                         cur: &mut u32,
                         fno: u32,
                         payload: &[u8],
                         dst: u32,
                         recv_size: u32| {
            let sz = (payload.len() + 15) & !15;
            let mut padded = vec![0u8; sz];
            padded[..payload.len()].copy_from_slice(payload);
            let pay = alloc(ram, cur, &padded);
            let pkt = alloc(
                ram,
                cur,
                &SifRpcCallPkt {
                    rec_id: 2,
                    pkt_addr: 0,
                    rpc_id: 2,
                    client: 0x0018_0000,
                    rpc_number: fno,
                    send_size: sz as u32,
                    receive: dst,
                    recv_size,
                    rmode: 0,
                    server: 0,
                }
                .to_bytes(),
            );
            let mut sdd_bytes = [0u8; 32];
            sdd_bytes[0..16].copy_from_slice(
                &SifDmaTransfer { src: pay, dest: 0, size: sz as u32, attr: 0 }.to_bytes(),
            );
            sdd_bytes[16..32].copy_from_slice(
                &SifDmaTransfer { src: pkt, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
            );
            let sdd = alloc(ram, cur, &sdd_bytes);
            p.li32(reg::T2, pkt | 0x2000_0000);
            p.sw(reg::S0, reg::T2, 52);
            p.li32(reg::T2, sdd | 0x2000_0000);
            p.sw(reg::S1, reg::T2, 4);
            emit_ee_sif_rpc_roundtrip(p, sdd, 2);
        };

        // Load SIO2MAN and PADMAN, then call PadGetModVersion (0x12) and PadPortOpen (0x01).
        emit_bind(&mut p, &mut m.bus.ram, &mut cursor, SID_LOADFILE);
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 0, b"rom0:SIO2MAN\0", ee_reply, 16);
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 0, b"rom0:PADMAN\0", ee_reply, 16);
        emit_bind(&mut p, &mut m.bus.ram, &mut cursor, SID_PADMAN_0);
        let mut init_req = [0u8; 128];
        init_req[0..4].copy_from_slice(&0x12u32.to_le_bytes());
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 1, &init_req, ee_reply, 128);
        let mut open_req = [0u8; 128];
        open_req[0..4].copy_from_slice(&0x01u32.to_le_bytes()); // PadPortOpen
        open_req[16..20].copy_from_slice(&ee_pad_buf.to_le_bytes());
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 1, &open_req, ee_reply + 0x100, 128);
        // Re-arm EE SIF0 destination chain (`78h`) so IOP VBlankStart polls land in `ee_pad_buf`.
        p.addiu(reg::V1, reg::ZERO, 0x78);
        p.syscall();
        let spin = p.here();
        p.beq(reg::ZERO, reg::ZERO, spin);
        p.nop();
        let prog = p.finish();
        m.bus.ram[entry as usize..entry as usize + prog.len()].copy_from_slice(&prog);
        m.ee.pc = entry;
        m.ee.next_pc = entry + 4;
        m.ee.gpr[29].set_lo_u64(0x01FF_FF00);

        // Run 2 full frames so IOP VBlankStart polls update the dual-buffered EE pad DMA struct.
        let _ = m.run_headless_with_options(RunOptions { max_frames: 2, ..RunOptions::default() });

        let init_ret = m.read32(ee_reply + 12, m.now).0;
        let open_ret = m.read32(ee_reply + 0x10C, m.now).0;
        let w0 = m.read32(ee_reply, m.now).0;
        assert_eq!(
            init_ret,
            0x0400,
            "PadGetModVersion (0x12) must return 0x0400 at +12 (pc=0x{:08X}, w0=0x{w0:08X}, s0=0x{:08X}, s1=0x{:08X})",
            m.ee.pc,
            m.ee.gpr[16].lo_u32(),
            m.ee.gpr[17].lo_u32(),
        );
        assert_eq!(open_ret, 1, "PadPortOpen must return 1 at +12");
        let buf = &m.bus.ram[ee_pad_buf as usize..ee_pad_buf as usize + 256];
        assert_eq!(buf[0], 0, "data status ok must be 0");
        assert_eq!(buf[1], 0x79, "DualShock 2 analog+pressure mode must be 0x79");
        assert_eq!(u16::from_le_bytes([buf[2], buf[3]]), !pad_buttons::CROSS);
        assert_eq!(buf[6], 0x22, "left stick X must reflect live DualShock 2 input");
        assert_eq!(buf[14], 0xE0, "Cross pressure byte must reflect live DualShock 2 input");
        assert_eq!(u32::from_le_bytes(buf[0x60..0x64].try_into().unwrap()), 32, "length at +0x60");
        assert_eq!(buf[0x64], 2, "modeConfig must be 2 (DualShock 2 configured)");
        assert_eq!(buf[0x65], 0x79, "modeCurId must be 0x79");
        assert_eq!(buf[0x66], 3, "model must be DualShock 2 (3)");
        assert_eq!(buf[0x67], 1, "buttonDataReady must be 1");
        assert_eq!(buf[0x6E], 3, "modeLock must be 3");
        assert_eq!(buf[0x70], 6, "state must be PAD_STATE_STABLE (6)");
        assert_eq!(buf[0x71], 0, "reqState must be PAD_RSTAT_COMPLETE (0)");
        assert_eq!(buf[0x72], 1, "ok flag must be 1");
        let frame0 = u32::from_le_bytes(buf[0x58..0x5C].try_into().unwrap());
        let frame1 = u32::from_le_bytes(buf[0xD8..0xDC].try_into().unwrap());
        assert!(frame0 >= 2, "VBlank polling must advance frame counter (got {frame0})");
        assert_eq!(frame1, frame0 + 1, "second DMA half must carry frame + 1 at +0xD8");
    }

    #[test]
    fn padman_libpad_multi_port_vblank_dma_and_mode_commands() {
        use ps2_bios::mips::{Assembler, reg};
        use ps2_bios::sif_rpc::{
            SID_LOADFILE, SID_PADMAN_0, SifDmaTransfer, SifRpcBindPkt, SifRpcCallPkt,
            encode_init_pkt,
        };

        let bios = ps2_bios::build();
        let mut m = Machine::new(PowerOn::default(), false);
        m.sio2 = ps2_sio2::Sio2::with_default_devices();
        m.sio2.pads[1] = ps2_sio2::pad::Pad::default(); // disconnected port 1

        let boot = m.run_until_pc(bios.ee_kernel.launcher_wait_addr, 3, Some(15_000_000));
        assert_eq!(boot.stop, StopReason::ReachedPc);

        let iop_recv = m.read32(0x1000_F210, m.now).0;
        let ee_rx_rend = 0x0021_0000u32;
        let ee_pad_buf0 = 0x0024_0000u32;
        let ee_pad_buf1 = 0x0024_0100u32;
        let ee_reply = 0x0024_1000u32;
        let entry = 0x0010_0000u32;
        let mut cursor = 0x0020_0000u32;
        let alloc = |ram: &mut [u8], cur: &mut u32, data: &[u8]| -> u32 {
            let addr = *cur;
            ram[addr as usize..addr as usize + data.len()].copy_from_slice(data);
            *cur = (*cur + data.len() as u32 + 15) & !15;
            addr
        };
        let pkt_init = alloc(&mut m.bus.ram, &mut cursor, &encode_init_pkt(0, ee_rx_rend));
        let sdd_init = alloc(
            &mut m.bus.ram,
            &mut cursor,
            &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
        );
        let mut p = Assembler::new(entry);
        emit_ee_sif_send_and_wait(&mut p, sdd_init, 1);
        p.li32(reg::T0, 2_000);
        let d0 = p.here();
        p.addiu(reg::T0, reg::T0, -1);
        p.bne(reg::T0, reg::ZERO, d0);
        p.nop();

        let emit_bind = |p: &mut Assembler, ram: &mut [u8], cur: &mut u32, sid: u32| {
            let pkt = alloc(
                ram,
                cur,
                &SifRpcBindPkt { rec_id: 1, pkt_addr: 0, rpc_id: 1, client: 0x0018_0000, sid }
                    .to_bytes(),
            );
            let sdd = alloc(
                ram,
                cur,
                &SifDmaTransfer { src: pkt, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
            );
            emit_ee_sif_rpc_roundtrip(p, sdd, 1);
            p.li32(reg::T0, ee_rx_rend | 0x2000_0000);
            p.lw(reg::S0, reg::T0, 36);
            p.lw(reg::S1, reg::T0, 40);
        };
        let emit_call = |p: &mut Assembler,
                         ram: &mut [u8],
                         cur: &mut u32,
                         fno: u32,
                         payload: &[u8],
                         dst: u32,
                         recv_size: u32| {
            let sz = (payload.len() + 15) & !15;
            let mut padded = vec![0u8; sz];
            padded[..payload.len()].copy_from_slice(payload);
            let pay = alloc(ram, cur, &padded);
            let pkt = alloc(
                ram,
                cur,
                &SifRpcCallPkt {
                    rec_id: 2,
                    pkt_addr: 0,
                    rpc_id: 2,
                    client: 0x0018_0000,
                    rpc_number: fno,
                    send_size: sz as u32,
                    receive: dst,
                    recv_size,
                    rmode: 0,
                    server: 0,
                }
                .to_bytes(),
            );
            let mut sdd_bytes = [0u8; 32];
            sdd_bytes[0..16].copy_from_slice(
                &SifDmaTransfer { src: pay, dest: 0, size: sz as u32, attr: 0 }.to_bytes(),
            );
            sdd_bytes[16..32].copy_from_slice(
                &SifDmaTransfer { src: pkt, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
            );
            let sdd = alloc(ram, cur, &sdd_bytes);
            p.li32(reg::T2, pkt | 0x2000_0000);
            p.sw(reg::S0, reg::T2, 52);
            p.li32(reg::T2, sdd | 0x2000_0000);
            p.sw(reg::S1, reg::T2, 4);
            emit_ee_sif_rpc_roundtrip(p, sdd, 2);
        };

        emit_bind(&mut p, &mut m.bus.ram, &mut cursor, SID_LOADFILE);
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 0, b"rom0:SIO2MAN\0", ee_reply, 16);
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 0, b"rom0:PADMAN\0", ee_reply, 16);
        emit_bind(&mut p, &mut m.bus.ram, &mut cursor, SID_PADMAN_0);

        // Open BOTH Port 0 and Port 1 (as GTA III does).
        let mut req = [0u8; 128];
        req[0..4].copy_from_slice(&0x01u32.to_le_bytes());
        req[16..20].copy_from_slice(&ee_pad_buf0.to_le_bytes());
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 1, &req, ee_reply, 128);
        req[4..8].copy_from_slice(&1u32.to_le_bytes()); // port = 1
        req[16..20].copy_from_slice(&ee_pad_buf1.to_le_bytes());
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 1, &req, ee_reply + 0x100, 128);

        // Non-1 `fno = 0xFE` must be ignored without clobbering state.
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 0xFE, &req[..48], ee_reply + 0x200, 16);

        // `cmd = 0x06` PadSetMainMode(port=0, slot=0, offs=1, lock=3) -> result 1 at +20.
        let mut mode_req = [0u8; 128];
        mode_req[0..4].copy_from_slice(&0x06u32.to_le_bytes());
        mode_req[12..16].copy_from_slice(&1u32.to_le_bytes()); // offs = 1
        mode_req[16..20].copy_from_slice(&3u32.to_le_bytes()); // lock = 3
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 1, &mode_req, ee_reply + 0x300, 128);

        // `cmd = 0x0A` PadSetButtonInfo(port=0, slot=0, mask=0xFFF) -> result 1 at +12/+16/+20.
        let mut press_req = [0u8; 128];
        press_req[0..4].copy_from_slice(&0x0Au32.to_le_bytes());
        press_req[12..16].copy_from_slice(&0x0FFFu32.to_le_bytes());
        press_req[16..20].copy_from_slice(&3u32.to_le_bytes());
        emit_call(&mut p, &mut m.bus.ram, &mut cursor, 1, &press_req, ee_reply + 0x400, 128);

        p.addiu(reg::V1, reg::ZERO, 0x78);
        p.syscall();
        let spin = p.here();
        p.beq(reg::ZERO, reg::ZERO, spin);
        p.nop();
        let prog = p.finish();
        m.bus.ram[entry as usize..entry as usize + prog.len()].copy_from_slice(&prog);
        m.ee.pc = entry;
        m.ee.next_pc = entry + 4;
        m.ee.gpr[29].set_lo_u64(0x01FF_FF00);

        let _ = m.run_headless_with_options(RunOptions { max_frames: 4, ..RunOptions::default() });

        assert_eq!(m.read32(ee_reply + 20, m.now).0, 1, "PadPortOpen must return 1 at +20");
        assert_eq!(
            m.read32(ee_reply + 0x300 + 20, m.now).0,
            1,
            "PadSetMainMode must return 1 at +20"
        );
        assert_eq!(
            m.read32(ee_reply + 0x400 + 12, m.now).0,
            1,
            "PadSetButtonInfo must return 1 at +12"
        );
        assert_eq!(
            m.read32(ee_reply + 0x400 + 16, m.now).0,
            1,
            "PadSetButtonInfo must return 1 at +16"
        );
        assert_eq!(
            m.read32(ee_reply + 0x400 + 20, m.now).0,
            1,
            "PadSetButtonInfo must return 1 at +20"
        );

        let buf0 = &m.bus.ram[ee_pad_buf0 as usize..ee_pad_buf0 as usize + 256];
        let buf1 = &m.bus.ram[ee_pad_buf1 as usize..ee_pad_buf1 as usize + 256];
        let f0 = u32::from_le_bytes(buf0[0x58..0x5C].try_into().unwrap());
        let f1 = u32::from_le_bytes(buf1[0x58..0x5C].try_into().unwrap());
        assert!(f0 >= 3, "Port 0 frame counter must advance across VBlanks (got {f0})");
        assert_eq!(
            f1, f0,
            "Port 1 must be updated in the same chained VBlank SIF0 DMA (got {f1} vs {f0})"
        );
        assert_eq!(buf0[0x1F], 0x5A);
        assert_eq!(&buf0[0x30..0x38], &[0x01, 0x02, 0x00, 0x0A, 0x01, 0x01, 0x01, 0x14]);
        assert_eq!(&buf0[0x40..0x44], &[0x02, 0x00, 0x01, 0x00]);
        assert_eq!(&buf0[0x50..0x54], &[0x04, 0x00, 0x07, 0x00]);
        assert_eq!(&buf0[0x64..0x6F], &[2, 0x79, 3, 1, 2, 1, 2, 1, 1, 1, 3]);
        assert_eq!(&buf0[0x78..0x7C], &[0x00, 0xFF, 0xFF, 0x03]);
        assert_eq!(buf1[0x70], 0, "disconnected Port 1 must report PAD_STATE_DISCONN (0)");
    }

    #[test]
    fn ee_jit_cop2_macro_guards_max_float_and_matches_interpreter_mac_flags() {
        let entry = 0x8010_0000u32;
        let phys = 0x0010_0000usize;
        let cop2_s1 = |dest: u8, ft: u8, fs: u8, fd: u8, func: u8| -> u32 {
            (0x12u32 << 26)
                | ((0x10u32 | u32::from(dest & 0xF)) << 21)
                | (u32::from(ft) << 16)
                | (u32::from(fs) << 11)
                | (u32::from(fd) << 6)
                | u32::from(func)
        };
        let cfc2 = |rt: u8, rd: u8| -> u32 {
            (0x12u32 << 26) | (0x02u32 << 21) | (u32::from(rt) << 16) | (u32::from(rd) << 11)
        };
        // Program exercises:
        // 1) VSUB.xyzw vf00, vf01, vf02 -> tests vf00 discard + Z/S MAC/Status flags via CFC2
        // 2) VMUL.xyzw vf05, vf03, vf04 -> 0x7FFF_FFFF (PS2 finite max / IEEE qNaN) * 0.0 == 0.0!
        // 3) VMUL.xyzw vf06, vf07, vf08 -> 1e38 * 10.0 overflows to 0x7FFF_FFFF + O flag!
        let program = [
            cop2_s1(0x0F, 2, 1, 0, 0x2C), // vsub.xyzw vf00, vf01, vf02
            cfc2(1, 17),                  // cfc2 $1, vi17 (MAC flags)
            cfc2(2, 16),                  // cfc2 $2, vi16 (Status flags)
            cop2_s1(0x0F, 4, 3, 5, 0x2A), // vmul.xyzw vf05, vf03, vf04 (max * 0.0)
            cfc2(3, 17),                  // cfc2 $3, vi17 (MAC flags)
            cop2_s1(0x0F, 8, 7, 6, 0x2A), // vmul.xyzw vf06, vf07, vf08 (overflow)
            cfc2(4, 17),                  // cfc2 $4, vi17 (MAC flags)
            cfc2(5, 16),                  // cfc2 $5, vi16 (Status flags)
            0x1000_FFFF,                  // beq $0, $0, -1
            0x0000_0000,                  // nop
        ];

        let build_machine = |mode: CpuMode| -> Machine {
            let mut m = Machine::new(PowerOn::default(), false);
            m.set_cpu_mode(mode);
            m.ee.pc = entry;
            m.ee.next_pc = entry + 4;
            m.ee.cop0.status |= ee_status::CU2;
            for (i, &w) in program.iter().enumerate() {
                let off = phys + i * 4;
                m.bus.ram[off..off + 4].copy_from_slice(&w.to_le_bytes());
            }
            m.vus.vu0.vf[1] =
                [1.0f32.to_bits(), 2.0f32.to_bits(), (-3.0f32).to_bits(), 4.0f32.to_bits()];
            m.vus.vu0.vf[2] =
                [1.0f32.to_bits(), 5.0f32.to_bits(), (-3.0f32).to_bits(), 1.0f32.to_bits()];
            // vf03 holds PS2 finite max (IEEE qNaN bit pattern) multiplied by 0.0 in vf04.
            m.vus.vu0.vf[3] = [0x7FFF_FFFF, 0xFFFF_FFFF, 0x7F80_0000, 2.0f32.to_bits()];
            m.vus.vu0.vf[4] =
                [0.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 3.0f32.to_bits()];
            // vf07 * vf08 triggers overflow into 0x7FFF_FFFF.
            m.vus.vu0.vf[7] = [1.0e38f32.to_bits(); 4];
            m.vus.vu0.vf[8] = [10.0f32.to_bits(); 4];
            m
        };

        let mut m_interp = build_machine(CpuMode::Interpreter);
        let mut m_jit = build_machine(CpuMode::Jit);
        let _ = m_interp.run_headless_with_options(RunOptions {
            max_frames: 1,
            max_cycles: Some(400),
            ..RunOptions::default()
        });
        let _ = m_jit.run_headless_with_options(RunOptions {
            max_frames: 1,
            max_cycles: Some(400),
            ..RunOptions::default()
        });

        for r in 1..=5usize {
            assert_eq!(
                m_jit.ee.gpr[r].lo_u32(),
                m_interp.ee.gpr[r].lo_u32(),
                "GPR ${r} COP2 MAC/Status flag mismatch"
            );
        }
        assert_eq!(m_jit.vus.vu0.vf[5], [0, 0x8000_0000, 0, 6.0f32.to_bits()]);
        assert_eq!(m_jit.vus.vu0.vf[5], m_interp.vus.vu0.vf[5], "max * 0.0 must not NaN-poison");
        assert_eq!(m_jit.vus.vu0.vf[6], m_interp.vus.vu0.vf[6], "overflow clamp mismatch");
        assert_eq!(m_jit.vus.vu0.mac_flags, m_interp.vus.vu0.mac_flags);
        assert_eq!(m_jit.vus.vu0.status_flags, m_interp.vus.vu0.status_flags);
    }

    #[test]
    fn cpu_vif1_stat_poll_and_fifo_read128_pumps_gs_local_to_host_readback() {
        // Regression: CPU polling `VIF1_STAT.FQC` (0x10003C00) and reading
        // `VIF1_FIFO` via `LQ` (0x10005000) without DMAC CH1 must pump GS->GIF
        // local-to-host readback quadwords into VIF1 and deliver all 6 quadwords
        // intact (e.g. a PSMZ32 3x8 = 24-pixel depth probe).
        let entry = 0x0010_0000u32;
        let phys = entry as usize;
        let dst_addr = 0x0010_1000u32;

        // MIPS loop matching Soulcalibur II's CPU VIF1_FIFO readback loop:
        //   $s1 = 6, $a1 = 0, $a2 = dst_addr
        //   $v1 = 0x10003C00 (VIF1_STAT), $t0 = 0x10005000 (VIF1_FIFO), $a0 = 0x1F000000
        // poll:
        //   lw    $v0, 0($v1)
        //   and   $v0, $v0, $a0
        //   beq   $v0, $zero, poll
        //   nop
        //   lq    $v0, 0($t0)
        //   addiu $a1, $a1, 1
        //   slt   $t1, $a1, $s1
        //   sq    $v0, 0($a2)
        //   bne   $t1, $zero, poll
        //   addiu $a2, $a2, 16
        // done:
        //   beq   $zero, $zero, done
        //   nop
        let program: [u32; 19] = [
            0x3C03_1000, // lui   $v1, 0x1000
            0x3463_3C00, // ori   $v1, $v1, 0x3C00 (VIF1_STAT)
            0x3C08_1000, // lui   $t0, 0x1000
            0x3508_5000, // ori   $t0, $t0, 0x5000 (VIF1_FIFO)
            0x3C04_1F00, // lui   $a0, 0x1F00 (FQC mask)
            0x2411_0006, // addiu $s1, $zero, 6
            0x2405_0000, // addiu $a1, $zero, 0
            0x3C06_0010, // lui   $a2, 0x0010
            0x34C6_1000, // ori   $a2, $a2, 0x1000 (dst_addr)
            // poll (index 9):
            0x8C62_0000, // lw    $v0, 0($v1)
            0x0044_1024, // and   $v0, $v0, $a0
            0x1040_FFFD, // beq   $v0, $zero, poll (-3)
            0x0000_0000, // nop
            0x7902_0000, // lq    $v0, 0($t0)
            0x24A5_0001, // addiu $a1, $a1, 1
            0x00B1_482A, // slt   $t1, $a1, $s1
            0x7CC2_0000, // sq    $v0, 0($a2)
            0x1520_FFF7, // bne   $t1, $zero, poll (-9)
            0x24C6_0010, // addiu $a2, $a2, 16
        ];

        for mode in [CpuMode::Interpreter, CpuMode::Jit] {
            let mut m = Machine::new(PowerOn::default(), false);
            m.set_cpu_mode(mode);
            m.ee.pc = entry;
            m.ee.next_pc = entry + 4;
            for (i, &w) in program.iter().enumerate() {
                let off = phys + i * 4;
                m.bus.ram[off..off + 4].copy_from_slice(&w.to_le_bytes());
            }
            // Append self-loop at `done` (index 19..20).
            let done_off = phys + program.len() * 4;
            m.bus.ram[done_off..done_off + 4].copy_from_slice(&0x1000_FFFFu32.to_le_bytes());
            m.bus.ram[done_off + 4..done_off + 8].copy_from_slice(&0u32.to_le_bytes());

            // Write 24 PSMZ32 pixels (3x8 = 6 quadwords) with zero-high-byte
            // depth values into GS VRAM, then arm a GS -> EE Local-to-Host
            // transfer (`TRXDIR=1`, `GS_BUSDIR=1`, `VIF1_STAT.FDR=1`).
            use ps2_types::gif::GsInput as _;
            let expected: [u128; 6] = [
                0x0000_0001_0000_0000_0000_0002_0000_0000,
                0x0000_1111_0000_2222_0000_3333_0000_4444,
                0x0000_0000_0000_0000_0000_0000_0000_0000,
                0x00AA_0001_00BB_0002_00CC_0003_00DD_0004,
                0x0012_3456_0078_9ABC_0000_0000_00FE_DCBA,
                0x0001_0203_0004_0506_0007_0809_000A_0B0C,
            ];
            let psmz32 = 0x30u64;
            let bitblt_wr = (1u64 << 48) | (psmz32 << 56);
            m.gs.write_reg(ps2_gs::regs::reg::BITBLTBUF, bitblt_wr, 0);
            m.gs.write_reg(ps2_gs::regs::reg::TRXPOS, 0, 0);
            m.gs.write_reg(ps2_gs::regs::reg::TRXREG, 3 | (8 << 32), 0);
            m.gs.write_reg(ps2_gs::regs::reg::TRXDIR, 0, 0);
            for &qw in &expected {
                m.gs.write_image(qw as u64, 0);
                m.gs.write_image((qw >> 64) as u64, 0);
            }

            let bitblt_rd = (1u64 << 16) | (psmz32 << 24);
            m.gs.write_reg(ps2_gs::regs::reg::BITBLTBUF, bitblt_rd, 0);
            m.gs.write_reg(ps2_gs::regs::reg::TRXPOS, 0, 0);
            m.gs.write_reg(ps2_gs::regs::reg::TRXREG, 3 | (8 << 32), 0);
            m.gs.write_reg(ps2_gs::regs::reg::TRXDIR, 1, 0);
            m.gs.write64(ps2_gs::Privileged::Busdir.offset(), 1, 0);
            m.gif.set_direction_gs_to_ee(true);
            m.vifs.vif1.write32(ps2_vif::regs::REG_STAT, ps2_vif::regs::stat::FDR, 0);

            let _ = m.run_headless_with_options(RunOptions {
                max_frames: 1,
                max_cycles: Some(2_000),
                ..RunOptions::default()
            });

            assert_eq!(m.ee.gpr[5].lo_u32(), 6, "mode={mode:?}: must read all 6 quadwords");
            for (i, &want) in expected.iter().enumerate() {
                let off = (dst_addr as usize) + i * 16;
                let got = u128::from_le_bytes(m.bus.ram[off..off + 16].try_into().unwrap());
                assert_eq!(got, want, "mode={mode:?}: readback qword {i} mismatch");
            }
        }
    }

    #[test]
    fn sce_gs_sync_v_intc_stat_poll_exits_and_runs_vblank_handler_in_both_modes() {
        // Reproduces the `sceGsSyncV(0)` + `AddIntcHandler(2)` + `EnableIntc(2)` pattern:
        // main code clears `INTC_STAT` bit 2 (VBlankStart) and polls `(*INTC_STAT & 4)`
        // while an `INTC 2` handler is enabled. Because the INTC asserts `INT0` after
        // `INT0_PROPAGATION_CYCLES` (8 EE cycles), the tight poll sees bit 2 before the
        // kernel's interrupt dispatcher acknowledges `INTC_STAT` and invokes the handler.
        let entry = 0x0010_0000u32;
        let handler_addr = 0x0010_0100u32;
        let counters_phys = 0x0018_0000usize; // [0] = poll_count, [4] = handler_count

        let main_code: [u32; 28] = [
            // AddIntcHandler(cause=2, handler=0x0010_0100, next=0, arg=0) -> syscall 0x10
            addiu(3, 0, 0x10), // 00: $v1 = 0x10
            addiu(4, 0, 2),    // 04: $a0 = 2 (VBlankStart)
            lui(5, 0x0010),    // 08: $a1 = 0x0010_0000
            ori(5, 5, 0x0100), // 0C: $a1 = 0x0010_0100
            addiu(6, 0, 0),    // 10: $a2 = 0
            addiu(7, 0, 0),    // 14: $a3 = 0
            0x0000_000C,       // 18: syscall
            // EnableIntc(2) -> syscall 0x14
            addiu(3, 0, 0x14), // 1C: $v1 = 0x14
            addiu(4, 0, 2),    // 20: $a0 = 2
            0x0000_000C,       // 24: syscall
            // Setup registers:
            //   $s0 = 0x1000_F000 (INTC_STAT), $s1 = 0x2018_0000 (uncached counters)
            //   $s2 = 0 (poll_count), $s3 = 3 (target)
            lui(16, 0x1000),     // 28: $s0 = 0x1000_0000
            ori(16, 16, 0xF000), // 2C: $s0 = 0x1000_F000
            lui(17, 0x2018),     // 30: $s1 = 0x2018_0000 (uncached)
            addiu(18, 0, 0),     // 34: $s2 = 0
            addiu(19, 0, 3),     // 38: $s3 = 3
            addiu(8, 0, 4),      // 3C: $t0 = 4 (VBlankStart bit)
            // outer_loop (index 16, PC +0x40): *INTC_STAT = 4
            sw(8, 16, 0), // 40: sw $t0, 0($s0)
            // poll (index 17, PC +0x44): while (!(*INTC_STAT & 4)) {}
            0x8E09_0000,      // 44: lw $t1, 0($s0)
            0x3129_0004,      // 48: andi $t1, $t1, 4
            beq(9, 0, -3),    // 4C: beq $t1, $zero, poll
            0,                // 50: nop
            addiu(18, 18, 1), // 54: $s2 += 1
            sw(18, 17, 0),    // 58: counters[0] = $s2
            bne(18, 19, -8),  // 5C: bne $s2, 3, outer_loop
            0,                // 60: nop
            // done (index 25, PC +0x64): spin
            beq(0, 0, -1), // 64: b done
            0,             // 68: nop
            0,             // 6C: pad
        ];

        // INTC 2 handler at 0x0010_0100: increments counters[1] at 0x2018_0004 and returns 0.
        let handler_code: [u32; 8] = [
            lui(8, 0x2018), // 00: $t0 = 0x2018_0000 (uncached)
            0x8D09_0004,    // 04: lw $t1, 4($t0)
            addiu(9, 9, 1), // 08: $t1 += 1
            sw(9, 8, 4),    // 0C: sw $t1, 4($t0)
            addiu(2, 0, 0), // 10: $v0 = 0
            0x03E0_0008,    // 14: jr $ra
            0,              // 18: nop
            0,              // 1C: pad
        ];

        let main_bytes = encode_words(&main_code);
        let handler_bytes = encode_words(&handler_code);
        let elf_bytes = elf::build_test_elf(
            entry,
            &[
                (entry, &main_bytes, main_bytes.len() as u32),
                (handler_addr, &handler_bytes, handler_bytes.len() as u32),
            ],
        );

        for mode in [CpuMode::Interpreter, CpuMode::Jit] {
            let mut m = Machine::with_settings(Settings {
                video: VideoStandard::Ntsc,
                power_on: PowerOn::default(),
            });
            m.set_cpu_mode(mode);
            m.load_elf_with_bios(&elf_bytes, PowerOn::default(), DEFAULT_SIDELOAD_SP)
                .expect("ELF loads with HLE BIOS");
            let _ =
                m.run_headless_with_options(RunOptions { max_frames: 6, ..RunOptions::default() });

            let poll_count =
                u32::from_le_bytes(m.bus.ram[counters_phys..counters_phys + 4].try_into().unwrap());
            let handler_count = u32::from_le_bytes(
                m.bus.ram[counters_phys + 4..counters_phys + 8].try_into().unwrap(),
            );
            assert_eq!(
                poll_count, 3,
                "mode={mode:?}: sceGsSyncV INTC_STAT poll must observe 3 VBlanks (handler_count={handler_count})"
            );
            assert!(
                handler_count >= 3,
                "mode={mode:?}: INTC 2 handler must also run on each VBlank (got {handler_count})"
            );
        }
    }

    #[test]
    fn ipu_dma_wait_for_dreq_streams_csc_macroblock_in_single_slice() {
        let mut m = Machine::new(PowerOn::default(), false);
        // Enable DMAC and stage 24 quadwords (384 B raw YCbCr 4:2:0) at 0x1000.
        m.bus.write32(0x1000_E000, ps2_bus::dmac::D_CTRL_DMAE, 0);
        let neutral_ycbcr = 0x8080_8080_8080_8080_8080_8080_8080_8080u128.to_le_bytes();
        for i in 0..24u32 {
            let base = (0x1000 + i * 16) as usize;
            m.bus.ram[base..base + 16].copy_from_slice(&neutral_ycbcr);
        }
        // Issue IPU CSC command (opcode 7, MBC=1, OFM=0 -> 64 qwords RGBA32 output).
        let _ = m.ipu.write64(0x00, (7u64 << 28) | 1, 0);
        // Arm IPU_FROM (ch 3, 64 qwords -> 0x2000) and IPU_TO (ch 4, 24 qwords <- 0x1000).
        let ipu_from = EeChannel::IpuFrom.base();
        let ipu_to = EeChannel::IpuTo.base();
        m.bus.write32(ipu_from + ps2_bus::dmac::MADR_OFFSET, 0x2000, 0);
        m.bus.write32(ipu_from + ps2_bus::dmac::QWC_OFFSET, 64, 0);
        m.bus.write32(ipu_from + ps2_bus::dmac::CHCR_OFFSET, ps2_bus::dmac::CHCR_STR, 0);
        m.bus.write32(ipu_to + ps2_bus::dmac::MADR_OFFSET, 0x1000, 0);
        m.bus.write32(ipu_to + ps2_bus::dmac::QWC_OFFSET, 24, 0);
        m.bus.write32(ipu_to + ps2_bus::dmac::CHCR_OFFSET, ps2_bus::dmac::CHCR_STR, 0);

        // Single bus catch-up slice advances both channels via `wait_for_dreq` without stalling.
        let mut peers = MachineDmaPeers {
            vus: &mut m.vus,
            vifs: &mut m.vifs,
            gif: &mut m.gif,
            gs: &mut m.gs,
            ipu: &mut m.ipu,
            sif: &mut m.sif,
            vu0_jit: None,
            vu1_jit: None,
            link: None,
        };
        m.bus.catch_up_with_peers(4096, &mut peers);
        assert!(!m.bus.channels[EeChannel::IpuTo as usize].active());
        assert!(!m.bus.channels[EeChannel::IpuFrom as usize].active());
        // Neutral gray Y=128, Cb=128, Cr=128 produces non-zero RGBA32 output across all 64 qwords.
        assert_ne!(&m.bus.ram[0x2000..0x2010], &[0u8; 16]);
        assert_ne!(&m.bus.ram[0x23F0..0x2400], &[0u8; 16]);
    }

    #[test]
    fn default_iop_slice_is_decoupled_from_vu_slice_and_honors_explicit_overrides() {
        let mut m = Machine::new(PowerOn::default(), false);
        assert_eq!(m.slice_cycles, DEFAULT_PROCESSOR_SLICE);
        assert_eq!(m.iop_next_event(), DEFAULT_IOP_SLICE);
        // VU1 has its own, shorter one.
        m.vu1_micro_active = true;
        assert_eq!(m.vu1_next_event(), DEFAULT_VU1_SLICE);
        // Explicit `set_slice_cycles` overrides both IOP and VU slices.
        m.set_slice_cycles(512);
        assert_eq!(m.iop_next_event(), 512);
        assert_eq!(m.vu1_next_event(), 512);
    }

    #[test]
    fn vif0_source_chain_tte_streams_bytes_and_wakes_without_stalling() {
        let mut m = Machine::new(PowerOn::default(), false);
        m.bus.write32(0x1000_E000, ps2_bus::dmac::D_CTRL_DMAE, 0);

        // Build a 2-tag VIF0 source chain with CHCR.TTE = 1:
        // Tag 1 (`cnt`, QWC = 2, TTE = STCYCL(1,1) + UNPACK V4-32 count=2 @ addr=0):
        //   payload = 2 quadwords written directly to VU0 data[0..2].
        // Tag 2 (`end`, QWC = 1, TTE = NOP + UNPACK V4-32 count=1 @ addr=2):
        //   payload = 1 quadword written to VU0 data[2].
        let stcycl: u32 = 0x0100_0101;
        let unpack0: u32 = (0x6C << 24) | (2 << 16);
        let tag1_lo: u64 = (1u64 << 28) | 2;
        let tag1_hi: u64 = u64::from(stcycl) | (u64::from(unpack0) << 32);
        let tag1 = u128::from(tag1_lo) | (u128::from(tag1_hi) << 64);

        let qw0 = 0x0404_0404_0303_0303_0202_0202_0101_0101u128;
        let qw1 = 0x0808_0808_0707_0707_0606_0606_0505_0505u128;

        let nop: u32 = 0;
        let unpack1: u32 = (0x6C << 24) | (1 << 16) | 2;
        let tag2_lo: u64 = (7u64 << 28) | 1;
        let tag2_hi: u64 = u64::from(nop) | (u64::from(unpack1) << 32);
        let tag2 = u128::from(tag2_lo) | (u128::from(tag2_hi) << 64);

        let qw2 = 0x0C0C_0C0C_0B0B_0B0B_0A0A_0A0A_0909_0909u128;

        for (i, val) in [tag1, qw0, qw1, tag2, qw2].into_iter().enumerate() {
            let off = 0x1000 + i * 16;
            m.bus.ram[off..off + 16].copy_from_slice(&val.to_le_bytes());
        }

        let vif0 = EeChannel::Vif0.base();
        m.bus.write32(vif0 + ps2_bus::dmac::TADR_OFFSET, 0x1000, 0);
        m.bus.write32(vif0 + ps2_bus::dmac::QWC_OFFSET, 0, 0);
        m.bus.write32(
            vif0 + ps2_bus::dmac::CHCR_OFFSET,
            ps2_bus::dmac::CHCR_STR
                | (1 << ps2_bus::dmac::CHCR_MOD_SHIFT)
                | ps2_bus::dmac::CHCR_TTE,
            0,
        );

        m.refresh_deadline();
        m.catch_up_all(256);

        assert!(!m.bus.channels[EeChannel::Vif0 as usize].active());
        assert_eq!(&m.vus.vu0.data[0..16], &qw0.to_le_bytes());
        assert_eq!(&m.vus.vu0.data[16..32], &qw1.to_le_bytes());
        assert_eq!(&m.vus.vu0.data[32..48], &qw2.to_le_bytes());
    }

    #[test]
    fn machine_reset_clears_vif_timestamps_and_sio2_protocol_state() {
        let mut m = Machine::new(PowerOn::default(), false);
        m.sio2.pads[0] = ps2_sio2::pad::Pad::dualshock2();
        m.sio2.pads[0].mode = ps2_sio2::pad::PadMode::DualShock2;
        m.sio2.pads[0].config_mode = true;
        m.sio2.pads[0].motors = [0xFF, 0x80];
        m.sio2.memcards[0] = ps2_sio2::memcard::MemcardState::standard_8mb();
        m.sio2.memcards[0].terminator = 0xAA;
        m.sio2.memcards[0].active_page = 42;
        m.sio2.memcards[0].byte_offset = 128;
        m.sio2.memcard_data[0] = vec![0xFF; ps2_sio2::memcard::CARD_BYTE_SIZE];
        m.sio2.memcard_data[0][0] = 0x5A;
        m.sio2.memcard_write_gen[0] = 7;

        // Advance machine and VIF timestamps far past zero, as happens during gameplay.
        m.catch_up_all(10_000_000);
        assert_eq!(m.vifs.vif0.at, 10_000_000);
        assert_eq!(m.vifs.vif1.at, 10_000_000);

        m.reset(PowerOn::default());

        assert_eq!(m.now, 0);
        assert_eq!(m.vifs.vif0.at, 0, "VIF0 timestamp must reset to 0");
        assert_eq!(m.vifs.vif1.at, 0, "VIF1 timestamp must reset to 0");
        assert!(m.sio2.pads[0].connected);
        assert_eq!(m.sio2.pads[0].mode, ps2_sio2::pad::PadMode::Digital);
        assert!(!m.sio2.pads[0].config_mode);
        assert_eq!(m.sio2.pads[0].motors, [0, 0]);
        assert!(m.sio2.memcards[0].connected);
        assert_eq!(m.sio2.memcards[0].terminator, ps2_sio2::memcard::DEFAULT_TERMINATOR);
        assert_eq!(m.sio2.memcards[0].active_page, 0);
        assert_eq!(m.sio2.memcards[0].byte_offset, 0);
        assert_eq!(m.sio2.memcard_data[0][0], 0x5A, "memory card flash must survive reset");
        assert_eq!(m.sio2.memcard_write_gen[0], 7);

        // Verify VIF1 executes a DMA packet immediately after reset (not frozen until old `at`).
        m.bus.write32(0x1000_E000, ps2_bus::dmac::D_CTRL_DMAE, 0);
        // NOP, NOP, STCYCL(1,1), UNPACK V4-32 count=1 @ VU1 addr=0, followed by 1 quadword.
        let pkt0: u128 =
            (u128::from(0x0100_0101u32) << 64) | (u128::from((0x6Cu32 << 24) | (1u32 << 16)) << 96);
        let payload: u128 = 0xDEAD_BEEF_CAFE_BABE_1122_3344_5566_7788u128;
        m.bus.ram[0x2000..0x2010].copy_from_slice(&pkt0.to_le_bytes());
        m.bus.ram[0x2010..0x2020].copy_from_slice(&payload.to_le_bytes());
        let vif1 = EeChannel::Vif1.base();
        m.bus.write32(vif1 + ps2_bus::dmac::MADR_OFFSET, 0x2000, 0);
        m.bus.write32(vif1 + ps2_bus::dmac::QWC_OFFSET, 2, 0);
        m.bus.write32(vif1 + ps2_bus::dmac::CHCR_OFFSET, ps2_bus::dmac::CHCR_STR | 1, 0);

        m.refresh_deadline();
        m.catch_up_all(256);

        assert!(!m.bus.channels[EeChannel::Vif1 as usize].active());
        assert_eq!(&m.vus.vu1.data[0..16], &payload.to_le_bytes());
    }

    #[test]
    fn jit_savestate_reload_matches_continuous_across_vu0_release_and_gfx_modes() {
        let entry = 0x0010_0000u32;
        let program = encode_words(&[
            lui(8, 0x0020), // 00: $t0 = 0x0020_0000
            addiu(9, 0, 0), // 04: $t1 = 0
            0x4A00_0038,    // 08: vcallms 0 (runs 2-cycle VU0 E+M block)
            0x48A8_2001,    // 0C: qmtc2.i vf04, $t0 (exercises release_at_end + vu0_has_m_bit)
            addiu(9, 9, 1), // 10: $t1 += 1
            sw(9, 8, 0),    // 14: [0x0020_0000] = $t1
            beq(0, 0, -5),  // 18: loop back to 0x08
            0,              // 1C: nop
        ]);
        let elf = elf::build_test_elf(entry, &[(entry, &program, program.len() as u32)]);
        // VU0 pair 0: VADD.xyzw vf03, vf01, vf02 with E + M bits; pair 1: NOP.
        let vadd_em = (0xFu32 << 21) | (2 << 16) | (1 << 11) | (3 << 6) | 0x28 | (3 << 29);
        let u_nop = 0x0000_02FFu32;
        let l_nop = 0x8000_033Cu32;

        for mode in [GfxMode::Lockstep, GfxMode::Threaded] {
            let setup = || {
                let mut m = Machine::new(PowerOn::default(), false);
                m.set_cpu_mode(CpuMode::Jit);
                m.set_gfx_mode(mode);
                m.load_elf(&elf).expect("ELF loads");
                m.ee.cop0.status |= ps2_ee::cop0::status::CU2;
                m.vus.vu0.vf[1] = [f32::to_bits(1.5), 0, 0, f32::to_bits(1.0)];
                m.vus.vu0.vf[2] = [f32::to_bits(2.5), 0, 0, f32::to_bits(1.0)];
                m.vus.vu0.write_micro_pair(0, vadd_em, l_nop);
                m.vus.vu0.write_micro_pair(1, u_nop, l_nop);
                m.vus.vu0.code_gen.0 = 1;
                m
            };

            let mut a = setup();
            let _ = a.run_headless(1, Some(20_000), None);
            let state = a.save_state();
            let _ = a.run_headless(1, Some(20_000), None);

            let mut b = setup();
            let _ = b.run_headless(1, Some(50_000), None);
            b.load_all(&state).expect("reload succeeds");
            assert_eq!(
                b.iop.dirty_ram_pages, [0; 8],
                "load_all must clear iop.dirty_ram_pages after invalidating iop_jit"
            );
            let _ = b.run_headless(1, Some(20_000), None);

            assert_eq!(a.now, b.now, "cycle diverged on reload ({mode:?})");
            assert_eq!(a.pc(), b.pc(), "PC diverged on reload ({mode:?})");
            assert_eq!(a.ram(), b.ram(), "RAM diverged on reload ({mode:?})");
            assert_eq!(a.save_state(), b.save_state(), "full state diverged ({mode:?})");
            let count = u32::from_le_bytes(a.ram()[0x0020_0000..0x0020_0004].try_into().unwrap());
            assert!(count > 100, "VU0 release loop should execute many iterations ({mode:?})");
        }
    }

    #[test]
    fn vif0_mpg_upload_before_vcallms_completes_without_deadlock() {
        // Reproduces the concurrency pattern where EE starts a DMAC ch 0 (VIF0)
        // source-chain `TTE = [FLUSH, MPG]` microprogram upload, does > 20 cycles
        // of setup (still well under DMAC's 1024-cycle batch wakeup) without
        // polling `D0_CHCR.STR`, and immediately issues `VCALLMS 0` + `QMFC2.I`.
        let u_nop: u32 = 0x0000_02FF;
        let l_nop: u32 = 0x8000_033C;
        // Upper: `VADD.xyzw vf3, vf1, vf2` with E-bit (bit 30) set.
        let vadd_e: u32 = (1 << 30) | (0xF << 21) | (2 << 16) | (1 << 11) | (3 << 6) | 0x28;
        let micro_qwords: [u128; 2] = [
            // Insn 0 (`vadd_e` + `l_nop`) and Insn 1 (`u_nop` + `l_nop`, E-bit delay slot).
            u128::from(l_nop)
                | (u128::from(vadd_e) << 32)
                | (u128::from(l_nop) << 64)
                | (u128::from(u_nop) << 96),
            // Padding pair (`u_nop` + `l_nop` x2).
            u128::from(l_nop)
                | (u128::from(u_nop) << 32)
                | (u128::from(l_nop) << 64)
                | (u128::from(u_nop) << 96),
        ];

        let chain_addr: u32 = 0x0020_1000;
        let prog_addr: u32 = 0x0020_1100;
        let out_addr: u32 = 0x0020_2000;

        // VIF0 source-chain Tag 0: `REF qwc=2, addr=prog_addr`, `TTE = [FLUSH, MPG(num=4, addr=0)]`.
        let vif_flush: u32 = 0x1000_0000;
        let vif_mpg: u32 = (0x4A << 24) | (4 << 16);
        let tag0 = u128::from((3u64 << 28) | 2 | (u64::from(prog_addr) << 32))
            | (u128::from(u64::from(vif_flush) | (u64::from(vif_mpg) << 32)) << 64);
        // Tag 1: `END qwc=0`, `TTE = [NOP, NOP]`.
        let tag1 = u128::from(7u64 << 28);

        let code = [
            // Enable DMAC: `D_CTRL = 1`.
            0x3C08_1000, // lui   $t0, 0x1000
            0x3508_E000, // ori   $t0, $t0, 0xE000
            0x2409_0001, // addiu $t1, $zero, 1
            0xAD09_0000, // sw    $t1, 0($t0)        ; D_CTRL = DMAE
            // Start DMAC ch 0 (`VIF0`): `D0_QWC = 0`, `D0_TADR = chain_addr`, `D0_CHCR = 0x0145`.
            0x3C08_1000, // lui   $t0, 0x1000
            0x3508_8000, // ori   $t0, $t0, 0x8000
            0xAD00_0020, // sw    $zero, 0x20($t0)   ; D0_QWC = 0
            0x3C09_0020, // lui   $t1, 0x0020
            0x3529_1000, // ori   $t1, $t1, 0x1000
            0xAD09_0030, // sw    $t1, 0x30($t0)     ; D0_TADR = 0x0020_1000
            0x2409_0145, // addiu $t1, $zero, 0x0145 ; DIR=1, MOD=chain, TTE=1, STR=1
            0xAD09_0000, // sw    $t1, 0x00($t0)     ; D0_CHCR = 0x0145
            // Run ~120 EE cycles of CPU setup (well over the ~10-cycle DMA cost, well under 1024).
            0x240A_0028, // addiu $t2, $zero, 40
            0x254A_FFFF, // addiu $t2, $t2, -1
            0x1540_FFFE, // bne   $t2, $zero, -2
            0x0000_0000, // nop
            // Immediately invoke VU0 microprogram at 0 and interlock on `vf3`.
            0x4A00_0038, // vcallms 0x0000
            0x0000_0000, // nop
            0x482B_1801, // qmfc2.i $t3, $vf3
            0x3C08_0020, // lui   $t0, 0x0020
            0x3508_2000, // ori   $t0, $t0, 0x2000
            0x7D0B_0000, // sq    $t3, 0($t0)
            0x1000_FFFF, // beq   $zero, $zero, -1
            0x0000_0000, // nop
        ];

        let entry: u32 = 0x0010_0000;
        let program = encode_words(&code);
        let elf = elf::build_test_elf(entry, &[(entry, &program, program.len() as u32)]);
        for mode in [CpuMode::Interpreter, CpuMode::Jit] {
            let mut m = Machine::new(PowerOn::default(), false);
            m.set_cpu_mode(mode);
            m.load_elf(&elf).expect("ELF loads");
            m.ee.cop0.status |= ps2_ee::cop0::status::CU2;
            m.vus.vu0.vf[1] = [f32::to_bits(3.0), f32::to_bits(4.0), 0, f32::to_bits(1.0)];
            m.vus.vu0.vf[2] = [f32::to_bits(5.0), f32::to_bits(6.0), 0, f32::to_bits(2.0)];
            m.bus.ram[chain_addr as usize..chain_addr as usize + 16]
                .copy_from_slice(&tag0.to_le_bytes());
            m.bus.ram[chain_addr as usize + 16..chain_addr as usize + 32]
                .copy_from_slice(&tag1.to_le_bytes());
            m.bus.ram[prog_addr as usize..prog_addr as usize + 16]
                .copy_from_slice(&micro_qwords[0].to_le_bytes());
            m.bus.ram[prog_addr as usize + 16..prog_addr as usize + 32]
                .copy_from_slice(&micro_qwords[1].to_le_bytes());

            let _ = m.run_headless(1, Some(5_000), None);

            assert!(!m.vus.vu0.running, "{mode:?}: VU0 must not deadlock in zeroed micro-memory");
            assert!(
                !m.bus.channels[EeChannel::Vif0 as usize].active(),
                "{mode:?}: VIF0 DMA must complete before VCALLMS"
            );
            let out_qw = u128::from_le_bytes(
                m.ram()[out_addr as usize..out_addr as usize + 16].try_into().unwrap(),
            );
            let got = [
                out_qw as u32,
                (out_qw >> 32) as u32,
                (out_qw >> 64) as u32,
                (out_qw >> 96) as u32,
            ];
            assert_eq!(
                got,
                [f32::to_bits(8.0), f32::to_bits(10.0), 0, f32::to_bits(3.0)],
                "{mode:?}: uploaded VU0 microprogram must produce vf1 + vf2"
            );
        }
    }

    #[test]
    fn unhandled_tlb_refill_halts_cleanly_preserving_cop0_fault_state() {
        let entry: u32 = 0x0010_0000;
        let code = [
            0x3C08_0200, // lui   $t0, 0x0200    (unmapped 32 MB boundary)
            0x8D09_0000, // lw    $t1, 0($t0)    (TLBL fault at 0x0010_0004)
            0x240A_0099, // addiu $t2, $zero, 0x99 (must not execute)
            0x1000_FFFF, // beq   $zero, $zero, -1
            0x0000_0000, // nop
        ];
        let program = encode_words(&code);
        let elf = elf::build_test_elf(entry, &[(entry, &program, program.len() as u32)]);

        for mode in [CpuMode::Interpreter, CpuMode::Jit] {
            let mut m = Machine::with_settings(Settings {
                video: VideoStandard::Ntsc,
                power_on: PowerOn::default(),
            });
            m.set_cpu_mode(mode);
            m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP)
                .expect("ELF loads with HLE BIOS");
            m.ee.gpr[10] = Default::default();
            let _ = m.run_headless(1, Some(20_000), None);

            assert!(
                (0x8000_0000..0x8000_0080).contains(&m.pc()),
                "{mode:?}: unhandled TLB Refill must halt inside 0x8000_0000..0x8000_0080 vector instead of storming (got 0x{:08x})",
                m.pc()
            );
            assert_eq!(m.ee.cop0.epc, entry + 4, "{mode:?}: COP0.EPC must preserve faulting PC");
            assert_eq!(
                m.ee.cop0.bad_vaddr, 0x0200_0000,
                "{mode:?}: COP0.BadVAddr must preserve faulting address"
            );
            assert_eq!(
                (m.ee.cop0.cause >> 2) & 0x1F,
                2,
                "{mode:?}: COP0.Cause.ExcCode must remain TLBL (2)"
            );
            assert_ne!(
                m.ee.cop0.status & ps2_ee::cop0::status::EXL,
                0,
                "{mode:?}: Status.EXL must remain set while halted"
            );
            assert_eq!(m.ee.gpr[10].lo_u64(), 0, "{mode:?}: instruction after fault must not run");
        }
    }
}
