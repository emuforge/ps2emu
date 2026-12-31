//! The Emotion Engine's bus: main RAM, the scratchpad, the DMAC, the interrupt
//! controller and the timers, and the way to every other device.
//!
//! It finds the part that answers an address with [`ps2_types::map::decode`],
//! and gives it an offset in its region ([`ps2_types::bus::Device`]). The DMAC
//! moves data with the parts at its channels' other ends through
//! [`ps2_types::dma::DmaPeer`] only. Parts raise the interrupt controller's
//! lines through [`ps2_types::irq::Lines`]; the controller drives the EE's
//! INT0 and the DMAC its INT1.
//!
//! All register addresses, bit layouts and timings rest on ps2tek ("Memory
//! Map", "I/O Maps", "EE Timers", "DMA Controller (DMAC)", "DMAC I/O",
//! "DMAC Chain Mode", "DMAC MFIFO", "DMAC Interrupts", "EE Interrupt
//! Controller (INTC)"), used under the caveat in `ATTRIBUTION.md`.
//!
//! `MCH_RICM` (1000F430h) and `MCH_DRD` (1000F440h) model the two-chip 16 MB
//! Direct RDRAM serial daisy chain (`INIT` 21h, `CNFGA` 23h, `CNFGB` 24h,
//! `DEVID` 40h, and `SETR` reset), resting on the public Rambus Direct RDRAM
//! 128-Mbit datasheet and owner BIOS boundary observations.
//!
//! Not known:
//! - Access costs in EE cycles for I/O registers and cached vs uncached memory
//!   (`ps2_types::bus::Cost`); ps2tek gives about 40 EE cycles for an uncached
//!   main RAM access ("EE COP0 Caches") and nothing for I/O. Zero extra cycles
//!   are returned by the bus here until timing tests settle exact uncached RAM
//!   and I/O wait costs (`ps2-ee` models cache-miss fills separately).
//! - What answers in address-space gaps, and whether regions mirror beyond
//!   their documented sizes; unmapped reads return 0 and writes are ignored.
//! - Remaining Direct RDRAM serial control registers on `MCH_RICM` (1000F430h)
//!   and `MCH_DRD` (1000F440h) beyond `INIT` (21h), `CNFGA` (23h), `CNFGB`
//!   (24h), `DEVID` (40h), and `SETR` reset; reads return 0 and wait on
//!   further hardware tests.
#![forbid(unsafe_code)]

pub mod dmac;
pub mod intc;
pub mod timer;

#[cfg(test)]
mod tests;

pub use dmac::{Channel, DmaPeers, Dmac, NoPeers, RAM_LEN};
pub use timer::Timer;

use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use forge_jit_memory::{AliasProt, ArenaAlias, FastmemArena, FastmemControl, FastmemRegion};
use forge_state::{StateIo, Stateful, state_struct};
use ps2_types::Cycle;
use ps2_types::bus::{Cost, Device, EeBus};
use ps2_types::clock::Domain;
use ps2_types::dma::EeChannel;
use ps2_types::irq::{EeIrq, Lines};
use ps2_types::map::{self, IoBlock, Region};
use ps2_types::sched::Timed;

/// The savestate section's tag.
pub const SECTION: [u8; 4] = *b"EBUS";
/// The savestate section's version.
pub const VERSION: u32 = 4;

/// Size of the scratchpad in bytes: 16 KB (ps2tek, "Memory Map").
pub const SCRATCHPAD_LEN: usize = map::SCRATCHPAD_LEN as usize;

/// Size of the BIOS ROM in bytes: 4 MB (ps2tek, "Memory Map").
pub const ROM_LEN: usize = 4 << 20;

/// Offset of `KPUTCHAR` in [`IoBlock::Misc`] (1000F180h; ps2tek, "I/O Maps").
pub const KPUTCHAR_OFFSET: u32 = 0x180;
/// Offset of `MCH_RICM` (RDRAM interface command) in [`IoBlock::Misc`] (`1000_F430h`).
pub const MCH_RICM_OFFSET: u32 = 0x430;
/// Offset of `MCH_DRD` (RDRAM data) in [`IoBlock::Misc`] (`1000_F440h`).
pub const MCH_DRD_OFFSET: u32 = 0x440;
/// Offset of `D_ENABLER` in [`IoBlock::Misc`] (1000F520h; ps2tek, "I/O Maps").
pub const D_ENABLER_OFFSET: u32 = 0x520;
/// Offset of `D_ENABLEW` in [`IoBlock::Misc`] (1000F590h; ps2tek, "I/O Maps").
pub const D_ENABLEW_OFFSET: u32 = 0x590;

/// Fixed capacity of the non-allocating `KPUTCHAR` capture buffer.
pub const KPUTCHAR_CAP: usize = 4096;

/// Extra bus cost returned for memory and I/O accesses.
///
/// Not known for I/O registers; ps2tek ("EE COP0 Caches") notes roughly 40 EE
/// cycles for an uncached main RAM access. Exact uncached RAM and I/O access
/// wait costs await timing tests (`ps2-ee` models cache-miss fills separately).
const ACCESS_COST: Cost = 0;

/// The mask of channels that can run when only `SPR_FROM` or `SPR_TO` can.
const SPR_FROM_ONLY: u16 = 1 << EeChannel::SprFrom as u16;
const SPR_TO_ONLY: u16 = 1 << EeChannel::SprTo as u16;

/// Non-serialized 4 KB page dirty bitmap for EE DMA writes into 32 MB main RAM
/// (8,192 pages = 128 x `u64` words), used by `ps2-ee-jit` for O(1) DMA SMC
/// invalidation without affecting savestates or structural equality.
#[derive(Clone, Copy, Debug)]
pub struct DmaDirtyPages {
    /// One bit per 4 KB physical page in 32 MB EE Main RAM.
    pub pages: [u64; 128],
    /// Two-word 128-bit summary mask where bit `w` is set iff `pages[w] != 0`.
    pub summary: [u64; 2],
}

impl Default for DmaDirtyPages {
    fn default() -> Self {
        Self { pages: [0u64; 128], summary: [0; 2] }
    }
}

impl PartialEq for DmaDirtyPages {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for DmaDirtyPages {}

impl DmaDirtyPages {
    /// Marks the 4 KB physical RAM page containing byte offset `off` as dirty.
    #[inline(always)]
    pub fn mark_offset(&mut self, off: usize) {
        let page = (off >> 12) & 0x1FFF;
        let w = page >> 6;
        self.pages[w] |= 1u64 << (page & 63);
        self.summary[w >> 6] |= 1u64 << (w & 63);
    }

    /// Marks the 4 KB physical RAM page(s) overlapping `[off, off + len)` as dirty.
    #[inline(always)]
    pub fn mark_range(&mut self, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        let first = (off >> 12) & 0x1FFF;
        let last = (off.saturating_add(len - 1) >> 12) & 0x1FFF;
        let w0 = first >> 6;
        self.pages[w0] |= 1u64 << (first & 63);
        self.summary[w0 >> 6] |= 1u64 << (w0 & 63);
        if last != first {
            let w1 = last >> 6;
            self.pages[w1] |= 1u64 << (last & 63);
            self.summary[w1 >> 6] |= 1u64 << (w1 & 63);
        }
    }

    /// Returns whether any physical RAM page has been dirtied by DMA since the last take/clear.
    #[inline(always)]
    #[must_use]
    pub const fn has_any(&self) -> bool {
        (self.summary[0] | self.summary[1]) != 0
    }

    /// Returns the 128-bit word-level summary mask.
    #[inline(always)]
    #[must_use]
    pub const fn summary(&self) -> [u64; 2] {
        self.summary
    }

    /// Copies and clears all dirty page bits into `out`, returning `true` if any were set.
    #[inline]
    pub fn take_into(&mut self, out: &mut [u64; 128]) -> bool {
        if !self.has_any() {
            return false;
        }
        *out = self.pages;
        self.clear();
        true
    }

    /// Clears all dirty page bits, touching only non-zero words.
    #[inline]
    pub fn clear(&mut self) {
        for half in 0..2 {
            let mut bits = self.summary[half];
            if bits == 0 {
                continue;
            }
            self.summary[half] = 0;
            let base = half * 64;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                self.pages[base + tz] = 0;
                bits &= bits - 1;
            }
        }
    }
}

/// Non-serialized cached boolean ignored by structural equality checks.
#[derive(Clone, Copy, Debug, Default)]
struct CachedBool(bool);

impl PartialEq for CachedBool {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for CachedBool {}

/// Non-serialized cached 16-bit bitmask ignored by structural equality checks.
#[derive(Clone, Copy, Debug, Default)]
struct CachedU16(u16);

impl PartialEq for CachedU16 {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for CachedU16 {}

/// Non-serialized per-timer lazy advancement and next-event cache.
#[derive(Clone, Copy, Debug)]
struct CachedTimers {
    at: [Cycle; 4],
    next_ev: [Cycle; 4],
    min_next: Cycle,
}

impl Default for CachedTimers {
    fn default() -> Self {
        Self {
            at: [0; 4],
            next_ev: [ps2_types::sched::NEVER; 4],
            min_next: ps2_types::sched::NEVER,
        }
    }
}

impl PartialEq for CachedTimers {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for CachedTimers {}

/// Backing storage for EE main RAM or scratchpad: starts as a plain heap `Vec<u8>`
/// and promotes seamlessly into a canonical RW [`FastmemRegion`] inside a 4 GiB
/// hardware fastmem arena when an EE dynamic recompiler runs.
pub enum BusMem {
    /// Standard heap byte buffer.
    Heap(Vec<u8>),
    /// Canonical read/write view of a hardware fastmem backing region.
    Arena(FastmemRegion),
}

impl Default for BusMem {
    #[inline]
    fn default() -> Self {
        Self::Heap(Vec::new())
    }
}

impl BusMem {
    /// Returns the underlying byte slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Heap(v) => v.as_slice(),
            Self::Arena(r) => r,
        }
    }

    /// Returns the underlying mutable byte slice.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Heap(v) => v.as_mut_slice(),
            Self::Arena(r) => r,
        }
    }
}

impl Deref for BusMem {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl DerefMut for BusMem {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for BusMem {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for BusMem {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Clone for BusMem {
    fn clone(&self) -> Self {
        Self::Heap(self.as_slice().to_vec())
    }
}

impl fmt::Debug for BusMem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BusMem").field("len", &self.len()).finish()
    }
}

impl PartialEq for BusMem {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for BusMem {}

impl Stateful for BusMem {
    fn state(&mut self, io: &mut StateIo) {
        match self {
            Self::Heap(v) => v.state(io),
            Self::Arena(r) => {
                let mut len = r.len() as u64;
                len.state(io);
                if io.loading() {
                    if len as usize == r.len() {
                        io.bytes(r);
                    } else {
                        let mut v = vec![0u8; len as usize];
                        io.bytes(&mut v);
                        *self = Self::Heap(v);
                    }
                } else {
                    io.bytes(r);
                }
            }
        }
    }
}

/// Non-serialized optional [`FastmemControl`] ignored by `PartialEq` and `Clone`.
#[derive(Default)]
struct CachedFastmem {
    ctrl: Option<FastmemControl>,
    /// Bitmask of enabled user-accessible RAM alias windows:
    /// bit 0 = `0x0000_0000`, bit 1 = `0x2000_0000`, bit 2 = `0x3010_0000..0x3200_0000`.
    window_mask: core::sync::atomic::AtomicU8,
}

impl Clone for CachedFastmem {
    #[inline]
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl fmt::Debug for CachedFastmem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("CachedFastmem").field(&self.ctrl.is_some()).finish()
    }
}

impl PartialEq for CachedFastmem {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for CachedFastmem {}

/// The bus and what it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bus {
    /// The cycle that the DMAC and timers have caught up to.
    pub at: Cycle,
    /// Main RAM, 32 MB.
    pub ram: BusMem,
    /// The scratchpad, 16 KB.
    pub scratchpad: BusMem,
    /// `INTC_STAT`.
    pub intc_stat: u32,
    /// `INTC_MASK`.
    pub intc_mask: u32,
    /// Lines raised since the controller last took them ([`Lines`]).
    pub raised: u32,
    /// EE cycle at which a rising `(INTC_STAT & INTC_MASK)` edge reaches INT0
    /// (`0` when no propagation delay is active).
    pub int0_assert_at: Cycle,
    /// The DMAC's own registers.
    pub dmac: Dmac,
    /// The ten channels, by number ([`EeChannel`]).
    pub channels: [Channel; 10],
    /// The four timers.
    pub timers: [Timer; 4],
    /// Whether scanline and VBLANK timings use PAL (`true`) or NTSC (`false`).
    pub pal: bool,
    /// Latched `MCH_RICM` (`1000_F430h`) Direct RDRAM interface command register.
    pub mch_ricm: u32,
    /// Latched `MCH_DRD` (`1000_F440h`) Direct RDRAM data register.
    pub mch_drd: u32,
    /// Direct RDRAM `INIT` (`0x21`) registers for two 16 MB devices (32 MB retail RDRAM).
    pub rdram_init: [u16; 2],
    /// Direct RDRAM `DEVID` (`0x40`) registers for two 16 MB devices.
    pub rdram_devid: [u16; 2],
    /// The BIOS ROM, 4 MB: `ps2-bios`'s, shared read-only behind `Arc<[u8]>` so
    /// cloning a machine never copies 4 MB, and never saved as it never changes.
    pub rom: Arc<[u8]>,
    /// Fixed non-allocating buffer capturing bytes written to `KPUTCHAR`.
    kputchar_buf: [u8; KPUTCHAR_CAP],
    /// Number of valid bytes in `kputchar_buf`.
    kputchar_len: u16,
    /// Cached result of `dmac.enabled() && dmac::has_runnable_channel(...)` so
    /// hot main RAM accesses and `next_event()` avoid scanning all 10 channels.
    dma_runnable_cached: CachedBool,
    /// Cached bitmask of currently runnable DMA channels (bits `0..=9`).
    dma_runnable_mask: CachedU16,
    /// Cached bitmask of channels currently active (`CHCR.STR == 1`).
    dma_active_mask: CachedU16,
    /// Cached bitmask of active external DMA channels waiting on DREQ (`0..=7`).
    dma_waiting_mask: CachedU16,
    /// Cached flag: whether any currently runnable DMA channel writes to main RAM.
    dma_ram_write_cached: CachedBool,
    /// Cached flag: whether any currently runnable DMA channel touches scratchpad.
    dma_spr_cached: CachedBool,
    /// Non-serialized lazy per-timer clock and next-event cache.
    timer_cache: CachedTimers,
    /// Non-serialized 4 KB page dirty bitmap updated on every DMAC write to EE RAM.
    pub dma_dirty_pages: DmaDirtyPages,
    /// Non-serialized hardware fastmem arena control handle (allocated lazily on first JIT run).
    fastmem: CachedFastmem,
}

impl Default for Bus {
    fn default() -> Self {
        Self {
            at: 0,
            ram: BusMem::default(),
            scratchpad: BusMem::default(),
            intc_stat: 0,
            intc_mask: 0,
            raised: 0,
            int0_assert_at: 0,
            dmac: Dmac::default(),
            channels: [Channel::default(); 10],
            timers: [Timer::default(); 4],
            pal: false,
            mch_ricm: 0,
            mch_drd: 0,
            rdram_init: [0x1F; 2],
            rdram_devid: [0; 2],
            rom: Arc::from(Vec::new()),
            kputchar_buf: [0; KPUTCHAR_CAP],
            kputchar_len: 0,
            dma_runnable_cached: CachedBool(false),
            dma_runnable_mask: CachedU16(0),
            dma_active_mask: CachedU16(0),
            dma_waiting_mask: CachedU16(0),
            dma_ram_write_cached: CachedBool(false),
            dma_spr_cached: CachedBool(false),
            timer_cache: CachedTimers::default(),
            dma_dirty_pages: DmaDirtyPages::default(),
            fastmem: CachedFastmem::default(),
        }
    }
}

state_struct!(
    Bus {
        at,
        ram,
        scratchpad,
        intc_stat,
        intc_mask,
        raised,
        int0_assert_at,
        dmac,
        channels,
        timers,
        pal,
        mch_ricm,
        mch_drd,
        rdram_init,
        rdram_devid,
    }
    skip {
        rom,
        kputchar_buf,
        kputchar_len,
        dma_runnable_cached,
        dma_runnable_mask,
        dma_active_mask,
        dma_waiting_mask,
        dma_ram_write_cached,
        dma_spr_cached,
        timer_cache,
        dma_dirty_pages,
        fastmem,
    }
);

impl Bus {
    /// Creates a powered-on bus with 32 MB main RAM filled with `ram_fill`,
    /// 16 KB zeroed scratchpad, 4 MB zeroed ROM, and `D_ENABLER` set to the
    /// documented boot value (`0x1201`; ps2tek, "DMAC I/O").
    #[must_use]
    pub fn new(ram_fill: u8, pal: bool) -> Self {
        let mut bus = Self {
            ram: BusMem::Heap(vec![ram_fill; RAM_LEN]),
            scratchpad: BusMem::Heap(vec![0; SCRATCHPAD_LEN]),
            rom: Arc::from(vec![0; ROM_LEN]),
            pal,
            ..Self::default()
        };
        bus.dmac.enable = dmac::D_ENABLER_BOOT;
        bus
    }

    /// Promotes `ram` and `scratchpad` into a 4 GiB hardware fastmem arena
    /// (aliasing 32 MiB RAM at KUSEG `0x0000_0000`, uncached `0x2000_0000`,
    /// accelerated `0x3000_0000`, KSEG0 `0x8000_0000`, KSEG1 `0xA000_0000`, and
    /// 16 KiB scratchpad at `0x7000_0000`) and returns the arena base pointer.
    pub fn ensure_fastmem(&mut self) -> Option<*mut u8> {
        if let Some(ctrl) = &self.fastmem.ctrl {
            return Some(ctrl.arena_base());
        }
        if self.ram.len() != RAM_LEN || self.scratchpad.len() != SCRATCHPAD_LEN {
            return None;
        }
        let aliases = [
            ArenaAlias { guest_offset: 0x0000_0000, region_index: 0 },
            ArenaAlias { guest_offset: 0x2000_0000, region_index: 0 },
            ArenaAlias { guest_offset: 0x3000_0000, region_index: 0 },
            ArenaAlias { guest_offset: 0x8000_0000, region_index: 0 },
            ArenaAlias { guest_offset: 0xA000_0000, region_index: 0 },
            ArenaAlias { guest_offset: 0x7000_0000, region_index: 1 },
        ];
        let arena = FastmemArena::new(&[RAM_LEN, SCRATCHPAD_LEN], &aliases).ok()?;
        let (ctrl, mut regions) = arena.into_parts();
        let mut spr_reg = regions.pop()?;
        let mut ram_reg = regions.pop()?;
        ram_reg.copy_from_slice(self.ram.as_slice());
        spr_reg.copy_from_slice(self.scratchpad.as_slice());
        // PS2 BIOS leaves 0x3000_0000..0x300F_FFFF unmapped; scratchpad stays
        // PROT_NONE so SPR DMA bursts never trigger mprotect.
        let _ = ctrl.protect_alias(0x3000_0000, 0x0010_0000, AliasProt::None);
        let _ = ctrl.protect_alias(0x7000_0000, SCRATCHPAD_LEN, AliasProt::None);
        let base = ctrl.arena_base();
        self.ram = BusMem::Arena(ram_reg);
        self.scratchpad = BusMem::Arena(spr_reg);
        self.fastmem.ctrl = Some(ctrl);
        self.fastmem.window_mask.store(0x1F, core::sync::atomic::Ordering::Relaxed);
        Some(base)
    }

    /// Host page size of the active fastmem arena (`4096` if inactive).
    #[inline]
    #[must_use]
    pub fn fastmem_page_size(&self) -> usize {
        self.fastmem.ctrl.as_ref().map_or(4096, FastmemControl::page_size)
    }

    /// Sets write protection on every currently enabled arena alias overlapping
    /// the 4 KiB physical RAM page `phys_page_4k` (never exposing disabled TLB
    /// windows or the unmapped `0x3000_0000..0x300F_FFFF` UCAB hole).
    #[inline]
    pub fn fastmem_protect_ram_page(&self, phys_page_4k: usize, read_only: bool) {
        if let Some(ctrl) = &self.fastmem.ctrl {
            let off = (phys_page_4k * 4096) as u32;
            let prot = if read_only { AliasProt::ReadOnly } else { AliasProt::ReadWrite };
            let mask = self.fastmem.window_mask.load(core::sync::atomic::Ordering::Relaxed);
            if (mask & (1 << 0)) != 0 {
                let _ = ctrl.protect_alias(off, 4096, prot);
            }
            if (mask & (1 << 1)) != 0 {
                let _ = ctrl.protect_alias(0x2000_0000 + off, 4096, prot);
            }
            if (mask & (1 << 2)) != 0 && off >= 0x0010_0000 {
                let _ = ctrl.protect_alias(0x3000_0000 + off, 4096, prot);
            }
            if (mask & (1 << 3)) != 0 {
                let _ = ctrl.protect_alias(0x8000_0000 + off, 4096, prot);
            }
            if (mask & (1 << 4)) != 0 {
                let _ = ctrl.protect_alias(0xA000_0000 + off, 4096, prot);
            }
        }
    }

    /// Sets the protection of a guest virtual alias window in the fastmem arena.
    #[inline]
    pub fn fastmem_set_window_prot(&self, guest_offset: u32, len: usize, prot: u8) {
        if let Some(ctrl) = &self.fastmem.ctrl {
            let p = match prot {
                0 => AliasProt::None,
                1 => AliasProt::ReadOnly,
                _ => AliasProt::ReadWrite,
            };
            let _ = ctrl.protect_alias(guest_offset, len, p);
            let bit = match guest_offset {
                0x0000_0000 => 1u8 << 0,
                0x2000_0000 => 1u8 << 1,
                0x3010_0000 => 1u8 << 2,
                0x8000_0000 => 1u8 << 3,
                0xA000_0000 => 1u8 << 4,
                _ => 0,
            };
            if bit != 0 {
                if prot != 0 {
                    self.fastmem.window_mask.fetch_or(bit, core::sync::atomic::Ordering::Relaxed);
                } else {
                    self.fastmem.window_mask.fetch_and(!bit, core::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }

    /// Resets the bus without reallocating RAM, scratchpad, or ROM buffers.
    pub fn reset(&mut self, ram_fill: u8) {
        self.at = 0;
        self.ram.fill(ram_fill);
        self.scratchpad.fill(0);
        self.intc_stat = 0;
        self.intc_mask = 0;
        self.raised = 0;
        self.int0_assert_at = 0;
        self.dmac = Dmac { enable: dmac::D_ENABLER_BOOT, ..Dmac::default() };
        self.channels = [Channel::default(); 10];
        self.timers = [Timer::default(); 4];
        self.mch_ricm = 0;
        self.mch_drd = 0;
        self.rdram_init = [0x1F; 2];
        self.rdram_devid = [0; 2];
        self.kputchar_buf.fill(0);
        self.kputchar_len = 0;
        self.dma_runnable_cached = CachedBool(false);
        self.dma_runnable_mask = CachedU16(0);
        self.dma_active_mask = CachedU16(0);
        self.dma_waiting_mask = CachedU16(0);
        self.dma_ram_write_cached = CachedBool(false);
        self.dma_spr_cached = CachedBool(false);
        self.reset_timer_cache_to_at();
    }

    /// Copies BIOS ROM bytes into a new read-only 4 MB `Arc<[u8]>` buffer
    /// (zero-padding any tail).
    pub fn load_rom(&mut self, data: &[u8]) {
        let mut buf = vec![0u8; ROM_LEN];
        let n = data.len().min(ROM_LEN);
        buf[..n].copy_from_slice(&data[..n]);
        self.rom = Arc::from(buf);
    }

    /// Installs an already-allocated read-only 4 MB BIOS ROM without copying.
    pub fn set_rom_shared(&mut self, rom: Arc<[u8]>) {
        if rom.len() == ROM_LEN {
            self.rom = rom;
        } else {
            self.load_rom(&rom);
        }
    }

    /// Bytes written to `KPUTCHAR` (1000F180h) since the last clear or drain.
    #[must_use]
    pub fn kputchar_output(&self) -> &[u8] {
        &self.kputchar_buf[..usize::from(self.kputchar_len)]
    }

    /// Number of buffered `KPUTCHAR` bytes waiting to be read or drained.
    #[must_use]
    pub fn kputchar_len(&self) -> usize {
        usize::from(self.kputchar_len)
    }

    /// Appends buffered `KPUTCHAR` bytes to `out`, resets the buffer length to
    /// zero, and returns the number of bytes drained.
    pub fn drain_kputchar_into(&mut self, out: &mut Vec<u8>) -> usize {
        let len = usize::from(self.kputchar_len);
        if len > 0 {
            out.extend_from_slice(&self.kputchar_buf[..len]);
            self.kputchar_buf[..len].fill(0);
            self.kputchar_len = 0;
        }
        len
    }

    /// Clears the `KPUTCHAR` capture buffer without allocating.
    pub fn clear_kputchar(&mut self) {
        self.kputchar_buf.fill(0);
        self.kputchar_len = 0;
    }

    /// Recomputes `timer_cache` assuming all 4 timers are synced to `self.at`.
    fn reset_timer_cache_to_at(&mut self) {
        let mut min_next = ps2_types::sched::NEVER;
        for i in 0..4 {
            self.timer_cache.at[i] = self.at;
            let ev = self.timers[i].next_event(self.at, self.pal);
            self.timer_cache.next_ev[i] = ev;
            min_next = min_next.min(ev);
        }
        self.timer_cache.min_next = min_next;
    }

    /// Recomputes `timer_cache.next_ev[idx]` and `timer_cache.min_next`.
    #[inline]
    fn refresh_timer_next_event(&mut self, idx: usize) {
        let ev = self.timers[idx].next_event(self.timer_cache.at[idx], self.pal);
        self.timer_cache.next_ev[idx] = ev;
        self.timer_cache.min_next = self.timer_cache.next_ev[0]
            .min(self.timer_cache.next_ev[1])
            .min(self.timer_cache.next_ev[2])
            .min(self.timer_cache.next_ev[3]);
    }

    /// Lazily advances one EE timer `idx` to `to` if behind, updating its cached next event.
    #[inline]
    fn advance_timer(&mut self, idx: usize, to: Cycle) {
        let from = self.timer_cache.at[idx];
        if to > from {
            self.timers[idx].advance(from, to, self.pal, timer::TIMER_IRQS[idx], &mut self.raised);
            self.timer_cache.at[idx] = to;
            self.refresh_timer_next_event(idx);
        }
    }

    /// Fast-path read of `Tn_COUNT` for an ungated, non-IRQ enabled timer,
    /// returning `(count, next_tick_ee_cycle)` so tight game polling loops
    /// (such as `T3_COUNT` HBlank/VSync waits) avoid `next_event` recomputation
    /// and can fast-forward unchanged poll cycles cleanly without skipping ticks.
    #[inline]
    pub fn fast_read_timer_count(&mut self, idx: usize, now: Cycle) -> Option<(u32, Cycle)> {
        let t = self.timers.get_mut(idx)?;
        let mode = t.mode;
        // Require CUE=1, GATE=0, CMPE=0, OVFE=0, ZRET=0 so no IRQ or compare
        // reset side effect can occur.
        if (mode
            & (timer::MODE_CUE
                | timer::MODE_GATE
                | timer::MODE_CMPE
                | timer::MODE_OVFE
                | timer::MODE_ZRET))
            != timer::MODE_CUE
        {
            return None;
        }
        let clks = mode & timer::MODE_CLKS_MASK;
        let from = self.timer_cache.at[idx];
        let next_tick = match clks {
            0 => ((now >> 1) + 1) << 1,
            1 => ((now >> 5) + 1) << 5,
            2 => ((now >> 9) + 1) << 9,
            _ => {
                let line = if self.pal { timer::PAL_EE_PER_LINE } else { timer::NTSC_EE_PER_LINE };
                ((now / line) + 1) * line
            }
        };
        if now > from {
            let ticks = match clks {
                0 => (now >> 1) - (from >> 1),
                1 => (now >> 5) - (from >> 5),
                2 => (now >> 9) - (from >> 9),
                _ => {
                    let line =
                        if self.pal { timer::PAL_EE_PER_LINE } else { timer::NTSC_EE_PER_LINE };
                    (now / line) - (from / line)
                }
            };
            if ticks > 0 {
                let new_sum = u64::from(t.count).wrapping_add(ticks);
                if new_sum >= 0x1_0000 {
                    t.mode |= timer::MODE_OVFF;
                }
                t.count = (new_sum & 0xFFFF) as u32;
            }
            self.timer_cache.at[idx] = now;
        }
        Some((t.count, next_tick))
    }

    /// Updates the INT0 rising-edge propagation timestamp after any mutation
    /// to `intc_stat`, `intc_mask`, or `raised`.
    #[inline]
    fn update_int0_edge(&mut self, was_raw: bool, now: Cycle) {
        let is_raw = intc::raw_asserted(self.intc_stat, self.intc_mask, self.raised);
        if !was_raw && is_raw {
            self.int0_assert_at = now.saturating_add(intc::INT0_PROPAGATION_CYCLES);
        } else if !is_raw {
            self.int0_assert_at = 0;
        }
    }

    /// Synchronizes all four EE timers to `to` and absorbs any raised IRQs.
    pub fn sync_all_timers(&mut self, to: Cycle) {
        let was_raw = intc::raw_asserted(self.intc_stat, self.intc_mask, self.raised);
        for i in 0..4 {
            self.advance_timer(i, to);
        }
        intc::absorb_raised(&mut self.intc_stat, &mut self.raised);
        self.update_int0_edge(was_raw, to);
    }

    /// Saves or loads the bus's section, reading the v1 to v4 layouts, and
    /// rejecting invalid RAM or scratchpad sizes on load so the core cannot
    /// panic on corrupted states.
    pub fn state_section(&mut self, io: &mut StateIo) {
        if !io.loading() {
            self.sync_all_timers(self.at);
        }
        let mut timer_at = self.timer_cache.at;
        io.section(SECTION, VERSION, |io, version| {
            match version {
                VERSION => {
                    io.io(self);
                    // A timer that was read can be ahead of the bus.
                    for at in &mut timer_at {
                        io.io(at);
                    }
                }
                3 => io.io(self),
                2 => {
                    io.io(&mut self.at);
                    io.io(&mut self.ram);
                    io.io(&mut self.scratchpad);
                    io.io(&mut self.intc_stat);
                    io.io(&mut self.intc_mask);
                    io.io(&mut self.raised);
                    io.io(&mut self.dmac);
                    io.io(&mut self.channels);
                    io.io(&mut self.timers);
                    io.io(&mut self.pal);
                    io.io(&mut self.mch_ricm);
                    io.io(&mut self.mch_drd);
                    io.io(&mut self.rdram_init);
                    io.io(&mut self.rdram_devid);
                    self.int0_assert_at = 0;
                }
                1 => {
                    io.io(&mut self.at);
                    io.io(&mut self.ram);
                    io.io(&mut self.scratchpad);
                    io.io(&mut self.intc_stat);
                    io.io(&mut self.intc_mask);
                    io.io(&mut self.raised);
                    io.io(&mut self.dmac);
                    io.io(&mut self.channels);
                    io.io(&mut self.timers);
                    io.io(&mut self.pal);
                    self.mch_ricm = 0;
                    self.mch_drd = 0;
                    self.rdram_init = [0x1F; 2];
                    self.rdram_devid = [0; 2];
                    self.int0_assert_at = 0;
                }
                _ => io.fail(format!("unsupported EBUS section version {version}")),
            }
            if io.loading() && io.failed().is_none() {
                self.clear_kputchar();
                self.refresh_dma_runnable_cache();
                self.reset_timer_cache_to_at();
                if version == VERSION {
                    self.timer_cache.at = timer_at;
                    for i in 0..4 {
                        self.refresh_timer_next_event(i);
                    }
                }
                if self.ram.len() != RAM_LEN {
                    io.fail(format!("EBUS ram length {} is not {RAM_LEN}", self.ram.len()));
                } else if self.scratchpad.len() != SCRATCHPAD_LEN {
                    io.fail(format!(
                        "EBUS scratchpad length {} is not {SCRATCHPAD_LEN}",
                        self.scratchpad.len()
                    ));
                }
            }
        });
    }

    /// Whether the interrupt controller asserts INT0 to the EE.
    #[must_use]
    pub const fn int0_asserted(&self) -> bool {
        intc::int0_asserted(
            self.intc_stat,
            self.intc_mask,
            self.raised,
            self.at,
            self.int0_assert_at,
        )
    }

    /// Whether the DMAC asserts INT1 to the EE.
    #[must_use]
    pub const fn int1_asserted(&self) -> bool {
        self.dmac.int1_asserted()
    }

    /// Current value of COP0 condition line `CPCOND0` driven by `D_PCR` and `D_STAT`.
    #[must_use]
    pub const fn cpcond0(&self) -> bool {
        self.dmac.cpcond0()
    }

    /// Whether the DMAC is enabled and at least one channel has `CHCR.STR` set.
    #[must_use]
    pub fn any_dma_active(&self) -> bool {
        self.dmac.enabled() && self.channels.iter().any(Channel::active)
    }

    /// Recomputes the cached DMA runnability flags from `dmac` and `channels`.
    #[inline]
    pub fn refresh_dma_runnable_cache(&mut self) {
        let mut active_mask = 0u16;
        for (idx, state) in self.channels.iter().enumerate() {
            if state.active() {
                active_mask |= 1 << (idx as u16);
            }
        }
        self.refresh_dma_runnable_cache_for_mask(active_mask);
    }

    /// Recomputes the cached DMA runnability flags inspecting only channels
    /// set in `active_mask`.
    #[inline]
    fn refresh_dma_runnable_cache_for_mask(&mut self, active_mask: u16) {
        self.dma_active_mask = CachedU16(active_mask);
        if active_mask == 0 {
            self.dma_runnable_cached = CachedBool(false);
            self.dma_runnable_mask = CachedU16(0);
            self.dma_waiting_mask = CachedU16(0);
            self.dma_ram_write_cached = CachedBool(false);
            self.dma_spr_cached = CachedBool(false);
            return;
        }
        let mut waiting_mask = 0u16;
        if !self.dmac.enabled() {
            let mut m = active_mask & 0x00FF;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                if self.channels[idx].waiting_dreq {
                    waiting_mask |= 1 << (idx as u16);
                }
            }
            self.dma_runnable_cached = CachedBool(false);
            self.dma_runnable_mask = CachedU16(0);
            self.dma_waiting_mask = CachedU16(waiting_mask);
            self.dma_ram_write_cached = CachedBool(false);
            self.dma_spr_cached = CachedBool(false);
            return;
        }
        let pcr_mask = if (self.dmac.pcr & dmac::D_PCR_PCE) != 0 {
            ((self.dmac.pcr >> 16) as u16) & 0x03FF
        } else {
            0x03FF
        };
        let mut runnable_mask = 0u16;
        let mut ram_write = false;
        let mut spr = false;
        let mut m = active_mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m - 1;
            let state = &self.channels[idx];
            let bit = 1u16 << (idx as u16);
            if state.waiting_dreq {
                if idx < 8 {
                    waiting_mask |= bit;
                }
                continue;
            }
            if (pcr_mask & bit) != 0 && !state.mfifo_stalled {
                runnable_mask |= bit;
                match idx {
                    3 | 5 => ram_write = true,
                    8 => {
                        ram_write = true;
                        spr = true;
                    }
                    9 => {
                        spr = true;
                    }
                    1 | 7 => {
                        if (state.chcr & 1) == 0 {
                            ram_write = true;
                        }
                        if (state.madr & 0x8000_0000) != 0 {
                            spr = true;
                        }
                    }
                    _ => {
                        if (state.madr & 0x8000_0000) != 0 {
                            spr = true;
                        }
                    }
                }
            }
        }
        self.dma_runnable_cached = CachedBool(runnable_mask != 0);
        self.dma_runnable_mask = CachedU16(runnable_mask);
        self.dma_waiting_mask = CachedU16(waiting_mask);
        self.dma_ram_write_cached = CachedBool(ram_write);
        self.dma_spr_cached = CachedBool(spr);
    }

    /// Bitmask of active external DMA channels currently waiting on DREQ.
    #[inline]
    #[must_use]
    pub const fn dma_waiting_mask(&self) -> u16 {
        self.dma_waiting_mask.0
    }

    /// Whether any active external DMA channel is currently waiting on DREQ.
    #[inline]
    #[must_use]
    pub const fn any_dma_waiting(&self) -> bool {
        self.dma_waiting_mask.0 != 0
    }

    /// Whether the DMAC is enabled and at least one channel is currently
    /// runnable (active, permitted by `D_PCR`, and not stalled on `dreq` or
    /// MFIFO empty).
    #[inline]
    #[must_use]
    pub const fn any_dma_runnable(&self) -> bool {
        self.dma_runnable_cached.0
    }

    /// Whether any currently runnable DMAC channel writes into main RAM.
    #[inline]
    #[must_use]
    pub const fn any_ram_writing_dma_runnable(&self) -> bool {
        self.dma_ram_write_cached.0
    }

    /// Whether any currently runnable DMAC channel touches the 16 KB scratchpad.
    #[inline]
    #[must_use]
    pub const fn any_spr_dma_runnable(&self) -> bool {
        self.dma_spr_cached.0
    }

    /// Clears `waiting_dreq` on `ch` at `now` so the DMAC will re-query its
    /// peer, catching up to `now` first so idle time before the wakeup is
    /// never credited to the waking channel.
    pub fn wake_dma_channel<P: DmaPeers + ?Sized>(
        &mut self,
        ch: EeChannel,
        now: Cycle,
        peers: &mut P,
    ) {
        let state = &self.channels[ch as usize];
        if state.active() && state.waiting_dreq && now > self.at {
            self.catch_up_with_peers(now, peers);
        }
        dmac::wake_channel(&mut self.channels, ch);
        self.refresh_dma_runnable_cache();
    }

    /// Re-queries `dreq(now)` for every active external channel waiting on its
    /// peer, catching up to `now` before clearing `waiting_dreq` so idle time
    /// before the wakeup is never retroactively granted as DMA bandwidth.
    ///
    /// Returns `true` if any channel was woken.
    #[inline]
    pub fn poll_dma_peers<P: DmaPeers + ?Sized>(&mut self, now: Cycle, peers: &mut P) -> bool {
        let hint = self.dma_waiting_mask.0;
        if hint == 0 {
            return false;
        }
        let ready = dmac::ready_waiting_mask_hint(&self.channels, hint, now, peers);
        if ready == 0 {
            return false;
        }
        if now > self.at {
            self.catch_up_with_peers(now, peers);
        }
        let woke = dmac::wake_channel_mask(&mut self.channels, ready);
        if woke {
            self.refresh_dma_runnable_cache();
        }
        woke
    }

    /// Raises one EE interrupt line at `now`, latching `T0_HOLD` and `T1_HOLD`
    /// if the line is [`EeIrq::Sbus`] (ps2tek, "EE Timers").
    pub fn raise_irq(&mut self, line: EeIrq, now: Cycle) {
        self.raise_irq_with_peers(line, now, &mut NoPeers);
    }

    /// Raises one EE interrupt line at `now`, catching up with `peers` before
    /// latching `T0_HOLD` and `T1_HOLD` when `line` is [`EeIrq::Sbus`].
    pub fn raise_irq_with_peers<P: DmaPeers + ?Sized>(
        &mut self,
        line: EeIrq,
        now: Cycle,
        peers: &mut P,
    ) {
        if line == EeIrq::Sbus {
            self.catch_up_with_peers(now, peers);
            self.advance_timer(0, now);
            self.advance_timer(1, now);
            self.timers[0].latch_hold();
            self.timers[1].latch_hold();
        }
        let was_raw = intc::raw_asserted(self.intc_stat, self.intc_mask, self.raised);
        intc::raise_line(&mut self.raised, line);
        intc::absorb_raised(&mut self.intc_stat, &mut self.raised);
        self.update_int0_edge(was_raw, now);
    }

    /// Takes all raised EE lines from `lines` at `now`, latching `T0_HOLD` and
    /// `T1_HOLD` if [`EeIrq::Sbus`] was raised.
    pub fn absorb_lines(&mut self, lines: &mut Lines, now: Cycle) {
        self.absorb_lines_with_peers(lines, now, &mut NoPeers);
    }

    /// Takes all raised EE lines from `lines` at `now`, catching up with `peers`
    /// before latching `T0_HOLD` and `T1_HOLD` if [`EeIrq::Sbus`] was raised.
    pub fn absorb_lines_with_peers<P: DmaPeers + ?Sized>(
        &mut self,
        lines: &mut Lines,
        now: Cycle,
        peers: &mut P,
    ) {
        let was_raw = intc::raw_asserted(self.intc_stat, self.intc_mask, self.raised);
        let taken = intc::take_lines(&mut self.raised, lines);
        if (taken & (1 << (EeIrq::Sbus as u32))) != 0 {
            self.catch_up_with_peers(now, peers);
            self.advance_timer(0, now);
            self.advance_timer(1, now);
            self.timers[0].latch_hold();
            self.timers[1].latch_hold();
        }
        intc::absorb_raised(&mut self.intc_stat, &mut self.raised);
        self.update_int0_edge(was_raw, now);
    }

    /// Catches up due timers and runnable DMAC channels to `to` using `peers`.
    pub fn catch_up_with_peers<P: DmaPeers + ?Sized>(&mut self, to: Cycle, peers: &mut P) {
        let was_raw = intc::raw_asserted(self.intc_stat, self.intc_mask, self.raised);
        let sbus_bit = 1u32 << (EeIrq::Sbus as u32);
        let sbus_pending = (self.raised & sbus_bit) != 0;

        if to > self.at {
            let from = self.at;
            if to >= self.timer_cache.min_next || sbus_pending {
                for i in 0..4 {
                    if to >= self.timer_cache.next_ev[i] || (sbus_pending && i < 2) {
                        self.advance_timer(i, to);
                    }
                }
            }
            if sbus_pending {
                self.timers[0].latch_hold();
                self.timers[1].latch_hold();
            }
            if self.dma_runnable_cached.0 {
                let (remaining_active, cache_dirty) = dmac::advance_with_masks(
                    &mut self.dmac,
                    &mut self.channels,
                    self.dma_active_mask.0,
                    self.dma_runnable_mask.0,
                    &mut self.ram,
                    &mut self.scratchpad,
                    &mut self.dma_dirty_pages,
                    from,
                    to,
                    peers,
                );
                if cache_dirty {
                    self.refresh_dma_runnable_cache_for_mask(remaining_active);
                }
            }
            self.at = to;
        } else if sbus_pending {
            self.advance_timer(0, self.at);
            self.advance_timer(1, self.at);
            self.timers[0].latch_hold();
            self.timers[1].latch_hold();
        }

        intc::absorb_raised(&mut self.intc_stat, &mut self.raised);
        self.update_int0_edge(was_raw, self.at);
    }

    /// Whether an access at `now` to the scratchpad's quadword at `offset` does the same
    /// whether the bus is caught up first or later.
    ///
    /// It does while one scratchpad channel is the only one that can run and its block
    /// goes on past `now`. All that happens until then is a copy of one quadword per bus
    /// cycle from `SADR` on, so only that stretch of the scratchpad is in use.
    #[inline]
    #[must_use]
    pub fn scratchpad_dma_can_wait(&self, offset: u32, now: Cycle) -> bool {
        let ch = match self.dma_runnable_mask.0 {
            SPR_FROM_ONLY if self.dmac.mfifo_drain().is_none() => EeChannel::SprFrom,
            SPR_TO_ONLY => EeChannel::SprTo,
            _ => return false,
        };
        let state = &self.channels[ch as usize];
        let quadwords = Domain::BUS.own_at(now).saturating_sub(Domain::BUS.own_at(self.at));
        let ahead = (offset >> 4).wrapping_sub(state.sadr >> 4) & (map::SCRATCHPAD_LEN / 16 - 1);
        let int0_rises = self.int0_assert_at > self.at && self.int0_assert_at <= now;
        u64::from(state.qwc) > quadwords
            && u64::from(ahead) >= quadwords
            && !state.tte_pending
            && now < self.timer_cache.min_next
            && self.raised == 0
            && !int0_rises
    }

    /// Returns the scratchpad slice after catching up any runnable DMA to `now`.
    pub fn scratchpad_with_peers<P: DmaPeers + ?Sized>(
        &mut self,
        now: Cycle,
        peers: &mut P,
    ) -> &mut [u8] {
        if self.any_spr_dma_runnable() && now > self.at {
            self.catch_up_with_peers(now, peers);
        }
        &mut self.scratchpad
    }

    /// Reads `N` little-endian bytes from main RAM at `offset`, catching up
    /// runnable DMA first.
    #[must_use]
    pub fn read_ram_with_peers<const N: usize>(
        &mut self,
        offset: u32,
        now: Cycle,
        peers: &mut (impl DmaPeers + ?Sized),
    ) -> ([u8; N], Cost) {
        if self.any_dma_runnable() && now > self.at {
            self.catch_up_with_peers(now, peers);
        }
        let mut out = [0u8; N];
        let off = offset as usize;
        if let Some(slice) = self.ram.get(off..off + N) {
            out.copy_from_slice(slice);
        }
        (out, ACCESS_COST)
    }

    /// Writes `N` little-endian bytes to main RAM at `offset`, catching up
    /// runnable DMA first.
    pub fn write_ram_with_peers<const N: usize>(
        &mut self,
        offset: u32,
        bytes: [u8; N],
        now: Cycle,
        peers: &mut (impl DmaPeers + ?Sized),
    ) -> Cost {
        if self.any_dma_runnable() && now > self.at {
            self.catch_up_with_peers(now, peers);
        }
        let off = offset as usize;
        if let Some(slice) = self.ram.get_mut(off..off + N) {
            slice.copy_from_slice(&bytes);
            self.dma_dirty_pages.mark_range(off, N);
        }
        ACCESS_COST
    }

    /// Reads `N` little-endian bytes from the read-only BIOS ROM at `offset`.
    #[must_use]
    pub fn read_rom<const N: usize>(&self, offset: u32) -> ([u8; N], Cost) {
        let mut out = [0u8; N];
        let off = offset as usize;
        if let Some(slice) = self.rom.get(off..off + N) {
            out.copy_from_slice(slice);
        }
        (out, ACCESS_COST)
    }

    /// Reads a bus-owned I/O register (`Timers`, `DmacChannels`, `Dmac`,
    /// `Intc`, or `Misc`) of width `width` bytes (1, 2, 4, 8, or 16).
    ///
    /// Returns `None` for I/O blocks owned by sibling crates (`Ipu`, `Gif`,
    /// `Vif0`, `Vif1`, `GifFifo`, `IpuFifo`, `Sif`).
    pub fn read_local_io<P: DmaPeers + ?Sized>(
        &mut self,
        block: IoBlock,
        offset: u32,
        width: u8,
        now: Cycle,
        peers: &mut P,
    ) -> Option<(u128, Cost)> {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let word = match block {
            IoBlock::Timers => {
                let idx = (aligned / timer::TIMER_STRIDE) as usize;
                let reg = aligned % timer::TIMER_STRIDE;
                if idx < 4 {
                    let was_raw = intc::raw_asserted(self.intc_stat, self.intc_mask, self.raised);
                    self.advance_timer(idx, now);
                    intc::absorb_raised(&mut self.intc_stat, &mut self.raised);
                    self.update_int0_edge(was_raw, now);
                    self.timers[idx].read32(reg, idx < 2)
                } else {
                    0
                }
            }
            IoBlock::DmacChannels => {
                self.catch_up_with_peers(now, peers);
                if let Some((ch, reg)) = dmac::decode_channel(aligned) {
                    dmac::read_channel(ch, &self.channels[ch as usize], reg)
                } else {
                    0
                }
            }
            IoBlock::Dmac => {
                self.catch_up_with_peers(now, peers);
                self.dmac.read32(aligned)
            }
            IoBlock::Intc => {
                self.catch_up_with_peers(now, peers);
                intc::read32(self.intc_stat, self.intc_mask, aligned)
            }
            IoBlock::Misc => match aligned {
                MCH_RICM_OFFSET => 0,
                MCH_DRD_OFFSET => {
                    // Direct RDRAM serial register read (SOP = bits 9..6 == 0,
                    // register address = bits 27..16, SDEV = bits 4..0) across
                    // two 16 MB daisy-chained devices (32 MB total).
                    if ((self.mch_ricm >> 6) & 0xF) == 0 {
                        let sdev = (self.mch_ricm & 0x1F) as u16;
                        let sa = (self.mch_ricm >> 16) & 0xFFF;
                        let mut result = 0u32;
                        for i in 0..2 {
                            let init = self.rdram_init[i];
                            if (init & 0x1F) == sdev {
                                result = match sa {
                                    0x21 => u32::from(init),                // INIT
                                    0x23 => 0x0D0D, // CNFGA (128-Mbit / 16 MB)
                                    0x24 => 0x0090, // CNFGB
                                    0x40 => u32::from(self.rdram_devid[i]), // DEVID
                                    _ => 0,
                                };
                                break;
                            }
                            // Bit 7 (SRP) must be set to repeat serial packets downstream.
                            if (init & 0x80) == 0 {
                                break;
                            }
                        }
                        result
                    } else {
                        0
                    }
                }
                D_ENABLER_OFFSET => {
                    self.catch_up_with_peers(now, peers);
                    self.dmac.enable
                }
                // KPUTCHAR (write-only), D_ENABLEW (write-only), and undocumented
                // offsets read as 0.
                _ => 0,
            },
            _ => return None,
        };

        let val = match width {
            1 => u128::from((word >> shift) & 0xFF),
            2 => u128::from((word >> shift) & 0xFFFF),
            _ => u128::from(word),
        };
        Some((val, ACCESS_COST))
    }

    /// Writes a bus-owned I/O register (`Timers`, `DmacChannels`, `Dmac`,
    /// `Intc`, or `Misc`) of width `width` bytes (1, 2, 4, 8, or 16).
    ///
    /// Returns `None` for I/O blocks owned by sibling crates. Sub-word writes
    /// preserve untouched bytes on read/write registers while keeping untouched
    /// write-1-to-clear and write-1-to-toggle bits zero so they have no effect.
    pub fn write_local_io<P: DmaPeers + ?Sized>(
        &mut self,
        block: IoBlock,
        offset: u32,
        width: u8,
        value: u128,
        now: Cycle,
        peers: &mut P,
    ) -> Option<Cost> {
        let aligned = offset & !3;
        let shift = (offset & 3) * 8;
        let low32 = value as u32;
        let lane_mask: u32 = match width {
            1 => 0xFF << shift,
            2 => 0xFFFF << shift,
            _ => 0xFFFF_FFFF,
        };
        let shifted = if width < 4 { (low32 << shift) & lane_mask } else { low32 };

        match block {
            IoBlock::Timers => {
                let idx = (aligned / timer::TIMER_STRIDE) as usize;
                let reg = aligned % timer::TIMER_STRIDE;
                if idx < 4 {
                    let was_raw = intc::raw_asserted(self.intc_stat, self.intc_mask, self.raised);
                    self.advance_timer(idx, now);
                    let has_hold = idx < 2;
                    let t = &mut self.timers[idx];
                    let merged = if width >= 4 {
                        low32
                    } else if reg == timer::MODE_OFFSET {
                        // Config bits (0..=9) are RW; flag bits (10..=11) are W1C.
                        let old_cfg = t.mode & 0x03FF;
                        let new_cfg = (old_cfg & !lane_mask) | (shifted & 0x03FF);
                        let w1c = shifted & (timer::MODE_EQUF | timer::MODE_OVFF);
                        new_cfg | w1c
                    } else {
                        let old = t.read32(reg, has_hold);
                        (old & !lane_mask) | shifted
                    };
                    t.write32(reg, merged, has_hold);
                    self.refresh_timer_next_event(idx);
                    intc::absorb_raised(&mut self.intc_stat, &mut self.raised);
                    self.update_int0_edge(was_raw, now);
                }
            }
            IoBlock::DmacChannels => {
                self.catch_up_with_peers(now, peers);
                if let Some((ch, reg)) = dmac::decode_channel(aligned) {
                    let merged = if width >= 4 {
                        low32
                    } else {
                        let old = dmac::read_channel(ch, &self.channels[ch as usize], reg);
                        (old & !lane_mask) | shifted
                    };
                    dmac::write_channel(&self.dmac, &mut self.channels, ch, reg, merged);
                    self.refresh_dma_runnable_cache();
                }
            }
            IoBlock::Dmac => {
                self.catch_up_with_peers(now, peers);
                let merged = if width >= 4 || aligned == dmac::D_STAT_OFFSET {
                    // Every writable bit of D_STAT is write-1-to-clear or write-1-to-toggle,
                    // so untouched lanes must stay 0.
                    shifted
                } else {
                    let old = self.dmac.read32(aligned);
                    (old & !lane_mask) | shifted
                };
                self.dmac.write32(aligned, merged);
                if aligned == dmac::D_CTRL_OFFSET {
                    dmac::clear_stale_mfifo_stalls(&self.dmac, &mut self.channels);
                }
                self.refresh_dma_runnable_cache();
            }
            IoBlock::Intc => {
                self.catch_up_with_peers(now, peers);
                let was_raw = intc::raw_asserted(self.intc_stat, self.intc_mask, self.raised);
                // Both INTC_STAT (W1C) and INTC_MASK (W1T) treat 0 bits as no effect.
                intc::write32(&mut self.intc_stat, &mut self.intc_mask, aligned, shifted);
                self.update_int0_edge(was_raw, now);
            }
            IoBlock::Misc => {
                if offset == KPUTCHAR_OFFSET {
                    let len = usize::from(self.kputchar_len);
                    if len < KPUTCHAR_CAP {
                        self.kputchar_buf[len] = (value & 0xFF) as u8;
                        self.kputchar_len += 1;
                    }
                } else if aligned == MCH_RICM_OFFSET {
                    let sop = (low32 >> 6) & 0xF;
                    let broadcast = (low32 & (1 << 5)) != 0;
                    let sdev = (low32 & 0x1F) as u16;
                    let sa = (low32 >> 16) & 0xFFF;
                    match sop {
                        // SWR (serial register write): apply to matching device(s) in chain.
                        1 => {
                            let val = (self.mch_drd & 0xFFFF) as u16;
                            for i in 0..2 {
                                let old_init = self.rdram_init[i];
                                if broadcast || (old_init & 0x1F) == sdev {
                                    match sa {
                                        0x21 => self.rdram_init[i] = val,
                                        0x40 => self.rdram_devid[i] = val,
                                        _ => {}
                                    }
                                    if !broadcast {
                                        break;
                                    }
                                }
                                if !broadcast && (old_init & 0x80) == 0 {
                                    break;
                                }
                            }
                        }
                        // SETR / serial reset opcodes: reset INIT to unenumerated 0x1F.
                        0x2 | 0xB => {
                            self.rdram_init = [0x1F; 2];
                            self.rdram_devid = [0; 2];
                        }
                        _ => {}
                    }
                    self.mch_ricm = low32 & 0x7FFF_FFFF;
                } else if aligned == MCH_DRD_OFFSET {
                    self.mch_drd = low32;
                } else if aligned == D_ENABLEW_OFFSET {
                    self.catch_up_with_peers(now, peers);
                    self.dmac.enable =
                        if width >= 4 { low32 } else { (self.dmac.enable & !lane_mask) | shifted };
                    self.refresh_dma_runnable_cache();
                }
                // D_ENABLER (read-only), stray KPUTCHAR sub-offsets, and
                // undocumented offsets ignore writes.
            }
            _ => return None,
        }
        Some(ACCESS_COST)
    }

    /// Reads `N` little-endian bytes from physical address `phys` on standalone
    /// `Bus` (using `peers` for any DMA catch-up).
    fn read_phys<const N: usize>(&mut self, phys: u32, now: Cycle) -> ([u8; N], Cost) {
        let Some((region, offset)) = map::decode(phys) else {
            return ([0u8; N], ACCESS_COST);
        };
        match region {
            Region::Ram => self.read_ram_with_peers::<N>(offset, now, &mut NoPeers),
            Region::Rom => self.read_rom::<N>(offset),
            Region::Io => {
                let Some((block, block_off)) = map::decode_io(offset) else {
                    return ([0u8; N], ACCESS_COST);
                };
                if let Some((val, cost)) =
                    self.read_local_io(block, block_off, N as u8, now, &mut NoPeers)
                {
                    let full = val.to_le_bytes();
                    let mut out = [0u8; N];
                    out.copy_from_slice(&full[..N]);
                    (out, cost)
                } else {
                    ([0u8; N], ACCESS_COST)
                }
            }
            _ => ([0u8; N], ACCESS_COST),
        }
    }

    /// Writes `N` little-endian bytes to physical address `phys` on standalone `Bus`.
    fn write_phys<const N: usize>(&mut self, phys: u32, bytes: [u8; N], now: Cycle) -> Cost {
        let Some((region, offset)) = map::decode(phys) else {
            return ACCESS_COST;
        };
        match region {
            Region::Ram => self.write_ram_with_peers::<N>(offset, bytes, now, &mut NoPeers),
            Region::Rom => ACCESS_COST,
            Region::Io => {
                let Some((block, block_off)) = map::decode_io(offset) else {
                    return ACCESS_COST;
                };
                let mut full = [0u8; 16];
                full[..N].copy_from_slice(&bytes);
                let val = u128::from_le_bytes(full);
                self.write_local_io(block, block_off, N as u8, val, now, &mut NoPeers)
                    .unwrap_or(ACCESS_COST)
            }
            _ => ACCESS_COST,
        }
    }
}

impl Timed for Bus {
    #[inline]
    fn next_event(&self) -> Cycle {
        let dma_next = if self.dma_runnable_cached.0 {
            dmac::next_event_with_mask(
                &self.dmac,
                &self.channels,
                self.dma_runnable_mask.0,
                self.at,
            )
        } else {
            ps2_types::sched::NEVER
        };
        let int0_next = if self.int0_assert_at > self.at
            && intc::raw_asserted(self.intc_stat, self.intc_mask, self.raised)
        {
            self.int0_assert_at
        } else {
            ps2_types::sched::NEVER
        };
        dma_next.min(self.timer_cache.min_next).min(int0_next)
    }

    fn catch_up(&mut self, to: Cycle) {
        self.catch_up_with_peers(to, &mut NoPeers);
        self.sync_all_timers(to);
    }
}

impl Device for Bus {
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

impl EeBus for Bus {
    fn scratchpad(&mut self, now: Cycle) -> &mut [u8] {
        self.scratchpad_with_peers(now, &mut NoPeers)
    }

    #[inline]
    fn scratchpad_dma_can_wait(&self, offset: u32, now: Cycle) -> bool {
        Self::scratchpad_dma_can_wait(self, offset, now)
    }

    #[inline]
    fn scratchpad_as_is(&mut self) -> &mut [u8] {
        &mut self.scratchpad
    }

    #[inline]
    fn fast_ram(&self) -> Option<&[u8]> {
        (!self.dma_runnable_cached.0).then_some(self.ram.as_slice())
    }

    #[inline]
    fn fast_ram_mut(&mut self) -> Option<&mut [u8]> {
        (!self.dma_runnable_cached.0).then_some(self.ram.as_mut_slice())
    }

    #[inline]
    fn fast_scratchpad_mut(&mut self) -> Option<&mut [u8]> {
        (!self.dma_spr_cached.0).then_some(self.scratchpad.as_mut_slice())
    }

    #[inline(always)]
    fn has_dirty_ram_pages(&self) -> bool {
        self.dma_dirty_pages.has_any()
    }

    #[inline(always)]
    fn dirty_ram_summary(&self) -> [u64; 2] {
        self.dma_dirty_pages.summary()
    }

    #[inline]
    fn clear_dirty_ram_pages(&mut self) {
        self.dma_dirty_pages.clear();
    }

    #[inline]
    fn take_dirty_ram_pages(&mut self, out: &mut [u64; 128]) -> bool {
        self.dma_dirty_pages.take_into(out)
    }

    #[inline]
    fn fastmem_arena_base(&mut self) -> Option<*mut u8> {
        if self.dma_runnable_cached.0 { None } else { self.ensure_fastmem() }
    }

    #[inline]
    fn fastmem_page_size(&self) -> usize {
        Self::fastmem_page_size(self)
    }

    #[inline]
    fn fastmem_protect_ram_page(&self, phys_page_4k: usize, read_only: bool) {
        Self::fastmem_protect_ram_page(self, phys_page_4k, read_only);
    }

    #[inline]
    fn fastmem_set_window_prot(&self, guest_offset: u32, len: usize, prot: u8) {
        Self::fastmem_set_window_prot(self, guest_offset, len, prot);
    }
}
