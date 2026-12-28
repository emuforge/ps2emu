//! PlayStation 2 `forge_firmware::Watched` boundary watcher for `ps2emu-dev`
//! (compiled strictly under `--features firmware`, off by default;
//! `docs/hw/bios.md`, `guides/firmware.md`).
//!
//! No dump name, hash, path, or retail byte appears in this module. Structural
//! validation checks only 4 MB size and a readable `ROMDIR` `"RESET"` entry via
//! `ps2_bios::romdir::validate_rom_structure`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use forge_disc::Disc;
use forge_firmware::{Call, Memory, Options as CompareOptions, Register, Report, Watched, Write};
use ps2_bios::BiosBuild;
use ps2_bios::romdir::{ROM_LEN, validate_rom_structure};
use ps2_core::elf;
use ps2_core::{
    CpuMode, IOP_RAM_LEN, LoadedElf, Machine, MachineObserver, Settings, StepObserver,
    ee_status as status,
};
use ps2_gs::GsRenderConfig;
use ps2_gs_vk::VulkanGsBackend;
use ps2_sio2::memcard::{MemcardState, Superblock};
use ps2_sio2::pad::Pad;

/// Physical start of EE user main RAM (first 1 MB is EE kernel RAM).
const EE_USER_RAM_BASE: u32 = 0x0010_0000;
/// Physical end of EE main RAM (32 MB).
const EE_RAM_END: u32 = 0x0200_0000;
/// 4 KiB page shift for EE user-RAM dirty-page tracking.
const PAGE_SHIFT: u32 = 12;
/// 4 KiB page size in bytes.
const PAGE_SIZE: usize = 1 << PAGE_SHIFT;
/// Number of 4 KiB pages in EE user RAM (`0x0010_0000..0x0200_0000` = 7,936 pages).
const USER_RAM_PAGES: usize = ((EE_RAM_END - EE_USER_RAM_BASE) as usize) >> PAGE_SHIFT;
/// `u64` words in the 4 KiB EE user-RAM dirty-page bitmap (`124 x u64` = 992 bytes).
const USER_RAM_BITMAP_WORDS: usize = USER_RAM_PAGES / 64;
/// Offset (in `u64` words) of EE user RAM inside `ps2_bus::DmaDirtyPages::pages` (`256 / 64 = 4`).
const DMA_DIRTY_USER_WORD_OFFSET: usize = ((EE_USER_RAM_BASE as usize) >> PAGE_SHIFT) / 64;

/// Default maximum recorded comparisons per firmware entry point in `compare`.
/// Prevents tight polling loops (`WaitSema` / `PollSema` / `GetThreadId`) from
/// paying clone/diff overhead thousands of times per run. Pass `0` for unlimited.
pub const DEFAULT_MAX_CALLS_PER_ENTRY: usize = 128;
/// Physical start of the EE's 2 MB IOP RAM window (`ps2tek`, "Memory Map").
const IOP_RAM_PHYS_BASE: u32 = 0x1C00_0000;
/// Physical end (exclusive) of the EE's 2 MB IOP RAM window.
const IOP_RAM_PHYS_END: u32 = IOP_RAM_PHYS_BASE + IOP_RAM_LEN as u32;
/// Physical start of the shared 4 MB BIOS ROM.
const ROM_PHYS_BASE: u32 = 0x1FC0_0000;
/// Physical end (exclusive) of the shared 4 MB BIOS ROM.
const ROM_PHYS_END: u32 = ROM_PHYS_BASE + ROM_LEN as u32;
/// Virtual base of the 16 KB EE scratchpad.
const SCRATCHPAD_BASE: u32 = 0x7000_0000;
/// Virtual end (exclusive) of the 16 KB EE scratchpad.
const SCRATCHPAD_END: u32 = 0x7000_4000;
/// Normal EE common exception vector (`SYSCALL`).
const EE_COMMON_VECTOR: u32 = 0x8000_0180;
/// Normal EE interrupt vector.
const EE_IRQ_VECTOR: u32 = 0x8000_0200;

/// Default maximum EE cycles allowed for `--firmware PATH` to boot from
/// `BFC0_0000h`, install its normal EE exception vector at `0000_0180h`, clear
/// `COP0.Status.BEV`, and complete SIF boot synchronization.
const DEFAULT_BOOT_BUDGET_CYCLES: u64 = 300_000_000;
/// EE cycles executed per poll chunk during firmware boot.
const BOOT_POLL_CHUNK_CYCLES: u64 = 4_096;
/// SIF `MSFLG` bit indicating EE SIFCMD initialization (`ps2tek`, "SIF Registers").
const SIF_MSFLG_EE_READY: u32 = 0x0002_0000;
/// SIF `SMFLG` bit indicating IOP `EESYNC` completion (`ps2tek`, "BIOS IOP EESYNC").
const SIF_SMFLG_IOP_READY: u32 = 0x0004_0000;

/// Disjoint 32-bit `firmware_byte` address space prefixes (`docs/hw/bios.md`).
const FW_SPACE_ROM_BASE: u32 = 0x0000_0000;
const FW_SPACE_EE_KERNEL_BASE: u32 = 0x1000_0000;
const FW_SPACE_IOP_KERNEL_BASE: u32 = 0x2000_0000;

/// Maximum I/O port writes retained per watched call (bounds memory in loops).
const MAX_RECORDED_WRITES: usize = 64;

/// EE GPR names for `$at`..`$ra` (indices 1..=31).
const EE_GPR_NAMES: [&str; 31] = [
    "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "s0",
    "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp", "fp", "ra",
];

/// COP0 `Status` bits compared across calls (documented architectural bits;
/// excludes transient cache-hit `CH` bit 18).
const STATUS_COMPARED_MASK: u32 = status::IE
    | status::EXL
    | status::ERL
    | status::KSU_MASK
    | status::IM_EE_MASK
    | status::BEM
    | status::EIE
    | status::EDI
    | status::BEV
    | status::DEV
    | status::CU0
    | status::CU1
    | status::CU2
    | status::CU3;

/// Normalizes a MIPS EE virtual address into its physical address for ROM and
/// main RAM segments (`kuseg`, `kseg0`, `kseg1`, uncached `2000_0000h`, UCA
/// `3000_0000h`). Returns `None` for scratchpad or unmapped segments.
#[must_use]
fn ee_virt_to_phys(addr: u32) -> Option<u32> {
    if (SCRATCHPAD_BASE..SCRATCHPAD_END).contains(&addr) {
        return None;
    }
    if (0x8000_0000..0xC000_0000).contains(&addr) {
        return Some(addr & 0x1FFF_FFFF);
    }
    if (0x2000_0000..0x2200_0000).contains(&addr) {
        return Some(addr - 0x2000_0000);
    }
    if (0x3000_0000..0x3200_0000).contains(&addr) {
        return Some(addr - 0x3000_0000);
    }
    Some(addr)
}

/// Normalizes an EE stack pointer into EE user RAM (`0x0010_0000..=0x01FF_FFFF`)
/// when it points into main RAM (including KSEG0/KSEG1/uncached/UCA aliases).
/// Returns `None` when `$sp` is inside EE kernel RAM (`< 0x0010_0000`) or
/// scratchpad (`0x7000_0000..0x7000_4000`), so callers keep `last_user_sp`.
#[must_use]
fn normalize_user_sp(sp: u32) -> Option<u32> {
    let phys = ee_virt_to_phys(sp)?;
    (EE_USER_RAM_BASE..=EE_RAM_END).contains(&phys).then_some(phys)
}

/// Returns true if `phys` lies in EE I/O registers (`1000_0000h..1001_0000h`)
/// or GS privileged registers (`1200_0000h..1200_2000h`).
#[must_use]
const fn is_ee_io_port(phys: u32) -> bool {
    matches!(phys, 0x1000_0000..0x1001_0000 | 0x1200_0000..0x1200_2000)
}

/// Merges a physical byte range `[start, end)` into a sorted, non-overlapping
/// list of game-written kernel patch ranges.
fn record_patch_range(ranges: &mut Vec<(u32, u32)>, start: u32, end: u32) {
    if start >= end {
        return;
    }
    ranges.push((start, end));
    ranges.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges.drain(..) {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
            continue;
        }
        merged.push((s, e));
    }
    *ranges = merged;
}

/// 4 KiB dirty-page bitmap covering EE user main RAM (`0x0010_0000..0x0200_0000`,
/// 7,936 pages = `124 x u64` = 992 bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
struct DirtyRamPages {
    words: [u64; USER_RAM_BITMAP_WORDS],
}

impl Default for DirtyRamPages {
    fn default() -> Self {
        Self { words: [0; USER_RAM_BITMAP_WORDS] }
    }
}

impl DirtyRamPages {
    fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    fn mark_range(&mut self, phys: u32, len: u32) {
        if len == 0 {
            return;
        }
        let end = phys.saturating_add(len).min(EE_RAM_END);
        let start = phys.max(EE_USER_RAM_BASE);
        if start >= end {
            return;
        }
        let first_page = ((start - EE_USER_RAM_BASE) as usize) >> PAGE_SHIFT;
        let last_page = ((end - 1 - EE_USER_RAM_BASE) as usize) >> PAGE_SHIFT;
        for page in first_page..=last_page {
            self.words[page >> 6] |= 1u64 << (page & 63);
        }
    }

    fn absorb_dma_dirty(&mut self, dma_pages: &[u64; 128]) {
        for (dst, &src) in self.words.iter_mut().zip(&dma_pages[DMA_DIRTY_USER_WORD_OFFSET..]) {
            *dst |= src;
        }
    }

    fn union_with(&self, other: &Self) -> Self {
        let mut out = Self::default();
        for i in 0..USER_RAM_BITMAP_WORDS {
            out.words[i] = self.words[i] | other.words[i];
        }
        out
    }

    fn contains_phys_page(&self, phys: u32) -> bool {
        if !(EE_USER_RAM_BASE..EE_RAM_END).contains(&phys) {
            return false;
        }
        let page = ((phys - EE_USER_RAM_BASE) as usize) >> PAGE_SHIFT;
        (self.words[page >> 6] & (1u64 << (page & 63))) != 0
    }

    fn for_each_dirty_page(&self, mut f: impl FnMut(usize)) {
        for (word_idx, &bits) in self.words.iter().enumerate() {
            let mut rem = bits;
            while rem != 0 {
                let bit = rem.trailing_zeros() as usize;
                f(word_idx * 64 + bit);
                rem &= rem - 1;
            }
        }
    }
}

/// Per-step observer capturing EE/IOP firmware data reads, EE I/O port writes,
/// EE user-RAM dirty pages, and game-written EE kernel patch ranges.
struct StepCapture<'a> {
    from_firmware: bool,
    recording_reads: bool,
    recording_writes: bool,
    tracking_dirty_ram: bool,
    ee_reads: &'a mut Vec<u32>,
    iop_reads: &'a mut Vec<u32>,
    writes: &'a mut Vec<Write>,
    total_writes: &'a mut usize,
    dirty_ram: &'a mut DirtyRamPages,
    game_patch_ranges: &'a mut Vec<(u32, u32)>,
}

impl StepCapture<'_> {
    fn is_game_patch(&self, phys: u32) -> bool {
        self.game_patch_ranges.iter().any(|&(s, e)| phys >= s && phys < e)
    }
}

impl StepObserver for StepCapture<'_> {
    fn on_data_read(&mut self, phys: u32, bytes: u8) {
        if !self.recording_reads {
            return;
        }
        for i in 0..u32::from(bytes) {
            let p = phys.wrapping_add(i);
            if (ROM_PHYS_BASE..ROM_PHYS_END).contains(&p) {
                self.ee_reads.push(FW_SPACE_ROM_BASE + (p - ROM_PHYS_BASE));
            } else if p < EE_USER_RAM_BASE && !self.is_game_patch(p) {
                self.ee_reads.push(FW_SPACE_EE_KERNEL_BASE + p);
            } else if (IOP_RAM_PHYS_BASE..IOP_RAM_PHYS_END).contains(&p) {
                self.ee_reads.push(FW_SPACE_IOP_KERNEL_BASE + (p - IOP_RAM_PHYS_BASE));
            }
        }
    }

    fn on_data_write(&mut self, phys: u32, value: u128, bytes: u8) {
        // Track addresses in EE kernel RAM written by user/game code so
        // `in_firmware` and `use_ours` treat game patches (`80076000h`,
        // `00082000h`, etc.) as game memory rather than firmware.
        if !self.from_firmware && phys < EE_USER_RAM_BASE {
            let end = phys.saturating_add(u32::from(bytes)).min(EE_USER_RAM_BASE);
            record_patch_range(self.game_patch_ranges, phys, end);
        }

        if self.tracking_dirty_ram && (EE_USER_RAM_BASE..EE_RAM_END).contains(&phys) {
            self.dirty_ram.mark_range(phys, u32::from(bytes));
        }

        if !self.recording_writes || !is_ee_io_port(phys) {
            return;
        }

        // Split 64-bit and 128-bit I/O writes into consecutive little-endian
        // 32-bit `Write` entries so `Write::value: u32` never truncates them
        // (`docs/hw/bios.md`).
        let chunks = match bytes {
            16 => 4,
            8 => 2,
            _ => 1,
        };
        if chunks == 1 {
            *self.total_writes += 1;
            if self.writes.len() < MAX_RECORDED_WRITES {
                self.writes.push(Write { address: phys, value: value as u32, bytes });
            }
        } else {
            for idx in 0..chunks {
                *self.total_writes += 1;
                if self.writes.len() < MAX_RECORDED_WRITES {
                    let word = (value >> (32 * idx)) as u32;
                    self.writes.push(Write {
                        address: phys.wrapping_add(idx * 4),
                        value: word,
                        bytes: 4,
                    });
                }
            }
        }
    }
}

impl MachineObserver for StepCapture<'_> {
    fn on_iop_data_read(&mut self, phys_addr: u32, bytes: u8) {
        if !self.recording_reads {
            return;
        }
        for i in 0..u32::from(bytes) {
            let p = phys_addr.wrapping_add(i);
            if (ROM_PHYS_BASE..ROM_PHYS_END).contains(&p) {
                self.iop_reads.push(FW_SPACE_ROM_BASE + (p - ROM_PHYS_BASE));
            } else if p < (IOP_RAM_LEN as u32) {
                self.iop_reads.push(FW_SPACE_IOP_KERNEL_BASE + p);
            }
        }
    }
}

/// PlayStation 2 machine wrapper implementing [`forge_firmware::Watched`].
#[derive(Clone)]
pub struct Ps2Watched {
    /// Underlying console (holds ROM behind `Arc<[u8]>` so cloning never copies 4 MB).
    pub machine: Machine,
    /// Built-in `ps2-bios` build swapped in by [`Watched::use_ours`].
    ours: Arc<BiosBuild>,
    /// Last user-RAM stack pointer (`0x0010_0000..=0x01FF_FFFF`) so kernel-stack
    /// and scratchpad execution never drop `lowest_sp` below `ram.base`.
    last_user_sp: u32,
    /// Physical `[start, end)` ranges in EE kernel RAM written by game code.
    game_patch_ranges: Vec<(u32, u32)>,
    /// Whether `note_reads` is currently active.
    recording_reads: bool,
    /// Recorded EE firmware data reads (disjoint 32-bit `firmware_byte` space).
    ee_reads: Vec<u32>,
    /// Recorded IOP firmware data reads (`take_other_reads`).
    iop_reads: Vec<u32>,
    /// Whether `note_writes` is currently active.
    recording_writes: bool,
    /// First ordered EE I/O port writes during the current call.
    writes: Vec<Write>,
    /// Total EE I/O port writes during the current call.
    total_writes: usize,
    /// Whether 4 KiB EE user-RAM dirty-page tracking is currently active.
    tracking_dirty_ram: bool,
    /// 4 KiB EE user-RAM pages dirtied by EE stores since `begin_dirty_ram_tracking`.
    dirty_ram: DirtyRamPages,
}

/// Validates that `elf_bytes` is a valid ELF32 MIPS executable whose entry
/// point and every `PT_LOAD` segment lie inside EE user main RAM
/// (`>= 0x0010_0000`) so overlaying it never overwrites the booted BIOS EE
/// kernel (`0000_0000h..000F_FFFFh`).
fn validate_user_elf(elf_bytes: &[u8]) -> Result<elf::ElfImage, String> {
    let image = elf::parse(elf_bytes).map_err(|e| format!("refused: {e}"))?;
    let entry_off = elf::virtual_ram_offset(image.header.entry, 4).ok_or_else(|| {
        format!("refused: ELF entry point 0x{:08x} is outside EE main RAM", image.header.entry)
    })?;
    if entry_off < EE_USER_RAM_BASE as usize {
        return Err(format!(
            "refused: ELF entry point 0x{:08x} overlaps EE kernel RAM (< 0x{EE_USER_RAM_BASE:08x})",
            image.header.entry
        ));
    }
    for (i, seg) in image.segments.iter().enumerate() {
        if seg.ram_offset < EE_USER_RAM_BASE as usize {
            return Err(format!(
                "refused: ELF segment {i} (vaddr 0x{:08x}) overlaps EE kernel RAM (< 0x{EE_USER_RAM_BASE:08x})",
                seg.vaddr
            ));
        }
    }
    Ok(image)
}

/// Boots `machine` from the shared reset vector (`BFC0_0000h`) until the ROM
/// clears `COP0.Status.BEV`, installs a non-zero EE common exception vector at
/// physical `0000_0180h`, and completes either SIF sync (`MSFLG & 20000h` and
/// `SMFLG & 40000h`) or OSDSYS ready (`GS PMODE != 0` and `SMFLG & 30000h == 30000h`).
///
/// Never includes any ROM bytes or firmware PCs in error messages.
fn boot_firmware_rom(machine: &mut Machine, max_cycles: u64) -> Result<(), String> {
    let limit = machine.now.saturating_add(max_cycles);
    while machine.now < limit {
        let target = machine.now.saturating_add(BOOT_POLL_CHUNK_CYCLES).min(limit);
        machine.run_ee_until(target);
        let bev_clear = (machine.ee.cop0.status & status::BEV) == 0;
        let vec_word = u32::from_le_bytes([
            machine.bus.ram[0x0180],
            machine.bus.ram[0x0181],
            machine.bus.ram[0x0182],
            machine.bus.ram[0x0183],
        ]);
        let pmode = machine.gs.privileged_reg(ps2_gs::Privileged::Pmode);
        let sif_synced = ((machine.sif.msflg & SIF_MSFLG_EE_READY) != 0
            && (machine.sif.smflg & SIF_SMFLG_IOP_READY) != 0)
            || (pmode != 0 && (machine.sif.smflg & 0x0003_0000) == 0x0003_0000);
        if bev_clear && vec_word != 0 && sif_synced {
            return Ok(());
        }
    }
    let bev_clear = (machine.ee.cop0.status & status::BEV) == 0;
    let vec_word = u32::from_le_bytes([
        machine.bus.ram[0x0180],
        machine.bus.ram[0x0181],
        machine.bus.ram[0x0182],
        machine.bus.ram[0x0183],
    ]);
    if bev_clear && vec_word != 0 {
        return Ok(());
    }
    Err(format!(
        "firmware ROM did not install its EE exception vector at 00000180h and clear COP0.Status.BEV within {max_cycles} EE cycles"
    ))
}

/// Invalidates EE instruction and data cache lines whose physical 4 KB page
/// base satisfies `predicate` (so direct RAM/ROM overlays never execute or
/// read stale cached bytes from the replaced image).
fn invalidate_ee_caches(machine: &mut Machine, predicate: impl Fn(u32) -> bool) {
    for line in &mut machine.ee.caches.icache_tags {
        for tag in line {
            if tag.valid && predicate(tag.pfn << 12) {
                tag.valid = false;
            }
        }
    }
    for line in &mut machine.ee.caches.dcache_tags {
        for tag in line {
            if tag.valid && predicate(tag.pfn << 12) {
                tag.valid = false;
                tag.dirty = false;
            }
        }
    }
}

/// Overlays a validated user ELF into EE user RAM (`>= 0010_0000h`) without
/// resetting EE kernel RAM (`0000_0000h..000F_FFFFh`) or IOP RAM, then points
/// the EE at `e_entry` with `$sp = initial_sp` and `EXL`/`ERL` cleared.
fn overlay_user_elf(
    machine: &mut Machine,
    elf_bytes: &[u8],
    initial_sp: u32,
) -> Result<LoadedElf, String> {
    let _ = validate_user_elf(elf_bytes)?;
    let loaded =
        elf::load_into_memory(elf_bytes, &mut machine.bus.ram, &mut machine.bus.scratchpad)
            .map_err(|e| format!("refused: {e}"))?;
    invalidate_ee_caches(machine, |phys| (EE_USER_RAM_BASE..EE_RAM_END).contains(&phys));
    machine.invalidate_jit();
    machine.ee.pc = loaded.entry;
    machine.ee.next_pc = loaded.entry.wrapping_add(4);
    machine.ee.in_delay_slot = false;
    machine.ee.gpr[29].set_lo_u64(u64::from(initial_sp));
    machine.ee.cop0.status &= !(status::EXL | status::ERL);
    machine.refresh_deadline();
    Ok(loaded)
}

/// Launches a user ELF inside a booted firmware ROM by:
/// 1. Invoking `SYSCALL 06h` (`LoadExecPS2(path, 0, NULL)`) when `boot_path`
///    is given (or with an empty path for teardown) so the firmware cleanly
///    tears down OSDSYS threads, INTC/DMAC handlers, and SIF0 DMA before
///    handing off to the game (and natively loads region-matching discs).
/// 2. If `LoadExecPS2` did not already enter `target_entry`, loading the
///    validated user-RAM ELF (`>= 0010_0000h`) and invoking `SYSCALL 07h`
///    (`ExecPS2(entry, 0, 0, 0)`) from a trampoline at `01FE_0000h`.
/// 3. Restoring the exact pre-launch `Machine` snapshot and falling back to
///    `overlay_user_elf` for minimal synthetic mock ROMs without `ExecPS2`.
fn launch_user_elf_in_firmware(
    machine: &mut Machine,
    elf_bytes: &[u8],
    boot_path: Option<&str>,
    initial_sp: u32,
    log: Option<&mut BoundaryLog>,
) -> Result<u32, String> {
    use ps2_bios::mips::{Assembler, reg};

    const TRAMP_ADDR: u32 = 0x01FE_0000;
    const ARGV_ADDR: u32 = 0x01FE_0080;
    const PATH_ADDR: u32 = 0x01FE_0100;

    let image = validate_user_elf(elf_bytes)?;
    let target_entry = image.header.entry;
    let fallback_machine = machine.clone();

    // 1. Run `SYSCALL 06h` (`LoadExecPS2`) when the firmware has booted OSDSYS
    // (`GS PMODE != 0`) to tear down OSDSYS INTC/DMAC/SIF0 handlers cleanly
    // (or boot a region-matching disc natively).
    let osdsys_active = machine.gs.privileged_reg(ps2_gs::Privileged::Pmode) != 0;
    if osdsys_active {
        let path_str = boot_path.unwrap_or("");
        let mut path_bytes = path_str.as_bytes().to_vec();
        path_bytes.push(0);
        let p_off = PATH_ADDR as usize;
        if p_off + path_bytes.len() <= machine.bus.ram.len() {
            machine.bus.ram[p_off..p_off + path_bytes.len()].copy_from_slice(&path_bytes);
            let mut t = Assembler::new(TRAMP_ADDR);
            t.li32(reg::A0, PATH_ADDR);
            t.mov(reg::A1, reg::ZERO);
            t.mov(reg::A2, reg::ZERO);
            t.addiu(reg::V1, reg::ZERO, 0x06);
            t.syscall();
            t.nop();
            let tramp_code = t.finish();
            let t_off = TRAMP_ADDR as usize;
            machine.bus.ram[t_off..t_off + tramp_code.len()].copy_from_slice(&tramp_code);

            invalidate_ee_caches(machine, |phys| (TRAMP_ADDR..TRAMP_ADDR + 0x2000).contains(&phys));
            machine.invalidate_jit();
            machine.ee.pc = TRAMP_ADDR;
            machine.ee.next_pc = TRAMP_ADDR.wrapping_add(4);
            machine.ee.in_delay_slot = false;
            machine.ee.cop0.status &= !(status::EXL | status::ERL | status::EIE);
            machine.refresh_deadline();

            let start_cyc = machine.now;
            let run = machine.run_until_pc(target_entry, 4, Some(15_000_000));
            if run.stop == ps2_core::StopReason::ReachedPc {
                machine.invalidate_jit();
                if let Some(log) = log {
                    log.boot_milestones.push(format!(
                        "launch=LoadExecPS2 ok cycles={} entry=0x{:08x}",
                        machine.now - start_cyc,
                        target_entry
                    ));
                }
                return Ok(target_entry);
            }
        }
    }

    // 2. Load the validated user ELF into EE user RAM and invoke `SYSCALL 07h` (`ExecPS2`),
    // passing `argc = 1, argv = [boot_path, NULL]` when booting a disc image so games
    // that inspect `argv[0]` (e.g. `cdrom0:\SLUS_...;1`) never dereference NULL.
    let loaded =
        elf::load_into_memory(elf_bytes, &mut machine.bus.ram, &mut machine.bus.scratchpad)
            .map_err(|e| format!("refused: {e}"))?;
    let mut argc_val = 0u32;
    let mut argv_val = 0u32;
    if let Some(path) = boot_path {
        let mut path_bytes = path.as_bytes().to_vec();
        path_bytes.push(0);
        let p_off = PATH_ADDR as usize;
        let a_off = ARGV_ADDR as usize;
        if p_off + path_bytes.len() <= machine.bus.ram.len() && a_off + 8 <= machine.bus.ram.len() {
            machine.bus.ram[p_off..p_off + path_bytes.len()].copy_from_slice(&path_bytes);
            machine.bus.ram[a_off..a_off + 4].copy_from_slice(&PATH_ADDR.to_le_bytes());
            machine.bus.ram[a_off + 4..a_off + 8].copy_from_slice(&0u32.to_le_bytes());
            argc_val = 1;
            argv_val = ARGV_ADDR;
        }
    }
    let mut t = Assembler::new(TRAMP_ADDR);
    t.li32(reg::A0, loaded.entry);
    t.mov(reg::A1, reg::ZERO);
    t.li32(reg::A2, argc_val);
    t.li32(reg::A3, argv_val);
    t.addiu(reg::V1, reg::ZERO, 0x07);
    t.syscall();
    t.nop();
    let tramp_code = t.finish();
    let off = TRAMP_ADDR as usize;
    machine.bus.ram[off..off + tramp_code.len()].copy_from_slice(&tramp_code);

    invalidate_ee_caches(machine, |phys| (EE_USER_RAM_BASE..EE_RAM_END).contains(&phys));
    machine.invalidate_jit();
    machine.ee.pc = TRAMP_ADDR;
    machine.ee.next_pc = TRAMP_ADDR.wrapping_add(4);
    machine.ee.in_delay_slot = false;
    machine.ee.gpr[29].set_lo_u64(u64::from(initial_sp));
    // Disable EE interrupts (`EIE = 0`) across the trampoline so no active
    // OSDSYS INTC/VBlank handler fires into overwritten user RAM before
    // `SYSCALL 07h` (`ExecPS2`) enters the game's entry point.
    machine.ee.cop0.status &= !(status::EXL | status::ERL | status::EIE);
    machine.refresh_deadline();

    let start_cyc = machine.now;
    let run = machine.run_until_pc(loaded.entry, 5, Some(5_000_000));
    if run.stop == ps2_core::StopReason::ReachedPc {
        machine.invalidate_jit();
        if let Some(log) = log {
            log.boot_milestones.push(format!(
                "launch=ExecPS2 ok cycles={} entry=0x{:08x}",
                machine.now - start_cyc,
                loaded.entry
            ));
        }
        return Ok(loaded.entry);
    }

    // 3. Fallback for minimal mock ROMs without `ExecPS2`: restore exact
    // pre-trampoline machine state so no partial handler side effects remain.
    *machine = fallback_machine;
    if let Some(log) = log {
        log.boot_milestones.push("launch=overlay_fallback".into());
    }
    let _ = overlay_user_elf(machine, elf_bytes, initial_sp)?;
    Ok(target_entry)
}

impl Ps2Watched {
    /// Validates `original_rom` structurally (4 MB + readable `ROMDIR` `"RESET"`,
    /// no hash table), boots it from `BFC0_0000h` in a fresh [`Machine`] (with
    /// optional read-only `disc` attached), and overlays `elf_bytes` into EE
    /// user RAM (`>= 0010_0000h`).
    ///
    /// # Errors
    /// Returns an error if `elf_bytes` is refused, `original_rom` fails
    /// structural validation, or the ROM does not install its EE exception
    /// vector and clear `BEV` within `boot_budget_cycles`.
    #[cfg(test)]
    pub fn boot_with_elf(
        settings: Settings,
        original_rom: Vec<u8>,
        elf_bytes: &[u8],
        disc: Option<forge_disc::Disc>,
        initial_sp: u32,
        boot_budget_cycles: u64,
    ) -> Result<Self, String> {
        let _ = validate_user_elf(elf_bytes)?;
        validate_rom_structure(&original_rom).map_err(|e| format!("invalid BIOS ROM: {e}"))?;
        let mut machine = Machine::with_settings(settings);
        machine.set_headless(true);
        if let Some(disc) = disc {
            machine.attach_disc(disc);
        }
        let shared_orig: Arc<[u8]> = Arc::from(original_rom);
        machine.install_bios_rom(shared_orig);
        boot_firmware_rom(&mut machine, boot_budget_cycles)?;
        launch_user_elf_in_firmware(&mut machine, elf_bytes, None, initial_sp, None)?;
        Ok(Self::from_booted_machine(machine))
    }

    /// Validates `original_rom` structurally, loads a pre-booted firmware
    /// savestate from `fw_state_bytes` (or cold-boots from `BFC0_0000h` when
    /// `None`), attaches any read-only disc and DualShock 2 pad, and launches
    /// `request.elf_bytes` into EE user RAM (`>= 0010_0000h`).
    fn prepare_for_compare(
        request: &CompareRequest<'_>,
        original_rom: Vec<u8>,
        disc: Option<forge_disc::Disc>,
        boot_path: Option<&str>,
        fw_state_bytes: Option<&[u8]>,
    ) -> Result<Self, String> {
        let _ = validate_user_elf(request.elf_bytes)?;
        validate_rom_structure(&original_rom).map_err(|e| format!("invalid BIOS ROM: {e}"))?;
        let mut machine = Machine::with_settings(request.settings);
        machine.set_headless(true);
        let shared_orig: Arc<[u8]> = Arc::from(original_rom);
        machine.install_bios_rom(shared_orig);
        if let Some(state_bytes) = fw_state_bytes {
            machine.load_all(state_bytes)?;
            machine.set_headless(true);
            if let Some(disc) = disc {
                machine.attach_disc(disc);
            }
            machine.sio2.pads[0] = Pad::dualshock2();
        } else {
            if let Some(disc) = disc {
                machine.attach_disc(disc);
            }
            machine.sio2.pads[0] = Pad::dualshock2();
            boot_firmware_rom(&mut machine, DEFAULT_BOOT_BUDGET_CYCLES)?;
            if let Some(path) = request.save_fw_state {
                let bytes = machine.save_state();
                std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))?;
            }
        }
        launch_user_elf_in_firmware(
            &mut machine,
            request.elf_bytes,
            boot_path,
            request.initial_sp,
            None,
        )?;
        Ok(Self::from_booted_machine(machine))
    }

    /// Wraps an already-booted [`Machine`] whose original BIOS ROM is installed.
    fn from_booted_machine(machine: Machine) -> Self {
        let initial_sp = normalize_user_sp(machine.ee.gpr[29].lo_u32()).unwrap_or(EE_RAM_END);
        Self {
            machine,
            ours: Arc::new(ps2_bios::build()),
            last_user_sp: initial_sp,
            game_patch_ranges: Vec::new(),
            recording_reads: false,
            ee_reads: Vec::new(),
            iop_reads: Vec::new(),
            recording_writes: false,
            writes: Vec::new(),
            total_writes: 0,
            tracking_dirty_ram: false,
            dirty_ram: DirtyRamPages::default(),
        }
    }

    /// Starts recording 4 KiB EE user-RAM pages written by CPU stores, DCache
    /// writebacks, and DMAC transfers.
    fn begin_dirty_ram_tracking(&mut self) {
        self.dirty_ram.clear();
        self.machine.bus.dma_dirty_pages.clear();
        self.tracking_dirty_ram = true;
    }

    /// Finishes dirty-page tracking and returns the union of CPU-written and
    /// DMAC/DCache-written 4 KiB EE user-RAM pages.
    fn finish_dirty_ram_tracking(&mut self) -> DirtyRamPages {
        self.tracking_dirty_ram = false;
        let mut dma_pages = [0u64; 128];
        if self.machine.bus.dma_dirty_pages.take_into(&mut dma_pages) {
            self.dirty_ram.absorb_dma_dirty(&dma_pages);
        }
        std::mem::take(&mut self.dirty_ram)
    }

    /// Copies only the EE user-RAM pages marked in `dirty` from `from` into
    /// `self` and invalidates overlapping EE cache lines.
    fn take_dirty_user_ram(&mut self, from: &Self, dirty: &DirtyRamPages) {
        dirty.for_each_dirty_page(|user_page| {
            let off = (EE_USER_RAM_BASE as usize) + user_page * PAGE_SIZE;
            self.machine.bus.ram[off..off + PAGE_SIZE]
                .copy_from_slice(&from.machine.bus.ram[off..off + PAGE_SIZE]);
        });
        invalidate_ee_caches(&mut self.machine, |phys| dirty.contains_phys_page(phys));
    }

    fn is_game_patch(&self, phys: u32) -> bool {
        self.game_patch_ranges.iter().any(|&(s, e)| phys >= s && phys < e)
    }

    /// Packs a compact non-followed snapshot of EE hardware registers
    /// (`INTC`, `DMAC`, `GS` privileged, `SIF`) for boundary diffing.
    fn hw_snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        let push32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        let push64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());

        // INTC
        push32(&mut out, self.machine.bus.intc_stat);
        push32(&mut out, self.machine.bus.intc_mask);
        // DMAC global + SIF0 channel 5
        push32(&mut out, self.machine.bus.dmac.ctrl);
        push32(&mut out, self.machine.bus.dmac.stat);
        push32(&mut out, self.machine.bus.channels[5].chcr);
        push32(&mut out, self.machine.bus.channels[5].qwc);
        // GS privileged registers
        for reg in self.machine.gs.privileged {
            push64(&mut out, reg);
        }
        // SIF mailboxes/flags
        push32(&mut out, self.machine.sif.mscom);
        push32(&mut out, self.machine.sif.smcom);
        push32(&mut out, self.machine.sif.msflg);
        push32(&mut out, self.machine.sif.smflg);
        out
    }
}

impl Watched for Ps2Watched {
    fn begin_frame(&mut self, _input: u32) -> u64 {
        self.machine.now.saturating_add(self.machine.frame_clock().cycles_per_frame())
    }

    fn end_frame(&mut self) {
        let now = self.machine.now;
        self.machine.catch_up_all(now);
    }

    fn step(&mut self) -> bool {
        let from_firmware = self.in_firmware(self.machine.ee.pc);
        let mut capture = StepCapture {
            from_firmware,
            recording_reads: self.recording_reads,
            recording_writes: self.recording_writes,
            tracking_dirty_ram: self.tracking_dirty_ram,
            ee_reads: &mut self.ee_reads,
            iop_reads: &mut self.iop_reads,
            writes: &mut self.writes,
            total_writes: &mut self.total_writes,
            dirty_ram: &mut self.dirty_ram,
            game_patch_ranges: &mut self.game_patch_ranges,
        };
        let (_cycles, irq_taken) = self.machine.step_ee_observed(&mut capture);
        if let Some(user_sp) = normalize_user_sp(self.machine.ee.gpr[29].lo_u32()) {
            self.last_user_sp = user_sp;
        }
        irq_taken
    }

    fn cycles(&self) -> u64 {
        self.machine.now
    }

    fn frame_cycles(&self) -> u64 {
        self.machine.frame_clock().cycles_per_frame()
    }

    fn pc(&self) -> u32 {
        self.machine.ee.pc
    }

    fn sp(&self) -> u32 {
        normalize_user_sp(self.machine.ee.gpr[29].lo_u32()).unwrap_or(self.last_user_sp)
    }

    fn in_firmware(&self, address: u32) -> bool {
        let Some(phys) = ee_virt_to_phys(address) else {
            return false;
        };
        if (ROM_PHYS_BASE..ROM_PHYS_END).contains(&phys) {
            return true;
        }
        phys < EE_USER_RAM_BASE && !self.is_game_patch(phys)
    }

    fn entered(&self, from: u32) -> Option<Call> {
        if self.in_firmware(from) {
            return None;
        }
        let pc = self.machine.ee.pc;
        if pc == EE_COMMON_VECTOR && self.in_firmware(pc) {
            let exc_code = (self.machine.ee.cop0.cause_value() >> 2) & 0x1F;
            if exc_code == 8 {
                let v1 = self.machine.ee.gpr[3].lo_u32() as u16;
                return Some(Call { entry: 0x8000_0000 | u32::from(v1), from, back: self.sp() });
            }
        } else if pc == EE_IRQ_VECTOR && self.in_firmware(pc) {
            return Some(Call { entry: EE_IRQ_VECTOR, from, back: self.sp() });
        }
        None
    }

    fn returned(&self, _call: &Call) -> bool {
        let exc_bits = status::EXL | status::ERL;
        !self.in_firmware(self.pc()) && (self.machine.ee.cop0.status & exc_bits) == 0
    }

    fn registers(&self) -> Vec<Register> {
        let ee = &self.machine.ee;
        let mut regs = Vec::with_capacity(72);
        for (idx, &name) in EE_GPR_NAMES.iter().enumerate() {
            regs.push(Register {
                name,
                value: ee.gpr[idx + 1].lo_u64(),
                bytes: 8,
                compared: u64::MAX,
            });
        }
        regs.push(Register { name: "hi", value: ee.hi, bytes: 8, compared: u64::MAX });
        regs.push(Register { name: "lo", value: ee.lo, bytes: 8, compared: u64::MAX });
        regs.push(Register { name: "hi1", value: ee.hi1, bytes: 8, compared: u64::MAX });
        regs.push(Register { name: "lo1", value: ee.lo1, bytes: 8, compared: u64::MAX });
        regs.push(Register {
            name: "sa",
            value: u64::from(ee.sa),
            bytes: 4,
            compared: 0xFFFF_FFFF,
        });
        regs.push(Register {
            name: "status",
            value: u64::from(ee.cop0.status),
            bytes: 4,
            compared: u64::from(STATUS_COMPARED_MASK),
        });
        regs.push(Register {
            name: "fcr31",
            value: u64::from(ee.cop1.fcr31),
            bytes: 4,
            compared: 0xFFFF_FFFF,
        });
        regs
    }

    fn take_registers(&mut self, from: &Self) {
        self.machine.ee.gpr = from.machine.ee.gpr;
        self.machine.ee.hi = from.machine.ee.hi;
        self.machine.ee.lo = from.machine.ee.lo;
        self.machine.ee.hi1 = from.machine.ee.hi1;
        self.machine.ee.lo1 = from.machine.ee.lo1;
        self.machine.ee.sa = from.machine.ee.sa;
        self.machine.ee.cop0.status = from.machine.ee.cop0.status;
        self.machine.ee.cop1 = from.machine.ee.cop1.clone();
        self.last_user_sp = from.last_user_sp;
    }

    fn memories(&self) -> Vec<Memory<'_>> {
        // Expose EE user RAM (`0010_0000h..01FF_FFFFh`) and scratchpad only;
        // EE kernel RAM (`0000_0000h..000F_FFFFh`) and IOP kernel RAM are never
        // exposed or compared (`docs/hw/bios.md`).
        vec![
            Memory {
                name: "ram",
                base: EE_USER_RAM_BASE,
                bytes: Cow::Borrowed(&self.machine.bus.ram[EE_USER_RAM_BASE as usize..]),
                stack: true,
                followed: true,
            },
            Memory {
                name: "spr",
                base: SCRATCHPAD_BASE,
                bytes: Cow::Borrowed(&self.machine.bus.scratchpad),
                stack: false,
                followed: true,
            },
            Memory {
                name: "hw",
                base: 0,
                bytes: Cow::Owned(self.hw_snapshot()),
                stack: false,
                followed: false,
            },
        ]
    }

    fn take_memory(&mut self, name: &str, from: &Self) {
        match name {
            "ram" => {
                let start = EE_USER_RAM_BASE as usize;
                self.machine.bus.ram[start..].copy_from_slice(&from.machine.bus.ram[start..]);
                invalidate_ee_caches(&mut self.machine, |phys| {
                    (EE_USER_RAM_BASE..EE_RAM_END).contains(&phys)
                });
            }
            "spr" => {
                self.machine.bus.scratchpad.copy_from_slice(&from.machine.bus.scratchpad);
            }
            _ => {}
        }
    }

    fn note_reads(&mut self) {
        self.recording_reads = true;
        self.ee_reads.clear();
        self.iop_reads.clear();
    }

    fn take_reads(&mut self) -> Vec<u32> {
        self.recording_reads = false;
        std::mem::take(&mut self.ee_reads)
    }

    fn take_other_reads(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.iop_reads)
    }

    fn note_writes(&mut self) {
        self.recording_writes = true;
        self.writes.clear();
        self.total_writes = 0;
    }

    fn take_writes(&mut self) -> (Vec<Write>, usize) {
        self.recording_writes = false;
        let writes = std::mem::take(&mut self.writes);
        let total = self.total_writes;
        self.total_writes = 0;
        (writes, total)
    }

    fn firmware_byte(&self, address: u32) -> u8 {
        if address < ROM_LEN as u32 {
            self.machine.bus.rom.get(address as usize).copied().unwrap_or(0)
        } else if (FW_SPACE_EE_KERNEL_BASE..FW_SPACE_EE_KERNEL_BASE + EE_USER_RAM_BASE)
            .contains(&address)
        {
            let off = (address - FW_SPACE_EE_KERNEL_BASE) as usize;
            self.machine.bus.ram.get(off).copied().unwrap_or(0)
        } else if (FW_SPACE_IOP_KERNEL_BASE..FW_SPACE_IOP_KERNEL_BASE + IOP_RAM_LEN as u32)
            .contains(&address)
        {
            let off = (address - FW_SPACE_IOP_KERNEL_BASE) as usize;
            self.machine.iop.ram.get(off).copied().unwrap_or(0)
        } else {
            0
        }
    }

    fn use_ours(&mut self) {
        self.machine.install_bios_rom(Arc::clone(&self.ours.rom));
        ps2_bios::overlay_ee_kernel(&mut self.machine.bus.ram, &self.ours, &self.game_patch_ranges);
        let patches = self.game_patch_ranges.clone();
        invalidate_ee_caches(&mut self.machine, |phys| {
            let page_end = phys.saturating_add(4096);
            if (ROM_PHYS_BASE..ROM_PHYS_END).contains(&phys) {
                return true;
            }
            if phys < EE_USER_RAM_BASE {
                // Keep cached bytes for pages overlapping a game-written patch.
                let overlaps_patch = patches.iter().any(|&(s, e)| s < page_end && e > phys);
                return !overlaps_patch;
            }
            false
        });
    }
}

/// Outcome of running a single watched firmware call on one side.
struct WatchedCallRun {
    returned: bool,
    cycles: u64,
    interrupts: u32,
    lowest_sp: u32,
    writes: (Vec<Write>, usize),
}

/// Runs one watched call until `machine.returned(call)` or `cycles > budget`.
fn run_watched_call(
    machine: &mut Ps2Watched,
    call: &Call,
    budget: u64,
    record_writes: bool,
) -> WatchedCallRun {
    let start = machine.cycles();
    let (mut interrupts, mut lowest_sp) = (0u32, machine.sp());
    if record_writes {
        machine.note_writes();
    }
    loop {
        interrupts += u32::from(machine.step());
        lowest_sp = lowest_sp.min(machine.sp());
        let cycles = machine.cycles() - start;
        let returned = machine.returned(call);
        if returned || cycles > budget {
            let writes = if record_writes { machine.take_writes() } else { (Vec::new(), 0) };
            return WatchedCallRun { returned, cycles, interrupts, lowest_sp, writes };
        }
    }
}

/// Byte mask hiding values that could have come from the original firmware's
/// own ROM or kernel bytes (mirroring `forge-firmware`).
struct FirmwareMask {
    bulk: bool,
    values: BTreeSet<u8>,
}

impl FirmwareMask {
    fn hides(&self, value: u8) -> bool {
        self.bulk || self.values.contains(&value)
    }

    fn show(&self, register: &Register) -> String {
        let bytes = (0..register.bytes).map(|i| (register.value >> (8 * i)) as u8);
        if bytes.into_iter().any(|b| self.hides(b)) {
            "rom".into()
        } else {
            fmt_hex(register.value, usize::from(register.bytes) * 2)
        }
    }
}

fn fmt_hex(value: u64, digits: usize) -> String {
    format!("{value:0digits$X}")
}

type ByteDiff = (usize, Option<(u8, u8)>, (bool, bool));

fn diff_slice_bytes(
    before: &[u8],
    real: &[u8],
    ours: &[u8],
    mask: &FirmwareMask,
    skip: &dyn Fn(usize) -> bool,
) -> Vec<ByteDiff> {
    let mut out = Vec::new();
    for at in 0..real.len().min(ours.len()).min(before.len()) {
        if skip(at) || real[at] == ours[at] {
            continue;
        }
        let wrote = (real[at] != before[at], ours[at] != before[at]);
        if mask.hides(real[at]) {
            if wrote.0 != wrote.1 {
                out.push((at, None, wrote));
            }
        } else {
            out.push((at, Some((real[at], ours[at])), wrote));
        }
    }
    out
}

/// Computes the exact EE user-RAM (`0x0010_0000..0x0200_0000`) byte differences
/// by visiting only the 4 KiB pages in `real_dirty ∪ our_dirty` instead of
/// scanning all 31 MB on every call.
///
/// For any page `p` in `real_dirty`, `before_real_pages` supplies the pre-call
/// 4 KiB page bytes. For any page `p` in `our_dirty \ real_dirty`, `real_ram`
/// still holds the untouched pre-call bytes.
fn diff_dirty_user_ram(
    before_real_pages: &[(usize, [u8; PAGE_SIZE])],
    real_ram: &[u8],
    ours_ram: &[u8],
    union_dirty: &DirtyRamPages,
    mask: &FirmwareMask,
    low_sp: u32,
    call_back: u32,
) -> Vec<ByteDiff> {
    let mut out = Vec::new();
    union_dirty.for_each_dirty_page(|user_page| {
        let base_at = user_page * PAGE_SIZE;
        let off = (EE_USER_RAM_BASE as usize) + base_at;
        let r_page = &real_ram[off..off + PAGE_SIZE];
        let o_page = &ours_ram[off..off + PAGE_SIZE];
        let b_page: &[u8] =
            if let Ok(idx) = before_real_pages.binary_search_by_key(&user_page, |(p, _)| *p) {
                &before_real_pages[idx].1
            } else {
                // `real` did not modify this page, so `real_ram` equals pre-call RAM.
                r_page
            };
        for i in 0..PAGE_SIZE {
            if r_page[i] == o_page[i] {
                continue;
            }
            let at = base_at + i;
            let address = u64::from(EE_USER_RAM_BASE) + at as u64;
            if address >= u64::from(low_sp) && address < u64::from(call_back) {
                continue;
            }
            let wrote = (r_page[i] != b_page[i], o_page[i] != b_page[i]);
            if mask.hides(r_page[i]) {
                if wrote.0 != wrote.1 {
                    out.push((at, None, wrote));
                }
            } else {
                out.push((at, Some((r_page[i], o_page[i])), wrote));
            }
        }
    });
    out
}

fn format_ranges(base: u32, digits: usize, offsets: impl Iterator<Item = usize>) -> String {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for at in offsets {
        match spans.last_mut() {
            Some((_, end)) if *end + 1 == at => *end = at,
            _ => spans.push((at, at)),
        }
    }
    let address = |at: usize| fmt_hex(u64::from(base) + at as u64, digits);
    let text: Vec<String> = spans
        .iter()
        .take(8)
        .map(|&(a, b)| if a == b { address(a) } else { format!("{}-{}", address(a), address(b)) })
        .collect();
    let more =
        if spans.len() > 8 { format!(" and {} more", spans.len() - 8) } else { String::new() };
    format!("{}{more}", text.join(","))
}

fn format_memory_diff(
    name: &'static str,
    base: u32,
    followed: bool,
    found: &[ByteDiff],
    digits: usize,
) -> Option<(&'static str, String)> {
    if found.is_empty() {
        return None;
    }
    let address = |at: usize| fmt_hex(u64::from(base) + at as u64, digits);
    let listed = followed || (found.len() <= 8 && found.iter().all(|(_, v, _)| v.is_some()));
    let text = if listed {
        let shown: Vec<String> = found
            .iter()
            .take(12)
            .map(|(at, values, wrote)| match values {
                Some((x, y)) => format!("{} {x:02X}/{y:02X}", address(*at)),
                None => {
                    let who = if wrote.0 { "the original" } else { "ours" };
                    format!("{} written by {who}", address(*at))
                }
            })
            .collect();
        let more =
            if found.len() > 12 { format!(" (+{})", found.len() - 12) } else { String::new() };
        format!("{}{more}", shown.join(" "))
    } else {
        let only = |first: bool| {
            found.iter().filter(|(_, _, w)| if first { w.0 && !w.1 } else { w.1 && !w.0 }).count()
        };
        format!(
            "{} bytes at {} ({} written only by the original, {} only by ours)",
            found.len(),
            format_ranges(base, digits, found.iter().map(|(at, _, _)| *at)),
            only(true),
            only(false)
        )
    };
    Some((name, text))
}

fn format_writes_diff(
    real: &WatchedCallRun,
    ours: &WatchedCallRun,
    mask: &FirmwareMask,
    digits: usize,
    most: usize,
) -> Option<String> {
    let (a, b) = (&real.writes, &ours.writes);
    if a == b {
        return None;
    }
    let first = a.0.iter().zip(&b.0).position(|(x, y)| x != y).unwrap_or(a.0.len().min(b.0.len()));
    let show = |list: &[Write], hide: bool| -> String {
        let shown: Vec<String> = list
            .iter()
            .skip(first)
            .take(most)
            .map(|w| {
                let value = (0..w.bytes).map(|i| (w.value >> (8 * i)) as u8);
                let value = if hide && value.into_iter().any(|v| mask.hides(v)) {
                    "rom".to_string()
                } else {
                    fmt_hex(w.value.into(), usize::from(w.bytes) * 2)
                };
                format!("{}={value}", fmt_hex(w.address.into(), digits))
            })
            .collect();
        if shown.is_empty() { "nothing".into() } else { shown.join(" ") }
    };
    Some(format!(
        "{} and ours {} writes; from write {first}: {}, ours {}",
        a.1,
        b.1,
        show(&a.0, true),
        show(&b.0, false)
    ))
}

/// Fast follow-up check mirroring `forge_firmware`'s `follow`, using dirty-page
/// copies and dirty-page counting for EE user RAM instead of scanning 31 MB.
fn follow_fast(
    real: &Ps2Watched,
    ours: &Ps2Watched,
    call_dirty: &DirtyRamPages,
    memories: bool,
    cycles: u64,
    dead: (u32, u32),
) -> Vec<(&'static str, usize)> {
    let (mut a, mut b) = (real.clone(), real.clone());
    b.take_registers(ours);
    if memories {
        b.take_dirty_user_ram(ours, call_dirty);
        b.take_memory("spr", ours);
    }
    let end = a.cycles() + cycles;
    a.begin_dirty_ram_tracking();
    b.begin_dirty_ram_tracking();
    for side in [&mut a, &mut b] {
        while side.cycles() < end {
            side.step();
        }
        side.end_frame();
    }
    let a_dirty = a.finish_dirty_ram_tracking();
    let b_dirty = b.finish_dirty_ram_tracking();
    let mut check_pages = a_dirty.union_with(&b_dirty);
    if memories {
        check_pages = check_pages.union_with(call_dirty);
    }

    let mut ram_diff = 0usize;
    check_pages.for_each_dirty_page(|user_page| {
        let base_at = user_page * PAGE_SIZE;
        let off = (EE_USER_RAM_BASE as usize) + base_at;
        let sa = &a.machine.bus.ram[off..off + PAGE_SIZE];
        let sb = &b.machine.bus.ram[off..off + PAGE_SIZE];
        for i in 0..PAGE_SIZE {
            if sa[i] != sb[i] {
                let addr = u64::from(EE_USER_RAM_BASE) + (base_at + i) as u64;
                if !(addr >= u64::from(dead.0) && addr < u64::from(dead.1)) {
                    ram_diff += 1;
                }
            }
        }
    });

    let spr_diff = a
        .machine
        .bus
        .scratchpad
        .iter()
        .zip(b.machine.bus.scratchpad.iter())
        .filter(|(p, q)| p != q)
        .count();
    let hw_a = a.hw_snapshot();
    let hw_b = b.hw_snapshot();
    let hw_diff = hw_a.iter().zip(hw_b.iter()).filter(|(p, q)| p != q).count();

    vec![("ram", ram_diff), ("spr", spr_diff), ("hw", hw_diff)]
}

/// Fast PS2 boundary comparison driver producing the exact same
/// [`forge_firmware::Report`] format as `forge_firmware::compare`, while:
/// 1. Tracking EE user-RAM writes via 4 KiB dirty-page bitmaps (CPU stores,
///    DCache writebacks, and DMAC transfers) so diffs scan only touched pages
///    instead of 31 MB on every syscall.
/// 2. Cloning `Ps2Watched` once per compared call instead of twice (saving only
///    pre-call 4 KiB pages for pages dirtied by the original).
/// 3. Optionally capping recorded comparisons per entry point via
///    `max_calls_per_entry` so tight polling loops do not dominate runtime.
pub fn compare_ps2(
    machine: &mut Ps2Watched,
    input: &dyn Fn(usize) -> u32,
    options: &CompareOptions,
    max_calls_per_entry: Option<usize>,
) -> Report {
    let mut report = Report { digits: options.digits, ..Report::default() };
    let frame_cycles = machine.frame_cycles();
    let budget = options.budget * frame_cycles;
    let mut detail = options.detail;
    let mut frame = 1;
    let mut until = machine.begin_frame(input(frame));

    'run: loop {
        while machine.cycles() >= until {
            machine.end_frame();
            frame += 1;
            if frame > options.frames {
                break 'run;
            }
            until = machine.begin_frame(input(frame));
        }
        let from = machine.pc();
        machine.step();
        let Some(call) = machine.entered(from) else { continue };
        report.first_call.get_or_insert(frame);

        if let Some(cap) = max_calls_per_entry
            && report.entries.get(&call.entry).is_some_and(|e| e.calls >= cap)
        {
            let _ = run_watched_call(machine, &call, budget, false);
            continue;
        }

        let digits = options.digits;
        let given: Vec<String> = machine
            .registers()
            .iter()
            .map(|r| format!("{}={}", r.name, fmt_hex(r.value, usize::from(r.bytes) * 2)))
            .collect();

        let before_spr = machine.machine.bus.scratchpad.clone();
        let before_hw = machine.hw_snapshot();
        let before_watch: Option<[Option<u8>; 8]> = options.watch.as_ref().map(|(name, at)| {
            let mut out = [None; 8];
            let memories = machine.memories();
            if let Some(mem) = memories.iter().find(|x| x.name == name) {
                for (i, slot) in out.iter_mut().enumerate() {
                    let offset = at.wrapping_add(i as u32).wrapping_sub(mem.base) as usize;
                    *slot = mem.bytes.get(offset).copied();
                }
            }
            out
        });

        let mut other = machine.clone();

        machine.note_reads();
        machine.begin_dirty_ram_tracking();
        let real_ran = run_watched_call(machine, &call, budget, true);
        let real_dirty = machine.finish_dirty_ram_tracking();
        let read: BTreeSet<u32> = machine.take_reads().into_iter().collect();
        let elsewhere: BTreeSet<u32> = machine.take_other_reads().into_iter().collect();

        // Snapshot pre-call 4 KiB pages ONLY for pages modified by `real`
        // (from `other`, whose RAM is still identical to pre-call state).
        let mut before_real_pages: Vec<(usize, [u8; PAGE_SIZE])> = Vec::new();
        real_dirty.for_each_dirty_page(|user_page| {
            let off = (EE_USER_RAM_BASE as usize) + user_page * PAGE_SIZE;
            let mut page = [0u8; PAGE_SIZE];
            page.copy_from_slice(&other.machine.bus.ram[off..off + PAGE_SIZE]);
            before_real_pages.push((user_page, page));
        });

        other.use_ours();
        other.begin_dirty_ram_tracking();
        let our_ran = run_watched_call(&mut other, &call, budget, true);
        let our_dirty = other.finish_dirty_ram_tracking();
        let union_dirty = real_dirty.union_with(&our_dirty);

        let mask = FirmwareMask {
            bulk: read.len() >= options.bulk,
            values: read.iter().chain(&elsewhere).map(|&at| machine.firmware_byte(at)).collect(),
        };

        let mut found: Vec<(&'static str, String)> = Vec::new();
        if !real_ran.returned && !our_ran.returned {
            found.push(("long", format!("neither returned within {} cycles", real_ran.cycles)));
        } else {
            if real_ran.returned != our_ran.returned {
                let who = if real_ran.returned { "ours" } else { "the original" };
                found.push((
                    "return",
                    format!("{who} did not return within {} cycles", real_ran.cycles),
                ));
            } else if machine.pc() != other.pc() || machine.sp() != other.sp() {
                let at = |m: &Ps2Watched| {
                    format!(
                        "{} SP {}",
                        fmt_hex(m.pc().into(), digits),
                        fmt_hex(m.sp().into(), digits)
                    )
                };
                found.push(("place", format!("back at {}, ours {}", at(machine), at(&other))));
            }
            if let Some(text) =
                format_writes_diff(&real_ran, &our_ran, &mask, digits, options.writes)
            {
                found.push(("ports", text));
            }
            if real_ran.interrupts != our_ran.interrupts {
                found.push((
                    "interrupt",
                    format!(
                        "interrupts during it: {} and ours {}",
                        real_ran.interrupts, our_ran.interrupts
                    ),
                ));
            }
            let regs: Vec<String> = machine
                .registers()
                .iter()
                .zip(other.registers())
                .filter(|(r, o)| r.value & r.compared != o.value & o.compared)
                .map(|(r, o)| {
                    if r.compared == u64::MAX >> (64 - 8 * u32::from(r.bytes)) {
                        format!(
                            "{} {} ours {}",
                            r.name,
                            mask.show(r),
                            fmt_hex(o.value, usize::from(o.bytes) * 2)
                        )
                    } else {
                        let width = usize::from(r.bytes) * 8;
                        format!(
                            "{} {:0width$b} ours {:0width$b}",
                            r.name,
                            r.value & r.compared,
                            o.value & o.compared
                        )
                    }
                })
                .collect();
            if !regs.is_empty() {
                found.push(("regs", regs.join(", ")));
            }

            let low = real_ran.lowest_sp.min(our_ran.lowest_sp);
            let ram_diffs = diff_dirty_user_ram(
                &before_real_pages,
                &machine.machine.bus.ram,
                &other.machine.bus.ram,
                &union_dirty,
                &mask,
                low,
                call.back,
            );
            if let Some(entry_diff) =
                format_memory_diff("ram", EE_USER_RAM_BASE, true, &ram_diffs, digits)
            {
                found.push(entry_diff);
            }

            let spr_diffs = diff_slice_bytes(
                &before_spr,
                &machine.machine.bus.scratchpad,
                &other.machine.bus.scratchpad,
                &mask,
                &|_| false,
            );
            if let Some(entry_diff) =
                format_memory_diff("spr", SCRATCHPAD_BASE, true, &spr_diffs, digits)
            {
                found.push(entry_diff);
            }

            let real_hw = machine.hw_snapshot();
            let ours_hw = other.hw_snapshot();
            let hw_diffs = diff_slice_bytes(&before_hw, &real_hw, &ours_hw, &mask, &|_| false);
            if let Some(entry_diff) = format_memory_diff("hw", 0, false, &hw_diffs, digits) {
                found.push(entry_diff);
            }
        }

        let entry = report.entries.entry(call.entry).or_default();
        entry.calls += 1;
        entry.cycles += real_ran.cycles;
        entry.ours += our_ran.cycles;
        if found.is_empty() {
            entry.same += 1;
            continue;
        }

        let mut text =
            format!("frame {frame} from {} {}", fmt_hex(call.from.into(), digits), given.join(" "));
        if mask.bulk {
            let _ = write!(text, " [copies its own content: {} bytes read]", read.len());
        } else if !read.is_empty() {
            let _ = write!(text, " [read {} of its own bytes]", read.len());
        }
        if let Some((name, at)) = &options.watch {
            let show = |m: &Ps2Watched, hide: bool| -> String {
                let memories = m.memories();
                let Some(memory) = memories.iter().find(|x| x.name == name) else {
                    return "no such memory".into();
                };
                (0..8u32)
                    .map(|i| {
                        let offset = at.wrapping_add(i).wrapping_sub(memory.base) as usize;
                        match memory.bytes.get(offset) {
                            Some(&v) if hide && mask.hides(v) => "rom".into(),
                            Some(v) => format!("{v:02X}"),
                            None => "--".into(),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let before_text = match before_watch {
                Some(bytes) => bytes
                    .iter()
                    .map(|b| match b {
                        Some(v) => format!("{v:02X}"),
                        None => "--".into(),
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
                None => "no such memory".into(),
            };
            let _ = write!(
                text,
                "\n      at {name} {}: before {}, after {}, ours {}",
                fmt_hex((*at).into(), digits),
                before_text,
                show(machine, true),
                show(&other, false)
            );
        }
        for (kind, what) in &found {
            *entry.kinds.entry(kind).or_default() += 1;
            let _ = write!(text, "\n      {kind}: {what}");
        }
        if found.iter().any(|(kind, _)| !matches!(*kind, "regs" | "interrupt")) {
            entry.visible += 1;
        }
        let followable = found
            .iter()
            .all(|(kind, _)| matches!(*kind, "regs" | "interrupt" | "ports" | "ram" | "spr"));
        if followable && entry.harmless + entry.diverged < options.followed {
            let length = options.follow * frame_cycles;
            let dead = (real_ran.lowest_sp.min(our_ran.lowest_sp), call.back);
            let regs = follow_fast(machine, &other, &union_dirty, false, length, dead);
            let all = follow_fast(machine, &other, &union_dirty, true, length, dead);
            let say = |counts: &[(&str, usize)]| {
                let differ: Vec<String> = counts
                    .iter()
                    .filter(|(_, n)| *n > 0)
                    .map(|(m, n)| format!("{n} bytes of {m}"))
                    .collect();
                if differ.is_empty() {
                    "the same".to_string()
                } else {
                    format!("{} differ", differ.join(", "))
                }
            };
            if all.iter().all(|(_, n)| *n == 0) {
                entry.harmless += 1;
            } else {
                entry.diverged += 1;
            }
            let _ = write!(
                text,
                "\n      after {} frames with our registers: {}; with our memories too: {}",
                options.follow,
                say(&regs),
                say(&all)
            );
        }
        if detail > 0 && options.only.is_none_or(|only| only == call.entry) {
            detail -= 1;
            println!("differs {} {text}", fmt_hex(call.entry.into(), digits));
        }
        entry.first.get_or_insert(text);
    }
    report
}

/// Parameters for [`run_compare`].
pub struct CompareRequest<'a> {
    pub elf_bytes: &'a [u8],
    pub disc_path: Option<&'a Path>,
    pub settings: Settings,
    pub initial_sp: u32,
    pub firmware_path: &'a str,
    pub load_fw_state: Option<&'a str>,
    pub save_fw_state: Option<&'a str>,
    pub frames: usize,
    pub detail: usize,
    pub only: Option<u32>,
    pub max_calls_per_entry: Option<usize>,
}

/// Loads a pre-booted firmware savestate (when `request.load_fw_state` is set)
/// or cold-boots an owner's local 4 MB BIOS ROM dump at `request.firmware_path`
/// from `BFC0_0000h`, launches `request.elf_bytes` into EE user RAM
/// (`>= 0010_0000h`), and runs dirty-page-accelerated firmware boundary
/// comparison for `request.frames` frames.
///
/// # Errors
/// Returns an error if the ELF is refused, the ROM or savestate file cannot be
/// read or fails structural validation, or the ROM fails to install its EE
/// vector within the boot budget.
pub fn run_compare(request: CompareRequest<'_>) -> Result<String, String> {
    let rom_bytes = std::fs::read(request.firmware_path)
        .map_err(|e| format!("{}: {e}", request.firmware_path))?;
    let fw_state_bytes = request
        .load_fw_state
        .map(|p| std::fs::read(p).map_err(|e| format!("{p}: {e}")))
        .transpose()?;
    let (disc, boot_path) = if let Some(p) = request.disc_path {
        let mut d = Disc::open(p)?;
        let bp = ps2_core::identify::identify_disc(&mut d)
            .ok()
            .map(|id| format!("cdrom0:\\{};1", id.boot_path.join("\\")));
        (Some(d), bp)
    } else {
        (None, None)
    };
    let mut watched = Ps2Watched::prepare_for_compare(
        &request,
        rom_bytes,
        disc,
        boot_path.as_deref(),
        fw_state_bytes.as_deref(),
    )?;
    let options = CompareOptions {
        frames: request.frames,
        detail: request.detail,
        only: request.only,
        digits: 8,
        budget: 1,
        follow: 1,
        ..CompareOptions::default()
    };
    let report = compare_ps2(&mut watched, &|_| 0, &options, request.max_calls_per_entry);
    Ok(report.text())
}

// ---------------------------------------------------------------------------
// Full-run black-box boundary trace/diff (`boundary-diff`, `--features firmware`).
// Strictly records game/hardware boundary events (EE syscalls from user RAM,
// SIF1 CMD/RPC headers, CDVD N/S commands, SIO2 pad/memcard/rumble, SPU2
// voices/ADMA/audio peaks, GS mode/luma). Never logs BIOS bytes or BIOS PCs.
// ---------------------------------------------------------------------------

/// Default frames to let a firmware ROM boot before overlaying a user ELF
/// (unless `--direct-boot` is selected or boot settles earlier).
pub const DEFAULT_BOUNDARY_BOOT_FRAMES: usize = 300;
/// Maximum boundary events retained per category to bound output size.
const MAX_BOUNDARY_EVENTS: usize = 2048;

/// Parameters for [`run_boundary_diff`].
pub struct BoundaryRequest<'a> {
    pub elf_bytes: &'a [u8],
    pub disc_path: Option<&'a Path>,
    pub settings: Settings,
    pub initial_sp: u32,
    pub firmware_path: &'a str,
    pub frames: usize,
    pub boot_frames: usize,
    pub direct_boot: bool,
    pub cpu_mode: CpuMode,
    pub use_vulkan: bool,
    pub render_config: GsRenderConfig,
    pub memcard: bool,
    pub memcard_file: Option<&'a str>,
    pub presses: &'a [(usize, usize, u16)],
    pub trace_syscalls: bool,
    pub count_syscalls: bool,
    pub detail: usize,
    pub load_fw_state: Option<&'a str>,
    pub save_fw_state: Option<&'a str>,
    pub dump_fw_frame: Option<&'a str>,
    pub dump_ours_frame: Option<&'a str>,
}

/// Hardware-only per-frame snapshot (never holds firmware bytes or BIOS PCs).
#[derive(Clone, Debug, PartialEq, Eq)]
struct HwSnapshot {
    frame: usize,
    cycles: u64,
    in_user_ram: bool,
    msflg: u32,
    smflg: u32,
    mscom: u32,
    smcom: u32,
    ee_status: u32,
    intc_stat: u32,
    intc_mask: u32,
    dmac_ctrl: u32,
    dmac_stat: u32,
    d5_chcr: u32,
    d5_qwc: u32,
    d5_madr: u32,
    d6_chcr: u32,
    iop_i_stat: u32,
    iop_i_mask: u32,
    iop_i_ctrl: u32,
    iop_dicr: u32,
    iop_dicr2: u32,
    iop_ch3_chcr: u32,
    iop_ch9_chcr: u32,
    iop_ch10_chcr: u32,
    iop_ch10_madr: u32,
    iop_ch10_bcr: u32,
    iop_ch10_tadr: u32,
    sif0_words: usize,
    sif1_words: usize,
    cdvd_status: u8,
    cdvd_ncmd: u8,
    cdvd_scmd: u8,
    cdvd_istat: u8,
    cdvd_disc_type: u8,
    cdvd_error: u8,
    sio2_recv1: u32,
    sio2_istat: u32,
    pad0_mode: u8,
    pad0_motors: [u8; 2],
    mc0_write_gen: u64,
    spu2_c0_kon: u32,
    spu2_c0_act: u32,
    spu2_c0_adma: u16,
    spu2_c1_kon: u32,
    spu2_c1_act: u32,
    spu2_c1_adma: u16,
    audio_peak: u16,
    gs_pmode: u64,
    gs_dfb1: u64,
    gs_dfb2: u64,
    gs_luma_x10: u32,
    gs_w: u32,
    gs_h: u32,
}

impl HwSnapshot {
    fn capture(
        machine: &mut Machine,
        frame: usize,
        audio_peak: u16,
        rgba_buf: &mut Vec<u8>,
    ) -> Self {
        let (gs_w, gs_h) = machine.gs.readout_display_frame_scaled(rgba_buf);
        let mut luma_sum = 0u64;
        let mut px_cnt = 0u64;
        for px in rgba_buf.as_chunks::<4>().0.iter().step_by(16) {
            luma_sum += u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]);
            px_cnt += 3;
        }
        let gs_luma_x10 = (luma_sum * 10).checked_div(px_cnt).unwrap_or(0) as u32;
        let in_user_ram = ee_virt_to_phys(machine.ee.pc)
            .is_some_and(|p| (EE_USER_RAM_BASE..EE_RAM_END).contains(&p));
        Self {
            frame,
            cycles: machine.now,
            in_user_ram,
            msflg: machine.sif.msflg,
            smflg: machine.sif.smflg,
            mscom: machine.sif.mscom,
            smcom: machine.sif.smcom,
            ee_status: machine.ee.cop0.status & STATUS_COMPARED_MASK,
            intc_stat: machine.bus.intc_stat,
            intc_mask: machine.bus.intc_mask,
            dmac_ctrl: machine.bus.dmac.ctrl,
            dmac_stat: machine.bus.dmac.stat,
            d5_chcr: machine.bus.channels[5].chcr,
            d5_qwc: machine.bus.channels[5].qwc,
            d5_madr: machine.bus.channels[5].madr,
            d6_chcr: machine.bus.channels[6].chcr,
            iop_i_stat: machine.iop.i_stat,
            iop_i_mask: machine.iop.i_mask,
            iop_i_ctrl: machine.iop.i_ctrl,
            iop_dicr: machine.iop.dma_control[1],
            iop_dicr2: machine.iop.dma_control[3],
            iop_ch3_chcr: machine.iop.channels[3].chcr,
            iop_ch9_chcr: machine.iop.channels[9].chcr,
            iop_ch10_chcr: machine.iop.channels[10].chcr,
            iop_ch10_madr: machine.iop.channels[10].madr,
            iop_ch10_bcr: machine.iop.channels[10].bcr,
            iop_ch10_tadr: machine.iop.channels[10].tadr,
            sif0_words: machine.sif.sif0.len(),
            sif1_words: machine.sif.sif1.len(),
            cdvd_status: machine.cdvd.status,
            cdvd_ncmd: machine.cdvd.n_command,
            cdvd_scmd: machine.cdvd.s_command,
            cdvd_istat: machine.cdvd.i_stat,
            cdvd_disc_type: machine.cdvd.disc_type,
            cdvd_error: machine.cdvd.error,
            sio2_recv1: machine.sio2.recv[0],
            sio2_istat: machine.sio2.istat,
            pad0_mode: machine.sio2.pads[0].mode.id_byte(),
            pad0_motors: machine.sio2.pads[0].motors,
            mc0_write_gen: machine.sio2.memcard_write_gen[0],
            spu2_c0_kon: machine.spu2.cores[0].kon,
            spu2_c0_act: machine.spu2.cores[0].active_voices,
            spu2_c0_adma: machine.spu2.cores[0].adma_ctrl,
            spu2_c1_kon: machine.spu2.cores[1].kon,
            spu2_c1_act: machine.spu2.cores[1].active_voices,
            spu2_c1_adma: machine.spu2.cores[1].adma_ctrl,
            audio_peak,
            gs_pmode: machine.gs.privileged_reg(ps2_gs::Privileged::Pmode),
            gs_dfb1: machine.gs.privileged_reg(ps2_gs::Privileged::Dispfb1),
            gs_dfb2: machine.gs.privileged_reg(ps2_gs::Privileged::Dispfb2),
            gs_luma_x10,
            gs_w,
            gs_h,
        }
    }

    fn format_compact(&self) -> String {
        format!(
            "f={:04} user={} msflg=0x{:08x} smflg=0x{:08x} mscom=0x{:08x} smcom=0x{:08x} \
             ee_sr=0x{:08x} intc=(0x{:x}/0x{:x}) dmac=(0x{:x},st=0x{:x},d5=0x{:x}/q{}/m0x{:x},d6=0x{:x}) \
             iop_irq=(st=0x{:x},mk=0x{:x},ct={}) dicr=(0x{:x},0x{:x}) ch=(3:0x{:x},9:0x{:x},10:0x{:x},m=0x{:x},b=0x{:x},t=0x{:x}) fifo=(s0:{},s1:{}) \
             cdvd=(st=0x{:02x},n=0x{:02x},s=0x{:02x},is=0x{:02x},dt=0x{:02x},err=0x{:02x}) \
             sio2=(r1=0x{:x},pad=0x{:02x},mot={:?},mc_w={}) \
             spu=(adma={:x}/{:x},act={:06x}/{:06x},peak={}) \
             gs=(pm=0x{:x},luma={}.{},{}x{})",
            self.frame,
            u8::from(self.in_user_ram),
            self.msflg,
            self.smflg,
            self.mscom,
            self.smcom,
            self.ee_status,
            self.intc_stat,
            self.intc_mask,
            self.dmac_ctrl,
            self.dmac_stat,
            self.d5_chcr,
            self.d5_qwc,
            self.d5_madr,
            self.d6_chcr,
            self.iop_i_stat,
            self.iop_i_mask,
            self.iop_i_ctrl,
            self.iop_dicr,
            self.iop_dicr2,
            self.iop_ch3_chcr,
            self.iop_ch9_chcr,
            self.iop_ch10_chcr,
            self.iop_ch10_madr,
            self.iop_ch10_bcr,
            self.iop_ch10_tadr,
            self.sif0_words,
            self.sif1_words,
            self.cdvd_status,
            self.cdvd_ncmd,
            self.cdvd_scmd,
            self.cdvd_istat,
            self.cdvd_disc_type,
            self.cdvd_error,
            self.sio2_recv1,
            self.pad0_mode,
            self.pad0_motors,
            self.mc0_write_gen,
            self.spu2_c0_adma,
            self.spu2_c1_adma,
            self.spu2_c0_act,
            self.spu2_c1_act,
            self.audio_peak,
            self.gs_pmode,
            self.gs_luma_x10 / 10,
            self.gs_luma_x10 % 10,
            self.gs_w,
            self.gs_h,
        )
    }
}

/// A game-side EE `SYSCALL` boundary event (strictly when caller is in EE user RAM).
#[derive(Clone, Debug, PartialEq, Eq)]
struct SyscallEvent {
    frame: usize,
    from: u32,
    v1: i32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    ret_v0: Option<u32>,
}

/// A SIF1 CMD/RPC boundary packet sent from EE to IOP (`SMCOM`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Sif1Event {
    frame: usize,
    cid: u32,
    sid: u32,
    fno: u32,
    send_size: u32,
    recv_size: u32,
    rmode: u32,
}

/// A CDVD hardware N-command or S-command boundary event.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CdvdEvent {
    frame: usize,
    is_s_cmd: bool,
    cmd: u8,
    disc_type: u8,
    error: u8,
}

/// A SIO2 pad/memcard/rumble state transition.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Sio2Event {
    frame: usize,
    pad0_mode: u8,
    motors: [u8; 2],
    mc0_write_gen: u64,
}

/// Collected boundary trace for one machine (`firmware` or `ours`).
#[derive(Default)]
struct BoundaryLog {
    boot_milestones: Vec<String>,
    post_boot: Option<HwSnapshot>,
    syscalls: Vec<SyscallEvent>,
    total_syscalls: usize,
    syscall_counts: BTreeMap<i32, usize>,
    sif1_events: Vec<Sif1Event>,
    cdvd_events: Vec<CdvdEvent>,
    sio2_events: Vec<Sio2Event>,
    frames: Vec<HwSnapshot>,
}

struct BoundaryNoopObserver;
impl StepObserver for BoundaryNoopObserver {}
impl MachineObserver for BoundaryNoopObserver {}

fn snapshot_sif1_event(machine: &Machine, frame: usize) -> Option<(Sif1Event, [u8; 64])> {
    let addr = if machine.sif.smcom != 0
        && (machine.sif.smcom as usize).checked_add(64).is_some_and(|e| e <= machine.iop.ram.len())
    {
        machine.sif.smcom as usize
    } else {
        return None;
    };
    let slice = machine.iop.ram.get(addr..addr + 64)?;
    let mut pkt = [0u8; 64];
    pkt.copy_from_slice(slice);
    let w = |off: usize| u32::from_le_bytes([pkt[off], pkt[off + 1], pkt[off + 2], pkt[off + 3]]);
    let cid = w(8);
    if cid == 0 {
        return None;
    }
    let event = match cid {
        0x8000_0003 => {
            Sif1Event { frame, cid, sid: 0, fno: w(20), send_size: w(16), recv_size: 0, rmode: 0 }
        }
        0x8000_0009 => {
            Sif1Event { frame, cid, sid: w(32), fno: 0, send_size: 0, recv_size: 0, rmode: 0 }
        }
        0x8000_000A => {
            let server = w(52);
            let sid = if server != 0
                && (server as usize).checked_add(4).is_some_and(|e| e <= machine.iop.ram.len())
            {
                machine.iop.read_ram32(server)
            } else {
                0
            };
            Sif1Event {
                frame,
                cid,
                sid,
                fno: w(32),
                send_size: w(36),
                recv_size: w(44),
                rmode: w(48),
            }
        }
        _ => {
            Sif1Event { frame, cid, sid: 0, fno: 0, send_size: w(0) & 0xFF, recv_size: 0, rmode: 0 }
        }
    };
    Some((event, pkt))
}

fn drain_audio_peak(machine: &mut Machine) -> u16 {
    let mut pcm = [0i16; 2048];
    let mut peak = 0u16;
    loop {
        let n = machine.drain_sound(&mut pcm);
        if n == 0 {
            break;
        }
        for &s in &pcm[..n] {
            peak = peak.max(s.unsigned_abs());
        }
    }
    peak
}

fn write_jpeg_frame(machine: &mut Machine, path: &str) -> Result<(), String> {
    let mut rgba = Vec::new();
    let (w, h) = machine.gs.readout_display_frame_scaled(&mut rgba);
    if w == 0 || h == 0 || rgba.is_empty() {
        return Ok(());
    }
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[..3]);
    }
    let mut jpeg = Vec::new();
    let encoder = jpeg_encoder::Encoder::new(&mut jpeg, 92);
    encoder
        .encode(&rgb, w as u16, h as u16, jpeg_encoder::ColorType::Rgb)
        .map_err(|e| format!("{path}: jpeg encode failed: {e}"))?;
    std::fs::write(path, &jpeg).map_err(|e| format!("{path}: {e}"))
}

fn configure_boundary_machine(
    machine: &mut Machine,
    disc_path: Option<&Path>,
    cpu_mode: CpuMode,
    use_vulkan: bool,
    render_config: GsRenderConfig,
    memcard: bool,
    memcard_file: Option<&str>,
) -> Result<(), String> {
    machine.set_headless(false);
    machine.set_cpu_mode(cpu_mode);
    if let Some(p) = disc_path {
        machine.attach_disc(Disc::open(p)?);
    }
    if memcard {
        machine.sio2.memcards[0] = MemcardState::standard_8mb();
        machine.sio2.memcard_data[0] = if let Some(path) = memcard_file {
            std::fs::read(path).map_err(|e| format!("{path}: {e}"))?
        } else {
            Superblock::format_8mb_image()
        };
    }
    // Always connect a DualShock 2 in port 0 so both firmware and built-in BIOS
    // observe an attached controller regardless of whether `--press` is passed.
    machine.sio2.pads[0] = Pad::dualshock2();
    if use_vulkan {
        let vk = VulkanGsBackend::new(render_config)?;
        machine.gs.set_backend(Some(Box::new(vk)));
    }
    Ok(())
}

/// Boots a ROM (either local firmware or built-in `ps2-bios`) while logging
/// strictly hardware boundary transitions (zero ROM bytes or BIOS PCs).
fn boot_with_boundary_log(
    machine: &mut Machine,
    boot_frames: usize,
    stop_on_sif_sync: bool,
    log: &mut BoundaryLog,
) {
    let mut prev_bev = (machine.ee.cop0.status & status::BEV) != 0;
    let mut prev_msflg = machine.sif.msflg;
    let mut prev_smflg = machine.sif.smflg;
    let mut prev_ncmd = machine.cdvd.n_command;
    let mut prev_scmd = machine.cdvd.s_command;
    let mut prev_pmode = 0u64;
    let mut prev_user = false;
    let mut ready_frame: Option<usize> = None;
    let mut rgba_tmp = Vec::new();

    for f in 0..boot_frames {
        machine.run_frame();
        let _ = drain_audio_peak(machine);
        let bev = (machine.ee.cop0.status & status::BEV) != 0;
        if bev != prev_bev {
            log.boot_milestones.push(format!(
                "f={f:04} cycles={} BEV={}",
                machine.now,
                u8::from(bev)
            ));
            prev_bev = bev;
        }
        if machine.sif.msflg != prev_msflg || machine.sif.smflg != prev_smflg {
            log.boot_milestones.push(format!(
                "f={f:04} cycles={} SIF msflg=0x{:08x} smflg=0x{:08x} mscom=0x{:08x} smcom=0x{:08x}",
                machine.now, machine.sif.msflg, machine.sif.smflg, machine.sif.mscom, machine.sif.smcom
            ));
            prev_msflg = machine.sif.msflg;
            prev_smflg = machine.sif.smflg;
        }
        if machine.cdvd.n_command != prev_ncmd {
            log.boot_milestones.push(format!(
                "f={f:04} CDVD N-cmd=0x{:02x} st=0x{:02x} dt=0x{:02x} err=0x{:02x}",
                machine.cdvd.n_command,
                machine.cdvd.status,
                machine.cdvd.disc_type,
                machine.cdvd.error
            ));
            prev_ncmd = machine.cdvd.n_command;
        }
        if machine.cdvd.s_command != prev_scmd {
            log.boot_milestones.push(format!(
                "f={f:04} CDVD S-cmd=0x{:02x} st=0x{:02x} dt=0x{:02x} err=0x{:02x}",
                machine.cdvd.s_command,
                machine.cdvd.status,
                machine.cdvd.disc_type,
                machine.cdvd.error
            ));
            prev_scmd = machine.cdvd.s_command;
        }
        let pmode = machine.gs.privileged_reg(ps2_gs::Privileged::Pmode);
        if (pmode != 0) != (prev_pmode != 0) {
            log.boot_milestones.push(format!("f={f:04} GS PMODE=0x{pmode:x}"));
            prev_pmode = pmode;
        }
        let in_user = ee_virt_to_phys(machine.ee.pc)
            .is_some_and(|p| (EE_USER_RAM_BASE..EE_RAM_END).contains(&p));
        if in_user != prev_user {
            log.boot_milestones.push(format!("f={f:04} entered_user_ram={}", u8::from(in_user)));
            prev_user = in_user;
        }
        let vec_word = u32::from_le_bytes([
            machine.bus.ram[0x0180],
            machine.bus.ram[0x0181],
            machine.bus.ram[0x0182],
            machine.bus.ram[0x0183],
        ]);
        let synced = !bev
            && vec_word != 0
            && (((machine.sif.msflg & SIF_MSFLG_EE_READY) != 0
                && (machine.sif.smflg & SIF_SMFLG_IOP_READY) != 0)
                || (pmode != 0 && (machine.sif.smflg & 0x0003_0000) == 0x0003_0000));
        if synced && ready_frame.is_none() {
            ready_frame = Some(f);
            log.boot_milestones.push(format!("f={f:04} cycles={} BOOT_READY", machine.now));
        }
        if stop_on_sif_sync
            && let Some(sf) = ready_frame
            && f >= sf.saturating_add(4)
        {
            break;
        }
    }
    let peak = drain_audio_peak(machine);
    log.post_boot = Some(HwSnapshot::capture(machine, boot_frames, peak, &mut rgba_tmp));
}

fn run_boundary_frames(
    machine: &mut Machine,
    frames: usize,
    presses: &[(usize, usize, u16)],
    trace_syscalls: bool,
    count_syscalls: bool,
    log: &mut BoundaryLog,
) {
    let mut rgba_tmp = Vec::new();
    let mut last_sif1_pkt = [0u8; 64];
    let mut last_ncmd = machine.cdvd.n_command;
    let mut last_scmd = machine.cdvd.s_command;
    let mut last_pad_mode = machine.sio2.pads[0].mode.id_byte();
    let mut last_motors = machine.sio2.pads[0].motors;
    let mut last_mc_w = machine.sio2.memcard_write_gen[0];
    let mut pending_syscall_idx: Option<usize> = None;
    let mut obs = BoundaryNoopObserver;

    for f in 0..frames {
        if !presses.is_empty() {
            let mut mask = 0xFFFFu16;
            for &(start, end, bit) in presses {
                if f >= start && f < end {
                    mask &= !bit;
                }
            }
            machine.sio2.pads[0].input.buttons = mask;
        }

        if trace_syscalls {
            let cpf = machine.frame_clock().cycles_per_frame();
            let frame_end = machine.now.saturating_add(cpf);
            machine.ee.at = machine.now;
            machine.refresh_deadline();
            while machine.now < frame_end {
                let prev_pc = machine.ee.pc;
                let prev_iop_at = machine.iop.at;
                let _ = machine.step_ee_observed(&mut obs);

                let prev_in_user = ee_virt_to_phys(prev_pc)
                    .is_some_and(|p| (EE_USER_RAM_BASE..EE_RAM_END).contains(&p));
                let cur_in_user = ee_virt_to_phys(machine.ee.pc)
                    .is_some_and(|p| (EE_USER_RAM_BASE..EE_RAM_END).contains(&p));

                if let Some(idx) = pending_syscall_idx
                    && cur_in_user
                    && (machine.ee.cop0.status & (status::EXL | status::ERL)) == 0
                {
                    if let Some(ev) = log.syscalls.get_mut(idx) {
                        ev.ret_v0 = Some(machine.ee.gpr[2].lo_u32());
                    }
                    pending_syscall_idx = None;
                }

                if prev_in_user && machine.ee.pc == EE_COMMON_VECTOR {
                    let exc_code = (machine.ee.cop0.cause_value() >> 2) & 0x1F;
                    if exc_code == 8 {
                        let v1 = machine.ee.gpr[3].lo_u32() as i32;
                        log.total_syscalls += 1;
                        *log.syscall_counts.entry(v1).or_default() += 1;
                        if log.syscalls.len() < MAX_BOUNDARY_EVENTS {
                            let idx = log.syscalls.len();
                            log.syscalls.push(SyscallEvent {
                                frame: f,
                                from: prev_pc,
                                v1,
                                a0: machine.ee.gpr[4].lo_u32(),
                                a1: machine.ee.gpr[5].lo_u32(),
                                a2: machine.ee.gpr[6].lo_u32(),
                                a3: machine.ee.gpr[7].lo_u32(),
                                ret_v0: None,
                            });
                            pending_syscall_idx = Some(idx);
                        }
                    }
                }

                if machine.iop.at != prev_iop_at {
                    if let Some((ev, pkt)) = snapshot_sif1_event(machine, f)
                        && pkt != last_sif1_pkt
                        && log.sif1_events.len() < MAX_BOUNDARY_EVENTS
                    {
                        last_sif1_pkt = pkt;
                        log.sif1_events.push(ev);
                    }
                    if machine.cdvd.n_command != last_ncmd {
                        last_ncmd = machine.cdvd.n_command;
                        if log.cdvd_events.len() < MAX_BOUNDARY_EVENTS {
                            log.cdvd_events.push(CdvdEvent {
                                frame: f,
                                is_s_cmd: false,
                                cmd: last_ncmd,
                                disc_type: machine.cdvd.disc_type,
                                error: machine.cdvd.error,
                            });
                        }
                    }
                    if machine.cdvd.s_command != last_scmd {
                        last_scmd = machine.cdvd.s_command;
                        if log.cdvd_events.len() < MAX_BOUNDARY_EVENTS {
                            log.cdvd_events.push(CdvdEvent {
                                frame: f,
                                is_s_cmd: true,
                                cmd: last_scmd,
                                disc_type: machine.cdvd.disc_type,
                                error: machine.cdvd.error,
                            });
                        }
                    }
                }
            }
            let now = machine.now;
            machine.catch_up_all(now);
        } else if count_syscalls {
            // Fast JIT-speed EE syscall counting: run full slices stopping at
            // `EE_COMMON_VECTOR` (`0x8000_0180`), record user-RAM `SYSCALL`
            // invocations, and step one instruction past the vector.
            let cpf = machine.frame_clock().cycles_per_frame();
            let frame_end = machine.now.saturating_add(cpf);
            let mut last_counted_cycle: Option<u64> = None;
            while machine.now < frame_end {
                let remaining = frame_end - machine.now;
                let run = machine.run_until_pc(EE_COMMON_VECTOR, 1, Some(remaining));
                if run.stop == ps2_core::StopReason::ReachedPc && machine.ee.pc == EE_COMMON_VECTOR
                {
                    if last_counted_cycle != Some(machine.now) {
                        last_counted_cycle = Some(machine.now);
                        let exc_code = (machine.ee.cop0.cause_value() >> 2) & 0x1F;
                        let epc = machine.ee.cop0.epc;
                        let from_user = ee_virt_to_phys(epc)
                            .is_some_and(|p| (EE_USER_RAM_BASE..EE_RAM_END).contains(&p));
                        if exc_code == 8 && from_user {
                            let v1 = machine.ee.gpr[3].lo_u32() as i32;
                            log.total_syscalls += 1;
                            *log.syscall_counts.entry(v1).or_default() += 1;
                            if log.syscalls.len() < MAX_BOUNDARY_EVENTS {
                                log.syscalls.push(SyscallEvent {
                                    frame: f,
                                    from: epc,
                                    v1,
                                    a0: machine.ee.gpr[4].lo_u32(),
                                    a1: machine.ee.gpr[5].lo_u32(),
                                    a2: machine.ee.gpr[6].lo_u32(),
                                    a3: machine.ee.gpr[7].lo_u32(),
                                    ret_v0: None,
                                });
                            }
                        }
                    }
                    let _ = machine.step_ee_observed(&mut obs);
                } else {
                    break;
                }
            }
            machine.catch_up_all(frame_end);
            if let Some((ev, pkt)) = snapshot_sif1_event(machine, f)
                && pkt != last_sif1_pkt
                && log.sif1_events.len() < MAX_BOUNDARY_EVENTS
            {
                last_sif1_pkt = pkt;
                log.sif1_events.push(ev);
            }
            if machine.cdvd.n_command != last_ncmd {
                last_ncmd = machine.cdvd.n_command;
                if log.cdvd_events.len() < MAX_BOUNDARY_EVENTS {
                    log.cdvd_events.push(CdvdEvent {
                        frame: f,
                        is_s_cmd: false,
                        cmd: last_ncmd,
                        disc_type: machine.cdvd.disc_type,
                        error: machine.cdvd.error,
                    });
                }
            }
            if machine.cdvd.s_command != last_scmd {
                last_scmd = machine.cdvd.s_command;
                if log.cdvd_events.len() < MAX_BOUNDARY_EVENTS {
                    log.cdvd_events.push(CdvdEvent {
                        frame: f,
                        is_s_cmd: true,
                        cmd: last_scmd,
                        disc_type: machine.cdvd.disc_type,
                        error: machine.cdvd.error,
                    });
                }
            }
        } else {
            machine.run_frame();
            if let Some((ev, pkt)) = snapshot_sif1_event(machine, f)
                && pkt != last_sif1_pkt
                && log.sif1_events.len() < MAX_BOUNDARY_EVENTS
            {
                last_sif1_pkt = pkt;
                log.sif1_events.push(ev);
            }
            if machine.cdvd.n_command != last_ncmd {
                last_ncmd = machine.cdvd.n_command;
                if log.cdvd_events.len() < MAX_BOUNDARY_EVENTS {
                    log.cdvd_events.push(CdvdEvent {
                        frame: f,
                        is_s_cmd: false,
                        cmd: last_ncmd,
                        disc_type: machine.cdvd.disc_type,
                        error: machine.cdvd.error,
                    });
                }
            }
            if machine.cdvd.s_command != last_scmd {
                last_scmd = machine.cdvd.s_command;
                if log.cdvd_events.len() < MAX_BOUNDARY_EVENTS {
                    log.cdvd_events.push(CdvdEvent {
                        frame: f,
                        is_s_cmd: true,
                        cmd: last_scmd,
                        disc_type: machine.cdvd.disc_type,
                        error: machine.cdvd.error,
                    });
                }
            }
        }

        let pad_mode = machine.sio2.pads[0].mode.id_byte();
        let motors = machine.sio2.pads[0].motors;
        let mc_w = machine.sio2.memcard_write_gen[0];
        if (pad_mode != last_pad_mode || motors != last_motors || mc_w != last_mc_w)
            && log.sio2_events.len() < MAX_BOUNDARY_EVENTS
        {
            last_pad_mode = pad_mode;
            last_motors = motors;
            last_mc_w = mc_w;
            log.sio2_events.push(Sio2Event {
                frame: f,
                pad0_mode: pad_mode,
                motors,
                mc0_write_gen: mc_w,
            });
        }

        let peak = drain_audio_peak(machine);
        log.frames.push(HwSnapshot::capture(machine, f, peak, &mut rgba_tmp));
    }
}

fn format_boundary_diff(
    fw: &BoundaryLog,
    ours: &BoundaryLog,
    detail: usize,
    syscalls_enabled: bool,
) -> String {
    let mut out = String::new();
    let cap = if detail == 0 { 24 } else { detail };

    let _ = writeln!(out, "=== BOOT MILESTONES (firmware) ===");
    for line in fw.boot_milestones.iter().take(cap) {
        let _ = writeln!(out, "  {line}");
    }
    if fw.boot_milestones.len() > cap {
        let _ = writeln!(out, "  ... ({} total)", fw.boot_milestones.len());
    }
    if let Some(pb) = &fw.post_boot {
        let _ = writeln!(out, "  post-boot: {}", pb.format_compact());
    }

    let _ = writeln!(out, "=== BOOT MILESTONES (ours) ===");
    for line in ours.boot_milestones.iter().take(cap) {
        let _ = writeln!(out, "  {line}");
    }
    if ours.boot_milestones.len() > cap {
        let _ = writeln!(out, "  ... ({} total)", ours.boot_milestones.len());
    }
    if let Some(pb) = &ours.post_boot {
        let _ = writeln!(out, "  post-boot: {}", pb.format_compact());
    }

    let _ = writeln!(out, "=== FIRST-DIVERGENCE SUMMARY ===");

    // 1. EE Syscalls (game user RAM callers only)
    if !syscalls_enabled {
        let _ = writeln!(out, "  syscalls: skipped (--no-count-syscalls)");
    } else {
        let sc_min = fw.syscalls.len().min(ours.syscalls.len());
        let mut sc_div = None;
        for i in 0..sc_min {
            let a = &fw.syscalls[i];
            let b = &ours.syscalls[i];
            if a.v1 != b.v1 || a.from != b.from || a.ret_v0 != b.ret_v0 {
                sc_div = Some(i);
                break;
            }
        }
        match sc_div {
            Some(i) => {
                let a = &fw.syscalls[i];
                let b = &ours.syscalls[i];
                let _ = writeln!(
                    out,
                    "  syscalls: first diff at #{i} (fw={} ours={}):\n    fw:   f={} from=0x{:08x} v1=0x{:x} ({}) a0=0x{:08x} a1=0x{:08x} ret={:?}\n    ours: f={} from=0x{:08x} v1=0x{:x} ({}) a0=0x{:08x} a1=0x{:08x} ret={:?}",
                    fw.total_syscalls,
                    ours.total_syscalls,
                    a.frame,
                    a.from,
                    a.v1,
                    a.v1,
                    a.a0,
                    a.a1,
                    a.ret_v0,
                    b.frame,
                    b.from,
                    b.v1,
                    b.v1,
                    b.a0,
                    b.a1,
                    b.ret_v0,
                );
            }
            None if fw.total_syscalls != ours.total_syscalls => {
                let _ = writeln!(
                    out,
                    "  syscalls: prefix matched {sc_min}, counts differ (fw={} ours={})",
                    fw.total_syscalls, ours.total_syscalls
                );
                if let Some(next) = fw.syscalls.get(sc_min) {
                    let _ = writeln!(
                        out,
                        "    next fw:   f={} from=0x{:08x} v1=0x{:x} ({}) a0=0x{:08x} ret={:?}",
                        next.frame, next.from, next.v1, next.v1, next.a0, next.ret_v0
                    );
                }
                if let Some(next) = ours.syscalls.get(sc_min) {
                    let _ = writeln!(
                        out,
                        "    next ours: f={} from=0x{:08x} v1=0x{:x} ({}) a0=0x{:08x} ret={:?}",
                        next.frame, next.from, next.v1, next.v1, next.a0, next.ret_v0
                    );
                }
            }
            None => {
                let _ = writeln!(out, "  syscalls: matched ({} calls)", fw.total_syscalls);
            }
        }
        if fw.syscall_counts != ours.syscall_counts || (detail > 0 && !fw.syscall_counts.is_empty())
        {
            let mut entries: Vec<(i32, usize, usize)> = fw
                .syscall_counts
                .keys()
                .chain(ours.syscall_counts.keys())
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|v1| {
                    (
                        v1,
                        fw.syscall_counts.get(&v1).copied().unwrap_or(0),
                        ours.syscall_counts.get(&v1).copied().unwrap_or(0),
                    )
                })
                .collect();
            entries.sort_by(|a, b| (b.1.max(b.2)).cmp(&(a.1.max(a.2))).then_with(|| a.0.cmp(&b.0)));
            let top: Vec<String> = entries
                .iter()
                .take(8)
                .map(|(v1, fwc, oc)| format!("0x{:x}:{fwc}/{oc}", *v1 as u32 & 0xFFFF))
                .collect();
            let _ = writeln!(
                out,
                "    syscall counts (fw/ours, total={}/{}): {}",
                fw.total_syscalls,
                ours.total_syscalls,
                top.join(" ")
            );
        }
    }

    // 2. SIF1 RPCs
    let sif_min = fw.sif1_events.len().min(ours.sif1_events.len());
    let sif_div = (0..sif_min).find(|&i| {
        let a = &fw.sif1_events[i];
        let b = &ours.sif1_events[i];
        (a.cid, a.sid, a.fno, a.send_size, a.recv_size)
            != (b.cid, b.sid, b.fno, b.send_size, b.recv_size)
    });
    match sif_div {
        Some(i) => {
            let a = &fw.sif1_events[i];
            let b = &ours.sif1_events[i];
            let _ = writeln!(
                out,
                "  sif1: first diff at #{i} (fw={} ours={}):\n    fw:   f={} cid=0x{:08x} sid=0x{:08x} fno=0x{:x} send={} recv={} rmode=0x{:x}\n    ours: f={} cid=0x{:08x} sid=0x{:08x} fno=0x{:x} send={} recv={} rmode=0x{:x}",
                fw.sif1_events.len(),
                ours.sif1_events.len(),
                a.frame,
                a.cid,
                a.sid,
                a.fno,
                a.send_size,
                a.recv_size,
                a.rmode,
                b.frame,
                b.cid,
                b.sid,
                b.fno,
                b.send_size,
                b.recv_size,
                b.rmode,
            );
        }
        None if fw.sif1_events.len() != ours.sif1_events.len() => {
            let _ = writeln!(
                out,
                "  sif1: prefix matched {sif_min}, counts differ (fw={} ours={})",
                fw.sif1_events.len(),
                ours.sif1_events.len()
            );
        }
        None => {
            let _ = writeln!(out, "  sif1: matched ({} events)", fw.sif1_events.len());
        }
    }

    // 3. CDVD N/S commands
    let cd_min = fw.cdvd_events.len().min(ours.cdvd_events.len());
    let cd_div = (0..cd_min).find(|&i| {
        let a = &fw.cdvd_events[i];
        let b = &ours.cdvd_events[i];
        (a.is_s_cmd, a.cmd, a.error) != (b.is_s_cmd, b.cmd, b.error)
    });
    match cd_div {
        Some(i) => {
            let a = &fw.cdvd_events[i];
            let b = &ours.cdvd_events[i];
            let _ = writeln!(
                out,
                "  cdvd: first diff at #{i} (fw={} ours={}): fw=f{}:{}:0x{:02x}(err=0x{:02x}) ours=f{}:{}:0x{:02x}(err=0x{:02x})",
                fw.cdvd_events.len(),
                ours.cdvd_events.len(),
                a.frame,
                if a.is_s_cmd { "S" } else { "N" },
                a.cmd,
                a.error,
                b.frame,
                if b.is_s_cmd { "S" } else { "N" },
                b.cmd,
                b.error,
            );
        }
        None if fw.cdvd_events.len() != ours.cdvd_events.len() => {
            let _ = writeln!(
                out,
                "  cdvd: prefix matched {cd_min}, counts differ (fw={} ours={})",
                fw.cdvd_events.len(),
                ours.cdvd_events.len()
            );
        }
        None => {
            let _ = writeln!(out, "  cdvd: matched ({} events)", fw.cdvd_events.len());
        }
    }

    // 4. SIO2 pad / memcard / rumble
    let sio_min = fw.sio2_events.len().min(ours.sio2_events.len());
    let sio_div = (0..sio_min).find(|&i| {
        let a = &fw.sio2_events[i];
        let b = &ours.sio2_events[i];
        (a.pad0_mode, a.motors, a.mc0_write_gen) != (b.pad0_mode, b.motors, b.mc0_write_gen)
    });
    match sio_div {
        Some(i) => {
            let a = &fw.sio2_events[i];
            let b = &ours.sio2_events[i];
            let _ = writeln!(
                out,
                "  sio2: first diff at #{i} (fw={} ours={}): fw=(f{},pad=0x{:02x},mot={:?},mc_w={}) ours=(f{},pad=0x{:02x},mot={:?},mc_w={})",
                fw.sio2_events.len(),
                ours.sio2_events.len(),
                a.frame,
                a.pad0_mode,
                a.motors,
                a.mc0_write_gen,
                b.frame,
                b.pad0_mode,
                b.motors,
                b.mc0_write_gen,
            );
        }
        None if fw.sio2_events.len() != ours.sio2_events.len() => {
            let _ = writeln!(
                out,
                "  sio2: prefix matched {sio_min}, counts differ (fw={} ours={})",
                fw.sio2_events.len(),
                ours.sio2_events.len()
            );
        }
        None => {
            let _ = writeln!(out, "  sio2: matched ({} events)", fw.sio2_events.len());
        }
    }

    // 5. Per-frame SPU2 & GS first divergences
    let f_min = fw.frames.len().min(ours.frames.len());
    let spu_div = (0..f_min).find(|&i| {
        let a = &fw.frames[i];
        let b = &ours.frames[i];
        (a.spu2_c0_adma != 0) != (b.spu2_c0_adma != 0)
            || (a.spu2_c1_adma != 0) != (b.spu2_c1_adma != 0)
            || (a.spu2_c0_act != 0) != (b.spu2_c0_act != 0)
            || (a.spu2_c1_act != 0) != (b.spu2_c1_act != 0)
            || (a.audio_peak > 64) != (b.audio_peak > 64)
    });
    if let Some(i) = spu_div {
        let a = &fw.frames[i];
        let b = &ours.frames[i];
        let _ = writeln!(
            out,
            "  spu2: first diff at f={i:04}: fw=(adma={:x}/{:x},act={:06x}/{:06x},peak={}) ours=(adma={:x}/{:x},act={:06x}/{:06x},peak={})",
            a.spu2_c0_adma,
            a.spu2_c1_adma,
            a.spu2_c0_act,
            a.spu2_c1_act,
            a.audio_peak,
            b.spu2_c0_adma,
            b.spu2_c1_adma,
            b.spu2_c0_act,
            b.spu2_c1_act,
            b.audio_peak,
        );
    } else {
        let _ = writeln!(out, "  spu2: activity matched across {f_min} frames");
    }

    let gs_div = (0..f_min).find(|&i| {
        let a = &fw.frames[i];
        let b = &ours.frames[i];
        a.gs_pmode != b.gs_pmode || a.gs_luma_x10.abs_diff(b.gs_luma_x10) >= 20
    });
    if let Some(i) = gs_div {
        let a = &fw.frames[i];
        let b = &ours.frames[i];
        let _ = writeln!(
            out,
            "  gs:   first diff at f={i:04}: fw=(pm=0x{:x},luma={}.{},{}x{}) ours=(pm=0x{:x},luma={}.{},{}x{})",
            a.gs_pmode,
            a.gs_luma_x10 / 10,
            a.gs_luma_x10 % 10,
            a.gs_w,
            a.gs_h,
            b.gs_pmode,
            b.gs_luma_x10 / 10,
            b.gs_luma_x10 % 10,
            b.gs_w,
            b.gs_h,
        );
    } else {
        let _ = writeln!(out, "  gs:   pmode/luma matched across {f_min} frames");
    }

    if let Some(last) = fw.frames.last() {
        let _ = writeln!(out, "=== FINAL FRAME (firmware) ===\n  {}", last.format_compact());
    }
    if let Some(last) = ours.frames.last() {
        let _ = writeln!(out, "=== FINAL FRAME (ours) ===\n  {}", last.format_compact());
    }
    out
}

/// Runs a full-run black-box boundary trace/diff comparing an owner's local
/// firmware ROM (`request.firmware_path`) against built-in `ps2-bios` across
/// EE syscalls (from user RAM), SIF1 CMD/RPCs, CDVD N/S commands, SIO2
/// pad/memcard/rumble, SPU2 voices/ADMA/audio peaks, and GS mode/luma.
///
/// Never emits BIOS ROM bytes, kernel RAM bytes, or internal BIOS PCs.
///
/// # Errors
/// Returns an error if the ROM fails structural validation, the ELF is
/// refused, or any requested local state/frame file cannot be read/written.
pub fn run_boundary_diff(request: BoundaryRequest<'_>) -> Result<String, String> {
    let rom_bytes = std::fs::read(request.firmware_path)
        .map_err(|e| format!("{}: {e}", request.firmware_path))?;
    validate_rom_structure(&rom_bytes).map_err(|e| format!("invalid BIOS ROM: {e}"))?;
    if !request.direct_boot {
        let _ = validate_user_elf(request.elf_bytes)?;
    }

    // 1. Run local firmware side.
    let mut fw_log = BoundaryLog::default();
    let mut fw_machine = Machine::with_settings(request.settings);
    configure_boundary_machine(
        &mut fw_machine,
        request.disc_path,
        request.cpu_mode,
        request.use_vulkan,
        request.render_config,
        request.memcard,
        request.memcard_file,
    )?;
    // Always install the validated 4 MB ROM before loading a saved state
    // (savestates intentionally exclude the 4 MB ROM image).
    fw_machine.install_bios_rom(Arc::from(rom_bytes));
    if let Some(path) = request.load_fw_state {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        fw_machine.load_all(&bytes)?;
        // Re-attach the requested disc, controller, and optional memory card
        // after loading a reusable pre-launch boot state (since `load_all`
        // restores the saved `Sio2` pad/memcard slots).
        if let Some(p) = request.disc_path {
            fw_machine.attach_disc(Disc::open(p)?);
        }
        fw_machine.sio2.pads[0] = Pad::dualshock2();
        if request.memcard {
            fw_machine.sio2.memcards[0] = MemcardState::standard_8mb();
            fw_machine.sio2.memcard_data[0] = if let Some(path) = request.memcard_file {
                std::fs::read(path).map_err(|e| format!("{path}: {e}"))?
            } else {
                Superblock::format_8mb_image()
            };
        }
        fw_log.boot_milestones.push("loaded pre-launch firmware boot state".into());
    } else {
        boot_with_boundary_log(
            &mut fw_machine,
            request.boot_frames,
            !request.direct_boot,
            &mut fw_log,
        );
        if let Some(path) = request.save_fw_state {
            let bytes = fw_machine.save_state();
            std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))?;
        }
    }
    if !request.direct_boot {
        let disc_boot_path = request.disc_path.and_then(|p| {
            let mut d = Disc::open(p).ok()?;
            let id = ps2_core::identify::identify_disc(&mut d).ok()?;
            Some(format!("cdrom0:\\{};1", id.boot_path.join("\\")))
        });
        launch_user_elf_in_firmware(
            &mut fw_machine,
            request.elf_bytes,
            disc_boot_path.as_deref(),
            request.initial_sp,
            Some(&mut fw_log),
        )?;
    }
    run_boundary_frames(
        &mut fw_machine,
        request.frames,
        request.presses,
        request.trace_syscalls,
        request.count_syscalls,
        &mut fw_log,
    );
    if let Some(path) = request.dump_fw_frame {
        write_jpeg_frame(&mut fw_machine, path)?;
    }

    // 2. Run built-in HLE `ps2-bios` side.
    let mut ours_log = BoundaryLog::default();
    let mut ours_machine = Machine::with_settings(request.settings);
    configure_boundary_machine(
        &mut ours_machine,
        request.disc_path,
        request.cpu_mode,
        request.use_vulkan,
        request.render_config,
        request.memcard,
        request.memcard_file,
    )?;
    if request.direct_boot {
        let _ = ours_machine.boot_bios(request.settings.power_on);
        boot_with_boundary_log(&mut ours_machine, request.boot_frames, false, &mut ours_log);
    } else {
        let _ = ours_machine
            .load_elf_with_bios(request.elf_bytes, request.settings.power_on, request.initial_sp)
            .map_err(|e| format!("refused: {e}"))?;
        let mut rgba_tmp = Vec::new();
        let peak = drain_audio_peak(&mut ours_machine);
        ours_log.post_boot = Some(HwSnapshot::capture(&mut ours_machine, 0, peak, &mut rgba_tmp));
    }
    run_boundary_frames(
        &mut ours_machine,
        request.frames,
        request.presses,
        request.trace_syscalls,
        request.count_syscalls,
        &mut ours_log,
    );
    if let Some(path) = request.dump_ours_frame {
        write_jpeg_frame(&mut ours_machine, path)?;
    }

    Ok(format_boundary_diff(
        &fw_log,
        &ours_log,
        request.detail,
        request.trace_syscalls || request.count_syscalls,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ps2_bios::mips::{Assembler, cop0, reg};

    fn build_minimal_elf(entry: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; elf::EHDR_SIZE + elf::PHDR_SIZE];
        out[0..4].copy_from_slice(&elf::ELF_MAGIC);
        out[4] = elf::ELFCLASS32;
        out[5] = elf::ELFDATA2LSB;
        out[6] = elf::EV_CURRENT;
        out[16..18].copy_from_slice(&elf::ET_EXEC.to_le_bytes());
        out[18..20].copy_from_slice(&elf::EM_MIPS.to_le_bytes());
        out[20..24].copy_from_slice(&u32::from(elf::EV_CURRENT).to_le_bytes());
        out[24..28].copy_from_slice(&entry.to_le_bytes());
        out[28..32].copy_from_slice(&(elf::EHDR_SIZE as u32).to_le_bytes());
        out[40..42].copy_from_slice(&(elf::EHDR_SIZE as u16).to_le_bytes());
        out[42..44].copy_from_slice(&(elf::PHDR_SIZE as u16).to_le_bytes());
        out[44..46].copy_from_slice(&1u16.to_le_bytes());
        let data_off = out.len() as u32;
        out.extend_from_slice(payload);
        let base = elf::EHDR_SIZE;
        out[base..base + 4].copy_from_slice(&elf::PT_LOAD.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&data_off.to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&entry.to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&entry.to_le_bytes());
        out[base + 16..base + 20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        out[base + 20..base + 24].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        out[base + 24..base + 28].copy_from_slice(&5u32.to_le_bytes());
        out[base + 28..base + 32].copy_from_slice(&4u32.to_le_bytes());
        out
    }

    /// Assembles a self-contained synthetic 4 MB mock BIOS ROM that boots both
    /// EE and IOP from `BFC0_0000h` end-to-end (no manual `install_builtin_ee_kernel`):
    /// - IOP writes secret byte `0x6B` to IOP RAM `0000_0200h` and sets `SMFLG = 70000h`.
    /// - EE copies a mock `8000_0180h` syscall handler into kernel RAM, installs
    ///   a cached 32 MB main RAM TLB entry, clears `BEV`, and completes SIF sync.
    /// - On `SYSCALL`, the mock handler reads secret byte `0x5A` from ROM
    ///   (`BFC0_0800h`) to `0020_0000h`, reads secret byte `0x6B` from IOP RAM
    ///   via the EE's `1C00_0200h` window (`BC00_0200h`) to `0020_0004h`, writes
    ///   64-bit `0x1234_5678` to `GS_IMR`, and returns `$v0 = 0x0100_0000`.
    fn build_bootable_mock_rom() -> Vec<u8> {
        const HANDLER_ROM_OFF: usize = 0x0400;
        const SECRET_ROM_OFF: usize = 0x0800;

        let mut h = Assembler::new(EE_COMMON_VECTOR);
        h.mfc0(reg::K0, cop0::EPC);
        h.addiu(reg::K0, reg::K0, 4);
        h.mtc0(reg::K0, cop0::EPC);
        h.li32(reg::T0, 0xBFC0_0000 + SECRET_ROM_OFF as u32);
        h.lbu(reg::T1, reg::T0, 0);
        h.li32(reg::T2, 0x0020_0000);
        h.sb(reg::T1, reg::T2, 0);
        h.li32(reg::T0, 0xBC00_0200);
        h.lbu(reg::T1, reg::T0, 0);
        h.sb(reg::T1, reg::T2, 4);
        h.li32(reg::T0, 0xB200_1010);
        h.li32(reg::T1, 0x1234_5678);
        h.sd(reg::T1, reg::T0, 0);
        h.li32(reg::V0, 0x0100_0000);
        h.eret();
        h.nop();
        let handler_bytes = h.finish();
        assert!(handler_bytes.len() <= 0x80, "mock handler must fit in 8000_0180h..8000_0200h");
        let handler_words = handler_bytes.len().div_ceil(4) as u32;

        let mut r = Assembler::new(0xBFC0_0000);
        let lbl_iop = r.new_label();
        r.mfc0(reg::K0, cop0::PRID);
        r.nop();
        r.sltiu(reg::K1, reg::K0, 0x59);
        r.bne(reg::K1, reg::ZERO, lbl_iop);
        r.nop();

        // EE boot: copy mock handler from BFC0_0400h to 8000_0180h.
        r.li32(reg::T0, 0xBFC0_0000 + HANDLER_ROM_OFF as u32);
        r.li32(reg::T1, EE_COMMON_VECTOR);
        r.li32(reg::T2, handler_words);
        let copy_loop = r.here();
        r.lw(reg::T3, reg::T0, 0);
        r.sw(reg::T3, reg::T1, 0);
        r.addiu(reg::T0, reg::T0, 4);
        r.addiu(reg::T1, reg::T1, 4);
        r.addiu(reg::T2, reg::T2, -1);
        r.bne(reg::T2, reg::ZERO, copy_loop);
        r.nop();

        // Map 32 MB cached main RAM (0000_0000h..01FF_FFFFh) in TLB slot 0.
        r.mtc0(reg::ZERO, cop0::INDEX);
        r.li32(reg::T0, 0x0FFF << 13);
        r.mtc0(reg::T0, cop0::PAGE_MASK);
        r.mtc0(reg::ZERO, cop0::ENTRY_HI);
        r.li32(reg::T0, (3 << 3) | (1 << 2) | (1 << 1) | 1);
        r.mtc0(reg::T0, cop0::ENTRY_LO0);
        r.li32(reg::T0, ((0x0100_0000 >> 12) << 6) | (3 << 3) | (1 << 2) | (1 << 1) | 1);
        r.mtc0(reg::T0, cop0::ENTRY_LO1);
        r.sync();
        r.tlbwi();

        // Map 16 KB scratchpad (`7000_0000h..7000_3FFFh`, `EntryLo0.S = 1`) in TLB slot 1.
        r.addiu(reg::T0, reg::ZERO, 1);
        r.mtc0(reg::T0, cop0::INDEX);
        r.li32(reg::T0, 0x0003 << 13);
        r.mtc0(reg::T0, cop0::PAGE_MASK);
        r.li32(reg::T0, 0x7000_0000);
        r.mtc0(reg::T0, cop0::ENTRY_HI);
        r.li32(reg::T0, 0x8000_0007);
        r.mtc0(reg::T0, cop0::ENTRY_LO0);
        r.addiu(reg::T0, reg::ZERO, 1);
        r.mtc0(reg::T0, cop0::ENTRY_LO1);
        r.sync();
        r.tlbwi();

        // Clear BEV/DEV/EXL/ERL, enable CU0|CU1|CU2|EDI.
        r.li32(reg::T0, 0x7002_0000);
        r.mtc0(reg::T0, cop0::STATUS);
        r.sync();

        // Complete SIF sync with IOP (`MSFLG |= 10000h`, wait `SMFLG & 40000h`, `MSFLG |= 20000h`).
        r.li32(reg::T0, 0xB000_F220);
        r.li32(reg::T1, 0x0001_0000);
        r.sw(reg::T1, reg::T0, 0);
        r.li32(reg::T2, 0xB000_F230);
        r.li32(reg::T3, SIF_SMFLG_IOP_READY);
        let wait_iop = r.here();
        r.lw(reg::T4, reg::T2, 0);
        r.and(reg::T4, reg::T4, reg::T3);
        r.beq(reg::T4, reg::ZERO, wait_iop);
        r.nop();
        r.li32(reg::T1, SIF_MSFLG_EE_READY);
        r.sw(reg::T1, reg::T0, 0);
        let ee_idle = r.here();
        r.beq(reg::ZERO, reg::ZERO, ee_idle);
        r.nop();

        // IOP boot: store secret byte 0x6B at IOP RAM 0000_0200h, signal SMFLG, idle.
        r.bind(lbl_iop);
        r.li32(reg::T0, 0xA000_0200);
        r.addiu(reg::T1, reg::ZERO, 0x6B);
        r.sb(reg::T1, reg::T0, 0);
        r.li32(reg::T0, 0xBD00_0030);
        r.li32(reg::T1, 0x0007_0000);
        r.sw(reg::T1, reg::T0, 0);
        let iop_idle = r.here();
        r.beq(reg::ZERO, reg::ZERO, iop_idle);
        r.nop();

        r.pad_to_offset(HANDLER_ROM_OFF);
        let mut reset_bytes = r.finish();
        reset_bytes.extend_from_slice(&handler_bytes);
        reset_bytes.resize(0x1000, 0);
        reset_bytes[SECRET_ROM_OFF] = 0x5A;
        ps2_bios::romdir::build_romdir_image(reset_bytes, Vec::new())
    }

    #[test]
    fn watched_compare_boots_mock_rom_hides_rom_and_iop_bytes_and_splits_64bit_io_writes() {
        let entry = 0x0010_0000u32;
        let mut u = Assembler::new(entry);
        u.addiu(reg::V1, reg::ZERO, 0x7F);
        u.syscall();
        let spin = u.here();
        u.beq(reg::ZERO, reg::ZERO, spin);
        u.nop();
        let elf_bytes = build_minimal_elf(entry, &u.finish());

        let mock_rom = build_bootable_mock_rom();
        let mut watched = Ps2Watched::boot_with_elf(
            Settings::default(),
            mock_rom,
            &elf_bytes,
            None,
            0x01FF_FF00,
            1_000_000,
        )
        .expect("boots mock ROM from BFC0_0000h and overlays user ELF");

        let report = forge_firmware::compare(
            &mut watched,
            &|_| 0,
            &CompareOptions {
                frames: 1,
                digits: 8,
                budget: 1,
                follow: 0,
                followed: 0,
                ..CompareOptions::default()
            },
        );
        let text = report.text();
        let entry7f = report.entries.get(&0x8000_007F).expect("syscall 7Fh recorded");
        assert_eq!(entry7f.calls, 1);
        assert_eq!(entry7f.same, 0);
        let first = entry7f.first.as_deref().unwrap_or_default();
        // Return register diff reported (`v0` differs from ours `0x0200_0000`).
        assert!(first.contains("v0 ") && first.contains("ours 0000000002000000"), "{first}");
        // 64-bit GS_IMR write split into 2 consecutive 32-bit writes.
        assert!(first.contains("ports: 2 and ours 0 writes"), "{first}");
        assert!(first.contains("12001010=12345678 12001014="), "{first}");
        // ROM byte 0x5A (at 0020_0000h) and IOP RAM byte 0x6B read across EE's
        // 1C00_0200h window (at 0020_0004h) are both hidden as firmware writes.
        assert!(first.contains("00200000 written by the original"), "{first}");
        assert!(first.contains("00200004 written by the original"), "{first}");
        assert!(
            !text.contains("5A") && !text.contains("5a"),
            "ROM byte must never be shown: {text}"
        );
        assert!(
            !text.contains("6B") && !text.contains("6b"),
            "IOP kernel RAM byte must never be shown: {text}"
        );
    }

    #[test]
    fn boot_fails_cleanly_without_rom_bytes_when_rom_never_installs_ee_vector() {
        let entry = 0x0010_0000u32;
        let mut u = Assembler::new(entry);
        let spin = u.here();
        u.beq(reg::ZERO, reg::ZERO, spin);
        u.nop();
        let elf_bytes = build_minimal_elf(entry, &u.finish());

        // Structurally valid 4 MB ROMDIR image whose RESET just loops without
        // clearing BEV or installing 0000_0180h.
        let mut r = Assembler::new(0xBFC0_0000);
        let idle = r.here();
        r.beq(reg::ZERO, reg::ZERO, idle);
        r.nop();
        r.pad_to_offset(0x1000);
        let mut reset_bytes = r.finish();
        reset_bytes[0x0100] = 0xA5;
        let dead_rom = ps2_bios::romdir::build_romdir_image(reset_bytes, Vec::new());

        let err = Ps2Watched::boot_with_elf(
            Settings::default(),
            dead_rom,
            &elf_bytes,
            None,
            0x01FF_FF00,
            10_000,
        )
        .err()
        .expect("ROM that never installs 0000_0180h must fail");
        assert!(err.contains("00000180h") && err.contains("BEV"), "{err}");
        assert!(!err.contains("A5") && !err.contains("a5"), "{err}");
    }

    #[test]
    fn refuses_elf_overlapping_ee_kernel_ram() {
        let entry = 0x0008_0000u32;
        let mut u = Assembler::new(entry);
        let spin = u.here();
        u.beq(reg::ZERO, reg::ZERO, spin);
        u.nop();
        let kernel_elf = build_minimal_elf(entry, &u.finish());
        let mock_rom = build_bootable_mock_rom();

        let err = Ps2Watched::boot_with_elf(
            Settings::default(),
            mock_rom,
            &kernel_elf,
            None,
            0x01FF_FF00,
            10_000,
        )
        .err()
        .expect("ELF in EE kernel RAM must be refused");
        assert!(err.starts_with("refused: "), "{err}");
    }

    #[test]
    fn entered_ignores_common_vector_when_patched_by_game() {
        let entry = 0x0010_0000u32;
        let mut u = Assembler::new(entry);
        let spin = u.here();
        u.beq(reg::ZERO, reg::ZERO, spin);
        u.nop();
        let elf_bytes = build_minimal_elf(entry, &u.finish());

        let mock_rom = build_bootable_mock_rom();
        let mut watched = Ps2Watched::boot_with_elf(
            Settings::default(),
            mock_rom,
            &elf_bytes,
            None,
            0x01FF_FF00,
            1_000_000,
        )
        .expect("boots mock ROM");
        watched.machine.ee.pc = EE_COMMON_VECTOR;
        watched.machine.ee.cop0.cause = 8 << 2;
        watched.machine.ee.gpr[3].set_lo_u64(0x7F);
        assert!(watched.entered(0x0010_0000).is_some());

        record_patch_range(&mut watched.game_patch_ranges, 0x0180, 0x0188);
        assert!(watched.entered(0x0010_0000).is_none());
    }

    #[test]
    fn sp_normalization_clamps_kernel_and_scratchpad_stacks() {
        assert_eq!(normalize_user_sp(0x01FF_FF00), Some(0x01FF_FF00));
        assert_eq!(normalize_user_sp(0x81FF_FF00), Some(0x01FF_FF00));
        assert_eq!(normalize_user_sp(0x21FF_FF00), Some(0x01FF_FF00));
        assert_eq!(normalize_user_sp(0x31FF_FF00), Some(0x01FF_FF00));
        assert_eq!(normalize_user_sp(0x8001_FFE0), None); // EE kernel stack
        assert_eq!(normalize_user_sp(0x0001_FFE0), None); // EE kernel stack
        assert_eq!(normalize_user_sp(0x7000_3FF0), None); // Scratchpad stack
    }

    #[test]
    fn boundary_diff_detects_syscall_divergence_without_leaking_rom_or_iop_bytes() {
        let entry = 0x0010_0000u32;
        let mut u = Assembler::new(entry);
        u.addiu(reg::V1, reg::ZERO, 0x7F);
        u.syscall();
        let spin = u.here();
        u.beq(reg::ZERO, reg::ZERO, spin);
        u.nop();
        let elf_bytes = build_minimal_elf(entry, &u.finish());

        let mock_rom = build_bootable_mock_rom();
        let rom_path = std::env::temp_dir()
            .join(format!("ps2emu_boundary_diff_test_{}.bin", std::process::id()));
        std::fs::write(&rom_path, &mock_rom).expect("write mock ROM to temp dir");
        let rom_path_str = rom_path.to_str().expect("utf-8 temp path");

        let report = run_boundary_diff(BoundaryRequest {
            elf_bytes: &elf_bytes,
            disc_path: None,
            settings: Settings::default(),
            initial_sp: 0x01FF_FF00,
            firmware_path: rom_path_str,
            frames: 1,
            boot_frames: 2,
            direct_boot: false,
            cpu_mode: CpuMode::Interpreter,
            use_vulkan: false,
            render_config: GsRenderConfig::default(),
            memcard: false,
            memcard_file: None,
            presses: &[],
            trace_syscalls: true,
            count_syscalls: true,
            detail: 16,
            load_fw_state: None,
            save_fw_state: None,
            dump_fw_frame: None,
            dump_ours_frame: None,
        });
        let _ = std::fs::remove_file(&rom_path);

        let text = report.expect("boundary-diff succeeds on synthetic mock ROM");
        assert!(text.contains("=== BOOT MILESTONES (firmware) ==="), "{text}");
        assert!(text.contains("=== FIRST-DIVERGENCE SUMMARY ==="), "{text}");
        // Mock ROM returns 0x0100_0000 (16777216) for SYSCALL 7Fh; ours returns 0x0200_0000 (33554432).
        assert!(
            text.contains("syscalls: first diff at #0")
                && text.contains("v1=0x7f")
                && text.contains("Some(16777216)")
                && text.contains("Some(33554432)"),
            "{text}"
        );
        // Never leak mock ROM secret byte (0x5A), IOP secret byte (0x6B), or internal BIOS PCs.
        assert!(!text.contains("5A") && !text.contains("5a"), "ROM byte leaked: {text}");
        assert!(!text.contains("6B") && !text.contains("6b"), "IOP byte leaked: {text}");
        assert!(
            !text.contains("bfc0") && !text.contains("BFC0") && !text.contains("80000180"),
            "BIOS PC leaked: {text}"
        );
    }

    #[test]
    fn rejects_invalid_rom_without_hash_table() {
        let entry = 0x0010_0000u32;
        let mut u = Assembler::new(entry);
        let spin = u.here();
        u.beq(reg::ZERO, reg::ZERO, spin);
        u.nop();
        let elf_bytes = build_minimal_elf(entry, &u.finish());

        assert!(
            Ps2Watched::boot_with_elf(
                Settings::default(),
                vec![0u8; 1024],
                &elf_bytes,
                None,
                0x01FF_FF00,
                10_000,
            )
            .is_err()
        );
        assert!(
            Ps2Watched::boot_with_elf(
                Settings::default(),
                vec![0u8; ROM_LEN],
                &elf_bytes,
                None,
                0x01FF_FF00,
                10_000,
            )
            .is_err()
        );
    }

    /// Builds a mock ROM whose syscall handler writes across a 4 KiB page
    /// boundary (`0020_0FFEh..0020_1004h`), writes a scattered byte in another
    /// page (`0050_0010h`), and triggers a real EE DMAC SPR-from transfer into
    /// EE user RAM (`0030_0000h`, 4 quadwords = 64 bytes).
    fn build_dma_and_cross_page_mock_rom() -> Vec<u8> {
        const HANDLER_ROM_OFF: usize = 0x0400;

        let mut h = Assembler::new(EE_COMMON_VECTOR);
        h.mfc0(reg::K0, cop0::EPC);
        h.addiu(reg::K0, reg::K0, 4);
        h.mtc0(reg::K0, cop0::EPC);
        // Adjacent bytes spanning page 256 -> page 257 (`0020_0FFE..0020_1004`).
        h.li32(reg::T0, 0x0020_0FFE);
        h.addiu(reg::T1, reg::ZERO, 0x11);
        h.sb(reg::T1, reg::T0, 0);
        h.addiu(reg::T1, reg::ZERO, 0x22);
        h.sb(reg::T1, reg::T0, 1);
        h.addiu(reg::T1, reg::ZERO, 0x33);
        h.sb(reg::T1, reg::T0, 2);
        h.addiu(reg::T1, reg::ZERO, 0x44);
        h.sb(reg::T1, reg::T0, 3);
        // Scattered write in a distant page (`0050_0010`).
        h.li32(reg::T0, 0x0050_0010);
        h.addiu(reg::T1, reg::ZERO, 0x77);
        h.sb(reg::T1, reg::T0, 0);
        // Seed scratchpad (`0x7000_0000`) and run EE DMAC SPR-from (channel 8,
        // `0x1000_D000`) -> EE user RAM `0x0030_0000`, 2 quadwords (32 bytes).
        h.li32(reg::T0, 0x7000_0000);
        h.li32(reg::T1, 0xDEAD_BEEF);
        h.sw(reg::T1, reg::T0, 0);
        h.li32(reg::T0, 0xB000_E000);
        h.addiu(reg::T1, reg::ZERO, 1); // D_CTRL.DMAE = 1
        h.sw(reg::T1, reg::T0, 0);
        h.li32(reg::T0, 0xB000_D000);
        h.li32(reg::T1, 0x0030_0000);
        h.sw(reg::T1, reg::T0, 0x10); // D8_MADR
        h.addiu(reg::T1, reg::ZERO, 2);
        h.sw(reg::T1, reg::T0, 0x20); // D8_QWC = 2
        h.sw(reg::ZERO, reg::T0, 0x80); // D8_SADR = 0
        h.li32(reg::T1, 0x0100); // D8_CHCR.STR = 1 (normal mode)
        h.sw(reg::T1, reg::T0, 0x00);
        // Poll D8_CHCR.STR until DMA finishes writing EE user RAM.
        let wait_dma = h.here();
        h.lw(reg::T2, reg::T0, 0x00);
        h.andi(reg::T2, reg::T2, 0x0100);
        h.bne(reg::T2, reg::ZERO, wait_dma);
        h.nop();
        h.li32(reg::V0, 0x0100_0000);
        h.eret();
        h.nop();
        let handler_bytes = h.finish();
        assert!(handler_bytes.len() <= 0x100);
        let handler_words = handler_bytes.len().div_ceil(4) as u32;

        let mut r = Assembler::new(0xBFC0_0000);
        let lbl_iop = r.new_label();
        r.mfc0(reg::K0, cop0::PRID);
        r.nop();
        r.sltiu(reg::K1, reg::K0, 0x59);
        r.bne(reg::K1, reg::ZERO, lbl_iop);
        r.nop();

        r.li32(reg::T0, 0xBFC0_0000 + HANDLER_ROM_OFF as u32);
        r.li32(reg::T1, EE_COMMON_VECTOR);
        r.li32(reg::T2, handler_words);
        let copy_loop = r.here();
        r.lw(reg::T3, reg::T0, 0);
        r.sw(reg::T3, reg::T1, 0);
        r.addiu(reg::T0, reg::T0, 4);
        r.addiu(reg::T1, reg::T1, 4);
        r.addiu(reg::T2, reg::T2, -1);
        r.bne(reg::T2, reg::ZERO, copy_loop);
        r.nop();

        r.mtc0(reg::ZERO, cop0::INDEX);
        r.li32(reg::T0, 0x0FFF << 13);
        r.mtc0(reg::T0, cop0::PAGE_MASK);
        r.mtc0(reg::ZERO, cop0::ENTRY_HI);
        r.li32(reg::T0, (3 << 3) | (1 << 2) | (1 << 1) | 1);
        r.mtc0(reg::T0, cop0::ENTRY_LO0);
        r.li32(reg::T0, ((0x0100_0000 >> 12) << 6) | (3 << 3) | (1 << 2) | (1 << 1) | 1);
        r.mtc0(reg::T0, cop0::ENTRY_LO1);
        r.sync();
        r.tlbwi();

        // Map 16 KB scratchpad (`7000_0000h..7000_3FFFh`, `EntryLo0.S = 1`) in TLB slot 1.
        r.addiu(reg::T0, reg::ZERO, 1);
        r.mtc0(reg::T0, cop0::INDEX);
        r.li32(reg::T0, 0x0003 << 13);
        r.mtc0(reg::T0, cop0::PAGE_MASK);
        r.li32(reg::T0, 0x7000_0000);
        r.mtc0(reg::T0, cop0::ENTRY_HI);
        r.li32(reg::T0, 0x8000_0007);
        r.mtc0(reg::T0, cop0::ENTRY_LO0);
        r.addiu(reg::T0, reg::ZERO, 1);
        r.mtc0(reg::T0, cop0::ENTRY_LO1);
        r.sync();
        r.tlbwi();

        r.li32(reg::T0, 0x7002_0000);
        r.mtc0(reg::T0, cop0::STATUS);
        r.sync();

        r.li32(reg::T0, 0xB000_F220);
        r.li32(reg::T1, 0x0001_0000);
        r.sw(reg::T1, reg::T0, 0);
        r.li32(reg::T2, 0xB000_F230);
        r.li32(reg::T3, SIF_SMFLG_IOP_READY);
        let wait_iop = r.here();
        r.lw(reg::T4, reg::T2, 0);
        r.and(reg::T4, reg::T4, reg::T3);
        r.beq(reg::T4, reg::ZERO, wait_iop);
        r.nop();
        r.li32(reg::T1, SIF_MSFLG_EE_READY);
        r.sw(reg::T1, reg::T0, 0);
        let ee_idle = r.here();
        r.beq(reg::ZERO, reg::ZERO, ee_idle);
        r.nop();

        r.bind(lbl_iop);
        r.li32(reg::T0, 0xBD00_0030);
        r.li32(reg::T1, 0x0007_0000);
        r.sw(reg::T1, reg::T0, 0);
        let iop_idle = r.here();
        r.beq(reg::ZERO, reg::ZERO, iop_idle);
        r.nop();

        r.pad_to_offset(HANDLER_ROM_OFF);
        let mut reset_bytes = r.finish();
        reset_bytes.extend_from_slice(&handler_bytes);
        reset_bytes.resize(0x1000, 0);
        ps2_bios::romdir::build_romdir_image(reset_bytes, Vec::new())
    }

    #[test]
    fn dirty_page_compare_matches_full_31mb_scan_including_cross_page_and_dma_writes() {
        let entry = 0x0010_0000u32;
        let mut u = Assembler::new(entry);
        u.addiu(reg::V1, reg::ZERO, 0x7F);
        u.syscall();
        let spin = u.here();
        u.beq(reg::ZERO, reg::ZERO, spin);
        u.nop();
        let elf_bytes = build_minimal_elf(entry, &u.finish());

        let mock_rom = build_dma_and_cross_page_mock_rom();
        let mut watched_full = Ps2Watched::boot_with_elf(
            Settings::default(),
            mock_rom,
            &elf_bytes,
            None,
            0x01FF_FF00,
            1_000_000,
        )
        .expect("boots DMA mock ROM");
        let mut watched_fast = watched_full.clone();

        let opts = CompareOptions {
            frames: 1,
            digits: 8,
            budget: 1,
            follow: 1,
            followed: 1,
            ..CompareOptions::default()
        };
        let full_report = forge_firmware::compare(&mut watched_full, &|_| 0, &opts);
        let fast_report = compare_ps2(&mut watched_fast, &|_| 0, &opts, None);

        assert_eq!(
            fast_report.text(),
            full_report.text(),
            "dirty-page compare output must be 100% identical to full 31 MB scan"
        );
        let first = fast_report
            .entries
            .get(&0x8000_007F)
            .and_then(|e| e.first.as_deref())
            .unwrap_or_default();
        assert!(first.contains("00200FFE 11/00"), "missing cross-page start: {first}");
        assert!(first.contains("00201000 33/00"), "missing cross-page next page: {first}");
        assert!(first.contains("00300000 EF/00"), "missing DMAC destination write: {first}");
        assert!(first.contains("00500010 77/00"), "missing distant page write: {first}");
    }

    #[test]
    fn compare_load_fw_state_matches_cold_boot_report() {
        let entry = 0x0010_0000u32;
        let mut u = Assembler::new(entry);
        u.addiu(reg::V1, reg::ZERO, 0x7F);
        u.syscall();
        let spin = u.here();
        u.beq(reg::ZERO, reg::ZERO, spin);
        u.nop();
        let elf_bytes = build_minimal_elf(entry, &u.finish());

        let mock_rom = build_bootable_mock_rom();
        let tmp = std::env::temp_dir();
        let rom_path = tmp.join(format!("ps2emu_cmp_rom_{}.bin", std::process::id()));
        let state_path = tmp.join(format!("ps2emu_cmp_fw_{}.state", std::process::id()));
        std::fs::write(&rom_path, &mock_rom).expect("write mock ROM");
        let rom_str = rom_path.to_str().expect("utf8");
        let state_str = state_path.to_str().expect("utf8");

        let cold_report = run_compare(CompareRequest {
            elf_bytes: &elf_bytes,
            disc_path: None,
            settings: Settings::default(),
            initial_sp: 0x01FF_FF00,
            firmware_path: rom_str,
            load_fw_state: None,
            save_fw_state: Some(state_str),
            frames: 1,
            detail: 0,
            only: None,
            max_calls_per_entry: Some(DEFAULT_MAX_CALLS_PER_ENTRY),
        })
        .expect("cold compare succeeds and saves fw state");
        assert!(state_path.is_file(), "pre-launch fw state must be saved");

        let warm_report = run_compare(CompareRequest {
            elf_bytes: &elf_bytes,
            disc_path: None,
            settings: Settings::default(),
            initial_sp: 0x01FF_FF00,
            firmware_path: rom_str,
            load_fw_state: Some(state_str),
            save_fw_state: None,
            frames: 1,
            detail: 0,
            only: None,
            max_calls_per_entry: Some(DEFAULT_MAX_CALLS_PER_ENTRY),
        })
        .expect("load-fw-state compare succeeds");

        let _ = std::fs::remove_file(&rom_path);
        let _ = std::fs::remove_file(&state_path);
        assert_eq!(warm_report, cold_report, "--load-fw-state report must match cold boot");
    }

    #[test]
    fn compare_max_calls_per_entry_caps_polling_loops_without_halting_execution() {
        let entry = 0x0010_0000u32;
        let mut u = Assembler::new(entry);
        // Loop 20 times invoking SYSCALL 7Fh, then store loop counter at 0020_0100h.
        u.addiu(reg::S0, reg::ZERO, 0);
        u.addiu(reg::S1, reg::ZERO, 20);
        let loop_lbl = u.here();
        u.addiu(reg::V1, reg::ZERO, 0x7F);
        u.syscall();
        u.addiu(reg::S0, reg::S0, 1);
        u.bne(reg::S0, reg::S1, loop_lbl);
        u.nop();
        u.li32(reg::T0, 0x0020_0100);
        u.sw(reg::S0, reg::T0, 0);
        let spin = u.here();
        u.beq(reg::ZERO, reg::ZERO, spin);
        u.nop();
        let elf_bytes = build_minimal_elf(entry, &u.finish());

        let mock_rom = build_bootable_mock_rom();
        let mut watched_capped = Ps2Watched::boot_with_elf(
            Settings::default(),
            mock_rom,
            &elf_bytes,
            None,
            0x01FF_FF00,
            1_000_000,
        )
        .expect("boots mock ROM");
        let mut watched_uncapped = watched_capped.clone();

        let opts = CompareOptions {
            frames: 1,
            digits: 8,
            budget: 1,
            follow: 0,
            followed: 0,
            ..CompareOptions::default()
        };
        let capped = compare_ps2(&mut watched_capped, &|_| 0, &opts, Some(5));
        let uncapped = compare_ps2(&mut watched_uncapped, &|_| 0, &opts, None);

        assert_eq!(capped.entries.get(&0x8000_007F).expect("entry").calls, 5);
        assert_eq!(uncapped.entries.get(&0x8000_007F).expect("entry").calls, 20);
        let done_count = u32::from_le_bytes(
            watched_capped.machine.bus.ram[0x0020_0100..0x0020_0104].try_into().unwrap(),
        );
        assert_eq!(done_count, 20, "all 20 iterations must still execute when capped");
    }

    #[test]
    fn boundary_diff_counts_syscalls_by_default_and_respects_no_count_syscalls() {
        let entry = 0x0010_0000u32;
        let mut u = Assembler::new(entry);
        u.addiu(reg::V1, reg::ZERO, 0x7F);
        u.syscall();
        let spin = u.here();
        u.beq(reg::ZERO, reg::ZERO, spin);
        u.nop();
        let elf_bytes = build_minimal_elf(entry, &u.finish());

        let mock_rom = build_bootable_mock_rom();
        let rom_path =
            std::env::temp_dir().join(format!("ps2emu_bdiff_cnt_test_{}.bin", std::process::id()));
        std::fs::write(&rom_path, &mock_rom).expect("write mock ROM");
        let rom_path_str = rom_path.to_str().expect("utf8");

        let default_report = run_boundary_diff(BoundaryRequest {
            elf_bytes: &elf_bytes,
            disc_path: None,
            settings: Settings::default(),
            initial_sp: 0x01FF_FF00,
            firmware_path: rom_path_str,
            frames: 1,
            boot_frames: 2,
            direct_boot: false,
            cpu_mode: CpuMode::Interpreter,
            use_vulkan: false,
            render_config: GsRenderConfig::default(),
            memcard: false,
            memcard_file: None,
            presses: &[],
            trace_syscalls: false,
            count_syscalls: true,
            detail: 16,
            load_fw_state: None,
            save_fw_state: None,
            dump_fw_frame: None,
            dump_ours_frame: None,
        })
        .expect("default count_syscalls report");
        assert!(
            default_report.contains("syscalls: matched (1 calls)")
                && default_report.contains("0x7f:1/1"),
            "expected counted syscalls in default mode:\n{default_report}"
        );

        let skipped_report = run_boundary_diff(BoundaryRequest {
            elf_bytes: &elf_bytes,
            disc_path: None,
            settings: Settings::default(),
            initial_sp: 0x01FF_FF00,
            firmware_path: rom_path_str,
            frames: 1,
            boot_frames: 2,
            direct_boot: false,
            cpu_mode: CpuMode::Interpreter,
            use_vulkan: false,
            render_config: GsRenderConfig::default(),
            memcard: false,
            memcard_file: None,
            presses: &[],
            trace_syscalls: false,
            count_syscalls: false,
            detail: 16,
            load_fw_state: None,
            save_fw_state: None,
            dump_fw_frame: None,
            dump_ours_frame: None,
        })
        .expect("skipped syscall report");
        let _ = std::fs::remove_file(&rom_path);
        assert!(
            skipped_report.contains("syscalls: skipped (--no-count-syscalls)"),
            "expected skipped note:\n{skipped_report}"
        );
    }
}
