//! PlayStation 2 `forge_firmware::Watched` boundary watcher for `ps2emu-dev`
//! (compiled strictly under `--features firmware`, off by default;
//! `docs/hw/bios.md`, `guides/firmware.md`).
//!
//! No dump name, hash, path, or retail byte appears in this module. Structural
//! validation checks only 4 MB size and a readable `ROMDIR` `"RESET"` entry via
//! `ps2_bios::romdir::validate_rom_structure`.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use forge_disc::Disc;
use forge_firmware::{Call, Memory, Options as CompareOptions, Register, Watched, Write};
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

/// Per-step observer capturing EE/IOP firmware data reads, EE I/O port writes,
/// and game-written EE kernel patch ranges.
struct StepCapture<'a> {
    from_firmware: bool,
    recording_reads: bool,
    recording_writes: bool,
    ee_reads: &'a mut Vec<u32>,
    iop_reads: &'a mut Vec<u32>,
    writes: &'a mut Vec<Write>,
    total_writes: &'a mut usize,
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
        elf::load_into_ram(elf_bytes, &mut machine.bus.ram).map_err(|e| format!("refused: {e}"))?;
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
        elf::load_into_ram(elf_bytes, &mut machine.bus.ram).map_err(|e| format!("refused: {e}"))?;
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
        }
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
            ee_reads: &mut self.ee_reads,
            iop_reads: &mut self.iop_reads,
            writes: &mut self.writes,
            total_writes: &mut self.total_writes,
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

/// Parameters for [`run_compare`].
pub struct CompareRequest<'a> {
    pub elf_bytes: &'a [u8],
    pub disc: Option<forge_disc::Disc>,
    pub settings: Settings,
    pub initial_sp: u32,
    pub firmware_path: &'a str,
    pub frames: usize,
    pub detail: usize,
    pub only: Option<u32>,
}

/// Boots an owner's local 4 MB BIOS ROM dump at `request.firmware_path` from
/// `BFC0_0000h`, overlays `request.elf_bytes` into EE user RAM (`>= 0010_0000h`),
/// and runs `forge_firmware::compare` for `request.frames` frames.
///
/// # Errors
/// Returns an error if the ELF is refused, the ROM file cannot be read or fails
/// structural validation, or the ROM fails to install its EE vector within the
/// boot budget.
pub fn run_compare(request: CompareRequest<'_>) -> Result<String, String> {
    let rom_bytes = std::fs::read(request.firmware_path)
        .map_err(|e| format!("{}: {e}", request.firmware_path))?;
    let mut watched = Ps2Watched::boot_with_elf(
        request.settings,
        rom_bytes,
        request.elf_bytes,
        request.disc,
        request.initial_sp,
        DEFAULT_BOOT_BUDGET_CYCLES,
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
    let report = forge_firmware::compare(&mut watched, &|_| 0, &options);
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
    has_presses: bool,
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
    let _ = has_presses;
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
                    if exc_code == 8 && log.syscalls.len() < MAX_BOUNDARY_EVENTS {
                        let idx = log.syscalls.len();
                        log.syscalls.push(SyscallEvent {
                            frame: f,
                            from: prev_pc,
                            v1: machine.ee.gpr[3].lo_u32() as i32,
                            a0: machine.ee.gpr[4].lo_u32(),
                            a1: machine.ee.gpr[5].lo_u32(),
                            a2: machine.ee.gpr[6].lo_u32(),
                            a3: machine.ee.gpr[7].lo_u32(),
                            ret_v0: None,
                        });
                        pending_syscall_idx = Some(idx);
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

fn format_boundary_diff(fw: &BoundaryLog, ours: &BoundaryLog, detail: usize) -> String {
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
                fw.syscalls.len(),
                ours.syscalls.len(),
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
        None if fw.syscalls.len() != ours.syscalls.len() => {
            let _ = writeln!(
                out,
                "  syscalls: prefix matched {sc_min}, counts differ (fw={} ours={})",
                fw.syscalls.len(),
                ours.syscalls.len()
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
            let _ = writeln!(out, "  syscalls: matched ({} calls)", fw.syscalls.len());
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

    let has_presses = !request.presses.is_empty();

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
        has_presses,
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
        has_presses,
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
        &mut ours_log,
    );
    if let Some(path) = request.dump_ours_frame {
        write_jpeg_frame(&mut ours_machine, path)?;
    }

    Ok(format_boundary_diff(&fw_log, &ours_log, request.detail))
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
}
