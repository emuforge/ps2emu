//! PlayStation 2 `forge_firmware::Watched` boundary watcher for `ps2emu-dev`
//! (compiled strictly under `--features firmware`, off by default;
//! `docs/hw/bios.md`, `guides/firmware.md`).
//!
//! No dump name, hash, path, or retail byte appears in this module. Structural
//! validation checks only 4 MB size and a readable `ROMDIR` `"RESET"` entry via
//! `ps2_bios::romdir::validate_rom_structure`.

use std::borrow::Cow;
use std::sync::Arc;

use forge_firmware::{Call, Memory, Options as CompareOptions, Register, Watched, Write};
use ps2_bios::BiosBuild;
use ps2_bios::romdir::{ROM_LEN, validate_rom_structure};
use ps2_core::elf;
use ps2_core::{
    IOP_RAM_LEN, LoadedElf, Machine, MachineObserver, Settings, StepObserver, ee_status as status,
};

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
/// physical `0000_0180h`, and either completes SIF boot sync (`MSFLG & 20000h`
/// and `SMFLG & 40000h`) or reaches `max_cycles`.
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
        let sif_synced = (machine.sif.msflg & SIF_MSFLG_EE_READY) != 0
            && (machine.sif.smflg & SIF_SMFLG_IOP_READY) != 0;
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
    machine.ee.pc = loaded.entry;
    machine.ee.next_pc = loaded.entry.wrapping_add(4);
    machine.ee.in_delay_slot = false;
    machine.ee.gpr[29].set_lo_u64(u64::from(initial_sp));
    machine.ee.cop0.status &= !(status::EXL | status::ERL);
    machine.refresh_deadline();
    Ok(loaded)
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
        overlay_user_elf(&mut machine, elf_bytes, initial_sp)?;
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
