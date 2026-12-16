//! Our own BIOS: the EE kernel, the I/O processor's kernel and the `rom0:`
//! modules that games load and call (`docs/hw/bios.md`).
//!
//! It is written from public documents and from what games and test programs
//! are seen to do where they meet it, as `ATTRIBUTION.md` ("What the BIOS rests
//! on") and the harness's firmware guide say. The original is watched only at
//! its boundary with forge's `forge-firmware`, from an owner's own dump, in the
//! developer program, and never disassembled.
//!
//! `ps2-bios` builds a deterministic 4 MB ROM image from Rust source at startup
//! with no `unsafe` and no runtime allocation while emulating. It has no
//! savestate section of its own; all mutable firmware state lives in EE kernel
//! RAM (`0000_0000h`..`000F_FFFFh`) and IOP RAM (`0000_0000h`..`001F_FFFFh`),
//! which `EBUS` and `IOP ` already save.
#![forbid(unsafe_code)]

pub mod ee_kernel;
pub mod iop_boot;
pub mod iop_kernel;
pub mod iop_modules;
pub mod iop_state;
pub mod irx;
pub mod mips;
pub mod romdir;
pub mod sif_rpc;
pub mod system_cnf;

use std::sync::Arc;

use ee_kernel::{EE_KERNEL_BASE, EE_KERNEL_ENTRY, EE_SYSCALL_TABLE_ADDR, EeKernelBuild};
use mips::{Assembler, cop0, reg};
use romdir::{ENTRY_LEN, ROM_LEN, RomFile, align16, build_romdir_image};

/// Physical base address of the shared 4 MB BIOS ROM (`ps2tek`, "Memory Map").
pub const ROM_PHYS_BASE: u32 = 0x1FC0_0000;
/// KSEG1 uncached reset vector shared by EE and IOP (`ps2tek`, "BIOS Boot Process").
pub const RESET_VECTOR: u32 = 0xBFC0_0000;

/// Fixed ROM offset where our assembled EE kernel image is stored inside the
/// `EELOAD` payload so `RESET` can copy it to `8000_0000h`.
const EE_KERNEL_ROM_OFFSET: u32 = 0x0000_2000;

/// Our own 16-byte `ROMVER` string (exact retail byte semantics are not known;
/// `docs/hw/bios.md`).
const ROMVER_BYTES: &[u8; 16] = b"0100EC20261216\n\0";

/// Boot-resident IOP module script parsed by `LOADCORE` (`ps2tek`, "BIOS IOP
/// IOPBOOT", "BIOS List of IOP Modules").
const IOPBTCONF_BYTES: &[u8] = b"@800\nSYSMEM\nLOADCORE\nEXCEPMAN\nINTRMANI\nDMACMAN\nTIMEMANI\nIOMAN\nROMDRV\nMODLOAD\nSIFMAN\nSIFCMD\nLOADFILE\nFILEIO\nEESYNC\n";

/// Minimal `IOPBTCON2` reboot script (`ps2tek`, "BIOS IOP REBOOT").
const IOPBTCON2_BYTES: &[u8] = b"@800\nSYSMEM\nLOADCORE\nMODLOAD\nUDNL\n";

/// Complete build output of `ps2-bios` at startup.
#[derive(Clone, Debug)]
pub struct BiosBuild {
    /// Deterministic 4 MB ROM image shared read-only behind `Arc<[u8]>`.
    pub rom: Arc<[u8]>,
    /// Assembled EE kernel image and resolved entry addresses.
    pub ee_kernel: EeKernelBuild,
}

/// Builds our deterministic 4 MB PlayStation 2 BIOS ROM image and EE kernel
/// metadata from Rust source.
#[must_use]
pub fn build() -> BiosBuild {
    let ee_kernel = ee_kernel::build_ee_kernel();
    let kernel_words = ee_kernel.image.len().div_ceil(4) as u32;

    // Assemble `RESET` at KSEG1 `BFC0_0000h` (shared by EE and IOP;
    // `ps2tek`, "BIOS Boot Process").
    let mut a = Assembler::new(RESET_VECTOR);
    let lbl_iop_boot = a.new_label();

    // Distinguish EE (`PRId >= 0x59`) from IOP (`PRId < 0x59`).
    a.mfc0(reg::K0, cop0::PRID);
    a.nop(); // R3000A load-delay slot safety
    a.sltiu(reg::K1, reg::K0, 0x59);
    a.bne(reg::K1, reg::ZERO, lbl_iop_boot);
    a.nop();

    // EE boot path: copy EE kernel image from ROM (`BFC0_2000h`) into KSEG0
    // main RAM (`8000_0000h`), then jump to `8000_1000h`.
    a.li32(reg::T0, RESET_VECTOR + EE_KERNEL_ROM_OFFSET);
    a.li32(reg::T1, EE_KERNEL_BASE);
    a.li32(reg::T2, kernel_words);
    let copy_loop = a.here();
    a.lw(reg::T3, reg::T0, 0);
    a.sw(reg::T3, reg::T1, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.addiu(reg::T1, reg::T1, 4);
    a.addiu(reg::T2, reg::T2, -1);
    a.bne(reg::T2, reg::ZERO, copy_loop);
    a.nop();

    a.li32(reg::T0, EE_KERNEL_ENTRY);
    a.jr(reg::T0);
    a.nop();

    // IOP boot path (`PRId < 0x59`, R3000A MIPS I code): jump into `IOPBOOT`.
    a.bind(lbl_iop_boot);
    iop_boot::emit_iop_boot(&mut a);

    // Pad `RESET` to `0x1000` bytes so `ROMDIR` begins cleanly at `0x1000`.
    a.pad_to_offset(0x1000);
    let reset_bytes = a.finish();

    // Assemble IOP bootloader, boot-resident kernel/service IRXs, and on-demand
    // `rom0:` IRXs packed after `EELOAD` in `ROMDIR`.
    let iop_files = vec![
        RomFile { name: "IOPBOOT", data: iop_boot::build_iopboot() },
        RomFile { name: "SYSMEM", data: iop_kernel::build_sysmem_irx() },
        RomFile { name: "LOADCORE", data: iop_kernel::build_loadcore_irx() },
        RomFile { name: "EXCEPMAN", data: iop_kernel::build_excepman_irx() },
        RomFile { name: "INTRMANI", data: iop_kernel::build_intrmani_irx() },
        RomFile { name: "DMACMAN", data: iop_kernel::build_dmacman_irx() },
        RomFile { name: "TIMEMANI", data: iop_kernel::build_timemani_irx() },
        RomFile { name: "IOMAN", data: iop_kernel::build_ioman_irx() },
        RomFile { name: "ROMDRV", data: iop_kernel::build_romdrv_irx() },
        RomFile { name: "MODLOAD", data: iop_kernel::build_modload_irx() },
        RomFile { name: "SIFMAN", data: iop_kernel::build_sifman_irx() },
        RomFile { name: "SIFCMD", data: iop_kernel::build_sifcmd_irx() },
        RomFile { name: "LOADFILE", data: iop_kernel::build_loadfile_irx() },
        RomFile { name: "FILEIO", data: iop_kernel::build_fileio_irx() },
        RomFile { name: "EESYNC", data: iop_kernel::build_eesync_irx() },
        RomFile { name: "SIO2MAN", data: iop_modules::build_sio2man_irx() },
        RomFile { name: "PADMAN", data: iop_modules::build_padman_irx() },
        RomFile { name: "MCMAN", data: iop_modules::build_mcman_irx() },
        RomFile { name: "MCSERV", data: iop_modules::build_mcserv_irx() },
        RomFile { name: "CDVDMAN", data: iop_modules::build_cdvdman_irx() },
        RomFile { name: "CDVDFSV", data: iop_modules::build_cdvdfsv_irx() },
        RomFile { name: "LIBSD", data: iop_modules::build_libsd_irx() },
    ];

    // Compute exact `ROMPAD` size so `EELOAD` lands exactly at `EE_KERNEL_ROM_OFFSET`.
    let extra_count = 5 + iop_files.len(); // ROMVER, IOPBTCONF, IOPBTCON2, ROMPAD, EELOAD + iop_files
    let total_entries = 3 + extra_count + 1; // RESET, ROMDIR, EXTINFO + extras + terminator
    let pre_pad_end = 0x1000
        + total_entries * ENTRY_LEN
        + align16(ROMVER_BYTES.len())
        + align16(IOPBTCONF_BYTES.len())
        + align16(IOPBTCON2_BYTES.len());
    let kernel_off = EE_KERNEL_ROM_OFFSET as usize;
    assert!(
        pre_pad_end <= kernel_off,
        "ROMDIR metadata exceeded fixed EE_KERNEL_ROM_OFFSET (at 0x{pre_pad_end:X})"
    );
    let pad_len = kernel_off - pre_pad_end;

    let mut files = Vec::with_capacity(extra_count);
    files.push(RomFile { name: "ROMVER", data: ROMVER_BYTES.to_vec() });
    files.push(RomFile { name: "IOPBTCONF", data: IOPBTCONF_BYTES.to_vec() });
    files.push(RomFile { name: "IOPBTCON2", data: IOPBTCON2_BYTES.to_vec() });
    files.push(RomFile { name: "ROMPAD", data: vec![0u8; pad_len] });
    files.push(RomFile { name: "EELOAD", data: ee_kernel.image.clone() });
    files.extend(iop_files);

    let rom = build_romdir_image(reset_bytes, files);
    let (_, entries) = romdir::parse_romdir(&rom).expect("built ROMDIR parses");
    let eeload = entries.iter().find(|e| e.name == "EELOAD").expect("EELOAD entry present");
    assert_eq!(
        eeload.offset, kernel_off,
        "EELOAD must sit exactly at EE_KERNEL_ROM_OFFSET (0x{kernel_off:X})"
    );
    assert_eq!(rom.len(), ROM_LEN);

    BiosBuild { rom: Arc::from(rom), ee_kernel }
}

/// Builds and returns just the read-only 4 MB BIOS ROM image.
#[must_use]
pub fn build_rom() -> Arc<[u8]> {
    build().rom
}

/// Overlays our assembled EE kernel code, exception vectors, and 256-entry
/// syscall pointer table onto EE main RAM (`0000_0000h`..`000F_FFFFh`),
/// preserving any physical byte ranges in `preserve_ranges` (such as game
/// kernel patches at `0007_6000h` and `0008_2000h`; `docs/hw/bios.md`).
///
/// Used by `apps/ps2emu-dev --features firmware` (`Watched::use_ours`) and by
/// ELF sideload tests that want our EE kernel vectors ready at entry.
pub fn overlay_ee_kernel(ee_ram: &mut [u8], build: &BiosBuild, preserve_ranges: &[(u32, u32)]) {
    let is_preserved = |phys: u32| -> bool {
        preserve_ranges.iter().any(|&(start, end)| phys >= start && phys < end)
    };

    // 1. Copy kernel vectors & code (`0000_0000h`..).
    for (idx, &byte) in build.ee_kernel.image.iter().enumerate() {
        let phys = idx as u32;
        if idx < ee_ram.len() && !is_preserved(phys) {
            ee_ram[idx] = byte;
        }
    }

    // 2. Write the 256-entry syscall table at `0001_0000h`..`0001_0400h`.
    let table_phys = (EE_SYSCALL_TABLE_ADDR - EE_KERNEL_BASE) as usize;
    for (i, &entry_addr) in build.ee_kernel.syscall_table.iter().enumerate() {
        let base = table_phys + i * 4;
        let bytes = entry_addr.to_le_bytes();
        for (j, &b) in bytes.iter().enumerate() {
            let phys = (base + j) as u32;
            if base + j < ee_ram.len() && !is_preserved(phys) {
                ee_ram[base + j] = b;
            }
        }
    }

    // 3. Initialize our kernel data block (`0001_1000h`..`0001_102Ch`) to boot
    //    defaults so swapped-in `ps2-bios` handlers do not observe unrelated
    //    bytes from another firmware's kernel RAM.
    let data_phys = (ee_kernel::EE_KERNEL_DATA_ADDR - EE_KERNEL_BASE) as usize;
    let default_words: [u32; 11] = [0, 0, 0x01FF_0000, 0x01FF_0000, 0, 0, 0, 0, 1, 1, 0];
    for (i, &word) in default_words.iter().enumerate() {
        let base = data_phys + i * 4;
        for (j, &b) in word.to_le_bytes().iter().enumerate() {
            let phys = (base + j) as u32;
            if base + j < ee_ram.len() && !is_preserved(phys) {
                ee_ram[base + j] = b;
            }
        }
    }

    // 4. Install `EENULL` idle stub at `0008_1FC0h` (assembled via `Assembler`)
    //    if not preserved.
    let null_phys = ee_kernel::EE_NULL_PHYS as usize;
    let null_bytes = ee_kernel::assemble_ee_null();
    for (j, &b) in null_bytes.iter().enumerate() {
        let phys = (null_phys + j) as u32;
        if null_phys + j < ee_ram.len() && !is_preserved(phys) {
            ee_ram[null_phys + j] = b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_valid_deterministic_4mb_rom_with_stage2_irx_entries() {
        let a = build();
        let b = build();
        assert_eq!(a.rom.len(), ROM_LEN);
        assert_eq!(a.rom, b.rom, "ROM build must be deterministic");
        let summary = romdir::validate_rom_structure(&a.rom).expect("valid ROMDIR");
        assert!(summary.entry_count >= 28);

        let (_, entries) = romdir::parse_romdir(&a.rom).expect("ROMDIR parses");
        let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        for required in [
            "RESET",
            "ROMDIR",
            "EXTINFO",
            "ROMVER",
            "IOPBTCONF",
            "IOPBTCON2",
            "EELOAD",
            "IOPBOOT",
            "SYSMEM",
            "LOADCORE",
            "EXCEPMAN",
            "INTRMANI",
            "DMACMAN",
            "TIMEMANI",
            "IOMAN",
            "ROMDRV",
            "MODLOAD",
            "SIFMAN",
            "SIFCMD",
            "LOADFILE",
            "FILEIO",
            "EESYNC",
            "SIO2MAN",
            "PADMAN",
            "MCMAN",
            "MCSERV",
            "CDVDMAN",
            "CDVDFSV",
            "LIBSD",
        ] {
            assert!(names.contains(&required), "missing ROMDIR entry `{required}`");
        }

        // Verify every ELF32 IRX entry relocates cleanly at a 256-byte-aligned base.
        for irx_name in [
            "SYSMEM", "LOADCORE", "EXCEPMAN", "INTRMANI", "DMACMAN", "TIMEMANI", "IOMAN", "ROMDRV",
            "MODLOAD", "SIFMAN", "SIFCMD", "LOADFILE", "FILEIO", "EESYNC", "SIO2MAN", "PADMAN",
            "MCMAN", "MCSERV", "CDVDMAN", "CDVDFSV", "LIBSD",
        ] {
            let entry = entries.iter().find(|e| e.name == irx_name).unwrap();
            let slice = &a.rom[entry.offset..entry.offset + entry.file_size as usize];
            let rel = irx::relocate_irx_elf(slice, 0x0001_0000)
                .unwrap_or_else(|e| panic!("IRX `{irx_name}` failed to relocate: {e:?}"));
            assert!(!rel.image.is_empty(), "IRX `{irx_name}` must have non-empty image");
        }
    }

    #[test]
    fn overlay_preserves_game_patch_regions() {
        let bios = build();
        let mut ram = vec![0u8; 0x0010_0000];
        ram[0x0007_6000] = 0xAB;
        ram[0x0008_2000] = 0xCD;
        ram[0x0001_01D0] = 0x55; // custom syscall 74h slot

        overlay_ee_kernel(
            &mut ram,
            &bios,
            &[(0x0007_6000, 0x0008_0000), (0x0008_2000, 0x0008_3000), (0x0001_01D0, 0x0001_01D4)],
        );

        assert_eq!(ram[0x0007_6000], 0xAB);
        assert_eq!(ram[0x0008_2000], 0xCD);
        assert_eq!(ram[0x0001_01D0], 0x55);
        // Syscall 7Fh slot (`0x0001_01FC`) was populated.
        let sys7f = u32::from_le_bytes([
            ram[0x0001_01FC],
            ram[0x0001_01FD],
            ram[0x0001_01FE],
            ram[0x0001_01FF],
        ]);
        assert_eq!(sys7f, bios.ee_kernel.syscall_table[0x7F]);
    }
}
