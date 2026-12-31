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
pub mod ee_threads;
pub mod iop_boot;
pub mod iop_kernel;
pub mod iop_mc;
pub mod iop_modules;
pub mod iop_state;
pub mod iop_sysclib;
pub mod iop_threadman;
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
///
/// Includes `SYSCLIB`, `THREADMAN`, `VBLANK`, `STDIO`, `CDVDMAN`, and
/// `CDVDFSV` as boot-resident services in strict dependency order so every
/// boot module resolves its imports immediately (`docs/hw/bios.md`).
const IOPBTCONF_BYTES: &[u8] = b"@800\nSYSMEM\nLOADCORE\nEXCEPMAN\nINTRMANI\nDMACMAN\nTIMEMANI\nSYSCLIB\nTHREADMAN\nVBLANK\nIOMAN\nROMDRV\nSTDIO\nCDVDMAN\nMODLOAD\nSECRMAN\nSIFMAN\nSIFCMD\nLOADFILE\nFILEIO\nCDVDFSV\nNETSTUB\nEESYNC\n";

/// `IOPBTCON2` reboot script (`ps2tek`, "BIOS IOP REBOOT", "BIOS IOP IOPBOOT").
const IOPBTCON2_BYTES: &[u8] =
    b"@800\nSYSMEM\nLOADCORE\nEXCEPMAN\nINTRMANI\nDMACMAN\nCDVDMAN\nMODLOAD\nUDNL\n";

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
        RomFile { name: "SYSCLIB", data: iop_sysclib::build_sysclib_irx() },
        RomFile { name: "THREADMAN", data: iop_threadman::build_threadman_irx() },
        RomFile { name: "VBLANK", data: iop_threadman::build_vblank_irx() },
        RomFile { name: "IOMAN", data: iop_kernel::build_ioman_irx() },
        RomFile { name: "ROMDRV", data: iop_kernel::build_romdrv_irx() },
        RomFile { name: "STDIO", data: iop_sysclib::build_stdio_irx() },
        RomFile { name: "MODLOAD", data: iop_kernel::build_modload_irx() },
        RomFile { name: "SECRMAN", data: iop_kernel::build_secrman_irx() },
        RomFile { name: "UDNL", data: iop_kernel::build_udnl_irx() },
        RomFile { name: "SIFMAN", data: iop_kernel::build_sifman_irx() },
        RomFile { name: "SIFCMD", data: iop_kernel::build_sifcmd_irx() },
        RomFile { name: "LOADFILE", data: iop_kernel::build_loadfile_irx() },
        RomFile { name: "FILEIO", data: iop_kernel::build_fileio_irx() },
        RomFile { name: "NETSTUB", data: iop_kernel::build_netstubs_irx() },
        RomFile { name: "EESYNC", data: iop_kernel::build_eesync_irx() },
        RomFile { name: "SIO2MAN", data: iop_modules::build_sio2man_irx() },
        RomFile { name: "PADMAN", data: iop_modules::build_padman_irx() },
        RomFile { name: "MCMAN", data: iop_mc::build_mcman_irx() },
        RomFile { name: "MCSERV", data: iop_mc::build_mcserv_irx() },
        RomFile { name: "CDVDMAN", data: iop_modules::build_cdvdman_irx() },
        RomFile { name: "CDVDFSV", data: iop_modules::build_cdvdfsv_irx() },
        RomFile { name: "LIBSD", data: iop_modules::build_libsd_irx() },
        RomFile { name: "SDRDRV", data: iop_modules::build_sdrdrv_irx() },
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

    // Helper closures honoring `preserve_ranges` byte-by-byte.
    let write_word = |ram: &mut [u8], phys_base: u32, word: u32| {
        let base = phys_base as usize;
        for (j, &b) in word.to_le_bytes().iter().enumerate() {
            let phys = phys_base + j as u32;
            if base + j < ram.len() && !is_preserved(phys) {
                ram[base + j] = b;
            }
        }
    };
    let fill_words = |ram: &mut [u8], phys_start: u32, count: usize, word: u32| {
        for i in 0..count {
            write_word(ram, phys_start + (i as u32) * 4, word);
        }
    };

    // 3. Initialize kernel scalar variables (`0001_1000h..0001_1043h`) and
    //    32 software SIF register slots (`0001_1100h..0001_117Fh`).
    let data_phys = ee_kernel::EE_KERNEL_DATA_ADDR - EE_KERNEL_BASE;
    let default_words: [u32; 17] = [
        0,           // saved_user_sp
        0,           // neg_saved_ra
        0x01FF_0000, // main_stack_base
        0x01FF_0000, // heap_end
        0,           // gs_imr_lo
        0,           // gs_imr_hi
        0,           // vsync_flag_ptr
        0,           // vsync_csr_ptr
        1,           // boot_done
        1,           // sif_dma_id
        0,           // sif_last_id
        1,           // cur_tid (main thread = 1)
        0,           // need_resched
        1,           // next_handler_id
        0,           // irq_resched
        0,           // irq_depth
        0,           // config_word (syscalls 4Ah/4Bh)
    ];
    for (i, &word) in default_words.iter().enumerate() {
        write_word(ee_ram, data_phys + (i as u32) * 4, word);
    }
    fill_words(ee_ram, ee_kernel::EE_SIF_SREG_ADDR - EE_KERNEL_BASE, 32, 0);

    // 4. Initialize Stage 3 TCB table (`0002_0000h..0002_7FFFh`): zero all 256
    //    entries, then seed `tid = 0` (`EENULL`) and `tid = 1` (main thread).
    let tcb_phys = ee_threads::EE_TCB_TABLE_ADDR - EE_KERNEL_BASE;
    fill_words(
        ee_ram,
        tcb_phys,
        ((ee_threads::EE_MAX_THREADS * ee_threads::EE_TCB_SIZE) / 4) as usize,
        0,
    );
    let null_kseg0 = EE_KERNEL_BASE | ee_kernel::EE_NULL_PHYS;
    // TCB 0 (`EENULL`)
    write_word(ee_ram, tcb_phys + ee_threads::TCB_PREV as u32, u32::MAX);
    write_word(ee_ram, tcb_phys + ee_threads::TCB_NEXT as u32, u32::MAX);
    write_word(ee_ram, tcb_phys + ee_threads::TCB_STATUS as u32, ee_threads::THS_READY);
    write_word(ee_ram, tcb_phys + ee_threads::TCB_FUNC as u32, null_kseg0);
    write_word(ee_ram, tcb_phys + ee_threads::TCB_ENTRY_FUNC as u32, null_kseg0);
    write_word(ee_ram, tcb_phys + ee_threads::TCB_CUR_PRIO as u32, 128);
    write_word(ee_ram, tcb_phys + ee_threads::TCB_INIT_PRIO as u32, 128);
    write_word(ee_ram, tcb_phys + ee_threads::TCB_SEMA_ID as u32, u32::MAX);
    // TCB 1 (main thread)
    let tcb1_phys = tcb_phys + ee_threads::EE_TCB_SIZE;
    write_word(ee_ram, tcb1_phys + ee_threads::TCB_PREV as u32, u32::MAX);
    write_word(ee_ram, tcb1_phys + ee_threads::TCB_NEXT as u32, u32::MAX);
    write_word(ee_ram, tcb1_phys + ee_threads::TCB_STATUS as u32, ee_threads::THS_RUN);
    write_word(ee_ram, tcb1_phys + ee_threads::TCB_SEMA_ID as u32, u32::MAX);
    write_word(ee_ram, tcb1_phys + ee_threads::TCB_INIT_STACK as u32, 0x01FF_0000);
    write_word(ee_ram, tcb1_phys + ee_threads::TCB_HEAP_BASE as u32, 0x01FF_0000);
    write_word(ee_ram, tcb1_phys + ee_threads::TCB_STACK_SIZE as u32, 0x0001_0000);

    // 5. Initialize 128 per-priority ready queues (`0002_8000h..0002_83FFh`) to `-1`.
    fill_words(
        ee_ram,
        ee_threads::EE_READY_QUEUE_ADDR - EE_KERNEL_BASE,
        (ee_threads::EE_PRIORITY_COUNT * 2) as usize,
        u32::MAX,
    );

    // 6. Zero 256 semaphores (`0003_0000h..0003_3FFFh`).
    fill_words(
        ee_ram,
        ee_threads::EE_SEMA_TABLE_ADDR - EE_KERNEL_BASE,
        ((ee_threads::EE_MAX_SEMAS * ee_threads::EE_SEMA_SIZE) / 4) as usize,
        0,
    );

    // 7. Zero INTC/DMAC handler tables (`0003_4000h..0003_583Fh`) and set all
    //    16 INTC cause heads and 16 DMAC channel heads to `-1`.
    let hdl_phys = ee_threads::EE_HANDLER_TABLE_ADDR - EE_KERNEL_BASE;
    let hdl_end = (ee_threads::EE_DMAC_NODES_ADDR
        + ee_threads::EE_HANDLER_NODE_COUNT * ee_threads::EE_HANDLER_NODE_SIZE)
        - EE_KERNEL_BASE;
    fill_words(ee_ram, hdl_phys, ((hdl_end - hdl_phys) / 4) as usize, 0);
    fill_words(
        ee_ram,
        ee_threads::EE_INTC_HEADS_ADDR - EE_KERNEL_BASE,
        ee_threads::EE_HANDLER_CAUSE_COUNT as usize,
        u32::MAX,
    );
    fill_words(
        ee_ram,
        ee_threads::EE_DMAC_HEADS_ADDR - EE_KERNEL_BASE,
        ee_threads::EE_HANDLER_CAUSE_COUNT as usize,
        u32::MAX,
    );

    // 8. Install `EENULL` idle stub at `0008_1FC0h` (assembled via `Assembler`)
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
            "SYSCLIB",
            "THREADMAN",
            "VBLANK",
            "IOMAN",
            "ROMDRV",
            "STDIO",
            "MODLOAD",
            "SECRMAN",
            "UDNL",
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
            "SDRDRV",
        ] {
            assert!(names.contains(&required), "missing ROMDIR entry `{required}`");
        }

        // Verify every ELF32 IRX entry relocates cleanly at a 256-byte-aligned base.
        for irx_name in [
            "SYSMEM",
            "LOADCORE",
            "EXCEPMAN",
            "INTRMANI",
            "DMACMAN",
            "TIMEMANI",
            "SYSCLIB",
            "THREADMAN",
            "VBLANK",
            "IOMAN",
            "ROMDRV",
            "STDIO",
            "MODLOAD",
            "SECRMAN",
            "UDNL",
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
            "SDRDRV",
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
        ram[0x0001_1040] = 0x77; // config word overwritten with 0 by overlay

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

        // Verify Stage 3 tables initialized by `overlay_ee_kernel`:
        // `cur_tid == 1`, TCB 1 status == THS_RUN, ready queue 0 head == -1,
        // INTC cause 0 head == -1, DMAC channel 0 head == -1.
        let rd32 =
            |off: usize| u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
        assert_eq!(rd32(0x0001_102C), 1);
        assert_eq!(rd32(0x0001_1040), 0);
        assert_eq!(rd32(0x0002_0088), ee_threads::THS_RUN);
        assert_eq!(rd32(0x0002_8000), u32::MAX);
        assert_eq!(rd32(0x0003_4000), u32::MAX);
        assert_eq!(rd32(0x0003_5000), u32::MAX);
    }

    #[test]
    fn stage3_syscalls_populated_and_kernel_fits_64kb() {
        let bios = build();
        assert!(
            bios.ee_kernel.image.len() <= 0x1_0000,
            "EE kernel exceeded 64 KB: 0x{:X}",
            bios.ee_kernel.image.len()
        );

        let table = &bios.ee_kernel.syscall_table;
        // Slot `0x55` is unimplemented and serves as the `lbl_unimpl` sentinel.
        let unimpl = table[0x55];
        for &slot in &[
            0x10usize, 0x11, 0x12, 0x13, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x29, 0x2A,
            0x2B, 0x2C, 0x2D, 0x2E, 0x2F, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38,
            0x39, 0x3A, 0x3C, 0x3D, 0x3E, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
            0x4A, 0x4B, 0x79, 0x7A,
        ] {
            assert_ne!(table[slot], unimpl, "Stage 3 syscall slot 0x{slot:02X} must be populated");
            assert!(
                table[slot] >= EE_KERNEL_BASE && table[slot] < EE_SYSCALL_TABLE_ADDR,
                "Stage 3 syscall 0x{slot:02X} target 0x{:08X} out of kernel range",
                table[slot]
            );
        }

        // ELF-installed or not-yet-observed syscalls remain unimplemented.
        for &slot in &[0x56usize, 0x5A, 0x5B, 0x82] {
            assert_eq!(table[slot], unimpl, "Syscall slot 0x{slot:02X} must remain unimplemented");
        }
    }

    #[test]
    fn boot_tlb_layout_survives_index_0_and_index_1_overwrites() {
        assert_eq!(ee_kernel::EE_BOOT_TLB_SCRATCHPAD_INDEX, 0);
        assert_eq!(ee_kernel::EE_BOOT_TLB_CACHED_RAM_INDEX, 34);
        assert_eq!(ee_kernel::EE_BOOT_TLB_WIRED, 47);

        #[derive(Clone, Copy)]
        struct Slot {
            mask12: u32,
            vpn2: u32,
            lo0: u32,
            lo1: u32,
        }

        // Seed 48 slots with unreachable `kseg0` VPN2s, matching EE boot clear.
        let mut tlb = [Slot { mask12: 0, vpn2: 0, lo0: 0, lo1: 0 }; 48];
        for (i, slot) in tlb.iter_mut().enumerate() {
            slot.vpn2 = (0x8000_0000u32 >> 13) + i as u32;
        }

        let mut used = [false; 48];
        for &(idx, mask12, vpn2_addr, lo0, lo1) in &ee_kernel::EE_BOOT_TLB_ENTRIES {
            let i = idx as usize;
            assert!(i < 48, "boot TLB index {idx} out of range");
            assert!(
                idx < ee_kernel::EE_BOOT_TLB_WIRED,
                "boot TLB index {idx} must be protected below Wired"
            );
            assert!(!used[i], "duplicate boot TLB index {idx}");
            assert!(
                idx == 0 || idx >= ee_kernel::EE_BOOT_TLB_CACHED_RAM_INDEX,
                "boot TLB index {idx} must not occupy reserved indices 1..34"
            );
            used[i] = true;
            tlb[i] = Slot { mask12, vpn2: (vpn2_addr >> 13) & !mask12, lo0, lo1 };
        }

        // Simulate both observed `ps2autotests` shutdown `InitTLB` `SYSCALL 56h`
        // overwrites at index 0 (Scratchpad) and index 1 (`FFFF_8000h`).
        tlb[0] = Slot { mask12: 0, vpn2: 0x7000_0000u32 >> 13, lo0: 0x8000_0007, lo1: 0 };
        tlb[1] =
            Slot { mask12: 0x003, vpn2: (0xFFFF_8000u32 >> 13) & !0x003, lo0: 0x1E1F, lo1: 0x1F1F };

        let lookup = |vaddr: u32| -> Option<(usize, u32)> {
            let va_vpn2 = vaddr >> 13;
            for (i, slot) in tlb.iter().enumerate() {
                if (va_vpn2 & !slot.mask12) == slot.vpn2 {
                    let page_shift = 12 + slot.mask12.count_ones();
                    let odd = ((vaddr >> page_shift) & 1) != 0;
                    let lo = if odd { slot.lo1 } else { slot.lo0 };
                    return Some((i, lo));
                }
            }
            None
        };

        // Scratchpad at index 0 (`EntryLo0.S = 1`, `V = 1`) and `FFFF_8000h` at index 1.
        let (sp_idx, sp_lo) = lookup(0x7000_0000).expect("scratchpad mapped");
        assert_eq!(sp_idx, 0);
        assert_ne!(sp_lo & (1 << 31), 0);
        assert_ne!(sp_lo & 0x2, 0);

        let (k3_idx, k3_lo) = lookup(0xFFFF_8000).expect("kseg3 FFFF_8000h mapped");
        assert_eq!(k3_idx, 1);
        assert_eq!((k3_lo >> 6) & 0xF_FFFF, 0x78);

        // Cached main RAM, uncached main RAM, UCA, I/O, GS, IOP, and ROM survive intact.
        for (vaddr, expected_idx) in [
            (0x0010_0000u32, 34usize),
            (0x01FF_FF00, 34),
            (0x2010_0000, 35),
            (0x3010_0000, 36),
            (0x31FF_FFF0, 42),
            (0x1000_F000, 43),
            (0x1200_1000, 44),
            (0x1C00_0000, 45),
            (0x1FC0_0000, 46),
        ] {
            let (hit_idx, lo) = lookup(vaddr).unwrap_or_else(|| panic!("0x{vaddr:08X} unmapped"));
            assert_eq!(hit_idx, expected_idx, "0x{vaddr:08X} hit wrong TLB index");
            assert_ne!(lo & 0x2, 0, "0x{vaddr:08X} must have Valid bit set");
        }
        // `3000_0000h` (first 1 MB of UCA) remains invalid (`V = 0`).
        let (uca0_idx, uca0_lo) = lookup(0x3000_0000).expect("3000_0000h matches UCA entry");
        assert_eq!(uca0_idx, 36);
        assert_eq!(uca0_lo & 0x2, 0);
    }

    #[test]
    fn ee_kernel_p1_irq_return_check_and_thread_status_fields_present() {
        let bios = build();
        let bytes = &bios.ee_kernel.image;
        let words: Vec<u32> =
            bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();

        // Both INTC (`INT0`) and DMAC (`INT1`) chains sign-extend `$v0` (`sll $v0, $v0, 0`)
        // and stop only on negative return (`bltz $v0, target`).
        let neg_stop_pairs = words
            .windows(2)
            .filter(|w| w[0] == 0x0002_1000 && (w[1] & 0xFFFF_0000) == 0x0440_0000)
            .count();
        assert_eq!(neg_stop_pairs, 2, "expected INTC and DMAC negative-return chain stop checks");

        // `ReferThreadStatus` (`30h`) writes `wait_type` (`0x24`), `sema_id` (`0x28`),
        // and `wakeup_count` (`0x2C`) via `sw $t3, off($a1)`.
        assert!(words.contains(&0xACAB_0024), "missing ReferThreadStatus wait_type store");
        assert!(words.contains(&0xACAB_0028), "missing ReferThreadStatus sema_id store");
        assert!(words.contains(&0xACAB_002C), "missing ReferThreadStatus wakeup_count store");
    }

    #[test]
    fn sifcmd_exports_17h_and_fileio_links_ioman_write_and_get_other_data() {
        let mut ram = vec![0u8; iop_state::IOP_RAM_SIZE as usize];
        let rd32 =
            |buf: &[u8], off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let find_magic = |buf: &[u8], base: u32, magic: u32| -> Vec<u32> {
            (0..buf.len().saturating_sub(20))
                .step_by(4)
                .filter(|&off| rd32(buf, off) == magic)
                .map(|off| base + off as u32)
                .collect()
        };

        let ioman = irx::relocate_irx_elf(&iop_kernel::build_ioman_irx(), 0x0001_0000)
            .expect("IOMAN relocates");
        let sifman = irx::relocate_irx_elf(&iop_kernel::build_sifman_irx(), 0x0001_8000)
            .expect("SIFMAN relocates");
        let sifcmd = irx::relocate_irx_elf(&iop_kernel::build_sifcmd_irx(), 0x0002_0000)
            .expect("SIFCMD relocates");
        let fileio = irx::relocate_irx_elf(&iop_kernel::build_fileio_irx(), 0x0003_0000)
            .expect("FILEIO relocates");

        ram[0x0001_0000..0x0001_0000 + ioman.image.len()].copy_from_slice(&ioman.image);
        ram[0x0001_8000..0x0001_8000 + sifman.image.len()].copy_from_slice(&sifman.image);
        ram[0x0002_0000..0x0002_0000 + sifcmd.image.len()].copy_from_slice(&sifcmd.image);
        ram[0x0003_0000..0x0003_0000 + fileio.image.len()].copy_from_slice(&fileio.image);

        let ioman_exps = find_magic(&ioman.image, ioman.load_base, irx::EXPORT_MAGIC);
        let sifman_exps = find_magic(&sifman.image, sifman.load_base, irx::EXPORT_MAGIC);
        let sifcmd_exps = find_magic(&sifcmd.image, sifcmd.load_base, irx::EXPORT_MAGIC);
        assert_eq!(ioman_exps.len(), 1);
        assert_eq!(sifman_exps.len(), 1);
        assert_eq!(sifcmd_exps.len(), 1);

        // Verify SIFCMD export 0x17 (`sceSifGetOtherData`) is distinct from an
        // unpopulated sparse stub slot (`0x16`) and sits inside SIFCMD's image.
        let sc_exp_off = sifcmd_exps[0] as usize;
        let slot_16 = rd32(&ram, sc_exp_off + 20 + 0x16 * 4);
        let slot_17 = rd32(&ram, sc_exp_off + 20 + 0x17 * 4);
        let slot_18 = rd32(&ram, sc_exp_off + 20 + 0x18 * 4);
        assert_ne!(slot_17, 0);
        assert_ne!(slot_17, slot_16, "SIFCMD export 0x17 must not be the default stub");
        assert!(
            slot_17 >= sifcmd.load_base && slot_17 < sifcmd.load_base + sifcmd.image.len() as u32
        );
        assert_ne!(slot_18, 0);

        // Verify FILEIO links 5 IOMAN imports (`04h..=08h`), 1 SIFMAN (`07h`),
        // and 3 SIFCMD imports (`0Ch`, `11h`, `17h`).
        let mut linker = irx::LoadCoreLinker::default();
        assert!(linker.register_export(&mut ram, ioman_exps[0]));
        assert!(linker.register_export(&mut ram, sifman_exps[0]));
        assert!(linker.register_export(&mut ram, sifcmd_exps[0]));

        let fio_imps = find_magic(&fileio.image, fileio.load_base, irx::IMPORT_MAGIC);
        let mut total_patched = 0usize;
        for imp in fio_imps {
            total_patched += linker.link_import(&mut ram, imp);
        }
        assert_eq!(total_patched, 9, "FILEIO must link 5 IOMAN + 1 SIFMAN + 3 SIFCMD stubs");
    }

    #[test]
    fn priority1_iop_exports_relocate_and_expose_secrman_modload_loadcore_sifcmd_thbase_and_cdvdman_slots()
     {
        let mut ram = vec![0u8; iop_state::IOP_RAM_SIZE as usize];
        let rd32 =
            |buf: &[u8], off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let find_magic = |buf: &[u8], base: u32, magic: u32| -> Vec<u32> {
            (0..buf.len().saturating_sub(20))
                .step_by(4)
                .filter(|&off| rd32(buf, off) == magic)
                .map(|off| base + off as u32)
                .collect()
        };

        let modules: [(&str, u32, Vec<u8>); 7] = [
            ("LOADCORE", 0x0001_0000, iop_kernel::build_loadcore_irx()),
            ("DMACMAN", 0x0001_4000, iop_kernel::build_dmacman_irx()),
            ("MODLOAD", 0x0001_8000, iop_kernel::build_modload_irx()),
            ("SECRMAN", 0x0002_0000, iop_kernel::build_secrman_irx()),
            ("SIFCMD", 0x0002_4000, iop_kernel::build_sifcmd_irx()),
            ("THREADMAN", 0x0002_C000, iop_threadman::build_threadman_irx()),
            ("CDVDMAN", 0x0003_8000, iop_modules::build_cdvdman_irx()),
        ];

        let mut linker = irx::LoadCoreLinker::default();
        for (name, base, elf) in &modules {
            let rel = irx::relocate_irx_elf(elf, *base)
                .unwrap_or_else(|e| panic!("{name} relocate failed: {e:?}"));
            let b = *base as usize;
            ram[b..b + rel.image.len()].copy_from_slice(&rel.image);
            for exp in find_magic(&rel.image, *base, irx::EXPORT_MAGIC) {
                assert!(linker.register_export(&mut ram, exp), "{name} export failed");
            }
        }

        let check_slots = |lib: &str, ver: u32, slots: &[usize]| {
            let tbl = *linker
                .exports
                .iter()
                .find(|&&e| {
                    let s = &ram[e as usize + 12..e as usize + 20];
                    let end = s.iter().position(|&b| b == 0).unwrap_or(8);
                    &s[..end] == lib.as_bytes()
                })
                .unwrap_or_else(|| panic!("missing export `{lib}`"));
            assert_eq!(rd32(&ram, tbl as usize + 8) & 0xFFFF, ver, "{lib} version");
            let unimpl = rd32(&ram, tbl as usize + 20 + 4);
            for &slot in slots {
                assert_ne!(
                    rd32(&ram, tbl as usize + 20 + slot * 4),
                    unimpl,
                    "{lib} slot {slot:#x} must not map to unimpl stub"
                );
            }
        };

        check_slots("loadcore", 0x0103, &[0x1B]);
        check_slots("dmacman", 0x0101, &[0x1C, 0x20, 0x21, 0x22, 0x23]);
        check_slots("modload", 0x0108, &[0x05, 0x0C, 0x0D, 0x11]);
        check_slots(
            "secrman",
            0x0103,
            &[0x02, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D],
        );
        check_slots("sifcmd", 0x0101, &[0x1C]);
        check_slots("thbase", 0x0102, &[0x2A, 0x2B, 0x2D]);
        check_slots(
            "cdvdman",
            0x0101,
            &[0x1E, 0x1F, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x33, 0x4B, 0x72],
        );
    }

    #[test]
    fn sifcmd_get_other_data_rearms_iop_sif1_channel_before_returning() {
        let sifcmd = irx::relocate_irx_elf(&iop_kernel::build_sifcmd_irx(), 0x0002_0000)
            .expect("SIFCMD relocates");
        let rd32 =
            |buf: &[u8], off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let exp = (0..sifcmd.image.len().saturating_sub(20))
            .step_by(4)
            .find(|&off| rd32(&sifcmd.image, off) == irx::EXPORT_MAGIC)
            .expect("SIFCMD export table");
        let fn_17 = rd32(&sifcmd.image, exp + 20 + 0x17 * 4);
        let fn_18 = rd32(&sifcmd.image, exp + 20 + 0x18 * 4);
        let start = (fn_17 - sifcmd.load_base) as usize;
        let end = (fn_18 - sifcmd.load_base) as usize;
        assert!(end > start);

        // `SIFCMD 17h` must reserve a 112-byte stack frame (O32 home + saved regs +
        // stack-local `OTHER_DATA` packet and DMA descriptor) and re-arm IOP DMA
        // ch 10 (`IOP_DMA_SIF1 = 0x1F80_1530`, `CHCR = 0x0100_0700`) before sending
        // `OTHER_DATA` and in `god_done` before returning (>= 2 times).
        let words: Vec<u32> = sifcmd.image[start..end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let lui_sif1 = 0x3C08_0000u32 | (iop_state::IOP_DMA_SIF1 >> 16); // lui $t0, hi(IOP_DMA_SIF1)
        let ori_sif1 = 0x3508_0000u32 | (iop_state::IOP_DMA_SIF1 & 0xFFFF); // ori $t0, $t0, lo(IOP_DMA_SIF1)
        let lui_chcr = 0x3C09_0100u32; // lui $t1, 0x0100
        let ori_chcr = 0x3529_0700u32; // ori $t1, $t1, 0x0700
        let sw_chcr = 0xAD09_0008u32; // sw $t1, 8($t0)
        let rearm_count = words
            .windows(5)
            .filter(|w| *w == [lui_sif1, ori_sif1, lui_chcr, ori_chcr, sw_chcr])
            .count();
        assert!(
            rearm_count >= 2,
            "SIFCMD 17h must re-arm IOP DMA ch 10 before OTHER_DATA and before returning (found {rearm_count})"
        );
    }

    #[test]
    fn ee_refer_sema_status_and_sif_set_dma_smcom_staging_emitted() {
        let bios = build();
        let table = &bios.ee_kernel.syscall_table;
        let bytes = &bios.ee_kernel.image;
        let words: Vec<u32> =
            bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();

        // `47h` (`ReferSemaStatus`) and `48h` (`iReferSemaStatus`) share the same
        // non-rescheduling handler and populate all 6 `SemaParam` words (`+0x00..+0x14`)
        // via `sw $t3, off($a1)`.
        assert_eq!(table[0x47], table[0x48]);
        let s47_idx = ((table[0x47] - EE_KERNEL_BASE) / 4) as usize;
        let s47_slice = &words[s47_idx..(s47_idx + 40).min(words.len())];
        for off in [0x00u32, 0x04, 0x08, 0x0C, 0x10, 0x14] {
            let sw_t3_a1 = 0xACAB_0000 | off; // sw $t3, off($a1)
            assert!(
                s47_slice.contains(&sw_t3_a1),
                "ReferSemaStatus missing SemaParam store at +0x{off:02X}"
            );
        }

        // `77h` (`SifSetDma`) stages small descriptors (`<= 256 B`, both `SMCOM`
        // command packets and small RPC argument payloads) into each ring slot's
        // `0x0C00..0x1000` KSEG1 staging area (`addiu $v1, $t2, 0x0C00` and
        // `addiu $a2, $t2, 0x1000`) BEFORE checking `dest == SMCOM` for END|IRQ.
        let s77_idx = ((table[0x77] - EE_KERNEL_BASE) / 4) as usize;
        let s77_slice = &words[s77_idx..(s77_idx + 140).min(words.len())];
        assert!(s77_slice.contains(&0x2543_0C00), "SifSetDma missing slot + 0x0C00 staging cursor");
        assert!(s77_slice.contains(&0x2546_1000), "SifSetDma missing slot + 0x1000 staging bound");
        let snap_pos = s77_slice
            .iter()
            .position(|&w| w == 0x2DAF_0011) // sltiu $t7, $t5, 17
            .expect("SifSetDma missing <= 256 B (16 QW) snapshot bound");
        let smcom_pos = s77_slice
            .iter()
            .position(|&w| (w & 0xFFFF_0000) == 0x1199_0000) // beq $t4, $t9, ...
            .expect("SifSetDma missing dest == SMCOM END|IRQ check");
        assert!(
            snap_pos < smcom_pos,
            "SifSetDma must snapshot small payloads before gating END|IRQ on SMCOM"
        );
    }

    #[test]
    fn loadfile_fileio_wildcard_version_loadcore_sysmem_free_and_iopheap_fno_4_emitted() {
        let mut ram = vec![0u8; iop_state::IOP_RAM_SIZE as usize];
        let rd32 =
            |buf: &[u8], off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let find_magic = |buf: &[u8], base: u32, magic: u32| -> Vec<u32> {
            (0..buf.len().saturating_sub(20))
                .step_by(4)
                .filter(|&off| rd32(buf, off) == magic)
                .map(|off| base + off as u32)
                .collect()
        };

        let sysmem = irx::relocate_irx_elf(&iop_kernel::build_sysmem_irx(), 0x0001_0000)
            .expect("SYSMEM relocates");
        let loadcore = irx::relocate_irx_elf(&iop_kernel::build_loadcore_irx(), 0x0001_8000)
            .expect("LOADCORE relocates");
        let loadfile = irx::relocate_irx_elf(&iop_kernel::build_loadfile_irx(), 0x0002_0000)
            .expect("LOADFILE relocates");
        let fileio = irx::relocate_irx_elf(&iop_kernel::build_fileio_irx(), 0x0002_8000)
            .expect("FILEIO relocates");

        ram[0x0001_0000..0x0001_0000 + sysmem.image.len()].copy_from_slice(&sysmem.image);
        ram[0x0001_8000..0x0001_8000 + loadcore.image.len()].copy_from_slice(&loadcore.image);

        let mut linker = irx::LoadCoreLinker::default();
        let sm_exp = find_magic(&sysmem.image, sysmem.load_base, irx::EXPORT_MAGIC)[0];
        assert!(linker.register_export(&mut ram, sm_exp));

        // LOADCORE must import both SYSMEM 04h (AllocSysMemory) and 05h (FreeSysMemory)
        // so it can reclaim boot-only UDNL IOPRP high-RAM overlays after IOPBTCONF.
        let lc_imps = find_magic(&loadcore.image, loadcore.load_base, irx::IMPORT_MAGIC);
        let patched: usize = lc_imps.into_iter().map(|imp| linker.link_import(&mut ram, imp)).sum();
        assert_eq!(patched, 2, "LOADCORE must link SYSMEM 04h + 05h stubs");

        // LOADFILE and FILEIO must both emit the `"...."` (`0x2E2E_2E2E`) cold-boot
        // wildcard version constant (`lui $t1, 0x2E2E; ori $t1, $t1, 0x2E2E`).
        let lui_dots = 0x3C09_2E2Eu32;
        let ori_dots = 0x3529_2E2Eu32;
        for (name, img) in [("LOADFILE", &loadfile.image), ("FILEIO", &fileio.image)] {
            let words: Vec<u32> =
                img.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            assert!(
                words.windows(2).any(|w| w == [lui_dots, ori_dots]),
                "{name} must emit 0x2E2E_2E2E (\"....\") cold-boot wildcard version"
            );
        }
    }

    #[test]
    fn sifman_set_dma_is_async_and_sifcmd_links_thsemap_for_blocking_iop_rpc() {
        let mut ram = vec![0u8; iop_state::IOP_RAM_SIZE as usize];
        let rd32 =
            |buf: &[u8], off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let find_magic = |buf: &[u8], base: u32, magic: u32| -> Vec<u32> {
            (0..buf.len().saturating_sub(20))
                .step_by(4)
                .filter(|&off| rd32(buf, off) == magic)
                .map(|off| base + off as u32)
                .collect()
        };

        // 1. Verify `SIFMAN 07h` (`sceSifSetDma`) only polls `D9_CHCR.START` once
        //    (pre-kick serialization before reusing `STATE_SIF0_TAG_BUF`) and does
        //    not block post-kick so `DNAS280` `EESYNC` can queue a large SIF0 DMA
        //    before raising `SMFLG 0x40000`.
        let sifman = irx::relocate_irx_elf(&iop_kernel::build_sifman_irx(), 0x0001_0000)
            .expect("SIFMAN relocates");
        let sm_exp = find_magic(&sifman.image, sifman.load_base, irx::EXPORT_MAGIC)[0];
        let fn_07 = rd32(&sifman.image, (sm_exp - sifman.load_base) as usize + 20 + 0x07 * 4);
        let fn_08 = rd32(&sifman.image, (sm_exp - sifman.load_base) as usize + 20 + 0x08 * 4);
        let s07 = (fn_07 - sifman.load_base) as usize;
        let e07 = (fn_08 - sifman.load_base) as usize;
        assert!(e07 > s07);
        let words07: Vec<u32> = sifman.image[s07..e07]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // `lw $t2, 8($t8)` (D9_CHCR read inside wait_ch9_a) appears once; `sw $t6, 8($t8)`
        // kicks ch 9 without a second post-kick `lw $t2, 8($t8)` wait loop.
        let lw_d9_chcr = 0x8F0A_0008u32;
        let sw_d9_chcr = 0xAF0E_0008u32;
        let kick_pos =
            words07.iter().position(|&w| w == sw_d9_chcr).expect("SIFMAN 07h must write D9_CHCR");
        assert!(
            words07[..kick_pos].contains(&lw_d9_chcr),
            "SIFMAN 07h must serialize on D9_CHCR.START before updating STATE_SIF0_TAG_BUF"
        );
        assert!(
            !words07[kick_pos + 1..].contains(&lw_d9_chcr),
            "SIFMAN 07h must return asynchronously without polling D9_CHCR after kick"
        );

        // 2. Verify `SIFCMD` links all 4 `thsemap` imports (`04h`, `05h`, `07h`, `08h`)
        //    against `THREADMAN` so blocking IOP-to-EE RPCs yield via semaphore.
        let thman = irx::relocate_irx_elf(&iop_threadman::build_threadman_irx(), 0x0002_0000)
            .expect("THREADMAN relocates");
        let sifcmd = irx::relocate_irx_elf(&iop_kernel::build_sifcmd_irx(), 0x0003_8000)
            .expect("SIFCMD relocates");
        ram[0x0002_0000..0x0002_0000 + thman.image.len()].copy_from_slice(&thman.image);
        ram[0x0003_8000..0x0003_8000 + sifcmd.image.len()].copy_from_slice(&sifcmd.image);

        let mut linker = irx::LoadCoreLinker::default();
        for exp in find_magic(&thman.image, thman.load_base, irx::EXPORT_MAGIC) {
            if &ram[(exp + 12) as usize..(exp + 20) as usize] == b"thsemap\0" {
                assert!(linker.register_export(&mut ram, exp));
            }
        }
        let sc_imps = find_magic(&sifcmd.image, sifcmd.load_base, irx::IMPORT_MAGIC);
        let thsemap_patched: usize =
            sc_imps.into_iter().map(|imp| linker.link_import(&mut ram, imp)).sum();
        assert_eq!(
            thsemap_patched, 4,
            "SIFCMD must link CreateSema/DeleteSema/iSignalSema/WaitSema from thsemap"
        );
    }

    #[test]
    fn wave_p4_3_sifcmd_buf_loadfile_yield_fileio_heap_queries_and_netstubs_emitted() {
        let mut ram = vec![0u8; iop_state::IOP_RAM_SIZE as usize];
        let rd32 =
            |buf: &[u8], off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let find_magic = |buf: &[u8], base: u32, magic: u32| -> Vec<u32> {
            (0..buf.len().saturating_sub(20))
                .step_by(4)
                .filter(|&off| rd32(buf, off) == magic)
                .map(|off| base + off as u32)
                .collect()
        };

        let sysmem = irx::relocate_irx_elf(&iop_kernel::build_sysmem_irx(), 0x0001_0000)
            .expect("SYSMEM relocates");
        let thman = irx::relocate_irx_elf(&iop_threadman::build_threadman_irx(), 0x0001_4000)
            .expect("THREADMAN relocates");
        let sifcmd = irx::relocate_irx_elf(&iop_kernel::build_sifcmd_irx(), 0x0002_8000)
            .expect("SIFCMD relocates");
        let loadfile = irx::relocate_irx_elf(&iop_kernel::build_loadfile_irx(), 0x0003_4000)
            .expect("LOADFILE relocates");
        let fileio = irx::relocate_irx_elf(&iop_kernel::build_fileio_irx(), 0x0003_C000)
            .expect("FILEIO relocates");
        let netstubs = irx::relocate_irx_elf(&iop_kernel::build_netstubs_irx(), 0x0004_4000)
            .expect("NETSTUB relocates");

        for rel in [&sysmem, &thman, &sifcmd, &loadfile, &fileio, &netstubs] {
            let b = rel.load_base as usize;
            ram[b..b + rel.image.len()].copy_from_slice(&rel.image);
        }

        let mut linker = irx::LoadCoreLinker::default();
        for rel in [&sysmem, &thman, &sifcmd, &netstubs] {
            for exp in find_magic(&rel.image, rel.load_base, irx::EXPORT_MAGIC) {
                assert!(linker.register_export(&mut ram, exp));
            }
        }

        // 1. SIFCMD exports `08h` (`sceSifSetCmdBuffer`) and `09h` (`sceSifSetSysCmdBuffer`).
        let sc_exp = find_magic(&sifcmd.image, sifcmd.load_base, irx::EXPORT_MAGIC)[0] as usize;
        let sc_unimpl = rd32(&ram, sc_exp + 20 + 4);
        assert_ne!(rd32(&ram, sc_exp + 20 + 0x08 * 4), sc_unimpl, "SIFCMD 08h exported");
        assert_ne!(rd32(&ram, sc_exp + 20 + 0x09 * 4), sc_unimpl, "SIFCMD 09h exported");

        // 2. LOADFILE links all 4 `thbase` stubs (`04h`, `06h`, `0Eh` ChangeThreadPriority, `14h`).
        let lf_th_imps: Vec<u32> =
            find_magic(&loadfile.image, loadfile.load_base, irx::IMPORT_MAGIC)
                .into_iter()
                .filter(|&imp| &ram[imp as usize + 12..imp as usize + 20] == b"thbase\0\0")
                .collect();
        let lf_th_patched: usize =
            lf_th_imps.into_iter().map(|imp| linker.link_import(&mut ram, imp)).sum();
        assert_eq!(lf_th_patched, 4, "LOADFILE must link thbase 04h/06h/0Eh/14h");

        // 3. FILEIO links all 4 `sysmem` stubs (`04h`, `05h`, `07h`, `08h`) for IOP Heap `fno=5/6`.
        let fio_sm_imps: Vec<u32> = find_magic(&fileio.image, fileio.load_base, irx::IMPORT_MAGIC)
            .into_iter()
            .filter(|&imp| &ram[imp as usize + 12..imp as usize + 20] == b"sysmem\0\0")
            .collect();
        let fio_sm_patched: usize =
            fio_sm_imps.into_iter().map(|imp| linker.link_import(&mut ram, imp)).sum();
        assert_eq!(fio_sm_patched, 4, "FILEIO must link sysmem 04h/05h/07h/08h");

        // 4. NETSTUB exports `dev9`, `netcnf`, and `inetctl` at version `0x0100`
        //    so higher-minor game IRXs (`0x0109`, `0x0120`, `0x0101`) override them cleanly.
        for (lib, slots) in [
            ("dev9", &[0x04usize, 0x05, 0x07, 0x08, 0x09, 0x0C, 0x0D][..]),
            ("netcnf", &[0x0D, 0x0E, 0x10][..]),
            ("inetctl", &[0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A][..]),
        ] {
            let tbl = *linker
                .exports
                .iter()
                .find(|&&e| {
                    let s = &ram[e as usize + 12..e as usize + 20];
                    let end = s.iter().position(|&b| b == 0).unwrap_or(8);
                    &s[..end] == lib.as_bytes()
                })
                .unwrap_or_else(|| panic!("missing NETSTUB export `{lib}`"));
            assert_eq!(
                rd32(&ram, tbl as usize + 8) & 0xFFFF,
                0x0100,
                "{lib} version must be 0x0100"
            );
            let unimpl = rd32(&ram, tbl as usize + 20 + 4);
            for &slot in slots {
                assert_ne!(
                    rd32(&ram, tbl as usize + 20 + slot * 4),
                    unimpl,
                    "{lib} slot {slot:#x} must be populated"
                );
            }
        }

        // 5. ROM includes `NETSTUB` in `ROMDIR` and `IOPBTCONF`.
        let bios = build();
        let (_, entries) = romdir::parse_romdir(&bios.rom).expect("ROMDIR parses");
        assert!(entries.iter().any(|e| e.name == "NETSTUB"), "NETSTUB missing from ROMDIR");
        let btconf_entry = entries.iter().find(|e| e.name == "IOPBTCONF").expect("IOPBTCONF");
        let start = btconf_entry.offset;
        let end = start + btconf_entry.file_size as usize;
        let btconf = std::str::from_utf8(&bios.rom[start..end]).expect("IOPBTCONF utf8");
        assert!(btconf.lines().any(|l| l == "NETSTUB"), "NETSTUB missing from IOPBTCONF");

        // 6. VBLANK timer compare loop reprograms `TMR_COMP` (`sw $v0, 8($t0)`) on non-zero return.
        let vblank = irx::relocate_irx_elf(&iop_threadman::build_vblank_irx(), 0x0005_0000)
            .expect("VBLANK relocates");
        let vb_words: Vec<u32> =
            vblank.image.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let sw_v0_8_t0 = 0xAD02_0008u32;
        assert!(
            vb_words.contains(&sw_v0_8_t0),
            "VBLANK timer compare poll must reprogram TMR_COMP from handler return $v0"
        );
    }
}
