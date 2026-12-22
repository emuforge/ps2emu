//! I/O Processor (R3000A) Stage 2 reset trampoline and `IOPBOOT` loader,
//! assembled deterministically from Rust source (`docs/hw/bios.md`).
//!
//! Boot path (`ps2tek`, "BIOS Boot Process", "BIOS IOP IOPBOOT", "BIOS IOP
//! LOADCORE"):
//! 1. `RESET` at `BFC0_0000h` observes `COP0.PRId < 0x59`, initializes `$sp`
//!    to `001F_FF00h`, locates `"IOPBOOT"` in `ROMDIR` (`BFC0_1000h`), and
//!    jumps to it with `$a0 = 2` (2 MB IOP RAM).
//! 2. `IOPBOOT` (position-independent MIPS I code stored in `ROMDIR`) masks
//!    IOP interrupts, installs fallback `0000_0040h`/`0000_0080h` exception
//!    stubs, clears `COP0.Status.BEV`, initializes `SYSMEM`'s 256-byte-aligned
//!    block table in IOP RAM (`0000_5800h`), loads and relocates `SYSMEM` and
//!    `LOADCORE` from `ROMDIR`, runs `SYSMEM._start(2 MB)`, links `LOADCORE`'s
//!    imports, and transfers control to `LOADCORE._start`.

use crate::iop_state::{
    IOP_HEAP_END, IOP_HEAP_START, IOP_I_CTRL, IOP_I_MASK, IOP_RAM_SIZE, IOP_ROM_BASE,
    IOP_ROMDIR_ADDR, IOP_STACK_TOP, STATE_LC_BOOT_MODES, STATE_MODLOAD_NEXT_ID, STATE_ROMDIR_ADDR,
    STATE_SCRATCH_NAME, STATE_SYSMEM_TOTAL, STATE_TH_CUR_TID, STATE_TH_TCB_TABLE,
    STATE_TTY_WRITE_POS, SYSMEM_TABLE_ADDR, SYSMEM_TABLE_END, emit_elf32_relocate_subroutine,
    emit_romdir_find_subroutine, emit_scan_and_link_imports_subroutine,
    emit_sysmem_first_fit_subroutine,
};
pub(crate) use crate::iop_state::{
    STATE_MODLOAD_GP_TABLE, STATE_REBOOT_CMD, STATE_REBOOT_MODE, STATE_REBOOT_RP_VER,
    STATE_UDNL_IMG_COUNT, STATE_UDNL_IMG_TABLE,
};
use crate::mips::{Assembler, cop0, reg};

/// ELF32 `PT_IOPMOD` program header type (`0x7000_0080`).
pub(crate) const PT_IOPMOD: u32 = 0x7000_0080;

/// Emits a position-independent MIPS I subroutine that scans all program headers
/// of an ELF32 MIPS IRX at `$a0`:
/// - `$v0` = `p_memsz` of the first `PT_LOAD` (`p_type == 1`), or `0` if invalid/missing.
/// - `$v1` = `iopmod.gp` offset from `PT_IOPMOD` (`0x7000_0080`), or `0` if absent.
///
/// Clobbers `$t0..$t5`. Preserves `$a0`, `$s0..$s7`, `$ra`.
pub(crate) fn emit_scan_irx_phdrs_subroutine(a: &mut Assembler) {
    let bad = a.new_label();
    let ph_loop = a.new_label();
    let check_iopmod = a.new_label();
    let ph_next = a.new_label();
    let done = a.new_label();

    a.mov(reg::V0, reg::ZERO);
    a.mov(reg::V1, reg::ZERO);
    a.lw(reg::T0, reg::A0, 0);
    a.li32(reg::T1, 0x464C_457F); // fills load-delay slot of $t0
    a.bne(reg::T0, reg::T1, bad);
    a.nop();

    a.lw(reg::T0, reg::A0, 28); // e_phoff
    a.lhu(reg::T1, reg::A0, 42); // e_phentsize
    a.lhu(reg::T2, reg::A0, 44); // e_phnum
    a.nop();
    a.addu(reg::T0, reg::A0, reg::T0);

    a.bind(ph_loop);
    a.beq(reg::T2, reg::ZERO, done);
    a.nop();
    a.lw(reg::T3, reg::T0, 0); // p_type
    a.addiu(reg::T4, reg::ZERO, 1); // PT_LOAD (fills load-delay slot)
    a.bne(reg::T3, reg::T4, check_iopmod);
    a.nop();
    a.bne(reg::V0, reg::ZERO, ph_next);
    a.nop();
    a.lw(reg::V0, reg::T0, 20); // p_memsz
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, ph_next);
    a.nop();

    a.bind(check_iopmod);
    a.li32(reg::T4, PT_IOPMOD);
    a.bne(reg::T3, reg::T4, ph_next);
    a.nop();
    a.lw(reg::T5, reg::T0, 4); // p_offset
    a.nop();
    a.addu(reg::T5, reg::A0, reg::T5); // iopmod struct ptr
    a.lw(reg::V1, reg::T5, 8); // iopmod.gp
    a.nop();

    a.bind(ph_next);
    a.addu(reg::T0, reg::T0, reg::T1);
    a.addiu(reg::T2, reg::T2, -1);
    a.beq(reg::ZERO, reg::ZERO, ph_loop);
    a.nop();

    a.bind(bad);
    a.mov(reg::V0, reg::ZERO);
    a.mov(reg::V1, reg::ZERO);
    a.bind(done);
    a.jr(reg::RA);
    a.nop();
}

/// Emits a position-independent MIPS I subroutine that looks up a NUL-terminated
/// ASCII filename (`$a0`) across any active `UDNL` `IOPRP*.IMG` overlay
/// `ROMDIR`s (newest to oldest) before falling back to `rom0:` `ROMDIR`.
///
/// Output:
/// - `$v0` = file payload address (`0` if not found).
/// - `$v1` = `file_size` in bytes (`0` if not found).
///
/// Clobbers `$t0..$t9`. Preserves `$a0`, `$s0..$s7`, `$ra`.
pub(crate) fn emit_overlay_romdir_find_subroutine(a: &mut Assembler) {
    let find_one = a.new_label();
    let img_loop = a.new_label();
    let img_next = a.new_label();
    let try_rom0 = a.new_label();
    let ret = a.new_label();

    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::S0, reg::SP, 0);
    a.sw(reg::RA, reg::SP, 4);

    // Search active IOPRP overlay images in reverse order (`count - 1` down to `0`).
    a.lw(reg::S0, reg::ZERO, STATE_UDNL_IMG_COUNT);
    a.nop();
    a.blez(reg::S0, try_rom0);
    a.nop();
    a.addiu(reg::S0, reg::S0, -1);

    a.bind(img_loop);
    a.bltz(reg::S0, try_rom0);
    a.nop();
    a.sll(reg::T0, reg::S0, 4);
    a.addiu(reg::T0, reg::T0, STATE_UDNL_IMG_TABLE);
    a.lw(reg::T8, reg::T0, 0); // buf_ptr (image base)
    a.lw(reg::T9, reg::T0, 8); // romdir_ptr
    a.nop();
    a.beq(reg::T8, reg::ZERO, img_next);
    a.nop();
    a.beq(reg::T9, reg::ZERO, img_next);
    a.nop();
    a.bal(find_one);
    a.nop();
    a.beq(reg::V0, reg::ZERO, img_next);
    a.nop();
    a.bne(reg::V1, reg::ZERO, ret);
    a.nop();

    a.bind(img_next);
    a.addiu(reg::S0, reg::S0, -1);
    a.beq(reg::ZERO, reg::ZERO, img_loop);
    a.nop();

    // Fallback: `rom0:` ROMDIR.
    a.bind(try_rom0);
    a.li32(reg::T8, IOP_ROM_BASE);
    a.li32(reg::T9, IOP_ROMDIR_ADDR);
    a.bal(find_one);
    a.nop();

    a.bind(ret);
    a.lw(reg::S0, reg::SP, 0);
    a.lw(reg::RA, reg::SP, 4);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Inner helper: searches one ROMDIR at `$t9` (base `$t8`) for `$a0`.
    a.bind(find_one);
    let not_found = a.new_label();
    let entry_loop = a.new_label();
    let cmp_loop = a.new_label();
    let next_entry = a.new_label();
    let matched = a.new_label();

    a.mov(reg::T0, reg::T9); // dir entry cursor
    a.mov(reg::T1, reg::ZERO); // running file offset from `$t8`

    a.bind(entry_loop);
    a.lbu(reg::T2, reg::T0, 0);
    a.nop();
    a.beq(reg::T2, reg::ZERO, not_found);
    a.nop();

    a.mov(reg::T3, reg::T0);
    a.mov(reg::T4, reg::A0);
    a.addiu(reg::T5, reg::ZERO, 10);
    a.bind(cmp_loop);
    a.lbu(reg::T6, reg::T3, 0);
    a.lbu(reg::T7, reg::T4, 0);
    a.nop();
    a.bne(reg::T6, reg::T7, next_entry);
    a.nop();
    a.beq(reg::T6, reg::ZERO, matched);
    a.nop();
    a.addiu(reg::T3, reg::T3, 1);
    a.addiu(reg::T4, reg::T4, 1);
    a.addiu(reg::T5, reg::T5, -1);
    a.bne(reg::T5, reg::ZERO, cmp_loop);
    a.nop();
    a.lbu(reg::T7, reg::T4, 0);
    a.nop();
    a.beq(reg::T7, reg::ZERO, matched);
    a.nop();

    a.bind(next_entry);
    a.lw(reg::T2, reg::T0, 12);
    a.nop();
    a.addiu(reg::T2, reg::T2, 15);
    a.addiu(reg::T3, reg::ZERO, -16);
    a.and(reg::T2, reg::T2, reg::T3);
    a.addu(reg::T1, reg::T1, reg::T2);
    a.addiu(reg::T0, reg::T0, 16);
    a.beq(reg::ZERO, reg::ZERO, entry_loop);
    a.nop();

    a.bind(matched);
    a.addu(reg::V0, reg::T8, reg::T1);
    a.lw(reg::V1, reg::T0, 12);
    a.nop();
    a.jr(reg::RA);
    a.nop();

    a.bind(not_found);
    a.mov(reg::V0, reg::ZERO);
    a.mov(reg::V1, reg::ZERO);
    a.jr(reg::RA);
    a.nop();
}

/// Writes a short ASCII string (up to 12 bytes including NUL) into IOP RAM at
/// `STATE_SCRATCH_NAME` using MIPS I word stores so PIC ROM code never needs
/// absolute data pointers.
fn emit_store_scratch_name(a: &mut Assembler, name: &str) {
    let mut buf = [0u8; 12];
    let bytes = name.as_bytes();
    assert!(bytes.len() < buf.len(), "scratch name `{name}` too long");
    buf[..bytes.len()].copy_from_slice(bytes);
    for (i, chunk) in buf.as_chunks::<4>().0.iter().enumerate() {
        let w = u32::from_le_bytes(*chunk);
        let off = STATE_SCRATCH_NAME + (i * 4) as i16;
        if w == 0 {
            a.sw(reg::ZERO, reg::ZERO, off);
        } else {
            a.li32(reg::T0, w);
            a.sw(reg::T0, reg::ZERO, off);
        }
    }
}

/// Assembles the minimal MIPS I (R3000A) fallback exception stub installed at
/// IOP RAM `0000_0040h` and `0000_0080h` before `EXCEPMAN` loads.
fn assemble_fallback_exception_stub(vec_addr: u32) -> Vec<u32> {
    let mut stub = Assembler::new(vec_addr);
    stub.mfc0(reg::K0, cop0::EPC);
    stub.nop(); // R3000A load-delay slot
    stub.addiu(reg::K0, reg::K0, 4);
    stub.jr(reg::K0);
    stub.rfe(); // branch delay slot
    stub.finish().as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

/// Emits the R3000A reset trampoline inside `RESET` (`BFC0_0000h`..):
/// initializes `$sp`, locates `"IOPBOOT"` in `ROMDIR`, and jumps to it with
/// `$a0 = 2` (2 MB IOP RAM).
pub fn emit_iop_boot(a: &mut Assembler) {
    let find_romdir = a.new_label();
    let halt = a.new_label();

    a.li32(reg::SP, IOP_STACK_TOP);
    emit_store_scratch_name(a, "IOPBOOT");
    a.addiu(reg::A0, reg::ZERO, STATE_SCRATCH_NAME);
    a.bal(find_romdir);
    a.nop();
    a.beq(reg::V0, reg::ZERO, halt);
    a.nop();

    // Jump to `IOPBOOT` with `$a0 = 2` (ram_size in MB; `ps2tek`, "BIOS IOP IOPBOOT")
    // and `$a1 = 0` (cold boot).
    a.addiu(reg::A0, reg::ZERO, 2);
    a.mov(reg::A1, reg::ZERO);
    a.mov(reg::A2, reg::ZERO);
    a.jr(reg::V0);
    a.nop();

    a.bind(halt);
    a.beq(reg::ZERO, reg::ZERO, halt);
    a.nop();

    a.bind(find_romdir);
    emit_romdir_find_subroutine(a);
}

/// Builds the position-independent MIPS I `IOPBOOT` binary packed into
/// `ROMDIR` under `"IOPBOOT"`.
///
/// Entry: `$a0 = ram_size_mb (2)`, `$a1 = boot_mode (0 = cold boot, 4 = IOPBTCON2
/// reboot, 2 = UDNL overlay boot)`, `$a2 = udnl_cmd_ptr`.
///
/// Uses strictly PC-relative branches (`bal`, `beq`, `bne`) so it executes
/// directly from any `ROMDIR` offset in KSEG1 ROM.
#[must_use]
pub fn build_iopboot() -> Vec<u8> {
    let mut a = Assembler::new(0);
    let sub_find_romdir = a.new_label();
    let sub_scan_phdrs = a.new_label();
    let sub_sysmem_alloc = a.new_label();
    let sub_relocate = a.new_label();
    let sub_link_imports = a.new_label();
    let sub_load_rom_irx = a.new_label();
    let halt = a.new_label();

    // 0. Establish clean top-of-RAM stack and save `boot_mode` (`$a1`) in `$s6`.
    a.li32(reg::SP, IOP_STACK_TOP);
    a.mov(reg::S6, reg::A1);

    // 1. Mask IOP interrupts and disable + flush R3000A L1 I-cache while
    //    executing uncached from KSEG1 ROM (critical on reboot so stale
    //    cached RAM instructions from before reboot are never executed).
    a.li32(reg::T0, IOP_I_CTRL);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, IOP_I_MASK);
    a.sw(reg::ZERO, reg::T0, 0);

    a.li32(reg::T0, 0xFFFE_0130);
    a.addiu(reg::T1, reg::ZERO, 0x0004); // TAG_TEST (I-cache disabled)
    a.sw(reg::T1, reg::T0, 0);
    a.li32(reg::T2, 0x0001_0000); // SR.IsC
    a.mtc0(reg::T2, cop0::STATUS);
    a.nop();
    a.mov(reg::T3, reg::ZERO);
    a.li32(reg::T4, 256 * 16);
    let ic_clr = a.here();
    a.sw(reg::ZERO, reg::T3, 0);
    a.addiu(reg::T3, reg::T3, 16);
    a.bne(reg::T3, reg::T4, ic_clr);
    a.nop();
    a.mtc0(reg::ZERO, cop0::STATUS);
    a.nop();
    a.sw(reg::ZERO, reg::T0, 0);

    // 2. Zero IOP kernel state (`0x0200..0x0800`), conditionally preserving
    //    `0x0800..0x0900` (UDNL/reboot state) and `STATE_TTY_WRITE_POS` (`0x0C00`)
    //    on non-zero `boot_mode`, and zero kernel tables + `SYSMEM` table
    //    (`0x4000..SYSMEM_TABLE_END`).
    a.addiu(reg::T0, reg::ZERO, 0x0200);
    a.addiu(reg::T1, reg::ZERO, 0x0800);
    let zero_lo_a = a.here();
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_lo_a);
    a.sw(reg::ZERO, reg::T0, -4); // branch delay slot

    let zero_reboot_preserve = a.new_label();
    let zero_lo_done = a.new_label();
    a.bne(reg::S6, reg::ZERO, zero_reboot_preserve);
    a.nop();

    // Cold boot (`boot_mode == 0`): zero `0x0800..0x1000` completely.
    a.addiu(reg::T0, reg::ZERO, 0x0800);
    a.addiu(reg::T1, reg::ZERO, 0x1000);
    let zero_cold_b = a.here();
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_cold_b);
    a.sw(reg::ZERO, reg::T0, -4);
    a.beq(reg::ZERO, reg::ZERO, zero_lo_done);
    a.nop();

    // Reboot / overlay boot (`boot_mode != 0`): preserve `0x0800..0x0900` and `0x0C00`.
    a.bind(zero_reboot_preserve);
    a.addiu(reg::T0, reg::ZERO, 0x0900);
    a.addiu(reg::T1, reg::ZERO, STATE_TTY_WRITE_POS);
    let zero_rb_b = a.here();
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_rb_b);
    a.sw(reg::ZERO, reg::T0, -4);
    a.addiu(reg::T0, reg::ZERO, STATE_TTY_WRITE_POS + 4);
    a.addiu(reg::T1, reg::ZERO, 0x1000);
    let zero_rb_c = a.here();
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_rb_c);
    a.sw(reg::ZERO, reg::T0, -4);

    a.bind(zero_lo_done);
    a.addiu(reg::T0, reg::ZERO, STATE_TH_TCB_TABLE);
    a.addiu(reg::T1, reg::ZERO, SYSMEM_TABLE_END);
    let zero_hi = a.here();
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_hi);
    a.sw(reg::ZERO, reg::T0, -4); // branch delay slot

    // 3. Seed low-RAM kernel globals.
    a.li32(reg::T0, IOP_ROMDIR_ADDR);
    a.sw(reg::T0, reg::ZERO, STATE_ROMDIR_ADDR);
    a.li32(reg::T0, IOP_RAM_SIZE);
    a.sw(reg::T0, reg::ZERO, STATE_SYSMEM_TOTAL);
    a.addiu(reg::T0, reg::ZERO, 1);
    a.sw(reg::T0, reg::ZERO, STATE_MODLOAD_NEXT_ID);
    a.sw(reg::T0, reg::ZERO, STATE_TH_CUR_TID);
    a.sw(reg::S6, reg::ZERO, STATE_LC_BOOT_MODES);

    // 4. Initialize SYSMEM block table (`SYSMEM_TABLE_ADDR`, 128 slots):
    //    - Slot 0: [0x0000_0000, size = IOP_HEAP_START, allocated]
    //    - On overlay boot (`boot_mode == 2`), reserve any active high-RAM
    //      `IOPRP*.IMG` buffers in Slot 2 so `LOADCORE` and `MODLOAD` never
    //      overwrite them.
    //    - Slot 1: [IOP_HEAP_START, size = usable_end - IOP_HEAP_START, free]
    a.sw(reg::ZERO, reg::ZERO, SYSMEM_TABLE_ADDR);
    a.li32(reg::T0, IOP_HEAP_START);
    a.sw(reg::T0, reg::ZERO, SYSMEM_TABLE_ADDR + 4);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR + 8);

    a.li32(reg::T3, IOP_HEAP_END); // usable_end
    let no_overlay_reserve = a.new_label();
    a.addiu(reg::T2, reg::ZERO, 2);
    a.bne(reg::S6, reg::T2, no_overlay_reserve);
    a.nop();
    a.lw(reg::T4, reg::ZERO, STATE_UDNL_IMG_COUNT);
    a.addiu(reg::T5, reg::ZERO, STATE_UDNL_IMG_TABLE);
    let ov_loop = a.here();
    let ov_next = a.new_label();
    a.blez(reg::T4, no_overlay_reserve);
    a.nop();
    a.lw(reg::T6, reg::T5, 0); // buf_ptr
    a.nop();
    a.beq(reg::T6, reg::ZERO, ov_next);
    a.nop();
    a.sltu(reg::T7, reg::T6, reg::T3);
    a.beq(reg::T7, reg::ZERO, ov_next);
    a.nop();
    a.addiu(reg::T7, reg::ZERO, -256);
    a.and(reg::T3, reg::T6, reg::T7);
    a.bind(ov_next);
    a.addiu(reg::T5, reg::T5, 16);
    a.addiu(reg::T4, reg::T4, -1);
    a.beq(reg::ZERO, reg::ZERO, ov_loop);
    a.nop();
    a.bind(no_overlay_reserve);

    a.sw(reg::T0, reg::ZERO, SYSMEM_TABLE_ADDR + 16);
    a.subu(reg::T4, reg::T3, reg::T0); // usable_end - IOP_HEAP_START
    a.sw(reg::T4, reg::ZERO, SYSMEM_TABLE_ADDR + 20);
    a.sw(reg::ZERO, reg::ZERO, SYSMEM_TABLE_ADDR + 24);

    let no_high_slot = a.new_label();
    a.li32(reg::T5, IOP_HEAP_END);
    a.beq(reg::T3, reg::T5, no_high_slot);
    a.nop();
    a.sw(reg::T3, reg::ZERO, SYSMEM_TABLE_ADDR + 32);
    a.subu(reg::T5, reg::T5, reg::T3);
    a.sw(reg::T5, reg::ZERO, SYSMEM_TABLE_ADDR + 36);
    a.sw(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR + 40); // flags = 1 (allocated)
    a.bind(no_high_slot);

    // 5. Install fallback MIPS I exception stubs at 0000_0040h and 0000_0080h.
    for vec_addr in [0x0000_0040u32, 0x0000_0080u32] {
        a.li32(reg::T0, vec_addr);
        for (i, word) in assemble_fallback_exception_stub(vec_addr).into_iter().enumerate() {
            let off = (i * 4) as i16;
            if word == 0 {
                a.sw(reg::ZERO, reg::T0, off);
            } else {
                a.li32(reg::T1, word);
                a.sw(reg::T1, reg::T0, off);
            }
        }
    }

    // 6. Clear COP0.Status.BEV (bit 22) so exceptions use RAM vectors.
    a.mtc0(reg::ZERO, cop0::STATUS);
    a.nop();

    // 7. Load and start `SYSMEM` (`_start(IOP_RAM_SIZE)`).
    emit_store_scratch_name(&mut a, "SYSMEM");
    a.addiu(reg::A0, reg::ZERO, STATE_SCRATCH_NAME);
    a.bal(sub_load_rom_irx);
    a.nop();
    a.beq(reg::V0, reg::ZERO, halt);
    a.nop();
    a.mov(reg::GP, reg::V1);
    a.li32(reg::A0, IOP_RAM_SIZE);
    a.jalr(reg::RA, reg::V0);
    a.nop();
    a.mov(reg::GP, reg::ZERO);

    // 8. Load `LOADCORE`, enable the IOP's 4 KB L1 I-cache (`0xFFFE_0130`
    //    bit 11 `IS1`) while still executing uncached from KSEG1 ROM, and jump
    //    to `LOADCORE` (`_start(boot_mode)`, never returns).
    emit_store_scratch_name(&mut a, "LOADCORE");
    a.addiu(reg::A0, reg::ZERO, STATE_SCRATCH_NAME);
    a.bal(sub_load_rom_irx);
    a.nop();
    a.beq(reg::V0, reg::ZERO, halt);
    a.nop();
    a.li32(reg::T0, 0xFFFE_0130);
    a.addiu(reg::T1, reg::ZERO, 0x0800);
    a.sw(reg::T1, reg::T0, 0);
    a.mov(reg::GP, reg::V1);
    a.mov(reg::A0, reg::S6);
    a.jr(reg::V0);
    a.nop();

    a.bind(halt);
    a.beq(reg::ZERO, reg::ZERO, halt);
    a.nop();

    // Helper: `load_rom_irx($a0 = name_ptr) -> ($v0 = entry, $v1 = mod_gp)`.
    a.bind(sub_load_rom_irx);
    let load_fail = a.new_label();
    a.addiu(reg::SP, reg::SP, -24);
    a.sw(reg::S0, reg::SP, 0);
    a.sw(reg::S1, reg::SP, 4);
    a.sw(reg::S2, reg::SP, 8);
    a.sw(reg::S3, reg::SP, 12);
    a.sw(reg::RA, reg::SP, 16);

    a.bal(sub_find_romdir);
    a.nop();
    a.beq(reg::V0, reg::ZERO, load_fail);
    a.nop();
    a.mov(reg::S0, reg::V0); // ROM/RAM ELF address

    // Scan program headers for `PT_LOAD` (`p_memsz`) and optional `PT_IOPMOD` (`gp`).
    a.mov(reg::A0, reg::S0);
    a.bal(sub_scan_phdrs);
    a.nop();
    a.beq(reg::V0, reg::ZERO, load_fail);
    a.nop();
    a.mov(reg::S3, reg::V1); // gp_off (0 if no PT_IOPMOD)
    a.mov(reg::A0, reg::V0); // p_memsz
    a.bal(sub_sysmem_alloc);
    a.nop();
    a.beq(reg::V0, reg::ZERO, load_fail);
    a.nop();
    a.mov(reg::S1, reg::V0); // load_base

    // Relocate ELF32 MIPS IRX into `load_base`.
    a.mov(reg::A0, reg::S0);
    a.mov(reg::A1, reg::S1);
    a.bal(sub_relocate);
    a.nop();
    a.beq(reg::V0, reg::ZERO, load_fail);
    a.nop();
    a.mov(reg::S2, reg::V0); // entry_addr

    // Link any `41E00000h` import tables inside `[load_base, load_base + memsz)`.
    a.mov(reg::A0, reg::S1);
    a.mov(reg::A1, reg::V1);
    a.bal(sub_link_imports);
    a.nop();

    // Compute `mod_gp = (gp_off != 0) ? load_base + gp_off : 0`.
    let no_gp = a.new_label();
    a.mov(reg::V1, reg::ZERO);
    a.beq(reg::S3, reg::ZERO, no_gp);
    a.nop();
    a.addu(reg::V1, reg::S1, reg::S3);
    a.bind(no_gp);
    a.mov(reg::V0, reg::S2);
    a.lw(reg::S0, reg::SP, 0);
    a.lw(reg::S1, reg::SP, 4);
    a.lw(reg::S2, reg::SP, 8);
    a.lw(reg::S3, reg::SP, 12);
    a.lw(reg::RA, reg::SP, 16);
    a.addiu(reg::SP, reg::SP, 24);
    a.jr(reg::RA);
    a.nop();

    a.bind(load_fail);
    a.mov(reg::V0, reg::ZERO);
    a.mov(reg::V1, reg::ZERO);
    a.lw(reg::S0, reg::SP, 0);
    a.lw(reg::S1, reg::SP, 4);
    a.lw(reg::S2, reg::SP, 8);
    a.lw(reg::S3, reg::SP, 12);
    a.lw(reg::RA, reg::SP, 16);
    a.addiu(reg::SP, reg::SP, 24);
    a.jr(reg::RA);
    a.nop();

    // Embedded PIC helper subroutines.
    // `IOPBOOT` always loads our own `rom0:SYSMEM` and `rom0:LOADCORE` because
    // it passes our internal `boot_mode` integer rather than retail `lc_params*`.
    a.bind(sub_find_romdir);
    emit_romdir_find_subroutine(&mut a);
    a.bind(sub_scan_phdrs);
    emit_scan_irx_phdrs_subroutine(&mut a);
    a.bind(sub_sysmem_alloc);
    emit_sysmem_first_fit_subroutine(&mut a);
    a.bind(sub_relocate);
    emit_elf32_relocate_subroutine(&mut a);
    a.bind(sub_link_imports);
    emit_scan_and_link_imports_subroutine(&mut a);

    a.finish()
}
