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
    IOP_HEAP_END, IOP_HEAP_START, IOP_I_CTRL, IOP_I_MASK, IOP_RAM_SIZE, IOP_ROMDIR_ADDR,
    IOP_STACK_TOP, STATE_MODLOAD_NEXT_ID, STATE_ROMDIR_ADDR, STATE_SCRATCH_NAME,
    STATE_SYSMEM_TOTAL, STATE_TH_CUR_TID, STATE_TTY_WRITE_POS, SYSMEM_TABLE_ADDR, SYSMEM_TABLE_END,
    emit_elf32_relocate_subroutine, emit_romdir_find_subroutine,
    emit_scan_and_link_imports_subroutine, emit_sysmem_first_fit_subroutine,
};
use crate::mips::{Assembler, cop0, reg};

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

    // Jump to `IOPBOOT` with `$a0 = 2` (ram_size in MB; `ps2tek`, "BIOS IOP IOPBOOT").
    a.addiu(reg::A0, reg::ZERO, 2);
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
/// Uses strictly PC-relative branches (`bal`, `beq`, `bne`) so it executes
/// directly from any `ROMDIR` offset in KSEG1 ROM.
#[must_use]
pub fn build_iopboot() -> Vec<u8> {
    let mut a = Assembler::new(0);
    let sub_find_romdir = a.new_label();
    let sub_sysmem_alloc = a.new_label();
    let sub_relocate = a.new_label();
    let sub_link_imports = a.new_label();
    let sub_load_rom_irx = a.new_label();
    let halt = a.new_label();

    // 1. Mask IOP interrupts cleanly before installing RAM vectors.
    a.li32(reg::T0, IOP_I_CTRL);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, IOP_I_MASK);
    a.sw(reg::ZERO, reg::T0, 0);

    // 2. Zero IOP kernel state (`0x0200..0x1000`) and kernel tables +
    //    `SYSMEM` block descriptor table (`0x4000..0x6000`).
    a.addiu(reg::T0, reg::ZERO, 0x0200);
    a.addiu(reg::T1, reg::ZERO, 0x1000);
    let zero_lo = a.here();
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_lo);
    a.sw(reg::ZERO, reg::T0, -4); // branch delay slot

    a.addiu(reg::T0, reg::ZERO, 0x4000);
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
    a.sw(reg::ZERO, reg::ZERO, STATE_TTY_WRITE_POS);

    // 4. Initialize SYSMEM block table (`0x5800`, 128 slots):
    //    - Slot 0: [0x0000_0000, size = 0x6000, allocated]
    //    - Slot 1: [0x0000_6000, size = 0x1EA000, free]
    a.sw(reg::ZERO, reg::ZERO, SYSMEM_TABLE_ADDR);
    a.li32(reg::T0, IOP_HEAP_START);
    a.sw(reg::T0, reg::ZERO, SYSMEM_TABLE_ADDR + 4);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR + 8);

    a.sw(reg::T0, reg::ZERO, SYSMEM_TABLE_ADDR + 16);
    a.li32(reg::T0, IOP_HEAP_END - IOP_HEAP_START);
    a.sw(reg::T0, reg::ZERO, SYSMEM_TABLE_ADDR + 20);
    a.sw(reg::ZERO, reg::ZERO, SYSMEM_TABLE_ADDR + 24);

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
    a.li32(reg::A0, IOP_RAM_SIZE);
    a.jalr(reg::RA, reg::V0);
    a.nop();

    // 8. Load `LOADCORE`, enable the IOP's 4 KB L1 I-cache (`0xFFFE_0130`
    //    bit 11 `IS1`) while still executing uncached from KSEG1 ROM, and jump
    //    to `LOADCORE` (`_start(0)`, never returns).
    emit_store_scratch_name(&mut a, "LOADCORE");
    a.addiu(reg::A0, reg::ZERO, STATE_SCRATCH_NAME);
    a.bal(sub_load_rom_irx);
    a.nop();
    a.beq(reg::V0, reg::ZERO, halt);
    a.nop();
    a.li32(reg::T0, 0xFFFE_0130);
    a.addiu(reg::T1, reg::ZERO, 0x0800);
    a.sw(reg::T1, reg::T0, 0);
    a.mov(reg::A0, reg::ZERO);
    a.jr(reg::V0);
    a.nop();

    a.bind(halt);
    a.beq(reg::ZERO, reg::ZERO, halt);
    a.nop();

    // Helper: `load_rom_irx($a0 = name_ptr) -> ($v0 = entry, $v1 = base)`.
    a.bind(sub_load_rom_irx);
    let load_fail = a.new_label();
    a.addiu(reg::SP, reg::SP, -24);
    a.sw(reg::S0, reg::SP, 0);
    a.sw(reg::S1, reg::SP, 4);
    a.sw(reg::S2, reg::SP, 8);
    a.sw(reg::RA, reg::SP, 12);

    a.bal(sub_find_romdir);
    a.nop();
    a.beq(reg::V0, reg::ZERO, load_fail);
    a.nop();
    a.mov(reg::S0, reg::V0); // ROM ELF address

    // Read `p_memsz` from first program header (`elf + e_phoff + 20`).
    a.lw(reg::T0, reg::S0, 28); // e_phoff
    a.nop();
    a.addu(reg::T0, reg::S0, reg::T0);
    a.lw(reg::A0, reg::T0, 20); // p_memsz
    a.nop();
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

    a.mov(reg::V0, reg::S2);
    a.mov(reg::V1, reg::S1);
    a.lw(reg::S0, reg::SP, 0);
    a.lw(reg::S1, reg::SP, 4);
    a.lw(reg::S2, reg::SP, 8);
    a.lw(reg::RA, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 24);
    a.jr(reg::RA);
    a.nop();

    a.bind(load_fail);
    a.mov(reg::V0, reg::ZERO);
    a.mov(reg::V1, reg::ZERO);
    a.lw(reg::S0, reg::SP, 0);
    a.lw(reg::S1, reg::SP, 4);
    a.lw(reg::S2, reg::SP, 8);
    a.lw(reg::RA, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 24);
    a.jr(reg::RA);
    a.nop();

    // Embedded PIC helper subroutines.
    a.bind(sub_find_romdir);
    emit_romdir_find_subroutine(&mut a);
    a.bind(sub_sysmem_alloc);
    emit_sysmem_first_fit_subroutine(&mut a);
    a.bind(sub_relocate);
    emit_elf32_relocate_subroutine(&mut a);
    a.bind(sub_link_imports);
    emit_scan_and_link_imports_subroutine(&mut a);

    a.finish()
}
