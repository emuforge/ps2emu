//! Standard C library (`SYSCLIB`) and standard I/O (`STDIO`) boot-resident
//! MIPS I (R3000A) IOP IRX modules (`docs/hw/bios.md`).
//!
//! Sources (listed in `ATTRIBUTION.md`):
//! - `ps2tek` ("BIOS IOP SYSCLIB", "BIOS IOP STDIO") for export indices and
//!   function prototypes.
//! - *System V Application Binary Interface: MIPS RISC Processor Supplement*
//!   (3rd Edition, 1996) for MIPS o32 calling and varargs conventions.
//! - `ps2autotests` (`tests/kernel/iop/libc/sprintf.c`, `strtok.c`) for
//!   observed formatting and tokenizer test cases (data, never proof).
//!
//! Every MIPS I load (`lw`, `lh`, `lhu`, `lb`, `lbu`) emitted here respects
//! the R3000A load-delay slot so `forge-r3000` executes every routine cleanly.
//!
//! **Not known:** exact retail `ctype_table` bitflag assignments and whether
//! `wmemcopy`/`wmemset` `size` is in bytes or words. Provisional standard-C /
//! byte-count implementations are used until settled by boundary comparison.
//! (`%p` emits lowercase hex with no `"0x"` prefix per observed
//! `tests/kernel/iop/libc/sprintf.expected`.)

use crate::iop_kernel::sparse_exports;
use crate::irx::{
    EXPORT_NAME_IOMAN, EXPORT_NAME_LOADCORE, EXPORT_NAME_STDIO, EXPORT_NAME_SYSCLIB, IrxBuilder,
};
use crate::mips::{Assembler, Label, r_type, reg};

/// Emits MIPS I `MULTU rs, rt` (`SPECIAL` funct `0x19`).
fn emit_multu(a: &mut Assembler, rs: u8, rt: u8) {
    a.emit(r_type(rs, rt, 0, 0, 0x19));
}

/// Emits MIPS I `DIVU rs, rt` (`SPECIAL` funct `0x1B`).
fn emit_divu(a: &mut Assembler, rs: u8, rt: u8) {
    a.emit(r_type(rs, rt, 0, 0, 0x1B));
}

/// Builds a provisional 256-byte ASCII ctype classification table
/// (`0x01=_U`, `0x02=_L`, `0x04=_N`, `0x08=_S`, `0x10=_P`, `0x20=_C`,
/// `0x40=_X`, `0x80=_B`). Exact retail PS2 bit assignments are not known.
const fn build_ascii_ctype_table() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 128 {
        let b = i as u8;
        let mut f = 0u8;
        if b.is_ascii_uppercase() {
            f |= 0x01;
            if b <= b'F' {
                f |= 0x40;
            }
        } else if b.is_ascii_lowercase() {
            f |= 0x02;
            if b <= b'f' {
                f |= 0x40;
            }
        } else if b.is_ascii_digit() {
            f |= 0x04;
        } else if b == b' ' {
            f |= 0x08 | 0x80;
        } else if matches!(b, 0x09..=0x0D) {
            f |= 0x08 | 0x20;
        } else if b < 0x20 || b == 0x7F {
            f |= 0x20;
        } else {
            f |= 0x10;
        }
        t[i] = f;
        i += 1;
    }
    t
}

/// Builds the `rom0:SYSCLIB` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP
/// SYSCLIB").
///
/// Registers `"sysclib"` version `0x0103` with exports `00h`, `04h`..`26h`,
/// and `28h`..`2Bh`.
#[must_use]
pub fn build_sysclib_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_setjmp = b.asm.new_label();
    let lbl_longjmp = b.asm.new_label();
    let lbl_toupper = b.asm.new_label();
    let lbl_tolower = b.asm.new_label();
    let lbl_look_ctype = b.asm.new_label();
    let lbl_get_ctype = b.asm.new_label();
    let lbl_memchr = b.asm.new_label();
    let lbl_memcmp = b.asm.new_label();
    let lbl_memcpy = b.asm.new_label();
    let lbl_memmove = b.asm.new_label();
    let lbl_memset = b.asm.new_label();
    let lbl_bcopy = b.asm.new_label();
    let lbl_bzero = b.asm.new_label();
    let lbl_prnt = b.asm.new_label();
    let lbl_sprintf = b.asm.new_label();
    let lbl_strcat = b.asm.new_label();
    let lbl_strchr = b.asm.new_label();
    let lbl_strcmp = b.asm.new_label();
    let lbl_strcpy = b.asm.new_label();
    let lbl_strcspn = b.asm.new_label();
    let lbl_strlen = b.asm.new_label();
    let lbl_strncat = b.asm.new_label();
    let lbl_strncmp = b.asm.new_label();
    let lbl_strncpy = b.asm.new_label();
    let lbl_strpbrk = b.asm.new_label();
    let lbl_strrchr = b.asm.new_label();
    let lbl_strspn = b.asm.new_label();
    let lbl_strstr = b.asm.new_label();
    let lbl_strtok = b.asm.new_label();
    let lbl_strtol = b.asm.new_label();
    let lbl_atob = b.asm.new_label();
    let lbl_wmemcopy = b.asm.new_label();
    let lbl_wmemset = b.asm.new_label();
    let lbl_vsprintf = b.asm.new_label();
    let lbl_strtok_r = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_setjmp),
        (0x05, lbl_longjmp),
        (0x06, lbl_toupper),
        (0x07, lbl_tolower),
        (0x08, lbl_look_ctype),
        (0x09, lbl_get_ctype),
        (0x0A, lbl_memchr),
        (0x0B, lbl_memcmp),
        (0x0C, lbl_memcpy),
        (0x0D, lbl_memmove),
        (0x0E, lbl_memset),
        (0x0F, lbl_memcmp), // bcmp
        (0x10, lbl_bcopy),
        (0x11, lbl_bzero),
        (0x12, lbl_prnt),
        (0x13, lbl_sprintf),
        (0x14, lbl_strcat),
        (0x15, lbl_strchr),
        (0x16, lbl_strcmp),
        (0x17, lbl_strcpy),
        (0x18, lbl_strcspn),
        (0x19, lbl_strchr),  // index
        (0x1A, lbl_strrchr), // rindex
        (0x1B, lbl_strlen),
        (0x1C, lbl_strncat),
        (0x1D, lbl_strncmp),
        (0x1E, lbl_strncpy),
        (0x1F, lbl_strpbrk),
        (0x20, lbl_strrchr),
        (0x21, lbl_strspn),
        (0x22, lbl_strstr),
        (0x23, lbl_strtok),
        (0x24, lbl_strtol),
        (0x25, lbl_atob),
        (0x26, lbl_strtol), // strtoul (shares 32-bit conversion core)
        (0x28, lbl_wmemcopy),
        (0x29, lbl_wmemset),
        (0x2A, lbl_vsprintf),
        (0x2B, lbl_strtok_r),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_SYSCLIB, 0x0103, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];

    // Static module data: 4-byte `strtok` cursor, `"(null)"` fallback string,
    // and 256-byte ASCII ctype table.
    let lbl_strtok_state = b.asm.here();
    b.asm.emit(0);
    let lbl_str_null = b.asm.here();
    b.asm.emit_bytes_padded(b"(null)\0");
    let lbl_ctype_table = b.asm.here();
    let ctype_bytes = build_ascii_ctype_table();
    b.asm.emit_bytes_padded(&ctype_bytes);

    // 00h _start: register `"sysclib"` v0103 export table with LOADCORE.
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    emit_sysclib_jmp_and_ctype(
        &mut b,
        lbl_setjmp,
        lbl_longjmp,
        lbl_toupper,
        lbl_tolower,
        lbl_look_ctype,
        lbl_get_ctype,
        lbl_ctype_table,
    );
    emit_sysclib_mem_ops(
        &mut b,
        lbl_memchr,
        lbl_memcmp,
        lbl_memcpy,
        lbl_memmove,
        lbl_memset,
        lbl_bcopy,
        lbl_bzero,
        lbl_wmemcopy,
        lbl_wmemset,
    );
    emit_sysclib_str_ops(
        &mut b,
        lbl_strcat,
        lbl_strchr,
        lbl_strcmp,
        lbl_strcpy,
        lbl_strcspn,
        lbl_strlen,
        lbl_strncat,
        lbl_strncmp,
        lbl_strncpy,
        lbl_strpbrk,
        lbl_strrchr,
        lbl_strspn,
        lbl_strstr,
        lbl_strtok,
        lbl_strtok_r,
        lbl_strtok_state,
    );
    emit_sysclib_num_ops(&mut b, lbl_strtol, lbl_atob);
    emit_sysclib_fmt_ops(&mut b, lbl_prnt, lbl_sprintf, lbl_vsprintf, lbl_str_null);

    b.finish_elf(lbl_start)
}

/// Emits `setjmp`, `longjmp`, `_toupper`, `_tolower`, `look_ctype_table`, and
/// `get_ctype_table`.
#[allow(clippy::too_many_arguments)]
fn emit_sysclib_jmp_and_ctype(
    b: &mut IrxBuilder,
    lbl_setjmp: Label,
    lbl_longjmp: Label,
    lbl_toupper: Label,
    lbl_tolower: Label,
    lbl_look_ctype: Label,
    lbl_get_ctype: Label,
    lbl_ctype_table: Label,
) {
    // 04h int setjmp($a0 = jmp_buf): saves ra, sp, fp, gp, s0..s7 (48 bytes).
    b.asm.bind(lbl_setjmp);
    b.asm.sw(reg::RA, reg::A0, 0);
    b.asm.sw(reg::SP, reg::A0, 4);
    b.asm.sw(reg::FP, reg::A0, 8);
    b.asm.sw(reg::GP, reg::A0, 12);
    b.asm.sw(reg::S0, reg::A0, 16);
    b.asm.sw(reg::S1, reg::A0, 20);
    b.asm.sw(reg::S2, reg::A0, 24);
    b.asm.sw(reg::S3, reg::A0, 28);
    b.asm.sw(reg::S4, reg::A0, 32);
    b.asm.sw(reg::S5, reg::A0, 36);
    b.asm.sw(reg::S6, reg::A0, 40);
    b.asm.sw(reg::S7, reg::A0, 44);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h void longjmp($a0 = jmp_buf, $a1 = val): restores saved context,
    // returning `val == 0 ? 1 : val`.
    b.asm.bind(lbl_longjmp);
    b.asm.lw(reg::RA, reg::A0, 0);
    b.asm.lw(reg::SP, reg::A0, 4);
    b.asm.lw(reg::FP, reg::A0, 8);
    b.asm.lw(reg::GP, reg::A0, 12);
    b.asm.lw(reg::S0, reg::A0, 16);
    b.asm.lw(reg::S1, reg::A0, 20);
    b.asm.lw(reg::S2, reg::A0, 24);
    b.asm.lw(reg::S3, reg::A0, 28);
    b.asm.lw(reg::S4, reg::A0, 32);
    b.asm.lw(reg::S5, reg::A0, 36);
    b.asm.lw(reg::S6, reg::A0, 40);
    b.asm.lw(reg::S7, reg::A0, 44);
    b.asm.mov(reg::V0, reg::A1); // fills load-delay slot of $s7
    let lj_ret = b.asm.new_label();
    b.asm.bne(reg::V0, reg::ZERO, lj_ret);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.bind(lj_ret);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h char _toupper($a0 = c)
    b.asm.bind(lbl_toupper);
    b.asm.andi(reg::V0, reg::A0, 0xFF);
    let tu_done = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::V0, b'a' as i16);
    b.asm.bne(reg::T0, reg::ZERO, tu_done);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::V0, (b'z' + 1) as i16);
    b.asm.beq(reg::T0, reg::ZERO, tu_done);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::V0, -32);
    b.asm.bind(tu_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h char _tolower($a0 = c)
    b.asm.bind(lbl_tolower);
    b.asm.andi(reg::V0, reg::A0, 0xFF);
    let tl_done = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::V0, b'A' as i16);
    b.asm.bne(reg::T0, reg::ZERO, tl_done);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::V0, (b'Z' + 1) as i16);
    b.asm.beq(reg::T0, reg::ZERO, tl_done);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::V0, 32);
    b.asm.bind(tl_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h uchar look_ctype_table($a0 = c)
    b.asm.bind(lbl_look_ctype);
    b.la_reloc(reg::T0, lbl_ctype_table);
    b.asm.andi(reg::T1, reg::A0, 0xFF);
    b.asm.addu(reg::T0, reg::T0, reg::T1);
    b.asm.lbu(reg::V0, reg::T0, 0);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 09h void* get_ctype_table()
    b.asm.bind(lbl_get_ctype);
    b.la_reloc(reg::V0, lbl_ctype_table);
    b.asm.jr(reg::RA);
    b.asm.nop();
}

/// Emits memory operations: `memchr`, `memcmp`/`bcmp`, `memcpy`, `memmove`,
/// `memset`, `bcopy`, `bzero`, `wmemcopy`, and `wmemset`.
#[allow(clippy::too_many_arguments)]
fn emit_sysclib_mem_ops(
    b: &mut IrxBuilder,
    lbl_memchr: Label,
    lbl_memcmp: Label,
    lbl_memcpy: Label,
    lbl_memmove: Label,
    lbl_memset: Label,
    lbl_bcopy: Label,
    lbl_bzero: Label,
    lbl_wmemcopy: Label,
    lbl_wmemset: Label,
) {
    // 0Ah void* memchr($a0 = s, $a1 = c, $a2 = n)
    b.asm.bind(lbl_memchr);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.andi(reg::T1, reg::A1, 0xFF);
    b.asm.mov(reg::T2, reg::A2);
    let mchr_none = b.asm.new_label();
    let mchr_hit = b.asm.new_label();
    let mchr_loop = b.asm.here();
    b.asm.beq(reg::T2, reg::ZERO, mchr_none);
    b.asm.nop();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T2, reg::T2, -1); // fills load-delay slot
    b.asm.beq(reg::T3, reg::T1, mchr_hit);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, mchr_loop);
    b.asm.nop();
    b.asm.bind(mchr_hit);
    b.asm.mov(reg::V0, reg::T0);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(mchr_none);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Bh int memcmp / 0Fh int bcmp($a0 = p, $a1 = q, $a2 = size)
    b.asm.bind(lbl_memcmp);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.mov(reg::T1, reg::A1);
    b.asm.mov(reg::T2, reg::A2);
    let mcmp_eq = b.asm.new_label();
    let mcmp_diff = b.asm.new_label();
    let mcmp_loop = b.asm.here();
    b.asm.beq(reg::T2, reg::ZERO, mcmp_eq);
    b.asm.nop();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.lbu(reg::T4, reg::T1, 0);
    b.asm.addiu(reg::T2, reg::T2, -1); // fills load-delay slot
    b.asm.bne(reg::T3, reg::T4, mcmp_diff);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, mcmp_loop);
    b.asm.nop();
    b.asm.bind(mcmp_diff);
    b.asm.subu(reg::V0, reg::T3, reg::T4);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(mcmp_eq);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ch void* memcpy($a0 = dest, $a1 = src, $a2 = size)
    b.asm.bind(lbl_memcpy);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.mov(reg::T1, reg::A1);
    b.asm.mov(reg::T2, reg::A2);
    let mcpy_done = b.asm.new_label();
    let mcpy_loop = b.asm.here();
    b.asm.beq(reg::T2, reg::ZERO, mcpy_done);
    b.asm.nop();
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1); // fills load-delay slot
    b.asm.sb(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, mcpy_loop);
    b.asm.nop();
    b.asm.bind(mcpy_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Dh void* memmove($a0 = dest, $a1 = src, $a2 = size)
    b.asm.bind(lbl_memmove);
    b.asm.mov(reg::V0, reg::A0);
    let mmov_done = b.asm.new_label();
    b.asm.beq(reg::A2, reg::ZERO, mmov_done);
    b.asm.nop();
    b.asm.beq(reg::A0, reg::A1, mmov_done);
    b.asm.nop();
    // If dest < src (unsigned), copy forward; else copy backward.
    b.asm.sltu(reg::T3, reg::A0, reg::A1);
    b.asm.bne(reg::T3, reg::ZERO, lbl_memcpy);
    b.asm.nop();
    // Backward copy from end down to start.
    b.asm.addu(reg::T0, reg::A0, reg::A2);
    b.asm.addu(reg::T1, reg::A1, reg::A2);
    b.asm.mov(reg::T2, reg::A2);
    let mmov_back = b.asm.here();
    b.asm.beq(reg::T2, reg::ZERO, mmov_done);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, -1);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T2, reg::T2, -1); // fills load-delay slot
    b.asm.sb(reg::T3, reg::T0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, mmov_back);
    b.asm.nop();
    b.asm.bind(mmov_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Eh void* memset($a0 = ptr, $a1 = c, $a2 = size)
    b.asm.bind(lbl_memset);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.mov(reg::T2, reg::A2);
    let mset_done = b.asm.new_label();
    let mset_loop = b.asm.here();
    b.asm.beq(reg::T2, reg::ZERO, mset_done);
    b.asm.nop();
    b.asm.sb(reg::A1, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, mset_loop);
    b.asm.nop();
    b.asm.bind(mset_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 10h void bcopy($a0 = src, $a1 = dest, $a2 = size): swap args -> memmove.
    b.asm.bind(lbl_bcopy);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.mov(reg::A0, reg::A1);
    b.asm.mov(reg::A1, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_memmove);
    b.asm.nop();

    // 11h void bzero($a0 = ptr, $a1 = size): memset(ptr, 0, size).
    b.asm.bind(lbl_bzero);
    b.asm.mov(reg::A2, reg::A1);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_memset);
    b.asm.nop();

    // 28h void* wmemcopy($a0 = dest, $a1 = src, $a2 = size in bytes, provisional).
    b.asm.bind(lbl_wmemcopy);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.mov(reg::T1, reg::A1);
    b.asm.srl(reg::T2, reg::A2, 2);
    let wmc_done = b.asm.new_label();
    let wmc_loop = b.asm.here();
    b.asm.beq(reg::T2, reg::ZERO, wmc_done);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 4); // fills load-delay slot
    b.asm.sw(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, wmc_loop);
    b.asm.nop();
    b.asm.bind(wmc_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 29h void* wmemset($a0 = dest, $a1 = word, $a2 = size in bytes, provisional).
    b.asm.bind(lbl_wmemset);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.srl(reg::T2, reg::A2, 2);
    let wms_done = b.asm.new_label();
    let wms_loop = b.asm.here();
    b.asm.beq(reg::T2, reg::ZERO, wms_done);
    b.asm.nop();
    b.asm.sw(reg::A1, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, wms_loop);
    b.asm.nop();
    b.asm.bind(wms_done);
    b.asm.jr(reg::RA);
    b.asm.nop();
}

/// Emits string operations: `strcat`, `strchr`/`index`, `strcmp`, `strcpy`,
/// `strcspn`, `strlen`, `strncat`, `strncmp`, `strncpy`, `strpbrk`,
/// `strrchr`/`rindex`, `strspn`, `strstr`, `strtok`, and `strtok_r`.
#[allow(clippy::too_many_arguments)]
fn emit_sysclib_str_ops(
    b: &mut IrxBuilder,
    lbl_strcat: Label,
    lbl_strchr: Label,
    lbl_strcmp: Label,
    lbl_strcpy: Label,
    lbl_strcspn: Label,
    lbl_strlen: Label,
    lbl_strncat: Label,
    lbl_strncmp: Label,
    lbl_strncpy: Label,
    lbl_strpbrk: Label,
    lbl_strrchr: Label,
    lbl_strspn: Label,
    lbl_strstr: Label,
    lbl_strtok: Label,
    lbl_strtok_r: Label,
    lbl_strtok_state: Label,
) {
    // 14h char* strcat($a0 = dest, $a1 = src)
    b.asm.bind(lbl_strcat);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.mov(reg::T0, reg::A0);
    let scat_copy = b.asm.new_label();
    let scat_find = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, scat_copy);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, scat_find);
    b.asm.nop();
    b.asm.bind(scat_copy);
    b.asm.mov(reg::T1, reg::A1);
    let scat_loop = b.asm.here();
    b.asm.lbu(reg::T2, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1); // fills load-delay slot
    b.asm.sb(reg::T2, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.bne(reg::T2, reg::ZERO, scat_loop);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 15h char* strchr / 19h char* index($a0 = s, $a1 = c)
    b.asm.bind(lbl_strchr);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.andi(reg::T1, reg::A1, 0xFF);
    let schr_hit = b.asm.new_label();
    let schr_none = b.asm.new_label();
    let schr_loop = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::T1, schr_hit);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, schr_none);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, schr_loop);
    b.asm.nop();
    b.asm.bind(schr_hit);
    b.asm.mov(reg::V0, reg::T0);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(schr_none);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 16h int strcmp($a0 = p, $a1 = q)
    b.asm.bind(lbl_strcmp);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.mov(reg::T1, reg::A1);
    let scmp_done = b.asm.new_label();
    let scmp_loop = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::T3, scmp_done);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, scmp_done);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, scmp_loop);
    b.asm.nop();
    b.asm.bind(scmp_done);
    b.asm.subu(reg::V0, reg::T2, reg::T3);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 17h char* strcpy($a0 = dest, $a1 = src)
    b.asm.bind(lbl_strcpy);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.mov(reg::T1, reg::A1);
    let scpy_loop = b.asm.here();
    b.asm.lbu(reg::T2, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1); // fills load-delay slot
    b.asm.sb(reg::T2, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.bne(reg::T2, reg::ZERO, scpy_loop);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 18h size_t strcspn($a0 = s, $a1 = reject)
    b.asm.bind(lbl_strcspn);
    b.asm.mov(reg::T0, reg::A0);
    let cspn_done = b.asm.new_label();
    let cspn_next = b.asm.new_label();
    let cspn_outer = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.mov(reg::T1, reg::A1); // fills load-delay slot
    b.asm.beq(reg::T2, reg::ZERO, cspn_done);
    b.asm.nop();
    let cspn_inner = b.asm.here();
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1); // fills load-delay slot
    b.asm.beq(reg::T3, reg::ZERO, cspn_next);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::T3, cspn_done);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, cspn_inner);
    b.asm.nop();
    b.asm.bind(cspn_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, cspn_outer);
    b.asm.nop();
    b.asm.bind(cspn_done);
    b.asm.subu(reg::V0, reg::T0, reg::A0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Bh size_t strlen($a0 = s)
    b.asm.bind(lbl_strlen);
    b.asm.mov(reg::T0, reg::A0);
    let slen_done = b.asm.new_label();
    let slen_loop = b.asm.here();
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, slen_done);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, slen_loop);
    b.asm.nop();
    b.asm.bind(slen_done);
    b.asm.subu(reg::V0, reg::T0, reg::A0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Ch char* strncat($a0 = dest, $a1 = src, $a2 = size)
    b.asm.bind(lbl_strncat);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.mov(reg::T0, reg::A0);
    let sncat_copy = b.asm.new_label();
    let sncat_done = b.asm.new_label();
    let sncat_find = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, sncat_copy);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sncat_find);
    b.asm.nop();
    b.asm.bind(sncat_copy);
    b.asm.mov(reg::T1, reg::A1);
    b.asm.mov(reg::T3, reg::A2);
    let sncat_loop = b.asm.here();
    b.asm.beq(reg::T3, reg::ZERO, sncat_done);
    b.asm.nop();
    b.asm.lbu(reg::T2, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1); // fills load-delay slot
    b.asm.beq(reg::T2, reg::ZERO, sncat_done);
    b.asm.nop();
    b.asm.sb(reg::T2, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, sncat_loop);
    b.asm.nop();
    b.asm.bind(sncat_done);
    b.asm.sb(reg::ZERO, reg::T0, 0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Dh int strncmp($a0 = p, $a1 = q, $a2 = size)
    b.asm.bind(lbl_strncmp);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.mov(reg::T1, reg::A1);
    b.asm.mov(reg::T4, reg::A2);
    let sncmp_eq = b.asm.new_label();
    let sncmp_diff = b.asm.new_label();
    let sncmp_loop = b.asm.here();
    b.asm.beq(reg::T4, reg::ZERO, sncmp_eq);
    b.asm.nop();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T4, reg::T4, -1); // fills load-delay slot
    b.asm.bne(reg::T2, reg::T3, sncmp_diff);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, sncmp_eq);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sncmp_loop);
    b.asm.nop();
    b.asm.bind(sncmp_diff);
    b.asm.subu(reg::V0, reg::T2, reg::T3);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(sncmp_eq);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Eh char* strncpy($a0 = dest, $a1 = src, $a2 = size)
    b.asm.bind(lbl_strncpy);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.mov(reg::T1, reg::A1);
    b.asm.mov(reg::T3, reg::A2);
    let sncpy_pad = b.asm.new_label();
    let sncpy_done = b.asm.new_label();
    let sncpy_loop = b.asm.here();
    b.asm.beq(reg::T3, reg::ZERO, sncpy_done);
    b.asm.nop();
    b.asm.lbu(reg::T2, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1); // fills load-delay slot
    b.asm.sb(reg::T2, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.beq(reg::T2, reg::ZERO, sncpy_pad);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, sncpy_loop);
    b.asm.nop();
    b.asm.bind(sncpy_pad);
    b.asm.beq(reg::T3, reg::ZERO, sncpy_done);
    b.asm.nop();
    b.asm.sb(reg::ZERO, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, sncpy_pad);
    b.asm.nop();
    b.asm.bind(sncpy_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Fh char* strpbrk($a0 = s, $a1 = accept)
    b.asm.bind(lbl_strpbrk);
    b.asm.mov(reg::T0, reg::A0);
    let pbrk_none = b.asm.new_label();
    let pbrk_hit = b.asm.new_label();
    let pbrk_next = b.asm.new_label();
    let pbrk_outer = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.mov(reg::T1, reg::A1); // fills load-delay slot
    b.asm.beq(reg::T2, reg::ZERO, pbrk_none);
    b.asm.nop();
    let pbrk_inner = b.asm.here();
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1); // fills load-delay slot
    b.asm.beq(reg::T3, reg::ZERO, pbrk_next);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::T3, pbrk_hit);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, pbrk_inner);
    b.asm.nop();
    b.asm.bind(pbrk_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, pbrk_outer);
    b.asm.nop();
    b.asm.bind(pbrk_hit);
    b.asm.mov(reg::V0, reg::T0);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(pbrk_none);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 20h char* strrchr / 1Ah char* rindex($a0 = s, $a1 = c)
    b.asm.bind(lbl_strrchr);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.andi(reg::T1, reg::A1, 0xFF);
    b.asm.mov(reg::V0, reg::ZERO);
    let srchr_done = b.asm.new_label();
    let srchr_no = b.asm.new_label();
    let srchr_loop = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::T1, srchr_no);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::T0);
    b.asm.bind(srchr_no);
    b.asm.beq(reg::T2, reg::ZERO, srchr_done);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, srchr_loop);
    b.asm.nop();
    b.asm.bind(srchr_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 21h size_t strspn($a0 = s, $a1 = accept)
    b.asm.bind(lbl_strspn);
    b.asm.mov(reg::T0, reg::A0);
    let spn_done = b.asm.new_label();
    let spn_next = b.asm.new_label();
    let spn_outer = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.mov(reg::T1, reg::A1); // fills load-delay slot
    b.asm.beq(reg::T2, reg::ZERO, spn_done);
    b.asm.nop();
    let spn_inner = b.asm.here();
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1); // fills load-delay slot
    b.asm.beq(reg::T3, reg::ZERO, spn_done);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::T3, spn_next);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, spn_inner);
    b.asm.nop();
    b.asm.bind(spn_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, spn_outer);
    b.asm.nop();
    b.asm.bind(spn_done);
    b.asm.subu(reg::V0, reg::T0, reg::A0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 22h char* strstr($a0 = haystack, $a1 = needle)
    b.asm.bind(lbl_strstr);
    b.asm.lbu(reg::T4, reg::A1, 0);
    b.asm.mov(reg::T0, reg::A0); // fills load-delay slot
    let sstr_hit = b.asm.new_label();
    let sstr_none = b.asm.new_label();
    let sstr_next = b.asm.new_label();
    b.asm.beq(reg::T4, reg::ZERO, sstr_hit); // empty needle matches start
    b.asm.nop();
    let sstr_outer = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, sstr_none);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::T4, sstr_next);
    b.asm.nop();
    // First char matched; compare remaining needle bytes.
    b.asm.mov(reg::T1, reg::T0);
    b.asm.mov(reg::T3, reg::A1);
    let sstr_inner = b.asm.here();
    b.asm.lbu(reg::T5, reg::T3, 0);
    b.asm.lbu(reg::T6, reg::T1, 0);
    b.asm.nop();
    b.asm.beq(reg::T5, reg::ZERO, sstr_hit);
    b.asm.nop();
    b.asm.bne(reg::T5, reg::T6, sstr_next);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sstr_inner);
    b.asm.nop();
    b.asm.bind(sstr_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sstr_outer);
    b.asm.nop();
    b.asm.bind(sstr_hit);
    b.asm.mov(reg::V0, reg::T0);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(sstr_none);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 23h char* strtok($a0 = s, $a1 = delim): delegates to strtok_r with static word.
    b.asm.bind(lbl_strtok);
    b.la_reloc(reg::A2, lbl_strtok_state);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_strtok_r);
    b.asm.nop();

    // 2Bh char* strtok_r($a0 = s, $a1 = delim, $a2 = lasts):
    // Handles NULL `delim` safely (treated as empty delimiter string).
    b.asm.bind(lbl_strtok_r);
    let tok_null = b.asm.new_label();
    b.asm.beq(reg::A2, reg::ZERO, tok_null);
    b.asm.nop();
    b.asm.mov(reg::T0, reg::A0);
    let tok_have_s = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, tok_have_s);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A2, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, tok_null);
    b.asm.nop();
    b.asm.bind(tok_have_s);

    // 1. Skip leading delimiter bytes.
    let tok_start_found = b.asm.new_label();
    let tok_skip_outer = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.mov(reg::T1, reg::A1); // fills load-delay slot
    let tok_exhausted = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, tok_exhausted);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, tok_start_found);
    b.asm.nop();
    let tok_skip_inner = b.asm.here();
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1); // fills load-delay slot
    b.asm.beq(reg::T3, reg::ZERO, tok_start_found);
    b.asm.nop();
    let tok_skip_adv = b.asm.new_label();
    b.asm.beq(reg::T2, reg::T3, tok_skip_adv);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, tok_skip_inner);
    b.asm.nop();
    b.asm.bind(tok_skip_adv);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, tok_skip_outer);
    b.asm.nop();

    // 2. Remember token start in `$v0` and scan until NUL or delimiter.
    b.asm.bind(tok_start_found);
    b.asm.mov(reg::V0, reg::T0);
    let tok_end_nul = b.asm.new_label();
    let tok_end_delim = b.asm.new_label();
    let tok_scan_adv = b.asm.new_label();
    let tok_scan_outer = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.mov(reg::T1, reg::A1); // fills load-delay slot
    b.asm.beq(reg::T2, reg::ZERO, tok_end_nul);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, tok_scan_adv);
    b.asm.nop();
    let tok_scan_inner = b.asm.here();
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1); // fills load-delay slot
    b.asm.beq(reg::T3, reg::ZERO, tok_scan_adv);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::T3, tok_end_delim);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, tok_scan_inner);
    b.asm.nop();
    b.asm.bind(tok_scan_adv);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, tok_scan_outer);
    b.asm.nop();

    b.asm.bind(tok_end_delim);
    b.asm.sb(reg::ZERO, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::A2, 0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(tok_end_nul);
    b.asm.sw(reg::ZERO, reg::A2, 0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(tok_exhausted);
    b.asm.sw(reg::ZERO, reg::A2, 0);
    b.asm.bind(tok_null);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
}

/// Emits numeric string conversions: `strtol` / `strtoul` and `atob`.
fn emit_sysclib_num_ops(b: &mut IrxBuilder, lbl_strtol: Label, lbl_atob: Label) {
    // 24h long strtol / 26h ulong strtoul($a0 = s, $a1 = endptr, $a2 = base)
    b.asm.bind(lbl_strtol);
    b.asm.mov(reg::T0, reg::A0); // cursor
    b.asm.mov(reg::T5, reg::ZERO); // neg flag
    b.asm.mov(reg::T6, reg::A2); // base
    b.asm.mov(reg::T7, reg::ZERO); // acc
    b.asm.mov(reg::T8, reg::ZERO); // any_digit

    let stl_invalid = b.asm.new_label();
    let stl_ws_done = b.asm.new_label();
    let stl_ws_adv = b.asm.new_label();
    // Skip leading ASCII whitespace (' ' or 0x09..=0x0D).
    let stl_ws_loop = b.asm.here();
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b' ' as i16);
    b.asm.beq(reg::T1, reg::T2, stl_ws_adv);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T1, -0x09);
    b.asm.sltiu(reg::T2, reg::T2, 5); // 0x09..=0x0D
    b.asm.beq(reg::T2, reg::ZERO, stl_ws_done);
    b.asm.nop();
    b.asm.bind(stl_ws_adv);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, stl_ws_loop);
    b.asm.nop();
    b.asm.bind(stl_ws_done);

    // Optional '+' or '-' sign.
    let stl_chk_plus = b.asm.new_label();
    let stl_sign_done = b.asm.new_label();
    b.asm.addiu(reg::T2, reg::ZERO, b'-' as i16);
    b.asm.bne(reg::T1, reg::T2, stl_chk_plus);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, stl_sign_done);
    b.asm.nop();
    b.asm.bind(stl_chk_plus);
    b.asm.addiu(reg::T2, reg::ZERO, b'+' as i16);
    b.asm.bne(reg::T1, reg::T2, stl_sign_done);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.bind(stl_sign_done);

    // Validate/auto-detect base (0 or 2..=36).
    let stl_base_nonzero = b.asm.new_label();
    let stl_base_ready = b.asm.new_label();
    let stl_try_0x = b.asm.new_label();
    b.asm.bne(reg::T6, reg::ZERO, stl_base_nonzero);
    b.asm.nop();
    // base == 0: inspect leading '0' / '0x' / '0X'.
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.addiu(reg::T2, reg::ZERO, b'0' as i16); // fills load-delay slot
    let stl_base_10 = b.asm.new_label();
    b.asm.bne(reg::T1, reg::T2, stl_base_10);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::ZERO, 8);
    // Check if followed by 'x'/'X' AND a valid hex digit.
    b.asm.beq(reg::ZERO, reg::ZERO, stl_try_0x);
    b.asm.nop();
    b.asm.bind(stl_base_10);
    b.asm.addiu(reg::T6, reg::ZERO, 10);
    b.asm.beq(reg::ZERO, reg::ZERO, stl_base_ready);
    b.asm.nop();

    b.asm.bind(stl_base_nonzero);
    b.asm.sltiu(reg::T2, reg::T6, 2);
    b.asm.bne(reg::T2, reg::ZERO, stl_invalid);
    b.asm.nop();
    b.asm.sltiu(reg::T2, reg::T6, 37);
    b.asm.beq(reg::T2, reg::ZERO, stl_invalid);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 16);
    b.asm.bne(reg::T6, reg::T2, stl_base_ready);
    b.asm.nop();

    // Shared optional "0x"/"0X" skip when base == 16 or base == 0 (currently T6 == 8).
    b.asm.bind(stl_try_0x);
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.addiu(reg::T2, reg::ZERO, b'0' as i16); // fills load-delay slot
    b.asm.bne(reg::T1, reg::T2, stl_base_ready);
    b.asm.nop();
    b.asm.lbu(reg::T1, reg::T0, 1);
    b.asm.nop();
    b.asm.ori(reg::T1, reg::T1, 0x20); // lowercase ASCII
    b.asm.addiu(reg::T2, reg::ZERO, b'x' as i16);
    b.asm.bne(reg::T1, reg::T2, stl_base_ready);
    b.asm.nop();
    // Peek byte +2 to confirm it is a valid hex digit before skipping "0x".
    b.asm.lbu(reg::T1, reg::T0, 2);
    b.asm.nop();
    let stl_is_hex = b.asm.new_label();
    b.asm.addiu(reg::T2, reg::T1, -(b'0' as i16));
    b.asm.sltiu(reg::T3, reg::T2, 10);
    b.asm.bne(reg::T3, reg::ZERO, stl_is_hex);
    b.asm.nop();
    b.asm.ori(reg::T1, reg::T1, 0x20);
    b.asm.addiu(reg::T2, reg::T1, -(b'a' as i16));
    b.asm.sltiu(reg::T3, reg::T2, 6);
    b.asm.beq(reg::T3, reg::ZERO, stl_base_ready);
    b.asm.nop();
    b.asm.bind(stl_is_hex);
    b.asm.addiu(reg::T6, reg::ZERO, 16);
    b.asm.addiu(reg::T0, reg::T0, 2);

    // Digit parsing loop.
    b.asm.bind(stl_base_ready);
    let stl_done = b.asm.new_label();
    let stl_got_digit = b.asm.new_label();
    let stl_loop = b.asm.here();
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T1, -(b'0' as i16));
    b.asm.sltiu(reg::T3, reg::T2, 10);
    b.asm.bne(reg::T3, reg::ZERO, stl_got_digit);
    b.asm.nop();
    b.asm.ori(reg::T1, reg::T1, 0x20);
    b.asm.addiu(reg::T2, reg::T1, -(b'a' as i16));
    b.asm.sltiu(reg::T3, reg::T2, 26);
    b.asm.beq(reg::T3, reg::ZERO, stl_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T2, 10);

    b.asm.bind(stl_got_digit);
    b.asm.sltu(reg::T3, reg::T2, reg::T6); // digit < base?
    b.asm.beq(reg::T3, reg::ZERO, stl_done);
    b.asm.nop();
    emit_multu(&mut b.asm, reg::T7, reg::T6);
    b.asm.mflo(reg::T7);
    b.asm.addu(reg::T7, reg::T7, reg::T2);
    b.asm.addiu(reg::T8, reg::ZERO, 1);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, stl_loop);
    b.asm.nop();

    b.asm.bind(stl_done);
    let stl_no_end = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, stl_no_end);
    b.asm.nop();
    let stl_store_orig = b.asm.new_label();
    b.asm.beq(reg::T8, reg::ZERO, stl_store_orig);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::A1, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, stl_no_end);
    b.asm.nop();
    b.asm.bind(stl_store_orig);
    b.asm.sw(reg::A0, reg::A1, 0);

    b.asm.bind(stl_no_end);
    b.asm.mov(reg::V0, reg::T7);
    let stl_ret = b.asm.new_label();
    b.asm.beq(reg::T5, reg::ZERO, stl_ret);
    b.asm.nop();
    b.asm.subu(reg::V0, reg::ZERO, reg::V0);
    b.asm.bind(stl_ret);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(stl_invalid);
    let stl_inv_ret = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, stl_inv_ret);
    b.asm.nop();
    b.asm.sw(reg::A0, reg::A1, 0);
    b.asm.bind(stl_inv_ret);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 25h char* atob($a0 = s, $a1 = int *i): parses auto-base integer via strtol.
    b.asm.bind(lbl_atob);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.mov(reg::S0, reg::A1); // int *i
    b.asm.addiu(reg::A1, reg::SP, 24); // &endptr
    b.asm.mov(reg::A2, reg::ZERO); // base = 0
    b.jal_reloc(lbl_strtol);
    b.asm.nop();
    let atob_no_out = b.asm.new_label();
    b.asm.beq(reg::S0, reg::ZERO, atob_no_out);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.bind(atob_no_out);
    b.asm.lw(reg::V0, reg::SP, 24); // endptr
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();
}

/// Emits `prnt`, `sprintf`, and `vsprintf` formatting routines.
///
/// Supports `%s`, `%c`, `%d`/`%i`, `%u`, `%o`, `%x`/`%X`, `%p`, `%%`,
/// flags (`-`, `+`, `' '`, `0`, `#`), width (literal or `*`), precision
/// (`.N` or `.*`), and `l`/`h` length modifiers.
fn emit_sysclib_fmt_ops(
    b: &mut IrxBuilder,
    lbl_prnt: Label,
    lbl_sprintf: Label,
    lbl_vsprintf: Label,
    lbl_str_null: Label,
) {
    let lbl_prnt_putc = b.asm.new_label();
    let lbl_prnt_repeat = b.asm.new_label();
    let lbl_buf_putc = b.asm.new_label();

    // Internal callback for `vsprintf`: writes byte `$a1` through cursor `*$a0` and advances it.
    b.asm.bind(lbl_buf_putc);
    b.asm.lw(reg::T0, reg::A0, 0);
    b.asm.nop();
    b.asm.sb(reg::A1, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::A0, 0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 13h int sprintf($a0 = str, $a1 = fmt, ...):
    // MIPS o32 varargs: spill $a2/$a3 into caller's home slots at 8($sp)/12($sp),
    // then tail-call vsprintf(str, fmt, $sp + 8).
    b.asm.bind(lbl_sprintf);
    b.asm.sw(reg::A2, reg::SP, 8);
    b.asm.sw(reg::A3, reg::SP, 12);
    b.asm.addiu(reg::A2, reg::SP, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_vsprintf);
    b.asm.nop();

    // 2Ah int vsprintf($a0 = str, $a1 = fmt, $a2 = ap)
    b.asm.bind(lbl_vsprintf);
    let vs_zero = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, vs_zero);
    b.asm.nop();
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.sw(reg::A0, reg::SP, 16); // cursor = str
    b.asm.mov(reg::A3, reg::A2); // ap
    b.asm.mov(reg::A2, reg::A1); // fmt
    b.asm.addiu(reg::A1, reg::SP, 16); // ctx = &cursor
    b.la_reloc(reg::A0, lbl_buf_putc);
    b.jal_reloc(lbl_prnt);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::SP, 16); // cursor
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.sb(reg::ZERO, reg::T0, 0); // NUL terminate (T0 ready after lw $ra)
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(vs_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Internal helper `prnt_putc($a1 = ch)`: calls `func($s1, ch)` and increments `$s4`.
    // Preserves $s0..$s7 and $fp (assuming `func` follows MIPS o32 ABI).
    b.asm.bind(lbl_prnt_putc);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.andi(reg::A1, reg::A1, 0xFF);
    b.asm.jalr(reg::RA, reg::S0);
    b.asm.nop();
    b.asm.addiu(reg::S4, reg::S4, 1);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24); // fills load-delay slot of $ra
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Internal helper `prnt_repeat($a0 = count, $a1 = ch)`: emits `ch` `count` times.
    // Saves/uses $s6/$s7 (untouched by `prnt_putc`).
    b.asm.bind(lbl_prnt_repeat);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S6, reg::SP, 16);
    b.asm.sw(reg::S7, reg::SP, 20);
    b.asm.sw(reg::RA, reg::SP, 24);
    b.asm.mov(reg::S6, reg::A0);
    b.asm.mov(reg::S7, reg::A1);
    let rep_done = b.asm.new_label();
    let rep_loop = b.asm.here();
    b.asm.blez(reg::S6, rep_done);
    b.asm.nop();
    b.asm.mov(reg::A1, reg::S7);
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.addiu(reg::S6, reg::S6, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, rep_loop);
    b.asm.nop();
    b.asm.bind(rep_done);
    b.asm.lw(reg::S6, reg::SP, 16);
    b.asm.lw(reg::S7, reg::SP, 20);
    b.asm.lw(reg::RA, reg::SP, 24);
    b.asm.addiu(reg::SP, reg::SP, 32); // fills load-delay slot of $ra
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 12h int prnt($a0 = func, $a1 = ctx, $a2 = fmt, $a3 = ap)
    // Stack frame (112 bytes):
    //   0..15:  outgoing arg home
    //   16..47: 32-byte reversed digit buffer
    //   48..87: saved $s0..$s7, $fp, $ra
    //   88:     pad_spaces
    //   92:     prec_zeros
    //   96:     sign_char (0 / '-' / '+' / ' ')
    //   100:    prefix_code (0=none, 1="0", 2="0x", 3="0X")
    //   104:    ndigits / str_ptr
    //   108:    char_val / str_len
    b.asm.bind(lbl_prnt);
    let prnt_null = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, prnt_null);
    b.asm.nop();
    b.asm.beq(reg::A2, reg::ZERO, prnt_null);
    b.asm.nop();

    b.asm.addiu(reg::SP, reg::SP, -112);
    b.asm.sw(reg::S0, reg::SP, 48);
    b.asm.sw(reg::S1, reg::SP, 52);
    b.asm.sw(reg::S2, reg::SP, 56);
    b.asm.sw(reg::S3, reg::SP, 60);
    b.asm.sw(reg::S4, reg::SP, 64);
    b.asm.sw(reg::S5, reg::SP, 68);
    b.asm.sw(reg::S6, reg::SP, 72);
    b.asm.sw(reg::S7, reg::SP, 76);
    b.asm.sw(reg::FP, reg::SP, 80);
    b.asm.sw(reg::RA, reg::SP, 84);

    b.asm.mov(reg::S0, reg::A0); // func
    b.asm.mov(reg::S1, reg::A1); // ctx
    b.asm.mov(reg::S2, reg::A2); // fmt cursor
    b.asm.mov(reg::S3, reg::A3); // ap cursor
    b.asm.mov(reg::S4, reg::ZERO); // emitted char count

    let prnt_done = b.asm.new_label();
    let prnt_spec = b.asm.new_label();
    let prnt_main = b.asm.here();
    b.asm.lbu(reg::T0, reg::S2, 0);
    b.asm.addiu(reg::T1, reg::ZERO, b'%' as i16); // fills load-delay slot
    b.asm.beq(reg::T0, reg::ZERO, prnt_done);
    b.asm.nop();
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.beq(reg::T0, reg::T1, prnt_spec);
    b.asm.nop();
    b.asm.mov(reg::A1, reg::T0);
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, prnt_main);
    b.asm.nop();

    // Parse format specifier: flags, width, .precision, length, conversion.
    b.asm.bind(prnt_spec);
    b.asm.mov(reg::S5, reg::ZERO); // flags: 1='-', 2='+', 4=' ', 8='0', 16='#', 32=has_prec
    b.asm.mov(reg::S6, reg::ZERO); // width
    b.asm.mov(reg::S7, reg::ZERO); // precision

    let flg_loop = b.asm.here();
    b.asm.lbu(reg::T0, reg::S2, 0);
    b.asm.nop();
    for (ch, bit) in [(b'-', 1u16), (b'+', 2u16), (b' ', 4u16), (b'0', 8u16), (b'#', 16u16)] {
        let next_chk = b.asm.new_label();
        b.asm.addiu(reg::T1, reg::ZERO, i16::from(ch));
        b.asm.bne(reg::T0, reg::T1, next_chk);
        b.asm.nop();
        b.asm.ori(reg::S5, reg::S5, bit);
        b.asm.addiu(reg::S2, reg::S2, 1);
        b.asm.beq(reg::ZERO, reg::ZERO, flg_loop);
        b.asm.nop();
        b.asm.bind(next_chk);
    }

    // Parse width ('*' or decimal digits).
    let wid_digits = b.asm.new_label();
    let wid_done = b.asm.new_label();
    b.asm.addiu(reg::T1, reg::ZERO, b'*' as i16);
    b.asm.bne(reg::T0, reg::T1, wid_digits);
    b.asm.nop();
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.lw(reg::S6, reg::S3, 0);
    b.asm.addiu(reg::S3, reg::S3, 4); // fills load-delay slot
    b.asm.bgez(reg::S6, wid_done);
    b.asm.nop();
    b.asm.subu(reg::S6, reg::ZERO, reg::S6);
    b.asm.ori(reg::S5, reg::S5, 1); // negative '*' width enables '-'
    b.asm.beq(reg::ZERO, reg::ZERO, wid_done);
    b.asm.nop();

    b.asm.bind(wid_digits);
    let wid_loop = b.asm.here();
    b.asm.lbu(reg::T0, reg::S2, 0);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::T0, -(b'0' as i16));
    b.asm.sltiu(reg::T2, reg::T1, 10);
    b.asm.beq(reg::T2, reg::ZERO, wid_done);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::S6, 3);
    b.asm.sll(reg::T4, reg::S6, 1);
    b.asm.addu(reg::S6, reg::T3, reg::T4);
    b.asm.addu(reg::S6, reg::S6, reg::T1);
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, wid_loop);
    b.asm.nop();
    b.asm.bind(wid_done);

    // Parse optional precision ('.' followed by '*' or decimal digits).
    let prec_done = b.asm.new_label();
    b.asm.lbu(reg::T0, reg::S2, 0);
    b.asm.addiu(reg::T1, reg::ZERO, b'.' as i16); // fills load-delay slot
    b.asm.bne(reg::T0, reg::T1, prec_done);
    b.asm.nop();
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.ori(reg::S5, reg::S5, 32); // has_prec = 1
    b.asm.lbu(reg::T0, reg::S2, 0);
    b.asm.addiu(reg::T1, reg::ZERO, b'*' as i16); // fills load-delay slot
    let prec_digits = b.asm.new_label();
    b.asm.bne(reg::T0, reg::T1, prec_digits);
    b.asm.nop();
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.lw(reg::S7, reg::S3, 0);
    b.asm.addiu(reg::S3, reg::S3, 4); // fills load-delay slot
    b.asm.bgez(reg::S7, prec_done);
    b.asm.nop();
    // Negative '*' precision is ignored (clear has_prec).
    b.asm.andi(reg::S5, reg::S5, !32u16);
    b.asm.mov(reg::S7, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, prec_done);
    b.asm.nop();

    b.asm.bind(prec_digits);
    let prec_loop = b.asm.here();
    b.asm.lbu(reg::T0, reg::S2, 0);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::T0, -(b'0' as i16));
    b.asm.sltiu(reg::T2, reg::T1, 10);
    b.asm.beq(reg::T2, reg::ZERO, prec_done);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::S7, 3);
    b.asm.sll(reg::T4, reg::S7, 1);
    b.asm.addu(reg::S7, reg::T3, reg::T4);
    b.asm.addu(reg::S7, reg::S7, reg::T1);
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, prec_loop);
    b.asm.nop();
    b.asm.bind(prec_done);

    // Skip optional length modifiers ('l', 'h', 'z').
    let len_loop = b.asm.here();
    b.asm.lbu(reg::T0, reg::S2, 0);
    b.asm.nop();
    for ch in *b"lhz" {
        let not_this = b.asm.new_label();
        b.asm.addiu(reg::T1, reg::ZERO, i16::from(ch));
        b.asm.bne(reg::T0, reg::T1, not_this);
        b.asm.nop();
        b.asm.addiu(reg::S2, reg::S2, 1);
        b.asm.beq(reg::ZERO, reg::ZERO, len_loop);
        b.asm.nop();
        b.asm.bind(not_this);
    }

    // Read conversion character (`$t0`).
    b.asm.beq(reg::T0, reg::ZERO, prnt_done);
    b.asm.nop();
    b.asm.addiu(reg::S2, reg::S2, 1);

    let conv_c = b.asm.new_label();
    let conv_s = b.asm.new_label();
    let conv_d = b.asm.new_label();
    let conv_u = b.asm.new_label();
    let conv_o = b.asm.new_label();
    let conv_x = b.asm.new_label();
    let conv_upper_x = b.asm.new_label();
    let conv_p = b.asm.new_label();
    let conv_other = b.asm.new_label();

    // '%%'
    b.asm.addiu(reg::T1, reg::ZERO, b'%' as i16);
    let chk_c = b.asm.new_label();
    b.asm.bne(reg::T0, reg::T1, chk_c);
    b.asm.nop();
    b.asm.addiu(reg::A1, reg::ZERO, b'%' as i16);
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, prnt_main);
    b.asm.nop();

    b.asm.bind(chk_c);
    for (ch, target) in [
        (b'c', conv_c),
        (b's', conv_s),
        (b'd', conv_d),
        (b'i', conv_d),
        (b'u', conv_u),
        (b'o', conv_o),
        (b'x', conv_x),
        (b'X', conv_upper_x),
        (b'p', conv_p),
    ] {
        b.asm.addiu(reg::T1, reg::ZERO, i16::from(ch));
        b.asm.beq(reg::T0, reg::T1, target);
        b.asm.nop();
    }
    b.asm.beq(reg::ZERO, reg::ZERO, conv_other);
    b.asm.nop();

    // Unknown specifier: emit '%' then the character verbatim.
    b.asm.bind(conv_other);
    b.asm.sw(reg::T0, reg::SP, 108);
    b.asm.addiu(reg::A1, reg::ZERO, b'%' as i16);
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.lw(reg::A1, reg::SP, 108);
    b.asm.nop();
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, prnt_main);
    b.asm.nop();

    // '%c': single character with optional width / left-align.
    b.asm.bind(conv_c);
    b.asm.lw(reg::T0, reg::S3, 0);
    b.asm.addiu(reg::S3, reg::S3, 4); // fills load-delay slot
    b.asm.andi(reg::T0, reg::T0, 0xFF);
    b.asm.sw(reg::T0, reg::SP, 108);
    b.asm.addiu(reg::T1, reg::S6, -1);
    let c_pad_ok = b.asm.new_label();
    b.asm.bgez(reg::T1, c_pad_ok);
    b.asm.nop();
    b.asm.mov(reg::T1, reg::ZERO);
    b.asm.bind(c_pad_ok);
    b.asm.sw(reg::T1, reg::SP, 88);
    b.asm.andi(reg::T2, reg::S5, 1); // left-align?
    let c_emit = b.asm.new_label();
    b.asm.bne(reg::T2, reg::ZERO, c_emit);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::T1);
    b.asm.addiu(reg::A1, reg::ZERO, b' ' as i16);
    b.jal_reloc(lbl_prnt_repeat);
    b.asm.nop();
    b.asm.bind(c_emit);
    b.asm.lw(reg::A1, reg::SP, 108);
    b.asm.nop();
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.andi(reg::T2, reg::S5, 1);
    b.asm.beq(reg::T2, reg::ZERO, prnt_main);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::SP, 88);
    b.asm.addiu(reg::A1, reg::ZERO, b' ' as i16); // fills load-delay slot
    b.jal_reloc(lbl_prnt_repeat);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, prnt_main);
    b.asm.nop();

    // '%s': string with optional precision cap, width, and left-align.
    b.asm.bind(conv_s);
    b.asm.lw(reg::T0, reg::S3, 0);
    b.asm.addiu(reg::S3, reg::S3, 4); // fills load-delay slot
    let s_not_null = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, s_not_null);
    b.asm.nop();
    b.la_reloc(reg::T0, lbl_str_null);
    b.asm.bind(s_not_null);
    b.asm.sw(reg::T0, reg::SP, 104); // str_ptr
    // Measure length up to NUL (and up to precision if has_prec).
    b.asm.mov(reg::T1, reg::ZERO); // len
    b.asm.andi(reg::T2, reg::S5, 32); // has_prec
    let s_len_done = b.asm.new_label();
    let s_len_loop = b.asm.here();
    let s_no_cap = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, s_no_cap);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::T1, reg::S7); // len < prec?
    b.asm.beq(reg::T3, reg::ZERO, s_len_done);
    b.asm.nop();
    b.asm.bind(s_no_cap);
    b.asm.addu(reg::T4, reg::T0, reg::T1);
    b.asm.lbu(reg::T5, reg::T4, 0);
    b.asm.nop();
    b.asm.beq(reg::T5, reg::ZERO, s_len_done);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, s_len_loop);
    b.asm.nop();
    b.asm.bind(s_len_done);
    b.asm.sw(reg::T1, reg::SP, 108); // str_len
    // pad = max(0, width - len)
    b.asm.subu(reg::T3, reg::S6, reg::T1);
    let s_pad_ok = b.asm.new_label();
    b.asm.bgez(reg::T3, s_pad_ok);
    b.asm.nop();
    b.asm.mov(reg::T3, reg::ZERO);
    b.asm.bind(s_pad_ok);
    b.asm.sw(reg::T3, reg::SP, 88); // pad_spaces
    // Left space padding if not '-'.
    b.asm.andi(reg::T4, reg::S5, 1);
    let s_emit = b.asm.new_label();
    b.asm.bne(reg::T4, reg::ZERO, s_emit);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::T3);
    b.asm.addiu(reg::A1, reg::ZERO, b' ' as i16);
    b.jal_reloc(lbl_prnt_repeat);
    b.asm.nop();
    // Emit `str_len` bytes from `str_ptr` using `$fp` as remaining count.
    b.asm.bind(s_emit);
    b.asm.lw(reg::FP, reg::SP, 108);
    b.asm.nop();
    let s_after_chars = b.asm.new_label();
    let s_char_loop = b.asm.here();
    b.asm.blez(reg::FP, s_after_chars);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::SP, 104);
    b.asm.nop();
    b.asm.lbu(reg::A1, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1); // fills load-delay slot
    b.asm.sw(reg::T0, reg::SP, 104);
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.addiu(reg::FP, reg::FP, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, s_char_loop);
    b.asm.nop();
    b.asm.bind(s_after_chars);
    b.asm.andi(reg::T4, reg::S5, 1);
    b.asm.beq(reg::T4, reg::ZERO, prnt_main);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::SP, 88);
    b.asm.addiu(reg::A1, reg::ZERO, b' ' as i16); // fills load-delay slot
    b.jal_reloc(lbl_prnt_repeat);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, prnt_main);
    b.asm.nop();

    // Shared integer formatting setup:
    //   $t0 = unsigned value, $t1 = base (8/10/16), $t2 = upper (0/1),
    //   96($sp) = sign_char, 100($sp) = prefix_code.
    let fmt_int = b.asm.new_label();

    // '%d' / '%i'
    b.asm.bind(conv_d);
    b.asm.lw(reg::T0, reg::S3, 0);
    b.asm.addiu(reg::S3, reg::S3, 4); // fills load-delay slot
    b.asm.sw(reg::ZERO, reg::SP, 100); // no prefix
    b.asm.mov(reg::T3, reg::ZERO); // sign_char
    let d_nonneg = b.asm.new_label();
    let d_sign_done = b.asm.new_label();
    b.asm.bgez(reg::T0, d_nonneg);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, b'-' as i16);
    b.asm.subu(reg::T0, reg::ZERO, reg::T0); // safe even for INT_MIN
    b.asm.beq(reg::ZERO, reg::ZERO, d_sign_done);
    b.asm.nop();
    b.asm.bind(d_nonneg);
    b.asm.andi(reg::T4, reg::S5, 2); // '+' flag
    let d_chk_sp = b.asm.new_label();
    b.asm.beq(reg::T4, reg::ZERO, d_chk_sp);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, b'+' as i16);
    b.asm.beq(reg::ZERO, reg::ZERO, d_sign_done);
    b.asm.nop();
    b.asm.bind(d_chk_sp);
    b.asm.andi(reg::T4, reg::S5, 4); // ' ' flag
    b.asm.beq(reg::T4, reg::ZERO, d_sign_done);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, b' ' as i16);
    b.asm.bind(d_sign_done);
    b.asm.sw(reg::T3, reg::SP, 96);
    b.asm.addiu(reg::T1, reg::ZERO, 10);
    b.asm.mov(reg::T2, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, fmt_int);
    b.asm.nop();

    // '%u'
    b.asm.bind(conv_u);
    b.asm.lw(reg::T0, reg::S3, 0);
    b.asm.addiu(reg::S3, reg::S3, 4);
    b.asm.sw(reg::ZERO, reg::SP, 96);
    b.asm.sw(reg::ZERO, reg::SP, 100);
    b.asm.addiu(reg::T1, reg::ZERO, 10);
    b.asm.mov(reg::T2, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, fmt_int);
    b.asm.nop();

    // '%o'
    b.asm.bind(conv_o);
    b.asm.lw(reg::T0, reg::S3, 0);
    b.asm.addiu(reg::S3, reg::S3, 4);
    b.asm.sw(reg::ZERO, reg::SP, 96);
    b.asm.mov(reg::T3, reg::ZERO);
    let o_no_alt = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, o_no_alt);
    b.asm.nop();
    b.asm.andi(reg::T4, reg::S5, 16); // '#' flag
    b.asm.beq(reg::T4, reg::ZERO, o_no_alt);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, 1); // "0"
    b.asm.bind(o_no_alt);
    b.asm.sw(reg::T3, reg::SP, 100);
    b.asm.addiu(reg::T1, reg::ZERO, 8);
    b.asm.mov(reg::T2, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, fmt_int);
    b.asm.nop();

    // '%x'
    b.asm.bind(conv_x);
    b.asm.lw(reg::T0, reg::S3, 0);
    b.asm.addiu(reg::S3, reg::S3, 4);
    b.asm.sw(reg::ZERO, reg::SP, 96);
    b.asm.mov(reg::T3, reg::ZERO);
    let x_no_alt = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, x_no_alt);
    b.asm.nop();
    b.asm.andi(reg::T4, reg::S5, 16);
    b.asm.beq(reg::T4, reg::ZERO, x_no_alt);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, 2); // "0x"
    b.asm.bind(x_no_alt);
    b.asm.sw(reg::T3, reg::SP, 100);
    b.asm.addiu(reg::T1, reg::ZERO, 16);
    b.asm.mov(reg::T2, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, fmt_int);
    b.asm.nop();

    // '%X'
    b.asm.bind(conv_upper_x);
    b.asm.lw(reg::T0, reg::S3, 0);
    b.asm.addiu(reg::S3, reg::S3, 4);
    b.asm.sw(reg::ZERO, reg::SP, 96);
    b.asm.mov(reg::T3, reg::ZERO);
    let ux_no_alt = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, ux_no_alt);
    b.asm.nop();
    b.asm.andi(reg::T4, reg::S5, 16);
    b.asm.beq(reg::T4, reg::ZERO, ux_no_alt);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, 3); // "0X"
    b.asm.bind(ux_no_alt);
    b.asm.sw(reg::T3, reg::SP, 100);
    b.asm.addiu(reg::T1, reg::ZERO, 16);
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, fmt_int);
    b.asm.nop();

    // '%p': lowercase hex without "0x" prefix (matches `tests/kernel/iop/libc/sprintf.expected`).
    b.asm.bind(conv_p);
    b.asm.lw(reg::T0, reg::S3, 0);
    b.asm.addiu(reg::S3, reg::S3, 4);
    b.asm.sw(reg::ZERO, reg::SP, 96);
    b.asm.sw(reg::ZERO, reg::SP, 100);
    b.asm.addiu(reg::T1, reg::ZERO, 16);
    b.asm.mov(reg::T2, reg::ZERO);

    // Common integer digit conversion + padding + emission.
    b.asm.bind(fmt_int);
    b.asm.mov(reg::T4, reg::ZERO); // ndigits
    let dig_done = b.asm.new_label();
    let dig_nonzero = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, dig_nonzero);
    b.asm.nop();
    // Value is 0: emit 0 digits only when explicit precision == 0.
    b.asm.andi(reg::T5, reg::S5, 32); // has_prec
    let zero_emit_one = b.asm.new_label();
    b.asm.beq(reg::T5, reg::ZERO, zero_emit_one);
    b.asm.nop();
    b.asm.beq(reg::S7, reg::ZERO, dig_done);
    b.asm.nop();
    b.asm.bind(zero_emit_one);
    b.asm.addiu(reg::T5, reg::ZERO, b'0' as i16);
    b.asm.sb(reg::T5, reg::SP, 16);
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, dig_done);
    b.asm.nop();

    b.asm.bind(dig_nonzero);
    let dig_loop = b.asm.here();
    b.asm.beq(reg::T0, reg::ZERO, dig_done);
    b.asm.nop();
    emit_divu(&mut b.asm, reg::T0, reg::T1);
    b.asm.mfhi(reg::T5); // remainder
    b.asm.mflo(reg::T0); // quotient
    b.asm.sltiu(reg::T6, reg::T5, 10);
    let dig_hex = b.asm.new_label();
    let dig_store = b.asm.new_label();
    b.asm.beq(reg::T6, reg::ZERO, dig_hex);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, b'0' as i16);
    b.asm.beq(reg::ZERO, reg::ZERO, dig_store);
    b.asm.nop();
    b.asm.bind(dig_hex);
    let dig_lower = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, dig_lower);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, (b'A' - 10) as i16);
    b.asm.beq(reg::ZERO, reg::ZERO, dig_store);
    b.asm.nop();
    b.asm.bind(dig_lower);
    b.asm.addiu(reg::T5, reg::T5, (b'a' - 10) as i16);
    b.asm.bind(dig_store);
    b.asm.addiu(reg::T6, reg::SP, 16);
    b.asm.addu(reg::T6, reg::T6, reg::T4);
    b.asm.sb(reg::T5, reg::T6, 0);
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, dig_loop);
    b.asm.nop();

    b.asm.bind(dig_done);
    b.asm.sw(reg::T4, reg::SP, 104); // ndigits

    // prec_zeros = (has_prec && prec > ndigits) ? (prec - ndigits) : 0
    b.asm.mov(reg::T5, reg::ZERO);
    b.asm.andi(reg::T6, reg::S5, 32);
    let pz_done = b.asm.new_label();
    b.asm.beq(reg::T6, reg::ZERO, pz_done);
    b.asm.nop();
    b.asm.subu(reg::T6, reg::S7, reg::T4);
    b.asm.blez(reg::T6, pz_done);
    b.asm.nop();
    b.asm.mov(reg::T5, reg::T6);
    b.asm.bind(pz_done);

    // prefix_len = (sign_char != 0 ? 1 : 0) + (prefix_code == 0 ? 0 : prefix_code == 1 ? 1 : 2)
    b.asm.mov(reg::T6, reg::ZERO);
    b.asm.lw(reg::T7, reg::SP, 96); // sign_char
    b.asm.lw(reg::T8, reg::SP, 100); // prefix_code
    b.asm.nop();
    let no_slen = b.asm.new_label();
    b.asm.beq(reg::T7, reg::ZERO, no_slen);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::T6, 1);
    b.asm.bind(no_slen);
    let no_plen = b.asm.new_label();
    b.asm.beq(reg::T8, reg::ZERO, no_plen);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::T6, 1);
    b.asm.addiu(reg::T9, reg::ZERO, 1);
    b.asm.beq(reg::T8, reg::T9, no_plen);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::T6, 1);
    b.asm.bind(no_plen);

    // total_content = prefix_len + prec_zeros + ndigits
    b.asm.addu(reg::T6, reg::T6, reg::T5);
    b.asm.addu(reg::T6, reg::T6, reg::T4);
    // pad = max(0, width - total_content)
    b.asm.subu(reg::T7, reg::S6, reg::T6);
    let pad_ok = b.asm.new_label();
    b.asm.bgez(reg::T7, pad_ok);
    b.asm.nop();
    b.asm.mov(reg::T7, reg::ZERO);
    b.asm.bind(pad_ok);

    // Zero-pad width when '0' flag set, '-' NOT set, and has_prec NOT set.
    let no_zpad = b.asm.new_label();
    b.asm.andi(reg::T8, reg::S5, 8); // '0'
    b.asm.beq(reg::T8, reg::ZERO, no_zpad);
    b.asm.nop();
    b.asm.andi(reg::T8, reg::S5, 1 | 32); // '-' or has_prec
    b.asm.bne(reg::T8, reg::ZERO, no_zpad);
    b.asm.nop();
    b.asm.addu(reg::T5, reg::T5, reg::T7);
    b.asm.mov(reg::T7, reg::ZERO);
    b.asm.bind(no_zpad);

    b.asm.sw(reg::T7, reg::SP, 88); // pad_spaces
    b.asm.sw(reg::T5, reg::SP, 92); // prec_zeros

    // 1. Leading spaces if not left-aligned ('-').
    b.asm.andi(reg::T8, reg::S5, 1);
    let skip_lpad = b.asm.new_label();
    b.asm.bne(reg::T8, reg::ZERO, skip_lpad);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::T7);
    b.asm.addiu(reg::A1, reg::ZERO, b' ' as i16);
    b.jal_reloc(lbl_prnt_repeat);
    b.asm.nop();
    b.asm.bind(skip_lpad);

    // 2. Sign character.
    b.asm.lw(reg::A1, reg::SP, 96);
    b.asm.nop();
    let skip_sign = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, skip_sign);
    b.asm.nop();
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.bind(skip_sign);

    // 3. Prefix ("0", "0x", "0X").
    b.asm.lw(reg::T0, reg::SP, 100);
    b.asm.nop();
    let skip_pfx = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, skip_pfx);
    b.asm.nop();
    b.asm.addiu(reg::A1, reg::ZERO, b'0' as i16);
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::SP, 100);
    b.asm.addiu(reg::T1, reg::ZERO, 1); // fills load-delay slot
    b.asm.beq(reg::T0, reg::T1, skip_pfx);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 2);
    let pfx_upper = b.asm.new_label();
    let pfx_emit2 = b.asm.new_label();
    b.asm.bne(reg::T0, reg::T1, pfx_upper);
    b.asm.nop();
    b.asm.addiu(reg::A1, reg::ZERO, b'x' as i16);
    b.asm.beq(reg::ZERO, reg::ZERO, pfx_emit2);
    b.asm.nop();
    b.asm.bind(pfx_upper);
    b.asm.addiu(reg::A1, reg::ZERO, b'X' as i16);
    b.asm.bind(pfx_emit2);
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.bind(skip_pfx);

    // 4. Precision/zero-pad zeros.
    b.asm.lw(reg::A0, reg::SP, 92);
    b.asm.addiu(reg::A1, reg::ZERO, b'0' as i16); // fills load-delay slot
    b.jal_reloc(lbl_prnt_repeat);
    b.asm.nop();

    // 5. Digits in reverse order (`digits[ndigits - 1]` down to `digits[0]`).
    b.asm.lw(reg::FP, reg::SP, 104);
    b.asm.nop();
    let int_after_digs = b.asm.new_label();
    let int_dig_loop = b.asm.here();
    b.asm.blez(reg::FP, int_after_digs);
    b.asm.nop();
    b.asm.addiu(reg::FP, reg::FP, -1);
    b.asm.addiu(reg::T0, reg::SP, 16);
    b.asm.addu(reg::T0, reg::T0, reg::FP);
    b.asm.lbu(reg::A1, reg::T0, 0);
    b.asm.nop();
    b.jal_reloc(lbl_prnt_putc);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, int_dig_loop);
    b.asm.nop();
    b.asm.bind(int_after_digs);

    // 6. Trailing spaces if left-aligned ('-').
    b.asm.andi(reg::T8, reg::S5, 1);
    b.asm.beq(reg::T8, reg::ZERO, prnt_main);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::SP, 88);
    b.asm.addiu(reg::A1, reg::ZERO, b' ' as i16); // fills load-delay slot
    b.jal_reloc(lbl_prnt_repeat);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, prnt_main);
    b.asm.nop();

    b.asm.bind(prnt_done);
    b.asm.mov(reg::V0, reg::S4);
    b.asm.lw(reg::S0, reg::SP, 48);
    b.asm.lw(reg::S1, reg::SP, 52);
    b.asm.lw(reg::S2, reg::SP, 56);
    b.asm.lw(reg::S3, reg::SP, 60);
    b.asm.lw(reg::S4, reg::SP, 64);
    b.asm.lw(reg::S5, reg::SP, 68);
    b.asm.lw(reg::S6, reg::SP, 72);
    b.asm.lw(reg::S7, reg::SP, 76);
    b.asm.lw(reg::FP, reg::SP, 80);
    b.asm.lw(reg::RA, reg::SP, 84);
    b.asm.addiu(reg::SP, reg::SP, 112); // fills load-delay slot of $ra
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(prnt_null);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
}

/// Builds the `rom0:STDIO` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP STDIO").
///
/// Registers `"stdio"` version `0x0103` with exports `00h`, `04h`..`0Eh`.
/// Formatted output (`printf`, `fdprintf`, `vfdprintf`) streams arbitrarily
/// long formatted text through `sysclib 12h` (`prnt`) using a 64-byte stack
/// chunk buffer flushed via `ioman 07h` (`write`, routing `fd=1`/`fd=2` to
/// `IOP_TTY_RING_ADDR`).
#[must_use]
pub fn build_stdio_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_printf = b.asm.new_label();
    let lbl_getchar = b.asm.new_label();
    let lbl_putchar = b.asm.new_label();
    let lbl_puts = b.asm.new_label();
    let lbl_gets = b.asm.new_label();
    let lbl_fdprintf = b.asm.new_label();
    let lbl_fdputc = b.asm.new_label();
    let lbl_fdputs = b.asm.new_label();
    let lbl_vfdprintf = b.asm.new_label();
    let lbl_vfd_putc = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_printf),
        (0x05, lbl_getchar),
        (0x06, lbl_putchar),
        (0x07, lbl_puts),
        (0x08, lbl_gets),
        (0x09, lbl_fdprintf),
        (0x0A, lbl_getchar), // fdgetc -> -1
        (0x0B, lbl_fdputc),
        (0x0C, lbl_fdputs),
        (0x0D, lbl_gets), // fdgets -> NULL
        (0x0E, lbl_vfdprintf),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_STDIO, 0x0103, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];
    let io_stubs = b.emit_import_table(EXPORT_NAME_IOMAN, 0x0101, &[0x07]);
    let imp_write = io_stubs[0];
    let sc_stubs = b.emit_import_table(EXPORT_NAME_SYSCLIB, 0x0103, &[0x12, 0x1B]);
    let imp_prnt = sc_stubs[0];
    let imp_strlen = sc_stubs[1];

    // 00h _start: register `"stdio"` v0103 export table with LOADCORE.
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 04h int printf($a0 = fmt, ...): spill $a1..$a3 into caller's arg home
    // slots (4($sp)..12($sp)) and tail-call vfdprintf(1, fmt, $sp + 4).
    b.asm.bind(lbl_printf);
    b.asm.sw(reg::A1, reg::SP, 4);
    b.asm.sw(reg::A2, reg::SP, 8);
    b.asm.sw(reg::A3, reg::SP, 12);
    b.asm.addiu(reg::A2, reg::SP, 4);
    b.asm.mov(reg::A1, reg::A0);
    b.asm.addiu(reg::A0, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_vfdprintf);
    b.asm.nop();

    // 05h getchar / 0Ah fdgetc: return -1 (EOF).
    b.asm.bind(lbl_getchar);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h gets / 0Dh fdgets: return 0 (NULL).
    b.asm.bind(lbl_gets);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h int putchar($a0 = c): fdputc(c, 1).
    b.asm.bind(lbl_putchar);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    // Fall through into 0Bh fdputc($a0 = c, $a1 = fd).
    b.asm.bind(lbl_fdputc);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 20);
    b.asm.sw(reg::RA, reg::SP, 24);
    b.asm.andi(reg::S0, reg::A0, 0xFF);
    b.asm.sb(reg::S0, reg::SP, 16);
    b.asm.mov(reg::A0, reg::A1); // fd
    b.asm.addiu(reg::A1, reg::SP, 16); // &ch
    b.asm.addiu(reg::A2, reg::ZERO, 1); // len = 1
    b.jal_reloc(imp_write);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 20);
    b.asm.lw(reg::RA, reg::SP, 24);
    b.asm.addiu(reg::SP, reg::SP, 32); // fills load-delay slot of $ra
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h int puts($a0 = s): writes `s` + '\n' to stdout (fd=1).
    b.asm.bind(lbl_puts);
    let puts_null = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, puts_null);
    b.asm.nop();
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(lbl_fdputs);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, b'\n' as i16);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(lbl_fdputc);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24); // fills load-delay slot of $ra
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(puts_null);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ch int fdputs($a0 = s, $a1 = fd): writes `s` via IOMAN 07h (no trailing newline).
    b.asm.bind(lbl_fdputs);
    let fdputs_zero = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, fdputs_zero);
    b.asm.nop();
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::RA, reg::SP, 24);
    b.asm.mov(reg::S0, reg::A0); // s
    b.asm.mov(reg::S1, reg::A1); // fd
    b.jal_reloc(imp_strlen);
    b.asm.nop();
    let fdputs_ret = b.asm.new_label();
    b.asm.blez(reg::V0, fdputs_ret);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1); // fd
    b.asm.mov(reg::A1, reg::S0); // buf
    b.asm.mov(reg::A2, reg::V0); // len
    b.jal_reloc(imp_write);
    b.asm.nop();
    b.asm.bind(fdputs_ret);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::RA, reg::SP, 24);
    b.asm.addiu(reg::SP, reg::SP, 32); // fills load-delay slot of $ra
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(fdputs_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 09h int fdprintf($a0 = fd, $a1 = fmt, ...): spill $a2/$a3 -> vfdprintf.
    b.asm.bind(lbl_fdprintf);
    b.asm.sw(reg::A2, reg::SP, 8);
    b.asm.sw(reg::A3, reg::SP, 12);
    b.asm.addiu(reg::A2, reg::SP, 8);
    // Fall through into 0Eh vfdprintf($a0 = fd, $a1 = fmt, $a2 = ap).
    b.asm.bind(lbl_vfdprintf);
    // Frame (112 bytes):
    //   0..15:   outgoing arg home
    //   16..79:  64-byte chunk buffer (ctx + 0)
    //   80:      ctx.fd  (ctx + 64)
    //   84:      ctx.len (ctx + 68)
    //   88..103: saved $s0, $s1, $ra, $t6
    // Streams via `sysclib 12h` (`prnt`) so arbitrarily large formatted strings
    // never overflow small thread stacks, and preserves `$t6` across `printf`
    // for callers with uninitialized `lwl`/`lwr` targets (`tests/cpu/iop/lsu`).
    b.asm.addiu(reg::SP, reg::SP, -112);
    b.asm.sw(reg::S0, reg::SP, 88);
    b.asm.sw(reg::S1, reg::SP, 92);
    b.asm.sw(reg::RA, reg::SP, 96);
    b.asm.sw(reg::T6, reg::SP, 100);
    b.asm.sw(reg::A0, reg::SP, 80); // ctx.fd
    b.asm.sw(reg::ZERO, reg::SP, 84); // ctx.len = 0
    b.asm.mov(reg::A3, reg::A2); // ap
    b.asm.mov(reg::A2, reg::A1); // fmt
    b.asm.addiu(reg::A1, reg::SP, 16); // ctx = &buf[0]
    b.la_reloc(reg::A0, lbl_vfd_putc); // callback
    b.jal_reloc(imp_prnt);
    b.asm.nop();
    b.asm.mov(reg::S1, reg::V0); // total formatted len
    b.asm.lw(reg::T0, reg::SP, 84); // remaining ctx.len
    b.asm.nop();
    let vfd_done = b.asm.new_label();
    b.asm.blez(reg::T0, vfd_done);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::SP, 80); // ctx.fd
    b.asm.addiu(reg::A1, reg::SP, 16); // buf
    b.asm.mov(reg::A2, reg::T0); // len
    b.jal_reloc(imp_write);
    b.asm.nop();
    b.asm.bind(vfd_done);
    b.asm.mov(reg::V0, reg::S1);
    b.asm.lw(reg::S0, reg::SP, 88);
    b.asm.lw(reg::S1, reg::SP, 92);
    b.asm.lw(reg::T6, reg::SP, 100);
    b.asm.lw(reg::RA, reg::SP, 96);
    b.asm.addiu(reg::SP, reg::SP, 112); // fills load-delay slot of $ra
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Streaming `prnt` callback: `vfd_putc($a0 = ctx, $a1 = ch)`.
    b.asm.bind(lbl_vfd_putc);
    let vp_no_flush = b.asm.new_label();
    b.asm.lw(reg::T0, reg::A0, 68); // len
    b.asm.nop();
    b.asm.addu(reg::T1, reg::A0, reg::T0);
    b.asm.sb(reg::A1, reg::T1, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::A0, 68);
    b.asm.sltiu(reg::T1, reg::T0, 64);
    b.asm.bne(reg::T1, reg::ZERO, vp_no_flush);
    b.asm.nop();
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.mov(reg::S0, reg::A0); // ctx
    b.asm.lw(reg::A0, reg::S0, 64); // fd
    b.asm.mov(reg::A1, reg::S0); // buf
    b.asm.addiu(reg::A2, reg::ZERO, 64);
    b.jal_reloc(imp_write);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S0, 68); // len = 0
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 24); // fills load-delay slot of $ra
    b.asm.bind(vp_no_flush);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iop_kernel::build_ioman_irx;
    use crate::iop_state::IOP_RAM_SIZE;
    use crate::irx::{EXPORT_MAGIC, IMPORT_MAGIC, LoadCoreLinker, relocate_irx_elf};

    fn rd32(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn find_magic(buf: &[u8], base: u32, magic: u32) -> Vec<u32> {
        (0..buf.len().saturating_sub(20))
            .step_by(4)
            .filter(|&off| rd32(buf, off) == magic)
            .map(|off| base + off as u32)
            .collect()
    }

    #[test]
    fn sysclib_relocates_exports_v0103_and_all_documented_slots() {
        let elf = build_sysclib_irx();
        let rel = relocate_irx_elf(&elf, 0x0001_0000).expect("SYSCLIB relocates");
        let exps = find_magic(&rel.image, rel.load_base, EXPORT_MAGIC);
        assert_eq!(exps.len(), 1);
        let exp_off = (exps[0] - rel.load_base) as usize;
        assert_eq!(rd32(&rel.image, exp_off + 8) & 0xFFFF, 0x0103);
        assert_eq!(&rel.image[exp_off + 12..exp_off + 20], b"sysclib\0");

        // Slot 0x01..0x03 and 0x27 use the unimplemented -1 stub; every documented
        // slot (`00h`, `04h..26h`, `28h..2Bh`) must resolve to a distinct handler.
        let unimpl_slot = rd32(&rel.image, exp_off + 20 + 4);
        assert_ne!(unimpl_slot, 0);
        assert_eq!(rd32(&rel.image, exp_off + 20 + 0x27 * 4), unimpl_slot);
        let documented: Vec<usize> =
            [0x00].into_iter().chain(0x04..=0x26).chain(0x28..=0x2B).collect();
        for idx in documented {
            let addr = rd32(&rel.image, exp_off + 20 + idx * 4);
            assert_ne!(addr, 0, "sysclib export 0x{idx:02X} is zero");
            assert_ne!(addr, unimpl_slot, "sysclib export 0x{idx:02X} hit unimpl stub");
            assert!(addr >= rel.load_base && addr < rel.load_base + rel.image.len() as u32);
        }
        // Zero terminator immediately follows export 0x2B.
        assert_eq!(rd32(&rel.image, exp_off + 20 + 0x2C * 4), 0);
    }

    #[test]
    fn stdio_relocates_exports_v0103_and_links_ioman_and_sysclib() {
        let mut ram = vec![0u8; IOP_RAM_SIZE as usize];
        let ioman = relocate_irx_elf(&build_ioman_irx(), 0x0001_0000).expect("IOMAN relocates");
        let sysclib =
            relocate_irx_elf(&build_sysclib_irx(), 0x0002_0000).expect("SYSCLIB relocates");
        let stdio = relocate_irx_elf(&build_stdio_irx(), 0x0003_0000).expect("STDIO relocates");

        ram[0x0001_0000..0x0001_0000 + ioman.image.len()].copy_from_slice(&ioman.image);
        ram[0x0002_0000..0x0002_0000 + sysclib.image.len()].copy_from_slice(&sysclib.image);
        ram[0x0003_0000..0x0003_0000 + stdio.image.len()].copy_from_slice(&stdio.image);

        let stdio_exps = find_magic(&stdio.image, stdio.load_base, EXPORT_MAGIC);
        assert_eq!(stdio_exps.len(), 1);
        let exp_off = (stdio_exps[0] - stdio.load_base) as usize;
        assert_eq!(rd32(&stdio.image, exp_off + 8) & 0xFFFF, 0x0103);
        assert_eq!(&stdio.image[exp_off + 12..exp_off + 20], b"stdio\0\0\0");

        let unimpl_slot = rd32(&stdio.image, exp_off + 20 + 4);
        for idx in [0x00].into_iter().chain(0x04..=0x0E) {
            let addr = rd32(&stdio.image, exp_off + 20 + idx * 4);
            assert_ne!(addr, 0, "stdio export 0x{idx:02X} is zero");
            assert_ne!(addr, unimpl_slot, "stdio export 0x{idx:02X} hit unimpl stub");
        }
        assert_eq!(rd32(&stdio.image, exp_off + 20 + 0x0F * 4), 0);

        let ioman_exps = find_magic(&ioman.image, ioman.load_base, EXPORT_MAGIC);
        let sysclib_exps = find_magic(&sysclib.image, sysclib.load_base, EXPORT_MAGIC);
        let mut linker = LoadCoreLinker::default();
        assert!(linker.register_export(&mut ram, ioman_exps[0]));
        assert!(linker.register_export(&mut ram, sysclib_exps[0]));

        let stdio_imps = find_magic(&stdio.image, stdio.load_base, IMPORT_MAGIC);
        let mut patched = 0usize;
        for imp in stdio_imps {
            patched += linker.link_import(&mut ram, imp);
        }
        // 1 IOMAN stub (`07h`) + 2 SYSCLIB stubs (`12h`, `1Bh`); LOADCORE not registered here.
        assert_eq!(patched, 3);
    }
}
