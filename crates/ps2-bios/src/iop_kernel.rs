//! Core boot-resident MIPS I (R3000A) IOP kernel and service IRX modules,
//! assembled deterministically from Rust source (`docs/hw/bios.md`):
//! `SYSMEM`, `LOADCORE`, `EXCEPMAN`, `INTRMANI`, `DMACMAN`, `TIMEMANI`,
//! `IOMAN`, `ROMDRV`, `MODLOAD`, `SIFMAN`, `SIFCMD`, `LOADFILE`, `FILEIO`,
//! and `EESYNC`.
//!
//! Every module is emitted as a real relocatable ELF32 MIPS I IRX via
//! [`IrxBuilder`], dynamically allocated, relocated, linked via `41C00000h` /
//! `41E00000h` tables, and executed on `forge-r3000`.
//!
//! Boundary export indices follow `ps2tek` ("BIOS IOP ..."). `80000001h` is
//! settled as File I/O with `fno = 3` (`write`) layout observed at runtime in
//! `ps2autotests`. Unsettled details (export-table strings beyond `"intrman"`
//! and `"timrman"`, `80000003h` IOP Heap wire structs, and remaining
//! `LOADFILE`/`FILEIO` RPC payload layouts) are explicitly marked **not known**
//! here and in `docs/hw/bios.md`.

use crate::iop_boot::{
    PT_IOPMOD, STATE_MODLOAD_GP_TABLE, STATE_REBOOT_CMD, STATE_REBOOT_MODE, STATE_REBOOT_RP_VER,
    STATE_UDNL_IMG_COUNT, STATE_UDNL_IMG_TABLE, emit_overlay_romdir_find_subroutine,
    emit_scan_irx_phdrs_subroutine,
};
use crate::iop_state::{
    IOP_DMA_DICR, IOP_DMA_DICR2, IOP_DMA_DMACEN, IOP_DMA_DMACINTEN, IOP_DMA_DPCR, IOP_DMA_DPCR2,
    IOP_DMA_HI_BASE, IOP_DMA_LO_BASE, IOP_DMA_SIF0, IOP_DMA_SIF1, IOP_HEAP_END, IOP_I_CTRL,
    IOP_I_MASK, IOP_I_STAT, IOP_RAM_SIZE, IOP_ROM_BASE, IOP_SIF_MSCOM, IOP_SIF_MSFLG,
    IOP_SIF_SMCOM, IOP_SIF_SMFLG, IOP_SIF1_RECV_ADDR, IOP_TTY_RING_ADDR, IOP_TTY_RING_SIZE,
    STATE_CDVD_READ_FN, STATE_CDVD_SEARCH_FN, STATE_DMA_INTR_TABLE, STATE_EXCEP_DEFAULT,
    STATE_EXCEP_TABLE, STATE_FIO_INTR_DATA, STATE_INTR_DEPTH, STATE_INTR_TABLE,
    STATE_IOMAN_CD_CACHED_LBA, STATE_IOMAN_DRVS, STATE_IOMAN_FDS, STATE_IOP_RP_VERSION,
    STATE_LC_BOOT_MODES, STATE_LC_EXPORT_HEAD, STATE_LC_IMPORT_HEAD, STATE_LC_POSTBOOT_COUNT,
    STATE_LC_POSTBOOT_TABLE, STATE_LC_UNRESOLVED_COUNT, STATE_MODLOAD_NEXT_ID, STATE_MODLOAD_TABLE,
    STATE_SCRATCH_NAME, STATE_SECR_MC_CMD_FN, STATE_SECR_MC_DEVID_FN, STATE_SIF_DMA_CB_ARG,
    STATE_SIF_DMA_CB_FN, STATE_SIF_DMA_ID, STATE_SIF_EE_RECV, STATE_SIF_INIT_DONE,
    STATE_SIF_IOP_RECV, STATE_SIF_RPC_HEAD, STATE_SIF_RPC_QUEUE_HEAD, STATE_SIF_SREG_BASE,
    STATE_SIF_USR_CMDS, STATE_SIF0_TAG_BUF, STATE_SIF1_USER_CB_ARG, STATE_SIF1_USER_CB_FN,
    STATE_SIFCMD_DMA_LIST, STATE_SIFCMD_TX_BUF, STATE_SYSMEM_KPRINTF_CTX, STATE_SYSMEM_KPRINTF_FN,
    STATE_SYSMEM_TOTAL, STATE_TH_CUR_TID, STATE_TH_HAS_TIMERS, STATE_TH_TICK_FN,
    STATE_TIMR_ALLOC_MASK, STATE_TIMR_HANDLERS, STATE_TTY_WRITE_POS, STATE_VBLANK_POLL_FN,
    SYSMEM_TABLE_ADDR, SYSMEM_TABLE_END, emit_elf32_relocate_subroutine,
    emit_patch_import_table_subroutine, emit_romdir_find_subroutine,
    emit_scan_and_link_imports_subroutine, emit_sysmem_first_fit_subroutine, emit_wait_sif0_idle,
};
use crate::irx::{
    EXPORT_MAGIC, EXPORT_NAME_CDVDMAN, EXPORT_NAME_DEV9, EXPORT_NAME_DMACMAN, EXPORT_NAME_EXCEPMAN,
    EXPORT_NAME_HEAPLIB, EXPORT_NAME_INETCTL, EXPORT_NAME_INTRMAN, EXPORT_NAME_IOMAN,
    EXPORT_NAME_LOADCORE, EXPORT_NAME_MODLOAD, EXPORT_NAME_NETCNF, EXPORT_NAME_SECRMAN,
    EXPORT_NAME_SIFCMD, EXPORT_NAME_SIFMAN, EXPORT_NAME_SYSMEM, EXPORT_NAME_THBASE,
    EXPORT_NAME_THSEMAP, EXPORT_NAME_TIMRMAN, IrxBuilder,
};
use crate::mips::{Label, cop0, reg};
use crate::sif_rpc::{
    SID_FILEIO_80000001, SID_FILEIO_80000003, SID_LOADFILE, SIF_CMD_CHANGE_SADDR, SIF_CMD_FIO,
    SIF_CMD_INIT, SIF_CMD_RESET, SIF_CMD_RPC_BIND, SIF_CMD_RPC_CALL, SIF_CMD_RPC_END,
    SIF_CMD_RPC_OTHER_DATA, SIF_CMD_SET_SREG, SIF_DMA_ERT, SIF_DMA_INT_O,
};

/// Builds a padded export slice of length `max_idx + 1` with `Some(lbl)` at
/// each `(idx, lbl)` pair.
pub(crate) fn sparse_exports(entries: &[(usize, Label)]) -> Vec<Option<Label>> {
    let max_idx = entries.iter().map(|&(i, _)| i).max().unwrap_or(0);
    let mut out = vec![None; max_idx + 1];
    for &(i, lbl) in entries {
        out[i] = Some(lbl);
    }
    out
}

/// Builds the `SYSMEM` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP SYSMEM").
///
/// Implements 256-byte-aligned IOP RAM block allocation (`04h` modes 0/1/2),
/// free with neighbor coalescing (`05h`), size/free queries (`06h`..`08h`),
/// block queries with bit-31 free flag (`09h`/`0Ah`), and `Kprintf` hook
/// (`0Eh`/`0Fh`).
#[must_use]
pub fn build_sysmem_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_alloc = b.asm.new_label();
    let lbl_free = b.asm.new_label();
    let lbl_query_mem = b.asm.new_label();
    let lbl_query_max = b.asm.new_label();
    let lbl_query_total = b.asm.new_label();
    let lbl_query_top = b.asm.new_label();
    let lbl_query_size = b.asm.new_label();
    let lbl_kprintf = b.asm.new_label();
    let lbl_kprintf_set = b.asm.new_label();
    let lbl_hl_ret_zero = b.asm.new_label();
    let lbl_hl_create = b.asm.new_label();
    let lbl_hl_delete = b.asm.new_label();
    let lbl_hl_alloc = b.asm.new_label();
    let lbl_hl_free = b.asm.new_label();
    let lbl_hl_total_free = b.asm.new_label();
    let sub_first_fit = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_alloc),
        (0x05, lbl_free),
        (0x06, lbl_query_mem),
        (0x07, lbl_query_max),
        (0x08, lbl_query_total),
        (0x09, lbl_query_top),
        (0x0A, lbl_query_size),
        (0x0E, lbl_kprintf),
        (0x0F, lbl_kprintf_set),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_SYSMEM, 0x0101, &exports);

    // `HEAPLIB` (`v0101`, `ps2tek`, "BIOS IOP HEAPLIB"): co-resident with
    // `SYSMEM` so its `04h..=08h` exports are available from early IOP boot
    // without requiring an extra `IOPBTCONF` module entry.
    let heap_exports = sparse_exports(&[
        (0x00, lbl_hl_ret_zero),
        (0x04, lbl_hl_create),
        (0x05, lbl_hl_delete),
        (0x06, lbl_hl_alloc),
        (0x07, lbl_hl_free),
        (0x08, lbl_hl_total_free),
    ]);
    let heap_exp_tbl = b.emit_export_table(EXPORT_NAME_HEAPLIB, 0x0101, &heap_exports);

    // 00h _start(mem_size)
    b.asm.bind(lbl_start);
    b.asm.sw(reg::A0, reg::ZERO, STATE_SYSMEM_TOTAL);
    b.la_reloc(reg::T0, exp_tbl);
    b.asm.lw(reg::T1, reg::ZERO, STATE_LC_EXPORT_HEAD);
    b.asm.nop();
    b.asm.sw(reg::T1, reg::T0, 4);
    b.asm.sw(reg::T0, reg::ZERO, STATE_LC_EXPORT_HEAD);
    // Register `"heaplib"` (`v0101`) right behind `"sysmem"` so `"sysmem"`
    // remains the first node while `"heaplib"` is linked for all modules.
    b.la_reloc(reg::T2, heap_exp_tbl);
    b.asm.sw(reg::T1, reg::T2, 4);
    b.asm.sw(reg::T2, reg::T0, 4);
    b.asm.addiu(reg::V0, reg::ZERO, SYSMEM_TABLE_ADDR);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 04h AllocSysMemory($a0 = mode, $a1 = size, $a2 = ptr).
    b.asm.bind(lbl_alloc);
    let try_mode1 = b.asm.new_label();
    let try_mode2 = b.asm.new_label();
    let alloc_fail = b.asm.new_label();
    b.asm.blez(reg::A1, alloc_fail);
    b.asm.nop();

    // Mode 0 (first-fit): tail-branch directly into `sub_first_fit($a0 = size)`.
    b.asm.bne(reg::A0, reg::ZERO, try_mode1);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::A1);
    b.asm.beq(reg::ZERO, reg::ZERO, sub_first_fit);
    b.asm.nop();

    // Mode 1 (last-fit): highest-address free block with size >= aligned.
    b.asm.bind(try_mode1);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.bne(reg::A0, reg::T0, try_mode2);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::A1, 0xFF);
    b.asm.addiu(reg::T1, reg::ZERO, -256);
    b.asm.and(reg::T0, reg::T0, reg::T1); // $t0 = aligned size
    b.asm.mov(reg::T8, reg::ZERO); // best slot ptr (0 = none)
    b.asm.mov(reg::T9, reg::ZERO); // best addr
    b.asm.addiu(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR);
    b.asm.addiu(reg::T2, reg::ZERO, SYSMEM_TABLE_END);
    let m1_scan = b.asm.here();
    let m1_done_scan = b.asm.new_label();
    let m1_next = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, m1_done_scan);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, 0); // addr
    b.asm.lw(reg::T4, reg::T1, 4); // size
    b.asm.lw(reg::T5, reg::T1, 8); // flags
    b.asm.nop();
    b.asm.bne(reg::T5, reg::ZERO, m1_next);
    b.asm.nop();
    b.asm.sltu(reg::T6, reg::T4, reg::T0);
    b.asm.bne(reg::T6, reg::ZERO, m1_next);
    b.asm.nop();
    b.asm.sltu(reg::T6, reg::T3, reg::T9); // addr < best_addr?
    b.asm.bne(reg::T6, reg::ZERO, m1_next);
    b.asm.nop();
    b.asm.mov(reg::T8, reg::T1);
    b.asm.mov(reg::T9, reg::T3);
    b.asm.bind(m1_next);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, m1_scan);
    b.asm.nop();

    b.asm.bind(m1_done_scan);
    b.asm.beq(reg::T8, reg::ZERO, alloc_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T8, 0); // blk.addr
    b.asm.lw(reg::T4, reg::T8, 4); // blk.size
    b.asm.nop();
    b.asm.subu(reg::T5, reg::T4, reg::T0); // rem = size - aligned
    b.asm.addu(reg::V0, reg::T3, reg::T5); // alloc_addr = blk.addr + rem
    let m1_exact = b.asm.new_label();
    b.asm.beq(reg::T5, reg::ZERO, m1_exact);
    b.asm.nop();
    // Shrink free block to `rem`, place allocated block in an unused slot.
    b.asm.sw(reg::T5, reg::T8, 4);
    b.asm.addiu(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR);
    let m1_slot = b.asm.here();
    let m1_slot_next = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, alloc_fail);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::T1, 4);
    b.asm.nop();
    b.asm.bne(reg::T6, reg::ZERO, m1_slot_next);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::T1, 0);
    b.asm.sw(reg::T0, reg::T1, 4);
    b.asm.addiu(reg::T6, reg::ZERO, 1);
    b.asm.sw(reg::T6, reg::T1, 8);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(m1_slot_next);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, m1_slot);
    b.asm.nop();

    b.asm.bind(m1_exact);
    b.asm.addiu(reg::T6, reg::ZERO, 1);
    b.asm.sw(reg::T6, reg::T8, 8);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Mode 2 (fixed address `$a2`).
    b.asm.bind(try_mode2);
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.bne(reg::A0, reg::T0, alloc_fail);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::A1, 0xFF);
    b.asm.addiu(reg::T1, reg::ZERO, -256);
    b.asm.and(reg::T0, reg::T0, reg::T1); // $t0 = aligned size
    b.asm.li32(reg::T7, 0x001F_FF00);
    b.asm.and(reg::T7, reg::A2, reg::T7); // $t7 = target addr (256-aligned)
    b.asm.addu(reg::T8, reg::T7, reg::T0); // $t8 = target end

    b.asm.addiu(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR);
    b.asm.addiu(reg::T2, reg::ZERO, SYSMEM_TABLE_END);
    let m2_scan = b.asm.here();
    let m2_next = b.asm.new_label();
    let m2_found = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, alloc_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, 0); // blk.addr
    b.asm.lw(reg::T4, reg::T1, 4); // blk.size
    b.asm.lw(reg::T5, reg::T1, 8); // blk.flags
    b.asm.nop();
    b.asm.bne(reg::T5, reg::ZERO, m2_next);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, m2_next);
    b.asm.nop();
    // Need blk.addr <= target && blk.addr + blk.size >= target_end.
    b.asm.sltu(reg::T6, reg::T7, reg::T3); // target < blk.addr?
    b.asm.bne(reg::T6, reg::ZERO, m2_next);
    b.asm.nop();
    b.asm.addu(reg::T9, reg::T3, reg::T4); // blk.end
    b.asm.sltu(reg::T6, reg::T9, reg::T8); // blk.end < target_end?
    b.asm.beq(reg::T6, reg::ZERO, m2_found);
    b.asm.nop();
    b.asm.bind(m2_next);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, m2_scan);
    b.asm.nop();

    b.asm.bind(m2_found);
    // Replace slot `$t1` with allocated [target, aligned], then add prefix and/or suffix free blocks.
    b.asm.sw(reg::T7, reg::T1, 0);
    b.asm.sw(reg::T0, reg::T1, 4);
    b.asm.addiu(reg::T6, reg::ZERO, 1);
    b.asm.sw(reg::T6, reg::T1, 8);

    // Prefix free block [blk.addr, target - blk.addr) if non-empty.
    let m2_check_suffix = b.asm.new_label();
    b.asm.subu(reg::T4, reg::T7, reg::T3);
    b.asm.beq(reg::T4, reg::ZERO, m2_check_suffix);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::ZERO, SYSMEM_TABLE_ADDR);
    let m2_p_loop = b.asm.here();
    let m2_p_next = b.asm.new_label();
    b.asm.beq(reg::T5, reg::T2, m2_check_suffix);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::T5, 4);
    b.asm.nop();
    b.asm.bne(reg::T6, reg::ZERO, m2_p_next);
    b.asm.nop();
    b.asm.sw(reg::T3, reg::T5, 0);
    b.asm.sw(reg::T4, reg::T5, 4);
    b.asm.sw(reg::ZERO, reg::T5, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, m2_check_suffix);
    b.asm.nop();
    b.asm.bind(m2_p_next);
    b.asm.addiu(reg::T5, reg::T5, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, m2_p_loop);
    b.asm.nop();

    // Suffix free block [target_end, blk.end - target_end) if non-empty.
    b.asm.bind(m2_check_suffix);
    let m2_done = b.asm.new_label();
    b.asm.subu(reg::T4, reg::T9, reg::T8);
    b.asm.beq(reg::T4, reg::ZERO, m2_done);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::ZERO, SYSMEM_TABLE_ADDR);
    let m2_s_loop = b.asm.here();
    let m2_s_next = b.asm.new_label();
    b.asm.beq(reg::T5, reg::T2, m2_done);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::T5, 4);
    b.asm.nop();
    b.asm.bne(reg::T6, reg::ZERO, m2_s_next);
    b.asm.nop();
    b.asm.sw(reg::T8, reg::T5, 0);
    b.asm.sw(reg::T4, reg::T5, 4);
    b.asm.sw(reg::ZERO, reg::T5, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, m2_done);
    b.asm.nop();
    b.asm.bind(m2_s_next);
    b.asm.addiu(reg::T5, reg::T5, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, m2_s_loop);
    b.asm.nop();

    b.asm.bind(m2_done);
    b.asm.mov(reg::V0, reg::T7);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(alloc_fail);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h FreeSysMemory($a0 = ptr): marks block free and coalesces adjacent free slots.
    b.asm.bind(lbl_free);
    b.asm.li32(reg::T0, 0x001F_FFFF);
    b.asm.and(reg::T0, reg::A0, reg::T0);
    b.asm.addiu(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR);
    b.asm.addiu(reg::T2, reg::ZERO, SYSMEM_TABLE_END);
    let f_scan = b.asm.here();
    let f_next = b.asm.new_label();
    let f_found = b.asm.new_label();
    let f_fail = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, f_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, 0);
    b.asm.lw(reg::T4, reg::T1, 4);
    b.asm.lw(reg::T5, reg::T1, 8);
    b.asm.nop();
    b.asm.beq(reg::T5, reg::ZERO, f_next);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::T0, f_found);
    b.asm.nop();
    b.asm.bind(f_next);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, f_scan);
    b.asm.nop();

    b.asm.bind(f_found);
    b.asm.sw(reg::ZERO, reg::T1, 8); // flags = 0 (free)
    // Coalesce with any other free block adjacent on either side.
    b.asm.addiu(reg::T5, reg::ZERO, SYSMEM_TABLE_ADDR);
    let coal_loop = b.asm.here();
    let coal_next = b.asm.new_label();
    let coal_done = b.asm.new_label();
    b.asm.beq(reg::T5, reg::T2, coal_done);
    b.asm.nop();
    b.asm.beq(reg::T5, reg::T1, coal_next);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::T5, 4); // other.size
    b.asm.lw(reg::T7, reg::T5, 8); // other.flags
    b.asm.nop();
    b.asm.beq(reg::T6, reg::ZERO, coal_next);
    b.asm.nop();
    b.asm.bne(reg::T7, reg::ZERO, coal_next);
    b.asm.nop();
    b.asm.lw(reg::T7, reg::T5, 0); // other.addr
    b.asm.lw(reg::T3, reg::T1, 0); // cur.addr
    b.asm.lw(reg::T4, reg::T1, 4); // cur.size
    b.asm.nop();
    // Case A: cur.addr + cur.size == other.addr
    b.asm.addu(reg::T8, reg::T3, reg::T4);
    let check_b = b.asm.new_label();
    b.asm.bne(reg::T8, reg::T7, check_b);
    b.asm.nop();
    b.asm.addu(reg::T4, reg::T4, reg::T6);
    b.asm.sw(reg::T4, reg::T1, 4);
    b.asm.sw(reg::ZERO, reg::T5, 4); // clear absorbed slot
    b.asm.beq(reg::ZERO, reg::ZERO, coal_next);
    b.asm.nop();
    // Case B: other.addr + other.size == cur.addr
    b.asm.bind(check_b);
    b.asm.addu(reg::T8, reg::T7, reg::T6);
    b.asm.bne(reg::T8, reg::T3, coal_next);
    b.asm.nop();
    b.asm.addu(reg::T4, reg::T4, reg::T6);
    b.asm.sw(reg::T7, reg::T1, 0);
    b.asm.sw(reg::T4, reg::T1, 4);
    b.asm.sw(reg::ZERO, reg::T5, 4);
    b.asm.bind(coal_next);
    b.asm.addiu(reg::T5, reg::T5, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, coal_loop);
    b.asm.nop();

    b.asm.bind(coal_done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(f_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h QueryMemSize()
    b.asm.bind(lbl_query_mem);
    b.asm.lw(reg::V0, reg::ZERO, STATE_SYSMEM_TOTAL);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h QueryMaxFreeMemSize()
    b.asm.bind(lbl_query_max);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.addiu(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR);
    b.asm.addiu(reg::T2, reg::ZERO, SYSMEM_TABLE_END);
    let qm_loop = b.asm.here();
    let qm_next = b.asm.new_label();
    let qm_done = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, qm_done);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, 4);
    b.asm.lw(reg::T4, reg::T1, 8);
    b.asm.nop();
    b.asm.bne(reg::T4, reg::ZERO, qm_next);
    b.asm.nop();
    b.asm.sltu(reg::T5, reg::V0, reg::T3);
    b.asm.beq(reg::T5, reg::ZERO, qm_next);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::T3);
    b.asm.bind(qm_next);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, qm_loop);
    b.asm.nop();
    b.asm.bind(qm_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h QueryTotalFreeMemSize()
    b.asm.bind(lbl_query_total);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.addiu(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR);
    b.asm.addiu(reg::T2, reg::ZERO, SYSMEM_TABLE_END);
    let qt_loop = b.asm.here();
    let qt_next = b.asm.new_label();
    let qt_done = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, qt_done);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, 4);
    b.asm.lw(reg::T4, reg::T1, 8);
    b.asm.nop();
    b.asm.bne(reg::T4, reg::ZERO, qt_next);
    b.asm.nop();
    b.asm.addu(reg::V0, reg::V0, reg::T3);
    b.asm.bind(qt_next);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, qt_loop);
    b.asm.nop();
    b.asm.bind(qt_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 09h QueryBlockTopAddress($a0) & 0Ah QueryBlockSize($a0): bit 31 set if free.
    for (lbl, want_size) in [(lbl_query_top, false), (lbl_query_size, true)] {
        b.asm.bind(lbl);
        b.asm.li32(reg::T0, 0x001F_FFFF);
        b.asm.and(reg::T0, reg::A0, reg::T0);
        b.asm.addiu(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR);
        b.asm.addiu(reg::T2, reg::ZERO, SYSMEM_TABLE_END);
        let q_loop = b.asm.here();
        let q_next = b.asm.new_label();
        let q_miss = b.asm.new_label();
        let q_alloc = b.asm.new_label();
        b.asm.beq(reg::T1, reg::T2, q_miss);
        b.asm.nop();
        b.asm.lw(reg::T3, reg::T1, 0); // addr
        b.asm.lw(reg::T4, reg::T1, 4); // size
        b.asm.lw(reg::T5, reg::T1, 8); // flags
        b.asm.nop();
        b.asm.beq(reg::T4, reg::ZERO, q_next);
        b.asm.nop();
        b.asm.sltu(reg::T6, reg::T0, reg::T3); // target < addr?
        b.asm.bne(reg::T6, reg::ZERO, q_next);
        b.asm.nop();
        b.asm.addu(reg::T7, reg::T3, reg::T4);
        b.asm.sltu(reg::T6, reg::T0, reg::T7); // target < addr + size?
        b.asm.beq(reg::T6, reg::ZERO, q_next);
        b.asm.nop();
        b.asm.mov(reg::V0, if want_size { reg::T4 } else { reg::T3 });
        b.asm.bne(reg::T5, reg::ZERO, q_alloc);
        b.asm.nop();
        b.asm.lui(reg::T6, 0x8000);
        b.asm.or(reg::V0, reg::V0, reg::T6);
        b.asm.bind(q_alloc);
        b.asm.jr(reg::RA);
        b.asm.nop();
        b.asm.bind(q_next);
        b.asm.addiu(reg::T1, reg::T1, 16);
        b.asm.beq(reg::ZERO, reg::ZERO, q_loop);
        b.asm.nop();
        b.asm.bind(q_miss);
        b.asm.mov(reg::V0, reg::ZERO);
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 0Eh Kprintf($a0 = fmt, ...)
    b.asm.bind(lbl_kprintf);
    let kp_none = b.asm.new_label();
    b.asm.lw(reg::T0, reg::ZERO, STATE_SYSMEM_KPRINTF_FN);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, kp_none);
    b.asm.nop();
    b.asm.mov(reg::A1, reg::A0);
    b.asm.lw(reg::A0, reg::ZERO, STATE_SYSMEM_KPRINTF_CTX);
    b.asm.nop();
    b.asm.jr(reg::T0);
    b.asm.nop();
    b.asm.bind(kp_none);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Fh KprintfSet($a0 = handler, $a1 = ctx)
    b.asm.bind(lbl_kprintf_set);
    b.asm.sw(reg::A0, reg::ZERO, STATE_SYSMEM_KPRINTF_FN);
    b.asm.sw(reg::A1, reg::ZERO, STATE_SYSMEM_KPRINTF_CTX);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // HEAPLIB 00h: no-op returning 0.
    b.asm.bind(lbl_hl_ret_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // HEAPLIB 04h CreateHeap($a0 = heapblocksize, $a1 = flag) -> heap handle.
    // Allocates a 256-byte-rounded SYSMEM block with a 16-byte heap header
    // `{ magic="HEAP", total_size, flag, first_chunk }` followed by a single
    // free 16-byte-aligned doubly linked chunk `{ size, used, next, prev }`.
    // Exact retail `flag` bit meanings are not known (`docs/hw/bios.md`).
    const HEAP_MAGIC: u32 = 0x4845_4150;
    b.asm.bind(lbl_hl_create);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::RA, reg::SP, 8);
    let hl_cr_fail = b.asm.new_label();
    b.asm.bltz(reg::A0, hl_cr_fail);
    b.asm.nop();
    let hl_cr_nonzero = b.asm.new_label();
    let hl_cr_alloc = b.asm.new_label();
    b.asm.bne(reg::A0, reg::ZERO, hl_cr_nonzero);
    b.asm.nop();
    b.asm.addiu(reg::S0, reg::ZERO, 256);
    b.asm.beq(reg::ZERO, reg::ZERO, hl_cr_alloc);
    b.asm.nop();
    b.asm.bind(hl_cr_nonzero);
    b.asm.addiu(reg::T0, reg::A0, 287); // +32 header overhead +255 round-up
    b.asm.addiu(reg::T1, reg::ZERO, -256);
    b.asm.and(reg::S0, reg::T0, reg::T1);
    b.asm.blez(reg::S0, hl_cr_fail);
    b.asm.nop();
    b.asm.bind(hl_cr_alloc);
    b.asm.mov(reg::S1, reg::A1); // flag
    b.asm.mov(reg::A0, reg::ZERO); // mode 0 (first-fit)
    b.asm.mov(reg::A1, reg::S0);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(lbl_alloc);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, hl_cr_fail);
    b.asm.nop();
    b.asm.li32(reg::T0, HEAP_MAGIC);
    b.asm.addiu(reg::T1, reg::V0, 16); // first_chunk
    b.asm.addiu(reg::T2, reg::S0, -32); // initial free payload size
    b.asm.sw(reg::T0, reg::V0, 0); // magic
    b.asm.sw(reg::S0, reg::V0, 4); // total_size
    b.asm.sw(reg::S1, reg::V0, 8); // flag
    b.asm.sw(reg::T1, reg::V0, 12); // first_chunk
    b.asm.sw(reg::T2, reg::T1, 0); // chunk.size
    b.asm.sw(reg::ZERO, reg::T1, 4); // chunk.used = 0
    b.asm.sw(reg::ZERO, reg::T1, 8); // chunk.next = 0
    b.asm.sw(reg::ZERO, reg::T1, 12); // chunk.prev = 0
    let hl_cr_ret = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, hl_cr_ret);
    b.asm.nop();
    b.asm.bind(hl_cr_fail);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bind(hl_cr_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::RA, reg::SP, 8);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // HEAPLIB 05h DeleteHeap($a0 = heap) -> 0 on success, -1 on error.
    b.asm.bind(lbl_hl_delete);
    let hl_del_fail = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, hl_del_fail);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A0, 0);
    b.asm.li32(reg::T1, HEAP_MAGIC); // fills load-delay slot of $t0
    b.asm.bne(reg::T0, reg::T1, hl_del_fail);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::A0, 0);
    b.j_reloc(lbl_free);
    b.asm.nop();
    b.asm.bind(hl_del_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // HEAPLIB 06h AllocHeapMemory($a0 = heap, $a1 = nbytes) -> 16B-aligned ptr or 0.
    b.asm.bind(lbl_hl_alloc);
    let hl_al_fail = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, hl_al_fail);
    b.asm.nop();
    b.asm.bltz(reg::A1, hl_al_fail);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A0, 0);
    b.asm.li32(reg::T1, HEAP_MAGIC);
    b.asm.bne(reg::T0, reg::T1, hl_al_fail);
    b.asm.nop();
    let hl_al_nz = b.asm.new_label();
    let hl_al_req_ok = b.asm.new_label();
    b.asm.bne(reg::A1, reg::ZERO, hl_al_nz);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, hl_al_req_ok);
    b.asm.nop();
    b.asm.bind(hl_al_nz);
    b.asm.addiu(reg::T0, reg::A1, 15);
    b.asm.addiu(reg::T1, reg::ZERO, -16);
    b.asm.and(reg::T0, reg::T0, reg::T1); // $t0 = 16-byte-aligned request
    b.asm.blez(reg::T0, hl_al_fail);
    b.asm.nop();
    b.asm.bind(hl_al_req_ok);

    // Mask COP0.STATUS.IEc across chunk list mutation.
    b.asm.mfc0(reg::T8, cop0::STATUS);
    b.asm.li32(reg::T9, 0xFFFF_FFFE); // fills mfc0 load-delay slot
    b.asm.and(reg::T9, reg::T8, reg::T9);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.nop();

    b.asm.lw(reg::T1, reg::A0, 12); // cur = heap->first_chunk
    b.asm.nop();
    let hl_al_loop = b.asm.here();
    let hl_al_next = b.asm.new_label();
    let hl_al_oom = b.asm.new_label();
    let hl_al_no_split = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, hl_al_oom);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T1, 0); // cur->size
    b.asm.lw(reg::T3, reg::T1, 4); // cur->used
    b.asm.nop();
    b.asm.bne(reg::T3, reg::ZERO, hl_al_next);
    b.asm.nop();
    b.asm.sltu(reg::T4, reg::T2, reg::T0); // cur->size < req?
    b.asm.bne(reg::T4, reg::ZERO, hl_al_next);
    b.asm.nop();

    // Mark allocated; split if `cur->size >= req + 32`.
    b.asm.addiu(reg::T3, reg::ZERO, 1);
    b.asm.sw(reg::T3, reg::T1, 4);
    b.asm.addiu(reg::T4, reg::T0, 32);
    b.asm.sltu(reg::T5, reg::T2, reg::T4);
    b.asm.bne(reg::T5, reg::ZERO, hl_al_no_split);
    b.asm.nop();
    b.asm.addu(reg::T5, reg::T1, reg::T0);
    b.asm.addiu(reg::T5, reg::T5, 16); // split = cur + 16 + req
    b.asm.subu(reg::T6, reg::T2, reg::T0);
    b.asm.addiu(reg::T6, reg::T6, -16); // split->size
    b.asm.lw(reg::T7, reg::T1, 8); // old_next = cur->next
    b.asm.nop();
    b.asm.sw(reg::T6, reg::T5, 0);
    b.asm.sw(reg::ZERO, reg::T5, 4);
    b.asm.sw(reg::T7, reg::T5, 8);
    b.asm.sw(reg::T1, reg::T5, 12);
    let hl_al_no_next = b.asm.new_label();
    b.asm.beq(reg::T7, reg::ZERO, hl_al_no_next);
    b.asm.nop();
    b.asm.sw(reg::T5, reg::T7, 12); // old_next->prev = split
    b.asm.bind(hl_al_no_next);
    b.asm.sw(reg::T0, reg::T1, 0);
    b.asm.sw(reg::T5, reg::T1, 8);
    b.asm.bind(hl_al_no_split);
    b.asm.addiu(reg::V0, reg::T1, 16);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(hl_al_next);
    b.asm.lw(reg::T1, reg::T1, 8);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, hl_al_loop);
    b.asm.nop();

    b.asm.bind(hl_al_oom);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.nop();
    b.asm.bind(hl_al_fail);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // HEAPLIB 07h FreeHeapMemory($a0 = heap, $a1 = ptr) -> 0 or -1.
    b.asm.bind(lbl_hl_free);
    let hl_fr_fail = b.asm.new_label();
    let hl_fr_fail_irq = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, hl_fr_fail);
    b.asm.nop();
    b.asm.beq(reg::A1, reg::ZERO, hl_fr_fail);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A0, 0);
    b.asm.li32(reg::T1, HEAP_MAGIC);
    b.asm.bne(reg::T0, reg::T1, hl_fr_fail);
    b.asm.nop();

    b.asm.mfc0(reg::T8, cop0::STATUS);
    b.asm.li32(reg::T9, 0xFFFF_FFFE);
    b.asm.and(reg::T9, reg::T8, reg::T9);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.nop();

    b.asm.addiu(reg::T1, reg::A1, -16); // chunk = ptr - 16
    b.asm.addiu(reg::T2, reg::A0, 16); // heap_start
    b.asm.sltu(reg::T3, reg::T1, reg::T2);
    b.asm.bne(reg::T3, reg::ZERO, hl_fr_fail_irq);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::A0, 4); // total_size
    b.asm.nop();
    b.asm.addu(reg::T2, reg::A0, reg::T2); // heap_end
    b.asm.sltu(reg::T3, reg::T1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, hl_fr_fail_irq);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, 4); // chunk->used
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, hl_fr_fail_irq);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, 4); // chunk->used = 0

    // Forward coalesce with `chunk->next` if free.
    let hl_fr_chk_prev = b.asm.new_label();
    b.asm.lw(reg::T4, reg::T1, 8); // next
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, hl_fr_chk_prev);
    b.asm.nop();
    b.asm.lw(reg::T5, reg::T4, 4); // next->used
    b.asm.nop();
    b.asm.bne(reg::T5, reg::ZERO, hl_fr_chk_prev);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T1, 0); // cur->size
    b.asm.lw(reg::T3, reg::T4, 0); // next->size
    b.asm.lw(reg::T6, reg::T4, 8); // next->next
    b.asm.nop();
    b.asm.addu(reg::T2, reg::T2, reg::T3);
    b.asm.addiu(reg::T2, reg::T2, 16);
    b.asm.sw(reg::T2, reg::T1, 0);
    b.asm.sw(reg::T6, reg::T1, 8);
    b.asm.beq(reg::T6, reg::ZERO, hl_fr_chk_prev);
    b.asm.nop();
    b.asm.sw(reg::T1, reg::T6, 12); // (next->next)->prev = cur

    // Backward coalesce with `chunk->prev` if free.
    b.asm.bind(hl_fr_chk_prev);
    let hl_fr_ok = b.asm.new_label();
    b.asm.lw(reg::T4, reg::T1, 12); // prev
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, hl_fr_ok);
    b.asm.nop();
    b.asm.lw(reg::T5, reg::T4, 4); // prev->used
    b.asm.nop();
    b.asm.bne(reg::T5, reg::ZERO, hl_fr_ok);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T4, 0); // prev->size
    b.asm.lw(reg::T3, reg::T1, 0); // cur->size
    b.asm.lw(reg::T6, reg::T1, 8); // cur->next
    b.asm.nop();
    b.asm.addu(reg::T2, reg::T2, reg::T3);
    b.asm.addiu(reg::T2, reg::T2, 16);
    b.asm.sw(reg::T2, reg::T4, 0);
    b.asm.sw(reg::T6, reg::T4, 8);
    b.asm.beq(reg::T6, reg::ZERO, hl_fr_ok);
    b.asm.nop();
    b.asm.sw(reg::T4, reg::T6, 12); // (cur->next)->prev = prev

    b.asm.bind(hl_fr_ok);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(hl_fr_fail_irq);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.nop();
    b.asm.bind(hl_fr_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // HEAPLIB 08h HeapTotalFreeSize($a0 = heap) -> total free payload bytes.
    b.asm.bind(lbl_hl_total_free);
    let hl_tf_bad = b.asm.new_label();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::A0, reg::ZERO, hl_tf_bad);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A0, 0);
    b.asm.li32(reg::T1, HEAP_MAGIC);
    b.asm.bne(reg::T0, reg::T1, hl_tf_bad);
    b.asm.nop();
    b.asm.mfc0(reg::T8, cop0::STATUS);
    b.asm.li32(reg::T9, 0xFFFF_FFFE);
    b.asm.and(reg::T9, reg::T8, reg::T9);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::A0, 12);
    b.asm.nop();
    let hl_tf_loop = b.asm.here();
    let hl_tf_next = b.asm.new_label();
    let hl_tf_done = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, hl_tf_done);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T1, 0); // size
    b.asm.lw(reg::T3, reg::T1, 4); // used
    b.asm.nop();
    b.asm.bne(reg::T3, reg::ZERO, hl_tf_next);
    b.asm.nop();
    b.asm.addu(reg::V0, reg::V0, reg::T2);
    b.asm.bind(hl_tf_next);
    b.asm.lw(reg::T1, reg::T1, 8);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, hl_tf_loop);
    b.asm.nop();
    b.asm.bind(hl_tf_done);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.nop();
    b.asm.bind(hl_tf_bad);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(sub_first_fit);
    emit_sysmem_first_fit_subroutine(&mut b.asm);

    b.finish_elf(lbl_start)
}

/// Builds the `LOADCORE` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP LOADCORE").
///
/// Registers `"loadcore"` exports (`00h`, `04h`..`07h`, `0Ah`..`0Dh`, `14h`),
/// parses `IOPBTCONF` from `ROMDIR`, dynamically loads/relocates/links/starts
/// every resident IOP module, executes registered post-boot callbacks (such as
/// `EESYNC`), and enters the IOP service loop dispatching incoming SIF1 packets.
#[must_use]
pub fn build_loadcore_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_flush_icache = b.asm.new_label();
    let lbl_flush_dcache = b.asm.new_label();
    let lbl_reg_lib = b.asm.new_label();
    let lbl_rel_lib = b.asm.new_label();
    let lbl_reg_non_auto = b.asm.new_label();
    let lbl_query_lib = b.asm.new_label();
    let lbl_query_boot = b.asm.new_label();
    let lbl_reg_boot = b.asm.new_label();
    let lbl_reg_postboot = b.asm.new_label();
    let lbl_set_reboot_mode = b.asm.new_label();

    let sub_find_romdir = b.asm.new_label();
    let sub_find_rom0 = b.asm.new_label();
    let sub_scan_phdrs = b.asm.new_label();
    let sub_relocate = b.asm.new_label();
    let sub_link_imports = b.asm.new_label();
    let sub_patch_one = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_flush_icache),
        (0x05, lbl_flush_dcache),
        (0x06, lbl_reg_lib),
        (0x07, lbl_rel_lib),
        (0x0A, lbl_reg_non_auto),
        (0x0B, lbl_query_lib),
        (0x0C, lbl_query_boot),
        (0x0D, lbl_reg_boot),
        (0x14, lbl_reg_postboot),
        (0x1B, lbl_set_reboot_mode),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_LOADCORE, 0x0103, &exports);

    // Import SYSMEM exports 04h (AllocSysMemory) and 05h (FreeSysMemory).
    let sysmem_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04, 0x05]);
    let imp_sysmem_alloc = sysmem_stubs[0];
    let imp_sysmem_free = sysmem_stubs[1];

    let str_iopbtconf = b.asm.here();
    b.asm.emit_bytes_padded(b"IOPBTCONF\0");
    let str_iopbtcon2 = b.asm.here();
    b.asm.emit_bytes_padded(b"IOPBTCON2\0");

    // 00h _start($a0 = boot_mode): register own export table, boot all modules in
    // `IOPBTCON2` (boot_mode == 4) or `IOPBTCONF` (boot_mode == 0/2), execute
    // post-boot callbacks, then loop servicing SIF1.
    b.asm.bind(lbl_start);
    b.asm.mov(reg::S7, reg::A0); // save boot_mode (0=cold, 4=IOPBTCON2, 2=overlay)
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(lbl_reg_lib);
    b.asm.nop();

    // On overlay boot (`boot_mode == 2`), restore preserved IOPRP version word
    // from `STATE_REBOOT_RP_VER` (`0x08C8`) into `STATE_IOP_RP_VERSION`.
    let not_overlay_ver = b.asm.new_label();
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.bne(reg::S7, reg::T0, not_overlay_ver);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::ZERO, STATE_REBOOT_RP_VER);
    b.asm.nop();
    b.asm.sw(reg::T1, reg::ZERO, STATE_IOP_RP_VERSION);
    b.asm.bind(not_overlay_ver);

    // Find `IOPBTCON2` (if `boot_mode == 4`) or `IOPBTCONF` (checking active
    // `IOPRP` overlays before `rom0:`).
    let use_btconf = b.asm.new_label();
    let find_bt_script = b.asm.new_label();
    b.asm.addiu(reg::T0, reg::ZERO, 4);
    b.asm.bne(reg::S7, reg::T0, use_btconf);
    b.asm.nop();
    b.la_reloc(reg::A0, str_iopbtcon2);
    b.asm.beq(reg::ZERO, reg::ZERO, find_bt_script);
    b.asm.nop();
    b.asm.bind(use_btconf);
    b.la_reloc(reg::A0, str_iopbtconf);
    b.asm.bind(find_bt_script);
    b.asm.bal(sub_find_rom0);
    b.asm.nop();
    let postboot_phase = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, postboot_phase);
    b.asm.nop();

    b.asm.mov(reg::S0, reg::V0); // cursor into IOPBTCONF
    b.asm.addu(reg::S1, reg::V0, reg::V1); // end of IOPBTCONF

    // Line-by-line parser for `IOPBTCONF`.
    let line_loop = b.asm.here();
    let skip_to_eol = b.asm.new_label();
    let copy_name = b.asm.new_label();
    let name_done = b.asm.new_label();
    let next_line = b.asm.new_label();

    b.asm.sltu(reg::T0, reg::S0, reg::S1);
    b.asm.beq(reg::T0, reg::ZERO, postboot_phase);
    b.asm.nop();
    b.asm.lbu(reg::T0, reg::S0, 0);
    b.asm.nop();
    // Stop on NUL byte (end of padded ROMDIR file).
    b.asm.beq(reg::T0, reg::ZERO, postboot_phase);
    b.asm.nop();
    // Skip blank lines or control directives (`@`, `#`, `!`, `\r`, `\n`).
    b.asm.addiu(reg::T1, reg::ZERO, b'\n' as i16);
    b.asm.beq(reg::T0, reg::T1, next_line);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'\r' as i16);
    b.asm.beq(reg::T0, reg::T1, next_line);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'@' as i16);
    b.asm.beq(reg::T0, reg::T1, skip_to_eol);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'#' as i16);
    b.asm.beq(reg::T0, reg::T1, skip_to_eol);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'!' as i16);
    b.asm.beq(reg::T0, reg::T1, skip_to_eol);
    b.asm.nop();

    // Copy module name into `STATE_SCRATCH_NAME` (max 10 bytes).
    b.asm.addiu(reg::T2, reg::ZERO, STATE_SCRATCH_NAME);
    b.asm.addiu(reg::T3, reg::ZERO, 10);
    b.asm.bind(copy_name);
    b.asm.sltu(reg::T4, reg::S0, reg::S1);
    b.asm.beq(reg::T4, reg::ZERO, name_done);
    b.asm.nop();
    b.asm.lbu(reg::T0, reg::S0, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, name_done);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'\n' as i16);
    b.asm.beq(reg::T0, reg::T1, name_done);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'\r' as i16);
    b.asm.beq(reg::T0, reg::T1, name_done);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, skip_to_eol);
    b.asm.nop();
    b.asm.sb(reg::T0, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.addiu(reg::S0, reg::S0, 1);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, copy_name);
    b.asm.nop();

    b.asm.bind(name_done);
    b.asm.sb(reg::ZERO, reg::T2, 0);

    // Skip `SYSMEM` (`0x4D535953` LE = "SYSM") and `LOADCORE` (`0x44414F4C` = "LOAD")
    // because IOPBOOT already loaded and started them.
    b.asm.lw(reg::T0, reg::ZERO, STATE_SCRATCH_NAME);
    b.asm.li32(reg::T1, u32::from_le_bytes(*b"SYSM"));
    b.asm.beq(reg::T0, reg::T1, skip_to_eol);
    b.asm.nop();
    b.asm.li32(reg::T1, u32::from_le_bytes(*b"LOAD"));
    // Careful: `LOADFILE` ALSO starts with "LOAD"! Check second word != "CORE".
    let not_loadcore = b.asm.new_label();
    b.asm.bne(reg::T0, reg::T1, not_loadcore);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::ZERO, STATE_SCRATCH_NAME + 4);
    b.asm.li32(reg::T3, u32::from_le_bytes(*b"CORE"));
    b.asm.beq(reg::T2, reg::T3, skip_to_eol);
    b.asm.nop();
    b.asm.bind(not_loadcore);

    // Look up module in `ROMDIR`, allocate via SYSMEM, relocate, link, and start!
    // Core kernel/SIF/CDVD/FS boot modules stay on our `rom0:` implementations
    // because they share our internal low-RAM state block and cooperative idle
    // loop; `EESYNC` (and any non-core overlay) checks `IOPRP*.IMG` overlays first.
    b.asm.addiu(reg::A0, reg::ZERO, STATE_SCRATCH_NAME);
    b.asm.lw(reg::T0, reg::ZERO, STATE_SCRATCH_NAME);
    b.asm.li32(reg::T1, u32::from_le_bytes(*b"EESY"));
    let lc_use_overlay = b.asm.new_label();
    let lc_found_mod = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, lc_use_overlay);
    b.asm.nop();
    b.asm.bal(sub_find_rom0);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, lc_found_mod);
    b.asm.nop();
    b.asm.bind(lc_use_overlay);
    b.asm.bal(sub_find_romdir);
    b.asm.nop();
    b.asm.bind(lc_found_mod);
    b.asm.beq(reg::V0, reg::ZERO, skip_to_eol);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::V0); // ROM ELF ptr

    // Scan program headers for `PT_LOAD` (`p_memsz`) and optional `PT_IOPMOD` (`gp`),
    // then allocate via `SYSMEM` export 04h (mode 0).
    b.asm.mov(reg::A0, reg::S2);
    b.asm.bal(sub_scan_phdrs);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, skip_to_eol);
    b.asm.nop();
    b.asm.mov(reg::S5, reg::V1); // gp_off (0 if no PT_IOPMOD)
    b.asm.mov(reg::A0, reg::ZERO); // mode 0
    b.asm.mov(reg::A1, reg::V0); // p_memsz
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_sysmem_alloc);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, skip_to_eol);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::V0); // load_base

    // Relocate ELF32 MIPS IRX into `load_base`.
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::S3);
    b.asm.bal(sub_relocate);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, skip_to_eol);
    b.asm.nop();
    b.asm.mov(reg::S4, reg::V0); // entry_addr

    // Link imports against registered export tables, set `$gp` if `PT_IOPMOD`
    // provided one, call `_start(0, 0)`, and restore `$gp`.
    b.asm.mov(reg::A0, reg::S3);
    b.asm.mov(reg::A1, reg::V1);
    b.asm.bal(sub_link_imports);
    b.asm.nop();
    b.asm.mov(reg::S6, reg::GP);
    let lc_no_gp = b.asm.new_label();
    b.asm.beq(reg::S5, reg::ZERO, lc_no_gp);
    b.asm.nop();
    b.asm.addu(reg::GP, reg::S3, reg::S5);
    b.asm.bind(lc_no_gp);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.jalr(reg::RA, reg::S4);
    b.asm.nop();
    b.asm.mov(reg::GP, reg::S6);

    b.asm.bind(skip_to_eol);
    b.asm.sltu(reg::T0, reg::S0, reg::S1);
    b.asm.beq(reg::T0, reg::ZERO, postboot_phase);
    b.asm.nop();
    b.asm.lbu(reg::T0, reg::S0, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, postboot_phase);
    b.asm.nop();
    b.asm.addiu(reg::S0, reg::S0, 1);
    b.asm.addiu(reg::T1, reg::ZERO, b'\n' as i16);
    b.asm.bne(reg::T0, reg::T1, skip_to_eol);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, line_loop);
    b.asm.nop();

    b.asm.bind(next_line);
    b.asm.addiu(reg::S0, reg::S0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, line_loop);
    b.asm.nop();

    // On overlay boot (`boot_mode == 2`), release the temporary high-RAM
    // `IOPRP*.IMG` reservation once `IOPBTCONF` boot loading has finished,
    // unless an active overlay carries an on-demand `rom0:` module (`flags != 0`
    // at `STATE_UDNL_IMG_TABLE[i] + 12`). Reclaiming ~250 KB of high IOP RAM
    // avoids post-boot `SYSMEM`/`IOPHEAP` OOM on titles with large IOP buffers.
    b.asm.bind(postboot_phase);
    let keep_overlay = b.asm.new_label();
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.bne(reg::S7, reg::T0, keep_overlay);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::ZERO, STATE_UDNL_IMG_COUNT);
    b.asm.nop();
    b.asm.blez(reg::T1, keep_overlay);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, STATE_UDNL_IMG_TABLE);
    b.asm.li32(reg::T3, IOP_HEAP_END);
    let ov_chk_loop = b.asm.here();
    let ov_chk_done = b.asm.new_label();
    b.asm.blez(reg::T1, ov_chk_done);
    b.asm.nop();
    b.asm.lw(reg::T4, reg::T2, 12); // keep_after_boot flag
    b.asm.lw(reg::T5, reg::T2, 0); // buf_ptr
    b.asm.nop();
    b.asm.bne(reg::T4, reg::ZERO, keep_overlay);
    b.asm.nop();
    let ov_chk_next = b.asm.new_label();
    b.asm.beq(reg::T5, reg::ZERO, ov_chk_next);
    b.asm.nop();
    b.asm.sltu(reg::T6, reg::T5, reg::T3);
    b.asm.beq(reg::T6, reg::ZERO, ov_chk_next);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::ZERO, -256);
    b.asm.and(reg::T3, reg::T5, reg::T6);
    b.asm.bind(ov_chk_next);
    b.asm.addiu(reg::T2, reg::T2, 16);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, ov_chk_loop);
    b.asm.nop();
    b.asm.bind(ov_chk_done);
    b.asm.li32(reg::T4, IOP_HEAP_END);
    b.asm.beq(reg::T3, reg::T4, keep_overlay);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_UDNL_IMG_COUNT);
    b.asm.mov(reg::A0, reg::T3);
    b.jal_reloc(imp_sysmem_free);
    b.asm.nop();
    b.asm.bind(keep_overlay);

    // Run registered post-boot callbacks (e.g. `EESYNC` setting `SMFLG |= 40000h`).
    b.asm.lw(reg::S0, reg::ZERO, STATE_LC_POSTBOOT_COUNT);
    b.asm.addiu(reg::S1, reg::ZERO, STATE_LC_POSTBOOT_TABLE);
    let pb_loop = b.asm.here();
    let idle_loop = b.asm.new_label();
    b.asm.blez(reg::S0, idle_loop);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S1, 0); // func
    b.asm.lw(reg::A0, reg::S1, 8); // stat_ptr
    b.asm.nop();
    let pb_skip = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, pb_skip);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T0);
    b.asm.nop();
    b.asm.bind(pb_skip);
    b.asm.addiu(reg::S1, reg::S1, 12);
    b.asm.addiu(reg::S0, reg::S0, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, pb_loop);
    b.asm.nop();

    // Enable IOP hardware interrupts (`I_CTRL = 1`, `COP0.STATUS = IM2 | IEc`)
    // once all boot-resident IRXs and post-boot callbacks have completed, then
    // run one initial full `THREADMAN` tick (`$a0 = 0`) to dispatch any thread
    // started during boot.
    b.asm.bind(idle_loop);
    b.asm.li32(reg::T0, IOP_I_CTRL);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.ori(reg::T1, reg::ZERO, 0x0401);
    b.asm.mtc0(reg::T1, cop0::STATUS);
    b.asm.nop();
    let idle_poll = b.asm.new_label();
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_TICK_FN);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.beq(reg::T0, reg::ZERO, idle_poll);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T0);
    b.asm.nop();

    // IOP idle/service loop:
    // Hardware IRQs (`IEc = 1`) remain enabled throughout the tight poll path so
    // unmasked IRQs vector preemptively without any `MFC0`/`MTC0` COP0 exits or
    // RAM writes per spin. Only the 3 pollable status registers (`DICR2`,
    // `I_STAT`, `DICR`) and `STATE_TH_HAS_TIMERS` are inspected while idle,
    // allowing `ps2-iop-jit` to fast-forward idle slices cleanly.
    // `IEc` is masked only on the slow paths (SIF1 DMA completion, masked VBlank
    // / missed-edge DMA dispatch, or expired `THREADMAN` timers) and restored
    // on return via `STATE_TH_TICK_FN` (`emit_jr_maybe_rfe`) or explicit `mtc0`.
    b.asm.bind(idle_poll);
    let check_vblank = b.asm.new_label();
    let check_dicr = b.asm.new_label();
    let check_th_tick = b.asm.new_label();
    let handle_vblank = b.asm.new_label();
    let idle_full_tick = b.asm.new_label();
    let idle_reenable_iec = b.asm.new_label();

    // 1. Poll SIF1 DMA completion/IQE flag (`DICR2` bit 27).
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 1 << 27);
    b.asm.and(reg::T3, reg::T1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, check_vblank);
    b.asm.nop();

    // Slow path: mask `IEc` while acknowledging SIF1 DMA and running callback.
    // Re-check `DICR2.27` after masking `IEc` because a preemptive DMA IRQ
    // (`VBLANK` `lbl_poll`) may have already acknowledged, dispatched, and
    // re-armed SIF1 between the unguarded poll above and `mtc0`.
    b.asm.mfc0(reg::T4, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T4, reg::T4, 0xFFFE);
    b.asm.mtc0(reg::T4, cop0::STATUS);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.and(reg::T3, reg::T1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, idle_reenable_iec);
    b.asm.nop();
    // Acknowledge DICR2 bit 27 while preserving writable IQE + mask bits (`0x003F_1FFF`).
    b.asm.li32(reg::T3, 0x003F_1FFF);
    b.asm.and(reg::T1, reg::T1, reg::T3);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    // Only clear IopIrq::Dma (bit 3) in I_STAT if no other DMA channel IRQ remains active (DICR.31 == 0).
    let skip_clr_dma_irq = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_DMA_DICR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.bltz(reg::T1, skip_clr_dma_irq);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 3));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.bind(skip_clr_dma_irq);
    // Invoke registered SIF1 DMA callback (`SIFCMD` packet dispatcher), then
    // re-arm IOP DMA ch 10 (SIF1) on both dispatch and null-callback paths so
    // back-to-back EE SIF1 packets drain one batch at a time.
    let rearm_sif1 = b.asm.new_label();
    b.asm.lw(reg::T0, reg::ZERO, STATE_SIF_DMA_CB_FN);
    b.asm.lw(reg::A0, reg::ZERO, STATE_SIF_DMA_CB_ARG);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, rearm_sif1);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T0);
    b.asm.nop();
    b.asm.bind(rearm_sif1);
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, idle_full_tick);
    b.asm.nop();

    // 2. Fast poll for masked VBlank (`I_STAT` bits 0/11) or missed-edge DMA
    //    (`DICR.31` while `I_MASK.3` is set). Reading `I_MASK` is skipped unless
    //    `DICR.31` is asserted so the idle loop touches only pollable regs.
    b.asm.bind(check_vblank);
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, IOP_DMA_DICR);
    b.asm.andi(reg::T1, reg::T1, (1 << 0) | (1 << 11)); // fills $t1 load-delay
    b.asm.bne(reg::T1, reg::ZERO, handle_vblank);
    b.asm.nop();
    b.asm.bind(check_dicr);
    b.asm.lw(reg::T3, reg::T2, 0);
    b.asm.nop();
    b.asm.bgez(reg::T3, check_th_tick);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_MASK);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 1 << 3);
    b.asm.beq(reg::T1, reg::ZERO, check_th_tick);
    b.asm.nop();

    b.asm.bind(handle_vblank);
    b.asm.mfc0(reg::T4, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T4, reg::T4, 0xFFFE);
    b.asm.mtc0(reg::T4, cop0::STATUS);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::ZERO, STATE_VBLANK_POLL_FN);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, idle_full_tick);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T0);
    b.asm.nop();

    // Shared slow-path exit (`IEc == 0`): run full `STATE_TH_TICK_FN($a0 = 0)`
    // so any woken thread is scheduled and `IEc` is re-enabled via `rfe`.
    b.asm.bind(idle_full_tick);
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_TICK_FN);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.beq(reg::T0, reg::ZERO, idle_reenable_iec);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T0);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, idle_poll);
    b.asm.nop();

    b.asm.bind(idle_reenable_iec);
    b.asm.mfc0(reg::T4, cop0::STATUS);
    b.asm.nop();
    b.asm.ori(reg::T4, reg::T4, 1);
    b.asm.mtc0(reg::T4, cop0::STATUS);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, idle_poll);
    b.asm.nop();

    // 3. Fast timer check: skip `STATE_TH_TICK_FN` completely when zero alarms
    //    or `DelayThread` waiters are active; otherwise invoke with `$a0 = 1`
    //    so `lbl_tick` takes its zero-COP0 early return while `now < next_exp`.
    b.asm.bind(check_th_tick);
    b.asm.lw(reg::T1, reg::ZERO, STATE_TH_HAS_TIMERS);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, idle_poll);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_TICK_FN);
    b.asm.addiu(reg::A0, reg::ZERO, 1);
    b.asm.beq(reg::T0, reg::ZERO, idle_poll);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T0);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, idle_poll);
    b.asm.nop();

    // 04h FlushIcache(): flush R3000A L1 I-cache via BIU `FFFE_0130h` if enabled.
    b.asm.bind(lbl_flush_icache);
    b.asm.li32(reg::T0, 0xFFFE_0130);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.andi(reg::T2, reg::T1, 0x0800);
    let ic_done = b.asm.new_label();
    let ic_kseg1 = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, ic_done);
    b.asm.nop();
    // Execute the isolated-cache tag-clear loop uncached from KSEG1 (`| 0xA000_0000`).
    b.la_reloc(reg::T8, ic_kseg1);
    b.asm.lui(reg::T9, 0xA000);
    b.asm.or(reg::T8, reg::T8, reg::T9);
    b.asm.jr(reg::T8);
    b.asm.nop();
    b.asm.bind(ic_kseg1);
    b.asm.mfc0(reg::T3, cop0::STATUS);
    b.asm.addiu(reg::T4, reg::ZERO, -2); // ~1: clears IEc while cache is isolated (fills mfc0 delay slot)
    b.asm.and(reg::T5, reg::T3, reg::T4);
    b.asm.li32(reg::T4, 0x0001_0000); // SR.IsC
    b.asm.or(reg::T5, reg::T5, reg::T4);
    b.asm.ori(reg::T2, reg::T1, 0x0004); // TAG_TEST
    b.asm.sw(reg::T2, reg::T0, 0);
    b.asm.mtc0(reg::T5, cop0::STATUS);
    b.asm.nop();
    b.asm.mov(reg::T6, reg::ZERO);
    b.asm.li32(reg::T7, 256 * 16);
    let ic_loop = b.asm.here();
    b.asm.sw(reg::ZERO, reg::T6, 0);
    b.asm.addiu(reg::T6, reg::T6, 16);
    b.asm.bne(reg::T6, reg::T7, ic_loop);
    b.asm.nop();
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.mtc0(reg::T3, cop0::STATUS);
    b.asm.nop();
    b.asm.bind(ic_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h FlushDcache(): R3000A IOP has no D-cache; clean return.
    b.asm.bind(lbl_flush_dcache);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h RegisterLibraryEntries($a0 = export_table*):
    // Implements exact `ps2tek` major/minor version rules and re-links imports!
    b.asm.bind(lbl_reg_lib);
    let reg_fail = b.asm.new_label();
    let reg_scan = b.asm.new_label();
    let reg_next = b.asm.new_label();
    let reg_prepend = b.asm.new_label();
    let reg_relink = b.asm.new_label();
    let reg_relink_loop = b.asm.new_label();
    let reg_relink_next = b.asm.new_label();
    let reg_ok = b.asm.new_label();

    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);

    b.asm.mov(reg::S0, reg::A0); // new export table
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.li32(reg::T1, EXPORT_MAGIC);
    b.asm.bne(reg::T0, reg::T1, reg_fail);
    b.asm.nop();

    b.asm.lhu(reg::T2, reg::S0, 8); // new version
    b.asm.lw(reg::T3, reg::S0, 12); // new name w0
    b.asm.lw(reg::T4, reg::S0, 16); // new name w1
    b.asm.nop();
    b.asm.srl(reg::T5, reg::T2, 8); // new major
    b.asm.andi(reg::T6, reg::T2, 0xFF); // new minor

    // Walk `STATE_LC_EXPORT_HEAD` tracking prev pointer (`$s2`, 0 = head).
    b.asm.lw(reg::S1, reg::ZERO, STATE_LC_EXPORT_HEAD);
    b.asm.mov(reg::S2, reg::ZERO);
    b.asm.bind(reg_scan);
    b.asm.beq(reg::S1, reg::ZERO, reg_prepend);
    b.asm.nop();
    b.asm.lw(reg::T7, reg::S1, 12);
    b.asm.lw(reg::T8, reg::S1, 16);
    b.asm.nop();
    b.asm.bne(reg::T7, reg::T3, reg_next);
    b.asm.nop();
    b.asm.bne(reg::T8, reg::T4, reg_next);
    b.asm.nop();
    // Same name: compare major versions.
    b.asm.lhu(reg::T7, reg::S1, 8);
    b.asm.nop();
    b.asm.srl(reg::T8, reg::T7, 8); // old major
    b.asm.bne(reg::T8, reg::T5, reg_next); // different major -> keep both!
    b.asm.nop();
    // Same name & same major: require new_minor > old_minor.
    b.asm.andi(reg::T7, reg::T7, 0xFF); // old minor
    b.asm.sltu(reg::T8, reg::T7, reg::T6); // old_minor < new_minor?
    b.asm.beq(reg::T8, reg::ZERO, reg_fail);
    b.asm.nop();

    // Replace `$s1` in list with `$s0` and re-link all tracked imports.
    b.asm.lw(reg::T7, reg::S1, 4); // old->next
    b.asm.nop();
    b.asm.sw(reg::T7, reg::S0, 4); // new->next = old->next
    let rep_head = b.asm.new_label();
    b.asm.beq(reg::S2, reg::ZERO, rep_head);
    b.asm.nop();
    b.asm.sw(reg::S0, reg::S2, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, reg_relink);
    b.asm.nop();
    b.asm.bind(rep_head);
    b.asm.sw(reg::S0, reg::ZERO, STATE_LC_EXPORT_HEAD);
    b.asm.beq(reg::ZERO, reg::ZERO, reg_relink);
    b.asm.nop();

    b.asm.bind(reg_next);
    b.asm.mov(reg::S2, reg::S1);
    b.asm.lw(reg::S1, reg::S1, 4);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, reg_scan);
    b.asm.nop();

    // Not found (or different major): prepend `$s0` to `STATE_LC_EXPORT_HEAD`.
    // Skip walking `STATE_LC_IMPORT_HEAD` when `STATE_LC_UNRESOLVED_COUNT == 0`
    // (O(1) ordered boot; minor-version replacement above always jumps to `reg_relink`).
    b.asm.bind(reg_prepend);
    b.asm.lw(reg::T7, reg::ZERO, STATE_LC_EXPORT_HEAD);
    b.asm.lw(reg::T8, reg::ZERO, STATE_LC_UNRESOLVED_COUNT);
    b.asm.nop();
    b.asm.sw(reg::T7, reg::S0, 4);
    b.asm.sw(reg::S0, reg::ZERO, STATE_LC_EXPORT_HEAD);
    b.asm.beq(reg::T8, reg::ZERO, reg_ok);
    b.asm.nop();

    // Re-link every tracked import table whose 8-byte name matches `$s0`, then
    // flush the IOP L1 I-cache so patched `j target` stubs are visible.
    let reg_relink_done = b.asm.new_label();
    b.asm.bind(reg_relink);
    b.asm.lw(reg::S3, reg::ZERO, STATE_LC_IMPORT_HEAD);
    b.asm.nop();
    b.asm.bind(reg_relink_loop);
    b.asm.beq(reg::S3, reg::ZERO, reg_relink_done);
    b.asm.nop();
    b.asm.lw(reg::T7, reg::S3, 12);
    b.asm.lw(reg::T8, reg::S3, 16);
    b.asm.lw(reg::T3, reg::S0, 12);
    b.asm.lw(reg::T4, reg::S0, 16);
    b.asm.nop();
    b.asm.bne(reg::T7, reg::T3, reg_relink_next);
    b.asm.nop();
    b.asm.bne(reg::T8, reg::T4, reg_relink_next);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S3);
    b.asm.mov(reg::A1, reg::S0);
    b.asm.bal(sub_patch_one);
    b.asm.nop();
    b.asm.bind(reg_relink_next);
    b.asm.lw(reg::S3, reg::S3, 4);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, reg_relink_loop);
    b.asm.nop();
    b.asm.bind(reg_relink_done);
    b.jal_reloc(lbl_flush_icache);
    b.asm.nop();

    b.asm.bind(reg_ok);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(reg_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h ReleaseLibraryEntries($a0 = export_table*)
    b.asm.bind(lbl_rel_lib);
    b.asm.lw(reg::T0, reg::ZERO, STATE_LC_EXPORT_HEAD);
    b.asm.mov(reg::T1, reg::ZERO);
    let rl_loop = b.asm.here();
    let rl_fail = b.asm.new_label();
    let rl_found = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, rl_fail);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::A0, rl_found);
    b.asm.nop();
    b.asm.mov(reg::T1, reg::T0);
    b.asm.lw(reg::T0, reg::T0, 4);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rl_loop);
    b.asm.nop();
    b.asm.bind(rl_found);
    b.asm.lw(reg::T2, reg::T0, 4);
    b.asm.nop();
    let rl_head = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, rl_head);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::T1, 4);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rl_head);
    b.asm.sw(reg::T2, reg::ZERO, STATE_LC_EXPORT_HEAD);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rl_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ah RegisterNonAutoLinkEntries($a0)
    b.asm.bind(lbl_reg_non_auto);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Bh QueryLibraryEntryTable($a0): returns head of export table list.
    b.asm.bind(lbl_query_lib);
    b.asm.lw(reg::V0, reg::ZERO, STATE_LC_EXPORT_HEAD);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ch QueryBootMode($a0 = mode)
    b.asm.bind(lbl_query_boot);
    b.asm.andi(reg::T0, reg::A0, 7);
    b.asm.sll(reg::T0, reg::T0, 2);
    b.asm.lw(reg::V0, reg::T0, STATE_LC_BOOT_MODES);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Dh RegisterBootMode($a0 = boot_mode_ptr)
    b.asm.bind(lbl_reg_boot);
    b.asm.sw(reg::A0, reg::ZERO, STATE_LC_BOOT_MODES);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 14h RegisterPostBootCallback($a0 = func, $a1 = priority, $a2 = stat_ptr)
    b.asm.bind(lbl_reg_postboot);
    b.asm.lw(reg::T0, reg::ZERO, STATE_LC_POSTBOOT_COUNT);
    b.asm.nop();
    b.asm.sltiu(reg::T1, reg::T0, 8);
    let pb_full = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, pb_full);
    b.asm.nop();
    // offset = count * 12 = (count << 3) + (count << 2)
    b.asm.sll(reg::T1, reg::T0, 3);
    b.asm.sll(reg::T2, reg::T0, 2);
    b.asm.addu(reg::T1, reg::T1, reg::T2);
    b.asm.addiu(reg::T1, reg::T1, STATE_LC_POSTBOOT_TABLE);
    b.asm.sw(reg::A0, reg::T1, 0);
    b.asm.sw(reg::A1, reg::T1, 4);
    b.asm.sw(reg::A2, reg::T1, 8);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::ZERO, STATE_LC_POSTBOOT_COUNT);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(pb_full);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Bh SetRebootTimeLibraryHandlingMode($a0 = exp, $a1 = mode): records
    // reboot-time library handling mode bits in the export header when non-null
    // (observed in `loadcore@0x0103:[0x1b]` retail IRX imports).
    b.asm.bind(lbl_set_reboot_mode);
    let srm_done = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, srm_done);
    b.asm.nop();
    b.asm.sh(reg::A1, reg::A0, 10);
    b.asm.bind(srm_done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Embedded helper subroutines.
    b.asm.bind(sub_find_romdir);
    emit_overlay_romdir_find_subroutine(&mut b.asm);
    b.asm.bind(sub_find_rom0);
    emit_romdir_find_subroutine(&mut b.asm);
    b.asm.bind(sub_scan_phdrs);
    emit_scan_irx_phdrs_subroutine(&mut b.asm);
    b.asm.bind(sub_relocate);
    emit_elf32_relocate_subroutine(&mut b.asm);
    b.asm.bind(sub_link_imports);
    emit_scan_and_link_imports_subroutine(&mut b.asm);
    b.asm.bind(sub_patch_one);
    emit_patch_import_table_subroutine(&mut b.asm);

    b.finish_elf(lbl_start)
}

/// Builds the `EXCEPMAN` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP EXCEPMAN").
#[must_use]
pub fn build_excepman_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_reg = b.asm.new_label();
    let lbl_reg_prio = b.asm.new_label();
    let lbl_reg_def = b.asm.new_label();
    let lbl_rel = b.asm.new_label();
    let lbl_rel_def = b.asm.new_label();
    let lbl_dispatch = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_reg),
        (0x05, lbl_reg_prio),
        (0x06, lbl_reg_def),
        (0x07, lbl_rel),
        (0x08, lbl_rel_def),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_EXCEPMAN, 0x0101, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];

    // 00h _start: install `j lbl_dispatch; nop` at 0000_0040h and 0000_0080h.
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.la_reloc(reg::T0, lbl_dispatch);
    b.asm.srl(reg::T0, reg::T0, 2);
    b.asm.li32(reg::T1, 0x03FF_FFFF);
    b.asm.and(reg::T0, reg::T0, reg::T1);
    b.asm.lui(reg::T1, 0x0800);
    b.asm.or(reg::T0, reg::T0, reg::T1); // `j lbl_dispatch`
    b.asm.sw(reg::T0, reg::ZERO, 0x0040);
    b.asm.sw(reg::ZERO, reg::ZERO, 0x0044);
    b.asm.sw(reg::T0, reg::ZERO, 0x0080);
    b.asm.sw(reg::ZERO, reg::ZERO, 0x0084);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Exception dispatcher installed at 0040h / 0080h.
    b.asm.bind(lbl_dispatch);
    let try_default = b.asm.new_label();
    let fallback_ret = b.asm.new_label();
    b.asm.mfc0(reg::K0, cop0::CAUSE);
    b.asm.nop();
    b.asm.srl(reg::K0, reg::K0, 2);
    b.asm.andi(reg::K0, reg::K0, 0x0F);
    b.asm.sll(reg::K1, reg::K0, 2);
    b.asm.lw(reg::K1, reg::K1, STATE_EXCEP_TABLE);
    b.asm.nop();
    b.asm.beq(reg::K1, reg::ZERO, try_default);
    b.asm.nop();
    b.asm.jr(reg::K1);
    b.asm.nop();
    b.asm.bind(try_default);
    b.asm.lw(reg::K1, reg::ZERO, STATE_EXCEP_DEFAULT);
    b.asm.nop();
    b.asm.beq(reg::K1, reg::ZERO, fallback_ret);
    b.asm.nop();
    b.asm.jr(reg::K1);
    b.asm.nop();
    b.asm.bind(fallback_ret);
    b.asm.mfc0(reg::K0, cop0::EPC);
    b.asm.mfc0(reg::K1, cop0::CAUSE);
    b.asm.nop();
    b.asm.srl(reg::K1, reg::K1, 2);
    b.asm.andi(reg::K1, reg::K1, 0x0F);
    let fb_irq_ret = b.asm.new_label();
    b.asm.beq(reg::K1, reg::ZERO, fb_irq_ret);
    b.asm.nop();
    b.asm.addiu(reg::K0, reg::K0, 4);
    b.asm.bind(fb_irq_ret);
    b.asm.jr(reg::K0);
    b.asm.rfe();

    // 04h RegisterExceptionHandler(exc, handler) -> 05h(exc, 2, handler)
    b.asm.bind(lbl_reg);
    b.asm.mov(reg::A2, reg::A1);
    b.asm.addiu(reg::A1, reg::ZERO, 2);
    // fallthrough into 05h
    b.asm.bind(lbl_reg_prio);
    b.asm.andi(reg::T0, reg::A0, 0x0F);
    b.asm.sll(reg::T0, reg::T0, 2);
    b.asm.sw(reg::A2, reg::T0, STATE_EXCEP_TABLE);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h RegisterDefaultExceptionHandler(handler)
    b.asm.bind(lbl_reg_def);
    b.asm.sw(reg::A0, reg::ZERO, STATE_EXCEP_DEFAULT);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h ReleaseExceptionHandler(exc, handler)
    b.asm.bind(lbl_rel);
    b.asm.andi(reg::T0, reg::A0, 0x0F);
    b.asm.sll(reg::T0, reg::T0, 2);
    b.asm.sw(reg::ZERO, reg::T0, STATE_EXCEP_TABLE);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h ReleaseDefaultExceptionHandler(handler)
    b.asm.bind(lbl_rel_def);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_EXCEP_DEFAULT);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `INTRMANI` relocatable ELF32 IRX (documented export name
/// `"intrman"`; `ps2tek`, "BIOS IOP INTRMANI").
#[must_use]
pub fn build_intrmani_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_reg = b.asm.new_label();
    let lbl_rel = b.asm.new_label();
    let lbl_en = b.asm.new_label();
    let lbl_dis = b.asm.new_label();
    let lbl_cpu_dis = b.asm.new_label();
    let lbl_cpu_en = b.asm.new_label();
    let lbl_invoke_kmode = b.asm.new_label();
    let lbl_dis_dispatch = b.asm.new_label();
    let lbl_suspend = b.asm.new_label();
    let lbl_resume = b.asm.new_label();
    let lbl_query_ctx = b.asm.new_label();
    let lbl_query_stack = b.asm.new_label();
    let lbl_catch_multi = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_reg),
        (0x05, lbl_rel),
        (0x06, lbl_en),
        (0x07, lbl_dis),
        (0x08, lbl_cpu_dis),
        (0x09, lbl_cpu_en),
        (0x0E, lbl_invoke_kmode),
        (0x0F, lbl_dis_dispatch),
        (0x10, lbl_en),
        (0x11, lbl_suspend),
        (0x12, lbl_resume),
        (0x17, lbl_query_ctx),
        (0x18, lbl_query_stack),
        (0x19, lbl_catch_multi),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_INTRMAN, 0x0102, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];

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

    // Helper: decode IOP IRQ code `$a0` without clobbering `$a0..$a3` or `$t9`.
    // Returns `$v1`:
    //   0 -> INTC (`0..=25`), `$t0 = STATE_INTR_TABLE + irq*8`, `$t1 = irq`
    //   1 -> DICR DMA ch `0..=6` (`32..=38`), `$t0 = STATE_DMA_INTR_TABLE + ch*8`, `$t1 = ch`
    //   2 -> DICR2 DMA ch `7..=12` (`40..=45`), `$t0 = STATE_DMA_INTR_TABLE + ch*8`, `$t1 = ch - 7`
    //  -1 -> invalid IRQ code (`KE_ILLEGAL_INTRCODE`).
    let sub_decode_irq = b.asm.new_label();

    // 04h RegisterIntrHandler(irq, mode, handler, arg)
    // Error codes per `tests/kernel/iop/interrupt/register.expected` and retail
    // `LIBSD`/`SIO2MAN` DMA channel IRQ registrations (`36`/`40`/`44`/`45`):
    //   -101 (`KE_ILLEGAL_INTRCODE`): `irq` not in `0..=25`, `32..=38`, or `40..=45`
    //   -104 (`KE_FOUND_HANDLER`): handler already registered (even if new `handler == NULL`)
    //   0: success (`handler == NULL` on an empty slot succeeds without installing a handler).
    b.asm.bind(lbl_reg);
    let reg_bad_irq = b.asm.new_label();
    let reg_found = b.asm.new_label();
    let reg_ok = b.asm.new_label();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_decode_irq);
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    b.asm.bltz(reg::V1, reg_bad_irq);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, 0);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::ZERO, reg_found);
    b.asm.nop();
    b.asm.beq(reg::A2, reg::ZERO, reg_ok);
    b.asm.nop();
    b.asm.sw(reg::A2, reg::T0, 0);
    b.asm.sw(reg::A3, reg::T0, 4);
    b.asm.bind(reg_ok);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(reg_bad_irq);
    b.asm.addiu(reg::V0, reg::ZERO, -101);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(reg_found);
    b.asm.addiu(reg::V0, reg::ZERO, -104);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h ReleaseIntrHandler(irq)
    // Error codes per `tests/kernel/iop/interrupt/release.expected`:
    //   -101 (`KE_ILLEGAL_INTRCODE`): `irq` invalid
    //   -105 (`KE_NOTFOUND_HANDLER`): no handler registered for `irq`
    //   0: success.
    b.asm.bind(lbl_rel);
    let rel_bad_irq = b.asm.new_label();
    let rel_not_found = b.asm.new_label();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_decode_irq);
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    b.asm.bltz(reg::V1, rel_bad_irq);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, rel_not_found);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.sw(reg::ZERO, reg::T0, 4);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rel_bad_irq);
    b.asm.addiu(reg::V0, reg::ZERO, -101);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rel_not_found);
    b.asm.addiu(reg::V0, reg::ZERO, -105);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h EnableIntr(irq) / 10h EnableDispatchIntr(irq)
    b.asm.bind(lbl_en);
    let en_bad = b.asm.new_label();
    let en_dma_lo = b.asm.new_label();
    let en_dma_hi = b.asm.new_label();
    let en_enable_irq3 = b.asm.new_label();
    let en_done = b.asm.new_label();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_decode_irq);
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    b.asm.bltz(reg::V1, en_bad);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.beq(reg::V1, reg::T2, en_dma_lo);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 2);
    b.asm.beq(reg::V1, reg::T2, en_dma_hi);
    b.asm.nop();
    // Standard INTC line (`0..=25`): set bit in `I_MASK`.
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sllv(reg::T0, reg::T0, reg::T1);
    b.asm.li32(reg::T2, IOP_I_MASK);
    b.asm.lw(reg::T3, reg::T2, 0);
    b.asm.nop();
    b.asm.or(reg::T3, reg::T3, reg::T0);
    b.asm.sw(reg::T3, reg::T2, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, en_done);
    b.asm.nop();
    // DMA ch 0..=6 (`32..=38`): set mask bit `16 + ch` and master bit 23 in `DICR`.
    b.asm.bind(en_dma_lo);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sllv(reg::T0, reg::T0, reg::T1);
    b.asm.li32(reg::T2, IOP_DMA_DICR);
    b.asm.lw(reg::T3, reg::T2, 0);
    b.asm.li32(reg::T4, 0x00FF_7FFF); // preserve writable bits, never W1C pending flags
    b.asm.and(reg::T3, reg::T3, reg::T4);
    b.asm.or(reg::T3, reg::T3, reg::T0);
    b.asm.lui(reg::T4, 0x0080); // DICR master enable bit 23
    b.asm.or(reg::T3, reg::T3, reg::T4);
    b.asm.sw(reg::T3, reg::T2, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, en_enable_irq3);
    b.asm.nop();
    // DMA ch 7..=12 (`40..=45`): set mask bit `16 + (ch - 7)` in `DICR2` and master bit 23 in `DICR`.
    b.asm.bind(en_dma_hi);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sllv(reg::T0, reg::T0, reg::T1);
    b.asm.li32(reg::T2, IOP_DMA_DICR2);
    b.asm.lw(reg::T3, reg::T2, 0);
    b.asm.li32(reg::T4, 0x003F_1FFF);
    b.asm.and(reg::T3, reg::T3, reg::T4);
    b.asm.or(reg::T3, reg::T3, reg::T0);
    b.asm.sw(reg::T3, reg::T2, 0);
    b.asm.li32(reg::T2, IOP_DMA_DICR);
    b.asm.lw(reg::T3, reg::T2, 0);
    b.asm.li32(reg::T4, 0x00FF_7FFF);
    b.asm.and(reg::T3, reg::T3, reg::T4);
    b.asm.lui(reg::T4, 0x0080);
    b.asm.or(reg::T3, reg::T3, reg::T4);
    b.asm.sw(reg::T3, reg::T2, 0);
    // Ensure INTC `I_MASK` bit 3 (`IopIrq::Dma`) is enabled too.
    b.asm.bind(en_enable_irq3);
    b.asm.li32(reg::T2, IOP_I_MASK);
    b.asm.lw(reg::T3, reg::T2, 0);
    b.asm.nop();
    b.asm.ori(reg::T3, reg::T3, 1 << 3);
    b.asm.sw(reg::T3, reg::T2, 0);
    b.asm.bind(en_done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(en_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -101);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Fh DisableDispatchIntr(irq) -> clear mask bit without touching $a1.
    b.asm.bind(lbl_dis_dispatch);
    b.asm.mov(reg::A1, reg::ZERO);
    // fallthrough into 07h DisableIntr(irq, old_ptr)

    // 07h DisableIntr(irq, old_ptr)
    b.asm.bind(lbl_dis);
    let dis_bad = b.asm.new_label();
    let dis_dma_lo = b.asm.new_label();
    let dis_dma_hi = b.asm.new_label();
    let dis_apply = b.asm.new_label();
    let skip_old = b.asm.new_label();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_decode_irq);
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    b.asm.bltz(reg::V1, dis_bad);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.beq(reg::V1, reg::T2, dis_dma_lo);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 2);
    b.asm.beq(reg::V1, reg::T2, dis_dma_hi);
    b.asm.nop();
    // Standard INTC line (`0..=25`): `$t2 = IOP_I_MASK`, `$t4 = 0xFFFF_FFFF`.
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sllv(reg::T0, reg::T0, reg::T1);
    b.asm.li32(reg::T2, IOP_I_MASK);
    b.asm.addiu(reg::T4, reg::ZERO, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, dis_apply);
    b.asm.nop();
    b.asm.bind(dis_dma_lo);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sllv(reg::T0, reg::T0, reg::T1);
    b.asm.li32(reg::T2, IOP_DMA_DICR);
    b.asm.li32(reg::T4, 0x00FF_7FFF);
    b.asm.beq(reg::ZERO, reg::ZERO, dis_apply);
    b.asm.nop();
    b.asm.bind(dis_dma_hi);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sllv(reg::T0, reg::T0, reg::T1);
    b.asm.li32(reg::T2, IOP_DMA_DICR2);
    b.asm.li32(reg::T4, 0x003F_1FFF);
    b.asm.bind(dis_apply);
    b.asm.lw(reg::T3, reg::T2, 0);
    b.asm.nop();
    b.asm.beq(reg::A1, reg::ZERO, skip_old);
    b.asm.nop();
    b.asm.and(reg::T5, reg::T3, reg::T0);
    b.asm.sltu(reg::T5, reg::ZERO, reg::T5);
    b.asm.sw(reg::T5, reg::A1, 0);
    b.asm.bind(skip_old);
    b.asm.and(reg::T3, reg::T3, reg::T4);
    b.asm.nor(reg::T0, reg::T0, reg::ZERO);
    b.asm.and(reg::T3, reg::T3, reg::T0);
    b.asm.sw(reg::T3, reg::T2, 0);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(dis_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -101);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Shared `sub_decode_irq($a0 = irq)` implementation.
    b.asm.bind(sub_decode_irq);
    let dec_chk_dma_lo = b.asm.new_label();
    let dec_chk_dma_hi = b.asm.new_label();
    let dec_invalid = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 26);
    b.asm.beq(reg::T0, reg::ZERO, dec_chk_dma_lo);
    b.asm.nop();
    b.asm.mov(reg::V1, reg::ZERO);
    b.asm.mov(reg::T1, reg::A0);
    b.asm.sll(reg::T0, reg::A0, 3);
    b.asm.addiu(reg::T0, reg::T0, STATE_INTR_TABLE);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(dec_chk_dma_lo);
    b.asm.addiu(reg::T1, reg::A0, -32);
    b.asm.sltiu(reg::T0, reg::T1, 7); // 32..=38 -> ch 0..=6
    b.asm.beq(reg::T0, reg::ZERO, dec_chk_dma_hi);
    b.asm.nop();
    b.asm.addiu(reg::V1, reg::ZERO, 1);
    b.asm.sll(reg::T0, reg::T1, 3);
    b.asm.addiu(reg::T0, reg::T0, STATE_DMA_INTR_TABLE);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(dec_chk_dma_hi);
    b.asm.addiu(reg::T1, reg::A0, -40);
    b.asm.sltiu(reg::T0, reg::T1, 6); // 40..=45 -> ch 7..=12
    b.asm.beq(reg::T0, reg::ZERO, dec_invalid);
    b.asm.nop();
    b.asm.addiu(reg::V1, reg::ZERO, 2);
    b.asm.addiu(reg::T0, reg::T1, 7); // ch = 7 + (irq - 40)
    b.asm.sll(reg::T0, reg::T0, 3);
    b.asm.addiu(reg::T0, reg::T0, STATE_DMA_INTR_TABLE);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(dec_invalid);
    b.asm.addiu(reg::V1, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h CpuDisableIntr()
    b.asm.bind(lbl_cpu_dis);
    b.asm.li32(reg::T0, IOP_I_CTRL);
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 09h CpuEnableIntr()
    b.asm.bind(lbl_cpu_en);
    b.asm.li32(reg::T0, IOP_I_CTRL);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Eh CpuInvokeInKmode($a0 = fn, $a1..$a3, sp+16 = arg3): tail-call fn(arg0..arg3).
    b.asm.bind(lbl_invoke_kmode);
    let kmode_null = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, kmode_null);
    b.asm.nop();
    b.asm.mov(reg::T9, reg::A0);
    b.asm.mov(reg::A0, reg::A1);
    b.asm.mov(reg::A1, reg::A2);
    b.asm.mov(reg::A2, reg::A3);
    b.asm.lw(reg::A3, reg::SP, 16);
    b.asm.jr(reg::T9); // fills load-delay slot of $a3; delay slot nop completes load
    b.asm.nop();
    b.asm.bind(kmode_null);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 11h CpuSuspendIntr(state_ptr): save old I_CTRL state and write 0 to disable.
    b.asm.bind(lbl_suspend);
    b.asm.li32(reg::T0, IOP_I_CTRL);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.sw(reg::ZERO, reg::T0, 0); // fills load-delay slot of $t1 and disables I_CTRL
    let susp_null = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, susp_null);
    b.asm.nop();
    b.asm.sw(reg::T1, reg::A0, 0);
    b.asm.bind(susp_null);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 12h CpuResumeIntr(state): restore `I_CTRL = 1` only when `state != 0`
    // (interrupts were enabled before the matching `CpuSuspendIntr`). Leaving
    // `I_CTRL` untouched when `state == 0` preserves nested suspend sections
    // (where `I_CTRL` is already 0) and prevents callers that pass a 0 status
    // from `DisableIntr` into `CpuResumeIntr` (observed in DOA2 - Hardcore)
    // from clearing an active `I_CTRL = 1`.
    b.asm.bind(lbl_resume);
    let res_skip = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, res_skip);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_CTRL);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.bind(res_skip);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 17h QueryIntrContext(): returns 1 when inside interrupt dispatch, else 0.
    b.asm.bind(lbl_query_ctx);
    b.asm.lw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.sltu(reg::V0, reg::ZERO, reg::T0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 18h QueryIntrStack(sp) / 19h iCatchMultiIntr()
    b.asm.bind(lbl_query_stack);
    b.asm.bind(lbl_catch_multi);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `DMACMAN` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP DMACMAN").
#[must_use]
pub fn build_dmacman_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_set_madr = b.asm.new_label();
    let lbl_get_madr = b.asm.new_label();
    let lbl_set_bcr = b.asm.new_label();
    let lbl_get_bcr = b.asm.new_label();
    let lbl_set_chcr = b.asm.new_label();
    let lbl_get_chcr = b.asm.new_label();
    let lbl_set_tadr = b.asm.new_label();
    let lbl_get_tadr = b.asm.new_label();
    let lbl_set_dpcr = b.asm.new_label();
    let lbl_get_dpcr = b.asm.new_label();
    let lbl_set_dpcr2 = b.asm.new_label();
    let lbl_get_dpcr2 = b.asm.new_label();
    let lbl_set_dicr = b.asm.new_label();
    let lbl_get_dicr = b.asm.new_label();
    let lbl_set_dicr2 = b.asm.new_label();
    let lbl_get_dicr2 = b.asm.new_label();
    let lbl_request = b.asm.new_label();
    let lbl_transfer = b.asm.new_label();
    let lbl_set_prio = b.asm.new_label();
    let lbl_enable_ch = b.asm.new_label();
    let lbl_disable_ch = b.asm.new_label();
    let sub_chan_base = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_set_madr),
        (0x05, lbl_get_madr),
        (0x06, lbl_set_bcr),
        (0x07, lbl_get_bcr),
        (0x08, lbl_set_chcr),
        (0x09, lbl_get_chcr),
        (0x0A, lbl_set_tadr),
        (0x0B, lbl_get_tadr),
        (0x0E, lbl_set_dpcr),
        (0x0F, lbl_get_dpcr),
        (0x10, lbl_set_dpcr2),
        (0x11, lbl_get_dpcr2),
        (0x14, lbl_set_dicr),
        (0x15, lbl_get_dicr),
        (0x16, lbl_set_dicr2),
        (0x17, lbl_get_dicr2),
        (0x1C, lbl_request),
        (0x20, lbl_transfer),
        (0x21, lbl_set_prio),
        (0x22, lbl_enable_ch),
        (0x23, lbl_disable_ch),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_DMACMAN, 0x0101, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];

    // 00h _start: enable DMACEN, DMACINTEN, and core IOP DMA channels (CDVD, SPU2, SIF0/1, SIO2).
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.asm.li32(reg::T0, IOP_DMA_DMACEN);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T0, IOP_DMA_DMACINTEN);
    b.asm.sw(reg::T1, reg::T0, 0);
    // Enable ch 3 (CDVD, bit 15) and ch 4 (SPU2 Core 0, bit 19) in DPCR.
    b.asm.li32(reg::T0, IOP_DMA_DPCR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, (1 << 15) | (1 << 19));
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    // Enable ch 7 (SPU2 Core 1), 9 (SIF0), 10 (SIF1), 11 (SIO2in), 12 (SIO2out) in DPCR2.
    b.asm.li32(reg::T0, IOP_DMA_DPCR2);
    b.asm.li32(reg::T1, (1 << 3) | (1 << 11) | (1 << 15) | (1 << 19) | (1 << 23));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper: compute channel base address (`$t0`) for channel `$a0` (`0..=12`).
    b.asm.bind(sub_chan_base);
    let hi_ch = b.asm.new_label();
    b.asm.sltiu(reg::T1, reg::A0, 7);
    b.asm.beq(reg::T1, reg::ZERO, hi_ch);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::A0, 4);
    b.asm.li32(reg::T1, IOP_DMA_LO_BASE);
    b.asm.addu(reg::T0, reg::T1, reg::T0);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(hi_ch);
    b.asm.addiu(reg::T0, reg::A0, -7);
    b.asm.sll(reg::T0, reg::T0, 4);
    b.asm.li32(reg::T1, IOP_DMA_HI_BASE);
    b.asm.addu(reg::T0, reg::T1, reg::T0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Per-channel register setters/getters (04h..0Bh).
    for (set_lbl, get_lbl, off) in [
        (lbl_set_madr, lbl_get_madr, 0x0i16),
        (lbl_set_bcr, lbl_get_bcr, 0x4),
        (lbl_set_chcr, lbl_get_chcr, 0x8),
        (lbl_set_tadr, lbl_get_tadr, 0xC),
    ] {
        b.asm.bind(set_lbl);
        b.asm.mov(reg::T9, reg::RA);
        b.asm.bal(sub_chan_base);
        b.asm.nop();
        b.asm.sw(reg::A1, reg::T0, off);
        b.asm.jr(reg::T9);
        b.asm.nop();

        b.asm.bind(get_lbl);
        b.asm.mov(reg::T9, reg::RA);
        b.asm.bal(sub_chan_base);
        b.asm.nop();
        b.asm.lw(reg::V0, reg::T0, off);
        b.asm.nop();
        b.asm.jr(reg::T9);
        b.asm.nop();
    }

    // Global DMA control registers (`DPCR`, `DPCR2`, `DICR`, `DICR2`).
    for (set_lbl, get_lbl, addr) in [
        (lbl_set_dpcr, lbl_get_dpcr, IOP_DMA_DPCR),
        (lbl_set_dpcr2, lbl_get_dpcr2, IOP_DMA_DPCR2),
        (lbl_set_dicr, lbl_get_dicr, IOP_DMA_DICR),
        (lbl_set_dicr2, lbl_get_dicr2, IOP_DMA_DICR2),
    ] {
        b.asm.bind(set_lbl);
        b.asm.li32(reg::T0, addr);
        b.asm.sw(reg::A0, reg::T0, 0);
        b.asm.jr(reg::RA);
        b.asm.nop();

        b.asm.bind(get_lbl);
        b.asm.li32(reg::T0, addr);
        b.asm.lw(reg::V0, reg::T0, 0);
        b.asm.nop();
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 1Ch dmac_request($a0 = ch, $a1 = addr, $a2 = size, $a3 = count, sp+16 = dir):
    // Configures MADR, BCR (`(count << 16) | (size & 0xFFFF)`), and slice-mode CHCR
    // (`(dir & 1) | 0x0200`) without setting START yet; returns 1 on success.
    b.asm.bind(lbl_request);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_chan_base);
    b.asm.nop();
    b.asm.sw(reg::A1, reg::T0, 0x0); // MADR = addr
    b.asm.andi(reg::T1, reg::A2, 0xFFFF);
    b.asm.sll(reg::T2, reg::A3, 16);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0x4); // BCR = (count << 16) | size
    b.asm.lw(reg::T1, reg::SP, 16); // dir (0 = FromPeer, 1 = ToPeer)
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 1);
    b.asm.ori(reg::T1, reg::T1, 0x0200); // slice mode 1
    b.asm.sw(reg::T1, reg::T0, 0x8); // CHCR
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::T9);
    b.asm.nop();

    // 20h dmac_transfer($a0 = ch): starts the configured DMA channel (`CHCR |= START`).
    b.asm.bind(lbl_transfer);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_chan_base);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::T0, 0x8);
    b.asm.lui(reg::T2, 0x0100); // bit 24 = START
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0x8);
    b.asm.jr(reg::T9);
    b.asm.nop();

    // 21h DmaSetChanPrio($a0 = chan, $a1 = val): updates 3-bit priority in
    // `DPCR` (`chan < 7`) or `DPCR2` (`7..=12`), preserving existing enable
    // bit 3 when `val < 8` and setting bit 3 if bit 3 is present in `val`.
    b.asm.bind(lbl_set_prio);
    let sp_done = b.asm.new_label();
    let sp_hi = b.asm.new_label();
    let sp_apply = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 13);
    b.asm.beq(reg::T0, reg::ZERO, sp_done);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 7);
    b.asm.beq(reg::T0, reg::ZERO, sp_hi);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 2); // shift = chan * 4
    b.asm.li32(reg::T0, IOP_DMA_DPCR);
    b.asm.beq(reg::ZERO, reg::ZERO, sp_apply);
    b.asm.nop();
    b.asm.bind(sp_hi);
    b.asm.addiu(reg::T1, reg::A0, -7);
    b.asm.sll(reg::T1, reg::T1, 2); // shift = (chan - 7) * 4
    b.asm.li32(reg::T0, IOP_DMA_DPCR2);
    b.asm.bind(sp_apply);
    b.asm.addiu(reg::T2, reg::ZERO, 7); // 3-bit priority mask
    b.asm.sllv(reg::T2, reg::T2, reg::T1);
    b.asm.nor(reg::T2, reg::T2, reg::ZERO);
    b.asm.andi(reg::T4, reg::A1, 0x0F); // priority bits 0..2 + optional enable bit 3
    b.asm.sllv(reg::T4, reg::T4, reg::T1);
    b.asm.lw(reg::T3, reg::T0, 0);
    b.asm.nop();
    b.asm.and(reg::T3, reg::T3, reg::T2);
    b.asm.or(reg::T3, reg::T3, reg::T4);
    b.asm.sw(reg::T3, reg::T0, 0);
    b.asm.bind(sp_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 22h DmaEnableChan($a0) / 23h DmaDisableChan($a0).
    for (lbl, enable) in [(lbl_enable_ch, true), (lbl_disable_ch, false)] {
        b.asm.bind(lbl);
        let hi = b.asm.new_label();
        let apply = b.asm.new_label();
        b.asm.sltiu(reg::T0, reg::A0, 7);
        b.asm.beq(reg::T0, reg::ZERO, hi);
        b.asm.nop();
        b.asm.sll(reg::T1, reg::A0, 2);
        b.asm.addiu(reg::T1, reg::T1, 3);
        b.asm.li32(reg::T0, IOP_DMA_DPCR);
        b.asm.beq(reg::ZERO, reg::ZERO, apply);
        b.asm.nop();
        b.asm.bind(hi);
        b.asm.addiu(reg::T1, reg::A0, -7);
        b.asm.sll(reg::T1, reg::T1, 2);
        b.asm.addiu(reg::T1, reg::T1, 3);
        b.asm.li32(reg::T0, IOP_DMA_DPCR2);
        b.asm.bind(apply);
        b.asm.addiu(reg::T2, reg::ZERO, 1);
        b.asm.sllv(reg::T2, reg::T2, reg::T1);
        b.asm.lw(reg::T3, reg::T0, 0);
        b.asm.nop();
        if enable {
            b.asm.or(reg::T3, reg::T3, reg::T2);
        } else {
            b.asm.nor(reg::T2, reg::T2, reg::ZERO);
            b.asm.and(reg::T3, reg::T3, reg::T2);
        }
        b.asm.sw(reg::T3, reg::T0, 0);
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    b.finish_elf(lbl_start)
}

/// Builds the `TIMEMANI` relocatable ELF32 IRX (documented export name
/// `"timrman"`; `ps2tek`, "BIOS IOP TIMRMAN", exports `04h..10h`, `14h..18h`).
#[must_use]
pub fn build_timemani_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_alloc = b.asm.new_label();
    let lbl_refer = b.asm.new_label();
    let lbl_free = b.asm.new_label();
    let lbl_set_mode = b.asm.new_label();
    let lbl_get_status = b.asm.new_label();
    let lbl_set_cnt = b.asm.new_label();
    let lbl_get_cnt = b.asm.new_label();
    let lbl_set_cmp = b.asm.new_label();
    let lbl_get_cmp = b.asm.new_label();
    let lbl_set_hold = b.asm.new_label();
    let lbl_get_hold = b.asm.new_label();
    let lbl_get_hold_reg = b.asm.new_label();
    let lbl_get_irq = b.asm.new_label();
    let lbl_set_handler = b.asm.new_label();
    let lbl_set_ovf_handler = b.asm.new_label();
    let lbl_setup = b.asm.new_label();
    let lbl_start_tmr = b.asm.new_label();
    let lbl_stop_tmr = b.asm.new_label();
    let sub_tmr_base = b.asm.new_label();
    let sub_tmr_irq_bit = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_alloc),
        (0x05, lbl_refer),
        (0x06, lbl_free),
        (0x07, lbl_set_mode),
        (0x08, lbl_get_status),
        (0x09, lbl_set_cnt),
        (0x0A, lbl_get_cnt),
        (0x0B, lbl_set_cmp),
        (0x0C, lbl_get_cmp),
        (0x0D, lbl_set_hold),
        (0x0E, lbl_get_hold),
        (0x0F, lbl_get_hold_reg),
        (0x10, lbl_get_irq),
        (0x14, lbl_set_handler),
        (0x15, lbl_set_ovf_handler),
        (0x16, lbl_setup),
        (0x17, lbl_start_tmr),
        (0x18, lbl_stop_tmr),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_TIMRMAN, 0x0103, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];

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

    // Helper: timer base address (`$t0`) for timer index `$a0` (`0..=5`).
    b.asm.bind(sub_tmr_base);
    let hi = b.asm.new_label();
    b.asm.sltiu(reg::T1, reg::A0, 3);
    b.asm.beq(reg::T1, reg::ZERO, hi);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::A0, 4);
    b.asm.li32(reg::T1, 0xBF80_1100);
    b.asm.addu(reg::T0, reg::T1, reg::T0);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(hi);
    b.asm.addiu(reg::T0, reg::A0, -3);
    b.asm.sll(reg::T0, reg::T0, 4);
    b.asm.li32(reg::T1, 0xBF80_1480);
    b.asm.addu(reg::T0, reg::T1, reg::T0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper: compute `1 << irq_code` (`$t8`) for timer index `$a0` (`0..=5`).
    b.asm.bind(sub_tmr_irq_bit);
    let ib_hi = b.asm.new_label();
    let ib_shift = b.asm.new_label();
    b.asm.sltiu(reg::T7, reg::A0, 3);
    b.asm.beq(reg::T7, reg::ZERO, ib_hi);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::A0, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, ib_shift);
    b.asm.nop();
    b.asm.bind(ib_hi);
    b.asm.addiu(reg::T7, reg::A0, 11);
    b.asm.bind(ib_shift);
    b.asm.addiu(reg::T8, reg::ZERO, 1);
    b.asm.sllv(reg::T8, reg::T8, reg::T7);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 04h AllocHardTimer($a0 = source, $a1 = size, $a2 = prescale) -> timid (0..=5) | -1
    // Selects a free hardware timer supporting `(source, size, prescale)` per
    // `ps2tek` ("IOP Timers") and initializes its `mode` register with the
    // requested clock source and prescaler (IRQs disabled) so a subsequent
    // `SetTimerHandler` before `SetupHardTimer` runs at the requested rate.
    b.asm.bind(lbl_alloc);
    b.asm.lw(reg::T0, reg::ZERO, STATE_TIMR_ALLOC_MASK);
    b.asm.mov(reg::T6, reg::ZERO); // fallback-to-timer-0 flag (fills load-delay slot)
    let alloc_chk_hline = b.asm.new_label();
    let alloc_hline_16 = b.asm.new_label();
    let alloc_sys = b.asm.new_label();
    let alloc_sys_p8 = b.asm.new_label();
    let alloc_sys_p8_16 = b.asm.new_label();
    let alloc_sys_p1 = b.asm.new_label();
    let alloc_sys_p1_16 = b.asm.new_label();
    let alloc_scan_init = b.asm.new_label();
    let alloc_found = b.asm.new_label();
    let alloc_fail = b.asm.new_label();

    // source == 2 (pixel clock): Timer 0 only.
    b.asm.addiu(reg::T3, reg::ZERO, 2);
    b.asm.bne(reg::A0, reg::T3, alloc_chk_hline);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 0x01);
    b.asm.beq(reg::ZERO, reg::ZERO, alloc_scan_init);
    b.asm.nop();

    // source == 4 (HBlank): Timer 3 (32-bit) or Timers 1, 3 (16-bit).
    b.asm.bind(alloc_chk_hline);
    b.asm.addiu(reg::T3, reg::ZERO, 4);
    b.asm.bne(reg::A0, reg::T3, alloc_sys);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, 32);
    b.asm.bne(reg::A1, reg::T3, alloc_hline_16);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 0x08);
    b.asm.beq(reg::ZERO, reg::ZERO, alloc_scan_init);
    b.asm.nop();
    b.asm.bind(alloc_hline_16);
    b.asm.addiu(reg::T1, reg::ZERO, 0x0A);
    b.asm.beq(reg::ZERO, reg::ZERO, alloc_scan_init);
    b.asm.nop();

    // SysClock: match prescaler capability (T4/T5 for /16 & /256; T2/T4/T5 for /8).
    b.asm.bind(alloc_sys);
    b.asm.sltiu(reg::T3, reg::A2, 16);
    b.asm.bne(reg::T3, reg::ZERO, alloc_sys_p8);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 0x30); // T4, T5
    b.asm.beq(reg::ZERO, reg::ZERO, alloc_scan_init);
    b.asm.nop();

    b.asm.bind(alloc_sys_p8);
    b.asm.sltiu(reg::T3, reg::A2, 8);
    b.asm.bne(reg::T3, reg::ZERO, alloc_sys_p1);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, 32);
    b.asm.bne(reg::A1, reg::T3, alloc_sys_p8_16);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 0x30); // T4, T5
    b.asm.beq(reg::ZERO, reg::ZERO, alloc_scan_init);
    b.asm.nop();
    b.asm.bind(alloc_sys_p8_16);
    b.asm.addiu(reg::T1, reg::ZERO, 0x34); // T2, T4, T5
    b.asm.beq(reg::ZERO, reg::ZERO, alloc_scan_init);
    b.asm.nop();

    b.asm.bind(alloc_sys_p1);
    b.asm.addiu(reg::T3, reg::ZERO, 32);
    b.asm.bne(reg::A1, reg::T3, alloc_sys_p1_16);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 0x38); // T3, T4, T5
    b.asm.beq(reg::ZERO, reg::ZERO, alloc_scan_init);
    b.asm.nop();
    b.asm.bind(alloc_sys_p1_16);
    b.asm.addiu(reg::T1, reg::ZERO, 0x3E); // T1..=T5, fallback T0
    b.asm.addiu(reg::T6, reg::ZERO, 1);

    b.asm.bind(alloc_scan_init);
    b.asm.mov(reg::T2, reg::ZERO);
    b.asm.addiu(reg::T3, reg::ZERO, 6);
    let alloc_scan = b.asm.here();
    let alloc_try0 = b.asm.new_label();
    let alloc_next = b.asm.new_label();
    b.asm.beq(reg::T2, reg::T3, alloc_try0);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    b.asm.sllv(reg::T4, reg::T4, reg::T2);
    b.asm.and(reg::T5, reg::T1, reg::T4);
    b.asm.beq(reg::T5, reg::ZERO, alloc_next);
    b.asm.nop();
    b.asm.and(reg::T5, reg::T0, reg::T4);
    b.asm.beq(reg::T5, reg::ZERO, alloc_found);
    b.asm.nop();
    b.asm.bind(alloc_next);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, alloc_scan);
    b.asm.nop();

    b.asm.bind(alloc_try0);
    b.asm.beq(reg::T6, reg::ZERO, alloc_fail);
    b.asm.nop();
    b.asm.andi(reg::T5, reg::T0, 1);
    b.asm.bne(reg::T5, reg::ZERO, alloc_fail);
    b.asm.nop();
    b.asm.mov(reg::T2, reg::ZERO);
    b.asm.addiu(reg::T4, reg::ZERO, 1);

    b.asm.bind(alloc_found);
    b.asm.or(reg::T0, reg::T0, reg::T4);
    b.asm.sw(reg::T0, reg::ZERO, STATE_TIMR_ALLOC_MASK);
    b.asm.sll(reg::T5, reg::T2, 4);
    b.asm.addiu(reg::T5, reg::T5, STATE_TIMR_HANDLERS);
    b.asm.sw(reg::ZERO, reg::T5, 0);
    b.asm.sw(reg::ZERO, reg::T5, 4);
    b.asm.sw(reg::ZERO, reg::T5, 8);
    b.asm.sw(reg::ZERO, reg::T5, 12);

    // Initialize hardware timer `mode` with `(source, prescale)` bits (IRQs off).
    b.asm.mov(reg::T3, reg::ZERO);
    let al_set_ext = b.asm.new_label();
    let al_chk_t2 = b.asm.new_label();
    let al_chk_t45 = b.asm.new_label();
    let al_p16 = b.asm.new_label();
    let al_p8 = b.asm.new_label();
    let al_wr_mode = b.asm.new_label();
    let al_hi_base = b.asm.new_label();
    let al_do_wr = b.asm.new_label();
    b.asm.addiu(reg::T5, reg::ZERO, 2);
    b.asm.beq(reg::A0, reg::T5, al_set_ext);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::ZERO, 4);
    b.asm.bne(reg::A0, reg::T5, al_chk_t2);
    b.asm.nop();
    b.asm.bind(al_set_ext);
    b.asm.ori(reg::T3, reg::T3, 0x0100); // external clock (pixel on T0, HBlank on T1/T3)
    b.asm.bind(al_chk_t2);
    b.asm.addiu(reg::T5, reg::ZERO, 2);
    b.asm.bne(reg::T2, reg::T5, al_chk_t45);
    b.asm.nop();
    b.asm.sltiu(reg::T5, reg::A2, 8);
    b.asm.bne(reg::T5, reg::ZERO, al_wr_mode);
    b.asm.nop();
    b.asm.ori(reg::T3, reg::T3, 0x0200); // T2 /8
    b.asm.beq(reg::ZERO, reg::ZERO, al_wr_mode);
    b.asm.nop();
    b.asm.bind(al_chk_t45);
    b.asm.sltiu(reg::T5, reg::T2, 4);
    b.asm.bne(reg::T5, reg::ZERO, al_wr_mode);
    b.asm.nop();
    b.asm.sltiu(reg::T5, reg::A2, 256);
    b.asm.bne(reg::T5, reg::ZERO, al_p16);
    b.asm.nop();
    b.asm.ori(reg::T3, reg::T3, 3 << 13); // /256
    b.asm.beq(reg::ZERO, reg::ZERO, al_wr_mode);
    b.asm.nop();
    b.asm.bind(al_p16);
    b.asm.sltiu(reg::T5, reg::A2, 16);
    b.asm.bne(reg::T5, reg::ZERO, al_p8);
    b.asm.nop();
    b.asm.ori(reg::T3, reg::T3, 2 << 13); // /16
    b.asm.beq(reg::ZERO, reg::ZERO, al_wr_mode);
    b.asm.nop();
    b.asm.bind(al_p8);
    b.asm.sltiu(reg::T5, reg::A2, 8);
    b.asm.bne(reg::T5, reg::ZERO, al_wr_mode);
    b.asm.nop();
    b.asm.ori(reg::T3, reg::T3, 1 << 13); // /8
    b.asm.bind(al_wr_mode);
    b.asm.sltiu(reg::T5, reg::T2, 3);
    b.asm.beq(reg::T5, reg::ZERO, al_hi_base);
    b.asm.nop();
    b.asm.sll(reg::T7, reg::T2, 4);
    b.asm.li32(reg::T5, 0xBF80_1100);
    b.asm.addu(reg::T7, reg::T7, reg::T5);
    b.asm.beq(reg::ZERO, reg::ZERO, al_do_wr);
    b.asm.nop();
    b.asm.bind(al_hi_base);
    b.asm.addiu(reg::T7, reg::T2, -3);
    b.asm.sll(reg::T7, reg::T7, 4);
    b.asm.li32(reg::T5, 0xBF80_1480);
    b.asm.addu(reg::T7, reg::T7, reg::T5);
    b.asm.bind(al_do_wr);
    b.asm.sw(reg::T3, reg::T7, 4);

    b.asm.mov(reg::V0, reg::T2);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(alloc_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h ReferHardTimer($a0 = source, $a1 = size, $a2 = mode, $a3 = modemask)
    b.asm.bind(lbl_refer);
    let ref_16 = b.asm.new_label();
    b.asm.addiu(reg::T0, reg::ZERO, 32);
    b.asm.bne(reg::A1, reg::T0, ref_16);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 3);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(ref_16);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h FreeHardTimer($a0 = timid)
    b.asm.bind(lbl_free);
    let free_bad = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 6);
    b.asm.beq(reg::T0, reg::ZERO, free_bad);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sllv(reg::T1, reg::T1, reg::A0);
    b.asm.nor(reg::T1, reg::T1, reg::ZERO);
    b.asm.lw(reg::T2, reg::ZERO, STATE_TIMR_ALLOC_MASK);
    b.asm.sll(reg::T3, reg::A0, 4); // fills load-delay slot of $t2
    b.asm.and(reg::T2, reg::T2, reg::T1);
    b.asm.sw(reg::T2, reg::ZERO, STATE_TIMR_ALLOC_MASK);
    b.asm.addiu(reg::T3, reg::T3, STATE_TIMR_HANDLERS);
    b.asm.sw(reg::ZERO, reg::T3, 0);
    b.asm.sw(reg::ZERO, reg::T3, 4);
    b.asm.sw(reg::ZERO, reg::T3, 8);
    b.asm.sw(reg::ZERO, reg::T3, 12);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(free_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h SetTimerMode($a0 = timid, $a1 = mode)
    b.asm.bind(lbl_set_mode);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    b.asm.sw(reg::A1, reg::T0, 4);
    b.asm.jr(reg::T9);
    b.asm.nop();

    // 08h GetTimerStatus($a0 = timid) -> reads hardware mode/status register (+4)
    b.asm.bind(lbl_get_status);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    b.asm.lw(reg::V0, reg::T0, 4);
    b.asm.nop();
    b.asm.jr(reg::T9);
    b.asm.nop();

    // 09h SetTimerCounter($a0 = timid, $a1 = count) -> writes count (+0)
    b.asm.bind(lbl_set_cnt);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    b.asm.sw(reg::A1, reg::T0, 0);
    b.asm.jr(reg::T9);
    b.asm.nop();

    // 0Ah GetTimerCounter($a0 = timid) -> reads count (+0)
    b.asm.bind(lbl_get_cnt);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    b.asm.lw(reg::V0, reg::T0, 0);
    b.asm.nop();
    b.asm.jr(reg::T9);
    b.asm.nop();

    // 0Bh SetTimerCompare($a0 = timid, $a1 = compare) -> writes target (+8)
    b.asm.bind(lbl_set_cmp);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    b.asm.sw(reg::A1, reg::T0, 8);
    b.asm.jr(reg::T9);
    b.asm.nop();

    // 0Ch GetTimerCompare($a0 = timid) -> reads target (+8)
    b.asm.bind(lbl_get_cmp);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    b.asm.lw(reg::V0, reg::T0, 8);
    b.asm.nop();
    b.asm.jr(reg::T9);
    b.asm.nop();

    // 0Dh SetHoldMode / 0Eh GetHoldMode / 0Fh GetHoldReg
    b.asm.bind(lbl_set_hold);
    b.asm.bind(lbl_get_hold);
    b.asm.bind(lbl_get_hold_reg);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 10h GetHardTimerIntrCode($a0 = timer 0..5 -> IopIrq 4,5,6,14,15,16).
    b.asm.bind(lbl_get_irq);
    let irq_hi = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 3);
    b.asm.beq(reg::T0, reg::ZERO, irq_hi);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::A0, 4);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(irq_hi);
    b.asm.addiu(reg::V0, reg::A0, 11); // 3+11=14, 4+11=15, 5+11=16
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 14h SetTimerHandler($a0 = timid, $a1 = compare, $a2 = handler, $a3 = common)
    b.asm.bind(lbl_set_handler);
    let sh_bad = b.asm.new_label();
    let sh_no_en = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 6);
    b.asm.beq(reg::T0, reg::ZERO, sh_bad);
    b.asm.nop();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.sll(reg::T2, reg::A0, 4);
    b.asm.addiu(reg::T2, reg::T2, STATE_TIMR_HANDLERS);
    b.asm.sw(reg::A2, reg::T2, 0);
    b.asm.sw(reg::A3, reg::T2, 4);
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    b.asm.sw(reg::A1, reg::T0, 8); // target = compare
    b.asm.beq(reg::A2, reg::ZERO, sh_no_en);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T0, 4);
    b.asm.nop();
    b.asm.ori(reg::T3, reg::T3, 0x0058); // ZERO_RETURN | CMP_IRQ | REPEAT
    b.asm.sw(reg::T3, reg::T0, 4);
    b.asm.bal(sub_tmr_irq_bit);
    b.asm.nop();
    b.asm.li32(reg::T4, IOP_I_MASK);
    b.asm.lw(reg::T5, reg::T4, 0);
    b.asm.nop();
    b.asm.or(reg::T5, reg::T5, reg::T8);
    b.asm.sw(reg::T5, reg::T4, 0);
    b.asm.bind(sh_no_en);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::T9);
    b.asm.nop();
    b.asm.bind(sh_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 15h SetOverflowHandler($a0 = timid, $a1 = handler, $a2 = common)
    b.asm.bind(lbl_set_ovf_handler);
    let soh_bad = b.asm.new_label();
    let soh_no_en = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 6);
    b.asm.beq(reg::T0, reg::ZERO, soh_bad);
    b.asm.nop();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.sll(reg::T2, reg::A0, 4);
    b.asm.addiu(reg::T2, reg::T2, STATE_TIMR_HANDLERS);
    b.asm.sw(reg::A1, reg::T2, 8);
    b.asm.sw(reg::A2, reg::T2, 12);
    b.asm.beq(reg::A1, reg::ZERO, soh_no_en);
    b.asm.nop();
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T0, 4);
    b.asm.nop();
    b.asm.ori(reg::T3, reg::T3, 0x0060); // OVF_IRQ | REPEAT
    b.asm.sw(reg::T3, reg::T0, 4);
    b.asm.bal(sub_tmr_irq_bit);
    b.asm.nop();
    b.asm.li32(reg::T4, IOP_I_MASK);
    b.asm.lw(reg::T5, reg::T4, 0);
    b.asm.nop();
    b.asm.or(reg::T5, reg::T5, reg::T8);
    b.asm.sw(reg::T5, reg::T4, 0);
    b.asm.bind(soh_no_en);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::T9);
    b.asm.nop();
    b.asm.bind(soh_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 16h SetupHardTimer($a0 = timid, $a1 = source, $a2 = mode, $a3 = prescale)
    b.asm.bind(lbl_setup);
    let su_bad = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 6);
    b.asm.beq(reg::T0, reg::ZERO, su_bad);
    b.asm.nop();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    // Build hardware mode bits in `$t2`.
    b.asm.andi(reg::T2, reg::A2, 0x00FF);
    let su_no_ext = b.asm.new_label();
    b.asm.addiu(reg::T3, reg::ZERO, 2);
    let su_set_ext = b.asm.new_label();
    b.asm.beq(reg::A1, reg::T3, su_set_ext);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, 4);
    b.asm.bne(reg::A1, reg::T3, su_no_ext);
    b.asm.nop();
    b.asm.bind(su_set_ext);
    b.asm.ori(reg::T2, reg::T2, 0x0100); // external clock bit 8
    b.asm.bind(su_no_ext);
    // Timer 2 prescaler (bit 9 = /8).
    let su_chk_t45 = b.asm.new_label();
    b.asm.addiu(reg::T3, reg::ZERO, 2);
    b.asm.bne(reg::A0, reg::T3, su_chk_t45);
    b.asm.nop();
    b.asm.sltiu(reg::T3, reg::A3, 8);
    b.asm.bne(reg::T3, reg::ZERO, su_chk_t45);
    b.asm.nop();
    b.asm.ori(reg::T2, reg::T2, 0x0200);
    // Timers 4..5 prescaler (bits 13..14: 0=/1, 1=/8, 2=/16, 3=/256).
    b.asm.bind(su_chk_t45);
    let su_write = b.asm.new_label();
    b.asm.sltiu(reg::T3, reg::A0, 4);
    b.asm.bne(reg::T3, reg::ZERO, su_write);
    b.asm.nop();
    let su_p16 = b.asm.new_label();
    let su_p8 = b.asm.new_label();
    b.asm.sltiu(reg::T3, reg::A3, 256);
    b.asm.bne(reg::T3, reg::ZERO, su_p16);
    b.asm.nop();
    b.asm.ori(reg::T2, reg::T2, 3 << 13);
    b.asm.beq(reg::ZERO, reg::ZERO, su_write);
    b.asm.nop();
    b.asm.bind(su_p16);
    b.asm.sltiu(reg::T3, reg::A3, 16);
    b.asm.bne(reg::T3, reg::ZERO, su_p8);
    b.asm.nop();
    b.asm.ori(reg::T2, reg::T2, 2 << 13);
    b.asm.beq(reg::ZERO, reg::ZERO, su_write);
    b.asm.nop();
    b.asm.bind(su_p8);
    b.asm.sltiu(reg::T3, reg::A3, 8);
    b.asm.bne(reg::T3, reg::ZERO, su_write);
    b.asm.nop();
    b.asm.ori(reg::T2, reg::T2, 1 << 13);
    b.asm.bind(su_write);
    b.asm.sw(reg::T2, reg::T0, 4);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::T9);
    b.asm.nop();
    b.asm.bind(su_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 17h StartHardTimer($a0 = timid)
    b.asm.bind(lbl_start_tmr);
    let st_bad = b.asm.new_label();
    let st_no_cmp = b.asm.new_label();
    let st_no_ovf = b.asm.new_label();
    let st_no_irq = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 6);
    b.asm.beq(reg::T0, reg::ZERO, st_bad);
    b.asm.nop();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T0, 0); // count = 0
    b.asm.lw(reg::T2, reg::T0, 4);
    b.asm.addiu(reg::T3, reg::ZERO, !1i16); // fills load-delay slot of $t2
    b.asm.and(reg::T2, reg::T2, reg::T3); // clear gate enable
    b.asm.sll(reg::T4, reg::A0, 4);
    b.asm.addiu(reg::T4, reg::T4, STATE_TIMR_HANDLERS);
    b.asm.lw(reg::T5, reg::T4, 0); // cmp_fn
    b.asm.lw(reg::T6, reg::T4, 8); // ovf_fn
    b.asm.nop();
    b.asm.beq(reg::T5, reg::ZERO, st_no_cmp);
    b.asm.nop();
    b.asm.ori(reg::T2, reg::T2, 0x0058); // ZERO_RETURN | CMP_IRQ | REPEAT
    b.asm.bind(st_no_cmp);
    b.asm.beq(reg::T6, reg::ZERO, st_no_ovf);
    b.asm.nop();
    b.asm.ori(reg::T2, reg::T2, 0x0060); // OVF_IRQ | REPEAT
    b.asm.bind(st_no_ovf);
    b.asm.sw(reg::T2, reg::T0, 4);
    b.asm.or(reg::T5, reg::T5, reg::T6);
    b.asm.beq(reg::T5, reg::ZERO, st_no_irq);
    b.asm.nop();
    b.asm.bal(sub_tmr_irq_bit);
    b.asm.nop();
    b.asm.li32(reg::T4, IOP_I_MASK);
    b.asm.lw(reg::T5, reg::T4, 0);
    b.asm.nop();
    b.asm.or(reg::T5, reg::T5, reg::T8);
    b.asm.sw(reg::T5, reg::T4, 0);
    b.asm.bind(st_no_irq);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::T9);
    b.asm.nop();
    b.asm.bind(st_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 18h StopHardTimer($a0 = timid)
    b.asm.bind(lbl_stop_tmr);
    let sp_bad = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 6);
    b.asm.beq(reg::T0, reg::ZERO, sp_bad);
    b.asm.nop();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_tmr_base);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, 4);
    b.asm.addiu(reg::T3, reg::ZERO, !0x30i16); // fills load-delay slot of $t2
    b.asm.and(reg::T2, reg::T2, reg::T3); // disable compare & overflow IRQs
    b.asm.sw(reg::T2, reg::T0, 4);
    b.asm.bal(sub_tmr_irq_bit);
    b.asm.nop();
    b.asm.nor(reg::T8, reg::T8, reg::ZERO);
    b.asm.li32(reg::T4, IOP_I_MASK);
    b.asm.lw(reg::T5, reg::T4, 0);
    b.asm.nop();
    b.asm.and(reg::T5, reg::T5, reg::T8);
    b.asm.sw(reg::T5, reg::T4, 0);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::T9);
    b.asm.nop();
    b.asm.bind(sp_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `IOMAN` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP IOMAN").
///
/// Supports driver registration (`14h`/`15h`) and real `rom0:` file I/O
/// (`04h open`, `05h close`, `06h read`, `07h write`, `08h lseek`) backed by
/// `ROMDIR`.
#[must_use]
pub fn build_ioman_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_open = b.asm.new_label();
    let lbl_close = b.asm.new_label();
    let lbl_read = b.asm.new_label();
    let lbl_write = b.asm.new_label();
    let lbl_lseek = b.asm.new_label();
    let lbl_getstat = b.asm.new_label();
    let lbl_add_drv = b.asm.new_label();
    let lbl_del_drv = b.asm.new_label();
    let lbl_ret_zero = b.asm.new_label();
    let lbl_ret_neg1 = b.asm.new_label();
    let sub_find_romdir = b.asm.new_label();
    let lbl_cd_cache = b.asm.new_label();

    // `IOMAN` `v0104` (`ps2tek`, "BIOS IOP IOMAN"): adds `10h getstat` plus
    // newer `17h`/`19h..=22h` exports observed in retail `ioman@0x0104` imports.
    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_open),
        (0x05, lbl_close),
        (0x06, lbl_read),
        (0x07, lbl_write),
        (0x08, lbl_lseek),
        (0x09, lbl_ret_neg1), // ioctl (not implemented)
        (0x0A, lbl_ret_neg1), // remove
        (0x0B, lbl_ret_neg1), // mkdir
        (0x0C, lbl_ret_neg1), // rmdir
        (0x0D, lbl_ret_neg1), // dopen
        (0x0E, lbl_ret_neg1), // dclose
        (0x0F, lbl_ret_neg1), // dread
        (0x10, lbl_getstat),  // getstat
        (0x11, lbl_ret_neg1), // chstat
        (0x12, lbl_ret_neg1), // format
        (0x14, lbl_add_drv),
        (0x15, lbl_del_drv),
        (0x17, lbl_ret_zero), // StdioInit
        (0x19, lbl_ret_neg1), // rename
        (0x1A, lbl_ret_zero), // chdir
        (0x1B, lbl_ret_zero), // sync
        (0x1C, lbl_ret_neg1), // mount
        (0x1D, lbl_ret_neg1), // umount
        (0x1E, lbl_ret_neg1), // lseek64
        (0x1F, lbl_ret_zero), // devctl
        (0x20, lbl_ret_neg1), // symlink
        (0x21, lbl_ret_neg1), // readlink
        (0x22, lbl_ret_neg1), // ioctl2
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_IOMAN, 0x0104, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];

    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_TTY_WRITE_POS);
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.sw(reg::T0, reg::ZERO, STATE_IOMAN_CD_CACHED_LBA);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 04h open($a0 = path, $a1 = mode): supports `cdrom0:`/`cdrom:` via
    // `CDVDMAN` `STATE_CDVD_SEARCH_FN` (`in_use = 2`) and `rom0:` / bare names
    // via `ROMDIR` (`in_use = 1`), allocating FD slots `3..=15` so `0..=2`
    // remain reserved for stdin/stdout/stderr.
    b.asm.bind(lbl_open);
    b.asm.addiu(reg::SP, reg::SP, -64);
    b.asm.sw(reg::S0, reg::SP, 40);
    b.asm.sw(reg::S1, reg::SP, 44);
    b.asm.sw(reg::RA, reg::SP, 48);
    b.asm.mov(reg::S0, reg::A0); // original path
    let open_fail = b.asm.new_label();
    let colon_scan = b.asm.new_label();
    let no_colon = b.asm.new_label();
    let after_prefix = b.asm.new_label();
    let open_cdrom = b.asm.new_label();
    let open_alloc_fd = b.asm.new_label();
    b.asm.mov(reg::T0, reg::S0);
    b.asm.bind(colon_scan);
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, no_colon);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b':' as i16);
    b.asm.beq(reg::T1, reg::T2, after_prefix);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, colon_scan);
    b.asm.nop();

    b.asm.bind(after_prefix);
    // Check if device prefix begins with `'c'` or `'C'` (`cdrom0:` / `cdrom:`).
    b.asm.lbu(reg::T1, reg::S0, 0);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'c' as i16);
    b.asm.beq(reg::T1, reg::T2, open_cdrom);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'C' as i16);
    b.asm.beq(reg::T1, reg::T2, open_cdrom);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::T0, 1); // right after ':' for rom0:
    b.asm.bind(no_colon);
    b.asm.bal(sub_find_romdir);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, open_fail);
    b.asm.nop();
    b.asm.addiu(reg::S1, reg::ZERO, 1); // in_use = 1 (rom0:)
    b.asm.beq(reg::ZERO, reg::ZERO, open_alloc_fd);
    b.asm.nop();

    // `cdrom0:` / `cdrom:` lookup via `CDVDMAN 0Ah` (`STATE_CDVD_SEARCH_FN`).
    b.asm.bind(open_cdrom);
    b.asm.lw(reg::T2, reg::ZERO, STATE_CDVD_SEARCH_FN);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, open_fail);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::SP); // 36-byte sceCdlFILE at SP+0..+36
    b.asm.mov(reg::A1, reg::S0); // full path (sceCdSearchFile strips `cdrom0:`)
    b.asm.jalr(reg::RA, reg::T2);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, open_fail);
    b.asm.nop();
    b.asm.lw(reg::V0, reg::SP, 0); // start_lba
    b.asm.lw(reg::V1, reg::SP, 4); // file_size
    b.asm.addiu(reg::S1, reg::ZERO, 2); // in_use = 2 (cdrom0:)

    // Allocate a free FD slot (`3..=15`) at `STATE_IOMAN_FDS`.
    b.asm.bind(open_alloc_fd);
    b.asm.addiu(reg::T0, reg::ZERO, 3); // fd index starts at 3
    b.asm.addiu(reg::T1, reg::ZERO, STATE_IOMAN_FDS + 48);
    let fd_scan = b.asm.here();
    let fd_next = b.asm.new_label();
    b.asm.sltiu(reg::T2, reg::T0, 16);
    b.asm.beq(reg::T2, reg::ZERO, open_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, 0); // in_use
    b.asm.nop();
    b.asm.bne(reg::T3, reg::ZERO, fd_next);
    b.asm.nop();
    b.asm.sw(reg::S1, reg::T1, 0); // in_use (1 = rom0, 2 = cdrom0)
    b.asm.sw(reg::V0, reg::T1, 4); // rom_addr or start_lba
    b.asm.sw(reg::V1, reg::T1, 8); // size
    b.asm.sw(reg::ZERO, reg::T1, 12); // pos = 0
    b.asm.mov(reg::V0, reg::T0); // return fd
    b.asm.lw(reg::S0, reg::SP, 40);
    b.asm.lw(reg::S1, reg::SP, 44);
    b.asm.lw(reg::RA, reg::SP, 48);
    b.asm.addiu(reg::SP, reg::SP, 64);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(fd_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, fd_scan);
    b.asm.nop();
    b.asm.bind(open_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.lw(reg::S0, reg::SP, 40);
    b.asm.lw(reg::S1, reg::SP, 44);
    b.asm.lw(reg::RA, reg::SP, 48);
    b.asm.addiu(reg::SP, reg::SP, 64);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h close($a0 = fd)
    b.asm.bind(lbl_close);
    b.asm.sltiu(reg::T0, reg::A0, 16);
    let cl_bad = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, cl_bad);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::A0, 4);
    b.asm.addiu(reg::T0, reg::T0, STATE_IOMAN_FDS);
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(cl_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h read($a0 = fd, $a1 = dst, $a2 = size): supports `rom0:` (`in_use = 1`)
    // and `cdrom0:` (`in_use = 2` via `CDVDMAN 06h` `STATE_CDVD_READ_FN`).
    b.asm.bind(lbl_read);
    b.asm.addiu(reg::SP, reg::SP, -64);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::S4, reg::SP, 32);
    b.asm.sw(reg::S5, reg::SP, 36);
    b.asm.sw(reg::S6, reg::SP, 40);
    b.asm.sw(reg::RA, reg::SP, 44);
    let rd_bad = b.asm.new_label();
    let rd_zero = b.asm.new_label();
    let rd_ret = b.asm.new_label();
    let rd_cdrom = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 16);
    b.asm.beq(reg::T0, reg::ZERO, rd_bad);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::A0, 4);
    b.asm.addiu(reg::T0, reg::T0, STATE_IOMAN_FDS);
    b.asm.lw(reg::T1, reg::T0, 0); // in_use
    b.asm.lw(reg::T2, reg::T0, 4); // rom_addr or start_lba
    b.asm.lw(reg::T3, reg::T0, 8); // file_size
    b.asm.lw(reg::T4, reg::T0, 12); // pos
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, rd_bad);
    b.asm.nop();
    b.asm.blez(reg::A2, rd_zero);
    b.asm.nop();
    b.asm.subu(reg::T5, reg::T3, reg::T4); // avail = file_size - pos
    b.asm.blez(reg::T5, rd_zero);
    b.asm.nop();
    b.asm.sltu(reg::T6, reg::A2, reg::T5); // size < avail?
    let rd_clamped = b.asm.new_label();
    b.asm.beq(reg::T6, reg::ZERO, rd_clamped);
    b.asm.nop();
    b.asm.mov(reg::T5, reg::A2); // to_read = min(size, avail)
    b.asm.bind(rd_clamped);

    // Dispatch `in_use == 2` (`cdrom0:`) vs `in_use == 1` (`rom0:`).
    b.asm.addiu(reg::T6, reg::ZERO, 2);
    b.asm.beq(reg::T1, reg::T6, rd_cdrom);
    b.asm.nop();

    // `rom0:` direct memory copy.
    b.asm.addu(reg::T2, reg::T2, reg::T4); // src = rom_addr + pos
    b.asm.mov(reg::T6, reg::A1); // dst
    b.asm.mov(reg::V0, reg::T5); // return value
    b.asm.addu(reg::T4, reg::T4, reg::T5);
    b.asm.sw(reg::T4, reg::T0, 12); // update pos
    let rd_loop = b.asm.here();
    b.asm.beq(reg::T5, reg::ZERO, rd_ret);
    b.asm.nop();
    b.asm.lbu(reg::T7, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.sb(reg::T7, reg::T6, 0);
    b.asm.addiu(reg::T6, reg::T6, 1);
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, rd_loop);
    b.asm.nop();

    // `cdrom0:` read via `STATE_CDVD_READ_FN` (`CDVDMAN 06h`):
    // 1. Direct multi-sector reads (up to 32 sectors = 64 KB per `CDVDMAN 06h`
    //    call) whenever file offset is 2048-byte aligned, `rem >= 2048`, and
    //    `dst` is 4-byte aligned.
    // 2. Private 2048-byte cached single-sector path (`lbl_cd_cache` keyed by
    //    `STATE_IOMAN_CD_CACHED_LBA`) for unaligned/small sequential reads.
    b.asm.bind(rd_cdrom);
    b.asm.mov(reg::S0, reg::T0); // fd slot ptr
    b.asm.mov(reg::S1, reg::T2); // start_lba
    b.asm.mov(reg::S2, reg::A1); // dst cursor
    b.asm.mov(reg::S3, reg::T4); // byte pos
    b.asm.mov(reg::S4, reg::T5); // remaining bytes
    b.asm.mov(reg::S5, reg::T5); // total to return
    b.asm.lw(reg::S6, reg::ZERO, STATE_CDVD_READ_FN);
    b.asm.nop();
    b.asm.beq(reg::S6, reg::ZERO, rd_bad);
    b.asm.nop();

    let cd_rd_loop = b.asm.here();
    let cd_rd_done = b.asm.new_label();
    let cd_single_sec = b.asm.new_label();
    b.asm.blez(reg::S4, cd_rd_done);
    b.asm.nop();

    // Fast path: `(pos & 0x7FF) == 0 && rem >= 2048 && (dst & 3) == 0`.
    b.asm.andi(reg::T0, reg::S3, 0x07FF);
    b.asm.bne(reg::T0, reg::ZERO, cd_single_sec);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::S4, 2048);
    b.asm.bne(reg::T0, reg::ZERO, cd_single_sec);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S2, 3);
    b.asm.bne(reg::T0, reg::ZERO, cd_single_sec);
    b.asm.nop();

    b.asm.srl(reg::T1, reg::S4, 11); // n_sec = rem >> 11
    b.asm.sltiu(reg::T0, reg::T1, 33);
    let cd_nsec_ok = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, cd_nsec_ok);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 32);
    b.asm.bind(cd_nsec_ok);
    b.asm.sw(reg::T1, reg::SP, 48); // preserve n_sec across CDVDMAN 06h
    b.asm.srl(reg::T0, reg::S3, 11);
    b.asm.addu(reg::A0, reg::S1, reg::T0); // lba
    b.asm.mov(reg::A1, reg::T1); // sectors
    b.asm.mov(reg::A2, reg::S2); // direct dst
    b.asm.mov(reg::A3, reg::ZERO);
    b.asm.jalr(reg::RA, reg::S6);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::SP, 48);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::T1, 11); // bytes = n_sec * 2048
    b.asm.addu(reg::S3, reg::S3, reg::T1);
    b.asm.addu(reg::S2, reg::S2, reg::T1);
    b.asm.subu(reg::S4, reg::S4, reg::T1);
    b.asm.beq(reg::ZERO, reg::ZERO, cd_rd_loop);
    b.asm.nop();

    // Cached single-sector path via `lbl_cd_cache`.
    b.asm.bind(cd_single_sec);
    b.asm.srl(reg::T0, reg::S3, 11); // sector index = pos >> 11
    b.asm.addu(reg::A0, reg::S1, reg::T0); // lba = start_lba + sector_index
    b.asm.lw(reg::T1, reg::ZERO, STATE_IOMAN_CD_CACHED_LBA);
    b.asm.nop();
    let cd_cache_hit = b.asm.new_label();
    b.asm.beq(reg::A0, reg::T1, cd_cache_hit);
    b.asm.nop();
    b.asm.sw(reg::A0, reg::SP, 48); // preserve lba across CDVDMAN 06h
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.la_reloc(reg::A2, lbl_cd_cache);
    b.asm.mov(reg::A3, reg::ZERO);
    b.asm.jalr(reg::RA, reg::S6);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::SP, 48);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::ZERO, STATE_IOMAN_CD_CACHED_LBA);

    b.asm.bind(cd_cache_hit);
    // `sec_off = pos & 0x7FF`, `chunk = min(S4, 2048 - sec_off)`.
    b.asm.andi(reg::T0, reg::S3, 0x07FF);
    b.asm.addiu(reg::T1, reg::ZERO, 2048);
    b.asm.subu(reg::T1, reg::T1, reg::T0); // sec_avail
    b.asm.sltu(reg::T2, reg::S4, reg::T1);
    let cd_chunk_ok = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, cd_chunk_ok);
    b.asm.nop();
    b.asm.mov(reg::T1, reg::S4);
    b.asm.bind(cd_chunk_ok);

    b.la_reloc(reg::T2, lbl_cd_cache);
    b.asm.addu(reg::T2, reg::T2, reg::T0); // src = lbl_cd_cache + sec_off
    b.asm.mov(reg::T3, reg::S2); // dst
    b.asm.mov(reg::T4, reg::T1); // count

    // Fast word copy when `((src | dst) & 3) == 0 && count >= 4`.
    b.asm.or(reg::T5, reg::T2, reg::T3);
    b.asm.andi(reg::T5, reg::T5, 3);
    let cd_cp_byte = b.asm.new_label();
    b.asm.bne(reg::T5, reg::ZERO, cd_cp_byte);
    b.asm.nop();
    let cd_cp_word = b.asm.here();
    b.asm.sltiu(reg::T5, reg::T4, 4);
    b.asm.bne(reg::T5, reg::ZERO, cd_cp_byte);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 4);
    b.asm.sw(reg::T6, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 4);
    b.asm.addiu(reg::T4, reg::T4, -4);
    b.asm.beq(reg::ZERO, reg::ZERO, cd_cp_word);
    b.asm.nop();

    b.asm.bind(cd_cp_byte);
    let cd_cp_done = b.asm.new_label();
    b.asm.beq(reg::T4, reg::ZERO, cd_cp_done);
    b.asm.nop();
    b.asm.lbu(reg::T6, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.sb(reg::T6, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.addiu(reg::T4, reg::T4, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, cd_cp_byte);
    b.asm.nop();

    b.asm.bind(cd_cp_done);
    b.asm.addu(reg::S3, reg::S3, reg::T1); // pos += chunk
    b.asm.addu(reg::S2, reg::S2, reg::T1); // dst += chunk
    b.asm.subu(reg::S4, reg::S4, reg::T1); // rem -= chunk
    b.asm.beq(reg::ZERO, reg::ZERO, cd_rd_loop);
    b.asm.nop();

    b.asm.bind(cd_rd_done);
    b.asm.sw(reg::S3, reg::S0, 12); // store updated pos
    b.asm.mov(reg::V0, reg::S5); // return total read
    b.asm.beq(reg::ZERO, reg::ZERO, rd_ret);
    b.asm.nop();

    b.asm.bind(rd_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, rd_ret);
    b.asm.nop();
    b.asm.bind(rd_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.bind(rd_ret);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::S4, reg::SP, 32);
    b.asm.lw(reg::S5, reg::SP, 36);
    b.asm.lw(reg::S6, reg::SP, 40);
    b.asm.lw(reg::RA, reg::SP, 44);
    b.asm.addiu(reg::SP, reg::SP, 64);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h write($a0 = fd, $a1 = ptr, $a2 = size): for fd == 1 (stdout) or
    // fd == 2 (stderr), copy `size` bytes into the read-only host-observable
    // TTY ring at `IOP_TTY_RING_ADDR`, advancing `STATE_TTY_WRITE_POS`.
    b.asm.bind(lbl_write);
    let wr_done = b.asm.new_label();
    let wr_is_tty = b.asm.new_label();
    b.asm.blez(reg::A2, wr_done);
    b.asm.nop();
    b.asm.beq(reg::A1, reg::ZERO, wr_done);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.beq(reg::A0, reg::T0, wr_is_tty);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.bne(reg::A0, reg::T0, wr_done);
    b.asm.nop();

    b.asm.bind(wr_is_tty);
    b.asm.lw(reg::T0, reg::ZERO, STATE_TTY_WRITE_POS);
    b.asm.mov(reg::T1, reg::A1); // src ptr (fills R3000A load-delay slot)
    b.asm.mov(reg::T2, reg::A2); // remaining bytes
    b.asm.li32(reg::T3, IOP_TTY_RING_ADDR);
    let wr_loop = b.asm.here();
    b.asm.lbu(reg::T4, reg::T1, 0);
    b.asm.andi(reg::T5, reg::T0, (IOP_TTY_RING_SIZE - 1) as u16); // fills load-delay slot
    b.asm.addu(reg::T5, reg::T3, reg::T5);
    b.asm.sb(reg::T4, reg::T5, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, wr_loop);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::ZERO, STATE_TTY_WRITE_POS);

    b.asm.bind(wr_done);
    b.asm.mov(reg::V0, reg::A2);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h lseek($a0 = fd, $a1 = pos, $a2 = whence)
    b.asm.bind(lbl_lseek);
    let ls_bad = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 16);
    b.asm.beq(reg::T0, reg::ZERO, ls_bad);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::A0, 4);
    b.asm.addiu(reg::T0, reg::T0, STATE_IOMAN_FDS);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.lw(reg::T2, reg::T0, 8); // size
    b.asm.lw(reg::T3, reg::T0, 12); // pos
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, ls_bad);
    b.asm.nop();
    let ls_cur = b.asm.new_label();
    let ls_end = b.asm.new_label();
    let ls_store = b.asm.new_label();
    b.asm.bne(reg::A2, reg::ZERO, ls_cur);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::A1); // SEEK_SET
    b.asm.beq(reg::ZERO, reg::ZERO, ls_store);
    b.asm.nop();
    b.asm.bind(ls_cur);
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    b.asm.bne(reg::A2, reg::T4, ls_end);
    b.asm.nop();
    b.asm.addu(reg::V0, reg::T3, reg::A1); // SEEK_CUR
    b.asm.beq(reg::ZERO, reg::ZERO, ls_store);
    b.asm.nop();
    b.asm.bind(ls_end);
    b.asm.addu(reg::V0, reg::T2, reg::A1); // SEEK_END
    b.asm.bind(ls_store);
    b.asm.sw(reg::V0, reg::T0, 12);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(ls_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 10h getstat($a0 = path, $a1 = stat_ptr): resolves `cdrom0:`/`cdrom:` via
    // `STATE_CDVD_SEARCH_FN` and `rom0:`/bare names via `ROMDIR`, filling a
    // 64-byte `IOStat` struct (`+0 mode` provisional `0x2124` regular readable
    // file, `+4 attr = 0`, `+8 size`, `+36 hisize = 0`; exact retail `mode`/
    // `attr`/timestamp bit layouts not known). Returns `0` or `-2` (`-ENOENT`).
    b.asm.bind(lbl_getstat);
    b.asm.addiu(reg::SP, reg::SP, -64);
    b.asm.sw(reg::S0, reg::SP, 40);
    b.asm.sw(reg::S1, reg::SP, 44);
    b.asm.sw(reg::RA, reg::SP, 48);
    let gs_fail = b.asm.new_label();
    let gs_ret = b.asm.new_label();
    let gs_colon_scan = b.asm.new_label();
    let gs_no_colon = b.asm.new_label();
    let gs_after_prefix = b.asm.new_label();
    let gs_cdrom = b.asm.new_label();
    let gs_fill = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, gs_fail);
    b.asm.nop();
    b.asm.beq(reg::A1, reg::ZERO, gs_fail);
    b.asm.nop();
    b.asm.mov(reg::S0, reg::A0); // path
    b.asm.mov(reg::S1, reg::A1); // stat_ptr

    // Zero all 64 bytes of `*stat_ptr`.
    b.asm.mov(reg::T0, reg::S1);
    b.asm.addiu(reg::T1, reg::S1, 64);
    let gs_zloop = b.asm.here();
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.bne(reg::T0, reg::T1, gs_zloop);
    b.asm.sw(reg::ZERO, reg::T0, -4);

    // Scan path for device separator `':'`.
    b.asm.mov(reg::T0, reg::S0);
    b.asm.bind(gs_colon_scan);
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, gs_no_colon);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b':' as i16);
    b.asm.beq(reg::T1, reg::T2, gs_after_prefix);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, gs_colon_scan);
    b.asm.nop();

    b.asm.bind(gs_after_prefix);
    b.asm.lbu(reg::T1, reg::S0, 0);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'c' as i16);
    b.asm.beq(reg::T1, reg::T2, gs_cdrom);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'C' as i16);
    b.asm.beq(reg::T1, reg::T2, gs_cdrom);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::T0, 1); // after ':' for rom0:
    b.asm.bind(gs_no_colon);
    b.asm.bal(sub_find_romdir);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, gs_fail);
    b.asm.nop();
    b.asm.mov(reg::T0, reg::V1); // rom0 file size
    b.asm.beq(reg::ZERO, reg::ZERO, gs_fill);
    b.asm.nop();

    b.asm.bind(gs_cdrom);
    b.asm.lw(reg::T2, reg::ZERO, STATE_CDVD_SEARCH_FN);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, gs_fail);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::SP); // 36-byte sceCdlFILE at SP+0..+36
    b.asm.mov(reg::A1, reg::S0);
    b.asm.jalr(reg::RA, reg::T2);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, gs_fail);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::SP, 4); // file_size
    b.asm.nop();

    b.asm.bind(gs_fill);
    b.asm.addiu(reg::T1, reg::ZERO, 0x2124); // provisional FIO_S_IFREG | 0444
    b.asm.sw(reg::T1, reg::S1, 0); // mode
    b.asm.sw(reg::ZERO, reg::S1, 4); // attr
    b.asm.sw(reg::T0, reg::S1, 8); // size
    b.asm.sw(reg::ZERO, reg::S1, 36); // hisize
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, gs_ret);
    b.asm.nop();

    b.asm.bind(gs_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -2); // -ENOENT
    b.asm.bind(gs_ret);
    b.asm.lw(reg::S0, reg::SP, 40);
    b.asm.lw(reg::S1, reg::SP, 44);
    b.asm.lw(reg::RA, reg::SP, 48);
    b.asm.addiu(reg::SP, reg::SP, 64);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_ret_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_ret_neg1);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 14h int AddDrv(IODevice *device): records `(device->name, device)` in
    // the first free `STATE_IOMAN_DRVS` slot (`ps2tek`, "BIOS IOP IOMAN";
    // `device->name` at `+0`, `device->ops` at `+16`).
    b.asm.bind(lbl_add_drv);
    let drv_fail = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, drv_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::A0, 0); // device->name
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, drv_fail);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, STATE_IOMAN_DRVS);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_IOMAN_DRVS + 64);
    let drv_loop = b.asm.here();
    let drv_next = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, drv_fail);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, 0);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::ZERO, drv_next);
    b.asm.nop();
    b.asm.sw(reg::T3, reg::T0, 0); // name_ptr
    b.asm.sw(reg::A0, reg::T0, 4); // device_ptr
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(drv_next);
    b.asm.addiu(reg::T0, reg::T0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, drv_loop);
    b.asm.nop();
    b.asm.bind(drv_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 15h int DelDrv(const char *name): clears the first matching driver slot
    // by comparing the NUL-terminated driver name string.
    b.asm.bind(lbl_del_drv);
    let dd_fail = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, dd_fail);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, STATE_IOMAN_DRVS);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_IOMAN_DRVS + 64);
    let dd_loop = b.asm.here();
    let dd_next = b.asm.new_label();
    let dd_match = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, dd_fail);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, 0); // slot name_ptr
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, dd_next);
    b.asm.nop();
    b.asm.mov(reg::T3, reg::T2);
    b.asm.mov(reg::T4, reg::A0);
    let dd_cmp = b.asm.here();
    b.asm.lbu(reg::T5, reg::T3, 0);
    b.asm.lbu(reg::T6, reg::T4, 0);
    b.asm.nop();
    b.asm.bne(reg::T5, reg::T6, dd_next);
    b.asm.nop();
    b.asm.beq(reg::T5, reg::ZERO, dd_match);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, dd_cmp);
    b.asm.nop();
    b.asm.bind(dd_match);
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.sw(reg::ZERO, reg::T0, 4);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(dd_next);
    b.asm.addiu(reg::T0, reg::T0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, dd_loop);
    b.asm.nop();
    b.asm.bind(dd_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(sub_find_romdir);
    emit_romdir_find_subroutine(&mut b.asm);

    // Private 2048-byte `cdrom0:` sector cache (isolated from `IOP_CDVD_SECTOR_BUF`).
    b.asm.bind(lbl_cd_cache);
    for _ in 0..512 {
        b.asm.emit(0);
    }

    b.finish_elf(lbl_start)
}

/// Builds the `ROMDRV` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP ROMDRV").
///
/// Has no exports; registers `"rom0"` with `IOMAN` export `14h` (`AddDrv`).
#[must_use]
pub fn build_romdrv_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let ioman_stubs = b.emit_import_table(EXPORT_NAME_IOMAN, 0x0101, &[0x14]);
    let imp_add_drv = ioman_stubs[0];

    let dev_name = b.asm.here();
    b.asm.emit_bytes_padded(b"rom0\0");
    // 20-byte `IODevice`: `{ name (+0), type (+4), version (+8), desc (+12), ops (+16) }`.
    let rom_dev = b.asm.here();
    b.word_reloc(dev_name);
    b.asm.emit(0x10);
    b.asm.emit(1);
    b.word_reloc(dev_name);
    b.asm.emit(0);

    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.la_reloc(reg::A0, rom_dev);
    b.jal_reloc(imp_add_drv);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `MODLOAD` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP MODLOAD").
///
/// Loads and starts ELF32 MIPS IRX modules from `rom0:` paths (`06h`/`07h`) or
/// in-memory buffers (`09h`/`0Ah`), applying `R_MIPS_32`/`26`/`HI16`/`LO16`
/// relocations, linking `41E00000h` import stubs against `LOADCORE`'s export
/// list, flushing the IOP I-cache, and invoking `_start`.
#[must_use]
pub fn build_modload_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_reboot = b.asm.new_label();
    let lbl_load_mod = b.asm.new_label();
    let lbl_load_start = b.asm.new_label();
    let lbl_start_mod = b.asm.new_label();
    let lbl_load_buf_addr = b.asm.new_label();
    let lbl_load_buf = b.asm.new_label();
    let lbl_stop_mod = b.asm.new_label();
    let lbl_unload_mod = b.asm.new_label();
    let lbl_search_by_name = b.asm.new_label();
    let lbl_search_by_addr = b.asm.new_label();
    let lbl_alloc_load_mem = b.asm.new_label();
    let lbl_free_load_mem = b.asm.new_label();
    let lbl_ret_zero = b.asm.new_label();

    let sub_find_romdir = b.asm.new_label();
    let sub_find_rom0 = b.asm.new_label();
    let sub_scan_phdrs = b.asm.new_label();
    let sub_relocate = b.asm.new_label();
    let sub_link_imports = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_reboot),
        (0x05, lbl_load_mod),
        (0x06, lbl_load_mod),
        (0x07, lbl_load_start),
        (0x08, lbl_start_mod),
        (0x09, lbl_load_buf_addr),
        (0x0A, lbl_load_buf),
        (0x0C, lbl_ret_zero),
        (0x0D, lbl_ret_zero),
        (0x11, lbl_ret_zero),
        // Provisional `12h`/`13h` exports observed in retail `modload@0x0106..0x0107`
        // imports (exact behavior not known; safe zero stubs).
        (0x12, lbl_ret_zero),
        (0x13, lbl_ret_zero),
        // `14h` StopModule, `15h` UnloadModule, `16h` SearchModuleByName,
        // `17h` SearchModuleByAddress (observed in `modload@0x0106` imports and
        // `LOADFILE` `fno = 7..=0xA`).
        (0x14, lbl_stop_mod),
        (0x15, lbl_unload_mod),
        (0x16, lbl_search_by_name),
        (0x17, lbl_search_by_addr),
        // `1Ch` AllocLoadMemory (`SYSMEM 04h`) observed in `modload@0x0104:[0x1c]`
        // (`SQIOPMEM.IRX` in Final Fantasy XI: `(type=0, size=0x84c00, addr=0)`),
        // paired with `1Dh` FreeLoadMemory (`SYSMEM 05h`).
        (0x1C, lbl_alloc_load_mem),
        (0x1D, lbl_free_load_mem),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_MODLOAD, 0x0108, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x04, 0x06]);
    let imp_flush_icache = lc_stubs[0];
    let imp_reg_lib = lc_stubs[1];
    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04, 0x05]);
    let imp_sysmem_alloc = sm_stubs[0];
    let imp_sysmem_free = sm_stubs[1];
    let cd_stubs = b.emit_import_table(EXPORT_NAME_CDVDMAN, 0x0101, &[0x06, 0x0A]);
    let imp_cd_read = cd_stubs[0];
    let imp_cd_search = cd_stubs[1];

    let str_iopboot = b.asm.here();
    b.asm.emit_bytes_padded(b"IOPBOOT\0");

    // Boot-resident core service names that do not register a `LOADCORE` export
    // table, recognized by `MODLOAD 16h` (`SearchModuleByName`; observed in
    // Jak 3 and Jak X querying `"cdvd_ee_driver"`).
    let core_service_names: &[&[u8]] = &[
        b"CDVD_EE_DRIVER\0",
        b"CDVDFSV\0",
        b"FILEIO_SERVICE\0",
        b"FILEIO\0",
        b"LOADMODULEBYEE\0",
        b"LOADFILE\0",
        b"EESYNC\0",
    ];
    let mut core_service_labels = Vec::with_capacity(core_service_names.len());
    for nm in core_service_names {
        let lbl = b.asm.here();
        b.asm.emit_bytes_padded(nm);
        core_service_labels.push(lbl);
    }

    // Module-private metadata table for module IDs `1..=32` (32 x 32 B = 1024 B):
    //   +0:  `p_memsz` (u32, 0 if slot free)
    //   +4:  `status` (0=free, 1=loaded, 2=started, 3=stopped)
    //   +8:  `name[24]` (NUL-terminated ASCII name from `PT_IOPMOD` or path basename)
    let lbl_mod_meta = b.asm.here();
    for _ in 0..(32 * 8) {
        b.asm.emit(0);
    }

    // 00h _start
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

    // 04h ReBootStart($a0 = cmd, $a1 = flags):
    // Persists reboot command/mode into `0x0800..0x0884`, masks IOP interrupts,
    // clears `STATE_SIF_EE_RECV`, and jumps to KSEG1 ROM `IOPBOOT` with
    // `$a0 = 2`, `$a1 = 4` (IOPBTCON2 reboot), `$a2 = STATE_REBOOT_CMD`.
    b.asm.bind(lbl_reboot);
    let rb_copy_done = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, rb_copy_done);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, STATE_REBOOT_CMD);
    b.asm.beq(reg::A0, reg::T0, rb_copy_done);
    b.asm.nop();
    b.asm.mov(reg::T1, reg::A0);
    b.asm.addiu(reg::T2, reg::ZERO, 127);
    let rb_copy_loop = b.asm.here();
    let rb_copy_end = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, rb_copy_end);
    b.asm.nop();
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.sb(reg::T3, reg::T0, 0);
    b.asm.beq(reg::T3, reg::ZERO, rb_copy_done);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, rb_copy_loop);
    b.asm.nop();
    b.asm.bind(rb_copy_end);
    b.asm.sb(reg::ZERO, reg::T0, 0);
    b.asm.bind(rb_copy_done);
    b.asm.sw(reg::A1, reg::ZERO, STATE_REBOOT_MODE);

    // Mask IOP interrupts (`COP0.SR = 0`, `I_CTRL = 0`, `I_MASK = 0`) and reset `STATE_SIF_EE_RECV`.
    b.asm.mtc0(reg::ZERO, cop0::STATUS);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_CTRL);
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.li32(reg::T0, IOP_I_MASK);
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIF_EE_RECV);

    // Locate KSEG1 ROM `IOPBOOT` and transfer control (`boot_mode = 4`).
    b.la_reloc(reg::A0, str_iopboot);
    b.asm.bal(sub_find_rom0);
    b.asm.nop();
    let rb_fail = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, rb_fail);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 2);
    b.asm.addiu(reg::A1, reg::ZERO, 4);
    b.asm.addiu(reg::A2, reg::ZERO, STATE_REBOOT_CMD);
    b.asm.mov(reg::A3, reg::ZERO);
    b.asm.jr(reg::V0);
    b.asm.nop();
    b.asm.bind(rb_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h LoadModule($a0 = path): first checks `ROMDIR` using the normalized
    // uppercase basename (e.g. `cdrom0:\IRX\sio2man.irx;1` -> `SIO2MAN`); if
    // not built into `rom0:`, searches ISO 9660 via `CDVDMAN` `0Ah`/`06h`,
    // reads the IRX into a temporary `SYSMEM` buffer, loads via `0Ah
    // LoadModuleBuffer`, and frees the temporary buffer.
    b.asm.bind(lbl_load_mod);
    b.asm.addiu(reg::SP, reg::SP, -64);
    b.asm.sw(reg::S0, reg::SP, 36);
    b.asm.sw(reg::S1, reg::SP, 40);
    b.asm.sw(reg::S2, reg::SP, 44);
    b.asm.sw(reg::RA, reg::SP, 48);
    b.asm.mov(reg::S0, reg::A0); // save original path for cdrom0: fallback
    let lm_fail = b.asm.new_label();
    let lm_ret = b.asm.new_label();
    // 1. Find the start of the basename (byte after the last ':', '\\', or '/').
    b.asm.mov(reg::T0, reg::A0); // scan cursor
    b.asm.mov(reg::T3, reg::A0); // basename start
    let lm_scan_done = b.asm.new_label();
    let lm_scan = b.asm.here();
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, lm_scan_done);
    b.asm.nop();
    let lm_not_sep = b.asm.new_label();
    b.asm.addiu(reg::T2, reg::ZERO, b':' as i16);
    b.asm.beq(reg::T1, reg::T2, lm_not_sep);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'\\' as i16);
    b.asm.beq(reg::T1, reg::T2, lm_not_sep);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'/' as i16);
    let lm_step = b.asm.new_label();
    b.asm.bne(reg::T1, reg::T2, lm_step);
    b.asm.nop();
    b.asm.bind(lm_not_sep);
    b.asm.addiu(reg::T3, reg::T0, 1);
    b.asm.bind(lm_step);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, lm_scan);
    b.asm.nop();
    b.asm.bind(lm_scan_done);

    // 2. Copy basename into `STATE_SCRATCH_NAME`, uppercasing a..z and stopping
    // at '.', ';', '\0', or 15 bytes.
    b.asm.addiu(reg::T4, reg::ZERO, STATE_SCRATCH_NAME);
    b.asm.addiu(reg::T5, reg::ZERO, 15);
    let lm_copy_done = b.asm.new_label();
    let lm_copy = b.asm.here();
    b.asm.beq(reg::T5, reg::ZERO, lm_copy_done);
    b.asm.nop();
    b.asm.lbu(reg::T1, reg::T3, 0);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, lm_copy_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'.' as i16);
    b.asm.beq(reg::T1, reg::T2, lm_copy_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b';' as i16);
    b.asm.beq(reg::T1, reg::T2, lm_copy_done);
    b.asm.nop();
    // Uppercase 'a'..='z' (0x61..=0x7A)
    let lm_keep_case = b.asm.new_label();
    b.asm.sltiu(reg::T2, reg::T1, b'a' as i16);
    b.asm.bne(reg::T2, reg::ZERO, lm_keep_case);
    b.asm.nop();
    b.asm.sltiu(reg::T2, reg::T1, (b'z' + 1) as i16);
    b.asm.beq(reg::T2, reg::ZERO, lm_keep_case);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::T1, -32);
    b.asm.bind(lm_keep_case);
    b.asm.sb(reg::T1, reg::T4, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, lm_copy);
    b.asm.nop();
    b.asm.bind(lm_copy_done);
    b.asm.sb(reg::ZERO, reg::T4, 0);

    b.asm.addiu(reg::A0, reg::ZERO, STATE_SCRATCH_NAME);
    b.asm.bal(sub_find_romdir);
    b.asm.nop();
    let lm_try_cd = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, lm_try_cd);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::V0);
    b.jal_reloc(lbl_load_buf);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, lm_ret);
    b.asm.nop();

    // 3. Fallback: search on `cdrom0:` via `CDVDMAN::sceCdSearchFile(SP+0, orig_path)`.
    b.asm.bind(lm_try_cd);
    b.asm.mov(reg::A0, reg::SP); // sceCdlFILE at SP+0..+32
    b.asm.mov(reg::A1, reg::S0);
    b.jal_reloc(imp_cd_search);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, lm_fail);
    b.asm.nop();

    // Allocate sector-rounded temporary buffer (`((size + 2047) >> 11) * 2048`).
    b.asm.lw(reg::T0, reg::SP, 4); // size
    b.asm.nop();
    b.asm.blez(reg::T0, lm_fail);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 2047);
    b.asm.srl(reg::S1, reg::T0, 11); // sectors
    b.asm.sll(reg::A1, reg::S1, 11); // bytes
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_sysmem_alloc);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, lm_fail);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::V0); // temp buf

    // Read file sectors from disc into temp buf.
    b.asm.lw(reg::A0, reg::SP, 0); // lsn
    b.asm.mov(reg::A1, reg::S1); // sectors
    b.asm.mov(reg::A2, reg::S2); // buf
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(imp_cd_read);
    b.asm.nop();

    // Relocate + link via `lbl_load_buf`, then free temp buf (`S2`).
    b.asm.mov(reg::A0, reg::S2);
    b.jal_reloc(lbl_load_buf);
    b.asm.nop();
    b.asm.mov(reg::S1, reg::V0); // save module ID / error
    b.asm.mov(reg::A0, reg::S2);
    b.jal_reloc(imp_sysmem_free);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::S1);
    b.asm.beq(reg::ZERO, reg::ZERO, lm_ret);
    b.asm.nop();

    b.asm.bind(lm_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -203); // KE_NOFILE

    b.asm.bind(lm_ret);
    // If `lbl_load_buf` succeeded (`1 <= V0 <= 32`) and `meta[id - 1].name[0]`
    // is still empty (no `PT_IOPMOD` name), populate it from `STATE_SCRATCH_NAME`.
    let lm_skip_name = b.asm.new_label();
    b.asm.blez(reg::V0, lm_skip_name);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::V0, 33);
    b.asm.beq(reg::T0, reg::ZERO, lm_skip_name);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::V0, -1);
    b.asm.sll(reg::T1, reg::T1, 5); // * 32
    b.la_reloc(reg::T2, lbl_mod_meta);
    b.asm.addu(reg::T2, reg::T2, reg::T1);
    b.asm.lbu(reg::T3, reg::T2, 8);
    b.asm.nop();
    b.asm.bne(reg::T3, reg::ZERO, lm_skip_name);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, STATE_SCRATCH_NAME);
    b.asm.addiu(reg::T4, reg::T2, 8);
    b.asm.addiu(reg::T5, reg::ZERO, 23);
    let lm_ncp = b.asm.here();
    let lm_ncp_done = b.asm.new_label();
    b.asm.beq(reg::T5, reg::ZERO, lm_ncp_done);
    b.asm.nop();
    b.asm.lbu(reg::T6, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.sb(reg::T6, reg::T4, 0);
    b.asm.beq(reg::T6, reg::ZERO, lm_skip_name);
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, lm_ncp);
    b.asm.nop();
    b.asm.bind(lm_ncp_done);
    b.asm.sb(reg::ZERO, reg::T4, 0);
    b.asm.bind(lm_skip_name);
    b.asm.lw(reg::S0, reg::SP, 36);
    b.asm.lw(reg::S1, reg::SP, 40);
    b.asm.lw(reg::S2, reg::SP, 44);
    b.asm.lw(reg::RA, reg::SP, 48);
    b.asm.addiu(reg::SP, reg::SP, 64);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h LoadStartModule($a0 = name, $a1 = arglen, $a2 = args, $a3 = result_ptr)
    b.asm.bind(lbl_load_start);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.mov(reg::S0, reg::A0);
    b.asm.mov(reg::S1, reg::A1);
    b.asm.mov(reg::S2, reg::A2);
    b.asm.mov(reg::S3, reg::A3);
    b.jal_reloc(lbl_load_mod);
    b.asm.nop();
    let ls_done = b.asm.new_label();
    b.asm.blez(reg::V0, ls_done);
    b.asm.nop();
    // Call StartModule(id, name, arglen, args) and store result into `*result_ptr`.
    b.asm.mov(reg::A0, reg::V0);
    b.asm.mov(reg::A1, reg::S0);
    b.asm.mov(reg::A2, reg::S1);
    b.asm.mov(reg::A3, reg::S2);
    b.jal_reloc(lbl_start_mod);
    b.asm.nop();
    let ls_no_res = b.asm.new_label();
    b.asm.beq(reg::S3, reg::ZERO, ls_no_res);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::S3, 0);
    b.asm.bind(ls_no_res);
    b.asm.bind(ls_done);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h StartModule($a0 = id, $a1 = name, $a2 = arglen, $a3 = args):
    // builds standard PS2 IOP `(argc, char *argv[])` with `argv[0] = name` and
    // `argv[1..]` pointing to each NUL-delimited argument inside `args[0..arglen]`,
    // loads module `$gp` from `STATE_MODLOAD_GP_TABLE` when non-zero, runs entry,
    // restores `$gp`, and returns `$v0 = id`, `$v1 = ret`.
    b.asm.bind(lbl_start_mod);
    b.asm.addiu(reg::SP, reg::SP, -160);
    b.asm.sw(reg::S0, reg::SP, 144);
    b.asm.sw(reg::RA, reg::SP, 148);
    b.asm.sw(reg::GP, reg::SP, 152);
    let sm_bad = b.asm.new_label();
    b.asm.blez(reg::A0, sm_bad);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 33);
    b.asm.beq(reg::T0, reg::ZERO, sm_bad);
    b.asm.nop();
    b.asm.mov(reg::S0, reg::A0);
    b.asm.addiu(reg::T2, reg::A0, -1);
    b.asm.sll(reg::T0, reg::T2, 3);
    b.asm.addiu(reg::T0, reg::T0, STATE_MODLOAD_TABLE);
    b.asm.lw(reg::T1, reg::T0, 4); // entry_addr
    b.asm.sll(reg::T3, reg::T2, 2);
    b.asm.addiu(reg::T3, reg::T3, STATE_MODLOAD_GP_TABLE);
    b.asm.lw(reg::T4, reg::T3, 0); // mod_gp (0 if none)
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, sm_bad);
    b.asm.nop();

    // Build `char *argv[32]` at `SP+16..+143`: `argv[0] = name` when non-NULL,
    // or `&lbl_mod_meta[id - 1].name` when `name == NULL` and the module has a
    // non-empty `PT_IOPMOD` name (so `LOADFILE 06h` retail IRXs such as
    // `NETCNF`/`INETCTL`/`ENT_SMAP` receive option strings starting at
    // `argv[1]`, while synthetic ELFs without `PT_IOPMOD` keep legacy layout),
    // followed by each non-empty NUL-terminated string inside `args[0..arglen]`.
    b.asm.mov(reg::T5, reg::ZERO); // argc = 0
    b.asm.addiu(reg::T6, reg::SP, 16); // argv cursor
    let sm_no_name = b.asm.new_label();
    let sm_have_name = b.asm.new_label();
    b.asm.bne(reg::A1, reg::ZERO, sm_have_name);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::T2, 5); // (id - 1) * 32
    b.la_reloc(reg::T3, lbl_mod_meta);
    b.asm.addu(reg::T3, reg::T3, reg::T0);
    b.asm.lbu(reg::T0, reg::T3, 8); // name[0]
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, sm_no_name);
    b.asm.nop();
    b.asm.addiu(reg::A1, reg::T3, 8); // &lbl_mod_meta[id - 1].name[0]
    b.asm.bind(sm_have_name);
    b.asm.sw(reg::A1, reg::T6, 0);
    b.asm.addiu(reg::T5, reg::ZERO, 1); // argc = 1
    b.asm.addiu(reg::T6, reg::T6, 4);
    b.asm.bind(sm_no_name);

    let sm_args_done = b.asm.new_label();
    b.asm.blez(reg::A2, sm_args_done);
    b.asm.nop();
    b.asm.beq(reg::A3, reg::ZERO, sm_args_done);
    b.asm.nop();
    b.asm.mov(reg::T7, reg::A3); // cur = args
    b.asm.addu(reg::T8, reg::A3, reg::A2); // end = args + arglen
    let sm_arg_loop = b.asm.here();
    b.asm.sltu(reg::T9, reg::T7, reg::T8);
    b.asm.beq(reg::T9, reg::ZERO, sm_args_done);
    b.asm.nop();
    b.asm.sltiu(reg::T9, reg::T5, 31);
    b.asm.beq(reg::T9, reg::ZERO, sm_args_done);
    b.asm.nop();
    // Skip any NUL padding bytes before the next argument string.
    b.asm.lbu(reg::T9, reg::T7, 0);
    b.asm.nop();
    let sm_got_arg = b.asm.new_label();
    b.asm.bne(reg::T9, reg::ZERO, sm_got_arg);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::T7, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sm_arg_loop);
    b.asm.nop();
    b.asm.bind(sm_got_arg);
    b.asm.sw(reg::T7, reg::T6, 0);
    b.asm.addiu(reg::T5, reg::T5, 1);
    b.asm.addiu(reg::T6, reg::T6, 4);
    // Advance `cur` past this NUL-terminated string.
    let sm_skip = b.asm.here();
    b.asm.sltu(reg::T9, reg::T7, reg::T8);
    b.asm.beq(reg::T9, reg::ZERO, sm_args_done);
    b.asm.nop();
    b.asm.lbu(reg::T9, reg::T7, 0);
    b.asm.addiu(reg::T7, reg::T7, 1); // fills load-delay slot
    b.asm.bne(reg::T9, reg::ZERO, sm_skip);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, sm_arg_loop);
    b.asm.nop();

    b.asm.bind(sm_args_done);
    b.asm.sw(reg::ZERO, reg::T6, 0); // argv[argc] = NULL

    let sm_keep_gp = b.asm.new_label();
    b.asm.beq(reg::T4, reg::ZERO, sm_keep_gp);
    b.asm.nop();
    b.asm.mov(reg::GP, reg::T4);
    b.asm.bind(sm_keep_gp);
    b.asm.mov(reg::A0, reg::T5); // argc
    b.asm.addiu(reg::A1, reg::SP, 16); // argv
    b.asm.jalr(reg::RA, reg::T1);
    b.asm.nop();
    b.asm.mov(reg::V1, reg::V0);
    b.asm.mov(reg::V0, reg::S0);
    // Mark module slot status = 2 (started).
    b.asm.addiu(reg::T0, reg::S0, -1);
    b.asm.sll(reg::T0, reg::T0, 5);
    b.la_reloc(reg::T1, lbl_mod_meta);
    b.asm.addu(reg::T1, reg::T1, reg::T0);
    b.asm.addiu(reg::T2, reg::ZERO, 2);
    b.asm.sw(reg::T2, reg::T1, 4);
    b.asm.lw(reg::S0, reg::SP, 144);
    b.asm.lw(reg::RA, reg::SP, 148);
    b.asm.lw(reg::GP, reg::SP, 152);
    b.asm.addiu(reg::SP, reg::SP, 160);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(sm_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.lw(reg::S0, reg::SP, 144);
    b.asm.lw(reg::RA, reg::SP, 148);
    b.asm.lw(reg::GP, reg::SP, 152);
    b.asm.addiu(reg::SP, reg::SP, 160);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ah LoadModuleBuffer($a0 = buf) -> delegates to 09h with addr=0 (mode 0).
    b.asm.bind(lbl_load_buf);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.mov(reg::A2, reg::ZERO);
    // fallthrough into 09h LoadModuleBufferAddress($a0 = buf, $a1 = addr, $a2 = offs)
    b.asm.bind(lbl_load_buf_addr);
    let lb_fail = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::S5, reg::SP, 20);
    b.asm.sw(reg::RA, reg::SP, 24);
    b.asm.mov(reg::S0, reg::A0); // elf buffer
    b.asm.mov(reg::S4, reg::A1); // requested fixed addr (0 = first-fit)

    // Scan program headers for `PT_LOAD` (`p_memsz`) and optional `PT_IOPMOD` (`gp`).
    b.asm.mov(reg::A0, reg::S0);
    b.asm.bal(sub_scan_phdrs);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, lb_fail);
    b.asm.nop();
    b.asm.mov(reg::S5, reg::V0); // p_memsz
    b.asm.mov(reg::S3, reg::V1); // gp_off (0 if no PT_IOPMOD)

    // Allocate via SYSMEM (`mode = 2` if `addr != 0`, else `mode = 0`).
    let use_mode0 = b.asm.new_label();
    let do_alloc = b.asm.new_label();
    b.asm.beq(reg::S4, reg::ZERO, use_mode0);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 2);
    b.asm.mov(reg::A1, reg::S5);
    b.asm.mov(reg::A2, reg::S4);
    b.asm.beq(reg::ZERO, reg::ZERO, do_alloc);
    b.asm.nop();
    b.asm.bind(use_mode0);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.mov(reg::A1, reg::S5);
    b.asm.mov(reg::A2, reg::ZERO);
    b.asm.bind(do_alloc);
    b.jal_reloc(imp_sysmem_alloc);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, lb_fail);
    b.asm.nop();
    b.asm.mov(reg::S1, reg::V0); // load_base

    // Relocate ELF32 MIPS IRX into `load_base`.
    b.asm.mov(reg::A0, reg::S0);
    b.asm.mov(reg::A1, reg::S1);
    b.asm.bal(sub_relocate);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, lb_fail);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::V0); // entry_addr

    // Link imports against registered export tables and flush IOP I-cache.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::V1);
    b.asm.bal(sub_link_imports);
    b.asm.nop();
    b.jal_reloc(imp_flush_icache);
    b.asm.nop();

    // Assign module ID (`1..=32`) and record `{ base, entry }` + `mod_gp` + metadata.
    // Reuses a freed (`base == 0`) slot once `STATE_MODLOAD_NEXT_ID` reaches 33.
    b.asm.lw(reg::V0, reg::ZERO, STATE_MODLOAD_NEXT_ID);
    b.asm.nop();
    let lb_have_id = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::V0, 33);
    let lb_reuse_scan = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, lb_reuse_scan);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::V0, 1);
    b.asm.sw(reg::T1, reg::ZERO, STATE_MODLOAD_NEXT_ID);
    b.asm.beq(reg::ZERO, reg::ZERO, lb_have_id);
    b.asm.nop();
    b.asm.bind(lb_reuse_scan);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    let lb_rloop = b.asm.here();
    b.asm.sltiu(reg::T0, reg::V0, 33);
    b.asm.beq(reg::T0, reg::ZERO, lb_fail);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::V0, -1);
    b.asm.sll(reg::T1, reg::T1, 3);
    b.asm.addiu(reg::T1, reg::T1, STATE_MODLOAD_TABLE);
    b.asm.lw(reg::T2, reg::T1, 0);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, lb_have_id);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::V0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, lb_rloop);
    b.asm.nop();
    b.asm.bind(lb_have_id);
    b.asm.addiu(reg::T2, reg::V0, -1);
    b.asm.sll(reg::T0, reg::T2, 3);
    b.asm.addiu(reg::T0, reg::T0, STATE_MODLOAD_TABLE);
    b.asm.sw(reg::S1, reg::T0, 0);
    b.asm.sw(reg::S2, reg::T0, 4);

    // Record `load_base + iopmod.gp` (or 0 if no `PT_IOPMOD`) in `STATE_MODLOAD_GP_TABLE`.
    let lb_gp_zero = b.asm.new_label();
    b.asm.mov(reg::T3, reg::ZERO);
    b.asm.beq(reg::S3, reg::ZERO, lb_gp_zero);
    b.asm.nop();
    b.asm.addu(reg::T3, reg::S1, reg::S3);
    b.asm.bind(lb_gp_zero);
    b.asm.sll(reg::T4, reg::T2, 2);
    b.asm.addiu(reg::T4, reg::T4, STATE_MODLOAD_GP_TABLE);
    b.asm.sw(reg::T3, reg::T4, 0);

    // Populate `lbl_mod_meta[id - 1]`: `{ size = p_memsz, status = 1, name[24] }`.
    b.asm.sll(reg::T4, reg::T2, 5); // * 32
    b.la_reloc(reg::T5, lbl_mod_meta);
    b.asm.addu(reg::T5, reg::T5, reg::T4);
    b.asm.sw(reg::S5, reg::T5, 0); // size
    b.asm.addiu(reg::T6, reg::ZERO, 1);
    b.asm.sw(reg::T6, reg::T5, 4); // status = loaded
    b.asm.sb(reg::ZERO, reg::T5, 8); // name[0] = '\0'

    // If the ELF carries a `PT_IOPMOD` header, copy its name (`+0x1A`) into `meta.name`.
    b.asm.lw(reg::T0, reg::S0, 28); // e_phoff
    b.asm.lhu(reg::T1, reg::S0, 42); // e_phentsize
    b.asm.lhu(reg::T2, reg::S0, 44); // e_phnum
    b.asm.nop();
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    let lb_pm_loop = b.asm.here();
    let lb_pm_next = b.asm.new_label();
    let lb_pm_done = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, lb_pm_done);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T0, 0); // p_type
    b.asm.li32(reg::T4, PT_IOPMOD); // fills load-delay slot
    b.asm.bne(reg::T3, reg::T4, lb_pm_next);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T0, 4); // p_offset
    b.asm.nop();
    b.asm.addu(reg::T3, reg::S0, reg::T3);
    b.asm.addiu(reg::T3, reg::T3, 0x1A); // iopmod.name
    b.asm.addiu(reg::T4, reg::T5, 8); // meta.name
    b.asm.addiu(reg::T6, reg::ZERO, 23);
    let lb_pm_cp = b.asm.here();
    let lb_pm_term = b.asm.new_label();
    b.asm.beq(reg::T6, reg::ZERO, lb_pm_term);
    b.asm.nop();
    b.asm.lbu(reg::T7, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.sb(reg::T7, reg::T4, 0);
    b.asm.beq(reg::T7, reg::ZERO, lb_pm_done);
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.addiu(reg::T6, reg::T6, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, lb_pm_cp);
    b.asm.nop();
    b.asm.bind(lb_pm_term);
    b.asm.sb(reg::ZERO, reg::T4, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, lb_pm_done);
    b.asm.nop();
    b.asm.bind(lb_pm_next);
    b.asm.addu(reg::T0, reg::T0, reg::T1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, lb_pm_loop);
    b.asm.nop();
    b.asm.bind(lb_pm_done);

    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::S5, reg::SP, 20);
    b.asm.lw(reg::RA, reg::SP, 24);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lb_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::S5, reg::SP, 20);
    b.asm.lw(reg::RA, reg::SP, 24);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 14h StopModule($a0 = id, $a1 = arglen, $a2 = args, $a3 = result_ptr):
    // marks active module slot stopped, writes `1` (`MODULE_NO_RESIDENT_END`)
    // to `*result_ptr` when non-null, and returns `$v0 = id`, `$v1 = 1` (or
    // `-202` `KE_UNKNOWN_MODULE` if invalid/inactive). Also accepts synthetic
    // boot-resident IDs `33..=127` returned by `16h SearchModuleByName`
    // (observed in Jak 3 and Jak X stopping `"cdvd_ee_driver"`).
    b.asm.bind(lbl_stop_mod);
    let stp_bad = b.asm.new_label();
    let stp_ok = b.asm.new_label();
    let stp_resident = b.asm.new_label();
    b.asm.blez(reg::A0, stp_bad);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 33);
    b.asm.beq(reg::T0, reg::ZERO, stp_resident);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::A0, -1);
    b.asm.sll(reg::T0, reg::T2, 3);
    b.asm.addiu(reg::T0, reg::T0, STATE_MODLOAD_TABLE);
    b.asm.lw(reg::T1, reg::T0, 0); // base
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, stp_bad);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::T2, 5);
    b.la_reloc(reg::T4, lbl_mod_meta);
    b.asm.addu(reg::T4, reg::T4, reg::T3);
    b.asm.addiu(reg::T5, reg::ZERO, 3); // status = stopped
    b.asm.sw(reg::T5, reg::T4, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, stp_ok);
    b.asm.nop();
    b.asm.bind(stp_resident);
    b.asm.sltiu(reg::T0, reg::A0, 128);
    b.asm.beq(reg::T0, reg::ZERO, stp_bad);
    b.asm.nop();
    b.asm.bind(stp_ok);
    b.asm.addiu(reg::V1, reg::ZERO, 1); // MODULE_NO_RESIDENT_END
    let stp_no_res = b.asm.new_label();
    b.asm.beq(reg::A3, reg::ZERO, stp_no_res);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::A3, 0);
    b.asm.bind(stp_no_res);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(stp_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -202); // KE_UNKNOWN_MODULE
    b.asm.mov(reg::V1, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 15h UnloadModule($a0 = id): clears `STATE_MODLOAD_TABLE`,
    // `STATE_MODLOAD_GP_TABLE`, and `lbl_mod_meta` for active slot `id`
    // without freeing backing memory (which may still be referenced by linked
    // kernel export/RPC lists). Accepts synthetic resident IDs `33..=127`.
    // Returns `id` or `-202`.
    b.asm.bind(lbl_unload_mod);
    let ul_bad = b.asm.new_label();
    let ul_resident = b.asm.new_label();
    b.asm.blez(reg::A0, ul_bad);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 33);
    b.asm.beq(reg::T0, reg::ZERO, ul_resident);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::A0, -1);
    b.asm.sll(reg::T0, reg::T2, 3);
    b.asm.addiu(reg::T0, reg::T0, STATE_MODLOAD_TABLE);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, ul_bad);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.sw(reg::ZERO, reg::T0, 4);
    b.asm.sll(reg::T3, reg::T2, 2);
    b.asm.addiu(reg::T3, reg::T3, STATE_MODLOAD_GP_TABLE);
    b.asm.sw(reg::ZERO, reg::T3, 0);
    b.asm.sll(reg::T3, reg::T2, 5);
    b.la_reloc(reg::T4, lbl_mod_meta);
    b.asm.addu(reg::T4, reg::T4, reg::T3);
    b.asm.sw(reg::ZERO, reg::T4, 0);
    b.asm.sw(reg::ZERO, reg::T4, 4);
    b.asm.sb(reg::ZERO, reg::T4, 8);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(ul_resident);
    b.asm.sltiu(reg::T0, reg::A0, 128);
    b.asm.beq(reg::T0, reg::ZERO, ul_bad);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::A0);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(ul_bad);
    b.asm.addiu(reg::V0, reg::ZERO, -202);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 16h SearchModuleByName($a0 = name): searches active `MODLOAD` slots
    // (`lbl_mod_meta`) first, then `STATE_LC_EXPORT_HEAD` 8-byte export names
    // (case-insensitive). Returns positive module ID or `-202` (`KE_UNKNOWN_MODULE`).
    b.asm.bind(lbl_search_by_name);
    let sbn_miss = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, sbn_miss);
    b.asm.nop();
    b.asm.lbu(reg::T0, reg::A0, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, sbn_miss);
    b.asm.nop();

    // Pass 1: active `MODLOAD` slots `0..32` (`STATE_MODLOAD_TABLE` + `lbl_mod_meta`).
    b.asm.mov(reg::T0, reg::ZERO); // slot idx 0..31
    b.la_reloc(reg::T1, lbl_mod_meta);
    let sbn_m_loop = b.asm.here();
    let sbn_m_next = b.asm.new_label();
    let sbn_pass2 = b.asm.new_label();
    b.asm.sltiu(reg::T2, reg::T0, 32);
    b.asm.beq(reg::T2, reg::ZERO, sbn_pass2);
    b.asm.nop();
    b.asm.sll(reg::T2, reg::T0, 3);
    b.asm.addiu(reg::T2, reg::T2, STATE_MODLOAD_TABLE);
    b.asm.lw(reg::T3, reg::T2, 0); // base
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, sbn_m_next);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T1, 8); // meta.name
    b.asm.mov(reg::T5, reg::A0); // query name
    let sbn_m_cmp = b.asm.here();
    let sbn_m_hit = b.asm.new_label();
    b.asm.lbu(reg::T6, reg::T4, 0);
    b.asm.lbu(reg::T7, reg::T5, 0);
    b.asm.nop();
    // Case-fold ASCII 'a'..='z' -> 'A'..='Z' on both bytes.
    let sbn_m_c1 = b.asm.new_label();
    b.asm.sltiu(reg::T8, reg::T6, b'a' as i16);
    b.asm.bne(reg::T8, reg::ZERO, sbn_m_c1);
    b.asm.nop();
    b.asm.sltiu(reg::T8, reg::T6, (b'z' + 1) as i16);
    b.asm.beq(reg::T8, reg::ZERO, sbn_m_c1);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::T6, -32);
    b.asm.bind(sbn_m_c1);
    let sbn_m_c2 = b.asm.new_label();
    b.asm.sltiu(reg::T8, reg::T7, b'a' as i16);
    b.asm.bne(reg::T8, reg::ZERO, sbn_m_c2);
    b.asm.nop();
    b.asm.sltiu(reg::T8, reg::T7, (b'z' + 1) as i16);
    b.asm.beq(reg::T8, reg::ZERO, sbn_m_c2);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::T7, -32);
    b.asm.bind(sbn_m_c2);
    b.asm.bne(reg::T6, reg::T7, sbn_m_next);
    b.asm.nop();
    b.asm.beq(reg::T6, reg::ZERO, sbn_m_hit);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.addiu(reg::T5, reg::T5, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sbn_m_cmp);
    b.asm.nop();
    b.asm.bind(sbn_m_hit);
    b.asm.addiu(reg::V0, reg::T0, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(sbn_m_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, sbn_m_loop);
    b.asm.nop();

    // Pass 2: walk `STATE_LC_EXPORT_HEAD` 8-byte export names (case-insensitive).
    let sbn_pass3 = b.asm.new_label();
    b.asm.bind(sbn_pass2);
    b.asm.lw(reg::T1, reg::ZERO, STATE_LC_EXPORT_HEAD);
    b.asm.addiu(reg::T0, reg::ZERO, 33); // synthetic resident ID >= 33
    let sbn_e_loop = b.asm.here();
    let sbn_e_next = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, sbn_pass3);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T1, 0);
    b.asm.li32(reg::T3, EXPORT_MAGIC);
    b.asm.bne(reg::T2, reg::T3, sbn_e_next);
    b.asm.nop();
    // Skip offline `v0100` fallback stubs (`NETSTUB` `dev9`/`netcnf`/`inetctl`)
    // so `SearchModuleByName("dev9")` still reports `-202` until a real
    // higher-minor module loads and overrides them.
    b.asm.lhu(reg::T2, reg::T1, 8); // exp->version
    b.asm.addiu(reg::T3, reg::ZERO, 0x0100);
    b.asm.beq(reg::T2, reg::T3, sbn_e_next);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T1, 12); // exp->name[8]
    b.asm.mov(reg::T5, reg::A0); // query name
    b.asm.mov(reg::T9, reg::ZERO); // char idx 0..8
    let sbn_e_cmp = b.asm.here();
    let sbn_e_hit = b.asm.new_label();
    let sbn_e_len8 = b.asm.new_label();
    b.asm.addiu(reg::T2, reg::ZERO, 8);
    b.asm.beq(reg::T9, reg::T2, sbn_e_len8);
    b.asm.nop();
    b.asm.lbu(reg::T6, reg::T4, 0);
    b.asm.lbu(reg::T7, reg::T5, 0);
    b.asm.nop();
    let sbn_e_c1 = b.asm.new_label();
    b.asm.sltiu(reg::T8, reg::T6, b'a' as i16);
    b.asm.bne(reg::T8, reg::ZERO, sbn_e_c1);
    b.asm.nop();
    b.asm.sltiu(reg::T8, reg::T6, (b'z' + 1) as i16);
    b.asm.beq(reg::T8, reg::ZERO, sbn_e_c1);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::T6, -32);
    b.asm.bind(sbn_e_c1);
    let sbn_e_c2 = b.asm.new_label();
    b.asm.sltiu(reg::T8, reg::T7, b'a' as i16);
    b.asm.bne(reg::T8, reg::ZERO, sbn_e_c2);
    b.asm.nop();
    b.asm.sltiu(reg::T8, reg::T7, (b'z' + 1) as i16);
    b.asm.beq(reg::T8, reg::ZERO, sbn_e_c2);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::T7, -32);
    b.asm.bind(sbn_e_c2);
    b.asm.bne(reg::T6, reg::T7, sbn_e_next);
    b.asm.nop();
    b.asm.beq(reg::T6, reg::ZERO, sbn_e_hit);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.addiu(reg::T5, reg::T5, 1);
    b.asm.addiu(reg::T9, reg::T9, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sbn_e_cmp);
    b.asm.nop();
    b.asm.bind(sbn_e_len8);
    // Matched all 8 bytes of `exp->name`; query must also end at NUL.
    b.asm.lbu(reg::T7, reg::T5, 0);
    b.asm.nop();
    b.asm.bne(reg::T7, reg::ZERO, sbn_e_next);
    b.asm.nop();
    b.asm.bind(sbn_e_hit);
    // If `exp` (`T1`) belongs to a `MODLOAD` slot, return that slot's `1..=32` ID;
    // otherwise return the positive synthetic resident ID (`T0 >= 33`).
    b.asm.mov(reg::A0, reg::T1);
    // Inline address scan so `$t0` (synthetic ID) is preserved on miss.
    b.asm.mov(reg::T2, reg::ZERO); // slot 0..31
    b.la_reloc(reg::T3, lbl_mod_meta);
    let sbn_a_loop = b.asm.here();
    let sbn_a_next = b.asm.new_label();
    let sbn_a_synth = b.asm.new_label();
    b.asm.sltiu(reg::T4, reg::T2, 32);
    b.asm.beq(reg::T4, reg::ZERO, sbn_a_synth);
    b.asm.nop();
    b.asm.sll(reg::T4, reg::T2, 3);
    b.asm.addiu(reg::T4, reg::T4, STATE_MODLOAD_TABLE);
    b.asm.lw(reg::T5, reg::T4, 0); // base
    b.asm.lw(reg::T6, reg::T3, 0); // size
    b.asm.nop();
    b.asm.beq(reg::T5, reg::ZERO, sbn_a_next);
    b.asm.nop();
    b.asm.beq(reg::T6, reg::ZERO, sbn_a_next);
    b.asm.nop();
    b.asm.sltu(reg::T7, reg::A0, reg::T5);
    b.asm.bne(reg::T7, reg::ZERO, sbn_a_next);
    b.asm.nop();
    b.asm.addu(reg::T8, reg::T5, reg::T6);
    b.asm.sltu(reg::T7, reg::A0, reg::T8);
    b.asm.beq(reg::T7, reg::ZERO, sbn_a_next);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::T2, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(sbn_a_next);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.addiu(reg::T3, reg::T3, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, sbn_a_loop);
    b.asm.nop();
    b.asm.bind(sbn_a_synth);
    b.asm.mov(reg::V0, reg::T0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(sbn_e_next);
    b.asm.lw(reg::T1, reg::T1, 4); // exp->next
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sbn_e_loop);
    b.asm.nop();

    // Pass 3: recognize boot-resident core service names that lack a `LOADCORE`
    // export table (e.g. `"cdvd_ee_driver"` for `CDVDFSV`, `"FILEIO_service"`).
    b.asm.bind(sbn_pass3);
    for (idx, &nm_lbl) in core_service_labels.iter().enumerate() {
        let next_core = b.asm.new_label();
        b.la_reloc(reg::T4, nm_lbl);
        b.asm.mov(reg::T5, reg::A0);
        let cmp_core = b.asm.here();
        let hit_core = b.asm.new_label();
        b.asm.lbu(reg::T6, reg::T4, 0);
        b.asm.lbu(reg::T7, reg::T5, 0);
        b.asm.nop();
        let fold_done = b.asm.new_label();
        b.asm.sltiu(reg::T8, reg::T7, b'a' as i16);
        b.asm.bne(reg::T8, reg::ZERO, fold_done);
        b.asm.nop();
        b.asm.sltiu(reg::T8, reg::T7, (b'z' + 1) as i16);
        b.asm.beq(reg::T8, reg::ZERO, fold_done);
        b.asm.nop();
        b.asm.addiu(reg::T7, reg::T7, -32);
        b.asm.bind(fold_done);
        b.asm.bne(reg::T6, reg::T7, next_core);
        b.asm.nop();
        b.asm.beq(reg::T6, reg::ZERO, hit_core);
        b.asm.nop();
        b.asm.addiu(reg::T4, reg::T4, 1);
        b.asm.addiu(reg::T5, reg::T5, 1);
        b.asm.beq(reg::ZERO, reg::ZERO, cmp_core);
        b.asm.nop();
        b.asm.bind(hit_core);
        b.asm.addiu(reg::V0, reg::ZERO, 100 + idx as i16);
        b.asm.jr(reg::RA);
        b.asm.nop();
        b.asm.bind(next_core);
    }

    b.asm.bind(sbn_miss);
    b.asm.addiu(reg::V0, reg::ZERO, -202); // KE_UNKNOWN_MODULE
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 17h SearchModuleByAddress($a0 = addr): returns `1..=32` if `addr` lies
    // inside `[base, base + size)` of an active `MODLOAD` slot, else `-202`.
    b.asm.bind(lbl_search_by_addr);
    b.asm.mov(reg::T0, reg::ZERO);
    b.la_reloc(reg::T1, lbl_mod_meta);
    let sba_loop = b.asm.here();
    let sba_next = b.asm.new_label();
    let sba_miss = b.asm.new_label();
    b.asm.sltiu(reg::T2, reg::T0, 32);
    b.asm.beq(reg::T2, reg::ZERO, sba_miss);
    b.asm.nop();
    b.asm.sll(reg::T2, reg::T0, 3);
    b.asm.addiu(reg::T2, reg::T2, STATE_MODLOAD_TABLE);
    b.asm.lw(reg::T3, reg::T2, 0); // base
    b.asm.lw(reg::T4, reg::T1, 0); // size
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, sba_next);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, sba_next);
    b.asm.nop();
    b.asm.sltu(reg::T5, reg::A0, reg::T3);
    b.asm.bne(reg::T5, reg::ZERO, sba_next);
    b.asm.nop();
    b.asm.addu(reg::T6, reg::T3, reg::T4);
    b.asm.sltu(reg::T5, reg::A0, reg::T6);
    b.asm.beq(reg::T5, reg::ZERO, sba_next);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::T0, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(sba_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, sba_loop);
    b.asm.nop();
    b.asm.bind(sba_miss);
    b.asm.addiu(reg::V0, reg::ZERO, -202);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Ch AllocLoadMemory($a0 = type, $a1 = size, $a2 = addr) -> SYSMEM 04h.
    b.asm.bind(lbl_alloc_load_mem);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.jal_reloc(imp_sysmem_alloc);
    b.asm.nop();
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Dh FreeLoadMemory($a0 = ptr) -> SYSMEM 05h.
    b.asm.bind(lbl_free_load_mem);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.jal_reloc(imp_sysmem_free);
    b.asm.nop();
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ch SetSecrmanCallbacks / 0Dh SetCheckKelfPathCallback (`ps2tek`, "BIOS
    // IOP MODLOAD") and provisional 11h export (observed in retail IRX imports).
    b.asm.bind(lbl_ret_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(sub_find_romdir);
    emit_overlay_romdir_find_subroutine(&mut b.asm);
    b.asm.bind(sub_find_rom0);
    emit_romdir_find_subroutine(&mut b.asm);
    b.asm.bind(sub_scan_phdrs);
    emit_scan_irx_phdrs_subroutine(&mut b.asm);
    b.asm.bind(sub_relocate);
    emit_elf32_relocate_subroutine(&mut b.asm);
    b.asm.bind(sub_link_imports);
    emit_scan_and_link_imports_subroutine(&mut b.asm);

    b.finish_elf(lbl_start)
}

/// Builds the `SIFMAN` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP SIFMAN").
///
/// Manages real IOP DMA channels 9 (`SIF0`, IOP -> EE) and 10 (`SIF1`, EE ->
/// IOP) plus `MSCOM`/`SMCOM`/`MSFLG`/`SMFLG` mailboxes.
#[must_use]
pub fn build_sifman_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_exit = b.asm.new_label();
    let lbl_dma2_init = b.asm.new_label();
    let lbl_init = b.asm.new_label();
    let lbl_set_dchain = b.asm.new_label();
    let lbl_set_dma = b.asm.new_label();
    let lbl_dma_stat = b.asm.new_label();
    let lbl_get_msflg = b.asm.new_label();
    let lbl_set_msflg = b.asm.new_label();
    let lbl_get_smflg = b.asm.new_label();
    let lbl_set_smflg = b.asm.new_label();
    let lbl_get_mscom = b.asm.new_label();
    let lbl_get_smcom = b.asm.new_label();
    let lbl_set_smcom = b.asm.new_label();
    let lbl_check_init = b.asm.new_label();
    let lbl_set_cb = b.asm.new_label();
    let lbl_reset_cb = b.asm.new_label();
    let lbl_set_dma_intr = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x02, lbl_exit),
        (0x04, lbl_dma2_init),
        (0x05, lbl_init),
        (0x06, lbl_set_dchain),
        (0x07, lbl_set_dma),
        (0x08, lbl_dma_stat),
        (0x15, lbl_get_msflg),
        (0x16, lbl_set_msflg),
        (0x17, lbl_get_smflg),
        (0x18, lbl_set_smflg),
        (0x19, lbl_get_mscom),
        (0x1A, lbl_get_smcom),
        (0x1B, lbl_set_smcom),
        (0x1D, lbl_check_init),
        (0x1E, lbl_set_cb),
        (0x1F, lbl_reset_cb),
        (0x20, lbl_set_dma_intr),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_SIFMAN, 0x0101, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];

    // 00h _start: initialize SIF DMA and register export table.
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.jal_reloc(lbl_init);
    b.asm.nop();
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_exit);
    b.asm.bind(lbl_dma2_init);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h sceSifInit(): idempotent if already initialized; otherwise enable
    // SIF0/SIF1 DMA + IQE, publish SMCOM, arm SIF1, and set SMFLG 10000h.
    b.asm.bind(lbl_init);
    let init_done = b.asm.new_label();
    b.asm.lw(reg::T0, reg::ZERO, STATE_SIF_INIT_DONE);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, init_done);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_DMA_DMACEN);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T0, IOP_DMA_DMACINTEN);
    b.asm.sw(reg::T1, reg::T0, 0);

    // Enable SIF0 (ch 9, bit 11) and SIF1 (ch 10, bit 15) in DPCR2.
    b.asm.li32(reg::T0, IOP_DMA_DPCR2);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, (1 << 11) | (1 << 15));
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);

    // Enable master DMA IRQ in DICR, SIF1 IQE (bit 10) + SIF1 mask (bit 19)
    // in DICR2 (`0x0008_0400`), and `I_MASK` bit 3 (`IopIrq::Dma`) so SIF1
    // packets are serviced from DMA IRQ context even when a higher-priority
    // IOP thread busy-loops without yielding to `LOADCORE`'s idle thread.
    // Leave SIF0 mask (bit 18) clear so unacknowledged SIF0 completions never
    // pin `DICR.31 = 1` and mask SPU2 ch 4/7 DMA IRQs.
    b.asm.li32(reg::T0, IOP_DMA_DICR);
    b.asm.li32(reg::T1, 1 << 23);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.li32(reg::T1, (1 << 10) | (1 << 19));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T0, IOP_I_MASK);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.ori(reg::T1, reg::T1, 1 << 3);
    b.asm.sw(reg::T1, reg::T0, 0);

    // Publish IOP SIF1 receive buffer address (`0x0000_3000`) in `SMCOM`.
    b.asm.li32(reg::T0, IOP_SIF1_RECV_ADDR);
    b.asm.sw(reg::T0, reg::ZERO, STATE_SIF_IOP_RECV);
    b.asm.li32(reg::T1, IOP_SIF_SMCOM);
    b.asm.sw(reg::T0, reg::T1, 0);

    // Arm IOP DMA ch 10 (SIF1) in destination chain mode (mode 3, CHCR.8=1, START=1).
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);

    // Initialize SIF0 transfer ID counter and signal SMFLG |= 10000h.
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::ZERO, STATE_SIF_DMA_ID);
    b.asm.sw(reg::T0, reg::ZERO, STATE_SIF_INIT_DONE);
    b.asm.li32(reg::T0, IOP_SIF_SMFLG);
    b.asm.li32(reg::T1, 0x0001_0000);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.bind(init_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h sceSifSetDChain(): re-arms IOP DMA ch 10 (SIF1).
    b.asm.bind(lbl_set_dchain);
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h sceSifSetDma($a0 = SifDmaTransfer*, $a1 = len):
    // Transfers `len` packets from IOP RAM to EE RAM over real IOP DMA ch 9 (SIF0).
    // Descriptors with `attr & (SIF_DMA_INT_O | SIF_DMA_ERT)` emit an EE
    // dest-chain `end | irq` tag (ID=7, bit 31=1); descriptors with `attr == 0`
    // (such as `CDVDFSV` `sceCdRead` sector DMAs) emit `cnt` (ID=0) so EE ch 5
    // stays continuously armed until the final SIFCMD/REND packet arrives.
    b.asm.bind(lbl_set_dma);
    let sd_zero = b.asm.new_label();
    b.asm.blez(reg::A1, sd_zero);
    b.asm.nop();
    // Mask IOP interrupts (COP0 Status IEc bit 0) while driving IOP DMA ch 9
    // and STATE_SIF0_TAG_BUF so PADMAN's VBlank handler cannot interleave SIF0 DMAs.
    b.asm.mfc0(reg::T9, 12);
    b.asm.addiu(reg::T2, reg::ZERO, !1i16);
    b.asm.and(reg::T2, reg::T9, reg::T2);
    b.asm.mtc0(reg::T2, 12);
    b.asm.nop();
    b.asm.mov(reg::T0, reg::A0); // descriptor ptr
    b.asm.mov(reg::T1, reg::A1); // remaining count
    b.asm.li32(reg::T8, IOP_DMA_SIF0);

    let sd_loop = b.asm.here();
    // Wait for ch 9 (`D9_CHCR` bit 24) to be idle.
    let wait_ch9_a = b.asm.here();
    b.asm.lw(reg::T2, reg::T8, 8);
    b.asm.lui(reg::T3, 0x0100);
    b.asm.and(reg::T2, reg::T2, reg::T3);
    b.asm.bne(reg::T2, reg::ZERO, wait_ch9_a);
    b.asm.nop();

    b.asm.lw(reg::T2, reg::T0, 0); // src (IOP RAM)
    b.asm.lw(reg::T3, reg::T0, 4); // dest (EE RAM)
    b.asm.lw(reg::T4, reg::T0, 8); // size
    b.asm.lw(reg::T7, reg::T0, 12); // attr
    b.asm.nop();
    b.asm.li32(reg::T5, 0x001F_FFFF);
    b.asm.and(reg::T2, reg::T2, reg::T5);
    b.asm.li32(reg::T5, 0x01FF_FFF0);
    b.asm.and(reg::T3, reg::T3, reg::T5);
    b.asm.addiu(reg::T4, reg::T4, 15);
    b.asm.srl(reg::T4, reg::T4, 4); // qwc
    b.asm.sll(reg::T5, reg::T4, 2); // words = qwc * 4

    // Build EE destination DMAtag quadword at `STATE_SIF0_TAG_BUF + 16`.
    // Only set `ID = 7 (end) | IRQ = 1` when `attr & (SIF_DMA_INT_O | SIF_DMA_ERT)` is set.
    b.asm.andi(reg::T6, reg::T7, (SIF_DMA_INT_O | SIF_DMA_ERT) as u16);
    let not_end = b.asm.new_label();
    b.asm.beq(reg::T6, reg::ZERO, not_end);
    b.asm.nop();
    b.asm.lui(reg::T6, 0xF000); // ID=7 (end) | IRQ=1
    b.asm.or(reg::T4, reg::T4, reg::T6);
    b.asm.bind(not_end);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIF0_TAG_BUF + 16);
    b.asm.sw(reg::T3, reg::ZERO, STATE_SIF0_TAG_BUF + 20);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIF0_TAG_BUF + 24);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIF0_TAG_BUF + 28);

    // Build 2-tag IOP ch 9 source chain at `STATE_SIF0_TAG_BUF` (`CHCR_TAG_HEADER = 0`):
    // Tag 0: 4 words of EE DMAtag quadword; Tag 1: payload words with END=1.
    b.asm.addiu(reg::T6, reg::ZERO, STATE_SIF0_TAG_BUF + 16);
    b.asm.sw(reg::T6, reg::ZERO, STATE_SIF0_TAG_BUF);
    b.asm.addiu(reg::T6, reg::ZERO, 4);
    b.asm.sw(reg::T6, reg::ZERO, STATE_SIF0_TAG_BUF + 4);
    b.asm.lui(reg::T6, 0x8000);
    b.asm.or(reg::T2, reg::T2, reg::T6); // END=1 on Tag 1
    b.asm.sw(reg::T2, reg::ZERO, STATE_SIF0_TAG_BUF + 8);
    b.asm.sw(reg::T5, reg::ZERO, STATE_SIF0_TAG_BUF + 12);

    // Start IOP DMA ch 9 (`TADR = STATE_SIF0_TAG_BUF`, `CHCR = 0x0100_0601`).
    // Return asynchronously once the final descriptor is kicked: `wait_ch9_a`
    // at the top of the loop serializes subsequent descriptors and calls before
    // `STATE_SIF0_TAG_BUF` is reused, matching `sceSifSetDma` / `sceSifDmaStat`
    // and preventing deadlock when `DNAS` `EESYNC` queues its EE clear DMA
    // before setting `SMFLG 0x40000`.
    b.asm.addiu(reg::T6, reg::ZERO, STATE_SIF0_TAG_BUF);
    b.asm.sw(reg::T6, reg::T8, 12); // D9_TADR
    b.asm.li32(reg::T6, 0x0100_0601); // FROM_RAM | mode 3 | START
    b.asm.sw(reg::T6, reg::T8, 8); // D9_CHCR

    b.asm.addiu(reg::T0, reg::T0, 16);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.bne(reg::T1, reg::ZERO, sd_loop);
    b.asm.nop();

    b.asm.lw(reg::V0, reg::ZERO, STATE_SIF_DMA_ID);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::V0, 1);
    b.asm.sw(reg::T0, reg::ZERO, STATE_SIF_DMA_ID);
    b.asm.mtc0(reg::T9, 12);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(sd_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h sceSifDmaStat(trid)
    b.asm.bind(lbl_dma_stat);
    b.asm.li32(reg::T0, IOP_DMA_SIF0);
    b.asm.lw(reg::T1, reg::T0, 8);
    b.asm.lui(reg::T2, 0x0100);
    b.asm.and(reg::T1, reg::T1, reg::T2);
    let stat_busy = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, stat_busy);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(stat_busy);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Mailbox helpers (`15h`..`1Bh`).
    for (lbl, addr, is_write) in [
        (lbl_get_msflg, IOP_SIF_MSFLG, false),
        (lbl_set_msflg, IOP_SIF_MSFLG, true),
        (lbl_get_smflg, IOP_SIF_SMFLG, false),
        (lbl_set_smflg, IOP_SIF_SMFLG, true),
        (lbl_get_mscom, IOP_SIF_MSCOM, false),
        (lbl_get_smcom, IOP_SIF_SMCOM, false),
        (lbl_set_smcom, IOP_SIF_SMCOM, true),
    ] {
        b.asm.bind(lbl);
        b.asm.li32(reg::T0, addr);
        if is_write {
            b.asm.sw(reg::A0, reg::T0, 0);
            b.asm.mov(reg::V0, reg::A0);
        } else {
            b.asm.lw(reg::V0, reg::T0, 0);
            b.asm.nop();
        }
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 1Dh sceSifCheckInit()
    b.asm.bind(lbl_check_init);
    b.asm.lw(reg::V0, reg::ZERO, STATE_SIF_INIT_DONE);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Eh sceSifSetDmaIntrHandler(fn, arg)
    b.asm.bind(lbl_set_cb);
    b.asm.sw(reg::A0, reg::ZERO, STATE_SIF_DMA_CB_FN);
    b.asm.sw(reg::A1, reg::ZERO, STATE_SIF_DMA_CB_ARG);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Fh sceSifResetDmaIntrHandler()
    b.asm.bind(lbl_reset_cb);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIF_DMA_CB_FN);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIF_DMA_CB_ARG);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 20h sceSifSetDmaIntr($a0 = trans, $a1 = len, $a2 = func, $a3 = data):
    // executes 07h `sceSifSetDma` synchronously and invokes `func(data)` if non-null.
    // Reserves `0($sp)..15($sp)` as the MIPS O32 callee argument home area.
    b.asm.bind(lbl_set_dma_intr);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::RA, reg::SP, 28);
    b.asm.mov(reg::S0, reg::A2); // func
    b.asm.mov(reg::S1, reg::A3); // data
    b.jal_reloc(lbl_set_dma);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::V0); // transfer ID
    let sdi_no_cb = b.asm.new_label();
    b.asm.beq(reg::S0, reg::ZERO, sdi_no_cb);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.lw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.jalr(reg::RA, reg::S0);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, -1);
    b.asm.sw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.bind(sdi_no_cb);
    b.asm.mov(reg::V0, reg::S2);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::RA, reg::SP, 28);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `SIFCMD` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP SIFCMD").
///
/// Implements software registers (`06h`/`07h`), user command handlers
/// (`0Ah`/`0Bh`), `sceSifSendCmd` (`0Ch`/`0Dh`), RPC server registration
/// (`11h`/`13h`/`18h`), `sceSifGetOtherData` (`17h`), and full SIF1 incoming
/// packet dispatch for `80000000h..80000003h`, `80000009h` (`BIND`),
/// `8000000Ah` (`CALL`), and `8000000Ch` (`OTHER_DATA`) returning `80000008h`
/// (`REND`) over real SIF0 DMA.
#[must_use]
pub fn build_sifcmd_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_exit_rpc = b.asm.new_label();
    let lbl_init_cmd = b.asm.new_label();
    let lbl_exit_cmd = b.asm.new_label();
    let lbl_get_sreg = b.asm.new_label();
    let lbl_set_sreg = b.asm.new_label();
    let lbl_set_cmd_buf = b.asm.new_label();
    let lbl_set_sys_cmd_buf = b.asm.new_label();
    let lbl_add_handler = b.asm.new_label();
    let lbl_rem_handler = b.asm.new_label();
    let lbl_usr_cmd_buf = b.asm.new_label();
    let lbl_sys_cmd_buf = b.asm.new_label();
    let lbl_send_cmd = b.asm.new_label();
    let lbl_init_rpc = b.asm.new_label();
    let lbl_bind_rpc = b.asm.new_label();
    let lbl_call_rpc = b.asm.new_label();
    let lbl_reg_rpc = b.asm.new_label();
    let lbl_check_stat_rpc = b.asm.new_label();
    let lbl_set_queue = b.asm.new_label();
    let lbl_get_next_req = b.asm.new_label();
    let lbl_exec_req = b.asm.new_label();
    let lbl_rpc_loop = b.asm.new_label();
    let lbl_get_other_data = b.asm.new_label();
    let lbl_rem_rpc = b.asm.new_label();
    let lbl_rem_queue = b.asm.new_label();
    let lbl_set_sif1_cb = b.asm.new_label();
    let lbl_clr_sif1_cb = b.asm.new_label();
    let lbl_export_1c = b.asm.new_label();
    let lbl_send_cmd_intr = b.asm.new_label();
    let lbl_dispatch_sif1 = b.asm.new_label();
    let sub_ee_recv = b.asm.new_label();
    let sub_sif1_pre_drain = b.asm.new_label();
    let sub_sif1_wait_client = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x02, lbl_exit_rpc),
        (0x04, lbl_init_cmd),
        (0x05, lbl_exit_cmd),
        (0x06, lbl_get_sreg),
        (0x07, lbl_set_sreg),
        (0x08, lbl_set_cmd_buf),
        (0x09, lbl_set_sys_cmd_buf),
        (0x0A, lbl_add_handler),
        (0x0B, lbl_rem_handler),
        (0x0C, lbl_send_cmd),
        (0x0D, lbl_send_cmd),
        (0x0E, lbl_init_rpc),
        (0x0F, lbl_bind_rpc),
        (0x10, lbl_call_rpc),
        (0x11, lbl_reg_rpc),
        (0x12, lbl_check_stat_rpc),
        (0x13, lbl_set_queue),
        (0x14, lbl_get_next_req),
        (0x15, lbl_exec_req),
        (0x16, lbl_rpc_loop),
        (0x17, lbl_get_other_data),
        (0x18, lbl_rem_rpc),
        (0x19, lbl_rem_queue),
        (0x1A, lbl_set_sif1_cb),
        (0x1B, lbl_clr_sif1_cb),
        (0x1C, lbl_export_1c),
        (0x1D, lbl_send_cmd_intr),
        (0x1E, lbl_send_cmd_intr),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_SIFCMD, 0x0101, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];
    let sm_stubs = b.emit_import_table(EXPORT_NAME_SIFMAN, 0x0101, &[0x07, 0x18, 0x1E]);
    let imp_sif_set_dma = sm_stubs[0];
    let imp_sif_set_smflg = sm_stubs[1];
    let imp_sif_set_cb = sm_stubs[2];
    let th_stubs = b.emit_import_table(EXPORT_NAME_THBASE, 0x0101, &[0x18, 0x1A]);
    let imp_sleep_thread = th_stubs[0];
    let imp_iwakeup_thread = th_stubs[1];
    let sema_stubs = b.emit_import_table(EXPORT_NAME_THSEMAP, 0x0101, &[0x04, 0x05, 0x07, 0x08]);
    let imp_create_sema = sema_stubs[0];
    let imp_delete_sema = sema_stubs[1];
    let imp_isignal_sema = sema_stubs[2];
    let imp_wait_sema = sema_stubs[3];
    let ml_stubs = b.emit_import_table(EXPORT_NAME_MODLOAD, 0x0101, &[0x04]);
    let imp_reboot_start = ml_stubs[0];

    // 00h _start: register SIF1 callback, signal SMFLG |= 20000h, register exports.
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.la_reloc(reg::A0, lbl_dispatch_sif1);
    b.asm.mov(reg::A1, reg::ZERO);
    b.jal_reloc(imp_sif_set_cb);
    b.asm.nop();
    b.asm.li32(reg::A0, 0x0002_0000);
    b.jal_reloc(imp_sif_set_smflg);
    b.asm.nop();
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_exit_rpc);
    b.asm.bind(lbl_init_cmd);
    b.asm.bind(lbl_exit_cmd);
    b.asm.bind(lbl_init_rpc);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 12h sceSifCheckStatRpc($a0 = SifRpcClientData* cd) -> 1 if busy, 0 if idle.
    b.asm.bind(lbl_check_stat_rpc);
    let csr_idle = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, csr_idle);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A0, 0); // cd->hdr.pkt_addr
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, csr_idle);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(csr_idle);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Fh sceSifBindRpc($a0 = SifRpcClientData* cd, $a1 = sid, $a2 = mode) -> 0.
    // Sends a 48-byte `SIF_CMD_RPC_BIND` (`0x8000_0009`) to EE over SIF0 and,
    // unless `SIF_RPC_M_NOWAIT` (bit 0) is set, waits for EE's `REND` reply
    // populating `cd->server` (+0x24), `cd->buff` (+0x14), and `cd->cbuff` (+0x18).
    // Stack frame (112 B): `SP+0..15` O32 arg home, `SP+16..43` saved `$s0..$s5, $ra`,
    // `SP+48..95` local 48-byte `SifRpcBindPkt`, `SP+96..111` local `SifDmaTransfer`.
    b.asm.bind(lbl_bind_rpc);
    let bind_rpc_null = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, bind_rpc_null);
    b.asm.nop();
    b.asm.addiu(reg::SP, reg::SP, -112);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::S4, reg::SP, 32);
    b.asm.sw(reg::S5, reg::SP, 36);
    b.asm.sw(reg::RA, reg::SP, 40);
    b.asm.mov(reg::S1, reg::A0); // cd
    b.asm.mov(reg::S2, reg::A1); // sid
    b.asm.mov(reg::S3, reg::A2); // mode

    // Initialize `SifRpcClientData` fields (40 B) and mark busy (`hdr.pkt_addr = cd`).
    b.asm.sw(reg::S1, reg::S1, 0x00); // hdr.pkt_addr = cd (non-zero)
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S1, 0x04); // hdr.rpc_id = 1
    b.asm.sw(reg::ZERO, reg::S1, 0x08); // hdr.sema_id = 0
    b.asm.sw(reg::S3, reg::S1, 0x0C); // hdr.mode = mode
    b.asm.sw(reg::ZERO, reg::S1, 0x10); // command = 0
    b.asm.sw(reg::ZERO, reg::S1, 0x14); // buff = NULL
    b.asm.sw(reg::ZERO, reg::S1, 0x18); // cbuff = NULL
    b.asm.sw(reg::ZERO, reg::S1, 0x1C); // end_function = NULL
    b.asm.sw(reg::ZERO, reg::S1, 0x20); // end_param = NULL
    b.asm.sw(reg::ZERO, reg::S1, 0x24); // server = NULL

    // For blocking calls on a worker thread outside interrupt context with
    // interrupts enabled (`IEc == 1`), create a semaphore stored in
    // `cd->hdr.sema_id` (`+0x08`) so waiting yields to lower-priority IOP
    // threads while EE services the request.
    b.asm.mov(reg::S4, reg::ZERO);
    let bind_no_sema = b.asm.new_label();
    b.asm.andi(reg::T0, reg::S3, 1);
    b.asm.bne(reg::T0, reg::ZERO, bind_no_sema);
    b.asm.nop();
    b.asm.mfc0(reg::T0, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T0, 1);
    b.asm.beq(reg::T0, reg::ZERO, bind_no_sema);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.lw(reg::T1, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.sltiu(reg::T2, reg::T0, 2);
    b.asm.bne(reg::T2, reg::ZERO, bind_no_sema);
    b.asm.nop();
    b.asm.bne(reg::T1, reg::ZERO, bind_no_sema);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::SP, 48); // attr = SA_THFIFO
    b.asm.sw(reg::ZERO, reg::SP, 52); // option = 0
    b.asm.sw(reg::ZERO, reg::SP, 56); // initial = 0
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::SP, 60); // max = 1
    b.asm.addiu(reg::A0, reg::SP, 48);
    b.jal_reloc(imp_create_sema);
    b.asm.nop();
    b.asm.blez(reg::V0, bind_no_sema);
    b.asm.nop();
    b.asm.mov(reg::S4, reg::V0);
    b.asm.sw(reg::S4, reg::S1, 0x08); // cd->hdr.sema_id
    b.asm.bind(bind_no_sema);

    // Mask `IEc` while draining stale SIF1 packets, transmitting BIND, and waiting.
    b.asm.mfc0(reg::S5, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S5, 0xFFFE);
    b.asm.mtc0(reg::T0, cop0::STATUS);
    b.asm.nop();

    b.asm.lw(reg::S0, reg::ZERO, STATE_SIF_IOP_RECV);
    b.asm.nop();
    b.jal_reloc(sub_sif1_pre_drain);
    b.asm.nop();

    // Build 48-byte `SifRpcBindPkt` at `SP+48`.
    b.asm.addiu(reg::T3, reg::SP, 48);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::T3, 0); // psize = 48, dsize = 0
    b.asm.sw(reg::ZERO, reg::T3, 4); // dest = 0
    b.asm.li32(reg::T4, SIF_CMD_RPC_BIND);
    b.asm.sw(reg::T4, reg::T3, 8); // cid = 0x8000_0009
    b.asm.sw(reg::ZERO, reg::T3, 12); // opt = 0
    b.asm.sw(reg::ZERO, reg::T3, 16); // rec_id = 0
    b.asm.sw(reg::S1, reg::T3, 20); // pkt_addr = cd
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    b.asm.sw(reg::T4, reg::T3, 24); // rpc_id = 1
    b.asm.sw(reg::S1, reg::T3, 28); // client = cd
    b.asm.sw(reg::S2, reg::T3, 32); // sid
    b.asm.sw(reg::ZERO, reg::T3, 36);
    b.asm.sw(reg::ZERO, reg::T3, 40);
    b.asm.sw(reg::ZERO, reg::T3, 44);

    // Send 48-byte BIND packet to EE over SIF0.
    b.asm.bal(sub_ee_recv);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::SP, 96);
    b.asm.sw(reg::T3, reg::A0, 0);
    b.asm.sw(reg::T9, reg::A0, 4);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::A0, 8);
    b.asm.addiu(reg::T4, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T4, reg::A0, 12);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);

    // Unless `SIF_RPC_M_NOWAIT` (bit 0) is set, wait for EE's REND to clear `cd->hdr.pkt_addr`.
    b.asm.andi(reg::T0, reg::S3, 1);
    let bind_rpc_restore = b.asm.new_label();
    let bind_rpc_poll = b.asm.new_label();
    let bind_rpc_ret = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, bind_rpc_restore);
    b.asm.nop();
    b.asm.beq(reg::S4, reg::ZERO, bind_rpc_poll);
    b.asm.nop();
    b.asm.mtc0(reg::S5, cop0::STATUS);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S4);
    b.jal_reloc(imp_wait_sema);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S4);
    b.jal_reloc(imp_delete_sema);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S1, 0x08);
    b.asm.beq(reg::ZERO, reg::ZERO, bind_rpc_ret);
    b.asm.nop();
    b.asm.bind(bind_rpc_poll);
    b.jal_reloc(sub_sif1_wait_client);
    b.asm.nop();

    b.asm.bind(bind_rpc_restore);
    b.asm.mtc0(reg::S5, cop0::STATUS);
    b.asm.bind(bind_rpc_ret);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::S4, reg::SP, 32);
    b.asm.lw(reg::S5, reg::SP, 36);
    b.asm.lw(reg::RA, reg::SP, 40);
    b.asm.addiu(reg::SP, reg::SP, 112);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(bind_rpc_null);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 10h sceSifCallRpc($a0 = cd, $a1 = fno, $a2 = mode, $a3 = send,
    //                   sp+16 = ssize, sp+20 = receive, sp+24 = rsize,
    //                   sp+28 = end_function, sp+32 = end_param) -> 0 (or -1 if unbound).
    // Stack frame (144 B): `SP+0..15` O32 arg home, `SP+16..47` saved `$s0..$s6, $ra`,
    // `SP+48..111` local 64-byte `SifRpcCallPkt`, `SP+112..143` 2-descriptor `SifDmaTransfer`.
    b.asm.bind(lbl_call_rpc);
    let call_rpc_err = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, call_rpc_err);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A0, 0x24); // cd->server
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, call_rpc_err);
    b.asm.nop();

    b.asm.addiu(reg::SP, reg::SP, -144);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::S4, reg::SP, 32);
    b.asm.sw(reg::S5, reg::SP, 36);
    b.asm.sw(reg::S6, reg::SP, 40);
    b.asm.sw(reg::RA, reg::SP, 44);
    b.asm.mov(reg::S1, reg::A0); // cd
    b.asm.mov(reg::S2, reg::A1); // rpc_number (fno)
    b.asm.mov(reg::S3, reg::A2); // mode
    b.asm.mov(reg::S4, reg::A3); // send (IOP RAM ptr)
    b.asm.lw(reg::S6, reg::SP, 160); // ssize (caller sp+16)

    // Populate `cd` fields (`pkt_addr = cd`, `mode`, `command`, `end_function`, `end_param`).
    b.asm.sw(reg::S1, reg::S1, 0x00); // hdr.pkt_addr = cd (busy)
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S1, 0x04); // hdr.rpc_id = 1
    b.asm.sw(reg::S3, reg::S1, 0x0C); // hdr.mode = mode
    b.asm.sw(reg::S2, reg::S1, 0x10); // command = fno
    b.asm.lw(reg::T0, reg::SP, 172); // end_function (caller sp+28)
    b.asm.lw(reg::T1, reg::SP, 176); // end_param (caller sp+32)
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S1, 0x1C);
    b.asm.sw(reg::T1, reg::S1, 0x20);
    b.asm.sw(reg::ZERO, reg::S1, 0x08); // hdr.sema_id = 0

    // For blocking calls on a worker thread outside interrupt context with
    // interrupts enabled (`IEc == 1`), allocate a semaphore stored in
    // `cd->hdr.sema_id` (`+0x08`) so `WaitSema` yields to lower-priority IOP
    // threads while EE handles the call.
    let call_no_sema = b.asm.new_label();
    b.asm.andi(reg::T0, reg::S3, 1);
    b.asm.bne(reg::T0, reg::ZERO, call_no_sema);
    b.asm.nop();
    b.asm.mfc0(reg::T0, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T0, 1);
    b.asm.beq(reg::T0, reg::ZERO, call_no_sema);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.lw(reg::T1, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.sltiu(reg::T2, reg::T0, 2);
    b.asm.bne(reg::T2, reg::ZERO, call_no_sema);
    b.asm.nop();
    b.asm.bne(reg::T1, reg::ZERO, call_no_sema);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::SP, 48); // attr = SA_THFIFO
    b.asm.sw(reg::ZERO, reg::SP, 52); // option = 0
    b.asm.sw(reg::ZERO, reg::SP, 56); // initial = 0
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::SP, 60); // max = 1
    b.asm.addiu(reg::A0, reg::SP, 48);
    b.jal_reloc(imp_create_sema);
    b.asm.nop();
    b.asm.blez(reg::V0, call_no_sema);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S1, 0x08); // cd->hdr.sema_id
    b.asm.bind(call_no_sema);

    // Mask `IEc`, pre-drain any pending SIF1 packet, and ensure ch 10 is armed.
    b.asm.mfc0(reg::S5, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S5, 0xFFFE);
    b.asm.mtc0(reg::T0, cop0::STATUS);
    b.asm.nop();

    b.asm.lw(reg::S0, reg::ZERO, STATE_SIF_IOP_RECV);
    b.asm.nop();
    b.jal_reloc(sub_sif1_pre_drain);
    b.asm.nop();

    // Build 64-byte `SifRpcCallPkt` at `SP+48`.
    b.asm.addiu(reg::T3, reg::SP, 48);
    b.asm.addiu(reg::T4, reg::ZERO, 64);
    b.asm.sw(reg::T4, reg::T3, 0); // psize = 64, dsize = 0 (updated below if extra payload)
    b.asm.sw(reg::ZERO, reg::T3, 4); // dest = 0
    b.asm.li32(reg::T4, SIF_CMD_RPC_CALL);
    b.asm.sw(reg::T4, reg::T3, 8); // cid = 0x8000_000A
    b.asm.sw(reg::ZERO, reg::T3, 12); // opt = 0
    b.asm.sw(reg::ZERO, reg::T3, 16); // rec_id = 0
    b.asm.sw(reg::S1, reg::T3, 20); // pkt_addr = cd
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    b.asm.sw(reg::T4, reg::T3, 24); // rpc_id = 1
    b.asm.sw(reg::S1, reg::T3, 28); // client = cd
    b.asm.sw(reg::S2, reg::T3, 32); // rpc_number = fno
    b.asm.sw(reg::S6, reg::T3, 36); // send_size = ssize
    b.asm.lw(reg::T4, reg::SP, 164); // receive (caller sp+20)
    b.asm.lw(reg::T5, reg::SP, 168); // rsize (caller sp+24)
    b.asm.lw(reg::T6, reg::S1, 0x24); // cd->server
    b.asm.addiu(reg::T7, reg::ZERO, 1); // rmode = 1 (request REND)
    b.asm.sw(reg::T4, reg::T3, 40); // receive
    b.asm.sw(reg::T5, reg::T3, 44); // recv_size
    b.asm.sw(reg::T7, reg::T3, 48); // rmode
    b.asm.sw(reg::T6, reg::T3, 52); // server
    b.asm.sw(reg::ZERO, reg::T3, 56);
    b.asm.sw(reg::ZERO, reg::T3, 60);

    b.asm.bal(sub_ee_recv);
    b.asm.nop();

    // If `send != NULL && cd->buff != NULL && ssize > 0`, DMA `[send -> cd->buff, CALL -> ee_recv]`.
    b.asm.lw(reg::T5, reg::S1, 0x14); // cd->buff (EE server buffer)
    b.asm.nop();
    let call_rpc_no_send = b.asm.new_label();
    let call_rpc_tx = b.asm.new_label();
    b.asm.beq(reg::S4, reg::ZERO, call_rpc_no_send);
    b.asm.nop();
    b.asm.beq(reg::T5, reg::ZERO, call_rpc_no_send);
    b.asm.nop();
    b.asm.blez(reg::S6, call_rpc_no_send);
    b.asm.nop();

    b.asm.sll(reg::T4, reg::S6, 8);
    b.asm.ori(reg::T4, reg::T4, 64);
    b.asm.sw(reg::T4, reg::T3, 0); // psize = 64 | (ssize << 8)
    b.asm.sw(reg::T5, reg::T3, 4); // dest = cd->buff
    b.asm.addiu(reg::A0, reg::SP, 112);
    b.asm.sw(reg::S4, reg::A0, 0);
    b.asm.sw(reg::T5, reg::A0, 4);
    b.asm.sw(reg::S6, reg::A0, 8);
    b.asm.sw(reg::ZERO, reg::A0, 12);
    b.asm.sw(reg::T3, reg::A0, 16);
    b.asm.sw(reg::T9, reg::A0, 20);
    b.asm.addiu(reg::T4, reg::ZERO, 64);
    b.asm.sw(reg::T4, reg::A0, 24);
    b.asm.addiu(reg::T4, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T4, reg::A0, 28);
    b.asm.addiu(reg::A1, reg::ZERO, 2);
    b.asm.beq(reg::ZERO, reg::ZERO, call_rpc_tx);
    b.asm.nop();

    b.asm.bind(call_rpc_no_send);
    b.asm.addiu(reg::A0, reg::SP, 112);
    b.asm.sw(reg::T3, reg::A0, 0);
    b.asm.sw(reg::T9, reg::A0, 4);
    b.asm.addiu(reg::T4, reg::ZERO, 64);
    b.asm.sw(reg::T4, reg::A0, 8);
    b.asm.addiu(reg::T4, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T4, reg::A0, 12);
    b.asm.addiu(reg::A1, reg::ZERO, 1);

    b.asm.bind(call_rpc_tx);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);

    // Unless `SIF_RPC_M_NOWAIT` (bit 0) is set, wait for EE's REND to clear `cd->hdr.pkt_addr`.
    b.asm.andi(reg::T0, reg::S3, 1);
    let call_rpc_restore = b.asm.new_label();
    let call_rpc_poll = b.asm.new_label();
    let call_rpc_ret = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, call_rpc_restore);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S1, 0x08); // cd->hdr.sema_id
    b.asm.nop();
    b.asm.blez(reg::T0, call_rpc_poll);
    b.asm.nop();
    b.asm.mtc0(reg::S5, cop0::STATUS);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::T0);
    b.jal_reloc(imp_wait_sema);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, 0x08);
    b.asm.nop();
    b.jal_reloc(imp_delete_sema);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S1, 0x08);
    b.asm.beq(reg::ZERO, reg::ZERO, call_rpc_ret);
    b.asm.nop();
    b.asm.bind(call_rpc_poll);
    b.jal_reloc(sub_sif1_wait_client);
    b.asm.nop();

    b.asm.bind(call_rpc_restore);
    b.asm.mtc0(reg::S5, cop0::STATUS);
    b.asm.bind(call_rpc_ret);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::S4, reg::SP, 32);
    b.asm.lw(reg::S5, reg::SP, 36);
    b.asm.lw(reg::S6, reg::SP, 40);
    b.asm.lw(reg::RA, reg::SP, 44);
    b.asm.addiu(reg::SP, reg::SP, 144);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(call_rpc_err);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper: drain any already-pending SIF1 packet in `SMCOM` (`$s0`) / `DICR2.27`
    // and ensure IOP DMA ch 10 (`SIF1`) is armed. Called with `IEc == 0`.
    b.asm.bind(sub_sif1_pre_drain);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 12);
    let spd_loop = b.asm.here();
    let spd_check_smcom = b.asm.new_label();
    let spd_ready = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 1 << 27);
    b.asm.and(reg::T3, reg::T1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, spd_check_smcom);
    b.asm.nop();
    b.asm.li32(reg::T3, 0x003F_1FFF);
    b.asm.and(reg::T1, reg::T1, reg::T3);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    let spd_skip_clr = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_DMA_DICR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.bltz(reg::T1, spd_skip_clr);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 3));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.bind(spd_skip_clr);
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 8);
    b.asm.nop();
    b.asm.or(reg::T0, reg::T0, reg::T1);
    let spd_rearm = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, spd_rearm);
    b.asm.nop();
    b.jal_reloc(lbl_dispatch_sif1);
    b.asm.nop();
    b.asm.bind(spd_rearm);
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, spd_loop);
    b.asm.nop();
    b.asm.bind(spd_check_smcom);
    b.asm.lw(reg::T0, reg::S0, 8);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, spd_ready);
    b.asm.nop();
    b.asm.li32(reg::T1, IOP_DMA_SIF1);
    b.asm.lw(reg::T2, reg::T1, 8);
    b.asm.lui(reg::T3, 0x0100);
    b.asm.and(reg::T2, reg::T2, reg::T3);
    b.asm.bne(reg::T2, reg::ZERO, spd_loop);
    b.asm.nop();
    b.jal_reloc(lbl_dispatch_sif1);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, spd_loop);
    b.asm.nop();
    b.asm.bind(spd_ready);
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);
    b.asm.lw(reg::RA, reg::SP, 12);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper: poll `DICR2.27` and dispatch incoming SIF1 packets via `lbl_dispatch_sif1`
    // until EE's `REND` clears `cd->hdr.pkt_addr` (`0($s1)`). Called with `IEc == 0`.
    b.asm.bind(sub_sif1_wait_client);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 12);
    let swc_check = b.asm.here();
    let swc_done = b.asm.new_label();
    b.asm.lw(reg::T0, reg::S1, 0); // cd->hdr.pkt_addr
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, swc_done);
    b.asm.nop();
    let swc_poll = b.asm.here();
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 1 << 27);
    b.asm.and(reg::T3, reg::T1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, swc_poll);
    b.asm.nop();
    b.asm.li32(reg::T3, 0x003F_1FFF);
    b.asm.and(reg::T1, reg::T1, reg::T3);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    let swc_skip_clr = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_DMA_DICR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.bltz(reg::T1, swc_skip_clr);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 3));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.bind(swc_skip_clr);
    b.jal_reloc(lbl_dispatch_sif1);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, swc_check);
    b.asm.nop();
    b.asm.bind(swc_done);
    b.asm.lw(reg::RA, reg::SP, 12);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h sceSifGetSreg($a0 = index)
    b.asm.bind(lbl_get_sreg);
    b.asm.andi(reg::T0, reg::A0, 31);
    b.asm.sll(reg::T0, reg::T0, 2);
    b.asm.lw(reg::V0, reg::T0, STATE_SIF_SREG_BASE);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h sceSifSetSreg($a0 = index, $a1 = value)
    b.asm.bind(lbl_set_sreg);
    b.asm.andi(reg::T0, reg::A0, 31);
    b.asm.sll(reg::T0, reg::T0, 2);
    b.asm.sw(reg::A1, reg::T0, STATE_SIF_SREG_BASE);
    b.asm.mov(reg::V0, reg::A1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h sceSifSetCmdBuffer($a0 = SifCmdHandlerData* db, $a1 = size) -> old_db
    // Stores the caller-owned `{ func (+0), data (+4) }[size]` user handler
    // table so `0Ah`/`0Bh` mirror entries into it and `lbl_dispatch_sif1` reads
    // it directly (required by retail IOP modules that also index their own
    // table, such as Shadow Hearts `ioputy`).
    b.asm.bind(lbl_set_cmd_buf);
    b.la_reloc(reg::T0, lbl_usr_cmd_buf);
    b.asm.lw(reg::V0, reg::T0, 0);
    b.asm.sw(reg::A0, reg::T0, 0);
    b.asm.sw(reg::A1, reg::T0, 4);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 09h sceSifSetSysCmdBuffer($a0 = SifCmdHandlerData* db, $a1 = size) -> old_db
    b.asm.bind(lbl_set_sys_cmd_buf);
    b.la_reloc(reg::T0, lbl_sys_cmd_buf);
    b.asm.lw(reg::V0, reg::T0, 0);
    b.asm.sw(reg::A0, reg::T0, 0);
    b.asm.sw(reg::A1, reg::T0, 4);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ah sceSifAddCmdHandler($a0 = cid, $a1 = handler, $a2 = harg)
    // Writes `{ handler, harg }` into the registered user/system command buffer
    // when in range, and also updates `STATE_SIF_USR_CMDS` (in-place or first
    // free slot) as a fallback table.
    b.asm.bind(lbl_add_handler);
    let ah_sys_buf = b.asm.new_label();
    let ah_buf_done = b.asm.new_label();
    b.asm.bltz(reg::A0, ah_sys_buf);
    b.asm.nop();
    b.la_reloc(reg::T0, lbl_usr_cmd_buf);
    b.asm.lw(reg::T1, reg::T0, 0); // ptr
    b.asm.lw(reg::T2, reg::T0, 4); // len
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, ah_buf_done);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::A0, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, ah_buf_done);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::A0, 3); // cid * 8
    b.asm.addu(reg::T1, reg::T1, reg::T3);
    b.asm.sw(reg::A1, reg::T1, 0);
    b.asm.sw(reg::A2, reg::T1, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, ah_buf_done);
    b.asm.nop();
    b.asm.bind(ah_sys_buf);
    b.la_reloc(reg::T0, lbl_sys_cmd_buf);
    b.asm.lw(reg::T1, reg::T0, 0); // ptr
    b.asm.lw(reg::T2, reg::T0, 4); // len
    b.asm.li32(reg::T4, 0x7FFF_FFFF);
    b.asm.and(reg::T4, reg::A0, reg::T4); // idx = cid & 0x7FFF_FFFF
    b.asm.beq(reg::T1, reg::ZERO, ah_buf_done);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::T4, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, ah_buf_done);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::T4, 3);
    b.asm.addu(reg::T1, reg::T1, reg::T3);
    b.asm.sw(reg::A1, reg::T1, 0);
    b.asm.sw(reg::A2, reg::T1, 4);
    b.asm.bind(ah_buf_done);

    b.asm.addiu(reg::T0, reg::ZERO, STATE_SIF_USR_CMDS);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_SIF_USR_CMDS + 192);
    b.asm.mov(reg::T4, reg::ZERO); // first free slot pointer
    let ah_loop = b.asm.here();
    let ah_next = b.asm.new_label();
    let ah_check_cid = b.asm.new_label();
    let ah_store = b.asm.new_label();
    let ah_done = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, ah_store);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, 0); // cid
    b.asm.lw(reg::T3, reg::T0, 4); // fn
    b.asm.nop();
    b.asm.bne(reg::T3, reg::ZERO, ah_check_cid);
    b.asm.nop();
    b.asm.bne(reg::T4, reg::ZERO, ah_next);
    b.asm.nop();
    b.asm.mov(reg::T4, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, ah_next);
    b.asm.nop();
    b.asm.bind(ah_check_cid);
    b.asm.bne(reg::T2, reg::A0, ah_next);
    b.asm.nop();
    b.asm.mov(reg::T4, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, ah_store);
    b.asm.nop();
    b.asm.bind(ah_next);
    b.asm.addiu(reg::T0, reg::T0, 12);
    b.asm.beq(reg::ZERO, reg::ZERO, ah_loop);
    b.asm.nop();
    b.asm.bind(ah_store);
    b.asm.beq(reg::T4, reg::ZERO, ah_done);
    b.asm.nop();
    b.asm.sw(reg::A0, reg::T4, 0);
    b.asm.sw(reg::A1, reg::T4, 4);
    b.asm.sw(reg::A2, reg::T4, 8);
    b.asm.bind(ah_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Bh sceSifRemoveCmdHandler($a0 = cid)
    b.asm.bind(lbl_rem_handler);
    let rh_sys_buf = b.asm.new_label();
    let rh_buf_done = b.asm.new_label();
    b.asm.bltz(reg::A0, rh_sys_buf);
    b.asm.nop();
    b.la_reloc(reg::T0, lbl_usr_cmd_buf);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.lw(reg::T2, reg::T0, 4);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, rh_buf_done);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::A0, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, rh_buf_done);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::A0, 3);
    b.asm.addu(reg::T1, reg::T1, reg::T3);
    b.asm.sw(reg::ZERO, reg::T1, 0);
    b.asm.sw(reg::ZERO, reg::T1, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, rh_buf_done);
    b.asm.nop();
    b.asm.bind(rh_sys_buf);
    b.la_reloc(reg::T0, lbl_sys_cmd_buf);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.lw(reg::T2, reg::T0, 4);
    b.asm.li32(reg::T4, 0x7FFF_FFFF);
    b.asm.and(reg::T4, reg::A0, reg::T4);
    b.asm.beq(reg::T1, reg::ZERO, rh_buf_done);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::T4, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, rh_buf_done);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::T4, 3);
    b.asm.addu(reg::T1, reg::T1, reg::T3);
    b.asm.sw(reg::ZERO, reg::T1, 0);
    b.asm.sw(reg::ZERO, reg::T1, 4);
    b.asm.bind(rh_buf_done);

    b.asm.addiu(reg::T0, reg::ZERO, STATE_SIF_USR_CMDS);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_SIF_USR_CMDS + 192);
    let rh_loop = b.asm.here();
    let rh_next = b.asm.new_label();
    let rh_done = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, rh_done);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, 0);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::A0, rh_next);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.sw(reg::ZERO, reg::T0, 4);
    b.asm.sw(reg::ZERO, reg::T0, 8);
    b.asm.bind(rh_next);
    b.asm.addiu(reg::T0, reg::T0, 12);
    b.asm.beq(reg::ZERO, reg::ZERO, rh_loop);
    b.asm.nop();
    b.asm.bind(rh_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ch/0Dh sceSifSendCmd / isceSifSendCmd($a0 = cid, $a1 = pkt, $a2 = psize,
    // $a3 = src_extra, sp+16 = dest_extra, sp+20 = size_extra):
    // Populates `SifCmdHeader` in `$a1` (including `dsize`/`dest` when an extra
    // payload is supplied) and transfers optional extra data + command packet
    // to EE over SIF0 (`ps2tek`, "BIOS IOP SIFCMD", "SIF RPC Basics").
    b.asm.bind(lbl_send_cmd);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.sw(reg::S0, reg::SP, 20);
    b.asm.mfc0(reg::S0, cop0::STATUS);
    b.asm.lw(reg::T4, reg::SP, 48); // caller sp+16 = dest_extra (fills mfc0 delay slot)
    b.asm.andi(reg::T0, reg::S0, 0xFFFE);
    b.asm.mtc0(reg::T0, cop0::STATUS);
    b.asm.lw(reg::T5, reg::SP, 52); // caller sp+20 = size_extra
    b.asm.sw(reg::A0, reg::A1, 8); // pkt->cid = cid (fills load-delay slot)
    b.asm.lw(reg::T1, reg::ZERO, STATE_SIF_EE_RECV);
    b.asm.nop();
    let sc_have_ee = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, sc_have_ee);
    b.asm.nop();
    b.asm.li32(reg::T2, IOP_SIF_MSCOM);
    b.asm.lw(reg::T1, reg::T2, 0);
    b.asm.nop();
    b.asm.bind(sc_have_ee);
    let sc_no_extra = b.asm.new_label();
    let sc_send = b.asm.new_label();
    b.asm.beq(reg::A3, reg::ZERO, sc_no_extra);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, sc_no_extra);
    b.asm.nop();
    b.asm.blez(reg::T5, sc_no_extra);
    b.asm.nop();
    // 2-descriptor batch: [0] extra payload (`cnt`), [1] command packet (`INT_O | ERT`).
    b.asm.andi(reg::T0, reg::A2, 0xFF);
    b.asm.sll(reg::T3, reg::T5, 8);
    b.asm.or(reg::T0, reg::T0, reg::T3);
    b.asm.sw(reg::T0, reg::A1, 0); // psize | (dsize << 8)
    b.asm.sw(reg::T4, reg::A1, 4); // dest = dest_extra
    b.asm.sw(reg::A3, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 4);
    b.asm.sw(reg::T5, reg::ZERO, STATE_SIFCMD_DMA_LIST + 8);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIFCMD_DMA_LIST + 12);
    b.asm.sw(reg::A1, reg::ZERO, STATE_SIFCMD_DMA_LIST + 16);
    b.asm.sw(reg::T1, reg::ZERO, STATE_SIFCMD_DMA_LIST + 20);
    b.asm.sw(reg::A2, reg::ZERO, STATE_SIFCMD_DMA_LIST + 24);
    b.asm.addiu(reg::T2, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T2, reg::ZERO, STATE_SIFCMD_DMA_LIST + 28);
    b.asm.addiu(reg::A1, reg::ZERO, 2);
    b.asm.beq(reg::ZERO, reg::ZERO, sc_send);
    b.asm.nop();
    b.asm.bind(sc_no_extra);
    b.asm.andi(reg::T0, reg::A2, 0xFF);
    b.asm.sw(reg::T0, reg::A1, 0); // psize | dsize=0
    b.asm.sw(reg::ZERO, reg::A1, 4); // dest=0
    b.asm.sw(reg::A1, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.sw(reg::T1, reg::ZERO, STATE_SIFCMD_DMA_LIST + 4);
    b.asm.sw(reg::A2, reg::ZERO, STATE_SIFCMD_DMA_LIST + 8);
    b.asm.addiu(reg::T2, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T2, reg::ZERO, STATE_SIFCMD_DMA_LIST + 12);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.asm.bind(sc_send);
    b.asm.addiu(reg::A0, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.mtc0(reg::S0, cop0::STATUS);
    b.asm.lw(reg::S0, reg::SP, 20);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 11h sceSifRegisterRpc($a0=sd, $a1=sid, $a2=func, $a3=buf, stack+16=cfunc, +20=cbuf, +24=qd)
    b.asm.bind(lbl_reg_rpc);
    b.asm.sw(reg::A1, reg::A0, 0x00); // sd->sid
    b.asm.sw(reg::A2, reg::A0, 0x04); // sd->func
    b.asm.sw(reg::A3, reg::A0, 0x08); // sd->buff
    b.asm.lw(reg::T0, reg::SP, 16); // cfunc
    b.asm.lw(reg::T1, reg::SP, 20); // cbuf
    b.asm.lw(reg::T2, reg::SP, 24); // qd
    b.asm.sw(reg::ZERO, reg::A0, 0x38); // sd->link = NULL (fills load-delay slot of $t2)
    b.asm.sw(reg::T0, reg::A0, 0x10); // sd->cfunc
    b.asm.sw(reg::T1, reg::A0, 0x14); // sd->cbuff
    b.asm.sw(reg::T2, reg::A0, 0x40); // sd->base
    b.asm.lw(reg::T3, reg::ZERO, STATE_SIF_RPC_HEAD);
    b.asm.nop();
    b.asm.sw(reg::T3, reg::A0, 0x3C); // sd->next = head
    b.asm.sw(reg::A0, reg::ZERO, STATE_SIF_RPC_HEAD);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 13h sceSifSetRpcQueue($a0 = qd, $a1 = thread_id)
    b.asm.bind(lbl_set_queue);
    b.asm.sw(reg::A1, reg::A0, 0); // qd->thread_id
    b.asm.sw(reg::ZERO, reg::A0, 4); // qd->active
    b.asm.sw(reg::ZERO, reg::A0, 8); // qd->link
    b.asm.sw(reg::ZERO, reg::A0, 12); // qd->start
    b.asm.sw(reg::ZERO, reg::A0, 16); // qd->end
    b.asm.lw(reg::T0, reg::ZERO, STATE_SIF_RPC_QUEUE_HEAD);
    b.asm.mov(reg::V0, reg::A0); // fills load-delay slot of $t0
    b.asm.sw(reg::T0, reg::A0, 20); // qd->next = queue_head
    b.asm.sw(reg::A0, reg::ZERO, STATE_SIF_RPC_QUEUE_HEAD);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 14h sceSifGetNextRequest($a0 = qd) -> SifRpcServerData* (or NULL)
    b.asm.bind(lbl_get_next_req);
    let gnr_empty = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, gnr_empty);
    b.asm.nop();
    b.asm.mfc0(reg::T8, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T9, reg::T8, 0xFFFE);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.nop();
    b.asm.lw(reg::V0, reg::A0, 12); // qd->start
    b.asm.nop();
    let gnr_ret = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, gnr_ret);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::V0, 0x38); // next = sd->link
    b.asm.sw(reg::ZERO, reg::V0, 0x38); // sd->link = NULL (fills load-delay slot of $t0)
    b.asm.sw(reg::T0, reg::A0, 12); // qd->start = next
    b.asm.bne(reg::T0, reg::ZERO, gnr_ret);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::A0, 16); // qd->end = NULL when empty
    b.asm.bind(gnr_ret);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(gnr_empty);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 15h sceSifExecRequest($a0 = sd): invokes `sd->func(rpc_number, buff, size)`,
    // DMAs reply buffer to EE `sd->receive` if non-null, and transmits `REND`.
    b.asm.bind(lbl_exec_req);
    let er_null = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, er_null);
    b.asm.nop();
    // Reserve `0($sp)..15($sp)` as MIPS O32 caller argument save area so game
    // IRX RPC handlers (`sd->func`) spilling `$a0..$a3` never clobber `$s0..$s4`.
    b.asm.addiu(reg::SP, reg::SP, -48);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::S4, reg::SP, 32);
    b.asm.sw(reg::RA, reg::SP, 36);
    b.asm.mov(reg::S0, reg::A0); // sd

    b.asm.lw(reg::T0, reg::S0, 0x04); // sd->func
    b.asm.lw(reg::A0, reg::S0, 0x24); // sd->rpc_number
    b.asm.lw(reg::A1, reg::S0, 0x08); // sd->buff
    b.asm.lw(reg::A2, reg::S0, 0x0C); // sd->size
    b.asm.mov(reg::V0, reg::ZERO); // fills load-delay slot
    let er_no_fn = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, er_no_fn);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T0);
    b.asm.nop();
    b.asm.bind(er_no_fn);
    b.asm.mov(reg::S3, reg::V0); // reply buffer ptr

    // Mask `IEc` while using shared `STATE_SIFCMD_TX_BUF` / `STATE_SIFCMD_DMA_LIST`
    // so a preempting higher-priority RPC server cannot corrupt our outgoing `REND`.
    b.asm.mfc0(reg::S4, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S4, 0xFFFE);
    b.asm.mtc0(reg::T0, cop0::STATUS);
    b.asm.nop();

    // Build 48-byte REND packet at `STATE_SIFCMD_TX_BUF` from `sd`.
    b.asm.addiu(reg::T3, reg::ZERO, STATE_SIFCMD_TX_BUF);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::T3, 0);
    b.asm.sw(reg::ZERO, reg::T3, 4);
    b.asm.li32(reg::T4, SIF_CMD_RPC_END);
    b.asm.sw(reg::T4, reg::T3, 8);
    b.asm.sw(reg::ZERO, reg::T3, 12);
    b.asm.lw(reg::T4, reg::S0, 0x18); // sd->size2 (rec_id)
    b.asm.lw(reg::T5, reg::S0, 0x20); // sd->pkt_addr
    b.asm.lw(reg::T6, reg::S0, 0x34); // sd->rid (rpc_id)
    b.asm.lw(reg::T7, reg::S0, 0x1C); // sd->client
    b.asm.sw(reg::T4, reg::T3, 16);
    b.asm.sw(reg::T5, reg::T3, 20);
    b.asm.sw(reg::T6, reg::T3, 24);
    b.asm.sw(reg::T7, reg::T3, 28);
    b.asm.li32(reg::T4, SIF_CMD_RPC_CALL);
    b.asm.sw(reg::T4, reg::T3, 32); // trigger_cid = CALL
    b.asm.sw(reg::S0, reg::T3, 36); // server ptr
    b.asm.lw(reg::T4, reg::S0, 0x08); // sd->buff
    b.asm.lw(reg::T5, reg::S0, 0x14); // sd->cbuff
    b.asm.lw(reg::S1, reg::S0, 0x28); // sd->receive
    b.asm.lw(reg::S2, reg::S0, 0x2C); // sd->rsize
    b.asm.sw(reg::T4, reg::T3, 40);
    b.asm.sw(reg::T5, reg::T3, 44);

    b.asm.bal(sub_ee_recv);
    b.asm.nop();

    let er_rend_only = b.asm.new_label();
    let er_done = b.asm.new_label();
    b.asm.beq(reg::S3, reg::ZERO, er_rend_only);
    b.asm.nop();
    b.asm.beq(reg::S1, reg::ZERO, er_rend_only);
    b.asm.nop();
    b.asm.blez(reg::S2, er_rend_only);
    b.asm.nop();

    b.asm.sw(reg::S3, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.sw(reg::S1, reg::ZERO, STATE_SIFCMD_DMA_LIST + 4);
    b.asm.sw(reg::S2, reg::ZERO, STATE_SIFCMD_DMA_LIST + 8);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIFCMD_DMA_LIST + 12);
    b.asm.sw(reg::T3, reg::ZERO, STATE_SIFCMD_DMA_LIST + 16);
    b.asm.sw(reg::T9, reg::ZERO, STATE_SIFCMD_DMA_LIST + 20);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 24);
    b.asm.addiu(reg::T4, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 28);
    b.asm.addiu(reg::A0, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.addiu(reg::A1, reg::ZERO, 2);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.beq(reg::ZERO, reg::ZERO, er_done);
    b.asm.nop();

    b.asm.bind(er_rend_only);
    b.asm.sw(reg::T3, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.sw(reg::T9, reg::ZERO, STATE_SIFCMD_DMA_LIST + 4);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 8);
    b.asm.addiu(reg::T4, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 12);
    b.asm.addiu(reg::A0, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);

    b.asm.bind(er_done);
    b.asm.mtc0(reg::S4, cop0::STATUS);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::S4, reg::SP, 32);
    b.asm.lw(reg::RA, reg::SP, 36);
    b.asm.addiu(reg::SP, reg::SP, 48);
    b.asm.bind(er_null);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 16h sceSifRpcLoop($a0 = qd): drains queued requests and sleeps via `thbase 18h`.
    b.asm.bind(lbl_rpc_loop);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.mov(reg::S0, reg::A0);
    let rpc_loop_top = b.asm.here();
    let rpc_loop_sleep = b.asm.new_label();
    b.asm.mov(reg::A0, reg::S0);
    b.jal_reloc(lbl_get_next_req);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, rpc_loop_sleep);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::V0);
    b.jal_reloc(lbl_exec_req);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_loop_top);
    b.asm.nop();
    b.asm.bind(rpc_loop_sleep);
    b.jal_reloc(imp_sleep_thread);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_loop_top);
    b.asm.nop();

    // 17h sceSifGetOtherData($a0=rd, $a1=src, $a2=dest, $a3=size, stack+16=mode):
    // Requests `size` bytes from EE RAM `src` into IOP RAM `dest` via
    // `8000000Ch` (`OTHER_DATA`) over SIF0, then waits for EE's SIF1 reply
    // (`[data, REND]` in one batch or `[data]` then `[REND]` in two batches;
    // `ps2tek`, "BIOS IOP SIFCMD" 17h, "SIF RPC Commands" 8000000Ch).
    // Stack frame (112 B): `SP+0..15` O32 arg home, `SP+16..43` saved
    // `$s0..$s5, $ra`, `SP+48..95` local 48-byte `SifRpcOtherDataPkt`,
    // `SP+96..111` local 16-byte `SifDmaTransfer` (thread-safe against
    // concurrent RPC servers writing `STATE_SIFCMD_TX_BUF`).
    b.asm.bind(lbl_get_other_data);
    b.asm.addiu(reg::SP, reg::SP, -112);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::S4, reg::SP, 32);
    b.asm.sw(reg::S5, reg::SP, 36);
    b.asm.sw(reg::RA, reg::SP, 40);
    b.asm.mov(reg::S1, reg::A0); // rd
    b.asm.mov(reg::S2, reg::A1); // src (EE RAM)
    b.asm.mov(reg::S3, reg::A2); // dest (IOP RAM)
    b.asm.mov(reg::S4, reg::A3); // size
    // Mask `IEc` while polling `SMCOM`/`DICR2.27` so another worker thread
    // cannot preempt mid-transfer and interleave `sceSifGetOtherData` replies.
    b.asm.mfc0(reg::S5, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S5, 0xFFFE);
    b.asm.mtc0(reg::T0, cop0::STATUS);
    b.asm.nop();

    // Load SMCOM receive buffer pointer (`STATE_SIF_IOP_RECV`, 0x0000_3000) and
    // drain any already-pending SIF1 packet sitting in `SMCOM` / `DICR2.27`
    // before sending `OTHER_DATA` so concurrent EE RPC CALLs are never wiped.
    b.asm.lw(reg::S0, reg::ZERO, STATE_SIF_IOP_RECV);
    b.asm.nop();
    let god_pre_drain = b.asm.here();
    let god_pre_check_smcom = b.asm.new_label();
    let god_pre_ready = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 1 << 27);
    b.asm.and(reg::T3, reg::T1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, god_pre_check_smcom);
    b.asm.nop();
    b.asm.li32(reg::T3, 0x003F_1FFF);
    b.asm.and(reg::T1, reg::T1, reg::T3);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    let god_pre_skip_clr = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_DMA_DICR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.bltz(reg::T1, god_pre_skip_clr);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 3));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.bind(god_pre_skip_clr);
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 8);
    b.asm.nop();
    b.asm.or(reg::T0, reg::T0, reg::T1);
    let god_pre_rearm = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, god_pre_rearm);
    b.asm.nop();
    b.jal_reloc(lbl_dispatch_sif1);
    b.asm.nop();
    b.asm.bind(god_pre_rearm);
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, god_pre_drain);
    b.asm.nop();

    b.asm.bind(god_pre_check_smcom);
    b.asm.lw(reg::T0, reg::S0, 8);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, god_pre_ready);
    b.asm.nop();
    // If IOP DMA ch 10 (`SIF1`) is still mid-transfer (`CHCR.START == 1`) with
    // `DICR2.27 == 0`, words 0..11 may already be visible in `SMCOM` before
    // the rest of the packet (e.g. `CALL.server` at +52) arrives. Wait in
    // `god_pre_drain` until ch 10 finishes and raises `DICR2.27` instead of
    // dispatching a torn half-written packet.
    b.asm.li32(reg::T1, IOP_DMA_SIF1);
    b.asm.lw(reg::T2, reg::T1, 8);
    b.asm.lui(reg::T3, 0x0100);
    b.asm.and(reg::T2, reg::T2, reg::T3);
    b.asm.bne(reg::T2, reg::ZERO, god_pre_drain);
    b.asm.nop();
    b.jal_reloc(lbl_dispatch_sif1);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, god_pre_drain);
    b.asm.nop();

    b.asm.bind(god_pre_ready);
    // Ensure IOP DMA ch 10 (SIF1) is armed before sending `OTHER_DATA` to EE.
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);

    // Build 48-byte `SifRpcOtherDataPkt` on the local stack (`SP+48`).
    b.asm.addiu(reg::T3, reg::SP, 48);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::T3, 0); // psize = 48, dsize = 0
    b.asm.sw(reg::ZERO, reg::T3, 4); // dest = 0
    b.asm.li32(reg::T4, SIF_CMD_RPC_OTHER_DATA);
    b.asm.sw(reg::T4, reg::T3, 8); // cid = 0x8000_000C
    b.asm.sw(reg::ZERO, reg::T3, 12); // opt = 0
    b.asm.sw(reg::ZERO, reg::T3, 16); // rec_id = 0
    b.asm.sw(reg::ZERO, reg::T3, 20); // pkt_addr = 0
    b.asm.sw(reg::ZERO, reg::T3, 24); // rpc_id = 0
    b.asm.sw(reg::S1, reg::T3, 28); // receive = rd
    b.asm.sw(reg::S2, reg::T3, 32); // src (EE RAM)
    b.asm.sw(reg::S3, reg::T3, 36); // dest (IOP RAM)
    b.asm.sw(reg::S4, reg::T3, 40); // size
    b.asm.sw(reg::ZERO, reg::T3, 44); // 0

    // Transmit 48-byte `OTHER_DATA` packet to EE (`sub_ee_recv`) via SIF0 DMA
    // using the local `SifDmaTransfer` descriptor at `SP+96`.
    b.asm.bal(sub_ee_recv);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::SP, 96);
    b.asm.sw(reg::T3, reg::A0, 0);
    b.asm.sw(reg::T9, reg::A0, 4);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::A0, 8);
    b.asm.addiu(reg::T4, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T4, reg::A0, 12);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);

    // Wait for EE's `REND` (`0x8000_0008`), handling single-batch (`[data, REND]`)
    // and two-batch (`[data]` then `[REND]`) SIF1 replies.
    let god_poll = b.asm.here();
    let god_done = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 1 << 27);
    b.asm.and(reg::T3, reg::T1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, god_poll);
    b.asm.nop();
    // Acknowledge `DICR2` bit 27 while preserving `0x003F_1FFF`, and only clear
    // `I_STAT` bit 3 if no other DMA channel IRQ remains active (`DICR.31 == 0`).
    b.asm.li32(reg::T3, 0x003F_1FFF);
    b.asm.and(reg::T1, reg::T1, reg::T3);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    let god_skip_clr = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_DMA_DICR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.bltz(reg::T1, god_skip_clr);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 3));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.bind(god_skip_clr);

    // Check `SMCOM + 8` for `SIF_CMD_RPC_END` (`0x8000_0008`).
    b.asm.lw(reg::T0, reg::S0, 8);
    b.asm.li32(reg::T1, SIF_CMD_RPC_END);
    b.asm.beq(reg::T0, reg::T1, god_done);
    b.asm.nop();

    // If an unrelated SIF1 packet (e.g. PADMAN/STAT CALL from another EE thread)
    // arrived before EE's OTHER_DATA REND, dispatch it instead of dropping it.
    let god_rearm = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, god_rearm);
    b.asm.nop();
    b.jal_reloc(lbl_dispatch_sif1);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S0, 8);

    // Batch 1 delivered payload only (or unrelated packet was dispatched);
    // re-arm ch 10 and continue polling for `REND`.
    b.asm.bind(god_rearm);
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, god_poll);
    b.asm.nop();

    b.asm.bind(god_done);
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.sw(reg::ZERO, reg::S0, 8);
    // Clear `rd->rpcd.paddr` (`+0x00`) when `rd != NULL` so `sceSifCheckStatRpc`
    // sees completion.
    let god_no_rd = b.asm.new_label();
    b.asm.beq(reg::S1, reg::ZERO, god_no_rd);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S1, 0);
    b.asm.bind(god_no_rd);
    // Re-arm IOP DMA ch 10 (`SIF1`) so subsequent EE SIF1 packets drain even
    // when `sceSifGetOtherData` was called from a worker thread (`LOADFILE` /
    // game IRX) rather than inline inside `LOADCORE`'s SIF1 dispatch loop.
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);
    b.asm.mtc0(reg::S5, cop0::STATUS);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::S4, reg::SP, 32);
    b.asm.lw(reg::S5, reg::SP, 36);
    b.asm.lw(reg::RA, reg::SP, 40);
    b.asm.addiu(reg::SP, reg::SP, 112);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 18h sceSifRemoveRpc($a0 = sd, $a1 = qd)
    b.asm.bind(lbl_rem_rpc);
    b.asm.lw(reg::T0, reg::ZERO, STATE_SIF_RPC_HEAD);
    b.asm.mov(reg::T1, reg::ZERO);
    let rr_loop = b.asm.here();
    let rr_done = b.asm.new_label();
    let rr_found = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, rr_done);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::A0, rr_found);
    b.asm.nop();
    b.asm.mov(reg::T1, reg::T0);
    b.asm.lw(reg::T0, reg::T0, 0x3C);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rr_loop);
    b.asm.nop();
    b.asm.bind(rr_found);
    b.asm.lw(reg::T2, reg::T0, 0x3C);
    b.asm.nop();
    let rr_head = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, rr_head);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::T1, 0x3C);
    b.asm.beq(reg::ZERO, reg::ZERO, rr_done);
    b.asm.nop();
    b.asm.bind(rr_head);
    b.asm.sw(reg::T2, reg::ZERO, STATE_SIF_RPC_HEAD);
    b.asm.bind(rr_done);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 19h sceSifRemoveRpcQueue($a0 = qd)
    b.asm.bind(lbl_rem_queue);
    b.asm.lw(reg::T0, reg::ZERO, STATE_SIF_RPC_QUEUE_HEAD);
    b.asm.mov(reg::T1, reg::ZERO);
    let rq_loop = b.asm.here();
    let rq_done = b.asm.new_label();
    let rq_found = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, rq_done);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::A0, rq_found);
    b.asm.nop();
    b.asm.mov(reg::T1, reg::T0);
    b.asm.lw(reg::T0, reg::T0, 20);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rq_loop);
    b.asm.nop();
    b.asm.bind(rq_found);
    b.asm.lw(reg::T2, reg::T0, 20);
    b.asm.nop();
    let rq_head = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, rq_head);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::T1, 20);
    b.asm.beq(reg::ZERO, reg::ZERO, rq_done);
    b.asm.nop();
    b.asm.bind(rq_head);
    b.asm.sw(reg::T2, reg::ZERO, STATE_SIF_RPC_QUEUE_HEAD);
    b.asm.bind(rq_done);
    b.asm.mov(reg::V0, reg::A0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Ah sceSifSetSif1CB($a0 = func, $a1 = param)
    b.asm.bind(lbl_set_sif1_cb);
    b.asm.sw(reg::A0, reg::ZERO, STATE_SIF1_USER_CB_FN);
    b.asm.sw(reg::A1, reg::ZERO, STATE_SIF1_USER_CB_ARG);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Bh sceSifClearSif1CB()
    b.asm.bind(lbl_clr_sif1_cb);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIF1_USER_CB_FN);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIF1_USER_CB_ARG);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Ch provisional SIFCMD export (observed in `sifcmd@0x0101:[0x1c]` retail
    // IRX imports; exact semantics not known, returns 0 cleanly).
    b.asm.bind(lbl_export_1c);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Dh/1Eh sceSifSendCmdIntr / isceSifSendCmdIntr($a0 = cid, $a1 = pkt,
    // $a2 = psize, $a3 = src_extra, sp+16 = dest_extra, sp+20 = size_extra,
    // sp+24 = cb_fn, sp+28 = cb_arg) -> dma_id:
    // Sends the command packet (and optional extra payload) via `0Ch`, waits
    // for SIF0 completion, invokes `cb_fn(cb_arg)` in interrupt context when
    // non-null, and returns the non-zero SIF0 DMA transfer ID. Observed in
    // `sifcmd@0x0101:[0x1d]` (`TWOFISH.IRX` in Transformers).
    b.asm.bind(lbl_send_cmd_intr);
    b.asm.addiu(reg::SP, reg::SP, -48);
    b.asm.sw(reg::S0, reg::SP, 24);
    b.asm.sw(reg::S1, reg::SP, 28);
    b.asm.sw(reg::S2, reg::SP, 32);
    b.asm.sw(reg::RA, reg::SP, 36);
    b.asm.lw(reg::T0, reg::SP, 64); // caller sp+16 = dest_extra
    b.asm.lw(reg::T1, reg::SP, 68); // caller sp+20 = size_extra
    b.asm.lw(reg::S0, reg::SP, 72); // caller sp+24 = cb_fn
    b.asm.lw(reg::S1, reg::SP, 76); // caller sp+28 = cb_arg
    b.asm.sw(reg::T0, reg::SP, 16);
    b.asm.sw(reg::T1, reg::SP, 20);
    b.jal_reloc(lbl_send_cmd);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::V0); // preserve DMA transfer ID
    let sci_no_cb = b.asm.new_label();
    b.asm.beq(reg::S0, reg::ZERO, sci_no_cb);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.jalr(reg::RA, reg::S0);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, -1);
    b.asm.sw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.bind(sci_no_cb);
    b.asm.mov(reg::V0, reg::S2);
    b.asm.lw(reg::S0, reg::SP, 24);
    b.asm.lw(reg::S1, reg::SP, 28);
    b.asm.lw(reg::S2, reg::SP, 32);
    b.asm.lw(reg::RA, reg::SP, 36);
    b.asm.addiu(reg::SP, reg::SP, 48);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // SIF1 incoming command & RPC dispatcher (invoked when DICR2.27 fires).
    // Copies up to 128 bytes from `STATE_SIF_IOP_RECV` (`0x0000_3000`) into
    // `SP+64..191`, clears the mailbox header so stale packets cannot replay,
    // and passes the intact `SifCmdHeader` + payload in `$s0` (`SP+64`) to all
    // system and user command handlers (`ps2tek`, "SIF RPC Basics").
    // Stack frame (192 B): `SP+0..15` = MIPS O32 callee argument home area;
    // `SP+16..36` = saved `$s0..$s4, $ra`;
    // `SP+40..52` = saved `CALL` header (`rec_id`, `pkt_addr`, `rpc_id`, `client`);
    // `SP+64..191` = 128-byte local copy of incoming SIF1 packet.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_dispatch_sif1);
    b.asm.addiu(reg::SP, reg::SP, -192);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::S4, reg::SP, 32);
    b.asm.sw(reg::RA, reg::SP, 36);

    b.asm.lw(reg::T6, reg::ZERO, STATE_SIF_IOP_RECV); // mailbox ptr (0x3000)
    b.asm.nop();
    b.asm.lw(reg::T0, reg::T6, 0); // psize | (dsize << 8)
    b.asm.lw(reg::S1, reg::T6, 8); // cid
    b.asm.nop();

    let try_sreg = b.asm.new_label();
    let try_init = b.asm.new_label();
    let try_reset = b.asm.new_label();
    let try_rend = b.asm.new_label();
    let try_bind = b.asm.new_label();
    let try_call = b.asm.new_label();
    let try_other = b.asm.new_label();
    let try_user = b.asm.new_label();
    let disp_done = b.asm.new_label();

    // Ignore non-command SIF1 DMAs (e.g., raw EE->IOP data transfers with IRQ/END
    // targeting another IOP address) when SMCOM has no pending command.
    b.asm.or(reg::T0, reg::T0, reg::S1);
    b.asm.beq(reg::T0, reg::ZERO, disp_done);
    b.asm.nop();

    // Copy 32 words (128 B, full SIFCMD packet window) to `SP+64` so user
    // handlers observe the unmodified `SifCmdHeader` (`psize`, `dsize`, `cid`),
    // then clear mailbox header words `0` and `8` to prevent re-dispatch.
    b.asm.mov(reg::T0, reg::T6);
    b.asm.addiu(reg::S0, reg::SP, 64);
    b.asm.mov(reg::T1, reg::S0);
    b.asm.addiu(reg::T2, reg::ZERO, 32);
    let pkt_cp = b.asm.here();
    b.asm.lw(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.sw(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 4);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, pkt_cp);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T6, 0);
    b.asm.sw(reg::ZERO, reg::T6, 8);

    // 80000000h CHANGE_SADDR: `STATE_SIF_EE_RECV = pkt[+16]`.
    b.asm.li32(reg::T0, SIF_CMD_CHANGE_SADDR);
    b.asm.bne(reg::S1, reg::T0, try_sreg);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S0, 16);
    b.asm.nop();
    b.asm.sw(reg::T1, reg::ZERO, STATE_SIF_EE_RECV);
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();

    // 80000001h SET_SREG: `SREG[pkt[+16] & 31] = pkt[+20]`.
    b.asm.bind(try_sreg);
    b.asm.li32(reg::T0, SIF_CMD_SET_SREG);
    b.asm.bne(reg::S1, reg::T0, try_init);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S0, 16);
    b.asm.lw(reg::T2, reg::S0, 20);
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 31);
    b.asm.sll(reg::T1, reg::T1, 2);
    b.asm.sw(reg::T2, reg::T1, STATE_SIF_SREG_BASE);
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();

    // 80000002h SIFCMD_INIT: opt=0 saves EE recv addr & sets SMFLG|=20000h;
    // opt=1 echoes SREG[0] = ee_recv_addr back over SIF0.
    b.asm.bind(try_init);
    b.asm.li32(reg::T0, SIF_CMD_INIT);
    b.asm.bne(reg::S1, reg::T0, try_reset);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S0, 12); // opt
    b.asm.lw(reg::T2, reg::S0, 16); // buff
    b.asm.nop();
    let init_opt1 = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, init_opt1);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::ZERO, STATE_SIF_EE_RECV);
    b.asm.li32(reg::A0, 0x0002_0000);
    b.jal_reloc(imp_sif_set_smflg);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();
    b.asm.bind(init_opt1);
    // Send SET_SREG(index=0, value=ee_recv) back to EE.
    b.asm.addiu(reg::T3, reg::ZERO, STATE_SIFCMD_TX_BUF);
    b.asm.addiu(reg::T4, reg::ZERO, 32);
    b.asm.sw(reg::T4, reg::T3, 0); // psize = 32
    b.asm.sw(reg::ZERO, reg::T3, 4);
    b.asm.li32(reg::T4, SIF_CMD_SET_SREG);
    b.asm.sw(reg::T4, reg::T3, 8);
    b.asm.sw(reg::ZERO, reg::T3, 12);
    b.asm.sw(reg::ZERO, reg::T3, 16); // index = 0
    b.asm.bal(sub_ee_recv);
    b.asm.nop();
    b.asm.sw(reg::T9, reg::T3, 20); // value = ee_recv
    b.asm.sw(reg::T3, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.sw(reg::T9, reg::ZERO, STATE_SIFCMD_DMA_LIST + 4);
    b.asm.addiu(reg::T4, reg::ZERO, 32);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 8);
    b.asm.addiu(reg::T4, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 12);
    b.asm.addiu(reg::A0, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();

    // 80000003h REBOOT (`sceSifResetIop` / `rom0:UDNL`): persist `arg`
    // (`0x0800..0x0880`), `mode` (`0x0880`), and parsed 3-digit `IOPRP<XYZ>`
    // version (`0x08C8`), clear active overlay count (`0x0884`), and invoke
    // `MODLOAD 04h` (`ReBootStart`) to tear down and reboot IOP via `IOPBTCON2`
    // + `UDNL`.
    b.asm.bind(try_reset);
    b.asm.li32(reg::T0, SIF_CMD_RESET);
    b.asm.bne(reg::S1, reg::T0, try_rend);
    b.asm.nop();

    // Copy `pkt[+24..]` into `STATE_REBOOT_CMD` (`0x0800..0x0880`), clamped to 127 bytes.
    b.asm.lw(reg::T1, reg::S0, 16); // arglen
    b.asm.lw(reg::T8, reg::S0, 20); // mode
    b.asm.addiu(reg::T2, reg::S0, 24); // src
    b.asm.addiu(reg::T3, reg::ZERO, STATE_REBOOT_CMD); // dst
    b.asm.sltiu(reg::T4, reg::T1, 128);
    let rb_len_ok = b.asm.new_label();
    b.asm.bne(reg::T4, reg::ZERO, rb_len_ok);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 127);
    b.asm.bind(rb_len_ok);
    let rb_arg_loop = b.asm.here();
    let rb_arg_end = b.asm.new_label();
    b.asm.blez(reg::T1, rb_arg_end);
    b.asm.nop();
    b.asm.lbu(reg::T5, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    // Convert interior NUL separators inside `arglen` into ASCII spaces so
    // `UDNL` parses both space- and NUL-delimited reboot command lines.
    let rb_store_ch = b.asm.new_label();
    b.asm.bne(reg::T5, reg::ZERO, rb_store_ch);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    b.asm.beq(reg::T1, reg::T4, rb_arg_end);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::ZERO, b' ' as i16);
    b.asm.bind(rb_store_ch);
    b.asm.sb(reg::T5, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, rb_arg_loop);
    b.asm.nop();
    b.asm.bind(rb_arg_end);
    b.asm.sb(reg::ZERO, reg::T3, 0);
    b.asm.sw(reg::T8, reg::ZERO, STATE_REBOOT_MODE);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_UDNL_IMG_COUNT);

    // Default version word = "...." (0x2E2E2E2E, the unversioned `rom0:`
    // wildcard accepted by commercial EE `LOADFILE`/`FILEIO` version checks).
    // Scans for either `"IOPRP"` or `"DNAS"` (case-insensitive) followed by
    // 1..=4 ASCII digits (e.g. `"IOPRP250.IMG"` -> `"2500"`, `"DNAS300.IMG"` -> `"3000"`).
    b.asm.li32(reg::T7, u32::from_le_bytes(*b"...."));
    b.asm.lw(reg::T1, reg::S0, 16); // arglen
    b.asm.addiu(reg::T2, reg::S0, 24); // arg cursor
    b.asm.addiu(reg::T1, reg::T1, -5); // need at least 5 bytes ("DNASd")
    let rp_done = b.asm.new_label();
    let rp_parse_digits = b.asm.new_label();
    let rp_loop = b.asm.here();
    b.asm.bltz(reg::T1, rp_done);
    b.asm.nop();
    let rp_try_dnas = b.asm.new_label();
    let rp_next = b.asm.new_label();
    // Need at least 6 remaining bytes (`T1 >= 1`) to match `"IOPRPd"`.
    b.asm.beq(reg::T1, reg::ZERO, rp_try_dnas);
    b.asm.nop();
    for (off, ch) in [(0i16, b'I'), (1, b'O'), (2, b'P'), (3, b'R'), (4, b'P')] {
        b.asm.lbu(reg::T3, reg::T2, off);
        b.asm.nop();
        b.asm.andi(reg::T3, reg::T3, 0xDF); // ASCII uppercase
        b.asm.addiu(reg::T4, reg::ZERO, ch as i16);
        b.asm.bne(reg::T3, reg::T4, rp_try_dnas);
        b.asm.nop();
    }
    b.asm.addiu(reg::T5, reg::T2, 5); // digit cursor after "IOPRP"
    b.asm.beq(reg::ZERO, reg::ZERO, rp_parse_digits);
    b.asm.nop();

    b.asm.bind(rp_try_dnas);
    for (off, ch) in [(0i16, b'D'), (1, b'N'), (2, b'A'), (3, b'S')] {
        b.asm.lbu(reg::T3, reg::T2, off);
        b.asm.nop();
        b.asm.andi(reg::T3, reg::T3, 0xDF); // ASCII uppercase
        b.asm.addiu(reg::T4, reg::ZERO, ch as i16);
        b.asm.bne(reg::T3, reg::T4, rp_next);
        b.asm.nop();
    }
    b.asm.addiu(reg::T5, reg::T2, 4); // digit cursor after "DNAS"

    // Extract 1..=4 ASCII digits immediately after "IOPRP"/"DNAS", right-padding
    // with '0' only when at least one digit is present (so "IOPRP250.IMG" ->
    // "2500" and "DNAS300.IMG" -> "3000", while "IOPRP.IMG" keeps "....").
    b.asm.bind(rp_parse_digits);
    b.asm.lbu(reg::T3, reg::T5, 0);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T3, -(b'0' as i16));
    b.asm.sltiu(reg::T4, reg::T4, 10);
    b.asm.beq(reg::T4, reg::ZERO, rp_next);
    b.asm.nop();
    b.asm.li32(reg::T7, 0x3030_3030);
    b.asm.mov(reg::T6, reg::ZERO); // shift = 0, 8, 16, 24
    let rp_dig_loop = b.asm.here();
    b.asm.lbu(reg::T3, reg::T5, 0);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T3, -(b'0' as i16));
    b.asm.sltiu(reg::T4, reg::T4, 10);
    b.asm.beq(reg::T4, reg::ZERO, rp_done);
    b.asm.nop();
    // Clear byte lane at shift T6 in T7 and insert digit T3.
    b.asm.addiu(reg::T4, reg::ZERO, 0xFF);
    b.asm.sllv(reg::T4, reg::T4, reg::T6);
    b.asm.nor(reg::T4, reg::T4, reg::ZERO);
    b.asm.and(reg::T7, reg::T7, reg::T4);
    b.asm.sllv(reg::T3, reg::T3, reg::T6);
    b.asm.or(reg::T7, reg::T7, reg::T3);
    b.asm.addiu(reg::T5, reg::T5, 1);
    b.asm.addiu(reg::T6, reg::T6, 8);
    b.asm.sltiu(reg::T4, reg::T6, 32);
    b.asm.bne(reg::T4, reg::ZERO, rp_dig_loop);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rp_done);
    b.asm.nop();
    b.asm.bind(rp_next);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, rp_loop);
    b.asm.nop();
    b.asm.bind(rp_done);
    b.asm.sw(reg::T7, reg::ZERO, STATE_REBOOT_RP_VER);
    b.asm.sw(reg::T7, reg::ZERO, STATE_IOP_RP_VERSION);

    b.asm.addiu(reg::A0, reg::ZERO, STATE_REBOOT_CMD);
    b.asm.mov(reg::A1, reg::T8);
    b.jal_reloc(imp_reboot_start);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();

    // 80000008h RPC REND (EE -> IOP reply to IOP `sceSifBindRpc` / `sceSifCallRpc`
    // / `sceSifGetOtherData`): updates `SifRpcClientData` (`pkt[+28]`), invokes
    // `end_function(end_param)` on `CALL`, and clears `cd->hdr.pkt_addr` (`+0x00`).
    b.asm.bind(try_rend);
    b.asm.li32(reg::T0, SIF_CMD_RPC_END);
    b.asm.bne(reg::S1, reg::T0, try_bind);
    b.asm.nop();
    b.asm.lw(reg::S2, reg::S0, 28); // client (IOP SifRpcClientData*)
    b.asm.lw(reg::T1, reg::S0, 32); // trigger_cid
    b.asm.nop();
    b.asm.beq(reg::S2, reg::ZERO, disp_done);
    b.asm.nop();
    let rend_not_bind = b.asm.new_label();
    let rend_signal_sema = b.asm.new_label();
    b.asm.li32(reg::T0, SIF_CMD_RPC_BIND);
    b.asm.bne(reg::T1, reg::T0, rend_not_bind);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::S0, 36); // EE server ptr
    b.asm.lw(reg::T3, reg::S0, 40); // EE server->buff
    b.asm.lw(reg::T4, reg::S0, 44); // EE server->cbuff
    b.asm.nop();
    b.asm.sw(reg::T2, reg::S2, 0x24); // cd->server
    b.asm.sw(reg::T3, reg::S2, 0x14); // cd->buff
    b.asm.sw(reg::T4, reg::S2, 0x18); // cd->cbuff
    b.asm.sw(reg::ZERO, reg::S2, 0x00); // cd->hdr.pkt_addr = 0
    b.asm.beq(reg::ZERO, reg::ZERO, rend_signal_sema);
    b.asm.nop();

    b.asm.bind(rend_not_bind);
    b.asm.sw(reg::ZERO, reg::S2, 0x00); // cd->hdr.pkt_addr = 0
    b.asm.li32(reg::T0, SIF_CMD_RPC_CALL);
    b.asm.bne(reg::T1, reg::T0, rend_signal_sema);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::S2, 0x1C); // cd->end_function
    b.asm.lw(reg::A0, reg::S2, 0x20); // cd->end_param
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, rend_signal_sema);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T2);
    b.asm.nop();

    b.asm.bind(rend_signal_sema);
    b.asm.lw(reg::A0, reg::S2, 0x08); // cd->hdr.sema_id
    b.asm.nop();
    b.asm.blez(reg::A0, disp_done);
    b.asm.nop();
    b.jal_reloc(imp_isignal_sema);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();

    // 80000009h RPC BIND: look up `sid` (`pkt[+32]`) in `STATE_SIF_RPC_HEAD`
    // and reply with 48-byte `REND` (`80000008h`) over SIF0!
    b.asm.bind(try_bind);
    b.asm.li32(reg::T0, SIF_CMD_RPC_BIND);
    b.asm.bne(reg::S1, reg::T0, try_call);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S0, 32); // sid
    b.asm.lw(reg::S2, reg::ZERO, STATE_SIF_RPC_HEAD);
    b.asm.nop();
    let bind_scan = b.asm.here();
    let bind_found = b.asm.new_label();
    b.asm.beq(reg::S2, reg::ZERO, bind_found);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::S2, 0); // srv->sid
    b.asm.nop();
    b.asm.beq(reg::T2, reg::T1, bind_found);
    b.asm.nop();
    b.asm.lw(reg::S2, reg::S2, 0x3C); // srv->next
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, bind_scan);
    b.asm.nop();

    b.asm.bind(bind_found);
    // Build 48-byte REND packet at `STATE_SIFCMD_TX_BUF`.
    b.asm.addiu(reg::T3, reg::ZERO, STATE_SIFCMD_TX_BUF);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::T3, 0); // psize = 48
    b.asm.sw(reg::ZERO, reg::T3, 4);
    b.asm.li32(reg::T4, SIF_CMD_RPC_END);
    b.asm.sw(reg::T4, reg::T3, 8); // cid = REND
    b.asm.sw(reg::ZERO, reg::T3, 12);
    // Echo rec_id, pkt_addr, rpc_id, client from request (+16..+32).
    b.asm.lw(reg::T4, reg::S0, 16);
    b.asm.lw(reg::T5, reg::S0, 20);
    b.asm.lw(reg::T6, reg::S0, 24);
    b.asm.lw(reg::T7, reg::S0, 28);
    b.asm.nop();
    b.asm.sw(reg::T4, reg::T3, 16);
    b.asm.sw(reg::T5, reg::T3, 20);
    b.asm.sw(reg::T6, reg::T3, 24);
    b.asm.sw(reg::T7, reg::T3, 28);
    b.asm.sw(reg::S1, reg::T3, 32); // trigger_cid = BIND
    b.asm.sw(reg::S2, reg::T3, 36); // server ptr (0 if not found)
    let bind_zero_bufs = b.asm.new_label();
    let bind_send = b.asm.new_label();
    b.asm.beq(reg::S2, reg::ZERO, bind_zero_bufs);
    b.asm.nop();
    b.asm.lw(reg::T4, reg::S2, 0x08); // srv->buff
    b.asm.lw(reg::T5, reg::S2, 0x14); // srv->cbuff
    b.asm.nop();
    b.asm.sw(reg::T4, reg::T3, 40);
    b.asm.sw(reg::T5, reg::T3, 44);
    b.asm.beq(reg::ZERO, reg::ZERO, bind_send);
    b.asm.nop();
    b.asm.bind(bind_zero_bufs);
    b.asm.sw(reg::ZERO, reg::T3, 40);
    b.asm.sw(reg::ZERO, reg::T3, 44);
    b.asm.bind(bind_send);

    b.asm.bal(sub_ee_recv);
    b.asm.nop();
    b.asm.sw(reg::T3, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.sw(reg::T9, reg::ZERO, STATE_SIFCMD_DMA_LIST + 4);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 8);
    b.asm.addiu(reg::T4, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 12);
    b.asm.addiu(reg::A0, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();

    // 8000000Ah RPC CALL: dual-mode dispatch.
    // - If `sd->base != 0` (threaded game IRX server): populate `sd`, enqueue on
    //   `qd->start`/`qd->end`, and call `thbase 1Ah iWakeupThread(qd->thread_id)`.
    // - If `sd->base == 0` (built-in server): execute inline, DMA reply, send REND.
    b.asm.bind(try_call);
    b.asm.li32(reg::T0, SIF_CMD_RPC_CALL);
    b.asm.bne(reg::S1, reg::T0, try_other);
    b.asm.nop();
    let call_bad_server = b.asm.new_label();
    b.asm.lw(reg::S2, reg::S0, 52); // server ptr
    b.asm.nop();
    // Guard null and out-of-range server pointers (`< 0x0200` or `>= IOP_RAM_SIZE`)
    // so an unbound EE `sceSifCallRpc` never dereferences low RAM or jumps to 0.
    b.asm.sltiu(reg::T0, reg::S2, 0x0200);
    b.asm.bne(reg::T0, reg::ZERO, call_bad_server);
    b.asm.nop();
    b.asm.li32(reg::T1, IOP_RAM_SIZE);
    b.asm.sltu(reg::T0, reg::S2, reg::T1);
    b.asm.beq(reg::T0, reg::ZERO, call_bad_server);
    b.asm.nop();

    let call_inline = b.asm.new_label();
    b.asm.lw(reg::T0, reg::S2, 0x40); // sd->base (qd)
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, call_inline);
    b.asm.nop();

    // Queued path (`sd->base != 0`).
    b.asm.lw(reg::T1, reg::S0, 36); // send_size
    b.asm.lw(reg::T2, reg::S0, 16); // rec_id -> size2
    b.asm.lw(reg::T3, reg::S0, 28); // client
    b.asm.lw(reg::T4, reg::S0, 20); // pkt_addr
    b.asm.sw(reg::T1, reg::S2, 0x0C); // sd->size
    b.asm.sw(reg::T2, reg::S2, 0x18); // sd->size2
    b.asm.sw(reg::T3, reg::S2, 0x1C); // sd->client
    b.asm.sw(reg::T4, reg::S2, 0x20); // sd->pkt_addr

    b.asm.lw(reg::T1, reg::S0, 32); // rpc_number
    b.asm.lw(reg::T2, reg::S0, 40); // receive
    b.asm.lw(reg::T3, reg::S0, 44); // recv_size
    b.asm.lw(reg::T4, reg::S0, 48); // rmode
    b.asm.lw(reg::T5, reg::S0, 24); // rpc_id -> rid
    b.asm.sw(reg::T1, reg::S2, 0x24); // sd->rpc_number
    b.asm.sw(reg::T2, reg::S2, 0x28); // sd->receive
    b.asm.sw(reg::T3, reg::S2, 0x2C); // sd->rsize
    b.asm.sw(reg::T4, reg::S2, 0x30); // sd->rmode
    b.asm.sw(reg::T5, reg::S2, 0x34); // sd->rid
    b.asm.sw(reg::ZERO, reg::S2, 0x38); // sd->link = NULL

    b.asm.lw(reg::T1, reg::T0, 12); // qd->start
    b.asm.lw(reg::T2, reg::T0, 16); // qd->end
    b.asm.nop();
    let q_nonempty = b.asm.new_label();
    let q_enqueued = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, q_nonempty);
    b.asm.nop();
    b.asm.sw(reg::S2, reg::T0, 12); // qd->start = sd
    b.asm.sw(reg::S2, reg::T0, 16); // qd->end = sd
    b.asm.beq(reg::ZERO, reg::ZERO, q_enqueued);
    b.asm.nop();
    b.asm.bind(q_nonempty);
    b.asm.beq(reg::T2, reg::S2, q_enqueued);
    b.asm.nop();
    b.asm.sw(reg::S2, reg::T2, 0x38); // qd->end->link = sd
    b.asm.sw(reg::S2, reg::T0, 16); // qd->end = sd

    b.asm.bind(q_enqueued);
    b.asm.lw(reg::A0, reg::T0, 0); // qd->thread_id
    b.asm.nop();
    b.asm.blez(reg::A0, disp_done);
    b.asm.nop();
    b.jal_reloc(imp_iwakeup_thread);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();

    b.asm.bind(call_inline);

    // Save `CALL` header fields (`rec_id`, `pkt_addr`, `rpc_id`, `client`) from
    // `SMCOM+16..+28` into `SP+40..+52` before invoking `srv->func`, because
    // `srv->func` may call `sceSifGetOtherData` whose EE `REND` overwrites `SMCOM`.
    b.asm.lw(reg::T4, reg::S0, 16);
    b.asm.lw(reg::T5, reg::S0, 20);
    b.asm.lw(reg::T6, reg::S0, 24);
    b.asm.lw(reg::T7, reg::S0, 28);
    b.asm.nop();
    b.asm.sw(reg::T4, reg::SP, 40);
    b.asm.sw(reg::T5, reg::SP, 44);
    b.asm.sw(reg::T6, reg::SP, 48);
    b.asm.sw(reg::T7, reg::SP, 52);

    // Save EE receive ptr (`$s3`) and recv_size (`$s4`) across the server call.
    b.asm.lw(reg::S3, reg::S0, 40); // receive
    b.asm.lw(reg::S4, reg::S0, 44); // recv_size
    b.asm.lw(reg::A0, reg::S0, 32); // rpc_number
    b.asm.lw(reg::A1, reg::S2, 0x08); // srv->buff
    b.asm.lw(reg::A2, reg::S0, 36); // send_size
    b.asm.lw(reg::T0, reg::S2, 0x04); // srv->func
    b.asm.nop();
    let call_no_fn = b.asm.new_label();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::T0, reg::ZERO, call_no_fn);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T0); // returns reply buffer ptr in `$v0`
    b.asm.nop();
    b.asm.bind(call_no_fn);

    // Prepare 48-byte REND packet at `STATE_SIFCMD_TX_BUF` using saved `SP+40..+52`.
    b.asm.addiu(reg::T3, reg::ZERO, STATE_SIFCMD_TX_BUF);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::T3, 0);
    b.asm.sw(reg::ZERO, reg::T3, 4);
    b.asm.li32(reg::T4, SIF_CMD_RPC_END);
    b.asm.sw(reg::T4, reg::T3, 8);
    b.asm.sw(reg::ZERO, reg::T3, 12);
    b.asm.lw(reg::T4, reg::SP, 40);
    b.asm.lw(reg::T5, reg::SP, 44);
    b.asm.lw(reg::T6, reg::SP, 48);
    b.asm.lw(reg::T7, reg::SP, 52);
    b.asm.nop();
    b.asm.sw(reg::T4, reg::T3, 16);
    b.asm.sw(reg::T5, reg::T3, 20);
    b.asm.sw(reg::T6, reg::T3, 24);
    b.asm.sw(reg::T7, reg::T3, 28);
    b.asm.sw(reg::S1, reg::T3, 32); // trigger_cid = CALL
    b.asm.sw(reg::S2, reg::T3, 36); // server ptr
    b.asm.lw(reg::T4, reg::S2, 0x08);
    b.asm.lw(reg::T5, reg::S2, 0x14);
    b.asm.nop();
    b.asm.sw(reg::T4, reg::T3, 40);
    b.asm.sw(reg::T5, reg::T3, 44);

    b.asm.bal(sub_ee_recv);
    b.asm.nop();

    // If `ret_ptr != 0 && receive != 0 && recv_size > 0`, send 2 descriptors:
    // [0] reply payload -> EE `receive` (`cnt`), [1] REND -> EE `ee_recv` (`end | irq`).
    let send_rend_only = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, send_rend_only);
    b.asm.nop();
    b.asm.beq(reg::S3, reg::ZERO, send_rend_only);
    b.asm.nop();
    b.asm.blez(reg::S4, send_rend_only);
    b.asm.nop();

    b.asm.sw(reg::V0, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.sw(reg::S3, reg::ZERO, STATE_SIFCMD_DMA_LIST + 4);
    b.asm.sw(reg::S4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 8);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIFCMD_DMA_LIST + 12);
    b.asm.sw(reg::T3, reg::ZERO, STATE_SIFCMD_DMA_LIST + 16);
    b.asm.sw(reg::T9, reg::ZERO, STATE_SIFCMD_DMA_LIST + 20);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 24);
    b.asm.addiu(reg::T4, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 28);
    b.asm.addiu(reg::A0, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.addiu(reg::A1, reg::ZERO, 2);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();

    b.asm.bind(send_rend_only);
    b.asm.sw(reg::T3, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.sw(reg::T9, reg::ZERO, STATE_SIFCMD_DMA_LIST + 4);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 8);
    b.asm.addiu(reg::T4, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST + 12);
    b.asm.addiu(reg::A0, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();

    // Null or invalid `server` pointer in RPC CALL: send a clean `REND`-only
    // reply with `server = 0` without dereferencing `$s2` or jumping to 0.
    b.asm.bind(call_bad_server);
    b.asm.addiu(reg::T3, reg::ZERO, STATE_SIFCMD_TX_BUF);
    b.asm.addiu(reg::T4, reg::ZERO, 48);
    b.asm.sw(reg::T4, reg::T3, 0);
    b.asm.sw(reg::ZERO, reg::T3, 4);
    b.asm.li32(reg::T4, SIF_CMD_RPC_END);
    b.asm.sw(reg::T4, reg::T3, 8);
    b.asm.sw(reg::ZERO, reg::T3, 12);
    b.asm.lw(reg::T4, reg::S0, 16);
    b.asm.lw(reg::T5, reg::S0, 20);
    b.asm.lw(reg::T6, reg::S0, 24);
    b.asm.lw(reg::T7, reg::S0, 28);
    b.asm.nop();
    b.asm.sw(reg::T4, reg::T3, 16);
    b.asm.sw(reg::T5, reg::T3, 20);
    b.asm.sw(reg::T6, reg::T3, 24);
    b.asm.sw(reg::T7, reg::T3, 28);
    b.asm.sw(reg::S1, reg::T3, 32);
    b.asm.sw(reg::ZERO, reg::T3, 36);
    b.asm.sw(reg::ZERO, reg::T3, 40);
    b.asm.sw(reg::ZERO, reg::T3, 44);
    b.asm.bal(sub_ee_recv);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, send_rend_only);
    b.asm.nop();

    // 8000000Ch OTHER_DATA: DMA `size` (`+40`) bytes from IOP `src` (`+32`) to
    // EE `dest` (`+36`), then send REND.
    b.asm.bind(try_other);
    b.asm.li32(reg::T0, SIF_CMD_RPC_OTHER_DATA);
    b.asm.bne(reg::S1, reg::T0, try_user);
    b.asm.nop();
    b.asm.lw(reg::T4, reg::S0, 32); // src
    b.asm.lw(reg::T5, reg::S0, 36); // dest
    b.asm.lw(reg::T6, reg::S0, 40); // size
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, STATE_SIFCMD_TX_BUF);
    b.asm.addiu(reg::T7, reg::ZERO, 48);
    b.asm.sw(reg::T7, reg::T3, 0);
    b.asm.sw(reg::ZERO, reg::T3, 4);
    b.asm.li32(reg::T7, SIF_CMD_RPC_END);
    b.asm.sw(reg::T7, reg::T3, 8);
    b.asm.sw(reg::ZERO, reg::T3, 12);
    b.asm.lw(reg::T7, reg::S0, 16); // rec_id
    b.asm.lw(reg::T8, reg::S0, 20); // pkt_addr
    b.asm.sw(reg::T7, reg::T3, 16);
    b.asm.sw(reg::T8, reg::T3, 20);
    b.asm.lw(reg::T7, reg::S0, 24); // rpc_id
    b.asm.lw(reg::T8, reg::S0, 28); // receive (client)
    b.asm.sw(reg::T7, reg::T3, 24);
    b.asm.sw(reg::T8, reg::T3, 28);
    b.asm.sw(reg::S1, reg::T3, 32);
    b.asm.bal(sub_ee_recv);
    b.asm.nop();
    b.asm.sw(reg::T4, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.sw(reg::T5, reg::ZERO, STATE_SIFCMD_DMA_LIST + 4);
    b.asm.sw(reg::T6, reg::ZERO, STATE_SIFCMD_DMA_LIST + 8);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_SIFCMD_DMA_LIST + 12);
    b.asm.sw(reg::T3, reg::ZERO, STATE_SIFCMD_DMA_LIST + 16);
    b.asm.sw(reg::T9, reg::ZERO, STATE_SIFCMD_DMA_LIST + 20);
    b.asm.addiu(reg::T7, reg::ZERO, 48);
    b.asm.sw(reg::T7, reg::ZERO, STATE_SIFCMD_DMA_LIST + 24);
    b.asm.addiu(reg::T7, reg::ZERO, (SIF_DMA_INT_O | SIF_DMA_ERT) as i16);
    b.asm.sw(reg::T7, reg::ZERO, STATE_SIFCMD_DMA_LIST + 28);
    b.asm.addiu(reg::A0, reg::ZERO, STATE_SIFCMD_DMA_LIST);
    b.asm.addiu(reg::A1, reg::ZERO, 2);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();

    // User/system command handlers: check caller-registered command buffer
    // (`08h`/`09h`) first, then fall back to `STATE_SIF_USR_CMDS`.
    b.asm.bind(try_user);
    let usr_try_sys = b.asm.new_label();
    let usr_try_table = b.asm.new_label();
    let usr_invoke = b.asm.new_label();
    b.asm.bltz(reg::S1, usr_try_sys);
    b.asm.nop();
    b.la_reloc(reg::T0, lbl_usr_cmd_buf);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.lw(reg::T2, reg::T0, 4);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, usr_try_table);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::S1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, usr_try_table);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::S1, 3);
    b.asm.addu(reg::T1, reg::T1, reg::T3);
    b.asm.lw(reg::T3, reg::T1, 0); // fn
    b.asm.lw(reg::A1, reg::T1, 4); // arg
    b.asm.nop();
    b.asm.bne(reg::T3, reg::ZERO, usr_invoke);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, usr_try_table);
    b.asm.nop();

    b.asm.bind(usr_try_sys);
    b.la_reloc(reg::T0, lbl_sys_cmd_buf);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.lw(reg::T2, reg::T0, 4);
    b.asm.li32(reg::T4, 0x7FFF_FFFF);
    b.asm.and(reg::T4, reg::S1, reg::T4);
    b.asm.beq(reg::T1, reg::ZERO, usr_try_table);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::T4, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, usr_try_table);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::T4, 3);
    b.asm.addu(reg::T1, reg::T1, reg::T3);
    b.asm.lw(reg::T3, reg::T1, 0); // fn
    b.asm.lw(reg::A1, reg::T1, 4); // arg
    b.asm.nop();
    b.asm.bne(reg::T3, reg::ZERO, usr_invoke);
    b.asm.nop();

    b.asm.bind(usr_try_table);
    b.asm.addiu(reg::T0, reg::ZERO, STATE_SIF_USR_CMDS);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_SIF_USR_CMDS + 192);
    let usr_loop = b.asm.here();
    let usr_next = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, disp_done);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, 0);
    b.asm.lw(reg::T3, reg::T0, 4);
    b.asm.lw(reg::A1, reg::T0, 8);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, usr_next);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::S1, usr_next);
    b.asm.nop();
    b.asm.bind(usr_invoke);
    b.asm.mov(reg::A0, reg::S0);
    b.asm.lw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, 1);
    b.asm.sw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.jalr(reg::RA, reg::T3);
    b.asm.nop();
    b.asm.lw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.sw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.beq(reg::ZERO, reg::ZERO, disp_done);
    b.asm.nop();
    b.asm.bind(usr_next);
    b.asm.addiu(reg::T0, reg::T0, 12);
    b.asm.beq(reg::ZERO, reg::ZERO, usr_loop);
    b.asm.nop();

    b.asm.bind(disp_done);
    let no_sif1_cb = b.asm.new_label();
    b.asm.lw(reg::T0, reg::ZERO, STATE_SIF1_USER_CB_FN);
    b.asm.lw(reg::A0, reg::ZERO, STATE_SIF1_USER_CB_ARG);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, no_sif1_cb);
    b.asm.nop();
    b.asm.lw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, 1);
    b.asm.sw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.jalr(reg::RA, reg::T0);
    b.asm.nop();
    b.asm.lw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.sw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.bind(no_sif1_cb);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::S4, reg::SP, 32);
    b.asm.lw(reg::RA, reg::SP, 36);
    b.asm.addiu(reg::SP, reg::SP, 192);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper: load EE SIF0 receive address into `$t9` (fallback `MSCOM`).
    b.asm.bind(sub_ee_recv);
    b.asm.lw(reg::T9, reg::ZERO, STATE_SIF_EE_RECV);
    b.asm.nop();
    let er_ok = b.asm.new_label();
    b.asm.bne(reg::T9, reg::ZERO, er_ok);
    b.asm.nop();
    b.asm.li32(reg::T8, IOP_SIF_MSCOM);
    b.asm.lw(reg::T9, reg::T8, 0);
    b.asm.nop();
    b.asm.bind(er_ok);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Module-private command buffer descriptors `{ ptr, len }` for `08h`/`09h`.
    b.asm.bind(lbl_usr_cmd_buf);
    b.asm.emit(0);
    b.asm.emit(0);
    b.asm.bind(lbl_sys_cmd_buf);
    b.asm.emit(0);
    b.asm.emit(0);

    b.finish_elf(lbl_start)
}

/// Builds the `LOADFILE` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP LOADFILE").
///
/// Runs as a real priority-8 threaded SIF RPC server (`80000006h`) via
/// `THREADMAN` (`thbase`) + `SIFCMD` (`sceSifSetRpcQueue`/`sceSifRegisterRpc`/
/// `sceSifRpcLoop`) so every loaded `.irx` module `_start` executes on a real
/// priority-8 thread.
///
/// Supported RPC functions:
/// - `fno == 00h` (`SifLoadModule`): accepts 512-byte packet (`arglen` at +0,
///   `path` at +8, `args` at +0x104) or short path at +0; invokes `MODLOAD 07h`.
/// - `fno == 01h` (`SifLoadElf`): loads an EE ELF from `cdrom0:` into EE RAM
///   via `CDVDMAN 0Ah`/`06h` + `SIFMAN 07h`, returning `{ entry, gp }` in
///   `buf[0..8]`.
/// - `fno == 02h` (`SifIopSetAddr`): writes `buf[4]` to IOP addr `buf[0]`.
/// - `fno == 03h` (`SifIopGetAddr`): reads IOP addr `buf[0]` into `buf[0]`.
/// - `fno == FFh` (`LF_F_GET_VERSION`): returns 4-byte ASCII `IOPRP` version.
#[must_use]
pub fn build_loadfile_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_server_thread = b.asm.new_label();
    let lbl_rpc = b.asm.new_label();

    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04, 0x05]);
    let imp_alloc = sm_stubs[0];
    let imp_free = sm_stubs[1];
    let ml_stubs = b.emit_import_table(
        EXPORT_NAME_MODLOAD,
        0x0101,
        &[0x07, 0x08, 0x0A, 0x14, 0x15, 0x16, 0x17],
    );
    let imp_load_start = ml_stubs[0];
    let imp_start_mod = ml_stubs[1];
    let imp_load_buf = ml_stubs[2];
    let imp_stop_mod = ml_stubs[3];
    let imp_unload_mod = ml_stubs[4];
    let imp_search_name = ml_stubs[5];
    let imp_search_addr = ml_stubs[6];
    let sc_stubs = b.emit_import_table(EXPORT_NAME_SIFCMD, 0x0101, &[0x11, 0x13, 0x16]);
    let imp_reg_rpc = sc_stubs[0];
    let imp_set_queue = sc_stubs[1];
    let imp_rpc_loop = sc_stubs[2];
    let th_stubs = b.emit_import_table(EXPORT_NAME_THBASE, 0x0101, &[0x04, 0x06, 0x0E, 0x14]);
    let imp_create_th = th_stubs[0];
    let imp_start_th = th_stubs[1];
    let imp_change_prio = th_stubs[2];
    let imp_get_tid = th_stubs[3];
    let cd_stubs = b.emit_import_table(EXPORT_NAME_CDVDMAN, 0x0101, &[0x06, 0x0A]);
    let imp_cd_read = cd_stubs[0];
    let imp_cd_search = cd_stubs[1];
    let sf_stubs = b.emit_import_table(EXPORT_NAME_SIFMAN, 0x0101, &[0x07]);
    let imp_sif_set_dma = sf_stubs[0];
    let sub_yield_after_start = b.asm.new_label();

    // 00h _start: spawn the priority-8 LOADFILE RPC server thread (16 KB stack)
    // and start it immediately so it registers `80000006h` and sleeps in
    // `sceSifRpcLoop` before `_start` returns. Keeping `LOADFILE` at priority 8
    // ensures loaded module `_start` routines run atomically without being
    // preempted by lower-priority worker threads they spawn (e.g. `INET.IRX`),
    // while `sub_yield_after_start` briefly lowers `LOADFILE` to priority 88
    // after `StartModule` returns so newly spawned RPC server threads at
    // priorities `9..=87` register before `REND` reaches the EE.
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::RA, reg::SP, 24);
    b.asm.li32(reg::T0, 0x0200_0000); // TH_C
    b.asm.sw(reg::T0, reg::SP, 0); // attr
    b.asm.sw(reg::ZERO, reg::SP, 4); // option
    b.la_reloc(reg::T0, lbl_server_thread);
    b.asm.sw(reg::T0, reg::SP, 8); // entry
    b.asm.li32(reg::T0, 0x4000); // 16 KB stack
    b.asm.sw(reg::T0, reg::SP, 12); // stacksize
    b.asm.addiu(reg::T0, reg::ZERO, 8); // priority 8
    b.asm.sw(reg::T0, reg::SP, 16); // priority
    b.asm.mov(reg::A0, reg::SP);
    b.jal_reloc(imp_create_th);
    b.asm.nop();
    let lf_start_done = b.asm.new_label();
    b.asm.blez(reg::V0, lf_start_done);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::V0);
    b.asm.mov(reg::A1, reg::ZERO);
    b.jal_reloc(imp_start_th);
    b.asm.nop();
    b.asm.bind(lf_start_done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 24);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Priority-88 RPC server thread: allocates 1024 B (`qd` at +0, `sd` at +64,
    // 768-byte RPC buffer at +256), binds queue to own TID, registers
    // `80000006h`, and enters `sceSifRpcLoop`.
    b.asm.bind(lbl_server_thread);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.addiu(reg::A1, reg::ZERO, 1024);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    let lf_th_fail = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, lf_th_fail);
    b.asm.nop();
    b.asm.mov(reg::S0, reg::V0); // qd = S0, sd = S0 + 64, buff = S0 + 256
    b.jal_reloc(imp_get_tid);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S0); // qd
    b.asm.mov(reg::A1, reg::V0); // thread_id
    b.jal_reloc(imp_set_queue);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::S0, 64); // sd
    b.asm.li32(reg::A1, SID_LOADFILE);
    b.la_reloc(reg::A2, lbl_rpc);
    b.asm.addiu(reg::A3, reg::S0, 256); // buff
    b.asm.sw(reg::ZERO, reg::SP, 16); // cfunc
    b.asm.sw(reg::ZERO, reg::SP, 20); // cbuf
    b.asm.sw(reg::S0, reg::SP, 24); // qd
    b.jal_reloc(imp_reg_rpc);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S0);
    b.jal_reloc(imp_rpc_loop);
    b.asm.nop();
    b.asm.bind(lf_th_fail);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // RPC handler: `$a0 = fno, $a1 = buf, $a2 = len`.
    b.asm.bind(lbl_rpc);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::S5, reg::SP, 20);
    b.asm.sw(reg::S6, reg::SP, 24);
    b.asm.sw(reg::S7, reg::SP, 28);
    b.asm.sw(reg::RA, reg::SP, 32);
    b.asm.mov(reg::S0, reg::A1); // buf

    let try_f1 = b.asm.new_label();
    let try_f2 = b.asm.new_label();
    let try_f3 = b.asm.new_label();
    let f_err = b.asm.new_label();
    let f_ret = b.asm.new_label();

    // 00h SifLoadModule: accepts observed 512-byte module-load RPC packets
    // (`arglen` at +0, `path` at +8, `args` at +0x104) when `len >= 260`, or
    // legacy short path at `buf+0` for minimal unit tests.
    b.asm.bne(reg::A0, reg::ZERO, try_f1);
    b.asm.nop();
    let f0_short = b.asm.new_label();
    let f0_call = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A2, 260);
    b.asm.bne(reg::T0, reg::ZERO, f0_short);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::S0, 8); // path at +8
    b.asm.lw(reg::A1, reg::S0, 0); // arglen at +0
    b.asm.addiu(reg::A2, reg::S0, 0x104); // args at +0x104
    b.asm.addiu(reg::A3, reg::S0, 4); // result_ptr at +4
    b.asm.beq(reg::ZERO, reg::ZERO, f0_call);
    b.asm.nop();
    b.asm.bind(f0_short);
    b.asm.mov(reg::A0, reg::S0);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.mov(reg::A2, reg::ZERO);
    b.asm.addiu(reg::A3, reg::S0, 4);
    b.asm.bind(f0_call);
    b.jal_reloc(imp_load_start);
    b.asm.nop();
    b.asm.mov(reg::S1, reg::V0);
    let f0_no_yield = b.asm.new_label();
    b.asm.blez(reg::S1, f0_no_yield);
    b.asm.nop();
    b.asm.bal(sub_yield_after_start);
    b.asm.nop();
    b.asm.bind(f0_no_yield);
    b.asm.sw(reg::S1, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    // 01h SifLoadElf: loads an EE ELF32 from `cdrom0:` into EE main RAM via
    // `CDVDMAN 0Ah`/`06h` + `SIFMAN 07h` using a temporary 12 KB IOP buffer,
    // returning `{ entry (+0), gp (+4) }` in `buf`.
    b.asm.bind(try_f1);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.bne(reg::A0, reg::T0, try_f2);
    b.asm.nop();
    // Path at `buf+8` if `len >= 260`, else `buf+0`.
    let f1_short = b.asm.new_label();
    let f1_have_path = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A2, 260);
    b.asm.bne(reg::T0, reg::ZERO, f1_short);
    b.asm.nop();
    b.asm.addiu(reg::S2, reg::S0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, f1_have_path);
    b.asm.nop();
    b.asm.bind(f1_short);
    b.asm.mov(reg::S2, reg::S0);
    b.asm.bind(f1_have_path);

    // Allocate 12 KB (`0x3000`) temporary workspace:
    //   +0x0000..+0x0200 (512 B):  copied Phdrs (up to 16 x 32 B)
    //   +0x0200..+0x1200 (4096 B): 2-sector CD read buffer
    //   +0x1200..+0x1A00 (2048 B): 16-byte-aligned DMA staging buffer
    //   +0x1A00..+0x2200 (2048 B): zero buffer for BSS
    //   +0x2200..+0x2210 (16 B):   SifDmaTransfer
    //   +0x2210..+0x2230 (32 B):   sceCdlFILE
    //   +0x2230..+0x2260 (48 B):   scalars (entry, gp, phnum, file_lsn, file_secs, phentsize,
    //                              seg_poff, seg_dst, seg_filesz, seg_memsz, seg_done, ph_idx)
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.li32(reg::A1, 0x3000);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    let f1_fail_no_free = b.asm.new_label();
    let f1_fail = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, f1_fail_no_free);
    b.asm.nop();
    b.asm.mov(reg::S1, reg::V0);

    // Zero the 2048-byte BSS zero buffer (`S1 + 0x1A00..+0x2200`).
    b.asm.addiu(reg::T0, reg::S1, 0x1A00);
    b.asm.addiu(reg::T1, reg::S1, 0x2200);
    let f1_zloop = b.asm.here();
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.bne(reg::T0, reg::T1, f1_zloop);
    b.asm.sw(reg::ZERO, reg::T0, -4);

    // Locate ELF file via `CDVDMAN 0Ah`.
    b.asm.addiu(reg::A0, reg::S1, 0x2210);
    b.asm.mov(reg::A1, reg::S2);
    b.jal_reloc(imp_cd_search);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, f1_fail);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S1, 0x2210); // file_lsn
    b.asm.lw(reg::T1, reg::S1, 0x2214); // file_size
    b.asm.nop();
    b.asm.sltiu(reg::T2, reg::T1, 52);
    b.asm.bne(reg::T2, reg::ZERO, f1_fail);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::T1, 2047);
    b.asm.srl(reg::T1, reg::T1, 11); // file_sectors
    b.asm.sw(reg::T0, reg::S1, 0x223C); // file_lsn
    b.asm.sw(reg::T1, reg::S1, 0x2240); // file_sectors

    // Read ELF header sector 0 into `S1 + 0x0200`.
    b.asm.mov(reg::A0, reg::T0);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.asm.addiu(reg::A2, reg::S1, 0x0200);
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(imp_cd_read);
    b.asm.nop();

    // Validate `\x7FELF` magic and capture `e_entry`, `e_phoff`, `e_phentsize`, `e_phnum`.
    b.asm.addiu(reg::T0, reg::S1, 0x0200);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 0x464C_457F);
    b.asm.bne(reg::T1, reg::T2, f1_fail);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::T0, 24); // e_entry
    b.asm.lw(reg::T2, reg::T0, 28); // e_phoff
    b.asm.lhu(reg::T3, reg::T0, 42); // e_phentsize
    b.asm.lhu(reg::T4, reg::T0, 44); // e_phnum
    b.asm.nop();
    b.asm.sw(reg::T1, reg::S1, 0x2230); // e_entry
    b.asm.sw(reg::ZERO, reg::S1, 0x2234); // elf_gp = 0
    b.asm.sltiu(reg::T5, reg::T4, 17);
    let f1_ph_ok = b.asm.new_label();
    b.asm.bne(reg::T5, reg::ZERO, f1_ph_ok);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::ZERO, 16);
    b.asm.bind(f1_ph_ok);
    b.asm.sw(reg::T4, reg::S1, 0x2238); // e_phnum
    b.asm.sw(reg::T3, reg::S1, 0x2244); // e_phentsize

    // Copy `e_phnum * e_phentsize` bytes (clamped to <= 512) from `sec0 + e_phoff` to `S1 + 0`.
    b.asm.addu(reg::T5, reg::T0, reg::T2); // src
    b.asm.mov(reg::T6, reg::S1); // dst
    b.asm.mov(reg::T7, reg::ZERO); // total = 0
    let f1_mul_loop = b.asm.here();
    let f1_mul_done = b.asm.new_label();
    b.asm.beq(reg::T4, reg::ZERO, f1_mul_done);
    b.asm.nop();
    b.asm.addu(reg::T7, reg::T7, reg::T3);
    b.asm.addiu(reg::T4, reg::T4, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, f1_mul_loop);
    b.asm.nop();
    b.asm.bind(f1_mul_done);
    b.asm.sltiu(reg::T8, reg::T7, 513);
    let f1_phsz_ok = b.asm.new_label();
    b.asm.bne(reg::T8, reg::ZERO, f1_phsz_ok);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::ZERO, 512);
    b.asm.bind(f1_phsz_ok);
    let f1_phcp = b.asm.here();
    let f1_phcp_done = b.asm.new_label();
    b.asm.blez(reg::T7, f1_phcp_done);
    b.asm.nop();
    b.asm.lbu(reg::T8, reg::T5, 0);
    b.asm.addiu(reg::T5, reg::T5, 1);
    b.asm.sb(reg::T8, reg::T6, 0);
    b.asm.addiu(reg::T6, reg::T6, 1);
    b.asm.addiu(reg::T7, reg::T7, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, f1_phcp);
    b.asm.nop();
    b.asm.bind(f1_phcp_done);

    // Scan copied Phdrs for optional `PT_MIPS_REGINFO` (`0x7000_0000`) to capture `gp`.
    b.asm.lw(reg::T4, reg::S1, 0x2238); // e_phnum
    b.asm.lw(reg::T3, reg::S1, 0x2244); // e_phentsize
    b.asm.mov(reg::T5, reg::S1); // ph cursor
    let f1_ri_loop = b.asm.here();
    let f1_ri_done = b.asm.new_label();
    let f1_ri_next = b.asm.new_label();
    b.asm.blez(reg::T4, f1_ri_done);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::T5, 0);
    b.asm.li32(reg::T7, 0x7000_0000);
    b.asm.bne(reg::T6, reg::T7, f1_ri_next);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::T5, 4); // p_offset
    b.asm.nop();
    b.asm.sltiu(reg::T7, reg::T6, 2024);
    b.asm.beq(reg::T7, reg::ZERO, f1_ri_next);
    b.asm.nop();
    b.asm.addu(reg::T6, reg::T0, reg::T6); // sec0 + p_offset
    b.asm.lw(reg::T7, reg::T6, 20); // ri_gp_value
    b.asm.nop();
    b.asm.sw(reg::T7, reg::S1, 0x2234);
    b.asm.bind(f1_ri_next);
    b.asm.addu(reg::T5, reg::T5, reg::T3);
    b.asm.addiu(reg::T4, reg::T4, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, f1_ri_loop);
    b.asm.nop();
    b.asm.bind(f1_ri_done);

    // Load every `PT_LOAD` segment (`p_type == 1`) into EE RAM via `CDVDMAN 06h` + `SIFMAN 07h`.
    b.asm.sw(reg::ZERO, reg::S1, 0x225C); // ph_idx = 0
    b.asm.mov(reg::S2, reg::S1); // S2 = ph_ptr
    let f1_seg_loop = b.asm.here();
    let f1_seg_done = b.asm.new_label();
    let f1_seg_next = b.asm.new_label();
    b.asm.lw(reg::T0, reg::S1, 0x225C); // ph_idx
    b.asm.lw(reg::T1, reg::S1, 0x2238); // e_phnum
    b.asm.nop();
    b.asm.sltu(reg::T2, reg::T0, reg::T1);
    b.asm.beq(reg::T2, reg::ZERO, f1_seg_done);
    b.asm.nop();

    b.asm.lw(reg::T0, reg::S2, 0); // p_type
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.bne(reg::T0, reg::T1, f1_seg_next);
    b.asm.nop();

    b.asm.lw(reg::S3, reg::S2, 4); // S3 = p_offset
    b.asm.lw(reg::T0, reg::S2, 8); // p_vaddr
    b.asm.lw(reg::S5, reg::S2, 16); // S5 = p_filesz
    b.asm.lw(reg::S6, reg::S2, 20); // S6 = p_memsz
    b.asm.li32(reg::T1, 0x01FF_FFFF); // fills load-delay slot
    b.asm.and(reg::S4, reg::T0, reg::T1); // S4 = dst (EE phys RAM)
    b.asm.mov(reg::S7, reg::ZERO); // S7 = done

    // Stream `p_filesz` in <= 2048-byte chunks.
    let f1_copy_loop = b.asm.here();
    let f1_bss_start = b.asm.new_label();
    b.asm.sltu(reg::T0, reg::S7, reg::S5);
    b.asm.beq(reg::T0, reg::ZERO, f1_bss_start);
    b.asm.nop();
    b.asm.subu(reg::T0, reg::S5, reg::S7); // rem
    b.asm.sltiu(reg::T1, reg::T0, 2049);
    let f1_take_ok = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, f1_take_ok);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 2048);
    b.asm.bind(f1_take_ok);
    b.asm.sw(reg::T0, reg::S1, 0x2248); // save take

    // cur_off = p_offset + done; sec = cur_off >> 11; sec_off = cur_off & 2047
    b.asm.addu(reg::T1, reg::S3, reg::S7);
    b.asm.srl(reg::T2, reg::T1, 11); // sec
    b.asm.andi(reg::T3, reg::T1, 2047); // sec_off
    b.asm.sw(reg::T3, reg::S1, 0x224C); // save sec_off
    b.asm.addiu(reg::A1, reg::ZERO, 1); // n_sec = 1
    b.asm.addu(reg::T4, reg::T3, reg::T0); // sec_off + take
    b.asm.sltiu(reg::T5, reg::T4, 2049);
    let f1_one_sec = b.asm.new_label();
    b.asm.bne(reg::T5, reg::ZERO, f1_one_sec);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T2, 1); // sec + 1
    b.asm.lw(reg::T5, reg::S1, 0x2240); // file_sectors
    b.asm.nop();
    b.asm.sltu(reg::T6, reg::T4, reg::T5);
    b.asm.beq(reg::T6, reg::ZERO, f1_one_sec);
    b.asm.nop();
    b.asm.addiu(reg::A1, reg::ZERO, 2); // n_sec = 2
    b.asm.bind(f1_one_sec);

    b.asm.lw(reg::T4, reg::S1, 0x223C); // file_lsn
    b.asm.nop();
    b.asm.addu(reg::A0, reg::T4, reg::T2); // lsn + sec
    b.asm.addiu(reg::A2, reg::S1, 0x0200); // read buf
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(imp_cd_read);
    b.asm.nop();

    // Copy `take` bytes from `S1 + 0x0200 + sec_off` to `S1 + 0x1200`.
    b.asm.lw(reg::T0, reg::S1, 0x2248); // take
    b.asm.lw(reg::T3, reg::S1, 0x224C); // sec_off
    b.asm.addiu(reg::T1, reg::S1, 0x0200);
    b.asm.addu(reg::T1, reg::T1, reg::T3); // src
    b.asm.addiu(reg::T2, reg::S1, 0x1200); // dst
    b.asm.mov(reg::T4, reg::T0); // count
    let f1_cp = b.asm.here();
    let f1_cp_done = b.asm.new_label();
    b.asm.blez(reg::T4, f1_cp_done);
    b.asm.nop();
    b.asm.lbu(reg::T5, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.sb(reg::T5, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.addiu(reg::T4, reg::T4, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, f1_cp);
    b.asm.nop();
    b.asm.bind(f1_cp_done);

    // Zero any tail bytes up to 16-byte alignment (`dma_size = (take + 15) & !15`).
    b.asm.addiu(reg::T4, reg::T0, 15);
    b.asm.addiu(reg::T5, reg::ZERO, -16);
    b.asm.and(reg::T4, reg::T4, reg::T5); // dma_size
    b.asm.subu(reg::T5, reg::T4, reg::T0); // pad_bytes
    let f1_pad = b.asm.here();
    let f1_pad_done = b.asm.new_label();
    b.asm.blez(reg::T5, f1_pad_done);
    b.asm.nop();
    b.asm.sb(reg::ZERO, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, f1_pad);
    b.asm.nop();
    b.asm.bind(f1_pad_done);

    // DMA `S1 + 0x1200` -> EE `S4 + S7` (`attr = 0` = cnt tag).
    b.asm.addiu(reg::T1, reg::S1, 0x1200);
    b.asm.addu(reg::T2, reg::S4, reg::S7);
    b.asm.sw(reg::T1, reg::S1, 0x2200);
    b.asm.sw(reg::T2, reg::S1, 0x2204);
    b.asm.sw(reg::T4, reg::S1, 0x2208);
    b.asm.sw(reg::ZERO, reg::S1, 0x220C);
    b.asm.addiu(reg::A0, reg::S1, 0x2200);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);

    b.asm.lw(reg::T0, reg::S1, 0x2248); // take
    b.asm.nop();
    b.asm.addu(reg::S7, reg::S7, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, f1_copy_loop);
    b.asm.nop();

    // Zero any remaining BSS bytes `[align16(p_filesz), p_memsz)` in EE RAM.
    b.asm.bind(f1_bss_start);
    b.asm.addiu(reg::S7, reg::S5, 15);
    b.asm.addiu(reg::T0, reg::ZERO, -16);
    b.asm.and(reg::S7, reg::S7, reg::T0);
    let f1_bss_loop = b.asm.here();
    b.asm.sltu(reg::T0, reg::S7, reg::S6);
    b.asm.beq(reg::T0, reg::ZERO, f1_seg_next);
    b.asm.nop();
    b.asm.subu(reg::T0, reg::S6, reg::S7);
    b.asm.sltiu(reg::T1, reg::T0, 2049);
    let f1_btake_ok = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, f1_btake_ok);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 2048);
    b.asm.bind(f1_btake_ok);
    b.asm.addiu(reg::T0, reg::T0, 15);
    b.asm.addiu(reg::T1, reg::ZERO, -16);
    b.asm.and(reg::T0, reg::T0, reg::T1); // dma_size
    b.asm.sw(reg::T0, reg::S1, 0x2248);
    b.asm.addiu(reg::T1, reg::S1, 0x1A00); // zero buffer
    b.asm.addu(reg::T2, reg::S4, reg::S7);
    b.asm.sw(reg::T1, reg::S1, 0x2200);
    b.asm.sw(reg::T2, reg::S1, 0x2204);
    b.asm.sw(reg::T0, reg::S1, 0x2208);
    b.asm.sw(reg::ZERO, reg::S1, 0x220C);
    b.asm.addiu(reg::A0, reg::S1, 0x2200);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.lw(reg::T0, reg::S1, 0x2248);
    b.asm.nop();
    b.asm.addu(reg::S7, reg::S7, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, f1_bss_loop);
    b.asm.nop();

    b.asm.bind(f1_seg_next);
    b.asm.lw(reg::T0, reg::S1, 0x225C);
    b.asm.lw(reg::T1, reg::S1, 0x2244); // e_phentsize
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::S1, 0x225C);
    b.asm.addu(reg::S2, reg::S2, reg::T1);
    b.asm.beq(reg::ZERO, reg::ZERO, f1_seg_loop);
    b.asm.nop();

    b.asm.bind(f1_seg_done);
    b.asm.lw(reg::T0, reg::S1, 0x2230); // e_entry
    b.asm.lw(reg::T1, reg::S1, 0x2234); // elf_gp
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S0, 0);
    b.asm.sw(reg::T1, reg::S0, 4);
    b.asm.sw(reg::ZERO, reg::S0, 8);
    b.asm.sw(reg::ZERO, reg::S0, 12);
    b.asm.mov(reg::A0, reg::S1);
    b.jal_reloc(imp_free);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    b.asm.bind(f1_fail);
    b.asm.mov(reg::A0, reg::S1);
    b.jal_reloc(imp_free);
    b.asm.nop();
    b.asm.bind(f1_fail_no_free);
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.sw(reg::ZERO, reg::S0, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    // 02h SifIopSetAddr: `*(u32*)buf[0] = buf[4]`.
    b.asm.bind(try_f2);
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.bne(reg::A0, reg::T0, try_f3);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S0, 0);
    b.asm.lw(reg::T2, reg::S0, 4);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::T1, 0);
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    // 03h SifIopGetAddr: `buf[0] = *(u32*)buf[0]`.
    b.asm.bind(try_f3);
    b.asm.addiu(reg::T0, reg::ZERO, 3);
    let try_f6 = b.asm.new_label();
    let try_fff = b.asm.new_label();
    b.asm.bne(reg::A0, reg::T0, try_f6);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S0, 0);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T1, 0);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    // 06h SifLoadModuleBuffer: `{ iop_buf (+0), arglen (+4), ..., args (+0x104) }`.
    // Calls `MODLOAD 0Ah` (`LoadModuleBuffer`) + `MODLOAD 08h` (`StartModule`)
    // and returns `{ mod_id (+0), start_ret (+4) }`.
    b.asm.bind(try_f6);
    b.asm.addiu(reg::T0, reg::ZERO, 6);
    let try_f7 = b.asm.new_label();
    let try_f8 = b.asm.new_label();
    let try_f9 = b.asm.new_label();
    let try_fa = b.asm.new_label();
    b.asm.bne(reg::A0, reg::T0, try_f7);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S0, 0); // iop_buf_ptr
    b.asm.nop();
    b.jal_reloc(imp_load_buf);
    b.asm.nop();
    let f6_bad = b.asm.new_label();
    b.asm.blez(reg::V0, f6_bad);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::V0); // mod_id
    b.asm.mov(reg::A1, reg::ZERO); // name = NULL
    b.asm.lw(reg::A2, reg::S0, 4); // arglen
    b.asm.addiu(reg::A3, reg::S0, 0x104); // args
    b.jal_reloc(imp_start_mod);
    b.asm.nop();
    b.asm.mov(reg::S1, reg::V0); // mod_id
    b.asm.mov(reg::S2, reg::V1); // start_ret
    let f6_no_yield = b.asm.new_label();
    b.asm.blez(reg::S1, f6_no_yield);
    b.asm.nop();
    b.asm.bal(sub_yield_after_start);
    b.asm.nop();
    b.asm.bind(f6_no_yield);
    b.asm.sw(reg::S1, reg::S0, 0); // mod_id
    b.asm.sw(reg::S2, reg::S0, 4); // start_ret
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();
    b.asm.bind(f6_bad);
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.sw(reg::ZERO, reg::S0, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    // 07h SifStopModule: `{ mod_id (+0), arglen (+4), ..., args (+0x104) }`.
    // Observed in Final Fantasy XII (`send=512`, `recv_size=8`). Returns
    // `{ mod_id_or_err (+0), stop_ret (+4) }`.
    b.asm.bind(try_f7);
    b.asm.addiu(reg::T0, reg::ZERO, 7);
    b.asm.bne(reg::A0, reg::T0, try_f8);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S0, 0); // mod_id
    b.asm.lw(reg::A1, reg::S0, 4); // arglen
    b.asm.addiu(reg::A2, reg::S0, 0x104); // args
    b.asm.addiu(reg::A3, reg::S0, 4); // result_ptr
    b.jal_reloc(imp_stop_mod);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.sw(reg::V1, reg::S0, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    // 08h SifUnloadModule: `{ mod_id (+0) }` -> `MODLOAD 15h`, returns `mod_id` or `-202`.
    b.asm.bind(try_f8);
    b.asm.addiu(reg::T0, reg::ZERO, 8);
    b.asm.bne(reg::A0, reg::T0, try_f9);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_unload_mod);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    // 09h SifSearchModuleByName: observed in SSX 3, Killzone, and NFS:MW
    // (`send=512`, `recv_size=4`, NUL-terminated name at `buf+8`; shorter unit
    // test buffers `< 260` read name from `buf+0`). Returns positive module ID
    // or `-202` (`KE_UNKNOWN_MODULE`).
    b.asm.bind(try_f9);
    b.asm.addiu(reg::T0, reg::ZERO, 9);
    b.asm.bne(reg::A0, reg::T0, try_fa);
    b.asm.nop();
    let f9_short = b.asm.new_label();
    let f9_call = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A2, 260);
    b.asm.bne(reg::T0, reg::ZERO, f9_short);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::S0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, f9_call);
    b.asm.nop();
    b.asm.bind(f9_short);
    b.asm.mov(reg::A0, reg::S0);
    b.asm.bind(f9_call);
    b.jal_reloc(imp_search_name);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    // 0Ah SifSearchModuleByAddress: `{ addr (+0) }` -> `MODLOAD 17h`.
    b.asm.bind(try_fa);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0A);
    b.asm.bne(reg::A0, reg::T0, try_fff);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_search_addr);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    // FFh LF_F_GET_VERSION: return 4-byte ASCII version word (cold-boot default
    // "...." accepted as the unversioned `rom0:LOADFILE` match by EE clients).
    b.asm.bind(try_fff);
    b.asm.addiu(reg::T0, reg::ZERO, 0xFF);
    b.asm.bne(reg::A0, reg::T0, f_err);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::ZERO, STATE_IOP_RP_VERSION);
    b.asm.nop();
    let fff_have_ver = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, fff_have_ver);
    b.asm.nop();
    b.asm.li32(reg::T1, u32::from_le_bytes(*b"...."));
    b.asm.bind(fff_have_ver);
    b.asm.sw(reg::T1, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, f_ret);
    b.asm.nop();

    b.asm.bind(f_err);
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.sw(reg::T0, reg::S0, 0);

    b.asm.bind(f_ret);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::S5, reg::SP, 20);
    b.asm.lw(reg::S6, reg::SP, 24);
    b.asm.lw(reg::S7, reg::SP, 28);
    b.asm.lw(reg::RA, reg::SP, 32);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper: temporarily lower `LOADFILE` priority to `88` so ready module
    // threads (`9..=87`) can initialize and register RPC servers, then restore
    // priority `8` before returning `REND` to the EE.
    b.asm.bind(sub_yield_after_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.addiu(reg::A1, reg::ZERO, 88);
    b.jal_reloc(imp_change_prio);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.addiu(reg::A1, reg::ZERO, 8);
    b.jal_reloc(imp_change_prio);
    b.asm.nop();
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `UDNL` (`rom0:UDNL`) relocatable ELF32 IRX (`ps2tek`, "BIOS IOP
/// REBOOT", "BIOS IOP IOPBOOT").
///
/// Executed at the end of `IOPBTCON2` (boot mode 4): parses image path tokens
/// from `STATE_REBOOT_CMD` (`0x0800..0x0880`), loads up to 4 `IOPRP*.IMG`
/// images into high IOP RAM via `SYSMEM` last-fit (`mode = 1`) and `CDVDMAN`
/// `0Ah`/`06h`, locates each image's `"RESET"`/`"ROMDIR"` directory table,
/// records `{ buf_ptr, size, romdir_ptr, 0 }` at `STATE_UDNL_IMG_TABLE`
/// (`0x0888..0x08C8`) and count at `STATE_UDNL_IMG_COUNT` (`0x0884`), then
/// jumps back to KSEG1 ROM `IOPBOOT` with `$a1 = 2` (overlay boot).
#[must_use]
pub fn build_udnl_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let sub_find_rom0 = b.asm.new_label();

    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04, 0x05]);
    let imp_alloc = sm_stubs[0];
    let imp_free = sm_stubs[1];
    let cd_stubs = b.emit_import_table(EXPORT_NAME_CDVDMAN, 0x0101, &[0x06, 0x0A]);
    let imp_cd_read = cd_stubs[0];
    let imp_cd_search = cd_stubs[1];

    let str_iopboot = b.asm.here();
    b.asm.emit_bytes_padded(b"IOPBOOT\0");

    // Stack frame (144 bytes):
    //   SP+0..+64:  current token string (NUL-terminated)
    //   SP+64..+96: sceCdlFILE struct (+0 lsn, +4 size)
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -144);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_UDNL_IMG_COUNT);
    b.asm.addiu(reg::S0, reg::ZERO, STATE_REBOOT_CMD); // command cursor

    let udnl_boot = b.asm.new_label();
    let tok_loop = b.asm.here();
    // Stop if 4 overlay images are already loaded.
    b.asm.lw(reg::T0, reg::ZERO, STATE_UDNL_IMG_COUNT);
    b.asm.nop();
    b.asm.sltiu(reg::T1, reg::T0, 4);
    b.asm.beq(reg::T1, reg::ZERO, udnl_boot);
    b.asm.nop();

    // Skip leading ASCII spaces and tabs.
    let skip_ws = b.asm.here();
    let got_tok = b.asm.new_label();
    b.asm.lbu(reg::T0, reg::S0, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, udnl_boot);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b' ' as i16);
    let adv_ws = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, adv_ws);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'\t' as i16);
    b.asm.bne(reg::T0, reg::T1, got_tok);
    b.asm.nop();
    b.asm.bind(adv_ws);
    b.asm.addiu(reg::S0, reg::S0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, skip_ws);
    b.asm.nop();

    // Copy token into `SP+0..+63` until space, tab, or NUL.
    b.asm.bind(got_tok);
    b.asm.mov(reg::T2, reg::SP);
    b.asm.addiu(reg::T3, reg::ZERO, 63);
    let cp_tok = b.asm.here();
    let cp_tok_done = b.asm.new_label();
    b.asm.lbu(reg::T0, reg::S0, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, cp_tok_done);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b' ' as i16);
    b.asm.beq(reg::T0, reg::T1, cp_tok_done);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'\t' as i16);
    b.asm.beq(reg::T0, reg::T1, cp_tok_done);
    b.asm.nop();
    b.asm.addiu(reg::S0, reg::S0, 1);
    b.asm.beq(reg::T3, reg::ZERO, cp_tok);
    b.asm.nop();
    b.asm.sb(reg::T0, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, cp_tok);
    b.asm.nop();
    b.asm.bind(cp_tok_done);
    b.asm.sb(reg::ZERO, reg::T2, 0);

    // Skip flags (`-x`) and `rom0:`/`ROM0:` tokens (`rom0:UDNL`).
    b.asm.lbu(reg::T0, reg::SP, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, tok_loop);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'-' as i16);
    b.asm.beq(reg::T0, reg::T1, tok_loop);
    b.asm.nop();
    let not_rom_prefix = b.asm.new_label();
    b.asm.andi(reg::T0, reg::T0, 0xDF);
    b.asm.addiu(reg::T1, reg::ZERO, b'R' as i16);
    b.asm.bne(reg::T0, reg::T1, not_rom_prefix);
    b.asm.nop();
    b.asm.lbu(reg::T0, reg::SP, 1);
    b.asm.lbu(reg::T2, reg::SP, 2);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T0, 0xDF);
    b.asm.andi(reg::T2, reg::T2, 0xDF);
    b.asm.addiu(reg::T1, reg::ZERO, b'O' as i16);
    b.asm.bne(reg::T0, reg::T1, not_rom_prefix);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'M' as i16);
    b.asm.beq(reg::T2, reg::T1, tok_loop);
    b.asm.nop();
    b.asm.bind(not_rom_prefix);

    // Search for `IOPRP*.IMG` on disc via `CDVDMAN 0Ah`.
    b.asm.addiu(reg::A0, reg::SP, 64);
    b.asm.mov(reg::A1, reg::SP);
    b.jal_reloc(imp_cd_search);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, tok_loop);
    b.asm.nop();

    b.asm.lw(reg::S3, reg::SP, 64); // lsn
    b.asm.lw(reg::S4, reg::SP, 68); // file size
    b.asm.nop();
    b.asm.blez(reg::S4, tok_loop);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S4, 2047);
    b.asm.srl(reg::S5, reg::T0, 11); // sectors
    b.asm.sll(reg::A1, reg::S5, 11); // bytes (sector-aligned)

    // Allocate in high IOP RAM using `SYSMEM 04h` mode 1 (last-fit).
    b.asm.addiu(reg::A0, reg::ZERO, 1);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, tok_loop);
    b.asm.nop();
    b.asm.mov(reg::S1, reg::V0); // buf_ptr

    // Read the entire `IOPRP*.IMG` into high IOP RAM via `CDVDMAN 06h`.
    b.asm.mov(reg::A0, reg::S3);
    b.asm.mov(reg::A1, reg::S5);
    b.asm.mov(reg::A2, reg::S1);
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(imp_cd_read);
    b.asm.nop();

    // Scan 16-byte-aligned offsets in `[buf_ptr, buf_ptr + size - 32]` for the
    // `"RESET\0\0\0\0\0"` + `"ROMDIR\0\0"` ROMDIR table header.
    b.asm.mov(reg::T0, reg::S1);
    b.asm.addu(reg::T1, reg::S1, reg::S4);
    b.asm.addiu(reg::T1, reg::T1, -31); // exclusive bound
    b.asm.li32(reg::T4, u32::from_le_bytes(*b"RESE"));
    b.asm.li32(reg::T5, u32::from_le_bytes(*b"T\0\0\0"));
    b.asm.li32(reg::T6, u32::from_le_bytes(*b"ROMD"));
    b.asm.li32(reg::T7, u32::from_le_bytes(*b"IR\0\0"));
    let rd_scan = b.asm.here();
    let rd_not_found = b.asm.new_label();
    let rd_next = b.asm.new_label();
    let rd_found = b.asm.new_label();
    b.asm.sltu(reg::T2, reg::T0, reg::T1);
    b.asm.beq(reg::T2, reg::ZERO, rd_not_found);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, 0);
    b.asm.lw(reg::T3, reg::T0, 4);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::T4, rd_next);
    b.asm.nop();
    b.asm.bne(reg::T3, reg::T5, rd_next);
    b.asm.nop();
    b.asm.lhu(reg::T2, reg::T0, 8);
    b.asm.lw(reg::T3, reg::T0, 16);
    b.asm.lw(reg::T8, reg::T0, 20);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::ZERO, rd_next);
    b.asm.nop();
    b.asm.bne(reg::T3, reg::T6, rd_next);
    b.asm.nop();
    b.asm.beq(reg::T8, reg::T7, rd_found);
    b.asm.nop();
    b.asm.bind(rd_next);
    b.asm.addiu(reg::T0, reg::T0, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, rd_scan);
    b.asm.nop();

    b.asm.bind(rd_found);
    // Record `{ buf_ptr, size, romdir_ptr, 0 }` at `STATE_UDNL_IMG_TABLE[count]`.
    b.asm.lw(reg::T2, reg::ZERO, STATE_UDNL_IMG_COUNT);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::T2, 4);
    b.asm.addiu(reg::T3, reg::T3, STATE_UDNL_IMG_TABLE);
    b.asm.sw(reg::S1, reg::T3, 0);
    b.asm.sw(reg::S4, reg::T3, 4);
    b.asm.sw(reg::T0, reg::T3, 8);
    b.asm.sw(reg::ZERO, reg::T3, 12);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.sw(reg::T2, reg::ZERO, STATE_UDNL_IMG_COUNT);

    // Scan this `IOPRP*.IMG`'s `ROMDIR` entries (`T0`, table slot `T3`):
    // 1. If the image contains `LOADFILE` or `FILEIO`, `LOADCORE` keeps our
    //    built-in `rom0:` `LOADFILE`/`FILEIO` active, so set
    //    `STATE_REBOOT_RP_VER = "...."` (the unversioned `rom0:` wildcard
    //    accepted by EE `LOADFILE`/`FILEIO` version checks regardless of the
    //    disc's `IOPRP` filename or build tag).
    // 2. If the image contains any on-demand `rom0:` module (`SIO2MAN`,
    //    `PADMAN`, `MCMAN`, `MCSERV`, `LIBSD`, `SDRDRV`), set `flags = 1` at
    //    `STATE_UDNL_IMG_TABLE[idx] + 12` so `LOADCORE` keeps the overlay
    //    available to `MODLOAD` after boot; otherwise `LOADCORE` reclaims the
    //    high-RAM buffer once `IOPBTCONF` finishes.
    b.asm.mov(reg::T2, reg::T0);
    let rd_scan_ent = b.asm.here();
    b.asm.lbu(reg::T4, reg::T2, 0);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, tok_loop);
    b.asm.nop();
    b.asm.lw(reg::T8, reg::T2, 0);
    b.asm.lw(reg::T9, reg::T2, 4);
    b.asm.nop();

    let rd_ent_next = b.asm.new_label();
    let rd_mark_wildcard = b.asm.new_label();
    let rd_mark_keep = b.asm.new_label();

    for (w0, w1, target) in [
        (*b"LOAD", *b"FILE", rd_mark_wildcard),
        (*b"FILE", *b"IO\0\0", rd_mark_wildcard),
        (*b"SIO2", *b"MAN\0", rd_mark_keep),
        (*b"PADM", *b"AN\0\0", rd_mark_keep),
        (*b"MCMA", *b"N\0\0\0", rd_mark_keep),
        (*b"MCSE", *b"RV\0\0", rd_mark_keep),
        (*b"LIBS", *b"D\0\0\0", rd_mark_keep),
        (*b"SDRD", *b"RV\0\0", rd_mark_keep),
    ] {
        let miss = b.asm.new_label();
        b.asm.li32(reg::T4, u32::from_le_bytes(w0));
        b.asm.bne(reg::T8, reg::T4, miss);
        b.asm.nop();
        b.asm.li32(reg::T4, u32::from_le_bytes(w1));
        b.asm.beq(reg::T9, reg::T4, target);
        b.asm.nop();
        b.asm.bind(miss);
    }
    b.asm.beq(reg::ZERO, reg::ZERO, rd_ent_next);
    b.asm.nop();

    b.asm.bind(rd_mark_wildcard);
    // Preserve parsed `1xxx` / `20xx..22xx` version words for early-SDK EE
    // `LOADFILE`/`FILEIO` clients that reject the SDK 2.4+ `"...."` wildcard.
    b.asm.lbu(reg::T4, reg::ZERO, STATE_REBOOT_RP_VER);
    b.asm.lbu(reg::T5, reg::ZERO, STATE_REBOOT_RP_VER + 1);
    b.asm.addiu(reg::T6, reg::ZERO, b'1' as i16);
    b.asm.beq(reg::T4, reg::T6, rd_ent_next);
    b.asm.nop();
    let rd_set_dots = b.asm.new_label();
    b.asm.addiu(reg::T6, reg::ZERO, b'2' as i16);
    b.asm.bne(reg::T4, reg::T6, rd_set_dots);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, -(b'0' as i16));
    b.asm.sltiu(reg::T6, reg::T5, 3); // '0', '1', or '2' -> 20xx..22xx
    b.asm.bne(reg::T6, reg::ZERO, rd_ent_next);
    b.asm.nop();
    b.asm.bind(rd_set_dots);
    b.asm.li32(reg::T5, u32::from_le_bytes(*b"...."));
    b.asm.sw(reg::T5, reg::ZERO, STATE_REBOOT_RP_VER);
    b.asm.beq(reg::ZERO, reg::ZERO, rd_ent_next);
    b.asm.nop();

    b.asm.bind(rd_mark_keep);
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sw(reg::T5, reg::T3, 12);

    b.asm.bind(rd_ent_next);
    b.asm.addiu(reg::T2, reg::T2, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, rd_scan_ent);
    b.asm.nop();

    b.asm.bind(rd_not_found);
    b.asm.mov(reg::A0, reg::S1);
    b.jal_reloc(imp_free);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, tok_loop);
    b.asm.nop();

    // Jump back to KSEG1 ROM `IOPBOOT` with `$a1 = 2` (overlay boot).
    b.asm.bind(udnl_boot);
    b.la_reloc(reg::A0, str_iopboot);
    b.asm.bal(sub_find_rom0);
    b.asm.nop();
    let udnl_halt = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, udnl_halt);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 2);
    b.asm.addiu(reg::A1, reg::ZERO, 2);
    b.asm.addiu(reg::A2, reg::ZERO, STATE_REBOOT_CMD);
    b.asm.mov(reg::A3, reg::ZERO);
    b.asm.jr(reg::V0);
    b.asm.nop();
    b.asm.bind(udnl_halt);
    b.asm.beq(reg::ZERO, reg::ZERO, udnl_halt);
    b.asm.nop();

    b.asm.bind(sub_find_rom0);
    emit_romdir_find_subroutine(&mut b.asm);

    b.finish_elf(lbl_start)
}

/// Builds the `FILEIO` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP FILEIO").
///
/// Registers `80000001h` (File I/O, settled by `ps2autotests` runtime binding
/// and `fno = 3` write calls) and `80000003h` (provisional IOP Heap).
/// **Not known:** exact wire structs for `FILEIO` functions other than `fno = 3`
/// and for `80000003h` IOP Heap (`docs/hw/bios.md`).
#[must_use]
pub fn build_fileio_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_fio_rpc = b.asm.new_label();
    let lbl_heap_rpc = b.asm.new_label();

    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04, 0x05, 0x07, 0x08]);
    let imp_alloc = sm_stubs[0];
    let imp_free = sm_stubs[1];
    let imp_query_max_free = sm_stubs[2];
    let imp_query_total_free = sm_stubs[3];
    let io_stubs = b.emit_import_table(EXPORT_NAME_IOMAN, 0x0101, &[0x04, 0x05, 0x06, 0x07, 0x08]);
    let imp_open = io_stubs[0];
    let imp_close = io_stubs[1];
    let imp_read = io_stubs[2];
    let imp_write = io_stubs[3];
    let imp_lseek = io_stubs[4];
    let sif_stubs = b.emit_import_table(EXPORT_NAME_SIFMAN, 0x0101, &[0x07]);
    let imp_sif_set_dma = sif_stubs[0];
    let sc_stubs = b.emit_import_table(EXPORT_NAME_SIFCMD, 0x0101, &[0x0C, 0x11, 0x17]);
    let imp_send_cmd = sc_stubs[0];
    let imp_reg_rpc = sc_stubs[1];
    let imp_get_other_data = sc_stubs[2];

    // 00h _start: allocate 20480 B (2 servers + 18 KB FILEIO buf w/ 16 KB io_chunk + IOP Heap buf).
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::S0, reg::SP, 32);
    b.asm.sw(reg::RA, reg::SP, 36);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.addiu(reg::A1, reg::ZERO, 20480);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    let done = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, done);
    b.asm.nop();
    b.asm.mov(reg::S0, reg::V0);

    // Server 1: 80000001h (File I/O; struct at +0, 18 KB buff at +256).
    b.asm.mov(reg::A0, reg::S0);
    b.asm.li32(reg::A1, SID_FILEIO_80000001);
    b.la_reloc(reg::A2, lbl_fio_rpc);
    b.asm.addiu(reg::A3, reg::S0, 256);
    b.asm.sw(reg::ZERO, reg::SP, 16);
    b.asm.sw(reg::ZERO, reg::SP, 20);
    b.asm.sw(reg::ZERO, reg::SP, 24);
    b.jal_reloc(imp_reg_rpc);
    b.asm.nop();

    // Server 2: 80000003h (provisional IOP Heap; struct at +18432, buff at +18688).
    b.asm.addiu(reg::A0, reg::S0, 18432);
    b.asm.li32(reg::A1, SID_FILEIO_80000003);
    b.la_reloc(reg::A2, lbl_heap_rpc);
    b.asm.addiu(reg::A3, reg::S0, 18688);
    b.asm.sw(reg::ZERO, reg::SP, 16);
    b.asm.sw(reg::ZERO, reg::SP, 20);
    b.asm.sw(reg::ZERO, reg::SP, 24);
    b.jal_reloc(imp_reg_rpc);
    b.asm.nop();

    b.asm.bind(done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 32);
    b.asm.lw(reg::RA, reg::SP, 36);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // File I/O RPC handler (`80000001h`):
    // Retail wire formats (observed on THPS3, MGS2, and Resident Evil 4):
    // - `fno = 0xFF`: init (`buf[0] = ee_intr_data_ptr`), replies with 4-byte ASCII
    //   `STATE_IOP_RP_VERSION` at `buf[0]` and `0` at `buf[4]`.
    // - `fno = 0` (`send >= 1044`): open `{ sema, ee_res, res_sz, flags, mode, path[1024] }`
    //   -> `IOMAN 04h`, sends `SIF_CMD_FIO` (`0x8000_0011`) completion; shorter
    //   packets preserve the legacy `{ mode, path }` test contract.
    // - `fno = 1` (`send >= 20`): close `{ sema, ee_res, res_sz, fd, ... }`
    //   -> `IOMAN 05h`, sends `SIF_CMD_FIO`; shorter packets keep legacy `{ fd }`.
    // - `fno = 2` (`send >= 24`): read `{ sema, ee_res, res_sz, fd, ee_ptr, size, ... }`
    //   -> streams 64-byte aligned bulk via `SIFMAN 07h` + unaligned head/tail
    //   in `_fio_intr_data` (`size1/size2/dest1/dest2/buf1[64]/buf2[64]`) + `SIF_CMD_FIO`.
    // - `fno = 3`: write (`send >= 48`: retail `{ sema, ee_res, res_sz, fd, ee_ptr,
    //   size, mis, mis_data[16] }` + `SIF_CMD_FIO`; `send < 48`: `ps2autotests` wire).
    // - `fno = 4` (`send >= 24`): lseek `{ sema, ee_res, res_sz, fd, offset, whence }`
    //   -> `IOMAN 08h`, sends `SIF_CMD_FIO`.
    // Scratch inside the 4096-byte RPC buffer (`S0`):
    // - `S0 + 1280` (`intr_struct`, 176 B)
    // - `S0 + 1472` (`cmd_pkt`, 16 B)
    // - `S0 + 1536` (`io_chunk`, 2048 B)
    b.asm.bind(lbl_fio_rpc);
    b.asm.addiu(reg::SP, reg::SP, -80);
    b.asm.sw(reg::S0, reg::SP, 20);
    b.asm.sw(reg::S1, reg::SP, 24);
    b.asm.sw(reg::S2, reg::SP, 28);
    b.asm.sw(reg::S3, reg::SP, 32);
    b.asm.sw(reg::S4, reg::SP, 36);
    b.asm.sw(reg::S5, reg::SP, 40);
    b.asm.sw(reg::S6, reg::SP, 44);
    b.asm.sw(reg::S7, reg::SP, 48);
    b.asm.sw(reg::RA, reg::SP, 52);
    b.asm.mov(reg::S0, reg::A1); // RPC buffer (4096 B)
    b.asm.mov(reg::S7, reg::A2); // send_size

    let fio_chk_close = b.asm.new_label();
    let fio_chk_read = b.asm.new_label();
    let fio_chk_write = b.asm.new_label();
    let fio_chk_lseek = b.asm.new_label();
    let fio_chk_dopen = b.asm.new_label();
    let fio_chk_dclose = b.asm.new_label();
    let fio_chk_dread = b.asm.new_label();
    let fio_chk_getstat = b.asm.new_label();
    let fio_chk_init = b.asm.new_label();
    let fio_send_intr = b.asm.new_label();
    let fio_unknown = b.asm.new_label();
    let fio_ret = b.asm.new_label();

    // fno == 0: open. Take retail async open when `send_size >= 1044` OR when
    // EE completed the `fno = 0xFF` init handshake (`STATE_FIO_INTR_DATA != 0`)
    // and sent a trimmed packet (`send_size >= 21`, observed in Jak and Daxter
    // with `send = 32` for `"rom0:ROMVER"`). Otherwise keep legacy `{ mode, path }`.
    b.asm.bne(reg::A0, reg::ZERO, fio_chk_close);
    b.asm.nop();
    let fio_open_retail = b.asm.new_label();
    let fio_open_legacy = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::S7, 1044);
    b.asm.beq(reg::T0, reg::ZERO, fio_open_retail);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::ZERO, STATE_FIO_INTR_DATA);
    b.asm.sltiu(reg::T0, reg::S7, 21); // fills load-delay slot of $t1
    b.asm.beq(reg::T1, reg::ZERO, fio_open_legacy);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, fio_open_legacy);
    b.asm.nop();
    b.asm.bind(fio_open_retail);
    // Retail open: copy `{ sema, fno=0, ee_res, res_sz }` into `intr_struct` (`S0+1280`).
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.lw(reg::T2, reg::S0, 8);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::ZERO, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    b.asm.addiu(reg::A0, reg::S0, 20); // path at buf+20
    b.asm.lw(reg::A1, reg::S0, 12); // flags at buf+12
    b.asm.nop();
    b.jal_reloc(imp_open);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 1296); // result_val = fd (or -1)
    b.asm.addiu(reg::A0, reg::ZERO, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();

    // Legacy / early-SDK sync open: accepts `{ mode (+0), path (+4) }` (unit
    // tests) and early-SDK `{ flags (+0), mode/pad (+4), path (+8) }` observed
    // in Dark Cloud, Motor Mayhem, Le Mans 24 Hours, 007 AUF, and Gitaroo Man.
    b.asm.bind(fio_open_legacy);
    b.asm.addiu(reg::A0, reg::S0, 4); // try path at buf+4 first
    b.asm.lw(reg::A1, reg::S0, 0); // mode/flags at buf+0
    b.asm.nop();
    b.jal_reloc(imp_open);
    b.asm.nop();
    let fio_open_leg_done = b.asm.new_label();
    b.asm.bgez(reg::V0, fio_open_leg_done);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::S7, 9);
    b.asm.bne(reg::T0, reg::ZERO, fio_open_leg_done);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::S0, 8); // early-SDK path at buf+8
    b.asm.lw(reg::A1, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_open);
    b.asm.nop();
    b.asm.bind(fio_open_leg_done);
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_ret);
    b.asm.nop();

    // fno == 1: close (retail when `send_size >= 20` or `STATE_FIO_INTR_DATA != 0 && send_size >= 16`).
    b.asm.bind(fio_chk_close);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.bne(reg::A0, reg::T0, fio_chk_read);
    b.asm.nop();
    let fio_close_retail = b.asm.new_label();
    let fio_close_legacy = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::S7, 20);
    b.asm.beq(reg::T0, reg::ZERO, fio_close_retail);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::ZERO, STATE_FIO_INTR_DATA);
    b.asm.sltiu(reg::T0, reg::S7, 16);
    b.asm.beq(reg::T1, reg::ZERO, fio_close_legacy);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, fio_close_legacy);
    b.asm.nop();
    b.asm.bind(fio_close_retail);
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.lw(reg::T2, reg::S0, 8);
    b.asm.addiu(reg::T3, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::T3, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    b.asm.lw(reg::A0, reg::S0, 12); // fd
    b.asm.nop();
    b.jal_reloc(imp_close);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 1296);
    b.asm.addiu(reg::A0, reg::ZERO, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();

    b.asm.bind(fio_close_legacy);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_close);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_ret);
    b.asm.nop();

    // fno == 2: read.
    // - Retail async (`STATE_FIO_INTR_DATA != 0 && send_size >= 24`):
    //   `{ sema, ee_res, res_sz, fd, ee_ptr, size }` -> completes via `SIF_CMD_FIO`.
    // - Early-SDK sync (`STATE_FIO_INTR_DATA == 0 || send_size < 24`):
    //   `{ fd (+0), ee_ptr (+4), size (+8), ee_read_data (+12) }` -> DMAs
    //   144-byte `FioReadData { size1, size2, dest1, dest2, buf1[64], buf2[64] }`
    //   to `ee_read_data` via `SIFMAN 07h` (`attr = 0`) and returns `total_read`
    //   in `buf[0]`. Observed on Fantavision (`SCUS-97105`) and Smuggler's Run
    //   (`SLUS-20065`).
    b.asm.bind(fio_chk_read);
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.bne(reg::A0, reg::T0, fio_chk_write);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S0, 1300); // size1 = 0
    b.asm.sw(reg::ZERO, reg::S0, 1304); // size2 = 0
    b.asm.sw(reg::ZERO, reg::S0, 1308); // dest1 = 0
    b.asm.sw(reg::ZERO, reg::S0, 1312); // dest2 = 0

    let fio_rd_legacy_hdr = b.asm.new_label();
    let fio_rd_body = b.asm.new_label();
    b.asm.lw(reg::T1, reg::ZERO, STATE_FIO_INTR_DATA);
    b.asm.sltiu(reg::T0, reg::S7, 24); // fills load-delay slot of $t1
    b.asm.beq(reg::T1, reg::ZERO, fio_rd_legacy_hdr);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, fio_rd_legacy_hdr);
    b.asm.nop();

    // Retail async read header.
    b.asm.sw(reg::ZERO, reg::SP, 68); // is_legacy = 0
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.lw(reg::T2, reg::S0, 8);
    b.asm.addiu(reg::T3, reg::ZERO, 2);
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::T3, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    b.asm.lw(reg::S1, reg::S0, 12); // fd
    b.asm.lw(reg::S2, reg::S0, 16); // ee_ptr
    b.asm.lw(reg::S3, reg::S0, 20); // req_size
    b.asm.beq(reg::ZERO, reg::ZERO, fio_rd_body);
    b.asm.nop();

    // Early-SDK sync read header (`send_size = 16`).
    b.asm.bind(fio_rd_legacy_hdr);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::SP, 68); // is_legacy = 1
    b.asm.lw(reg::S1, reg::S0, 0); // fd
    b.asm.lw(reg::S2, reg::S0, 4); // ee_ptr
    b.asm.lw(reg::S3, reg::S0, 8); // req_size
    b.asm.lw(reg::T1, reg::S0, 12); // ee_read_data
    b.asm.nop();
    b.asm.sw(reg::T1, reg::SP, 64);

    b.asm.bind(fio_rd_body);
    b.asm.mov(reg::S4, reg::ZERO); // total_read = 0
    let fio_rd_finish = b.asm.new_label();
    b.asm.blez(reg::S3, fio_rd_finish);
    b.asm.nop();

    // Leading bytes into `buf1` (`S0+1316`): all bytes if `req_size <= 64`,
    // else `(64 - (ee_ptr & 63)) & 63` to reach 64-byte EE DCache alignment.
    let fio_rd_head_align = b.asm.new_label();
    let fio_rd_mid_loop = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::S3, 65);
    b.asm.beq(reg::T0, reg::ZERO, fio_rd_head_align);
    b.asm.nop();
    b.asm.mov(reg::S5, reg::S3);
    let fio_rd_do_head = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, fio_rd_do_head);
    b.asm.nop();

    b.asm.bind(fio_rd_head_align);
    b.asm.andi(reg::T0, reg::S2, 63);
    b.asm.beq(reg::T0, reg::ZERO, fio_rd_mid_loop);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 64);
    b.asm.subu(reg::S5, reg::T1, reg::T0);

    b.asm.bind(fio_rd_do_head);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::S0, 1316); // intr_struct + 36 = buf1[64]
    b.asm.mov(reg::A2, reg::S5);
    b.jal_reloc(imp_read);
    b.asm.nop();
    b.asm.blez(reg::V0, fio_rd_finish);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 1300); // size1
    b.asm.sw(reg::S2, reg::S0, 1308); // dest1
    b.asm.addu(reg::S4, reg::S4, reg::V0);
    b.asm.addu(reg::S2, reg::S2, reg::V0);
    b.asm.subu(reg::S3, reg::S3, reg::V0);
    b.asm.bne(reg::V0, reg::S5, fio_rd_finish); // short read -> EOF
    b.asm.nop();

    // 64-byte aligned bulk loop (`req_size >= 64`): stream up to 16384 B (8 sectors)
    // per chunk into `io_chunk` (`S0+1536`) and DMA directly to `ee_ptr` via `SIFMAN 07h`.
    b.asm.bind(fio_rd_mid_loop);
    let fio_rd_tail = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::S3, 64);
    b.asm.bne(reg::T0, reg::ZERO, fio_rd_tail);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, -64);
    b.asm.and(reg::S5, reg::S3, reg::T0); // aligned remaining
    b.asm.sltiu(reg::T0, reg::S5, 16385);
    let fio_rd_chk_ok = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, fio_rd_chk_ok);
    b.asm.nop();
    b.asm.addiu(reg::S5, reg::ZERO, 16384);
    b.asm.bind(fio_rd_chk_ok);

    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::S0, 1536); // io_chunk
    b.asm.mov(reg::A2, reg::S5);
    b.jal_reloc(imp_read);
    b.asm.nop();
    b.asm.blez(reg::V0, fio_rd_finish);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::SP, 56); // save actual bytes read across SIFMAN 07h

    // Split `actual` into 64-byte aligned part (`S6`) + unaligned EOF remainder (`SP+60`).
    b.asm.addiu(reg::T0, reg::ZERO, -64);
    b.asm.and(reg::S6, reg::V0, reg::T0);
    b.asm.andi(reg::T1, reg::V0, 63);
    b.asm.sw(reg::T1, reg::SP, 60);
    let fio_rd_no_dma = b.asm.new_label();
    b.asm.beq(reg::S6, reg::ZERO, fio_rd_no_dma);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S0, 1536);
    b.asm.sw(reg::T0, reg::SP, 0);
    b.asm.sw(reg::S2, reg::SP, 4);
    b.asm.sw(reg::S6, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12); // attr = 0
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.addu(reg::S4, reg::S4, reg::S6);
    b.asm.addu(reg::S2, reg::S2, reg::S6);
    b.asm.subu(reg::S3, reg::S3, reg::S6);
    b.asm.bind(fio_rd_no_dma);

    b.asm.lw(reg::T9, reg::SP, 60); // reload EOF remainder
    b.asm.nop();
    let fio_rd_no_eof_rem = b.asm.new_label();
    b.asm.beq(reg::T9, reg::ZERO, fio_rd_no_eof_rem);
    b.asm.nop();
    // Copy `T9` trailing EOF bytes from `S0+1536+S6` to `buf2` (`S0+1380`).
    b.asm.addiu(reg::T0, reg::S0, 1536);
    b.asm.addu(reg::T0, reg::T0, reg::S6);
    b.asm.addiu(reg::T1, reg::S0, 1380); // intr_struct + 100 = buf2[64]
    b.asm.mov(reg::T2, reg::T9);
    let eof_cp = b.asm.here();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, eof_cp);
    b.asm.nop();
    b.asm.sw(reg::T9, reg::S0, 1304); // size2
    b.asm.sw(reg::S2, reg::S0, 1312); // dest2
    b.asm.addu(reg::S4, reg::S4, reg::T9);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_rd_finish);
    b.asm.nop();

    b.asm.bind(fio_rd_no_eof_rem);
    b.asm.lw(reg::T8, reg::SP, 56); // reload actual bytes read
    b.asm.nop();
    b.asm.bne(reg::T8, reg::S5, fio_rd_finish); // short read on 64 B boundary -> EOF
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, fio_rd_mid_loop);
    b.asm.nop();

    // Trailing bytes (`0 < req_size < 64`) into `buf2` (`S0+1380`).
    b.asm.bind(fio_rd_tail);
    b.asm.blez(reg::S3, fio_rd_finish);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::S0, 1380); // intr_struct + 100 = buf2[64]
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(imp_read);
    b.asm.nop();
    b.asm.blez(reg::V0, fio_rd_finish);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 1304); // size2
    b.asm.sw(reg::S2, reg::S0, 1312); // dest2
    b.asm.addu(reg::S4, reg::S4, reg::V0);

    b.asm.bind(fio_rd_finish);
    let fio_rd_legacy_done = b.asm.new_label();
    b.asm.lw(reg::T0, reg::SP, 68); // is_legacy
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, fio_rd_legacy_done);
    b.asm.nop();
    b.asm.sw(reg::S4, reg::S0, 1296); // result_val = total bytes read
    b.asm.addiu(reg::A0, reg::ZERO, 176); // full 164 B struct rounded up to 16 B
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();

    // Early-SDK sync read completion: copy 144-byte `FioReadData` (`S0+1300..+1444`)
    // to 16-byte-aligned `S0+1536`, DMA it to `ee_read_data` (`SP+64`) if non-null,
    // and return `total_read` in `buf[0]`.
    b.asm.bind(fio_rd_legacy_done);
    let fio_rd_leg_skip_dma = b.asm.new_label();
    b.asm.lw(reg::S5, reg::SP, 64); // ee_read_data
    b.asm.nop();
    b.asm.beq(reg::S5, reg::ZERO, fio_rd_leg_skip_dma);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S0, 1300); // src = size1..buf2[64] (144 B = 36 words)
    b.asm.addiu(reg::T1, reg::S0, 1536); // dst = 16-byte aligned io_chunk
    b.asm.addiu(reg::T2, reg::ZERO, 36);
    let leg_rd_cp = b.asm.here();
    b.asm.lw(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4); // fills load-delay slot of $t3
    b.asm.sw(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 4);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, leg_rd_cp);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S0, 1536);
    b.asm.sw(reg::T0, reg::SP, 0);
    b.asm.sw(reg::S5, reg::SP, 4);
    b.asm.addiu(reg::T0, reg::ZERO, 144);
    b.asm.sw(reg::T0, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12); // attr = 0
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.bind(fio_rd_leg_skip_dma);
    b.asm.sw(reg::S4, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_ret);
    b.asm.nop();

    // fno == 3: write (retail 48-byte `{ sema, ee_res, res_sz, fd, ee_ptr, size,
    // mis, mis_data[16] }` when `send_size >= 48`; legacy `ps2autotests` wire when `< 48`).
    b.asm.bind(fio_chk_write);
    b.asm.addiu(reg::T0, reg::ZERO, 3);
    b.asm.bne(reg::A0, reg::T0, fio_chk_lseek);
    b.asm.nop();

    let fio_wr_legacy_hdr = b.asm.new_label();
    let fio_wr_body = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::S7, 48);
    b.asm.bne(reg::T0, reg::ZERO, fio_wr_legacy_hdr);
    b.asm.nop();
    // Retail write: save completion header and load args from `buf+12..+28`.
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.lw(reg::T2, reg::S0, 8);
    b.asm.addiu(reg::T3, reg::ZERO, 3);
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::T3, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    b.asm.lw(reg::S1, reg::S0, 12); // fd
    b.asm.lw(reg::S3, reg::S0, 16); // ee_ptr
    b.asm.lw(reg::S2, reg::S0, 20); // size
    b.asm.lw(reg::S4, reg::S0, 24); // mis
    b.asm.addiu(reg::S6, reg::S0, 28); // mis_data ptr
    b.asm.beq(reg::ZERO, reg::ZERO, fio_wr_body);
    b.asm.nop();

    b.asm.bind(fio_wr_legacy_hdr);
    b.asm.lw(reg::S1, reg::S0, 0); // fd
    b.asm.lw(reg::S3, reg::S0, 4); // ee_ptr
    b.asm.lw(reg::S2, reg::S0, 8); // size
    b.asm.lw(reg::S4, reg::S0, 12); // mis
    b.asm.addiu(reg::S6, reg::S0, 16); // mis_data ptr

    b.asm.bind(fio_wr_body);
    // Only stdout (`fd = 1`) and stderr (`fd = 2`) are supported; other fds return -1.
    let fio_wr_fd_ok = b.asm.new_label();
    let fio_wr_bad_fd = b.asm.new_label();
    let fio_wr_zero = b.asm.new_label();
    let fio_wr_finish_val = b.asm.new_label();
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.beq(reg::S1, reg::T0, fio_wr_fd_ok);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.bne(reg::S1, reg::T0, fio_wr_bad_fd);
    b.asm.nop();

    b.asm.bind(fio_wr_fd_ok);
    b.asm.blez(reg::S2, fio_wr_zero);
    b.asm.nop();

    // Defensively clamp `mis`: `mis = min(mis, 16, size)`.
    let fio_mis_le16 = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::S4, 17);
    b.asm.bne(reg::T0, reg::ZERO, fio_mis_le16);
    b.asm.nop();
    b.asm.addiu(reg::S4, reg::ZERO, 16);
    b.asm.bind(fio_mis_le16);

    let fio_mis_le_sz = b.asm.new_label();
    b.asm.sltu(reg::T0, reg::S2, reg::S4);
    b.asm.beq(reg::T0, reg::ZERO, fio_mis_le_sz);
    b.asm.nop();
    b.asm.mov(reg::S4, reg::S2);
    b.asm.bind(fio_mis_le_sz);

    // Emit inline leading unaligned bytes (`S6`, length `mis`) when `mis > 0`.
    let fio_after_mis = b.asm.new_label();
    b.asm.beq(reg::S4, reg::ZERO, fio_after_mis);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S6);
    b.asm.mov(reg::A2, reg::S4);
    b.jal_reloc(imp_write);
    b.asm.nop();
    b.asm.bind(fio_after_mis);

    // Pull remaining `rem = size - mis` bytes from EE RAM at `cur_ee = ee_ptr + mis`
    // in chunks of up to 2048 B (`S0+1488` = rd, `S0+1536` = io_chunk).
    b.asm.addu(reg::S3, reg::S3, reg::S4); // cur_ee = ee_ptr + mis
    b.asm.subu(reg::S4, reg::S2, reg::S4); // rem = size - mis

    let fio_wr_loop = b.asm.here();
    let fio_wr_done = b.asm.new_label();
    b.asm.blez(reg::S4, fio_wr_done);
    b.asm.nop();

    b.asm.mov(reg::S5, reg::S4); // chunk = min(rem, 2048)
    b.asm.sltiu(reg::T0, reg::S5, 2049);
    let fio_chunk_ok = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, fio_chunk_ok);
    b.asm.nop();
    b.asm.addiu(reg::S5, reg::ZERO, 2048);
    b.asm.bind(fio_chunk_ok);

    // dma_size = (chunk + 15) & !15
    b.asm.addiu(reg::A3, reg::S5, 15);
    b.asm.addiu(reg::T0, reg::ZERO, -16);
    b.asm.and(reg::A3, reg::A3, reg::T0);

    // SIFCMD.sceSifGetOtherData(S0 + 1488, cur_ee, S0 + 1536, dma_size, mode=0)
    b.asm.addiu(reg::A0, reg::S0, 1488);
    b.asm.mov(reg::A1, reg::S3);
    b.asm.addiu(reg::A2, reg::S0, 1536);
    b.asm.sw(reg::ZERO, reg::SP, 16);
    b.jal_reloc(imp_get_other_data);
    b.asm.nop();

    // IOMAN.write(fd, S0 + 1536, chunk) -- exact `chunk`, never `dma_size`.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::S0, 1536);
    b.asm.mov(reg::A2, reg::S5);
    b.jal_reloc(imp_write);
    b.asm.nop();

    b.asm.addu(reg::S3, reg::S3, reg::S5);
    b.asm.subu(reg::S4, reg::S4, reg::S5);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_wr_loop);
    b.asm.nop();

    b.asm.bind(fio_wr_done);
    b.asm.mov(reg::T8, reg::S2);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_wr_finish_val);
    b.asm.nop();

    b.asm.bind(fio_wr_bad_fd);
    b.asm.addiu(reg::T8, reg::ZERO, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_wr_finish_val);
    b.asm.nop();

    b.asm.bind(fio_wr_zero);
    b.asm.mov(reg::T8, reg::ZERO);

    b.asm.bind(fio_wr_finish_val);
    let fio_wr_ret_legacy = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::S7, 48);
    b.asm.bne(reg::T0, reg::ZERO, fio_wr_ret_legacy);
    b.asm.nop();
    b.asm.sw(reg::T8, reg::S0, 1296);
    b.asm.addiu(reg::A0, reg::ZERO, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();

    b.asm.bind(fio_wr_ret_legacy);
    b.asm.sw(reg::T8, reg::S0, 0);
    b.asm.sw(reg::ZERO, reg::S0, 4);
    b.asm.sw(reg::ZERO, reg::S0, 8);
    b.asm.sw(reg::ZERO, reg::S0, 12);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_ret);
    b.asm.nop();

    // fno == 4: lseek.
    // - Retail async (`STATE_FIO_INTR_DATA != 0 && send_size >= 24`):
    //   `{ sema, ee_res, res_sz, fd, offset, whence }` -> completes via `SIF_CMD_FIO`.
    // - Early-SDK sync (`STATE_FIO_INTR_DATA == 0 || send_size < 24`, `send_size = 12`):
    //   `{ fd (+0), offset (+4), whence (+8) }` -> returns new offset in `buf[0]`.
    b.asm.bind(fio_chk_lseek);
    b.asm.addiu(reg::T0, reg::ZERO, 4);
    b.asm.bne(reg::A0, reg::T0, fio_chk_dopen);
    b.asm.nop();
    let fio_lseek_legacy = b.asm.new_label();
    b.asm.lw(reg::T1, reg::ZERO, STATE_FIO_INTR_DATA);
    b.asm.sltiu(reg::T0, reg::S7, 24); // fills load-delay slot of $t1
    b.asm.beq(reg::T1, reg::ZERO, fio_lseek_legacy);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, fio_lseek_legacy);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.lw(reg::T2, reg::S0, 8);
    b.asm.addiu(reg::T3, reg::ZERO, 4);
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::T3, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    b.asm.lw(reg::A0, reg::S0, 12); // fd
    b.asm.lw(reg::A1, reg::S0, 16); // offset
    b.asm.lw(reg::A2, reg::S0, 20); // whence
    b.asm.nop();
    b.jal_reloc(imp_lseek);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 1296);
    b.asm.addiu(reg::A0, reg::ZERO, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();

    b.asm.bind(fio_lseek_legacy);
    b.asm.lw(reg::A0, reg::S0, 0); // fd
    b.asm.lw(reg::A1, reg::S0, 4); // offset
    b.asm.lw(reg::A2, reg::S0, 8); // whence
    b.asm.nop();
    b.jal_reloc(imp_lseek);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_ret);
    b.asm.nop();

    // fno == 0x09: FIO_F_DOPEN (`fioDopen`, observed in Godzilla, Evil Dead,
    // Rogue Ops, and Constantine with `{ sema (+0), ee_res (+4), res_sz (+8),
    // path (+12) }`). Opens a directory FD (`in_use = 3`) in `STATE_IOMAN_FDS`
    // for `cdrom*`/`rom0:` paths and returns `-2` (`-ENOENT`) for absent devices.
    b.asm.bind(fio_chk_dopen);
    b.asm.addiu(reg::T0, reg::ZERO, 0x09);
    b.asm.bne(reg::A0, reg::T0, fio_chk_dclose);
    b.asm.nop();
    let fio_do_legacy = b.asm.new_label();
    let fio_do_body = b.asm.new_label();
    b.asm.lw(reg::T1, reg::ZERO, STATE_FIO_INTR_DATA);
    b.asm.sltiu(reg::T0, reg::S7, 16);
    b.asm.beq(reg::T1, reg::ZERO, fio_do_legacy);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, fio_do_legacy);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::SP, 68); // is_legacy = 0
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.lw(reg::T2, reg::S0, 8);
    b.asm.addiu(reg::T3, reg::ZERO, 0x09);
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::T3, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    b.asm.addiu(reg::S1, reg::S0, 12); // path at buf+12
    b.asm.beq(reg::ZERO, reg::ZERO, fio_do_body);
    b.asm.nop();
    b.asm.bind(fio_do_legacy);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::SP, 68);
    b.asm.mov(reg::S1, reg::S0); // path at buf+0
    b.asm.bind(fio_do_body);
    let fio_do_try_rom = b.asm.new_label();
    let fio_do_alloc = b.asm.new_label();
    let fio_do_fail = b.asm.new_label();
    let fio_do_done = b.asm.new_label();
    for (i, ch) in [(0i16, b'C'), (1, b'D'), (2, b'R'), (3, b'O'), (4, b'M')] {
        b.asm.lbu(reg::T0, reg::S1, i);
        b.asm.nop();
        b.asm.andi(reg::T0, reg::T0, 0xDF);
        b.asm.addiu(reg::T1, reg::ZERO, ch as i16);
        b.asm.bne(reg::T0, reg::T1, fio_do_try_rom);
        b.asm.nop();
    }
    b.asm.beq(reg::ZERO, reg::ZERO, fio_do_alloc);
    b.asm.nop();
    b.asm.bind(fio_do_try_rom);
    for (i, ch) in [(0i16, b'R'), (1, b'O'), (2, b'M')] {
        b.asm.lbu(reg::T0, reg::S1, i);
        b.asm.nop();
        b.asm.andi(reg::T0, reg::T0, 0xDF);
        b.asm.addiu(reg::T1, reg::ZERO, ch as i16);
        b.asm.bne(reg::T0, reg::T1, fio_do_fail);
        b.asm.nop();
    }
    b.asm.bind(fio_do_alloc);
    b.asm.addiu(reg::T0, reg::ZERO, 3);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_IOMAN_FDS + 48);
    let fio_do_scan = b.asm.here();
    let fio_do_next = b.asm.new_label();
    b.asm.sltiu(reg::T2, reg::T0, 16);
    b.asm.beq(reg::T2, reg::ZERO, fio_do_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, 0);
    b.asm.nop();
    b.asm.bne(reg::T3, reg::ZERO, fio_do_next);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, 3); // in_use = 3 (dir)
    b.asm.sw(reg::T3, reg::T1, 0);
    b.asm.sw(reg::ZERO, reg::T1, 4);
    b.asm.sw(reg::ZERO, reg::T1, 8);
    b.asm.sw(reg::ZERO, reg::T1, 12);
    b.asm.mov(reg::S2, reg::T0); // fd
    b.asm.beq(reg::ZERO, reg::ZERO, fio_do_done);
    b.asm.nop();
    b.asm.bind(fio_do_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_do_scan);
    b.asm.nop();
    b.asm.bind(fio_do_fail);
    b.asm.addiu(reg::S2, reg::ZERO, -2); // -ENOENT
    b.asm.bind(fio_do_done);
    let fio_do_ret_leg = b.asm.new_label();
    b.asm.lw(reg::T0, reg::SP, 68);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, fio_do_ret_leg);
    b.asm.nop();
    b.asm.sw(reg::S2, reg::S0, 1296);
    b.asm.addiu(reg::A0, reg::ZERO, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();
    b.asm.bind(fio_do_ret_leg);
    b.asm.sw(reg::S2, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_ret);
    b.asm.nop();

    // fno == 0x0A: FIO_F_DCLOSE (`fioDclose`).
    b.asm.bind(fio_chk_dclose);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0A);
    b.asm.bne(reg::A0, reg::T0, fio_chk_dread);
    b.asm.nop();
    let fio_dc_leg = b.asm.new_label();
    b.asm.lw(reg::T1, reg::ZERO, STATE_FIO_INTR_DATA);
    b.asm.sltiu(reg::T0, reg::S7, 16);
    b.asm.beq(reg::T1, reg::ZERO, fio_dc_leg);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, fio_dc_leg);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.lw(reg::T2, reg::S0, 8);
    b.asm.addiu(reg::T3, reg::ZERO, 0x0A);
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::T3, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    b.asm.lw(reg::A0, reg::S0, 12); // fd
    b.asm.nop();
    b.jal_reloc(imp_close);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 1296);
    b.asm.addiu(reg::A0, reg::ZERO, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();
    b.asm.bind(fio_dc_leg);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_close);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_ret);
    b.asm.nop();

    // fno == 0x0B: FIO_F_DREAD (`fioDread`, returns `0` = end of directory).
    b.asm.bind(fio_chk_dread);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0B);
    b.asm.bne(reg::A0, reg::T0, fio_chk_getstat);
    b.asm.nop();
    let fio_dr_leg = b.asm.new_label();
    b.asm.lw(reg::T1, reg::ZERO, STATE_FIO_INTR_DATA);
    b.asm.sltiu(reg::T0, reg::S7, 16);
    b.asm.beq(reg::T1, reg::ZERO, fio_dr_leg);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, fio_dr_leg);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.lw(reg::T2, reg::S0, 8);
    b.asm.addiu(reg::T3, reg::ZERO, 0x0B);
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::T3, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    b.asm.sw(reg::ZERO, reg::S0, 1296); // 0 = no more entries
    b.asm.addiu(reg::A0, reg::ZERO, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();
    b.asm.bind(fio_dr_leg);
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_ret);
    b.asm.nop();

    // fno == 0x0C: getstat `{ sema (+0), ee_res (+4), res_sz (+8), ee_stat_buf (+12), path (+16) }`
    // Observed in Shadow of the Colossus (`send=38`, `ee_stat_buf=0x01fffc00`).
    // Probes `path` via `IOMAN 04h`/`08h(SEEK_END)`/`05h`, populates 64-byte
    // `IOStat` at `S0+1536`, DMAs it back to `ee_stat_buf` (direct 64 B DMA if
    // 16-byte aligned; 80 B RMW via `SIFCMD 17h` if unaligned), and completes
    // via `SIF_CMD_FIO`.
    let fio_chk_devctl = b.asm.new_label();
    b.asm.bind(fio_chk_getstat);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0C);
    b.asm.bne(reg::A0, reg::T0, fio_chk_devctl);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.lw(reg::T2, reg::S0, 8);
    b.asm.addiu(reg::T3, reg::ZERO, 0x0C);
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::T3, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    b.asm.lw(reg::S1, reg::S0, 12); // ee_stat_buf
    b.asm.addiu(reg::A0, reg::S0, 16); // path at buf+16
    b.asm.addiu(reg::A1, reg::ZERO, 1); // O_RDONLY
    b.jal_reloc(imp_open);
    b.asm.nop();
    let fio_gs_miss = b.asm.new_label();
    let fio_gs_done = b.asm.new_label();
    let fio_gs_unaligned = b.asm.new_label();
    b.asm.bltz(reg::V0, fio_gs_miss);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::V0); // fd
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.addiu(reg::A2, reg::ZERO, 2); // SEEK_END -> file_size
    b.jal_reloc(imp_lseek);
    b.asm.nop();
    b.asm.mov(reg::S5, reg::V0); // file_size
    b.asm.mov(reg::A0, reg::S2);
    b.jal_reloc(imp_close);
    b.asm.nop();
    // Zero 64-byte `IOStat` at `S0+1536` and populate `{ mode=0x2124, attr=0, size, hisize=0 }`.
    b.asm.addiu(reg::T0, reg::S0, 1536);
    b.asm.addiu(reg::T1, reg::S0, 1600);
    let fio_gs_z = b.asm.here();
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.bne(reg::T0, reg::T1, fio_gs_z);
    b.asm.sw(reg::ZERO, reg::T0, -4);
    b.asm.addiu(reg::T0, reg::ZERO, 0x2124);
    b.asm.sw(reg::T0, reg::S0, 1536); // mode
    b.asm.sw(reg::S5, reg::S0, 1544); // size
    b.asm.mov(reg::S2, reg::ZERO); // ret = 0
    b.asm.beq(reg::S1, reg::ZERO, fio_gs_done);
    b.asm.nop();
    b.asm.andi(reg::S3, reg::S1, 15);
    b.asm.bne(reg::S3, reg::ZERO, fio_gs_unaligned);
    b.asm.nop();
    // 16-byte-aligned fast path: DMA 64 bytes directly from `S0+1536` to `ee_stat_buf`.
    b.asm.addiu(reg::T0, reg::S0, 1536);
    b.asm.sw(reg::T0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.addiu(reg::T0, reg::ZERO, 64);
    b.asm.sw(reg::T0, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12);
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_gs_done);
    b.asm.nop();
    // Non-16-byte-aligned RMW path: pull 80 B from `ee_stat_buf & !15` into
    // `S0+1600`, splice 64 B at `+S3`, and DMA 80 B back.
    b.asm.bind(fio_gs_unaligned);
    b.asm.addiu(reg::T0, reg::ZERO, -16);
    b.asm.and(reg::S4, reg::S1, reg::T0); // aligned_ee
    b.asm.addiu(reg::A0, reg::S0, 1488); // rd
    b.asm.mov(reg::A1, reg::S4); // src (EE)
    b.asm.addiu(reg::A2, reg::S0, 1600); // dst (IOP)
    b.asm.addiu(reg::A3, reg::ZERO, 80); // size
    b.asm.sw(reg::ZERO, reg::SP, 16); // mode = 0
    b.jal_reloc(imp_get_other_data);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S0, 1536); // src
    b.asm.addiu(reg::T1, reg::S0, 1600);
    b.asm.addu(reg::T1, reg::T1, reg::S3); // dst + off
    b.asm.addiu(reg::T2, reg::ZERO, 64);
    let fio_gs_cp = b.asm.here();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, fio_gs_cp);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S0, 1600);
    b.asm.sw(reg::T0, reg::SP, 0);
    b.asm.sw(reg::S4, reg::SP, 4);
    b.asm.addiu(reg::T0, reg::ZERO, 80);
    b.asm.sw(reg::T0, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12);
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_gs_done);
    b.asm.nop();
    b.asm.bind(fio_gs_miss);
    b.asm.addiu(reg::S2, reg::ZERO, -2); // -ENOENT
    b.asm.bind(fio_gs_done);
    b.asm.sw(reg::S2, reg::S0, 1296); // result_val = 0 or -2
    b.asm.addiu(reg::A0, reg::ZERO, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();

    // fno == 0x17: FIO_F_DEVCTL (`sceDevctl`, observed in Silent Hill 3 with
    // `send = 2076`: `{ sema (+0), ee_res (+4), res_sz (+8), devname[1024] (+0xC),
    // arg[1024] (+0x40C), cmd (+0x80C), arglen (+0x810), ee_bufp (+0x814),
    // buflen (+0x818) }`). Succeeds (`0`) for `cdrom*` devices (zeroing up to
    // 64 bytes of `*ee_bufp` via alignment-safe RMW when requested) and returns
    // `-1` for absent devices (`hdd0:`, `pfs0:`, etc.).
    b.asm.bind(fio_chk_devctl);
    b.asm.addiu(reg::T0, reg::ZERO, 0x17);
    b.asm.bne(reg::A0, reg::T0, fio_chk_init);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::S7, 2076);
    b.asm.bne(reg::T0, reg::ZERO, fio_unknown);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::ZERO, STATE_FIO_INTR_DATA);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, fio_unknown);
    b.asm.nop();
    // Read inputs before writing `intr_struct` at `S0+1280` (which overlaps `arg`).
    b.asm.lw(reg::S1, reg::S0, 0x0814); // ee_bufp
    b.asm.lw(reg::S2, reg::S0, 0x0818); // buflen
    b.asm.lw(reg::T0, reg::S0, 0); // sema
    b.asm.lw(reg::T1, reg::S0, 4); // ee_res
    b.asm.lw(reg::T2, reg::S0, 8); // res_sz
    b.asm.addiu(reg::T3, reg::ZERO, 0x17);
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::T3, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    // Match `devname` (`S0+12`) prefix `"cdrom"` case-insensitively.
    let fio_dc_fail = b.asm.new_label();
    let fio_dc_done = b.asm.new_label();
    for (i, ch) in [(0i16, b'C'), (1, b'D'), (2, b'R'), (3, b'O'), (4, b'M')] {
        b.asm.lbu(reg::T0, reg::S0, 12 + i);
        b.asm.nop();
        b.asm.andi(reg::T0, reg::T0, 0xDF);
        b.asm.addiu(reg::T1, reg::ZERO, ch as i16);
        b.asm.bne(reg::T0, reg::T1, fio_dc_fail);
        b.asm.nop();
    }
    // Zero `min(buflen, 64)` bytes at `ee_bufp` via alignment-safe 80 B RMW.
    b.asm.mov(reg::S5, reg::ZERO); // ret = 0
    b.asm.beq(reg::S1, reg::ZERO, fio_dc_done);
    b.asm.nop();
    b.asm.blez(reg::S2, fio_dc_done);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::S2, 65);
    let fio_dc_len_ok = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, fio_dc_len_ok);
    b.asm.nop();
    b.asm.addiu(reg::S2, reg::ZERO, 64);
    b.asm.bind(fio_dc_len_ok);
    b.asm.andi(reg::S3, reg::S1, 15);
    b.asm.addiu(reg::T0, reg::ZERO, -16);
    b.asm.and(reg::S4, reg::S1, reg::T0); // aligned_ee
    b.asm.addiu(reg::A0, reg::S0, 1488); // rd
    b.asm.mov(reg::A1, reg::S4); // src (EE)
    b.asm.addiu(reg::A2, reg::S0, 1600); // dst (IOP)
    b.asm.addiu(reg::A3, reg::ZERO, 80); // size
    b.asm.sw(reg::ZERO, reg::SP, 16); // mode = 0
    b.jal_reloc(imp_get_other_data);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::S0, 1600);
    b.asm.addu(reg::T1, reg::T1, reg::S3);
    b.asm.mov(reg::T2, reg::S2);
    let fio_dc_zero = b.asm.here();
    b.asm.sb(reg::ZERO, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, fio_dc_zero);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S0, 1600);
    b.asm.sw(reg::T0, reg::SP, 0);
    b.asm.sw(reg::S4, reg::SP, 4);
    b.asm.addiu(reg::T0, reg::ZERO, 80);
    b.asm.sw(reg::T0, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12);
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_dc_done);
    b.asm.nop();
    b.asm.bind(fio_dc_fail);
    b.asm.addiu(reg::S5, reg::ZERO, -1);
    b.asm.bind(fio_dc_done);
    b.asm.sw(reg::S5, reg::S0, 1296);
    b.asm.addiu(reg::A0, reg::ZERO, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();

    // fno == 0xFF: FIO_F_INIT / version handshake; record EE `_fio_intr_data`
    // pointer from `buf[0]` when `send_size >= 4` (clear to `0` for `send == 0`
    // early-SDK handshakes) and return 4-byte ASCII IOPRP version in `buf[0]`.
    b.asm.bind(fio_chk_init);
    b.asm.addiu(reg::T0, reg::ZERO, 0xFF);
    b.asm.bne(reg::A0, reg::T0, fio_unknown);
    b.asm.nop();
    let fio_init_zero_ptr = b.asm.new_label();
    let fio_init_store_ptr = b.asm.new_label();
    b.asm.sltiu(reg::T2, reg::S7, 4);
    b.asm.bne(reg::T2, reg::ZERO, fio_init_zero_ptr);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, 0); // ee_intr_data
    b.asm.beq(reg::ZERO, reg::ZERO, fio_init_store_ptr);
    b.asm.nop();
    b.asm.bind(fio_init_zero_ptr);
    b.asm.mov(reg::T0, reg::ZERO);
    b.asm.bind(fio_init_store_ptr);
    b.asm.lw(reg::T1, reg::ZERO, STATE_IOP_RP_VERSION);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::ZERO, STATE_FIO_INTR_DATA);
    let fio_have_ver = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, fio_have_ver);
    b.asm.nop();
    b.asm.li32(reg::T1, u32::from_le_bytes(*b"...."));
    b.asm.bind(fio_have_ver);
    b.asm.sw(reg::T1, reg::S0, 0);
    b.asm.sw(reg::ZERO, reg::S0, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_ret);
    b.asm.nop();

    // Common retail completion tail: `$a0` = DMA size of `intr_struct` (`S0+1280`).
    // DMAs `intr_struct` to EE `STATE_FIO_INTR_DATA` (`attr = 0`), then fires
    // `SIF_CMD_FIO` (`0x8000_0011`) to signal the waiting EE semaphore.
    b.asm.bind(fio_send_intr);
    b.asm.lw(reg::T1, reg::ZERO, STATE_FIO_INTR_DATA);
    b.asm.nop();
    let fio_no_intr_ptr = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, fio_no_intr_ptr);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::T0, reg::SP, 0);
    b.asm.sw(reg::T1, reg::SP, 4);
    b.asm.sw(reg::A0, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12); // attr = 0
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.sw(reg::ZERO, reg::S0, 1484); // cmd_pkt->opt = 0
    b.asm.li32(reg::A0, SIF_CMD_FIO);
    b.asm.addiu(reg::A1, reg::S0, 1472); // 16-byte cmd_pkt
    b.asm.addiu(reg::A2, reg::ZERO, 16);
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(imp_send_cmd);
    b.asm.nop();
    b.asm.bind(fio_no_intr_ptr);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S0, 0); // non-zero = RPC request accepted by FILEIO
    b.asm.beq(reg::ZERO, reg::ZERO, fio_ret);
    b.asm.nop();

    // Unhandled fno: if EE completed `fno = 0xFF` init and sent a retail async
    // packet (`send_size >= 16`), signal `SIF_CMD_FIO` with `result = -1` so EE
    // callers never deadlock on their completion semaphore.
    b.asm.bind(fio_unknown);
    let fio_unk_legacy = b.asm.new_label();
    b.asm.lw(reg::T1, reg::ZERO, STATE_FIO_INTR_DATA);
    b.asm.sltiu(reg::T0, reg::S7, 16);
    b.asm.beq(reg::T1, reg::ZERO, fio_unk_legacy);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, fio_unk_legacy);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.lw(reg::T2, reg::S0, 8);
    b.asm.addiu(reg::T3, reg::ZERO, -1);
    b.asm.sw(reg::T0, reg::S0, 1280);
    b.asm.sw(reg::A0, reg::S0, 1284);
    b.asm.sw(reg::T1, reg::S0, 1288);
    b.asm.sw(reg::T2, reg::S0, 1292);
    b.asm.sw(reg::T3, reg::S0, 1296);
    b.asm.addiu(reg::A0, reg::ZERO, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, fio_send_intr);
    b.asm.nop();
    b.asm.bind(fio_unk_legacy);
    b.asm.sw(reg::ZERO, reg::S0, 0);

    b.asm.bind(fio_ret);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 20);
    b.asm.lw(reg::S1, reg::SP, 24);
    b.asm.lw(reg::S2, reg::SP, 28);
    b.asm.lw(reg::S3, reg::SP, 32);
    b.asm.lw(reg::S4, reg::SP, 36);
    b.asm.lw(reg::S5, reg::SP, 40);
    b.asm.lw(reg::S6, reg::SP, 44);
    b.asm.lw(reg::S7, reg::SP, 48);
    b.asm.lw(reg::RA, reg::SP, 52);
    b.asm.addiu(reg::SP, reg::SP, 80);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // IOP Heap RPC handler (`80000003h`):
    // - `fno = 1` (`AllocIopHeap`): `buf[0] = size` -> `SYSMEM 04h(0, size, 0)`
    // - `fno = 2` (`FreeIopHeap`): `buf[0] = addr` -> `SYSMEM 05h(addr)`
    // - `fno = 3` (`LoadIopHeap`): `buf[0] = iop_addr`, `buf[4..] = path` ->
    //   `IOMAN 04h`/`08h`/`06h`/`05h` read file into `iop_addr`, returns `0` or `-1`
    // - `fno = 4` (`AllocSysMemory`): `buf[0] = size`, `buf[4] = mode`, `buf[8] = addr`
    //   -> `SYSMEM 04h(mode, size, addr)`
    // Wire layouts for `fno = 1..=4` observed in commercial EE clients (Ratchet &
    // Clank, Disgaea, Prince of Persia).
    b.asm.bind(lbl_heap_rpc);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::RA, reg::SP, 32);
    b.asm.mov(reg::S0, reg::A1);
    let hp_free = b.asm.new_label();
    let hp_load = b.asm.new_label();
    let hp_alloc_sys = b.asm.new_label();
    let hp_unknown = b.asm.new_label();
    let hp_ret = b.asm.new_label();

    // fno == 1: AllocIopHeap(size = buf[0]) -> AllocSysMemory(0, size, 0)
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.bne(reg::A0, reg::T0, hp_free);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.lw(reg::A1, reg::S0, 0);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, hp_ret);
    b.asm.nop();

    // fno == 2: FreeIopHeap(addr = buf[0]) -> FreeSysMemory(addr)
    b.asm.bind(hp_free);
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.bne(reg::A0, reg::T0, hp_load);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_free);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, hp_ret);
    b.asm.nop();

    // fno == 3: LoadIopHeap(iop_addr = buf[0], path = buf + 4)
    b.asm.bind(hp_load);
    b.asm.addiu(reg::T0, reg::ZERO, 3);
    b.asm.bne(reg::A0, reg::T0, hp_alloc_sys);
    b.asm.nop();
    b.asm.lw(reg::S1, reg::S0, 0); // iop_addr
    b.asm.addiu(reg::A0, reg::S0, 4); // path
    b.asm.addiu(reg::A1, reg::ZERO, 1); // O_RDONLY
    b.jal_reloc(imp_open);
    b.asm.nop();
    let hp_load_err = b.asm.new_label();
    b.asm.bltz(reg::V0, hp_load_err);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::V0); // fd
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.addiu(reg::A2, reg::ZERO, 2); // SEEK_END
    b.jal_reloc(imp_lseek);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::V0); // file_size
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.mov(reg::A2, reg::ZERO); // SEEK_SET
    b.jal_reloc(imp_lseek);
    b.asm.nop();
    let hp_load_close = b.asm.new_label();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.blez(reg::S3, hp_load_close);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::S1);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(imp_read);
    b.asm.nop();
    b.asm.bind(hp_load_close);
    b.asm.mov(reg::S3, reg::V0);
    b.asm.mov(reg::A0, reg::S2);
    b.jal_reloc(imp_close);
    b.asm.nop();
    b.asm.bltz(reg::S3, hp_load_err);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, hp_ret);
    b.asm.nop();
    b.asm.bind(hp_load_err);
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.sw(reg::T0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, hp_ret);
    b.asm.nop();

    // fno == 4: AllocSysMemory(mode = buf[4], size = buf[0], addr = buf[8])
    let hp_total_free = b.asm.new_label();
    let hp_max_free = b.asm.new_label();
    b.asm.bind(hp_alloc_sys);
    b.asm.addiu(reg::T0, reg::ZERO, 4);
    b.asm.bne(reg::A0, reg::T0, hp_total_free);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S0, 4); // mode (0=first-fit, 1=last-fit, 2=fixed)
    b.asm.lw(reg::A1, reg::S0, 0); // size
    b.asm.lw(reg::A2, reg::S0, 8); // fixed addr
    b.asm.nop();
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, hp_ret);
    b.asm.nop();

    // fno == 5: QueryTotalFreeMemSize() -> SYSMEM 08h
    b.asm.bind(hp_total_free);
    b.asm.addiu(reg::T0, reg::ZERO, 5);
    b.asm.bne(reg::A0, reg::T0, hp_max_free);
    b.asm.nop();
    b.jal_reloc(imp_query_total_free);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, hp_ret);
    b.asm.nop();

    // fno == 6: QueryMaxFreeMemSize() -> SYSMEM 07h (required by Tales of the Abyss)
    b.asm.bind(hp_max_free);
    b.asm.addiu(reg::T0, reg::ZERO, 6);
    b.asm.bne(reg::A0, reg::T0, hp_unknown);
    b.asm.nop();
    b.jal_reloc(imp_query_max_free);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, hp_ret);
    b.asm.nop();

    b.asm.bind(hp_unknown);
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.bind(hp_ret);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::RA, reg::SP, 32);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `SECRMAN` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP SECRMAN";
/// `docs/hw/bios.md`).
///
/// Registers `"secrman"` (`v0103`) with exports `04h` (`SecrSetMcCommandHandler`),
/// `05h` (`SecrSetMcDevIDHandler`), `06h` (`SecrAuthCard`), `07h`
/// (`SecrResetAuthCard`), and `08h..0Dh` (card/disc boot helpers returning `0`).
/// No MagicGate keys or protection bypasses are included (`docs/hw/bios.md`).
#[must_use]
pub fn build_secrman_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_set_mc_cmd = b.asm.new_label();
    let lbl_set_mc_devid = b.asm.new_label();
    let lbl_auth_ok = b.asm.new_label();
    let lbl_ret_zero = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x02, lbl_ret_zero),
        (0x04, lbl_set_mc_cmd),
        (0x05, lbl_set_mc_devid),
        (0x06, lbl_auth_ok),
        (0x07, lbl_auth_ok),
        (0x08, lbl_ret_zero),
        (0x09, lbl_ret_zero),
        (0x0A, lbl_ret_zero),
        (0x0B, lbl_ret_zero),
        (0x0C, lbl_ret_zero),
        (0x0D, lbl_ret_zero),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_SECRMAN, 0x0103, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];

    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 04h SecrSetMcCommandHandler($a0 = func)
    b.asm.bind(lbl_set_mc_cmd);
    b.asm.sw(reg::A0, reg::ZERO, STATE_SECR_MC_CMD_FN);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h SecrSetMcDevIDHandler($a0 = func)
    b.asm.bind(lbl_set_mc_devid);
    b.asm.sw(reg::A0, reg::ZERO, STATE_SECR_MC_DEVID_FN);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h SecrAuthCard / 07h SecrResetAuthCard: report unencrypted card ready.
    b.asm.bind(lbl_auth_ok);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h..0Dh encrypted KELF/boot helpers: not supported.
    b.asm.bind(lbl_ret_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `NETSTUB` relocatable ELF32 IRX providing minimal offline /
/// no-device fallback export tables for `dev9`, `netcnf`, and `inetctl` at
/// version `0x0100`.
///
/// Because `LOADCORE` replaces same-major export tables whenever a newly
/// registered table has a strictly higher minor version (`new_minor > old_minor`),
/// real game-loaded `DEV9.IRX` (`v0109`), `NETCNF.IRX` (`v0120`), and
/// `INETCTL.IRX` (`v0101`) override these stubs cleanly whenever they stay
/// resident, while modules whose hardware probe exits `NO_RESIDENT_END`
/// (such as `DEV9` without an expansion bay) leave our offline stub linked so
/// dependent network modules resolve without `unres > 0`.
#[must_use]
pub fn build_netstubs_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_ret_zero = b.asm.new_label();
    let lbl_ret_neg1 = b.asm.new_label();

    let dev9_exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_ret_zero), // RegisterIntrHandler
        (0x05, lbl_ret_zero), // DmaTransfer
        (0x06, lbl_ret_zero), // Shutdown
        (0x07, lbl_ret_zero), // IntrEnable
        (0x08, lbl_ret_zero), // IntrDisable
        (0x09, lbl_ret_neg1), // GetEEPROM (no hardware EEPROM)
        (0x0A, lbl_ret_zero), // LEDControl
        (0x0B, lbl_ret_zero), // RegisterShutdownCb
        (0x0C, lbl_ret_zero), // RegisterPreDmaCb
        (0x0D, lbl_ret_zero), // RegisterPostDmaCb
        (0x0E, lbl_ret_zero),
        (0x0F, lbl_ret_zero),
    ]);
    let exp_dev9 = b.emit_export_table(EXPORT_NAME_DEV9, 0x0100, &dev9_exports);

    let mut netcnf_entries = vec![(0x00, lbl_start)];
    for idx in 0x04..=0x14 {
        netcnf_entries.push((idx, lbl_ret_neg1));
    }
    let netcnf_exports = sparse_exports(&netcnf_entries);
    let exp_netcnf = b.emit_export_table(EXPORT_NAME_NETCNF, 0x0100, &netcnf_exports);

    let mut inetctl_entries = vec![(0x00, lbl_start)];
    for idx in 0x04..=0x10 {
        inetctl_entries.push((idx, lbl_ret_neg1));
    }
    let inetctl_exports = sparse_exports(&inetctl_entries);
    let exp_inetctl = b.emit_export_table(EXPORT_NAME_INETCTL, 0x0100, &inetctl_exports);

    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];

    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    for exp in [exp_dev9, exp_netcnf, exp_inetctl] {
        b.la_reloc(reg::A0, exp);
        b.jal_reloc(imp_reg_lib);
        b.asm.nop();
    }
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_ret_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_ret_neg1);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `EESYNC` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP EESYNC").
///
/// Installs a `LOADCORE` post-boot callback (`14h`) that calls `SIFMAN` export
/// `18h` (`sceSifSetSMFlag(0x40000)`), signaling IOP boot completion to the EE.
#[must_use]
pub fn build_eesync_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_cb = b.asm.new_label();

    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x14]);
    let imp_reg_postboot = lc_stubs[0];
    let sm_stubs = b.emit_import_table(EXPORT_NAME_SIFMAN, 0x0101, &[0x18]);
    let imp_set_smflg = sm_stubs[0];

    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.la_reloc(reg::A0, lbl_cb);
    b.asm.addiu(reg::A1, reg::ZERO, 2);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_reg_postboot);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Post-boot callback: `sceSifSetSMFlag(0x40000)`.
    b.asm.bind(lbl_cb);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.asm.li32(reg::A0, 0x0004_0000);
    b.jal_reloc(imp_set_smflg);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Unused-import guard for `IOP_ROM_BASE` (used indirectly via `iop_state`).
#[allow(dead_code)]
const _ROM_BASE_CHECK: u32 = IOP_ROM_BASE;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::irx::relocate_irx_elf;

    #[test]
    fn loadcore_flush_icache_masks_iec_during_cache_isolation() {
        let lc = relocate_irx_elf(&build_loadcore_irx(), 0x0001_0000).expect("LOADCORE");
        let words: Vec<u32> =
            lc.image.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        // `addiu $t4, $zero, -2` (`~1`) clears `COP0.SR.IEc` before setting `SR.IsC` (`0x10000`).
        let addiu_t4_neg2 = 0x240C_FFFEu32;
        let and_t5_t3_t4 = 0x016C_6824u32;
        assert!(
            words.windows(2).any(|w| w == [addiu_t4_neg2, and_t5_t3_t4]),
            "LOADCORE FlushIcache must mask COP0.SR.IEc while SR.IsC is active"
        );
    }
}
