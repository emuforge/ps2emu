//! Cooperative IOP threading (`THREADMAN`: `thbase` and `thsemap`) and VBlank
//! interrupt manager (`VBLANK`: `vblank`), assembled deterministically into
//! relocatable ELF32 MIPS I (R3000A) IRX modules from Rust source
//! (`docs/hw/bios.md`).
//!
//! Boundary export indices and names follow pinned `ps2tek` ("BIOS IOP
//! THREADMAN", "BIOS IOP THBASE", "BIOS IOP THSEMAP", "BIOS IOP VBLANK") and
//! pinned `ps2autotests` (`tests/kernel/iop/thread/{create,stat,cancelwakeup}.c`).
//! Exact retail error codes and `iop_thread_t` / `iop_thread_info_t` /
//! `iop_sema_t` / `iop_sema_info_t` struct layouts not specified in `ps2tek`
//! are provisional and will be verified against `ps2autotests` and boundary runs.
//!
//! Every MIPS I load (`lw`, `lh`, `lhu`, `lb`, `lbu`, `mfc0`) respects the
//! R3000A load-delay slot.

use crate::iop_kernel::sparse_exports;
use crate::iop_state::{
    IOP_I_MASK, IOP_I_STAT, STATE_INTR_DEPTH, STATE_INTR_TABLE, STATE_TH_ALARM_TABLE,
    STATE_TH_CUR_TID, STATE_TH_READY_SEQ, STATE_TH_SEMA_TABLE, STATE_TH_SYS_STATUS,
    STATE_TH_SYSTIME_HI, STATE_TH_SYSTIME_LO, STATE_TH_TCB_TABLE, STATE_TH_TICK_FN,
    STATE_VBLANK_END_CNT, STATE_VBLANK_HANDLERS, STATE_VBLANK_POLL_FN, STATE_VBLANK_START_CNT,
    STATE_VBLANK_STATE, STATE_VBLANK_WAITERS,
};
use crate::irx::{
    EXPORT_NAME_LOADCORE, EXPORT_NAME_SYSMEM, EXPORT_NAME_THBASE, EXPORT_NAME_THSEMAP,
    EXPORT_NAME_VBLANK, IrxBuilder,
};
use crate::mips::reg;

// ---------------------------------------------------------------------------
// Internal THREADMAN TCB layout (32 slots x 128 bytes at `STATE_TH_TCB_TABLE`).
// Slot 0 is unused; slot 1 is the boot/idle thread (priority 126).
// ---------------------------------------------------------------------------

const TCB_STATUS: i16 = 0x00;
const TCB_ATTR: i16 = 0x04;
const TCB_OPTION: i16 = 0x08;
const TCB_ENTRY: i16 = 0x0C;
const TCB_STACK_BASE: i16 = 0x10;
const TCB_STACK_SIZE: i16 = 0x14;
const TCB_INIT_PRIO: i16 = 0x18;
const TCB_CUR_PRIO: i16 = 0x1C;
const TCB_WAIT_TYPE: i16 = 0x20;
const TCB_WAIT_ID: i16 = 0x24;
const TCB_WAKEUP_CNT: i16 = 0x28;
const TCB_DELAY_LO: i16 = 0x2C;
const TCB_DELAY_HI: i16 = 0x30;
const TCB_READY_SEQ: i16 = 0x34;
const TCB_CTX_S0: i16 = 0x38;
const TCB_CTX_S1: i16 = 0x3C;
const TCB_CTX_S2: i16 = 0x40;
const TCB_CTX_S3: i16 = 0x44;
const TCB_CTX_S4: i16 = 0x48;
const TCB_CTX_S5: i16 = 0x4C;
const TCB_CTX_S6: i16 = 0x50;
const TCB_CTX_S7: i16 = 0x54;
const TCB_CTX_GP: i16 = 0x58;
const TCB_CTX_SP: i16 = 0x5C;
const TCB_CTX_FP: i16 = 0x60;
const TCB_CTX_RA: i16 = 0x64;
const TCB_CTX_PC: i16 = 0x68;
const TCB_CTX_A0: i16 = 0x6C;
const TCB_CTX_A1: i16 = 0x70;
const TCB_CTX_V0: i16 = 0x74;
const TCB_IS_FRESH: i16 = 0x78;

/// Thread is currently executing.
const THS_RUN: i16 = 0x01;
/// Thread is runnable in its priority queue.
const THS_READY: i16 = 0x02;
/// Thread is blocked in `SleepThread`, `DelayThread`, or `WaitSema`.
const THS_WAIT: i16 = 0x04;
/// Thread has been created or exited and awaits `StartThread`.
const THS_DORMANT: i16 = 0x10;

/// Wait type: blocked in `SleepThread`.
const WAIT_SLEEP: i16 = 1;
/// Wait type: blocked in `DelayThread`.
const WAIT_DELAY: i16 = 2;
/// Wait type: blocked in `WaitSema`.
const WAIT_SEMA: i16 = 3;

/// Default priority of Thread 1 (boot/idle loop).
const IDLE_THREAD_PRIO: i16 = 126;

// ---------------------------------------------------------------------------
// Internal semaphore table layout (32 slots x 32 bytes at `STATE_TH_SEMA_TABLE`).
// ---------------------------------------------------------------------------

const SEMA_IN_USE: i16 = 0x00;
const SEMA_ATTR: i16 = 0x04;
const SEMA_OPTION: i16 = 0x08;
const SEMA_INIT: i16 = 0x0C;
const SEMA_MAX: i16 = 0x10;
const SEMA_CUR: i16 = 0x14;
const SEMA_WAIT_CNT: i16 = 0x18;

// ---------------------------------------------------------------------------
// Internal alarm table layout (16 slots x 32 bytes at `STATE_TH_ALARM_TABLE`).
// ---------------------------------------------------------------------------

const ALARM_ACTIVE: i16 = 0x00;
const ALARM_TARGET_LO: i16 = 0x04;
const ALARM_TARGET_HI: i16 = 0x08;
const ALARM_CB: i16 = 0x0C;
const ALARM_ARG: i16 = 0x10;

// ---------------------------------------------------------------------------
// Internal VBLANK table layouts (`STATE_VBLANK_HANDLERS`, `STATE_VBLANK_WAITERS`).
// ---------------------------------------------------------------------------

const VB_HANDLER: i16 = 0x00;
const VB_ARG: i16 = 0x04;
const VB_PRIO: i16 = 0x08;
const VB_END_FLAG: i16 = 0x0C;

const VBW_TID: i16 = 0x00;
const VBW_END_FLAG: i16 = 0x04;

/// Approximate IOP clock ticks per microsecond (36.864 MHz rounded to 37 so
/// `USec2SysClock` and `SysClock2USec` round-trip exactly without clobbering
/// `HI`/`LO`).
const TICKS_PER_USEC_SEC: u32 = 37_000_000;

/// Builds the `THREADMAN` relocatable ELF32 IRX exporting both `"thbase"`
/// (`v0102`) and `"thsemap"` (`v0101`) (`ps2tek`, "BIOS IOP THREADMAN").
///
/// Implements cooperative strict-priority IOP threads (`1..=31`, Thread 1 =
/// boot/idle at priority 126), stack allocation via `SYSMEM 04h`/`05h`, full
/// R3000A callee-saved switch context save/restore, sleep/wakeup with
/// `wakeup_count`, delays, monotonic system clock, alarms, counting semaphores,
/// and the `STATE_TH_TICK_FN` hook polled by `LOADCORE`'s idle loop.
#[must_use]
pub fn build_threadman_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();

    // `thbase` export labels.
    let lbl_start = b.asm.new_label();
    let lbl_create_th = b.asm.new_label();
    let lbl_delete_th = b.asm.new_label();
    let lbl_start_th = b.asm.new_label();
    let lbl_start_th_args = b.asm.new_label();
    let lbl_exit_th = b.asm.new_label();
    let lbl_exit_del_th = b.asm.new_label();
    let lbl_term_th = b.asm.new_label();
    let lbl_chg_prio = b.asm.new_label();
    let lbl_ichg_prio = b.asm.new_label();
    let lbl_rot_q = b.asm.new_label();
    let lbl_irot_q = b.asm.new_label();
    let lbl_rel_wait = b.asm.new_label();
    let lbl_irel_wait = b.asm.new_label();
    let lbl_get_tid = b.asm.new_label();
    let lbl_chk_stack = b.asm.new_label();
    let lbl_refer_th = b.asm.new_label();
    let lbl_sleep_th = b.asm.new_label();
    let lbl_wake_th = b.asm.new_label();
    let lbl_iwake_th = b.asm.new_label();
    let lbl_cancel_wake = b.asm.new_label();
    let lbl_delay_th = b.asm.new_label();
    let lbl_get_systime = b.asm.new_label();
    let lbl_set_alarm = b.asm.new_label();
    let lbl_cancel_alarm = b.asm.new_label();
    let lbl_usec2clk = b.asm.new_label();
    let lbl_clk2usec = b.asm.new_label();
    let lbl_get_sys_stat = b.asm.new_label();

    // `thsemap` export labels.
    let lbl_sema_start = b.asm.new_label();
    let lbl_create_sema = b.asm.new_label();
    let lbl_delete_sema = b.asm.new_label();
    let lbl_signal_sema = b.asm.new_label();
    let lbl_isignal_sema = b.asm.new_label();
    let lbl_wait_sema = b.asm.new_label();
    let lbl_poll_sema = b.asm.new_label();
    let lbl_refer_sema = b.asm.new_label();

    // Internal scheduler & arithmetic helpers.
    let lbl_tick = b.asm.new_label();
    let lbl_resched = b.asm.new_label();
    let sub_next_seq = b.asm.new_label();
    let sub_usec_to_ticks = b.asm.new_label();
    let sub_div64_u32 = b.asm.new_label();
    let sub_start_common = b.asm.new_label();

    let thbase_exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_create_th),
        (0x05, lbl_delete_th),
        (0x06, lbl_start_th),
        (0x07, lbl_start_th_args),
        (0x08, lbl_exit_th),
        (0x09, lbl_exit_del_th),
        (0x0A, lbl_term_th),
        (0x0B, lbl_term_th),
        (0x0E, lbl_chg_prio),
        (0x0F, lbl_ichg_prio),
        (0x10, lbl_rot_q),
        (0x11, lbl_irot_q),
        (0x12, lbl_rel_wait),
        (0x13, lbl_irel_wait),
        (0x14, lbl_get_tid),
        (0x15, lbl_chk_stack),
        (0x16, lbl_refer_th),
        (0x17, lbl_refer_th),
        (0x18, lbl_sleep_th),
        (0x19, lbl_wake_th),
        (0x1A, lbl_iwake_th),
        (0x1B, lbl_cancel_wake),
        (0x1C, lbl_cancel_wake),
        (0x21, lbl_delay_th),
        (0x22, lbl_get_systime),
        (0x23, lbl_set_alarm),
        (0x24, lbl_set_alarm),
        (0x25, lbl_cancel_alarm),
        (0x26, lbl_cancel_alarm),
        (0x27, lbl_usec2clk),
        (0x28, lbl_clk2usec),
        (0x29, lbl_get_sys_stat),
    ]);
    let exp_thbase = b.emit_export_table(EXPORT_NAME_THBASE, 0x0102, &thbase_exports);

    let thsemap_exports = sparse_exports(&[
        (0x00, lbl_sema_start),
        (0x04, lbl_create_sema),
        (0x05, lbl_delete_sema),
        (0x06, lbl_signal_sema),
        (0x07, lbl_isignal_sema),
        (0x08, lbl_wait_sema),
        (0x09, lbl_poll_sema),
        (0x0B, lbl_refer_sema),
        (0x0C, lbl_refer_sema),
    ]);
    let exp_thsemap = b.emit_export_table(EXPORT_NAME_THSEMAP, 0x0101, &thsemap_exports);

    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];
    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04, 0x05]);
    let imp_sysmem_alloc = sm_stubs[0];
    let imp_sysmem_free = sm_stubs[1];

    // ------------------------------------------------------------------------
    // 00h _start: seed Thread 1 (boot/idle, priority 126), install
    // `STATE_TH_TICK_FN`, and register both `"thbase"` and `"thsemap"`.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);

    // Thread 1 TCB at `STATE_TH_TCB_TABLE + 128`.
    b.asm.addiu(reg::T0, reg::ZERO, STATE_TH_TCB_TABLE + 128);
    b.asm.addiu(reg::T1, reg::ZERO, THS_RUN);
    b.asm.sw(reg::T1, reg::T0, TCB_STATUS);
    b.asm.addiu(reg::T1, reg::ZERO, IDLE_THREAD_PRIO);
    b.asm.sw(reg::T1, reg::T0, TCB_INIT_PRIO);
    b.asm.sw(reg::T1, reg::T0, TCB_CUR_PRIO);
    b.asm.li32(reg::T1, 0x001F_0000);
    b.asm.sw(reg::T1, reg::T0, TCB_STACK_BASE);
    b.asm.li32(reg::T1, 0x0001_0000);
    b.asm.sw(reg::T1, reg::T0, TCB_STACK_SIZE);
    b.asm.sw(reg::GP, reg::T0, TCB_CTX_GP);
    b.asm.sw(reg::SP, reg::T0, TCB_CTX_SP);

    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.sw(reg::T1, reg::ZERO, STATE_TH_READY_SEQ);

    b.la_reloc(reg::T0, lbl_tick);
    b.asm.sw(reg::T0, reg::ZERO, STATE_TH_TICK_FN);

    b.la_reloc(reg::A0, exp_thbase);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.la_reloc(reg::A0, exp_thsemap);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();

    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_sema_start);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 04h` CreateThread($a0 = iop_thread_t*) -> tid (2..=31) | -1
    // Provisional layout: { attr(+0), option(+4), thread(+8), stacksize(+12), priority(+16) }.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_create_th);
    let ct_fail = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.mov(reg::S0, reg::A0);
    b.asm.beq(reg::S0, reg::ZERO, ct_fail);
    b.asm.nop();

    // Validate attr (reject top-6-bit invalid masks like ~0), entry, stacksize, priority.
    b.asm.lw(reg::T0, reg::S0, 0); // attr
    b.asm.lw(reg::T1, reg::S0, 8); // entry
    b.asm.lw(reg::T2, reg::S0, 12); // stacksize
    b.asm.lw(reg::T3, reg::S0, 16); // priority
    b.asm.li32(reg::T4, 0xFC00_0000); // fills load-delay slot
    b.asm.and(reg::T5, reg::T0, reg::T4);
    b.asm.bne(reg::T5, reg::ZERO, ct_fail);
    b.asm.nop();
    // entry != 0 && (entry & 3) == 0 && entry < 0xC000_0000.
    b.asm.beq(reg::T1, reg::ZERO, ct_fail);
    b.asm.nop();
    b.asm.andi(reg::T5, reg::T1, 3);
    b.asm.bne(reg::T5, reg::ZERO, ct_fail);
    b.asm.nop();
    b.asm.li32(reg::T4, 0xC000_0000);
    b.asm.sltu(reg::T5, reg::T1, reg::T4);
    b.asm.beq(reg::T5, reg::ZERO, ct_fail);
    b.asm.nop();
    // 1 <= priority <= 126.
    b.asm.blez(reg::T3, ct_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T5, reg::T3, 127);
    b.asm.beq(reg::T5, reg::ZERO, ct_fail);
    b.asm.nop();
    // 0 < stacksize < 0x0018_0000.
    b.asm.blez(reg::T2, ct_fail);
    b.asm.nop();
    b.asm.li32(reg::T4, 0x0018_0000);
    b.asm.sltu(reg::T5, reg::T2, reg::T4);
    b.asm.beq(reg::T5, reg::ZERO, ct_fail);
    b.asm.nop();

    // Round stack size up to 256-byte boundary (`(sz + 0xFF) & !0xFF`).
    b.asm.addiu(reg::S1, reg::T2, 0xFF);
    b.asm.addiu(reg::T4, reg::ZERO, -256);
    b.asm.and(reg::S1, reg::S1, reg::T4);

    // Find a free TCB slot in `2..=31`.
    b.asm.addiu(reg::S2, reg::ZERO, 2);
    let ct_scan = b.asm.here();
    let ct_slot_ok = b.asm.new_label();
    b.asm.sltiu(reg::T4, reg::S2, 32);
    b.asm.beq(reg::T4, reg::ZERO, ct_fail);
    b.asm.nop();
    b.asm.sll(reg::S3, reg::S2, 7);
    b.asm.addiu(reg::S3, reg::S3, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T5, reg::S3, TCB_STATUS);
    b.asm.nop();
    b.asm.beq(reg::T5, reg::ZERO, ct_slot_ok);
    b.asm.nop();
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, ct_scan);
    b.asm.nop();

    // Allocate thread stack via `SYSMEM 04h` (mode 0 first-fit).
    b.asm.bind(ct_slot_ok);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.mov(reg::A1, reg::S1);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_sysmem_alloc);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, ct_fail);
    b.asm.nop();

    // Zero the 128-byte TCB slot before populating fields.
    b.asm.mov(reg::T0, reg::S3);
    b.asm.addiu(reg::T1, reg::S3, 128);
    let ct_zero = b.asm.here();
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.bne(reg::T0, reg::T1, ct_zero);
    b.asm.sw(reg::ZERO, reg::T0, -4); // branch delay slot

    b.asm.lw(reg::T0, reg::S0, 0); // attr
    b.asm.lw(reg::T1, reg::S0, 4); // option
    b.asm.lw(reg::T2, reg::S0, 8); // entry
    b.asm.lw(reg::T3, reg::S0, 16); // priority
    b.asm.addiu(reg::T4, reg::ZERO, THS_DORMANT);
    b.asm.sw(reg::T4, reg::S3, TCB_STATUS);
    b.asm.sw(reg::T0, reg::S3, TCB_ATTR);
    b.asm.sw(reg::T1, reg::S3, TCB_OPTION);
    b.asm.sw(reg::T2, reg::S3, TCB_ENTRY);
    b.asm.sw(reg::V0, reg::S3, TCB_STACK_BASE);
    b.asm.sw(reg::S1, reg::S3, TCB_STACK_SIZE);
    b.asm.sw(reg::T3, reg::S3, TCB_INIT_PRIO);
    b.asm.sw(reg::T3, reg::S3, TCB_CUR_PRIO);
    b.asm.sw(reg::GP, reg::S3, TCB_CTX_GP);

    b.asm.mov(reg::V0, reg::S2); // return tid
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(ct_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 05h` DeleteThread($a0 = tid) -> 0 | -1
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_delete_th);
    let dt_fail = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    // Reject tid < 2, tid >= 32, tid == cur_tid, or status != THS_DORMANT.
    b.asm.sltiu(reg::T0, reg::A0, 2);
    b.asm.bne(reg::T0, reg::ZERO, dt_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, dt_fail);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.sll(reg::S0, reg::A0, 7); // fills load-delay slot of $t1
    b.asm.beq(reg::A0, reg::T1, dt_fail);
    b.asm.nop();
    b.asm.addiu(reg::S0, reg::S0, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::S0, TCB_STATUS);
    b.asm.addiu(reg::T3, reg::ZERO, THS_DORMANT);
    b.asm.bne(reg::T2, reg::T3, dt_fail);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S0, TCB_STACK_BASE);
    b.asm.sw(reg::ZERO, reg::S0, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::S0, TCB_STACK_BASE);
    let dt_no_stk = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, dt_no_stk);
    b.asm.nop();
    b.jal_reloc(imp_sysmem_free);
    b.asm.nop();
    b.asm.bind(dt_no_stk);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(dt_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 06h` StartThread($a0 = tid, $a1 = arg) -> 0 | -1
    // `thbase 07h` StartThreadArgs($a0 = tid, $a1 = args, $a2 = argp) -> 0 | -1
    // Leaf-style (preserves `$s0..$s7, $gp, $sp, $fp, $ra`) and tail-jumps to `lbl_resched`.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_start_th);
    b.asm.mov(reg::A2, reg::ZERO);
    b.asm.mov(reg::T8, reg::ZERO); // is_args = 0
    b.asm.beq(reg::ZERO, reg::ZERO, sub_start_common);
    b.asm.nop();

    b.asm.bind(lbl_start_th_args);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // is_args = 1

    b.asm.bind(sub_start_common);
    let st_fail = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 2);
    b.asm.bne(reg::T0, reg::ZERO, st_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, st_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.addiu(reg::T3, reg::ZERO, THS_DORMANT);
    b.asm.bne(reg::T2, reg::T3, st_fail);
    b.asm.nop();

    b.asm.lw(reg::T2, reg::T1, TCB_INIT_PRIO);
    b.asm.lw(reg::T3, reg::T1, TCB_STACK_BASE);
    b.asm.lw(reg::T4, reg::T1, TCB_STACK_SIZE);
    b.asm.addiu(reg::T5, reg::ZERO, THS_READY);
    b.asm.sw(reg::T5, reg::T1, TCB_STATUS);
    b.asm.sw(reg::T2, reg::T1, TCB_CUR_PRIO);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_ID);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAKEUP_CNT);
    b.asm.sw(reg::GP, reg::T1, TCB_CTX_GP);
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sw(reg::T5, reg::T1, TCB_IS_FRESH);

    // Initial stack pointer: `(stack_base + stack_size - 32) & !7`.
    b.asm.addu(reg::T5, reg::T3, reg::T4);
    b.asm.addiu(reg::T5, reg::T5, -32);
    b.asm.addiu(reg::T6, reg::ZERO, -8);
    b.asm.and(reg::T5, reg::T5, reg::T6);

    // For StartThreadArgs with `0 < args <= 256` and `argp != 0`, copy args onto stack.
    let st_direct_args = b.asm.new_label();
    b.asm.beq(reg::T8, reg::ZERO, st_direct_args);
    b.asm.nop();
    b.asm.blez(reg::A1, st_direct_args);
    b.asm.nop();
    b.asm.beq(reg::A2, reg::ZERO, st_direct_args);
    b.asm.nop();
    b.asm.sltiu(reg::T6, reg::A1, 257);
    b.asm.beq(reg::T6, reg::ZERO, st_direct_args);
    b.asm.nop();
    // Reserve 8-byte aligned space on new stack and copy `args` bytes from `argp`.
    b.asm.addiu(reg::T6, reg::A1, 7);
    b.asm.addiu(reg::T7, reg::ZERO, -8);
    b.asm.and(reg::T6, reg::T6, reg::T7);
    b.asm.subu(reg::T5, reg::T5, reg::T6); // dst = arg copy base
    b.asm.mov(reg::T6, reg::T5); // dst cursor
    b.asm.mov(reg::T7, reg::A2); // src cursor
    b.asm.mov(reg::T9, reg::A1); // count
    let st_copy = b.asm.here();
    b.asm.lbu(reg::T2, reg::T7, 0);
    b.asm.addiu(reg::T7, reg::T7, 1); // fills load-delay slot of $t2
    b.asm.sb(reg::T2, reg::T6, 0);
    b.asm.addiu(reg::T9, reg::T9, -1);
    b.asm.bne(reg::T9, reg::ZERO, st_copy);
    b.asm.addiu(reg::T6, reg::T6, 1); // branch delay slot
    b.asm.mov(reg::A2, reg::T5); // pass stack copy pointer in $a1
    b.asm.addiu(reg::T5, reg::T5, -32); // caller arg frame below copied args

    b.asm.bind(st_direct_args);
    b.asm.sw(reg::T5, reg::T1, TCB_CTX_SP);
    b.asm.sw(reg::A1, reg::T1, TCB_CTX_A0);
    b.asm.sw(reg::A2, reg::T1, TCB_CTX_A1);

    // Assign fresh FIFO sequence number and reschedule!
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T1, TCB_READY_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();

    b.asm.bind(st_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 08h` ExitThread(): marks current thread DORMANT and reschedules.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_exit_th);
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::T0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.addiu(reg::T2, reg::ZERO, THS_DORMANT);
    b.asm.sw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_ID);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAKEUP_CNT);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 09h` ExitDeleteThread(): frees own stack, clears slot, reschedules.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_exit_del_th);
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.addiu(reg::T1, reg::ZERO, 1); // fills load-delay slot of $t0
    let edt_keep = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, edt_keep);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::T0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::A0, reg::T1, TCB_STACK_BASE);
    b.asm.sw(reg::ZERO, reg::T1, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T1, TCB_STACK_BASE);
    let edt_no_stk = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, edt_no_stk);
    b.asm.nop();
    b.jal_reloc(imp_sysmem_free);
    b.asm.nop();
    b.asm.bind(edt_no_stk);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();
    b.asm.bind(edt_keep);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 0Ah`/`0Bh` TerminateThread / iTerminateThread($a0 = tid) -> 0 | -1
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_term_th);
    let tt_fail = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, 2);
    b.asm.bne(reg::T0, reg::ZERO, tt_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, tt_fail);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.sll(reg::T2, reg::A0, 7);
    b.asm.beq(reg::A0, reg::T1, tt_fail);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T2, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T3, reg::T2, TCB_STATUS);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, tt_fail);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::ZERO, THS_DORMANT);
    b.asm.beq(reg::T3, reg::T4, tt_fail);
    b.asm.nop();
    // If waiting on a semaphore, decrement `sema.wait_count`.
    let tt_not_sema = b.asm.new_label();
    b.asm.addiu(reg::T5, reg::ZERO, THS_WAIT);
    b.asm.bne(reg::T3, reg::T5, tt_not_sema);
    b.asm.nop();
    b.asm.lw(reg::T5, reg::T2, TCB_WAIT_TYPE);
    b.asm.lw(reg::T6, reg::T2, TCB_WAIT_ID);
    b.asm.addiu(reg::T7, reg::ZERO, WAIT_SEMA);
    b.asm.bne(reg::T5, reg::T7, tt_not_sema);
    b.asm.nop();
    b.asm.sll(reg::T6, reg::T6, 5);
    b.asm.addiu(reg::T6, reg::T6, STATE_TH_SEMA_TABLE);
    b.asm.lw(reg::T7, reg::T6, SEMA_WAIT_CNT);
    b.asm.nop();
    b.asm.blez(reg::T7, tt_not_sema);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::T7, -1);
    b.asm.sw(reg::T7, reg::T6, SEMA_WAIT_CNT);
    b.asm.bind(tt_not_sema);
    b.asm.sw(reg::T4, reg::T2, TCB_STATUS); // THS_DORMANT
    b.asm.sw(reg::ZERO, reg::T2, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T2, TCB_WAIT_ID);
    b.asm.sw(reg::ZERO, reg::T2, TCB_WAKEUP_CNT);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(tt_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 0Eh`/`0Fh` ChangeThreadPriority / iChangeThreadPriority($a0 = tid, $a1 = prio)
    // ------------------------------------------------------------------------
    let chg_prio_body = b.asm.new_label();
    b.asm.bind(lbl_chg_prio);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // do_resched = 1
    b.asm.beq(reg::ZERO, reg::ZERO, chg_prio_body);
    b.asm.nop();
    b.asm.bind(lbl_ichg_prio);
    b.asm.mov(reg::T8, reg::ZERO); // do_resched = 0

    b.asm.bind(chg_prio_body);
    let cp_fail = b.asm.new_label();
    let cp_have_tid = b.asm.new_label();
    b.asm.bne(reg::A0, reg::ZERO, cp_have_tid);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.bind(cp_have_tid);
    b.asm.blez(reg::A0, cp_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, cp_fail);
    b.asm.nop();
    b.asm.blez(reg::A1, cp_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A1, 127);
    b.asm.beq(reg::T0, reg::ZERO, cp_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.addiu(reg::T3, reg::ZERO, THS_DORMANT);
    b.asm.beq(reg::T2, reg::ZERO, cp_fail);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::T3, cp_fail);
    b.asm.nop();
    b.asm.sw(reg::A1, reg::T1, TCB_CUR_PRIO);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T1, TCB_READY_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T8, reg::ZERO, lbl_resched);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(cp_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 10h`/`11h` RotateThreadReadyQueue / iRotateThreadReadyQueue($a0 = prio)
    // ------------------------------------------------------------------------
    let rot_body = b.asm.new_label();
    b.asm.bind(lbl_rot_q);
    b.asm.addiu(reg::T8, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, rot_body);
    b.asm.nop();
    b.asm.bind(lbl_irot_q);
    b.asm.mov(reg::T8, reg::ZERO);

    b.asm.bind(rot_body);
    let rot_have_prio = b.asm.new_label();
    b.asm.bne(reg::A0, reg::ZERO, rot_have_prio);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::T0, 7);
    b.asm.addiu(reg::T0, reg::T0, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::A0, reg::T0, TCB_CUR_PRIO);
    b.asm.nop();
    b.asm.bind(rot_have_prio);
    // Find runnable thread at `cur_prio == $a0` with smallest `ready_seq`.
    b.asm.mov(reg::T2, reg::ZERO); // best tcb ptr (0 = none)
    b.asm.addiu(reg::T3, reg::ZERO, -1); // best_seq = 0xFFFF_FFFF
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    let rot_scan = b.asm.here();
    let rot_next = b.asm.new_label();
    let rot_done_scan = b.asm.new_label();
    b.asm.sltiu(reg::T4, reg::T0, 32);
    b.asm.beq(reg::T4, reg::ZERO, rot_done_scan);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::T0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T4, reg::T1, TCB_STATUS);
    b.asm.lw(reg::T5, reg::T1, TCB_CUR_PRIO);
    b.asm.lw(reg::T6, reg::T1, TCB_READY_SEQ);
    b.asm.andi(reg::T7, reg::T4, (THS_RUN | THS_READY) as u16);
    b.asm.beq(reg::T7, reg::ZERO, rot_next);
    b.asm.nop();
    b.asm.bne(reg::T5, reg::A0, rot_next);
    b.asm.nop();
    let rot_take = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, rot_take);
    b.asm.nop();
    b.asm.sltu(reg::T7, reg::T6, reg::T3);
    b.asm.beq(reg::T7, reg::ZERO, rot_next);
    b.asm.nop();
    b.asm.bind(rot_take);
    b.asm.mov(reg::T2, reg::T1);
    b.asm.mov(reg::T3, reg::T6);
    b.asm.bind(rot_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, rot_scan);
    b.asm.nop();

    b.asm.bind(rot_done_scan);
    let rot_ret = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, rot_ret);
    b.asm.nop();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T2, TCB_READY_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.bind(rot_ret);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T8, reg::ZERO, lbl_resched);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 12h`/`13h` ReleaseWaitThread / iReleaseWaitThread($a0 = tid) -> 0 | -1
    // ------------------------------------------------------------------------
    let rw_body = b.asm.new_label();
    b.asm.bind(lbl_rel_wait);
    b.asm.addiu(reg::T8, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, rw_body);
    b.asm.nop();
    b.asm.bind(lbl_irel_wait);
    b.asm.mov(reg::T8, reg::ZERO);

    b.asm.bind(rw_body);
    let rw_fail = b.asm.new_label();
    b.asm.blez(reg::A0, rw_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, rw_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.addiu(reg::T3, reg::ZERO, THS_WAIT);
    b.asm.bne(reg::T2, reg::T3, rw_fail);
    b.asm.nop();
    // Decrement semaphore waiter count if waiting on a semaphore.
    let rw_not_sema = b.asm.new_label();
    b.asm.lw(reg::T4, reg::T1, TCB_WAIT_TYPE);
    b.asm.lw(reg::T5, reg::T1, TCB_WAIT_ID);
    b.asm.addiu(reg::T6, reg::ZERO, WAIT_SEMA);
    b.asm.bne(reg::T4, reg::T6, rw_not_sema);
    b.asm.nop();
    b.asm.sll(reg::T5, reg::T5, 5);
    b.asm.addiu(reg::T5, reg::T5, STATE_TH_SEMA_TABLE);
    b.asm.lw(reg::T6, reg::T5, SEMA_WAIT_CNT);
    b.asm.nop();
    b.asm.blez(reg::T6, rw_not_sema);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::T6, -1);
    b.asm.sw(reg::T6, reg::T5, SEMA_WAIT_CNT);
    b.asm.bind(rw_not_sema);
    b.asm.addiu(reg::T2, reg::ZERO, THS_READY);
    b.asm.sw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_ID);
    b.asm.addiu(reg::T2, reg::ZERO, -1);
    b.asm.sw(reg::T2, reg::T1, TCB_CTX_V0);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T1, TCB_READY_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T8, reg::ZERO, lbl_resched);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rw_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 14h` GetThreadId() -> cur_tid
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_get_tid);
    b.asm.lw(reg::V0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 15h` CheckThreadStack() -> remaining stack bytes
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_chk_stack);
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::T0, 7);
    b.asm.addiu(reg::T0, reg::T0, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T1, reg::T0, TCB_STACK_BASE);
    b.asm.nop();
    b.asm.subu(reg::V0, reg::SP, reg::T1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 16h`/`17h` ReferThreadStatus / iReferThreadStatus($a0 = tid, $a1 = info)
    // Provisional `iop_thread_info_t` layout (52 bytes):
    //   +00 attr, +04 option, +08 status, +0C entry, +10 stack, +14 stackSize,
    //   +18 gpReg, +1C initPriority, +20 currentPriority, +24 waitType,
    //   +28 waitId, +2C wakeupCount, +30 regContext
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_refer_th);
    let rt_fail = b.asm.new_label();
    let rt_have_tid = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, rt_fail);
    b.asm.nop();
    b.asm.bne(reg::A0, reg::ZERO, rt_have_tid);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.bind(rt_have_tid);
    b.asm.blez(reg::A0, rt_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, rt_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, rt_fail);
    b.asm.nop();

    b.asm.lw(reg::T3, reg::T1, TCB_ATTR);
    b.asm.lw(reg::T4, reg::T1, TCB_OPTION);
    b.asm.lw(reg::T5, reg::T1, TCB_ENTRY);
    b.asm.lw(reg::T6, reg::T1, TCB_STACK_BASE);
    b.asm.sw(reg::T3, reg::A1, 0x00);
    b.asm.sw(reg::T4, reg::A1, 0x04);
    b.asm.sw(reg::T2, reg::A1, 0x08);
    b.asm.sw(reg::T5, reg::A1, 0x0C);
    b.asm.sw(reg::T6, reg::A1, 0x10);

    b.asm.lw(reg::T3, reg::T1, TCB_STACK_SIZE);
    b.asm.lw(reg::T4, reg::T1, TCB_CTX_GP);
    b.asm.lw(reg::T5, reg::T1, TCB_INIT_PRIO);
    b.asm.lw(reg::T6, reg::T1, TCB_CUR_PRIO);
    b.asm.sw(reg::T3, reg::A1, 0x14);
    b.asm.sw(reg::T4, reg::A1, 0x18);
    b.asm.sw(reg::T5, reg::A1, 0x1C);
    b.asm.sw(reg::T6, reg::A1, 0x20);

    b.asm.lw(reg::T3, reg::T1, TCB_WAIT_TYPE);
    b.asm.lw(reg::T4, reg::T1, TCB_WAIT_ID);
    b.asm.lw(reg::T5, reg::T1, TCB_WAKEUP_CNT);
    b.asm.lw(reg::T6, reg::T1, TCB_CTX_SP);
    b.asm.sw(reg::T3, reg::A1, 0x24);
    b.asm.sw(reg::T4, reg::A1, 0x28);
    b.asm.sw(reg::T5, reg::A1, 0x2C);
    b.asm.sw(reg::T6, reg::A1, 0x30);

    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rt_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 18h` SleepThread() -> 0
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_sleep_th);
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::T0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_WAKEUP_CNT);
    b.asm.nop();
    let slp_block = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, slp_block);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.sw(reg::T2, reg::T1, TCB_WAKEUP_CNT);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(slp_block);
    b.asm.addiu(reg::T2, reg::ZERO, THS_WAIT);
    b.asm.sw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.addiu(reg::T2, reg::ZERO, WAIT_SLEEP);
    b.asm.sw(reg::T2, reg::T1, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_ID);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 19h`/`1Ah` WakeupThread / iWakeupThread($a0 = tid) -> 0 | -1
    // ------------------------------------------------------------------------
    let wk_body = b.asm.new_label();
    b.asm.bind(lbl_wake_th);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // resched = 1
    b.asm.beq(reg::ZERO, reg::ZERO, wk_body);
    b.asm.nop();
    b.asm.bind(lbl_iwake_th);
    b.asm.mov(reg::T8, reg::ZERO); // resched = 0

    b.asm.bind(wk_body);
    let wk_fail = b.asm.new_label();
    b.asm.blez(reg::A0, wk_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, wk_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.lw(reg::T3, reg::T1, TCB_WAIT_TYPE);
    b.asm.addiu(reg::T4, reg::ZERO, THS_DORMANT);
    b.asm.beq(reg::T2, reg::ZERO, wk_fail);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::T4, wk_fail);
    b.asm.nop();
    let wk_inc = b.asm.new_label();
    b.asm.addiu(reg::T4, reg::ZERO, THS_WAIT);
    b.asm.bne(reg::T2, reg::T4, wk_inc);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::ZERO, WAIT_SLEEP);
    b.asm.bne(reg::T3, reg::T4, wk_inc);
    b.asm.nop();
    // Sleeping thread: wake directly to THS_READY!
    b.asm.addiu(reg::T4, reg::ZERO, THS_READY);
    b.asm.sw(reg::T4, reg::T1, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_ID);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T1, TCB_READY_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T8, reg::ZERO, lbl_resched);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(wk_inc);
    b.asm.lw(reg::T5, reg::T1, TCB_WAKEUP_CNT);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, 1);
    b.asm.sw(reg::T5, reg::T1, TCB_WAKEUP_CNT);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(wk_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 1Bh`/`1Ch` CancelWakeupThread / iCancelWakeupThread($a0 = tid)
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_cancel_wake);
    let cw_fail = b.asm.new_label();
    let cw_have_tid = b.asm.new_label();
    b.asm.bne(reg::A0, reg::ZERO, cw_have_tid);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.bind(cw_have_tid);
    b.asm.blez(reg::A0, cw_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, cw_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.lw(reg::V0, reg::T1, TCB_WAKEUP_CNT);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, cw_fail);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAKEUP_CNT);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(cw_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 21h` DelayThread($a0 = usec) -> 0
    // Treats `$a0` as unsigned (so `DelayThread(~0)` waits indefinitely).
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_delay_th);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_usec_to_ticks); // ($v0 = lo, $v1 = hi)
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    // Ensure at least 1 tick delta so `DelayThread(0)` still yields cleanly.
    let dly_nz = b.asm.new_label();
    b.asm.or(reg::T0, reg::V0, reg::V1);
    b.asm.bne(reg::T0, reg::ZERO, dly_nz);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.bind(dly_nz);
    // target = systime + (v1:v0)
    b.asm.lw(reg::T2, reg::ZERO, STATE_TH_SYSTIME_LO);
    b.asm.lw(reg::T3, reg::ZERO, STATE_TH_SYSTIME_HI);
    b.asm.lw(reg::T4, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.addu(reg::T5, reg::T2, reg::V0); // target_lo
    b.asm.sltu(reg::T6, reg::T5, reg::T2); // carry
    b.asm.addu(reg::T7, reg::T3, reg::V1);
    b.asm.addu(reg::T7, reg::T7, reg::T6); // target_hi
    b.asm.sll(reg::T4, reg::T4, 7);
    b.asm.addiu(reg::T4, reg::T4, STATE_TH_TCB_TABLE);
    b.asm.sw(reg::T5, reg::T4, TCB_DELAY_LO);
    b.asm.sw(reg::T7, reg::T4, TCB_DELAY_HI);
    b.asm.addiu(reg::T0, reg::ZERO, THS_WAIT);
    b.asm.sw(reg::T0, reg::T4, TCB_STATUS);
    b.asm.addiu(reg::T0, reg::ZERO, WAIT_DELAY);
    b.asm.sw(reg::T0, reg::T4, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T4, TCB_WAIT_ID);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 22h` GetSystemTime($a0 = SysClock*) -> 0
    // Advances monotonic system time by 64 ticks so busy-wait loops observe progress.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_get_systime);
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_SYSTIME_LO);
    b.asm.lw(reg::T1, reg::ZERO, STATE_TH_SYSTIME_HI);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T0, 64);
    b.asm.sltu(reg::T3, reg::T2, reg::T0);
    b.asm.addu(reg::T1, reg::T1, reg::T3);
    b.asm.sw(reg::T2, reg::ZERO, STATE_TH_SYSTIME_LO);
    b.asm.sw(reg::T1, reg::ZERO, STATE_TH_SYSTIME_HI);
    let gst_null = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, gst_null);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::A0, 0);
    b.asm.sw(reg::T1, reg::A0, 4);
    b.asm.bind(gst_null);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 23h`/`24h` SetAlarm / iSetAlarm($a0 = clock, $a1 = cb, $a2 = arg)
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_set_alarm);
    let sa_fail = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, sa_fail);
    b.asm.nop();
    b.asm.beq(reg::A1, reg::ZERO, sa_fail);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, STATE_TH_ALARM_TABLE);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_TH_ALARM_TABLE + 512);
    let sa_scan = b.asm.here();
    let sa_found = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, sa_fail);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, ALARM_ACTIVE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, sa_found);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, sa_scan);
    b.asm.nop();

    b.asm.bind(sa_found);
    b.asm.lw(reg::T2, reg::A0, 0); // delta_lo
    b.asm.lw(reg::T3, reg::A0, 4); // delta_hi
    b.asm.lw(reg::T4, reg::ZERO, STATE_TH_SYSTIME_LO);
    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_SYSTIME_HI);
    b.asm.nop();
    b.asm.addu(reg::T6, reg::T4, reg::T2);
    b.asm.sltu(reg::T7, reg::T6, reg::T4);
    b.asm.addu(reg::T5, reg::T5, reg::T3);
    b.asm.addu(reg::T5, reg::T5, reg::T7);
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.sw(reg::T2, reg::T0, ALARM_ACTIVE);
    b.asm.sw(reg::T6, reg::T0, ALARM_TARGET_LO);
    b.asm.sw(reg::T5, reg::T0, ALARM_TARGET_HI);
    b.asm.sw(reg::A1, reg::T0, ALARM_CB);
    b.asm.sw(reg::A2, reg::T0, ALARM_ARG);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(sa_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 25h`/`26h` CancelAlarm / iCancelAlarm($a0 = cb, $a1 = arg)
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_cancel_alarm);
    let ca_fail = b.asm.new_label();
    b.asm.addiu(reg::T0, reg::ZERO, STATE_TH_ALARM_TABLE);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_TH_ALARM_TABLE + 512);
    let ca_scan = b.asm.here();
    let ca_next = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, ca_fail);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, ALARM_ACTIVE);
    b.asm.lw(reg::T3, reg::T0, ALARM_CB);
    b.asm.lw(reg::T4, reg::T0, ALARM_ARG);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, ca_next);
    b.asm.nop();
    b.asm.bne(reg::T3, reg::A0, ca_next);
    b.asm.nop();
    b.asm.bne(reg::T4, reg::A1, ca_next);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T0, ALARM_ACTIVE);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(ca_next);
    b.asm.addiu(reg::T0, reg::T0, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, ca_scan);
    b.asm.nop();
    b.asm.bind(ca_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 27h` USec2SysClock($a0 = usec, $a1 = SysClock*)
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_usec2clk);
    let u2c_done = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, u2c_done);
    b.asm.nop();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_usec_to_ticks);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::A1, 0);
    b.asm.sw(reg::V1, reg::A1, 4);
    b.asm.jr(reg::T9);
    b.asm.nop();
    b.asm.bind(u2c_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 28h` SysClock2USec($a0 = clock, $a1 = sec*, $a2 = usec*)
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_clk2usec);
    let c2u_ret = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, c2u_ret);
    b.asm.nop();
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::RA, reg::SP, 12);
    b.asm.mov(reg::S0, reg::A1); // sec_ptr
    b.asm.mov(reg::S1, reg::A2); // usec_ptr
    b.asm.lw(reg::A1, reg::A0, 0); // lo
    b.asm.lw(reg::A0, reg::A0, 4); // hi
    b.asm.li32(reg::A2, TICKS_PER_USEC_SEC);
    b.asm.bal(sub_div64_u32); // ($v0 = sec, $v1 = rem_ticks)
    b.asm.nop();
    b.asm.mov(reg::S2, reg::V1); // save rem_ticks
    let c2u_no_sec = b.asm.new_label();
    b.asm.beq(reg::S0, reg::ZERO, c2u_no_sec);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.bind(c2u_no_sec);
    let c2u_no_usec = b.asm.new_label();
    b.asm.beq(reg::S1, reg::ZERO, c2u_no_usec);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::ZERO, 37);
    b.asm.bal(sub_div64_u32); // ($v0 = usec)
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S1, 0);
    b.asm.bind(c2u_no_usec);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::RA, reg::SP, 12);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.bind(c2u_ret);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 29h` GetSystemStatusFlag() -> STATE_TH_SYS_STATUS
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_get_sys_stat);
    b.asm.lw(reg::V0, reg::ZERO, STATE_TH_SYS_STATUS);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 04h` CreateSema($a0 = iop_sema_t*) -> sid (1..=31) | -1
    // Provisional layout: { attr(+0), option(+4), initial(+8), max(+12) }.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_create_sema);
    let cs_fail = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, cs_fail);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A0, 0); // attr
    b.asm.lw(reg::T1, reg::A0, 4); // option
    b.asm.lw(reg::T2, reg::A0, 8); // initial
    b.asm.lw(reg::T3, reg::A0, 12); // max
    b.asm.nop();
    b.asm.blez(reg::T3, cs_fail); // max must be >= 1
    b.asm.nop();
    b.asm.bltz(reg::T2, cs_fail); // initial >= 0
    b.asm.nop();
    b.asm.slt(reg::T4, reg::T3, reg::T2); // max < initial?
    b.asm.bne(reg::T4, reg::ZERO, cs_fail);
    b.asm.nop();

    b.asm.addiu(reg::T4, reg::ZERO, 1); // sid 1..=31
    let cs_scan = b.asm.here();
    let cs_found = b.asm.new_label();
    b.asm.sltiu(reg::T5, reg::T4, 32);
    b.asm.beq(reg::T5, reg::ZERO, cs_fail);
    b.asm.nop();
    b.asm.sll(reg::T6, reg::T4, 5);
    b.asm.addiu(reg::T6, reg::T6, STATE_TH_SEMA_TABLE);
    b.asm.lw(reg::T7, reg::T6, SEMA_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T7, reg::ZERO, cs_found);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, cs_scan);
    b.asm.nop();

    b.asm.bind(cs_found);
    b.asm.addiu(reg::T7, reg::ZERO, 1);
    b.asm.sw(reg::T7, reg::T6, SEMA_IN_USE);
    b.asm.sw(reg::T0, reg::T6, SEMA_ATTR);
    b.asm.sw(reg::T1, reg::T6, SEMA_OPTION);
    b.asm.sw(reg::T2, reg::T6, SEMA_INIT);
    b.asm.sw(reg::T3, reg::T6, SEMA_MAX);
    b.asm.sw(reg::T2, reg::T6, SEMA_CUR);
    b.asm.sw(reg::ZERO, reg::T6, SEMA_WAIT_CNT);
    b.asm.mov(reg::V0, reg::T4);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(cs_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 05h` DeleteSema($a0 = sid) -> 0 | -1
    // Wakes any waiting threads with error `-1`, frees slot, and reschedules.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_delete_sema);
    let ds_fail = b.asm.new_label();
    b.asm.blez(reg::A0, ds_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, ds_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_SEMA_TABLE);
    b.asm.lw(reg::T2, reg::T1, SEMA_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, ds_fail);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, SEMA_IN_USE);
    b.asm.sw(reg::ZERO, reg::T1, SEMA_WAIT_CNT);

    // Wake every thread blocked on this semaphore with `-1`.
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    let ds_wake_loop = b.asm.here();
    let ds_wake_next = b.asm.new_label();
    let ds_wake_done = b.asm.new_label();
    b.asm.sltiu(reg::T2, reg::T0, 32);
    b.asm.beq(reg::T2, reg::ZERO, ds_wake_done);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::T0, 7);
    b.asm.addiu(reg::T3, reg::T3, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T4, reg::T3, TCB_STATUS);
    b.asm.lw(reg::T5, reg::T3, TCB_WAIT_TYPE);
    b.asm.lw(reg::T6, reg::T3, TCB_WAIT_ID);
    b.asm.addiu(reg::T7, reg::ZERO, THS_WAIT);
    b.asm.bne(reg::T4, reg::T7, ds_wake_next);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::ZERO, WAIT_SEMA);
    b.asm.bne(reg::T5, reg::T7, ds_wake_next);
    b.asm.nop();
    b.asm.bne(reg::T6, reg::A0, ds_wake_next);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::ZERO, THS_READY);
    b.asm.sw(reg::T7, reg::T3, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T3, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T3, TCB_WAIT_ID);
    b.asm.addiu(reg::T7, reg::ZERO, -1);
    b.asm.sw(reg::T7, reg::T3, TCB_CTX_V0);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T3, TCB_READY_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.bind(ds_wake_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, ds_wake_loop);
    b.asm.nop();

    b.asm.bind(ds_wake_done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();
    b.asm.bind(ds_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 06h`/`07h` SignalSema / iSignalSema($a0 = sid) -> 0 | -1
    // Wakes the highest-priority waiter (tie-broken by FIFO `ready_seq`).
    // `SignalSema` reschedules; `iSignalSema` marks waiter `THS_READY` only.
    // ------------------------------------------------------------------------
    let sig_body = b.asm.new_label();
    b.asm.bind(lbl_signal_sema);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // resched = 1
    b.asm.beq(reg::ZERO, reg::ZERO, sig_body);
    b.asm.nop();
    b.asm.bind(lbl_isignal_sema);
    b.asm.mov(reg::T8, reg::ZERO); // resched = 0

    b.asm.bind(sig_body);
    let sig_fail = b.asm.new_label();
    b.asm.blez(reg::A0, sig_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, sig_fail);
    b.asm.nop();
    b.asm.sll(reg::A1, reg::A0, 5);
    b.asm.addiu(reg::A1, reg::A1, STATE_TH_SEMA_TABLE); // $a1 = sema_ptr
    b.asm.lw(reg::T1, reg::A1, SEMA_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, sig_fail);
    b.asm.nop();

    // Scan TCBs `1..=31` for highest-priority waiter on `sid == $a0`.
    b.asm.mov(reg::A2, reg::ZERO); // best waiter TCB ptr (0 = none)
    b.asm.addiu(reg::A3, reg::ZERO, 0x7FFF); // best_prio
    b.asm.addiu(reg::T9, reg::ZERO, -1); // best_seq
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    let sig_scan = b.asm.here();
    let sig_next = b.asm.new_label();
    let sig_scan_done = b.asm.new_label();
    b.asm.sltiu(reg::T1, reg::T0, 32);
    b.asm.beq(reg::T1, reg::ZERO, sig_scan_done);
    b.asm.nop();
    b.asm.sll(reg::T2, reg::T0, 7);
    b.asm.addiu(reg::T2, reg::T2, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T3, reg::T2, TCB_STATUS);
    b.asm.lw(reg::T4, reg::T2, TCB_WAIT_TYPE);
    b.asm.lw(reg::T5, reg::T2, TCB_WAIT_ID);
    b.asm.addiu(reg::T6, reg::ZERO, THS_WAIT);
    b.asm.bne(reg::T3, reg::T6, sig_next);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::ZERO, WAIT_SEMA);
    b.asm.bne(reg::T4, reg::T6, sig_next);
    b.asm.nop();
    b.asm.bne(reg::T5, reg::A0, sig_next);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::T2, TCB_CUR_PRIO);
    b.asm.lw(reg::T7, reg::T2, TCB_READY_SEQ);
    b.asm.nop();
    let sig_take = b.asm.new_label();
    let sig_tie = b.asm.new_label();
    b.asm.sltu(reg::T3, reg::T6, reg::A3); // prio < best_prio?
    b.asm.bne(reg::T3, reg::ZERO, sig_take);
    b.asm.nop();
    b.asm.beq(reg::T6, reg::A3, sig_tie);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, sig_next);
    b.asm.nop();
    b.asm.bind(sig_tie);
    b.asm.sltu(reg::T3, reg::T7, reg::T9); // seq < best_seq?
    b.asm.beq(reg::T3, reg::ZERO, sig_next);
    b.asm.nop();
    b.asm.bind(sig_take);
    b.asm.mov(reg::A2, reg::T2);
    b.asm.mov(reg::A3, reg::T6);
    b.asm.mov(reg::T9, reg::T7);
    b.asm.bind(sig_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sig_scan);
    b.asm.nop();

    b.asm.bind(sig_scan_done);
    let sig_inc_cnt = b.asm.new_label();
    b.asm.beq(reg::A2, reg::ZERO, sig_inc_cnt);
    b.asm.nop();

    // Wake chosen waiter (`$a2`)!
    b.asm.lw(reg::T0, reg::A1, SEMA_WAIT_CNT);
    b.asm.addiu(reg::T1, reg::ZERO, THS_READY);
    b.asm.sw(reg::T1, reg::A2, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::A2, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::A2, TCB_WAIT_ID);
    b.asm.sw(reg::ZERO, reg::A2, TCB_CTX_V0);
    let sig_skip_dec = b.asm.new_label();
    b.asm.blez(reg::T0, sig_skip_dec);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, -1);
    b.asm.sw(reg::T0, reg::A1, SEMA_WAIT_CNT);
    b.asm.bind(sig_skip_dec);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::A2, TCB_READY_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T8, reg::ZERO, lbl_resched);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // No waiters: increment `cur_count` if `< max_count`.
    b.asm.bind(sig_inc_cnt);
    b.asm.lw(reg::T0, reg::A1, SEMA_CUR);
    b.asm.lw(reg::T1, reg::A1, SEMA_MAX);
    b.asm.nop();
    b.asm.slt(reg::T2, reg::T0, reg::T1);
    b.asm.beq(reg::T2, reg::ZERO, sig_fail);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::A1, SEMA_CUR);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(sig_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 08h` WaitSema($a0 = sid) -> 0 | -1
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_wait_sema);
    let ws_fail = b.asm.new_label();
    b.asm.blez(reg::A0, ws_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, ws_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_SEMA_TABLE);
    b.asm.lw(reg::T2, reg::T1, SEMA_IN_USE);
    b.asm.lw(reg::T3, reg::T1, SEMA_CUR);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, ws_fail);
    b.asm.nop();
    let ws_block = b.asm.new_label();
    b.asm.blez(reg::T3, ws_block);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.sw(reg::T3, reg::T1, SEMA_CUR);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(ws_block);
    b.asm.lw(reg::T4, reg::T1, SEMA_WAIT_CNT);
    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.sw(reg::T4, reg::T1, SEMA_WAIT_CNT);
    b.asm.sll(reg::T5, reg::T5, 7);
    b.asm.addiu(reg::T5, reg::T5, STATE_TH_TCB_TABLE);
    b.asm.addiu(reg::T6, reg::ZERO, THS_WAIT);
    b.asm.sw(reg::T6, reg::T5, TCB_STATUS);
    b.asm.addiu(reg::T6, reg::ZERO, WAIT_SEMA);
    b.asm.sw(reg::T6, reg::T5, TCB_WAIT_TYPE);
    b.asm.sw(reg::A0, reg::T5, TCB_WAIT_ID);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T5, TCB_READY_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();

    b.asm.bind(ws_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 09h` PollSema($a0 = sid) -> 0 | -1
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_poll_sema);
    let ps_fail = b.asm.new_label();
    b.asm.blez(reg::A0, ps_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, ps_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_SEMA_TABLE);
    b.asm.lw(reg::T2, reg::T1, SEMA_IN_USE);
    b.asm.lw(reg::T3, reg::T1, SEMA_CUR);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, ps_fail);
    b.asm.nop();
    b.asm.blez(reg::T3, ps_fail);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.sw(reg::T3, reg::T1, SEMA_CUR);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(ps_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 0Bh`/`0Ch` ReferSemaStatus / iReferSemaStatus($a0 = sid, $a1 = info)
    // Provisional `iop_sema_info_t` (24 bytes):
    //   +00 attr, +04 option, +08 initial, +0C max, +10 current, +14 numWaitThreads
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_refer_sema);
    let rs_fail = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, rs_fail);
    b.asm.nop();
    b.asm.blez(reg::A0, rs_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, rs_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_SEMA_TABLE);
    b.asm.lw(reg::T2, reg::T1, SEMA_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, rs_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, SEMA_ATTR);
    b.asm.lw(reg::T4, reg::T1, SEMA_OPTION);
    b.asm.lw(reg::T5, reg::T1, SEMA_INIT);
    b.asm.lw(reg::T6, reg::T1, SEMA_MAX);
    b.asm.sw(reg::T3, reg::A1, 0x00);
    b.asm.sw(reg::T4, reg::A1, 0x04);
    b.asm.sw(reg::T5, reg::A1, 0x08);
    b.asm.sw(reg::T6, reg::A1, 0x0C);
    b.asm.lw(reg::T3, reg::T1, SEMA_CUR);
    b.asm.lw(reg::T4, reg::T1, SEMA_WAIT_CNT);
    b.asm.nop();
    b.asm.sw(reg::T3, reg::A1, 0x10);
    b.asm.sw(reg::T4, reg::A1, 0x14);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rs_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `STATE_TH_TICK_FN`: called periodically from `LOADCORE`'s idle loop.
    // 1. Advances monotonic system time by 128 ticks.
    // 2. Fires any expired alarms (with `STATE_INTR_DEPTH = 1`), re-arming if
    //    the callback returns a non-zero tick delta.
    // 3. Wakes any expired `DelayThread` threads (`wait_type == WAIT_DELAY`).
    // 4. Restores its own prologue frame and tail-jumps to `lbl_resched`!
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_tick);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);

    // 1. Advance `STATE_TH_SYSTIME_LO/HI` by 128 ticks.
    b.asm.lw(reg::S2, reg::ZERO, STATE_TH_SYSTIME_LO);
    b.asm.lw(reg::S3, reg::ZERO, STATE_TH_SYSTIME_HI);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S2, 128);
    b.asm.sltu(reg::T1, reg::T0, reg::S2);
    b.asm.mov(reg::S2, reg::T0);
    b.asm.addu(reg::S3, reg::S3, reg::T1);
    b.asm.sw(reg::S2, reg::ZERO, STATE_TH_SYSTIME_LO);
    b.asm.sw(reg::S3, reg::ZERO, STATE_TH_SYSTIME_HI);

    // 2. Fire expired alarms (`STATE_TH_ALARM_TABLE`, 16 x 32 B).
    b.asm.addiu(reg::S0, reg::ZERO, STATE_TH_ALARM_TABLE);
    b.asm.addiu(reg::S1, reg::ZERO, STATE_TH_ALARM_TABLE + 512);
    let tk_alm_loop = b.asm.here();
    let tk_alm_next = b.asm.new_label();
    let tk_alm_done = b.asm.new_label();
    b.asm.beq(reg::S0, reg::S1, tk_alm_done);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, ALARM_ACTIVE);
    b.asm.lw(reg::T1, reg::S0, ALARM_TARGET_LO);
    b.asm.lw(reg::T2, reg::S0, ALARM_TARGET_HI);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, tk_alm_next);
    b.asm.nop();
    // Expired iff `(S3 > T2) || (S3 == T2 && S2 >= T1)`.
    let tk_alm_fire = b.asm.new_label();
    b.asm.sltu(reg::T3, reg::T2, reg::S3); // target_hi < now_hi?
    b.asm.bne(reg::T3, reg::ZERO, tk_alm_fire);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::S3, tk_alm_next);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::S2, reg::T1); // now_lo < target_lo?
    b.asm.bne(reg::T3, reg::ZERO, tk_alm_next);
    b.asm.nop();

    b.asm.bind(tk_alm_fire);
    b.asm.lw(reg::T4, reg::S0, ALARM_CB);
    b.asm.lw(reg::A0, reg::S0, ALARM_ARG);
    b.asm.sw(reg::ZERO, reg::S0, ALARM_ACTIVE); // disarm before invoking
    b.asm.beq(reg::T4, reg::ZERO, tk_alm_next);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_INTR_DEPTH);
    // Re-arm if callback returned non-zero delta ticks in `$v0`.
    b.asm.beq(reg::V0, reg::ZERO, tk_alm_next);
    b.asm.nop();
    b.asm.addu(reg::T6, reg::S2, reg::V0);
    b.asm.sltu(reg::T7, reg::T6, reg::S2);
    b.asm.addu(reg::T7, reg::S3, reg::T7);
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sw(reg::T5, reg::S0, ALARM_ACTIVE);
    b.asm.sw(reg::T6, reg::S0, ALARM_TARGET_LO);
    b.asm.sw(reg::T7, reg::S0, ALARM_TARGET_HI);

    b.asm.bind(tk_alm_next);
    b.asm.addiu(reg::S0, reg::S0, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, tk_alm_loop);
    b.asm.nop();
    b.asm.bind(tk_alm_done);

    // 3. Wake expired `DelayThread` threads (`tid` 1..=31).
    b.asm.addiu(reg::S0, reg::ZERO, 1);
    let tk_dly_loop = b.asm.here();
    let tk_dly_next = b.asm.new_label();
    let tk_dly_done = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::S0, 32);
    b.asm.beq(reg::T0, reg::ZERO, tk_dly_done);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::S0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.lw(reg::T3, reg::T1, TCB_WAIT_TYPE);
    b.asm.addiu(reg::T4, reg::ZERO, THS_WAIT);
    b.asm.bne(reg::T2, reg::T4, tk_dly_next);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::ZERO, WAIT_DELAY);
    b.asm.bne(reg::T3, reg::T4, tk_dly_next);
    b.asm.nop();
    b.asm.lw(reg::T5, reg::T1, TCB_DELAY_LO);
    b.asm.lw(reg::T6, reg::T1, TCB_DELAY_HI);
    b.asm.nop();
    let tk_dly_wake = b.asm.new_label();
    b.asm.sltu(reg::T7, reg::T6, reg::S3); // delay_hi < now_hi?
    b.asm.bne(reg::T7, reg::ZERO, tk_dly_wake);
    b.asm.nop();
    b.asm.bne(reg::T6, reg::S3, tk_dly_next);
    b.asm.nop();
    b.asm.sltu(reg::T7, reg::S2, reg::T5); // now_lo < delay_lo?
    b.asm.bne(reg::T7, reg::ZERO, tk_dly_next);
    b.asm.nop();
    b.asm.bind(tk_dly_wake);
    b.asm.addiu(reg::T4, reg::ZERO, THS_READY);
    b.asm.sw(reg::T4, reg::T1, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_TYPE);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T1, TCB_READY_SEQ);
    b.asm.bind(tk_dly_next);
    b.asm.addiu(reg::S0, reg::S0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, tk_dly_loop);
    b.asm.nop();

    // 4. Restore prologue frame cleanly before tail-jumping to `lbl_resched`.
    b.asm.bind(tk_dly_done);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.mov(reg::V0, reg::ZERO);
    // fallthrough directly into `lbl_resched`!

    // ------------------------------------------------------------------------
    // Cooperative strict-priority scheduler and R3000A context switcher.
    // Precondition: `$s0..$s7`, `$gp`, `$sp`, `$fp`, `$ra`, and `$v0` hold the
    // exact live registers (and desired return value) of the calling thread!
    // Uses ONLY `$t0..$t9`, `$v1` before the switch point.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_resched);
    b.asm.mov(reg::T2, reg::ZERO); // best_tid
    b.asm.addiu(reg::T3, reg::ZERO, 0x7FFF); // best_prio
    b.asm.addiu(reg::T4, reg::ZERO, -1); // best_seq
    b.asm.addiu(reg::T0, reg::ZERO, 1); // tid = 1..=31
    let sch_scan = b.asm.here();
    let sch_next = b.asm.new_label();
    let sch_done = b.asm.new_label();
    b.asm.sltiu(reg::T5, reg::T0, 32);
    b.asm.beq(reg::T5, reg::ZERO, sch_done);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::T0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T5, reg::T1, TCB_STATUS);
    b.asm.lw(reg::T6, reg::T1, TCB_CUR_PRIO);
    b.asm.lw(reg::T7, reg::T1, TCB_READY_SEQ);
    b.asm.andi(reg::T8, reg::T5, (THS_RUN | THS_READY) as u16);
    b.asm.beq(reg::T8, reg::ZERO, sch_next);
    b.asm.nop();
    let sch_take = b.asm.new_label();
    let sch_tie = b.asm.new_label();
    b.asm.sltu(reg::T8, reg::T6, reg::T3); // cur_prio < best_prio?
    b.asm.bne(reg::T8, reg::ZERO, sch_take);
    b.asm.nop();
    b.asm.beq(reg::T6, reg::T3, sch_tie);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, sch_next);
    b.asm.nop();
    b.asm.bind(sch_tie);
    b.asm.sltu(reg::T8, reg::T7, reg::T4); // ready_seq < best_seq?
    b.asm.beq(reg::T8, reg::ZERO, sch_next);
    b.asm.nop();
    b.asm.bind(sch_take);
    b.asm.mov(reg::T2, reg::T0);
    b.asm.mov(reg::T3, reg::T6);
    b.asm.mov(reg::T4, reg::T7);
    b.asm.bind(sch_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sch_scan);
    b.asm.nop();

    b.asm.bind(sch_done);
    let sch_have_best = b.asm.new_label();
    b.asm.bne(reg::T2, reg::ZERO, sch_have_best);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 1); // fallback to boot/idle Thread 1
    b.asm.bind(sch_have_best);

    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    let sch_switch = b.asm.new_label();
    b.asm.bne(reg::T2, reg::T5, sch_switch);
    b.asm.nop();
    // Same thread remains active: ensure THS_RUN and return directly.
    b.asm.sll(reg::T6, reg::T5, 7);
    b.asm.addiu(reg::T6, reg::T6, STATE_TH_TCB_TABLE);
    b.asm.addiu(reg::T7, reg::ZERO, THS_RUN);
    b.asm.sw(reg::T7, reg::T6, TCB_STATUS);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Context switch: `old_tid = $t5`, `new_tid = $t2`.
    b.asm.bind(sch_switch);
    b.asm.sll(reg::T6, reg::T5, 7);
    b.asm.addiu(reg::T6, reg::T6, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T7, reg::T6, TCB_STATUS);
    b.asm.addiu(reg::T8, reg::ZERO, THS_RUN);
    let sch_old_not_run = b.asm.new_label();
    b.asm.bne(reg::T7, reg::T8, sch_old_not_run);
    b.asm.nop();
    b.asm.addiu(reg::T8, reg::ZERO, THS_READY);
    b.asm.sw(reg::T8, reg::T6, TCB_STATUS);
    b.asm.bind(sch_old_not_run);
    let sch_skip_save = b.asm.new_label();
    b.asm.beq(reg::T7, reg::ZERO, sch_skip_save); // skip if deleted by ExitDeleteThread
    b.asm.nop();
    b.asm.sw(reg::S0, reg::T6, TCB_CTX_S0);
    b.asm.sw(reg::S1, reg::T6, TCB_CTX_S1);
    b.asm.sw(reg::S2, reg::T6, TCB_CTX_S2);
    b.asm.sw(reg::S3, reg::T6, TCB_CTX_S3);
    b.asm.sw(reg::S4, reg::T6, TCB_CTX_S4);
    b.asm.sw(reg::S5, reg::T6, TCB_CTX_S5);
    b.asm.sw(reg::S6, reg::T6, TCB_CTX_S6);
    b.asm.sw(reg::S7, reg::T6, TCB_CTX_S7);
    b.asm.sw(reg::GP, reg::T6, TCB_CTX_GP);
    b.asm.sw(reg::SP, reg::T6, TCB_CTX_SP);
    b.asm.sw(reg::FP, reg::T6, TCB_CTX_FP);
    b.asm.sw(reg::RA, reg::T6, TCB_CTX_RA);
    b.asm.sw(reg::RA, reg::T6, TCB_CTX_PC);
    b.asm.sw(reg::V0, reg::T6, TCB_CTX_V0);
    b.asm.sw(reg::ZERO, reg::T6, TCB_IS_FRESH);

    b.asm.bind(sch_skip_save);
    b.asm.sw(reg::T2, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.sll(reg::T7, reg::T2, 7);
    b.asm.addiu(reg::T7, reg::T7, STATE_TH_TCB_TABLE);
    b.asm.addiu(reg::T8, reg::ZERO, THS_RUN);
    b.asm.sw(reg::T8, reg::T7, TCB_STATUS);
    b.asm.lw(reg::T8, reg::T7, TCB_IS_FRESH);
    b.asm.nop();
    let sch_fresh = b.asm.new_label();
    b.asm.bne(reg::T8, reg::ZERO, sch_fresh);
    b.asm.nop();

    // Resume switched-out thread.
    b.asm.lw(reg::S0, reg::T7, TCB_CTX_S0);
    b.asm.lw(reg::S1, reg::T7, TCB_CTX_S1);
    b.asm.lw(reg::S2, reg::T7, TCB_CTX_S2);
    b.asm.lw(reg::S3, reg::T7, TCB_CTX_S3);
    b.asm.lw(reg::S4, reg::T7, TCB_CTX_S4);
    b.asm.lw(reg::S5, reg::T7, TCB_CTX_S5);
    b.asm.lw(reg::S6, reg::T7, TCB_CTX_S6);
    b.asm.lw(reg::S7, reg::T7, TCB_CTX_S7);
    b.asm.lw(reg::GP, reg::T7, TCB_CTX_GP);
    b.asm.lw(reg::SP, reg::T7, TCB_CTX_SP);
    b.asm.lw(reg::FP, reg::T7, TCB_CTX_FP);
    b.asm.lw(reg::RA, reg::T7, TCB_CTX_RA);
    b.asm.lw(reg::V0, reg::T7, TCB_CTX_V0);
    b.asm.lw(reg::T9, reg::T7, TCB_CTX_PC);
    b.asm.nop(); // load-delay slot for $t9
    b.asm.jr(reg::T9);
    b.asm.nop();

    // Start newly started thread: enter `entry($a0, $a1)` with `$ra = lbl_exit_th`.
    b.asm.bind(sch_fresh);
    b.asm.sw(reg::ZERO, reg::T7, TCB_IS_FRESH);
    b.asm.mov(reg::S0, reg::ZERO);
    b.asm.mov(reg::S1, reg::ZERO);
    b.asm.mov(reg::S2, reg::ZERO);
    b.asm.mov(reg::S3, reg::ZERO);
    b.asm.mov(reg::S4, reg::ZERO);
    b.asm.mov(reg::S5, reg::ZERO);
    b.asm.mov(reg::S6, reg::ZERO);
    b.asm.mov(reg::S7, reg::ZERO);
    b.asm.mov(reg::FP, reg::ZERO);
    b.asm.lw(reg::GP, reg::T7, TCB_CTX_GP);
    b.asm.lw(reg::SP, reg::T7, TCB_CTX_SP);
    b.asm.lw(reg::A0, reg::T7, TCB_CTX_A0);
    b.asm.lw(reg::A1, reg::T7, TCB_CTX_A1);
    b.asm.lw(reg::T9, reg::T7, TCB_ENTRY);
    b.la_reloc(reg::RA, lbl_exit_th); // fills load-delay slot of $t9
    b.asm.jr(reg::T9);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // Internal helper: `sub_next_seq() -> $v1` (clobbers nothing else).
    // ------------------------------------------------------------------------
    b.asm.bind(sub_next_seq);
    b.asm.lw(reg::V1, reg::ZERO, STATE_TH_READY_SEQ);
    b.asm.nop();
    b.asm.addiu(reg::V1, reg::V1, 1);
    b.asm.sw(reg::V1, reg::ZERO, STATE_TH_READY_SEQ);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // Internal helper: `sub_usec_to_ticks($a0 = usec) -> ($v0 = lo, $v1 = hi)`
    // Computes exact 64-bit `usec * 37 = (usec << 5) + (usec << 2) + usec`.
    // Clobbers `$t0..$t4`.
    // ------------------------------------------------------------------------
    b.asm.bind(sub_usec_to_ticks);
    b.asm.sll(reg::T0, reg::A0, 5);
    b.asm.srl(reg::T1, reg::A0, 27);
    b.asm.sll(reg::T2, reg::A0, 2);
    b.asm.srl(reg::T3, reg::A0, 30);
    b.asm.addu(reg::V0, reg::T0, reg::T2);
    b.asm.sltu(reg::T4, reg::V0, reg::T0);
    b.asm.addu(reg::V1, reg::T1, reg::T3);
    b.asm.addu(reg::V1, reg::V1, reg::T4);
    b.asm.addu(reg::T0, reg::V0, reg::A0);
    b.asm.sltu(reg::T4, reg::T0, reg::V0);
    b.asm.mov(reg::V0, reg::T0);
    b.asm.addu(reg::V1, reg::V1, reg::T4);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // Internal helper: `sub_div64_u32($a0 = hi, $a1 = lo, $a2 = div) -> ($v0 = q, $v1 = rem)`
    // Exact 64-bit restoring binary division for `0 < div < 0x8000_0000`.
    // Clobbers `$t0..$t5`.
    // ------------------------------------------------------------------------
    b.asm.bind(sub_div64_u32);
    b.asm.mov(reg::T0, reg::A0);
    b.asm.mov(reg::T1, reg::A1);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.mov(reg::V1, reg::ZERO);
    b.asm.addiu(reg::T2, reg::ZERO, 64);
    let div_loop = b.asm.here();
    let div_skip = b.asm.new_label();
    b.asm.srl(reg::T3, reg::T0, 31);
    b.asm.sll(reg::T0, reg::T0, 1);
    b.asm.srl(reg::T4, reg::T1, 31);
    b.asm.or(reg::T0, reg::T0, reg::T4);
    b.asm.sll(reg::T1, reg::T1, 1);
    b.asm.sll(reg::V1, reg::V1, 1);
    b.asm.or(reg::V1, reg::V1, reg::T3);
    b.asm.sll(reg::V0, reg::V0, 1);
    b.asm.sltu(reg::T5, reg::V1, reg::A2);
    b.asm.bne(reg::T5, reg::ZERO, div_skip);
    b.asm.nop();
    b.asm.subu(reg::V1, reg::V1, reg::A2);
    b.asm.ori(reg::V0, reg::V0, 1);
    b.asm.bind(div_skip);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, div_loop);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `VBLANK` relocatable ELF32 IRX exporting `"vblank"` (`v0101`)
/// (`ps2tek`, "BIOS IOP VBLANK").
///
/// Implements `04h` `WaitVblankStart`, `05h` `WaitVblankEnd`, `06h`
/// `WaitVblank`, `07h` `WaitNonVblank`, `08h` `RegisterVblankHandler`, and
/// `09h` `ReleaseVblankHandler`, plus the `STATE_VBLANK_POLL_FN` hook polled
/// from `LOADCORE`'s idle loop to check `I_STAT` bit 0 (`VblankStart`) and
/// bit 11 (`VblankEnd`), invoke registered handlers in priority order with
/// `STATE_INTR_DEPTH = 1`, and wake waiting threads.
#[must_use]
pub fn build_vblank_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_wait_start = b.asm.new_label();
    let lbl_wait_end = b.asm.new_label();
    let lbl_wait_vb = b.asm.new_label();
    let lbl_wait_non_vb = b.asm.new_label();
    let lbl_reg_handler = b.asm.new_label();
    let lbl_rel_handler = b.asm.new_label();
    let lbl_poll = b.asm.new_label();
    let sub_wait_edge = b.asm.new_label();
    let sub_dispatch_edge = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_wait_start),
        (0x05, lbl_wait_end),
        (0x06, lbl_wait_vb),
        (0x07, lbl_wait_non_vb),
        (0x08, lbl_reg_handler),
        (0x09, lbl_rel_handler),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_VBLANK, 0x0101, &exports);

    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];
    let th_stubs = b.emit_import_table(EXPORT_NAME_THBASE, 0x0101, &[0x14, 0x18, 0x1A]);
    let imp_get_tid = th_stubs[0];
    let imp_sleep_th = th_stubs[1];
    let imp_iwake_th = th_stubs[2];

    // 00h _start: install `STATE_VBLANK_POLL_FN` and register `"vblank"`.
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.la_reloc(reg::T0, lbl_poll);
    b.asm.sw(reg::T0, reg::ZERO, STATE_VBLANK_POLL_FN);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 04h WaitVblankStart()
    b.asm.bind(lbl_wait_start);
    b.asm.mov(reg::A0, reg::ZERO); // end_flag = 0
    b.asm.beq(reg::ZERO, reg::ZERO, sub_wait_edge);
    b.asm.nop();

    // 05h WaitVblankEnd()
    b.asm.bind(lbl_wait_end);
    b.asm.addiu(reg::A0, reg::ZERO, 1); // end_flag = 1
    b.asm.beq(reg::ZERO, reg::ZERO, sub_wait_edge);
    b.asm.nop();

    // 06h WaitVblank(): return immediately if already in VBlank, else wait start.
    b.asm.bind(lbl_wait_vb);
    b.asm.lw(reg::T0, reg::ZERO, STATE_VBLANK_STATE);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, lbl_wait_start);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h WaitNonVblank(): return immediately if outside VBlank, else wait end.
    b.asm.bind(lbl_wait_non_vb);
    b.asm.lw(reg::T0, reg::ZERO, STATE_VBLANK_STATE);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, lbl_wait_end);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Shared edge wait (`$a0 = end_flag`, 0=start, 1=end):
    // - On a worker thread (`tid > 1`): enqueue `(tid, end_flag)` in
    //   `STATE_VBLANK_WAITERS` and block via `SleepThread()`.
    // - On Thread 1 (`tid <= 1`): poll `lbl_poll` until the edge counter ticks.
    b.asm.bind(sub_wait_edge);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::RA, reg::SP, 8);
    b.asm.mov(reg::S0, reg::A0); // end_flag
    b.jal_reloc(imp_get_tid);
    b.asm.nop();
    let we_poll_idle = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::V0, 2);
    b.asm.bne(reg::T0, reg::ZERO, we_poll_idle);
    b.asm.nop();

    // Worker thread: find free waiter slot in `STATE_VBLANK_WAITERS` (16 x 8 B).
    b.asm.addiu(reg::T0, reg::ZERO, STATE_VBLANK_WAITERS);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_VBLANK_WAITERS + 128);
    let we_slot_loop = b.asm.here();
    let we_sleep = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, we_sleep);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, VBW_TID);
    b.asm.nop();
    let we_slot_next = b.asm.new_label();
    b.asm.bne(reg::T2, reg::ZERO, we_slot_next);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::T0, VBW_TID);
    b.asm.sw(reg::S0, reg::T0, VBW_END_FLAG);
    b.asm.beq(reg::ZERO, reg::ZERO, we_sleep);
    b.asm.nop();
    b.asm.bind(we_slot_next);
    b.asm.addiu(reg::T0, reg::T0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, we_slot_loop);
    b.asm.nop();

    b.asm.bind(we_sleep);
    b.jal_reloc(imp_sleep_th);
    b.asm.nop();
    let we_done = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, we_done);
    b.asm.nop();

    // Thread 1 (or single-threaded caller): poll until edge counter changes.
    b.asm.bind(we_poll_idle);
    let we_cnt_addr = b.asm.new_label();
    b.asm.addiu(reg::T0, reg::ZERO, STATE_VBLANK_START_CNT);
    b.asm.beq(reg::S0, reg::ZERO, we_cnt_addr);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, STATE_VBLANK_END_CNT);
    b.asm.bind(we_cnt_addr);
    b.asm.mov(reg::S0, reg::T0); // reuse $s0 as counter addr
    b.asm.lw(reg::S1, reg::S0, 0); // initial count
    b.asm.nop();
    let we_spin = b.asm.here();
    b.jal_reloc(lbl_poll);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::S1, we_spin);
    b.asm.nop();

    b.asm.bind(we_done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::RA, reg::SP, 8);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h RegisterVblankHandler($a0 = end, $a1 = prio, $a2 = handler, $a3 = arg)
    b.asm.bind(lbl_reg_handler);
    let rh_fail = b.asm.new_label();
    b.asm.beq(reg::A2, reg::ZERO, rh_fail);
    b.asm.nop();
    b.asm.sltu(reg::T5, reg::ZERO, reg::A0); // normalized end_flag (0 or 1)
    // Scan for duplicate `(end_flag, handler)` and remember first free slot.
    b.asm.mov(reg::T6, reg::ZERO); // first free slot (0 = none)
    b.asm.addiu(reg::T0, reg::ZERO, STATE_VBLANK_HANDLERS);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_VBLANK_HANDLERS + 256);
    let rh_scan = b.asm.here();
    let rh_next = b.asm.new_label();
    let rh_scan_done = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, rh_scan_done);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, VB_HANDLER);
    b.asm.lw(reg::T3, reg::T0, VB_END_FLAG);
    b.asm.nop();
    let rh_used = b.asm.new_label();
    b.asm.bne(reg::T2, reg::ZERO, rh_used);
    b.asm.nop();
    b.asm.bne(reg::T6, reg::ZERO, rh_next);
    b.asm.nop();
    b.asm.mov(reg::T6, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, rh_next);
    b.asm.nop();
    b.asm.bind(rh_used);
    b.asm.bne(reg::T2, reg::A2, rh_next);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::T5, rh_fail); // duplicate registration
    b.asm.nop();
    b.asm.bind(rh_next);
    b.asm.addiu(reg::T0, reg::T0, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, rh_scan);
    b.asm.nop();

    b.asm.bind(rh_scan_done);
    b.asm.beq(reg::T6, reg::ZERO, rh_fail);
    b.asm.nop();
    b.asm.sw(reg::A2, reg::T6, VB_HANDLER);
    b.asm.sw(reg::A3, reg::T6, VB_ARG);
    b.asm.sw(reg::A1, reg::T6, VB_PRIO);
    b.asm.sw(reg::T5, reg::T6, VB_END_FLAG);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rh_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 09h ReleaseVblankHandler($a0 = end, $a1 = handler)
    b.asm.bind(lbl_rel_handler);
    let rlh_fail = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, rlh_fail);
    b.asm.nop();
    b.asm.sltu(reg::T5, reg::ZERO, reg::A0);
    b.asm.addiu(reg::T0, reg::ZERO, STATE_VBLANK_HANDLERS);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_VBLANK_HANDLERS + 256);
    let rlh_scan = b.asm.here();
    let rlh_next = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, rlh_fail);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, VB_HANDLER);
    b.asm.lw(reg::T3, reg::T0, VB_END_FLAG);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::A1, rlh_next);
    b.asm.nop();
    b.asm.bne(reg::T3, reg::T5, rlh_next);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T0, VB_HANDLER);
    b.asm.sw(reg::ZERO, reg::T0, VB_ARG);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rlh_next);
    b.asm.addiu(reg::T0, reg::T0, 16);
    b.asm.beq(reg::ZERO, reg::ZERO, rlh_scan);
    b.asm.nop();
    b.asm.bind(rlh_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `STATE_VBLANK_POLL_FN`: checks `I_STAT` bit 0 (VblankStart) and bit 11
    // (VblankEnd), clears each set bit (write-0-to-clear), updates VBlank state
    // and counters, dispatches handlers with `STATE_INTR_DEPTH = 1`, and wakes
    // waiting threads.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_poll);
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.andi(reg::T2, reg::T1, (1 << 0) | (1 << 11));
    let poll_fast_ret = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, poll_fast_ret);
    b.asm.nop();

    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.mov(reg::S0, reg::T2); // latched start/end bits

    // Bit 0: VblankStart.
    let poll_chk_end = b.asm.new_label();
    b.asm.andi(reg::T3, reg::S0, 1);
    b.asm.beq(reg::T3, reg::ZERO, poll_chk_end);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 0));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::ZERO, STATE_VBLANK_STATE);
    b.asm.lw(reg::T2, reg::ZERO, STATE_VBLANK_START_CNT);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.sw(reg::T2, reg::ZERO, STATE_VBLANK_START_CNT);
    b.asm.mov(reg::A0, reg::ZERO); // end_flag = 0
    b.asm.mov(reg::A1, reg::ZERO); // irq = 0 (VblankStart)
    b.asm.bal(sub_dispatch_edge);
    b.asm.nop();

    // Bit 11: VblankEnd.
    b.asm.bind(poll_chk_end);
    let poll_done = b.asm.new_label();
    b.asm.andi(reg::T3, reg::S0, 1 << 11);
    b.asm.beq(reg::T3, reg::ZERO, poll_done);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 11));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_VBLANK_STATE);
    b.asm.lw(reg::T2, reg::ZERO, STATE_VBLANK_END_CNT);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.sw(reg::T2, reg::ZERO, STATE_VBLANK_END_CNT);
    b.asm.addiu(reg::A0, reg::ZERO, 1); // end_flag = 1
    b.asm.addiu(reg::A1, reg::ZERO, 11); // irq = 11 (VblankEnd)
    b.asm.bal(sub_dispatch_edge);
    b.asm.nop();

    b.asm.bind(poll_done);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.bind(poll_fast_ret);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // Internal helper: `sub_dispatch_edge($a0 = end_flag, $a1 = irq_num)`:
    // 1. Invokes any enabled `INTRMANI` handler registered for `irq_num`.
    // 2. Invokes all `VBLANK` handlers matching `end_flag` in ascending `prio`
    //    order (selection pass using 16-bit visited mask in `$s1`) with
    //    `STATE_INTR_DEPTH = 1`.
    // 3. Wakes all queued `STATE_VBLANK_WAITERS` matching `end_flag`.
    // ------------------------------------------------------------------------
    b.asm.bind(sub_dispatch_edge);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::RA, reg::SP, 12);
    b.asm.mov(reg::S0, reg::A0); // end_flag
    b.asm.mov(reg::S1, reg::ZERO); // visited bitmask (bits 0..15)

    // 1. Check raw `INTRMANI` IRQ handler if unmasked in `I_MASK`.
    let de_no_raw = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_I_MASK);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.sllv(reg::T2, reg::T2, reg::A1);
    b.asm.and(reg::T1, reg::T1, reg::T2);
    b.asm.beq(reg::T1, reg::ZERO, de_no_raw);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::A1, 3);
    b.asm.addiu(reg::T3, reg::T3, STATE_INTR_TABLE);
    b.asm.lw(reg::T4, reg::T3, 0);
    b.asm.lw(reg::A0, reg::T3, 4);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, de_no_raw);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.bind(de_no_raw);

    // 2. Priority-ordered dispatch over 16 `STATE_VBLANK_HANDLERS` slots.
    let de_prio_outer = b.asm.here();
    let de_prio_done = b.asm.new_label();
    b.asm.addiu(reg::T7, reg::ZERO, -1); // best_idx = -1
    b.asm.li32(reg::T8, 0x7FFF_FFFF); // best_prio
    b.asm.mov(reg::T0, reg::ZERO); // idx = 0..15
    let de_prio_scan = b.asm.here();
    let de_prio_next = b.asm.new_label();
    let de_prio_run = b.asm.new_label();
    b.asm.sltiu(reg::T1, reg::T0, 16);
    b.asm.beq(reg::T1, reg::ZERO, de_prio_run);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.sllv(reg::T2, reg::T2, reg::T0);
    b.asm.and(reg::T3, reg::S1, reg::T2);
    b.asm.bne(reg::T3, reg::ZERO, de_prio_next); // already visited
    b.asm.nop();
    b.asm.sll(reg::T3, reg::T0, 4);
    b.asm.addiu(reg::T3, reg::T3, STATE_VBLANK_HANDLERS);
    b.asm.lw(reg::T4, reg::T3, VB_HANDLER);
    b.asm.lw(reg::T5, reg::T3, VB_END_FLAG);
    b.asm.lw(reg::T6, reg::T3, VB_PRIO);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, de_prio_next);
    b.asm.nop();
    b.asm.bne(reg::T5, reg::S0, de_prio_next);
    b.asm.nop();
    b.asm.slt(reg::T2, reg::T6, reg::T8); // prio < best_prio?
    b.asm.beq(reg::T2, reg::ZERO, de_prio_next);
    b.asm.nop();
    b.asm.mov(reg::T7, reg::T0);
    b.asm.mov(reg::T8, reg::T6);
    b.asm.bind(de_prio_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, de_prio_scan);
    b.asm.nop();

    b.asm.bind(de_prio_run);
    b.asm.bltz(reg::T7, de_prio_done);
    b.asm.nop();
    // Mark slot `$t7` visited and invoke handler with `STATE_INTR_DEPTH = 1`.
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.sllv(reg::T2, reg::T2, reg::T7);
    b.asm.or(reg::S1, reg::S1, reg::T2);
    b.asm.sll(reg::T3, reg::T7, 4);
    b.asm.addiu(reg::T3, reg::T3, STATE_VBLANK_HANDLERS);
    b.asm.lw(reg::T4, reg::T3, VB_HANDLER);
    b.asm.lw(reg::A0, reg::T3, VB_ARG);
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.beq(reg::ZERO, reg::ZERO, de_prio_outer);
    b.asm.nop();

    // 3. Wake all threads queued in `STATE_VBLANK_WAITERS` for `end_flag`.
    b.asm.bind(de_prio_done);
    b.asm.addiu(reg::S2, reg::ZERO, STATE_VBLANK_WAITERS);
    b.asm.addiu(reg::S1, reg::ZERO, STATE_VBLANK_WAITERS + 128);
    let de_wake_loop = b.asm.here();
    let de_wake_next = b.asm.new_label();
    let de_done = b.asm.new_label();
    b.asm.beq(reg::S2, reg::S1, de_done);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S2, VBW_TID);
    b.asm.lw(reg::T0, reg::S2, VBW_END_FLAG);
    b.asm.nop();
    b.asm.beq(reg::A0, reg::ZERO, de_wake_next);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::S0, de_wake_next);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S2, VBW_TID);
    b.jal_reloc(imp_iwake_th);
    b.asm.nop();
    b.asm.bind(de_wake_next);
    b.asm.addiu(reg::S2, reg::S2, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, de_wake_loop);
    b.asm.nop();

    b.asm.bind(de_done);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::RA, reg::SP, 12);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iop_kernel::{
        build_intrmani_irx, build_loadcore_irx, build_sifcmd_irx, build_sifman_irx,
        build_sysmem_irx, build_timemani_irx,
    };
    use crate::iop_state::IOP_RAM_SIZE;
    use crate::irx::{EXPORT_MAGIC, IMPORT_MAGIC, LoadCoreLinker, relocate_irx_elf};

    fn rd32(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    }

    fn find_magic(buf: &[u8], base: u32, magic: u32) -> Vec<u32> {
        (0..buf.len().saturating_sub(20))
            .step_by(4)
            .filter(|&off| rd32(buf, off) == magic)
            .map(|off| base + off as u32)
            .collect()
    }

    fn export_name(ram: &[u8], addr: u32) -> String {
        let off = (addr as usize + 12) & ((IOP_RAM_SIZE as usize) - 1);
        let raw = &ram[off..off + 8];
        let end = raw.iter().position(|&b| b == 0).unwrap_or(8);
        String::from_utf8_lossy(&raw[..end]).into_owned()
    }

    #[test]
    fn threadman_and_vblank_relocate_export_all_slots_and_link_cleanly() {
        let mut ram = vec![0u8; IOP_RAM_SIZE as usize];
        let mut linker = LoadCoreLinker::default();

        let modules: [(&str, u32, Vec<u8>); 7] = [
            ("SYSMEM", 0x0001_0000, build_sysmem_irx()),
            ("LOADCORE", 0x0001_4000, build_loadcore_irx()),
            ("INTRMANI", 0x0001_8000, build_intrmani_irx()),
            ("TIMEMANI", 0x0001_A000, build_timemani_irx()),
            ("THREADMAN", 0x0001_C000, build_threadman_irx()),
            ("VBLANK", 0x0002_2000, build_vblank_irx()),
            ("SIFMAN", 0x0002_6000, build_sifman_irx()),
        ];

        for (name, base, elf) in &modules {
            let rel = relocate_irx_elf(elf, *base)
                .unwrap_or_else(|e| panic!("{name} failed to relocate: {e:?}"));
            assert!(!rel.image.is_empty());
            let b = *base as usize;
            ram[b..b + rel.image.len()].copy_from_slice(&rel.image);
            for exp in find_magic(&rel.image, *base, EXPORT_MAGIC) {
                assert!(linker.register_export(&mut ram, exp), "{name} export failed");
            }
            for imp in find_magic(&rel.image, *base, IMPORT_MAGIC) {
                assert!(linker.link_import(&mut ram, imp) > 0, "{name} import failed");
            }
        }

        // Verify SIFCMD links loadcore(1) + sifman(3) + thbase(2) = 6 stubs.
        let sifcmd = relocate_irx_elf(&build_sifcmd_irx(), 0x0002_A000).expect("SIFCMD relocates");
        ram[0x0002_A000..0x0002_A000 + sifcmd.image.len()].copy_from_slice(&sifcmd.image);
        let sc_imps = find_magic(&sifcmd.image, sifcmd.load_base, IMPORT_MAGIC);
        let patched: usize = sc_imps.into_iter().map(|i| linker.link_import(&mut ram, i)).sum();
        assert_eq!(patched, 6, "SIFCMD must link loadcore(1) + sifman(3) + thbase(2)");

        // Verify export table versions and required slots.
        let find_exp = |target: &str| -> u32 {
            *linker
                .exports
                .iter()
                .find(|&&e| export_name(&ram, e) == target)
                .unwrap_or_else(|| panic!("missing export `{target}`"))
        };

        let lc = find_exp("loadcore");
        assert_eq!(rd32(&ram, lc as usize + 8) & 0xFFFF, 0x0103);

        let im = find_exp("intrman");
        assert_eq!(rd32(&ram, im as usize + 8) & 0xFFFF, 0x0102);
        let im_unimpl = rd32(&ram, im as usize + 20 + 4);
        for slot in [
            0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x17, 0x18,
            0x19,
        ] {
            assert_ne!(
                rd32(&ram, im as usize + 20 + slot * 4),
                im_unimpl,
                "intrman slot {slot:#x}"
            );
        }

        let tm = find_exp("timrman");
        assert_eq!(rd32(&ram, tm as usize + 8) & 0xFFFF, 0x0103);
        let tm_unimpl = rd32(&ram, tm as usize + 20 + 4);
        for slot in [
            0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10,
            0x14, 0x15, 0x16, 0x17, 0x18,
        ] {
            assert_ne!(
                rd32(&ram, tm as usize + 20 + slot * 4),
                tm_unimpl,
                "timrman slot {slot:#x}"
            );
        }

        let thb = find_exp("thbase");
        assert_eq!(rd32(&ram, thb as usize + 8) & 0xFFFF, 0x0102);
        let thb_unimpl = rd32(&ram, thb as usize + 20 + 4);
        for slot in [
            0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0E, 0x0F, 0x10, 0x11, 0x12,
            0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x21, 0x22, 0x23, 0x24,
            0x25, 0x26, 0x27, 0x28, 0x29,
        ] {
            assert_ne!(
                rd32(&ram, thb as usize + 20 + slot * 4),
                thb_unimpl,
                "thbase slot {slot:#x}"
            );
        }

        let ths = find_exp("thsemap");
        assert_eq!(rd32(&ram, ths as usize + 8) & 0xFFFF, 0x0101);
        let ths_unimpl = rd32(&ram, ths as usize + 20 + 4);
        for slot in [0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0B, 0x0C] {
            assert_ne!(
                rd32(&ram, ths as usize + 20 + slot * 4),
                ths_unimpl,
                "thsemap slot {slot:#x}"
            );
        }

        let vb = find_exp("vblank");
        assert_eq!(rd32(&ram, vb as usize + 8) & 0xFFFF, 0x0101);
        let vb_unimpl = rd32(&ram, vb as usize + 20 + 4);
        for slot in [0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09] {
            assert_ne!(rd32(&ram, vb as usize + 20 + slot * 4), vb_unimpl, "vblank slot {slot:#x}");
        }
    }
}
