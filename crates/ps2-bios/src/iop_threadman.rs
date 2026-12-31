//! Cooperative IOP threading (`THREADMAN`: `thbase`, `thsemap`, `thevent`,
//! `thmsgbx`, `thvpool`, and `thfpool`) and VBlank interrupt manager
//! (`VBLANK`: `vblank`), assembled deterministically into relocatable ELF32
//! MIPS I (R3000A) IRX modules from Rust source (`docs/hw/bios.md`).
//!
//! Boundary export indices, struct layouts, and error codes follow pinned
//! `ps2tek` ("BIOS IOP THREADMAN", "BIOS IOP THBASE", "BIOS IOP THEVENT",
//! "BIOS IOP THSEMAP", "BIOS IOP THMSGBX", "BIOS IOP THFPOOL",
//! "BIOS IOP THVPOOL", "BIOS IOP VBLANK") and pinned `ps2autotests`
//! (`tests/kernel/iop/{eventflag,messagebox,thread,vpool}`).
//!
//! Every MIPS I load (`lw`, `lh`, `lhu`, `lb`, `lbu`, `mfc0`) respects the
//! R3000A load-delay slot.

use crate::iop_kernel::sparse_exports;
use crate::iop_state::{
    IOP_DMA_DICR, IOP_DMA_DICR2, IOP_DMA_SIF1, IOP_I_MASK, IOP_I_STAT, IOP_TMR5_COUNT,
    IOP_TMR5_MODE, STATE_DMA_INTR_TABLE, STATE_EXCEP_TABLE, STATE_INTR_DEPTH, STATE_INTR_TABLE,
    STATE_SIF_DMA_CB_ARG, STATE_SIF_DMA_CB_FN, STATE_TH_ALARM_TABLE, STATE_TH_CUR_TID,
    STATE_TH_EF_TABLE, STATE_TH_FPL_TABLE, STATE_TH_HAS_TIMERS, STATE_TH_MAX_TID,
    STATE_TH_MBX_TABLE, STATE_TH_NEXT_EXP_HI, STATE_TH_NEXT_EXP_LO, STATE_TH_READY_SEQ,
    STATE_TH_SEMA_TABLE, STATE_TH_SYS_STATUS, STATE_TH_SYSTIME_HI, STATE_TH_SYSTIME_HW_LAST,
    STATE_TH_SYSTIME_LO, STATE_TH_TCB_TABLE, STATE_TH_TICK_FN, STATE_TH_VPL_TABLE,
    STATE_TH_WAIT_AUX, STATE_TIMR_ALLOC_MASK, STATE_TIMR_HANDLERS, STATE_VBLANK_END_CNT,
    STATE_VBLANK_HANDLERS, STATE_VBLANK_POLL_FN, STATE_VBLANK_START_CNT, STATE_VBLANK_STATE,
    STATE_VBLANK_WAITERS,
};
use crate::irx::{
    EXPORT_NAME_LOADCORE, EXPORT_NAME_SYSMEM, EXPORT_NAME_THBASE, EXPORT_NAME_THEVENT,
    EXPORT_NAME_THFPOOL, EXPORT_NAME_THMSGBX, EXPORT_NAME_THSEMAP, EXPORT_NAME_THVPOOL,
    EXPORT_NAME_VBLANK, IrxBuilder,
};
use crate::mips::{Assembler, Label, cop0, reg};

// ---------------------------------------------------------------------------
// Internal THREADMAN TCB layout (60 slots x 128 bytes at `STATE_TH_TCB_TABLE`, `tid 1..=59`).
const MAX_THREADS: i16 = 60;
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
/// Thread is blocked in a wait call.
const THS_WAIT: i16 = 0x04;
/// Thread has been created or exited and awaits `StartThread`.
const THS_DORMANT: i16 = 0x10;

/// Wait type: blocked in `SleepThread`.
const WAIT_SLEEP: i16 = 1;
/// Wait type: blocked in `DelayThread`.
const WAIT_DELAY: i16 = 2;
/// Wait type: blocked in `WaitSema`.
const WAIT_SEMA: i16 = 3;
/// Wait type: blocked in `WaitEventFlag`.
const WAIT_EVF: i16 = 4;
/// Wait type: blocked in `ReceiveMbx`.
const WAIT_MBX: i16 = 5;
/// Wait type: blocked in `AllocateVpl`.
const WAIT_VPL: i16 = 6;
/// Wait type: blocked in `AllocateFpl`.
const WAIT_FPL: i16 = 7;

/// Default priority of Thread 1 (boot/idle loop).
const IDLE_THREAD_PRIO: i16 = 126;

// ---------------------------------------------------------------------------
// IOP kernel error codes (verified against pinned `ps2autotests`).
// ---------------------------------------------------------------------------

const KE_NO_MEMORY: i16 = -400;
const KE_ILLEGAL_ATTR: i16 = -401;
const KE_ILLEGAL_ENTRY: i16 = -402;
const KE_ILLEGAL_PRIORITY: i16 = -403;
const KE_ILLEGAL_STACK_SIZE: i16 = -404;
const KE_ILLEGAL_THID: i16 = -406;
const KE_UNKNOWN_THID: i16 = -407;
const KE_UNKNOWN_SEMID: i16 = -408;
const KE_UNKNOWN_EVFID: i16 = -409;
const KE_UNKNOWN_MBXID: i16 = -410;
const KE_UNKNOWN_VPLID: i16 = -411;
const KE_UNKNOWN_FPLID: i16 = -412;
const KE_DORMANT: i16 = -413;
const KE_NOT_DORMANT: i16 = -414;
const KE_NOT_WAIT: i16 = -416;
const KE_RELEASE_WAIT: i16 = -418;
const KE_SEMA_ZERO: i16 = -419;
const KE_SEMA_OVF: i16 = -420;
const KE_EVF_COND: i16 = -421;
const KE_EVF_MULTI: i16 = -422;
const KE_EVF_ILPAT: i16 = -423;
const KE_MBOX_NOMSG: i16 = -424;
const KE_WAIT_DELETE: i16 = -425;
const KE_ILLEGAL_MEMBLOCK: i16 = -426;
const KE_ILLEGAL_MEMSIZE: i16 = -427;

// ---------------------------------------------------------------------------
// Sync-object table layouts (each 32 slots x 32 bytes; every table places
// `WAIT_CNT` at `+0x18` so `sub_unwait_thread` shares one decrement path).
// ---------------------------------------------------------------------------

const OBJ_WAIT_CNT: i16 = 0x18;

// `STATE_TH_SEMA_TABLE` (`0x5000..0x5400`).
const SEMA_IN_USE: i16 = 0x00;
const SEMA_ATTR: i16 = 0x04;
const SEMA_OPTION: i16 = 0x08;
const SEMA_INIT: i16 = 0x0C;
const SEMA_MAX: i16 = 0x10;
const SEMA_CUR: i16 = 0x14;
const SEMA_WAIT_CNT: i16 = OBJ_WAIT_CNT;

// `STATE_TH_EF_TABLE` (`0x5800..0x5C00`).
const EF_IN_USE: i16 = 0x00;
const EF_ATTR: i16 = 0x04;
const EF_OPTION: i16 = 0x08;
const EF_INIT_BITS: i16 = 0x0C;
const EF_CUR_BITS: i16 = 0x10;
const EF_WAIT_CNT: i16 = OBJ_WAIT_CNT;

// `STATE_TH_MBX_TABLE` (`0x5C00..0x6000`).
const MBX_IN_USE: i16 = 0x00;
const MBX_ATTR: i16 = 0x04;
const MBX_OPTION: i16 = 0x08;
const MBX_MSG_CNT: i16 = 0x0C;
const MBX_HEAD: i16 = 0x10;
const MBX_TAIL: i16 = 0x14;
const MBX_WAIT_CNT: i16 = OBJ_WAIT_CNT;

// `STATE_TH_VPL_TABLE` (`0x6000..0x6400`).
const VPL_IN_USE: i16 = 0x00;
const VPL_ATTR: i16 = 0x04;
const VPL_OPTION: i16 = 0x08;
const VPL_USABLE_SIZE: i16 = 0x0C;
const VPL_FREE_SIZE: i16 = 0x10;
const VPL_BASE: i16 = 0x14;
const VPL_WAIT_CNT: i16 = OBJ_WAIT_CNT;
const VPL_POOL_END: i16 = 0x1C;
/// Per-pool header overhead subtracted from `CreateVpl` size (`vpool/{create,pallocate}.expected`).
const VPL_HEADER_OVERHEAD: i16 = 40;

// `STATE_TH_FPL_TABLE` (`0x6400..0x6800`).
const FPL_IN_USE: i16 = 0x00;
const FPL_ATTR: i16 = 0x04;
const FPL_OPTION: i16 = 0x08;
const FPL_BLK_SIZE: i16 = 0x0C;
const FPL_NUM_BLKS: i16 = 0x10;
const FPL_FREE_BLKS: i16 = 0x14;
const FPL_WAIT_CNT: i16 = OBJ_WAIT_CNT;
const FPL_BASE: i16 = 0x1C;

// `STATE_TH_WAIT_AUX` (`0x6800..0x6C00`, 32 slots x 32 B, indexed by `tid << 5`).
const WAUX_SEQ: i16 = 0x00;
const WAUX_ARG0: i16 = 0x04;
const WAUX_ARG1: i16 = 0x08;
const WAUX_ARG2: i16 = 0x0C;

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

/// Masks R3000A `COP0.STATUS.IEc` (bit 0) so `THREADMAN` wait/signal table
/// mutations cannot race with hardware IOP interrupts. Clobbers only `$t9`.
fn emit_iec_disable(a: &mut Assembler) {
    a.mfc0(reg::T9, cop0::STATUS);
    a.nop();
    a.andi(reg::T9, reg::T9, 0xFFFE);
    a.mtc0(reg::T9, cop0::STATUS);
    a.nop();
}

/// Increments `STATE_INTR_DEPTH` without clobbering outer interrupt nesting.
/// Clobbers only `$t5`.
fn emit_intr_depth_inc(a: &mut Assembler) {
    a.lw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    a.nop();
    a.addiu(reg::T5, reg::T5, 1);
    a.sw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
}

/// Decrements `STATE_INTR_DEPTH` without clobbering outer interrupt nesting.
/// Clobbers only `$t5`.
fn emit_intr_depth_dec(a: &mut Assembler) {
    a.lw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    a.nop();
    a.addiu(reg::T5, reg::T5, -1);
    a.sw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
}

/// Jumps to `target_reg`, atomically re-enabling `COP0.STATUS.IEc` via `rfe`
/// when `IM2` (bit 10) is enabled and `STATE_INTR_DEPTH == 0`, or plain
/// `jr target_reg; nop` inside interrupt context or standalone `IopTestVm`.
/// Requires `IEc == 0` on entry so `$k0`/`$k1` are exclusively owned.
fn emit_jr_maybe_rfe(a: &mut Assembler, target_reg: u8) {
    let no_rfe = a.new_label();
    a.lw(reg::K1, reg::ZERO, STATE_INTR_DEPTH);
    a.nop();
    a.bne(reg::K1, reg::ZERO, no_rfe);
    a.nop();
    a.mfc0(reg::K0, cop0::STATUS);
    a.nop();
    a.andi(reg::K1, reg::K0, 0x0400);
    a.beq(reg::K1, reg::ZERO, no_rfe);
    a.nop();
    a.ori(reg::K0, reg::ZERO, 0x0404);
    a.mtc0(reg::K0, cop0::STATUS);
    a.nop();
    a.jr(target_reg);
    a.rfe();
    a.bind(no_rfe);
    a.jr(target_reg);
    a.nop();
}

/// Shared internal labels passed to the `thevent`/`thmsgbx`/`thvpool`/`thfpool`
/// emitters inside `THREADMAN`.
struct ThreadmanShared {
    lbl_resched: Label,
    lbl_ret_reenable_iec: Label,
    lbl_ret_if_t8_reenable_iec: Label,
    sub_next_seq: Label,
    sub_unwait_thread: Label,
    sub_wake_all_deleted: Label,
    sub_pick_waiter: Label,
    sub_vpl_try_alloc: Label,
    sub_mul32: Label,
    imp_sysmem_alloc: Label,
    imp_sysmem_free: Label,
}

/// Export labels for `"thevent"` (`v0101`).
struct EventLabels {
    create: Label,
    delete: Label,
    set: Label,
    iset: Label,
    clear: Label,
    wait: Label,
    poll: Label,
    refer: Label,
}

/// Export labels for `"thmsgbx"` (`v0101`).
struct MbxLabels {
    create: Label,
    delete: Label,
    send: Label,
    isend: Label,
    receive: Label,
    poll: Label,
    refer: Label,
}

/// Export labels for `"thvpool"` (`v0101`).
struct VplLabels {
    create: Label,
    delete: Label,
    alloc: Label,
    palloc: Label,
    free: Label,
    refer: Label,
}

/// Export labels for `"thfpool"` (`v0101`).
struct FplLabels {
    create: Label,
    delete: Label,
    alloc: Label,
    palloc: Label,
    free: Label,
    refer: Label,
}

/// Builds the `THREADMAN` relocatable ELF32 IRX exporting all six tables:
/// `"thbase"` (`v0102`), `"thsemap"` (`v0101`), `"thevent"` (`v0101`),
/// `"thmsgbx"` (`v0101`), `"thvpool"` (`v0101`), and `"thfpool"` (`v0101`)
/// (`ps2tek`, "BIOS IOP THREADMAN").
///
/// Implements cooperative strict-priority IOP threads (`1..=31`, Thread 1 =
/// boot/idle at priority 126), stack and pool allocation via `SYSMEM 04h`/`05h`,
/// full R3000A callee-saved switch context save/restore, sleep/wakeup with
/// `wakeup_count`, delays, monotonic system clock, alarms, counting semaphores,
/// event flags, circular-list message boxes, variable/fixed memory pools, and
/// the `STATE_TH_TICK_FN` hook polled by `LOADCORE`'s idle loop.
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
    let lbl_thbase_2a = b.asm.new_label();
    let lbl_get_systime_low = b.asm.new_label();
    let lbl_thbase_2d = b.asm.new_label();

    // Shared `_start` stub for auxiliary export tables (`00h` returns 0).
    let lbl_aux_start = b.asm.new_label();

    // `thsemap` export labels.
    let lbl_create_sema = b.asm.new_label();
    let lbl_delete_sema = b.asm.new_label();
    let lbl_signal_sema = b.asm.new_label();
    let lbl_isignal_sema = b.asm.new_label();
    let lbl_wait_sema = b.asm.new_label();
    let lbl_poll_sema = b.asm.new_label();
    let lbl_refer_sema = b.asm.new_label();

    // `thevent`, `thmsgbx`, `thvpool`, `thfpool` export labels.
    let evf = EventLabels {
        create: b.asm.new_label(),
        delete: b.asm.new_label(),
        set: b.asm.new_label(),
        iset: b.asm.new_label(),
        clear: b.asm.new_label(),
        wait: b.asm.new_label(),
        poll: b.asm.new_label(),
        refer: b.asm.new_label(),
    };
    let mbx = MbxLabels {
        create: b.asm.new_label(),
        delete: b.asm.new_label(),
        send: b.asm.new_label(),
        isend: b.asm.new_label(),
        receive: b.asm.new_label(),
        poll: b.asm.new_label(),
        refer: b.asm.new_label(),
    };
    let vpl = VplLabels {
        create: b.asm.new_label(),
        delete: b.asm.new_label(),
        alloc: b.asm.new_label(),
        palloc: b.asm.new_label(),
        free: b.asm.new_label(),
        refer: b.asm.new_label(),
    };
    let fpl = FplLabels {
        create: b.asm.new_label(),
        delete: b.asm.new_label(),
        alloc: b.asm.new_label(),
        palloc: b.asm.new_label(),
        free: b.asm.new_label(),
        refer: b.asm.new_label(),
    };

    // Internal scheduler & sync helpers.
    let lbl_tick = b.asm.new_label();
    let sub_tick_timers_if_due = b.asm.new_label();
    let sub_tick_timers = b.asm.new_label();
    let lbl_resched = b.asm.new_label();
    let lbl_resched_from_irq = b.asm.new_label();
    let lbl_irq_handler = b.asm.new_label();
    let lbl_irq_return = b.asm.new_label();
    let lbl_ret_reenable_iec = b.asm.new_label();
    let lbl_ret_if_t8_reenable_iec = b.asm.new_label();
    let sub_next_seq = b.asm.new_label();
    let sub_unwait_thread = b.asm.new_label();
    let sub_wake_all_deleted = b.asm.new_label();
    let sub_pick_waiter = b.asm.new_label();
    let sub_vpl_try_alloc = b.asm.new_label();
    let sub_mul32 = b.asm.new_label();
    let sub_usec_to_ticks = b.asm.new_label();
    let sub_sync_systime = b.asm.new_label();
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
        (0x2A, lbl_thbase_2a),
        (0x2B, lbl_get_systime_low),
        (0x2D, lbl_thbase_2d),
    ]);
    let exp_thbase = b.emit_export_table(EXPORT_NAME_THBASE, 0x0102, &thbase_exports);

    let thsemap_exports = sparse_exports(&[
        (0x00, lbl_aux_start),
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

    let thevent_exports = sparse_exports(&[
        (0x00, lbl_aux_start),
        (0x04, evf.create),
        (0x05, evf.delete),
        (0x06, evf.set),
        (0x07, evf.iset),
        (0x08, evf.clear),
        (0x09, evf.clear),
        (0x0A, evf.wait),
        (0x0B, evf.poll),
        (0x0D, evf.refer),
        (0x0E, evf.refer),
    ]);
    let exp_thevent = b.emit_export_table(EXPORT_NAME_THEVENT, 0x0101, &thevent_exports);

    let thmsgbx_exports = sparse_exports(&[
        (0x00, lbl_aux_start),
        (0x04, mbx.create),
        (0x05, mbx.delete),
        (0x06, mbx.send),
        (0x07, mbx.isend),
        (0x08, mbx.receive),
        (0x09, mbx.poll),
        (0x0B, mbx.refer),
        (0x0C, mbx.refer),
    ]);
    let exp_thmsgbx = b.emit_export_table(EXPORT_NAME_THMSGBX, 0x0101, &thmsgbx_exports);

    let thvpool_exports = sparse_exports(&[
        (0x00, lbl_aux_start),
        (0x04, vpl.create),
        (0x05, vpl.delete),
        (0x06, vpl.alloc),
        (0x07, vpl.palloc),
        (0x08, vpl.palloc),
        (0x09, vpl.free),
        (0x0B, vpl.refer),
        (0x0C, vpl.refer),
    ]);
    let exp_thvpool = b.emit_export_table(EXPORT_NAME_THVPOOL, 0x0101, &thvpool_exports);

    let thfpool_exports = sparse_exports(&[
        (0x00, lbl_aux_start),
        (0x04, fpl.create),
        (0x05, fpl.delete),
        (0x06, fpl.alloc),
        (0x07, fpl.palloc),
        (0x08, fpl.palloc),
        (0x09, fpl.free),
        (0x0B, fpl.refer),
        (0x0C, fpl.refer),
    ]);
    let exp_thfpool = b.emit_export_table(EXPORT_NAME_THFPOOL, 0x0101, &thfpool_exports);

    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];
    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04, 0x05]);
    let imp_sysmem_alloc = sm_stubs[0];
    let imp_sysmem_free = sm_stubs[1];

    let shared = ThreadmanShared {
        lbl_resched,
        lbl_ret_reenable_iec,
        lbl_ret_if_t8_reenable_iec,
        sub_next_seq,
        sub_unwait_thread,
        sub_wake_all_deleted,
        sub_pick_waiter,
        sub_vpl_try_alloc,
        sub_mul32,
        imp_sysmem_alloc,
        imp_sysmem_free,
    };

    // ------------------------------------------------------------------------
    // 00h _start: seed Thread 1 (boot/idle, priority 126), install
    // `STATE_TH_TICK_FN`, and register all six `THREADMAN` export tables.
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
    b.asm.sw(reg::T1, reg::ZERO, STATE_TH_MAX_TID);
    b.asm.sw(reg::T1, reg::ZERO, STATE_TH_READY_SEQ);

    b.la_reloc(reg::T0, lbl_tick);
    b.asm.sw(reg::T0, reg::ZERO, STATE_TH_TICK_FN);
    // Register hardware Interrupt (ExcCode 0) preemptive dispatcher in
    // `EXCEPMAN`'s `STATE_EXCEP_TABLE[0]`.
    b.la_reloc(reg::T0, lbl_irq_handler);
    b.asm.sw(reg::T0, reg::ZERO, STATE_EXCEP_TABLE);

    // Reserve 32-bit IOP hardware Timer 5 in `STATE_TIMR_ALLOC_MASK` (bit 5)
    // and start it free-running at 1:1 36.864 MHz (`mode = 0`, no IRQs) to back
    // `GetSystemTime`, `GetSystemTimeLow`, `DelayThread`, and `SetAlarm`.
    b.asm.lw(reg::T0, reg::ZERO, STATE_TIMR_ALLOC_MASK);
    b.asm.li32(reg::T1, IOP_TMR5_MODE); // fills load-delay slot of $t0
    b.asm.ori(reg::T0, reg::T0, 1 << 5);
    b.asm.sw(reg::T0, reg::ZERO, STATE_TIMR_ALLOC_MASK);
    b.asm.sw(reg::ZERO, reg::T1, 0);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_TH_SYSTIME_HW_LAST);

    for exp in [exp_thbase, exp_thsemap, exp_thevent, exp_thmsgbx, exp_thvpool, exp_thfpool] {
        b.la_reloc(reg::A0, exp);
        b.jal_reloc(imp_reg_lib);
        b.asm.nop();
    }

    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_aux_start);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 04h` CreateThread($a0 = iop_thread_t*) -> tid (2..=31) | err
    // Layout (`thread/create.irx`): { attr(+0), option(+4), thread(+8),
    //   stacksize(+12), priority(+16) }.
    // Initial `currentPriority` is 0 until `StartThread` (`thread/create.expected`).
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_create_th);
    let ct_fail_code = b.asm.new_label();
    let ct_err_mem = b.asm.new_label();
    let ct_err_attr = b.asm.new_label();
    let ct_err_entry = b.asm.new_label();
    let ct_err_prio = b.asm.new_label();
    let ct_err_stack = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.mov(reg::S0, reg::A0);
    b.asm.beq(reg::S0, reg::ZERO, ct_err_attr);
    b.asm.nop();

    // Load attr, entry, stacksize, priority.
    b.asm.lw(reg::T0, reg::S0, 0); // attr
    b.asm.lw(reg::T1, reg::S0, 8); // entry
    b.asm.lw(reg::T2, reg::S0, 12); // stacksize
    b.asm.lw(reg::T3, reg::S0, 16); // priority
    // Valid attr bits: TH_UMODE (0x8) | TH_ASM (0x0100_0000) | TH_C (0x0200_0000).
    b.asm.li32(reg::T4, !0x0300_0008u32); // fills load-delay slot
    b.asm.and(reg::T5, reg::T0, reg::T4);
    b.asm.bne(reg::T5, reg::ZERO, ct_err_attr);
    b.asm.nop();
    // entry must be 4-byte aligned (NULL and 0xFFFF_FFFC are accepted per `thread/create.expected`).
    b.asm.andi(reg::T5, reg::T1, 3);
    b.asm.bne(reg::T5, reg::ZERO, ct_err_entry);
    b.asm.nop();
    // 1 <= priority <= 126.
    b.asm.blez(reg::T3, ct_err_prio);
    b.asm.nop();
    b.asm.sltiu(reg::T5, reg::T3, 127);
    b.asm.beq(reg::T5, reg::ZERO, ct_err_prio);
    b.asm.nop();
    // Unsigned stacksize >= 0x130 (rejects 300 with KE_ILLEGAL_STACK_SIZE;
    // huge unsigned ~0 passes this check and fails with KE_NO_MEMORY).
    b.asm.sltiu(reg::T5, reg::T2, 0x130);
    b.asm.bne(reg::T5, reg::ZERO, ct_err_stack);
    b.asm.nop();
    b.asm.li32(reg::T4, 0x0018_0000);
    b.asm.sltu(reg::T5, reg::T2, reg::T4);
    b.asm.beq(reg::T5, reg::ZERO, ct_err_mem);
    b.asm.nop();

    // Round stack size up to 256-byte boundary (`(sz + 0xFF) & !0xFF`).
    b.asm.addiu(reg::S1, reg::T2, 0xFF);
    b.asm.addiu(reg::T4, reg::ZERO, -256);
    b.asm.and(reg::S1, reg::S1, reg::T4);

    // Find a free TCB slot in `2..=59`.
    b.asm.addiu(reg::S2, reg::ZERO, 2);
    let ct_scan = b.asm.here();
    let ct_slot_ok = b.asm.new_label();
    b.asm.sltiu(reg::T4, reg::S2, MAX_THREADS);
    b.asm.beq(reg::T4, reg::ZERO, ct_err_mem);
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
    b.asm.beq(reg::V0, reg::ZERO, ct_err_mem);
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
    b.asm.sw(reg::ZERO, reg::S3, TCB_CUR_PRIO); // 0 until StartThread
    b.asm.sw(reg::GP, reg::S3, TCB_CTX_GP);

    b.asm.lw(reg::T4, reg::ZERO, STATE_TH_MAX_TID);
    b.asm.nop();
    b.asm.sltu(reg::T5, reg::T4, reg::S2);
    let ct_no_max = b.asm.new_label();
    b.asm.beq(reg::T5, reg::ZERO, ct_no_max);
    b.asm.nop();
    b.asm.sw(reg::S2, reg::ZERO, STATE_TH_MAX_TID);
    b.asm.bind(ct_no_max);

    b.asm.mov(reg::V0, reg::S2); // return tid
    b.asm.beq(reg::ZERO, reg::ZERO, ct_fail_code);
    b.asm.nop();

    b.asm.bind(ct_err_mem);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NO_MEMORY);
    b.asm.beq(reg::ZERO, reg::ZERO, ct_fail_code);
    b.asm.nop();
    b.asm.bind(ct_err_attr);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_ATTR);
    b.asm.beq(reg::ZERO, reg::ZERO, ct_fail_code);
    b.asm.nop();
    b.asm.bind(ct_err_entry);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_ENTRY);
    b.asm.beq(reg::ZERO, reg::ZERO, ct_fail_code);
    b.asm.nop();
    b.asm.bind(ct_err_prio);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_PRIORITY);
    b.asm.beq(reg::ZERO, reg::ZERO, ct_fail_code);
    b.asm.nop();
    b.asm.bind(ct_err_stack);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_STACK_SIZE);

    b.asm.bind(ct_fail_code);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 05h` DeleteThread($a0 = tid) -> 0 | KE_ILLEGAL_THID |
    //   KE_UNKNOWN_THID | KE_NOT_DORMANT (`thread/delete.expected`).
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_delete_th);
    let dt_done = b.asm.new_label();
    let dt_err_illegal = b.asm.new_label();
    let dt_err_unknown = b.asm.new_label();
    let dt_err_not_dorm = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    // TH_SELF (0) -> KE_ILLEGAL_THID (-406).
    b.asm.beq(reg::A0, reg::ZERO, dt_err_illegal);
    b.asm.nop();
    // Out-of-range tid -> KE_UNKNOWN_THID (-407).
    b.asm.sltiu(reg::T0, reg::A0, MAX_THREADS);
    b.asm.beq(reg::T0, reg::ZERO, dt_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::S0, reg::A0, 7);
    b.asm.addiu(reg::S0, reg::S0, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::S0, TCB_STATUS);
    b.asm.lw(reg::T1, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, dt_err_unknown);
    b.asm.nop();
    // Deleting current thread by explicit tid, Thread 1, or non-dormant -> KE_NOT_DORMANT (-414).
    b.asm.beq(reg::A0, reg::T1, dt_err_not_dorm);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, 1);
    b.asm.beq(reg::A0, reg::T3, dt_err_not_dorm);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, THS_DORMANT);
    b.asm.bne(reg::T2, reg::T3, dt_err_not_dorm);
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
    b.asm.beq(reg::ZERO, reg::ZERO, dt_done);
    b.asm.nop();
    b.asm.bind(dt_err_illegal);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_THID);
    b.asm.beq(reg::ZERO, reg::ZERO, dt_done);
    b.asm.nop();
    b.asm.bind(dt_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_THID);
    b.asm.beq(reg::ZERO, reg::ZERO, dt_done);
    b.asm.nop();
    b.asm.bind(dt_err_not_dorm);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NOT_DORMANT);
    b.asm.bind(dt_done);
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
    emit_iec_disable(&mut b.asm);
    let st_err_illegal = b.asm.new_label();
    let st_err_unknown = b.asm.new_label();
    let st_err_not_dorm = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, st_err_illegal);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, MAX_THREADS);
    b.asm.beq(reg::T0, reg::ZERO, st_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.addiu(reg::T3, reg::ZERO, THS_DORMANT);
    b.asm.beq(reg::T2, reg::ZERO, st_err_unknown);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::T3, st_err_not_dorm);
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

    b.asm.bind(st_err_illegal);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_THID);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(st_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_THID);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(st_err_not_dorm);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NOT_DORMANT);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_reenable_iec);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 08h` ExitThread(): marks current thread DORMANT and reschedules.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_exit_th);
    emit_iec_disable(&mut b.asm);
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
    emit_iec_disable(&mut b.asm);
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
    // `thbase 0Ah`/`0Bh` TerminateThread / iTerminateThread($a0 = tid) -> 0 | err
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_term_th);
    let tt_err_illegal = b.asm.new_label();
    let tt_err_unknown = b.asm.new_label();
    let tt_err_dormant = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, tt_err_illegal);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.sltiu(reg::T0, reg::A0, MAX_THREADS); // fills load-delay slot of $t1
    b.asm.beq(reg::A0, reg::T1, tt_err_illegal);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, tt_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::T5, reg::A0, 7);
    b.asm.addiu(reg::T5, reg::T5, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T3, reg::T5, TCB_STATUS);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, tt_err_unknown);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::ZERO, THS_DORMANT);
    b.asm.beq(reg::T3, reg::T4, tt_err_dormant);
    b.asm.nop();
    // If blocked on any sync object, decrement its waiter count cleanly.
    let tt_not_wait = b.asm.new_label();
    b.asm.addiu(reg::T6, reg::ZERO, THS_WAIT);
    b.asm.bne(reg::T3, reg::T6, tt_not_wait);
    b.asm.nop();
    b.asm.mov(reg::T9, reg::RA);
    b.asm.mov(reg::A0, reg::T5);
    b.asm.bal(sub_unwait_thread);
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    b.asm.bind(tt_not_wait);
    b.asm.addiu(reg::T4, reg::ZERO, THS_DORMANT);
    b.asm.sw(reg::T4, reg::T5, TCB_STATUS); // preserve TCB_CUR_PRIO (`thread/stat.expected`)
    b.asm.sw(reg::ZERO, reg::T5, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T5, TCB_WAIT_ID);
    b.asm.sw(reg::ZERO, reg::T5, TCB_WAKEUP_CNT);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(tt_err_illegal);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_THID);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(tt_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_THID);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(tt_err_dormant);
    b.asm.addiu(reg::V0, reg::ZERO, KE_DORMANT);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 0Eh`/`0Fh` ChangeThreadPriority / iChangeThreadPriority($a0 = tid, $a1 = prio)
    // ------------------------------------------------------------------------
    let chg_prio_body = b.asm.new_label();
    b.asm.bind(lbl_chg_prio);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // do_resched = 1
    b.asm.beq(reg::ZERO, reg::ZERO, chg_prio_body);
    b.asm.nop();
    b.asm.bind(lbl_ichg_prio);
    b.asm.mov(reg::T8, reg::ZERO); // do_resched = 0

    b.asm.bind(chg_prio_body);
    let cp_err_unknown = b.asm.new_label();
    let cp_err_prio = b.asm.new_label();
    let cp_err_dormant = b.asm.new_label();
    let cp_have_tid = b.asm.new_label();
    b.asm.bne(reg::A0, reg::ZERO, cp_have_tid);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.bind(cp_have_tid);
    b.asm.blez(reg::A0, cp_err_unknown);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, MAX_THREADS);
    b.asm.beq(reg::T0, reg::ZERO, cp_err_unknown);
    b.asm.nop();
    b.asm.blez(reg::A1, cp_err_prio);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A1, 127);
    b.asm.beq(reg::T0, reg::ZERO, cp_err_prio);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.addiu(reg::T3, reg::ZERO, THS_DORMANT);
    b.asm.beq(reg::T2, reg::ZERO, cp_err_unknown);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::T3, cp_err_dormant);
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
    b.asm.bind(cp_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_THID);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();
    b.asm.bind(cp_err_prio);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_PRIORITY);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();
    b.asm.bind(cp_err_dormant);
    b.asm.addiu(reg::V0, reg::ZERO, KE_DORMANT);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 10h`/`11h` RotateThreadReadyQueue / iRotateThreadReadyQueue($a0 = prio)
    // ------------------------------------------------------------------------
    let rot_body = b.asm.new_label();
    b.asm.bind(lbl_rot_q);
    emit_iec_disable(&mut b.asm);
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
    b.asm.sltiu(reg::T4, reg::T0, MAX_THREADS);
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
    // `thbase 12h`/`13h` ReleaseWaitThread / iReleaseWaitThread($a0 = tid) ->
    //   0 | KE_ILLEGAL_THID (-406) | KE_UNKNOWN_THID (-407) | KE_NOT_WAIT (-416)
    //   (`thread/releasewait.expected`).
    // ------------------------------------------------------------------------
    let rw_body = b.asm.new_label();
    b.asm.bind(lbl_rel_wait);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::T8, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, rw_body);
    b.asm.nop();
    b.asm.bind(lbl_irel_wait);
    b.asm.mov(reg::T8, reg::ZERO);

    b.asm.bind(rw_body);
    let rw_err_illegal = b.asm.new_label();
    let rw_err_unknown = b.asm.new_label();
    let rw_err_not_wait = b.asm.new_label();
    // Both TH_SELF (0) and explicit cur_tid return KE_ILLEGAL_THID (-406).
    b.asm.beq(reg::A0, reg::ZERO, rw_err_illegal);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.sltiu(reg::T1, reg::A0, MAX_THREADS); // fills load-delay slot of $t0
    b.asm.beq(reg::A0, reg::T0, rw_err_illegal);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, rw_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::T5, reg::A0, 7);
    b.asm.addiu(reg::T5, reg::T5, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T5, TCB_STATUS);
    b.asm.addiu(reg::T3, reg::ZERO, THS_WAIT);
    b.asm.beq(reg::T2, reg::ZERO, rw_err_unknown);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::T3, rw_err_not_wait);
    b.asm.nop();
    // Decrement wait count on whichever sync object the thread is waiting on.
    b.asm.mov(reg::T9, reg::RA);
    b.asm.mov(reg::A0, reg::T5);
    b.asm.bal(sub_unwait_thread);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, THS_READY);
    b.asm.sw(reg::T2, reg::T5, TCB_STATUS);
    b.asm.addiu(reg::T2, reg::ZERO, KE_RELEASE_WAIT);
    b.asm.sw(reg::T2, reg::T5, TCB_CTX_V0);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T5, TCB_READY_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T8, reg::ZERO, lbl_resched);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rw_err_illegal);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_THID);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();
    b.asm.bind(rw_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_THID);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();
    b.asm.bind(rw_err_not_wait);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NOT_WAIT);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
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
    b.asm.sltiu(reg::T0, reg::A0, MAX_THREADS);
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
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_THID);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 18h` SleepThread() -> 0
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_sleep_th);
    emit_iec_disable(&mut b.asm);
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
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_reenable_iec);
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
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // resched = 1
    b.asm.beq(reg::ZERO, reg::ZERO, wk_body);
    b.asm.nop();
    b.asm.bind(lbl_iwake_th);
    b.asm.mov(reg::T8, reg::ZERO); // resched = 0

    b.asm.bind(wk_body);
    let wk_err_illegal = b.asm.new_label();
    let wk_err_unknown = b.asm.new_label();
    let wk_err_dormant = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, wk_err_illegal);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, MAX_THREADS);
    b.asm.beq(reg::T0, reg::ZERO, wk_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T2, reg::T1, TCB_STATUS);
    b.asm.lw(reg::T3, reg::T1, TCB_WAIT_TYPE);
    b.asm.addiu(reg::T4, reg::ZERO, THS_DORMANT);
    b.asm.beq(reg::T2, reg::ZERO, wk_err_unknown);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::T4, wk_err_dormant);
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
    b.asm.sw(reg::ZERO, reg::T1, TCB_CTX_V0);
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
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();

    b.asm.bind(wk_err_illegal);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_THID);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();
    b.asm.bind(wk_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_THID);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();
    b.asm.bind(wk_err_dormant);
    b.asm.addiu(reg::V0, reg::ZERO, KE_DORMANT);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 1Bh`/`1Ch` CancelWakeupThread / iCancelWakeupThread($a0 = tid)
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_cancel_wake);
    b.asm.mfc0(reg::T8, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T9, reg::T8, 0xFFFE);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.nop();
    let cw_fail = b.asm.new_label();
    let cw_have_tid = b.asm.new_label();
    b.asm.bne(reg::A0, reg::ZERO, cw_have_tid);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.bind(cw_have_tid);
    b.asm.blez(reg::A0, cw_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, MAX_THREADS);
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
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(cw_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_THID);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 21h` DelayThread($a0 = usec) -> 0
    // Treats `$a0` as unsigned (so `DelayThread(~0)` waits indefinitely).
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_delay_th);
    emit_iec_disable(&mut b.asm);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(sub_usec_to_ticks); // ($v0 = lo, $v1 = hi)
    b.asm.nop();
    // Ensure at least 1 tick delta so `DelayThread(0)` still yields cleanly.
    let dly_nz = b.asm.new_label();
    b.asm.or(reg::T0, reg::V0, reg::V1);
    b.asm.bne(reg::T0, reg::ZERO, dly_nz);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.bind(dly_nz);
    // Sync `STATE_TH_SYSTIME_LO/HI` to live 36.864 MHz Timer 5.
    b.asm.mov(reg::T0, reg::ZERO);
    b.asm.bal(sub_sync_systime); // returns $t2 = lo, $t3 = hi; preserves $v0, $v1, $t9
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    // target = systime + (v1:v0)
    b.asm.lw(reg::T4, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.addu(reg::T5, reg::T2, reg::V0); // target_lo (fills $t4 load-delay)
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
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::ZERO, STATE_TH_HAS_TIMERS);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_TH_NEXT_EXP_LO);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_TH_NEXT_EXP_HI);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 22h` GetSystemTime($a0 = SysClock*) -> 0
    // Syncs 64-bit system clock against 32-bit hardware Timer 5 (36.864 MHz),
    // falling back to +64 ticks in standalone `IopTestVm` without hardware timers.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_get_systime);
    b.asm.mfc0(reg::T8, cop0::STATUS);
    b.asm.mov(reg::T7, reg::RA); // save $ra (fills $t8 load-delay)
    b.asm.andi(reg::T9, reg::T8, 0xFFFE);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.addiu(reg::T0, reg::ZERO, 64);
    b.asm.bal(sub_sync_systime); // returns $t2 = lo, $t3 = hi
    b.asm.nop();
    let gst_null = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, gst_null);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::A0, 0);
    b.asm.sw(reg::T3, reg::A0, 4);
    b.asm.bind(gst_null);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.jr(reg::T7);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 23h`/`24h` SetAlarm / iSetAlarm($a0 = clock, $a1 = cb, $a2 = arg)
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_set_alarm);
    b.asm.mfc0(reg::T8, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T9, reg::T8, 0xFFFE);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.nop();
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
    b.asm.mov(reg::T6, reg::T0); // save alarm slot ptr
    b.asm.mov(reg::T7, reg::RA); // save $ra
    b.asm.mov(reg::T0, reg::ZERO);
    b.asm.bal(sub_sync_systime); // returns $t2 = now_lo, $t3 = now_hi
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T7);
    b.asm.lw(reg::T4, reg::A0, 0); // delta_lo
    b.asm.lw(reg::T5, reg::A0, 4); // delta_hi
    b.asm.nop();
    b.asm.addu(reg::T0, reg::T2, reg::T4); // target_lo
    b.asm.sltu(reg::T1, reg::T0, reg::T2); // carry
    b.asm.addu(reg::T3, reg::T3, reg::T5);
    b.asm.addu(reg::T3, reg::T3, reg::T1); // target_hi
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.sw(reg::T2, reg::T6, ALARM_ACTIVE);
    b.asm.sw(reg::T0, reg::T6, ALARM_TARGET_LO);
    b.asm.sw(reg::T3, reg::T6, ALARM_TARGET_HI);
    b.asm.sw(reg::A1, reg::T6, ALARM_CB);
    b.asm.sw(reg::A2, reg::T6, ALARM_ARG);
    b.asm.sw(reg::T2, reg::ZERO, STATE_TH_HAS_TIMERS);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_TH_NEXT_EXP_LO);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_TH_NEXT_EXP_HI);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(sa_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 25h`/`26h` CancelAlarm / iCancelAlarm($a0 = cb, $a1 = arg)
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_cancel_alarm);
    b.asm.mfc0(reg::T8, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T9, reg::T8, 0xFFFE);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.nop();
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
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(ca_next);
    b.asm.addiu(reg::T0, reg::T0, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, ca_scan);
    b.asm.nop();
    b.asm.bind(ca_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.mtc0(reg::T8, cop0::STATUS);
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
    // `thbase 2Ah` (fno=42) -> 0
    // Exact semantics are not known (omitted from pinned `ps2tek`); boundary
    // runs observed game IRXs importing `thbase 2Ah` (`ver=0x0102`) and calling
    // it with `(0, 0, 0)` (`docs/hw/bios.md`).
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_thbase_2a);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 2Bh` GetSystemTimeLow() -> low 32 bits of monotonic system clock
    // (observed in `thbase@0x0102:[0x2b, 0x2d]` retail IRX imports).
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_get_systime_low);
    b.asm.mfc0(reg::T8, cop0::STATUS);
    b.asm.mov(reg::T7, reg::RA); // save $ra (fills $t8 load-delay)
    b.asm.andi(reg::T9, reg::T8, 0xFFFE);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.mov(reg::T0, reg::ZERO);
    b.asm.bal(sub_sync_systime); // returns $t2 = lo, $t3 = hi
    b.asm.nop();
    b.asm.mov(reg::V0, reg::T2);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.jr(reg::T7);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thbase 2Dh` provisional export (observed in `thbase@0x0102:[0x2b, 0x2d]`
    // retail IRX imports; exact semantics not known, returns 0 cleanly).
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_thbase_2d);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 04h` CreateSema($a0 = iop_sema_t*) -> sid (1..=31) | err
    // Layout: { attr(+0), option(+4), initial(+8), max(+12) }.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_create_sema);
    let cs_err_attr = b.asm.new_label();
    let cs_err_mem = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, cs_err_attr);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A0, 0); // attr (SA_THFIFO=0, SA_THPRI=1)
    b.asm.lw(reg::T1, reg::A0, 4); // option
    b.asm.lw(reg::T2, reg::A0, 8); // initial
    b.asm.lw(reg::T3, reg::A0, 12); // max
    b.asm.addiu(reg::T4, reg::ZERO, -2); // !1 (fills load-delay slot)
    b.asm.and(reg::T5, reg::T0, reg::T4);
    b.asm.bne(reg::T5, reg::ZERO, cs_err_attr);
    b.asm.nop();
    b.asm.blez(reg::T3, cs_err_attr); // max must be >= 1
    b.asm.nop();
    b.asm.bltz(reg::T2, cs_err_attr); // initial >= 0
    b.asm.nop();
    b.asm.slt(reg::T4, reg::T3, reg::T2); // max < initial?
    b.asm.bne(reg::T4, reg::ZERO, cs_err_attr);
    b.asm.nop();

    b.asm.addiu(reg::T4, reg::ZERO, 1); // sid 1..=31
    let cs_scan = b.asm.here();
    let cs_found = b.asm.new_label();
    b.asm.sltiu(reg::T5, reg::T4, 32);
    b.asm.beq(reg::T5, reg::ZERO, cs_err_mem);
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
    b.asm.bind(cs_err_attr);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_ATTR);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(cs_err_mem);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NO_MEMORY);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 05h` DeleteSema($a0 = sid) -> 0 | KE_UNKNOWN_SEMID
    // Wakes any waiting threads with `KE_WAIT_DELETE`, frees slot, reschedules.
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

    b.asm.mov(reg::T9, reg::RA);
    b.asm.mov(reg::A1, reg::A0);
    b.asm.addiu(reg::A0, reg::ZERO, WAIT_SEMA);
    b.asm.bal(sub_wake_all_deleted);
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();
    b.asm.bind(ds_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_SEMID);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 06h`/`07h` SignalSema / iSignalSema($a0 = sid) -> 0 | err
    // Selects waiter by `SA_THFIFO` (0) or `SA_THPRI` (1).
    // ------------------------------------------------------------------------
    let sig_body = b.asm.new_label();
    b.asm.bind(lbl_signal_sema);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // resched = 1
    b.asm.beq(reg::ZERO, reg::ZERO, sig_body);
    b.asm.nop();
    b.asm.bind(lbl_isignal_sema);
    b.asm.mov(reg::T8, reg::ZERO); // resched = 0

    b.asm.bind(sig_body);
    let sig_err_unknown = b.asm.new_label();
    let sig_err_ovf = b.asm.new_label();
    b.asm.blez(reg::A0, sig_err_unknown);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, sig_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::A3, reg::A0, 5);
    b.asm.addiu(reg::A3, reg::A3, STATE_TH_SEMA_TABLE); // $a3 = sema_ptr
    b.asm.lw(reg::T1, reg::A3, SEMA_IN_USE);
    b.asm.lw(reg::T2, reg::A3, SEMA_ATTR);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, sig_err_unknown);
    b.asm.nop();

    // Pick next waiter on `(WAIT_SEMA, sid)` respecting `SA_THPRI`.
    b.asm.mov(reg::T9, reg::RA);
    b.asm.mov(reg::A1, reg::A0); // wait_id = sid
    b.asm.addiu(reg::A0, reg::ZERO, WAIT_SEMA);
    b.asm.andi(reg::A2, reg::T2, 1); // by_prio = attr & 1
    b.asm.bal(sub_pick_waiter); // ($v0 = tid, $v1 = tcb_ptr)
    b.asm.nop();
    let sig_inc_cnt = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, sig_inc_cnt);
    b.asm.nop();

    // Wake chosen waiter (`$v1` = tcb_ptr).
    b.asm.mov(reg::A2, reg::V1);
    b.asm.lw(reg::T0, reg::A3, SEMA_WAIT_CNT);
    b.asm.addiu(reg::T1, reg::ZERO, THS_READY);
    b.asm.sw(reg::T1, reg::A2, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::A2, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::A2, TCB_WAIT_ID);
    b.asm.sw(reg::ZERO, reg::A2, TCB_CTX_V0);
    let sig_skip_dec = b.asm.new_label();
    b.asm.blez(reg::T0, sig_skip_dec);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, -1);
    b.asm.sw(reg::T0, reg::A3, SEMA_WAIT_CNT);
    b.asm.bind(sig_skip_dec);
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
    b.asm.mov(reg::RA, reg::T9);
    b.asm.lw(reg::T0, reg::A3, SEMA_CUR);
    b.asm.lw(reg::T1, reg::A3, SEMA_MAX);
    b.asm.nop();
    b.asm.slt(reg::T2, reg::T0, reg::T1);
    b.asm.beq(reg::T2, reg::ZERO, sig_err_ovf);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::A3, SEMA_CUR);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();

    b.asm.bind(sig_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_SEMID);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();
    b.asm.bind(sig_err_ovf);
    b.asm.addiu(reg::V0, reg::ZERO, KE_SEMA_OVF);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_if_t8_reenable_iec);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 08h` WaitSema($a0 = sid) -> 0 | err
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_wait_sema);
    emit_iec_disable(&mut b.asm);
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
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_reenable_iec);
    b.asm.nop();

    b.asm.bind(ws_block);
    b.asm.lw(reg::T4, reg::T1, SEMA_WAIT_CNT);
    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.sw(reg::T4, reg::T1, SEMA_WAIT_CNT);
    b.asm.sll(reg::T7, reg::T5, 5);
    b.asm.addiu(reg::T7, reg::T7, STATE_TH_WAIT_AUX);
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
    b.asm.sw(reg::V1, reg::T7, WAUX_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();

    b.asm.bind(ws_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_SEMID);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_reenable_iec);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 09h` PollSema($a0 = sid) -> 0 | KE_UNKNOWN_SEMID | KE_SEMA_ZERO
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_poll_sema);
    emit_iec_disable(&mut b.asm);
    let ps_err_unknown = b.asm.new_label();
    let ps_err_zero = b.asm.new_label();
    b.asm.blez(reg::A0, ps_err_unknown);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, ps_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_SEMA_TABLE);
    b.asm.lw(reg::T2, reg::T1, SEMA_IN_USE);
    b.asm.lw(reg::T3, reg::T1, SEMA_CUR);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, ps_err_unknown);
    b.asm.nop();
    b.asm.blez(reg::T3, ps_err_zero);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.sw(reg::T3, reg::T1, SEMA_CUR);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(ps_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_SEMID);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(ps_err_zero);
    b.asm.addiu(reg::V0, reg::ZERO, KE_SEMA_ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_ret_reenable_iec);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `thsemap 0Bh`/`0Ch` ReferSemaStatus / iReferSemaStatus($a0 = sid, $a1 = info)
    // Layout (24 bytes): +00 attr, +04 option, +08 initial, +0C max,
    //   +10 current, +14 numWaitThreads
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
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_SEMID);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Emit the four remaining `THREADMAN` export tables.
    emit_thevent(&mut b, &shared, &evf);
    emit_thmsgbx(&mut b, &shared, &mbx);
    emit_thvpool(&mut b, &shared, &vpl);
    emit_thfpool(&mut b, &shared, &fpl);
    emit_threadman_sync_helpers(&mut b, &shared);

    // ------------------------------------------------------------------------
    // `STATE_TH_TICK_FN($a0 = idle_fast_poll)`: called from `LOADCORE`'s idle
    // loop (`$a0 = 1` on tight poll, `$a0 = 0` on slow-path / direct test calls).
    // When `$a0 != 0`, first performs a lock-free, zero-COP0, zero-RAM-write
    // check against the cached earliest timer expiration (`STATE_TH_NEXT_EXP_*`)
    // and returns immediately while `now < next_exp`.
    // Full path (`$a0 == 0` or expiration reached):
    // 1. Syncs monotonic system time to Timer 5 (or +128 ticks in IopTestVm).
    // 2. Fires any expired alarms (with `STATE_INTR_DEPTH += 1`), re-arming if
    //    the callback returns a non-zero tick delta, and tracks earliest future
    //    expiration in `($s4 = has_any, $s5 = min_lo, $s6 = min_hi)`.
    // 3. Wakes any expired `DelayThread` threads (`wait_type == WAIT_DELAY`),
    //    updating `($s4, $s5, $s6)` for any still-waiting threads.
    // 4. Publishes `STATE_TH_HAS_TIMERS` and `STATE_TH_NEXT_EXP_LO/HI`, restores
    //    its prologue frame, and tail-jumps to `lbl_resched`!
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_tick);
    let tk_do_full = b.asm.new_label();
    let tk_fast_ret = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, tk_do_full);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::ZERO, STATE_TH_NEXT_EXP_LO);
    b.asm.lw(reg::T7, reg::ZERO, STATE_TH_NEXT_EXP_HI);
    b.asm.nop();
    b.asm.or(reg::T0, reg::T6, reg::T7);
    b.asm.beq(reg::T0, reg::ZERO, tk_do_full);
    b.asm.nop();
    // Lock-free seqlock snapshot of `STATE_TH_SYSTIME_*` + live Timer 5 count.
    b.asm.lw(reg::T2, reg::ZERO, STATE_TH_SYSTIME_LO);
    b.asm.lw(reg::T3, reg::ZERO, STATE_TH_SYSTIME_HI);
    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_SYSTIME_HW_LAST);
    b.asm.li32(reg::T1, IOP_TMR5_COUNT);
    b.asm.lw(reg::T4, reg::T1, 0); // hw_now
    b.asm.lw(reg::T8, reg::ZERO, STATE_TH_SYSTIME_LO); // re-read for seqlock
    b.asm.or(reg::T0, reg::T4, reg::T5); // hw_now | hw_last (fills $t8 load-delay)
    b.asm.bne(reg::T8, reg::T2, tk_do_full);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, tk_do_full); // IopTestVm fallback
    b.asm.nop();
    b.asm.subu(reg::T0, reg::T4, reg::T5); // delta = hw_now.wrapping_sub(hw_last)
    b.asm.addu(reg::T1, reg::T2, reg::T0); // now_lo
    b.asm.sltu(reg::T4, reg::T1, reg::T2); // carry
    b.asm.addu(reg::T3, reg::T3, reg::T4); // now_hi
    // Return early iff `(now_hi < exp_hi) || (now_hi == exp_hi && now_lo < exp_lo)`.
    b.asm.sltu(reg::T0, reg::T3, reg::T7);
    b.asm.bne(reg::T0, reg::ZERO, tk_fast_ret);
    b.asm.nop();
    b.asm.bne(reg::T3, reg::T7, tk_do_full);
    b.asm.nop();
    b.asm.sltu(reg::T0, reg::T1, reg::T6);
    b.asm.beq(reg::T0, reg::ZERO, tk_do_full);
    b.asm.nop();
    b.asm.bind(tk_fast_ret);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(tk_do_full);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 12);
    b.asm.bal(sub_tick_timers);
    b.asm.nop();
    b.asm.lw(reg::RA, reg::SP, 12);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_resched);
    b.asm.nop();

    // Shared timer/alarm expiration check callable from hardware IRQ context
    // (`lbl_irq_handler`) so spinning higher-priority threads never starve
    // `SetAlarm` or `DelayThread` timers.
    b.asm.bind(sub_tick_timers_if_due);
    b.asm.lw(reg::T6, reg::ZERO, STATE_TH_NEXT_EXP_LO);
    b.asm.lw(reg::T7, reg::ZERO, STATE_TH_NEXT_EXP_HI);
    b.asm.nop();
    b.asm.or(reg::T0, reg::T6, reg::T7);
    b.asm.beq(reg::T0, reg::ZERO, sub_tick_timers);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::ZERO, STATE_TH_SYSTIME_LO);
    b.asm.lw(reg::T3, reg::ZERO, STATE_TH_SYSTIME_HI);
    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_SYSTIME_HW_LAST);
    b.asm.li32(reg::T1, IOP_TMR5_COUNT);
    b.asm.lw(reg::T4, reg::T1, 0);
    b.asm.nop();
    b.asm.or(reg::T0, reg::T4, reg::T5);
    b.asm.beq(reg::T0, reg::ZERO, sub_tick_timers);
    b.asm.nop();
    b.asm.subu(reg::T0, reg::T4, reg::T5);
    b.asm.addu(reg::T1, reg::T2, reg::T0);
    b.asm.sltu(reg::T4, reg::T1, reg::T2);
    b.asm.addu(reg::T3, reg::T3, reg::T4);
    b.asm.sltu(reg::T0, reg::T3, reg::T7);
    b.asm.bne(reg::T0, reg::ZERO, tk_fast_ret);
    b.asm.nop();
    b.asm.bne(reg::T3, reg::T7, sub_tick_timers);
    b.asm.nop();
    b.asm.sltu(reg::T0, reg::T1, reg::T6);
    b.asm.bne(reg::T0, reg::ZERO, tk_fast_ret);
    b.asm.nop();

    b.asm.bind(sub_tick_timers);
    emit_iec_disable(&mut b.asm);
    // Reserve `0($sp)..15($sp)` as the MIPS O32 callee argument home area so
    // alarm callbacks spilling `$a0..$a3` never clobber `$s0..$s6`/`$ra`.
    b.asm.addiu(reg::SP, reg::SP, -56);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::S4, reg::SP, 32);
    b.asm.sw(reg::S5, reg::SP, 36);
    b.asm.sw(reg::S6, reg::SP, 40);
    b.asm.sw(reg::RA, reg::SP, 44);

    // 1. Sync `STATE_TH_SYSTIME_LO/HI` to live 36.864 MHz Timer 5 (fallback +128 in IopTestVm).
    b.asm.addiu(reg::T0, reg::ZERO, 128);
    b.asm.bal(sub_sync_systime); // returns $t2 = lo, $t3 = hi
    b.asm.nop();
    b.asm.mov(reg::S2, reg::T2);
    b.asm.mov(reg::S3, reg::T3);
    b.asm.mov(reg::S4, reg::ZERO); // has_any_timer = 0
    b.asm.addiu(reg::S5, reg::ZERO, -1); // min_lo = 0xFFFF_FFFF
    b.asm.addiu(reg::S6, reg::ZERO, -1); // min_hi = 0xFFFF_FFFF

    // 2. Fire expired alarms (`STATE_TH_ALARM_TABLE`, 16 x 32 B).
    b.asm.addiu(reg::S0, reg::ZERO, STATE_TH_ALARM_TABLE);
    b.asm.addiu(reg::S1, reg::ZERO, STATE_TH_ALARM_TABLE + 512);
    let tk_alm_loop = b.asm.here();
    let tk_alm_next = b.asm.new_label();
    let tk_alm_done = b.asm.new_label();
    let tk_alm_track = b.asm.new_label();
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
    b.asm.bne(reg::T2, reg::S3, tk_alm_track);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::S2, reg::T1); // now_lo < target_lo?
    b.asm.bne(reg::T3, reg::ZERO, tk_alm_track);
    b.asm.nop();

    b.asm.bind(tk_alm_fire);
    b.asm.lw(reg::T4, reg::S0, ALARM_CB);
    b.asm.lw(reg::A0, reg::S0, ALARM_ARG);
    b.asm.sw(reg::ZERO, reg::S0, ALARM_ACTIVE); // disarm before invoking
    b.asm.beq(reg::T4, reg::ZERO, tk_alm_next);
    b.asm.nop();
    emit_intr_depth_inc(&mut b.asm);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    emit_intr_depth_dec(&mut b.asm);
    // Force one full rescan on the next tick in case the callback registered a
    // new alarm into an earlier slot that this loop already passed.
    b.asm.addiu(reg::S4, reg::ZERO, 1);
    b.asm.mov(reg::S5, reg::ZERO);
    b.asm.mov(reg::S6, reg::ZERO);
    // Re-arm if callback returned non-zero delta ticks in `$v0`.
    b.asm.beq(reg::V0, reg::ZERO, tk_alm_next);
    b.asm.nop();
    b.asm.addu(reg::T1, reg::S2, reg::V0);
    b.asm.sltu(reg::T2, reg::T1, reg::S2);
    b.asm.addu(reg::T2, reg::S3, reg::T2);
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sw(reg::T5, reg::S0, ALARM_ACTIVE);
    b.asm.sw(reg::T1, reg::S0, ALARM_TARGET_LO);
    b.asm.sw(reg::T2, reg::S0, ALARM_TARGET_HI);

    // Track active alarm target `($t2:$t1)` into `($s4, $s6:$s5)`.
    b.asm.bind(tk_alm_track);
    b.asm.addiu(reg::S4, reg::ZERO, 1);
    let tk_alm_upd_min = b.asm.new_label();
    b.asm.sltu(reg::T3, reg::T2, reg::S6); // target_hi < min_hi?
    b.asm.bne(reg::T3, reg::ZERO, tk_alm_upd_min);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::S6, tk_alm_next);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::T1, reg::S5); // target_lo < min_lo?
    b.asm.beq(reg::T3, reg::ZERO, tk_alm_next);
    b.asm.nop();
    b.asm.bind(tk_alm_upd_min);
    b.asm.mov(reg::S5, reg::T1);
    b.asm.mov(reg::S6, reg::T2);

    b.asm.bind(tk_alm_next);
    b.asm.addiu(reg::S0, reg::S0, 32);
    b.asm.beq(reg::ZERO, reg::ZERO, tk_alm_loop);
    b.asm.nop();
    b.asm.bind(tk_alm_done);

    // 3. Wake expired `DelayThread` threads (`tid` 1..=59) and track remaining.
    b.asm.addiu(reg::S0, reg::ZERO, 1);
    let tk_dly_loop = b.asm.here();
    let tk_dly_next = b.asm.new_label();
    let tk_dly_done = b.asm.new_label();
    let tk_dly_track = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::S0, MAX_THREADS);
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
    b.asm.bne(reg::T6, reg::S3, tk_dly_track);
    b.asm.nop();
    b.asm.sltu(reg::T7, reg::S2, reg::T5); // now_lo < delay_lo?
    b.asm.bne(reg::T7, reg::ZERO, tk_dly_track);
    b.asm.nop();
    b.asm.bind(tk_dly_wake);
    b.asm.addiu(reg::T4, reg::ZERO, THS_READY);
    b.asm.sw(reg::T4, reg::T1, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T1, TCB_WAIT_TYPE);
    b.asm.bal(sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T1, TCB_READY_SEQ);
    b.asm.beq(reg::ZERO, reg::ZERO, tk_dly_next);
    b.asm.nop();

    // Track still-waiting `DelayThread` target `($t6:$t5)` into `($s4, $s6:$s5)`.
    b.asm.bind(tk_dly_track);
    b.asm.addiu(reg::S4, reg::ZERO, 1);
    let tk_dly_upd_min = b.asm.new_label();
    b.asm.sltu(reg::T7, reg::T6, reg::S6); // delay_hi < min_hi?
    b.asm.bne(reg::T7, reg::ZERO, tk_dly_upd_min);
    b.asm.nop();
    b.asm.bne(reg::T6, reg::S6, tk_dly_next);
    b.asm.nop();
    b.asm.sltu(reg::T7, reg::T5, reg::S5); // delay_lo < min_lo?
    b.asm.beq(reg::T7, reg::ZERO, tk_dly_next);
    b.asm.nop();
    b.asm.bind(tk_dly_upd_min);
    b.asm.mov(reg::S5, reg::T5);
    b.asm.mov(reg::S6, reg::T6);

    b.asm.bind(tk_dly_next);
    b.asm.addiu(reg::S0, reg::S0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, tk_dly_loop);
    b.asm.nop();

    // 4. Publish cached next-expiration state and restore prologue before `lbl_resched`.
    b.asm.bind(tk_dly_done);
    let tk_no_timers = b.asm.new_label();
    let tk_pub_done = b.asm.new_label();
    b.asm.sw(reg::S4, reg::ZERO, STATE_TH_HAS_TIMERS);
    b.asm.beq(reg::S4, reg::ZERO, tk_no_timers);
    b.asm.nop();
    b.asm.sw(reg::S5, reg::ZERO, STATE_TH_NEXT_EXP_LO);
    b.asm.sw(reg::S6, reg::ZERO, STATE_TH_NEXT_EXP_HI);
    b.asm.beq(reg::ZERO, reg::ZERO, tk_pub_done);
    b.asm.nop();
    b.asm.bind(tk_no_timers);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_TH_NEXT_EXP_LO);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_TH_NEXT_EXP_HI);
    b.asm.bind(tk_pub_done);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::S4, reg::SP, 32);
    b.asm.lw(reg::S5, reg::SP, 36);
    b.asm.lw(reg::S6, reg::SP, 40);
    b.asm.lw(reg::RA, reg::SP, 44);
    b.asm.addiu(reg::SP, reg::SP, 56);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // Strict-priority scheduler and R3000A context switcher, shared by
    // cooperative thread calls (`lbl_resched`, `$v1 = 0`) and preemptive
    // hardware IRQ dispatch (`lbl_resched_from_irq`, `$v1 = 1`).
    // Precondition for `lbl_resched`: `$s0..$s7`, `$gp`, `$sp`, `$fp`, `$ra`,
    // and `$v0` hold the exact live registers (and return value) of the calling
    // thread. Uses ONLY `$t0..$t9`, `$v1`, `$k0`, `$k1` before the switch point.
    // `TCB_IS_FRESH` encoding:
    // - `0`: cooperatively suspended (context in `TCB_CTX_*`)
    // - `1`: newly started thread (enter `TCB_ENTRY($a0, $a1)`)
    // - `2`: preempted by hardware IRQ (160-byte full frame at `TCB_CTX_SP`)
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_resched);
    emit_iec_disable(&mut b.asm);
    b.asm.mov(reg::V1, reg::ZERO); // from_irq = 0
    let sch_common = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, sch_common);
    b.asm.nop();

    b.asm.bind(lbl_resched_from_irq);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::V1, reg::ZERO, 1); // from_irq = 1

    b.asm.bind(sch_common);
    b.asm.mov(reg::T2, reg::ZERO); // best_tid
    b.asm.addiu(reg::T3, reg::ZERO, 0x7FFF); // best_prio
    b.asm.addiu(reg::T4, reg::ZERO, -1); // best_seq
    b.asm.lw(reg::T9, reg::ZERO, STATE_TH_MAX_TID);
    b.asm.addiu(reg::T1, reg::ZERO, STATE_TH_TCB_TABLE + 128); // &TCB[1] (fills load-delay slot)
    b.asm.sll(reg::T9, reg::T9, 7);
    b.asm.addiu(reg::T9, reg::T9, STATE_TH_TCB_TABLE + 128); // &TCB[max_tid + 1]
    let sch_scan = b.asm.here();
    let sch_check = b.asm.new_label();
    let sch_done = b.asm.new_label();
    b.asm.lw(reg::T5, reg::T1, TCB_STATUS);
    b.asm.addiu(reg::T1, reg::T1, 128); // advance ptr in load-delay slot
    b.asm.andi(reg::T8, reg::T5, (THS_RUN | THS_READY) as u16);
    b.asm.bne(reg::T8, reg::ZERO, sch_check);
    b.asm.sltu(reg::T0, reg::T1, reg::T9); // fills branch delay slot
    let sch_continue = b.asm.here();
    b.asm.bne(reg::T0, reg::ZERO, sch_scan);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, sch_done);
    b.asm.nop();

    b.asm.bind(sch_check);
    b.asm.lw(reg::T6, reg::T1, TCB_CUR_PRIO - 128);
    b.asm.lw(reg::T7, reg::T1, TCB_READY_SEQ - 128);
    b.asm.nop();
    let sch_take = b.asm.new_label();
    let sch_tie = b.asm.new_label();
    b.asm.sltu(reg::T8, reg::T6, reg::T3); // cur_prio < best_prio?
    b.asm.bne(reg::T8, reg::ZERO, sch_take);
    b.asm.nop();
    b.asm.beq(reg::T6, reg::T3, sch_tie);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, sch_continue);
    b.asm.nop();
    b.asm.bind(sch_tie);
    b.asm.sltu(reg::T8, reg::T7, reg::T4); // ready_seq < best_seq?
    b.asm.beq(reg::T8, reg::ZERO, sch_continue);
    b.asm.nop();
    b.asm.bind(sch_take);
    b.asm.addiu(reg::T2, reg::T1, -(STATE_TH_TCB_TABLE + 128));
    b.asm.srl(reg::T2, reg::T2, 7);
    b.asm.mov(reg::T3, reg::T6);
    b.asm.mov(reg::T4, reg::T7);
    b.asm.beq(reg::ZERO, reg::ZERO, sch_continue);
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
    b.asm.bne(reg::V1, reg::ZERO, lbl_irq_return);
    b.asm.nop();
    emit_jr_maybe_rfe(&mut b.asm, reg::RA);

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
    let sch_save_irq = b.asm.new_label();
    b.asm.beq(reg::T7, reg::ZERO, sch_skip_save); // skip if deleted by ExitDeleteThread
    b.asm.nop();
    b.asm.bne(reg::V1, reg::ZERO, sch_save_irq);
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
    b.asm.beq(reg::ZERO, reg::ZERO, sch_skip_save);
    b.asm.nop();

    // Outgoing thread was preempted by a hardware IRQ: its full 160-byte frame
    // already resides at `$sp`; record `$sp` and mark `TCB_IS_FRESH = 2`.
    b.asm.bind(sch_save_irq);
    b.asm.sw(reg::SP, reg::T6, TCB_CTX_SP);
    b.asm.addiu(reg::T8, reg::ZERO, 2);
    b.asm.sw(reg::T8, reg::T6, TCB_IS_FRESH);

    b.asm.bind(sch_skip_save);
    b.asm.sw(reg::T2, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.sll(reg::T7, reg::T2, 7);
    b.asm.addiu(reg::T7, reg::T7, STATE_TH_TCB_TABLE);
    b.asm.addiu(reg::T8, reg::ZERO, THS_RUN);
    b.asm.sw(reg::T8, reg::T7, TCB_STATUS);
    b.asm.lw(reg::T8, reg::T7, TCB_IS_FRESH);
    b.asm.nop();
    let sch_fresh = b.asm.new_label();
    let sch_resume_irq = b.asm.new_label();
    b.asm.addiu(reg::T9, reg::ZERO, 2);
    b.asm.beq(reg::T8, reg::T9, sch_resume_irq);
    b.asm.nop();
    b.asm.bne(reg::T8, reg::ZERO, sch_fresh);
    b.asm.nop();

    // Resume cooperatively switched-out thread (`TCB_IS_FRESH == 0`).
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
    emit_jr_maybe_rfe(&mut b.asm, reg::T9);

    // Start newly started thread (`TCB_IS_FRESH == 1`): enter `entry($a0, $a1)`.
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
    emit_jr_maybe_rfe(&mut b.asm, reg::T9);

    // Resume IRQ-preempted thread (`TCB_IS_FRESH == 2`): restore its `$sp`
    // pointing to the 160-byte IRQ frame, arm `COP0.SR = 0x0404` when `IM2` is
    // active, and exit through `lbl_irq_return` (`jr $k0; rfe`).
    b.asm.bind(sch_resume_irq);
    b.asm.sw(reg::ZERO, reg::T7, TCB_IS_FRESH);
    b.asm.lw(reg::SP, reg::T7, TCB_CTX_SP);
    b.asm.mfc0(reg::K0, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::K1, reg::K0, 0x0400);
    let sch_irq_no_sr = b.asm.new_label();
    b.asm.beq(reg::K1, reg::ZERO, sch_irq_no_sr);
    b.asm.nop();
    b.asm.ori(reg::K0, reg::ZERO, 0x0404);
    b.asm.mtc0(reg::K0, cop0::STATUS);
    b.asm.nop();
    b.asm.bind(sch_irq_no_sr);
    b.asm.beq(reg::ZERO, reg::ZERO, lbl_irq_return);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // Preemptive R3000A hardware Interrupt (ExcCode 0) handler registered at
    // `STATE_EXCEP_TABLE[0]`. Saves all 28 live GPRs + LO/HI/EPC + prior
    // `STATE_INTR_DEPTH` in a 160-byte frame on the interrupted thread's `$sp`,
    // services `STATE_VBLANK_POLL_FN` plus any remaining unmasked `I_STAT` bits
    // (`0..25`), and preemptively reschedules when `old_depth == 0`.
    // ------------------------------------------------------------------------
    // Exact 28 saved user/kernel GPRs (excluding `$zero`, `$k0`, `$k1`, `$sp`):
    // `SP+0..15` O32 arg home, `SP+16..127` 28 GPRs, `SP+132` LO, `SP+136` HI,
    // `SP+140` EPC, `SP+144` saved `STATE_INTR_DEPTH`.
    const IRQ_SAVED_GPRS: [(u8, i16); 28] = [
        (reg::AT, 16),
        (reg::V0, 20),
        (reg::V1, 24),
        (reg::A0, 28),
        (reg::A1, 32),
        (reg::A2, 36),
        (reg::A3, 40),
        (reg::T0, 44),
        (reg::T1, 48),
        (reg::T2, 52),
        (reg::T3, 56),
        (reg::T4, 60),
        (reg::T5, 64),
        (reg::T6, 68),
        (reg::T7, 72),
        (reg::S0, 76),
        (reg::S1, 80),
        (reg::S2, 84),
        (reg::S3, 88),
        (reg::S4, 92),
        (reg::S5, 96),
        (reg::S6, 100),
        (reg::S7, 104),
        (reg::T8, 108),
        (reg::T9, 112),
        (reg::GP, 116),
        (reg::FP, 120),
        (reg::RA, 124),
    ];

    b.asm.bind(lbl_irq_handler);
    b.asm.addiu(reg::SP, reg::SP, -160);
    for &(r, off) in &IRQ_SAVED_GPRS {
        b.asm.sw(r, reg::SP, off);
    }
    b.asm.mflo(reg::T0);
    b.asm.mfhi(reg::T1);
    b.asm.mfc0(reg::T2, cop0::EPC);
    b.asm.sw(reg::T0, reg::SP, 132);
    b.asm.sw(reg::T1, reg::SP, 136);
    b.asm.sw(reg::T2, reg::SP, 140);

    // Save and increment `STATE_INTR_DEPTH`.
    b.asm.lw(reg::S0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.sw(reg::S0, reg::SP, 144);
    b.asm.addiu(reg::T0, reg::S0, 1);
    b.asm.sw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);

    // 1. Run `STATE_VBLANK_POLL_FN` (handles VBlank 0/11, per-channel DMA ch
    //    0..6 & ch 7..9/11..12, SPU2 9, SIO2 17, CDVD 2, and Timers 0..5).
    let irq_after_vblank = b.asm.new_label();
    b.asm.lw(reg::T0, reg::ZERO, STATE_VBLANK_POLL_FN);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, irq_after_vblank);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T0);
    b.asm.nop();
    b.asm.bind(irq_after_vblank);

    // 2. Drain any remaining unmasked `I_STAT & I_MASK` bits (`0..25`) so an
    //    unhandled unmasked IRQ line can never re-enter in an infinite loop.
    let irq_drained = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.lw(reg::S1, reg::T0, 0);
    b.asm.li32(reg::T1, IOP_I_MASK);
    b.asm.lw(reg::T2, reg::T1, 0);
    b.asm.nop();
    b.asm.and(reg::S1, reg::S1, reg::T2);
    b.asm.beq(reg::S1, reg::ZERO, irq_drained);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::ZERO); // irq = 0..25
    let irq_drain_loop = b.asm.here();
    let irq_drain_next = b.asm.new_label();
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sllv(reg::T0, reg::T0, reg::S2);
    b.asm.and(reg::T1, reg::S1, reg::T0);
    b.asm.beq(reg::T1, reg::ZERO, irq_drain_next);
    b.asm.nop();
    // Acknowledge `I_STAT` bit `$s2` (write-0-to-clear).
    b.asm.li32(reg::T2, IOP_I_STAT);
    b.asm.nor(reg::T3, reg::T0, reg::ZERO);
    b.asm.sw(reg::T3, reg::T2, 0);
    // Invoke registered `STATE_INTR_TABLE[$s2]` handler if non-null.
    b.asm.sll(reg::T2, reg::S2, 3);
    b.asm.lw(reg::T4, reg::T2, STATE_INTR_TABLE);
    b.asm.lw(reg::A0, reg::T2, STATE_INTR_TABLE + 4);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, irq_drain_next);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::S0, 1);
    b.asm.sw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    b.asm.bind(irq_drain_next);
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.sltiu(reg::T0, reg::S2, 26);
    b.asm.bne(reg::T0, reg::ZERO, irq_drain_loop);
    b.asm.nop();

    // 3. Mask `IEc` before ticking due timers and restoring `STATE_INTR_DEPTH`
    //    so a callback that manually re-enabled interrupts can never trigger a
    //    nested IRQ across `STATE_INTR_DEPTH -> 0` or `lbl_resched_from_irq`'s
    //    `$sp`/`CUR_TID` swap.
    b.asm.bind(irq_drained);
    emit_iec_disable(&mut b.asm);
    let irq_skip_timers = b.asm.new_label();
    b.asm.lw(reg::T0, reg::ZERO, STATE_TH_HAS_TIMERS);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, irq_skip_timers);
    b.asm.nop();
    b.asm.bal(sub_tick_timers_if_due);
    b.asm.nop();
    b.asm.bind(irq_skip_timers);
    b.asm.lw(reg::S0, reg::SP, 144);
    b.asm.nop();
    b.asm.sw(reg::S0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.beq(reg::S0, reg::ZERO, lbl_resched_from_irq);
    b.asm.nop();

    // Restore full 160-byte IRQ frame and atomically return via `jr $k0; rfe`.
    b.asm.bind(lbl_irq_return);
    b.asm.lw(reg::T0, reg::SP, 132); // LO
    b.asm.lw(reg::T1, reg::SP, 136); // HI
    b.asm.nop();
    b.asm.mtlo(reg::T0);
    b.asm.mthi(reg::T1);
    for &(r, off) in &IRQ_SAVED_GPRS {
        b.asm.lw(r, reg::SP, off);
    }
    b.asm.lw(reg::K0, reg::SP, 140); // EPC
    b.asm.addiu(reg::SP, reg::SP, 160); // fills load-delay slot of $k0 & $ra
    b.asm.jr(reg::K0);
    b.asm.rfe();

    // Shared return tails that re-enable `COP0.STATUS.IEc` when `IM2` is set.
    b.asm.bind(lbl_ret_if_t8_reenable_iec);
    b.asm.bne(reg::T8, reg::ZERO, lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_ret_reenable_iec);
    let ret_no_iec = b.asm.new_label();
    b.asm.lw(reg::T8, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.nop();
    b.asm.bne(reg::T8, reg::ZERO, ret_no_iec);
    b.asm.nop();
    b.asm.mfc0(reg::T9, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T8, reg::T9, 0x0400);
    b.asm.beq(reg::T8, reg::ZERO, ret_no_iec);
    b.asm.nop();
    b.asm.ori(reg::T9, reg::T9, 1);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.nop();
    b.asm.bind(ret_no_iec);
    b.asm.jr(reg::RA);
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
    // Internal helper: `sub_sync_systime($t0 = fallback_delta) -> ($t2 = lo, $t3 = hi)`
    // Syncs 64-bit `STATE_TH_SYSTIME_LO/HI` against free-running 32-bit IOP
    // hardware Timer 5 (`IOP_TMR5_COUNT`, exact 36.864 MHz). Caller must hold
    // `COP0.STATUS.IEc == 0`. Uses `$t0` fallback only when `hw_now == 0` and
    // `hw_last == 0` (standalone `IopTestVm` without hardware timers).
    // Clobbers `$t0..$t5`; preserves `$t6..$t9`, `$a0..$a3`, `$v0..$v1`, `$s0..$s7`.
    // ------------------------------------------------------------------------
    b.asm.bind(sub_sync_systime);
    let sst_add = b.asm.new_label();
    let sst_done = b.asm.new_label();
    b.asm.li32(reg::T1, IOP_TMR5_COUNT);
    b.asm.lw(reg::T4, reg::T1, 0); // hw_now
    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_SYSTIME_HW_LAST); // hw_last
    b.asm.lw(reg::T2, reg::ZERO, STATE_TH_SYSTIME_LO); // cur_lo (fills $t5 load-delay)
    b.asm.lw(reg::T3, reg::ZERO, STATE_TH_SYSTIME_HI); // cur_hi
    b.asm.or(reg::T1, reg::T4, reg::T5); // hw_now | hw_last (fills $t3 load-delay)
    b.asm.beq(reg::T1, reg::ZERO, sst_add);
    b.asm.nop();
    b.asm.subu(reg::T0, reg::T4, reg::T5); // delta = hw_now.wrapping_sub(hw_last)
    b.asm.sw(reg::T4, reg::ZERO, STATE_TH_SYSTIME_HW_LAST);
    b.asm.bind(sst_add);
    b.asm.beq(reg::T0, reg::ZERO, sst_done);
    b.asm.nop();
    b.asm.addu(reg::T1, reg::T2, reg::T0); // new_lo
    b.asm.sltu(reg::T4, reg::T1, reg::T2); // carry
    b.asm.mov(reg::T2, reg::T1);
    b.asm.addu(reg::T3, reg::T3, reg::T4); // new_hi
    b.asm.sw(reg::T2, reg::ZERO, STATE_TH_SYSTIME_LO);
    b.asm.sw(reg::T3, reg::ZERO, STATE_TH_SYSTIME_HI);
    b.asm.bind(sst_done);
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

/// Emits `"thevent"` (`v0101`) exports (`04h..0Eh`) into `THREADMAN`.
fn emit_thevent(b: &mut IrxBuilder, shared: &ThreadmanShared, evf: &EventLabels) {
    // 04h CreateEventFlag($a0 = iop_event_t*) -> efid (1..=31) | err
    // Layout (`eventflag/poll.irx`): { attr(+0), option(+4), bits(+8) }.
    b.asm.bind(evf.create);
    let cef_err_attr = b.asm.new_label();
    let cef_err_mem = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, cef_err_attr);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A0, 0); // attr (EA_SINGLE=0, EA_MULTI=2)
    b.asm.lw(reg::T1, reg::A0, 4); // option
    b.asm.lw(reg::T2, reg::A0, 8); // init bits
    b.asm.addiu(reg::T3, reg::ZERO, -3); // !2 (fills load-delay slot)
    b.asm.and(reg::T4, reg::T0, reg::T3);
    b.asm.bne(reg::T4, reg::ZERO, cef_err_attr);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    let cef_scan = b.asm.here();
    let cef_found = b.asm.new_label();
    b.asm.sltiu(reg::T5, reg::T4, 32);
    b.asm.beq(reg::T5, reg::ZERO, cef_err_mem);
    b.asm.nop();
    b.asm.sll(reg::T6, reg::T4, 5);
    b.asm.addiu(reg::T6, reg::T6, STATE_TH_EF_TABLE);
    b.asm.lw(reg::T7, reg::T6, EF_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T7, reg::ZERO, cef_found);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, cef_scan);
    b.asm.nop();
    b.asm.bind(cef_found);
    b.asm.addiu(reg::T7, reg::ZERO, 1);
    b.asm.sw(reg::T7, reg::T6, EF_IN_USE);
    b.asm.sw(reg::T0, reg::T6, EF_ATTR);
    b.asm.sw(reg::T1, reg::T6, EF_OPTION);
    b.asm.sw(reg::T2, reg::T6, EF_INIT_BITS);
    b.asm.sw(reg::T2, reg::T6, EF_CUR_BITS);
    b.asm.sw(reg::ZERO, reg::T6, EF_WAIT_CNT);
    b.asm.mov(reg::V0, reg::T4);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(cef_err_attr);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_ATTR);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(cef_err_mem);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NO_MEMORY);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h DeleteEventFlag($a0 = efid) -> 0 | KE_UNKNOWN_EVFID (`eventflag/delete.expected`).
    b.asm.bind(evf.delete);
    let def_fail = b.asm.new_label();
    b.asm.blez(reg::A0, def_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, def_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_EF_TABLE);
    b.asm.lw(reg::T2, reg::T1, EF_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, def_fail);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, EF_IN_USE);
    b.asm.sw(reg::ZERO, reg::T1, EF_WAIT_CNT);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.mov(reg::A1, reg::A0);
    b.asm.addiu(reg::A0, reg::ZERO, WAIT_EVF);
    b.asm.bal(shared.sub_wake_all_deleted);
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_resched);
    b.asm.nop();
    b.asm.bind(def_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_EVFID);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h/07h SetEventFlag / iSetEventFlag($a0 = efid, $a1 = bits) -> 0 | KE_UNKNOWN_EVFID.
    let sef_body = b.asm.new_label();
    b.asm.bind(evf.set);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::T8, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sef_body);
    b.asm.nop();
    b.asm.bind(evf.iset);
    b.asm.mov(reg::T8, reg::ZERO);

    b.asm.bind(sef_body);
    let sef_fail = b.asm.new_label();
    b.asm.blez(reg::A0, sef_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, sef_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_EF_TABLE);
    b.asm.lw(reg::T2, reg::T1, EF_IN_USE);
    b.asm.lw(reg::T3, reg::T1, EF_CUR_BITS);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, sef_fail);
    b.asm.nop();
    b.asm.or(reg::T3, reg::T3, reg::A1);
    b.asm.sw(reg::T3, reg::T1, EF_CUR_BITS);

    // Wake all matching waiters in FIFO `WAUX_SEQ` order (honoring `WEF_CLEAR`).
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.mov(reg::S0, reg::A0); // efid
    b.asm.mov(reg::S1, reg::T1); // ef_ptr
    b.asm.mov(reg::S2, reg::T8); // do_resched
    b.asm.mov(reg::S3, reg::ZERO); // woke_any

    let sef_outer = b.asm.here();
    let sef_done = b.asm.new_label();
    b.asm.lw(reg::A2, reg::S1, EF_CUR_BITS);
    b.asm.nop();
    b.asm.beq(reg::A2, reg::ZERO, sef_done);
    b.asm.nop();
    b.asm.mov(reg::T1, reg::ZERO); // best_tid (0 = none)
    b.asm.addiu(reg::T2, reg::ZERO, -1); // best_seq
    b.asm.addiu(reg::T0, reg::ZERO, 1); // tid = 1..=31
    let sef_scan = b.asm.here();
    let sef_next = b.asm.new_label();
    let sef_scan_end = b.asm.new_label();
    b.asm.sltiu(reg::T3, reg::T0, MAX_THREADS);
    b.asm.beq(reg::T3, reg::ZERO, sef_scan_end);
    b.asm.nop();
    b.asm.sll(reg::T4, reg::T0, 7);
    b.asm.addiu(reg::T4, reg::T4, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T5, reg::T4, TCB_STATUS);
    b.asm.lw(reg::T6, reg::T4, TCB_WAIT_TYPE);
    b.asm.lw(reg::T7, reg::T4, TCB_WAIT_ID);
    b.asm.addiu(reg::T3, reg::ZERO, THS_WAIT);
    b.asm.bne(reg::T5, reg::T3, sef_next);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, WAIT_EVF);
    b.asm.bne(reg::T6, reg::T3, sef_next);
    b.asm.nop();
    b.asm.bne(reg::T7, reg::S0, sef_next);
    b.asm.nop();
    // Check if waiter's (pattern, mode) matches `$a2` (cur_bits).
    b.asm.sll(reg::T4, reg::T0, 5);
    b.asm.addiu(reg::T4, reg::T4, STATE_TH_WAIT_AUX);
    b.asm.lw(reg::T5, reg::T4, WAUX_ARG0); // pattern
    b.asm.lw(reg::T6, reg::T4, WAUX_ARG1); // mode
    b.asm.lw(reg::T7, reg::T4, WAUX_SEQ); // wait_seq
    b.asm.nop();
    b.asm.and(reg::T3, reg::A2, reg::T5);
    b.asm.andi(reg::T6, reg::T6, 1); // WEF_OR = 1, WEF_AND = 0
    let sef_chk_and = b.asm.new_label();
    let sef_matched = b.asm.new_label();
    b.asm.beq(reg::T6, reg::ZERO, sef_chk_and);
    b.asm.nop();
    b.asm.bne(reg::T3, reg::ZERO, sef_matched);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, sef_next);
    b.asm.nop();
    b.asm.bind(sef_chk_and);
    b.asm.bne(reg::T3, reg::T5, sef_next);
    b.asm.nop();
    b.asm.bind(sef_matched);
    let sef_take = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, sef_take);
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::T7, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, sef_next);
    b.asm.nop();
    b.asm.bind(sef_take);
    b.asm.mov(reg::T1, reg::T0);
    b.asm.mov(reg::T2, reg::T7);
    b.asm.bind(sef_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sef_scan);
    b.asm.nop();

    b.asm.bind(sef_scan_end);
    b.asm.beq(reg::T1, reg::ZERO, sef_done);
    b.asm.nop();
    // Wake tid in `$t1`.
    b.asm.sll(reg::T4, reg::T1, 7);
    b.asm.addiu(reg::T4, reg::T4, STATE_TH_TCB_TABLE);
    b.asm.sll(reg::T5, reg::T1, 5);
    b.asm.addiu(reg::T5, reg::T5, STATE_TH_WAIT_AUX);
    b.asm.lw(reg::T6, reg::T5, WAUX_ARG1); // mode
    b.asm.lw(reg::T7, reg::T5, WAUX_ARG2); // resbits ptr
    b.asm.lw(reg::T3, reg::S1, EF_WAIT_CNT);
    b.asm.nop();
    let sef_no_res = b.asm.new_label();
    b.asm.beq(reg::T7, reg::ZERO, sef_no_res);
    b.asm.nop();
    b.asm.sw(reg::A2, reg::T7, 0);
    b.asm.bind(sef_no_res);
    let sef_no_clr = b.asm.new_label();
    b.asm.andi(reg::T6, reg::T6, 0x10); // WEF_CLEAR
    b.asm.beq(reg::T6, reg::ZERO, sef_no_clr);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S1, EF_CUR_BITS);
    b.asm.bind(sef_no_clr);
    let sef_no_dec = b.asm.new_label();
    b.asm.blez(reg::T3, sef_no_dec);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.sw(reg::T3, reg::S1, EF_WAIT_CNT);
    b.asm.bind(sef_no_dec);
    b.asm.addiu(reg::T3, reg::ZERO, THS_READY);
    b.asm.sw(reg::T3, reg::T4, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T4, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T4, TCB_WAIT_ID);
    b.asm.sw(reg::ZERO, reg::T4, TCB_CTX_V0);
    b.asm.bal(shared.sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T4, TCB_READY_SEQ);
    b.asm.addiu(reg::S3, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sef_outer);
    b.asm.nop();

    b.asm.bind(sef_done);
    b.asm.mov(reg::T8, reg::S2); // preserve do_resched for non-resched return
    b.asm.and(reg::T7, reg::S2, reg::S3); // do_resched && woke_any
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T7, reg::ZERO, shared.lbl_resched);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_if_t8_reenable_iec);
    b.asm.nop();

    b.asm.bind(sef_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_EVFID);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_if_t8_reenable_iec);
    b.asm.nop();

    // 08h/09h ClearEventFlag / iClearEventFlag($a0 = efid, $a1 = bits) -> 0 | KE_UNKNOWN_EVFID.
    b.asm.bind(evf.clear);
    b.asm.mfc0(reg::T8, cop0::STATUS);
    b.asm.nop();
    b.asm.andi(reg::T9, reg::T8, 0xFFFE);
    b.asm.mtc0(reg::T9, cop0::STATUS);
    b.asm.nop();
    let clref_fail = b.asm.new_label();
    b.asm.blez(reg::A0, clref_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, clref_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_EF_TABLE);
    b.asm.lw(reg::T2, reg::T1, EF_IN_USE);
    b.asm.lw(reg::T3, reg::T1, EF_CUR_BITS);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, clref_fail);
    b.asm.nop();
    b.asm.and(reg::T3, reg::T3, reg::A1);
    b.asm.sw(reg::T3, reg::T1, EF_CUR_BITS);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(clref_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_EVFID);
    b.asm.mtc0(reg::T8, cop0::STATUS);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ah/0Bh WaitEventFlag / PollEventFlag($a0 = efid, $a1 = pattern, $a2 = mode, $a3 = resbits).
    let wef_body = b.asm.new_label();
    b.asm.bind(evf.wait);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // blocking = 1
    b.asm.beq(reg::ZERO, reg::ZERO, wef_body);
    b.asm.nop();
    b.asm.bind(evf.poll);
    emit_iec_disable(&mut b.asm);
    b.asm.mov(reg::T8, reg::ZERO); // blocking = 0

    b.asm.bind(wef_body);
    let wef_err_unknown = b.asm.new_label();
    let wef_err_ilpat = b.asm.new_label();
    let wef_err_multi = b.asm.new_label();
    let wef_err_cond = b.asm.new_label();
    b.asm.blez(reg::A0, wef_err_unknown);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, wef_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_EF_TABLE);
    b.asm.lw(reg::T2, reg::T1, EF_IN_USE);
    b.asm.lw(reg::T3, reg::T1, EF_ATTR);
    b.asm.lw(reg::T4, reg::T1, EF_WAIT_CNT);
    b.asm.lw(reg::T5, reg::T1, EF_CUR_BITS);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, wef_err_unknown);
    b.asm.nop();
    // Zero wait pattern -> KE_EVF_ILPAT (-423).
    b.asm.beq(reg::A1, reg::ZERO, wef_err_ilpat);
    b.asm.nop();
    // Single-waiter flag (`EA_SINGLE`: `(attr & 2) == 0`) with existing waiter -> KE_EVF_MULTI (-422).
    let wef_multi_ok = b.asm.new_label();
    b.asm.andi(reg::T6, reg::T3, 2);
    b.asm.bne(reg::T6, reg::ZERO, wef_multi_ok);
    b.asm.nop();
    b.asm.bgtz(reg::T4, wef_err_multi);
    b.asm.nop();
    b.asm.bind(wef_multi_ok);

    // Check condition against `cur_bits` (`$t5`).
    b.asm.and(reg::T6, reg::T5, reg::A1);
    b.asm.andi(reg::T7, reg::A2, 1); // WEF_OR = 1, WEF_AND = 0
    let wef_chk_and = b.asm.new_label();
    let wef_matched = b.asm.new_label();
    let wef_nomatch = b.asm.new_label();
    b.asm.beq(reg::T7, reg::ZERO, wef_chk_and);
    b.asm.nop();
    b.asm.bne(reg::T6, reg::ZERO, wef_matched);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, wef_nomatch);
    b.asm.nop();
    b.asm.bind(wef_chk_and);
    b.asm.bne(reg::T6, reg::A1, wef_nomatch);
    b.asm.nop();

    b.asm.bind(wef_matched);
    let wef_no_res = b.asm.new_label();
    b.asm.beq(reg::A3, reg::ZERO, wef_no_res);
    b.asm.nop();
    b.asm.sw(reg::T5, reg::A3, 0);
    b.asm.bind(wef_no_res);
    let wef_no_clr = b.asm.new_label();
    b.asm.andi(reg::T7, reg::A2, 0x10);
    b.asm.beq(reg::T7, reg::ZERO, wef_no_clr);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, EF_CUR_BITS);
    b.asm.bind(wef_no_clr);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();

    b.asm.bind(wef_nomatch);
    b.asm.beq(reg::T8, reg::ZERO, wef_err_cond);
    b.asm.nop();
    // Block current thread on `(WAIT_EVF, efid)`.
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.sw(reg::T4, reg::T1, EF_WAIT_CNT);
    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.sll(reg::T6, reg::T5, 5);
    b.asm.addiu(reg::T6, reg::T6, STATE_TH_WAIT_AUX);
    b.asm.sll(reg::T5, reg::T5, 7);
    b.asm.addiu(reg::T5, reg::T5, STATE_TH_TCB_TABLE);
    b.asm.sw(reg::A1, reg::T6, WAUX_ARG0);
    b.asm.sw(reg::A2, reg::T6, WAUX_ARG1);
    b.asm.sw(reg::A3, reg::T6, WAUX_ARG2);
    b.asm.addiu(reg::T7, reg::ZERO, THS_WAIT);
    b.asm.sw(reg::T7, reg::T5, TCB_STATUS);
    b.asm.addiu(reg::T7, reg::ZERO, WAIT_EVF);
    b.asm.sw(reg::T7, reg::T5, TCB_WAIT_TYPE);
    b.asm.sw(reg::A0, reg::T5, TCB_WAIT_ID);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(shared.sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T6, WAUX_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_resched);
    b.asm.nop();

    b.asm.bind(wef_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_EVFID);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(wef_err_ilpat);
    b.asm.addiu(reg::V0, reg::ZERO, KE_EVF_ILPAT);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(wef_err_multi);
    b.asm.addiu(reg::V0, reg::ZERO, KE_EVF_MULTI);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(wef_err_cond);
    b.asm.addiu(reg::V0, reg::ZERO, KE_EVF_COND);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();

    // 0Dh/0Eh ReferEventFlagStatus / iReferEventFlagStatus($a0 = efid, $a1 = info).
    b.asm.bind(evf.refer);
    let ref_fail = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, ref_fail);
    b.asm.nop();
    b.asm.blez(reg::A0, ref_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, ref_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_EF_TABLE);
    b.asm.lw(reg::T2, reg::T1, EF_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, ref_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, EF_ATTR);
    b.asm.lw(reg::T4, reg::T1, EF_OPTION);
    b.asm.lw(reg::T5, reg::T1, EF_INIT_BITS);
    b.asm.lw(reg::T6, reg::T1, EF_CUR_BITS);
    b.asm.lw(reg::T7, reg::T1, EF_WAIT_CNT);
    b.asm.sw(reg::T3, reg::A1, 0x00);
    b.asm.sw(reg::T4, reg::A1, 0x04);
    b.asm.sw(reg::T5, reg::A1, 0x08);
    b.asm.sw(reg::T6, reg::A1, 0x0C);
    b.asm.sw(reg::T7, reg::A1, 0x10);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(ref_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_EVFID);
    b.asm.jr(reg::RA);
    b.asm.nop();
}

/// Emits `"thmsgbx"` (`v0101`) exports (`04h..0Ch`) into `THREADMAN`.
fn emit_thmsgbx(b: &mut IrxBuilder, shared: &ThreadmanShared, mbx: &MbxLabels) {
    // 04h CreateMbx($a0 = iop_mbx_t*) -> mbxid (1..=31) | err
    // Layout (`messagebox/send.irx`): { attr(+0), option(+4) }.
    b.asm.bind(mbx.create);
    let cm_err_attr = b.asm.new_label();
    let cm_err_mem = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, cm_err_attr);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::A0, 0); // attr (MBA_THPRI=1 | MBA_MSPRI=4)
    b.asm.lw(reg::T1, reg::A0, 4); // option
    b.asm.addiu(reg::T2, reg::ZERO, -6); // !5 (fills load-delay slot)
    b.asm.and(reg::T3, reg::T0, reg::T2);
    b.asm.bne(reg::T3, reg::ZERO, cm_err_attr);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    let cm_scan = b.asm.here();
    let cm_found = b.asm.new_label();
    b.asm.sltiu(reg::T5, reg::T4, 32);
    b.asm.beq(reg::T5, reg::ZERO, cm_err_mem);
    b.asm.nop();
    b.asm.sll(reg::T6, reg::T4, 5);
    b.asm.addiu(reg::T6, reg::T6, STATE_TH_MBX_TABLE);
    b.asm.lw(reg::T7, reg::T6, MBX_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T7, reg::ZERO, cm_found);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, cm_scan);
    b.asm.nop();
    b.asm.bind(cm_found);
    b.asm.addiu(reg::T7, reg::ZERO, 1);
    b.asm.sw(reg::T7, reg::T6, MBX_IN_USE);
    b.asm.sw(reg::T0, reg::T6, MBX_ATTR);
    b.asm.sw(reg::T1, reg::T6, MBX_OPTION);
    b.asm.sw(reg::ZERO, reg::T6, MBX_MSG_CNT);
    b.asm.sw(reg::ZERO, reg::T6, MBX_HEAD);
    b.asm.sw(reg::ZERO, reg::T6, MBX_TAIL);
    b.asm.sw(reg::ZERO, reg::T6, MBX_WAIT_CNT);
    b.asm.mov(reg::V0, reg::T4);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(cm_err_attr);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_ATTR);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(cm_err_mem);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NO_MEMORY);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h DeleteMbx($a0 = mbxid) -> 0 | KE_UNKNOWN_MBXID.
    b.asm.bind(mbx.delete);
    let dm_fail = b.asm.new_label();
    b.asm.blez(reg::A0, dm_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, dm_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_MBX_TABLE);
    b.asm.lw(reg::T2, reg::T1, MBX_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, dm_fail);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, MBX_IN_USE);
    b.asm.sw(reg::ZERO, reg::T1, MBX_MSG_CNT);
    b.asm.sw(reg::ZERO, reg::T1, MBX_HEAD);
    b.asm.sw(reg::ZERO, reg::T1, MBX_TAIL);
    b.asm.sw(reg::ZERO, reg::T1, MBX_WAIT_CNT);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.mov(reg::A1, reg::A0);
    b.asm.addiu(reg::A0, reg::ZERO, WAIT_MBX);
    b.asm.bal(shared.sub_wake_all_deleted);
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_resched);
    b.asm.nop();
    b.asm.bind(dm_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_MBXID);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h/07h SendMbx / iSendMbx($a0 = mbxid, $a1 = msg) -> 0 | KE_UNKNOWN_MBXID.
    // Circular singly-linked `iop_message_t { next (+0), u8 priority (+4) }`.
    let sm_body = b.asm.new_label();
    b.asm.bind(mbx.send);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::T8, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sm_body);
    b.asm.nop();
    b.asm.bind(mbx.isend);
    b.asm.mov(reg::T8, reg::ZERO);

    b.asm.bind(sm_body);
    let sm_fail = b.asm.new_label();
    b.asm.blez(reg::A0, sm_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, sm_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_MBX_TABLE);
    b.asm.lw(reg::T2, reg::T1, MBX_IN_USE);
    b.asm.lw(reg::T3, reg::T1, MBX_ATTR);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, sm_fail);
    b.asm.nop();

    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::RA, reg::SP, 12);
    b.asm.mov(reg::S0, reg::T1); // mbx_ptr
    b.asm.mov(reg::S1, reg::A1); // msg
    b.asm.mov(reg::S2, reg::T8); // do_resched

    // Pick waiting receiver respecting `MBA_THPRI` (attr & 1).
    b.asm.mov(reg::A1, reg::A0); // mbxid
    b.asm.addiu(reg::A0, reg::ZERO, WAIT_MBX);
    b.asm.andi(reg::A2, reg::T3, 1);
    b.asm.bal(shared.sub_pick_waiter); // ($v0 = tid, $v1 = tcb_ptr)
    b.asm.nop();
    let sm_enqueue = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, sm_enqueue);
    b.asm.nop();

    // Deliver directly to chosen waiter (`$v0` = tid, `$v1` = tcb_ptr).
    b.asm.mov(reg::T0, reg::V1); // tcb_ptr
    b.asm.sll(reg::T1, reg::V0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_WAIT_AUX);
    b.asm.lw(reg::T2, reg::T1, WAUX_ARG0); // msg_out ptr
    b.asm.lw(reg::T3, reg::S0, MBX_WAIT_CNT);
    b.asm.nop();
    let sm_no_out = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, sm_no_out);
    b.asm.nop();
    b.asm.sw(reg::S1, reg::T2, 0);
    b.asm.bind(sm_no_out);
    let sm_no_dec = b.asm.new_label();
    b.asm.blez(reg::T3, sm_no_dec);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.sw(reg::T3, reg::S0, MBX_WAIT_CNT);
    b.asm.bind(sm_no_dec);
    b.asm.addiu(reg::T4, reg::ZERO, THS_READY);
    b.asm.sw(reg::T4, reg::T0, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T0, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T0, TCB_WAIT_ID);
    b.asm.sw(reg::ZERO, reg::T0, TCB_CTX_V0);
    b.asm.bal(shared.sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T0, TCB_READY_SEQ);
    b.asm.mov(reg::T8, reg::S2);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::RA, reg::SP, 12);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T8, reg::ZERO, shared.lbl_resched);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // No waiter: link `$s1` into circular message list (`MBA_MSFIFO` vs `MBA_MSPRI`).
    b.asm.bind(sm_enqueue);
    b.asm.lw(reg::T0, reg::S0, MBX_MSG_CNT);
    b.asm.lw(reg::T1, reg::S0, MBX_HEAD);
    b.asm.lw(reg::T2, reg::S0, MBX_TAIL);
    b.asm.lw(reg::T3, reg::S0, MBX_ATTR);
    b.asm.nop();
    let sm_nonempty = b.asm.new_label();
    let sm_enq_done = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, sm_nonempty);
    b.asm.nop();
    // Empty queue: `msg->next = msg` (`messagebox/send.expected`).
    b.asm.sw(reg::S1, reg::S1, 0);
    b.asm.sw(reg::S1, reg::S0, MBX_HEAD);
    b.asm.sw(reg::S1, reg::S0, MBX_TAIL);
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    b.asm.sw(reg::T4, reg::S0, MBX_MSG_CNT);
    b.asm.beq(reg::ZERO, reg::ZERO, sm_enq_done);
    b.asm.nop();

    b.asm.bind(sm_nonempty);
    let sm_pri = b.asm.new_label();
    b.asm.andi(reg::T4, reg::T3, 4); // MBA_MSPRI = 4
    b.asm.bne(reg::T4, reg::ZERO, sm_pri);
    b.asm.nop();
    // FIFO: append after tail.
    b.asm.sw(reg::T1, reg::S1, 0); // msg->next = head
    b.asm.sw(reg::S1, reg::T2, 0); // tail->next = msg
    b.asm.sw(reg::S1, reg::S0, MBX_TAIL);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::S0, MBX_MSG_CNT);
    b.asm.beq(reg::ZERO, reg::ZERO, sm_enq_done);
    b.asm.nop();

    // Priority (`MBA_MSPRI`): ascending `u8` priority at offset `+4`.
    b.asm.bind(sm_pri);
    b.asm.lbu(reg::T4, reg::S1, 4); // msg->priority
    b.asm.lbu(reg::T5, reg::T1, 4); // head->priority
    b.asm.nop();
    let sm_pri_walk = b.asm.new_label();
    b.asm.sltu(reg::T6, reg::T4, reg::T5); // msg.prio < head.prio?
    b.asm.beq(reg::T6, reg::ZERO, sm_pri_walk);
    b.asm.nop();
    // Insert before head.
    b.asm.sw(reg::T1, reg::S1, 0);
    b.asm.sw(reg::S1, reg::T2, 0);
    b.asm.sw(reg::S1, reg::S0, MBX_HEAD);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::S0, MBX_MSG_CNT);
    b.asm.beq(reg::ZERO, reg::ZERO, sm_enq_done);
    b.asm.nop();

    b.asm.bind(sm_pri_walk);
    b.asm.mov(reg::T5, reg::T1); // prev = head
    b.asm.lw(reg::T6, reg::T1, 0); // cur = head->next
    b.asm.addiu(reg::T7, reg::T0, -1); // rem = cnt - 1 (fills load-delay slot)
    let sm_pri_loop = b.asm.here();
    let sm_pri_ins = b.asm.new_label();
    b.asm.blez(reg::T7, sm_pri_ins);
    b.asm.nop();
    b.asm.lbu(reg::T3, reg::T6, 4); // cur->priority
    b.asm.nop();
    b.asm.sltu(reg::T3, reg::T4, reg::T3); // msg.prio < cur.prio?
    b.asm.bne(reg::T3, reg::ZERO, sm_pri_ins);
    b.asm.nop();
    b.asm.mov(reg::T5, reg::T6); // prev = cur
    b.asm.lw(reg::T6, reg::T6, 0); // cur = cur->next
    b.asm.addiu(reg::T7, reg::T7, -1); // fills load-delay slot
    b.asm.beq(reg::ZERO, reg::ZERO, sm_pri_loop);
    b.asm.nop();

    b.asm.bind(sm_pri_ins);
    b.asm.sw(reg::T6, reg::S1, 0); // msg->next = cur
    b.asm.sw(reg::S1, reg::T5, 0); // prev->next = msg
    let sm_not_tail = b.asm.new_label();
    b.asm.bne(reg::T5, reg::T2, sm_not_tail);
    b.asm.nop();
    b.asm.sw(reg::S1, reg::S0, MBX_TAIL);
    b.asm.bind(sm_not_tail);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::S0, MBX_MSG_CNT);

    b.asm.bind(sm_enq_done);
    b.asm.mov(reg::T8, reg::S2);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::RA, reg::SP, 12);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_if_t8_reenable_iec);
    b.asm.nop();

    b.asm.bind(sm_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_MBXID);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_if_t8_reenable_iec);
    b.asm.nop();

    // 08h/09h ReceiveMbx / PollMbx($a0 = void **msg_out, $a1 = mbxid) -> 0 | err.
    let rm_body = b.asm.new_label();
    b.asm.bind(mbx.receive);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // blocking = 1
    b.asm.beq(reg::ZERO, reg::ZERO, rm_body);
    b.asm.nop();
    b.asm.bind(mbx.poll);
    emit_iec_disable(&mut b.asm);
    b.asm.mov(reg::T8, reg::ZERO); // blocking = 0

    b.asm.bind(rm_body);
    let rm_err_unknown = b.asm.new_label();
    let rm_err_nomsg = b.asm.new_label();
    b.asm.blez(reg::A1, rm_err_unknown);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A1, 32);
    b.asm.beq(reg::T0, reg::ZERO, rm_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A1, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_MBX_TABLE);
    b.asm.lw(reg::T2, reg::T1, MBX_IN_USE);
    b.asm.lw(reg::T3, reg::T1, MBX_MSG_CNT);
    b.asm.lw(reg::T4, reg::T1, MBX_HEAD);
    b.asm.lw(reg::T5, reg::T1, MBX_TAIL);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, rm_err_unknown);
    b.asm.nop();
    let rm_empty = b.asm.new_label();
    b.asm.beq(reg::T3, reg::ZERO, rm_empty);
    b.asm.nop();
    // Dequeue head message.
    let rm_no_out = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, rm_no_out);
    b.asm.nop();
    b.asm.sw(reg::T4, reg::A0, 0);
    b.asm.bind(rm_no_out);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.sw(reg::T3, reg::T1, MBX_MSG_CNT);
    let rm_last = b.asm.new_label();
    b.asm.beq(reg::T3, reg::ZERO, rm_last);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::T4, 0); // new_head = head->next
    b.asm.nop();
    b.asm.sw(reg::T6, reg::T1, MBX_HEAD);
    b.asm.sw(reg::T6, reg::T5, 0); // tail->next = new_head
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(rm_last);
    b.asm.sw(reg::ZERO, reg::T1, MBX_HEAD);
    b.asm.sw(reg::ZERO, reg::T1, MBX_TAIL);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();

    b.asm.bind(rm_empty);
    b.asm.beq(reg::T8, reg::ZERO, rm_err_nomsg);
    b.asm.nop();
    // Block current thread on `(WAIT_MBX, mbxid)`.
    b.asm.lw(reg::T4, reg::T1, MBX_WAIT_CNT);
    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.sw(reg::T4, reg::T1, MBX_WAIT_CNT);
    b.asm.sll(reg::T6, reg::T5, 5);
    b.asm.addiu(reg::T6, reg::T6, STATE_TH_WAIT_AUX);
    b.asm.sll(reg::T5, reg::T5, 7);
    b.asm.addiu(reg::T5, reg::T5, STATE_TH_TCB_TABLE);
    b.asm.sw(reg::A0, reg::T6, WAUX_ARG0); // msg_out ptr
    b.asm.addiu(reg::T7, reg::ZERO, THS_WAIT);
    b.asm.sw(reg::T7, reg::T5, TCB_STATUS);
    b.asm.addiu(reg::T7, reg::ZERO, WAIT_MBX);
    b.asm.sw(reg::T7, reg::T5, TCB_WAIT_TYPE);
    b.asm.sw(reg::A1, reg::T5, TCB_WAIT_ID);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(shared.sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T6, WAUX_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_resched);
    b.asm.nop();

    b.asm.bind(rm_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_MBXID);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(rm_err_nomsg);
    b.asm.addiu(reg::V0, reg::ZERO, KE_MBOX_NOMSG);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();

    // 0Bh/0Ch ReferMbxStatus / iReferMbxStatus($a0 = mbxid, $a1 = info).
    // Layout (`messagebox/send.irx::printMbx`):
    //   +00 attr, +04 option, +08 numWaitThreads, +0C numMessage, +10 topPacket
    b.asm.bind(mbx.refer);
    let rmb_fail = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, rmb_fail);
    b.asm.nop();
    b.asm.blez(reg::A0, rmb_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, rmb_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_MBX_TABLE);
    b.asm.lw(reg::T2, reg::T1, MBX_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, rmb_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, MBX_ATTR);
    b.asm.lw(reg::T4, reg::T1, MBX_OPTION);
    b.asm.lw(reg::T5, reg::T1, MBX_WAIT_CNT);
    b.asm.lw(reg::T6, reg::T1, MBX_MSG_CNT);
    b.asm.lw(reg::T7, reg::T1, MBX_HEAD);
    b.asm.sw(reg::T3, reg::A1, 0x00);
    b.asm.sw(reg::T4, reg::A1, 0x04);
    b.asm.sw(reg::T5, reg::A1, 0x08);
    b.asm.sw(reg::T6, reg::A1, 0x0C);
    b.asm.sw(reg::T7, reg::A1, 0x10);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rmb_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_MBXID);
    b.asm.jr(reg::RA);
    b.asm.nop();
}

/// Emits `"thvpool"` (`v0101`) exports (`04h..0Ch`) into `THREADMAN`.
fn emit_thvpool(b: &mut IrxBuilder, shared: &ThreadmanShared, vpl: &VplLabels) {
    // 04h CreateVpl($a0 = iop_vpl_param*) -> vplid (1..=31) | err
    // Layout (`vpool/create.irx`): { attr(+0), option(+4), size(+8) }.
    // Matches `vpool/{create,pallocate}.expected` (`40`-byte pool header
    // overhead; failed/negative backing alloc creates a `-4`/`-4` dummy pool).
    b.asm.bind(vpl.create);
    let cv_done = b.asm.new_label();
    let cv_err_attr = b.asm.new_label();
    let cv_err_mem = b.asm.new_label();
    let cv_dummy_pool = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.mov(reg::S0, reg::A0);
    b.asm.beq(reg::S0, reg::ZERO, cv_err_attr);
    b.asm.nop();

    b.asm.lw(reg::T0, reg::S0, 0); // attr (VA_THFIFO=0, VA_THPRI=1, VA_MEMBTM=0x200)
    b.asm.lw(reg::T2, reg::S0, 8); // size
    b.asm.li32(reg::T3, !0x0201u32); // fills load-delay slot
    b.asm.and(reg::T4, reg::T0, reg::T3);
    b.asm.bne(reg::T4, reg::ZERO, cv_err_attr);
    b.asm.nop();

    // Find free slot `1..=31`.
    b.asm.addiu(reg::S1, reg::ZERO, 1);
    let cv_scan = b.asm.here();
    let cv_slot_ok = b.asm.new_label();
    b.asm.sltiu(reg::T4, reg::S1, 32);
    b.asm.beq(reg::T4, reg::ZERO, cv_err_mem);
    b.asm.nop();
    b.asm.sll(reg::S2, reg::S1, 5);
    b.asm.addiu(reg::S2, reg::S2, STATE_TH_VPL_TABLE);
    b.asm.lw(reg::T5, reg::S2, VPL_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T5, reg::ZERO, cv_slot_ok);
    b.asm.nop();
    b.asm.addiu(reg::S1, reg::S1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, cv_scan);
    b.asm.nop();

    b.asm.bind(cv_slot_ok);
    // Negative / too-small sizes create the `-4`/`-4` dummy pool per `vpool/create.expected`.
    b.asm.slti(reg::T4, reg::T2, VPL_HEADER_OVERHEAD + 8);
    b.asm.bne(reg::T4, reg::ZERO, cv_dummy_pool);
    b.asm.nop();
    // Allocate backing memory from `SYSMEM 04h` (mode 1 if VA_MEMBTM else 0).
    b.asm.andi(reg::T4, reg::T0, 0x0200);
    b.asm.sltu(reg::A0, reg::ZERO, reg::T4);
    b.asm.mov(reg::A1, reg::T2);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(shared.imp_sysmem_alloc);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, cv_dummy_pool);
    b.asm.nop();

    // Initialize single free block covering `[base + 40, base + 40 + usable)`.
    b.asm.lw(reg::T0, reg::S0, 0); // attr
    b.asm.lw(reg::T1, reg::S0, 4); // option
    b.asm.lw(reg::T2, reg::S0, 8); // size
    b.asm.addiu(reg::T3, reg::ZERO, -8); // fills load-delay slot
    b.asm.and(reg::T2, reg::T2, reg::T3);
    b.asm.addiu(reg::T2, reg::T2, -VPL_HEADER_OVERHEAD); // usable_size
    b.asm.addiu(reg::T4, reg::V0, VPL_HEADER_OVERHEAD); // pool_start
    b.asm.addu(reg::T5, reg::T4, reg::T2); // pool_end
    b.asm.sw(reg::T2, reg::T4, 0); // free block header: size (bit 0 = 0)
    b.asm.sw(reg::ZERO, reg::T4, 4);
    b.asm.addiu(reg::T6, reg::ZERO, 1);
    b.asm.sw(reg::T6, reg::S2, VPL_IN_USE);
    b.asm.sw(reg::T0, reg::S2, VPL_ATTR);
    b.asm.sw(reg::T1, reg::S2, VPL_OPTION);
    b.asm.sw(reg::T2, reg::S2, VPL_USABLE_SIZE);
    b.asm.sw(reg::T2, reg::S2, VPL_FREE_SIZE);
    b.asm.sw(reg::V0, reg::S2, VPL_BASE);
    b.asm.sw(reg::ZERO, reg::S2, VPL_WAIT_CNT);
    b.asm.sw(reg::T5, reg::S2, VPL_POOL_END);
    b.asm.mov(reg::V0, reg::S1);
    b.asm.beq(reg::ZERO, reg::ZERO, cv_done);
    b.asm.nop();

    b.asm.bind(cv_dummy_pool);
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.addiu(reg::T2, reg::ZERO, -4); // fills load-delay slot
    b.asm.addiu(reg::T3, reg::ZERO, 1);
    b.asm.sw(reg::T3, reg::S2, VPL_IN_USE);
    b.asm.sw(reg::T0, reg::S2, VPL_ATTR);
    b.asm.sw(reg::T1, reg::S2, VPL_OPTION);
    b.asm.sw(reg::T2, reg::S2, VPL_USABLE_SIZE);
    b.asm.sw(reg::T2, reg::S2, VPL_FREE_SIZE);
    b.asm.sw(reg::ZERO, reg::S2, VPL_BASE);
    b.asm.sw(reg::ZERO, reg::S2, VPL_WAIT_CNT);
    b.asm.sw(reg::ZERO, reg::S2, VPL_POOL_END);
    b.asm.mov(reg::V0, reg::S1);
    b.asm.beq(reg::ZERO, reg::ZERO, cv_done);
    b.asm.nop();

    b.asm.bind(cv_err_attr);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_ATTR);
    b.asm.beq(reg::ZERO, reg::ZERO, cv_done);
    b.asm.nop();
    b.asm.bind(cv_err_mem);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NO_MEMORY);
    b.asm.bind(cv_done);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h DeleteVpl($a0 = vplid) -> 0 | KE_UNKNOWN_VPLID.
    b.asm.bind(vpl.delete);
    let dv_fail = b.asm.new_label();
    b.asm.blez(reg::A0, dv_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, dv_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_VPL_TABLE);
    b.asm.lw(reg::T2, reg::T1, VPL_IN_USE);
    b.asm.lw(reg::T3, reg::T1, VPL_BASE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, dv_fail);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, VPL_IN_USE);
    b.asm.sw(reg::ZERO, reg::T1, VPL_WAIT_CNT);
    b.asm.sw(reg::ZERO, reg::T1, VPL_BASE);

    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.mov(reg::S0, reg::A0);
    let dv_no_free = b.asm.new_label();
    b.asm.beq(reg::T3, reg::ZERO, dv_no_free);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::T3);
    b.jal_reloc(shared.imp_sysmem_free);
    b.asm.nop();
    b.asm.bind(dv_no_free);
    b.asm.addiu(reg::A0, reg::ZERO, WAIT_VPL);
    b.asm.mov(reg::A1, reg::S0);
    b.asm.bal(shared.sub_wake_all_deleted);
    b.asm.nop();
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_resched);
    b.asm.nop();

    b.asm.bind(dv_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_VPLID);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h/07h/08h AllocateVpl / pAllocateVpl / ipAllocateVpl($a0 = vplid, $a1 = size).
    let av_body = b.asm.new_label();
    b.asm.bind(vpl.alloc);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // blocking = 1
    b.asm.beq(reg::ZERO, reg::ZERO, av_body);
    b.asm.nop();
    b.asm.bind(vpl.palloc);
    emit_iec_disable(&mut b.asm);
    b.asm.mov(reg::T8, reg::ZERO); // blocking = 0

    b.asm.bind(av_body);
    let av_err_unknown = b.asm.new_label();
    b.asm.blez(reg::A0, av_err_unknown);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, av_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::A2, reg::A0, 5);
    b.asm.addiu(reg::A2, reg::A2, STATE_TH_VPL_TABLE);
    b.asm.lw(reg::T1, reg::A2, VPL_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, av_err_unknown);
    b.asm.nop();

    b.asm.mov(reg::A3, reg::A0); // save vplid
    b.asm.mov(reg::A0, reg::A2); // vpl_ptr
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(shared.sub_vpl_try_alloc); // ($a0 = vpl_ptr, $a1 = size) -> $v0
    b.asm.nop();
    b.asm.mov(reg::RA, reg::T9);
    let av_ret = b.asm.new_label();
    b.asm.bgez(reg::V0, av_ret);
    b.asm.nop();
    b.asm.beq(reg::T8, reg::ZERO, av_ret);
    b.asm.nop();
    // Only block on KE_NO_MEMORY (-400); KE_ILLEGAL_MEMSIZE (-427) returns immediately.
    b.asm.addiu(reg::T0, reg::ZERO, KE_NO_MEMORY);
    b.asm.bne(reg::V0, reg::T0, av_ret);
    b.asm.nop();

    // Block current thread on `(WAIT_VPL, vplid)` storing requested size in `WAUX_ARG0`.
    b.asm.lw(reg::T4, reg::A0, VPL_WAIT_CNT);
    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.sw(reg::T4, reg::A0, VPL_WAIT_CNT);
    b.asm.sll(reg::T6, reg::T5, 5);
    b.asm.addiu(reg::T6, reg::T6, STATE_TH_WAIT_AUX);
    b.asm.sll(reg::T5, reg::T5, 7);
    b.asm.addiu(reg::T5, reg::T5, STATE_TH_TCB_TABLE);
    b.asm.sw(reg::A1, reg::T6, WAUX_ARG0);
    b.asm.addiu(reg::T7, reg::ZERO, THS_WAIT);
    b.asm.sw(reg::T7, reg::T5, TCB_STATUS);
    b.asm.addiu(reg::T7, reg::ZERO, WAIT_VPL);
    b.asm.sw(reg::T7, reg::T5, TCB_WAIT_TYPE);
    b.asm.sw(reg::A3, reg::T5, TCB_WAIT_ID);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(shared.sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T6, WAUX_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_resched);
    b.asm.nop();

    b.asm.bind(av_ret);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(av_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_VPLID);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();

    // 09h FreeVpl($a0 = vplid, $a1 = ptr) -> 0 | KE_UNKNOWN_VPLID | KE_ILLEGAL_MEMBLOCK.
    b.asm.bind(vpl.free);
    let fv_err_unknown = b.asm.new_label();
    let fv_err_blk = b.asm.new_label();
    b.asm.blez(reg::A0, fv_err_unknown);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, fv_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_VPL_TABLE);
    b.asm.lw(reg::T2, reg::T1, VPL_IN_USE);
    b.asm.lw(reg::T3, reg::T1, VPL_BASE);
    b.asm.lw(reg::T4, reg::T1, VPL_POOL_END);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, fv_err_unknown);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, fv_err_blk);
    b.asm.nop();

    // Walk block chain `[base + 40, pool_end)` to locate `ptr - 8` and coalesce.
    b.asm.addiu(reg::T5, reg::A1, -8); // target_hdr
    b.asm.addiu(reg::T6, reg::T3, VPL_HEADER_OVERHEAD); // cur
    b.asm.mov(reg::T7, reg::ZERO); // prev = 0
    let fv_walk = b.asm.here();
    let fv_found = b.asm.new_label();
    b.asm.sltu(reg::T0, reg::T6, reg::T4);
    b.asm.beq(reg::T0, reg::ZERO, fv_err_blk);
    b.asm.nop();
    b.asm.lw(reg::T8, reg::T6, 0); // hdr = size | alloc
    b.asm.addiu(reg::T9, reg::ZERO, -8); // fills load-delay slot
    b.asm.and(reg::T9, reg::T8, reg::T9); // sz
    b.asm.beq(reg::T9, reg::ZERO, fv_err_blk);
    b.asm.nop();
    b.asm.beq(reg::T6, reg::T5, fv_found);
    b.asm.nop();
    b.asm.mov(reg::T7, reg::T6);
    b.asm.addu(reg::T6, reg::T6, reg::T9);
    b.asm.beq(reg::ZERO, reg::ZERO, fv_walk);
    b.asm.nop();

    b.asm.bind(fv_found);
    b.asm.andi(reg::T0, reg::T8, 1);
    b.asm.beq(reg::T0, reg::ZERO, fv_err_blk); // double-free
    b.asm.nop();
    // Mark free and credit `VPL_FREE_SIZE`.
    b.asm.sw(reg::T9, reg::T6, 0);
    b.asm.lw(reg::T0, reg::T1, VPL_FREE_SIZE);
    b.asm.addu(reg::T2, reg::T6, reg::T9); // nxt = cur + sz (fills load-delay slot)
    b.asm.addu(reg::T0, reg::T0, reg::T9);
    b.asm.sw(reg::T0, reg::T1, VPL_FREE_SIZE);
    // Forward coalesce with `nxt` if free.
    let fv_no_fwd = b.asm.new_label();
    b.asm.sltu(reg::T0, reg::T2, reg::T4);
    b.asm.beq(reg::T0, reg::ZERO, fv_no_fwd);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T2, 0);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T3, 1);
    b.asm.bne(reg::T0, reg::ZERO, fv_no_fwd);
    b.asm.nop();
    b.asm.addu(reg::T9, reg::T9, reg::T3);
    b.asm.sw(reg::T9, reg::T6, 0);
    b.asm.bind(fv_no_fwd);
    // Backward coalesce with `prev` (`$t7`) if free.
    let fv_no_bwd = b.asm.new_label();
    b.asm.beq(reg::T7, reg::ZERO, fv_no_bwd);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T7, 0);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T3, 1);
    b.asm.bne(reg::T0, reg::ZERO, fv_no_bwd);
    b.asm.nop();
    b.asm.addu(reg::T3, reg::T3, reg::T9);
    b.asm.sw(reg::T3, reg::T7, 0);
    b.asm.bind(fv_no_bwd);

    // Fast path: if no waiters, return immediately.
    b.asm.lw(reg::T0, reg::T1, VPL_WAIT_CNT);
    b.asm.nop();
    let fv_wake = b.asm.new_label();
    b.asm.bgtz(reg::T0, fv_wake);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Wake any head waiters whose allocation now succeeds.
    b.asm.bind(fv_wake);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.mov(reg::S0, reg::A0); // vplid
    b.asm.mov(reg::S1, reg::T1); // vpl_ptr
    b.asm.mov(reg::S2, reg::ZERO); // woke_any

    let fv_wloop = b.asm.here();
    let fv_wdone = b.asm.new_label();
    b.asm.lw(reg::T0, reg::S1, VPL_ATTR);
    b.asm.addiu(reg::A0, reg::ZERO, WAIT_VPL); // fills load-delay slot
    b.asm.mov(reg::A1, reg::S0);
    b.asm.andi(reg::A2, reg::T0, 1);
    b.asm.bal(shared.sub_pick_waiter); // ($v0 = tid, $v1 = tcb_ptr)
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, fv_wdone);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::V1); // tcb_ptr
    b.asm.sll(reg::T1, reg::V0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_WAIT_AUX);
    b.asm.lw(reg::A1, reg::T1, WAUX_ARG0); // req_size
    b.asm.mov(reg::A0, reg::S1); // fills load-delay slot
    b.asm.bal(shared.sub_vpl_try_alloc);
    b.asm.nop();
    b.asm.bltz(reg::V0, fv_wdone);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S3, TCB_CTX_V0);
    b.asm.addiu(reg::T2, reg::ZERO, THS_READY);
    b.asm.sw(reg::T2, reg::S3, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::S3, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::S3, TCB_WAIT_ID);
    b.asm.lw(reg::T3, reg::S1, VPL_WAIT_CNT);
    b.asm.nop();
    let fv_no_dec = b.asm.new_label();
    b.asm.blez(reg::T3, fv_no_dec);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.sw(reg::T3, reg::S1, VPL_WAIT_CNT);
    b.asm.bind(fv_no_dec);
    b.asm.bal(shared.sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::S3, TCB_READY_SEQ);
    b.asm.addiu(reg::S2, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, fv_wloop);
    b.asm.nop();

    b.asm.bind(fv_wdone);
    b.asm.mov(reg::T7, reg::S2);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T7, reg::ZERO, shared.lbl_resched);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(fv_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_VPLID);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(fv_err_blk);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_MEMBLOCK);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Bh/0Ch ReferVplStatus / iReferVplStatus($a0 = vplid, $a1 = info).
    // Layout (`vpool/create.irx::printVpl`):
    //   +00 attr, +04 option, +08 size, +0C freeSize, +10 numWaitThreads
    b.asm.bind(vpl.refer);
    let rv_fail = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, rv_fail);
    b.asm.nop();
    b.asm.blez(reg::A0, rv_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, rv_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_VPL_TABLE);
    b.asm.lw(reg::T2, reg::T1, VPL_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, rv_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, VPL_ATTR);
    b.asm.lw(reg::T4, reg::T1, VPL_OPTION);
    b.asm.lw(reg::T5, reg::T1, VPL_USABLE_SIZE);
    b.asm.lw(reg::T6, reg::T1, VPL_FREE_SIZE);
    b.asm.lw(reg::T7, reg::T1, VPL_WAIT_CNT);
    b.asm.sw(reg::T3, reg::A1, 0x00);
    b.asm.sw(reg::T4, reg::A1, 0x04);
    b.asm.sw(reg::T5, reg::A1, 0x08);
    b.asm.sw(reg::T6, reg::A1, 0x0C);
    b.asm.sw(reg::T7, reg::A1, 0x10);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rv_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_VPLID);
    b.asm.jr(reg::RA);
    b.asm.nop();
}

/// Emits `"thfpool"` (`v0101`) exports (`04h..0Ch`) into `THREADMAN`.
fn emit_thfpool(b: &mut IrxBuilder, shared: &ThreadmanShared, fpl: &FplLabels) {
    // 04h CreateFpl($a0 = iop_fpl_param*) -> fplid (1..=31) | err
    // Layout: { attr(+0), option(+4), block_size(+8), blocks(+12) }.
    b.asm.bind(fpl.create);
    let cf_done = b.asm.new_label();
    let cf_err_attr = b.asm.new_label();
    let cf_err_sz = b.asm.new_label();
    let cf_err_mem = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.mov(reg::S0, reg::A0);
    b.asm.beq(reg::S0, reg::ZERO, cf_err_attr);
    b.asm.nop();

    b.asm.lw(reg::T0, reg::S0, 0); // attr (FA_THFIFO=0, FA_THPRI=1, FA_MEMBTM=0x200)
    b.asm.lw(reg::T1, reg::S0, 8); // block_size
    b.asm.lw(reg::T2, reg::S0, 12); // blocks
    b.asm.li32(reg::T3, !0x0201u32); // fills load-delay slot
    b.asm.and(reg::T4, reg::T0, reg::T3);
    b.asm.bne(reg::T4, reg::ZERO, cf_err_attr);
    b.asm.nop();
    b.asm.blez(reg::T1, cf_err_sz);
    b.asm.nop();
    b.asm.blez(reg::T2, cf_err_sz);
    b.asm.nop();

    // Round block_size up to 4 bytes and compute `bm_bytes + blocks * aligned_blk`.
    b.asm.addiu(reg::S3, reg::T1, 3);
    b.asm.addiu(reg::T4, reg::ZERO, -4);
    b.asm.and(reg::S3, reg::S3, reg::T4); // aligned_blk
    b.asm.blez(reg::S3, cf_err_mem);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S3);
    b.asm.mov(reg::A1, reg::T2);
    b.asm.bal(shared.sub_mul32); // ($v0 = lo, $v1 = hi)
    b.asm.nop();
    b.asm.bne(reg::V1, reg::ZERO, cf_err_mem);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T2, 3);
    b.asm.addiu(reg::T5, reg::ZERO, -4);
    b.asm.and(reg::T4, reg::T4, reg::T5); // bm_bytes
    b.asm.addu(reg::T5, reg::V0, reg::T4); // total_bytes
    b.asm.sltu(reg::T6, reg::T5, reg::V0); // overflow?
    b.asm.bne(reg::T6, reg::ZERO, cf_err_mem);
    b.asm.nop();
    b.asm.li32(reg::T6, 0x0018_0000);
    b.asm.sltu(reg::T6, reg::T5, reg::T6);
    b.asm.beq(reg::T6, reg::ZERO, cf_err_mem);
    b.asm.nop();

    // Find free slot `1..=31`.
    b.asm.addiu(reg::S1, reg::ZERO, 1);
    let cf_scan = b.asm.here();
    let cf_slot_ok = b.asm.new_label();
    b.asm.sltiu(reg::T6, reg::S1, 32);
    b.asm.beq(reg::T6, reg::ZERO, cf_err_mem);
    b.asm.nop();
    b.asm.sll(reg::S2, reg::S1, 5);
    b.asm.addiu(reg::S2, reg::S2, STATE_TH_FPL_TABLE);
    b.asm.lw(reg::T7, reg::S2, FPL_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T7, reg::ZERO, cf_slot_ok);
    b.asm.nop();
    b.asm.addiu(reg::S1, reg::S1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, cf_scan);
    b.asm.nop();

    b.asm.bind(cf_slot_ok);
    b.asm.andi(reg::T6, reg::T0, 0x0200);
    b.asm.sltu(reg::A0, reg::ZERO, reg::T6); // mode 1 if FA_MEMBTM else 0
    b.asm.mov(reg::A1, reg::T5); // total_bytes
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(shared.imp_sysmem_alloc);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, cf_err_mem);
    b.asm.nop();

    // Zero the 1-byte-per-block occupancy table at `[base, base + bm_bytes)`.
    b.asm.lw(reg::T2, reg::S0, 12); // num_blks
    b.asm.addiu(reg::T5, reg::ZERO, -4); // fills load-delay slot
    b.asm.addiu(reg::T4, reg::T2, 3);
    b.asm.and(reg::T4, reg::T4, reg::T5); // bm_bytes
    b.asm.mov(reg::T6, reg::V0);
    b.asm.addu(reg::T7, reg::V0, reg::T4);
    let cf_zloop = b.asm.here();
    b.asm.addiu(reg::T6, reg::T6, 4);
    b.asm.bne(reg::T6, reg::T7, cf_zloop);
    b.asm.sw(reg::ZERO, reg::T6, -4); // branch delay slot

    b.asm.lw(reg::T0, reg::S0, 0); // attr
    b.asm.lw(reg::T1, reg::S0, 4); // option
    b.asm.addiu(reg::T3, reg::ZERO, 1); // fills load-delay slot
    b.asm.sw(reg::T3, reg::S2, FPL_IN_USE);
    b.asm.sw(reg::T0, reg::S2, FPL_ATTR);
    b.asm.sw(reg::T1, reg::S2, FPL_OPTION);
    b.asm.sw(reg::S3, reg::S2, FPL_BLK_SIZE);
    b.asm.sw(reg::T2, reg::S2, FPL_NUM_BLKS);
    b.asm.sw(reg::T2, reg::S2, FPL_FREE_BLKS);
    b.asm.sw(reg::ZERO, reg::S2, FPL_WAIT_CNT);
    b.asm.sw(reg::V0, reg::S2, FPL_BASE);
    b.asm.mov(reg::V0, reg::S1);
    b.asm.beq(reg::ZERO, reg::ZERO, cf_done);
    b.asm.nop();

    b.asm.bind(cf_err_attr);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_ATTR);
    b.asm.beq(reg::ZERO, reg::ZERO, cf_done);
    b.asm.nop();
    b.asm.bind(cf_err_sz);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_MEMSIZE);
    b.asm.beq(reg::ZERO, reg::ZERO, cf_done);
    b.asm.nop();
    b.asm.bind(cf_err_mem);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NO_MEMORY);
    b.asm.bind(cf_done);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h DeleteFpl($a0 = fplid) -> 0 | KE_UNKNOWN_FPLID.
    b.asm.bind(fpl.delete);
    let df_fail = b.asm.new_label();
    b.asm.blez(reg::A0, df_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, df_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_FPL_TABLE);
    b.asm.lw(reg::T2, reg::T1, FPL_IN_USE);
    b.asm.lw(reg::T3, reg::T1, FPL_BASE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, df_fail);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, FPL_IN_USE);
    b.asm.sw(reg::ZERO, reg::T1, FPL_WAIT_CNT);
    b.asm.sw(reg::ZERO, reg::T1, FPL_BASE);

    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.mov(reg::S0, reg::A0);
    let df_no_free = b.asm.new_label();
    b.asm.beq(reg::T3, reg::ZERO, df_no_free);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::T3);
    b.jal_reloc(shared.imp_sysmem_free);
    b.asm.nop();
    b.asm.bind(df_no_free);
    b.asm.addiu(reg::A0, reg::ZERO, WAIT_FPL);
    b.asm.mov(reg::A1, reg::S0);
    b.asm.bal(shared.sub_wake_all_deleted);
    b.asm.nop();
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_resched);
    b.asm.nop();

    b.asm.bind(df_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_FPLID);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h/07h/08h AllocateFpl / pAllocateFpl / ipAllocateFpl($a0 = fplid) -> ptr | err.
    let af_body = b.asm.new_label();
    b.asm.bind(fpl.alloc);
    emit_iec_disable(&mut b.asm);
    b.asm.addiu(reg::T8, reg::ZERO, 1); // blocking = 1
    b.asm.beq(reg::ZERO, reg::ZERO, af_body);
    b.asm.nop();
    b.asm.bind(fpl.palloc);
    emit_iec_disable(&mut b.asm);
    b.asm.mov(reg::T8, reg::ZERO); // blocking = 0

    b.asm.bind(af_body);
    let af_err_unknown = b.asm.new_label();
    let af_err_mem = b.asm.new_label();
    b.asm.blez(reg::A0, af_err_unknown);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, af_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_FPL_TABLE);
    b.asm.lw(reg::T2, reg::T1, FPL_IN_USE);
    b.asm.lw(reg::T3, reg::T1, FPL_FREE_BLKS);
    b.asm.lw(reg::T4, reg::T1, FPL_NUM_BLKS);
    b.asm.lw(reg::T5, reg::T1, FPL_BLK_SIZE);
    b.asm.lw(reg::T6, reg::T1, FPL_BASE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, af_err_unknown);
    b.asm.nop();
    let af_empty = b.asm.new_label();
    b.asm.blez(reg::T3, af_empty);
    b.asm.nop();

    // Find first free block in occupancy table `[base, base + num_blks)`.
    b.asm.addiu(reg::T7, reg::T4, 3);
    b.asm.addiu(reg::T0, reg::ZERO, -4);
    b.asm.and(reg::T7, reg::T7, reg::T0); // bm_bytes
    b.asm.addu(reg::V0, reg::T6, reg::T7); // data_addr
    b.asm.mov(reg::T7, reg::T6); // bm_cursor
    b.asm.addu(reg::T0, reg::T6, reg::T4); // bm_end
    let af_scan = b.asm.here();
    let af_take = b.asm.new_label();
    b.asm.beq(reg::T7, reg::T0, af_empty);
    b.asm.nop();
    b.asm.lbu(reg::T2, reg::T7, 0);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, af_take);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::T7, 1);
    b.asm.addu(reg::V0, reg::V0, reg::T5);
    b.asm.beq(reg::ZERO, reg::ZERO, af_scan);
    b.asm.nop();

    b.asm.bind(af_take);
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.sb(reg::T2, reg::T7, 0);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.sw(reg::T3, reg::T1, FPL_FREE_BLKS);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();

    b.asm.bind(af_empty);
    b.asm.beq(reg::T8, reg::ZERO, af_err_mem);
    b.asm.nop();
    // Block current thread on `(WAIT_FPL, fplid)`.
    b.asm.lw(reg::T4, reg::T1, FPL_WAIT_CNT);
    b.asm.lw(reg::T5, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.sw(reg::T4, reg::T1, FPL_WAIT_CNT);
    b.asm.sll(reg::T6, reg::T5, 5);
    b.asm.addiu(reg::T6, reg::T6, STATE_TH_WAIT_AUX);
    b.asm.sll(reg::T5, reg::T5, 7);
    b.asm.addiu(reg::T5, reg::T5, STATE_TH_TCB_TABLE);
    b.asm.addiu(reg::T7, reg::ZERO, THS_WAIT);
    b.asm.sw(reg::T7, reg::T5, TCB_STATUS);
    b.asm.addiu(reg::T7, reg::ZERO, WAIT_FPL);
    b.asm.sw(reg::T7, reg::T5, TCB_WAIT_TYPE);
    b.asm.sw(reg::A0, reg::T5, TCB_WAIT_ID);
    b.asm.mov(reg::T9, reg::RA);
    b.asm.bal(shared.sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T6, WAUX_SEQ);
    b.asm.mov(reg::RA, reg::T9);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_resched);
    b.asm.nop();

    b.asm.bind(af_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_FPLID);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();
    b.asm.bind(af_err_mem);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NO_MEMORY);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_ret_reenable_iec);
    b.asm.nop();

    // 09h FreeFpl($a0 = fplid, $a1 = ptr) -> 0 | KE_UNKNOWN_FPLID | KE_ILLEGAL_MEMBLOCK.
    b.asm.bind(fpl.free);
    let ff_err_unknown = b.asm.new_label();
    let ff_err_blk = b.asm.new_label();
    b.asm.blez(reg::A0, ff_err_unknown);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, ff_err_unknown);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_FPL_TABLE);
    b.asm.lw(reg::T2, reg::T1, FPL_IN_USE);
    b.asm.lw(reg::T3, reg::T1, FPL_NUM_BLKS);
    b.asm.lw(reg::T4, reg::T1, FPL_BLK_SIZE);
    b.asm.lw(reg::T5, reg::T1, FPL_BASE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, ff_err_unknown);
    b.asm.nop();

    // Locate block index whose address matches `$a1`.
    b.asm.addiu(reg::T6, reg::T3, 3);
    b.asm.addiu(reg::T0, reg::ZERO, -4);
    b.asm.and(reg::T6, reg::T6, reg::T0); // bm_bytes
    b.asm.addu(reg::T6, reg::T5, reg::T6); // data_addr
    b.asm.mov(reg::T7, reg::T5); // bm_cursor
    b.asm.addu(reg::T0, reg::T5, reg::T3); // bm_end
    let ff_scan = b.asm.here();
    let ff_found = b.asm.new_label();
    b.asm.beq(reg::T7, reg::T0, ff_err_blk);
    b.asm.nop();
    b.asm.beq(reg::T6, reg::A1, ff_found);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::T7, 1);
    b.asm.addu(reg::T6, reg::T6, reg::T4);
    b.asm.beq(reg::ZERO, reg::ZERO, ff_scan);
    b.asm.nop();

    b.asm.bind(ff_found);
    b.asm.lbu(reg::T2, reg::T7, 0);
    b.asm.lw(reg::T3, reg::T1, FPL_WAIT_CNT);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, ff_err_blk); // double-free
    b.asm.nop();
    let ff_wake = b.asm.new_label();
    b.asm.bgtz(reg::T3, ff_wake);
    b.asm.nop();
    // No waiters: mark block free and increment `FPL_FREE_BLKS`.
    b.asm.sb(reg::ZERO, reg::T7, 0);
    b.asm.lw(reg::T4, reg::T1, FPL_FREE_BLKS);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.sw(reg::T4, reg::T1, FPL_FREE_BLKS);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Hand block directly to next waiter (block stays occupied).
    b.asm.bind(ff_wake);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::RA, reg::SP, 8);
    b.asm.mov(reg::S0, reg::T1); // fpl_ptr
    b.asm.mov(reg::S1, reg::A1); // ptr
    b.asm.lw(reg::T0, reg::S0, FPL_ATTR);
    b.asm.mov(reg::A1, reg::A0); // fplid (fills load-delay slot)
    b.asm.addiu(reg::A0, reg::ZERO, WAIT_FPL);
    b.asm.andi(reg::A2, reg::T0, 1);
    b.asm.bal(shared.sub_pick_waiter); // ($v0 = tid, $v1 = tcb_ptr)
    b.asm.nop();
    b.asm.mov(reg::T0, reg::V1);
    b.asm.sw(reg::S1, reg::T0, TCB_CTX_V0);
    b.asm.addiu(reg::T2, reg::ZERO, THS_READY);
    b.asm.sw(reg::T2, reg::T0, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T0, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T0, TCB_WAIT_ID);
    b.asm.lw(reg::T3, reg::S0, FPL_WAIT_CNT);
    b.asm.nop();
    let ff_no_dec = b.asm.new_label();
    b.asm.blez(reg::T3, ff_no_dec);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.sw(reg::T3, reg::S0, FPL_WAIT_CNT);
    b.asm.bind(ff_no_dec);
    b.asm.bal(shared.sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T0, TCB_READY_SEQ);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::RA, reg::SP, 8);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, shared.lbl_resched);
    b.asm.nop();

    b.asm.bind(ff_err_unknown);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_FPLID);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(ff_err_blk);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_MEMBLOCK);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Bh/0Ch ReferFplStatus / iReferFplStatus($a0 = fplid, $a1 = info).
    // Layout: +00 attr, +04 option, +08 blockSize, +0C numBlocks,
    //   +10 freeBlocks, +14 numWaitThreads.
    b.asm.bind(fpl.refer);
    let rf_fail = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, rf_fail);
    b.asm.nop();
    b.asm.blez(reg::A0, rf_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 32);
    b.asm.beq(reg::T0, reg::ZERO, rf_fail);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 5);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_FPL_TABLE);
    b.asm.lw(reg::T2, reg::T1, FPL_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, rf_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, FPL_ATTR);
    b.asm.lw(reg::T4, reg::T1, FPL_OPTION);
    b.asm.lw(reg::T5, reg::T1, FPL_BLK_SIZE);
    b.asm.lw(reg::T6, reg::T1, FPL_NUM_BLKS);
    b.asm.lw(reg::T7, reg::T1, FPL_FREE_BLKS);
    b.asm.sw(reg::T3, reg::A1, 0x00);
    b.asm.sw(reg::T4, reg::A1, 0x04);
    b.asm.sw(reg::T5, reg::A1, 0x08);
    b.asm.sw(reg::T6, reg::A1, 0x0C);
    b.asm.sw(reg::T7, reg::A1, 0x10);
    b.asm.lw(reg::T3, reg::T1, FPL_WAIT_CNT);
    b.asm.nop();
    b.asm.sw(reg::T3, reg::A1, 0x14);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(rf_fail);
    b.asm.addiu(reg::V0, reg::ZERO, KE_UNKNOWN_FPLID);
    b.asm.jr(reg::RA);
    b.asm.nop();
}

/// Emits shared internal sync & allocator subroutines inside `THREADMAN`.
fn emit_threadman_sync_helpers(b: &mut IrxBuilder, shared: &ThreadmanShared) {
    // ------------------------------------------------------------------------
    // `sub_unwait_thread($a0 = tcb_ptr)`: decrements waiter count on whichever
    // sync object `tcb_ptr` is blocked on (`WAIT_SEMA..=WAIT_FPL`) and clears
    // `TCB_WAIT_TYPE`/`TCB_WAIT_ID`. Clobbers `$t0..$t4`; preserves `$t5..$t9`.
    // ------------------------------------------------------------------------
    b.asm.bind(shared.sub_unwait_thread);
    let uw_done = b.asm.new_label();
    let uw_dec = b.asm.new_label();
    b.asm.lw(reg::T0, reg::A0, TCB_WAIT_TYPE);
    b.asm.lw(reg::T1, reg::A0, TCB_WAIT_ID);
    b.asm.sw(reg::ZERO, reg::A0, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::A0, TCB_WAIT_ID);
    b.asm.blez(reg::T1, uw_done);
    b.asm.nop();
    b.asm.sltiu(reg::T2, reg::T1, MAX_THREADS);
    b.asm.beq(reg::T2, reg::ZERO, uw_done);
    b.asm.nop();
    b.asm.sll(reg::T2, reg::T1, 5);
    for &(wtype, table_base) in &[
        (WAIT_SEMA, STATE_TH_SEMA_TABLE),
        (WAIT_EVF, STATE_TH_EF_TABLE),
        (WAIT_MBX, STATE_TH_MBX_TABLE),
        (WAIT_VPL, STATE_TH_VPL_TABLE),
        (WAIT_FPL, STATE_TH_FPL_TABLE),
    ] {
        let next_chk = b.asm.new_label();
        b.asm.addiu(reg::T3, reg::ZERO, wtype);
        b.asm.bne(reg::T0, reg::T3, next_chk);
        b.asm.nop();
        b.asm.addiu(reg::T3, reg::T2, table_base);
        b.asm.beq(reg::ZERO, reg::ZERO, uw_dec);
        b.asm.nop();
        b.asm.bind(next_chk);
    }
    b.asm.beq(reg::ZERO, reg::ZERO, uw_done);
    b.asm.nop();

    b.asm.bind(uw_dec);
    b.asm.lw(reg::T4, reg::T3, OBJ_WAIT_CNT);
    b.asm.nop();
    b.asm.blez(reg::T4, uw_done);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, -1);
    b.asm.sw(reg::T4, reg::T3, OBJ_WAIT_CNT);
    b.asm.bind(uw_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `sub_wake_all_deleted($a0 = wait_type, $a1 = wait_id)`: wakes every
    // thread blocked on `(wait_type, wait_id)` with `KE_WAIT_DELETE` (-425).
    // Clobbers `$t0..$t7`, `$v1`; preserves `$a0..$a3`, `$s0..$s7`, `$t8`, `$t9`.
    // ------------------------------------------------------------------------
    b.asm.bind(shared.sub_wake_all_deleted);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    let wad_loop = b.asm.here();
    let wad_next = b.asm.new_label();
    let wad_done = b.asm.new_label();
    b.asm.sltiu(reg::T1, reg::T0, MAX_THREADS);
    b.asm.beq(reg::T1, reg::ZERO, wad_done);
    b.asm.nop();
    b.asm.sll(reg::T2, reg::T0, 7);
    b.asm.addiu(reg::T2, reg::T2, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T3, reg::T2, TCB_STATUS);
    b.asm.lw(reg::T4, reg::T2, TCB_WAIT_TYPE);
    b.asm.lw(reg::T5, reg::T2, TCB_WAIT_ID);
    b.asm.addiu(reg::T6, reg::ZERO, THS_WAIT);
    b.asm.bne(reg::T3, reg::T6, wad_next);
    b.asm.nop();
    b.asm.bne(reg::T4, reg::A0, wad_next);
    b.asm.nop();
    b.asm.bne(reg::T5, reg::A1, wad_next);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::ZERO, THS_READY);
    b.asm.sw(reg::T6, reg::T2, TCB_STATUS);
    b.asm.sw(reg::ZERO, reg::T2, TCB_WAIT_TYPE);
    b.asm.sw(reg::ZERO, reg::T2, TCB_WAIT_ID);
    b.asm.addiu(reg::T6, reg::ZERO, KE_WAIT_DELETE);
    b.asm.sw(reg::T6, reg::T2, TCB_CTX_V0);
    b.asm.bal(shared.sub_next_seq);
    b.asm.nop();
    b.asm.sw(reg::V1, reg::T2, TCB_READY_SEQ);
    b.asm.bind(wad_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, wad_loop);
    b.asm.nop();
    b.asm.bind(wad_done);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `sub_pick_waiter($a0 = wait_type, $a1 = wait_id, $a2 = by_prio)` ->
    //   `($v0 = best_tid_or_0, $v1 = best_tcb_ptr_or_0)`.
    // Clobbers `$t0..$t7`, `$v0`, `$v1`; preserves `$a0..$a3`, `$s0..$s7`, `$t8`, `$t9`.
    // ------------------------------------------------------------------------
    b.asm.bind(shared.sub_pick_waiter);
    b.asm.mov(reg::V0, reg::ZERO); // best_tid
    b.asm.mov(reg::V1, reg::ZERO); // best_tcb_ptr
    b.asm.addiu(reg::T2, reg::ZERO, 0x7FFF); // best_prio
    b.asm.addiu(reg::T3, reg::ZERO, -1); // best_seq
    b.asm.addiu(reg::T0, reg::ZERO, 1); // tid = 1..=31
    let pw_loop = b.asm.here();
    let pw_next = b.asm.new_label();
    let pw_done = b.asm.new_label();
    b.asm.sltiu(reg::T4, reg::T0, MAX_THREADS);
    b.asm.beq(reg::T4, reg::ZERO, pw_done);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::T0, 7);
    b.asm.addiu(reg::T1, reg::T1, STATE_TH_TCB_TABLE);
    b.asm.lw(reg::T4, reg::T1, TCB_STATUS);
    b.asm.lw(reg::T5, reg::T1, TCB_WAIT_TYPE);
    b.asm.lw(reg::T6, reg::T1, TCB_WAIT_ID);
    b.asm.addiu(reg::T7, reg::ZERO, THS_WAIT);
    b.asm.bne(reg::T4, reg::T7, pw_next);
    b.asm.nop();
    b.asm.bne(reg::T5, reg::A0, pw_next);
    b.asm.nop();
    b.asm.bne(reg::T6, reg::A1, pw_next);
    b.asm.nop();

    b.asm.sll(reg::T4, reg::T0, 5);
    b.asm.addiu(reg::T4, reg::T4, STATE_TH_WAIT_AUX);
    b.asm.lw(reg::T5, reg::T4, WAUX_SEQ); // wait_seq
    b.asm.lw(reg::T6, reg::T1, TCB_CUR_PRIO); // cur_prio
    b.asm.nop();
    let pw_take = b.asm.new_label();
    let pw_fifo = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, pw_take);
    b.asm.nop();
    b.asm.beq(reg::A2, reg::ZERO, pw_fifo);
    b.asm.nop();
    // Priority ordering: smaller `cur_prio`, tie-broken by smaller `wait_seq`.
    b.asm.sltu(reg::T7, reg::T6, reg::T2);
    b.asm.bne(reg::T7, reg::ZERO, pw_take);
    b.asm.nop();
    b.asm.bne(reg::T6, reg::T2, pw_next);
    b.asm.nop();
    b.asm.bind(pw_fifo);
    b.asm.sltu(reg::T7, reg::T5, reg::T3);
    b.asm.beq(reg::T7, reg::ZERO, pw_next);
    b.asm.nop();
    b.asm.bind(pw_take);
    b.asm.mov(reg::V0, reg::T0);
    b.asm.mov(reg::V1, reg::T1);
    b.asm.mov(reg::T2, reg::T6);
    b.asm.mov(reg::T3, reg::T5);
    b.asm.bind(pw_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, pw_loop);
    b.asm.nop();
    b.asm.bind(pw_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `sub_vpl_try_alloc($a0 = vpl_ptr, $a1 = req_size) -> $v0 = ptr | err`.
    // Matches `vpool/pallocate.expected`:
    // - Signed `req_size > usable_size` -> `KE_ILLEGAL_MEMSIZE` (-427).
    // - `aligned = (req_size + 7) & !7`; unsigned `>= 0x200000` (e.g. `-8`) ->
    //   `KE_NO_MEMORY` (-400).
    // - Consumes `aligned + 8` bytes (8-byte block header) via first-fit split.
    // Clobbers `$t0..$t7`, `$v0`; preserves `$a0..$a3`, `$s0..$s7`, `$t8`, `$t9`.
    // ------------------------------------------------------------------------
    b.asm.bind(shared.sub_vpl_try_alloc);
    let va_err_sz = b.asm.new_label();
    let va_err_mem = b.asm.new_label();
    b.asm.lw(reg::T0, reg::A0, VPL_USABLE_SIZE);
    b.asm.lw(reg::T1, reg::A0, VPL_BASE);
    b.asm.lw(reg::T2, reg::A0, VPL_POOL_END);
    b.asm.nop();
    // Signed check: `usable_size < req_size` -> KE_ILLEGAL_MEMSIZE (-427).
    b.asm.slt(reg::T3, reg::T0, reg::A1);
    b.asm.bne(reg::T3, reg::ZERO, va_err_sz);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, va_err_mem);
    b.asm.nop();
    // `aligned = (req_size + 7) & !7`, reject huge unsigned wraparound (`-8`, `-128`).
    b.asm.addiu(reg::T3, reg::A1, 7);
    b.asm.addiu(reg::T4, reg::ZERO, -8);
    b.asm.and(reg::T3, reg::T3, reg::T4);
    b.asm.li32(reg::T4, 0x0020_0000);
    b.asm.sltu(reg::T4, reg::T3, reg::T4);
    b.asm.beq(reg::T4, reg::ZERO, va_err_mem);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, 8); // need = aligned + 8

    // First-fit scan `[base + 40, pool_end)`.
    b.asm.addiu(reg::T4, reg::T1, VPL_HEADER_OVERHEAD); // cur
    let va_scan = b.asm.here();
    let va_next = b.asm.new_label();
    let va_found = b.asm.new_label();
    b.asm.sltu(reg::T5, reg::T4, reg::T2);
    b.asm.beq(reg::T5, reg::ZERO, va_err_mem);
    b.asm.nop();
    b.asm.lw(reg::T5, reg::T4, 0); // hdr = sz | alloc
    b.asm.addiu(reg::T6, reg::ZERO, -8); // fills load-delay slot
    b.asm.and(reg::T6, reg::T5, reg::T6); // sz
    b.asm.beq(reg::T6, reg::ZERO, va_err_mem);
    b.asm.nop();
    b.asm.andi(reg::T7, reg::T5, 1);
    b.asm.bne(reg::T7, reg::ZERO, va_next);
    b.asm.nop();
    b.asm.sltu(reg::T7, reg::T6, reg::T3); // sz < need?
    b.asm.beq(reg::T7, reg::ZERO, va_found);
    b.asm.nop();
    b.asm.bind(va_next);
    b.asm.addu(reg::T4, reg::T4, reg::T6);
    b.asm.beq(reg::ZERO, reg::ZERO, va_scan);
    b.asm.nop();

    b.asm.bind(va_found);
    b.asm.subu(reg::T7, reg::T6, reg::T3); // remainder = sz - need
    let va_no_split = b.asm.new_label();
    b.asm.beq(reg::T7, reg::ZERO, va_no_split);
    b.asm.nop();
    b.asm.addu(reg::T5, reg::T4, reg::T3); // rem_hdr = cur + need
    b.asm.sw(reg::T7, reg::T5, 0); // free remainder header
    b.asm.bind(va_no_split);
    b.asm.ori(reg::T5, reg::T3, 1); // allocated header = need | 1
    b.asm.sw(reg::T5, reg::T4, 0);
    b.asm.lw(reg::T5, reg::A0, VPL_FREE_SIZE);
    b.asm.addiu(reg::V0, reg::T4, 8); // user ptr = cur + 8 (fills load-delay slot)
    b.asm.subu(reg::T5, reg::T5, reg::T3);
    b.asm.sw(reg::T5, reg::A0, VPL_FREE_SIZE);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(va_err_sz);
    b.asm.addiu(reg::V0, reg::ZERO, KE_ILLEGAL_MEMSIZE);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(va_err_mem);
    b.asm.addiu(reg::V0, reg::ZERO, KE_NO_MEMORY);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // `sub_mul32($a0 = x, $a1 = y) -> ($v0 = lo, $v1 = hi)` (unsigned 32x32->64).
    // Clobbers `$t0..$t6`.
    // ------------------------------------------------------------------------
    b.asm.bind(shared.sub_mul32);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.mov(reg::V1, reg::ZERO);
    b.asm.mov(reg::T0, reg::A0); // mcand_lo
    b.asm.mov(reg::T1, reg::ZERO); // mcand_hi
    b.asm.mov(reg::T2, reg::A1); // mplier
    let mul_loop = b.asm.here();
    let mul_skip = b.asm.new_label();
    let mul_done = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, mul_done);
    b.asm.nop();
    b.asm.andi(reg::T3, reg::T2, 1);
    b.asm.beq(reg::T3, reg::ZERO, mul_skip);
    b.asm.nop();
    b.asm.addu(reg::T4, reg::V0, reg::T0);
    b.asm.sltu(reg::T5, reg::T4, reg::V0); // carry
    b.asm.mov(reg::V0, reg::T4);
    b.asm.addu(reg::V1, reg::V1, reg::T1);
    b.asm.addu(reg::V1, reg::V1, reg::T5);
    b.asm.bind(mul_skip);
    b.asm.srl(reg::T6, reg::T0, 31);
    b.asm.sll(reg::T0, reg::T0, 1);
    b.asm.sll(reg::T1, reg::T1, 1);
    b.asm.or(reg::T1, reg::T1, reg::T6);
    b.asm.srl(reg::T2, reg::T2, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, mul_loop);
    b.asm.nop();
    b.asm.bind(mul_done);
    b.asm.jr(reg::RA);
    b.asm.nop();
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
    // `STATE_VBLANK_POLL_FN`: checks `I_STAT` bits 0 (VblankStart), 11
    // (VblankEnd), and unmasked bits 3 (DMA) / 9 (SPU2), clears each set bit
    // (write-0-to-clear), updates VBlank state and counters, dispatches
    // handlers with `STATE_INTR_DEPTH = 1`, and wakes waiting threads.
    // ------------------------------------------------------------------------
    b.asm.bind(lbl_poll);
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T3, IOP_I_MASK);
    b.asm.lw(reg::T4, reg::T3, 0);
    b.asm.andi(reg::T2, reg::T1, (1 << 0) | (1 << 11)); // fills load-delay slot
    // Also synthesize DMA bit 3 when I_MASK enables IRQ 3 and DICR.31 is still
    // asserted (prevents lost SPU2 ch 4/7 IRQs if a concurrent SIF1 ch 10 IRQ
    // prevented a new DICR.31 rising edge).
    b.asm.li32(reg::T5, IOP_DMA_DICR);
    b.asm.lw(reg::T6, reg::T5, 0);
    b.asm.and(reg::T7, reg::T1, reg::T4); // fills load-delay slot
    b.asm.srl(reg::T8, reg::T6, 31); // 1 if DICR.31 set (keep full DICR in $t6)
    b.asm.sll(reg::T8, reg::T8, 3); // move to bit 3
    b.asm.and(reg::T8, reg::T8, reg::T4); // mask with I_MASK bit 3
    b.asm.or(reg::T7, reg::T7, reg::T8);
    b.asm.li32(
        reg::T8,
        (1 << 2)
            | (1 << 3)
            | (1 << 9)
            | (1 << 17)
            | (1 << 4)
            | (1 << 5)
            | (1 << 6)
            | (1 << 14)
            | (1 << 15)
            | (1 << 16),
    );
    b.asm.and(reg::T7, reg::T7, reg::T8);
    b.asm.or(reg::T2, reg::T2, reg::T7);
    let poll_fast_ret = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, poll_fast_ret);
    b.asm.nop();

    b.asm.addiu(reg::SP, reg::SP, -48);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::S4, reg::SP, 32);
    b.asm.sw(reg::RA, reg::SP, 36);
    b.asm.mov(reg::S0, reg::T2); // latched IRQ bits

    // Bit 3: IOP DMA (`IopIrq::Dma`): dispatch per-channel `STATE_DMA_INTR_TABLE`
    // handlers (DICR ch 0..=6 and DICR2 ch 7..=9, 11..=12; ch 10 SIF1 invokes
    // `STATE_SIF_DMA_CB_FN` and re-arms ch 10) plus any legacy `STATE_INTR_TABLE[3]`
    // handler (`rom0:LIBSD`).
    //
    // Read `DICR` (already in `$t6`) and `DICR2` once up front rather than once
    // per channel so straight-line status reads never trigger `ps2-iop-jit`'s
    // idle-poll fast-forward heuristic (`poll_streak >= 3`), and include `DICR2`
    // IQE bits (`4`, `9`, `10`) which raise channel flags independently of the
    // channel interrupt mask (`ps2tek`, "IOP DMA").
    let poll_chk_spu2 = b.asm.new_label();
    b.asm.andi(reg::T3, reg::S0, 1 << 3);
    b.asm.beq(reg::T3, reg::ZERO, poll_chk_spu2);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 3));
    b.asm.sw(reg::T1, reg::T0, 0);

    // Snapshot `DICR2` once into `$s4` while extracting `DICR` flags/masks from `$t6`.
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.lw(reg::S4, reg::T0, 0);
    b.asm.srl(reg::T2, reg::T6, 24); // fills load-delay slot
    b.asm.srl(reg::T3, reg::T6, 16);
    // Include `DICR2.4` (ch 4 IQE) in `DICR` effective mask.
    b.asm.andi(reg::T4, reg::S4, 1 << 4);
    b.asm.or(reg::T3, reg::T3, reg::T4);
    b.asm.and(reg::S1, reg::T2, reg::T3);
    b.asm.andi(reg::S1, reg::S1, 0x7F); // active_lo (ch 0..=6)

    // Compute `active_hi` (ch 7..=12 -> sub 0..=5), including `DICR2.9` (ch 9 -> sub 2)
    // and `DICR2.10` (ch 10 -> sub 3) IQE bits.
    b.asm.srl(reg::T2, reg::S4, 24);
    b.asm.srl(reg::T3, reg::S4, 16);
    b.asm.srl(reg::T4, reg::S4, 7);
    b.asm.andi(reg::T4, reg::T4, 0x0C);
    b.asm.or(reg::T3, reg::T3, reg::T4);
    b.asm.and(reg::S2, reg::T2, reg::T3);
    b.asm.andi(reg::S2, reg::S2, 0x3F); // active_hi (sub 0..=5)

    // Dispatch pending `DICR` channels 0..=6 (`irq 32..=38`) when `active_lo != 0`.
    let dma_chk_hi = b.asm.new_label();
    b.asm.beq(reg::S1, reg::ZERO, dma_chk_hi);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::ZERO); // ch = 0..=6
    let dma_lo_loop = b.asm.here();
    let dma_lo_next = b.asm.new_label();
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.sllv(reg::T2, reg::T2, reg::S3);
    b.asm.and(reg::T3, reg::S1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, dma_lo_next);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::S3, 3);
    b.asm.lw(reg::T4, reg::T3, STATE_DMA_INTR_TABLE);
    b.asm.lw(reg::A0, reg::T3, STATE_DMA_INTR_TABLE + 4);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, dma_lo_next);
    b.asm.nop();
    // Re-read `DICR` before W1C bit `(24 + ch)` so earlier handler mask edits are preserved.
    b.asm.li32(reg::T0, IOP_DMA_DICR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T5, 0x00FF_7FFF); // fills load-delay slot
    b.asm.and(reg::T1, reg::T1, reg::T5);
    b.asm.addiu(reg::T6, reg::S3, 24);
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sllv(reg::T5, reg::T5, reg::T6);
    b.asm.or(reg::T1, reg::T1, reg::T5);
    b.asm.sw(reg::T1, reg::T0, 0);
    // Mark cached `DICR2` stale (bit 31 = 1) in case the handler updates `DICR2`.
    b.asm.lui(reg::S4, 0x8000);
    emit_intr_depth_inc(&mut b.asm);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    emit_intr_depth_dec(&mut b.asm);
    b.asm.bind(dma_lo_next);
    b.asm.addiu(reg::S3, reg::S3, 1);
    b.asm.sltiu(reg::T0, reg::S3, 7);
    b.asm.bne(reg::T0, reg::ZERO, dma_lo_loop);
    b.asm.nop();

    // Dispatch pending `DICR2` channels (`7..=12`, sub `0..=5`) when `active_hi != 0`.
    b.asm.bind(dma_chk_hi);
    let dma_legacy = b.asm.new_label();
    b.asm.beq(reg::S2, reg::ZERO, dma_legacy);
    b.asm.nop();

    // Non-SIF1 `DICR2` channels: sub 0, 1, 2, 4, 5 (`ch 7, 8, 9, 11, 12`, `irq 40..=45`).
    let dma_chk_sif1 = b.asm.new_label();
    b.asm.andi(reg::T0, reg::S2, 0x37);
    b.asm.beq(reg::T0, reg::ZERO, dma_chk_sif1);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::ZERO); // sub = 0..=5
    let dma_hi_loop = b.asm.here();
    let dma_hi_next = b.asm.new_label();
    b.asm.addiu(reg::T0, reg::ZERO, 3);
    b.asm.beq(reg::S3, reg::T0, dma_hi_next); // ch 10 (SIF1) handled below
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.sllv(reg::T2, reg::T2, reg::S3);
    b.asm.and(reg::T3, reg::S2, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, dma_hi_next);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::S3, 7);
    b.asm.sll(reg::T3, reg::T3, 3);
    b.asm.lw(reg::T4, reg::T3, STATE_DMA_INTR_TABLE);
    b.asm.lw(reg::A0, reg::T3, STATE_DMA_INTR_TABLE + 4);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, dma_hi_next);
    b.asm.nop();
    // Re-read `DICR2` before W1C bit `(24 + sub)` preserving writable bits `0x003F_1FFF`.
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T5, 0x003F_1FFF); // fills load-delay slot
    b.asm.and(reg::T1, reg::T1, reg::T5);
    b.asm.addiu(reg::T6, reg::S3, 24);
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sllv(reg::T5, reg::T5, reg::T6);
    b.asm.or(reg::T1, reg::T1, reg::T5);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.lui(reg::S4, 0x8000);
    emit_intr_depth_inc(&mut b.asm);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    emit_intr_depth_dec(&mut b.asm);
    b.asm.bind(dma_hi_next);
    b.asm.addiu(reg::S3, reg::S3, 1);
    b.asm.sltiu(reg::T0, reg::S3, 6);
    b.asm.bne(reg::T0, reg::ZERO, dma_hi_loop);
    b.asm.nop();

    // Dispatch IOP DMA ch 10 (`SIF1`, `DICR2` bit 27 / mask bit 19 or IQE bit 10)
    // directly from DMA IRQ context so spinning higher-priority IOP threads can
    // never starve EE-to-IOP SIF1 packet delivery or leave `DICR2.27`/`DICR.31` latched.
    b.asm.bind(dma_chk_sif1);
    b.asm.andi(reg::T2, reg::S2, 1 << 3);
    b.asm.beq(reg::T2, reg::ZERO, dma_legacy);
    b.asm.nop();
    let sif1_have_dicr2 = b.asm.new_label();
    b.asm.bgez(reg::S4, sif1_have_dicr2);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.lw(reg::S4, reg::T0, 0);
    b.asm.nop();
    b.asm.bind(sif1_have_dicr2);
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.li32(reg::T5, 0x003F_1FFF);
    b.asm.and(reg::T1, reg::S4, reg::T5);
    b.asm.li32(reg::T5, 1u32 << 27);
    b.asm.or(reg::T1, reg::T1, reg::T5);
    b.asm.sw(reg::T1, reg::T0, 0);
    let rearm_sif1_irq = b.asm.new_label();
    b.asm.lw(reg::T4, reg::ZERO, STATE_SIF_DMA_CB_FN);
    b.asm.lw(reg::A0, reg::ZERO, STATE_SIF_DMA_CB_ARG);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, rearm_sif1_irq);
    b.asm.nop();
    emit_intr_depth_inc(&mut b.asm);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    emit_intr_depth_dec(&mut b.asm);
    b.asm.bind(rearm_sif1_irq);
    b.asm.li32(reg::T0, IOP_DMA_SIF1);
    b.asm.li32(reg::T1, 0x0100_0700);
    b.asm.sw(reg::T1, reg::T0, 8);

    b.asm.bind(dma_legacy);
    b.asm.lw(reg::T4, reg::ZERO, STATE_INTR_TABLE + 3 * 8);
    b.asm.lw(reg::A0, reg::ZERO, STATE_INTR_TABLE + 3 * 8 + 4);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, poll_chk_spu2);
    b.asm.nop();
    emit_intr_depth_inc(&mut b.asm);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    emit_intr_depth_dec(&mut b.asm);

    // Bit 9: SPU2 (`IopIrq::Spu2`): dispatch registered `INTRMANI` handler.
    b.asm.bind(poll_chk_spu2);
    let poll_chk_sio2 = b.asm.new_label();
    b.asm.andi(reg::T3, reg::S0, 1 << 9);
    b.asm.beq(reg::T3, reg::ZERO, poll_chk_sio2);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 9));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.lw(reg::T4, reg::ZERO, STATE_INTR_TABLE + 9 * 8);
    b.asm.lw(reg::A0, reg::ZERO, STATE_INTR_TABLE + 9 * 8 + 4);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, poll_chk_sio2);
    b.asm.nop();
    emit_intr_depth_inc(&mut b.asm);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    emit_intr_depth_dec(&mut b.asm);

    // Bit 17: SIO2 (`IopIrq::Sio2`) and Bit 2: CDVD (`IopIrq::Cdvd`):
    // dispatch registered `INTRMANI` handlers.
    b.asm.bind(poll_chk_sio2);
    let poll_chk_cdvd = b.asm.new_label();
    b.asm.li32(reg::T1, 1u32 << 17);
    b.asm.and(reg::T3, reg::S0, reg::T1);
    b.asm.beq(reg::T3, reg::ZERO, poll_chk_cdvd);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 17));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.lw(reg::T4, reg::ZERO, STATE_INTR_TABLE + 17 * 8);
    b.asm.lw(reg::A0, reg::ZERO, STATE_INTR_TABLE + 17 * 8 + 4);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, poll_chk_cdvd);
    b.asm.nop();
    emit_intr_depth_inc(&mut b.asm);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    emit_intr_depth_dec(&mut b.asm);

    b.asm.bind(poll_chk_cdvd);
    let poll_chk_tmrs = b.asm.new_label();
    b.asm.andi(reg::T3, reg::S0, 1 << 2);
    b.asm.beq(reg::T3, reg::ZERO, poll_chk_tmrs);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_I_STAT);
    b.asm.li32(reg::T1, !(1u32 << 2));
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.lw(reg::T4, reg::ZERO, STATE_INTR_TABLE + 2 * 8);
    b.asm.lw(reg::A0, reg::ZERO, STATE_INTR_TABLE + 2 * 8 + 4);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, poll_chk_tmrs);
    b.asm.nop();
    emit_intr_depth_inc(&mut b.asm);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    emit_intr_depth_dec(&mut b.asm);

    // Bits 4, 5, 6, 14, 15, 16: IOP hardware timers 0..5 (`TIMEMANI` / `INTRMANI`).
    b.asm.bind(poll_chk_tmrs);
    for (ti, &(irq_bit, tmr_base)) in [
        (4u32, 0xBF80_1100u32),
        (5, 0xBF80_1110),
        (6, 0xBF80_1120),
        (14, 0xBF80_1480),
        (15, 0xBF80_1490),
        (16, 0xBF80_14A0),
    ]
    .iter()
    .enumerate()
    {
        let next_tmr = b.asm.new_label();
        let try_ovf = b.asm.new_label();
        let try_intr = b.asm.new_label();
        b.asm.li32(reg::T1, 1u32 << irq_bit);
        b.asm.and(reg::T3, reg::S0, reg::T1);
        b.asm.beq(reg::T3, reg::ZERO, next_tmr);
        b.asm.nop();
        // Ack I_STAT bit. Only pre-read timer mode (+4, which clears hardware
        // CMP bit 11 / OVF bit 12 on read) when `TIMEMANI` owns the interrupt
        // (`cmp_fn != 0 || ovf_fn != 0`) or when no handler is registered at
        // all; direct `INTRMANI` timer handlers (such as Tekken Tag Tournament's
        // `RSPU2DRV`) call `timrman 08h` (`GetTimerStatus`) themselves and rely
        // on bit 11 (`0x800`) remaining intact until they read it.
        b.asm.li32(reg::T0, IOP_I_STAT);
        b.asm.li32(reg::T1, !(1u32 << irq_bit));
        b.asm.sw(reg::T1, reg::T0, 0);
        let h_off = STATE_TIMR_HANDLERS + (ti as i16) * 16;
        b.asm.lw(reg::T4, reg::ZERO, h_off); // cmp_fn
        b.asm.lw(reg::A0, reg::ZERO, h_off + 4); // cmp_arg
        b.asm.lw(reg::T6, reg::ZERO, h_off + 8); // ovf_fn
        b.asm.mov(reg::S2, reg::ZERO); // handled_by_timr = 0 (fills load-delay slot)
        b.asm.or(reg::T5, reg::T4, reg::T6);
        b.asm.beq(reg::T5, reg::ZERO, try_intr);
        b.asm.nop();
        b.asm.li32(reg::T0, tmr_base);
        b.asm.lw(reg::S1, reg::T0, 4); // clears hardware CMP (bit 11) / OVF (bit 12)
        b.asm.nop();
        b.asm.beq(reg::T4, reg::ZERO, try_ovf);
        b.asm.nop();
        // If both cmp_fn and ovf_fn are set, check CMP flag (bit 11); otherwise fire cmp_fn.
        let fire_cmp = b.asm.new_label();
        b.asm.beq(reg::T6, reg::ZERO, fire_cmp);
        b.asm.nop();
        b.asm.andi(reg::T7, reg::S1, 0x0800);
        b.asm.beq(reg::T7, reg::ZERO, try_ovf);
        b.asm.nop();
        b.asm.bind(fire_cmp);
        b.asm.addiu(reg::S2, reg::ZERO, 1);
        emit_intr_depth_inc(&mut b.asm);
        b.asm.jalr(reg::RA, reg::T4);
        b.asm.nop();
        emit_intr_depth_dec(&mut b.asm);
        // If a `TIMEMANI` compare handler returns a non-zero tick count in `$v0`
        // (observed on MGS3 `tmr3` returning `0x2d000` and Shadow Hearts `tmr1`
        // returning `37000` / `count + 0x600`), reprogram hardware compare (`+8`).
        let skip_rearm_cmp = b.asm.new_label();
        b.asm.beq(reg::V0, reg::ZERO, skip_rearm_cmp);
        b.asm.nop();
        b.asm.li32(reg::T0, tmr_base);
        b.asm.sw(reg::V0, reg::T0, 8);
        b.asm.bind(skip_rearm_cmp);
        b.asm.bind(try_ovf);
        b.asm.lw(reg::T4, reg::ZERO, h_off + 8); // ovf_fn
        b.asm.lw(reg::A0, reg::ZERO, h_off + 12); // ovf_arg
        b.asm.lw(reg::T6, reg::ZERO, h_off); // cmp_fn
        b.asm.nop();
        b.asm.beq(reg::T4, reg::ZERO, try_intr);
        b.asm.nop();
        let fire_ovf = b.asm.new_label();
        b.asm.beq(reg::T6, reg::ZERO, fire_ovf);
        b.asm.nop();
        b.asm.andi(reg::T7, reg::S1, 0x1000);
        b.asm.beq(reg::T7, reg::ZERO, try_intr);
        b.asm.nop();
        b.asm.bind(fire_ovf);
        b.asm.addiu(reg::S2, reg::ZERO, 1);
        emit_intr_depth_inc(&mut b.asm);
        b.asm.jalr(reg::RA, reg::T4);
        b.asm.nop();
        emit_intr_depth_dec(&mut b.asm);
        b.asm.bind(try_intr);
        b.asm.bne(reg::S2, reg::ZERO, next_tmr);
        b.asm.nop();
        let clear_unhandled_tmr = b.asm.new_label();
        b.asm.lw(reg::T4, reg::ZERO, STATE_INTR_TABLE + (irq_bit as i16) * 8);
        b.asm.lw(reg::A0, reg::ZERO, STATE_INTR_TABLE + (irq_bit as i16) * 8 + 4);
        b.asm.nop();
        b.asm.beq(reg::T4, reg::ZERO, clear_unhandled_tmr);
        b.asm.nop();
        emit_intr_depth_inc(&mut b.asm);
        b.asm.jalr(reg::RA, reg::T4);
        b.asm.nop();
        emit_intr_depth_dec(&mut b.asm);
        b.asm.beq(reg::ZERO, reg::ZERO, next_tmr);
        b.asm.nop();
        b.asm.bind(clear_unhandled_tmr);
        b.asm.li32(reg::T0, tmr_base);
        b.asm.lw(reg::T1, reg::T0, 4); // clear unhandled CMP/OVF flag
        b.asm.nop();
        b.asm.bind(next_tmr);
    }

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
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::S4, reg::SP, 32);
    b.asm.lw(reg::RA, reg::SP, 36);
    b.asm.addiu(reg::SP, reg::SP, 48);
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
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::RA, reg::SP, 28);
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
    emit_intr_depth_inc(&mut b.asm);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    emit_intr_depth_dec(&mut b.asm);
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
    emit_intr_depth_inc(&mut b.asm);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    emit_intr_depth_dec(&mut b.asm);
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
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::RA, reg::SP, 28);
    b.asm.addiu(reg::SP, reg::SP, 32);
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
    use crate::iop_state::{
        IOP_HEAP_END, IOP_HEAP_START, IOP_RAM_SIZE, IOP_STACK_TOP, SYSMEM_TABLE_ADDR,
    };
    use crate::irx::{EXPORT_MAGIC, IMPORT_MAGIC, LoadCoreLinker, relocate_irx_elf};
    use crate::mips::Assembler;

    fn rd32(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    }

    fn wr32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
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

    /// Minimal MIPS I (R3000A) interpreter for unit-testing relocated `SYSMEM`
    /// + `THREADMAN` IRXs with strict load-delay-slot checking.
    struct IopTestVm {
        ram: Vec<u8>,
        regs: [u32; 32],
        hi: u32,
        lo: u32,
        cop0_sr: u32,
        cop0_epc: u32,
        tmr5_count: u32,
        tmr1_mode: core::cell::Cell<u32>,
        dicr_reads: u32,
        dicr2_reads: u32,
        sio2_fifo: Vec<u8>,
        sio2_out_pos: usize,
        sio2_istat: u32,
        pc: u32,
        next_pc: u32,
        load_delay: Option<(usize, u32)>,
        exports: Vec<(String, u32)>,
        linker: LoadCoreLinker,
        tick_fn: u32,
        /// Helper thread procedures installed in RAM.
        helper_addrs: Vec<u32>,
        /// Total instructions executed by `call()`.
        steps: u64,
    }

    const HALT_RA: u32 = 0x001E_FFF0;
    const SCRATCH_BASE: u32 = 0x001C_0000;

    impl IopTestVm {
        fn new() -> Self {
            let mut ram = vec![0u8; IOP_RAM_SIZE as usize];
            // Seed SYSMEM block table matching IOPBOOT.
            let st = SYSMEM_TABLE_ADDR as usize;
            wr32(&mut ram, st, 0);
            wr32(&mut ram, st + 4, IOP_HEAP_START);
            wr32(&mut ram, st + 8, 1);
            wr32(&mut ram, st + 16, IOP_HEAP_START);
            wr32(&mut ram, st + 20, IOP_HEAP_END - IOP_HEAP_START);
            wr32(&mut ram, st + 24, 0);

            let mut linker = LoadCoreLinker::default();
            let mut exports = Vec::new();
            let modules: [(&str, u32, Vec<u8>); 3] = [
                ("SYSMEM", 0x0001_0000, build_sysmem_irx()),
                ("LOADCORE", 0x0001_4000, build_loadcore_irx()),
                ("THREADMAN", 0x0001_C000, build_threadman_irx()),
            ];
            let mut entries = Vec::new();
            for (name, base, elf) in &modules {
                let rel = relocate_irx_elf(elf, *base)
                    .unwrap_or_else(|e| panic!("{name} relocate failed: {e:?}"));
                let b = *base as usize;
                ram[b..b + rel.image.len()].copy_from_slice(&rel.image);
                for exp in find_magic(&rel.image, *base, EXPORT_MAGIC) {
                    assert!(linker.register_export(&mut ram, exp));
                    exports.push((export_name(&ram, exp), exp));
                }
                for imp in find_magic(&rel.image, *base, IMPORT_MAGIC) {
                    assert!(linker.link_import(&mut ram, imp) > 0, "{name} import link failed");
                }
                entries.push((name.to_string(), rel.entry_addr));
            }

            let mut vm = Self {
                ram,
                regs: [0u32; 32],
                hi: 0,
                lo: 0,
                cop0_sr: 0,
                cop0_epc: 0,
                tmr5_count: 0,
                tmr1_mode: core::cell::Cell::new(0),
                dicr_reads: 0,
                dicr2_reads: 0,
                sio2_fifo: Vec::new(),
                sio2_out_pos: 0,
                sio2_istat: 0,
                pc: 0,
                next_pc: 0,
                load_delay: None,
                exports,
                linker,
                tick_fn: 0,
                helper_addrs: Vec::new(),
                steps: 0,
            };
            vm.regs[reg::SP as usize] = IOP_STACK_TOP;
            // Start SYSMEM and THREADMAN.
            let sysmem_entry = entries[0].1;
            vm.call(sysmem_entry, &[IOP_RAM_SIZE, 0, 0, 0]);
            let tm_entry = entries[2].1;
            assert_eq!(vm.call(tm_entry, &[0, 0, 0, 0]), 0);
            vm.tick_fn = rd32(&vm.ram, STATE_TH_TICK_FN as usize);
            assert_ne!(vm.tick_fn, 0);
            vm
        }

        fn load_irx(&mut self, base: u32, elf: &[u8]) -> u32 {
            let rel = relocate_irx_elf(elf, base).expect("IRX relocate failed");
            let b = base as usize;
            self.ram[b..b + rel.image.len()].copy_from_slice(&rel.image);
            for exp in find_magic(&rel.image, base, EXPORT_MAGIC) {
                assert!(self.linker.register_export(&mut self.ram, exp));
                self.exports.push((export_name(&self.ram, exp), exp));
            }
            for imp in find_magic(&rel.image, base, IMPORT_MAGIC) {
                assert!(self.linker.link_import(&mut self.ram, imp) > 0, "IRX import link failed");
            }
            rel.entry_addr
        }

        fn export_fn(&self, lib: &str, idx: usize) -> u32 {
            let tbl = self
                .exports
                .iter()
                .find(|(n, _)| n == lib)
                .unwrap_or_else(|| panic!("missing export table `{lib}`"))
                .1;
            rd32(&self.ram, tbl as usize + 20 + idx * 4)
        }

        fn install_code(&mut self, addr: u32, code: &[u8]) -> u32 {
            let a = addr as usize;
            self.ram[a..a + code.len()].copy_from_slice(code);
            self.helper_addrs.push(addr);
            addr
        }

        fn r32(&self, addr: u32) -> u32 {
            if addr == IOP_TMR5_COUNT {
                return self.tmr5_count;
            }
            if addr == IOP_TMR5_MODE {
                return 0x0400;
            }
            // Model IOP Timer 1 mode/status (`0xBF80_1114`): reading clears bits 11 & 12 (CMP/OVF).
            if addr == 0xBF80_1114 {
                let v = self.tmr1_mode.get();
                self.tmr1_mode.set(v & !0x1800);
                return v;
            }
            if addr == crate::iop_state::IOP_SIO2_BASE + 0x6C {
                return 0x0000_1100; // RECV1 connected
            }
            if addr == crate::iop_state::IOP_SIO2_BASE + 0x70 {
                return 0x0000_000F; // RECV2 default
            }
            if addr == crate::iop_state::IOP_SIO2_BASE + 0x74 {
                return 0x0000_0000; // RECV3
            }
            if addr == crate::iop_state::IOP_SIO2_BASE + 0x80 {
                return self.sio2_istat;
            }
            rd32(&self.ram, (addr & 0x001F_FFFF) as usize)
        }

        fn w32(&mut self, addr: u32, val: u32) {
            // Model 32-bit IOP hardware Timer 5 (`0xBF80_14A0`/`0xBF80_14A4`) separately
            // so writes never alias into `IOP_TTY_RING_ADDR` (`0x1000..0x1FFF`).
            if addr == IOP_TMR5_COUNT {
                self.tmr5_count = val;
                return;
            }
            if addr == IOP_TMR5_MODE {
                self.tmr5_count = 0;
                return;
            }
            if addr == 0xBF80_1114 {
                self.tmr1_mode.set(val);
                return;
            }
            // Model SIO2 CTRL (+0x68) and ISTAT (+0x80) for unit-testing SIO2MAN transfers.
            if addr == crate::iop_state::IOP_SIO2_BASE + 0x68 {
                if (val & 0x0C) != 0 {
                    self.sio2_fifo.clear();
                    self.sio2_out_pos = 0;
                }
                if (val & 0x01) != 0 {
                    self.sio2_out_pos = 0;
                    self.sio2_istat |= 1;
                }
                wr32(&mut self.ram, (addr & 0x001F_FFFF) as usize, val);
                return;
            }
            if addr == crate::iop_state::IOP_SIO2_BASE + 0x80 {
                self.sio2_istat &= !val;
                return;
            }
            // Model IOP DMA `DICR` (`0x1F80_10F4`) write-1-to-clear flags in bits 24..=30.
            if addr == IOP_DMA_DICR {
                let off = (addr & 0x001F_FFFF) as usize;
                let cur = rd32(&self.ram, off);
                let next_flags = (cur & 0x7F00_0000) & !(val & 0x7F00_0000);
                let next = (val & 0x00FF_7FFF) | next_flags;
                wr32(&mut self.ram, off, next);
                return;
            }
            // Model IOP DMA `DICR2` (`0x1F80_1574`) write-1-to-clear interrupt flags
            // in bits 24..=29 while preserving writable control/mask bits (`0x003F_1FFF`).
            if addr == crate::iop_state::IOP_DMA_DICR2 {
                let off = (addr & 0x001F_FFFF) as usize;
                let cur = rd32(&self.ram, off);
                let next_flags = (cur & 0x3F00_0000) & !(val & 0x3F00_0000);
                let next = (val & 0x003F_1FFF) | next_flags;
                wr32(&mut self.ram, off, next);
                return;
            }
            // Model IOP INTC `I_STAT` (`0x1F80_1070`) write-0-to-clear semantics.
            if addr == IOP_I_STAT {
                let off = (addr & 0x001F_FFFF) as usize;
                let cur = rd32(&self.ram, off);
                wr32(&mut self.ram, off, cur & val);
                return;
            }
            wr32(&mut self.ram, (addr & 0x001F_FFFF) as usize, val);
        }

        fn w8(&mut self, addr: u32, val: u8) {
            if addr == crate::iop_state::IOP_SIO2_BASE + 0x60 {
                // Echo FIFOIN byte XOR 0x5A into FIFOOUT so tests verify round-trip transfer.
                self.sio2_fifo.push(val ^ 0x5A);
                return;
            }
            if addr == crate::iop_state::IOP_CDVD_BASE + 0x01 {
                // CDVD `N_PARAM` (+0x01 write) is a separate FIFO from `N_STATUS` (+0x01 read).
                return;
            }
            self.ram[(addr & 0x001F_FFFF) as usize] = val;
        }

        fn call(&mut self, target: u32, args: &[u32; 4]) -> i32 {
            self.regs[reg::A0 as usize] = args[0];
            self.regs[reg::A1 as usize] = args[1];
            self.regs[reg::A2 as usize] = args[2];
            self.regs[reg::A3 as usize] = args[3];
            self.regs[reg::RA as usize] = HALT_RA;
            self.pc = target;
            self.next_pc = target.wrapping_add(4);
            self.load_delay = None;

            for _ in 0..2_000_000 {
                if self.pc == HALT_RA {
                    return self.regs[reg::V0 as usize] as i32;
                }
                self.step();
                self.steps += 1;
            }
            panic!("IopTestVm exceeded instruction budget at pc={:#010x}", self.pc);
        }

        fn call_export(&mut self, lib: &str, idx: usize, args: &[u32; 4]) -> i32 {
            let fn_addr = self.export_fn(lib, idx);
            self.call(fn_addr, args)
        }

        /// Runs a main test thread at priority `8` (matching `LOADFILE` `_start`
        /// thread priority in `ps2autotests`) until it finishes and returns to
        /// idle Thread 1, pumping `STATE_TH_TICK_FN` whenever Thread 1 runs.
        fn run_on_prio8_thread(&mut self, code_addr: u32, arg: u32) {
            let param_addr = SCRATCH_BASE;
            self.w32(param_addr, 0x0200_0000); // TH_C
            self.w32(param_addr + 4, 0);
            self.w32(param_addr + 8, code_addr);
            self.w32(param_addr + 12, 0x800);
            self.w32(param_addr + 16, 8);
            let tid = self.call_export("thbase", 0x04, &[param_addr, 0, 0, 0]);
            assert!(tid >= 2, "CreateThread failed: {tid}");
            let r = self.call_export("thbase", 0x06, &[tid as u32, arg, 0, 0]);
            assert_eq!(r, 0, "StartThread failed: {r}");
            // Pump idle tick until prio-8 thread reaches DORMANT (0x10).
            let tcb_status_addr = STATE_TH_TCB_TABLE as u32 + (tid as u32) * 128;
            for _ in 0..5000 {
                if self.r32(tcb_status_addr) == THS_DORMANT as u32 {
                    assert_eq!(self.call_export("thbase", 0x05, &[tid as u32, 0, 0, 0]), 0);
                    return;
                }
                self.call(self.tick_fn, &[0, 0, 0, 0]);
            }
            panic!(
                "prio-8 test thread {tid} did not complete (status={:#x})",
                self.r32(tcb_status_addr)
            );
        }

        fn step(&mut self) {
            let pc = self.pc;
            let insn = self.r32(pc);
            let op = insn >> 26;
            let rs = ((insn >> 21) & 31) as usize;
            let rt = ((insn >> 16) & 31) as usize;
            let rd = ((insn >> 11) & 31) as usize;
            let sa = (insn >> 6) & 31;
            let funct = insn & 0x3F;
            let imm = insn & 0xFFFF;
            let simm = (imm as i16 as i32) as u32;

            // Strict R3000A load-delay-slot verifier: panic if this instruction
            // reads a register whose load has not yet completed!
            let pending = self.load_delay;
            let check_read = |reg_idx: usize| {
                if let Some((ld_reg, _)) = pending {
                    assert!(
                        ld_reg == 0 || reg_idx != ld_reg,
                        "R3000A load-delay hazard at pc={pc:#010x} insn={insn:#010x}: read r{reg_idx}"
                    );
                }
            };

            let mut next_next_pc = self.next_pc.wrapping_add(4);
            let mut write_reg: Option<(usize, u32)> = None;
            let mut next_load: Option<(usize, u32)> = None;

            match op {
                0x00 => match funct {
                    0x00 => {
                        if insn != 0 {
                            check_read(rt);
                            write_reg = Some((rd, self.regs[rt] << sa));
                        }
                    }
                    0x02 => {
                        check_read(rt);
                        write_reg = Some((rd, self.regs[rt] >> sa));
                    }
                    0x03 => {
                        check_read(rt);
                        write_reg = Some((rd, ((self.regs[rt] as i32) >> sa) as u32));
                    }
                    0x04 => {
                        check_read(rs);
                        check_read(rt);
                        write_reg = Some((rd, self.regs[rt] << (self.regs[rs] & 31)));
                    }
                    0x06 => {
                        check_read(rs);
                        check_read(rt);
                        write_reg = Some((rd, self.regs[rt] >> (self.regs[rs] & 31)));
                    }
                    0x07 => {
                        check_read(rs);
                        check_read(rt);
                        write_reg =
                            Some((rd, ((self.regs[rt] as i32) >> (self.regs[rs] & 31)) as u32));
                    }
                    0x08 => {
                        check_read(rs);
                        next_next_pc = self.regs[rs];
                    }
                    0x09 => {
                        check_read(rs);
                        let target = self.regs[rs];
                        write_reg = Some((rd, pc.wrapping_add(8)));
                        next_next_pc = target;
                    }
                    0x10 => {
                        write_reg = Some((rd, self.hi));
                    }
                    0x11 => {
                        check_read(rs);
                        self.hi = self.regs[rs];
                    }
                    0x12 => {
                        write_reg = Some((rd, self.lo));
                    }
                    0x13 => {
                        check_read(rs);
                        self.lo = self.regs[rs];
                    }
                    0x21 => {
                        check_read(rs);
                        check_read(rt);
                        write_reg = Some((rd, self.regs[rs].wrapping_add(self.regs[rt])));
                    }
                    0x23 => {
                        check_read(rs);
                        check_read(rt);
                        write_reg = Some((rd, self.regs[rs].wrapping_sub(self.regs[rt])));
                    }
                    0x24 => {
                        check_read(rs);
                        check_read(rt);
                        write_reg = Some((rd, self.regs[rs] & self.regs[rt]));
                    }
                    0x25 => {
                        check_read(rs);
                        check_read(rt);
                        write_reg = Some((rd, self.regs[rs] | self.regs[rt]));
                    }
                    0x26 => {
                        check_read(rs);
                        check_read(rt);
                        write_reg = Some((rd, self.regs[rs] ^ self.regs[rt]));
                    }
                    0x27 => {
                        check_read(rs);
                        check_read(rt);
                        write_reg = Some((rd, !(self.regs[rs] | self.regs[rt])));
                    }
                    0x2A => {
                        check_read(rs);
                        check_read(rt);
                        write_reg =
                            Some((rd, u32::from((self.regs[rs] as i32) < (self.regs[rt] as i32))));
                    }
                    0x2B => {
                        check_read(rs);
                        check_read(rt);
                        write_reg = Some((rd, u32::from(self.regs[rs] < self.regs[rt])));
                    }
                    _ => panic!("unsupported SPECIAL funct {funct:#x} at pc={pc:#010x}"),
                },
                0x01 => {
                    check_read(rs);
                    let take = match rt {
                        0x00 => (self.regs[rs] as i32) < 0,
                        0x01 => (self.regs[rs] as i32) >= 0,
                        0x11 => {
                            write_reg = Some((reg::RA as usize, pc.wrapping_add(8)));
                            (self.regs[rs] as i32) >= 0
                        }
                        _ => panic!("unsupported REGIMM rt={rt:#x} at pc={pc:#010x}"),
                    };
                    if take {
                        next_next_pc = self.next_pc.wrapping_add(simm << 2);
                    }
                }
                0x02 => {
                    next_next_pc = (self.next_pc & 0xF000_0000) | ((insn & 0x03FF_FFFF) << 2);
                }
                0x03 => {
                    write_reg = Some((reg::RA as usize, pc.wrapping_add(8)));
                    next_next_pc = (self.next_pc & 0xF000_0000) | ((insn & 0x03FF_FFFF) << 2);
                }
                0x04 => {
                    check_read(rs);
                    check_read(rt);
                    if self.regs[rs] == self.regs[rt] {
                        next_next_pc = self.next_pc.wrapping_add(simm << 2);
                    }
                }
                0x05 => {
                    check_read(rs);
                    check_read(rt);
                    if self.regs[rs] != self.regs[rt] {
                        next_next_pc = self.next_pc.wrapping_add(simm << 2);
                    }
                }
                0x06 => {
                    check_read(rs);
                    if (self.regs[rs] as i32) <= 0 {
                        next_next_pc = self.next_pc.wrapping_add(simm << 2);
                    }
                }
                0x07 => {
                    check_read(rs);
                    if (self.regs[rs] as i32) > 0 {
                        next_next_pc = self.next_pc.wrapping_add(simm << 2);
                    }
                }
                0x09 => {
                    check_read(rs);
                    write_reg = Some((rt, self.regs[rs].wrapping_add(simm)));
                }
                0x0A => {
                    check_read(rs);
                    write_reg = Some((rt, u32::from((self.regs[rs] as i32) < (simm as i32))));
                }
                0x0B => {
                    check_read(rs);
                    write_reg = Some((rt, u32::from(self.regs[rs] < simm)));
                }
                0x0C => {
                    check_read(rs);
                    write_reg = Some((rt, self.regs[rs] & imm));
                }
                0x0D => {
                    check_read(rs);
                    write_reg = Some((rt, self.regs[rs] | imm));
                }
                0x0E => {
                    check_read(rs);
                    write_reg = Some((rt, self.regs[rs] ^ imm));
                }
                0x0F => {
                    write_reg = Some((rt, imm << 16));
                }
                0x10 => match rs {
                    0x00 => {
                        let val = match rd {
                            12 => self.cop0_sr,
                            14 => self.cop0_epc,
                            _ => 0,
                        };
                        next_load = Some((rt, val));
                    }
                    0x04 => {
                        check_read(rt);
                        match rd {
                            12 => self.cop0_sr = self.regs[rt],
                            14 => self.cop0_epc = self.regs[rt],
                            _ => {}
                        }
                    }
                    0x10 if funct == 0x10 => {
                        let sr = self.cop0_sr;
                        self.cop0_sr = (sr & !0x000F) | ((sr & 0x003C) >> 2);
                    }
                    _ => panic!("unsupported COP0 insn={insn:#010x} at pc={pc:#010x}"),
                },
                0x20 => {
                    check_read(rs);
                    let addr = self.regs[rs].wrapping_add(simm) & 0x001F_FFFF;
                    next_load = Some((rt, self.ram[addr as usize] as i8 as i32 as u32));
                }
                0x21 => {
                    check_read(rs);
                    let addr = (self.regs[rs].wrapping_add(simm) & 0x001F_FFFF) as usize;
                    let v = i16::from_le_bytes([self.ram[addr], self.ram[addr + 1]]);
                    next_load = Some((rt, v as i32 as u32));
                }
                0x23 => {
                    check_read(rs);
                    let addr = self.regs[rs].wrapping_add(simm);
                    assert_eq!(addr & 3, 0, "unaligned lw {addr:#010x} at pc={pc:#010x}");
                    if addr == IOP_DMA_DICR {
                        self.dicr_reads += 1;
                    } else if addr == IOP_DMA_DICR2 {
                        self.dicr2_reads += 1;
                    }
                    next_load = Some((rt, self.r32(addr)));
                }
                0x24 => {
                    check_read(rs);
                    let raw = self.regs[rs].wrapping_add(simm);
                    if raw == crate::iop_state::IOP_SIO2_BASE + 0x64 {
                        let b = self.sio2_fifo.get(self.sio2_out_pos).copied().unwrap_or(0);
                        self.sio2_out_pos += 1;
                        next_load = Some((rt, u32::from(b)));
                    } else {
                        let addr = raw & 0x001F_FFFF;
                        next_load = Some((rt, u32::from(self.ram[addr as usize])));
                    }
                }
                0x25 => {
                    check_read(rs);
                    let addr = (self.regs[rs].wrapping_add(simm) & 0x001F_FFFF) as usize;
                    let v = u16::from_le_bytes([self.ram[addr], self.ram[addr + 1]]);
                    next_load = Some((rt, u32::from(v)));
                }
                0x28 => {
                    check_read(rs);
                    check_read(rt);
                    let addr = self.regs[rs].wrapping_add(simm);
                    self.w8(addr, self.regs[rt] as u8);
                }
                0x29 => {
                    check_read(rs);
                    check_read(rt);
                    let addr = (self.regs[rs].wrapping_add(simm) & 0x001F_FFFF) as usize;
                    self.ram[addr..addr + 2].copy_from_slice(&(self.regs[rt] as u16).to_le_bytes());
                }
                0x2B => {
                    check_read(rs);
                    check_read(rt);
                    let addr = self.regs[rs].wrapping_add(simm);
                    assert_eq!(addr & 3, 0, "unaligned sw {addr:#010x} at pc={pc:#010x}");
                    self.w32(addr, self.regs[rt]);
                }
                _ => panic!("unsupported opcode {op:#x} insn={insn:#010x} at pc={pc:#010x}"),
            }

            // Complete previous load-delay slot unless overwritten by current insn.
            if let Some((ld_reg, ld_val)) = pending
                && ld_reg != 0
            {
                self.regs[ld_reg] = ld_val;
            }
            if let Some((wr_reg, wr_val)) = write_reg
                && wr_reg != 0
            {
                self.regs[wr_reg] = wr_val;
            }
            self.regs[0] = 0;
            self.load_delay = next_load;
            self.pc = self.next_pc;
            self.next_pc = next_next_pc;
        }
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
            ("VBLANK", 0x0002_6000, build_vblank_irx()),
            ("SIFMAN", 0x0002_A000, build_sifman_irx()),
        ];

        for (name, base, elf) in &modules {
            let rel = relocate_irx_elf(elf, *base)
                .unwrap_or_else(|e| panic!("{name} failed to relocate: {e:?}"));
            assert!(!rel.image.is_empty());
            if *name == "THREADMAN" {
                assert!(
                    rel.image.len() < 0xA000,
                    "THREADMAN image unexpectedly large: {} bytes",
                    rel.image.len()
                );
            }
            let b = *base as usize;
            ram[b..b + rel.image.len()].copy_from_slice(&rel.image);
            for exp in find_magic(&rel.image, *base, EXPORT_MAGIC) {
                assert!(linker.register_export(&mut ram, exp), "{name} export failed");
            }
            for imp in find_magic(&rel.image, *base, IMPORT_MAGIC) {
                assert!(linker.link_import(&mut ram, imp) > 0, "{name} import failed");
            }
        }

        // Verify SIFCMD links loadcore(1) + sifman(3) + thbase(2) + thsemap(4) = 10 stubs.
        let sifcmd = relocate_irx_elf(&build_sifcmd_irx(), 0x0003_0000).expect("SIFCMD relocates");
        ram[0x0003_0000..0x0003_0000 + sifcmd.image.len()].copy_from_slice(&sifcmd.image);
        let sc_imps = find_magic(&sifcmd.image, sifcmd.load_base, IMPORT_MAGIC);
        let patched: usize = sc_imps.into_iter().map(|i| linker.link_import(&mut ram, i)).sum();
        assert_eq!(
            patched, 10,
            "SIFCMD must link loadcore(1) + sifman(3) + thbase(2) + thsemap(4)"
        );

        // Verify export table versions and required slots across all 6 THREADMAN tables.
        let find_exp = |target: &str| -> u32 {
            *linker
                .exports
                .iter()
                .find(|&&e| export_name(&ram, e) == target)
                .unwrap_or_else(|| panic!("missing export `{target}`"))
        };

        let check_slots = |name: &str, ver: u32, slots: &[usize]| {
            let tbl = find_exp(name);
            assert_eq!(rd32(&ram, tbl as usize + 8) & 0xFFFF, ver, "{name} version");
            let unimpl = rd32(&ram, tbl as usize + 20 + 4);
            for &slot in slots {
                assert_ne!(
                    rd32(&ram, tbl as usize + 20 + slot * 4),
                    unimpl,
                    "{name} slot {slot:#x}"
                );
            }
        };

        let lc = find_exp("loadcore");
        assert_eq!(rd32(&ram, lc as usize + 8) & 0xFFFF, 0x0103);

        check_slots(
            "intrman",
            0x0102,
            &[
                0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0E, 0x0F, 0x10, 0x11, 0x12, 0x17, 0x18,
                0x19,
            ],
        );
        check_slots(
            "timrman",
            0x0103,
            &[
                0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10,
                0x14, 0x15, 0x16, 0x17, 0x18,
            ],
        );
        check_slots(
            "thbase",
            0x0102,
            &[
                0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0E, 0x0F, 0x10, 0x11, 0x12,
                0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x21, 0x22, 0x23, 0x24,
                0x25, 0x26, 0x27, 0x28, 0x29,
            ],
        );
        check_slots("thsemap", 0x0101, &[0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0B, 0x0C]);
        check_slots(
            "thevent",
            0x0101,
            &[0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0D, 0x0E],
        );
        check_slots("thmsgbx", 0x0101, &[0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0B, 0x0C]);
        check_slots("thvpool", 0x0101, &[0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0B, 0x0C]);
        check_slots("thfpool", 0x0101, &[0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0B, 0x0C]);
        check_slots("vblank", 0x0101, &[0x00, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09]);
    }

    #[test]
    fn threadman_thbase_matches_ps2autotests_create_delete_stat_cancelwakeup_releasewait() {
        let mut vm = IopTestVm::new();
        let param = SCRATCH_BASE + 0x100;
        let info = SCRATCH_BASE + 0x200;

        // Install a tiny null thread proc (`jr $ra; nop`) at 0x001D_0000.
        let mut a = Assembler::new(0x001D_0000);
        a.jr(reg::RA);
        a.nop();
        let null_proc = vm.install_code(0x001D_0000, &a.finish());

        // 1. CreateThread validation matching `tests/kernel/iop/thread/create.expected`.
        let try_create =
            |vm: &mut IopTestVm, attr: u32, opt: u32, entry: u32, stk: u32, prio: u32| {
                vm.w32(param, attr);
                vm.w32(param + 4, opt);
                vm.w32(param + 8, entry);
                vm.w32(param + 12, stk);
                vm.w32(param + 16, prio);
                vm.call_export("thbase", 0x04, &[param, 0, 0, 0])
            };

        let tid = try_create(&mut vm, 0x0200_0000, 0x0123_4567, null_proc, 0x800, 10);
        assert!(tid >= 2);
        assert_eq!(vm.call_export("thbase", 0x16, &[tid as u32, info, 0, 0]), 0);
        assert_eq!(vm.r32(info), 0x0200_0000); // attr
        assert_eq!(vm.r32(info + 0x04), 0x0123_4567); // option
        assert_eq!(vm.r32(info + 0x08), 0x10); // THS_DORMANT
        assert_eq!(vm.r32(info + 0x0C), null_proc); // entry
        assert_eq!(vm.r32(info + 0x14), 0x800); // stackSize
        assert_eq!(vm.r32(info + 0x1C), 10); // initPriority
        assert_eq!(vm.r32(info + 0x20), 0); // currentPriority is 0 before StartThread!
        assert_eq!(vm.call_export("thbase", 0x05, &[tid as u32, 0, 0, 0]), 0);

        assert_eq!(try_create(&mut vm, 0, 0, null_proc, !0u32, 10), -400);
        assert_eq!(try_create(&mut vm, 0, 0, null_proc, 300, 10), -404);
        assert_eq!(try_create(&mut vm, !0u32, 0, null_proc, 0x800, 10), -401);
        assert_eq!(try_create(&mut vm, 0x0010_0000, 0, null_proc, 0x800, 10), -401);
        assert_eq!(try_create(&mut vm, 0x0020_0000, 0, null_proc, 0x800, 10), -401);
        let t_umode = try_create(&mut vm, 0x0300_0008, 0, null_proc, 0x800, 10);
        assert!(t_umode >= 2);
        assert_eq!(vm.call_export("thbase", 0x05, &[t_umode as u32, 0, 0, 0]), 0);
        let t_null = try_create(&mut vm, 0, 0, 0, 0x800, 10);
        assert!(t_null >= 2);
        assert_eq!(vm.call_export("thbase", 0x05, &[t_null as u32, 0, 0, 0]), 0);
        assert_eq!(try_create(&mut vm, 0, 0, 3, 0x800, 10), -402);
        let t_neg4 = try_create(&mut vm, 0, 0, !3u32, 0x800, 10);
        assert!(t_neg4 >= 2);
        assert_eq!(vm.call_export("thbase", 0x05, &[t_neg4 as u32, 0, 0, 0]), 0);
        assert_eq!(try_create(&mut vm, 0, 0, null_proc, 0x800, 0), -403);
        assert_eq!(try_create(&mut vm, 0, 0, null_proc, 0x800, 127), -403);

        // 2. DeleteThread & ReleaseWaitThread self/invalid/state error codes.
        assert_eq!(vm.call_export("thbase", 0x05, &[0, 0, 0, 0]), -406); // TH_SELF
        let cur = vm.call_export("thbase", 0x14, &[0, 0, 0, 0]) as u32;
        assert_eq!(vm.call_export("thbase", 0x05, &[cur, 0, 0, 0]), -414); // current tid
        assert_eq!(vm.call_export("thbase", 0x05, &[!0u32, 0, 0, 0]), -407);
        assert_eq!(vm.call_export("thbase", 0x12, &[0, 0, 0, 0]), -406); // ReleaseWait(TH_SELF)
        assert_eq!(vm.call_export("thbase", 0x12, &[cur, 0, 0, 0]), -406); // ReleaseWait(cur)
        assert_eq!(vm.call_export("thbase", 0x12, &[!0u32, 0, 0, 0]), -407);
        assert_eq!(vm.call_export("thbase", 0x16, &[!0u32, info, 0, 0]), -407);

        let dorm = try_create(&mut vm, 0x0200_0000, 0, null_proc, 0x800, 20);
        assert_eq!(vm.call_export("thbase", 0x12, &[dorm as u32, 0, 0, 0]), -416); // dormant
        assert_eq!(vm.call_export("thbase", 0x05, &[dorm as u32, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("thbase", 0x05, &[dorm as u32, 0, 0, 0]), -407); // deleted
        assert_eq!(vm.call_export("thbase", 0x1B, &[dorm as u32, 0, 0, 0]), -407); // cancel deleted

        // 3. Test SleepThread / DelayThread / WaitSema / WaitEventFlag / ReceiveMbx /
        //    AllocateVpl / AllocateFpl waitType (1..=7) and ReleaseWaitThread -> -418
        //    from a priority-8 main thread!
        let fn_sleep = vm.export_fn("thbase", 0x18);
        let fn_delay = vm.export_fn("thbase", 0x21);
        let fn_wait_sema = vm.export_fn("thsemap", 0x08);
        let fn_wait_evf = vm.export_fn("thevent", 0x0A);
        let fn_recv_mbx = vm.export_fn("thmsgbx", 0x08);
        let fn_alloc_vpl = vm.export_fn("thvpool", 0x06);
        let fn_alloc_fpl = vm.export_fn("thfpool", 0x06);

        // Create blocked sync objects: sema(init=0,max=1), evf(bits=0), mbx, full vpl, full fpl.
        vm.w32(param, 0);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, 0);
        vm.w32(param + 12, 1);
        let sid = vm.call_export("thsemap", 0x04, &[param, 0, 0, 0]) as u32;
        vm.w32(param, 0);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, 0);
        let efid = vm.call_export("thevent", 0x04, &[param, 0, 0, 0]) as u32;
        vm.w32(param, 0);
        vm.w32(param + 4, 0);
        let mbxid = vm.call_export("thmsgbx", 0x04, &[param, 0, 0, 0]) as u32;
        vm.w32(param, 0);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, 0x100);
        let vplid = vm.call_export("thvpool", 0x04, &[param, 0, 0, 0]) as u32;
        // Exhaust vpl so AllocateVpl(vplid, 0x80) blocks.
        assert!(vm.call_export("thvpool", 0x07, &[vplid, 0xA0, 0, 0]) > 0);
        vm.w32(param, 0);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, 16);
        vm.w32(param + 12, 1);
        let fplid = vm.call_export("thfpool", 0x04, &[param, 0, 0, 0]) as u32;
        assert!(vm.call_export("thfpool", 0x07, &[fplid, 0, 0, 0]) > 0);

        // Build 7 tiny waiter procs storing wait return value into `*(s32*)$a0`.
        let emit_waiter = |vm: &mut IopTestVm, base: u32, setup: &dyn Fn(&mut Assembler)| -> u32 {
            let mut w = Assembler::new(base);
            w.addiu(reg::SP, reg::SP, -16);
            w.sw(reg::S0, reg::SP, 0);
            w.sw(reg::RA, reg::SP, 4);
            w.mov(reg::S0, reg::A0);
            setup(&mut w);
            w.sw(reg::V0, reg::S0, 0);
            w.lw(reg::S0, reg::SP, 0);
            w.lw(reg::RA, reg::SP, 4);
            w.addiu(reg::SP, reg::SP, 16);
            w.jr(reg::RA);
            w.nop();
            vm.install_code(base, &w.finish())
        };

        let p_sleep = emit_waiter(&mut vm, 0x001D_0100, &|w| {
            w.jal_abs(fn_sleep);
            w.nop();
        });
        let p_delay = emit_waiter(&mut vm, 0x001D_0180, &|w| {
            w.addiu(reg::A0, reg::ZERO, -1);
            w.jal_abs(fn_delay);
            w.nop();
        });
        let p_sema = emit_waiter(&mut vm, 0x001D_0200, &|w| {
            w.li32(reg::A0, sid);
            w.jal_abs(fn_wait_sema);
            w.nop();
        });
        let p_evf = emit_waiter(&mut vm, 0x001D_0280, &|w| {
            w.li32(reg::A0, efid);
            w.addiu(reg::A1, reg::ZERO, -1);
            w.addiu(reg::A2, reg::ZERO, 0x10);
            w.mov(reg::A3, reg::ZERO);
            w.jal_abs(fn_wait_evf);
            w.nop();
        });
        let p_mbx = emit_waiter(&mut vm, 0x001D_0300, &|w| {
            w.mov(reg::A0, reg::ZERO);
            w.li32(reg::A1, mbxid);
            w.jal_abs(fn_recv_mbx);
            w.nop();
        });
        let p_vpl = emit_waiter(&mut vm, 0x001D_0380, &|w| {
            w.li32(reg::A0, vplid);
            w.addiu(reg::A1, reg::ZERO, 0x80);
            w.jal_abs(fn_alloc_vpl);
            w.nop();
        });
        let p_fpl = emit_waiter(&mut vm, 0x001D_0400, &|w| {
            w.li32(reg::A0, fplid);
            w.jal_abs(fn_alloc_fpl);
            w.nop();
        });

        let wait_cases: [(u32, u32); 7] = [
            (p_sleep, 1),
            (p_delay, 2),
            (p_sema, 3),
            (p_evf, 4),
            (p_mbx, 5),
            (p_vpl, 6),
            (p_fpl, 7),
        ];
        let res_slot = SCRATCH_BASE + 0x300;
        for (proc_addr, expected_wtype) in wait_cases {
            vm.w32(res_slot, 0);
            let wt = try_create(&mut vm, 0x0200_0000, 0, proc_addr, 0x800, 7);
            assert!(wt >= 2);
            assert_eq!(vm.call_export("thbase", 0x06, &[wt as u32, res_slot, 0, 0]), 0);
            // Thread ran immediately (prio 7 < 126) and blocked!
            assert_eq!(vm.call_export("thbase", 0x16, &[wt as u32, info, 0, 0]), 0);
            assert_eq!(vm.r32(info + 0x08), 0x04); // THS_WAIT
            assert_eq!(vm.r32(info + 0x24), expected_wtype);
            assert_eq!(vm.call_export("thbase", 0x05, &[wt as u32, 0, 0, 0]), -414); // waiting
            assert_eq!(vm.call_export("thbase", 0x12, &[wt as u32, 0, 0, 0]), 0); // ReleaseWait
            assert_eq!(vm.r32(res_slot) as i32, -418); // KE_RELEASE_WAIT
            assert_eq!(vm.call_export("thbase", 0x05, &[wt as u32, 0, 0, 0]), 0);
        }

        // Verify wait counts were decremented back to 0 on all 5 sync objects!
        assert_eq!(vm.call_export("thsemap", 0x0B, &[sid, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 0x14), 0);
        assert_eq!(vm.call_export("thevent", 0x0D, &[efid, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 0x10), 0);
        assert_eq!(vm.call_export("thmsgbx", 0x0B, &[mbxid, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 0x08), 0);
        assert_eq!(vm.call_export("thvpool", 0x0B, &[vplid, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 0x10), 0);
        assert_eq!(vm.call_export("thfpool", 0x0B, &[fplid, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 0x14), 0);

        // 4. CancelWakeupThread self & other thread (4 wakeups -> 4, then 0).
        let fn_cancel_wake = vm.export_fn("thbase", 0x1B);
        let cancel_res = SCRATCH_BASE + 0x320;
        let mut cw = Assembler::new(0x001D_0500);
        cw.addiu(reg::SP, reg::SP, -16);
        cw.sw(reg::RA, reg::SP, 0);
        cw.mov(reg::A0, reg::ZERO); // TH_SELF
        cw.jal_abs(fn_cancel_wake);
        cw.nop();
        cw.li32(reg::T0, cancel_res);
        cw.sw(reg::V0, reg::T0, 0);
        cw.mov(reg::A0, reg::ZERO);
        cw.jal_abs(fn_cancel_wake);
        cw.nop();
        cw.li32(reg::T0, cancel_res);
        cw.sw(reg::V0, reg::T0, 4);
        cw.lw(reg::RA, reg::SP, 0);
        cw.addiu(reg::SP, reg::SP, 16);
        cw.jr(reg::RA);
        cw.nop();
        let p_cancel = vm.install_code(0x001D_0500, &cw.finish());

        // Driver runs at prio 8: creates prio-64 thread, starts, wakes x4, DelayThread(100).
        let fn_create = vm.export_fn("thbase", 0x04);
        let fn_start = vm.export_fn("thbase", 0x06);
        let fn_wake = vm.export_fn("thbase", 0x19);
        let fn_del = vm.export_fn("thbase", 0x05);
        vm.w32(param, 0x0200_0000);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, p_cancel);
        vm.w32(param + 12, 0x800);
        vm.w32(param + 16, 64);
        let mut drv = Assembler::new(0x001D_0600);
        drv.addiu(reg::SP, reg::SP, -16);
        drv.sw(reg::S0, reg::SP, 0);
        drv.sw(reg::RA, reg::SP, 4);
        drv.li32(reg::A0, param);
        drv.jal_abs(fn_create);
        drv.nop();
        drv.mov(reg::S0, reg::V0);
        drv.mov(reg::A0, reg::S0);
        drv.mov(reg::A1, reg::ZERO);
        drv.jal_abs(fn_start);
        drv.nop();
        for _ in 0..4 {
            drv.mov(reg::A0, reg::S0);
            drv.jal_abs(fn_wake);
            drv.nop();
        }
        drv.addiu(reg::A0, reg::ZERO, 100);
        drv.jal_abs(fn_delay);
        drv.nop();
        drv.mov(reg::A0, reg::S0);
        drv.jal_abs(fn_del);
        drv.nop();
        drv.lw(reg::S0, reg::SP, 0);
        drv.lw(reg::RA, reg::SP, 4);
        drv.addiu(reg::SP, reg::SP, 16);
        drv.jr(reg::RA);
        drv.nop();
        let p_drv = vm.install_code(0x001D_0600, &drv.finish());
        vm.run_on_prio8_thread(p_drv, 0);
        assert_eq!(vm.r32(cancel_res), 4);
        assert_eq!(vm.r32(cancel_res + 4), 0);
    }

    #[test]
    fn threadman_thevent_matches_ps2autotests_poll_wait_set_clear_and_delete() {
        let mut vm = IopTestVm::new();
        let param = SCRATCH_BASE + 0x100;
        let res_ptr = SCRATCH_BASE + 0x140;
        let info = SCRATCH_BASE + 0x180;

        let create_ef = |vm: &mut IopTestVm, attr: u32, opt: u32, bits: u32| -> i32 {
            vm.w32(param, attr);
            vm.w32(param + 4, opt);
            vm.w32(param + 8, bits);
            vm.call_export("thevent", 0x04, &[param, 0, 0, 0])
        };

        // Match success & failure (`eventflag/poll.expected`).
        let ef = create_ef(&mut vm, 0, 0, 0xF) as u32;
        vm.w32(res_ptr, 0xCCCC);
        assert_eq!(vm.call_export("thevent", 0x0B, &[ef, 0x1, 1, res_ptr]), 0); // WEF_OR
        assert_eq!(vm.r32(res_ptr), 0xF);
        assert_eq!(vm.call_export("thevent", 0x0B, &[ef, 0xF, 0, res_ptr]), 0); // WEF_AND
        assert_eq!(vm.r32(res_ptr), 0xF);
        vm.w32(res_ptr, 0xCCCC);
        assert_eq!(vm.call_export("thevent", 0x0B, &[ef, 0x10, 1, res_ptr]), -421);
        assert_eq!(vm.r32(res_ptr), 0xCCCC);
        assert_eq!(vm.call_export("thevent", 0x0B, &[ef, 0x1F, 0, res_ptr]), -421);
        assert_eq!(vm.r32(res_ptr), 0xCCCC);
        // Zero pattern -> -423, NULL res_ptr -> 0, invalid id 0 -> -409.
        assert_eq!(vm.call_export("thevent", 0x0B, &[ef, 0, 0, res_ptr]), -423);
        assert_eq!(vm.r32(res_ptr), 0xCCCC);
        assert_eq!(vm.call_export("thevent", 0x0B, &[ef, 1, 0, 0]), 0);
        assert_eq!(vm.call_export("thevent", 0x0B, &[0, !0u32, 0, 0]), -409);
        assert_eq!(vm.call_export("thevent", 0x05, &[ef, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("thevent", 0x05, &[ef, 0, 0, 0]), -409);

        // WEF_CLEAR clears all bits after saving pre-clear pattern.
        let ef_clr = create_ef(&mut vm, 0, 0, 0x3333) as u32;
        vm.w32(res_ptr, 0xCCCC);
        assert_eq!(vm.call_export("thevent", 0x0B, &[ef_clr, 0x3, 0x11, res_ptr]), 0);
        assert_eq!(vm.r32(res_ptr), 0x3333);
        vm.w32(res_ptr, 0xCCCC);
        assert_eq!(vm.call_export("thevent", 0x0B, &[ef_clr, 0x30, 1, res_ptr]), -421);
        assert_eq!(vm.r32(res_ptr), 0xCCCC);
        // SetEventFlag + ClearEventFlag + ReferEventFlagStatus.
        assert_eq!(vm.call_export("thevent", 0x06, &[ef_clr, 0x00FF, 0, 0]), 0);
        assert_eq!(vm.call_export("thevent", 0x08, &[ef_clr, 0x000F, 0, 0]), 0);
        assert_eq!(vm.call_export("thevent", 0x0D, &[ef_clr, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 0x08), 0x3333); // initBits
        assert_eq!(vm.r32(info + 0x0C), 0x000F); // currBits
        assert_eq!(vm.call_export("thevent", 0x05, &[ef_clr, 0, 0, 0]), 0);

        // Busy EA_SINGLE -> -422 on PollEventFlag, and DeleteEventFlag wakes waiter with -425.
        let ef_busy = create_ef(&mut vm, 0, 0, 0) as u32;
        let fn_wait_evf = vm.export_fn("thevent", 0x0A);
        let wait_out = SCRATCH_BASE + 0x200;
        let mut w = Assembler::new(0x001D_1000);
        w.addiu(reg::SP, reg::SP, -16);
        w.sw(reg::S0, reg::SP, 0);
        w.sw(reg::RA, reg::SP, 4);
        w.mov(reg::S0, reg::A0); // wait_out
        w.li32(reg::A0, ef_busy);
        w.addiu(reg::A1, reg::ZERO, -1);
        w.addiu(reg::A2, reg::ZERO, 0x11); // WEF_OR | WEF_CLEAR
        w.mov(reg::A3, reg::ZERO);
        w.jal_abs(fn_wait_evf);
        w.nop();
        w.sw(reg::V0, reg::S0, 0);
        w.lw(reg::S0, reg::SP, 0);
        w.lw(reg::RA, reg::SP, 4);
        w.addiu(reg::SP, reg::SP, 16);
        w.jr(reg::RA);
        w.nop();
        let p_wait = vm.install_code(0x001D_1000, &w.finish());

        vm.w32(param, 0x0200_0000);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, p_wait);
        vm.w32(param + 12, 0x800);
        vm.w32(param + 16, 10);
        let wt = vm.call_export("thbase", 0x04, &[param, 0, 0, 0]) as u32;
        assert_eq!(vm.call_export("thbase", 0x06, &[wt, wait_out, 0, 0]), 0);
        vm.w32(res_ptr, 0xCCCC);
        assert_eq!(vm.call_export("thevent", 0x0B, &[ef_busy, 0x33, 0, res_ptr]), -422);
        assert_eq!(vm.r32(res_ptr), 0xCCCC);
        assert_eq!(vm.call_export("thevent", 0x05, &[ef_busy, 0, 0, 0]), 0);
        assert_eq!(vm.r32(wait_out) as i32, -425); // KE_WAIT_DELETE
        assert_eq!(vm.call_export("thbase", 0x05, &[wt, 0, 0, 0]), 0);

        // EA_MULTI wakes multiple matching waiters on SetEventFlag.
        let ef_multi = create_ef(&mut vm, 2, 0, 0) as u32;
        let out1 = SCRATCH_BASE + 0x220;
        let out2 = SCRATCH_BASE + 0x224;
        let mut wm = Assembler::new(0x001D_1100);
        wm.addiu(reg::SP, reg::SP, -16);
        wm.sw(reg::S0, reg::SP, 0);
        wm.sw(reg::RA, reg::SP, 4);
        wm.mov(reg::S0, reg::A0);
        wm.li32(reg::A0, ef_multi);
        wm.addiu(reg::A1, reg::ZERO, 0x5);
        wm.mov(reg::A2, reg::ZERO); // WEF_AND (no clear)
        wm.mov(reg::A3, reg::S0);
        wm.jal_abs(fn_wait_evf);
        wm.nop();
        wm.lw(reg::S0, reg::SP, 0);
        wm.lw(reg::RA, reg::SP, 4);
        wm.addiu(reg::SP, reg::SP, 16);
        wm.jr(reg::RA);
        wm.nop();
        let p_wm = vm.install_code(0x001D_1100, &wm.finish());
        vm.w32(param, 0x0200_0000);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, p_wm);
        vm.w32(param + 12, 0x800);
        vm.w32(param + 16, 10);
        let t1 = vm.call_export("thbase", 0x04, &[param, 0, 0, 0]) as u32;
        let t2 = vm.call_export("thbase", 0x04, &[param, 0, 0, 0]) as u32;
        assert_eq!(vm.call_export("thbase", 0x06, &[t1, out1, 0, 0]), 0);
        assert_eq!(vm.call_export("thbase", 0x06, &[t2, out2, 0, 0]), 0);
        assert_eq!(vm.call_export("thevent", 0x0D, &[ef_multi, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 0x10), 2);
        assert_eq!(vm.call_export("thevent", 0x06, &[ef_multi, 0x7, 0, 0]), 0);
        assert_eq!(vm.r32(out1), 0x7);
        assert_eq!(vm.r32(out2), 0x7);
        assert_eq!(vm.call_export("thbase", 0x05, &[t1, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("thbase", 0x05, &[t2, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("thevent", 0x05, &[ef_multi, 0, 0, 0]), 0);
    }

    #[test]
    fn threadman_thmsgbx_matches_ps2autotests_send_receive_poll_and_delete() {
        let mut vm = IopTestVm::new();
        let param = SCRATCH_BASE + 0x100;
        let info = SCRATCH_BASE + 0x140;
        let msg_out = SCRATCH_BASE + 0x180;
        let msgs = SCRATCH_BASE + 0x200; // 3 x 12-byte MSG structs { next(+0), u8 prio(+4), payload(+8) }

        // 1. FIFO message queuing & PollMbx (`messagebox/poll.expected`, `send.expected`).
        vm.w32(param, 0); // MBA_THFIFO | MBA_MSFIFO
        vm.w32(param + 4, 0);
        let mbx = vm.call_export("thmsgbx", 0x04, &[param, 0, 0, 0]) as u32;
        assert_eq!(vm.call_export("thmsgbx", 0x09, &[0, mbx, 0, 0]), -424); // empty
        assert_eq!(vm.call_export("thmsgbx", 0x09, &[0, !0u32, 0, 0]), -410);
        assert_eq!(vm.call_export("thmsgbx", 0x06, &[!0u32, 0, 0, 0]), -410);
        assert_eq!(vm.call_export("thmsgbx", 0x08, &[0, !0u32, 0, 0]), -410);

        for i in 0..3u32 {
            let m = msgs + i * 12;
            vm.w32(m, 0xDEAD_BEEF); // stale next pointer must be overwritten
            vm.w32(m + 4, 0);
            vm.w8(m + 4, (3 - i) as u8);
            vm.w32(m + 8, i + 1);
            assert_eq!(vm.call_export("thmsgbx", 0x06, &[mbx, m, 0, 0]), 0);
            if i == 0 {
                // Single message circular link: `msg1->next == &msg1` (`messagebox/send.expected`).
                assert_eq!(vm.r32(m), m);
            }
        }
        assert_eq!(vm.call_export("thmsgbx", 0x0B, &[mbx, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 0x0C), 3); // numMessage
        let mut cur = vm.r32(info + 0x10);
        for expected_payload in [1u32, 2, 3] {
            assert_eq!(vm.r32(cur + 8), expected_payload);
            cur = vm.r32(cur);
        }
        // PollMbx pops message 1, leaving [2, 3].
        assert_eq!(vm.call_export("thmsgbx", 0x09, &[msg_out, mbx, 0, 0]), 0);
        assert_eq!(vm.r32(vm.r32(msg_out) + 8), 1);
        assert_eq!(vm.call_export("thmsgbx", 0x0B, &[mbx, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 0x0C), 2);
        assert_eq!(vm.r32(vm.r32(info + 0x10) + 8), 2);
        assert_eq!(vm.call_export("thmsgbx", 0x05, &[mbx, 0, 0, 0]), 0);

        // 2. Priority message queuing (`MBA_MSPRI = 4`): payloads sorted as [3(p1), 2(p2), 1(p3)].
        vm.w32(param, 4);
        vm.w32(param + 4, 0);
        let mbx_pri = vm.call_export("thmsgbx", 0x04, &[param, 0, 0, 0]) as u32;
        for i in 0..3u32 {
            let m = msgs + i * 12;
            vm.w32(m, 0);
            vm.w32(m + 4, 0);
            vm.w8(m + 4, (3 - i) as u8);
            vm.w32(m + 8, i + 1);
            assert_eq!(vm.call_export("thmsgbx", 0x06, &[mbx_pri, m, 0, 0]), 0);
        }
        assert_eq!(vm.call_export("thmsgbx", 0x0B, &[mbx_pri, info, 0, 0]), 0);
        assert_eq!(vm.r32(info), 4);
        assert_eq!(vm.r32(info + 0x0C), 3);
        let mut cur = vm.r32(info + 0x10);
        for expected_payload in [3u32, 2, 1] {
            assert_eq!(vm.r32(cur + 8), expected_payload);
            cur = vm.r32(cur);
        }
        assert_eq!(vm.call_export("thmsgbx", 0x05, &[mbx_pri, 0, 0, 0]), 0);

        // 3. Multi-receiver wakeup order: MBA_THFIFO (1,2,3) vs MBA_THPRI (3,2,1)
        //    (`messagebox/receive.expected`).
        let fn_recv = vm.export_fn("thmsgbx", 0x08);
        let log_buf = SCRATCH_BASE + 0x300;
        let log_cnt = SCRATCH_BASE + 0x2F0;
        // Waiter proc: arg = { tid_label(+0), mbxid(+4) }; appends `(tid_label<<16)|payload` to log_buf.
        let mut rw = Assembler::new(0x001D_2000);
        rw.addiu(reg::SP, reg::SP, -24);
        rw.sw(reg::S0, reg::SP, 0);
        rw.sw(reg::RA, reg::SP, 4);
        rw.mov(reg::S0, reg::A0);
        rw.addiu(reg::A0, reg::SP, 8); // &msg
        rw.lw(reg::A1, reg::S0, 4); // mbxid
        rw.nop();
        rw.jal_abs(fn_recv);
        rw.nop();
        rw.lw(reg::T0, reg::SP, 8); // msg*
        rw.lw(reg::T1, reg::S0, 0); // tid_label
        rw.nop();
        rw.lw(reg::T2, reg::T0, 8); // payload
        rw.li32(reg::T3, log_cnt);
        rw.lw(reg::T4, reg::T3, 0);
        rw.sll(reg::T1, reg::T1, 16); // fills load-delay slot
        rw.or(reg::T1, reg::T1, reg::T2);
        rw.sll(reg::T5, reg::T4, 2);
        rw.li32(reg::T6, log_buf);
        rw.addu(reg::T6, reg::T6, reg::T5);
        rw.sw(reg::T1, reg::T6, 0);
        rw.addiu(reg::T4, reg::T4, 1);
        rw.sw(reg::T4, reg::T3, 0);
        rw.lw(reg::S0, reg::SP, 0);
        rw.lw(reg::RA, reg::SP, 4);
        rw.addiu(reg::SP, reg::SP, 24);
        rw.jr(reg::RA);
        rw.nop();
        let p_rw = vm.install_code(0x001D_2000, &rw.finish());

        for (attr, expected) in [
            (0u32, [(1 << 16) | 1, (2 << 16) | 2, (3 << 16) | 3]),
            (1u32, [(3 << 16) | 1, (2 << 16) | 2, (1 << 16) | 3]),
        ] {
            vm.w32(log_cnt, 0);
            vm.w32(param, attr);
            vm.w32(param + 4, 0);
            let mbox = vm.call_export("thmsgbx", 0x04, &[param, 0, 0, 0]) as u32;
            let mut tids = [0u32; 3];
            for i in 0..3u32 {
                let tp = SCRATCH_BASE + 0x400 + i * 16;
                vm.w32(tp, i + 1);
                vm.w32(tp + 4, mbox);
                vm.w32(param, 0x0200_0000);
                vm.w32(param + 4, 0);
                vm.w32(param + 8, p_rw);
                vm.w32(param + 12, 0x800);
                vm.w32(param + 16, 10 - (i + 1)); // prio 9, 8, 7
                tids[i as usize] = vm.call_export("thbase", 0x04, &[param, 0, 0, 0]) as u32;
                assert_eq!(vm.call_export("thbase", 0x06, &[tids[i as usize], tp, 0, 0]), 0);
            }
            assert_eq!(vm.call_export("thmsgbx", 0x0B, &[mbox, info, 0, 0]), 0);
            assert_eq!(vm.r32(info + 0x08), 3);
            for i in 0..3u32 {
                let m = msgs + i * 12;
                vm.w32(m + 8, i + 1);
                assert_eq!(vm.call_export("thmsgbx", 0x06, &[mbox, m, 0, 0]), 0);
            }
            assert_eq!(vm.r32(log_cnt), 3);
            for (i, &exp_entry) in expected.iter().enumerate() {
                assert_eq!(vm.r32(log_buf + (i as u32) * 4), exp_entry);
                assert_eq!(vm.call_export("thbase", 0x05, &[tids[i], 0, 0, 0]), 0);
            }
            assert_eq!(vm.call_export("thmsgbx", 0x05, &[mbox, 0, 0, 0]), 0);
        }
    }

    #[test]
    fn threadman_thvpool_matches_ps2autotests_create_pallocate_allocate_free_and_delete() {
        let mut vm = IopTestVm::new();
        let param = SCRATCH_BASE + 0x100;
        let info = SCRATCH_BASE + 0x140;

        let create_vpl = |vm: &mut IopTestVm, attr: u32, opt: u32, size: i32| -> i32 {
            vm.w32(param, attr);
            vm.w32(param + 4, opt);
            vm.w32(param + 8, size as u32);
            vm.call_export("thvpool", 0x04, &[param, 0, 0, 0])
        };

        // 1. CreateVpl cases (`vpool/create.expected`).
        let v1 = create_vpl(&mut vm, 0x200, 0x1234, 0x2000);
        assert!(v1 > 0);
        assert_eq!(vm.call_export("thvpool", 0x0B, &[v1 as u32, info, 0, 0]), 0);
        assert_eq!(vm.r32(info), 0x200);
        assert_eq!(vm.r32(info + 4), 0x1234);
        assert_eq!(vm.r32(info + 8), 8152);
        assert_eq!(vm.r32(info + 12), 8152);
        assert_eq!(vm.r32(info + 16), 0);
        assert_eq!(vm.call_export("thvpool", 0x05, &[v1 as u32, 0, 0, 0]), 0);

        assert_eq!(create_vpl(&mut vm, 2, 0x1234, 0x2000), -401);
        assert_eq!(create_vpl(&mut vm, !0u32, 0x1234, 0x2000), -401);
        assert_eq!(create_vpl(&mut vm, !0u32, 0x1234, -0x2000), -401);
        for bad_sz in [0x2000_0000i32, -0x2000] {
            let vd = create_vpl(&mut vm, 0x200, 0x1234, bad_sz);
            assert!(vd > 0);
            assert_eq!(vm.call_export("thvpool", 0x0B, &[vd as u32, info, 0, 0]), 0);
            assert_eq!(vm.r32(info + 8) as i32, -4);
            assert_eq!(vm.r32(info + 12) as i32, -4);
            assert_eq!(vm.call_export("thvpool", 0x05, &[vd as u32, 0, 0, 0]), 0);
        }

        // 2. Single and multi pAllocateVpl exact byte counts (`vpool/pallocate.expected`).
        let vpl = create_vpl(&mut vm, 0, 0, 0x1000) as u32;
        let single_cases: [(i32, Result<u32, i32>); 24] = [
            (0x80, Ok(3920)),
            (0x81, Ok(3912)),
            (0x82, Ok(3912)),
            (0x83, Ok(3912)),
            (0x84, Ok(3912)),
            (0x85, Ok(3912)),
            (0x86, Ok(3912)),
            (0x87, Ok(3912)),
            (0x88, Ok(3912)),
            (0x89, Ok(3904)),
            (0x8A, Ok(3904)),
            (0x8B, Ok(3904)),
            (0x8C, Ok(3904)),
            (0x8D, Ok(3904)),
            (0x8E, Ok(3904)),
            (0x8F, Ok(3904)),
            (0x100, Ok(3792)),
            (0x800, Ok(2000)),
            (0x1000, Err(-427)),
            (0x8000, Err(-427)),
            (-1, Ok(4048)),
            (-5, Ok(4048)),
            (-8, Err(-400)),
            (-128, Err(-400)),
        ];
        for (req, expected) in single_cases {
            let r = vm.call_export("thvpool", 0x07, &[vpl, req as u32, 0, 0]);
            match expected {
                Ok(exp_free) => {
                    assert!(r > 0, "single alloc {req} failed: {r}");
                    assert_eq!(vm.call_export("thvpool", 0x0B, &[vpl, info, 0, 0]), 0);
                    assert_eq!(vm.r32(info + 8), 4056);
                    assert_eq!(vm.r32(info + 12), exp_free, "single alloc {req} freeSize");
                    assert_eq!(vm.call_export("thvpool", 0x09, &[vpl, r as u32, 0, 0]), 0);
                }
                Err(exp_err) => assert_eq!(r, exp_err, "single alloc {req}"),
            }
        }
        // Multi allocations: 0x800, 0x400, 0x200, 0x100 -> 184 bytes remaining.
        let p1 = vm.call_export("thvpool", 0x07, &[vpl, 0x800, 0, 0]);
        let p2 = vm.call_export("thvpool", 0x07, &[vpl, 0x400, 0, 0]);
        let p3 = vm.call_export("thvpool", 0x07, &[vpl, 0x200, 0, 0]);
        let p4 = vm.call_export("thvpool", 0x07, &[vpl, 0x100, 0, 0]);
        assert!(p1 > 0 && p2 > 0 && p3 > 0 && p4 > 0);
        for (req, expected) in [
            (0x80i32, Ok(48u32)),
            (0x81, Ok(40)),
            (0x88, Ok(40)),
            (0x89, Ok(32)),
            (0x8F, Ok(32)),
            (0x100, Err(-400)),
            (0x800, Err(-400)),
            (0x1000, Err(-427)),
            (0x8000, Err(-427)),
            (-1, Ok(176)),
            (-5, Ok(176)),
            (-8, Err(-400)),
            (-128, Err(-400)),
        ] {
            let r = vm.call_export("thvpool", 0x07, &[vpl, req as u32, 0, 0]);
            match expected {
                Ok(exp_free) => {
                    assert!(r > 0, "multi alloc {req} failed: {r}");
                    assert_eq!(vm.call_export("thvpool", 0x0B, &[vpl, info, 0, 0]), 0);
                    assert_eq!(vm.r32(info + 12), exp_free, "multi alloc {req} freeSize");
                    assert_eq!(vm.call_export("thvpool", 0x09, &[vpl, r as u32, 0, 0]), 0);
                }
                Err(exp_err) => assert_eq!(r, exp_err, "multi alloc {req}"),
            }
        }
        // Invalid VPL & double-free / bad-ptr checks.
        assert_eq!(vm.call_export("thvpool", 0x07, &[!0u32, 0x100, 0, 0]), -411);
        assert_eq!(vm.call_export("thvpool", 0x07, &[!0u32, (-0x80i32) as u32, 0, 0]), -411);
        assert_eq!(vm.call_export("thvpool", 0x09, &[vpl, 0x1234, 0, 0]), -426);
        // Free p2, p3, p1, p4 and verify full coalescing back to 4056!
        assert_eq!(vm.call_export("thvpool", 0x09, &[vpl, p2 as u32, 0, 0]), 0);
        assert_eq!(vm.call_export("thvpool", 0x09, &[vpl, p2 as u32, 0, 0]), -426);
        assert_eq!(vm.call_export("thvpool", 0x09, &[vpl, p3 as u32, 0, 0]), 0);
        assert_eq!(vm.call_export("thvpool", 0x09, &[vpl, p1 as u32, 0, 0]), 0);
        assert_eq!(vm.call_export("thvpool", 0x09, &[vpl, p4 as u32, 0, 0]), 0);
        assert_eq!(vm.call_export("thvpool", 0x0B, &[vpl, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 12), 4056);
        // After coalescing, one 4048-byte allocation succeeds!
        let big = vm.call_export("thvpool", 0x07, &[vpl, 4048, 0, 0]);
        assert!(big > 0);
        assert_eq!(vm.call_export("thvpool", 0x09, &[vpl, big as u32, 0, 0]), 0);

        // 3. Blocking AllocateVpl woken by FreeVpl!
        let hold = vm.call_export("thvpool", 0x07, &[vpl, 3000, 0, 0]);
        assert!(hold > 0);
        let fn_alloc_vpl = vm.export_fn("thvpool", 0x06);
        let out_ptr = SCRATCH_BASE + 0x240;
        let mut wv = Assembler::new(0x001D_3000);
        wv.addiu(reg::SP, reg::SP, -16);
        wv.sw(reg::S0, reg::SP, 0);
        wv.sw(reg::RA, reg::SP, 4);
        wv.mov(reg::S0, reg::A0);
        wv.li32(reg::A0, vpl);
        wv.addiu(reg::A1, reg::ZERO, 2000);
        wv.jal_abs(fn_alloc_vpl);
        wv.nop();
        wv.sw(reg::V0, reg::S0, 0);
        wv.lw(reg::S0, reg::SP, 0);
        wv.lw(reg::RA, reg::SP, 4);
        wv.addiu(reg::SP, reg::SP, 16);
        wv.jr(reg::RA);
        wv.nop();
        let p_wv = vm.install_code(0x001D_3000, &wv.finish());
        vm.w32(param, 0x0200_0000);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, p_wv);
        vm.w32(param + 12, 0x800);
        vm.w32(param + 16, 10);
        let wt = vm.call_export("thbase", 0x04, &[param, 0, 0, 0]) as u32;
        assert_eq!(vm.call_export("thbase", 0x06, &[wt, out_ptr, 0, 0]), 0);
        assert_eq!(vm.call_export("thvpool", 0x0B, &[vpl, info, 0, 0]), 0);
        assert_eq!(vm.r32(info + 16), 1); // 1 waiting thread
        assert_eq!(vm.call_export("thvpool", 0x09, &[vpl, hold as u32, 0, 0]), 0);
        assert!(vm.r32(out_ptr) as i32 > 0);
        assert_eq!(vm.call_export("thbase", 0x05, &[wt, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("thvpool", 0x05, &[vpl, 0, 0, 0]), 0);
    }

    #[test]
    fn threadman_thfpool_create_allocate_free_blocking_and_delete() {
        let mut vm = IopTestVm::new();
        let param = SCRATCH_BASE + 0x100;
        let info = SCRATCH_BASE + 0x140;

        // Invalid params.
        vm.w32(param, 2); // bad attr
        vm.w32(param + 4, 0);
        vm.w32(param + 8, 32);
        vm.w32(param + 12, 4);
        assert_eq!(vm.call_export("thfpool", 0x04, &[param, 0, 0, 0]), -401);
        vm.w32(param, 0);
        vm.w32(param + 8, 0);
        assert_eq!(vm.call_export("thfpool", 0x04, &[param, 0, 0, 0]), -427);

        // Create 2-block pool (block_size = 24, FA_THPRI = 1).
        vm.w32(param, 1);
        vm.w32(param + 4, 0x5555);
        vm.w32(param + 8, 24);
        vm.w32(param + 12, 2);
        let fpl = vm.call_export("thfpool", 0x04, &[param, 0, 0, 0]) as u32;
        assert!(fpl >= 1);
        assert_eq!(vm.call_export("thfpool", 0x0B, &[fpl, info, 0, 0]), 0);
        assert_eq!(vm.r32(info), 1);
        assert_eq!(vm.r32(info + 4), 0x5555);
        assert_eq!(vm.r32(info + 8), 24);
        assert_eq!(vm.r32(info + 12), 2);
        assert_eq!(vm.r32(info + 16), 2);
        assert_eq!(vm.r32(info + 20), 0);

        let b0 = vm.call_export("thfpool", 0x07, &[fpl, 0, 0, 0]);
        let b1 = vm.call_export("thfpool", 0x07, &[fpl, 0, 0, 0]);
        assert!(b0 > 0 && b1 > 0 && b1 - b0 == 24);
        assert_eq!(vm.call_export("thfpool", 0x07, &[fpl, 0, 0, 0]), -400); // exhausted
        assert_eq!(vm.call_export("thfpool", 0x09, &[fpl, (b0 + 4) as u32, 0, 0]), -426);

        // Two blocking waiters (low prio 12 first, high prio 9 second) under FA_THPRI:
        // FreeFpl(b0) must hand b0 to prio-9 waiter, then DeleteFpl wakes prio-12 waiter with -425.
        let fn_alloc_fpl = vm.export_fn("thfpool", 0x06);
        let out_lo = SCRATCH_BASE + 0x260;
        let out_hi = SCRATCH_BASE + 0x264;
        let mut wf = Assembler::new(0x001D_4000);
        wf.addiu(reg::SP, reg::SP, -16);
        wf.sw(reg::S0, reg::SP, 0);
        wf.sw(reg::RA, reg::SP, 4);
        wf.mov(reg::S0, reg::A0);
        wf.li32(reg::A0, fpl);
        wf.jal_abs(fn_alloc_fpl);
        wf.nop();
        wf.sw(reg::V0, reg::S0, 0);
        wf.lw(reg::S0, reg::SP, 0);
        wf.lw(reg::RA, reg::SP, 4);
        wf.addiu(reg::SP, reg::SP, 16);
        wf.jr(reg::RA);
        wf.nop();
        let p_wf = vm.install_code(0x001D_4000, &wf.finish());

        vm.w32(param, 0x0200_0000);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, p_wf);
        vm.w32(param + 12, 0x800);
        vm.w32(param + 16, 12);
        let t_lo = vm.call_export("thbase", 0x04, &[param, 0, 0, 0]) as u32;
        vm.w32(param + 16, 9);
        let t_hi = vm.call_export("thbase", 0x04, &[param, 0, 0, 0]) as u32;
        assert_eq!(vm.call_export("thbase", 0x06, &[t_lo, out_lo, 0, 0]), 0);
        assert_eq!(vm.call_export("thbase", 0x06, &[t_hi, out_hi, 0, 0]), 0);

        assert_eq!(vm.call_export("thfpool", 0x09, &[fpl, b0 as u32, 0, 0]), 0);
        assert_eq!(vm.r32(out_hi) as i32, b0); // prio-9 waiter got b0 directly!
        assert_eq!(vm.r32(out_lo), 0); // prio-12 waiter still blocked
        assert_eq!(vm.call_export("thfpool", 0x05, &[fpl, 0, 0, 0]), 0);
        assert_eq!(vm.r32(out_lo) as i32, -425); // KE_WAIT_DELETE
        assert_eq!(vm.call_export("thbase", 0x05, &[t_lo, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("thbase", 0x05, &[t_hi, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("thfpool", 0x05, &[fpl, 0, 0, 0]), -412);
    }

    #[test]
    fn intrmani_registers_and_releases_per_channel_dma_irqs_and_thbase_2b_reads_systime_low() {
        let mut vm = IopTestVm::new();
        // Relocate and load INTRMANI into the live R3000A VM.
        let im_base = 0x0003_0000u32;
        let im_rel = relocate_irx_elf(&build_intrmani_irx(), im_base).expect("INTRMANI relocates");
        vm.ram[im_base as usize..im_base as usize + im_rel.image.len()]
            .copy_from_slice(&im_rel.image);
        let im_exp = find_magic(&im_rel.image, im_base, EXPORT_MAGIC)[0];
        let fn_reg = rd32(&vm.ram, im_exp as usize + 20 + 0x04 * 4);
        let fn_rel = rd32(&vm.ram, im_exp as usize + 20 + 0x05 * 4);

        // Reject invalid IRQ codes (`-1`, `26..=31`, `39`, `46`) with `-101` (KE_ILLEGAL_INTRCODE).
        for bad in [-1i32, 26, 31, 39, 46] {
            assert_eq!(
                vm.call(fn_reg, &[bad as u32, 1, 0x0001_2340, 0]),
                -101,
                "RegisterIntrHandler({bad}) must reject invalid code"
            );
            assert_eq!(
                vm.call(fn_rel, &[bad as u32, 0, 0, 0]),
                -101,
                "ReleaseIntrHandler({bad}) must reject invalid code"
            );
        }

        // Register per-channel DMA IRQ handlers in both DICR (32..=38) and DICR2 (40..=45).
        for (irq, ch, handler, arg) in [
            (36u32, 4u32, 0x0005_1234u32, 0xABCD_0004u32), // SPU2 Core 0 (DMA ch 4)
            (40u32, 7u32, 0x0005_5678u32, 0xABCD_0007u32), // SPU2 Core 1 (DMA ch 7)
            (45u32, 12u32, 0x0005_9ABCu32, 0xABCD_000Cu32), // SIO2out (DMA ch 12)
        ] {
            let slot = STATE_DMA_INTR_TABLE as u32 + ch * 8;
            assert_eq!(vm.call(fn_reg, &[irq, 1, handler, arg]), 0);
            assert_eq!(vm.r32(slot), handler);
            assert_eq!(vm.r32(slot + 4), arg);
            // Duplicate registration must fail with -104 (KE_FOUND_HANDLER).
            assert_eq!(vm.call(fn_reg, &[irq, 1, handler, arg]), -104);
            // Release clears slot; second release fails with -105 (KE_NOTFOUND_HANDLER).
            assert_eq!(vm.call(fn_rel, &[irq, 0, 0, 0]), 0);
            assert_eq!(vm.r32(slot), 0);
            assert_eq!(vm.call(fn_rel, &[irq, 0, 0, 0]), -105);
        }

        // `thbase 2Bh` (GetSystemTimeLow) returns `STATE_TH_SYSTIME_LO`; `2Dh` returns 0.
        vm.w32(STATE_TH_SYSTIME_LO as u32, 0x1357_9BDF);
        assert_eq!(vm.call_export("thbase", 0x2B, &[0, 0, 0, 0]) as u32, 0x1357_9BDF);
        assert_eq!(vm.call_export("thbase", 0x2D, &[0, 0, 0, 0]), 0);
    }

    #[test]
    fn sifcmd_exec_request_preserves_caller_frame_when_callback_spills_o32_arg_save_area() {
        let mut vm = IopTestVm::new();
        // Relocate SIFCMD into VM and stub its `sifman` import (`07h`) to return 0 without MMIO.
        let sc_base = 0x0004_0000u32;
        let sc_rel = relocate_irx_elf(&build_sifcmd_irx(), sc_base).expect("SIFCMD relocates");
        vm.ram[sc_base as usize..sc_base as usize + sc_rel.image.len()]
            .copy_from_slice(&sc_rel.image);
        let sc_exp = find_magic(&sc_rel.image, sc_base, EXPORT_MAGIC)[0];
        let fn_exec_req = rd32(&vm.ram, sc_exp as usize + 20 + 0x15 * 4);

        // Stub `sifman` import table inside SIFCMD to a trivial `jr $ra; mov $v0, $zero`.
        let mut stub = Assembler::new(0x001D_5000);
        stub.mov(reg::V0, reg::ZERO);
        stub.jr(reg::RA);
        stub.nop();
        let stub_addr = vm.install_code(0x001D_5000, &stub.finish());
        for imp in find_magic(&sc_rel.image, sc_base, IMPORT_MAGIC) {
            let name = export_name(&vm.ram, imp);
            if name == "sifman" {
                let mut cur = imp + 20;
                while vm.r32(cur) != 0 {
                    // Patch `jr $ra; addiu $0, $0, idx` -> `j stub_addr; nop`.
                    vm.w32(cur, 0x0800_0000 | ((stub_addr >> 2) & 0x03FF_FFFF));
                    vm.w32(cur + 4, 0);
                    cur += 8;
                }
            }
        }

        // Install a synthetic RPC server callback (matching retail `USBKB.IRX` O32 prologue)
        // that spills `$a0..$a3` into caller-reserved `0..12($sp)` and sets a marker word.
        let marker_addr = SCRATCH_BASE + 0x500;
        let mut cb = Assembler::new(0x001D_5100);
        cb.sw(reg::A0, reg::SP, 0);
        cb.sw(reg::A1, reg::SP, 4);
        cb.sw(reg::A2, reg::SP, 8);
        cb.sw(reg::A3, reg::SP, 12);
        cb.li32(reg::T0, marker_addr);
        cb.li32(reg::T1, 0xCAFE_BABE);
        cb.sw(reg::T1, reg::T0, 0);
        cb.mov(reg::V0, reg::ZERO);
        cb.jr(reg::RA);
        cb.nop();
        let cb_addr = vm.install_code(0x001D_5100, &cb.finish());

        // Populate a synthetic `SifRpcServerData` (`sd`) in scratch RAM.
        let sd = SCRATCH_BASE + 0x600;
        vm.w32(sd + 0x04, cb_addr); // sd->func
        vm.w32(sd + 0x08, SCRATCH_BASE + 0x700); // sd->buff
        vm.w32(sd + 0x0C, 0x10); // sd->size
        vm.w32(sd + 0x24, 0x1234_5678); // sd->rpc_number (spilled to 0($sp))
        vm.w32(sd + 0x28, 0); // sd->receive = 0 (REND only)
        vm.w32(sd + 0x2C, 0); // sd->rsize = 0

        // Seed sentinel values in callee-saved registers `$s0..$s3`; before the O32 frame fix,
        // `cb`'s spills to `0..12($sp)` clobbered `$s0..$s3`/`$ra` and crashed `SIFCMD 15h`.
        vm.regs[reg::S0 as usize] = 0x1111_2222;
        vm.regs[reg::S1 as usize] = 0x3333_4444;
        vm.regs[reg::S2 as usize] = 0x5555_6666;
        vm.regs[reg::S3 as usize] = 0x7777_8888;
        let _ = vm.call(fn_exec_req, &[sd, 0, 0, 0]);
        assert_eq!(vm.r32(marker_addr), 0xCAFE_BABE, "RPC callback must have run");
        assert_eq!(vm.regs[reg::S0 as usize], 0x1111_2222);
        assert_eq!(vm.regs[reg::S1 as usize], 0x3333_4444);
        assert_eq!(vm.regs[reg::S2 as usize], 0x5555_6666);
        assert_eq!(vm.regs[reg::S3 as usize], 0x7777_8888);
    }

    #[test]
    fn sifcmd_add_handler_updates_inplace_send_cmd_encodes_extra_and_dispatch_preserves_header_and_intr_depth()
     {
        use crate::iop_state::{
            IOP_SIF1_RECV_ADDR, STATE_SIF_DMA_CB_FN, STATE_SIF_EE_RECV, STATE_SIF_IOP_RECV,
            STATE_SIF_USR_CMDS, STATE_SIFCMD_DMA_LIST,
        };
        use crate::sif_rpc::{SIF_DMA_ERT, SIF_DMA_INT_O};

        let mut vm = IopTestVm::new();
        let sc_base = 0x0004_0000u32;
        let sc_rel = relocate_irx_elf(&build_sifcmd_irx(), sc_base).expect("SIFCMD relocates");
        vm.ram[sc_base as usize..sc_base as usize + sc_rel.image.len()]
            .copy_from_slice(&sc_rel.image);
        let sc_exp = find_magic(&sc_rel.image, sc_base, EXPORT_MAGIC)[0];
        let fn_start = rd32(&vm.ram, sc_exp as usize + 20);
        let fn_add_handler = rd32(&vm.ram, sc_exp as usize + 20 + 0x0A * 4);
        let fn_send_cmd = rd32(&vm.ram, sc_exp as usize + 20 + 0x0C * 4);

        // Stub `sifman 07h` (`sceSifSetDma`) to record `(list_ptr, count)` at `dma_log`,
        // `sifman 18h` to no-op, `sifman 1Eh` to store callback in `STATE_SIF_DMA_CB_FN`,
        // and `loadcore 06h` to no-op.
        let dma_log = SCRATCH_BASE + 0x400;
        let mut s_dma = Assembler::new(0x001D_6000);
        s_dma.li32(reg::T0, dma_log);
        s_dma.sw(reg::A0, reg::T0, 0);
        s_dma.sw(reg::A1, reg::T0, 4);
        s_dma.addiu(reg::V0, reg::ZERO, 1);
        s_dma.jr(reg::RA);
        s_dma.nop();
        let s_dma_addr = vm.install_code(0x001D_6000, &s_dma.finish());

        let mut s_setcb = Assembler::new(0x001D_6040);
        s_setcb.sw(reg::A0, reg::ZERO, STATE_SIF_DMA_CB_FN);
        s_setcb.mov(reg::V0, reg::ZERO);
        s_setcb.jr(reg::RA);
        s_setcb.nop();
        let s_setcb_addr = vm.install_code(0x001D_6040, &s_setcb.finish());

        let mut s_nop = Assembler::new(0x001D_6080);
        s_nop.mov(reg::V0, reg::ZERO);
        s_nop.jr(reg::RA);
        s_nop.nop();
        let s_nop_addr = vm.install_code(0x001D_6080, &s_nop.finish());

        for imp in find_magic(&sc_rel.image, sc_base, IMPORT_MAGIC) {
            let name = export_name(&vm.ram, imp);
            let mut cur = imp + 20;
            while vm.r32(cur) != 0 {
                let idx = vm.r32(cur + 4) & 0xFFFF;
                let target = match (name.as_str(), idx) {
                    ("sifman", 0x07) => s_dma_addr,
                    ("sifman", 0x1E) => s_setcb_addr,
                    _ => s_nop_addr,
                };
                vm.w32(cur, 0x0800_0000 | ((target >> 2) & 0x03FF_FFFF));
                vm.w32(cur + 4, 0);
                cur += 8;
            }
        }

        // Run SIFCMD `_start` to publish `lbl_dispatch_sif1` into `STATE_SIF_DMA_CB_FN`.
        let _ = vm.call(fn_start, &[0, 0, 0, 0]);
        let fn_dispatch = vm.r32(STATE_SIF_DMA_CB_FN as u32);
        assert_ne!(fn_dispatch, 0, "SIFCMD _start must register SIF1 dispatcher");

        // 1. Register handler A then replace it in-place with handler B for the same `cid = 2`.
        let cb_log = SCRATCH_BASE + 0x500;
        let mut cb_b = Assembler::new(0x001D_6100);
        // Spill O32 arg home area, then record pkt header words + harg + STATE_INTR_DEPTH.
        cb_b.sw(reg::A0, reg::SP, 0);
        cb_b.sw(reg::A1, reg::SP, 4);
        cb_b.li32(reg::T0, cb_log);
        cb_b.lw(reg::T1, reg::A0, 0); // psize | (dsize << 8)
        cb_b.lw(reg::T2, reg::A0, 4); // dest
        cb_b.lw(reg::T3, reg::A0, 8); // cid
        cb_b.lw(reg::T4, reg::A0, 12); // opt
        cb_b.lw(reg::T5, reg::ZERO, STATE_INTR_DEPTH);
        cb_b.sw(reg::T1, reg::T0, 0);
        cb_b.sw(reg::T2, reg::T0, 4);
        cb_b.sw(reg::T3, reg::T0, 8);
        cb_b.sw(reg::T4, reg::T0, 12);
        cb_b.sw(reg::A1, reg::T0, 16);
        cb_b.sw(reg::T5, reg::T0, 20);
        cb_b.jr(reg::RA);
        cb_b.nop();
        let cb_b_addr = vm.install_code(0x001D_6100, &cb_b.finish());

        let _ = vm.call(fn_add_handler, &[2, 0x001D_6080, 0x1111, 0]);
        let _ = vm.call(fn_add_handler, &[2, cb_b_addr, 0x2222, 0]);
        // Only slot 0 should be populated; slot 1 must remain free (no shadowed duplicate).
        assert_eq!(vm.r32(STATE_SIF_USR_CMDS as u32 + 4), cb_b_addr);
        assert_eq!(vm.r32(STATE_SIF_USR_CMDS as u32 + 8), 0x2222);
        assert_eq!(vm.r32(STATE_SIF_USR_CMDS as u32 + 12 + 4), 0);

        // 2. Dispatch a `cid = 2` packet via `lbl_dispatch_sif1` and verify intact header
        //    and `STATE_INTR_DEPTH == 1` inside the callback (`0` after return).
        vm.w32(STATE_SIF_IOP_RECV as u32, IOP_SIF1_RECV_ADDR);
        vm.w32(IOP_SIF1_RECV_ADDR, 0x0001_0030); // psize=0x30, dsize=0x100
        vm.w32(IOP_SIF1_RECV_ADDR + 4, 0x0012_3400);
        vm.w32(IOP_SIF1_RECV_ADDR + 8, 2); // cid
        vm.w32(IOP_SIF1_RECV_ADDR + 12, 0x42); // opt
        let _ = vm.call(fn_dispatch, &[0, 0, 0, 0]);
        assert_eq!(vm.r32(cb_log), 0x0001_0030, "user handler must observe unmodified psize/dsize");
        assert_eq!(vm.r32(cb_log + 4), 0x0012_3400);
        assert_eq!(vm.r32(cb_log + 8), 2, "user handler must observe unmodified cid");
        assert_eq!(vm.r32(cb_log + 12), 0x42);
        assert_eq!(vm.r32(cb_log + 16), 0x2222);
        assert_eq!(vm.r32(cb_log + 20), 1, "user SIF1 callback must execute with INTR_DEPTH=1");
        assert_eq!(vm.r32(STATE_INTR_DEPTH as u32), 0, "INTR_DEPTH must clear after callback");
        assert_eq!(vm.r32(IOP_SIF1_RECV_ADDR), 0, "mailbox word 0 cleared after dispatch");
        assert_eq!(vm.r32(IOP_SIF1_RECV_ADDR + 8), 0, "mailbox cid cleared after dispatch");

        // 3. Verify `SIFCMD 0Ch` (`sceSifSendCmd`) 6-argument extra payload handling.
        vm.w32(STATE_SIF_EE_RECV as u32, 0x001C_9880);
        let pkt = SCRATCH_BASE + 0x600;
        let extra_src = SCRATCH_BASE + 0x700;
        let extra_dest = 0x0022_0000u32;
        let extra_size = 0x100u32;
        let sp = vm.regs[reg::SP as usize];
        vm.w32(sp + 16, extra_dest);
        vm.w32(sp + 20, extra_size);
        let _ = vm.call(fn_send_cmd, &[7, pkt, 0x30, extra_src]);
        assert_eq!(vm.r32(pkt), 0x30 | (extra_size << 8));
        assert_eq!(vm.r32(pkt + 4), extra_dest);
        assert_eq!(vm.r32(pkt + 8), 7);
        assert_eq!(vm.r32(dma_log), STATE_SIFCMD_DMA_LIST as u32);
        assert_eq!(vm.r32(dma_log + 4), 2, "extra payload must emit a 2-descriptor SIF0 batch");
        let dl = STATE_SIFCMD_DMA_LIST as u32;
        assert_eq!(vm.r32(dl), extra_src);
        assert_eq!(vm.r32(dl + 4), extra_dest);
        assert_eq!(vm.r32(dl + 8), extra_size);
        assert_eq!(vm.r32(dl + 12), 0);
        assert_eq!(vm.r32(dl + 16), pkt);
        assert_eq!(vm.r32(dl + 20), 0x001C_9880);
        assert_eq!(vm.r32(dl + 24), 0x30);
        assert_eq!(vm.r32(dl + 28), SIF_DMA_INT_O | SIF_DMA_ERT);
    }

    #[test]
    fn cdvdman_callback_fires_on_ncmd_completion_in_intr_context_and_not_on_raw_read() {
        use crate::iop_modules::build_cdvdman_irx;
        use crate::iop_state::{STATE_CDVD_CALLBACK_FN, STATE_CDVD_READ_FN};

        let mut vm = IopTestVm::new();
        let cd_base = 0x0004_0000u32;
        let cd_rel = relocate_irx_elf(&build_cdvdman_irx(), cd_base).expect("CDVDMAN relocates");
        vm.ram[cd_base as usize..cd_base as usize + cd_rel.image.len()]
            .copy_from_slice(&cd_rel.image);
        let cd_exp = find_magic(&cd_rel.image, cd_base, EXPORT_MAGIC)[0];
        let fn_start = rd32(&vm.ram, cd_exp as usize + 20);
        let fn_standby = rd32(&vm.ram, cd_exp as usize + 20 + 0x05 * 4);
        let fn_read = rd32(&vm.ram, cd_exp as usize + 20 + 0x06 * 4);
        let fn_seek = rd32(&vm.ram, cd_exp as usize + 20 + 0x07 * 4);
        let fn_stop = rd32(&vm.ram, cd_exp as usize + 20 + 0x0F * 4);
        let fn_callback = rd32(&vm.ram, cd_exp as usize + 20 + 0x25 * 4);

        // Stub `loadcore` and `ioman` imports to no-op.
        let mut s_nop = Assembler::new(0x001D_7000);
        s_nop.mov(reg::V0, reg::ZERO);
        s_nop.jr(reg::RA);
        s_nop.nop();
        let s_nop_addr = vm.install_code(0x001D_7000, &s_nop.finish());
        for imp in find_magic(&cd_rel.image, cd_base, IMPORT_MAGIC) {
            let mut cur = imp + 20;
            while vm.r32(cur) != 0 {
                vm.w32(cur, 0x0800_0000 | ((s_nop_addr >> 2) & 0x03FF_FFFF));
                vm.w32(cur + 4, 0);
                cur += 8;
            }
        }
        let _ = vm.call(fn_start, &[0, 0, 0, 0]);
        let fn_read_raw = vm.r32(STATE_CDVD_READ_FN as u32);
        assert_ne!(fn_read_raw, 0);
        assert_ne!(fn_read_raw, fn_read, "IOMAN raw read hook must bypass user sceCdCallback");

        // Install a callback that spills O32 `0($sp)`, increments call count, and records
        // `(func_code, STATE_INTR_DEPTH)`.
        let cb_log = SCRATCH_BASE + 0x800;
        let mut cb = Assembler::new(0x001D_7100);
        cb.sw(reg::A0, reg::SP, 0);
        cb.li32(reg::T0, cb_log);
        cb.lw(reg::T1, reg::T0, 0); // count
        cb.lw(reg::T2, reg::ZERO, STATE_INTR_DEPTH);
        cb.addiu(reg::T1, reg::T1, 1);
        cb.sw(reg::T1, reg::T0, 0);
        cb.sw(reg::A0, reg::T0, 4); // last func_code
        cb.sw(reg::T2, reg::T0, 8); // observed INTR_DEPTH
        cb.jr(reg::RA);
        cb.nop();
        let cb_addr = vm.install_code(0x001D_7100, &cb.finish());

        assert_eq!(vm.call(fn_callback, &[cb_addr, 0, 0, 0]), 0);
        assert_eq!(vm.r32(STATE_CDVD_CALLBACK_FN as u32), cb_addr);
        // Re-registering returns previous callback pointer.
        assert_eq!(vm.call(fn_callback, &[cb_addr, 0, 0, 0]) as u32, cb_addr);

        // Internal `lbl_read_raw` (0 sectors) must NOT invoke `sceCdCallback`.
        assert_eq!(vm.call(fn_read_raw, &[16, 0, SCRATCH_BASE, 0]), 1);
        assert_eq!(vm.r32(cb_log), 0, "raw read must not trigger user sceCdCallback");

        // Public `06h` Read (1), `07h` Seek (4), `05h` Standby (5), and `0Fh` Stop (6) must each
        // invoke the callback with `STATE_INTR_DEPTH == 1` and restore `STATE_INTR_DEPTH == 0`.
        for (expected_count, expected_code, target, arg0) in [
            (1u32, 1u32, fn_read, 16u32),
            (2, 4, fn_seek, 0x10),
            (3, 5, fn_standby, 0),
            (4, 6, fn_stop, 0),
        ] {
            assert_eq!(vm.call(target, &[arg0, 0, SCRATCH_BASE, 0]), 1);
            assert_eq!(vm.r32(cb_log), expected_count);
            assert_eq!(vm.r32(cb_log + 4), expected_code);
            assert_eq!(vm.r32(cb_log + 8), 1);
            assert_eq!(vm.r32(STATE_INTR_DEPTH as u32), 0);
        }
    }

    #[test]
    fn sdrdrv_rpc_forwards_block_trans_and_status_with_five_args_to_libsd() {
        use crate::iop_modules::build_sdrdrv_irx;

        let mut vm = IopTestVm::new();
        let sdr_base = 0x0004_0000u32;
        let sdr_rel = relocate_irx_elf(&build_sdrdrv_irx(), sdr_base).expect("SDRDRV relocates");
        vm.ram[sdr_base as usize..sdr_base as usize + sdr_rel.image.len()]
            .copy_from_slice(&sdr_rel.image);

        // Capture `lbl_rpc` registered via `sifcmd 11h`, plus mock `sysmem 04h` and `libsd`
        // (`05h SetParam`, `12h BlockTrans`, `14h BlockTransStatus`).
        let rpc_log = SCRATCH_BASE + 0x900;
        let mut s_alloc = Assembler::new(0x001D_8000);
        s_alloc.li32(reg::V0, SCRATCH_BASE + 0xA00);
        s_alloc.jr(reg::RA);
        s_alloc.nop();
        let s_alloc_addr = vm.install_code(0x001D_8000, &s_alloc.finish());

        let mut s_reg_rpc = Assembler::new(0x001D_8040);
        s_reg_rpc.li32(reg::T0, rpc_log);
        s_reg_rpc.sw(reg::A2, reg::T0, 0); // handler fn
        s_reg_rpc.mov(reg::V0, reg::ZERO);
        s_reg_rpc.jr(reg::RA);
        s_reg_rpc.nop();
        let s_reg_rpc_addr = vm.install_code(0x001D_8040, &s_reg_rpc.finish());

        let mut s_set_param = Assembler::new(0x001D_8080);
        s_set_param.li32(reg::T0, rpc_log + 0x10);
        s_set_param.sw(reg::A0, reg::T0, 0);
        s_set_param.sw(reg::A1, reg::T0, 4);
        s_set_param.mov(reg::V0, reg::ZERO);
        s_set_param.jr(reg::RA);
        s_set_param.nop();
        let s_set_param_addr = vm.install_code(0x001D_8080, &s_set_param.finish());

        let mut s_block_trans = Assembler::new(0x001D_80C0);
        s_block_trans.li32(reg::T0, rpc_log + 0x20);
        s_block_trans.sw(reg::A0, reg::T0, 0);
        s_block_trans.sw(reg::A1, reg::T0, 4);
        s_block_trans.sw(reg::A2, reg::T0, 8);
        s_block_trans.sw(reg::A3, reg::T0, 12);
        s_block_trans.lw(reg::T1, reg::SP, 16); // 5th arg
        s_block_trans.nop();
        s_block_trans.sw(reg::T1, reg::T0, 16);
        s_block_trans.mov(reg::V0, reg::A3); // return size
        s_block_trans.jr(reg::RA);
        s_block_trans.nop();
        let s_block_trans_addr = vm.install_code(0x001D_80C0, &s_block_trans.finish());

        let mut s_block_stat = Assembler::new(0x001D_8120);
        s_block_stat.li32(reg::T0, rpc_log + 0x40);
        s_block_stat.sw(reg::A0, reg::T0, 0);
        s_block_stat.sw(reg::A1, reg::T0, 4);
        s_block_stat.li32(reg::V0, 0x0103_C200);
        s_block_stat.jr(reg::RA);
        s_block_stat.nop();
        let s_block_stat_addr = vm.install_code(0x001D_8120, &s_block_stat.finish());

        let mut s_nop = Assembler::new(0x001D_8160);
        s_nop.mov(reg::V0, reg::ZERO);
        s_nop.jr(reg::RA);
        s_nop.nop();
        let s_nop_addr = vm.install_code(0x001D_8160, &s_nop.finish());

        for imp in find_magic(&sdr_rel.image, sdr_base, IMPORT_MAGIC) {
            let name = export_name(&vm.ram, imp);
            let mut cur = imp + 20;
            while vm.r32(cur) != 0 {
                let idx = vm.r32(cur + 4) & 0xFFFF;
                let target = match (name.as_str(), idx) {
                    ("sysmem", 0x04) => s_alloc_addr,
                    ("sifcmd", 0x11) => s_reg_rpc_addr,
                    ("libsd", 0x05) => s_set_param_addr,
                    ("libsd", 0x12) => s_block_trans_addr,
                    ("libsd", 0x14) => s_block_stat_addr,
                    _ => s_nop_addr,
                };
                vm.w32(cur, 0x0800_0000 | ((target >> 2) & 0x03FF_FFFF));
                vm.w32(cur + 4, 0);
                cur += 8;
            }
        }

        let _ = vm.call(sdr_rel.entry_addr, &[0, 0, 0, 0]);
        let fn_rpc = vm.r32(rpc_log);
        assert_ne!(fn_rpc, 0, "SDRDRV _start must register 80000701h RPC handler");

        let buf = SCRATCH_BASE + 0xB00;
        // 0x8010 rSdSetParam(entry=0x0980, val=0x3FFF)
        vm.w32(buf, 0x8010);
        vm.w32(buf + 4, 0x0980);
        vm.w32(buf + 8, 0x3FFF);
        assert_eq!(vm.call(fn_rpc, &[0x8010, buf, 24, 0]) as u32, buf);
        assert_eq!(vm.r32(rpc_log + 0x10), 0x0980);
        assert_eq!(vm.r32(rpc_log + 0x14), 0x3FFF);

        // 0x80E0 rSdBlockTrans(chan=0, mode=0x13, addr=0x038000, size=0x4000, start=0x039000)
        vm.w32(buf, 0x80E0);
        vm.w32(buf + 4, 0);
        vm.w32(buf + 8, 0x13);
        vm.w32(buf + 12, 0x0003_8000);
        vm.w32(buf + 16, 0x4000);
        vm.w32(buf + 20, 0x0003_9000);
        assert_eq!(vm.call(fn_rpc, &[0x80E0, buf, 24, 0]) as u32, buf);
        assert_eq!(vm.r32(buf), 0x4000);
        assert_eq!(vm.r32(rpc_log + 0x20), 0);
        assert_eq!(vm.r32(rpc_log + 0x24), 0x13);
        assert_eq!(vm.r32(rpc_log + 0x28), 0x0003_8000);
        assert_eq!(vm.r32(rpc_log + 0x2C), 0x4000);
        assert_eq!(vm.r32(rpc_log + 0x30), 0x0003_9000);

        // 0x8100 rSdBlockTransStatus(chan=0, flag=0) -> 0x0103_C200
        vm.w32(buf, 0x8100);
        vm.w32(buf + 4, 0);
        vm.w32(buf + 8, 0);
        assert_eq!(vm.call(fn_rpc, &[0x8100, buf, 24, 0]) as u32, buf);
        assert_eq!(vm.r32(buf), 0x0103_C200);
        assert_eq!(vm.r32(rpc_log + 0x40), 0);
        assert_eq!(vm.r32(rpc_log + 0x44), 0);
    }

    #[test]
    fn sifcmd_get_other_data_drains_pending_smcom_uses_stack_tx_and_clears_rd() {
        use crate::iop_kernel::build_sifcmd_irx;
        use crate::iop_state::{
            IOP_DMA_DICR2, IOP_DMA_SIF1, IOP_SIF1_RECV_ADDR, STATE_SIF_EE_RECV, STATE_SIF_IOP_RECV,
            STATE_SIFCMD_TX_BUF,
        };

        let mut vm = IopTestVm::new();
        let sc_base = 0x0003_8000u32;
        let sc_rel = relocate_irx_elf(&build_sifcmd_irx(), sc_base).expect("SIFCMD relocates");
        vm.ram[sc_base as usize..sc_base as usize + sc_rel.image.len()]
            .copy_from_slice(&sc_rel.image);

        let sc_exp = find_magic(&sc_rel.image, sc_base, EXPORT_MAGIC)[0];
        let fn_add_handler = vm.r32(sc_exp + 20 + 0x0A * 4);
        let fn_get_other = vm.r32(sc_exp + 20 + 0x17 * 4);

        // Log area recording: [+0] pending user-cmd count, [+4] pending user-cmd arg0,
        // [+8] DMA sdd ptr, [+12] DMA packet src ptr, [+16..+52] OTHER_DATA packet header/fields.
        let log = SCRATCH_BASE + 0xC00;

        // Mock `sifman 07h` (`sceSifSetDma`): record caller's `sdd` & `OTHER_DATA`
        // packet words, verify the pending SMCOM packet was already dispatched, then
        // simulate EE's `REND` reply (`0x8000_0008`) into `SMCOM` + `DICR2.27`.
        let mut s_dma = Assembler::new(0x001D_9000);
        s_dma.li32(reg::T0, log);
        s_dma.sw(reg::A0, reg::T0, 8); // sdd ptr
        s_dma.lw(reg::T1, reg::A0, 0); // pkt src ptr
        s_dma.nop();
        s_dma.sw(reg::T1, reg::T0, 12);
        s_dma.lw(reg::T2, reg::T1, 8); // cid
        s_dma.lw(reg::T3, reg::T1, 28); // rd
        s_dma.lw(reg::T4, reg::T1, 32); // src
        s_dma.lw(reg::T5, reg::T1, 36); // dest
        s_dma.lw(reg::T6, reg::T1, 40); // size
        s_dma.sw(reg::T2, reg::T0, 16);
        s_dma.sw(reg::T3, reg::T0, 20);
        s_dma.sw(reg::T4, reg::T0, 24);
        s_dma.sw(reg::T5, reg::T0, 28);
        s_dma.sw(reg::T6, reg::T0, 32);
        // Record pending-user-cmd count observed AT THE MOMENT `OTHER_DATA` is sent.
        s_dma.lw(reg::T7, reg::T0, 0);
        s_dma.nop();
        s_dma.sw(reg::T7, reg::T0, 36);
        // Deliver EE `REND` into `SMCOM` and raise `DICR2` bit 27 directly in RAM.
        s_dma.li32(reg::T8, IOP_SIF1_RECV_ADDR);
        s_dma.addiu(reg::T9, reg::ZERO, 48);
        s_dma.sw(reg::T9, reg::T8, 0);
        s_dma.li32(reg::T9, 0x8000_0008);
        s_dma.sw(reg::T9, reg::T8, 8);
        s_dma.li32(reg::T9, 0x8000_000C);
        s_dma.sw(reg::T9, reg::T8, 32);
        // Set DICR2.27 via direct RAM alias (`IOP_DMA_DICR2 & 0x001F_FFFF`) so W1C does not clear it.
        s_dma.li32(reg::T8, IOP_DMA_DICR2 & 0x001F_FFFF);
        s_dma.li32(reg::T9, 1u32 << 27);
        s_dma.sw(reg::T9, reg::T8, 0);
        s_dma.addiu(reg::V0, reg::ZERO, 1);
        s_dma.jr(reg::RA);
        s_dma.nop();
        let s_dma_addr = vm.install_code(0x001D_9000, &s_dma.finish());

        let mut s_nop = Assembler::new(0x001D_9100);
        s_nop.mov(reg::V0, reg::ZERO);
        s_nop.jr(reg::RA);
        s_nop.nop();
        let s_nop_addr = vm.install_code(0x001D_9100, &s_nop.finish());

        for imp in find_magic(&sc_rel.image, sc_base, IMPORT_MAGIC) {
            let name = export_name(&vm.ram, imp);
            let mut cur = imp + 20;
            while vm.r32(cur) != 0 {
                let idx = vm.r32(cur + 4) & 0xFFFF;
                let target = if name == "sifman" && idx == 0x07 { s_dma_addr } else { s_nop_addr };
                vm.w32(cur, 0x0800_0000 | ((target >> 2) & 0x03FF_FFFF));
                vm.w32(cur + 4, 0);
                cur += 8;
            }
        }

        // User SIFCMD handler for `cid = 0x0000_0042` that records its invocation and payload.
        let mut h_user = Assembler::new(0x001D_9140);
        h_user.li32(reg::T0, log);
        h_user.lw(reg::T1, reg::T0, 0);
        h_user.lw(reg::T2, reg::A0, 16); // payload word 0
        h_user.addiu(reg::T1, reg::T1, 1);
        h_user.sw(reg::T1, reg::T0, 0);
        h_user.sw(reg::T2, reg::T0, 4);
        h_user.jr(reg::RA);
        h_user.nop();
        let h_user_addr = vm.install_code(0x001D_9140, &h_user.finish());

        vm.w32(STATE_SIF_IOP_RECV as u32, IOP_SIF1_RECV_ADDR);
        vm.w32(STATE_SIF_EE_RECV as u32, 0x0046_2EC0);
        assert_eq!(vm.call(fn_add_handler, &[0x0000_0042, h_user_addr, 0, 0]), 0);

        // Plant a sentinel in `STATE_SIFCMD_TX_BUF` and a non-zero `rd->rpcd.paddr`.
        vm.w32(STATE_SIFCMD_TX_BUF as u32, 0xDEAD_BEEF);
        let rd = SCRATCH_BASE + 0xD00;
        vm.w32(rd, 0x1234_5678);

        // Pre-populate `SMCOM` with a pending EE user packet (`cid = 0x42`, payload `0xCAFE_BABE`)
        // and set `DICR2.27` directly in RAM to simulate an unread SIF1 packet arriving before
        // `sceSifGetOtherData` starts.
        vm.w32(IOP_SIF1_RECV_ADDR, 32);
        vm.w32(IOP_SIF1_RECV_ADDR + 8, 0x0000_0042);
        vm.w32(IOP_SIF1_RECV_ADDR + 16, 0xCAFE_BABE);
        vm.w32(IOP_DMA_DICR2 & 0x001F_FFFF, 1u32 << 27);
        vm.w32(IOP_DMA_SIF1 + 8, 0);

        assert_eq!(vm.call(fn_get_other, &[rd, 0x00BE_0800, 0x0009_0638, 0x0400]), 0);

        // Pending SMCOM packet was dispatched BEFORE `OTHER_DATA` was sent.
        assert_eq!(vm.r32(log), 1, "pending SMCOM packet must be dispatched, not wiped");
        assert_eq!(vm.r32(log + 4), 0xCAFE_BABE);
        assert_eq!(vm.r32(log + 36), 1, "pending packet must drain before OTHER_DATA TX");
        // `OTHER_DATA` used stack-local buffers rather than shared `STATE_SIFCMD_TX_BUF`.
        assert_eq!(vm.r32(STATE_SIFCMD_TX_BUF as u32), 0xDEAD_BEEF);
        assert_ne!(vm.r32(log + 12), STATE_SIFCMD_TX_BUF as u32);
        assert_eq!(vm.r32(log + 16), 0x8000_000C);
        assert_eq!(vm.r32(log + 20), rd);
        assert_eq!(vm.r32(log + 24), 0x00BE_0800);
        assert_eq!(vm.r32(log + 28), 0x0009_0638);
        assert_eq!(vm.r32(log + 32), 0x0400);
        // `rd->rpcd.paddr` cleared and IOP DMA ch 10 re-armed.
        assert_eq!(vm.r32(rd), 0);
        assert_eq!(vm.r32(IOP_DMA_SIF1 + 8), 0x0100_0700);
    }

    #[test]
    fn sifcmd_bind_and_call_rpc_to_ee_and_check_stat_rpc() {
        use crate::iop_kernel::build_sifcmd_irx;
        use crate::iop_state::{
            IOP_DMA_DICR2, IOP_SIF1_RECV_ADDR, STATE_SIF_EE_RECV, STATE_SIF_IOP_RECV,
        };

        let mut vm = IopTestVm::new();
        let sc_base = 0x0003_8000u32;
        let sc_rel = relocate_irx_elf(&build_sifcmd_irx(), sc_base).expect("SIFCMD relocates");
        vm.ram[sc_base as usize..sc_base as usize + sc_rel.image.len()]
            .copy_from_slice(&sc_rel.image);

        let sc_exp = find_magic(&sc_rel.image, sc_base, EXPORT_MAGIC)[0];
        let fn_bind_rpc = vm.r32(sc_exp + 20 + 0x0F * 4);
        let fn_call_rpc = vm.r32(sc_exp + 20 + 0x10 * 4);
        let fn_check_stat = vm.r32(sc_exp + 20 + 0x12 * 4);

        let log = SCRATCH_BASE + 0xC00;
        let cd = SCRATCH_BASE + 0xD00;
        let send_buf = SCRATCH_BASE + 0xD80;
        let recv_buf = SCRATCH_BASE + 0xE00;
        let ee_srv = 0x0046_6018u32;
        let ee_buff = 0x0046_6080u32;
        let ee_cbuff = 0x0046_60C0u32;

        // End callback recording `(end_count, end_param)` into `log + 0x40..0x48`.
        let mut h_end = Assembler::new(0x001D_9200);
        h_end.li32(reg::T0, log);
        h_end.lw(reg::T1, reg::T0, 0x40);
        h_end.nop();
        h_end.addiu(reg::T1, reg::T1, 1);
        h_end.sw(reg::T1, reg::T0, 0x40);
        h_end.sw(reg::A0, reg::T0, 0x44);
        h_end.jr(reg::RA);
        h_end.nop();
        let h_end_addr = vm.install_code(0x001D_9200, &h_end.finish());

        // Mock `sifman 07h` (`sceSifSetDma`):
        // - Records `count` ($a1) at `log + 0`, descriptor 0 `(src, dst, size)` at `log + 4..16`,
        //   and the SIF packet's `(psize_dsize, dest, cid, client, word8, word9, server)` at
        //   `log + 16..44`.
        // - Unless `log[+0x3C] != 0` (used to test `SIF_RPC_M_NOWAIT` pending state), immediately
        //   delivers a matching EE `REND` (`0x8000_0008`) into `SMCOM` and sets `DICR2.27`.
        let mut s_dma = Assembler::new(0x001D_9000);
        let dma_one_desc = s_dma.new_label();
        let dma_no_reply = s_dma.new_label();
        let dma_not_bind = s_dma.new_label();
        s_dma.li32(reg::T0, log);
        s_dma.sw(reg::A1, reg::T0, 0); // count
        s_dma.lw(reg::T1, reg::A0, 0);
        s_dma.lw(reg::T2, reg::A0, 4);
        s_dma.lw(reg::T3, reg::A0, 8);
        s_dma.sw(reg::T1, reg::T0, 4);
        s_dma.sw(reg::T2, reg::T0, 8);
        s_dma.sw(reg::T3, reg::T0, 12);
        // Locate command packet descriptor (desc 0 if count == 1, else desc 1 at A0 + 16).
        s_dma.addiu(reg::T4, reg::ZERO, 1);
        s_dma.beq(reg::A1, reg::T4, dma_one_desc);
        s_dma.nop();
        s_dma.lw(reg::T1, reg::A0, 16); // desc[1].src = CALL pkt
        s_dma.nop();
        s_dma.bind(dma_one_desc);
        s_dma.lw(reg::T2, reg::T1, 0); // psize | (dsize << 8)
        s_dma.lw(reg::T3, reg::T1, 4); // dest
        s_dma.lw(reg::T4, reg::T1, 8); // cid
        s_dma.lw(reg::T5, reg::T1, 28); // client
        s_dma.lw(reg::T6, reg::T1, 32); // sid or rpc_number
        s_dma.lw(reg::T7, reg::T1, 36); // send_size
        s_dma.lw(reg::T8, reg::T1, 52); // server (for CALL)
        s_dma.sw(reg::T2, reg::T0, 16);
        s_dma.sw(reg::T3, reg::T0, 20);
        s_dma.sw(reg::T4, reg::T0, 24);
        s_dma.sw(reg::T5, reg::T0, 28);
        s_dma.sw(reg::T6, reg::T0, 32);
        s_dma.sw(reg::T7, reg::T0, 36);
        s_dma.sw(reg::T8, reg::T0, 40);
        // Skip synthetic REND when `log[+0x3C] != 0` (NOWAIT test).
        s_dma.lw(reg::T9, reg::T0, 0x3C);
        s_dma.nop();
        s_dma.bne(reg::T9, reg::ZERO, dma_no_reply);
        s_dma.nop();
        // Deliver EE `REND` into `SMCOM` and set `DICR2.27`.
        s_dma.li32(reg::T8, IOP_SIF1_RECV_ADDR);
        s_dma.addiu(reg::T9, reg::ZERO, 48);
        s_dma.sw(reg::T9, reg::T8, 0);
        s_dma.li32(reg::T9, 0x8000_0008);
        s_dma.sw(reg::T9, reg::T8, 8);
        s_dma.sw(reg::T5, reg::T8, 28); // client
        s_dma.sw(reg::T4, reg::T8, 32); // trigger_cid
        s_dma.li32(reg::T9, 0x8000_0009);
        s_dma.bne(reg::T4, reg::T9, dma_not_bind);
        s_dma.nop();
        s_dma.li32(reg::T9, ee_srv);
        s_dma.sw(reg::T9, reg::T8, 36);
        s_dma.li32(reg::T9, ee_buff);
        s_dma.sw(reg::T9, reg::T8, 40);
        s_dma.li32(reg::T9, ee_cbuff);
        s_dma.sw(reg::T9, reg::T8, 44);
        s_dma.bind(dma_not_bind);
        s_dma.li32(reg::T8, IOP_DMA_DICR2 & 0x001F_FFFF);
        s_dma.li32(reg::T9, 1u32 << 27);
        s_dma.sw(reg::T9, reg::T8, 0);
        s_dma.bind(dma_no_reply);
        s_dma.addiu(reg::V0, reg::ZERO, 1);
        s_dma.jr(reg::RA);
        s_dma.nop();
        let s_dma_addr = vm.install_code(0x001D_9000, &s_dma.finish());

        let mut s_nop = Assembler::new(0x001D_91C0);
        s_nop.mov(reg::V0, reg::ZERO);
        s_nop.jr(reg::RA);
        s_nop.nop();
        let s_nop_addr = vm.install_code(0x001D_91C0, &s_nop.finish());

        for imp in find_magic(&sc_rel.image, sc_base, IMPORT_MAGIC) {
            let name = export_name(&vm.ram, imp);
            let mut cur = imp + 20;
            while vm.r32(cur) != 0 {
                let idx = vm.r32(cur + 4) & 0xFFFF;
                let target = if name == "sifman" && idx == 0x07 { s_dma_addr } else { s_nop_addr };
                vm.w32(cur, 0x0800_0000 | ((target >> 2) & 0x03FF_FFFF));
                vm.w32(cur + 4, 0);
                cur += 8;
            }
        }

        vm.w32(STATE_SIF_IOP_RECV as u32, IOP_SIF1_RECV_ADDR);
        vm.w32(STATE_SIF_EE_RECV as u32, 0x0046_2EC0);

        // 1. Unbound client cannot call RPC (`cd->server == 0` -> `-1`).
        assert_eq!(vm.call(fn_call_rpc, &[cd, 1, 0, send_buf]), -1);

        // 2. Blocking `sceSifBindRpc(cd, 0x8000_0400, 0)` binds EE server and populates `cd`.
        assert_eq!(vm.call(fn_bind_rpc, &[cd, 0x8000_0400, 0, 0]), 0);
        assert_eq!(vm.r32(log), 1, "BIND sends 1 SIF0 descriptor");
        assert_eq!(vm.r32(log + 24), 0x8000_0009, "cid == SIF_CMD_RPC_BIND");
        assert_eq!(vm.r32(log + 28), cd);
        assert_eq!(vm.r32(log + 32), 0x8000_0400);
        assert_eq!(vm.r32(cd), 0, "REND clears cd->hdr.pkt_addr");
        assert_eq!(vm.r32(cd + 0x14), ee_buff, "cd->buff populated from REND");
        assert_eq!(vm.r32(cd + 0x18), ee_cbuff, "cd->cbuff populated from REND");
        assert_eq!(vm.r32(cd + 0x24), ee_srv, "cd->server populated from REND");
        assert_eq!(vm.call(fn_check_stat, &[cd, 0, 0, 0]), 0, "idle after blocking bind");

        // 3. Blocking 9-arg `sceSifCallRpc` sends 2 descriptors (`send -> cd->buff`, `CALL -> ee_recv`),
        //    waits for EE `REND`, invokes `end_function(end_param)`, and clears `pkt_addr`.
        let mut caller = Assembler::new(0x001D_9280);
        caller.addiu(reg::SP, reg::SP, -48);
        caller.sw(reg::RA, reg::SP, 44);
        caller.li32(reg::A0, cd);
        caller.addiu(reg::A1, reg::ZERO, 1); // fno = 1
        caller.mov(reg::A2, reg::ZERO); // mode = 0 (blocking)
        caller.li32(reg::A3, send_buf);
        caller.addiu(reg::T0, reg::ZERO, 0x80);
        caller.sw(reg::T0, reg::SP, 16); // ssize = 0x80
        caller.li32(reg::T0, recv_buf);
        caller.sw(reg::T0, reg::SP, 20); // receive
        caller.addiu(reg::T0, reg::ZERO, 0x80);
        caller.sw(reg::T0, reg::SP, 24); // rsize = 0x80
        caller.li32(reg::T0, h_end_addr);
        caller.sw(reg::T0, reg::SP, 28); // end_function
        caller.li32(reg::T0, 0x1357_2468);
        caller.sw(reg::T0, reg::SP, 32); // end_param
        caller.li32(reg::T9, fn_call_rpc);
        caller.jalr(reg::RA, reg::T9);
        caller.nop();
        caller.lw(reg::RA, reg::SP, 44);
        caller.addiu(reg::SP, reg::SP, 48);
        caller.jr(reg::RA);
        caller.nop();
        let caller_addr = vm.install_code(0x001D_9280, &caller.finish());

        assert_eq!(vm.call(caller_addr, &[0, 0, 0, 0]), 0);
        assert_eq!(vm.r32(log), 2, "CALL with payload sends 2 SIF0 descriptors");
        assert_eq!(vm.r32(log + 4), send_buf, "desc 0 src == send_buf");
        assert_eq!(vm.r32(log + 8), ee_buff, "desc 0 dst == cd->buff");
        assert_eq!(vm.r32(log + 12), 0x80, "desc 0 size == ssize");
        assert_eq!(vm.r32(log + 16), 64 | (0x80 << 8), "psize=64 | (ssize<<8)");
        assert_eq!(vm.r32(log + 20), ee_buff, "pkt.dest == cd->buff");
        assert_eq!(vm.r32(log + 24), 0x8000_000A, "cid == SIF_CMD_RPC_CALL");
        assert_eq!(vm.r32(log + 32), 1, "rpc_number == 1");
        assert_eq!(vm.r32(log + 36), 0x80, "send_size == 0x80");
        assert_eq!(vm.r32(log + 40), ee_srv, "server == cd->server");
        assert_eq!(vm.r32(log + 0x40), 1, "end_function invoked once on REND");
        assert_eq!(vm.r32(log + 0x44), 0x1357_2468, "end_param forwarded to end_function");
        assert_eq!(vm.call(fn_check_stat, &[cd, 0, 0, 0]), 0, "idle after blocking call");

        // 4. `SIF_RPC_M_NOWAIT` (`mode = 1`) returns immediately while `sceSifCheckStatRpc` reports busy (`1`).
        vm.w32(log + 0x3C, 1);
        assert_eq!(vm.call(fn_call_rpc, &[cd, 2, 1, 0]), 0);
        assert_eq!(vm.call(fn_check_stat, &[cd, 0, 0, 0]), 1, "busy while NOWAIT REND pending");
    }

    #[test]
    fn threadman_hardware_irq_preempts_busy_spin_thread_and_preserves_full_context() {
        let mut vm = IopTestVm::new();
        let irq_entry = vm.r32(STATE_EXCEP_TABLE as u32);
        assert_ne!(irq_entry, 0, "THREADMAN _start must register STATE_EXCEP_TABLE[0]");

        // Create semaphore `sid` (init=0, max=1).
        let sparam = SCRATCH_BASE + 0x100;
        vm.w32(sparam, 0);
        vm.w32(sparam + 4, 0);
        vm.w32(sparam + 8, 0);
        vm.w32(sparam + 12, 1);
        let sid = vm.call_export("thsemap", 0x04, &[sparam, 0, 0, 0]);
        assert!(sid >= 1, "CreateSema failed: {sid}");

        let flag_addr = SCRATCH_BASE + 0x200;
        let out_addr = SCRATCH_BASE + 0x204;
        vm.w32(flag_addr, 0x5000);
        vm.w32(out_addr, 0);

        let fn_wait_sema = vm.export_fn("thsemap", 0x08);
        let fn_isig_sema = vm.export_fn("thsemap", 0x07);

        // High-priority worker thread B (prio 29): waits on `sid`, clears `*flag = 0`,
        // clobbers caller-saved registers + HI/LO to prove context isolation, and exits.
        let mut th_b = Assembler::new(0x001D_A000);
        th_b.addiu(reg::SP, reg::SP, -24);
        th_b.sw(reg::RA, reg::SP, 16);
        th_b.addiu(reg::A0, reg::ZERO, sid as i16);
        th_b.li32(reg::T9, fn_wait_sema);
        th_b.jalr(reg::RA, reg::T9);
        th_b.nop();
        th_b.li32(reg::T0, flag_addr);
        th_b.sw(reg::ZERO, reg::T0, 0);
        th_b.li32(reg::T0, 0xBAD0_0001);
        th_b.li32(reg::T1, 0xBAD0_0002);
        th_b.mthi(reg::T0);
        th_b.mtlo(reg::T1);
        th_b.lw(reg::RA, reg::SP, 16);
        th_b.addiu(reg::SP, reg::SP, 24);
        th_b.jr(reg::RA);
        th_b.nop();
        let th_b_addr = vm.install_code(0x001D_A000, &th_b.finish());

        // Lower-priority spinning thread A (prio 30): loads sentinel values into
        // `$t0`, `$t1`, `$s0`, `HI`, `LO`, spins on `while (*flag != 0) {}`, then
        // verifies every sentinel survived preemption and writes `0x1337_C0DE`.
        let mut th_a = Assembler::new(0x001D_A100);
        th_a.li32(reg::T0, 0x1122_3344);
        th_a.li32(reg::T1, 0x5566_7788);
        th_a.li32(reg::S0, 0x99AA_BBCC);
        th_a.mthi(reg::T0);
        th_a.mtlo(reg::T1);
        th_a.li32(reg::S1, flag_addr);
        let spin_loop_pc = th_a.current_addr();
        let spin_loop = th_a.here();
        th_a.lw(reg::T2, reg::S1, 0);
        th_a.nop();
        th_a.bne(reg::T2, reg::ZERO, spin_loop);
        th_a.nop();
        // Verify registers + HI/LO preserved across IRQ preemption.
        let fail = th_a.new_label();
        th_a.li32(reg::T3, 0x1122_3344);
        th_a.bne(reg::T0, reg::T3, fail);
        th_a.nop();
        th_a.mfhi(reg::T4);
        th_a.bne(reg::T4, reg::T3, fail);
        th_a.nop();
        th_a.li32(reg::T3, 0x5566_7788);
        th_a.bne(reg::T1, reg::T3, fail);
        th_a.nop();
        th_a.mflo(reg::T4);
        th_a.bne(reg::T4, reg::T3, fail);
        th_a.nop();
        th_a.li32(reg::T3, 0x99AA_BBCC);
        th_a.bne(reg::S0, reg::T3, fail);
        th_a.nop();
        th_a.li32(reg::T5, out_addr);
        th_a.li32(reg::T6, 0x1337_C0DE);
        th_a.sw(reg::T6, reg::T5, 0);
        th_a.bind(fail);
        th_a.jr(reg::RA);
        th_a.nop();
        let th_a_addr = vm.install_code(0x001D_A100, &th_a.finish());

        // IRQ 14 handler (`STATE_INTR_TABLE[14]`): calls `iSignalSema(sid)`.
        let mut isr = Assembler::new(0x001D_A200);
        isr.addiu(reg::SP, reg::SP, -24);
        isr.sw(reg::RA, reg::SP, 16);
        isr.li32(reg::T9, fn_isig_sema);
        isr.jalr(reg::RA, reg::T9);
        isr.nop();
        isr.lw(reg::RA, reg::SP, 16);
        isr.addiu(reg::SP, reg::SP, 24);
        isr.jr(reg::RA);
        isr.nop();
        let isr_addr = vm.install_code(0x001D_A200, &isr.finish());
        vm.w32(STATE_INTR_TABLE as u32 + 14 * 8, isr_addr);
        vm.w32(STATE_INTR_TABLE as u32 + 14 * 8 + 4, sid as u32);

        // Create and start Thread B (prio 29) -> blocks on `WaitSema(sid)`.
        let tp = SCRATCH_BASE + 0x300;
        vm.w32(tp, 0x0200_0000);
        vm.w32(tp + 4, 0);
        vm.w32(tp + 8, th_b_addr);
        vm.w32(tp + 12, 0x800);
        vm.w32(tp + 16, 29);
        let tid_b = vm.call_export("thbase", 0x04, &[tp, 0, 0, 0]);
        assert!(tid_b >= 2);
        assert_eq!(vm.call_export("thbase", 0x06, &[tid_b as u32, 0, 0, 0]), 0);

        // Create Thread A (prio 30), enable `COP0.SR = 0x0401`, and start it.
        vm.w32(tp + 8, th_a_addr);
        vm.w32(tp + 16, 30);
        let tid_a = vm.call_export("thbase", 0x04, &[tp, 0, 0, 0]);
        assert!(tid_a >= 2);
        vm.cop0_sr = 0x0401;
        vm.regs[reg::A0 as usize] = tid_a as u32;
        vm.regs[reg::A1 as usize] = 0;
        vm.regs[reg::RA as usize] = HALT_RA;
        let fn_start = vm.export_fn("thbase", 0x06);
        vm.pc = fn_start;
        vm.next_pc = fn_start + 4;
        vm.load_delay = None;

        // Run until Thread A is actively spinning inside `spin_loop` with `SR == 0x0401`.
        for _ in 0..5_000 {
            vm.step();
            if vm.pc == spin_loop_pc {
                break;
            }
        }
        assert_eq!(vm.pc, spin_loop_pc, "Thread A must reach busy-wait loop");
        assert_eq!(vm.cop0_sr, 0x0401, "Thread A must run with IM2 | IEc enabled");
        assert_eq!(vm.r32(STATE_TH_CUR_TID as u32), tid_a as u32);

        // Deliver hardware R3000A Interrupt (ExcCode 0) for unmasked IRQ 14!
        wr32(&mut vm.ram, (IOP_I_STAT & 0x001F_FFFF) as usize, 1u32 << 14);
        vm.w32(IOP_I_MASK, 1u32 << 14);
        vm.cop0_epc = vm.pc;
        vm.cop0_sr = 0x0404; // hardware shifts IEc -> IEp, clears IEc
        vm.pc = irq_entry;
        vm.next_pc = irq_entry + 4;
        vm.load_delay = None;

        // Run until both Thread B and Thread A finish and return to Thread 1 (`HALT_RA`).
        for _ in 0..20_000 {
            if vm.pc == HALT_RA {
                break;
            }
            vm.step();
        }
        assert_eq!(vm.pc, HALT_RA, "Thread A and B must complete and return to Thread 1");
        assert_eq!(vm.r32(flag_addr), 0, "preempting Thread B must clear flag");
        assert_eq!(
            vm.r32(out_addr),
            0x1337_C0DE,
            "Thread A must exit spin loop with all GPRs and HI/LO preserved"
        );
        assert_eq!(vm.cop0_sr, 0x0401, "COP0.SR must return to IM2 | IEc after preemption");
        assert_eq!(vm.r32(IOP_I_STAT), 0, "I_STAT bit 14 must be cleared");
    }

    #[test]
    fn threadman_systime_tracks_32bit_timer5_with_64bit_wraparound_and_reserves_timer5() {
        let mut vm = IopTestVm::new();
        // Load `TIMEMANI` so we can verify `AllocHardTimer` skips Timer 5.
        let mut linker = LoadCoreLinker::default();
        for (_, exp) in &vm.exports {
            assert!(linker.register_export(&mut vm.ram, *exp));
        }
        let timr_elf = build_timemani_irx();
        let rel = relocate_irx_elf(&timr_elf, 0x0002_E000).expect("TIMEMANI relocate");
        vm.ram[0x0002_E000..0x0002_E000 + rel.image.len()].copy_from_slice(&rel.image);
        for exp in find_magic(&rel.image, 0x0002_E000, EXPORT_MAGIC) {
            assert!(linker.register_export(&mut vm.ram, exp));
            vm.exports.push((export_name(&vm.ram, exp), exp));
        }
        for imp in find_magic(&rel.image, 0x0002_E000, IMPORT_MAGIC) {
            assert!(linker.link_import(&mut vm.ram, imp) > 0);
        }
        assert_eq!(vm.call(rel.entry_addr, &[0, 0, 0, 0]), 0);

        // `THREADMAN._start` must reserve bit 5 in `STATE_TIMR_ALLOC_MASK`.
        assert_ne!(vm.r32(STATE_TIMR_ALLOC_MASK as u32) & (1 << 5), 0);
        assert_eq!(vm.call_export("timrman", 0x04, &[1, 32, 1, 0]), 3);
        assert_eq!(vm.call_export("timrman", 0x04, &[1, 32, 1, 0]), 4);
        assert_eq!(
            vm.call_export("timrman", 0x04, &[1, 32, 1, 0]),
            -1,
            "Timer 5 must remain reserved for THREADMAN system clock"
        );

        // Advance Timer 5 to `0xFFFF_FF00` and read via `GetSystemTime`.
        let clk_ptr = SCRATCH_BASE + 0x400;
        vm.tmr5_count = 0xFFFF_FF00;
        assert_eq!(vm.call_export("thbase", 0x22, &[clk_ptr, 0, 0, 0]), 0);
        assert_eq!(vm.r32(clk_ptr), 0xFFFF_FF00);
        assert_eq!(vm.r32(clk_ptr + 4), 0);
        assert_eq!(vm.call_export("thbase", 0x2B, &[0, 0, 0, 0]) as u32, 0xFFFF_FF00);

        // Wrap Timer 5 past 2^32 (`+0x300` ticks -> `0x0000_0200`) and verify
        // 64-bit carry into `STATE_TH_SYSTIME_HI` via `GetSystemTimeLow` + `GetSystemTime`.
        vm.tmr5_count = 0x0000_0200;
        assert_eq!(vm.call_export("thbase", 0x2B, &[0, 0, 0, 0]) as u32, 0x0000_0200);
        assert_eq!(vm.call_export("thbase", 0x22, &[clk_ptr, 0, 0, 0]), 0);
        assert_eq!(vm.r32(clk_ptr), 0x0000_0200);
        assert_eq!(vm.r32(clk_ptr + 4), 1);

        // Advance Timer 5 by 1 second (36,864,000 ticks) and verify `lbl_tick`
        // syncs `STATE_TH_SYSTIME_LO/HI` to exact Timer 5 delta (not +128).
        vm.tmr5_count = vm.tmr5_count.wrapping_add(36_864_000);
        vm.call(vm.tick_fn, &[0, 0, 0, 0]);
        assert_eq!(vm.r32(STATE_TH_SYSTIME_LO as u32), 0x0000_0200 + 36_864_000);
        assert_eq!(vm.r32(STATE_TH_SYSTIME_HI as u32), 1);
    }

    #[test]
    fn threadman_irq_handler_keeps_iec_masked_and_intr_depth_nonzero_across_resched() {
        let mut vm = IopTestVm::new();
        let irq_entry = vm.r32(STATE_EXCEP_TABLE as u32);
        assert_ne!(irq_entry, 0);

        // Register a DMA ch 4 (SPU1) IRQ handler via `STATE_DMA_INTR_TABLE` that:
        // 1. Invokes a non-`i` THREADMAN service (`WakeupThread` on an invalid tid,
        //    which exits via `lbl_ret_if_t8_reenable_iec` -> `lbl_ret_reenable_iec`),
        // 2. Records `(STATE_INTR_DEPTH, COP0.SR & 1)` after that call, and
        // 3. Signals `iWakeupThread(tid_b)` to trigger preemption in `lbl_resched_from_irq`.
        let fn_sleep = vm.export_fn("thbase", 0x18);
        let fn_wake = vm.export_fn("thbase", 0x19);
        let fn_iwake = vm.export_fn("thbase", 0x1A);

        let flag_addr = SCRATCH_BASE + 0x200;
        let obs_depth_addr = SCRATCH_BASE + 0x204;
        let obs_iec_addr = SCRATCH_BASE + 0x208;
        let out_b_addr = SCRATCH_BASE + 0x20C;
        vm.w32(flag_addr, 1);
        vm.w32(obs_depth_addr, 0);
        vm.w32(obs_iec_addr, 0xFFFF);
        vm.w32(out_b_addr, 0);

        // Thread B (prio 29): SleepThread(), then write `0xBEEF_CAFE` and clear flag.
        let mut th_b = Assembler::new(0x001D_B000);
        th_b.addiu(reg::SP, reg::SP, -24);
        th_b.sw(reg::RA, reg::SP, 16);
        th_b.li32(reg::T9, fn_sleep);
        th_b.jalr(reg::RA, reg::T9);
        th_b.nop();
        th_b.li32(reg::T0, out_b_addr);
        th_b.li32(reg::T1, 0xBEEF_CAFE);
        th_b.sw(reg::T1, reg::T0, 0);
        th_b.li32(reg::T0, flag_addr);
        th_b.sw(reg::ZERO, reg::T0, 0);
        th_b.lw(reg::RA, reg::SP, 16);
        th_b.addiu(reg::SP, reg::SP, 24);
        th_b.jr(reg::RA);
        th_b.nop();
        let th_b_addr = vm.install_code(0x001D_B000, &th_b.finish());

        // Thread A (prio 30): spin until flag == 0.
        let mut th_a = Assembler::new(0x001D_B100);
        th_a.li32(reg::T0, flag_addr);
        let spin_pc = th_a.current_addr();
        let spin_lbl = th_a.here();
        th_a.lw(reg::T1, reg::T0, 0);
        th_a.nop();
        th_a.bne(reg::T1, reg::ZERO, spin_lbl);
        th_a.nop();
        th_a.jr(reg::RA);
        th_a.nop();
        let th_a_addr = vm.install_code(0x001D_B100, &th_a.finish());

        let tp = SCRATCH_BASE + 0x300;
        vm.w32(tp, 0x0200_0000);
        vm.w32(tp + 4, 0);
        vm.w32(tp + 8, th_b_addr);
        vm.w32(tp + 12, 0x800);
        vm.w32(tp + 16, 29);
        let tid_b = vm.call_export("thbase", 0x04, &[tp, 0, 0, 0]);
        assert!(tid_b >= 2);
        assert_eq!(vm.call_export("thbase", 0x06, &[tid_b as u32, 0, 0, 0]), 0);

        // Callback registered on `STATE_INTR_TABLE[14]`: calls `WakeupThread(-1)`
        // (which hits `lbl_ret_reenable_iec`), observes `STATE_INTR_DEPTH` & `IEc`,
        // manually forces `IEc = 1` (simulating a rogue callback) before returning,
        // and wakes `tid_b` so `lbl_resched_from_irq` must mask `IEc` again!
        let mut isr = Assembler::new(0x001D_B200);
        isr.addiu(reg::SP, reg::SP, -24);
        isr.sw(reg::RA, reg::SP, 16);
        isr.addiu(reg::A0, reg::ZERO, -1);
        isr.li32(reg::T9, fn_wake);
        isr.jalr(reg::RA, reg::T9);
        isr.nop();
        isr.lw(reg::T0, reg::ZERO, STATE_INTR_DEPTH);
        isr.mfc0(reg::T1, cop0::STATUS);
        isr.li32(reg::T2, obs_depth_addr);
        isr.sw(reg::T0, reg::T2, 0);
        isr.andi(reg::T1, reg::T1, 1);
        isr.li32(reg::T2, obs_iec_addr);
        isr.sw(reg::T1, reg::T2, 0);
        isr.li32(reg::A0, tid_b as u32);
        isr.li32(reg::T9, fn_iwake);
        isr.jalr(reg::RA, reg::T9);
        isr.nop();
        // Force IEc = 1 on return to prove `lbl_irq_handler` re-masks IEc before
        // dropping `STATE_INTR_DEPTH` to 0 and entering `lbl_resched_from_irq`.
        isr.mfc0(reg::T1, cop0::STATUS);
        isr.nop();
        isr.ori(reg::T1, reg::T1, 1);
        isr.mtc0(reg::T1, cop0::STATUS);
        isr.nop();
        isr.lw(reg::RA, reg::SP, 16);
        isr.addiu(reg::SP, reg::SP, 24);
        isr.jr(reg::RA);
        isr.nop();
        let isr_addr = vm.install_code(0x001D_B200, &isr.finish());
        vm.w32(STATE_INTR_TABLE as u32 + 14 * 8, isr_addr);
        vm.w32(STATE_INTR_TABLE as u32 + 14 * 8 + 4, 0);

        vm.w32(tp + 8, th_a_addr);
        vm.w32(tp + 16, 30);
        let tid_a = vm.call_export("thbase", 0x04, &[tp, 0, 0, 0]);
        assert!(tid_a >= 2);
        vm.cop0_sr = 0x0401;
        vm.regs[reg::A0 as usize] = tid_a as u32;
        vm.regs[reg::A1 as usize] = 0;
        vm.regs[reg::RA as usize] = HALT_RA;
        let fn_start = vm.export_fn("thbase", 0x06);
        vm.pc = fn_start;
        vm.next_pc = fn_start + 4;
        vm.load_delay = None;

        for _ in 0..5_000 {
            vm.step();
            if vm.pc == spin_pc {
                break;
            }
        }
        assert_eq!(vm.pc, spin_pc);

        // Deliver IRQ 14 and watch every instruction after `STATE_INTR_DEPTH` drops
        // to 0 until `Thread B` starts executing: `IEc` must NEVER be 1 during the switch.
        wr32(&mut vm.ram, (IOP_I_STAT & 0x001F_FFFF) as usize, 1u32 << 14);
        vm.w32(IOP_I_MASK, 1u32 << 14);
        vm.cop0_epc = vm.pc;
        vm.cop0_sr = 0x0404;
        vm.pc = irq_entry;
        vm.next_pc = irq_entry + 4;
        vm.load_delay = None;

        let mut saw_tid_b_switch = false;
        let mut iec_during_resched = false;
        for _ in 0..20_000 {
            if vm.pc == HALT_RA {
                break;
            }
            if !saw_tid_b_switch
                && vm.r32(STATE_TH_CUR_TID as u32) == tid_b as u32
                && vm.pc < 0x001D_0000
            {
                saw_tid_b_switch = true;
                if (vm.cop0_sr & 1) != 0 {
                    iec_during_resched = true;
                }
            }
            vm.step();
        }
        assert_eq!(vm.pc, HALT_RA);
        assert!(saw_tid_b_switch);
        assert!(!iec_during_resched, "IEc must remain 0 during lbl_resched_from_irq switch");
        assert!(vm.r32(obs_depth_addr) >= 1, "STATE_INTR_DEPTH must stay >= 1 inside ISR");
        assert_eq!(
            vm.r32(obs_iec_addr),
            0,
            "lbl_ret_reenable_iec must not re-enable IEc while STATE_INTR_DEPTH > 0"
        );
        assert_eq!(vm.r32(out_b_addr), 0xBEEF_CAFE);
        assert_eq!(vm.r32(STATE_INTR_DEPTH as u32), 0);
    }

    #[test]
    fn cdvdfsv_ncmd_0d_sce_cd_read_iopm_forwards_to_cdvdman_read_into_iop_ram() {
        let mut vm = IopTestVm::new();
        let cdvdfsv_base = 0x0003_0000u32;
        let rel = relocate_irx_elf(&crate::iop_modules::build_cdvdfsv_irx(), cdvdfsv_base)
            .expect("CDVDFSV relocates");
        vm.ram[cdvdfsv_base as usize..cdvdfsv_base as usize + rel.image.len()]
            .copy_from_slice(&rel.image);

        let rec_addr = SCRATCH_BASE + 0x500;
        let ncmd_fn_slot = SCRATCH_BASE + 0x520;
        vm.w32(ncmd_fn_slot, 0);

        // Stub `sysmem 04h` (`AllocSysMemory`): bump-alloc from `SCRATCH_BASE + 0x800`.
        let bump_ptr = SCRATCH_BASE + 0x524;
        vm.w32(bump_ptr, SCRATCH_BASE + 0x800);
        let mut s_alloc = Assembler::new(0x001D_C000);
        s_alloc.li32(reg::T0, bump_ptr);
        s_alloc.lw(reg::V0, reg::T0, 0);
        s_alloc.nop();
        s_alloc.addu(reg::T1, reg::V0, reg::A1);
        s_alloc.addiu(reg::T1, reg::T1, 15);
        s_alloc.li32(reg::T2, !15u32);
        s_alloc.and(reg::T1, reg::T1, reg::T2);
        s_alloc.sw(reg::T1, reg::T0, 0);
        s_alloc.jr(reg::RA);
        s_alloc.nop();
        let s_alloc_addr = vm.install_code(0x001D_C000, &s_alloc.finish());

        // Stub `sifcmd 11h` (`sceSifRegisterRpc`): record `func` ($a2) when `sid` ($a1) == 0x8000_0595.
        let mut s_reg = Assembler::new(0x001D_C080);
        let reg_skip = s_reg.new_label();
        s_reg.li32(reg::T0, 0x8000_0595);
        s_reg.bne(reg::A1, reg::T0, reg_skip);
        s_reg.nop();
        s_reg.li32(reg::T1, ncmd_fn_slot);
        s_reg.sw(reg::A2, reg::T1, 0);
        s_reg.bind(reg_skip);
        s_reg.jr(reg::RA);
        s_reg.nop();
        let s_reg_addr = vm.install_code(0x001D_C080, &s_reg.finish());

        // Stub `cdvdman 06h` (`sceCdRead`): record `(lbn, sectors, iop_buf)` and write marker into `iop_buf`.
        let mut s_read = Assembler::new(0x001D_C100);
        s_read.li32(reg::T0, rec_addr);
        s_read.sw(reg::A0, reg::T0, 0);
        s_read.sw(reg::A1, reg::T0, 4);
        s_read.sw(reg::A2, reg::T0, 8);
        s_read.li32(reg::T1, 0x5448_5053); // "THPS"
        s_read.sw(reg::T1, reg::A2, 0);
        s_read.addiu(reg::V0, reg::ZERO, 1);
        s_read.jr(reg::RA);
        s_read.nop();
        let s_read_addr = vm.install_code(0x001D_C100, &s_read.finish());

        // Stub no-op returning 0 for other imports.
        let mut s_nop = Assembler::new(0x001D_C180);
        s_nop.mov(reg::V0, reg::ZERO);
        s_nop.jr(reg::RA);
        s_nop.nop();
        let s_nop_addr = vm.install_code(0x001D_C180, &s_nop.finish());

        for imp in find_magic(&rel.image, cdvdfsv_base, IMPORT_MAGIC) {
            let name = export_name(&vm.ram, imp);
            let mut cur = imp + 20;
            while vm.r32(cur) != 0 {
                let idx = vm.r32(cur + 4) & 0xFFFF;
                let target = match (name.as_str(), idx) {
                    ("sysmem", 0x04) => s_alloc_addr,
                    ("sifcmd", 0x11) => s_reg_addr,
                    ("cdvdman", 0x06) => s_read_addr,
                    ("thbase", i) => vm.export_fn("thbase", i as usize),
                    _ => s_nop_addr,
                };
                vm.w32(cur, 0x0800_0000 | ((target >> 2) & 0x03FF_FFFF));
                vm.w32(cur + 4, 0);
                cur += 8;
            }
        }

        let _ = vm.call(rel.entry_addr, &[0, 0, 0, 0]);
        let ncmd_fn = vm.r32(ncmd_fn_slot);
        assert_ne!(ncmd_fn, 0, "CDVDFSV must register SID 0x8000_0595");

        // Invoke `fno = 0x0D` (`sceCdReadIOPm`): `{ lbn=1234, sectors=192, iop_buf=dst }`.
        let rpc_buf = SCRATCH_BASE + 0x600;
        let iop_dst = SCRATCH_BASE + 0x700;
        vm.w32(rpc_buf, 1234);
        vm.w32(rpc_buf + 4, 192);
        vm.w32(rpc_buf + 8, iop_dst);
        vm.w32(rpc_buf + 12, 0);
        vm.w32(iop_dst, 0);
        let ret_ptr = vm.call(ncmd_fn, &[0x0D, rpc_buf, 16, 0]) as u32;
        assert_eq!(ret_ptr, rpc_buf);
        assert_eq!(vm.r32(rpc_buf), 1, "sceCdReadIOPm must return 1");
        assert_eq!(vm.r32(rec_addr), 1234, "lbn forwarded to CDVDMAN 06h");
        assert_eq!(vm.r32(rec_addr + 4), 192, "sectors forwarded to CDVDMAN 06h");
        assert_eq!(vm.r32(rec_addr + 8), iop_dst, "iop_buf forwarded directly to CDVDMAN 06h");
        assert_eq!(vm.r32(iop_dst), 0x5448_5053, "data landed directly in IOP RAM");
    }

    #[test]
    fn threadman_idle_fast_tick_skips_cop0_until_next_expiration_and_clears_when_empty() {
        let mut vm = IopTestVm::new();
        vm.cop0_sr = 0x0401;
        vm.tmr5_count = 1_000;

        // Initial full tick syncs systime and observes zero active timers.
        vm.call(vm.tick_fn, &[0, 0, 0, 0]);
        assert_eq!(vm.r32(STATE_TH_HAS_TIMERS as u32), 0);
        assert_eq!(vm.r32(STATE_TH_NEXT_EXP_LO as u32), 0);
        assert_eq!(vm.r32(STATE_TH_NEXT_EXP_HI as u32), 0);

        // Register a one-shot alarm 500 ticks in the future that writes a marker.
        let marker = SCRATCH_BASE + 0x500;
        vm.w32(marker, 0);
        let mut cb = Assembler::new(0x001D_D000);
        cb.addiu(reg::T0, reg::ZERO, 0x1234);
        cb.sw(reg::T0, reg::A0, 0);
        cb.mov(reg::V0, reg::ZERO); // one-shot
        cb.jr(reg::RA);
        cb.nop();
        let cb_addr = vm.install_code(0x001D_D000, &cb.finish());

        let clk = SCRATCH_BASE + 0x510;
        vm.w32(clk, 500);
        vm.w32(clk + 4, 0);
        assert_eq!(vm.call_export("thbase", 0x23, &[clk, cb_addr, marker, 0]), 0);
        assert_eq!(vm.r32(STATE_TH_HAS_TIMERS as u32), 1);
        assert_eq!(vm.r32(STATE_TH_NEXT_EXP_LO as u32), 0);

        // First fast idle tick computes and caches exact `next_exp = 1500`.
        vm.call(vm.tick_fn, &[1, 0, 0, 0]);
        assert_eq!(vm.r32(STATE_TH_HAS_TIMERS as u32), 1);
        assert_eq!(vm.r32(STATE_TH_NEXT_EXP_LO as u32), 1_500);
        assert_eq!(vm.r32(marker), 0);

        // Advance Timer 5 to 1499 (< 1500): fast idle tick (`$a0 = 1`) must return
        // early without mutating `STATE_TH_SYSTIME_LO` or touching COP0.STATUS.
        vm.tmr5_count = 1_499;
        let saved_systime = vm.r32(STATE_TH_SYSTIME_LO as u32);
        vm.cop0_sr = 0x0401;
        vm.call(vm.tick_fn, &[1, 0, 0, 0]);
        assert_eq!(vm.r32(STATE_TH_SYSTIME_LO as u32), saved_systime);
        assert_eq!(vm.cop0_sr, 0x0401);
        assert_eq!(vm.r32(marker), 0);

        // Advance Timer 5 to 1500 (== next_exp): alarm fires, and the subsequent
        // rescan tick clears `STATE_TH_HAS_TIMERS` back to 0.
        vm.tmr5_count = 1_500;
        vm.call(vm.tick_fn, &[1, 0, 0, 0]);
        assert_eq!(vm.r32(marker), 0x1234);
        vm.call(vm.tick_fn, &[1, 0, 0, 0]);
        assert_eq!(vm.r32(STATE_TH_HAS_TIMERS as u32), 0);
        assert_eq!(vm.r32(STATE_TH_NEXT_EXP_LO as u32), 0);
    }

    #[test]
    fn vblank_poll_dispatches_sif1_ch10_and_irq_handler_ticks_due_timers() {
        let mut vm = IopTestVm::new();
        let vblank_entry = vm.load_irx(0x0002_6000, &build_vblank_irx());
        assert_eq!(vm.call(vblank_entry, &[0, 0, 0, 0]), 0);
        let poll_fn = vm.r32(STATE_VBLANK_POLL_FN as u32);
        let irq_entry = vm.r32(STATE_EXCEP_TABLE as u32);
        assert_ne!(poll_fn, 0);
        assert_ne!(irq_entry, 0);

        // Install a SIF1 DMA callback that records `(call_count, STATE_INTR_DEPTH, arg)`.
        let sif_log = SCRATCH_BASE + 0x600;
        vm.w32(sif_log, 0);
        vm.w32(sif_log + 4, 0);
        vm.w32(sif_log + 8, 0);
        let mut sif_cb = Assembler::new(0x001D_E000);
        sif_cb.li32(reg::T0, sif_log);
        sif_cb.lw(reg::T1, reg::T0, 0);
        sif_cb.lw(reg::T2, reg::ZERO, STATE_INTR_DEPTH);
        sif_cb.addiu(reg::T1, reg::T1, 1);
        sif_cb.sw(reg::T1, reg::T0, 0);
        sif_cb.sw(reg::T2, reg::T0, 4);
        sif_cb.sw(reg::A0, reg::T0, 8);
        sif_cb.jr(reg::RA);
        sif_cb.nop();
        let sif_cb_addr = vm.install_code(0x001D_E000, &sif_cb.finish());
        vm.w32(STATE_SIF_DMA_CB_FN as u32, sif_cb_addr);
        vm.w32(STATE_SIF_DMA_CB_ARG as u32, 0x51F1);

        // Trigger IOP DMA IRQ (`I_STAT`/`I_MASK` bit 3) + ch 10 (`DICR2` bit 27 / mask bit 19)
        // with `IOP_DMA_SIF1.CHCR = 0`.
        wr32(&mut vm.ram, (IOP_I_STAT & 0x001F_FFFF) as usize, 1u32 << 3);
        vm.w32(IOP_I_MASK, 1u32 << 3);
        vm.w32(IOP_DMA_DICR2 & 0x001F_FFFF, (1u32 << 27) | (1u32 << 19));
        vm.w32(IOP_DMA_SIF1 + 8, 0);
        vm.call(poll_fn, &[0, 0, 0, 0]);
        assert_eq!(vm.r32(sif_log), 1, "VBLANK poll must dispatch ch 10 SIF1 DMA callback");
        assert_eq!(vm.r32(sif_log + 4), 1, "ch 10 callback must execute with INTR_DEPTH == 1");
        assert_eq!(vm.r32(sif_log + 8), 0x51F1);
        assert_eq!(vm.r32(STATE_INTR_DEPTH as u32), 0);
        assert_eq!(
            vm.r32(IOP_DMA_SIF1 + 8),
            0x0100_0700,
            "VBLANK poll must re-arm IOP DMA ch 10 after SIF1 dispatch"
        );

        // Verify `lbl_irq_handler` ticks due `THREADMAN` timers on IRQ return even without
        // returning to `LOADCORE`'s idle loop.
        vm.tmr5_count = 2_000;
        vm.call(vm.tick_fn, &[0, 0, 0, 0]);
        let alarm_log = SCRATCH_BASE + 0x620;
        vm.w32(alarm_log, 0);
        let mut alarm_cb = Assembler::new(0x001D_E100);
        alarm_cb.addiu(reg::T0, reg::ZERO, 0x4321);
        alarm_cb.sw(reg::T0, reg::A0, 0);
        alarm_cb.mov(reg::V0, reg::ZERO);
        alarm_cb.jr(reg::RA);
        alarm_cb.nop();
        let alarm_cb_addr = vm.install_code(0x001D_E100, &alarm_cb.finish());
        let clk = SCRATCH_BASE + 0x630;
        vm.w32(clk, 100);
        vm.w32(clk + 4, 0);
        assert_eq!(vm.call_export("thbase", 0x23, &[clk, alarm_cb_addr, alarm_log, 0]), 0);

        // Deliver a hardware IRQ (`lbl_irq_handler`) once Timer 5 reaches 2100.
        vm.tmr5_count = 2_100;
        let ret_pc = 0x001D_E200u32;
        let mut ret_stub = Assembler::new(ret_pc);
        ret_stub.jr(reg::RA);
        ret_stub.nop();
        let _ = vm.install_code(ret_pc, &ret_stub.finish());
        vm.cop0_epc = ret_pc;
        vm.cop0_sr = 0x0404; // KUo/IEo/IEp=1, IEc=0 as on MIPS ExcCode 0 entry
        wr32(&mut vm.ram, (IOP_I_STAT & 0x001F_FFFF) as usize, 0);
        vm.w32(IOP_I_MASK, 0);
        vm.regs[reg::RA as usize] = HALT_RA;
        vm.pc = irq_entry;
        vm.next_pc = irq_entry + 4;
        vm.load_delay = None;
        for _ in 0..10_000 {
            if vm.pc == HALT_RA {
                break;
            }
            vm.step();
        }
        assert_eq!(vm.pc, HALT_RA, "IRQ handler must return cleanly to interrupted thread");
        assert_eq!(vm.r32(alarm_log), 0x4321, "lbl_irq_handler must tick due THREADMAN timers");
    }

    #[test]
    fn thbase_2a_and_vpl_fpl_alloc_mask_and_restore_iec() {
        let mut vm = IopTestVm::new();
        vm.cop0_sr = 0x0401;

        let call_observing_mask = |vm: &mut IopTestVm, lib: &str, idx: usize, args: &[u32; 4]| {
            let target = vm.export_fn(lib, idx);
            vm.regs[reg::A0 as usize] = args[0];
            vm.regs[reg::A1 as usize] = args[1];
            vm.regs[reg::A2 as usize] = args[2];
            vm.regs[reg::A3 as usize] = args[3];
            vm.regs[reg::RA as usize] = HALT_RA;
            vm.pc = target;
            vm.next_pc = target.wrapping_add(4);
            vm.load_delay = None;
            let mut saw_masked = false;
            for _ in 0..200_000 {
                if vm.pc == HALT_RA {
                    return (vm.regs[reg::V0 as usize] as i32, saw_masked);
                }
                if (vm.cop0_sr & 1) == 0 {
                    saw_masked = true;
                }
                vm.step();
            }
            panic!("exceeded step budget calling {lib} 0x{idx:02X}");
        };

        // `thbase 2Ah` (fno=42) links cleanly and returns 0.
        assert_eq!(vm.call_export("thbase", 0x2A, &[0, 0, 0, 0]), 0);
        assert_eq!(vm.cop0_sr, 0x0401);

        // `thvpool` AllocateVpl / pAllocateVpl mask IEc and restore on success and errors.
        let param = SCRATCH_BASE + 0x100;
        vm.w32(param, 0);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, 0x200);
        let vpl = vm.call_export("thvpool", 0x04, &[param, 0, 0, 0]) as u32;
        let (blk, m1) = call_observing_mask(&mut vm, "thvpool", 0x06, &[vpl, 32, 0, 0]);
        assert!(blk > 0);
        assert!(m1);
        assert_eq!(vm.cop0_sr, 0x0401);
        let (r, m2) = call_observing_mask(&mut vm, "thvpool", 0x07, &[vpl, 0x200, 0, 0]);
        assert_eq!(r, -427);
        assert!(m2);
        assert_eq!(vm.cop0_sr, 0x0401);
        let (r, m3) = call_observing_mask(&mut vm, "thvpool", 0x06, &[31, 32, 0, 0]);
        assert_eq!(r, -411);
        assert!(m3);
        assert_eq!(vm.cop0_sr, 0x0401);
        assert_eq!(vm.call_export("thvpool", 0x05, &[vpl, 0, 0, 0]), 0);

        // `thfpool` AllocateFpl / pAllocateFpl mask IEc and restore on success and errors,
        // and leave IEc masked when called in interrupt context (`STATE_INTR_DEPTH > 0`).
        vm.w32(param, 0);
        vm.w32(param + 4, 0);
        vm.w32(param + 8, 32);
        vm.w32(param + 12, 1);
        let fpl = vm.call_export("thfpool", 0x04, &[param, 0, 0, 0]) as u32;
        let (fb, m1) = call_observing_mask(&mut vm, "thfpool", 0x06, &[fpl, 0, 0, 0]);
        assert!(fb > 0);
        assert!(m1);
        assert_eq!(vm.cop0_sr, 0x0401);
        let (r, m2) = call_observing_mask(&mut vm, "thfpool", 0x07, &[fpl, 0, 0, 0]);
        assert_eq!(r, -400);
        assert!(m2);
        assert_eq!(vm.cop0_sr, 0x0401);
        let (r, m3) = call_observing_mask(&mut vm, "thfpool", 0x06, &[31, 0, 0, 0]);
        assert_eq!(r, -412);
        assert!(m3);
        assert_eq!(vm.cop0_sr, 0x0401);
        vm.w32(STATE_INTR_DEPTH as u32, 1);
        vm.cop0_sr = 0x0400;
        assert_eq!(vm.call_export("thfpool", 0x08, &[fpl, 0, 0, 0]), -400);
        assert_eq!(vm.cop0_sr, 0x0400, "ipAllocateFpl inside ISR must keep IEc=0");
        vm.w32(STATE_INTR_DEPTH as u32, 0);
        vm.cop0_sr = 0x0401;
        assert_eq!(vm.call_export("thfpool", 0x05, &[fpl, 0, 0, 0]), 0);
    }

    #[test]
    fn vblank_poll_reads_dicr_and_dicr2_once_and_handles_dicr2_iqe_without_mask() {
        let mut vm = IopTestVm::new();
        let vblank_entry = vm.load_irx(0x0002_6000, &build_vblank_irx());
        assert_eq!(vm.call(vblank_entry, &[0, 0, 0, 0]), 0);
        let poll_fn = vm.r32(STATE_VBLANK_POLL_FN as u32);

        let sif_log = SCRATCH_BASE + 0x600;
        let ch4_log = SCRATCH_BASE + 0x620;
        vm.w32(sif_log, 0);
        vm.w32(ch4_log, 0);

        let mut sif_cb = Assembler::new(0x001D_E000);
        sif_cb.li32(reg::T0, sif_log);
        sif_cb.lw(reg::T1, reg::T0, 0);
        sif_cb.nop();
        sif_cb.addiu(reg::T1, reg::T1, 1);
        sif_cb.sw(reg::T1, reg::T0, 0);
        sif_cb.jr(reg::RA);
        sif_cb.nop();
        let sif_cb_addr = vm.install_code(0x001D_E000, &sif_cb.finish());
        vm.w32(STATE_SIF_DMA_CB_FN as u32, sif_cb_addr);
        vm.w32(STATE_SIF_DMA_CB_ARG as u32, 0);

        let mut ch4_cb = Assembler::new(0x001D_E080);
        ch4_cb.li32(reg::T0, ch4_log);
        ch4_cb.lw(reg::T1, reg::T0, 0);
        ch4_cb.nop();
        ch4_cb.addiu(reg::T1, reg::T1, 1);
        ch4_cb.sw(reg::T1, reg::T0, 0);
        ch4_cb.jr(reg::RA);
        ch4_cb.nop();
        let ch4_cb_addr = vm.install_code(0x001D_E080, &ch4_cb.finish());

        // 1) Masked ch 10 (SIF1): must read DICR once and DICR2 once (never triggering
        //    ps2-iop-jit poll_streak >= 3), dispatch callback, clear DICR2.27, and re-arm ch 10.
        wr32(&mut vm.ram, (IOP_I_STAT & 0x001F_FFFF) as usize, 1u32 << 3);
        vm.w32(IOP_I_MASK, 1u32 << 3);
        wr32(&mut vm.ram, (IOP_DMA_DICR & 0x001F_FFFF) as usize, 0x8090_0000);
        wr32(&mut vm.ram, (IOP_DMA_DICR2 & 0x001F_FFFF) as usize, 0x0809_0400);
        vm.w32(IOP_DMA_SIF1 + 8, 0x0000_0700);
        vm.dicr_reads = 0;
        vm.dicr2_reads = 0;
        vm.call(poll_fn, &[0, 0, 0, 0]);
        assert_eq!(vm.dicr_reads, 1, "SIF1 DMA poll must read DICR at most once");
        assert_eq!(vm.dicr2_reads, 1, "SIF1 DMA poll must read DICR2 at most once");
        assert_eq!(vm.r32(sif_log), 1);
        assert_eq!(vm.r32(IOP_DMA_DICR2) & (1 << 27), 0);
        assert_eq!(vm.r32(IOP_DMA_SIF1 + 8), 0x0100_0700);

        // 2) IQE-only ch 10 (DICR2.27 + DICR2.10 with mask DICR2.19 == 0): must still
        //    dispatch, clear DICR2.27, re-arm ch 10, and read DICR/DICR2 only once each.
        wr32(&mut vm.ram, (IOP_I_STAT & 0x001F_FFFF) as usize, 1u32 << 3);
        wr32(&mut vm.ram, (IOP_DMA_DICR & 0x001F_FFFF) as usize, 0x8080_0000);
        wr32(&mut vm.ram, (IOP_DMA_DICR2 & 0x001F_FFFF) as usize, (1 << 27) | (1 << 10));
        vm.w32(IOP_DMA_SIF1 + 8, 0x0000_0700);
        vm.dicr_reads = 0;
        vm.dicr2_reads = 0;
        vm.call(poll_fn, &[0, 0, 0, 0]);
        assert_eq!(vm.dicr_reads, 1);
        assert_eq!(vm.dicr2_reads, 1);
        assert_eq!(vm.r32(sif_log), 2);
        assert_eq!(vm.r32(IOP_DMA_DICR2) & (1 << 27), 0);
        assert_eq!(vm.r32(IOP_DMA_SIF1 + 8), 0x0100_0700);

        // 3) Simultaneous IQE-only ch 4 (DICR.28 + DICR2.4, mask DICR.20 == 0) and ch 10:
        //    both handlers must fire, both flags clear, and ch 10 re-arms.
        vm.w32(STATE_DMA_INTR_TABLE as u32 + 4 * 8, ch4_cb_addr);
        vm.w32(STATE_DMA_INTR_TABLE as u32 + 4 * 8 + 4, 0);
        wr32(&mut vm.ram, (IOP_I_STAT & 0x001F_FFFF) as usize, 1u32 << 3);
        wr32(&mut vm.ram, (IOP_DMA_DICR & 0x001F_FFFF) as usize, (1 << 31) | (1 << 28) | (1 << 23));
        wr32(
            &mut vm.ram,
            (IOP_DMA_DICR2 & 0x001F_FFFF) as usize,
            (1 << 27) | (1 << 19) | (1 << 10) | (1 << 4),
        );
        vm.w32(IOP_DMA_SIF1 + 8, 0x0000_0700);
        vm.call(poll_fn, &[0, 0, 0, 0]);
        assert_eq!(vm.r32(ch4_log), 1, "IQE-only ch 4 handler must dispatch");
        assert_eq!(vm.r32(sif_log), 3, "concurrent ch 10 SIF1 callback must dispatch");
        assert_eq!(vm.r32(IOP_DMA_DICR) & (1 << 28), 0);
        assert_eq!(vm.r32(IOP_DMA_DICR2) & (1 << 27), 0);
        assert_eq!(vm.r32(IOP_DMA_SIF1 + 8), 0x0100_0700);
    }

    #[test]
    fn sio2man_v0207_transfer2_mtap_callbacks_and_sdrdrv_05_user_command_dispatch() {
        let mut vm = IopTestVm::new();
        let sio2_entry = vm.load_irx(0x0002_6000, &crate::iop_modules::build_sio2man_irx());
        assert_eq!(vm.call(sio2_entry, &[0, 0, 0, 0]), 0);

        // Default multitap queries before callbacks are registered.
        assert_eq!(vm.call_export("sio2man", 0x39, &[0, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("sio2man", 0x3A, &[0, 0, 0, 0]), 1);
        assert_eq!(vm.call_export("sio2man", 0x3B, &[0, 0, 0, 0]), 1);
        assert_eq!(vm.call_export("sio2man", 0x3C, &[0, 0, 0, 0]), 0);

        // Register a multitap callback via 36h (Sio2MtapGetSlotMaxSet) and invoke via 3Ah.
        let mut mtap_cb = Assembler::new(0x001D_E200);
        mtap_cb.addiu(reg::V0, reg::A0, 4);
        mtap_cb.jr(reg::RA);
        mtap_cb.nop();
        let mtap_cb_addr = vm.install_code(0x001D_E200, &mtap_cb.finish());
        let _ = vm.call_export("sio2man", 0x36, &[mtap_cb_addr, 0, 0, 0]);
        assert_eq!(vm.call_export("sio2man", 0x3A, &[1, 0, 0, 0]), 5);

        // Undocumented transfer-bracket exports 3Dh/3Eh/3Fh/43h return 0 cleanly.
        assert_eq!(vm.call_export("sio2man", 0x3D, &[0, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("sio2man", 0x3F, &[2, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("sio2man", 0x3E, &[0, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("sio2man", 0x43, &[0, 0, 0, 0]), 0);

        // 33h Sio2StartTransfer2: NULL returns 0; PIO transfer echoes via SIO2 FIFO + records RECV1/2.
        assert_eq!(vm.call_export("sio2man", 0x33, &[0, 0, 0, 0]), 0);
        let xfer = SCRATCH_BASE + 0x700;
        let in_buf = SCRATCH_BASE + 0x800;
        let out_buf = SCRATCH_BASE + 0x820;
        for off in (0..0x94u32).step_by(4) {
            vm.w32(xfer + off, 0);
        }
        vm.w32(xfer + 0x04, 0xFFC0_0505); // SEND1[0]
        vm.w32(xfer + 0x14, 0x0002_0014); // SEND2[0]
        vm.w32(xfer + 0x28, 0x0014_0540); // SEND3[0]
        vm.w32(xfer + 0x6C, 5); // in_size
        vm.w32(xfer + 0x70, 5); // out_size
        vm.w32(xfer + 0x74, in_buf);
        vm.w32(xfer + 0x78, out_buf);
        for (i, b) in [0x01u8, 0x42, 0x00, 0x11, 0x22].iter().enumerate() {
            vm.w8(in_buf + i as u32, *b);
            vm.w8(out_buf + i as u32, 0);
        }
        vm.cop0_sr = 0x0401;
        assert_eq!(vm.call_export("sio2man", 0x33, &[xfer, 0, 0, 0]), 1);
        assert_eq!(vm.cop0_sr, 0x0401, "Sio2StartTransfer2 must restore COP0.Status");
        assert_eq!(vm.r32(xfer), 0x0000_1100);
        assert_eq!(vm.r32(xfer + 0x24), 0x0000_000F);
        assert_eq!(vm.ram[out_buf as usize], 0x01 ^ 0x5A);
        assert_eq!(vm.ram[out_buf as usize + 1], 0x42 ^ 0x5A);

        // 33h Sio2StartTransfer2 DMA path (Persona 4 xmcman style: size words * count blocks).
        for off in (0..0x94u32).step_by(4) {
            vm.w32(xfer + off, 0);
        }
        let dma_in = SCRATCH_BASE + 0x880;
        let dma_out = SCRATCH_BASE + 0x8C0;
        vm.w32(xfer + 0x28, 0x0014_0572); // SEND3[0]
        vm.w32(xfer + 0x7C, dma_in);
        vm.w32(xfer + 0x80, 2); // 2 words = 8 bytes
        vm.w32(xfer + 0x84, 1); // 1 block
        vm.w32(xfer + 0x88, dma_out);
        vm.w32(xfer + 0x8C, 2);
        vm.w32(xfer + 0x90, 1);
        vm.w32(dma_in, 0x1122_3381);
        vm.w32(dma_in + 4, 0x5566_7788);
        vm.w32(dma_out, 0);
        vm.w32(dma_out + 4, 0);
        assert_eq!(vm.call_export("sio2man", 0x33, &[xfer, 0, 0, 0]), 1);
        assert_eq!(vm.r32(dma_out), 0x1122_3381 ^ 0x5A5A_5A5A);
        assert_eq!(vm.r32(dma_out + 4), 0x5566_7788 ^ 0x5A5A_5A5A);

        // SDRDRV v0101 export 05h registers a user command dispatched by SID_SDRDRV RPC.
        let sdr_base = 0x0004_0000u32;
        let sdr_rel =
            relocate_irx_elf(&crate::iop_modules::build_sdrdrv_irx(), sdr_base).expect("SDRDRV");
        vm.ram[sdr_base as usize..sdr_base as usize + sdr_rel.image.len()]
            .copy_from_slice(&sdr_rel.image);
        for exp in find_magic(&sdr_rel.image, sdr_base, EXPORT_MAGIC) {
            assert!(vm.linker.register_export(&mut vm.ram, exp));
            vm.exports.push((export_name(&vm.ram, exp), exp));
        }

        // Capture `lbl_rpc` registered via `sifcmd 11h` and provide a no-op stub for `libsd`.
        let sdr_rpc_slot = SCRATCH_BASE + 0x8F0;
        vm.w32(sdr_rpc_slot, 0);
        let mut s_reg_rpc = Assembler::new(0x001D_E280);
        s_reg_rpc.li32(reg::T0, sdr_rpc_slot);
        s_reg_rpc.sw(reg::A2, reg::T0, 0);
        s_reg_rpc.mov(reg::V0, reg::ZERO);
        s_reg_rpc.jr(reg::RA);
        s_reg_rpc.nop();
        let s_reg_rpc_addr = vm.install_code(0x001D_E280, &s_reg_rpc.finish());

        let mut s_noop = Assembler::new(0x001D_E2C0);
        s_noop.mov(reg::V0, reg::ZERO);
        s_noop.jr(reg::RA);
        s_noop.nop();
        let s_noop_addr = vm.install_code(0x001D_E2C0, &s_noop.finish());

        for imp in find_magic(&sdr_rel.image, sdr_base, IMPORT_MAGIC) {
            let name = export_name(&vm.ram, imp);
            if name == "loadcore" || name == "sysmem" {
                assert!(vm.linker.link_import(&mut vm.ram, imp) > 0);
                continue;
            }
            let mut cur = imp + 20;
            while vm.r32(cur) != 0 {
                let target = if name == "sifcmd" { s_reg_rpc_addr } else { s_noop_addr };
                vm.w32(cur, 0x0800_0000 | ((target >> 2) & 0x03FF_FFFF));
                vm.w32(cur + 4, 0);
                cur += 8;
            }
        }

        assert_eq!(vm.call(sdr_rel.entry_addr, &[0, 0, 0, 0]), 0);
        let sdr_rpc_fn = vm.r32(sdr_rpc_slot);
        assert_ne!(sdr_rpc_fn, 0, "SDRDRV must register SID 0x8000_0701");

        // User command callback: records (fno, size, buf[1]) and returns 0x1337.
        let usr_log = SCRATCH_BASE + 0x900;
        let mut usr_cb = Assembler::new(0x001D_E300);
        usr_cb.li32(reg::T0, usr_log);
        usr_cb.sw(reg::A0, reg::T0, 0);
        usr_cb.sw(reg::A2, reg::T0, 4);
        usr_cb.lw(reg::T1, reg::A1, 4);
        usr_cb.nop();
        usr_cb.sw(reg::T1, reg::T0, 8);
        usr_cb.addiu(reg::V0, reg::ZERO, 0x1337);
        usr_cb.jr(reg::RA);
        usr_cb.nop();
        let usr_cb_addr = vm.install_code(0x001D_E300, &usr_cb.finish());

        assert_eq!(vm.call_export("sdrdrv", 0x05, &[0x90F0, usr_cb_addr, 0x2C, 0]), 0);
        let rpc_buf = SCRATCH_BASE + 0x940;
        vm.w32(rpc_buf, 0);
        vm.w32(rpc_buf + 4, 0xCAFE_BABE);
        let ret = vm.call(sdr_rpc_fn, &[0x90F0, rpc_buf, 0x40, 0]) as u32;
        assert_eq!(ret, rpc_buf);
        assert_eq!(vm.r32(rpc_buf), 0x1337);
        assert_eq!(vm.r32(usr_log), 0x90F0);
        assert_eq!(vm.r32(usr_log + 4), 0x40);
        assert_eq!(vm.r32(usr_log + 8), 0xCAFE_BABE);
    }

    #[test]
    fn heaplib_v0101_create_alloc_free_coalesce_and_delete() {
        let mut vm = IopTestVm::new();
        // Verify `"heaplib"` is linked directly in `STATE_LC_EXPORT_HEAD` by `SYSMEM._start`.
        let mut cur = vm.r32(crate::iop_state::STATE_LC_EXPORT_HEAD as u32);
        let mut found_heaplib = false;
        while cur != 0 {
            if export_name(&vm.ram, cur) == "heaplib" {
                found_heaplib = true;
                assert_eq!(vm.r32(cur + 8) & 0xFFFF, 0x0101);
                break;
            }
            cur = vm.r32(cur + 4);
        }
        assert!(found_heaplib, "SYSMEM._start must link heaplib v0101 into STATE_LC_EXPORT_HEAD");

        let heap = vm.call_export("heaplib", 0x04, &[1024, 0, 0, 0]) as u32;
        assert_ne!(heap, 0, "CreateHeap(1024, 0) must return non-null handle");
        assert_eq!(heap & 0xFF, 0, "CreateHeap backing block must be 256-byte aligned");
        let initial_free = vm.call_export("heaplib", 0x08, &[heap, 0, 0, 0]) as u32;
        assert!(initial_free >= 1024, "initial HeapTotalFreeSize must cover requested 1024 bytes");

        // Allocate three blocks and verify 16-byte alignment and non-overlap.
        vm.cop0_sr = 0x0401;
        let a = vm.call_export("heaplib", 0x06, &[heap, 48, 0, 0]) as u32;
        assert_eq!(vm.cop0_sr, 0x0401, "AllocHeapMemory must restore COP0.Status");
        let b = vm.call_export("heaplib", 0x06, &[heap, 64, 0, 0]) as u32;
        let c = vm.call_export("heaplib", 0x06, &[heap, 32, 0, 0]) as u32;
        assert!(a != 0 && b != 0 && c != 0);
        assert_eq!(a & 15, 0);
        assert_eq!(b & 15, 0);
        assert_eq!(c & 15, 0);
        assert!(a + 48 <= b && b + 64 <= c);

        let mid_free = vm.call_export("heaplib", 0x08, &[heap, 0, 0, 0]) as u32;
        assert!(mid_free < initial_free);

        // Free middle (`b`), then `a` (forward coalesce), then `c` (backward coalesce).
        assert_eq!(vm.call_export("heaplib", 0x07, &[heap, b, 0, 0]), 0);
        assert_eq!(vm.call_export("heaplib", 0x07, &[heap, a, 0, 0]), 0);
        assert_eq!(vm.call_export("heaplib", 0x07, &[heap, c, 0, 0]), 0);
        assert_eq!(
            vm.call_export("heaplib", 0x08, &[heap, 0, 0, 0]) as u32,
            initial_free,
            "full coalescing must restore exact initial free size"
        );
        // Double-free must fail cleanly with -1.
        assert_eq!(vm.call_export("heaplib", 0x07, &[heap, c, 0, 0]), -1);

        // Allocate the entire coalesced free area in one request.
        let big = vm.call_export("heaplib", 0x06, &[heap, initial_free, 0, 0]) as u32;
        assert_eq!(big, a, "coalesced single block must satisfy full-size allocation");
        assert_eq!(vm.call_export("heaplib", 0x08, &[heap, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("heaplib", 0x07, &[heap, big, 0, 0]), 0);

        // DeleteHeap frees the SYSMEM block and rejects a second delete.
        assert_eq!(vm.call_export("heaplib", 0x05, &[heap, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("heaplib", 0x05, &[heap, 0, 0, 0]), -1);
    }

    #[test]
    fn ioman_v0104_getstat_and_modload_12_to_17_exports() {
        let mut vm = IopTestVm::new();

        // Load IOMAN v0104 and verify 10h getstat + 19h/1Ah/1Bh/1Fh exports.
        let ioman_entry = vm.load_irx(0x0002_6000, &crate::iop_kernel::build_ioman_irx());
        assert_eq!(vm.call(ioman_entry, &[0, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("ioman", 0x17, &[0, 0, 0, 0]), 0); // StdioInit
        assert_eq!(vm.call_export("ioman", 0x19, &[0, 0, 0, 0]), -1); // rename
        assert_eq!(vm.call_export("ioman", 0x1A, &[0, 0, 0, 0]), 0); // chdir
        assert_eq!(vm.call_export("ioman", 0x1B, &[0, 0, 0, 0]), 0); // sync
        assert_eq!(vm.call_export("ioman", 0x1F, &[0, 0, 0, 0]), 0); // devctl

        // Install a mock `STATE_CDVD_SEARCH_FN` returning `file_size = 0x1234` for `"cdrom0:\\TEST.BIN;1"`.
        let mut mock_search = Assembler::new(0x001D_E380);
        let ms_miss = mock_search.new_label();
        mock_search.lbu(reg::T0, reg::A1, 8); // char after "cdrom0:\"
        mock_search.nop();
        mock_search.addiu(reg::T1, reg::ZERO, b'T' as i16);
        mock_search.bne(reg::T0, reg::T1, ms_miss);
        mock_search.nop();
        mock_search.addiu(reg::T0, reg::ZERO, 42);
        mock_search.sw(reg::T0, reg::A0, 0); // lsn
        mock_search.addiu(reg::T0, reg::ZERO, 0x1234);
        mock_search.sw(reg::T0, reg::A0, 4); // size
        mock_search.addiu(reg::V0, reg::ZERO, 1);
        mock_search.jr(reg::RA);
        mock_search.nop();
        mock_search.bind(ms_miss);
        mock_search.mov(reg::V0, reg::ZERO);
        mock_search.jr(reg::RA);
        mock_search.nop();
        let mock_search_addr = vm.install_code(0x001D_E380, &mock_search.finish());
        vm.w32(crate::iop_state::STATE_CDVD_SEARCH_FN as u32, mock_search_addr);

        let path_ok = SCRATCH_BASE + 0xA00;
        let path_miss = SCRATCH_BASE + 0xA40;
        let stat_buf = SCRATCH_BASE + 0xA80;
        for (i, &b) in b"cdrom0:\\TEST.BIN;1\0".iter().enumerate() {
            vm.w8(path_ok + i as u32, b);
        }
        for (i, &b) in b"cdrom0:\\NOPE.BIN;1\0".iter().enumerate() {
            vm.w8(path_miss + i as u32, b);
        }
        assert_eq!(vm.call_export("ioman", 0x10, &[path_ok, stat_buf, 0, 0]), 0);
        assert_eq!(vm.r32(stat_buf), 0x2124, "getstat mode");
        assert_eq!(vm.r32(stat_buf + 4), 0, "getstat attr");
        assert_eq!(vm.r32(stat_buf + 8), 0x1234, "getstat size");
        assert_eq!(vm.r32(stat_buf + 36), 0, "getstat hisize");
        assert_eq!(vm.call_export("ioman", 0x10, &[path_miss, stat_buf, 0, 0]), -2);

        // Load MODLOAD v0108 (stubbing cdvdman imports with a 0-returning helper).
        let ml_base = 0x0002_C000u32;
        let ml_rel =
            relocate_irx_elf(&crate::iop_kernel::build_modload_irx(), ml_base).expect("MODLOAD");
        vm.ram[ml_base as usize..ml_base as usize + ml_rel.image.len()]
            .copy_from_slice(&ml_rel.image);
        for exp in find_magic(&ml_rel.image, ml_base, EXPORT_MAGIC) {
            assert!(vm.linker.register_export(&mut vm.ram, exp));
            vm.exports.push((export_name(&vm.ram, exp), exp));
        }
        let mut s_noop = Assembler::new(0x001D_E3E0);
        s_noop.mov(reg::V0, reg::ZERO);
        s_noop.jr(reg::RA);
        s_noop.nop();
        let s_noop_addr = vm.install_code(0x001D_E3E0, &s_noop.finish());
        for imp in find_magic(&ml_rel.image, ml_base, IMPORT_MAGIC) {
            let name = export_name(&vm.ram, imp);
            if name == "loadcore" || name == "sysmem" {
                assert!(vm.linker.link_import(&mut vm.ram, imp) > 0);
            } else {
                let mut cur = imp + 20;
                while vm.r32(cur) != 0 {
                    vm.w32(cur, 0x0800_0000 | ((s_noop_addr >> 2) & 0x03FF_FFFF));
                    vm.w32(cur + 4, 0);
                    cur += 8;
                }
            }
        }
        vm.w32(crate::iop_state::STATE_MODLOAD_NEXT_ID as u32, 1);
        assert_eq!(vm.call(ml_rel.entry_addr, &[0, 0, 0, 0]), 0);

        // 12h/13h provisional stubs return 0.
        assert_eq!(vm.call_export("modload", 0x12, &[0, 0, 0, 0]), 0);
        assert_eq!(vm.call_export("modload", 0x13, &[0, 0, 0, 0]), 0);

        // Build a minimal relocatable dummy IRX in scratch RAM and load via MODLOAD 0Ah.
        let mut dummy = crate::irx::IrxBuilder::new();
        let d_start = dummy.asm.here();
        dummy.asm.mov(reg::V0, reg::ZERO);
        dummy.asm.jr(reg::RA);
        dummy.asm.nop();
        let dummy_elf = dummy.finish_elf(d_start);
        let elf_addr = SCRATCH_BASE + 0xB00;
        vm.ram[elf_addr as usize..elf_addr as usize + dummy_elf.len()].copy_from_slice(&dummy_elf);
        let mod_id = vm.call_export("modload", 0x0A, &[elf_addr, 0, 0, 0]);
        assert_eq!(mod_id, 1, "first LoadModuleBuffer must allocate module ID 1");
        let mod_base = vm.r32(crate::iop_state::STATE_MODLOAD_TABLE as u32);
        assert_ne!(mod_base, 0);

        // 17h SearchModuleByAddress finds mod_id for an interior address and -202 outside.
        assert_eq!(vm.call_export("modload", 0x17, &[mod_base + 4, 0, 0, 0]), 1);
        assert_eq!(vm.call_export("modload", 0x17, &[0x001F_0000, 0, 0, 0]), -202);

        // 16h SearchModuleByName finds registered export `"heaplib"` and rejects unknown `"dev9"`.
        let nm_heap = SCRATCH_BASE + 0xA20;
        let nm_dev9 = SCRATCH_BASE + 0xA30;
        for (i, &b) in b"heaplib\0".iter().enumerate() {
            vm.w8(nm_heap + i as u32, b);
        }
        for (i, &b) in b"dev9\0".iter().enumerate() {
            vm.w8(nm_dev9 + i as u32, b);
        }
        assert!(vm.call_export("modload", 0x16, &[nm_heap, 0, 0, 0]) > 0);
        assert_eq!(vm.call_export("modload", 0x16, &[nm_dev9, 0, 0, 0]), -202);

        // 14h StopModule + 15h UnloadModule lifecycle.
        let res_ptr = SCRATCH_BASE + 0xAF0;
        vm.w32(res_ptr, 0);
        assert_eq!(vm.call_export("modload", 0x14, &[1, 0, 0, res_ptr]), 1);
        assert_eq!(vm.r32(res_ptr), 1, "StopModule must write MODULE_NO_RESIDENT_END (1)");
        assert_eq!(vm.call_export("modload", 0x15, &[1, 0, 0, 0]), 1);
        assert_eq!(vm.call_export("modload", 0x14, &[1, 0, 0, res_ptr]), -202);
        assert_eq!(vm.call_export("modload", 0x17, &[mod_base + 4, 0, 0, 0]), -202);
    }

    #[test]
    fn vblank_poll_preserves_timer_cmp_flag_for_direct_intrmani_handler() {
        let mut vm = IopTestVm::new();
        let vb_entry = vm.load_irx(0x0002_6000, &build_vblank_irx());
        assert_eq!(vm.call(vb_entry, &[0, 0, 0, 0]), 0);
        let poll_fn = vm.r32(STATE_VBLANK_POLL_FN as u32);
        assert_ne!(poll_fn, 0);

        // Install a direct `INTRMANI` handler on Timer 1 (`irq 5`, `STATE_INTR_TABLE[5]`)
        // that reads `0xBF80_1114` (`T1_MODE`) and stores the observed value at `*arg`,
        // mirroring Tekken Tag Tournament's `RSPU2DRV` timer handler.
        let out_addr = SCRATCH_BASE + 0xB40;
        let mut isr = Assembler::new(0x001D_E400);
        isr.li32(reg::T0, 0xBF80_1114);
        isr.lw(reg::T1, reg::T0, 0);
        isr.nop();
        isr.sw(reg::T1, reg::A0, 0);
        isr.addiu(reg::V0, reg::ZERO, 1);
        isr.jr(reg::RA);
        isr.nop();
        let isr_addr = vm.install_code(0x001D_E400, &isr.finish());

        // Ensure TIMEMANI Timer 1 slot is empty and register direct INTRMANI handler.
        for off in (0..16).step_by(4) {
            vm.w32(STATE_TIMR_HANDLERS as u32 + 16 + off, 0);
        }
        vm.w32(STATE_INTR_TABLE as u32 + 5 * 8, isr_addr);
        vm.w32(STATE_INTR_TABLE as u32 + 5 * 8 + 4, out_addr);
        vm.w32(out_addr, 0);
        vm.tmr1_mode.set(0x0858); // CMP flag (bit 11 = 0x800) set
        wr32(&mut vm.ram, (IOP_I_STAT & 0x001F_FFFF) as usize, 1 << 5);
        wr32(&mut vm.ram, (IOP_I_MASK & 0x001F_FFFF) as usize, 1 << 5);

        vm.call(poll_fn, &[0, 0, 0, 0]);
        assert_eq!(
            vm.r32(out_addr) & 0x0800,
            0x0800,
            "direct INTRMANI timer handler must observe hardware CMP bit 11 intact"
        );
        assert_eq!(
            vm.tmr1_mode.get() & 0x0800,
            0,
            "handler's own T1_MODE read must have cleared CMP bit 11"
        );
    }

    #[test]
    fn cdvdman_2c_returns_zero_and_sifman_init_enables_dma_irq_mask() {
        let mut vm = IopTestVm::new();
        let ioman_entry = vm.load_irx(0x0002_6000, &crate::iop_kernel::build_ioman_irx());
        assert_eq!(vm.call(ioman_entry, &[0, 0, 0, 0]), 0);
        let cdvd_entry = vm.load_irx(0x0002_9000, &crate::iop_modules::build_cdvdman_irx());
        assert_eq!(vm.call(cdvd_entry, &[0, 0, 0, 0]), 0);
        assert_eq!(
            vm.call_export("cdvdman", 0x2C, &[0, 0, 0, 0]),
            0,
            "CDVDMAN 2Ch (sceCdGetReadPos) must return 0 when idle, not -1"
        );

        let sifman_entry = vm.load_irx(0x0002_E000, &crate::iop_kernel::build_sifman_irx());
        wr32(&mut vm.ram, (IOP_I_MASK & 0x001F_FFFF) as usize, 0);
        assert_eq!(vm.call(sifman_entry, &[0, 0, 0, 0]), 0);
        let imask = rd32(&vm.ram, (IOP_I_MASK & 0x001F_FFFF) as usize);
        assert_ne!(
            imask & (1 << 3),
            0,
            "SIFMAN 05h (sceSifInit) must enable IOP I_MASK bit 3 (IopIrq::Dma)"
        );

        // INTRMAN 11h/12h (CpuSuspendIntr/CpuResumeIntr): nested suspend/resume
        // and CpuResumeIntr(0) while I_CTRL == 1 (DOA2 - Hardcore pattern).
        let _intrman_entry = vm.load_irx(0x0003_2000, &build_intrmani_irx());
        let ictrl_off = (crate::iop_state::IOP_I_CTRL & 0x001F_FFFF) as usize;
        let s1_ptr = SCRATCH_BASE + 0xB60;
        let s2_ptr = SCRATCH_BASE + 0xB64;
        wr32(&mut vm.ram, ictrl_off, 1);
        assert_eq!(vm.call_export("intrman", 0x11, &[s1_ptr, 0, 0, 0]), 0);
        assert_eq!(vm.r32(s1_ptr), 1);
        assert_eq!(rd32(&vm.ram, ictrl_off), 0);
        assert_eq!(vm.call_export("intrman", 0x11, &[s2_ptr, 0, 0, 0]), 0);
        assert_eq!(vm.r32(s2_ptr), 0);
        assert_eq!(vm.call_export("intrman", 0x12, &[0, 0, 0, 0]), 0);
        assert_eq!(rd32(&vm.ram, ictrl_off), 0, "nested CpuResumeIntr(0) keeps I_CTRL=0");
        assert_eq!(vm.call_export("intrman", 0x12, &[1, 0, 0, 0]), 0);
        assert_eq!(rd32(&vm.ram, ictrl_off), 1, "outer CpuResumeIntr(1) restores I_CTRL=1");
        assert_eq!(vm.call_export("intrman", 0x12, &[0, 0, 0, 0]), 0);
        assert_eq!(
            rd32(&vm.ram, ictrl_off),
            1,
            "CpuResumeIntr(0) must not clear an already-active I_CTRL=1"
        );
    }

    #[test]
    fn threadman_resched_bounds_scan_by_max_tid_and_preserves_fifo_order() {
        let mut vm = IopTestVm::new();
        assert_eq!(
            vm.r32(STATE_TH_MAX_TID as u32),
            1,
            "STATE_TH_MAX_TID must start at 1 after THREADMAN._start"
        );

        let param = SCRATCH_BASE + 0x100;
        let log_buf = SCRATCH_BASE + 0x300;
        let log_cnt = SCRATCH_BASE + 0x2F0;
        vm.w32(log_cnt, 0);

        // Worker proc: appends `$a0` to `log_buf[log_cnt++]` and exits.
        let mut a = Assembler::new(0x001D_2000);
        a.li32(reg::T0, log_cnt);
        a.lw(reg::T1, reg::T0, 0);
        a.li32(reg::T2, log_buf); // fills load-delay slot
        a.sll(reg::T3, reg::T1, 2);
        a.addu(reg::T2, reg::T2, reg::T3);
        a.sw(reg::A0, reg::T2, 0);
        a.addiu(reg::T1, reg::T1, 1);
        a.sw(reg::T1, reg::T0, 0);
        a.jr(reg::RA);
        a.nop();
        let proc_addr = vm.install_code(0x001D_2000, &a.finish());

        let create = |vm: &mut IopTestVm, prio: u32| -> u32 {
            vm.w32(param, 0x0200_0000);
            vm.w32(param + 4, 0);
            vm.w32(param + 8, proc_addr);
            vm.w32(param + 12, 0x800);
            vm.w32(param + 16, prio);
            let r = vm.call_export("thbase", 0x04, &[param, 0, 0, 0]);
            assert!(r >= 2, "CreateThread failed: {r}");
            r as u32
        };

        let t2 = create(&mut vm, 10);
        let t3 = create(&mut vm, 20);
        let t4 = create(&mut vm, 20);
        assert_eq!((t2, t3, t4), (2, 3, 4));
        assert_eq!(vm.r32(STATE_TH_MAX_TID as u32), 4);

        // Delete t2 and recreate: slot 2 is reused while STATE_TH_MAX_TID stays 4.
        assert_eq!(vm.call_export("thbase", 0x05, &[t2, 0, 0, 0]), 0);
        let t2_reused = create(&mut vm, 10);
        assert_eq!(t2_reused, 2);
        assert_eq!(vm.r32(STATE_TH_MAX_TID as u32), 4);

        // Run t4 (prio 20), t3 (prio 20), and t2 (prio 10) from idle Thread 1:
        // StartThread immediately preempts Thread 1 (prio 126) in call order.
        assert_eq!(vm.call_export("thbase", 0x06, &[t4, 0x44, 0, 0]), 0);
        assert_eq!(vm.call_export("thbase", 0x06, &[t3, 0x33, 0, 0]), 0);
        assert_eq!(vm.call_export("thbase", 0x06, &[t2_reused, 0x22, 0, 0]), 0);
        assert_eq!(vm.r32(log_cnt), 3);
        assert_eq!(vm.r32(log_buf), 0x44);
        assert_eq!(vm.r32(log_buf + 4), 0x33);
        assert_eq!(vm.r32(log_buf + 8), 0x22);

        // Verify a bounded resched via ChangeThreadPriority(0, 126) does not
        // scan all 59 TCB slots (old scan took >800 instructions; bounded scan
        // with STATE_TH_MAX_TID == 4 completes well under 150 steps).
        let before = vm.steps;
        assert_eq!(vm.call_export("thbase", 0x0E, &[0, 126, 0, 0]), 0);
        let elapsed = vm.steps - before;
        assert!(
            elapsed < 150,
            "bounded THREADMAN resched with max_tid=4 took {elapsed} steps (expected < 150)"
        );
    }

    #[test]
    fn cdvdman_lock_serializes_concurrent_ncmds_across_delay_thread_yields() {
        use crate::iop_modules::build_cdvdman_irx;
        use crate::iop_state::{
            IOP_CDVD_BASE, IOP_DMA_LO_BASE, STATE_CDVD_LOCK, STATE_CDVD_YIELD_FN,
        };

        let mut vm = IopTestVm::new();
        let cd_base = 0x0004_0000u32;
        let cd_rel = relocate_irx_elf(&build_cdvdman_irx(), cd_base).expect("CDVDMAN relocates");
        vm.ram[cd_base as usize..cd_base as usize + cd_rel.image.len()]
            .copy_from_slice(&cd_rel.image);
        let cd_exp = find_magic(&cd_rel.image, cd_base, EXPORT_MAGIC)[0];
        let fn_start = rd32(&vm.ram, cd_exp as usize + 20);
        let fn_read = rd32(&vm.ram, cd_exp as usize + 20 + 0x06 * 4);
        let fn_seek = rd32(&vm.ram, cd_exp as usize + 20 + 0x07 * 4);

        // Stub `loadcore` and `ioman` imports to no-op.
        let mut s_nop = Assembler::new(0x001D_7000);
        s_nop.mov(reg::V0, reg::ZERO);
        s_nop.jr(reg::RA);
        s_nop.nop();
        let s_nop_addr = vm.install_code(0x001D_7000, &s_nop.finish());
        for imp in find_magic(&cd_rel.image, cd_base, IMPORT_MAGIC) {
            let mut cur = imp + 20;
            while vm.r32(cur) != 0 {
                vm.w32(cur, 0x0800_0000 | ((s_nop_addr >> 2) & 0x03FF_FFFF));
                vm.w32(cur + 4, 0);
                cur += 8;
            }
        }
        let _ = vm.call(fn_start, &[0, 0, 0, 0]);

        // Install a `STATE_CDVD_YIELD_FN` that calls `thbase 21h` (`DelayThread(10)`),
        // matching `CDVDFSV`'s runtime yield hook.
        let fn_delay = vm.export_fn("thbase", 0x21);
        let mut y = Assembler::new(0x001D_7100);
        y.addiu(reg::SP, reg::SP, -32);
        y.sw(reg::RA, reg::SP, 16);
        y.addiu(reg::A0, reg::ZERO, 10);
        y.li32(reg::T0, fn_delay);
        y.jalr(reg::RA, reg::T0);
        y.nop();
        y.lw(reg::RA, reg::SP, 16);
        y.addiu(reg::SP, reg::SP, 32);
        y.jr(reg::RA);
        y.nop();
        let yield_addr = vm.install_code(0x001D_7100, &y.finish());
        vm.w32(STATE_CDVD_YIELD_FN as u32, yield_addr);

        let res_a = SCRATCH_BASE + 0x400;
        let res_b = SCRATCH_BASE + 0x404;
        let read_dst = SCRATCH_BASE + 0x1000;
        vm.w32(res_a, 0);
        vm.w32(res_b, 0);

        // Thread A (prio 40): calls `sceCdRead(100, 1, read_dst, 0)`.
        let mut pa = Assembler::new(0x001D_7200);
        pa.addiu(reg::SP, reg::SP, -32);
        pa.sw(reg::RA, reg::SP, 16);
        pa.addiu(reg::A0, reg::ZERO, 100);
        pa.addiu(reg::A1, reg::ZERO, 1);
        pa.li32(reg::A2, read_dst);
        pa.mov(reg::A3, reg::ZERO);
        pa.li32(reg::T0, fn_read);
        pa.jalr(reg::RA, reg::T0);
        pa.nop();
        pa.li32(reg::T0, res_a);
        pa.sw(reg::V0, reg::T0, 0);
        pa.lw(reg::RA, reg::SP, 16);
        pa.addiu(reg::SP, reg::SP, 32);
        pa.jr(reg::RA);
        pa.nop();
        let proc_a = vm.install_code(0x001D_7200, &pa.finish());

        // Thread B (prio 20, higher priority): calls `sceCdSeek(200)`.
        let mut pb = Assembler::new(0x001D_7300);
        pb.addiu(reg::SP, reg::SP, -32);
        pb.sw(reg::RA, reg::SP, 16);
        pb.addiu(reg::A0, reg::ZERO, 200);
        pb.mov(reg::A1, reg::ZERO);
        pb.mov(reg::A2, reg::ZERO);
        pb.mov(reg::A3, reg::ZERO);
        pb.li32(reg::T0, fn_seek);
        pb.jalr(reg::RA, reg::T0);
        pb.nop();
        pb.li32(reg::T0, res_b);
        pb.sw(reg::V0, reg::T0, 0);
        pb.lw(reg::RA, reg::SP, 16);
        pb.addiu(reg::SP, reg::SP, 32);
        pb.jr(reg::RA);
        pb.nop();
        let proc_b = vm.install_code(0x001D_7300, &pb.finish());

        let param = SCRATCH_BASE + 0x100;
        let create = |vm: &mut IopTestVm, entry: u32, prio: u32| -> u32 {
            vm.w32(param, 0x0200_0000);
            vm.w32(param + 4, 0);
            vm.w32(param + 8, entry);
            vm.w32(param + 12, 0x800);
            vm.w32(param + 16, prio);
            let r = vm.call_export("thbase", 0x04, &[param, 0, 0, 0]);
            assert!(r >= 2, "CreateThread failed: {r}");
            r as u32
        };

        let tid_a = create(&mut vm, proc_a, 40);
        let tid_b = create(&mut vm, proc_b, 20);
        let ncmd_off = (IOP_CDVD_BASE & 0x001F_FFFF) as usize;
        let d3_chcr = IOP_DMA_LO_BASE + 0x38;

        // Model CDVD N_STATUS BUSY (bit 7) while the read command is in flight.
        vm.ram[ncmd_off + 1] = 0x80;

        // Start Thread A: it acquires STATE_CDVD_LOCK, issues ReadCd (0x06),
        // arms D3_CHCR (bit 24 = 1), and yields via DelayThread(10).
        assert_eq!(vm.call_export("thbase", 0x06, &[tid_a, 0, 0, 0]), 0);
        assert_eq!(vm.r32(STATE_CDVD_LOCK as u32), 1);
        assert_eq!(vm.ram[ncmd_off], 0x06, "Thread A must issue ReadCd (0x06)");
        assert_ne!(vm.r32(d3_chcr) & 0x0100_0000, 0, "Thread A must arm DMA ch 3");

        // Start higher-priority Thread B while Thread A is mid-transfer: it must
        // yield on STATE_CDVD_LOCK without overwriting N_CMD (0x06 -> 0x05).
        assert_eq!(vm.call_export("thbase", 0x06, &[tid_b, 0, 0, 0]), 0);
        assert_eq!(vm.r32(STATE_CDVD_LOCK as u32), 1);
        assert_eq!(
            vm.ram[ncmd_off], 0x06,
            "Thread B must not clobber N_CMD while Thread A holds STATE_CDVD_LOCK"
        );

        // Even after a scheduler tick wakes Thread B first (prio 20 < prio 40),
        // N_CMD must still remain untouched while DMA ch 3 is active.
        vm.call(vm.tick_fn, &[0, 0, 0, 0]);
        assert_eq!(vm.ram[ncmd_off], 0x06);

        // Complete DMA ch 3 and clear N_STATUS BUSY: Thread A finishes, releases
        // STATE_CDVD_LOCK, and Thread B then acquires the lock, issues Seek (0x05),
        // and completes.
        vm.w32(d3_chcr, 0);
        vm.ram[ncmd_off + 1] = 0x00;
        let tcb_a = STATE_TH_TCB_TABLE as u32 + tid_a * 128;
        let tcb_b = STATE_TH_TCB_TABLE as u32 + tid_b * 128;
        for _ in 0..32 {
            if vm.r32(tcb_a) == THS_DORMANT as u32 && vm.r32(tcb_b) == THS_DORMANT as u32 {
                break;
            }
            vm.call(vm.tick_fn, &[0, 0, 0, 0]);
        }
        assert_eq!(vm.r32(tcb_a), THS_DORMANT as u32, "Thread A did not finish");
        assert_eq!(vm.r32(tcb_b), THS_DORMANT as u32, "Thread B did not finish");
        assert_eq!(vm.r32(res_a), 1, "Thread A sceCdRead must return 1");
        assert_eq!(vm.r32(res_b), 1, "Thread B sceCdSeek must return 1");
        assert_eq!(vm.ram[ncmd_off], 0x05, "Thread B Seek must run after Thread A unlocks");
        assert_eq!(vm.r32(STATE_CDVD_LOCK as u32), 0, "STATE_CDVD_LOCK must be released");
    }
}
