//! Stage 3 Emotion Engine (R5900) INTC/DMAC handler queues, cooperative
//! priority thread scheduler, and semaphore syscalls, assembled deterministically
//! from Rust source (`docs/hw/bios.md`).
//!
//! Every syscall contract, struct layout, and thread state transition in this
//! module traces to pinned `ps2tek` ("BIOS EE Threading", "BIOS EE Syscalls")
//! and the MIPS III/IV & Toshiba TX79 Rev. 2.0 ISA manuals (`ATTRIBUTION.md`).

use crate::ee_kernel::{
    DATA_BOOT_DONE, DATA_CUR_TID, DATA_HEAP_END, DATA_IRQ_DEPTH, DATA_IRQ_RESCHED,
    DATA_MAIN_STACK_BASE, DATA_NEED_RESCHED, DATA_NEXT_HANDLER_ID, EE_BOOT_STATUS, EE_KERNEL_BASE,
    EE_KERNEL_DATA_ADDR, EE_MAIN_RAM_SIZE, EE_NULL_PHYS, EE_SIF_SMFLG,
};
use crate::mips::{Assembler, Label, cop0, reg};

// ---------------------------------------------------------------------------
// Stage 3 EE kernel RAM table addresses (KSEG0 `8002_0000h..8003_7FFFh`).
// Preserves `8007_6000h..8007_FFFFh` and `8008_1FC0h..8008_2FFFh` (`EENULL`).
// ---------------------------------------------------------------------------

/// Base address of the 256-entry Thread Control Block table (256 x 128 B = 32 KB).
pub const EE_TCB_TABLE_ADDR: u32 = 0x8002_0000;
/// Size of one Thread Control Block in bytes (`tid << 7`).
pub const EE_TCB_SIZE: u32 = 128;
/// Maximum number of EE threads (`ps2tek`, "BIOS EE Threading").
pub const EE_MAX_THREADS: u32 = 256;

/// Base address of the 128 per-priority ready queues (`{ head: i32, tail: i32 }`, 1 KB).
pub const EE_READY_QUEUE_ADDR: u32 = 0x8002_8000;
/// Number of EE thread priority levels (`0..=127`; `ps2tek`, "BIOS EE Threading").
pub const EE_PRIORITY_COUNT: u32 = 128;

/// Base address of the 256-entry Semaphore table (256 x 64 B = 16 KB).
pub const EE_SEMA_TABLE_ADDR: u32 = 0x8003_0000;
/// Size of one Semaphore entry in bytes (`sid << 6`).
pub const EE_SEMA_SIZE: u32 = 64;
/// Maximum number of EE semaphores (`ps2tek`, "BIOS EE Threading").
pub const EE_MAX_SEMAS: u32 = 256;

/// Base address of INTC and DMAC handler tables (`8003_4000h..8003_7FFFh`, 16 KB).
pub const EE_HANDLER_TABLE_ADDR: u32 = 0x8003_4000;
/// 16 INTC cause queue heads (`i32` node index, `-1` = empty).
pub const EE_INTC_HEADS_ADDR: u32 = 0x8003_4000;
/// 64 INTC handler nodes x 32 bytes (`idx << 5`).
pub const EE_INTC_NODES_ADDR: u32 = 0x8003_4040;
/// 16 DMAC channel queue heads (`i32` node index, `-1` = empty).
pub const EE_DMAC_HEADS_ADDR: u32 = 0x8003_5000;
/// 64 DMAC handler nodes x 32 bytes (`idx << 5`).
pub const EE_DMAC_NODES_ADDR: u32 = 0x8003_5040;
/// Number of INTC causes / DMAC channels indexed in handler head tables.
pub const EE_HANDLER_CAUSE_COUNT: u32 = 16;
/// Maximum number of INTC or DMAC handler nodes in each pool.
pub const EE_HANDLER_NODE_COUNT: u32 = 64;
/// Size of one handler node in bytes (`idx << 5`).
pub const EE_HANDLER_NODE_SIZE: u32 = 32;
/// Base address of the 32-entry built-in EE Timer 3 alarm table (`8003_6000h..8003_63FFh`).
pub const EE_ALARM_TABLE_ADDR: u32 = 0x8003_6000;
/// Maximum concurrent EE kernel alarms (`SetAlarm` `18h` / `ReleaseAlarm` `19h`).
pub const EE_ALARM_COUNT: u32 = 32;
/// Size of one EE kernel alarm slot in bytes (`id << 5`).
pub const EE_ALARM_SIZE: u32 = 32;
/// Fallback kernel-RAM context buffer for small-stack EE threads (`stack_size < 0x400`)
/// whose 640-byte (`0x280`) `thread_context` frame would otherwise underflow below
/// `init_stack` into adjacent user RAM (`256 x 0x280 = 160 KB`, `8009_0000h..800B_7FFFh`,
/// clear of game-patch areas `8007_6000h..8007_FFFFh` and `8008_1FC0h..8008_2FFFh`).
pub const EE_CTX_FALLBACK_ADDR: u32 = 0x8009_0000;

/// Maps a KSEG0 kernel RAM address (`800x_xxxxh`) to its uncached KSEG1 alias
/// (`A00x_xxxxh`) so kernel table and scalar accesses never evict user-RAM
/// D-cache lines during syscalls or interrupts.
const fn kseg1(kseg0: u32) -> u32 {
    0xA000_0000 | (kseg0 & 0x1FFF_FFFF)
}

const EE_TCB_TABLE_UC: u32 = kseg1(EE_TCB_TABLE_ADDR);
const EE_READY_QUEUE_UC: u32 = kseg1(EE_READY_QUEUE_ADDR);
const EE_SEMA_TABLE_UC: u32 = kseg1(EE_SEMA_TABLE_ADDR);
const EE_HANDLER_TABLE_UC: u32 = kseg1(EE_HANDLER_TABLE_ADDR);
const EE_INTC_HEADS_UC: u32 = kseg1(EE_INTC_HEADS_ADDR);
const EE_INTC_NODES_UC: u32 = kseg1(EE_INTC_NODES_ADDR);
const EE_DMAC_HEADS_UC: u32 = kseg1(EE_DMAC_HEADS_ADDR);
const EE_DMAC_NODES_UC: u32 = kseg1(EE_DMAC_NODES_ADDR);
const EE_ALARM_TABLE_UC: u32 = kseg1(EE_ALARM_TABLE_ADDR);
const EE_CTX_FALLBACK_UC: u32 = kseg1(EE_CTX_FALLBACK_ADDR);
const EE_KERNEL_DATA_UC: u32 = kseg1(EE_KERNEL_DATA_ADDR);

// ---------------------------------------------------------------------------
// Thread status flags (`ps2tek`, "BIOS EE Threading").
// ---------------------------------------------------------------------------

/// Thread is currently executing.
pub const THS_RUN: u32 = 0x01;
/// Thread is runnable in its priority ready queue.
pub const THS_READY: u32 = 0x02;
/// Thread is blocked in `SleepThread` or `WaitSema`.
pub const THS_WAIT: u32 = 0x04;
/// Thread is suspended via `SuspendThread`.
pub const THS_SUSPEND: u32 = 0x08;
/// Thread is both waiting and suspended (`THS_WAIT | THS_SUSPEND`).
pub const THS_WAITSUSPEND: u32 = 0x0C;
/// Thread has been created or exited and is awaiting `StartThread`.
pub const THS_DORMANT: u32 = 0x10;

// Thread wait types (`ps2tek`, "BIOS EE Threading"; 0 = not waiting).
const WAIT_SLEEP: i16 = 1;
const WAIT_SEMA: i16 = 2;

// ---------------------------------------------------------------------------
// `thread_context` frame offsets (640 bytes = `0x280`, 16-byte aligned).
// Matches `ps2tek`, "BIOS EE Threading" `struct thread_context`.
// ---------------------------------------------------------------------------

/// Total byte size of a saved 128-bit EE thread/interrupt context frame
/// (`0x280` standard `thread_context` plus 16-byte `$k1` slot at `0x280`).
pub const CTX_SIZE: i16 = 0x290;
/// `SA` shift-amount register (`u32`).
pub const CTX_SA: i16 = 0x000;
/// `FCR31` FPU control/status register (`u32`).
pub const CTX_FCR31: i16 = 0x004;
/// Saved `COP0.EPC` (`u32`).
pub const CTX_EPC: i16 = 0x008;
/// Saved `COP0.Status` (`u32`).
pub const CTX_STATUS: i16 = 0x00C;
/// `$at` (`$1`, 128-bit).
pub const CTX_AT: i16 = 0x010;
/// `$v0` (`$2`, 128-bit).
pub const CTX_V0: i16 = 0x020;
/// `$a0` (`$4`, 128-bit).
pub const CTX_A0: i16 = 0x040;
/// `HI0` (`u64`).
pub const CTX_HI0: i16 = 0x1A0;
/// `HI1` (`u64`).
pub const CTX_HI1: i16 = 0x1A8;
/// `LO0` (`u64`).
pub const CTX_LO0: i16 = 0x1B0;
/// `LO1` (`u64`).
pub const CTX_LO1: i16 = 0x1B8;
/// `$gp` (`$28`, 128-bit).
pub const CTX_GP: i16 = 0x1C0;
/// `$sp` (`$29`, 128-bit).
pub const CTX_SP: i16 = 0x1D0;
/// `$fp` (`$30`, 128-bit).
pub const CTX_FP: i16 = 0x1E0;
/// `$ra` (`$31`, 128-bit).
pub const CTX_RA: i16 = 0x1F0;
/// `$f0..$f31` (32 x `u32`).
pub const CTX_FPR_BASE: i16 = 0x200;
/// `$k1` (`$27`, 128-bit) preserved across syscalls, interrupts, and switches.
pub const CTX_K1: i16 = 0x280;

// ---------------------------------------------------------------------------
// Internal TCB field offsets (128 bytes per entry at `EE_TCB_TABLE_ADDR`).
// ---------------------------------------------------------------------------

/// Previous thread ID in ready queue or semaphore wait queue (`-1` = none).
pub const TCB_PREV: i16 = 0x00;
/// Next thread ID in ready queue or semaphore wait queue (`-1` = none).
pub const TCB_NEXT: i16 = 0x04;
/// Thread status (`0` = free, or `THS_*`).
pub const TCB_STATUS: i16 = 0x08;
/// Current resume PC (or initial entry point while DORMANT).
pub const TCB_FUNC: i16 = 0x0C;
/// Saved `thread_context` frame pointer on user stack.
pub const TCB_CUR_STACK: i16 = 0x10;
/// Initial `$gp` register.
pub const TCB_GP: i16 = 0x14;
/// Current priority (`0..=127`, or `128` for `EENULL`).
pub const TCB_CUR_PRIO: i16 = 0x18;
/// Initial priority (`0..=127`, or `128` for `EENULL`).
pub const TCB_INIT_PRIO: i16 = 0x1C;
/// Wait type (`0` = none, `1` = sleep, `2` = semaphore).
pub const TCB_WAIT_TYPE: i16 = 0x20;
/// Semaphore ID when `wait_type == 2` (`-1` otherwise).
pub const TCB_SEMA_ID: i16 = 0x24;
/// Pending wakeup count.
pub const TCB_WAKEUP_COUNT: i16 = 0x28;
/// User thread attribute word.
pub const TCB_ATTR: i16 = 0x2C;
/// User thread option word.
pub const TCB_OPTION: i16 = 0x30;
/// Original entry function pointer from `CreateThread` (preserved across restarts).
pub const TCB_ENTRY_FUNC: i16 = 0x34;
/// Stack base pointer.
pub const TCB_INIT_STACK: i16 = 0x38;
/// Stack size in bytes.
pub const TCB_STACK_SIZE: i16 = 0x3C;
/// Root function pointer from `SetupThread`.
pub const TCB_ROOT: i16 = 0x40;
/// Heap base/end pointer (`SetupHeap`/`EndOfHeap`, inherited by child threads).
pub const TCB_HEAP_BASE: i16 = 0x44;
/// Non-zero while linked in `EE_READY_QUEUE_ADDR[current_priority]`.
pub const TCB_IN_READY: i16 = 0x48;
/// Initial `argc` recorded by `ExecPS2` (`07h`) for `InitMainThread` (`3Ch`).
pub const TCB_ARGC: i16 = 0x4C;
/// Initial `argv` pointer recorded by `ExecPS2` (`07h`) for `InitMainThread` (`3Ch`).
pub const TCB_ARGV: i16 = 0x50;

// ---------------------------------------------------------------------------
// Internal Semaphore field offsets (64 bytes per entry at `EE_SEMA_TABLE_ADDR`).
// ---------------------------------------------------------------------------

const SEMA_IN_USE: i16 = 0x00;
const SEMA_COUNT: i16 = 0x04;
const SEMA_MAX_COUNT: i16 = 0x08;
const SEMA_INIT_COUNT: i16 = 0x0C;
const SEMA_ATTR: i16 = 0x10;
const SEMA_OPTION: i16 = 0x14;
const SEMA_WAIT_THREADS: i16 = 0x18;
const SEMA_WAIT_HEAD: i16 = 0x1C;
const SEMA_WAIT_TAIL: i16 = 0x20;

// ---------------------------------------------------------------------------
// Internal INTC/DMAC handler node offsets (32 bytes per node).
// ---------------------------------------------------------------------------

/// Handler ID (`0` = free, `> 0` = active).
pub const HNODE_ID: i16 = 0x00;
/// Next node index in cause/channel chain (`-1` = end).
pub const HNODE_NEXT: i16 = 0x04;
/// User handler function pointer.
pub const HNODE_HANDLER: i16 = 0x08;
/// User `arg` pointer passed as `$a1`.
pub const HNODE_ARG: i16 = 0x0C;
/// User `flag` word.
pub const HNODE_FLAG: i16 = 0x10;
/// Cause/channel index (`0..15`).
pub const HNODE_CAUSE: i16 = 0x14;
/// Caller `$gp` captured at `AddIntcHandler`/`AddDmacHandler` time so handlers
/// run with a valid global pointer even when `EENULL` or a `$gp == 0` thread
/// is interrupted.
pub const HNODE_GP: i16 = 0x18;

/// Labels exported by Stage 3 emitters back to `ee_kernel.rs`.
pub struct Stage3Labels {
    /// `10h` `AddIntcHandler`.
    pub sys_10: Label,
    /// `11h` `RemoveIntcHandler`.
    pub sys_11: Label,
    /// `12h` `AddDmacHandler`.
    pub sys_12: Label,
    /// `13h` `RemoveDmacHandler`.
    pub sys_13: Label,
    /// `20h` `CreateThread`.
    pub sys_20: Label,
    /// `21h` `DeleteThread`.
    pub sys_21: Label,
    /// `22h` `StartThread`.
    pub sys_22: Label,
    /// `23h` `ExitThread`.
    pub sys_23: Label,
    /// `24h` `ExitDeleteThread`.
    pub sys_24: Label,
    /// `25h` `TerminateThread`.
    pub sys_25: Label,
    /// `26h` `iTerminateThread`.
    pub sys_26: Label,
    /// `29h` `ChangeThreadPriority`.
    pub sys_29: Label,
    /// `2Ah` `iChangeThreadPriority`.
    pub sys_2a: Label,
    /// `2Bh` `RotateThreadReadyQueue`.
    pub sys_2b: Label,
    /// `2Ch` `_iRotateThreadReadyQueue`.
    pub sys_2c: Label,
    /// `2Dh` `ReleaseWaitThread`.
    pub sys_2d: Label,
    /// `2Eh` `iReleaseWaitThread`.
    pub sys_2e: Label,
    /// `2Fh` `GetThreadId`.
    pub sys_2f: Label,
    /// `30h` `ReferThreadStatus` / `31h` `iReferThreadStatus`.
    pub sys_30: Label,
    /// `32h` `SleepThread`.
    pub sys_32: Label,
    /// `33h` `WakeupThread`.
    pub sys_33: Label,
    /// `34h` `iWakeupThread`.
    pub sys_34: Label,
    /// `35h` `CancelWakeupThread` / `36h` `iCancelWakeupThread`.
    pub sys_35: Label,
    /// `37h` `SuspendThread` / `38h` `iSuspendThread`.
    pub sys_37: Label,
    /// `39h` `ResumeThread`.
    pub sys_39: Label,
    /// `3Ah` `iResumeThread`.
    pub sys_3a: Label,
    /// `3Ch` `SetupThread`.
    pub sys_3c: Label,
    /// `3Dh` `SetupHeap`.
    pub sys_3d: Label,
    /// `3Eh` `EndOfHeap`.
    pub sys_3e: Label,
    /// `40h` `CreateSema`.
    pub sys_40: Label,
    /// `41h` `DeleteSema`.
    pub sys_41: Label,
    /// `42h` `SignalSema`.
    pub sys_42: Label,
    /// `43h` `iSignalSema`.
    pub sys_43: Label,
    /// `44h` `WaitSema`.
    pub sys_44: Label,
    /// `45h` `PollSema` / `46h` `iPollSema`.
    pub sys_45: Label,
    /// `47h` `ReferSemaStatus` / `48h` `iReferSemaStatus`.
    pub sys_47: Label,
    /// Reschedule entry jumped to from positive syscall / IRQ epilogue (`$k0 = src_frame`).
    pub reschedule_from_frame: Label,
    /// Callable subroutine resetting TCBs (`0..255`), 128 ready queues, 256
    /// semaphores, INTC & DMAC handler chains, and seeding TCB 0 & TCB 1.
    /// Clobbers `$t0..$t2`; preserves `$s0..$s7` and software `SREG[0..32]`.
    pub reset_tables: Label,
}

/// Allocates all Stage 3 labels upfront so `ee_kernel.rs` can reference them
/// before emitting the Stage 3 handlers.
pub fn alloc_stage3_labels(a: &mut Assembler) -> Stage3Labels {
    Stage3Labels {
        sys_10: a.new_label(),
        sys_11: a.new_label(),
        sys_12: a.new_label(),
        sys_13: a.new_label(),
        sys_20: a.new_label(),
        sys_21: a.new_label(),
        sys_22: a.new_label(),
        sys_23: a.new_label(),
        sys_24: a.new_label(),
        sys_25: a.new_label(),
        sys_26: a.new_label(),
        sys_29: a.new_label(),
        sys_2a: a.new_label(),
        sys_2b: a.new_label(),
        sys_2c: a.new_label(),
        sys_2d: a.new_label(),
        sys_2e: a.new_label(),
        sys_2f: a.new_label(),
        sys_30: a.new_label(),
        sys_32: a.new_label(),
        sys_33: a.new_label(),
        sys_34: a.new_label(),
        sys_35: a.new_label(),
        sys_37: a.new_label(),
        sys_39: a.new_label(),
        sys_3a: a.new_label(),
        sys_3c: a.new_label(),
        sys_3d: a.new_label(),
        sys_3e: a.new_label(),
        sys_40: a.new_label(),
        sys_41: a.new_label(),
        sys_42: a.new_label(),
        sys_43: a.new_label(),
        sys_44: a.new_label(),
        sys_45: a.new_label(),
        sys_47: a.new_label(),
        reschedule_from_frame: a.new_label(),
        reset_tables: a.new_label(),
    }
}

/// Emits boot-time initialization of the software SIF register table and calls
/// `lbl_reset_tables` to initialize Stage 3 TCB, ready-queue, semaphore, and
/// INTC/DMAC handler tables.
pub fn emit_stage3_boot_init(a: &mut Assembler, lbl_reset_tables: Label) {
    // 1. Zero 32 software SIF registers (`8001_1100h..8001_117Fh`).
    a.li32(reg::T0, EE_KERNEL_DATA_UC + 0x100);
    a.li32(reg::T1, EE_KERNEL_DATA_UC + 0x180);
    let zero_sreg = a.here();
    a.sw(reg::ZERO, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_sreg);
    a.nop();

    // 2..7. Initialize TCBs, ready queues, semaphores, handler chains, and TCB 0/1.
    a.jal(lbl_reset_tables);
    a.nop();
}

/// Emits the reusable `lbl_reset_tables` subroutine shared by EE boot and
/// syscall `07h` (`ExecPS2`).
///
/// Resets TCBs `0..255`, 128 ready queues, 256 semaphores, INTC & DMAC handler
/// tables, and seeds TCB 0 (`EENULL`) and TCB 1 (main thread). Leaves software
/// `SREG[0..32]` untouched. Clobbers only `$t0..$t2`.
pub fn emit_stage3_reset_tables_subroutine(a: &mut Assembler, lbl_reset_tables: Label) {
    a.bind(lbl_reset_tables);
    // 1. Zero TCB table (`8002_0000h..8002_7FFFh`).
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.li32(reg::T1, EE_TCB_TABLE_UC + EE_MAX_THREADS * EE_TCB_SIZE);
    let zero_tcb = a.here();
    a.sw(reg::ZERO, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_tcb);
    a.nop();

    // 2. Initialize all 128 ready queues (`8002_8000h..8002_83FFh`) to `-1`.
    a.li32(reg::T0, EE_READY_QUEUE_UC);
    a.li32(reg::T1, EE_READY_QUEUE_UC + EE_PRIORITY_COUNT * 8);
    a.addiu(reg::T2, reg::ZERO, -1);
    let init_rq = a.here();
    a.sw(reg::T2, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, init_rq);
    a.nop();

    // 3. Zero Semaphore table (`8003_0000h..8003_3FFFh`).
    a.li32(reg::T0, EE_SEMA_TABLE_UC);
    a.li32(reg::T1, EE_SEMA_TABLE_UC + EE_MAX_SEMAS * EE_SEMA_SIZE);
    let zero_sema = a.here();
    a.sw(reg::ZERO, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_sema);
    a.nop();

    // 4. Zero INTC/DMAC handler tables (`8003_4000h..8003_583Fh`, which also
    //    covers the `0Dh`/`0Eh`/`0Fh` exception vector tables at `8003_4E00h`)
    //    and built-in Timer 3 alarm table (`8003_6000h..8003_63FFh`), then set
    //    the 16 INTC heads and 16 DMAC heads to `-1`.
    a.li32(reg::T0, EE_HANDLER_TABLE_UC);
    a.li32(reg::T1, EE_ALARM_TABLE_UC + EE_ALARM_COUNT * EE_ALARM_SIZE);
    let zero_hdl = a.here();
    a.sw(reg::ZERO, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_hdl);
    a.nop();

    a.addiu(reg::T2, reg::ZERO, -1);
    a.li32(reg::T0, EE_INTC_HEADS_UC);
    a.li32(reg::T1, EE_INTC_HEADS_UC + EE_HANDLER_CAUSE_COUNT * 4);
    let init_ih = a.here();
    a.sw(reg::T2, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, init_ih);
    a.nop();

    a.li32(reg::T0, EE_DMAC_HEADS_UC);
    a.li32(reg::T1, EE_DMAC_HEADS_UC + EE_HANDLER_CAUSE_COUNT * 4);
    let init_dh = a.here();
    a.sw(reg::T2, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, init_dh);
    a.nop();

    // 5. Initialize TCB 0 (`EENULL` idle thread at `8008_1FC0h`).
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.addiu(reg::T1, reg::ZERO, -1);
    a.sw(reg::T1, reg::T0, TCB_PREV);
    a.sw(reg::T1, reg::T0, TCB_NEXT);
    a.addiu(reg::T2, reg::ZERO, THS_READY as i16);
    a.sw(reg::T2, reg::T0, TCB_STATUS);
    a.li32(reg::T2, EE_KERNEL_BASE | EE_NULL_PHYS);
    a.sw(reg::T2, reg::T0, TCB_FUNC);
    a.sw(reg::T2, reg::T0, TCB_ENTRY_FUNC);
    a.addiu(reg::T2, reg::ZERO, 128);
    a.sw(reg::T2, reg::T0, TCB_CUR_PRIO);
    a.sw(reg::T2, reg::T0, TCB_INIT_PRIO);
    a.sw(reg::T1, reg::T0, TCB_SEMA_ID);

    // 6. Initialize TCB 1 (main thread, `THS_RUN`, priority `0`).
    a.li32(reg::T0, EE_TCB_TABLE_UC + EE_TCB_SIZE);
    a.sw(reg::T1, reg::T0, TCB_PREV);
    a.sw(reg::T1, reg::T0, TCB_NEXT);
    a.addiu(reg::T2, reg::ZERO, THS_RUN as i16);
    a.sw(reg::T2, reg::T0, TCB_STATUS);
    a.sw(reg::T1, reg::T0, TCB_SEMA_ID);
    a.li32(reg::T2, 0x01FF_0000);
    a.sw(reg::T2, reg::T0, TCB_INIT_STACK);
    a.sw(reg::T2, reg::T0, TCB_HEAP_BASE);
    a.li32(reg::T2, 0x0001_0000);
    a.sw(reg::T2, reg::T0, TCB_STACK_SIZE);
    a.jr(reg::RA);
    a.nop();
}

/// Emits `sub_save_context_body` and `sub_restore_context_and_eret` for full
/// 128-bit GPR, `HI`/`LO`/`HI1`/`LO1`, `SA`, `FCR31`, `FPR0..31`, `EPC`, and
/// `COP0.Status` context save/restore (`0x280`-byte `thread_context` frame).
///
/// Calling convention:
/// - `sub_save_context_body`: caller must already store `$ra` at `CTX_RA($k0)`
///   and pass the 16-byte-aligned frame base in `$k0`. Clobbers ONLY `$k1`.
/// - `sub_restore_context_and_eret`: jump target (`$k0` = frame base). Restores
///   all registers, ensures `COP0.Status.EXL = 1`, and returns via `ERET`.
pub fn emit_context_switch_helpers(
    a: &mut Assembler,
    lbl_save_body: Label,
    lbl_restore_eret: Label,
) {
    // GPR slot order matching `ps2tek` `struct thread_context`:
    // `$at..$a3` (1..=7) -> `0x010..0x070`
    // `$t0..$t7` (8..=15) -> `0x080..0x0F0`
    // `$s0..$s7, $t8, $t9` (16..=25) -> `0x100..0x190`
    // `$gp, $sp, $fp, $ra` (28..=31) -> `0x1C0..0x1F0`
    const LOW_GPRS: [(u8, i16); 25] = [
        (reg::AT, 0x010),
        (reg::V0, 0x020),
        (reg::V1, 0x030),
        (reg::A0, 0x040),
        (reg::A1, 0x050),
        (reg::A2, 0x060),
        (reg::A3, 0x070),
        (reg::T0, 0x080),
        (reg::T1, 0x090),
        (reg::T2, 0x0A0),
        (reg::T3, 0x0B0),
        (reg::T4, 0x0C0),
        (reg::T5, 0x0D0),
        (reg::T6, 0x0E0),
        (reg::T7, 0x0F0),
        (reg::S0, 0x100),
        (reg::S1, 0x110),
        (reg::S2, 0x120),
        (reg::S3, 0x130),
        (reg::S4, 0x140),
        (reg::S5, 0x150),
        (reg::S6, 0x160),
        (reg::S7, 0x170),
        (reg::T8, 0x180),
        (reg::T9, 0x190),
    ];

    a.bind(lbl_save_body);
    for &(r, off) in &LOW_GPRS {
        a.sq(r, reg::K0, off);
    }
    a.sq(reg::GP, reg::K0, CTX_GP);
    a.sq(reg::SP, reg::K0, CTX_SP);
    a.sq(reg::FP, reg::K0, CTX_FP);

    a.mfhi(reg::K1);
    a.sd(reg::K1, reg::K0, CTX_HI0);
    a.mfhi1(reg::K1);
    a.sd(reg::K1, reg::K0, CTX_HI1);
    a.mflo(reg::K1);
    a.sd(reg::K1, reg::K0, CTX_LO0);
    a.mflo1(reg::K1);
    a.sd(reg::K1, reg::K0, CTX_LO1);

    a.mfsa(reg::K1);
    a.sw(reg::K1, reg::K0, CTX_SA);
    a.cfc1(reg::K1, 31);
    a.sw(reg::K1, reg::K0, CTX_FCR31);
    a.mfc0(reg::K1, cop0::EPC);
    a.sw(reg::K1, reg::K0, CTX_EPC);
    a.mfc0(reg::K1, cop0::STATUS);
    a.sw(reg::K1, reg::K0, CTX_STATUS);

    for f in 0u8..32 {
        a.swc1(f, reg::K0, CTX_FPR_BASE + i16::from(f) * 4);
    }
    a.jr(reg::RA);
    a.nop();

    // Restore full 128-bit context from `$k0` and return via `ERET`.
    a.bind(lbl_restore_eret);
    for f in 0u8..32 {
        a.lwc1(f, reg::K0, CTX_FPR_BASE + i16::from(f) * 4);
    }
    a.lw(reg::K1, reg::K0, CTX_FCR31);
    a.ctc1(reg::K1, 31);
    a.lw(reg::K1, reg::K0, CTX_SA);
    a.mtsa(reg::K1);

    a.ld(reg::K1, reg::K0, CTX_HI0);
    a.mthi(reg::K1);
    a.ld(reg::K1, reg::K0, CTX_HI1);
    a.mthi1(reg::K1);
    a.ld(reg::K1, reg::K0, CTX_LO0);
    a.mtlo(reg::K1);
    a.ld(reg::K1, reg::K0, CTX_LO1);
    a.mtlo1(reg::K1);

    a.lw(reg::K1, reg::K0, CTX_EPC);
    a.mtc0(reg::K1, cop0::EPC);
    a.lw(reg::K1, reg::K0, CTX_STATUS);
    a.ori(reg::K1, reg::K1, 0x0002); // guarantee EXL = 1 so ERET clears it cleanly
    a.mtc0(reg::K1, cop0::STATUS);
    a.sync();

    for &(r, off) in &LOW_GPRS {
        a.lq(r, reg::K0, off);
    }
    a.lq(reg::GP, reg::K0, CTX_GP);
    a.lq(reg::SP, reg::K0, CTX_SP);
    a.lq(reg::FP, reg::K0, CTX_FP);
    a.lq(reg::RA, reg::K0, CTX_RA);
    a.lq(reg::K1, reg::K0, CTX_K1);
    a.eret();
    a.nop();
}

/// Emits all Stage 3 syscalls (`10h..13h`, `20h..26h`, `29h..3Ah`, `3Ch..3Eh`,
/// `40h..46h`), internal ready-queue / semaphore-queue helpers, and the
/// cooperative priority rescheduler.
pub fn emit_stage3_handlers(
    a: &mut Assembler,
    lbls: &Stage3Labels,
    lbl_restore_eret: Label,
    lbl_launcher_wait: Label,
    lbl_stage_boot_argv: Label,
) {
    let sub_ready_enq_tail = a.new_label();
    let sub_ready_enq_head = a.new_label();
    let sub_ready_remove = a.new_label();
    let sub_sema_wait_enq = a.new_label();
    let sub_sema_wait_remove = a.new_label();
    let sub_add_handler = a.new_label();
    let sub_remove_handler = a.new_label();
    let lbl_thread_return_exit = a.new_label();

    emit_stage3_reset_tables_subroutine(a, lbls.reset_tables);

    // Small user-callable trampoline used as initial `$ra` for started threads:
    // if a thread function returns via `jr $ra`, invoke `ExitThread` (`23h`).
    a.bind(lbl_thread_return_exit);
    a.addiu(reg::V1, reg::ZERO, 0x23);
    a.syscall();
    a.nop();

    // ------------------------------------------------------------------------
    // INTC & DMAC Handler Syscalls (`10h..13h`; `ps2tek`, "BIOS EE Syscalls").
    // ------------------------------------------------------------------------

    // Syscall `10h` (`AddIntcHandler($a0=cause, $a1=fn, $a2=next, $a3=arg, $t0=flag)`).
    a.bind(lbls.sys_10);
    a.li32(reg::T1, EE_INTC_HEADS_UC);
    a.li32(reg::T2, EE_INTC_NODES_UC);
    a.j(sub_add_handler);
    a.nop();

    // Syscall `11h` (`RemoveIntcHandler($a0=cause, $a1=handler_id)`).
    a.bind(lbls.sys_11);
    a.li32(reg::T1, EE_INTC_HEADS_UC);
    a.li32(reg::T2, EE_INTC_NODES_UC);
    a.j(sub_remove_handler);
    a.nop();

    // Syscall `12h` (`AddDmacHandler($a0=ch, $a1=fn, $a2=next, $a3=arg, $t0=flag)`).
    a.bind(lbls.sys_12);
    a.li32(reg::T1, EE_DMAC_HEADS_UC);
    a.li32(reg::T2, EE_DMAC_NODES_UC);
    a.j(sub_add_handler);
    a.nop();

    // Syscall `13h` (`RemoveDmacHandler($a0=ch, $a1=handler_id)`).
    a.bind(lbls.sys_13);
    a.li32(reg::T1, EE_DMAC_HEADS_UC);
    a.li32(reg::T2, EE_DMAC_NODES_UC);
    a.j(sub_remove_handler);
    a.nop();

    // Shared `sub_add_handler`: `$t1 = heads_addr`, `$t2 = nodes_addr`.
    // Preserves `$s0..$s7`, `$sp`. Clobbers `$t3..$t9`, `$v0`.
    a.bind(sub_add_handler);
    let add_fail = a.new_label();
    let add_found_free = a.new_label();
    let add_ins_head = a.new_label();
    let add_ins_tail = a.new_label();
    let add_tail_empty = a.new_label();
    let add_commit = a.new_label();

    a.sltiu(reg::T3, reg::A0, EE_HANDLER_CAUSE_COUNT as i16);
    a.beq(reg::T3, reg::ZERO, add_fail);
    a.nop();
    a.beq(reg::A1, reg::ZERO, add_fail);
    a.nop();

    // Locate a free handler node (`node.id == 0`).
    a.mov(reg::T3, reg::ZERO); // free_idx
    a.mov(reg::T4, reg::T2); // node_ptr
    a.addiu(reg::T5, reg::ZERO, EE_HANDLER_NODE_COUNT as i16);
    let add_find_loop = a.here();
    a.lw(reg::T6, reg::T4, HNODE_ID);
    a.beq(reg::T6, reg::ZERO, add_found_free);
    a.nop();
    a.addiu(reg::T3, reg::T3, 1);
    a.addiu(reg::T4, reg::T4, EE_HANDLER_NODE_SIZE as i16);
    a.bne(reg::T3, reg::T5, add_find_loop);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, add_fail);
    a.nop();

    a.bind(add_found_free);
    // `$t5 = &heads[cause]`
    a.sll(reg::T5, reg::A0, 2);
    a.addu(reg::T5, reg::T1, reg::T5);

    // `next == 0` -> insert at queue head.
    a.beq(reg::A2, reg::ZERO, add_ins_head);
    a.nop();
    // `next == -1` -> append at queue tail.
    a.addiu(reg::T6, reg::ZERO, -1);
    a.beq(reg::A2, reg::T6, add_ins_tail);
    a.nop();
    // Reject `next < -1`.
    a.bltz(reg::A2, add_fail);
    a.nop();

    // `next > 0` -> insert before existing node with `id == next`.
    a.addiu(reg::T6, reg::ZERO, -1); // prev_idx = -1
    a.lw(reg::T7, reg::T5, 0); // cur_idx = heads[cause]
    let add_before_loop = a.here();
    let add_before_found = a.new_label();
    let add_before_head = a.new_label();
    a.bltz(reg::T7, add_fail);
    a.nop();
    a.sll(reg::T8, reg::T7, 5);
    a.addu(reg::T8, reg::T2, reg::T8); // cur_ptr
    a.lw(reg::T9, reg::T8, HNODE_ID);
    a.beq(reg::T9, reg::A2, add_before_found);
    a.nop();
    a.mov(reg::T6, reg::T7);
    a.lw(reg::T7, reg::T8, HNODE_NEXT);
    a.beq(reg::ZERO, reg::ZERO, add_before_loop);
    a.nop();

    a.bind(add_before_found);
    a.sw(reg::T7, reg::T4, HNODE_NEXT); // new.next = cur_idx
    a.bltz(reg::T6, add_before_head);
    a.nop();
    a.sll(reg::T8, reg::T6, 5);
    a.addu(reg::T8, reg::T2, reg::T8); // prev_ptr
    a.sw(reg::T3, reg::T8, HNODE_NEXT); // prev.next = free_idx
    a.beq(reg::ZERO, reg::ZERO, add_commit);
    a.nop();
    a.bind(add_before_head);
    a.sw(reg::T3, reg::T5, 0); // heads[cause] = free_idx
    a.beq(reg::ZERO, reg::ZERO, add_commit);
    a.nop();

    a.bind(add_ins_head);
    a.lw(reg::T6, reg::T5, 0);
    a.sw(reg::T6, reg::T4, HNODE_NEXT);
    a.sw(reg::T3, reg::T5, 0);
    a.beq(reg::ZERO, reg::ZERO, add_commit);
    a.nop();

    a.bind(add_ins_tail);
    a.addiu(reg::T6, reg::ZERO, -1);
    a.sw(reg::T6, reg::T4, HNODE_NEXT);
    a.lw(reg::T7, reg::T5, 0);
    a.bltz(reg::T7, add_tail_empty);
    a.nop();
    let add_tail_walk = a.here();
    let add_tail_append = a.new_label();
    a.sll(reg::T8, reg::T7, 5);
    a.addu(reg::T8, reg::T2, reg::T8);
    a.lw(reg::T9, reg::T8, HNODE_NEXT);
    a.bltz(reg::T9, add_tail_append);
    a.nop();
    a.mov(reg::T7, reg::T9);
    a.beq(reg::ZERO, reg::ZERO, add_tail_walk);
    a.nop();
    a.bind(add_tail_append);
    a.sw(reg::T3, reg::T8, HNODE_NEXT);
    a.beq(reg::ZERO, reg::ZERO, add_commit);
    a.nop();
    a.bind(add_tail_empty);
    a.sw(reg::T3, reg::T5, 0);

    a.bind(add_commit);
    a.li32(reg::T6, EE_KERNEL_DATA_UC);
    a.lw(reg::V0, reg::T6, DATA_NEXT_HANDLER_ID);
    a.addiu(reg::T7, reg::V0, 1);
    let add_id_ok = a.new_label();
    a.bgtz(reg::T7, add_id_ok);
    a.nop();
    a.addiu(reg::T7, reg::ZERO, 1);
    a.bind(add_id_ok);
    a.sw(reg::T7, reg::T6, DATA_NEXT_HANDLER_ID);

    a.sw(reg::V0, reg::T4, HNODE_ID);
    a.sw(reg::A1, reg::T4, HNODE_HANDLER);
    a.sw(reg::A3, reg::T4, HNODE_ARG);
    a.sw(reg::T0, reg::T4, HNODE_FLAG);
    a.sw(reg::A0, reg::T4, HNODE_CAUSE);
    // Capture caller `$gp` (falling back to main thread TCB 1 `$gp` when 0)
    // so INTC/DMAC handlers run with a valid global pointer even when `EENULL`
    // or a zero-`$gp` thread is interrupted.
    let add_gp_ok = a.new_label();
    a.mov(reg::T7, reg::GP);
    a.bne(reg::T7, reg::ZERO, add_gp_ok);
    a.nop();
    a.li32(reg::T6, EE_TCB_TABLE_UC + EE_TCB_SIZE);
    a.lw(reg::T7, reg::T6, TCB_GP);
    a.bind(add_gp_ok);
    a.sw(reg::T7, reg::T4, HNODE_GP);
    a.jr(reg::RA);
    a.nop();

    a.bind(add_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Shared `sub_remove_handler`: `$a0 = cause`, `$a1 = id`, `$t1 = heads`, `$t2 = nodes`.
    a.bind(sub_remove_handler);
    let rem_fail = a.new_label();
    let rem_found = a.new_label();
    let rem_at_head = a.new_label();
    let rem_unlink_done = a.new_label();

    a.sltiu(reg::T3, reg::A0, EE_HANDLER_CAUSE_COUNT as i16);
    a.beq(reg::T3, reg::ZERO, rem_fail);
    a.nop();
    a.blez(reg::A1, rem_fail);
    a.nop();
    a.sll(reg::T5, reg::A0, 2);
    a.addu(reg::T5, reg::T1, reg::T5); // &heads[cause]
    a.addiu(reg::T6, reg::ZERO, -1); // prev_idx = -1
    a.lw(reg::T7, reg::T5, 0); // cur_idx
    let rem_loop = a.here();
    a.bltz(reg::T7, rem_fail);
    a.nop();
    a.sll(reg::T8, reg::T7, 5);
    a.addu(reg::T8, reg::T2, reg::T8); // cur_ptr
    a.lw(reg::T9, reg::T8, HNODE_ID);
    a.beq(reg::T9, reg::A1, rem_found);
    a.nop();
    a.mov(reg::T6, reg::T7);
    a.lw(reg::T7, reg::T8, HNODE_NEXT);
    a.beq(reg::ZERO, reg::ZERO, rem_loop);
    a.nop();

    a.bind(rem_found);
    a.lw(reg::T3, reg::T8, HNODE_NEXT);
    a.bltz(reg::T6, rem_at_head);
    a.nop();
    a.sll(reg::T4, reg::T6, 5);
    a.addu(reg::T4, reg::T2, reg::T4);
    a.sw(reg::T3, reg::T4, HNODE_NEXT);
    a.beq(reg::ZERO, reg::ZERO, rem_unlink_done);
    a.nop();
    a.bind(rem_at_head);
    a.sw(reg::T3, reg::T5, 0);
    a.bind(rem_unlink_done);
    a.sw(reg::ZERO, reg::T8, HNODE_ID);
    a.addiu(reg::T4, reg::ZERO, -1);
    a.sw(reg::T4, reg::T8, HNODE_NEXT);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    a.bind(rem_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // ------------------------------------------------------------------------
    // Ready-queue & Semaphore wait-queue helpers.
    // All preserve `$s0..$s7`, `$ra`, `$a0`, `$a1`; clobber `$t0..$t6`.
    // ------------------------------------------------------------------------

    // `sub_ready_enq_tail($a0 = tid)`: append `tid` to `ready_queue[tcb.cur_prio]`.
    a.bind(sub_ready_enq_tail);
    let rqt_done = a.new_label();
    let rqt_empty = a.new_label();
    a.sll(reg::T0, reg::A0, 7);
    a.li32(reg::T6, EE_TCB_TABLE_UC);
    a.addu(reg::T0, reg::T6, reg::T0); // tcb
    a.lw(reg::T1, reg::T0, TCB_IN_READY);
    a.bne(reg::T1, reg::ZERO, rqt_done);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, TCB_IN_READY);
    a.addiu(reg::T1, reg::ZERO, -1);
    a.sw(reg::T1, reg::T0, TCB_NEXT);
    a.lw(reg::T1, reg::T0, TCB_CUR_PRIO);
    a.sll(reg::T2, reg::T1, 3);
    a.li32(reg::T5, EE_READY_QUEUE_UC);
    a.addu(reg::T2, reg::T5, reg::T2); // q
    a.lw(reg::T3, reg::T2, 4); // old tail
    a.sw(reg::T3, reg::T0, TCB_PREV);
    a.bltz(reg::T3, rqt_empty);
    a.nop();
    a.sll(reg::T4, reg::T3, 7);
    a.addu(reg::T4, reg::T6, reg::T4); // tail_tcb
    a.sw(reg::A0, reg::T4, TCB_NEXT);
    a.sw(reg::A0, reg::T2, 4);
    a.jr(reg::RA);
    a.nop();
    a.bind(rqt_empty);
    a.sw(reg::A0, reg::T2, 0);
    a.sw(reg::A0, reg::T2, 4);
    a.bind(rqt_done);
    a.jr(reg::RA);
    a.nop();

    // `sub_ready_enq_head($a0 = tid)`: prepend `tid` to `ready_queue[tcb.cur_prio]`.
    a.bind(sub_ready_enq_head);
    let rqh_done = a.new_label();
    let rqh_empty = a.new_label();
    a.sll(reg::T0, reg::A0, 7);
    a.li32(reg::T6, EE_TCB_TABLE_UC);
    a.addu(reg::T0, reg::T6, reg::T0);
    a.lw(reg::T1, reg::T0, TCB_IN_READY);
    a.bne(reg::T1, reg::ZERO, rqh_done);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, TCB_IN_READY);
    a.addiu(reg::T1, reg::ZERO, -1);
    a.sw(reg::T1, reg::T0, TCB_PREV);
    a.lw(reg::T1, reg::T0, TCB_CUR_PRIO);
    a.sll(reg::T2, reg::T1, 3);
    a.li32(reg::T5, EE_READY_QUEUE_UC);
    a.addu(reg::T2, reg::T5, reg::T2);
    a.lw(reg::T3, reg::T2, 0); // old head
    a.sw(reg::T3, reg::T0, TCB_NEXT);
    a.bltz(reg::T3, rqh_empty);
    a.nop();
    a.sll(reg::T4, reg::T3, 7);
    a.addu(reg::T4, reg::T6, reg::T4); // head_tcb
    a.sw(reg::A0, reg::T4, TCB_PREV);
    a.sw(reg::A0, reg::T2, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(rqh_empty);
    a.sw(reg::A0, reg::T2, 0);
    a.sw(reg::A0, reg::T2, 4);
    a.bind(rqh_done);
    a.jr(reg::RA);
    a.nop();

    // `sub_ready_remove($a0 = tid)`: unlink `tid` from `ready_queue[tcb.cur_prio]`.
    a.bind(sub_ready_remove);
    let rqr_done = a.new_label();
    let rqr_no_prev = a.new_label();
    let rqr_after_prev = a.new_label();
    let rqr_no_next = a.new_label();
    let rqr_after_next = a.new_label();
    a.sll(reg::T0, reg::A0, 7);
    a.li32(reg::T6, EE_TCB_TABLE_UC);
    a.addu(reg::T0, reg::T6, reg::T0);
    a.lw(reg::T1, reg::T0, TCB_IN_READY);
    a.beq(reg::T1, reg::ZERO, rqr_done);
    a.nop();
    a.sw(reg::ZERO, reg::T0, TCB_IN_READY);
    a.lw(reg::T1, reg::T0, TCB_CUR_PRIO);
    a.sll(reg::T2, reg::T1, 3);
    a.li32(reg::T5, EE_READY_QUEUE_UC);
    a.addu(reg::T2, reg::T5, reg::T2);
    a.lw(reg::T3, reg::T0, TCB_PREV);
    a.lw(reg::T4, reg::T0, TCB_NEXT);

    a.bltz(reg::T3, rqr_no_prev);
    a.nop();
    a.sll(reg::T5, reg::T3, 7);
    a.addu(reg::T5, reg::T6, reg::T5);
    a.sw(reg::T4, reg::T5, TCB_NEXT);
    a.beq(reg::ZERO, reg::ZERO, rqr_after_prev);
    a.nop();
    a.bind(rqr_no_prev);
    a.sw(reg::T4, reg::T2, 0);
    a.bind(rqr_after_prev);

    a.bltz(reg::T4, rqr_no_next);
    a.nop();
    a.sll(reg::T5, reg::T4, 7);
    a.addu(reg::T5, reg::T6, reg::T5);
    a.sw(reg::T3, reg::T5, TCB_PREV);
    a.beq(reg::ZERO, reg::ZERO, rqr_after_next);
    a.nop();
    a.bind(rqr_no_next);
    a.sw(reg::T3, reg::T2, 4);
    a.bind(rqr_after_next);

    a.addiu(reg::T5, reg::ZERO, -1);
    a.sw(reg::T5, reg::T0, TCB_PREV);
    a.sw(reg::T5, reg::T0, TCB_NEXT);
    a.bind(rqr_done);
    a.jr(reg::RA);
    a.nop();

    // `sub_sema_wait_enq($a0 = sid, $a1 = tid)`: append `tid` to `sema[sid]` wait queue.
    a.bind(sub_sema_wait_enq);
    let swe_empty = a.new_label();
    let swe_after = a.new_label();
    a.sll(reg::T0, reg::A0, 6);
    a.li32(reg::T5, EE_SEMA_TABLE_UC);
    a.addu(reg::T0, reg::T5, reg::T0); // sema
    a.sll(reg::T1, reg::A1, 7);
    a.li32(reg::T6, EE_TCB_TABLE_UC);
    a.addu(reg::T1, reg::T6, reg::T1); // tcb
    a.lw(reg::T2, reg::T0, SEMA_WAIT_TAIL);
    a.sw(reg::T2, reg::T1, TCB_PREV);
    a.addiu(reg::T3, reg::ZERO, -1);
    a.sw(reg::T3, reg::T1, TCB_NEXT);
    a.bltz(reg::T2, swe_empty);
    a.nop();
    a.sll(reg::T4, reg::T2, 7);
    a.addu(reg::T4, reg::T6, reg::T4);
    a.sw(reg::A1, reg::T4, TCB_NEXT);
    a.sw(reg::A1, reg::T0, SEMA_WAIT_TAIL);
    a.beq(reg::ZERO, reg::ZERO, swe_after);
    a.nop();
    a.bind(swe_empty);
    a.sw(reg::A1, reg::T0, SEMA_WAIT_HEAD);
    a.sw(reg::A1, reg::T0, SEMA_WAIT_TAIL);
    a.bind(swe_after);
    a.lw(reg::T3, reg::T0, SEMA_WAIT_THREADS);
    a.addiu(reg::T3, reg::T3, 1);
    a.sw(reg::T3, reg::T0, SEMA_WAIT_THREADS);
    a.jr(reg::RA);
    a.nop();

    // `sub_sema_wait_remove($a0 = sid, $a1 = tid)`: unlink `tid` from `sema[sid]` wait queue.
    a.bind(sub_sema_wait_remove);
    let swr_no_prev = a.new_label();
    let swr_after_prev = a.new_label();
    let swr_no_next = a.new_label();
    let swr_after_next = a.new_label();
    let swr_wt_ok = a.new_label();
    a.sll(reg::T0, reg::A0, 6);
    a.li32(reg::T5, EE_SEMA_TABLE_UC);
    a.addu(reg::T0, reg::T5, reg::T0); // sema
    a.sll(reg::T1, reg::A1, 7);
    a.li32(reg::T6, EE_TCB_TABLE_UC);
    a.addu(reg::T1, reg::T6, reg::T1); // tcb
    a.lw(reg::T2, reg::T1, TCB_PREV);
    a.lw(reg::T3, reg::T1, TCB_NEXT);

    a.bltz(reg::T2, swr_no_prev);
    a.nop();
    a.sll(reg::T4, reg::T2, 7);
    a.addu(reg::T4, reg::T6, reg::T4);
    a.sw(reg::T3, reg::T4, TCB_NEXT);
    a.beq(reg::ZERO, reg::ZERO, swr_after_prev);
    a.nop();
    a.bind(swr_no_prev);
    a.sw(reg::T3, reg::T0, SEMA_WAIT_HEAD);
    a.bind(swr_after_prev);

    a.bltz(reg::T3, swr_no_next);
    a.nop();
    a.sll(reg::T4, reg::T3, 7);
    a.addu(reg::T4, reg::T6, reg::T4);
    a.sw(reg::T2, reg::T4, TCB_PREV);
    a.beq(reg::ZERO, reg::ZERO, swr_after_next);
    a.nop();
    a.bind(swr_no_next);
    a.sw(reg::T2, reg::T0, SEMA_WAIT_TAIL);
    a.bind(swr_after_next);

    a.addiu(reg::T4, reg::ZERO, -1);
    a.sw(reg::T4, reg::T1, TCB_PREV);
    a.sw(reg::T4, reg::T1, TCB_NEXT);
    a.lw(reg::T4, reg::T0, SEMA_WAIT_THREADS);
    a.blez(reg::T4, swr_wt_ok);
    a.nop();
    a.addiu(reg::T4, reg::T4, -1);
    a.sw(reg::T4, reg::T0, SEMA_WAIT_THREADS);
    a.bind(swr_wt_ok);
    a.jr(reg::RA);
    a.nop();

    // ------------------------------------------------------------------------
    // Cooperative Strict-Priority Rescheduler (`$k0 = src_frame`).
    // Entered with `COP0.Status.EXL = 1` and `$sp` on kernel/IRQ stack.
    // Never returns via `jr $ra`; finishes via `lbl_restore_eret`, `EENULL`, or
    // `lbl_launcher_wait`.
    // ------------------------------------------------------------------------
    a.bind(lbls.reschedule_from_frame);
    let resched_scan_done = a.new_label();
    let resched_not_running = a.new_label();
    let resched_switch = a.new_label();
    let resched_no_ready = a.new_label();
    let resched_idle_null = a.new_label();
    let sub_copy_frame_to_user_stack = a.new_label();

    a.mov(reg::S1, reg::K0); // $s1 = src_frame
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.sw(reg::ZERO, reg::T0, DATA_NEED_RESCHED);
    a.sw(reg::ZERO, reg::T0, DATA_IRQ_RESCHED);
    a.lw(reg::S0, reg::T0, DATA_CUR_TID); // $s0 = old_tid

    // Scan ready queues `0..128` for highest-priority (lowest index) READY thread.
    a.mov(reg::S2, reg::ZERO); // $s2 = best_prio
    a.addiu(reg::S3, reg::ZERO, -1); // $s3 = best_tid (-1 if none)
    a.li32(reg::T0, EE_READY_QUEUE_UC);
    a.addiu(reg::T1, reg::ZERO, EE_PRIORITY_COUNT as i16);
    let resched_scan = a.here();
    a.lw(reg::T2, reg::T0, 0); // head
    a.bgez(reg::T2, resched_scan_done);
    a.nop();
    a.addiu(reg::S2, reg::S2, 1);
    a.addiu(reg::T0, reg::T0, 8);
    a.bne(reg::S2, reg::T1, resched_scan);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, resched_scan_done);
    a.nop();
    a.bind(resched_scan_done);
    // If `$s2 < 128`, `$t2` holds `best_tid`.
    let resched_has_best_done = a.new_label();
    a.beq(reg::S2, reg::T1, resched_has_best_done);
    a.nop();
    a.mov(reg::S3, reg::T2);
    a.bind(resched_has_best_done);

    // If `old_tid == 0`, handle in `resched_not_running`.
    a.beq(reg::S0, reg::ZERO, resched_not_running);
    a.nop();

    // Load `old_tcb` (`$s4`) and inspect `old_tcb.status`.
    a.sll(reg::S4, reg::S0, 7);
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.addu(reg::S4, reg::T0, reg::S4);
    a.lw(reg::T1, reg::S4, TCB_STATUS);
    a.addiu(reg::T2, reg::ZERO, THS_RUN as i16);
    a.bne(reg::T1, reg::T2, resched_not_running);
    a.nop();

    // `old_tid` is still `THS_RUN`: only preempt if `best_prio < old_tcb.cur_prio`.
    a.lw(reg::T3, reg::S4, TCB_CUR_PRIO);
    a.slt(reg::T4, reg::S2, reg::T3);
    let resched_preempt = a.new_label();
    a.bne(reg::T4, reg::ZERO, resched_preempt);
    a.nop();
    // Stay on `old_tid` directly from `src_frame` (no user-stack traffic!).
    a.mov(reg::K0, reg::S1);
    a.j(lbl_restore_eret);
    a.nop();

    a.bind(resched_preempt);
    // Save `src_frame` onto `old_tid`'s user stack, mark `THS_READY`, enqueue at HEAD.
    a.jal(sub_copy_frame_to_user_stack);
    a.nop();
    a.addiu(reg::T0, reg::ZERO, THS_READY as i16);
    a.sw(reg::T0, reg::S4, TCB_STATUS);
    a.mov(reg::A0, reg::S0);
    a.jal(sub_ready_enq_head);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, resched_switch);
    a.nop();

    a.bind(resched_not_running);
    // If `old_tid != 0 && best_tid == old_tid`, resume `old_tid` straight from `src_frame`.
    let resched_must_save = a.new_label();
    a.beq(reg::S0, reg::ZERO, resched_must_save);
    a.nop();
    a.bne(reg::S3, reg::S0, resched_must_save);
    a.nop();
    a.mov(reg::A0, reg::S0);
    a.jal(sub_ready_remove);
    a.nop();
    a.addiu(reg::T0, reg::ZERO, THS_RUN as i16);
    a.sw(reg::T0, reg::S4, TCB_STATUS);
    a.mov(reg::K0, reg::S1);
    a.j(lbl_restore_eret);
    a.nop();

    a.bind(resched_must_save);
    let resched_old_is_null = a.new_label();
    a.beq(reg::S0, reg::ZERO, resched_old_is_null);
    a.nop();
    // Save `old_tid`'s context only if it is alive (not free `0` and not `THS_DORMANT`).
    a.lw(reg::T1, reg::S4, TCB_STATUS);
    a.beq(reg::T1, reg::ZERO, resched_switch);
    a.nop();
    a.addiu(reg::T2, reg::ZERO, THS_DORMANT as i16);
    a.beq(reg::T1, reg::T2, resched_switch);
    a.nop();
    a.jal(sub_copy_frame_to_user_stack);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, resched_switch);
    a.nop();

    a.bind(resched_old_is_null);
    // Mark `EENULL` (`tid = 0`) back to `THS_READY` before switching out.
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.addiu(reg::T1, reg::ZERO, THS_READY as i16);
    a.sw(reg::T1, reg::T0, TCB_STATUS);

    a.bind(resched_switch);
    a.bltz(reg::S3, resched_no_ready);
    a.nop();
    // Dequeue `best_tid` (`$s3`), mark `THS_RUN`, update `DATA_CUR_TID`, restore!
    a.mov(reg::A0, reg::S3);
    a.jal(sub_ready_remove);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.sw(reg::S3, reg::T0, DATA_CUR_TID);
    a.sll(reg::T1, reg::S3, 7);
    a.li32(reg::T2, EE_TCB_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1); // best_tcb
    a.addiu(reg::T3, reg::ZERO, THS_RUN as i16);
    a.sw(reg::T3, reg::T1, TCB_STATUS);
    a.lw(reg::K0, reg::T1, TCB_CUR_STACK);
    a.j(lbl_restore_eret);
    a.nop();

    // No user thread is READY: check if any user thread (`1..=255`) is still
    // RUN/READY/WAIT/SUSPEND (`status & 0x0F != 0`). If so, run `EENULL` with
    // interrupts enabled; otherwise jump cleanly to `lbl_launcher_wait`!
    a.bind(resched_no_ready);
    a.li32(reg::T0, EE_TCB_TABLE_UC + EE_TCB_SIZE); // tid = 1
    a.li32(reg::T1, EE_TCB_TABLE_UC + EE_MAX_THREADS * EE_TCB_SIZE);
    let check_alive = a.here();
    a.lw(reg::T2, reg::T0, TCB_STATUS);
    a.andi(reg::T2, reg::T2, 0x0F);
    a.bne(reg::T2, reg::ZERO, resched_idle_null);
    a.nop();
    a.addiu(reg::T0, reg::T0, EE_TCB_SIZE as i16);
    a.bne(reg::T0, reg::T1, check_alive);
    a.nop();

    // Zero active/waiting/suspended user threads remain: clean launcher exit.
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.sw(reg::ZERO, reg::T0, DATA_CUR_TID);
    a.j(lbl_launcher_wait);
    a.nop();

    // At least one user thread is WAIT/SUSPEND: idle in `EENULL` with IRQs on.
    a.bind(resched_idle_null);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.sw(reg::ZERO, reg::T0, DATA_CUR_TID);
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.addiu(reg::T1, reg::ZERO, THS_RUN as i16);
    a.sw(reg::T1, reg::T0, TCB_STATUS);
    a.lw(reg::GP, reg::T0, EE_TCB_SIZE as i16 + TCB_GP);
    a.li32(reg::K0, EE_KERNEL_BASE | EE_NULL_PHYS);
    a.mtc0(reg::K0, cop0::EPC);
    a.li32(reg::K1, EE_BOOT_STATUS | 0x0002); // EXL=1, ERET clears EXL -> IRQs enabled
    a.mtc0(reg::K1, cop0::STATUS);
    a.sync();
    a.eret();
    a.nop();

    // Helper `sub_copy_frame_to_user_stack`: copies `CTX_SIZE` (656 B) from
    // `$s1` (`src_frame`) onto `$s4`'s user stack (`(user_sp & !0xF) - CTX_SIZE`),
    // falling back to `EE_CTX_FALLBACK_UC + old_tid * CTX_SIZE` if pushing
    // `CTX_SIZE` would underflow below `old_tcb.init_stack` (e.g. early-SDK
    // 512-byte `cdvd` callback threads), and updates `old_tcb.current_stack`
    // and `old_tcb.func`.
    a.bind(sub_copy_frame_to_user_stack);
    let copy_dst_ok = a.new_label();
    a.lw(reg::T5, reg::S1, CTX_SP); // user_sp (low 32 bits)
    a.addiu(reg::T1, reg::ZERO, -16);
    a.and(reg::T0, reg::T5, reg::T1);
    a.addiu(reg::T0, reg::T0, -CTX_SIZE); // candidate dst frame on user stack
    a.lw(reg::T2, reg::S4, TCB_INIT_STACK);
    a.beq(reg::T2, reg::ZERO, copy_dst_ok);
    a.nop();
    // Only redirect when `user_sp >= init_stack` and `dst < init_stack`.
    a.sltu(reg::T3, reg::T5, reg::T2);
    a.bne(reg::T3, reg::ZERO, copy_dst_ok);
    a.nop();
    a.sltu(reg::T3, reg::T0, reg::T2);
    a.beq(reg::T3, reg::ZERO, copy_dst_ok);
    a.nop();
    a.sll(reg::T0, reg::S0, 9); // old_tid * 512
    a.sll(reg::T3, reg::S0, 7); // old_tid * 128
    a.addu(reg::T0, reg::T0, reg::T3); // old_tid * 640
    a.sll(reg::T3, reg::S0, 4); // old_tid * 16
    a.addu(reg::T0, reg::T0, reg::T3); // old_tid * 656 (`0x290`)
    a.li32(reg::T3, EE_CTX_FALLBACK_UC);
    a.addu(reg::T0, reg::T3, reg::T0);
    a.bind(copy_dst_ok);
    a.sw(reg::T0, reg::S4, TCB_CUR_STACK);
    a.lw(reg::T1, reg::S1, CTX_EPC);
    a.sw(reg::T1, reg::S4, TCB_FUNC);
    a.mov(reg::T2, reg::S1); // src cursor
    a.addiu(reg::T3, reg::S1, CTX_SIZE); // src end
    let copy_ctx = a.here();
    a.ld(reg::T4, reg::T2, 0);
    a.sd(reg::T4, reg::T0, 0);
    a.addiu(reg::T2, reg::T2, 8);
    a.addiu(reg::T0, reg::T0, 8);
    a.bne(reg::T2, reg::T3, copy_ctx);
    a.nop();
    a.jr(reg::RA);
    a.nop();

    // ------------------------------------------------------------------------
    // EE Thread Syscalls (`20h..26h`, `29h..3Ah`, `3Ch..3Eh`).
    // ------------------------------------------------------------------------

    // Syscall `20h` (`CreateThread(ThreadParam* $a0) -> tid | -1`).
    a.bind(lbls.sys_20);
    let s20_fail = a.new_label();
    let s20_found = a.new_label();
    a.beq(reg::A0, reg::ZERO, s20_fail);
    a.nop();
    a.lw(reg::T0, reg::A0, 0x14); // initial_priority
    a.sltiu(reg::T1, reg::T0, EE_PRIORITY_COUNT as i16);
    a.beq(reg::T1, reg::ZERO, s20_fail);
    a.nop();
    a.lw(reg::T2, reg::A0, 0x0C); // stack_size
    a.bltz(reg::T2, s20_fail);
    a.nop();

    // Find first free TCB in `1..=255`.
    a.addiu(reg::T3, reg::ZERO, 1); // tid
    a.li32(reg::T4, EE_TCB_TABLE_UC + EE_TCB_SIZE);
    a.addiu(reg::T5, reg::ZERO, EE_MAX_THREADS as i16);
    let s20_scan = a.here();
    a.lw(reg::T6, reg::T4, TCB_STATUS);
    a.beq(reg::T6, reg::ZERO, s20_found);
    a.nop();
    a.addiu(reg::T3, reg::T3, 1);
    a.addiu(reg::T4, reg::T4, EE_TCB_SIZE as i16);
    a.bne(reg::T3, reg::T5, s20_scan);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s20_fail);
    a.nop();

    a.bind(s20_found);
    // `$t3 = new_tid`, `$t4 = new_tcb`, `$t0 = initial_priority`, `$t2 = stack_size`.
    a.addiu(reg::T1, reg::ZERO, -1);
    a.sw(reg::T1, reg::T4, TCB_PREV);
    a.sw(reg::T1, reg::T4, TCB_NEXT);
    a.addiu(reg::T5, reg::ZERO, THS_DORMANT as i16);
    a.sw(reg::T5, reg::T4, TCB_STATUS);
    a.lw(reg::T5, reg::A0, 0x04); // func
    a.sw(reg::T5, reg::T4, TCB_FUNC);
    a.sw(reg::T5, reg::T4, TCB_ENTRY_FUNC);
    a.lw(reg::T5, reg::A0, 0x08); // stack
    a.sw(reg::T5, reg::T4, TCB_INIT_STACK);
    a.sw(reg::T2, reg::T4, TCB_STACK_SIZE);
    a.addu(reg::T6, reg::T5, reg::T2);
    a.addiu(reg::T7, reg::ZERO, -16);
    a.and(reg::T6, reg::T6, reg::T7);
    a.sw(reg::T6, reg::T4, TCB_CUR_STACK);
    a.lw(reg::T5, reg::A0, 0x10); // gp_reg
    a.sw(reg::T5, reg::T4, TCB_GP);
    a.sw(reg::T0, reg::T4, TCB_CUR_PRIO);
    a.sw(reg::T0, reg::T4, TCB_INIT_PRIO);
    a.sw(reg::ZERO, reg::T4, TCB_WAIT_TYPE);
    a.sw(reg::T1, reg::T4, TCB_SEMA_ID);
    a.sw(reg::ZERO, reg::T4, TCB_WAKEUP_COUNT);
    a.lw(reg::T5, reg::A0, 0x1C); // attr
    a.sw(reg::T5, reg::T4, TCB_ATTR);
    a.lw(reg::T5, reg::A0, 0x20); // option
    a.sw(reg::T5, reg::T4, TCB_OPTION);
    a.sw(reg::ZERO, reg::T4, TCB_ROOT);
    a.sw(reg::ZERO, reg::T4, TCB_IN_READY);

    // Inherit parent thread's `heap_base` (`ps2tek`, "BIOS EE Syscalls" 20h).
    a.li32(reg::T5, EE_KERNEL_DATA_UC);
    a.lw(reg::T6, reg::T5, DATA_CUR_TID);
    let s20_heap_fallback = a.new_label();
    let s20_heap_store = a.new_label();
    a.beq(reg::T6, reg::ZERO, s20_heap_fallback);
    a.nop();
    a.sll(reg::T6, reg::T6, 7);
    a.li32(reg::T7, EE_TCB_TABLE_UC);
    a.addu(reg::T6, reg::T7, reg::T6);
    a.lw(reg::T6, reg::T6, TCB_HEAP_BASE);
    a.beq(reg::ZERO, reg::ZERO, s20_heap_store);
    a.nop();
    a.bind(s20_heap_fallback);
    a.lw(reg::T6, reg::T5, DATA_HEAP_END);
    a.bind(s20_heap_store);
    a.sw(reg::T6, reg::T4, TCB_HEAP_BASE);

    a.mov(reg::V0, reg::T3);
    a.jr(reg::RA);
    a.nop();

    a.bind(s20_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscall `21h` (`DeleteThread($a0 = tid)`).
    a.bind(lbls.sys_21);
    let s21_fail = a.new_label();
    a.blez(reg::A0, s21_fail);
    a.nop();
    a.sltiu(reg::T0, reg::A0, EE_MAX_THREADS as i16);
    a.beq(reg::T0, reg::ZERO, s21_fail);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_CUR_TID);
    a.beq(reg::A0, reg::T1, s21_fail);
    a.nop();
    a.sll(reg::T2, reg::A0, 7);
    a.li32(reg::T3, EE_TCB_TABLE_UC);
    a.addu(reg::T2, reg::T3, reg::T2);
    a.lw(reg::T4, reg::T2, TCB_STATUS);
    a.addiu(reg::T5, reg::ZERO, THS_DORMANT as i16);
    a.bne(reg::T4, reg::T5, s21_fail);
    a.nop();
    a.sw(reg::ZERO, reg::T2, TCB_STATUS);
    a.sw(reg::ZERO, reg::T2, TCB_IN_READY);
    a.addiu(reg::T5, reg::ZERO, -1);
    a.sw(reg::T5, reg::T2, TCB_PREV);
    a.sw(reg::T5, reg::T2, TCB_NEXT);
    // Return deleted thread ID on success (`ps2autotests` `delete.elf`, `exit.elf`).
    a.mov(reg::V0, reg::A0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s21_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscall `22h` (`StartThread($a0 = tid, $a1 = arg)`).
    a.bind(lbls.sys_22);
    let s22_fail = a.new_label();
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.blez(reg::A0, s22_fail);
    a.nop();
    a.sltiu(reg::T0, reg::A0, EE_MAX_THREADS as i16);
    a.beq(reg::T0, reg::ZERO, s22_fail);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_CUR_TID);
    a.beq(reg::A0, reg::T1, s22_fail);
    a.nop();
    a.sll(reg::T2, reg::A0, 7);
    a.li32(reg::T3, EE_TCB_TABLE_UC);
    a.addu(reg::T2, reg::T3, reg::T2); // tcb
    a.lw(reg::T4, reg::T2, TCB_STATUS);
    a.addiu(reg::T5, reg::ZERO, THS_DORMANT as i16);
    a.bne(reg::T4, reg::T5, s22_fail);
    a.nop();

    // Build initial `thread_context` at `((init_stack + stack_size) & !0xF) - CTX_SIZE`,
    // or in `EE_CTX_FALLBACK_UC + tid * CTX_SIZE` when `frame_ptr < init_stack`
    // (small-stack threads with `stack_size < 0x280`, e.g. 512-byte callback threads).
    let s22_frame_ok = a.new_label();
    a.lw(reg::T6, reg::T2, TCB_INIT_STACK);
    a.lw(reg::T5, reg::T2, TCB_STACK_SIZE);
    a.addu(reg::T4, reg::T6, reg::T5);
    a.addiu(reg::T5, reg::ZERO, -16);
    a.and(reg::T4, reg::T4, reg::T5); // stack_top
    a.addiu(reg::T5, reg::T4, -CTX_SIZE); // candidate frame_ptr on user stack
    a.beq(reg::T6, reg::ZERO, s22_frame_ok);
    a.nop();
    a.sltu(reg::T7, reg::T5, reg::T6);
    a.beq(reg::T7, reg::ZERO, s22_frame_ok);
    a.nop();
    a.sll(reg::T5, reg::A0, 9);
    a.sll(reg::T7, reg::A0, 7);
    a.addu(reg::T5, reg::T5, reg::T7);
    a.sll(reg::T7, reg::A0, 4);
    a.addu(reg::T5, reg::T5, reg::T7);
    a.li32(reg::T7, EE_CTX_FALLBACK_UC);
    a.addu(reg::T5, reg::T7, reg::T5);
    a.bind(s22_frame_ok);

    // Zero all 640 bytes of the initial frame.
    a.mov(reg::T6, reg::T5);
    a.addiu(reg::T7, reg::T5, CTX_SIZE);
    let s22_zero = a.here();
    a.sw(reg::ZERO, reg::T6, 0);
    a.addiu(reg::T6, reg::T6, 4);
    a.bne(reg::T6, reg::T7, s22_zero);
    a.nop();

    // Populate initial EPC, Status, `$a0`, `$gp`, `$sp`, `$ra`.
    a.lw(reg::T6, reg::T2, TCB_ENTRY_FUNC);
    a.sw(reg::T6, reg::T5, CTX_EPC);
    a.sw(reg::T6, reg::T2, TCB_FUNC);
    a.li32(reg::T6, EE_BOOT_STATUS | 0x0002);
    a.sw(reg::T6, reg::T5, CTX_STATUS);
    a.sd(reg::A1, reg::T5, CTX_A0);
    a.lw(reg::T6, reg::T2, TCB_GP);
    a.sd(reg::T6, reg::T5, CTX_GP);
    a.sd(reg::T4, reg::T5, CTX_SP);
    // Load `lbl_thread_return_exit` address via `bal` or resolved label helper:
    // we're inside KSEG0 (`8000_xxxx`), so we compute PC-relative address cleanly
    // after `lbl_thread_return_exit` is already bound!
    let ret_exit_addr = a.label_addr(lbl_thread_return_exit).expect("lbl_thread_return_exit bound");
    a.li32(reg::T6, ret_exit_addr);
    a.sd(reg::T6, reg::T5, CTX_RA);

    // Finalize TCB and enqueue at tail of `init_priority`.
    a.sw(reg::T5, reg::T2, TCB_CUR_STACK);
    a.lw(reg::T6, reg::T2, TCB_INIT_PRIO);
    a.sw(reg::T6, reg::T2, TCB_CUR_PRIO);
    a.sw(reg::ZERO, reg::T2, TCB_WAIT_TYPE);
    a.addiu(reg::T6, reg::ZERO, -1);
    a.sw(reg::T6, reg::T2, TCB_SEMA_ID);
    a.sw(reg::ZERO, reg::T2, TCB_WAKEUP_COUNT);
    a.addiu(reg::T6, reg::ZERO, THS_READY as i16);
    a.sw(reg::T6, reg::T2, TCB_STATUS);

    a.jal(sub_ready_enq_tail); // `$a0` still holds `tid`
    a.nop();

    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_NEED_RESCHED);
    // Return started thread ID on success (`ps2autotests` `exit.elf`, `terminate.elf`).
    a.mov(reg::V0, reg::A0);
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    a.bind(s22_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Syscall `23h` (`ExitThread()`).
    a.bind(lbls.sys_23);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::A0, reg::T0, DATA_CUR_TID);
    a.jal(sub_ready_remove);
    a.nop();
    a.sll(reg::T1, reg::A0, 7);
    a.li32(reg::T2, EE_TCB_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1);
    a.addiu(reg::T3, reg::ZERO, THS_DORMANT as i16);
    a.sw(reg::T3, reg::T1, TCB_STATUS);
    a.lw(reg::T3, reg::T1, TCB_ENTRY_FUNC);
    a.sw(reg::T3, reg::T1, TCB_FUNC);
    a.lw(reg::T3, reg::T1, TCB_INIT_PRIO);
    a.sw(reg::T3, reg::T1, TCB_CUR_PRIO);
    a.sw(reg::ZERO, reg::T1, TCB_WAIT_TYPE);
    a.addiu(reg::T3, reg::ZERO, -1);
    a.sw(reg::T3, reg::T1, TCB_SEMA_ID);
    a.sw(reg::ZERO, reg::T1, TCB_WAKEUP_COUNT);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T3, reg::ZERO, 1);
    a.sw(reg::T3, reg::T0, DATA_NEED_RESCHED);
    a.mov(reg::V0, reg::ZERO);
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Syscall `24h` (`ExitDeleteThread()`).
    a.bind(lbls.sys_24);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::A0, reg::T0, DATA_CUR_TID);
    a.jal(sub_ready_remove);
    a.nop();
    a.sll(reg::T1, reg::A0, 7);
    a.li32(reg::T2, EE_TCB_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1);
    a.sw(reg::ZERO, reg::T1, TCB_STATUS);
    a.sw(reg::ZERO, reg::T1, TCB_IN_READY);
    a.addiu(reg::T3, reg::ZERO, -1);
    a.sw(reg::T3, reg::T1, TCB_PREV);
    a.sw(reg::T3, reg::T1, TCB_NEXT);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T3, reg::ZERO, 1);
    a.sw(reg::T3, reg::T0, DATA_NEED_RESCHED);
    a.mov(reg::V0, reg::ZERO);
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Syscall `25h` (`TerminateThread($a0 = tid)`): wraps `26h` and reschedules.
    a.bind(lbls.sys_25);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.jal(lbls.sys_26);
    a.nop();
    let s25_done = a.new_label();
    a.bltz(reg::V0, s25_done);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_NEED_RESCHED);
    a.bind(s25_done);
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Syscall `26h` (`iTerminateThread($a0 = tid)`). Preserves `$s0..$s7`, `$sp`.
    a.bind(lbls.sys_26);
    let s26_fail = a.new_label();
    let s26_check_wait = a.new_label();
    let s26_reset = a.new_label();
    let s26_no_irq = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);

    a.blez(reg::A0, s26_fail);
    a.nop();
    a.sltiu(reg::T0, reg::A0, EE_MAX_THREADS as i16);
    a.beq(reg::T0, reg::ZERO, s26_fail);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_CUR_TID);
    a.beq(reg::A0, reg::T1, s26_fail);
    a.nop();

    a.mov(reg::S0, reg::A0); // tid
    a.sll(reg::S1, reg::S0, 7);
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.addu(reg::S1, reg::T0, reg::S1); // tcb
    a.lw(reg::T1, reg::S1, TCB_STATUS);
    a.beq(reg::T1, reg::ZERO, s26_fail);
    a.nop();
    a.addiu(reg::T2, reg::ZERO, THS_RUN as i16);
    a.beq(reg::T1, reg::T2, s26_fail);
    a.nop();
    a.addiu(reg::T2, reg::ZERO, THS_DORMANT as i16);
    a.beq(reg::T1, reg::T2, s26_fail);
    a.nop();

    // If `THS_READY`, remove from ready queue.
    a.addiu(reg::T2, reg::ZERO, THS_READY as i16);
    a.bne(reg::T1, reg::T2, s26_check_wait);
    a.nop();
    a.mov(reg::A0, reg::S0);
    a.jal(sub_ready_remove);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s26_reset);
    a.nop();

    // If `THS_WAIT` or `THS_WAITSUSPEND` on a semaphore, unlink from semaphore wait queue.
    a.bind(s26_check_wait);
    a.lw(reg::T2, reg::S1, TCB_WAIT_TYPE);
    a.addiu(reg::T3, reg::ZERO, WAIT_SEMA);
    a.bne(reg::T2, reg::T3, s26_reset);
    a.nop();
    a.lw(reg::A0, reg::S1, TCB_SEMA_ID);
    a.bltz(reg::A0, s26_reset);
    a.nop();
    a.mov(reg::A1, reg::S0);
    a.jal(sub_sema_wait_remove);
    a.nop();

    a.bind(s26_reset);
    a.addiu(reg::T0, reg::ZERO, THS_DORMANT as i16);
    a.sw(reg::T0, reg::S1, TCB_STATUS);
    a.lw(reg::T0, reg::S1, TCB_ENTRY_FUNC);
    a.sw(reg::T0, reg::S1, TCB_FUNC);
    a.lw(reg::T0, reg::S1, TCB_INIT_PRIO);
    a.sw(reg::T0, reg::S1, TCB_CUR_PRIO);
    a.sw(reg::ZERO, reg::S1, TCB_WAIT_TYPE);
    a.addiu(reg::T0, reg::ZERO, -1);
    a.sw(reg::T0, reg::S1, TCB_SEMA_ID);
    a.sw(reg::ZERO, reg::S1, TCB_WAKEUP_COUNT);

    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_IRQ_DEPTH);
    a.beq(reg::T1, reg::ZERO, s26_no_irq);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_IRQ_RESCHED);
    a.bind(s26_no_irq);

    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s26_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscall `29h` (`ChangeThreadPriority($a0 = tid, $a1 = prio) -> old_prio | -1`).
    a.bind(lbls.sys_29);
    let s29_done = a.new_label();
    let s29_not_self = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);
    a.mov(reg::S0, reg::A0);
    a.bne(reg::S0, reg::ZERO, s29_not_self);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::S0, reg::T0, DATA_CUR_TID);
    a.bind(s29_not_self);
    a.mov(reg::A0, reg::S0);
    a.jal(lbls.sys_2a);
    a.nop();
    a.bltz(reg::V0, s29_done);
    a.nop();
    a.mov(reg::S1, reg::V0); // save old_prio
    // If target is current running thread, move it to READY at tail of its new priority queue.
    let s29_mark_resched = a.new_label();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_CUR_TID);
    a.bne(reg::S0, reg::T1, s29_mark_resched);
    a.nop();
    a.sll(reg::T2, reg::S0, 7);
    a.li32(reg::T3, EE_TCB_TABLE_UC);
    a.addu(reg::T2, reg::T3, reg::T2);
    a.lw(reg::T4, reg::T2, TCB_STATUS);
    a.addiu(reg::T5, reg::ZERO, THS_RUN as i16);
    a.bne(reg::T4, reg::T5, s29_mark_resched);
    a.nop();
    a.addiu(reg::T5, reg::ZERO, THS_READY as i16);
    a.sw(reg::T5, reg::T2, TCB_STATUS);
    a.mov(reg::A0, reg::S0);
    a.jal(sub_ready_enq_tail);
    a.nop();
    a.bind(s29_mark_resched);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_NEED_RESCHED);
    a.mov(reg::V0, reg::S1);
    a.bind(s29_done);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscall `2Ah` (`iChangeThreadPriority($a0 = tid, $a1 = prio) -> old_prio | -1`).
    a.bind(lbls.sys_2a);
    let s2a_fail = a.new_label();
    let s2a_have_tid = a.new_label();
    let s2a_not_ready = a.new_label();
    let s2a_after_move = a.new_label();
    let s2a_no_irq = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);
    a.sw(reg::S2, reg::SP, 12);

    a.mov(reg::S0, reg::A0);
    a.bne(reg::S0, reg::ZERO, s2a_have_tid);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::S0, reg::T0, DATA_CUR_TID);
    a.bind(s2a_have_tid);

    a.blez(reg::S0, s2a_fail);
    a.nop();
    a.sltiu(reg::T0, reg::S0, EE_MAX_THREADS as i16);
    a.beq(reg::T0, reg::ZERO, s2a_fail);
    a.nop();
    a.sltiu(reg::T0, reg::A1, EE_PRIORITY_COUNT as i16);
    a.beq(reg::T0, reg::ZERO, s2a_fail);
    a.nop();

    a.sll(reg::S1, reg::S0, 7);
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.addu(reg::S1, reg::T0, reg::S1); // tcb
    a.lw(reg::T1, reg::S1, TCB_STATUS);
    a.beq(reg::T1, reg::ZERO, s2a_fail);
    a.nop();
    a.addiu(reg::T2, reg::ZERO, THS_DORMANT as i16);
    a.beq(reg::T1, reg::T2, s2a_fail);
    a.nop();

    a.lw(reg::S2, reg::S1, TCB_CUR_PRIO); // old_prio
    a.addiu(reg::T2, reg::ZERO, THS_READY as i16);
    a.bne(reg::T1, reg::T2, s2a_not_ready);
    a.nop();
    a.mov(reg::A0, reg::S0);
    a.jal(sub_ready_remove);
    a.nop();
    a.sw(reg::A1, reg::S1, TCB_CUR_PRIO);
    a.mov(reg::A0, reg::S0);
    a.jal(sub_ready_enq_tail);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s2a_after_move);
    a.nop();

    a.bind(s2a_not_ready);
    a.sw(reg::A1, reg::S1, TCB_CUR_PRIO);
    a.bind(s2a_after_move);

    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_IRQ_DEPTH);
    a.beq(reg::T1, reg::ZERO, s2a_no_irq);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_IRQ_RESCHED);
    a.bind(s2a_no_irq);

    a.mov(reg::V0, reg::S2);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.lw(reg::S2, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s2a_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.lw(reg::S2, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscall `2Bh` (`RotateThreadReadyQueue($a0 = prio) -> prio | -1`).
    a.bind(lbls.sys_2b);
    let s2b_fail = a.new_label();
    let s2b_other_prio = a.new_label();
    let s2b_done = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);

    a.sltiu(reg::T0, reg::A0, EE_PRIORITY_COUNT as i16);
    a.beq(reg::T0, reg::ZERO, s2b_fail);
    a.nop();
    a.mov(reg::S0, reg::A0); // prio

    // If `cur_tid` is `THS_RUN` at this priority, move `cur_tid` to tail of this queue.
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_CUR_TID);
    a.beq(reg::T1, reg::ZERO, s2b_other_prio);
    a.nop();
    a.sll(reg::T2, reg::T1, 7);
    a.li32(reg::T3, EE_TCB_TABLE_UC);
    a.addu(reg::T2, reg::T3, reg::T2);
    a.lw(reg::T4, reg::T2, TCB_STATUS);
    a.addiu(reg::T5, reg::ZERO, THS_RUN as i16);
    a.bne(reg::T4, reg::T5, s2b_other_prio);
    a.nop();
    a.lw(reg::T4, reg::T2, TCB_CUR_PRIO);
    a.bne(reg::T4, reg::S0, s2b_other_prio);
    a.nop();
    a.addiu(reg::T5, reg::ZERO, THS_READY as i16);
    a.sw(reg::T5, reg::T2, TCB_STATUS);
    a.mov(reg::A0, reg::T1);
    a.jal(sub_ready_enq_tail);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s2b_done);
    a.nop();

    a.bind(s2b_other_prio);
    a.mov(reg::A0, reg::S0);
    a.jal(lbls.sys_2c);
    a.nop();

    a.bind(s2b_done);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_NEED_RESCHED);
    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s2b_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscall `2Ch` (`_iRotateThreadReadyQueue($a0 = prio) -> prio | -1`).
    a.bind(lbls.sys_2c);
    let s2c_fail = a.new_label();
    let s2c_no_rot = a.new_label();
    let s2c_no_irq = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);

    a.sltiu(reg::T0, reg::A0, EE_PRIORITY_COUNT as i16);
    a.beq(reg::T0, reg::ZERO, s2c_fail);
    a.nop();
    a.mov(reg::S0, reg::A0); // prio

    a.sll(reg::T0, reg::S0, 3);
    a.li32(reg::T1, EE_READY_QUEUE_UC);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::S1, reg::T0, 0); // head
    a.lw(reg::T2, reg::T0, 4); // tail
    a.bltz(reg::S1, s2c_no_rot);
    a.nop();
    a.beq(reg::S1, reg::T2, s2c_no_rot);
    a.nop();
    a.mov(reg::A0, reg::S1);
    a.jal(sub_ready_remove);
    a.nop();
    a.mov(reg::A0, reg::S1);
    a.jal(sub_ready_enq_tail);
    a.nop();
    a.bind(s2c_no_rot);

    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_IRQ_DEPTH);
    a.beq(reg::T1, reg::ZERO, s2c_no_irq);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_IRQ_RESCHED);
    a.bind(s2c_no_irq);

    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s2c_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscall `2Dh` (`ReleaseWaitThread($a0 = tid)`): wraps `2Eh` and reschedules.
    a.bind(lbls.sys_2d);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.jal(lbls.sys_2e);
    a.nop();
    let s2d_done = a.new_label();
    a.bltz(reg::V0, s2d_done);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_NEED_RESCHED);
    a.bind(s2d_done);
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Syscall `2Eh` (`iReleaseWaitThread($a0 = tid)`).
    a.bind(lbls.sys_2e);
    let s2e_fail = a.new_label();
    let s2e_check_sema = a.new_label();
    let s2e_after_sema = a.new_label();
    let s2e_was_ws = a.new_label();
    let s2e_after_state = a.new_label();
    let s2e_no_irq = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);
    a.sw(reg::S2, reg::SP, 12);

    a.blez(reg::A0, s2e_fail);
    a.nop();
    a.sltiu(reg::T0, reg::A0, EE_MAX_THREADS as i16);
    a.beq(reg::T0, reg::ZERO, s2e_fail);
    a.nop();
    a.mov(reg::S0, reg::A0); // tid
    a.sll(reg::S1, reg::S0, 7);
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.addu(reg::S1, reg::T0, reg::S1); // tcb
    a.lw(reg::S2, reg::S1, TCB_STATUS); // old status
    a.addiu(reg::T0, reg::ZERO, THS_WAIT as i16);
    a.beq(reg::S2, reg::T0, s2e_check_sema);
    a.nop();
    a.addiu(reg::T0, reg::ZERO, THS_WAITSUSPEND as i16);
    a.bne(reg::S2, reg::T0, s2e_fail);
    a.nop();

    a.bind(s2e_check_sema);
    a.lw(reg::T0, reg::S1, TCB_WAIT_TYPE);
    a.addiu(reg::T1, reg::ZERO, WAIT_SEMA);
    a.bne(reg::T0, reg::T1, s2e_after_sema);
    a.nop();
    a.lw(reg::A0, reg::S1, TCB_SEMA_ID);
    a.bltz(reg::A0, s2e_after_sema);
    a.nop();
    a.mov(reg::A1, reg::S0);
    a.jal(sub_sema_wait_remove);
    a.nop();
    a.bind(s2e_after_sema);
    a.sw(reg::ZERO, reg::S1, TCB_WAIT_TYPE);
    a.addiu(reg::T0, reg::ZERO, -1);
    a.sw(reg::T0, reg::S1, TCB_SEMA_ID);

    a.addiu(reg::T0, reg::ZERO, THS_WAITSUSPEND as i16);
    a.beq(reg::S2, reg::T0, s2e_was_ws);
    a.nop();
    a.addiu(reg::T0, reg::ZERO, THS_READY as i16);
    a.sw(reg::T0, reg::S1, TCB_STATUS);
    a.mov(reg::A0, reg::S0);
    a.jal(sub_ready_enq_tail);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s2e_after_state);
    a.nop();
    a.bind(s2e_was_ws);
    a.addiu(reg::T0, reg::ZERO, THS_SUSPEND as i16);
    a.sw(reg::T0, reg::S1, TCB_STATUS);
    a.bind(s2e_after_state);

    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_IRQ_DEPTH);
    a.beq(reg::T1, reg::ZERO, s2e_no_irq);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_IRQ_RESCHED);
    a.bind(s2e_no_irq);

    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.lw(reg::S2, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s2e_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.lw(reg::S2, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscall `2Fh` (`GetThreadId() -> cur_tid`).
    a.bind(lbls.sys_2f);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::V0, reg::T0, DATA_CUR_TID);
    a.jr(reg::RA);
    a.nop();

    // Syscalls `30h` (`ReferThreadStatus`) / `31h` (`iReferThreadStatus`).
    // Resolves `tid == 0` to `cur_tid`, returns `-1` only for out-of-range
    // `tid`, returns `0` for valid deleted/free slots (`TCB_STATUS == 0`,
    // writing `status = 0` if `$a1 != NULL`), skips struct writes when
    // `$a1 == NULL` (still returning `tcb.status`), and writes the 9 `ps2tek`
    // `ThreadParam` words (`0x00..=0x20`) plus `wait_type` (`0x24`),
    // `sema_id` (`0x28`), and `wakeup_count` (`0x2C`) (`ps2autotests`
    // `stat.elf` and `wakeup.elf`).
    a.bind(lbls.sys_30);
    let s30_fail = a.new_label();
    let s30_have_tid = a.new_label();
    let s30_done = a.new_label();
    a.mov(reg::T0, reg::A0);
    a.bne(reg::T0, reg::ZERO, s30_have_tid);
    a.nop();
    a.li32(reg::T1, EE_KERNEL_DATA_UC);
    a.lw(reg::T0, reg::T1, DATA_CUR_TID);
    a.bind(s30_have_tid);
    a.sltiu(reg::T1, reg::T0, EE_MAX_THREADS as i16);
    a.beq(reg::T1, reg::ZERO, s30_fail);
    a.nop();
    a.sll(reg::T1, reg::T0, 7);
    a.li32(reg::T2, EE_TCB_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1);
    a.lw(reg::V0, reg::T1, TCB_STATUS);
    a.beq(reg::A1, reg::ZERO, s30_done);
    a.nop();
    a.sw(reg::V0, reg::A1, 0x00); // status (0 for deleted/free slots)
    a.beq(reg::V0, reg::ZERO, s30_done);
    a.nop();
    a.lw(reg::T3, reg::T1, TCB_ENTRY_FUNC);
    a.sw(reg::T3, reg::A1, 0x04); // func
    a.lw(reg::T3, reg::T1, TCB_INIT_STACK);
    a.sw(reg::T3, reg::A1, 0x08); // stack
    a.lw(reg::T3, reg::T1, TCB_STACK_SIZE);
    a.sw(reg::T3, reg::A1, 0x0C); // stack_size
    a.lw(reg::T3, reg::T1, TCB_GP);
    a.sw(reg::T3, reg::A1, 0x10); // gp_reg
    a.lw(reg::T3, reg::T1, TCB_INIT_PRIO);
    a.sw(reg::T3, reg::A1, 0x14); // initial_priority
    a.lw(reg::T3, reg::T1, TCB_CUR_PRIO);
    a.sw(reg::T3, reg::A1, 0x18); // current_priority
    a.lw(reg::T3, reg::T1, TCB_ATTR);
    a.sw(reg::T3, reg::A1, 0x1C); // attr
    a.lw(reg::T3, reg::T1, TCB_OPTION);
    a.sw(reg::T3, reg::A1, 0x20); // option
    a.lw(reg::T3, reg::T1, TCB_WAIT_TYPE);
    a.sw(reg::T3, reg::A1, 0x24); // wait_type
    a.lw(reg::T3, reg::T1, TCB_SEMA_ID);
    a.sw(reg::T3, reg::A1, 0x28); // wait_id (sema_id)
    a.lw(reg::T3, reg::T1, TCB_WAKEUP_COUNT);
    a.sw(reg::T3, reg::A1, 0x2C); // wakeup_count
    a.bind(s30_done);
    a.jr(reg::RA);
    a.nop();
    a.bind(s30_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscall `32h` (`SleepThread()`).
    a.bind(lbls.sys_32);
    let s32_block = a.new_label();
    let s32_do_sleep = a.new_label();
    let s32_done = a.new_label();
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::A0, reg::T0, DATA_CUR_TID);
    a.sll(reg::T1, reg::A0, 7);
    a.li32(reg::T2, EE_TCB_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1);
    a.lw(reg::T3, reg::T1, TCB_WAKEUP_COUNT);
    a.blez(reg::T3, s32_block);
    a.nop();
    a.addiu(reg::T3, reg::T3, -1);
    a.sw(reg::T3, reg::T1, TCB_WAKEUP_COUNT);
    a.beq(reg::ZERO, reg::ZERO, s32_done);
    a.nop();

    a.bind(s32_block);
    a.lw(reg::T3, reg::T1, TCB_STATUS);
    a.addiu(reg::T4, reg::ZERO, THS_RUN as i16);
    a.beq(reg::T3, reg::T4, s32_do_sleep);
    a.nop();
    a.addiu(reg::T4, reg::ZERO, THS_READY as i16);
    a.bne(reg::T3, reg::T4, s32_done);
    a.nop();
    a.bind(s32_do_sleep);
    a.jal(sub_ready_remove);
    a.nop();
    a.sll(reg::T1, reg::A0, 7);
    a.li32(reg::T2, EE_TCB_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1);
    a.addiu(reg::T3, reg::ZERO, THS_WAIT as i16);
    a.sw(reg::T3, reg::T1, TCB_STATUS);
    a.addiu(reg::T3, reg::ZERO, WAIT_SLEEP);
    a.sw(reg::T3, reg::T1, TCB_WAIT_TYPE);
    a.addiu(reg::T3, reg::ZERO, -1);
    a.sw(reg::T3, reg::T1, TCB_SEMA_ID);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T3, reg::ZERO, 1);
    a.sw(reg::T3, reg::T0, DATA_NEED_RESCHED);

    a.bind(s32_done);
    // Return calling thread ID on both wakeupCount > 0 and sleep paths
    // (`ps2autotests` `sleep.elf`).
    a.mov(reg::V0, reg::A0);
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Syscall `33h` (`WakeupThread($a0 = tid)`): wraps `34h` and reschedules.
    a.bind(lbls.sys_33);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.jal(lbls.sys_34);
    a.nop();
    let s33_done = a.new_label();
    a.bltz(reg::V0, s33_done);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_NEED_RESCHED);
    a.bind(s33_done);
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Syscall `34h` (`iWakeupThread($a0 = tid)`).
    a.bind(lbls.sys_34);
    let s34_fail = a.new_label();
    let s34_inc_wc = a.new_label();
    let s34_was_ws = a.new_label();
    let s34_ok = a.new_label();
    let s34_no_irq = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);

    a.blez(reg::A0, s34_fail);
    a.nop();
    a.sltiu(reg::T0, reg::A0, EE_MAX_THREADS as i16);
    a.beq(reg::T0, reg::ZERO, s34_fail);
    a.nop();
    a.mov(reg::S0, reg::A0); // tid
    a.sll(reg::S1, reg::S0, 7);
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.addu(reg::S1, reg::T0, reg::S1);
    a.lw(reg::T1, reg::S1, TCB_STATUS);
    a.beq(reg::T1, reg::ZERO, s34_fail);
    a.nop();
    a.addiu(reg::T2, reg::ZERO, THS_RUN as i16);
    a.beq(reg::T1, reg::T2, s34_fail);
    a.nop();
    a.addiu(reg::T2, reg::ZERO, THS_DORMANT as i16);
    a.beq(reg::T1, reg::T2, s34_fail);
    a.nop();

    // Check if sleeping (`wait_type == WAIT_SLEEP` and status `WAIT` or `WAITSUSPEND`).
    a.lw(reg::T2, reg::S1, TCB_WAIT_TYPE);
    a.addiu(reg::T3, reg::ZERO, WAIT_SLEEP);
    a.bne(reg::T2, reg::T3, s34_inc_wc);
    a.nop();
    a.addiu(reg::T3, reg::ZERO, THS_WAIT as i16);
    let s34_wake_wait = a.new_label();
    a.beq(reg::T1, reg::T3, s34_wake_wait);
    a.nop();
    a.addiu(reg::T3, reg::ZERO, THS_WAITSUSPEND as i16);
    a.beq(reg::T1, reg::T3, s34_was_ws);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s34_inc_wc);
    a.nop();

    a.bind(s34_wake_wait);
    a.sw(reg::ZERO, reg::S1, TCB_WAIT_TYPE);
    a.addiu(reg::T0, reg::ZERO, THS_READY as i16);
    a.sw(reg::T0, reg::S1, TCB_STATUS);
    a.mov(reg::A0, reg::S0);
    a.jal(sub_ready_enq_tail);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s34_ok);
    a.nop();

    a.bind(s34_was_ws);
    a.sw(reg::ZERO, reg::S1, TCB_WAIT_TYPE);
    a.addiu(reg::T0, reg::ZERO, THS_SUSPEND as i16);
    a.sw(reg::T0, reg::S1, TCB_STATUS);
    a.beq(reg::ZERO, reg::ZERO, s34_ok);
    a.nop();

    a.bind(s34_inc_wc);
    a.lw(reg::T0, reg::S1, TCB_WAKEUP_COUNT);
    a.addiu(reg::T0, reg::T0, 1);
    a.sw(reg::T0, reg::S1, TCB_WAKEUP_COUNT);

    a.bind(s34_ok);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_IRQ_DEPTH);
    a.beq(reg::T1, reg::ZERO, s34_no_irq);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_IRQ_RESCHED);
    a.bind(s34_no_irq);

    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s34_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscalls `35h` (`CancelWakeupThread`) / `36h` (`iCancelWakeupThread`).
    a.bind(lbls.sys_35);
    let s35_fail = a.new_label();
    let s35_have_tid = a.new_label();
    a.mov(reg::T0, reg::A0);
    a.bne(reg::T0, reg::ZERO, s35_have_tid);
    a.nop();
    a.li32(reg::T1, EE_KERNEL_DATA_UC);
    a.lw(reg::T0, reg::T1, DATA_CUR_TID);
    a.bind(s35_have_tid);
    a.blez(reg::T0, s35_fail);
    a.nop();
    a.sltiu(reg::T1, reg::T0, EE_MAX_THREADS as i16);
    a.beq(reg::T1, reg::ZERO, s35_fail);
    a.nop();
    a.sll(reg::T1, reg::T0, 7);
    a.li32(reg::T2, EE_TCB_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1);
    a.lw(reg::T3, reg::T1, TCB_STATUS);
    a.beq(reg::T3, reg::ZERO, s35_fail);
    a.nop();
    a.addiu(reg::T4, reg::ZERO, THS_DORMANT as i16);
    a.beq(reg::T3, reg::T4, s35_fail);
    a.nop();
    a.lw(reg::V0, reg::T1, TCB_WAKEUP_COUNT);
    a.sw(reg::ZERO, reg::T1, TCB_WAKEUP_COUNT);
    a.jr(reg::RA);
    a.nop();
    a.bind(s35_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscalls `37h` (`SuspendThread`) / `38h` (`iSuspendThread`).
    // Per `ps2tek` ("BIOS EE Syscalls" 37h/38h): does NOT force a reschedule.
    a.bind(lbls.sys_37);
    let s37_fail = a.new_label();
    let s37_is_run = a.new_label();
    let s37_is_wait = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);

    a.blez(reg::A0, s37_fail);
    a.nop();
    a.sltiu(reg::T0, reg::A0, EE_MAX_THREADS as i16);
    a.beq(reg::T0, reg::ZERO, s37_fail);
    a.nop();
    a.mov(reg::S0, reg::A0);
    a.sll(reg::S1, reg::S0, 7);
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.addu(reg::S1, reg::T0, reg::S1);
    a.lw(reg::T1, reg::S1, TCB_STATUS);

    a.addiu(reg::T2, reg::ZERO, THS_READY as i16);
    let s37_ready = a.new_label();
    a.beq(reg::T1, reg::T2, s37_ready);
    a.nop();
    a.addiu(reg::T2, reg::ZERO, THS_RUN as i16);
    a.beq(reg::T1, reg::T2, s37_is_run);
    a.nop();
    a.addiu(reg::T2, reg::ZERO, THS_WAIT as i16);
    a.beq(reg::T1, reg::T2, s37_is_wait);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s37_fail);
    a.nop();

    a.bind(s37_ready);
    a.mov(reg::A0, reg::S0);
    a.jal(sub_ready_remove);
    a.nop();
    a.bind(s37_is_run);
    a.addiu(reg::T0, reg::ZERO, THS_SUSPEND as i16);
    a.sw(reg::T0, reg::S1, TCB_STATUS);
    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s37_is_wait);
    a.addiu(reg::T0, reg::ZERO, THS_WAITSUSPEND as i16);
    a.sw(reg::T0, reg::S1, TCB_STATUS);
    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s37_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscall `39h` (`ResumeThread($a0 = tid)`): wraps `3Ah` and reschedules.
    a.bind(lbls.sys_39);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.jal(lbls.sys_3a);
    a.nop();
    let s39_done = a.new_label();
    a.bltz(reg::V0, s39_done);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_NEED_RESCHED);
    a.bind(s39_done);
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Syscall `3Ah` (`iResumeThread($a0 = tid)`).
    a.bind(lbls.sys_3a);
    let s3a_fail = a.new_label();
    let s3a_susp = a.new_label();
    let s3a_susp_self = a.new_label();
    let s3a_ws = a.new_label();
    let s3a_ok = a.new_label();
    let s3a_no_irq = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);

    a.blez(reg::A0, s3a_fail);
    a.nop();
    a.sltiu(reg::T0, reg::A0, EE_MAX_THREADS as i16);
    a.beq(reg::T0, reg::ZERO, s3a_fail);
    a.nop();
    a.mov(reg::S0, reg::A0);
    a.sll(reg::S1, reg::S0, 7);
    a.li32(reg::T0, EE_TCB_TABLE_UC);
    a.addu(reg::S1, reg::T0, reg::S1);
    a.lw(reg::T1, reg::S1, TCB_STATUS);

    a.addiu(reg::T2, reg::ZERO, THS_SUSPEND as i16);
    a.beq(reg::T1, reg::T2, s3a_susp);
    a.nop();
    a.addiu(reg::T2, reg::ZERO, THS_WAITSUSPEND as i16);
    a.beq(reg::T1, reg::T2, s3a_ws);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s3a_fail);
    a.nop();

    a.bind(s3a_susp);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_CUR_TID);
    a.beq(reg::S0, reg::T1, s3a_susp_self);
    a.nop();
    a.addiu(reg::T0, reg::ZERO, THS_READY as i16);
    a.sw(reg::T0, reg::S1, TCB_STATUS);
    a.mov(reg::A0, reg::S0);
    a.jal(sub_ready_enq_tail);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s3a_ok);
    a.nop();
    a.bind(s3a_susp_self);
    a.addiu(reg::T0, reg::ZERO, THS_RUN as i16);
    a.sw(reg::T0, reg::S1, TCB_STATUS);
    a.beq(reg::ZERO, reg::ZERO, s3a_ok);
    a.nop();

    a.bind(s3a_ws);
    a.addiu(reg::T0, reg::ZERO, THS_WAIT as i16);
    a.sw(reg::T0, reg::S1, TCB_STATUS);

    a.bind(s3a_ok);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_IRQ_DEPTH);
    a.beq(reg::T1, reg::ZERO, s3a_no_irq);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_IRQ_RESCHED);
    a.bind(s3a_no_irq);

    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s3a_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscall `3Ch` (`SetupThread($a0=gp, $a1=stack, $a2=stack_size, $a3=args, $t0=root)`).
    // Observed at the boundary across 66 retail titles: when `stack == -1`,
    // reserves the top 4 KB of 32 MB RAM (`stack_top = RDRAM_END - 0x1000`,
    // `stack_base = stack_top - stack_size`); otherwise `stack_base = stack`,
    // `stack_top = stack + stack_size`. Always returns `stack_top - 0x2A0`
    // (reserving the 672-byte initial stack/arg frame). When `args` (`$a3`) is
    // non-NULL and `ExecPS2` (`07h`) recorded `(argc, argv)` in the current
    // TCB, copies `{ argc: u32, argv: [u32; 16], payload: ... }` into `*args`
    // (`+0x00`, `+0x04..+0x43`, `+0x44..`; confirmed byte-for-byte at the
    // boundary on Twisted Metal: Black).
    a.bind(lbls.sys_3c);
    let stack_explicit = a.new_label();
    let stack_store = a.new_label();
    a.addiu(reg::T1, reg::ZERO, -1);
    a.bne(reg::A1, reg::T1, stack_explicit);
    a.nop();
    a.li32(reg::V0, EE_MAIN_RAM_SIZE - 0x1000);
    a.subu(reg::T2, reg::V0, reg::A2); // stack_base = (RDRAM_END - 0x1000) - stack_size
    a.beq(reg::ZERO, reg::ZERO, stack_store);
    a.nop();
    a.bind(stack_explicit);
    a.mov(reg::T2, reg::A1);
    a.addu(reg::V0, reg::A1, reg::A2);
    a.bind(stack_store);
    a.addiu(reg::V0, reg::V0, -0x02A0); // reserve 0x2A0-byte initial frame
    a.li32(reg::T1, EE_KERNEL_DATA_UC);
    a.sw(reg::T2, reg::T1, DATA_MAIN_STACK_BASE);
    a.lw(reg::T3, reg::T1, DATA_CUR_TID);
    let s3c_done = a.new_label();
    a.beq(reg::T3, reg::ZERO, s3c_done);
    a.nop();
    a.sll(reg::T3, reg::T3, 7);
    a.li32(reg::T4, EE_TCB_TABLE_UC);
    a.addu(reg::T3, reg::T4, reg::T3);
    a.sw(reg::A0, reg::T3, TCB_GP);
    a.sw(reg::T2, reg::T3, TCB_INIT_STACK);
    a.sw(reg::A2, reg::T3, TCB_STACK_SIZE);
    a.sw(reg::T0, reg::T3, TCB_ROOT);

    // Populate caller's `args` buffer (`$a3`) when non-NULL without touching `$v0`.
    // When sideloaded via `load_elf_with_bios` (`TCB_ARGC == 0`, full BIOS boot
    // completed with `DATA_BOOT_DONE == 1`, and IOP booted with `SMFLG & 0x40000`),
    // lazily stage `BOOT2` from `\SYSTEM.CNF;1` once so titles whose `crt0`
    // builds IRX paths from `argv[0]` (God of War I/II, Silent Hill 3) receive
    // the disc boot path just as after `rom0:OSDSYS` -> `LoadExecPS2`.
    a.beq(reg::A3, reg::ZERO, s3c_done);
    a.nop();
    a.lw(reg::T4, reg::T3, TCB_ARGC);
    a.lw(reg::T5, reg::T3, TCB_ARGV);
    let s3c_args_empty = a.new_label();
    let s3c_have_args = a.new_label();
    let s3c_skip_lazy = a.new_label();
    a.blez(reg::T4, s3c_skip_lazy);
    a.nop();
    a.bne(reg::T5, reg::ZERO, s3c_have_args);
    a.nop();
    a.bind(s3c_skip_lazy);
    a.li32(reg::T1, EE_KERNEL_DATA_UC);
    a.lw(reg::T0, reg::T1, DATA_BOOT_DONE);
    a.addiu(reg::T2, reg::ZERO, 1);
    a.bne(reg::T0, reg::T2, s3c_args_empty);
    a.nop();
    a.li32(reg::T2, EE_SIF_SMFLG);
    a.lw(reg::T2, reg::T2, 0);
    a.lui(reg::T6, 0x0004);
    a.and(reg::T2, reg::T2, reg::T6);
    a.beq(reg::T2, reg::ZERO, s3c_args_empty);
    a.nop();
    a.addiu(reg::T0, reg::ZERO, 3);
    a.sw(reg::T0, reg::T1, DATA_BOOT_DONE);
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::V0, reg::SP, 4);
    a.sw(reg::A3, reg::SP, 8);
    a.sw(reg::T3, reg::SP, 12);
    a.jal(lbl_stage_boot_argv);
    a.nop();
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::V0, reg::SP, 4);
    a.lw(reg::A3, reg::SP, 8);
    a.lw(reg::T3, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.lw(reg::T4, reg::T3, TCB_ARGC);
    a.lw(reg::T5, reg::T3, TCB_ARGV);
    a.blez(reg::T4, s3c_args_empty);
    a.nop();
    a.beq(reg::T5, reg::ZERO, s3c_args_empty);
    a.nop();
    a.bind(s3c_have_args);

    // Clamp `argc` to 16 entries (matching the 16-slot `argv[16]` table at `+0x04..+0x43`).
    a.sltiu(reg::T0, reg::T4, 17);
    let s3c_argc_ok = a.new_label();
    a.bne(reg::T0, reg::ZERO, s3c_argc_ok);
    a.nop();
    a.addiu(reg::T4, reg::ZERO, 16);
    a.bind(s3c_argc_ok);
    a.sw(reg::T4, reg::A3, 0); // args->argc

    // Zero all 16 `argv` slots (`args + 0x04..0x44`).
    a.addiu(reg::T0, reg::A3, 4);
    a.addiu(reg::T1, reg::A3, 0x44);
    let s3c_zero_argv = a.here();
    a.sw(reg::ZERO, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, s3c_zero_argv);
    a.nop();

    // Copy each `argv[i]` string into `args + 0x44..` (clamped to 255 payload bytes + NUL).
    a.mov(reg::T0, reg::ZERO); // i = 0
    a.addiu(reg::T6, reg::A3, 0x44); // dst_str cursor
    a.addiu(reg::T7, reg::T6, 255); // last byte reserved for NUL
    let s3c_arg_loop = a.here();
    let s3c_arg_next = a.new_label();
    a.sll(reg::T1, reg::T0, 2);
    a.addu(reg::T2, reg::T5, reg::T1);
    a.lw(reg::T8, reg::T2, 0); // src_str = argv[i]
    a.beq(reg::T8, reg::ZERO, s3c_arg_next);
    a.nop();
    a.addiu(reg::T2, reg::A3, 4);
    a.addu(reg::T2, reg::T2, reg::T1);
    a.sw(reg::T6, reg::T2, 0); // args->argv[i] = dst_str
    let s3c_str_end = a.new_label();
    let s3c_str_loop = a.here();
    a.sltu(reg::T9, reg::T6, reg::T7);
    a.beq(reg::T9, reg::ZERO, s3c_str_end);
    a.nop();
    a.lbu(reg::T9, reg::T8, 0);
    a.beq(reg::T9, reg::ZERO, s3c_str_end);
    a.nop();
    a.sb(reg::T9, reg::T6, 0);
    a.addiu(reg::T8, reg::T8, 1);
    a.addiu(reg::T6, reg::T6, 1);
    a.beq(reg::ZERO, reg::ZERO, s3c_str_loop);
    a.nop();
    a.bind(s3c_str_end);
    a.sb(reg::ZERO, reg::T6, 0);
    a.sltu(reg::T9, reg::T6, reg::T7);
    a.beq(reg::T9, reg::ZERO, s3c_arg_next);
    a.nop();
    a.addiu(reg::T6, reg::T6, 1);
    a.bind(s3c_arg_next);
    a.addiu(reg::T0, reg::T0, 1);
    a.bne(reg::T0, reg::T4, s3c_arg_loop);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s3c_done);
    a.nop();

    a.bind(s3c_args_empty);
    a.sw(reg::ZERO, reg::A3, 0);
    a.bind(s3c_done);
    a.jr(reg::RA);
    a.nop();

    // Syscall `3Dh` (`SetupHeap($a0 = heap_start, $a1 = heap_size)`).
    // Updates both `DATA_HEAP_END` and `cur_tcb.heap_base`.
    a.bind(lbls.sys_3d);
    let heap_use_stack = a.new_label();
    let heap_store = a.new_label();
    a.addiu(reg::T1, reg::ZERO, -1);
    a.beq(reg::A0, reg::T1, heap_use_stack);
    a.nop();
    a.beq(reg::A1, reg::T1, heap_use_stack);
    a.nop();
    a.addu(reg::V0, reg::A0, reg::A1);
    a.beq(reg::ZERO, reg::ZERO, heap_store);
    a.nop();
    a.bind(heap_use_stack);
    a.li32(reg::T1, EE_KERNEL_DATA_UC);
    a.lw(reg::V0, reg::T1, DATA_MAIN_STACK_BASE);
    a.bind(heap_store);
    a.li32(reg::T1, EE_KERNEL_DATA_UC);
    a.sw(reg::V0, reg::T1, DATA_HEAP_END);
    a.lw(reg::T2, reg::T1, DATA_CUR_TID);
    let s3d_no_tcb = a.new_label();
    a.beq(reg::T2, reg::ZERO, s3d_no_tcb);
    a.nop();
    a.sll(reg::T2, reg::T2, 7);
    a.li32(reg::T3, EE_TCB_TABLE_UC);
    a.addu(reg::T2, reg::T3, reg::T2);
    a.sw(reg::V0, reg::T2, TCB_HEAP_BASE);
    a.bind(s3d_no_tcb);
    a.jr(reg::RA);
    a.nop();

    // Syscall `3Eh` (`EndOfHeap()`): returns current thread's `heap_base`.
    a.bind(lbls.sys_3e);
    let s3e_fallback = a.new_label();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_CUR_TID);
    a.beq(reg::T1, reg::ZERO, s3e_fallback);
    a.nop();
    a.sll(reg::T1, reg::T1, 7);
    a.li32(reg::T2, EE_TCB_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1);
    a.lw(reg::V0, reg::T1, TCB_HEAP_BASE);
    a.jr(reg::RA);
    a.nop();
    a.bind(s3e_fallback);
    a.lw(reg::V0, reg::T0, DATA_HEAP_END);
    a.jr(reg::RA);
    a.nop();

    // ------------------------------------------------------------------------
    // EE Semaphore Syscalls (`40h..46h`; `ps2tek`, "BIOS EE Syscalls").
    // ------------------------------------------------------------------------

    // Syscall `40h` (`CreateSema(SemaParam* $a0) -> sid | -1`).
    a.bind(lbls.sys_40);
    let s40_fail = a.new_label();
    let s40_found = a.new_label();
    a.beq(reg::A0, reg::ZERO, s40_fail);
    a.nop();
    a.lw(reg::T0, reg::A0, 0x04); // max_count
    a.lw(reg::T1, reg::A0, 0x08); // init_count
    // Allow `max_count == 0` (with `init_count == 0`); observed in `SLUS_212.62`.
    a.bltz(reg::T0, s40_fail);
    a.nop();
    a.bltz(reg::T1, s40_fail);
    a.nop();
    a.slt(reg::T2, reg::T0, reg::T1); // max_count < init_count?
    a.bne(reg::T2, reg::ZERO, s40_fail);
    a.nop();

    // Scan `0..=255` from lowest free slot (`sid = 0` first; confirmed at the
    // boundary across Twisted Metal: Black, Jak II, Shadow of the Colossus,
    // and Final Fantasy X).
    a.mov(reg::T3, reg::ZERO); // sid = 0
    a.li32(reg::T4, EE_SEMA_TABLE_UC);
    a.addiu(reg::T5, reg::ZERO, EE_MAX_SEMAS as i16);
    let s40_scan = a.here();
    a.lw(reg::T6, reg::T4, SEMA_IN_USE);
    a.beq(reg::T6, reg::ZERO, s40_found);
    a.nop();
    a.addiu(reg::T3, reg::T3, 1);
    a.addiu(reg::T4, reg::T4, EE_SEMA_SIZE as i16);
    a.bne(reg::T3, reg::T5, s40_scan);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s40_fail);
    a.nop();

    a.bind(s40_found);
    a.addiu(reg::T5, reg::ZERO, 1);
    a.sw(reg::T5, reg::T4, SEMA_IN_USE);
    a.sw(reg::T1, reg::T4, SEMA_COUNT);
    a.sw(reg::T0, reg::T4, SEMA_MAX_COUNT);
    a.sw(reg::T1, reg::T4, SEMA_INIT_COUNT);
    a.lw(reg::T5, reg::A0, 0x10); // attr
    a.sw(reg::T5, reg::T4, SEMA_ATTR);
    a.lw(reg::T5, reg::A0, 0x14); // option
    a.sw(reg::T5, reg::T4, SEMA_OPTION);
    a.sw(reg::ZERO, reg::T4, SEMA_WAIT_THREADS);
    a.addiu(reg::T5, reg::ZERO, -1);
    a.sw(reg::T5, reg::T4, SEMA_WAIT_HEAD);
    a.sw(reg::T5, reg::T4, SEMA_WAIT_TAIL);
    a.mov(reg::V0, reg::T3);
    a.jr(reg::RA);
    a.nop();

    a.bind(s40_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscall `41h` (`DeleteSema($a0 = sid) -> sid | -1`).
    a.bind(lbls.sys_41);
    let s41_fail = a.new_label();
    let s41_empty = a.new_label();
    let s41_was_ws = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);
    a.sw(reg::S2, reg::SP, 12);

    a.sltiu(reg::T0, reg::A0, EE_MAX_SEMAS as i16);
    a.beq(reg::T0, reg::ZERO, s41_fail);
    a.nop();
    a.mov(reg::S0, reg::A0); // sid
    a.sll(reg::S1, reg::S0, 6);
    a.li32(reg::T0, EE_SEMA_TABLE_UC);
    a.addu(reg::S1, reg::T0, reg::S1); // sema
    a.lw(reg::T1, reg::S1, SEMA_IN_USE);
    a.beq(reg::T1, reg::ZERO, s41_fail);
    a.nop();

    // Release all waiting threads (`THS_WAIT` -> `THS_READY`, `THS_WAITSUSPEND` -> `THS_SUSPEND`).
    let s41_loop = a.here();
    a.lw(reg::S2, reg::S1, SEMA_WAIT_HEAD); // tid
    a.bltz(reg::S2, s41_empty);
    a.nop();
    a.mov(reg::A0, reg::S0);
    a.mov(reg::A1, reg::S2);
    a.jal(sub_sema_wait_remove);
    a.nop();
    a.sll(reg::T0, reg::S2, 7);
    a.li32(reg::T1, EE_TCB_TABLE_UC);
    a.addu(reg::T0, reg::T1, reg::T0); // tcb
    a.sw(reg::ZERO, reg::T0, TCB_WAIT_TYPE);
    a.addiu(reg::T2, reg::ZERO, -1);
    a.sw(reg::T2, reg::T0, TCB_SEMA_ID);
    a.lw(reg::T3, reg::T0, TCB_STATUS);
    a.addiu(reg::T4, reg::ZERO, THS_WAITSUSPEND as i16);
    a.beq(reg::T3, reg::T4, s41_was_ws);
    a.nop();
    a.addiu(reg::T4, reg::ZERO, THS_READY as i16);
    a.sw(reg::T4, reg::T0, TCB_STATUS);
    a.mov(reg::A0, reg::S2);
    a.jal(sub_ready_enq_tail);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s41_loop);
    a.nop();
    a.bind(s41_was_ws);
    a.addiu(reg::T4, reg::ZERO, THS_SUSPEND as i16);
    a.sw(reg::T4, reg::T0, TCB_STATUS);
    a.beq(reg::ZERO, reg::ZERO, s41_loop);
    a.nop();

    a.bind(s41_empty);
    a.sw(reg::ZERO, reg::S1, SEMA_IN_USE);
    a.sw(reg::ZERO, reg::S1, SEMA_WAIT_THREADS);
    a.addiu(reg::T0, reg::ZERO, -1);
    a.sw(reg::T0, reg::S1, SEMA_WAIT_HEAD);
    a.sw(reg::T0, reg::S1, SEMA_WAIT_TAIL);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_NEED_RESCHED);
    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.lw(reg::S2, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s41_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.lw(reg::S2, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscall `42h` (`SignalSema($a0 = sid) -> sid | -1`):
    // Calls `iSignalSema` (`43h`); when `43h` returns `-2` (released a waiter),
    // triggers a reschedule and returns `sid` (`>= 0`).
    a.bind(lbls.sys_42);
    let s42_done = a.new_label();
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.mov(reg::S0, reg::A0);
    a.jal(lbls.sys_43);
    a.nop();
    a.addiu(reg::T0, reg::ZERO, -2);
    a.bne(reg::V0, reg::T0, s42_done);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_NEED_RESCHED);
    a.mov(reg::V0, reg::S0);
    a.bind(s42_done);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Syscall `43h` (`iSignalSema($a0 = sid) -> sid | -2 (released) | -1 (err)`).
    a.bind(lbls.sys_43);
    let s43_fail = a.new_label();
    let s43_no_waiter = a.new_label();
    let s43_was_ws = a.new_label();
    let s43_after_rel = a.new_label();
    let s43_no_irq = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);
    a.sw(reg::S2, reg::SP, 12);

    a.sltiu(reg::T0, reg::A0, EE_MAX_SEMAS as i16);
    a.beq(reg::T0, reg::ZERO, s43_fail);
    a.nop();
    a.mov(reg::S0, reg::A0); // sid
    a.sll(reg::S1, reg::S0, 6);
    a.li32(reg::T0, EE_SEMA_TABLE_UC);
    a.addu(reg::S1, reg::T0, reg::S1); // sema
    a.lw(reg::T1, reg::S1, SEMA_IN_USE);
    a.beq(reg::T1, reg::ZERO, s43_fail);
    a.nop();

    a.lw(reg::S2, reg::S1, SEMA_WAIT_HEAD);
    a.bltz(reg::S2, s43_no_waiter);
    a.nop();

    // Release head waiting thread from semaphore FIFO wait queue.
    a.mov(reg::A0, reg::S0);
    a.mov(reg::A1, reg::S2);
    a.jal(sub_sema_wait_remove);
    a.nop();
    a.sll(reg::T0, reg::S2, 7);
    a.li32(reg::T1, EE_TCB_TABLE_UC);
    a.addu(reg::T0, reg::T1, reg::T0); // tcb
    a.sw(reg::ZERO, reg::T0, TCB_WAIT_TYPE);
    a.addiu(reg::T2, reg::ZERO, -1);
    a.sw(reg::T2, reg::T0, TCB_SEMA_ID);
    a.lw(reg::T3, reg::T0, TCB_STATUS);
    a.addiu(reg::T4, reg::ZERO, THS_WAITSUSPEND as i16);
    a.beq(reg::T3, reg::T4, s43_was_ws);
    a.nop();
    a.addiu(reg::T4, reg::ZERO, THS_READY as i16);
    a.sw(reg::T4, reg::T0, TCB_STATUS);
    a.mov(reg::A0, reg::S2);
    a.jal(sub_ready_enq_tail);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, s43_after_rel);
    a.nop();
    a.bind(s43_was_ws);
    a.addiu(reg::T4, reg::ZERO, THS_SUSPEND as i16);
    a.sw(reg::T4, reg::T0, TCB_STATUS);

    a.bind(s43_after_rel);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_IRQ_DEPTH);
    a.beq(reg::T1, reg::ZERO, s43_no_irq);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_IRQ_RESCHED);
    a.bind(s43_no_irq);

    a.addiu(reg::V0, reg::ZERO, -2); // `ps2tek`: -2 when releasing a waiting thread
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.lw(reg::S2, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // No waiters: increment count if `< max_count`.
    a.bind(s43_no_waiter);
    a.lw(reg::T0, reg::S1, SEMA_COUNT);
    a.lw(reg::T1, reg::S1, SEMA_MAX_COUNT);
    a.slt(reg::T2, reg::T0, reg::T1);
    a.beq(reg::T2, reg::ZERO, s43_fail);
    a.nop();
    a.addiu(reg::T0, reg::T0, 1);
    a.sw(reg::T0, reg::S1, SEMA_COUNT);
    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.lw(reg::S2, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s43_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.lw(reg::S2, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscall `44h` (`WaitSema($a0 = sid) -> sid | -1`).
    a.bind(lbls.sys_44);
    let s44_fail = a.new_label();
    let s44_block = a.new_label();
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);

    a.sltiu(reg::T0, reg::A0, EE_MAX_SEMAS as i16);
    a.beq(reg::T0, reg::ZERO, s44_fail);
    a.nop();
    a.mov(reg::S0, reg::A0); // sid
    a.sll(reg::T1, reg::S0, 6);
    a.li32(reg::T2, EE_SEMA_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1); // sema
    a.lw(reg::T3, reg::T1, SEMA_IN_USE);
    a.beq(reg::T3, reg::ZERO, s44_fail);
    a.nop();

    a.lw(reg::T3, reg::T1, SEMA_COUNT);
    a.blez(reg::T3, s44_block);
    a.nop();
    a.addiu(reg::T3, reg::T3, -1);
    a.sw(reg::T3, reg::T1, SEMA_COUNT);
    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // `count == 0`: put current thread into `THS_WAIT` on `sid` and reschedule.
    a.bind(s44_block);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::S1, reg::T0, DATA_CUR_TID); // cur_tid
    a.mov(reg::A0, reg::S1);
    a.jal(sub_ready_remove);
    a.nop();
    a.sll(reg::T0, reg::S1, 7);
    a.li32(reg::T1, EE_TCB_TABLE_UC);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.addiu(reg::T2, reg::ZERO, THS_WAIT as i16);
    a.sw(reg::T2, reg::T0, TCB_STATUS);
    a.addiu(reg::T2, reg::ZERO, WAIT_SEMA);
    a.sw(reg::T2, reg::T0, TCB_WAIT_TYPE);
    a.sw(reg::S0, reg::T0, TCB_SEMA_ID);
    a.mov(reg::A0, reg::S0);
    a.mov(reg::A1, reg::S1);
    a.jal(sub_sema_wait_enq);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_NEED_RESCHED);
    a.mov(reg::V0, reg::S0);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    a.bind(s44_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // Syscalls `45h` (`PollSema`) / `46h` (`iPollSema`).
    a.bind(lbls.sys_45);
    let s45_fail = a.new_label();
    a.sltiu(reg::T0, reg::A0, EE_MAX_SEMAS as i16);
    a.beq(reg::T0, reg::ZERO, s45_fail);
    a.nop();
    a.sll(reg::T1, reg::A0, 6);
    a.li32(reg::T2, EE_SEMA_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1);
    a.lw(reg::T3, reg::T1, SEMA_IN_USE);
    a.beq(reg::T3, reg::ZERO, s45_fail);
    a.nop();
    a.lw(reg::T3, reg::T1, SEMA_COUNT);
    a.blez(reg::T3, s45_fail);
    a.nop();
    a.addiu(reg::T3, reg::T3, -1);
    a.sw(reg::T3, reg::T1, SEMA_COUNT);
    a.mov(reg::V0, reg::A0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s45_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscalls `47h` (`ReferSemaStatus`) / `48h` (`iReferSemaStatus`):
    // `($a0 = sid, $a1 = SemaParam*) -> sid | -1`.
    a.bind(lbls.sys_47);
    let s47_fail = a.new_label();
    let s47_ret = a.new_label();
    a.sltiu(reg::T0, reg::A0, EE_MAX_SEMAS as i16);
    a.beq(reg::T0, reg::ZERO, s47_fail);
    a.nop();
    a.sll(reg::T1, reg::A0, 6);
    a.li32(reg::T2, EE_SEMA_TABLE_UC);
    a.addu(reg::T1, reg::T2, reg::T1);
    a.lw(reg::T3, reg::T1, SEMA_IN_USE);
    a.beq(reg::T3, reg::ZERO, s47_fail);
    a.nop();
    a.beq(reg::A1, reg::ZERO, s47_ret);
    a.nop();
    a.lw(reg::T3, reg::T1, SEMA_COUNT);
    a.sw(reg::T3, reg::A1, 0x00);
    a.lw(reg::T3, reg::T1, SEMA_MAX_COUNT);
    a.sw(reg::T3, reg::A1, 0x04);
    a.lw(reg::T3, reg::T1, SEMA_INIT_COUNT);
    a.sw(reg::T3, reg::A1, 0x08);
    a.lw(reg::T3, reg::T1, SEMA_WAIT_THREADS);
    a.sw(reg::T3, reg::A1, 0x0C);
    a.lw(reg::T3, reg::T1, SEMA_ATTR);
    a.sw(reg::T3, reg::A1, 0x10);
    a.lw(reg::T3, reg::T1, SEMA_OPTION);
    a.sw(reg::T3, reg::A1, 0x14);
    a.bind(s47_ret);
    a.mov(reg::V0, reg::A0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s47_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build, overlay_ee_kernel};

    struct EeSemaVm {
        ram: Vec<u8>,
        syscalls: [u32; crate::ee_kernel::EE_SYSCALL_TABLE_LEN],
    }

    impl EeSemaVm {
        fn new() -> Self {
            let bios = build();
            let mut ram = vec![0u8; 0x0010_0000];
            overlay_ee_kernel(&mut ram, &bios, &[]);
            Self { ram, syscalls: bios.ee_kernel.syscall_table }
        }

        fn rd32(&self, addr: u32) -> u32 {
            let off = (addr & 0x1FFF_FFFF) as usize;
            u32::from_le_bytes(self.ram[off..off + 4].try_into().expect("aligned rd32"))
        }

        fn wr32(&mut self, addr: u32, val: u32) {
            let off = (addr & 0x1FFF_FFFF) as usize;
            self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }

        /// Executes one assembled EE kernel syscall handler directly from
        /// `EE_KERNEL_BASE` until it returns to `SENTINEL_RA`.
        fn call_syscall(&mut self, num: usize, a0: u32) -> i32 {
            self.call_syscall2(num, a0, 0)
        }

        fn call_syscall2(&mut self, num: usize, a0: u32, a1: u32) -> i32 {
            const SENTINEL_RA: u32 = 0x800F_FFFC;
            let mut regs = [0u32; 32];
            regs[reg::A0 as usize] = a0;
            regs[reg::A1 as usize] = a1;
            regs[reg::SP as usize] = 0x8009_0000;
            regs[reg::RA as usize] = SENTINEL_RA;

            let mut pc = self.syscalls[num];
            let mut next_pc = pc.wrapping_add(4);
            for _ in 0..4096 {
                if pc == SENTINEL_RA {
                    return regs[reg::V0 as usize] as i32;
                }
                let insn = self.rd32(pc);
                let op = insn >> 26;
                let rs = ((insn >> 21) & 0x1F) as usize;
                let rt = ((insn >> 16) & 0x1F) as usize;
                let rd = ((insn >> 11) & 0x1F) as usize;
                let shamt = (insn >> 6) & 0x1F;
                let funct = insn & 0x3F;
                let imm = insn & 0xFFFF;
                let simm = (imm as i16) as i32 as u32;
                let cur_next = next_pc;
                let mut branch_target = cur_next.wrapping_add(4);

                match op {
                    0x00 => match funct {
                        0x00 => regs[rd] = regs[rt].wrapping_shl(shamt), // SLL / NOP
                        0x08 => branch_target = regs[rs],                // JR
                        0x21 => regs[rd] = regs[rs].wrapping_add(regs[rt]), // ADDU
                        0x24 => regs[rd] = regs[rs] & regs[rt],          // AND
                        0x25 => regs[rd] = regs[rs] | regs[rt],          // OR / MOV
                        0x2A => regs[rd] = u32::from((regs[rs] as i32) < (regs[rt] as i32)), // SLT
                        0x2B => regs[rd] = u32::from(regs[rs] < regs[rt]), // SLTU
                        other => panic!("unexpected SPECIAL funct 0x{other:02X} at 0x{pc:08X}"),
                    },
                    0x01 if rt == 0x00 => {
                        // BLTZ
                        if (regs[rs] as i32) < 0 {
                            branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                        }
                    }
                    0x03 => {
                        // JAL
                        regs[reg::RA as usize] = cur_next.wrapping_add(4);
                        branch_target = (cur_next & 0xF000_0000) | ((insn & 0x03FF_FFFF) << 2);
                    }
                    0x04 => {
                        // BEQ
                        if regs[rs] == regs[rt] {
                            branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                        }
                    }
                    0x05 => {
                        // BNE
                        if regs[rs] != regs[rt] {
                            branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                        }
                    }
                    0x06 => {
                        // BLEZ
                        if (regs[rs] as i32) <= 0 {
                            branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                        }
                    }
                    0x09 => regs[rt] = regs[rs].wrapping_add(simm), // ADDIU
                    0x0B => regs[rt] = u32::from(regs[rs] < simm),  // SLTIU
                    0x0D => regs[rt] = regs[rs] | imm,              // ORI
                    0x0F => regs[rt] = imm << 16,                   // LUI
                    0x23 => regs[rt] = self.rd32(regs[rs].wrapping_add(simm)), // LW
                    0x2B => self.wr32(regs[rs].wrapping_add(simm), regs[rt]), // SW
                    0x3F => {
                        // SD (stores 32-bit value sign-extended to 64 bits)
                        let addr = regs[rs].wrapping_add(simm);
                        let val = regs[rt];
                        let hi = if (val as i32) < 0 { 0xFFFF_FFFF } else { 0 };
                        self.wr32(addr, val);
                        self.wr32(addr.wrapping_add(4), hi);
                    }
                    other => panic!("unexpected opcode 0x{other:02X} at 0x{pc:08X}"),
                }
                regs[0] = 0;
                pc = cur_next;
                next_pc = branch_target;
            }
            panic!("syscall 0x{num:02X} exceeded step budget at 0x{pc:08X}");
        }

        fn write_sema_param(&mut self, addr: u32, max_count: i32, init_count: i32) {
            self.wr32(addr, 0);
            self.wr32(addr + 0x04, max_count as u32);
            self.wr32(addr + 0x08, init_count as u32);
            self.wr32(addr + 0x0C, 0);
            self.wr32(addr + 0x10, 0x1122_3344);
            self.wr32(addr + 0x14, 0x5566_7788);
        }
    }

    #[test]
    fn create_sema_accepts_zero_max_count_and_preserves_bounds_and_ops() {
        let mut vm = EeSemaVm::new();
        let param = 0x8008_8000;
        let need_resched = EE_KERNEL_DATA_ADDR + DATA_NEED_RESCHED as u32;
        let tcb1 = EE_TCB_TABLE_ADDR + EE_TCB_SIZE;

        // Error cases: null pointer, negative max_count, negative init_count, init > max.
        assert_eq!(vm.call_syscall(0x40, 0), -1);
        for (max_c, init_c) in [(-1, 0), (0, -1), (0, 1), (1, 2), (1, -1)] {
            vm.write_sema_param(param, max_c, init_c);
            assert_eq!(
                vm.call_syscall(0x40, param),
                -1,
                "CreateSema(max={max_c}, init={init_c}) must fail"
            );
        }

        // Valid case observed in SLUS_212.62: max_count == 0, init_count == 0.
        // First allocated semaphore ID is 0 (lowest free slot in 0..=255).
        vm.write_sema_param(param, 0, 0);
        let sid = vm.call_syscall(0x40, param);
        assert_eq!(sid, 0);
        let sema = EE_SEMA_TABLE_ADDR + (sid as u32) * EE_SEMA_SIZE;
        assert_eq!(vm.rd32(sema + SEMA_IN_USE as u32), 1);
        assert_eq!(vm.rd32(sema + SEMA_COUNT as u32), 0);
        assert_eq!(vm.rd32(sema + SEMA_MAX_COUNT as u32), 0);
        assert_eq!(vm.rd32(sema + SEMA_INIT_COUNT as u32), 0);
        assert_eq!(vm.rd32(sema + SEMA_WAIT_THREADS as u32), 0);
        assert_eq!(vm.rd32(sema + SEMA_WAIT_HEAD as u32) as i32, -1);

        // PollSema / iPollSema on count == 0 fail without decrementing.
        assert_eq!(vm.call_syscall(0x45, sid as u32), -1);
        assert_eq!(vm.call_syscall(0x46, sid as u32), -1);
        assert_eq!(vm.rd32(sema + SEMA_COUNT as u32), 0);

        // SignalSema / iSignalSema with no waiters and count == max_count == 0 fail
        // without incrementing count past max_count or requesting a reschedule.
        vm.wr32(need_resched, 0);
        assert_eq!(vm.call_syscall(0x43, sid as u32), -1);
        assert_eq!(vm.call_syscall(0x42, sid as u32), -1);
        assert_eq!(vm.rd32(sema + SEMA_COUNT as u32), 0);
        assert_eq!(vm.rd32(need_resched), 0);

        // WaitSema blocks cur_tid (1) on the max_count == 0 semaphore.
        assert_eq!(vm.call_syscall(0x44, sid as u32), sid);
        assert_eq!(vm.rd32(tcb1 + TCB_STATUS as u32), THS_WAIT);
        assert_eq!(vm.rd32(tcb1 + TCB_WAIT_TYPE as u32), WAIT_SEMA as u32);
        assert_eq!(vm.rd32(tcb1 + TCB_SEMA_ID as u32), sid as u32);
        assert_eq!(vm.rd32(sema + SEMA_WAIT_THREADS as u32), 1);
        assert_eq!(vm.rd32(sema + SEMA_WAIT_HEAD as u32), 1);
        assert_eq!(vm.rd32(need_resched), 1);

        // iSignalSema wakes the waiting thread (returns -2) and keeps count == 0.
        vm.wr32(need_resched, 0);
        assert_eq!(vm.call_syscall(0x43, sid as u32), -2);
        assert_eq!(vm.rd32(tcb1 + TCB_STATUS as u32), THS_READY);
        assert_eq!(vm.rd32(tcb1 + TCB_WAIT_TYPE as u32), 0);
        assert_eq!(vm.rd32(tcb1 + TCB_SEMA_ID as u32) as i32, -1);
        assert_eq!(vm.rd32(sema + SEMA_WAIT_THREADS as u32), 0);
        assert_eq!(vm.rd32(sema + SEMA_COUNT as u32), 0);

        // Wait again, then SignalSema wakes the waiter, sets need_resched, and returns sid.
        vm.wr32(tcb1 + TCB_STATUS as u32, THS_RUN);
        vm.wr32(need_resched, 0);
        assert_eq!(vm.call_syscall(0x44, sid as u32), sid);
        vm.wr32(need_resched, 0);
        assert_eq!(vm.call_syscall(0x42, sid as u32), sid);
        assert_eq!(vm.rd32(tcb1 + TCB_STATUS as u32), THS_READY);
        assert_eq!(vm.rd32(sema + SEMA_WAIT_THREADS as u32), 0);
        assert_eq!(vm.rd32(sema + SEMA_COUNT as u32), 0);
        assert_eq!(vm.rd32(need_resched), 1);

        // Wait a third time, then DeleteSema releases the waiter and frees the slot.
        vm.wr32(tcb1 + TCB_STATUS as u32, THS_RUN);
        vm.wr32(need_resched, 0);
        assert_eq!(vm.call_syscall(0x44, sid as u32), sid);
        vm.wr32(need_resched, 0);
        assert_eq!(vm.call_syscall(0x41, sid as u32), sid);
        assert_eq!(vm.rd32(tcb1 + TCB_STATUS as u32), THS_READY);
        assert_eq!(vm.rd32(sema + SEMA_IN_USE as u32), 0);
        assert_eq!(vm.rd32(need_resched), 1);
    }

    #[test]
    fn small_stack_thread_uses_kernel_fallback_context_without_underflow() {
        let mut vm = EeSemaVm::new();
        // Place sentinel words directly below a 512-byte user stack (smaller than
        // the 640-byte saved context frame `CTX_SIZE`).
        let guard_addr = 0x000E_0000u32;
        let stack_base = 0x000E_0100u32;
        let stack_size = 0x0000_0200u32; // 512 bytes (< 0x280)
        for off in (0..0x100).step_by(4) {
            vm.wr32(guard_addr + off, 0xA5A5_5A5A);
        }

        let param = 0x8008_8100u32;
        vm.wr32(param, 0); // status
        vm.wr32(param + 0x04, 0x0012_3450); // func
        vm.wr32(param + 0x08, stack_base); // stack
        vm.wr32(param + 0x0C, stack_size); // stack_size
        vm.wr32(param + 0x10, 0x0018_0000); // gp_reg
        vm.wr32(param + 0x14, 1); // initial_priority
        vm.wr32(param + 0x18, 0); // current_priority
        vm.wr32(param + 0x1C, 0); // attr
        vm.wr32(param + 0x20, 0); // option

        let tid = vm.call_syscall(0x20, param);
        assert!(tid >= 2, "CreateThread must allocate tid >= 2, got {tid}");
        assert_eq!(vm.call_syscall2(0x22, tid as u32, 0xCAFE_BABE), tid);

        let tcb = EE_TCB_TABLE_ADDR + (tid as u32) * EE_TCB_SIZE;
        let cur_stack = vm.rd32(tcb + TCB_CUR_STACK as u32);
        let expected_ctx = EE_CTX_FALLBACK_UC + (tid as u32) * (CTX_SIZE as u32);
        assert_eq!(
            cur_stack, expected_ctx,
            "small-stack thread context must live in EE_CTX_FALLBACK_UC, not underflow below init_stack"
        );
        assert_eq!(vm.rd32(cur_stack + CTX_EPC as u32), 0x0012_3450);
        assert_eq!(vm.rd32(cur_stack + CTX_SP as u32), stack_base + stack_size);
        assert_eq!(vm.rd32(cur_stack + CTX_A0 as u32), 0xCAFE_BABE);

        for off in (0..0x100).step_by(4) {
            assert_eq!(
                vm.rd32(guard_addr + off),
                0xA5A5_5A5A,
                "memory below small user stack at 0x{:08X} must remain untouched",
                guard_addr + off
            );
        }
    }
}
