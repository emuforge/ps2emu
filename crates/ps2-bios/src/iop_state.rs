//! Shared IOP RAM layout, IOP hardware MMIO constants, and reusable MIPS I
//! (R3000A) assembly subroutines for `IOPBOOT`, `LOADCORE`, `MODLOAD`, and
//! core `rom0:` modules (`docs/hw/bios.md`).
//!
//! All mutable IOP firmware state resides strictly in IOP RAM
//! (`0000_0000h..001F_FFFFh`), which `ps2-iop`'s `IOP ` savestate section
//! already persists. Because `0000_0200h..0000_77FFh` sits inside KUSEG below
//! `0x7FFF`, kernel code can address low-RAM state slots directly via signed
//! 16-bit offsets from `$zero`.
//!
//! Every MIPS I load (`lw`, `lh`, `lhu`, `lb`, `lbu`, `mfc0`) emitted here
//! respects the R3000A load-delay slot so `forge-r3000` executes every routine
//! cleanly.

use crate::irx::{
    EXPORT_MAGIC, IMPORT_MAGIC, R_MIPS_26, R_MIPS_32, R_MIPS_HI16, R_MIPS_LO16, STUB_ADDIU_ZERO_HI,
};
use crate::mips::{Assembler, reg};

// ---------------------------------------------------------------------------
// IOP RAM layout (`0000_0000h..001F_FFFFh`, 2 MB).
// ---------------------------------------------------------------------------

/// Total IOP RAM size in bytes: 2 MB (`ps2tek`, "Memory Map").
pub const IOP_RAM_SIZE: u32 = 0x0020_0000;
/// End of `SYSMEM`-managed IOP heap (leaving 64 KB at top for IOP stack).
pub const IOP_HEAP_END: u32 = 0x001F_0000;
/// Initial IOP stack pointer (top of 2 MB RAM, KUSEG).
pub const IOP_STACK_TOP: u32 = 0x001F_FF00;
/// Start of `SYSMEM`-managed IOP heap (first 30 KB reserved for kernel state,
/// TTY/CDVD/SIF1 buffers, `THREADMAN`/`VBLANK` tables, and `SYSMEM` table).
pub const IOP_HEAP_START: u32 = 0x0000_7800;
/// Fixed ROMDIR base in KSEG1 ROM (`RESET` is padded to `0x1000` bytes).
pub const IOP_ROMDIR_ADDR: u32 = 0xBFC0_1000;
/// KSEG1 ROM base (`1FC0_0000h`).
pub const IOP_ROM_BASE: u32 = 0xBFC0_0000;

// Fixed IOP kernel state slots (addressed via signed 16-bit offset from `$zero`).
/// Pointer to `ROMDIR` in KSEG1 ROM (`0xBFC0_1000`).
pub const STATE_ROMDIR_ADDR: i16 = 0x0200;
/// Total IOP RAM size reported by `SYSMEM` `06h` (`0x0020_0000`).
pub const STATE_SYSMEM_TOTAL: i16 = 0x0204;
/// `SYSMEM` `Kprintf` handler pointer (`0Fh`).
pub const STATE_SYSMEM_KPRINTF_FN: i16 = 0x0208;
/// `SYSMEM` `Kprintf` context pointer (`0Fh`).
pub const STATE_SYSMEM_KPRINTF_CTX: i16 = 0x020C;
/// Head pointer of registered `41C00000h` `LOADCORE` export tables.
pub const STATE_LC_EXPORT_HEAD: i16 = 0x0210;
/// Head pointer of tracked `41E00000h` `LOADCORE` import tables.
pub const STATE_LC_IMPORT_HEAD: i16 = 0x0214;
/// Number of registered `LOADCORE` post-boot callbacks (max 8).
pub const STATE_LC_POSTBOOT_COUNT: i16 = 0x0218;
/// Post-boot callback table: 8 entries x 12 bytes `{ func, prio, stat_ptr }`
/// (`0x0220..0x0280`).
pub const STATE_LC_POSTBOOT_TABLE: i16 = 0x0220;
/// `EXCEPMAN` default exception handler (`0x0280`).
pub const STATE_EXCEP_DEFAULT: i16 = 0x0280;
/// `EXCEPMAN` per-ExcCode table: 16 entries x 4 bytes (`0x0284..0x02C4`).
pub const STATE_EXCEP_TABLE: i16 = 0x0284;
/// `INTRMANI` IRQ handler table: 26 entries x 8 bytes `{ fn, arg }` (`0x02C8..0x0398`).
pub const STATE_INTR_TABLE: i16 = 0x02C8;
/// `SIFMAN` EE SIF0 receive address (set by `80000000h`/`80000002h`, fallback `MSCOM`).
pub const STATE_SIF_EE_RECV: i16 = 0x03A0;
/// `SIFMAN` IOP SIF1 receive address (`0x0000_3000`, published in `SMCOM`).
pub const STATE_SIF_IOP_RECV: i16 = 0x03A4;
/// `SIFMAN` monotonically increasing SIF0 DMA ID counter.
pub const STATE_SIF_DMA_ID: i16 = 0x03A8;
/// `SIFMAN` DMA interrupt callback function pointer (`1Eh`).
pub const STATE_SIF_DMA_CB_FN: i16 = 0x03AC;
/// `SIFMAN` DMA interrupt callback arg pointer (`1Eh`).
pub const STATE_SIF_DMA_CB_ARG: i16 = 0x03B0;
/// `SIFMAN` init flag (`1Dh`).
pub const STATE_SIF_INIT_DONE: i16 = 0x03B4;
/// `SIFMAN` 32-byte aligned SIF0 chain tag + EE DMAtag buffer (`0x03C0..0x03E0`).
pub const STATE_SIF0_TAG_BUF: i16 = 0x03C0;
/// `SIFCMD` 32 software registers (`SREG[0..32]`, `0x03E0..0x0460`).
pub const STATE_SIF_SREG_BASE: i16 = 0x03E0;
/// `SIFCMD` head pointer of registered `SifRpcServerData` list (`0x0460`).
pub const STATE_SIF_RPC_HEAD: i16 = 0x0460;
/// Active IOPRP version word reported by `LOADFILE` `fno = 0xFF` (4 ASCII bytes,
/// e.g. `"2500"` after `SIF_CMD_RESET` with `IOPRP250.IMG`, `0x0464`).
pub const STATE_IOP_RP_VERSION: i16 = 0x0464;
/// `SIFCMD` user command handler table: 16 entries x 12 bytes `{ cid, fn, arg }` (`0x0468..0x0528`).
pub const STATE_SIF_USR_CMDS: i16 = 0x0468;
/// `IOMAN` driver table: 8 entries x 8 bytes `{ name_ptr, device_ptr }` (`0x0530..0x0570`).
pub const STATE_IOMAN_DRVS: i16 = 0x0530;
/// `IOMAN` open FD table: 16 entries x 16 bytes `{ in_use, rom_or_lba, size, pos }`
/// (`0x0D00..0x0E00`; slots `0..=2` reserved for stdin/stdout/stderr, `open` allocates `3..=15`).
pub const STATE_IOMAN_FDS: i16 = 0x0D00;
/// `MODLOAD` next module ID counter (starts at 1, `0x0600`).
pub const STATE_MODLOAD_NEXT_ID: i16 = 0x0600;
/// `MODLOAD` loaded module table: 32 entries x 8 bytes `{ base, entry }` (`0x0604..0x0704`).
pub const STATE_MODLOAD_TABLE: i16 = 0x0604;
/// `LOADCORE` boot mode array: 8 entries x 4 bytes (`0x0710..0x0730`).
pub const STATE_LC_BOOT_MODES: i16 = 0x0710;
/// `SIFCMD` 128-byte staging buffer for outgoing `REND` / `SET_SREG` packets (`0x0780..0x0800`).
pub const STATE_SIFCMD_TX_BUF: i16 = 0x0780;
/// `SIFCMD` 32-byte staging array of 2 `SifDmaTransfer` structs (`0x0750..0x0770`).
pub const STATE_SIFCMD_DMA_LIST: i16 = 0x0750;
/// `SIFCMD` pending-HI16 scratch / small boot string scratch (`0x0730..0x0750`).
pub const STATE_SCRATCH_NAME: i16 = 0x0730;

/// Persistent reboot command line passed from `SIF_CMD_RESET` / `MODLOAD 04h`
/// across `IOPBOOT` (`0x0800..0x0880`, NUL-terminated).
pub const STATE_REBOOT_CMD: i16 = 0x0800;
/// Persistent reboot mode word from `SIF_CMD_RESET` / `MODLOAD 04h` (`0x0880`).
pub const STATE_REBOOT_MODE: i16 = 0x0880;
/// Number of active `IOPRP*.IMG` overlays loaded by `UDNL` (`0..=4`, `0x0884`).
pub const STATE_UDNL_IMG_COUNT: i16 = 0x0884;
/// Active `IOPRP*.IMG` overlay descriptors (`0x0888..0x08C8`):
/// 4 entries x 16 bytes `{ buf_ptr (+0), size (+4), romdir_ptr (+8), pad (+12) }`.
pub const STATE_UDNL_IMG_TABLE: i16 = 0x0888;
/// Preserved 4-byte ASCII `IOPRP<XYZ>` version word across `IOPBOOT` (`0x08C8`).
pub const STATE_REBOOT_RP_VER: i16 = 0x08C8;
/// `MODLOAD` per-module `$gp` table (`0x0B00..0x0B80`): 32 entries x 4 bytes
/// indexed by `(module_id - 1) * 4`.
pub const STATE_MODLOAD_GP_TABLE: i16 = 0x0B00;
// `0x0800..0x0900`: Reserved for `UDNL`/reboot state.
// `0x0B00..0x0B80`: Reserved for `STATE_MODLOAD_GP_TABLE` (32 x 4 B).

/// Monotonically increasing byte count written to the `IOMAN` stdout/stderr
/// (`fd=1/2`) TTY ring buffer in IOP RAM (`0x0000_0C00`), zeroed at IOP boot.
pub const STATE_TTY_WRITE_POS: i16 = 0x0C00;
/// Count of `LOADCORE` import tables that found no matching export table yet.
pub const STATE_LC_UNRESOLVED_COUNT: i16 = 0x0C04;
/// Interrupt handler nesting depth (non-zero inside interrupt dispatch, read
/// by `intrman` export `17h` `QueryIntrContext`).
pub const STATE_INTR_DEPTH: i16 = 0x0C08;
/// Current running IOP thread ID (`1` = boot/idle thread).
pub const STATE_TH_CUR_TID: i16 = 0x0C0C;
/// Pointer to `THREADMAN` scheduler/alarm tick hook called from `LOADCORE`'s
/// idle loop.
pub const STATE_TH_TICK_FN: i16 = 0x0C10;
/// Low 32 bits of monotonic IOP system clock ticks (`THREADMAN`).
pub const STATE_TH_SYSTIME_LO: i16 = 0x0C14;
/// High 32 bits of monotonic IOP system clock ticks (`THREADMAN`).
pub const STATE_TH_SYSTIME_HI: i16 = 0x0C18;
/// Pointer to `VBLANK` poll/dispatch hook called from `LOADCORE`'s idle loop.
pub const STATE_VBLANK_POLL_FN: i16 = 0x0C1C;
/// Head pointer of registered `SifRpcDataQueue` list (`SIFCMD`).
pub const STATE_SIF_RPC_QUEUE_HEAD: i16 = 0x0C20;
/// Bitmask of allocated hardware timers `0..=5` (`TIMEMANI`).
pub const STATE_TIMR_ALLOC_MASK: i16 = 0x0C24;
/// `TIMEMANI` per-timer handler table: 6 timers x 16 bytes
/// `{ cmp_fn, cmp_arg, ovf_fn, ovf_arg }` (`0x0C28..0x0C88`).
pub const STATE_TIMR_HANDLERS: i16 = 0x0C28;
/// `SIFCMD` user SIF1 callback function pointer (`1Ah`/`1Bh`).
pub const STATE_SIF1_USER_CB_FN: i16 = 0x0C88;
/// `SIFCMD` user SIF1 callback argument (`1Ah`/`1Bh`).
pub const STATE_SIF1_USER_CB_ARG: i16 = 0x0C8C;
/// `THREADMAN` system status flag (`thbase` `29h` `GetSystemStatusFlag`).
pub const STATE_TH_SYS_STATUS: i16 = 0x0C90;
/// `VBLANK` current phase (`0` = active display, `1` = inside VBlank).
pub const STATE_VBLANK_STATE: i16 = 0x0C94;
/// `VBLANK` monotonic VBlank-start edge counter.
pub const STATE_VBLANK_START_CNT: i16 = 0x0C98;
/// `VBLANK` monotonic VBlank-end edge counter.
pub const STATE_VBLANK_END_CNT: i16 = 0x0C9C;
/// `THREADMAN` monotonic ready-queue sequence counter for FIFO ordering.
pub const STATE_TH_READY_SEQ: i16 = 0x0CA0;
/// `PADMAN` `SYSMEM`-allocated state block pointer (`0x0CA4`).
pub const STATE_PAD_STATE_PTR: i16 = 0x0CA4;
/// `MCMAN` `SYSMEM`-allocated 16 KB workspace pointer (`0x0CA8`).
pub const STATE_MC_STATE_PTR: i16 = 0x0CA8;
/// `CDVDFSV` active `sceCdStream` logical sector number (`0x0CAC`).
pub const STATE_CDVD_STREAM_LSN: i16 = 0x0CAC;
/// `FILEIO` EE interrupt-completion data struct pointer registered by `fno = 0xFF` (`0x0CB0`).
pub const STATE_FIO_INTR_DATA: i16 = 0x0CB0;
/// `CDVDMAN` `sceCdSearchFile` (`0Ah`) function pointer registered at `CDVDMAN._start` (`0x0CB4`).
pub const STATE_CDVD_SEARCH_FN: i16 = 0x0CB4;
/// `CDVDMAN` `sceCdRead` (`06h`) function pointer registered at `CDVDMAN._start` (`0x0CB8`).
pub const STATE_CDVD_READ_FN: i16 = 0x0CB8;
/// `CDVDFSV` `SYSMEM`-allocated 32 KB (16-sector) read staging buffer (`0x0CBC`).
pub const STATE_CDVD_READ_BUF: i16 = 0x0CBC;
/// `CDVDFSV` yield helper (`DelayThread`) called by `CDVDMAN` during sector waits (`0x0CC0`).
pub const STATE_CDVD_YIELD_FN: i16 = 0x0CC0;
/// `SECRMAN` registered memory card command callback (`04h`, `0x0CC4`).
pub const STATE_SECR_MC_CMD_FN: i16 = 0x0CC4;
/// `SECRMAN` registered memory card device ID callback (`05h`, `0x0CC8`).
pub const STATE_SECR_MC_DEVID_FN: i16 = 0x0CC8;
/// `CDVDMAN` registered completion callback (`25h`, `0x0CCC`).
pub const STATE_CDVD_CALLBACK_FN: i16 = 0x0CCC;
/// Last observed 32-bit IOP hardware Timer 5 counter value (`0xBF80_14A0`)
/// used by `THREADMAN` to advance `STATE_TH_SYSTIME_LO/HI` at exact 36.864 MHz (`0x0CD0`).
pub const STATE_TH_SYSTIME_HW_LAST: i16 = 0x0CD0;
/// Non-zero while any `THREADMAN` alarm or `DelayThread` timer may be pending (`0x0CD4`).
/// Self-cleared by `STATE_TH_TICK_FN` when a full scan observes zero active timers,
/// letting `LOADCORE`'s idle loop stay purely in pollable MMIO reads while idle.
pub const STATE_TH_HAS_TIMERS: i16 = 0x0CD4;
/// Low 32 bits of the earliest pending `THREADMAN` alarm or `DelayThread` expiration
/// timestamp (`0x0CD8`, `0` with `HI == 0` means uncomputed).
pub const STATE_TH_NEXT_EXP_LO: i16 = 0x0CD8;
/// High 32 bits of the earliest pending `THREADMAN` alarm or `DelayThread` expiration
/// timestamp (`0x0CDC`).
pub const STATE_TH_NEXT_EXP_HI: i16 = 0x0CDC;
/// Highest allocated `THREADMAN` thread ID (`1..=59`, `0x0CE0`), used to bound
/// scheduler ready-queue scans without traversing unused TCB slots.
pub const STATE_TH_MAX_TID: i16 = 0x0CE0;
/// Non-zero while an IOP thread holds the `CDVDMAN` N-command and IOP DMA ch 3
/// hardware path (`0x0CE4`), serializing concurrent `sceCdRead` /
/// `sceCdSearchFile` / `sceCdSeek` / `sceCdStop` / `sceCdStandby` calls across
/// `DelayThread` yields.
pub const STATE_CDVD_LOCK: i16 = 0x0CE4;
/// Last logical block address cached in `IOMAN`'s private 2048-byte `cdrom0:`
/// sector cache (`0x0CE8`, `0xFFFF_FFFF` = empty/invalid).
pub const STATE_IOMAN_CD_CACHED_LBA: i16 = 0x0CE8;
/// `INTRMANI` per-channel IOP DMA IRQ handler table: 13 entries x 8 bytes
/// `{ fn, arg }` for DMA channels `0..=12` (`irq 32..=38` -> ch `0..=6` in
/// `DICR`, `irq 40..=45` -> ch `7..=12` in `DICR2`; `0x0E00..0x0E68`).
pub const STATE_DMA_INTR_TABLE: i16 = 0x0E00;

/// 4 KB read-only host-observable IOP `IOMAN` TTY ring buffer (`0x0000_1000..0x0000_1FFF`).
pub const IOP_TTY_RING_ADDR: u32 = 0x0000_1000;
/// Byte capacity of the IOP `IOMAN` TTY ring buffer (power of two; mask `0x0FFF`).
pub const IOP_TTY_RING_SIZE: u32 = 0x0000_1000;

/// Dedicated 4 KB IOP low-RAM scratch buffer (`0x0000_2000..0x0000_2FFF`) for
/// `CDVDMAN` / `CDVDFSV` single-sector DMA reads (2064 B DVD / 2048 B CD).
pub const IOP_CDVD_SECTOR_BUF: u32 = 0x0000_2000;

/// Dedicated IOP SIF1 receive buffer address published in `SMCOM` (`0x0000_3000`).
pub const IOP_SIF1_RECV_ADDR: u32 = 0x0000_3000;

/// `THREADMAN` TCB table (`0x3100..0x4F00`): 60 slots x 128 bytes (`tid` `1..=59`).
pub const STATE_TH_TCB_TABLE: i16 = 0x3100;
/// `THREADMAN` semaphore table (`0x5000..0x5400`): 32 slots x 32 bytes (`sid` `1..=31`).
pub const STATE_TH_SEMA_TABLE: i16 = 0x5000;
/// `THREADMAN` alarm table (`0x5400..0x5600`): 16 slots x 32 bytes.
pub const STATE_TH_ALARM_TABLE: i16 = 0x5400;
/// `VBLANK` handler table (`0x5600..0x5700`): 16 slots x 16 bytes
/// `{ handler, arg, prio, end_flag }`.
pub const STATE_VBLANK_HANDLERS: i16 = 0x5600;
/// `VBLANK` waiting-thread table (`0x5700..0x5780`): 16 slots x 8 bytes
/// `{ tid, end_flag }`.
pub const STATE_VBLANK_WAITERS: i16 = 0x5700;

/// `THREADMAN` event flag table (`0x5800..0x5C00`): 32 slots x 32 bytes (`efid` `1..=31`).
pub const STATE_TH_EF_TABLE: i16 = 0x5800;
/// `THREADMAN` message box table (`0x5C00..0x6000`): 32 slots x 32 bytes (`mbxid` `1..=31`).
pub const STATE_TH_MBX_TABLE: i16 = 0x5C00;
/// `THREADMAN` variable-length memory pool table (`0x6000..0x6400`): 32 slots x 32 bytes
/// (`vplid` `1..=31`, backing memory allocated via `SYSMEM 04h`/`05h`).
pub const STATE_TH_VPL_TABLE: i16 = 0x6000;
/// `THREADMAN` fixed-length memory pool table (`0x6400..0x6800`): 32 slots x 32 bytes
/// (`fplid` `1..=31`, backing memory allocated via `SYSMEM 04h`/`05h`).
pub const STATE_TH_FPL_TABLE: i16 = 0x6400;
/// `THREADMAN` per-thread auxiliary wait-state table (`0x6800..0x6F80`): 60 slots x 32 bytes
/// (`tid` `1..=59`) storing wait sequence, event flag pattern/mode/result pointer,
/// message box output pointer, and pool wait parameters.
pub const STATE_TH_WAIT_AUX: i16 = 0x6800;

/// `SYSMEM` block descriptor table (`0x7000..0x7800`): 128 slots x 16 bytes
/// `{ addr: u32, size: u32, flags: u32, pad: u32 }` where `flags = 1` means
/// allocated and `flags = 0` with `size > 0` means free.
pub const SYSMEM_TABLE_ADDR: i16 = 0x7000;
/// Number of 16-byte slots in the `SYSMEM` block descriptor table.
pub const SYSMEM_SLOTS: i16 = 128;
/// End of `SYSMEM` block descriptor table (`0x7000 + 128 * 16 = 0x7800`).
pub const SYSMEM_TABLE_END: i16 = 0x7800;

// ---------------------------------------------------------------------------
// IOP hardware MMIO addresses (KSEG1 uncached; `ps2tek`, "I/O Maps").
// ---------------------------------------------------------------------------

/// IOP SIF `MSCOM` (`1D00_0000h`).
pub const IOP_SIF_MSCOM: u32 = 0xBD00_0000;
/// IOP SIF `SMCOM` (`1D00_0010h`).
pub const IOP_SIF_SMCOM: u32 = 0xBD00_0010;
/// IOP SIF `MSFLG` (`1D00_0020h`).
pub const IOP_SIF_MSFLG: u32 = 0xBD00_0020;
/// IOP SIF `SMFLG` (`1D00_0030h`).
pub const IOP_SIF_SMFLG: u32 = 0xBD00_0030;

/// IOP INTC `I_STAT` (`1F80_1070h`).
pub const IOP_I_STAT: u32 = 0xBF80_1070;
/// IOP INTC `I_MASK` (`1F80_1074h`).
pub const IOP_I_MASK: u32 = 0xBF80_1074;
/// IOP INTC `I_CTRL` (`1F80_1078h`).
pub const IOP_I_CTRL: u32 = 0xBF80_1078;

/// IOP 32-bit hardware Timer 5 counter (`1F80_14A0h`, 1:1 36.864 MHz sysclock).
pub const IOP_TMR5_COUNT: u32 = 0xBF80_14A0;
/// IOP 32-bit hardware Timer 5 mode (`1F80_14A4h`).
pub const IOP_TMR5_MODE: u32 = 0xBF80_14A4;

/// IOP DMA channels 0..6 base (`1F80_1080h`, stride `0x10`).
pub const IOP_DMA_LO_BASE: u32 = 0xBF80_1080;
/// IOP DMA `DPCR` (`1F80_10F0h`).
pub const IOP_DMA_DPCR: u32 = 0xBF80_10F0;
/// IOP DMA `DICR` (`1F80_10F4h`).
pub const IOP_DMA_DICR: u32 = 0xBF80_10F4;
/// IOP DMA channels 7..12 base (`1F80_1500h`, stride `0x10`).
pub const IOP_DMA_HI_BASE: u32 = 0xBF80_1500;
/// IOP DMA channel 9 (`SIF0`) base (`1F80_1520h`).
pub const IOP_DMA_SIF0: u32 = 0xBF80_1520;
/// IOP DMA channel 10 (`SIF1`) base (`1F80_1530h`).
pub const IOP_DMA_SIF1: u32 = 0xBF80_1530;
/// IOP DMA `DPCR2` (`1F80_1570h`).
pub const IOP_DMA_DPCR2: u32 = 0xBF80_1570;
/// IOP DMA `DICR2` (`1F80_1574h`).
pub const IOP_DMA_DICR2: u32 = 0xBF80_1574;
/// IOP DMA `DMACEN` (`1F80_1578h`).
pub const IOP_DMA_DMACEN: u32 = 0xBF80_1578;
/// IOP DMA `DMACINTEN` (`1F80_157Ch`).
pub const IOP_DMA_DMACINTEN: u32 = 0xBF80_157C;

/// IOP SIO2 register base (`1F80_8200h`).
pub const IOP_SIO2_BASE: u32 = 0xBF80_8200;
/// IOP CDVD register base (`1F40_2004h`).
pub const IOP_CDVD_BASE: u32 = 0xBF40_2004;
/// IOP SPU2 register base (`1F90_0000h`).
pub const IOP_SPU2_BASE: u32 = 0xBF90_0000;

/// Emits a 5-instruction poll waiting until IOP DMA channel 9 (`SIF0`)
/// `CHCR.START` (bit 24) clears so internal callers that immediately reuse a
/// staging buffer or stack frame after asynchronous `SIFMAN 07h`
/// (`sceSifSetDma`) never overwrite bytes still draining to EE RAM.
///
/// Clobbers `$t0`, `$t1`, `$t2`. Preserves `$v0`, `$v1`, `$a0..$a3`, `$s0..$s7`, `$ra`.
pub fn emit_wait_sif0_idle(a: &mut Assembler) {
    a.li32(reg::T0, IOP_DMA_SIF0);
    a.lui(reg::T2, 0x0100);
    let wait = a.here();
    a.lw(reg::T1, reg::T0, 8);
    a.nop();
    a.and(reg::T1, reg::T1, reg::T2);
    a.bne(reg::T1, reg::ZERO, wait);
    a.nop();
}

/// Emits a position-independent MIPS I subroutine that looks up a NUL-terminated
/// ASCII filename (`$a0`) in `ROMDIR` at `0xBFC0_1000`.
///
/// Output:
/// - `$v0` = KSEG1 ROM address of file payload (`0xBFC0_0000 + offset`), or `0`
///   if not found.
/// - `$v1` = `file_size` in bytes (or `0` if not found).
///
/// Clobbers `$t0`..`$t7`. Preserves `$a0`, `$s0`..`$s7`, `$ra`.
pub fn emit_romdir_find_subroutine(a: &mut Assembler) {
    let not_found = a.new_label();
    let entry_loop = a.new_label();
    let cmp_loop = a.new_label();
    let next_entry = a.new_label();
    let matched = a.new_label();

    a.li32(reg::T0, IOP_ROMDIR_ADDR); // dir entry cursor
    a.mov(reg::T1, reg::ZERO); // running file offset from ROM base

    a.bind(entry_loop);
    // Stop on zero-named terminator entry.
    a.lbu(reg::T2, reg::T0, 0);
    a.nop();
    a.beq(reg::T2, reg::ZERO, not_found);
    a.nop();

    // Compare entry name (up to 10 bytes) with NUL-terminated `$a0`.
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
    // 10 bytes matched; verify target string also ends at NUL.
    a.lbu(reg::T7, reg::T4, 0);
    a.nop();
    a.beq(reg::T7, reg::ZERO, matched);
    a.nop();

    a.bind(next_entry);
    // Advance running offset by align16(file_size).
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
    a.li32(reg::T2, IOP_ROM_BASE);
    a.addu(reg::V0, reg::T2, reg::T1);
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

/// Emits a position-independent MIPS I subroutine that allocates an aligned
/// block from the `SYSMEM` table at `SYSMEM_TABLE_ADDR` using first-fit (mode 0).
///
/// Input: `$a0` = byte size.
/// Output: `$v0` = 256-byte-aligned address, or `0` on failure.
/// Clobbers `$t0`..`$t7`. Preserves `$s0`..`$s7`, `$ra`.
pub fn emit_sysmem_first_fit_subroutine(a: &mut Assembler) {
    let fail = a.new_label();
    let scan = a.new_label();
    let scan_next = a.new_label();
    let found = a.new_label();
    let split_search = a.new_label();
    let split_next = a.new_label();
    let split_done = a.new_label();

    a.blez(reg::A0, fail);
    a.nop();
    // aligned = (size + 0xFF) & !0xFF
    a.addiu(reg::T0, reg::A0, 0xFF);
    a.addiu(reg::T1, reg::ZERO, -256);
    a.and(reg::T0, reg::T0, reg::T1); // $t0 = aligned size

    a.addiu(reg::T1, reg::ZERO, SYSMEM_TABLE_ADDR);
    a.addiu(reg::T2, reg::ZERO, SYSMEM_TABLE_END);

    a.bind(scan);
    a.beq(reg::T1, reg::T2, fail);
    a.nop();
    a.lw(reg::T3, reg::T1, 4); // size
    a.lw(reg::T4, reg::T1, 8); // flags
    a.nop();
    a.bne(reg::T4, reg::ZERO, scan_next); // skip allocated
    a.nop();
    a.sltu(reg::T5, reg::T3, reg::T0); // size < aligned?
    a.beq(reg::T5, reg::ZERO, found);
    a.nop();

    a.bind(scan_next);
    a.addiu(reg::T1, reg::T1, 16);
    a.beq(reg::ZERO, reg::ZERO, scan);
    a.nop();

    a.bind(found);
    a.lw(reg::V0, reg::T1, 0); // block addr
    a.subu(reg::T5, reg::T3, reg::T0); // remainder = blk.size - aligned
    a.addiu(reg::T6, reg::ZERO, 1);
    a.sw(reg::T0, reg::T1, 4); // blk.size = aligned
    a.sw(reg::T6, reg::T1, 8); // blk.flags = 1 (allocated)
    a.beq(reg::T5, reg::ZERO, split_done);
    a.nop();

    // Find an unused slot (size == 0) for the free remainder block.
    a.addu(reg::T6, reg::V0, reg::T0); // rem_addr = addr + aligned
    a.addiu(reg::T7, reg::ZERO, SYSMEM_TABLE_ADDR);
    a.bind(split_search);
    a.beq(reg::T7, reg::T2, split_done);
    a.nop();
    a.lw(reg::T4, reg::T7, 4);
    a.nop();
    a.bne(reg::T4, reg::ZERO, split_next);
    a.nop();
    a.sw(reg::T6, reg::T7, 0);
    a.sw(reg::T5, reg::T7, 4);
    a.sw(reg::ZERO, reg::T7, 8);
    a.beq(reg::ZERO, reg::ZERO, split_done);
    a.nop();
    a.bind(split_next);
    a.addiu(reg::T7, reg::T7, 16);
    a.beq(reg::ZERO, reg::ZERO, split_search);
    a.nop();

    a.bind(split_done);
    a.jr(reg::RA);
    a.nop();

    a.bind(fail);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();
}

/// Emits a position-independent MIPS I subroutine that loads and relocates a
/// standard ELF32 MIPS IRX from `$a0` (ROM or RAM buffer) into `$a1`
/// (`load_base`, already allocated) and applies `R_MIPS_32`, `R_MIPS_26`,
/// `R_MIPS_HI16`, and `R_MIPS_LO16` relocations.
///
/// Input: `$a0` = ELF buffer pointer, `$a1` = target `load_base`.
/// Output: `$v0` = relocated entry point (`load_base + e_entry`, or `0` on bad
/// magic), `$v1` = `p_memsz`.
///
/// Saves and restores `$s0`..`$s5` on stack.
pub fn emit_elf32_relocate_subroutine(a: &mut Assembler) {
    let bad = a.new_label();
    let ph_loop = a.new_label();
    let ph_next = a.new_label();
    let ph_found = a.new_label();
    let copy_loop = a.new_label();
    let copy_done = a.new_label();
    let zero_loop = a.new_label();
    let zero_done = a.new_label();
    let sh_loop = a.new_label();
    let sh_next = a.new_label();
    let rel_loop = a.new_label();
    let rel_next = a.new_label();
    let try_r26 = a.new_label();
    let try_rhi = a.new_label();
    let try_rlo = a.new_label();
    let done = a.new_label();

    a.addiu(reg::SP, reg::SP, -160);
    a.sw(reg::S0, reg::SP, 0);
    a.sw(reg::S1, reg::SP, 4);
    a.sw(reg::S2, reg::SP, 8);
    a.sw(reg::S3, reg::SP, 12);
    a.sw(reg::S4, reg::SP, 16);
    a.sw(reg::S5, reg::SP, 20);
    a.sw(reg::RA, reg::SP, 24);

    // Check `\x7FELF` magic word (0x464C457F LE).
    a.lw(reg::T0, reg::A0, 0);
    a.li32(reg::T1, 0x464C_457F);
    a.bne(reg::T0, reg::T1, bad);
    a.nop();

    // Locate first PT_LOAD program header.
    a.lw(reg::S0, reg::A0, 28); // e_phoff
    a.lhu(reg::S1, reg::A0, 42); // e_phentsize
    a.lhu(reg::S2, reg::A0, 44); // e_phnum
    a.nop();
    a.addu(reg::S0, reg::A0, reg::S0);
    a.bind(ph_loop);
    a.beq(reg::S2, reg::ZERO, bad);
    a.nop();
    a.lw(reg::T0, reg::S0, 0); // p_type
    a.addiu(reg::T1, reg::ZERO, 1); // PT_LOAD
    a.beq(reg::T0, reg::T1, ph_found);
    a.nop();
    a.bind(ph_next);
    a.addu(reg::S0, reg::S0, reg::S1);
    a.addiu(reg::S2, reg::S2, -1);
    a.beq(reg::ZERO, reg::ZERO, ph_loop);
    a.nop();

    a.bind(ph_found);
    a.lw(reg::T0, reg::S0, 4); // p_offset
    a.lw(reg::T1, reg::S0, 16); // p_filesz
    a.lw(reg::S5, reg::S0, 20); // p_memsz (saved for return in $v1)
    a.nop();
    a.addu(reg::T2, reg::A0, reg::T0); // src = elf + p_offset
    a.mov(reg::T3, reg::A1); // dst = load_base
    a.mov(reg::T4, reg::T1); // remaining filesz bytes

    // Copy word-by-word using branch delay slots (5 instructions per word)
    // followed by a 0..3 byte tail for unaligned `p_filesz`.
    let copy_words_done = a.new_label();
    a.addiu(reg::T5, reg::ZERO, -4);
    a.and(reg::T4, reg::T1, reg::T5); // aligned_bytes = p_filesz & !3
    a.addu(reg::T5, reg::T2, reg::T4); // src_end
    a.beq(reg::T2, reg::T5, copy_words_done);
    a.nop();
    a.bind(copy_loop);
    a.lw(reg::T6, reg::T2, 0);
    a.addiu(reg::T2, reg::T2, 4); // fills load-delay slot of $t6
    a.sw(reg::T6, reg::T3, 0);
    a.bne(reg::T2, reg::T5, copy_loop);
    a.addiu(reg::T3, reg::T3, 4); // branch delay slot
    a.bind(copy_words_done);

    a.andi(reg::T4, reg::T1, 3);
    a.beq(reg::T4, reg::ZERO, copy_done);
    a.nop();
    let copy_tail = a.here();
    a.lbu(reg::T6, reg::T2, 0);
    a.addiu(reg::T2, reg::T2, 1); // fills load-delay slot of $t6
    a.sb(reg::T6, reg::T3, 0);
    a.addiu(reg::T4, reg::T4, -1);
    a.bne(reg::T4, reg::ZERO, copy_tail);
    a.addiu(reg::T3, reg::T3, 1); // branch delay slot
    a.bind(copy_done);

    // Zero any BSS tail (`p_memsz - p_filesz`), word-by-word where aligned.
    a.subu(reg::T4, reg::S5, reg::T1);
    a.blez(reg::T4, zero_done);
    a.nop();
    let zero_words = a.new_label();
    let zero_tail_chk = a.new_label();
    a.bind(zero_loop);
    a.andi(reg::T5, reg::T3, 3);
    a.beq(reg::T5, reg::ZERO, zero_words);
    a.nop();
    a.sb(reg::ZERO, reg::T3, 0);
    a.addiu(reg::T3, reg::T3, 1);
    a.addiu(reg::T4, reg::T4, -1);
    a.bgtz(reg::T4, zero_loop);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, zero_done);
    a.nop();

    a.bind(zero_words);
    a.addiu(reg::T5, reg::ZERO, -4);
    a.and(reg::T5, reg::T4, reg::T5);
    a.beq(reg::T5, reg::ZERO, zero_tail_chk);
    a.nop();
    a.addu(reg::T6, reg::T3, reg::T5);
    a.subu(reg::T4, reg::T4, reg::T5);
    let zero_wloop = a.here();
    a.addiu(reg::T3, reg::T3, 4);
    a.bne(reg::T3, reg::T6, zero_wloop);
    a.sw(reg::ZERO, reg::T3, -4); // branch delay slot

    a.bind(zero_tail_chk);
    a.blez(reg::T4, zero_done);
    a.nop();
    let zero_tloop = a.here();
    a.sb(reg::ZERO, reg::T3, 0);
    a.addiu(reg::T4, reg::T4, -1);
    a.bne(reg::T4, reg::ZERO, zero_tloop);
    a.addiu(reg::T3, reg::T3, 1); // branch delay slot
    a.bind(zero_done);

    // Walk section headers for SHT_REL (type == 9).
    a.lw(reg::S0, reg::A0, 32); // e_shoff
    a.lhu(reg::S1, reg::A0, 46); // e_shentsize
    a.lhu(reg::S2, reg::A0, 48); // e_shnum
    a.nop();
    a.addu(reg::S0, reg::A0, reg::S0);
    a.mov(reg::S4, reg::ZERO); // pending R_MIPS_HI16 count (0..=32, slots at SP+32..SP+160)

    a.bind(sh_loop);
    a.beq(reg::S2, reg::ZERO, done);
    a.nop();
    a.lw(reg::T0, reg::S0, 4); // sh_type
    a.addiu(reg::T1, reg::ZERO, 9); // SHT_REL
    a.bne(reg::T0, reg::T1, sh_next);
    a.nop();

    // Process SHT_REL entries (8 bytes each: r_offset, r_info).
    a.lw(reg::T2, reg::S0, 16); // sh_offset
    a.lw(reg::T3, reg::S0, 20); // sh_size
    a.nop();
    a.addu(reg::T2, reg::A0, reg::T2); // rel_ptr
    a.addu(reg::S3, reg::T2, reg::T3); // rel_end

    a.bind(rel_loop);
    a.beq(reg::T2, reg::S3, sh_next);
    a.nop();
    a.lw(reg::T4, reg::T2, 0); // r_offset
    a.lw(reg::T5, reg::T2, 4); // r_info
    a.nop();
    a.andi(reg::T5, reg::T5, 0xFF); // r_type
    a.addu(reg::T6, reg::A1, reg::T4); // target_word_addr = load_base + r_offset

    // R_MIPS_32 (2): *p += load_base
    a.addiu(reg::T7, reg::ZERO, i16::from(R_MIPS_32));
    a.bne(reg::T5, reg::T7, try_r26);
    a.nop();
    a.lw(reg::T8, reg::T6, 0);
    a.nop();
    a.addu(reg::T8, reg::T8, reg::A1);
    a.sw(reg::T8, reg::T6, 0);
    a.beq(reg::ZERO, reg::ZERO, rel_next);
    a.nop();

    // R_MIPS_26 (4): target26 += load_base >> 2
    a.bind(try_r26);
    a.addiu(reg::T7, reg::ZERO, i16::from(R_MIPS_26));
    a.bne(reg::T5, reg::T7, try_rhi);
    a.nop();
    a.lw(reg::T8, reg::T6, 0);
    a.li32(reg::T9, 0x03FF_FFFF);
    a.and(reg::T7, reg::T8, reg::T9); // old target26
    a.srl(reg::T0, reg::A1, 2); // load_base >> 2
    a.addu(reg::T7, reg::T7, reg::T0);
    a.and(reg::T7, reg::T7, reg::T9);
    a.li32(reg::T9, 0xFC00_0000);
    a.and(reg::T8, reg::T8, reg::T9);
    a.or(reg::T8, reg::T8, reg::T7);
    a.sw(reg::T8, reg::T6, 0);
    a.beq(reg::ZERO, reg::ZERO, rel_next);
    a.nop();

    // R_MIPS_HI16 (5): push HI16 instruction address onto the 32-entry pending
    // stack at `SP+32..SP+160` until the paired `R_MIPS_LO16` arrives (System V
    // MIPS psABI consecutive-HI16 extension used by GCC MIPS codegen).
    a.bind(try_rhi);
    a.addiu(reg::T7, reg::ZERO, i16::from(R_MIPS_HI16));
    a.bne(reg::T5, reg::T7, try_rlo);
    a.nop();
    a.sltiu(reg::T7, reg::S4, 32);
    a.beq(reg::T7, reg::ZERO, rel_next);
    a.nop();
    a.sll(reg::T7, reg::S4, 2);
    a.addu(reg::T7, reg::SP, reg::T7);
    a.sw(reg::T6, reg::T7, 32);
    a.addiu(reg::S4, reg::S4, 1);
    a.beq(reg::ZERO, reg::ZERO, rel_next);
    a.nop();

    // R_MIPS_LO16 (6): resolve all pending HI16 entries (if any) + LO16 with
    // signed 16-bit carry (`new_hi = ((ahi + alo + load_base + 0x8000) >> 16)`).
    a.bind(try_rlo);
    a.addiu(reg::T7, reg::ZERO, i16::from(R_MIPS_LO16));
    a.bne(reg::T5, reg::T7, rel_next);
    a.nop();
    a.lw(reg::T8, reg::T6, 0); // lo_insn
    a.nop();
    // Sign-extend low 16 bits of lo_insn: (lo << 16) >> 16 (arithmetic)
    a.sll(reg::T0, reg::T8, 16);
    a.sra(reg::T0, reg::T0, 16); // alo (signed i32)
    let skip_hi = a.new_label();
    a.beq(reg::S4, reg::ZERO, skip_hi);
    a.nop();
    let hi_loop = a.here();
    a.addiu(reg::S4, reg::S4, -1);
    a.sll(reg::T1, reg::S4, 2);
    a.addu(reg::T1, reg::SP, reg::T1);
    a.lw(reg::T7, reg::T1, 32); // hi_addr
    a.nop();
    a.lw(reg::T9, reg::T7, 0); // hi_insn
    a.nop();
    a.sll(reg::T1, reg::T9, 16); // ahi = (hi_insn & 0xFFFF) << 16
    a.addu(reg::T1, reg::T1, reg::T0); // ahl = ahi + alo
    a.addu(reg::T1, reg::T1, reg::A1); // sum = ahl + load_base
    // new_hi = ((sum + 0x8000) >> 16) & 0xFFFF
    a.li32(reg::T5, 0x0000_8000);
    a.addu(reg::T1, reg::T1, reg::T5);
    a.srl(reg::T1, reg::T1, 16);
    a.li32(reg::T5, 0xFFFF_0000);
    a.and(reg::T9, reg::T9, reg::T5);
    a.or(reg::T9, reg::T9, reg::T1);
    a.sw(reg::T9, reg::T7, 0);
    a.bne(reg::S4, reg::ZERO, hi_loop);
    a.nop();
    a.bind(skip_hi);
    a.addu(reg::T0, reg::T0, reg::A1);
    a.andi(reg::T0, reg::T0, 0xFFFF);
    a.li32(reg::T7, 0xFFFF_0000);
    a.and(reg::T8, reg::T8, reg::T7);
    a.or(reg::T8, reg::T8, reg::T0);
    a.sw(reg::T8, reg::T6, 0);

    a.bind(rel_next);
    a.addiu(reg::T2, reg::T2, 8);
    a.beq(reg::ZERO, reg::ZERO, rel_loop);
    a.nop();

    // Flush any orphaned R_MIPS_HI16 entries at section end with `alo = 0` so
    // an unpaired `lui` still shifts by `load_base` instead of staying near 0.
    a.bind(sh_next);
    let orphan_done = a.new_label();
    a.beq(reg::S4, reg::ZERO, orphan_done);
    a.nop();
    let orphan_loop = a.here();
    a.addiu(reg::S4, reg::S4, -1);
    a.sll(reg::T1, reg::S4, 2);
    a.addu(reg::T1, reg::SP, reg::T1);
    a.lw(reg::T7, reg::T1, 32);
    a.nop();
    a.lw(reg::T9, reg::T7, 0);
    a.nop();
    a.sll(reg::T1, reg::T9, 16);
    a.addu(reg::T1, reg::T1, reg::A1);
    a.li32(reg::T5, 0x0000_8000);
    a.addu(reg::T1, reg::T1, reg::T5);
    a.srl(reg::T1, reg::T1, 16);
    a.li32(reg::T5, 0xFFFF_0000);
    a.and(reg::T9, reg::T9, reg::T5);
    a.or(reg::T9, reg::T9, reg::T1);
    a.sw(reg::T9, reg::T7, 0);
    a.bne(reg::S4, reg::ZERO, orphan_loop);
    a.nop();
    a.bind(orphan_done);
    a.addu(reg::S0, reg::S0, reg::S1);
    a.addiu(reg::S2, reg::S2, -1);
    a.beq(reg::ZERO, reg::ZERO, sh_loop);
    a.nop();

    a.bind(done);
    a.lw(reg::T0, reg::A0, 24); // e_entry
    a.nop();
    a.addu(reg::V0, reg::A1, reg::T0);
    a.mov(reg::V1, reg::S5);
    a.lw(reg::S0, reg::SP, 0);
    a.lw(reg::S1, reg::SP, 4);
    a.lw(reg::S2, reg::SP, 8);
    a.lw(reg::S3, reg::SP, 12);
    a.lw(reg::S4, reg::SP, 16);
    a.lw(reg::S5, reg::SP, 20);
    a.lw(reg::RA, reg::SP, 24);
    a.addiu(reg::SP, reg::SP, 160);
    a.jr(reg::RA);
    a.nop();

    a.bind(bad);
    a.mov(reg::V0, reg::ZERO);
    a.mov(reg::V1, reg::ZERO);
    a.lw(reg::S0, reg::SP, 0);
    a.lw(reg::S1, reg::SP, 4);
    a.lw(reg::S2, reg::SP, 8);
    a.lw(reg::S3, reg::SP, 12);
    a.lw(reg::S4, reg::SP, 16);
    a.lw(reg::S5, reg::SP, 20);
    a.lw(reg::RA, reg::SP, 24);
    a.addiu(reg::SP, reg::SP, 160);
    a.jr(reg::RA);
    a.nop();
}

/// Emits a position-independent MIPS I subroutine that patches one import table
/// (`$a0` = import table addr) against one export table (`$a1` = export table
/// addr): replaces each `(jr $ra; addiu $zero, $zero, X)` stub's word 0 with
/// `j target` (`0x0800_0000 | ((target >> 2) & 0x03FF_FFFF)`).
///
/// Clobbers `$t0`..`$t7`. Preserves `$a0`, `$a1`, `$s0`..`$s7`, `$ra`.
pub fn emit_patch_import_table_subroutine(a: &mut Assembler) {
    let count_loop = a.new_label();
    let count_done = a.new_label();
    let stub_loop = a.new_label();
    let stub_next = a.new_label();
    let stub_done = a.new_label();

    // Count non-zero exports in `$a1` (starting at `$a1 + 20`, terminated by 0).
    a.addiu(reg::T0, reg::A1, 20); // export array base
    a.mov(reg::T1, reg::ZERO); // exp_count
    let stop_count = a.new_label();
    a.bind(count_loop);
    a.sll(reg::T2, reg::T1, 2);
    a.addu(reg::T2, reg::T0, reg::T2);
    a.lw(reg::T3, reg::T2, 0);
    a.nop();
    a.beq(reg::T3, reg::ZERO, stop_count);
    a.nop();
    a.bind(count_done);
    a.addiu(reg::T1, reg::T1, 1);
    a.sltiu(reg::T4, reg::T1, 128);
    a.bne(reg::T4, reg::ZERO, count_loop);
    a.nop();
    a.bind(stop_count);

    // Patch each 8-byte stub starting at `$a0 + 20`.
    a.addiu(reg::T2, reg::A0, 20);
    a.bind(stub_loop);
    a.lw(reg::T3, reg::T2, 0); // w0 (jr $ra or previous j target)
    a.lw(reg::T4, reg::T2, 4); // w1 (addiu $zero, $zero, X)
    a.nop();
    a.or(reg::T5, reg::T3, reg::T4);
    a.beq(reg::T5, reg::ZERO, stub_done);
    a.nop();
    // Check `(w1 & 0xFFFF_0000) == 0x2400_0000`.
    a.li32(reg::T5, 0xFFFF_0000);
    a.and(reg::T5, reg::T4, reg::T5);
    a.li32(reg::T6, STUB_ADDIU_ZERO_HI);
    a.bne(reg::T5, reg::T6, stub_next);
    a.nop();
    a.andi(reg::T5, reg::T4, 0xFFFF); // export index X
    a.sltu(reg::T6, reg::T5, reg::T1); // X < exp_count?
    a.beq(reg::T6, reg::ZERO, stub_next);
    a.nop();
    a.sll(reg::T5, reg::T5, 2);
    a.addu(reg::T5, reg::T0, reg::T5);
    a.lw(reg::T6, reg::T5, 0); // target function address
    a.nop();
    a.beq(reg::T6, reg::ZERO, stub_next);
    a.nop();
    // Encode `j target` = 0x0800_0000 | ((target >> 2) & 0x03FF_FFFF).
    a.srl(reg::T6, reg::T6, 2);
    a.li32(reg::T7, 0x03FF_FFFF);
    a.and(reg::T6, reg::T6, reg::T7);
    a.lui(reg::T7, 0x0800);
    a.or(reg::T6, reg::T6, reg::T7);
    a.sw(reg::T6, reg::T2, 0);

    a.bind(stub_next);
    a.addiu(reg::T2, reg::T2, 8);
    a.beq(reg::ZERO, reg::ZERO, stub_loop);
    a.nop();

    a.bind(stub_done);
    a.jr(reg::RA);
    a.nop();
}

/// Emits a position-independent MIPS I subroutine that scans a loaded module
/// image `[base=$a0, base+size=$a1)` for every `41E00000h` import table, links
/// it into `STATE_LC_IMPORT_HEAD`, finds the matching `41C00000h` export table
/// in `STATE_LC_EXPORT_HEAD` by 8-byte name, and patches its stubs.
///
/// Calls `patch_sub` via relative `bal` (must be emitted alongside it!).
/// Saves and restores `$s0`..`$s3` and `$ra`.
pub fn emit_scan_and_link_imports_subroutine(a: &mut Assembler) {
    let scan_check = a.new_label();
    let scan_loop = a.new_label();
    let found_imp = a.new_label();
    let exp_loop = a.new_label();
    let exp_next = a.new_label();
    let exp_unresolved = a.new_label();
    let skip_imp = a.new_label();
    let done = a.new_label();
    let patch_sub = a.new_label();

    a.addiu(reg::SP, reg::SP, -24);
    a.sw(reg::S0, reg::SP, 0);
    a.sw(reg::S1, reg::SP, 4);
    a.sw(reg::S2, reg::SP, 8);
    a.sw(reg::S3, reg::SP, 12);
    a.sw(reg::RA, reg::SP, 16);

    // Need at least 20 bytes for an import table header.
    a.sltiu(reg::T0, reg::A1, 20);
    a.bne(reg::T0, reg::ZERO, done);
    a.nop();

    a.mov(reg::S0, reg::A0); // cursor
    a.addu(reg::S1, reg::A0, reg::A1);
    a.addiu(reg::S1, reg::S1, -19); // exclusive bound: cursor < S1 <=> cursor <= base + size - 20
    a.li32(reg::S2, IMPORT_MAGIC);

    a.bind(scan_check);
    a.sltu(reg::T0, reg::S0, reg::S1);
    a.beq(reg::T0, reg::ZERO, done);
    a.nop();

    // Tight word scan loop: 6 instructions per non-matching word, load-delay safe.
    a.bind(scan_loop);
    a.lw(reg::T0, reg::S0, 0);
    a.addiu(reg::S0, reg::S0, 4); // fills load-delay slot of $t0
    a.beq(reg::T0, reg::S2, found_imp);
    a.sltu(reg::T1, reg::S0, reg::S1); // fills branch delay slot of beq
    a.bne(reg::T1, reg::ZERO, scan_loop);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, done);
    a.nop();

    // Found `41E00000h` import table at `$s0 - 4`! Prepend to `STATE_LC_IMPORT_HEAD`.
    a.bind(found_imp);
    a.addiu(reg::S0, reg::S0, -4);
    a.lw(reg::T1, reg::ZERO, STATE_LC_IMPORT_HEAD);
    a.lw(reg::T2, reg::S0, 12); // imp name w0
    a.lw(reg::T3, reg::S0, 16); // imp name w1
    a.sw(reg::T1, reg::S0, 4); // imp->next = head ($t1 ready after 2 loads)
    a.sw(reg::S0, reg::ZERO, STATE_LC_IMPORT_HEAD);

    // Search `STATE_LC_EXPORT_HEAD` for matching 8-byte name (`+12`, `+16`).
    a.lw(reg::S3, reg::ZERO, STATE_LC_EXPORT_HEAD);
    a.nop();
    a.bind(exp_loop);
    a.beq(reg::S3, reg::ZERO, exp_unresolved);
    a.nop();
    a.lw(reg::T4, reg::S3, 0); // check EXPORT_MAGIC
    a.li32(reg::T5, EXPORT_MAGIC);
    a.bne(reg::T4, reg::T5, exp_next);
    a.nop();
    a.lw(reg::T4, reg::S3, 12);
    a.lw(reg::T5, reg::S3, 16);
    a.nop();
    a.bne(reg::T2, reg::T4, exp_next);
    a.nop();
    a.bne(reg::T3, reg::T5, exp_next);
    a.nop();

    // Match found: patch stubs, then advance past the entire import table.
    a.mov(reg::A0, reg::S0);
    a.mov(reg::A1, reg::S3);
    a.bal(patch_sub);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, skip_imp);
    a.nop();

    a.bind(exp_next);
    a.lw(reg::S3, reg::S3, 4); // exp->next
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, exp_loop);
    a.nop();

    // No matching export table registered yet: bump `STATE_LC_UNRESOLVED_COUNT`.
    a.bind(exp_unresolved);
    a.lw(reg::T0, reg::ZERO, STATE_LC_UNRESOLVED_COUNT);
    a.nop();
    a.addiu(reg::T0, reg::T0, 1);
    a.sw(reg::T0, reg::ZERO, STATE_LC_UNRESOLVED_COUNT);

    // Skip past the import table header (20 B) + 8-byte stubs + 4-byte zero terminator.
    a.bind(skip_imp);
    a.addiu(reg::S0, reg::S0, 20);
    let skip_imp_loop = a.here();
    a.sltu(reg::T0, reg::S0, reg::S1);
    a.beq(reg::T0, reg::ZERO, done);
    a.nop();
    a.lw(reg::T1, reg::S0, 0);
    a.nop();
    a.beq(reg::T1, reg::ZERO, scan_check);
    a.addiu(reg::S0, reg::S0, 4); // delay slot: skips terminator word on exit
    a.beq(reg::ZERO, reg::ZERO, skip_imp_loop);
    a.addiu(reg::S0, reg::S0, 4); // delay slot: completes +8 advance past stub

    a.bind(done);
    a.lw(reg::S0, reg::SP, 0);
    a.lw(reg::S1, reg::SP, 4);
    a.lw(reg::S2, reg::SP, 8);
    a.lw(reg::S3, reg::SP, 12);
    a.lw(reg::RA, reg::SP, 16);
    a.addiu(reg::SP, reg::SP, 24);
    a.jr(reg::RA);
    a.nop();

    a.bind(patch_sub);
    emit_patch_import_table_subroutine(a);
}
