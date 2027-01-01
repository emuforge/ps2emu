//! Emotion Engine (R5900) boot kernel and Stage 1 / Stage 3 syscall handlers,
//! assembled deterministically from Rust source (`docs/hw/bios.md`).
//!
//! Layout inside EE kernel RAM (`0000_0000h`..`000F_FFFFh`, accessed via KSEG0
//! `8000_0000h`..`800F_FFFFh`):
//! - `8000_0000h`: Level-1 TLB Refill vector
//! - `8000_0080h`: Level-2 Performance Counter vector
//! - `8000_0100h`: Level-2 Debug vector
//! - `8000_0180h`: Level-1 Common Exception vector (including `SYSCALL`)
//! - `8000_0200h`: Level-1 Interrupt vector (`INT0` INTC, `INT1` DMAC, `INT5`)
//! - `8000_1000h`: Kernel boot entry, exception/syscall dispatch, Stage 1 & 3 handlers
//! - `8001_0000h`: In-RAM 256-entry syscall pointer table (1 KB, patchable via `74h`)
//! - `8001_1000h..8001_17FFh`: Kernel scalar variables, 32 software SIF register slots
//!   (`8001_1100h..8001_117Fh`), and positive-syscall register save frame (`8001_1400h`)
//! - `8001_1800h..8001_1FFFh`: Interrupt-context CPU register save frame
//! - `8001_2000h..8001_2FFFh`: Reserved (former single-slot SIF1 chain buffer)
//! - `8004_0000h..8004_FFFFh`: 16-slot EE SIF1 source-chain ring buffer (16 x 4 KB)
//! - `8001_4000h..8001_BFFFh`: Dedicated interrupt handler stack (`top = 8001_BFF0h`)
//! - `8001_C000h..8001_FFFFh`: Positive-syscall EE kernel stack (`top = 8001_FFF0h`)
//! - `8002_0000h..8002_7FFFh`: 256 Thread Control Blocks x 128 B (`tid=0` EENULL, `tid=1` main)
//! - `8002_8000h..8002_83FFh`: 128 per-priority ready queues `{ head: i32, tail: i32 }`
//! - `8003_0000h..8003_3FFFh`: 256 Semaphores x 64 B
//! - `8003_4000h..8003_7FFFh`: INTC and DMAC handler tables
//! - `8008_1FC0h`: Idle thread stub (`EENULL`; `ps2tek`, "BIOS Boot Process")
//! - `8007_6000h`..`8007_FFFFh` and `8008_2000h`..`8008_2FFFh`: kept free of our
//!   kernel code and tables for game-installed patches (`docs/hw/bios.md`).
//!
//! Every syscall handler is identified by its hex `$v1` number from `ps2tek`
//! ("BIOS EE Syscalls") and uses our own descriptive Rust names (`ATTRIBUTION.md`).

use crate::ee_threads::{
    CTX_K1, CTX_RA, CTX_V0, EE_ALARM_COUNT, EE_ALARM_SIZE, EE_ALARM_TABLE_ADDR, EE_DMAC_HEADS_ADDR,
    EE_DMAC_NODES_ADDR, EE_INTC_HEADS_ADDR, EE_INTC_NODES_ADDR, EE_TCB_SIZE, EE_TCB_TABLE_ADDR,
    HNODE_ARG, HNODE_GP, HNODE_HANDLER, HNODE_ID, HNODE_NEXT, TCB_ARGC, TCB_ARGV, TCB_ENTRY_FUNC,
    TCB_FUNC, TCB_GP, alloc_stage3_labels, emit_context_switch_helpers, emit_stage3_boot_init,
    emit_stage3_handlers,
};
use crate::mips::{Assembler, Label, cop0, reg};
use crate::sif_rpc::{
    SID_CDVDFSV_INIT, SID_CDVDFSV_NCMD, SID_CDVDFSV_SCMD, SID_CDVDFSV_SEARCH, SIF_CMD_INIT,
    SIF_CMD_RPC_BIND, SIF_CMD_RPC_CALL,
};

/// KSEG0 base where the EE kernel image is loaded (`ps2tek`, "BIOS Boot Process").
pub const EE_KERNEL_BASE: u32 = 0x8000_0000;
/// Kernel entry point after `RESET` copies the image into RAM (`ps2tek`, "BIOS Boot Process").
pub const EE_KERNEL_ENTRY: u32 = 0x8000_1000;
/// In-RAM 256-entry EE syscall dispatch table (4 bytes per entry, KSEG0).
pub const EE_SYSCALL_TABLE_ADDR: u32 = 0x8001_0000;
/// Number of entries in our default syscall table (`00h`..`FFh`).
pub const EE_SYSCALL_TABLE_LEN: usize = 256;
/// Kernel state variables base in KSEG0 (`8001_1000h..8001_17FFh`).
pub const EE_KERNEL_DATA_ADDR: u32 = 0x8001_1000;
/// 32 software SIF register slots (`8001_1100h..8001_117Fh`, zero-initialized).
pub const EE_SIF_SREG_ADDR: u32 = 0x8001_1100;
/// Positive-syscall saved user context frame (`8001_1400h..8001_167Fh`, 640 bytes).
pub const EE_SYSCALL_FRAME_ADDR: u32 = 0x8001_1400;
/// Interrupt-context CPU register save frame (`8001_1800h..8001_1A7Fh`, 640 bytes).
pub const EE_IRQ_FRAME_ADDR: u32 = 0x8001_1800;
/// Top of the dedicated interrupt handler stack (`8001_4000h..8001_BFFFh`).
pub const EE_IRQ_STACK_TOP: u32 = 0x8001_BFF0;
/// Top of the EE kernel stack used by positive `$v1` syscalls (`8001_C000h..8001_FFFFh`).
pub const EE_KERNEL_STACK_TOP: u32 = 0x8001_FFF0;
/// Idle thread stub (`EENULL`) physical address (`ps2tek`, "BIOS Boot Process").
pub const EE_NULL_PHYS: u32 = 0x0008_1FC0;

/// EE `COP0.Status` value after boot: `CU0 | CU1 | CU2 | EDI | EIE | IM_INT0 | IM_INT1 | IE`
/// (`BEV = DEV = EXL = ERL = 0`) so `EI`/`DI` and INTC/DMAC handlers work immediately.
pub const EE_BOOT_STATUS: u32 = 0x7003_0C01;
/// EE `COP0.Status` while running user INTC/DMAC handlers: `EXL = 0, IE = 0, EIE = 0`
/// so negative syscalls inside handlers can safely use `COP0.EPC` and `ERET` without
/// allowing nested hardware interrupts.
const EE_IRQ_HANDLER_STATUS: u32 = 0x7002_0C00;

// Offsets inside `EE_KERNEL_DATA_ADDR` (`0x8001_1000`).
pub(crate) const DATA_SAVED_USER_SP: i16 = 0x00;
pub(crate) const DATA_NEG_SAVED_RA: i16 = 0x04;
pub(crate) const DATA_MAIN_STACK_BASE: i16 = 0x08;
pub(crate) const DATA_HEAP_END: i16 = 0x0C;
const DATA_GS_IMR_LO: i16 = 0x10;
const DATA_GS_IMR_HI: i16 = 0x14;
const DATA_VSYNC_FLAG_PTR: i16 = 0x18;
const DATA_VSYNC_CSR_PTR: i16 = 0x1C;
pub(crate) const DATA_BOOT_DONE: i16 = 0x20;
const DATA_SIF_DMA_ID: i16 = 0x24;
const DATA_SIF_LAST_ID: i16 = 0x28;
pub(crate) const DATA_CUR_TID: i16 = 0x2C;
pub(crate) const DATA_NEED_RESCHED: i16 = 0x30;
pub(crate) const DATA_NEXT_HANDLER_ID: i16 = 0x34;
pub(crate) const DATA_IRQ_RESCHED: i16 = 0x38;
pub(crate) const DATA_IRQ_DEPTH: i16 = 0x3C;
pub(crate) const DATA_CONFIG_WORD: i16 = 0x40;
/// Monotonic head index of the EE SIF1 DMA ring queue (`HEAD == TAIL` => empty).
const DATA_SIF_HEAD: i16 = 0x44;
/// Monotonic tail index of the EE SIF1 DMA ring queue.
const DATA_SIF_TAIL: i16 = 0x48;
/// 16-byte-aligned scratch slot preserving full 128-bit `$k1` across `8000_0180h`
/// common exceptions and negative syscalls (`8001_1080h..8001_108Fh`).
const DATA_EXC_TMP_K1: i16 = 0x80;
/// 16-byte-aligned scratch slot preserving full 128-bit `$k1` across `8000_0000h`
/// TLB Refill vector dispatch (`8001_1090h..8001_109Fh`).
const DATA_TLB_TMP_K1: i16 = 0x90;

/// 16-entry table of transfer IDs for each EE SIF1 ring slot (`8001_1200h..8001_123Fh`).
const EE_SIF_SLOT_IDS_ADDR: u32 = 0x8001_1200;
/// 16-entry `SetVTLBRefillHandler` (`0Dh`) vector table (`8003_4E00h..8003_4E3Fh`,
/// inside the `8003_4000h..8003_583Fh` handler region zeroed by both `reset_tables`
/// and `overlay_ee_kernel`).
pub const EE_VTLB_TABLE_ADDR: u32 = 0x8003_4E00;
/// 16-entry `SetVCommonHandler` (`0Eh`) vector table (`8003_4E40h..8003_4E7Fh`).
pub const EE_VCOMMON_TABLE_ADDR: u32 = 0x8003_4E40;
/// 16-entry `SetVInterruptHandler` (`0Fh`) vector table (`8003_4E80h..8003_4EBFh`).
pub const EE_VINT_TABLE_ADDR: u32 = 0x8003_4E80;
/// Number of `ExcCode` slots in `0Dh`/`0Eh`/`0Fh` exception vector tables (`0..15`).
const EE_VEC_TABLE_LEN: u32 = 16;

/// Maps a KSEG0 kernel RAM address (`800x_xxxxh`) to its uncached KSEG1 alias
/// (`A00x_xxxxh`) so kernel stacks, register save frames, and tables never
/// evict user-RAM D-cache lines during syscalls or interrupts.
const fn kseg1(kseg0: u32) -> u32 {
    0xA000_0000 | (kseg0 & 0x1FFF_FFFF)
}

const EE_SYSCALL_TABLE_UC: u32 = kseg1(EE_SYSCALL_TABLE_ADDR);
const EE_KERNEL_DATA_UC: u32 = kseg1(EE_KERNEL_DATA_ADDR);
const EE_SIF_SREG_UC: u32 = kseg1(EE_SIF_SREG_ADDR);
const EE_SYSCALL_FRAME_UC: u32 = kseg1(EE_SYSCALL_FRAME_ADDR);
const EE_IRQ_FRAME_UC: u32 = kseg1(EE_IRQ_FRAME_ADDR);
const EE_IRQ_STACK_TOP_UC: u32 = kseg1(EE_IRQ_STACK_TOP);
const EE_KERNEL_STACK_TOP_UC: u32 = kseg1(EE_KERNEL_STACK_TOP);
const EE_SIF_SLOT_IDS_UC: u32 = kseg1(EE_SIF_SLOT_IDS_ADDR);
const EE_VTLB_TABLE_UC: u32 = kseg1(EE_VTLB_TABLE_ADDR);
const EE_VCOMMON_TABLE_UC: u32 = kseg1(EE_VCOMMON_TABLE_ADDR);
const EE_VINT_TABLE_UC: u32 = kseg1(EE_VINT_TABLE_ADDR);
const EE_TCB_TABLE_UC: u32 = kseg1(EE_TCB_TABLE_ADDR);
const EE_INTC_HEADS_UC: u32 = kseg1(EE_INTC_HEADS_ADDR);
const EE_INTC_NODES_UC: u32 = kseg1(EE_INTC_NODES_ADDR);
const EE_DMAC_HEADS_UC: u32 = kseg1(EE_DMAC_HEADS_ADDR);
const EE_DMAC_NODES_UC: u32 = kseg1(EE_DMAC_NODES_ADDR);
const EE_ALARM_TABLE_UC: u32 = kseg1(EE_ALARM_TABLE_ADDR);

// Offsets inside each 32-byte EE kernel Timer 3 alarm slot (`EE_ALARM_TABLE_ADDR + id * 32`).
const ALARM_ACTIVE: i16 = 0x00;
const ALARM_TARGET: i16 = 0x04;
const ALARM_CB: i16 = 0x08;
const ALARM_ARG: i16 = 0x0C;
const ALARM_TIME: i16 = 0x10;
const ALARM_GP: i16 = 0x14;
/// Number of 4 KB chain slots in the EE SIF1 ring buffer (power of two).
const EE_SIF_RING_SLOTS: u32 = 16;
const EE_SIF_RING_MASK: u32 = EE_SIF_RING_SLOTS - 1;

/// Physical base address of the 16-slot (64 KB) EE SIF1 source-chain ring
/// buffer in EE kernel RAM (`0004_0000h..0004_FFFFh`), used by syscall `77h`.
pub const EE_SIF_CHAIN_PHYS: u32 = 0x0004_0000;
/// KSEG1 uncached virtual base of the EE SIF1 source-chain ring buffer so DMAC
/// ch 6 always observes freshly written chain tags even with D-cache on.
const EE_SIF_CHAIN_ADDR: u32 = 0xA000_0000 | EE_SIF_CHAIN_PHYS;

/// EE kernel scratch base for `LoadExecPS2` (`06h`) and `rom0:OSDSYS`
/// (`8003_8000h..8003_BFFFh`), well clear of the game-patch regions
/// `8007_6000h..8007_FFFFh` and `8008_1FC0h..8008_2FFFh`.
const EE_LOADEXEC_SCRATCH_PHYS: u32 = 0x0003_8000;
const SCRATCH_PATH_UC: u32 = 0xA000_0000 | EE_LOADEXEC_SCRATCH_PHYS;
const SCRATCH_PKT_TX_PHYS: u32 = EE_LOADEXEC_SCRATCH_PHYS + 0x100;
const SCRATCH_PKT_TX_UC: u32 = 0xA000_0000 | SCRATCH_PKT_TX_PHYS;
const SCRATCH_SDD_UC: u32 = 0xA000_0000 | (EE_LOADEXEC_SCRATCH_PHYS + 0x180);
const SCRATCH_PAYLOAD_PHYS: u32 = EE_LOADEXEC_SCRATCH_PHYS + 0x200;
const SCRATCH_PAYLOAD_UC: u32 = 0xA000_0000 | SCRATCH_PAYLOAD_PHYS;
const SCRATCH_REPLY_PHYS: u32 = EE_LOADEXEC_SCRATCH_PHYS + 0x400;
const SCRATCH_REPLY_UC: u32 = 0xA000_0000 | SCRATCH_REPLY_PHYS;
const SCRATCH_ARGV_PTR_UC: u32 = 0xA000_0000 | (EE_LOADEXEC_SCRATCH_PHYS + 0x600);
const SCRATCH_SIF0_RECV_PHYS: u32 = EE_LOADEXEC_SCRATCH_PHYS + 0x800;
const SCRATCH_SIF0_RECV_UC: u32 = 0xA000_0000 | SCRATCH_SIF0_RECV_PHYS;
const SCRATCH_SYSCNF_PHYS: u32 = EE_LOADEXEC_SCRATCH_PHYS + 0x1000;
const SCRATCH_SYSCNF_UC: u32 = 0xA000_0000 | SCRATCH_SYSCNF_PHYS;
const SCRATCH_ARGV_TMP_K0: u32 = EE_KERNEL_BASE | (EE_LOADEXEC_SCRATCH_PHYS + 0x2000);

/// Top reserved user RAM area (`01FF_F000h..01FF_FFFFh`, 4 KB) above the
/// `01FF_F000h` stack top reserved by `SetupThread` (`3Ch`) where `LoadExecPS2`
/// stages `(argc, argv)` so neither loading a new ELF nor the main thread's
/// stack can overwrite its arguments.
const EE_ARGV_STAGE_USER: u32 = 0x01FF_F000;
const EE_ARGV_STAGE_K0: u32 = EE_KERNEL_BASE | EE_ARGV_STAGE_USER;
const EE_ARGV_STAGE_MAX: u32 = 0x1000;
const EE_DEFAULT_MAIN_SP: u32 = 0x01FF_0000;

// EE hardware register addresses (KSEG1 uncached; `ps2tek`, "I/O Maps").
const EE_T3_COUNT: u32 = 0xB000_1800;
const EE_T3_MODE: u32 = 0xB000_1810;
const EE_T3_COMP: u32 = 0xB000_1820;
const EE_D_CTRL: u32 = 0xB000_E000;
const EE_D_STAT: u32 = 0xB000_E010;
const EE_D_ENABLER: u32 = 0xB000_F520;
const EE_D_ENABLEW: u32 = 0xB000_F590;
const EE_D5_CHCR: u32 = 0xB000_C000;
const EE_D5_QWC: u32 = 0xB000_C020;
const EE_D6_CHCR: u32 = 0xB000_C400;
const EE_D6_QWC: u32 = 0xB000_C420;
const EE_D6_TADR: u32 = 0xB000_C430;
const EE_INTC_STAT: u32 = 0xB000_F000;
const EE_INTC_MASK: u32 = 0xB000_F010;
const EE_SIF_MSCOM: u32 = 0xB000_F200;
const EE_SIF_SMCOM: u32 = 0xB000_F210;
const EE_SIF_MSFLG: u32 = 0xB000_F220;
pub(crate) const EE_SIF_SMFLG: u32 = 0xB000_F230;
const EE_GS_SMODE1: u32 = 0xB200_0010;
const EE_GS_SMODE2: u32 = 0xB200_0020;
const EE_GS_SRFSH: u32 = 0xB200_0030;
const EE_GS_SYNCH1: u32 = 0xB200_0040;
const EE_GS_SYNCH2: u32 = 0xB200_0050;
const EE_GS_SYNCV: u32 = 0xB200_0060;
const EE_GS_CSR: u32 = 0xB200_1000;
const EE_GS_IMR: u32 = 0xB200_1010;

/// NTSC GS PCRTC timing register values written by `SetGsCrt` (`02h`,
/// `display_mode = 2`), observed at the GS privileged I/O boundary on
/// Devil May Cry, Prince of Persia, and Crazy Taxi. Individual bit layouts
/// of `SMODE1`, `SRFSH`, `SYNCH1`, `SYNCH2`, and `SYNCV` remain not known
/// (`docs/hw/gs.md`).
const GS_NTSC_SMODE1_RESET: u64 = 0x0000_0007_4083_4504;
const GS_NTSC_SMODE1_RUN: u64 = 0x0000_0007_4081_4504;
const GS_NTSC_SYNCH1: u64 = 0x0007_F5B6_1F06_F040;
const GS_NTSC_SYNCH2: u64 = 0x0000_0000_0033_A4D8;
const GS_NTSC_SYNCV: u64 = 0x00C7_8006_01A0_1801;
const GS_NTSC_SRFSH: u64 = 0x0000_0000_0000_0008;
/// Boot default `GS_IMR` value (all GS interrupts masked; observed at boot boundary).
const GS_IMR_BOOT_DEFAULT: u16 = 0xFF00;

/// Main RAM size in bytes returned by syscall `7Fh` (32 MB; `ps2tek`, "Memory Map").
pub const EE_MAIN_RAM_SIZE: u32 = 0x0200_0000;

/// TLB index where EE boot places the 16 KB Scratchpad mapping (`7000_0000h`).
pub const EE_BOOT_TLB_SCRATCHPAD_INDEX: u32 = 0;
/// Starting TLB index for the 13 non-scratchpad boot windows (`34..=46`),
/// beginning with 32 MB cached main RAM (`0000_0000h..01FF_FFFFh`).
///
/// Indices `1..=33` remain at unreachable reset `kseg0` VPN2s so sequential
/// `InitTLB` shutdown writes (`SYSCALL 56h(0, ...)`, `56h(1, 0x6000,
/// 0xFFFF8000, 0x1e1f, 0x1f1f)`, and higher indices) never unmap cached user
/// RAM while executing from `0010_xxxx` (`ps2autotests` shutdown observation).
pub const EE_BOOT_TLB_CACHED_RAM_INDEX: u32 = 34;
/// Initial `COP0.Wired` value after EE boot (`< 48`, leaving index `47` as the
/// random slot while protecting indices `0..=46`).
pub const EE_BOOT_TLB_WIRED: u32 = 47;

const MASK_16KB: u32 = 0x003;
const MASK_1MB: u32 = 0x0FF;
const MASK_4MB: u32 = 0x3FF;
const MASK_16MB: u32 = 0xFFF;
const CACHE_UNCACHED: u32 = 2;
const CACHE_CACHED: u32 = 3;
const CACHE_UCA: u32 = 7;

/// Initial EE boot TLB entries `(index, mask12, vpn2_addr, lo0, lo1)` installed
/// at boot (`ps2tek`, "Memory Map", "EE COP0 Memory Management"; `ps2autotests`
/// shutdown `InitTLB` index-0 and index-1 `SYSCALL 56h` observation).
pub const EE_BOOT_TLB_ENTRIES: [(u32, u32, u32, u32, u32); 14] = [
    // 0: 16 KB scratchpad RAM (7000_0000h..7000_3FFFh, EntryLo0.S = 1)
    (
        EE_BOOT_TLB_SCRATCHPAD_INDEX,
        MASK_16KB,
        0x7000_0000,
        (1u32 << 31) | entry_lo(0x0000_0000, CACHE_UNCACHED, true, true, true),
        entry_lo(0x0000_0000, CACHE_UNCACHED, false, false, true),
    ),
    // 34: 32 MB cached main RAM (0000_0000h..01FF_FFFFh)
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX,
        MASK_16MB,
        0x0000_0000,
        entry_lo(0x0000_0000, CACHE_CACHED, true, true, true),
        entry_lo(0x0100_0000, CACHE_CACHED, true, true, true),
    ),
    // 35: 32 MB uncached main RAM (2000_0000h..21FF_FFFFh)
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 1,
        MASK_16MB,
        0x2000_0000,
        entry_lo(0x0000_0000, CACHE_UNCACHED, true, true, true),
        entry_lo(0x0100_0000, CACHE_UNCACHED, true, true, true),
    ),
    // 36..=42: 31 MB uncached accelerated main RAM (3010_0000h..31FF_FFFFh)
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 2,
        MASK_1MB,
        0x3000_0000,
        entry_lo(0x0000_0000, CACHE_UCA, false, false, true),
        entry_lo(0x0010_0000, CACHE_UCA, true, true, true),
    ),
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 3,
        MASK_1MB,
        0x3020_0000,
        entry_lo(0x0020_0000, CACHE_UCA, true, true, true),
        entry_lo(0x0030_0000, CACHE_UCA, true, true, true),
    ),
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 4,
        MASK_1MB,
        0x3040_0000,
        entry_lo(0x0040_0000, CACHE_UCA, true, true, true),
        entry_lo(0x0050_0000, CACHE_UCA, true, true, true),
    ),
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 5,
        MASK_1MB,
        0x3060_0000,
        entry_lo(0x0060_0000, CACHE_UCA, true, true, true),
        entry_lo(0x0070_0000, CACHE_UCA, true, true, true),
    ),
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 6,
        MASK_4MB,
        0x3080_0000,
        entry_lo(0x0080_0000, CACHE_UCA, true, true, true),
        entry_lo(0x00C0_0000, CACHE_UCA, true, true, true),
    ),
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 7,
        MASK_4MB,
        0x3100_0000,
        entry_lo(0x0100_0000, CACHE_UCA, true, true, true),
        entry_lo(0x0140_0000, CACHE_UCA, true, true, true),
    ),
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 8,
        MASK_4MB,
        0x3180_0000,
        entry_lo(0x0180_0000, CACHE_UCA, true, true, true),
        entry_lo(0x01C0_0000, CACHE_UCA, true, true, true),
    ),
    // 43: I/O + VU0/VU1 (1000_0000h..11FF_FFFFh)
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 9,
        MASK_16MB,
        0x1000_0000,
        entry_lo(0x1000_0000, CACHE_UNCACHED, true, true, true),
        entry_lo(0x1100_0000, CACHE_UNCACHED, true, true, true),
    ),
    // 44: GS privileged registers (1200_0000h..13FF_FFFFh)
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 10,
        MASK_16MB,
        0x1200_0000,
        entry_lo(0x1200_0000, CACHE_UNCACHED, true, true, true),
        entry_lo(0x1300_0000, CACHE_UNCACHED, true, true, true),
    ),
    // 45: IOP RAM (1C00_0000h..1DFF_FFFFh)
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 11,
        MASK_16MB,
        0x1C00_0000,
        entry_lo(0x1C00_0000, CACHE_UNCACHED, true, true, true),
        entry_lo(0x1D00_0000, CACHE_UNCACHED, true, true, true),
    ),
    // 46: BIOS ROM window (1E00_0000h..1FFF_FFFFh)
    (
        EE_BOOT_TLB_CACHED_RAM_INDEX + 12,
        MASK_16MB,
        0x1E00_0000,
        entry_lo(0x1E00_0000, CACHE_UNCACHED, true, true, true),
        entry_lo(0x1F00_0000, CACHE_UNCACHED, true, true, true),
    ),
];

/// Assembled EE kernel image plus resolved runtime entry addresses.
#[derive(Clone, Debug)]
pub struct EeKernelBuild {
    /// Raw bytes loaded at physical `0000_0000h` (KSEG0 `8000_0000h`).
    pub image: Vec<u8>,
    /// Pre-populated 256-entry syscall table (KSEG0 addresses) for `0x8001_0000`.
    pub syscall_table: [u32; EE_SYSCALL_TABLE_LEN],
    /// KSEG0 address immediately after EE/IOP SIF sync, `DATA_BOOT_DONE = 1`,
    /// and `EE_BOOT_STATUS` setup, right before entering `rom0:OSDSYS`.
    pub boot_ready_addr: u32,
    /// KSEG0 address of the minimal launcher wait loop (`rom0:OSDSYS` role).
    pub launcher_wait_addr: u32,
}

/// Emits COP0 `MTC0` + `TLBWI` for one paired TLB entry (MIPS R4000 Ch. 4;
/// `ps2tek`, "EE COP0 Memory Management").
#[allow(clippy::too_many_arguments)]
fn emit_tlb_entry(a: &mut Assembler, index: u32, mask12: u32, vpn2_addr: u32, lo0: u32, lo1: u32) {
    a.li32(reg::T0, index);
    a.mtc0(reg::T0, cop0::INDEX);
    a.li32(reg::T0, mask12 << 13);
    a.mtc0(reg::T0, cop0::PAGE_MASK);
    a.li32(reg::T0, vpn2_addr & 0xFFFF_E000);
    a.mtc0(reg::T0, cop0::ENTRY_HI);
    a.li32(reg::T0, lo0);
    a.mtc0(reg::T0, cop0::ENTRY_LO0);
    a.li32(reg::T0, lo1);
    a.mtc0(reg::T0, cop0::ENTRY_LO1);
    a.sync();
    a.tlbwi();
}

const fn entry_lo(paddr: u32, cache: u32, dirty: bool, valid: bool, global: bool) -> u32 {
    (((paddr >> 12) & 0xF_FFFF) << 6)
        | ((cache & 7) << 3)
        | (if dirty { 1 << 2 } else { 0 })
        | (if valid { 1 << 1 } else { 0 })
        | (if global { 1 } else { 0 })
}

/// Loads an arbitrary unsigned 64-bit constant into `rt` (clobbering only `rt`).
fn emit_li64(a: &mut Assembler, rt: u8, value: u64) {
    let hi = (value >> 32) as u32;
    let lo = value as u32;
    if hi == 0 {
        if (lo & 0x8000_0000) == 0 {
            a.li32(rt, lo);
        } else {
            a.ori(rt, reg::ZERO, (lo >> 16) as u16);
            a.dsll(rt, rt, 16);
            if (lo as u16) != 0 {
                a.ori(rt, rt, lo as u16);
            }
        }
        return;
    }
    if (hi & 0xFFFF_0000) == 0 {
        a.ori(rt, reg::ZERO, hi as u16);
    } else {
        a.lui(rt, (hi >> 16) as u16);
        if (hi as u16) != 0 {
            a.ori(rt, rt, hi as u16);
        }
    }
    a.dsll(rt, rt, 16);
    if ((lo >> 16) as u16) != 0 {
        a.ori(rt, rt, (lo >> 16) as u16);
    }
    a.dsll(rt, rt, 16);
    if (lo as u16) != 0 {
        a.ori(rt, rt, lo as u16);
    }
}

/// Assembles the 8-byte `EENULL` idle thread stub (`beq $zero, $zero, -1; nop`)
/// placed at `8008_1FC0h` (`ps2tek`, "BIOS Boot Process").
#[must_use]
pub fn assemble_ee_null() -> Vec<u8> {
    let mut a = Assembler::new(EE_KERNEL_BASE | EE_NULL_PHYS);
    let spin = a.here();
    a.beq(reg::ZERO, reg::ZERO, spin);
    a.nop();
    a.finish()
}

/// Assembles the Emotion Engine kernel image (`8000_0000h`..) and its initial
/// 256-entry syscall pointer table (`8001_0000h`).
#[must_use]
pub fn build_ee_kernel() -> EeKernelBuild {
    let mut a = Assembler::new(EE_KERNEL_BASE);

    let lbl_common_exc = a.new_label();
    let lbl_interrupt = a.new_label();
    let lbl_entry = a.new_label();
    let lbl_boot_ready = a.new_label();
    let lbl_osdsys = a.new_label();
    let lbl_launcher_wait = a.new_label();
    let lbl_save_context_body = a.new_label();
    let lbl_restore_context_eret = a.new_label();

    // Stage 1 syscall handlers (identified by hex `$v1` number from `ps2tek`, "BIOS EE Syscalls").
    let lbl_unimpl = a.new_label();
    let lbl_sys_01 = a.new_label();
    let lbl_sys_02 = a.new_label();
    let lbl_sys_04 = a.new_label();
    let lbl_sys_06 = a.new_label();
    let lbl_sys_07 = a.new_label();
    let lbl_sys_0d = a.new_label();
    let lbl_sys_0e = a.new_label();
    let lbl_sys_0f = a.new_label();
    let lbl_sys_14 = a.new_label();
    let lbl_sys_15 = a.new_label();
    let lbl_sys_16 = a.new_label();
    let lbl_sys_17 = a.new_label();
    let lbl_sys_18 = a.new_label();
    let lbl_sys_19 = a.new_label();
    let sub_alarm_rearm = a.new_label();
    let lbl_sys_4a = a.new_label();
    let lbl_sys_4b = a.new_label();
    let lbl_sys_64 = a.new_label();
    let lbl_sys_6b = a.new_label();
    let lbl_sys_70 = a.new_label();
    let lbl_sys_71 = a.new_label();
    let lbl_sys_73 = a.new_label();
    let lbl_sys_74 = a.new_label();
    let lbl_sys_76 = a.new_label();
    let lbl_sys_77 = a.new_label();
    let sub_sif1_pump = a.new_label();
    let lbl_sys_78 = a.new_label();
    let lbl_sys_79 = a.new_label();
    let lbl_sys_7a = a.new_label();
    let lbl_sys_7b = a.new_label();
    let lbl_sys_7c = a.new_label();
    let lbl_sys_7f = a.new_label();

    // Stage 3 syscall & scheduler labels (`10h..13h`, `20h..26h`, `29h..3Ah`,
    // `3Ch..3Eh`, `40h..46h`).
    let s3 = alloc_stage3_labels(&mut a);

    // ------------------------------------------------------------------------
    // Normal EE exception vectors (`ps2tek`, "EE COP0 Exception Handling").
    // ------------------------------------------------------------------------

    // 8000_0000h: Level-1 TLB Refill
    // Dispatch any handler registered via `SetVTLBRefillHandler` (`0Dh`) for
    // `ExcCode = (COP0.Cause >> 2) & 0x1F` (`0..15`) while preserving full
    // 128-bit `$k1` and all other user GPRs (clobbering only `$k0`). When no
    // handler is registered, restore `$k1` and halt cleanly so `COP0.EPC`,
    // `Cause`, and `BadVAddr` remain intact.
    let lbl_tlb_unhandled = a.new_label();
    a.li32(reg::K0, EE_KERNEL_DATA_UC);
    a.sq(reg::K1, reg::K0, DATA_TLB_TMP_K1);
    a.mfc0(reg::K0, cop0::CAUSE);
    a.srl(reg::K0, reg::K0, 2);
    a.andi(reg::K0, reg::K0, 0x1F);
    a.sltiu(reg::K1, reg::K0, EE_VEC_TABLE_LEN as i16);
    a.beq(reg::K1, reg::ZERO, lbl_tlb_unhandled);
    a.nop();
    a.sll(reg::K0, reg::K0, 2);
    a.li32(reg::K1, EE_VTLB_TABLE_UC);
    a.addu(reg::K1, reg::K1, reg::K0);
    a.lw(reg::K0, reg::K1, 0);
    a.beq(reg::K0, reg::ZERO, lbl_tlb_unhandled);
    a.nop();
    a.li32(reg::K1, EE_KERNEL_DATA_UC);
    a.lq(reg::K1, reg::K1, DATA_TLB_TMP_K1);
    a.jr(reg::K0);
    a.nop();
    a.bind(lbl_tlb_unhandled);
    a.li32(reg::K0, EE_KERNEL_DATA_UC);
    a.lq(reg::K1, reg::K0, DATA_TLB_TMP_K1);
    let lbl_tlb_halt = a.here();
    a.beq(reg::ZERO, reg::ZERO, lbl_tlb_halt);
    a.nop();

    // 8000_0080h: Level-2 Performance Counter
    a.pad_to_offset(0x0080);
    a.eret();
    a.nop();

    // 8000_0100h: Level-2 Debug
    a.pad_to_offset(0x0100);
    a.eret();
    a.nop();

    // 8000_0180h: Level-1 Common Exceptions (including SYSCALL, ExcCode = 08h)
    a.pad_to_offset(0x0180);
    a.j(lbl_common_exc);
    a.nop();

    // 8000_0200h: Level-1 Interrupts (INT0 INTC, INT1 DMAC, INT5 COP0 timer)
    a.pad_to_offset(0x0200);
    a.j(lbl_interrupt);
    a.nop();

    // ------------------------------------------------------------------------
    // 8000_1000h: EE kernel boot entry (`ps2tek`, "BIOS Boot Process").
    // ------------------------------------------------------------------------
    a.pad_to_offset(0x1000);
    a.bind(lbl_entry);

    // Clear BEV/DEV/EXL/ERL and keep interrupts masked during early boot init.
    a.li32(reg::T0, 0x7002_0000);
    a.mtc0(reg::T0, cop0::STATUS);
    a.sync();

    // Clear all 48 TLB slots to unreachable `kseg0` VPN2s so soft-reset boots
    // never inherit stale mappings in reserved indices `1..=33` or `47`, then
    // install `EE_BOOT_TLB_ENTRIES` (`0` = Scratchpad, `34..=46` = main RAM /
    // I/O / GS / IOP / ROM, `COP0.Wired = 47`). Exact 48-entry retail boot TLB
    // layout remains not known (`docs/hw/bios.md`).
    a.mtc0(reg::ZERO, cop0::PAGE_MASK);
    a.mtc0(reg::ZERO, cop0::ENTRY_LO0);
    a.mtc0(reg::ZERO, cop0::ENTRY_LO1);
    a.mov(reg::T0, reg::ZERO);
    a.li32(reg::T1, 0x8000_0000);
    a.addiu(reg::T2, reg::ZERO, 48);
    let clear_tlb = a.here();
    a.mtc0(reg::T0, cop0::INDEX);
    a.mtc0(reg::T1, cop0::ENTRY_HI);
    a.sync();
    a.tlbwi();
    a.addiu(reg::T0, reg::T0, 1);
    a.addiu(reg::T1, reg::T1, 0x2000);
    a.bne(reg::T0, reg::T2, clear_tlb);
    a.nop();

    for &(idx, mask, vpn2, lo0, lo1) in &EE_BOOT_TLB_ENTRIES {
        emit_tlb_entry(&mut a, idx, mask, vpn2, lo0, lo1);
    }
    a.li32(reg::T0, EE_BOOT_TLB_WIRED);
    a.mtc0(reg::T0, cop0::WIRED);

    // Install idle thread stub (`EENULL`: `beq $zero, $zero, -1; nop`) at
    // `8008_1FC0h` (`ps2tek`, "BIOS Boot Process") via uncached KSEG1 so
    // I-cache fetches see the stub directly in RAM without a D-cache flush.
    let null_stub = assemble_ee_null();
    let null_w0 = u32::from_le_bytes([null_stub[0], null_stub[1], null_stub[2], null_stub[3]]);
    let null_w1 = u32::from_le_bytes([null_stub[4], null_stub[5], null_stub[6], null_stub[7]]);
    a.li32(reg::T0, kseg1(EE_KERNEL_BASE | EE_NULL_PHYS));
    a.li32(reg::T1, null_w0);
    a.sw(reg::T1, reg::T0, 0);
    if null_w1 == 0 {
        a.sw(reg::ZERO, reg::T0, 4);
    } else {
        a.li32(reg::T1, null_w1);
        a.sw(reg::T1, reg::T0, 4);
    }

    // Initialize kernel scalar data block (`EE_KERNEL_DATA_ADDR`).
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.sw(reg::ZERO, reg::T0, DATA_SAVED_USER_SP);
    a.sw(reg::ZERO, reg::T0, DATA_NEG_SAVED_RA);
    a.li32(reg::T1, 0x01FF_0000);
    a.sw(reg::T1, reg::T0, DATA_MAIN_STACK_BASE);
    a.sw(reg::T1, reg::T0, DATA_HEAP_END);
    a.ori(reg::T1, reg::ZERO, GS_IMR_BOOT_DEFAULT);
    a.sw(reg::T1, reg::T0, DATA_GS_IMR_LO);
    a.sw(reg::ZERO, reg::T0, DATA_GS_IMR_HI);
    a.li32(reg::T2, EE_GS_IMR);
    a.sd(reg::T1, reg::T2, 0);
    a.sw(reg::ZERO, reg::T0, DATA_VSYNC_FLAG_PTR);
    a.sw(reg::ZERO, reg::T0, DATA_VSYNC_CSR_PTR);
    a.sw(reg::ZERO, reg::T0, DATA_BOOT_DONE);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_SIF_DMA_ID);
    a.sw(reg::ZERO, reg::T0, DATA_SIF_LAST_ID);
    a.sw(reg::ZERO, reg::T0, DATA_SIF_HEAD);
    a.sw(reg::ZERO, reg::T0, DATA_SIF_TAIL);
    a.sw(reg::T1, reg::T0, DATA_CUR_TID); // main thread tid = 1
    a.sw(reg::ZERO, reg::T0, DATA_NEED_RESCHED);
    a.sw(reg::T1, reg::T0, DATA_NEXT_HANDLER_ID); // handler IDs start at 1
    a.sw(reg::ZERO, reg::T0, DATA_IRQ_RESCHED);
    a.sw(reg::ZERO, reg::T0, DATA_IRQ_DEPTH);
    a.sw(reg::ZERO, reg::T0, DATA_CONFIG_WORD);

    // Initialize Stage 3 TCB, ready-queue, semaphore, handler, and SIF SREG tables.
    emit_stage3_boot_init(&mut a, s3.reset_tables);

    // Enable EE DMAC master bit (`D_CTRL.DMAE = 1`) so SIF0/SIF1 transfers work
    // immediately after boot (`ps2tek`, "DMAC I/O"), and unmask `INTC_MASK` bit 12
    // (`Timer3`, kernel alarm timer; write-1-to-toggle).
    a.li32(reg::T0, EE_D_CTRL);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, 0);
    let t3_mask_set = a.new_label();
    a.li32(reg::T0, EE_INTC_MASK);
    a.lw(reg::T1, reg::T0, 0);
    a.andi(reg::T2, reg::T1, 1 << 12);
    a.bne(reg::T2, reg::ZERO, t3_mask_set);
    a.nop();
    a.addiu(reg::T2, reg::ZERO, 1 << 12);
    a.sw(reg::T2, reg::T0, 0);
    a.bind(t3_mask_set);

    // Start EE Timer 3 (`T3_COUNT = 0`, `T3_MODE = 0x0083`: HBLANK clock + CUE)
    // as the BIOS alarm and H-blank timebase (`ps2tek`, "EE Timers").
    a.li32(reg::T0, EE_T3_COUNT);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, EE_T3_MODE);
    a.addiu(reg::T1, reg::ZERO, 0x0083);
    a.sw(reg::T1, reg::T0, 0);

    // Populate the 256-entry syscall table at `EE_SYSCALL_TABLE_ADDR` via a
    // subroutine emitted once all handler labels are bound.
    let lbl_init_table = a.new_label();
    a.jal(lbl_init_table);
    a.nop();

    // Synchronize with IOP over SIF (`ps2tek`, "SIF Registers", "BIOS IOP EESYNC"):
    // 1. Signal EE SIF DMA/hardware ready (`MSFLG |= 0x10000`).
    a.li32(reg::T0, EE_SIF_MSFLG);
    a.li32(reg::T1, 0x0001_0000);
    a.sw(reg::T1, reg::T0, 0);

    // 2. Poll IOP `SMFLG` until bit `0x40000` (IOP boot complete) is set.
    a.li32(reg::T2, EE_SIF_SMFLG);
    a.li32(reg::T3, 0x0004_0000);
    let wait_iop = a.here();
    a.lw(reg::T4, reg::T2, 0);
    a.and(reg::T4, reg::T4, reg::T3);
    a.beq(reg::T4, reg::ZERO, wait_iop);
    a.nop();

    // 3. Mirror IOP's `SMCOM` receive buffer into software `SREG[0]`
    // (`0x8000_0000`) so `SifGetReg(0x8000_0000)` returns it immediately after
    // boot (matching the real BIOS boundary observation), then signal EE SIFCMD
    // ready (`MSFLG |= 0x20000`) and mark boot complete.
    a.li32(reg::T2, EE_SIF_SMCOM);
    a.lw(reg::T3, reg::T2, 0);
    a.li32(reg::T2, EE_SIF_SREG_UC);
    a.sw(reg::T3, reg::T2, 0);

    a.li32(reg::T1, 0x0002_0000);
    a.sw(reg::T1, reg::T0, 0);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.li32(reg::T1, 1);
    a.sw(reg::T1, reg::T0, DATA_BOOT_DONE);

    // Enable `CU0 | CU1 | CU2 | EDI | EIE | IM_INT0 | IM_INT1 | IE` (`0x7003_0C01`)
    // now that all kernel tables and vectors are ready.
    a.li32(reg::T0, EE_BOOT_STATUS);
    a.mtc0(reg::T0, cop0::STATUS);
    a.sync();

    // Boot-ready handoff point (ELF sideloaders stop here before `rom0:OSDSYS`).
    a.bind(lbl_boot_ready);
    a.j(lbl_osdsys);
    a.nop();

    // Minimal ROM launcher idle loop (`rom0:OSDSYS` idle / `SYSCALL 04h` exit target).
    a.bind(lbl_launcher_wait);
    a.beq(reg::ZERO, reg::ZERO, lbl_launcher_wait);
    a.nop();

    // ------------------------------------------------------------------------
    // Full 128-bit context save / restore subroutines shared by `8000_0180h`,
    // `8000_0200h`, and `reschedule_from_frame`.
    // ------------------------------------------------------------------------
    emit_context_switch_helpers(&mut a, lbl_save_context_body, lbl_restore_context_eret);

    // ------------------------------------------------------------------------
    // Common Exception dispatcher (`8000_0180h` target; `ps2tek`, "BIOS EE Syscalls").
    // Preserves full 128-bit `$k1` across positive syscalls, negative syscalls,
    // `SetVCommonHandler` (`0Eh`) dispatch, and default non-SYSCALL returns
    // (observed at the boundary and relied upon by titles such as Quake III).
    // ------------------------------------------------------------------------
    a.bind(lbl_common_exc);
    a.li32(reg::K0, EE_KERNEL_DATA_UC);
    a.sq(reg::K1, reg::K0, DATA_EXC_TMP_K1);
    // Check COP0.Cause.ExcCode == 08h (SYSCALL).
    let not_syscall = a.new_label();
    a.mfc0(reg::K0, cop0::CAUSE);
    a.srl(reg::K0, reg::K0, 2);
    a.andi(reg::K0, reg::K0, 0x1F);
    a.addiu(reg::K1, reg::ZERO, 8);
    a.bne(reg::K0, reg::K1, not_syscall);
    a.nop();

    // Advance COP0.EPC by 4 so ERET returns after `SYSCALL`.
    a.mfc0(reg::K0, cop0::EPC);
    a.addiu(reg::K0, reg::K0, 4);
    a.mtc0(reg::K0, cop0::EPC);

    // Positive vs negative `$v1` dispatch (`ps2tek`, "BIOS EE Syscalls").
    let neg_syscall = a.new_label();
    a.bltz(reg::V1, neg_syscall);
    a.nop();

    // Positive `$v1`: save full 128-bit user context (including `$k1`) into
    // `EE_SYSCALL_FRAME_ADDR`, switch to `EE_KERNEL_STACK_TOP`, dispatch via
    // syscall table, store `$v0` into saved frame, and reschedule if
    // `DATA_NEED_RESCHED != 0`.
    a.li32(reg::K0, EE_KERNEL_DATA_UC);
    a.lq(reg::K1, reg::K0, DATA_EXC_TMP_K1);
    a.li32(reg::K0, EE_SYSCALL_FRAME_UC);
    a.sq(reg::K1, reg::K0, CTX_K1);
    a.sq(reg::RA, reg::K0, CTX_RA);
    a.jal(lbl_save_context_body);
    a.nop();

    a.li32(reg::K0, EE_KERNEL_DATA_UC);
    a.sw(reg::SP, reg::K0, DATA_SAVED_USER_SP);
    a.sw(reg::ZERO, reg::K0, DATA_NEED_RESCHED);
    a.li32(reg::SP, EE_KERNEL_STACK_TOP_UC);

    a.andi(reg::K0, reg::V1, 0xFF);
    a.sll(reg::K0, reg::K0, 2);
    a.li32(reg::K1, EE_SYSCALL_TABLE_UC);
    a.addu(reg::K1, reg::K1, reg::K0);
    a.lw(reg::K0, reg::K1, 0);
    let pos_null_slot = a.new_label();
    let pos_after_call = a.new_label();
    a.beq(reg::K0, reg::ZERO, pos_null_slot);
    a.nop();
    // Run positive syscall handlers in kernel mode with EXL = 0, IE = 0, EIE = 0
    // (0x7002_0C00, matching boundary observations on patched 5Ah/5Bh/83h) so
    // nested negative syscalls inside game-installed handlers update COP0.EPC cleanly.
    a.li32(reg::K1, EE_IRQ_HANDLER_STATUS);
    a.mtc0(reg::K1, cop0::STATUS);
    a.sync();
    a.jalr(reg::RA, reg::K0);
    a.nop();
    a.li32(reg::K1, EE_IRQ_HANDLER_STATUS | 0x0002); // re-assert EXL = 1
    a.mtc0(reg::K1, cop0::STATUS);
    a.sync();
    a.beq(reg::ZERO, reg::ZERO, pos_after_call);
    a.nop();
    a.bind(pos_null_slot);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.bind(pos_after_call);

    a.li32(reg::K0, EE_SYSCALL_FRAME_UC);
    a.sq(reg::V0, reg::K0, CTX_V0);
    a.li32(reg::K1, EE_KERNEL_DATA_UC);
    a.lw(reg::K1, reg::K1, DATA_NEED_RESCHED);
    a.bne(reg::K1, reg::ZERO, s3.reschedule_from_frame);
    a.nop();
    a.j(lbl_restore_context_eret);
    a.nop();

    // Negative `$v1`: run on current stack without switching or rescheduling.
    a.bind(neg_syscall);
    a.li32(reg::K0, EE_KERNEL_DATA_UC);
    a.sw(reg::RA, reg::K0, DATA_NEG_SAVED_RA);
    a.subu(reg::K0, reg::ZERO, reg::V1);
    a.andi(reg::K0, reg::K0, 0xFF);
    a.sll(reg::K0, reg::K0, 2);
    a.li32(reg::K1, EE_SYSCALL_TABLE_UC);
    a.addu(reg::K1, reg::K1, reg::K0);
    a.lw(reg::K0, reg::K1, 0);
    let neg_null_slot = a.new_label();
    let neg_after_call = a.new_label();
    a.beq(reg::K0, reg::ZERO, neg_null_slot);
    a.nop();
    a.jalr(reg::RA, reg::K0);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, neg_after_call);
    a.nop();
    a.bind(neg_null_slot);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.bind(neg_after_call);

    a.li32(reg::K0, EE_KERNEL_DATA_UC);
    a.lw(reg::RA, reg::K0, DATA_NEG_SAVED_RA);
    a.lq(reg::K1, reg::K0, DATA_EXC_TMP_K1);
    a.eret();
    a.nop();

    // Non-SYSCALL common exception: dispatch any handler registered via
    // `SetVCommonHandler` (`0Eh`) for `ExcCode` (`$k0`, `0..15`) with `$k1`
    // restored; otherwise advance EPC by 4, restore `$k1`, and return cleanly.
    a.bind(not_syscall);
    let not_syscall_default = a.new_label();
    a.sltiu(reg::K1, reg::K0, EE_VEC_TABLE_LEN as i16);
    a.beq(reg::K1, reg::ZERO, not_syscall_default);
    a.nop();
    a.sll(reg::K0, reg::K0, 2);
    a.li32(reg::K1, EE_VCOMMON_TABLE_UC);
    a.addu(reg::K1, reg::K1, reg::K0);
    a.lw(reg::K0, reg::K1, 0);
    a.beq(reg::K0, reg::ZERO, not_syscall_default);
    a.nop();
    a.li32(reg::K1, EE_KERNEL_DATA_UC);
    a.lq(reg::K1, reg::K1, DATA_EXC_TMP_K1);
    a.jr(reg::K0);
    a.nop();
    a.bind(not_syscall_default);
    a.mfc0(reg::K0, cop0::EPC);
    a.addiu(reg::K0, reg::K0, 4);
    a.mtc0(reg::K0, cop0::EPC);
    a.li32(reg::K0, EE_KERNEL_DATA_UC);
    a.lq(reg::K1, reg::K0, DATA_EXC_TMP_K1);
    a.eret();
    a.nop();

    // ------------------------------------------------------------------------
    // Re-entrant Interrupt dispatcher (`8000_0200h` target):
    // 1. Early `73h` VSync flag/CSR update on `INTC` cause 2 (`VBlankStart`).
    // 2. Save full 128-bit context to `EE_IRQ_FRAME_ADDR` (`8001_1800h`) and
    //    switch `$sp` to `EE_IRQ_STACK_TOP` (`8001_BFF0h`).
    // 3. Clear `COP0.Status.EXL` while keeping `IE = 0, EIE = 0` so negative
    //    syscalls (`-34h`, `-43h`, `-77h`) inside handlers can safely use
    //    `COP0.EPC` and `ERET` back into the handler.
    // 4. Dispatch `INT0` (INTC) and `INT1` (DMAC) registered handler chains.
    // 5. Re-set `EXL = 1`, reschedule if an `i*` syscall woke a higher-priority
    //    thread (or while idling in `EENULL`), otherwise restore and `ERET`.
    // ------------------------------------------------------------------------
    a.bind(lbl_interrupt);
    // Save full 128-bit `$k1` before touching `$k1` in early VSync or context save.
    a.li32(reg::K0, EE_IRQ_FRAME_UC);
    a.sq(reg::K1, reg::K0, CTX_K1);
    let irq_after_vsync = a.new_label();
    // Fast early `73h` VSync pointer update using only `$k0`/`$k1` so `GS_CSR`
    // is captured as early as possible on `VBlankStart` (`ps2tek`, 73h).
    // One-shot: clear both kernel pointers after delivering the VSync flag so
    // callers like `sceGsSyncV` that pass stack-allocated pointers do not get
    // later stack frames overwritten on subsequent VBlanks.
    a.li32(reg::K0, EE_INTC_STAT);
    a.lw(reg::K1, reg::K0, 0);
    a.li32(reg::K0, EE_INTC_MASK);
    a.lw(reg::K0, reg::K0, 0);
    a.and(reg::K1, reg::K1, reg::K0);
    a.andi(reg::K0, reg::K1, 1 << 2);
    a.beq(reg::K0, reg::ZERO, irq_after_vsync);
    a.nop();
    a.li32(reg::K0, EE_KERNEL_DATA_UC);
    a.lw(reg::K1, reg::K0, DATA_VSYNC_FLAG_PTR);
    a.beq(reg::K1, reg::ZERO, irq_after_vsync);
    a.nop();
    a.sw(reg::ZERO, reg::K0, DATA_VSYNC_FLAG_PTR);
    a.addiu(reg::K0, reg::ZERO, 1);
    a.sw(reg::K0, reg::K1, 0);
    a.li32(reg::K0, EE_KERNEL_DATA_UC);
    a.lw(reg::K1, reg::K0, DATA_VSYNC_CSR_PTR);
    a.sw(reg::ZERO, reg::K0, DATA_VSYNC_CSR_PTR);
    a.beq(reg::K1, reg::ZERO, irq_after_vsync);
    a.nop();
    a.li32(reg::K0, EE_GS_CSR);
    a.ld(reg::K0, reg::K0, 0);
    a.sd(reg::K0, reg::K1, 0);
    a.bind(irq_after_vsync);

    // Save full 128-bit context into `EE_IRQ_FRAME_ADDR` (user stack untouched).
    a.li32(reg::K0, EE_IRQ_FRAME_UC);
    a.sq(reg::RA, reg::K0, CTX_RA);
    a.jal(lbl_save_context_body);
    a.nop();

    // Switch to dedicated interrupt stack and mark interrupt depth = 1.
    a.li32(reg::SP, EE_IRQ_STACK_TOP_UC);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_IRQ_DEPTH);
    a.sw(reg::ZERO, reg::T0, DATA_IRQ_RESCHED);

    // Clear `EXL` while keeping `IE = 0` and `EIE = 0` so negative syscalls
    // inside user INTC/DMAC handlers can use `COP0.EPC` and `ERET` cleanly.
    a.li32(reg::T0, EE_IRQ_HANDLER_STATUS);
    a.mtc0(reg::T0, cop0::STATUS);
    a.sync();

    // --- INT0: INTC (`INTC_STAT & INTC_MASK`, bits 0..15) ---
    let int0_done = a.new_label();
    a.li32(reg::T0, EE_INTC_STAT);
    a.lw(reg::S0, reg::T0, 0);
    a.li32(reg::T1, EE_INTC_MASK);
    a.lw(reg::T2, reg::T1, 0);
    a.and(reg::S0, reg::S0, reg::T2);
    a.andi(reg::S0, reg::S0, 0xFFFF);
    a.beq(reg::S0, reg::ZERO, int0_done);
    a.nop();

    a.mov(reg::S1, reg::ZERO); // cause = 0..15
    let int0_loop = a.here();
    let int0_next = a.new_label();
    a.addiu(reg::T0, reg::ZERO, 1);
    a.sllv(reg::T0, reg::T0, reg::S1);
    a.and(reg::T1, reg::S0, reg::T0);
    a.beq(reg::T1, reg::ZERO, int0_next);
    a.nop();
    // W1C acknowledge bit `$s1` in `INTC_STAT`.
    a.li32(reg::T1, EE_INTC_STAT);
    a.sw(reg::T0, reg::T1, 0);
    // Check patched kernel INTC handler slot at `EE_SYSCALL_TABLE_ADDR + (0x120 + cause) * 4`
    // (used by Sony's alarm patch, which calls `SetSyscall(0x12C, handler)` for Timer 3).
    // When `cause == 12` (Timer 3) and no patch is installed at `0x12C`, run our
    // built-in `SetAlarm` (`18h`) / `ReleaseAlarm` (`19h`) dispatcher.
    let int0_no_patch = a.new_label();
    let int0_after_t3_alarm = a.new_label();
    a.addiu(reg::T0, reg::S1, 0x120);
    a.sll(reg::T0, reg::T0, 2);
    a.li32(reg::T1, EE_SYSCALL_TABLE_UC);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::T9, reg::T0, 0);
    a.beq(reg::T9, reg::ZERO, int0_no_patch);
    a.nop();
    a.mov(reg::A0, reg::S1);
    a.mov(reg::A1, reg::ZERO);
    a.mov(reg::A2, reg::T9);
    let int0_patch_gp_ok = a.new_label();
    a.bne(reg::GP, reg::ZERO, int0_patch_gp_ok);
    a.nop();
    a.li32(reg::T0, EE_TCB_TABLE_UC + EE_TCB_SIZE);
    a.lw(reg::GP, reg::T0, TCB_GP);
    a.bind(int0_patch_gp_ok);
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::S0, reg::SP, 16);
    a.sw(reg::S1, reg::SP, 20);
    a.jalr(reg::RA, reg::T9);
    a.nop();
    a.lw(reg::S0, reg::SP, 16);
    a.lw(reg::S1, reg::SP, 20);
    a.addiu(reg::SP, reg::SP, 32);
    a.beq(reg::ZERO, reg::ZERO, int0_after_t3_alarm);
    a.nop();

    a.bind(int0_no_patch);
    a.addiu(reg::T0, reg::ZERO, 12);
    a.bne(reg::S1, reg::T0, int0_after_t3_alarm);
    a.nop();
    // Built-in Timer 3 (`INTC` cause 12) alarm dispatch: acknowledge `T3_MODE` EQUF
    // (`0x0483`), fire every active alarm whose 16-bit target has been reached
    // (`((now - target) & 0xFFFF) < 0x8000`), and reprogram `T3_COMP` via
    // `sub_alarm_rearm`.
    a.li32(reg::T0, EE_T3_MODE);
    a.addiu(reg::T1, reg::ZERO, 0x0483);
    a.sw(reg::T1, reg::T0, 0);
    a.li32(reg::T0, EE_T3_COUNT);
    a.lw(reg::S3, reg::T0, 0);
    a.andi(reg::S3, reg::S3, 0xFFFF); // $s3 = now (16-bit)
    a.mov(reg::S2, reg::ZERO); // $s2 = alarm_id (0..31)
    let t3_alarm_loop = a.here();
    let t3_alarm_next = a.new_label();
    a.sll(reg::T0, reg::S2, 5);
    a.li32(reg::T1, EE_ALARM_TABLE_UC);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::T2, reg::T0, ALARM_ACTIVE);
    a.beq(reg::T2, reg::ZERO, t3_alarm_next);
    a.nop();
    a.lw(reg::T3, reg::T0, ALARM_TARGET);
    a.subu(reg::T4, reg::S3, reg::T3);
    a.andi(reg::T5, reg::T4, 0x8000);
    a.bne(reg::T5, reg::ZERO, t3_alarm_next);
    a.nop();
    // Mark inactive before invoking callback so the callback may call `iSetAlarm`.
    a.sw(reg::ZERO, reg::T0, ALARM_ACTIVE);
    a.lw(reg::T9, reg::T0, ALARM_CB);
    a.lw(reg::A1, reg::T0, ALARM_TIME);
    a.lw(reg::A2, reg::T0, ALARM_ARG);
    a.lw(reg::GP, reg::T0, ALARM_GP);
    a.beq(reg::T9, reg::ZERO, t3_alarm_next);
    a.nop();
    let t3_gp_ok = a.new_label();
    a.bne(reg::GP, reg::ZERO, t3_gp_ok);
    a.nop();
    a.li32(reg::T1, EE_TCB_TABLE_UC + EE_TCB_SIZE);
    a.lw(reg::GP, reg::T1, TCB_GP);
    a.bind(t3_gp_ok);
    a.mov(reg::A0, reg::S2);
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::S0, reg::SP, 16);
    a.sw(reg::S1, reg::SP, 20);
    a.sw(reg::S2, reg::SP, 24);
    a.sw(reg::S3, reg::SP, 28);
    a.jalr(reg::RA, reg::T9);
    a.nop();
    a.lw(reg::S0, reg::SP, 16);
    a.lw(reg::S1, reg::SP, 20);
    a.lw(reg::S2, reg::SP, 24);
    a.lw(reg::S3, reg::SP, 28);
    a.addiu(reg::SP, reg::SP, 32);
    a.bind(t3_alarm_next);
    a.addiu(reg::S2, reg::S2, 1);
    a.addiu(reg::T0, reg::ZERO, EE_ALARM_COUNT as i16);
    a.bne(reg::S2, reg::T0, t3_alarm_loop);
    a.nop();
    a.jal(sub_alarm_rearm);
    a.nop();
    a.bind(int0_after_t3_alarm);
    // Walk handler chain at `EE_INTC_HEADS_ADDR[$s1]`.
    a.sll(reg::T0, reg::S1, 2);
    a.li32(reg::T1, EE_INTC_HEADS_UC);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::S2, reg::T0, 0); // node_idx
    let int0_chain = a.here();
    a.bltz(reg::S2, int0_next);
    a.nop();
    a.sll(reg::T0, reg::S2, 5);
    a.li32(reg::T1, EE_INTC_NODES_UC);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::T1, reg::T0, HNODE_ID);
    a.beq(reg::T1, reg::ZERO, int0_next);
    a.nop();
    a.lw(reg::S3, reg::T0, HNODE_NEXT);
    a.lw(reg::T9, reg::T0, HNODE_HANDLER);
    a.lw(reg::A1, reg::T0, HNODE_ARG);
    a.lw(reg::GP, reg::T0, HNODE_GP);
    let int0_gp_ok = a.new_label();
    a.bne(reg::GP, reg::ZERO, int0_gp_ok);
    a.nop();
    a.li32(reg::T1, EE_TCB_TABLE_UC + EE_TCB_SIZE);
    a.lw(reg::GP, reg::T1, TCB_GP);
    a.bind(int0_gp_ok);
    a.mov(reg::A0, reg::S1); // cause
    a.mov(reg::A2, reg::T9); // handler addr
    // Reserve 0($sp)..12($sp) as the 16-byte MIPS ABI argument save area.
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::S0, reg::SP, 16);
    a.sw(reg::S1, reg::SP, 20);
    a.sw(reg::S2, reg::SP, 24);
    a.sw(reg::S3, reg::SP, 28);
    a.jalr(reg::RA, reg::T9);
    a.nop();
    a.lw(reg::S0, reg::SP, 16);
    a.lw(reg::S1, reg::SP, 20);
    a.lw(reg::S2, reg::SP, 24);
    a.lw(reg::S3, reg::SP, 28);
    a.addiu(reg::SP, reg::SP, 32);
    // Stop chain only on a negative 32-bit int return (`< 0`); returning `0`
    // or positive continues to the next handler (`ps2autotests` `intc_order`).
    a.sll(reg::V0, reg::V0, 0);
    a.bltz(reg::V0, int0_next);
    a.nop();
    a.sll(reg::T0, reg::S2, 5);
    a.li32(reg::T1, EE_INTC_NODES_UC);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::T1, reg::T0, HNODE_ID);
    let int0_use_saved = a.new_label();
    a.beq(reg::T1, reg::ZERO, int0_use_saved);
    a.nop();
    a.lw(reg::S3, reg::T0, HNODE_NEXT);
    a.bind(int0_use_saved);
    a.mov(reg::S2, reg::S3);
    a.beq(reg::ZERO, reg::ZERO, int0_chain);
    a.nop();

    a.bind(int0_next);
    a.addiu(reg::S1, reg::S1, 1);
    a.addiu(reg::T0, reg::ZERO, 16);
    a.bne(reg::S1, reg::T0, int0_loop);
    a.nop();
    a.bind(int0_done);

    // --- INT1: DMAC (`D_STAT` low 16 bits ANDed with high 16 mask bits) ---
    let int1_done = a.new_label();
    a.li32(reg::T0, EE_D_STAT);
    a.lw(reg::T1, reg::T0, 0);
    a.srl(reg::T2, reg::T1, 16);
    a.and(reg::S0, reg::T1, reg::T2);
    a.andi(reg::S0, reg::S0, 0xFFFF);
    a.beq(reg::S0, reg::ZERO, int1_done);
    a.nop();

    a.mov(reg::S1, reg::ZERO); // channel = 0..15
    let int1_loop = a.here();
    let int1_next = a.new_label();
    a.addiu(reg::T0, reg::ZERO, 1);
    a.sllv(reg::T0, reg::T0, reg::S1);
    a.and(reg::T1, reg::S0, reg::T0);
    a.beq(reg::T1, reg::ZERO, int1_next);
    a.nop();
    // W1C acknowledge bit `$s1` in `D_STAT` (high 16 mask bits are 0 -> untouched).
    a.li32(reg::T1, EE_D_STAT);
    a.sw(reg::T0, reg::T1, 0);
    // Walk handler chain at `EE_DMAC_HEADS_ADDR[$s1]`.
    a.sll(reg::T0, reg::S1, 2);
    a.li32(reg::T1, EE_DMAC_HEADS_UC);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::S2, reg::T0, 0); // node_idx
    let int1_chain = a.here();
    a.bltz(reg::S2, int1_next);
    a.nop();
    a.sll(reg::T0, reg::S2, 5);
    a.li32(reg::T1, EE_DMAC_NODES_UC);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::T1, reg::T0, HNODE_ID);
    a.beq(reg::T1, reg::ZERO, int1_next);
    a.nop();
    a.lw(reg::S3, reg::T0, HNODE_NEXT);
    a.lw(reg::T9, reg::T0, HNODE_HANDLER);
    a.lw(reg::A1, reg::T0, HNODE_ARG);
    a.lw(reg::GP, reg::T0, HNODE_GP);
    let int1_gp_ok = a.new_label();
    a.bne(reg::GP, reg::ZERO, int1_gp_ok);
    a.nop();
    a.li32(reg::T1, EE_TCB_TABLE_UC + EE_TCB_SIZE);
    a.lw(reg::GP, reg::T1, TCB_GP);
    a.bind(int1_gp_ok);
    a.mov(reg::A0, reg::S1); // channel
    a.mov(reg::A2, reg::T9); // handler addr
    // Reserve 0($sp)..12($sp) as the 16-byte MIPS ABI argument save area.
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::S0, reg::SP, 16);
    a.sw(reg::S1, reg::SP, 20);
    a.sw(reg::S2, reg::SP, 24);
    a.sw(reg::S3, reg::SP, 28);
    a.jalr(reg::RA, reg::T9);
    a.nop();
    a.lw(reg::S0, reg::SP, 16);
    a.lw(reg::S1, reg::SP, 20);
    a.lw(reg::S2, reg::SP, 24);
    a.lw(reg::S3, reg::SP, 28);
    a.addiu(reg::SP, reg::SP, 32);
    // Stop chain only on a negative 32-bit int return (`< 0`); returning `0`
    // or positive continues to the next handler (`ps2autotests` `dmac_order`).
    a.sll(reg::V0, reg::V0, 0);
    a.bltz(reg::V0, int1_next);
    a.nop();
    a.sll(reg::T0, reg::S2, 5);
    a.li32(reg::T1, EE_DMAC_NODES_UC);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::T1, reg::T0, HNODE_ID);
    let int1_use_saved = a.new_label();
    a.beq(reg::T1, reg::ZERO, int1_use_saved);
    a.nop();
    a.lw(reg::S3, reg::T0, HNODE_NEXT);
    a.bind(int1_use_saved);
    a.mov(reg::S2, reg::S3);
    a.beq(reg::ZERO, reg::ZERO, int1_chain);
    a.nop();

    a.bind(int1_next);
    a.addiu(reg::S1, reg::S1, 1);
    a.addiu(reg::T0, reg::ZERO, 16);
    a.bne(reg::S1, reg::T0, int1_loop);
    a.nop();
    a.bind(int1_done);
    // Advance any queued EE SIF1 DMA chains once DMAC ch 6 finishes.
    a.bal(sub_sif1_pump);
    a.nop();

    // Interrupt epilogue: leave interrupt depth, re-assert `EXL = 1`, check reschedule.
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.sw(reg::ZERO, reg::T0, DATA_IRQ_DEPTH);
    a.li32(reg::T1, EE_IRQ_HANDLER_STATUS | 0x0002); // EXL = 1
    a.mtc0(reg::T1, cop0::STATUS);
    a.sync();

    a.lw(reg::K1, reg::T0, DATA_IRQ_RESCHED);
    a.li32(reg::K0, EE_IRQ_FRAME_UC);
    a.bne(reg::K1, reg::ZERO, s3.reschedule_from_frame);
    a.nop();
    a.j(lbl_restore_context_eret);
    a.nop();

    // ------------------------------------------------------------------------
    // Stage 1 EE syscall handlers (one finding per call, `docs/hw/bios.md`).
    // ------------------------------------------------------------------------

    // Default unimplemented handler: returns -1 (`0xFFFF_FFFF_FFFF_FFFF`).
    a.bind(lbl_unimpl);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscall `01h` (Subsystem reset): resets INTC (always) and EE DMAC when
    // bit 0 of `$a0` is set (`ps2tek`, "BIOS EE Syscalls" 01h).
    // Not known: exact reset register writes for VU/VIF/GIF/IPU bits 1..6.
    a.bind(lbl_sys_01);
    // Clear INTC_MASK bits that are currently set (write-1-to-toggle) and ack INTC_STAT.
    a.li32(reg::T0, EE_INTC_MASK);
    a.lw(reg::T1, reg::T0, 0);
    a.sw(reg::T1, reg::T0, 0);
    a.li32(reg::T0, EE_INTC_STAT);
    a.li32(reg::T1, 0xFFFF_FFFF);
    a.sw(reg::T1, reg::T0, 0);
    let skip_dmac_reset = a.new_label();
    a.andi(reg::T2, reg::A0, 1);
    a.beq(reg::T2, reg::ZERO, skip_dmac_reset);
    a.nop();
    a.li32(reg::T0, EE_D_CTRL);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, EE_D_STAT);
    a.lw(reg::T1, reg::T0, 0);
    a.sw(reg::T1, reg::T0, 0);
    a.bind(skip_dmac_reset);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `02h` (`SetGsCrt($a0 = interlaced, $a1 = display_mode, $a2 = frame)`):
    // Initializes the GS PCRTC registers (`ps2tek`, "BIOS EE Syscalls" 02h,
    // "I/O Maps"). For NTSC (`display_mode == 2`), emits the 7-write (14 x 32-bit)
    // privileged register sequence observed at the boundary on Devil May Cry,
    // Prince of Persia, and Crazy Taxi: `SMODE1` (PLL reset) -> `SYNCH1` ->
    // `SYNCH2` -> `SYNCV` -> `SMODE2` -> `SRFSH` -> `SMODE1` (PLL release).
    // Not known: PAL (`display_mode == 3`) and VESA/DTV `SMODE1`/`SYNCH1`/
    // `SYNCH2`/`SYNCV` values; those modes write `SMODE2` (`INT`/`FFMD`) cleanly.
    a.bind(lbl_sys_02);
    let sys02_non_ntsc = a.new_label();
    let sys02_done = a.new_label();
    a.andi(reg::T0, reg::A0, 1); // INT bit 0
    a.andi(reg::T1, reg::A2, 1);
    a.sll(reg::T1, reg::T1, 1); // FFMD bit 1
    a.or(reg::T0, reg::T0, reg::T1); // SMODE2 value

    a.addiu(reg::T1, reg::ZERO, 2); // display_mode == 2 (NTSC)
    a.bne(reg::A1, reg::T1, sys02_non_ntsc);
    a.nop();

    // 1. SMODE1 (PLL reset asserted)
    emit_li64(&mut a, reg::T1, GS_NTSC_SMODE1_RESET);
    a.li32(reg::T2, EE_GS_SMODE1);
    a.sd(reg::T1, reg::T2, 0);
    // 2. SYNCH1
    emit_li64(&mut a, reg::T1, GS_NTSC_SYNCH1);
    a.li32(reg::T2, EE_GS_SYNCH1);
    a.sd(reg::T1, reg::T2, 0);
    // 3. SYNCH2
    emit_li64(&mut a, reg::T1, GS_NTSC_SYNCH2);
    a.li32(reg::T2, EE_GS_SYNCH2);
    a.sd(reg::T1, reg::T2, 0);
    // 4. SYNCV
    emit_li64(&mut a, reg::T1, GS_NTSC_SYNCV);
    a.li32(reg::T2, EE_GS_SYNCV);
    a.sd(reg::T1, reg::T2, 0);
    // 5. SMODE2 (INT / FFMD)
    a.li32(reg::T2, EE_GS_SMODE2);
    a.sd(reg::T0, reg::T2, 0);
    // 6. SRFSH
    emit_li64(&mut a, reg::T1, GS_NTSC_SRFSH);
    a.li32(reg::T2, EE_GS_SRFSH);
    a.sd(reg::T1, reg::T2, 0);
    // 7. SMODE1 (PLL reset cleared)
    emit_li64(&mut a, reg::T1, GS_NTSC_SMODE1_RUN);
    a.li32(reg::T2, EE_GS_SMODE1);
    a.sd(reg::T1, reg::T2, 0);
    a.beq(reg::ZERO, reg::ZERO, sys02_done);
    a.nop();

    a.bind(sys02_non_ntsc);
    a.li32(reg::T2, EE_GS_SMODE2);
    a.sd(reg::T0, reg::T2, 0);

    a.bind(sys02_done);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `04h` / `7Bh` (Exit to / enter minimal ROM launcher).
    a.bind(lbl_sys_04);
    a.bind(lbl_sys_7b);
    a.j(lbl_launcher_wait);
    a.nop();

    // Syscall `0Dh` (`SetVTLBRefillHandler($a0 = cause, $a1 = handler) -> old_handler`):
    // Installs a raw level-1 TLB Refill vector handler for `ExcCode` (`0..15`),
    // returning the previously registered handler pointer (or `0` if out of range).
    // Observed on `SLUS-20167` (Quake III: Revolution, `a0 = 1..3`, `a1 = 0x002FEB40`).
    a.bind(lbl_sys_0d);
    let s0d_invalid = a.new_label();
    a.sltiu(reg::T0, reg::A0, EE_VEC_TABLE_LEN as i16);
    a.beq(reg::T0, reg::ZERO, s0d_invalid);
    a.nop();
    a.sll(reg::T0, reg::A0, 2);
    a.li32(reg::T1, EE_VTLB_TABLE_UC);
    a.addu(reg::T1, reg::T1, reg::T0);
    a.lw(reg::V0, reg::T1, 0);
    a.sw(reg::A1, reg::T1, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s0d_invalid);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `0Eh` (`SetVCommonHandler($a0 = cause, $a1 = handler) -> old_handler`):
    // Installs a raw level-1 Common Exception vector handler for `ExcCode` (`0..15`),
    // returning the previously registered handler pointer (or `0` if out of range).
    // Observed across 6 retail titles including `SLUS-20167`.
    a.bind(lbl_sys_0e);
    let s0e_invalid = a.new_label();
    a.sltiu(reg::T0, reg::A0, EE_VEC_TABLE_LEN as i16);
    a.beq(reg::T0, reg::ZERO, s0e_invalid);
    a.nop();
    a.sll(reg::T0, reg::A0, 2);
    a.li32(reg::T1, EE_VCOMMON_TABLE_UC);
    a.addu(reg::T1, reg::T1, reg::T0);
    a.lw(reg::V0, reg::T1, 0);
    a.sw(reg::A1, reg::T1, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s0e_invalid);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `0Fh` (`SetVInterruptHandler($a0 = cause, $a1 = handler) -> old_handler`):
    // Stores and returns the previous interrupt vector handler slot (`0..15`).
    // Not known: exact `cause` bit mapping for overriding `INT0`/`INT1`/`INT5`
    // in `8000_0200h`; dispatch remains on the standard INTC/DMAC path until
    // a title or test requires custom `0Fh` vector override.
    a.bind(lbl_sys_0f);
    let s0f_invalid = a.new_label();
    a.sltiu(reg::T0, reg::A0, EE_VEC_TABLE_LEN as i16);
    a.beq(reg::T0, reg::ZERO, s0f_invalid);
    a.nop();
    a.sll(reg::T0, reg::A0, 2);
    a.li32(reg::T1, EE_VINT_TABLE_UC);
    a.addu(reg::T1, reg::T1, reg::T0);
    a.lw(reg::V0, reg::T1, 0);
    a.sw(reg::A1, reg::T1, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s0f_invalid);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `14h` (Enable INTC_MASK bit `$a0`, returning 1 if changed else 0;
    // `ps2tek`, "BIOS EE Syscalls" 14h, "EE Interrupt Controller (INTC)").
    a.bind(lbl_sys_14);
    a.addiu(reg::T0, reg::ZERO, 1);
    a.sllv(reg::T0, reg::T0, reg::A0); // mask bit = 1 << $a0
    a.li32(reg::T1, EE_INTC_MASK);
    a.lw(reg::T2, reg::T1, 0);
    a.and(reg::T3, reg::T2, reg::T0);
    let intc_en_same = a.new_label();
    a.bne(reg::T3, reg::ZERO, intc_en_same);
    a.nop();
    a.sw(reg::T0, reg::T1, 0); // toggle 0 -> 1
    a.addiu(reg::V0, reg::ZERO, 1);
    a.jr(reg::RA);
    a.nop();
    a.bind(intc_en_same);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `15h` (Disable INTC_MASK bit `$a0`, returning 1 if changed else 0;
    // `ps2tek`, "BIOS EE Syscalls" 15h).
    a.bind(lbl_sys_15);
    a.addiu(reg::T0, reg::ZERO, 1);
    a.sllv(reg::T0, reg::T0, reg::A0);
    a.li32(reg::T1, EE_INTC_MASK);
    a.lw(reg::T2, reg::T1, 0);
    a.and(reg::T3, reg::T2, reg::T0);
    let intc_dis_same = a.new_label();
    a.beq(reg::T3, reg::ZERO, intc_dis_same);
    a.nop();
    a.sw(reg::T0, reg::T1, 0); // toggle 1 -> 0
    a.addiu(reg::V0, reg::ZERO, 1);
    a.jr(reg::RA);
    a.nop();
    a.bind(intc_dis_same);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `16h` (Enable D_STAT mask bit `16 + $a0`, returning 1 if changed
    // else 0; `ps2tek`, "BIOS EE Syscalls" 16h, "DMAC Interrupts").
    a.bind(lbl_sys_16);
    a.addiu(reg::T0, reg::A0, 16);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sllv(reg::T0, reg::T1, reg::T0);
    a.li32(reg::T1, EE_D_STAT);
    a.lw(reg::T2, reg::T1, 0);
    a.and(reg::T3, reg::T2, reg::T0);
    let dmac_en_same = a.new_label();
    a.bne(reg::T3, reg::ZERO, dmac_en_same);
    a.nop();
    a.sw(reg::T0, reg::T1, 0);
    a.addiu(reg::V0, reg::ZERO, 1);
    a.jr(reg::RA);
    a.nop();
    a.bind(dmac_en_same);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `17h` (Disable D_STAT mask bit `16 + $a0`, returning 1 if changed
    // else 0; `ps2tek`, "BIOS EE Syscalls" 17h).
    a.bind(lbl_sys_17);
    a.addiu(reg::T0, reg::A0, 16);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sllv(reg::T0, reg::T1, reg::T0);
    a.li32(reg::T1, EE_D_STAT);
    a.lw(reg::T2, reg::T1, 0);
    a.and(reg::T3, reg::T2, reg::T0);
    let dmac_dis_same = a.new_label();
    a.beq(reg::T3, reg::ZERO, dmac_dis_same);
    a.nop();
    a.sw(reg::T0, reg::T1, 0);
    a.addiu(reg::V0, reg::ZERO, 1);
    a.jr(reg::RA);
    a.nop();
    a.bind(dmac_dis_same);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Helper `sub_alarm_rearm`: scans `EE_ALARM_TABLE_UC` for the earliest active
    // alarm relative to current 16-bit `T3_COUNT`, programs `T3_COMP` and enables
    // Timer 3 compare IRQ (`T3_MODE = 0x0583`), or disables compare IRQ (`0x0483`)
    // when no alarms remain. Leaf routine: clobbers only `$t0..$t7`, preserves
    // `$v0`, `$a*`, and `$s*`.
    a.bind(sub_alarm_rearm);
    let rearm_disable = a.new_label();
    a.li32(reg::T0, EE_T3_COUNT);
    a.lw(reg::T1, reg::T0, 0);
    a.andi(reg::T1, reg::T1, 0xFFFF); // now
    a.li32(reg::T2, EE_ALARM_TABLE_UC);
    a.li32(reg::T3, 0x0001_0000); // best_delta = sentinel (> 0xFFFF)
    a.mov(reg::T4, reg::ZERO); // best_target
    a.addiu(reg::T5, reg::ZERO, EE_ALARM_COUNT as i16);
    let rearm_loop = a.here();
    let rearm_next = a.new_label();
    a.lw(reg::T6, reg::T2, ALARM_ACTIVE);
    a.beq(reg::T6, reg::ZERO, rearm_next);
    a.nop();
    a.lw(reg::T6, reg::T2, ALARM_TARGET);
    a.subu(reg::T7, reg::T6, reg::T1);
    a.andi(reg::T7, reg::T7, 0xFFFF);
    let rearm_nz = a.new_label();
    a.bne(reg::T7, reg::ZERO, rearm_nz);
    a.nop();
    a.addiu(reg::T7, reg::ZERO, 1);
    a.addiu(reg::T6, reg::T1, 1);
    a.andi(reg::T6, reg::T6, 0xFFFF);
    a.bind(rearm_nz);
    a.sltu(reg::T0, reg::T7, reg::T3);
    a.beq(reg::T0, reg::ZERO, rearm_next);
    a.nop();
    a.mov(reg::T3, reg::T7);
    a.mov(reg::T4, reg::T6);
    a.bind(rearm_next);
    a.addiu(reg::T2, reg::T2, EE_ALARM_SIZE as i16);
    a.addiu(reg::T5, reg::T5, -1);
    a.bne(reg::T5, reg::ZERO, rearm_loop);
    a.nop();

    a.li32(reg::T0, 0x0001_0000);
    a.beq(reg::T3, reg::T0, rearm_disable);
    a.nop();
    a.li32(reg::T0, EE_T3_COMP);
    a.sw(reg::T4, reg::T0, 0);
    a.li32(reg::T0, EE_T3_MODE);
    a.addiu(reg::T1, reg::ZERO, 0x0583); // HBLANK | CUE | CMPE | W1C EQUF
    a.sw(reg::T1, reg::T0, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(rearm_disable);
    a.li32(reg::T0, EE_T3_MODE);
    a.addiu(reg::T1, reg::ZERO, 0x0483); // HBLANK | CUE | W1C EQUF (CMPE=0)
    a.sw(reg::T1, reg::T0, 0);
    a.jr(reg::RA);
    a.nop();

    // Syscalls `18h` / `-18h` / `FCh` / `-FDh` (`SetAlarm` / `iSetAlarm`):
    // `($a0 = time_hblanks, $a1 = callback(id, time, arg), $a2 = arg) -> id | -1`.
    // Preserves `$s*` so negative (`iSetAlarm`) calls from IRQ handlers are safe.
    a.bind(lbl_sys_18);
    let s18_fail = a.new_label();
    let s18_found = a.new_label();
    a.beq(reg::A1, reg::ZERO, s18_fail);
    a.nop();
    a.andi(reg::T0, reg::A0, 0xFFFF);
    let s18_time_ok = a.new_label();
    a.bne(reg::T0, reg::ZERO, s18_time_ok);
    a.nop();
    a.addiu(reg::T0, reg::ZERO, 1);
    a.bind(s18_time_ok);
    a.mov(reg::T1, reg::ZERO); // id = 0..31
    a.li32(reg::T2, EE_ALARM_TABLE_UC);
    a.addiu(reg::T3, reg::ZERO, EE_ALARM_COUNT as i16);
    let s18_scan = a.here();
    a.lw(reg::T4, reg::T2, ALARM_ACTIVE);
    a.beq(reg::T4, reg::ZERO, s18_found);
    a.nop();
    a.addiu(reg::T1, reg::T1, 1);
    a.addiu(reg::T2, reg::T2, EE_ALARM_SIZE as i16);
    a.bne(reg::T1, reg::T3, s18_scan);
    a.nop();
    a.bind(s18_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    a.bind(s18_found);
    a.li32(reg::T4, EE_T3_COUNT);
    a.lw(reg::T5, reg::T4, 0);
    a.addu(reg::T5, reg::T5, reg::T0);
    a.andi(reg::T5, reg::T5, 0xFFFF); // target = (now + time) & 0xFFFF
    a.addiu(reg::T6, reg::ZERO, 1);
    a.sw(reg::T6, reg::T2, ALARM_ACTIVE);
    a.sw(reg::T5, reg::T2, ALARM_TARGET);
    a.sw(reg::A1, reg::T2, ALARM_CB);
    a.sw(reg::A2, reg::T2, ALARM_ARG);
    a.sw(reg::T0, reg::T2, ALARM_TIME);
    let s18_gp_ok = a.new_label();
    a.mov(reg::T6, reg::GP);
    a.bne(reg::T6, reg::ZERO, s18_gp_ok);
    a.nop();
    a.li32(reg::T4, EE_TCB_TABLE_UC + EE_TCB_SIZE);
    a.lw(reg::T6, reg::T4, TCB_GP);
    a.bind(s18_gp_ok);
    a.sw(reg::T6, reg::T2, ALARM_GP);
    // Ensure `INTC_MASK` bit 12 (`Timer3`) is enabled.
    let s18_t3_en = a.new_label();
    a.li32(reg::T4, EE_INTC_MASK);
    a.lw(reg::T5, reg::T4, 0);
    a.andi(reg::T6, reg::T5, 1 << 12);
    a.bne(reg::T6, reg::ZERO, s18_t3_en);
    a.nop();
    a.addiu(reg::T6, reg::ZERO, 1 << 12);
    a.sw(reg::T6, reg::T4, 0);
    a.bind(s18_t3_en);
    a.mov(reg::V0, reg::T1);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.jal(sub_alarm_rearm);
    a.nop();
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Syscalls `19h` / `-19h` / `FEh` / `-FFh` (`ReleaseAlarm` / `iReleaseAlarm`):
    // `($a0 = alarm_id) -> 0 | -1`. Preserves `$s*`.
    a.bind(lbl_sys_19);
    let s19_fail = a.new_label();
    a.sltiu(reg::T0, reg::A0, EE_ALARM_COUNT as i16);
    a.beq(reg::T0, reg::ZERO, s19_fail);
    a.nop();
    a.sll(reg::T1, reg::A0, 5);
    a.li32(reg::T2, EE_ALARM_TABLE_UC);
    a.addu(reg::T2, reg::T2, reg::T1);
    a.lw(reg::T3, reg::T2, ALARM_ACTIVE);
    a.beq(reg::T3, reg::ZERO, s19_fail);
    a.nop();
    a.sw(reg::ZERO, reg::T2, ALARM_ACTIVE);
    a.mov(reg::V0, reg::ZERO);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.jal(sub_alarm_rearm);
    a.nop();
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();
    a.bind(s19_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscall `4Ah` (Write 32-bit config word from `*($a0)` into kernel data).
    // Reflects the runtime 4-call save/write-0x2000/readback/restore trace
    // (`4Bh(a)` -> `4Ah(b)` -> `4Bh(b)` -> `4Ah(a)`) observed in `ps2autotests`.
    // Not known: exact hardware semantics of individual config bits.
    a.bind(lbl_sys_4a);
    let sys4a_null = a.new_label();
    a.beq(reg::A0, reg::ZERO, sys4a_null);
    a.nop();
    a.lw(reg::T0, reg::A0, 0);
    a.li32(reg::T1, EE_KERNEL_DATA_UC);
    a.sw(reg::T0, reg::T1, DATA_CONFIG_WORD);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();
    a.bind(sys4a_null);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscall `4Bh` (Read 32-bit config word from kernel data into `*($a0)`).
    // Reflects the runtime 4-call save/write-0x2000/readback/restore trace
    // observed in `ps2autotests`.
    // Not known: exact hardware semantics of individual config bits.
    a.bind(lbl_sys_4b);
    let sys4b_null = a.new_label();
    a.beq(reg::A0, reg::ZERO, sys4b_null);
    a.nop();
    a.li32(reg::T1, EE_KERNEL_DATA_UC);
    a.lw(reg::T0, reg::T1, DATA_CONFIG_WORD);
    a.sw(reg::T0, reg::A0, 0);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();
    a.bind(sys4b_null);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscall `64h` (Cache maintenance: `$a0 == 0` writeback+invalidate D-cache,
    // `1` invalidate D-cache, `2` invalidate I-cache, other invalidate both;
    // `ps2tek`, "BIOS EE Syscalls" 64h; TX79 Rev. 2.0 `CACHE`).
    a.bind(lbl_sys_64);
    let flush_d_inval = a.new_label();
    let flush_i_inval = a.new_label();
    let flush_both = a.new_label();
    let flush_done = a.new_label();

    a.bne(reg::A0, reg::ZERO, flush_d_inval);
    a.nop();
    // Mode 0: DXWBIN (0x14) across 64 lines x 2 ways.
    a.mov(reg::T0, reg::ZERO);
    a.li32(reg::T1, 64 * 64);
    let loop_m0 = a.here();
    a.sync();
    a.cache(0x14, reg::T0, 0);
    a.sync();
    a.cache(0x14, reg::T0, 1);
    a.sync();
    a.addiu(reg::T0, reg::T0, 64);
    a.bne(reg::T0, reg::T1, loop_m0);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, flush_done);
    a.nop();

    a.bind(flush_d_inval);
    a.addiu(reg::T2, reg::ZERO, 1);
    a.bne(reg::A0, reg::T2, flush_i_inval);
    a.nop();
    // Mode 1: DXIN (0x16) across 64 lines x 2 ways.
    a.mov(reg::T0, reg::ZERO);
    a.li32(reg::T1, 64 * 64);
    let loop_m1 = a.here();
    a.sync();
    a.cache(0x16, reg::T0, 0);
    a.sync();
    a.cache(0x16, reg::T0, 1);
    a.sync();
    a.addiu(reg::T0, reg::T0, 64);
    a.bne(reg::T0, reg::T1, loop_m1);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, flush_done);
    a.nop();

    a.bind(flush_i_inval);
    a.addiu(reg::T2, reg::ZERO, 2);
    a.bne(reg::A0, reg::T2, flush_both);
    a.nop();
    // Mode 2: IXIN (0x07) across 128 lines x 2 ways.
    a.mov(reg::T0, reg::ZERO);
    a.li32(reg::T1, 128 * 64);
    let loop_m2 = a.here();
    a.sync();
    a.cache(0x07, reg::T0, 0);
    a.sync();
    a.cache(0x07, reg::T0, 1);
    a.sync();
    a.addiu(reg::T0, reg::T0, 64);
    a.bne(reg::T0, reg::T1, loop_m2);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, flush_done);
    a.nop();

    // Other modes: DXIN + IXIN.
    a.bind(flush_both);
    a.mov(reg::T0, reg::ZERO);
    a.li32(reg::T1, 64 * 64);
    let loop_bd = a.here();
    a.sync();
    a.cache(0x16, reg::T0, 0);
    a.sync();
    a.cache(0x16, reg::T0, 1);
    a.sync();
    a.addiu(reg::T0, reg::T0, 64);
    a.bne(reg::T0, reg::T1, loop_bd);
    a.nop();
    a.mov(reg::T0, reg::ZERO);
    a.li32(reg::T1, 128 * 64);
    let loop_bi = a.here();
    a.sync();
    a.cache(0x07, reg::T0, 0);
    a.sync();
    a.cache(0x07, reg::T0, 1);
    a.sync();
    a.addiu(reg::T0, reg::T0, 64);
    a.bne(reg::T0, reg::T1, loop_bi);
    a.nop();

    a.bind(flush_done);
    // `FlushCache` has `void` return; preserve `$v0` (observed at boundary on SLUS-20527).
    a.jr(reg::RA);
    a.nop();

    // Syscall `70h` (Read tracked `GS_IMR`; `ps2tek`, "BIOS EE Syscalls" 70h).
    a.bind(lbl_sys_70);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.ld(reg::V0, reg::T0, DATA_GS_IMR_LO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `71h` (Write `GS_IMR` at `1200_1010h`, returning previous value;
    // `ps2tek`, "BIOS EE Syscalls" 71h, "GS Privileged Registers").
    a.bind(lbl_sys_71);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.ld(reg::V0, reg::T0, DATA_GS_IMR_LO);
    a.sd(reg::A0, reg::T0, DATA_GS_IMR_LO);
    a.li32(reg::T1, EE_GS_IMR);
    a.sd(reg::A0, reg::T1, 0);
    a.jr(reg::RA);
    a.nop();

    // Syscall `73h` (Register GS VSync flag and CSR pointers; `ps2tek`,
    // "BIOS EE Syscalls" 73h).
    a.bind(lbl_sys_73);
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.sw(reg::A0, reg::T0, DATA_VSYNC_FLAG_PTR);
    a.sw(reg::A1, reg::T0, DATA_VSYNC_CSR_PTR);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `74h` (`void SetSyscall($a0 = index, $a1 = address)`): patches
    // syscall table entry `$a0` with `$a1` without bounds checking (`ps2tek`,
    // "BIOS EE Syscalls" 74h, "BIOS EE Patches"). Preserves `$v0` (`void`
    // return; confirmed by `boundary-diff --trace-syscalls` on Devil May Cry).
    a.bind(lbl_sys_74);
    a.sll(reg::T0, reg::A0, 2);
    a.li32(reg::T1, EE_SYSCALL_TABLE_UC);
    a.addu(reg::T1, reg::T1, reg::T0);
    a.sw(reg::A1, reg::T1, 0);
    a.jr(reg::RA);
    a.nop();

    // Internal helper: `sub_sif1_pump` (leaf-safe; clobbers only `$t0..$t4`).
    // If the EE SIF1 ring queue is non-empty and DMAC ch 6 (`D6_CHCR.STR`) has
    // finished the active head slot, retires `HEAD` and launches the next
    // queued slot (if any) on channel 6.
    a.bind(sub_sif1_pump);
    let pump_ret = a.new_label();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    // Guard against uninitialized `DATA_SIF_HEAD`/`DATA_SIF_TAIL` when overlaid
    // via `overlay_ee_kernel` (`DATA_SIF_LAST_ID == 0` means no transfers yet).
    a.lw(reg::T1, reg::T0, DATA_SIF_LAST_ID);
    a.beq(reg::T1, reg::ZERO, pump_ret);
    a.nop();
    a.lw(reg::T1, reg::T0, DATA_SIF_HEAD);
    a.lw(reg::T2, reg::T0, DATA_SIF_TAIL);
    a.beq(reg::T1, reg::T2, pump_ret);
    a.nop();
    a.li32(reg::T3, EE_D6_CHCR);
    a.lw(reg::T4, reg::T3, 0);
    a.andi(reg::T4, reg::T4, 0x0100);
    a.bne(reg::T4, reg::ZERO, pump_ret);
    a.nop();
    // Active head slot finished -> advance HEAD.
    a.addiu(reg::T1, reg::T1, 1);
    a.sw(reg::T1, reg::T0, DATA_SIF_HEAD);
    a.beq(reg::T1, reg::T2, pump_ret);
    a.nop();
    // Launch next queued slot `(HEAD & 15)` on EE DMAC ch 6 (SIF1), bracketing
    // channel register setup with `D_ENABLER`/`D_ENABLEW` (`1000F520h`/`1000F590h`)
    // disable/enable and starting with `D6_CHCR = 0x0184` (`MOD=1`, `TIE=1`, `STR=1`).
    a.li32(reg::T3, EE_D_ENABLER);
    a.lw(reg::T4, reg::T3, 0);
    a.lui(reg::T2, 1); // 0x0001_0000 (DMAC disabled)
    a.or(reg::T4, reg::T4, reg::T2);
    a.li32(reg::T3, EE_D_ENABLEW);
    a.sw(reg::T4, reg::T3, 0);
    let pump_ctrl_ok = a.new_label();
    a.li32(reg::T3, EE_D_CTRL);
    a.lw(reg::T4, reg::T3, 0);
    a.andi(reg::T2, reg::T4, 1);
    a.bne(reg::T2, reg::ZERO, pump_ctrl_ok);
    a.nop();
    a.ori(reg::T4, reg::T4, 1);
    a.sw(reg::T4, reg::T3, 0);
    a.bind(pump_ctrl_ok);
    a.li32(reg::T3, EE_D6_QWC);
    a.sw(reg::ZERO, reg::T3, 0);
    a.andi(reg::T4, reg::T1, EE_SIF_RING_MASK as u16);
    a.sll(reg::T4, reg::T4, 12);
    a.li32(reg::T3, EE_SIF_CHAIN_PHYS);
    a.or(reg::T4, reg::T4, reg::T3);
    a.li32(reg::T3, EE_D6_TADR);
    a.sw(reg::T4, reg::T3, 0);
    a.li32(reg::T3, EE_D_ENABLER);
    a.lw(reg::T4, reg::T3, 0);
    a.li32(reg::T2, !0x0001_0000u32);
    a.and(reg::T4, reg::T4, reg::T2);
    a.li32(reg::T3, EE_D_ENABLEW);
    a.sw(reg::T4, reg::T3, 0);
    a.li32(reg::T3, EE_D6_CHCR);
    a.addiu(reg::T4, reg::ZERO, 0x0184); // MOD=1 (chain), TIE=1, STR=1
    a.sw(reg::T4, reg::T3, 0);
    a.bind(pump_ret);
    a.jr(reg::RA);
    a.nop();

    // Syscall `76h` (Query SIF DMA transfer status: `> 0` queued, `0` active,
    // `< 0` done; `ps2tek`, "BIOS EE Syscalls" 76h).
    a.bind(lbl_sys_76);
    a.mov(reg::T8, reg::RA);
    a.bal(sub_sif1_pump);
    a.nop();
    a.mov(reg::RA, reg::T8);
    let sys76_done = a.new_label();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_SIF_LAST_ID);
    a.beq(reg::T1, reg::ZERO, sys76_done);
    a.nop();
    a.lw(reg::T1, reg::T0, DATA_SIF_HEAD);
    a.lw(reg::T2, reg::T0, DATA_SIF_TAIL);
    a.beq(reg::T1, reg::T2, sys76_done);
    a.nop();
    // Active transfer ID is `EE_SIF_SLOT_IDS_ADDR[HEAD & 15]`.
    a.andi(reg::T3, reg::T1, EE_SIF_RING_MASK as u16);
    a.sll(reg::T3, reg::T3, 2);
    a.li32(reg::T4, EE_SIF_SLOT_IDS_UC);
    a.addu(reg::T4, reg::T4, reg::T3);
    a.lw(reg::T3, reg::T4, 0); // active_id
    let sys76_not_active = a.new_label();
    a.bne(reg::A0, reg::T3, sys76_not_active);
    a.nop();
    a.mov(reg::V0, reg::ZERO); // active
    a.jr(reg::RA);
    a.nop();
    a.bind(sys76_not_active);
    // If `(trid - active_id) <= 0` or `(last_id - trid) < 0`, it is already done.
    a.subu(reg::T4, reg::A0, reg::T3);
    a.blez(reg::T4, sys76_done);
    a.nop();
    a.lw(reg::T5, reg::T0, DATA_SIF_LAST_ID);
    a.subu(reg::T4, reg::T5, reg::A0);
    a.bltz(reg::T4, sys76_done);
    a.nop();
    a.addiu(reg::V0, reg::ZERO, 1); // queued behind active transfer
    a.jr(reg::RA);
    a.nop();
    a.bind(sys76_done);
    a.addiu(reg::V0, reg::ZERO, -1); // completed
    a.jr(reg::RA);
    a.nop();

    // Syscall `77h` (Queue SIF1 DMA transfer array `($a0 = sdd, $a1 = len)` and
    // return a non-zero transfer ID; `ps2tek`, "BIOS EE Syscalls" 77h, "SIF DMA").
    // Uses a 16-slot ring buffer so new transfers queue cleanly without spinning
    // with interrupts masked when an earlier SIF1 DMA is still draining.
    // Not known: `SifDmaTransfer.attr` flag meanings (`docs/hw/bios.md`).
    a.bind(lbl_sys_77);
    let sys77_zero = a.new_label();
    a.blez(reg::A1, sys77_zero);
    a.nop();
    // Initialize `HEAD`/`TAIL` to 0 on the first transfer after boot or
    // `overlay_ee_kernel` (`DATA_SIF_LAST_ID == 0`).
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_SIF_LAST_ID);
    let sys77_ring_inited = a.new_label();
    a.bne(reg::T1, reg::ZERO, sys77_ring_inited);
    a.nop();
    a.sw(reg::ZERO, reg::T0, DATA_SIF_HEAD);
    a.sw(reg::ZERO, reg::T0, DATA_SIF_TAIL);
    a.bind(sys77_ring_inited);
    // Reap any completed head slot first.
    a.mov(reg::T8, reg::RA);
    a.bal(sub_sif1_pump);
    a.nop();
    a.mov(reg::RA, reg::T8);

    // Check if the 16-slot ring buffer has space (`TAIL - HEAD < 16`). If full,
    // wait briefly for the active slot to finish; return 0 only if still full.
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_SIF_HEAD);
    a.lw(reg::T2, reg::T0, DATA_SIF_TAIL);
    a.subu(reg::T3, reg::T2, reg::T1);
    a.sltiu(reg::T4, reg::T3, EE_SIF_RING_SLOTS as i16);
    let sys77_ready = a.new_label();
    a.bne(reg::T4, reg::ZERO, sys77_ready);
    a.nop();
    a.li32(reg::T0, EE_D6_CHCR);
    a.lui(reg::T2, 1); // 65536 poll iterations if all 16 slots are full
    let sys77_wait = a.here();
    a.lw(reg::T1, reg::T0, 0);
    a.andi(reg::T1, reg::T1, 0x0100);
    let sys77_reap_full = a.new_label();
    a.beq(reg::T1, reg::ZERO, sys77_reap_full);
    a.nop();
    a.addiu(reg::T2, reg::T2, -1);
    a.bne(reg::T2, reg::ZERO, sys77_wait);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, sys77_zero);
    a.nop();
    a.bind(sys77_reap_full);
    a.mov(reg::T8, reg::RA);
    a.bal(sub_sif1_pump);
    a.nop();
    a.mov(reg::RA, reg::T8);
    a.bind(sys77_ready);

    // Clamp `len` to 64 descriptors (64 * 48 = 3072 <= 4096 B slot).
    a.mov(reg::T1, reg::A1);
    a.sltiu(reg::T2, reg::T1, 65);
    let sys77_len_ok = a.new_label();
    a.bne(reg::T2, reg::ZERO, sys77_len_ok);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 64);
    a.bind(sys77_len_ok);

    // Read IOP SIFCMD receive buffer address (`SMCOM & 0x00FF_FFFF`) into `$t9`.
    a.li32(reg::T0, EE_SIF_SMCOM);
    a.lw(reg::T9, reg::T0, 0);
    a.li32(reg::T7, 0x00FF_FFFF);
    a.and(reg::T9, reg::T9, reg::T7);

    // Compute KSEG1 chain write cursor for slot `(TAIL & 15)`, plus the
    // 1,024-byte inline staging cursor (`slot + 0xC00..0xFFF`, free after the
    // 64 * 48 = 3,072-byte max descriptor area) used to snapshot small
    // descriptors (`<= 256 B`: both `SMCOM` command packets and small RPC
    // argument payloads) so caller/IRQ stack or shared-buffer reuse cannot
    // clobber queued or asynchronously draining `sceSifSendCmd` / `sceSifCallRpc`
    // data before DMAC ch 6 finishes draining the slot.
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T2, reg::T0, DATA_SIF_TAIL);
    a.andi(reg::T2, reg::T2, EE_SIF_RING_MASK as u16);
    a.sll(reg::T2, reg::T2, 12);
    a.li32(reg::T7, EE_SIF_CHAIN_ADDR);
    a.or(reg::T2, reg::T2, reg::T7); // chain write cursor
    a.addiu(reg::V1, reg::T2, 0x0C00); // inline staging cursor (KSEG1)
    a.addiu(reg::A2, reg::T2, 0x1000); // exclusive end of slot staging area
    a.mov(reg::T0, reg::A0); // sdd pointer
    let sys77_loop = a.here();
    a.lw(reg::T3, reg::T0, 0); // src
    a.lw(reg::T4, reg::T0, 4); // dest (IOP RAM)
    a.lw(reg::T5, reg::T0, 8); // size in bytes
    a.addiu(reg::T5, reg::T5, 15);
    a.srl(reg::T5, reg::T5, 4); // qwc = (size + 15) >> 4
    a.sll(reg::T6, reg::T5, 2); // words = qwc * 4
    // Preserve 16-byte-aligned caller virtual `src` pointer in `$a3` for inline
    // staging (used directly for SPR `7000_xxxxh`; overridden with KSEG1
    // physical RAM mirror for main-RAM descriptors below).
    a.addiu(reg::T7, reg::ZERO, -16);
    a.and(reg::A3, reg::T3, reg::T7);

    // Convert `src` to EE DMAC physical address (or SPR bit 31 for 7000_xxxxh).
    let sys77_not_spr = a.new_label();
    let sys77_addr_ok = a.new_label();
    a.li32(reg::T7, 0xFFFF_C000);
    a.and(reg::T8, reg::T3, reg::T7);
    a.li32(reg::T7, 0x7000_0000);
    a.bne(reg::T8, reg::T7, sys77_not_spr);
    a.nop();
    a.andi(reg::T3, reg::T3, 0x3FF0);
    a.lui(reg::T7, 0x8000);
    a.or(reg::T3, reg::T3, reg::T7);
    a.beq(reg::ZERO, reg::ZERO, sys77_addr_ok);
    a.nop();
    a.bind(sys77_not_spr);
    a.li32(reg::T7, 0x01FF_FFF0);
    a.and(reg::T3, reg::T3, reg::T7);
    a.lui(reg::T7, 0xA000);
    a.or(reg::A3, reg::T3, reg::T7);
    a.bind(sys77_addr_ok);

    // Snapshot any small descriptor (`1..=16` QWs / `<= 256 B`) into this slot's
    // KSEG1 staging area (`$v1..$a2`) before returning from `SifSetDma`, so
    // async `sceSifCallRpc` / `sceSifSendCmd` callers that immediately reuse
    // their send buffer cannot overwrite queued payloads before DMAC ch 6 reads
    // them.
    let sys77_no_snapshot = a.new_label();
    a.beq(reg::T5, reg::ZERO, sys77_no_snapshot);
    a.nop();
    a.sltiu(reg::T7, reg::T5, 17);
    a.beq(reg::T7, reg::ZERO, sys77_no_snapshot);
    a.nop();
    a.sll(reg::T7, reg::T5, 4); // bytes = qwc * 16
    a.addu(reg::T8, reg::V1, reg::T7); // next staging cursor
    a.sltu(reg::T7, reg::A2, reg::T8); // end < next? (overflow)
    a.bne(reg::T7, reg::ZERO, sys77_no_snapshot);
    a.nop();
    // Point DMAC `ADDR` at the physical address of `$v1`, copy `$t6` words
    // from `$a3` into uncached `$v1`, and advance `$v1 = $t8`.
    a.li32(reg::T7, 0x01FF_FFF0);
    a.and(reg::T3, reg::V1, reg::T7);
    a.mov(reg::T7, reg::T6); // remaining words
    let sys77_cp_loop = a.here();
    a.lw(reg::V0, reg::A3, 0);
    a.sw(reg::V0, reg::V1, 0);
    a.addiu(reg::A3, reg::A3, 4);
    a.addiu(reg::V1, reg::V1, 4);
    a.addiu(reg::T7, reg::T7, -1);
    a.bne(reg::T7, reg::ZERO, sys77_cp_loop);
    a.nop();
    a.bind(sys77_no_snapshot);

    // Mask IOP destination address to 24 bits; set END (bit 31) + IRQ (bit 30)
    // only on descriptors targeting `SMCOM` (SIFCMD/RPC packets that `LOADCORE`
    // must dispatch before the next command overwrites `SMCOM`) or carrying
    // `SIF_DMA_ERT` (`0x40`). Raw EE->IOP data transfers (e.g. CRI_ADXI/NUSOUND
    // streaming buffers) leave END/IRQ clear so IOP ch 10 stays armed continuously.
    a.li32(reg::T7, 0x00FF_FFFF);
    a.and(reg::T4, reg::T4, reg::T7);
    let sys77_set_end_irq = a.new_label();
    let sys77_not_last_tag = a.new_label();
    a.beq(reg::T4, reg::T9, sys77_set_end_irq);
    a.nop();
    a.lw(reg::T8, reg::T0, 12); // attr
    a.andi(reg::T8, reg::T8, 0x0040); // SIF_DMA_ERT
    a.beq(reg::T8, reg::ZERO, sys77_not_last_tag);
    a.nop();
    a.bind(sys77_set_end_irq);
    a.lui(reg::T7, 0xC000);
    a.or(reg::T4, reg::T4, reg::T7);
    a.bind(sys77_not_last_tag);

    // QW0: EE DMAC `cnt` tag (ID=1, QWC=1) carrying the 4-word IOP SIF1 tag.
    a.li32(reg::T7, 0x1000_0001);
    a.sw(reg::T7, reg::T2, 0);
    a.sw(reg::ZERO, reg::T2, 4);
    a.sw(reg::ZERO, reg::T2, 8);
    a.sw(reg::ZERO, reg::T2, 12);

    // QW1: IOP SIF1 destination chain tag (`[iop_dst | flags, words, 0, 0]`).
    a.sw(reg::T4, reg::T2, 16);
    a.sw(reg::T6, reg::T2, 20);
    a.sw(reg::ZERO, reg::T2, 24);
    a.sw(reg::ZERO, reg::T2, 28);

    // QW2: EE DMAC `refe` (ID=0, last) or `ref` (ID=3, continuing) for payload.
    let sys77_refe = a.new_label();
    let sys77_write_ref = a.new_label();
    a.addiu(reg::T7, reg::ZERO, 1);
    a.beq(reg::T1, reg::T7, sys77_refe);
    a.nop();
    a.lui(reg::T7, 0x3000);
    a.or(reg::T7, reg::T7, reg::T5);
    a.beq(reg::ZERO, reg::ZERO, sys77_write_ref);
    a.nop();
    a.bind(sys77_refe);
    a.mov(reg::T7, reg::T5);
    a.bind(sys77_write_ref);
    a.sw(reg::T7, reg::T2, 32);
    a.sw(reg::T3, reg::T2, 36);
    a.sw(reg::ZERO, reg::T2, 40);
    a.sw(reg::ZERO, reg::T2, 44);

    a.addiu(reg::T0, reg::T0, 16);
    a.addiu(reg::T2, reg::T2, 48);
    a.addiu(reg::T1, reg::T1, -1);
    a.bne(reg::T1, reg::ZERO, sys77_loop);
    a.nop();

    // Allocate a non-zero positive transfer ID and record it in slot `TAIL & 15`.
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::V0, reg::T0, DATA_SIF_DMA_ID);
    a.sw(reg::V0, reg::T0, DATA_SIF_LAST_ID);
    a.addiu(reg::T1, reg::V0, 1);
    let sys77_id_ok = a.new_label();
    a.bgtz(reg::T1, sys77_id_ok);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.bind(sys77_id_ok);
    a.sw(reg::T1, reg::T0, DATA_SIF_DMA_ID);

    a.lw(reg::T2, reg::T0, DATA_SIF_TAIL);
    a.andi(reg::T3, reg::T2, EE_SIF_RING_MASK as u16); // slot = TAIL & 15
    a.sll(reg::T4, reg::T3, 2);
    a.li32(reg::T5, EE_SIF_SLOT_IDS_UC);
    a.addu(reg::T5, reg::T5, reg::T4);
    a.sw(reg::V0, reg::T5, 0);

    a.lw(reg::T4, reg::T0, DATA_SIF_HEAD);
    a.addiu(reg::T5, reg::T2, 1);
    a.sw(reg::T5, reg::T0, DATA_SIF_TAIL);

    // If the queue was empty (`old TAIL == HEAD`), launch DMAC ch 6 immediately.
    // Otherwise leave the active slot running and ensure `D_STAT` mask bit 22
    // (`CIM6`) is enabled so `INT1` pumps the queued slot when ch 6 completes.
    let sys77_queued = a.new_label();
    a.bne(reg::T2, reg::T4, sys77_queued);
    a.nop();

    // Bracket DMAC ch 6 setup with `D_ENABLER`/`D_ENABLEW` (`1000F520h`/`1000F590h`)
    // suspend/resume and start channel 6 with `D6_CHCR = 0x0184` (`MOD=1`, `TIE=1`,
    // `STR=1`, matching the observed post-transfer `d6=0x84` boundary state without
    // writing `D_CTRL` when already enabled or W1C-clearing `D_STAT.CIS6`).
    a.li32(reg::T0, EE_D_ENABLER);
    a.lw(reg::T4, reg::T0, 0);
    a.lui(reg::T1, 1); // 0x0001_0000 (DMAC disabled)
    a.or(reg::T1, reg::T4, reg::T1);
    a.li32(reg::T0, EE_D_ENABLEW);
    a.sw(reg::T1, reg::T0, 0);
    let sys77_ctrl_ok = a.new_label();
    a.li32(reg::T0, EE_D_CTRL);
    a.lw(reg::T1, reg::T0, 0);
    a.andi(reg::T2, reg::T1, 1);
    a.bne(reg::T2, reg::ZERO, sys77_ctrl_ok);
    a.nop();
    a.ori(reg::T1, reg::T1, 1);
    a.sw(reg::T1, reg::T0, 0);
    a.bind(sys77_ctrl_ok);
    a.li32(reg::T0, EE_D6_QWC);
    a.sw(reg::ZERO, reg::T0, 0);
    a.sll(reg::T3, reg::T3, 12);
    a.li32(reg::T1, EE_SIF_CHAIN_PHYS);
    a.or(reg::T1, reg::T1, reg::T3);
    a.li32(reg::T0, EE_D6_TADR);
    a.sw(reg::T1, reg::T0, 0);
    a.li32(reg::T1, !0x0001_0000u32);
    a.and(reg::T4, reg::T4, reg::T1);
    a.li32(reg::T0, EE_D_ENABLEW);
    a.sw(reg::T4, reg::T0, 0);
    a.li32(reg::T0, EE_D6_CHCR);
    a.addiu(reg::T1, reg::ZERO, 0x0184); // MOD=1 (chain), TIE=1, STR=1
    a.sw(reg::T1, reg::T0, 0);
    a.jr(reg::RA);
    a.nop();

    a.bind(sys77_queued);
    // Check if the active transfer finished while we built this chain.
    a.mov(reg::T8, reg::RA);
    a.bal(sub_sif1_pump);
    a.nop();
    a.mov(reg::RA, reg::T8);
    // If more than one slot is still pending (`TAIL - HEAD > 1`), enable CIM6
    // (`D_STAT` bit 22) if currently 0 so ch 6 completion wakes `sub_sif1_pump`.
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.lw(reg::T1, reg::T0, DATA_SIF_HEAD);
    a.lw(reg::T2, reg::T0, DATA_SIF_TAIL);
    a.subu(reg::T3, reg::T2, reg::T1);
    a.sltiu(reg::T4, reg::T3, 2);
    let sys77_ret = a.new_label();
    a.bne(reg::T4, reg::ZERO, sys77_ret);
    a.nop();
    a.li32(reg::T0, EE_D_STAT);
    a.lw(reg::T1, reg::T0, 0);
    a.li32(reg::T2, 1 << 22);
    a.and(reg::T3, reg::T1, reg::T2);
    a.bne(reg::T3, reg::ZERO, sys77_ret);
    a.nop();
    a.sw(reg::T2, reg::T0, 0); // toggle CIM6 0 -> 1
    a.bind(sys77_ret);
    a.jr(reg::RA);
    a.nop();

    a.bind(sys77_zero);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `6Bh` (`SifStopDma()` -> 0): stops EE DMAC ch 5 (SIF0) by
    // clearing `D5_CHCR` (`1000_C000h`) and `D5_QWC` (`1000_C020h`).
    // Confirmed by `forge-firmware::compare` boundary observation (`1000C000`,
    // `1000C020` written; `v0 = 0`).
    a.bind(lbl_sys_6b);
    a.li32(reg::T0, EE_D5_CHCR);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, EE_D5_QWC);
    a.sw(reg::ZERO, reg::T0, 0);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `78h` / `-78h` (`SifSetDChain` / `iSifSetDChain`): resets
    // `D5_CHCR = 0` first so an already-active SIF0 channel (including stale
    // upper `TAG` bits) stops cleanly, zeroes `D5_QWC`, and arms
    // `D5_CHCR = 0x0184` (`ps2tek`, "BIOS EE Syscalls" 78h, "SIF DMA"; 3-write
    // `1000C000 -> 1000C020 -> 1000C000` sequence confirmed by
    // `forge-firmware::compare` on Disgaea, Devil May Cry, and ICO).
    a.bind(lbl_sys_78);
    a.li32(reg::T0, EE_D5_CHCR);
    a.sw(reg::ZERO, reg::T0, 0); // stop ch 5 & clear stale TAG before touching D5_QWC
    a.li32(reg::T2, EE_D5_QWC);
    a.sw(reg::ZERO, reg::T2, 0);
    a.addiu(reg::T1, reg::ZERO, 0x0184);
    a.sw(reg::T1, reg::T0, 0);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `79h` (`SifSetReg($a0 = reg, $a1 = val) -> u32`):
    // Confirmed by `forge-firmware::compare` boundary observation:
    // - `1` (`SIF_REG_MAINADDR`): writes `MSCOM` (`1000_F200h`), returns readback
    // - `2` (`SIF_REG_SUBADDR`): read-only from EE (no port write, returns 0)
    // - `3` (`SIF_REG_MSFLAG`): writes `MSFLG` (`1000_F220h`), returns readback
    // - `4` (`SIF_REG_SMFLAG`): writes `SMFLG` (`1000_F230h`, W1C), returns readback
    // - `0x8000_0000..=0x8000_001F`: writes software `SREG[0..32]` (`EE_SIF_SREG_ADDR`)
    a.bind(lbl_sys_79);
    a.sll(reg::T1, reg::A0, 0);
    let s79_chk3 = a.new_label();
    let s79_chk4 = a.new_label();
    let s79_sreg = a.new_label();
    let s79_zero = a.new_label();
    a.addiu(reg::T0, reg::ZERO, 1);
    a.bne(reg::T1, reg::T0, s79_chk3);
    a.nop();
    a.li32(reg::T0, EE_SIF_MSCOM);
    a.sw(reg::A1, reg::T0, 0);
    a.lw(reg::V0, reg::T0, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s79_chk3);
    a.addiu(reg::T0, reg::ZERO, 3);
    a.bne(reg::T1, reg::T0, s79_chk4);
    a.nop();
    a.li32(reg::T0, EE_SIF_MSFLG);
    a.sw(reg::A1, reg::T0, 0);
    a.lw(reg::V0, reg::T0, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s79_chk4);
    a.addiu(reg::T0, reg::ZERO, 4);
    a.bne(reg::T1, reg::T0, s79_sreg);
    a.nop();
    a.li32(reg::T0, EE_SIF_SMFLG);
    a.sw(reg::A1, reg::T0, 0);
    a.lw(reg::V0, reg::T0, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s79_sreg);
    // Bit 31 set (`0x8000_0000..=0x8000_001F`) selects software SREG[0..32].
    a.bgez(reg::T1, s79_zero);
    a.nop();
    a.li32(reg::T0, 0x7FFF_FFFF);
    a.and(reg::T1, reg::T1, reg::T0);
    a.sltiu(reg::T0, reg::T1, 32);
    a.beq(reg::T0, reg::ZERO, s79_zero);
    a.nop();
    a.sll(reg::T0, reg::T1, 2);
    a.li32(reg::T2, EE_SIF_SREG_UC);
    a.addu(reg::T2, reg::T2, reg::T0);
    a.sw(reg::A1, reg::T2, 0);
    a.mov(reg::V0, reg::A1);
    a.jr(reg::RA);
    a.nop();
    a.bind(s79_zero);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `7Ah` (`SifGetReg($a0 = reg) -> u32`):
    // Confirmed by `forge-firmware::compare` boundary observation:
    // - `1` (`SIF_REG_MAINADDR`) -> `MSCOM` (`1000_F200h`)
    // - `2` (`SIF_REG_SUBADDR`)  -> `SMCOM` (`1000_F210h`)
    // - `3` (`SIF_REG_MSFLAG`)   -> `MSFLG` (`1000_F220h`)
    // - `4` (`SIF_REG_SMFLAG`)   -> `SMFLG` (`1000_F230h`)
    // - `0x8000_0000..=0x8000_001F` -> software `SREG[0..32]` (`EE_SIF_SREG_ADDR`)
    a.bind(lbl_sys_7a);
    a.sll(reg::T1, reg::A0, 0);
    let s7a_chk2 = a.new_label();
    let s7a_chk3 = a.new_label();
    let s7a_chk4 = a.new_label();
    let s7a_sreg = a.new_label();
    let s7a_zero = a.new_label();
    a.addiu(reg::T0, reg::ZERO, 1);
    a.bne(reg::T1, reg::T0, s7a_chk2);
    a.nop();
    a.li32(reg::T0, EE_SIF_MSCOM);
    a.lw(reg::V0, reg::T0, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s7a_chk2);
    a.addiu(reg::T0, reg::ZERO, 2);
    a.bne(reg::T1, reg::T0, s7a_chk3);
    a.nop();
    a.li32(reg::T0, EE_SIF_SMCOM);
    a.lw(reg::V0, reg::T0, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s7a_chk3);
    a.addiu(reg::T0, reg::ZERO, 3);
    a.bne(reg::T1, reg::T0, s7a_chk4);
    a.nop();
    a.li32(reg::T0, EE_SIF_MSFLG);
    a.lw(reg::V0, reg::T0, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s7a_chk4);
    a.addiu(reg::T0, reg::ZERO, 4);
    a.bne(reg::T1, reg::T0, s7a_sreg);
    a.nop();
    a.li32(reg::T0, EE_SIF_SMFLG);
    a.lw(reg::V0, reg::T0, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s7a_sreg);
    a.bgez(reg::T1, s7a_zero);
    a.nop();
    a.li32(reg::T0, 0x7FFF_FFFF);
    a.and(reg::T1, reg::T1, reg::T0);
    a.sltiu(reg::T0, reg::T1, 32);
    a.beq(reg::T0, reg::ZERO, s7a_zero);
    a.nop();
    a.sll(reg::T0, reg::T1, 2);
    a.li32(reg::T2, EE_SIF_SREG_UC);
    a.addu(reg::T2, reg::T2, reg::T0);
    a.lw(reg::V0, reg::T2, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s7a_zero);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `7Ch` (`Deci2Call($a0 = func, $a1 = param) -> i32`):
    // Non-debug retail console behavior. Confirmed at the boundary across 14
    // retail titles (including Final Fantasy X, Jak II, and Shadow of the
    // Colossus): `a0 == 1` (open) returns a positive descriptor handle (`1`),
    // `a0 == 2` (close) returns `0`, while `a0 == 3` (req_send), `a0 == 0x10`,
    // and all other function codes return `-1` so callers do not stall waiting
    // for a non-existent DECI2 host callback.
    // Not known: exact DECI2 protocol callback dispatch and retail handle
    // allocation scheme (`docs/hw/bios.md`).
    a.bind(lbl_sys_7c);
    let s7c_not_open = a.new_label();
    let s7c_fail = a.new_label();
    a.addiu(reg::T0, reg::ZERO, 1);
    a.bne(reg::A0, reg::T0, s7c_not_open);
    a.nop();
    a.addiu(reg::V0, reg::ZERO, 1);
    a.jr(reg::RA);
    a.nop();

    a.bind(s7c_not_open);
    a.addiu(reg::T0, reg::ZERO, 2);
    a.bne(reg::A0, reg::T0, s7c_fail);
    a.nop();
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    a.bind(s7c_fail);
    a.addiu(reg::V0, reg::ZERO, -1);
    a.jr(reg::RA);
    a.nop();

    // Syscall `7Fh` (Return EE main RAM size in bytes: 32 MB; `ps2tek`,
    // "BIOS EE Syscalls" 7Fh).
    a.bind(lbl_sys_7f);
    a.li32(reg::V0, EE_MAIN_RAM_SIZE);
    a.jr(reg::RA);
    a.nop();

    // ------------------------------------------------------------------------
    // Stage 3 INTC/DMAC handler, thread, semaphore, and scheduler emitters.
    // ------------------------------------------------------------------------
    let lbl_stage_boot_argv = a.new_label();
    emit_stage3_handlers(
        &mut a,
        &s3,
        lbl_restore_context_eret,
        lbl_launcher_wait,
        lbl_stage_boot_argv,
    );

    // ------------------------------------------------------------------------
    // Kernel SIF/CDVDFSV helpers, `LoadExecPS2` (`06h`), `ExecPS2` (`07h`),
    // and standalone `rom0:OSDSYS` disc/ELF launcher.
    // ------------------------------------------------------------------------
    let sif_helpers = emit_kernel_sif_helpers(&mut a, lbl_sys_76, lbl_sys_77, lbl_sys_78);
    emit_sys_07_execps2(&mut a, lbl_sys_07, s3.reset_tables, lbl_launcher_wait);
    emit_sys_06_loadexecps2(
        &mut a,
        lbl_sys_06,
        lbl_sys_07,
        lbl_sys_64,
        lbl_launcher_wait,
        &sif_helpers,
    );
    emit_osdsys_launcher(&mut a, lbl_osdsys, lbl_launcher_wait, lbl_stage_boot_argv, &sif_helpers);

    // ------------------------------------------------------------------------
    // Now all handler labels are bound: emit `lbl_init_table` to populate the
    // 256-entry syscall table at `EE_SYSCALL_TABLE_ADDR` at boot time.
    // ------------------------------------------------------------------------
    let unimpl_addr = a.label_addr(lbl_unimpl).expect("lbl_unimpl bound");
    let installed: &[(usize, Label)] = &[
        (0x01, lbl_sys_01),
        (0x02, lbl_sys_02),
        (0x04, lbl_sys_04),
        (0x06, lbl_sys_06),
        (0x07, lbl_sys_07),
        (0x0D, lbl_sys_0d),
        (0x0E, lbl_sys_0e),
        (0x0F, lbl_sys_0f),
        (0x10, s3.sys_10),
        (0x11, s3.sys_11),
        (0x12, s3.sys_12),
        (0x13, s3.sys_13),
        (0x14, lbl_sys_14),
        (0x15, lbl_sys_15),
        (0x16, lbl_sys_16),
        (0x17, lbl_sys_17),
        (0x18, lbl_sys_18),
        (0x19, lbl_sys_19),
        (0x1A, lbl_sys_14),
        (0x1B, lbl_sys_15),
        (0x1C, lbl_sys_16),
        (0x1D, lbl_sys_17),
        (0x20, s3.sys_20),
        (0x21, s3.sys_21),
        (0x22, s3.sys_22),
        (0x23, s3.sys_23),
        (0x24, s3.sys_24),
        (0x25, s3.sys_25),
        (0x26, s3.sys_26),
        (0x29, s3.sys_29),
        (0x2A, s3.sys_2a),
        (0x2B, s3.sys_2b),
        (0x2C, s3.sys_2c),
        (0x2D, s3.sys_2d),
        (0x2E, s3.sys_2e),
        (0x2F, s3.sys_2f),
        (0x30, s3.sys_30),
        (0x31, s3.sys_30),
        (0x32, s3.sys_32),
        (0x33, s3.sys_33),
        (0x34, s3.sys_34),
        (0x35, s3.sys_35),
        (0x36, s3.sys_35),
        (0x37, s3.sys_37),
        (0x38, s3.sys_37),
        (0x39, s3.sys_39),
        (0x3A, s3.sys_3a),
        (0x3C, s3.sys_3c),
        (0x3D, s3.sys_3d),
        (0x3E, s3.sys_3e),
        (0x40, s3.sys_40),
        (0x41, s3.sys_41),
        (0x42, s3.sys_42),
        (0x43, s3.sys_43),
        (0x44, s3.sys_44),
        (0x45, s3.sys_45),
        (0x46, s3.sys_45),
        (0x47, s3.sys_47),
        (0x48, s3.sys_47),
        (0x4A, lbl_sys_4a),
        (0x4B, lbl_sys_4b),
        (0x64, lbl_sys_64),
        (0x6B, lbl_sys_6b),
        (0x70, lbl_sys_70),
        (0x71, lbl_sys_71),
        (0x73, lbl_sys_73),
        (0x74, lbl_sys_74),
        (0x76, lbl_sys_76),
        (0x77, lbl_sys_77),
        (0x78, lbl_sys_78),
        (0x79, lbl_sys_79),
        (0x7A, lbl_sys_7a),
        (0x7B, lbl_sys_7b),
        (0x7C, lbl_sys_7c),
        (0x7F, lbl_sys_7f),
        (0xFC, lbl_sys_18),
        (0xFD, lbl_sys_18),
        (0xFE, lbl_sys_19),
        (0xFF, lbl_sys_19),
    ];
    let mut syscall_table = [unimpl_addr; EE_SYSCALL_TABLE_LEN];
    for &(num, lbl) in installed {
        syscall_table[num] = a.label_addr(lbl).expect("syscall label bound");
    }

    a.bind(lbl_init_table);
    a.li32(reg::T0, EE_SYSCALL_TABLE_UC);
    a.li32(reg::T1, EE_SYSCALL_TABLE_UC + (EE_SYSCALL_TABLE_LEN as u32) * 4);
    a.li32(reg::T2, unimpl_addr);
    let fill_loop = a.here();
    a.sw(reg::T2, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, fill_loop);
    a.nop();

    a.li32(reg::T0, EE_SYSCALL_TABLE_UC);
    for &(num, _) in installed {
        let addr = syscall_table[num];
        a.li32(reg::T2, addr);
        a.sw(reg::T2, reg::T0, (num * 4) as i16);
    }
    // Clear the 16 out-of-bounds INTC kernel patch slots (`0x120..0x130`).
    a.li32(reg::T0, EE_SYSCALL_TABLE_UC + 0x120 * 4);
    a.li32(reg::T1, EE_SYSCALL_TABLE_UC + 0x130 * 4);
    let clear_intc_patch = a.here();
    a.sw(reg::ZERO, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, clear_intc_patch);
    a.nop();
    a.jr(reg::RA);
    a.nop();

    let boot_ready_addr = a.label_addr(lbl_boot_ready).expect("boot ready bound");
    let launcher_wait_addr = a.label_addr(lbl_launcher_wait).expect("launcher wait bound");
    let image = a.finish();
    assert!(
        image.len() <= (EE_SYSCALL_TABLE_ADDR - EE_KERNEL_BASE) as usize,
        "EE kernel code exceeded 0x10000 bytes (got 0x{:X})",
        image.len()
    );

    EeKernelBuild { image, syscall_table, boot_ready_addr, launcher_wait_addr }
}

/// Internal MIPS helper subroutine labels shared by `LoadExecPS2` (`06h`) and
/// `rom0:OSDSYS`.
struct KernelSifHelpers {
    kernel_sif_init: Label,
    sif_rpc_bind: Label,
    sif_rpc_call: Label,
    cd_search_scratch_path: Label,
    cd_read_sectors: Label,
}

/// Emits EE kernel-space SIF/CDVDFSV RPC helper subroutines using kernel scratch
/// (`0003_8000h..0003_9FFFh`) via uncached KSEG1 (`A003_8000h..`) so DMA buffers
/// remain coherent regardless of D-cache state.
fn emit_kernel_sif_helpers(
    a: &mut Assembler,
    lbl_sys_76: Label,
    lbl_sys_77: Label,
    lbl_sys_78: Label,
) -> KernelSifHelpers {
    let sub_sif_tx = a.new_label();
    let kernel_sif_init = a.new_label();
    let sif_rpc_bind = a.new_label();
    let sif_rpc_call = a.new_label();
    let cd_search_scratch_path = a.new_label();
    let cd_read_sectors = a.new_label();

    // `sub_sif_tx($a0 = len, $a1 = wait_sif0)`:
    // Sends `$a0` descriptors from `SCRATCH_SDD_UC` via `lbl_sys_77`, waits for
    // SIF1 `D6_CHCR.STR == 0`, and when `$a1 != 0` arms SIF0 before transmit and
    // polls `D_STAT` bit 5 until the IOP `REND`/reply arrives.
    a.bind(sub_sif_tx);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);
    a.mov(reg::S0, reg::A1); // wait_sif0
    a.mov(reg::S1, reg::A0); // len

    let tx_no_arm = a.new_label();
    a.beq(reg::S0, reg::ZERO, tx_no_arm);
    a.nop();
    a.li32(reg::T0, EE_D_STAT);
    a.addiu(reg::T1, reg::ZERO, 1 << 5);
    a.sw(reg::T1, reg::T0, 0); // W1C clear stale SIF0 status
    a.jal(lbl_sys_78); // D5_QWC = 0, D5_CHCR = 0x0184
    a.nop();
    a.bind(tx_no_arm);

    a.li32(reg::A0, SCRATCH_SDD_UC);
    a.mov(reg::A1, reg::S1);
    a.jal(lbl_sys_77);
    a.nop();
    a.mov(reg::S1, reg::V0); // transfer ID to wait on

    // Wait for SIF1 transfer completion (`SifDmaStat(id) < 0`), pumping any
    // previously queued chains even when interrupts are masked.
    let wait_sif1 = a.here();
    a.mov(reg::A0, reg::S1);
    a.jal(lbl_sys_76);
    a.nop();
    a.bgez(reg::V0, wait_sif1);
    a.nop();

    let tx_done = a.new_label();
    a.beq(reg::S0, reg::ZERO, tx_done);
    a.nop();
    a.li32(reg::T0, EE_D_STAT);
    let wait_sif0 = a.here();
    a.lw(reg::T1, reg::T0, 0);
    a.andi(reg::T1, reg::T1, 1 << 5);
    a.beq(reg::T1, reg::ZERO, wait_sif0);
    a.nop();
    a.sw(reg::T1, reg::T0, 0); // W1C clear SIF0 status

    a.bind(tx_done);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // `sub_kernel_sif_init()`:
    // Ensures DMAC master enable (`D_CTRL.DMAE = 1`) and sends `SIF_CMD_INIT`
    // (`opt = 0` registering `SCRATCH_SIF0_RECV_PHYS`, then `opt = 1` waiting
    // for IOP's `SET_SREG` SIF0 reply).
    a.bind(kernel_sif_init);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);

    // Wait for any in-flight SIF1 transfer, then reset ring indices and enable DMAC master bit.
    a.li32(reg::T0, EE_D6_CHCR);
    let init_wait_d6 = a.here();
    a.lw(reg::T1, reg::T0, 0);
    a.andi(reg::T1, reg::T1, 0x0100);
    a.bne(reg::T1, reg::ZERO, init_wait_d6);
    a.nop();
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.sw(reg::ZERO, reg::T0, DATA_SIF_HEAD);
    a.sw(reg::ZERO, reg::T0, DATA_SIF_TAIL);
    a.li32(reg::T0, EE_D_CTRL);
    a.lw(reg::T1, reg::T0, 0);
    a.ori(reg::T1, reg::T1, 1);
    a.sw(reg::T1, reg::T0, 0);

    // Clear SMFLG bit 17 (`0x0002_0000`, W1C) so we can unambiguously wait for
    // IOP to process `SIF_CMD_INIT(opt = 0)`.
    a.li32(reg::T0, EE_SIF_SMFLG);
    a.li32(reg::T1, 0x0002_0000);
    a.sw(reg::T1, reg::T0, 0);

    // Build 32-byte `SIF_CMD_INIT(opt = 0, buff = SCRATCH_SIF0_RECV_PHYS)`.
    a.li32(reg::T0, SCRATCH_PKT_TX_UC);
    a.addiu(reg::T1, reg::ZERO, 32);
    a.sw(reg::T1, reg::T0, 0);
    a.sw(reg::ZERO, reg::T0, 4);
    a.li32(reg::T1, SIF_CMD_INIT);
    a.sw(reg::T1, reg::T0, 8);
    a.sw(reg::ZERO, reg::T0, 12); // opt = 0
    a.li32(reg::T1, SCRATCH_SIF0_RECV_PHYS);
    a.sw(reg::T1, reg::T0, 16);
    a.sw(reg::ZERO, reg::T0, 20);
    a.sw(reg::ZERO, reg::T0, 24);
    a.sw(reg::ZERO, reg::T0, 28);

    // Build 1-entry SDD targeting IOP's `SMCOM` receive buffer.
    a.li32(reg::T2, EE_SIF_SMCOM);
    a.lw(reg::T2, reg::T2, 0);
    a.li32(reg::T0, SCRATCH_SDD_UC);
    a.li32(reg::T1, SCRATCH_PKT_TX_PHYS);
    a.sw(reg::T1, reg::T0, 0);
    a.sw(reg::T2, reg::T0, 4);
    a.addiu(reg::T1, reg::ZERO, 32);
    a.sw(reg::T1, reg::T0, 8);
    a.sw(reg::ZERO, reg::T0, 12);

    a.addiu(reg::A0, reg::ZERO, 1);
    a.mov(reg::A1, reg::ZERO);
    a.jal(sub_sif_tx);
    a.nop();

    // Poll `SMFLG & 0x0002_0000` until IOP acknowledges `opt = 0`.
    a.li32(reg::T0, EE_SIF_SMFLG);
    a.li32(reg::T2, 0x0002_0000);
    let wait_opt0 = a.here();
    a.lw(reg::T1, reg::T0, 0);
    a.and(reg::T1, reg::T1, reg::T2);
    a.beq(reg::T1, reg::ZERO, wait_opt0);
    a.nop();

    // Send `SIF_CMD_INIT(opt = 1)` and wait for IOP's SIF0 `SET_SREG` reply.
    a.li32(reg::T0, SCRATCH_PKT_TX_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, 12); // opt = 1
    a.addiu(reg::A0, reg::ZERO, 1);
    a.addiu(reg::A1, reg::ZERO, 1);
    a.jal(sub_sif_tx);
    a.nop();

    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // `sub_sif_rpc_bind($a0 = sid) -> ($v0 = server, $v1 = buff)`.
    a.bind(sif_rpc_bind);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);

    a.li32(reg::T0, SCRATCH_PKT_TX_UC);
    a.addiu(reg::T1, reg::ZERO, 48);
    a.sw(reg::T1, reg::T0, 0);
    a.sw(reg::ZERO, reg::T0, 4);
    a.li32(reg::T1, SIF_CMD_RPC_BIND);
    a.sw(reg::T1, reg::T0, 8);
    a.sw(reg::ZERO, reg::T0, 12);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, 16); // rec_id
    a.li32(reg::T2, SCRATCH_PKT_TX_PHYS);
    a.sw(reg::T2, reg::T0, 20); // pkt_addr
    a.sw(reg::T1, reg::T0, 24); // rpc_id
    a.li32(reg::T2, EE_LOADEXEC_SCRATCH_PHYS + 0x600);
    a.sw(reg::T2, reg::T0, 28); // client
    a.sw(reg::A0, reg::T0, 32); // sid
    a.sw(reg::ZERO, reg::T0, 36);
    a.sw(reg::ZERO, reg::T0, 40);
    a.sw(reg::ZERO, reg::T0, 44);

    a.li32(reg::T2, EE_SIF_SMCOM);
    a.lw(reg::T2, reg::T2, 0);
    a.li32(reg::T0, SCRATCH_SDD_UC);
    a.li32(reg::T1, SCRATCH_PKT_TX_PHYS);
    a.sw(reg::T1, reg::T0, 0);
    a.sw(reg::T2, reg::T0, 4);
    a.addiu(reg::T1, reg::ZERO, 48);
    a.sw(reg::T1, reg::T0, 8);
    a.sw(reg::ZERO, reg::T0, 12);

    a.addiu(reg::A0, reg::ZERO, 1);
    a.addiu(reg::A1, reg::ZERO, 1);
    a.jal(sub_sif_tx);
    a.nop();

    a.li32(reg::T0, SCRATCH_SIF0_RECV_UC);
    a.lw(reg::V0, reg::T0, 36); // REND.server
    a.lw(reg::V1, reg::T0, 40); // REND.buff
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // `sub_sif_rpc_call($a0 = server, $a1 = iop_buff, $a2 = fno, $a3 = send_size, $t0 = recv_size)`:
    // Sends payload from `SCRATCH_PAYLOAD_PHYS` and receives reply into `SCRATCH_REPLY_PHYS`.
    a.bind(sif_rpc_call);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);

    a.li32(reg::T1, SCRATCH_PKT_TX_UC);
    a.addiu(reg::T2, reg::ZERO, 64);
    a.sw(reg::T2, reg::T1, 0);
    a.sw(reg::ZERO, reg::T1, 4);
    a.li32(reg::T2, SIF_CMD_RPC_CALL);
    a.sw(reg::T2, reg::T1, 8);
    a.sw(reg::ZERO, reg::T1, 12);
    a.addiu(reg::T2, reg::ZERO, 2);
    a.sw(reg::T2, reg::T1, 16); // rec_id
    a.li32(reg::T3, SCRATCH_PKT_TX_PHYS);
    a.sw(reg::T3, reg::T1, 20); // pkt_addr
    a.sw(reg::T2, reg::T1, 24); // rpc_id
    a.li32(reg::T3, EE_LOADEXEC_SCRATCH_PHYS + 0x600);
    a.sw(reg::T3, reg::T1, 28); // client
    a.sw(reg::A2, reg::T1, 32); // rpc_number (fno)
    a.sw(reg::A3, reg::T1, 36); // send_size
    a.li32(reg::T3, SCRATCH_REPLY_PHYS);
    a.sw(reg::T3, reg::T1, 40); // receive
    a.sw(reg::T0, reg::T1, 44); // recv_size
    a.sw(reg::ZERO, reg::T1, 48); // rmode
    a.sw(reg::A0, reg::T1, 52); // server
    a.sw(reg::ZERO, reg::T1, 56);
    a.sw(reg::ZERO, reg::T1, 60);

    a.li32(reg::T2, EE_SIF_SMCOM);
    a.lw(reg::T2, reg::T2, 0);
    a.li32(reg::T1, SCRATCH_SDD_UC);
    // Descriptor 0: payload -> iop_buff
    a.li32(reg::T3, SCRATCH_PAYLOAD_PHYS);
    a.sw(reg::T3, reg::T1, 0);
    a.sw(reg::A1, reg::T1, 4);
    a.sw(reg::A3, reg::T1, 8);
    a.sw(reg::ZERO, reg::T1, 12);
    // Descriptor 1: CALL packet -> IOP SMCOM
    a.li32(reg::T3, SCRATCH_PKT_TX_PHYS);
    a.sw(reg::T3, reg::T1, 16);
    a.sw(reg::T2, reg::T1, 20);
    a.addiu(reg::T3, reg::ZERO, 64);
    a.sw(reg::T3, reg::T1, 24);
    a.sw(reg::ZERO, reg::T1, 28);

    a.addiu(reg::A0, reg::ZERO, 2);
    a.addiu(reg::A1, reg::ZERO, 1);
    a.jal(sub_sif_tx);
    a.nop();

    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // `sub_cd_search_scratch_path() -> $v0 = found (1/0)`:
    // Calls `CDVDFSV` `80000597h` using the short wire (`send_size = 292 < 296`)
    // with path from `SCRATCH_PATH_UC`, leaving `{ lsn (+0), size (+4), ..., found (+32) }`
    // in `SCRATCH_REPLY_UC`.
    a.bind(cd_search_scratch_path);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);

    // Zero the 36-byte `sceCdlFILE` prefix in `SCRATCH_PAYLOAD_UC`.
    a.li32(reg::T0, SCRATCH_PAYLOAD_UC);
    a.addiu(reg::T1, reg::T0, 36);
    let zero_hdr = a.here();
    a.sw(reg::ZERO, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, zero_hdr);
    a.nop();

    // Copy up to 255 bytes + NUL from `SCRATCH_PATH_UC` into `SCRATCH_PAYLOAD_UC + 36`.
    a.li32(reg::T0, SCRATCH_PATH_UC);
    a.li32(reg::T1, SCRATCH_PAYLOAD_UC + 36);
    a.addiu(reg::T2, reg::ZERO, 255);
    let cp_path_done = a.new_label();
    let cp_path = a.here();
    a.lbu(reg::T3, reg::T0, 0);
    a.beq(reg::T3, reg::ZERO, cp_path_done);
    a.nop();
    a.sb(reg::T3, reg::T1, 0);
    a.addiu(reg::T0, reg::T0, 1);
    a.addiu(reg::T1, reg::T1, 1);
    a.addiu(reg::T2, reg::T2, -1);
    a.bne(reg::T2, reg::ZERO, cp_path);
    a.nop();
    a.bind(cp_path_done);
    a.sb(reg::ZERO, reg::T1, 0);

    a.li32(reg::A0, SID_CDVDFSV_SEARCH);
    a.jal(sif_rpc_bind);
    a.nop();
    let srch_ret = a.new_label();
    a.beq(reg::V0, reg::ZERO, srch_ret);
    a.nop();

    a.mov(reg::A0, reg::V0);
    a.mov(reg::A1, reg::V1);
    a.mov(reg::A2, reg::ZERO);
    a.addiu(reg::A3, reg::ZERO, 292); // < 296 -> short wire returning found at +32
    a.addiu(reg::T0, reg::ZERO, 48);
    a.jal(sif_rpc_call);
    a.nop();

    a.li32(reg::T0, SCRATCH_REPLY_UC);
    a.lw(reg::V0, reg::T0, 32); // found (1 / 0)
    a.bind(srch_ret);
    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // `sub_cd_read_sectors($a0 = lsn, $a1 = sectors, $a2 = ee_phys_dst) -> $v0 = 1 | 0`:
    // Calls `CDVDFSV` `80000595h` `fno = 01h` (`sceCdRead`), DMAing sectors to `ee_phys_dst`.
    a.bind(cd_read_sectors);
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);
    a.sw(reg::S2, reg::SP, 12);
    a.mov(reg::S0, reg::A0); // lsn
    a.mov(reg::S1, reg::A1); // sectors
    a.mov(reg::S2, reg::A2); // ee_phys_dst

    a.li32(reg::A0, SID_CDVDFSV_NCMD);
    a.jal(sif_rpc_bind);
    a.nop();
    let rd_ret = a.new_label();
    a.beq(reg::V0, reg::ZERO, rd_ret);
    a.nop();

    a.li32(reg::T0, SCRATCH_PAYLOAD_UC);
    a.sw(reg::S0, reg::T0, 0); // lbn
    a.sw(reg::S1, reg::T0, 4); // sectors
    a.sw(reg::S2, reg::T0, 8); // ee_buf (physical)
    a.sw(reg::ZERO, reg::T0, 12);

    a.mov(reg::A0, reg::V0);
    a.mov(reg::A1, reg::V1);
    a.addiu(reg::A2, reg::ZERO, 1); // fno = 01h sceCdRead
    a.addiu(reg::A3, reg::ZERO, 32);
    a.addiu(reg::T0, reg::ZERO, 16);
    a.jal(sif_rpc_call);
    a.nop();
    a.addiu(reg::V0, reg::ZERO, 1);

    a.bind(rd_ret);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.lw(reg::S2, reg::SP, 12);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    KernelSifHelpers {
        kernel_sif_init,
        sif_rpc_bind,
        sif_rpc_call,
        cd_search_scratch_path,
        cd_read_sectors,
    }
}

/// Emits EE syscall `07h` (`ExecPS2($a0 = entry, $a1 = gp, $a2 = argc, $a3 = argv)`).
///
/// Resets Stage 3 thread/semaphore/handler tables and user kernel scalars,
/// seeds TCB 0 (`EENULL`) and TCB 1 (main thread), zeroes all user GPRs except
/// `$a0 = argc`, `$a1 = argv`, `$gp = gp`, `$sp = 01FF_0000h`, and
/// `$ra = launcher_wait_addr`, then `ERET`s cleanly into `entry` (`ps2tek`,
/// "BIOS EE Syscalls" `07h`). Never returns.
fn emit_sys_07_execps2(
    a: &mut Assembler,
    lbl_sys_07: Label,
    lbl_reset_tables: Label,
    lbl_launcher_wait: Label,
) {
    a.bind(lbl_sys_07);
    a.mov(reg::S0, reg::A0); // entry
    a.mov(reg::S1, reg::A1); // gp
    a.mov(reg::S2, reg::A2); // argc
    a.mov(reg::S3, reg::A3); // argv

    // Re-initialize Stage 3 tables (TCBs 0..255, 128 ready queues, 256 semas,
    // INTC & DMAC handler chains, TCB 0 & TCB 1); preserves `$s0..$s3` & SREGs.
    a.jal(lbl_reset_tables);
    a.nop();

    // Reset user kernel scalar state.
    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.sw(reg::ZERO, reg::T0, DATA_SAVED_USER_SP);
    a.sw(reg::ZERO, reg::T0, DATA_NEG_SAVED_RA);
    a.li32(reg::T1, EE_DEFAULT_MAIN_SP);
    a.sw(reg::T1, reg::T0, DATA_MAIN_STACK_BASE);
    a.sw(reg::T1, reg::T0, DATA_HEAP_END);
    a.sw(reg::ZERO, reg::T0, DATA_VSYNC_FLAG_PTR);
    a.sw(reg::ZERO, reg::T0, DATA_VSYNC_CSR_PTR);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_CUR_TID);
    a.sw(reg::ZERO, reg::T0, DATA_NEED_RESCHED);
    a.sw(reg::T1, reg::T0, DATA_NEXT_HANDLER_ID);
    a.sw(reg::ZERO, reg::T0, DATA_IRQ_RESCHED);
    a.sw(reg::ZERO, reg::T0, DATA_IRQ_DEPTH);

    // Seed TCB 1 (`entry`, `gp`, `argc`, `argv`).
    a.li32(reg::T0, EE_TCB_TABLE_UC + EE_TCB_SIZE);
    a.sw(reg::S0, reg::T0, TCB_FUNC);
    a.sw(reg::S0, reg::T0, TCB_ENTRY_FUNC);
    a.sw(reg::S1, reg::T0, TCB_GP);
    a.sw(reg::S2, reg::T0, TCB_ARGC);
    a.sw(reg::S3, reg::T0, TCB_ARGV);

    // Set COP0.EPC = entry and COP0.Status = EE_BOOT_STATUS | EXL so ERET
    // clears EXL and enters user `entry` with interrupts enabled.
    a.mtc0(reg::S0, cop0::EPC);
    a.li32(reg::T0, EE_BOOT_STATUS | 0x0002);
    a.mtc0(reg::T0, cop0::STATUS);
    a.sync();

    a.mthi(reg::ZERO);
    a.mtlo(reg::ZERO);
    a.mthi1(reg::ZERO);
    a.mtlo1(reg::ZERO);
    a.mtsa(reg::ZERO);

    // Zero a 16-byte quadword at `EE_SYSCALL_FRAME_ADDR` so `lq` clears all 128 bits.
    a.li32(reg::K0, EE_SYSCALL_FRAME_UC);
    a.sw(reg::ZERO, reg::K0, 0);
    a.sw(reg::ZERO, reg::K0, 4);
    a.sw(reg::ZERO, reg::K0, 8);
    a.sw(reg::ZERO, reg::K0, 12);

    for &r in &[
        reg::AT,
        reg::V0,
        reg::V1,
        reg::A0,
        reg::A1,
        reg::A2,
        reg::A3,
        reg::T0,
        reg::T1,
        reg::T2,
        reg::T3,
        reg::T4,
        reg::T5,
        reg::T6,
        reg::T7,
        reg::S4,
        reg::S5,
        reg::S6,
        reg::S7,
        reg::T8,
        reg::T9,
        reg::K1,
        reg::GP,
        reg::SP,
        reg::FP,
        reg::RA,
    ] {
        a.lq(r, reg::K0, 0);
    }

    a.mov(reg::A0, reg::S2); // argc
    a.mov(reg::A1, reg::S3); // argv
    a.mov(reg::GP, reg::S1); // gp
    a.li32(reg::SP, EE_DEFAULT_MAIN_SP);
    let launcher_wait_addr = a.label_addr(lbl_launcher_wait).expect("launcher wait bound");
    a.li32(reg::RA, launcher_wait_addr);

    a.lq(reg::S0, reg::K0, 0);
    a.lq(reg::S1, reg::K0, 0);
    a.lq(reg::S2, reg::K0, 0);
    a.lq(reg::S3, reg::K0, 0);
    a.lq(reg::K0, reg::K0, 0);

    a.eret();
    a.nop();
}

/// Emits EE syscall `06h` (`LoadExecPS2($a0 = path, $a1 = argc, $a2 = argv)`).
///
/// Copies `path` into EE kernel scratch (`8003_8000h`), safely stages
/// `(argc, argv)` into top user RAM (`01FF_E000h..01FF_FFFFh`), reads the ELF
/// from disc via real IOP `CDVDFSV` SIF RPCs (`80000592h`, `80000597h`,
/// `80000595h`), validates and loads all `PT_LOAD` segments + zeroes BSS,
/// flushes D-cache and I-cache, and chains directly into `07h` (`ExecPS2`).
fn emit_sys_06_loadexecps2(
    a: &mut Assembler,
    lbl_sys_06: Label,
    lbl_sys_07: Label,
    lbl_sys_64: Label,
    lbl_launcher_wait: Label,
    sif: &KernelSifHelpers,
) {
    a.bind(lbl_sys_06);
    let fail = a.new_label();

    // 1. Copy `path` (up to 255 bytes + NUL) into `SCRATCH_PATH_UC`.
    a.beq(reg::A0, reg::ZERO, fail);
    a.nop();
    a.li32(reg::T0, SCRATCH_PATH_UC);
    let path_copied = a.new_label();
    a.beq(reg::A0, reg::T0, path_copied);
    a.nop();
    a.mov(reg::T1, reg::A0);
    a.addiu(reg::T2, reg::ZERO, 255);
    let path_loop = a.here();
    let path_end = a.new_label();
    a.lbu(reg::T3, reg::T1, 0);
    a.beq(reg::T3, reg::ZERO, path_end);
    a.nop();
    a.sb(reg::T3, reg::T0, 0);
    a.addiu(reg::T1, reg::T1, 1);
    a.addiu(reg::T0, reg::T0, 1);
    a.addiu(reg::T2, reg::T2, -1);
    a.bne(reg::T2, reg::ZERO, path_loop);
    a.nop();
    a.bind(path_end);
    a.sb(reg::ZERO, reg::T0, 0);
    a.bind(path_copied);

    // Reject empty path.
    a.li32(reg::T0, SCRATCH_PATH_UC);
    a.lbu(reg::T1, reg::T0, 0);
    a.beq(reg::T1, reg::ZERO, fail);
    a.nop();

    // 2. Stage `(argc = $a1, argv = $a2)` into `SCRATCH_ARGV_TMP_K0` first (so
    //    caller-provided pointers anywhere in user RAM cannot self-overlap),
    //    then copy to reserved top user RAM `EE_ARGV_STAGE_K0` (`01FF_F000h..01FF_FFFFh`).
    //    When the caller passes `argc <= 0` or `argv == NULL` (e.g. `SLUS-20374`
    //    `SCE_DD.ELF` chaining after `InitTLB` unmaps `0000_0000h..0007_FFFFh`),
    //    stage `[path]` (`argc = 1`, `argv = [path_copy, NULL]`) so the loaded
    //    ELF never receives a NULL `argv[0]`.
    a.mov(reg::S6, reg::ZERO); // staged_argc
    a.mov(reg::S7, reg::ZERO); // staged_argv
    let argv_default_path = a.new_label();
    let argv_have_list = a.new_label();
    a.blez(reg::A1, argv_default_path);
    a.nop();
    a.bne(reg::A2, reg::ZERO, argv_have_list);
    a.nop();
    a.bind(argv_default_path);
    a.li32(reg::T0, SCRATCH_ARGV_PTR_UC);
    a.li32(reg::T1, SCRATCH_PATH_UC);
    a.sw(reg::T1, reg::T0, 0);
    a.sw(reg::ZERO, reg::T0, 4);
    a.addiu(reg::A1, reg::ZERO, 1);
    a.mov(reg::A2, reg::T0);
    a.bind(argv_have_list);

    // Clamp `argc` to 64 entries so the pointer table is at most 260 bytes.
    a.mov(reg::S6, reg::A1);
    a.sltiu(reg::T0, reg::S6, 65);
    let argc_ok = a.new_label();
    a.bne(reg::T0, reg::ZERO, argc_ok);
    a.nop();
    a.addiu(reg::S6, reg::ZERO, 64);
    a.bind(argc_ok);

    a.li32(reg::S7, EE_ARGV_STAGE_USER);
    a.addiu(reg::T3, reg::S6, 1);
    a.sll(reg::T3, reg::T3, 2); // str_off = (argc + 1) * 4

    a.mov(reg::T0, reg::ZERO); // i = 0
    a.li32(reg::T8, SCRATCH_ARGV_TMP_K0);
    let argv_loop = a.here();
    let argv_next = a.new_label();
    a.sll(reg::T4, reg::T0, 2);
    a.addu(reg::T5, reg::A2, reg::T4);
    a.lw(reg::T1, reg::T5, 0); // src_ptr = argv[i]
    a.addu(reg::T6, reg::T8, reg::T4); // &tmp_ptrs[i]
    let argv_null_entry = a.new_label();
    a.beq(reg::T1, reg::ZERO, argv_null_entry);
    a.nop();

    // Store user-mode pointer `EE_ARGV_STAGE_USER + str_off` into `tmp_ptrs[i]`.
    a.addu(reg::T7, reg::S7, reg::T3);
    a.sw(reg::T7, reg::T6, 0);

    // Copy string bytes up to `EE_ARGV_STAGE_MAX - 1`.
    let str_copy_done = a.new_label();
    let str_copy_loop = a.here();
    a.sltiu(reg::T5, reg::T3, (EE_ARGV_STAGE_MAX - 1) as i16);
    a.beq(reg::T5, reg::ZERO, str_copy_done);
    a.nop();
    a.lbu(reg::T2, reg::T1, 0);
    a.beq(reg::T2, reg::ZERO, str_copy_done);
    a.nop();
    a.addu(reg::T5, reg::T8, reg::T3);
    a.sb(reg::T2, reg::T5, 0);
    a.addiu(reg::T1, reg::T1, 1);
    a.addiu(reg::T3, reg::T3, 1);
    a.beq(reg::ZERO, reg::ZERO, str_copy_loop);
    a.nop();

    a.bind(str_copy_done);
    a.addu(reg::T5, reg::T8, reg::T3);
    a.sb(reg::ZERO, reg::T5, 0);
    a.sltiu(reg::T5, reg::T3, (EE_ARGV_STAGE_MAX - 1) as i16);
    a.beq(reg::T5, reg::ZERO, argv_next);
    a.nop();
    a.addiu(reg::T3, reg::T3, 1);
    a.beq(reg::ZERO, reg::ZERO, argv_next);
    a.nop();

    a.bind(argv_null_entry);
    a.sw(reg::ZERO, reg::T6, 0);

    a.bind(argv_next);
    a.addiu(reg::T0, reg::T0, 1);
    a.bne(reg::T0, reg::S6, argv_loop);
    a.nop();

    // Trailing NULL pointer `argv[argc] = 0`.
    a.sll(reg::T4, reg::S6, 2);
    a.addu(reg::T6, reg::T8, reg::T4);
    a.sw(reg::ZERO, reg::T6, 0);

    // Copy staged block (`$t3 + 1` bytes, <= `EE_ARGV_STAGE_MAX`) to `EE_ARGV_STAGE_K0`.
    a.mov(reg::T0, reg::T8);
    a.li32(reg::T1, EE_ARGV_STAGE_K0);
    a.addiu(reg::T3, reg::T3, 1);
    a.addu(reg::T2, reg::T8, reg::T3);
    let argv_commit = a.here();
    a.lbu(reg::T4, reg::T0, 0);
    a.sb(reg::T4, reg::T1, 0);
    a.addiu(reg::T0, reg::T0, 1);
    a.addiu(reg::T1, reg::T1, 1);
    a.bne(reg::T0, reg::T2, argv_commit);
    a.nop();

    // 3. Initialize SIF0/SIF1 (`SIF_CMD_INIT` opt=0 & opt=1) and `CDVDFSV` Init (`80000592h`).
    a.jal(sif.kernel_sif_init);
    a.nop();
    a.li32(reg::A0, SID_CDVDFSV_INIT);
    a.jal(sif.sif_rpc_bind);
    a.nop();
    let skip_cd_init = a.new_label();
    a.beq(reg::V0, reg::ZERO, skip_cd_init);
    a.nop();
    a.li32(reg::T0, SCRATCH_PAYLOAD_UC);
    a.sw(reg::ZERO, reg::T0, 0);
    a.mov(reg::A0, reg::V0);
    a.mov(reg::A1, reg::V1);
    a.mov(reg::A2, reg::ZERO);
    a.addiu(reg::A3, reg::ZERO, 16);
    a.addiu(reg::T0, reg::ZERO, 16);
    a.jal(sif.sif_rpc_call);
    a.nop();
    a.bind(skip_cd_init);

    // 4. Search `path` via `CDVDFSV` `80000597h` short wire.
    a.jal(sif.cd_search_scratch_path);
    a.nop();
    a.beq(reg::V0, reg::ZERO, fail);
    a.nop();

    a.li32(reg::T0, SCRATCH_REPLY_UC);
    a.lw(reg::S0, reg::T0, 0); // lsn
    a.lw(reg::S1, reg::T0, 4); // file_size
    a.sltiu(reg::T1, reg::S1, 52); // must hold at least 52-byte ELF32 header
    a.bne(reg::T1, reg::ZERO, fail);
    a.nop();
    a.li32(reg::T1, 0x01EB_0000); // max ELF size leaving room below 01FC_0000h
    a.sltu(reg::T2, reg::T1, reg::S1);
    a.bne(reg::T2, reg::ZERO, fail);
    a.nop();

    // 5. Compute high EE RAM staging buffer `(0x01FC_0000 - aligned_size) & !0xFFF`
    //    and DMA ELF sectors from disc via `CDVDFSV` `80000595h` `fno = 01h`.
    a.addiu(reg::T1, reg::S1, 2047);
    a.srl(reg::T1, reg::T1, 11); // sectors = ceil(file_size / 2048)
    a.sll(reg::T2, reg::T1, 11); // aligned_size = sectors * 2048
    a.li32(reg::T3, 0x01FC_0000);
    a.subu(reg::S2, reg::T3, reg::T2);
    a.li32(reg::T3, 0xFFFF_F000);
    a.and(reg::S2, reg::S2, reg::T3); // staging_phys
    a.li32(reg::T3, 0x0010_0000);
    a.sltu(reg::T4, reg::S2, reg::T3);
    a.bne(reg::T4, reg::ZERO, fail);
    a.nop();

    a.mov(reg::A0, reg::S0); // lsn
    a.mov(reg::A1, reg::T1); // sectors
    a.mov(reg::A2, reg::S2); // staging_phys
    a.jal(sif.cd_read_sectors);
    a.nop();
    a.beq(reg::V0, reg::ZERO, fail);
    a.nop();

    // 6. Validate ELF32 little-endian MIPS executable header (`\x7FELF`,
    //    `ELFCLASS32`, `ELFDATA2LSB`, `ET_EXEC`, `EM_MIPS`) via KSEG1 view.
    a.li32(reg::T0, 0xA000_0000);
    a.or(reg::S0, reg::S2, reg::T0); // elf_base (KSEG1 uncached)

    a.lw(reg::T0, reg::S0, 0);
    a.li32(reg::T1, 0x464C_457F); // "\x7FELF"
    a.bne(reg::T0, reg::T1, fail);
    a.nop();
    a.lbu(reg::T0, reg::S0, 4); // EI_CLASS == 1 (ELFCLASS32)
    a.addiu(reg::T1, reg::ZERO, 1);
    a.bne(reg::T0, reg::T1, fail);
    a.nop();
    a.lbu(reg::T0, reg::S0, 5); // EI_DATA == 1 (ELFDATA2LSB)
    a.bne(reg::T0, reg::T1, fail);
    a.nop();
    a.lhu(reg::T0, reg::S0, 16); // e_type == 2 (ET_EXEC)
    a.addiu(reg::T1, reg::ZERO, 2);
    a.bne(reg::T0, reg::T1, fail);
    a.nop();
    a.lhu(reg::T0, reg::S0, 18); // e_machine == 8 (EM_MIPS)
    a.addiu(reg::T1, reg::ZERO, 8);
    a.bne(reg::T0, reg::T1, fail);
    a.nop();

    a.lw(reg::S2, reg::S0, 24); // e_entry
    a.lw(reg::S3, reg::S0, 28); // e_phoff
    a.lhu(reg::S4, reg::S0, 42); // e_phentsize
    a.lhu(reg::S5, reg::S0, 44); // e_phnum
    a.sltiu(reg::T0, reg::S4, 32);
    a.bne(reg::T0, reg::ZERO, fail);
    a.nop();
    a.beq(reg::S5, reg::ZERO, fail);
    a.nop();

    // 7. Walk all `PT_LOAD` (`p_type == 1`) program headers: copy `p_filesz`
    //    bytes to `0x8000_0000 | (p_vaddr & 0x01FF_FFFF)` and zero BSS.
    let ph_loop = a.here();
    let ph_next = a.new_label();

    // Bounds check: `e_phoff + 32 <= file_size` (and no u32 wrap).
    a.addiu(reg::T0, reg::S3, 32);
    a.sltu(reg::T1, reg::T0, reg::S3);
    a.bne(reg::T1, reg::ZERO, fail);
    a.nop();
    a.sltu(reg::T1, reg::S1, reg::T0);
    a.bne(reg::T1, reg::ZERO, fail);
    a.nop();

    a.addu(reg::T9, reg::S0, reg::S3); // ph ptr
    a.lw(reg::T0, reg::T9, 0); // p_type
    a.addiu(reg::T1, reg::ZERO, 1); // PT_LOAD
    a.bne(reg::T0, reg::T1, ph_next);
    a.nop();

    a.lw(reg::T1, reg::T9, 4); // p_offset
    a.lw(reg::T2, reg::T9, 8); // p_vaddr
    a.lw(reg::T3, reg::T9, 16); // p_filesz
    a.lw(reg::T4, reg::T9, 20); // p_memsz
    // Validate `p_filesz <= p_memsz` and `p_offset + p_filesz <= file_size`.
    a.sltu(reg::T0, reg::T4, reg::T3);
    a.bne(reg::T0, reg::ZERO, fail);
    a.nop();
    a.addu(reg::T0, reg::T1, reg::T3);
    a.sltu(reg::T5, reg::T0, reg::T1);
    a.bne(reg::T5, reg::ZERO, fail);
    a.nop();
    a.sltu(reg::T5, reg::S1, reg::T0);
    a.bne(reg::T5, reg::ZERO, fail);
    a.nop();

    a.addu(reg::T5, reg::S0, reg::T1); // src = elf_base + p_offset
    // Keep Scratchpad `PT_LOAD` targets (`7000_0000h..7000_3FFFh`) intact; map
    // main-RAM targets via KSEG0 (`8000_0000h | (p_vaddr & 01FF_FFFFh)`).
    let ph_not_spr = a.new_label();
    let ph_dst_ready = a.new_label();
    a.li32(reg::T6, 0xFFFF_C000);
    a.and(reg::T7, reg::T2, reg::T6);
    a.li32(reg::T6, 0x7000_0000);
    a.bne(reg::T7, reg::T6, ph_not_spr);
    a.nop();
    a.mov(reg::T6, reg::T2);
    a.beq(reg::ZERO, reg::ZERO, ph_dst_ready);
    a.nop();
    a.bind(ph_not_spr);
    a.li32(reg::T6, 0x01FF_FFFF);
    a.and(reg::T6, reg::T2, reg::T6);
    a.li32(reg::T7, EE_KERNEL_BASE);
    a.or(reg::T6, reg::T6, reg::T7); // dst = 0x8000_0000 | (p_vaddr & 0x01FF_FFFF)
    a.bind(ph_dst_ready);
    a.subu(reg::T4, reg::T4, reg::T3); // bss_len = p_memsz - p_filesz

    // Copy `p_filesz` (`$t3`) bytes (4-byte word fast path when aligned).
    let copy_bytes = a.new_label();
    let copy_done = a.new_label();
    a.or(reg::T0, reg::T5, reg::T6);
    a.andi(reg::T0, reg::T0, 3);
    a.bne(reg::T0, reg::ZERO, copy_bytes);
    a.nop();
    let copy_words = a.here();
    a.sltiu(reg::T0, reg::T3, 4);
    a.bne(reg::T0, reg::ZERO, copy_bytes);
    a.nop();
    a.lw(reg::T7, reg::T5, 0);
    a.sw(reg::T7, reg::T6, 0);
    a.addiu(reg::T5, reg::T5, 4);
    a.addiu(reg::T6, reg::T6, 4);
    a.addiu(reg::T3, reg::T3, -4);
    a.beq(reg::ZERO, reg::ZERO, copy_words);
    a.nop();

    a.bind(copy_bytes);
    a.beq(reg::T3, reg::ZERO, copy_done);
    a.nop();
    let copy_b_loop = a.here();
    a.lbu(reg::T7, reg::T5, 0);
    a.sb(reg::T7, reg::T6, 0);
    a.addiu(reg::T5, reg::T5, 1);
    a.addiu(reg::T6, reg::T6, 1);
    a.addiu(reg::T3, reg::T3, -1);
    a.bne(reg::T3, reg::ZERO, copy_b_loop);
    a.nop();
    a.bind(copy_done);

    // Zero `bss_len` (`$t4`) bytes at `$t6` (word fast path when aligned).
    let bss_bytes = a.new_label();
    let bss_done = a.new_label();
    a.andi(reg::T0, reg::T6, 3);
    a.bne(reg::T0, reg::ZERO, bss_bytes);
    a.nop();
    let bss_words = a.here();
    a.sltiu(reg::T0, reg::T4, 4);
    a.bne(reg::T0, reg::ZERO, bss_bytes);
    a.nop();
    a.sw(reg::ZERO, reg::T6, 0);
    a.addiu(reg::T6, reg::T6, 4);
    a.addiu(reg::T4, reg::T4, -4);
    a.beq(reg::ZERO, reg::ZERO, bss_words);
    a.nop();

    a.bind(bss_bytes);
    a.beq(reg::T4, reg::ZERO, bss_done);
    a.nop();
    let bss_b_loop = a.here();
    a.sb(reg::ZERO, reg::T6, 0);
    a.addiu(reg::T6, reg::T6, 1);
    a.addiu(reg::T4, reg::T4, -1);
    a.bne(reg::T4, reg::ZERO, bss_b_loop);
    a.nop();
    a.bind(bss_done);

    a.bind(ph_next);
    a.addu(reg::S3, reg::S3, reg::S4);
    a.addiu(reg::S5, reg::S5, -1);
    a.bne(reg::S5, reg::ZERO, ph_loop);
    a.nop();

    // 8. Flush caches (`64h(0)` D-cache writeback+invalidate, `64h(2)` I-cache invalidate).
    a.mov(reg::A0, reg::ZERO);
    a.jal(lbl_sys_64);
    a.nop();
    a.addiu(reg::A0, reg::ZERO, 2);
    a.jal(lbl_sys_64);
    a.nop();

    // 9. Chain directly into `07h` (`ExecPS2(e_entry, 0, staged_argc, staged_argv)`).
    a.mov(reg::A0, reg::S2);
    a.mov(reg::A1, reg::ZERO);
    a.mov(reg::A2, reg::S6);
    a.mov(reg::A3, reg::S7);
    a.j(lbl_sys_07);
    a.nop();

    a.bind(fail);
    a.j(lbl_launcher_wait);
    a.nop();
}

/// Emits the shared disc `BOOT2` lookup subroutine, the lazy `SYSCALL 3Ch`
/// `argv[0]` staging helper (`lbl_stage_boot_argv`), and the standalone
/// `rom0:OSDSYS` minimal disc/ELF launcher entered on cold boot immediately
/// after `boot_ready_addr`.
///
/// 1. Queries `CDVDFSV` `80000593h` `fno = 03h` (`sceCdGetDiskType`); if `0`
///    (no disc), returns `0` immediately without spinning up the drive.
/// 2. Searches `\SYSTEM.CNF;1` via `80000597h` and reads 1 sector via `80000595h`.
/// 3. Parses `BOOT2 = <path>` line-by-line (case-insensitive key, ASCII whitespace
///    trimmed, ignores PS1 `BOOT`-only configs) into `SCRATCH_PATH_UC`.
/// 4. `rom0:OSDSYS` invokes `SYSCALL 06h` (`LoadExecPS2(boot2_path, 1, &boot2_ptr)`);
///    `lbl_stage_boot_argv` stages `{ SCRATCH_PATH_UC, 0 }` into the current TCB
///    and restores clean post-boot EE DMAC/SIF state.
fn emit_osdsys_launcher(
    a: &mut Assembler,
    lbl_osdsys: Label,
    lbl_launcher_wait: Label,
    lbl_stage_boot_argv: Label,
    sif: &KernelSifHelpers,
) {
    let sub_find_disc_boot2 = a.new_label();

    // `sub_find_disc_boot2() -> $v0 = 1 (SCRATCH_PATH_UC populated) | 0`.
    a.bind(sub_find_disc_boot2);
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::RA, reg::SP, 0);
    a.sw(reg::S0, reg::SP, 4);
    a.sw(reg::S1, reg::SP, 8);
    let boot2_miss = a.new_label();
    let boot2_ret = a.new_label();

    // 1. Initialize SIF0/SIF1 and query `sceCdGetDiskType` (`80000593h`, `fno = 03h`).
    a.jal(sif.kernel_sif_init);
    a.nop();
    a.li32(reg::A0, SID_CDVDFSV_SCMD);
    a.jal(sif.sif_rpc_bind);
    a.nop();
    a.beq(reg::V0, reg::ZERO, boot2_miss);
    a.nop();

    a.li32(reg::T0, SCRATCH_PAYLOAD_UC);
    a.sw(reg::ZERO, reg::T0, 0);
    a.mov(reg::A0, reg::V0);
    a.mov(reg::A1, reg::V1);
    a.addiu(reg::A2, reg::ZERO, 0x03); // fno = 03h sceCdGetDiskType
    a.addiu(reg::A3, reg::ZERO, 16);
    a.addiu(reg::T0, reg::ZERO, 16);
    a.jal(sif.sif_rpc_call);
    a.nop();

    a.li32(reg::T0, SCRATCH_REPLY_UC);
    a.lw(reg::T1, reg::T0, 0);
    a.beq(reg::T1, reg::ZERO, boot2_miss); // no disc -> return 0 immediately
    a.nop();

    // 2. Search `\SYSTEM.CNF;1` via `CDVDFSV` `80000597h`.
    a.li32(reg::T0, SCRATCH_PATH_UC);
    for (i, chunk) in b"\\SYSTEM.CNF;1\0\0\0".chunks(4).enumerate() {
        let word = u32::from_le_bytes(chunk.try_into().expect("4-byte chunk"));
        a.li32(reg::T1, word);
        a.sw(reg::T1, reg::T0, (i * 4) as i16);
    }
    a.jal(sif.cd_search_scratch_path);
    a.nop();
    a.beq(reg::V0, reg::ZERO, boot2_miss);
    a.nop();

    a.li32(reg::T0, SCRATCH_REPLY_UC);
    a.lw(reg::S0, reg::T0, 0); // lsn
    a.lw(reg::S1, reg::T0, 4); // size
    a.beq(reg::S1, reg::ZERO, boot2_miss);
    a.nop();

    // 3. Read 1 sector (`2048` B) of `SYSTEM.CNF` into `SCRATCH_SYSCNF_PHYS`.
    a.mov(reg::A0, reg::S0);
    a.addiu(reg::A1, reg::ZERO, 1);
    a.li32(reg::A2, SCRATCH_SYSCNF_PHYS);
    a.jal(sif.cd_read_sectors);
    a.nop();
    a.beq(reg::V0, reg::ZERO, boot2_miss);
    a.nop();

    // Guarantee NUL termination at `min(size, 2048)` inside `SCRATCH_SYSCNF_UC`.
    a.sltiu(reg::T0, reg::S1, 2049);
    let syscnf_len_ok = a.new_label();
    a.bne(reg::T0, reg::ZERO, syscnf_len_ok);
    a.nop();
    a.addiu(reg::S1, reg::ZERO, 2048);
    a.bind(syscnf_len_ok);
    a.li32(reg::T0, SCRATCH_SYSCNF_UC);
    a.addu(reg::T1, reg::T0, reg::S1);
    a.sb(reg::ZERO, reg::T1, 0);

    // 4. Parse `SYSTEM.CNF` line-by-line for case-insensitive `BOOT2 = <path>`.
    a.li32(reg::S0, SCRATCH_SYSCNF_UC); // cursor
    let skip_line = a.new_label();
    let found_boot2 = a.new_label();

    let line_loop = a.here();
    // Skip leading ASCII spaces, tabs, and '\r'.
    let skip_lead = a.here();
    a.lbu(reg::T0, reg::S0, 0);
    a.beq(reg::T0, reg::ZERO, boot2_miss);
    a.nop();
    let adv_lead = a.new_label();
    a.addiu(reg::T1, reg::ZERO, b' ' as i16);
    a.beq(reg::T0, reg::T1, adv_lead);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, b'\t' as i16);
    a.beq(reg::T0, reg::T1, adv_lead);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, b'\r' as i16);
    a.beq(reg::T0, reg::T1, adv_lead);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, b'\n' as i16);
    a.beq(reg::T0, reg::T1, adv_lead);
    a.nop();
    let lead_done = a.new_label();
    a.beq(reg::ZERO, reg::ZERO, lead_done);
    a.nop();
    a.bind(adv_lead);
    a.addiu(reg::S0, reg::S0, 1);
    a.beq(reg::ZERO, reg::ZERO, skip_lead);
    a.nop();
    a.bind(lead_done);

    // Match key `"BOOT2"` case-insensitively (`0x00 & 0xDF != 'B'` guards NUL).
    for (off, ch) in [(0i16, b'B'), (1, b'O'), (2, b'O'), (3, b'T')] {
        a.lbu(reg::T0, reg::S0, off);
        a.andi(reg::T0, reg::T0, 0xDF);
        a.addiu(reg::T1, reg::ZERO, ch as i16);
        a.bne(reg::T0, reg::T1, skip_line);
        a.nop();
    }
    a.lbu(reg::T0, reg::S0, 4);
    a.addiu(reg::T1, reg::ZERO, b'2' as i16);
    a.bne(reg::T0, reg::T1, skip_line);
    a.nop();

    // Advance past `"BOOT2"` and skip spaces/tabs before `'='`.
    a.addiu(reg::T2, reg::S0, 5);
    let skip_pre_eq = a.here();
    let adv_pre_eq = a.new_label();
    let pre_eq_done = a.new_label();
    a.lbu(reg::T0, reg::T2, 0);
    a.addiu(reg::T1, reg::ZERO, b' ' as i16);
    a.beq(reg::T0, reg::T1, adv_pre_eq);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, b'\t' as i16);
    a.beq(reg::T0, reg::T1, adv_pre_eq);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, pre_eq_done);
    a.nop();
    a.bind(adv_pre_eq);
    a.addiu(reg::T2, reg::T2, 1);
    a.beq(reg::ZERO, reg::ZERO, skip_pre_eq);
    a.nop();
    a.bind(pre_eq_done);

    a.addiu(reg::T1, reg::ZERO, b'=' as i16);
    a.bne(reg::T0, reg::T1, skip_line);
    a.nop();
    a.addiu(reg::T2, reg::T2, 1); // past '='

    // Skip spaces/tabs after `'='`.
    let skip_post_eq = a.here();
    let adv_post_eq = a.new_label();
    let post_eq_done = a.new_label();
    a.lbu(reg::T0, reg::T2, 0);
    a.addiu(reg::T1, reg::ZERO, b' ' as i16);
    a.beq(reg::T0, reg::T1, adv_post_eq);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, b'\t' as i16);
    a.beq(reg::T0, reg::T1, adv_post_eq);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, post_eq_done);
    a.nop();
    a.bind(adv_post_eq);
    a.addiu(reg::T2, reg::T2, 1);
    a.beq(reg::ZERO, reg::ZERO, skip_post_eq);
    a.nop();
    a.bind(post_eq_done);

    // Copy value bytes up to 255 chars into `SCRATCH_PATH_UC` until '\r', '\n', or '\0'.
    a.li32(reg::T3, SCRATCH_PATH_UC);
    a.mov(reg::T4, reg::ZERO); // copied len
    let val_copy_done = a.new_label();
    let val_copy = a.here();
    a.sltiu(reg::T5, reg::T4, 255);
    a.beq(reg::T5, reg::ZERO, val_copy_done);
    a.nop();
    a.lbu(reg::T0, reg::T2, 0);
    a.beq(reg::T0, reg::ZERO, val_copy_done);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, b'\r' as i16);
    a.beq(reg::T0, reg::T1, val_copy_done);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, b'\n' as i16);
    a.beq(reg::T0, reg::T1, val_copy_done);
    a.nop();
    a.sb(reg::T0, reg::T3, 0);
    a.addiu(reg::T2, reg::T2, 1);
    a.addiu(reg::T3, reg::T3, 1);
    a.addiu(reg::T4, reg::T4, 1);
    a.beq(reg::ZERO, reg::ZERO, val_copy);
    a.nop();
    a.bind(val_copy_done);

    // Trim trailing ASCII spaces/tabs.
    let trim_done = a.new_label();
    let trim_loop = a.here();
    a.beq(reg::T4, reg::ZERO, trim_done);
    a.nop();
    a.lbu(reg::T0, reg::T3, -1);
    let do_trim = a.new_label();
    a.addiu(reg::T1, reg::ZERO, b' ' as i16);
    a.beq(reg::T0, reg::T1, do_trim);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, b'\t' as i16);
    a.bne(reg::T0, reg::T1, trim_done);
    a.nop();
    a.bind(do_trim);
    a.addiu(reg::T3, reg::T3, -1);
    a.addiu(reg::T4, reg::T4, -1);
    a.beq(reg::ZERO, reg::ZERO, trim_loop);
    a.nop();
    a.bind(trim_done);
    a.sb(reg::ZERO, reg::T3, 0);

    a.bne(reg::T4, reg::ZERO, found_boot2);
    a.nop();

    // Advance `$s0` past the current line (`\n` or `\0`).
    a.bind(skip_line);
    let skip_eol = a.here();
    a.lbu(reg::T0, reg::S0, 0);
    a.beq(reg::T0, reg::ZERO, boot2_miss);
    a.nop();
    a.addiu(reg::S0, reg::S0, 1);
    a.addiu(reg::T1, reg::ZERO, b'\n' as i16);
    a.bne(reg::T0, reg::T1, skip_eol);
    a.nop();
    a.beq(reg::ZERO, reg::ZERO, line_loop);
    a.nop();

    a.bind(found_boot2);
    a.addiu(reg::V0, reg::ZERO, 1);
    a.beq(reg::ZERO, reg::ZERO, boot2_ret);
    a.nop();

    a.bind(boot2_miss);
    a.mov(reg::V0, reg::ZERO);

    a.bind(boot2_ret);
    a.lw(reg::RA, reg::SP, 0);
    a.lw(reg::S0, reg::SP, 4);
    a.lw(reg::S1, reg::SP, 8);
    a.addiu(reg::SP, reg::SP, 32);
    a.jr(reg::RA);
    a.nop();

    // `lbl_stage_boot_argv`: invoked lazily from `SYSCALL 3Ch` (`InitMainThread`)
    // when a sideloaded disc ELF has `TCB_ARGC == 0`. Populates `TCB[cur_tid]`
    // with `argc = 1, argv = [SCRATCH_PATH_UC, NULL]` and restores clean EE
    // DMAC/SIF state before returning to `3Ch`.
    a.bind(lbl_stage_boot_argv);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);
    a.jal(sub_find_disc_boot2);
    a.nop();
    let sba_cleanup = a.new_label();
    a.beq(reg::V0, reg::ZERO, sba_cleanup);
    a.nop();

    a.li32(reg::T0, SCRATCH_ARGV_PTR_UC);
    a.li32(reg::T1, SCRATCH_PATH_UC);
    a.sw(reg::T1, reg::T0, 0);
    a.sw(reg::ZERO, reg::T0, 4);

    a.li32(reg::T2, EE_KERNEL_DATA_UC);
    a.lw(reg::T3, reg::T2, DATA_CUR_TID);
    a.sll(reg::T3, reg::T3, 7);
    a.li32(reg::T4, EE_TCB_TABLE_UC);
    a.addu(reg::T3, reg::T4, reg::T3);
    a.addiu(reg::T5, reg::ZERO, 1);
    a.sw(reg::T5, reg::T3, TCB_ARGC);
    a.sw(reg::T0, reg::T3, TCB_ARGV);

    // Restore clean EE DMAC ch 5/6, `D_STAT`, `MSCOM`, ring scalars, and `SREG[0]`.
    a.bind(sba_cleanup);
    a.li32(reg::T0, EE_D6_CHCR);
    let sba_wait_d6 = a.here();
    a.lw(reg::T1, reg::T0, 0);
    a.andi(reg::T1, reg::T1, 0x0100);
    a.bne(reg::T1, reg::ZERO, sba_wait_d6);
    a.nop();

    a.sw(reg::ZERO, reg::T0, 0); // D6_CHCR = 0
    a.li32(reg::T0, EE_D6_QWC);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, EE_D6_TADR);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, EE_D5_CHCR);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, EE_D5_QWC);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, EE_D_STAT);
    a.addiu(reg::T1, reg::ZERO, (1 << 5) | (1 << 6)); // W1C CIS5 | CIS6
    a.sw(reg::T1, reg::T0, 0);
    a.li32(reg::T0, EE_SIF_MSCOM);
    a.sw(reg::ZERO, reg::T0, 0);

    a.li32(reg::T0, EE_KERNEL_DATA_UC);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_SIF_DMA_ID);
    a.sw(reg::ZERO, reg::T0, DATA_SIF_LAST_ID);
    a.sw(reg::ZERO, reg::T0, DATA_SIF_HEAD);
    a.sw(reg::ZERO, reg::T0, DATA_SIF_TAIL);

    a.li32(reg::T0, EE_SIF_SMCOM);
    a.lw(reg::T1, reg::T0, 0);
    a.li32(reg::T2, EE_SIF_SREG_UC);
    a.sw(reg::T1, reg::T2, 0);

    a.lw(reg::RA, reg::SP, 0);
    a.addiu(reg::SP, reg::SP, 16);
    a.jr(reg::RA);
    a.nop();

    // Standalone `rom0:OSDSYS` launcher entry: locate disc `BOOT2` and invoke
    // `SYSCALL 06h` (`LoadExecPS2(boot2_path, 1, &boot2_ptr)`).
    a.bind(lbl_osdsys);
    a.li32(reg::SP, EE_DEFAULT_MAIN_SP);
    a.jal(sub_find_disc_boot2);
    a.nop();
    a.beq(reg::V0, reg::ZERO, lbl_launcher_wait);
    a.nop();

    a.li32(reg::T0, SCRATCH_ARGV_PTR_UC);
    a.li32(reg::T1, SCRATCH_PATH_UC);
    a.sw(reg::T1, reg::T0, 0);
    a.sw(reg::ZERO, reg::T0, 4);

    a.mov(reg::A0, reg::T1);
    a.addiu(reg::A1, reg::ZERO, 1);
    a.mov(reg::A2, reg::T0);
    a.addiu(reg::V1, reg::ZERO, 0x06);
    a.syscall();
    a.nop();
    a.j(lbl_launcher_wait);
    a.nop();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ee_kernel_builds_within_64kb_and_leaves_patch_slots_unimplemented() {
        let built = build_ee_kernel();
        assert!(
            built.image.len() <= (EE_SYSCALL_TABLE_ADDR - EE_KERNEL_BASE) as usize,
            "EE kernel exceeded 64 KB: 0x{:X}",
            built.image.len()
        );
        // Slots 5Ah, 5Bh, and 83h are dynamically installed by games via `74h`
        // (`SetSyscall`) and must map to the default unimplemented handler at boot.
        let unimpl = built.syscall_table[0x55];
        for &slot in &[0x5Ausize, 0x5B, 0x83] {
            assert_eq!(
                built.syscall_table[slot], unimpl,
                "patch slot 0x{slot:02X} must remain unimplemented at boot"
            );
        }
        // Core handlers (`02h`, `18h`, `19h`, `70h`, `71h`, `74h`, `76h`..`78h`, `7Ch`) must be populated.
        for &slot in &[0x02usize, 0x18, 0x19, 0x70, 0x71, 0x74, 0x76, 0x77, 0x78, 0x7C, 0xFC, 0xFF]
        {
            assert_ne!(
                built.syscall_table[slot], unimpl,
                "syscall slot 0x{slot:02X} must be populated"
            );
        }
        assert_eq!(built.syscall_table[0x18], built.syscall_table[0xFC]);
        assert_eq!(built.syscall_table[0x18], built.syscall_table[0xFD]);
        assert_eq!(built.syscall_table[0x19], built.syscall_table[0xFE]);
        assert_eq!(built.syscall_table[0x19], built.syscall_table[0xFF]);
        assert_ne!(built.syscall_table[0x18], built.syscall_table[0x1A]);
        assert_ne!(built.syscall_table[0x19], built.syscall_table[0x1B]);
    }

    #[test]
    fn emit_li64_handles_low_high_and_bit31_constants() {
        // Verify `emit_li64` produces non-empty word-aligned code for all NTSC
        // GS PCRTC constants without panicking.
        let mut a = Assembler::new(EE_KERNEL_BASE);
        for &val in &[
            GS_NTSC_SMODE1_RESET,
            GS_NTSC_SMODE1_RUN,
            GS_NTSC_SYNCH1,
            GS_NTSC_SYNCH2,
            GS_NTSC_SYNCV,
            GS_NTSC_SRFSH,
            0x0000_0000_8000_0001u64,
        ] {
            let before = a.byte_len();
            emit_li64(&mut a, reg::T1, val);
            assert!(a.byte_len() > before, "emit_li64(0x{val:016X}) emitted no instructions");
        }
        assert_eq!(a.finish().len() % 4, 0);
    }
}
