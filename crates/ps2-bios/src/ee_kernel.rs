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
//! - `8001_2000h..8001_2FFFh`: EE SIF1 source-chain descriptor buffer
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
    CTX_RA, CTX_V0, EE_DMAC_HEADS_ADDR, EE_DMAC_NODES_ADDR, EE_INTC_HEADS_ADDR, EE_INTC_NODES_ADDR,
    HNODE_ARG, HNODE_HANDLER, HNODE_ID, HNODE_NEXT, alloc_stage3_labels,
    emit_context_switch_helpers, emit_stage3_boot_init, emit_stage3_handlers,
};
use crate::mips::{Assembler, Label, cop0, reg};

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
const DATA_BOOT_DONE: i16 = 0x20;
const DATA_SIF_DMA_ID: i16 = 0x24;
const DATA_SIF_LAST_ID: i16 = 0x28;
pub(crate) const DATA_CUR_TID: i16 = 0x2C;
pub(crate) const DATA_NEED_RESCHED: i16 = 0x30;
pub(crate) const DATA_NEXT_HANDLER_ID: i16 = 0x34;
pub(crate) const DATA_IRQ_RESCHED: i16 = 0x38;
pub(crate) const DATA_IRQ_DEPTH: i16 = 0x3C;
pub(crate) const DATA_CONFIG_WORD: i16 = 0x40;

/// Physical address of the 4 KB EE SIF1 source-chain descriptor buffer in EE
/// kernel RAM (`0001_2000h`..`0001_2FFFh`), used by syscall `77h`.
pub const EE_SIF_CHAIN_PHYS: u32 = 0x0001_2000;
/// KSEG0 virtual address of the EE SIF1 source-chain descriptor buffer.
const EE_SIF_CHAIN_ADDR: u32 = EE_KERNEL_BASE | EE_SIF_CHAIN_PHYS;

// EE hardware register addresses (KSEG1 uncached; `ps2tek`, "I/O Maps").
const EE_D_CTRL: u32 = 0xB000_E000;
const EE_D_STAT: u32 = 0xB000_E010;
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
const EE_SIF_SMFLG: u32 = 0xB000_F230;
const EE_GS_SMODE2: u32 = 0xB200_0020;
const EE_GS_CSR: u32 = 0xB200_1000;
const EE_GS_IMR: u32 = 0xB200_1010;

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

    let lbl_tlb_refill = a.new_label();
    let lbl_common_exc = a.new_label();
    let lbl_interrupt = a.new_label();
    let lbl_entry = a.new_label();
    let lbl_launcher_wait = a.new_label();
    let lbl_save_context_body = a.new_label();
    let lbl_restore_context_eret = a.new_label();

    // Stage 1 syscall handlers (identified by hex `$v1` number from `ps2tek`, "BIOS EE Syscalls").
    let lbl_unimpl = a.new_label();
    let lbl_sys_01 = a.new_label();
    let lbl_sys_02 = a.new_label();
    let lbl_sys_04 = a.new_label();
    let lbl_sys_14 = a.new_label();
    let lbl_sys_15 = a.new_label();
    let lbl_sys_16 = a.new_label();
    let lbl_sys_17 = a.new_label();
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
    let lbl_sys_78 = a.new_label();
    let lbl_sys_79 = a.new_label();
    let lbl_sys_7a = a.new_label();
    let lbl_sys_7b = a.new_label();
    let lbl_sys_7f = a.new_label();

    // Stage 3 syscall & scheduler labels (`10h..13h`, `20h..26h`, `29h..3Ah`,
    // `3Ch..3Eh`, `40h..46h`).
    let s3 = alloc_stage3_labels(&mut a);

    // ------------------------------------------------------------------------
    // Normal EE exception vectors (`ps2tek`, "EE COP0 Exception Handling").
    // ------------------------------------------------------------------------

    // 8000_0000h: Level-1 TLB Refill
    a.j(lbl_tlb_refill);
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
    // `8008_1FC0h` (`ps2tek`, "BIOS Boot Process").
    let null_stub = assemble_ee_null();
    let null_w0 = u32::from_le_bytes([null_stub[0], null_stub[1], null_stub[2], null_stub[3]]);
    let null_w1 = u32::from_le_bytes([null_stub[4], null_stub[5], null_stub[6], null_stub[7]]);
    a.li32(reg::T0, EE_KERNEL_BASE | EE_NULL_PHYS);
    a.li32(reg::T1, null_w0);
    a.sw(reg::T1, reg::T0, 0);
    if null_w1 == 0 {
        a.sw(reg::ZERO, reg::T0, 4);
    } else {
        a.li32(reg::T1, null_w1);
        a.sw(reg::T1, reg::T0, 4);
    }

    // Initialize kernel scalar data block (`EE_KERNEL_DATA_ADDR`).
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
    a.sw(reg::ZERO, reg::T0, DATA_SAVED_USER_SP);
    a.sw(reg::ZERO, reg::T0, DATA_NEG_SAVED_RA);
    a.li32(reg::T1, 0x01FF_0000);
    a.sw(reg::T1, reg::T0, DATA_MAIN_STACK_BASE);
    a.sw(reg::T1, reg::T0, DATA_HEAP_END);
    a.sw(reg::ZERO, reg::T0, DATA_GS_IMR_LO);
    a.sw(reg::ZERO, reg::T0, DATA_GS_IMR_HI);
    a.sw(reg::ZERO, reg::T0, DATA_VSYNC_FLAG_PTR);
    a.sw(reg::ZERO, reg::T0, DATA_VSYNC_CSR_PTR);
    a.sw(reg::ZERO, reg::T0, DATA_BOOT_DONE);
    a.addiu(reg::T1, reg::ZERO, 1);
    a.sw(reg::T1, reg::T0, DATA_SIF_DMA_ID);
    a.sw(reg::ZERO, reg::T0, DATA_SIF_LAST_ID);
    a.sw(reg::T1, reg::T0, DATA_CUR_TID); // main thread tid = 1
    a.sw(reg::ZERO, reg::T0, DATA_NEED_RESCHED);
    a.sw(reg::T1, reg::T0, DATA_NEXT_HANDLER_ID); // handler IDs start at 1
    a.sw(reg::ZERO, reg::T0, DATA_IRQ_RESCHED);
    a.sw(reg::ZERO, reg::T0, DATA_IRQ_DEPTH);
    a.sw(reg::ZERO, reg::T0, DATA_CONFIG_WORD);

    // Initialize Stage 3 TCB, ready-queue, semaphore, handler, and SIF SREG tables.
    emit_stage3_boot_init(&mut a);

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
    a.li32(reg::T2, EE_SIF_SREG_ADDR);
    a.sw(reg::T3, reg::T2, 0);

    a.li32(reg::T1, 0x0002_0000);
    a.sw(reg::T1, reg::T0, 0);
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
    a.li32(reg::T1, 1);
    a.sw(reg::T1, reg::T0, DATA_BOOT_DONE);

    // Enable `CU0 | CU1 | CU2 | EDI | EIE | IM_INT0 | IM_INT1 | IE` (`0x7003_0C01`)
    // now that all kernel tables and vectors are ready.
    a.li32(reg::T0, EE_BOOT_STATUS);
    a.mtc0(reg::T0, cop0::STATUS);
    a.sync();

    // Enter minimal ROM launcher idle loop (`rom0:OSDSYS` role).
    a.bind(lbl_launcher_wait);
    a.beq(reg::ZERO, reg::ZERO, lbl_launcher_wait);
    a.nop();

    // ------------------------------------------------------------------------
    // TLB Refill stub (`8000_0000h` target): return via ERET on unexpected miss.
    // ------------------------------------------------------------------------
    a.bind(lbl_tlb_refill);
    a.eret();
    a.nop();

    // ------------------------------------------------------------------------
    // Full 128-bit context save / restore subroutines shared by `8000_0180h`,
    // `8000_0200h`, and `reschedule_from_frame`.
    // ------------------------------------------------------------------------
    emit_context_switch_helpers(&mut a, lbl_save_context_body, lbl_restore_context_eret);

    // ------------------------------------------------------------------------
    // Common Exception dispatcher (`8000_0180h` target; `ps2tek`, "BIOS EE Syscalls").
    // ------------------------------------------------------------------------
    a.bind(lbl_common_exc);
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

    // Positive `$v1`: save full 128-bit user context into `EE_SYSCALL_FRAME_ADDR`,
    // switch to `EE_KERNEL_STACK_TOP`, dispatch via syscall table, store `$v0`
    // into saved frame, and reschedule if `DATA_NEED_RESCHED != 0`.
    a.li32(reg::K0, EE_SYSCALL_FRAME_ADDR);
    a.sq(reg::RA, reg::K0, CTX_RA);
    a.jal(lbl_save_context_body);
    a.nop();

    a.li32(reg::K0, EE_KERNEL_DATA_ADDR);
    a.sw(reg::SP, reg::K0, DATA_SAVED_USER_SP);
    a.sw(reg::ZERO, reg::K0, DATA_NEED_RESCHED);
    a.li32(reg::SP, EE_KERNEL_STACK_TOP);

    a.andi(reg::K0, reg::V1, 0xFF);
    a.sll(reg::K0, reg::K0, 2);
    a.li32(reg::K1, EE_SYSCALL_TABLE_ADDR);
    a.addu(reg::K1, reg::K1, reg::K0);
    a.lw(reg::K0, reg::K1, 0);
    a.jalr(reg::RA, reg::K0);
    a.nop();

    a.li32(reg::K0, EE_SYSCALL_FRAME_ADDR);
    a.sq(reg::V0, reg::K0, CTX_V0);
    a.li32(reg::K1, EE_KERNEL_DATA_ADDR);
    a.lw(reg::K1, reg::K1, DATA_NEED_RESCHED);
    a.bne(reg::K1, reg::ZERO, s3.reschedule_from_frame);
    a.nop();
    a.j(lbl_restore_context_eret);
    a.nop();

    // Negative `$v1`: run on current stack without switching or rescheduling.
    a.bind(neg_syscall);
    a.li32(reg::K0, EE_KERNEL_DATA_ADDR);
    a.sw(reg::RA, reg::K0, DATA_NEG_SAVED_RA);
    a.subu(reg::K0, reg::ZERO, reg::V1);
    a.andi(reg::K0, reg::K0, 0xFF);
    a.sll(reg::K0, reg::K0, 2);
    a.li32(reg::K1, EE_SYSCALL_TABLE_ADDR);
    a.addu(reg::K1, reg::K1, reg::K0);
    a.lw(reg::K0, reg::K1, 0);
    a.jalr(reg::RA, reg::K0);
    a.nop();

    a.li32(reg::K0, EE_KERNEL_DATA_ADDR);
    a.lw(reg::RA, reg::K0, DATA_NEG_SAVED_RA);
    a.eret();
    a.nop();

    // Non-SYSCALL common exception: advance EPC by 4 and return cleanly.
    a.bind(not_syscall);
    a.mfc0(reg::K0, cop0::EPC);
    a.addiu(reg::K0, reg::K0, 4);
    a.mtc0(reg::K0, cop0::EPC);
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
    let irq_after_vsync = a.new_label();
    // Fast early `73h` VSync pointer update using only `$k0`/`$k1` so `GS_CSR`
    // is captured as early as possible on `VBlankStart` (`ps2tek`, 73h).
    a.li32(reg::K0, EE_INTC_STAT);
    a.lw(reg::K1, reg::K0, 0);
    a.li32(reg::K0, EE_INTC_MASK);
    a.lw(reg::K0, reg::K0, 0);
    a.and(reg::K1, reg::K1, reg::K0);
    a.andi(reg::K0, reg::K1, 1 << 2);
    a.beq(reg::K0, reg::ZERO, irq_after_vsync);
    a.nop();
    a.li32(reg::K0, EE_KERNEL_DATA_ADDR);
    a.lw(reg::K1, reg::K0, DATA_VSYNC_FLAG_PTR);
    a.beq(reg::K1, reg::ZERO, irq_after_vsync);
    a.nop();
    a.addiu(reg::K0, reg::ZERO, 1);
    a.sw(reg::K0, reg::K1, 0);
    a.li32(reg::K0, EE_KERNEL_DATA_ADDR);
    a.lw(reg::K1, reg::K0, DATA_VSYNC_CSR_PTR);
    a.beq(reg::K1, reg::ZERO, irq_after_vsync);
    a.nop();
    a.li32(reg::K0, EE_GS_CSR);
    a.lw(reg::K0, reg::K0, 0);
    a.sw(reg::K0, reg::K1, 0);
    a.bind(irq_after_vsync);

    // Save full 128-bit context into `EE_IRQ_FRAME_ADDR` (user stack untouched).
    a.li32(reg::K0, EE_IRQ_FRAME_ADDR);
    a.sq(reg::RA, reg::K0, CTX_RA);
    a.jal(lbl_save_context_body);
    a.nop();

    // Switch to dedicated interrupt stack and mark interrupt depth = 1.
    a.li32(reg::SP, EE_IRQ_STACK_TOP);
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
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
    let int0_no_patch = a.new_label();
    a.addiu(reg::T0, reg::S1, 0x120);
    a.sll(reg::T0, reg::T0, 2);
    a.li32(reg::T1, EE_SYSCALL_TABLE_ADDR);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::T9, reg::T0, 0);
    a.beq(reg::T9, reg::ZERO, int0_no_patch);
    a.nop();
    a.mov(reg::A0, reg::S1);
    a.mov(reg::A1, reg::ZERO);
    a.mov(reg::A2, reg::T9);
    a.addiu(reg::SP, reg::SP, -32);
    a.sw(reg::S0, reg::SP, 16);
    a.sw(reg::S1, reg::SP, 20);
    a.jalr(reg::RA, reg::T9);
    a.nop();
    a.lw(reg::S0, reg::SP, 16);
    a.lw(reg::S1, reg::SP, 20);
    a.addiu(reg::SP, reg::SP, 32);
    a.bind(int0_no_patch);
    // Walk handler chain at `EE_INTC_HEADS_ADDR[$s1]`.
    a.sll(reg::T0, reg::S1, 2);
    a.li32(reg::T1, EE_INTC_HEADS_ADDR);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::S2, reg::T0, 0); // node_idx
    let int0_chain = a.here();
    a.bltz(reg::S2, int0_next);
    a.nop();
    a.sll(reg::T0, reg::S2, 5);
    a.li32(reg::T1, EE_INTC_NODES_ADDR);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::T1, reg::T0, HNODE_ID);
    a.beq(reg::T1, reg::ZERO, int0_next);
    a.nop();
    a.lw(reg::S3, reg::T0, HNODE_NEXT);
    a.lw(reg::T9, reg::T0, HNODE_HANDLER);
    a.lw(reg::A1, reg::T0, HNODE_ARG);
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
    a.li32(reg::T1, EE_INTC_NODES_ADDR);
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
    a.li32(reg::T1, EE_DMAC_HEADS_ADDR);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::S2, reg::T0, 0); // node_idx
    let int1_chain = a.here();
    a.bltz(reg::S2, int1_next);
    a.nop();
    a.sll(reg::T0, reg::S2, 5);
    a.li32(reg::T1, EE_DMAC_NODES_ADDR);
    a.addu(reg::T0, reg::T1, reg::T0);
    a.lw(reg::T1, reg::T0, HNODE_ID);
    a.beq(reg::T1, reg::ZERO, int1_next);
    a.nop();
    a.lw(reg::S3, reg::T0, HNODE_NEXT);
    a.lw(reg::T9, reg::T0, HNODE_HANDLER);
    a.lw(reg::A1, reg::T0, HNODE_ARG);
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
    a.li32(reg::T1, EE_DMAC_NODES_ADDR);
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

    // Interrupt epilogue: leave interrupt depth, re-assert `EXL = 1`, check reschedule.
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
    a.sw(reg::ZERO, reg::T0, DATA_IRQ_DEPTH);
    a.li32(reg::T1, EE_IRQ_HANDLER_STATUS | 0x0002); // EXL = 1
    a.mtc0(reg::T1, cop0::STATUS);
    a.sync();

    a.lw(reg::K1, reg::T0, DATA_IRQ_RESCHED);
    a.li32(reg::K0, EE_IRQ_FRAME_ADDR);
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

    // Syscall `02h` (GS CRT setup): writes `GS_SMODE2` (`1200_0020h`) from
    // `($a0 = interlaced, $a1 = display_mode, $a2 = frame)` (`ps2tek`,
    // "BIOS EE Syscalls" 02h, "GS Privileged Registers" SMODE2).
    // Not known: exact `PMODE`/`SMODE1`/`SYNCH` writes; boundary run settles.
    a.bind(lbl_sys_02);
    a.andi(reg::T0, reg::A0, 1); // INT bit 0
    a.andi(reg::T1, reg::A2, 1);
    a.sll(reg::T1, reg::T1, 1); // FFMD bit 1
    a.or(reg::T0, reg::T0, reg::T1);
    a.li32(reg::T2, EE_GS_SMODE2);
    a.sd(reg::T0, reg::T2, 0);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `04h` / `7Bh` (Exit to / enter minimal ROM launcher).
    a.bind(lbl_sys_04);
    a.bind(lbl_sys_7b);
    a.j(lbl_launcher_wait);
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

    // Syscall `4Ah` (Write 32-bit config word from `*($a0)` into kernel data).
    // Reflects the runtime 4-call save/write-0x2000/readback/restore trace
    // (`4Bh(a)` -> `4Ah(b)` -> `4Bh(b)` -> `4Ah(a)`) observed in `ps2autotests`.
    // Not known: exact hardware semantics of individual config bits.
    a.bind(lbl_sys_4a);
    let sys4a_null = a.new_label();
    a.beq(reg::A0, reg::ZERO, sys4a_null);
    a.nop();
    a.lw(reg::T0, reg::A0, 0);
    a.li32(reg::T1, EE_KERNEL_DATA_ADDR);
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
    a.li32(reg::T1, EE_KERNEL_DATA_ADDR);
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
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `70h` (Read tracked `GS_IMR`; `ps2tek`, "BIOS EE Syscalls" 70h).
    a.bind(lbl_sys_70);
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
    a.ld(reg::V0, reg::T0, DATA_GS_IMR_LO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `71h` (Write `GS_IMR` at `1200_1010h`, returning previous value;
    // `ps2tek`, "BIOS EE Syscalls" 71h, "GS Privileged Registers").
    a.bind(lbl_sys_71);
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
    a.ld(reg::V0, reg::T0, DATA_GS_IMR_LO);
    a.sd(reg::A0, reg::T0, DATA_GS_IMR_LO);
    a.li32(reg::T1, EE_GS_IMR);
    a.sd(reg::A0, reg::T1, 0);
    a.jr(reg::RA);
    a.nop();

    // Syscall `73h` (Register GS VSync flag and CSR pointers; `ps2tek`,
    // "BIOS EE Syscalls" 73h).
    a.bind(lbl_sys_73);
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
    a.sw(reg::A0, reg::T0, DATA_VSYNC_FLAG_PTR);
    a.sw(reg::A1, reg::T0, DATA_VSYNC_CSR_PTR);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `74h` (Patch syscall table entry `$a0` with `$a1` without bounds
    // check; `ps2tek`, "BIOS EE Syscalls" 74h, "BIOS EE Patches").
    a.bind(lbl_sys_74);
    a.sll(reg::T0, reg::A0, 2);
    a.li32(reg::T1, EE_SYSCALL_TABLE_ADDR);
    a.addu(reg::T1, reg::T1, reg::T0);
    a.sw(reg::A1, reg::T1, 0);
    a.mov(reg::V0, reg::ZERO);
    a.jr(reg::RA);
    a.nop();

    // Syscall `76h` (Query SIF DMA transfer status: `> 0` queued, `0` active,
    // `< 0` done; `ps2tek`, "BIOS EE Syscalls" 76h).
    a.bind(lbl_sys_76);
    let sys76_done = a.new_label();
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
    a.lw(reg::T1, reg::T0, DATA_SIF_LAST_ID);
    a.bne(reg::A0, reg::T1, sys76_done);
    a.nop();
    a.li32(reg::T0, EE_D6_CHCR);
    a.lw(reg::T1, reg::T0, 0);
    a.andi(reg::T1, reg::T1, 0x0100);
    a.beq(reg::T1, reg::ZERO, sys76_done);
    a.nop();
    a.mov(reg::V0, reg::ZERO); // active
    a.jr(reg::RA);
    a.nop();
    a.bind(sys76_done);
    a.addiu(reg::V0, reg::ZERO, -1); // completed
    a.jr(reg::RA);
    a.nop();

    // Syscall `77h` (Queue SIF1 DMA transfer array `($a0 = sdd, $a1 = len)` and
    // return a non-zero transfer ID; `ps2tek`, "BIOS EE Syscalls" 77h, "SIF DMA").
    // Not known: `SifDmaTransfer.attr` flag meanings (`docs/hw/bios.md`).
    a.bind(lbl_sys_77);
    let sys77_zero = a.new_label();
    a.blez(reg::A1, sys77_zero);
    a.nop();
    // Wait if an earlier SIF1 transfer is still active before reusing the chain buffer.
    a.li32(reg::T0, EE_D6_CHCR);
    let sys77_wait = a.here();
    a.lw(reg::T1, reg::T0, 0);
    a.andi(reg::T1, reg::T1, 0x0100);
    a.bne(reg::T1, reg::ZERO, sys77_wait);
    a.nop();

    // Clamp `len` to 64 descriptors (64 * 48 = 3072 <= 4096 B chain buffer).
    a.mov(reg::T1, reg::A1);
    a.sltiu(reg::T2, reg::T1, 65);
    let sys77_len_ok = a.new_label();
    a.bne(reg::T2, reg::ZERO, sys77_len_ok);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 64);
    a.bind(sys77_len_ok);

    a.mov(reg::T0, reg::A0); // sdd pointer
    a.li32(reg::T2, EE_SIF_CHAIN_ADDR); // chain write cursor
    let sys77_loop = a.here();
    a.lw(reg::T3, reg::T0, 0); // src
    a.lw(reg::T4, reg::T0, 4); // dest (IOP RAM)
    a.lw(reg::T5, reg::T0, 8); // size in bytes
    a.addiu(reg::T5, reg::T5, 15);
    a.srl(reg::T5, reg::T5, 4); // qwc = (size + 15) >> 4
    a.sll(reg::T6, reg::T5, 2); // words = qwc * 4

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
    a.bind(sys77_addr_ok);

    // Mask IOP destination address to 24 bits; set both END (bit 31) and IRQ
    // (bit 30) on the final descriptor so IOP ch 10 stops after draining this
    // batch and waits for `LOADCORE` to dispatch and re-arm ch 10.
    a.li32(reg::T7, 0x00FF_FFFF);
    a.and(reg::T4, reg::T4, reg::T7);
    a.addiu(reg::T7, reg::ZERO, 1);
    let sys77_not_last_tag = a.new_label();
    a.bne(reg::T1, reg::T7, sys77_not_last_tag);
    a.nop();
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

    // Ensure EE DMAC master enable (`D_CTRL.DMAE = 1`) and launch ch 6 (SIF1).
    a.li32(reg::T0, EE_D_CTRL);
    a.lw(reg::T1, reg::T0, 0);
    a.ori(reg::T1, reg::T1, 1);
    a.sw(reg::T1, reg::T0, 0);

    a.li32(reg::T0, EE_D6_QWC);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, EE_D6_TADR);
    a.li32(reg::T1, EE_SIF_CHAIN_PHYS);
    a.sw(reg::T1, reg::T0, 0);
    a.li32(reg::T0, EE_D6_CHCR);
    a.li32(reg::T1, 0x0105); // DIR=1, MOD=1 (chain), STR=1
    a.sw(reg::T1, reg::T0, 0);

    // Allocate and return a non-zero positive transfer ID.
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
    a.lw(reg::V0, reg::T0, DATA_SIF_DMA_ID);
    a.sw(reg::V0, reg::T0, DATA_SIF_LAST_ID);
    a.addiu(reg::T1, reg::V0, 1);
    let sys77_id_ok = a.new_label();
    a.bgtz(reg::T1, sys77_id_ok);
    a.nop();
    a.addiu(reg::T1, reg::ZERO, 1);
    a.bind(sys77_id_ok);
    a.sw(reg::T1, reg::T0, DATA_SIF_DMA_ID);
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

    // Syscall `78h` (Arm SIF0 destination chain: `D5_QWC = 0`, `D5_CHCR = 184h`;
    // `ps2tek`, "BIOS EE Syscalls" 78h, "SIF DMA").
    a.bind(lbl_sys_78);
    a.li32(reg::T0, EE_D5_QWC);
    a.sw(reg::ZERO, reg::T0, 0);
    a.li32(reg::T0, EE_D5_CHCR);
    a.li32(reg::T1, 0x0184);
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
    a.li32(reg::T2, EE_SIF_SREG_ADDR);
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
    a.li32(reg::T2, EE_SIF_SREG_ADDR);
    a.addu(reg::T2, reg::T2, reg::T0);
    a.lw(reg::V0, reg::T2, 0);
    a.jr(reg::RA);
    a.nop();
    a.bind(s7a_zero);
    a.mov(reg::V0, reg::ZERO);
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
    emit_stage3_handlers(&mut a, &s3, lbl_restore_context_eret, lbl_launcher_wait);

    // ------------------------------------------------------------------------
    // Now all handler labels are bound: emit `lbl_init_table` to populate the
    // 256-entry syscall table at `EE_SYSCALL_TABLE_ADDR` at boot time.
    // ------------------------------------------------------------------------
    let unimpl_addr = a.label_addr(lbl_unimpl).expect("lbl_unimpl bound");
    let installed: &[(usize, Label)] = &[
        (0x01, lbl_sys_01),
        (0x02, lbl_sys_02),
        (0x04, lbl_sys_04),
        (0x10, s3.sys_10),
        (0x11, s3.sys_11),
        (0x12, s3.sys_12),
        (0x13, s3.sys_13),
        (0x14, lbl_sys_14),
        (0x15, lbl_sys_15),
        (0x16, lbl_sys_16),
        (0x17, lbl_sys_17),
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
        (0x7F, lbl_sys_7f),
    ];
    let mut syscall_table = [unimpl_addr; EE_SYSCALL_TABLE_LEN];
    for &(num, lbl) in installed {
        syscall_table[num] = a.label_addr(lbl).expect("syscall label bound");
    }

    a.bind(lbl_init_table);
    a.li32(reg::T0, EE_SYSCALL_TABLE_ADDR);
    a.li32(reg::T1, EE_SYSCALL_TABLE_ADDR + (EE_SYSCALL_TABLE_LEN as u32) * 4);
    a.li32(reg::T2, unimpl_addr);
    let fill_loop = a.here();
    a.sw(reg::T2, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, fill_loop);
    a.nop();

    a.li32(reg::T0, EE_SYSCALL_TABLE_ADDR);
    for &(num, _) in installed {
        let addr = syscall_table[num];
        a.li32(reg::T2, addr);
        a.sw(reg::T2, reg::T0, (num * 4) as i16);
    }
    // Clear the 16 out-of-bounds INTC kernel patch slots (`0x120..0x130`).
    a.li32(reg::T0, EE_SYSCALL_TABLE_ADDR + 0x120 * 4);
    a.li32(reg::T1, EE_SYSCALL_TABLE_ADDR + 0x130 * 4);
    let clear_intc_patch = a.here();
    a.sw(reg::ZERO, reg::T0, 0);
    a.addiu(reg::T0, reg::T0, 4);
    a.bne(reg::T0, reg::T1, clear_intc_patch);
    a.nop();
    a.jr(reg::RA);
    a.nop();

    let launcher_wait_addr = a.label_addr(lbl_launcher_wait).expect("launcher wait bound");
    let image = a.finish();
    assert!(
        image.len() <= (EE_SYSCALL_TABLE_ADDR - EE_KERNEL_BASE) as usize,
        "EE kernel code exceeded 0x10000 bytes (got 0x{:X})",
        image.len()
    );

    EeKernelBuild { image, syscall_table, launcher_wait_addr }
}
