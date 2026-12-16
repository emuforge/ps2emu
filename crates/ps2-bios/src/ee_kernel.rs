//! Emotion Engine (R5900) boot kernel and Stage 1 syscall handlers, assembled
//! deterministically from Rust source (`docs/hw/bios.md`).
//!
//! Layout inside EE kernel RAM (`0000_0000h`..`000F_FFFFh`, accessed via KSEG0
//! `8000_0000h`..`800F_FFFFh`):
//! - `8000_0000h`: Level-1 TLB Refill vector
//! - `8000_0080h`: Level-2 Performance Counter vector
//! - `8000_0100h`: Level-2 Debug vector
//! - `8000_0180h`: Level-1 Common Exception vector (including `SYSCALL`)
//! - `8000_0200h`: Level-1 Interrupt vector (`INT0` INTC, `INT1` DMAC, `INT5`)
//! - `8000_1000h`: Kernel boot entry, exception/syscall dispatch, Stage 1 handlers
//! - `8001_0000h`: In-RAM 256-entry syscall pointer table (1 KB, patchable via `74h`)
//! - `8001_1000h`: Kernel variables (saved user `$sp`, negative `$ra`, stack/heap,
//!   `GS_IMR` shadow, VSync callback pointers)
//! - `8001_FFF0h`: Top of EE kernel stack (grows down toward `8001_2000h`)
//! - `8008_1FC0h`: Idle thread stub (`EENULL`; `ps2tek`, "BIOS Boot Process")
//! - `8007_6000h`..`8007_FFFFh` and `8008_2000h`..`8008_2FFFh`: kept free of our
//!   kernel code and tables for game-installed patches (`docs/hw/bios.md`).
//!
//! Every syscall handler is identified by its hex `$v1` number from `ps2tek`
//! ("BIOS EE Syscalls") and uses our own descriptive Rust names (`ATTRIBUTION.md`).

use crate::mips::{Assembler, Label, cop0, reg};

/// KSEG0 base where the EE kernel image is loaded (`ps2tek`, "BIOS Boot Process").
pub const EE_KERNEL_BASE: u32 = 0x8000_0000;
/// Kernel entry point after `RESET` copies the image into RAM (`ps2tek`, "BIOS Boot Process").
pub const EE_KERNEL_ENTRY: u32 = 0x8000_1000;
/// In-RAM 256-entry EE syscall dispatch table (4 bytes per entry, KSEG0).
pub const EE_SYSCALL_TABLE_ADDR: u32 = 0x8001_0000;
/// Number of entries in our default syscall table (`00h`..`FFh`).
pub const EE_SYSCALL_TABLE_LEN: usize = 256;
/// Kernel state variables base in KSEG0.
pub const EE_KERNEL_DATA_ADDR: u32 = 0x8001_1000;
/// Top of the EE kernel stack used by positive `$v1` syscalls.
pub const EE_KERNEL_STACK_TOP: u32 = 0x8001_FFF0;
/// Idle thread stub (`EENULL`) physical address (`ps2tek`, "BIOS Boot Process").
pub const EE_NULL_PHYS: u32 = 0x0008_1FC0;

// Offsets inside `EE_KERNEL_DATA_ADDR` (`0x8001_1000`).
const DATA_SAVED_USER_SP: i16 = 0x00;
const DATA_NEG_SAVED_RA: i16 = 0x04;
const DATA_MAIN_STACK_BASE: i16 = 0x08;
const DATA_HEAP_END: i16 = 0x0C;
const DATA_GS_IMR_LO: i16 = 0x10;
const DATA_GS_IMR_HI: i16 = 0x14;
const DATA_VSYNC_FLAG_PTR: i16 = 0x18;
const DATA_VSYNC_CSR_PTR: i16 = 0x1C;
const DATA_BOOT_DONE: i16 = 0x20;
const DATA_SIF_DMA_ID: i16 = 0x24;
const DATA_SIF_LAST_ID: i16 = 0x28;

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
const EE_SIF_MSFLG: u32 = 0xB000_F220;
const EE_SIF_SMFLG: u32 = 0xB000_F230;
const EE_GS_SMODE2: u32 = 0xB200_0020;
const EE_GS_CSR: u32 = 0xB200_1000;
const EE_GS_IMR: u32 = 0xB200_1010;

/// Main RAM size in bytes returned by syscall `7Fh` (32 MB; `ps2tek`, "Memory Map").
pub const EE_MAIN_RAM_SIZE: u32 = 0x0200_0000;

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

    // Syscall handlers (identified by hex `$v1` number from `ps2tek`, "BIOS EE Syscalls").
    let lbl_unimpl = a.new_label();
    let lbl_sys_01 = a.new_label();
    let lbl_sys_02 = a.new_label();
    let lbl_sys_04 = a.new_label();
    let lbl_sys_14 = a.new_label();
    let lbl_sys_15 = a.new_label();
    let lbl_sys_16 = a.new_label();
    let lbl_sys_17 = a.new_label();
    let lbl_sys_3c = a.new_label();
    let lbl_sys_3d = a.new_label();
    let lbl_sys_3e = a.new_label();
    let lbl_sys_64 = a.new_label();
    let lbl_sys_70 = a.new_label();
    let lbl_sys_71 = a.new_label();
    let lbl_sys_73 = a.new_label();
    let lbl_sys_74 = a.new_label();
    let lbl_sys_76 = a.new_label();
    let lbl_sys_77 = a.new_label();
    let lbl_sys_78 = a.new_label();
    let lbl_sys_7b = a.new_label();
    let lbl_sys_7f = a.new_label();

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

    // Clear BEV/DEV/EXL/ERL and enable CU0 | CU1 | CU2 | EDI (0x7002_0000).
    a.li32(reg::T0, 0x7002_0000);
    a.mtc0(reg::T0, cop0::STATUS);
    a.sync();

    // Set up initial EE boot TLB windows (`ps2tek`, "Memory Map",
    // "EE COP0 Memory Management"). Exact 48-entry retail TLB layout is not
    // known and will be settled by a TLBR test program (`docs/hw/bios.md`).
    const MASK_16KB: u32 = 0x003;
    const MASK_1MB: u32 = 0x0FF;
    const MASK_4MB: u32 = 0x3FF;
    const MASK_16MB: u32 = 0xFFF;
    const UNCACHED: u32 = 2;
    const CACHED: u32 = 3;
    const UCA: u32 = 7;

    let tlb_entries: [(u32, u32, u32, u32); 14] = [
        // 0: 32 MB cached main RAM (0000_0000h..01FF_FFFFh)
        (
            MASK_16MB,
            0x0000_0000,
            entry_lo(0x0000_0000, CACHED, true, true, true),
            entry_lo(0x0100_0000, CACHED, true, true, true),
        ),
        // 1: 32 MB uncached main RAM (2000_0000h..21FF_FFFFh)
        (
            MASK_16MB,
            0x2000_0000,
            entry_lo(0x0000_0000, UNCACHED, true, true, true),
            entry_lo(0x0100_0000, UNCACHED, true, true, true),
        ),
        // 2..=8: 31 MB uncached accelerated main RAM (3010_0000h..31FF_FFFFh)
        (
            MASK_1MB,
            0x3000_0000,
            entry_lo(0x0000_0000, UCA, false, false, true),
            entry_lo(0x0010_0000, UCA, true, true, true),
        ),
        (
            MASK_1MB,
            0x3020_0000,
            entry_lo(0x0020_0000, UCA, true, true, true),
            entry_lo(0x0030_0000, UCA, true, true, true),
        ),
        (
            MASK_1MB,
            0x3040_0000,
            entry_lo(0x0040_0000, UCA, true, true, true),
            entry_lo(0x0050_0000, UCA, true, true, true),
        ),
        (
            MASK_1MB,
            0x3060_0000,
            entry_lo(0x0060_0000, UCA, true, true, true),
            entry_lo(0x0070_0000, UCA, true, true, true),
        ),
        (
            MASK_4MB,
            0x3080_0000,
            entry_lo(0x0080_0000, UCA, true, true, true),
            entry_lo(0x00C0_0000, UCA, true, true, true),
        ),
        (
            MASK_4MB,
            0x3100_0000,
            entry_lo(0x0100_0000, UCA, true, true, true),
            entry_lo(0x0140_0000, UCA, true, true, true),
        ),
        (
            MASK_4MB,
            0x3180_0000,
            entry_lo(0x0180_0000, UCA, true, true, true),
            entry_lo(0x01C0_0000, UCA, true, true, true),
        ),
        // 9: I/O + VU0/VU1 (1000_0000h..11FF_FFFFh)
        (
            MASK_16MB,
            0x1000_0000,
            entry_lo(0x1000_0000, UNCACHED, true, true, true),
            entry_lo(0x1100_0000, UNCACHED, true, true, true),
        ),
        // 10: GS privileged registers (1200_0000h..13FF_FFFFh)
        (
            MASK_16MB,
            0x1200_0000,
            entry_lo(0x1200_0000, UNCACHED, true, true, true),
            entry_lo(0x1300_0000, UNCACHED, true, true, true),
        ),
        // 11: IOP RAM (1C00_0000h..1DFF_FFFFh)
        (
            MASK_16MB,
            0x1C00_0000,
            entry_lo(0x1C00_0000, UNCACHED, true, true, true),
            entry_lo(0x1D00_0000, UNCACHED, true, true, true),
        ),
        // 12: BIOS ROM window (1E00_0000h..1FFF_FFFFh)
        (
            MASK_16MB,
            0x1E00_0000,
            entry_lo(0x1E00_0000, UNCACHED, true, true, true),
            entry_lo(0x1F00_0000, UNCACHED, true, true, true),
        ),
        // 13: 16 KB scratchpad RAM (7000_0000h..7000_3FFFh, EntryLo0.S = 1)
        (
            MASK_16KB,
            0x7000_0000,
            (1u32 << 31) | entry_lo(0x0000_0000, UNCACHED, true, true, true),
            entry_lo(0x0000_0000, UNCACHED, false, false, true),
        ),
    ];

    for (idx, &(mask, vpn2, lo0, lo1)) in tlb_entries.iter().enumerate() {
        emit_tlb_entry(&mut a, idx as u32, mask, vpn2, lo0, lo1);
    }
    a.li32(reg::T0, tlb_entries.len() as u32);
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

    // Initialize kernel data block (`EE_KERNEL_DATA_ADDR`).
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

    // Enable EE DMAC master bit (`D_CTRL.DMAE = 1`) so SIF0/SIF1 transfers work
    // immediately after boot (`ps2tek`, "DMAC I/O").
    a.li32(reg::T0, EE_D_CTRL);
    a.addiu(reg::T1, reg::ZERO, 1);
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

    // 3. Signal EE SIFCMD ready (`MSFLG |= 0x20000`) and mark boot complete.
    a.li32(reg::T1, 0x0002_0000);
    a.sw(reg::T1, reg::T0, 0);
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
    a.li32(reg::T1, 1);
    a.sw(reg::T1, reg::T0, DATA_BOOT_DONE);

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

    // Positive `$v1`: switch to EE kernel stack, save `$ra`, dispatch via table.
    a.li32(reg::K0, EE_KERNEL_DATA_ADDR);
    a.sw(reg::SP, reg::K0, DATA_SAVED_USER_SP);
    a.li32(reg::SP, EE_KERNEL_STACK_TOP);
    a.addiu(reg::SP, reg::SP, -16);
    a.sw(reg::RA, reg::SP, 0);

    a.andi(reg::K0, reg::V1, 0xFF);
    a.sll(reg::K0, reg::K0, 2);
    a.li32(reg::K1, EE_SYSCALL_TABLE_ADDR);
    a.addu(reg::K1, reg::K1, reg::K0);
    a.lw(reg::K0, reg::K1, 0);
    a.jalr(reg::RA, reg::K0);
    a.nop();

    a.lw(reg::RA, reg::SP, 0);
    a.li32(reg::K0, EE_KERNEL_DATA_ADDR);
    a.lw(reg::SP, reg::K0, DATA_SAVED_USER_SP);
    a.eret();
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
    // Interrupt dispatcher (`8000_0200h` target): updates VSync pointers set by
    // syscall `73h` when INTC VBlank-start (bit 2) fires, then acknowledges.
    // ------------------------------------------------------------------------
    a.bind(lbl_interrupt);
    let irq_done = a.new_label();
    a.li32(reg::K0, EE_INTC_STAT);
    a.lw(reg::K1, reg::K0, 0);
    a.andi(reg::K0, reg::K1, 1 << 2); // EeIrq::VBlankStart (bit 2)
    a.beq(reg::K0, reg::ZERO, irq_done);
    a.nop();
    // Acknowledge VBlankStart in INTC_STAT (write-1-to-clear).
    a.li32(reg::K0, EE_INTC_STAT);
    a.li32(reg::K1, 1 << 2);
    a.sw(reg::K1, reg::K0, 0);

    // If syscall `73h` registered a non-NULL flag pointer, write 1 to it; if
    // both flag and CSR pointers are non-NULL, write GS_CSR to `*csr_out`
    // (`ps2tek`, "BIOS EE Syscalls" 73h).
    a.li32(reg::K0, EE_KERNEL_DATA_ADDR);
    a.lw(reg::K1, reg::K0, DATA_VSYNC_FLAG_PTR);
    a.beq(reg::K1, reg::ZERO, irq_done);
    a.nop();
    // Write 1 using $k0 so user GPRs remain untouched, then reload the kernel data base.
    a.addiu(reg::K0, reg::ZERO, 1);
    a.sw(reg::K0, reg::K1, 0);
    a.li32(reg::K0, EE_KERNEL_DATA_ADDR);
    a.lw(reg::K1, reg::K0, DATA_VSYNC_CSR_PTR);
    a.beq(reg::K1, reg::ZERO, irq_done);
    a.nop();
    a.li32(reg::K0, EE_GS_CSR);
    a.lw(reg::K0, reg::K0, 0);
    a.sw(reg::K0, reg::K1, 0);

    a.bind(irq_done);
    a.eret();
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

    // Syscall `3Ch` (Set up main thread stack: `$a0 = gp, $a1 = stack,
    // $a2 = stack_size, $a3 = args, $t0 = root`; `ps2tek`, "BIOS EE Syscalls" 3Ch).
    // If `$a1 == -1`, stack base is `RDRAM_END - stack_size` and top is `RDRAM_END`;
    // otherwise base is `$a1` and top is `$a1 + stack_size`. Returns stack top.
    a.bind(lbl_sys_3c);
    let stack_explicit = a.new_label();
    a.addiu(reg::T1, reg::ZERO, -1);
    a.bne(reg::A1, reg::T1, stack_explicit);
    a.nop();
    a.li32(reg::V0, EE_MAIN_RAM_SIZE);
    a.subu(reg::T2, reg::V0, reg::A2); // stack base = RDRAM_END - stack_size
    let stack_store = a.new_label();
    a.beq(reg::ZERO, reg::ZERO, stack_store);
    a.nop();
    a.bind(stack_explicit);
    a.mov(reg::T2, reg::A1);
    a.addu(reg::V0, reg::A1, reg::A2);
    a.bind(stack_store);
    a.li32(reg::T1, EE_KERNEL_DATA_ADDR);
    a.sw(reg::T2, reg::T1, DATA_MAIN_STACK_BASE);
    a.jr(reg::RA);
    a.nop();

    // Syscall `3Dh` (Set up heap: `$a0 = heap_start, $a1 = heap_size`;
    // `ps2tek`, "BIOS EE Syscalls" 3Dh). If `$a1 == -1` (or `$a0 == -1`), heap
    // ends at the main stack base; otherwise at `$a0 + $a1`.
    a.bind(lbl_sys_3d);
    let heap_use_stack = a.new_label();
    a.addiu(reg::T1, reg::ZERO, -1);
    a.beq(reg::A0, reg::T1, heap_use_stack);
    a.nop();
    a.beq(reg::A1, reg::T1, heap_use_stack);
    a.nop();
    a.addu(reg::V0, reg::A0, reg::A1);
    let heap_store = a.new_label();
    a.beq(reg::ZERO, reg::ZERO, heap_store);
    a.nop();
    a.bind(heap_use_stack);
    a.li32(reg::T1, EE_KERNEL_DATA_ADDR);
    a.lw(reg::V0, reg::T1, DATA_MAIN_STACK_BASE);
    a.bind(heap_store);
    a.li32(reg::T1, EE_KERNEL_DATA_ADDR);
    a.sw(reg::V0, reg::T1, DATA_HEAP_END);
    a.jr(reg::RA);
    a.nop();

    // Syscall `3Eh` (Return heap end; `ps2tek`, "BIOS EE Syscalls" 3Eh).
    a.bind(lbl_sys_3e);
    a.li32(reg::T0, EE_KERNEL_DATA_ADDR);
    a.lw(reg::V0, reg::T0, DATA_HEAP_END);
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

    // Mask IOP destination address to 24 bits; set IOP tag IRQ bit 30 on the
    // final descriptor while keeping END=0 so IOP ch 10 stays armed.
    a.li32(reg::T7, 0x00FF_FFFF);
    a.and(reg::T4, reg::T4, reg::T7);
    a.addiu(reg::T7, reg::ZERO, 1);
    let sys77_not_last_tag = a.new_label();
    a.bne(reg::T1, reg::T7, sys77_not_last_tag);
    a.nop();
    a.lui(reg::T7, 0x4000);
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

    // Syscall `7Fh` (Return EE main RAM size in bytes: 32 MB; `ps2tek`,
    // "BIOS EE Syscalls" 7Fh).
    a.bind(lbl_sys_7f);
    a.li32(reg::V0, EE_MAIN_RAM_SIZE);
    a.jr(reg::RA);
    a.nop();

    // ------------------------------------------------------------------------
    // Now all handler labels are bound: emit `lbl_init_table` to populate the
    // 256-entry syscall table at `EE_SYSCALL_TABLE_ADDR` at boot time.
    // ------------------------------------------------------------------------
    let unimpl_addr = a.label_addr(lbl_unimpl).expect("lbl_unimpl bound");
    let installed: [(usize, Label); 20] = [
        (0x01, lbl_sys_01),
        (0x02, lbl_sys_02),
        (0x04, lbl_sys_04),
        (0x14, lbl_sys_14),
        (0x15, lbl_sys_15),
        (0x16, lbl_sys_16),
        (0x17, lbl_sys_17),
        (0x3C, lbl_sys_3c),
        (0x3D, lbl_sys_3d),
        (0x3E, lbl_sys_3e),
        (0x64, lbl_sys_64),
        (0x70, lbl_sys_70),
        (0x71, lbl_sys_71),
        (0x73, lbl_sys_73),
        (0x74, lbl_sys_74),
        (0x76, lbl_sys_76),
        (0x77, lbl_sys_77),
        (0x78, lbl_sys_78),
        (0x7B, lbl_sys_7b),
        (0x7F, lbl_sys_7f),
    ];
    let mut syscall_table = [unimpl_addr; EE_SYSCALL_TABLE_LEN];
    for &(num, lbl) in &installed {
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
    for &(num, _) in &installed {
        let addr = syscall_table[num];
        a.li32(reg::T2, addr);
        a.sw(reg::T2, reg::T0, (num * 4) as i16);
    }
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
