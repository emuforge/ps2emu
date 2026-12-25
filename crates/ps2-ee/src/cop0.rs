//! COP0: the Emotion Engine's system control coprocessor.
//!
//! Covers:
//! - The 22 COP0 registers named in ps2tek ("EE COP0 Registers")
//! - Level 1 and Level 2 exceptions and vectors (ps2tek, "EE COP0 Exception
//!   Handling"; MIPS R4000 Microprocessor User's Manual, Chapter 5)
//! - Virtual-to-physical translation across the five MIPS memory segments and
//!   the 48-entry even/odd TLB, including the scratchpad `S` bit (ps2tek,
//!   "EE COP0 Memory Management"; MIPS R4000 User's Manual, Chapter 4 and
//!   Appendix A)
//! - The `Count`/`Compare` timer as a [`Timed`] part (ps2tek, "EE COP0 Timer")

use forge_state::state_struct;
use ps2_types::Cycle;
use ps2_types::sched::{NEVER, Timed};

use crate::RESET_VECTOR;

/// Number of entries in the Emotion Engine's TLB (ps2tek, "EE COP0 Memory
/// Management").
pub const TLB_ENTRIES: usize = 48;

/// COP0 register numbers (ps2tek, "EE COP0 Registers").
pub mod reg {
    /// `$0` - TLB index for `TLBR`/`TLBWI` and probe result for `TLBP`.
    pub const INDEX: u8 = 0;
    /// `$1` - Pseudo-random TLB index for `TLBWR`, bounded by `[Wired, 47]`.
    pub const RANDOM: u8 = 1;
    /// `$2` - Low half of even TLB page (plus bit 31 `S` scratchpad flag).
    pub const ENTRY_LO0: u8 = 2;
    /// `$3` - Low half of odd TLB page.
    pub const ENTRY_LO1: u8 = 3;
    /// `$4` - Page table pointer and `BadVPN2` (MIPS R4000 Ch. 5).
    pub const CONTEXT: u8 = 4;
    /// `$5` - TLB page size mask (bits 24..13).
    pub const PAGE_MASK: u8 = 5;
    /// `$6` - Lower bound of `Random` (bits 5..0).
    pub const WIRED: u8 = 6;
    /// `$8` - Virtual address of the most recent address/TLB exception.
    pub const BAD_VADDR: u8 = 8;
    /// `$9` - Free-running 32-bit EE cycle counter.
    pub const COUNT: u8 = 9;
    /// `$10` - High half of TLB entry (`VPN2` bits 31..13, `ASID` bits 7..0).
    pub const ENTRY_HI: u8 = 10;
    /// `$11` - Timer compare register; match with `Count` sets `Cause` bit 15.
    pub const COMPARE: u8 = 11;
    /// `$12` - Processor status and interrupt masks.
    pub const STATUS: u8 = 12;
    /// `$13` - Exception cause, pending interrupts and delay-slot flags.
    pub const CAUSE: u8 = 13;
    /// `$14` - Level 1 exception program counter.
    pub const EPC: u8 = 14;
    /// `$15` - Processor implementation and revision identifier.
    pub const PRID: u8 = 15;
    /// `$16` - Configuration register (cache enables and mode bits).
    pub const CONFIG: u8 = 16;
    /// `$23` - Physical address of the most recent bus error.
    pub const BAD_PADDR: u8 = 23;
    /// `$24` - Debug breakpoint control register.
    pub const DEBUG: u8 = 24;
    /// `$25` - Performance counter register.
    pub const PERF: u8 = 25;
    /// `$28` - Cache tag low register.
    pub const TAG_LO: u8 = 28;
    /// `$29` - Cache tag high register.
    pub const TAG_HI: u8 = 29;
    /// `$30` - Level 2 (error) exception program counter.
    pub const ERROR_EPC: u8 = 30;
}

/// Bit masks for COP0 `Status` (`$12`), from ps2tek ("EE COP0 Exception
/// Handling") and the MIPS R4000 Microprocessor User's Manual (Chapter 5).
pub mod status {
    /// Bit 0: `IE` - Interrupt enable.
    pub const IE: u32 = 1 << 0;
    /// Bit 1: `EXL` - Level 1 exception level (forces kernel mode).
    pub const EXL: u32 = 1 << 1;
    /// Bit 2: `ERL` - Level 2 error level (forces kernel mode).
    pub const ERL: u32 = 1 << 2;
    /// Bits 4..3: `KSU` - Privilege level (`0` = Kernel, `1` = Supervisor, `2` = User).
    pub const KSU_MASK: u32 = 0b11 << 3;
    /// Bit 10: `INT0` enable (INTC). Confirmed by TX79 Rev. 2.0 Table 4-12
    /// (`IM[2]`), MIPS R4000 Ch. 5, and ps2tek "EE COP0 Exception Handling".
    pub const IM_INT0: u32 = 1 << 10;
    /// Bit 11: `INT1` enable (DMAC). Confirmed by TX79 Rev. 2.0 Table 4-12
    /// (`IM[3]`), MIPS R4000 Ch. 5, and ps2tek "EE COP0 Exception Handling".
    pub const IM_INT1: u32 = 1 << 11;
    /// Bit 12: `BEM` - Bus error mask (when set, bus errors are disabled).
    pub const BEM: u32 = 1 << 12;
    /// Bit 15: `INT5` enable (COP0 timer). Confirmed by TX79 Rev. 2.0 Table
    /// 4-12 (`IM[7]`), MIPS R4000 Ch. 5, and ps2tek "EE COP0 Exception Handling".
    pub const IM_TIMER: u32 = 1 << 15;
    /// Mask of interrupt-enable bits used by the EE (`INT0`, `INT1`, `INT5`).
    pub const IM_EE_MASK: u32 = IM_INT0 | IM_INT1 | IM_TIMER;
    /// Bit 16: `EIE` - Master interrupt enable (controlled by `EI`/`DI`).
    pub const EIE: u32 = 1 << 16;
    /// Bit 17: `EDI` - When clear, `EI`/`DI` only work in kernel mode.
    pub const EDI: u32 = 1 << 17;
    /// Bit 18: `CH` - Status of most recent Cache Hit instruction (`0` = miss, `1` = hit).
    pub const CH: u32 = 1 << 18;
    /// Bit 22: `BEV` - Bootstrap vectors for Level 1 exceptions.
    pub const BEV: u32 = 1 << 22;
    /// Bit 23: `DEV` - Bootstrap vectors for Level 2 exceptions.
    pub const DEV: u32 = 1 << 23;
    /// Bit 28: `CU0` - COP0 usable in non-kernel modes.
    pub const CU0: u32 = 1 << 28;
    /// Bit 29: `CU1` - COP1 (FPU) usable.
    pub const CU1: u32 = 1 << 29;
    /// Bit 30: `CU2` - COP2 (VU0) usable.
    pub const CU2: u32 = 1 << 30;
    /// Bit 31: `CU3` - COP3 usable.
    pub const CU3: u32 = 1 << 31;
}

/// Bit masks for COP0 `Cause` (`$13`), from ps2tek ("EE COP0 Exception
/// Handling") and the MIPS R4000 Microprocessor User's Manual (Chapter 5).
pub mod cause {
    /// Bits 6..2: `ExcCode` field shift.
    pub const EXC_CODE_SHIFT: u32 = 2;
    /// Bits 6..2: `ExcCode` field mask.
    pub const EXC_CODE_MASK: u32 = 0x1F << EXC_CODE_SHIFT;
    /// Bit 10: `INT0` (INTC) interrupt pending (`IP2`).
    pub const IP_INT0: u32 = 1 << 10;
    /// Bit 11: `INT1` (DMAC) interrupt pending (`IP3`).
    pub const IP_INT1: u32 = 1 << 11;
    /// Bit 15: `INT5` (COP0 timer) interrupt pending (`IP7`).
    pub const IP_TIMER: u32 = 1 << 15;
    /// Bits 18..16: Level 2 `ErrorCode` field shift.
    pub const ERR_CODE_SHIFT: u32 = 16;
    /// Bits 18..16: Level 2 `ErrorCode` field mask.
    pub const ERR_CODE_MASK: u32 = 0b111 << ERR_CODE_SHIFT;
    /// Bits 29..28: Coprocessor number (`CE`) on Coprocessor Unusable exception.
    pub const CE_SHIFT: u32 = 28;
    /// Bits 29..28: `CE` field mask.
    pub const CE_MASK: u32 = 0b11 << CE_SHIFT;
    /// Bit 30: `BD2` - Level 2 exception occurred in a branch delay slot.
    pub const BD2: u32 = 1 << 30;
    /// Bit 31: `BD` - Level 1 exception occurred in a branch delay slot.
    pub const BD: u32 = 1 << 31;
}

/// Bit masks for COP0 `Config` (`$16`), from Toshiba *TX System RISC: TX79
/// Core Architecture* (Rev. 2.0, Chapter 4, Table 4-16, pp. 4-23..4-24).
pub mod config {
    /// Bits 2..0: `K0` - `kseg0` cache coherency algorithm (`2` = uncached,
    /// `3` = cached write-back, `7` = uncached accelerated).
    pub const K0_MASK: u32 = 0b111;
    /// Bits 8..6: `DC` - Data cache size (`1` = 8 KB; read-only).
    pub const DC_8KB: u32 = 1 << 6;
    /// Bits 11..9: `IC` - Instruction cache size (`2` = 16 KB; read-only).
    pub const IC_16KB: u32 = 2 << 9;
    /// Bit 12: `BPE` - Branch prediction enable.
    pub const BPE: u32 = 1 << 12;
    /// Bit 13: `NBE` - Non-blocking load enable.
    pub const NBE: u32 = 1 << 13;
    /// Bit 16: `DCE` - Data cache enable (`0` = bypassed, `1` = enabled).
    pub const DCE: u32 = 1 << 16;
    /// Bit 17: `ICE` - Instruction cache enable (`0` = bypassed, `1` = enabled).
    pub const ICE: u32 = 1 << 17;
    /// Bit 18: `DIE` - Double-issue enable.
    pub const DIE: u32 = 1 << 18;
    /// Mask of software-writable `Config` bits (`DIE`, `ICE`, `DCE`, `NBE`,
    /// `BPE`, `K0`). Hardware fields (`EC`, `IC`, `DC`) are read-only.
    pub const WRITABLE_MASK: u32 = DIE | ICE | DCE | NBE | BPE | K0_MASK;
    /// Power-on reset `Config` value: 16 KB I-Cache, 8 KB D-Cache, `ICE = 0`,
    /// `DCE = 0`, `K0 = 3` (TX79 Rev. 2.0, Table 4-16).
    pub const RESET_VALUE: u32 = IC_16KB | DC_8KB | 3;
}

/// Bit masks for COP0 `PCCR` (`$25`, `MFPS`/`MTPS`), from Toshiba *TX System
/// RISC: TX79 Core Architecture* (Rev. 2.0, Chapter 4, Tables 4-20..4-22) and
/// `ps2autotests` `97469ff` `cpu/ee_cop0/performance.elf`.
pub mod pccr {
    /// Bit 1: `EXL0` - Counter 0 enabled in Level 1 exception mode (`EXL = 1`).
    pub const EXL0: u32 = 1 << 1;
    /// Bit 2: `K0` - Counter 0 enabled in Kernel mode.
    pub const K0: u32 = 1 << 2;
    /// Bit 3: `S0` - Counter 0 enabled in Supervisor mode.
    pub const S0: u32 = 1 << 3;
    /// Bit 4: `U0` - Counter 0 enabled in User mode.
    pub const U0: u32 = 1 << 4;
    /// Bits 9..5: `Event0` selector shift for Counter 0.
    pub const EVENT0_SHIFT: u32 = 5;
    /// Bit 11: `EXL1` - Counter 1 enabled in Level 1 exception mode (`EXL = 1`).
    pub const EXL1: u32 = 1 << 11;
    /// Bit 12: `K1` - Counter 1 enabled in Kernel mode.
    pub const K1: u32 = 1 << 12;
    /// Bit 13: `S1` - Counter 1 enabled in Supervisor mode.
    pub const S1: u32 = 1 << 13;
    /// Bit 14: `U1` - Counter 1 enabled in User mode.
    pub const U1: u32 = 1 << 14;
    /// Bits 19..15: `Event1` selector shift for Counter 1.
    pub const EVENT1_SHIFT: u32 = 15;
    /// 5-bit event selector mask for `Event0` and `Event1`.
    pub const EVENT_MASK: u32 = 0x1F;
    /// Bit 31: `CTE` - Global performance counter enable.
    pub const CTE: u32 = 1 << 31;
    /// Writable bit mask of `PCCR` (`CTE`, bits 19..11, and bits 9..1;
    /// `0x7FFF_FFFF` writes `0x000F_FBFE` in `ps2autotests` `performance.elf`).
    pub const WRITABLE_MASK: u32 = 0x800F_FBFE;
    /// Event code `1`: processor cycles (both Counter 0 and Counter 1;
    /// `ps2autotests` `97469ff` `cpu/ee_cop0/performance.elf`).
    pub const EVENT_PROCESSOR_CYCLES: u32 = 1;
}

/// Default `PRId` (`$15`) implementation field for the TX79/C790 core
/// (`Imp = 0x38`; TX79 Rev. 2.0, Chapter 4, Table 4-15, p. 4-22). Exact PS2
/// R5900 revision byte awaits `ps2autotests` `cpu/`.
pub const PRID_TX79: u32 = 0x0000_3800;

/// Privilege level of the processor (ps2tek, "EE COP0 Exception Handling").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Privilege {
    /// Kernel mode (`KSU == 0`, or `EXL == 1`, or `ERL == 1`).
    Kernel,
    /// Supervisor mode (`KSU == 1` with `EXL == 0` and `ERL == 0`).
    Supervisor,
    /// User mode (`KSU == 2` with `EXL == 0` and `ERL == 0`).
    User,
}

/// Level 1 exception codes (`Cause.ExcCode`, bits 6..2), from ps2tek ("EE COP0
/// Exception Handling") and the MIPS R4000 Microprocessor User's Manual
/// (Table 5-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ExcCode {
    /// `00h` - External or COP0 timer interrupt.
    Interrupt = 0x00,
    /// `01h` - TLB Modified (store to valid page with `D == 0`).
    TlbModified = 0x01,
    /// `02h` - TLB Refill or TLB Invalid on instruction fetch or load.
    TlbLoad = 0x02,
    /// `03h` - TLB Refill or TLB Invalid on store.
    TlbStore = 0x03,
    /// `04h` - Address Error on instruction fetch or load.
    AddressErrorLoad = 0x04,
    /// `05h` - Address Error on store.
    AddressErrorStore = 0x05,
    /// `06h` - Bus Error on instruction fetch.
    BusErrorInstr = 0x06,
    /// `07h` - Bus Error on data load/store.
    BusErrorData = 0x07,
    /// `08h` - `SYSCALL` instruction.
    Syscall = 0x08,
    /// `09h` - `BREAK` instruction.
    Breakpoint = 0x09,
    /// `0Ah` - Reserved instruction.
    ReservedInstruction = 0x0A,
    /// `0Bh` - Coprocessor unusable.
    CoprocessorUnusable = 0x0B,
    /// `0Ch` - Arithmetic signed overflow.
    Overflow = 0x0C,
    /// `0Dh` - Trap instruction (`TGE`, `TLT`, `TEQ`, `TNE`, and immediate forms).
    Trap = 0x0D,
}

/// Level 1 exception vector selector (ps2tek, "EE COP0 Exception Handling";
/// MIPS R4000 User's Manual, Chapter 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level1Kind {
    /// TLB miss (no matching entry): uses `80000000h` / `BFC00200h` when
    /// `Status.EXL == 0`, else the common vector `80000180h` / `BFC00380h`
    /// (MIPS R4000 User's Manual, Figure 5-17).
    TlbRefill,
    /// Interrupt: uses `80000200h` / `BFC00400h` (ps2tek, "EE COP0 Exception
    /// Handling").
    Interrupt,
    /// All other Level 1 exceptions (including TLB Invalid and TLB Modified):
    /// uses `80000180h` / `BFC00380h`.
    General,
}

/// Level 2 error exception codes (`Cause.ErrorCode`, bits 18..16), from ps2tek
/// ("EE COP0 Exception Handling").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Level2Kind {
    /// `00h` - Reset (`BFC00000h`).
    Reset = 0x00,
    /// `01h` - Non-maskable interrupt (`BFC00000h`).
    Nmi = 0x01,
    /// `02h` - Performance counter (`80000080h` / `BFC00280h`).
    PerfCounter = 0x02,
    /// `03h` - Debug (`80000100h` / `BFC00300h`).
    Debug = 0x03,
}

/// Cacheability attribute of a translated memory access (ps2tek, "EE COP0
/// Memory Management").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheMode {
    /// Uncached (`C == 2`, or `kseg1`).
    Uncached,
    /// Cached (`C == 3`, or `kseg0` when caches are enabled).
    Cached,
    /// Uncached accelerated (`C == 7`).
    UncachedAccelerated,
}

/// Kind of memory access for virtual-to-physical translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessKind {
    /// Instruction fetch.
    Fetch,
    /// Data load.
    Load,
    /// Data store.
    Store,
}

/// Result of translating a virtual address through the MIPS segments and TLB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Translation {
    /// Physical address on `EeBus` with its cacheability mode.
    Physical {
        /// 32-bit physical address.
        phys: u32,
        /// Cache mode for this access.
        cache: CacheMode,
    },
    /// Scratchpad access (TLB entry had `S == 1`; ps2tek, "EE COP0 Memory
    /// Management"). Offset is within the 16 KB scratchpad (`EeBus::scratchpad`).
    Scratchpad {
        /// Byte offset inside the 16 KB scratchpad.
        offset: u32,
    },
}

/// Failure during virtual-to-physical address translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranslationFault {
    /// Exception code to record in `Cause.ExcCode`.
    pub code: ExcCode,
    /// Vector class (`TlbRefill` vs `General`).
    pub kind: Level1Kind,
    /// Whether `Context` and `EntryHi.VPN2` are updated (true for TLB faults,
    /// false for segment privilege Address Error; MIPS R4000 Ch. 5).
    pub is_tlb: bool,
}

/// One of the 48 even/odd paired TLB entries (ps2tek, "EE COP0 Memory
/// Management").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TlbEntry {
    /// Page size mask (bits 24..13 shifted to bits 11..0, matching `PageMask >> 13`).
    pub mask: u16,
    /// Virtual page number / 2 (19 bits, `EntryHi[31:13]`).
    pub vpn2: u32,
    /// 8-bit Address Space ID (`EntryHi[7:0]`).
    pub asid: u8,
    /// Global bit: true when both `EntryLo0.G` and `EntryLo1.G` were set on write.
    pub global: bool,
    /// Scratchpad bit (`EntryLo0` bit 31): redirects accesses to scratchpad RAM.
    pub scratchpad: bool,
    /// Even page frame number (20 bits, `EntryLo0[25:6]`).
    pub pfn0: u32,
    /// Even page cache mode (3 bits, `EntryLo0[5:3]`).
    pub c0: u8,
    /// Even page dirty bit (`EntryLo0[2]`).
    pub d0: bool,
    /// Even page valid bit (`EntryLo0[1]`).
    pub v0: bool,
    /// Odd page frame number (20 bits, `EntryLo1[25:6]`).
    pub pfn1: u32,
    /// Odd page cache mode (3 bits, `EntryLo1[5:3]`).
    pub c1: u8,
    /// Odd page dirty bit (`EntryLo1[2]`).
    pub d1: bool,
    /// Odd page valid bit (`EntryLo1[1]`).
    pub v1: bool,
}

state_struct!(TlbEntry {
    mask,
    vpn2,
    asid,
    global,
    scratchpad,
    pfn0,
    c0,
    d0,
    v0,
    pfn1,
    c1,
    d1,
    v1,
});

impl TlbEntry {
    /// Returns the `PageMask` register value (`mask << 13`).
    #[must_use]
    pub const fn page_mask_reg(self) -> u32 {
        (self.mask as u32 & 0x0FFF) << 13
    }

    /// Returns whether `vpn2_query` (bits 31..13 of a VA) and `asid_query`
    /// match this entry (MIPS R4000 User's Manual, Appendix A `TLBP`).
    ///
    /// When `EntryLo0.S` (`scratchpad`) is set, the R5900 maps a single 16 KB
    /// scratchpad window (`vaddr[31:14]`, ignoring `PageMask`; TX79 Rev. 2.0
    /// Ch. 6 "Scratchpad RAM", `ps2tek` "EE COP0 Memory Management").
    #[must_use]
    pub const fn matches(self, vpn2_query: u32, asid_query: u8) -> bool {
        let mask19 = if self.scratchpad { !1u32 } else { !(self.mask as u32 & 0x0FFF) };
        ((self.vpn2 & mask19) == (vpn2_query & mask19)) && (self.global || self.asid == asid_query)
    }

    /// Translates `vaddr` using this matched entry.
    ///
    /// Computes the page size from `mask` (4 KB when `mask == 0`, 16 KB when
    /// `0x003`, ..., 16 MB when `0xFFF`; ps2tek, "EE COP0 Memory Management").
    /// Scratchpad entries (`EntryLo0.S == 1`) always map the 16 KB window
    /// using `EntryLo0`'s `V`/`D`/`C` bits.
    #[must_use]
    pub const fn translate(self, vaddr: u32) -> (bool, bool, u8, u32) {
        if self.scratchpad {
            return (self.v0, self.d0, self.c0, vaddr & (ps2_types::map::SCRATCHPAD_LEN - 1));
        }
        // Number of bits in one page offset: 12 + count_ones(mask) for valid
        // masks (0x000 => 12, 0x003 => 14, 0x00F => 16, ..., 0xFFF => 24).
        let page_bits = 12 + (self.mask & 0x0FFF).count_ones();
        let page_offset_mask = (1u32 << page_bits) - 1;
        let is_odd = ((vaddr >> page_bits) & 1) != 0;
        let (v, d, c, pfn) = if is_odd {
            (self.v1, self.d1, self.c1, self.pfn1)
        } else {
            (self.v0, self.d0, self.c0, self.pfn0)
        };
        let pfn_mask = !(self.mask as u32 & 0x0FFF);
        // PFN aligns on 4 KB units (shift 12); low bits covered by `mask` come
        // from the virtual page offset (MIPS R4000 Ch. 4, Figure 4-9).
        let phys = ((pfn & pfn_mask) << 12) | (vaddr & page_offset_mask);
        (v, d, c, phys)
    }
}

/// The COP0 `Count`/`Compare` timer (ps2tek, "EE COP0 Timer").
///
/// `Count` increments by 1 every EE cycle. When `Count` reaches `Compare`,
/// `pending` becomes true (driving `Cause` bit 15, `IP7`). Writing `Compare`
/// clears `pending`.
///
/// Implements [`Timed`] so the scheduler or EE loop can advance it lazily in
/// one call and still get identical results to stepping one cycle at a time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cop0Timer {
    /// The EE cycle this timer has caught up to.
    pub at: Cycle,
    /// `$9` (`Count`): 32-bit cycle counter.
    pub count: u32,
    /// `$11` (`Compare`): compare target.
    pub compare: u32,
    /// Whether a `Count == Compare` match has raised `Cause` bit 15.
    pub pending: bool,
}

state_struct!(Cop0Timer { at, count, compare, pending });

impl Cop0Timer {
    /// Writes `$9` (`Count`).
    pub const fn write_count(&mut self, value: u32) {
        self.count = value;
    }

    /// Writes `$11` (`Compare`) and clears the pending timer interrupt
    /// (ps2tek, "EE COP0 Timer").
    pub const fn write_compare(&mut self, value: u32) {
        self.compare = value;
        self.pending = false;
    }

    /// Number of EE cycles until `count` next equals `compare` (1..=2^32).
    #[must_use]
    const fn cycles_until_match(&self) -> u64 {
        let diff = self.compare.wrapping_sub(self.count);
        if diff == 0 { 1u64 << 32 } else { diff as u64 }
    }
}

impl Timed for Cop0Timer {
    fn next_event(&self) -> Cycle {
        if self.pending {
            return NEVER;
        }
        self.at.saturating_add(self.cycles_until_match())
    }

    fn catch_up(&mut self, to: Cycle) {
        if to <= self.at {
            return;
        }
        let elapsed = to - self.at;
        if !self.pending && elapsed >= self.cycles_until_match() {
            self.pending = true;
        }
        self.count = self.count.wrapping_add(elapsed as u32);
        self.at = to;
    }
}

/// Non-serialized version counter ignored by structural equality checks.
#[derive(Clone, Copy, Debug, Default)]
struct TlbVersion(u32);

impl PartialEq for TlbVersion {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for TlbVersion {}

/// Complete COP0 register file and 48-entry TLB.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cop0 {
    /// `$0` - `Index` (bit 31 `P` probe fail, bits 5..0 entry index).
    pub index: u32,
    /// `$1` - `Random` (bits 5..0, `[Wired, 47]`).
    pub random: u32,
    /// `$2` - `EntryLo0`.
    pub entry_lo0: u32,
    /// `$3` - `EntryLo1`.
    pub entry_lo1: u32,
    /// `$4` - `Context`.
    pub context: u32,
    /// `$5` - `PageMask`.
    pub page_mask: u32,
    /// `$6` - `Wired` (bits 5..0).
    pub wired: u32,
    /// `$8` - `BadVAddr`.
    pub bad_vaddr: u32,
    /// `$9` (`Count`) and `$11` (`Compare`) timer.
    pub timer: Cop0Timer,
    /// `$10` - `EntryHi`.
    pub entry_hi: u32,
    /// `$12` - `Status`.
    pub status: u32,
    /// `$13` - `Cause` (timer pending bit 15 is merged from `timer.pending`).
    pub cause: u32,
    /// `$14` - `EPC`.
    pub epc: u32,
    /// `$15` - `PRid` (implementation `0x38` per TX79 Rev. 2.0 Table 4-15;
    /// exact PS2 R5900 revision byte awaits `ps2autotests`).
    pub prid: u32,
    /// `$16` - `Config` (TX79 Rev. 2.0 Table 4-16: `DIE`, `ICE`, `DCE`, `NBE`,
    /// `BPE`, `IC`, `DC`, `K0`).
    pub config: u32,
    /// `$23` - `BadPAddr`.
    pub bad_paddr: u32,
    /// `$24` - `Debug`.
    pub debug: u32,
    /// `$25` - Performance counter control register (`PCCR`, `MFPS`/`MTPS`).
    pub perf: u32,
    /// `$25` - Performance counter 0 (`PCR0`, even `MFPC`/`MTPC` specifiers).
    pub pcr0: u32,
    /// `$25` - Performance counter 1 (`PCR1`, odd `MFPC`/`MTPC` specifiers).
    pub pcr1: u32,
    /// `$28` - `TagLo`.
    pub tag_lo: u32,
    /// `$29` - `TagHi`.
    pub tag_hi: u32,
    /// `$30` - `ErrorEPC`.
    pub error_epc: u32,
    /// External `CPCOND0` condition signal tested by `BC0F`/`BC0T`/`BC0FL`/`BC0TL`.
    /// Driven by `ps2-core` from the DMAC's `D_PCR`/`D_STAT` condition
    /// (`((~D_PCR[9:0] | D_STAT[9:0]) & 0x3FF) == 0x3FF`; ps2tek, "DMAC I/O",
    /// `docs/hw/bus.md`).
    pub cpcond0: bool,
    /// The 48-entry TLB (ps2tek, "EE COP0 Memory Management").
    pub tlb: [TlbEntry; TLB_ENTRIES],
    /// Monotonic version incremented on every TLB mutation (never serialized).
    tlb_version: TlbVersion,
}

state_struct!(
    Cop0 {
        index,
        random,
        entry_lo0,
        entry_lo1,
        context,
        page_mask,
        wired,
        bad_vaddr,
        timer,
        entry_hi,
        status,
        cause,
        epc,
        prid,
        config,
        bad_paddr,
        debug,
        perf,
        pcr0,
        pcr1,
        tag_lo,
        tag_hi,
        error_epc,
        cpcond0,
        tlb,
    }
    skip { tlb_version }
);

impl Default for Cop0 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cop0 {
    /// Creates COP0 in its power-on reset state (MIPS R4000 User's Manual,
    /// Chapter 5, Figure 5-14; ps2tek, "EE COP0 Memory Management").
    #[must_use]
    pub fn new() -> Self {
        let mut tlb = [TlbEntry::default(); TLB_ENTRIES];
        for (i, entry) in tlb.iter_mut().enumerate() {
            // Unreachable kseg0 VPN2 (0x8000_0000.. is direct-mapped and never
            // looked up in the TLB) so reset entries cannot falsely match VA
            // 0x0000_0000 on translation or TLBP with EntryHi == 0.
            entry.vpn2 = (0x8000_0000u32 >> 13) + (i as u32);
        }
        Self {
            index: 0,
            random: (TLB_ENTRIES - 1) as u32,
            entry_lo0: 0,
            entry_lo1: 0,
            context: 0,
            page_mask: 0,
            wired: 0,
            bad_vaddr: 0,
            timer: Cop0Timer::default(),
            entry_hi: 0,
            // MIPS R4000 Ch. 5 Figure 5-14: BEV=1, ERL=1 on reset.
            // CU0..CU2 reset values are not stated in ps2tek; CU0=1 enables
            // kernel boot, while ERL=1 already grants kernel access to COP0.
            status: status::BEV | status::ERL,
            cause: 0,
            epc: 0,
            prid: PRID_TX79,
            config: config::RESET_VALUE,
            bad_paddr: 0,
            debug: 0,
            perf: 0,
            pcr0: 0,
            pcr1: 0,
            tag_lo: 0,
            tag_hi: 0,
            error_epc: 0,
            cpcond0: false,
            tlb,
            tlb_version: TlbVersion(1),
        }
    }

    /// Resets COP0 to its power-on state at cycle 0.
    pub fn reset(&mut self) {
        let next_ver = self.tlb_version.0.wrapping_add(1);
        *self = Self::new();
        self.tlb_version = TlbVersion(next_ver);
    }

    /// Current effective privilege level (ps2tek, "EE COP0 Exception
    /// Handling": `EXL` or `ERL` forces kernel mode regardless of `KSU`).
    #[must_use]
    pub const fn privilege(&self) -> Privilege {
        if (self.status & (status::EXL | status::ERL)) != 0 {
            return Privilege::Kernel;
        }
        match (self.status & status::KSU_MASK) >> 3 {
            0 => Privilege::Kernel,
            1 => Privilege::Supervisor,
            _ => Privilege::User,
        }
    }

    /// Returns whether coprocessor `cop` (`0..=3`) is currently usable.
    ///
    /// COP0 is always usable in Kernel mode regardless of `Status.CU0` (MIPS
    /// R4000 User's Manual, Chapter 5, Status Register).
    #[must_use]
    pub const fn coprocessor_usable(&self, cop: u8) -> bool {
        if cop == 0 && matches!(self.privilege(), Privilege::Kernel) {
            return true;
        }
        (self.status & (1u32 << (28 + cop))) != 0
    }

    /// Returns whether `EI` and `DI` are currently allowed to modify `Status.EIE`
    /// (ps2tek, "EE COP0 Exception Handling": if `Status.EDI` is not set,
    /// `EI`/`DI` only work in kernel mode).
    #[must_use]
    pub const fn ei_di_enabled(&self) -> bool {
        (self.status & status::EDI) != 0 || matches!(self.privilege(), Privilege::Kernel)
    }

    /// Returns whether the instruction cache is enabled (`Config.ICE == 1`;
    /// TX79 Rev. 2.0, Table 4-16).
    #[must_use]
    pub const fn icache_enabled(&self) -> bool {
        (self.config & config::ICE) != 0
    }

    /// Returns whether the data cache is enabled (`Config.DCE == 1`; TX79
    /// Rev. 2.0, Table 4-16).
    #[must_use]
    pub const fn dcache_enabled(&self) -> bool {
        (self.config & config::DCE) != 0
    }

    /// Updates `Status.CH` (bit 18) after a Data Cache hit-type `CACHE`
    /// instruction (TX79 Rev. 2.0, Table 4-12; ps2tek, "EE COP0 Exception
    /// Handling").
    pub const fn set_cache_hit(&mut self, hit: bool) {
        if hit {
            self.status |= status::CH;
        } else {
            self.status &= !status::CH;
        }
    }

    /// Sets or clears the external `INT0` (INTC) pending line in `Cause`.
    pub const fn set_int0(&mut self, asserted: bool) {
        if asserted {
            self.cause |= cause::IP_INT0;
        } else {
            self.cause &= !cause::IP_INT0;
        }
    }

    /// Sets or clears the external `INT1` (DMAC) pending line in `Cause`.
    pub const fn set_int1(&mut self, asserted: bool) {
        if asserted {
            self.cause |= cause::IP_INT1;
        } else {
            self.cause &= !cause::IP_INT1;
        }
    }

    /// Returns the effective `Cause` register value with the timer pending bit
    /// (`IP7`, bit 15) synchronized from [`Cop0Timer`].
    #[must_use]
    pub const fn cause_value(&self) -> u32 {
        if self.timer.pending {
            self.cause | cause::IP_TIMER
        } else {
            self.cause & !cause::IP_TIMER
        }
    }

    /// Returns whether an unmasked interrupt is pending and enabled
    /// (ps2tek, "EE COP0 Exception Handling":
    /// `Status.IE && Status.EIE && !Status.EXL && !Status.ERL` and at least
    /// one enabled `IP` bit set).
    #[must_use]
    pub const fn interrupt_pending(&self) -> bool {
        let enabled = (self.status & (status::IE | status::EIE)) == (status::IE | status::EIE)
            && (self.status & (status::EXL | status::ERL)) == 0;
        if !enabled {
            return false;
        }
        let pending = self.cause_value() & self.status & status::IM_EE_MASK;
        pending != 0
    }

    /// Decrements `Random` after executing an instruction, wrapping from
    /// `Wired` back to 47 (ps2tek, "EE COP0 Memory Management"; MIPS R4000
    /// User's Manual, Chapter 4).
    pub const fn tick_random(&mut self) {
        let raw = self.wired & 0x3F;
        let max_idx = (TLB_ENTRIES - 1) as u32;
        let wired = if raw > max_idx { max_idx } else { raw };
        if self.random <= wired || self.random >= TLB_ENTRIES as u32 {
            self.random = max_idx;
        } else {
            self.random -= 1;
        }
    }

    /// Decrements `Random` `n` times in O(1), matching `n` calls to
    /// [`Self::tick_random`] bit-for-bit.
    #[inline]
    pub const fn tick_random_n(&mut self, n: u64) {
        if n == 0 {
            return;
        }
        let raw = self.wired & 0x3F;
        let max_idx = (TLB_ENTRIES - 1) as u32;
        let wired = if raw > max_idx { max_idx } else { raw };
        // First tick normalizes any out-of-range `random`.
        if self.random <= wired || self.random >= TLB_ENTRIES as u32 {
            self.random = max_idx;
        } else {
            self.random -= 1;
        }
        let rem_ticks = n - 1;
        if rem_ticks == 0 {
            return;
        }
        let span = (max_idx - wired + 1) as u64;
        let step = rem_ticks % span;
        let off = (self.random - wired) as u64;
        let next_off = if off >= step { off - step } else { off + span - step };
        self.random = wired + (next_off as u32);
    }

    /// Compact context key covering every COP0 register bit and TLB mutation
    /// version that affects virtual-to-physical translation.
    #[inline]
    #[must_use]
    pub const fn tlb_ctx_key(&self) -> u64 {
        let low = (self.status & (status::KSU_MASK | status::EXL | status::ERL))
            | ((self.entry_hi & 0xFF) << 8)
            | ((self.config & config::K0_MASK) << 16);
        (low as u64) | ((self.tlb_version.0 as u64) << 32)
    }

    /// Compact key covering the COP0 state that determines TLB-backed fastmem
    /// mappings (`ERL`, `EntryHi.ASID`, and `tlb_version`). Privilege changes
    /// (`KSU`/`EXL`) are excluded so syscalls and interrupts never flush the
    /// JIT cache.
    #[must_use]
    #[inline]
    pub const fn fast_tlb_key(&self) -> u64 {
        let low = (self.status & status::ERL) | ((self.entry_hi & 0xFF) << 8);
        (low as u64) | ((self.tlb_version.0 as u64) << 32)
    }

    /// Bitmask describing which virtual address windows are linearly mapped to
    /// writable 32 MB EE Main RAM or 16 KB Scratchpad under the current TLB
    /// and `ERL` state (excluding privilege-dependent `kseg0`/`kseg1`, which
    /// callers OR in dynamically via [`Self::privilege`]):
    /// - bit 0 (`0x01`): `0000_0000h..0200_0000h` -> physical RAM `0..32 MB`
    /// - bit 1 (`0x02`): `2000_0000h..2200_0000h` -> physical RAM `0..32 MB`
    /// - bit 3 (`0x08`): `7000_0000h..7000_4000h` -> 16 KB Scratchpad
    /// - bit 4 (`0x10`): `3010_0000h..3200_0000h` -> physical RAM `1..32 MB` (UCAB)
    /// - bit 5 (`0x20`): `1000_0000h..1200_2000h` -> physical EE I/O 1:1
    #[must_use]
    pub fn fast_ram_flags(&self) -> u8 {
        let mut flags = 0u8;
        if (self.status & status::ERL) != 0 {
            flags |= 0x01 | 0x20;
            return flags;
        }
        // Check 0000_0000h..0200_0000h, 2000_0000h..2200_0000h, and
        // 3010_0000h..3200_0000h in 1 MB steps and ensure no smaller
        // overlapping TLB entry overrides any page inside them.
        let mut kuseg_ok = true;
        let mut uncached_ok = true;
        let mut ucab_ok = true;
        let mut io_ok = true;
        for mb in 0..32u32 {
            let va_k = mb << 20;
            match self.translate_with_writable(va_k, AccessKind::Store) {
                Ok((Translation::Physical { phys, .. }, true)) if phys == va_k => {}
                _ => {
                    kuseg_ok = false;
                    break;
                }
            }
        }
        for mb in 0..32u32 {
            let va_u = 0x2000_0000 + (mb << 20);
            match self.translate_with_writable(va_u, AccessKind::Store) {
                Ok((Translation::Physical { phys, .. }, true)) if phys == (mb << 20) => {}
                _ => {
                    uncached_ok = false;
                    break;
                }
            }
        }
        for mb in 1..32u32 {
            let va_a = 0x3000_0000 + (mb << 20);
            match self.translate_with_writable(va_a, AccessKind::Store) {
                Ok((Translation::Physical { phys, .. }, true)) if phys == (mb << 20) => {}
                _ => {
                    ucab_ok = false;
                    break;
                }
            }
        }
        for va_io in [0x1000_0000u32, 0x1100_0000, 0x1200_0000, 0x1200_1000] {
            match self.translate_with_writable(va_io, AccessKind::Store) {
                Ok((Translation::Physical { phys, .. }, true)) if phys == va_io => {}
                _ => {
                    io_ok = false;
                    break;
                }
            }
        }
        // Ensure no valid TLB entry covers a sub-1 MB page inside those windows
        // with a different mapping.
        let asid = self.entry_hi & 0xFF;
        for entry in &self.tlb {
            let page_size = (u32::from(entry.mask) + 1) << 12;
            let vpn2_base = entry.vpn2 << 13;
            let span = page_size.saturating_mul(2);
            if !entry.global && u32::from(entry.asid) != asid {
                continue;
            }
            if page_size < (1 << 20) {
                if vpn2_base < 0x0200_0000 {
                    kuseg_ok = false;
                }
                if (0x2000_0000..0x2200_0000).contains(&vpn2_base) {
                    uncached_ok = false;
                }
                if (0x3010_0000..0x3200_0000).contains(&vpn2_base) {
                    ucab_ok = false;
                }
                if (0x1000_0000..0x1201_0000).contains(&vpn2_base) {
                    io_ok = false;
                }
            } else if span == 0 {
                kuseg_ok = false;
                uncached_ok = false;
                ucab_ok = false;
                io_ok = false;
            }
        }
        if kuseg_ok {
            flags |= 0x01;
        }
        if uncached_ok {
            flags |= 0x02;
        }
        if ucab_ok {
            flags |= 0x10;
        }
        if io_ok {
            flags |= 0x20;
        }
        let mut spr_ok = true;
        for page in 0..4u32 {
            let off = page << 12;
            if !matches!(
                self.translate_with_writable(0x7000_0000 + off, AccessKind::Store),
                Ok((Translation::Scratchpad { offset }, true)) if offset == off
            ) {
                spr_ok = false;
                break;
            }
        }
        if spr_ok {
            flags |= 0x08;
        }
        flags
    }

    /// Reads a COP0 register (`MFC0`).
    ///
    /// Unimplemented register numbers return 0 (not known whether hardware
    /// returns 0 or undefined bits; ps2tek lists only the 22 registers in
    /// [`reg`]).
    #[must_use]
    pub const fn read_reg(&self, rd: u8) -> u32 {
        match rd {
            reg::INDEX => self.index,
            reg::RANDOM => self.random,
            reg::ENTRY_LO0 => self.entry_lo0,
            reg::ENTRY_LO1 => self.entry_lo1,
            reg::CONTEXT => self.context,
            reg::PAGE_MASK => self.page_mask,
            reg::WIRED => self.wired,
            reg::BAD_VADDR => self.bad_vaddr,
            reg::COUNT => self.timer.count,
            reg::ENTRY_HI => self.entry_hi,
            reg::COMPARE => self.timer.compare,
            reg::STATUS => self.status,
            reg::CAUSE => self.cause_value(),
            reg::EPC => self.epc,
            reg::PRID => self.prid,
            reg::CONFIG => self.config,
            reg::BAD_PADDR => self.bad_paddr,
            reg::DEBUG => self.debug,
            reg::PERF => self.perf,
            reg::TAG_LO => self.tag_lo,
            reg::TAG_HI => self.tag_hi,
            reg::ERROR_EPC => self.error_epc,
            _ => 0,
        }
    }

    /// Writes a COP0 register (`MTC0`).
    ///
    /// Read-only registers (`Random`, `BadVAddr`, `PRid`, `BadPAddr`) ignore
    /// writes (MIPS R4000 User's Manual, Chapters 4 & 5). Writing `Wired`
    /// resets `Random` to 47 (MIPS R4000 Ch. 4, p. 88). Writing `Compare`
    /// clears the pending timer interrupt (ps2tek, "EE COP0 Timer").
    pub const fn write_reg(&mut self, rd: u8, value: u32) {
        match rd {
            reg::INDEX => self.index = value & 0x3F,
            reg::RANDOM | reg::BAD_VADDR | reg::PRID | reg::BAD_PADDR => {}
            reg::ENTRY_LO0 => self.entry_lo0 = value & 0x83FF_FFFF,
            reg::ENTRY_LO1 => self.entry_lo1 = value & 0x03FF_FFFF,
            reg::CONTEXT => self.context = (self.context & 0x007F_FFF0) | (value & 0xFF80_0000),
            reg::PAGE_MASK => self.page_mask = value & 0x01FF_E000,
            reg::WIRED => {
                self.wired = value & 0x3F;
                self.random = (TLB_ENTRIES - 1) as u32;
            }
            reg::COUNT => self.timer.write_count(value),
            reg::ENTRY_HI => self.entry_hi = value & 0xFFFF_E0FF,
            reg::COMPARE => self.timer.write_compare(value),
            reg::STATUS => self.status = value,
            // Hardware interrupt bits and ExcCode are managed by hardware/exceptions;
            // software writes to Cause are ignored on EE (ps2tek lists no SW0/SW1 bits).
            reg::CAUSE => {}
            reg::EPC => self.epc = value,
            reg::CONFIG => {
                self.config =
                    (self.config & !config::WRITABLE_MASK) | (value & config::WRITABLE_MASK);
            }
            reg::DEBUG => self.debug = value,
            reg::PERF => self.perf = value & pccr::WRITABLE_MASK,
            reg::TAG_LO => self.tag_lo = value,
            reg::TAG_HI => self.tag_hi = value,
            reg::ERROR_EPC => self.error_epc = value,
            _ => {}
        }
    }

    /// Reads COP0 register `$25` (`MFPS` when `funct & 1 == 0`, `MFPC` when
    /// `funct & 1 == 1`; TX79 Rev. 2.0 Appendix A and `ps2autotests` `97469ff`
    /// `cpu/ee_cop0/performance.elf`).
    ///
    /// Any `MFPS` specifier (`0..=31`) returns `PCCR`. Even `MFPC` specifiers
    /// (`(funct >> 1) & 1 == 0`) return `PCR0`; odd specifiers return `PCR1`.
    #[must_use]
    pub const fn read_perf(&self, funct: u8) -> u32 {
        if (funct & 1) == 0 {
            self.perf
        } else if (funct & 2) == 0 {
            self.pcr0
        } else {
            self.pcr1
        }
    }

    /// Writes COP0 register `$25` (`MTPS` when `funct & 1 == 0`, `MTPC` when
    /// `funct & 1 == 1`; TX79 Rev. 2.0 Appendix A and `ps2autotests` `97469ff`
    /// `cpu/ee_cop0/performance.elf`).
    ///
    /// `MTPS` updates `PCCR` (masked by [`pccr::WRITABLE_MASK`]) only for
    /// specifier `0` (`funct == 0`); non-zero `MTPS` specifiers are no-ops.
    /// Even `MTPC` specifiers write `PCR0`; odd specifiers write `PCR1`.
    pub const fn write_perf(&mut self, funct: u8, value: u32) {
        if (funct & 1) == 0 {
            if funct == 0 {
                self.perf = value & pccr::WRITABLE_MASK;
            }
        } else if (funct & 2) == 0 {
            self.pcr0 = value;
        } else {
            self.pcr1 = value;
        }
    }

    /// Returns whether performance counter `counter` (`0` or `1`) is enabled
    /// in the current `Status` privilege/exception mode (TX79 Rev. 2.0, Ch. 4).
    #[must_use]
    const fn perf_mode_enabled(&self, counter: u8) -> bool {
        if (self.perf & pccr::CTE) == 0 || (self.status & status::ERL) != 0 {
            return false;
        }
        let shift = if counter == 0 { 1 } else { 11 };
        let mode_bit = if (self.status & status::EXL) != 0 {
            1u32 << shift
        } else {
            match (self.status & status::KSU_MASK) >> 3 {
                0 => 1u32 << (shift + 1),
                1 => 1u32 << (shift + 2),
                2 => 1u32 << (shift + 3),
                _ => 0,
            }
        };
        (self.perf & mode_bit) != 0
    }

    /// Advances `PCR0` and `PCR1` for `cycles` EE cycles when `PCCR.CTE`, the
    /// current mode bit, and processor-cycle event selection (`1`) are set
    /// (TX79 Rev. 2.0, Ch. 4; `ps2autotests` `performance.elf`).
    pub const fn tick_perf(&mut self, cycles: u32) {
        if (self.perf & pccr::CTE) == 0 {
            return;
        }
        let ev0 = (self.perf >> pccr::EVENT0_SHIFT) & pccr::EVENT_MASK;
        if self.perf_mode_enabled(0) && ev0 == pccr::EVENT_PROCESSOR_CYCLES {
            self.pcr0 = self.pcr0.wrapping_add(cycles);
        }
        let ev1 = (self.perf >> pccr::EVENT1_SHIFT) & pccr::EVENT_MASK;
        if self.perf_mode_enabled(1) && ev1 == pccr::EVENT_PROCESSOR_CYCLES {
            self.pcr1 = self.pcr1.wrapping_add(cycles);
        }
    }

    /// Executes `TLBR`: loads `PageMask`, `EntryHi`, `EntryLo0`, `EntryLo1`
    /// from `tlb[Index & 0x3F]` (MIPS R4000 User's Manual, Appendix A, p. A-170).
    pub fn tlbr(&mut self) {
        let idx = (self.index & 0x3F) as usize;
        if idx >= TLB_ENTRIES {
            return;
        }
        let e = self.tlb[idx];
        let mask_reg = e.page_mask_reg();
        self.page_mask = mask_reg;
        self.entry_hi = ((e.vpn2 << 13) & !mask_reg) | u32::from(e.asid);
        let g = u32::from(e.global);
        let s = u32::from(e.scratchpad) << 31;
        self.entry_lo0 = s
            | ((e.pfn0 & 0xF_FFFF) << 6)
            | ((u32::from(e.c0) & 0x7) << 3)
            | (u32::from(e.d0) << 2)
            | (u32::from(e.v0) << 1)
            | g;
        self.entry_lo1 = ((e.pfn1 & 0xF_FFFF) << 6)
            | ((u32::from(e.c1) & 0x7) << 3)
            | (u32::from(e.d1) << 2)
            | (u32::from(e.v1) << 1)
            | g;
    }

    /// Writes `EntryHi`/`EntryLo0`/`EntryLo1`/`PageMask` into `tlb[idx]`
    /// (shared by `TLBWI` and `TLBWR`; ps2tek "EE COP0 Memory Management" and
    /// MIPS R4000 User's Manual, Appendix A, pp. A-171..A-172).
    fn write_tlb_at(&mut self, idx: usize) {
        if idx >= TLB_ENTRIES {
            return;
        }
        let mask12 = ((self.page_mask >> 13) & 0x0FFF) as u16;
        let vpn2 = (self.entry_hi >> 13) & !u32::from(mask12);
        let asid = (self.entry_hi & 0xFF) as u8;
        // ps2tek: "The Global bit in the TLB entry is only set if both
        // EntryLo0 and EntryLo1 have their G bit set."
        let global = (self.entry_lo0 & 1) != 0 && (self.entry_lo1 & 1) != 0;
        let scratchpad = (self.entry_lo0 & (1 << 31)) != 0;
        self.tlb_version = TlbVersion(self.tlb_version.0.wrapping_add(1));
        self.tlb[idx] = TlbEntry {
            mask: mask12,
            vpn2,
            asid,
            global,
            scratchpad,
            pfn0: (self.entry_lo0 >> 6) & 0xF_FFFF,
            c0: ((self.entry_lo0 >> 3) & 0x7) as u8,
            d0: (self.entry_lo0 & (1 << 2)) != 0,
            v0: (self.entry_lo0 & (1 << 1)) != 0,
            pfn1: (self.entry_lo1 >> 6) & 0xF_FFFF,
            c1: ((self.entry_lo1 >> 3) & 0x7) as u8,
            d1: (self.entry_lo1 & (1 << 2)) != 0,
            v1: (self.entry_lo1 & (1 << 1)) != 0,
        };
    }

    /// Executes `TLBWI`: writes the TLB entry indexed by `Index` (MIPS R4000
    /// User's Manual, Appendix A, p. A-171).
    pub fn tlbwi(&mut self) {
        self.write_tlb_at((self.index & 0x3F) as usize);
    }

    /// Executes `TLBWR`: writes the TLB entry indexed by `Random` (MIPS R4000
    /// User's Manual, Appendix A, p. A-172).
    pub fn tlbwr(&mut self) {
        self.write_tlb_at((self.random & 0x3F) as usize);
    }

    /// Executes `TLBP`: probes the TLB for an entry matching `EntryHi` and
    /// stores its index in `Index`, or sets `Index` bit 31 (`P`) on miss
    /// (MIPS R4000 User's Manual, Chapter 4 Table 4-7 & Appendix A p. A-169).
    pub fn tlbp(&mut self) {
        let vpn2 = self.entry_hi >> 13;
        let asid = (self.entry_hi & 0xFF) as u8;
        self.index = 1 << 31;
        for (i, entry) in self.tlb.iter().enumerate() {
            if entry.matches(vpn2, asid) {
                self.index = i as u32;
                return;
            }
        }
    }

    /// Translates virtual address `vaddr` for `access`, enforcing segment
    /// privilege checks and 48-entry TLB lookup (ps2tek, "EE COP0 Memory
    /// Management"; MIPS R4000 User's Manual, Chapter 4).
    ///
    /// # Errors
    /// Returns [`TranslationFault`] on segment privilege violation, TLB Refill
    /// miss, TLB Invalid (`V == 0`), or TLB Modified (store with `D == 0`).
    pub fn translate(
        &self,
        vaddr: u32,
        access: AccessKind,
    ) -> Result<Translation, TranslationFault> {
        let priv_level = self.privilege();
        let addr_err = TranslationFault {
            code: match access {
                AccessKind::Fetch | AccessKind::Load => ExcCode::AddressErrorLoad,
                AccessKind::Store => ExcCode::AddressErrorStore,
            },
            kind: Level1Kind::General,
            is_tlb: false,
        };

        // MIPS segments (ps2tek, "EE COP0 Memory Management"):
        // 00000000h..7FFFFFFFh: kuseg (User, TLB-mapped)
        // 80000000h..9FFFFFFFh: kseg0 (Kernel, direct, cached)
        // A0000000h..BFFFFFFFh: kseg1 (Kernel, direct, uncached)
        // C0000000h..DFFFFFFFh: ksseg (Supervisor, TLB-mapped)
        // E0000000h..FFFFFFFFh: kseg3 (Kernel, TLB-mapped)
        match vaddr >> 29 {
            0..=3 => {
                // MIPS R4000 User's Manual (Ch. 4/5, Status.ERL) & TX79 Rev. 2.0
                // (Ch. 4/6, Status.ERL): when ERL == 1 (including power-on reset),
                // kuseg (0x0000_0000..0x7FFF_FFFF) bypasses the TLB and maps
                // directly as unmapped, uncached physical memory.
                if (self.status & status::ERL) != 0 {
                    return Ok(Translation::Physical { phys: vaddr, cache: CacheMode::Uncached });
                }
            }
            4 => {
                // kseg0: kernel only, direct mapped, cache mode from Config.K0
                // (TX79 Rev. 2.0, Table 4-16).
                if priv_level != Privilege::Kernel {
                    return Err(addr_err);
                }
                let cache = match self.config & config::K0_MASK {
                    3 => CacheMode::Cached,
                    7 => CacheMode::UncachedAccelerated,
                    _ => CacheMode::Uncached,
                };
                return Ok(Translation::Physical { phys: crate::kseg_physical(vaddr), cache });
            }
            5 => {
                // kseg1: kernel only, direct mapped, uncached
                if priv_level != Privilege::Kernel {
                    return Err(addr_err);
                }
                return Ok(Translation::Physical {
                    phys: crate::kseg_physical(vaddr),
                    cache: CacheMode::Uncached,
                });
            }
            6 => {
                // ksseg: kernel or supervisor, TLB-mapped
                if priv_level == Privilege::User {
                    return Err(addr_err);
                }
            }
            7 => {
                // kseg3: kernel only, TLB-mapped
                if priv_level != Privilege::Kernel {
                    return Err(addr_err);
                }
            }
            _ => unreachable!(),
        }

        // TLB lookup for kuseg, ksseg, and kseg3.
        let vpn2 = vaddr >> 13;
        let asid = (self.entry_hi & 0xFF) as u8;
        let matched = self.tlb.iter().find(|entry| entry.matches(vpn2, asid));
        let Some(entry) = matched else {
            return Err(TranslationFault {
                code: match access {
                    AccessKind::Fetch | AccessKind::Load => ExcCode::TlbLoad,
                    AccessKind::Store => ExcCode::TlbStore,
                },
                kind: Level1Kind::TlbRefill,
                is_tlb: true,
            });
        };

        let (v, d, c, phys) = entry.translate(vaddr);
        if !v {
            return Err(TranslationFault {
                code: match access {
                    AccessKind::Fetch | AccessKind::Load => ExcCode::TlbLoad,
                    AccessKind::Store => ExcCode::TlbStore,
                },
                kind: Level1Kind::General,
                is_tlb: true,
            });
        }
        if matches!(access, AccessKind::Store) && !d {
            return Err(TranslationFault {
                code: ExcCode::TlbModified,
                kind: Level1Kind::General,
                is_tlb: true,
            });
        }

        if entry.scratchpad {
            // ps2tek ("EE COP0 Memory Management", "Memory Map"): scratchpad
            // is 16 KB (0x4000 bytes).
            return Ok(Translation::Scratchpad {
                offset: vaddr & (ps2_types::map::SCRATCHPAD_LEN - 1),
            });
        }

        let cache = match c {
            3 => CacheMode::Cached,
            7 => CacheMode::UncachedAccelerated,
            _ => CacheMode::Uncached,
        };
        Ok(Translation::Physical { phys, cache })
    }

    /// Like [`Self::translate`], also returning whether the translated page
    /// permits stores (`D == 1` for TLB-mapped pages, always `true` for
    /// direct-mapped segments).
    pub fn translate_with_writable(
        &self,
        vaddr: u32,
        access: AccessKind,
    ) -> Result<(Translation, bool), TranslationFault> {
        let priv_level = self.privilege();
        let addr_err = TranslationFault {
            code: match access {
                AccessKind::Fetch | AccessKind::Load => ExcCode::AddressErrorLoad,
                AccessKind::Store => ExcCode::AddressErrorStore,
            },
            kind: Level1Kind::General,
            is_tlb: false,
        };

        match vaddr >> 29 {
            0..=3 => {
                if (self.status & status::ERL) != 0 {
                    return Ok((
                        Translation::Physical { phys: vaddr, cache: CacheMode::Uncached },
                        true,
                    ));
                }
            }
            4 => {
                if priv_level != Privilege::Kernel {
                    return Err(addr_err);
                }
                let cache = match self.config & config::K0_MASK {
                    3 => CacheMode::Cached,
                    7 => CacheMode::UncachedAccelerated,
                    _ => CacheMode::Uncached,
                };
                return Ok((
                    Translation::Physical { phys: crate::kseg_physical(vaddr), cache },
                    true,
                ));
            }
            5 => {
                if priv_level != Privilege::Kernel {
                    return Err(addr_err);
                }
                return Ok((
                    Translation::Physical {
                        phys: crate::kseg_physical(vaddr),
                        cache: CacheMode::Uncached,
                    },
                    true,
                ));
            }
            6 => {
                if priv_level == Privilege::User {
                    return Err(addr_err);
                }
            }
            7 => {
                if priv_level != Privilege::Kernel {
                    return Err(addr_err);
                }
            }
            _ => unreachable!(),
        }

        let vpn2 = vaddr >> 13;
        let asid = (self.entry_hi & 0xFF) as u8;
        let matched = self.tlb.iter().find(|entry| entry.matches(vpn2, asid));
        let Some(entry) = matched else {
            return Err(TranslationFault {
                code: match access {
                    AccessKind::Fetch | AccessKind::Load => ExcCode::TlbLoad,
                    AccessKind::Store => ExcCode::TlbStore,
                },
                kind: Level1Kind::TlbRefill,
                is_tlb: true,
            });
        };

        let (v, d, c, phys) = entry.translate(vaddr);
        if !v {
            return Err(TranslationFault {
                code: match access {
                    AccessKind::Fetch | AccessKind::Load => ExcCode::TlbLoad,
                    AccessKind::Store => ExcCode::TlbStore,
                },
                kind: Level1Kind::General,
                is_tlb: true,
            });
        }
        if matches!(access, AccessKind::Store) && !d {
            return Err(TranslationFault {
                code: ExcCode::TlbModified,
                kind: Level1Kind::General,
                is_tlb: true,
            });
        }

        if entry.scratchpad {
            return Ok((
                Translation::Scratchpad { offset: vaddr & (ps2_types::map::SCRATCHPAD_LEN - 1) },
                d,
            ));
        }

        let cache = match c {
            3 => CacheMode::Cached,
            7 => CacheMode::UncachedAccelerated,
            _ => CacheMode::Uncached,
        };
        Ok((Translation::Physical { phys, cache }, d))
    }

    /// Raises a Level 1 exception and returns the vector PC to jump to
    /// (ps2tek, "EE COP0 Exception Handling"; MIPS R4000 User's Manual,
    /// Chapter 5, Figure 5-17).
    pub fn take_level1(
        &mut self,
        pc: u32,
        in_delay_slot: bool,
        code: ExcCode,
        kind: Level1Kind,
        cop_err: Option<u8>,
    ) -> u32 {
        let already_exl = (self.status & status::EXL) != 0;
        self.cause =
            (self.cause & !cause::EXC_CODE_MASK) | ((code as u32) << cause::EXC_CODE_SHIFT);
        if let Some(ce) = cop_err {
            self.cause =
                (self.cause & !cause::CE_MASK) | ((u32::from(ce) & 0b11) << cause::CE_SHIFT);
        }

        if !already_exl {
            if in_delay_slot {
                self.epc = pc.wrapping_sub(4);
                self.cause |= cause::BD;
            } else {
                self.epc = pc;
                self.cause &= !cause::BD;
            }
        }
        self.status |= status::EXL;

        let base = if (self.status & status::BEV) != 0 { 0xBFC0_0200 } else { 0x8000_0000 };
        let offset = match kind {
            Level1Kind::TlbRefill if !already_exl => 0x000,
            Level1Kind::Interrupt if !already_exl => 0x200,
            _ => 0x180,
        };
        base + offset
    }

    /// Raises a Level 2 error exception and returns the vector PC to jump to
    /// (ps2tek, "EE COP0 Exception Handling").
    pub fn take_level2(&mut self, pc: u32, in_delay_slot: bool, kind: Level2Kind) -> u32 {
        self.cause =
            (self.cause & !cause::ERR_CODE_MASK) | ((kind as u32) << cause::ERR_CODE_SHIFT);
        if in_delay_slot {
            self.error_epc = pc.wrapping_sub(4);
            self.cause |= cause::BD2;
        } else {
            self.error_epc = pc;
            self.cause &= !cause::BD2;
        }
        self.status |= status::ERL;

        match kind {
            Level2Kind::Reset | Level2Kind::Nmi => RESET_VECTOR,
            Level2Kind::PerfCounter => {
                if (self.status & status::DEV) != 0 {
                    0xBFC0_0280
                } else {
                    0x8000_0080
                }
            }
            Level2Kind::Debug => {
                if (self.status & status::DEV) != 0 {
                    0xBFC0_0300
                } else {
                    0x8000_0100
                }
            }
        }
    }

    /// Records `BadVAddr`, and on TLB faults also updates `Context.BadVPN2`
    /// and `EntryHi.VPN2` (MIPS R4000 User's Manual, Chapter 5, pp. 129-131).
    pub const fn record_bad_vaddr(&mut self, vaddr: u32, is_tlb: bool) {
        self.bad_vaddr = vaddr;
        if is_tlb {
            let bad_vpn2 = (vaddr >> 13) & 0x7_FFFF;
            self.context = (self.context & 0xFF80_0000) | (bad_vpn2 << 4);
            self.entry_hi = (vaddr & 0xFFFF_E000) | (self.entry_hi & 0xFF);
        }
    }

    /// Executes `ERET` and returns the target PC (MIPS R4000 User's Manual,
    /// Appendix A, p. A-76; ps2tek, "EE COP0 Exception Handling").
    pub const fn eret(&mut self) -> u32 {
        if (self.status & status::ERL) != 0 {
            self.status &= !status::ERL;
            self.error_epc
        } else {
            self.status &= !status::EXL;
            self.epc
        }
    }
}
