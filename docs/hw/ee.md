# The Emotion Engine

The PlayStation 2's main processor: an R5900 core, with COP0 for exceptions, the TLB, the caches and its
timer, and COP1, a single-precision floating-point unit. VU0 is its COP2 ([the vector units](vu.md)).
Crate: `ps2-ee`.

## How it runs

It leads the machine: its cycle is the time base, and `Ee::run_until` executes instructions until the core's
one deadline ([architecture](../architecture.md#time)) without polling external devices. It turns virtual
addresses into physical ones itself through the five MIPS memory segments and its 48-entry paired TLB, and
reaches memory and devices only through `EeBus` ([the bus](bus.md)). Scratchpad accesses (TLB entries with
`EntryLo0.S == 1`) go through `EeBus::scratchpad`.

- **Instruction set:** the interpreter implements the MIPS III and MIPS IV integer, branch (including branch
  delay slots and Branch Likely nullification), jump, aligned and unaligned load/store (`LWL`/`LWR`/`SWL`/`SWR`,
  `LDL`/`LDR`/`SDL`/`SDR`), quadword `LQ`/`SQ` (low 4 address bits masked to zero, no alignment trap), trap,
  `SYSCALL`/`BREAK`, `SYNC`, `PREF`, 3-operand multiply/multiply-add/divide (`HI`/`LO` and secondary `HI1`/`LO1`),
  the full R5900 MultiMedia Instruction set (`MMI`, `MMI0`..`MMI3`, `PMFHL`/`PMTHL`, `PLZCW`, `PEXT5`/`PPAC5`,
  `MFSA`/`MTSA`/`MTSAB`/`MTSAH`/`QFSRV`), COP0 (`MFC0`/`MTC0`, `BC0*`, `TLBR`/`TLBWI`/`TLBWR`/`TLBP`, `ERET`,
  `EI`/`DI`, and all 20 `CACHE` sub-opcodes) and COP1 (`MFC1`/`MTC1`, `CFC1`/`CTC1`, `BC1*`, `LWC1`/`SWC1`,
  `FPU.S`, `FPU.W`) instructions listed in ps2tek's decode tables.
- **COP0:** implements all 22 named registers, Level 1 and Level 2 exceptions and bootstrap vectors (`BEV`/`DEV`),
  nested `EXL` handling, `Config` cache enables (`ICE`, `DCE`) and `K0` coherency control, performance counters
  (`PCCR`, `PCR0`, `PCR1` via `MFPS`/`MTPS`/`MFPC`/`MTPC` with mode-gated cycle and instruction counting), the
  48-entry even/odd TLB (4 KB to 16 MB page masks, `ASID`, `G` requiring both `EntryLo0.G` and `EntryLo1.G`,
  `V`/`D`/`C`, and scratchpad `S`, where `EntryLo0.S == 1` always maps the fixed 16 KB window `vaddr[31:14]`
  even with `PageMask == 0`), `Random` bounded by `[Wired, 47]`, and the `Count`/`Compare` timer as a
  `Timed` part (`Cop0Timer`, verified with `lazy_matches_stepped`).
- **System instructions in the recompiler:** on x86-64, `SYSCALL`, `ERET`, `MTC0 EPC` and `MTC0 Status` are
  blocks of one instruction that chain like any other, and return to Rust only when they enable a pending
  interrupt. With `ERL` set, in a delay slot, and for every other COP0 write, the TLB instructions and all of
  these on AArch64, the interpreter runs the instruction. On x86-64 a COP2 instruction that moves the machine's
  deadline also moves the running block's limit; on AArch64 it is seen at the next return to Rust.
- **Scratchpad DMA and the recompiler:** entering compiled code does not catch up the DMAC, so the machine's
  state does not depend on how often that happens. While DMA uses the scratchpad, a compiled access to it goes
  through a helper that catches up the DMAC at that access's cycle, as the interpreter does, or leaves it behind
  where the access cannot tell ([the bus](bus.md)).
- **Caches:** models the visible behaviour of the 16 KB 2-way instruction cache (128 lines, 64-byte ways,
  7-bit index in virtual bits 12..6, physical tag bits 31..12) and 8 KB 2-way write-back data cache (64 lines,
  64-byte ways, 6-bit index in virtual bits 11..6, physical tag bits 31..12, dirty write-back and way locking)
  with LRF replacement, `Config.ICE`/`Config.DCE` bypass, `TagLo` load/store, and `Status.CH` hit reporting.
- **COP1:** deterministic integer-backed single-precision arithmetic with no NaNs or Infinities (exponent 255
  treated as normal, overflow clamped to `0x7FFF_FFFF` / `0xFFFF_FFFF`), denormals flushed to signed zero,
  `FCR0 = 0x0000_2E30` (aliased across `fcr0..15`), `FCR31 = 0x0100_0001` reset (aliased across `fcr16..31`,
  writable mask `0x0083_C078` with hardwired `FS = 1` and `RM = 01`, updating `I`/`D`/`O`/`U` and sticky flags),
  FMAC truncation with unclamped `MADD`/`MSUB` intermediate exponents and Booth bit-0 carry omission, FDIV
  round-to-nearest-even for `DIV`/`SQRT` (`SQRT.S` reading `ft`), two-operand `RSQRT.S` (`fs / sqrt(|ft|)`),
  and `MAX.S`/`MIN.S` ordering `+0.0 > -0.0`.

## What it rests on

| Fact | Source |
|---|---|
| The clock, 294.912 MHz | ps2tek, "EE Architecture" |
| A mix of MIPS III and MIPS IV with instructions of its own, among them integer SIMD (MMI); up to two instructions a cycle; VU0 as COP2 | ps2tek, "EE Architecture" |
| 32 general registers of 128 bits, which only some instructions use whole; `HI`/`LO`, `HI1`/`LO1` and `SA` | ps2tek, "EE Registers" |
| Opcode tables for Normal, SPECIAL, REGIMM, MMI, MMI0..MMI3, COP0, BC0, TLB/Exception, COP1, BC1, FPU.S, FPU.W and COP2 | ps2tek, "EE Instruction Decoding" |
| MIPS III and MIPS IV instruction semantics, unaligned loads/stores, Branch Likely, `FCR31` condition bit 23 | MIPS IV Instruction Set (Revision 3.2, September 1995) |
| COP0 exception nesting (`EXL`), reset state (`BEV=1`, `ERL=1`, `Random=47`, `Wired=0`), `Context`/`BadVPN2`, `TLBR`/`TLBWI`/`TLBWR`/`TLBP`, `ERET`, `Cause`/`Status` `IP[7:2]` bits 10..15 | MIPS R4000 Microprocessor User's Manual (2nd Edition) |
| All MMI/MMI0..MMI3 instructions, `LQ`/`SQ` low-4-bit masking, 3-operand `MULT`/`MULTU`/`MADD*`, `MTSAB`/`MTSAH`, `EI`/`DI` privilege rules, all 20 `CACHE` sub-opcodes and `TagLo` bit layouts, `Config` (`ICE`/`DCE`/`K0`/`IC`/`DC`), `PRId` implementation `0x38`, COP0 performance counters (`PCCR`/`PCR0`/`PCR1`, `MFPS`/`MTPS`/`MFPC`/`MTPC`), and `Status`/`Cause` `IM`/`IP` bits 10, 11, 15 | Toshiba *TX System RISC: TX79 Core Architecture* (Rev. 2.0, Ch. 4, App. A, B, C) |
| kseg0 and kseg1 map to the low 29 bits of the address; the scratchpad at 70000000h, 16 KB; the 48-entry TLB layout and `EntryLo0.S` scratchpad bit | ps2tek, "Memory Map", "EE COP0 Memory Management" |
| ELF32 `PT_LOAD` segments targeting EE scratchpad (`70000000h..70004000h`, 16 KB) and two-pass BSS-before-file-data loading for overlapping `PT_LOAD` segments | TIS ELF v1.2 ("Program Header"); ps2tek, "Memory Map"; observed retail ELFs (`SLUS-20763`, `SLUS-20065`, `SLUS-21059`) |
| The reset vector BFC00000h, in the ROM | MIPS R4000 Microprocessor User's Manual; ps2tek, "Memory Map" |
| Level 1 and Level 2 exception vectors (`80000000h`..`80000200h`, bootstrap `BFC00200h`..`BFC00400h`), `Status` and `Cause` fields | ps2tek, "EE COP0 Exception Handling"; TX79 Rev. 2.0, Ch. 4 |
| INT0 is the interrupt controller's (bit 10) and INT1 the DMAC's (bit 11); INT5 is the COP0 timer (bit 15); INT0 wins when both are raised | TX79 Rev. 2.0, Ch. 4 Tables 4-12 & 4-13; ps2tek, "EE COP0 Exception Handling", "DMAC Interrupts" |
| 16 KB 2-way I-Cache (128 lines x 64 B), 8 KB 2-way write-back D-Cache (64 lines x 64 B), LRF replacement, D-Cache way locking, and minimum 4 bus cycles (8 EE cycles) per cache miss fill | ps2tek, "EE COP0 Caches"; TX79 Rev. 2.0, App. C |
| COP0 `Count` increments every EE cycle; `Count == Compare` raises the timer interrupt and writing `Compare` clears it | ps2tek, "EE COP0 Timer" |
| Single-precision COP1 format: no NaN/Inf (exponent 255 normal), denormals flushed to zero, round-toward-zero FMAC, `FCR0 = 0x0000_2E30`, `FCR31 = 0x0100_0001` reset and `0x0083_C078` writable mask, `SQRT.S` reading `ft`, two-operand `RSQRT.S` (`fs / sqrt(|ft|)`), `MAX.S`/`MIN.S` `+0.0 > -0.0` | ps2tek, "EE COP1 Registers", "EE COP1 Floating Point Format"; `ps2autotests` (`97469ff`) `cpu/ee_fpu/*` |
| Back-to-back delay-slot branch chains: 4 taken `BC1T` land at the 4th target (`00000004`), while 4 taken `BC1TL` and 4 taken `BEQ` land at the 2nd target (`00000002`) | `ps2autotests` (`97469ff`) `cpu/ee_fpu/branchdelay.elf`, `cpu/ee/branchdelay.elf` |

## Settled from TX79 and `ps2autotests`

- **COP0 INT0 and INT1 bit positions.** Toshiba's TX79 Core Architecture (Rev. 2.0, Chapter 4, Figures 4-13 and
  4-14, Tables 4-12 and 4-13) confirms bit 10 for INT0 (`IP[2]` / `IM[2]`), bit 11 for INT1 (`IP[3]` / `IM[3]`)
  and bit 15 for INT5 (`IP[7]` / `IM[7]`), with bits 9..7 reserved zero in `Cause` and bits 9..5 reserved zero
  in `Status`. This agrees with the MIPS R4000 manual and ps2tek's "EE COP0 Exception Handling", and resolves
  the conflicting bit-8 note in ps2tek's "EE Interrupt Controller (INTC)".
- **COP0 performance counters (`PCCR`, `PCR0`, `PCR1`).** TX79 Rev. 2.0 (Ch. 4 Tables 4-20 to 4-22, App. A) and
  `ps2autotests` (`97469ff`) `cpu/ee_cop0/performance.elf` settle `PCCR` writable mask `0x800F_FBFE` (so writing
  `0x7FFF_FFFF` reads `0x000F_FBFE`), `MFPS` aliasing all specifiers to `PCCR`, `MTPS` ignoring non-zero
  specifiers, and `MFPC`/`MTPC` mapping even specifiers to `PCR0` and odd specifiers to `PCR1`.
- **COP1 control registers and PS2 single-precision behaviour.** `ps2autotests` (`97469ff`) `cpu/ee_fpu/*`
  settles `FCR0 = 0x0000_2E30` (aliased on `fcr0..15`, read-only), `FCR31` reset `0x0100_0001` (`FS = 1`,
  `RM = 01`, aliased on `fcr16..31`, writable mask `0x0083_C078` for `C`, `I`/`D`/`O`/`U`, `SI`/`SD`/`SO`/`SU`),
  `SQRT.S fd, ft` reading `ft` and returning `+sqrt(|ft|)` with `I`/`SI` on negative non-zero inputs, two-operand
  `RSQRT.S fd, fs, ft` (`fs / sqrt(|ft|)`), `0/0` setting `I`/`SI` and `x/0` setting `D`/`SD`, FDIV
  round-to-nearest-even on `DIV.S`/`SQRT.S`, FMAC finite alignment shifting without sticky borrow, unclamped
  intermediate `MADD`/`MSUB` product exponents, `MUL` Booth bit-0 carry omission asymmetry, and `MAX.S`/`MIN.S`
  ordering `+0.0 > -0.0`.
- **`SA` register width and encoding (`MFSA`/`MTSA`/`MTSAB`/`MTSAH`/`QFSRV`).** `ps2autotests` (`97469ff`)
  `cpu/ee_simd/funnel.elf` settles `SA` as a 4-bit byte count (`0..=15`): `MTSA`/`MFSA` mask to `0x0F`, `MTSAB`
  stores `(rs ^ imm) & 0x0F`, `MTSAH` stores `((rs ^ imm) & 0x07) * 2`, and `QFSRV` shifts right by `(SA & 0xF) * 8`
  bits.
- **`PDIVBW`, `PHMADH`, and `PHMSBH` accumulator details.** `ps2autotests` (`97469ff`) `cpu/ee_simd/muldiv.elf`
  settles that `PDIVBW` stores the full 32-bit dividend in `HI`/`HI1` on divide-by-zero (without truncating to 16
  bits), `PHMADH` places the odd halfword product `A[2i+1]*B[2i+1]` in the upper 32 bits of `LO`/`HI`/`LO1`/`HI1`,
  and `PHMSBH` places `!(A[2i+1]*B[2i+1])` in the upper 32 bits.
- **COP1 `BC1F`/`BC1T` vs `BC1FL`/`BC1TL` branch-in-delay-slot behaviour.** MIPS IV Rev. 3.2 and TX79 Rev. 2.0
  mark branches inside another branch's delay slot as UNPREDICTABLE. `ps2autotests` (`97469ff`)
  `cpu/ee_fpu/branchdelay.elf` and `cpu/ee/branchdelay.elf` settle the R5900 hardware split: four back-to-back
  taken `BC1T` instructions followed by `NOP` land at the fourth branch's target (`00000004`), whereas four
  back-to-back taken `BC1TL` instructions and four taken integer `BEQ` instructions land at the second branch's
  target (`00000002`). Integer branches and Branch Likely (`BC1FL`/`BC1TL`, statically predicted taken) redirect
  fetch to the first target immediately after the delay slot (so the first target runs as the second branch's
  delay slot before jumping to the second target), whereas a taken non-likely `BC1F`/`BC1T` in a delay slot
  supersedes the outer pending redirect and continues sequentially into its own delay slot at `pc + 4` before
  branching to its own target.

## Not known yet

- **How many bits the FPU's adder keeps below the last place (inferred: one).** Before a sum the operand with the
  smaller exponent is shifted right. ps2emu keeps one bit below the last place and drops the rest without a borrow,
  in the interpreter and in compiled code. What a console recorded (`ps2autotests` `97469ff`, `cpu/ee_fpu/*`) shows
  only that bits are dropped: its sums of two numbers other than 0 have exponents 0, 1 or 128 apart, and an adder
  that keeps anything from 0 to 104 bits gives all of them. One that keeps every bit does not. That it is one bit is
  taken from the VUs' adders, where it was recorded ([the vector units](vu.md)); that both units share the design is
  an assumption. The choice shows in the last place, when signs differ and exponents are 2 or more apart. A test
  program that prints `1.0 - 2^-k` for `k` from 23 to 126 would settle it: with one bit kept, `k = 24` gives
  `3F7FFFFF` and `k = 25` gives `3F800000`; with `n` bits, `3F800000` starts at `k = 24 + n`.
- **Mixed branch-in-delay-slot combinations not covered by `ps2autotests`.** Cases such as a not-taken
  `BC1F`/`BC1T` inside a taken branch's delay slot, `BC1T` inside an integer `BEQ`'s delay slot, or `BC0*`/`BC2*`
  chains are UNPREDICTABLE in MIPS IV / TX79 and are not exercised by `ps2autotests` (`97469ff`); a dedicated
  hardware test covering mixed delay-slot branch combinations would settle them.
- **Exact PS2 R5900 `PRId` revision byte.** `PRId` currently reports TX79's implementation byte `0x38`
  (`0x0000_3800`, TX79 Table 4-15); the exact retail PS2 R5900 `Imp`/`Rev` value awaits a dedicated `PRId` test.
  (`BC0` `CPCOND0` is wired from the DMAC's `D_PCR`/`D_STAT` condition; see [the bus](bus.md#the-dmac).)
- **COP0 performance counter Level 2 overflow exception delivery and microarchitectural events.** `PCCR`/`PCR0`/`PCR1`
  currently count processor cycles (event 1) gated by `CTE` and `EXL`/`K`/`S`/`U` modes; other TX79 microarchitectural
  event codes (such as completed instructions and cache/branch events) and Level 2 overflow exception delivery on
  `PCR.31` await dedicated tests.
- **Unimplemented COP0 register reads.** `MFC0` for register numbers outside the 22 documented COP0 registers
  currently returns 0; whether hardware returns 0 or undefined bits awaits a dedicated test.
- **Instruction timing and dual-issue pairing.** The interpreter charges 1 EE cycle per instruction plus
  memory/cache-miss wait costs; exact per-instruction latencies and superscalar dual-issue pairing rules would
  need a timing test program on hardware.
