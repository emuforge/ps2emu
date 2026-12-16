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
  nested `EXL` handling, `Config` cache enables (`ICE`, `DCE`) and `K0` coherency control, the 48-entry even/odd
  TLB (4 KB to 16 MB page masks, `ASID`, `G` requiring both `EntryLo0.G` and `EntryLo1.G`, `V`/`D`/`C`, and
  scratchpad `S`), `Random` bounded by `[Wired, 47]`, and the `Count`/`Compare` timer as a `Timed` part
  (`Cop0Timer`, verified with `lazy_matches_stepped`).
- **Caches:** models the visible behaviour of the 16 KB 2-way instruction cache (128 lines, 64-byte ways,
  7-bit index in virtual bits 12..6, physical tag bits 31..12) and 8 KB 2-way write-back data cache (64 lines,
  64-byte ways, 6-bit index in virtual bits 11..6, physical tag bits 31..12, dirty write-back and way locking)
  with LRF replacement, `Config.ICE`/`Config.DCE` bypass, `TagLo` load/store, and `Status.CH` hit reporting.
- **COP1:** deterministic integer-backed single-precision arithmetic with no NaNs or Infinities (exponent 255
  treated as normal, overflow clamped to `0x7FFF_FFFF` / `0xFFFF_FFFF`), denormals flushed to signed zero, and
  round-toward-zero truncation.

## What it rests on

| Fact | Source |
|---|---|
| The clock, 294.912 MHz | ps2tek, "EE Architecture" |
| A mix of MIPS III and MIPS IV with instructions of its own, among them integer SIMD (MMI); up to two instructions a cycle; VU0 as COP2 | ps2tek, "EE Architecture" |
| 32 general registers of 128 bits, which only some instructions use whole; `HI`/`LO`, `HI1`/`LO1` and `SA` | ps2tek, "EE Registers" |
| Opcode tables for Normal, SPECIAL, REGIMM, MMI, MMI0..MMI3, COP0, BC0, TLB/Exception, COP1, BC1, FPU.S, FPU.W and COP2 | ps2tek, "EE Instruction Decoding" |
| MIPS III and MIPS IV instruction semantics, unaligned loads/stores, Branch Likely, `FCR31` condition bit 23 | MIPS IV Instruction Set (Revision 3.2, September 1995) |
| COP0 exception nesting (`EXL`), reset state (`BEV=1`, `ERL=1`, `Random=47`, `Wired=0`), `Context`/`BadVPN2`, `TLBR`/`TLBWI`/`TLBWR`/`TLBP`, `ERET`, `Cause`/`Status` `IP[7:2]` bits 10..15 | MIPS R4000 Microprocessor User's Manual (2nd Edition) |
| All MMI/MMI0..MMI3 instructions, `LQ`/`SQ` low-4-bit masking, 3-operand `MULT`/`MULTU`/`MADD*`, `MTSAB`/`MTSAH`, `EI`/`DI` privilege rules, all 20 `CACHE` sub-opcodes and `TagLo` bit layouts, `Config` (`ICE`/`DCE`/`K0`/`IC`/`DC`), `PRId` implementation `0x38`, and `Status`/`Cause` `IM`/`IP` bits 10, 11, 15 | Toshiba *TX System RISC: TX79 Core Architecture* (Rev. 2.0, Ch. 4, App. A, B, C) |
| kseg0 and kseg1 map to the low 29 bits of the address; the scratchpad at 70000000h, 16 KB; the 48-entry TLB layout and `EntryLo0.S` scratchpad bit | ps2tek, "Memory Map", "EE COP0 Memory Management" |
| The reset vector BFC00000h, in the ROM | MIPS R4000 Microprocessor User's Manual; ps2tek, "Memory Map" |
| Level 1 and Level 2 exception vectors (`80000000h`..`80000200h`, bootstrap `BFC00200h`..`BFC00400h`), `Status` and `Cause` fields | ps2tek, "EE COP0 Exception Handling"; TX79 Rev. 2.0, Ch. 4 |
| INT0 is the interrupt controller's (bit 10) and INT1 the DMAC's (bit 11); INT5 is the COP0 timer (bit 15); INT0 wins when both are raised | TX79 Rev. 2.0, Ch. 4 Tables 4-12 & 4-13; ps2tek, "EE COP0 Exception Handling", "DMAC Interrupts" |
| 16 KB 2-way I-Cache (128 lines x 64 B), 8 KB 2-way write-back D-Cache (64 lines x 64 B), LRF replacement, D-Cache way locking, and minimum 4 bus cycles (8 EE cycles) per cache miss fill | ps2tek, "EE COP0 Caches"; TX79 Rev. 2.0, App. C |
| COP0 `Count` increments every EE cycle; `Count == Compare` raises the timer interrupt and writing `Compare` clears it | ps2tek, "EE COP0 Timer" |
| Single-precision COP1 format: no NaN/Inf (exponent 255 normal), denormals flushed to zero, round-toward-zero | ps2tek, "EE COP1 Registers", "EE COP1 Floating Point Format" |

## Settled from TX79

- **COP0 INT0 and INT1 bit positions.** Toshiba's TX79 Core Architecture (Rev. 2.0, Chapter 4, Figures 4-13 and
  4-14, Tables 4-12 and 4-13) confirms bit 10 for INT0 (`IP[2]` / `IM[2]`), bit 11 for INT1 (`IP[3]` / `IM[3]`)
  and bit 15 for INT5 (`IP[7]` / `IM[7]`), with bits 9..7 reserved zero in `Cause` and bits 9..5 reserved zero
  in `Status`. This agrees with the MIPS R4000 manual and ps2tek's "EE COP0 Exception Handling", and resolves
  the conflicting bit-8 note in ps2tek's "EE Interrupt Controller (INTC)".

## Not known yet

- **PS2-specific COP1 differences from MIPS IV.** ps2tek ("EE COP1 Floating Point Format") notes an undocumented
  least-significant-bit rounding quirk on hardware and does not specify `0.0 / 0.0`, `SQRT.S` on negative
  non-zero inputs, `FCR0` implementation/revision value, `FCR31` sticky flags, or whether R5900 `SQRT.S`/`RSQRT.S`
  use `ft` vs MIPS IV's `fs` (`ps2-ee` currently follows MIPS IV Rev. 3.2 for `SQRT.S` and `RSQRT.S`).
  `ps2autotests` `cpu/` will settle these against recorded console output.
- **Exact PS2 R5900 `PRId` revision byte.** `PRId` currently reports TX79's implementation byte `0x38`
  (`0x0000_3800`, TX79 Table 4-15); the exact retail PS2 R5900 `Imp`/`Rev` value awaits `ps2autotests` `cpu/`.
  (`BC0` `CPCOND0` is wired from the DMAC's `D_PCR`/`D_STAT` condition; see [the bus](bus.md#the-dmac).)
- **`DIV`/`DIV1`/`DIVU`/`DIVU1` edge cases.** MIPS IV and TX79 Rev. 2.0 (pp. A-38, A-40) leave divide-by-zero
  and signed `i32::MIN / -1` results undefined; `ps2-ee` guards against host traps with deterministic values, and
  `ps2autotests` `cpu/` will settle the exact hardware results.
- **`SA` register bit-width and encoding (`MFSA`/`MTSA`).** TX79 Rev. 2.0 (pp. B-17, B-20) leaves `SA` encoding
  implementation-defined for context-switch save/restore; `ps2autotests` `cpu/` will settle the exact PS2 R5900
  bit-width.
- **`PHMADH` and `PHMSBH` upper accumulator halves.** TX79 Rev. 2.0 (pp. B-84 to B-87) marks `LO[63:32]`,
  `HI[63:32]`, `LO1[63:32]` and `HI1[63:32]` as `Undefined`; `ps2-ee` zero-extends the 32-bit products, and
  `ps2autotests` `cpu/` will settle hardware behavior.
- **Unimplemented COP0 register reads.** `MFC0` for register numbers outside the 22 documented COP0 registers
  currently returns 0; whether hardware returns 0 or undefined bits awaits `ps2autotests` `cpu/`.
- **Instruction timing and dual-issue pairing.** The interpreter charges 1 EE cycle per instruction plus
  memory/cache-miss wait costs; exact per-instruction latencies and superscalar dual-issue pairing rules would
  need a timing test program on hardware.
