# The Emotion Engine

The PlayStation 2's main processor: an R5900 core, with COP0 for exceptions, the TLB and the caches, and
COP1, a floating-point unit. VU0 is its COP2 ([the vector units](vu.md)). Crate: `ps2-ee`. **Not built yet.**

## How it runs

It leads the machine: its cycle is the time base, and it runs until the one deadline of all the other parts
([architecture](../architecture.md#time)). It turns virtual addresses into physical ones itself and reaches
everything else through the bus (`EeBus`): main RAM, the I/O registers, the vector units' memories, the GS's
privileged registers, the I/O processor's RAM and the ROM ([the bus](bus.md)). The scratchpad has no
physical address; the EE reaches it at 70000000h, or through the TLB, and the bus holds it.

## What it rests on

| Fact | Source |
|---|---|
| The clock, 294.912 MHz | ps2tek, "EE Architecture" |
| A mix of MIPS III and MIPS IV with instructions of its own, among them integer SIMD (MMI); up to two instructions a cycle; VU0 as COP2 | ps2tek, "EE Architecture" |
| 32 general registers of 128 bits, which only some instructions use whole; `HI1`, `LO1` and `SA` | ps2tek, "EE Registers" |
| The instructions it shares with other MIPS processors | the MIPS III and MIPS IV architecture manuals |
| kseg0 and kseg1 map to the low 29 bits of the address; the scratchpad at 70000000h, 16 KB; the TLB entry's scratchpad bit | ps2tek, "Memory Map", "EE COP0 Memory Management" |
| The reset vector BFC00000h, in the ROM | the MIPS architecture manuals; ps2tek, "Memory Map" |
| The interrupt vector 80000200h (BFC00400h while bootstrapping) | ps2tek, "EE COP0 Exception Handling" |
| INT0 is the interrupt controller's and INT1 the DMAC's; INT0 wins when both are raised | ps2tek, "DMAC Interrupts" |
| A cache miss costs at least four bus cycles; main RAM about 40 EE cycles | ps2tek, "EE COP0 Caches" |

## Not known yet

- **Which COP0 bits INT0 and INT1 are.** ps2tek gives two answers: its interrupt controller section says
  Cause and Status bit 8, and "EE COP0 Exception Handling" says bit 10 for INT0, 11 for INT1 and 15 for the
  COP0 timer. A test program that raises each and reads Cause would settle it; ps2autotests may have one.
- The multimedia instructions, the floating-point unit's rounding and its results outside IEEE 754's range
  are not described here yet; the EE's ticket lists the documents for them.
- What each instruction and access costs, beyond the two figures above.
