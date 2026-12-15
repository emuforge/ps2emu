# The EE's bus

Main RAM, the scratchpad, the DMAC, the interrupt controller and the four timers, and the way from the
Emotion Engine to every other device. Crate: `ps2-bus`; the map and the traits are in `ps2-types`.
**Not built yet.**

## The physical memory map

| Address | Size | What | Answered by |
|---|---|---|---|
| 00000000h | 32 MB | main RAM | `ps2-bus` |
| 10000000h | 64 KB | the I/O registers (below) | each device |
| 11000000h | 4 KB | VU0's code memory | `ps2-vu` |
| 11004000h | 4 KB | VU0's data memory | `ps2-vu` |
| 11008000h | 16 KB | VU1's code memory | `ps2-vu` |
| 1100C000h | 16 KB | VU1's data memory | `ps2-vu` |
| 12000000h | 8 KB | the GS's privileged registers | `ps2-gs` |
| 1C000000h | 2 MB | the I/O processor's RAM | `ps2-iop` |
| 1FC00000h | 4 MB | the BIOS ROM | `ps2-bus`, holding `ps2-bios` |

The I/O registers, as offsets from 10000000h: the timers at 0000h, 0800h, 1000h and 1800h; the IPU at 2000h;
the GIF at 3000h; VIF0 at 3800h and VIF1 at 3C00h; the GIF's FIFO at 6000h; the IPU's FIFOs at 7000h (out) and
7010h (in); the DMA channels from 8000h; the DMAC's own registers at E000h; the interrupt controller at F000h;
`KPUTCHAR` at F180h; the SIF at F200h; the memory controller at F430h and F440h; `D_ENABLER` at F520h and
`D_ENABLEW` at F590h. All of it is from ps2tek, "Memory Map" and "I/O Maps". How far each block reaches is
ours: to where the next one starts.

## The DMAC

Ten channels, by number: VIF0, VIF1, GIF, IPU_FROM, IPU_TO, SIF0, SIF1, SIF2, SPR_FROM and SPR_TO, at
10008000h, 10009000h, 1000A000h, 1000B000h, 1000B400h, 1000C000h, 1000C400h, 1000C800h, 1000D000h and 1000D400h.
Each has `CHCR`, `MADR`, `QWC` and `TADR`, and some `ASR0`, `ASR1` and `SADR`. It moves one quadword per bus
cycle (ps2tek, "DMA Controller (DMAC)", "DMAC I/O").

A channel never reaches into its peer: it asks whether the peer wants a transfer (`dreq`), gives it or takes
from it a number of quadwords (`transfer_qwords`), and is told how many went; then it ends it (`end`).

**An example: a GIF packet from memory to the GS.** The EE writes channel 2's `MADR` and `QWC` and sets `STR`
in `CHCR`. The write gives the DMAC an earlier next event, so the deadline moves. At the deadline the DMAC
catches up: the GIF's `dreq` is up, so it reads quadwords from RAM and offers them to the GIF, which takes as
many as PATH3's FIFO has room for. When `QWC` reaches 0 the DMAC calls `end`, sets the channel's bit in
`D_STAT`, and raises INT1 if the mask lets it.

## The interrupt controller and the timers

`INTC_STAT` at 1000F000h (a 1 written clears a bit) and `INTC_MASK` at 1000F010h (a 1 written flips a bit).
Its 15 lines are in `EeIrq` (ps2tek, "EE Interrupt Controller (INTC)"). It drives the EE's INT0.

Four 16-bit timers, each with `COUNT`, `MODE`, `COMP` and, on timers 0 and 1, `HOLD`. Each counts the bus
clock, a sixteenth or a 256th of it, or horizontal blanks, and raises its line on the edge of its compare or
overflow flag. Timer 3 is the BIOS's (ps2tek, "EE Timers").

## Not known yet

- What answers outside these regions, and whether any of them repeats beyond its size.
- Where the VIFs' FIFOs are: ps2tek does not give their addresses.
- How the DMAC shares the bus with the EE (`D_CTRL`'s cycle stealing and release cycle) and how stall control
  works: ps2tek names the fields only. `D_STADR` has no description. A timing test program would settle these.
- What each I/O access costs.
- ps2tek pairs `MCH_DRD` with F430h in its map and with F440h in its RAM set-up section, which it says is
  logic "used in emulators": that section is not used, and the two registers wait for a test.
