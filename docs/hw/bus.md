# The EE's bus

Main RAM, the scratchpad, the DMAC, the interrupt controller and the four timers, and the way from the
Emotion Engine to every other device. Crate: `ps2-bus`; the map and the traits are in `ps2-types`.

## The physical memory map

| Address | Size | What | Answered by |
|---|---|---|---|
| 00000000h | 32 MB | main RAM | `ps2-bus` |
| 10000000h | 64 KB | the I/O registers (below) | each device |
| 11000000h | 4 KB | VU0's code memory | `ps2-vu`, routed by `ps2-core` |
| 11004000h | 4 KB | VU0's data memory | `ps2-vu`, routed by `ps2-core` |
| 11008000h | 16 KB | VU1's code memory | `ps2-vu`, routed by `ps2-core` |
| 1100C000h | 16 KB | VU1's data memory | `ps2-vu`, routed by `ps2-core` |
| 12000000h | 8 KB | the GS's privileged registers | `ps2-gs`, routed by `ps2-core` |
| 1C000000h | 2 MB | the I/O processor's RAM | `ps2-iop`, routed by `ps2-core` |
| 1FC00000h | 4 MB | the BIOS ROM | `ps2-bus`, holding `ps2-bios` |

The I/O registers, as offsets from 10000000h: the timers at 0000h, 0800h, 1000h and 1800h; the IPU at 2000h;
the GIF at 3000h; VIF0 at 3800h and VIF1 at 3C00h; the GIF's FIFO at 6000h; the IPU's FIFOs at 7000h (out) and
7010h (in); the DMA channels from 8000h; the DMAC's own registers at E000h; the interrupt controller at F000h;
`KPUTCHAR` at F180h; the SIF at F200h; the memory controller at F430h and F440h; `D_ENABLER` at F520h and
`D_ENABLEW` at F590h. All of it is from ps2tek, "Memory Map" and "I/O Maps". How far each block reaches is
ours: to where the next one starts.

The scratchpad (16 KB) has no physical address; the EE reaches it through `EeBus::scratchpad`, and the DMAC
reaches it through bit 31 of `MADR`, `TADR`, `ASR0`, `ASR1` or through `SPR_FROM`/`SPR_TO`'s `SADR`. A main
RAM access catches up the DMAC first only while a DMA channel can run, and a scratchpad access only while a
channel that uses the scratchpad can; ROM reads never catch up. Compiled code reads and writes main RAM without
a catch-up, and the scratchpad too unless such a channel can run. Then each access goes through the bus, which
still leaves the DMAC behind when the access cannot tell (`Bus::scratchpad_dma_can_wait`): one scratchpad
channel is the only one that can run, its block goes on past the access, no timer or interrupt is due, and the
access is outside the quadwords from `SADR` on that the copy has got to by then.
`KPUTCHAR` (1000F180h) writes into a fixed 4 KB buffer without allocating.

## The DMAC

Ten channels, by number: VIF0, VIF1, GIF, IPU_FROM, IPU_TO, SIF0, SIF1, SIF2, SPR_FROM and SPR_TO, at
10008000h, 10009000h, 1000A000h, 1000B000h, 1000B400h, 1000C000h, 1000C400h, 1000C800h, 1000D000h and 1000D400h.
Each has `CHCR` (+00h), `MADR` (+10h), `QWC` (+20h) and `TADR` (+30h); VIF0, VIF1 and the GIF also have `ASR0`
(+40h) and `ASR1` (+50h); SPR_FROM and SPR_TO have `SADR` (+80h). Global registers sit at 1000E000h (`D_CTRL`),
1000E010h (`D_STAT`), 1000E020h (`D_PCR`), 1000E030h (`D_SQWC`), 1000E040h (`D_RBSR`), 1000E050h (`D_RBOR`),
1000E060h (`D_STADR`), 1000F520h (`D_ENABLER`, initialized to 1201h at power-on per SCPH-39001 in ps2tek, which
marks other BIOS revisions with a question mark) and 1000F590h (`D_ENABLEW`).
It moves one quadword per bus cycle (2 EE cycles; ps2tek, "DMA Controller (DMAC)", "DMAC I/O").

All three transfer modes are implemented (ps2tek, "DMAC I/O", "DMAC Chain Mode", "DMAC MFIFO"):

- **Normal mode** (`CHCR.MOD = 0`): transfers `QWC` quadwords, updating `MADR` (and `SADR` on SPR channels) on
  every quadword, then clears `STR` and sets the channel's bit in `D_STAT`. On `SPR_FROM` and `SPR_TO`, `MADR`
  always addresses main RAM (scratchpad is addressed via `SADR`), so writes to `MADR` mask bit 31 to 0
  (`0x7FFF_FFF0`, observed in `ps2autotests` `97469ff` `dma/spr/normal.elf`).
- **Chain mode** (`CHCR.MOD = 1`): source chain supports all eight tag IDs (`refe`, `cnt`, `next`, `ref`,
  `refs`, `call`, `ret`, `end`), the two-entry `ASR0`/`ASR1` stack on VIF0/VIF1/GIF, `PCE` updates to
  `D_PCR.31`, `IRQ` + `CHCR.TIE` termination, `CHCR.TTE`, and resuming when started with `QWC > 0`.
  Destination chain supports `cnt`, `cnts` and `end`, reading the tag quadword from the peer (or scratchpad for
  `SPR_FROM`).
- **Interleave mode** (`CHCR.MOD = 2`): transfers `D_SQWC.TQWC` quadwords then skips `D_SQWC.SQWC` quadwords in
  memory until `QWC` reaches 0.
- **MFIFO**: wraps `SPR_FROM.MADR` and the drain channel's (`D_CTRL.MFD`: VIF1 or GIF) `TADR` and non-ref
  `MADR` with `D_RBOR | (addr & D_RBSR)`, stalls the drain channel and raises `D_STAT.MEIS` when `TADR ==
  SPR_FROM.MADR`, and raises `MEIS` without stalling for non-zero `REF`/`REFE`/`REFS` packets.

External channels 0 through 7 never reach into their peer: each asks whether the peer wants a transfer (`dreq`),
gives it or takes from it quadwords (`transfer_qwords`), and ends the transfer (`end`). When a peer returns
`dreq == false` or accepts fewer quadwords than offered, the channel waits without polling every cycle until
the peer wakes it. `D_STAT` drives INT1 whenever `(status & mask) != 0` or `BEIS` (bit 15, unmaskable) is set;
`D_PCR` drives `CPCOND0` (`((~D_PCR[9:0] | D_STAT[9:0]) & 0x3FF) == 0x3FF`) and gates channels when `PCE`
(bit 31) is set (ps2tek, "DMAC I/O", "DMAC Interrupts").

**An example: a GIF packet from memory to the GS.** The EE writes channel 2's `MADR` and `QWC` and sets `STR`
in `CHCR`. The write gives the DMAC an earlier next event, so the deadline moves. At the deadline the DMAC
catches up: the GIF's `dreq` is up, so it reads quadwords from RAM and offers them to the GIF, which takes as
many as PATH3's FIFO has room for. When `QWC` reaches 0 the DMAC calls `end`, sets the channel's bit in
`D_STAT`, and raises INT1 if the mask lets it.

## The interrupt controller and the timers

`INTC_STAT` at 1000F000h (writing 1 clears a bit) and `INTC_MASK` at 1000F010h (writing 1 flips a bit). Its 15
lines are in `EeIrq` (ps2tek, "EE Interrupt Controller (INTC)"). It drives the EE's INT0 whenever
`(INTC_STAT & INTC_MASK) != 0`, with an 8 EE-cycle (4 bus-cycle) propagation latency on 0-to-1 edges of the
combined line (`INT0_PROPAGATION_CYCLES`). This matches real hardware behavior observed through black-box
firmware comparisons (`sceGsSyncV(0)` polling `INTC_STAT` bit 2 while an `AddIntcHandler(2)` VBlankStart
handler is enabled: the tight poll observes bit 2 before the kernel's `INT0` dispatcher clears `INTC_STAT`
and invokes user handlers). Sub-word writes keep untouched lanes at 0 so write-1-to-clear and write-1-to-toggle
bits in other bytes are never disturbed.

Four 16-bit timers, each with `COUNT` (+00h), `MODE` (+10h), `COMP` (+20h) and, on timers 0 and 1 only, `HOLD`
(+30h). Each counts the bus clock (2 EE cycles), bus clock / 16 (32 EE cycles), bus clock / 256 (512 EE cycles),
or horizontal blanks (18,740 EE cycles in NTSC, 18,872 in PAL), supports HBLANK and VBLANK gating across all
four gate modes (`GATM`), `ZRET` compare reset, and raises its `EeIrq::TimerN` line only on a 0-to-1 edge of
`EQUF` or `OVFF` when enabled (`CMPE`/`OVFE`). An `EeIrq::Sbus` interrupt latches `COUNT` into `HOLD` on timers
0 and 1. Timer 3 is reserved by the BIOS (ps2tek, "EE Timers").

Both the DMAC and the four timers run lazily (`Timed::next_event` and `Timed::catch_up`) and are verified
against single-cycle stepping with `lazy_matches_stepped`.

## Memory controller (`MCH_RICM` and `MCH_DRD`)

`MCH_RICM` (`1000F430h`) and `MCH_DRD` (`1000F440h`) model two 16 MB Direct RDRAM chips wired in a serial
daisy chain (`32 MB` total) so retail and our built-in BIOS boot sequences enumerate RAM cleanly: `INIT`
(`21h`, including bit 7 `SRP` serial-propagation gating and broadcast `SWR` reset to `SDEVID = 1Fh, SRP = 0`),
`CNFGA` (`23h`, `0D0Dh`), `CNFGB` (`24h`, `0090h`), `DEVID` (`40h`), and `SETR` reset. These registers and
serial opcodes rest on the public Rambus Direct RDRAM 128-Mbit datasheet and owner BIOS boundary observations.

## Not known yet

- What answers outside these regions, and whether any of them repeats beyond its size; unmapped reads return 0
  and writes are ignored.
- Where the VIFs' FIFOs are: ps2tek does not give their addresses.
- How the DMAC shares the bus with the EE (`D_CTRL`'s cycle stealing and release cycle), channel arbitration
  priority among simultaneously active channels, and stall control (`D_CTRL.STS`/`STD`, `D_STADR`, `refs`,
  `cnts`): ps2tek names the fields without a protocol description. Channels that can run take turns of
  32 bus cycles here, in the order of their numbers, at 1 quadword per bus cycle. The length and the order of a turn
  are our choice. What rests on games is that a scratchpad transfer goes on beside a long VIF1 list: Soulcalibur II
  read stale data and put a fighter in the wrong place for one tick when VIF1 kept the bus for its whole list, and
  turns of 4, 8, 16 and 32 all gave the same position. A timing test program and ps2autotests `dma/` will settle these.
- Whether starting normal or interleave mode with `QWC == 0` ends immediately or transfers 65,536 quadwords
  (ends on the next bus cycle here), and whether out-of-range RAM DMA addresses wrap or raise `BUSERR` (wrap
  within 32 MB here).
- `CHCR.TTE` transfers the upper 64 bits (bits 64..127) of a source-chain DMAtag before `QWC` via
  `DmaPeer::transfer_tag_upper` on external channels (such as VIF0 and VIF1). On `SPR_TO` (ch 9), `CHCR.TTE`
  writes the full 128-bit DMAtag (bits 0..127, preserving `QWC`, `ID`, `IRQ`, and `ADDR` alongside bits
  64..127) into scratchpad at `SADR`, matching games that patch copied `toSPR` tags into `fromSPR`
  destination-chain lists.
- How long HBLANK stays active within a scanline (ps2tek gives scanline length only; 1 bus cycle at the end of
  each scanline is used as a placeholder), whether `EQUF`/`OVFF` latch when `CMPE`/`OVFE` are 0, whether timer
  prescalers reset on `COUNT`/`MODE` writes, and whether `Tn_HOLD` is writable by the EE. Custom timer ELFs
  will settle these (ps2autotests has no `timer/` suite).
- Whether bits 15..31 of `INTC_STAT` and `INTC_MASK` are forced to 0 on hardware (masked to 0 here).
- What each memory and I/O access costs in EE cycles (0 extra cycles returned by the bus until timing tests
  settle exact uncached RAM and I/O wait costs; ps2tek notes roughly 40 EE cycles for an uncached RAM access,
  and `ps2-ee` models the 8 EE-cycle minimum cache-miss fill separately).
- Remaining Direct RDRAM control registers beyond `INIT` (`21h`), `CNFGA` (`23h`), `CNFGB` (`24h`), `DEVID`
  (`40h`), and `SETR` reset on `MCH_RICM`/`MCH_DRD` return 0 and wait for further hardware tests.
