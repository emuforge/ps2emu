# The SIF

The SIF joins the Emotion Engine and the I/O processor: FIFOs that the two DMA controllers fill and empty, and
registers that both sides read. Crate: `ps2-sif`. **Not built yet.**

## Ports and registers

| Port | Way | EE channel | I/O processor channel |
|---|---|---|---|
| SIF0 | I/O processor to EE | 5 | 9 |
| SIF1 | EE to I/O processor | 6 | 10 |
| SIF2 | either way; PlayStation mode and debugging | 7 | 2 |

The registers are at the same offsets from 1000F200h on the EE and 1D000000h on the I/O processor: `MSCOM` 00h
(only the EE writes it), `SMCOM` 10h (only the I/O processor writes it), `MSFLG` 20h (the I/O processor writes
to clear bits), `SMFLG` 30h (the EE writes to clear bits), `CTRL` 40h, and `BD6` 60h, of which nothing is known
(ps2tek, "SIF Registers", "SIF DMA").

The SIF is a `DmaPeer` to the EE's channels and an `IopDmaPeer` to the I/O processor's, so neither DMA
controller reaches into the other, and its registers are a `Device` on both buses. Time is the EE's on both
sides.

**An example: the EE sends a packet to the I/O processor.** The EE starts channel 6 (SIF1). At the deadline the
DMAC catches up and offers quadwords to the SIF, which takes as many as its SIF1 FIFO has room for. The I/O
processor, at its next slice, finds its channel 10 started; its DMA asks the SIF for words, which come out of
the same FIFO, and the room that frees lets the EE's channel go on at its next catch-up. When both transfers end,
each DMA controller sets its own flags and raises its own interrupt.

In destination chain mode the first quadword of each packet that SIF0 gives the EE is the DMA tag (ps2tek,
"DMAC Chain Mode", "SIF DMA").

## Not known yet

- **How much each FIFO holds:** ps2tek does not say. ps2autotests' SIF tests, or a test program that fills a FIFO
  with the other side stopped, would settle it; until then the code marks the size it uses as a guess.
- Which interrupt the EE gets when: ps2tek lists SBUS and SFIFO lines on the EE without saying what raises them.
- `CTRL`'s bits, of which ps2tek gives three with question marks.
