# The SIF

The SIF joins the Emotion Engine and the I/O processor: FIFOs that the two DMA controllers fill and empty, and
registers that both sides read. Crate: `ps2-sif`.

## Ports and registers

| Port | Way | EE channel | I/O processor channel |
|---|---|---|---|
| SIF0 | I/O processor to EE | 5 | 9 |
| SIF1 | EE to I/O processor | 6 | 10 |
| SIF2 | either way; PlayStation mode and debugging | 7 | 2 |

The registers are at the same offsets from 1000F200h on the EE (`EeDevice`) and 1D000000h on the I/O processor
(`IopDevice`): `MSCOM` 00h (only the EE writes it), `SMCOM` 10h (only the I/O processor writes it), `MSFLG` 20h
(the EE sets bits; the I/O processor writes a mask to clear bits), `SMFLG` 30h (the I/O processor sets bits;
the EE writes a mask to clear bits), `CTRL` 40h, and `BD6` 60h, of which nothing is known (ps2tek, "SIF
Registers", "SIF DMA").

The SIF is a `DmaPeer` (`EeDmaPort`, 128-bit quadwords in little-endian word order) to the EE's channels and an
`IopDmaPeer` (`IopDmaPort`, 32-bit words) to the I/O processor's, so neither DMA controller reaches into the
other, and its registers are a `Device` on both buses. Each port uses a fixed-capacity ring buffer (`Fifo`,
capacity `FIFO_WORDS = 32` words = 8 quadwords, zero heap allocation). Time is the EE's on both sides; `Sif`
implements `Timed` with `next_event() == NEVER`.

**An example: the EE sends a packet to the I/O processor.** The EE starts channel 6 (SIF1). At the deadline the
DMAC catches up and offers quadwords to the SIF, which takes as many as its SIF1 FIFO has room for. The I/O
processor, at its next slice, finds its channel 10 started; its DMA asks the SIF for words, which come out of
the same FIFO, and the room that frees lets the EE's channel go on at its next catch-up. When both transfers end,
each DMA controller sets its own flags and raises its own interrupt.

In destination chain mode the first quadword of each packet that SIF0 gives the EE is the DMA tag (ps2tek,
"DMAC Chain Mode", "SIF DMA").

## Not known yet

- **How much each FIFO holds** (`FIFO_WORDS = 32` words / 8 quadwords is a guess): ps2tek does not say.
  ps2autotests' `sif/` tests, or a test program that fills a FIFO with the other side stopped, would settle it.
- **Which interrupt the EE gets when:** ps2tek lists `SBUS` and `SFIFO` lines on the EE without saying what
  raises them; a hardware test or ps2autotests `sif/` would settle it.
- **`CTRL`'s bits:** ps2tek marks bit 1 ("Always 1?"), bit 8 ("Always 1 for EE, 0 for IOP?"), and bits 28..31
  ("Always 0xF?") with question marks, and bit 19 as "probably" asserting IOP reset. Reading and writing
  `SIF_CTRL` from both CPUs on hardware would settle it.
- **Owning-side write rule on `MSFLG` and `SMFLG`:** implemented as bit-OR (`|= value`) matching ps2tek's
  semaphore description; a hardware test writing two distinct bits in sequence would settle whether the owning
  side ORs or overwrites.
- **`BD6` (offset 60h)** and **SIF register access cost** (`REG_ACCESS_COST = 0` is a guess): hardware tests
  would settle both.
