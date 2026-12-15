# The CD and DVD drive

The drive and its controller, on the I/O processor's bus from 1F402004h. Crate: `ps2-cdvd`; discs are read
through forge's `forge-disc`. **Not built yet.**

| Fact | Source |
|---|---|
| The N command register 1F402004h, `I_STAT` 1F402008h, the drive's status 1F40200Ah and its sticky copy 1F40200Bh, the disc's type 1F40200Fh, the S command register 1F402016h | ps2tek, "CDVD I/O Ports" |
| A block takes the I/O processor's clock times the block's size over the read speed; CDs read at 24 times 153,600 bytes a second, DVDs at 4 times 1,382,400; spinning up takes 333 ms, a short seek about 30 ms and a long one about 100 ms | ps2tek, "CDVD Reads and Seeks" |
| Sectors and file systems | ECMA-130, ECMA-119, ECMA-267, ECMA-167 with OSTA UDF |

It gives sectors to the I/O processor's DMA channel 3 (`IopDmaPeer`) and raises its CDVD line.

## Not used

ps2tek says that some of its values come from other emulators: the reads that count as one after another, the
drive controller's version, a result of one of its commands and the answer to another. They are not used as the
hardware's. Where the drive needs them, the code and `docs/status.md` will mark them as resting on an
emulator's description, and a test or a game has to check them.

## Not known yet

- Whether the timings above, which ps2tek gives without a source, hold: games and ps2autotests will check them.
