# The GIF

The way into the GS. Crate: `ps2-gif`. **Not built yet**, but for which path runs.

## The paths

| Path | From | Priority | Buffer |
|---|---|---|---|
| PATH1 | VU1's `XGKICK` | highest | none |
| PATH2 | VIF1's `DIRECT` and `DIRECTHL` | middle | none |
| PATH3 | DMA channel 2 | lowest | a 16-quadword FIFO |

One path runs at a time. When it stops, the highest-priority path that waits starts (ps2tek, "Graphics
Interface (GIF)"). PATH3 can be masked by `GIF_MODE` bit 0, which takes effect when the GIF's DMA transfer in
progress ends, or by VIF1's `MSKPATH3`; its data then waits in its FIFO (ps2tek, "GIF PATH3 Masking").
`Arbiter` in `ps2-gif` does this, with tests.

The GIF reads GIFtags (`NLOOP`, `EOP`, `PRE`, `PRIM`, `FLG`, `NREGS`, `REGS`; ps2tek, "GIFtags") and gives the GS
register writes and image data through `GsInput`, never bus writes.

**An example: VU1 and PATH3 at once.** A DMA transfer on channel 2 is running PATH3 when VU1 runs `XGKICK`.
PATH1 waits: a running path is not taken over. When PATH3's packet ends, the arbiter starts PATH1, as it has
the highest priority; PATH3's next data waits in its FIFO, and the DMAC is held up when the FIFO is full.

## Registers

`GIF_CTRL` 10003000h, `GIF_MODE` 10003010h, `GIF_STAT` 10003020h, `GIF_TAG0` to `GIF_TAG3` from 10003040h,
`GIF_CNT` 10003080h, `GIF_P3CNT` 10003090h, `GIF_P3TAG` 100030A0h; the last ones can be read only while the GIF
is paused (ps2tek, "GIF I/O").

## Not known yet

- What intermittent mode (`GIF_MODE` bit 2) does, and where a running PATH3 can be stopped for another path:
  ps2tek gives the bit and a status bit with a question mark. ps2autotests' GIF tests and games will settle it.
- What happens when A+D is used on PATH3 while PATH1 runs: ps2tek warns that it can lock up the GS.
- How long the GIF takes per quadword.
