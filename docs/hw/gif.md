# The GIF

The way into the GS. Crate: `ps2-gif`. Implemented with GIFtag parsing (`PACKED`, `REGLIST`, `IMAGE`),
three-path arbitration, the 16-quadword PATH3 FIFO, PATH3 masking, and the GIF I/O registers.

## The paths

| Path | From | Priority | Buffer |
|---|---|---|---|
| PATH1 | VU1's `XGKICK` | highest | none |
| PATH2 | VIF1's `DIRECT` and `DIRECTHL` | middle | none |
| PATH3 | DMA channel 2 | lowest | a 16-quadword FIFO |

One path runs at a time. When a packet ends (`EOP == 1`), the highest-priority path that waits starts
(ps2tek, "Graphics Interface (GIF)"). A running path is never taken over. PATH3 can be masked by `GIF_MODE`
bit 0 (which takes effect once an ongoing GIF DMA transfer ends; ps2tek, "GIF I/O") or by VIF1's `MSKPATH3`
(ps2tek, "VIF Commands", "GIF PATH3 Masking"). While PATH3 is masked, DMA channel 2 can still fill the
16-quadword FIFO and its data waits there until both masks are cleared. VIF1's `DIRECTHL` checks whether
PATH3 is active in `IMAGE` mode and stalls while it is (ps2tek, "VIF Commands").

**An example: VU1 and PATH3 at once.** A DMA transfer on channel 2 pushes two packets into PATH3's FIFO, and
PATH3 starts the first packet. While PATH3 is mid-packet, VU1 runs `XGKICK` on PATH1. PATH1 is queued
(`GIF_STAT` bit 8) and waits: a running path is not taken over. When PATH3's first packet reaches `EOP`, the
arbiter stops PATH3 and re-queues it because the second packet is still in the FIFO. PATH1 now wins the
arbiter and runs to its own `EOP`, and only after that does PATH3's second packet drain.

## GIFtags and data formats

Each primitive begins with a 128-bit GIFtag (`NLOOP`, `EOP`, `PRE`, `PRIM`, `FLG`, `NREGS`, `REGS`; ps2tek,
"GIFtags"). Reading a GIFtag initializes the internal `Q` register to `1.0f`. When `NLOOP == 0`, all fields
except `EOP` are ignored and no payload follows. When `NLOOP > 0` and `PRE == 1`, bits 47..=57 are written
to GS `PRIM` (`00h`). Register descriptors are read little-endian from bits 64..=127 (`NREGS == 0` encodes
16 descriptors).

- **`PACKED` (`FLG == 0`):** `NLOOP * NREGS` quadwords. Descriptors `0h` (`PRIM`), `1h` (`RGBA` combined
  with internal `Q` into `RGBAQ`), `2h` (`STQ`, updating internal `Q` and writing `ST`), `3h` (`UV`), `4h`
  (`XYZF2`/`XYZF3`, bit 111 selects `XYZF3`), `5h` (`XYZ2`/`XYZ3`, bit 111 selects `XYZ3`), `Ah` (`FOG`),
  `Eh` (`A+D`, forwarding address `54h` to image data), and `Fh` (`NOP`) unpack as documented; all other
  descriptors write the lower 64 bits directly (ps2tek, "GIF Data Formats").
- **`REGLIST` (`FLG == 1`):** `NLOOP * NREGS` 64-bit doublewords, two per quadword. When `NLOOP * NREGS` is
  odd, the trailing doubleword of the final quadword is discarded (ps2tek, "GIF Data Formats").
- **`IMAGE` (`FLG == 2` or `3`):** `NLOOP` quadwords, each sent as two 64-bit writes to GS image data
  (`HWREG`; ps2tek, "GIF Data Formats").

## Registers

Offsets from `10003000h` (`IoBlock::Gif`; ps2tek, "I/O Maps" and "GIF I/O"):

- `GIF_CTRL` (`00h`, W): bit 0 resets the GIF; bit 3 pauses (`1`) or resumes (`0`) transfers.
- `GIF_MODE` (`10h`, W): bit 0 masks PATH3 (deferred until ongoing GIF DMA ends); bit 2 sets intermittent
  mode.
- `GIF_STAT` (`20h`, R): mask flags (`M3R`, `M3P`), intermittent mode, pause, queued paths (`P1Q..P3Q`),
  output-path active (`OPH`), active path (`APU`), direction (`DIR`), and FIFO quadword count (`FQC`, 0..=16).
- `GIF_TAG0`..`GIF_TAG3` (`40h`..`70h`, R), `GIF_CNT` (`80h`, R), `GIF_P3CNT` (`90h`, R), `GIF_P3TAG`
  (`A0h`, R): readable only while paused by `GIF_CTRL` bit 3.

## Not known yet

- What intermittent mode (`GIF_MODE` bit 2) does, and where a running PATH3 can be stopped for another path:
  ps2tek gives the bit and `GIF_STAT` bit 5 with a question mark. ps2autotests' GIF tests and games will
  settle it.
- What happens when `A+D` is used on PATH3 while PATH1 runs: ps2tek warns that it can lock up the GS.
- Whether `PRE == 1` has any effect in `IMAGE` mode: ps2tek does not exclude it.
- How many cycles the GIF takes per quadword and what I/O register accesses cost: ps2tek gives neither, so
  `Timed::next_event` returns `NEVER`.
