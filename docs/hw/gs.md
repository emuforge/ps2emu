# The Graphics Synthesizer

The GS draws into its own 4 MB of local memory and shows a 1x picture from it through its display controller
(ps2tek, "Memory Map"). Crate: `ps2-gs`. Implemented with its 4 MB VRAM, 13 pixel formats, host/local/VRAM
transfers, exact 1x software rasterizer, texture/CLUT pipeline, privileged registers, and NTSC/PAL vertical
blank timing.

## How it talks

- **The GIF gives it register writes and image data** (`GsInput`), never bus writes; image data goes back
  the other way (`read_image`) when `TRXDIR == 1` and `BUSDIR` bit 0 is set (ps2tek, "GS Transfers").
- **Its privileged registers are on the EE's bus,** 64 bits each, as offsets from `12000000h`: `PMODE` `00h`,
  `SMODE1` `10h`, `SMODE2` `20h`, `SRFSH` `30h`, `SYNCH1` `40h`, `SYNCH2` `50h`, `SYNCV` `60h`, `DISPFB1`
  `70h`, `DISPLAY1` `80h`, `DISPFB2` `90h`, `DISPLAY2` `A0h`, `EXTBUF` `B0h`, `EXTDATA` `C0h`, `EXTWRITE`
  `D0h`, `BGCOLOR` `E0h`, `CSR` `1000h`, `IMR` `1010h`, `BUSDIR` `1040h` and `SIGLBLID` `1080h` (ps2tek,
  "I/O Maps").
- It raises the EE's GS line (`EeIrq::Gs`; ps2tek, "EE Interrupt Controller (INTC)"). Writing internal
  `SIGNAL` (`60h`) performs a masked update on `SIGLBLID[31:0]` using `id = value[31:0]` and
  `mask = value[63:32]` (`(old & !mask) | (id & mask)`), sets `CSR[SIGNAL]` (bit 0, write-1-to-clear), and
  raises `EeIrq::Gs` when unmasked in `IMR[SIGMSK]` (bit 8; `ps2autotests` `97469ff`, `gs/signal.elf`).
  Writing internal `FINISH` (`61h`) sets `CSR[FINISH]` (bit 1, write-1-to-clear) and raises `EeIrq::Gs` when
  unmasked in `IMR[FINISHMSK]` (bit 9). Writing internal `LABEL` (`62h`) performs the same masked update on
  `SIGLBLID[63:32]` without modifying `SIGLBLID[31:0]` or raising `CSR[SIGNAL]` (`ps2autotests` `97469ff`,
  `gs/label.elf`). `CSR` also latches `VSINT` (bit 3, W1C) at vertical blank start, exposes `FIELD` (bit 13,
  toggled at vertical blank end), reports `FIFO` empty (`01b` in bits 15:14, since `ps2-gs` drains GIF writes
  synchronously) and GS `REV`/`ID` (`1Bh`/`55h` in bits 31:16), and handles write-only `RESET` (bit 9).
- **The video timing** is the display controller's: in NTSC a frame has 262 lines, 240 out of vertical blank
  and 22 in it; in PAL 312, 286 and 26; a line is 9,370 bus cycles (18,740 EE cycles) in NTSC and 9,436 bus
  cycles (18,872 EE cycles) in PAL (ps2tek, "EE Timers"). Vertical blank start raises `EeIrq::VblankStart`
  and `IopIrq::VblankStart`; vertical blank end raises `EeIrq::VblankEnd` and `IopIrq::VblankEnd`, increments
  the frame counter, and toggles the interlaced field parity.

**An example: drawing a textured sprite and reading out the frame.** The GIF writes `BITBLTBUF`, `TRXPOS`,
`TRXREG`, and `TRXDIR = 0`, then streams texture bytes through `IMAGE` (`HWREG`) into VRAM. It then writes
`TEX0_1` with `CLD = 1` to reload the on-chip CLUT cache, sets `FRAME_1`, `SCISSOR_1`, `TEST_1`, and `PRIM`
for a textured `UV` sprite, and kicks two `XYZ2` vertices. The second vertex kicks the 1x rasterizer, which
evaluates scissor, texture color function, fog, alpha test, destination alpha test, depth test, alpha
blending with `COLCLAMP`, and `FBMASK` before format conversion, writing color and depth into VRAM. The
display controller reads out the 1x RGBA8888 picture from VRAM via `DisplayCircuit`.

## Local memory, transfers, and drawing

- **Local memory (4 MB):** `FRAME`/`ZBUF` base pointers are in 2,048-word (8 KB) pages; `TEX0`/`BITBLTBUF`
  base pointers are in 64-word (256-byte) blocks; buffer widths are in 64-pixel units; addresses wrap at 4 MB
  (ps2tek, "GS Frame and Z Buffers", "GS Transfers", "GS Textures", "GS Special Effects"). Shared 32-bit word
  formats (`PSMCT24`, `PSMZ24`, `PSMCT8H`, `PSMCT4HL`, `PSMCT4HH`) preserve unowned bits on write.
- **Transfers (`BITBLTBUF`, `TRXPOS`, `TRXREG`, `TRXDIR`, `HWREG`):** `GIF -> VRAM`, `VRAM -> GIF` (gated by
  `BUSDIR`), and `VRAM -> VRAM` in all four `TRXPOS` scan orders (upper-left, lower-left, upper-right,
  lower-right), with 4/8/16/24/32-bit packing and `(x, y) % 2048` coordinate wrap (ps2tek, "GS Transfers").
- **Primitives and contexts:** `PRIM`, `PRMODECONT`, `PRMODE`, contexts 1 and 2, `RGBAQ`, `ST` (lower 8 bits
  of `S` and `T` zeroed on write), `UV` (10.4 unsigned fixed-point), `FOG`, `XYOFFSET_1/2` subtraction on
  vertex kick, `XYZ2`/`XYZF2` (drawing kick), and `XYZ3`/`XYZF3` (queue advance without drawing; ps2tek, "GS
  Primitives", "GS Vertex Attributes").
- **Textures, fog, tests, and blending:** `TEX0`/`TEX1`/`TEX2` (`CLD` modes `0..=5`, `CBP0`/`CBP1`, LOD and
  nearest/bilinear selection, `Modulate`/`Decal`/`Highlight`/`Highlight2` for RGB and RGBA), fog equation,
  scissor, alpha test (`ATST`/`AFAIL`), destination alpha test (`DATE`/`DATM` per format), depth test
  (`ZTE`/`ZTST`), alpha blending `(((A - B) * C) >> 7) + D` with `COLCLAMP`, and `FBMASK` applied before
  format conversion (ps2tek, "GS Textures", "GS Fog", "GS Alpha Blending", "GS Tests and Pixel Control").

## Not known yet

- **The GS's own clock:** ps2tek gives only a fill rate; a timing test program on hardware would settle it.
- **Remaining `CSR`/`IMR` interrupt bits:** `CSR[SIGNAL]`/`SIGLBLID` are settled by `ps2autotests`
  (`97469ff`, `gs/signal.elf` and `gs/label.elf`), and `CSR[FINISH]`, `CSR[VSINT]`, `CSR[FIELD]`, `CSR[FIFO]`,
  and `CSR[RESET]` are implemented; `HSINT`/`EDWINT` generation, `IMR[VSMSK]` raising `EeIrq::Gs` alongside
  `EeIrq::VblankStart`, and the exact `CSR[REV]` revision byte await further hardware tests.
- **Bit layouts of PCRTC privileged registers (`PMODE`, `SMODE1`, `SMODE2`, `SRFSH`, `SYNCH1`, `SYNCH2`,
  `SYNCV`, `DISPFB1/2`, `DISPLAY1/2`, `EXTBUF`, `EXTDATA`, `EXTWRITE`, `BGCOLOR`):** ps2tek names them
  without bit layouts; the display controller currently takes explicit `DisplayCircuit` parameters until a
  public specification or test programs settle the PCRTC fields.
- **Intra-page VRAM swizzle tables and CSM1 CLUT swizzling:** ps2tek notes that color, depth, 16-bit, 8-bit,
  and 4-bit formats swizzle differently within an 8 KB page, but does not give the block/column tables.
  Pixels inside each 8 KB page are stored row-major provisionally until a public specification or
  ps2autotests `gs/` settles the exact swizzle tables.
- **Bit layouts of `CLAMP_1/2`, `TEXCLUT`, `SCANMSK`, `MIPTBP1/2_1/2`, `TEXA`, `DIMX`, `DTHE`, `PABE`, and
  `FBA_1/2`:** ps2tek lists their register addresses without bit layouts; the raw 64-bit values are stored in
  state, texture coordinates wrap modulo texture size, and dithering/CLAMP/FBA/scanmask are not active
  yet.
- **Exact subpixel fill-rule tie-breaking:** triangles use a watertight 64-bit top-left edge rule at pixel
  centers with no backface culling, sprites cover `[ceil(min/16)..ceil(max/16))`, and lines use integer DDA;
  ps2autotests `gs/` will verify edge tie-breaking and provoking-vertex details.
