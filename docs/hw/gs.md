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
  `gs/label.elf`). `CSR` also latches `VSINT` (bit 3, W1C) and toggles `FIELD` (bit 13) at vertical blank
  start, reports `FIFO` empty (`01b` in bits 15:14, since `ps2-gs` drains GIF writes synchronously) and GS
  `REV`/`ID` (`1Bh`/`55h` in bits 31:16), and handles write-only `RESET` (bit 9).
- **PCRTC display readout (`PMODE`, `DISPFB1/2`, `DISPLAY1/2`):** `Gs::display_circuit` resolves the active
  1x `DisplayCircuit` via `pcrtc_display_circuit`, matching `FRAME` page/block/PSM units (ps2tek, "GS Frame
  and Z Buffers") and game boundary writes:
  - `PMODE`: bit 0 = `EN1`, bit 1 = `EN2`. Circuit 1 (`DISPFB1`/`DISPLAY1`) is chosen when `EN1` is set and
    `DISPFB1.FBW > 0`; else circuit 2 (`DISPFB2`/`DISPLAY2`) when `EN2` is set and `DISPFB2.FBW > 0`; else if
    neither `EN1` nor `EN2` is set, circuit 1 when `DISPFB1.FBW > 0`, otherwise circuit 2 when `DISPFB2.FBW > 0`.
  - `DISPFB1/2`: `FBP` in bits 8:0 (2,048-word pages), `FBW` in bits 14:9 (64-pixel blocks), `PSM` in bits
    19:15 (`PSMCT32`, `PSMCT24`, `PSMCT16`, `PSMCT16S`, defaulting to `PSMCT32`), `DBX` in bits 42:32, and
    `DBY` in bits 53:43.
  - `DISPLAY1/2`: `MAGH` in bits 26:23, `MAGV` in bits 28:27, `DW` in bits 43:32, and `DH` in bits 54:44.
    Output width is `((DW + 1) / (MAGH + 1)).clamp(64, 1024)` when `DW > 0` (else `(FBW * 64).clamp(64, 1024)`),
    and output height is `((DH + 1) / (MAGV + 1)).clamp(64, 512)` when `DH > 0` (else `448` NTSC / `512` PAL).
  - When no PCRTC circuit is configured (`FBW == 0`), `Gs::display_circuit` falls back to drawing context 1
    (`FRAME_1`, preserving bare-metal and homebrew tests), and finally to `640x448` (NTSC) / `640x512` (PAL)
    in `PSMCT32` at page 0.
- **The video timing** is the display controller's: in NTSC a frame has 262 lines, 240 out of vertical blank
  and 22 in it; in PAL 312, 286 and 26; a line is 9,370 bus cycles (18,740 EE cycles) in NTSC and 9,436 bus
  cycles (18,872 EE cycles) in PAL (ps2tek, "EE Timers"). Vertical blank start raises `EeIrq::VblankStart`
  and `IopIrq::VblankStart`, latches `CSR[VSINT]`, and toggles the interlaced field parity (`CSR[FIELD]`);
  vertical blank end raises `EeIrq::VblankEnd` and `IopIrq::VblankEnd` and increments the frame counter.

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
  Primitives", "GS Vertex Attributes"). Edge-setup primitives (triangles and lines) whose X or Y vertex span
  reaches or exceeds `0x8000` in 12.4 fixed-point (`2048.0` pixels) exceed the signed 16-bit edge-delta guard
  band and are discarded without drawing; axis-aligned sprites and points span the full 4,096-pixel primitive
  space clipped by `SCISSOR`.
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
- **Unimplemented PCRTC privileged registers and fields (`SMODE1`, `SMODE2`, `SRFSH`, `SYNCH1`, `SYNCH2`,
  `SYNCV`, two-circuit alpha blending in `PMODE`, `DISPLAY1/2` `DX`/`DY` positioning, `BGCOLOR`, `EXTBUF`,
  `EXTDATA`, `EXTWRITE`):** ps2tek names these registers without full bit layouts; they are stored as raw
  64-bit values in `privileged` while `Gs::display_circuit` decodes `PMODE.EN1/EN2`, `DISPFB1/2`, and
  `DISPLAY1/2` readout fields. Two-circuit blending, background color compositing, and feedback write-back
  (`EXTBUF`/`EXTDATA`/`EXTWRITE`) await a public specification or hardware test programs.
- **Intra-page VRAM swizzle tables and CSM1 CLUT swizzling:** ps2tek notes that color, depth, 16-bit, 8-bit,
  and 4-bit formats swizzle differently within an 8 KB page, but does not give the block/column tables.
  Pixels inside each 8 KB page are stored in provisional 2x2 block-tiled quads (32 blocks of 64 words per
  page, bijective per page so adjacent 64-word CLUT blocks never collide) until a public specification or
  ps2autotests `gs/` settles the exact hardware block/column swizzle tables.
- **Bit layouts of `CLAMP_1/2`, `TEXCLUT`, `SCANMSK`, `MIPTBP1/2_1/2`, `TEXA`, `DIMX`, `DTHE`, `PABE`, and
  `FBA_1/2`:** ps2tek lists their register addresses without bit layouts; the raw 64-bit values are stored in
  state, texture coordinates wrap modulo texture size, and dithering/CLAMP/FBA/scanmask are not active
  yet.
- **Exact subpixel fill-rule tie-breaking:** triangles use a watertight 64-bit top-left edge rule at pixel
  centers with no backface culling, sprites cover `[ceil(min/16)..ceil(max/16))`, and lines use integer DDA;
  ps2autotests `gs/` will verify edge tie-breaking and provoking-vertex details.
