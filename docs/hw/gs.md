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
  The order of the tests, and of the clamp after the blend, is in two patents, US 7,084,927 B2 and US 6,891,544 B2.
- **Where a pixel is sampled:** a sprite covers the pixels whose integer position is in `[min, max)` along each
  axis, and takes its texture coordinates at that position. No document says so; games' sprites do. Soulcalibur II
  copies its picture in strips such as X 64.0 to 127.5 with U 64.5 to 128.0. Only samples at integer positions leave
  no gap between the strips and hit the center of each texel. Triangles are sampled at pixel centers
  ([not known](#not-known-yet)).

## Registers without a documented bit layout

ps2tek gives the addresses of these registers and not their bits. The code handles most of them as follows. **Where
it has each layout from is not recorded, so it counts as not known** until a public document or a test is named here.

| Register | What the code does |
|---|---|
| `CLAMP_1/2` | wrap mode for S in bits 1:0 and T in 3:2 (repeat, clamp, region clamp, region repeat), then `MINU`, `MAXU`, `MINV` and `MAXV`, 10 bits each from bit 4 |
| `TEXA` | alpha for 16-bit and 24-bit texels: `TA0` in bits 7:0, `AEM` in bit 15 (black is transparent), `TA1` in bits 39:32 |
| `TEXCLUT` | place of a linear CLUT (`CSM2`): `CBW` in bits 5:0, `COU` in 11:6, `COV` in 21:12 |
| `PABE` | bit 0: blend only pixels with source alpha bit 7 set |
| `FBA_1/2` | bit 0: set bit 7 of the alpha that is written |
| `SCANMSK` | bits 1:0: `2` leaves out even lines and `3` odd ones |
| `MIPTBP1/2` | stored only: every texture is read from its largest level |
| `DIMX`, `DTHE` | stored only: **there is no dithering**, in either renderer |

## The order of pixels in memory

Pixels are not in linear order inside a page. `vram.rs` has a table of the 32 blocks in a page for 32-bit formats, one
for `PSMCT16` and `PSMT4` and one for `PSMCT16S`, and the order of words in a 16-word column. The Z formats use the
same tables with block number XOR 24, and 8-bit and 4-bit texels exchange the halves of every other column.

**The source of these tables is not recorded, so it is not known.** What supports them:

- ps2tek says that color and Z formats, and 32-bit and 8-bit formats, are ordered differently, without tables. Its
  "Interleaved Clear" has color in the left half of a 64x32 page and Z with the same base in the right half, which is
  what XOR 24 gives.
- Unit tests check that each table uses every place in a page once, and that the fast paths, the CLUT and the shaders
  use the same order. They cannot tell whether the order is the console's.

A test program with recorded console output, which writes in one format and reads back in another, would settle it.

## Two renderers

`ps2-gs` draws with the software rasterizer, and `ps2-gs-vk` with Vulkan at 1x to 8x. Both have the same front end
(registers, vertex queue, transfers, CLUT cache), so a fault there is in both.

With Vulkan, color and Z that were drawn are on the GPU until something needs them in memory. A savestate, a texture
in the same place (including dirty depth targets and format reinterpretations), a non-whole-page local transfer, and a
transfer to the EE write them back. Whole-page non-overlapping local-to-local VRAM copies (`TRXDIR = 2`) execute
directly on GPU VRAM, and render targets grow dynamically past 512 lines when draws extend further (resetting on full
reload). A savestate reads a complete copy, and nothing that is drawn later depends on it.

Vertices go to the GPU as the vertex queue has them, 32 bytes each: X and Y in 12.4, Z, 8-bit colors and fog, and
S, T and Q or U and V. `raster.vert` turns them into floats. Triangles name their vertices by index, so a strip adds one
vertex and three indices for each triangle. With flat shading each triangle has its own three, and lines are floats.

The GIF passes on all the vertices of a tag that have come (`GsInput::kick_vertices`). While smooth triangles of a strip
are drawn alike, `Gs::add_strip` writes them to the renderer's lists in one loop. Everything else, and a strip with an
alpha that has to be blended differently, goes through the vertex queue one vertex at a time.

One shader draws every GS state, and reads the state from a buffer. When
`VK_EXT_extended_dynamic_state3` is available (`FullDynamic`), all `FULL_DYNAMIC_VARIANTS`
specialized shader variants are built at startup so no pipelines compile during play. On fallback
tiers without `VK_EXT_extended_dynamic_state3` (`DepthDynamic` or `Baseline`, where drivers such as
NVIDIA, Mali, and MoltenVK compile fragment state per blend/mask/depth permutation), only the
common subset is built up front (6 on `DepthDynamic`, 24 on `Baseline`) and rare states compile
lazily on first draw into the disk-persisted pipeline cache.

**Comparing the renderers:** `cargo run --release -p ps2-gs-vk --example compare_renderers -- run STATE DISC FRAMES`
compares the frame buffer on display after each frame. `save` checks that saving changes nothing, and `load` that each
renderer loads the other's states.

Known differences of the Vulkan renderer at 1x:

| Cause | What Vulkan does |
|---|---|
| destination alpha test (`DATE`) | not done: every pixel passes |
| `FBMASK` of part of a channel | the channel is written whole |
| `COLCLAMP = 0` | clamps |
| blending between Cs and Cd | `Cs * C` is rounded down and the sum to the nearest value: off by 1 in about a quarter of cases, up as often as down |
| readback of a Z buffer | the Z that was drawn, up to 1 off, as the GPU holds it as a float |
| `Cs * C` above 255, less `Cd * (C - 1)` | `Cs * C` is held at 255 before the rest is taken off, up to 43 off in the test |
| `As` above `80h` | counts as `80h` where Cd is multiplied by it, unless a blend between Cs and Cd has one alpha for the whole primitive |
| `(Cd - Cs) * C + Cd`, `(Cs - Cd) * FIX`, `(Cd - Cs) * FIX` and a few with `Ad` | another equation is used; `Cd * Ad + Cd` leaves Cd as it is |
| `FBA` | where Cd is multiplied by `As`, bit 7 counts in the blend too |
| blending with `Ad` | adds or subtracts `Cs * Ad` in two halves, up to 2 off; any other equation uses `Ad / 255` |
| `PABE` | right only where the equation is a blend between Cs and Cd by `As` |
| 16-bit targets | keep 8 bits per channel until they are written to memory |
| 32-bit Z | keeps the upper 24 significant bits |
| bilinear filtering | uses the whole fraction, and software 4 bits of it; which the GS does is not known |
| sub-page Z or format-aliased textures | dirty depth targets (`zb_meta`) and format reinterpretations sync back to VRAM, while exotic partial-page aliasing outside tracked targets can still differ |

## Not known yet

- **The GS's own clock:** ps2tek gives only a fill rate; a timing test program on hardware would settle it.
- **Remaining `CSR`/`IMR` interrupt bits:** `CSR[SIGNAL]`/`SIGLBLID` are settled by `ps2autotests`
  (`97469ff`, `gs/signal.elf` and `gs/label.elf`), and `CSR[FINISH]`, `CSR[VSINT]`, `CSR[FIELD]`, `CSR[FIFO]`,
  and `CSR[RESET]` are implemented; `HSINT`/`EDWINT` generation, `IMR[VSMSK]` raising `EeIrq::Gs` alongside
  `EeIrq::VblankStart`, and the exact `CSR[REV]` revision byte await further hardware tests.
- **Unimplemented PCRTC privileged registers and fields (`SMODE1`, `SMODE2`, `SRFSH`, `SYNCH1`, `SYNCH2`,
  `SYNCV`, two-circuit alpha blending in `PMODE`, `DISPLAY1/2` `DX`/`DY` positioning, `BGCOLOR`, `EXTBUF`,
  `EXTDATA`, `EXTWRITE`):** ps2tek names these registers without full bit layouts; they are stored as raw
  64-bit values in `privileged` (preserved across `CSR.RESET`) while `Gs::display_circuit` decodes
  `PMODE.EN1/EN2`, `DISPFB1/2`, and `DISPLAY1/2` readout fields and `readout_display_frame` decodes
  `SMODE2.INT`/`FFMD`. `ps2-bios` `SetGsCrt` (`02h`) writes the full 7-write NTSC PCRTC initialization
  sequence (`SMODE1` reset, `SYNCH1`, `SYNCH2`, `SYNCV`, `SMODE2`, `SRFSH`, `SMODE1` run) observed at the
  I/O boundary for `display_mode = 2`, while PAL (`display_mode = 3`) and VESA/DTV timing register values,
  individual `SMODE1`/`SRFSH`/`SYNCH1`/`SYNCH2`/`SYNCV` bit fields, two-circuit blending, background color
  compositing, and feedback write-back (`EXTBUF`/`EXTDATA`/`EXTWRITE`) await a public specification or
  hardware test programs.
- **Pixel order and undocumented registers:** the sources of [the block tables](#the-order-of-pixels-in-memory) and of
  [the bit layouts](#registers-without-a-documented-bit-layout) that the code uses, and how `DIMX` and `DTHE` dither.
  Known of dithering: it is for 16-bit targets and happens after the blend, where the pixel is formatted (US 6,891,544 B2).
  That patent names it before the color clamp. Not known: the bits of both registers, sign and size of an entry, and
  which entry a pixel takes.
- **Which pixels triangles and lines cover:** triangles use a watertight top-left edge rule at pixel centers, without
  culling. Sprites are sampled at integer positions, so it may be that triangles are too. Lines take one pixel for
  each step along the longer axis, both ends included. No test in ps2autotests covers drawing.
- **Which value of an `FBMASK` bit protects, and how the 32 bits meet a 16-bit target:** ps2tek gives the field and no more.
  The software renderer keeps the old bit where the mask is 1, before the conversion to 16 bits. This has no source.
- **The rounding of interpolated color, fog, Z and texture coordinates.**
