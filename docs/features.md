# Features

ps2emu has the
[base](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-base)
that every emuforge core has, and emulates the PlayStation 2's hardware. **State** is
*done*, *planned*, *to be decided* (by the owner), or *not for this console* with the reason.

ps2emu is a **live core** (`Pace::Own`): it has no replay standard, so rewind, fast forward and movie tests
are not in its base, and it exports `forge-c` from `apps/ps2emu-core`.

## The base

| Feature | State |
|---|---|
| One binary with standard wrapping: standalone, `--core` and the C API (`forge-c`) | planned |
| libretro | planned, through forge's adapter for live cores (Vulkan through the front end's device; no rewind, run-ahead or netplay) |
| WebAssembly | to be decided by the owner after the interpreters are measured: the interpreters only, if they are fast enough to be useful |
| A game from its file on the command line, and the base's options | planned |
| The menu overlay, from forge: pause, savestates, controls, settings, reset and quit | planned |
| Window and fullscreen, aspect ratio (4:3 and 16:9 as the game sets the output), integer scaling, VSync, frame rate on screen, screenshots | planned |
| Sound and volume | planned |
| Gamepads on every port, plugged in at any time, and the keyboard | planned |
| Standard button mapping, with every control able to be mapped again | planned |
| The console's own saves: memory cards | planned |
| Ten savestate slots for each game, with pictures, and starting from a state | planned |
| Settings kept between runs, and changed while a game runs where the console allows it | planned |
| Rewind and fast forward | not for this console: a live core has no replay standard |
| Render scale, antialiasing (FXAA) and anisotropic filtering (the console draws in 3D) | planned, after the exact 1x software renderer |
| Rumble, with a setting to turn it off | planned (the DualShock 2's two motors) |
| The drive's own speed, or fast loading | planned |
| A choice of ways to run the CPUs, and `--cpu` (interpreter, then recompilers for the EE and VUs) | planned |
| Asking the host for its performance profile | planned |
| A widescreen setting of the console's own | not for this console: the console has none; games that offer 16:9 set it themselves |

## The console's hardware

| Hardware | State |
|---|---|
| Disc images: ISO (DVD), BIN with CUE (CD), and CHD, through `forge-disc` | planned; DVD support is added to `forge-disc` |
| ELF programs, started without a disc | planned |
| Each region (NTSC-J, NTSC-U/C, PAL), and 50 Hz and 60 Hz output | planned |
| The Emotion Engine (R5900 with its FPU), VU0 and VU1, the VIFs, the GIF, the DMAC, the IPU, timers and interrupts | planned |
| The Graphics Synthesizer and its CRT controller (interlaced and progressive output) | planned |
| The I/O processor, its DMA, timers and interrupts, and the SIF between the two processors | planned |
| The SPU2 (two sound cores) | planned |
| The CDVD drive: CD and DVD, single and dual layer | planned |
| DualShock 2, with its analog sticks, pressure-sensitive buttons and two motors, on both ports | planned |
| Memory cards (8 MB, the console's own size), one in each slot | planned |
| Multitap, for up to eight controllers | planned |
| GunCon 2 light gun, best effort | to be decided |
| USB devices (wheels, keyboard, and others that games use) | to be surveyed |
| The network adapter and hard disk (DEV9) | to be surveyed |
| Our own BIOS, `ps2-bios`: the EE kernel, the I/O processor's kernel and the `rom0:` modules | planned |

## Extras

Everything else is an
[extra](https://github.com/emuforge/harness/blob/main/guides/commandments.md#extras):
an optional crate that plugs in. There are none yet. These are the candidates from the options survey, in the places the owner chose
(2026-12-15). A default-built extra is off by default, costs nothing while off, and is in standalone,
in WebAssembly where it is pure Rust, and in libretro unless RetroArch has it already.

| Candidate | Place |
|---|---|
| Deinterlacing of the console's interlaced output (bob, blend, adaptive) | default-built extra |
| Texture filtering beyond the console's own (forced bilinear or trilinear) | default-built extra |
| Sharpening and other picture filters | optional extra (RetroArch has shaders) |
| Fixes for drawing at render scales above 1x (half-pixel offsets, sprite rounding and the like) | optional extra, later; the 1x picture is exact without them |
| Widescreen and no-interlace game patches | optional extra (game patches, applied as a game is loaded) |
| Cheats | optional extra; skipped in libretro, which has its own |
| CPU over- and underclocking (EE cycle rate) | optional extra (`forge-extra-speed`) |
| HD texture replacement | optional extra, later |
| Achievements | front ends' work; not in the core |

**Not offered:** settings that trade the console's exact behaviour for speed in the core itself (cycle skipping, a
threaded or instant VU1, FPU clamping and rounding modes, blending and readback accuracy levels). ps2emu emulates
what the console does, and a faster way is built only when it gives the same results.
