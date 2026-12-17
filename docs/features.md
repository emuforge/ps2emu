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
| One binary with standard wrapping: standalone, `--core` and the C API (`forge-c`) | done |
| libretro | planned, through forge's adapter for live cores (no libretro dual-export; live core uses `forge-c`) |
| WebAssembly | to be decided by the owner after the interpreters are measured: the interpreters only, if they are fast enough to be useful |
| A game from its file on the command line, and the base's options | done |
| The menu overlay, from forge: pause, savestates, controls, settings, reset and quit | done |
| Window and fullscreen, aspect ratio (4:3 and 16:9 as the game sets the output), integer scaling, VSync, frame rate on screen, screenshots | done |
| Sound and volume | done (SPU2 AutoDMA and volume wired; per-voice synthesis planned) |
| Gamepads on every port, plugged in at any time, and the keyboard | done |
| Standard button mapping, with every control able to be mapped again | done |
| The console's own saves: memory cards | done (`cards/port1.sav` and `cards/port2.sav`, preserved across savestates) |
| Ten savestate slots for each game, with pictures, and starting from a state | done |
| Settings kept between runs, and changed while a game runs where the console allows it | done |
| Rewind and fast forward | not for this console: a live core has no replay standard |
| Render scale, antialiasing (FXAA) and anisotropic filtering (the console draws in 3D) | planned, after the exact 1x software renderer |
| Rumble, with a setting to turn it off | done (the DualShock 2's two motors; pauses while menu is open) |
| The drive's own speed, or fast loading | done (setting wired in `ps2emu`; CDVD fast-timing override planned) |
| A choice of ways to run the CPUs, and `--cpu` (interpreter, then recompilers for the EE and VUs) | done for `Interpreter`; EE and VU recompilers planned |
| Asking the host for its performance profile | planned |
| A widescreen setting of the console's own | not for this console: the console has none; games that offer 16:9 set it themselves |

## The console's hardware

| Hardware | State |
|---|---|
| Disc images: ISO (DVD), BIN with CUE (CD), and CHD, through `forge-disc` | done (including ISO 9660 and UDF filesystem readers) |
| ELF programs, started without a disc | done |
| Each region (NTSC-J, NTSC-U/C, PAL), and 50 Hz and 60 Hz output | done |
| The Emotion Engine (R5900 with its FPU), VU0 and VU1, the VIFs, the GIF, the DMAC, the IPU, timers and interrupts | done for EE, bus/DMAC/INTC/timers, GIF, VU0/VU1, and VIF0/VIF1; IPU MPEG-1/2 `IDEC`/`BDEC`/`VDEC` decode planned |
| The Graphics Synthesizer and its CRT controller (interlaced and progressive output) | done (exact 1x software renderer; intra-page swizzle planned) |
| The I/O processor, its DMA, timers and interrupts, and the SIF between the two processors | done |
| The SPU2 (two sound cores) | planned (register map, 2 MB RAM, normal DMA and AutoDMA done; per-voice ADPCM/ADSR/reverb planned) |
| The CDVD drive: CD and DVD, single and dual layer | done |
| DualShock 2, with its analog sticks, pressure-sensitive buttons and two motors, on both ports | done |
| Memory cards (8 MB, the console's own size), one in each slot | done |
| Multitap, for up to eight controllers | planned (scaffold in `ps2-sio2`; subcommands not known) |
| GunCon 2 light gun, best effort | to be decided |
| USB devices (wheels, keyboard, and others that games use) | to be decided |
| The network adapter and hard disk (DEV9) | to be decided |
| Our own BIOS, `ps2-bios`: the EE kernel, the I/O processor's kernel and the `rom0:` modules | done (Stage 3 complete: EE syscalls including `LoadExecPS2`/`ExecPS2` and standalone `rom0:OSDSYS`, full 6-table `THREADMAN`, `SYSCLIB`, streaming `STDIO`, `VBLANK`, `UDNL`/`IOPRP` reboot, ISO 9660 + UDF `CDVDMAN`, threaded `LOADFILE`/`SIFCMD`, and on-demand `rom0:` modules; remaining commercial-disc RPC subfunctions grown from boundary runs) |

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
