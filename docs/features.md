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
| Sound and volume | done (48-voice SPU2 BRR ADPCM, ADSR, 4.12 fixed-point pitch interpolation, voice-outer chunked hardware mixing/sweeps, AutoDMA, and `SoundFeed` audio-clock pacing wired; reverb planned) |
| Gamepads on every port, plugged in at any time, and the keyboard | done |
| Standard button mapping, with every control able to be mapped again | done |
| The console's own saves: memory cards | done (`cards/port1.sav` and `cards/port2.sav`, 8 MB flash with debounced off-UI-thread persistence, preserved across savestates) |
| Ten savestate slots for each game, with pictures, and starting from a state | done |
| Settings kept between runs, and changed while a game runs where the console allows it | done |
| Rewind and fast forward | not for this console: a live core has no replay standard |
| Render scale, antialiasing (FXAA) and anisotropic filtering (the console draws in 3D) | done (Vulkan 1.1 hardware renderer on a dedicated MTGS worker thread with `1x` to `8x` internal resolution, 3-tier `EDS1`/`EDS3` dynamic state with 9 specialized shader variants, pooled 512-entry hardware `VkImage` texture cache with streaming-page cooldown filter and `REGION_CLAMP` sub-rect caching, whole-page GPU `TRXDIR=2` local copies, dynamic render-target growth past 512 lines, disk-persisted `VkPipelineCache` across Linux/Windows/macOS/Android, MoltenVK portability on macOS/iOS, FXAA, up to `16x` anisotropic filtering, texture filtering override, 1-pass progressive/Bob and `Blend`/`Weave` deinterlacing, 4-slot zero-copy Unix direct-to-ring `Screen::share`, `forge-gpu-picture` shared picture ring on Android `AHardwareBuffer` and macOS, and 5-slot adaptive 2-deep Linux DMA-BUF streaming ring, alongside the exact 1x software renderer) |
| Rumble, with a setting to turn it off | done (the DualShock 2's two motors including bit-0 small-motor activation; pauses while menu is open) |
| The drive's own speed, or fast loading | done (`Console` and `Fast` modes wired end-to-end to `Cdvd::fast_disc`) |
| A choice of ways to run the CPUs, and `--cpu` (interpreter, then recompilers for the EE and VUs) | done (`Automatic`, native `x86_64` and `AArch64` (+ 128-bit NEON) JIT recompilers for EE, VU0/VU1, and IOP on `forge-jit-memory` across Linux, macOS, Windows, Android, and iOS, and `Interpreter`) |
| Asking the host for its performance profile | done on Android (ADPF `PerfHints` across worker, app, GS, and VU1 threads via `forge-app`); desktop profiles planned |
| A widescreen setting of the console's own | not for this console: the console has none; games that offer 16:9 set it themselves |

## The console's hardware

| Hardware | State |
|---|---|
| Disc images: ISO (DVD), BIN with CUE (CD), and CHD, through `forge-disc` | done (including v5 DVD CHD, ISO 9660, and UDF filesystem readers) |
| ELF programs, started without a disc | done |
| Each region (NTSC-J, NTSC-U/C, PAL), and 50 Hz and 60 Hz output | done |
| The Emotion Engine (R5900 with its FPU), VU0 and VU1, the VIFs, the GIF, the DMAC, the IPU, timers and interrupts | done (including IPU MPEG-1/2 `IDEC`/`BDEC`/`VDEC` decoding) |
| The Graphics Synthesizer and its CRT controller (interlaced and progressive output) | done (exact 1x software renderer with CSM1 CLUT swizzle and Vulkan 1.1 hardware renderer up to `8x` with direct upscaled RT sampling and monotonic upscaled deinterlacing; intra-page VRAM swizzle planned) |
| The I/O processor, its DMA, timers and interrupts, and the SIF between the two processors | done (including 1 KB IOP fast scratchpad, `CHCR.30` `SIF1` chain mode, and 4-word quadword `SIF0`/`SIF1` alignment) |
| The SPU2 (two sound cores) | done except reverb (48-voice BRR ADPCM, ADSR, 4.12 fixed-point pitch interpolation, hardware mixing/sweeps, register map with effect/SPDIF readback storage, `ATTR` bit 6 gated voice/DMA/ADMA `IRQA`, 2 MB RAM, normal DMA, and AutoDMA done; reverb DSP planned) |
| The CDVD drive: CD and DVD, single and dual layer | done (including `ForbidDVD` scoped to `DVDV` and `fast_disc` override) |
| DualShock 2, with its analog sticks, pressure-sensitive buttons and two motors, on both ports | done (including mode/pressure reporting and bit-0 small-motor rumble) |
| Memory cards (8 MB, the console's own size), one in each slot | done (8 KB SIO2 FIFOs, strided multi-descriptor DMA, multi-page `42h`/`43h` transfers, standard `0x150`/`0x151` superblock with Hamming ECC and automatic legacy card migration, and PS1 memory card probe no-ack `0xFF`) |
| Multitap, for up to eight controllers | planned (scaffold in `ps2-sio2`; subcommands not known) |
| GunCon 2 light gun, best effort | to be decided |
| USB devices (wheels, keyboard, and others that games use) | to be decided |
| The network adapter and hard disk (DEV9) | to be decided |
| Our own BIOS, `ps2-bios`: the EE kernel, the I/O processor's kernel and the `rom0:` modules | done (Stage 3 complete: EE syscalls including `SetGsCrt`, `LoadExecPS2`/`ExecPS2`, `0Dh..0Fh` exception vectors, EE alarms, `Deci2Call`, `SetupThread` stack reservation, 0-based `CreateSema`, `ReferThreadStatus`/`ReferSemaStatus`, `BOOT2` argv, and standalone `rom0:OSDSYS`; hardware-preemptive IOP R3000A IRQs with `TIMEMANI` overflow/rearm and `STATE_INTR_DEPTH`/`IEc` nesting guards; full 6-table `THREADMAN` with Timer-5 36.864 MHz `GetSystemTime`; `SYSCLIB`, `HEAPLIB v0101`, `IOMAN v0104`, streaming `STDIO`, `VBLANK`, `UDNL`/`IOPRP` reboot/reclaim, ISO 9660 + UDF `CDVDMAN`, early-SDK & retail `CDVDFSV` (`ReadChain`, `SearchFile`, `sceCdStream`, `sceCdReadIOPm`), `MODLOAD 12h..17h`, threaded `LOADFILE 00h..0Ah`/`SIFCMD` including blocking IOP-to-EE SIF RPC, `IOPHEAP`, SDK 1.5/2.x multi-port `PADMAN` VBlank DMA, `SIO2MAN 19h`/`33h`, `SDRDRV` 18-command forwarding to `LIBSD`, and on-demand `rom0:` modules including `MCMAN`/`MCSERV` with Hamming ECC and `McGetDir`/`McGetEntSpace`; remaining commercial-disc RPC subfunctions grown from boundary runs) |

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
