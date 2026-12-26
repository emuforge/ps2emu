# Releases

Release notes for versioned releases of ps2emu, newest first. Update this page on `main` with a
`## <version>` section before cutting a version tag with `./harness release ps2emu <version>`.
Per-game test outcomes live in the
[compatibility database](https://emuforge.org/emulators/ps2emu/compatibility/), never here.

## 0.2.0 - Performance, Vulkan texture cache, BIOS/memory cards, and streaming stability

Milestone release focused on unified-memory GPU/CPU throughput, Vulkan rendering accuracy,
built-in BIOS controller/SIF RPC and memory card correctness, and smooth real-time streaming
audio and reset reliability.

### Highlights

- **Vulkan 1.1 hardware GS (`ps2-gs-vk`):**
  - Added 9 specialized fragment-shader variants (keeping Early-Z enabled on opaque draws) and a
    pooled hardware `VkImage` texture cache (`tex_decode.comp`) with a per-page VRAM streaming
    cooldown filter so resident textures stay hardware-cached while frequently overwritten
    streaming texture regions sample directly from VRAM without decode, allocation, or draw-run
    splitting churn.
  - Eliminated the 4 MiB CPU VRAM shadow buffer and redundant copies with exact 256-byte block
    dirty tracking, UMA cached `HostUpload` memory preference, and x86_64 non-temporal streaming
    staging (`MOVNTDQ` + `SFENCE`), plus coalesced non-overlapping `DrawRuns`.
  - Added dirty depth-target (`zb_meta`) VRAM synchronization when sampled as a texture, CPU
    VRAM write invalidation of overlapping depth targets, and exact exclusive bottom-edge line
    tracking in `note_drawn_lines` (preventing stale depth overwrites and redundant full-screen
    depth/RT sync stalls).
  - Expanded the Linux DMA-BUF zero-copy streaming ring to 5 slots with adaptive 1-to-2 frame
    pipelining (`set_dmabuf_pipeline_depth`) and process-wide monotonic slot IDs, eliminating
    CPU/GPU bubbles on uneven 30 Hz frames and slot-ID collisions across power cycles.
- **EE/VU dynamic recompilers and zero-copy DMA/GIF/VIF pipeline (`ps2-ee-jit`, `ps2-vu-jit`,
  `ps2-bus`, `ps2-vif`, `ps2-gif`, `ps2-core`):**
  - Fixed `FAST_UCAB_RAM` detection for `0x3010_0000..0x3200_0000` (guarding the unmapped first
    1 MiB window) and active-window fastmem page protection.
  - Added `x86_64` VU write-back VF/VI register allocation, zero-marshalling VU0 fast entry,
    precomputed `entry_reads` hazard masks, branchless SSE2 `CLIP`, inline `FSAND`/`FSOR`/`FSEQ`,
    out-of-line EE `COP2` fallback stubs, and self-loop GPR register allocation across inline
    `COP1`/`COP2`/`LQC2`/`SQC2` loops.
  - Added opt-in `Machine::set_fast_math(bool)` (active in live JIT play; exact by default in
    `Machine`/`EeJit`/`VuJit`) enabling AVX2/FMA3 VU arithmetic with `exp == 0xFF` guards, wide
    VF XMM allocation, inline VU1 `XGKICK` streaming, direct SSE2 EE `COP1`/`COP2` ops, backward
    intra-block `COP2` dead-flag elision, and non-interleaved VU1 execution.
  - Eliminated intermediate DMA/GIF/VIF copies with direct `IMAGE` VRAM writes, hot LIFO staging
    buffer recycling, and direct-slice `VIF1` `DIRECT`/`DIRECTHL` streaming to `GIF` PATH2.
- **Built-in BIOS and memory cards (`ps2-bios`, `ps2-sio2`, `ps2-core`):**
  - Fixed `rom0:PADMAN` multi-port VBlank DMA, pad metadata, and mode RPC replies, and fixed IOP
    `SIF1` channel 10 IRQ-context dispatch, timer ticking during IRQs, and `LOADCORE`/`SIFCMD`
    races.
  - Implemented IOP-to-EE SIF RPC (`SIFCMD` / `sceSifCallRpc` from IOP) so IOP services can
    invoke EE RPC servers cleanly.
  - Fixed PS2 8 MB memory card superblock `card_type`/`card_flags` offsets to Sony standard
    `0x150`/`0x151` with valid Hamming ECC (`card_flags = 0x2B`) in both `ps2-sio2` and
    `rom0:MCMAN`, and added automatic in-place migration of legacy memory card images on load.
- **Live core audio pacing, soft reset, and power cycle (`apps/ps2emu`, `ps2-core`):**
  - Updated `FrameClock` and `worker_loop` to skip `show_after` presentation delays whenever the
    audio buffer is below target, reset `show_after` on fill-mode entry, and tighten fill
    recovery, eliminating consistent timed audio underruns under load.
  - Hardened `Machine::reset`, `Ps2Console::reset`, `load_state`, and `turn_off` / `Drop`
    (`shutdown_resources`): brings the graphics thread home, resets `VIF0`/`VIF1` timestamps and
    `SIO2` protocol state while preserving memory card flash, clears stale wait-loop/IOP caches,
    avoids mixing CPU pixels into DMA-BUF streams, and tears down Vulkan/DMA-BUF/worker resources
    cleanly before replacement consoles start.

See [Performance](performance.md) for measured hardware benchmarks and [Status](status.md) for
subsystem details.

## 0.1.0 - Alpha baseline

First standardized 0.1.0 alpha baseline release of ps2emu, a from-scratch PlayStation 2 emulator
in Rust with its own built-in BIOS (`ps2-bios`), exact 1x software GS, Vulkan 1.1 hardware GS
(`ps2-gs-vk`), and native `x86_64` and `AArch64` EE/VU/IOP dynamic recompilers. No console BIOS
dump is required: your own game disc or ELF is the only file needed.

### Highlights

- **Core and hardware subsystems (`crates/ps2-core` and subsystem crates):** Emotion Engine (R5900,
  MMI, COP0 with `PCCR`/`PCR0`/`PCR1` cycle counters, 48-entry TLB, visible I/D caches, PS2
  single-precision COP1, and COP2/`LQC2`/`SQC2` VU0 macro wiring), EE bus/DMAC/INTC/timers
  (including `DmaPeers::tte_ready()` and zero-copy `VIF0`/`VIF1`/`GIF` streaming), GIF PATH1/2/3
  arbiter, exact 1x Graphics Synthesizer software renderer (`ps2-gs`), Vulkan 1.1 hardware GS
  renderer (`ps2-gs-vk`, `1x` to `8x` internal resolution, dedicated MTGS worker thread, 3-tier
  `EDS1`/`EDS3` dynamic state, persistent `VkPipelineCache` across Linux/Windows/macOS/Android,
  macOS/iOS MoltenVK portability, FXAA, up to `16x` anisotropic filtering, `Bob`/`Blend`/`Weave`
  deinterlacing, zero-copy Unix `Screen::share`, and pipelined 4-slot Linux DMA-BUF zero-copy
  streaming over `forge-c` ABI 0.5), VU0/VU1 (full upper and micro-mode lower
  32-bit binary decode, VU1 EFU, `XGKICK`, and `CTC2 $31` `CMSAR1` VU1 launch), VIF0/VIF1, IOP
  (`forge-r3000` verified at 55,000 / 55,000 on `SingleStepTests/r3000`, DMAC, INTC, timers), SIF,
  CD/DVD drive with ISO 9660 and UDF readers, 48-voice SPU2 (BRR ADPCM, ADSR, 4.12 fixed-point
  pitch interpolation, hardware mixing/sweeps, normal DMA, and AutoDMA), SIO2 DualShock 2
  (analog pressures and two rumble motors) and 8 MB memory cards (8 KB FIFOs, strided DMA,
  multi-page transfers), IPU MPEG-1/2 `IDEC`/`BDEC`/`VDEC` FMV decoding, and atomic 13-section
  versioned savestates.
- **Native `x86_64` and `AArch64` dynamic recompilers (`ps2-ee-jit`, `ps2-vu-jit`, `ps2-iop-jit`):**
  Built on `forge-jit-memory` for Linux, macOS Apple Silicon (`MAP_JIT`), Windows (`x86_64` and
  ARM64), Android (`arm64-v8a`), and iOS (`x86_64` SSE2 and native `AArch64` + 128-bit NEON
  backends with direct block chaining, 2-level SMC bitmaps, write-back GPR/VF register allocation,
  and bit-exact lockstep differential tests against all three interpreters).
- **Built-in BIOS (`ps2-bios` Stage 3 complete):** Deterministic 4 MB ROM image
  (`ROMDIR`/`EXTINFO`/`ROMVER`), `SYSTEM.CNF` parser, shared EE/IOP boot sequence with SIF sync,
  `UDNL`/`IOPRP` IOP reboot, standalone `rom0:OSDSYS` disc/ELF launcher, EE kernel syscalls
  (threads, semaphores, INTC/DMAC queues, `LoadExecPS2`/`ExecPS2`, SIF DMA), 20 boot-resident IOP
  kernel/service IRXs (including `LOADCORE`, 6-table `THREADMAN`, `INTRMANI`, `DMACMAN`,
  `TIMEMANI`, `SYSCLIB`, `VBLANK`, `IOMAN`, `STDIO`, `CDVDMAN`, `CDVDFSV`, `MODLOAD`, `SIFMAN`,
  `SIFCMD`, `LOADFILE`, `FILEIO`), on-demand `rom0:` modules (`SIO2MAN`, `PADMAN`, `MCMAN`,
  `MCSERV`, `LIBSD`, `SDRDRV`), pinned `ps2autotests` (EE 55 / 55 clean exits and 55 / 55 exact;
  IOP 23 / 23 clean exits and 23 / 23 exact through `-- TEST END`), and opt-in developer boundary
  comparison (`apps/ps2emu-dev --features firmware`).
- **Front ends, controller art, and cross-platform packaging:** Standalone `apps/ps2emu`
  (`Pace::Own` live core, DualShock 2 mapping, 11 flat settings, 8 MB memory card persistence
  preserved across savestates, Linux desktop entry), pure `forge-c` v0.2 shared library
  (`apps/ps2emu-core` with embedded black DualShock 2 controller SVG, 24-hotspot layout TOML, and
  canonical title identification), unattended lab runner (`apps/ps2emu-lab`), and release
  packaging across Linux (glibc/musl, `x86_64`/`aarch64`), Android (`arm64-v8a`), macOS Apple
  Silicon (`arm64` with bundled MoltenVK and `packaging/macos/ps2emu.entitlements`), and Windows
  (`x86_64` portable zip with static MSVC CRT).
- **Speed and exactness:** VIF1, VU1, the GIF and the front half of the GS run on a thread of their own
  beside the EE, which waits for it when a program asks for its state
  ([architecture](architecture.md)). Compiled code skips waits that come back to the same state, tests an
  address once for each base register, and drops the oldest part of a full code memory instead of all of it.
  Vertices and VRAM pages are written straight into the GPU's buffers. Compiled VU sums give the console's
  numbers, and the EE's FPU adds by the same rule. Savestates with the Vulkan renderer hold the color and Z
  that were drawn, and blending, texture color and fog follow the documented formulas ([GS](hw/gs.md)). The app starts frames on an even clock that
  follows the sound device. Measured results are in [Performance](performance.md).
- **Tests that anyone can repeat:** `tools/autotests.py` compares all 78 `ps2autotests` programs with the
  console's recorded output, compiled and interpreted, and `tools/motion.py` finds fields that do not follow
  from the ones around them ([Development](development.md)).

### Known limitations

- SPU2 reverb, intra-page GS VRAM/CLUT swizzle, and remaining commercial-disc BIOS RPC edge cases
  are still under development.
- WebAssembly support remains deferred until interpreter speed is measured.

See [Using ps2emu](using.md), [Status](status.md), [Features](features.md),
[Architecture](architecture.md), [Releasing](releasing.md), and [Roadmap](../ROADMAP.md).
