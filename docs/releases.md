# Releases

Release notes for versioned releases of ps2emu, newest first. Update this page on `main` with a
`## <version>` section before cutting a version tag with `./harness release ps2emu <version>`.
Per-game test outcomes live in the
[compatibility database](https://emuforge.org/emulators/ps2emu/compatibility/), never here.

## 0.2.2 - Vulkan upload buffer and device leak fix

Bugfix release on the `0.2.x` line fixing a severe Vulkan host-visible upload buffer and `VkDevice`
leak in `ps2-gs-vk`, plus shared `forge` `068ffbc` resource cleanup.

### Highlights

- **Vulkan GS upload buffer and device teardown fix (`ps2-gs-vk`, `ps2-gs`):**
  - Fixed `VulkanGsBackend::submit_batch_async()` to check `self.batch.is_empty()` before calling
    `take_batch()`, stopping empty async flushes (such as render-target or depth-buffer height
    growth) from dropping `FrameBatch`es holding ~7.25 MB of lent host-visible Vulkan upload
    buffers (`VRAM`, vertex, index, and metadata buffers).
  - Capped recycled batches in `GpuWorker` and retired excess or unsent lent upload buffers cleanly
    so `VkContext::lent` returns to zero on shutdown and `vkDestroyDevice` / `vkDestroyInstance`
    always run (previously leaving gigabytes of `/dev/nvidiactl` mappings and Vulkan driver threads
    behind after closing a PS2 game in multi-system front ends).
  - Added `Drop` handling in `BackendSlot` to close any open `TriangleLane` borrow back into the
    backend before teardown.
- **Shared `forge` `068ffbc` resource cleanup (`forge-app`):**
  - Updated the `emuforge/forge` pin to `068ffbc7` to reuse a single long-lived `gilrs` gamepad
    subsystem across sessions and pause-menu opens, release imported GPU interop / DMA-BUF /
    `AHardwareBuffer` / Metal buffers before core teardown, and trim glibc malloc arenas on Linux
    after a game ends.

### Documentation

- [Overview](overview.md) | [Using ps2emu](using.md) | [Status](status.md) |
  [Features](features.md) | [Architecture](architecture.md) | [Savestates](savestates.md) |
  [Releasing](releasing.md)
- Live per-game test results: [compatibility database](https://emuforge.org/emulators/ps2emu/compatibility/)

## 0.2.1 - Hardware accuracy, BIOS coverage, Vulkan GS, ARM64/x86_64 JIT, and platform stability

Maintenance and milestone cut on the `0.2.x` alpha/work-in-progress line (keeping the in-development
status notice in `README.md`) bringing 89 commits of built-in BIOS expansion, hardware accuracy
fixes, Vulkan 1.1 GS correctness and throughput improvements, `x86_64` and `AArch64` JIT
optimizations, v5 DVD CHD disc support, and zero-copy mobile/desktop presentation upgrades. No
console BIOS dump is required: your own game disc (`.iso`, `.cue`, `.chd`) or `.elf` executable is
the only file needed.

### Highlights

- **Built-in BIOS (`ps2-bios`) and disc/ELF loading (`ps2-core`, `forge-disc`):**
  - Expanded EE kernel syscalls and boot handling: preserved `k1`/`gp` across syscall/exception
    boundaries, added `0Dh..0Fh` exception vector support, EE alarms, `7Ch` `Deci2Call`, `SetGsCrt`
    and `SetSyscall` patch dispatch alignment, 0-based `40h` `CreateSema`, `3Ch` `SetupThread`
    argument alignment, uncached KSEG1 kernel tables, `LoadExecPS2` staging fixes, and `BOOT2`
    `argv` passing.
  - Expanded IOP kernel and `rom0:` service modules: added `HEAPLIB v0101`, `IOMAN v0104` (with
    path/handle caching and `getstat`), `MODLOAD 12h..17h` (with multi-`HI16` ELF relocation and
    guards), `LOADFILE 07h..0Ah` (with version wildcard handling), `IOPHEAP fno 3..4`, `UDNL`
    version parsing and memory reclaim, `THREADMAN` `STATE_TH_MAX_TID` scheduler scan bound,
    `TIMEMANI` rearm, `VBLANK` DMA polling stall fix, async `SIFMAN 07h`, and blocking `SIFCMD`
    IOP-to-EE RPC yielding via `thsemap`.
  - Broadened disc, controller, sound, and memory card module coverage: early-SDK and retail
    `CDVDFSV` (`80000596h`, 292-byte and 300-byte `SearchFile`, `ReadChain`, `sceCdStream`, and
    unaligned read staging), serialized `CDVDMAN` N-commands across `DelayThread` yields with
    directory caching, legacy and retail `FILEIO` support, `SIO2MAN 19h`/`33h`, `PADMAN` SDK 1.5
    and 2.x support, `LIBSD` IRQ/DMA sizing and switch ID fixes, `SDRDRV` exports, and
    `MCMAN`/`MCSERV` `McGetEntSpace` path resolution, slot probe guards, and `McGetDir`
    continuation.
  - Added EE scratchpad `PT_LOAD` segment loading and two-pass overlapping ELF segment loading in
    `ps2-core`, and updated the `emuforge/forge` pin to `33bd5a57` for v5 DVD CHD disc support and
    the shared GPU picture ring.
- **Hardware accuracy and versioned savestates (`ps2-vu`, `ps2-ee`, `ps2-iop`, `ps2-spu2`,
  `ps2-vif`, `ps2-gif`, `ps2-gs`):**
  - Emulated the VU 1-cycle integer-write-to-conditional-branch delay hazard (`VU  ` savestate v2)
    and pipelined `FSSET` sticky-Status writes through the 4-cycle FMAC writeback pipeline (`VU  `
    savestate v3) across both the interpreter and `x86_64`/`AArch64` VU JITs.
  - Added the 1 KB IOP fast scratchpad at `1F800000h..=1F8003FFh` (`IOP ` savestate v2) and
    next-IOP-cycle external IRQ wakeup so widening the default IOP slice never delays hardware
    IRQs.
  - Gated SPU2 `IRQA` interrupts on `ATTR` bit 6 (`IRQ_ENABLE`), scheduled active-voice BRR block
    `IRQA` events, fixed `ENDX` clear semantics, and added `PMON`/`NON`/`ESA` (`SPU2` v4) and
    per-core effect/reverb plus global SPDIF register readback storage (`SPU2` v5).
  - Fixed EE VIF0 catch-up before COP2, page-straddling branch compilation, unhandled TLB refill
    halting, VIF1 `FLUSHA` gating on masked PATH3, EE-side VIF1/GIF EOP state tracking, and
    software GS scanline texel buffering for self-overlapping textured sprites.
  - All bumped savestate sections (`VU  ` v3, `IOP ` v2, `SPU2` v5) keep full backward-compatible
    loaders for older states.
- **Vulkan 1.1 hardware GS (`ps2-gs-vk`) and platform presentation (`apps/ps2emu`):**
  - Executed whole-page non-overlapping `TRXDIR=2` local-to-local VRAM copies directly on the GPU
    (`FrameCmd::VramLocalCopy`) while syncing GPU VRAM back to CPU VRAM on sub-rect, overlapping,
    or format-converting fallbacks.
  - Added dynamic render-target height growth past 512 lines (with clean height reset on reload)
    and VRAM resync on format reinterpretation.
  - Added `REGION_CLAMP` sub-rect caching, coalesced non-overlapping self-sampling strips,
    zero-alpha RGB no-op texture-fetch stripping, an expanded 512-entry pooled `VkImage` texture
    cache keeping small streaming textures cached, O(1) same-state `on_draw` fast paths, specialized
    1-pass progressive/Bob `deinterlace.comp` sampling in `SHADER_READ_ONLY_OPTIMAL` with direct
    strided/UMA readback, `FxHashMap`, ARM64 hardware CRC32C CLUT hashing, lazy VRAM WAR and
    batched RT/VRAM sync barriers, and trimmed fallback startup pipeline prewarm across
    `DepthDynamic`/`Baseline` drivers (NVIDIA, Mali, MoltenVK).
  - Added zero-copy `forge-gpu-picture` shared picture rings on Android (`AHardwareBuffer`) and
    macOS, Android ADPF `PerfHints` across worker, app, GS, and VU1 threads (removing hard core
    pinning), and fixed shared Vulkan ring synchronization across reset, `load_state`, and
    interrupted pacing waits.
- **Native `x86_64` and `AArch64` dynamic recompilers, IPU, DMA, and scheduler (`ps2-ee-jit`,
  `ps2-vu-jit`, `ps2-iop-jit`, `ps2-bus`, `ps2-vif`, `ps2-gif`, `ps2-ipu`, `ps2-gs`, `ps2-core`):**
  - **`x86_64` JITs:** added a zero-Rust direct EE->VU0 assembly bridge, an 8-register write-back
    COP1 FPR allocator (`Xmm8..Xmm15`), inline SSE2 COP1 `DIV`/`SQRT`/`RSQRT` and COP2
    `VDIV`/`VSQRT`/`VRSQRT` with deferred `VWAITQ`/`Q` commit, fused unaligned load/store pairs
    across RAM/scratchpad/uncached accesses, pinned `R14`/`R15` register block exits, inline
    fast-math algebraic EFU ops in SSE2, and generalized VU0 `release_at_end` including
    non-stalling FDIV.
  - **`AArch64` JITs:** added a per-block and self-loop COP1 FPR/ACC register allocator
    (`V16..=V27`), fast-math for EE COP1 FMAC and VU0/VU1 plus inline VU1 `XGKICK` streaming,
    inline COP1 `DIV`/`SQRT`/`RSQRT` and COP2 `VCLIP`/`CFC2`, fused unaligned load/store pairs,
    deferred `VCALLMS` fusion, lazily hoisted COP2 NEON constants (`V28..=V31`), hoisted fastmem
    base guards and `VU_FPCR` scope, `tbz_far` long-range cold-stub branches, and static
    MAC/Status sticky tracking with O(1) idle FDIV drain.
  - **Core, DMA, VIF, GIF, IPU, software GS, and IOP:** added planar BT.601 CSC and bulk IPU FIFOs,
    pre-tracked runnable DMAC mask, inline SPR DMA, widened direct `ToPeer` and bulk `FromPeer`
    DMAC bursts, division-free IOP `Timer::advance` and DMAC `channel_on_turn`, zero-copy VIF1 FIFO
    borrow with O(1) refill math and vectorized stride-1 / hoisted strided unpacks, generalized
    NOP-padded GIF vertex and `A+D` layouts, specialized software GS raster and 64-byte column
    multi-row swizzle fast paths, `WatchMode::FinishOnly` (`FINISH_LAG = 32`) gfx pipeline overlap,
    widened `DEFAULT_IOP_SLICE = 32_768`, bounded L2-hot gfx staging pools, cached
    `spu2.next_event`, `(phys, insn_pc)` IOP MMIO poll fast-forward keying, and improved JIT
    savestate reload determinism.
- **Developer tools and lab (`apps/ps2emu-dev`, `apps/ps2emu-lab`):**
  - Preserved completed sweep progress in `ps2emu-lab` across interrupted or resumed runs and
    accelerated `ps2emu-dev --features firmware compare` with 4 KiB dirty-page tracking and
    `--max-calls-per-entry`.

### Published platforms and packaging

Published with clean stable filenames, `SHA256SUMS`, and GitHub build provenance attestations
([Releasing](releasing.md)):

- **Linux (`x86_64` and `aarch64`, glibc 2.28+ and musl):** standalone AppImage, `.tar.gz`,
  pure `forge-c` live core (`-core.zip`), and unattended `ps2emu-lab` tarball.
- **Android (`arm64-v8a`):** signed APK (`org.emuforge.ps2emu`) and pure `forge-c` Android core.
- **macOS (`arm64`, Apple Silicon, macOS 12+):** ad-hoc signed `ps2emu.app` bundle with bundled
  MoltenVK and pure `forge-c` macOS core.
- **Windows (`x86_64`):** portable zip (static MSVC CRT) and pure `forge-c` Windows core.

### Known limitations

- `ps2emu` remains an alpha / work-in-progress emulator; features, performance, and compatibility
  continue to evolve rapidly.
- SPU2 reverb DSP, intra-page GS VRAM/CLUT swizzle tables, multitap subcommands, MagicGate `F0h`
  XOR, and remaining commercial-disc BIOS RPC subfunctions are still in progress.
- On `AArch64` compiled mode, two `ps2autotests` VU tests (`vu/lower/fdivdelay.elf` and
  `vu/games/triace.elf`) remain known entries in `tools/autotests.py` (interpreted mode and
  `x86_64` compiled mode match all 55 EE and 23 IOP tests through `-- TEST END`).
- WebAssembly remains deferred until interpreter speed is measured; iOS packaging is not enabled in
  CI yet.

See [Using ps2emu](using.md), [Status](status.md), [Features](features.md),
[Architecture](architecture.md), [Performance](performance.md), [Savestates](savestates.md),
[Releasing](releasing.md), and the
[compatibility database](https://emuforge.org/emulators/ps2emu/compatibility/).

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
