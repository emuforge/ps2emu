# Performance

This page records verified, bit-exact interpreter, scheduler, x86_64 JIT, pipeline, and GS/Vulkan
optimizations in `ps2emu` and their measured impact on `ps2emu-dev run`. Every change is verified
to keep per-frame state and savestate reload (`ps2emu-dev reload`) bit-identical.

The numbered rounds describe the code of the commits that they name. Later rounds have replaced parts of
it; [the architecture](architecture.md) and [the hardware pages](hw/README.md) say how it works now. The newest totals
are in [Whole-app CPU time](#whole-app-cpu-time-9126e90-to-034994d).

## Measurement setup

- **Host:** Linux `x86_64`, AMD Ryzen 9 5950X (single-threaded core loop).
- **Build:** `cargo build --release -p ps2emu-dev` (default workspace `release` profile).
- **Command:** `ps2emu-dev run <disc.iso> --bios --frames N` (reports CPU microseconds per frame as
  `us` and final EE main RAM hash as `ram`), paired with `ps2emu-dev core` and `ps2emu-dev reload`
  to confirm bit-exact parity.

## Interpreter, scheduler, and GS optimization rounds

Five bit-exact optimization rounds were applied to the Emotion Engine interpreter (`ps2-ee`), EE
bus (`ps2-bus`), IOP timers and DMA scheduler (`ps2-iop`, `ps2-core`), and 1x GS software
rasterizer (`ps2-gs`):

1. **EE software TLB cache, fast RAM slice, batched `run_slice`, O(1) idle skip, cached DMAC
   runnable state, and division-free IOP timers (`ps2-types`, `ps2-ee`, `ps2-bus`, `ps2-iop`,
   `ps2-core`):**
   - Added a non-serialized 256-entry direct-mapped 4 KB `TlbCache` on `Ee` keyed by
     `Cop0::tlb_ctx_key()` (`Status.{KSU,EXL,ERL}`, `EntryHi.ASID`, `Config.K0`, and a
     non-serialized `tlb_version` incremented on `tlbwi`/`tlbwr`/reset).
   - Added `EeBus::fast_ram` / `fast_ram_mut` direct 32 MB RAM slice access and a non-serialized
     `CachedBool` on `ps2-bus` to avoid scanning all 10 DMAC channels on every RAM access and
     `next_event` query.
   - Replaced 128-bit software division (`__udivti3`) in `ps2-iop` `Timer::advance` and
     `next_event_iop` with `u64` and power-of-2 shift fast paths.
   - Added `Ee::run_slice` with an O(1) idle-loop skip (`beq $zero, $zero, -1; nop` and
     `j self; nop`) that advances `COP0.Count` and `COP0.Random` identically to single-stepping.
2. **IOP peer-DMA readiness check before waking IOP (`ps2-iop`, `ps2-sif`, `ps2-cdvd`, `ps2-spu2`,
   `ps2-sio2`, `ps2-core`):**
   - `Iop::next_event` previously woke the IOP every 8 EE cycles whenever an idle-armed channel
     (such as `SIF1` with `CHCR.START = 1` and an empty FIFO) was active, triggering over 600,000
     scheduler catch-ups per frame.
   - Added pure `&self` peer DREQ readiness checks (`iop_dreq_ready`, `dma_dreq_ready`,
     `core_dma_dreq_ready`, `dma_in_ready`/`dma_out_ready`) and `Iop::next_event_with_dreq`,
     cutting scheduler wakeups by roughly 32x with zero non-serialized state.
3. **Inline KSEG0/KSEG1 translation, 1-slot fetch page cache, NOP and `tick_one` fast paths
   (`ps2-ee`):**
   - Handled unmapped KSEG0/KSEG1 addresses inline before touching `TlbCache`, kept the active 4 KB
     instruction fetch page in registers inside `run_slice`, and fast-pathed `raw == 0` (`NOP`)
     with a specialized single-cycle `tick_one()`.
4. **Stop-PC support in `Ee::run_slice` and complete `signals_dirty` tracking (`ps2-ee`,
   `ps2-core`):**
   - Enabled the batched `run_slice` loop for BIOS-booted runs (which carry `exit_pc` /
     `stop_pc`) using a bottom-checked loop matching exact single-step deadline semantics, and
     tracked `signals_dirty` across all non-ROM `BusView` accesses.
5. **Division-free GS VRAM address calculation, hoisted `ShadeState`, and skipped unnecessary
   FB/Z VRAM reads (`ps2-gs`):**
   - Replaced runtime integer divisions and modulos in `vram::pixel_location` and
     `texture::wrap_coord` with exact power-of-2 bit shifts and masks.
   - Hoisted per-primitive `Tex0Config`, `TestConfig`, scissor, framebuffer, Z-buffer, fog, and
     blend parameters into a `ShadeState` struct decoded once per primitive in `raster.rs`.
   - Deferred destination framebuffer reads until after depth testing (skipping them completely
     when `DATE`, alpha blending, partial `FBMASK`, and alpha-keep are inactive) and skipped
     Z-buffer VRAM reads for `ZTST = NEVER` / `ALWAYS`.

## Measured results

Measured on Soulcalibur II (`SLUS_206.43`, NTSC-U) booted through built-in `ps2-bios` on this
host:

| Workload | Before optimizations | After Rounds 1 to 5 | Parity check |
|---|---:|---:|---|
| 120 frames headless (pre-UDNL baseline build) | `252,892.89 us/frame` (3.95 fps) | `38,097.33 us/frame` (26.25 fps, **6.64x**) | 60/60 `core` frames and `reload` bit-identical |
| 120 frames headless (unified Stage 3 BIOS with full `UDNL` `IOPRP250.IMG` reboot) | `208,756.82 us/frame` (4.79 fps, stalled pre-UDNL fix) | `67,559.08 us/frame` (14.80 fps, full boot to main loop) | `reload --frames 120`: 60/60 post-load frames identical |
| 250 frames headless (unified Stage 3 BIOS, active GS + IOP `CRI_ADXI`/`NUSOUND`) | not measured | `89,097.78 us/frame` (11.22 fps) | deterministic single-threaded run |

## JIT, pipeline, and Vulkan gameplay optimization rounds

Additional verified optimization rounds targeting real-time 60 fps 3D gameplay (Soulcalibur II
`SLUS_206.43`, 80,000+ vertices/frame, lockstep 60 fps internal presentation):

6. **Cycle-accurate DMAC/VIF1/VU1 lockstep (`ps2-bus`, `ps2-vu`, `ps2-vu-jit`, `ps2-core`):**
   - Added `DmaPeers::wait_for_dreq`, `Vu::catch_up_until_vif_ready`, and
     `VuJit::catch_up_with_path1_bytes_sink_until_vif_ready` so `DMAC CH1 -> VIF1 -> VU1` resumes
     within the same DMA slice instead of throwing away ~900+ EE cycles on every `MSCAL` or FIFO
     stall, cutting per-frame `VIF1` DMA time from 7.28M to 3.08M EE cycles and locking internal
     rendering at 60 fps with zero bone-matrix tearing.
7. **Single-CB Vulkan rendering, draw-state caching, and 1-frame async pipelining (`ps2-gs`,
   `ps2-gs-vk`, `apps/ps2emu`):**
   - Consolidated VRAM copies, RT uploads, draw passes, RTT downsamples, depth syncs,
     deinterlacing, and FXAA into one command buffer per frame (`fl = 1`).
   - Added a cache of the last draw key, and a 512-bit `dirty_rt_pages` bitmask in
     `VulkanGsBackend::on_draw`.
   - Added double-buffered `FrameSlot` async GPU submission (`render_display_pipelined`) in
     `VulkanGsBackend` and `Ps2Console` so frame N GPU rasterization overlaps frame N+1 CPU
     emulation.
8. **VU-JIT register pinning, XGKICK/GIF/GS vertex batching, VIF1 bulk unpack, and scanline VRAM
   swizzle (`ps2-vu-jit`, `ps2-vu`, `ps2-gif`, `ps2-gs`, `ps2-vif`, `ps2-bus`, `ps2-core`,
   `ps2-cdvd`):**
   - Extended `ps2-vu-jit` x86_64 assembler to `Xmm0..Xmm15`, pinned `ACC` and float sanitize masks
     in `Xmm8..Xmm11`, and added per-block lane-exact `SanTrack` to omit redundant float
     sanitization.
   - Added contiguous VU1 memory streaming (`XgKickPipe::stream_direct_bytes` ->
     `Gif::feed_path1_bytes`) and cached `DrawAttrs` on `Gs`. Vertices go straight into the GPU's
     buffer since `034994d`.
   - Added single-shot VU0 interlock catch-up (`EeBus::exec_cop2_with_limit`), hoisted per-scanline
     swizzle math in `ps2_gs::transfer::write_hwreg_qwords`, specialized unmasked `bulk_unpack_direct`
     and `NOP` skipping in `ps2-vif`, and wired `Cdvd::fast_disc` to the `disc_speed` setting.

9. **Wide JIT dispatch tables, 256-byte Vulkan VRAM diffs, direct GIF/DMAC batching, and O(1)
   clock shifts (`ps2-ee-jit`, `ps2-iop-jit`, `ps2-gs-vk`, `ps2-bus`, `ps2-gif`, `ps2-iop`,
   `ps2-core`):**
   - Widened EE (`1 << 20`) and IOP (`1 << 19`) direct-mapped JIT dispatch tables and replaced
     64-bit divisions in clock conversions with O(1) bit shifts.
   - Switched Vulkan VRAM dirty tracking to 256-byte granularity, cutting Character Select VRAM
     upload volume by 38% (`1,904 KB/frame -> 1,173 KB/frame`).
   - Added direct GIF PATH3 forwarding, wider EE DMAC bursts, and 64-word IOP DMA bursts, cutting
     90-frame Soulcalibur II Character Select retired instructions from `14.90B` to `14.34B`
     (`-552M` instructions).
10. **MMIO status-poll fast-forward for EE and IOP JITs (`ps2-ee-jit`, `ps2-iop-jit`):**
    - Added O(1) fast-forward for unchanged MMIO status-polling spin loops in both JITs to eliminate
      disc-loading CPU spikes without changing observable timing or RAM state.
    - Cut Soulcalibur II cold-boot disc loading (`frames 0..45`) by **40.3%**
      (`15.69B -> 9.37B` retired instructions, `-6.32B` instructions) with bit-for-bit identical
      EE RAM hash.
11. **Lazy IOP timers, multi-register IOP poll fast-forward, and 32 KB multi-sector `CDVDFSV`/`CDVDMAN`
    streaming (`ps2-iop`, `ps2-iop-jit`, `ps2-bios`):**
    - Deferred IOP timer updates inside `IopBusView` until `cached_timer_ev` is reached, a timer or
      INTC register is touched, or the slice ends (eliminating `22.3%` `advance_hw_to` overhead
      seen in live profiling), and aligned `IopBusView::next_event` DMA bursts to 64 words.
    - Extended `ps2-iop-jit` MMIO poll fast-forward from 1 register to a 4-register poll set (plus
      SIO2 and SPU2 status registers) so multi-register status-polling loops fast-forward in O(1).
    - Upgraded `CDVDMAN` `06h` to issue one multi-sector N-command per read with a 4x-unrolled
      sector copy, and `CDVDFSV` `sceCdRead`/`StRead` to stage up to 16 sectors (32 KB) per
      `CDVDMAN` + `SIFMAN` transfer. Cut 250-frame Soulcalibur II cold boot average from
      `8.41 ms/frame` to `2.83 ms/frame` and kept Character Select disc-streaming frames under
      `1.35 ms/frame` CPU time.
12. **Zero-copy DMAC/VIF1 streaming, monomorphized bus peers, and fast GIF PATH1 (`c9f5e85`;
    `ps2-bus`, `ps2-vif`, `ps2-gif`, `ps2-core`):**
    - Replaced `&mut dyn DmaPeers` dynamic dispatch with generic `P: DmaPeers + ?Sized`
      monomorphization across `dmac::advance` and its helpers, and added `transfer_bytes_to_peer`
      + `Vif::push_bytes_fast` to stream RAM/SPR slices directly into the VIF FIFO without
      intermediate `Qword` copies.
    - Added inline zero-action VIF command decoding (`NOP`, `STCYCL`, `OFFSET`, `BASE`, `ITOP`,
      `STMOD`, `STMASK`, `STROW`, `STCOL`, and `UNPACK` headers), uniform-`STMASK` `bulk_unpack_direct`
      fast paths, `catch_up_vif_to_presynced`, and specialized `GIF` PATH1 `PACKED` (`STQ`/`RGBAQ`/`XYZ2`/`XYZF2`)
      and `A+D` loops.
    - Preserves identical output because every inline command, uniform-mask guard (requiring
      identical mask/COL across cycles), and PATH1 loop matches the scalar stepped paths
      byte-for-byte (verified by differential unit tests in `ps2-vif`, `ps2-bus`, and `ps2-gif`).
13. **O(1) VU FDIV drain, VU1 self-loop/VF pinning, and inline SSE2 COP1/COP2 (`309c797`;
    `ps2-vu`, `ps2-vu-jit`, `ps2-ee`, `ps2-ee-jit`):**
    - Added O(1) idle `FdivPipe` drain in `Vu::catch_up` and `VuJit::catch_up_inner` (cutting
      VU0 JIT interpreter fallback cycles by 99.98%, from `6,161,931` to `1,024`), monomorphized
      `catch_up_inner<const IS_VU1: bool, F>`, added VU1 self-loop back-edge chaining and
      read-only FMAC VF pinning (`Xmm12..Xmm15`), and fixed a pre-existing EFLAGS clobber on
      conditional branches targeting `tpc = 0`.
    - Inlined scalar SSE2 COP1 arithmetic (`ADD.S`, `SUB.S`, `MUL.S`, `ADDA.S`, `SUBA.S`,
      `MULA.S`, `MADD.S`, `MSUB.S`, `MADDA.S`, `MSUBA.S`, `CVT.W.S`, `CVT.S.W`, `MAX.S`, `MIN.S`)
      with exact PS2 IEEE-deviation guards falling back to `jit_cop1_helper`. Since `27742e3` one test
      of the result stands for most of them (exponent 255, overflow, underflow). Also added
      `mac_to_status_lut` and inline COP2 `VMAX*`/`VMIN*`/`VITOF*`/`VWAITQ`.
    - Preserves identical output because every guard falls back to the exact bit-level helper on
      edge cases (verified across 7,406 COP1 edge-case checks and VU0/VU1 differential JIT tests).
14. **Quadword-batched VU1 unpack, DMAC channel caching, and fast VIF tag/COP2 path (`f245ac5`;
    `ps2-vif`, `ps2-bus`, `ps2-core`):**
    - Switched `Vif::bulk_unpack_direct` to `as_chunks_mut::<16>()` with a bounds-check-free
      `[[u8; 16]; 1024]` fast path for 16 KB VU1 memory, added quadword-batched `V4_16` (2x) and
      `V4_8` (4x) loops, early-exited `catch_up_direct` on empty UNPACK FIFO, and added
      `Vif::transfer_tag_upper_fast` for pre-synced callers.
    - `dmac::advance` stays on one channel across data, TTE, and source-tag steps until its turn on
      the bus is over (without an end when no other channel can run), and
      narrowed VU1 `FBRST`/`start` checks in `BusView::exec_cop2` to `CTC2` registers 28 and 31.
    - Preserves identical output because all 16 KB VU1 unpack paths and `transfer_tag_upper_fast` are verified against
      stepped `catch_up` / `transfer_tag_upper` in `ps2-vif` unit tests.
15. **2-way static branch chaining, hoisted block guards, fast code bitmap, and inline `VFTOI`
    (`ae601e9`; `ps2-ee-jit`, `ps2-vu-jit`, `ps2-vu`):**
    - Added 2-way static direct branch chaining (`emit_chain_dispatch_pair`) in both EE and VU
      JITs so taken and fallthrough paths use dedicated monomorphic jump slots, omitted debugger
      stop-PC checks when inactive (`compiled_no_stop_pc`), hoisted per-block invariant
      `CU1`/`CU2`/`COP0`/`KUSEG` guards, replaced memory-operand `bt` with register `bt` on the
      32 MB RAM code-page bitmap, and inlined SSE2 `VFTOI0/4/12/15` with exact overflow guards.
    - Preserves identical output because block-invariant guards only hoist across instructions
      that cannot alter `COP0.Status` or TLB state, `compiled_no_stop_pc` flushes the code cache
      on toggle, and `VFTOI` falls back to `jit_cop2_helper` on overflow or `exp == 0xFF`.
16. **State-gen triangle fast path, CSM1 CLUT cache, column-chunk HWREG, and direct VRAM staging
    (`57baf65`; `ps2-gs`, `ps2-gs-vk`):**
    - Added `draw_state_gen` in `ps2-gs`, a number that changes with the draw state, so that
      draws need not compare its registers.
    - Added compile-time CSM1 CLUT swizzle tables with per-page `clut_dirty_pages` skip caching,
      rewrote `write_hwreg_qwords` around 64-byte GS column chunks (`Ct32`/`Ct16`/`Ct8`/`Ct4`),
      and eliminated the intermediate CPU staging copy in `VulkanGsBackend::stage_vram_copy_run`
      (writing dirty VRAM spans directly into the per-slot staging buffer with reusable scratch
      vectors and 4-way unrolled 64-bit CLUT hashing).
    - Preserves identical output because every draw-state register write bumps `draw_state_gen`,
      every VRAM write invalidates affected CLUT pages, and differential unit tests plus
      frame-by-frame Vulkan pixel comparisons confirm `max_diff = 0, nonzero_pixels = 0`.

### Measured in-game 3D battle results (Vulkan)

Measured on `2026-12-22` on Linux `x86_64` (AMD Ryzen 9 5950X, Intel Arc A750 Vulkan) using a
180-frame in-game 3D battle savestate of Soulcalibur II (`SLUS_206.43`, 640x448 interlaced, up to
93,330 vertices and 2,164 KB VRAM upload per frame) with:

```sh
perf stat -e cycles:u,instructions:u,cache-misses:u,branch-misses:u \
  ./target/release/ps2emu-dev run <disc.iso> --bios --gpu vulkan \
  --load-state <battle.state> --frames 180 --diag-last 6
```

| Commit / round | Avg ms/frame (fps) | Heavy `f=174` (`93K` verts) | Retired instructions | CPU cycles (IPC) | Branch misses | EE RAM hash |
|---|---:|---:|---:|---:|---:|---|
| `11dc211` (pre-Round 12 baseline) | `18.50 ms` (`54.1`) | `20.62 ms` (`rd=4.4 ms`) | `49.38B` | `17.52B` (`2.82`) | `63.90M` | `41edacbaddb9ee91` |
| `c9f5e85` (+Round 12: VIF/DMAC/GIF) | `18.01 ms` (`55.5`) | `19.9 ms` | `46.58B` (`-5.7%`) | `17.00B` (`2.74`) | `60.84M` | `41edacbaddb9ee91` |
| `f245ac5` (+Rounds 13 & 14: JIT R1 + VIF/DMAC R2) | `16.62 ms` (`60.2`) | `18.40 ms` (`rd=4.18 ms`) | `42.50B` (`-13.9%`) | `15.81B` (`2.69`) | `57.92M` | `41edacbaddb9ee91` |
| `57baf65` (+Rounds 15 & 16: JIT R2 + GS/Vulkan) | **`14.94 ms` (`66.9`)** | **`16.62 ms` (`rd=4.02 ms`)** | **`39.00B` (`-21.0%`)** | **`14.21B` (`2.74`)** | **`52.78M` (`-17.4%`)** | **`41edacbaddb9ee91`** |

- Without `--diag-last 6` framebuffer readback, `57baf65` averages **`14.79 ms/frame` (`67.6 fps`)**
  over the 180-frame battle capture, with all six trailing diagnostic frames (`f=174..179`,
  `34K..93K` vertices) completing under the `16.67 ms` 60 fps budget (`6.62 ms` to `16.62 ms`).
- **Equivalence verification:** Every commit from `11dc211` through `57baf65` produces the exact
  same final EE RAM hash (`41edacbaddb9ee91`), cycle count (`883,778,400`), EE PC (`0x00124424`),
  vertex/upload counts, and pixel-identical Vulkan output (`max = 0, nz = 0` on `f=174..179`),
  with unchanged savestate section layouts and passing crate unit/differential test suites.
- **What these numbers do not show:** This table covers one 180-frame in-game 3D battle scene on
  one Linux desktop CPU/GPU (`--gpu vulkan` headless runner). It does not measure full-game
  playthroughs, window/swapchain presentation pacing, audio backend latency, software rasterizer
  speed, or performance on other CPUs, GPUs, or operating systems.

### Multi-scene JIT, VIF/GIF streaming, and Vulkan 2-pass ATE rounds (`84c8af5` through `b98eb3c`)

Five further verified optimization rounds targeted heavier multi-microprogram, 2-pass alpha-test
(`ATE`), unaligned-EE-memory, and PATH2/5-register 3D scenes while also incorporating cycle-exact
VU MAC/Status flag tracking (`6da32dd`) and exact VU cycle-limit enforcement (`06343c3`):

17. **Direct `jmp rel32` linking, VU1 VF cache, branchless `bulk_unpack_direct`, and inline VIF/GIF
    (`84c8af5`, `c5ee31e`; `ps2-ee-jit`, `ps2-vu-jit`, `ps2-vif`, `ps2-gif`, `ps2-bus`,
    `ps2-core`):**
    - Added direct `jmp rel32` block linking in `ps2-ee-jit` and `ps2-vu-jit`, VU1 `VuVfCache`
      register caching, `EXIT_XGKICK` fast re-entry, and fast VU0 COP2 dispatch.
    - Unified masked and unmasked 128-bit `bulk_unpack_direct` with a cold `MODE != 0` split
      (shrinking code size from `27.7 KB` to `22.4 KB`), inlined VIF wait/command paths, replaced
      linear DMAC runnable scans with bit-scans, batched GIF `REGLIST`/`IMAGE`/PATH1/PATH3, and
      added idle IOP/VU1 skips.
    - Preserves identical output because every linked block validates target state on entry and
      cold `MODE != 0` / masked unpack paths are differentially tested against stepped `catch_up`.
18. **Cycle-exact VU JIT, 64-slot multi-program VU cache, and inline VU1 EFU (`6da32dd`,
    `06343c3`, `a6c0368`; `ps2-vu-jit`, `ps2-vu`):**
    - Implemented 4-cycle FMAC `MAC`/`Status` flag tracking with CFG dead-MAC elision, inline
      `FMAND`/`FMEQ`/`FMOR`, and exact `vu.at <= to` budget enforcement via lazily compiled
      `short_dispatch` tail blocks.
    - Replaced single-program VU JIT invalidation with a content-hashed 64-slot multi-program cache
      (`MAX_CACHED_PROGRAMS = 64`, 8 MiB `CodeMemory`), eliminating MPG flush churn (`4,203 -> 0`
      flushes in multi-microprogram 3D scenes; `2,541`/`292 -> 0` in secondary scenes), and inlined
      VU1 `EFU`/`MFP`/`WAITP` (`-94.9%` to `-98.9%` VU1 interpreter fallback cycles).
    - The memory now has 8 parts, and filling it empties only the oldest one
      ([below](#vu1s-code-memory-and-the-graphics-thread)).
    - Preserves identical output because program cache entries are keyed by exact code content hash
      and `short_dispatch` enforces the exact cycle budget of the stepped interpreter.
19. **2-pass `ATE` draw-run coalescing, render-pass bind dedup, zero-copy Unix `Screen::share`, and
    triple-buffered frame pacing (`f329a49`, `28173f5`, `b709012`; `ps2-gs`, `ps2-gs-vk`,
    `apps/ps2emu`):**
    - Coalesced contiguous 2-pass alpha-test (`ATE` `AFAIL = 1/2/3`) draw runs in `ps2-gs-vk` by
      attaching an optional `pass2_key` to `DrawRun` and reusing the exact pass-1 vertex and
      `DrawMeta` slice through a 1-bit `invert_ate` push constant in `raster.frag`, re-enabled
      `on_draw_tri_fast` for 2-pass `ATE` triangle strips, and deduplicated pipeline, scissor,
      blend-constant, and push-constant binds via `RenderPassState`.
    - On isolated `c36f1f8` A/B runs (60 frames, `--gpu vulkan`), this cut mid-frame Vulkan flushes
      from `6 -> 1` and `5 -> 1`, speeding up a 2-pass-heavy 3D urban scene (Grand Theft Auto III,
      `SLUS_200.62`) by **2.38x** at 1x (`53.0 -> 22.3 ms/frame`) and **2.35x** at 2x
      (`53.0 -> 22.6 ms/frame`), a 2-pass-heavy 3D deck scene (Metal Gear Solid 2) by **1.71x** at
      1x (`56.1 -> 32.9 ms/frame`) and **1.78x** at 2x (`57.2 -> 32.1 ms/frame`), and Soulcalibur
      II at 4x by **1.11x** (`21.0 -> 19.0 ms/frame`) with bit-identical pixels.
    - Added zero-copy Unix `VK_KHR_external_memory_fd` + `VK_KHR_external_semaphore_fd`
      `Screen::share` presentation (`SharedRing`) with CPU fallback, plus triple-buffered
      `SharedFrame` swap and bounded `frame_duration / 4` catch-up debt in `apps/ps2emu`.
20. **Direct VIF `MpgData`/`DIRECT`/`UNPACK` streaming and GIF PATH2/5-reg fast paths (`bb96933`;
    `ps2-vif`, `ps2-gif`, `ps2-bus`, `ps2-core`):**
    - Added `Gif::feed_path2_words`, shared PATH1/PATH3 `feed_path_bytes_inner` with a 5-register
      NOP-padded (`0x41F2F`/`0x51F2F`) packed-vertex fast loop, monomorphized `VifDirectSink` /
      `catch_up_direct_streaming` (direct 4-word `MpgData` writes to `vu_code`, contiguous
      `DIRECT`/`DIRECTHL` FIFO slice streaming, and inline `Idle -> Unpack` chaining), `Vif1`
      `max_batch = 256`, and active-mask `refresh_dma_runnable_cache_for_mask`.
    - Cut retired instructions by **-12.8%** on the Metal Gear Solid 2 60-frame scene
      (`32.12 -> 29.80 ms/frame`) and **-7.7%** on the Grand Theft Auto III 60-frame scene
      (`21.83 -> 19.39 ms/frame`) with bit-identical EE RAM hashes.
21. **EE inline unaligned loads/stores, O(1) `efu_mul`/`FmacPipe` drain, and x86_64 memory-operand
    emitters (`d7ccdc7`, `b98eb3c`; `ps2-ee-jit`, `ps2-vu-jit`, `ps2-vu`):**
    - Inlined EE unaligned loads/stores (`LWL`/`LWR`/`LDL`/`LDR`/`SWL`/`SWR`/`SDL`/`SDR`, cutting
      EE interpreter fallback cycles by **-98.7%** on Grand Theft Auto III and dropping 60-frame
      average from `24.27` to `15.54 ms/frame`), inlined idle-VU0 `CFC2`/`CTC2`, and routed
      `fdiv_near_limit_exits` directly into `short_dispatch`.
    - Replaced the 13-iteration radix-4 Booth loop in `ps2-vu` `efu_mul` with O(1) closed-form
      64-bit arithmetic, added O(1) `FmacPipe::advance_by` drain, hoisted slice-invariant
      `EeJit::run_slice` setup, and added x86_64 memory-operand ALU/compare emitters plus zero-cycle
      `rt == 0` stores in `ps2-ee-jit`.
    - Preserves identical output: exhaustive low-4-bit + 4,096-pair PRNG tests verify `efu_mul`,
      step-for-step unit tests verify `FmacPipe::advance_by`, and differential JIT tests verify all
      memory-operand emitters, unaligned accesses, and linking branches (`BGEZAL $31`).

### Measured multi-scene Vulkan results (`b98eb3c`)

Measured on `2026-12-23` on Linux `x86_64` (AMD Ryzen 9 5950X, Intel Arc A750 Vulkan, `--gpu
vulkan`, `cargo build --release -p ps2emu-dev`) comparing clean `51e7e6f` against `b98eb3c`:

| Scene (`--gpu vulkan`) | `51e7e6f` avg | `b98eb3c` avg (fps) | Retired instructions | CPU cycles | EE RAM hash (identical) |
|---|---:|---:|---:|---:|---|
| Soulcalibur II (`SLUS_206.43`, 180f battle) | `16.69 ms` | **`16.40 ms` (`61.0`)** | `40.98B -> 40.34B` (`-1.56%`) | `15.37B -> 15.19B` (`-1.13%`) | `9eab8a578035a55a` |
| Grand Theft Auto III (`SLUS_200.62`, 60f 3D scene) | `15.40 ms` | **`15.36 ms` (`65.1`)** | `14.01B -> 13.89B` (`-0.83%`) | not reported (`2.150B -> 2.147B` branches) | `b9ae2c84dae77cde` |
| Metal Gear Solid 2 (60f 3D deck scene) | `26.41 ms` | **`25.77 ms` (`38.8`)** | `22.65B -> 22.41B` (`-1.06%`) | `8.51B -> 8.42B` (`-1.00%`) | `250a4422d68408a7` |
| Resident Evil 4 (120f 3D scene) | `8.33 ms` | **`7.81 ms` (`128.1`)** | `14.85B -> 14.51B` (`-2.28%`) | `5.70B -> 5.57B` (`-2.27%`) | `4f498c0326da278a` |

- Note on the Soulcalibur II hash change between `57baf65` (`41edacbaddb9ee91`, `14.94 ms/frame`)
  and `b98eb3c` (`9eab8a578035a55a`, `16.40 ms/frame`): commits `6da32dd`, `06343c3`, `36e9f05`,
  and `e941aee` landed between those builds to enforce exact 4-cycle VU FMAC `MAC`/`Status`
  tracking, exact VU cycle-limit termination, hardware-preemptive IOP R3000A IRQs, and full
  48-voice SPU2 ADPCM/ADSR hardware mixing. Every optimization commit after those accuracy fixes
  verified bit-identical RAM hashes across all four scenes.
- **What these numbers do not show:** These measurements cover short savestate captures on one
  Linux desktop CPU/GPU using headless `--gpu vulkan`. They do not measure full-game playthroughs,
  swapchain presentation pacing across displays, audio backend latency, software rasterizer speed,
  or performance on other CPUs, GPUs, or operating systems.

### Whole-app MTGS, JIT, IPU/SPU2, bus/scheduler, and pacing rounds (`2854f83` through `caeebeb`)

Ten verified architectural optimization commits (alongside `SIO2` v2 8 KB FIFO / strided DMA
updates in `23743e2`) moved Vulkan rendering off the EE thread, eliminated mid-game pipeline
compilation stalls, added EE write-back GPR allocation and inline SSE2 MMI ops, cut IPU/SPU2
overhead, and removed remaining scheduler and IOP idle-loop bottlenecks:

22. **Voice-outer chunked SPU2 mixer and const-table IPU MPEG decoder (`2854f83`, `3444503`;
    `ps2-spu2`, `ps2-ipu`):**
    - Switched `ps2-spu2` from sample-outer to voice-outer 64-sample chunked mixing
      (`step_samples`, `mix_core_voices_chunk`, `mix_core_adma_chunk`) with a silent-voice fast
      path and bulk ring transfers, verified bit-exact against scalar stepping.
    - Added zero-allocation `const` prefix LUTs for all 10 IPU VLC tables and 2-level DCT B.14/B.15
      LUTs, `u64::swap_bytes` left-aligned bitstream peeking, direct quadword CSC/PACK transfers,
      auto-vectorized 2x2 chroma-shared CSC, and a DC-only IDCT shortcut (cutting `ps2_ipu`
      self-time by 4.75x and FMV frame times by 12.3% to 13.4% with bit-identical output).
23. **3-tier Vulkan dynamic state, persistent `VkPipelineCache`, direct-to-ring `Screen::share`,
    and dedicated MTGS worker thread (`dac20bc`, `caeebeb`; `ps2-gs`, `ps2-gs-vk`):**
    - Added 3-tier dynamic state selection (`Baseline`, `DepthDynamic` via `EDS1`, and
      `FullDynamic` via `EDS1` + `EDS3` collapsing graphics state permutations to 1 universal
      pipeline compiled at startup with zero mid-game compiles), disk-persisted `VkPipelineCache`
      with startup prewarm, ReBAR `>= 512 MiB` staging preference, a 4-slot `SharedRing` with
      direct-to-ring compute output (`deinterlace.comp` / `fxaa.comp`), targeted barriers,
      stack-allocated `[RtKey; 16]` VRAM-write invalidation, and 8-byte SWAR bob averaging in
      `ps2-gs`.
    - Moved all Vulkan recording, VRAM uploads, `vkQueueSubmit`, fence waits, compute
      deinterlacing/FXAA, and Unix `Screen::share` export/present onto a dedicated `"ps2-gs-vk"`
      MTGS OS worker thread (`crates/ps2-gs-vk/src/worker.rs`) with a recycled `FrameBatch` ring
      and 1-frame async pipelining. On isolated `dac20bc` A/B steady-state 2x Vulkan benchmarks,
      MTGS cut frame times by 1.18x to 1.32x with `MAD = 0.000000` and near-zero CPU penalty for
      scaling from `1x` to `2x`.
24. **IPU DMAC batching, 32-sector `CachedDisc`, vectorized VIF unpacks, and cached DMAC / fused
    scheduler (`9316c05`, `37e461f`; `ps2-bus`, `ps2-vif`, `ps2-core`):**
    - Added IPU DMAC 256-tick `next_event` batching with paired `IpuFrom`/`IpuTo` `wait_for_dreq`
      wakes, 32-sector sequential `CachedDisc` read-ahead with zero-copy `fill_cdvd_sector`,
      O(1) `FmacPipe::advance_by` in `BusView::exec_cop2`, and unmasked contiguous `V4_32` plus
      quadword-batched `V3_32`/`V2_32`/`S32`/`V2_16`/`V3_16` loops in `Vif::bulk_unpack_direct`
      (cutting 400-frame Grand Theft Auto III intro FMV time by 32.2%, `30.05 -> 20.39 ms/frame`,
      bit-exact).
    - Added a cached `dma_active_mask` on `Bus` (`dmac::advance_with_mask`), a linear `ToPeer`
      `step_data` fast path with out-of-line `step_data_slow`, zero-redundancy VIF `step_tte`,
      fused `Machine::catch_up_inner` deadline refreshes with conditional `sync_vif_and_vu_signals`,
      deferred `StartVu`/`ContinueVu` in `CoreVifSink`, and decoupled `DEFAULT_IOP_SLICE = 8_192`
      while keeping VU0/VU1 lockstep at `4_096` (cutting Soulcalibur II battle by 12.8% on
      isolated A/B, bit-exact). VU1's slice is now 256
      ([What runs late](architecture.md#what-runs-late-and-what-can-see-it)).
25. **EE write-back GPR allocator, inline `MFC0`/`DIV`/45 SSE2 MMI ops, IOP 2-level SMC + inline
    COP0, and zero-COP0 `LOADCORE` `idle_poll` (`5191759`, `7c12bd9`, `fd21083`; `ps2-iop-jit`,
    `ps2-bios`, `ps2-ee-jit`):**
    - Added a 2-level SMC bitmap (64-byte line + 4-byte word) with exact `BlockSpan` invalidation,
      word-verified DMA dirty-page filtering (`code_word_snapshot`), and inline COP0
      `MFC0`/`MTC0 SR`/`RFE` in `ps2-iop-jit` (cutting 600-frame intro IOP block compiles from
      `1.13M` to `1,574` and flushes from `66` to `0`, and reducing IOP interpreter steps by 95.8%
      to 99.7%; 2-level SMC verified bit-exact against `c3a6cc7`, while inline COP0 intentionally
      removes interpreter refill timing penalties deterministically).
    - Replaced COP0 `MTC0` toggling in `ps2-bios` `LOADCORE` `idle_poll` with a zero-COP0 pollable
      loop and cached the earliest `THREADMAN` timer expiration (3.7x to 4.6x fewer IOP entries on
      idle-heavy scenes).
    - Added a write-back intra-block and self-loop GPR allocator (`EeRegAlloc`), inline `MFC0`
      (21 registers including `Status`/`Count`/`Cause`), inline 32-bit `DIV`/`DIVU`/`DIV1`/`DIVU1`,
      45 inline baseline SSE2 128-bit MMI instructions, and a 2-level exact-word SMC bitmap in
      `ps2-ee-jit` (cutting frame time by up to 16.4% and retired instructions by up to 19.2%,
      `-13.05B`, and eliminating false EE SMC invalidations, bit-exact).
26. **SPU2-before-present, `SoundFeed` audio-clock pacing, and debounced `SharedCards` (`c3a6cc7`;
    `apps/ps2emu`):**
    - Drained SPU2 audio immediately after `run_frame()` before Vulkan presentation, paced the
      standalone worker loop on `SoundFeed::queued()` / `on_drained()` with wall-clock fallback,
      and moved `SharedCards` persistence onto a debounced off-UI-thread mailbox so card writes
      never stall frame pacing.

### Measured combined whole-app Vulkan results (`caeebeb`)

Measured on `2026-12-23` on Linux `x86_64` (AMD Ryzen 9 5950X, Intel Arc A750 Vulkan, `--gpu
vulkan`, `cargo build --release -p ps2emu-dev`) comparing the pre-wave `d91ffd7` baseline against
`caeebeb`. Steady-state frame times measure delta wall time `(T(N2) - T(N1)) / (N2 - N1)` without
`--diag-last` readback so startup and savestate load overhead do not skew async MTGS pacing:

| Scene (`--gpu vulkan`) | `d91ffd7` 1x avg | `caeebeb` 1x steady (total) | `caeebeb` 2x steady (total) | Speedup vs baseline |
|---|---:|---:|---:|---:|
| Soulcalibur II (`SLUS_206.43`, battle `60..180f`) | `16.42 ms` (`60.9 fps`) | `12.71 ms` (`78.7 fps`, total `13.32 ms`) | **`12.74 ms` (`78.5 fps`, total `13.33 ms`)** | **1.29x** (1x); **1.55x** vs pre-MTGS 2x (`19.77 ms`) |
| Metal Gear Solid 2 (deck `30..90f`) | `24.30 ms` (`41.2 fps`) | `21.19 ms` (`47.2 fps`, total `22.60 ms`) | **`21.96 ms` (`45.5 fps`, total `22.81 ms`)** | **1.15x** (1x); **1.25x** vs pre-MTGS 2x (`27.53 ms`) |
| Grand Theft Auto III (`SLUS_200.62`, 3D `30..90f`) | `14.94 ms` (`66.9 fps`) | `11.95 ms` (`83.7 fps`, total `12.47 ms`) | **`11.83 ms` (`84.5 fps`, total `12.58 ms`)** | **1.25x** (1x); **1.35x** vs pre-MTGS 2x (`16.02 ms`) |
| Resident Evil 4 (village `60..180f`) | `12.98 ms` (`77.0 fps`) | `12.12 ms` (`82.5 fps`, total `12.66 ms`) | **`11.55 ms` (`86.6 fps`, total `12.66 ms`)** | **1.07x** (1x); **1.52x** vs pre-MTGS 2x (`17.51 ms`) |
| Tony Hawk's Pro Skater 3 (skate `60..180f`) | `13.73 ms` (`72.8 fps`, 120f) | `12.14 ms` (`82.4 fps`, 120f total) / `15.08 ms` (`66.3 fps`, `60..180f`) | not measured | **1.13x** (120f 1x) |
| Grand Theft Auto III (`SLUS_200.62`, intro FMV, cold boot `100..400f`) | `30.05 ms` (`33.3 fps`, 400f) | **`11.13 ms` (`89.8 fps`, 400f total `12.54 ms`)** | not applicable | **2.40x** (400f total); **2.70x** steady |

- **Equivalence verification:** Every pure optimization commit (`2854f83`, `3444503`, `dac20bc`,
  `9316c05`, `37e461f`, `fd21083`, `caeebeb`) was verified bit-exact (matching EE RAM hashes and
  `MAD = 0.000000` Vulkan pixels) against its immediate parent before landing. Expected EE RAM
  hash changes across the full `d91ffd7..caeebeb` span come from `23743e2` (`SIO2` v2 memory card
  reply timing and 8 KB FIFOs), `5191759` (whose 2-level SMC bitmap matched `c3a6cc7` bit-exact
  while inline COP0 intentionally shifted IOP sub-frame `icache` timing deterministically with
  matching visual frames), and `7c12bd9` (zero-COP0 `LOADCORE` `idle_poll` and `THREADMAN` wakeup
  timing).
- **What these numbers do not show:** These measurements cover short savestate and cold-boot FMV
  captures on one Linux desktop CPU/GPU using headless `--gpu vulkan`. They do not measure
  full-game playthroughs, display swapchain latency across window managers, audio driver latency,
  software rasterizer speed, or performance on other CPUs, GPUs, or operating systems.

### VIF0/TTE DMAC wakeup churn elimination, multi-platform JITs, and AArch64 NEON COP2 (`7c3c235` through `331cfe5`)

27. **Eliminate `VIF0`/`VIF1` `CHCR.TTE` 2-cycle DMAC wakeup churn and stream `VIF0` bytes
    (`d113b46`; `ps2-vif`, `ps2-bus`, `ps2-core`):**
    - Profiling `7c3c235` on Metal Gear Solid 2 Tanker 2x showed `96.1%` (`480,711 / 500,000`) of
      EE `catch_up_inner` wakeups came from DMAC (`Vif0` falling into 2-cycle single-step wakeups
      plus `waiting_dreq && tte_pending` ping-ponging whenever `fifo_len > 0` while `dreq()` was
      still true).
    - Added `Vif::can_accept_tag_upper()` and `DmaPeers::tte_ready()`, included `EeChannel::Vif0`
      in batched `next_event_for_channel` and zero-copy `transfer_bytes_to_peer` with `vu0_jit`
      peer catch-up, and added `Machine::vif_next_event_for_tte` to drain TTE-stalled VIF FIFOs in
      one exact burst.
    - **Measured isolated A/B results (`ab64191` -> `d113b46`, Linux `x86_64`, Ryzen 9 5950X, Intel
      Arc A750, `--gpu vulkan --scale 2`):**
      - Metal Gear Solid 2 (deck `30..90f`, 2x): `22.32 ms` (`44.8 fps`) -> **`15.17 ms` (`65.9 fps`)**
        steady-state (**1.47x faster**; retired instructions `21.69B -> 15.96B` **`-26.4%`**, EE
        JIT entries `1,941,795 -> 588,352` **`-69.7%`**, `EXIT_LIMIT` **`-77.7%`**; deterministic
        Vulkan/software RAM hash parity `cf04b9eac685051c`).
      - Soulcalibur II (battle `60..180f`, 2x): `13.90 ms` -> **`12.02 ms` (`83.2 fps`)**.
      - Resident Evil 4 (village `60..180f`, 2x): `13.15 ms` -> **`11.11 ms` (`90.0 fps`)**.
      - Grand Theft Auto III (3D `60f`, 2x): `16.11 ms` -> **`14.98 ms` (`66.8 fps`)** (`-4.6%`
        CPU cycles); intro FMV (`100..400f`) bit-exact (`ebfb5a94699ee1a6`).
28. **Native Windows `x86_64` and `AArch64` (+ 128-bit NEON) JIT backends across all three CPUs
    (`ab64191`, `b8af679`, `336c016`, `aef71f7`, `f354cbd`, `76eccbe`, `dba4216`; `ps2-ee-jit`,
    `ps2-vu-jit`, `ps2-iop-jit`):**
    - Enabled native Win64 ABI trampolines and helper calls across `ps2-ee-jit`, `ps2-vu-jit`, and
      `ps2-iop-jit` (42 / 42 JIT tests PASS in both debug and release on Windows 11 MSVC).
    - Added pure-Rust ARMv8-A (+ 128-bit NEON) encoders (`#![forbid(unsafe_code)]`, encodings
      cross-verified bit-for-bit against `clang -target aarch64-linux-gnu`) and full native AArch64
      JIT backends for IOP (`aef71f7`, 9 / 9 PASS on Pixel 8 Pro), VU0/VU1 (`f354cbd`, 16 pinned
      read-only VFs in `V16..=V31`, hardware `FPCR` `DN|FZ|RTZ`, 20 / 20 PASS on Pixel 8 Pro), and
      EE (`76eccbe` + `dba4216`, 4 callee-saved write-back GPR slots `X25..=X28`, native 128-bit
      NEON MMI, direct `b rel26` chaining, exact cycle-budget guards and byte-unit `MTSAB`/`MTSAH`
      `SA` parity), supporting Linux `aarch64`, Android `arm64-v8a`, macOS Apple Silicon
      (`MAP_JIT`), iOS, and Windows ARM64.
29. **AArch64 128-bit NEON EE `COP2` macro-mode inlining and `EXIT_UNCOMPILED` churn fix
    (`331cfe5`; `ps2-ee-jit`):**
    - Real-device profiling of `215fbb9` on both Apple M2 (`sample`: `40.6%` of active CPU samples)
      and Pixel 8 Pro (`simpleperf`: `31.27%` of all `cpu-cycles:u`) pinpointed un-inlined EE
      `COP2` macro-mode (`jit_cop2_helper` -> `Vu::exec_cop2`) as the dominant AArch64 bottleneck,
      followed by `30%` `EXIT_UNCOMPILED` churn (`159,309` exits across `SYSCALL` and `VWAITQ`).
    - Ran compiled AArch64 EE blocks under hardware `VU_FPCR = 0x03C0_0000` (`DN | FZ | RTZ`,
      restoring host `FPCR` on exit and across bus/VU helper calls), inlined hot EE `COP2`
      macro-mode vector ops (`QMFC2`/`QMTC2`/`CFC2`/`CTC2`, `VADD*`/`VSUB*`/`VMUL*`/`VMADD*`/`VMSUB*`
      `vf` and `ACC`, `VOPMULA`/`VOPMSUB`, exact PS2 sign-magnitude `VMAX*`/`VMIN*`,
      `VITOF*`/`VFTOI*`, `VABS`/`VMOVE`/`VMR32`, `VNOP`/`VWAITQ`) into 128-bit NEON (`V0..=V7`
      only), and eliminated redundant `EXIT_UNCOMPILED` bounces (`159,309 -> 12,761`, **`-92.0%`**).

### Measured native AArch64 + NEON Vulkan results (`331cfe5`)

Measured on `2026-12-23` on real ARM64 hardware using headless `ps2emu-dev` (`--cpu jit --gpu
vulkan`, no `--diag-last` GPU readback) on Soulcalibur II (`SLUS_206.43`, battle savestate), with
exact cross-device cycle and EE RAM hash parity between Apple M2 and Pixel 8 Pro (`f120`:
`589,185,600` cycles, `ram = 687d22f40e85b526`) and native `19/19 ps2-ee-jit` + `55/55 ps2-core`
tests passing on both devices:

| Device / GPU (`--gpu vulkan`) | Pre-NEON-COP2 steady (`215fbb9`/`dba4216`) | `331cfe5` 1x steady | `331cfe5` 2x steady | Speedup vs pre-COP2 |
|---|---:|---:|---:|---:|
| Apple M2 MacBook Air (macOS arm64 `MAP_JIT`, MoltenVK, `60..180f`) | `13.92 ms` (1x) / `14.36 ms` (2x, `69.6 fps`) | **`10.18 ms` (`98.2 fps`)** | **`10.73 ms` (`93.2 fps`)** | **1.37x** (1x); **1.34x** (2x, `-25.3%`) |
| Google Pixel 8 Pro (Android 17 `arm64-v8a`, Tensor G3 + Mali-G715, `60..120f`) | `21.76 ms` (1x) / `22.29 ms` (2x, `44.9 fps`) | **`16.48 ms` (`60.7 fps`)** | **`16.57 ms` (`60.4 fps`)** | **1.32x** (1x); **1.35x** (2x, `-25.7%`) |

- **Pixel 8 Pro `simpleperf` hardware counters (120f, 2x Vulkan):** retired instructions dropped
  `21.81B -> 15.33B` (**`-29.7%`**, `-6.48B` instructions), CPU cycles dropped `6.51B -> 5.08B`
  (**`-22.1%`**), and EE `COP2` software overhead dropped `31.27% -> 4.58%` (`-85%`).
- **What these numbers do not show:** These measurements cover one battle savestate on two ARM64
  devices using headless `--gpu vulkan`. They do not measure full-game playthroughs, thermal
  throttling over extended sessions, or display/audio driver latency.

30. **`VIF1` streams, `MAX`/`MINI` and MAC flags in compiled VU1 code (`91b75da`, `58db5f0`, `eddbab1`,
    `d8dfd7c`):**
    - `Vif::run_stream` runs `VIF1` commands from the data of a batch, with one loop for each `UNPACK`
      format. Masked VF writes use `blendps` where the host has SSE4.1.
    - `MAX` and `MINI` are `maxps` and `minps`, and integer comparisons only for NaN patterns.
    - Outside step-checked blocks, `place_mac_flags` decides at compile time which entry of the queue the
      MAC flags of an FMAC take.
    - User-mode cycles of all threads for a field, 150 fields, alternating rounds: the first two commits
      take 0.98 (0.92 to 1.04) of the time in a Soulcalibur II fight and 0.89 (0.78 to 0.92) in Tony Hawk's
      Pro Skater 3, and the last two 0.98 (0.97 to 1.00) and 0.96 (0.95 to 0.97). RAM is the same after
      each run. The app, AArch64 and other games were not timed.

### Cost of the FMAC's own sums in the VU recompiler

An SSE2 sum keeps bits that the VU's aligner drops, and has no numbers with exponent `0xFF`
([Floating-point format](hw/vu.md#floating-point-format)). `emit_ps2_addsub_avx2` sorts the
operands by exponent and masks the smaller one by the distance of the exponents, in 16 instructions with the
test for large operands (17 for a difference). Operands with
exponent 254 or 255 go to `emit_scaled_add` and `emit_scaled_mul`, which compute with smaller exponents. Without
AVX2 the recompiler truncates with two more sums and calls `ps2_vu::float`, which is slower.

User-mode cost of all threads for a field, 150 fields from a savestate in play, `--gpu vulkan`, Linux `x86_64`
(AMD Ryzen 9 5950X), 5 alternating rounds, against `1ac8234`, which has plain SSE2 sums:

| Scene | Instructions | Cycles |
|---|---:|---:|
| Soulcalibur II (`SLUS_206.43`) fight | `191.1M -> 199.7M` | `72.2M -> 77.8M` |
| Tony Hawk's Pro Skater 3 | `127.0M -> 130.4M` | `42.8M -> 45.1M` |

That is with a mask for both operands. Masking only the smaller one, computing results in the register that keeps
them, and keeping up to six VF registers in SSE registers takes 6.6M and 5.1M instructions a field off again
(`200.0M -> 193.4M` and `121.8M -> 116.7M`, against the build before those three changes). The cycles were not
measured on an idle computer.

### VU1's code memory and the graphics thread

- **Code memory (`b89c855`).** 64 programs share 8 parts of 1 MiB (`ps2-code-parts`). A full memory loses only its
  oldest part, and one program more replaces the one that was chosen least recently. AArch64 has the same.
- **`UNPACK` of `V4-32` without a mask and without gaps** copies the vectors straight from the DMA data (`7b020f5`).
- **A loop that reads `CSR`** waits for the worker every 2,048 cycles, and only while something is under way (`b531f6a`).
  Between two rounds of Soulcalibur II the game reads `CSR` 81 to 85 times a field instead of about 5,850.
- **VU1 is brought up to the time of VIF1 before PATH3 gets data (`3bb5579`) and before a `DIRECT` (`b88fda5`),** as an
  earlier `XGKICK` goes first. This is for right results. User-mode cycles did not change with the first one, and
  instructions rose by at most 0.2 % with either.

Instructions for a field, all threads, 150 fields from a savestate in play, `--gpu vulkan`; the RAM is the same but for
the `CSR` change, with which Soulcalibur II gets its events earlier:

| Change | Soulcalibur II fight | Tony Hawk's Pro Skater 3 |
|---|---:|---:|
| `V4-32` as a copy | `211.9M -> 210.6M` | `135.7M -> 135.9M` |
| Loop on `CSR` | `210.6M -> 210.5M` | `136.4M -> 136.4M` |
| VU1 before PATH3 | `207.4M -> 207.8M` | `133.3M -> 133.4M` |
| VU1 before `DIRECT` | `207.6M -> 207.6M` | `134.5M -> 134.7M` |

What `VIF1` does around the vectors takes 14.3M of Soulcalibur II's instructions and 15.5M of Tony Hawk's: 7.3 % and
12.6 %.

### Whole-app CPU time (`9126e90` to `034994d`)

CPU time of all threads for a field, `ps2emu-dev` with `--gpu vulkan`, from savestates, two alternating rounds
(Linux `x86_64`, AMD Ryzen 9 5950X, Intel Arc A750):

| Scene | `9126e90` | `034994d` | |
|---|---:|---:|---:|
| Soulcalibur II, a fight | `17.05 ms` | `14.45 ms` | `-15 %` |
| Soulcalibur II, before the intro | `15.89 ms` | `13.98 ms` | `-12 %` |
| Resident Evil 4, intro | `5.52 ms` | `4.90 ms` | `-11 %` |
| Grand Theft Auto III, intro movie | `6.82 ms` | `6.38 ms` | `-6 %` |
| Tony Hawk's Pro Skater 3, in play | `9.26 ms` | `9.22 ms` | `0 %` |
| Metal Gear Solid 2, title | `1.54 ms` | `1.53 ms` | `-1 %` |

- **EE recompiler:** one address test for each base register of a block, shared code for addresses that are not RAM,
  one test of the result for the FPU's sums and products, `HI`, `LO`, `SA` and the FPU's registers used in place, and
  code that goes on when DMA wrote RAM without code.
- **VUs:** cheaper exact sums, `VCALLMS` that only notes the call, and code memory that loses its oldest part instead
  of all of it.
- **Graphics:** `V4-32` vectors straight from the DMA data, vertices and VRAM pages straight into the GPU's buffers, and
  readbacks in one piece.

These are six short captures on one computer. The app, AArch64 and other games were not timed.

From `5a67934`, before this round, to `1283329`, measured the same way. Soulcalibur II is against `9126e90`, as
`5a67934` cannot read its savestate. It takes about 3 % more instructions since `034994d`, mostly for handing the last
results of a VU program on to the next one:

| Scene | before | `1283329` | |
|---|---:|---:|---:|
| Resident Evil 4, intro | `7.94 ms` | `6.03 ms` | `-24 %` |
| Grand Theft Auto III, intro movie | `10.91 ms` | `7.13 ms` | `-35 %` |
| Tony Hawk's Pro Skater 3, in play | `14.60 ms` | `12.07 ms` | `-17 %` |
| Soulcalibur II, a fight (from `9126e90`) | `18.84 ms` | `17.07 ms` | `-9 %` |

The times of the two tables are not comparable with each other: the same build took more in the second session.

### AArch64 EE/VU JIT parity, register allocation, and VU0/GS fast paths (`43a2102` through `ac8defd`)

Six verified optimization commits brought the AArch64 EE and VU0/VU1 JIT backends up to parity with `x86_64` and added ARM64-specific register allocation alongside shared VU0 and GS fast paths:

- **AArch64 EE JIT (`43a2102`, `3b365c8`, `3fd1018`; `ps2-ee-jit`, `ps2-bus`, `ps2-types`, `forge-jit-memory`):**
  - Enabled base-register access groups (`bases.rs`), wait-loop round skipping (`rounds.rs`), 1-byte `code_pages` L1 SMC lookup, inline scalar COP1 FP, inline `SYSCALL`/`ERET`/`MTC0`, and deferred `VCALLMS` on AArch64.
  - Expanded EE write-back GPR allocation to 13 slots (`X25..=X28` callee-saved plus 9 caller-saved slots) and skipped redundant `MSR FPCR` flushes across helper calls.
  - Added `FastmemArena` / `FastmemGuard` plumbing for 4 KiB host pages (inactive on 16 KiB macOS hosts).
- **AArch64 VU0/VU1 JIT and shared VU0/GS paths (`0740538`, `3fd1018`, `e1a0124`, `ac8defd`; `ps2-vu-jit`, `ps2-vu`, `ps2-core`, `ps2-gs`):**
  - Added 16-slot NEON VF (`V16..=V31`) and 9-slot VI (`X7..=X15`) write-back register allocation with zero-flush self-loops and direct `ldr_q_reg`/`str_q_reg` into pinned VF slots on AArch64.
  - Added AArch64 VU0 `run_to_end_with_release`, `QMTC2.I` fast path, zero-marshalling `run_vu0_fast`, and `VU_SLICE = 2048`.
  - Added flat drain in `FmacPipe::advance_by`, direct post-interlock `QMFC2.I`/`QMTC2.I`/`VCALLMS`/`VWAITQ` completion in `ps2-core`, and a guarded ADC strip fast path with const-generic vertex layouts in `Gs::add_strip_of`.

Measured on `2026-12-24` on Apple M2 MacBook Air (macOS `arm64`, MoltenVK `--gpu vulkan --scale 2`) using `ps2emu-dev run` on Soulcalibur II (`SLUS_206.43`, active 3D battle savestate, 4 alternating rounds, comparing `4b91c0c` against `ac8defd`):

| Window (Apple M2, 2x Vulkan) | `4b91c0c` wall (fps) | `ac8defd` wall (fps) | `4b91c0c` all-thread CPU | `ac8defd` all-thread CPU |
|---|---:|---:|---:|---:|
| Full 180 frames (incl. startup) | `14.17 ms/f` (`70.6`) | **`11.69 ms/f` (`85.6`, `-17.5%`)** | `19.29 ms/f` | **`15.65 ms/f` (`-18.9%`)** |
| Steady-state `60..180f` | `11.73 ms/f` (`85.3`) | **`9.43 ms/f` (`106.0`, `-19.6%`)** | `17.27 ms/f` | **`13.54 ms/f` (`-21.6%`)** |

- **Equivalence verification:** Identical final EE RAM hash (`03109999c60872c2`), identical cycle count (`883,778,400`), pixel-identical 180th frame PPM (`cmp -s`), full workspace `clippy` and tests passing on both Linux `x86_64` and macOS `arm64`, `ps2autotests` passing (`EE 53/55, IOP 23/23` with the 2 known AArch64 VU diffs), and live foreground Metal `ps2emu` preview completing 240 frames in `4.19 s` with `0` late frames.
- **What these numbers do not show:** This table covers one 3D battle savestate on one Apple Silicon laptop using headless `--gpu vulkan --scale 2`. It does not measure full-game playthroughs, other titles, thermal throttling over long sessions, or `x86_64` speedups from the shared core/GS/VU changes.

### UMA Vulkan upload/coalescing, `FAST_UCAB_RAM`, and `x86_64` VU regalloc + VU0 fast entry (post-`b094656`)

Three targeted optimizations addressed Intel UMA iGPU upload cache misses, broken EE Uncached Accelerated (`0x3010_0000..0x3200_0000`) fast-path detection, and `x86_64` VU0/VU1 JIT overhead:

- **UMA cached `HostUpload` memory and non-overlapping `DrawRuns` coalescing (`ps2-gs-vk`):**
  - Preferred `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` memory for `HostUpload` staging buffers on unified-memory iGPUs, cutting LLC load misses by `13%` to `21.6%` on heavy 3D scenes.
  - Removed the redundant unconditional `close_open_draw_runs()` in `VulkanGsBackend::on_draw()` when staging non-overlapping CPU VRAM uploads (`on_vram_write` already closes open runs whenever dirty pages overlap queued textures or render targets), keeping `DrawRuns` coalesced inside one Vulkan render pass.
- **Fixed `FAST_UCAB_RAM` detection (`ps2-ee`, `ps2-ee-jit`):**
  - The PS2 BIOS leaves `0x3000_0000..0x300F_FFFF` (first 1 MiB) unmapped (`V = 0`) while mapping `0x3010_0000..0x3200_0000` (31 MiB) 1:1 to physical RAM. Checking `mb in 0..32` previously kept `FAST_UCAB_RAM` permanently `0`, forcing every UCAB access onto `EXIT_INTERP_STEP`.
  - Updated `Cop0::fast_ram_flags()` to validate `mb in 1..32` (`0x3010_0000..0x3200_0000`) and guarded both the `x86_64` and `AArch64` EE JITs (`bases.rs`, `emit_group_address`, `emit_address_stub`, `fastmem_set_window_prot`) to reject `< 1 MiB` onto the slow TLB fault path.
- **`x86_64` VU write-back VF+VI register allocation, zero-marshalling VU0 fast entry, and precomputed `entry_reads` hazard masks (`ps2-vu-jit`):**
  - Extended `x86_64` VU block allocation to 4 write-back VF registers (`Xmm12..Xmm15`) and up to 4 write-back VI registers (`R8..R11`) with clean exit/helper flush tracking.
  - Ported zero-marshalling `run_vu0_fast` / `run_vu0_single_block_fast` to `x86_64` and added per-slot precomputed `entry_reads` bitmasks so pending FMAC write hazards from `take_exit_writes` clear in O(1) without decoding VU instructions.

Measured on `2026-12-25` on Linux `x86_64` (Intel N97, 4 cores/4 threads, Intel UHD ADL-N `/dev/dri/renderD128`, `--gpu vulkan`, 180 frames from savestates, average of 2 alternating user-mode `perf stat -e cycles:u,instructions:u` rounds comparing `b094656` against the combined changes):

| Scene (Intel N97, 1x Vulkan, 180f) | `b094656` avg ms/f (`cycles:u` / `insns:u`) | After avg ms/f (`cycles:u` / `insns:u`) | Delta | Parity |
|---|---:|---:|---:|---|
| Resident Evil 4 (3D village) | `7.16 ms` (`12.71B` / `26.67B`) | **`5.80 ms` (`10.77B` / `23.39B`)** | **`-19.0%` ms/f, `-15.3%` cycles, `-12.3%` insns** | Bit-exact EE RAM `ddd17e06dc2121c0` |
| Soulcalibur II (`SLUS_206.43`, fight) | `16.82 ms` (`18.23B` / `35.87B`) | **`16.32 ms` (`17.92B` / `35.23B`)** | **`-3.0%` ms/f (`61.3 fps`), `-1.7%` cycles, `-1.8%` insns** (`-21.6%` LLC misses) | Bit-exact EE RAM `d1743d16de056e2f`, byte-identical 180f PPM |
| Tony Hawk's Pro Skater 3 (in play) | `6.40 ms` (`10.51B` / `22.53B`) | `6.66 ms` (`10.67B` / `22.39B`) | `-0.6%` insns, `+1.5%` user cycles (`150 fps`) | Bit-exact EE RAM `399a1aca861a9804`, byte-identical 180f PPM |

- **Equivalence note:** Scenes that previously bounced UCAB accesses through `EXIT_INTERP_STEP` into `Ee::step` (such as `re4-intro` frame 127) deterministically drop spurious interpreter-only 8-cycle I-cache refill penalties once `FAST_UCAB_RAM` runs inline; all three 3D scenes above preserve bit-exact EE RAM hashes and byte-identical Vulkan frames (`cmp -s`).
- **What these numbers do not show:** These measurements cover three 180-frame savestates on one low-power Intel N97 UMA system using headless `--gpu vulkan` at 1x scale. They do not measure discrete GPUs, `AArch64` hosts, higher internal resolutions, or swapchain presentation pacing.

### Zero-copy VRAM/GIF/DMA pipeline and EE↔VU0 boundary optimizations (post-`fc437e7`)

Focused on unified-memory iGPU DRAM bandwidth and the frame-pacing EE↔VU0 critical path:

- **Zero-shadow direct VRAM staging with non-temporal streaming (`ps2-gs`, `ps2-gs-vk`):**
  - Added exact 256-byte GS block dirty tracking (`vram::mark_rect_blocks`, `BackendSlot::flush_vram`) across all PSMs and removed the 4 MiB `cpu_vram_shadow` buffer, `memcmp` diffing, and double copies in `VulkanGsBackend::on_vram_write`.
  - Replaced cached `memcpy` into lent Vulkan `HostUpload` `vram_stage` buffers with x86_64 non-temporal streaming stores (`MOVNTDQ` + `SFENCE` per submitted batch), eliminating Read-For-Ownership DRAM reads and L2/L3 cache pollution on unified-memory iGPUs.
- **Zero-copy GIF `IMAGE` transfer and hot LIFO DMA buffer recycling (`ps2-gif`, `ps2-gs`, `ps2-core`, `ps2-bus`):**
  - Added `GsInput::write_image_bytes` / `transfer::write_hwreg_bytes` so GIF `IMAGE` mode writes 16-byte slices straight into GS VRAM without `[0u128; 64]` stack staging or `u128` pack/unpack.
  - Updated `gfx::Link` and `gfx::Pipe` to harvest host-only `r.spare` staging buffers immediately in LIFO order, pin unused staging buffers on the EE thread, return freshly drained buffers after `Pipe::run_to`, and added a single-channel fast path in `dmac::channel_on_turn`.
- **EE↔VU0 boundary fusion and trampoline/pipeline reductions (`ps2-ee-jit`, `ps2-vu-jit`, `ps2-core`, `ps2-types`):**
  - Skipped redundant serializing `ldmxcsr` instructions on `x86_64` `VuJit` entry/exit trampolines when already running under `EeJit`'s `MXCSR = 0xFFC0`.
  - Added fused `EeBus::vu0_start_and_exec_cop2`, always-deferred `VCALLMS` via temporary `R14` clamping (avoiding phantom deadline shortenings), flat per-slot `release_at_end` lookup (covering both M-bit-on-E-bit and no-M-bit single-block VU0 microprograms), `vu0_has_m_bit` multi-block `QMTC2.I` fast path, linear `take_exit_writes`, and direct post-exit `min_commit_at` FMAC hazard/flag commitment.
- **Fastmem active-window protection fix (`ps2-bus`):**
  - Tracked active fastmem alias windows (`window_mask`) so `fastmem_protect_ram_page` skips disabled windows and the unmapped `0x3000_0000..0x300F_FFFF` UCAB hole.

Measured on `2026-12-25` on Linux `x86_64` (Intel N97, 4 cores/4 threads, Intel UHD ADL-N `/dev/dri/renderD128`, `--bios --gpu vulkan`, user-mode `perf stat` comparing clean `fc437e7` against the combined changes):

| Scene (Intel N97, 1x Vulkan) | `fc437e7` ms/f (`wall`) | After ms/f (`wall`) | Cache misses | LLC load / store misses | Parity |
|---|---:|---:|---:|---:|---|
| Soulcalibur II (`sc2-fight`, 360f) | `16.12 ms` (`7.38 s`) | **`14.98 ms` (`6.88 s`, `-7.1%`)** | `255.6M -> 209.2M` (`-18.1%`) | `5.74M -> 4.50M` (`-21.5%`) / `8.95M -> 2.77M` (`-69.0%`) | Bit-exact RAM `29eaa39c79822796`, pixel-exact PPM |
| Tony Hawk's Pro Skater 3 (`thps3-in-play`, 180f) | `6.90 ms` (`3.97 s`) | **`6.85 ms` (`3.23 s`, `-18.6%` wall)** | `77.9M -> 77.7M` (`-0.2%`) | `1.10M -> 0.99M` (`-10.7%`) / `0.85M -> 1.05M` | Bit-exact RAM `399a1aca861a9804`, pixel-exact PPM |
| Resident Evil 4 (`re4_village`, 180f) | `6.10 ms` (`2.86 s`) | **`5.97 ms` (`2.83 s`, `-2.1%`)** | `83.5M -> 69.3M` (`-17.0%`) | `1.82M -> 0.74M` (`-59.1%`) / `1.51M -> 0.97M` (`-35.7%`) | Bit-exact RAM `ddd17e06dc2121c0` |
| Grand Theft Auto III (`gta3_usa_fixed`, 180f) | `0.70 ms` (`0.45 s`) | **`0.65 ms` (`0.46 s`, `-6.2%`)** | `4.06M -> 3.86M` (`-5.1%`) | `96K -> 83K` (`-14.0%`) / `44K -> 45K` | Bit-exact RAM `c797cbe428621489`, pixel-exact PPM |
| Metal Gear Solid 2 (`mgs2-title`, 180f) | `1.56 ms` (`1.44 s`) | **`1.48 ms` (`1.39 s`, `-5.2%`)** | `14.6M -> 14.3M` (`-2.4%`) | `300K -> 237K` (`-20.9%`) / `498K -> 509K` | Bit-exact RAM `6f59c36ceffadf91`, pixel-exact PPM |

- **What these numbers do not show:** These measurements cover five savestate captures on one low-power Intel N97 UMA system using headless `--bios --gpu vulkan` at 1x scale. They do not measure discrete GPUs, `AArch64` hosts, higher internal resolutions, or live swapchain presentation.

### VU/EE JIT fast-math, expanded XMM allocation, inline XGKICK, COP2 dead-flag elision, and realistic EE cycle costs (post-`882e30c`)

Added an opt-in `Machine::set_fast_math(bool)` performance mode (enabled by default in the live
`ps2emu` core when running on JIT and selectable via `--fast-math` in `ps2emu-dev`; raw
`Machine::new()` / `EeJit::new()` / `VuJit::new()` default to bit-exact mode):

- **Always-on exact EE JIT improvements (`ps2-ee-jit`):**
  - Moved `COP2` `lbl_helper` cold fallback stubs out-of-line (`ColdCop2Stub`) to eliminate
    unconditional jumps and cold helper code from hot COP2 instruction streams.
  - Enabled `is_self_loop` write-back GPR register allocation on loops containing inline COP1 FMAC,
    inline COP2, `LQC2`, and `SQC2` instructions (whose cold stubs already save/restore
    caller-saved GPR slots).
- **VU JIT fast-math, wide XMM allocation, and inline `XGKICK` (`ps2-vu-jit`):**
  - Replaced the 18-instruction `emit_ps2_addsub_avx2` aligner sequence with plain AVX2
    `vaddps`/`vsubps`/`vmulps` plus off-critical-path `emit_ieee_guard_avx` fallback to
    `emit_scaled_mul`/`emit_scaled_add` for exponent-255 / overflow lanes (preserving `0.0 * 0x7FFF_FFFF = 0.0`
    and MAC overflow flags).
  - Freed `Xmm5`, `Xmm9`, and `Xmm10` in fast-math AVX2 mode to expand VF register allocation from
    4 pinned / 6 cached XMMs to 7 pinned / 9 cached XMMs (plus `Xmm11 = ACC`), and inlined
    `DIV`/`SQRT`/`RSQRT` with `vminps`/`vmaxps` clamping.
  - Inlined VU1 `XGKICK` (including in branch delay slots) via `emit_xgkick_thunk` ->
    `jit_xgkick_helper`, streaming entire GIF packets directly from VU1 data memory into the PATH1
    sink without terminating the block or exiting the JIT.
- **EE COP1/COP2 fast-math, COP2 dead-flag analysis, realistic EE cycle costs, and non-interleaved VU1 (`ps2-ee-jit`, `ps2-core`):**
  - Replaced 23-instruction COP1 `emit_aligned_sum` and 27-instruction COP2 `emit_vu0_sum` with
    direct SSE2 `addss`/`subss`/`mulss`/`addps`/`subps` plus `exp == 0xFF` fallback guards.
  - Added backward intra-block COP2 dead-flag liveness (`compute_cop2_skip_flags`) to skip
    `mac_flags`/`status_flags` computation and memory writes on intermediate COP2 FMAC ops
    overwritten before any `CFC2(16/17)`, `CTC2(16)`, `VCALLMS`, or block exit.
  - Added realistic R5900 EE per-instruction cycle costs (`insn_cycles`: 1 cycle ALU/NOP, 2 cycles
    memory/branch/COP1/COP2/MMI, 3 cycles `MULT`, 12 cycles `DIV`; subsequently reverted in `ac68e92`
    to preserve retail IOP `PADMAN` command timing alignment) and removed arbitrary 2048-cycle
    VIF1/VU1 interleaving (`Pipe::vu_slice`) so VU1 microprograms run to completion without
    artificial slice splits.

Measured on `2026-12-25` on Linux `x86_64` (Intel N97, 4c/4t Gracemont, Intel UHD ADL-N,
`--gpu vulkan --scale 1 --headless`, 360 frames from savestates, comparing `882e30c` baseline vs
exact mode and `--fast-math`):

| Scene (Intel N97, 1x Vulkan, 360f) | `882e30c` wall (`us`) | Exact after wall (`us`) | `--fast-math` wall (`us`) | Wall speedup (`fps`) |
|---|---:|---:|---:|---|
| Soulcalibur II (`sc2-fight`) | `19.08 ms` (`15.13 ms`) | `18.27 ms` (`14.40 ms`) | **`15.77 ms` (`12.38 ms`)** | **`-17.3%` (`63.4 fps`)** |
| Resident Evil 4 (`re4_village`) | `14.54 ms` (`5.52 ms`) | `14.00 ms` (`5.24 ms`) | **`11.73 ms` (`4.91 ms`)** | **`-19.3%` (`85.3 fps`)** |
| Tony Hawk's Pro Skater 3 (`thps3-in-play`) | `16.81 ms` (`6.32 ms`) | `16.71 ms` (`6.17 ms`) | **`14.80 ms` (`5.78 ms`)** | **`-12.0%` (`67.6 fps`)** |
| Metal Gear Solid 2 (`mgs2-title`) | `6.75 ms` (`1.75 ms`) | `6.66 ms` (`1.69 ms`) | **`6.72 ms` (`1.74 ms`)** | **`148.8 fps`** |
| Grand Theft Auto III (`gta3-intro-movie`) | `10.29 ms` (`9.89 ms`) | `10.19 ms` (`9.01 ms`) | **`9.47 ms` (`8.33 ms`)** | **`-8.0%` (`105.6 fps`)** |

- **Verification:** Exact mode preserves bit-exact EE RAM hashes across all 5 scenes. `--fast-math`
  was visually verified on frame captures for Soulcalibur II (matching exact `0'07"61` fight clock
  with zero dropped internal frames), Resident Evil 4, Tony Hawk's Pro Skater 3 (`1:54` clock), and
  Grand Theft Auto III.
- **What these numbers do not show:** Headless 1x Vulkan runs on one Intel N97 UMA system do not
  measure discrete GPUs, `AArch64` hosts, higher internal resolutions, or live swapchain/encoder
  pacing.

### Specialized Vulkan shaders, pooled `VkImage` texture cache, VU FMA3/branchless CLIP, and VIF1 `DIRECT` streaming (post-`5dcfadb`)

- **Vulkan GS specialized fragment shaders and pooled hardware `VkImage` texture cache (`ps2-gs-vk`):**
  - Added 9 specialization-constant variants of `raster.frag` (`SPEC_TEX_MODE`, `SPEC_ALLOW_DISCARD`,
    `SPEC_ALLOW_FOG_FORM`) so opaque draws keep Early-Z enabled and textured draws skip runtime
    software VRAM/CLUT decoding.
  - Added `tex_decode.comp` and a 256-entry `TextureCache` in `GpuWorker` decoding all PS2 PSMs,
    `TEXA`, and active-slice CLUT hashes into hardware-sampled `R8G8B8A8_UNORM` `VkImage`s (`set = 1`)
    with VRAM page-mask invalidation.
  - Added size-bucketed `PooledTex` (`Image2D` + 8 immutable-sampler descriptor sets) and
    `decode_ds_pool` recycling tracked per `FrameSlot` (achieving 98.5%–99.3% pool reuse and
    eliminating per-frame `vkAllocateMemory`/`vkFreeMemory` DRM ioctls on streaming VRAM textures).
- **VU JIT FMA3, plain AVX2 fast-math, branchless SSE2 `CLIP`, and inline `FSAND`/`FSOR`/`FSEQ` (`ps2-vu-jit`):**
  - Replaced scalar 10-branch `UpperOp::Clip` (which flushed `fs`/`ft` to memory) with exact
    branchless SSE2 `CLIP` directly on cached XMMs, and used pinned `Xmm8` (`abs_mask`) in
    `UpperOp::Abs` (exact-mode safe).
  - Inlined read-only status flag ops `FSAND`, `FSOR`, and `FSEQ` (exact-mode safe).
  - Under `--fast-math`, emitted plain in-place AVX2/FMA3 (`vfmadd231ps`/`vfnmadd231ps`/
    `vfmadd213ps`/`vfnmadd213ps`) for FMAC ops and 1-instruction `vmaxps`/`vminps` for
    `MAX`/`MINI`, eliminating per-FMAC IEEE guard checks, extra register copies, and cold thunks.
- **VIF1 `DIRECT`/`DIRECTHL` direct-slice streaming to GIF PATH2 (`ps2-gif`, `ps2-vif`, `ps2-core`):**
  - Added `Gif::feed_path2_bytes` (reusing `feed_path_bytes_inner`'s zero-copy `write_image_bytes`
    and `kick_vertices` fast paths) and `Pipe::stream_direct` so active `DIRECT`/`DIRECTHL`
    transfers stream contiguous DMA slices directly into GIF PATH2 without 16-qword `vif.fifo`
    copying.

Measured on `2026-12-25` on Linux `x86_64` (Intel N97, 4c/4t Gracemont, Intel UHD ADL-N,
`--gpu vulkan --fast-math --diag-last 1`, 240 frames per-frame pipelined display loop from
savestates, comparing `5dcfadb` baseline vs after):

| Scene (Intel N97, 240f, `--fast-math`) | 1x `5dcfadb` wall | 1x After wall (`fps`) | 2x `5dcfadb` wall | 2x After wall (`fps`) |
|---|---:|---:|---:|---:|
| Soulcalibur II (`sc2-fight`) | `17.33 ms` (`57.7 fps`) | **`16.09–16.30 ms` (`61.4–62.1 fps`)** | `31.58 ms` (`31.7 fps`) | **`27.15 ms` (`36.8 fps`, `-14.0%`)** |
| Resident Evil 4 (`re4_village`) | `12.69 ms` (`78.8 fps`) | **`11.45 ms` (`87.3 fps`, `-9.8%`)** | `32.32 ms` (`30.9 fps`) | **`19.10 ms` (`52.3 fps`, `-40.9%`)** |
| Tony Hawk's Pro Skater 3 (`thps3-in-play`) | `13.20 ms` (`75.8 fps`) | **`12.56 ms` (`79.6 fps`, `-4.8%`)** | `17.49 ms` (`57.2 fps`) | **`13.39 ms` (`74.7 fps`, `-23.4%`)** |
| Metal Gear Solid 2 (`mgs2-title`) | `8.83 ms` (`113.3 fps`) | **`7.99 ms` (`125.1 fps`, `-9.5%`)** | `26.07 ms` (`38.4 fps`) | **`23.37 ms` (`42.8 fps`, `-10.4%`)** |
| Grand Theft Auto III (`gta3-intro-movie`) | `10.62 ms` (`94.2 fps`) | **`10.39 ms` (`96.2 fps`, `-2.2%`)** | `11.08 ms` (`90.3 fps`) | **`10.76 ms` (`92.9 fps`, `-2.9%`)** |

- **Verification:** All workspace unit and GPU tests pass, exact-mode VU/GIF/VIF/gfx tests preserve
  bit-exact parity, and 1x/2x Vulkan frame dumps for Soulcalibur II, Resident Evil 4, Tony Hawk's
  Pro Skater 3, and Grand Theft Auto III were visually verified with zero rendering artifacts.
- **What these numbers do not show:** Per-frame pipelined CPU readback (`--diag-last 1`) on one
  Intel N97 UMA system does not measure discrete GPUs, `AArch64` hosts, or live DMA-BUF encoder
  pacing.

### Streaming texture-cache admission filter, exact depth/line tracking, adaptive 2-deep DMA-BUF pipelining, and audio recovery (`ac68e92`, `b4910b0`)

- **Vulkan depth invalidation and exact line accounting (`ps2-gs-vk`):**
  - Added dirty depth-target (`zb_meta`) synchronization (`SyncDepthToVram`) when a textured draw
    samples VRAM overlapping a dirty depth buffer, paired with CPU `on_vram_write` invalidation of
    overlapping `zb_meta` entries so freshly uploaded CPU textures are never clobbered.
  - Switched `note_drawn_lines()` to treat sprite/triangle bottom coordinates as exclusive (adding
    `+16` for points/lines), eliminating off-by-one phantom page overlap on 448-line `Z16S`
    targets (cutting redundant `SyncVramToDepth` stalls from `102 -> 1` and phantom `SyncRtToVram`
    syncs from `94 -> 0` on 180-frame driving captures).
- **Per-page streaming VRAM cooldown filter for `TextureCache` (`ps2-gs-vk`):**
  - Tracked per-page VRAM write frequency (`page_last_write_frame` / `page_hot_until_frame`) so
    streaming texture pages rewritten within an 8-frame window bypass `TextureCache` for a
    30-frame cooldown and sample directly from GPU VRAM, while static resident textures stay
    hardware-cached.
  - Cut texture-cache misses by `99.5%–99.8%` (`21,301 -> 116` on Grand Theft Auto III,
    `15,362 -> 32` on Soulcalibur II, `6,541 -> 13` on Resident Evil 4), cut `vkCreateImage`
    allocations by up to `99.7%` (`9,474 -> 32` on Soulcalibur II), and eliminated `72%` of
    texture-split draw calls on Grand Theft Auto III (`53,633 -> 15,004`) while preserving 100%
    resident cache hits (`38,439` hits, `0` invalidations) on Tony Hawk's Pro Skater 3.
- **Adaptive 2-deep 5-slot DMA-BUF pipelining and `FrameClock` audio recovery (`ps2-gs-vk`,
  `apps/ps2emu`):**
  - Expanded `DmabufRing` to 5 slots and enabled adaptive 1-to-2 frame pipelining
    (`set_dmabuf_pipeline_depth(2)`) in `Ps2Console` so light CPU frames on uneven 30 Hz titles
    overlap the prior heavy GPU frame instead of stalling for ~11 ms.
  - Updated `FrameClock` and `worker_loop` to skip `show_after` presentation delays whenever the
    audio buffer is below target, reset `show_after` on fill-mode entry, and tighten fill recovery
    threshold from `-1.25` to `-0.75` frames.

Measured on `2026-12-25` on Linux `x86_64` (Intel N97, 4c/4t Gracemont, Intel UHD ADL-N,
live `Ps2Console` with DMA-BUF ring and real-time 48 kHz audio drain over 4 s per run, testing
both 512-frame and 960-frame audio periods):

| Scene (Intel N97, live `Ps2Console` DMA-BUF) | Before (`p=512` / `p=960`) | After (`p=512` / `p=960`) |
|---|---|---|
| Grand Theft Auto III (driving) | `51.2 / 50.5 fps`, `52 / 56` underruns (`max push_gap 61.0 ms`) | **`59.0 / 59.5 fps`, `0 / 0` underruns (`min_q 1370 / 1821`)** |
| Soulcalibur II (fight) | `59.0 / 59.0 fps`, `2 / 0` underruns (`min_q 412 / 1702`) | **`59.0 / 59.2 fps`, `0 / 0` underruns (`min_q 1010 / 1899`)** |
| Tony Hawk's Pro Skater 3 (Foundry) | `59.5 / 59.2 fps`, `0 / 0` underruns | **`59.2 / 59.2 fps`, `0 / 0` underruns (`min_q 1131 / 2195`)** |

- **What these numbers do not show:** Live `Ps2Console` DMA-BUF runs with a mock host on one Intel
  N97 system do not measure external VA-API encoder contention, discrete GPUs, or higher internal
  resolutions.

### ARM64 JIT, VIF1 streaming, mobile TBDR Vulkan, and division-free scheduler rounds (`f910ae6` to `5e44439`)

Five bit-exact optimization rounds targeting ARM64 (Apple Silicon / Android) and shared core paths,
preserving `#![forbid(unsafe_code)]` across all safe core crates:

1. **AArch64 deferred `VCALLMS` fusion and VU0 `min_commit_at` fast paths (`f910ae6`; `ps2-ee-jit`, `ps2-vu-jit`):**
   - Ported deferred `VCALLMS` with temporary `REG_LIM` clamping and fused `vu0_start_and_exec_cop2`
     into `ps2-ee-jit/src/jit_a64.rs`.
   - Replaced `HashMap<u16, ReleaseAtEnd>` with a flat `Vec<ReleaseAtEnd>`, implemented real
     `code_has_m_bit` / `vu0_has_m_bit` scanning, and ported `min_commit_at` flag-commit fast paths
     in `ps2-vu-jit/src/jit_a64.rs` (eliminating `FmacPipe::advance_by` from Apple M2 sampling).
2. **Zero-copy VIF1 FIFO borrow, O(1) refill math, and stride-1 slice unpacks (`e2f7dad`; `ps2-vif`):**
   - Replaced the per-call 256-byte `self.fifo` copy in `Vif::run_stream` with a zero-copy borrow via
     disjoint field references (`StreamRegs`).
   - Replaced runtime hardware divisions in `Unit::read` and `stream_unpack` with division-free
     `ReadRate` / shift dispatch and an O(1) closed-form fast path in `Progress::advance` when every
     refill tops the 16-quadword FIFO back to full.
   - Added contiguous non-wrapping slice writes (`write_chunks_stride1`) with `[u32; 4]` lane merges
     so LLVM auto-vectorizes stride-1 unpacks in safe Rust.
3. **Mobile TBDR Vulkan barriers, `FxHashMap`, O(1) draw-meta guards, and ARM64 CRC32 CLUT hashing (`714d91d`; `ps2-gs-vk`):**
   - Replaced default SipHash `HashMap` instances across `VulkanGsBackend`, `GpuWorker`,
     `TextureCache`, and `GraphicsPipelines` with a zero-dependency `FxHasher`-backed `FastMap`.
   - Added O(1) `dirty_rt_pages` early-out in `find_color_aliased_depth_rt` and `last_rt_mark`
     fast-path guards in `on_draw` to skip repeated hash lookups on steady render targets.
   - Replaced the unconditional global `cmd_gfx_to_read_barrier()` after every `FrameCmd::DrawRuns`
     with a lazy `vram_buf`-scoped WAR `VkBufferMemoryBarrier` (`cmd_vram_war_barrier`) emitted only
     before subsequent `VramCopy` / `SyncRtToVram` / `SyncDepthToVram` writes, avoiding unnecessary
     mobile TBDR color/depth tile flushes.
   - Added ARM64 hardware CRC32C (`__crc32cd`, runtime-detected via `crc`) for CLUT deduplication
     and active-slice texture-cache hashing in `vulkan::hash_u32_words`.
4. **Inline AArch64 COP1 `DIV.S`/`SQRT.S`/`RSQRT.S`, unaligned load/store pair fusion, and VU0 `entry_reads` (`c4bf05c`; `ps2-ee-jit`, `ps2-vu-jit`):**
   - Inlined bit-exact AArch64 `f64` `FSQRT.D`/`FDIV.D` fast paths for COP1 `DIV.S`, `SQRT.S`
     (reading `ft`), and `RSQRT.S` with near-midpoint and overflow/underflow cold fallbacks.
   - Fused adjacent MIPS unaligned load/store pairs (`LWL+LWR`, `LDL+LDR`, `SWL+SWR`, `SDL+SDR` in
     either order) into single native AArch64 unaligned `LDRSW`/`LDR`/`STR` instructions within
     non-page-crossing RAM.
   - Ported `entry_reads` FMAC hazard bitmask filtering to `ps2-vu-jit/src/jit_a64.rs` so
     non-colliding pending hazards stay on `run_vu0_single_block_fast`.
5. **Division-free IOP timer and DMAC turn fast paths (`5e44439`; `ps2-iop`, `ps2-bus`):**
   - Added `< den` and `< 2 * den` fast paths before 64-bit hardware division in
     `ps2_iop::timers::Timer::advance`, and power-of-two bitmask fast paths for 2-channel and
     4-channel turns in `ps2_bus::dmac::channel_on_turn`.

Measured in alternating A/B runs against baseline `4e2c82b` (`ps2emu-dev run --load-state`, 180
frames, 2x Vulkan pixel-identical PPM verified at frame 60, identical final EE RAM hashes):

| Host & Scene | Baseline (`4e2c82b`) | Optimized (`5e44439`) | Parity |
|---|---|---|---|
| Apple M2 (macOS ARM64, MoltenVK) Soulcalibur II 1x (`vk_1x`) | `9.61–9.66 ms/f` procCPU (`9.14 ms/f` steady) | **`9.43–9.45 ms/f` procCPU (`-2.1%` CPU)** | RAM `1c87334e2a143d28`, PPM identical |
| Apple M2 (macOS ARM64, MoltenVK) Soulcalibur II 2x (`vk_2x`) | `9.69–9.70 ms/f` procCPU (`10.15 ms/f` steady) | **`9.47–9.48 ms/f` procCPU (`-2.3%` CPU, `10.06 ms/f` steady)** | RAM `1c87334e2a143d28`, PPM identical |
| Linux `x86_64` (Ryzen 9 5950X, Vulkan) Soulcalibur II 2x | `34.47B` retired insns | **`34.28B` retired insns (`-189M` insns)** | RAM `78fcf967c63d2932`, PPM identical |
| Linux `x86_64` (Ryzen 9 5950X, Vulkan) Grand Theft Auto III 2x | `1.22–1.23 ms/f` procCPU (`2.18–2.25B` cyc) | **`1.18–1.20 ms/f` procCPU (`-2.5%` cyc)** | RAM `94c9ded33eed7d5f`, PPM identical |

- **Experiments tested and rejected during this series:**
  - Enabling 16 KiB host-page `FastmemArena` on Apple M2 (`fastmem_page_size() <= 16384`) was
    **5.7% slower** (`9.66 -> 10.26 ms/f` procCPU) because disabling `bases.rs` base-register groups
    while adding 16 KiB false-shared `SIGBUS`/backpatch traps outweighed fastmem savings.
  - Triplicating `ps2_vif::stream::Target::all` across all stride modes bloated `Target::unpack`
    code size and regressed Apple M2 CPU time; keeping the specialization scoped to `src.more`
    stride-1 delivered the net win.
  - Recording a per-vertex ADC bitmask in `ps2_gs::Gs::add_strip_of` added `+121M` retired
    instructions because most strips have zero ADC skips; reverted.
  - Enlarging `ps2_core::gfx::Reply` with a recycled `Vec<Batch>` for `Msg::RunMany` regressed
    Apple M2 CPU time (`+0.04 ms/f`) due to larger per-reply copies across 53k batches; reverted.
- **What these numbers do not show:** Apple M2 uses MoltenVK over Apple TBDR silicon rather than a
  mobile Android Mali/Adreno driver; on-device Android Pixel 8 Pro measurements for the full
  mobile optimization series are recorded below.

### Pixel 8 Pro Android ARM64 JIT, VU, and core scheduler rounds (`5d6ccf6` through `3499148`)

Fourteen additional verified local optimization commits targeted mobile Android ARM64 (Google
Pixel 8 Pro, Tensor G3: 1x Cortex-X3 + 4x Cortex-A715 + 4x Cortex-A510, Mali-G715 Vulkan) while
preserving `#![forbid(unsafe_code)]`, 60 Hz internal rendering, and game compatibility:

1. **EE COP2/COP1 codegen, `fast_math`, and register allocation (`5d6ccf6`, `7e708b7`, `2b0e74b`, `1b84ac6`, `cf863ed`, `d305906`, `2641d6f`, `88d3cd9`; `ps2-ee-jit`):**
   - Inlined COP2 `VCLIP`, `CFC2 vi`, `CFC2.I`, and `VNOP`; moved cold COP2 stubs out-of-line;
     and added countdown and idempotent poll-loop fast-forward.
   - Implemented `fast_math` for EE COP1 FMAC and dead COP2 MAC/Status flag elimination, hoisted
     fastmem base-group alignment/range guards, eliminated dead COP1 `FCR31` cause clears, and
     elided redundant `vu0_busy` checks within a block.
   - Hoisted the `FastmemGuard` and `VU_FPCR` (`DN|FZ|RTZ`) scope across the EE frame loop in
     `GfxMode::Threaded` mode so per-slice trampolines avoid serializing `MSR FPCR` instructions.
   - Lazily hoisted hot COP2 NEON constants (`abs_mask`, `exp_mask`, `ovf_guard_max`,
     `mac_bit_weights`) into unused caller-saved `V28..=V31` (preloaded across self-loops).
   - Added a per-block and self-loop write-back COP1 FPR + `ACC` register allocator (`EeFprAlloc`)
     in unused caller-saved `V16..=V27` with direct fastmem `LDR/STR S` loads/stores.
   - Added a COP2 busy-sync NEON retry path (`VNOP`/`VWAITQ` drain -> jump back to inline NEON
     instead of executing the macro vector op in software float) and kept callee-saved GPRs
     resident across non-inline macro-mode COP2 ops.
2. **AArch64 VU0/VU1 JIT `fast_math`, `XGKICK`, and static flag tracking (`605273a`, `cb58a96`, `1b84ac6`; `ps2-vu-jit`):**
   - Implemented `fast_math` and inlined the VU1 `XGKICK` thunk in `ps2-vu-jit/src/jit_a64.rs`.
   - Added static MAC/Status sticky flag tracking, O(1) idle `FdivPipe` drain, and paired `LDP Q`
     trampoline loads.
3. **Threaded graphics pipeline and scheduler overhead cuts (`2f4ceaf`, `4c10ffb`, `cf94558`, `3499148`; `ps2-core`):**
   - Eliminated redundant `gfx` pipeline joins during active unmasked GS `SIGNAL`/`FINISH` IRQs
     (`-88.9%` joins on Soulcalibur II, `45 -> 5` joins/frame while preserving 100% 60 Hz internal
     rendering at `LAG = 4`).
   - Lowered `gfx` `HOLD` from `3` to `1`, pre-reserved 64 KiB DMA staging buffers, recycled GS
     event vectors, and strictly bounded `Queue::free` and `Link::spare` pools (`MAX_SPARE = 16`)
     to keep RSS flat (~517 MiB).
   - Added a self-validating `spu2.next_event()` cache (`CachedSpu2Next`) and skipped idle
     stand-in `vu1`/`vif1`/`gif` event checks in `Machine::catch_up_inner` and `refresh_deadline`
     while `self.gfx.away` is active.

Measured on `2026-12-30` on a Google Pixel 8 Pro (Android, Mali-G715 Vulkan 1x, live release APK
launched directly into the same Soulcalibur II `SLUS-20643` Stage 1 battle savestate, ADPF
performance hints active, Thermal Status `0`, 60 Hz internal rendering verified at ~95K
vertices/frame):

| Build / milestone | Live APK sustained FPS (peak / range) | Notes |
|---|---|---|
| `4e2c82b` (baseline) | `~37.5 fps` (`35-44`) | `ps2emu-dev` 240f `us = 38.57 ms/f` |
| `605273a` (Wave 2: VIF/Vulkan/COP1/VU `fast_math`) | `41.2 fps` sustained over 30s (`39-45`) | `ps2emu-dev` 240f `us = 31.32 ms/f` |
| `2f4ceaf` (Wave 3: VU static flags + `-88.9%` gfx joins) | `46.1 fps` sustained over 34s (`44-49`) | `ps2emu-worker` cycles `-20.8%` |
| `3499148` (Final: frame FPCR/fastmem, COP2 consts, COP1 FPR alloc, busy-sync NEON retry, scheduler cache, bounded pools) | **`50.5 fps` sustained over 60s (`48-59`, `3,031` frames / `60.05s`)** | **`+34.7%` live FPS**, `Thermal Status: 0`, flat `VmRSS = 517 MiB`, bit-exact parity (`ram = 50de187b4b47ff52` fast-math / `3aa2ae3af661becb` exact on 60f) |

- **Rejected experiment during mobile tuning:** Increasing `gfx::LAG` from `4` to `16` dropped
  headless `us` to `21.8 ms/f` only because delayed GS `SIGNAL` IRQs forced Soulcalibur II down
  to 30 Hz internal rendering (alternating `20K` / `76K` vertices per frame); rejected immediately
  to preserve full 60 Hz internal accuracy.
- **Follow-up (`WatchMode::FinishOnly`, `ps2-core`):** Separating `SIGNAL`/`VIF1`-unmasked watching
  (`WatchMode::Tight`, `LAG = 4`) from `FINISH`-only watching (`WatchMode::FinishOnly`,
  `FINISH_LAG = 32`, ~5.3% of an NTSC frame, while `CSR` reads still settle immediately to `LAG`)
  keeps Soulcalibur II bit-identical at full 60 Hz while eliminating ~111 mid-frame EE/`ps2-vu1-gif`
  stalls per frame on `FINISH`-only games such as Metal Gear Solid 2 (live Intel N97 container
  `SLUS-20144` tanker deck: `47.0 fps` / 50 audio underruns in 300f -> `59.9 fps` steady-state /
  0 steady-state audio underruns across frames 301-600).
- **What these numbers do not show:** Live measurements cover one 3D fighting battle scene on one
  Pixel 8 Pro over 60 seconds at 1x Vulkan on USB power. Other games, higher internal scales,
  Adreno GPUs, and longer thermal-soak sessions will vary.

## Android: performance hints and pictures without a copy

The threads that a frame waits for (`ps2emu-worker`, `ps2-gs-vk`, `ps2-vu1-gif` and the app's) are in
one of the system's performance hint sessions (`forge_app::android_perf`), and the GS's pictures go
to the screen as `AHardwareBuffer`s (`forge-gpu-picture`). No thread is bound to a core. Measured on 2026-12-27 on a Pixel 8 Pro, in Soulcalibur II, the
same stage, by hand:

| | Without hints | With hints |
|---|---|---|
| Frames a second | 16 to 21 | 34 to 50 |
| Middle cores, mean clock | 1,063 MHz | 2,107 MHz |
| Fastest core, mean clock | 1,140 MHz | 2,091 MHz |

These are two runs by hand and not the same moment of the game. The phone was on USB, so what the
hints cost in battery is not known. `adb shell setprop debug.emuforge.hints 0` turns them off from
the next start of a game.

## macOS: pictures without a copy

The GS draws into `IOSurface`s that MoltenVK makes (`forge-gpu-picture`), and the app's Metal window,
or a front end's, shows them from there. The CPU does not copy a picture, which is 18 MB a frame at
4x. The effect on speed is not measured.

## Next performance milestones

- Checks of stores against pages with compiled code, and address checks, in EE code. Keeping EE registers across
  linked blocks is not one: the loads that it would save are at most 0.06 % of all instructions in three scenes.
- Draw submission and VRAM uploads of heavy multi-pass 3D scenes above `2x` scale.
- `VIF1`'s FIFO as a count instead of a copy: `VIF1` would read a batch in one piece, without a step for each refill.
- Optional SIMD or scanline batching in `ps2-gs` for full-screen sprite fills and PCRTC display
  readout while preserving exact 1x software rasterizer output.
