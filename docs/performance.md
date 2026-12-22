# Performance

This page records verified, bit-exact interpreter, scheduler, and software rasterizer optimizations
in `ps2emu` and their measured impact on `ps2emu-dev run`. Every change is verified to keep
per-frame state and savestate reload (`ps2emu-dev reload`) bit-identical.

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
   - Added `CachedDrawKey` triangle-strip fast path, `u32` bulk staging copies, and a 512-bit
     `dirty_rt_pages` bitmask in `VulkanGsBackend::on_draw`.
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
     `Gif::feed_path1_bytes` -> `GsInput::kick_packed_vertex`) and cached `DrawAttrs` on `Gs`.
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

## Next performance milestones

- Further EE COP2/COP1 and VU1 register allocation improvements for heavier 3D titles.
- Optional SIMD or scanline batching in `ps2-gs` for full-screen sprite fills and PCRTC display
  readout while preserving exact 1x software rasterizer output.
