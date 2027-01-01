# Architecture

How ps2emu is put together, and how its parts run and talk to each other. All hardware subsystem crates,
the Vulkan 1.1 hardware renderer (`ps2-gs-vk`), the native `x86_64` and `AArch64` (+ 128-bit NEON)
dynamic recompilers (`ps2-ee-jit`, `ps2-vu-jit`, `ps2-iop-jit`), `ps2-core`, `ps2-bios` Stage 3, and
the front-end and developer apps (`apps/ps2emu`, `apps/ps2emu-core`, `apps/ps2emu-lab`, and
`apps/ps2emu-dev` including the opt-in `--features firmware` boundary watch) are implemented on the
shared `ps2-types` interfaces. Each part's page in [the hardware](hw/README.md) says what it rests on.

## The parts

Every crate is made before any part is built, so that one part's work never stops another's build. Each
hardware crate meets the others only through `ps2-types`, and `ps2-core` stays a pure-Rust library with zero
window, audio, or UI dependencies so `apps/ps2emu-core` can export the `forge-c` cdylib cleanly alongside
the standalone app and headless tools.

| Crate / App | What it has |
|---|---|
| `crates/ps2-types` | What the parts share: the time base and clock domains, `Timed` and the deadline, the EE's physical map, the `Device` and `EeBus` traits, the DMA handshake, the interrupt lines, the GIF's paths and what the GS takes |
| `crates/ps2-ee` | The Emotion Engine's processor: the R5900 core, COP0 (exceptions, TLB, caches) and COP1 |
| `crates/ps2-ee-jit` | Native `x86_64` (SSE2) and `AArch64` (128-bit NEON) dynamic recompiler for the R5900 Emotion Engine on `forge-jit-memory` (Linux, macOS, Windows, Android, iOS), with interpreter fallback on other targets |
| `crates/ps2-bus` | The EE's bus: main RAM, the scratchpad, the DMAC, the interrupt controller and the timers |
| `crates/ps2-code-parts` | The memory for compiled code of the EE's and the VUs' recompilers on `forge-jit-memory`: when it is full, only the oldest part of it is emptied |
| `crates/ps2-vu` | VU0 and VU1, with their code and data memories |
| `crates/ps2-vu-jit` | Native `x86_64` (SSE2) and `AArch64` (128-bit NEON) dynamic recompiler for VU0 and VU1 on `forge-jit-memory` (Linux, macOS, Windows, Android, iOS), with interpreter fallback on other targets |
| `crates/ps2-vif` | VIF0 and VIF1 |
| `crates/ps2-gif` | The GIF: PATH1, PATH2 and PATH3, and which runs |
| `crates/ps2-gs` | The Graphics Synthesizer 1x software renderer, VRAM, and display controller |
| `crates/ps2-gs-vk` | Vulkan 1.1 hardware GS renderer (`1x` to `8x`, dedicated MTGS worker thread, 3-tier dynamic state with 9 specialized shader variants, pooled 512-entry `VkImage` texture cache with streaming-page filter, whole-page GPU `TRXDIR=2` local copies, persistent `VkPipelineCache`, MoltenVK portability on macOS/iOS, zero-copy Unix `Screen::share`, `forge-gpu-picture` shared picture ring on Android `AHardwareBuffer` and macOS, and 5-slot adaptive Linux DMA-BUF streaming ring) |
| `crates/ps2-ipu` | The image processing unit (including MPEG-1/2 `IDEC`/`BDEC`/`VDEC` decoding) |
| `crates/ps2-iop` | The I/O processor's `forge-r3000` MIPS I core, 2 MB RAM, 1 KB fast scratchpad, 13-channel DMA, 26-line interrupt controller and six timers |
| `crates/ps2-iop-jit` | Native `x86_64` and `AArch64` dynamic recompiler for the R3000A I/O processor on `forge-jit-memory` (Linux, macOS, Windows, Android, iOS), with interpreter fallback on other targets |
| `crates/ps2-sif` | The SIF between the EE and the I/O processor |
| `crates/ps2-spu2` | SPU2, the sound processor |
| `crates/ps2-cdvd` | The CD and DVD drive, plus read-only ISO 9660 and UDF filesystem readers (`fs`) |
| `crates/ps2-sio2` | SIO2: DualShock 2 controllers (with analog pressures and rumble), 8 MB memory cards, and multitap scaffold |
| `crates/ps2-bios` | Our own BIOS: the EE kernel, the I/O processor's kernel and the `rom0:` modules |
| `crates/ps2-core` | The pure-Rust core library: owns every part in `Machine`, drives the one `Deadline` and video `FrameClock`, catches parts up at the deadline and on access, enforces the processor slice rule, sideloads ELF32 MIPS executables (`elf`), computes canonical title identity (`identify`), and saves or restores all 13 savestate sections in order |
| `apps/ps2emu` | Standalone app and `forge-app::standalone` live-core (`Pace::Own`) adapter: worker thread, DualShock 2 controls, flat settings, 8 MB memory card persistence, Linux desktop integration, and Android `android_main` ([Using ps2emu](using.md)) |
| `apps/ps2emu-core` | Thin `cdylib` crate exporting the `forge-c` C ABI (`forge_c::export!(ps2emu::CORE, ps2emu::ASSETS)`) with embedded DualShock 2 controller SVG, normalized layout TOML, icon PNG, and canonical `identify` |
| `apps/ps2emu-lab` | Unattended batch runner and interactive Unix-socket session tool on `forge-lab` (`identify`, `sweep`, `summary`, `pack`, `serve`, `ask`, `reload`; [Development](development.md)) |
| `apps/ps2emu-dev` | Headless developer CLI for sideloading ELFs, IOP `.irx` modules, and discs and running `run`, `verify`, `core`, `reload`, `info`, and opt-in `--features firmware` `compare` and `boundary-diff` ([Development](development.md)) |

## Time

**The Emotion Engine's cycle is the one time base** (`Cycle`, EE cycles since power-on). Every other clock is
a domain with a fixed ratio to it, and a part in another domain works out its own cycles from the EE's when it
catches up, so no clock can drift. Time is counted in EE cycles everywhere, on the I/O processor's side too.

| Clock | Rate | EE cycles to its own | Source |
|---|---|---|---|
| Emotion Engine, VU0 and VU1 | 294.912 MHz | 1 to 1 | ps2tek, "EE Architecture", "VU Architecture" |
| The EE's bus and DMAC | half the EE's | 2 to 1 | ps2tek, "DMA Controller (DMAC)" (one quadword per bus cycle, at half the EE's clock) and "EE Timers" (about 147 MHz) |
| I/O processor, the console's own mode | 36.864 MHz | 8 to 1 | ps2tek, "CDVD Reads and Seeks" (`IOP_CLOCK`); the ratio is worked out from the two clocks |
| I/O processor, PlayStation mode | 33.8688 MHz | 1280 to 147 | ps2tek, "BIOS PlayStation Compatibility"; the ratio is worked out |
| SPU2's samples | 48 kHz; 44.1 kHz in PlayStation mode | 6144 to 1; 327,680 to 49 | ps2tek, "BIOS PlayStation Compatibility"; the ratios are worked out |
| A video line | 9370 bus cycles in NTSC, 9436 in PAL | 18,740 and 18,872 to 1 | ps2tek, "EE Timers" |
| A frame | 262 lines in NTSC (240 out of blank, 22 in it), 312 in PAL (286 and 26) | | ps2tek, "EE Timers" |
| The GS | not known: ps2tek gives only a fill rate | | a test program that times drawing would settle it |

### Which part leads, and when the others run

- **The Emotion Engine leads.** It runs instruction after instruction and compares its time with **one number,
  the deadline**: the earliest next event of all the other parts. It never asks any part anything in its loop.
- **Every other part is `Timed`.** It says when it could next be seen by another part or raise an interrupt
  (`next_event`), which may be too early but is never too late, and runs over many cycles in one call
  (`catch_up(to)`). A part that has nothing to do until somebody writes to it says `NEVER`.
- **At the deadline,** the core catches up each part whose next event has come, in the order of the
  savestate's sections, and gathers the earliest next event again.
- **When the EE reads or writes a part,** the access carries its time, and the part first catches itself up to
  it if the answer could depend on that. A write that gives a part an earlier next event moves the deadline
  earlier (`Deadline::earlier`).
- **Nobody catches a part up in every instruction.** Only what reads it back needs it: a status read, a
  register that changes what it does, the deadline.
- **Lazy and step by step give the same state.** Each part has a test that runs it both ways and compares
  (`lazy_matches_stepped`).

### What runs late, and what can see it

- **Lazy parts** (the DMAC, the timers, the VIFs, the GIF, the GS, the IPU, the SIF, SPU2, the drive and SIO2)
  are behind the EE between deadlines. Nothing can see that: everything that could see them is either a
  deadline, when they catch up first, or an access, which makes them catch up first.
- **The other processors, the I/O processor and the vector units in micro mode, run in slices.** A processor's
  next instruction could change what the EE sees at any time, so it cannot give an exact next event without
  being run. Each is caught up when the EE touches what it shares with it (the SIF's registers, the I/O
  processor's RAM, a vector unit's memory or registers), and at least once per slice. **What one of them does
  to another part is seen at most one slice late.** This is the one place where the design is not exact. How
  short a slice has to be is **not known**: custom SIF ELFs, ps2autotests' VU tests and games will settle it,
  and the value goes here with the test that set it. The defaults, in EE cycles, are 4,096 for VU0, 32,768 for the
  I/O processor, and 256 for VU1 while it runs with the DMAC (`GfxMode::Lockstep` and the interpreters). With 4,096
  for VU1, a game that sends many short programs took 99 % of a field to draw a picture instead of 65 %, and made one
  every two fields.
- **Known gaps of the graphics thread:** interrupts of the GS arrive late while DMA ends early, and the two offset each
  other. A `DIRECT` right after an `MSCAL` or `MPG` can go before an earlier `XGKICK`. Details are in
  [The graphics thread](#the-graphics-thread).

### Who can hold up whom

- A **DMA channel** is held up by its peer: the peer says how many quadwords (or, on the I/O processor's side,
  words) it took or gave, and a full FIFO takes fewer. The DMAC asks again when the peer's DMA request is up.
- The **GIF** holds up a path while another one runs: PATH1 before PATH2 before PATH3, and a running path is
  never taken over. A masked PATH3 waits with its data in its FIFO.
- **VIF1's `DIRECTHL`** waits while PATH3 is in image mode (ps2tek, "VIF Commands").
- Channels that can run at the same time take turns on the bus, of 32 bus cycles each. The turn follows from the bus
  time alone, so it does not depend on how time is cut into calls (`dmac.rs`, `TURN`).
- How the DMAC shares the bus with the EE (`D_CTRL`'s cycle stealing and release cycle) is **not known** beyond
  the registers ps2tek names; a timing test program would settle it.

### The graphics thread

While `Machine::run_frame`, `run_ee_until` or the fast headless loop runs with the recompilers, VIF1, VU1, the
GIF and the GS front end are away from the machine, on a worker thread (`ps2-core`'s `gfx` module). The DMAC
stays with the EE. The two sides share no memory.

- **What goes over.** The DMAC's bursts for VIF1 and PATH3 are copied out of memory when they are read, and
  each burst and register write carries its simulated time. A batch ends every 8,192 cycles while there is work.
  It goes over at once while the worker is awake. While it sleeps, up to 1 batch is held back (`HOLD = 1`) so
  that up to 2 go over together for one wake-up.
- **What comes back.** The answer to a batch is taken 4 batches later (`LAG = 4`) when VIF1 or SIGNAL can
  interrupt the EE (`WatchMode::Tight`), 32 batches later (`FINISH_LAG = 32`) when only FINISH is watched
  (`WatchMode::FinishOnly`, letting the EE pipeline across multi-pass scenes without stalling on every batch),
  or 64 (`FAR_LAG = 64`) when none of VIF1, SIGNAL, or FINISH can interrupt the EE (`WatchMode::None`).
  The EE waits there if the worker is behind. So an event reaches the EE late by a simulated time that does
  not depend on the host.
- **DMA end** comes when the data has left memory, with up to 65,536 quadwords waiting in front of each of VIF1
  and PATH3. A burst names how much of the other stream has to be taken before it, which keeps their order.
- **Known gap: two errors that nearly cancel.** An interrupt for SIGNAL or FINISH reaches the EE up to 5 batches late,
  41,340 cycles at most in the games measured. DMA ends early, as nothing waits for a full FIFO. A game can send
  its picture in about 38 pieces, where the handler of SIGNAL starts the next one. Then both change how long a picture takes: 64.2 %
  of a field on the graphics thread, 61.8 % in lockstep with a slice of 16 cycles, and 51.6 % on the graphics thread
  with interrupts at most 4,452 cycles late. So the two have to be corrected together.
- **SIGNAL.** A second one waits until the EE has cleared the first in `CSR`.
- **Joins,** where the EE waits for the worker to reach its own time: VU1 memory, VIF1 and GIF registers other
  than the two status registers, readback, `SIGLBLID`, a read of `CSR`, `VIF1_STAT`, `GIF_STAT` or `VPU_STAT` on
  its own, and the end of a frame. In a loop that waits for a status or for `CSR`, the reads after the first
  join only every 2,048 cycles, and only while something is under way. After a frame everything is back in the
  `Machine`.
- **A readback over VIF1 joins once for up to 4096 quadwords.** The answer brings a copy of what comes next. The EE's
  end hands it to the DMAC, and sends what was taken with the next batch. Anything else that is sent to the worker ends
  the copy, so the FIFO counts and savestates are those of single steps.
- **VIF1 reads the data where it lies.** The worker takes the time in steps in which VIF1 reads half of its FIFO.
  Commands that only change VIF1's registers and VU memory run over several steps at once, straight from the batch's
  data (`Pipe::stream`, `Vif::run_stream`). A stretch ends where a step could do more than refill the FIFO: a tag or
  other data arrives, PATH3 can go on, VU1's slice is due, or the command does something else. `UNPACK` has one loop for
  each format, sign and way of writing. `MODE` 1 to 3, filling writes and masks that differ between cycles take
  `Vif::catch_up_direct_streaming`, which steps through the FIFO.
- **VU1 runs behind VIF1,** by up to 2,048 cycles (`VU_SLICE = 2048`) while VIF1 has something to do. It is
  brought up to VIF1's time before PATH3 gets data and before a `DIRECT`, so that an earlier `XGKICK` goes first.
  What VIF1 writes to VU1's memory can reach a running program up to 2,048 cycles early.
- **Known gap:** a `DIRECT` within the same 32 cycles after an `MSCAL` or `MPG` can still go before an earlier `XGKICK`.
- **Checks.** `GfxMode::Inline` does the same on one thread and has to give the same state. `GfxMode::Lockstep`
  runs these parts with the DMAC, as the interpreter always does.

The delays and the queue lengths are ours, not the console's.

## How they talk

| Between | Where they meet |
|---|---|
| EE and every device on its bus | `EeBus` and `Device`: reads and writes of 8 to 128 bits at an offset in the device's region, each with its cost in EE cycles |
| EE and the scratchpad | through its virtual map only; the bus owns the scratchpad, as the DMAC reaches it too (`EeBus::scratchpad`) |
| DMAC and VIF0, VIF1, GIF, IPU, SIF, scratchpad | `DmaPeer`: `dreq`, `transfer_qwords`, `transfer_tag_upper`, `end`; channels 0 to 9 |
| I/O processor's DMA and SIF, drive, SPU2, SIO2 | `IopDmaPeer`: the same handshake in 32-bit words; channels 0 to 12 |
| EE and I/O processor | the SIF: its FIFOs, with the EE's channels 5, 6 and 7 at one end and the I/O processor's 9, 10 and 2 at the other, its mailbox registers at the same offsets on both buses, and the EE's view of the I/O processor's RAM at 1C000000h |
| VIF0 and VU0, VIF1 and VU1 | the VIF writes the unit's memories and starts its programs |
| VU1, VIF1, DMAC and the GIF | PATH1 (`XGKICK`), PATH2 (`DIRECT`, `DIRECTHL`) and PATH3 (channel 2) |
| GIF and GS | `GsInput`: register writes, and image data either way; never bus writes |
| EE and the GS | the GS's privileged registers, a `Device` at 12000000h |
| Every part and the interrupt controllers | `Lines`: a part raises a line, and the controller takes the raised lines when it catches up. On the EE, the controller drives INT0 and the DMAC drives INT1 |
| The GS's display controller and the timers | the video lines and the vertical blank, by the timing above |

## Pictures, sound and savestates

`ps2-core` exposes explicit 1x RGBA8888 picture readout from the GS's display controller
(`Machine::readout_picture`) and 48 kHz interleaved stereo sample draining from SPU2 (`Machine::drain_sound`).
`apps/ps2emu` drives `Machine::run_frame` on its live-core (`Pace::Own`) worker thread, pushing audio into
`SoundFeed`, signaling the host `Waker` when each frame is ready, and sharing the same core adapter with
`apps/ps2emu-core` (`forge-c`). `apps/ps2emu-lab` and `apps/ps2emu-dev` consume `ps2-core` directly
for unattended sweeps and headless verification.

**Savestates** use forge's `forge-state`. Each crate with state has **one section with a version**, saved in
this order, and its state is plain data: numbers, arrays and byte sequences, no pointers or handles. A test in
each crate pins the section's layout (`the_saved_layout_of_..._is_pinned`).

| Order | Tag | Version | Crate | What is in it now |
|---|---|---|---|---|
| 1 | `PS2 ` | 2 | `ps2-core` | the time, slice length, which sliced processors (IOP, VU0/VU1 micro) are active, and the DMA streams and GS events that wait between the EE and the graphics thread (version 1 states remain readable) |
| 2 | `EE  ` | 1 | `ps2-ee` | its time, PC, delay-slot state, 32 128-bit GPRs, `HI`/`LO`/`HI1`/`LO1`/`SA`, COP0 registers, 48-entry TLB and timer, COP1 registers and FPU state, and visible I-Cache and D-Cache state |
| 3 | `EBUS` | 4 | `ps2-bus` | its time, main RAM, the scratchpad, `INTC_STAT`, `INTC_MASK`, `int0_assert_at`, raised lines, the DMAC and its ten channels (including in-flight chain/MFIFO/interleave state), the four timers, the PAL/NTSC timing flag, and the `MCH_RICM`/`MCH_DRD` Direct RDRAM chip state, and the cycle that each timer has counted to (version 1 to 3 states remain readable with defaults) |
| 4 | `VU  ` | 3 | `ps2-vu` | VU0 and VU1 memories, `vf`/`vi`/`ACC`/`Q`/`P`/`I`/`R`/`TPC`/`CMSAR0`/`CMSAR1`, flags, FMAC/FDIV/EFU/XGKICK pipelines, signals, IRQs, slice length, 1-cycle integer branch delay state (`v2`), and FMAC `FSSET` sticky-Status pipeline flags (`v3`; version 1 and 2 states remain readable with defaults) |
| 5 | `VIF ` | 1 | `ps2-vif` | VIF0 and VIF1 registers, FIFOs, command/UNPACK state, PATH3 mask, signals, IRQs and action queues |
| 6 | `GIF ` | 1 | `ps2-gif` | its time, registers, arbiter, PATH3 mask/DMA flags, GIFtag parser state, internal `Q` and 16-quadword PATH3 FIFO |
| 7 | `GS  ` | 2 | `ps2-gs` | its time, 4 MB VRAM, 19 privileged registers, video timing, IRQs, general/context/transfer registers, dual-bank CLUT cache and vertex queue (version 1 states remain readable with defaults) |
| 8 | `IPU ` | 2 | `ps2-ipu` | its time, control/BP registers, internal and input/output FIFOs, active command state, `IQ`/`VQ` tables, thresholds, macroblock buffers, and MPEG DC predictors / streaming `BDEC`/`IDEC` state (version 1 states remain readable with default MPEG state) |
| 9 | `SIF ` | 1 | `ps2-sif` | its time, six mailbox/control registers and three fixed-capacity word FIFOs (`sif0`, `sif1`, `sif2`) |
| 10 | `IOP ` | 2 | `ps2-iop` | its EE/IOP cycles, PS1/PAL flags, `forge-r3000` CPU core, 2 MB RAM, 1 KB fast scratchpad (`v2`), INTC, 13 DMA channels/control registers and six timers (version 1 states remain readable with zeroed scratchpad) |
| 11 | `SPU2` | 5 | `ps2-spu2` | its time, 2 MB sound memory, both cores' 24-voice BRR ADPCM/ADSR/pitch/sweep and AutoDMA state, `PMON`/`NON`/`ESA` (`v4`), effect/reverb and SPDIF register readback storage (`v5`), global volumes, sample counter, IRQs and sample ring buffer (version 1 to 4 states remain readable with defaults) |
| 12 | `CDVD` | 1 | `ps2-cdvd` | its time, N/S command registers and FIFOs, drive status, disc metadata, NVRAM config, RTC state, sector/TOC buffers and IRQs |
| 13 | `SIO2` | 2 | `ps2-sio2` | its time, `SEND3`/`SEND1..2`/`CTRL`/`RECV1..3`/`ISTAT`, 8,192-byte FIFOs, transfer timing and pad/memory-card/multitap protocol state (8 MB card flash excluded; version 1 states remain readable) |

`ps2-bios` has no section: what it keeps is in the processors' RAM. The rest of each part's state is added to
its section as the part is built; [savestates](savestates.md) says how a section changes.
