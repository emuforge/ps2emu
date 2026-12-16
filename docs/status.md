# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on ps2emu belongs in its compatibility database on emuforge.org, and never here.

## The console

Every part has its crate, its shared interfaces (`ps2-types`) and its savestate section
([architecture](architecture.md)).

| Subsystem | Crate | Status |
|---|---|---|
| Emotion Engine (R5900, MMI, COP0, TLB, caches, COP1) | `ps2-ee` | Implemented (MIPS III/IV + full R5900 MMI, 48-entry paired TLB, visible I-Cache/D-Cache and 20 `CACHE` ops, PS2 single-precision COP1; unit tests and `lazy_matches_stepped` verified; pinned `ps2autotests`: `cpu/ee/*` 6/6 PASS, `memory/ee/*` 1/1 PASS, `cpu/ee_simd/*` 4/6 PASS, `cpu/ee_fpu/*` 3/9 PASS, `cpu/ee_cop0/*` 0/1) |
| EE bus, RAM, scratchpad, DMAC, INTC, timers | `ps2-bus` | Implemented (all 10 DMA channels in normal, chain, interleave and MFIFO modes; INTC INT0 and DMAC INT1/CPCOND0; all 4 timers with gating and SBUS hold; streaming 4 KB `KPUTCHAR` drain; unit tests and `lazy_matches_stepped` verified; pinned `ps2autotests`: `dma/dmac/*` 2/2 PASS, `dma/spr/*` 2/3 PASS; custom timer ELFs pending) |
| GIF (PATH1/2/3 arbiter, GIFtag parser, PATH3 FIFO/masking) | `ps2-gif` | Implemented (strict PATH1 > PATH2 > PATH3 arbitration, PACKED/REGLIST/IMAGE modes, `GIF_MODE`/`MSKPATH3` masking, 16-quadword PATH3 FIFO and GS->EE readback; unit tests and `lazy_matches_stepped` verified; custom GIF ELFs pending) |
| Graphics Synthesizer (1x software renderer, VRAM, PCRTC) | `ps2-gs` | Implemented (4 MB VRAM, PSMCT32/24/16/16S, PSMZ32/24/16/16S, PSMT8/4/8H/4HL/4HH + CLUT cache, exact 1x point/line/triangle/sprite rasterizer, host/local/VRAM transfers, NTSC/PAL VBlank IRQs and 1x RGBA8888 readout; unit tests and `lazy_matches_stepped` verified; pinned `ps2autotests`: `gs/*` 0/2, `SIGNAL`/`LABEL` masked `SIGLBLID` bit updates pending) |
| Vector Units (VU0 and VU1, micro and macro modes) | `ps2-vu` | Partially implemented (PS2 float rules, upper binary decode, typed lower ISA, `Cop2` macro-mode trait, FMAC 4-cycle RAW/flag pipelines, FDIV 7/13-cycle pipeline, VU1 EFU and `XGKICK` PATH1 streaming; raw micro-mode lower 32-bit binary decoding and EE COP2 wiring pending; unit tests and `lazy_matches_stepped` verified; pinned `ps2autotests`: `cpu/vu0_macro/*` 0/2, `vu/*` 0/7) |
| VIF0 and VIF1 (FIFO, commands, UNPACK, PATH2) | `ps2-vif` | Partially implemented (8/16-quadword FIFOs, `MPG`/`MSCAL`/`MSCALF`/`MSCNT`/`DIRECT`/`DIRECTHL`/`MSKPATH3`/`FLUSHE`/`FLUSH`/`FLUSHA`, double-buffer `BASE`/`OFFSET`/`TOPS`/`ITOPS` tracking, and 1:1 unmasked `MODE == 0` `UNPACK` for `S`/`V2`/`V3`/`V4` at 32/16/8-bit widths; `V4-5`, `VIFn_CYCLE` skip/fill, `VIFn_MASK` write masking and `VIFn_MODE` 1..=3 decompression pending; unit tests and `lazy_matches_stepped` verified; pinned `ps2autotests`: `dma/vif/*` 1/6 PASS (`mskpath3`)) |
| I/O Processor (`forge-r3000`, 2 MB RAM, 13-ch DMAC, INTC, 6 timers) | `ps2-iop` | Implemented (MIPS I R3000A via shared `forge-r3000` verified at 55,000 / 55,000 PASS on `SingleStepTests/r3000`, 26-line INTC, 6 timers with exact rational external clocks, 13-channel DMAC with burst/slice/linked-list/chain modes and OTC; unit tests, SIF loopback integration tests and `lazy_matches_stepped` verified; `ps2autotests` `iop/` pending) |
| Subsystem Interface (EE <-> IOP mailboxes and SIF0/1/2 FIFOs) | `ps2-sif` | Implemented (dual-bus register rules for `MSCOM`/`SMCOM`/`MSFLG`/`SMFLG`/`CTRL`/`BD6` and fixed-capacity SIF0/SIF1/SIF2 FIFOs with DMA backpressure; unit, loopback, and 55-ELF `ps2autotests` SIF RPC `BIND`/`CALL`/`OTHER_DATA`/`REND` round-trips verified) |
| CD/DVD drive (`forge-disc` CD, ECMA-267 DVD-ROM, ECMA-119 ISO 9660, ECMA-167/OSTA UDF) | `ps2-cdvd` | Implemented (N/S commands, 24x CD / 4x DVD seek and read timing, 2048/2328/2340 B CD and 2064 B DVD frames over IOP DMA ch 3, deterministic RTC, read-only ISO 9660 and UDF filesystem readers for `SYSTEM.CNF` and `BOOT2`; unit tests and `lazy_matches_stepped` verified; custom CDVD ELFs pending) |
| Sound Processor (SPU2 register map, 2 MB RAM, normal and AutoDMA) | `ps2-spu2` | Partially implemented (full 2-core register map, 2 MB sound RAM, manual FIFO and normal IOP DMA ch 4/7 with `IRQA`, double-buffered AutoDMA stereo PCM at 48 kHz / 44.1 kHz; per-voice ADPCM/ADSR/interpolation/reverb omitted as undocumented in ps2tek; unit tests and `lazy_matches_stepped` verified) |
| Serial I/O 2 (DualShock 2, 8 MB memory card, multitap scaffold) | `ps2-sio2` | Implemented (register map, 2 KB FIFOs, IOP DMA ch 11/12, DualShock/DualShock 2 commands including analog pressures and two rumble motors, 8 MB PS2 flash memory card commands and superblock excluding flash from savestates; multitap subcommands and MagicGate `F0h` XOR not known; unit tests verified) |
| Image Processing Unit (bitstream FIFO, `BCLR`/`FDEC`/`SETIQ`/`SETVQ`/`CSC`/`PACK`/`SETTH`) | `ps2-ipu` | Partially implemented (control/BP/TOP registers, 8-quadword FIFOs, DMA ch 3/4, `BCLR`/`FDEC`/`SCD`/`SETIQ`/`SETVQ`/`CSC`/`PACK`/`SETTH`; MPEG-1/2 `IDEC`/`BDEC`/`VDEC` decode tables set `ECD` pending full H.262 decode; unit tests verified) |
| Core scheduler, ELF sideloader, canonical title identity, frame clock, subsystem wiring and savestates | `ps2-core` | Implemented (one `Deadline` EE loop, NTSC/PAL `FrameClock`, bare-metal and BIOS-booted ELF32 MIPS loaders with `StopReason::Exited` and streaming `KPUTCHAR` / read-only `IopTtyRing` drain, canonical `identify` shared by all front ends, EE DMAC and IOP peripheral routing across all hardware crates, VIF/VU/GIF/GS pipeline pumping, atomic 13-section save/load, picture readout and sound drain; unit and cross-subsystem integration tests verified) |
| Built-in BIOS (`ps2-bios`) | `ps2-bios` | Stage 3 P0 implemented (MIPS assembler, deterministic 4 MB `ROMDIR`/`EXTINFO`/`ROMVER` image, `SYSTEM.CNF` parser, shared `BFC00000h` reset vector, boot TLB index 0 scratchpad, Stage 1/2/3 EE syscalls including cooperative EE threads `20h..26h`/`29h..3Ah`/`3Ch..3Eh`, semaphores `40h..46h`, INTC/DMAC handler queues `10h..13h`, `4Ah`/`4Bh`, `76h..7Ah`, `IOPBOOT`, 14 boot-resident IOP kernel/service IRXs including `SIFCMD 17h` `sceSifGetOtherData` and `FILEIO 80000001h` `fno=3` stdout sink -> `IOMAN 07h` TTY ring, and 7 on-demand `rom0:` IRXs driving real SIO2/CDVD/SPU2 hardware; pinned `ps2autotests`: `55 / 55` boot and print stdout, `21 / 55` exact `.expected` PASS including `kernel/ee/thread/` 2/8; IOP `THREADMAN`/`SYSCLIB`, `UDNL` reboot, disc/ELF launcher, and EE kernel edge cases pending; [the BIOS](hw/bios.md)) |

## The app

- `apps/ps2emu`: standalone PlayStation 2 emulator app (`forge-app::standalone`, `Pace::Own` live
  core on a dedicated worker thread with clean unload/reload), loading `.iso`, `.cue`, `.chd`, and
  `.elf` files, exposing DualShock 2 controls (16 buttons, 4 stick axes, 12 analog pressures, and
  two rumble motors), flat settings (`region`, `disc_speed`, `cpu`, `port1_card`, `port2_card`),
  persistent 8 MB memory cards (`cards/port1.sav`, `cards/port2.sav`) preserved across savestates,
  Linux desktop integration (`packaging/linux/ps2emu.desktop`, `packaging/linux/ps2emu.png`), and
  Android `android_main` entry point with adaptive icon (`packaging/android/icon.png`,
  `packaging/android/background`; [Using ps2emu](using.md)).
- `apps/ps2emu-core`: pure `forge-c` v0.2 cdylib (`forge_c::export!(ps2emu::CORE, ps2emu::ASSETS)`)
  for live-core front ends, embedding the brand-free DualShock 2 controller SVG, normalized layout
  TOML, icon PNG, and canonical `identify`.
- `apps/ps2emu-lab`: unattended batch runner and interactive session tool on `forge-lab`
  implementing `identify`, `sweep`, `summary`, `pack`, `serve`, `ask`, and `reload`
  ([Development](development.md)).
- `apps/ps2emu-dev`: headless ELF32 runner and developer CLI implementing `run` (bare-metal or
  `--bios` / `--with-bios`, `"stop":"exit"`, streaming `--kputchar` and IOP TTY stdout, and
  `--trace-syscalls`), `verify`, `core`, `reload`, `info`, and the opt-in `--features firmware`
  `compare` boundary watch (off by default; refuses measured commands when enabled;
  [Development](development.md)).

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing here. Take a row out when a test shows that it is kept.

| | Missing |
|---|---|
| 3 | `ps2-bios` Stage 3 remaining pieces (IOP `THREADMAN`/`SYSCLIB`, `UDNL` reboot, disc/ELF launcher, and EE kernel thread/INTC/DMAC/TLB edge cases) so commercial PlayStation 2 discs boot with no proprietary BIOS |
| 7 | remaining hardware subsystems and edge cases: SPU2 per-voice ADPCM/ADSR/interpolation/reverb, IPU MPEG-1/2 `IDEC`/`BDEC`/`VDEC` decoding, VU micro-mode lower 32-bit binary decoding and EE COP2 wiring, VIF `V4-5`/`CYCLE`/`MASK`/`MODE` 1..=3 unpacking, GS `SIGNAL`/`LABEL` masked `SIGLBLID` and intra-page VRAM/CLUT swizzle, and EE FPU/COP0 edge cases |
| 8 | automatic speed standard and benchmark measurements; EE and VU recompilers on `forge-jit-memory`; WebAssembly target to be decided by the owner after the interpreters are measured |
| 9 | remaining 34 / 55 pinned `ps2autotests` mismatches (`SingleStepTests/r3000` 55,000 / 55,000 and `ps2autotests` 21 / 55 now pass), custom freestanding ELFs for subsystems absent from `ps2autotests`, and playtest sweeps on owners' libraries |
| 10 | nothing is missing (`ATTRIBUTION.md` names each source and license, enforced by `cargo deny check`) |

## Known gaps and guesses

- **The other processors run in slices:** what the I/O processor or a vector unit in micro mode does to another
  part is seen at most one slice late, and the slice's length is not known yet
  ([architecture](architecture.md#what-runs-late-and-what-can-see-it)).
- **Emulator-credited values in `ps2-cdvd` (per the ps2tek caveat in `ATTRIBUTION.md`):** five constants in
  `crates/ps2-cdvd/src/lib.rs` (`EMULATOR_CONTIGUOUS_DELTA_CD = 8`, `EMULATOR_CONTIGUOUS_DELTA_DVD = 16`,
  `EMULATOR_MECHACON_VERSION = 00020603h`, `EMULATOR_FORBID_DVD_RESULT = 0x05`,
  `EMULATOR_OPEN_CONFIG_RESULT = 0x00`) rest on values that ps2tek credits to emulator behavior rather than
  hardware measurement, and remain marked for hardware/test-program verification ([CD/DVD](hw/cdvd.md)).
- **Deferred hardware detail awaiting public sources or tests:** VU micro-mode lower 32-bit binary encodings
  and EE COP2 macro-mode wiring ([VU](hw/vu.md)), VIF `UNPACK V4-5`, `VIFn_CYCLE` skip/fill, `VIFn_MASK`
  write masking and `VIFn_MODE` 1..=3 decompression ([VIF](hw/vif.md)), SPU2 per-voice
  ADPCM/ADSR/interpolation/reverb ([SPU2](hw/spu2.md)), IPU MPEG-1/2 `IDEC`/`BDEC`/`VDEC` macroblock decode
  tables ([IPU](hw/ipu.md)), SIO2 multitap (`21h`) subcommands and MagicGate (`F0h`) XOR ([SIO2](hw/sio2.md)),
  and intra-page GS VRAM / CSM1 CLUT swizzle tables ([GS](hw/gs.md)).
- Each page in [the hardware](hw/README.md) lists what is not known for its part.
