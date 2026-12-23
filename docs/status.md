# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on ps2emu belongs in its compatibility database on emuforge.org, and never here.

## The console

Every part has its crate, its shared interfaces (`ps2-types`) and its savestate section
([architecture](architecture.md)).

| Subsystem | Crate | Status |
|---|---|---|
| Emotion Engine (R5900, MMI, COP0, TLB, caches, COP1) | `ps2-ee` | Implemented (MIPS III/IV + full R5900 MMI, 48-entry paired TLB honoring the fixed 16 KB scratchpad window whenever `EntryLo0.S = 1`, visible I-Cache/D-Cache and 20 `CACHE` ops, COP0 `PCCR`/`PCR0`/`PCR1` cycle counters, PS2 single-precision COP1 with `FCR0`/`FCR31` aliasing, FMAC/FDIV flags and clamping, `BC1F`/`BC1T` delay-slot branch superseding, and COP2/`LQC2`/`SQC2` VU0 macro wiring; unit tests and `lazy_matches_stepped` verified; pinned `ps2autotests`: `cpu/ee/*` 6/6 PASS, `memory/ee/*` 1/1 PASS, `cpu/ee_simd/*` 6/6 PASS, `cpu/ee_cop0/*` 1/1 PASS, `cpu/ee_fpu/*` 9/9 PASS) |
| EE bus, RAM, scratchpad, DMAC, INTC, timers | `ps2-bus` | Implemented (all 10 DMA channels in normal, chain, interleave and MFIFO modes including SPR `MADR` bit-31 masking; INTC INT0 and DMAC INT1/CPCOND0; all 4 timers with gating and SBUS hold; two-chip Direct RDRAM enumeration on `MCH_RICM`/`MCH_DRD` with `EBUS` v2 savestate and v1 load compatibility; streaming 4 KB `KPUTCHAR` drain; unit tests and `lazy_matches_stepped` verified; pinned `ps2autotests`: `dma/dmac/*` 2/2 PASS, `dma/spr/*` 3/3 PASS; custom timer ELFs pending) |
| GIF (PATH1/2/3 arbiter, GIFtag parser, PATH3 FIFO/masking) | `ps2-gif` | Implemented (strict PATH1 > PATH2 > PATH3 arbitration, PACKED/REGLIST/IMAGE modes, `GIF_MODE`/`MSKPATH3` masking, 16-quadword PATH3 FIFO and GS->EE readback; unit tests and `lazy_matches_stepped` verified; custom GIF ELFs pending) |
| Graphics Synthesizer (1x software renderer, VRAM, PCRTC) | `ps2-gs` | Implemented (4 MB block-tiled VRAM, PSMCT32/24/16/16S, PSMZ32/24/16/16S, PSMT8/4/8H/4HL/4HH + CLUT cache, exact 1x point/line/triangle/sprite rasterizer with division-free addressing and per-primitive state hoisting, host/local/VRAM transfers, `SIGNAL`/`LABEL` masked `SIGLBLID` updates, `CSR` `SIGNAL`/`FINISH`/`VSINT`/`FIELD`/`FIFO`/`RESET` bits, `PMODE`/`DISPFB1`/`DISPLAY1`/`DISPFB2`/`DISPLAY2` PCRTC display readout with `FRAME_1` fallback, NTSC/PAL VBlank IRQs and 1x RGBA8888 readout; unit tests and `lazy_matches_stepped` verified; pinned `ps2autotests`: `gs/*` 2/2 PASS) |
| Vector Units (VU0 and VU1, micro and macro modes) | `ps2-vu` | Implemented (PS2 float rules with 1-guard-bit finite alignment shifter, full upper and micro-mode lower 32-bit binary decode including all non-`0x40` and VU1 Special2 extensions, EE COP2/`LQC2`/`SQC2` macro-mode wiring with full `CFC2`/`CTC2` control map, `CTC2 $31` (`CMSAR1`) VU1 microprogram launch, 23-bit `RNEXT` LFSR, FMAC 4-cycle RAW/flag pipelines, FDIV 7/13-cycle pipeline, VU1 EFU Hastings polynomials and `XGKICK` PATH1 streaming; unit tests and `lazy_matches_stepped` verified; pinned `ps2autotests`: `cpu/vu0_macro/*` 2/2 PASS, `vu/*` 6/7 exact PASS (`triace`, `branch`, `fdivdelay`, `integer`, `random`, `clip`) and `vu/lower/efu.elf` at 198/208 lines exact with 10 entries within 1-2 ULPs) |
| VIF0 and VIF1 (FIFO, commands, UNPACK, PATH2) | `ps2-vif` | Implemented (8/16-quadword FIFOs, direct CPU `Vif0Fifo`/`Vif1Fifo` writes, `CHCR.TTE = 1` tag-upper command delivery via `DmaPeer::transfer_tag_upper`, `MPG`/`MSCAL`/`MSCALF`/`MSCNT`/`DIRECT`/`DIRECTHL`/`MSKPATH3`/`FLUSHE`/`FLUSH`/`FLUSHA`, double-buffer `BASE`/`OFFSET`/`TOPS`/`ITOPS` tracking, full `UNPACK` formats including `V2-*` replication and `V4-5`, `VIFn_CYCLE` skip/fill including `WL == 0`, `VIFn_MASK` write masking with partial-lane protect, `VIFn_MODE` 0..=3 decompression, and `MARK`/interrupt-bit stalls reporting `STAT.FQC = 0` on `STAT.VIS`; unit tests and `lazy_matches_stepped` verified; pinned `ps2autotests`: `dma/vif/*` 6/6 PASS) |
| I/O Processor (`forge-r3000`, 2 MB RAM, 13-ch DMAC, INTC, 6 timers) | `ps2-iop` | Implemented (MIPS I R3000A via shared `forge-r3000` verified at 55,000 / 55,000 PASS on `SingleStepTests/r3000`, 26-line INTC, 6 timers with exact rational external clocks, 13-channel DMAC with burst/slice/linked-list/chain modes and OTC; unit tests, SIF loopback integration tests and `lazy_matches_stepped` verified; pinned `ps2autotests` `tests/cpu/iop/*`: 7/7 clean `stop="exit"`, 7/7 exact through `-- TEST END` and 6/7 raw byte-for-byte with `lsudelay.irx` matching all 11 lines through `-- TEST END`) |
| Subsystem Interface (EE <-> IOP mailboxes and SIF0/1/2 FIFOs) | `ps2-sif` | Implemented (dual-bus register rules for `MSCOM`/`SMCOM`/`MSFLG`/`SMFLG`/`CTRL`/`BD6` and fixed-capacity SIF0/SIF1/SIF2 FIFOs with DMA backpressure; unit, loopback, and 55-ELF + 23-IRX `ps2autotests` SIF RPC `BIND`/`CALL`/`OTHER_DATA`/`REND` round-trips verified) |
| CD/DVD drive (`forge-disc` CD, ECMA-267 DVD-ROM, ECMA-119 ISO 9660, ECMA-167/OSTA UDF) | `ps2-cdvd` | Implemented (N/S commands, 24x CD / 4x DVD seek and read timing, 2048/2328/2340 B CD and 2064 B DVD frames over IOP DMA ch 3, deterministic RTC, read-only ISO 9660 and UDF filesystem readers for `SYSTEM.CNF` and `BOOT2`; unit tests and `lazy_matches_stepped` verified; custom CDVD ELFs pending) |
| Sound Processor (SPU2 register map, 2 MB RAM, normal and AutoDMA) | `ps2-spu2` | Partially implemented (full 2-core register map, 2 MB sound RAM, manual FIFO and normal IOP DMA ch 4/7 with `IRQA`, double-buffered AutoDMA stereo PCM at 48 kHz / 44.1 kHz; per-voice ADPCM/ADSR/interpolation/reverb omitted as undocumented in ps2tek; unit tests and `lazy_matches_stepped` verified) |
| Serial I/O 2 (DualShock 2, 8 MB memory card, multitap scaffold) | `ps2-sio2` | Implemented (register map, 2 KB FIFOs, IOP DMA ch 11/12 with deferred `SEND3` execution after `SIO2in` completion and zero-padded `SIO2out` block reads, DualShock/DualShock 2 commands including analog pressures and two rumble motors, 8 MB PS2 flash memory card commands and superblock excluding flash from savestates; multitap subcommands and MagicGate `F0h` XOR not known; unit tests verified) |
| Image Processing Unit (bitstream FIFO, MPEG-1/2 `IDEC`/`BDEC`/`VDEC`, `BCLR`/`FDEC`/`SETIQ`/`SETVQ`/`CSC`/`PACK`/`SETTH`) | `ps2-ipu` | Implemented (control/BP/TOP registers with `BUSY` flag, 8-quadword FIFOs, DMA ch 3/4, full ITU-T Rec. H.262 MPEG-1/2 `IDEC`/`BDEC`/`VDEC` decoding with Annex B VLC/DCT tables and Chen-Wang fixed-point 8x8 IDCT, `BCLR`/`FDEC`/`SCD`/`SETIQ`/`SETVQ`/`CSC`/`PACK`/`SETTH`, `IPU ` v2 savestate with v1 load compatibility; unit tests and `lazy_matches_stepped` verified) |
| Core scheduler, ELF/IRX loaders, canonical title identity, frame clock, subsystem wiring and savestates | `ps2-core` | Implemented (one `Deadline` EE loop, NTSC/PAL `FrameClock`, cold `boot_bios`, bare-metal and BIOS-booted ELF32 MIPS loaders, BIOS-booted IOP `.irx` loader via in-memory ISO + `LOADFILE`, `StopReason::Exited` and streaming `KPUTCHAR` / read-only `IopTtyRing` drain, canonical `identify` shared by all front ends, EE DMAC and IOP peripheral routing across all hardware crates, VIF/VU/GIF/GS pipeline pumping, atomic 13-section save/load, picture readout and sound drain; unit and cross-subsystem integration tests verified) |
| Built-in BIOS (`ps2-bios`) | `ps2-bios` | Stage 3 complete (MIPS assembler, deterministic 4 MB `ROMDIR`/`EXTINFO`/`ROMVER` image, `SYSTEM.CNF` parser, shared `BFC00000h` reset vector with IOP L1 I-cache enabled, boot TLB Scratchpad at index 0 with remaining windows at indices `34..=46` (`Wired = 47`), Stage 1/2/3 EE syscalls including `06h` (`LoadExecPS2`), `07h` (`ExecPS2`), standalone `rom0:OSDSYS` minimal disc/ELF launcher, cooperative EE threads `20h..26h`/`29h..3Ah`/`3Ch..3Eh`, semaphores `40h..46h`, INTC/DMAC handler queues `10h..13h` stopping only on negative returns, `1Ah..1Dh` aliases, one-shot `73h` `SetVSyncFlag` with 64-bit `GS_CSR`, patched kernel INTC slots `120h..12Fh` with Timer 3 started and unmasked at boot, `4Ah`/`4Bh`, `6Bh`, `76h..7Ah`, `IOPBOOT`, `UDNL`/`IOPRP*.IMG` IOP reboot with 2-digit/digitless/`EXTINFO` version parsing via `IOPBTCON2` and overlay `ROMDIR`, 20 boot-resident IOP kernel/service IRXs including fast O(1) `LOADCORE v0103` with `PT_IOPMOD` `$gp` support, `INTRMANI v0102`, `DMACMAN` (`1Ch`/`20h`), `TIMEMANI v0103`, `SYSCLIB v0103`, full 6-table 60-thread `THREADMAN` (`thbase v0102`, `thsemap v0101`, `thevent v0101`, `thmsgbx v0101`, `thvpool v0101`, `thfpool v0101`), `VBLANK v0101` with SIO2/CDVD IRQ poll dispatch, `IOMAN` with 16 FD slots and `cdrom0:` hooks, streaming `STDIO v0103` -> `IOMAN 07h` TTY ring, `CDVDMAN` ISO 9660 + ECMA-167/OSTA UDF search/read, `CDVDFSV` S/N/SearchFile/`8000059Ch` DiskReady v2/`sceCdStream` RPCs, `MODLOAD v0108` `cdrom0:`/`IOPRP` fallback, `SIFMAN` `SIF_DMA_INT_O`/`ERT`, `SIFCMD` `80000003h` reset, `10h`/`14h..16h` `sceSifRpcLoop`, and `17h` `sceSifGetOtherData`, threaded priority-8 `LOADFILE` `fno=00h`/`01h`/`02h`/`03h`/`06h`/`FFh`, and retail `FILEIO 80000001h` `fno=FFh`/`0`..`4` with `80000011h` async completion, plus `rom0:PADMAN` `libpad` `fno=1` + `VBLANK` DualShock 2 SIF0 DMA, `rom0:SDRDRV`, and on-demand SIO2/`LIBSD v0105` IRXs; pinned `ps2autotests`: EE **55 / 55** clean `stop="exit"` (**54 / 55** exact, `kernel/ee/*` 10/10), IOP **23 / 23** clean `stop="exit"` and **23 / 23** exact through `-- TEST END` (**22 / 23** raw byte-for-byte, `kernel/iop/*` 16/16 exact); [the BIOS](hw/bios.md)) |

## The app

- `apps/ps2emu`: standalone PlayStation 2 emulator app (`forge-app::standalone`, `Pace::Own` live
  core on a dedicated worker thread with clean unload/reload), booting disc images (`.iso`, `.cue`,
  `.chd`) through built-in `ps2-bios` (`load_elf_with_bios`) and standalone `.elf` executables via
  sideloading, reading out 1x frames through GS PCRTC `DISPFB`/`DISPLAY`/`PMODE`, exposing
  DualShock 2 controls (16 buttons, 4 stick axes, 12 analog pressures, and two rumble motors), flat
  settings (`region`, `disc_speed`, `cpu`, `port1_card`, `port2_card`), persistent 8 MB memory cards
  (`cards/port1.sav`, `cards/port2.sav`) preserved across savestates, Linux desktop integration
  (`packaging/linux/ps2emu.desktop`, `packaging/linux/ps2emu.png`), and Android `android_main` entry
  point with adaptive icon (`packaging/android/icon.png`, `packaging/android/background`;
  [Using ps2emu](using.md)).
- `apps/ps2emu-core`: pure `forge-c` v0.2 cdylib (`forge_c::export!(ps2emu::CORE, ps2emu::ASSETS)`)
  for live-core front ends, embedding the brand-free DualShock 2 controller SVG, normalized layout
  TOML, icon PNG, and canonical `identify`.
- `apps/ps2emu-lab`: unattended batch runner and interactive session tool on `forge-lab` booting
  disc images through `ps2-bios` (`load_elf_with_bios`) with GS PCRTC readout and implementing
  `identify`, `sweep`, `summary`, `pack`, `serve`, `ask`, and `reload`
  ([Development](development.md)).
- `apps/ps2emu-dev`: headless ELF32, IOP `.irx`, and disc (`.iso`, `.cue`, `.chd`) runner and
  developer CLI implementing `run` (bare-metal, `--bios` / `--with-bios`, or IOP `.irx` / `--irx`,
  `"stop":"exit"`, streaming `--kputchar` and IOP TTY stdout, and `--trace-syscalls`), `verify`,
  `core`, `reload`, `info`, and the opt-in `--features firmware` `compare` boundary watch (off by
  default; refuses measured commands when enabled; [Development](development.md)).

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing here. Take a row out when a test shows that it is kept.

| | Missing |
|---|---|
| 3 | `ps2-bios` Stage 3 is complete (`PADMAN` `libpad` VBlank DualShock 2 DMA implemented); remaining commercial-disc SIF RPC wire formats (`MCSERV`, `PADMAN` rumble, and newer disc `FILEIO`/`CDVDFSV` subfunctions) will be added one finding per call from owner boundary runs and playtests |
| 7 | remaining hardware subsystems and edge cases: SPU2 per-voice ADPCM/ADSR/interpolation/reverb, intra-page GS VRAM/CLUT swizzle, and VU1 EFU 1-2 ULP reciprocal/Booth rounding internals (`efu.elf` 198/208 exact) |
| 8 | bit-exact interpreter, scheduler, and GS optimizations recorded in [Performance](performance.md); automatic speed standard, EE and VU recompilers on `forge-jit-memory`, and WebAssembly target remain pending |
| 9 | remaining 1 / 55 EE `ps2autotests` mismatch (`vu/lower/efu.elf` at 198/208 lines within 1-2 ULPs; `SingleStepTests/r3000` 55,000 / 55,000, EE `ps2autotests` 54 / 55 exact with 55 / 55 clean `stop="exit"`, and IOP `ps2autotests` 23 / 23 clean `stop="exit"` and 23 / 23 exact through `-- TEST END` now pass), custom freestanding ELFs for subsystems absent from `ps2autotests`, and playtest sweeps on owners' libraries |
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
- **Deferred hardware detail awaiting public sources or tests:** VU1 EFU internal reciprocal and Booth
  carry-in rounding on the final 10 entries of `efu.elf` ([VU](hw/vu.md)), SPU2 per-voice
  ADPCM/ADSR/interpolation/reverb ([SPU2](hw/spu2.md)), SIO2 multitap (`21h`) subcommands and MagicGate
  (`F0h`) XOR ([SIO2](hw/sio2.md)), and intra-page GS VRAM / CSM1 CLUT swizzle tables ([GS](hw/gs.md)).
- Each page in [the hardware](hw/README.md) lists what is not known for its part.
