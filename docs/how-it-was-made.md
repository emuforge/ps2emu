# How it was made

How ps2emu was designed, built, and verified by owners working with AI agents. See
[Attribution](../ATTRIBUTION.md) for license and lineage details.

## What the person decided, and what agents did

| Decided by the owner | Done by agents |
|---|---|
| Our own implementation from scratch, with no base, under `MPL-2.0` (2026-12-15) | The survey of sources, tests and options, from licenses, READMEs and public documentation |
| Our own BIOS, `ps2-bios`; the owner's own BIOS dumps only for comparison at the boundary, on the owner's machine | `ATTRIBUTION.md`, `ROADMAP.md`, `docs/features.md` and `docs/overview.md` |
| Agents' training knowledge is not a source for hardware values or the BIOS | The milestone plan and the interfaces between the parts |
| Only publicly accessible documents; ps2tek for facts only, under the caveat in `ATTRIBUTION.md` (2026-12-15) | `docs/hw/bios.md` boundary design for `ps2-bios` and the `forge-firmware` developer watch |
| Toshiba *TX System RISC: TX79 Core Architecture* (Rev. 2.0) allowed as a public chip maker's data sheet for R5900 specifics (2026-12-15) | `ps2-ee` (R5900 interpreter, MMI, COP0, TLB, caches, COP1) and `docs/hw/ee.md` |
| ps2autotests used, pinned by commit, outside the repository; ps2sdk only as the toolchain that builds them, not as a source (2026-12-15) | `ps2-bus` (RAM, scratchpad, 10-channel DMAC, INTC, 4 timers), `ps2emu-core` (scheduler, ELF32 sideloader, `FrameClock`, atomic 13-section savestates) and `apps/ps2emu-dev` |
| The place of each option in `docs/features.md` as proposed; WebAssembly decided after the interpreters are measured (2026-12-15) | Shared `forge-r3000` (from `ps1-r3000`) and `forge-disc` DVD/UDF additions; Milestone 3 hardware subsystems (`ps2-gif`, `ps2-gs`, `ps2-vu`, `ps2-vif`, `ps2-iop`, `ps2-sif`, `ps2-cdvd`, `ps2-spu2`, `ps2-sio2`, `ps2-ipu`), their `docs/hw/` pages, and full `ps2emu-core` wiring |
| Builds and `tools/check.sh` run in throwaway `rust:1.100.0` containers on an owner-approved build host, with capped CPU, memory and disk use; external test suites need a separate decision before running there (2026-12-15) | `tools/check.sh` runs on the interfaces, Milestone 2, `forge` shared crates, Milestone 3, Milestone 4 Stages 1 and 2, and Milestone 5 (plus `ps2emu-dev --features firmware`, `libps2emu_core.so`, and `forge_theme::Look::of` checks), `Cargo.lock`, and the formatting and link fixes they found |
| Reviewed commits and approved pushes go directly to `main` (not PR branches) to avoid unneeded CI usage, while keeping the human confirmation gate before every commit and push (2026-12-15) | `ps2-bios` Stage 1 (MIPS assembler, `ROMDIR`, `SYSTEM.CNF`, dual-CPU boot, 18 EE syscalls), Stage 2 (`76h`/`77h` SIF DMA, `IOPBOOT`, 14 boot-resident IOP kernel/service IRXs, `LOADCORE`/ELF32 MIPS relocations, SIF CMD/RPC, and 7 core `rom0:` IRXs), zero-cost observer hooks, `forge-firmware` `Watched::returned` hook, and `apps/ps2emu-dev --features firmware` `compare` boundary watch |
| Chose logo Candidate D (horizontal Fat PS2 cantilevered case: cobalt `ps2`, intake louvers, recessed lower tier with controller port bays, and green/blue power/eject LEDs) for `assets/logo/` and app icons (2026-12-16) | Milestone 5: renamed `crates/ps2emu-core` to `crates/ps2-core`, added `ps2-cdvd::fs` (ISO 9660/UDF) and `ps2-core::identify`, DualShock 2 rumble motors in `ps2-sio2`, `apps/ps2emu` (standalone + `Pace::Own` live core + 8 MB memory card persistence), `apps/ps2emu-core` (`forge-c` v0.2 cdylib), `apps/ps2emu-lab`, brand-free DualShock 2 controller SVG/layout, `assets/logo/ps2emu-{text,icon,mark}.svg`, `packaging/linux/ps2emu.{desktop,png}`, `packaging/android/{icon.png,background}`, CI release job, and Milestone 5 documentation audit |
| Authorized pinned external test suites (`SingleStepTests/r3000`, `ps2autotests`, and custom freestanding ELFs built with pinned `ps2dev/ps2dev`) under `$PS2_TESTS` on the build host and launched the Stage 3 `ps2autotests` P0 wave (2026-12-16) | Verified `SingleStepTests/r3000` (55,000 / 55,000 pass on `forge-r3000`), pinned `emuforge/forge` to `7f55c95` in `Cargo.toml`/`Cargo.lock`, implemented `ps2emu-dev --bios`, `StopReason::Exited`, streaming `KPUTCHAR`/IOP-TTY stdout, `--trace-syscalls`, and `ps2-bios` Stage 3 P0 (EE cooperative threads/semaphores, INTC/DMAC handler queues, `4Ah`/`4Bh`, `79h`/`7Ah`, boot TLB index 0 scratchpad, `SIFCMD 17h`, and `FILEIO 80000001h` `fno=3` stdout sink), advancing pinned `ps2autotests` from `0 / 55` to `21 / 55` exact byte-for-byte `.expected` passes |

## How it was built, in order

1. **The scaffold** (2026-12-15): `./harness new ps2emu ps2 "PlayStation 2" MPL-2.0`, then the license, the credits,
   the roadmap, the features and the overview, with no emulator code.
2. **The interfaces** (2026-12-15): every crate, with the types between the parts (the time base and clock domains,
   the deadline and lazy catch-up, the EE's memory map, the bus device, the DMA handshake, the interrupt lines, the
   GIF's paths, one savestate section per crate with a layout test), [the architecture](architecture.md) and a
   page per part in [the hardware](hw/README.md), each value with its source or marked as not known. No part runs yet.
   Verified with `tools/check.sh` (format, clippy, unit and savestate layout tests, `cargo-deny` and `forge-docs`)
   and its generated `Cargo.lock`.
3. **The BIOS boundary design** (2026-12-16): [the BIOS page](hw/bios.md) specifying the `ps2-bios` boundary, the
   staged implementation plan, and the `forge-firmware` developer watch contract before any firmware code.
4. **The Emotion Engine and its shared chips** (2026-12-16): `ps2-ee` (MIPS III/IV, R5900 128-bit MMI, 48-entry
   paired TLB, visible I-Cache and D-Cache with 20 `CACHE` operations, and PS2 single-precision COP1), `ps2-bus`
   (32 MiB main RAM, 16 KiB scratchpad, 10-channel DMAC in normal, chain, interleave and MFIFO modes, INTC INT0 and
   DMAC INT1/CPCOND0, and 4 timers with gating and SBUS hold), `ps2emu-core` (single `Deadline` scheduler, NTSC/PAL
   `FrameClock`, ELF32 MIPS sideloader without BIOS, atomic 13-section savestate save/load, and lazy-vs-stepped
   equivalence), and `apps/ps2emu-dev` (`run`, `verify`, `core`, `reload`, `info`). Verified with `tools/check.sh`
   on the owner-approved build host.
5. **The hardware subsystems and shared forge crates** (2026-12-16): generalized `ps1-r3000` into `forge-r3000` and
   added ECMA-267 DVD-ROM and ECMA-167/OSTA UDF support to `forge-disc` in `emuforge/forge`; implemented `ps2-gif`
   and `ps2-gs` (exact 1x software renderer, VRAM, PCRTC timing and readout, PATH1/2/3 arbitration), `ps2-vu` and
   `ps2-vif` (VU0/VU1 micro and macro modes, pipelines, VIF0/VIF1 commands and UNPACK), `ps2-iop` and `ps2-sif`
   (R3000A on `forge-r3000`, 26-line INTC, 6 timers, 13-channel DMAC, SIF mailboxes and FIFOs), and `ps2-cdvd`,
   `ps2-spu2`, `ps2-sio2`, and `ps2-ipu` with their `docs/hw/` pages; wired all subsystems through `ps2emu-core`
   (`Machine`, `BusView`, EE DMAC peers, IOP peripherals, and graphics/audio pipelines). Verified with `forge`
   crate checks and full `tools/check.sh` on the owner-approved build host.
6. **The BIOS Stage 1 and `forge-firmware` boundary watch** (2026-12-16): added the backwards-compatible
   `Watched::returned` default hook to `forge-firmware` in `emuforge/forge`; implemented `ps2-bios` Stage 1
   (pure-Rust MIPS assembler, deterministic 4 MB `ROMDIR`/`EXTINFO`/`ROMVER` image, `SYSTEM.CNF` parser,
   shared `BFC00000h` reset vector, EE/IOP boot with SIF sync, 18 Stage 1 EE syscalls, and IOP exception stubs);
   wired `Arc<[u8]>` ROM sharing and zero-cost data-read/write observer hooks into `ps2-bus`, `ps2-ee`,
   `ps2-iop`, and `ps2emu-core` with zero `firmware` Cargo feature on core crates; and added the opt-in
   `apps/ps2emu-dev --features firmware` `compare` command (off by default, structural-only ROM check, ROM and
   IOP kernel byte masking, and measured-command refusal). Verified with `forge-firmware` tests, full
   `tools/check.sh`, and `ps2emu-dev --features firmware` clippy and tests on the owner-approved build host.
7. **The BIOS Stage 2 (IOP kernel, `LOADCORE`/IRX loader, SIF RPC, and core `rom0:` modules) and savestate test coverage** (2026-12-16):
   expanded the deterministic 4 MB `ROMDIR` image with pure-Rust MIPS I `IOPBOOT`, 14 boot-resident relocatable ELF32 IRXs
   (`SYSMEM`, `LOADCORE`, `EXCEPMAN`, `INTRMANI`, `DMACMAN`, `TIMEMANI`, `IOMAN`, `ROMDRV`, `MODLOAD`, `SIFMAN`,
   `SIFCMD`, `LOADFILE`, `FILEIO`, `EESYNC`), and 7 on-demand `rom0:` IRXs (`SIO2MAN`, `PADMAN`, `MCMAN`, `MCSERV`,
   `CDVDMAN`, `CDVDFSV`, `LIBSD`) driving real `ps2-sio2`, `ps2-cdvd`, and `ps2-spu2` hardware; wired EE syscalls
   `76h` (`SifDmaStat`) and `77h` (`SifSetDma`) for end-to-end EE <-> IOP SIF CMD/RPC over real SIF0/SIF1 DMA; added
   `ps2-bios` unit tests, 4 dual-CPU `ps2emu-core` integration tests, and per-crate mutated savestate round-trip and
   truncated-input tests in `ps2-cdvd`, `ps2-spu2`, `ps2-sio2` (verifying 8 MB memory-card flash exclusion across
   load), and `ps2-ipu`. Verified with full `tools/check.sh` and `ps2emu-dev --features firmware` clippy and tests on
   the owner-approved build host.
8. **Front ends, live core, lab, controller art, logo, packaging, and documentation audit (Milestone 5)** (2026-12-16):
   renamed `crates/ps2emu-core` to `crates/ps2-core` so `apps/ps2emu-core` exports the pure `forge-c` v0.2
   cdylib for `forge/release/` without a Cargo package-name collision; added read-only ECMA-119 ISO 9660 and
   ECMA-167/OSTA UDF disc filesystem readers (`ps2-cdvd::fs`), canonical lowercase title identification
   (`ps2-core::identify`), and DualShock 2 rumble motors (`ps2-sio2`); implemented `apps/ps2emu` (standalone
   app and `Pace::Own` live core with 8 MB memory card persistence in `cards/port1.sav` and `cards/port2.sav`
   preserved across savestates), `apps/ps2emu-core` (`forge_c::export!`), and `apps/ps2emu-lab` (`forge-lab`
   `identify`, `sweep`, `summary`, `pack`, `serve`, `ask`, `reload`); added brand-free DualShock 2 controller
   vector art and normalized layout (`assets/controller/`), `packaging/linux/ps2emu.desktop`, and the `release`
   job in `.github/workflows/ci.yml`; wired the owner-chosen horizontal Fat PS2 cantilevered-case logo into
   `assets/logo/ps2emu-{text,icon,mark}.svg`, `packaging/linux/ps2emu.png`, `packaging/android/{icon.png,background}`,
   and `README.md`; and audited all `docs/` pages, `ATTRIBUTION.md`, and repository templates against the harness.
9. **External test suite pinning, `emuforge/forge` pin, and Stage 3 P0 BIOS/CLI unlocks** (2026-12-16):
   pinned `$PS2_TESTS` outside the repository on the owner-approved build host (`SingleStepTests/r3000`, `ps2autotests`
   commit `97469ffbed8631277b94e28d01dabd702aa97ef3`, and custom freestanding ELFs built with pinned `ps2dev/ps2dev`);
   verified `SingleStepTests/r3000` at **55,000 / 55,000 PASS** (55/55 instruction files) against `forge-r3000` and
   verified a freestanding `kputchar_smoke.elf` pipeline; pinned `emuforge/forge` dependencies in `Cargo.toml` and
   `Cargo.lock` to commit `7f55c953de6713093e420bc5adf3864a3c442225`; added streaming `KPUTCHAR` (`KPUTCHAR_CAP = 4096`)
   in `ps2-bus`, `StopReason::Exited`, `Machine::load_elf_with_bios`, and read-only `IopTtyRing` draining in
   `ps2-core`, and `--bios` (`--with-bios`), `"stop":"exit"`, streaming `--kputchar`, and `--trace-syscalls` in
   `apps/ps2emu-dev`; and implemented `ps2-bios` Stage 3 P0 (`10h..13h` INTC/DMAC handler queues and re-entrant
   `80000200h` dispatch, `20h..26h`/`29h..3Ah`/`3Ch..3Eh` cooperative EE threads, `40h..46h` semaphores, `4Ah`/`4Bh`
   config word, `79h`/`7Ah` SIF registers, boot TLB index 0 scratchpad, SIF1 `END|IRQ` batching, `SIFCMD 17h`
   `sceSifGetOtherData`, and `FILEIO 80000001h` `fno=3` `write(fd=1/2)` routed to `IOMAN 07h` and the read-only IOP
   TTY ring). Re-running the 55 pinned `ps2autotests` EE ELFs with `ps2emu-dev --bios` advanced results from `0 / 55`
   (`55 / 55` `unhandled_syscall_exl`, `0` stdout bytes) to **21 / 55 exact byte-for-byte `.expected` passes** (100% on
   `tests/cpu/ee/*` 6/6, `tests/dma/dmac/*` 2/2, and `tests/memory/ee/*` 1/1), with `55 / 55` non-empty stdout
   (`578,501` bytes captured), `53 / 55` completing `-- TEST END`, and zero panics, timeouts, or unimplemented syscalls.
10. **P1 `ps2autotests` Wave 1** (2026-12-16):
    lifted `Cop2`/`Cop2Outcome` into `ps2-types::cop2`, wired EE COP2/`LQC2`/`SQC2` -> VU0 macro mode, VU1 `FBRST`/`VPU-STAT`,
    and direct CPU `Vif0Fifo`/`Vif1Fifo` access in `ps2-core`; relocated `ps2-bios` boot TLB windows to indices `34..=46`
    (`Wired = 47`), fixed INTC/DMAC handler chain negative-return termination, and fixed `DeleteThread`/`StartThread`/`SleepThread`
    return values and `ReferThreadStatus` (`tid == 0`, `wait_type`, `sema_id`, `wakeup_count`); implemented EE FPU `FCR0`/`FCR31`
    defaults/aliasing and FMAC/FDIV clamping/rounding/flags, EE SIMD `SA` masking and `PDIVBW`/`PHMADH`/`PHMSBH`, EE COP0
    `PCCR`/`PCR0`/`PCR1` performance counters, and SPR DMA `MADR` bit-31 masking; implemented VU0 `CFC2`/`CTC2` control
    register mapping, 23-bit `RNEXT` LFSR, and Special1/2 micro-mode lower decode; implemented GS `SIGNAL`/`LABEL` masked
    `SIGLBLID` updates and W1C `CSR[SIGNAL]`, and VIF `UNPACK` (`V2-*`, `V4-5`, `STCYCL` skip/fill including `WL == 0`,
    `STMOD`, `STMASK` with partial-lane protect, and `MARK`/interrupt stalls) with chunked VIF action draining in `ps2-core`.
    Re-running the pinned 55-ELF `ps2autotests` suite advanced results from `21 / 55` to **46 / 55 exact byte-for-byte
    `.expected` passes** and **55 / 55 clean `stop="exit"`** (100% on `cpu/ee/*` 6/6, `cpu/ee_cop0/*` 1/1, `cpu/ee_simd/*` 6/6,
    `cpu/vu0_macro/*` 2/2, `dma/dmac/*` 2/2, `dma/spr/*` 3/3, `gs/*` 2/2, `kernel/ee/*` 10/10, and `memory/ee/*` 1/1).
11. **P1 `ps2autotests` Wave 2** (2026-12-16):
    wired `CTC2 $31` (`CMSAR1`) -> `Vu::take_vu1_start` -> `BusView::exec_cop2` -> `vu1.start_micro` (and `vu.catch_up`
    before VIF `StartVu`/`ContinueVu`) in `ps2-vu` and `ps2-core` with zero savestate layout change; completed all 31
    non-`0x40` VU micro-mode lower 32-bit binary encodings and all 18 VU1 Special2 extensions (`MFP`, `XTOP`, `XITOP`,
    `XGKICK`, `WAITP`, and the 13 EFU ops), fixed `FSOR` bitwise Status readback, updated `ps2_add` to a 1-guard-bit
    finite alignment shifter, and implemented pure-integer VU1 EFU arithmetic and Hastings (1955) polynomial
    approximations in `ps2-vu`; reported `VIFn_STAT.FQC = 0` while stalled on `STAT.VIS` (preserving internal FIFO
    buffering for `FBRST.STC` resume) in `ps2-vif`; and superseded outer delay-slot redirects on taken `BC1F`/`BC1T`
    (keeping `BC1FL`/`BC1TL` and integer `BEQ` on target 2) in `ps2-ee`. Re-running the pinned 55-ELF `ps2autotests`
    suite advanced results from `46 / 55` to **54 / 55 exact byte-for-byte `.expected` passes** and **55 / 55 clean
    `stop="exit"`** (+8 ELFs, 0 regressions; 100% on 12 of 13 categories including `cpu/ee_fpu/*` 9/9 and `dma/vif/*`
    6/6, plus `vu/*` 6/7 exact and `vu/lower/efu.elf` at 198/208 lines exact with 10 entries within 1-2 ULPs).

## Verification methods

- **Workspace gate (`tools/check.sh`):** `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`,
  `cargo test --workspace --locked`, `cargo deny check`, and `forge-docs check .`.
- **Shared crate checks (`emuforge/forge`):** `cargo fmt`, `cargo clippy --all-targets --locked -- -D warnings`, and
  `cargo test --locked` on `forge-r3000`, `forge-disc`, and `forge-firmware`.
- **Developer firmware boundary check (`apps/ps2emu-dev --features firmware`):** `cargo clippy -p ps2emu-dev --all-targets --features firmware --locked -- -D warnings`
  and `cargo test -p ps2emu-dev --features firmware --locked` against synthetic mock ROMs (never against retail dumps).
- **Unit, equivalence, and cross-subsystem tests:** unit tests, `lazy_matches_stepped` catch-up equivalence tests,
  and pinned savestate layout tests across all 13 stateful crates; cross-subsystem integration tests covering EE
  DMAC -> GIF PATH3 -> GS -> CRTC readout, EE DMAC -> VIF1 PATH2 -> GS, SPU2 sample generation, and EE <-> SIF <->
  IOP ROM/RAM execution; and `ps2emu-dev reload` headless savestate round-trip tests.
- **Savestate layout pins:** each of the 13 crates pins its savestate section tag, version, and binary layout
  (`the_saved_layout_of_..._is_pinned`).
- **External hardware test suites:** `SingleStepTests/r3000` (55,000 / 55,000 PASS against `forge-r3000`),
  `ps2autotests` (ISC, pinned at commit `97469ffbed8631277b94e28d01dabd702aa97ef3` outside the repository under
  `$PS2_TESTS`: 55 EE ELFs and 23 IOP IRXs run via `tools/autotests.py` and `ps2emu-dev run --bios --headless
  --kputchar`, with 55 / 55 EE and 23 / 23 IOP exact through `-- TEST END` on `x86_64` and interpreted, and 2
  known compiled VU entries on `AArch64`), and custom freestanding ELFs built with pinned `ps2dev/ps2dev`
  (`-ffreestanding -nostdlib`).

## What this can and cannot show

- **Verified so far:** workspace build, lint, license, documentation, full workspace unit and
  integration tests across all crates and apps (verified natively on Linux `x86_64`, Windows 11
  MSVC `x86_64` at 470 / 470 PASS with 0 clippy warnings, macOS Apple Silicon M2 Metal/MoltenVK,
  and Pixel 8 Pro Android `arm64-v8a` Mali-G715 Vulkan + ARMv8-A NEON silicon), savestate layout
  pins, atomic savestate reload determinism, lazy-vs-stepped timing equivalence across all hardware
  crates, `SingleStepTests/r3000` (55,000 / 55,000 on `forge-r3000`), `ps2-bios` Stage 3 complete
  (20 boot-resident IOP IRXs including `THREADMAN`/`UDNL`/`CDVDMAN`/`CDVDFSV`, on-demand `rom0:`
  modules, and `rom0:OSDSYS`), 48-voice SPU2 BRR ADPCM/ADSR, IPU MPEG-1/2 `IDEC`/`BDEC`/`VDEC`,
  Vulkan 1.1 MTGS hardware GS (`ps2-gs-vk`) with MoltenVK portability, native `x86_64` (Linux and
  Windows) and `AArch64` (+ 128-bit NEON) JITs for EE, VU0/VU1, and IOP, synthetic mock-ROM
  `forge-firmware` boundary tests (20 / 20 PASS), pinned `ps2autotests` (EE 55 / 55 clean
  `stop="exit"` and 55 / 55 exact on `x86_64` and interpreted, with 2 known compiled VU entries on
  `AArch64`; IOP 23 / 23 clean `stop="exit"` and 23 / 23 exact through `-- TEST END`), and local
  release packaging checks across Linux (`build-linux.sh` +
  `check-linux.sh` on AlmaLinux 8 and Debian), Windows (`build-windows.sh` with static CRT), macOS
  (`build-macos.sh` with bundled MoltenVK and `codesign --verify --deep --strict`), and Android
  (`build-android.sh` signed APK).
- **Not verified yet:** no hardware console measurements have been run; live `compare` /
  `boundary-diff` against an owner's local BIOS dump runs on the owner's machine only; the
  VU1 EFU's multiplier and divider are inferred from `vu/lower/efu.elf` ([VU](hw/vu.md)); SPU2 reverb and
  intra-page GS VRAM/CLUT swizzle remain deferred.
- CI does not run commercial games or retail BIOS dumps. Per-game results belong only in the
  compatibility database (`ps2emu-compatibility`) and never in this repository.
