# Releases

Release notes for versioned releases of ps2emu, newest first. Update this page on `main` with a
`## <version>` section before cutting a version tag with `./harness release ps2emu <version>`.
Per-game test outcomes live in the
[compatibility database](https://emuforge.org/emulators/ps2emu/compatibility/), never here.

## Unreleased

No versioned release has been cut yet. Current work on `main` includes:

### Highlights

- **Core and hardware subsystems (`crates/ps2-core` and subsystem crates):** Emotion Engine (R5900,
  MMI, COP0 with `PCCR`/`PCR0`/`PCR1` cycle counters, 48-entry TLB, visible I/D caches, PS2
  single-precision COP1, and COP2/`LQC2`/`SQC2` VU0 macro wiring), EE bus/DMAC/INTC/timers,
  GIF PATH1/2/3 arbiter, exact 1x Graphics Synthesizer software renderer and display controller
  (including `SIGNAL`/`LABEL` `SIGLBLID` updates), VU0/VU1 (full upper and micro-mode lower 32-bit
  binary decode, VU1 EFU, `XGKICK`, and `CTC2 $31` `CMSAR1` VU1 launch), VIF0/VIF1 (direct FIFO
  writes, full `UNPACK`/`STCYCL`/`STMOD`/`STMASK`, and `MARK`/interrupt stalls), IOP
  (`forge-r3000` verified at 55,000 / 55,000 on `SingleStepTests/r3000`, DMAC, INTC, timers), SIF,
  CD/DVD drive with ISO 9660 and UDF filesystem readers, SPU2 registers and AutoDMA, SIO2 DualShock
  2 (including analog pressures and rumble motors) and 8 MB memory cards, IPU core commands, and
  atomic 13-section versioned savestates.
- **Built-in BIOS (`ps2-bios` Stage 1, Stage 2, and Stage 3 P0/P1):** Deterministic 4 MB ROM image
  (`ROMDIR`/`EXTINFO`/`ROMVER`), `SYSTEM.CNF` parser, shared EE/IOP boot sequence with SIF sync,
  cooperative EE threads, semaphores, INTC/DMAC handler queues, 14 boot-resident IOP kernel/service
  IRXs (including `SIFCMD 17h` and `FILEIO`/`IOMAN` TTY stdout), 7 on-demand `rom0:` hardware-driver
  IRXs, `apps/ps2emu-dev --bios` ELF runner (54 / 55 exact byte-for-byte passes and 55 / 55 clean
  exits across pinned `ps2autotests`, with `vu/lower/efu.elf` at 198 / 208 lines within 1-2 ULPs),
  and opt-in developer boundary comparison (`apps/ps2emu-dev --features firmware`).
- **Front ends and tools:** Standalone `apps/ps2emu` (`Pace::Own` live core, DualShock 2 mapping,
  flat settings, 8 MB memory card persistence preserved across savestates, Linux desktop entry),
  pure `forge-c` v0.2 shared library (`apps/ps2emu-core` with embedded controller art and canonical
  title identification), unattended lab runner (`apps/ps2emu-lab`), and release packaging across
  Linux (glibc/musl, x86_64/aarch64), Android (arm64), macOS (universal), and Windows (x86_64).

### Known limitations

- `ps2-bios` Stage 3 remaining work (IOP `THREADMAN`/`SYSCLIB`, `UDNL` reboot, and disc/ELF
  launcher), SPU2 per-voice ADPCM/ADSR/interpolation/reverb, IPU MPEG-1/2 `IDEC`/`BDEC`/`VDEC`
  decoding, intra-page GS VRAM/CLUT swizzle, and 1-2 ULP VU1 EFU reciprocal/Booth rounding edge
  cases are still under development.
- WebAssembly support and JIT recompilers are deferred until the interpreters are measured.

See [Using ps2emu](using.md), [Status](status.md), [Features](features.md),
[Architecture](architecture.md), [Releasing](releasing.md), and [Roadmap](../ROADMAP.md).
