# Releases

Release notes for versioned releases of ps2emu, newest first. Update this page on `main` with a
`## <version>` section before cutting a version tag with `./harness release ps2emu <version>`.
Per-game test outcomes live in the
[compatibility database](https://emuforge.org/emulators/ps2emu/compatibility/), never here.

## Unreleased

No versioned release has been cut yet. Pre-launch Milestone 5 work is in progress on `main`:

### Highlights

- **Core and hardware subsystems (`crates/ps2-core` and subsystem crates):** Emotion Engine (R5900,
  MMI, COP0, 48-entry TLB, visible I/D caches, PS2 single-precision COP1), EE bus/DMAC/INTC/timers,
  GIF PATH1/2/3 arbiter, exact 1x Graphics Synthesizer software renderer and display controller,
  VU0/VU1 and VIF0/VIF1, IOP (`forge-r3000`, DMAC, INTC, timers), SIF, CD/DVD drive with ISO 9660
  and UDF filesystem readers, SPU2 registers and AutoDMA, SIO2 DualShock 2 (including analog
  pressures and rumble motors) and 8 MB memory cards, IPU core commands, and atomic 13-section
  versioned savestates.
- **Built-in BIOS (`ps2-bios` Stage 1):** Deterministic 4 MB ROM image (`ROMDIR`/`EXTINFO`/`ROMVER`),
  `SYSTEM.CNF` parser, shared EE/IOP boot sequence with SIF sync, 18 Stage 1 EE syscalls, and
  opt-in developer boundary comparison (`apps/ps2emu-dev --features firmware`).
- **Front ends and tools:** Standalone `apps/ps2emu` (`Pace::Own` live core, DualShock 2 mapping,
  flat settings, 8 MB memory card persistence preserved across savestates, Linux desktop entry),
  pure `forge-c` v0.2 shared library (`apps/ps2emu-core` with embedded controller art and canonical
  title identification), unattended lab runner (`apps/ps2emu-lab`), and release packaging across
  Linux (glibc/musl, x86_64/aarch64), Android (arm64), macOS (universal), and Windows (x86_64).

### Known limitations

- `ps2-bios` Stages 2 and 3 (IOP kernel, `LOADCORE`/IRX loader, SIF RPC, and `rom0:` modules),
  SPU2 per-voice synthesis, IPU MPEG-1/2 `IDEC`/`BDEC`/`VDEC` decoding, and remaining VU/VIF edge
  cases are still under development.
- WebAssembly support and JIT recompilers are deferred until the interpreters are measured.

See [Using ps2emu](using.md), [Status](status.md), [Features](features.md),
[Architecture](architecture.md), [Releasing](releasing.md), and [Roadmap](../ROADMAP.md).
