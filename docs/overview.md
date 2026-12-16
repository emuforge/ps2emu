# PlayStation 2 games, with a BIOS of our own

ps2emu emulates the PlayStation 2 from disc images (`.iso`, `.cue`, `.chd`) and standalone `.elf`
executables. It is in early active development: [Status](status.md) says what is implemented and
what is still in progress.

**There is no console BIOS to supply.** Most emulators of this console ask the player for one.
ps2emu includes its own replacement, `ps2-bios`, built from public documentation and what games and
test programs are seen to do at the boundary, so your own game is the only file it needs
([the BIOS](hw/bios.md)).

## Where it comes from

ps2emu is our own implementation, written from scratch in Rust from public documentation and tests.
**It has no base: it is not a port of any other emulator.** Our code is MPL-2.0. It is not called a
clean room: AI agents write it with a person, and what they learned in their training cannot be
ruled out. [Attribution](../ATTRIBUTION.md) lists every document, test, and license with its
caveats, and [How it was made](how-it-was-made.md) records what owners decided and how each stage
was built and checked.

It rests on the work of people who documented the PlayStation 2 hardware publicly, and on
emuforge's own shared code in `forge`: `forge-r3000` (generalized from `ps1emu`'s MPL-2.0
PlayStation processor for the PlayStation 2's I/O processor), `forge-disc` (CD, DVD, and UDF
images), `forge-state`, `forge-firmware`, `forge-app`, `forge-c`, and `forge-lab`.

If somebody is missing or something is wrong, please say so: that comes first.

## What we added

- **Built-in `ps2-bios` (Stage 1):** a deterministic 4 MB ROM image with `ROMDIR`/`EXTINFO`/`ROMVER`,
  `SYSTEM.CNF` parsing, dual-CPU EE and IOP boot with SIF synchronization, and 18 core EE syscalls
  ([the BIOS](hw/bios.md)). Stages 2 and 3 (IOP kernel, IRX loader, SIF RPC, and `rom0:` modules)
  are in progress.
- **Full console architecture on one time base:** the Emotion Engine (R5900, MMI, COP0/TLB/caches,
  COP1), EE bus/DMAC/INTC/timers, GIF, exact 1x Graphics Synthesizer software renderer, VU0/VU1,
  VIF0/VIF1, I/O processor, SIF, CD/DVD drive with ISO 9660 and UDF readers, SPU2 register map and
  AutoDMA, SIO2 DualShock 2 (with analog pressures and rumble) and 8 MB memory cards, and IPU
  ([Architecture](architecture.md), [Status](status.md)).
- **Standalone app, `forge-c` live core, and lab:** desktop and Android app (`apps/ps2emu`) with
  DualShock 2 button mapping, flat settings, ten savestate slots, and 8 MB memory cards stored
  outside savestates so loading a state never overwrites player saves; native `forge-c` v0.2 shared
  library (`apps/ps2emu-core`) with embedded controller art and canonical title identification; and
  unattended batch testing (`apps/ps2emu-lab`) ([Using ps2emu](using.md),
  [Development](development.md)).
