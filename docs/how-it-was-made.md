# How it was made

How ps2emu was designed, built, and verified by owners working with AI agents. See
[Attribution](../ATTRIBUTION.md) for license and lineage details.

## What the person decided, and what agents did

| Decided by the owner | Done by agents |
|---|---|
| Our own implementation from scratch, with no base, under `MPL-2.0` (2026-12-15) | The survey of sources, tests and options, from licenses, READMEs and public documentation |
| Our own BIOS, `ps2-bios`; the owner's own BIOS dumps only for comparison at the boundary, on the owner's machine | `ATTRIBUTION.md`, `ROADMAP.md`, `docs/features.md` and `docs/overview.md` |
| Agents' training knowledge is not a source for hardware values or the BIOS | The milestone plan and the interfaces between the parts |
| Only publicly accessible documents; ps2tek for facts only, under the caveat in `ATTRIBUTION.md` (2026-12-15) | |
| ps2autotests used, pinned by commit, outside the repository; ps2sdk only as the toolchain that builds them, not as a source (2026-12-15) | |
| The place of each option in `docs/features.md` as proposed; WebAssembly decided after the interpreters are measured (2026-12-15) | |
| Builds and `tools/check.sh` run in throwaway `rust:1.100.0` containers on an owner-approved build host, with capped CPU, memory and disk use; external test suites need a separate decision before running there (2026-12-15) | First `tools/check.sh` run on the interfaces, `Cargo.lock`, and the formatting and link fixes it found |

## How it was built, in order

1. **The scaffold** (2026-12-15): `./harness new ps2emu ps2 "PlayStation 2" MPL-2.0`, then the license, the credits,
   the roadmap, the features and the overview, with no emulator code.
2. **The interfaces** (2026-12-15): every crate, with the types between the parts (the time base and clock domains,
   the deadline and lazy catch-up, the EE's memory map, the bus device, the DMA handshake, the interrupt lines, the
   GIF's paths, one savestate section per crate with a layout test), [the architecture](architecture.md) and a
   page per part in [the hardware](hw/README.md), each value with its source or marked as not known. No part runs yet.
   Verified with `tools/check.sh` (format, clippy, unit and savestate layout tests, `cargo-deny` and `forge-docs`)
   and its generated `Cargo.lock`.

## Verification methods

Document the unit tests, hardware test ROMs (with licenses), differential comparisons, savestate
layout checks, and lab runs used to verify behavior.

## What this can and cannot show

State honestly what has been verified, what CI does not cover (such as commercial games), and that
per-game results belong only in the compatibility database.
