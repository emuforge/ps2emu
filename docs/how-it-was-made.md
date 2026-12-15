# How it was made

How ps2emu was designed, built, and verified by owners working with AI agents. See
[Attribution](../ATTRIBUTION.md) for license and lineage details.

## What the person decided, and what agents did

| Decided by the owner | Done by agents |
|---|---|
| Our own implementation from scratch, with no base, under `MPL-2.0` (2026-12-15) | The survey of sources, tests and options, from licenses, READMEs and public documentation |
| Our own BIOS, `ps2-bios`; the owner's own BIOS dumps only for comparison at the boundary, on the owner's machine | `ATTRIBUTION.md`, `ROADMAP.md`, `docs/features.md` and `docs/overview.md` |
| Agents' training knowledge is not a source for hardware values or the BIOS | The milestone plan and the interfaces between the parts |

## How it was built, in order

1. **The scaffold** (2026-12-15): `./harness new ps2emu ps2 "PlayStation 2" MPL-2.0`, then the license, the credits,
   the roadmap, the features and the overview, with no emulator code.

## Verification methods

Document the unit tests, hardware test ROMs (with licenses), differential comparisons, savestate
layout checks, and lab runs used to verify behavior.

## What this can and cannot show

State honestly what has been verified, what CI does not cover (such as commercial games), and that
per-game results belong only in the compatibility database.
