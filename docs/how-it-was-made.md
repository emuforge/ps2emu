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
| The place of each option in `docs/features.md` as proposed; WebAssembly decided after the interpreters are measured (2026-12-15) | |
| Builds and `tools/check.sh` run in throwaway `rust:1.100.0` containers on an owner-approved build host, with capped CPU, memory and disk use; external test suites need a separate decision before running there (2026-12-15) | `tools/check.sh` runs on the interfaces and Milestone 2, `Cargo.lock`, and the formatting and link fixes they found |
| Reviewed commits and approved pushes go directly to `main` (not PR branches) to avoid unneeded CI usage, while keeping the human confirmation gate before every commit and push (2026-12-15) | Staging and verification in isolated branches before each owner-confirmed commit onto `main` |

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

## Verification methods

- **Workspace gate (`tools/check.sh`):** `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`,
  `cargo test --workspace --locked`, `cargo deny check`, and `forge-docs check .`.
- **Unit and equivalence tests:** instruction, exception, TLB, cache, FPU, DMAC, INTC, timer, ELF32 loader, and
  `FrameClock` unit tests across `ps2-ee`, `ps2-bus`, `ps2emu-core`, and `apps/ps2emu-dev`; `lazy_matches_stepped`
  tests proving catch-up execution matches single-step execution; and `ps2emu-dev reload` headless savestate
  round-trip tests.
- **Savestate layout pins:** each of the 13 crates pins its savestate section tag, version, and binary layout
  (`the_saved_layout_of_..._is_pinned`).
- **External hardware test suites (planned):** `ps2autotests` (ISC, pinned by commit outside the repository under
  `$PS2_TESTS`) plus custom freestanding ELFs for subsystems absent from `ps2autotests`, pending build-host approval
  for external suites.

## What this can and cannot show

- **Verified so far:** workspace build, lint, license, documentation, unit tests, savestate layout pins, atomic
  savestate reload determinism, and lazy-vs-stepped timing equivalence for `ps2-ee`, `ps2-bus`, `ps2emu-core`, and
  `apps/ps2emu-dev`.
- **Not verified yet:** no external `ps2autotests` ROMs or hardware console measurements have been run yet, the
  remaining hardware crates (GS, GIF, VU, VIF, IPU, IOP, SIF, SPU2, CDVD, SIO2) and `ps2-bios` are not implemented
  yet, and no commercial games have been booted.
- CI does not run commercial games or retail BIOS dumps. Per-game results belong only in the compatibility database
  (`ps2emu-compatibility`) and never in this repository.
