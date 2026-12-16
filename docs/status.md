# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on ps2emu belongs in its compatibility database on emuforge.org, and never here.

## The console

Every part has its crate, its shared interfaces (`ps2-types`) and its savestate section
([architecture](architecture.md)).

| Subsystem | Crate | Status |
|---|---|---|
| Emotion Engine (R5900, MMI, COP0, TLB, caches, COP1) | `ps2-ee` | Implemented (MIPS III/IV + full R5900 MMI, 48-entry paired TLB, visible I-Cache/D-Cache and 20 `CACHE` ops, PS2 single-precision COP1; unit tests and `lazy_matches_stepped` verified; `ps2autotests` `cpu/` pending) |
| EE bus, RAM, scratchpad, DMAC, INTC, timers | `ps2-bus` | Implemented (all 10 DMA channels in normal, chain, interleave and MFIFO modes; INTC INT0 and DMAC INT1/CPCOND0; all 4 timers with gating and SBUS hold; unit tests and `lazy_matches_stepped` verified; `ps2autotests` `dma/` and custom timer ELFs pending) |
| Core scheduler, ELF sideloader, frame clock and savestate framing | `ps2emu-core` | Implemented (one `Deadline` EE run loop, NTSC/PAL `FrameClock` with VBlank IRQs, ELF32 MIPS sideloader without BIOS, catch-up at deadline and on access, IOP/VU slice rule, atomic 13-section save/load; unit tests and `lazy_matches_stepped` verified) |
| VU, VIF, GIF, GS, IPU, IOP, SIF, SPU2, CDVD, SIO2, BIOS | remaining crates | Interfaces and savestate stubs (`docs/hw/bios.md` boundary design written) |

## The app

- `apps/ps2emu-dev`: headless ELF32 sideloader and developer CLI implementing `run` (with
  `--frames`, `--until-pc` / `--stop-pc`, `--max-cycles` / `--cycles`, `--regs`, `--dump-addr`,
  `--kputchar`, `us` and `ram` JSON), `verify`, `core` (with `--headless`), `reload` and `info`
  ([Development](development.md)).
- `apps/ps2emu`, `apps/ps2emu-core` (`forge-c`) and `apps/ps2emu-lab` are not built yet.

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing here. Take a row out when a test shows that it is kept.

| | Missing |
|---|---|
| 1 to 5 | `apps/ps2emu` and `apps/ps2emu-core` (`forge-c`), `ps2-bios`, button mapping, menu and settings |
| 6 | memory cards and unload/reload through `forge-c` (savestate versioning and layout pins are in place) |
| 7 to 9 | remaining hardware crates (GS, GIF, VU, VIF, IOP, SIF, SPU2, CDVD, SIO2, IPU), `apps/ps2emu-lab`, external test suites and speed standard |
| 10 | nothing is missing yet: `ATTRIBUTION.md` names each source as it is used |

## Known gaps and guesses

- **The other processors run in slices:** what the I/O processor or a vector unit in micro mode does to another
  part is seen at most one slice late, and the slice's length is not known yet
  ([architecture](architecture.md#what-runs-late-and-what-can-see-it)).
- Each page in [the hardware](hw/README.md) lists what is not known for its part.
