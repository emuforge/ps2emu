# Roadmap

Where ps2emu is going. `docs/status.md` says where it is. It is our own implementation, written from public
documentation and tests, under MPL-2.0, with no base. Each step ends with a commit that builds, passes its tests
and has its `docs/hw/` page. The commits are not squashed, so that the history shows how it was made.

ps2emu is a **live core** (`Pace::Own`, as xbemu): it has no replay standard, so rewind, fast forward and movie
tests are not in its base, and it exports `forge-c` from `apps/ps2emu-core`.

0. **Decisions and scaffold.** *Decided* by the owner on 2026-12-15: from scratch under MPL-2.0, our own BIOS
   (`ps2-bios`), no console to measure on, the owner's own BIOS dumps for boundary comparison on the owner's machine
   only; only publicly accessible documents, ps2tek under its caveat; ps2autotests pinned by commit, built with ps2sdk
   outside the repository (ps2sdk is not a source); the options' places in `docs/features.md`. `./harness new ps2emu
   ps2 "PlayStation 2" MPL-2.0` was run on 2026-12-15. The first commit is the scaffold, this file, `ATTRIBUTION.md`,
   `docs/features.md` and `docs/overview.md`, with no emulator code. *Open:* WebAssembly, after the interpreters are
   measured.
1. **The interfaces first.** Every crate, empty, with the types that sit between the parts: the EE bus and its
   regions, the DMAC and its channels' handshake with each device, the SIF between EE and IOP, the GIF's three paths
   and the VIF, the interrupt lines, who owns the clock, what a call costs in time, how far one part may run ahead of
   another, and the savestate sections. Written down in `docs/architecture.md` before any engineer builds on them.
2. **The Emotion Engine and its shared chips**, each with its tests before anything is joined: the R5900 core (the
   MIPS III and IV instructions it has, its 128-bit multimedia instructions, COP0 and its exceptions, the TLB, the
   scratchpad), its FPU (COP1) with the rounding and range that the public documents give, and the bus, the DMAC, the
   interrupt controller and the timers. A program can be sideloaded in `ps2emu-dev` before any BIOS exists. The
   scheduler, with one next-event time and lazy catch-up, and a test that compares catch-up with running step by step.
3. **Each hardware subsystem with its `docs/hw/` page**, in the order in which programs use them:
   - the **Graphics Synthesizer** and the **GIF**, as an exact software renderer at 1x first, with its CRT
     controller (the picture the console sends out);
   - the **vector units** VU0 and VU1, in micro and macro mode, and the **VIF**s that feed them;
   - the **I/O processor**, on `ps1-r3000` from ps1emu (moved to forge first, as change-shared says), its DMA,
     interrupts and timers, and the **SIF** with the EE;
   - the **disc drive (CDVD)**, CD and DVD images through `forge-disc` (DVD support added there), with the
     drive's own speed;
   - the **sound processor (SPU2)**, the **controller and memory card ports (SIO2)**, and the **image decoder
     (IPU)**.
4. **Our own BIOS (`ps2-bios`)**: the EE kernel, the IOP kernel and the `rom0:` modules that games load and call,
   from what games are seen to do, never from the original's code. Each call goes in with a finding (the game or
   test that needs it, and what differed). *Stage 1:* start-up, exceptions and interrupts, threads and semaphores,
   loading a program from the disc, SIF RPC. *Stage 2:* the controller, memory card, disc and sound modules that
   games call by name. *Stage 3:* compare with the original at the boundary, from the owner's own dumps and discs,
   on the owner's machine only, through `forge-firmware` in `ps2emu-dev` (a developer switch, off by default), one
   finding per commit. The loop and what it may log are
   [the harness's](https://github.com/emuforge/harness/blob/main/guides/firmware.md).
5. **Front ends and tools**: `apps/ps2emu-core` exporting `forge-c`, the standalone app, WebAssembly where the
   speed allows it, `ps2emu-dev`, `ps2emu-lab`, the logo and the controller art, packages and CI. The rest of the
   base, with button mapping and savestates that are plain data and have a version.
6. **The lab, playtests and the remaining documentation**: an unattended run of the owner's library, failures
   sorted by cause (BIOS, disc, GS, VU, timing) and fixed by cause; `docs/architecture.md`,
   `docs/how-it-was-made.md` and `docs/status.md` complete. What games do is the compatibility database's.
7. **Speed**: recompilers for the EE and the VUs on `forge-jit-memory`, each giving exactly the interpreter's
   results, and each optimization pass with its measurements in `docs/performance.md`.
8. **The extras** that the owner chooses from `docs/features.md`, each off by default and free while off.

**The first release is a 0.x.** It is complete, and 1.0, when it keeps all of
[the commandments](https://github.com/emuforge/harness/blob/main/guides/commandments.md). `docs/status.md` lists
those it does not keep yet.
