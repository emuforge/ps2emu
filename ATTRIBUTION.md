# Attribution

**ps2emu is our own implementation, written from public documentation and tests,** and not a port of an
emulator. It has no base. Our code is MPL-2.0 (`COPYING`). No part of it is ported from another project, and
porting one would need a new decision by an owner, with its own entry below. It is not called a clean room:
AI agents write it with a person, and what they learned in their training cannot be ruled out.
[How it was made](docs/how-it-was-made.md) says how, and
[the harness](https://github.com/emuforge/harness/blob/main/guides/from-scratch.md) has the general rules.

It will rest on the research of many people. They have no part in ps2emu: please report its problems here, and not
to them. If somebody is missing or something is wrong, please say so: that comes first.

## The people whose research it rests on

- **psi-rockin and the contributors of ps2tek,** for the PlayStation 2 technical reference that the hardware pages
  will rest on most. [The caveat](#a-caveat-about-ps2tek) below is part of this entry.
- **The authors of the test programs below,** once an owner allows each and its license is checked.
- **MIPS Technologies,** for the public MIPS architecture manuals that the processors' instruction sets rest on.
- **Toshiba Corporation,** for the public *TX System RISC: TX79 Core Architecture* (Rev. 2.0) manual used for the R5900 core's multimedia instructions, cache operations, and COP0/COP1 specifics.
- **The standards bodies** whose public standards for discs and file systems are used below.

## A caveat about ps2tek

ps2tek is allowed here as a **documentation source, for facts only**, under this caveat, which is recorded before
it is first used. What the document says of itself and its sources:

- It says that it is "far from complete" and "usable as a reference for what information is documented", and
  marks many registers as not known or needing more research.
- It has **no license or copyright statement.** Nothing in it gives a right to copy its text.
- It has no list of sources. **In a few places it names another emulator as where a value comes from,** and it
  describes some logic as "used in emulators".
- Some names in it are said to come from symbols left in games' own I/O processor modules, and some function names
  are said to be made up.

So:

- **Only facts are taken.** No text, table or diagram is copied. A table that is in the hardware is made from a
  published formula or measurement, or checked against a test.
- **A value or a piece of logic that ps2tek says comes from an emulator is not used** as if it were the hardware's.
  Where nothing else gives it, the code and `docs/status.md` mark it as resting on an emulator's description and not
  on the hardware, and a test program or what games do has to check it, as
  [the harness](https://github.com/emuforge/harness/blob/main/guides/from-scratch.md#sources) says. Where the document
  only mentions in passing what an emulator does, that is not used.
- **Its BIOS chapter** is used only for what games call and pass at the boundary, never as a description of the
  original's code. `ps2-bios` rests on [what it rests on](#what-the-bios-rests-on).
- Names that come from games' modules or are made up are not taken as the hardware's names. Our own names are used,
  and a comment says which register or call they are.
- It is used at one commit, which is named in `docs/hw/README.md` when it is first used.

## Not used

- The source of any other emulator of this console, in any language or form, whatever its license is. Other
  emulators are run only as unmodified closed boxes, to compare their output with ours, and the hardware tests and
  documentation decide when the two differ. Porting a part from a source whose license fits would need a new decision
  by an owner.
- **Any other project's BIOS replacement,** including open-source ones. The one that was considered says that another
  emulator's source was consulted for it, which [the harness](https://github.com/emuforge/harness/blob/main/guides/firmware.md)
  rules out as a source for ours whatever its license is. ps2emu's `ps2-bios` is our own.
- Leaked or confidential documents, and the console maker's development kits, libraries and manuals.
- Disassemblies, decompilations, listings or traces of the console's BIOS, of its disc and security controllers'
  firmware, and of games, and their bytes. Where a public document rests on one of these, that part is not used.
- What an agent learned in its training, as a source for hardware values or for `ps2-bios`.
- A community development kit (such as ps2sdk) as a source for facts. It may only build test programs, outside the
  repository ([below](#documents-and-tests)); its use as a source would be asked of an owner again.
- Tests with a license that does not allow their use here, in the repository or in a published build.

## What is ported

Nothing. ps2emu has no base and no ported part.

## Documents and tests

Facts only are taken from documents. A test that is committed has a license that allows it. Only publicly accessible documents
are used (owner decision, 2026-12-15), and each one is listed here before it is first used.

| What | By | License | Used for |
|---|---|---|---|
| [ps2tek](https://psi-rockin.github.io/ps2tek/), at a commit named in `docs/hw/README.md` | psi-rockin and contributors | none stated: [see the caveat](#a-caveat-about-ps2tek) | the memory and I/O maps, the EE and its timers, interrupt controller and DMAC, the GIF, GS, VIF, VU and IPU, the I/O processor and its peripherals, and the SIF. Facts only |
| The MIPS architecture manuals (MIPS III, MIPS IV, and MIPS R4000 Microprocessor User's Manual, 2nd Edition) | MIPS Technologies | public documents | the instruction sets and COP0/TLB architecture that the EE and the I/O processor share with other MIPS processors |
| *TX System RISC: TX79 Core Architecture* (Rev. 2.0) | Toshiba Corporation | public chip maker's data sheet | R5900-specific MMI instructions, `CACHE` sub-opcodes, 3-operand multiply/accumulate, `LQ`/`SQ`, and COP0/COP1 specifics. Facts only; built from scratch (owner approval 2026-12-15) |
| *Direct RDRAM 128/144-Mbit (256Kx16/18x32s) Data Sheet* | Rambus Inc. | public chip maker's data sheet | Direct RDRAM serial control registers (`INIT` `21h` with `SRP`/`SDEVID`, `CNFGA` `23h`, `CNFGB` `24h`, `DEVID` `40h`) and `SWR`/`SETR` commands used with owner BIOS boundary observations for `MCH_RICM`/`MCH_DRD` (`ps2-bus`). Facts only |
| [US 7,084,927 B2](https://patents.google.com/patent/US7084927B2/en), *Video processing* (2006) | Sarah Elizabeth Witt; Sony United Kingdom Ltd | public patent | the order of the GS's drawing stages: scissor, alpha, destination alpha and depth test, then blending, then formatting with dithering and the color clamp, with 9 bits for each of R, G and B before it (`ps2-gs`). Facts only |
| [US 6,891,544 B2](https://patents.google.com/patent/US6891544B2/en), *Game system with graphics processor* (2005) | Masaaki Oka, Akio Ohba, Masayoshi Tanaka; Sony Computer Entertainment Inc. | public patent | the same order of tests, and that dithering is for 16-bit targets, named before the clamp, the alpha correction and the format conversion (`ps2-gs`). Facts only |
| [EP 0717350 A2](https://patents.google.com/patent/EP0717350A2/en), *High-speed division and square root calculation unit* (1996) | Gensoh Matsubara; Toshiba Corp. | public patent application | the rule by which the VU1 EFU's divider chooses a digit from a sum word and a carry word (`ps2-vu`). Facts only |
| ECMA-119 (ISO 9660), ECMA-130 (CD-ROM), ECMA-267 (DVD-ROM) and ECMA-167 with OSTA UDF | Ecma International, OSTA | public standards | the discs' sectors and file systems (`forge-disc`, `ps2-cdvd`) |
| ITU-T Rec. H.262 (ISO/IEC 13818-2) and ITU-R Rec. BT.601 | ITU, ISO/IEC | public standards | MPEG-2 bitstream framing, `IDEC`/`BDEC`/`VDEC` macroblock decoding, and YCbCr-to-RGB color space conversion (`ps2-ipu`). Facts only |
| *Tool Interface Standard (TIS) Executable and Linking Format (ELF) Specification* (Version 1.2, May 1995) | TIS Committee | public specification | the ELF32 header and program header layout used to sideload MIPS executables into EE main RAM (`ps2-core::elf`). Facts only |
| *System V Application Binary Interface: MIPS RISC Processor Supplement* (3rd Edition, 1996) | SCO / MIPS | public specification | standard `R_MIPS_*` ELF32 relocation record types for IOP IRX dynamic loading (`ps2-bios`). Facts only |
| ps2autotests | its authors | ISC (root `LICENSE.md`) and AFL-2.0 (`common/` helpers), pinned at `97469ffbed8631277b94e28d01dabd702aa97ef3` | allowed by an owner (2026-12-15), pinned by commit. Test programs with expected results recorded on a console, built and run from a folder outside the repository (`$PS2_TESTS`). Their expected values are data, never proof |
| ps2sdk (ps2dev) | its authors | AFL-2.0 | the toolchain that builds the test programs above, outside the repository. Nothing of it is in ps2emu, and it is not a source for facts |
| The console's own BIOS, from a dump that an owner made of their own console | | | **local comparison only,** through [forge-firmware](https://github.com/emuforge/forge/tree/main/crates/forge-firmware), watched only at its boundary, and never disassembled; none of its bytes are in the repository. No dump, name, hash or location is in this repository or any published page. The tool is a developer switch that is off by default, and results never come from it |
| Owners' own game discs | | | local checks and sweeps only, on the owners' machines. No game is in the repository or any build |

## What the BIOS rests on

`ps2-bios` (the EE kernel, the I/O processor's kernel and the `rom0:` modules that games load and call) is our own
and rests on: public documents (above), and what games and tests are seen to do at the place where they meet it.
The original BIOS is watched only at its boundary, from owners' own dumps, and never disassembled. None of its bytes
are in the repository, and no value of it is allowed yet (each would be listed here when allowed). Each call goes in
with a finding: the game or test that needs it, and what differed.

## emuforge's own code that it reuses

| What | From | License | Used for |
|---|---|---|---|
| [forge](https://github.com/emuforge/forge) (`forge-app`, `forge-c`, `forge-lab`, `forge-disc`, `forge-gpu-picture`, `forge-r3000`, `forge-state`, `forge-firmware`, and `forge-jit-memory`) | emuforge | MPL-2.0 | the standalone app (`forge-app`), the `forge-c` C core API, the unattended lab (`forge-lab`), CD/DVD discs, v5 DVD CHD, and UDF (`forge-disc`), zero-copy GPU shared picture rings on Android and macOS (`forge-gpu-picture`), the IOP MIPS I core (`forge-r3000`, generalized from `ps1emu`'s MPL-2.0 `ps1-r3000`), versioned savestates (`forge-state`), the opt-in firmware boundary watch (`forge-firmware`), and executable JIT memory (`forge-jit-memory` for `ps2-ee-jit`, `ps2-vu-jit`, and `ps2-iop-jit`) |

## Crates that it is built with

`cargo deny check` checks that the license of each dependency crate (including `sha1` for canonical
homebrew and standalone ELF title hashing, `jpeg-encoder` for screenshots and lab frames, and the
workspace's other crates.io dependencies) is allowed (`deny.toml`).

This software is based in part on the work of the Independent JPEG Group (through the `jpeg-encoder` crate, which writes
screenshots and lab frame captures).
