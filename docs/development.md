# Development

You need the Rust toolchain that `rust-toolchain.toml` names.

```text
cargo build --release
cargo test --workspace
tools/check.sh          # everything CI runs; before every push
tools/check.sh clippy   # only one of its parts: format, clippy, tests, licenses or markdown
```

`tools/check.sh` also needs two tools:

```text
cargo install --locked cargo-deny
cargo install --locked --git https://github.com/emuforge/forge forge-docs
```

## Playing

Build and run the standalone app (`apps/ps2emu`) with a PlayStation 2 disc image (`.iso`, `.cue`,
`.chd`) or `.elf` executable (or omit `GAME` to open the file picker):

```text
cargo run --release -p ps2emu -- path/to/game.iso
```

Build the pure `forge-c` live core shared library (`apps/ps2emu-core`, outputting
`libps2emu_core.so`, `libps2emu_core.dylib`, or `ps2emu_core.dll` under `target/release/`):

```text
cargo build --release -p ps2emu-core
```

See [Using ps2emu](using.md) for all standalone CLI flags, controls, settings, and `forge-c` host
integration details.

## Without a window (`ps2emu-dev`)

`apps/ps2emu-dev` loads an ELF32 little-endian MIPS executable straight into EE main RAM (bare-metal
by default, or after booting `ps2-bios` with `--bios`), a disc image (`.iso`, `.cue`, `.chd`), or an
IOP `.irx` module (auto-detected by `.irx` extension or forced with `--irx`) and runs `ps2-core`
headless. It exits with status `3` when the core refuses the ELF or IRX.

```text
ps2emu-dev run GAME.elf|GAME.iso [--bios | --with-bios] [--frames N]
               [--until-pc HEX | --stop-pc HEX] [--until-word ADDR:VALUE]
               [--max-cycles N | --cycles N] [--pal] [--headless] [--times N]
               [--ram-fill BYTE] [--seed N] [--sp HEX] [--regs] [--dump-addr HEX:LEN]
               [--dump-ram PATH] [--dump-frame PATH] [--dump-audio PATH]
               [--kputchar] [--trace-syscalls] [--trace-sif]
               [--load-state PATH] [--load-after N] [--play-from PATH] [--save-state PATH]
               [--slice N] [--cpu auto|jit|interpreter] [--gfx threaded|inline|lockstep]
               [--fast-math] [--gpu software|vulkan] [--scale 1..8] [--fxaa]
               [--aniso 1|2|4|8|16] [--filter native|bilinear|nearest]
               [--deinterlace bob|blend|weave] [--memcard] [--memcard-file PATH]
               [--dump-memcard PATH] [--press FRAME:BTN:LEN] [--diag-last N]
ps2emu-dev run MODULE.irx [--irx] [--bios | --with-bios] [--frames N] [--max-cycles N | --cycles N]
                          [--pal] [--headless] [--ram-fill BYTE] [--seed N] [--regs] [--kputchar]
ps2emu-dev verify GAME.elf --out FILE [--frames N] [--pal] [--ram-fill BYTE] [--seed N] [--sp HEX] [--cpu MODE]
ps2emu-dev core GAME.elf --out FILE [--frames N] [--pal] [--headless] [--ram-fill BYTE] [--seed N] [--sp HEX] [--cpu MODE]
ps2emu-dev reload GAME.elf [--frames N] [--pal] [--ram-fill BYTE] [--seed N] [--sp HEX] [--cpu MODE]
ps2emu-dev info GAME.elf
```

- `run` runs the core headless and prints a final JSON line per repetition with `frames`, `cycles`,
  `pc`, `stop` (`frames`, `cycles`, `pc` or `exit`), `us` (CPU microseconds per frame) and `ram`
  (16-hex hash of EE main RAM). Pass `--bios` (alias `--with-bios`) to boot `ps2-bios` through SIF
  sync before launching `GAME.elf`, stopping with `"stop":"exit"` when the ELF invokes `Exit`
  (`04h`) or `LoadExecPS2` (`7Bh`). When given an IOP `.irx` file (or `--irx`), `run` boots
  built-in `ps2-bios`, loads, relocates, links, and starts the module on the IOP through `LOADFILE`
  (`80000006h`) and `MODLOAD`/`LOADCORE`, streams `IopTtyRing` output (`stdio`/`IOMAN 07h`) to
  stderr when `--kputchar` is passed, and stops with `"stop":"exit"` once `_start` returns. When
  `--until-pc HEX` (or `--stop-pc HEX`) is given and the target PC is not reached within the frame
  or cycle budget, it exits with status `1`. Optional `--regs`, `--dump-addr HEX:LEN`, `--kputchar`
  (streaming `KPUTCHAR` `1000F180h` plus, under `--bios` or `.irx`, read-only IOP `IOMAN` TTY ring
  output beyond any fixed cap), `--trace-syscalls` (bounded EE `SYSCALL` and SIF1 `BIND`/`CALL`
  trace), `--trace-sif` (SIF1 `RESET`/`BIND`/`CALL` trace without syscall spam), and `--diag-last N`
  (per-frame GS/SPU2/timing diagnostics for the last `N` frames) write to stderr so the last stdout
  line stays parseable JSON.
- `--dump-frame PATH` writes a picture: `.ppm` keeps every pixel, for comparing two builds, and `.jpg`
  is smaller, for looking at (with `--diag-last`, `{f}` in `PATH` expands to the frame number). Use
  the same options for both builds: deinterlacing depends on the picture that was read out before, so
  reading the same field again gives another one. `--dump-audio PATH` writes drained stereo SPU2
  audio as a 48 kHz WAV file, `--save-state PATH` saves a savestate at the end of the run, and
  `--memcard` / `--memcard-file PATH` / `--dump-memcard PATH` attach or dump an 8 MB port 1 memory
  card. `--press FRAME:BTN:LEN` holds pad 1 button `BTN` starting at frame `FRAME` for `LEN` frames.
  `--gpu`, `--scale`, `--fxaa`, `--aniso`, `--filter`, and `--deinterlace` select and configure the
  Vulkan renderer, and `--fast-math` enables the live-play fast-math JIT mode.
- `run --load-state STATE --load-after N` plays N frames first and then loads the state into the same
  machine, as the app does. The JSON line at the end has to be the same as without `--load-after`,
  apart from `us`. `--play-from STATE` plays another savestate before that, so that code of another
  scene is compiled when the state comes.
- `verify`, `core` and `reload` draw in software from power-on, and refuse options such as `--gpu` and
  `--load-state`.
- `verify` writes 32 bytes per frame (four little-endian 64-bit hashes: memory, picture, sound,
  state) to `--out`.
- `core` writes 8 bytes per frame (little-endian 64-bit hash of program-visible memory and state) to
  `--out`. Output with `--headless` matches output without it.
- `reload` runs two consoles, periodically saves state from one, advances the other (toggling
  `--headless`), loads the saved state into it, and fails if any following frame differs.
- `info` prints the ELF entry point, flags and validated `PT_LOAD` segments.

Two builds can be compared with `forge`'s `tools/builds.py` (`compare`, `reload`, `times`, `sweep`)
using `run`, `verify`, `core` and `reload`.

### Faults in motion

A fault that lasts a single field does not show in stills. `tools/motion.py` runs a build from a savestate
with buttons pressed, looks at every field, and lists those where part of the picture jumps and does not
follow from the fields around it, with a sheet of pictures for each:

```text
tools/motion.py BIN DISC STATE --press 60:left:20 --press 90:square:4 [--frames 260] [--out DIR]
tools/motion.py --self-test
```

It takes about half a minute for 260 fields, and needs numpy and Pillow. Use it after a change of timing,
from a state in play. Hits, flashes and things that pass close to the camera are flagged too, so look at the
sheets. It does not see a fault of three fields or more, or a thing that jumps and stays there. The sheets
are pictures of a game and stay outside the repository.

### External test suites (`$PS2_TESTS`)

Pinned external test suites (`SingleStepTests/r3000`, `ps2autotests`, and custom freestanding ELFs)
live outside the repository under `$PS2_TESTS` ([`ATTRIBUTION.md`](../ATTRIBUTION.md)).
`tools/autotests.py` runs all 78 `ps2autotests` programs through `ps2-bios` and compares what each
prints with its `.expected` file, in a few seconds. Each runs twice: compiled, as games run, with the
graphics thread, and interpreted. The two are counted apart. The programs are in the suite's repository,
so nothing has to be built:

```text
git clone https://github.com/unknownbrackets/ps2autotests "$PS2_TESTS/ps2autotests"
git -C "$PS2_TESTS/ps2autotests" checkout 97469ffbed8631277b94e28d01dabd702aa97ef3
tools/autotests.py [BIN] [--only cpu/ee] [--cpu compiled|interpreted] [-j 7]
```

It fails when a result is not the known one, better or worse; `KNOWN` in the script names each program that
differs, for each way, and why. Output counts up to the first
`-- TEST END`, where the suite's own recorder stopped reading the console: `cpu/iop/lsudelay.irx`
prints more after it, and what a console prints there is not known. One program by hand:

```text
ps2emu-dev run "$PS2_TESTS/ps2autotests/tests/cpu/ee/alu.elf" --bios --headless --kputchar --max-cycles 100000000
ps2emu-dev run "$PS2_TESTS/ps2autotests/tests/cpu/iop/alu.irx" --bios --headless --kputchar --max-cycles 200000000
```

`--cpu interpreter` runs it interpreted. `--gfx lockstep` keeps VIF1, VU1 and the GIF with the DMAC, which
tells a fault of a recompiler from one of the graphics thread's timing. `--slice N` sets the slice of
all other processors. A comparison of timing needs a slice of 256 or less for VU1, which is lockstep's default.

### A recompiler that leaves after every block

With the feature `leave-every-block` of `ps2-ee-jit` (x86-64), every compiled EE block returns to Rust instead
of running on into the next one. The machine must not notice: a run has to end with the same `ram` hash as the
same run of the standard build. It is a test switch, for a build that is compared and then deleted.

```sh
cargo build --release -p ps2emu-dev -p ps2-ee-jit --features ps2-ee-jit/leave-every-block
```

### The same moment in another emulator

Another emulator is run as a closed box, and two options of `run` find the moment that it shows:
`--until-word ADDR:VALUE` stops after the first frame that leaves VALUE in a word of EE RAM (a
counter of the game's own, such as the fields since the scene began), and `--dump-ram FILE` writes
EE RAM. A difference is a place to look, and never says which side is right: PCSX2 v2.8.2 with its
default float settings does not give the console's results in `cpu/ee_fpu/arithmetic.elf`,
`cpu/ee_fpu/muldiv.elf`, `cpu/ee_fpu/sqrt.elf` and `vu/games/triace.elf`, so floats that differ in
their last bits are expected.

### Comparing `ps2-bios` against an owner's dump (`--features firmware`)

To grow `ps2-bios` against an owner's own local 4 MB BIOS dump at the boundary without ever
reading or disassembling it ([the BIOS](hw/bios.md),
[the harness's firmware guide](https://github.com/emuforge/harness/blob/main/guides/firmware.md)),
`apps/ps2emu-dev` has an opt-in `firmware` Cargo feature that is **off by default**:

```text
cargo run -p ps2emu-dev --features firmware -- compare GAME.elf --firmware PATH \
    [--frames N] [--load-fw-state FILE | --save-fw-state FILE] \
    [--max-calls-per-entry N] [--detail N] [--only HEX]
cargo run -p ps2emu-dev --features firmware -- boundary-diff GAME.iso|GAME.elf --firmware PATH \
    [--frames N] [--boot-frames N] [--direct-boot] [--gpu software|vulkan] [--memcard] \
    [--press FRAME:BTN:LEN] [--trace-syscalls | --no-count-syscalls] [--detail N] \
    [--save-fw-state FILE | --load-fw-state FILE] \
    [--dump-fw-frame FILE] [--dump-ours-frame FILE]
```

- `compare` runs `forge_firmware::compare` for per-syscall black-box comparison.
- `boundary-diff` runs both the owner's local firmware and built-in `ps2-bios` side by side and
  prints a concise first-divergence summary across game-boundary events (EE syscalls from user RAM,
  SIF1 CMD/RPC headers, CDVD N/S commands, SIO2 pad/memory card/rumble state, SPU2 voices/ADMA/audio
  peaks, and GS `PMODE`/luma) without ever logging BIOS bytes or internal BIOS PCs. Use
  `--save-fw-state` once to save the booted pre-launch firmware state and reuse it across multiple
  titles with `--load-fw-state`.
- The `firmware` feature lives strictly on `apps/ps2emu-dev` and is never enabled in the standard
  build, `ps2-core`, `apps/ps2emu`, `apps/ps2emu-core`, `apps/ps2emu-lab`, CI, or any published
  binary.
- Measured commands (`run`, `verify`, `core`, `reload`) refuse to start when `ps2emu-dev` is built
  with `--features firmware`. Published or measured results never come from this build.
- No dump hash, name, path, or byte is stored in this repository; `--firmware` checks only 4 MB
  size and a readable `ROMDIR` `"RESET"` entry locally.

## The lab (`ps2emu-lab`)

`apps/ps2emu-lab` is the unattended batch runner and interactive session tool built on `forge-lab`
and `ps2-core`. It reads disc images and ELFs strictly read-only and refuses titles listed on the
`forge-lab` block list.

```text
ps2emu-lab identify GAME|FOLDER...
ps2emu-lab sweep GAME|FOLDER... [--jobs N] [--seconds N] [--again OUTCOME] [--out DIR]
ps2emu-lab summary [--out DIR]
ps2emu-lab pack FOLDER --database DIR [--out DIR]
ps2emu-lab serve GAME [--out DIR]
ps2emu-lab ask SOCKET COMMAND...
ps2emu-lab reload GAME [--seconds N] [--frames N]
```

- `identify` prints canonical title identity (`ps2_core::identify::identify_path`: lowercase serial
  for retail PS2 discs, `BOOT2` SHA-1 for homebrew discs, or raw ELF SHA-1) for one or more files or
  folders.
- `sweep` runs each discovered title in an isolated per-title subprocess with wall-clock timeout,
  preserving completed entries across interrupted or resumed runs, records up to two representative
  JPEG frames and peak audio level, and writes run records under `--out`. Use `--again OUTCOME` to
  re-run only titles matching a prior outcome.
- `summary` groups recorded sweep outcomes and failure signatures (`forge_lab::report::signature`).
- `pack` validates sweep output against `DIR/titles.json` and writes a compatibility database batch
  (`forge_lab::batch::write`); it refuses builds stamped `-dirty` by `build.rs`.
- `serve` starts an interactive Unix-socket session for `GAME`, and `ask` sends commands (`press`,
  `wait`, `settle`, `save`, `load`, `mark`, `prove`, `quit`) to that socket.
- `reload` runs a headless savestate round-trip determinism check for `GAME`.

## This documentation

It is the Markdown in `docs/`, and emuforge.org makes the pages. The harness says
[how it is written](https://github.com/emuforge/harness/blob/main/guides/documentation.md), and
`forge-docs check .` (part of `tools/check.sh`) validates every page and link.
