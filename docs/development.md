# Development

You need the Rust toolchain that `rust-toolchain.toml` names.

```
cargo build --release
cargo test --workspace
tools/check.sh          # everything CI runs; before every push
tools/check.sh clippy   # only one of its parts: format, clippy, tests, licenses or markdown
```

`tools/check.sh` also needs two tools:

```
cargo install --locked cargo-deny
cargo install --locked --git https://github.com/emuforge/forge forge-docs
```

## Playing

The standalone app (`apps/ps2emu`) and `forge-c` shared library (`apps/ps2emu-core`) are not built
yet.

## Without a window (`ps2emu-dev`)

`apps/ps2emu-dev` sideloads an ELF32 little-endian MIPS executable straight into EE main RAM (no
BIOS needed) and runs `ps2emu-core` headless. It exits with status `3` when the core refuses the
ELF.

```
ps2emu-dev run GAME.elf [--frames N] [--until-pc HEX | --stop-pc HEX] [--max-cycles N | --cycles N]
                        [--pal] [--headless] [--times N] [--ram-fill BYTE] [--seed N]
                        [--sp HEX] [--regs] [--dump-addr HEX:LEN] [--kputchar]
ps2emu-dev verify GAME.elf --out FILE [--frames N] [--pal] [--ram-fill BYTE] [--seed N] [--sp HEX]
ps2emu-dev core GAME.elf --out FILE [--frames N] [--pal] [--headless] [--ram-fill BYTE] [--seed N] [--sp HEX]
ps2emu-dev reload GAME.elf [--frames N] [--pal] [--ram-fill BYTE] [--seed N] [--sp HEX]
ps2emu-dev info GAME.elf
```

- `run` runs the core headless and prints a final JSON line per repetition with `frames`, `cycles`,
  `pc`, `stop` (`frames`, `cycles` or `pc`), `us` (CPU microseconds per frame) and `ram` (16-hex
  hash of EE main RAM). When `--until-pc HEX` (or `--stop-pc HEX`) is given and the target PC is
  not reached within the frame or cycle budget, it exits with status `1`. Optional `--regs`,
  `--dump-addr HEX:LEN` and `--kputchar` diagnostics write to stderr so the last stdout line stays
  parseable JSON.
- `verify` writes 32 bytes per frame (four little-endian 64-bit hashes: memory, picture, sound,
  state) to `--out`.
- `core` writes 8 bytes per frame (little-endian 64-bit hash of program-visible memory and state) to
  `--out`. Output with `--headless` matches output without it.
- `reload` runs two consoles, periodically saves state from one, advances the other (toggling
  `--headless`), loads the saved state into it, and fails if any following frame differs.
- `info` prints the ELF entry point, flags and validated `PT_LOAD` segments.

Two builds can be compared with `forge`'s `tools/builds.py` (`compare`, `reload`, `times`, `sweep`)
using `run`, `verify`, `core` and `reload`.

### Comparing `ps2-bios` against an owner's dump (`--features firmware`)

To grow `ps2-bios` against an owner's own local 4 MB BIOS dump at the boundary without ever
reading or disassembling it ([the BIOS](hw/bios.md),
[the harness's firmware guide](https://github.com/emuforge/harness/blob/main/guides/firmware.md)),
`apps/ps2emu-dev` has an opt-in `firmware` Cargo feature that is **off by default**:

```
cargo run -p ps2emu-dev --features firmware -- compare GAME.elf --firmware PATH [--frames N] [--detail N] [--only HEX]
```

- The `firmware` feature lives strictly on `apps/ps2emu-dev` and is never enabled in the standard
  build, `ps2emu-core`, CI, or any published binary.
- Measured commands (`run`, `verify`, `core`, `reload`) refuse to start when `ps2emu-dev` is built
  with `--features firmware`. Published or measured results never come from this build.
- No dump hash, name, path, or byte is stored in this repository; `--firmware` checks only 4 MB
  size and a readable `ROMDIR` `"RESET"` entry locally.

## The lab (`ps2emu-lab`)

`apps/ps2emu-lab` is not built yet.

## This documentation

It is the Markdown in `docs/`, and emuforge.org makes the pages. The harness says
[how it is written](https://github.com/emuforge/harness/blob/main/guides/documentation.md), and
`forge-docs check .` (part of `tools/check.sh`) validates every page and link.
