# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on ps2emu belongs in its compatibility database on emuforge.org, and never here.

## The console

Nothing runs yet. Every part has its crate, with the types it shares with the others and its savestate
section ([architecture](architecture.md)); no part is built.

## The app

Replace this with what the standalone app (`apps/ps2emu`), libretro (`apps/ps2emu-libretro`),
WebAssembly (`apps/ps2emu-wasm`), lab (`apps/ps2emu-lab`), and developer CLI (`apps/ps2emu-dev`) provide.

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing here. Take a row out when a test shows that it is kept.

| | Missing |
|---|---|
| 1 to 9 | everything: nothing runs yet |
| 10 | nothing is missing yet: `ATTRIBUTION.md` names each source as it is used |

## Known gaps and guesses

- **The other processors run in slices:** what the I/O processor or a vector unit in micro mode does to another
  part is seen at most one slice late, and the slice's length is not known yet
  ([architecture](architecture.md#what-runs-late-and-what-can-see-it)).
- Each page in [the hardware](hw/README.md) lists what is not known for its part.
