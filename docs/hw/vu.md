# The vector units

VU0 and VU1, two vector processors at the Emotion Engine's clock (ps2tek, "VU Architecture"). VU0 is also the
EE's COP2, in macro mode, and both run programs of their own in micro mode (ps2tek, "EE Architecture",
"Vector Unit (VU)"). Crate: `ps2-vu`. **Not built yet.**

## How they run and talk

- Their memories are on the EE's bus: VU0's code and data at 11000000h and 11004000h, 4 KB each; VU1's at
  11008000h and 1100C000h, 16 KB each (ps2tek, "Memory Map").
- [The VIFs](vif.md) fill their memories and start their programs.
- VU1 sends to the GIF's PATH1 with `XGKICK`, which only VU1 has (ps2tek, "VU Architecture").
- In micro mode a unit is a processor of its own: the core runs it in slices, and what it does to another part
  is seen at most one slice late ([architecture](../architecture.md#what-runs-late-and-what-can-see-it)).
- They raise the EE's VU0, VU1 and VU0 watchdog lines.

## Not known yet

- How long a slice can be before a game sees the difference: VU tests in ps2autotests and games will settle it.
- The units' instruction timing and their floating-point results outside IEEE 754's range; the VU ticket lists
  the documents for them.
