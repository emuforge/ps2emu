# SPU2

The sound processor: two cores of 24 voices each, the second core 400h after the first from 1F900000h (ps2tek,
"I/O Maps"), and 2 MB of sound memory (ps2tek, "Memory Map"). Crate: `ps2-spu2`. **Not built yet.**

It makes 48 kHz samples, 44.1 kHz in PlayStation mode (ps2tek, "BIOS PlayStation Compatibility"): one per 6144 EE
cycles, or 49 per 327,680 (`SAMPLE_DOMAIN`). It moves data with the I/O processor's DMA channels 4 and 7
(`IopDmaPeer`) and raises its SPU2 line.

## Not known yet

- What sets the 44.1 kHz rate in PlayStation mode, which ps2tek does not say.
- The voices' registers and how a voice makes its sound: the SPU2 ticket will list what documents and tests it
  rests on.
