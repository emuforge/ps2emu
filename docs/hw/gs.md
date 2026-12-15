# The Graphics Synthesizer

The GS draws into its own 4 MB of memory and shows a picture from it through its display controller
(ps2tek, "Memory Map"). Crate: `ps2-gs`. **Not built yet.**

## How it talks

- **The GIF gives it register writes and image data** (`GsInput`), never bus writes; image data can also go
  back the other way (`BUSDIR`).
- **Its privileged registers are on the EE's bus,** 64 bits each, as offsets from 12000000h: `PMODE` 00h,
  `SMODE1` 10h, `SMODE2` 20h, `SRFSH` 30h, `SYNCH1` 40h, `SYNCH2` 50h, `SYNCV` 60h, `DISPFB1` 70h, `DISPLAY1` 80h,
  `DISPFB2` 90h, `DISPLAY2` A0h, `EXTBUF` B0h, `EXTDATA` C0h, `EXTWRITE` D0h, `BGCOLOR` E0h, `CSR` 1000h, `IMR`
  1010h, `BUSDIR` 1040h and `SIGLBLID` 1080h (ps2tek, "I/O Maps").
- It raises the EE's GS line (ps2tek, "EE Interrupt Controller (INTC)").
- **The video timing** is the display controller's: in NTSC a frame has 262 lines, 240 out of vertical blank
  and 22 in it; in PAL 312, 286 and 26; a line is 9370 bus cycles in NTSC and 9436 in PAL (ps2tek, "EE
  Timers"). The start and the end of vertical blank raise lines on both processors.

## Not known yet

- The GS's own clock: ps2tek gives only a fill rate.
- The bit layouts of `CSR` and `IMR`, and which events (`SIGNAL`, `FINISH`, `LABEL`) raise the GS line:
  ps2tek lists the registers without them. ps2autotests and test programs that set each would settle it.
- How pixels are drawn, which the GS ticket will write from documented rules, with a test for each.
