# The I/O processor

The I/O processor runs the drive, sound, controllers and memory cards, and is also the PlayStation's processor
in PlayStation mode. Crate: `ps2-iop`; its processor core is planned to be `ps1-r3000`, from ps1emu, once that
is moved into forge. **Not built yet.**

## How it runs and talks

- **Its clock** is 36.864 MHz, an eighth of the EE's (ps2tek, "CDVD Reads and Seeks"), and 33.8688 MHz in
  PlayStation mode (ps2tek, "BIOS PlayStation Compatibility"). Its time is counted in EE cycles.
- **It runs in slices,** caught up when the EE touches the SIF or its RAM and at least once a slice; what it
  does to the EE's side is seen at most one slice late ([architecture](../architecture.md#what-runs-late-and-what-can-see-it)).
- **Its map:** RAM, 2 MB at 00000000h; the SIF at 1D000000h; I/O at 1F800000h (64 KB); SPU2 at 1F900000h; the
  BIOS ROM at 1FC00000h, the same 4 MB that the EE sees; the drive from 1F402004h; SIO2 from 1F808200h
  (ps2tek, "Memory Map", "I/O Maps"). The EE sees its RAM at 1C000000h.
- **Its DMA** has 13 channels (`IopChannel`): 0 to 6 from 1F801080h, 7 to 12 from 1F801500h, each with `MADR`,
  `BCR`, `CHCR` and `TADR`, and `DPCR`, `DICR`, `DPCR2`, `DICR2`, `DMACEN` and `DMACINTEN` (ps2tek, "IOP DMA"). The
  parts at its channels meet it through `IopDmaPeer`, in 32-bit words.
- **Its interrupt controller** (`I_STAT` 1F801070h, `I_MASK` 1F801074h, `I_CTRL` 1F801078h) has 26 lines
  (`IopIrq`; ps2tek, "IOP Interrupts").
- **Six timers:** 0 to 2 are 16-bit at 1F801100h on, 3 to 5 are 32-bit at 1F801480h on (ps2tek, "IOP Timers").

## Not known yet

- How long a slice can be: SIF tests in ps2autotests and games will settle it.
- What the lines that ps2tek names with a question mark are.
- How PlayStation mode is entered: ps2tek says a `SIF_CTRL` bit "probably" holds the I/O processor in reset,
  and that it is not known which of two conditions sends it to the PlayStation's start.
