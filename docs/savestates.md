# Savestates

How ps2emu saves and restores the console's state with forge's `forge-state`. `ps2emu-core` saves and loads
all 13 sections in order (`Machine::save_all` and `Machine::load_all`), and each part fills in its section as
it is built.

## File format and sections

A state is forge's: `forge_state::pack` puts the emulator's and the game's names and a check for damage in
front of the sections, and `forge_state::unpack` refuses a state that is damaged or another game's. Each
section is a four-letter tag, a version and a length, and then the crate's plain data, little-endian.

| Order | Tag | Version | Crate | Contents |
|---|---|---|---|---|
| 1 | `PS2 ` | 1 | `ps2emu-core` | the EE cycle that the machine has reached, the processor slice length, and active flags for the IOP and VU0/VU1 micro mode |
| 2 | `EE  ` | 1 | `ps2-ee` | its time, PC, delay-slot state, 32 128-bit GPRs, `HI`/`LO`/`HI1`/`LO1`/`SA`, COP0 registers, 48-entry TLB and timer, COP1 registers and FPU state, and visible I-Cache and D-Cache state |
| 3 | `EBUS` | 1 | `ps2-bus` | its time, main RAM, the scratchpad, `INTC_STAT`, `INTC_MASK`, the raised lines, the DMAC's registers, its ten channels' registers and in-flight transfer state, the four timers' registers, and the PAL/NTSC flag |
| 4 | `VU  ` | 1 | `ps2-vu` | VU0's and VU1's time, code memory and data memory |
| 5 | `VIF ` | 1 | `ps2-vif` | VIF0's and VIF1's time and `STAT` |
| 6 | `GIF ` | 1 | `ps2-gif` | its time, `GIF_MODE`, `GIF_STAT`, `GIF_P3CNT`, `GIF_P3TAG`, the waiting and running paths, PATH3's mask |
| 7 | `GS  ` | 1 | `ps2-gs` | its time, its 4 MB memory, its 19 privileged registers |
| 8 | `IPU ` | 1 | `ps2-ipu` | its time, `IPU_CMD`, `IPU_CTRL`, `IPU_BP`, the top of the bit stream |
| 9 | `SIF ` | 1 | `ps2-sif` | its time and its six registers |
| 10 | `IOP ` | 1 | `ps2-iop` | its time, its RAM, `I_STAT`, `I_MASK`, `I_CTRL`, the raised lines, its 13 DMA channels, its DMA control registers, its six timers |
| 11 | `SPU2` | 1 | `ps2-spu2` | its time and its 2 MB sound memory |
| 12 | `CDVD` | 1 | `ps2-cdvd` | its time and its registers |
| 13 | `SIO2` | 1 | `ps2-sio2` | its time, `SEND3`, `CTRL`, `RECV1` to `RECV3` |

The BIOS ROM is not saved, as it never changes; `ps2-bios` keeps nothing outside the processors' RAM.

## Save and load protocol

Each crate saves and loads its section with one function for both directions (`state_section`), so the two
cannot drift apart. A load checks the whole stream (`forge_state::check`) before anything is replaced, so a
state that cannot be used changes nothing. Values that could make the core panic are checked when they are
loaded. Memory cards are files of their own and are never in a state.

## Versioning and compatibility rules

- Each section's layout is pinned by a test in its crate, `the_saved_layout_of_..._is_pinned`, which compares
  forge-state's probe of the section with the layout written in the test.
- **Until the first release,** a section changes at version 1, and its test with it: no state exists yet that
  would have to be read.
- **From the first release on,** a change to a section's layout takes a new version, and the crate still reads
  every older one.
