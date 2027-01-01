# Savestates

How ps2emu saves and restores the console's state with forge's `forge-state`. `ps2-core` saves and loads
all 13 sections in order (`Machine::save_all` and `Machine::load_all`), and each part fills in its section as
it is built.

## File format and sections

A state is forge's: `forge_state::pack` puts the emulator's and the game's names and a check for damage in
front of the sections, and `forge_state::unpack` refuses a state that is damaged or another game's. Each
section is a four-letter tag, a version and a length, and then the crate's plain data, little-endian.

| Order | Tag | Version | Crate | Contents |
|---|---|---|---|---|
| 1 | `PS2 ` | 2 | `ps2-core` | the EE cycle that the machine has reached, the processor slice length, active flags for the IOP and VU0/VU1 micro mode, and the DMA streams and GS events that wait between the EE and the graphics thread (version 1 states remain readable) |
| 2 | `EE  ` | 1 | `ps2-ee` | its time, PC, delay-slot state, 32 128-bit GPRs, `HI`/`LO`/`HI1`/`LO1`/`SA`, COP0 registers, 48-entry TLB and timer, COP1 registers and FPU state, and visible I-Cache and D-Cache state |
| 3 | `EBUS` | 4 | `ps2-bus` | its time, main RAM, the scratchpad, `INTC_STAT`, `INTC_MASK`, `int0_assert_at`, the raised lines, the DMAC's registers, its ten channels' registers and in-flight transfer state, the four timers' registers, the PAL/NTSC flag, and the `MCH_RICM`/`MCH_DRD` Direct RDRAM chip state, and the cycle that each timer has counted to (version `1` to `3` states remain readable with defaults) |
| 4 | `VU  ` | 3 | `ps2-vu` | VU0's and VU1's unit ID, time, code and data memory, `vf00..vf31`, `vi00..vi15`, `ACC`, `Q`, `P`, `I`, `R`, `TPC`, `CMSAR0`, `CMSAR1`, MAC/CLIP/Status flags, execution/delay-slot/interlock flags, VU1 status/reset latch, FMAC/FDIV/EFU/XGKICK pipelines, external signals, raised IRQs, slice length, 1-cycle integer branch delay state (`v2`), and FMAC sticky-Status pipeline flags for `FSSET` (`v3`; version `1` and `2` states remain readable with defaults) |
| 5 | `VIF ` | 1 | `ps2-vif` | VIF0's and VIF1's unit ID, time, I/O registers (`STAT` through `C3`), FIFO buffer and cursors, command phase, `UNPACK` streaming state, PATH3 mask, external signals, raised IRQs and pending action queue |
| 6 | `GIF ` | 1 | `ps2-gif` | its time, `GIF_MODE`, `GIF_CTRL`, `GIF_STAT`, `GIF_P3CNT`, `GIF_P3TAG`, `GIF_TAG0..3`, the arbiter, PATH3 mask and DMA flags, transfer direction, active GIFtag parser state, internal `Q`, and the 16-quadword PATH3 FIFO |
| 7 | `GS  ` | 2 | `ps2-gs` | its time, its 4 MB memory, its 19 privileged registers, video standard and vertical blank timing state, pending EE/IOP IRQ lines, general drawing registers, both drawing contexts, transfer state, dual-bank 256-entry CLUT cache (`entries` and `entries_hi`) with `CBP0`/`CBP1`, and vertex queue (version `1` states remain readable with zeroed `entries_hi`) |
| 8 | `IPU ` | 2 | `ps2-ipu` | its time, `IPU_CTRL`, `IPU_BP`, bit offset, internal 2-quadword buffer, input/output 8-quadword FIFOs, active command state, `IQ`/`VQ` tables, `TH0`/`TH1`, macroblock staging buffers, and MPEG DC predictors / streaming `BDEC`/`IDEC` state (version `1` states remain readable with default MPEG state) |
| 9 | `SIF ` | 1 | `ps2-sif` | its time, its six registers, and its three fixed-capacity word FIFOs (`sif0`, `sif1`, `sif2`) |
| 10 | `IOP ` | 2 | `ps2-iop` | its EE and IOP cycles, PS1/PAL mode flags, its `forge-r3000` CPU core, its 2 MB RAM, its 1 KB fast scratchpad (`v2`), `I_STAT`, `I_MASK`, `I_CTRL`, the raised lines, its 13 DMA channels with in-flight transfer state, its DMA control registers and IRQ edge latch, and its six timers with fractional phase (version `1` states remain readable with zeroed scratchpad) |
| 11 | `SPU2` | 5 | `ps2-spu2` | its time, its 2 MB sound memory, both cores' 24-voice register/BRR ADPCM/ADSR/pitch state, control and AutoDMA registers/cursors, `PMON`/`NON`/`ESA` (`v4`), per-core effect/reverb and global SPDIF register readback storage (`v5`), global and per-core volume/mixer registers (`MVOL`, `EVOL`, `AVOL`, `BVOL`) and live swept volume state (`MVOLX`, per-voice `VOLXL`/`VOLXR`), PS1 mode flag, sample counter, raised IRQs, and output sample ring buffer (version `1` to `4` states remain readable with defaults) |
| 12 | `CDVD` | 1 | `ps2-cdvd` | its time, N/S command registers and parameter/result FIFOs, drive/sticky status, disc metadata, NVRAM config buffer, RTC clock state, active seek/read phase, sector/TOC buffers, and raised IRQs (external disc image excluded) |
| 13 | `SIO2` | 2 | `ps2-sio2` | its time, `SEND3`, `SEND1`/`SEND2`, `CTRL`, `RECV1` to `RECV3`, `ISTAT`, raised IRQs, 8,192-byte input/output FIFOs, transfer timing and active `SIO2in` DMA state, and attached pad/memory-card/multitap protocol state (8 MB memory card flash bytes excluded; version `1` states with 2,048-byte FIFOs remain readable) |

The BIOS ROM is not saved, as it never changes; `ps2-bios` keeps nothing outside the processors' RAM.

## Save and load protocol

Each crate saves and loads its section with one function for both directions (`state_section`), so the two
cannot drift apart. The GS's memory in a state is complete whichever renderer is on: before a save, the
Vulkan renderer writes the color and Z that only the GPU holds to a copy of it, and the running GS is left as it was.
A state from one renderer loads into the other. At a higher render scale a state holds the 1x picture, and with 32-bit
Z the Vulkan renderer keeps only the upper 24 significant bits. A load checks the whole stream (`forge_state::check`) before anything is replaced, so a
state that cannot be used changes nothing. Values that could make the core panic are checked when they are
loaded. Memory cards are files of their own and are never in a state.

## Versioning and compatibility rules

- Each section's layout is pinned by a test in its crate, `the_saved_layout_of_..._is_pinned`, which compares
  forge-state's probe of the section with the layout written in the test.
- Every change to a section's layout takes a new version, and the crate still reads every older
  published version with defaults for newly added fields.
