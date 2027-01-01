# The I/O processor

The I/O processor runs the drive, sound, controllers and memory cards, and is also the PlayStation's processor
in PlayStation mode. Crate: `ps2-iop`, built on `forge-r3000` (moved from `ps1emu`'s `ps1-r3000` into forge).

## How it runs and talks

- **Its processor** is `forge-r3000`'s MIPS R3000A interpreter, COP0, and 4 KiB instruction cache, plus `ps2-iop-jit`
  (x86_64 and AArch64 recompilers; MMIO poll fast-forward keys on both physical address and load instruction PC
  `(phys, insn_pc)` so straight-line repeated status reads cannot false-trigger fast-forward). External
  devices (SIF, CDVD, SPU2, SIO2, and the shared 4 MB BIOS ROM) attach through `IopPeripherals` so `ps2-iop`
  depends only on `ps2-types`, `forge-r3000`, and `forge-state`.
- **Its clock** is 36.864 MHz, an eighth of the EE's (`Domain::IOP`; ps2tek, "CDVD Reads and Seeks"), and
  33.8688 MHz in PlayStation mode (`Domain::IOP_PS1`; ps2tek, "BIOS PlayStation Compatibility"). Its time is
  counted in EE cycles.
- **It runs in slices,** caught up when the EE touches the SIF or its RAM (`IopRamDevice`) and at least once
  per slice (`DEFAULT_SLICE_EE_CYCLES = 32_768`, with external hardware IRQs waking the IOP at the next IOP
  cycle); what it does to the EE's side is seen at most one slice late
  ([architecture](../architecture.md#what-runs-late-and-what-can-see-it)).
- **Its map:** RAM, 2 MB at 00000000h; the SIF at 1D000000h; 1 KB fast scratchpad at 1F800000h..=1F8003FFh
  (accessible via KUSEG, KSEG0, and KSEG1; observed used by retail IOP modules such as *Jak II*'s `OVERLORD.IRX`
  and *Tekken 5*); I/O registers in 1F800400h..1F810000h; SPU2 at 1F900000h; the BIOS ROM at 1FC00000h, the same
  4 MB that the EE sees; the drive from 1F402004h; SIO2 from 1F808200h (ps2tek, "Memory Map", "I/O Maps"). The EE
  sees its RAM at 1C000000h through `IopRamDevice`. Savestate section `IOP ` is v2 (`v1` loads cleanly with zeroed
  scratchpad).
- **Its DMA** has 13 channels (`IopChannel`): 0 to 6 from 1F801080h, 7 to 12 from 1F801500h, each with `MADR`,
  `BCR`, `CHCR` and `TADR`, plus `DPCR` (PS2 reset 07777777h, PS1 reset 07654321h), `DICR`, `DPCR2`, `DICR2`,
  `DMACEN` and `DMACINTEN` (ps2tek, "IOP DMA"). Supports Burst (mode 0), Slice (mode 1, hanging if `CHCR.8` is
  set without `CHCR.30`), Linked-list (mode 2), Chain (mode 3, or mode 1 with both `CHCR.8` and `CHCR.30` set as
  used by `SIF1` `0x41000300`; on `SIF0` and `SIF1`, `CHCR.8` tags and payloads align to 4-word quadwords to match
  EE DMAC channels 5 and 6), internal channel 6 OTC, priority arbitration (lowest priority number, tie broken by
  highest channel number), bus error (`DICR.15` outside 2 MB RAM), and `DICR2` IQE tag interrupts (bits 4, 9, and
  10 for channels 4, 9, and 10) independent of the channel interrupt mask; `DICR.31` raises `IopIrq::Dma` on its
  0-to-1 rising edge when `DMACINTEN.0` and `DICR.23` are set and `DMACINTEN.1` is clear. External peers connect
  through `IopDmaPeer` via `IopPeripherals`, in 32-bit words.
- **Its interrupt controller** (`I_STAT` 1F801070h write-0-to-clear, `I_MASK` 1F801074h, `I_CTRL` 1F801078h
  read-clears-bit-0) has 26 lines (`IopIrq`; ps2tek, "IOP Interrupts"). When `I_CTRL && (I_STAT & I_MASK)` is
  true, `forge-r3000`'s `Bus::irq_pending` asserts `COP0.Cause.IP2` (bit 10).
- **Six timers:** 0 to 2 are 16-bit at 1F801100h on (`IopIrq::Timer0..2`), 3 to 5 are 32-bit at 1F801480h on
  (`IopIrq::Timer3..5`; ps2tek, "IOP Timers"). Prescalers (`/8` on Timer 2 bit 9; `/1`, `/8`, `/16`, `/256` on
  Timers 4 and 5 bits 13..14) and external clocks (13.5 MHz pixel clock on Timer 0, HBLANK on Timers 1 and 3)
  use exact rational ratios to the IOP clock with O(1) lazy catch-up and early-never-late `next_event`.

## Not known yet

- **Slice length** (`DEFAULT_SLICE_EE_CYCLES = 32_768` EE cycles): SIF and IOP tests in ps2autotests
  and games continue to refine it.
- **Exact `COP0.PRId` revision in PS2 mode** (`IOP_PRID_PS2 = 0x0000_0010` is a guess): ps2tek places it in
  `0x0F..0x59` ("BIOS Boot Process", "BIOS PlayStation Compatibility"); reading `COP0.PRId` on hardware would
  settle it.
- **`COP0.Cause` interrupt bit:** ps2tek "IOP Interrupts" writes `COP0.Cause:8` (the same discrepancy as its EE
  INTC chapter), while MIPS I / R3000A uses `IP2` (bit 10) for hardware INT0; a test reading `COP0.Cause` on an
  IOP interrupt would settle it.
- **DMA per-word timing** (`dma::CYCLES_PER_WORD = 1` IOP cycle is a guess), **reset values of `DPCR2`,
  `DMACEN`, and `DMACINTEN`** (ps2tek gives `DPCR`'s only; `DPCR2 = 0`, `DMACEN = 1`, `DMACINTEN = 1` are
  guesses), and **how `DICR.15` (bus error) is cleared** (implemented as write-1-to-clear like bits 24..30):
  hardware tests would settle each.
- **EE access cost to IOP RAM** (`EE_IOP_RAM_COST = 0` is a guess) and **whether IOP RAM mirrors above 2 MB:**
  hardware tests would settle them.
- **Timer gate modes (`mode` bits 0..2) on PS2:** ps2tek names the bits without detailing PS2 gate sources; a
  hardware timer test would settle them.
- **What the `I_STAT` lines that ps2tek names with a question mark are** (`Bit12`, `Bit18..21`, `Bit23`,
  `Bit25`).
- **How PlayStation mode is entered:** ps2tek says `SIF_CTRL` bit 19 "probably" holds the I/O processor in
  reset, and that it is not known whether `COP0.PRId < 0x0F`, `1F801570h` bit 3, or both send reset to the
  PlayStation's start.
