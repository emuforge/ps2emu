# SPU2

The sound processor: two cores of 24 voices each, Core 1 `400h` after Core 0 from `1F900000h` (ps2tek,
"I/O Maps"), and 2 MB of sound memory (ps2tek, "Memory Map"). Crate: `ps2-spu2`.

## Implemented

- **Registers (`1F900000h`–`1F90076Bh`, `Device`):** per-core voice register arrays (`+0x000..0x180`), `KON`
  (`+0x190`), `KOFF` (`+0x194`), `ATTR` (`+0x19A`), `IRQA` H/L (`+0x19C`), `TSA` H/L (`+0x1A8`), internal
  transfer FIFO `DATA` (`+0x1AC`), `SPU_ADMA_CTRL` (`+0x1B0`), per-voice start/loop/next H/L addresses
  (`+0x1C0..0x2E0`), `ENDX` (`+0x340`), `STATX` (`+0x344`), repeated for Core 1 at `+0x400`, plus global
  volume registers `MVOL_L/R`, `EVOL_L/R`, `AVOL_L/R` (`1F900760h`–`1F90076Ah`).
- **2 MB sound memory, normal DMA, `STATX`, & `IRQA`:** manual FIFO (`DATA`) and normal IOP DMA channels 4 and 7
  (`CoreDma`, `IopDmaPeer`) read/write 16-bit halfwords at `TSA` modulo `0x10_0000` halfwords, raising
  `IopIrq::Spu2` when `IRQA` matches an accessed halfword address. `STATX` (`+0x344`) mirrors `ATTR` bits `0..=5`,
  clears bit 7 (`DMA_READY`) when normal DMA write/read mode (`ATTR[5:4] == 2` or `3`) is armed, and sets bit 7
  while clearing bit 10 (`DMA_BUSY`) on `CoreDma::end` (observed on retail `LIBSD.IRX` ch 4 completion handlers).
- **AutoDMA (`MEMIN`) streaming:** double-buffered 1,024-byte signed 16-bit stereo PCM blocks (512 bytes left,
  512 bytes right) and partial blocks into `2000h–23FFh` (Core 0) and `2400h–27FFh` (Core 1), mutually exclusive
  with normal DMA on the same core, mixed at 48 kHz (`SAMPLE_DOMAIN`, 6,144 EE cycles/sample) or 44.1 kHz
  (`SAMPLE_DOMAIN_PS1`, 327,680 / 49 EE cycles/sample) into a fixed-size stereo output ring buffer with zero
  runtime allocation.
- **Timing & savestates:** implements `Timed` (`next_event` / `catch_up`, tested with `lazy_matches_stepped`) and
  savestate section `SPU2` v1 with pinned layout test.

## Sources

| Fact | Source |
|---|---|
| Base address `1F900000h`, Core 1 stride `400h`, 24 voices/core, register offsets, 2 MB sound RAM | ps2tek, "Memory Map", "I/O Maps" |
| `SPU_ADMA_CTRL` bits, `MEMIN` double-buffer halfword ranges (`2000h–27FFh`), 1,024-byte L/R block layout, partial blocks, mutual exclusion with normal DMA | ps2tek, "SPU2 AutoDMA" |
| 48 kHz PS2 sample rate (`6144` EE cycles/sample), 44.1 kHz PS1 mode (`327,680 / 49`) | ps2tek, "BIOS PlayStation Compatibility" |

## Not known yet

- **Voice synthesis (ADPCM, ADSR, pitch, interpolation, noise, pitch modulation, reverb) and register bitfields:**
  ps2tek does not document the bitfields inside each voice's 16-byte register block, the order of start/loop/next
  inside the 12-byte address block, `ATTR`/`STATX` bits, ADPCM filter coefficients, ADSR rate formulas, or reverb.
  Needs either an approved public SPU/SPU2 specification, ps2autotests SPU2 tests, or an owner decision before
  adding those tables/formulas.
- **AutoDMA reads (`SPU_ADMA_CTRL` bit 2):** ps2tek explicitly states it is unknown how ADMA reads work.
- **Partial AutoDMA block L/R split (`< 1,024` bytes) and `ATTR` IRQ-enable bit:** ps2tek notes partial AutoDMA blocks
  exist without specifying their exact L/R channel split; `check_irqa` temporarily guards on `irqa != 0` until
  `ATTR`'s IRQ-enable bit is settled by an approved document or test.
- **44.1 kHz PS1-mode switch:** ps2tek does not say which hardware register bit switches between 48 kHz and 44.1 kHz.
- **Bus access costs** in EE cycles.
