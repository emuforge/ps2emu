# SPU2

The sound processor: two cores of 24 voices each, Core 1 `400h` after Core 0 from `1F900000h` (ps2tek,
"I/O Maps"), and 2 MB of sound memory (ps2tek, "Memory Map"). Crate: `ps2-spu2`.

## Implemented

- **Registers (`1F900000h`-`1F9007CFh`, `Device`):** per-core voice register arrays (`+0x000..0x180`), `PMON` (`+0x180`),
  `NON` (`+0x184`), `VMIXL`/`VMIXEL`/`VMIXR`/`VMIXER` (`+0x188..0x196`), `MMIX` (`+0x198`), `ATTR` (`+0x19A`),
  `IRQA` H/L (`+0x19C`), `KON` (`+0x1A0`), `KOFF` (`+0x1A4`), `TSA` H/L (`+0x1A8`), internal transfer FIFO `DATA`
  (`+0x1AC`), `SPU_ADMA_CTRL` (`+0x1B0`), per-voice start/loop/next H/L addresses (`+0x1C0..0x2E0`), `ESA` H/L
  (`+0x2E0`), per-core effect/reverb parameter storage including `EEA` (`+0x2E4..=0x33C`), `ENDX` (`+0x340`,
  write-any-value clears the core's end flags), `STATX` (`+0x344`), repeated for Core 1 at `+0x400`, plus Core 0 and
  Core 1 master/effect/external/AutoDMA volume registers (`MVOL`, `EVOL`, `AVOL`, `BVOL`, `MVOLX` at
  `1F900760h`-`1F900772h` and `1F900788h`-`1F90079Ah`), per-core effect coefficient readback storage
  (`1F900774h`-`1F900786h` and `1F90079Ch`-`1F9007AEh`), and global SPDIF/control readback storage
  (`1F9007C0h`-`1F9007CEh`) observed read/written by retail `LIBSD`.
- **2 MB sound memory, normal DMA, `STATX`, & `IRQA`:** manual FIFO (`DATA`), normal IOP DMA channels 4 and 7
  (`CoreDma`, `IopDmaPeer`), AutoDMA reads, and voice BRR block fetches (all 8 halfwords of each 16-byte block) read or
  write 16-bit halfwords modulo `0x10_0000` halfwords, raising `IopIrq::Spu2` when a core's `ATTR` bit 6 (`IRQ_ENABLE`,
  `0x0040`, observed toggled between `0xC080` and `0xC0C0` on retail *Klonoa 2*) is set and `IRQA` matches an accessed
  halfword address. `STATX` (`+0x344`) mirrors `ATTR` bits `0..=5`, clears bit 7 (`DMA_READY`) when normal DMA
  write/read mode (`ATTR[5:4] == 2` or `3`) is armed, and sets bit 7 while clearing bit 10 (`DMA_BUSY`) on
  `CoreDma::end` (observed on retail `LIBSD.IRX` ch 4 completion handlers).
- **AutoDMA (`MEMIN`) streaming:** double-buffered 1,024-byte signed 16-bit stereo PCM blocks (512 bytes left,
  512 bytes right) and partial blocks into `2000h-23FFh` (Core 0) and `2400h-27FFh` (Core 1), mutually exclusive
  with normal DMA on the same core, mixed at 48 kHz (`SAMPLE_DOMAIN`, 6,144 EE cycles/sample) or 44.1 kHz
  (`SAMPLE_DOMAIN_PS1`, 327,680 / 49 EE cycles/sample) into a fixed-size stereo output ring buffer with zero
  runtime allocation.
- **48-voice BRR ADPCM, ADSR, volume sweeps, & hardware mixing:** 24 voices per core with Sony BRR ADPCM decoding
  (loading `NAX` from `LSA` on both looping and one-shot `LOOP_END`), 4.12 fixed-point pitch interpolation, ADSR
  envelopes, per-voice and master linear/exponential volume sweeps (`VOLXL`/`VOLXR`/`MVOLXL`/`MVOLXR`),
  `VMIXL`/`VMIXR` and `MMIX` dry routing (`SINL`/`SINR`, `MINL`/`MINR`, `MSNDL`/`MSNDR`), `BVOL` AutoDMA scaling,
  Core 0-to-Core 1 `C1_AVOL` routing, and `ATTR` enable/unmute (`bits 15..14`) output gating (voices and AutoDMA
  continue advancing while muted).
- **Timing & savestates:** implements `Timed` (`next_event` wakes on AutoDMA buffer flips and, when `ATTR` bit 6
  `IRQ_ENABLE` is set, on active-voice BRR block fetches and `MEMIN` `IRQA` hits, tested with `lazy_matches_stepped`)
  and savestate section `SPU2` v5 (with `v1`..=`v4` load compatibility and pinned layout test).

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
- **Effect/reverb DSP and SPDIF bitfields:** `+0x2E4..=0x33C`, `0x774..=0x786`, `0x79C..=0x7AE`, and
  `0x7C0..=0x7CE` are stored for register readback based on retail software accesses, but their exact hardware bitfield
  definitions and reverb processing pipeline are not known.
- **AutoDMA reads (`SPU_ADMA_CTRL` bit 2):** ps2tek explicitly states it is unknown how ADMA reads work.
- **Partial AutoDMA block L/R split (`< 1,024` bytes):** ps2tek notes partial AutoDMA blocks exist without specifying
  their exact L/R channel split.
- **44.1 kHz PS1-mode switch:** ps2tek does not say which hardware register bit switches between 48 kHz and 44.1 kHz.
- **Bus access costs** in EE cycles.
