# The IPU

The image processing unit decodes MPEG pictures and performs color-space / pixel-packing conversions for
the Emotion Engine. Crate: `ps2-ipu`.

## Implemented

- **Registers (`10002000h`–`10002030h`, `Device` on `IoBlock::Ipu`):**
  - `IPU_CMD` (`10002000h`, 64-bit R / 32-bit W): command dispatch (clearing `ECD` and `SCD`), `FDEC`/`VDEC`
    result, `BUSY` bit 63, and the pre-command quirk where `IPU_CMD` exposes the first 32 bits of the input
    bitstream before any command is sent (ps2tek).
  - `IPU_CTRL` (`10002010h`, 32-bit R/W): live `IFC`/`OFC` counts, `CBP`, `ECD`, `SCD`, `IDP`, `AS`, `IVF`,
    `QST`, `MP1`, `PCT`, `BUSY`, and `RST` (which raises `EeIrq::Ipu` when a command is executing).
  - `IPU_BP` (`10002020h`, 32-bit R): `BP` (0–127), `IFC` (0–8), `FP` (0–2).
  - `IPU_TOP` (`10002030h`, 64-bit R): next 32 bits of the bitstream, with bit 63 set when fewer than 32 bits
    are available.
- **FIFOs & DMA (`IoBlock::IpuFifo`, `DmaPeer`):** fixed 8-quadword input FIFO (`IPU_TO`, EE DMA ch 4,
  `10007010h`), 2-quadword internal bitstream buffer (`FP`), and 8-quadword output FIFO (`IPU_FROM`, EE DMA ch 3,
  `10007000h`), with zero runtime heap allocation.
- **Commands:**
  - `00h BCLR`: clear input FIFO and set `BP`.
  - `04h FDEC`: skip `FB` bits, peek next 32 bits, detect `0x000001` start code (`SCD`).
  - `05h SETIQ`: load 64-byte intra or non-intra quantization table.
  - `06h SETVQ`: load 16-entry RGB555 VQ/CLUT table (note: ps2tek mislabels `06h` as `SETIQ` with no option bits).
  - `07h CSC`: stream `MBC` YCbCr 4:2:0 macroblocks to RGB32 or RGB16 using ITU-R Rec. BT.601 conversion.
  - `08h PACK`: stream `MBC` RGB32 macroblocks to `INDX4` (nearest `vq_clut` entry) or `RGB16`.
  - `09h SETTH`: set transparent (`TH0`) and translucent (`TH1`) alpha thresholds.
  - `01h IDEC`, `02h BDEC`, `03h VDEC`: parse all option bits, skip `FB` bits, and set `ECD`; full
    ITU-T Rec. H.262 MPEG-1/MPEG-2 macroblock decoding is not implemented yet.
- **Timing & savestates:** implements `Timed` (`next_event` / `catch_up`, tested with `lazy_matches_stepped`) and
  savestate section `IPU ` v1 with pinned layout test.

## Sources

| Fact | Source |
|---|---|
| Register offsets, `IPU_CMD` quirk, `IPU_CTRL`/`IPU_BP`/`IPU_TOP` bitfields, `RST` IRQ, FIFO addresses, command opcodes `00h`–`09h` and option bitfields | ps2tek, "I/O Maps", "IPU I/O Registers", "IPU Commands" |
| YCbCr-to-RGB color conversion formula (for `CSC`) | ITU-R Rec. BT.601 (public ITU-R standard; listed in `ATTRIBUTION.md`) |
| MPEG-2 bitstream framing and future `IDEC`/`BDEC`/`VDEC` decode tables | ITU-T Rec. H.262 / ISO/IEC 13818-2 (public standard; listed in `ATTRIBUTION.md`) |

## Not known yet

- **MPEG-1/MPEG-2 decode tables (`IDEC`, `BDEC`, `VDEC`):** VLC tables, zigzag/alternate scan matrices,
  linear/nonlinear quantizer scales, and IDCT (from ITU-T Rec. H.262, listed in `ATTRIBUTION.md`) are not
  implemented yet.
- **Sub-32-bit register writes:** `write8`/`write16` perform byte/halfword RMW on `IPU_CTRL` and ignore `IPU_CMD`
  (ps2tek specifies 32-bit writes for `IPU_CMD`).
- **Command timings (`STEP_COST_PLACEHOLDER`):** ps2tek does not document how many EE cycles each command takes;
  ps2autotests or hardware timing tests will settle them.
- **Exact `CSC` fixed-point rounding, `DTE` 4×4 dither matrix, and bitstream quadword byte order:** to be verified
  against ps2autotests IPU tests.
