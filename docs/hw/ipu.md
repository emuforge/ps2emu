# The IPU

The image processing unit decodes MPEG-1 and MPEG-2 video bitstreams and performs color-space and
pixel-packing conversions for the Emotion Engine. Crate: `ps2-ipu`.

## Implemented

- **Registers (`10002000h`-`10002030h`, `Device` on `IoBlock::Ipu`):**
  - `IPU_CMD` (`10002000h`, 64-bit R / 32-bit W): command dispatch (clearing `ECD` and `SCD`), `FDEC`/`VDEC`
    result, `BUSY` bit 63, and the pre-command quirk where `IPU_CMD` exposes the first 32 bits of the input
    bitstream before any command is sent (ps2tek).
  - `IPU_CTRL` (`10002010h`, 32-bit R/W): live `IFC`/`OFC` counts, `CBP`, `ECD`, `SCD`, `IDP`, `AS`, `IVF`,
    `QST`, `MP1`, `PCT`, `BUSY`, and `RST` (which raises `EeIrq::Ipu` when a command is executing).
  - `IPU_BP` (`10002020h`, 32-bit R): `BP` (0-127), `IFC` (0-8), `FP` (0-2).
  - `IPU_TOP` (`10002030h`, 64-bit R): next 32 bits of the bitstream (left-aligned with whatever available bits
    remain when fewer than 32 are buffered), with bit 63 (`BUSY`) set when a command is executing or fewer than
    32 bits are available.
- **FIFOs & DMA (`IoBlock::IpuFifo`, `DmaPeer`):** fixed 8-quadword input FIFO (`IPU_TO`, EE DMA ch 4,
  `10007010h`), 2-quadword internal bitstream buffer (`FP`), and 8-quadword output FIFO (`IPU_FROM`, EE DMA ch 3,
  `10007000h`), with zero runtime heap allocation.
- **MPEG-1/MPEG-2 decode tables and IDCT (`tables.rs`, `idct.rs`):**
  - Normative ITU-T Rec. H.262 (ISO/IEC 13818-2) Annex B VLC tables: `MBAI` (B.1), `MBType` for I/P/B/D
    pictures (B.2-B.4), `CBP` (B.9), `MotionCode` (B.10), `DMVector` (B.11), `dct_dc_size` luma/chroma
    (B.12-B.13), and full DCT run-level tables zero and one (B.14 and B.15).
  - Zigzag (`AS=0`) and alternate (`AS=1`) scan matrices, linear (`QST=0`) and non-linear (`QST=1`) quantizer
    scales, default intra and non-intra quantization matrices, MPEG-2 mismatch control, and MPEG-1 oddification
    and escape coding.
  - Deterministic 32-bit fixed-point separable Chen-Wang 8x8 2D IDCT (IEEE 1180 tolerance, max error <= 1 vs
    `f64` reference, `#![forbid(unsafe_code)]`, zero heap allocation).
- **Commands:**
  - `00h BCLR`: clear input FIFO and set `BP`.
  - `01h IDEC`: streaming intra slice decode (`MBAI`, `MBType` with optional per-MB `QSC`, optional `DTD`
    frame/field DCT type, 6 intra blocks, ITU-R BT.601 CSC with `OFM` RGB32/RGB16 and `SGN` signed offset)
    until a 23-zero-bit start code prefix sets `SCD`.
  - `02h BDEC`: streaming intra (`MBI=1`, `DCR`, `IDP`) and non-intra (`MBI=0`, `VLC_CBP` updating
    `IPU_CTRL.CBP`) macroblock decode outputting 768 bytes (48 quadwords) of `i16` samples (16x16 Y with `DT`
    frame/field layout, 8x8 Cb, 8x8 Cr), clamped to `[0, 255]` (intra) or `[-256, 255]` (non-intra).
  - `03h VDEC`: skip `FB` bits, decode one VLC symbol from `TBL` (`0=MBAI`, `1=MBType` selected by `PCT`,
    `2=MotionCode`, `3=DMVector`), advance `BP` by the codeword length, and store
    `(bit_len << 16) | (val as u16)` in `IPU_CMD[31:0]` (or set `ECD` on invalid code/table).
  - `04h FDEC`: skip `FB` bits, peek next 32 bits, detect `0x000001` start code (`SCD`).
  - `05h SETIQ`: load 64-byte intra or non-intra quantization table (in zigzag order).
  - `06h SETVQ`: load 16-entry RGB555 VQ/CLUT table (note: ps2tek mislabels `06h` as `SETIQ` with no option bits).
  - `07h CSC`: stream `MBC` YCbCr 4:2:0 macroblocks to RGB32 or RGB16 using ITU-R Rec. BT.601 conversion.
  - `08h PACK`: stream `MBC` RGB32 macroblocks to `INDX4` (nearest `vq_clut` entry) or `RGB16`.
  - `09h SETTH`: set transparent (`TH0`) and translucent (`TH1`) alpha thresholds.
- **Timing & savestates:** implements `Timed` (`next_event` / `catch_up`, tested with `lazy_matches_stepped`) and
  savestate section `IPU ` v2 (with backward-compatible v1 loading and pinned v2 layout test).

## Sources

| Fact | Source |
|---|---|
| Register offsets, `IPU_CMD` quirk, `IPU_CTRL`/`IPU_BP`/`IPU_TOP` bitfields, `RST` IRQ, FIFO addresses, command opcodes `00h`-`09h` and option bitfields | ps2tek, "I/O Maps", "IPU I/O Registers", "IPU Commands" |
| YCbCr-to-RGB color conversion formula (for `CSC` and `IDEC`) | ITU-R Rec. BT.601 (public ITU-R standard; listed in `ATTRIBUTION.md`) |
| MPEG-1/MPEG-2 VLC tables, scan matrices, quantizer scales, dequantization, mismatch control, and 8x8 IDCT (`IDEC`/`BDEC`/`VDEC`) | ITU-T Rec. H.262 / ISO/IEC 13818-2 (public standard; listed in `ATTRIBUTION.md`) |

## Not known yet

- **Sub-32-bit register writes:** `write8`/`write16` perform byte/halfword RMW on `IPU_CTRL` and ignore `IPU_CMD`
  (ps2tek specifies 32-bit writes for `IPU_CMD`).
- **Command timings (`STEP_COST_PLACEHOLDER`):** ps2tek does not document how many EE cycles each command takes;
  ps2autotests or hardware timing tests will settle them.
- **Exact `CSC` fixed-point rounding, `DTE` 4x4 dither matrix, and bitstream quadword byte order:** to be verified
  against ps2autotests IPU tests.
