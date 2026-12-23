//! Normative ITU-T Rec. H.262 (ISO/IEC 13818-2) Annex B VLC tables, scan orders,
//! and quantizer scale tables used by the PS2 IPU (`VDEC`, `BDEC`, `IDEC`).

/// Zigzag scan order (`IPU_CTRL.AS = 0`; ITU-T Rec. H.262 Figure 7-2).
/// Maps scan index `0..64` -> raster `[row * 8 + col]`.
#[rustfmt::skip]
pub const SCAN_ZIGZAG: [u8; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Inverse zigzag map: raster index `0..64` -> zigzag scan index `0..64`.
/// Used to look up `iq_intra` / `iq_non_intra` (always stored in zigzag order per H.262 6.3.7)
/// when decoding a block using Alternate scan (`AS = 1`).
pub const ZIGZAG_INV: [u8; 64] = {
    let mut inv = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        inv[SCAN_ZIGZAG[i] as usize] = i as u8;
        i += 1;
    }
    inv
};

/// Alternate scan order (`IPU_CTRL.AS = 1`; ITU-T Rec. H.262 Figure 7-3).
/// Maps scan index `0..64` -> raster `[row * 8 + col]`.
#[rustfmt::skip]
pub const SCAN_ALTERNATE: [u8; 64] = [
     0,  8, 16, 24,  1,  9,  2, 10,
    17, 25, 32, 40, 48, 56, 57, 49,
    41, 33, 26, 18,  3, 11,  4, 12,
    19, 27, 34, 42, 50, 58, 35, 43,
    51, 59, 20, 28,  5, 13,  6, 14,
    21, 29, 36, 44, 52, 60, 37, 45,
    53, 61, 22, 30,  7, 15, 23, 31,
    38, 46, 54, 62, 39, 47, 55, 63,
];

/// Non-linear quantizer scale table (`IPU_CTRL.QST = 1`; ITU-T Rec. H.262 Table 7-6).
pub const QSCALE_NONLINEAR: [i32; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64,
    72, 80, 88, 96, 104, 112,
];

/// Default intra quantization matrix in zigzag scan order (ITU-T Rec. H.262 Table 7-3).
#[rustfmt::skip]
pub const DEFAULT_IQ_INTRA: [u8; 64] = [
     8, 16, 16, 19, 16, 19, 22, 22,
    22, 22, 22, 22, 26, 24, 26, 27,
    27, 27, 26, 26, 26, 26, 27, 27,
    27, 29, 29, 29, 34, 34, 34, 29,
    29, 29, 27, 27, 29, 29, 32, 32,
    34, 34, 37, 38, 37, 35, 35, 34,
    35, 38, 38, 40, 40, 40, 48, 48,
    46, 46, 56, 56, 58, 69, 69, 83,
];

/// Default non-intra quantization matrix (all 16; ITU-T Rec. H.262 6.3.7).
pub const DEFAULT_IQ_NON_INTRA: [u8; 64] = [16; 64];

/// One VLC entry `(code, len, value)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VlcEntry {
    /// Right-aligned codeword bits (MSB of code is at bit `len - 1`).
    pub code: u16,
    /// Bit length of codeword (`1..=16`).
    pub len: u8,
    /// Decoded symbol value.
    pub val: i16,
}

const fn v(code: u16, len: u8, val: i16) -> VlcEntry {
    VlcEntry { code, len, val }
}

/// Result of matching a VLC code against a left-aligned 32-bit peek buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VlcMatch<T> {
    /// Matched symbol and bit length consumed.
    Hit(T, u8),
    /// Fewer bits available than needed to decide a match; wait for more input.
    NeedMoreBits,
    /// Bit pattern does not match any valid codeword in the table (`ECD`).
    Error,
}

/// Matches a left-aligned 32-bit peek buffer (`avail` valid MSBs) against `table`.
pub fn match_vlc(bits: u32, avail: u32, table: &[VlcEntry]) -> VlcMatch<i16> {
    let mut could_match = false;
    for &e in table {
        let len = u32::from(e.len);
        if avail >= len {
            let shifted = bits >> (32 - len);
            if shifted == u32::from(e.code) {
                return VlcMatch::Hit(e.val, e.len);
            }
        } else if avail > 0 {
            let prefix_bits = bits >> (32 - avail);
            let code_prefix = u32::from(e.code) >> (len - avail);
            if prefix_bits == code_prefix {
                could_match = true;
            }
        } else {
            could_match = true;
        }
    }
    if could_match { VlcMatch::NeedMoreBits } else { VlcMatch::Error }
}

/// ITU-T Rec. H.262 Table B.1: `macroblock_address_increment` (`VDEC TBL=0`).
/// `34` = macroblock stuffing (MPEG-1), `35` = macroblock escape (`+33`).
pub const VLC_MBAI: &[VlcEntry] = &[
    v(0b1, 1, 1),
    v(0b011, 3, 2),
    v(0b010, 3, 3),
    v(0b0011, 4, 4),
    v(0b0010, 4, 5),
    v(0b00011, 5, 6),
    v(0b00010, 5, 7),
    v(0b0000111, 7, 8),
    v(0b0000110, 7, 9),
    v(0b00001011, 8, 10),
    v(0b00001010, 8, 11),
    v(0b00001001, 8, 12),
    v(0b00001000, 8, 13),
    v(0b00000111, 8, 14),
    v(0b00000110, 8, 15),
    v(0b0000010111, 10, 16),
    v(0b0000010110, 10, 17),
    v(0b0000010101, 10, 18),
    v(0b0000010100, 10, 19),
    v(0b0000010011, 10, 20),
    v(0b0000010010, 10, 21),
    v(0b00000100011, 11, 22),
    v(0b00000100010, 11, 23),
    v(0b00000100001, 11, 24),
    v(0b00000100000, 11, 25),
    v(0b00000011111, 11, 26),
    v(0b00000011110, 11, 27),
    v(0b00000011101, 11, 28),
    v(0b00000011100, 11, 29),
    v(0b00000011011, 11, 30),
    v(0b00000011010, 11, 31),
    v(0b00000011001, 11, 32),
    v(0b00000011000, 11, 33),
    v(0b00000001111, 11, 34), // stuffing
    v(0b00000001000, 11, 35), // escape
];

/// ITU-T Rec. H.262 Table B.2: I-picture `macroblock_type` (`VDEC TBL=1, PCT=1`).
/// Bit flags: bit 0 = intra, bit 4 = quant.
pub const VLC_MBTYPE_I: &[VlcEntry] = &[
    v(0b1, 1, 0x01),  // intra
    v(0b01, 2, 0x11), // quant + intra
];

/// ITU-T Rec. H.262 Table B.3: P-picture `macroblock_type` (`VDEC TBL=1, PCT=2`).
/// Bit flags: bit 0 = intra, bit 1 = pattern, bit 2 = bwd, bit 3 = fwd, bit 4 = quant.
pub const VLC_MBTYPE_P: &[VlcEntry] = &[
    v(0b1, 1, 0x0A),      // fwd + pattern
    v(0b01, 2, 0x02),     // pattern
    v(0b001, 3, 0x08),    // fwd
    v(0b00011, 5, 0x01),  // intra
    v(0b00010, 5, 0x1A),  // quant + fwd + pattern
    v(0b00001, 5, 0x12),  // quant + pattern
    v(0b000001, 6, 0x11), // quant + intra
];

/// ITU-T Rec. H.262 Table B.4: B-picture `macroblock_type` (`VDEC TBL=1, PCT=3`).
/// Bit flags: bit 0 = intra, bit 1 = pattern, bit 2 = bwd, bit 3 = fwd, bit 4 = quant.
pub const VLC_MBTYPE_B: &[VlcEntry] = &[
    v(0b10, 2, 0x0C),     // fwd + bwd
    v(0b11, 2, 0x0E),     // fwd + bwd + pattern
    v(0b010, 3, 0x04),    // bwd
    v(0b011, 3, 0x06),    // bwd + pattern
    v(0b0010, 4, 0x08),   // fwd
    v(0b0011, 4, 0x0A),   // fwd + pattern
    v(0b00011, 5, 0x01),  // intra
    v(0b00010, 5, 0x1E),  // quant + fwd + bwd + pattern
    v(0b000011, 6, 0x1A), // quant + fwd + pattern
    v(0b000010, 6, 0x16), // quant + bwd + pattern
    v(0b000001, 6, 0x11), // quant + intra
];

/// MPEG-1 D-picture `macroblock_type` (`VDEC TBL=1, PCT=4`).
pub const VLC_MBTYPE_D: &[VlcEntry] = &[v(0b1, 1, 0x01)];

/// ITU-T Rec. H.262 Table B.10: `motion_code` (`VDEC TBL=2`).
pub const VLC_MOTION_CODE: &[VlcEntry] = &[
    v(0b1, 1, 0),
    v(0b010, 3, 1),
    v(0b011, 3, -1),
    v(0b0010, 4, 2),
    v(0b0011, 4, -2),
    v(0b00010, 5, 3),
    v(0b00011, 5, -3),
    v(0b0000110, 7, 4),
    v(0b0000111, 7, -4),
    v(0b00001010, 8, 5),
    v(0b00001011, 8, -5),
    v(0b00001000, 8, 6),
    v(0b00001001, 8, -6),
    v(0b00000110, 8, 7),
    v(0b00000111, 8, -7),
    v(0b0000010110, 10, 8),
    v(0b0000010111, 10, -8),
    v(0b0000010100, 10, 9),
    v(0b0000010101, 10, -9),
    v(0b0000010010, 10, 10),
    v(0b0000010011, 10, -10),
    v(0b00000100010, 11, 11),
    v(0b00000100011, 11, -11),
    v(0b00000100000, 11, 12),
    v(0b00000100001, 11, -12),
    v(0b00000011110, 11, 13),
    v(0b00000011111, 11, -13),
    v(0b00000011100, 11, 14),
    v(0b00000011101, 11, -14),
    v(0b00000011010, 11, 15),
    v(0b00000011011, 11, -15),
    v(0b00000011000, 11, 16),
    v(0b00000011001, 11, -16),
];

/// ITU-T Rec. H.262 Table B.11: `dmvector` (`VDEC TBL=3`).
pub const VLC_DMVECTOR: &[VlcEntry] = &[v(0b0, 1, 0), v(0b10, 2, 1), v(0b11, 2, -1)];

/// ITU-T Rec. H.262 Table B.9: `coded_block_pattern` (6-bit CBP `0..=63`).
pub const VLC_CBP: &[VlcEntry] = &[
    v(0b111, 3, 60),
    v(0b1101, 4, 4),
    v(0b1100, 4, 8),
    v(0b1011, 4, 16),
    v(0b1010, 4, 32),
    v(0b10011, 5, 12),
    v(0b10010, 5, 48),
    v(0b10001, 5, 20),
    v(0b10000, 5, 40),
    v(0b01111, 5, 28),
    v(0b01110, 5, 44),
    v(0b01101, 5, 52),
    v(0b01100, 5, 56),
    v(0b01011, 5, 1),
    v(0b01010, 5, 61),
    v(0b01001, 5, 2),
    v(0b01000, 5, 62),
    v(0b001111, 6, 24),
    v(0b001110, 6, 36),
    v(0b001101, 6, 3),
    v(0b001100, 6, 63),
    v(0b0010111, 7, 5),
    v(0b0010110, 7, 9),
    v(0b0010101, 7, 17),
    v(0b0010100, 7, 33),
    v(0b0010011, 7, 6),
    v(0b0010010, 7, 10),
    v(0b0010001, 7, 18),
    v(0b0010000, 7, 34),
    v(0b00011111, 8, 7),
    v(0b00011110, 8, 11),
    v(0b00011101, 8, 19),
    v(0b00011100, 8, 35),
    v(0b00011011, 8, 13),
    v(0b00011010, 8, 49),
    v(0b00011001, 8, 21),
    v(0b00011000, 8, 41),
    v(0b00010111, 8, 14),
    v(0b00010110, 8, 50),
    v(0b00010101, 8, 22),
    v(0b00010100, 8, 42),
    v(0b00010011, 8, 15),
    v(0b00010010, 8, 51),
    v(0b00010001, 8, 23),
    v(0b00010000, 8, 43),
    v(0b00001111, 8, 25),
    v(0b00001110, 8, 37),
    v(0b00001101, 8, 26),
    v(0b00001100, 8, 38),
    v(0b00001011, 8, 29),
    v(0b00001010, 8, 45),
    v(0b00001001, 8, 53),
    v(0b00001000, 8, 57),
    v(0b00000111, 8, 30),
    v(0b00000110, 8, 46),
    v(0b00000101, 8, 54),
    v(0b00000100, 8, 58),
    v(0b000000111, 9, 31),
    v(0b000000110, 9, 47),
    v(0b000000101, 9, 55),
    v(0b000000100, 9, 59),
    v(0b000000011, 9, 27),
    v(0b000000010, 9, 39),
    v(0b000000001, 9, 0),
];

/// ITU-T Rec. H.262 Table B.12: `dct_dc_size_luminance` (`0..=11`).
pub const VLC_DC_SIZE_LUMA: &[VlcEntry] = &[
    v(0b100, 3, 0),
    v(0b00, 2, 1),
    v(0b01, 2, 2),
    v(0b101, 3, 3),
    v(0b110, 3, 4),
    v(0b1110, 4, 5),
    v(0b11110, 5, 6),
    v(0b111110, 6, 7),
    v(0b1111110, 7, 8),
    v(0b11111110, 8, 9),
    v(0b111111110, 9, 10),
    v(0b111111111, 9, 11),
];

/// ITU-T Rec. H.262 Table B.13: `dct_dc_size_chrominance` (`0..=11`).
pub const VLC_DC_SIZE_CHROMA: &[VlcEntry] = &[
    v(0b00, 2, 0),
    v(0b01, 2, 1),
    v(0b10, 2, 2),
    v(0b110, 3, 3),
    v(0b1110, 4, 4),
    v(0b11110, 5, 5),
    v(0b111110, 6, 6),
    v(0b1111110, 7, 7),
    v(0b11111110, 8, 8),
    v(0b111111110, 9, 9),
    v(0b1111111110, 10, 10),
    v(0b1111111111, 10, 11),
];

/// Decoded DCT coefficient symbol from Table B.14 or B.15.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DctToken {
    /// End of Block (`EOB`).
    Eob,
    /// Escape prefix (`000001`), followed by fixed-length `(run, level)`.
    Escape,
    /// `(run, signed_level)` decoded directly from the VLC + trailing sign bit.
    RunLevel(u8, i16),
}

#[derive(Clone, Copy, Debug)]
struct DctEntry {
    /// Prefix bits WITHOUT the trailing sign bit (for `RunLevel`), or full code (for EOB/Escape).
    code: u16,
    /// Number of prefix bits (excluding trailing sign bit for `RunLevel`).
    len: u8,
    /// `0xFF` = EOB, `0xFE` = Escape, otherwise `run` (`0..=31`).
    run: u8,
    /// Unsigned `level` (`1..=40`) for `RunLevel`.
    level: u8,
}

const fn d(code: u16, len: u8, run: u8, level: u8) -> DctEntry {
    DctEntry { code, len, run, level }
}
const EOB_RUN: u8 = 0xFF;
const ESC_RUN: u8 = 0xFE;

// Full ITU-T Rec. H.262 Table B.14 (DCT coefficients table zero, without trailing sign bit).
// Note: for the FIRST coefficient of a non-intra block, `1s` (2 bits) encodes `(0, ±1)` and
// EOB (`10`) is not permitted; handled explicitly in `decode_dct_b14`.
const DCT_B14: &[DctEntry] = &[
    d(0b10, 2, EOB_RUN, 0),
    d(0b11, 2, 0, 1),
    d(0b011, 3, 1, 1),
    d(0b0100, 4, 0, 2),
    d(0b0101, 4, 2, 1),
    d(0b00101, 5, 0, 3),
    d(0b00110, 5, 4, 1),
    d(0b00111, 5, 3, 1),
    d(0b000001, 6, ESC_RUN, 0),
    d(0b000100, 6, 7, 1),
    d(0b000101, 6, 6, 1),
    d(0b000110, 6, 1, 2),
    d(0b000111, 6, 5, 1),
    d(0b0000100, 7, 2, 2),
    d(0b0000101, 7, 9, 1),
    d(0b0000110, 7, 0, 4),
    d(0b0000111, 7, 8, 1),
    d(0b00100000, 8, 13, 1),
    d(0b00100001, 8, 0, 6),
    d(0b00100010, 8, 12, 1),
    d(0b00100011, 8, 11, 1),
    d(0b00100100, 8, 3, 2),
    d(0b00100101, 8, 1, 3),
    d(0b00100110, 8, 0, 5),
    d(0b00100111, 8, 10, 1),
    d(0b0000001000, 10, 16, 1),
    d(0b0000001001, 10, 5, 2),
    d(0b0000001010, 10, 0, 7),
    d(0b0000001011, 10, 2, 3),
    d(0b0000001100, 10, 1, 4),
    d(0b0000001101, 10, 15, 1),
    d(0b0000001110, 10, 14, 1),
    d(0b0000001111, 10, 4, 2),
    d(0b000000010000, 12, 0, 11),
    d(0b000000010001, 12, 8, 2),
    d(0b000000010010, 12, 4, 3),
    d(0b000000010011, 12, 0, 10),
    d(0b000000010100, 12, 2, 4),
    d(0b000000010101, 12, 7, 2),
    d(0b000000010110, 12, 21, 1),
    d(0b000000010111, 12, 20, 1),
    d(0b000000011000, 12, 0, 9),
    d(0b000000011001, 12, 19, 1),
    d(0b000000011010, 12, 18, 1),
    d(0b000000011011, 12, 1, 5),
    d(0b000000011100, 12, 3, 3),
    d(0b000000011101, 12, 0, 8),
    d(0b000000011110, 12, 6, 2),
    d(0b000000011111, 12, 17, 1),
    d(0b0000000010000, 13, 10, 2),
    d(0b0000000010001, 13, 9, 2),
    d(0b0000000010010, 13, 5, 3),
    d(0b0000000010011, 13, 3, 4),
    d(0b0000000010100, 13, 2, 5),
    d(0b0000000010101, 13, 1, 7),
    d(0b0000000010110, 13, 1, 6),
    d(0b0000000010111, 13, 0, 15),
    d(0b0000000011000, 13, 0, 14),
    d(0b0000000011001, 13, 0, 13),
    d(0b0000000011010, 13, 0, 12),
    d(0b0000000011011, 13, 26, 1),
    d(0b0000000011100, 13, 25, 1),
    d(0b0000000011101, 13, 24, 1),
    d(0b0000000011110, 13, 23, 1),
    d(0b0000000011111, 13, 22, 1),
    d(0b00000000010000, 14, 0, 31),
    d(0b00000000010001, 14, 0, 30),
    d(0b00000000010010, 14, 0, 29),
    d(0b00000000010011, 14, 0, 28),
    d(0b00000000010100, 14, 0, 27),
    d(0b00000000010101, 14, 0, 26),
    d(0b00000000010110, 14, 0, 25),
    d(0b00000000010111, 14, 0, 24),
    d(0b00000000011000, 14, 0, 23),
    d(0b00000000011001, 14, 0, 22),
    d(0b00000000011010, 14, 0, 21),
    d(0b00000000011011, 14, 0, 20),
    d(0b00000000011100, 14, 0, 19),
    d(0b00000000011101, 14, 0, 18),
    d(0b00000000011110, 14, 0, 17),
    d(0b00000000011111, 14, 0, 16),
    d(0b000000000010000, 15, 0, 40),
    d(0b000000000010001, 15, 0, 39),
    d(0b000000000010010, 15, 0, 38),
    d(0b000000000010011, 15, 0, 37),
    d(0b000000000010100, 15, 0, 36),
    d(0b000000000010101, 15, 0, 35),
    d(0b000000000010110, 15, 0, 34),
    d(0b000000000010111, 15, 0, 33),
    d(0b000000000011000, 15, 0, 32),
    d(0b000000000011001, 15, 1, 14),
    d(0b000000000011010, 15, 1, 13),
    d(0b000000000011011, 15, 1, 12),
    d(0b000000000011100, 15, 1, 11),
    d(0b000000000011101, 15, 1, 10),
    d(0b000000000011110, 15, 1, 9),
    d(0b000000000011111, 15, 1, 8),
    d(0b0000000000010000, 16, 1, 18),
    d(0b0000000000010001, 16, 1, 17),
    d(0b0000000000010010, 16, 1, 16),
    d(0b0000000000010011, 16, 1, 15),
    d(0b0000000000010100, 16, 6, 3),
    d(0b0000000000010101, 16, 16, 2),
    d(0b0000000000010110, 16, 15, 2),
    d(0b0000000000010111, 16, 14, 2),
    d(0b0000000000011000, 16, 13, 2),
    d(0b0000000000011001, 16, 12, 2),
    d(0b0000000000011010, 16, 11, 2),
    d(0b0000000000011011, 16, 31, 1),
    d(0b0000000000011100, 16, 30, 1),
    d(0b0000000000011101, 16, 29, 1),
    d(0b0000000000011110, 16, 28, 1),
    d(0b0000000000011111, 16, 27, 1),
];

// Full ITU-T Rec. H.262 Table B.15 (DCT coefficients table one, intra_vlc_format == 1).
const DCT_B15: &[DctEntry] = &[
    d(0b10, 2, 0, 1),
    d(0b010, 3, 1, 1),
    d(0b110, 3, 0, 2),
    d(0b0110, 4, EOB_RUN, 0),
    d(0b0111, 4, 0, 3),
    d(0b00101, 5, 2, 1),
    d(0b00110, 5, 1, 2),
    d(0b00111, 5, 3, 1),
    d(0b11100, 5, 0, 4),
    d(0b11101, 5, 0, 5),
    d(0b000001, 6, ESC_RUN, 0),
    d(0b000100, 6, 0, 7),
    d(0b000101, 6, 0, 6),
    d(0b000110, 6, 4, 1),
    d(0b000111, 6, 5, 1),
    d(0b0000100, 7, 7, 1),
    d(0b0000101, 7, 8, 1),
    d(0b0000110, 7, 6, 1),
    d(0b0000111, 7, 2, 2),
    d(0b1111000, 7, 9, 1),
    d(0b1111001, 7, 1, 3),
    d(0b1111010, 7, 10, 1),
    d(0b1111011, 7, 0, 8),
    d(0b1111100, 7, 0, 9),
    d(0b00100000, 8, 1, 5),
    d(0b00100001, 8, 11, 1),
    d(0b00100010, 8, 0, 11),
    d(0b00100011, 8, 0, 10),
    d(0b00100100, 8, 13, 1),
    d(0b00100101, 8, 12, 1),
    d(0b00100110, 8, 3, 2),
    d(0b00100111, 8, 1, 4),
    d(0b11111010, 8, 0, 12),
    d(0b11111011, 8, 0, 13),
    d(0b11111100, 8, 2, 3),
    d(0b11111101, 8, 4, 2),
    d(0b11111110, 8, 0, 14),
    d(0b11111111, 8, 0, 15),
    d(0b000000100, 9, 5, 2),
    d(0b000000101, 9, 14, 1),
    d(0b000000111, 9, 15, 1),
    d(0b0000001100, 10, 2, 4),
    d(0b0000001101, 10, 16, 1),
    d(0b000000010001, 12, 8, 2),
    d(0b000000010010, 12, 4, 3),
    d(0b000000010101, 12, 7, 2),
    d(0b000000010110, 12, 21, 1),
    d(0b000000010111, 12, 20, 1),
    d(0b000000011001, 12, 19, 1),
    d(0b000000011010, 12, 18, 1),
    d(0b000000011100, 12, 3, 3),
    d(0b000000011110, 12, 6, 2),
    d(0b000000011111, 12, 17, 1),
    d(0b0000000010000, 13, 10, 2),
    d(0b0000000010001, 13, 9, 2),
    d(0b0000000010010, 13, 5, 3),
    d(0b0000000010011, 13, 3, 4),
    d(0b0000000010100, 13, 2, 5),
    d(0b0000000010101, 13, 1, 7),
    d(0b0000000010110, 13, 1, 6),
    d(0b0000000011011, 13, 26, 1),
    d(0b0000000011100, 13, 25, 1),
    d(0b0000000011101, 13, 24, 1),
    d(0b0000000011110, 13, 23, 1),
    d(0b0000000011111, 13, 22, 1),
    d(0b00000000010000, 14, 0, 31),
    d(0b00000000010001, 14, 0, 30),
    d(0b00000000010010, 14, 0, 29),
    d(0b00000000010011, 14, 0, 28),
    d(0b00000000010100, 14, 0, 27),
    d(0b00000000010101, 14, 0, 26),
    d(0b00000000010110, 14, 0, 25),
    d(0b00000000010111, 14, 0, 24),
    d(0b00000000011000, 14, 0, 23),
    d(0b00000000011001, 14, 0, 22),
    d(0b00000000011010, 14, 0, 21),
    d(0b00000000011011, 14, 0, 20),
    d(0b00000000011100, 14, 0, 19),
    d(0b00000000011101, 14, 0, 18),
    d(0b00000000011110, 14, 0, 17),
    d(0b00000000011111, 14, 0, 16),
    d(0b000000000010000, 15, 0, 40),
    d(0b000000000010001, 15, 0, 39),
    d(0b000000000010010, 15, 0, 38),
    d(0b000000000010011, 15, 0, 37),
    d(0b000000000010100, 15, 0, 36),
    d(0b000000000010101, 15, 0, 35),
    d(0b000000000010110, 15, 0, 34),
    d(0b000000000010111, 15, 0, 33),
    d(0b000000000011000, 15, 0, 32),
    d(0b000000000011001, 15, 1, 14),
    d(0b000000000011010, 15, 1, 13),
    d(0b000000000011011, 15, 1, 12),
    d(0b000000000011100, 15, 1, 11),
    d(0b000000000011101, 15, 1, 10),
    d(0b000000000011110, 15, 1, 9),
    d(0b000000000011111, 15, 1, 8),
    d(0b0000000000010000, 16, 1, 18),
    d(0b0000000000010001, 16, 1, 17),
    d(0b0000000000010010, 16, 1, 16),
    d(0b0000000000010011, 16, 1, 15),
    d(0b0000000000010100, 16, 6, 3),
    d(0b0000000000010101, 16, 16, 2),
    d(0b0000000000010110, 16, 15, 2),
    d(0b0000000000010111, 16, 14, 2),
    d(0b0000000000011000, 16, 13, 2),
    d(0b0000000000011001, 16, 12, 2),
    d(0b0000000000011010, 16, 11, 2),
    d(0b0000000000011011, 16, 31, 1),
    d(0b0000000000011100, 16, 30, 1),
    d(0b0000000000011101, 16, 29, 1),
    d(0b0000000000011110, 16, 28, 1),
    d(0b0000000000011111, 16, 27, 1),
];

/// One entry in a compile-time prefix-indexed VLC lookup table.
#[derive(Clone, Copy)]
struct VlcLutEntry {
    val: i16,
    /// Bit length (`1..=16`), or `0` for invalid codeword (`Error`).
    len: u8,
}

const fn build_vlc_lut<const N: usize, const BITS: u32>(table: &[VlcEntry]) -> [VlcLutEntry; N] {
    let mut lut = [VlcLutEntry { val: 0, len: 0 }; N];
    let mut i = 0;
    while i < table.len() {
        let e = table[i];
        let shift = BITS - (e.len as u32);
        let base = (e.code as usize) << shift;
        let count = 1usize << shift;
        let mut j = 0;
        while j < count {
            lut[base + j] = VlcLutEntry { val: e.val, len: e.len };
            j += 1;
        }
        i += 1;
    }
    lut
}

#[inline]
fn lookup_vlc<const N: usize, const BITS: u32>(
    bits: u32,
    avail: u32,
    lut: &[VlcLutEntry; N],
    table: &[VlcEntry],
) -> VlcMatch<i16> {
    if avail >= BITS {
        let e = lut[(bits >> (32 - BITS)) as usize];
        if e.len != 0 {
            return VlcMatch::Hit(e.val, e.len);
        }
        return VlcMatch::Error;
    }
    match_vlc(bits, avail, table)
}

const LUT_MBAI: [VlcLutEntry; 2048] = build_vlc_lut::<2048, 11>(VLC_MBAI);
const LUT_MBTYPE_I: [VlcLutEntry; 4] = build_vlc_lut::<4, 2>(VLC_MBTYPE_I);
const LUT_MBTYPE_P: [VlcLutEntry; 64] = build_vlc_lut::<64, 6>(VLC_MBTYPE_P);
const LUT_MBTYPE_B: [VlcLutEntry; 64] = build_vlc_lut::<64, 6>(VLC_MBTYPE_B);
const LUT_MBTYPE_D: [VlcLutEntry; 2] = build_vlc_lut::<2, 1>(VLC_MBTYPE_D);
const LUT_MOTION_CODE: [VlcLutEntry; 2048] = build_vlc_lut::<2048, 11>(VLC_MOTION_CODE);
const LUT_DMVECTOR: [VlcLutEntry; 4] = build_vlc_lut::<4, 2>(VLC_DMVECTOR);
const LUT_CBP: [VlcLutEntry; 512] = build_vlc_lut::<512, 9>(VLC_CBP);
const LUT_DC_SIZE_LUMA: [VlcLutEntry; 512] = build_vlc_lut::<512, 9>(VLC_DC_SIZE_LUMA);
const LUT_DC_SIZE_CHROMA: [VlcLutEntry; 1024] = build_vlc_lut::<1024, 10>(VLC_DC_SIZE_CHROMA);

/// O(1) prefix-table decoder for `VLC_MBAI` (ITU-T Rec. H.262 Table B.1).
#[inline]
pub fn decode_mbai(bits: u32, avail: u32) -> VlcMatch<i16> {
    lookup_vlc::<2048, 11>(bits, avail, &LUT_MBAI, VLC_MBAI)
}

/// O(1) prefix-table decoder for I-picture `VLC_MBTYPE_I` (Table B.2).
#[inline]
pub fn decode_mbtype_i(bits: u32, avail: u32) -> VlcMatch<i16> {
    lookup_vlc::<4, 2>(bits, avail, &LUT_MBTYPE_I, VLC_MBTYPE_I)
}

/// O(1) prefix-table decoder for P-picture `VLC_MBTYPE_P` (Table B.3).
#[inline]
pub fn decode_mbtype_p(bits: u32, avail: u32) -> VlcMatch<i16> {
    lookup_vlc::<64, 6>(bits, avail, &LUT_MBTYPE_P, VLC_MBTYPE_P)
}

/// O(1) prefix-table decoder for B-picture `VLC_MBTYPE_B` (Table B.4).
#[inline]
pub fn decode_mbtype_b(bits: u32, avail: u32) -> VlcMatch<i16> {
    lookup_vlc::<64, 6>(bits, avail, &LUT_MBTYPE_B, VLC_MBTYPE_B)
}

/// O(1) prefix-table decoder for D-picture `VLC_MBTYPE_D`.
#[inline]
pub fn decode_mbtype_d(bits: u32, avail: u32) -> VlcMatch<i16> {
    lookup_vlc::<2, 1>(bits, avail, &LUT_MBTYPE_D, VLC_MBTYPE_D)
}

/// O(1) prefix-table decoder for `VLC_MOTION_CODE` (Table B.10).
#[inline]
pub fn decode_motion_code(bits: u32, avail: u32) -> VlcMatch<i16> {
    lookup_vlc::<2048, 11>(bits, avail, &LUT_MOTION_CODE, VLC_MOTION_CODE)
}

/// O(1) prefix-table decoder for `VLC_DMVECTOR` (Table B.11).
#[inline]
pub fn decode_dmvector(bits: u32, avail: u32) -> VlcMatch<i16> {
    lookup_vlc::<4, 2>(bits, avail, &LUT_DMVECTOR, VLC_DMVECTOR)
}

/// O(1) prefix-table decoder for `VLC_CBP` (Table B.9).
#[inline]
pub fn decode_cbp(bits: u32, avail: u32) -> VlcMatch<i16> {
    lookup_vlc::<512, 9>(bits, avail, &LUT_CBP, VLC_CBP)
}

/// O(1) prefix-table decoder for `VLC_DC_SIZE_LUMA` (Table B.12).
#[inline]
pub fn decode_dc_size_luma(bits: u32, avail: u32) -> VlcMatch<i16> {
    lookup_vlc::<512, 9>(bits, avail, &LUT_DC_SIZE_LUMA, VLC_DC_SIZE_LUMA)
}

/// O(1) prefix-table decoder for `VLC_DC_SIZE_CHROMA` (Table B.13).
#[inline]
pub fn decode_dc_size_chroma(bits: u32, avail: u32) -> VlcMatch<i16> {
    lookup_vlc::<1024, 10>(bits, avail, &LUT_DC_SIZE_CHROMA, VLC_DC_SIZE_CHROMA)
}

/// One entry in a two-level compile-time DCT prefix lookup table.
///
/// Every codeword in H.262 Tables B.14 and B.15 with `len >= 9` starts with 6 leading zeros
/// (`0b000000`), so a 256-entry L1 table (top 8 bits) plus a 1024-entry L2 table (bits `6..16`
/// after the 6 leading zeros) resolves every valid and invalid codeword in O(1).
#[derive(Clone, Copy)]
struct DctLutEntry {
    /// `0` = invalid (`Error`), `1..=16` = codeword bit length (excluding trailing sign bit
    /// for `RunLevel`), `0xFF` = defer to L2 (`0b000000` prefix).
    len: u8,
    run: u8,
    level: u8,
}

const DCT_LUT_DEFER_L2: u8 = 0xFF;

struct DctLut {
    l1: [DctLutEntry; 256],
    l2: [DctLutEntry; 1024],
}

const fn build_dct_lut(table: &[DctEntry]) -> DctLut {
    let empty = DctLutEntry { len: 0, run: 0, level: 0 };
    let mut l1 = [empty; 256];
    let mut l2 = [empty; 1024];

    // Slots 0..4 (top 8 bits = 0b000000xx) defer to L2 unless a shorter code (like ESC 000001)
    // occupies a different prefix (000001xx -> slots 4..8, NOT 0..4).
    let mut s = 0;
    while s < 4 {
        l1[s] = DctLutEntry { len: DCT_LUT_DEFER_L2, run: 0, level: 0 };
        s += 1;
    }

    let mut i = 0;
    while i < table.len() {
        let e = table[i];
        let entry = DctLutEntry { len: e.len, run: e.run, level: e.level };
        if e.len <= 8 {
            let shift = 8 - (e.len as u32);
            let base = (e.code as usize) << shift;
            let count = 1usize << shift;
            let mut j = 0;
            while j < count {
                l1[base + j] = entry;
                j += 1;
            }
        } else {
            // All H.262 B.14 / B.15 codes with len in 9..=16 have 6 leading zero bits.
            let rem_len = (e.len - 6) as u32;
            let shift = 10 - rem_len;
            let base = (e.code as usize) << shift;
            let count = 1usize << shift;
            let mut j = 0;
            while j < count {
                l2[base + j] = entry;
                j += 1;
            }
        }
        i += 1;
    }

    DctLut { l1, l2 }
}

const DCT_LUT_B14: DctLut = build_dct_lut(DCT_B14);
const DCT_LUT_B15: DctLut = build_dct_lut(DCT_B15);

#[inline]
fn decode_dct_entry(bits: u32, e: DctLutEntry) -> VlcMatch<DctToken> {
    if e.len == 0 {
        return VlcMatch::Error;
    }
    match e.run {
        EOB_RUN => VlcMatch::Hit(DctToken::Eob, e.len),
        ESC_RUN => VlcMatch::Hit(DctToken::Escape, e.len),
        run => {
            let total_len = e.len + 1;
            let sign = (bits >> (32 - u32::from(total_len))) & 1;
            let lvl = if sign != 0 { -i16::from(e.level) } else { i16::from(e.level) };
            VlcMatch::Hit(DctToken::RunLevel(run, lvl), total_len)
        }
    }
}

#[inline]
fn match_dct_fast(bits: u32, avail: u32, lut: &DctLut, table: &[DctEntry]) -> VlcMatch<DctToken> {
    if avail >= 9 {
        let e = lut.l1[(bits >> 24) as usize];
        if e.len != DCT_LUT_DEFER_L2 {
            return decode_dct_entry(bits, e);
        }
        if avail >= 17 {
            let e2 = lut.l2[((bits >> 16) & 0x3FF) as usize];
            return decode_dct_entry(bits, e2);
        }
    }
    match_dct_table(bits, avail, table)
}

fn match_dct_table(bits: u32, avail: u32, table: &[DctEntry]) -> VlcMatch<DctToken> {
    let mut could_match = false;
    for &e in table {
        let len = u32::from(e.len);
        let total_len = if e.run == EOB_RUN || e.run == ESC_RUN { len } else { len + 1 };
        if avail >= total_len {
            let shifted = bits >> (32 - len);
            if shifted == u32::from(e.code) {
                return match e.run {
                    EOB_RUN => VlcMatch::Hit(DctToken::Eob, total_len as u8),
                    ESC_RUN => VlcMatch::Hit(DctToken::Escape, total_len as u8),
                    run => {
                        let sign = (bits >> (32 - total_len)) & 1;
                        let lvl = if sign != 0 { -i16::from(e.level) } else { i16::from(e.level) };
                        VlcMatch::Hit(DctToken::RunLevel(run, lvl), total_len as u8)
                    }
                };
            }
        } else if avail > 0 {
            let cmp_len = avail.min(len);
            let prefix_bits = bits >> (32 - cmp_len);
            let code_prefix = u32::from(e.code) >> (len - cmp_len);
            if prefix_bits == code_prefix {
                could_match = true;
            }
        } else {
            could_match = true;
        }
    }
    if could_match { VlcMatch::NeedMoreBits } else { VlcMatch::Error }
}

/// Decodes one DCT token from ITU-T Rec. H.262 Table B.14 (MPEG-1, non-intra, or `IVF=0`).
#[inline]
pub fn decode_dct_b14(bits: u32, avail: u32, first_non_intra: bool) -> VlcMatch<DctToken> {
    if first_non_intra {
        // First coefficient of a non-intra block: `1s` (2 bits) = (run=0, level=±1), no EOB.
        if avail < 1 {
            return VlcMatch::NeedMoreBits;
        }
        if (bits >> 31) != 0 {
            if avail < 2 {
                return VlcMatch::NeedMoreBits;
            }
            let sign = (bits >> 30) & 1;
            let lvl = if sign != 0 { -1 } else { 1 };
            return VlcMatch::Hit(DctToken::RunLevel(0, lvl), 2);
        }
    }
    match_dct_fast(bits, avail, &DCT_LUT_B14, DCT_B14)
}

/// Decodes one DCT token from ITU-T Rec. H.262 Table B.15 (MPEG-2 intra, `IVF=1`).
#[inline]
pub fn decode_dct_b15(bits: u32, avail: u32) -> VlcMatch<DctToken> {
    match_dct_fast(bits, avail, &DCT_LUT_B15, DCT_B15)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_prefix_free(name: &str, entries: &[VlcEntry]) {
        for (i, a) in entries.iter().enumerate() {
            for (j, b) in entries.iter().enumerate() {
                if i == j {
                    continue;
                }
                let min_len = a.len.min(b.len);
                let pa = a.code >> (a.len - min_len);
                let pb = b.code >> (b.len - min_len);
                assert_ne!(
                    pa, pb,
                    "{name}: prefix collision between entry {i} ({a:?}) and {j} ({b:?})"
                );
            }
        }
    }

    fn assert_dct_prefix_free(name: &str, entries: &[DctEntry]) {
        for (i, a) in entries.iter().enumerate() {
            for (j, b) in entries.iter().enumerate() {
                if i == j {
                    continue;
                }
                let min_len = a.len.min(b.len);
                let pa = a.code >> (a.len - min_len);
                let pb = b.code >> (b.len - min_len);
                assert_ne!(
                    pa, pb,
                    "{name}: prefix collision between entry {i} ({a:?}) and {j} ({b:?})"
                );
            }
        }
    }

    #[test]
    fn all_vlc_tables_are_prefix_free_and_complete() {
        assert_prefix_free("MBAI", VLC_MBAI);
        assert_prefix_free("MBTYPE_I", VLC_MBTYPE_I);
        assert_prefix_free("MBTYPE_P", VLC_MBTYPE_P);
        assert_prefix_free("MBTYPE_B", VLC_MBTYPE_B);
        assert_prefix_free("MBTYPE_D", VLC_MBTYPE_D);
        assert_prefix_free("MOTION_CODE", VLC_MOTION_CODE);
        assert_prefix_free("DMVECTOR", VLC_DMVECTOR);
        assert_prefix_free("CBP", VLC_CBP);
        assert_prefix_free("DC_SIZE_LUMA", VLC_DC_SIZE_LUMA);
        assert_prefix_free("DC_SIZE_CHROMA", VLC_DC_SIZE_CHROMA);
        assert_dct_prefix_free("DCT_B14", DCT_B14);
        assert_dct_prefix_free("DCT_B15", DCT_B15);

        // Verify CBP covers every value 0..=63 exactly once with Kraft sum 511/512.
        let mut seen = [false; 64];
        let mut kraft = 0u32;
        for &e in VLC_CBP {
            assert!(!seen[e.val as usize], "duplicate CBP {}", e.val);
            seen[e.val as usize] = true;
            kraft += 1u32 << (9 - e.len);
        }
        assert!(seen.iter().all(|&s| s));
        assert_eq!(kraft, 511);

        // Verify DC luma/chroma Kraft sums are 512/512 and 1024/1024.
        let k_luma: u32 = VLC_DC_SIZE_LUMA.iter().map(|e| 1u32 << (9 - e.len)).sum();
        let k_chroma: u32 = VLC_DC_SIZE_CHROMA.iter().map(|e| 1u32 << (10 - e.len)).sum();
        assert_eq!(k_luma, 512);
        assert_eq!(k_chroma, 1024);

        // Verify scan orders are permutations of 0..64.
        for scan in [SCAN_ZIGZAG, SCAN_ALTERNATE, ZIGZAG_INV] {
            let mut s = [false; 64];
            for &x in &scan {
                s[x as usize] = true;
            }
            assert!(s.iter().all(|&b| b));
        }
    }

    #[test]
    fn vlc_luts_match_linear_reference_exhaustively() {
        type VlcDecodeFn = fn(u32, u32) -> VlcMatch<i16>;
        let cases: &[(&str, VlcDecodeFn, &[VlcEntry], u32)] = &[
            ("MBAI", decode_mbai, VLC_MBAI, 11),
            ("MBTYPE_I", decode_mbtype_i, VLC_MBTYPE_I, 2),
            ("MBTYPE_P", decode_mbtype_p, VLC_MBTYPE_P, 6),
            ("MBTYPE_B", decode_mbtype_b, VLC_MBTYPE_B, 6),
            ("MBTYPE_D", decode_mbtype_d, VLC_MBTYPE_D, 1),
            ("MOTION_CODE", decode_motion_code, VLC_MOTION_CODE, 11),
            ("DMVECTOR", decode_dmvector, VLC_DMVECTOR, 2),
            ("CBP", decode_cbp, VLC_CBP, 9),
            ("DC_SIZE_LUMA", decode_dc_size_luma, VLC_DC_SIZE_LUMA, 9),
            ("DC_SIZE_CHROMA", decode_dc_size_chroma, VLC_DC_SIZE_CHROMA, 10),
        ];
        for &(name, fast_fn, table, max_bits) in cases {
            let patterns = 1u32 << max_bits;
            for pat in 0..patterns {
                let bits = pat << (32 - max_bits);
                assert_eq!(
                    fast_fn(bits, max_bits),
                    match_vlc(bits, max_bits, table),
                    "{name}: full-width mismatch for pat={pat:#x}"
                );
                assert_eq!(
                    fast_fn(bits, 32),
                    match_vlc(bits, 32, table),
                    "{name}: 32-bit avail mismatch for pat={pat:#x}"
                );
            }
            // Spot-check every partial avail width 0..max_bits across every codeword prefix.
            for &e in table {
                let full_bits = u32::from(e.code) << (32 - u32::from(e.len));
                for avail in 0..=max_bits {
                    let mask = if avail == 0 { 0 } else { !0u32 << (32 - avail) };
                    let masked = full_bits & mask;
                    assert_eq!(
                        fast_fn(masked, avail),
                        match_vlc(masked, avail, table),
                        "{name}: partial avail={avail} mismatch for entry {e:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn dct_luts_match_linear_reference_exhaustively() {
        // Exhaustively verify all 2^17 = 131,072 17-bit patterns for B.14 and B.15.
        for pat in 0u32..(1u32 << 17) {
            let bits = pat << 15;
            assert_eq!(
                decode_dct_b14(bits, 17, false),
                match_dct_table(bits, 17, DCT_B14),
                "B14 avail=17 mismatch for pat={pat:#x}"
            );
            assert_eq!(
                decode_dct_b15(bits, 17),
                match_dct_table(bits, 17, DCT_B15),
                "B15 avail=17 mismatch for pat={pat:#x}"
            );
            assert_eq!(
                decode_dct_b14(bits, 32, false),
                match_dct_table(bits, 32, DCT_B14),
                "B14 avail=32 mismatch for pat={pat:#x}"
            );
            assert_eq!(
                decode_dct_b15(bits, 32),
                match_dct_table(bits, 32, DCT_B15),
                "B15 avail=32 mismatch for pat={pat:#x}"
            );
        }
        // Verify partial avail widths 0..=17 for every entry (both signs) in B.14 and B.15.
        for &(is_b15, table) in &[(false, DCT_B14), (true, DCT_B15)] {
            for &e in table {
                for sign in [0u32, 1u32] {
                    let mut bits = u32::from(e.code) << (32 - u32::from(e.len));
                    if e.run != EOB_RUN && e.run != ESC_RUN {
                        bits |= sign << (31 - u32::from(e.len));
                    }
                    for avail in 0..=17u32 {
                        let mask = if avail == 0 { 0 } else { !0u32 << (32 - avail) };
                        let masked = bits & mask;
                        let got = if is_b15 {
                            decode_dct_b15(masked, avail)
                        } else {
                            decode_dct_b14(masked, avail, false)
                        };
                        let expected = match_dct_table(masked, avail, table);
                        assert_eq!(
                            got, expected,
                            "DCT partial mismatch is_b15={is_b15} avail={avail} e={e:?}"
                        );
                    }
                }
            }
        }
    }
}
