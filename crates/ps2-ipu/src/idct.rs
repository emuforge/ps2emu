//! Separable 8×8 2D Inverse Discrete Cosine Transform (ITU-T Rec. H.262 Annex A /
//! IEEE 1180) implemented in deterministic 32-bit fixed-point integer arithmetic.
//!
//! Input coefficients are `i16` values in `[-2048, 2047]` (raster row-major `[row * 8 + col]`).
//! Output spatial samples are written back in-place as `i16` values (unclamped; the caller
//! clamps to `[0, 255]` for intra blocks or `[-256, 255]` for non-intra blocks).

// Fixed-point cosine constants scaled by `2048` (`W_k = round(2048 * sqrt(2) * cos(k * pi / 16))`).
// Note: `W1..W7` follow the standard Chen-Wang 1D 8-point IDCT butterfly.
const W1: i32 = 2841; // 2048 * sqrt(2) * cos(1 * pi / 16)
const W2: i32 = 2676; // 2048 * sqrt(2) * cos(2 * pi / 16)
const W3: i32 = 2408; // 2048 * sqrt(2) * cos(3 * pi / 16)
const W5: i32 = 1609; // 2048 * sqrt(2) * cos(5 * pi / 16)
const W6: i32 = 1108; // 2048 * sqrt(2) * cos(6 * pi / 16)
const W7: i32 = 565; // 2048 * sqrt(2) * cos(7 * pi / 16)

/// Performs an in-place 2D 8×8 IDCT on `block` (row-major `[row * 8 + col]`).
pub fn idct_8x8(block: &mut [i16; 64]) {
    let mut tmp = [0i32; 64];

    // Pass 1: 1D IDCT across each of the 8 rows.
    for r in 0..8 {
        let base = r * 8;
        let x0 = i32::from(block[base]);
        let x1 = i32::from(block[base + 4]);
        let x2 = i32::from(block[base + 6]);
        let x3 = i32::from(block[base + 2]);
        let x4 = i32::from(block[base + 1]);
        let x5 = i32::from(block[base + 7]);
        let x6 = i32::from(block[base + 5]);
        let x7 = i32::from(block[base + 3]);

        // Shortcut for all-AC-zero rows.
        if (x1 | x2 | x3 | x4 | x5 | x6 | x7) == 0 {
            let dc = x0 << 3;
            tmp[base..base + 8].fill(dc);
            continue;
        }

        let mut x0 = (x0 << 11) + 128;
        let x1 = x1 << 11;

        // First stage (odd part rotation).
        let x8 = W7 * (x4 + x5);
        let x4 = x8 + (W1 - W7) * x4;
        let x5 = x8 - (W1 + W7) * x5;
        let x8 = W3 * (x6 + x7);
        let x6 = x8 - (W3 - W5) * x6;
        let x7 = x8 - (W3 + W5) * x7;

        // Second stage (even part + odd butterflies).
        let x8 = x0 + x1;
        x0 -= x1;
        let x1 = W6 * (x3 + x2);
        let x2 = x1 - (W2 + W6) * x2;
        let x3 = x1 + (W2 - W6) * x3;
        let x1 = x4 + x6;
        let x4 = x4 - x6;
        let x6 = x5 + x7;
        let x5 = x5 - x7;

        // Third stage.
        let x7 = x8 + x3;
        let x8 = x8 - x3;
        let x3 = x0 + x2;
        let x0 = x0 - x2;
        let x2 = (181 * (x4 + x5) + 128) >> 8;
        let x4 = (181 * (x4 - x5) + 128) >> 8;

        // Fourth stage.
        tmp[base] = (x7 + x1) >> 8;
        tmp[base + 1] = (x3 + x2) >> 8;
        tmp[base + 2] = (x0 + x4) >> 8;
        tmp[base + 3] = (x8 + x6) >> 8;
        tmp[base + 4] = (x8 - x6) >> 8;
        tmp[base + 5] = (x0 - x4) >> 8;
        tmp[base + 6] = (x3 - x2) >> 8;
        tmp[base + 7] = (x7 - x1) >> 8;
    }

    // Pass 2: 1D IDCT down each of the 8 columns.
    for c in 0..8 {
        let x0 = tmp[c];
        let x1 = tmp[c + 32];
        let x2 = tmp[c + 48];
        let x3 = tmp[c + 16];
        let x4 = tmp[c + 8];
        let x5 = tmp[c + 56];
        let x6 = tmp[c + 40];
        let x7 = tmp[c + 24];

        // Shortcut for all-AC-zero columns.
        if (x1 | x2 | x3 | x4 | x5 | x6 | x7) == 0 {
            let dc = ((x0 + 32) >> 6) as i16;
            for r in 0..8 {
                block[r * 8 + c] = dc;
            }
            continue;
        }

        let mut x0 = (x0 << 8) + 8192;
        let x1 = x1 << 8;

        // First stage.
        let x8 = W7 * (x4 + x5) + 4;
        let x4 = (x8 + (W1 - W7) * x4) >> 3;
        let x5 = (x8 - (W1 + W7) * x5) >> 3;
        let x8 = W3 * (x6 + x7) + 4;
        let x6 = (x8 - (W3 - W5) * x6) >> 3;
        let x7 = (x8 - (W3 + W5) * x7) >> 3;

        // Second stage.
        let x8 = x0 + x1;
        x0 -= x1;
        let x1 = W6 * (x3 + x2) + 4;
        let x2 = (x1 - (W2 + W6) * x2) >> 3;
        let x3 = (x1 + (W2 - W6) * x3) >> 3;
        let x1 = x4 + x6;
        let x4 = x4 - x6;
        let x6 = x5 + x7;
        let x5 = x5 - x7;

        // Third stage.
        let x7 = x8 + x3;
        let x8 = x8 - x3;
        let x3 = x0 + x2;
        let x0 = x0 - x2;
        let x2 = (181 * (x4 + x5) + 128) >> 8;
        let x4 = (181 * (x4 - x5) + 128) >> 8;

        // Fourth stage.
        block[c] = ((x7 + x1) >> 14) as i16;
        block[c + 8] = ((x3 + x2) >> 14) as i16;
        block[c + 16] = ((x0 + x4) >> 14) as i16;
        block[c + 24] = ((x8 + x6) >> 14) as i16;
        block[c + 32] = ((x8 - x6) >> 14) as i16;
        block[c + 40] = ((x0 - x4) >> 14) as i16;
        block[c + 48] = ((x3 - x2) >> 14) as i16;
        block[c + 56] = ((x7 - x1) >> 14) as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn ref_idct_8x8(input: &[i16; 64]) -> [i16; 64] {
        let mut out = [0i16; 64];
        for y in 0..8 {
            for x in 0..8 {
                let mut sum = 0.0f64;
                for v in 0..8 {
                    let cv = if v == 0 { core::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                    let cos_v = ((2 * y + 1) as f64 * v as f64 * PI / 16.0).cos();
                    for u in 0..8 {
                        let cu = if u == 0 { core::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                        let cos_u = ((2 * x + 1) as f64 * u as f64 * PI / 16.0).cos();
                        sum += cu * cv * f64::from(input[v * 8 + u]) * cos_u * cos_v;
                    }
                }
                out[y * 8 + x] = (sum * 0.25).round() as i16;
            }
        }
        out
    }

    #[test]
    fn dc_only_block_scales_by_one_eighth() {
        let mut blk = [0i16; 64];
        blk[0] = 1024;
        idct_8x8(&mut blk);
        assert!(blk.iter().all(|&v| v == 128));
    }

    #[test]
    fn matches_reference_f64_idct_within_ieee1180_tolerance() {
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_i16 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((state >> 48) as i32) % 513 - 256) as i16
        };
        let mut max_err = 0i32;
        for case in 0..32 {
            let mut input = [0i16; 64];
            if case < 8 {
                // Single-frequency impulse tests.
                input[case * 9] = 512;
            } else {
                for slot in &mut input {
                    *slot = next_i16();
                }
            }
            let expected = ref_idct_8x8(&input);
            let mut got = input;
            idct_8x8(&mut got);
            for i in 0..64 {
                let err = (i32::from(got[i]) - i32::from(expected[i])).abs();
                max_err = max_err.max(err);
            }
        }
        assert!(max_err <= 1, "IDCT max error {max_err} exceeded IEEE 1180 bound 1");
    }
}
