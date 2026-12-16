//! PlayStation 2 single-precision floating-point arithmetic for the vector units.
//!
//! Source: ps2tek (`1c91660`), "EE COP1 Floating Point Format" ("COP1, along with
//! the rest of the PS2, only supports single-precision floats") and "VU Registers"
//! (MAC flags and Status flags).
//!
//! Key differences from IEEE 754 documented by ps2tek:
//! - No NaNs or Infinities: exponent `0xFF` is a normal finite number
//!   (`+/- 2^128 * 1.mantissa`).
//! - No denormals: exponent `0x00` is truncated (flushed) to signed zero on every
//!   arithmetic operation.
//! - Rounding mode is always round-towards-zero. ps2tek notes a hardware LSB
//!   quirk whose details are not well understood; exact bit-level rounding edge
//!   cases remain not known until `ps2autotests` `vu/` settles them.

/// Bit pattern of `+0.0`.
pub const POS_ZERO: u32 = 0x0000_0000;
/// Bit pattern of `-0.0`.
pub const NEG_ZERO: u32 = 0x8000_0000;
/// Bit pattern of `+1.0` (ps2tek, "EE COP1 Floating Point Format": `3F800000h`).
pub const ONE: u32 = 0x3F80_0000;
/// Largest positive finite PS2 float (exponent `0xFF`, mantissa `0x7F_FFFF`).
///
/// Whether overflow clamps to `0x7FFF_FFFF` (exponent `0xFF`) or `0x7F7F_FFFF`
/// (exponent `0xFE`) is not known from ps2tek (`1c91660`); `ps2autotests` `vu/`
/// would settle it. We saturate to `0x7FFF_FFFF` because ps2tek states exponent
/// `0xFF` is a normal finite value and sets the MAC overflow flag `O`.
pub const MAX_MAGNITUDE: u32 = 0x7FFF_FFFF;

/// Sign bit mask.
const SIGN_MASK: u32 = 0x8000_0000;
/// Exponent field mask (bits 30..23).
const EXP_MASK: u32 = 0x7F80_0000;
/// Mantissa field mask (bits 22..0).
const MANT_MASK: u32 = 0x007F_FFFF;

/// Per-lane MAC flag bits produced by an FMAC arithmetic operation
/// (ps2tek, "VU Registers", "MAC Flags").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MacLaneFlags {
    /// Overflow (`O`): exponent field is `0xFF` (or result overflowed).
    pub overflow: bool,
    /// Underflow (`U`): exponent field underflowed to `0x00` from a non-zero value.
    pub underflow: bool,
    /// Sign (`S`): result bit 31 is set.
    pub sign: bool,
    /// Zero (`Z`): result is `+0.0` or `-0.0` (clears `O` and `U` per ps2tek).
    pub zero: bool,
}

/// Status flags produced by the FDIV unit (`DIV`, `SQRT`, `RSQRT`)
/// (ps2tek, "VU Registers", "Status Flags").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FdivFlags {
    /// Invalid (`I`): `0/0` in `DIV` or negative operand in `SQRT`/`RSQRT`.
    pub invalid: bool,
    /// Division by zero (`D`): non-zero divided by zero in `DIV`/`RSQRT`;
    /// always cleared on `SQRT`.
    pub div_zero: bool,
}

/// Flushes a PS2 denormal (exponent 0) to signed zero (ps2tek, "EE COP1 Floating
/// Point Format").
#[must_use]
pub const fn flush_denormal(bits: u32) -> u32 {
    if (bits & EXP_MASK) == 0 { bits & SIGN_MASK } else { bits }
}

/// Returns whether `bits` is zero (or a denormal that flushes to zero).
#[must_use]
pub const fn is_zero(bits: u32) -> bool {
    (bits & EXP_MASK) == 0
}

/// Converts a PS2 single-precision float bit pattern into an exact `f64`.
///
/// Every finite PS2 float (including exponent `0xFF`, `2^128 * 1.mantissa`) is
/// represented exactly in IEEE 754 `f64` because `f64` has an 11-bit exponent
/// and 52 mantissa bits. Denormals (exponent 0) flush to signed zero.
#[must_use]
pub fn ps2_to_f64(bits: u32) -> f64 {
    let sign = u64::from(bits >> 31);
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & MANT_MASK;
    if exp == 0 {
        return f64::from_bits(sign << 63);
    }
    let f64_exp = u64::from(exp) + (1023 - 127);
    let f64_mant = u64::from(mant) << (52 - 23);
    f64::from_bits((sign << 63) | (f64_exp << 52) | f64_mant)
}

/// Converts an `f64` value into a PS2 single-precision float using
/// round-towards-zero and computes its MAC lane flags.
///
/// Source: ps2tek (`1c91660`), "EE COP1 Floating Point Format" and "VU Registers".
/// Note: whether underflowing a non-zero value to zero keeps `U=1` alongside
/// `Z=1` or clears `U` when `Z` is set is not settled by ps2tek's two sentences
/// ("Zero is set when the result is 0.0f or -0.0f (which also clears overflow
/// and underflow)" vs "Overflow and underflow are set when the exponent field is
/// 0xFF or 0x0 respectively"). Here exact zero produces `Z=1, U=0`, while
/// non-zero exponent underflow flushes to signed zero with `Z=1, U=1`;
/// `ps2autotests` `vu/` would settle the exact flag combination.
#[must_use]
pub fn f64_to_ps2_trunc(val: f64) -> (u32, MacLaneFlags) {
    let bits = val.to_bits();
    let sign = (bits >> 63) as u32;
    let exp64 = ((bits >> 52) & 0x7FF) as i32;
    let mant64 = bits & 0x000F_FFFF_FFFF_FFFF;

    if exp64 == 0 && mant64 == 0 {
        let out = sign << 31;
        return (
            out,
            MacLaneFlags { overflow: false, underflow: false, sign: sign != 0, zero: true },
        );
    }
    if exp64 == 0 {
        // Subnormal f64: definitely underflows PS2 float range.
        let out = sign << 31;
        return (
            out,
            MacLaneFlags { overflow: false, underflow: true, sign: sign != 0, zero: true },
        );
    }

    let exp32 = exp64 - 1023 + 127;
    if exp32 <= 0 {
        let out = sign << 31;
        return (
            out,
            MacLaneFlags { overflow: false, underflow: true, sign: sign != 0, zero: true },
        );
    }
    if exp32 > 255 {
        let out = (sign << 31) | MAX_MAGNITUDE;
        return (
            out,
            MacLaneFlags { overflow: true, underflow: false, sign: sign != 0, zero: false },
        );
    }

    let mant32 = (mant64 >> (52 - 23)) as u32;
    let out = (sign << 31) | ((exp32 as u32) << 23) | mant32;
    let overflow = exp32 == 255;
    (out, MacLaneFlags { overflow, underflow: false, sign: sign != 0, zero: false })
}

/// Adds two PS2 floats with exact round-towards-zero semantics.
///
/// Handles large exponent differences accurately in integer arithmetic so that
/// subtracting a tiny value from a large value truncates toward zero instead of
/// relying on host `f64` round-to-nearest.
#[must_use]
pub fn ps2_add(a: u32, b: u32) -> (u32, MacLaneFlags) {
    let a = flush_denormal(a);
    let b = flush_denormal(b);
    let a_zero = is_zero(a);
    let b_zero = is_zero(b);
    if a_zero && b_zero {
        let sign = ((a & b) & SIGN_MASK) != 0;
        let out = if sign { NEG_ZERO } else { POS_ZERO };
        return (out, MacLaneFlags { overflow: false, underflow: false, sign, zero: true });
    }
    if a_zero {
        return from_raw_with_flags(b);
    }
    if b_zero {
        return from_raw_with_flags(a);
    }

    let sa = (a >> 31) != 0;
    let sb = (b >> 31) != 0;
    let ea = ((a >> 23) & 0xFF) as i32;
    let eb = ((b >> 23) & 0xFF) as i32;
    let ma = (1u64 << 23) | u64::from(a & MANT_MASK);
    let mb = (1u64 << 23) | u64::from(b & MANT_MASK);

    // Order operands so `big` has the larger (or equal) magnitude.
    let (s_big, e_big, m_big, s_small, e_small, m_small) =
        if (ea, ma) >= (eb, mb) { (sa, ea, ma, sb, eb, mb) } else { (sb, eb, mb, sa, ea, ma) };

    let diff = (e_big - e_small) as u32;
    if s_big == s_small {
        // Same sign: align small significand with extra precision, truncate.
        let shift = diff.min(30);
        let sum = (m_big << 30) + ((m_small << 30) >> shift);
        let (exp, mant) = if sum >= (1u64 << 54) {
            (e_big + 1, ((sum >> 31) & 0x7F_FFFF) as u32)
        } else {
            (e_big, ((sum >> 30) & 0x7F_FFFF) as u32)
        };
        pack_result(s_big, exp, mant)
    } else {
        // Opposite sign: exact cancellation or magnitude subtraction.
        if diff == 0 && m_big == m_small {
            return (
                POS_ZERO,
                MacLaneFlags { overflow: false, underflow: false, sign: false, zero: true },
            );
        }
        // Keep a sticky bit for any bits shifted out of `m_small`, since
        // subtracting a tiny non-zero value from `m_big` reduces the truncated
        // significand by 1 ULP under round-towards-zero.
        let (aligned_small, sticky) = if diff <= 30 {
            let shifted = (m_small << 30) >> diff;
            let lost_mask = if diff == 0 { 0 } else { (1u64 << diff) - 1 };
            let lost = (m_small << 30) & lost_mask;
            (shifted, u64::from(lost != 0))
        } else {
            (0, 1)
        };
        let mut res = (m_big << 30) - aligned_small - sticky;
        let mut exp = e_big;
        while res < (1u64 << 53) {
            res <<= 1;
            exp -= 1;
        }
        let mant = ((res >> 30) & 0x7F_FFFF) as u32;
        pack_result(s_big, exp, mant)
    }
}

/// Subtracts `b` from `a` (`a - b`).
#[must_use]
pub fn ps2_sub(a: u32, b: u32) -> (u32, MacLaneFlags) {
    ps2_add(a, b ^ SIGN_MASK)
}

/// Multiplies two PS2 floats with exact round-towards-zero semantics.
///
/// The product of two 24-bit significands fits in 48 bits (`<= 53` bits of `f64`),
/// so `ps2_to_f64(a) * ps2_to_f64(b)` has zero intermediate rounding error.
#[must_use]
pub fn ps2_mul(a: u32, b: u32) -> (u32, MacLaneFlags) {
    let fa = ps2_to_f64(a);
    let fb = ps2_to_f64(b);
    f64_to_ps2_trunc(fa * fb)
}

/// Fused-style multiply-add (`acc + a * b`) using PS2 multiply followed by PS2 add.
///
/// Whether VU `MADD`/`MSUB` rounds the intermediate product before adding to
/// `ACC` or keeps extra accumulator bits is not stated in ps2tek (`1c91660`);
/// `ps2autotests` `vu/` would settle it.
#[must_use]
pub fn ps2_madd(acc: u32, a: u32, b: u32) -> (u32, MacLaneFlags) {
    let (prod, _) = ps2_mul(a, b);
    ps2_add(acc, prod)
}

/// Multiply-subtract (`acc - a * b`).
#[must_use]
pub fn ps2_msub(acc: u32, a: u32, b: u32) -> (u32, MacLaneFlags) {
    let (prod, _) = ps2_mul(a, b);
    ps2_sub(acc, prod)
}

/// Returns the larger of two PS2 floats (does not modify MAC flags).
///
/// Tie-breaking between `+0.0` and `-0.0` is not stated in ps2tek (`1c91660`);
/// `ps2autotests` `vu/` would settle it.
#[must_use]
pub fn ps2_max(a: u32, b: u32) -> u32 {
    let fa = ps2_to_f64(a);
    let fb = ps2_to_f64(b);
    if fa >= fb { flush_denormal(a) } else { flush_denormal(b) }
}

/// Returns the smaller of two PS2 floats (does not modify MAC flags).
#[must_use]
pub fn ps2_min(a: u32, b: u32) -> u32 {
    let fa = ps2_to_f64(a);
    let fb = ps2_to_f64(b);
    if fa <= fb { flush_denormal(a) } else { flush_denormal(b) }
}

/// Clears the sign bit (`|a|`).
#[must_use]
pub const fn ps2_abs(a: u32) -> u32 {
    a & !SIGN_MASK
}

/// Converts a signed 32-bit integer into a PS2 float scaled by `2^-frac_bits`
/// (`ITOF0`, `ITOF4`, `ITOF12`, `ITOF15`).
#[must_use]
pub fn ps2_itof(bits: u32, frac_bits: u32) -> u32 {
    let val = (bits as i32) as f64 / f64::from(1u32 << frac_bits);
    f64_to_ps2_trunc(val).0
}

/// Converts a PS2 float scaled by `2^frac_bits` into a signed 32-bit integer
/// (`FTOI0`, `FTOI4`, `FTOI12`, `FTOI15`), truncating toward zero.
///
/// Exact saturation value on overflow outside `i32` range is not stated in
/// ps2tek (`1c91660`); saturates to `i32::MIN` / `i32::MAX` until `ps2autotests`
/// settles it.
#[must_use]
pub fn ps2_ftoi(bits: u32, frac_bits: u32) -> u32 {
    let val = ps2_to_f64(bits) * f64::from(1u32 << frac_bits);
    if val >= f64::from(i32::MAX) {
        i32::MAX as u32
    } else if val <= f64::from(i32::MIN) {
        i32::MIN as u32
    } else {
        (val.trunc() as i32) as u32
    }
}

/// FDIV division (`num / den`), returning the PS2 float bit pattern and `I`/`D`
/// status flags (ps2tek, "VU Registers", "Status Flags").
///
/// Result bit pattern on `0/0` or `x/0` is not stated in ps2tek (`1c91660`);
/// returns signed `MAX_MAGNITUDE` until `ps2autotests` `vu/` settles it.
#[must_use]
pub fn ps2_div(num: u32, den: u32) -> (u32, FdivFlags) {
    let sign = (num ^ den) & SIGN_MASK;
    let num_z = is_zero(num);
    let den_z = is_zero(den);
    if num_z && den_z {
        return (sign | MAX_MAGNITUDE, FdivFlags { invalid: true, div_zero: false });
    }
    if den_z {
        return (sign | MAX_MAGNITUDE, FdivFlags { invalid: false, div_zero: true });
    }
    if num_z {
        return (sign, FdivFlags::default());
    }
    let (out, _) = f64_to_ps2_trunc(ps2_to_f64(num) / ps2_to_f64(den));
    (out, FdivFlags::default())
}

/// FDIV square root (`sqrt(val)`), returning the PS2 float bit pattern and
/// `I`/`D` status flags (ps2tek, "VU Registers", "Status Flags": `I` set on
/// negative input; `D` is always cleared on `SQRT`).
#[must_use]
pub fn ps2_sqrt(val: u32) -> (u32, FdivFlags) {
    if is_zero(val) {
        return (POS_ZERO, FdivFlags { invalid: false, div_zero: false });
    }
    let neg = (val & SIGN_MASK) != 0;
    let abs_f = ps2_to_f64(val & !SIGN_MASK);
    let (out, _) = f64_to_ps2_trunc(abs_f.sqrt());
    (out, FdivFlags { invalid: neg, div_zero: false })
}

/// FDIV reciprocal square root (`num / sqrt(den)`), returning the PS2 float bit
/// pattern and `I`/`D` status flags (ps2tek, "VU Registers", "Status Flags").
#[must_use]
pub fn ps2_rsqrt(num: u32, den: u32) -> (u32, FdivFlags) {
    let neg_den = !is_zero(den) && (den & SIGN_MASK) != 0;
    let num_z = is_zero(num);
    let den_z = is_zero(den);
    let sign = num & SIGN_MASK;
    if den_z {
        return (sign | MAX_MAGNITUDE, FdivFlags { invalid: num_z, div_zero: !num_z });
    }
    let denom = ps2_to_f64(den & !SIGN_MASK).sqrt();
    if num_z {
        return (sign, FdivFlags { invalid: neg_den, div_zero: false });
    }
    let (out, _) = f64_to_ps2_trunc(ps2_to_f64(num) / denom);
    (out, FdivFlags { invalid: neg_den, div_zero: false })
}

/// Packs 4 lanes of MAC flags into the 16-bit MAC flag register format
/// (ps2tek, "VU Registers", "MAC Flags"):
/// `bits 15..12 = Ox..Ow`, `11..8 = Ux..Uw`, `7..4 = Sx..Sw`, `3..0 = Zx..Zw`.
///
/// Only lanes present in `mask` (bit 3 = x, bit 2 = y, bit 1 = z, bit 0 = w)
/// contribute flags; unselected lanes read as 0.
#[must_use]
pub const fn pack_mac_flags(lanes: [MacLaneFlags; 4], mask: u8) -> u16 {
    let mut out = 0u16;
    let mut lane = 0usize;
    while lane < 4 {
        let bit_pos = 3 - lane; // x=3, y=2, z=1, w=0
        if (mask & (1 << bit_pos)) != 0 {
            let f = lanes[lane];
            if f.overflow {
                out |= 1 << (12 + bit_pos);
            }
            if f.underflow {
                out |= 1 << (8 + bit_pos);
            }
            if f.sign {
                out |= 1 << (4 + bit_pos);
            }
            if f.zero {
                out |= 1 << bit_pos;
            }
        }
        lane += 1;
    }
    out
}

/// Computes the 6-bit CLIP flag result for `xyz` against `|w|`
/// (ps2tek, "VU Registers", "Clip Flags": `bits 5..0 = {-z, +z, -y, +y, -x, +x}`).
///
/// Strict inequality (`>` / `<`) at `+/-|w|`, signed zero equality (`0` vs `-0`),
/// and finite `MIN`/`MAX` bounds are confirmed by `ps2autotests` (`97469ff`)
/// `vu/upper/clip.elf`.
#[must_use]
pub fn clip_flags(vec: [u32; 4], w_bits: u32) -> u32 {
    let w = ps2_to_f64(w_bits & !SIGN_MASK);
    let x = ps2_to_f64(vec[0]);
    let y = ps2_to_f64(vec[1]);
    let z = ps2_to_f64(vec[2]);
    let mut flags = 0u32;
    if x > w {
        flags |= 1; // +x
    }
    if x < -w {
        flags |= 1 << 1; // -x
    }
    if y > w {
        flags |= 1 << 2; // +y
    }
    if y < -w {
        flags |= 1 << 3; // -y
    }
    if z > w {
        flags |= 1 << 4; // +z
    }
    if z < -w {
        flags |= 1 << 5; // -z
    }
    flags
}

/// Helper: computes flags for an already-flushed non-zero PS2 float.
const fn from_raw_with_flags(bits: u32) -> (u32, MacLaneFlags) {
    let exp = (bits >> 23) & 0xFF;
    let sign = (bits & SIGN_MASK) != 0;
    (bits, MacLaneFlags { overflow: exp == 255, underflow: false, sign, zero: false })
}

/// Helper: packs sign, biased exponent, and 23-bit mantissa into a PS2 float + flags.
const fn pack_result(sign: bool, exp: i32, mant: u32) -> (u32, MacLaneFlags) {
    let sbit = if sign { SIGN_MASK } else { 0 };
    if exp <= 0 {
        return (sbit, MacLaneFlags { overflow: false, underflow: true, sign, zero: true });
    }
    if exp > 255 {
        return (
            sbit | MAX_MAGNITUDE,
            MacLaneFlags { overflow: true, underflow: false, sign, zero: false },
        );
    }
    let out = sbit | ((exp as u32) << 23) | (mant & MANT_MASK);
    (out, MacLaneFlags { overflow: exp == 255, underflow: false, sign, zero: false })
}
