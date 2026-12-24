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
//! - Rounding mode is always round-towards-zero. FMAC addition uses a finite
//!   alignment shifter with 1 guard bit and no sticky borrow (`diff >= 25`
//!   shifts the smaller significand to zero), confirmed by `ps2autotests`
//!   (`97469ff`) `vu/games/triace.elf` and `vu/lower/efu.elf`.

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

/// Adds two PS2 floats with finite-shifter round-towards-zero semantics.
///
/// Uses a 1-guard-bit alignment shifter with no sticky borrow (`diff >= 25`
/// shifts the smaller significand to zero), matching `ps2autotests` (`97469ff`)
/// `vu/games/triace.elf` (`0x42546666 + 0xB3E2A618 == 0x42546666`) and
/// `vu/lower/efu.elf` (`ESUM`, `ESADD`, `EATAN`, `EEXP`, `ESIN`).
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
    let ma = (1u32 << 23) | (a & MANT_MASK);
    let mb = (1u32 << 23) | (b & MANT_MASK);

    // Order operands so `big` has the larger (or equal) magnitude.
    let (s_big, e_big, m_big, s_small, e_small, m_small) =
        if (ea, ma) >= (eb, mb) { (sa, ea, ma, sb, eb, mb) } else { (sb, eb, mb, sa, ea, ma) };

    let diff = (e_big - e_small) as u32;
    let ma_s = m_big << 1;
    let mb_s = if diff < 32 { (m_small << 1) >> diff } else { 0 };
    if s_big == s_small {
        let sum = ma_s + mb_s;
        let (exp, mant) = if sum >= (1u32 << 25) {
            (e_big + 1, (sum >> 2) & MANT_MASK)
        } else {
            (e_big, (sum >> 1) & MANT_MASK)
        };
        pack_result(s_big, exp, mant)
    } else {
        if diff == 0 && m_big == m_small {
            return (
                POS_ZERO,
                MacLaneFlags { overflow: false, underflow: false, sign: false, zero: true },
            );
        }
        let mut res = ma_s - mb_s;
        let shift = res.leading_zeros().saturating_sub(7);
        res <<= shift;
        let exp = e_big - (shift as i32);
        let mant = (res >> 1) & MANT_MASK;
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

/// VU1's EFU multiplier: a radix-4 Booth multiplier with `b` recoded, whose last adder leaves
/// out the low 9 columns of the two words that it adds. Their carry is lost.
///
/// Rests on the 96 results of `EATAN`, `EATANxy`, `EATANxz`, `EEXP`, `ESADD` and `ESIN` in
/// `ps2autotests` (`97469ff`) `vu/lower/efu.elf`. Few of them depend on the lost carry: `docs/hw/vu.md`.
#[must_use]
pub(crate) fn efu_mul(a: u32, b: u32) -> u32 {
    let sign_bit = (a ^ b) & SIGN_MASK;
    let ea = ((a >> 23) & 0xFF) as i32;
    let eb = ((b >> 23) & 0xFF) as i32;
    if ea == 0 || eb == 0 {
        return sign_bit;
    }
    let ma = (1u32 << 23) | (a & MANT_MASK);
    let mb = (1u32 << 23) | (b & MANT_MASK);
    let total = u64::from(ma) * u64::from(mb) - u64::from(efu_mul_lost(ma, mb));

    let mut exp = ea + eb - 127;
    let sig = if total >= (1u64 << 47) {
        exp += 1;
        (total >> 24) as u32
    } else {
        (total >> 23) as u32
    };
    if exp <= 0 {
        return sign_bit;
    }
    if exp > 255 {
        return sign_bit | MAX_MAGNITUDE;
    }
    sign_bit | ((exp as u32) << 23) | (sig & MANT_MASK)
}

/// What the last two words of [`efu_mul`]'s adder tree hold in their low 9 columns.
///
/// Only the Booth rows 0 to 4 and their carry-ins reach these columns, so the other eight rows
/// are zeros here.
const fn efu_mul_lost(ma: u32, mb: u32) -> u32 {
    const LOW: u32 = 0x1FF;
    let mut row = [0u32; 5];
    let mut carry_in = 0;
    let mut i = 0;
    while i < 5 {
        let digit = ((mb << 1) >> (2 * i)) & 7;
        let size = match digit {
            0 | 7 => 0,
            3 | 4 => ma << 1,
            _ => ma,
        };
        let negative = digit >= 4 && digit != 7;
        // A negative row is the complement. Its +1 stands in the free low columns of the next row.
        row[i] = ((if negative { !size } else { size }) << (2 * i)) | carry_in;
        carry_in = if negative { 1 << (2 * i) } else { 0 };
        i += 1;
    }
    let (s, c) = full_adders(row[0], row[1], row[2]);
    let (s, c) = full_adders(s, c, row[3]);
    let (s, c) = full_adders(s, c, carry_in);
    let (s, c) = full_adders(s, c, 0);
    let (s, c) = full_adders(s, c, row[4]);
    let (s, c) = full_adders(s, c, 0);
    (s & LOW) + (c & LOW)
}

/// A full adder in each column: three words to a sum word and a carry word.
const fn full_adders(a: u32, b: u32, c: u32) -> (u32, u32) {
    (a ^ b ^ c, ((a & b) | (a & c) | (b & c)) << 1)
}

/// VU1 EFU divider (`num / den`): the 25 digits of [`efu_quotient`], without the last one when the
/// quotient of the mantissas is 1 or more.
///
/// It gives every quotient of `ps2autotests` (`97469ff`) `vu/lower/efu.elf`. The design is chosen
/// to fit those results, not documented: `docs/hw/vu.md`.
#[must_use]
pub(crate) const fn efu_div(num: u32, den: u32) -> u32 {
    let sign_bit = (num ^ den) & SIGN_MASK;
    let ea = ((num >> 23) & 0xFF) as i32;
    let eb = ((den >> 23) & 0xFF) as i32;
    if eb == 0 {
        return sign_bit | MAX_MAGNITUDE;
    }
    if ea == 0 {
        return sign_bit;
    }
    let digits = efu_quotient((1 << 23) | (num & MANT_MASK), (1 << 23) | (den & MANT_MASK));
    let over = digits >> 24;
    let q = digits >> over;
    let exp = ea - eb + 126 + over as i32;
    if exp <= 0 {
        return sign_bit;
    }
    if exp > 255 {
        return sign_bit | MAX_MAGNITUDE;
    }
    sign_bit | ((exp as u32) << 23) | (q & MANT_MASK)
}

/// `num * 2^24 / den` for two 24-bit mantissas, as 25 radix-2 digits of -1, 0 or 1.
///
/// The remainder is a sum word and a carry word with 30 fraction bits. A digit is chosen from the
/// top three bits of both, added, and the OR of the next bit of each (Matsubara, Toshiba,
/// EP 0717350, Fig. 8). Three digits are made in a clock, the first clock makes the last two of its
/// three. The adder of the remainder adds 0 for a digit 0. The words that the later digits of the
/// clock are chosen from stay as they are for it.
pub(crate) const fn efu_quotient(num: u32, den: u32) -> u32 {
    let divisor = den << 6;
    let (mut sum, mut carry) = (num << 5, 0u32);
    let (mut sum_ahead, mut carry_ahead) = (sum, carry);
    let mut quotient = 0u32;
    let mut place = 0;
    while place < 25 {
        if place % 3 == 2 {
            (sum_ahead, carry_ahead) = (sum, carry);
        }
        (sum, carry) = (sum << 1, carry << 1);
        (sum_ahead, carry_ahead) = (sum_ahead << 1, carry_ahead << 1);
        let top = (sum_ahead & 0xE000_0000).wrapping_add(carry_ahead & 0xE000_0000);
        let estimate = (top | ((sum_ahead | carry_ahead) & 0x1000_0000)) as i32;
        quotient <<= 1;
        let multiple = if estimate > 0 {
            quotient += 1;
            divisor.wrapping_neg()
        } else if estimate < -0x2000_0000 {
            quotient -= 1;
            divisor
        } else {
            0
        };
        (sum, carry) = full_adders(sum, carry, multiple);
        if multiple != 0 {
            (sum_ahead, carry_ahead) = full_adders(sum_ahead, carry_ahead, multiple);
        }
        place += 1;
    }
    quotient
}

/// VU1 EFU square root (`sqrt(|val|)`) in pure integer arithmetic.
///
/// Uses a 49-bit radicand: even unbiased exponents compute `isqrt(m << 25)`
/// with round-to-nearest-even, while odd unbiased exponents compute
/// `isqrt(m << 24)` truncated, matching all 32 `ESQRT` and `ELENG` outputs in
/// `ps2autotests` (`97469ff`) `vu/lower/efu.elf`.
#[must_use]
pub(crate) const fn efu_sqrt(val: u32) -> u32 {
    let ea = ((val >> 23) & 0xFF) as i32;
    if ea == 0 {
        return POS_ZERO;
    }
    let ma = ((1u32 << 23) | (val & MANT_MASK)) as u64;
    let unbiased = ea - 127;
    let mut res_exp = unbiased.div_euclid(2) + 127;
    let sig = if (unbiased & 1) == 0 {
        let rad = ma << 25;
        let s2 = rad.isqrt();
        let rem = rad - s2 * s2;
        let mut sig = (s2 >> 1) as u32;
        if (s2 & 1) != 0 && (rem > 0 || (s2 & 2) != 0) {
            sig += 1;
            if sig >= (1u32 << 24) {
                sig >>= 1;
                res_exp += 1;
            }
        }
        sig
    } else {
        (ma << 24).isqrt() as u32
    };
    ((res_exp as u32) << 23) | (sig & MANT_MASK)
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
