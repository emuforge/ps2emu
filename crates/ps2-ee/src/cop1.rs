//! COP1: the Emotion Engine's single-precision floating-point unit (FPU).
//!
//! Covers:
//! - 32 single-precision floating-point registers (`f0`..`f31`), the FPU
//!   accumulator (`acc`) used by `ADDA.S`/`SUBA.S`/`MULA.S`/`MADD.S`/`MSUB.S`/
//!   `MADDA.S`/`MSUBA.S`, and control registers `fcr0` and `fcr31` (ps2tek,
//!   "EE COP1 Registers", "EE Instruction Decoding").
//! - The PlayStation 2 single-precision floating-point format (ps2tek, "EE
//!   COP1 Floating Point Format"):
//!   - No NaNs or Infinities: exponent `255` (`0xFF`) is treated as a normal
//!     finite value `(s ? -1 : 1) * 2^(255 - 127) * (1.mantissa)`, and overflow
//!     clamps to maximum magnitude (`0x7FFF_FFFF` / `0xFFFF_FFFF`).
//!   - No denormals: exponent `0` is flushed to signed zero on input and on
//!     underflow.
//!   - Rounding is always forced to round-toward-zero (truncation).
//!     Note: ps2tek ("EE COP1 Floating Point Format") notes that hardware has
//!     a poorly understood quirk where the least-significant bit can vary after
//!     rounding (not known; ps2autotests `cpu/` will test it).
//!
//! All arithmetic is implemented in pure integer math (`u64`/`u128`) so that
//! results are deterministic across host CPUs and independent of host IEEE 754
//! NaN/denormal/rounding behaviour.

use forge_state::state_struct;

/// `FCR31` condition flag bit `C` (bit 23; MIPS IV Instruction Set Rev 3.2,
/// Figure B-12 / B-13).
pub const FCR31_COND: u32 = 1 << 23;

/// Maximum positive PS2 single-precision float (`exp = 255`, `mantissa = 0x7FFFFF`).
pub const MAX_POS_BITS: u32 = 0x7FFF_FFFF;
/// Maximum negative PS2 single-precision float (`exp = 255`, `mantissa = 0x7FFFFF`).
pub const MAX_NEG_BITS: u32 = 0xFFFF_FFFF;

/// COP1 register file and control state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cop1 {
    /// 32 single-precision FPRs (`f0`..`f31`), stored as raw 32-bit patterns.
    pub fpr: [u32; 32],
    /// Single-precision accumulator used by `ADDA.S`, `SUBA.S`, `MULA.S`,
    /// `MADD.S`, `MSUB.S`, `MADDA.S` and `MSUBA.S` (ps2tek, "EE Instruction
    /// Decoding").
    pub acc: u32,
    /// `fcr0` - FPU implementation and revision register (ps2tek, "EE COP1
    /// Registers"). Exact PS2 R5900 reset value is not known (TX79 Ch. 10
    /// covers the optional IEEE-754 double-precision FPU; `ps2autotests` `cpu/`
    /// settles it).
    pub fcr0: u32,
    /// `fcr31` - FPU control/status register (ps2tek, "EE COP1 Registers";
    /// MIPS IV Instruction Set Rev 3.2, Section B.3.5).
    pub fcr31: u32,
}

state_struct!(Cop1 { fpr, acc, fcr0, fcr31 });

impl Cop1 {
    /// Resets COP1 registers to zero.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Reads an FPU control register (`CFC1`).
    #[must_use]
    pub const fn read_ctrl(&self, fs: u8) -> u32 {
        match fs {
            0 => self.fcr0,
            31 => self.fcr31,
            _ => 0,
        }
    }

    /// Writes an FPU control register (`CTC1`). `fcr0` is read-only (MIPS IV
    /// Instruction Set Rev 3.2, Section B.3.4).
    pub const fn write_ctrl(&mut self, fs: u8, value: u32) {
        if fs == 31 {
            self.fcr31 = value;
        }
    }

    /// Returns the condition flag `C` from `fcr31` (bit 23).
    #[must_use]
    pub const fn condition(&self) -> bool {
        (self.fcr31 & FCR31_COND) != 0
    }

    /// Sets or clears the condition flag `C` in `fcr31` (bit 23).
    pub const fn set_condition(&mut self, cond: bool) {
        if cond {
            self.fcr31 |= FCR31_COND;
        } else {
            self.fcr31 &= !FCR31_COND;
        }
    }
}

/// Unpacks a PS2 float into `(sign, biased_exp, significand_24)`.
///
/// Denormals (`exp == 0`) are flushed to signed zero `(sign, 0, 0)` (ps2tek,
/// "EE COP1 Floating Point Format"). Exponent `255` is unpacked as a normal
/// finite exponent.
#[inline]
const fn unpack(bits: u32) -> (bool, i32, u32) {
    let sign = (bits >> 31) != 0;
    let exp = ((bits >> 23) & 0xFF) as i32;
    if exp == 0 { (sign, 0, 0) } else { (sign, exp, (1u32 << 23) | (bits & 0x007F_FFFF)) }
}

/// Packs `(sign, biased_exp, normalized_sig_24)` back into a PS2 float,
/// clamping overflow (`exp >= 256`) to max magnitude and flushing underflow
/// (`exp <= 0`) to signed zero (ps2tek, "EE COP1 Floating Point Format").
#[inline]
const fn pack(sign: bool, exp: i32, sig: u32) -> u32 {
    let sign_bit = if sign { 0x8000_0000 } else { 0 };
    if sig == 0 || exp <= 0 {
        return sign_bit;
    }
    if exp >= 256 {
        return sign_bit | MAX_POS_BITS;
    }
    sign_bit | ((exp as u32) << 23) | (sig & 0x007F_FFFF)
}

/// Flushes a denormal PS2 float to signed zero, leaving normal values intact.
#[must_use]
pub const fn flush_denormal(bits: u32) -> u32 {
    if (bits & 0x7F80_0000) == 0 { bits & 0x8000_0000 } else { bits }
}

/// Exact integer square root `floor(sqrt(n))` for `u64`.
const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut bit = 1u64 << ((63 - n.leading_zeros()) & !1);
    let mut rem = n;
    let mut res = 0u64;
    while bit != 0 {
        let sum = res + bit;
        if rem >= sum {
            rem -= sum;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    res
}

/// Adds two PS2 single-precision floats using round-toward-zero, no denormals,
/// and clamping on overflow (ps2tek, "EE COP1 Floating Point Format").
#[must_use]
pub const fn add(a: u32, b: u32) -> u32 {
    let (sa, ea, ma) = unpack(a);
    let (sb, eb, mb) = unpack(b);

    if ma == 0 && mb == 0 {
        return if sa && sb { 0x8000_0000 } else { 0 };
    }
    if ma == 0 {
        return pack(sb, eb, mb);
    }
    if mb == 0 {
        return pack(sa, ea, ma);
    }

    // Order so |a| >= |b|.
    let (sa, ea, ma, sb, eb, mb) = if ea < eb || (ea == eb && ma < mb) {
        (sb, eb, mb, sa, ea, ma)
    } else {
        (sa, ea, ma, sb, eb, mb)
    };

    let diff = (ea - eb) as u32;
    let ma_ext = (ma as u128) << 64;
    let mb_ext = if diff < 64 { ((mb as u128) << 64) >> diff } else { 1u128 };

    if sa == sb {
        let sum = ma_ext + mb_ext;
        if sum >= (1u128 << 88) {
            pack(sa, ea + 1, (sum >> 65) as u32)
        } else {
            pack(sa, ea, (sum >> 64) as u32)
        }
    } else {
        let rem = ma_ext - mb_ext;
        if rem == 0 {
            return 0;
        }
        let msb = 127 - rem.leading_zeros() as i32;
        let shift = 87 - msb;
        let norm = rem << shift;
        pack(sa, ea - shift, (norm >> 64) as u32)
    }
}

/// Subtracts `b` from `a` (`a + (-b)`) in PS2 single-precision format.
#[must_use]
pub const fn sub(a: u32, b: u32) -> u32 {
    add(a, b ^ 0x8000_0000)
}

/// Multiplies two PS2 single-precision floats using round-toward-zero, no
/// denormals, and clamping on overflow (ps2tek, "EE COP1 Floating Point Format").
#[must_use]
pub const fn mul(a: u32, b: u32) -> u32 {
    let (sa, ea, ma) = unpack(a);
    let (sb, eb, mb) = unpack(b);
    let sign = sa ^ sb;
    if ma == 0 || mb == 0 {
        return if sign { 0x8000_0000 } else { 0 };
    }
    let prod = (ma as u64) * (mb as u64);
    let mut exp = ea + eb - 127;
    let sig = if prod >= (1u64 << 47) {
        exp += 1;
        (prod >> 24) as u32
    } else {
        (prod >> 23) as u32
    };
    pack(sign, exp, sig)
}

/// Divides `a` by `b` in PS2 single-precision format.
///
/// Division by zero clamps to maximum magnitude with sign `sa ^ sb` (no NaNs
/// or Infinities exist on PS2; ps2tek, "EE COP1 Floating Point Format").
/// Exact `0.0 / 0.0` result on PS2 hardware is not known (`ps2autotests` `cpu/`
/// settles it).
#[must_use]
pub const fn div(a: u32, b: u32) -> u32 {
    let (sa, ea, ma) = unpack(a);
    let (sb, eb, mb) = unpack(b);
    let sign = sa ^ sb;
    if mb == 0 {
        return if sign { MAX_NEG_BITS } else { MAX_POS_BITS };
    }
    if ma == 0 {
        return if sign { 0x8000_0000 } else { 0 };
    }
    let mut exp = ea - eb + 127;
    let sig = if ma >= mb {
        (((ma as u64) << 23) / (mb as u64)) as u32
    } else {
        exp -= 1;
        (((ma as u64) << 24) / (mb as u64)) as u32
    };
    pack(sign, exp, sig)
}

/// Square root of a PS2 single-precision float.
///
/// Because PS2 has no NaNs (ps2tek, "EE COP1 Floating Point Format"), this
/// computes `sqrt(|a|)` with a positive sign; whether PS2 hardware returns `+0`
/// or `sqrt(|a|)` for negative non-zero inputs is not known (`ps2autotests`
/// `cpu/` settles it).
#[must_use]
pub const fn sqrt(a: u32) -> u32 {
    let (_sa, ea, ma) = unpack(a);
    if ma == 0 {
        return 0;
    }
    let unbiased = ea - 127;
    let res_exp = unbiased.div_euclid(2) + 127;
    let radicand = if (unbiased & 1) == 0 { (ma as u64) << 23 } else { (ma as u64) << 24 };
    let sig = isqrt_u64(radicand) as u32;
    pack(false, res_exp, sig)
}

/// Reciprocal square root (`1.0 / sqrt(fs)`) in PS2 single-precision format
/// (MIPS IV Instruction Set Rev 3.2, p. B-84, `RSQRT.S`).
///
/// Note: whether the PS2 R5900 takes two operands (`fs / sqrt(ft)`) instead of
/// MIPS IV's single operand (`1.0 / sqrt(fs)`) is not known (`ps2autotests`
/// `cpu/` settles it).
#[must_use]
pub const fn rsqrt(fs: u32) -> u32 {
    div(0x3F80_0000, sqrt(fs))
}

/// `ABS.S`: clears the sign bit (MIPS IV Instruction Set Rev 3.2, `ABS.fmt`).
#[must_use]
pub const fn abs(a: u32) -> u32 {
    a & 0x7FFF_FFFF
}

/// `NEG.S`: inverts the sign bit (MIPS IV Instruction Set Rev 3.2, `NEG.fmt`).
#[must_use]
pub const fn neg(a: u32) -> u32 {
    a ^ 0x8000_0000
}

/// Converts a PS2 float to a total-order signed integer key where `-0.0 == +0.0`
/// (denormals flushed to zero, no NaNs; ps2tek, "EE COP1 Floating Point Format").
#[inline]
const fn ordered_key(bits: u32) -> i32 {
    let f = flush_denormal(bits);
    if (f & 0x7FFF_FFFF) == 0 {
        return 0;
    }
    if (f & 0x8000_0000) != 0 { -((f & 0x7FFF_FFFF) as i32) } else { f as i32 }
}

/// `C.EQ.S`: equality comparison (`-0.0 == +0.0`).
#[must_use]
pub const fn cmp_eq(a: u32, b: u32) -> bool {
    ordered_key(a) == ordered_key(b)
}

/// `C.LT.S`: strictly less-than comparison (`-0.0 == +0.0`).
#[must_use]
pub const fn cmp_lt(a: u32, b: u32) -> bool {
    ordered_key(a) < ordered_key(b)
}

/// `C.LE.S`: less-than-or-equal comparison (`-0.0 == +0.0`).
#[must_use]
pub const fn cmp_le(a: u32, b: u32) -> bool {
    ordered_key(a) <= ordered_key(b)
}

/// `MAX.S`: returns the larger of two PS2 floats (no NaNs; ps2tek, "EE
/// Instruction Decoding" `FPU.S` & "EE COP1 Floating Point Format").
#[must_use]
pub const fn max(a: u32, b: u32) -> u32 {
    if ordered_key(a) >= ordered_key(b) { a } else { b }
}

/// `MIN.S`: returns the smaller of two PS2 floats.
#[must_use]
pub const fn min(a: u32, b: u32) -> u32 {
    if ordered_key(a) <= ordered_key(b) { a } else { b }
}

/// `CVT.W.S`: converts a PS2 float to a 32-bit signed integer with
/// round-toward-zero (truncation), clamping out-of-range values to
/// `i32::MAX` / `i32::MIN` (ps2tek, "EE COP1 Floating Point Format"; MIPS IV
/// Instruction Set Rev 3.2, `CVT.W.S`).
#[must_use]
pub const fn cvt_w_s(a: u32) -> u32 {
    let (sign, ea, ma) = unpack(a);
    if ma == 0 {
        return 0;
    }
    let unbiased = ea - 127;
    if unbiased < 0 {
        return 0;
    }
    if unbiased >= 31 {
        return if sign { i32::MIN as u32 } else { i32::MAX as u32 };
    }
    let mag = if unbiased >= 23 { ma << (unbiased - 23) } else { ma >> (23 - unbiased) };
    if sign { (-(mag as i32)) as u32 } else { mag }
}

/// `CVT.S.W`: converts a 32-bit signed integer to a PS2 single-precision float,
/// truncating toward zero when `|x| >= 2^24` (ps2tek, "EE COP1 Floating Point
/// Format"; MIPS IV Instruction Set Rev 3.2, `CVT.S.W`).
#[must_use]
pub const fn cvt_s_w(bits: u32) -> u32 {
    let v = bits as i32;
    if v == 0 {
        return 0;
    }
    let sign = v < 0;
    let mag = v.unsigned_abs();
    let msb = 31 - mag.leading_zeros() as i32;
    let exp = msb + 127;
    let sig = if msb > 23 { mag >> (msb - 23) } else { mag << (23 - msb) };
    pack(sign, exp, sig)
}
