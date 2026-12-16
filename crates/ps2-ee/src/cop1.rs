//! COP1: the Emotion Engine's single-precision floating-point unit (FPU).
//!
//! Covers:
//! - 32 single-precision floating-point registers (`f0`..`f31`), the FPU
//!   accumulator (`acc`) used by `ADDA.S`/`SUBA.S`/`MULA.S`/`MADD.S`/`MSUB.S`/
//!   `MADDA.S`/`MSUBA.S`, and control registers `fcr0` (`0x0000_2E30`, aliased
//!   across `fcr0..=fcr15`) and `fcr31` (`0x0100_0001` reset, aliased across
//!   `fcr16..=fcr31`) (ps2tek, "EE COP1 Registers", "EE Instruction Decoding";
//!   `ps2autotests` `97469ff` `cpu/ee_fpu/{fcr,transfer}.elf`).
//! - The PlayStation 2 single-precision floating-point format (ps2tek, "EE
//!   COP1 Floating Point Format"; `ps2autotests` `97469ff`
//!   `cpu/ee_fpu/{arithmetic,muldiv,sqrt}.elf`):
//!   - No NaNs or Infinities: exponent `255` (`0xFF`) is treated as a normal
//!     finite value `(s ? -1 : 1) * 2^(255 - 127) * (1.mantissa)`, and overflow
//!     clamps to maximum magnitude (`0x7FFF_FFFF` / `0xFFFF_FFFF`).
//!   - No denormals: exponent `0` is flushed to signed zero on input and on
//!     underflow.
//!   - FMAC operations (`ADD`/`SUB`/`MUL`/`MADD`/`MSUB` and accumulator forms)
//!     truncate toward zero with a finite alignment shifter (no sticky borrow on
//!     large exponent differences), unclamped multiply-add intermediate
//!     exponents, and the PS2 radix-4 Booth bit-0 carry omission on `MUL`; they
//!     update `FCR31` overflow/underflow flags (`O`/`U`, sticky `SO`/`SU`).
//!   - FDIV operations (`DIV`/`SQRT`/`RSQRT`) round `DIV` and `SQRT` to nearest
//!     even (`RSQRT` computes `fs * (1.0 / sqrt(|ft|))` with truncation on the
//!     final multiply), and update `FCR31` invalid/divide-by-zero flags
//!     (`I`/`D`, sticky `SI`/`SD`).
//!
//! All arithmetic is implemented in pure integer math (`u64`/`u128`) so that
//! results are deterministic across host CPUs and independent of host IEEE 754
//! NaN/denormal/rounding behaviour.

use forge_state::state_struct;

/// Power-on value of `FCR0` (`Imp = 0x2E`, `Rev = 0x30`; observed on console in
/// `ps2autotests` `97469ff` `cpu/ee_fpu/fcr.elf`).
pub const FCR0_RESET: u32 = 0x0000_2E30;

/// Power-on and hardwired-1 bit mask of `FCR31`: `FS = 1` (bit 24, flush to
/// zero) and `RM = 01` (bit 0, round toward zero), observed on console in
/// `ps2autotests` `97469ff` `cpu/ee_fpu/{fcr,transfer}.elf`.
pub const FCR31_RESET: u32 = 0x0100_0001;

/// `FCR31` condition flag bit `C` (bit 23; MIPS IV Instruction Set Rev 3.2,
/// Figure B-12 / B-13).
pub const FCR31_COND: u32 = 1 << 23;
/// `FCR31` invalid operation flag `I` (bit 17; `ps2autotests` `fcr.elf`).
pub const FCR31_I: u32 = 1 << 17;
/// `FCR31` divide-by-zero flag `D` (bit 16; `ps2autotests` `fcr.elf`).
pub const FCR31_D: u32 = 1 << 16;
/// `FCR31` overflow flag `O` (bit 15; `ps2autotests` `fcr.elf`).
pub const FCR31_O: u32 = 1 << 15;
/// `FCR31` underflow flag `U` (bit 14; `ps2autotests` `fcr.elf`).
pub const FCR31_U: u32 = 1 << 14;
/// `FCR31` sticky invalid operation flag `SI` (bit 6; `ps2autotests` `fcr.elf`).
pub const FCR31_SI: u32 = 1 << 6;
/// `FCR31` sticky divide-by-zero flag `SD` (bit 5; `ps2autotests` `fcr.elf`).
pub const FCR31_SD: u32 = 1 << 5;
/// `FCR31` sticky overflow flag `SO` (bit 4; `ps2autotests` `fcr.elf`).
pub const FCR31_SO: u32 = 1 << 4;
/// `FCR31` sticky underflow flag `SU` (bit 3; `ps2autotests` `fcr.elf`).
pub const FCR31_SU: u32 = 1 << 3;
/// Mask of non-sticky cause flags (`I | D | O | U`, bits 17..=14).
pub const FCR31_CAUSE_MASK: u32 = FCR31_I | FCR31_D | FCR31_O | FCR31_U;
/// Mask of sticky flags (`SI | SD | SO | SU`, bits 6..=3).
pub const FCR31_STICKY_MASK: u32 = FCR31_SI | FCR31_SD | FCR31_SO | FCR31_SU;
/// Writable bits of `FCR31` on `CTC1` (`C`, `I`/`D`/`O`/`U`, `SI`/`SD`/`SO`/`SU`;
/// writing `0xFFFF_FFFF` reads back `0x0183_C079` in `ps2autotests` `transfer.elf`).
pub const FCR31_WRITABLE_MASK: u32 = FCR31_COND | FCR31_CAUSE_MASK | FCR31_STICKY_MASK;

/// Maximum positive PS2 single-precision float (`exp = 255`, `mantissa = 0x7FFFFF`).
pub const MAX_POS_BITS: u32 = 0x7FFF_FFFF;
/// Maximum negative PS2 single-precision float (`exp = 255`, `mantissa = 0x7FFFFF`).
pub const MAX_NEG_BITS: u32 = 0xFFFF_FFFF;

/// COP1 register file and control state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cop1 {
    /// 32 single-precision FPRs (`f0`..`f31`), stored as raw 32-bit patterns.
    pub fpr: [u32; 32],
    /// Single-precision accumulator used by `ADDA.S`, `SUBA.S`, `MULA.S`,
    /// `MADD.S`, `MSUB.S`, `MADDA.S` and `MSUBA.S` (ps2tek, "EE Instruction
    /// Decoding").
    pub acc: u32,
    /// `fcr0` - FPU implementation and revision register (`0x0000_2E30`,
    /// aliased across `fcr0..=fcr15`; `ps2autotests` `97469ff` `fcr.elf`).
    pub fcr0: u32,
    /// `fcr31` - FPU control/status register (`0x0100_0001` at reset, aliased
    /// across `fcr16..=fcr31`; `ps2autotests` `97469ff` `{fcr,transfer}.elf`).
    pub fcr31: u32,
}

state_struct!(Cop1 { fpr, acc, fcr0, fcr31 });

impl Default for Cop1 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cop1 {
    /// Creates COP1 in its power-on reset state (`fcr0 = 0x0000_2E30`,
    /// `fcr31 = 0x0100_0001`; `ps2autotests` `97469ff` `cpu/ee_fpu/fcr.elf`).
    #[must_use]
    pub const fn new() -> Self {
        Self { fpr: [0; 32], acc: 0, fcr0: FCR0_RESET, fcr31: FCR31_RESET }
    }

    /// Resets COP1 registers to their power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Reads an FPU control register (`CFC1`): `0..=15` alias `fcr0`, and
    /// `16..=31` alias `fcr31` (`ps2autotests` `97469ff` `cpu/ee_fpu/fcr.elf`).
    #[must_use]
    pub const fn read_ctrl(&self, fs: u8) -> u32 {
        if fs < 16 { self.fcr0 } else { self.fcr31 }
    }

    /// Writes an FPU control register (`CTC1`): `0..=15` (`fcr0`) are
    /// read-only, and `16..=31` alias `fcr31` with hardwired `FS = 1` and
    /// `RM = 01` (`ps2autotests` `97469ff` `cpu/ee_fpu/{fcr,transfer}.elf`).
    pub const fn write_ctrl(&mut self, fs: u8, value: u32) {
        if fs >= 16 {
            self.fcr31 = (value & FCR31_WRITABLE_MASK) | FCR31_RESET;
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

    /// Updates `FCR31` flags after an FMAC operation (`O`/`U` cause bits and
    /// `SO`/`SU` sticky bits; `ps2autotests` `97469ff` `cpu/ee_fpu/fcr.elf`).
    pub const fn set_fmac_flags(&mut self, overflow: bool, underflow: bool) {
        self.fcr31 &= !FCR31_CAUSE_MASK;
        if overflow {
            self.fcr31 |= FCR31_O | FCR31_SO;
        } else if underflow {
            self.fcr31 |= FCR31_U | FCR31_SU;
        }
    }

    /// Updates `FCR31` flags after an FDIV operation (`I`/`D` cause bits and
    /// `SI`/`SD` sticky bits; `ps2autotests` `97469ff` `cpu/ee_fpu/fcr.elf`).
    pub const fn set_fdiv_flags(&mut self, invalid: bool, div_zero: bool) {
        self.fcr31 &= !FCR31_CAUSE_MASK;
        if invalid {
            self.fcr31 |= FCR31_I | FCR31_SI;
        } else if div_zero {
            self.fcr31 |= FCR31_D | FCR31_SD;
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
/// returning `(bits, overflow, underflow)`.
///
/// Overflow (`exp >= 256`) clamps to max magnitude (`0x7FFF_FFFF` /
/// `0xFFFF_FFFF`) and flags overflow; underflow (`sig != 0 && exp <= 0`)
/// flushes to signed zero and flags underflow (ps2tek, "EE COP1 Floating Point
/// Format"; `ps2autotests` `97469ff` `cpu/ee_fpu/fcr.elf`).
#[inline]
const fn pack_with_flags(sign: bool, exp: i32, sig: u32) -> (u32, bool, bool) {
    let sign_bit = if sign { 0x8000_0000 } else { 0 };
    if sig == 0 {
        return (sign_bit, false, false);
    }
    if exp <= 0 {
        return (sign_bit, false, true);
    }
    if exp >= 256 {
        return (sign_bit | MAX_POS_BITS, true, false);
    }
    (sign_bit | ((exp as u32) << 23) | (sig & 0x007F_FFFF), false, false)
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

/// Adds two unpacked PS2 floats (allowing unclamped intermediate exponents for
/// `MADD`/`MSUB`), returning `(bits, overflow, underflow)`.
///
/// Alignment differences `>= 64` shift the smaller operand out to zero without
/// a sticky borrow (`ps2autotests` `97469ff` `cpu/ee_fpu/arithmetic.elf`).
const fn add_unpacked(a: (bool, i32, u32), b: (bool, i32, u32)) -> (u32, bool, bool) {
    let (sa, ea, ma) = a;
    let (sb, eb, mb) = b;
    if ma == 0 && mb == 0 {
        return (if sa && sb { 0x8000_0000 } else { 0 }, false, false);
    }
    if ma == 0 {
        return pack_with_flags(sb, eb, mb);
    }
    if mb == 0 {
        return pack_with_flags(sa, ea, ma);
    }

    // Order so |a| >= |b|.
    let (sa, ea, ma, sb, eb, mb) = if ea < eb || (ea == eb && ma < mb) {
        (sb, eb, mb, sa, ea, ma)
    } else {
        (sa, ea, ma, sb, eb, mb)
    };

    let diff = (ea - eb) as u32;
    let ma_ext = (ma as u128) << 64;
    let mb_ext = if diff < 64 { ((mb as u128) << 64) >> diff } else { 0u128 };

    if sa == sb {
        let sum = ma_ext + mb_ext;
        if sum >= (1u128 << 88) {
            pack_with_flags(sa, ea + 1, (sum >> 65) as u32)
        } else {
            pack_with_flags(sa, ea, (sum >> 64) as u32)
        }
    } else {
        let rem = ma_ext - mb_ext;
        if rem == 0 {
            return (0, false, false);
        }
        let msb = 127 - rem.leading_zeros() as i32;
        let shift = 87 - msb;
        let norm = rem << shift;
        pack_with_flags(sa, ea - shift, (norm >> 64) as u32)
    }
}

/// Multiplies two PS2 floats without clamping the intermediate exponent, used
/// by `MUL`, `MULA`, `MADD`, `MADDA`, `MSUB`, and `MSUBA`.
///
/// Models the PS2 FMAC multiplier's radix-4 Booth bit-0 carry-in omission when
/// `ft` has bit 1 set (`ps2autotests` `97469ff` `cpu/ee_fpu/muldiv.elf`:
/// `mul(1.0, 0x3FFF_FFFF) == 0x3FFF_FFFE` while `mul(0x3FFF_FFFF, 1.0) ==
/// 0x3FFF_FFFF`).
const fn mul_unpacked(a: u32, b: u32) -> (bool, i32, u32) {
    let (sa, ea, ma) = unpack(a);
    let (sb, eb, mb) = unpack(b);
    let sign = sa ^ sb;
    if ma == 0 || mb == 0 {
        return (sign, 0, 0);
    }
    let mut prod = (ma as u64) * (mb as u64);
    if (mb & 2) != 0 {
        prod -= 1;
    }
    let mut exp = ea + eb - 127;
    let sig = if prod >= (1u64 << 47) {
        exp += 1;
        (prod >> 24) as u32
    } else {
        (prod >> 23) as u32
    };
    (sign, exp, sig)
}

/// Adds two PS2 single-precision floats and returns `(bits, overflow, underflow)`.
#[must_use]
pub(crate) const fn add_with_flags(a: u32, b: u32) -> (u32, bool, bool) {
    add_unpacked(unpack(a), unpack(b))
}

/// Subtracts `b` from `a` and returns `(bits, overflow, underflow)`.
#[must_use]
pub(crate) const fn sub_with_flags(a: u32, b: u32) -> (u32, bool, bool) {
    add_with_flags(a, b ^ 0x8000_0000)
}

/// Multiplies two PS2 single-precision floats and returns `(bits, overflow, underflow)`.
#[must_use]
pub(crate) const fn mul_with_flags(a: u32, b: u32) -> (u32, bool, bool) {
    let (sign, exp, sig) = mul_unpacked(a, b);
    pack_with_flags(sign, exp, sig)
}

/// Computes `acc + a * b` with an unclamped intermediate product exponent and
/// returns `(bits, overflow, underflow)` (`ps2autotests` `97469ff`
/// `cpu/ee_fpu/muldiv.elf`).
#[must_use]
pub(crate) const fn madd_with_flags(acc: u32, a: u32, b: u32) -> (u32, bool, bool) {
    add_unpacked(unpack(acc), mul_unpacked(a, b))
}

/// Computes `acc - a * b` with an unclamped intermediate product exponent and
/// returns `(bits, overflow, underflow)` (`ps2autotests` `97469ff`
/// `cpu/ee_fpu/muldiv.elf`).
#[must_use]
pub(crate) const fn msub_with_flags(acc: u32, a: u32, b: u32) -> (u32, bool, bool) {
    let (sp, ep, mp) = mul_unpacked(a, b);
    add_unpacked(unpack(acc), (!sp, ep, mp))
}

/// Divides `a` by `b` using FDIV round-to-nearest-even and returns
/// `(bits, invalid, div_zero)` (`ps2autotests` `97469ff`
/// `cpu/ee_fpu/{fcr,muldiv}.elf`).
#[must_use]
pub(crate) const fn div_with_flags(a: u32, b: u32) -> (u32, bool, bool) {
    let (sa, ea, ma) = unpack(a);
    let (sb, eb, mb) = unpack(b);
    let sign = sa ^ sb;
    if mb == 0 {
        let bits = if sign { MAX_NEG_BITS } else { MAX_POS_BITS };
        return if ma == 0 { (bits, true, false) } else { (bits, false, true) };
    }
    if ma == 0 {
        return (if sign { 0x8000_0000 } else { 0 }, false, false);
    }
    let mut exp = ea - eb + 127;
    let num = if ma >= mb {
        (ma as u64) << 23
    } else {
        exp -= 1;
        (ma as u64) << 24
    };
    let mb64 = mb as u64;
    let mut q = num / mb64;
    let rem = num % mb64;
    if (rem << 1) > mb64 || ((rem << 1) == mb64 && (q & 1) != 0) {
        q += 1;
        if q >= (1u64 << 24) {
            q >>= 1;
            exp += 1;
        }
    }
    let (bits, _, _) = pack_with_flags(sign, exp, q as u32);
    (bits, false, false)
}

/// Square root of `|a|` using FDIV round-to-nearest-even and returns
/// `(bits, invalid, div_zero)`. Negative non-zero inputs set `invalid` and
/// return `+sqrt(|a|)` (`ps2autotests` `97469ff` `cpu/ee_fpu/{fcr,sqrt}.elf`).
#[must_use]
pub(crate) const fn sqrt_with_flags(a: u32) -> (u32, bool, bool) {
    let (sa, ea, ma) = unpack(a);
    if ma == 0 {
        return (0, false, false);
    }
    let unbiased = ea - 127;
    let mut res_exp = unbiased.div_euclid(2) + 127;
    let radicand = if (unbiased & 1) == 0 { (ma as u64) << 25 } else { (ma as u64) << 26 };
    let s2 = isqrt_u64(radicand);
    let rem = radicand - s2 * s2;
    let mut sig = (s2 >> 1) as u32;
    if (s2 & 1) != 0 && (rem > 0 || (s2 & 2) != 0) {
        sig += 1;
        if sig >= (1u32 << 24) {
            sig >>= 1;
            res_exp += 1;
        }
    }
    let (bits, _, _) = pack_with_flags(false, res_exp, sig);
    (bits, sa, false)
}

/// Reciprocal square root (`fs / sqrt(|ft|)`) returning
/// `(bits, invalid, div_zero)` (`ps2autotests` `97469ff` `cpu/ee_fpu/sqrt.elf`).
///
/// Computes `inv = div(1.0, sqrt(|ft|))` via FDIV round-to-nearest-even and
/// multiplies `fs * inv` with truncation, preserving `sign(fs)` even when `ft`
/// is negative or `-0.0`.
#[must_use]
pub(crate) const fn rsqrt_with_flags(fs: u32, ft: u32) -> (u32, bool, bool) {
    let (sa, ea, ma) = unpack(fs);
    let (sb, _eb, mb) = unpack(ft);
    if mb == 0 {
        let bits = if sa { MAX_NEG_BITS } else { MAX_POS_BITS };
        return if ma == 0 { (bits, true, false) } else { (bits, false, true) };
    }
    if ma == 0 {
        return (if sa { 0x8000_0000 } else { 0 }, sb, false);
    }
    let (root, _, _) = sqrt_with_flags(ft);
    let (inv, _, _) = div_with_flags(0x3F80_0000, root);
    let (_, ei, mi) = unpack(inv);
    let prod = (ma as u64) * (mi as u64);
    let mut exp = ea + ei - 127;
    let sig = if prod >= (1u64 << 47) {
        exp += 1;
        (prod >> 24) as u32
    } else {
        (prod >> 23) as u32
    };
    let (bits, _, _) = pack_with_flags(sa, exp, sig);
    (bits, sb, false)
}

/// Adds two PS2 single-precision floats using round-toward-zero, no denormals,
/// and clamping on overflow (ps2tek, "EE COP1 Floating Point Format").
#[must_use]
pub const fn add(a: u32, b: u32) -> u32 {
    add_with_flags(a, b).0
}

/// Subtracts `b` from `a` (`a + (-b)`) in PS2 single-precision format.
#[must_use]
pub const fn sub(a: u32, b: u32) -> u32 {
    sub_with_flags(a, b).0
}

/// Multiplies two PS2 single-precision floats using round-toward-zero, no
/// denormals, and clamping on overflow (ps2tek, "EE COP1 Floating Point Format").
#[must_use]
pub const fn mul(a: u32, b: u32) -> u32 {
    mul_with_flags(a, b).0
}

/// Computes `acc + a * b` in PS2 single-precision format without intermediate
/// exponent clamping (`ps2autotests` `97469ff` `cpu/ee_fpu/muldiv.elf`).
#[must_use]
pub const fn madd(acc: u32, a: u32, b: u32) -> u32 {
    madd_with_flags(acc, a, b).0
}

/// Computes `acc - a * b` in PS2 single-precision format without intermediate
/// exponent clamping (`ps2autotests` `97469ff` `cpu/ee_fpu/muldiv.elf`).
#[must_use]
pub const fn msub(acc: u32, a: u32, b: u32) -> u32 {
    msub_with_flags(acc, a, b).0
}

/// Divides `a` by `b` in PS2 single-precision format (`ps2autotests` `97469ff`
/// `cpu/ee_fpu/{fcr,muldiv}.elf`).
#[must_use]
pub const fn div(a: u32, b: u32) -> u32 {
    div_with_flags(a, b).0
}

/// Square root of `|a|` in PS2 single-precision format (`ps2autotests`
/// `97469ff` `cpu/ee_fpu/{fcr,sqrt}.elf`).
#[must_use]
pub const fn sqrt(a: u32) -> u32 {
    sqrt_with_flags(a).0
}

/// Two-operand reciprocal square root (`fs / sqrt(|ft|)`) in PS2
/// single-precision format (`ps2autotests` `97469ff` `cpu/ee_fpu/sqrt.elf`).
#[must_use]
pub const fn rsqrt(fs: u32, ft: u32) -> u32 {
    rsqrt_with_flags(fs, ft).0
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

/// Total-order key for `MAX.S`/`MIN.S` where `-0.0 < +0.0` (`ps2autotests`
/// `97469ff` `cpu/ee_fpu/arithmetic.elf`).
#[inline]
const fn minmax_key(bits: u32) -> i32 {
    let f = flush_denormal(bits);
    let mag = (f & 0x7FFF_FFFF) as i32;
    if (f & 0x8000_0000) != 0 { -mag - 1 } else { mag }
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

/// `MAX.S`: returns the larger of two PS2 floats, with `+0.0 > -0.0`
/// (`ps2autotests` `97469ff` `cpu/ee_fpu/arithmetic.elf`).
#[must_use]
pub const fn max(a: u32, b: u32) -> u32 {
    if minmax_key(a) >= minmax_key(b) { a } else { b }
}

/// `MIN.S`: returns the smaller of two PS2 floats, with `-0.0 < +0.0`
/// (`ps2autotests` `97469ff` `cpu/ee_fpu/arithmetic.elf`).
#[must_use]
pub const fn min(a: u32, b: u32) -> u32 {
    if minmax_key(a) <= minmax_key(b) { a } else { b }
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
    pack_with_flags(sign, exp, sig).0
}
