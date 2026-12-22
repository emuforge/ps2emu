//! R5900 MultiMedia Instructions (MMI) and secondary multiply/divide pipeline.
//!
//! Every instruction in the `MMI`, `MMI0`, `MMI1`, `MMI2` and `MMI3` tables
//! (ps2tek, "EE Instruction Decoding") is implemented from Toshiba's public
//! *TX System RISC: TX79 Core Architecture* (Rev. 2.0, Appendix B).
//!
//! Parallel multiply/divide instructions treat the 128-bit `HI` and `LO`
//! accumulators as `LO[63..0] = lo`, `LO[127..64] = lo1`, `HI[63..0] = hi`,
//! `HI[127..64] = hi1` (TX79 Rev. 2.0, Appendix B, pp. B-24..B-26, B-91..B-122).

use crate::Ee;
use crate::cop0::{ExcCode, Level1Kind};
use crate::decode::{MmiOp, Word, decode_mmi};
use crate::exec::{signed_div32, unsigned_div32};
use crate::reg::Reg128;

/// Counts leading bits identical to the sign bit (bit 31) minus 1 (TX79
/// Rev. 2.0, Appendix B, `PLZCW`, p. B-90).
#[inline]
const fn plzcw_word(w: u32) -> u32 {
    let norm = if (w & 0x8000_0000) != 0 { !w } else { w };
    norm.leading_zeros() - 1
}

/// Maps a binary operation over 16 parallel byte lanes.
#[inline]
fn map_u8(a: Reg128, b: Reg128, f: impl Fn(u8, u8) -> u8) -> Reg128 {
    let ab = a.to_bytes();
    let bb = b.to_bytes();
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = f(ab[i], bb[i]);
    }
    Reg128::from_bytes(out)
}

/// Maps a binary operation over 8 parallel halfword lanes.
#[inline]
fn map_u16(a: Reg128, b: Reg128, f: impl Fn(u16, u16) -> u16) -> Reg128 {
    let ah = a.to_u16s();
    let bh = b.to_u16s();
    let mut out = [0u16; 8];
    for i in 0..8 {
        out[i] = f(ah[i], bh[i]);
    }
    Reg128::from_u16s(out)
}

/// Maps a binary operation over 4 parallel word lanes.
#[inline]
fn map_u32(a: Reg128, b: Reg128, f: impl Fn(u32, u32) -> u32) -> Reg128 {
    let aw = a.to_u32s();
    let bw = b.to_u32s();
    let mut out = [0u32; 4];
    for i in 0..4 {
        out[i] = f(aw[i], bw[i]);
    }
    Reg128::from_u32s(out)
}

/// Saturates a signed 64-bit value to `i32` and sign-extends back to `u64`
/// (TX79 Rev. 2.0, Appendix B, `PMFHL.SLW`, p. B-102).
#[inline]
const fn sat_i64_to_i32_sext64(v: i64) -> u64 {
    let clamped = if v > i32::MAX as i64 {
        i32::MAX as i64
    } else if v < i32::MIN as i64 {
        i32::MIN as i64
    } else {
        v
    };
    clamped as u64
}

/// Saturates a signed 32-bit value to `i16` (TX79 Rev. 2.0, Appendix B,
/// `PMFHL.SH`, pp. B-103..B-104).
#[inline]
const fn sat_i32_to_i16(v: i32) -> u16 {
    if v > i16::MAX as i32 {
        i16::MAX as u16
    } else if v < i16::MIN as i32 {
        i16::MIN as u16
    } else {
        v as i16 as u16
    }
}

/// Borrowed subset of EE register state accessed by `op == 0x1C` (`MMI`)
/// instructions, shared by both the exact interpreter and `ps2-ee-jit`.
pub struct MmiRegs<'a> {
    /// 32 general-purpose 128-bit registers (`gpr[0]` is hardwired zero).
    pub gpr: &'a mut [Reg128; 32],
    /// Primary 64-bit `HI` accumulator.
    pub hi: u64,
    /// Primary 64-bit `LO` accumulator.
    pub lo: u64,
    /// Secondary 64-bit `HI1` accumulator.
    pub hi1: u64,
    /// Secondary 64-bit `LO1` accumulator.
    pub lo1: u64,
    /// Funnel shift amount (`SA`, byte count `0..=15`).
    pub sa: u32,
}

impl MmiRegs<'_> {
    #[inline]
    const fn gpr128(&self, idx: usize) -> Reg128 {
        if idx == 0 { Reg128::ZERO } else { self.gpr[idx] }
    }

    #[inline]
    const fn set_gpr128(&mut self, idx: usize, val: Reg128) {
        if idx != 0 {
            self.gpr[idx] = val;
        }
    }

    #[inline]
    const fn gpr_u64(&self, idx: usize) -> u64 {
        if idx == 0 { 0 } else { self.gpr[idx].lo }
    }

    #[inline]
    const fn gpr_u32(&self, idx: usize) -> u32 {
        self.gpr_u64(idx) as u32
    }

    #[inline]
    const fn gpr_i32(&self, idx: usize) -> i32 {
        self.gpr_u32(idx) as i32
    }

    #[inline]
    const fn set_gpr_u64(&mut self, idx: usize, val: u64) {
        if idx != 0 {
            self.gpr[idx].lo = val;
        }
    }

    /// Executes an already-decoded [`MmiOp`] against this register state.
    /// Returns `false` if the `sa` sub-encoding is reserved (`PMFHL`/`PMTHL`).
    pub fn exec_decoded(&mut self, mmi: MmiOp, word: Word) -> bool {
        let rs = word.rs();
        let rt = word.rt();
        let rd = word.rd();
        let sa = word.sa();

        match mmi {
            // --- Scalar / Pipeline 1 multiply, divide, and multiply-add ---
            // TX79 Rev. 2.0, pp. B-7..B-26.
            MmiOp::Madd => {
                let acc = ((self.hi as u32 as u64) << 32) | (self.lo as u32 as u64);
                let prod = i64::from(self.gpr_i32(rs)).wrapping_mul(i64::from(self.gpr_i32(rt)));
                let sum = (acc as i64).wrapping_add(prod);
                let lo = i64::from(sum as i32) as u64;
                let hi = i64::from((sum >> 32) as i32) as u64;
                self.lo = lo;
                self.hi = hi;
                self.set_gpr_u64(rd, lo);
            }
            MmiOp::Maddu => {
                let acc = ((self.hi as u32 as u64) << 32) | (self.lo as u32 as u64);
                let prod = u64::from(self.gpr_u32(rs)).wrapping_mul(u64::from(self.gpr_u32(rt)));
                let sum = acc.wrapping_add(prod);
                let lo = i64::from(sum as i32) as u64;
                let hi = i64::from((sum >> 32) as i32) as u64;
                self.lo = lo;
                self.hi = hi;
                self.set_gpr_u64(rd, lo);
            }
            MmiOp::Madd1 => {
                let acc = ((self.hi1 as u32 as u64) << 32) | (self.lo1 as u32 as u64);
                let prod = i64::from(self.gpr_i32(rs)).wrapping_mul(i64::from(self.gpr_i32(rt)));
                let sum = (acc as i64).wrapping_add(prod);
                let lo = i64::from(sum as i32) as u64;
                let hi = i64::from((sum >> 32) as i32) as u64;
                self.lo1 = lo;
                self.hi1 = hi;
                self.set_gpr_u64(rd, lo);
            }
            MmiOp::Maddu1 => {
                let acc = ((self.hi1 as u32 as u64) << 32) | (self.lo1 as u32 as u64);
                let prod = u64::from(self.gpr_u32(rs)).wrapping_mul(u64::from(self.gpr_u32(rt)));
                let sum = acc.wrapping_add(prod);
                let lo = i64::from(sum as i32) as u64;
                let hi = i64::from((sum >> 32) as i32) as u64;
                self.lo1 = lo;
                self.hi1 = hi;
                self.set_gpr_u64(rd, lo);
            }
            MmiOp::Plzcw => {
                let v = self.gpr_u64(rs);
                let lo = plzcw_word(v as u32);
                let hi = plzcw_word((v >> 32) as u32);
                self.set_gpr_u64(rd, u64::from(lo) | (u64::from(hi) << 32));
            }
            MmiOp::Mfhi1 => self.set_gpr_u64(rd, self.hi1),
            MmiOp::Mthi1 => self.hi1 = self.gpr_u64(rs),
            MmiOp::Mflo1 => self.set_gpr_u64(rd, self.lo1),
            MmiOp::Mtlo1 => self.lo1 = self.gpr_u64(rs),
            MmiOp::Mult1 => {
                let prod = i64::from(self.gpr_i32(rs)).wrapping_mul(i64::from(self.gpr_i32(rt)));
                let lo = i64::from(prod as i32) as u64;
                let hi = i64::from((prod >> 32) as i32) as u64;
                self.lo1 = lo;
                self.hi1 = hi;
                self.set_gpr_u64(rd, lo);
            }
            MmiOp::Multu1 => {
                let prod = u64::from(self.gpr_u32(rs)).wrapping_mul(u64::from(self.gpr_u32(rt)));
                let lo = i64::from(prod as i32) as u64;
                let hi = i64::from((prod >> 32) as i32) as u64;
                self.lo1 = lo;
                self.hi1 = hi;
                self.set_gpr_u64(rd, lo);
            }
            MmiOp::Div1 => {
                let (lo, hi) = signed_div32(self.gpr_i32(rs), self.gpr_i32(rt));
                self.lo1 = lo;
                self.hi1 = hi;
            }
            MmiOp::Divu1 => {
                let (lo, hi) = unsigned_div32(self.gpr_u32(rs), self.gpr_u32(rt));
                self.lo1 = lo;
                self.hi1 = hi;
            }

            // --- PMFHL / PMTHL (TX79 Rev. 2.0, pp. B-102..B-105, B-116) ---
            MmiOp::Pmfhl => match sa {
                0 => {
                    // LW
                    let out = Reg128::from_u32s([
                        self.lo as u32,
                        self.hi as u32,
                        self.lo1 as u32,
                        self.hi1 as u32,
                    ]);
                    self.set_gpr128(rd, out);
                }
                1 => {
                    // UW
                    let out = Reg128::from_u32s([
                        (self.lo >> 32) as u32,
                        (self.hi >> 32) as u32,
                        (self.lo1 >> 32) as u32,
                        (self.hi1 >> 32) as u32,
                    ]);
                    self.set_gpr128(rd, out);
                }
                2 => {
                    // SLW
                    let a0 = (((self.hi as u32 as u64) << 32) | (self.lo as u32 as u64)) as i64;
                    let a1 = (((self.hi1 as u32 as u64) << 32) | (self.lo1 as u32 as u64)) as i64;
                    self.set_gpr128(
                        rd,
                        Reg128 { lo: sat_i64_to_i32_sext64(a0), hi: sat_i64_to_i32_sext64(a1) },
                    );
                }
                3 => {
                    // LH
                    let out = Reg128::from_u16s([
                        self.lo as u16,
                        (self.lo >> 32) as u16,
                        self.hi as u16,
                        (self.hi >> 32) as u16,
                        self.lo1 as u16,
                        (self.lo1 >> 32) as u16,
                        self.hi1 as u16,
                        (self.hi1 >> 32) as u16,
                    ]);
                    self.set_gpr128(rd, out);
                }
                4 => {
                    // SH
                    let out = Reg128::from_u16s([
                        sat_i32_to_i16(self.lo as i32),
                        sat_i32_to_i16((self.lo >> 32) as i32),
                        sat_i32_to_i16(self.hi as i32),
                        sat_i32_to_i16((self.hi >> 32) as i32),
                        sat_i32_to_i16(self.lo1 as i32),
                        sat_i32_to_i16((self.lo1 >> 32) as i32),
                        sat_i32_to_i16(self.hi1 as i32),
                        sat_i32_to_i16((self.hi1 >> 32) as i32),
                    ]);
                    self.set_gpr128(rd, out);
                }
                _ => return false,
            },
            MmiOp::Pmthl => {
                if sa == 0 {
                    let w = self.gpr128(rs).to_u32s();
                    self.lo = (self.lo & 0xFFFF_FFFF_0000_0000) | u64::from(w[0]);
                    self.hi = (self.hi & 0xFFFF_FFFF_0000_0000) | u64::from(w[1]);
                    self.lo1 = (self.lo1 & 0xFFFF_FFFF_0000_0000) | u64::from(w[2]);
                    self.hi1 = (self.hi1 & 0xFFFF_FFFF_0000_0000) | u64::from(w[3]);
                } else {
                    return false;
                }
            }

            // --- Parallel immediate shifts (TX79 Rev. 2.0, pp. B-133..B-141) ---
            MmiOp::Psllh => {
                let s = sa & 0x0F;
                let h = self.gpr128(rt).to_u16s();
                self.set_gpr128(rd, Reg128::from_u16s(h.map(|x| x << s)));
            }
            MmiOp::Psrlh => {
                let s = sa & 0x0F;
                let h = self.gpr128(rt).to_u16s();
                self.set_gpr128(rd, Reg128::from_u16s(h.map(|x| x >> s)));
            }
            MmiOp::Psrah => {
                let s = sa & 0x0F;
                let h = self.gpr128(rt).to_u16s();
                self.set_gpr128(rd, Reg128::from_u16s(h.map(|x| ((x as i16) >> s) as u16)));
            }
            MmiOp::Psllw => {
                let s = sa & 0x1F;
                let w = self.gpr128(rt).to_u32s();
                self.set_gpr128(rd, Reg128::from_u32s(w.map(|x| x << s)));
            }
            MmiOp::Psrlw => {
                let s = sa & 0x1F;
                let w = self.gpr128(rt).to_u32s();
                self.set_gpr128(rd, Reg128::from_u32s(w.map(|x| x >> s)));
            }
            MmiOp::Psraw => {
                let s = sa & 0x1F;
                let w = self.gpr128(rt).to_u32s();
                self.set_gpr128(rd, Reg128::from_u32s(w.map(|x| ((x as i32) >> s) as u32)));
            }

            // --- MMI0: Parallel add/sub/compare/max/saturate/extend/pack ---
            MmiOp::Paddw => {
                let out = map_u32(self.gpr128(rs), self.gpr128(rt), u32::wrapping_add);
                self.set_gpr128(rd, out);
            }
            MmiOp::Psubw => {
                let out = map_u32(self.gpr128(rs), self.gpr128(rt), u32::wrapping_sub);
                self.set_gpr128(rd, out);
            }
            MmiOp::Pcgtw => {
                let out = map_u32(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    if (a as i32) > (b as i32) { u32::MAX } else { 0 }
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Pmaxw => {
                let out = map_u32(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    (a as i32).max(b as i32) as u32
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Paddh => {
                let out = map_u16(self.gpr128(rs), self.gpr128(rt), u16::wrapping_add);
                self.set_gpr128(rd, out);
            }
            MmiOp::Psubh => {
                let out = map_u16(self.gpr128(rs), self.gpr128(rt), u16::wrapping_sub);
                self.set_gpr128(rd, out);
            }
            MmiOp::Pcgth => {
                let out = map_u16(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    if (a as i16) > (b as i16) { u16::MAX } else { 0 }
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Pmaxh => {
                let out = map_u16(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    (a as i16).max(b as i16) as u16
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Paddb => {
                let out = map_u8(self.gpr128(rs), self.gpr128(rt), u8::wrapping_add);
                self.set_gpr128(rd, out);
            }
            MmiOp::Psubb => {
                let out = map_u8(self.gpr128(rs), self.gpr128(rt), u8::wrapping_sub);
                self.set_gpr128(rd, out);
            }
            MmiOp::Pcgtb => {
                let out = map_u8(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    if (a as i8) > (b as i8) { u8::MAX } else { 0 }
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Paddsw => {
                let out = map_u32(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    (a as i32).saturating_add(b as i32) as u32
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Psubsw => {
                let out = map_u32(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    (a as i32).saturating_sub(b as i32) as u32
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Pextlw => {
                let a = self.gpr128(rs).to_u32s();
                let b = self.gpr128(rt).to_u32s();
                self.set_gpr128(rd, Reg128::from_u32s([b[0], a[0], b[1], a[1]]));
            }
            MmiOp::Ppacw => {
                let a = self.gpr128(rs).to_u32s();
                let b = self.gpr128(rt).to_u32s();
                self.set_gpr128(rd, Reg128::from_u32s([b[0], b[2], a[0], a[2]]));
            }
            MmiOp::Paddsh => {
                let out = map_u16(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    (a as i16).saturating_add(b as i16) as u16
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Psubsh => {
                let out = map_u16(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    (a as i16).saturating_sub(b as i16) as u16
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Pextlh => {
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u16s([b[0], a[0], b[1], a[1], b[2], a[2], b[3], a[3]]),
                );
            }
            MmiOp::Ppach => {
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u16s([b[0], b[2], b[4], b[6], a[0], a[2], a[4], a[6]]),
                );
            }
            MmiOp::Paddsb => {
                let out = map_u8(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    (a as i8).saturating_add(b as i8) as u8
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Psubsb => {
                let out = map_u8(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    (a as i8).saturating_sub(b as i8) as u8
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Pextlb => {
                let a = self.gpr128(rs).to_bytes();
                let b = self.gpr128(rt).to_bytes();
                let mut out = [0u8; 16];
                for i in 0..8 {
                    out[i * 2] = b[i];
                    out[i * 2 + 1] = a[i];
                }
                self.set_gpr128(rd, Reg128::from_bytes(out));
            }
            MmiOp::Ppacb => {
                let a = self.gpr128(rs).to_bytes();
                let b = self.gpr128(rt).to_bytes();
                let mut out = [0u8; 16];
                for i in 0..8 {
                    out[i] = b[i * 2];
                    out[8 + i] = a[i * 2];
                }
                self.set_gpr128(rd, Reg128::from_bytes(out));
            }
            MmiOp::Pext5 => {
                // TX79 Rev. 2.0, p. B-76: four 16-bit RGBA5551 -> 32-bit RGBA8888.
                let w = self.gpr128(rt).to_u32s();
                let out = w.map(|v| {
                    let r = (v & 0x1F) << 3;
                    let g = ((v >> 5) & 0x1F) << 11;
                    let b = ((v >> 10) & 0x1F) << 19;
                    let a = ((v >> 15) & 0x01) << 31;
                    r | g | b | a
                });
                self.set_gpr128(rd, Reg128::from_u32s(out));
            }
            MmiOp::Ppac5 => {
                // TX79 Rev. 2.0, p. B-126: four 32-bit RGBA8888 -> 16-bit RGBA5551.
                let w = self.gpr128(rt).to_u32s();
                let out = w.map(|v| {
                    let r = (v >> 3) & 0x1F;
                    let g = ((v >> 11) & 0x1F) << 5;
                    let b = ((v >> 19) & 0x1F) << 10;
                    let a = ((v >> 31) & 0x01) << 15;
                    r | g | b | a
                });
                self.set_gpr128(rd, Reg128::from_u32s(out));
            }

            // --- MMI1: Abs, equal, min, adsbh, unsigned sat, extend upper, QFSRV ---
            MmiOp::Pabsw => {
                // TX79 Rev. 2.0, p. B-28: i32::MIN saturates to 0x7FFF_FFFF.
                let w = self.gpr128(rt).to_u32s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u32s(w.map(|x| (x as i32).saturating_abs() as u32)),
                );
            }
            MmiOp::Pceqw => {
                let out =
                    map_u32(
                        self.gpr128(rs),
                        self.gpr128(rt),
                        |a, b| {
                            if a == b { u32::MAX } else { 0 }
                        },
                    );
                self.set_gpr128(rd, out);
            }
            MmiOp::Pminw => {
                let out = map_u32(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    (a as i32).min(b as i32) as u32
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Padsbh => {
                // TX79 Rev. 2.0, p. B-47: lanes 0..3 subtract, lanes 4..7 add.
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                let out = [
                    a[0].wrapping_sub(b[0]),
                    a[1].wrapping_sub(b[1]),
                    a[2].wrapping_sub(b[2]),
                    a[3].wrapping_sub(b[3]),
                    a[4].wrapping_add(b[4]),
                    a[5].wrapping_add(b[5]),
                    a[6].wrapping_add(b[6]),
                    a[7].wrapping_add(b[7]),
                ];
                self.set_gpr128(rd, Reg128::from_u16s(out));
            }
            MmiOp::Pabsh => {
                // TX79 Rev. 2.0, p. B-27: i16::MIN saturates to 0x7FFF.
                let h = self.gpr128(rt).to_u16s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u16s(h.map(|x| (x as i16).saturating_abs() as u16)),
                );
            }
            MmiOp::Pceqh => {
                let out =
                    map_u16(
                        self.gpr128(rs),
                        self.gpr128(rt),
                        |a, b| {
                            if a == b { u16::MAX } else { 0 }
                        },
                    );
                self.set_gpr128(rd, out);
            }
            MmiOp::Pminh => {
                let out = map_u16(self.gpr128(rs), self.gpr128(rt), |a, b| {
                    (a as i16).min(b as i16) as u16
                });
                self.set_gpr128(rd, out);
            }
            MmiOp::Pceqb => {
                let out =
                    map_u8(
                        self.gpr128(rs),
                        self.gpr128(rt),
                        |a, b| {
                            if a == b { u8::MAX } else { 0 }
                        },
                    );
                self.set_gpr128(rd, out);
            }
            MmiOp::Padduw => {
                let out = map_u32(self.gpr128(rs), self.gpr128(rt), u32::saturating_add);
                self.set_gpr128(rd, out);
            }
            MmiOp::Psubuw => {
                let out = map_u32(self.gpr128(rs), self.gpr128(rt), u32::saturating_sub);
                self.set_gpr128(rd, out);
            }
            MmiOp::Pextuw => {
                let a = self.gpr128(rs).to_u32s();
                let b = self.gpr128(rt).to_u32s();
                self.set_gpr128(rd, Reg128::from_u32s([b[2], a[2], b[3], a[3]]));
            }
            MmiOp::Padduh => {
                let out = map_u16(self.gpr128(rs), self.gpr128(rt), u16::saturating_add);
                self.set_gpr128(rd, out);
            }
            MmiOp::Psubuh => {
                let out = map_u16(self.gpr128(rs), self.gpr128(rt), u16::saturating_sub);
                self.set_gpr128(rd, out);
            }
            MmiOp::Pextuh => {
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u16s([b[4], a[4], b[5], a[5], b[6], a[6], b[7], a[7]]),
                );
            }
            MmiOp::Paddub => {
                let out = map_u8(self.gpr128(rs), self.gpr128(rt), u8::saturating_add);
                self.set_gpr128(rd, out);
            }
            MmiOp::Psubub => {
                let out = map_u8(self.gpr128(rs), self.gpr128(rt), u8::saturating_sub);
                self.set_gpr128(rd, out);
            }
            MmiOp::Pextub => {
                let a = self.gpr128(rs).to_bytes();
                let b = self.gpr128(rt).to_bytes();
                let mut out = [0u8; 16];
                for i in 0..8 {
                    out[i * 2] = b[8 + i];
                    out[i * 2 + 1] = a[8 + i];
                }
                self.set_gpr128(rd, Reg128::from_bytes(out));
            }
            MmiOp::Qfsrv => {
                // TX79 Rev. 2.0, p. B-161; `ps2autotests` `97469ff`
                // `cpu/ee_simd/funnel.elf`: `SA` holds a 4-bit byte shift count
                // (`0..=15`), shifting `rs || rt` right by `(SA & 0xF) * 8` bits.
                let shift = (self.sa & 0x0F) * 8;
                let a = self.gpr128(rs).as_u128();
                let b = self.gpr128(rt).as_u128();
                let out = if shift == 0 { b } else { (a << (128 - shift)) | (b >> shift) };
                self.set_gpr128(rd, Reg128::from_u128(out));
            }

            // --- MMI2: Parallel mul/div/mac, shifts, HI/LO, bitwise, permutes ---
            MmiOp::Pmaddw => {
                let a = self.gpr128(rs).to_u32s();
                let b = self.gpr128(rt).to_u32s();
                let acc0 = (((self.hi as u32 as u64) << 32) | (self.lo as u32 as u64)) as i64;
                let acc1 = (((self.hi1 as u32 as u64) << 32) | (self.lo1 as u32 as u64)) as i64;
                let m0 = i64::from(a[0] as i32).wrapping_mul(i64::from(b[0] as i32));
                let m1 = i64::from(a[2] as i32).wrapping_mul(i64::from(b[2] as i32));
                let p0 = acc0.wrapping_add(m0);
                let p1 = acc1.wrapping_add(m1);
                self.lo = i64::from(p0 as i32) as u64;
                self.hi = i64::from((p0 >> 32) as i32) as u64;
                self.lo1 = i64::from(p1 as i32) as u64;
                self.hi1 = i64::from((p1 >> 32) as i32) as u64;
                self.set_gpr128(rd, Reg128 { lo: p0 as u64, hi: p1 as u64 });
            }
            MmiOp::Psllvw => {
                let s0 = (self.gpr128(rs).lo & 0x1F) as u32;
                let s1 = (self.gpr128(rs).hi & 0x1F) as u32;
                let t = self.gpr128(rt);
                let lo = i64::from(((t.lo as u32) << s0) as i32) as u64;
                let hi = i64::from(((t.hi as u32) << s1) as i32) as u64;
                self.set_gpr128(rd, Reg128 { lo, hi });
            }
            MmiOp::Psrlvw => {
                let s0 = (self.gpr128(rs).lo & 0x1F) as u32;
                let s1 = (self.gpr128(rs).hi & 0x1F) as u32;
                let t = self.gpr128(rt);
                let lo = i64::from(((t.lo as u32) >> s0) as i32) as u64;
                let hi = i64::from(((t.hi as u32) >> s1) as i32) as u64;
                self.set_gpr128(rd, Reg128 { lo, hi });
            }
            MmiOp::Pmsubw => {
                let a = self.gpr128(rs).to_u32s();
                let b = self.gpr128(rt).to_u32s();
                let acc0 = (((self.hi as u32 as u64) << 32) | (self.lo as u32 as u64)) as i64;
                let acc1 = (((self.hi1 as u32 as u64) << 32) | (self.lo1 as u32 as u64)) as i64;
                let m0 = i64::from(a[0] as i32).wrapping_mul(i64::from(b[0] as i32));
                let m1 = i64::from(a[2] as i32).wrapping_mul(i64::from(b[2] as i32));
                let p0 = acc0.wrapping_sub(m0);
                let p1 = acc1.wrapping_sub(m1);
                self.lo = i64::from(p0 as i32) as u64;
                self.hi = i64::from((p0 >> 32) as i32) as u64;
                self.lo1 = i64::from(p1 as i32) as u64;
                self.hi1 = i64::from((p1 >> 32) as i32) as u64;
                self.set_gpr128(rd, Reg128 { lo: p0 as u64, hi: p1 as u64 });
            }
            MmiOp::Pmfhi => self.set_gpr128(rd, Reg128 { lo: self.hi, hi: self.hi1 }),
            MmiOp::Pmflo => self.set_gpr128(rd, Reg128 { lo: self.lo, hi: self.lo1 }),
            MmiOp::Pinth => {
                // TX79 Rev. 2.0, p. B-89: high 4 halfwords of rs with low 4 of rt.
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u16s([b[0], a[4], b[1], a[5], b[2], a[6], b[3], a[7]]),
                );
            }
            MmiOp::Pmultw => {
                let a = self.gpr128(rs).to_u32s();
                let b = self.gpr128(rt).to_u32s();
                let p0 = i64::from(a[0] as i32).wrapping_mul(i64::from(b[0] as i32));
                let p1 = i64::from(a[2] as i32).wrapping_mul(i64::from(b[2] as i32));
                self.lo = i64::from(p0 as i32) as u64;
                self.hi = i64::from((p0 >> 32) as i32) as u64;
                self.lo1 = i64::from(p1 as i32) as u64;
                self.hi1 = i64::from((p1 >> 32) as i32) as u64;
                self.set_gpr128(rd, Reg128 { lo: p0 as u64, hi: p1 as u64 });
            }
            MmiOp::Pdivw => {
                let a = self.gpr128(rs).to_u32s();
                let b = self.gpr128(rt).to_u32s();
                let (lo0, hi0) = signed_div32(a[0] as i32, b[0] as i32);
                let (lo1, hi1) = signed_div32(a[2] as i32, b[2] as i32);
                self.lo = lo0;
                self.hi = hi0;
                self.lo1 = lo1;
                self.hi1 = hi1;
            }
            MmiOp::Pcpyld => {
                self.set_gpr128(rd, Reg128 { lo: self.gpr128(rt).lo, hi: self.gpr128(rs).lo });
            }
            MmiOp::Pmaddh => {
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                let acc = [
                    self.lo as i32,
                    (self.lo >> 32) as i32,
                    self.hi as i32,
                    (self.hi >> 32) as i32,
                    self.lo1 as i32,
                    (self.lo1 >> 32) as i32,
                    self.hi1 as i32,
                    (self.hi1 >> 32) as i32,
                ];
                let mut p = [0u32; 8];
                for i in 0..8 {
                    let prod = i32::from(a[i] as i16).wrapping_mul(i32::from(b[i] as i16));
                    p[i] = acc[i].wrapping_add(prod) as u32;
                }
                self.lo = u64::from(p[0]) | (u64::from(p[1]) << 32);
                self.hi = u64::from(p[2]) | (u64::from(p[3]) << 32);
                self.lo1 = u64::from(p[4]) | (u64::from(p[5]) << 32);
                self.hi1 = u64::from(p[6]) | (u64::from(p[7]) << 32);
                self.set_gpr128(rd, Reg128::from_u32s([p[0], p[2], p[4], p[6]]));
            }
            MmiOp::Phmadh => {
                // TX79 Rev. 2.0, pp. B-84..B-85: `prod_i = A[2i+1]*B[2i+1] + A[2i]*B[2i]`.
                // `ps2autotests` `97469ff` `cpu/ee_simd/muldiv.elf` observes that
                // hardware places the odd product `A[2i+1]*B[2i+1]` in the upper
                // 32 bits of `LO`, `HI`, `LO1`, `HI1`.
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                let mut p = [0u32; 4];
                let mut odd_p = [0u32; 4];
                for i in 0..4 {
                    let even = i32::from(a[i * 2] as i16).wrapping_mul(i32::from(b[i * 2] as i16));
                    let odd =
                        i32::from(a[i * 2 + 1] as i16).wrapping_mul(i32::from(b[i * 2 + 1] as i16));
                    odd_p[i] = odd as u32;
                    p[i] = odd.wrapping_add(even) as u32;
                }
                self.lo = u64::from(p[0]) | (u64::from(odd_p[0]) << 32);
                self.hi = u64::from(p[1]) | (u64::from(odd_p[1]) << 32);
                self.lo1 = u64::from(p[2]) | (u64::from(odd_p[2]) << 32);
                self.hi1 = u64::from(p[3]) | (u64::from(odd_p[3]) << 32);
                self.set_gpr128(rd, Reg128::from_u32s(p));
            }
            MmiOp::Pand => {
                let a = self.gpr128(rs);
                let b = self.gpr128(rt);
                self.set_gpr128(rd, Reg128 { lo: a.lo & b.lo, hi: a.hi & b.hi });
            }
            MmiOp::Pxor => {
                let a = self.gpr128(rs);
                let b = self.gpr128(rt);
                self.set_gpr128(rd, Reg128 { lo: a.lo ^ b.lo, hi: a.hi ^ b.hi });
            }
            MmiOp::Pmsubh => {
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                let acc = [
                    self.lo as i32,
                    (self.lo >> 32) as i32,
                    self.hi as i32,
                    (self.hi >> 32) as i32,
                    self.lo1 as i32,
                    (self.lo1 >> 32) as i32,
                    self.hi1 as i32,
                    (self.hi1 >> 32) as i32,
                ];
                let mut p = [0u32; 8];
                for i in 0..8 {
                    let prod = i32::from(a[i] as i16).wrapping_mul(i32::from(b[i] as i16));
                    p[i] = acc[i].wrapping_sub(prod) as u32;
                }
                self.lo = u64::from(p[0]) | (u64::from(p[1]) << 32);
                self.hi = u64::from(p[2]) | (u64::from(p[3]) << 32);
                self.lo1 = u64::from(p[4]) | (u64::from(p[5]) << 32);
                self.hi1 = u64::from(p[6]) | (u64::from(p[7]) << 32);
                self.set_gpr128(rd, Reg128::from_u32s([p[0], p[2], p[4], p[6]]));
            }
            MmiOp::Phmsbh => {
                // TX79 Rev. 2.0, pp. B-86..B-87: `prod_i = A[2i+1]*B[2i+1] - A[2i]*B[2i]`
                // (odd minus even). `ps2autotests` `97469ff` `cpu/ee_simd/muldiv.elf`
                // observes that hardware places `!(A[2i+1]*B[2i+1])` in the upper
                // 32 bits of `LO`, `HI`, `LO1`, `HI1`.
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                let mut p = [0u32; 4];
                let mut neg_odd = [0u32; 4];
                for i in 0..4 {
                    let even = i32::from(a[i * 2] as i16).wrapping_mul(i32::from(b[i * 2] as i16));
                    let odd =
                        i32::from(a[i * 2 + 1] as i16).wrapping_mul(i32::from(b[i * 2 + 1] as i16));
                    neg_odd[i] = !(odd as u32);
                    p[i] = odd.wrapping_sub(even) as u32;
                }
                self.lo = u64::from(p[0]) | (u64::from(neg_odd[0]) << 32);
                self.hi = u64::from(p[1]) | (u64::from(neg_odd[1]) << 32);
                self.lo1 = u64::from(p[2]) | (u64::from(neg_odd[2]) << 32);
                self.hi1 = u64::from(p[3]) | (u64::from(neg_odd[3]) << 32);
                self.set_gpr128(rd, Reg128::from_u32s(p));
            }
            MmiOp::Pexeh => {
                let h = self.gpr128(rt).to_u16s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u16s([h[2], h[1], h[0], h[3], h[6], h[5], h[4], h[7]]),
                );
            }
            MmiOp::Prevh => {
                let h = self.gpr128(rt).to_u16s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u16s([h[3], h[2], h[1], h[0], h[7], h[6], h[5], h[4]]),
                );
            }
            MmiOp::Pmulth => {
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                let mut p = [0u32; 8];
                for i in 0..8 {
                    p[i] = i32::from(a[i] as i16).wrapping_mul(i32::from(b[i] as i16)) as u32;
                }
                self.lo = u64::from(p[0]) | (u64::from(p[1]) << 32);
                self.hi = u64::from(p[2]) | (u64::from(p[3]) << 32);
                self.lo1 = u64::from(p[4]) | (u64::from(p[5]) << 32);
                self.hi1 = u64::from(p[6]) | (u64::from(p[7]) << 32);
                self.set_gpr128(rd, Reg128::from_u32s([p[0], p[2], p[4], p[6]]));
            }
            MmiOp::Pdivbw => {
                // TX79 Rev. 2.0, p. B-66; `ps2autotests` `97469ff`
                // `cpu/ee_simd/muldiv.elf`: 4 signed words divided by
                // `rt[15..0]`. On divide-by-zero the full 32-bit dividend is
                // stored in `HI` without truncating to 16 bits.
                let a = self.gpr128(rs).to_u32s();
                let divisor = i32::from(self.gpr128(rt).lo as i16);
                let mut q = [0u32; 4];
                let mut r = [0u32; 4];
                for i in 0..4 {
                    let (qi, ri) = signed_div32(a[i] as i32, divisor);
                    q[i] = qi as u32;
                    r[i] = ri as u32;
                }
                self.lo = u64::from(q[0]) | (u64::from(q[1]) << 32);
                self.lo1 = u64::from(q[2]) | (u64::from(q[3]) << 32);
                self.hi = u64::from(r[0]) | (u64::from(r[1]) << 32);
                self.hi1 = u64::from(r[2]) | (u64::from(r[3]) << 32);
            }
            MmiOp::Pexew => {
                let w = self.gpr128(rt).to_u32s();
                self.set_gpr128(rd, Reg128::from_u32s([w[2], w[1], w[0], w[3]]));
            }
            MmiOp::Prot3w => {
                let w = self.gpr128(rt).to_u32s();
                self.set_gpr128(rd, Reg128::from_u32s([w[1], w[2], w[0], w[3]]));
            }

            // --- MMI3: Unsigned parallel mul/div/mac, PSRAVW, HI/LO write, permutes ---
            MmiOp::Pmadduw => {
                let a = self.gpr128(rs).to_u32s();
                let b = self.gpr128(rt).to_u32s();
                let acc0 = ((self.hi as u32 as u64) << 32) | (self.lo as u32 as u64);
                let acc1 = ((self.hi1 as u32 as u64) << 32) | (self.lo1 as u32 as u64);
                let p0 = acc0.wrapping_add(u64::from(a[0]).wrapping_mul(u64::from(b[0])));
                let p1 = acc1.wrapping_add(u64::from(a[2]).wrapping_mul(u64::from(b[2])));
                self.lo = i64::from(p0 as i32) as u64;
                self.hi = i64::from((p0 >> 32) as i32) as u64;
                self.lo1 = i64::from(p1 as i32) as u64;
                self.hi1 = i64::from((p1 >> 32) as i32) as u64;
                self.set_gpr128(rd, Reg128 { lo: p0, hi: p1 });
            }
            MmiOp::Psravw => {
                let s0 = (self.gpr128(rs).lo & 0x1F) as u32;
                let s1 = (self.gpr128(rs).hi & 0x1F) as u32;
                let t = self.gpr128(rt);
                let lo = i64::from((t.lo as i32) >> s0) as u64;
                let hi = i64::from((t.hi as i32) >> s1) as u64;
                self.set_gpr128(rd, Reg128 { lo, hi });
            }
            MmiOp::Pmthi => {
                let v = self.gpr128(rs);
                self.hi = v.lo;
                self.hi1 = v.hi;
            }
            MmiOp::Pmtlo => {
                let v = self.gpr128(rs);
                self.lo = v.lo;
                self.lo1 = v.hi;
            }
            MmiOp::Pinteh => {
                // TX79 Rev. 2.0, p. B-88: even halfwords of rs and rt.
                let a = self.gpr128(rs).to_u16s();
                let b = self.gpr128(rt).to_u16s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u16s([b[0], a[0], b[2], a[2], b[4], a[4], b[6], a[6]]),
                );
            }
            MmiOp::Pmultuw => {
                let a = self.gpr128(rs).to_u32s();
                let b = self.gpr128(rt).to_u32s();
                let p0 = u64::from(a[0]).wrapping_mul(u64::from(b[0]));
                let p1 = u64::from(a[2]).wrapping_mul(u64::from(b[2]));
                self.lo = i64::from(p0 as i32) as u64;
                self.hi = i64::from((p0 >> 32) as i32) as u64;
                self.lo1 = i64::from(p1 as i32) as u64;
                self.hi1 = i64::from((p1 >> 32) as i32) as u64;
                self.set_gpr128(rd, Reg128 { lo: p0, hi: p1 });
            }
            MmiOp::Pdivuw => {
                let a = self.gpr128(rs).to_u32s();
                let b = self.gpr128(rt).to_u32s();
                let (lo0, hi0) = unsigned_div32(a[0], b[0]);
                let (lo1, hi1) = unsigned_div32(a[2], b[2]);
                self.lo = lo0;
                self.hi = hi0;
                self.lo1 = lo1;
                self.hi1 = hi1;
            }
            MmiOp::Pcpyud => {
                // TX79 Rev. 2.0, p. B-65: rs upper -> rd lower, rt upper -> rd upper.
                self.set_gpr128(rd, Reg128 { lo: self.gpr128(rs).hi, hi: self.gpr128(rt).hi });
            }
            MmiOp::Por => {
                let a = self.gpr128(rs);
                let b = self.gpr128(rt);
                self.set_gpr128(rd, Reg128 { lo: a.lo | b.lo, hi: a.hi | b.hi });
            }
            MmiOp::Pnor => {
                let a = self.gpr128(rs);
                let b = self.gpr128(rt);
                self.set_gpr128(rd, Reg128 { lo: !(a.lo | b.lo), hi: !(a.hi | b.hi) });
            }
            MmiOp::Pexch => {
                let h = self.gpr128(rt).to_u16s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u16s([h[0], h[2], h[1], h[3], h[4], h[6], h[5], h[7]]),
                );
            }
            MmiOp::Pcpyh => {
                let h = self.gpr128(rt).to_u16s();
                self.set_gpr128(
                    rd,
                    Reg128::from_u16s([h[0], h[0], h[0], h[0], h[4], h[4], h[4], h[4]]),
                );
            }
            MmiOp::Pexcw => {
                let w = self.gpr128(rt).to_u32s();
                self.set_gpr128(rd, Reg128::from_u32s([w[0], w[2], w[1], w[3]]));
            }
        }
        true
    }
}

impl Ee {
    /// Reads the full 128-bit value of GPR `idx` (`$zero` is always zero).
    #[inline]
    pub(crate) const fn gpr128(&self, idx: usize) -> Reg128 {
        if idx == 0 { Reg128::ZERO } else { self.gpr[idx] }
    }

    /// Executes an `op == 0x1C` (`MMI`) instruction word (TX79 Rev. 2.0,
    /// Appendix B).
    pub(crate) fn exec_mmi(&mut self, word: Word, pc: u32, in_delay_slot: bool) {
        let Some(mmi) = decode_mmi(word) else {
            self.raise_level1(
                pc,
                in_delay_slot,
                ExcCode::ReservedInstruction,
                Level1Kind::General,
                None,
            );
            return;
        };
        let mut regs = MmiRegs {
            gpr: &mut self.gpr,
            hi: self.hi,
            lo: self.lo,
            hi1: self.hi1,
            lo1: self.lo1,
            sa: self.sa,
        };
        if !regs.exec_decoded(mmi, word) {
            self.raise_level1(
                pc,
                in_delay_slot,
                ExcCode::ReservedInstruction,
                Level1Kind::General,
                None,
            );
            return;
        }
        self.hi = regs.hi;
        self.lo = regs.lo;
        self.hi1 = regs.hi1;
        self.lo1 = regs.lo1;
    }
}
