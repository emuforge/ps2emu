//! Minimal, zero-dependency AArch64 (ARMv8-A) machine-code emitter for `ps2-iop-jit`.
//!
//! Emits fixed 32-bit little-endian instruction words directly into a `Vec<u32>`
//! with forward/backward label patching for `B`, `B.cond`, `CBZ`/`CBNZ`, and
//! `TBZ`/`TBNZ`. Follows AAPCS64 across Linux, Android, macOS (Apple Silicon),
//! and Windows AArch64 (never touching platform register `X18`).
#![forbid(unsafe_code)]
#![cfg_attr(not(all(target_arch = "aarch64", any(unix, windows))), allow(dead_code))]

/// AArch64 general-purpose register (`0..=30`, plus `31` for `XZR`/`WZR` or `SP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub enum Reg {
    X0 = 0,
    X1 = 1,
    X2 = 2,
    X3 = 3,
    X4 = 4,
    X5 = 5,
    X6 = 6,
    X7 = 7,
    X8 = 8,
    X9 = 9,
    X10 = 10,
    X11 = 11,
    X12 = 12,
    X13 = 13,
    X14 = 14,
    X15 = 15,
    X16 = 16,
    X17 = 17,
    // X18 is reserved as the platform register on macOS and Windows AArch64.
    X19 = 19,
    X20 = 20,
    X21 = 21,
    X22 = 22,
    X23 = 23,
    X24 = 24,
    X25 = 25,
    X26 = 26,
    X27 = 27,
    X28 = 28,
    X29 = 29,
    X30 = 30,
    /// `XZR`/`WZR` in data-processing / register-load instructions, or `SP` in
    /// base-address / stack-arithmetic instructions.
    ZrSp = 31,
}

impl Reg {
    #[inline(always)]
    const fn bits(self) -> u32 {
        (self as u8) as u32
    }
}

/// AArch64 condition codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub enum Cond {
    Eq = 0x0,
    Ne = 0x1,
    /// Unsigned `>=` (Carry Set).
    Hs = 0x2,
    /// Unsigned `<` (Carry Clear).
    Lo = 0x3,
    /// Negative (Minus).
    Mi = 0x4,
    /// Non-negative (Plus).
    Pl = 0x5,
    /// Signed overflow set.
    Vs = 0x6,
    /// Signed overflow clear.
    Vc = 0x7,
    /// Unsigned `>`.
    Hi = 0x8,
    /// Unsigned `<=`.
    Ls = 0x9,
    /// Signed `>=`.
    Ge = 0xA,
    /// Signed `<`.
    Lt = 0xB,
    /// Signed `>`.
    Gt = 0xC,
    /// Signed `<=`.
    Le = 0xD,
}

impl Cond {
    #[inline(always)]
    const fn bits(self) -> u32 {
        (self as u8) as u32
    }

    /// Returns the logical negation of this condition code (`cond ^ 1`).
    #[inline(always)]
    const fn invert(self) -> u32 {
        ((self as u8) ^ 1) as u32
    }
}

/// Opaque branch target label inside an [`Asm`] buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

#[derive(Clone, Copy, Debug)]
enum FixupKind {
    /// Unconditional `B` (`imm26` at bits `25..=0`).
    B26,
    /// `B.cond` / `CBZ` / `CBNZ` (`imm19` at bits `23..=5`).
    Imm19,
    /// `TBZ` / `TBNZ` (`imm14` at bits `18..=5`).
    Imm14,
}

#[derive(Clone, Copy, Debug)]
struct Fixup {
    word_idx: usize,
    label: Label,
    kind: FixupKind,
}

/// Reusable AArch64 code buffer emitting 32-bit instruction words.
#[derive(Default)]
pub struct Asm {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

#[allow(dead_code)]
impl Asm {
    /// Creates an empty reusable AArch64 emitter.
    #[must_use]
    pub fn new() -> Self {
        Self {
            words: Vec::with_capacity(1024),
            labels: Vec::with_capacity(64),
            fixups: Vec::with_capacity(64),
        }
    }

    /// Resets the buffer for the next block without freeing its allocations.
    pub fn clear(&mut self) {
        self.words.clear();
        self.labels.clear();
        self.fixups.clear();
    }

    /// Allocates an unbound branch target label.
    pub fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    /// Binds `label` to the current instruction word offset.
    pub fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.words.len());
    }

    /// Resolves all label fixups and returns the emitted 32-bit instruction slice.
    pub fn finish(&mut self) -> &[u32] {
        for f in &self.fixups {
            let target = self.labels[f.label.0].expect("unbound AArch64 label");
            let delta = (target as isize) - (f.word_idx as isize);
            match f.kind {
                FixupKind::B26 => {
                    assert!(
                        (-(1 << 25)..(1 << 25)).contains(&delta),
                        "AArch64 B imm26 out of range: {delta}"
                    );
                    self.words[f.word_idx] |= (delta as u32) & 0x03FF_FFFF;
                }
                FixupKind::Imm19 => {
                    assert!(
                        (-(1 << 18)..(1 << 18)).contains(&delta),
                        "AArch64 imm19 branch out of range: {delta}"
                    );
                    self.words[f.word_idx] |= ((delta as u32) & 0x0007_FFFF) << 5;
                }
                FixupKind::Imm14 => {
                    assert!(
                        (-(1 << 13)..(1 << 13)).contains(&delta),
                        "AArch64 TBZ/TBNZ imm14 out of range: {delta}"
                    );
                    self.words[f.word_idx] |= ((delta as u32) & 0x0000_3FFF) << 5;
                }
            }
        }
        self.fixups.clear();
        &self.words
    }

    #[inline(always)]
    fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    // ---- Move / immediate materialization ----

    /// `MOVZ Wd, #imm16, LSL #(hw*16)` (32-bit, zero-extends to 64-bit).
    #[inline]
    pub fn movz32(&mut self, rd: Reg, imm16: u16, hw: u8) {
        debug_assert!(hw < 2);
        self.emit(0x5280_0000 | (u32::from(hw) << 21) | (u32::from(imm16) << 5) | rd.bits());
    }

    /// `MOVN Wd, #imm16, LSL #(hw*16)` (32-bit).
    #[inline]
    pub fn movn32(&mut self, rd: Reg, imm16: u16, hw: u8) {
        debug_assert!(hw < 2);
        self.emit(0x1280_0000 | (u32::from(hw) << 21) | (u32::from(imm16) << 5) | rd.bits());
    }

    /// `MOVK Wd, #imm16, LSL #(hw*16)` (32-bit).
    #[inline]
    pub fn movk32(&mut self, rd: Reg, imm16: u16, hw: u8) {
        debug_assert!(hw < 2);
        self.emit(0x7280_0000 | (u32::from(hw) << 21) | (u32::from(imm16) << 5) | rd.bits());
    }

    /// Materializes any 32-bit constant into `Wd` (zero-extended into `Xd`) in 1 or 2 words.
    pub fn mov_imm32(&mut self, rd: Reg, imm: u32) {
        let lo = imm as u16;
        let hi = (imm >> 16) as u16;
        if hi == 0 {
            self.movz32(rd, lo, 0);
        } else if lo == 0 {
            self.movz32(rd, hi, 1);
        } else if !imm <= 0xFFFF {
            self.movn32(rd, (!imm) as u16, 0);
        } else {
            self.movz32(rd, lo, 0);
            self.movk32(rd, hi, 1);
        }
    }

    /// `MOV Wd, Wm` (`ORR Wd, WZR, Wm`, zero-extends to 64-bit).
    #[inline]
    pub fn mov32(&mut self, rd: Reg, rm: Reg) {
        self.orr_r32(rd, Reg::ZrSp, rm);
    }

    /// `MOV Xd, Xm` (`ORR Xd, XZR, Xm`; do not use with `SP`).
    #[inline]
    pub fn mov64(&mut self, rd: Reg, rm: Reg) {
        self.orr_r64(rd, Reg::ZrSp, rm);
    }

    /// `MOV Xd, SP` (`ADD Xd, SP, #0`).
    #[inline]
    pub fn mov_from_sp(&mut self, rd: Reg) {
        self.add_i64(rd, Reg::ZrSp, 0);
    }

    // ---- Immediate arithmetic (12-bit unsigned, optional LSL #12) ----

    /// `ADD Wd, Wn, #imm12` (`imm12 <= 4095`).
    #[inline]
    pub fn add_i32(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0x1100_0000 | (u32::from(imm12) << 10) | (rn.bits() << 5) | rd.bits());
    }

    /// `ADDS Wd, Wn, #imm12` (`imm12 <= 4095`).
    #[inline]
    pub fn adds_i32(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0x3100_0000 | (u32::from(imm12) << 10) | (rn.bits() << 5) | rd.bits());
    }

    /// `SUB Wd, Wn, #imm12` (`imm12 <= 4095`).
    #[inline]
    pub fn sub_i32(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0x5100_0000 | (u32::from(imm12) << 10) | (rn.bits() << 5) | rd.bits());
    }

    /// `SUBS Wd, Wn, #imm12` (`imm12 <= 4095`).
    #[inline]
    pub fn subs_i32(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0x7100_0000 | (u32::from(imm12) << 10) | (rn.bits() << 5) | rd.bits());
    }

    /// `ADD Xd, Xn, #imm12` (`imm12 <= 4095`).
    #[inline]
    pub fn add_i64(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0x9100_0000 | (u32::from(imm12) << 10) | (rn.bits() << 5) | rd.bits());
    }

    /// `SUB Xd, Xn, #imm12` (`imm12 <= 4095`).
    #[inline]
    pub fn sub_i64(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0xD100_0000 | (u32::from(imm12) << 10) | (rn.bits() << 5) | rd.bits());
    }

    /// `CMP Wn, #imm12` (`SUBS WZR, Wn, #imm12`, `imm12 <= 4095`).
    #[inline]
    pub fn cmp_i32(&mut self, rn: Reg, imm12: u16) {
        self.subs_i32(Reg::ZrSp, rn, imm12);
    }

    /// `CMP Wn, #imm12, LSL #12` (exact 4 KiB multiple comparison, e.g. `RAM_LEN = 2 MiB`).
    #[inline]
    pub fn cmp_i32_lsl12(&mut self, rn: Reg, imm12_hi: u16) {
        debug_assert!(imm12_hi < 4096);
        self.emit(0x7140_0000 | (u32::from(imm12_hi) << 10) | (rn.bits() << 5) | Reg::ZrSp.bits());
    }

    /// Adds a signed 32-bit immediate to `Wn` into `Wd` using `tmp` if out of 12-bit range.
    pub fn add_signed_i32(&mut self, rd: Reg, rn: Reg, imm: i32, tmp: Reg) {
        if imm == 0 {
            if rd != rn {
                self.mov32(rd, rn);
            }
        } else if (0..4096).contains(&imm) {
            self.add_i32(rd, rn, imm as u16);
        } else if (-4095..0).contains(&imm) {
            self.sub_i32(rd, rn, (-imm) as u16);
        } else {
            debug_assert_ne!(tmp, rn);
            self.mov_imm32(tmp, imm as u32);
            self.add_r32(rd, rn, tmp);
        }
    }

    /// Adds a signed 32-bit immediate to `Xn` into `Xd` using `tmp` if out of 12-bit range.
    pub fn add_signed_i64(&mut self, rd: Reg, rn: Reg, imm: i32, tmp: Reg) {
        if imm == 0 {
            if rd != rn {
                self.mov64(rd, rn);
            }
        } else if (0..4096).contains(&imm) {
            self.add_i64(rd, rn, imm as u16);
        } else if (-4095..0).contains(&imm) {
            self.sub_i64(rd, rn, (-imm) as u16);
        } else {
            debug_assert_ne!(tmp, rn);
            if imm >= 0 {
                self.mov_imm32(tmp, imm as u32);
                self.add_r64(rd, rn, tmp);
            } else {
                self.mov_imm32(tmp, imm.unsigned_abs());
                self.sub_r64(rd, rn, tmp);
            }
        }
    }

    // ---- Register ALU (32-bit and 64-bit) ----

    /// `ADD Wd, Wn, Wm`.
    #[inline]
    pub fn add_r32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x0B00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `ADDS Wd, Wn, Wm` (sets `N, Z, C, V`).
    #[inline]
    pub fn adds_r32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x2B00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `SUB Wd, Wn, Wm`.
    #[inline]
    pub fn sub_r32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x4B00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `SUBS Wd, Wn, Wm` (sets `N, Z, C, V`).
    #[inline]
    pub fn subs_r32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x6B00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `CMP Wn, Wm` (`SUBS WZR, Wn, Wm`).
    #[inline]
    pub fn cmp_r32(&mut self, rn: Reg, rm: Reg) {
        self.subs_r32(Reg::ZrSp, rn, rm);
    }

    /// `ADD Xd, Xn, Xm`.
    #[inline]
    pub fn add_r64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x8B00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `ADD Xd, Xn, Xm, LSL #shift` (`shift < 64`).
    #[inline]
    pub fn add_r64_lsl(&mut self, rd: Reg, rn: Reg, rm: Reg, shift: u8) {
        debug_assert!(shift < 64);
        self.emit(
            0x8B00_0000
                | (rm.bits() << 16)
                | (u32::from(shift) << 10)
                | (rn.bits() << 5)
                | rd.bits(),
        );
    }

    /// `SUB Xd, Xn, Xm`.
    #[inline]
    pub fn sub_r64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0xCB00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `CMP Xn, Xm` (`SUBS XZR, Xn, Xm`).
    #[inline]
    pub fn cmp_r64(&mut self, rn: Reg, rm: Reg) {
        self.emit(0xEB00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | Reg::ZrSp.bits());
    }

    /// `AND Wd, Wn, Wm`.
    #[inline]
    pub fn and_r32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x0A00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `BIC Wd, Wn, Wm` (`Wn & !Wm`).
    #[inline]
    pub fn bic_r32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x0A20_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `ORR Wd, Wn, Wm`.
    #[inline]
    pub fn orr_r32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x2A00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `ORR Xd, Xn, Xm`.
    #[inline]
    pub fn orr_r64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0xAA00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `MVN Wd, Wm` (`ORN Wd, WZR, Wm`).
    #[inline]
    pub fn mvn_r32(&mut self, rd: Reg, rm: Reg) {
        self.emit(0x2A20_0000 | (rm.bits() << 16) | (Reg::ZrSp.bits() << 5) | rd.bits());
    }

    /// `EOR Wd, Wn, Wm`.
    #[inline]
    pub fn eor_r32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x4A00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `TST Wn, Wm` (`ANDS WZR, Wn, Wm`).
    #[inline]
    pub fn tst_r32(&mut self, rn: Reg, rm: Reg) {
        self.emit(0x6A00_0000 | (rm.bits() << 16) | (rn.bits() << 5) | Reg::ZrSp.bits());
    }

    // ---- Shifts & bitfield extracts ----

    /// `LSL Wd, Wn, #shift` (`0..32`).
    #[inline]
    pub fn lsl_i32(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!(shift < 32);
        if shift == 0 {
            if rd != rn {
                self.mov32(rd, rn);
            }
            return;
        }
        let immr = u32::from(32 - shift);
        let imms = u32::from(31 - shift);
        self.emit(0x5300_0000 | (immr << 16) | (imms << 10) | (rn.bits() << 5) | rd.bits());
    }

    /// `LSR Wd, Wn, #shift` (`0..32`).
    #[inline]
    pub fn lsr_i32(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!(shift < 32);
        if shift == 0 {
            if rd != rn {
                self.mov32(rd, rn);
            }
            return;
        }
        self.emit(0x5300_7C00 | (u32::from(shift) << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `ASR Wd, Wn, #shift` (`0..32`).
    #[inline]
    pub fn asr_i32(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!(shift < 32);
        if shift == 0 {
            if rd != rn {
                self.mov32(rd, rn);
            }
            return;
        }
        self.emit(0x1300_7C00 | (u32::from(shift) << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `LSR Xd, Xn, #shift` (`1..64`).
    #[inline]
    pub fn lsr_i64(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!((1..64).contains(&shift));
        self.emit(0xD340_FC00 | (u32::from(shift) << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `UBFX Wd, Wn, #lsb, #width` (`lsb + width <= 32`, `width >= 1`).
    #[inline]
    pub fn ubfx32(&mut self, rd: Reg, rn: Reg, lsb: u8, width: u8) {
        debug_assert!(width >= 1 && lsb + width <= 32);
        let immr = u32::from(lsb);
        let imms = u32::from(lsb + width - 1);
        self.emit(0x5300_0000 | (immr << 16) | (imms << 10) | (rn.bits() << 5) | rd.bits());
    }

    /// `LSLV Wd, Wn, Wm` (shift amount masked mod 32, matching MIPS `SLLV`).
    #[inline]
    pub fn lslv32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x1AC0_2000 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `LSRV Wd, Wn, Wm` (shift amount masked mod 32, matching MIPS `SRLV`).
    #[inline]
    pub fn lsrv32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x1AC0_2400 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `ASRV Wd, Wn, Wm` (shift amount masked mod 32, matching MIPS `SRAV`).
    #[inline]
    pub fn asrv32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x1AC0_2800 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `LSRV Xd, Xn, Xm` (64-bit shift right by `Xm & 63`).
    #[inline]
    pub fn lsrv64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x9AC0_2400 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    // ---- Multiply & conditional select ----

    /// `SMULL Xd, Wn, Wm` (`(rn as i32 as i64) * (rm as i32 as i64)`).
    #[inline]
    pub fn smull(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x9B20_7C00 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `UMULL Xd, Wn, Wm` (`(rn as u64) * (rm as u64)`).
    #[inline]
    pub fn umull(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x9BA0_7C00 | (rm.bits() << 16) | (rn.bits() << 5) | rd.bits());
    }

    /// `CSET Wd, cond` (`CSINC Wd, WZR, WZR, invert(cond)`).
    #[inline]
    pub fn cset32(&mut self, rd: Reg, cond: Cond) {
        self.emit(0x1A9F_07E0 | (cond.invert() << 12) | rd.bits());
    }

    // ---- Loads and stores (unsigned scaled immediate) ----

    /// `STRB Wt, [Xn, #off]` (`0 <= off < 4096`).
    #[inline]
    pub fn strb_imm(&mut self, rt: Reg, rn: Reg, off: i32) {
        debug_assert!((0..4096).contains(&off));
        self.emit(0x3900_0000 | ((off as u32) << 10) | (rn.bits() << 5) | rt.bits());
    }

    /// `LDRB Wt, [Xn, #off]` (`0 <= off < 4096`).
    #[inline]
    pub fn ldrb_imm(&mut self, rt: Reg, rn: Reg, off: i32) {
        debug_assert!((0..4096).contains(&off));
        self.emit(0x3940_0000 | ((off as u32) << 10) | (rn.bits() << 5) | rt.bits());
    }

    /// `STR Wt, [Xn, #off]` (`0 <= off < 16384`, 4-byte aligned).
    #[inline]
    pub fn str32_imm(&mut self, rt: Reg, rn: Reg, off: i32) {
        debug_assert!((0..16384).contains(&off) && (off & 3) == 0);
        self.emit(0xB900_0000 | (((off as u32) >> 2) << 10) | (rn.bits() << 5) | rt.bits());
    }

    /// `LDR Wt, [Xn, #off]` (`0 <= off < 16384`, 4-byte aligned).
    #[inline]
    pub fn ldr32_imm(&mut self, rt: Reg, rn: Reg, off: i32) {
        debug_assert!((0..16384).contains(&off) && (off & 3) == 0);
        self.emit(0xB940_0000 | (((off as u32) >> 2) << 10) | (rn.bits() << 5) | rt.bits());
    }

    /// `STR Xt, [Xn, #off]` (`0 <= off < 32768`, 8-byte aligned).
    #[inline]
    pub fn str64_imm(&mut self, rt: Reg, rn: Reg, off: i32) {
        debug_assert!((0..32768).contains(&off) && (off & 7) == 0);
        self.emit(0xF900_0000 | (((off as u32) >> 3) << 10) | (rn.bits() << 5) | rt.bits());
    }

    /// `LDR Xt, [Xn, #off]` (`0 <= off < 32768`, 8-byte aligned).
    #[inline]
    pub fn ldr64_imm(&mut self, rt: Reg, rn: Reg, off: i32) {
        debug_assert!((0..32768).contains(&off) && (off & 7) == 0);
        self.emit(0xF940_0000 | (((off as u32) >> 3) << 10) | (rn.bits() << 5) | rt.bits());
    }

    // ---- Loads and stores (register offset `[Xn, Xm]`) ----

    /// `STRB Wt, [Xn, Xm]`.
    #[inline]
    pub fn strb_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x3820_6800 | (rm.bits() << 16) | (rn.bits() << 5) | rt.bits());
    }

    /// `LDRB Wt, [Xn, Xm]`.
    #[inline]
    pub fn ldrb_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x3860_6800 | (rm.bits() << 16) | (rn.bits() << 5) | rt.bits());
    }

    /// `LDRSB Wt, [Xn, Xm]` (sign-extends byte to 32-bit `Wt`).
    #[inline]
    pub fn ldrsb32_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x38E0_6800 | (rm.bits() << 16) | (rn.bits() << 5) | rt.bits());
    }

    /// `STRH Wt, [Xn, Xm]`.
    #[inline]
    pub fn strh_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x7820_6800 | (rm.bits() << 16) | (rn.bits() << 5) | rt.bits());
    }

    /// `LDRH Wt, [Xn, Xm]`.
    #[inline]
    pub fn ldrh_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x7860_6800 | (rm.bits() << 16) | (rn.bits() << 5) | rt.bits());
    }

    /// `LDRSH Wt, [Xn, Xm]` (sign-extends halfword to 32-bit `Wt`).
    #[inline]
    pub fn ldrsh32_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x78E0_6800 | (rm.bits() << 16) | (rn.bits() << 5) | rt.bits());
    }

    /// `STR Wt, [Xn, Xm]`.
    #[inline]
    pub fn str32_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0xB820_6800 | (rm.bits() << 16) | (rn.bits() << 5) | rt.bits());
    }

    /// `LDR Wt, [Xn, Xm]`.
    #[inline]
    pub fn ldr32_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0xB860_6800 | (rm.bits() << 16) | (rn.bits() << 5) | rt.bits());
    }

    /// `LDR Xt, [Xn, Xm, LSL #3]` (indexes a `u64` table by `Xm`).
    #[inline]
    pub fn ldr64_reg_lsl3(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0xF860_7800 | (rm.bits() << 16) | (rn.bits() << 5) | rt.bits());
    }

    // ---- Pair load/store (64-bit) ----

    /// `STP Xt1, Xt2, [Xn, #off]!` (pre-indexed, `-512 <= off <= 504`, 8-byte aligned).
    #[inline]
    pub fn stp64_pre(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!((-512..=504).contains(&off) && (off & 7) == 0);
        let imm7 = ((off >> 3) as u32) & 0x7F;
        self.emit(0xA980_0000 | (imm7 << 15) | (rt2.bits() << 10) | (rn.bits() << 5) | rt1.bits());
    }

    /// `STP Xt1, Xt2, [Xn, #off]` (signed offset, `-512 <= off <= 504`, 8-byte aligned).
    #[inline]
    pub fn stp64(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!((-512..=504).contains(&off) && (off & 7) == 0);
        let imm7 = ((off >> 3) as u32) & 0x7F;
        self.emit(0xA900_0000 | (imm7 << 15) | (rt2.bits() << 10) | (rn.bits() << 5) | rt1.bits());
    }

    /// `LDP Xt1, Xt2, [Xn, #off]` (signed offset, `-512 <= off <= 504`, 8-byte aligned).
    #[inline]
    pub fn ldp64(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!((-512..=504).contains(&off) && (off & 7) == 0);
        let imm7 = ((off >> 3) as u32) & 0x7F;
        self.emit(0xA940_0000 | (imm7 << 15) | (rt2.bits() << 10) | (rn.bits() << 5) | rt1.bits());
    }

    /// `LDP Xt1, Xt2, [Xn], #off` (post-indexed, `-512 <= off <= 504`, 8-byte aligned).
    #[inline]
    pub fn ldp64_post(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!((-512..=504).contains(&off) && (off & 7) == 0);
        let imm7 = ((off >> 3) as u32) & 0x7F;
        self.emit(0xA8C0_0000 | (imm7 << 15) | (rt2.bits() << 10) | (rn.bits() << 5) | rt1.bits());
    }

    // ---- Control flow ----

    /// `B label`.
    pub fn b(&mut self, label: Label) {
        let word_idx = self.words.len();
        self.emit(0x1400_0000);
        self.fixups.push(Fixup { word_idx, label, kind: FixupKind::B26 });
    }

    /// `B.cond label`.
    pub fn b_cond(&mut self, cond: Cond, label: Label) {
        let word_idx = self.words.len();
        self.emit(0x5400_0000 | cond.bits());
        self.fixups.push(Fixup { word_idx, label, kind: FixupKind::Imm19 });
    }

    /// `CBZ Wt, label`.
    pub fn cbz32(&mut self, rt: Reg, label: Label) {
        let word_idx = self.words.len();
        self.emit(0x3400_0000 | rt.bits());
        self.fixups.push(Fixup { word_idx, label, kind: FixupKind::Imm19 });
    }

    /// `CBNZ Wt, label`.
    pub fn cbnz32(&mut self, rt: Reg, label: Label) {
        let word_idx = self.words.len();
        self.emit(0x3500_0000 | rt.bits());
        self.fixups.push(Fixup { word_idx, label, kind: FixupKind::Imm19 });
    }

    /// `TBZ Xt, #bit, label` (`bit < 64`).
    pub fn tbz(&mut self, rt: Reg, bit: u8, label: Label) {
        debug_assert!(bit < 64);
        let word_idx = self.words.len();
        let b5 = u32::from(bit >> 5);
        let b40 = u32::from(bit & 31);
        self.emit((b5 << 31) | 0x3600_0000 | (b40 << 19) | rt.bits());
        self.fixups.push(Fixup { word_idx, label, kind: FixupKind::Imm14 });
    }

    /// `TBNZ Xt, #bit, label` (`bit < 64`).
    pub fn tbnz(&mut self, rt: Reg, bit: u8, label: Label) {
        debug_assert!(bit < 64);
        let word_idx = self.words.len();
        let b5 = u32::from(bit >> 5);
        let b40 = u32::from(bit & 31);
        self.emit((b5 << 31) | 0x3700_0000 | (b40 << 19) | rt.bits());
        self.fixups.push(Fixup { word_idx, label, kind: FixupKind::Imm14 });
    }

    /// `BR Xn`.
    #[inline]
    pub fn br(&mut self, rn: Reg) {
        self.emit(0xD61F_0000 | (rn.bits() << 5));
    }

    /// `BLR Xn`.
    #[inline]
    pub fn blr(&mut self, rn: Reg) {
        self.emit(0xD63F_0000 | (rn.bits() << 5));
    }

    /// `RET` (`RET X30`).
    #[inline]
    pub fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    /// `NOP`.
    #[inline]
    pub fn nop(&mut self) {
        self.emit(0xD503_201F);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a64_instruction_encodings_match_armv8_reference_words() {
        let mut a = Asm::new();
        // Prologue / epilogue pair ops & control flow
        a.stp64_pre(Reg::X29, Reg::X30, Reg::ZrSp, -96);
        a.ldp64_post(Reg::X29, Reg::X30, Reg::ZrSp, 96);
        a.stp64(Reg::X19, Reg::X20, Reg::ZrSp, 16);
        a.ldp64(Reg::X19, Reg::X20, Reg::ZrSp, 16);
        a.mov_from_sp(Reg::X29);
        a.ret();
        a.nop();
        a.br(Reg::X16);
        a.blr(Reg::X16);
        // Moves / immediates
        a.movz32(Reg::X0, 0x1234, 0);
        a.movk32(Reg::X0, 0x5678, 1);
        a.movn32(Reg::X0, 0, 0);
        a.mov64(Reg::X0, Reg::X1);
        a.mov32(Reg::X0, Reg::X1);
        a.mvn_r32(Reg::X0, Reg::X1);
        // Immediate ALU
        a.add_i32(Reg::X0, Reg::X1, 4095);
        a.adds_i32(Reg::X0, Reg::X1, 1);
        a.sub_i32(Reg::X0, Reg::X1, 4095);
        a.subs_i32(Reg::X0, Reg::X1, 1);
        a.add_i64(Reg::X0, Reg::X1, 4095);
        a.sub_i64(Reg::X0, Reg::X1, 4095);
        a.cmp_i32(Reg::X0, 0x800);
        a.cmp_i32_lsl12(Reg::X0, 512);
        // Register ALU & comparisons
        a.add_r32(Reg::X0, Reg::X1, Reg::X2);
        a.adds_r32(Reg::X0, Reg::X1, Reg::X2);
        a.sub_r32(Reg::X0, Reg::X1, Reg::X2);
        a.subs_r32(Reg::X0, Reg::X1, Reg::X2);
        a.cmp_r32(Reg::X0, Reg::X1);
        a.add_r64(Reg::X0, Reg::X1, Reg::X2);
        a.add_r64_lsl(Reg::X1, Reg::X24, Reg::X1, 4);
        a.sub_r64(Reg::X0, Reg::X1, Reg::X2);
        a.cmp_r64(Reg::X22, Reg::X23);
        a.and_r32(Reg::X0, Reg::X1, Reg::X2);
        a.bic_r32(Reg::X0, Reg::X1, Reg::X2);
        a.orr_r32(Reg::X0, Reg::X1, Reg::X2);
        a.orr_r64(Reg::X0, Reg::X1, Reg::X2);
        a.eor_r32(Reg::X0, Reg::X1, Reg::X2);
        a.tst_r32(Reg::X0, Reg::X1);
        // Shifts & bitfield extracts
        a.lsl_i32(Reg::X0, Reg::X1, 4);
        a.lsr_i32(Reg::X0, Reg::X1, 2);
        a.asr_i32(Reg::X0, Reg::X1, 31);
        a.lsr_i64(Reg::X1, Reg::X0, 32);
        a.ubfx32(Reg::X1, Reg::X0, 2, 19);
        a.lslv32(Reg::X0, Reg::X0, Reg::X1);
        a.lsrv32(Reg::X0, Reg::X0, Reg::X1);
        a.asrv32(Reg::X0, Reg::X0, Reg::X1);
        a.lsrv64(Reg::X2, Reg::X2, Reg::X3);
        // Multiply & CSET
        a.smull(Reg::X0, Reg::X0, Reg::X1);
        a.umull(Reg::X0, Reg::X0, Reg::X1);
        a.cset32(Reg::X0, Cond::Lt);
        a.cset32(Reg::X0, Cond::Lo);
        // Scaled immediate & register-offset loads / stores
        a.strb_imm(Reg::X10, Reg::X19, 7);
        a.ldrb_imm(Reg::X10, Reg::X19, 7);
        a.str32_imm(Reg::X10, Reg::X19, 12);
        a.ldr32_imm(Reg::X10, Reg::X19, 12);
        a.str64_imm(Reg::X10, Reg::X19, 24);
        a.ldr64_imm(Reg::X10, Reg::X19, 24);
        a.strb_reg(Reg::X2, Reg::X21, Reg::X0);
        a.ldrb_reg(Reg::X0, Reg::X21, Reg::X0);
        a.ldrsb32_reg(Reg::X0, Reg::X21, Reg::X0);
        a.strh_reg(Reg::X2, Reg::X21, Reg::X0);
        a.ldrh_reg(Reg::X0, Reg::X21, Reg::X0);
        a.ldrsh32_reg(Reg::X0, Reg::X21, Reg::X0);
        a.str32_reg(Reg::X2, Reg::X21, Reg::X0);
        a.ldr32_reg(Reg::X0, Reg::X21, Reg::X0);
        a.ldr64_reg_lsl3(Reg::X2, Reg::X27, Reg::X1);

        let expected: &[u32] = &[
            0xA9BA_7BFD, // stp x29, x30, [sp, #-96]!
            0xA8C6_7BFD, // ldp x29, x30, [sp], #96
            0xA901_53F3, // stp x19, x20, [sp, #16]
            0xA941_53F3, // ldp x19, x20, [sp, #16]
            0x9100_03FD, // mov x29, sp
            0xD65F_03C0, // ret
            0xD503_201F, // nop
            0xD61F_0200, // br x16
            0xD63F_0200, // blr x16
            0x5282_4680, // movz w0, #0x1234
            0x72AA_CF00, // movk w0, #0x5678, lsl #16
            0x1280_0000, // movn w0, #0
            0xAA01_03E0, // mov x0, x1
            0x2A01_03E0, // mov w0, w1
            0x2A21_03E0, // mvn w0, w1
            0x113F_FC20, // add w0, w1, #4095
            0x3100_0420, // adds w0, w1, #1
            0x513F_FC20, // sub w0, w1, #4095
            0x7100_0420, // subs w0, w1, #1
            0x913F_FC20, // add x0, x1, #4095
            0xD13F_FC20, // sub x0, x1, #4095
            0x7120_001F, // cmp w0, #0x800
            0x7148_001F, // cmp w0, #512, lsl #12
            0x0B02_0020, // add w0, w1, w2
            0x2B02_0020, // adds w0, w1, w2
            0x4B02_0020, // sub w0, w1, w2
            0x6B02_0020, // subs w0, w1, w2
            0x6B01_001F, // cmp w0, w1
            0x8B02_0020, // add x0, x1, x2
            0x8B01_1301, // add x1, x24, x1, lsl #4
            0xCB02_0020, // sub x0, x1, x2
            0xEB17_02DF, // cmp x22, x23
            0x0A02_0020, // and w0, w1, w2
            0x0A22_0020, // bic w0, w1, w2
            0x2A02_0020, // orr w0, w1, w2
            0xAA02_0020, // orr x0, x1, x2
            0x4A02_0020, // eor w0, w1, w2
            0x6A01_001F, // tst w0, w1
            0x531C_6C20, // lsl w0, w1, #4
            0x5302_7C20, // lsr w0, w1, #2
            0x131F_7C20, // asr w0, w1, #31
            0xD360_FC01, // lsr x1, x0, #32
            0x5302_5001, // ubfx w1, w0, #2, #19
            0x1AC1_2000, // lslv w0, w0, w1
            0x1AC1_2400, // lsrv w0, w0, w1
            0x1AC1_2800, // asrv w0, w0, w1
            0x9AC3_2442, // lsrv x2, x2, x3
            0x9B21_7C00, // smull x0, w0, w1
            0x9BA1_7C00, // umull x0, w0, w1
            0x1A9F_A7E0, // cset w0, lt
            0x1A9F_27E0, // cset w0, lo
            0x3900_1E6A, // strb w10, [x19, #7]
            0x3940_1E6A, // ldrb w10, [x19, #7]
            0xB900_0E6A, // str w10, [x19, #12]
            0xB940_0E6A, // ldr w10, [x19, #12]
            0xF900_0E6A, // str x10, [x19, #24]
            0xF940_0E6A, // ldr x10, [x19, #24]
            0x3820_6AA2, // strb w2, [x21, x0]
            0x3860_6AA0, // ldrb w0, [x21, x0]
            0x38E0_6AA0, // ldrsb w0, [x21, x0]
            0x7820_6AA2, // strh w2, [x21, x0]
            0x7860_6AA0, // ldrh w0, [x21, x0]
            0x78E0_6AA0, // ldrsh w0, [x21, x0]
            0xB820_6AA2, // str w2, [x21, x0]
            0xB860_6AA0, // ldr w0, [x21, x0]
            0xF861_7B62, // ldr x2, [x27, x1, lsl #3]
        ];
        assert_eq!(a.finish(), expected);
    }

    #[test]
    fn a64_forward_and_backward_branch_fixups_encode_signed_word_deltas() {
        let mut a = Asm::new();
        let top = a.new_label();
        let done = a.new_label();
        a.bind(top);
        a.b_cond(Cond::Ne, done); // word 0 -> word 4 (+4)
        a.cbz32(Reg::X0, done); // word 1 -> word 4 (+3)
        a.tbnz(Reg::X2, 0, done); // word 2 -> word 4 (+2)
        a.b(top); // word 3 -> word 0 (-3)
        a.bind(done);
        a.ret();

        let w = a.finish();
        assert_eq!(w[0], 0x5400_0081); // b.ne +4
        assert_eq!(w[1], 0x3400_0060); // cbz w0, +3
        assert_eq!(w[2], 0x3700_0042); // tbnz x2, #0, +2
        assert_eq!(w[3], 0x17FF_FFFD); // b -3
        assert_eq!(w[4], 0xD65F_03C0); // ret
    }
}
