//! Pure-Rust AArch64 and 128-bit NEON machine-code emitter for VU0/VU1.
//!
//! Covers the exact ARMv8-A GPR, branch, load/store, FPCR, scalar FP32, and
//! 128-bit AdvSIMD (`4S` / `16B`) subset needed by `jit_a64.rs` with zero
//! external dependencies and `#![forbid(unsafe_code)]`. Platform-reserved
//! `X18` is intentionally omitted from [`Reg`] so emitted code is safe across
//! Linux, Android, macOS Apple Silicon, and Windows ARM64.
#![forbid(unsafe_code)]

/// AArch64 general-purpose register (`X18` intentionally omitted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub(crate) enum Reg {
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
    /// Architectural stack pointer / zero register encoding (`31`).
    Sp = 31,
}

impl Reg {
    #[inline]
    pub(crate) const fn enc(self) -> u32 {
        self as u32
    }
}

/// Zero register encoding (`XZR` / `WZR`).
pub(crate) const XZR: u32 = 31;

/// AArch64 128-bit NEON / scalar FP register (`V0..=V31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub(crate) enum VReg {
    V0 = 0,
    V1 = 1,
    V2 = 2,
    V3 = 3,
    V4 = 4,
    V5 = 5,
    V6 = 6,
    V7 = 7,
    V8 = 8,
    V9 = 9,
    V10 = 10,
    V11 = 11,
    V12 = 12,
    V13 = 13,
    V14 = 14,
    V15 = 15,
    V16 = 16,
    V17 = 17,
    V18 = 18,
    V19 = 19,
    V20 = 20,
    V21 = 21,
    V22 = 22,
    V23 = 23,
    V24 = 24,
    V25 = 25,
    V26 = 26,
    V27 = 27,
    V28 = 28,
    V29 = 29,
    V30 = 30,
    V31 = 31,
}

impl VReg {
    #[inline]
    pub(crate) const fn enc(self) -> u32 {
        self as u32
    }
}

/// ARMv8-A branch and conditional-select condition codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(dead_code)]
pub(crate) enum Cond {
    Eq = 0b0000,
    Ne = 0b0001,
    Hs = 0b0010,
    Lo = 0b0011,
    Mi = 0b0100,
    Pl = 0b0101,
    Hi = 0b1000,
    Ls = 0b1001,
    Ge = 0b1010,
    Lt = 0b1011,
    Gt = 0b1100,
    Le = 0b1101,
}

impl Cond {
    #[inline]
    const fn enc(self) -> u32 {
        self as u32
    }

    #[inline]
    const fn invert_enc(self) -> u32 {
        (self as u32) ^ 1
    }
}

/// Label handle resolved when [`Asm::bind`] and [`Asm::finish`] run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Label(usize);

#[derive(Clone, Copy, Debug)]
enum FixupKind {
    /// 26-bit signed word offset (`B`).
    B26,
    /// 19-bit signed word offset at bits `23:5` (`B.cond`, `CBZ`, `CBNZ`).
    Imm19,
    /// 14-bit signed word offset at bits `18:5` (`TBZ`, `TBNZ`).
    Imm14,
}

#[derive(Clone, Copy, Debug)]
struct Fixup {
    /// Byte offset of the 32-bit instruction to patch.
    site: usize,
    label: Label,
    kind: FixupKind,
}

/// Encodes an AArch64 `B rel26` word from `site` to `target` (both 4-byte aligned).
#[inline]
pub(crate) fn encode_b_rel26(site: *const u8, target: *const u8) -> u32 {
    let diff_bytes = (target as isize).wrapping_sub(site as isize);
    debug_assert_eq!(diff_bytes & 3, 0, "AArch64 branch target must be 4-byte aligned");
    let words = diff_bytes >> 2;
    debug_assert!(
        (-(1 << 25)..(1 << 25)).contains(&words),
        "AArch64 B rel26 out of +/-128 MiB range"
    );
    0x1400_0000 | ((words as u32) & 0x03FF_FFFF)
}

/// One-pass AArch64 + NEON instruction assembler.
pub(crate) struct Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

#[allow(dead_code)]
impl Asm {
    pub(crate) fn new() -> Self {
        Self { buf: Vec::with_capacity(8192), labels: Vec::new(), fixups: Vec::new() }
    }

    pub(crate) fn clear(&mut self) {
        self.buf.clear();
        self.labels.clear();
        self.fixups.clear();
    }

    pub(crate) fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    pub(crate) fn bind(&mut self, label: Label) {
        debug_assert!(self.labels[label.0].is_none(), "label bound twice");
        self.labels[label.0] = Some(self.buf.len());
    }

    #[inline]
    pub(crate) fn emit(&mut self, word: u32) {
        self.buf.extend_from_slice(&word.to_le_bytes());
    }

    /// Resolves all label fixups and returns the assembled machine code bytes.
    pub(crate) fn finish(&mut self) -> &[u8] {
        for fix in &self.fixups {
            let target = self.labels[fix.label.0].expect("unbound AArch64 label");
            let diff = (target as isize) - (fix.site as isize);
            assert_eq!(diff & 3, 0, "unaligned branch fixup");
            let words = diff >> 2;
            let orig = u32::from_le_bytes([
                self.buf[fix.site],
                self.buf[fix.site + 1],
                self.buf[fix.site + 2],
                self.buf[fix.site + 3],
            ]);
            let patched = match fix.kind {
                FixupKind::B26 => {
                    assert!((-(1 << 25)..(1 << 25)).contains(&words), "B26 out of range");
                    (orig & !0x03FF_FFFF) | ((words as u32) & 0x03FF_FFFF)
                }
                FixupKind::Imm19 => {
                    assert!((-(1 << 18)..(1 << 18)).contains(&words), "Imm19 out of range");
                    (orig & !(0x7_FFFF << 5)) | (((words as u32) & 0x7_FFFF) << 5)
                }
                FixupKind::Imm14 => {
                    assert!((-(1 << 13)..(1 << 13)).contains(&words), "Imm14 out of range");
                    (orig & !(0x3FFF << 5)) | (((words as u32) & 0x3FFF) << 5)
                }
            };
            self.buf[fix.site..fix.site + 4].copy_from_slice(&patched.to_le_bytes());
        }
        self.fixups.clear();
        &self.buf
    }

    // -----------------------------------------------------------------------
    // Moves and immediates
    // -----------------------------------------------------------------------

    pub(crate) fn movz32(&mut self, rd: Reg, imm16: u16, shift: u8) {
        debug_assert!(matches!(shift, 0 | 16));
        let hw = u32::from(shift / 16);
        self.emit(0x5280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.enc());
    }

    pub(crate) fn movn32(&mut self, rd: Reg, imm16: u16, shift: u8) {
        debug_assert!(matches!(shift, 0 | 16));
        let hw = u32::from(shift / 16);
        self.emit(0x1280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.enc());
    }

    pub(crate) fn movk32(&mut self, rd: Reg, imm16: u16, shift: u8) {
        debug_assert!(matches!(shift, 0 | 16));
        let hw = u32::from(shift / 16);
        self.emit(0x7280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.enc());
    }

    pub(crate) fn movz64(&mut self, rd: Reg, imm16: u16, shift: u8) {
        debug_assert!(matches!(shift, 0 | 16 | 32 | 48));
        let hw = u32::from(shift / 16);
        self.emit(0xD280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.enc());
    }

    pub(crate) fn movn64(&mut self, rd: Reg, imm16: u16, shift: u8) {
        debug_assert!(matches!(shift, 0 | 16 | 32 | 48));
        let hw = u32::from(shift / 16);
        self.emit(0x9280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.enc());
    }

    pub(crate) fn movk64(&mut self, rd: Reg, imm16: u16, shift: u8) {
        debug_assert!(matches!(shift, 0 | 16 | 32 | 48));
        let hw = u32::from(shift / 16);
        self.emit(0xF280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd.enc());
    }

    /// Loads any 32-bit immediate into `Wd` (zero-extending to `Xd`) in 1 or 2 instructions.
    pub(crate) fn mov_imm32(&mut self, rd: Reg, val: u32) {
        let lo = (val & 0xFFFF) as u16;
        let hi = (val >> 16) as u16;
        if hi == 0 {
            self.movz32(rd, lo, 0);
        } else if lo == 0 {
            self.movz32(rd, hi, 16);
        } else if hi == 0xFFFF {
            self.movn32(rd, !lo, 0);
        } else if lo == 0xFFFF {
            self.movn32(rd, !hi, 16);
        } else {
            self.movz32(rd, lo, 0);
            self.movk32(rd, hi, 16);
        }
    }

    /// Loads any 64-bit immediate into `Xd` in 1..4 instructions.
    pub(crate) fn mov_imm64(&mut self, rd: Reg, val: u64) {
        if val == u64::MAX {
            self.movn64(rd, 0, 0);
            return;
        }
        let h = [
            (val & 0xFFFF) as u16,
            ((val >> 16) & 0xFFFF) as u16,
            ((val >> 32) & 0xFFFF) as u16,
            ((val >> 48) & 0xFFFF) as u16,
        ];
        let mut started = false;
        for (i, &part) in h.iter().enumerate() {
            if part != 0 {
                let sh = (i * 16) as u8;
                if !started {
                    self.movz64(rd, part, sh);
                    started = true;
                } else {
                    self.movk64(rd, part, sh);
                }
            }
        }
        if !started {
            self.movz64(rd, 0, 0);
        }
    }

    /// `MOV Xd, Xn` (`ORR Xd, XZR, Xn`, or `ADD Xd, Xn, #0` if SP is involved).
    pub(crate) fn mov_reg64(&mut self, rd: Reg, rm: Reg) {
        if rd == Reg::Sp || rm == Reg::Sp {
            self.add_imm64(rd, rm, 0);
        } else {
            self.emit(0xAA00_03E0 | (rm.enc() << 16) | rd.enc());
        }
    }

    /// `MOV Wd, Wm` (`ORR Wd, WZR, Wm`).
    pub(crate) fn mov_reg32(&mut self, rd: Reg, rm: Reg) {
        self.emit(0x2A00_03E0 | (rm.enc() << 16) | rd.enc());
    }

    // -----------------------------------------------------------------------
    // GPR ALU, shifts, extensions, compares, conditional select
    // -----------------------------------------------------------------------

    pub(crate) fn add_imm64(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0x9100_0000 | (u32::from(imm12) << 10) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn sub_imm64(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0xD100_0000 | (u32::from(imm12) << 10) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn subs_imm64(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0xF100_0000 | (u32::from(imm12) << 10) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn add_imm32(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0x1100_0000 | (u32::from(imm12) << 10) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn sub_imm32(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0x5100_0000 | (u32::from(imm12) << 10) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn add_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x8B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn sub_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0xCB00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn add_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x0B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn sub_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x4B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
    }

    /// `ADDS XZR, Xn, #imm12` (`CMN Xn, #imm12`).
    pub(crate) fn cmn_imm64(&mut self, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0xB100_0000 | (u32::from(imm12) << 10) | (rn.enc() << 5) | XZR);
    }

    /// `SUBS XZR, Xn, Xm` (`CMP Xn, Xm`).
    pub(crate) fn cmp_reg64(&mut self, rn: Reg, rm: Reg) {
        self.emit(0xEB00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | XZR);
    }

    /// `SUBS WZR, Wn, Wm` (`CMP Wn, Wm`).
    pub(crate) fn cmp_reg32(&mut self, rn: Reg, rm: Reg) {
        self.emit(0x6B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | XZR);
    }

    /// `SUBS WZR, Wn, #imm12` (`CMP Wn, #imm12`).
    pub(crate) fn cmp_imm32(&mut self, rn: Reg, imm12: u16) {
        debug_assert!(imm12 < 4096);
        self.emit(0x7100_0000 | (u32::from(imm12) << 10) | (rn.enc() << 5) | XZR);
    }

    pub(crate) fn and_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x0A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn ands_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x6A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
    }

    /// `TST Wn, Wm` (`ANDS WZR, Wn, Wm`).
    pub(crate) fn tst_reg32(&mut self, rn: Reg, rm: Reg) {
        self.emit(0x6A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | XZR);
    }

    pub(crate) fn orr_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x2A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn eor_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x4A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
    }

    pub(crate) fn bic_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit(0x0A20_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc());
    }

    /// `LSL Wd, Wn, #shift` (`UBFM Wd, Wn, #(32 - shift), #(31 - shift)`).
    pub(crate) fn lsl_imm32(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!((1..=31).contains(&shift));
        let immr = u32::from(32 - shift);
        let imms = u32::from(31 - shift);
        self.emit(0x5300_0000 | (immr << 16) | (imms << 10) | (rn.enc() << 5) | rd.enc());
    }

    /// `LSR Wd, Wn, #shift` (`UBFM Wd, Wn, #shift, #31`).
    pub(crate) fn lsr_imm32(&mut self, rd: Reg, rn: Reg, shift: u8) {
        debug_assert!((1..=31).contains(&shift));
        self.emit(0x5300_7C00 | (u32::from(shift) << 16) | (rn.enc() << 5) | rd.enc());
    }

    /// `UXTH Wd, Wn` (`UBFM Wd, Wn, #0, #15`): zero-extends low 16 bits.
    pub(crate) fn uxth32(&mut self, rd: Reg, rn: Reg) {
        self.emit(0x5300_3C00 | (rn.enc() << 5) | rd.enc());
    }

    /// `SXTH Wd, Wn` (`SBFM Wd, Wn, #0, #15`): sign-extends low 16 bits to 32 bits.
    pub(crate) fn sxth32(&mut self, rd: Reg, rn: Reg) {
        self.emit(0x1300_3C00 | (rn.enc() << 5) | rd.enc());
    }

    /// `AND Wd, Wn, #((1 << bits) - 1)` for `1 <= bits <= 31` in one instruction.
    pub(crate) fn and_low_bits32(&mut self, rd: Reg, rn: Reg, bits: u8) {
        debug_assert!((1..=31).contains(&bits));
        let imms = u32::from(bits - 1);
        self.emit(0x1200_0000 | (imms << 10) | (rn.enc() << 5) | rd.enc());
    }

    /// `CSEL Wd, Wn, Wm, cond`.
    pub(crate) fn csel32(&mut self, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit(0x1A80_0000 | (rm.enc() << 16) | (cond.enc() << 12) | (rn.enc() << 5) | rd.enc());
    }

    /// `CSET Wd, cond` (`CSINC Wd, WZR, WZR, invert(cond)`).
    pub(crate) fn cset32(&mut self, rd: Reg, cond: Cond) {
        self.emit(0x1A9F_07E0 | (cond.invert_enc() << 12) | rd.enc());
    }

    // -----------------------------------------------------------------------
    // Branches and calls
    // -----------------------------------------------------------------------

    pub(crate) fn b(&mut self, label: Label) {
        let site = self.buf.len();
        self.emit(0x1400_0000);
        self.fixups.push(Fixup { site, label, kind: FixupKind::B26 });
    }

    /// Emits a patchable 4-byte `B rel26` targeting `fallback` and returns its byte offset.
    pub(crate) fn b_patchable(&mut self, fallback: Label) -> usize {
        let site = self.buf.len();
        self.b(fallback);
        site
    }

    pub(crate) fn b_cond(&mut self, cond: Cond, label: Label) {
        let site = self.buf.len();
        self.emit(0x5400_0000 | cond.enc());
        self.fixups.push(Fixup { site, label, kind: FixupKind::Imm19 });
    }

    pub(crate) fn cbz32(&mut self, rt: Reg, label: Label) {
        let site = self.buf.len();
        self.emit(0x3400_0000 | rt.enc());
        self.fixups.push(Fixup { site, label, kind: FixupKind::Imm19 });
    }

    pub(crate) fn cbnz32(&mut self, rt: Reg, label: Label) {
        let site = self.buf.len();
        self.emit(0x3500_0000 | rt.enc());
        self.fixups.push(Fixup { site, label, kind: FixupKind::Imm19 });
    }

    pub(crate) fn cbz64(&mut self, rt: Reg, label: Label) {
        let site = self.buf.len();
        self.emit(0xB400_0000 | rt.enc());
        self.fixups.push(Fixup { site, label, kind: FixupKind::Imm19 });
    }

    pub(crate) fn tbz(&mut self, rt: Reg, bit: u8, label: Label) {
        debug_assert!(bit < 64);
        let site = self.buf.len();
        let b5 = u32::from(bit >> 5);
        let b40 = u32::from(bit & 0x1F);
        self.emit(0x3600_0000 | (b5 << 31) | (b40 << 19) | rt.enc());
        self.fixups.push(Fixup { site, label, kind: FixupKind::Imm14 });
    }

    pub(crate) fn tbnz(&mut self, rt: Reg, bit: u8, label: Label) {
        debug_assert!(bit < 64);
        let site = self.buf.len();
        let b5 = u32::from(bit >> 5);
        let b40 = u32::from(bit & 0x1F);
        self.emit(0x3700_0000 | (b5 << 31) | (b40 << 19) | rt.enc());
        self.fixups.push(Fixup { site, label, kind: FixupKind::Imm14 });
    }

    pub(crate) fn br(&mut self, rn: Reg) {
        self.emit(0xD61F_0000 | (rn.enc() << 5));
    }

    pub(crate) fn blr(&mut self, rn: Reg) {
        self.emit(0xD63F_0000 | (rn.enc() << 5));
    }

    pub(crate) fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    // -----------------------------------------------------------------------
    // System registers: FPCR
    // -----------------------------------------------------------------------

    /// `MRS Xt, FPCR`.
    pub(crate) fn mrs_fpcr(&mut self, rt: Reg) {
        self.emit(0xD53B_4400 | rt.enc());
    }

    /// `MSR FPCR, Xt`.
    pub(crate) fn msr_fpcr(&mut self, rt: Reg) {
        self.emit(0xD51B_4400 | rt.enc());
    }

    // -----------------------------------------------------------------------
    // GPR Loads and Stores
    // -----------------------------------------------------------------------

    pub(crate) fn strb_imm(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off < 4096);
        self.emit(0x3900_0000 | (off << 10) | (rn.enc() << 5) | rt.enc());
    }

    pub(crate) fn ldrh_imm(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(2) && off / 2 < 4096);
        self.emit(0x7940_0000 | ((off / 2) << 10) | (rn.enc() << 5) | rt.enc());
    }

    pub(crate) fn ldrsh32_imm(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(2) && off / 2 < 4096);
        self.emit(0x79C0_0000 | ((off / 2) << 10) | (rn.enc() << 5) | rt.enc());
    }

    pub(crate) fn strh_imm(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(2) && off / 2 < 4096);
        self.emit(0x7900_0000 | ((off / 2) << 10) | (rn.enc() << 5) | rt.enc());
    }

    pub(crate) fn ldr32_imm(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(4) && off / 4 < 4096);
        self.emit(0xB940_0000 | ((off / 4) << 10) | (rn.enc() << 5) | rt.enc());
    }

    pub(crate) fn str32_imm(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(4) && off / 4 < 4096);
        self.emit(0xB900_0000 | ((off / 4) << 10) | (rn.enc() << 5) | rt.enc());
    }

    pub(crate) fn ldr64_imm(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(8) && off / 8 < 4096);
        self.emit(0xF940_0000 | ((off / 8) << 10) | (rn.enc() << 5) | rt.enc());
    }

    pub(crate) fn str64_imm(&mut self, rt: Reg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(8) && off / 8 < 4096);
        self.emit(0xF900_0000 | ((off / 8) << 10) | (rn.enc() << 5) | rt.enc());
    }

    /// `LDRH Wt, [Xn, Xm]` (unscaled 64-bit byte index).
    pub(crate) fn ldrh_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x7860_6800 | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc());
    }

    /// `LDRH Wt, [Xn, Xm, LSL #1]` (scaled `u16` index).
    pub(crate) fn ldrh_reg_lsl1(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0x7860_7800 | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc());
    }

    /// `LDR Xt, [Xn, Xm]` (unscaled 64-bit byte index).
    pub(crate) fn ldr64_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0xF860_6800 | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc());
    }

    /// `STR Wt, [Xn, Xm]` (unscaled 64-bit byte index).
    pub(crate) fn str32_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit(0xB820_6800 | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc());
    }

    /// `STP Xt1, Xt2, [Xn, #off]` (`off` multiple of 8 in `-512..=504`).
    pub(crate) fn stp64_imm(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA900_0000 | (imm7 << 15) | (rt2.enc() << 10) | (rn.enc() << 5) | rt1.enc());
    }

    /// `LDP Xt1, Xt2, [Xn, #off]` (`off` multiple of 8 in `-512..=504`).
    pub(crate) fn ldp64_imm(&mut self, rt1: Reg, rt2: Reg, rn: Reg, off: i32) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0xA940_0000 | (imm7 << 15) | (rt2.enc() << 10) | (rn.enc() << 5) | rt1.enc());
    }

    // -----------------------------------------------------------------------
    // SIMD / FP Loads and Stores
    // -----------------------------------------------------------------------

    /// `STP Dt1, Dt2, [Xn, #off]` (saves AAPCS64 callee-saved `D8..D15`).
    pub(crate) fn stp_d_imm(&mut self, vt1: VReg, vt2: VReg, rn: Reg, off: i32) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0x6D00_0000 | (imm7 << 15) | (vt2.enc() << 10) | (rn.enc() << 5) | vt1.enc());
    }

    /// `LDP Dt1, Dt2, [Xn, #off]` (restores AAPCS64 callee-saved `D8..D15`).
    pub(crate) fn ldp_d_imm(&mut self, vt1: VReg, vt2: VReg, rn: Reg, off: i32) {
        debug_assert!(off % 8 == 0 && (-512..=504).contains(&off));
        let imm7 = ((off / 8) as u32) & 0x7F;
        self.emit(0x6D40_0000 | (imm7 << 15) | (vt2.enc() << 10) | (rn.enc() << 5) | vt1.enc());
    }

    /// `LDP Qt1, Qt2, [Xn, #off]` (`off` multiple of 16 in `-1024..=1008`).
    pub(crate) fn ldp_q_imm(&mut self, vt1: VReg, vt2: VReg, rn: Reg, off: i32) {
        debug_assert!(off % 16 == 0 && (-1024..=1008).contains(&off));
        let imm7 = ((off / 16) as u32) & 0x7F;
        self.emit(0xAD40_0000 | (imm7 << 15) | (vt2.enc() << 10) | (rn.enc() << 5) | vt1.enc());
    }

    /// `LDR Qt, [Xn, #off]` (`off` multiple of 16, `< 65536`).
    pub(crate) fn ldr_q_imm(&mut self, vt: VReg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(16) && off / 16 < 4096);
        self.emit(0x3DC0_0000 | ((off / 16) << 10) | (rn.enc() << 5) | vt.enc());
    }

    /// `STR Qt, [Xn, #off]` (`off` multiple of 16, `< 65536`).
    pub(crate) fn str_q_imm(&mut self, vt: VReg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(16) && off / 16 < 4096);
        self.emit(0x3D80_0000 | ((off / 16) << 10) | (rn.enc() << 5) | vt.enc());
    }

    /// `LDR Qt, [Xn, Xm]` (unscaled 64-bit byte index).
    pub(crate) fn ldr_q_reg(&mut self, vt: VReg, rn: Reg, rm: Reg) {
        self.emit(0x3CE0_6800 | (rm.enc() << 16) | (rn.enc() << 5) | vt.enc());
    }

    /// `STR Qt, [Xn, Xm]` (unscaled 64-bit byte index).
    pub(crate) fn str_q_reg(&mut self, vt: VReg, rn: Reg, rm: Reg) {
        self.emit(0x3CA0_6800 | (rm.enc() << 16) | (rn.enc() << 5) | vt.enc());
    }

    /// `LDR St, [Xn, #off]` (`off` multiple of 4, `< 16384`).
    pub(crate) fn ldr_s_imm(&mut self, vt: VReg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(4) && off / 4 < 4096);
        self.emit(0xBD40_0000 | ((off / 4) << 10) | (rn.enc() << 5) | vt.enc());
    }

    /// `STR St, [Xn, #off]` (`off` multiple of 4, `< 16384`).
    pub(crate) fn str_s_imm(&mut self, vt: VReg, rn: Reg, off: u32) {
        debug_assert!(off.is_multiple_of(4) && off / 4 < 4096);
        self.emit(0xBD00_0000 | ((off / 4) << 10) | (rn.enc() << 5) | vt.enc());
    }

    // -----------------------------------------------------------------------
    // 128-bit NEON SIMD (`16B` / `4S`)
    // -----------------------------------------------------------------------

    pub(crate) fn v_and(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E20_1C00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn v_bic(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E60_1C00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn v_orr(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_1C00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn v_mov(&mut self, vd: VReg, vn: VReg) {
        self.v_orr(vd, vn, vn);
    }

    pub(crate) fn v_eor(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6E20_1C00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    /// `BSL Vd.16B, Vn.16B, Vm.16B`: bit-select `Vd = (Vd & Vn) | (~Vd & Vm)`.
    pub(crate) fn v_bsl(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6E60_1C00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    /// `BIT Vd.16B, Vn.16B, Vm.16B`: insert `Vn` into `Vd` where `Vm` bits are 1.
    pub(crate) fn v_bit(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_1C00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    /// `MOVI Vd.4S, #0`.
    pub(crate) fn v_movi_zero(&mut self, vd: VReg) {
        self.emit(0x4F00_0400 | vd.enc());
    }

    pub(crate) fn v_add_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_8400 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn v_sub_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_8400 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn v_cmeq_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6EA0_8C00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn v_cmgt_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_3400 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    /// `SSHR Vd.4S, Vn.4S, #shift` (`shift` in `1..=32`).
    pub(crate) fn v_sshr_4s_imm(&mut self, vd: VReg, vn: VReg, shift: u8) {
        debug_assert!((1..=32).contains(&shift));
        let imm = u32::from(64 - shift);
        self.emit(0x4F00_0400 | (imm << 16) | (vn.enc() << 5) | vd.enc());
    }

    /// `DUP Vd.4S, Vn.S[idx]` (`idx` in `0..4`, accepts all `V0..V31`).
    pub(crate) fn v_dup_4s_elem(&mut self, vd: VReg, vn: VReg, idx: u8) {
        debug_assert!(idx < 4);
        let imm5 = (u32::from(idx) << 3) | 0b0100;
        self.emit(0x4E00_0400 | (imm5 << 16) | (vn.enc() << 5) | vd.enc());
    }

    /// `DUP Vd.4S, Wn`.
    pub(crate) fn v_dup_4s_gpr(&mut self, vd: VReg, rn: Reg) {
        self.emit(0x4E04_0C00 | (rn.enc() << 5) | vd.enc());
    }

    /// `UMOV Wd, Vn.S[idx]` (`idx` in `0..4`, accepts all `V0..V31`).
    pub(crate) fn v_umov_w(&mut self, rd: Reg, vn: VReg, idx: u8) {
        debug_assert!(idx < 4);
        let imm5 = (u32::from(idx) << 3) | 0b0100;
        self.emit(0x0E00_3C00 | (imm5 << 16) | (vn.enc() << 5) | rd.enc());
    }

    /// `MOV Vd.S[dst_idx], Vn.S[src_idx]` (`INS`).
    pub(crate) fn v_ins_4s_elem(&mut self, vd: VReg, dst_idx: u8, vn: VReg, src_idx: u8) {
        debug_assert!(dst_idx < 4 && src_idx < 4);
        let imm5 = (u32::from(dst_idx) << 3) | 0b0100;
        let imm4 = u32::from(src_idx) << 2;
        self.emit(0x6E00_0400 | (imm5 << 16) | (imm4 << 11) | (vn.enc() << 5) | vd.enc());
    }

    /// `EXT Vd.16B, Vn.16B, Vm.16B, #index` (`index` in `0..16`).
    pub(crate) fn v_ext(&mut self, vd: VReg, vn: VReg, vm: VReg, index: u8) {
        debug_assert!(index < 16);
        self.emit(
            0x6E00_0000 | (vm.enc() << 16) | (u32::from(index) << 11) | (vn.enc() << 5) | vd.enc(),
        );
    }

    /// `ADDV Sd, Vn.4S`: horizontal unsigned sum of all four 32-bit lanes into `Sd`.
    pub(crate) fn v_addv_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4EB1_B800 | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn v_fadd_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4E20_D400 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn v_fsub_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x4EA0_D400 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn v_fmul_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x6E20_DC00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    /// `FMUL Vd.4S, Vn.4S, Vm.S[idx]` (`vm` MUST be in `V0..=V15`).
    pub(crate) fn v_fmul_elem_4s(&mut self, vd: VReg, vn: VReg, vm: VReg, idx: u8) {
        debug_assert!(vm.enc() < 16 && idx < 4);
        let h = u32::from((idx >> 1) & 1);
        let l = u32::from(idx & 1);
        self.emit(
            0x4F80_9000 | (l << 21) | (vm.enc() << 16) | (h << 11) | (vn.enc() << 5) | vd.enc(),
        );
    }

    /// `FCVTZS Vd.4S, Vn.4S` (truncate float -> signed i32, saturating +/-overflow).
    pub(crate) fn v_fcvtzs_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4EA1_B800 | (vn.enc() << 5) | vd.enc());
    }

    /// `SCVTF Vd.4S, Vn.4S` (signed i32 -> float).
    pub(crate) fn v_scvtf_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x4E21_D800 | (vn.enc() << 5) | vd.enc());
    }

    // -----------------------------------------------------------------------
    // Scalar FP32 (`DIV`, `SQRT`, `RSQRT`, GPR<->S transfers)
    // -----------------------------------------------------------------------

    pub(crate) fn fdiv_s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit(0x1E20_1800 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn fsqrt_s(&mut self, vd: VReg, vn: VReg) {
        self.emit(0x1E21_C000 | (vn.enc() << 5) | vd.enc());
    }

    pub(crate) fn fmov_w_to_s(&mut self, vd: VReg, rn: Reg) {
        self.emit(0x1E27_0000 | (rn.enc() << 5) | vd.enc());
    }

    pub(crate) fn fmov_s_to_w(&mut self, rd: Reg, vn: VReg) {
        self.emit(0x1E26_0000 | (vn.enc() << 5) | rd.enc());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word_of(f: impl FnOnce(&mut Asm)) -> u32 {
        let mut a = Asm::new();
        f(&mut a);
        let bytes = a.finish();
        assert_eq!(bytes.len(), 4, "expected single 32-bit instruction, got {}", bytes.len());
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    #[test]
    fn a64_neon_and_fpcr_encodings_match_armv8_reference_words() {
        // Every word below is verified bit-for-bit against `clang -target aarch64-linux-gnu -c`.
        let cases: &[(&str, u32, u32)] = &[
            ("mrs x27, fpcr", word_of(|a| a.mrs_fpcr(Reg::X27)), 0xD53B_441B),
            ("msr fpcr, x0", word_of(|a| a.msr_fpcr(Reg::X0)), 0xD51B_4400),
            ("uxth w8, w0", word_of(|a| a.uxth32(Reg::X8, Reg::X0)), 0x5300_3C08),
            ("sxth w0, w8", word_of(|a| a.sxth32(Reg::X0, Reg::X8)), 0x1300_3D00),
            (
                "and w0, w8, #0x3ff",
                word_of(|a| a.and_low_bits32(Reg::X0, Reg::X8, 10)),
                0x1200_2500,
            ),
            ("and w0, w8, #0xff", word_of(|a| a.and_low_bits32(Reg::X0, Reg::X8, 8)), 0x1200_1D00),
            ("umov w2, v16.s[3]", word_of(|a| a.v_umov_w(Reg::X2, VReg::V16, 3)), 0x0E1C_3E02),
            (
                "stp d8, d9, [sp, #96]",
                word_of(|a| a.stp_d_imm(VReg::V8, VReg::V9, Reg::Sp, 96)),
                0x6D06_27E8,
            ),
            (
                "ldp d14, d15, [sp, #144]",
                word_of(|a| a.ldp_d_imm(VReg::V14, VReg::V15, Reg::Sp, 144)),
                0x6D49_3FEE,
            ),
            ("ldr q16, [x20, #32]", word_of(|a| a.ldr_q_imm(VReg::V16, Reg::X20, 32)), 0x3DC0_0A90),
            ("str q0, [x20, #48]", word_of(|a| a.str_q_imm(VReg::V0, Reg::X20, 48)), 0x3D80_0E80),
            (
                "ldr q0, [x24, x1]",
                word_of(|a| a.ldr_q_reg(VReg::V0, Reg::X24, Reg::X1)),
                0x3CE1_6B00,
            ),
            (
                "str q0, [x24, x1]",
                word_of(|a| a.str_q_reg(VReg::V0, Reg::X24, Reg::X1)),
                0x3CA1_6B00,
            ),
            ("ldr s1, [x19, #16]", word_of(|a| a.ldr_s_imm(VReg::V1, Reg::X19, 16)), 0xBD40_1261),
            ("str s0, [x19, #20]", word_of(|a| a.str_s_imm(VReg::V0, Reg::X19, 20)), 0xBD00_1660),
            (
                "and v3.16b, v0.16b, v8.16b",
                word_of(|a| a.v_and(VReg::V3, VReg::V0, VReg::V8)),
                0x4E28_1C03,
            ),
            (
                "bic v2.16b, v0.16b, v3.16b",
                word_of(|a| a.v_bic(VReg::V2, VReg::V0, VReg::V3)),
                0x4E63_1C02,
            ),
            (
                "orr v2.16b, v2.16b, v9.16b",
                word_of(|a| a.v_orr(VReg::V2, VReg::V2, VReg::V9)),
                0x4EA9_1C42,
            ),
            (
                "eor v2.16b, v2.16b, v4.16b",
                word_of(|a| a.v_eor(VReg::V2, VReg::V2, VReg::V4)),
                0x6E24_1C42,
            ),
            (
                "bsl v3.16b, v1.16b, v0.16b",
                word_of(|a| a.v_bsl(VReg::V3, VReg::V1, VReg::V0)),
                0x6E60_1C23,
            ),
            (
                "bit v0.16b, v2.16b, v3.16b",
                word_of(|a| a.v_bit(VReg::V0, VReg::V2, VReg::V3)),
                0x6EA3_1C40,
            ),
            ("movi v3.4s, #0", word_of(|a| a.v_movi_zero(VReg::V3)), 0x4F00_0403),
            (
                "add v0.4s, v0.4s, v4.4s",
                word_of(|a| a.v_add_4s(VReg::V0, VReg::V0, VReg::V4)),
                0x4EA4_8400,
            ),
            (
                "sub v2.4s, v2.4s, v4.4s",
                word_of(|a| a.v_sub_4s(VReg::V2, VReg::V2, VReg::V4)),
                0x6EA4_8442,
            ),
            (
                "cmeq v3.4s, v3.4s, v8.4s",
                word_of(|a| a.v_cmeq_4s(VReg::V3, VReg::V3, VReg::V8)),
                0x6EA8_8C63,
            ),
            (
                "cmgt v2.4s, v2.4s, v3.4s",
                word_of(|a| a.v_cmgt_4s(VReg::V2, VReg::V2, VReg::V3)),
                0x4EA3_3442,
            ),
            (
                "sshr v4.4s, v0.4s, #31",
                word_of(|a| a.v_sshr_4s_imm(VReg::V4, VReg::V0, 31)),
                0x4F21_0404,
            ),
            (
                "dup v1.4s, v16.s[2]",
                word_of(|a| a.v_dup_4s_elem(VReg::V1, VReg::V16, 2)),
                0x4E14_0601,
            ),
            ("dup v0.4s, w0", word_of(|a| a.v_dup_4s_gpr(VReg::V0, Reg::X0)), 0x4E04_0C00),
            (
                "mov v2.s[2], v0.s[0]",
                word_of(|a| a.v_ins_4s_elem(VReg::V2, 2, VReg::V0, 0)),
                0x6E14_0402,
            ),
            (
                "mov v3.s[2], v1.s[1]",
                word_of(|a| a.v_ins_4s_elem(VReg::V3, 2, VReg::V1, 1)),
                0x6E14_2423,
            ),
            (
                "ext v2.16b, v0.16b, v0.16b, #4",
                word_of(|a| a.v_ext(VReg::V2, VReg::V0, VReg::V0, 4)),
                0x6E00_2002,
            ),
            ("addv s2, v2.4s", word_of(|a| a.v_addv_4s(VReg::V2, VReg::V2)), 0x4EB1_B842),
            (
                "fadd v0.4s, v0.4s, v1.4s",
                word_of(|a| a.v_fadd_4s(VReg::V0, VReg::V0, VReg::V1)),
                0x4E21_D400,
            ),
            (
                "fsub v1.4s, v12.4s, v0.4s",
                word_of(|a| a.v_fsub_4s(VReg::V1, VReg::V12, VReg::V0)),
                0x4EA0_D581,
            ),
            (
                "fmul v0.4s, v0.4s, v1.4s",
                word_of(|a| a.v_fmul_4s(VReg::V0, VReg::V0, VReg::V1)),
                0x6E21_DC00,
            ),
            (
                "fmul v0.4s, v0.4s, v7.s[3]",
                word_of(|a| a.v_fmul_elem_4s(VReg::V0, VReg::V0, VReg::V7, 3)),
                0x4FA7_9800,
            ),
            ("fcvtzs v0.4s, v0.4s", word_of(|a| a.v_fcvtzs_4s(VReg::V0, VReg::V0)), 0x4EA1_B800),
            ("scvtf v0.4s, v0.4s", word_of(|a| a.v_scvtf_4s(VReg::V0, VReg::V0)), 0x4E21_D800),
            ("fdiv s0, s0, s1", word_of(|a| a.fdiv_s(VReg::V0, VReg::V0, VReg::V1)), 0x1E21_1800),
            ("fsqrt s0, s0", word_of(|a| a.fsqrt_s(VReg::V0, VReg::V0)), 0x1E21_C000),
            ("fmov s0, w0", word_of(|a| a.fmov_w_to_s(VReg::V0, Reg::X0)), 0x1E27_0000),
            ("fmov w2, s2", word_of(|a| a.fmov_s_to_w(Reg::X2, VReg::V2)), 0x1E26_0042),
            (
                "ldrh w1, [x24, x0]",
                word_of(|a| a.ldrh_reg(Reg::X1, Reg::X24, Reg::X0)),
                0x7860_6B01,
            ),
            (
                "ldrh w1, [x19, x0, lsl #1]",
                word_of(|a| a.ldrh_reg_lsl1(Reg::X1, Reg::X19, Reg::X0)),
                0x7860_7A61,
            ),
            (
                "ldr x16, [x25, x0]",
                word_of(|a| a.ldr64_reg(Reg::X16, Reg::X25, Reg::X0)),
                0xF860_6B30,
            ),
            (
                "str w1, [x24, x0]",
                word_of(|a| a.str32_reg(Reg::X1, Reg::X24, Reg::X0)),
                0xB820_6B01,
            ),
            ("cmn x2, #1", word_of(|a| a.cmn_imm64(Reg::X2, 1)), 0xB100_045F),
            (
                "csel w2, w3, w4, eq",
                word_of(|a| a.csel32(Reg::X2, Reg::X3, Reg::X4, Cond::Eq)),
                0x1A84_0062,
            ),
            ("cset w0, ne", word_of(|a| a.cset32(Reg::X0, Cond::Ne)), 0x1A9F_07E0),
            (
                "tbz x0, #31, #0",
                word_of(|a| {
                    let l = a.new_label();
                    a.bind(l);
                    a.tbz(Reg::X0, 31, l);
                }),
                0x36F8_0000,
            ),
            (
                "tbnz w1, #15, #0",
                word_of(|a| {
                    let l = a.new_label();
                    a.bind(l);
                    a.tbnz(Reg::X1, 15, l);
                }),
                0x3778_0001,
            ),
        ];
        for &(mnemonic, got, expected) in cases {
            assert_eq!(
                got, expected,
                "encoding mismatch for `{mnemonic}`: got 0x{got:08X}, expected 0x{expected:08X}"
            );
        }
    }

    #[test]
    fn a64_branch_fixups_and_patchable_b_encode_signed_word_deltas() {
        let mut a = Asm::new();
        let top = a.new_label();
        let end = a.new_label();
        a.bind(top);
        a.b_cond(Cond::Ne, end);
        let site = a.b_patchable(end);
        a.cbz32(Reg::X0, end);
        a.b(top);
        a.bind(end);
        a.ret();
        let bytes = a.finish();
        assert_eq!(bytes.len(), 20);
        let w = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(site, 4);
        assert_eq!(w(0), 0x5400_0081); // b.ne +4 words
        assert_eq!(w(1), 0x1400_0003); // b +3 words
        assert_eq!(w(2), 0x3400_0040); // cbz w0, +2 words
        assert_eq!(w(3), 0x17FF_FFFD); // b -3 words
        assert_eq!(w(4), 0xD65F_03C0); // ret
        assert_eq!(encode_b_rel26(0x1004 as *const u8, 0x1010 as *const u8), 0x1400_0003);
        assert_eq!(encode_b_rel26(0x100C as *const u8, 0x1000 as *const u8), 0x17FF_FFFD);
    }
}
