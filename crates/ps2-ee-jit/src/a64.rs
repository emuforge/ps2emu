//! Safe, zero-unsafe 1-pass AArch64 + AdvSIMD (NEON) machine-code assembler for `ps2-ee-jit`.
//!
//! Emits fixed-width 32-bit ARMv8-A instructions into a reusable byte buffer
//! that is copied into `forge_jit_memory::CodeMemory`. Covers 64-bit/32-bit
//! integer ALU, bitfield/shift, multiply/divide, branches (with label fixups
//! and patchable `b rel26` direct block chaining), GPR/SIMD loads and stores,
//! 128-bit NEON integer and 4-wide float SIMD (for EE MMI and VU0/VU1 vectors),
//! and scalar IEEE-754 floating-point (for EE COP1 and VU scalar ops).
#![forbid(unsafe_code)]
#![allow(dead_code)]

/// ARMv8-A `NOP` instruction (`HINT #0`).
pub const NOP: u32 = 0xD503_201F;

/// AArch64 general-purpose registers in hardware encoding order (`0..=31`).
///
/// Register `31` (`Xzr` / `Sp`) encodes `SP` in base-register and add/sub
/// immediate instructions, and `XZR`/`WZR` in data-processing register,
/// `MOVZ`/`MOVK`/`MOVN`, transfer-value, and compare-and-branch instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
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
    X18 = 18,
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
    Xzr = 31,
}

impl Reg {
    /// Frame pointer (`X29`, AAPCS64).
    pub const FP: Self = Self::X29;
    /// Link register (`X30`, AAPCS64).
    pub const LR: Self = Self::X30;
    /// Stack pointer (`SP`, encoding `31` in SP-capable slots).
    pub const SP: Self = Self::Xzr;

    #[inline(always)]
    pub const fn enc(self) -> u32 {
        self as u32
    }
}

/// AArch64 128-bit AdvSIMD (NEON) / scalar FP registers (`V0..=V31`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VReg {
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
    #[inline(always)]
    pub const fn enc(self) -> u32 {
        self as u32
    }
}

/// AArch64 condition codes (`0x0..=0xE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    /// Equal (`Z == 1`).
    Eq = 0x0,
    /// Not equal (`Z == 0`).
    Ne = 0x1,
    /// Carry set / unsigned higher or same (`C == 1`).
    Cs = 0x2,
    /// Carry clear / unsigned lower (`C == 0`).
    Cc = 0x3,
    /// Minus / negative (`N == 1`).
    Mi = 0x4,
    /// Plus / positive or zero (`N == 0`).
    Pl = 0x5,
    /// Signed overflow (`V == 1`).
    Vs = 0x6,
    /// No signed overflow (`V == 0`).
    Vc = 0x7,
    /// Unsigned higher (`C == 1 && Z == 0`).
    Hi = 0x8,
    /// Unsigned lower or same (`!(C == 1 && Z == 0)`).
    Ls = 0x9,
    /// Signed greater than or equal (`N == V`).
    Ge = 0xA,
    /// Signed less than (`N != V`).
    Lt = 0xB,
    /// Signed greater than (`Z == 0 && N == V`).
    Gt = 0xC,
    /// Signed less than or equal (`!(Z == 0 && N == V)`).
    Le = 0xD,
    /// Always.
    Al = 0xE,
}

impl Cond {
    /// Unsigned higher or same (alias of [`Cond::Cs`]).
    pub const HS: Self = Self::Cs;
    /// Unsigned lower (alias of [`Cond::Cc`]).
    pub const LO: Self = Self::Cc;

    /// Returns the logical inverse condition (`Eq <-> Ne`, `Lt <-> Ge`, etc.).
    #[inline(always)]
    #[must_use]
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Cs => Self::Cc,
            Self::Cc => Self::Cs,
            Self::Mi => Self::Pl,
            Self::Pl => Self::Mi,
            Self::Vs => Self::Vc,
            Self::Vc => Self::Vs,
            Self::Hi => Self::Ls,
            Self::Ls => Self::Hi,
            Self::Ge => Self::Lt,
            Self::Lt => Self::Ge,
            Self::Gt => Self::Le,
            Self::Le => Self::Gt,
            Self::Al => Self::Al,
        }
    }

    #[inline(always)]
    pub const fn enc(self) -> u32 {
        self as u32
    }
}

/// Shift type for AArch64 shifted-register operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Shift {
    Lsl = 0,
    Lsr = 1,
    Asr = 2,
    Ror = 3,
}

/// Extend option for AArch64 extended-register operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Extend {
    Uxtb = 0,
    Uxth = 1,
    Uxtw = 2,
    Uxtx = 3,
    Sxtb = 4,
    Sxth = 5,
    Sxtw = 6,
    Sxtx = 7,
}

/// 128-bit AdvSIMD (NEON) vector element arrangement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VecSize {
    /// `16B`: 16 x 8-bit lanes.
    B16 = 0,
    /// `8H`: 8 x 16-bit lanes.
    H8 = 1,
    /// `4S`: 4 x 32-bit lanes.
    S4 = 2,
    /// `2D`: 2 x 64-bit lanes.
    D2 = 3,
}

impl VecSize {
    #[inline(always)]
    const fn size_bits(self) -> u32 {
        self as u32
    }

    #[inline(always)]
    const fn lane_bits(self) -> u8 {
        8 << (self as u8)
    }

    #[inline(always)]
    const fn lane_count(self) -> u8 {
        16 >> (self as u8)
    }
}

/// Forward or backward branch label inside one assembled block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

#[derive(Clone, Copy, Debug)]
enum FixupKind {
    /// 26-bit signed word offset at bits `25:0` (`B`, `BL`).
    B26,
    /// 19-bit signed word offset at bits `23:5` (`B.cond`, `CBZ`, `CBNZ`).
    Cond19,
    /// 14-bit signed word offset at bits `18:5` (`TBZ`, `TBNZ`).
    Tbz14,
}

struct Fixup {
    offset: usize,
    label: Label,
    kind: FixupKind,
}

/// Encodes an unconditional `B <byte_offset>` instruction word (`±128 MiB`, 4-byte aligned).
#[inline]
#[must_use]
pub const fn encode_b_rel26(byte_offset: isize) -> Option<u32> {
    if (byte_offset & 3) != 0 {
        return None;
    }
    let imm26 = byte_offset >> 2;
    if imm26 < -(1 << 25) || imm26 >= (1 << 25) {
        return None;
    }
    Some(0x1400_0000 | ((imm26 as u32) & 0x03FF_FFFF))
}

/// Encodes an unconditional `BL <byte_offset>` instruction word (`±128 MiB`, 4-byte aligned).
#[inline]
#[must_use]
pub const fn encode_bl_rel26(byte_offset: isize) -> Option<u32> {
    if (byte_offset & 3) != 0 {
        return None;
    }
    let imm26 = byte_offset >> 2;
    if imm26 < -(1 << 25) || imm26 >= (1 << 25) {
        return None;
    }
    Some(0x9400_0000 | ((imm26 as u32) & 0x03FF_FFFF))
}

/// Patches a 4-byte slot at `at_offset` inside `code` with `B (target_offset - at_offset)`.
///
/// Returns `false` if offsets are unaligned, out of bounds, or exceed the ±128 MiB `B` range.
#[inline]
pub fn patch_b_rel26(code: &mut [u8], at_offset: usize, target_offset: usize) -> bool {
    if at_offset.checked_add(4).is_none_or(|end| end > code.len()) {
        return false;
    }
    let rel = (target_offset as isize) - (at_offset as isize);
    let Some(word) = encode_b_rel26(rel) else {
        return false;
    };
    code[at_offset..at_offset + 4].copy_from_slice(&word.to_le_bytes());
    true
}

/// Encodes a 64-bit ARMv8-A logical bitmask immediate as `(N, immr, imms)`.
///
/// Returns `None` for all-zero, all-ones, or non-repeating patterns that cannot be
/// represented as a rotated contiguous run of ones replicated across power-of-two elements.
#[must_use]
pub const fn encode_logical_imm64(val: u64) -> Option<(u32, u32, u32)> {
    if val == 0 || val == u64::MAX {
        return None;
    }
    // Find the smallest element size (2, 4, 8, 16, 32, or 64) for which `val` repeats.
    let mut size: u32 = 2;
    while size < 64 {
        let half = val ^ val.rotate_right(size);
        if half == 0 {
            break;
        }
        size <<= 1;
    }
    let mask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    let elem = val & mask;
    if elem == 0 || elem == mask {
        return None;
    }
    // Rotate `elem` right inside `size` bits so that bit 0 is 1 and bit (size - 1) is 0.
    // Then a valid pattern has all 1s contiguous at the bottom (`ones == trailing_ones`).
    let ones = elem.count_ones();
    let mut rot = 0u32;
    let mut found = false;
    while rot < size {
        let rotated = if size == 64 {
            elem.rotate_right(rot)
        } else {
            ((elem >> rot) | (elem << (size - rot))) & mask
        };
        if rotated == (1u64 << ones) - 1 {
            found = true;
            break;
        }
        rot += 1;
    }
    if !found {
        return None;
    }
    // ARMv8-A decodes by rotating a contiguous run of `ones` right by `immr`.
    // We rotated `elem` right by `rot` to get `(1 << ones) - 1`, so `elem` is
    // `(1 << ones) - 1` rotated left by `rot` == rotated right by `(size - rot) % size`.
    let immr = (size - rot) & (size - 1);
    let n = if size == 64 { 1 } else { 0 };
    let imms = (0u32.wrapping_sub(size << 1) & 0x3F) | (ones - 1);
    Some((n, immr, imms))
}

/// Encodes a 32-bit ARMv8-A logical bitmask immediate as `(immr, imms)` (`N` is always 0).
#[must_use]
pub const fn encode_logical_imm32(val: u32) -> Option<(u32, u32)> {
    if val == 0 || val == u32::MAX {
        return None;
    }
    let replicated = (val as u64) | ((val as u64) << 32);
    let Some((n, immr, imms)) = encode_logical_imm64(replicated) else {
        return None;
    };
    if n != 0 {
        return None;
    }
    Some((immr, imms))
}

/// One-pass AArch64 + NEON machine-code buffer.
pub struct Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl Default for Asm {
    fn default() -> Self {
        Self::new()
    }
}

impl Asm {
    /// Creates an empty reusable assembler buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(4096),
            labels: Vec::with_capacity(64),
            fixups: Vec::with_capacity(64),
        }
    }

    /// Clears the buffer and label tables for the next block.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.labels.clear();
        self.fixups.clear();
    }

    /// Current emitted byte offset (always a multiple of 4).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Whether no instructions have been emitted yet.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Allocates a new unbound label.
    #[inline]
    pub fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    /// Binds `label` to the current byte offset.
    #[inline]
    pub fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.buf.len());
    }

    /// Returns the bound byte offset of `label` within the finished block buffer.
    #[inline]
    #[must_use]
    pub fn label_offset(&self, label: Label) -> usize {
        self.labels[label.0].expect("a64 label must be bound before querying offset")
    }

    /// Resolves all label fixups and returns the assembled machine code slice.
    pub fn finish(&mut self) -> &[u8] {
        for f in &self.fixups {
            let target = self.labels[f.label.0].expect("unbound a64 label");
            let rel_bytes = (target as isize) - (f.offset as isize);
            debug_assert_eq!(rel_bytes & 3, 0, "a64 branch target must be 4-byte aligned");
            let rel_words = rel_bytes >> 2;
            let mut word = u32::from_le_bytes([
                self.buf[f.offset],
                self.buf[f.offset + 1],
                self.buf[f.offset + 2],
                self.buf[f.offset + 3],
            ]);
            match f.kind {
                FixupKind::B26 => {
                    assert!(
                        (-(1 << 25)..(1 << 25)).contains(&rel_words),
                        "a64 b/bl rel26 overflow: {rel_words}"
                    );
                    word = (word & !0x03FF_FFFF) | ((rel_words as u32) & 0x03FF_FFFF);
                }
                FixupKind::Cond19 => {
                    assert!(
                        (-(1 << 18)..(1 << 18)).contains(&rel_words),
                        "a64 cond19 branch overflow: {rel_words}"
                    );
                    word = (word & !(0x0007_FFFF << 5)) | (((rel_words as u32) & 0x0007_FFFF) << 5);
                }
                FixupKind::Tbz14 => {
                    assert!(
                        (-(1 << 13)..(1 << 13)).contains(&rel_words),
                        "a64 tbz/tbnz rel14 overflow: {rel_words}"
                    );
                    word = (word & !(0x3FFF << 5)) | (((rel_words as u32) & 0x3FFF) << 5);
                }
            }
            self.buf[f.offset..f.offset + 4].copy_from_slice(&word.to_le_bytes());
        }
        &self.buf
    }

    /// Emits a raw 32-bit little-endian AArch64 instruction word.
    #[inline(always)]
    pub fn emit32(&mut self, word: u32) {
        self.buf.extend_from_slice(&word.to_le_bytes());
    }

    // -------------------------------------------------------------------------
    // System & Misc
    // -------------------------------------------------------------------------

    /// `NOP`.
    #[inline]
    pub fn nop(&mut self) {
        self.emit32(NOP);
    }

    /// `BRK #imm16`.
    #[inline]
    pub fn brk(&mut self, imm16: u16) {
        self.emit32(0xD420_0000 | (u32::from(imm16) << 5));
    }

    // -------------------------------------------------------------------------
    // GPR Add / Sub Immediate
    // -------------------------------------------------------------------------

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_add_sub_imm(&mut self, sf: u32, op: u32, s: u32, rd: Reg, rn: Reg, imm12: u16, sh: u8) {
        assert!(imm12 <= 0x0FFF, "a64 add/sub imm12 out of range: {imm12}");
        assert!(sh <= 1, "a64 add/sub shift must be 0 or 1");
        self.emit32(
            (sf << 31)
                | (op << 30)
                | (s << 29)
                | (0x22 << 23)
                | (u32::from(sh) << 22)
                | (u32::from(imm12) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
    }

    /// `ADD Xd, Xn, #imm12` (`sh = 0` or `1` for `LSL #12`).
    #[inline]
    pub fn add_imm64(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        self.emit_add_sub_imm(1, 0, 0, rd, rn, imm12, 0);
    }

    /// `ADD Xd, Xn, #imm12, LSL #12`.
    #[inline]
    pub fn add_imm64_lsl12(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        self.emit_add_sub_imm(1, 0, 0, rd, rn, imm12, 1);
    }

    /// `ADD Wd, Wn, #imm12`.
    #[inline]
    pub fn add_imm32(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        self.emit_add_sub_imm(0, 0, 0, rd, rn, imm12, 0);
    }

    /// `ADDS Xd, Xn, #imm12`.
    #[inline]
    pub fn adds_imm64(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        self.emit_add_sub_imm(1, 0, 1, rd, rn, imm12, 0);
    }

    /// `ADDS Wd, Wn, #imm12`.
    #[inline]
    pub fn adds_imm32(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        self.emit_add_sub_imm(0, 0, 1, rd, rn, imm12, 0);
    }

    /// `SUB Xd, Xn, #imm12`.
    #[inline]
    pub fn sub_imm64(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        self.emit_add_sub_imm(1, 1, 0, rd, rn, imm12, 0);
    }

    /// `SUB Xd, Xn, #imm12, LSL #12`.
    #[inline]
    pub fn sub_imm64_lsl12(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        self.emit_add_sub_imm(1, 1, 0, rd, rn, imm12, 1);
    }

    /// `SUB Wd, Wn, #imm12`.
    #[inline]
    pub fn sub_imm32(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        self.emit_add_sub_imm(0, 1, 0, rd, rn, imm12, 0);
    }

    /// `SUBS Xd, Xn, #imm12`.
    #[inline]
    pub fn subs_imm64(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        self.emit_add_sub_imm(1, 1, 1, rd, rn, imm12, 0);
    }

    /// `SUBS Wd, Wn, #imm12`.
    #[inline]
    pub fn subs_imm32(&mut self, rd: Reg, rn: Reg, imm12: u16) {
        self.emit_add_sub_imm(0, 1, 1, rd, rn, imm12, 0);
    }

    /// `CMP Xn, #imm12` (`SUBS XZR, Xn, #imm12`).
    #[inline]
    pub fn cmp_imm64(&mut self, rn: Reg, imm12: u16) {
        self.subs_imm64(Reg::Xzr, rn, imm12);
    }

    /// `CMP Wn, #imm12` (`SUBS WZR, Wn, #imm12`).
    #[inline]
    pub fn cmp_imm32(&mut self, rn: Reg, imm12: u16) {
        self.subs_imm32(Reg::Xzr, rn, imm12);
    }

    /// `CMN Xn, #imm12` (`ADDS XZR, Xn, #imm12`).
    #[inline]
    pub fn cmn_imm64(&mut self, rn: Reg, imm12: u16) {
        self.adds_imm64(Reg::Xzr, rn, imm12);
    }

    /// `CMN Wn, #imm12` (`ADDS WZR, Wn, #imm12`).
    #[inline]
    pub fn cmn_imm32(&mut self, rn: Reg, imm12: u16) {
        self.adds_imm32(Reg::Xzr, rn, imm12);
    }

    /// `MOV Xd, SP` or `MOV SP, Xn` (`ADD Xd, Xn, #0`).
    #[inline]
    pub fn mov_sp(&mut self, rd: Reg, rn: Reg) {
        self.add_imm64(rd, rn, 0);
    }

    // -------------------------------------------------------------------------
    // GPR Add / Sub Shifted & Extended Register
    // -------------------------------------------------------------------------

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_add_sub_shifted(
        &mut self,
        sf: u32,
        op: u32,
        s: u32,
        shift: Shift,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        imm6: u8,
    ) {
        assert!(!matches!(shift, Shift::Ror), "add/sub shifted does not allow ROR");
        let max_sh = if sf != 0 { 63 } else { 31 };
        assert!(imm6 <= max_sh, "shift amount {imm6} exceeds {max_sh}");
        self.emit32(
            (sf << 31)
                | (op << 30)
                | (s << 29)
                | (0x0B << 24)
                | ((shift as u32) << 22)
                | (rm.enc() << 16)
                | (u32::from(imm6) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
    }

    /// `ADD Xd, Xn, Xm`.
    #[inline]
    pub fn add_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_add_sub_shifted(1, 0, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `ADD Wd, Wn, Wm`.
    #[inline]
    pub fn add_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_add_sub_shifted(0, 0, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `ADD Xd, Xn, Xm, <shift> #imm6`.
    #[inline]
    pub fn add_shifted64(&mut self, rd: Reg, rn: Reg, rm: Reg, shift: Shift, imm6: u8) {
        self.emit_add_sub_shifted(1, 0, 0, shift, rd, rn, rm, imm6);
    }

    /// `ADD Wd, Wn, Wm, <shift> #imm5`.
    #[inline]
    pub fn add_shifted32(&mut self, rd: Reg, rn: Reg, rm: Reg, shift: Shift, imm5: u8) {
        self.emit_add_sub_shifted(0, 0, 0, shift, rd, rn, rm, imm5);
    }

    /// `ADDS Xd, Xn, Xm`.
    #[inline]
    pub fn adds_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_add_sub_shifted(1, 0, 1, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `ADDS Wd, Wn, Wm`.
    #[inline]
    pub fn adds_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_add_sub_shifted(0, 0, 1, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `SUB Xd, Xn, Xm`.
    #[inline]
    pub fn sub_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_add_sub_shifted(1, 1, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `SUB Wd, Wn, Wm`.
    #[inline]
    pub fn sub_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_add_sub_shifted(0, 1, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `SUB Xd, Xn, Xm, <shift> #imm6`.
    #[inline]
    pub fn sub_shifted64(&mut self, rd: Reg, rn: Reg, rm: Reg, shift: Shift, imm6: u8) {
        self.emit_add_sub_shifted(1, 1, 0, shift, rd, rn, rm, imm6);
    }

    /// `SUB Wd, Wn, Wm, <shift> #imm5`.
    #[inline]
    pub fn sub_shifted32(&mut self, rd: Reg, rn: Reg, rm: Reg, shift: Shift, imm5: u8) {
        self.emit_add_sub_shifted(0, 1, 0, shift, rd, rn, rm, imm5);
    }

    /// `SUBS Xd, Xn, Xm`.
    #[inline]
    pub fn subs_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_add_sub_shifted(1, 1, 1, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `SUBS Wd, Wn, Wm`.
    #[inline]
    pub fn subs_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_add_sub_shifted(0, 1, 1, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `CMP Xn, Xm` (`SUBS XZR, Xn, Xm`).
    #[inline]
    pub fn cmp_reg64(&mut self, rn: Reg, rm: Reg) {
        self.subs_reg64(Reg::Xzr, rn, rm);
    }

    /// `CMP Wn, Wm` (`SUBS WZR, Wn, Wm`).
    #[inline]
    pub fn cmp_reg32(&mut self, rn: Reg, rm: Reg) {
        self.subs_reg32(Reg::Xzr, rn, rm);
    }

    /// `CMN Xn, Xm` (`ADDS XZR, Xn, Xm`).
    #[inline]
    pub fn cmn_reg64(&mut self, rn: Reg, rm: Reg) {
        self.adds_reg64(Reg::Xzr, rn, rm);
    }

    /// `CMN Wn, Wm` (`ADDS WZR, Wn, Wm`).
    #[inline]
    pub fn cmn_reg32(&mut self, rn: Reg, rm: Reg) {
        self.adds_reg32(Reg::Xzr, rn, rm);
    }

    /// `NEG Xd, Xm` (`SUB Xd, XZR, Xm`).
    #[inline]
    pub fn neg64(&mut self, rd: Reg, rm: Reg) {
        self.sub_reg64(rd, Reg::Xzr, rm);
    }

    /// `NEG Wd, Wm` (`SUB Wd, WZR, Wm`).
    #[inline]
    pub fn neg32(&mut self, rd: Reg, rm: Reg) {
        self.sub_reg32(rd, Reg::Xzr, rm);
    }

    /// `NEGS Xd, Xm` (`SUBS Xd, XZR, Xm`).
    #[inline]
    pub fn negs64(&mut self, rd: Reg, rm: Reg) {
        self.subs_reg64(rd, Reg::Xzr, rm);
    }

    /// `NEGS Wd, Wm` (`SUBS Wd, WZR, Wm`).
    #[inline]
    pub fn negs32(&mut self, rd: Reg, rm: Reg) {
        self.subs_reg32(rd, Reg::Xzr, rm);
    }

    /// `ADD Xd, Xn, Rm, <extend> {#imm3}` (`imm3` in `0..=4`).
    #[inline]
    pub fn add_ext64(&mut self, rd: Reg, rn: Reg, rm: Reg, ext: Extend, imm3: u8) {
        assert!(imm3 <= 4, "extended-register shift must be 0..=4");
        self.emit32(
            0x8B20_0000
                | (rm.enc() << 16)
                | ((ext as u32) << 13)
                | (u32::from(imm3) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
    }

    /// `SUB Xd, Xn, Rm, <extend> {#imm3}` (`imm3` in `0..=4`).
    #[inline]
    pub fn sub_ext64(&mut self, rd: Reg, rn: Reg, rm: Reg, ext: Extend, imm3: u8) {
        assert!(imm3 <= 4, "extended-register shift must be 0..=4");
        self.emit32(
            0xCB20_0000
                | (rm.enc() << 16)
                | ((ext as u32) << 13)
                | (u32::from(imm3) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
    }

    // -------------------------------------------------------------------------
    // GPR Logical (Shifted Register & Bitmask Immediate)
    // -------------------------------------------------------------------------

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_logical_shifted(
        &mut self,
        sf: u32,
        opc: u32,
        n: u32,
        shift: Shift,
        rd: Reg,
        rn: Reg,
        rm: Reg,
        imm6: u8,
    ) {
        let max_sh = if sf != 0 { 63 } else { 31 };
        assert!(imm6 <= max_sh, "logical shift amount {imm6} exceeds {max_sh}");
        self.emit32(
            (sf << 31)
                | (opc << 29)
                | (0x0A << 24)
                | ((shift as u32) << 22)
                | (n << 21)
                | (rm.enc() << 16)
                | (u32::from(imm6) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
    }

    /// `AND Xd, Xn, Xm`.
    #[inline]
    pub fn and_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(1, 0, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `AND Wd, Wn, Wm`.
    #[inline]
    pub fn and_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(0, 0, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `ANDS Xd, Xn, Xm`.
    #[inline]
    pub fn ands_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(1, 3, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `ANDS Wd, Wn, Wm`.
    #[inline]
    pub fn ands_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(0, 3, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `TST Xn, Xm` (`ANDS XZR, Xn, Xm`).
    #[inline]
    pub fn tst_reg64(&mut self, rn: Reg, rm: Reg) {
        self.ands_reg64(Reg::Xzr, rn, rm);
    }

    /// `TST Wn, Wm` (`ANDS WZR, Wn, Wm`).
    #[inline]
    pub fn tst_reg32(&mut self, rn: Reg, rm: Reg) {
        self.ands_reg32(Reg::Xzr, rn, rm);
    }

    /// `BIC Xd, Xn, Xm` (`Xn & !Xm`).
    #[inline]
    pub fn bic_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(1, 0, 1, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `BIC Wd, Wn, Wm` (`Wn & !Wm`).
    #[inline]
    pub fn bic_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(0, 0, 1, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `ORR Xd, Xn, Xm`.
    #[inline]
    pub fn orr_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(1, 1, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `ORR Wd, Wn, Wm`.
    #[inline]
    pub fn orr_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(0, 1, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `ORN Xd, Xn, Xm` (`Xn | !Xm`).
    #[inline]
    pub fn orn_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(1, 1, 1, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `ORN Wd, Wn, Wm` (`Wn | !Wm`).
    #[inline]
    pub fn orn_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(0, 1, 1, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `MVN Xd, Xm` (`ORN Xd, XZR, Xm`).
    #[inline]
    pub fn mvn64(&mut self, rd: Reg, rm: Reg) {
        self.orn_reg64(rd, Reg::Xzr, rm);
    }

    /// `MVN Wd, Wm` (`ORN Wd, WZR, Wm`).
    #[inline]
    pub fn mvn32(&mut self, rd: Reg, rm: Reg) {
        self.orn_reg32(rd, Reg::Xzr, rm);
    }

    /// `EOR Xd, Xn, Xm`.
    #[inline]
    pub fn eor_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(1, 2, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `EOR Wd, Wn, Wm`.
    #[inline]
    pub fn eor_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(0, 2, 0, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `EON Xd, Xn, Xm` (`Xn ^ !Xm`).
    #[inline]
    pub fn eon_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_logical_shifted(1, 2, 1, Shift::Lsl, rd, rn, rm, 0);
    }

    /// `MOV Xd, Xm` (`ORR Xd, XZR, Xm`; does not accept `SP`).
    #[inline]
    pub fn mov_reg64(&mut self, rd: Reg, rm: Reg) {
        self.orr_reg64(rd, Reg::Xzr, rm);
    }

    /// `MOV Wd, Wm` (`ORR Wd, WZR, Wm`, zero-extending to 64 bits; alias of `UXTW`).
    #[inline]
    pub fn mov_reg32(&mut self, rd: Reg, rm: Reg) {
        self.orr_reg32(rd, Reg::Xzr, rm);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_logical_imm(
        &mut self,
        sf: u32,
        opc: u32,
        n: u32,
        immr: u32,
        imms: u32,
        rd: Reg,
        rn: Reg,
    ) {
        self.emit32(
            (sf << 31)
                | (opc << 29)
                | (0x24 << 23)
                | (n << 22)
                | ((immr & 0x3F) << 16)
                | ((imms & 0x3F) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
    }

    /// `AND Xd, Xn, #imm` (returns `false` if `imm` is not a valid ARMv8 bitmask immediate).
    #[inline]
    pub fn try_and_imm64(&mut self, rd: Reg, rn: Reg, imm: u64) -> bool {
        let Some((n, immr, imms)) = encode_logical_imm64(imm) else {
            return false;
        };
        self.emit_logical_imm(1, 0, n, immr, imms, rd, rn);
        true
    }

    /// `AND Wd, Wn, #imm` (returns `false` if `imm` is not a valid 32-bit bitmask immediate).
    #[inline]
    pub fn try_and_imm32(&mut self, rd: Reg, rn: Reg, imm: u32) -> bool {
        let Some((immr, imms)) = encode_logical_imm32(imm) else {
            return false;
        };
        self.emit_logical_imm(0, 0, 0, immr, imms, rd, rn);
        true
    }

    /// `ORR Xd, Xn, #imm` (returns `false` if `imm` is not a valid ARMv8 bitmask immediate).
    #[inline]
    pub fn try_orr_imm64(&mut self, rd: Reg, rn: Reg, imm: u64) -> bool {
        let Some((n, immr, imms)) = encode_logical_imm64(imm) else {
            return false;
        };
        self.emit_logical_imm(1, 1, n, immr, imms, rd, rn);
        true
    }

    /// `ORR Wd, Wn, #imm` (returns `false` if `imm` is not a valid 32-bit bitmask immediate).
    #[inline]
    pub fn try_orr_imm32(&mut self, rd: Reg, rn: Reg, imm: u32) -> bool {
        let Some((immr, imms)) = encode_logical_imm32(imm) else {
            return false;
        };
        self.emit_logical_imm(0, 1, 0, immr, imms, rd, rn);
        true
    }

    /// `EOR Xd, Xn, #imm` (returns `false` if `imm` is not a valid ARMv8 bitmask immediate).
    #[inline]
    pub fn try_eor_imm64(&mut self, rd: Reg, rn: Reg, imm: u64) -> bool {
        let Some((n, immr, imms)) = encode_logical_imm64(imm) else {
            return false;
        };
        self.emit_logical_imm(1, 2, n, immr, imms, rd, rn);
        true
    }

    /// `EOR Wd, Wn, #imm` (returns `false` if `imm` is not a valid 32-bit bitmask immediate).
    #[inline]
    pub fn try_eor_imm32(&mut self, rd: Reg, rn: Reg, imm: u32) -> bool {
        let Some((immr, imms)) = encode_logical_imm32(imm) else {
            return false;
        };
        self.emit_logical_imm(0, 2, 0, immr, imms, rd, rn);
        true
    }

    /// `TST Xn, #imm` (`ANDS XZR, Xn, #imm`).
    #[inline]
    pub fn try_tst_imm64(&mut self, rn: Reg, imm: u64) -> bool {
        let Some((n, immr, imms)) = encode_logical_imm64(imm) else {
            return false;
        };
        self.emit_logical_imm(1, 3, n, immr, imms, Reg::Xzr, rn);
        true
    }

    /// `TST Wn, #imm` (`ANDS WZR, Wn, #imm`).
    #[inline]
    pub fn try_tst_imm32(&mut self, rn: Reg, imm: u32) -> bool {
        let Some((immr, imms)) = encode_logical_imm32(imm) else {
            return false;
        };
        self.emit_logical_imm(0, 3, 0, immr, imms, Reg::Xzr, rn);
        true
    }

    // -------------------------------------------------------------------------
    // GPR Shifts, Bitfields & Sign/Zero Extensions
    // -------------------------------------------------------------------------

    #[inline]
    fn emit_dp2(&mut self, sf: u32, op2: u32, rd: Reg, rn: Reg, rm: Reg) {
        self.emit32(
            (sf << 31)
                | (0xD6 << 21)
                | (rm.enc() << 16)
                | ((op2 & 0x3F) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
    }

    /// `LSL Xd, Xn, Xm` (`LSLV`, uses low 6 bits of `Xm`).
    #[inline]
    pub fn lsl_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(1, 0x08, rd, rn, rm);
    }

    /// `LSL Wd, Wn, Wm` (`LSLV`, uses low 5 bits of `Wm`).
    #[inline]
    pub fn lsl_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(0, 0x08, rd, rn, rm);
    }

    /// `LSR Xd, Xn, Xm` (`LSRV`).
    #[inline]
    pub fn lsr_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(1, 0x09, rd, rn, rm);
    }

    /// `LSR Wd, Wn, Wm` (`LSRV`).
    #[inline]
    pub fn lsr_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(0, 0x09, rd, rn, rm);
    }

    /// `ASR Xd, Xn, Xm` (`ASRV`).
    #[inline]
    pub fn asr_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(1, 0x0A, rd, rn, rm);
    }

    /// `ASR Wd, Wn, Wm` (`ASRV`).
    #[inline]
    pub fn asr_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(0, 0x0A, rd, rn, rm);
    }

    /// `ROR Xd, Xn, Xm` (`RORV`).
    #[inline]
    pub fn ror_reg64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(1, 0x0B, rd, rn, rm);
    }

    /// `ROR Wd, Wn, Wm` (`RORV`).
    #[inline]
    pub fn ror_reg32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(0, 0x0B, rd, rn, rm);
    }

    #[inline]
    fn emit_bitfield(&mut self, sf: u32, opc: u32, rd: Reg, rn: Reg, immr: u8, imms: u8) {
        let n = sf;
        self.emit32(
            (sf << 31)
                | (opc << 29)
                | (0x26 << 23)
                | (n << 22)
                | (u32::from(immr & 0x3F) << 16)
                | (u32::from(imms & 0x3F) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
    }

    /// `LSL Xd, Xn, #shift` (`0..=63`).
    #[inline]
    pub fn lsl_imm64(&mut self, rd: Reg, rn: Reg, shift: u8) {
        assert!(shift < 64, "lsl_imm64 shift out of range: {shift}");
        if shift == 0 {
            self.mov_reg64(rd, rn);
        } else {
            self.emit_bitfield(1, 2, rd, rn, 64 - shift, 63 - shift);
        }
    }

    /// `LSL Wd, Wn, #shift` (`0..=31`).
    #[inline]
    pub fn lsl_imm32(&mut self, rd: Reg, rn: Reg, shift: u8) {
        assert!(shift < 32, "lsl_imm32 shift out of range: {shift}");
        if shift == 0 {
            self.mov_reg32(rd, rn);
        } else {
            self.emit_bitfield(0, 2, rd, rn, 32 - shift, 31 - shift);
        }
    }

    /// `LSR Xd, Xn, #shift` (`0..=63`).
    #[inline]
    pub fn lsr_imm64(&mut self, rd: Reg, rn: Reg, shift: u8) {
        assert!(shift < 64, "lsr_imm64 shift out of range: {shift}");
        self.emit_bitfield(1, 2, rd, rn, shift, 63);
    }

    /// `LSR Wd, Wn, #shift` (`0..=31`).
    #[inline]
    pub fn lsr_imm32(&mut self, rd: Reg, rn: Reg, shift: u8) {
        assert!(shift < 32, "lsr_imm32 shift out of range: {shift}");
        self.emit_bitfield(0, 2, rd, rn, shift, 31);
    }

    /// `ASR Xd, Xn, #shift` (`0..=63`).
    #[inline]
    pub fn asr_imm64(&mut self, rd: Reg, rn: Reg, shift: u8) {
        assert!(shift < 64, "asr_imm64 shift out of range: {shift}");
        self.emit_bitfield(1, 0, rd, rn, shift, 63);
    }

    /// `ASR Wd, Wn, #shift` (`0..=31`).
    #[inline]
    pub fn asr_imm32(&mut self, rd: Reg, rn: Reg, shift: u8) {
        assert!(shift < 32, "asr_imm32 shift out of range: {shift}");
        self.emit_bitfield(0, 0, rd, rn, shift, 31);
    }

    /// `UBFX Xd, Xn, #lsb, #width`.
    #[inline]
    pub fn ubfx64(&mut self, rd: Reg, rn: Reg, lsb: u8, width: u8) {
        assert!(width >= 1 && u16::from(lsb) + u16::from(width) <= 64);
        self.emit_bitfield(1, 2, rd, rn, lsb, lsb + width - 1);
    }

    /// `UBFX Wd, Wn, #lsb, #width`.
    #[inline]
    pub fn ubfx32(&mut self, rd: Reg, rn: Reg, lsb: u8, width: u8) {
        assert!(width >= 1 && u16::from(lsb) + u16::from(width) <= 32);
        self.emit_bitfield(0, 2, rd, rn, lsb, lsb + width - 1);
    }

    /// `SBFX Xd, Xn, #lsb, #width`.
    #[inline]
    pub fn sbfx64(&mut self, rd: Reg, rn: Reg, lsb: u8, width: u8) {
        assert!(width >= 1 && u16::from(lsb) + u16::from(width) <= 64);
        self.emit_bitfield(1, 0, rd, rn, lsb, lsb + width - 1);
    }

    /// `SBFX Wd, Wn, #lsb, #width`.
    #[inline]
    pub fn sbfx32(&mut self, rd: Reg, rn: Reg, lsb: u8, width: u8) {
        assert!(width >= 1 && u16::from(lsb) + u16::from(width) <= 32);
        self.emit_bitfield(0, 0, rd, rn, lsb, lsb + width - 1);
    }

    /// `BFI Xd, Xn, #lsb, #width`.
    #[inline]
    pub fn bfi64(&mut self, rd: Reg, rn: Reg, lsb: u8, width: u8) {
        assert!(width >= 1 && u16::from(lsb) + u16::from(width) <= 64);
        let immr = (64 - lsb) & 63;
        self.emit_bitfield(1, 1, rd, rn, immr, width - 1);
    }

    /// `BFI Wd, Wn, #lsb, #width`.
    #[inline]
    pub fn bfi32(&mut self, rd: Reg, rn: Reg, lsb: u8, width: u8) {
        assert!(width >= 1 && u16::from(lsb) + u16::from(width) <= 32);
        let immr = (32 - lsb) & 31;
        self.emit_bitfield(0, 1, rd, rn, immr, width - 1);
    }

    /// `SXTB Xd, Wn` (sign-extend 8-bit to 64-bit).
    #[inline]
    pub fn sxtb64(&mut self, rd: Reg, rn: Reg) {
        self.emit_bitfield(1, 0, rd, rn, 0, 7);
    }

    /// `SXTB Wd, Wn` (sign-extend 8-bit to 32-bit).
    #[inline]
    pub fn sxtb32(&mut self, rd: Reg, rn: Reg) {
        self.emit_bitfield(0, 0, rd, rn, 0, 7);
    }

    /// `SXTH Xd, Wn` (sign-extend 16-bit to 64-bit).
    #[inline]
    pub fn sxth64(&mut self, rd: Reg, rn: Reg) {
        self.emit_bitfield(1, 0, rd, rn, 0, 15);
    }

    /// `SXTH Wd, Wn` (sign-extend 16-bit to 32-bit).
    #[inline]
    pub fn sxth32(&mut self, rd: Reg, rn: Reg) {
        self.emit_bitfield(0, 0, rd, rn, 0, 15);
    }

    /// `SXTW Xd, Wn` (sign-extend 32-bit to 64-bit).
    #[inline]
    pub fn sxtw64(&mut self, rd: Reg, rn: Reg) {
        self.emit_bitfield(1, 0, rd, rn, 0, 31);
    }

    /// `UXTB Wd, Wn` (zero-extend 8-bit to 32/64-bit).
    #[inline]
    pub fn uxtb32(&mut self, rd: Reg, rn: Reg) {
        self.emit_bitfield(0, 2, rd, rn, 0, 7);
    }

    /// `UXTH Wd, Wn` (zero-extend 16-bit to 32/64-bit).
    #[inline]
    pub fn uxth32(&mut self, rd: Reg, rn: Reg) {
        self.emit_bitfield(0, 2, rd, rn, 0, 15);
    }

    /// `UXTW Xd, Wn` (`MOV Wd, Wn`, zero-extends 32-bit to 64-bit).
    #[inline]
    pub fn uxtw64(&mut self, rd: Reg, rn: Reg) {
        self.mov_reg32(rd, rn);
    }

    /// `CLZ Xd, Xn`.
    #[inline]
    pub fn clz64(&mut self, rd: Reg, rn: Reg) {
        self.emit32(0xDAC0_1000 | (rn.enc() << 5) | rd.enc());
    }

    /// `CLZ Wd, Wn`.
    #[inline]
    pub fn clz32(&mut self, rd: Reg, rn: Reg) {
        self.emit32(0x5AC0_1000 | (rn.enc() << 5) | rd.enc());
    }

    /// `CLS Xd, Xn` (count leading sign bits; useful for R5900 `PLZCW`).
    #[inline]
    pub fn cls64(&mut self, rd: Reg, rn: Reg) {
        self.emit32(0xDAC0_1400 | (rn.enc() << 5) | rd.enc());
    }

    /// `CLS Wd, Wn` (count leading sign bits; maps directly to R5900 `PLZCW`).
    #[inline]
    pub fn cls32(&mut self, rd: Reg, rn: Reg) {
        self.emit32(0x5AC0_1400 | (rn.enc() << 5) | rd.enc());
    }

    /// `REV Xd, Xn` (byte-swap 64-bit).
    #[inline]
    pub fn rev64(&mut self, rd: Reg, rn: Reg) {
        self.emit32(0xDAC0_0C00 | (rn.enc() << 5) | rd.enc());
    }

    /// `REV Wd, Wn` (byte-swap 32-bit).
    #[inline]
    pub fn rev32(&mut self, rd: Reg, rn: Reg) {
        self.emit32(0x5AC0_0800 | (rn.enc() << 5) | rd.enc());
    }

    // -------------------------------------------------------------------------
    // GPR Multiply & Divide
    // -------------------------------------------------------------------------

    /// `UDIV Xd, Xn, Xm`.
    #[inline]
    pub fn udiv64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(1, 0x02, rd, rn, rm);
    }

    /// `UDIV Wd, Wn, Wm`.
    #[inline]
    pub fn udiv32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(0, 0x02, rd, rn, rm);
    }

    /// `SDIV Xd, Xn, Xm`.
    #[inline]
    pub fn sdiv64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(1, 0x03, rd, rn, rm);
    }

    /// `SDIV Wd, Wn, Wm`.
    #[inline]
    pub fn sdiv32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp2(0, 0x03, rd, rn, rm);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_dp3(&mut self, sf: u32, op31: u32, o0: u32, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit32(
            (sf << 31)
                | (0x1B << 24)
                | ((op31 & 7) << 21)
                | (rm.enc() << 16)
                | (o0 << 15)
                | (ra.enc() << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
    }

    /// `MADD Xd, Xn, Xm, Xa` (`Xa + Xn * Xm`).
    #[inline]
    pub fn madd64(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit_dp3(1, 0, 0, rd, rn, rm, ra);
    }

    /// `MADD Wd, Wn, Wm, Wa` (`Wa + Wn * Wm`).
    #[inline]
    pub fn madd32(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit_dp3(0, 0, 0, rd, rn, rm, ra);
    }

    /// `MSUB Xd, Xn, Xm, Xa` (`Xa - Xn * Xm`).
    #[inline]
    pub fn msub64(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit_dp3(1, 0, 1, rd, rn, rm, ra);
    }

    /// `MSUB Wd, Wn, Wm, Wa` (`Wa - Wn * Wm`).
    #[inline]
    pub fn msub32(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit_dp3(0, 0, 1, rd, rn, rm, ra);
    }

    /// `MUL Xd, Xn, Xm` (`MADD Xd, Xn, Xm, XZR`).
    #[inline]
    pub fn mul64(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.madd64(rd, rn, rm, Reg::Xzr);
    }

    /// `MUL Wd, Wn, Wm` (`MADD Wd, Wn, Wm, WZR`).
    #[inline]
    pub fn mul32(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.madd32(rd, rn, rm, Reg::Xzr);
    }

    /// `SMADDL Xd, Wn, Wm, Xa` (`Xa + sx(Wn) * sx(Wm)`).
    #[inline]
    pub fn smaddl(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit_dp3(1, 1, 0, rd, rn, rm, ra);
    }

    /// `SMSUBL Xd, Wn, Wm, Xa` (`Xa - sx(Wn) * sx(Wm)`).
    #[inline]
    pub fn smsubl(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit_dp3(1, 1, 1, rd, rn, rm, ra);
    }

    /// `SMULL Xd, Wn, Wm` (`SMADDL Xd, Wn, Wm, XZR`).
    #[inline]
    pub fn smull(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.smaddl(rd, rn, rm, Reg::Xzr);
    }

    /// `UMADDL Xd, Wn, Wm, Xa` (`Xa + zx(Wn) * zx(Wm)`).
    #[inline]
    pub fn umaddl(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit_dp3(1, 5, 0, rd, rn, rm, ra);
    }

    /// `UMSUBL Xd, Wn, Wm, Xa` (`Xa - zx(Wn) * zx(Wm)`).
    #[inline]
    pub fn umsubl(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Reg) {
        self.emit_dp3(1, 5, 1, rd, rn, rm, ra);
    }

    /// `UMULL Xd, Wn, Wm` (`UMADDL Xd, Wn, Wm, XZR`).
    #[inline]
    pub fn umull(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.umaddl(rd, rn, rm, Reg::Xzr);
    }

    /// `SMULH Xd, Xn, Xm` (high 64 bits of signed 64x64 multiply).
    #[inline]
    pub fn smulh(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp3(1, 2, 0, rd, rn, rm, Reg::Xzr);
    }

    /// `UMULH Xd, Xn, Xm` (high 64 bits of unsigned 64x64 multiply).
    #[inline]
    pub fn umulh(&mut self, rd: Reg, rn: Reg, rm: Reg) {
        self.emit_dp3(1, 6, 0, rd, rn, rm, Reg::Xzr);
    }

    // -------------------------------------------------------------------------
    // GPR Move Wide & Constant Materialization
    // -------------------------------------------------------------------------

    #[inline]
    fn emit_move_wide(&mut self, sf: u32, opc: u32, rd: Reg, imm16: u16, shift: u8) {
        let max_shift = if sf != 0 { 48 } else { 16 };
        assert!(shift <= max_shift && (shift & 15) == 0, "invalid move-wide shift: {shift}");
        let hw = u32::from(shift >> 4);
        self.emit32(
            (sf << 31)
                | (opc << 29)
                | (0x25 << 23)
                | (hw << 21)
                | (u32::from(imm16) << 5)
                | rd.enc(),
        );
    }

    /// `MOVN Xd, #imm16, LSL #shift`.
    #[inline]
    pub fn movn64(&mut self, rd: Reg, imm16: u16, shift: u8) {
        self.emit_move_wide(1, 0, rd, imm16, shift);
    }

    /// `MOVN Wd, #imm16, LSL #shift`.
    #[inline]
    pub fn movn32(&mut self, rd: Reg, imm16: u16, shift: u8) {
        self.emit_move_wide(0, 0, rd, imm16, shift);
    }

    /// `MOVZ Xd, #imm16, LSL #shift`.
    #[inline]
    pub fn movz64(&mut self, rd: Reg, imm16: u16, shift: u8) {
        self.emit_move_wide(1, 2, rd, imm16, shift);
    }

    /// `MOVZ Wd, #imm16, LSL #shift`.
    #[inline]
    pub fn movz32(&mut self, rd: Reg, imm16: u16, shift: u8) {
        self.emit_move_wide(0, 2, rd, imm16, shift);
    }

    /// `MOVK Xd, #imm16, LSL #shift`.
    #[inline]
    pub fn movk64(&mut self, rd: Reg, imm16: u16, shift: u8) {
        self.emit_move_wide(1, 3, rd, imm16, shift);
    }

    /// `MOVK Wd, #imm16, LSL #shift`.
    #[inline]
    pub fn movk32(&mut self, rd: Reg, imm16: u16, shift: u8) {
        self.emit_move_wide(0, 3, rd, imm16, shift);
    }

    /// Materializes an arbitrary 32-bit unsigned constant into `Wd` (zero-extended to `Xd`) in 1-2 insns.
    pub fn mov_imm32(&mut self, rd: Reg, val: u32) {
        let lo = val as u16;
        let hi = (val >> 16) as u16;
        if hi == 0 {
            self.movz32(rd, lo, 0);
        } else if lo == 0 {
            self.movz32(rd, hi, 16);
        } else if hi == 0xFFFF {
            self.movn32(rd, !lo, 0);
        } else if lo == 0xFFFF {
            self.movn32(rd, !hi, 16);
        } else if !self.try_orr_imm32(rd, Reg::Xzr, val) {
            self.movz32(rd, lo, 0);
            self.movk32(rd, hi, 16);
        }
    }

    /// Materializes an arbitrary 64-bit constant into `Xd` in the minimal 1-4 instruction sequence.
    pub fn mov_imm64(&mut self, rd: Reg, val: u64) {
        let chunks = [val as u16, (val >> 16) as u16, (val >> 32) as u16, (val >> 48) as u16];
        let zero_count = chunks.iter().filter(|&&c| c == 0).count();
        let ones_count = chunks.iter().filter(|&&c| c == 0xFFFF).count();

        // Single-instruction MOVZ or MOVN takes precedence (zero or one non-default halfword).
        if zero_count >= 3 {
            let idx = chunks.iter().position(|&c| c != 0).unwrap_or(0);
            self.movz64(rd, chunks[idx], (idx * 16) as u8);
            return;
        }
        if ones_count >= 3 {
            let idx = chunks.iter().position(|&c| c != 0xFFFF).unwrap_or(0);
            self.movn64(rd, !chunks[idx], (idx * 16) as u8);
            return;
        }
        // Single-instruction ORR Xd, XZR, #bitmask if representable.
        if self.try_orr_imm64(rd, Reg::Xzr, val) {
            return;
        }
        // Otherwise pick whichever of MOVN vs MOVZ needs fewer follow-up MOVKs.
        if ones_count > zero_count {
            let mut first = true;
            for (i, &c) in chunks.iter().enumerate() {
                if c != 0xFFFF {
                    if first {
                        self.movn64(rd, !c, (i * 16) as u8);
                        first = false;
                    } else {
                        self.movk64(rd, c, (i * 16) as u8);
                    }
                }
            }
        } else {
            let mut first = true;
            for (i, &c) in chunks.iter().enumerate() {
                if c != 0 {
                    if first {
                        self.movz64(rd, c, (i * 16) as u8);
                        first = false;
                    } else {
                        self.movk64(rd, c, (i * 16) as u8);
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Conditional Select / Set
    // -------------------------------------------------------------------------

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_csel(&mut self, sf: u32, op: u32, op2: u32, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit32(
            (sf << 31)
                | (op << 30)
                | (0xD4 << 21)
                | (rm.enc() << 16)
                | (cond.enc() << 12)
                | ((op2 & 3) << 10)
                | (rn.enc() << 5)
                | rd.enc(),
        );
    }

    /// `CSEL Xd, Xn, Xm, <cond>`.
    #[inline]
    pub fn csel64(&mut self, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit_csel(1, 0, 0, rd, rn, rm, cond);
    }

    /// `CSEL Wd, Wn, Wm, <cond>`.
    #[inline]
    pub fn csel32(&mut self, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit_csel(0, 0, 0, rd, rn, rm, cond);
    }

    /// `CSINC Xd, Xn, Xm, <cond>` (`cond ? Xn : Xm + 1`).
    #[inline]
    pub fn csinc64(&mut self, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit_csel(1, 0, 1, rd, rn, rm, cond);
    }

    /// `CSINC Wd, Wn, Wm, <cond>` (`cond ? Wn : Wm + 1`).
    #[inline]
    pub fn csinc32(&mut self, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit_csel(0, 0, 1, rd, rn, rm, cond);
    }

    /// `CSINV Xd, Xn, Xm, <cond>` (`cond ? Xn : !Xm`).
    #[inline]
    pub fn csinv64(&mut self, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit_csel(1, 1, 0, rd, rn, rm, cond);
    }

    /// `CSNEG Xd, Xn, Xm, <cond>` (`cond ? Xn : -Xm`).
    #[inline]
    pub fn csneg64(&mut self, rd: Reg, rn: Reg, rm: Reg, cond: Cond) {
        self.emit_csel(1, 1, 1, rd, rn, rm, cond);
    }

    /// `CSET Xd, <cond>` (`CSINC Xd, XZR, XZR, invert(cond)`).
    #[inline]
    pub fn cset64(&mut self, rd: Reg, cond: Cond) {
        self.csinc64(rd, Reg::Xzr, Reg::Xzr, cond.invert());
    }

    /// `CSET Wd, <cond>` (`CSINC Wd, WZR, WZR, invert(cond)`).
    #[inline]
    pub fn cset32(&mut self, rd: Reg, cond: Cond) {
        self.csinc32(rd, Reg::Xzr, Reg::Xzr, cond.invert());
    }

    // -------------------------------------------------------------------------
    // Branches & Calls
    // -------------------------------------------------------------------------

    /// `B <label>` (PC-relative ±128 MiB).
    #[inline]
    pub fn b(&mut self, label: Label) {
        let offset = self.buf.len();
        self.emit32(0x1400_0000);
        self.fixups.push(Fixup { offset, label, kind: FixupKind::B26 });
    }

    /// Emits a placeholder `B .` (or `NOP` overwritten later via [`patch_b_rel26`])
    /// and returns its byte offset in the block buffer for direct block linking.
    #[inline]
    pub fn emit_patchable_b(&mut self) -> usize {
        let offset = self.buf.len();
        self.emit32(0x1400_0000);
        offset
    }

    /// `BL <label>` (PC-relative ±128 MiB).
    #[inline]
    pub fn bl(&mut self, label: Label) {
        let offset = self.buf.len();
        self.emit32(0x9400_0000);
        self.fixups.push(Fixup { offset, label, kind: FixupKind::B26 });
    }

    /// `BR Xn`.
    #[inline]
    pub fn br(&mut self, rn: Reg) {
        self.emit32(0xD61F_0000 | (rn.enc() << 5));
    }

    /// `BLR Xn`.
    #[inline]
    pub fn blr(&mut self, rn: Reg) {
        self.emit32(0xD63F_0000 | (rn.enc() << 5));
    }

    /// `RET` (`RET X30`).
    #[inline]
    pub fn ret(&mut self) {
        self.ret_reg(Reg::LR);
    }

    /// `RET Xn`.
    #[inline]
    pub fn ret_reg(&mut self, rn: Reg) {
        self.emit32(0xD65F_0000 | (rn.enc() << 5));
    }

    /// `B.<cond> <label>` (PC-relative ±1 MiB).
    #[inline]
    pub fn b_cond(&mut self, cond: Cond, label: Label) {
        let offset = self.buf.len();
        self.emit32(0x5400_0000 | cond.enc());
        self.fixups.push(Fixup { offset, label, kind: FixupKind::Cond19 });
    }

    /// `CBZ Xn, <label>` (PC-relative ±1 MiB).
    #[inline]
    pub fn cbz64(&mut self, rt: Reg, label: Label) {
        let offset = self.buf.len();
        self.emit32(0xB400_0000 | rt.enc());
        self.fixups.push(Fixup { offset, label, kind: FixupKind::Cond19 });
    }

    /// `CBZ Wn, <label>`.
    #[inline]
    pub fn cbz32(&mut self, rt: Reg, label: Label) {
        let offset = self.buf.len();
        self.emit32(0x3400_0000 | rt.enc());
        self.fixups.push(Fixup { offset, label, kind: FixupKind::Cond19 });
    }

    /// `CBNZ Xn, <label>`.
    #[inline]
    pub fn cbnz64(&mut self, rt: Reg, label: Label) {
        let offset = self.buf.len();
        self.emit32(0xB500_0000 | rt.enc());
        self.fixups.push(Fixup { offset, label, kind: FixupKind::Cond19 });
    }

    /// `CBNZ Wn, <label>`.
    #[inline]
    pub fn cbnz32(&mut self, rt: Reg, label: Label) {
        let offset = self.buf.len();
        self.emit32(0x3500_0000 | rt.enc());
        self.fixups.push(Fixup { offset, label, kind: FixupKind::Cond19 });
    }

    /// `TBZ Rt, #bit, <label>` (`bit` in `0..=63`, PC-relative ±32 KiB).
    #[inline]
    pub fn tbz(&mut self, rt: Reg, bit: u8, label: Label) {
        assert!(bit < 64, "tbz bit out of range: {bit}");
        let b5 = u32::from(bit >> 5);
        let b40 = u32::from(bit & 0x1F);
        let offset = self.buf.len();
        self.emit32((b5 << 31) | (0x36 << 24) | (b40 << 19) | rt.enc());
        self.fixups.push(Fixup { offset, label, kind: FixupKind::Tbz14 });
    }

    /// `TBNZ Rt, #bit, <label>` (`bit` in `0..=63`, PC-relative ±32 KiB).
    #[inline]
    pub fn tbnz(&mut self, rt: Reg, bit: u8, label: Label) {
        assert!(bit < 64, "tbnz bit out of range: {bit}");
        let b5 = u32::from(bit >> 5);
        let b40 = u32::from(bit & 0x1F);
        let offset = self.buf.len();
        self.emit32((b5 << 31) | (0x37 << 24) | (b40 << 19) | rt.enc());
        self.fixups.push(Fixup { offset, label, kind: FixupKind::Tbz14 });
    }

    /// Long-range `TBZ Wt, #bit, <label>` (`bit < 32`) using `TST Wt, #(1 << bit)` +
    /// `B.EQ <label>` (PC-relative ±1 MiB `Cond19` range instead of `TBZ`'s ±32 KiB `imm14`).
    /// Clobbers NZCV flags.
    #[inline]
    pub fn tbz_far(&mut self, rt: Reg, bit: u8, label: Label) {
        assert!(bit < 32, "tbz_far bit out of range: {bit}");
        let ok = self.try_tst_imm32(rt, 1u32 << bit);
        debug_assert!(ok, "single-bit mask must always encode in logical imm32");
        self.b_cond(Cond::Eq, label);
    }

    // -------------------------------------------------------------------------
    // GPR Loads & Stores (Unsigned Scaled Offset, Unscaled LDUR/STUR, Reg Offset, Pairs)
    // -------------------------------------------------------------------------

    #[inline]
    fn emit_ls_uimm(&mut self, size: u32, v: u32, opc: u32, rt: u32, rn: Reg, byte_off: u32) {
        let scale = if v != 0 && (opc & 2) != 0 { 4 } else { size };
        let align_mask = (1u32 << scale) - 1;
        assert_eq!(byte_off & align_mask, 0, "unaligned unsigned load/store offset {byte_off}");
        let imm12 = byte_off >> scale;
        assert!(imm12 <= 0x0FFF, "unsigned load/store offset out of range: {byte_off}");
        self.emit32(
            (size << 30)
                | (0x39 << 24)
                | (v << 26)
                | (opc << 22)
                | (imm12 << 10)
                | (rn.enc() << 5)
                | (rt & 0x1F),
        );
    }

    /// `LDRB Wt, [Xn, #byte_off]`.
    #[inline]
    pub fn ldrb_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(0, 0, 1, rt.enc(), rn, byte_off);
    }

    /// `LDRH Wt, [Xn, #byte_off]`.
    #[inline]
    pub fn ldrh_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(1, 0, 1, rt.enc(), rn, byte_off);
    }

    /// `LDR Wt, [Xn, #byte_off]`.
    #[inline]
    pub fn ldr32_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(2, 0, 1, rt.enc(), rn, byte_off);
    }

    /// `LDR Xt, [Xn, #byte_off]`.
    #[inline]
    pub fn ldr64_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(3, 0, 1, rt.enc(), rn, byte_off);
    }

    /// `LDRSB Xt, [Xn, #byte_off]`.
    #[inline]
    pub fn ldrsb64_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(0, 0, 2, rt.enc(), rn, byte_off);
    }

    /// `LDRSB Wt, [Xn, #byte_off]`.
    #[inline]
    pub fn ldrsb32_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(0, 0, 3, rt.enc(), rn, byte_off);
    }

    /// `LDRSH Xt, [Xn, #byte_off]`.
    #[inline]
    pub fn ldrsh64_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(1, 0, 2, rt.enc(), rn, byte_off);
    }

    /// `LDRSH Wt, [Xn, #byte_off]`.
    #[inline]
    pub fn ldrsh32_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(1, 0, 3, rt.enc(), rn, byte_off);
    }

    /// `LDRSW Xt, [Xn, #byte_off]`.
    #[inline]
    pub fn ldrsw_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(2, 0, 2, rt.enc(), rn, byte_off);
    }

    /// `STRB Wt, [Xn, #byte_off]`.
    #[inline]
    pub fn strb_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(0, 0, 0, rt.enc(), rn, byte_off);
    }

    /// `STRH Wt, [Xn, #byte_off]`.
    #[inline]
    pub fn strh_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(1, 0, 0, rt.enc(), rn, byte_off);
    }

    /// `STR Wt, [Xn, #byte_off]`.
    #[inline]
    pub fn str32_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(2, 0, 0, rt.enc(), rn, byte_off);
    }

    /// `STR Xt, [Xn, #byte_off]`.
    #[inline]
    pub fn str64_imm(&mut self, rt: Reg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(3, 0, 0, rt.enc(), rn, byte_off);
    }

    #[inline]
    fn emit_ls_unscaled(&mut self, size: u32, v: u32, opc: u32, rt: u32, rn: Reg, simm9: i16) {
        assert!((-256..=255).contains(&simm9), "ldur/stur offset out of range: {simm9}");
        self.emit32(
            (size << 30)
                | (0x38 << 24)
                | (v << 26)
                | (opc << 22)
                | (((simm9 as u32) & 0x1FF) << 12)
                | (rn.enc() << 5)
                | (rt & 0x1F),
        );
    }

    /// `LDURB Wt, [Xn, #simm9]`.
    #[inline]
    pub fn ldurb(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(0, 0, 1, rt.enc(), rn, simm9);
    }

    /// `LDURH Wt, [Xn, #simm9]`.
    #[inline]
    pub fn ldurh(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(1, 0, 1, rt.enc(), rn, simm9);
    }

    /// `LDUR Wt, [Xn, #simm9]`.
    #[inline]
    pub fn ldur32(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(2, 0, 1, rt.enc(), rn, simm9);
    }

    /// `LDUR Xt, [Xn, #simm9]`.
    #[inline]
    pub fn ldur64(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(3, 0, 1, rt.enc(), rn, simm9);
    }

    /// `LDURSB Xt, [Xn, #simm9]`.
    #[inline]
    pub fn ldursb64(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(0, 0, 2, rt.enc(), rn, simm9);
    }

    /// `LDURSH Xt, [Xn, #simm9]`.
    #[inline]
    pub fn ldursh64(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(1, 0, 2, rt.enc(), rn, simm9);
    }

    /// `LDURSW Xt, [Xn, #simm9]`.
    #[inline]
    pub fn ldursw(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(2, 0, 2, rt.enc(), rn, simm9);
    }

    /// `STURB Wt, [Xn, #simm9]`.
    #[inline]
    pub fn sturb(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(0, 0, 0, rt.enc(), rn, simm9);
    }

    /// `STURH Wt, [Xn, #simm9]`.
    #[inline]
    pub fn sturh(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(1, 0, 0, rt.enc(), rn, simm9);
    }

    /// `STUR Wt, [Xn, #simm9]`.
    #[inline]
    pub fn stur32(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(2, 0, 0, rt.enc(), rn, simm9);
    }

    /// `STUR Xt, [Xn, #simm9]`.
    #[inline]
    pub fn stur64(&mut self, rt: Reg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(3, 0, 0, rt.enc(), rn, simm9);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_ls_reg(
        &mut self,
        size: u32,
        v: u32,
        opc: u32,
        rt: u32,
        rn: Reg,
        rm: Reg,
        option: u32,
        scale: bool,
    ) {
        // option: 0b010 = UXTW, 0b011 = LSL (Xm), 0b110 = SXTW, 0b111 = SXTX
        self.emit32(
            (size << 30)
                | (0x38 << 24)
                | (v << 26)
                | (opc << 22)
                | (1 << 21)
                | (rm.enc() << 16)
                | ((option & 7) << 13)
                | (u32::from(scale) << 12)
                | (2 << 10)
                | (rn.enc() << 5)
                | (rt & 0x1F),
        );
    }

    /// `LDRB Wt, [Xn, Xm]`.
    #[inline]
    pub fn ldrb_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(0, 0, 1, rt.enc(), rn, rm, 0b011, false);
    }

    /// `LDRH Wt, [Xn, Xm]`.
    #[inline]
    pub fn ldrh_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(1, 0, 1, rt.enc(), rn, rm, 0b011, false);
    }

    /// `LDR Wt, [Xn, Xm]`.
    #[inline]
    pub fn ldr32_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(2, 0, 1, rt.enc(), rn, rm, 0b011, false);
    }

    /// `LDR Xt, [Xn, Xm]`.
    #[inline]
    pub fn ldr64_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(3, 0, 1, rt.enc(), rn, rm, 0b011, false);
    }

    /// `LDR Xt, [Xn, Xm, LSL #3]`.
    #[inline]
    pub fn ldr64_reg_scaled(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(3, 0, 1, rt.enc(), rn, rm, 0b011, true);
    }

    /// `LDRSB Xt, [Xn, Xm]`.
    #[inline]
    pub fn ldrsb64_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(0, 0, 2, rt.enc(), rn, rm, 0b011, false);
    }

    /// `LDRSH Xt, [Xn, Xm]`.
    #[inline]
    pub fn ldrsh64_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(1, 0, 2, rt.enc(), rn, rm, 0b011, false);
    }

    /// `LDRSW Xt, [Xn, Xm]`.
    #[inline]
    pub fn ldrsw_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(2, 0, 2, rt.enc(), rn, rm, 0b011, false);
    }

    /// `STRB Wt, [Xn, Xm]`.
    #[inline]
    pub fn strb_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(0, 0, 0, rt.enc(), rn, rm, 0b011, false);
    }

    /// `STRH Wt, [Xn, Xm]`.
    #[inline]
    pub fn strh_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(1, 0, 0, rt.enc(), rn, rm, 0b011, false);
    }

    /// `STR Wt, [Xn, Xm]`.
    #[inline]
    pub fn str32_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(2, 0, 0, rt.enc(), rn, rm, 0b011, false);
    }

    /// `STR Xt, [Xn, Xm]`.
    #[inline]
    pub fn str64_reg(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(3, 0, 0, rt.enc(), rn, rm, 0b011, false);
    }

    /// `LDRB Wt, [Xn, Wm, UXTW]` (direct 32-bit guest address offset).
    #[inline]
    pub fn ldrb_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(0, 0, 1, rt.enc(), rn, rm, 0b010, false);
    }

    /// `LDRH Wt, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn ldrh_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(1, 0, 1, rt.enc(), rn, rm, 0b010, false);
    }

    /// `LDR Wt, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn ldr32_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(2, 0, 1, rt.enc(), rn, rm, 0b010, false);
    }

    /// `LDR Xt, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn ldr64_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(3, 0, 1, rt.enc(), rn, rm, 0b010, false);
    }

    /// `LDRSB Xt, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn ldrsb64_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(0, 0, 2, rt.enc(), rn, rm, 0b010, false);
    }

    /// `LDRSH Xt, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn ldrsh64_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(1, 0, 2, rt.enc(), rn, rm, 0b010, false);
    }

    /// `LDRSW Xt, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn ldrsw_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(2, 0, 2, rt.enc(), rn, rm, 0b010, false);
    }

    /// `STRB Wt, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn strb_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(0, 0, 0, rt.enc(), rn, rm, 0b010, false);
    }

    /// `STRH Wt, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn strh_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(1, 0, 0, rt.enc(), rn, rm, 0b010, false);
    }

    /// `STR Wt, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn str32_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(2, 0, 0, rt.enc(), rn, rm, 0b010, false);
    }

    /// `STR Xt, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn str64_reg_uxtw(&mut self, rt: Reg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(3, 0, 0, rt.enc(), rn, rm, 0b010, false);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_ls_pair(
        &mut self,
        opc: u32,
        v: u32,
        mode: u32, // 1 = post-index, 2 = signed offset, 3 = pre-index
        l: u32,
        rt1: u32,
        rt2: u32,
        rn: Reg,
        byte_off: i16,
    ) {
        let scale = if v != 0 { 2 + opc } else { 2 + (opc >> 1) };
        let align_mask = (1i16 << scale) - 1;
        assert_eq!(byte_off & align_mask, 0, "unaligned ldp/stp offset {byte_off}");
        let imm7 = byte_off >> scale;
        assert!((-64..=63).contains(&imm7), "ldp/stp imm7 out of range: {byte_off}");
        self.emit32(
            (opc << 30)
                | (0x28 << 24)
                | (v << 26)
                | (mode << 23)
                | (l << 22)
                | (((imm7 as u32) & 0x7F) << 15)
                | ((rt2 & 0x1F) << 10)
                | (rn.enc() << 5)
                | (rt1 & 0x1F),
        );
    }

    /// `LDP Xt1, Xt2, [Xn, #byte_off]`.
    #[inline]
    pub fn ldp64_imm(&mut self, rt1: Reg, rt2: Reg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(2, 0, 2, 1, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `STP Xt1, Xt2, [Xn, #byte_off]`.
    #[inline]
    pub fn stp64_imm(&mut self, rt1: Reg, rt2: Reg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(2, 0, 2, 0, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `STP Xt1, Xt2, [Xn, #byte_off]!` (pre-index, prologue push).
    #[inline]
    pub fn stp64_pre(&mut self, rt1: Reg, rt2: Reg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(2, 0, 3, 0, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `LDP Xt1, Xt2, [Xn], #byte_off` (post-index, epilogue pop).
    #[inline]
    pub fn ldp64_post(&mut self, rt1: Reg, rt2: Reg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(2, 0, 1, 1, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `LDP Wt1, Wt2, [Xn, #byte_off]`.
    #[inline]
    pub fn ldp32_imm(&mut self, rt1: Reg, rt2: Reg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(0, 0, 2, 1, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `STP Wt1, Wt2, [Xn, #byte_off]`.
    #[inline]
    pub fn stp32_imm(&mut self, rt1: Reg, rt2: Reg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(0, 0, 2, 0, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `LDP Dt1, Dt2, [Xn, #byte_off]` (callee-saved `D8..D15` restore).
    #[inline]
    pub fn ldp_d_imm(&mut self, rt1: VReg, rt2: VReg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(1, 1, 2, 1, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `STP Dt1, Dt2, [Xn, #byte_off]` (callee-saved `D8..D15` spill).
    #[inline]
    pub fn stp_d_imm(&mut self, rt1: VReg, rt2: VReg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(1, 1, 2, 0, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `STP Dt1, Dt2, [Xn, #byte_off]!`.
    #[inline]
    pub fn stp_d_pre(&mut self, rt1: VReg, rt2: VReg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(1, 1, 3, 0, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `LDP Dt1, Dt2, [Xn], #byte_off`.
    #[inline]
    pub fn ldp_d_post(&mut self, rt1: VReg, rt2: VReg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(1, 1, 1, 1, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `LDP Qt1, Qt2, [Xn, #byte_off]`.
    #[inline]
    pub fn ldp_q_imm(&mut self, rt1: VReg, rt2: VReg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(2, 1, 2, 1, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    /// `STP Qt1, Qt2, [Xn, #byte_off]`.
    #[inline]
    pub fn stp_q_imm(&mut self, rt1: VReg, rt2: VReg, rn: Reg, byte_off: i16) {
        self.emit_ls_pair(2, 1, 2, 0, rt1.enc(), rt2.enc(), rn, byte_off);
    }

    // -------------------------------------------------------------------------
    // SIMD & FP Loads / Stores (`S`, `D`, `Q`)
    // -------------------------------------------------------------------------

    /// `LDR St, [Xn, #byte_off]`.
    #[inline]
    pub fn ldr_s_imm(&mut self, vt: VReg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(2, 1, 1, vt.enc(), rn, byte_off);
    }

    /// `STR St, [Xn, #byte_off]`.
    #[inline]
    pub fn str_s_imm(&mut self, vt: VReg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(2, 1, 0, vt.enc(), rn, byte_off);
    }

    /// `LDR Dt, [Xn, #byte_off]`.
    #[inline]
    pub fn ldr_d_imm(&mut self, vt: VReg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(3, 1, 1, vt.enc(), rn, byte_off);
    }

    /// `STR Dt, [Xn, #byte_off]`.
    #[inline]
    pub fn str_d_imm(&mut self, vt: VReg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(3, 1, 0, vt.enc(), rn, byte_off);
    }

    /// `LDR Qt, [Xn, #byte_off]` (128-bit load, `byte_off` must be 16-byte aligned).
    #[inline]
    pub fn ldr_q_imm(&mut self, vt: VReg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(0, 1, 3, vt.enc(), rn, byte_off);
    }

    /// `STR Qt, [Xn, #byte_off]` (128-bit store, `byte_off` must be 16-byte aligned).
    #[inline]
    pub fn str_q_imm(&mut self, vt: VReg, rn: Reg, byte_off: u32) {
        self.emit_ls_uimm(0, 1, 2, vt.enc(), rn, byte_off);
    }

    /// `LDUR St, [Xn, #simm9]`.
    #[inline]
    pub fn ldur_s(&mut self, vt: VReg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(2, 1, 1, vt.enc(), rn, simm9);
    }

    /// `STUR St, [Xn, #simm9]`.
    #[inline]
    pub fn stur_s(&mut self, vt: VReg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(2, 1, 0, vt.enc(), rn, simm9);
    }

    /// `LDUR Dt, [Xn, #simm9]`.
    #[inline]
    pub fn ldur_d(&mut self, vt: VReg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(3, 1, 1, vt.enc(), rn, simm9);
    }

    /// `STUR Dt, [Xn, #simm9]`.
    #[inline]
    pub fn stur_d(&mut self, vt: VReg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(3, 1, 0, vt.enc(), rn, simm9);
    }

    /// `LDUR Qt, [Xn, #simm9]`.
    #[inline]
    pub fn ldur_q(&mut self, vt: VReg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(0, 1, 3, vt.enc(), rn, simm9);
    }

    /// `STUR Qt, [Xn, #simm9]`.
    #[inline]
    pub fn stur_q(&mut self, vt: VReg, rn: Reg, simm9: i16) {
        self.emit_ls_unscaled(0, 1, 2, vt.enc(), rn, simm9);
    }

    /// `LDR St, [Xn, Xm]`.
    #[inline]
    pub fn ldr_s_reg(&mut self, vt: VReg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(2, 1, 1, vt.enc(), rn, rm, 0b011, false);
    }

    /// `STR St, [Xn, Xm]`.
    #[inline]
    pub fn str_s_reg(&mut self, vt: VReg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(2, 1, 0, vt.enc(), rn, rm, 0b011, false);
    }

    /// `LDR Qt, [Xn, Xm]`.
    #[inline]
    pub fn ldr_q_reg(&mut self, vt: VReg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(0, 1, 3, vt.enc(), rn, rm, 0b011, false);
    }

    /// `STR Qt, [Xn, Xm]`.
    #[inline]
    pub fn str_q_reg(&mut self, vt: VReg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(0, 1, 2, vt.enc(), rn, rm, 0b011, false);
    }

    /// `LDR St, [Xn, Wm, UXTW]` (direct 32-bit guest address float load).
    #[inline]
    pub fn ldr_s_reg_uxtw(&mut self, vt: VReg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(2, 1, 1, vt.enc(), rn, rm, 0b010, false);
    }

    /// `STR St, [Xn, Wm, UXTW]`.
    #[inline]
    pub fn str_s_reg_uxtw(&mut self, vt: VReg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(2, 1, 0, vt.enc(), rn, rm, 0b010, false);
    }

    /// `LDR Qt, [Xn, Wm, UXTW]` (direct 128-bit EE `LQ` from RAM).
    #[inline]
    pub fn ldr_q_reg_uxtw(&mut self, vt: VReg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(0, 1, 3, vt.enc(), rn, rm, 0b010, false);
    }

    /// `STR Qt, [Xn, Wm, UXTW]` (direct 128-bit EE `SQ` to RAM).
    #[inline]
    pub fn str_q_reg_uxtw(&mut self, vt: VReg, rn: Reg, rm: Reg) {
        self.emit_ls_reg(0, 1, 2, vt.enc(), rn, rm, 0b010, false);
    }

    // -------------------------------------------------------------------------
    // 128-bit AdvSIMD (NEON) Integer & Bitwise Ops
    // -------------------------------------------------------------------------

    #[inline]
    fn emit_simd_3same(&mut self, u: u32, size: u32, opcode: u32, vd: VReg, vn: VReg, vm: VReg) {
        // Q = 1 (128-bit)
        self.emit32(
            (1 << 30)
                | (u << 29)
                | (0x0E << 24)
                | ((size & 3) << 22)
                | (1 << 21)
                | (vm.enc() << 16)
                | ((opcode & 0x1F) << 11)
                | (1 << 10)
                | (vn.enc() << 5)
                | vd.enc(),
        );
    }

    /// `ADD Vd.<T>, Vn.<T>, Vm.<T>` (`16B`, `8H`, `4S`, `2D`).
    #[inline]
    pub fn v_add(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, sz.size_bits(), 0b10000, vd, vn, vm);
    }

    /// `SUB Vd.<T>, Vn.<T>, Vm.<T>` (`16B`, `8H`, `4S`, `2D`).
    #[inline]
    pub fn v_sub(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, sz.size_bits(), 0b10000, vd, vn, vm);
    }

    /// `SQADD Vd.<T>, Vn.<T>, Vm.<T>` (signed saturating add: `16B`, `8H`, `4S`, `2D`).
    #[inline]
    pub fn v_sqadd(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, sz.size_bits(), 0b00001, vd, vn, vm);
    }

    /// `SQSUB Vd.<T>, Vn.<T>, Vm.<T>` (signed saturating sub: `16B`, `8H`, `4S`, `2D`).
    #[inline]
    pub fn v_sqsub(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, sz.size_bits(), 0b00101, vd, vn, vm);
    }

    /// `UQADD Vd.<T>, Vn.<T>, Vm.<T>` (unsigned saturating add: `16B`, `8H`, `4S`, `2D`).
    #[inline]
    pub fn v_uqadd(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, sz.size_bits(), 0b00001, vd, vn, vm);
    }

    /// `UQSUB Vd.<T>, Vn.<T>, Vm.<T>` (unsigned saturating sub: `16B`, `8H`, `4S`, `2D`).
    #[inline]
    pub fn v_uqsub(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, sz.size_bits(), 0b00101, vd, vn, vm);
    }

    /// `CMGT Vd.<T>, Vn.<T>, Vm.<T>` (signed greater-than mask: `16B`, `8H`, `4S`, `2D`).
    #[inline]
    pub fn v_cmgt(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, sz.size_bits(), 0b00110, vd, vn, vm);
    }

    /// `CMGE Vd.<T>, Vn.<T>, Vm.<T>` (signed greater-or-equal mask).
    #[inline]
    pub fn v_cmge(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, sz.size_bits(), 0b00111, vd, vn, vm);
    }

    /// `CMEQ Vd.<T>, Vn.<T>, Vm.<T>` (equal mask: `16B`, `8H`, `4S`, `2D`).
    #[inline]
    pub fn v_cmeq(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, sz.size_bits(), 0b10001, vd, vn, vm);
    }

    /// `CMHI Vd.<T>, Vn.<T>, Vm.<T>` (unsigned higher mask).
    #[inline]
    pub fn v_cmhi(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, sz.size_bits(), 0b00110, vd, vn, vm);
    }

    /// `CMHS Vd.<T>, Vn.<T>, Vm.<T>` (unsigned higher-or-same mask).
    #[inline]
    pub fn v_cmhs(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, sz.size_bits(), 0b00111, vd, vn, vm);
    }

    /// `SMAX Vd.<T>, Vn.<T>, Vm.<T>` (`16B`, `8H`, `4S`; ARMv8-A does not support `2D`).
    #[inline]
    pub fn v_smax(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        assert!(!matches!(sz, VecSize::D2), "SMAX does not support 2D in ARMv8-A");
        self.emit_simd_3same(0, sz.size_bits(), 0b01100, vd, vn, vm);
    }

    /// `SMIN Vd.<T>, Vn.<T>, Vm.<T>` (`16B`, `8H`, `4S`).
    #[inline]
    pub fn v_smin(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        assert!(!matches!(sz, VecSize::D2), "SMIN does not support 2D in ARMv8-A");
        self.emit_simd_3same(0, sz.size_bits(), 0b01101, vd, vn, vm);
    }

    /// `UMAX Vd.<T>, Vn.<T>, Vm.<T>` (`16B`, `8H`, `4S`).
    #[inline]
    pub fn v_umax(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        assert!(!matches!(sz, VecSize::D2), "UMAX does not support 2D in ARMv8-A");
        self.emit_simd_3same(1, sz.size_bits(), 0b01100, vd, vn, vm);
    }

    /// `UMIN Vd.<T>, Vn.<T>, Vm.<T>` (`16B`, `8H`, `4S`).
    #[inline]
    pub fn v_umin(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        assert!(!matches!(sz, VecSize::D2), "UMIN does not support 2D in ARMv8-A");
        self.emit_simd_3same(1, sz.size_bits(), 0b01101, vd, vn, vm);
    }

    /// `MUL Vd.<T>, Vn.<T>, Vm.<T>` (`16B`, `8H`, `4S`).
    #[inline]
    pub fn v_mul(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        assert!(!matches!(sz, VecSize::D2), "vector integer MUL does not support 2D");
        self.emit_simd_3same(0, sz.size_bits(), 0b10011, vd, vn, vm);
    }

    /// `SSHL Vd.<T>, Vn.<T>, Vm.<T>` (signed variable shift: positive = left, negative = right).
    #[inline]
    pub fn v_sshl(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, sz.size_bits(), 0b01000, vd, vn, vm);
    }

    /// `USHL Vd.<T>, Vn.<T>, Vm.<T>` (unsigned variable shift: positive = left, negative = right).
    #[inline]
    pub fn v_ushl(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, sz.size_bits(), 0b01000, vd, vn, vm);
    }

    /// `AND Vd.16B, Vn.16B, Vm.16B`.
    #[inline]
    pub fn v_and(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 0, 0b00011, vd, vn, vm);
    }

    /// `BIC Vd.16B, Vn.16B, Vm.16B` (`Vn & !Vm`).
    #[inline]
    pub fn v_bic(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 1, 0b00011, vd, vn, vm);
    }

    /// `ORR Vd.16B, Vn.16B, Vm.16B`.
    #[inline]
    pub fn v_orr(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 2, 0b00011, vd, vn, vm);
    }

    /// `MOV Vd.16B, Vn.16B` (`ORR Vd.16B, Vn.16B, Vn.16B`).
    #[inline]
    pub fn v_mov(&mut self, vd: VReg, vn: VReg) {
        self.v_orr(vd, vn, vn);
    }

    /// `ORN Vd.16B, Vn.16B, Vm.16B` (`Vn | !Vm`).
    #[inline]
    pub fn v_orn(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 3, 0b00011, vd, vn, vm);
    }

    /// `EOR Vd.16B, Vn.16B, Vm.16B`.
    #[inline]
    pub fn v_eor(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, 0, 0b00011, vd, vn, vm);
    }

    /// `BSL Vd.16B, Vn.16B, Vm.16B` (bitwise select: `Vd = (Vd & Vn) | (!Vd & Vm)`).
    #[inline]
    pub fn v_bsl(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, 1, 0b00011, vd, vn, vm);
    }

    /// `BIT Vd.16B, Vn.16B, Vm.16B` (`Vd = (Vm & Vn) | (!Vm & Vd)`).
    #[inline]
    pub fn v_bit(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, 2, 0b00011, vd, vn, vm);
    }

    /// `BIF Vd.16B, Vn.16B, Vm.16B` (`Vd = (!Vm & Vn) | (Vm & Vd)`).
    #[inline]
    pub fn v_bif(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, 3, 0b00011, vd, vn, vm);
    }

    #[inline]
    fn emit_simd_2misc(&mut self, u: u32, size: u32, opcode: u32, vd: VReg, vn: VReg) {
        self.emit32(
            (1 << 30)
                | (u << 29)
                | (0x0E << 24)
                | ((size & 3) << 22)
                | (0x20 << 16)
                | ((opcode & 0x1F) << 12)
                | (2 << 10)
                | (vn.enc() << 5)
                | vd.enc(),
        );
    }

    /// `NOT Vd.16B, Vn.16B` (alias `MVN Vd.16B, Vn.16B`).
    #[inline]
    pub fn v_mvn(&mut self, vd: VReg, vn: VReg) {
        self.emit_simd_2misc(1, 0, 0b00101, vd, vn);
    }

    /// `ABS Vd.<T>, Vn.<T>` (`16B`, `8H`, `4S`, `2D`).
    #[inline]
    pub fn v_abs(&mut self, sz: VecSize, vd: VReg, vn: VReg) {
        self.emit_simd_2misc(0, sz.size_bits(), 0b01011, vd, vn);
    }

    /// `NEG Vd.<T>, Vn.<T>` (`16B`, `8H`, `4S`, `2D`).
    #[inline]
    pub fn v_neg(&mut self, sz: VecSize, vd: VReg, vn: VReg) {
        self.emit_simd_2misc(1, sz.size_bits(), 0b01011, vd, vn);
    }

    /// `REV16 Vd.16B, Vn.16B` (reverse bytes in 16-bit halfwords).
    #[inline]
    pub fn v_rev16(&mut self, vd: VReg, vn: VReg) {
        self.emit_simd_2misc(0, 0, 0b00001, vd, vn);
    }

    /// `REV32 Vd.<T>, Vn.<T>` (`16B` or `8H`: reverse elements in 32-bit words).
    #[inline]
    pub fn v_rev32(&mut self, sz: VecSize, vd: VReg, vn: VReg) {
        assert!(matches!(sz, VecSize::B16 | VecSize::H8), "REV32 requires B16 or H8");
        self.emit_simd_2misc(1, sz.size_bits(), 0b00000, vd, vn);
    }

    /// `REV64 Vd.<T>, Vn.<T>` (`16B`, `8H`, or `4S`: reverse elements in 64-bit doublewords).
    #[inline]
    pub fn v_rev64(&mut self, sz: VecSize, vd: VReg, vn: VReg) {
        assert!(!matches!(sz, VecSize::D2), "REV64 requires B16, H8, or S4");
        self.emit_simd_2misc(0, sz.size_bits(), 0b00000, vd, vn);
    }

    /// `MOVI Vd.2D, #0` (zeroes all 128 bits of `Vd`).
    #[inline]
    pub fn v_movi_zero(&mut self, vd: VReg) {
        self.emit32(0x6F00_E400 | vd.enc());
    }

    // -------------------------------------------------------------------------
    // 128-bit AdvSIMD (NEON) Immediate Shifts (`SHL`, `SSHR`, `USHR`)
    // -------------------------------------------------------------------------

    #[inline]
    fn emit_simd_shift_imm(
        &mut self,
        u: u32,
        immh: u32,
        immb: u32,
        opcode: u32,
        vd: VReg,
        vn: VReg,
    ) {
        self.emit32(
            (1 << 30)
                | (u << 29)
                | (0x0F << 24)
                | ((immh & 0xF) << 19)
                | ((immb & 0x7) << 16)
                | ((opcode & 0x1F) << 11)
                | (1 << 10)
                | (vn.enc() << 5)
                | vd.enc(),
        );
    }

    /// `SHL Vd.<T>, Vn.<T>, #shift` (`shift` in `0..lane_bits`).
    #[inline]
    pub fn v_shl_imm(&mut self, sz: VecSize, vd: VReg, vn: VReg, shift: u8) {
        let bits = sz.lane_bits();
        assert!(shift < bits, "v_shl_imm shift {shift} >= {bits}");
        let imm = u32::from(bits) + u32::from(shift);
        self.emit_simd_shift_imm(0, imm >> 3, imm & 7, 0b01010, vd, vn);
    }

    /// `SSHR Vd.<T>, Vn.<T>, #shift` (`shift` in `1..=lane_bits`).
    #[inline]
    pub fn v_sshr_imm(&mut self, sz: VecSize, vd: VReg, vn: VReg, shift: u8) {
        let bits = sz.lane_bits();
        assert!(shift >= 1 && shift <= bits, "v_sshr_imm shift {shift} not in 1..={bits}");
        let imm = (u32::from(bits) * 2) - u32::from(shift);
        self.emit_simd_shift_imm(0, imm >> 3, imm & 7, 0b00000, vd, vn);
    }

    /// `USHR Vd.<T>, Vn.<T>, #shift` (`shift` in `1..=lane_bits`).
    #[inline]
    pub fn v_ushr_imm(&mut self, sz: VecSize, vd: VReg, vn: VReg, shift: u8) {
        let bits = sz.lane_bits();
        assert!(shift >= 1 && shift <= bits, "v_ushr_imm shift {shift} not in 1..={bits}");
        let imm = (u32::from(bits) * 2) - u32::from(shift);
        self.emit_simd_shift_imm(1, imm >> 3, imm & 7, 0b00000, vd, vn);
    }

    // -------------------------------------------------------------------------
    // 128-bit AdvSIMD (NEON) Permute, Extract, Duplicate & Insert
    // -------------------------------------------------------------------------

    #[inline]
    fn emit_simd_perm(&mut self, sz: VecSize, opcode: u32, vd: VReg, vn: VReg, vm: VReg) {
        self.emit32(
            (1 << 30)
                | (0x0E << 24)
                | (sz.size_bits() << 22)
                | (vm.enc() << 16)
                | ((opcode & 7) << 12)
                | (2 << 10)
                | (vn.enc() << 5)
                | vd.enc(),
        );
    }

    /// `UZP1 Vd.<T>, Vn.<T>, Vm.<T>`.
    #[inline]
    pub fn v_uzp1(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_perm(sz, 0b001, vd, vn, vm);
    }

    /// `TRN1 Vd.<T>, Vn.<T>, Vm.<T>`.
    #[inline]
    pub fn v_trn1(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_perm(sz, 0b010, vd, vn, vm);
    }

    /// `ZIP1 Vd.<T>, Vn.<T>, Vm.<T>`.
    #[inline]
    pub fn v_zip1(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_perm(sz, 0b011, vd, vn, vm);
    }

    /// `UZP2 Vd.<T>, Vn.<T>, Vm.<T>`.
    #[inline]
    pub fn v_uzp2(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_perm(sz, 0b101, vd, vn, vm);
    }

    /// `TRN2 Vd.<T>, Vn.<T>, Vm.<T>`.
    #[inline]
    pub fn v_trn2(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_perm(sz, 0b110, vd, vn, vm);
    }

    /// `ZIP2 Vd.<T>, Vn.<T>, Vm.<T>`.
    #[inline]
    pub fn v_zip2(&mut self, sz: VecSize, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_perm(sz, 0b111, vd, vn, vm);
    }

    /// `EXT Vd.16B, Vn.16B, Vm.16B, #index` (`index` in `0..=15`).
    #[inline]
    pub fn v_ext(&mut self, vd: VReg, vn: VReg, vm: VReg, index: u8) {
        assert!(index < 16, "v_ext index out of range: {index}");
        self.emit32(
            0x6E00_0000 | (vm.enc() << 16) | (u32::from(index) << 11) | (vn.enc() << 5) | vd.enc(),
        );
    }

    /// `DUP Vd.<T>, Rn` (broadcasts `Wn` for `B16`/`H8`/`S4`, or `Xn` for `D2`).
    #[inline]
    pub fn v_dup_gpr(&mut self, sz: VecSize, vd: VReg, rn: Reg) {
        let imm5 = 1u32 << (sz as u32);
        self.emit32(0x4E00_0C00 | (imm5 << 16) | (rn.enc() << 5) | vd.enc());
    }

    /// `DUP Vd.<T>, Vn.<Ts>[index]` (broadcasts one lane of `Vn` across all lanes of `Vd`).
    #[inline]
    pub fn v_dup_elem(&mut self, sz: VecSize, vd: VReg, vn: VReg, index: u8) {
        assert!(index < sz.lane_count(), "v_dup_elem index {index} out of range");
        let shift = (sz as u32) + 1;
        let imm5 = (u32::from(index) << shift) | (1u32 << (sz as u32));
        self.emit32(0x4E00_0400 | (imm5 << 16) | (vn.enc() << 5) | vd.enc());
    }

    /// `INS Vd.<Ts>[index], Rn` (inserts `Wn` for `B16`/`H8`/`S4`, or `Xn` for `D2`).
    #[inline]
    pub fn v_ins_gpr(&mut self, sz: VecSize, vd: VReg, index: u8, rn: Reg) {
        assert!(index < sz.lane_count(), "v_ins_gpr index {index} out of range");
        let shift = (sz as u32) + 1;
        let imm5 = (u32::from(index) << shift) | (1u32 << (sz as u32));
        self.emit32(0x4E00_1C00 | (imm5 << 16) | (rn.enc() << 5) | vd.enc());
    }

    /// `INS Vd.<Ts>[dst_idx], Vn.<Ts>[src_idx]` (copies one lane between vector registers).
    #[inline]
    pub fn v_ins_elem(&mut self, sz: VecSize, vd: VReg, dst_idx: u8, vn: VReg, src_idx: u8) {
        let count = sz.lane_count();
        assert!(dst_idx < count && src_idx < count, "v_ins_elem index out of range");
        let shift = (sz as u32) + 1;
        let imm5 = (u32::from(dst_idx) << shift) | (1u32 << (sz as u32));
        let imm4 = u32::from(src_idx) << (sz as u32);
        self.emit32(0x6E00_0400 | (imm5 << 16) | (imm4 << 11) | (vn.enc() << 5) | vd.enc());
    }

    /// `UMOV Wd, Vn.S[index]` (`index` in `0..=3`).
    #[inline]
    pub fn v_umov32(&mut self, rd: Reg, vn: VReg, index: u8) {
        assert!(index < 4, "v_umov32 index out of range");
        let imm5 = (u32::from(index) << 3) | 0b00100;
        self.emit32(0x0E00_3C00 | (imm5 << 16) | (vn.enc() << 5) | rd.enc());
    }

    /// `UMOV Xd, Vn.D[index]` (`index` in `0..=1`; alias `MOV Xd, Vn.D[index]`).
    #[inline]
    pub fn v_umov64(&mut self, rd: Reg, vn: VReg, index: u8) {
        assert!(index < 2, "v_umov64 index out of range");
        let imm5 = (u32::from(index) << 4) | 0b01000;
        self.emit32(0x4E00_3C00 | (imm5 << 16) | (vn.enc() << 5) | rd.enc());
    }

    // -------------------------------------------------------------------------
    // 128-bit AdvSIMD (NEON) 4x32-bit Floating-Point (`4S`)
    // -------------------------------------------------------------------------

    /// `FADD Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fadd_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 0, 0b11010, vd, vn, vm);
    }

    /// `FSUB Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fsub_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 2, 0b11010, vd, vn, vm);
    }

    /// `FMUL Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fmul_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, 0, 0b11011, vd, vn, vm);
    }

    /// `FMLA Vd.4S, Vn.4S, Vm.4S` (`Vd += Vn * Vm`).
    #[inline]
    pub fn v_fmla_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 0, 0b11001, vd, vn, vm);
    }

    /// `FMLS Vd.4S, Vn.4S, Vm.4S` (`Vd -= Vn * Vm`).
    #[inline]
    pub fn v_fmls_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 2, 0b11001, vd, vn, vm);
    }

    /// `FDIV Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fdiv_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, 0, 0b11111, vd, vn, vm);
    }

    /// `FMAXNM Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fmaxnm_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 0, 0b11000, vd, vn, vm);
    }

    /// `FMINNM Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fminnm_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 2, 0b11000, vd, vn, vm);
    }

    /// `FMAX Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fmax_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 0, 0b11110, vd, vn, vm);
    }

    /// `FMIN Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fmin_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 2, 0b11110, vd, vn, vm);
    }

    /// `FCMEQ Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fcmeq_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(0, 0, 0b11100, vd, vn, vm);
    }

    /// `FCMGE Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fcmge_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, 0, 0b11100, vd, vn, vm);
    }

    /// `FCMGT Vd.4S, Vn.4S, Vm.4S`.
    #[inline]
    pub fn v_fcmgt_4s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_simd_3same(1, 2, 0b11100, vd, vn, vm);
    }

    /// `FABS Vd.4S, Vn.4S`.
    #[inline]
    pub fn v_fabs_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit_simd_2misc(0, 2, 0b01111, vd, vn);
    }

    /// `FNEG Vd.4S, Vn.4S`.
    #[inline]
    pub fn v_fneg_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit_simd_2misc(1, 2, 0b01111, vd, vn);
    }

    /// `FSQRT Vd.4S, Vn.4S`.
    #[inline]
    pub fn v_fsqrt_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit_simd_2misc(1, 2, 0b11111, vd, vn);
    }

    /// `FCVTZS Vd.4S, Vn.4S` (round toward zero float -> signed 32-bit int).
    #[inline]
    pub fn v_fcvtzs_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit_simd_2misc(0, 2, 0b11011, vd, vn);
    }

    /// `SCVTF Vd.4S, Vn.4S` (signed 32-bit int -> float).
    #[inline]
    pub fn v_scvtf_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit_simd_2misc(0, 0, 0b11101, vd, vn);
    }

    #[inline]
    fn emit_simd_indexed_4s(&mut self, u: u32, opcode: u32, vd: VReg, vn: VReg, vm: VReg, idx: u8) {
        assert!(idx < 4, "4S element index out of range: {idx}");
        let l = u32::from(idx & 1);
        let h = u32::from((idx >> 1) & 1);
        self.emit32(
            (1 << 30)
                | (u << 29)
                | (0x0F << 24)
                | (0b10 << 22)
                | (l << 21)
                | (vm.enc() << 16)
                | ((opcode & 0xF) << 12)
                | (h << 11)
                | (vn.enc() << 5)
                | vd.enc(),
        );
    }

    /// `FMUL Vd.4S, Vn.4S, Vm.S[idx]` (1-insn broadcast multiply, e.g. VU `MULx/y/z/w`).
    #[inline]
    pub fn v_fmul_elem_4s(&mut self, vd: VReg, vn: VReg, vm: VReg, idx: u8) {
        self.emit_simd_indexed_4s(0, 0b1001, vd, vn, vm, idx);
    }

    /// `FMLA Vd.4S, Vn.4S, Vm.S[idx]` (1-insn broadcast fused multiply-add, e.g. VU `MADDAx/y/z/w`).
    #[inline]
    pub fn v_fmla_elem_4s(&mut self, vd: VReg, vn: VReg, vm: VReg, idx: u8) {
        self.emit_simd_indexed_4s(0, 0b0001, vd, vn, vm, idx);
    }

    /// `FMLS Vd.4S, Vn.4S, Vm.S[idx]` (1-insn broadcast fused multiply-sub, e.g. VU `MSUBAx/y/z/w`).
    #[inline]
    pub fn v_fmls_elem_4s(&mut self, vd: VReg, vn: VReg, vm: VReg, idx: u8) {
        self.emit_simd_indexed_4s(0, 0b0101, vd, vn, vm, idx);
    }

    // -------------------------------------------------------------------------
    // Scalar IEEE-754 Single-Precision (`S`) & Double-Precision (`D`) FP
    // -------------------------------------------------------------------------

    #[inline]
    fn emit_fp_2src(&mut self, ftype: u32, opcode: u32, vd: VReg, vn: VReg, vm: VReg) {
        self.emit32(
            0x1E20_0800
                | ((ftype & 3) << 22)
                | (vm.enc() << 16)
                | ((opcode & 0xF) << 12)
                | (vn.enc() << 5)
                | vd.enc(),
        );
    }

    #[inline]
    fn emit_fp_1src(&mut self, ftype: u32, opcode: u32, vd: VReg, vn: VReg) {
        self.emit32(
            0x1E20_4000
                | ((ftype & 3) << 22)
                | ((opcode & 0x3F) << 15)
                | (vn.enc() << 5)
                | vd.enc(),
        );
    }

    /// `FADD Sd, Sn, Sm`.
    #[inline]
    pub fn fadd_s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(0, 0x2, vd, vn, vm);
    }

    /// `FSUB Sd, Sn, Sm`.
    #[inline]
    pub fn fsub_s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(0, 0x3, vd, vn, vm);
    }

    /// `FMUL Sd, Sn, Sm`.
    #[inline]
    pub fn fmul_s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(0, 0x0, vd, vn, vm);
    }

    /// `FDIV Sd, Sn, Sm`.
    #[inline]
    pub fn fdiv_s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(0, 0x1, vd, vn, vm);
    }

    /// `FMAX Sd, Sn, Sm`.
    #[inline]
    pub fn fmax_s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(0, 0x4, vd, vn, vm);
    }

    /// `FMIN Sd, Sn, Sm`.
    #[inline]
    pub fn fmin_s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(0, 0x5, vd, vn, vm);
    }

    /// `FMAXNM Sd, Sn, Sm`.
    #[inline]
    pub fn fmaxnm_s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(0, 0x6, vd, vn, vm);
    }

    /// `FMINNM Sd, Sn, Sm`.
    #[inline]
    pub fn fminnm_s(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(0, 0x7, vd, vn, vm);
    }

    /// `FMADD Sd, Sn, Sm, Sa` (`Sa + Sn * Sm`).
    #[inline]
    pub fn fmadd_s(&mut self, vd: VReg, vn: VReg, vm: VReg, va: VReg) {
        self.emit32(0x1F00_0000 | (vm.enc() << 16) | (va.enc() << 10) | (vn.enc() << 5) | vd.enc());
    }

    /// `FMSUB Sd, Sn, Sm, Sa` (`Sa - Sn * Sm`).
    #[inline]
    pub fn fmsub_s(&mut self, vd: VReg, vn: VReg, vm: VReg, va: VReg) {
        self.emit32(0x1F00_8000 | (vm.enc() << 16) | (va.enc() << 10) | (vn.enc() << 5) | vd.enc());
    }

    /// `FMOV Sd, Sn`.
    #[inline]
    pub fn fmov_s(&mut self, vd: VReg, vn: VReg) {
        self.emit_fp_1src(0, 0x00, vd, vn);
    }

    /// `FABS Sd, Sn`.
    #[inline]
    pub fn fabs_s(&mut self, vd: VReg, vn: VReg) {
        self.emit_fp_1src(0, 0x01, vd, vn);
    }

    /// `FNEG Sd, Sn`.
    #[inline]
    pub fn fneg_s(&mut self, vd: VReg, vn: VReg) {
        self.emit_fp_1src(0, 0x02, vd, vn);
    }

    /// `FSQRT Sd, Sn`.
    #[inline]
    pub fn fsqrt_s(&mut self, vd: VReg, vn: VReg) {
        self.emit_fp_1src(0, 0x03, vd, vn);
    }

    /// `FCMP Sn, Sm`.
    #[inline]
    pub fn fcmp_s(&mut self, vn: VReg, vm: VReg) {
        self.emit32(0x1E20_2000 | (vm.enc() << 16) | (vn.enc() << 5));
    }

    /// `FCMP Sn, #0.0`.
    #[inline]
    pub fn fcmp_s_zero(&mut self, vn: VReg) {
        self.emit32(0x1E20_2008 | (vn.enc() << 5));
    }

    /// `FCSEL Sd, Sn, Sm, <cond>`.
    #[inline]
    pub fn fcsel_s(&mut self, vd: VReg, vn: VReg, vm: VReg, cond: Cond) {
        self.emit32(
            0x1E20_0C00 | (vm.enc() << 16) | (cond.enc() << 12) | (vn.enc() << 5) | vd.enc(),
        );
    }

    /// `FCVTZS Wd, Sn` (round toward zero float -> signed 32-bit GPR).
    #[inline]
    pub fn fcvtzs_w_s(&mut self, rd: Reg, vn: VReg) {
        self.emit32(0x1E38_0000 | (vn.enc() << 5) | rd.enc());
    }

    /// `SCVTF Sd, Wn` (signed 32-bit GPR -> float).
    #[inline]
    pub fn scvtf_s_w(&mut self, vd: VReg, rn: Reg) {
        self.emit32(0x1E22_0000 | (rn.enc() << 5) | vd.enc());
    }

    /// `FMOV Sd, Wn` (bitwise move 32-bit GPR -> `S` register).
    #[inline]
    pub fn fmov_w_to_s(&mut self, vd: VReg, rn: Reg) {
        self.emit32(0x1E27_0000 | (rn.enc() << 5) | vd.enc());
    }

    /// `FMOV Wd, Sn` (bitwise move `S` register -> 32-bit GPR).
    #[inline]
    pub fn fmov_s_to_w(&mut self, rd: Reg, vn: VReg) {
        self.emit32(0x1E26_0000 | (vn.enc() << 5) | rd.enc());
    }

    /// `FMOV Dd, Xn` (bitwise move 64-bit GPR -> `D` register).
    #[inline]
    pub fn fmov_x_to_d(&mut self, vd: VReg, rn: Reg) {
        self.emit32(0x9E67_0000 | (rn.enc() << 5) | vd.enc());
    }

    /// `FMOV Xd, Dn` (bitwise move `D` register -> 64-bit GPR).
    #[inline]
    pub fn fmov_d_to_x(&mut self, rd: Reg, vn: VReg) {
        self.emit32(0x9E66_0000 | (vn.enc() << 5) | rd.enc());
    }

    /// `FADD Dd, Dn, Dm`.
    #[inline]
    pub fn fadd_d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(1, 0x2, vd, vn, vm);
    }

    /// `FSUB Dd, Dn, Dm`.
    #[inline]
    pub fn fsub_d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(1, 0x3, vd, vn, vm);
    }

    /// `FMUL Dd, Dn, Dm`.
    #[inline]
    pub fn fmul_d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(1, 0x0, vd, vn, vm);
    }

    /// `FDIV Dd, Dn, Dm`.
    #[inline]
    pub fn fdiv_d(&mut self, vd: VReg, vn: VReg, vm: VReg) {
        self.emit_fp_2src(1, 0x1, vd, vn, vm);
    }

    /// `FSQRT Dd, Dn`.
    #[inline]
    pub fn fsqrt_d(&mut self, vd: VReg, vn: VReg) {
        self.emit_fp_1src(1, 0x03, vd, vn);
    }

    /// `FCVT Sd, Dn` (double -> single).
    #[inline]
    pub fn fcvt_s_d(&mut self, vd: VReg, vn: VReg) {
        self.emit_fp_1src(1, 0x04, vd, vn);
    }

    /// `FCVT Dd, Sn` (single -> double).
    #[inline]
    pub fn fcvt_d_s(&mut self, vd: VReg, vn: VReg) {
        self.emit_fp_1src(0, 0x05, vd, vn);
    }

    /// `ADDV Sd, Vn.4S` (horizontal unsigned sum across 4x32-bit lanes into `Sd`).
    #[inline]
    pub fn v_addv_4s(&mut self, vd: VReg, vn: VReg) {
        self.emit32(0x4EB1_B800 | (vn.enc() << 5) | vd.enc());
    }

    /// `MRS Xt, FPCR` (read floating-point control register).
    #[inline]
    pub fn mrs_fpcr(&mut self, rd: Reg) {
        self.emit32(0xD53B_4400 | rd.enc());
    }

    /// `MSR FPCR, Xt` (write floating-point control register).
    #[inline]
    pub fn msr_fpcr(&mut self, rn: Reg) {
        self.emit32(0xD51B_4400 | rn.enc());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(asm: &mut Asm) -> Vec<u32> {
        asm.finish().as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
    }

    #[test]
    fn logical_imm_round_trip_matches_armv8_bitmask_rules() {
        let decode_logical_imm64 = |n: u32, immr: u32, imms: u32| -> u64 {
            let combined = (n << 6) | (!imms & 0x3F);
            let len = 31 - combined.leading_zeros();
            let esize = 1u32 << len;
            let levels = esize - 1;
            let s = imms & levels;
            let r = immr & levels;
            let welem = if s + 1 == 64 { u64::MAX } else { (1u64 << (s + 1)) - 1 };
            let mask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
            let rot = if esize == 64 {
                welem.rotate_right(r)
            } else {
                ((welem >> r) | (welem << (esize - r))) & mask
            };
            let mut out = 0u64;
            let mut off = 0u32;
            while off < 64 {
                out |= rot << off;
                off += esize;
            }
            out
        };

        assert_eq!(encode_logical_imm64(0), None);
        assert_eq!(encode_logical_imm64(u64::MAX), None);
        assert_eq!(encode_logical_imm32(0), None);
        assert_eq!(encode_logical_imm32(u32::MAX), None);

        let valid64 = [
            1u64,
            0xFF,
            0xFFFF,
            0xFFFF_FFFF,
            0x1FFF_FFFF,
            0xFFFF_FFF0,
            0x7FFF_FFFF_FFFF_FFFF,
            0x8000_0000_0000_0000,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0F0F_0F0F_0F0F_0F0F,
            0x00FF_00FF_00FF_00FF,
            0x0000_FFFF_0000_FFFF,
            0xF000_0000_0000_000F,
        ];
        for &v in &valid64 {
            let (n, immr, imms) =
                encode_logical_imm64(v).unwrap_or_else(|| panic!("expected valid {v:#x}"));
            assert_eq!(decode_logical_imm64(n, immr, imms), v, "round-trip failed for {v:#x}");
        }

        let valid32 =
            [1u32, 0xFF, 0xFFFF, 0x1FFF_FFFF, 0xFFFF_FFF0, 0x8000_0000, 0x5555_5555, 0xF000_000F];
        for &v in &valid32 {
            let (immr, imms) =
                encode_logical_imm32(v).unwrap_or_else(|| panic!("expected valid32 {v:#x}"));
            let decoded = decode_logical_imm64(0, immr, imms) as u32;
            assert_eq!(decoded, v, "round-trip32 failed for {v:#x}");
        }

        // Non-encodable patterns (two disjoint runs of different lengths).
        assert_eq!(encode_logical_imm64(0x1234_5678_9ABC_DEF0), None);
        assert_eq!(encode_logical_imm32(0x1234_5678), None);
    }

    #[test]
    fn encodes_gpr_alu_and_mul_div_instructions() {
        let mut a = Asm::new();
        a.add_imm64(Reg::X0, Reg::X1, 0x123);
        a.sub_imm32(Reg::X2, Reg::X3, 0x45);
        a.adds_reg64(Reg::X4, Reg::X5, Reg::X6);
        a.subs_reg32(Reg::X7, Reg::X8, Reg::X9);
        a.and_reg64(Reg::X10, Reg::X11, Reg::X12);
        a.orr_reg64(Reg::X13, Reg::X14, Reg::X15);
        a.eor_reg64(Reg::X16, Reg::X17, Reg::X18);
        a.orn_reg64(Reg::X19, Reg::X20, Reg::X21);
        a.mvn64(Reg::X22, Reg::X23);
        a.lsl_reg64(Reg::X0, Reg::X1, Reg::X2);
        a.lsr_reg32(Reg::X3, Reg::X4, Reg::X5);
        a.asr_reg64(Reg::X6, Reg::X7, Reg::X8);
        a.lsl_imm64(Reg::X0, Reg::X1, 12);
        a.lsr_imm32(Reg::X2, Reg::X3, 5);
        a.asr_imm64(Reg::X4, Reg::X5, 16);
        a.sdiv64(Reg::X0, Reg::X1, Reg::X2);
        a.udiv32(Reg::X3, Reg::X4, Reg::X5);
        a.mul64(Reg::X6, Reg::X7, Reg::X8);
        a.smull(Reg::X9, Reg::X10, Reg::X11);
        a.umull(Reg::X12, Reg::X13, Reg::X14);
        a.madd64(Reg::X15, Reg::X16, Reg::X17, Reg::X18);
        a.msub32(Reg::X19, Reg::X20, Reg::X21, Reg::X22);
        a.sxtw64(Reg::X0, Reg::X1);
        a.uxtw64(Reg::X2, Reg::X3);
        a.sxth64(Reg::X4, Reg::X5);
        a.sxtb64(Reg::X6, Reg::X7);
        a.movz64(Reg::X8, 0xABCD, 16);
        a.movk64(Reg::X8, 0x1234, 32);
        a.movn64(Reg::X9, 0x00FF, 0);
        a.cmp_reg64(Reg::X1, Reg::X2);
        a.csel64(Reg::X0, Reg::X1, Reg::X2, Cond::Lt);
        a.csinc64(Reg::X3, Reg::X4, Reg::X5, Cond::Eq);
        a.cset64(Reg::X6, Cond::Gt);
        a.clz64(Reg::X7, Reg::X8);
        a.cls32(Reg::X9, Reg::X10);
        assert!(a.try_and_imm32(Reg::X11, Reg::X12, 0x1FFF_FFFF));

        let expected = [
            0x9104_8C20, // add x0, x1, #0x123
            0x5101_1462, // sub w2, w3, #0x45
            0xAB06_00A4, // adds x4, x5, x6
            0x6B09_0107, // subs w7, w8, w9
            0x8A0C_016A, // and x10, x11, x12
            0xAA0F_01CD, // orr x13, x14, x15
            0xCA12_0230, // eor x16, x17, x18
            0xAA35_0293, // orn x19, x20, x21
            0xAA37_03F6, // mvn x22, x23
            0x9AC2_2020, // lsl x0, x1, x2
            0x1AC5_2483, // lsr w3, w4, w5
            0x9AC8_28E6, // asr x6, x7, x8
            0xD374_CC20, // lsl x0, x1, #12
            0x5305_7C62, // lsr w2, w3, #5
            0x9350_FCA4, // asr x4, x5, #16
            0x9AC2_0C20, // sdiv x0, x1, x2
            0x1AC5_0883, // udiv w3, w4, w5
            0x9B08_7CE6, // mul x6, x7, x8
            0x9B2B_7D49, // smull x9, w10, w11
            0x9BAE_7DAC, // umull x12, w13, w14
            0x9B11_4A0F, // madd x15, x16, x17, x18
            0x1B15_DA93, // msub w19, w20, w21, w22
            0x9340_7C20, // sxtw x0, w1
            0x2A03_03E2, // mov w2, w3
            0x9340_3CA4, // sxth x4, w5
            0x9340_1CE6, // sxtb x6, w7
            0xD2B5_79A8, // movz x8, #0xabcd, lsl #16
            0xF2C2_4688, // movk x8, #0x1234, lsl #32
            0x9280_1FE9, // movn x9, #0xff
            0xEB02_003F, // cmp x1, x2
            0x9A82_B020, // csel x0, x1, x2, lt
            0x9A85_0483, // csinc x3, x4, x5, eq
            0x9A9F_D7E6, // cset x6, gt
            0xDAC0_1107, // clz x7, x8
            0x5AC0_1549, // cls w9, w10
            0x1200_718B, // and w11, w12, #0x1fffffff
        ];
        assert_eq!(words(&mut a), expected);
    }

    #[test]
    fn encodes_branches_fixups_and_patchable_direct_link() {
        let mut a = Asm::new();
        let l_mid = a.new_label();
        let l_end = a.new_label();

        let patch_slot = a.emit_patchable_b(); // offset 0
        a.b(l_mid); // offset 4 -> target 28 (+6 words)
        a.bl(l_end); // offset 8 -> target 40 (+8 words)
        a.b_cond(Cond::Ne, l_mid); // offset 12 -> target 28 (+4 words)
        a.cbz64(Reg::X0, l_end); // offset 16 -> target 40 (+6 words)
        a.cbnz32(Reg::X1, l_mid); // offset 20 -> target 28 (+2 words)
        a.tbz(Reg::X2, 31, l_end); // offset 24 -> target 40 (+4 words)
        a.bind(l_mid); // offset 28
        a.tbnz(Reg::X3, 63, l_mid); // offset 28 -> target 28 (0 words)
        a.br(Reg::X16); // offset 32
        a.blr(Reg::X17); // offset 36
        a.bind(l_end); // offset 40
        a.ret(); // offset 40

        let out = a.finish().to_vec();
        let mut patched = out;
        assert!(patch_b_rel26(&mut patched, patch_slot, 40)); // +10 words = 0x1400_000A

        let got: Vec<u32> =
            patched.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let expected = [
            0x1400_000A, // b +40
            0x1400_0006, // b +24
            0x9400_0008, // bl +32
            0x5400_0081, // b.ne +16
            0xB400_00C0, // cbz x0, +24
            0x3500_0041, // cbnz w1, +8
            0x36F8_0082, // tbz w2, #31, +16
            0xB7F8_0003, // tbnz x3, #63, +0
            0xD61F_0200, // br x16
            0xD63F_0220, // blr x17
            0xD65F_03C0, // ret
        ];
        assert_eq!(got, expected);
    }

    #[test]
    fn encodes_loads_stores_and_pairs() {
        let mut a = Asm::new();
        a.ldrb_imm(Reg::X0, Reg::X1, 7);
        a.ldrh_imm(Reg::X2, Reg::X3, 14);
        a.ldr32_imm(Reg::X4, Reg::X5, 28);
        a.ldr64_imm(Reg::X6, Reg::X7, 64);
        a.ldrsb64_imm(Reg::X8, Reg::X9, 3);
        a.ldrsh64_imm(Reg::X10, Reg::X11, 6);
        a.ldrsw_imm(Reg::X12, Reg::X13, 12);
        a.strb_imm(Reg::X0, Reg::X1, 7);
        a.strh_imm(Reg::X2, Reg::X3, 14);
        a.str32_imm(Reg::X4, Reg::X5, 28);
        a.str64_imm(Reg::X6, Reg::X7, 64);
        a.ldur64(Reg::X0, Reg::SP, -16);
        a.stur32(Reg::X1, Reg::X2, -8);
        a.ldr64_reg(Reg::X3, Reg::X4, Reg::X5);
        a.str32_reg_uxtw(Reg::X6, Reg::X7, Reg::X8);
        a.stp64_pre(Reg::FP, Reg::LR, Reg::SP, -16);
        a.ldp64_post(Reg::FP, Reg::LR, Reg::SP, 16);
        a.ldr_q_imm(VReg::V0, Reg::X1, 32);
        a.str_q_imm(VReg::V1, Reg::X2, 48);
        a.ldr_q_reg_uxtw(VReg::V2, Reg::X3, Reg::X4);
        a.str_q_reg_uxtw(VReg::V5, Reg::X6, Reg::X7);

        let expected = [
            0x3940_1C20, // ldrb w0, [x1, #7]
            0x7940_1C62, // ldrh w2, [x3, #14]
            0xB940_1CA4, // ldr w4, [x5, #28]
            0xF940_20E6, // ldr x6, [x7, #64]
            0x3980_0D28, // ldrsb x8, [x9, #3]
            0x7980_0D6A, // ldrsh x10, [x11, #6]
            0xB980_0DAC, // ldrsw x12, [x13, #12]
            0x3900_1C20, // strb w0, [x1, #7]
            0x7900_1C62, // strh w2, [x3, #14]
            0xB900_1CA4, // str w4, [x5, #28]
            0xF900_20E6, // str x6, [x7, #64]
            0xF85F_03E0, // ldur x0, [sp, #-16]
            0xB81F_8041, // stur w1, [x2, #-8]
            0xF865_6883, // ldr x3, [x4, x5]
            0xB828_48E6, // str w6, [x7, w8, uxtw]
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            0x3DC0_0820, // ldr q0, [x1, #32]
            0x3D80_0C41, // str q1, [x2, #48]
            0x3CE4_4862, // ldr q2, [x3, w4, uxtw]
            0x3CA7_48C5, // str q5, [x6, w7, uxtw]
        ];
        assert_eq!(words(&mut a), expected);
    }

    #[test]
    fn encodes_neon_simd_and_scalar_fp_instructions() {
        let mut a = Asm::new();
        // Integer NEON
        a.v_add(VecSize::S4, VReg::V0, VReg::V1, VReg::V2);
        a.v_sub(VecSize::H8, VReg::V3, VReg::V4, VReg::V5);
        a.v_sqadd(VecSize::H8, VReg::V6, VReg::V7, VReg::V8);
        a.v_sqsub(VecSize::S4, VReg::V9, VReg::V10, VReg::V11);
        a.v_uqadd(VecSize::B16, VReg::V12, VReg::V13, VReg::V14);
        a.v_uqsub(VecSize::B16, VReg::V15, VReg::V16, VReg::V17);
        a.v_cmgt(VecSize::S4, VReg::V0, VReg::V1, VReg::V2);
        a.v_cmeq(VecSize::H8, VReg::V3, VReg::V4, VReg::V5);
        a.v_smax(VecSize::H8, VReg::V6, VReg::V7, VReg::V8);
        a.v_smin(VecSize::S4, VReg::V9, VReg::V10, VReg::V11);
        a.v_and(VReg::V0, VReg::V1, VReg::V2);
        a.v_orr(VReg::V3, VReg::V4, VReg::V5);
        a.v_eor(VReg::V6, VReg::V7, VReg::V8);
        a.v_mvn(VReg::V9, VReg::V10);
        a.v_bic(VReg::V11, VReg::V12, VReg::V13);
        a.v_shl_imm(VecSize::H8, VReg::V0, VReg::V1, 3);
        a.v_sshr_imm(VecSize::S4, VReg::V2, VReg::V3, 5);
        a.v_ushr_imm(VecSize::B16, VReg::V4, VReg::V5, 2);
        a.v_uzp1(VecSize::H8, VReg::V0, VReg::V1, VReg::V2);
        a.v_uzp2(VecSize::S4, VReg::V3, VReg::V4, VReg::V5);
        a.v_zip1(VecSize::B16, VReg::V6, VReg::V7, VReg::V8);
        a.v_zip2(VecSize::D2, VReg::V9, VReg::V10, VReg::V11);
        a.v_ext(VReg::V12, VReg::V13, VReg::V14, 8);
        a.v_rev16(VReg::V0, VReg::V1);
        a.v_rev32(VecSize::H8, VReg::V2, VReg::V3);
        a.v_rev64(VecSize::S4, VReg::V4, VReg::V5);
        a.v_dup_gpr(VecSize::S4, VReg::V6, Reg::X7);
        a.v_dup_elem(VecSize::S4, VReg::V8, VReg::V9, 2);
        a.v_ins_gpr(VecSize::D2, VReg::V10, 1, Reg::X11);
        a.v_ins_elem(VecSize::S4, VReg::V12, 3, VReg::V13, 1);
        // 4S float NEON
        a.v_fadd_4s(VReg::V0, VReg::V1, VReg::V2);
        a.v_fsub_4s(VReg::V3, VReg::V4, VReg::V5);
        a.v_fmul_4s(VReg::V6, VReg::V7, VReg::V8);
        a.v_fmla_4s(VReg::V9, VReg::V10, VReg::V11);
        a.v_fmls_4s(VReg::V12, VReg::V13, VReg::V14);
        a.v_fdiv_4s(VReg::V15, VReg::V16, VReg::V17);
        a.v_fsqrt_4s(VReg::V0, VReg::V1);
        a.v_fabs_4s(VReg::V2, VReg::V3);
        a.v_fneg_4s(VReg::V4, VReg::V5);
        a.v_fmaxnm_4s(VReg::V6, VReg::V7, VReg::V8);
        a.v_fminnm_4s(VReg::V9, VReg::V10, VReg::V11);
        a.v_fcvtzs_4s(VReg::V12, VReg::V13);
        a.v_scvtf_4s(VReg::V14, VReg::V15);
        a.v_fmul_elem_4s(VReg::V0, VReg::V1, VReg::V2, 3);
        a.v_fmla_elem_4s(VReg::V3, VReg::V4, VReg::V5, 2);
        // Scalar FP
        a.fadd_s(VReg::V0, VReg::V1, VReg::V2);
        a.fsub_s(VReg::V3, VReg::V4, VReg::V5);
        a.fmul_s(VReg::V6, VReg::V7, VReg::V8);
        a.fdiv_s(VReg::V9, VReg::V10, VReg::V11);
        a.fsqrt_s(VReg::V12, VReg::V13);
        a.fabs_s(VReg::V14, VReg::V15);
        a.fneg_s(VReg::V16, VReg::V17);
        a.fmaxnm_s(VReg::V18, VReg::V19, VReg::V20);
        a.fminnm_s(VReg::V21, VReg::V22, VReg::V23);
        a.fcvtzs_w_s(Reg::X0, VReg::V1);
        a.scvtf_s_w(VReg::V2, Reg::X3);
        a.fmov_w_to_s(VReg::V4, Reg::X5);
        a.fmov_s_to_w(Reg::X6, VReg::V7);

        let expected = [
            0x4EA2_8420, // add v0.4s, v1.4s, v2.4s
            0x6E65_8483, // sub v3.8h, v4.8h, v5.8h
            0x4E68_0CE6, // sqadd v6.8h, v7.8h, v8.8h
            0x4EAB_2D49, // sqsub v9.4s, v10.4s, v11.4s
            0x6E2E_0DAC, // uqadd v12.16b, v13.16b, v14.16b
            0x6E31_2E0F, // uqsub v15.16b, v16.16b, v17.16b
            0x4EA2_3420, // cmgt v0.4s, v1.4s, v2.4s
            0x6E65_8C83, // cmeq v3.8h, v4.8h, v5.8h
            0x4E68_64E6, // smax v6.8h, v7.8h, v8.8h
            0x4EAB_6D49, // smin v9.4s, v10.4s, v11.4s
            0x4E22_1C20, // and v0.16b, v1.16b, v2.16b
            0x4EA5_1C83, // orr v3.16b, v4.16b, v5.16b
            0x6E28_1CE6, // eor v6.16b, v7.16b, v8.16b
            0x6E20_5949, // not v9.16b, v10.16b
            0x4E6D_1D8B, // bic v11.16b, v12.16b, v13.16b
            0x4F13_5420, // shl v0.8h, v1.8h, #3
            0x4F3B_0462, // sshr v2.4s, v3.4s, #5
            0x6F0E_04A4, // ushr v4.16b, v5.16b, #2
            0x4E42_1820, // uzp1 v0.8h, v1.8h, v2.8h
            0x4E85_5883, // uzp2 v3.4s, v4.4s, v5.4s
            0x4E08_38E6, // zip1 v6.16b, v7.16b, v8.16b
            0x4ECB_7949, // zip2 v9.2d, v10.2d, v11.2d
            0x6E0E_41AC, // ext v12.16b, v13.16b, v14.16b, #8
            0x4E20_1820, // rev16 v0.16b, v1.16b
            0x6E60_0862, // rev32 v2.8h, v3.8h
            0x4EA0_08A4, // rev64 v4.4s, v5.4s
            0x4E04_0CE6, // dup v6.4s, w7
            0x4E14_0528, // dup v8.4s, v9.s[2]
            0x4E18_1D6A, // ins v10.d[1], x11
            0x6E1C_25AC, // ins v12.s[3], v13.s[1]
            0x4E22_D420, // fadd v0.4s, v1.4s, v2.4s
            0x4EA5_D483, // fsub v3.4s, v4.4s, v5.4s
            0x6E28_DCE6, // fmul v6.4s, v7.4s, v8.4s
            0x4E2B_CD49, // fmla v9.4s, v10.4s, v11.4s
            0x4EAE_CDAC, // fmls v12.4s, v13.4s, v14.4s
            0x6E31_FE0F, // fdiv v15.4s, v16.4s, v17.4s
            0x6EA1_F820, // fsqrt v0.4s, v1.4s
            0x4EA0_F862, // fabs v2.4s, v3.4s
            0x6EA0_F8A4, // fneg v4.4s, v5.4s
            0x4E28_C4E6, // fmaxnm v6.4s, v7.4s, v8.4s
            0x4EAB_C549, // fminnm v9.4s, v10.4s, v11.4s
            0x4EA1_B9AC, // fcvtzs v12.4s, v13.4s
            0x4E21_D9EE, // scvtf v14.4s, v15.4s
            0x4FA2_9820, // fmul v0.4s, v1.4s, v2.s[3]
            0x4F85_1883, // fmla v3.4s, v4.4s, v5.s[2]
            0x1E22_2820, // fadd s0, s1, s2
            0x1E25_3883, // fsub s3, s4, s5
            0x1E28_08E6, // fmul s6, s7, s8
            0x1E2B_1949, // fdiv s9, s10, s11
            0x1E21_C1AC, // fsqrt s12, s13
            0x1E20_C1EE, // fabs s14, s15
            0x1E21_4230, // fneg s16, s17
            0x1E34_6A72, // fmaxnm s18, s19, s20
            0x1E37_7AD5, // fminnm s21, s22, s23
            0x1E38_0020, // fcvtzs w0, s1
            0x1E22_0062, // scvtf s2, w3
            0x1E27_00A4, // fmov s4, w5
            0x1E26_00E6, // fmov w6, s7
        ];
        assert_eq!(words(&mut a), expected);
    }

    #[test]
    fn encodes_extended_alu_bitfield_simd_and_scalar_fp_variants() {
        let mut a = Asm::new();
        a.add_imm64_lsl12(Reg::X0, Reg::X1, 3);
        a.sub_imm64_lsl12(Reg::X2, Reg::X3, 5);
        a.add_shifted64(Reg::X4, Reg::X5, Reg::X6, Shift::Lsl, 4);
        a.add_ext64(Reg::X7, Reg::X8, Reg::X9, Extend::Uxtw, 2);
        a.sub_ext64(Reg::X10, Reg::X11, Reg::X12, Extend::Sxtw, 0);
        a.bic_reg64(Reg::X0, Reg::X1, Reg::X2);
        a.eon_reg64(Reg::X3, Reg::X4, Reg::X5);
        assert!(a.try_and_imm64(Reg::X6, Reg::X7, 0xFFFF_FFF0));
        assert!(a.try_orr_imm64(Reg::X8, Reg::X9, 0x00FF_00FF_00FF_00FF));
        assert!(a.try_eor_imm64(Reg::X10, Reg::X11, 0x8000_0000_0000_0000));
        assert!(a.try_tst_imm64(Reg::X12, 0xFF));
        a.ror_reg64(Reg::X0, Reg::X1, Reg::X2);
        a.ubfx64(Reg::X3, Reg::X4, 8, 16);
        a.sbfx32(Reg::X5, Reg::X6, 4, 12);
        a.bfi64(Reg::X7, Reg::X8, 16, 8);
        a.uxtb32(Reg::X9, Reg::X10);
        a.uxth32(Reg::X11, Reg::X12);
        a.rev64(Reg::X13, Reg::X14);
        a.rev32(Reg::X15, Reg::X16);
        a.smaddl(Reg::X0, Reg::X1, Reg::X2, Reg::X3);
        a.umaddl(Reg::X4, Reg::X5, Reg::X6, Reg::X7);
        a.smulh(Reg::X8, Reg::X9, Reg::X10);
        a.umulh(Reg::X11, Reg::X12, Reg::X13);
        a.csinv64(Reg::X0, Reg::X1, Reg::X2, Cond::Cs);
        a.csneg64(Reg::X3, Reg::X4, Reg::X5, Cond::Mi);
        a.ldp_d_imm(VReg::V8, VReg::V9, Reg::SP, 16);
        a.stp_d_imm(VReg::V10, VReg::V11, Reg::SP, 32);
        a.ldp_q_imm(VReg::V0, VReg::V1, Reg::X2, 64);
        a.stp_q_imm(VReg::V2, VReg::V3, Reg::X4, 96);
        a.ldr_s_imm(VReg::V4, Reg::X5, 16);
        a.str_d_imm(VReg::V6, Reg::X7, 24);
        a.ldur_q(VReg::V8, Reg::X9, -16);
        a.stur_q(VReg::V10, Reg::X11, -32);
        a.v_cmge(VecSize::S4, VReg::V0, VReg::V1, VReg::V2);
        a.v_cmhi(VecSize::H8, VReg::V3, VReg::V4, VReg::V5);
        a.v_cmhs(VecSize::B16, VReg::V6, VReg::V7, VReg::V8);
        a.v_umax(VecSize::B16, VReg::V9, VReg::V10, VReg::V11);
        a.v_umin(VecSize::H8, VReg::V12, VReg::V13, VReg::V14);
        a.v_mul(VecSize::S4, VReg::V15, VReg::V16, VReg::V17);
        a.v_sshl(VecSize::H8, VReg::V0, VReg::V1, VReg::V2);
        a.v_ushl(VecSize::S4, VReg::V3, VReg::V4, VReg::V5);
        a.v_orn(VReg::V6, VReg::V7, VReg::V8);
        a.v_bsl(VReg::V9, VReg::V10, VReg::V11);
        a.v_bit(VReg::V12, VReg::V13, VReg::V14);
        a.v_bif(VReg::V15, VReg::V16, VReg::V17);
        a.v_abs(VecSize::S4, VReg::V0, VReg::V1);
        a.v_neg(VecSize::H8, VReg::V2, VReg::V3);
        a.v_movi_zero(VReg::V4);
        a.v_trn1(VecSize::S4, VReg::V5, VReg::V6, VReg::V7);
        a.v_trn2(VecSize::H8, VReg::V8, VReg::V9, VReg::V10);
        a.v_umov32(Reg::X0, VReg::V1, 2);
        a.v_umov64(Reg::X2, VReg::V3, 1);
        a.v_fmax_4s(VReg::V0, VReg::V1, VReg::V2);
        a.v_fmin_4s(VReg::V3, VReg::V4, VReg::V5);
        a.v_fcmeq_4s(VReg::V6, VReg::V7, VReg::V8);
        a.v_fcmge_4s(VReg::V9, VReg::V10, VReg::V11);
        a.v_fcmgt_4s(VReg::V12, VReg::V13, VReg::V14);
        a.v_fmls_elem_4s(VReg::V15, VReg::V16, VReg::V17, 1);
        a.fmadd_s(VReg::V0, VReg::V1, VReg::V2, VReg::V3);
        a.fmsub_s(VReg::V4, VReg::V5, VReg::V6, VReg::V7);
        a.fmov_s(VReg::V8, VReg::V9);
        a.fcmp_s(VReg::V10, VReg::V11);
        a.fcmp_s_zero(VReg::V12);
        a.fcsel_s(VReg::V13, VReg::V14, VReg::V15, Cond::Le);
        a.fmov_x_to_d(VReg::V0, Reg::X1);
        a.fmov_d_to_x(Reg::X2, VReg::V3);
        a.fadd_d(VReg::V4, VReg::V5, VReg::V6);
        a.fsub_d(VReg::V7, VReg::V8, VReg::V9);
        a.fmul_d(VReg::V10, VReg::V11, VReg::V12);
        a.fdiv_d(VReg::V13, VReg::V14, VReg::V15);
        a.fsqrt_d(VReg::V16, VReg::V17);
        a.fcvt_s_d(VReg::V18, VReg::V19);
        a.fcvt_d_s(VReg::V20, VReg::V21);
        a.nop();
        a.brk(0x42);

        let expected = [
            0x9140_0C20, // add x0, x1, #3, lsl #12
            0xD140_1462, // sub x2, x3, #5, lsl #12
            0x8B06_10A4, // add x4, x5, x6, lsl #4
            0x8B29_4907, // add x7, x8, w9, uxtw #2
            0xCB2C_C16A, // sub x10, x11, w12, sxtw
            0x8A22_0020, // bic x0, x1, x2
            0xCA25_0083, // eon x3, x4, x5
            0x927C_6CE6, // and x6, x7, #0xfffffff0
            0xB200_9D28, // orr x8, x9, #0x00ff00ff00ff00ff
            0xD241_016A, // eor x10, x11, #0x8000000000000000
            0xF240_1D9F, // tst x12, #0xff
            0x9AC2_2C20, // ror x0, x1, x2
            0xD348_5C83, // ubfx x3, x4, #8, #16
            0x1304_3CC5, // sbfx w5, w6, #4, #12
            0xB370_1D07, // bfi x7, x8, #16, #8
            0x5300_1D49, // uxtb w9, w10
            0x5300_3D8B, // uxth w11, w12
            0xDAC0_0DCD, // rev x13, x14
            0x5AC0_0A0F, // rev w15, w16
            0x9B22_0C20, // smaddl x0, w1, w2, x3
            0x9BA6_1CA4, // umaddl x4, w5, w6, x7
            0x9B4A_7D28, // smulh x8, x9, x10
            0x9BCD_7D8B, // umulh x11, x12, x13
            0xDA82_2020, // csinv x0, x1, x2, cs
            0xDA85_4483, // csneg x3, x4, x5, mi
            0x6D41_27E8, // ldp d8, d9, [sp, #16]
            0x6D02_2FEA, // stp d10, d11, [sp, #32]
            0xAD42_0440, // ldp q0, q1, [x2, #64]
            0xAD03_0C82, // stp q2, q3, [x4, #96]
            0xBD40_10A4, // ldr s4, [x5, #16]
            0xFD00_0CE6, // str d6, [x7, #24]
            0x3CDF_0128, // ldur q8, [x9, #-16]
            0x3C9E_016A, // stur q10, [x11, #-32]
            0x4EA2_3C20, // cmge v0.4s, v1.4s, v2.4s
            0x6E65_3483, // cmhi v3.8h, v4.8h, v5.8h
            0x6E28_3CE6, // cmhs v6.16b, v7.16b, v8.16b
            0x6E2B_6549, // umax v9.16b, v10.16b, v11.16b
            0x6E6E_6DAC, // umin v12.8h, v13.8h, v14.8h
            0x4EB1_9E0F, // mul v15.4s, v16.4s, v17.4s
            0x4E62_4420, // sshl v0.8h, v1.8h, v2.8h
            0x6EA5_4483, // ushl v3.4s, v4.4s, v5.4s
            0x4EE8_1CE6, // orn v6.16b, v7.16b, v8.16b
            0x6E6B_1D49, // bsl v9.16b, v10.16b, v11.16b
            0x6EAE_1DAC, // bit v12.16b, v13.16b, v14.16b
            0x6EF1_1E0F, // bif v15.16b, v16.16b, v17.16b
            0x4EA0_B820, // abs v0.4s, v1.4s
            0x6E60_B862, // neg v2.8h, v3.8h
            0x6F00_E404, // movi v4.2d, #0
            0x4E87_28C5, // trn1 v5.4s, v6.4s, v7.4s
            0x4E4A_6928, // trn2 v8.8h, v9.8h, v10.8h
            0x0E14_3C20, // umov w0, v1.s[2]
            0x4E18_3C62, // umov x2, v3.d[1]
            0x4E22_F420, // fmax v0.4s, v1.4s, v2.4s
            0x4EA5_F483, // fmin v3.4s, v4.4s, v5.4s
            0x4E28_E4E6, // fcmeq v6.4s, v7.4s, v8.4s
            0x6E2B_E549, // fcmge v9.4s, v10.4s, v11.4s
            0x6EAE_E5AC, // fcmgt v12.4s, v13.4s, v14.4s
            0x4FB1_520F, // fmls v15.4s, v16.4s, v17.s[1]
            0x1F02_0C20, // fmadd s0, s1, s2, s3
            0x1F06_9CA4, // fmsub s4, s5, s6, s7
            0x1E20_4128, // fmov s8, s9
            0x1E2B_2140, // fcmp s10, s11
            0x1E20_2188, // fcmp s12, #0.0
            0x1E2F_DDCD, // fcsel s13, s14, s15, le
            0x9E67_0020, // fmov d0, x1
            0x9E66_0062, // fmov x2, d3
            0x1E66_28A4, // fadd d4, d5, d6
            0x1E69_3907, // fsub d7, d8, d9
            0x1E6C_096A, // fmul d10, d11, d12
            0x1E6F_19CD, // fdiv d13, d14, d15
            0x1E61_C230, // fsqrt d16, d17
            0x1E62_4272, // fcvt s18, d19
            0x1E22_C2B4, // fcvt d20, s21
            0xD503_201F, // nop
            0xD420_0840, // brk #0x42
        ];
        assert_eq!(words(&mut a), expected);
    }

    #[test]
    fn mov_imm64_and_mov_imm32_materialize_minimal_sequences() {
        let mut a = Asm::new();
        a.mov_imm64(Reg::X0, 0);
        assert_eq!(a.len(), 4);
        a.clear();
        a.mov_imm64(Reg::X0, u64::MAX);
        assert_eq!(a.len(), 4);
        a.clear();
        a.mov_imm64(Reg::X0, 0x00FF_00FF_00FF_00FF); // 1-insn ORR logical imm
        assert_eq!(a.len(), 4);
        a.clear();
        a.mov_imm64(Reg::X0, 0xFFFF_FFFF_1234_5678); // MOVN + MOVK = 2 insns
        assert_eq!(a.len(), 8);
        a.clear();
        a.mov_imm64(Reg::X0, 0x1122_3344_5566_7788); // MOVZ + 3 MOVKs = 4 insns
        assert_eq!(a.len(), 16);
        a.clear();
        a.mov_imm32(Reg::X1, 0x1FFF_FFFF); // 1-insn ORR logical imm
        assert_eq!(a.len(), 4);
        a.clear();
        a.mov_imm32(Reg::X1, 0x1234_5678); // MOVZ + MOVK = 2 insns
        assert_eq!(a.len(), 8);
    }

    #[test]
    fn encodes_fpcr_and_neon_addv_4s() {
        let mut a = Asm::new();
        a.mrs_fpcr(Reg::X0);
        a.msr_fpcr(Reg::X1);
        a.v_addv_4s(VReg::V2, VReg::V3);
        a.v_addv_4s(VReg::V0, VReg::V7);
        assert_eq!(
            words(&mut a),
            [
                0xD53B_4400, // mrs x0, fpcr
                0xD51B_4401, // msr fpcr, x1
                0x4EB1_B862, // addv s2, v3.4s
                0x4EB1_B8E0, // addv s0, v7.4s
            ]
        );
    }
}
