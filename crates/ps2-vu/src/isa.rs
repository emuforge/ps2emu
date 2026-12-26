//! VU instruction types, upper control bits, COP2 (VU0 macro mode), and micro-mode decoding.
//!
//! Sources:
//! - ps2tek (`1c91660`), "VU Instruction Format and Decoding" (64-bit upper/lower
//!   layout, upper control bits `I`, `E`, `M`, `D`, `T`).
//! - ps2tek (`1c91660`), "EE Instruction Decoding" (COP2, BC2, COP2 Special1,
//!   COP2 Special2 opcode tables, shared with micro-mode upper instructions and
//!   the `bit 31 = 1` lower instruction group).
//! - MIPS III and MIPS IV architecture manuals (standard COP2 operand bit
//!   positions `rt = 20..16`, `rd = 15..11`, `sa = 10..6`).
//! - `ps2autotests` (`97469ff`): `cpu/vu0_macro/integer.elf` confirms `VIADDI`
//!   signed 5-bit immediate in bits `10..6` and `VIADD`/`VISUB`/`VIAND`/`VIOR`
//!   register positions; `vu/assemble/{types.h,encoding.h,ops.cpp}` confirm
//!   the micro-mode lower 32-bit binary encodings outside `bits 31..25 == 0x40`,
//!   the VU1 Special2 extensions (`MFP`, `XTOP`, `XITOP`, `XGKICK`, `WAITP`,
//!   and the 13 EFU ops), `FieldMask` bit order (`24=x..21=w`), Special2
//!   `fsf`/`ftf` positions (`22..21` / `24..23`), and split `IMM15`
//!   (`(imm & 0x7FF) | ((imm & 0x7800) << 10)`); `vu/lower/integer.elf`
//!   confirms 15-bit unsigned immediates for `IADDIU`/`ISUBIU`; `vu/upper/clip.elf`
//!   confirms 12-bit `FCGET` readback; `vu/test_runner.cpp` confirms bitwise
//!   `FSOR` status readback.

/// Component field mask for `{x, y, z, w}` (bit 3 = x, bit 2 = y, bit 1 = z, bit 0 = w).
///
/// Matches ps2tek's MAC flag layout (`Ox, Oy, Oz, Ow` from MSB to LSB) and the
/// encoded `DEST` field in bits `24..21` (`ps2autotests` `97469ff`,
/// `vu/assemble/{types.h,encoding.h}`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FieldMask(pub u8);

impl FieldMask {
    /// No lanes selected.
    pub const NONE: Self = Self(0b0000);
    /// X lane only.
    pub const X: Self = Self(0b1000);
    /// Y lane only.
    pub const Y: Self = Self(0b0100);
    /// Z lane only.
    pub const Z: Self = Self(0b0010);
    /// W lane only.
    pub const W: Self = Self(0b0001);
    /// X, Y, Z lanes.
    pub const XYZ: Self = Self(0b1110);
    /// All four lanes (`x, y, z, w`).
    pub const XYZW: Self = Self(0b1111);

    /// Creates a mask clamped to its low 4 bits.
    #[must_use]
    pub const fn new(bits: u8) -> Self {
        Self(bits & 0x0F)
    }

    /// Returns whether lane `idx` (`0 = x, 1 = y, 2 = z, 3 = w`) is enabled.
    #[must_use]
    pub const fn lane(self, idx: usize) -> bool {
        (self.0 & (1 << (3 - idx))) != 0
    }
}

/// Broadcast component selector (`x`, `y`, `z`, `w`) used by `*x/*y/*z/*w` and
/// `fsf`/`ftf` instructions (ps2tek, "EE Instruction Decoding", COP2 Special1/2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Bc {
    /// X component (lane 0).
    #[default]
    X = 0,
    /// Y component (lane 1).
    Y = 1,
    /// Z component (lane 2).
    Z = 2,
    /// W component (lane 3).
    W = 3,
}

impl Bc {
    /// Converts a 2-bit selector `0..=3` to a broadcast component.
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x3 {
            0 => Self::X,
            1 => Self::Y,
            2 => Self::Z,
            _ => Self::W,
        }
    }

    /// Lane index `0..=3`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Control flags in bits 31..27 of a VU upper instruction
/// (ps2tek, "VU Instruction Format and Decoding", "Upper Instructions").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpperCtrl {
    /// Bit 31 (`I`): load the lower 32-bit word into the `I` register instead of
    /// executing a lower instruction.
    pub i: bool,
    /// Bit 30 (`E`): end microprogram execution after one delay-slot instruction.
    pub e: bool,
    /// Bit 29 (`M`): VU0 only; ends interlock on a `QMTC2.I`/`CTC2.I` instruction.
    pub m: bool,
    /// Bit 28 (`D`): debug break; halts the VU and raises an EE interrupt.
    pub d: bool,
    /// Bit 27 (`T`): debug halt; acts similarly to `D`.
    pub t: bool,
}

impl UpperCtrl {
    /// Extracts the upper control bits from a 32-bit upper instruction word.
    #[must_use]
    pub const fn from_word(word: u32) -> Self {
        Self {
            i: (word & (1 << 31)) != 0,
            e: (word & (1 << 30)) != 0,
            m: (word & (1 << 29)) != 0,
            d: (word & (1 << 28)) != 0,
            t: (word & (1 << 27)) != 0,
        }
    }

    /// Encodes the upper control bits into bits 31..27 of a 32-bit word.
    #[must_use]
    pub const fn to_bits(self) -> u32 {
        ((self.i as u32) << 31)
            | ((self.e as u32) << 30)
            | ((self.m as u32) << 29)
            | ((self.d as u32) << 28)
            | ((self.t as u32) << 27)
    }
}

/// VU upper-pipeline operations (FMAC arithmetic, conversions, `CLIP`, `NOP`).
///
/// Instruction list from ps2tek (`1c91660`), "EE Instruction Decoding"
/// (COP2 Special1 and Special2 tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpperOp {
    /// `ADD`: `fd = fs + ft`.
    Add {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `ADDbc`: `fd = fs + ft.bc`.
    AddBc {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `ADDi`: `fd = fs + I`.
    AddI {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `ADDq`: `fd = fs + Q`.
    AddQ {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `ADDA`: `ACC = fs + ft`.
    Adda {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `ADDAbc`: `ACC = fs + ft.bc`.
    AddaBc {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `ADDAi`: `ACC = fs + I`.
    AddaI {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `ADDAq`: `ACC = fs + Q`.
    AddaQ {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `SUB`: `fd = fs - ft`.
    Sub {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `SUBbc`: `fd = fs - ft.bc`.
    SubBc {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `SUBi`: `fd = fs - I`.
    SubI {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `SUBq`: `fd = fs - Q`.
    SubQ {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `SUBA`: `ACC = fs - ft`.
    Suba {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `SUBAbc`: `ACC = fs - ft.bc`.
    SubaBc {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `SUBAi`: `ACC = fs - I`.
    SubaI {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `SUBAq`: `ACC = fs - Q`.
    SubaQ {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MUL`: `fd = fs * ft`.
    Mul {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `MULbc`: `fd = fs * ft.bc`.
    MulBc {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `MULi`: `fd = fs * I`.
    MulI {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MULq`: `fd = fs * Q`.
    MulQ {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MULA`: `ACC = fs * ft`.
    Mula {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `MULAbc`: `ACC = fs * ft.bc`.
    MulaBc {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `MULAi`: `ACC = fs * I`.
    MulaI {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MULAq`: `ACC = fs * Q`.
    MulaQ {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MADD`: `fd = ACC + fs * ft`.
    Madd {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `MADDbc`: `fd = ACC + fs * ft.bc`.
    MaddBc {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `MADDi`: `fd = ACC + fs * I`.
    MaddI {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MADDq`: `fd = ACC + fs * Q`.
    MaddQ {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MADDA`: `ACC = ACC + fs * ft`.
    Madda {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `MADDAbc`: `ACC = ACC + fs * ft.bc`.
    MaddaBc {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `MADDAi`: `ACC = ACC + fs * I`.
    MaddaI {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MADDAq`: `ACC = ACC + fs * Q`.
    MaddaQ {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MSUB`: `fd = ACC - fs * ft`.
    Msub {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `MSUBbc`: `fd = ACC - fs * ft.bc`.
    MsubBc {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `MSUBi`: `fd = ACC - fs * I`.
    MsubI {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MSUBq`: `fd = ACC - fs * Q`.
    MsubQ {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MSUBA`: `ACC = ACC - fs * ft`.
    Msuba {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `MSUBAbc`: `ACC = ACC - fs * ft.bc`.
    MsubaBc {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `MSUBAi`: `ACC = ACC - fs * I`.
    MsubaI {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MSUBAq`: `ACC = ACC - fs * Q`.
    MsubaQ {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `OPMULA`: outer-product first half (`ACC.xyz = fs.yzx * ft.zxy`).
    ///
    /// Component permutation order is standard 3D cross product; exact MAC flag
    /// behaviour is not detailed in ps2tek (`1c91660`) and awaits `ps2autotests`.
    Opmula {
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `OPMSUB`: outer-product second half (`fd.xyz = ACC.xyz - fs.yzx * ft.zxy`).
    Opmsub {
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `MAX`: `fd = max(fs, ft)`.
    Max {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `MAXbc`: `fd = max(fs, ft.bc)`.
    MaxBc {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `MAXi`: `fd = max(fs, I)`.
    MaxI {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MINI`: `fd = min(fs, ft)`.
    Mini {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
    },
    /// `MINIbc`: `fd = min(fs, ft.bc)`.
    MiniBc {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft`.
        ft: u8,
        /// Broadcast lane of `ft`.
        bc: Bc,
    },
    /// `MINIi`: `fd = min(fs, I)`.
    MiniI {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register.
        fd: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `ABS`: `ft = |fs|`.
    Abs {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `CLIPw`: compares `fs.xyz` against `|ft.w|` and shifts 6 bits into clip flags.
    Clip {
        /// Source vector register `fs`.
        fs: u8,
        /// Source vector register `ft` (uses `w` lane).
        ft: u8,
    },
    /// `ITOF0`/`4`/`12`/`15`: signed integer to float with `frac_bits` fractional bits.
    Itof {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Fractional scale shift (0, 4, 12, or 15).
        frac_bits: u8,
    },
    /// `FTOI0`/`4`/`12`/`15`: float to signed integer with `frac_bits` fractional bits.
    Ftoi {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Fractional scale shift (0, 4, 12, or 15).
        frac_bits: u8,
    },
    /// `NOP`.
    Nop,
}

/// VU lower-pipeline operations (integer ALU, loads/stores, FDIV, EFU, XGKICK,
/// flag operations, RNG, and branches).
///
/// Instruction names and latencies are from ps2tek (`1c91660`), "VU Registers",
/// "VU Pipelining", "VIF Commands", and "EE Instruction Decoding".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowerOp {
    /// No operation.
    Nop,
    /// Load lower 32-bit word into `I` register (upper `I`-bit set; ps2tek,
    /// "Upper Instructions").
    Loi(u32),
    /// `DIV`: `Q = fs.fsf / ft.ftf` (FDIV, 7 cycles; ps2tek, "FDIV Pipeline").
    Div {
        /// Numerator vector register `fs`.
        fs: u8,
        /// Numerator component.
        fsf: Bc,
        /// Denominator vector register `ft`.
        ft: u8,
        /// Denominator component.
        ftf: Bc,
    },
    /// `SQRT`: `Q = sqrt(ft.ftf)` (FDIV, 7 cycles; ps2tek, "FDIV Pipeline").
    Sqrt {
        /// Source vector register `ft`.
        ft: u8,
        /// Source component.
        ftf: Bc,
    },
    /// `RSQRT`: `Q = fs.fsf / sqrt(ft.ftf)` (FDIV, 13 cycles; ps2tek, "FDIV Pipeline").
    Rsqrt {
        /// Numerator vector register `fs`.
        fs: u8,
        /// Numerator component.
        fsf: Bc,
        /// Denominator vector register `ft`.
        ft: u8,
        /// Denominator component.
        ftf: Bc,
    },
    /// `WAITQ`: stalls until FDIV pipeline completes (ps2tek, "FDIV Pipeline").
    WaitQ,
    /// `IADD`: `id = is + it` (1-cycle integer latency; ps2tek, "Integer Pipeline").
    Iadd {
        /// Destination integer register.
        id: u8,
        /// Source integer register `is`.
        is: u8,
        /// Source integer register `it`.
        it: u8,
    },
    /// `ISUB`: `id = is - it`.
    Isub {
        /// Destination integer register.
        id: u8,
        /// Source integer register `is`.
        is: u8,
        /// Source integer register `it`.
        it: u8,
    },
    /// `IADDI`: `it = is + sign_ext(imm5)`.
    Iaddi {
        /// Destination integer register `it`.
        it: u8,
        /// Source integer register `is`.
        is: u8,
        /// Signed immediate.
        imm: i16,
    },
    /// `IADDIU`: `it = is + (imm & 0x7FFF)` (`ps2autotests` `97469ff`,
    /// `vu/lower/integer.elf`).
    Iaddiu {
        /// Destination integer register `it`.
        it: u8,
        /// Source integer register `is`.
        is: u8,
        /// 15-bit unsigned immediate.
        imm: u16,
    },
    /// `ISUBIU`: `it = is - (imm & 0x7FFF)` (`ps2autotests` `97469ff`,
    /// `vu/lower/integer.elf`).
    Isubiu {
        /// Destination integer register `it`.
        it: u8,
        /// Source integer register `is`.
        is: u8,
        /// 15-bit unsigned immediate.
        imm: u16,
    },
    /// `IAND`: `id = is & it`.
    Iand {
        /// Destination integer register.
        id: u8,
        /// Source integer register `is`.
        is: u8,
        /// Source integer register `it`.
        it: u8,
    },
    /// `IOR`: `id = is | it`.
    Ior {
        /// Destination integer register.
        id: u8,
        /// Source integer register `is`.
        is: u8,
        /// Source integer register `it`.
        it: u8,
    },
    /// `MOVE`: `ft = fs` (masked).
    Move {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `MR32`: rotates `fs` right by 32 bits (`{y, z, w, x}`) into `ft` (masked).
    Mr32 {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
        /// Source vector register `fs`.
        fs: u8,
    },
    /// `LQI`: loads quadword from VU data memory at `vi[is] * 16` into `ft`,
    /// then increments `vi[is]`.
    Lqi {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
        /// Address integer register `is` (post-incremented).
        is: u8,
    },
    /// `SQI`: stores `fs` (masked) to VU data memory at `vi[it] * 16`, then increments `vi[it]`.
    Sqi {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Address integer register `it` (post-incremented).
        it: u8,
    },
    /// `LQD`: decrements `vi[is]`, then loads quadword from `vi[is] * 16` into `ft`.
    Lqd {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
        /// Address integer register `is` (pre-decremented).
        is: u8,
    },
    /// `SQD`: decrements `vi[it]`, then stores `fs` (masked) to `vi[it] * 16`.
    Sqd {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Address integer register `it` (pre-decremented).
        it: u8,
    },
    /// `LQ`: loads quadword from VU data memory at `(vi[is] + offset) * 16` into `ft`.
    Lq {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
        /// Base address integer register `is`.
        is: u8,
        /// Signed quadword offset.
        offset: i16,
    },
    /// `SQ`: stores `fs` (masked) to VU data memory at `(vi[it] + offset) * 16`.
    Sq {
        /// Destination mask.
        dest: FieldMask,
        /// Source vector register `fs`.
        fs: u8,
        /// Base address integer register `it`.
        it: u8,
        /// Signed quadword offset.
        offset: i16,
    },
    /// `MTIR`: moves low 16 bits of `fs.fsf` into `vi[it]`.
    Mtir {
        /// Destination integer register `it`.
        it: u8,
        /// Source vector register `fs`.
        fs: u8,
        /// Source lane.
        fsf: Bc,
    },
    /// `MFIR`: sign-extends `vi[is]` into selected lanes of `ft`.
    Mfir {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
        /// Source integer register `is`.
        is: u8,
    },
    /// `ILWR`: loads 16-bit integer from VU data memory at `vi[is] * 16` lane `dest` into `vi[it]`.
    Ilwr {
        /// Lane selector mask (one of x/y/z/w).
        dest: FieldMask,
        /// Destination integer register `it`.
        it: u8,
        /// Address integer register `is`.
        is: u8,
    },
    /// `ISWR`: stores `vi[it]` into VU data memory at `vi[is] * 16` in lanes selected by `dest`.
    Iswr {
        /// Destination lane mask.
        dest: FieldMask,
        /// Source integer register `it`.
        it: u8,
        /// Address integer register `is`.
        is: u8,
    },
    /// `ILW`: loads 16-bit integer from `(vi[is] + offset) * 16` lane `dest` into `vi[it]`.
    Ilw {
        /// Lane selector mask (one of x/y/z/w).
        dest: FieldMask,
        /// Destination integer register `it`.
        it: u8,
        /// Base address integer register `is`.
        is: u8,
        /// Signed quadword offset.
        offset: i16,
    },
    /// `ISW`: stores `vi[it]` to `(vi[is] + offset) * 16` in lanes selected by `dest`.
    Isw {
        /// Destination lane mask.
        dest: FieldMask,
        /// Source integer register `it`.
        it: u8,
        /// Base address integer register `is`.
        is: u8,
        /// Signed quadword offset.
        offset: i16,
    },
    /// `RNEXT`: advances 23-bit LFSR `R` (`x^23 + x^5 + 1`, verified against
    /// `ps2autotests` `97469ff` `vu/lower/random.elf`) and writes `1.0 | R` to `ft`.
    Rnext {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
    },
    /// `RGET`: copies `R` into `ft`.
    Rget {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
    },
    /// `RINIT`: initializes `R` from `fs.fsf`.
    Rinit {
        /// Source vector register `fs`.
        fs: u8,
        /// Source lane.
        fsf: Bc,
    },
    /// `RXOR`: XORs `R` with `fs.fsf`.
    Rxor {
        /// Source vector register `fs`.
        fs: u8,
        /// Source lane.
        fsf: Bc,
    },
    /// `FMAND`: `vi[it] = vi[is] & mac_flags` (reads MAC flags in register read
    /// stage, seeing 4-cycle delayed values; ps2tek, "VU Registers").
    Fmand {
        /// Destination integer register `it`.
        it: u8,
        /// Source integer register `is`.
        is: u8,
    },
    /// `FMEQ`: `vi[it] = u16::from(vi[is] == mac_flags)` (4-cycle delayed MAC flags).
    Fmeq {
        /// Destination integer register `it`.
        it: u8,
        /// Source integer register `is`.
        is: u8,
    },
    /// `FMOR`: `vi[it] = vi[is] | mac_flags` (4-cycle delayed MAC flags).
    Fmor {
        /// Destination integer register `it`.
        it: u8,
        /// Source integer register `is`.
        is: u8,
    },
    /// `FCSET`: sets 24-bit CLIP flags register to `imm24`.
    Fcset {
        /// 24-bit immediate value.
        imm24: u32,
    },
    /// `FCGET`: reads low 12 bits of the 4-cycle delayed CLIP flags into `vi[it]`
    /// (`ps2autotests` `97469ff`, `vu/upper/clip.elf`).
    Fcget {
        /// Destination integer register `it`.
        it: u8,
    },
    /// `FCAND`: writes `1` to `vi01` if `(clip_flags & imm24) != 0`, else `0`.
    Fcand {
        /// 24-bit immediate mask.
        imm24: u32,
    },
    /// `FCOR`: writes `1` to `vi01` if `((clip_flags | imm24) & 0xFFFFFF) == 0xFFFFFF`, else `0`.
    Fcor {
        /// 24-bit immediate mask.
        imm24: u32,
    },
    /// `FCEQ`: writes `1` to `vi01` if `(clip_flags & 0xFFFFFF) == (imm24 & 0xFFFFFF)`, else `0`.
    Fceq {
        /// 24-bit immediate value.
        imm24: u32,
    },
    /// `FSSET`: writes sticky bits `11..6` (`0x0FC0`) of the Status flags register.
    Fsset {
        /// 12-bit immediate value (sticky bits `11..6` applied).
        imm12: u16,
    },
    /// `FSAND`: `vi[it] = status_flags & (imm12 & 0x0FFF)`.
    Fsand {
        /// Destination integer register `it`.
        it: u8,
        /// 12-bit immediate mask.
        imm12: u16,
    },
    /// `FSOR`: `vi[it] = (status_flags | imm12) & 0x0FFF` (`ps2autotests`
    /// `97469ff`, `vu/test_runner.cpp`).
    Fsor {
        /// Destination integer register `it`.
        it: u8,
        /// 12-bit immediate mask.
        imm12: u16,
    },
    /// `FSEQ`: writes `1` to `vi[it]` if `(status_flags & 0x0FFF) == (imm12 & 0x0FFF)`, else `0`.
    Fseq {
        /// Destination integer register `it`.
        it: u8,
        /// 12-bit immediate value.
        imm12: u16,
    },
    /// `XITOP`: reads VIF `ITOP` register into `vi[it]` (ps2tek, "VIF Commands").
    Xitop {
        /// Destination integer register `it`.
        it: u8,
    },
    /// `XTOP`: reads VIF1 `TOP` register into `vi[it]` (VU1 only; ps2tek, "VIF I/O Registers").
    Xtop {
        /// Destination integer register `it`.
        it: u8,
    },
    /// `XGKICK`: starts a GIF PATH1 transfer from VU1 data memory at `vi[is] * 16`
    /// (VU1 only; ps2tek, "VU Architecture", "XGKICK Pipeline").
    XgKick {
        /// Integer register holding quadword offset in VU1 data memory.
        is: u8,
    },
    /// VU1 Elementary Function Unit operation writing `P` (VU1 only; latencies
    /// from ps2tek, "EFU Pipeline").
    Efu {
        /// Which EFU operation to run.
        op: EfuOp,
        /// Source vector register `fs`.
        fs: u8,
        /// Source lane (used by scalar EFU operations).
        fsf: Bc,
    },
    /// `WAITP`: stalls until the EFU pipeline completes (VU1 only; ps2tek, "EFU Pipeline").
    WaitP,
    /// `MFP`: moves `P` into `ft` (VU1 only).
    Mfp {
        /// Destination mask.
        dest: FieldMask,
        /// Destination vector register `ft`.
        ft: u8,
    },
    /// Unconditional PC-relative branch (with 1-instruction delay slot; ps2tek,
    /// "VU Architecture"). `offset` is in 64-bit instructions from `PC + 8`.
    Branch {
        /// Signed instruction offset from delay slot address.
        offset: i16,
    },
    /// Branch and link (`vi[it] = return_pc / 8`), with 1-instruction delay slot.
    BranchAndLink {
        /// Link integer register `it`.
        it: u8,
        /// Signed instruction offset from delay slot address.
        offset: i16,
    },
    /// Branch if `vi[is] == vi[it]`, with 1-instruction delay slot.
    Ibeq {
        /// Source integer register `is`.
        is: u8,
        /// Source integer register `it`.
        it: u8,
        /// Signed instruction offset from delay slot address.
        offset: i16,
    },
    /// Branch if `vi[is] != vi[it]`, with 1-instruction delay slot.
    Ibne {
        /// Source integer register `is`.
        is: u8,
        /// Source integer register `it`.
        it: u8,
        /// Signed instruction offset from delay slot address.
        offset: i16,
    },
    /// Branch if `(vi[is] as i16) < 0`, with 1-instruction delay slot.
    Ibltz {
        /// Source integer register `is`.
        is: u8,
        /// Signed instruction offset from delay slot address.
        offset: i16,
    },
    /// Branch if `(vi[is] as i16) > 0`, with 1-instruction delay slot.
    Ibgtz {
        /// Source integer register `is`.
        is: u8,
        /// Signed instruction offset from delay slot address.
        offset: i16,
    },
    /// Branch if `(vi[is] as i16) <= 0`, with 1-instruction delay slot.
    Iblez {
        /// Source integer register `is`.
        is: u8,
        /// Signed instruction offset from delay slot address.
        offset: i16,
    },
    /// Branch if `(vi[is] as i16) >= 0`, with 1-instruction delay slot.
    Ibgez {
        /// Source integer register `is`.
        is: u8,
        /// Signed instruction offset from delay slot address.
        offset: i16,
    },
    /// Jump register to `vi[is] * 8`, with 1-instruction delay slot.
    Jr {
        /// Target address integer register `is`.
        is: u8,
    },
    /// Jump and link register (`vi[it] = return_pc / 8`, jump to `vi[is] * 8`).
    Jalr {
        /// Link integer register `it`.
        it: u8,
        /// Target address integer register `is`.
        is: u8,
    },
    /// Undecoded raw lower 32-bit word (micro-mode binary encoding not in ps2tek).
    Unknown(u32),
}

impl LowerOp {
    /// Whether this can change the program's flow.
    #[inline]
    #[must_use]
    pub const fn is_branch(self) -> bool {
        matches!(
            self,
            Self::Branch { .. }
                | Self::BranchAndLink { .. }
                | Self::Ibeq { .. }
                | Self::Ibne { .. }
                | Self::Ibltz { .. }
                | Self::Ibgtz { .. }
                | Self::Iblez { .. }
                | Self::Ibgez { .. }
                | Self::Jr { .. }
                | Self::Jalr { .. }
        )
    }

    /// Whether this is a conditional integer branch (`IBEQ`/`IBNE`/`IBLTZ`/`IBGTZ`/`IBLEZ`/`IBGEZ`).
    #[inline]
    #[must_use]
    pub const fn is_cond_branch(self) -> bool {
        matches!(
            self,
            Self::Ibeq { .. }
                | Self::Ibne { .. }
                | Self::Ibltz { .. }
                | Self::Ibgtz { .. }
                | Self::Iblez { .. }
                | Self::Ibgez { .. }
        )
    }

    /// Returns the non-zero integer register (`vi01..=vi15`) written by this
    /// instruction when that write triggers the PS2 VU 1-cycle integer-branch
    /// hazard: a conditional branch issuing on the immediately following cycle
    /// (with no intervening stall) reads the register's pre-write value (Sony EE
    /// VU User's Manual).
    ///
    /// Flag-check instructions (`FC*`, `FM*`, `FS*`) are explicitly exempt.
    #[inline]
    #[must_use]
    pub const fn vi_branch_hazard_reg(self) -> Option<u8> {
        let reg = match self {
            Self::Iadd { id, .. }
            | Self::Isub { id, .. }
            | Self::Iand { id, .. }
            | Self::Ior { id, .. } => id,
            Self::Iaddi { it, .. }
            | Self::Iaddiu { it, .. }
            | Self::Isubiu { it, .. }
            | Self::Sqi { it, .. }
            | Self::Sqd { it, .. }
            | Self::Mtir { it, .. }
            | Self::Ilw { it, .. }
            | Self::Ilwr { it, .. }
            | Self::Xitop { it }
            | Self::Xtop { it } => it,
            Self::Lqi { is, .. } | Self::Lqd { is, .. } => is,
            _ => 0,
        };
        let r = reg & 0x0F;
        if r == 0 { None } else { Some(r) }
    }
}

/// Elementary Function Unit (EFU) operations exclusive to VU1, with exact cycle
/// latencies from ps2tek (`1c91660`), "VU Pipelining" ("EFU Pipeline").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EfuOp {
    /// `EATAN`: `atan(fs.fsf)`, latency 54 cycles.
    Eatan,
    /// `EATANxy`: `atan(fs.y / fs.x)`, latency 54 cycles.
    EatanXy,
    /// `EATANxz`: `atan(fs.z / fs.x)`, latency 54 cycles.
    EatanXz,
    /// `EEXP`: `exp(-fs.fsf)`, latency 44 cycles.
    Eexp,
    /// `ELENG`: `sqrt(x^2 + y^2 + z^2)`, latency 18 cycles.
    Eleng,
    /// `ERCPR`: `1 / fs.fsf`, latency 12 cycles.
    Ercpr,
    /// `ERLENG`: `1 / sqrt(x^2 + y^2 + z^2)`, latency 24 cycles.
    Erleng,
    /// `ERSADD`: `1 / (x^2 + y^2 + z^2)`, latency 18 cycles.
    Ersadd,
    /// `ERSQRT`: `1 / sqrt(fs.fsf)`, latency 18 cycles.
    Ersqrt,
    /// `ESADD`: `x^2 + y^2 + z^2`, latency 11 cycles.
    Esadd,
    /// `ESIN`: `sin(fs.fsf)`, latency 29 cycles.
    Esin,
    /// `ESQRT`: `sqrt(fs.fsf)`, latency 12 cycles.
    Esqrt,
    /// `ESUM`: `x + y + z + w`, latency 12 cycles.
    Esum,
}

impl EfuOp {
    /// Returns the documented EFU latency in VU cycles (ps2tek, "EFU Pipeline").
    #[must_use]
    pub const fn latency(self) -> u8 {
        match self {
            Self::Eatan | Self::EatanXy | Self::EatanXz => 54,
            Self::Eexp => 44,
            Self::Eleng | Self::Ersadd | Self::Ersqrt => 18,
            Self::Ercpr | Self::Esqrt | Self::Esum => 12,
            Self::Erleng => 24,
            Self::Esadd => 11,
            Self::Esin => 29,
        }
    }
}

/// Decoded EE COP2 instruction for VU0 macro mode
/// (ps2tek, "EE Instruction Decoding", COP2 / BC2 / Special1 / Special2 tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cop2Instr {
    /// `QMFC2`: move 128-bit vector register `rd` (`vf`) to EE GPR `rt`.
    Qmfc2 {
        /// EE GPR `rt` (bits 20..16).
        rt: u8,
        /// VU0 `vf` register `rd` (bits 15..11).
        rd: u8,
        /// Interlock bit (bit 0; exact bit position not stated in ps2tek,
        /// "Upper Instructions" mentions `QMTC2.I`/`CTC2.I` interlock).
        interlock: bool,
    },
    /// `CFC2`: move VU0 control/integer register `rd` to EE GPR `rt`.
    Cfc2 {
        /// EE GPR `rt` (bits 20..16).
        rt: u8,
        /// VU0 control register index `rd` (bits 15..11).
        rd: u8,
        /// Interlock bit.
        interlock: bool,
    },
    /// `QMTC2`: move 128-bit EE GPR `rt` to VU0 `vf` register `rd`.
    Qmtc2 {
        /// EE GPR `rt` (bits 20..16).
        rt: u8,
        /// VU0 `vf` register `rd` (bits 15..11).
        rd: u8,
        /// Interlock bit.
        interlock: bool,
    },
    /// `CTC2`: move EE GPR `rt` to VU0 control/integer register `rd`.
    Ctc2 {
        /// EE GPR `rt` (bits 20..16).
        rt: u8,
        /// VU0 control register index `rd` (bits 15..11).
        rd: u8,
        /// Interlock bit.
        interlock: bool,
    },
    /// `BC2F` / `BC2T` / `BC2FL` / `BC2TL` (ps2tek, "BC2" table).
    Branch {
        /// `true` for `BC2T`/`BC2TL`, `false` for `BC2F`/`BC2FL`.
        on_true: bool,
        /// `true` for branch-likely (`BC2FL`/`BC2TL`).
        likely: bool,
        /// Signed 16-bit branch offset (MIPS standard bits 15..0).
        offset: i16,
    },
    /// `VCALLMS`: start VU0 microprogram (Special1 function `0x38`).
    ///
    /// Exact immediate bit slice inside bits `20..6` is not stated in ps2tek
    /// (`1c91660`); `ps2autotests` `vu/` would settle it.
    CallMs {
        /// Raw 15-bit immediate field from bits `20..6`.
        imm15: u16,
    },
    /// `VCALLMSR`: start VU0 microprogram from `CMSAR0` (Special1 function `0x39`).
    CallMsr,
    /// VU0 macro-mode upper instruction (Special1 / Special2).
    Upper(UpperOp),
    /// VU0 macro-mode lower instruction (Special1 / Special2).
    Lower(LowerOp),
    /// Reserved or unrecognized COP2 encoding.
    Reserved(u32),
}

/// Decodes an EE 32-bit COP2 instruction word (`opcode == 0x12`) using ps2tek's
/// `COP2`, `BC2`, `COP2 Special1`, and `COP2 Special2` tables.
#[inline(always)]
#[must_use]
pub fn decode_cop2(word: u32) -> Cop2Instr {
    let opcode = (word >> 26) & 0x3F;
    if opcode != 0x12 {
        return Cop2Instr::Reserved(word);
    }
    let fmt = ((word >> 21) & 0x1F) as u8;
    let rt = ((word >> 16) & 0x1F) as u8;
    let rd = ((word >> 11) & 0x1F) as u8;
    let interlock = (word & 1) != 0;

    match fmt {
        0x01 => Cop2Instr::Qmfc2 { rt, rd, interlock },
        0x02 => Cop2Instr::Cfc2 { rt, rd, interlock },
        0x05 => Cop2Instr::Qmtc2 { rt, rd, interlock },
        0x06 => Cop2Instr::Ctc2 { rt, rd, interlock },
        0x08 => {
            let offset = (word & 0xFFFF) as i16;
            match rt {
                0x00 => Cop2Instr::Branch { on_true: false, likely: false, offset },
                0x01 => Cop2Instr::Branch { on_true: true, likely: false, offset },
                0x02 => Cop2Instr::Branch { on_true: false, likely: true, offset },
                0x03 => Cop2Instr::Branch { on_true: true, likely: true, offset },
                _ => Cop2Instr::Reserved(word),
            }
        }
        0x10..=0x1F => decode_special1(word),
        _ => Cop2Instr::Reserved(word),
    }
}

/// Decodes a VU micro-mode 32-bit upper instruction word into its control bits
/// (`bits 31..27`) and its [`UpperOp`] (using the Special1/Special2 function
/// table from ps2tek, "EE Instruction Decoding").
#[must_use]
pub fn decode_upper(word: u32) -> (UpperCtrl, Option<UpperOp>) {
    let ctrl = UpperCtrl::from_word(word);
    match decode_special1(word) {
        Cop2Instr::Upper(op) => (ctrl, Some(op)),
        _ => (ctrl, None),
    }
}

/// Decodes a VU micro-mode 32-bit lower instruction word.
///
/// When `bits 31..25 == 0x40` (`bit 31 = 1`), bits `24..0` share the
/// `COP2 Special1` and `COP2 Special2` tables from ps2tek (`1c91660`,
/// "EE Instruction Decoding") plus the VU micro-mode/VU1 Special2 extensions
/// (`MFP`, `XTOP`, `XITOP`, `XGKICK`, `WAITP`, and the 13 EFU ops).
///
/// When `bits 31..25 != 0x40`, bits `31..25` select offset loads/stores
/// (`LQ`, `SQ`, `ILW`, `ISW`), unsigned integer immediate ALU (`IADDIU`,
/// `ISUBIU`), flag instructions (`FC*`, `FS*`, `FM*`), and branches/jumps
/// (`B`, `BAL`, `JR`, `JALR`, `IB*`), verified against `ps2autotests`
/// (`97469ff`) `tests/vu/assemble/{types.h,encoding.h,ops.cpp}`.
#[must_use]
pub fn decode_lower(word: u32) -> LowerOp {
    let op7 = ((word >> 25) & 0x7F) as u8;
    if op7 == 0x40 {
        return match decode_special1(word) {
            Cop2Instr::Lower(op) => op,
            Cop2Instr::Upper(UpperOp::Nop) => LowerOp::Nop,
            _ => decode_micro_special2(word),
        };
    }

    let dest = FieldMask::new(((word >> 21) & 0x0F) as u8);
    let ft = ((word >> 16) & 0x1F) as u8;
    let fs = ((word >> 11) & 0x1F) as u8;
    let it = ft & 0x0F;
    let is = fs & 0x0F;
    // Signed 11-bit offset in bits 10..0 (`SIMM11`).
    let simm11 = (((word & 0x07FF) as i16) << 5) >> 5;
    // Split 15-bit immediate: low 11 bits in 10..0, high 4 bits in 24..21 (`IMM15`).
    let imm15 = ((word & 0x07FF) | ((word >> 10) & 0x7800)) as u16;
    let imm12 = imm15 & 0x0FFF;
    let imm24 = word & 0x00FF_FFFF;

    match op7 {
        0x00 => LowerOp::Lq { dest, ft, is, offset: simm11 },
        0x01 => LowerOp::Sq { dest, fs, it, offset: simm11 },
        0x04 => LowerOp::Ilw { dest, it, is, offset: simm11 },
        0x05 => LowerOp::Isw { dest, it, is, offset: simm11 },
        0x08 => LowerOp::Iaddiu { it, is, imm: imm15 },
        0x09 => LowerOp::Isubiu { it, is, imm: imm15 },
        0x10 => LowerOp::Fceq { imm24 },
        0x11 => LowerOp::Fcset { imm24 },
        0x12 => LowerOp::Fcand { imm24 },
        0x13 => LowerOp::Fcor { imm24 },
        0x14 => LowerOp::Fseq { it, imm12 },
        0x15 => LowerOp::Fsset { imm12 },
        0x16 => LowerOp::Fsand { it, imm12 },
        0x17 => LowerOp::Fsor { it, imm12 },
        0x18 => LowerOp::Fmeq { it, is },
        0x1A => LowerOp::Fmand { it, is },
        0x1B => LowerOp::Fmor { it, is },
        0x1C => LowerOp::Fcget { it },
        0x20 => LowerOp::Branch { offset: simm11 },
        0x21 => LowerOp::BranchAndLink { it, offset: simm11 },
        0x24 => LowerOp::Jr { is },
        0x25 => LowerOp::Jalr { it, is },
        0x28 => LowerOp::Ibeq { is, it, offset: simm11 },
        0x29 => LowerOp::Ibne { is, it, offset: simm11 },
        0x2C => LowerOp::Ibltz { is, offset: simm11 },
        0x2D => LowerOp::Ibgtz { is, offset: simm11 },
        0x2E => LowerOp::Iblez { is, offset: simm11 },
        0x2F => LowerOp::Ibgez { is, offset: simm11 },
        _ => LowerOp::Unknown(word),
    }
}

/// Decodes VU micro-mode/VU1 Special2 lower extensions (`bits 31..25 == 0x40`,
/// `func = 0x3C..=0x3F`) that are not part of EE COP2 macro mode.
///
/// Verified against `ps2autotests` (`97469ff`) `tests/vu/assemble/ops.cpp`.
fn decode_micro_special2(word: u32) -> LowerOp {
    let func = (word & 0x3F) as u8;
    if func < 0x3C {
        return LowerOp::Unknown(word);
    }
    let dest = FieldMask::new(((word >> 21) & 0x0F) as u8);
    let ft = ((word >> 16) & 0x1F) as u8;
    let fs = ((word >> 11) & 0x1F) as u8;
    let flo = (word & 0x03) as u8;
    let fhi = ((word >> 6) & 0x1F) as u8;
    let op = flo | (fhi << 2);
    let fsf = Bc::from_bits(((word >> 21) & 0x03) as u8);

    match op {
        0x64 => LowerOp::Mfp { dest, ft },
        0x68 => LowerOp::Xtop { it: ft & 0x0F },
        0x69 => LowerOp::Xitop { it: ft & 0x0F },
        0x6C => LowerOp::XgKick { is: fs & 0x0F },
        0x70 => LowerOp::Efu { op: EfuOp::Esadd, fs, fsf: Bc::X },
        0x71 => LowerOp::Efu { op: EfuOp::Ersadd, fs, fsf: Bc::X },
        0x72 => LowerOp::Efu { op: EfuOp::Eleng, fs, fsf: Bc::X },
        0x73 => LowerOp::Efu { op: EfuOp::Erleng, fs, fsf: Bc::X },
        0x74 => LowerOp::Efu { op: EfuOp::EatanXy, fs, fsf: Bc::X },
        0x75 => LowerOp::Efu { op: EfuOp::EatanXz, fs, fsf: Bc::X },
        0x76 => LowerOp::Efu { op: EfuOp::Esum, fs, fsf: Bc::X },
        0x78 => LowerOp::Efu { op: EfuOp::Esqrt, fs, fsf },
        0x79 => LowerOp::Efu { op: EfuOp::Ersqrt, fs, fsf },
        0x7A => LowerOp::Efu { op: EfuOp::Ercpr, fs, fsf },
        0x7B => LowerOp::WaitP,
        0x7C => LowerOp::Efu { op: EfuOp::Esin, fs, fsf },
        0x7D => LowerOp::Efu { op: EfuOp::Eatan, fs, fsf },
        0x7E => LowerOp::Efu { op: EfuOp::Eexp, fs, fsf },
        _ => LowerOp::Unknown(word),
    }
}

/// Decodes COP2 Special1 (`fmt = 1xxxx`) and Special2 (`func = 0x3C..=0x3F`).
///
/// Field extraction:
/// - `dest`: bits `24..21` (`24=x..21=w`, confirmed by `ps2autotests`
///   `97469ff` `vu/assemble/{types.h,encoding.h}`).
/// - `ft = bits 20..16`, `fs = bits 15..11`, `fd = bits 10..6` (MIPS III/IV
///   standard COP2 `rt`/`rd`/`sa` positions).
/// - `func = bits 5..0`; for Special2 (`func >= 0x3C`), `opcode = flo | (fhi << 2)`
///   where `flo = bits 1..0` and `fhi = bits 10..6` (ps2tek, "COP2 Special2").
#[inline(always)]
fn decode_special1(word: u32) -> Cop2Instr {
    let dest = FieldMask::new(((word >> 21) & 0x0F) as u8);
    let ft = ((word >> 16) & 0x1F) as u8;
    let fs = ((word >> 11) & 0x1F) as u8;
    let fd = ((word >> 6) & 0x1F) as u8;
    let func = (word & 0x3F) as u8;

    match func {
        0x00..=0x03 => {
            Cop2Instr::Upper(UpperOp::AddBc { dest, fd, fs, ft, bc: Bc::from_bits(func) })
        }
        0x04..=0x07 => {
            Cop2Instr::Upper(UpperOp::SubBc { dest, fd, fs, ft, bc: Bc::from_bits(func) })
        }
        0x08..=0x0B => {
            Cop2Instr::Upper(UpperOp::MaddBc { dest, fd, fs, ft, bc: Bc::from_bits(func) })
        }
        0x0C..=0x0F => {
            Cop2Instr::Upper(UpperOp::MsubBc { dest, fd, fs, ft, bc: Bc::from_bits(func) })
        }
        0x10..=0x13 => {
            Cop2Instr::Upper(UpperOp::MaxBc { dest, fd, fs, ft, bc: Bc::from_bits(func) })
        }
        0x14..=0x17 => {
            Cop2Instr::Upper(UpperOp::MiniBc { dest, fd, fs, ft, bc: Bc::from_bits(func) })
        }
        0x18..=0x1B => {
            Cop2Instr::Upper(UpperOp::MulBc { dest, fd, fs, ft, bc: Bc::from_bits(func) })
        }
        0x1C => Cop2Instr::Upper(UpperOp::MulQ { dest, fd, fs }),
        0x1D => Cop2Instr::Upper(UpperOp::MaxI { dest, fd, fs }),
        0x1E => Cop2Instr::Upper(UpperOp::MulI { dest, fd, fs }),
        0x1F => Cop2Instr::Upper(UpperOp::MiniI { dest, fd, fs }),
        0x20 => Cop2Instr::Upper(UpperOp::AddQ { dest, fd, fs }),
        0x21 => Cop2Instr::Upper(UpperOp::MaddQ { dest, fd, fs }),
        0x22 => Cop2Instr::Upper(UpperOp::AddI { dest, fd, fs }),
        0x23 => Cop2Instr::Upper(UpperOp::MaddI { dest, fd, fs }),
        0x24 => Cop2Instr::Upper(UpperOp::SubQ { dest, fd, fs }),
        0x25 => Cop2Instr::Upper(UpperOp::MsubQ { dest, fd, fs }),
        0x26 => Cop2Instr::Upper(UpperOp::SubI { dest, fd, fs }),
        0x27 => Cop2Instr::Upper(UpperOp::MsubI { dest, fd, fs }),
        0x28 => Cop2Instr::Upper(UpperOp::Add { dest, fd, fs, ft }),
        0x29 => Cop2Instr::Upper(UpperOp::Madd { dest, fd, fs, ft }),
        0x2A => Cop2Instr::Upper(UpperOp::Mul { dest, fd, fs, ft }),
        0x2B => Cop2Instr::Upper(UpperOp::Max { dest, fd, fs, ft }),
        0x2C => Cop2Instr::Upper(UpperOp::Sub { dest, fd, fs, ft }),
        0x2D => Cop2Instr::Upper(UpperOp::Msub { dest, fd, fs, ft }),
        0x2E => Cop2Instr::Upper(UpperOp::Opmsub { fd, fs, ft }),
        0x2F => Cop2Instr::Upper(UpperOp::Mini { dest, fd, fs, ft }),
        0x30 => Cop2Instr::Lower(LowerOp::Iadd { id: fd & 0x0F, is: fs & 0x0F, it: ft & 0x0F }),
        0x31 => Cop2Instr::Lower(LowerOp::Isub { id: fd & 0x0F, is: fs & 0x0F, it: ft & 0x0F }),
        0x32 => {
            // Sign-extend 5-bit immediate in bits 10..6 (confirmed by
            // `ps2autotests` `97469ff` `cpu/vu0_macro/integer.elf`).
            let imm = ((fd as i8) << 3 >> 3) as i16;
            Cop2Instr::Lower(LowerOp::Iaddi { it: ft & 0x0F, is: fs & 0x0F, imm })
        }
        0x34 => Cop2Instr::Lower(LowerOp::Iand { id: fd & 0x0F, is: fs & 0x0F, it: ft & 0x0F }),
        0x35 => Cop2Instr::Lower(LowerOp::Ior { id: fd & 0x0F, is: fs & 0x0F, it: ft & 0x0F }),
        0x38 => Cop2Instr::CallMs { imm15: ((word >> 6) & 0x7FFF) as u16 },
        0x39 => Cop2Instr::CallMsr,
        0x3C..=0x3F => decode_special2(word, dest, ft, fs),
        _ => Cop2Instr::Reserved(word),
    }
}

/// Decodes COP2 Special2 (`opcode = flo | (fhi << 2)` per ps2tek, "COP2 Special2").
#[inline(always)]
fn decode_special2(word: u32, dest: FieldMask, ft: u8, fs: u8) -> Cop2Instr {
    let flo = (word & 0x03) as u8;
    let fhi = ((word >> 6) & 0x1F) as u8;
    let op = flo | (fhi << 2);
    // Component selectors `fsf` (bits 22..21) and `ftf` (bits 24..23),
    // confirmed by `ps2autotests` (`97469ff`) `vu/assemble/encoding.h`.
    let fsf = Bc::from_bits(((word >> 21) & 0x03) as u8);
    let ftf = Bc::from_bits(((word >> 23) & 0x03) as u8);

    match op {
        0x00..=0x03 => Cop2Instr::Upper(UpperOp::AddaBc { dest, fs, ft, bc: Bc::from_bits(op) }),
        0x04..=0x07 => Cop2Instr::Upper(UpperOp::SubaBc { dest, fs, ft, bc: Bc::from_bits(op) }),
        0x08..=0x0B => Cop2Instr::Upper(UpperOp::MaddaBc { dest, fs, ft, bc: Bc::from_bits(op) }),
        0x0C..=0x0F => Cop2Instr::Upper(UpperOp::MsubaBc { dest, fs, ft, bc: Bc::from_bits(op) }),
        0x10 => Cop2Instr::Upper(UpperOp::Itof { dest, ft, fs, frac_bits: 0 }),
        0x11 => Cop2Instr::Upper(UpperOp::Itof { dest, ft, fs, frac_bits: 4 }),
        0x12 => Cop2Instr::Upper(UpperOp::Itof { dest, ft, fs, frac_bits: 12 }),
        0x13 => Cop2Instr::Upper(UpperOp::Itof { dest, ft, fs, frac_bits: 15 }),
        0x14 => Cop2Instr::Upper(UpperOp::Ftoi { dest, ft, fs, frac_bits: 0 }),
        0x15 => Cop2Instr::Upper(UpperOp::Ftoi { dest, ft, fs, frac_bits: 4 }),
        0x16 => Cop2Instr::Upper(UpperOp::Ftoi { dest, ft, fs, frac_bits: 12 }),
        0x17 => Cop2Instr::Upper(UpperOp::Ftoi { dest, ft, fs, frac_bits: 15 }),
        0x18..=0x1B => Cop2Instr::Upper(UpperOp::MulaBc { dest, fs, ft, bc: Bc::from_bits(op) }),
        0x1C => Cop2Instr::Upper(UpperOp::MulaQ { dest, fs }),
        0x1D => Cop2Instr::Upper(UpperOp::Abs { dest, ft, fs }),
        0x1E => Cop2Instr::Upper(UpperOp::MulaI { dest, fs }),
        0x1F => Cop2Instr::Upper(UpperOp::Clip { fs, ft }),
        0x20 => Cop2Instr::Upper(UpperOp::AddaQ { dest, fs }),
        0x21 => Cop2Instr::Upper(UpperOp::MaddaQ { dest, fs }),
        0x22 => Cop2Instr::Upper(UpperOp::AddaI { dest, fs }),
        0x23 => Cop2Instr::Upper(UpperOp::MaddaI { dest, fs }),
        0x24 => Cop2Instr::Upper(UpperOp::SubaQ { dest, fs }),
        0x25 => Cop2Instr::Upper(UpperOp::MsubaQ { dest, fs }),
        0x26 => Cop2Instr::Upper(UpperOp::SubaI { dest, fs }),
        0x27 => Cop2Instr::Upper(UpperOp::MsubaI { dest, fs }),
        0x28 => Cop2Instr::Upper(UpperOp::Adda { dest, fs, ft }),
        0x29 => Cop2Instr::Upper(UpperOp::Madda { dest, fs, ft }),
        0x2A => Cop2Instr::Upper(UpperOp::Mula { dest, fs, ft }),
        0x2C => Cop2Instr::Upper(UpperOp::Suba { dest, fs, ft }),
        0x2D => Cop2Instr::Upper(UpperOp::Msuba { dest, fs, ft }),
        0x2E => Cop2Instr::Upper(UpperOp::Opmula { fs, ft }),
        0x2F => Cop2Instr::Upper(UpperOp::Nop),
        0x30 => Cop2Instr::Lower(LowerOp::Move { dest, ft, fs }),
        0x31 => Cop2Instr::Lower(LowerOp::Mr32 { dest, ft, fs }),
        0x34 => Cop2Instr::Lower(LowerOp::Lqi { dest, ft, is: fs & 0x0F }),
        0x35 => Cop2Instr::Lower(LowerOp::Sqi { dest, fs, it: ft & 0x0F }),
        0x36 => Cop2Instr::Lower(LowerOp::Lqd { dest, ft, is: fs & 0x0F }),
        0x37 => Cop2Instr::Lower(LowerOp::Sqd { dest, fs, it: ft & 0x0F }),
        0x38 => Cop2Instr::Lower(LowerOp::Div { fs, fsf, ft, ftf }),
        0x39 => Cop2Instr::Lower(LowerOp::Sqrt { ft, ftf }),
        0x3A => Cop2Instr::Lower(LowerOp::Rsqrt { fs, fsf, ft, ftf }),
        0x3B => Cop2Instr::Lower(LowerOp::WaitQ),
        0x3C => Cop2Instr::Lower(LowerOp::Mtir { it: ft & 0x0F, fs, fsf }),
        0x3D => Cop2Instr::Lower(LowerOp::Mfir { dest, ft, is: fs & 0x0F }),
        0x3E => Cop2Instr::Lower(LowerOp::Ilwr { dest, it: ft & 0x0F, is: fs & 0x0F }),
        0x3F => Cop2Instr::Lower(LowerOp::Iswr { dest, it: ft & 0x0F, is: fs & 0x0F }),
        0x40 => Cop2Instr::Lower(LowerOp::Rnext { dest, ft }),
        0x41 => Cop2Instr::Lower(LowerOp::Rget { dest, ft }),
        0x42 => Cop2Instr::Lower(LowerOp::Rinit { fs, fsf }),
        0x43 => Cop2Instr::Lower(LowerOp::Rxor { fs, fsf }),
        _ => Cop2Instr::Reserved(word),
    }
}
