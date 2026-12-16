//! R5900 instruction bitfield helpers and opcode tables.
//!
//! Opcode layouts match ps2tek ("EE Instruction Decoding") and the MIPS IV
//! Instruction Set (Revision 3.2, Appendix A and Appendix B).

/// A raw 32-bit R5900 instruction word with field accessors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word(pub u32);

impl Word {
    /// Primary 6-bit opcode (bits 31..26).
    #[inline]
    #[must_use]
    pub const fn op(self) -> u8 {
        (self.0 >> 26) as u8
    }

    /// `rs` / `base` / `fmt` register field (bits 25..21).
    #[inline]
    #[must_use]
    pub const fn rs(self) -> usize {
        ((self.0 >> 21) & 0x1F) as usize
    }

    /// `rt` / `ft` / `REGIMM` sub-opcode field (bits 20..16).
    #[inline]
    #[must_use]
    pub const fn rt(self) -> usize {
        ((self.0 >> 16) & 0x1F) as usize
    }

    /// `rd` / `fs` register field (bits 15..11).
    #[inline]
    #[must_use]
    pub const fn rd(self) -> usize {
        ((self.0 >> 11) & 0x1F) as usize
    }

    /// `sa` / `fd` / MMI0..3 sub-function field (bits 10..6).
    #[inline]
    #[must_use]
    pub const fn sa(self) -> u8 {
        ((self.0 >> 6) & 0x1F) as u8
    }

    /// Secondary 6-bit function field (bits 5..0).
    #[inline]
    #[must_use]
    pub const fn funct(self) -> u8 {
        (self.0 & 0x3F) as u8
    }

    /// Unsigned 16-bit immediate (bits 15..0).
    #[inline]
    #[must_use]
    pub const fn imm(self) -> u16 {
        self.0 as u16
    }

    /// Sign-extended 16-bit immediate as `i32`.
    #[inline]
    #[must_use]
    pub const fn simm(self) -> i32 {
        (self.0 as i16) as i32
    }

    /// Sign-extended 16-bit immediate as `i64`.
    #[inline]
    #[must_use]
    pub const fn simm64(self) -> i64 {
        (self.0 as i16) as i64
    }

    /// 26-bit jump target index (bits 25..0).
    #[inline]
    #[must_use]
    pub const fn target(self) -> u32 {
        self.0 & 0x03FF_FFFF
    }
}

/// Primary opcodes (bits 31..26), from ps2tek ("EE Instruction Decoding",
/// Normal instructions).
pub mod op {
    /// `SPECIAL` table.
    pub const SPECIAL: u8 = 0x00;
    /// `REGIMM` table.
    pub const REGIMM: u8 = 0x01;
    /// `J`.
    pub const J: u8 = 0x02;
    /// `JAL`.
    pub const JAL: u8 = 0x03;
    /// `BEQ`.
    pub const BEQ: u8 = 0x04;
    /// `BNE`.
    pub const BNE: u8 = 0x05;
    /// `BLEZ`.
    pub const BLEZ: u8 = 0x06;
    /// `BGTZ`.
    pub const BGTZ: u8 = 0x07;
    /// `ADDI`.
    pub const ADDI: u8 = 0x08;
    /// `ADDIU`.
    pub const ADDIU: u8 = 0x09;
    /// `SLTI`.
    pub const SLTI: u8 = 0x0A;
    /// `SLTIU`.
    pub const SLTIU: u8 = 0x0B;
    /// `ANDI`.
    pub const ANDI: u8 = 0x0C;
    /// `ORI`.
    pub const ORI: u8 = 0x0D;
    /// `XORI`.
    pub const XORI: u8 = 0x0E;
    /// `LUI`.
    pub const LUI: u8 = 0x0F;
    /// `COP0`.
    pub const COP0: u8 = 0x10;
    /// `COP1`.
    pub const COP1: u8 = 0x11;
    /// `COP2` (VU0 macro mode).
    pub const COP2: u8 = 0x12;
    /// `BEQL`.
    pub const BEQL: u8 = 0x14;
    /// `BNEL`.
    pub const BNEL: u8 = 0x15;
    /// `BLEZL`.
    pub const BLEZL: u8 = 0x16;
    /// `BGTZL`.
    pub const BGTZL: u8 = 0x17;
    /// `DADDI`.
    pub const DADDI: u8 = 0x18;
    /// `DADDIU`.
    pub const DADDIU: u8 = 0x19;
    /// `LDL`.
    pub const LDL: u8 = 0x1A;
    /// `LDR`.
    pub const LDR: u8 = 0x1B;
    /// `MMI` table.
    pub const MMI: u8 = 0x1C;
    /// `LQ` (128-bit quadword load).
    pub const LQ: u8 = 0x1E;
    /// `SQ` (128-bit quadword store).
    pub const SQ: u8 = 0x1F;
    /// `LB`.
    pub const LB: u8 = 0x20;
    /// `LH`.
    pub const LH: u8 = 0x21;
    /// `LWL`.
    pub const LWL: u8 = 0x22;
    /// `LW`.
    pub const LW: u8 = 0x23;
    /// `LBU`.
    pub const LBU: u8 = 0x24;
    /// `LHU`.
    pub const LHU: u8 = 0x25;
    /// `LWR`.
    pub const LWR: u8 = 0x26;
    /// `LWU`.
    pub const LWU: u8 = 0x27;
    /// `SB`.
    pub const SB: u8 = 0x28;
    /// `SH`.
    pub const SH: u8 = 0x29;
    /// `SWL`.
    pub const SWL: u8 = 0x2A;
    /// `SW`.
    pub const SW: u8 = 0x2B;
    /// `SDL`.
    pub const SDL: u8 = 0x2C;
    /// `SDR`.
    pub const SDR: u8 = 0x2D;
    /// `SWR`.
    pub const SWR: u8 = 0x2E;
    /// `CACHE`.
    pub const CACHE: u8 = 0x2F;
    /// `LWC1`.
    pub const LWC1: u8 = 0x31;
    /// `PREF`.
    pub const PREF: u8 = 0x33;
    /// `LQC2`.
    pub const LQC2: u8 = 0x36;
    /// `LD`.
    pub const LD: u8 = 0x37;
    /// `SWC1`.
    pub const SWC1: u8 = 0x39;
    /// `SQC2`.
    pub const SQC2: u8 = 0x3E;
    /// `SD`.
    pub const SD: u8 = 0x3F;
}

/// `SPECIAL` function codes (bits 5..0), from ps2tek ("EE Instruction Decoding").
pub mod special {
    /// `SLL`.
    pub const SLL: u8 = 0x00;
    /// `SRL`.
    pub const SRL: u8 = 0x02;
    /// `SRA`.
    pub const SRA: u8 = 0x03;
    /// `SLLV`.
    pub const SLLV: u8 = 0x04;
    /// `SRLV`.
    pub const SRLV: u8 = 0x06;
    /// `SRAV`.
    pub const SRAV: u8 = 0x07;
    /// `JR`.
    pub const JR: u8 = 0x08;
    /// `JALR`.
    pub const JALR: u8 = 0x09;
    /// `MOVZ`.
    pub const MOVZ: u8 = 0x0A;
    /// `MOVN`.
    pub const MOVN: u8 = 0x0B;
    /// `SYSCALL`.
    pub const SYSCALL: u8 = 0x0C;
    /// `BREAK`.
    pub const BREAK: u8 = 0x0D;
    /// `SYNC`.
    pub const SYNC: u8 = 0x0F;
    /// `MFHI`.
    pub const MFHI: u8 = 0x10;
    /// `MTHI`.
    pub const MTHI: u8 = 0x11;
    /// `MFLO`.
    pub const MFLO: u8 = 0x12;
    /// `MTLO`.
    pub const MTLO: u8 = 0x13;
    /// `DSLLV`.
    pub const DSLLV: u8 = 0x14;
    /// `DSRLV`.
    pub const DSRLV: u8 = 0x16;
    /// `DSRAV`.
    pub const DSRAV: u8 = 0x17;
    /// `MULT`.
    pub const MULT: u8 = 0x18;
    /// `MULTU`.
    pub const MULTU: u8 = 0x19;
    /// `DIV`.
    pub const DIV: u8 = 0x1A;
    /// `DIVU`.
    pub const DIVU: u8 = 0x1B;
    /// `ADD`.
    pub const ADD: u8 = 0x20;
    /// `ADDU`.
    pub const ADDU: u8 = 0x21;
    /// `SUB`.
    pub const SUB: u8 = 0x22;
    /// `SUBU`.
    pub const SUBU: u8 = 0x23;
    /// `AND`.
    pub const AND: u8 = 0x24;
    /// `OR`.
    pub const OR: u8 = 0x25;
    /// `XOR`.
    pub const XOR: u8 = 0x26;
    /// `NOR`.
    pub const NOR: u8 = 0x27;
    /// `MFSA` (R5900 shift amount read).
    pub const MFSA: u8 = 0x28;
    /// `MTSA` (R5900 shift amount write).
    pub const MTSA: u8 = 0x29;
    /// `SLT`.
    pub const SLT: u8 = 0x2A;
    /// `SLTU`.
    pub const SLTU: u8 = 0x2B;
    /// `DADD`.
    pub const DADD: u8 = 0x2C;
    /// `DADDU`.
    pub const DADDU: u8 = 0x2D;
    /// `DSUB`.
    pub const DSUB: u8 = 0x2E;
    /// `DSUBU`.
    pub const DSUBU: u8 = 0x2F;
    /// `TGE`.
    pub const TGE: u8 = 0x30;
    /// `TGEU`.
    pub const TGEU: u8 = 0x31;
    /// `TLT`.
    pub const TLT: u8 = 0x32;
    /// `TLTU`.
    pub const TLTU: u8 = 0x33;
    /// `TEQ`.
    pub const TEQ: u8 = 0x34;
    /// `TNE`.
    pub const TNE: u8 = 0x36;
    /// `DSLL`.
    pub const DSLL: u8 = 0x38;
    /// `DSRL`.
    pub const DSRL: u8 = 0x3A;
    /// `DSRA`.
    pub const DSRA: u8 = 0x3B;
    /// `DSLL32`.
    pub const DSLL32: u8 = 0x3C;
    /// `DSRL32`.
    pub const DSRL32: u8 = 0x3E;
    /// `DSRA32`.
    pub const DSRA32: u8 = 0x3F;
}

/// `REGIMM` `rt` sub-opcodes (bits 20..16), from ps2tek ("EE Instruction Decoding").
pub mod regimm {
    /// `BLTZ`.
    pub const BLTZ: usize = 0x00;
    /// `BGEZ`.
    pub const BGEZ: usize = 0x01;
    /// `BLTZL`.
    pub const BLTZL: usize = 0x02;
    /// `BGEZL`.
    pub const BGEZL: usize = 0x03;
    /// `TGEI`.
    pub const TGEI: usize = 0x08;
    /// `TGEIU`.
    pub const TGEIU: usize = 0x09;
    /// `TLTI`.
    pub const TLTI: usize = 0x0A;
    /// `TLTIU`.
    pub const TLTIU: usize = 0x0B;
    /// `TEQI`.
    pub const TEQI: usize = 0x0C;
    /// `TNEI`.
    pub const TNEI: usize = 0x0E;
    /// `BLTZAL`.
    pub const BLTZAL: usize = 0x10;
    /// `BGEZAL`.
    pub const BGEZAL: usize = 0x11;
    /// `BLTZALL`.
    pub const BLTZALL: usize = 0x12;
    /// `BGEZALL`.
    pub const BGEZALL: usize = 0x13;
    /// `MTSAB` (R5900 shift amount from byte offset).
    pub const MTSAB: usize = 0x18;
    /// `MTSAH` (R5900 shift amount from halfword offset).
    pub const MTSAH: usize = 0x19;
}

/// `MMI` primary function codes (`op == 0x1C`, bits 5..0), from ps2tek ("EE
/// Instruction Decoding", MMI table).
pub mod mmi_fn {
    /// `MADD`.
    pub const MADD: u8 = 0x00;
    /// `MADDU`.
    pub const MADDU: u8 = 0x01;
    /// `PLZCW`.
    pub const PLZCW: u8 = 0x04;
    /// `MMI0` sub-table (dispatched on `sa`).
    pub const MMI0: u8 = 0x08;
    /// `MMI2` sub-table (dispatched on `sa`).
    pub const MMI2: u8 = 0x09;
    /// `MFHI1`.
    pub const MFHI1: u8 = 0x10;
    /// `MTHI1`.
    pub const MTHI1: u8 = 0x11;
    /// `MFLO1`.
    pub const MFLO1: u8 = 0x12;
    /// `MTLO1`.
    pub const MTLO1: u8 = 0x13;
    /// `MULT1`.
    pub const MULT1: u8 = 0x18;
    /// `MULTU1`.
    pub const MULTU1: u8 = 0x19;
    /// `DIV1`.
    pub const DIV1: u8 = 0x1A;
    /// `DIVU1`.
    pub const DIVU1: u8 = 0x1B;
    /// `MADD1`.
    pub const MADD1: u8 = 0x20;
    /// `MADDU1`.
    pub const MADDU1: u8 = 0x21;
    /// `MMI1` sub-table (dispatched on `sa`).
    pub const MMI1: u8 = 0x28;
    /// `MMI3` sub-table (dispatched on `sa`).
    pub const MMI3: u8 = 0x29;
    /// `PMFHL`.
    pub const PMFHL: u8 = 0x30;
    /// `PMTHL`.
    pub const PMTHL: u8 = 0x31;
    /// `PSLLH`.
    pub const PSLLH: u8 = 0x34;
    /// `PSRLH`.
    pub const PSRLH: u8 = 0x36;
    /// `PSRAH`.
    pub const PSRAH: u8 = 0x37;
    /// `PSLLW`.
    pub const PSLLW: u8 = 0x3C;
    /// `PSRLW`.
    pub const PSRLW: u8 = 0x3E;
    /// `PSRAW`.
    pub const PSRAW: u8 = 0x3F;
}

/// Decoded mnemonic for an instruction in the `MMI` / `MMI0`..`MMI3` tables
/// (ps2tek, "EE Instruction Decoding").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmiOp {
    // MMI primary
    /// `MADD`.
    Madd,
    /// `MADDU`.
    Maddu,
    /// `PLZCW`.
    Plzcw,
    /// `MFHI1`.
    Mfhi1,
    /// `MTHI1`.
    Mthi1,
    /// `MFLO1`.
    Mflo1,
    /// `MTLO1`.
    Mtlo1,
    /// `MULT1`.
    Mult1,
    /// `MULTU1`.
    Multu1,
    /// `DIV1`.
    Div1,
    /// `DIVU1`.
    Divu1,
    /// `MADD1`.
    Madd1,
    /// `MADDU1`.
    Maddu1,
    /// `PMFHL`.
    Pmfhl,
    /// `PMTHL`.
    Pmthl,
    /// `PSLLH`.
    Psllh,
    /// `PSRLH`.
    Psrlh,
    /// `PSRAH`.
    Psrah,
    /// `PSLLW`.
    Psllw,
    /// `PSRLW`.
    Psrlw,
    /// `PSRAW`.
    Psraw,

    // MMI0 (funct = 0x08)
    /// `PADDW`.
    Paddw,
    /// `PSUBW`.
    Psubw,
    /// `PCGTW`.
    Pcgtw,
    /// `PMAXW`.
    Pmaxw,
    /// `PADDH`.
    Paddh,
    /// `PSUBH`.
    Psubh,
    /// `PCGTH`.
    Pcgth,
    /// `PMAXH`.
    Pmaxh,
    /// `PADDB`.
    Paddb,
    /// `PSUBB`.
    Psubb,
    /// `PCGTB`.
    Pcgtb,
    /// `PADDSW`.
    Paddsw,
    /// `PSUBSW`.
    Psubsw,
    /// `PEXTLW`.
    Pextlw,
    /// `PPACW`.
    Ppacw,
    /// `PADDSH`.
    Paddsh,
    /// `PSUBSH`.
    Psubsh,
    /// `PEXTLH`.
    Pextlh,
    /// `PPACH`.
    Ppach,
    /// `PADDSB`.
    Paddsb,
    /// `PSUBSB`.
    Psubsb,
    /// `PEXTLB`.
    Pextlb,
    /// `PPACB`.
    Ppacb,
    /// `PEXT5`.
    Pext5,
    /// `PPAC5`.
    Ppac5,

    // MMI1 (funct = 0x28)
    /// `PABSW`.
    Pabsw,
    /// `PCEQW`.
    Pceqw,
    /// `PMINW`.
    Pminw,
    /// `PADSBH`.
    Padsbh,
    /// `PABSH`.
    Pabsh,
    /// `PCEQH`.
    Pceqh,
    /// `PMINH`.
    Pminh,
    /// `PCEQB`.
    Pceqb,
    /// `PADDUW`.
    Padduw,
    /// `PSUBUW`.
    Psubuw,
    /// `PEXTUW`.
    Pextuw,
    /// `PADDUH`.
    Padduh,
    /// `PSUBUH`.
    Psubuh,
    /// `PEXTUH`.
    Pextuh,
    /// `PADDUB`.
    Paddub,
    /// `PSUBUB`.
    Psubub,
    /// `PEXTUB`.
    Pextub,
    /// `QFSRV`.
    Qfsrv,

    // MMI2 (funct = 0x09)
    /// `PMADDW`.
    Pmaddw,
    /// `PSLLVW`.
    Psllvw,
    /// `PSRLVW`.
    Psrlvw,
    /// `PMSUBW`.
    Pmsubw,
    /// `PMFHI`.
    Pmfhi,
    /// `PMFLO`.
    Pmflo,
    /// `PINTH`.
    Pinth,
    /// `PMULTW`.
    Pmultw,
    /// `PDIVW`.
    Pdivw,
    /// `PCPYLD`.
    Pcpyld,
    /// `PMADDH`.
    Pmaddh,
    /// `PHMADH`.
    Phmadh,
    /// `PAND`.
    Pand,
    /// `PXOR`.
    Pxor,
    /// `PMSUBH`.
    Pmsubh,
    /// `PHMSBH`.
    Phmsbh,
    /// `PEXEH`.
    Pexeh,
    /// `PREVH`.
    Prevh,
    /// `PMULTH`.
    Pmulth,
    /// `PDIVBW`.
    Pdivbw,
    /// `PEXEW`.
    Pexew,
    /// `PROT3W`.
    Prot3w,

    // MMI3 (funct = 0x29)
    /// `PMADDUW`.
    Pmadduw,
    /// `PSRAVW`.
    Psravw,
    /// `PMTHI`.
    Pmthi,
    /// `PMTLO`.
    Pmtlo,
    /// `PINTEH`.
    Pinteh,
    /// `PMULTUW`.
    Pmultuw,
    /// `PDIVUW`.
    Pdivuw,
    /// `PCPYUD`.
    Pcpyud,
    /// `POR`.
    Por,
    /// `PNOR`.
    Pnor,
    /// `PEXCH`.
    Pexch,
    /// `PCPYH`.
    Pcpyh,
    /// `PEXCW`.
    Pexcw,
}

/// Decodes an `op == 0x1C` (MMI) instruction word according to ps2tek's MMI,
/// MMI0, MMI1, MMI2 and MMI3 tables ("EE Instruction Decoding").
#[must_use]
pub const fn decode_mmi(word: Word) -> Option<MmiOp> {
    match word.funct() {
        mmi_fn::MADD => Some(MmiOp::Madd),
        mmi_fn::MADDU => Some(MmiOp::Maddu),
        mmi_fn::PLZCW => Some(MmiOp::Plzcw),
        mmi_fn::MFHI1 => Some(MmiOp::Mfhi1),
        mmi_fn::MTHI1 => Some(MmiOp::Mthi1),
        mmi_fn::MFLO1 => Some(MmiOp::Mflo1),
        mmi_fn::MTLO1 => Some(MmiOp::Mtlo1),
        mmi_fn::MULT1 => Some(MmiOp::Mult1),
        mmi_fn::MULTU1 => Some(MmiOp::Multu1),
        mmi_fn::DIV1 => Some(MmiOp::Div1),
        mmi_fn::DIVU1 => Some(MmiOp::Divu1),
        mmi_fn::MADD1 => Some(MmiOp::Madd1),
        mmi_fn::MADDU1 => Some(MmiOp::Maddu1),
        mmi_fn::PMFHL => Some(MmiOp::Pmfhl),
        mmi_fn::PMTHL => Some(MmiOp::Pmthl),
        mmi_fn::PSLLH => Some(MmiOp::Psllh),
        mmi_fn::PSRLH => Some(MmiOp::Psrlh),
        mmi_fn::PSRAH => Some(MmiOp::Psrah),
        mmi_fn::PSLLW => Some(MmiOp::Psllw),
        mmi_fn::PSRLW => Some(MmiOp::Psrlw),
        mmi_fn::PSRAW => Some(MmiOp::Psraw),
        mmi_fn::MMI0 => match word.sa() {
            0x00 => Some(MmiOp::Paddw),
            0x01 => Some(MmiOp::Psubw),
            0x02 => Some(MmiOp::Pcgtw),
            0x03 => Some(MmiOp::Pmaxw),
            0x04 => Some(MmiOp::Paddh),
            0x05 => Some(MmiOp::Psubh),
            0x06 => Some(MmiOp::Pcgth),
            0x07 => Some(MmiOp::Pmaxh),
            0x08 => Some(MmiOp::Paddb),
            0x09 => Some(MmiOp::Psubb),
            0x0A => Some(MmiOp::Pcgtb),
            0x10 => Some(MmiOp::Paddsw),
            0x11 => Some(MmiOp::Psubsw),
            0x12 => Some(MmiOp::Pextlw),
            0x13 => Some(MmiOp::Ppacw),
            0x14 => Some(MmiOp::Paddsh),
            0x15 => Some(MmiOp::Psubsh),
            0x16 => Some(MmiOp::Pextlh),
            0x17 => Some(MmiOp::Ppach),
            0x18 => Some(MmiOp::Paddsb),
            0x19 => Some(MmiOp::Psubsb),
            0x1A => Some(MmiOp::Pextlb),
            0x1B => Some(MmiOp::Ppacb),
            0x1E => Some(MmiOp::Pext5),
            0x1F => Some(MmiOp::Ppac5),
            _ => None,
        },
        mmi_fn::MMI1 => match word.sa() {
            0x01 => Some(MmiOp::Pabsw),
            0x02 => Some(MmiOp::Pceqw),
            0x03 => Some(MmiOp::Pminw),
            0x04 => Some(MmiOp::Padsbh),
            0x05 => Some(MmiOp::Pabsh),
            0x06 => Some(MmiOp::Pceqh),
            0x07 => Some(MmiOp::Pminh),
            0x0A => Some(MmiOp::Pceqb),
            0x10 => Some(MmiOp::Padduw),
            0x11 => Some(MmiOp::Psubuw),
            0x12 => Some(MmiOp::Pextuw),
            0x14 => Some(MmiOp::Padduh),
            0x15 => Some(MmiOp::Psubuh),
            0x16 => Some(MmiOp::Pextuh),
            0x18 => Some(MmiOp::Paddub),
            0x19 => Some(MmiOp::Psubub),
            0x1A => Some(MmiOp::Pextub),
            0x1B => Some(MmiOp::Qfsrv),
            _ => None,
        },
        mmi_fn::MMI2 => match word.sa() {
            0x00 => Some(MmiOp::Pmaddw),
            0x02 => Some(MmiOp::Psllvw),
            0x03 => Some(MmiOp::Psrlvw),
            0x04 => Some(MmiOp::Pmsubw),
            0x08 => Some(MmiOp::Pmfhi),
            0x09 => Some(MmiOp::Pmflo),
            0x0A => Some(MmiOp::Pinth),
            0x0C => Some(MmiOp::Pmultw),
            0x0D => Some(MmiOp::Pdivw),
            0x0E => Some(MmiOp::Pcpyld),
            0x10 => Some(MmiOp::Pmaddh),
            0x11 => Some(MmiOp::Phmadh),
            0x12 => Some(MmiOp::Pand),
            0x13 => Some(MmiOp::Pxor),
            0x14 => Some(MmiOp::Pmsubh),
            0x15 => Some(MmiOp::Phmsbh),
            0x1A => Some(MmiOp::Pexeh),
            0x1B => Some(MmiOp::Prevh),
            0x1C => Some(MmiOp::Pmulth),
            0x1D => Some(MmiOp::Pdivbw),
            0x1E => Some(MmiOp::Pexew),
            0x1F => Some(MmiOp::Prot3w),
            _ => None,
        },
        mmi_fn::MMI3 => match word.sa() {
            0x00 => Some(MmiOp::Pmadduw),
            0x03 => Some(MmiOp::Psravw),
            0x08 => Some(MmiOp::Pmthi),
            0x09 => Some(MmiOp::Pmtlo),
            0x0A => Some(MmiOp::Pinteh),
            0x0C => Some(MmiOp::Pmultuw),
            0x0D => Some(MmiOp::Pdivuw),
            0x0E => Some(MmiOp::Pcpyud),
            0x12 => Some(MmiOp::Por),
            0x13 => Some(MmiOp::Pnor),
            0x1A => Some(MmiOp::Pexch),
            0x1B => Some(MmiOp::Pcpyh),
            0x1E => Some(MmiOp::Pexcw),
            _ => None,
        },
        _ => None,
    }
}
