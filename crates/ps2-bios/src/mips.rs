//! Pure-Rust MIPS I / III / IV / R5900 instruction emitter for `ps2-bios`.
//!
//! All R5900 (Emotion Engine) and R3000A (I/O processor) machine code in the
//! 4 MB ROM image is assembled deterministically from Rust source at startup so
//! the repository contains no opaque byte blobs (`docs/hw/bios.md`).
//!
//! Instruction encodings follow the public MIPS III / MIPS IV Instruction Set
//! manuals (Revision 3.2) and Toshiba's *TX System RISC: TX79 Core Architecture*
//! (Rev. 2.0) for R5900-specific `CACHE`, `EI`, `DI`, `ERET`, and `SYNC`.

/// MIPS general-purpose register indices (`$0`..`$31`).
pub mod reg {
    /// `$0` - hardwired zero.
    pub const ZERO: u8 = 0;
    /// `$1` - assembler temporary.
    pub const AT: u8 = 1;
    /// `$2` - return value 0.
    pub const V0: u8 = 2;
    /// `$3` - return value 1 / EE syscall number.
    pub const V1: u8 = 3;
    /// `$4` - argument 0.
    pub const A0: u8 = 4;
    /// `$5` - argument 1.
    pub const A1: u8 = 5;
    /// `$6` - argument 2.
    pub const A2: u8 = 6;
    /// `$7` - argument 3.
    pub const A3: u8 = 7;
    /// `$8` - temporary 0 (also EE syscall 5th arg `$t0`).
    pub const T0: u8 = 8;
    /// `$9` - temporary 1.
    pub const T1: u8 = 9;
    /// `$10` - temporary 2.
    pub const T2: u8 = 10;
    /// `$11` - temporary 3.
    pub const T3: u8 = 11;
    /// `$12` - temporary 4.
    pub const T4: u8 = 12;
    /// `$13` - temporary 5.
    pub const T5: u8 = 13;
    /// `$14` - temporary 6.
    pub const T6: u8 = 14;
    /// `$15` - temporary 7.
    pub const T7: u8 = 15;
    /// `$16` - saved 0.
    pub const S0: u8 = 16;
    /// `$17` - saved 1.
    pub const S1: u8 = 17;
    /// `$18` - saved 2.
    pub const S2: u8 = 18;
    /// `$19` - saved 3.
    pub const S3: u8 = 19;
    /// `$20` - saved 4.
    pub const S4: u8 = 20;
    /// `$21` - saved 5.
    pub const S5: u8 = 21;
    /// `$22` - saved 6.
    pub const S6: u8 = 22;
    /// `$23` - saved 7.
    pub const S7: u8 = 23;
    /// `$24` - temporary 8.
    pub const T8: u8 = 24;
    /// `$25` - temporary 9.
    pub const T9: u8 = 25;
    /// `$26` - kernel temporary 0.
    pub const K0: u8 = 26;
    /// `$27` - kernel temporary 1.
    pub const K1: u8 = 27;
    /// `$28` - global pointer.
    pub const GP: u8 = 28;
    /// `$29` - stack pointer.
    pub const SP: u8 = 29;
    /// `$30` - frame pointer.
    pub const FP: u8 = 30;
    /// `$31` - return address.
    pub const RA: u8 = 31;
}

/// MIPS COP0 register numbers used by boot and exception code
/// (MIPS R4000 User's Manual Ch. 5; ps2tek, "EE COP0 Registers").
pub mod cop0 {
    /// `$0` - TLB Index.
    pub const INDEX: u8 = 0;
    /// `$2` - TLB EntryLo0.
    pub const ENTRY_LO0: u8 = 2;
    /// `$3` - TLB EntryLo1.
    pub const ENTRY_LO1: u8 = 3;
    /// `$5` - TLB PageMask.
    pub const PAGE_MASK: u8 = 5;
    /// `$6` - TLB Wired.
    pub const WIRED: u8 = 6;
    /// `$10` - TLB EntryHi.
    pub const ENTRY_HI: u8 = 10;
    /// `$12` - Status.
    pub const STATUS: u8 = 12;
    /// `$13` - Cause.
    pub const CAUSE: u8 = 13;
    /// `$14` - EPC.
    pub const EPC: u8 = 14;
    /// `$15` - PRId.
    pub const PRID: u8 = 15;
    /// `$16` - Config.
    pub const CONFIG: u8 = 16;
}

/// Label identifier returned by [`Assembler::new_label`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

#[derive(Clone, Copy, Debug)]
enum FixupKind {
    /// 16-bit PC-relative signed word branch offset (`target - (at + 4)` >> 2).
    Branch,
    /// 26-bit region-relative word jump target (`(target & 0x0FFF_FFFF) >> 2`).
    Jump,
}

#[derive(Clone, Copy, Debug)]
struct Fixup {
    word_index: usize,
    label: Label,
    kind: FixupKind,
}

/// Encodes an R-type MIPS instruction (`SPECIAL`, opcode 0).
#[must_use]
pub const fn r_type(rs: u8, rt: u8, rd: u8, sa: u8, funct: u8) -> u32 {
    (((rs & 0x1F) as u32) << 21)
        | (((rt & 0x1F) as u32) << 16)
        | (((rd & 0x1F) as u32) << 11)
        | (((sa & 0x1F) as u32) << 6)
        | ((funct & 0x3F) as u32)
}

/// Encodes an I-type MIPS instruction.
#[must_use]
pub const fn i_type(op: u8, rs: u8, rt: u8, imm: u16) -> u32 {
    (((op & 0x3F) as u32) << 26)
        | (((rs & 0x1F) as u32) << 21)
        | (((rt & 0x1F) as u32) << 16)
        | (imm as u32)
}

/// Encodes a J-type MIPS instruction (`J` = 2, `JAL` = 3).
#[must_use]
pub const fn j_type(op: u8, target_addr: u32) -> u32 {
    (((op & 0x3F) as u32) << 26) | ((target_addr >> 2) & 0x03FF_FFFF)
}

/// Minimal deterministic MIPS assembler with label resolution.
///
/// Tracks an architectural base address (`base_addr`) so `J`, `JAL`, and
/// [`Assembler::label_addr`] produce exact runtime virtual addresses.
#[derive(Clone, Debug)]
pub struct Assembler {
    base_addr: u32,
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl Assembler {
    /// Starts assembling at virtual address `base_addr` (must be 4-byte aligned).
    #[must_use]
    pub fn new(base_addr: u32) -> Self {
        debug_assert_eq!(base_addr & 3, 0, "MIPS code must be word-aligned");
        Self { base_addr, words: Vec::new(), labels: Vec::new(), fixups: Vec::new() }
    }

    /// Current virtual address (byte offset from `base_addr`).
    #[must_use]
    pub fn current_addr(&self) -> u32 {
        self.base_addr.wrapping_add((self.words.len() * 4) as u32)
    }

    /// Current byte length emitted so far.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.words.len() * 4
    }

    /// Allocates an unbound label.
    pub fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    /// Binds `label` to the current instruction address.
    pub fn bind(&mut self, label: Label) {
        debug_assert!(self.labels[label.0].is_none(), "label bound twice");
        self.labels[label.0] = Some(self.words.len());
    }

    /// Allocates and immediately binds a label at the current address.
    pub fn here(&mut self) -> Label {
        let label = self.new_label();
        self.bind(label);
        label
    }

    /// Returns the resolved virtual address of a bound `label`.
    #[must_use]
    pub fn label_addr(&self, label: Label) -> Option<u32> {
        self.labels
            .get(label.0)
            .and_then(|pos| *pos)
            .map(|idx| self.base_addr.wrapping_add((idx * 4) as u32))
    }

    /// Emits a raw 32-bit instruction word.
    pub fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    /// Emits `NOP` (`sll $zero, $zero, 0`) words until reaching `byte_offset`.
    pub fn pad_to_offset(&mut self, byte_offset: usize) {
        assert_eq!(byte_offset & 3, 0, "pad target must be word-aligned");
        let target_words = byte_offset / 4;
        assert!(
            self.words.len() <= target_words,
            "code overflowed target offset 0x{byte_offset:X} (at 0x{:X})",
            self.byte_len()
        );
        self.words.resize(target_words, 0);
    }

    /// `NOP` (`0x0000_0000`).
    pub fn nop(&mut self) {
        self.emit(0);
    }

    /// `LUI rt, imm`.
    pub fn lui(&mut self, rt: u8, imm: u16) {
        self.emit(i_type(0x0F, 0, rt, imm));
    }

    /// `ORI rt, rs, imm`.
    pub fn ori(&mut self, rt: u8, rs: u8, imm: u16) {
        self.emit(i_type(0x0D, rs, rt, imm));
    }

    /// `ANDI rt, rs, imm`.
    pub fn andi(&mut self, rt: u8, rs: u8, imm: u16) {
        self.emit(i_type(0x0C, rs, rt, imm));
    }

    /// `XORI rt, rs, imm`.
    pub fn xori(&mut self, rt: u8, rs: u8, imm: u16) {
        self.emit(i_type(0x0E, rs, rt, imm));
    }

    /// `ADDIU rt, rs, imm`.
    pub fn addiu(&mut self, rt: u8, rs: u8, imm: i16) {
        self.emit(i_type(0x09, rs, rt, imm as u16));
    }

    /// `SLTI rt, rs, imm`.
    pub fn slti(&mut self, rt: u8, rs: u8, imm: i16) {
        self.emit(i_type(0x0A, rs, rt, imm as u16));
    }

    /// `SLTIU rt, rs, imm`.
    pub fn sltiu(&mut self, rt: u8, rs: u8, imm: i16) {
        self.emit(i_type(0x0B, rs, rt, imm as u16));
    }

    /// Loads any 32-bit constant into `rt` using 1 or 2 MIPS I instructions.
    pub fn li32(&mut self, rt: u8, value: u32) {
        let lo = value as u16;
        let hi = (value >> 16) as u16;
        if hi == 0 {
            self.ori(rt, reg::ZERO, lo);
        } else if value as i32 >= i32::from(i16::MIN) && (value as i32) <= i32::from(i16::MAX) {
            self.addiu(rt, reg::ZERO, value as i16);
        } else {
            self.lui(rt, hi);
            if lo != 0 {
                self.ori(rt, rt, lo);
            }
        }
    }

    /// `ADDU rd, rs, rt`.
    pub fn addu(&mut self, rd: u8, rs: u8, rt: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x21));
    }

    /// `SUBU rd, rs, rt`.
    pub fn subu(&mut self, rd: u8, rs: u8, rt: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x23));
    }

    /// `AND rd, rs, rt`.
    pub fn and(&mut self, rd: u8, rs: u8, rt: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x24));
    }

    /// `OR rd, rs, rt`.
    pub fn or(&mut self, rd: u8, rs: u8, rt: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x25));
    }

    /// `XOR rd, rs, rt`.
    pub fn xor(&mut self, rd: u8, rs: u8, rt: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x26));
    }

    /// `NOR rd, rs, rt`.
    pub fn nor(&mut self, rd: u8, rs: u8, rt: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x27));
    }

    /// `SLT rd, rs, rt`.
    pub fn slt(&mut self, rd: u8, rs: u8, rt: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x2A));
    }

    /// `SLTU rd, rs, rt`.
    pub fn sltu(&mut self, rd: u8, rs: u8, rt: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x2B));
    }

    /// `SLL rd, rt, sa`.
    pub fn sll(&mut self, rd: u8, rt: u8, sa: u8) {
        self.emit(r_type(0, rt, rd, sa, 0x00));
    }

    /// `SRL rd, rt, sa`.
    pub fn srl(&mut self, rd: u8, rt: u8, sa: u8) {
        self.emit(r_type(0, rt, rd, sa, 0x02));
    }

    /// `SRA rd, rt, sa`.
    pub fn sra(&mut self, rd: u8, rt: u8, sa: u8) {
        self.emit(r_type(0, rt, rd, sa, 0x03));
    }

    /// `SLLV rd, rt, rs`.
    pub fn sllv(&mut self, rd: u8, rt: u8, rs: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x04));
    }

    /// `SRLV rd, rt, rs`.
    pub fn srlv(&mut self, rd: u8, rt: u8, rs: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x06));
    }

    /// `SRAV rd, rt, rs`.
    pub fn srav(&mut self, rd: u8, rt: u8, rs: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x07));
    }

    /// `DADDU rd, rs, rt` (MIPS III / R5900).
    pub fn daddu(&mut self, rd: u8, rs: u8, rt: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x2D));
    }

    /// `DSUBU rd, rs, rt` (MIPS III / R5900).
    pub fn dsubu(&mut self, rd: u8, rs: u8, rt: u8) {
        self.emit(r_type(rs, rt, rd, 0, 0x2F));
    }

    /// `DSLL rd, rt, sa` (MIPS III / R5900).
    pub fn dsll(&mut self, rd: u8, rt: u8, sa: u8) {
        self.emit(r_type(0, rt, rd, sa, 0x38));
    }

    /// `DSRL rd, rt, sa` (MIPS III / R5900).
    pub fn dsrl(&mut self, rd: u8, rt: u8, sa: u8) {
        self.emit(r_type(0, rt, rd, sa, 0x3A));
    }

    /// `MFHI rd` (MIPS I / III / R5900).
    pub fn mfhi(&mut self, rd: u8) {
        self.emit(r_type(0, 0, rd, 0, 0x10));
    }

    /// `MTHI rs` (MIPS I / III / R5900).
    pub fn mthi(&mut self, rs: u8) {
        self.emit(r_type(rs, 0, 0, 0, 0x11));
    }

    /// `MFLO rd` (MIPS I / III / R5900).
    pub fn mflo(&mut self, rd: u8) {
        self.emit(r_type(0, 0, rd, 0, 0x12));
    }

    /// `MTLO rs` (MIPS I / III / R5900).
    pub fn mtlo(&mut self, rs: u8) {
        self.emit(r_type(rs, 0, 0, 0, 0x13));
    }

    /// `MFHI1 rd` (R5900 `MMI` funct `0x10`; TX79 Rev. 2.0).
    pub fn mfhi1(&mut self, rd: u8) {
        self.emit((0x1Cu32 << 26) | r_type(0, 0, rd, 0, 0x10));
    }

    /// `MTHI1 rs` (R5900 `MMI` funct `0x11`; TX79 Rev. 2.0).
    pub fn mthi1(&mut self, rs: u8) {
        self.emit((0x1Cu32 << 26) | r_type(rs, 0, 0, 0, 0x11));
    }

    /// `MFLO1 rd` (R5900 `MMI` funct `0x12`; TX79 Rev. 2.0).
    pub fn mflo1(&mut self, rd: u8) {
        self.emit((0x1Cu32 << 26) | r_type(0, 0, rd, 0, 0x12));
    }

    /// `MTLO1 rs` (R5900 `MMI` funct `0x13`; TX79 Rev. 2.0).
    pub fn mtlo1(&mut self, rs: u8) {
        self.emit((0x1Cu32 << 26) | r_type(rs, 0, 0, 0, 0x13));
    }

    /// `MFSA rd` (R5900 `SPECIAL` funct `0x28`; TX79 Rev. 2.0).
    pub fn mfsa(&mut self, rd: u8) {
        self.emit(r_type(0, 0, rd, 0, 0x28));
    }

    /// `MTSA rs` (R5900 `SPECIAL` funct `0x29`; TX79 Rev. 2.0).
    pub fn mtsa(&mut self, rs: u8) {
        self.emit(r_type(rs, 0, 0, 0, 0x29));
    }

    /// `MOVE rd, rs` (`or rd, rs, $zero`).
    pub fn mov(&mut self, rd: u8, rs: u8) {
        self.or(rd, rs, reg::ZERO);
    }

    /// `LW rt, offset(base)`.
    pub fn lw(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x23, base, rt, offset as u16));
    }

    /// `LD rt, offset(base)` (MIPS III / R5900 only).
    pub fn ld(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x37, base, rt, offset as u16));
    }

    /// `LQ rt, offset(base)` (128-bit quadword load, R5900 opcode `0x1E`; TX79 Rev. 2.0).
    pub fn lq(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x1E, base, rt, offset as u16));
    }

    /// `SW rt, offset(base)`.
    pub fn sw(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x2B, base, rt, offset as u16));
    }

    /// `SD rt, offset(base)` (MIPS III / R5900 only).
    pub fn sd(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x3F, base, rt, offset as u16));
    }

    /// `SQ rt, offset(base)` (128-bit quadword store, R5900 opcode `0x1F`; TX79 Rev. 2.0).
    pub fn sq(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x1F, base, rt, offset as u16));
    }

    /// `LWC1 ft, offset(base)` (MIPS III / R5900 COP1 word load, opcode `0x31`).
    pub fn lwc1(&mut self, ft: u8, base: u8, offset: i16) {
        self.emit(i_type(0x31, base, ft, offset as u16));
    }

    /// `SWC1 ft, offset(base)` (MIPS III / R5900 COP1 word store, opcode `0x39`).
    pub fn swc1(&mut self, ft: u8, base: u8, offset: i16) {
        self.emit(i_type(0x39, base, ft, offset as u16));
    }

    /// `SB rt, offset(base)`.
    pub fn sb(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x28, base, rt, offset as u16));
    }

    /// `SH rt, offset(base)`.
    pub fn sh(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x29, base, rt, offset as u16));
    }

    /// `LB rt, offset(base)`.
    pub fn lb(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x20, base, rt, offset as u16));
    }

    /// `LH rt, offset(base)`.
    pub fn lh(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x21, base, rt, offset as u16));
    }

    /// `LBU rt, offset(base)`.
    pub fn lbu(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x24, base, rt, offset as u16));
    }

    /// `LHU rt, offset(base)`.
    pub fn lhu(&mut self, rt: u8, base: u8, offset: i16) {
        self.emit(i_type(0x25, base, rt, offset as u16));
    }

    /// `BEQ rs, rt, target`.
    pub fn beq(&mut self, rs: u8, rt: u8, target: Label) {
        let idx = self.words.len();
        self.emit(i_type(0x04, rs, rt, 0));
        self.fixups.push(Fixup { word_index: idx, label: target, kind: FixupKind::Branch });
    }

    /// `BNE rs, rt, target`.
    pub fn bne(&mut self, rs: u8, rt: u8, target: Label) {
        let idx = self.words.len();
        self.emit(i_type(0x05, rs, rt, 0));
        self.fixups.push(Fixup { word_index: idx, label: target, kind: FixupKind::Branch });
    }

    /// `BLEZ rs, target`.
    pub fn blez(&mut self, rs: u8, target: Label) {
        let idx = self.words.len();
        self.emit(i_type(0x06, rs, 0, 0));
        self.fixups.push(Fixup { word_index: idx, label: target, kind: FixupKind::Branch });
    }

    /// `BGTZ rs, target`.
    pub fn bgtz(&mut self, rs: u8, target: Label) {
        let idx = self.words.len();
        self.emit(i_type(0x07, rs, 0, 0));
        self.fixups.push(Fixup { word_index: idx, label: target, kind: FixupKind::Branch });
    }

    /// `BLTZ rs, target` (`REGIMM` rt=0).
    pub fn bltz(&mut self, rs: u8, target: Label) {
        let idx = self.words.len();
        self.emit(i_type(0x01, rs, 0x00, 0));
        self.fixups.push(Fixup { word_index: idx, label: target, kind: FixupKind::Branch });
    }

    /// `BGEZ rs, target` (`REGIMM` rt=1).
    pub fn bgez(&mut self, rs: u8, target: Label) {
        let idx = self.words.len();
        self.emit(i_type(0x01, rs, 0x01, 0));
        self.fixups.push(Fixup { word_index: idx, label: target, kind: FixupKind::Branch });
    }

    /// `J target` (resolved within the same 256 MB region).
    pub fn j(&mut self, target: Label) {
        let idx = self.words.len();
        self.emit(j_type(0x02, 0));
        self.fixups.push(Fixup { word_index: idx, label: target, kind: FixupKind::Jump });
    }

    /// `J addr` to an explicit absolute virtual address in the same 256 MB region.
    pub fn j_abs(&mut self, addr: u32) {
        self.emit(j_type(0x02, addr));
    }

    /// `JAL target`.
    pub fn jal(&mut self, target: Label) {
        let idx = self.words.len();
        self.emit(j_type(0x03, 0));
        self.fixups.push(Fixup { word_index: idx, label: target, kind: FixupKind::Jump });
    }

    /// `JAL addr` to an explicit absolute virtual address in the same 256 MB region.
    pub fn jal_abs(&mut self, addr: u32) {
        self.emit(j_type(0x03, addr));
    }

    /// `BAL target` (`BGEZAL $zero, target`, PC-relative link for PIC code).
    pub fn bal(&mut self, target: Label) {
        let idx = self.words.len();
        self.emit(i_type(0x01, reg::ZERO, 0x11, 0));
        self.fixups.push(Fixup { word_index: idx, label: target, kind: FixupKind::Branch });
    }

    /// Emits raw bytes padded with trailing zeroes to a 4-byte boundary.
    pub fn emit_bytes_padded(&mut self, data: &[u8]) {
        let padded_len = (data.len() + 3) & !3;
        for chunk_start in (0..padded_len).step_by(4) {
            let mut w = [0u8; 4];
            for (i, slot) in w.iter_mut().enumerate() {
                if chunk_start + i < data.len() {
                    *slot = data[chunk_start + i];
                }
            }
            self.emit(u32::from_le_bytes(w));
        }
    }

    /// `JR rs`.
    pub fn jr(&mut self, rs: u8) {
        self.emit(r_type(rs, 0, 0, 0, 0x08));
    }

    /// `JALR rd, rs`.
    pub fn jalr(&mut self, rd: u8, rs: u8) {
        self.emit(r_type(rs, 0, rd, 0, 0x09));
    }

    /// `SYSCALL` (MIPS I / III / IV).
    pub fn syscall(&mut self) {
        self.emit(0x0000_000C);
    }

    /// `SYNC` (MIPS III / R5900, `SPECIAL` funct `0x0F`).
    pub fn sync(&mut self) {
        self.emit(r_type(0, 0, 0, 0, 0x0F));
    }

    /// `MFC0 rt, rd` (COP0 move from coprocessor 0).
    pub fn mfc0(&mut self, rt: u8, rd: u8) {
        self.emit((0x10u32 << 26) | (((rt & 0x1F) as u32) << 16) | (((rd & 0x1F) as u32) << 11));
    }

    /// `MTC0 rt, rd` (COP0 move to coprocessor 0).
    pub fn mtc0(&mut self, rt: u8, rd: u8) {
        self.emit(
            (0x10u32 << 26)
                | (0x04u32 << 21)
                | (((rt & 0x1F) as u32) << 16)
                | (((rd & 0x1F) as u32) << 11),
        );
    }

    /// `CFC1 rt, fs` (COP1 move control word from FPU; MIPS III / R5900).
    pub fn cfc1(&mut self, rt: u8, fs: u8) {
        self.emit(
            (0x11u32 << 26)
                | (0x02u32 << 21)
                | (((rt & 0x1F) as u32) << 16)
                | (((fs & 0x1F) as u32) << 11),
        );
    }

    /// `CTC1 rt, fs` (COP1 move control word to FPU; MIPS III / R5900).
    pub fn ctc1(&mut self, rt: u8, fs: u8) {
        self.emit(
            (0x11u32 << 26)
                | (0x06u32 << 21)
                | (((rt & 0x1F) as u32) << 16)
                | (((fs & 0x1F) as u32) << 11),
        );
    }

    /// `TLBWI` (COP0 CO funct `0x02`; MIPS R4000 Ch. 4).
    pub fn tlbwi(&mut self) {
        self.emit(0x4200_0002);
    }

    /// `ERET` (COP0 CO funct `0x18`; R5900 / MIPS III).
    pub fn eret(&mut self) {
        self.emit(0x4200_0018);
    }

    /// `RFE` (COP0 CO funct `0x10`; R3000A / MIPS I).
    pub fn rfe(&mut self) {
        self.emit(0x4200_0010);
    }

    /// `EI` (R5900 COP0 CO funct `0x38`; TX79 Rev. 2.0).
    pub fn ei(&mut self) {
        self.emit(0x4200_0038);
    }

    /// `DI` (R5900 COP0 CO funct `0x39`; TX79 Rev. 2.0).
    pub fn di(&mut self) {
        self.emit(0x4200_0039);
    }

    /// `CACHE op, offset(base)` (opcode `0x2F`; TX79 Rev. 2.0).
    pub fn cache(&mut self, cache_op: u8, base: u8, offset: i16) {
        self.emit(i_type(0x2F, base, cache_op, offset as u16));
    }

    /// Resolves all label fixups and returns little-endian machine code bytes.
    ///
    /// # Panics
    /// Panics if any referenced label was never bound or a branch/jump is out
    /// of architectural range.
    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        for fixup in &self.fixups {
            let target_idx = self.labels[fixup.label.0].expect("referenced label was never bound");
            match fixup.kind {
                FixupKind::Branch => {
                    let delta = (target_idx as isize) - ((fixup.word_index as isize) + 1);
                    let imm = i16::try_from(delta).expect("MIPS branch target out of 16-bit range");
                    self.words[fixup.word_index] =
                        (self.words[fixup.word_index] & 0xFFFF_0000) | u32::from(imm as u16);
                }
                FixupKind::Jump => {
                    let from_addr = self.base_addr.wrapping_add((fixup.word_index * 4) as u32);
                    let target_addr = self.base_addr.wrapping_add((target_idx * 4) as u32);
                    assert_eq!(
                        from_addr.wrapping_add(4) & 0xF000_0000,
                        target_addr & 0xF000_0000,
                        "MIPS jump crosses 256 MB segment boundary"
                    );
                    self.words[fixup.word_index] = (self.words[fixup.word_index] & 0xFC00_0000)
                        | ((target_addr >> 2) & 0x03FF_FFFF);
                }
            }
        }
        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for word in self.words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_mips_instructions_and_resolves_forward_and_backward_branches() {
        let mut a = Assembler::new(0xBFC0_0000);
        let skip = a.new_label();
        let spin = a.here();
        a.mfc0(reg::K0, cop0::PRID);
        a.sltiu(reg::K1, reg::K0, 0x59);
        a.bne(reg::K1, reg::ZERO, skip);
        a.nop();
        a.beq(reg::ZERO, reg::ZERO, spin);
        a.nop();
        a.bind(skip);
        a.eret();

        let bytes = a.finish();
        let words: Vec<u32> =
            bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        assert_eq!(words[0], 0x401A_7800); // mfc0 $k0, $15
        assert_eq!(words[1], 0x2F5B_0059); // sltiu $k1, $k0, 0x59
        assert_eq!(words[2], 0x1760_0003); // bne $k1, $zero, +3 (lands on word 6)
        assert_eq!(words[3], 0x0000_0000); // nop
        assert_eq!(words[4], 0x1000_FFFB); // beq $zero, $zero, -5 (lands on word 0)
        assert_eq!(words[5], 0x0000_0000); // nop
        assert_eq!(words[6], 0x4200_0018); // eret
    }

    #[test]
    fn encodes_r5900_context_save_restore_instructions() {
        let mut a = Assembler::new(0x8000_1000);
        a.sq(reg::T0, reg::SP, 0x10);
        a.lq(reg::T0, reg::SP, 0x10);
        a.mfhi(reg::T0);
        a.mthi(reg::T0);
        a.mflo(reg::T0);
        a.mtlo(reg::T0);
        a.mfhi1(reg::T0);
        a.mthi1(reg::T0);
        a.mflo1(reg::T0);
        a.mtlo1(reg::T0);
        a.mfsa(reg::T0);
        a.mtsa(reg::T0);
        a.swc1(4, reg::SP, 0x20);
        a.lwc1(4, reg::SP, 0x20);
        a.cfc1(reg::T0, 31);
        a.ctc1(reg::T0, 31);
        a.daddu(reg::T0, reg::T1, reg::T2);
        a.dsubu(reg::T0, reg::T1, reg::T2);
        a.dsll(reg::T0, reg::T1, 4);
        a.dsrl(reg::T0, reg::T1, 4);

        let bytes = a.finish();
        let words: Vec<u32> =
            bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        assert_eq!(words[0], 0x7FA8_0010); // sq $t0, 0x10($sp)
        assert_eq!(words[1], 0x7BA8_0010); // lq $t0, 0x10($sp)
        assert_eq!(words[2], 0x0000_4010); // mfhi $t0
        assert_eq!(words[3], 0x0100_0011); // mthi $t0
        assert_eq!(words[4], 0x0000_4012); // mflo $t0
        assert_eq!(words[5], 0x0100_0013); // mtlo $t0
        assert_eq!(words[6], 0x7000_4010); // mfhi1 $t0
        assert_eq!(words[7], 0x7100_0011); // mthi1 $t0
        assert_eq!(words[8], 0x7000_4012); // mflo1 $t0
        assert_eq!(words[9], 0x7100_0013); // mtlo1 $t0
        assert_eq!(words[10], 0x0000_4028); // mfsa $t0
        assert_eq!(words[11], 0x0100_0029); // mtsa $t0
        assert_eq!(words[12], 0xE7A4_0020); // swc1 $f4, 0x20($sp)
        assert_eq!(words[13], 0xC7A4_0020); // lwc1 $f4, 0x20($sp)
        assert_eq!(words[14], 0x4448_F800); // cfc1 $t0, $31
        assert_eq!(words[15], 0x44C8_F800); // ctc1 $t0, $31
        assert_eq!(words[16], 0x012A_402D); // daddu $t0, $t1, $t2
        assert_eq!(words[17], 0x012A_402F); // dsubu $t0, $t1, $t2
        assert_eq!(words[18], 0x0009_4138); // dsll $t0, $t1, 4
        assert_eq!(words[19], 0x0009_413A); // dsrl $t0, $t1, 4
    }
}
