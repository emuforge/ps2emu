//! Safe, zero-unsafe 1-pass x86_64 + SSE2 vector assembler for `ps2-vu-jit`.
#![forbid(unsafe_code)]
#![allow(dead_code)]

/// x86_64 general-purpose registers (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    #[inline(always)]
    const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline(always)]
    const fn hi(self) -> u8 {
        ((self as u8) >> 3) & 1
    }
}

/// x86_64 SSE2 128-bit XMM registers (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Xmm {
    Xmm0 = 0,
    Xmm1 = 1,
    Xmm2 = 2,
    Xmm3 = 3,
    Xmm4 = 4,
    Xmm5 = 5,
    Xmm6 = 6,
    Xmm7 = 7,
    Xmm8 = 8,
    Xmm9 = 9,
    Xmm10 = 10,
    Xmm11 = 11,
    Xmm12 = 12,
    Xmm13 = 13,
    Xmm14 = 14,
    Xmm15 = 15,
}

impl Xmm {
    #[inline(always)]
    const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline(always)]
    const fn hi(self) -> u8 {
        ((self as u8) >> 3) & 1
    }
}

/// x86_64 condition codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cc {
    B = 0x2,
    Ae = 0x3,
    E = 0x4,
    Ne = 0x5,
    Be = 0x6,
    A = 0x7,
    L = 0xC,
    Ge = 0xD,
    Le = 0xE,
    G = 0xF,
}

/// Forward or backward branch label inside one assembled block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

struct Fixup {
    offset: usize,
    label: Label,
}

/// One-pass x86_64 + SSE2 machine-code buffer.
pub struct Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
    /// Whether this CPU has SSE4.1. Code gives the same results with and without it.
    pub sse41: bool,
    /// Whether this CPU has AVX2, likewise.
    pub avx2: bool,
}

/// AVX and AVX2 operations on four lanes, with an operand and a result of their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V {
    And,
    /// `!a & b`
    AndNot,
    Or,
    Xor,
    Add,
    Mul,
    Sub,
    Min,
    Max,
    /// Signed integers.
    CmpGtI,
    AddI,
    SubI,
    MaxI,
    MinI,
    /// `a - b`, or 0 below it, of unsigned words.
    SubSatW,
    /// Shifts each lane of `a` by its own count, 32 and more giving 0.
    Shl,
    /// Sets `ZF` when `a & b` has no sign bit. `dst` is not used and has to be `Xmm0`.
    TestSigns,
}

impl V {
    /// Prefix, opcode map and opcode.
    const fn code(self) -> (u8, u8, u8) {
        match self {
            Self::And => (0, 1, 0x54),
            Self::AndNot => (0, 1, 0x55),
            Self::Or => (0, 1, 0x56),
            Self::Xor => (0, 1, 0x57),
            Self::Add => (0, 1, 0x58),
            Self::Mul => (0, 1, 0x59),
            Self::Sub => (0, 1, 0x5C),
            Self::Min => (0, 1, 0x5D),
            Self::Max => (0, 1, 0x5F),
            Self::CmpGtI => (1, 1, 0x66),
            Self::AddI => (1, 1, 0xFE),
            Self::SubI => (1, 1, 0xFA),
            Self::MaxI => (1, 2, 0x3D),
            Self::MinI => (1, 2, 0x39),
            Self::SubSatW => (1, 1, 0xD9),
            Self::Shl => (1, 2, 0x47),
            Self::TestSigns => (1, 2, 0x0E),
        }
    }
}

impl Asm {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(4096),
            labels: Vec::with_capacity(64),
            fixups: Vec::with_capacity(64),
            sse41: std::arch::is_x86_feature_detected!("sse4.1"),
            avx2: std::arch::is_x86_feature_detected!("avx2"),
        }
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.labels.clear();
        self.fixups.clear();
    }

    #[inline]
    pub fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    #[inline]
    pub fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.buf.len());
    }

    #[inline]
    #[must_use]
    pub fn label_offset(&self, label: Label) -> usize {
        self.labels[label.0].expect("vu-jit x64 label must be bound before querying offset")
    }

    pub fn finish(&mut self) -> &[u8] {
        for f in &self.fixups {
            let target = self.labels[f.label.0].expect("unbound vu-jit x64 label");
            let rel = (target as isize) - ((f.offset + 4) as isize);
            let disp = i32::try_from(rel).expect("vu-jit x64 rel32 overflow");
            self.buf[f.offset..f.offset + 4].copy_from_slice(&disp.to_le_bytes());
        }
        &self.buf
    }

    #[inline(always)]
    fn emit(&mut self, b: u8) {
        self.buf.push(b);
    }

    #[inline(always)]
    fn emit16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let v = 0x40 | (u8::from(w) << 3) | (r << 2) | (x << 1) | b;
        if v != 0x40 {
            self.emit(v);
        }
    }

    #[inline(always)]
    fn modrm_reg(&mut self, reg: u8, rm: u8) {
        self.emit(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    fn modrm_mem(&mut self, reg: u8, base: Reg, disp: i32) {
        let b = base.lo();
        let need_sib = b == 4;
        if disp == 0 && b != 5 {
            self.emit(((reg & 7) << 3) | b);
            if need_sib {
                self.emit(0x24);
            }
        } else if let Ok(d8) = i8::try_from(disp) {
            self.emit(0x40 | ((reg & 7) << 3) | b);
            if need_sib {
                self.emit(0x24);
            }
            self.emit(d8 as u8);
        } else {
            self.emit(0x80 | ((reg & 7) << 3) | b);
            if need_sib {
                self.emit(0x24);
            }
            self.emit32(disp as u32);
        }
    }

    fn modrm_sib(&mut self, reg: u8, base: Reg, index: Reg, scale_log2: u8, disp: i32) {
        debug_assert_ne!(index, Reg::Rsp);
        let b = base.lo();
        let i = index.lo();
        let sib = ((scale_log2 & 3) << 6) | (i << 3) | b;
        if disp == 0 && b != 5 {
            self.emit(((reg & 7) << 3) | 4);
            self.emit(sib);
        } else if let Ok(d8) = i8::try_from(disp) {
            self.emit(0x40 | ((reg & 7) << 3) | 4);
            self.emit(sib);
            self.emit(d8 as u8);
        } else {
            self.emit(0x80 | ((reg & 7) << 3) | 4);
            self.emit(sib);
            self.emit32(disp as u32);
        }
    }

    // --- Stack & control flow ---

    pub fn push(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0x50 | r.lo());
    }

    pub fn pop(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0x58 | r.lo());
    }

    pub fn ret(&mut self) {
        self.emit(0xC3);
    }

    pub fn jmp(&mut self, label: Label) {
        self.emit(0xE9);
        let offset = self.buf.len();
        self.emit32(0);
        self.fixups.push(Fixup { offset, label });
    }

    /// Emits a 5-byte `jmp rel32` initially targeting `fallback` and returns the
    /// byte offset of the `0xE9` opcode for later direct block-link patching.
    pub fn jmp_patchable(&mut self, fallback: Label) -> usize {
        let site = self.buf.len();
        self.jmp(fallback);
        site
    }

    pub fn jcc(&mut self, cc: Cc, label: Label) {
        self.emit(0x0F);
        self.emit(0x80 | (cc as u8));
        let offset = self.buf.len();
        self.emit32(0);
        self.fixups.push(Fixup { offset, label });
    }

    pub fn jmp_reg(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0xFF);
        self.modrm_reg(4, r.lo());
    }

    pub fn jmp_mem(&mut self, base: Reg, disp: i32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xFF);
        self.modrm_mem(4, base, disp);
    }

    pub fn call_mem(&mut self, base: Reg, disp: i32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xFF);
        self.modrm_mem(2, base, disp);
    }

    pub fn jmp_sib(&mut self, base: Reg, index: Reg, scale_log2: u8, disp: i32) {
        self.rex(false, 0, index.hi(), base.hi());
        self.emit(0xFF);
        self.modrm_sib(4, base, index, scale_log2, disp);
    }

    // --- GPR moves & memory ---

    pub fn mov_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x89);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn mov_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x89);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn mov_ri32(&mut self, dst: Reg, imm: u32) {
        if imm == 0 {
            self.xor_rr32(dst, dst);
            return;
        }
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xB8 | dst.lo());
        self.emit32(imm);
    }

    pub fn mov_ri64(&mut self, dst: Reg, imm: u64) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xB8 | dst.lo());
        self.emit32(imm as u32);
        self.emit32((imm >> 32) as u32);
    }

    pub fn mov_rm64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x8B);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn mov_rm32(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x8B);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movzx_rm16(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movsx_rm16_32(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movzx_rm8(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movzx_rm8_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn movzx_rm16_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn mov_mr64(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(true, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn mov_mr32(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn mov_mr16(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit(0x66);
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn mov_mr8(&mut self, base: Reg, disp: i32, src: Reg) {
        let need_rex = src as u8 >= 4;
        if need_rex {
            self.emit(0x40 | (src.hi() << 2) | base.hi());
        } else {
            self.rex(false, src.hi(), 0, base.hi());
        }
        self.emit(0x88);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn mov_mr32_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, src: Reg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.modrm_sib(src.lo(), base, index, scale, disp);
    }

    pub fn mov_mi32(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC7);
        self.modrm_mem(0, base, disp);
        self.emit32(imm);
    }

    pub fn and_mi32(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0x81);
        self.modrm_mem(4, base, disp);
        self.emit32(imm);
    }

    pub fn or_mr32(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x09);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn mov_mi16(&mut self, base: Reg, disp: i32, imm: u16) {
        self.emit(0x66);
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC7);
        self.modrm_mem(0, base, disp);
        self.emit16(imm);
    }

    pub fn mov_mi8(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC6);
        self.modrm_mem(0, base, disp);
        self.emit(imm);
    }

    /// `mov qword ptr [base + disp], sign_extend(imm32)`
    pub fn mov_mi64_sext32(&mut self, base: Reg, disp: i32, imm: i32) {
        self.rex(true, 0, 0, base.hi());
        self.emit(0xC7);
        self.modrm_mem(0, base, disp);
        self.emit32(imm as u32);
    }

    /// `add qword ptr [base + disp], sign_extend(imm8)`
    pub fn add_mi64_i8(&mut self, base: Reg, disp: i32, imm: i8) {
        self.rex(true, 0, 0, base.hi());
        self.emit(0x83);
        self.modrm_mem(0, base, disp);
        self.emit(imm as u8);
    }

    // --- GPR ALU ---

    pub fn lea_mem(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x8D);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn add_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x01);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn sub_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x29);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn add_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x01);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn sub_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x29);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn and_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x21);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn or_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x09);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn xor_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x31);
        self.modrm_reg(src.lo(), dst.lo());
    }

    fn alu_ri64(&mut self, op_ext: u8, dst: Reg, imm: i32) {
        self.rex(true, 0, 0, dst.hi());
        if let Ok(i8v) = i8::try_from(imm) {
            self.emit(0x83);
            self.modrm_reg(op_ext, dst.lo());
            self.emit(i8v as u8);
        } else {
            self.emit(0x81);
            self.modrm_reg(op_ext, dst.lo());
            self.emit32(imm as u32);
        }
    }

    fn alu_ri32(&mut self, op_ext: u8, dst: Reg, imm: i32) {
        self.rex(false, 0, 0, dst.hi());
        if let Ok(i8v) = i8::try_from(imm) {
            self.emit(0x83);
            self.modrm_reg(op_ext, dst.lo());
            self.emit(i8v as u8);
        } else {
            self.emit(0x81);
            self.modrm_reg(op_ext, dst.lo());
            self.emit32(imm as u32);
        }
    }

    pub fn add_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(0, dst, imm);
    }

    pub fn sub_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(5, dst, imm);
    }

    pub fn add_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri32(0, dst, imm);
    }

    pub fn sub_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri32(5, dst, imm);
    }

    pub fn and_ri32(&mut self, dst: Reg, imm: u32) {
        self.alu_ri32(4, dst, imm as i32);
    }

    pub fn or_ri32(&mut self, dst: Reg, imm: u32) {
        self.alu_ri32(1, dst, imm as i32);
    }

    pub fn cmp_rr64(&mut self, a: Reg, b: Reg) {
        self.rex(true, b.hi(), 0, a.hi());
        self.emit(0x39);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub fn cmp_rr32(&mut self, a: Reg, b: Reg) {
        self.rex(false, b.hi(), 0, a.hi());
        self.emit(0x39);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub fn cmp_ri32(&mut self, a: Reg, imm: i32) {
        self.alu_ri32(7, a, imm);
    }

    pub fn cmp_ri64(&mut self, a: Reg, imm: i32) {
        self.alu_ri64(7, a, imm);
    }

    /// `cmp reg64, [base + disp]`
    pub fn cmp_rm64(&mut self, reg: Reg, base: Reg, disp: i32) {
        self.rex(true, reg.hi(), 0, base.hi());
        self.emit(0x3B);
        self.modrm_mem(reg.lo(), base, disp);
    }

    /// `cmp qword ptr [base + disp], sign_extend(imm32)`
    pub fn cmp_mi64(&mut self, base: Reg, disp: i32, imm: i32) {
        self.rex(true, 0, 0, base.hi());
        if let Ok(i8v) = i8::try_from(imm) {
            self.emit(0x83);
            self.modrm_mem(7, base, disp);
            self.emit(i8v as u8);
        } else {
            self.emit(0x81);
            self.modrm_mem(7, base, disp);
            self.emit32(imm as u32);
        }
    }

    /// `cmp dword ptr [base + disp], imm32`
    pub fn cmp_mi32(&mut self, base: Reg, disp: i32, imm: i32) {
        self.rex(false, 0, 0, base.hi());
        if let Ok(i8v) = i8::try_from(imm) {
            self.emit(0x83);
            self.modrm_mem(7, base, disp);
            self.emit(i8v as u8);
        } else {
            self.emit(0x81);
            self.modrm_mem(7, base, disp);
            self.emit32(imm as u32);
        }
    }

    /// `cmp byte ptr [base + disp], imm8`
    pub fn cmp_mi8(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0x80);
        self.modrm_mem(7, base, disp);
        self.emit(imm);
    }

    /// `bt dword ptr [base + disp], bit_reg` (`CF = bit`)
    pub fn bt_mr32(&mut self, base: Reg, disp: i32, bit_reg: Reg) {
        self.rex(false, bit_reg.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xA3);
        self.modrm_mem(bit_reg.lo(), base, disp);
    }

    /// `cmovcc r64, r64`
    pub fn cmovcc64(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x40 + cc as u8);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn test_rr64(&mut self, a: Reg, b: Reg) {
        self.rex(true, b.hi(), 0, a.hi());
        self.emit(0x85);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub fn test_rr32(&mut self, a: Reg, b: Reg) {
        self.rex(false, b.hi(), 0, a.hi());
        self.emit(0x85);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub fn test_ri32(&mut self, a: Reg, imm: u32) {
        self.rex(false, 0, 0, a.hi());
        self.emit(0xF7);
        self.modrm_reg(0, a.lo());
        self.emit32(imm);
    }

    pub fn sar_ri32(&mut self, dst: Reg, imm: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(7, dst.lo());
        self.emit(imm);
    }

    pub fn shr_ri32(&mut self, dst: Reg, imm: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(5, dst.lo());
        self.emit(imm);
    }

    pub fn shl_ri32(&mut self, dst: Reg, imm: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(4, dst.lo());
        self.emit(imm);
    }

    pub fn setcc(&mut self, cc: Cc, dst: Reg) {
        if dst as u8 >= 4 {
            self.emit(0x40 | dst.hi());
        } else {
            self.rex(false, 0, 0, dst.hi());
        }
        self.emit(0x0F);
        self.emit(0x90 | (cc as u8));
        self.modrm_reg(0, dst.lo());
    }

    pub fn movzx_rr8_32(&mut self, dst: Reg, src: Reg) {
        if src as u8 >= 4 {
            self.emit(0x40 | (dst.hi() << 2) | src.hi());
        } else {
            self.rex(false, dst.hi(), 0, src.hi());
        }
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn movzx_rr16_32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn movsx_rr16_32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn cmovcc32(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x40 | (cc as u8));
        self.modrm_reg(dst.lo(), src.lo());
    }

    // --- SSE2 MXCSR & 128-bit Vector Ops (Xmm0..Xmm15) ---

    pub fn stmxcsr(&mut self, base: Reg, disp: i32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0x0F);
        self.emit(0xAE);
        self.modrm_mem(3, base, disp);
    }

    pub fn ldmxcsr(&mut self, base: Reg, disp: i32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0x0F);
        self.emit(0xAE);
        self.modrm_mem(2, base, disp);
    }

    pub fn movups_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0x10);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movups_mx(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0x11);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn movups_xm_sib(&mut self, dst: Xmm, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0x10);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn movups_mx_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, src: Xmm) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0x11);
        self.modrm_sib(src.lo(), base, index, scale, disp);
    }

    pub fn movaps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x28);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn movss_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0x10);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movss_mx(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0x11);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn movd_xr32(&mut self, dst: Xmm, src: Reg) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x6E);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn movd_r32x(&mut self, dst: Reg, src: Xmm) {
        self.emit(0x66);
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x7E);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn pand_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xDB);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pandn_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xDF);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn por_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xEB);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pxor_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xEF);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pcmpeqd_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x76);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pcmpgtd_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x66);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn punpckldq_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x62);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn punpckhdq_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x6A);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn psrad_xi(&mut self, dst: Xmm, imm8: u8) {
        self.emit(0x66);
        self.rex(false, 0, 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x72);
        self.modrm_reg(4, dst.lo());
        self.emit(imm8);
    }

    pub fn paddd_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xFE);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn psubd_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xFA);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn addps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x58);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn subps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x5C);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn mulps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x59);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn divss_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x5E);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn sqrtss_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x51);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn maxps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x5F);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn minps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x5D);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn andps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x54);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn andnps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x55);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn orps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x56);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn xorps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x57);
        self.modrm_reg(dst.lo(), src.lo());
    }

    /// The VEX prefix for 128 bits. `v` is the number of the first operand.
    fn vex(&mut self, (pp, map): (u8, u8), r: u8, v: u8, b: u8) {
        let last = (!v & 15) << 3 | pp;
        if map == 1 && b == 0 {
            self.emit(0xC5);
            self.emit((r ^ 1) << 7 | last);
        } else {
            self.emit(0xC4);
            self.emit((r ^ 1) << 7 | 1 << 6 | (b ^ 1) << 5 | map);
            self.emit(last);
        }
    }

    /// Any lanes of `src`. Needs [`Self::avx2`].
    pub fn vpermilps_xxi(&mut self, dst: Xmm, src: Xmm, imm8: u8) {
        self.vex((1, 3), dst.hi(), 0, src.hi());
        self.emit(0x04);
        self.modrm_reg(dst.lo(), src.lo());
        self.emit(imm8);
    }

    /// The lanes of `y` where `mask` has its sign bit, and else those of `x`. Needs
    /// [`Self::avx2`].
    pub fn vblendvps_xxxx(&mut self, dst: Xmm, x: Xmm, y: Xmm, mask: Xmm) {
        self.vex((1, 3), dst.hi(), x.hi() << 3 | x.lo(), y.hi());
        self.emit(0x4A);
        self.modrm_reg(dst.lo(), y.lo());
        self.emit((mask.hi() << 3 | mask.lo()) << 4);
    }

    /// The absolute value of signed lanes. Needs [`Self::avx2`].
    pub fn vpabsd_xx(&mut self, dst: Xmm, src: Xmm) {
        self.vex((1, 2), dst.hi(), 0, src.hi());
        self.emit(0x1E);
        self.modrm_reg(dst.lo(), src.lo());
    }

    /// All lanes from one in memory. Needs [`Self::avx2`].
    pub fn vbroadcastss_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.vex((1, 2), dst.hi(), 0, base.hi());
        self.emit(0x18);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// `x` with those lanes of `y` whose bits are set in `lanes`. Needs [`Self::avx2`].
    pub fn vblendps_xxxi(&mut self, dst: Xmm, x: Xmm, y: Xmm, lanes: u8) {
        self.vex((1, 3), dst.hi(), x.hi() << 3 | x.lo(), y.hi());
        self.emit(0x0C);
        self.modrm_reg(dst.lo(), y.lo());
        self.emit(lanes);
    }

    /// [`Self::vblendps_xxxi`] with lanes from memory.
    pub fn vblendps_xxmi(&mut self, dst: Xmm, x: Xmm, base: Reg, disp: i32, lanes: u8) {
        self.vex((1, 3), dst.hi(), x.hi() << 3 | x.lo(), base.hi());
        self.emit(0x0C);
        self.modrm_mem(dst.lo(), base, disp);
        self.emit(lanes);
    }

    /// `dst = x op y`. Needs [`Self::avx2`].
    pub fn v_xxx(&mut self, op: V, dst: Xmm, x: Xmm, y: Xmm) {
        let (pp, map, code) = op.code();
        let (reg, v) = if op == V::TestSigns { (x, 0) } else { (dst, x.hi() << 3 | x.lo()) };
        self.vex((pp, map), reg.hi(), v, y.hi());
        self.emit(code);
        self.modrm_reg(reg.lo(), y.lo());
    }

    /// `dst = x op [base + disp]`. Needs [`Self::avx2`].
    pub fn v_xxm(&mut self, op: V, dst: Xmm, x: Xmm, base: Reg, disp: i32) {
        let (pp, map, code) = op.code();
        let (reg, v) = if op == V::TestSigns { (x, 0) } else { (dst, x.hi() << 3 | x.lo()) };
        self.vex((pp, map), reg.hi(), v, base.hi());
        self.emit(code);
        self.modrm_mem(reg.lo(), base, disp);
    }

    /// Takes the lanes of `src` whose bits are set in `lanes`. Needs [`Self::sse41`].
    pub fn blendps_xxi(&mut self, dst: Xmm, src: Xmm, lanes: u8) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x3A);
        self.emit(0x0C);
        self.modrm_reg(dst.lo(), src.lo());
        self.emit(lanes);
    }

    pub fn shufps_xxi(&mut self, dst: Xmm, src: Xmm, imm8: u8) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xC6);
        self.modrm_reg(dst.lo(), src.lo());
        self.emit(imm8);
    }

    pub fn cmpltps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xC2);
        self.modrm_reg(dst.lo(), src.lo());
        self.emit(0x01); // LT
    }

    /// Sets the lanes in which the operands are equal.
    pub fn cmpeqps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xC2);
        self.modrm_reg(dst.lo(), src.lo());
        self.emit(0x00);
    }
    /// Sets the lanes in which either operand is a NaN.
    pub fn cmpunordps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xC2);
        self.modrm_reg(dst.lo(), src.lo());
        self.emit(0x03);
    }

    pub fn movmskps_rx(&mut self, dst: Reg, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x50);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn cvtdq2ps_xx(&mut self, dst: Xmm, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x5B);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn cvttps2dq_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x5B);
        self.modrm_reg(dst.lo(), src.lo());
    }
}
