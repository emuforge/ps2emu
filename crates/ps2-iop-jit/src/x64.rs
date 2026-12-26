//! Safe, zero-unsafe 1-pass x86_64 machine-code assembler for `ps2-iop-jit`.
#![forbid(unsafe_code)]
#![allow(dead_code)]

/// x86_64 general-purpose registers in hardware encoding order (`0..=15`).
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

/// x86_64 condition codes (`0x0..=0xF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cc {
    O = 0x0,
    No = 0x1,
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

/// One-pass x86_64 machine-code buffer.
pub struct Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl Asm {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(4096),
            labels: Vec::with_capacity(64),
            fixups: Vec::with_capacity(64),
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

    pub fn finish(&mut self) -> &[u8] {
        for f in &self.fixups {
            let target = self.labels[f.label.0].expect("unbound x64 label");
            let rel = (target as isize) - ((f.offset + 4) as isize);
            let disp = i32::try_from(rel).expect("x64 rel32 overflow");
            self.buf[f.offset..f.offset + 4].copy_from_slice(&disp.to_le_bytes());
        }
        &self.buf
    }

    #[inline(always)]
    fn emit(&mut self, b: u8) {
        self.buf.push(b);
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
    fn rex_always(&mut self, w: bool, r: u8, x: u8, b: u8) {
        self.emit(0x40 | (u8::from(w) << 3) | (r << 2) | (x << 1) | b);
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

    // --- Control flow & stack ---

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

    pub fn jmp_sib(&mut self, base: Reg, index: Reg, scale_log2: u8, disp: i32) {
        self.rex(false, 0, index.hi(), base.hi());
        self.emit(0xFF);
        self.modrm_sib(4, base, index, scale_log2, disp);
    }

    pub fn call_mem(&mut self, base: Reg, disp: i32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xFF);
        self.modrm_mem(2, base, disp);
    }

    // --- Moves ---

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

    pub fn mov_mi32(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC7);
        self.modrm_mem(0, base, disp);
        self.emit32(imm);
    }

    pub fn mov_mi8(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC6);
        self.modrm_mem(0, base, disp);
        self.emit(imm);
    }

    // --- Indexed RAM loads/stores (`[base + index]`) ---

    pub fn mov_rm32_sib(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x8B);
        self.modrm_sib(dst.lo(), base, index, 0, 0);
    }

    pub fn movzx_rm8_sib(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_sib(dst.lo(), base, index, 0, 0);
    }

    pub fn movsx_rm8_sib(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xBE);
        self.modrm_sib(dst.lo(), base, index, 0, 0);
    }

    pub fn movzx_rm16_sib(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm_sib(dst.lo(), base, index, 0, 0);
    }

    pub fn movsx_rm16_sib(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.modrm_sib(dst.lo(), base, index, 0, 0);
    }

    pub fn mov_mr32_sib(&mut self, base: Reg, index: Reg, src: Reg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.modrm_sib(src.lo(), base, index, 0, 0);
    }

    pub fn mov_mr16_sib(&mut self, base: Reg, index: Reg, src: Reg) {
        self.emit(0x66);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.modrm_sib(src.lo(), base, index, 0, 0);
    }

    pub fn mov_mr8_sib(&mut self, base: Reg, index: Reg, src: Reg) {
        if src as u8 >= 4 && src as u8 <= 7 {
            self.rex_always(false, src.hi(), index.hi(), base.hi());
        } else {
            self.rex(false, src.hi(), index.hi(), base.hi());
        }
        self.emit(0x88);
        self.modrm_sib(src.lo(), base, index, 0, 0);
    }

    pub fn lea_mem(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x8D);
        self.modrm_mem(dst.lo(), base, disp);
    }

    // --- 32-bit & 64-bit ALU ---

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

    pub fn not_r32(&mut self, dst: Reg) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xF7);
        self.modrm_reg(2, dst.lo());
    }

    fn alu_ri32(&mut self, ext: u8, dst: Reg, imm: i32) {
        self.rex(false, 0, 0, dst.hi());
        if let Ok(i8v) = i8::try_from(imm) {
            self.emit(0x83);
            self.modrm_reg(ext, dst.lo());
            self.emit(i8v as u8);
        } else {
            self.emit(0x81);
            self.modrm_reg(ext, dst.lo());
            self.emit32(imm as u32);
        }
    }

    pub fn add_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri32(0, dst, imm);
    }

    pub fn or_ri32(&mut self, dst: Reg, imm: u32) {
        self.alu_ri32(1, dst, imm as i32);
    }

    pub fn and_ri32(&mut self, dst: Reg, imm: u32) {
        self.alu_ri32(4, dst, imm as i32);
    }

    pub fn xor_ri32(&mut self, dst: Reg, imm: u32) {
        self.alu_ri32(6, dst, imm as i32);
    }

    pub fn cmp_ri32(&mut self, dst: Reg, imm: i32) {
        self.alu_ri32(7, dst, imm);
    }

    pub fn add_ri64(&mut self, dst: Reg, imm: i32) {
        self.rex(true, 0, 0, dst.hi());
        if let Ok(i8v) = i8::try_from(imm) {
            self.emit(0x83);
            self.modrm_reg(0, dst.lo());
            self.emit(i8v as u8);
        } else {
            self.emit(0x81);
            self.modrm_reg(0, dst.lo());
            self.emit32(imm as u32);
        }
    }

    pub fn sub_ri64(&mut self, dst: Reg, imm: i32) {
        self.rex(true, 0, 0, dst.hi());
        if let Ok(i8v) = i8::try_from(imm) {
            self.emit(0x83);
            self.modrm_reg(5, dst.lo());
            self.emit(i8v as u8);
        } else {
            self.emit(0x81);
            self.modrm_reg(5, dst.lo());
            self.emit32(imm as u32);
        }
    }

    pub fn cmp_rr32(&mut self, a: Reg, b: Reg) {
        self.rex(false, b.hi(), 0, a.hi());
        self.emit(0x39);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub fn cmp_rr64(&mut self, a: Reg, b: Reg) {
        self.rex(true, b.hi(), 0, a.hi());
        self.emit(0x39);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub fn cmp_mr32_sib(&mut self, base: Reg, index: Reg, src: Reg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x39);
        self.modrm_sib(src.lo(), base, index, 0, 0);
    }

    pub fn cmp_mi32(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0x81);
        self.modrm_mem(7, base, disp);
        self.emit32(imm);
    }

    pub fn test_ri32(&mut self, a: Reg, imm: u32) {
        self.rex(false, 0, 0, a.hi());
        self.emit(0xF7);
        self.modrm_reg(0, a.lo());
        self.emit32(imm);
    }

    pub fn test_rr32(&mut self, a: Reg, b: Reg) {
        self.rex(false, b.hi(), 0, a.hi());
        self.emit(0x85);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub fn bt_mr64(&mut self, base: Reg, disp: i32, bit_reg: Reg) {
        self.rex(true, bit_reg.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xA3);
        self.modrm_mem(bit_reg.lo(), base, disp);
    }

    pub fn bts_mr64(&mut self, base: Reg, disp: i32, bit_reg: Reg) {
        self.rex(true, bit_reg.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xAB);
        self.modrm_mem(bit_reg.lo(), base, disp);
    }

    pub fn setcc(&mut self, cc: Cc, dst: Reg) {
        if dst as u8 >= 4 {
            self.rex_always(false, 0, 0, dst.hi());
        } else {
            self.rex(false, 0, 0, dst.hi());
        }
        self.emit(0x0F);
        self.emit(0x90 | (cc as u8));
        self.modrm_reg(0, dst.lo());
    }

    pub fn movzx_rr8_32(&mut self, dst: Reg, src: Reg) {
        if src as u8 >= 4 {
            self.rex_always(false, dst.hi(), 0, src.hi());
        } else {
            self.rex(false, dst.hi(), 0, src.hi());
        }
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn cmovcc64(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x40 | (cc as u8));
        self.modrm_reg(dst.lo(), src.lo());
    }

    // --- Multiply ---

    /// Signed 32x32 -> 64-bit `EDX:EAX = EAX * src`.
    pub fn imul_r32(&mut self, src: Reg) {
        self.rex(false, 0, 0, src.hi());
        self.emit(0xF7);
        self.modrm_reg(5, src.lo());
    }

    /// Unsigned 32x32 -> 64-bit `EDX:EAX = EAX * src`.
    pub fn mul_r32(&mut self, src: Reg) {
        self.rex(false, 0, 0, src.hi());
        self.emit(0xF7);
        self.modrm_reg(4, src.lo());
    }

    // --- Shifts ---

    pub fn shl_ri32(&mut self, dst: Reg, imm: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(4, dst.lo());
        self.emit(imm);
    }

    pub fn shr_ri32(&mut self, dst: Reg, imm: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(5, dst.lo());
        self.emit(imm);
    }

    pub fn sar_ri32(&mut self, dst: Reg, imm: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(7, dst.lo());
        self.emit(imm);
    }

    pub fn shl_ri64(&mut self, dst: Reg, imm: u8) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(4, dst.lo());
        self.emit(imm);
    }

    pub fn shl_cl32(&mut self, dst: Reg) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm_reg(4, dst.lo());
    }

    pub fn shr_cl32(&mut self, dst: Reg) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm_reg(5, dst.lo());
    }

    pub fn sar_cl32(&mut self, dst: Reg) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm_reg(7, dst.lo());
    }
}
