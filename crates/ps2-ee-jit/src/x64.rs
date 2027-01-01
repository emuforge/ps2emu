//! Safe, zero-unsafe 1-pass x86_64 machine-code assembler for `ps2-ee-jit`.
//!
//! Emits compact native x86_64 + SSE2 instructions into a reusable byte buffer
//! that is copied into `forge_jit_memory::CodeMemory`.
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
    S = 0x8,
    Ns = 0x9,
    P = 0xA,
    Np = 0xB,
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

    /// Current emitted byte offset.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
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
        self.labels[label.0].expect("x64 label must be bound before querying offset")
    }

    /// Resolves all label fixups and returns the assembled machine code slice.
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
    fn emit64(&mut self, v: u64) {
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

    /// Emits ModRM (+ SIB if needed) + disp for `[base + disp]`.
    fn modrm_mem(&mut self, reg: u8, base: Reg, disp: i32) {
        let b = base.lo();
        let need_sib = b == 4; // RSP / R12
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

    /// Emits ModRM + SIB (+ disp) for `[base + index * scale + disp]` where
    /// `scale_log2` is `0` (`*1`), `1` (`*2`), `2` (`*4`), or `3` (`*8`).
    /// `index` must not be `Reg::Rsp`.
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

    pub fn jmp_sib(&mut self, base: Reg, index: Reg, scale_log2: u8, disp: i32) {
        self.rex(false, 0, index.hi(), base.hi());
        self.emit(0xFF);
        self.modrm_sib(4, base, index, scale_log2, disp);
    }

    pub fn call_reg(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0xFF);
        self.modrm_reg(2, r.lo());
    }

    pub fn call_mem(&mut self, base: Reg, disp: i32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xFF);
        self.modrm_mem(2, base, disp);
    }

    // --- Moves & immediates ---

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
        if imm == 0 {
            self.xor_rr32(dst, dst);
        } else if imm <= u64::from(u32::MAX) {
            self.mov_ri32(dst, imm as u32);
        } else if (imm as i64) >= i64::from(i32::MIN) && (imm as i64) <= i64::from(i32::MAX) {
            self.rex(true, 0, 0, dst.hi());
            self.emit(0xC7);
            self.modrm_reg(0, dst.lo());
            self.emit32(imm as u32);
        } else {
            self.rex(true, 0, 0, dst.hi());
            self.emit(0xB8 | dst.lo());
            self.emit64(imm);
        }
    }

    pub fn movsxd(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x63);
        self.modrm_reg(dst.lo(), src.lo());
    }

    // --- Memory loads & stores [base + disp] ---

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

    pub fn movsxd_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x63);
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

    pub fn mov_mi64_sext32(&mut self, base: Reg, disp: i32, imm: i32) {
        self.rex(true, 0, 0, base.hi());
        self.emit(0xC7);
        self.modrm_mem(0, base, disp);
        self.emit32(imm as u32);
    }

    pub fn mov_mi8(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC6);
        self.modrm_mem(0, base, disp);
        self.emit(imm);
    }

    pub fn mov_mr8(&mut self, base: Reg, disp: i32, src: Reg) {
        if src as u8 >= 4 {
            self.rex_always(false, src.hi(), 0, base.hi());
        } else {
            self.rex(false, src.hi(), 0, base.hi());
        }
        self.emit(0x88);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn movzx_rm8(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_mem(dst.lo(), base, disp);
    }

    // --- Memory loads & stores [base + index * scale + disp] ---

    pub fn mov_rm64_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.emit(0x8B);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn mov_rm32_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x8B);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn movsxd_rm_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.emit(0x63);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn movzx_rm8_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn movsx_rm8_64_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xBE);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn movzx_rm16_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn movsx_rm16_64_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn mov_mr8_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, src: Reg) {
        if src as u8 >= 4 {
            self.rex_always(false, src.hi(), index.hi(), base.hi());
        } else {
            self.rex(false, src.hi(), index.hi(), base.hi());
        }
        self.emit(0x88);
        self.modrm_sib(src.lo(), base, index, scale, disp);
    }

    pub fn mov_mr16_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, src: Reg) {
        self.emit(0x66);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.modrm_sib(src.lo(), base, index, scale, disp);
    }

    pub fn mov_mr32_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, src: Reg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.modrm_sib(src.lo(), base, index, scale, disp);
    }

    pub fn mov_mr64_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, src: Reg) {
        self.rex(true, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.modrm_sib(src.lo(), base, index, scale, disp);
    }

    // --- SSE2 128-bit loads & stores ---

    pub fn movdqu_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0x6F);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn movdqu_mx(&mut self, base: Reg, disp: i32, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0x7F);
        self.modrm_mem(src.lo(), base, disp);
    }

    pub fn movdqu_xm_sib(&mut self, dst: Xmm, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0x6F);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn movdqu_mx_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0x7F);
        self.modrm_sib(src.lo(), base, index, scale, disp);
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

    pub fn pand_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xDB);
        self.modrm_reg(dst.lo(), src.lo());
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

    pub fn paddw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xFD);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn psubw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xF9);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn paddb_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xFC);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn psubb_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xF8);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn paddsw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xED);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn psubsw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xE9);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn paddsb_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xEC);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn psubsb_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xE8);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn paddusw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xDD);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn psubusw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xD9);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn paddusb_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xDC);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn psubusb_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xD8);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pmaxsw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xEE);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pminsw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xEA);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pcmpgtw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x65);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pcmpgtb_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x64);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pcmpeqw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x75);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pcmpeqb_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x74);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn punpcklwd_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x61);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn punpckhwd_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x69);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn punpcklbw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x60);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn punpckhbw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x68);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn packssdw_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x6B);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn packuswb_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x67);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn psllw_xi(&mut self, dst: Xmm, imm8: u8) {
        self.emit(0x66);
        self.rex(false, 0, 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x71);
        self.modrm_reg(6, dst.lo());
        self.emit(imm8);
    }

    pub fn psrlw_xi(&mut self, dst: Xmm, imm8: u8) {
        self.emit(0x66);
        self.rex(false, 0, 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x71);
        self.modrm_reg(2, dst.lo());
        self.emit(imm8);
    }

    pub fn psraw_xi(&mut self, dst: Xmm, imm8: u8) {
        self.emit(0x66);
        self.rex(false, 0, 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x71);
        self.modrm_reg(4, dst.lo());
        self.emit(imm8);
    }

    pub fn pslld_xi(&mut self, dst: Xmm, imm8: u8) {
        self.emit(0x66);
        self.rex(false, 0, 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x72);
        self.modrm_reg(6, dst.lo());
        self.emit(imm8);
    }

    pub fn psrld_xi(&mut self, dst: Xmm, imm8: u8) {
        self.emit(0x66);
        self.rex(false, 0, 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x72);
        self.modrm_reg(2, dst.lo());
        self.emit(imm8);
    }

    pub fn psrldq_xi(&mut self, dst: Xmm, imm8: u8) {
        self.emit(0x66);
        self.rex(false, 0, 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x73);
        self.modrm_reg(3, dst.lo());
        self.emit(imm8);
    }

    pub fn pshuflw_xxi(&mut self, dst: Xmm, src: Xmm, imm8: u8) {
        self.emit(0xF2);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x70);
        self.modrm_reg(dst.lo(), src.lo());
        self.emit(imm8);
    }

    pub fn pshufhw_xxi(&mut self, dst: Xmm, src: Xmm, imm8: u8) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x70);
        self.modrm_reg(dst.lo(), src.lo());
        self.emit(imm8);
    }

    pub fn pshufd_xxi(&mut self, dst: Xmm, src: Xmm, imm8: u8) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x70);
        self.modrm_reg(dst.lo(), src.lo());
        self.emit(imm8);
    }

    // --- 64-bit & 32-bit ALU ---

    pub fn lea_mem(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x8D);
        self.modrm_mem(dst.lo(), base, disp);
    }

    /// 32-bit `lea dst32, [base + disp]` (zero-extends 32-bit effective address into `dst`).
    pub fn lea_mem32(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x8D);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn add_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x01);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn add_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x01);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn sub_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x29);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn sub_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x29);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn and_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x21);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn or_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x09);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn xor_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x31);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn xor_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x31);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn not_r64(&mut self, r: Reg) {
        self.rex(true, 0, 0, r.hi());
        self.emit(0xF7);
        self.modrm_reg(2, r.lo());
    }

    pub fn neg_r32(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0xF7);
        self.modrm_reg(3, r.lo());
    }

    pub fn or_rr32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x09);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn add_rm32(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x03);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn sub_rm32(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x2B);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn add_rm64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x03);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn sub_rm64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x2B);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn and_rm64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x23);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn or_rm64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x0B);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn xor_rm64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x33);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn cmp_rm64(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x3B);
        self.modrm_mem(dst.lo(), base, disp);
    }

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

    pub fn alu_ri64(&mut self, op_ext: u8, dst: Reg, imm: i32) {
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

    pub fn alu_ri32(&mut self, op_ext: u8, dst: Reg, imm: i32) {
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

    pub fn and_ri32(&mut self, dst: Reg, imm: u32) {
        self.alu_ri32(4, dst, imm as i32);
    }

    pub fn or_ri32(&mut self, dst: Reg, imm: u32) {
        self.alu_ri32(1, dst, imm as i32);
    }

    pub fn xor_ri32(&mut self, dst: Reg, imm: u32) {
        self.alu_ri32(6, dst, imm as i32);
    }

    pub fn test_rr32(&mut self, a: Reg, b: Reg) {
        self.rex(false, b.hi(), 0, a.hi());
        self.emit(0x85);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub fn and_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(4, dst, imm);
    }

    pub fn or_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(1, dst, imm);
    }

    pub fn xor_ri64(&mut self, dst: Reg, imm: i32) {
        self.alu_ri64(6, dst, imm);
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

    pub fn cmp_ri64(&mut self, a: Reg, imm: i32) {
        self.alu_ri64(7, a, imm);
    }

    pub fn cmp_ri32(&mut self, a: Reg, imm: i32) {
        self.alu_ri32(7, a, imm);
    }

    pub fn cmp_mr32_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, src: Reg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x39);
        self.modrm_sib(src.lo(), base, index, scale, disp);
    }

    pub fn cmp_mi32(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0x81);
        self.modrm_mem(7, base, disp);
        self.emit32(imm);
    }

    pub fn test_rr64(&mut self, a: Reg, b: Reg) {
        self.rex(true, b.hi(), 0, a.hi());
        self.emit(0x85);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub fn test_ri32(&mut self, a: Reg, imm: u32) {
        self.rex(false, 0, 0, a.hi());
        self.emit(0xF7);
        self.modrm_reg(0, a.lo());
        self.emit32(imm);
    }

    pub fn test_mi32(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xF7);
        self.modrm_mem(0, base, disp);
        self.emit32(imm);
    }

    pub fn and_mi32(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0x81);
        self.modrm_mem(4, base, disp);
        self.emit32(imm);
    }

    /// 32-bit `lea dst, [base + index + disp]`.
    pub fn lea_sib32(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x8D);
        self.modrm_sib(dst.lo(), base, index, 0, disp);
    }

    /// `imm` is sign-extended.
    pub fn test_ri64(&mut self, a: Reg, imm: i32) {
        self.rex(true, 0, 0, a.hi());
        self.emit(0xF7);
        self.modrm_reg(0, a.lo());
        self.emit32(imm as u32);
    }

    pub fn test_mi8(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xF6);
        self.modrm_mem(0, base, disp);
        self.emit(imm);
    }

    /// `cmp byte [base + index << scale + disp], imm8`.
    pub fn cmp_mi8_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, imm: u8) {
        self.rex(false, 0, index.hi(), base.hi());
        self.emit(0x80);
        self.modrm_sib(7, base, index, scale, disp);
        self.emit(imm);
    }

    pub fn cmp_mi16_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, imm: i8) {
        self.emit(0x66);
        self.rex(false, 0, index.hi(), base.hi());
        self.emit(0x83);
        self.modrm_sib(7, base, index, scale, disp);
        self.emit(imm as u8);
    }

    /// `bt [base + disp], bit_reg` (sets CF to bit `bit_reg` in bitmap at `[base + disp]`).
    pub fn bt_mr64(&mut self, base: Reg, disp: i32, bit_reg: Reg) {
        self.rex(true, bit_reg.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xA3);
        self.modrm_mem(bit_reg.lo(), base, disp);
    }

    /// `bt word_reg, bit_reg` (sets CF to bit `bit_reg & 63` in `word_reg`).
    pub fn bt_rr64(&mut self, word_reg: Reg, bit_reg: Reg) {
        self.rex(true, bit_reg.hi(), 0, word_reg.hi());
        self.emit(0x0F);
        self.emit(0xA3);
        self.modrm_reg(bit_reg.lo(), word_reg.lo());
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

    pub fn cmovcc32(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x40 | (cc as u8));
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn cmovcc64(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x40 | (cc as u8));
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn cdq(&mut self) {
        self.emit(0x99);
    }

    pub fn idiv_r32(&mut self, divisor: Reg) {
        self.rex(false, 0, 0, divisor.hi());
        self.emit(0xF7);
        self.modrm_reg(7, divisor.lo());
    }

    pub fn div_r32(&mut self, divisor: Reg) {
        self.rex(false, 0, 0, divisor.hi());
        self.emit(0xF7);
        self.modrm_reg(6, divisor.lo());
    }

    pub fn imul_rr64(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xAF);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn div_r64(&mut self, divisor: Reg) {
        self.rex(true, 0, 0, divisor.hi());
        self.emit(0xF7);
        self.modrm_reg(6, divisor.lo());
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

    pub fn shr_ri64(&mut self, dst: Reg, imm: u8) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(5, dst.lo());
        self.emit(imm);
    }

    pub fn sar_ri64(&mut self, dst: Reg, imm: u8) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(7, dst.lo());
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

    pub fn shl_cl64(&mut self, dst: Reg) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm_reg(4, dst.lo());
    }

    pub fn shr_cl64(&mut self, dst: Reg) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm_reg(5, dst.lo());
    }

    pub fn sar_cl64(&mut self, dst: Reg) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm_reg(7, dst.lo());
    }

    // --- SSE2 Vector Floating-Point Ops (for inline VU0 COP2 macro mode & COP1 FPRs) ---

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

    pub fn movss_xm_sib(&mut self, dst: Xmm, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0x10);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    pub fn movss_mx_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0x11);
        self.modrm_sib(src.lo(), base, index, scale, disp);
    }

    pub fn movd_xr(&mut self, dst: Xmm, src: Reg) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x6E);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn movd_rx(&mut self, dst: Reg, src: Xmm) {
        self.emit(0x66);
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x7E);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn movq_xr(&mut self, dst: Xmm, src: Reg) {
        self.emit(0x66);
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x6E);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn movq_rx(&mut self, dst: Reg, src: Xmm) {
        self.emit(0x66);
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x0F);
        self.emit(0x7E);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub fn ucomiss_xm(&mut self, a: Xmm, base: Reg, disp: i32) {
        self.rex(false, a.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0x2E);
        self.modrm_mem(a.lo(), base, disp);
    }

    pub fn ucomiss_xx(&mut self, a: Xmm, b: Xmm) {
        self.rex(false, a.hi(), 0, b.hi());
        self.emit(0x0F);
        self.emit(0x2E);
        self.modrm_reg(a.lo(), b.lo());
    }

    pub fn addss_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x58);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn addss_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0x58);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn subss_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x5C);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn subss_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0x5C);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn mulss_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x59);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn mulss_xm(&mut self, dst: Xmm, base: Reg, disp: i32) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0x59);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn cvtss2sd_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x5A);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn cvtsd2ss_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0xF2);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x5A);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn divsd_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0xF2);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x5E);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn sqrtsd_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0xF2);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x51);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn cvtsi2ss_xr(&mut self, dst: Xmm, src: Reg) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x2A);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn cvttss2si_rx(&mut self, dst: Reg, src: Xmm) {
        self.emit(0xF3);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x2C);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn pandn_xx(&mut self, dst: Xmm, src: Xmm) {
        self.emit(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xDF);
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

    pub fn shufps_xxi(&mut self, dst: Xmm, src: Xmm, imm8: u8) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0xC6);
        self.modrm_reg(dst.lo(), src.lo());
        self.emit(imm8);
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

    pub fn movmskps_rx(&mut self, dst: Reg, src: Xmm) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x50);
        self.modrm_reg(dst.lo(), src.lo());
    }

    pub fn movzx_rm16(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm_mem(dst.lo(), base, disp);
    }

    pub fn mov_mr16(&mut self, base: Reg, disp: i32, src: Reg) {
        self.emit(0x66);
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.modrm_mem(src.lo(), base, disp);
    }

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
}
