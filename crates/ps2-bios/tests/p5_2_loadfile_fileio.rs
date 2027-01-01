//! Unit tests for Phase 5 Wave P5-2 (`HOM-3226`):
//! - Multi-`R_MIPS_HI16` (paired consecutive + orphaned) relocation in `emit_elf32_relocate_subroutine`
//! - `IOMAN 06h` multi-sector direct reads and 2048-byte private sector cache
//! - `FILEIO` legacy offset-8 `fioOpen`, `fno=0xFF` (`send=0`), retail async `fioRead`/`fioClose`,
//!   and `fioDopen`/`fioDread`/`fioDclose` (`fno=0x09..0x0B`)
//! - `SIFCMD` null/out-of-range RPC server guard, `SIFCMD 1Dh` (`sceSifSendCmdIntr`),
//!   and `MODLOAD 16h`/`1Ch`/`1Dh`
//! - Digitless `UDNL` `IOPRP.IMG` handling in `SIF_CMD_RESET` (space- and NUL-delimited)

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use ps2_bios::iop_kernel::{
    build_fileio_irx, build_ioman_irx, build_modload_irx, build_sifcmd_irx,
};
use ps2_bios::iop_state::{
    IOP_DMA_DICR2, IOP_DMA_SIF0, IOP_DMA_SIF1, IOP_RAM_SIZE, IOP_SIF_MSCOM, IOP_SIF1_RECV_ADDR,
    STATE_CDVD_READ_FN, STATE_CDVD_SEARCH_FN, STATE_FIO_INTR_DATA, STATE_INTR_DEPTH,
    STATE_IOMAN_CD_CACHED_LBA, STATE_IOMAN_FDS, STATE_IOP_RP_VERSION, STATE_LC_EXPORT_HEAD,
    STATE_REBOOT_CMD, STATE_SIF_EE_RECV, STATE_SIF_IOP_RECV, STATE_SIF0_TAG_BUF,
    emit_elf32_relocate_subroutine,
};
use ps2_bios::irx::{
    EXPORT_MAGIC, IMPORT_MAGIC, R_MIPS_26, R_MIPS_32, R_MIPS_HI16, R_MIPS_LO16, relocate_irx_elf,
};
use ps2_bios::mips::{Assembler, reg};
use ps2_bios::sif_rpc::{SIF_CMD_FIO, SIF_CMD_RESET, SIF_CMD_RPC_CALL, SIF_CMD_RPC_END};

const HALT_PC: u32 = 0x001F_FFF0;

type TrapFn = Box<dyn FnMut(&mut MiniIopVm)>;
type LoadedIrx = (u32, BTreeMap<u16, u32>, BTreeMap<(String, u16), u32>);
type DmaRecord = (u32, u32, Vec<u8>);

/// Minimal R3000A (MIPS I) interpreter for testing assembled IOP firmware
/// routines and IRX modules with accurate branch-delay and load-delay timing.
struct MiniIopVm {
    ram: Vec<u8>,
    gpr: [u32; 32],
    cop0_sr: u32,
    pc: u32,
    hi: u32,
    lo: u32,
    /// Optional trap handlers keyed by exact physical PC (`0x001E_xxxx`).
    traps: BTreeMap<u32, TrapFn>,
    /// Recorded SIF0 DMA writes (`(iop_src, ee_dst, bytes, ee_tag_word0)`).
    sif0_transfers: Vec<(u32, u32, Vec<u8>, u32)>,
    /// Mock `IOP_SIF_MSCOM` value.
    mscom: u32,
    /// Mock `IOP_DMA_DICR2` value.
    dicr2: u32,
}

impl MiniIopVm {
    fn new() -> Self {
        let mut vm = Self {
            ram: vec![0u8; IOP_RAM_SIZE as usize],
            gpr: [0; 32],
            cop0_sr: 1, // IEc = 1
            pc: HALT_PC,
            hi: 0,
            lo: 0,
            traps: BTreeMap::new(),
            sif0_transfers: Vec::new(),
            mscom: 0x0008_4000,
            dicr2: 0,
        };
        vm.gpr[reg::SP as usize] = 0x001E_0000;
        vm
    }

    fn write_u8(&mut self, addr: u32, v: u8) {
        let p = (addr & 0x001F_FFFF) as usize;
        self.ram[p] = v;
    }

    fn read_u8(&self, addr: u32) -> u8 {
        let p = (addr & 0x001F_FFFF) as usize;
        self.ram[p]
    }

    fn write_u16(&mut self, addr: u32, v: u16) {
        let p = (addr & 0x001F_FFFF) as usize;
        self.ram[p..p + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn read_u16(&self, addr: u32) -> u16 {
        let p = (addr & 0x001F_FFFF) as usize;
        u16::from_le_bytes(self.ram[p..p + 2].try_into().unwrap())
    }

    fn write_u32(&mut self, addr: u32, v: u32) {
        let phys = addr & 0x1FFF_FFFF;
        if phys == (IOP_DMA_SIF0 & 0x1FFF_FFFF) + 8 {
            // SIF0 ch 9 CHCR write: if START (bit 24) set, consume the 2-tag chain.
            if (v & 0x0100_0000) != 0 {
                let tag0_addr = self.read_u32(STATE_SIF0_TAG_BUF as u32) & 0x001F_FFFF;
                let ee_tag_w0 = self.read_u32(tag0_addr);
                let ee_dst = self.read_u32(tag0_addr + 4);
                let iop_src = self.read_u32(STATE_SIF0_TAG_BUF as u32 + 8) & 0x001F_FFFF;
                let words = self.read_u32(STATE_SIF0_TAG_BUF as u32 + 12) & 0x00FF_FFFF;
                let byte_len = (words as usize) * 4;
                let payload = self.ram[iop_src as usize..iop_src as usize + byte_len].to_vec();
                self.sif0_transfers.push((iop_src, ee_dst, payload, ee_tag_w0));
            }
            return;
        }
        if phys == (IOP_DMA_DICR2 & 0x1FFF_FFFF) {
            self.dicr2 &= !(v & 0xFF00_0000);
            return;
        }
        if phys >= 0x1F80_0000 {
            return;
        }
        let p = (addr & 0x001F_FFFF) as usize;
        self.ram[p..p + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn read_u32(&self, addr: u32) -> u32 {
        let phys = addr & 0x1FFF_FFFF;
        if phys == (IOP_DMA_SIF0 & 0x1FFF_FFFF) + 8 {
            return 0; // SIF0 always immediately idle
        }
        if phys == (IOP_DMA_SIF1 & 0x1FFF_FFFF) + 8 {
            return 0; // SIF1 idle
        }
        if phys == (IOP_DMA_DICR2 & 0x1FFF_FFFF) {
            return self.dicr2;
        }
        if phys == (IOP_SIF_MSCOM & 0x1FFF_FFFF) {
            return self.mscom;
        }
        if phys >= 0x1F80_0000 {
            return 0;
        }
        let p = (addr & 0x001F_FFFF) as usize;
        u32::from_le_bytes(self.ram[p..p + 4].try_into().unwrap())
    }

    fn write_bytes(&mut self, addr: u32, data: &[u8]) {
        let p = (addr & 0x001F_FFFF) as usize;
        self.ram[p..p + data.len()].copy_from_slice(data);
    }

    /// Installs a Rust host trap at `addr` (emits `jr $ra; nop` as fallback) so
    /// when execution reaches `addr`, `f` runs and returns to `$ra`.
    fn install_trap<F: FnMut(&mut MiniIopVm) + 'static>(&mut self, addr: u32, f: F) {
        self.traps.insert(addr, Box::new(f));
        self.write_u32(addr, 0x03E0_0008); // jr $ra
        self.write_u32(addr + 4, 0);
    }

    /// Relocates an IRX at `base`, loads it into RAM, and returns `(entry, exports, import_stubs)`.
    /// `exports` maps export index -> function address; `import_stubs` maps `(lib_name, idx) -> stub_addr`.
    fn load_irx(&mut self, elf: &[u8], base: u32) -> LoadedIrx {
        let rel = relocate_irx_elf(elf, base).expect("IRX relocates");
        self.write_bytes(base, &rel.image);

        let mut exports = BTreeMap::new();
        let mut imports = BTreeMap::new();
        let mut off = 0usize;
        while off + 20 <= rel.image.len() {
            let magic = u32::from_le_bytes(rel.image[off..off + 4].try_into().unwrap());
            if magic == EXPORT_MAGIC {
                let mut idx = 0u16;
                let mut cur = off + 20;
                while cur + 4 <= rel.image.len() {
                    let fn_ptr = u32::from_le_bytes(rel.image[cur..cur + 4].try_into().unwrap());
                    if fn_ptr == 0 {
                        break;
                    }
                    exports.insert(idx, fn_ptr);
                    idx += 1;
                    cur += 4;
                }
            } else if magic == IMPORT_MAGIC {
                let raw_name = &rel.image[off + 12..off + 20];
                let end = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
                let name = String::from_utf8_lossy(&raw_name[..end]).into_owned();
                let mut cur = off + 20;
                while cur + 8 <= rel.image.len() {
                    let w0 = u32::from_le_bytes(rel.image[cur..cur + 4].try_into().unwrap());
                    let w1 = u32::from_le_bytes(rel.image[cur + 4..cur + 8].try_into().unwrap());
                    if w0 == 0 && w1 == 0 {
                        break;
                    }
                    // Import stub is `jr $ra` (0x03E0_0008), `addiu $zero, $zero, idx` (0x2400_xxxx).
                    if w0 == 0x03E0_0008 && (w1 >> 16) == 0x2400 {
                        let idx = (w1 & 0xFFFF) as u16;
                        imports.insert((name.clone(), idx), base + cur as u32);
                    }
                    cur += 8;
                }
            }
            off += 4;
        }
        (rel.entry_addr, exports, imports)
    }

    /// Patches an IRX import stub (`stub_addr`) to jump (`j target; nop`) to `target`.
    fn patch_stub(&mut self, stub_addr: u32, target: u32) {
        let j_insn = 0x0800_0000 | ((target >> 2) & 0x03FF_FFFF);
        self.write_u32(stub_addr, j_insn);
        self.write_u32(stub_addr + 4, 0);
    }

    fn call(&mut self, entry: u32, args: &[u32], max_steps: usize) -> u32 {
        assert!(args.len() <= 8);
        for (i, &val) in args.iter().take(4).enumerate() {
            self.gpr[reg::A0 as usize + i] = val;
        }
        if args.len() > 4 {
            let sp = self.gpr[reg::SP as usize];
            for (i, &val) in args.iter().enumerate().skip(4) {
                self.write_u32(sp + (i as u32) * 4, val);
            }
        }
        self.gpr[reg::RA as usize] = HALT_PC;
        self.pc = entry;
        let mut next_pc = entry.wrapping_add(4);

        for step in 0..max_steps {
            if self.pc == HALT_PC {
                return self.gpr[reg::V0 as usize];
            }
            assert!(
                self.pc >= 0x0000_0200 && self.pc < IOP_RAM_SIZE,
                "invalid IOP PC 0x{:08X} at step {step}",
                self.pc
            );
            if let Some(mut f) = self.traps.remove(&self.pc) {
                f(self);
                self.traps.insert(self.pc, f);
                self.pc = self.gpr[reg::RA as usize];
                next_pc = self.pc.wrapping_add(4);
                continue;
            }
            let insn = self.read_u32(self.pc);
            let cur_pc = self.pc;
            let delay_pc = next_pc;
            let mut branch_target = delay_pc.wrapping_add(4);

            let op = insn >> 26;
            let rs = ((insn >> 21) & 0x1F) as usize;
            let rt = ((insn >> 16) & 0x1F) as usize;
            let rd = ((insn >> 11) & 0x1F) as usize;
            let shamt = (insn >> 6) & 0x1F;
            let funct = insn & 0x3F;
            let imm = (insn & 0xFFFF) as u16;
            let simm = imm as i16 as i32;

            match op {
                0x00 => match funct {
                    0x00 => self.gpr[rd] = self.gpr[rt] << shamt, // sll
                    0x02 => self.gpr[rd] = self.gpr[rt] >> shamt, // srl
                    0x03 => self.gpr[rd] = ((self.gpr[rt] as i32) >> shamt) as u32, // sra
                    0x04 => self.gpr[rd] = self.gpr[rt] << (self.gpr[rs] & 0x1F), // sllv
                    0x06 => self.gpr[rd] = self.gpr[rt] >> (self.gpr[rs] & 0x1F), // srlv
                    0x08 => branch_target = self.gpr[rs],         // jr
                    0x09 => {
                        let target = self.gpr[rs];
                        self.gpr[rd] = cur_pc.wrapping_add(8);
                        branch_target = target;
                    } // jalr
                    0x10 => self.gpr[rd] = self.hi,
                    0x12 => self.gpr[rd] = self.lo,
                    0x18 => {
                        let p = (self.gpr[rs] as i32 as i64) * (self.gpr[rt] as i32 as i64);
                        self.lo = p as u32;
                        self.hi = (p >> 32) as u32;
                    }
                    0x19 => {
                        let p = (self.gpr[rs] as u64) * (self.gpr[rt] as u64);
                        self.lo = p as u32;
                        self.hi = (p >> 32) as u32;
                    }
                    0x1B => {
                        if let Some(q) = self.gpr[rs].checked_div(self.gpr[rt]) {
                            self.lo = q;
                            self.hi = self.gpr[rs] % self.gpr[rt];
                        }
                    }
                    0x20 | 0x21 => self.gpr[rd] = self.gpr[rs].wrapping_add(self.gpr[rt]),
                    0x22 | 0x23 => self.gpr[rd] = self.gpr[rs].wrapping_sub(self.gpr[rt]),
                    0x24 => self.gpr[rd] = self.gpr[rs] & self.gpr[rt],
                    0x25 => self.gpr[rd] = self.gpr[rs] | self.gpr[rt],
                    0x26 => self.gpr[rd] = self.gpr[rs] ^ self.gpr[rt],
                    0x27 => self.gpr[rd] = !(self.gpr[rs] | self.gpr[rt]),
                    0x2A => self.gpr[rd] = u32::from((self.gpr[rs] as i32) < (self.gpr[rt] as i32)),
                    0x2B => self.gpr[rd] = u32::from(self.gpr[rs] < self.gpr[rt]),
                    _ => panic!("unhandled SPECIAL funct 0x{funct:02X} at 0x{cur_pc:08X}"),
                },
                0x01 => {
                    let take = match rt {
                        0x00 => (self.gpr[rs] as i32) < 0,  // bltz
                        0x01 => (self.gpr[rs] as i32) >= 0, // bgez
                        0x10 => {
                            self.gpr[31] = cur_pc.wrapping_add(8);
                            (self.gpr[rs] as i32) < 0
                        }
                        0x11 => {
                            self.gpr[31] = cur_pc.wrapping_add(8);
                            (self.gpr[rs] as i32) >= 0
                        }
                        _ => panic!("unhandled REGIMM rt=0x{rt:02X} at 0x{cur_pc:08X}"),
                    };
                    if take {
                        branch_target = delay_pc.wrapping_add((simm << 2) as u32);
                    }
                }
                0x02 => {
                    branch_target = (delay_pc & 0xF000_0000) | ((insn & 0x03FF_FFFF) << 2);
                }
                0x03 => {
                    self.gpr[31] = cur_pc.wrapping_add(8);
                    branch_target = (delay_pc & 0xF000_0000) | ((insn & 0x03FF_FFFF) << 2);
                }
                0x04 => {
                    if self.gpr[rs] == self.gpr[rt] {
                        branch_target = delay_pc.wrapping_add((simm << 2) as u32);
                    }
                }
                0x05 => {
                    if self.gpr[rs] != self.gpr[rt] {
                        branch_target = delay_pc.wrapping_add((simm << 2) as u32);
                    }
                }
                0x06 => {
                    if (self.gpr[rs] as i32) <= 0 {
                        branch_target = delay_pc.wrapping_add((simm << 2) as u32);
                    }
                }
                0x07 => {
                    if (self.gpr[rs] as i32) > 0 {
                        branch_target = delay_pc.wrapping_add((simm << 2) as u32);
                    }
                }
                0x08 | 0x09 => self.gpr[rt] = self.gpr[rs].wrapping_add(simm as u32),
                0x0A => self.gpr[rt] = u32::from((self.gpr[rs] as i32) < simm),
                0x0B => self.gpr[rt] = u32::from(self.gpr[rs] < (simm as u32)),
                0x0C => self.gpr[rt] = self.gpr[rs] & u32::from(imm),
                0x0D => self.gpr[rt] = self.gpr[rs] | u32::from(imm),
                0x0E => self.gpr[rt] = self.gpr[rs] ^ u32::from(imm),
                0x0F => self.gpr[rt] = u32::from(imm) << 16,
                0x10 => match rs {
                    0x00 => self.gpr[rt] = self.cop0_sr, // mfc0
                    0x04 => self.cop0_sr = self.gpr[rt], // mtc0
                    _ => panic!("unhandled COP0 rs=0x{rs:02X} at 0x{cur_pc:08X}"),
                },
                0x20 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    self.gpr[rt] = self.read_u8(a) as i8 as i32 as u32;
                }
                0x21 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    self.gpr[rt] = self.read_u16(a) as i16 as i32 as u32;
                }
                0x23 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    self.gpr[rt] = self.read_u32(a);
                }
                0x24 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    self.gpr[rt] = u32::from(self.read_u8(a));
                }
                0x25 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    self.gpr[rt] = u32::from(self.read_u16(a));
                }
                0x28 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    self.write_u8(a, self.gpr[rt] as u8);
                }
                0x29 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    self.write_u16(a, self.gpr[rt] as u16);
                }
                0x2B => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    self.write_u32(a, self.gpr[rt]);
                }
                _ => panic!("unhandled opcode 0x{op:02X} (insn 0x{insn:08X}) at 0x{cur_pc:08X}"),
            }
            self.gpr[0] = 0;
            self.pc = delay_pc;
            next_pc = branch_target;
        }
        panic!("VM exceeded {max_steps} steps at PC=0x{:08X}", self.pc);
    }
}

/// Builds a minimal synthetic ELF32 relocatable IRX containing a `.text` section
/// with `code_words` and a single `SHT_REL` section with `rels` (`(offset, rel_type)`).
fn build_synthetic_rel_elf(code_words: &[u32], rels: &[(u32, u8)]) -> Vec<u8> {
    let ehdr_size = 52usize;
    let phdr_size = 32usize;
    let shdr_size = 40usize;
    let text_off = ehdr_size + phdr_size;
    let text_len = code_words.len() * 4;
    let rel_off = text_off + text_len;
    let rel_len = rels.len() * 8;
    let shoff = rel_off + rel_len;
    let total = shoff + 3 * shdr_size;
    let mut elf = vec![0u8; total];

    // ELF32 header (`ET_SCE_IOPRELEXEC = 0xFF80`).
    elf[0..4].copy_from_slice(b"\x7FELF");
    elf[4] = 1; // ELFCLASS32
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&0xFF80u16.to_le_bytes());
    elf[18..20].copy_from_slice(&8u16.to_le_bytes()); // EM_MIPS
    elf[28..32].copy_from_slice(&(ehdr_size as u32).to_le_bytes()); // e_phoff
    elf[32..36].copy_from_slice(&(shoff as u32).to_le_bytes()); // e_shoff
    elf[40..42].copy_from_slice(&(ehdr_size as u16).to_le_bytes());
    elf[42..44].copy_from_slice(&(phdr_size as u16).to_le_bytes());
    elf[44..46].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
    elf[46..48].copy_from_slice(&(shdr_size as u16).to_le_bytes());
    elf[48..50].copy_from_slice(&3u16.to_le_bytes()); // e_shnum (null, .text, .rel.text)

    // PT_LOAD program header.
    let ph = ehdr_size;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[ph + 4..ph + 8].copy_from_slice(&(text_off as u32).to_le_bytes());
    elf[ph + 16..ph + 20].copy_from_slice(&(text_len as u32).to_le_bytes());
    elf[ph + 20..ph + 24].copy_from_slice(&(text_len as u32).to_le_bytes());

    for (i, &w) in code_words.iter().enumerate() {
        elf[text_off + i * 4..text_off + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    for (i, &(r_off, r_type)) in rels.iter().enumerate() {
        let p = rel_off + i * 8;
        elf[p..p + 4].copy_from_slice(&r_off.to_le_bytes());
        elf[p + 4..p + 8].copy_from_slice(&u32::from(r_type).to_le_bytes());
    }

    // Section 1: SHT_PROGBITS (.text, sh_addr = 0).
    let s1 = shoff + shdr_size;
    elf[s1 + 4..s1 + 8].copy_from_slice(&1u32.to_le_bytes());
    elf[s1 + 16..s1 + 20].copy_from_slice(&(text_off as u32).to_le_bytes());
    elf[s1 + 20..s1 + 24].copy_from_slice(&(text_len as u32).to_le_bytes());

    // Section 2: SHT_REL (.rel.text, sh_info = 1).
    let s2 = shoff + 2 * shdr_size;
    elf[s2 + 4..s2 + 8].copy_from_slice(&9u32.to_le_bytes()); // SHT_REL
    elf[s2 + 16..s2 + 20].copy_from_slice(&(rel_off as u32).to_le_bytes());
    elf[s2 + 20..s2 + 24].copy_from_slice(&(rel_len as u32).to_le_bytes());
    elf[s2 + 28..s2 + 32].copy_from_slice(&1u32.to_le_bytes()); // sh_info = 1 (.text)
    elf[s2 + 36..s2 + 40].copy_from_slice(&8u32.to_le_bytes()); // sh_entsize = 8
    elf
}

#[test]
fn elf32_relocate_handles_consecutive_paired_and_orphaned_hi16() {
    let mut vm = MiniIopVm::new();
    let sub_addr = 0x0001_0000u32;
    let mut a = Assembler::new(sub_addr);
    emit_elf32_relocate_subroutine(&mut a);
    vm.write_bytes(sub_addr, &a.finish());

    // Words in `.text` (linked at vaddr 0):
    // 0: `lui $t0, 0x0000` (HI16 #1 paired with word 2)
    // 1: `lui $t1, 0x0001` (HI16 #2 paired with word 2)
    // 2: `addiu $t0, $t0, -0x100` (LO16 = 0xFF00 -> signed -256)
    // 3: `lui $t2, 0x0002` (orphaned HI16 at section end -> flushed with alo = 0)
    // 4: `.word 0x0000_0123` (R_MIPS_32)
    // 5: `jal 0x0000_0040` (R_MIPS_26)
    let code_words =
        [0x3C08_0000u32, 0x3C09_0001, 0x2508_FF00, 0x3C0A_0002, 0x0000_0123, 0x0C00_0010];
    let rels = [
        (0, R_MIPS_HI16),
        (4, R_MIPS_HI16),
        (8, R_MIPS_LO16),
        (12, R_MIPS_HI16),
        (16, R_MIPS_32),
        (20, R_MIPS_26),
    ];
    let elf = build_synthetic_rel_elf(&code_words, &rels);
    let elf_addr = 0x0004_0000u32;
    let load_base = 0x0002_8400u32;
    vm.write_bytes(elf_addr, &elf);

    let entry = vm.call(sub_addr, &[elf_addr, load_base], 50_000);
    assert_eq!(entry, load_base);

    // Check paired consecutive HI16s + LO16:
    //   alo = -0x100 (0xFFFF_FF00)
    //   word 0: ahl = 0x0000_0000 + (-0x100) + 0x0002_8400 = 0x0002_8300
    //           new_hi = ((0x0002_8300 + 0x8000) >> 16) = 0x0003 (sign carry!)
    //   word 1: ahl = 0x0001_0000 + (-0x100) + 0x0002_8400 = 0x0003_8300
    //           new_hi = ((0x0003_8300 + 0x8000) >> 16) = 0x0004 (sign carry!)
    //   word 2: new_lo = (-0x100 + 0x0002_8400) & 0xFFFF = 0x8300
    //           sign-extended 0x8300 is -0x7D00; (0x0003 << 16) + (-0x7D00) = 0x0002_8300!
    assert_eq!(vm.read_u32(load_base), 0x3C08_0003);
    assert_eq!(vm.read_u32(load_base + 4), 0x3C09_0004);
    assert_eq!(vm.read_u32(load_base + 8), 0x2508_8300);

    // Orphaned HI16 flushed at section end with alo = 0:
    //   sum = 0x0002_0000 + 0x0002_8400 = 0x0004_8400
    //   new_hi = ((0x0004_8400 + 0x8000) >> 16) = 0x0005
    assert_eq!(vm.read_u32(load_base + 12), 0x3C0A_0005);

    // R_MIPS_32 and R_MIPS_26 unchanged and exact:
    assert_eq!(vm.read_u32(load_base + 16), load_base + 0x123);
    assert_eq!(
        vm.read_u32(load_base + 20),
        0x0C00_0000 | (((load_base + 0x40) >> 2) & 0x03FF_FFFF)
    );
}

#[test]
fn ioman_cdrom_read_uses_multi_sector_fast_path_and_sector_cache() {
    use std::cell::RefCell;
    use std::rc::Rc;

    let mut vm = MiniIopVm::new();
    let (entry, exports, imports) = vm.load_irx(&build_ioman_irx(), 0x0001_0000);

    // Stub LOADCORE 06h (RegisterLibraryEntries) -> return 0.
    let trap_reg = 0x001E_1000u32;
    vm.install_trap(trap_reg, |vm| vm.gpr[reg::V0 as usize] = 0);
    vm.patch_stub(imports[&("loadcore".to_string(), 0x06)], trap_reg);

    // Run IOMAN `_start` and verify cache tag starts invalidated (`0xFFFF_FFFF`).
    assert_eq!(vm.call(entry, &[], 5_000), 0);
    assert_eq!(vm.read_u32(STATE_IOMAN_CD_CACHED_LBA as u32), 0xFFFF_FFFF);

    // Install mock `CDVDMAN 06h` (read) and `16h` (search_file).
    let read_log: Rc<RefCell<Vec<(u32, u32)>>> = Rc::new(RefCell::new(Vec::new()));
    let read_log_c = Rc::clone(&read_log);
    let trap_cd_read = 0x001E_1100u32;
    vm.install_trap(trap_cd_read, move |vm| {
        let lba = vm.gpr[reg::A0 as usize];
        let n_sec = vm.gpr[reg::A1 as usize];
        let dst = vm.gpr[reg::A2 as usize];
        read_log_c.borrow_mut().push((lba, n_sec));
        for s in 0..n_sec {
            let tag = ((lba + s) & 0xFF) as u8;
            for b in 0..2048u32 {
                vm.write_u8(dst + s * 2048 + b, tag ^ (b as u8));
            }
        }
        vm.gpr[reg::V0 as usize] = 1;
    });
    let trap_cd_search = 0x001E_1200u32;
    vm.install_trap(trap_cd_search, |vm| {
        let info_ptr = vm.gpr[reg::A0 as usize];
        vm.write_u32(info_ptr, 100); // start_lba = 100
        vm.write_u32(info_ptr + 4, 65_536); // file_size = 64 KB
        vm.gpr[reg::V0 as usize] = 1;
    });
    vm.write_u32(STATE_CDVD_READ_FN as u32, trap_cd_read);
    vm.write_u32(STATE_CDVD_SEARCH_FN as u32, trap_cd_search);

    let fn_open = exports[&0x04];
    let fn_read = exports[&0x06];
    let fn_lseek = exports[&0x08];
    let path_addr = 0x0003_0000u32;
    vm.write_bytes(path_addr, b"cdrom0:\\DATA.BIN;1\0");

    let fd = vm.call(fn_open, &[path_addr, 1], 5_000);
    assert_eq!(fd, 3);

    // 1. Aligned 16 KB read must invoke CDVDMAN 06h ONCE for 8 sectors directly.
    let dst = 0x0004_0000u32;
    let got = vm.call(fn_read, &[fd, dst, 16_384], 50_000);
    assert_eq!(got, 16_384);
    assert_eq!(&*read_log.borrow(), &[(100, 8)]);
    assert_eq!(vm.read_u8(dst), 100);
    assert_eq!(vm.read_u8(dst + 7 * 2048 + 5), (107u8) ^ 5);

    // 2. Seek back to 0 and perform 8 sequential 16-byte reads (Driv3r pattern):
    //    must trigger ONLY ONE 1-sector CDVDMAN 06h call via `lbl_cd_cache`.
    read_log.borrow_mut().clear();
    assert_eq!(vm.call(fn_lseek, &[fd, 0, 0], 5_000), 0);
    for i in 0..8u32 {
        let out = 0x0005_0000 + i * 16;
        assert_eq!(vm.call(fn_read, &[fd, out, 16], 20_000), 16);
        assert_eq!(vm.read_u8(out), 100u8 ^ ((i * 16) as u8));
    }
    assert_eq!(&*read_log.borrow(), &[(100, 1)]);
    assert_eq!(vm.read_u32(STATE_IOMAN_CD_CACHED_LBA as u32), 100);
}

#[test]
fn fileio_handles_legacy_offset8_open_async_read_close_and_dir_ops() {
    use std::cell::RefCell;
    use std::rc::Rc;

    let mut vm = MiniIopVm::new();
    let (entry, _exports, imports) = vm.load_irx(&build_fileio_irx(), 0x0001_0000);

    // Verify import table size did not change (exact 9 non-sysmem + 4 sysmem stubs).
    assert_eq!(imports.len(), 13);

    let rpc_handler: Rc<RefCell<u32>> = Rc::new(RefCell::new(0));
    let rpc_buf: Rc<RefCell<u32>> = Rc::new(RefCell::new(0));
    let rpc_handler_c = Rc::clone(&rpc_handler);
    let rpc_buf_c = Rc::clone(&rpc_buf);

    let trap_alloc = 0x001E_2000u32;
    vm.install_trap(trap_alloc, |vm| {
        assert_eq!(vm.gpr[reg::A1 as usize], 20_480);
        vm.gpr[reg::V0 as usize] = 0x0003_0000;
    });
    let trap_zero = 0x001E_2020u32;
    vm.install_trap(trap_zero, |vm| vm.gpr[reg::V0 as usize] = 0);
    let trap_reg_rpc = 0x001E_2040u32;
    vm.install_trap(trap_reg_rpc, move |vm| {
        if vm.gpr[reg::A1 as usize] == 0x8000_0001 {
            *rpc_handler_c.borrow_mut() = vm.gpr[reg::A2 as usize];
            *rpc_buf_c.borrow_mut() = vm.gpr[reg::A3 as usize];
        }
        vm.gpr[reg::V0 as usize] = 0;
    });

    // Mock IOMAN open/close/read/write/lseek: accepts "cdrom0:\\DATA.HD2;1" and "rom0:ROMVER".
    let trap_open = 0x001E_2060u32;
    vm.install_trap(trap_open, |vm| {
        let p = vm.gpr[reg::A0 as usize];
        let mut s = Vec::new();
        for i in 0..64 {
            let ch = vm.read_u8(p + i);
            if ch == 0 {
                break;
            }
            s.push(ch);
        }
        if s == b"cdrom0:\\DATA.HD2;1" || s == b"rom0:ROMVER" {
            vm.gpr[reg::V0 as usize] = 3;
        } else {
            vm.gpr[reg::V0 as usize] = u32::MAX;
        }
    });
    let trap_close = 0x001E_2080u32;
    vm.install_trap(trap_close, |vm| {
        let fd = vm.gpr[reg::A0 as usize];
        if fd < 16 {
            vm.write_u32(STATE_IOMAN_FDS as u32 + fd * 16, 0);
            vm.gpr[reg::V0 as usize] = 0;
        } else {
            vm.gpr[reg::V0 as usize] = u32::MAX;
        }
    });
    let read_pos: Rc<RefCell<u32>> = Rc::new(RefCell::new(0));
    let read_pos_c = Rc::clone(&read_pos);
    let trap_read = 0x001E_20A0u32;
    vm.install_trap(trap_read, move |vm| {
        let dst = vm.gpr[reg::A1 as usize];
        let len = vm.gpr[reg::A2 as usize];
        let mut pos = read_pos_c.borrow_mut();
        for i in 0..len {
            vm.write_u8(dst + i, ((*pos + i) & 0xFF) as u8);
        }
        *pos += len;
        vm.gpr[reg::V0 as usize] = len;
    });

    // Mock SIFMAN 07h and SIFCMD 0Ch to record async DMAs and `SIF_CMD_FIO` packets.
    let dma_log: Rc<RefCell<Vec<DmaRecord>>> = Rc::new(RefCell::new(Vec::new()));
    let dma_log_c = Rc::clone(&dma_log);
    let trap_set_dma = 0x001E_20C0u32;
    vm.install_trap(trap_set_dma, move |vm| {
        let desc = vm.gpr[reg::A0 as usize];
        let src = vm.read_u32(desc);
        let dst = vm.read_u32(desc + 4);
        let size = vm.read_u32(desc + 8) as usize;
        let bytes = vm.ram[src as usize..src as usize + size].to_vec();
        dma_log_c.borrow_mut().push((src, dst, bytes));
        vm.gpr[reg::V0 as usize] = 1;
    });
    let cmd_log: Rc<RefCell<Vec<(u32, u32)>>> = Rc::new(RefCell::new(Vec::new()));
    let cmd_log_c = Rc::clone(&cmd_log);
    let trap_send_cmd = 0x001E_20E0u32;
    vm.install_trap(trap_send_cmd, move |vm| {
        let cid = vm.gpr[reg::A0 as usize];
        let pkt = vm.gpr[reg::A1 as usize];
        let opt = vm.read_u32(pkt + 12);
        cmd_log_c.borrow_mut().push((cid, opt));
        vm.gpr[reg::V0 as usize] = 1;
    });

    vm.patch_stub(imports[&("sysmem".to_string(), 0x04)], trap_alloc);
    vm.patch_stub(imports[&("sysmem".to_string(), 0x05)], trap_zero);
    vm.patch_stub(imports[&("sysmem".to_string(), 0x07)], trap_zero);
    vm.patch_stub(imports[&("sysmem".to_string(), 0x08)], trap_zero);
    vm.patch_stub(imports[&("ioman".to_string(), 0x04)], trap_open);
    vm.patch_stub(imports[&("ioman".to_string(), 0x05)], trap_close);
    vm.patch_stub(imports[&("ioman".to_string(), 0x06)], trap_read);
    vm.patch_stub(imports[&("ioman".to_string(), 0x07)], trap_zero);
    vm.patch_stub(imports[&("ioman".to_string(), 0x08)], trap_zero);
    vm.patch_stub(imports[&("sifman".to_string(), 0x07)], trap_set_dma);
    vm.patch_stub(imports[&("sifcmd".to_string(), 0x0C)], trap_send_cmd);
    vm.patch_stub(imports[&("sifcmd".to_string(), 0x11)], trap_reg_rpc);
    vm.patch_stub(imports[&("sifcmd".to_string(), 0x17)], trap_zero);

    assert_eq!(vm.call(entry, &[], 5_000), 0);
    let fio_fn = *rpc_handler.borrow();
    let buf = *rpc_buf.borrow();
    assert_ne!(fio_fn, 0);
    assert_eq!(buf, 0x0003_0100);

    // 1. Early-SDK `fno=0xFF` (`send=0`) clears `STATE_FIO_INTR_DATA` to 0 and returns `"...."`.
    vm.write_u32(STATE_FIO_INTR_DATA as u32, 0xDEAD_BEEF);
    vm.write_u32(STATE_IOP_RP_VERSION as u32, 0);
    vm.call(fio_fn, &[0xFF, buf, 0], 5_000);
    assert_eq!(vm.read_u32(STATE_FIO_INTR_DATA as u32), 0);
    assert_eq!(vm.read_u32(buf), u32::from_le_bytes(*b"...."));

    // 2. Legacy short `fioOpen` (`fno=0`, `send=27`) with offset-8 path (Dark Cloud / Motor Mayhem):
    //    `[flags=1, pad=0x202a5ac0, "cdrom0:\\DATA.HD2;1\0"]`.
    vm.write_u32(buf, 1);
    vm.write_u32(buf + 4, 0x202A_5AC0);
    vm.write_bytes(buf + 8, b"cdrom0:\\DATA.HD2;1\0");
    vm.call(fio_fn, &[0, buf, 27], 5_000);
    assert_eq!(vm.read_u32(buf), 3);

    // 3. Legacy short `fioOpen` with offset-4 path (`[mode=1, "rom0:ROMVER\0"]`).
    vm.write_u32(buf, 1);
    vm.write_bytes(buf + 4, b"rom0:ROMVER\0");
    vm.call(fio_fn, &[0, buf, 16], 5_000);
    assert_eq!(vm.read_u32(buf), 3);

    // 4. Retail `fno=0xFF` (`send=8`) sets `STATE_FIO_INTR_DATA = 0x0045_B1C0`.
    vm.write_u32(buf, 0x0045_B1C0);
    vm.call(fio_fn, &[0xFF, buf, 8], 5_000);
    assert_eq!(vm.read_u32(STATE_FIO_INTR_DATA as u32), 0x0045_B1C0);

    // 5. Retail async `fioRead` (`fno=2`, `send=32`): 16-byte head + 16384-byte aligned bulk + 12-byte tail.
    dma_log.borrow_mut().clear();
    cmd_log.borrow_mut().clear();
    *read_pos.borrow_mut() = 0;
    vm.write_u32(buf, 11); // sema
    vm.write_u32(buf + 4, 0x01FF_F6D0); // ee_res
    vm.write_u32(buf + 8, 4); // res_sz
    vm.write_u32(buf + 12, 3); // fd
    vm.write_u32(buf + 16, 0x00A8_1B70); // ee_ptr (64-byte offset = 48 -> 16-byte head)
    vm.write_u32(buf + 20, 16 + 16_384 + 12); // req_size = 16412
    vm.call(fio_fn, &[2, buf, 32], 500_000);
    assert_eq!(vm.read_u32(buf), 1);
    {
        let dmas = dma_log.borrow();
        assert_eq!(dmas.len(), 2, "expected 1 bulk 16KB DMA + 1 intr_struct DMA");
        assert_eq!(dmas[0].1, 0x00A8_1B80);
        assert_eq!(dmas[0].2.len(), 16_384);
        assert_eq!(dmas[1].1, 0x0045_B1C0);
        let intr = &dmas[1].2;
        assert_eq!(u32::from_le_bytes(intr[0..4].try_into().unwrap()), 11); // sema
        assert_eq!(u32::from_le_bytes(intr[4..8].try_into().unwrap()), 2); // fno
        assert_eq!(u32::from_le_bytes(intr[16..20].try_into().unwrap()), 16_412); // result
        assert_eq!(u32::from_le_bytes(intr[20..24].try_into().unwrap()), 16); // size1
        assert_eq!(u32::from_le_bytes(intr[24..28].try_into().unwrap()), 12); // size2
        assert_eq!(u32::from_le_bytes(intr[28..32].try_into().unwrap()), 0x00A8_1B70); // dest1
        assert_eq!(u32::from_le_bytes(intr[32..36].try_into().unwrap()), 0x00A8_5B80); // dest2
    }
    assert_eq!(&*cmd_log.borrow(), &[(SIF_CMD_FIO, 0)]);

    // 6. Retail async `fioClose` (`fno=1`, `send=20`) -> `SIF_CMD_FIO` with result = 0.
    dma_log.borrow_mut().clear();
    cmd_log.borrow_mut().clear();
    vm.write_u32(buf, 11);
    vm.write_u32(buf + 4, 0x01FF_F710);
    vm.write_u32(buf + 8, 4);
    vm.write_u32(buf + 12, 3);
    vm.call(fio_fn, &[1, buf, 20], 20_000);
    assert_eq!(cmd_log.borrow().as_slice(), &[(SIF_CMD_FIO, 0)]);
    {
        let close_intr = &dma_log.borrow()[0].2;
        assert_eq!(u32::from_le_bytes(close_intr[4..8].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(close_intr[16..20].try_into().unwrap()), 0);
    }

    // 7. Retail `fioDopen` (`0x09`) -> valid fd for `cdrom0:\.`, `-2` for `host0:\`,
    //    `fioDread` (`0x0B`) -> `0`, `fioDclose` (`0x0A`) -> `0`.
    dma_log.borrow_mut().clear();
    vm.write_u32(buf, 7);
    vm.write_u32(buf + 4, 0x01FF_F800);
    vm.write_u32(buf + 8, 4);
    vm.write_bytes(buf + 12, b"cdrom0:\\.\0");
    vm.call(fio_fn, &[0x09, buf, 24], 20_000);
    let dfd = u32::from_le_bytes(dma_log.borrow()[0].2[16..20].try_into().unwrap());
    assert!((3..16).contains(&dfd), "expected valid dir fd, got {dfd}");

    dma_log.borrow_mut().clear();
    vm.write_u32(buf, 7);
    vm.write_u32(buf + 4, 0x01FF_F800);
    vm.write_u32(buf + 8, 4);
    vm.write_bytes(buf + 12, b"host0:\\.\0");
    vm.call(fio_fn, &[0x09, buf, 24], 20_000);
    let bad_dfd = u32::from_le_bytes(dma_log.borrow()[0].2[16..20].try_into().unwrap()) as i32;
    assert_eq!(bad_dfd, -2);

    dma_log.borrow_mut().clear();
    vm.write_u32(buf, 7);
    vm.write_u32(buf + 4, 0x01FF_F800);
    vm.write_u32(buf + 8, 4);
    vm.write_u32(buf + 12, dfd);
    vm.call(fio_fn, &[0x0B, buf, 20], 20_000);
    assert_eq!(u32::from_le_bytes(dma_log.borrow()[0].2[16..20].try_into().unwrap()), 0);

    dma_log.borrow_mut().clear();
    vm.write_u32(buf, 7);
    vm.write_u32(buf + 4, 0x01FF_F800);
    vm.write_u32(buf + 8, 4);
    vm.write_u32(buf + 12, dfd);
    vm.call(fio_fn, &[0x0A, buf, 20], 20_000);
    assert_eq!(u32::from_le_bytes(dma_log.borrow()[0].2[16..20].try_into().unwrap()), 0);
    assert_eq!(vm.read_u32(STATE_IOMAN_FDS as u32 + dfd * 16), 0);
}

#[test]
fn modload_alloc_load_memory_and_core_service_search() {
    use std::cell::RefCell;
    use std::rc::Rc;

    let mut vm = MiniIopVm::new();
    let (_entry, exports, imports) = vm.load_irx(&build_modload_irx(), 0x0001_0000);

    let alloc_args: Rc<RefCell<Option<(u32, u32, u32)>>> = Rc::new(RefCell::new(None));
    let alloc_args_c = Rc::clone(&alloc_args);
    let trap_alloc = 0x001E_3000u32;
    vm.install_trap(trap_alloc, move |vm| {
        *alloc_args_c.borrow_mut() =
            Some((vm.gpr[reg::A0 as usize], vm.gpr[reg::A1 as usize], vm.gpr[reg::A2 as usize]));
        vm.gpr[reg::V0 as usize] = 0x0006_4000;
    });
    let freed_ptr: Rc<RefCell<Option<u32>>> = Rc::new(RefCell::new(None));
    let freed_ptr_c = Rc::clone(&freed_ptr);
    let trap_free = 0x001E_3020u32;
    vm.install_trap(trap_free, move |vm| {
        *freed_ptr_c.borrow_mut() = Some(vm.gpr[reg::A0 as usize]);
        vm.gpr[reg::V0 as usize] = 0;
    });
    vm.patch_stub(imports[&("sysmem".to_string(), 0x04)], trap_alloc);
    vm.patch_stub(imports[&("sysmem".to_string(), 0x05)], trap_free);

    // 1Ch AllocLoadMemory(0, 0x84c00, 0) -> forwards to SYSMEM 04h.
    let ptr = vm.call(exports[&0x1C], &[0, 0x8_4C00, 0], 5_000);
    assert_eq!(ptr, 0x0006_4000);
    assert_eq!(*alloc_args.borrow(), Some((0, 0x8_4C00, 0)));

    // 1Dh FreeLoadMemory(ptr) -> forwards to SYSMEM 05h.
    assert_eq!(vm.call(exports[&0x1D], &[ptr], 5_000), 0);
    assert_eq!(*freed_ptr.borrow(), Some(0x0006_4000));

    // 16h SearchModuleByName: recognizes boot-resident core services without LOADCORE exports,
    // and 14h StopModule / 15h UnloadModule accept those synthetic resident IDs (`33..=127`).
    vm.write_u32(STATE_LC_EXPORT_HEAD as u32, 0);
    let name_buf = 0x0004_0000u32;
    let res_ptr = 0x0004_0100u32;
    for svc in ["cdvd_ee_driver", "CDVDFSV", "FILEIO_service", "LoadModuleByEE"] {
        vm.write_bytes(name_buf, svc.as_bytes());
        vm.write_u8(name_buf + svc.len() as u32, 0);
        let id = vm.call(exports[&0x16], &[name_buf], 20_000) as i32;
        assert!(id >= 100, "expected positive ID for `{svc}`, got {id}");
        vm.write_u32(res_ptr, 0);
        assert_eq!(vm.call(exports[&0x14], &[id as u32, 0, 0, res_ptr], 5_000) as i32, id);
        assert_eq!(vm.read_u32(res_ptr), 1);
        assert_eq!(vm.call(exports[&0x15], &[id as u32], 5_000) as i32, id);
    }
    vm.write_bytes(name_buf, b"no_such_module\0");
    assert_eq!(vm.call(exports[&0x16], &[name_buf], 20_000) as i32, -202);
    assert_eq!(vm.call(exports[&0x14], &[128, 0, 0, res_ptr], 5_000) as i32, -202);
    assert_eq!(vm.call(exports[&0x15], &[128], 5_000) as i32, -202);
}

#[test]
fn sifcmd_guards_null_rpc_server_supports_1dh_and_parses_digitless_udnl_reset() {
    use std::cell::RefCell;
    use std::rc::Rc;

    let mut vm = MiniIopVm::new();
    let (entry, exports, imports) = vm.load_irx(&build_sifcmd_irx(), 0x0001_0000);

    // Patch SIFCMD's imported stubs so we can call `1Dh` and the SIF1 callback (`lbl_dispatch_sif1`).
    let trap_zero = 0x001E_4000u32;
    vm.install_trap(trap_zero, |vm| vm.gpr[reg::V0 as usize] = 0);

    // Mock SIFMAN 07h: execute the real descriptor transfer into `vm.sif0_transfers` and return DMA ID 42.
    let trap_set_dma = 0x001E_4020u32;
    vm.install_trap(trap_set_dma, |vm| {
        let base = vm.gpr[reg::A0 as usize];
        let count = vm.gpr[reg::A1 as usize];
        for i in 0..count {
            let d = base + i * 16;
            let src = vm.read_u32(d);
            let dst = vm.read_u32(d + 4);
            let sz = vm.read_u32(d + 8) as usize;
            let attr = vm.read_u32(d + 12);
            let bytes = vm.ram[src as usize..src as usize + sz].to_vec();
            vm.sif0_transfers.push((src, dst, bytes, attr));
        }
        vm.gpr[reg::V0 as usize] = 42;
    });

    // Mock MODLOAD 04h (`ReBootStart`): record that reset ran instead of rebooting.
    let reboot_called: Rc<RefCell<bool>> = Rc::new(RefCell::new(false));
    let reboot_called_c = Rc::clone(&reboot_called);
    let trap_reboot = 0x001E_4040u32;
    vm.install_trap(trap_reboot, move |vm| {
        *reboot_called_c.borrow_mut() = true;
        vm.gpr[reg::V0 as usize] = 0;
    });

    // Capture the SIF1 callback registered via SIFMAN 1Eh (`sceSifSetSif1Cb`).
    let sif1_isr: Rc<RefCell<u32>> = Rc::new(RefCell::new(0));
    let sif1_isr_c = Rc::clone(&sif1_isr);
    let trap_set_cb = 0x001E_4060u32;
    vm.install_trap(trap_set_cb, move |vm| {
        *sif1_isr_c.borrow_mut() = vm.gpr[reg::A0 as usize];
        vm.gpr[reg::V0 as usize] = 0;
    });

    for (&(ref lib, idx), &stub) in &imports {
        let target = match (lib.as_str(), idx) {
            ("sifman", 0x07) => trap_set_dma,
            ("sifman", 0x1E) => trap_set_cb,
            ("modload", 0x04) => trap_reboot,
            _ => trap_zero,
        };
        vm.patch_stub(stub, target);
    }

    // Run `SIFCMD` `_start` to register `lbl_dispatch_sif1` via `SIFMAN 1Eh`.
    vm.write_u32(STATE_SIF_EE_RECV as u32, 0x0008_4000);
    vm.write_u32(STATE_SIF_IOP_RECV as u32, IOP_SIF1_RECV_ADDR);
    vm.call(entry, &[], 10_000);
    let dispatch_fn = *sif1_isr.borrow();
    assert_ne!(dispatch_fn, 0, "SIFCMD _start must register SIF1 dispatcher via SIFMAN 1Eh");

    // 1. `SIFCMD 1Dh` (`sceSifSendCmdIntr`) sends packet, invokes `cb(arg)` with `STATE_INTR_DEPTH == 1`,
    //    restores `STATE_INTR_DEPTH == 0`, and returns DMA ID 42.
    let cb_seen: Rc<RefCell<Option<(u32, u32)>>> = Rc::new(RefCell::new(None));
    let cb_seen_c = Rc::clone(&cb_seen);
    let trap_cb = 0x001E_4080u32;
    vm.install_trap(trap_cb, move |vm| {
        let depth = vm.read_u32(STATE_INTR_DEPTH as u32);
        *cb_seen_c.borrow_mut() = Some((vm.gpr[reg::A0 as usize], depth));
    });
    let pkt_addr = 0x0005_0000u32;
    vm.sif0_transfers.clear();
    let dma_id = vm.call(
        exports[&0x1D],
        &[0x0000_0005, pkt_addr, 32, 0, 0, 0, trap_cb, 0xCAFE_BABE],
        10_000,
    );
    assert_eq!(dma_id, 42);
    assert_eq!(*cb_seen.borrow(), Some((0xCAFE_BABE, 1)));
    assert_eq!(vm.read_u32(STATE_INTR_DEPTH as u32), 0);
    assert_eq!(vm.sif0_transfers.len(), 1);

    // 2. Null and out-of-range RPC CALL `server` pointers (`0`, `0x80`, `0x0020_0000`)
    //    never jump to 0 and emit a clean 48-byte `SIF_CMD_RPC_END` reply with `server = 0`.
    for bad_server in [0x0000_0000u32, 0x0000_0080, IOP_RAM_SIZE] {
        vm.sif0_transfers.clear();
        let recv = IOP_SIF1_RECV_ADDR;
        vm.write_u32(recv, 64); // psize = 64
        vm.write_u32(recv + 4, 0);
        vm.write_u32(recv + 8, SIF_CMD_RPC_CALL);
        vm.write_u32(recv + 12, 0);
        vm.write_u32(recv + 16, 0x11); // rec_id
        vm.write_u32(recv + 20, 0x22); // pkt_addr
        vm.write_u32(recv + 24, 0x33); // rpc_id
        vm.write_u32(recv + 28, 0x0020_6995); // client
        vm.write_u32(recv + 32, 1); // fno
        vm.write_u32(recv + 52, bad_server); // invalid server ptr
        vm.call(dispatch_fn, &[0], 20_000);
        assert_eq!(vm.sif0_transfers.len(), 1, "bad server 0x{bad_server:08X} must emit REND");
        let rend = &vm.sif0_transfers[0].2;
        assert_eq!(rend.len(), 48);
        assert_eq!(u32::from_le_bytes(rend[8..12].try_into().unwrap()), SIF_CMD_RPC_END);
        assert_eq!(u32::from_le_bytes(rend[32..36].try_into().unwrap()), SIF_CMD_RPC_CALL);
        assert_eq!(u32::from_le_bytes(rend[36..40].try_into().unwrap()), 0);
    }

    // 3. `SIF_CMD_RESET` with digitless `IOPRP.IMG` (both NUL-delimited and space-delimited)
    //    preserves `STATE_IOP_RP_VERSION = "...."` and normalizes NUL separators to spaces.
    for (arg_bytes, expected_ver) in [
        (&b"rom0:UDNL\0cdrom0:\\IOPRP.IMG;1\0"[..], *b"...."),
        (&b"rom0:UDNL cdrom0:\\IOPRP.IMG;1"[..], *b"...."),
        (&b"rom0:UDNL cdrom0:\\IOPRP280.IMG;1"[..], *b"2800"),
    ] {
        *reboot_called.borrow_mut() = false;
        let recv = IOP_SIF1_RECV_ADDR;
        vm.write_u32(recv, 104);
        vm.write_u32(recv + 4, 0);
        vm.write_u32(recv + 8, SIF_CMD_RESET);
        vm.write_u32(recv + 12, 0);
        vm.write_u32(recv + 16, arg_bytes.len() as u32); // arglen
        vm.write_u32(recv + 20, 0); // mode
        vm.write_bytes(recv + 24, arg_bytes);
        vm.call(dispatch_fn, &[0], 30_000);
        assert!(*reboot_called.borrow(), "SIF_CMD_RESET must invoke MODLOAD 04h");
        assert_eq!(
            vm.read_u32(STATE_IOP_RP_VERSION as u32),
            u32::from_le_bytes(expected_ver),
            "version mismatch for {:?}",
            String::from_utf8_lossy(arg_bytes)
        );
        // Check `STATE_REBOOT_CMD` has no interior NUL before `"cdrom0:"`.
        let cmd_end = (0..64).find(|&i| vm.read_u8(STATE_REBOOT_CMD as u32 + i) == 0).unwrap_or(64);
        let cmd_str = String::from_utf8_lossy(
            &vm.ram[STATE_REBOOT_CMD as usize..STATE_REBOOT_CMD as usize + cmd_end as usize],
        );
        assert!(
            cmd_str.starts_with("rom0:UDNL cdrom0:\\IOPRP"),
            "unexpected STATE_REBOOT_CMD: `{cmd_str}`"
        );
    }
}
