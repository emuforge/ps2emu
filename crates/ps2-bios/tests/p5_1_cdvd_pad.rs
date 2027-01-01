//! Phase 5 Wave P5-1 integration tests executing relocated MIPS I IRX modules
//! (`PADMAN`, `CDVDMAN`, `CDVDFSV`, and `SIO2MAN`) end-to-end on a minimal
//! R3000A interpreter with load-delay slots, simulated 16-byte-aligned
//! `SIFMAN 07h` DMA, `SIFCMD 17h` (`sceSifGetOtherData`), `SYSMEM 04h`, and
//! ISO 9660 `CDVD` hardware DMA.

use std::collections::BTreeMap;

use ps2_bios::iop_modules::{
    build_cdvdfsv_irx, build_cdvdman_irx, build_padman_irx, build_sio2man_irx,
};
use ps2_bios::iop_state::{
    IOP_CDVD_BASE, IOP_DMA_DICR, IOP_DMA_LO_BASE, IOP_I_MASK, IOP_RAM_SIZE, STATE_CDVD_READ_BUF,
    STATE_CDVD_STREAM_LSN, STATE_IOP_RP_VERSION,
};
use ps2_bios::irx::{EXPORT_MAGIC, IMPORT_MAGIC, relocate_irx_elf};
use ps2_bios::mips::{Assembler, reg};
use ps2_bios::sif_rpc::{SID_CDVDFSV_NCMD, SID_CDVDFSV_SEARCH, SID_PADMAN_0};

const HALT_RA: u32 = 0x001E_FFF0;
const STUB_BASE: u32 = 0x001C_0000;

#[derive(Clone, Copy)]
struct RpcServer {
    handler: u32,
    buf: u32,
}

/// Minimal R3000A VM (with MIPS I load-delay slot) plus simulated EE RAM,
/// `SYSMEM`, `SIFMAN 07h` (strictly 16-byte aligned), `SIFCMD 11h/17h`,
/// and `CDVD` DMA ch 3 hardware backed by a sector map.
struct MiniIopVm {
    iop_ram: Vec<u8>,
    ee_ram: Vec<u8>,
    heap_cursor: u32,
    imask: u32,
    dicr: u32,
    dpcr: u32,
    /// Simulated CDVD registers and backing 2048-byte user sectors.
    disc_type: u8,
    cdvd_nparams: Vec<u8>,
    cdvd_read_lba: u32,
    cdvd_read_rem: u32,
    cdvd_n_busy: bool,
    cdvd_sectors: BTreeMap<u32, [u8; 2048]>,
    cdvd_hw_reads: usize,
    d3_madr: u32,
    d3_chcr: u32,
    /// Registered RPC servers keyed by SID.
    rpc_servers: BTreeMap<u32, RpcServer>,
    /// Native trap dispatch table: PC -> `(lib_name, entry_idx)`.
    traps: BTreeMap<u32, (String, u16)>,
    next_trap_pc: u32,
    /// Mocked `cdvdman` `0Ah` search results: `(lbn, size, name)` when
    /// `CDVDMAN` is stubbed instead of loaded.
    mock_search: Option<(u32, u32, [u8; 16])>,
    /// Mocked `cdvdman` `06h` reads recorded as `(lbn, sectors, iop_buf)`.
    mock_cd_reads: Vec<(u32, u32, u32)>,
}

impl MiniIopVm {
    fn new() -> Self {
        Self {
            iop_ram: vec![0u8; IOP_RAM_SIZE as usize],
            ee_ram: vec![0u8; 0x0020_0000],
            heap_cursor: 0x0008_0000,
            imask: 0,
            dicr: 0,
            dpcr: 0,
            disc_type: 0x12, // PS2 CD (2048 B sectors)
            cdvd_nparams: Vec::new(),
            cdvd_read_lba: 0,
            cdvd_read_rem: 0,
            cdvd_n_busy: false,
            cdvd_sectors: BTreeMap::new(),
            cdvd_hw_reads: 0,
            d3_madr: 0,
            d3_chcr: 0,
            rpc_servers: BTreeMap::new(),
            traps: BTreeMap::new(),
            next_trap_pc: STUB_BASE,
            mock_search: None,
            mock_cd_reads: Vec::new(),
        }
    }

    fn r32(&self, addr: u32) -> u32 {
        let a = (addr & 0x001F_FFFF) as usize;
        u32::from_le_bytes(self.iop_ram[a..a + 4].try_into().expect("4 bytes"))
    }

    fn w32(&mut self, addr: u32, val: u32) {
        let a = (addr & 0x001F_FFFF) as usize;
        self.iop_ram[a..a + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn r8(&self, addr: u32) -> u8 {
        self.iop_ram[(addr & 0x001F_FFFF) as usize]
    }

    fn w8(&mut self, addr: u32, val: u8) {
        self.iop_ram[(addr & 0x001F_FFFF) as usize] = val;
    }

    fn ee_r32(&self, addr: u32) -> u32 {
        let a = (addr & 0x01FF_FFFF) as usize;
        u32::from_le_bytes(self.ee_ram[a..a + 4].try_into().expect("4 bytes"))
    }

    fn find_magic(image: &[u8], base: u32, magic: u32) -> Vec<u32> {
        let mut out = Vec::new();
        for (i, chunk) in image.as_chunks::<4>().0.iter().enumerate() {
            if u32::from_le_bytes(*chunk) == magic {
                out.push(base + (i as u32) * 4);
            }
        }
        out
    }

    /// Relocates `elf` at `base`, patches every `41E00000h` import stub to
    /// either a linked `cdvdman` export or a native VM trap, and returns the
    /// export table base (if any) and entry point.
    fn load_irx(&mut self, base: u32, elf: &[u8]) -> (u32, Option<u32>) {
        let rel = relocate_irx_elf(elf, base).expect("IRX relocates");
        self.iop_ram[base as usize..base as usize + rel.image.len()].copy_from_slice(&rel.image);

        for imp in Self::find_magic(&rel.image, base, IMPORT_MAGIC) {
            let name_bytes = &self.iop_ram[(imp + 12) as usize..(imp + 20) as usize];
            let end = name_bytes.iter().position(|&b| b == 0).unwrap_or(8);
            let lib = String::from_utf8_lossy(&name_bytes[..end]).into_owned();
            let mut cur = imp + 20;
            while self.r32(cur) != 0 {
                let idx = (self.r32(cur + 4) & 0xFFFF) as u16;
                let target_pc = self.next_trap_pc;
                self.next_trap_pc += 8;
                self.traps.insert(target_pc, (lib.clone(), idx));
                self.w32(cur, 0x0800_0000 | ((target_pc >> 2) & 0x03FF_FFFF));
                self.w32(cur + 4, 0);
                cur += 8;
            }
        }

        let exp = Self::find_magic(&rel.image, base, EXPORT_MAGIC).into_iter().next();
        (rel.entry_addr, exp)
    }

    fn export_fn(&self, exp_base: u32, idx: u16) -> u32 {
        self.r32(exp_base + 20 + u32::from(idx) * 4)
    }

    fn read_mmio32(&self, addr: u32) -> u32 {
        match addr {
            IOP_I_MASK => self.imask,
            IOP_DMA_DICR => self.dicr,
            a if a == IOP_DMA_LO_BASE + 0x38 => self.d3_chcr,
            0xBF80_10F0 => self.dpcr,
            0xBF80_1528 => 0, // IOP_DMA_SIF0 CHCR (always idle in unit VM)
            _ => 0,
        }
    }

    fn write_mmio32(&mut self, addr: u32, val: u32) {
        match addr {
            IOP_I_MASK => self.imask = val,
            IOP_DMA_DICR => {
                let w1c = val & 0x7F00_0000;
                self.dicr = (val & 0x00FF_FFFF) | ((self.dicr & 0x7F00_0000) & !w1c);
            }
            0xBF80_10F0 => self.dpcr = val,
            a if a == IOP_DMA_LO_BASE + 0x30 => self.d3_madr = val,
            a if a == IOP_DMA_LO_BASE + 0x38 => {
                self.d3_chcr = val;
                if (val & 0x0100_0000) != 0 && self.cdvd_read_rem > 0 {
                    // Drain 1 sector immediately into `d3_madr`.
                    let lba = self.cdvd_read_lba;
                    let sector = self.cdvd_sectors.get(&lba).copied().unwrap_or([0u8; 2048]);
                    let dst = (self.d3_madr & 0x001F_FFFF) as usize;
                    self.iop_ram[dst..dst + 2048].copy_from_slice(&sector);
                    self.cdvd_hw_reads += 1;
                    self.cdvd_read_lba += 1;
                    self.cdvd_read_rem -= 1;
                    if self.cdvd_read_rem == 0 {
                        self.cdvd_n_busy = false;
                    }
                    self.d3_chcr &= !0x0100_0000;
                }
            }
            _ => {}
        }
    }

    fn read_mmio8(&self, addr: u32) -> u8 {
        match addr {
            a if a == IOP_CDVD_BASE + 0x01 => {
                if self.cdvd_n_busy {
                    0x80
                } else {
                    0x40
                }
            }
            a if a == IOP_CDVD_BASE + 0x0B => self.disc_type,
            _ => 0,
        }
    }

    fn write_mmio8(&mut self, addr: u32, val: u8) {
        if addr == IOP_CDVD_BASE + 0x01 {
            self.cdvd_nparams.push(val);
        } else if addr == IOP_CDVD_BASE {
            if (val == 0x06 || val == 0x08) && self.cdvd_nparams.len() >= 8 {
                let lba = u32::from_le_bytes(self.cdvd_nparams[0..4].try_into().expect("lba"));
                let sec = u32::from_le_bytes(self.cdvd_nparams[4..8].try_into().expect("sec"));
                self.cdvd_read_lba = lba;
                self.cdvd_read_rem = sec;
                self.cdvd_n_busy = sec > 0;
            }
            self.cdvd_nparams.clear();
        }
    }

    fn handle_trap(&mut self, lib: &str, idx: u16, regs: &mut [u32; 32]) {
        let a0 = regs[4];
        let a1 = regs[5];
        let a2 = regs[6];
        let a3 = regs[7];
        regs[2] = match (lib, idx) {
            ("sysmem", 0x04) => {
                let size = (a1 + 15) & !15;
                let ptr = self.heap_cursor;
                self.heap_cursor += size;
                ptr
            }
            ("sifcmd", 0x11) => {
                // sceSifRegisterRpc(sd, sid, func, buf, ...)
                self.rpc_servers.insert(a1, RpcServer { handler: a2, buf: a3 });
                0
            }
            ("sifcmd", 0x17) => {
                // sceSifGetOtherData(rd, src_ee, dst_iop, size, mode)
                let src = (a1 & 0x01FF_FFFF) as usize;
                let dst = (a2 & 0x001F_FFFF) as usize;
                let len = a3 as usize;
                self.iop_ram[dst..dst + len].copy_from_slice(&self.ee_ram[src..src + len]);
                0
            }
            ("sifman", 0x07) => {
                // Strict hardware-matching 16-byte-aligned SIF0 DMA (`iop_kernel.rs:4902`).
                for i in 0..a1 {
                    let desc = a0 + i * 16;
                    let src = (self.r32(desc) & 0x001F_FFFF) as usize;
                    let dest = (self.r32(desc + 4) & 0x01FF_FFF0) as usize;
                    let size = ((self.r32(desc + 8) + 15) & !15) as usize;
                    self.ee_ram[dest..dest + size].copy_from_slice(&self.iop_ram[src..src + size]);
                }
                1
            }
            ("cdvdman", 0x06) => {
                // Mock `sceCdRead(lbn, sectors, iop_buf, mode)` when CDVDMAN is stubbed.
                self.mock_cd_reads.push((a0, a1, a2));
                for s in 0..a1 {
                    let lba = a0 + s;
                    let sector = self.cdvd_sectors.get(&lba).copied().unwrap_or([0u8; 2048]);
                    let dst = ((a2 + s * 2048) & 0x001F_FFFF) as usize;
                    self.iop_ram[dst..dst + 2048].copy_from_slice(&sector);
                }
                1
            }
            ("cdvdman", 0x0A) => {
                // Mock `sceCdSearchFile(fp_out, path)` when CDVDMAN is stubbed.
                if let Some((lbn, size, name)) = self.mock_search {
                    self.w32(a0, lbn);
                    self.w32(a0 + 4, size);
                    let dst = (a0 + 8) as usize;
                    self.iop_ram[dst..dst + 16].copy_from_slice(&name);
                    self.w32(a0 + 24, 0);
                    self.w32(a0 + 28, 0);
                    1
                } else {
                    0
                }
            }
            ("thbase", 0x04) => 2, // CreateThread -> tid 2
            ("thbase", 0x14) => 2, // GetThreadId -> tid 2
            ("thbase", 0x06) | ("thbase", 0x21) | ("sifcmd", 0x13) | ("sifcmd", 0x16) => 0,
            _ => 0,
        };
    }

    fn call(&mut self, entry: u32, args: &[u32; 4]) -> u32 {
        let mut regs = [0u32; 32];
        regs[4] = args[0];
        regs[5] = args[1];
        regs[6] = args[2];
        regs[7] = args[3];
        regs[29] = 0x001E_F000;
        regs[31] = HALT_RA;

        let mut pc = entry;
        let mut next_pc = entry.wrapping_add(4);
        let mut pending_load: Option<(usize, u32)> = None;
        let mut cop0_status = 0u32;

        for _ in 0..2_000_000 {
            if pc == HALT_RA {
                return regs[2];
            }
            if let Some((lib, idx)) = self.traps.get(&pc).cloned() {
                if let Some((r, v)) = pending_load.take()
                    && r != 0
                {
                    regs[r] = v;
                }
                self.handle_trap(&lib, idx, &mut regs);
                pc = regs[31];
                next_pc = pc.wrapping_add(4);
                continue;
            }

            let insn = self.r32(pc);
            let op = insn >> 26;
            let rs = ((insn >> 21) & 31) as usize;
            let rt = ((insn >> 16) & 31) as usize;
            let rd = ((insn >> 11) & 31) as usize;
            let shamt = (insn >> 6) & 31;
            let funct = insn & 0x3F;
            let imm_u = insn & 0xFFFF;
            let imm_s = (imm_u as i16) as i32 as u32;

            let cur_regs = regs;
            let mut new_load: Option<(usize, u32)> = None;
            let mut write_reg: Option<(usize, u32)> = None;
            let mut branch_target: Option<u32> = None;

            match op {
                0x00 => match funct {
                    0x00 => write_reg = Some((rd, cur_regs[rt] << shamt)),
                    0x02 => write_reg = Some((rd, cur_regs[rt] >> shamt)),
                    0x03 => write_reg = Some((rd, ((cur_regs[rt] as i32) >> shamt) as u32)),
                    0x04 => write_reg = Some((rd, cur_regs[rt] << (cur_regs[rs] & 31))),
                    0x06 => write_reg = Some((rd, cur_regs[rt] >> (cur_regs[rs] & 31))),
                    0x08 => branch_target = Some(cur_regs[rs]),
                    0x09 => {
                        write_reg = Some((rd, pc.wrapping_add(8)));
                        branch_target = Some(cur_regs[rs]);
                    }
                    0x21 => write_reg = Some((rd, cur_regs[rs].wrapping_add(cur_regs[rt]))),
                    0x23 => write_reg = Some((rd, cur_regs[rs].wrapping_sub(cur_regs[rt]))),
                    0x24 => write_reg = Some((rd, cur_regs[rs] & cur_regs[rt])),
                    0x25 => write_reg = Some((rd, cur_regs[rs] | cur_regs[rt])),
                    0x26 => write_reg = Some((rd, cur_regs[rs] ^ cur_regs[rt])),
                    0x27 => write_reg = Some((rd, !(cur_regs[rs] | cur_regs[rt]))),
                    0x2A => {
                        let lt = (cur_regs[rs] as i32) < (cur_regs[rt] as i32);
                        write_reg = Some((rd, u32::from(lt)));
                    }
                    0x2B => write_reg = Some((rd, u32::from(cur_regs[rs] < cur_regs[rt]))),
                    _ => panic!("unhandled SPECIAL funct 0x{funct:02X} at 0x{pc:08X}"),
                },
                0x01 => {
                    let cond = match rt {
                        0x00 => (cur_regs[rs] as i32) < 0,
                        0x01 => (cur_regs[rs] as i32) >= 0,
                        0x11 => {
                            write_reg = Some((31, pc.wrapping_add(8)));
                            (cur_regs[rs] as i32) >= 0
                        }
                        _ => panic!("unhandled REGIMM rt 0x{rt:02X} at 0x{pc:08X}"),
                    };
                    if cond {
                        branch_target = Some(next_pc.wrapping_add(imm_s << 2));
                    }
                }
                0x02 => branch_target = Some((next_pc & 0xF000_0000) | ((insn & 0x03FF_FFFF) << 2)),
                0x03 => {
                    write_reg = Some((31, pc.wrapping_add(8)));
                    branch_target = Some((next_pc & 0xF000_0000) | ((insn & 0x03FF_FFFF) << 2));
                }
                0x04 => {
                    if cur_regs[rs] == cur_regs[rt] {
                        branch_target = Some(next_pc.wrapping_add(imm_s << 2));
                    }
                }
                0x05 => {
                    if cur_regs[rs] != cur_regs[rt] {
                        branch_target = Some(next_pc.wrapping_add(imm_s << 2));
                    }
                }
                0x06 => {
                    if (cur_regs[rs] as i32) <= 0 {
                        branch_target = Some(next_pc.wrapping_add(imm_s << 2));
                    }
                }
                0x07 => {
                    if (cur_regs[rs] as i32) > 0 {
                        branch_target = Some(next_pc.wrapping_add(imm_s << 2));
                    }
                }
                0x09 => write_reg = Some((rt, cur_regs[rs].wrapping_add(imm_s))),
                0x0A => write_reg = Some((rt, u32::from((cur_regs[rs] as i32) < (imm_s as i32)))),
                0x0B => write_reg = Some((rt, u32::from(cur_regs[rs] < imm_s))),
                0x0C => write_reg = Some((rt, cur_regs[rs] & imm_u)),
                0x0D => write_reg = Some((rt, cur_regs[rs] | imm_u)),
                0x0E => write_reg = Some((rt, cur_regs[rs] ^ imm_u)),
                0x0F => write_reg = Some((rt, imm_u << 16)),
                0x10 => match rs {
                    0x00 => new_load = Some((rt, cop0_status)),
                    0x04 => cop0_status = cur_regs[rt],
                    _ => {}
                },
                0x20 => {
                    let a = cur_regs[rs].wrapping_add(imm_s);
                    let v = if a >= 0xBF00_0000 { self.read_mmio8(a) } else { self.r8(a) };
                    new_load = Some((rt, (v as i8) as i32 as u32));
                }
                0x23 => {
                    let a = cur_regs[rs].wrapping_add(imm_s);
                    let v = if a >= 0xBF00_0000 { self.read_mmio32(a) } else { self.r32(a) };
                    new_load = Some((rt, v));
                }
                0x24 => {
                    let a = cur_regs[rs].wrapping_add(imm_s);
                    let v = if a >= 0xBF00_0000 { self.read_mmio8(a) } else { self.r8(a) };
                    new_load = Some((rt, u32::from(v)));
                }
                0x25 => {
                    let a = cur_regs[rs].wrapping_add(imm_s);
                    let p = (a & 0x001F_FFFF) as usize;
                    let v = u16::from_le_bytes([self.iop_ram[p], self.iop_ram[p + 1]]);
                    new_load = Some((rt, u32::from(v)));
                }
                0x28 => {
                    let a = cur_regs[rs].wrapping_add(imm_s);
                    if a >= 0xBF00_0000 {
                        self.write_mmio8(a, cur_regs[rt] as u8);
                    } else {
                        self.w8(a, cur_regs[rt] as u8);
                    }
                }
                0x29 => {
                    let a = cur_regs[rs].wrapping_add(imm_s);
                    let p = (a & 0x001F_FFFF) as usize;
                    self.iop_ram[p..p + 2].copy_from_slice(&(cur_regs[rt] as u16).to_le_bytes());
                }
                0x2B => {
                    let a = cur_regs[rs].wrapping_add(imm_s);
                    if a >= 0xBF00_0000 {
                        self.write_mmio32(a, cur_regs[rt]);
                    } else {
                        self.w32(a, cur_regs[rt]);
                    }
                }
                _ => panic!("unhandled opcode 0x{op:02X} (0x{insn:08X}) at 0x{pc:08X}"),
            }

            if let Some((r, v)) = pending_load.take()
                && r != 0
            {
                regs[r] = v;
            }
            if let Some((r, v)) = write_reg
                && r != 0
            {
                regs[r] = v;
            }
            pending_load = new_load;
            regs[0] = 0;

            pc = next_pc;
            next_pc = branch_target.unwrap_or_else(|| next_pc.wrapping_add(4));
        }
        panic!("MiniIopVm exceeded step limit at pc=0x{pc:08X}");
    }
}

/// Builds a minimal ISO 9660 image with a PVD at LBA 16 and one root directory
/// sector at LBA 20 containing `(name, lba, size)` entries.
fn build_iso9660_sectors(files: &[(&str, u32, u32)]) -> BTreeMap<u32, [u8; 2048]> {
    let mut sectors = BTreeMap::new();
    let mut pvd = [0u8; 2048];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[158..162].copy_from_slice(&20u32.to_le_bytes()); // root dir LBA = 20
    pvd[166..170].copy_from_slice(&2048u32.to_le_bytes()); // root dir size = 2048
    sectors.insert(16, pvd);

    let mut root = [0u8; 2048];
    let mut off = 0usize;
    for &(name, lba, size) in files {
        let nb = name.as_bytes();
        let rec_len = (33 + nb.len() + 1) & !1;
        root[off] = rec_len as u8;
        root[off + 2..off + 6].copy_from_slice(&lba.to_le_bytes());
        root[off + 10..off + 14].copy_from_slice(&size.to_le_bytes());
        root[off + 32] = nb.len() as u8;
        root[off + 33..off + 33 + nb.len()].copy_from_slice(nb);
        off += rec_len;
    }
    sectors.insert(20, root);
    sectors
}

#[test]
fn padman_sdk20_cmd12_returns_0300_and_later_returns_0400_and_cmd14_returns_two() {
    let mut vm = MiniIopVm::new();
    let (entry, _) = vm.load_irx(0x0001_0000, &build_padman_irx());
    assert_eq!(vm.call(entry, &[0, 0, 0, 0]), 0);
    let srv = *vm.rpc_servers.get(&SID_PADMAN_0).expect("PADMAN 0x80000100 registered");

    // Cold boot (STATE_IOP_RP_VERSION == 0): cmd=0x12 returns 0x0400.
    vm.w32(STATE_IOP_RP_VERSION as u32, 0);
    vm.w32(srv.buf, 0x12);
    vm.w32(srv.buf + 12, 0);
    vm.call(srv.handler, &[1, srv.buf, 128, 0]);
    assert_eq!(vm.r32(srv.buf + 12), 0x0400);

    // SDK 2.0 / 2.02 / 2.05 / 2.1 (`IOPRP20`, `202`, `205`, `21`): cmd=0x12 returns 0x0300.
    for ver in [*b"2000", *b"2020", *b"2050", *b"2100"] {
        vm.w32(STATE_IOP_RP_VERSION as u32, u32::from_le_bytes(ver));
        vm.w32(srv.buf, 0x12);
        vm.w32(srv.buf + 12, 0);
        vm.call(srv.handler, &[1, srv.buf, 128, 0]);
        assert_eq!(vm.r32(srv.buf + 12), 0x0300, "version {:?} cmd=0x12 buf[12]", ver);
    }

    // SDK 1.65 and SDK 2.11+ / wildcard: cmd=0x12 returns 0x0400.
    for ver in [*b"1650", *b"2110", *b"2140", *b"...."] {
        vm.w32(STATE_IOP_RP_VERSION as u32, u32::from_le_bytes(ver));
        vm.w32(srv.buf, 0x12);
        vm.w32(srv.buf + 12, 0);
        vm.call(srv.handler, &[1, srv.buf, 128, 0]);
        assert_eq!(vm.r32(srv.buf + 12), 0x0400, "version {:?} cmd=0x12 buf[12]", ver);
    }

    // cmd=0x0f (PadEnd), cmd=0x0d (PadGetSlotMax), cmd=0x10 (PadInit) -> 1.
    for cmd in [0x0Fu32, 0x0D, 0x10] {
        vm.w32(srv.buf, cmd);
        vm.w32(srv.buf + 12, 0);
        vm.w32(srv.buf + 20, 0);
        vm.call(srv.handler, &[1, srv.buf, 128, 0]);
        assert_eq!(vm.r32(srv.buf + 12), 1, "cmd=0x{cmd:x} buf[12]");
        assert_eq!(vm.r32(srv.buf + 20), 1, "cmd=0x{cmd:x} buf[20]");
    }

    // cmd=0x14 (PadGetPortMax) -> 2 physical ports.
    vm.w32(srv.buf, 0x14);
    vm.w32(srv.buf + 12, 0);
    vm.w32(srv.buf + 20, 0);
    vm.call(srv.handler, &[1, srv.buf, 128, 0]);
    assert_eq!(vm.r32(srv.buf + 12), 2);
    assert_eq!(vm.r32(srv.buf + 20), 2);
}

#[test]
fn cdvdfsv_ncmd_thread_enlarged_buffer_and_read_chain_ee_and_iop() {
    let mut vm = MiniIopVm::new();
    // Seed 3 test sectors with distinct byte patterns.
    let mut sec100 = [0u8; 2048];
    sec100.fill(0xA5);
    let mut sec101 = [0u8; 2048];
    sec101.fill(0x5A);
    let mut sec200 = [0u8; 2048];
    sec200.fill(0xC3);
    vm.cdvd_sectors.insert(100, sec100);
    vm.cdvd_sectors.insert(101, sec101);
    vm.cdvd_sectors.insert(200, sec200);

    let (entry, _) = vm.load_irx(0x0002_0000, &build_cdvdfsv_irx());
    assert_eq!(vm.call(entry, &[0, 0, 0, 0]), 0);

    // `STATE_CDVD_READ_BUF` is allocated during `CDVDFSV._start`.
    assert_ne!(vm.r32(STATE_CDVD_READ_BUF as u32), 0);

    // Locate `lbl_ncmd_thread` by finding the `addiu $a1, $zero, 2048` (`0x2405_0800`)
    // allocation inside `CDVDFSV` and verifying `search_buf` is >= 1024 B past `ncmd_buf`.
    let rel = relocate_irx_elf(&build_cdvdfsv_irx(), 0x0002_0000).expect("CDVDFSV");
    let words: Vec<u32> =
        rel.image.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    // `addiu $a1, $zero, 2048` (0x2405_0800) precedes `imp_alloc` in `lbl_ncmd_thread`.
    let alloc_idx = words
        .iter()
        .position(|&w| w == 0x2405_0800)
        .expect("lbl_ncmd_thread must allocate 2048 bytes");
    // Walk back 4 words to `addiu $sp, $sp, -32` (`0x27BD_FFE0`) = `lbl_ncmd_thread` entry.
    let ncmd_th_pc = 0x0002_0000 + ((alloc_idx - 4) as u32) * 4;
    assert_eq!(vm.r32(ncmd_th_pc), 0x27BD_FFE0);
    vm.call(ncmd_th_pc, &[0, 0, 0, 0]);

    let ncmd_srv = *vm.rpc_servers.get(&SID_CDVDFSV_NCMD).expect("0x80000595 registered");
    let srch_srv = *vm.rpc_servers.get(&SID_CDVDFSV_SEARCH).expect("0x80000597 registered");
    assert!(
        srch_srv.buf >= ncmd_srv.buf + 1024,
        "ncmd_buf (0x{:x}) must have >= 1024 B before search_buf (0x{:x}) for 788 B sceCdReadChain",
        ncmd_srv.buf,
        srch_srv.buf
    );

    // Build a 788-byte `fno=0x0f` (`sceCdReadChain`) payload with:
    //   entry 0: lbn=100, sectors=2, ee_dest=0x0004_0000 (EE RAM)
    //   entry 1: lbn=200, sectors=1, iop_dest=0x0010_0001 (bit 0 = IOP RAM 0x0010_0000)
    //   entry 2: sentinel 0xFFFF_FFFF
    let buf = ncmd_srv.buf;
    vm.w32(buf, 100);
    vm.w32(buf + 4, 2);
    vm.w32(buf + 8, 0x0004_0000);
    vm.w32(buf + 12, 200);
    vm.w32(buf + 16, 1);
    vm.w32(buf + 20, 0x0010_0001);
    vm.w32(buf + 24, 0xFFFF_FFFF);
    vm.w32(buf + 28, 0xFFFF_FFFF);
    vm.w32(buf + 32, 0xFFFF_FFFF);

    vm.call(ncmd_srv.handler, &[0x0F, buf, 788, 0]);
    assert_eq!(vm.r32(buf), 1, "fno=0x0f must return 1");
    assert_eq!(vm.mock_cd_reads.len(), 2, "chain must execute both EE and IOP entries");
    assert!(vm.ee_ram[0x0004_0000..0x0004_0800].iter().all(|&b| b == 0xA5));
    assert!(vm.ee_ram[0x0004_0800..0x0004_1000].iter().all(|&b| b == 0x5A));
    assert!(vm.iop_ram[0x0010_0000..0x0010_0800].iter().all(|&b| b == 0xC3));
}

#[test]
fn cdvdfsv_stream_tracks_bufmax_and_active_state() {
    let mut vm = MiniIopVm::new();
    let mut sec42 = [0u8; 2048];
    sec42.fill(0x7E);
    vm.cdvd_sectors.insert(42, sec42);

    let (entry, _) = vm.load_irx(0x0002_0000, &build_cdvdfsv_irx());
    assert_eq!(vm.call(entry, &[0, 0, 0, 0]), 0);
    let rel = relocate_irx_elf(&build_cdvdfsv_irx(), 0x0002_0000).expect("CDVDFSV");
    let words: Vec<u32> =
        rel.image.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let alloc_idx = words.iter().position(|&w| w == 0x2405_0800).expect("2048 alloc");
    let ncmd_th_pc = 0x0002_0000 + ((alloc_idx - 4) as u32) * 4;
    vm.call(ncmd_th_pc, &[0, 0, 0, 0]);

    let srv = *vm.rpc_servers.get(&SID_CDVDFSV_NCMD).expect("0x80000595 registered");
    let buf = srv.buf;

    // 1. StInit (cmd=5): bufmax=300 (Maximo), bankmax=3, iop_buf=0x4ab00.
    vm.w32(buf, 300);
    vm.w32(buf + 4, 3);
    vm.w32(buf + 8, 0x0004_AB00);
    vm.w32(buf + 12, 5);
    vm.call(srv.handler, &[0x09, buf, 20, 0]);
    assert_eq!(vm.r32(buf), 1);

    // 2. StStat (cmd=6) before StStart -> 0 (inactive).
    vm.w32(buf + 12, 6);
    vm.call(srv.handler, &[0x09, buf, 20, 0]);
    assert_eq!(vm.r32(buf), 0);

    // 3. StStart (cmd=1, lsn=42) -> StStat reports bufmax (300).
    vm.w32(buf, 42);
    vm.w32(buf + 12, 1);
    vm.call(srv.handler, &[0x09, buf, 20, 0]);
    assert_eq!(vm.r32(buf), 1);
    assert_eq!(vm.r32(STATE_CDVD_STREAM_LSN as u32), 42);

    vm.w32(buf + 12, 6);
    vm.call(srv.handler, &[0x09, buf, 20, 0]);
    assert_eq!(vm.r32(buf), 300);

    // 4. StRead (cmd=2, sectors=1, ee_buf=0x0005_0000) -> reads sector 42 and advances LSN.
    vm.w32(buf, 0);
    vm.w32(buf + 4, 1);
    vm.w32(buf + 8, 0x0005_0000);
    vm.w32(buf + 12, 2);
    vm.call(srv.handler, &[0x09, buf, 20, 0]);
    assert_eq!(vm.r32(buf), 1);
    assert_eq!(vm.r32(buf + 4), 0);
    assert_eq!(vm.r32(STATE_CDVD_STREAM_LSN as u32), 43);
    assert!(vm.ee_ram[0x0005_0000..0x0005_0800].iter().all(|&b| b == 0x7E));

    // 5. StStop (cmd=3) -> StStat returns 0; StResume (cmd=8) -> StStat returns 300.
    vm.w32(buf + 12, 3);
    vm.call(srv.handler, &[0x09, buf, 20, 0]);
    vm.w32(buf + 12, 6);
    vm.call(srv.handler, &[0x09, buf, 20, 0]);
    assert_eq!(vm.r32(buf), 0);

    vm.w32(buf + 12, 8);
    vm.call(srv.handler, &[0x09, buf, 20, 0]);
    vm.w32(buf + 12, 6);
    vm.call(srv.handler, &[0x09, buf, 20, 0]);
    assert_eq!(vm.r32(buf), 300);
}

#[test]
fn cdvdfsv_searchfile_rmw_preserves_surrounding_ee_bytes_for_292_and_300() {
    let mut vm = MiniIopVm::new();
    let mut name = [0u8; 16];
    name[..12].copy_from_slice(b"TEST.BIN;1\0\0");
    vm.mock_search = Some((0x1234, 0x5678, name));

    let (entry, _) = vm.load_irx(0x0002_0000, &build_cdvdfsv_irx());
    assert_eq!(vm.call(entry, &[0, 0, 0, 0]), 0);
    let rel = relocate_irx_elf(&build_cdvdfsv_irx(), 0x0002_0000).expect("CDVDFSV");
    let words: Vec<u32> =
        rel.image.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let alloc_idx = words.iter().position(|&w| w == 0x2405_0800).expect("2048 alloc");
    let ncmd_th_pc = 0x0002_0000 + ((alloc_idx - 4) as u32) * 4;
    vm.call(ncmd_th_pc, &[0, 0, 0, 0]);

    let srv = *vm.rpc_servers.get(&SID_CDVDFSV_SEARCH).expect("0x80000597 registered");
    let buf = srv.buf;

    // 1. 300-byte wire (`send=300`, 36-byte struct) at 16B-aligned `0x0006_0000`:
    //    uses direct SIF0 DMA (no `SIFCMD 17h` round-trip) and leaves bytes
    //    before `0x0006_0000` and past the 48-byte quadword span untouched.
    vm.ee_ram[0x0005_FFF0..0x0006_0050].fill(0xEE);
    let path = b"\\TEST.BIN;1\0";
    vm.iop_ram[(buf + 36) as usize..(buf + 36) as usize + path.len()].copy_from_slice(path);
    vm.w32(buf + 292, 0x0006_0000);
    vm.w32(buf + 296, 0);
    vm.call(srv.handler, &[0, buf, 300, 0]);
    assert_eq!(vm.r32(buf), 1);
    assert!(vm.ee_ram[0x0005_FFF0..0x0006_0000].iter().all(|&b| b == 0xEE));
    assert_eq!(vm.ee_r32(0x0006_0000), 0x1234);
    assert_eq!(vm.ee_r32(0x0006_0004), 0x5678);
    assert_eq!(vm.ee_r32(0x0006_0020), 0); // 36-byte struct tail word
    assert!(
        vm.ee_ram[0x0006_0030..0x0006_0050].iter().all(|&b| b == 0xEE),
        "aligned SearchFile DMA must not overrun past the 48-byte quadword span"
    );

    // 2. Unaligned 300-byte wire at `0x0006_0104` (misalignment = 4):
    vm.ee_ram[0x0006_0100..0x0006_0140].fill(0xDD);
    vm.iop_ram[(buf + 36) as usize..(buf + 36) as usize + path.len()].copy_from_slice(path);
    vm.w32(buf + 292, 0x0006_0104);
    vm.w32(buf + 296, 0);
    vm.call(srv.handler, &[0, buf, 300, 0]);
    assert_eq!(vm.r32(buf), 1);
    assert!(vm.ee_ram[0x0006_0100..0x0006_0104].iter().all(|&b| b == 0xDD));
    assert_eq!(vm.ee_r32(0x0006_0104), 0x1234);
    assert_eq!(vm.ee_r32(0x0006_0108), 0x5678);
    assert!(vm.ee_ram[0x0006_0128..0x0006_0140].iter().all(|&b| b == 0xDD));

    // 3. Unaligned 292-byte early-SDK wire at `0x0006_0208` (32-byte struct, mis = 8):
    vm.ee_ram[0x0006_0200..0x0006_0240].fill(0xCC);
    vm.iop_ram[(buf + 32) as usize..(buf + 32) as usize + path.len()].copy_from_slice(path);
    vm.w32(buf + 288, 0x0006_0208);
    vm.call(srv.handler, &[0, buf, 292, 0]);
    assert_eq!(vm.r32(buf), 1);
    assert!(vm.ee_ram[0x0006_0200..0x0006_0208].iter().all(|&b| b == 0xCC));
    assert_eq!(vm.ee_r32(0x0006_0208), 0x1234);
    assert_eq!(vm.ee_r32(0x0006_020C), 0x5678);
    assert!(vm.ee_ram[0x0006_0228..0x0006_0240].iter().all(|&b| b == 0xCC));
}

#[test]
fn cdvdman_searchfile_caches_directory_sectors_and_invalidates_on_init_stop() {
    let mut vm = MiniIopVm::new();
    vm.cdvd_sectors = build_iso9660_sectors(&[
        ("ALPHA.BIN;1", 500, 4096),
        ("BETA.BIN;1", 600, 8192),
        ("GAMMA.BIN;1", 700, 1024),
    ]);

    let (entry, exp_opt) = vm.load_irx(0x0001_0000, &build_cdvdman_irx());
    let exp = exp_opt.expect("CDVDMAN export table");
    assert_eq!(vm.call(entry, &[0, 0, 0, 0]), 0);

    // `_start` must enable IOP IRQ 2 (CDVD) without enabling unhandled DMA ch 3 IRQ in `DICR`.
    assert_ne!(vm.imask & (1 << 2), 0, "CDVDMAN._start must unmask IOP IRQ 2");
    assert_eq!(vm.dicr & (1 << 19), 0, "CDVDMAN._start must not latch unhandled DMA ch 3 IRQ");

    let fn_init = vm.export_fn(exp, 0x04);
    let fn_search = vm.export_fn(exp, 0x0A);
    let fn_stop = vm.export_fn(exp, 0x0F);

    let fp_out = 0x0012_0000u32;
    let path_buf = 0x0012_0100u32;

    // Seed stale garbage into `fp_out + 8..24` to verify `sceCdSearchFile` clears `name[16]`.
    vm.iop_ram[(fp_out + 8) as usize..(fp_out + 24) as usize].fill(0xFE);

    // Search 1 (cold): reads PVD (LBA 16) + root dir (LBA 20) = 2 hardware reads.
    let p1 = b"\\ALPHA.BIN;1\0";
    vm.iop_ram[path_buf as usize..path_buf as usize + p1.len()].copy_from_slice(p1);
    assert_eq!(vm.call(fn_search, &[fp_out, path_buf, 0, 0]), 1);
    assert_eq!(vm.r32(fp_out), 500);
    assert_eq!(vm.r32(fp_out + 4), 4096);
    assert_eq!(
        &vm.iop_ram[(fp_out + 8) as usize..(fp_out + 24) as usize],
        b"ALPHA.BIN;1\0\0\0\0\0"
    );
    assert_eq!(vm.cdvd_hw_reads, 2);

    // Searches 2..4 (warm): MUST hit the 16-sector directory cache (0 extra hardware reads).
    for &(path, exp_lba, exp_sz) in &[
        (b"\\BETA.BIN;1\0".as_slice(), 600u32, 8192u32),
        (b"\\GAMMA.BIN;1\0".as_slice(), 700, 1024),
        (b"\\ALPHA.BIN;1\0".as_slice(), 500, 4096),
    ] {
        vm.iop_ram[path_buf as usize..path_buf as usize + path.len()].copy_from_slice(path);
        assert_eq!(vm.call(fn_search, &[fp_out, path_buf, 0, 0]), 1);
        assert_eq!(vm.r32(fp_out), exp_lba);
        assert_eq!(vm.r32(fp_out + 4), exp_sz);
    }
    assert_eq!(vm.cdvd_hw_reads, 2, "repeated searches must serve PVD and root dir from cache");

    // `sceCdInit` invalidates the cache -> next search performs 2 hardware reads again.
    assert_eq!(vm.call(fn_init, &[0, 0, 0, 0]), 1);
    assert_eq!(vm.call(fn_search, &[fp_out, path_buf, 0, 0]), 1);
    assert_eq!(vm.cdvd_hw_reads, 4);

    // `sceCdStop` invalidates the cache as well.
    assert_eq!(vm.call(fn_stop, &[0, 0, 0, 0]), 1);
    assert_eq!(vm.call(fn_search, &[fp_out, path_buf, 0, 0]), 1);
    assert_eq!(vm.cdvd_hw_reads, 6);
}

#[test]
fn sio2man_multitap_hooks_default_and_tail_call_callbacks() {
    let mut vm = MiniIopVm::new();
    let (entry, exp_opt) = vm.load_irx(0x0001_0000, &build_sio2man_irx());
    let exp = exp_opt.expect("SIO2MAN export table");
    assert_eq!(vm.call(entry, &[0, 0, 0, 0]), 0);

    let set_change = vm.export_fn(exp, 0x35);
    let set_max = vm.export_fn(exp, 0x36);
    let set_max2 = vm.export_fn(exp, 0x37);
    let set_upd = vm.export_fn(exp, 0x38);
    let mtap_change = vm.export_fn(exp, 0x39);
    let mtap_max = vm.export_fn(exp, 0x3A);
    let mtap_max2 = vm.export_fn(exp, 0x3B);
    let mtap_upd = vm.export_fn(exp, 0x3C);

    // Defaults when no multitap callbacks are installed: 0, 1, 1, 0.
    assert_eq!(vm.call(mtap_change, &[0, 0, 0, 0]), 0);
    assert_eq!(vm.call(mtap_max, &[0, 0, 0, 0]), 1);
    assert_eq!(vm.call(mtap_max2, &[0, 0, 0, 0]), 1);
    assert_eq!(vm.call(mtap_upd, &[0, 0, 0, 0]), 0);

    // Install a tiny MIPS I callback returning `a0 + 4` and verify tail-call dispatch.
    let cb_addr = 0x0013_0000u32;
    let mut cb = Assembler::new(cb_addr);
    cb.addiu(reg::V0, reg::A0, 4);
    cb.jr(reg::RA);
    cb.nop();
    let cb_bytes = cb.finish();
    vm.iop_ram[cb_addr as usize..cb_addr as usize + cb_bytes.len()].copy_from_slice(&cb_bytes);

    for (setter, getter, arg) in [
        (set_change, mtap_change, 1u32),
        (set_max, mtap_max, 2),
        (set_max2, mtap_max2, 3),
        (set_upd, mtap_upd, 4),
    ] {
        vm.call(setter, &[cb_addr, 0, 0, 0]);
        assert_eq!(vm.call(getter, &[arg, 0, 0, 0]), arg + 4);
    }
}
