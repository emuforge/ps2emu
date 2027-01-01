//! Unit tests for Phase 5 Wave P5-4 (`HOM-3228`):
//! - `MCSERV` `fno=0xFE` / `0x70` (`mcInit`) reply layout and state reset (`P_SEEN` / `McGetDir` cursor)
//! - `MCSERV` `fno=0x01` / `0x78` (`mcGetInfo`) reply layout, 192-byte `mcEndParam_t`
//!   (`format` at `+0x08`, `+0x30`, `+0x90`), sync/change transitions (`-1`/`-2`/`0`/`-10`),
//!   and slot >= 1 probe isolation (does not wipe slot 0 state)
//! - `MCSERV` `fno=0x12` / `0x81` (`mcGetEntSpace`) directory path resolution,
//!   `MC_RES_NO_ENTRY (-4)` on missing paths or regular files, and reusable slot counting
//! - `MCSERV` `fno=0x0D` / `0x76` (`mcGetDir`) `flags=0` start and `flags!=0` continuation
//!   across cluster boundaries until exhaustion
//! - `MCSERV` `fno=0x15` (`mcGetSlotMax`) port bounds

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use ps2_bios::iop_mc::{build_mcman_irx, build_mcserv_irx};
use ps2_bios::iop_state::{IOP_DMA_SIF0, IOP_RAM_SIZE, STATE_MC_STATE_PTR};
use ps2_bios::irx::{EXPORT_MAGIC, IMPORT_MAGIC, relocate_irx_elf};
use ps2_bios::mips::reg;
use ps2_bios::sif_rpc::SID_MCSERV;

const HALT_PC: u32 = 0x001F_FFF0;

/// Minimal 8 MB PS2 memory card flash model backing `SIO2MAN 19h` transfers.
struct MockMemcard {
    present: bool,
    /// Sparse map of 528-byte flash pages (512 data + 16 spare). Unwritten pages read as 0xFF.
    pages: BTreeMap<u32, [u8; 528]>,
    cur_page: u32,
    cur_offset: usize,
}

impl MockMemcard {
    fn new(present: bool) -> Self {
        Self { present, pages: BTreeMap::new(), cur_page: 0, cur_offset: 0 }
    }

    fn read_page(&self, page: u32) -> [u8; 528] {
        self.pages.get(&page).copied().unwrap_or([0xFF; 528])
    }

    fn xfer(&mut self, input: &[u8]) -> (u32, Vec<u8>) {
        let mut out = vec![0xFFu8; input.len()];
        if !self.present || input.len() < 2 || input[0] != 0x81 {
            return (0x0001_D100, out);
        }
        match input[1] {
            0x11 => {
                // Probe: RECV1 == 0x1100, out[2] == 0x2B, out[3] == 0x55.
                if out.len() >= 4 {
                    out[2] = 0x2B;
                    out[3] = 0x55;
                }
            }
            0x21..=0x23 => {
                // Start Erase / Write / Read: 32-bit little-endian page at input[2..6].
                if input.len() >= 6 {
                    self.cur_page = u32::from_le_bytes(input[2..6].try_into().unwrap());
                    self.cur_offset = 0;
                }
            }
            0x82 => {
                // Erase 16-page block starting at cur_page & !15.
                let base = self.cur_page & !15;
                for p in base..base + 16 {
                    self.pages.remove(&p);
                }
            }
            0x42 => {
                // Write chunk: input[2] = len, input[3..3+len] = data.
                if input.len() >= 3 {
                    let len = input[2] as usize;
                    if 3 + len <= input.len() && self.cur_offset + len <= 528 {
                        let entry = self.pages.entry(self.cur_page).or_insert([0xFF; 528]);
                        entry[self.cur_offset..self.cur_offset + len]
                            .copy_from_slice(&input[3..3 + len]);
                        self.cur_offset += len;
                    }
                }
            }
            0x43 => {
                // Read chunk: input[2] = len, payload at out[4..4+len].
                if input.len() >= 3 {
                    let len = input[2] as usize;
                    if 4 + len <= out.len() && self.cur_offset + len <= 528 {
                        let page = self.read_page(self.cur_page);
                        out[4..4 + len]
                            .copy_from_slice(&page[self.cur_offset..self.cur_offset + len]);
                        self.cur_offset += len;
                    }
                }
            }
            0x81 => {
                // Commit / End.
                if out.len() >= 4 {
                    out[3] = 0x55;
                }
            }
            _ => {}
        }
        (0x0000_1100, out)
    }
}

type TrapFn = Box<dyn FnMut(&mut MiniIopVm)>;
type LoadedIrx = (u32, BTreeMap<u16, u32>, BTreeMap<(String, u16), u32>);

/// Minimal R3000A (MIPS I) interpreter with accurate branch-delay and
/// 1-instruction load-delay slot behavior for testing `MCMAN` + `MCSERV`.
struct MiniIopVm {
    ram: Vec<u8>,
    ee_ram: BTreeMap<u32, Vec<u8>>,
    gpr: [u32; 32],
    pc: u32,
    hi: u32,
    lo: u32,
    next_alloc: u32,
    traps: BTreeMap<u32, TrapFn>,
    cards: [MockMemcard; 2],
    registered_rpc: Option<(u32, u32, u32)>, // (sid, handler_pc, rpc_buf)
    dma_writes: Vec<(u32, Vec<u8>)>,         // (ee_dst, bytes)
}

impl MiniIopVm {
    fn new(port0_card: bool, port1_card: bool) -> Self {
        let mut vm = Self {
            ram: vec![0u8; IOP_RAM_SIZE as usize],
            ee_ram: BTreeMap::new(),
            gpr: [0; 32],
            pc: HALT_PC,
            hi: 0,
            lo: 0,
            next_alloc: 0x0008_0000,
            traps: BTreeMap::new(),
            cards: [MockMemcard::new(port0_card), MockMemcard::new(port1_card)],
            registered_rpc: None,
            dma_writes: Vec::new(),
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
        if phys >= 0x1F80_0000 {
            return;
        }
        let p = (addr & 0x001F_FFFF) as usize;
        self.ram[p..p + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn read_u32(&self, addr: u32) -> u32 {
        let phys = addr & 0x1FFF_FFFF;
        if phys == (IOP_DMA_SIF0 & 0x1FFF_FFFF) + 8 {
            return 0; // SIF0 always idle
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

    fn read_bytes(&self, addr: u32, len: usize) -> Vec<u8> {
        let p = (addr & 0x001F_FFFF) as usize;
        self.ram[p..p + len].to_vec()
    }

    fn install_trap<F: FnMut(&mut MiniIopVm) + 'static>(&mut self, addr: u32, f: F) {
        self.traps.insert(addr, Box::new(f));
        self.write_u32(addr, 0x03E0_0008); // jr $ra
        self.write_u32(addr + 4, 0);
    }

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
        let mut pending_load: Option<(usize, u32)> = None;

        for step in 0..max_steps {
            if self.pc == HALT_PC {
                if let Some((r, v)) = pending_load.take()
                    && r != 0
                {
                    self.gpr[r] = v;
                }
                return self.gpr[reg::V0 as usize];
            }
            assert!(
                self.pc >= 0x0000_0200 && self.pc < IOP_RAM_SIZE,
                "invalid IOP PC 0x{:08X} at step {step}",
                self.pc
            );
            if let Some(mut f) = self.traps.remove(&self.pc) {
                if let Some((r, v)) = pending_load.take()
                    && r != 0
                {
                    self.gpr[r] = v;
                }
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

            let prev_load = pending_load.take();
            let mut wrote_reg: Option<usize> = None;
            let mut new_load: Option<(usize, u32)> = None;

            match op {
                0x00 => match funct {
                    0x00 => {
                        self.gpr[rd] = self.gpr[rt] << shamt;
                        wrote_reg = Some(rd);
                    }
                    0x02 => {
                        self.gpr[rd] = self.gpr[rt] >> shamt;
                        wrote_reg = Some(rd);
                    }
                    0x03 => {
                        self.gpr[rd] = ((self.gpr[rt] as i32) >> shamt) as u32;
                        wrote_reg = Some(rd);
                    }
                    0x04 => {
                        self.gpr[rd] = self.gpr[rt] << (self.gpr[rs] & 0x1F);
                        wrote_reg = Some(rd);
                    }
                    0x06 => {
                        self.gpr[rd] = self.gpr[rt] >> (self.gpr[rs] & 0x1F);
                        wrote_reg = Some(rd);
                    }
                    0x08 => branch_target = self.gpr[rs],
                    0x09 => {
                        let target = self.gpr[rs];
                        self.gpr[rd] = cur_pc.wrapping_add(8);
                        wrote_reg = Some(rd);
                        branch_target = target;
                    }
                    0x10 => {
                        self.gpr[rd] = self.hi;
                        wrote_reg = Some(rd);
                    }
                    0x12 => {
                        self.gpr[rd] = self.lo;
                        wrote_reg = Some(rd);
                    }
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
                    0x20 | 0x21 => {
                        self.gpr[rd] = self.gpr[rs].wrapping_add(self.gpr[rt]);
                        wrote_reg = Some(rd);
                    }
                    0x22 | 0x23 => {
                        self.gpr[rd] = self.gpr[rs].wrapping_sub(self.gpr[rt]);
                        wrote_reg = Some(rd);
                    }
                    0x24 => {
                        self.gpr[rd] = self.gpr[rs] & self.gpr[rt];
                        wrote_reg = Some(rd);
                    }
                    0x25 => {
                        self.gpr[rd] = self.gpr[rs] | self.gpr[rt];
                        wrote_reg = Some(rd);
                    }
                    0x26 => {
                        self.gpr[rd] = self.gpr[rs] ^ self.gpr[rt];
                        wrote_reg = Some(rd);
                    }
                    0x27 => {
                        self.gpr[rd] = !(self.gpr[rs] | self.gpr[rt]);
                        wrote_reg = Some(rd);
                    }
                    0x2A => {
                        self.gpr[rd] = u32::from((self.gpr[rs] as i32) < (self.gpr[rt] as i32));
                        wrote_reg = Some(rd);
                    }
                    0x2B => {
                        self.gpr[rd] = u32::from(self.gpr[rs] < self.gpr[rt]);
                        wrote_reg = Some(rd);
                    }
                    _ => panic!("unhandled SPECIAL funct 0x{funct:02X} at 0x{cur_pc:08X}"),
                },
                0x01 => {
                    let take = match rt {
                        0x00 => (self.gpr[rs] as i32) < 0,
                        0x01 => (self.gpr[rs] as i32) >= 0,
                        0x10 => {
                            self.gpr[31] = cur_pc.wrapping_add(8);
                            wrote_reg = Some(31);
                            (self.gpr[rs] as i32) < 0
                        }
                        0x11 => {
                            self.gpr[31] = cur_pc.wrapping_add(8);
                            wrote_reg = Some(31);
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
                    wrote_reg = Some(31);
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
                0x08 | 0x09 => {
                    self.gpr[rt] = self.gpr[rs].wrapping_add(simm as u32);
                    wrote_reg = Some(rt);
                }
                0x0A => {
                    self.gpr[rt] = u32::from((self.gpr[rs] as i32) < simm);
                    wrote_reg = Some(rt);
                }
                0x0B => {
                    self.gpr[rt] = u32::from(self.gpr[rs] < (simm as u32));
                    wrote_reg = Some(rt);
                }
                0x0C => {
                    self.gpr[rt] = self.gpr[rs] & u32::from(imm);
                    wrote_reg = Some(rt);
                }
                0x0D => {
                    self.gpr[rt] = self.gpr[rs] | u32::from(imm);
                    wrote_reg = Some(rt);
                }
                0x0E => {
                    self.gpr[rt] = self.gpr[rs] ^ u32::from(imm);
                    wrote_reg = Some(rt);
                }
                0x0F => {
                    self.gpr[rt] = u32::from(imm) << 16;
                    wrote_reg = Some(rt);
                }
                0x20 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    new_load = Some((rt, self.read_u8(a) as i8 as i32 as u32));
                }
                0x21 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    new_load = Some((rt, self.read_u16(a) as i16 as i32 as u32));
                }
                0x23 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    new_load = Some((rt, self.read_u32(a)));
                }
                0x24 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    new_load = Some((rt, u32::from(self.read_u8(a))));
                }
                0x25 => {
                    let a = self.gpr[rs].wrapping_add(simm as u32);
                    new_load = Some((rt, u32::from(self.read_u16(a))));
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

            if let Some((r, v)) = prev_load
                && r != 0
                && wrote_reg != Some(r)
            {
                self.gpr[r] = v;
            }
            pending_load = new_load;
            self.gpr[0] = 0;
            self.pc = delay_pc;
            next_pc = branch_target;
        }
        panic!("VM exceeded {max_steps} steps at PC=0x{:08X}", self.pc);
    }
}

struct McHarness {
    vm: MiniIopVm,
    rpc_handler: u32,
    rpc_buf: u32,
}

impl McHarness {
    fn boot(port0_card: bool, port1_card: bool) -> Self {
        let mut vm = MiniIopVm::new(port0_card, port1_card);

        // Install kernel traps at 0x001E_8000..0x001E_8050.
        let trap_reg_lib = 0x001E_8000u32;
        let trap_alloc = 0x001E_8010u32;
        let trap_sio_xfer = 0x001E_8020u32;
        let trap_reg_rpc = 0x001E_8030u32;
        let trap_sif_dma = 0x001E_8040u32;
        let trap_get_other = 0x001E_8050u32;

        vm.install_trap(trap_reg_lib, |v| {
            v.gpr[reg::V0 as usize] = 0;
        });
        vm.install_trap(trap_alloc, |v| {
            let size = (v.gpr[reg::A1 as usize] + 15) & !15;
            let ptr = v.next_alloc;
            v.next_alloc += size;
            v.gpr[reg::V0 as usize] = ptr;
        });
        vm.install_trap(trap_sio_xfer, |v| {
            let desc = v.gpr[reg::A0 as usize];
            let port = (v.read_u32(desc) & 1) as usize;
            let len = v.read_u32(desc + 4) as usize;
            let in_ptr = v.read_u32(desc + 8);
            let out_ptr = v.read_u32(desc + 12);
            let input = v.read_bytes(in_ptr, len);
            let (recv1, output) = v.cards[port].xfer(&input);
            v.write_bytes(out_ptr, &output);
            v.write_u32(desc + 16, recv1);
            v.gpr[reg::V0 as usize] = 1;
        });
        vm.install_trap(trap_reg_rpc, |v| {
            let sid = v.gpr[reg::A1 as usize];
            let handler = v.gpr[reg::A2 as usize];
            let buf = v.gpr[reg::A3 as usize];
            v.registered_rpc = Some((sid, handler, buf));
            v.gpr[reg::V0 as usize] = 0;
        });
        vm.install_trap(trap_sif_dma, |v| {
            let desc = v.gpr[reg::A0 as usize];
            let count = v.gpr[reg::A1 as usize];
            for i in 0..count {
                let d = desc + i * 16;
                let src = v.read_u32(d);
                let dst = v.read_u32(d + 4);
                let size = v.read_u32(d + 8) as usize;
                let data = v.read_bytes(src, size);
                v.ee_ram.insert(dst, data.clone());
                v.dma_writes.push((dst, data));
            }
            v.gpr[reg::V0 as usize] = 1;
        });
        vm.install_trap(trap_get_other, |v| {
            let ee_src = v.gpr[reg::A1 as usize];
            let iop_dst = v.gpr[reg::A2 as usize];
            let size = v.gpr[reg::A3 as usize] as usize;
            let data = v.ee_ram.get(&ee_src).cloned().unwrap_or_else(|| vec![0u8; size]);
            let copy_len = size.min(data.len());
            v.write_bytes(iop_dst, &data[..copy_len]);
            v.gpr[reg::V0 as usize] = 0;
        });

        let (mcman_entry, mcman_exps, mcman_imps) = vm.load_irx(&build_mcman_irx(), 0x0001_0000);
        vm.patch_stub(mcman_imps[&("loadcore".into(), 0x06)], trap_reg_lib);
        vm.patch_stub(mcman_imps[&("sysmem".into(), 0x04)], trap_alloc);
        vm.patch_stub(mcman_imps[&("sio2man".into(), 0x19)], trap_sio_xfer);

        let (mcserv_entry, _, mcserv_imps) = vm.load_irx(&build_mcserv_irx(), 0x0003_0000);
        vm.patch_stub(mcserv_imps[&("sysmem".into(), 0x04)], trap_alloc);
        vm.patch_stub(mcserv_imps[&("sifcmd".into(), 0x11)], trap_reg_rpc);
        vm.patch_stub(mcserv_imps[&("sifcmd".into(), 0x17)], trap_get_other);
        vm.patch_stub(mcserv_imps[&("sifman".into(), 0x07)], trap_sif_dma);
        for (&(ref lib, idx), &stub) in &mcserv_imps {
            if lib == "mcman" {
                let target = mcman_exps[&idx];
                vm.patch_stub(stub, target);
            }
        }

        assert_eq!(vm.call(mcman_entry, &[], 500_000), 0);
        assert_ne!(vm.read_u32(STATE_MC_STATE_PTR as u32), 0);
        assert_eq!(vm.call(mcserv_entry, &[], 500_000), 0);

        let (sid, rpc_handler, rpc_buf) = vm.registered_rpc.expect("MCSERV registered RPC");
        assert_eq!(sid, SID_MCSERV);

        Self { vm, rpc_handler, rpc_buf }
    }

    fn rpc_call(&mut self, fno: u32, send_words: &[u32]) -> u32 {
        self.vm.dma_writes.clear();
        for i in 0..64u32 {
            self.vm.write_u32(self.rpc_buf + i * 4, 0);
        }
        for (i, &w) in send_words.iter().enumerate() {
            self.vm.write_u32(self.rpc_buf + (i as u32) * 4, w);
        }
        let ret_ptr = self.vm.call(
            self.rpc_handler,
            &[fno, self.rpc_buf, (send_words.len() * 4) as u32],
            5_000_000,
        );
        assert_eq!(ret_ptr, self.rpc_buf);
        self.vm.read_u32(self.rpc_buf)
    }

    fn rpc_call_name(
        &mut self,
        fno: u32,
        port_slot: (u32, u32),
        flags: u32,
        maxent: u32,
        ee_ptr: u32,
        name: &str,
    ) -> i32 {
        self.vm.dma_writes.clear();
        for i in 0..128u32 {
            self.vm.write_u32(self.rpc_buf + i * 4, 0);
        }
        self.vm.write_u32(self.rpc_buf, port_slot.0);
        self.vm.write_u32(self.rpc_buf + 4, port_slot.1);
        self.vm.write_u32(self.rpc_buf + 8, flags);
        self.vm.write_u32(self.rpc_buf + 12, maxent);
        self.vm.write_u32(self.rpc_buf + 16, ee_ptr);
        self.vm.write_bytes(self.rpc_buf + 20, name.as_bytes());
        self.vm.write_u8(self.rpc_buf + 20 + name.len() as u32, 0);
        let ret_ptr = self.vm.call(self.rpc_handler, &[fno, self.rpc_buf, 1044], 5_000_000);
        assert_eq!(ret_ptr, self.rpc_buf);
        self.vm.read_u32(self.rpc_buf) as i32
    }

    fn rpc_reply_word(&self, index: u32) -> u32 {
        self.vm.read_u32(self.rpc_buf + index * 4)
    }

    fn mc_format(&mut self, port: u32, slot: u32) -> i32 {
        self.rpc_call(0x10, &[0, port, slot]) as i32
    }

    fn mc_getinfo(&mut self, fno: u32, port: u32, slot: u32, ee_end_param: u32) -> (i32, u32, u32) {
        let res = self.rpc_call(fno, &[0, port, slot, 0, 0, 0, 0, ee_end_param]) as i32;
        (res, self.rpc_reply_word(1), self.rpc_reply_word(2))
    }
}

fn rd32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn cstr_name(entry64: &[u8]) -> String {
    let raw = &entry64[32..64];
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).into_owned()
}

#[test]
fn mcserv_fno_fe_and_70_reply_layout_and_resets_seen_state() {
    let mut h = McHarness::boot(true, false);
    assert_eq!(h.mc_format(0, 0), 0);

    // fno=0xFE returns [0, 0x0220, 0x0220] and resets per-port P_SEEN.
    let res = h.rpc_call(0xFE, &[0; 12]) as i32;
    assert_eq!(res, 0);
    assert_eq!(h.rpc_reply_word(1), 0x0220);
    assert_eq!(h.rpc_reply_word(2), 0x0220);

    // First mcGetInfo after mcInit reports MC_RES_CHANGED (-1); second reports 0.
    let (r1, _, _) = h.mc_getinfo(0x01, 0, 0, 0x0020_0000);
    let (r2, _, _) = h.mc_getinfo(0x01, 0, 0, 0x0020_0000);
    assert_eq!(r1, -1);
    assert_eq!(r2, 0);

    // Calling fno=0x70 (xmcserv alias) also returns [0, 0x0220, 0x0220] and resets P_SEEN.
    let res70 = h.rpc_call(0x70, &[0; 12]) as i32;
    assert_eq!(res70, 0);
    assert_eq!(h.rpc_reply_word(1), 0x0220);
    assert_eq!(h.rpc_reply_word(2), 0x0220);
    let (r3, _, _) = h.mc_getinfo(0x01, 0, 0, 0x0020_0000);
    assert_eq!(r3, -1);
}

#[test]
fn mcserv_fno_01_and_78_reply_layout_end_param_and_slot_probe_isolation() {
    let mut h = McHarness::boot(true, false);
    let ee_param = 0x0022_0000u32;

    // Unformatted card on port 0 slot 0: first call returns -2, second returns 0.
    let (r_unfmt1, typ, free) = h.mc_getinfo(0x01, 0, 0, ee_param);
    assert_eq!(r_unfmt1, -2);
    assert_eq!(typ, 2);
    assert_eq!(free, 0);
    let ep = h.vm.ee_ram.get(&ee_param).expect("mcEndParam_t DMA");
    assert_eq!(ep.len(), 192);
    assert_eq!(rd32(ep, 0), 2);
    assert_eq!(rd32(ep, 4), 0);
    assert_eq!(rd32(ep, 8), 0);
    assert_eq!(rd32(ep, 12) as i32, -2);
    assert_eq!(rd32(ep, 48), 0);
    assert_eq!(rd32(ep, 144), 0);

    let (r_unfmt2, _, _) = h.mc_getinfo(0x78, 0, 0, ee_param);
    assert_eq!(r_unfmt2, 0);

    // Format card and re-init so we observe formatted -1 -> 0 transition and all format offsets.
    assert_eq!(h.mc_format(0, 0), 0);
    assert_eq!(h.rpc_call(0xFE, &[0; 12]), 0);

    let (r_fmt1, typ, free) = h.mc_getinfo(0x01, 0, 0, ee_param);
    assert_eq!(r_fmt1, -1);
    assert_eq!(typ, 2);
    assert_eq!(free, 8134);
    let ep = h.vm.ee_ram.get(&ee_param).expect("mcEndParam_t DMA");
    assert_eq!(rd32(ep, 0), 2);
    assert_eq!(rd32(ep, 4), 8134);
    assert_eq!(rd32(ep, 8), 1); // xmcserv format
    assert_eq!(rd32(ep, 12) as i32, -1);
    assert_eq!(rd32(ep, 48), 1); // 64-byte early mcEndParam_t format (+0x30)
    assert_eq!(rd32(ep, 144), 1); // SDK 2.x/3.x mcserv format (+0x90)

    let (r_fmt2, _, _) = h.mc_getinfo(0x01, 0, 0, ee_param);
    assert_eq!(r_fmt2, 0);

    // Probing slot 1 on port 0 returns MC_RES_NO_CARD (-10) and must NOT wipe slot 0 state.
    let (r_slot1, typ1, free1) = h.mc_getinfo(0x01, 0, 1, ee_param);
    assert_eq!(r_slot1, -10);
    assert_eq!(typ1, 0);
    assert_eq!(free1, 0);
    let ep = h.vm.ee_ram.get(&ee_param).expect("mcEndParam_t DMA");
    assert_eq!(rd32(ep, 8), 0);
    assert_eq!(rd32(ep, 48), 0);
    assert_eq!(rd32(ep, 144), 0);

    let (r_slot0_after, typ0, free0) = h.mc_getinfo(0x01, 0, 0, ee_param);
    assert_eq!(r_slot0_after, 0, "probing slot >= 1 must not reset slot 0 P_SEEN/P_FORMATTED");
    assert_eq!(typ0, 2);
    assert_eq!(free0, 8134);

    // Probing port 1 slot 0 (no card) also leaves port 0 slot 0 intact.
    let (r_port1, _, _) = h.mc_getinfo(0x01, 1, 0, ee_param);
    assert_eq!(r_port1, -10);
    let (r_port0_after, _, _) = h.mc_getinfo(0x01, 0, 0, ee_param);
    assert_eq!(r_port0_after, 0);
}

#[test]
fn mcserv_fno_12_and_81_get_ent_space_path_resolution_and_reusable_slots() {
    let mut h = McHarness::boot(true, false);
    assert_eq!(h.mc_format(0, 0), 0);

    // Missing save directory must return MC_RES_NO_ENTRY (-4), not a large free-cluster count.
    assert_eq!(h.rpc_call_name(0x12, (0, 0), 0, 0, 0, "/BASCUS-97150"), -4);
    assert_eq!(h.rpc_call_name(0x81, (0, 0), 0, 0, 0, "/BASCUS-97150"), -4);

    // Root directory initially has 2 entries ('.' and '..') -> 0 reusable slots.
    assert_eq!(h.rpc_call_name(0x12, (0, 0), 0, 0, 0, "/"), 0);
    assert_eq!(h.rpc_call_name(0x12, (0, 0), 0, 0, 0, ""), 0);

    // Create /BASCUS-97150: root now has 3 entries (1 odd trailing slot); subdir has 2 entries (0).
    assert_eq!(h.rpc_call_name(0x0B, (0, 0), 0, 0, 0, "/BASCUS-97150"), 0);
    assert_eq!(h.rpc_call_name(0x12, (0, 0), 0, 0, 0, "/"), 1);
    assert_eq!(h.rpc_call_name(0x12, (0, 0), 0, 0, 0, "/BASCUS-97150"), 0);
    assert_eq!(h.rpc_call_name(0x81, (0, 0), 0, 0, 0, "/BASCUS-97150"), 0);

    // Create a file inside /BASCUS-97150 -> subdir now has 3 entries (1 odd trailing slot).
    let fd = h.rpc_call_name(0x02, (0, 0), 0x0202, 0, 0, "/BASCUS-97150/save1.dat");
    assert!(fd >= 0);
    assert_eq!(h.rpc_call(0x03, &[fd as u32]), 0);
    assert_eq!(h.rpc_call_name(0x12, (0, 0), 0, 0, 0, "/BASCUS-97150"), 1);

    // Querying a regular file (not a directory) returns MC_RES_NO_ENTRY (-4).
    assert_eq!(h.rpc_call_name(0x12, (0, 0), 0, 0, 0, "/BASCUS-97150/save1.dat"), -4);

    // Deleting save1.dat leaves 1 deleted entry + 1 odd trailing slot = 2 reusable slots.
    assert_eq!(h.rpc_call_name(0x0F, (0, 0), 0, 0, 0, "/BASCUS-97150/save1.dat"), 0);
    assert_eq!(h.rpc_call_name(0x12, (0, 0), 0, 0, 0, "/BASCUS-97150"), 2);

    // Port 1 has no card -> MC_RES_NO_CARD (-10).
    assert_eq!(h.rpc_call_name(0x12, (1, 0), 0, 0, 0, "/"), -10);
}

#[test]
fn mcserv_fno_0d_getdir_continuation_flags_0_and_1_across_clusters() {
    let mut h = McHarness::boot(true, false);
    assert_eq!(h.mc_format(0, 0), 0);
    assert_eq!(h.rpc_call_name(0x0B, (0, 0), 0, 0, 0, "/SAVE"), 0);

    for name in ["f1", "f2", "f3", "f4"] {
        let path = format!("/SAVE/{name}");
        let fd = h.rpc_call_name(0x02, (0, 0), 0x0202, 0, 0, &path);
        assert!(fd >= 0);
        assert_eq!(h.rpc_call(0x03, &[fd as u32]), 0);
    }

    let ee_tbl = 0x0024_0000u32;
    let mut collected = Vec::new();

    // Start search with flags=0, maxent=2; continue with flags=1 until 0.
    let c0 = h.rpc_call_name(0x0D, (0, 0), 0, 2, ee_tbl, "/SAVE/*");
    assert_eq!(c0, 2);
    let buf0 = h.vm.ee_ram.get(&ee_tbl).expect("getdir chunk 0").clone();
    assert_eq!(buf0.len(), 128);
    collected.push(cstr_name(&buf0[0..64]));
    collected.push(cstr_name(&buf0[64..128]));

    let c1 = h.rpc_call_name(0x0D, (0, 0), 1, 2, ee_tbl, "/SAVE/*");
    assert_eq!(c1, 2);
    let buf1 = h.vm.ee_ram.get(&ee_tbl).expect("getdir chunk 1").clone();
    collected.push(cstr_name(&buf1[0..64]));
    collected.push(cstr_name(&buf1[64..128]));

    let c2 = h.rpc_call_name(0x0D, (0, 0), 1, 2, ee_tbl, "/SAVE/*");
    assert_eq!(c2, 2);
    let buf2 = h.vm.ee_ram.get(&ee_tbl).expect("getdir chunk 2").clone();
    collected.push(cstr_name(&buf2[0..64]));
    collected.push(cstr_name(&buf2[64..128]));

    let c3 = h.rpc_call_name(0x0D, (0, 0), 1, 2, ee_tbl, "/SAVE/*");
    assert_eq!(c3, 0, "exhausted continuation must return 0");
    assert_eq!(collected, vec![".", "..", "f1", "f2", "f3", "f4"]);

    // Starting a new filtered search with flags=0 resets the cursor.
    let cf = h.rpc_call_name(0x0D, (0, 0), 0, 10, ee_tbl, "/SAVE/f*");
    assert_eq!(cf, 4);
    let buff = h.vm.ee_ram.get(&ee_tbl).expect("filtered getdir").clone();
    let names: Vec<String> = (0..4).map(|i| cstr_name(&buff[i * 64..(i + 1) * 64])).collect();
    assert_eq!(names, vec!["f1", "f2", "f3", "f4"]);
    assert_eq!(h.rpc_call_name(0x0D, (0, 0), 1, 10, ee_tbl, "/SAVE/f*"), 0);

    // Partial search followed by mcInit (fno=0xFE) clears active continuation state.
    assert_eq!(h.rpc_call_name(0x0D, (0, 0), 0, 1, ee_tbl, "/SAVE/*"), 1);
    assert_eq!(h.rpc_call(0xFE, &[0; 12]), 0);
    assert_eq!(h.rpc_call_name(0x0D, (0, 0), 1, 1, ee_tbl, "/SAVE/*"), 0);
}

#[test]
fn mcserv_fno_15_get_slot_max_bounds() {
    let mut h = McHarness::boot(true, false);
    assert_eq!(h.rpc_call(0x15, &[0, 0]), 1);
    assert_eq!(h.rpc_call(0x15, &[0, 1]), 1);
    assert_eq!(h.rpc_call(0x15, &[0, 2]), 0);
    assert_eq!(h.rpc_call(0x15, &[0, 0xFF]), 0);
}
