//! Unit tests for Phase 5 Wave P5-3 EE kernel fixes (`HOM-3227`):
//! - `SetVTLBRefillHandler` (`0Dh`), `SetVCommonHandler` (`0Eh`), `SetVInterruptHandler` (`0Fh`)
//! - Full 128-bit `$k1` preservation across `8000_0000h`, `8000_0180h`, `8000_0200h`, and syscalls
//! - Handler `$gp` capture and restoration in `AddIntcHandler` (`10h`), `AddDmacHandler` (`12h`),
//!   and `8000_0200h` when `EENULL` or a `$gp == 0` thread is interrupted
//! - `FlushCache` (`64h`) `$v0` preservation (`void` return)
//! - `LoadExecPS2` (`06h`) default `[path]` `argv[0]` staging at `01FF_F000h` when `argc <= 0` or
//!   `argv == NULL`, and `ExecPS2` (`07h`) clearing `0Dh`/`0Eh`/`0Fh` vector tables.

use ps2_bios::ee_kernel::{
    EE_KERNEL_BASE, EE_SYSCALL_TABLE_LEN, EE_VCOMMON_TABLE_ADDR, EE_VINT_TABLE_ADDR,
    EE_VTLB_TABLE_ADDR, build_ee_kernel,
};
use ps2_bios::mips::{Assembler, cop0, reg};
use ps2_bios::{build, overlay_ee_kernel};

/// Minimal R5900 interpreter for exercising assembled `ps2-bios` EE kernel
/// vectors, syscalls, 128-bit `LQ`/`SQ`, and `INT0`/`INT1` dispatch in
/// isolation without pulling in `ps2-core`.
struct EeKernelVm {
    ram: Vec<u8>,
    gpr: [u128; 32],
    hi0: u64,
    lo0: u64,
    hi1: u64,
    lo1: u64,
    sa: u32,
    fcr31: u32,
    fpr: [u32; 32],
    cop0: [u32; 32],
    intc_stat: u32,
    intc_mask: u32,
    d_stat: u32,
    syscalls: [u32; EE_SYSCALL_TABLE_LEN],
}

impl EeKernelVm {
    fn new() -> Self {
        let bios = build();
        let mut ram = vec![0u8; 0x0200_0000];
        overlay_ee_kernel(&mut ram, &bios, &[]);
        let mut cop0_regs = [0u32; 32];
        cop0_regs[cop0::STATUS as usize] = ps2_bios::ee_kernel::EE_BOOT_STATUS;
        Self {
            ram,
            gpr: [0; 32],
            hi0: 0,
            lo0: 0,
            hi1: 0,
            lo1: 0,
            sa: 0,
            fcr31: 0,
            fpr: [0; 32],
            cop0: cop0_regs,
            intc_stat: 0,
            intc_mask: 0,
            d_stat: 0,
            syscalls: bios.ee_kernel.syscall_table,
        }
    }

    fn phys(addr: u32) -> usize {
        (addr & 0x01FF_FFFF) as usize
    }

    fn rd8(&self, addr: u32) -> u8 {
        self.ram[Self::phys(addr)]
    }

    fn wr8(&mut self, addr: u32, val: u8) {
        let off = Self::phys(addr);
        self.ram[off] = val;
    }

    fn rd32(&self, addr: u32) -> u32 {
        match addr {
            0xB000_F000 => self.intc_stat,
            0xB000_F010 => self.intc_mask,
            0xB000_E010 => self.d_stat,
            0xB000_1800 | 0xB000_1810 | 0xB000_1820 | 0xB000_C400 => 0,
            _ => {
                let off = Self::phys(addr);
                u32::from_le_bytes(self.ram[off..off + 4].try_into().expect("aligned rd32"))
            }
        }
    }

    fn wr32(&mut self, addr: u32, val: u32) {
        match addr {
            0xB000_F000 => self.intc_stat &= !val,
            0xB000_F010 => self.intc_mask ^= val,
            0xB000_E010 => {
                self.d_stat &= !(val & 0xFFFF);
                self.d_stat ^= val & 0xFFFF_0000;
            }
            0xB000_1800 | 0xB000_1810 | 0xB000_1820 | 0xB000_C400 | 0xB200_1000 => {}
            _ => {
                let off = Self::phys(addr);
                self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
    }

    fn rd64(&self, addr: u32) -> u64 {
        let off = Self::phys(addr);
        u64::from_le_bytes(self.ram[off..off + 8].try_into().expect("aligned rd64"))
    }

    fn wr64(&mut self, addr: u32, val: u64) {
        let off = Self::phys(addr);
        self.ram[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    fn rd128(&self, addr: u32) -> u128 {
        let off = Self::phys(addr & !0xF);
        u128::from_le_bytes(self.ram[off..off + 16].try_into().expect("aligned rd128"))
    }

    fn wr128(&mut self, addr: u32, val: u128) {
        let off = Self::phys(addr & !0xF);
        self.ram[off..off + 16].copy_from_slice(&val.to_le_bytes());
    }

    fn set_gpr32(&mut self, r: u8, val: u32) {
        if r != 0 {
            self.gpr[r as usize] = (val as i32 as i64 as u64) as u128;
        }
    }

    fn gpr32(&self, r: u8) -> u32 {
        self.gpr[r as usize] as u32
    }

    fn write_bytes(&mut self, addr: u32, bytes: &[u8]) {
        let off = Self::phys(addr);
        self.ram[off..off + bytes.len()].copy_from_slice(bytes);
    }

    fn read_cstr(&self, addr: u32) -> String {
        let mut out = Vec::new();
        let mut cur = addr;
        for _ in 0..256 {
            let b = self.rd8(cur);
            if b == 0 {
                break;
            }
            out.push(b);
            cur = cur.wrapping_add(1);
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// Runs from `start_pc` until `pc == stop_pc` or `max_steps` is reached.
    /// Returns the final PC.
    fn run_until(&mut self, start_pc: u32, stop_pc: u32, max_steps: usize) -> u32 {
        let mut pc = start_pc;
        let mut next_pc = pc.wrapping_add(4);
        for _ in 0..max_steps {
            if pc == stop_pc {
                return pc;
            }
            let insn = self.rd32(pc);
            let op = insn >> 26;
            let rs = ((insn >> 21) & 0x1F) as u8;
            let rt = ((insn >> 16) & 0x1F) as u8;
            let rd = ((insn >> 11) & 0x1F) as u8;
            let shamt = (insn >> 6) & 0x1F;
            let funct = insn & 0x3F;
            let imm = insn & 0xFFFF;
            let simm = (imm as i16) as i32 as u32;
            let cur_next = next_pc;
            let mut branch_target = cur_next.wrapping_add(4);

            match op {
                0x00 => match funct {
                    0x00 => self.set_gpr32(rd, self.gpr32(rt).wrapping_shl(shamt)), // SLL
                    0x02 => self.set_gpr32(rd, self.gpr32(rt).wrapping_shr(shamt)), // SRL
                    0x04 => self.set_gpr32(rd, self.gpr32(rt).wrapping_shl(self.gpr32(rs) & 31)), // SLLV
                    0x08 => branch_target = self.gpr32(rs), // JR
                    0x09 => {
                        let target = self.gpr32(rs);
                        self.set_gpr32(rd, cur_next.wrapping_add(4));
                        branch_target = target;
                    } // JALR
                    0x0C => {
                        // SYSCALL -> jump to 8000_0180h with ExcCode = 8
                        self.cop0[cop0::EPC as usize] = pc;
                        self.cop0[cop0::CAUSE as usize] = 8 << 2;
                        self.cop0[cop0::STATUS as usize] |= 0x0002;
                        pc = 0x8000_0180;
                        next_pc = pc.wrapping_add(4);
                        continue;
                    }
                    0x0F => {}                                        // SYNC
                    0x10 => self.gpr[rd as usize] = self.hi0 as u128, // MFHI
                    0x11 => self.hi0 = self.gpr[rs as usize] as u64,  // MTHI
                    0x12 => self.gpr[rd as usize] = self.lo0 as u128, // MFLO
                    0x13 => self.lo0 = self.gpr[rs as usize] as u64,  // MTLO
                    0x21 => self.set_gpr32(rd, self.gpr32(rs).wrapping_add(self.gpr32(rt))), // ADDU
                    0x23 => self.set_gpr32(rd, self.gpr32(rs).wrapping_sub(self.gpr32(rt))), // SUBU
                    0x24 => self.set_gpr32(rd, self.gpr32(rs) & self.gpr32(rt)), // AND
                    0x25 => {
                        let v = (self.gpr[rs as usize] as u64) | (self.gpr[rt as usize] as u64);
                        if rd != 0 {
                            self.gpr[rd as usize] = v as u128;
                        }
                    } // OR / MOV
                    0x28 => self.set_gpr32(rd, self.sa),              // MFSA
                    0x29 => self.sa = self.gpr32(rs) & 0xF,           // MTSA
                    0x2A => {
                        self.set_gpr32(
                            rd,
                            u32::from((self.gpr32(rs) as i32) < (self.gpr32(rt) as i32)),
                        );
                    } // SLT
                    0x2B => self.set_gpr32(rd, u32::from(self.gpr32(rs) < self.gpr32(rt))), // SLTU
                    other => panic!("unexpected SPECIAL funct 0x{other:02X} at 0x{pc:08X}"),
                },
                0x01 => match rt {
                    0x00 => {
                        if (self.gpr32(rs) as i32) < 0 {
                            branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                        }
                    } // BLTZ
                    0x01 => {
                        if (self.gpr32(rs) as i32) >= 0 {
                            branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                        }
                    } // BGEZ
                    0x11 => {
                        self.set_gpr32(reg::RA, cur_next.wrapping_add(4));
                        if (self.gpr32(rs) as i32) >= 0 {
                            branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                        }
                    } // BGEZAL / BAL
                    other => panic!("unexpected REGIMM rt 0x{other:02X} at 0x{pc:08X}"),
                },
                0x02 => {
                    branch_target = (cur_next & 0xF000_0000) | ((insn & 0x03FF_FFFF) << 2);
                } // J
                0x03 => {
                    self.set_gpr32(reg::RA, cur_next.wrapping_add(4));
                    branch_target = (cur_next & 0xF000_0000) | ((insn & 0x03FF_FFFF) << 2);
                } // JAL
                0x04 => {
                    if self.gpr32(rs) == self.gpr32(rt) {
                        branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                    }
                } // BEQ
                0x05 => {
                    if self.gpr32(rs) != self.gpr32(rt) {
                        branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                    }
                } // BNE
                0x06 => {
                    if (self.gpr32(rs) as i32) <= 0 {
                        branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                    }
                } // BLEZ
                0x07 => {
                    if (self.gpr32(rs) as i32) > 0 {
                        branch_target = cur_next.wrapping_add(simm.wrapping_shl(2));
                    }
                } // BGTZ
                0x09 => self.set_gpr32(rt, self.gpr32(rs).wrapping_add(simm)), // ADDIU
                0x0B => self.set_gpr32(rt, u32::from(self.gpr32(rs) < simm)),  // SLTIU
                0x0C => self.set_gpr32(rt, self.gpr32(rs) & imm),              // ANDI
                0x0D => self.set_gpr32(rt, self.gpr32(rs) | imm),              // ORI
                0x0F => self.set_gpr32(rt, imm << 16),                         // LUI
                0x10 => {
                    if insn == 0x4200_0018 {
                        // ERET
                        self.cop0[cop0::STATUS as usize] &= !0x0002;
                        pc = self.cop0[cop0::EPC as usize];
                        next_pc = pc.wrapping_add(4);
                        continue;
                    }
                    match rs {
                        0x00 => self.set_gpr32(rt, self.cop0[rd as usize]), // MFC0
                        0x04 => self.cop0[rd as usize] = self.gpr32(rt),    // MTC0
                        other => panic!("unexpected COP0 rs 0x{other:02X} at 0x{pc:08X}"),
                    }
                }
                0x11 => match rs {
                    0x02 => self.set_gpr32(rt, self.fcr31), // CFC1
                    0x06 => self.fcr31 = self.gpr32(rt),    // CTC1
                    other => panic!("unexpected COP1 rs 0x{other:02X} at 0x{pc:08X}"),
                },
                0x1C => match funct {
                    0x10 => self.gpr[rd as usize] = self.hi1 as u128, // MFHI1
                    0x11 => self.hi1 = self.gpr[rs as usize] as u64,  // MTHI1
                    0x12 => self.gpr[rd as usize] = self.lo1 as u128, // MFLO1
                    0x13 => self.lo1 = self.gpr[rs as usize] as u64,  // MTLO1
                    other => panic!("unexpected MMI funct 0x{other:02X} at 0x{pc:08X}"),
                },
                0x1E => {
                    let v = self.rd128(self.gpr32(rs).wrapping_add(simm));
                    if rt != 0 {
                        self.gpr[rt as usize] = v;
                    }
                } // LQ
                0x1F => self.wr128(self.gpr32(rs).wrapping_add(simm), self.gpr[rt as usize]), // SQ
                0x23 => self.set_gpr32(rt, self.rd32(self.gpr32(rs).wrapping_add(simm))),     // LW
                0x24 => self.set_gpr32(rt, u32::from(self.rd8(self.gpr32(rs).wrapping_add(simm)))), // LBU
                0x28 => self.wr8(self.gpr32(rs).wrapping_add(simm), self.gpr32(rt) as u8), // SB
                0x2B => self.wr32(self.gpr32(rs).wrapping_add(simm), self.gpr32(rt)),      // SW
                0x2F => {}                                                                 // CACHE
                0x31 => self.fpr[rt as usize] = self.rd32(self.gpr32(rs).wrapping_add(simm)), // LWC1
                0x37 => {
                    let v = self.rd64(self.gpr32(rs).wrapping_add(simm));
                    if rt != 0 {
                        self.gpr[rt as usize] = v as u128;
                    }
                } // LD
                0x39 => self.wr32(self.gpr32(rs).wrapping_add(simm), self.fpr[rt as usize]), // SWC1
                0x3F => self.wr64(self.gpr32(rs).wrapping_add(simm), self.gpr[rt as usize] as u64), // SD
                other => panic!("unexpected opcode 0x{other:02X} (0x{insn:08X}) at 0x{pc:08X}"),
            }
            self.gpr[0] = 0;
            pc = cur_next;
            next_pc = branch_target;
        }
        pc
    }

    /// Invokes a syscall via real `SYSCALL` vector dispatch (`8000_0180h`) and
    /// returns once `ERET` lands at `RETURN_PC`.
    fn exec_syscall(&mut self, v1: i32, a0: u32, a1: u32, a2: u32, a3: u32) -> u32 {
        const ENTRY_PC: u32 = 0x0018_0000;
        const RETURN_PC: u32 = ENTRY_PC + 4;
        self.wr32(ENTRY_PC, 0x0000_000C); // SYSCALL
        self.wr32(RETURN_PC, 0); // NOP
        self.set_gpr32(reg::V1, v1 as u32);
        self.set_gpr32(reg::A0, a0);
        self.set_gpr32(reg::A1, a1);
        self.set_gpr32(reg::A2, a2);
        self.set_gpr32(reg::A3, a3);
        let final_pc = self.run_until(ENTRY_PC, RETURN_PC, 100_000);
        assert_eq!(final_pc, RETURN_PC, "syscall 0x{v1:X} did not ERET cleanly");
        self.gpr32(reg::V0)
    }
}

#[test]
fn ee_kernel_vectors_fit_and_0dh_0eh_0fh_slots_are_populated() {
    let built = build_ee_kernel();
    assert!(built.image.len() <= 0x1_0000, "EE kernel exceeded 64 KB: 0x{:X}", built.image.len());
    // Offset 0x0080 (Level-2 Performance Counter) must still begin with `ERET` (`0x42000018`),
    // proving the `8000_0000h` TLB Refill dispatcher fits strictly inside `0x0000..0x0080`.
    let vec80 = u32::from_le_bytes(built.image[0x80..0x84].try_into().expect("vec 0x80"));
    assert_eq!(vec80, 0x4200_0018, "8000_0080h vector must start with ERET");

    let unimpl = built.syscall_table[0x55];
    for &slot in &[0x0Dusize, 0x0E, 0x0F] {
        assert_ne!(built.syscall_table[slot], unimpl, "syscall 0x{slot:02X} must be populated");
    }
}

#[test]
fn set_vtlb_refill_handler_0dh_dispatches_and_preserves_k1_and_gprs() {
    let mut vm = EeKernelVm::new();
    let handler_pc = 0x0020_0000u32;
    let out_base = 0x0021_0000u32;
    let resume_pc = 0x0020_0100u32;

    // Emit a raw TLB Refill handler that records `$k1`, `$a0`, `$s0`, and `Cause`,
    // then advances `EPC` to `resume_pc` and `ERET`s.
    let mut h = Assembler::new(handler_pc);
    h.li32(reg::K0, out_base);
    h.sq(reg::K1, reg::K0, 0x00);
    h.sw(reg::A0, reg::K0, 0x10);
    h.sw(reg::S0, reg::K0, 0x14);
    h.mfc0(reg::K0, cop0::CAUSE);
    h.li32(reg::K1, out_base);
    h.sw(reg::K0, reg::K1, 0x18);
    h.li32(reg::K0, resume_pc);
    h.mtc0(reg::K0, cop0::EPC);
    h.eret();
    h.nop();
    vm.write_bytes(handler_pc, &h.finish());

    vm.set_gpr32(reg::SP, 0x01FF_0000);
    assert_eq!(vm.exec_syscall(0x0D, 2, handler_pc, 0, 0), 0, "initial 0Dh returns old=0");
    assert_eq!(vm.exec_syscall(0x0D, 2, handler_pc, 0, 0), handler_pc, "second 0Dh returns old");
    assert_eq!(vm.exec_syscall(0x0D, 16, handler_pc, 0, 0), 0, "out-of-range cause returns 0");

    // Enter 8000_0000h with ExcCode = 2 (TLBL) and sentinel 128-bit `$k1`.
    let k1_sentinel: u128 = 0xDEAD_BEEF_CAFE_BABE_7000_1234_5678_9ABC;
    vm.gpr[reg::K1 as usize] = k1_sentinel;
    vm.set_gpr32(reg::A0, 0x1122_3344);
    vm.set_gpr32(reg::S0, 0x5566_7788);
    vm.cop0[cop0::CAUSE as usize] = 2 << 2;
    vm.cop0[cop0::EPC as usize] = 0x0012_3400;
    vm.cop0[cop0::STATUS as usize] |= 0x0002;

    let pc = vm.run_until(EE_KERNEL_BASE, resume_pc, 256);
    assert_eq!(pc, resume_pc, "0Dh handler must dispatch and ERET to resume_pc");
    assert_eq!(vm.rd128(out_base), k1_sentinel, "0Dh dispatch must preserve full 128-bit $k1");
    assert_eq!(vm.rd32(out_base + 0x10), 0x1122_3344, "0Dh dispatch must preserve $a0");
    assert_eq!(vm.rd32(out_base + 0x14), 0x5566_7788, "0Dh dispatch must preserve $s0");
    assert_eq!(vm.rd32(out_base + 0x18), 2 << 2, "Cause must remain intact");

    // Unregister handler and confirm unhandled TLB Refill restores `$k1` and halts cleanly.
    assert_eq!(vm.exec_syscall(0x0D, 2, 0, 0, 0), handler_pc);
    vm.gpr[reg::K1 as usize] = k1_sentinel;
    vm.cop0[cop0::CAUSE as usize] = 2 << 2;
    vm.cop0[cop0::EPC as usize] = 0x0012_3456;
    let halt_pc = vm.run_until(EE_KERNEL_BASE, 0xFFFF_FFFF, 256);
    assert!(
        (EE_KERNEL_BASE..EE_KERNEL_BASE + 0x80).contains(&halt_pc),
        "unhandled TLB Refill must halt inside 8000_0000h..8000_007Fh, got 0x{halt_pc:08X}"
    );
    assert_eq!(vm.gpr[reg::K1 as usize], k1_sentinel, "unhandled TLB Refill must preserve $k1");
    assert_eq!(vm.cop0[cop0::EPC as usize], 0x0012_3456, "unhandled TLB Refill must preserve EPC");
}

#[test]
fn set_vcommon_handler_0eh_dispatches_and_default_preserves_k1() {
    let mut vm = EeKernelVm::new();
    let handler_pc = 0x0022_0000u32;
    let out_base = 0x0023_0000u32;
    let resume_pc = 0x0022_0100u32;

    let mut h = Assembler::new(handler_pc);
    h.li32(reg::K0, out_base);
    h.sq(reg::K1, reg::K0, 0x00);
    h.li32(reg::K0, resume_pc);
    h.mtc0(reg::K0, cop0::EPC);
    h.eret();
    h.nop();
    vm.write_bytes(handler_pc, &h.finish());

    vm.set_gpr32(reg::SP, 0x01FF_0000);
    assert_eq!(vm.exec_syscall(0x0E, 5, handler_pc, 0, 0), 0);

    let k1_sentinel: u128 = 0x0123_4567_89AB_CDEF_7000_3F00_AAAA_BBBB;
    vm.gpr[reg::K1 as usize] = k1_sentinel;
    vm.cop0[cop0::CAUSE as usize] = 5 << 2; // AdES
    vm.cop0[cop0::EPC as usize] = 0x0013_0000;
    vm.cop0[cop0::STATUS as usize] |= 0x0002;
    let pc = vm.run_until(0x8000_0180, resume_pc, 256);
    assert_eq!(pc, resume_pc, "0Eh handler must run for ExcCode=5");
    assert_eq!(vm.rd128(out_base), k1_sentinel, "0Eh dispatch must preserve full 128-bit $k1");

    // Unregister 0Eh handler -> default path advances EPC += 4 and preserves `$k1`.
    assert_eq!(vm.exec_syscall(0x0E, 5, 0, 0, 0), handler_pc);
    vm.gpr[reg::K1 as usize] = k1_sentinel;
    vm.cop0[cop0::CAUSE as usize] = 5 << 2;
    vm.cop0[cop0::EPC as usize] = 0x0013_0000;
    vm.cop0[cop0::STATUS as usize] |= 0x0002;
    let pc = vm.run_until(0x8000_0180, 0x0013_0004, 256);
    assert_eq!(pc, 0x0013_0004);
    assert_eq!(vm.gpr[reg::K1 as usize], k1_sentinel);
}

#[test]
fn syscalls_and_interrupts_preserve_full_128bit_k1_and_flush_cache_preserves_v0() {
    let mut vm = EeKernelVm::new();
    vm.set_gpr32(reg::SP, 0x01FF_0000);
    vm.set_gpr32(reg::GP, 0x002D_1970);

    let k1_sentinel: u128 = 0xFEDC_BA98_7654_3210_7000_0490_1357_2468;

    // 1. Positive syscall (`7Fh` GetMemorySize).
    vm.gpr[reg::K1 as usize] = k1_sentinel;
    assert_eq!(vm.exec_syscall(0x7F, 0, 0, 0, 0), 0x0200_0000);
    assert_eq!(vm.gpr[reg::K1 as usize], k1_sentinel, "positive syscall must preserve 128-bit $k1");

    // 2. Negative syscall (`-7Fh`).
    vm.gpr[reg::K1 as usize] = k1_sentinel;
    assert_eq!(vm.exec_syscall(-0x7F, 0, 0, 0, 0), 0x0200_0000);
    assert_eq!(vm.gpr[reg::K1 as usize], k1_sentinel, "negative syscall must preserve 128-bit $k1");

    // 3. `FlushCache(0)` (`64h`) preserves both `$v0` (`void` return) and `$k1`.
    vm.set_gpr32(reg::V0, 0x0000_0002);
    vm.gpr[reg::K1 as usize] = k1_sentinel;
    assert_eq!(vm.exec_syscall(0x64, 0, 0, 0, 0), 2, "FlushCache(0) must preserve $v0");
    assert_eq!(vm.gpr[reg::K1 as usize], k1_sentinel, "FlushCache(0) must preserve 128-bit $k1");

    // 4. `8000_0200h` interrupt vector preserves `$k1` even when running a user INTC handler.
    let handler_pc = 0x0024_0000u32;
    let mut h = Assembler::new(handler_pc);
    h.li32(reg::K1, 0xBAD0_BAD0); // handler itself clobbers `$k1`
    h.mov(reg::V0, reg::ZERO);
    h.jr(reg::RA);
    h.nop();
    vm.write_bytes(handler_pc, &h.finish());

    let hid = vm.exec_syscall(0x10, 2, handler_pc, 0, 0);
    assert!(hid > 0);
    vm.intc_stat = 1 << 2;
    vm.intc_mask = 1 << 2;
    vm.gpr[reg::K1 as usize] = k1_sentinel;
    vm.cop0[cop0::EPC as usize] = 0x0015_0000;
    vm.cop0[cop0::STATUS as usize] = ps2_bios::ee_kernel::EE_BOOT_STATUS | 0x0002;
    let pc = vm.run_until(0x8000_0200, 0x0015_0000, 50_000);
    assert_eq!(pc, 0x0015_0000);
    assert_eq!(vm.gpr[reg::K1 as usize], k1_sentinel, "8000_0200h IRQ must preserve 128-bit $k1");
}

#[test]
fn intc_and_dmac_handlers_restore_registered_gp_when_zero_gp_thread_is_interrupted() {
    let mut vm = EeKernelVm::new();
    let expected_gp = 0x002D_1970u32;
    let out_base = 0x0025_0000u32;
    let intc_fn = 0x0025_1000u32;
    let dmac_fn = 0x0025_1100u32;

    // Emit INTC and DMAC handlers that record `$gp` on entry.
    let mut ih = Assembler::new(intc_fn);
    ih.li32(reg::T0, out_base);
    ih.sw(reg::GP, reg::T0, 0);
    ih.mov(reg::V0, reg::ZERO);
    ih.jr(reg::RA);
    ih.nop();
    vm.write_bytes(intc_fn, &ih.finish());

    let mut dh = Assembler::new(dmac_fn);
    dh.li32(reg::T0, out_base);
    dh.sw(reg::GP, reg::T0, 4);
    dh.mov(reg::V0, reg::ZERO);
    dh.jr(reg::RA);
    dh.nop();
    vm.write_bytes(dmac_fn, &dh.finish());

    // Register both handlers while caller holds `expected_gp`.
    vm.set_gpr32(reg::SP, 0x01FF_0000);
    vm.set_gpr32(reg::GP, expected_gp);
    assert!(vm.exec_syscall(0x10, 2, intc_fn, 0, 0) > 0);
    assert!(vm.exec_syscall(0x12, 5, dmac_fn, 0, 0) > 0);

    // Simulate an interrupt arriving while `EENULL` or a zero-`$gp` thread runs.
    vm.set_gpr32(reg::GP, 0);
    vm.intc_stat = 1 << 2;
    vm.intc_mask = 1 << 2;
    vm.d_stat = (1 << 5) | (1 << (16 + 5));
    vm.cop0[cop0::EPC as usize] = 0x8008_1FC0;
    vm.cop0[cop0::STATUS as usize] = ps2_bios::ee_kernel::EE_BOOT_STATUS | 0x0002;

    let pc = vm.run_until(0x8000_0200, 0x8008_1FC0, 50_000);
    assert_eq!(pc, 0x8008_1FC0);
    assert_eq!(vm.rd32(out_base), expected_gp, "INTC handler must run with registered $gp");
    assert_eq!(vm.rd32(out_base + 4), expected_gp, "DMAC handler must run with registered $gp");
    assert_eq!(vm.gpr32(reg::GP), 0, "interrupted thread's original $gp must be restored on ERET");
}

#[test]
fn loadexecps2_06h_stages_default_path_argv0_at_01fff000_and_execps2_resets_vec_tables() {
    let mut vm = EeKernelVm::new();
    vm.set_gpr32(reg::SP, 0x01FF_0000);

    // Register 0Dh/0Eh/0Fh handlers first, then verify ExecPS2 (`07h`) clears them.
    assert_eq!(vm.exec_syscall(0x0D, 2, 0x002F_EB40, 0, 0), 0);
    assert_eq!(vm.exec_syscall(0x0E, 4, 0x002F_EB40, 0, 0), 0);
    assert_eq!(vm.exec_syscall(0x0F, 1, 0x002F_EB40, 0, 0), 0);
    assert_eq!(vm.rd32(EE_VTLB_TABLE_ADDR + 2 * 4), 0x002F_EB40);
    assert_eq!(vm.rd32(EE_VCOMMON_TABLE_ADDR + 4 * 4), 0x002F_EB40);
    assert_eq!(vm.rd32(EE_VINT_TABLE_ADDR + 4), 0x002F_EB40);

    let target_entry = 0x0019_0000u32;
    vm.set_gpr32(reg::V1, 0x07);
    vm.set_gpr32(reg::A0, target_entry);
    vm.set_gpr32(reg::A1, 0x0020_0000);
    vm.set_gpr32(reg::A2, 1);
    vm.set_gpr32(reg::A3, 0x01FF_F000);
    vm.wr32(0x0018_0000, 0x0000_000C); // SYSCALL
    let pc = vm.run_until(0x0018_0000, target_entry, 500_000);
    assert_eq!(pc, target_entry, "ExecPS2 must enter target_entry");
    assert_eq!(vm.rd32(EE_VTLB_TABLE_ADDR + 2 * 4), 0, "ExecPS2 must clear 0Dh table");
    assert_eq!(vm.rd32(EE_VCOMMON_TABLE_ADDR + 4 * 4), 0, "ExecPS2 must clear 0Eh table");
    assert_eq!(vm.rd32(EE_VINT_TABLE_ADDR + 4), 0, "ExecPS2 must clear 0Fh table");

    // Exercise LoadExecPS2 (`06h`) step 1..2 with `argc = 0` and non-null `argv`
    // (as `SLUS-20374` `SCE_DD.ELF` passes), stopping right at the `jal kernel_sif_init`
    // boundary after argv staging completes.
    let path_addr = 0x0010_A400u32;
    let path = "cdrom0:\\SLUS_203.74;1";
    vm.write_bytes(path_addr, b"cdrom0:\\SLUS_203.74;1\0");

    // Locate the first `JAL` inside `sys_06` (which is `jal sif.kernel_sif_init`
    // immediately after step 2 argv staging).
    let sys06_start = vm.syscalls[0x06];
    let mut sif_init_jal_pc = None;
    for off in (0..0x400u32).step_by(4) {
        let w = vm.rd32(sys06_start + off);
        if (w >> 26) == 0x03 {
            sif_init_jal_pc = Some(sys06_start + off);
            break;
        }
    }
    let stop_at = sif_init_jal_pc.expect("sys_06 must call kernel_sif_init after argv staging");

    vm.set_gpr32(reg::SP, 0x8001_FFF0);
    vm.set_gpr32(reg::A0, path_addr);
    vm.set_gpr32(reg::A1, 0); // argc = 0
    vm.set_gpr32(reg::A2, 0x01FF_ED40);
    let reached = vm.run_until(sys06_start, stop_at, 100_000);
    assert_eq!(reached, stop_at, "sys_06 must finish argv staging before SIF init");
    assert_eq!(vm.gpr32(reg::S6), 1, "argc <= 0 must stage argc == 1");
    assert_eq!(vm.gpr32(reg::S7), 0x01FF_F000, "argv must be staged at reserved 01FF_F000h");
    let argv0_ptr = vm.rd32(0x01FF_F000);
    let argv1_ptr = vm.rd32(0x01FF_F004);
    assert_eq!(argv0_ptr, 0x01FF_F008);
    assert_eq!(argv1_ptr, 0);
    assert_eq!(vm.read_cstr(argv0_ptr), path);
}
