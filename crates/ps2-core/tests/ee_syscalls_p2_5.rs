//! End-to-end R5900 integration tests for Wave P2-5A EE kernel syscalls:
//! - `SetSyscall` (`74h`) `$v0` preservation, null-slot safety (`74h(idx, 0)`),
//!   and kernel-mode (`COP0.Status == 0x7002_0C00`, `EXL = 0`) dispatch of
//!   game-installed patch slots (`5Ah`, `5Bh`, `83h`) including nested negative
//!   syscalls inside patched handlers.
//! - `SetGsCrt` (`02h`) full 7-write (14 x 32-bit) NTSC PCRTC privileged
//!   register sequence, non-interlaced/field `SMODE2` variants, PAL fallback,
//!   and cold-boot `GS_IMR == 0xFF00` default (`70h`/`71h`).
//! - `SifSetDma` (`77h`) DMAC `D_ENABLEW` suspend/resume + `D6_CHCR = 0x0184`
//!   parity without spurious `D_CTRL`/`D_STAT` writes + overlay-uninitialized
//!   ring guard, and `iSifSetDChain` (`-78h`) 3-write active-channel reset.

use ps2_bios::mips::{Assembler, cop0, reg};
use ps2_core::{Machine, MachineObserver, PowerOn, StepObserver, StopReason};
use ps2_gs::Privileged;
use ps2_types::bus::Device;

#[derive(Default)]
struct IoWriteLog {
    writes: Vec<(u32, u128, u8)>,
}

impl StepObserver for IoWriteLog {
    fn on_data_write(&mut self, phys: u32, value: u128, bytes: u8) {
        if matches!(phys, 0x1000_0000..0x1001_0000 | 0x1200_0000..0x1200_2000) {
            self.writes.push((phys, value, bytes));
        }
    }
}

impl MachineObserver for IoWriteLog {}

fn boot_to_ready() -> Machine {
    let bios = ps2_bios::build();
    let mut m = Machine::new(PowerOn::default(), false);
    m.set_headless(true);
    let boot = m.run_until_pc(bios.ee_kernel.boot_ready_addr, 10, Some(15_000_000));
    assert_eq!(
        boot.stop,
        StopReason::ReachedPc,
        "ps2-bios failed to boot to boot_ready_addr (stopped at 0x{:08X})",
        boot.pc
    );
    m.iop_active = false;
    m
}

fn step_until_pc(m: &mut Machine, target_pc: u32, max_steps: usize, log: &mut IoWriteLog) {
    for _ in 0..max_steps {
        if m.ee.pc == target_pc {
            return;
        }
        let _ = m.step_ee_observed(log);
    }
    panic!("did not reach 0x{target_pc:08X} within {max_steps} steps (at 0x{:08X})", m.ee.pc);
}

#[test]
fn set_gs_crt_02h_writes_full_ntsc_pcrtc_sequence_and_boot_sets_gs_imr() {
    let mut m = boot_to_ready();
    let entry = 0x0010_0000u32;
    let out_uc = 0x2020_0000u32;
    let out_phys = 0x0020_0000u32;

    // Cold boot must initialize GS_IMR and its kernel mirror to 0xFF00.
    assert_eq!(m.gs.privileged_reg(Privileged::Imr), 0x0000_0000_0000_FF00);

    let mut p = Assembler::new(entry);
    p.li32(reg::S0, out_uc);

    // 1. Verify GsGetIMR (70h) == 0xFF00 and GsPutIMR (71h) returns old 0xFF00.
    p.addiu(reg::V1, reg::ZERO, 0x70);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x00);

    p.ori(reg::A0, reg::ZERO, 0x7F00);
    p.addiu(reg::V1, reg::ZERO, 0x71);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x04);

    p.addiu(reg::V1, reg::ZERO, 0x70);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x08);

    // 2. Call SetGsCrt(interlaced=1, display_mode=2 NTSC, ffmd=1) and stop right after.
    p.addiu(reg::A0, reg::ZERO, 1);
    p.addiu(reg::A1, reg::ZERO, 2);
    p.addiu(reg::A2, reg::ZERO, 1);
    p.addiu(reg::V1, reg::ZERO, 0x02);
    p.syscall();
    let after_ntsc_frame = p.current_addr();

    // 3. Call SetGsCrt(interlaced=1, display_mode=2 NTSC, ffmd=0) (field mode).
    p.addiu(reg::A0, reg::ZERO, 1);
    p.addiu(reg::A1, reg::ZERO, 2);
    p.mov(reg::A2, reg::ZERO);
    p.addiu(reg::V1, reg::ZERO, 0x02);
    p.syscall();
    let after_ntsc_field = p.current_addr();

    // 4. Call SetGsCrt(interlaced=0, display_mode=3 PAL, ffmd=1) (non-NTSC fallback).
    p.mov(reg::A0, reg::ZERO);
    p.addiu(reg::A1, reg::ZERO, 3);
    p.addiu(reg::A2, reg::ZERO, 1);
    p.addiu(reg::V1, reg::ZERO, 0x02);
    p.syscall();
    let done_pc = p.current_addr();
    let spin = p.here();
    p.beq(reg::ZERO, reg::ZERO, spin);
    p.nop();

    let code = p.finish();
    m.bus.ram[entry as usize..entry as usize + code.len()].copy_from_slice(&code);
    m.ee.pc = entry;
    m.ee.next_pc = entry + 4;
    m.ee.gpr[29].set_lo_u64(0x01FF_FF00);

    let mut log = IoWriteLog::default();
    step_until_pc(&mut m, after_ntsc_frame, 50_000, &mut log);

    let rd32 = |m: &mut Machine, off: u32| m.bus.read32(out_phys + off, m.now).0;
    assert_eq!(rd32(&mut m, 0x00), 0xFF00, "cold boot GsGetIMR must be 0xFF00");
    assert_eq!(rd32(&mut m, 0x04), 0xFF00, "GsPutIMR must return previous 0xFF00");
    assert_eq!(rd32(&mut m, 0x08), 0x7F00, "GsGetIMR must reflect new 0x7F00");

    // Extract GS privileged writes from SetGsCrt(1, 2, 1) (after the 1200_1010 IMR write).
    let crt_writes: Vec<(u32, u64)> = log
        .writes
        .iter()
        .filter(|&&(addr, _, _)| (0x1200_0000..0x1200_0100).contains(&addr))
        .map(|&(addr, val, bytes)| {
            assert_eq!(bytes, 8, "GS privileged write at 0x{addr:08X} must be 64-bit");
            (addr, val as u64)
        })
        .collect();
    assert_eq!(
        crt_writes,
        vec![
            (0x1200_0010, 0x0000_0007_4083_4504), // SMODE1 (PLL reset)
            (0x1200_0040, 0x0007_F5B6_1F06_F040), // SYNCH1
            (0x1200_0050, 0x0000_0000_0033_A4D8), // SYNCH2
            (0x1200_0060, 0x00C7_8006_01A0_1801), // SYNCV
            (0x1200_0020, 0x0000_0000_0000_0003), // SMODE2 (INT=1, FFMD=1)
            (0x1200_0030, 0x0000_0000_0000_0008), // SRFSH
            (0x1200_0010, 0x0000_0007_4081_4504), // SMODE1 (PLL run)
        ],
        "SetGsCrt(1, 2, 1) must emit the exact 7-write NTSC PCRTC sequence"
    );
    assert_eq!(m.gs.privileged_reg(Privileged::Smode1), 0x0000_0007_4081_4504);
    assert_eq!(m.gs.privileged_reg(Privileged::Smode2), 0x3);
    assert_eq!(m.gs.privileged_reg(Privileged::Srfsh), 0x8);
    assert_eq!(m.gs.privileged_reg(Privileged::Synch1), 0x0007_F5B6_1F06_F040);
    assert_eq!(m.gs.privileged_reg(Privileged::Synch2), 0x0000_0000_0033_A4D8);
    assert_eq!(m.gs.privileged_reg(Privileged::Syncv), 0x00C7_8006_01A0_1801);

    // Interlaced field mode (ffmd = 0) -> SMODE2 = 1.
    step_until_pc(&mut m, after_ntsc_field, 50_000, &mut log);
    assert_eq!(m.gs.privileged_reg(Privileged::Smode2), 0x1);

    // PAL fallback (display_mode = 3) writes SMODE2 cleanly without clobbering timing regs.
    log.writes.clear();
    step_until_pc(&mut m, done_pc, 50_000, &mut log);
    assert_eq!(m.gs.privileged_reg(Privileged::Smode2), 0x2);
    assert_eq!(log.writes.len(), 1);
    assert_eq!(log.writes[0].0, 0x1200_0020);
}

#[test]
fn set_syscall_74h_preserves_v0_runs_patched_5ah_5bh_83h_in_kernel_mode_and_guards_null_slots() {
    let mut m = boot_to_ready();
    let entry = 0x0010_0000u32;
    let fn_83_addr = 0x0010_1000u32;
    let fn_5a_addr = 0x0010_1100u32;
    let patch_src_addr = 0x0010_1200u32;
    let patch_dst_addr = 0x8007_6000u32;
    let out_uc = 0x2020_0000u32;
    let out_phys = 0x0020_0000u32;

    // Game-installed 83h handler: scans [a0..a1) for word `a2`, returns its KSEG0 address.
    let mut f83 = Assembler::new(fn_83_addr);
    let scan_loop = f83.here();
    let scan_found = f83.new_label();
    let scan_fail = f83.new_label();
    f83.beq(reg::A0, reg::A1, scan_fail);
    f83.nop();
    f83.lw(reg::T0, reg::A0, 0);
    f83.beq(reg::T0, reg::A2, scan_found);
    f83.nop();
    f83.addiu(reg::A0, reg::A0, 4);
    f83.beq(reg::ZERO, reg::ZERO, scan_loop);
    f83.nop();
    f83.bind(scan_found);
    f83.mov(reg::V0, reg::A0);
    f83.jr(reg::RA);
    f83.nop();
    f83.bind(scan_fail);
    f83.mov(reg::V0, reg::ZERO);
    f83.jr(reg::RA);
    f83.nop();
    let f83_bytes = f83.finish();

    // Game-installed 5Ah handler: kernel-mode memcpy(dst=$a0, src=$a1, len=$a2).
    let mut f5a = Assembler::new(fn_5a_addr);
    let cp_done = f5a.new_label();
    let cp_loop = f5a.here();
    f5a.beq(reg::A2, reg::ZERO, cp_done);
    f5a.nop();
    f5a.lbu(reg::T0, reg::A1, 0);
    f5a.sb(reg::T0, reg::A0, 0);
    f5a.addiu(reg::A0, reg::A0, 1);
    f5a.addiu(reg::A1, reg::A1, 1);
    f5a.addiu(reg::A2, reg::A2, -1);
    f5a.beq(reg::ZERO, reg::ZERO, cp_loop);
    f5a.nop();
    f5a.bind(cp_done);
    f5a.mov(reg::V0, reg::ZERO);
    f5a.jr(reg::RA);
    f5a.nop();
    let f5a_bytes = f5a.finish();

    // Game-installed 5Bh handler copied to 0x8007_6000:
    // 1. Captures COP0.Status into *(out + 0x20) to verify kernel mode with EXL=0, IE=0.
    // 2. Executes a nested negative syscall (-7Fh GetMemorySize) to verify COP0.EPC
    //    updates and ERET returns back into this handler cleanly.
    // 3. Returns ($v0 from -7Fh) | 0x5B.
    let mut f5b = Assembler::new(patch_dst_addr);
    f5b.addiu(reg::SP, reg::SP, -16);
    f5b.sw(reg::RA, reg::SP, 0);
    f5b.mfc0(reg::T0, cop0::STATUS);
    f5b.li32(reg::T1, out_uc);
    f5b.sw(reg::T0, reg::T1, 0x20);
    f5b.addiu(reg::V1, reg::ZERO, -0x7F);
    f5b.syscall();
    f5b.ori(reg::V0, reg::V0, 0x005B);
    f5b.lw(reg::RA, reg::SP, 0);
    f5b.addiu(reg::SP, reg::SP, 16);
    f5b.jr(reg::RA);
    f5b.nop();
    let f5b_bytes = f5b.finish();

    // Main test program exercising default -1 returns, 74h $v0 preservation,
    // 83h/5Ah/5Bh patch workflow, and null-slot guard after 74h(0x80, 0).
    let mut p = Assembler::new(entry);
    p.li32(reg::S0, out_uc);

    // Default unpatched 5Ah, 5Bh, 83h return -1.
    p.addiu(reg::V1, reg::ZERO, 0x5A);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x00);
    p.addiu(reg::V1, reg::ZERO, 0x5B);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x04);
    p.addiu(reg::V1, reg::ZERO, 0x83);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x08);

    // 74h must preserve $v0 (0x01F0_0100) while patching 83h.
    p.li32(reg::V0, 0x01F0_0100);
    p.addiu(reg::A0, reg::ZERO, 0x83);
    p.li32(reg::A1, fn_83_addr);
    p.addiu(reg::V1, reg::ZERO, 0x74);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x0C);

    // Call patched 83h to locate slot 0x83 inside kernel RAM (0x8001_0000 + 0x83*4).
    p.li32(reg::A0, 0x8000_0000);
    p.li32(reg::A1, 0x8008_0000);
    p.li32(reg::A2, fn_83_addr);
    p.addiu(reg::V1, reg::ZERO, 0x83);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x10);

    // Patch 5Ah = memcpy, copy f5b_bytes to 0x8007_6000, patch 5Bh = 0x8007_6000, call 5Bh.
    p.addiu(reg::A0, reg::ZERO, 0x5A);
    p.li32(reg::A1, fn_5a_addr);
    p.addiu(reg::V1, reg::ZERO, 0x74);
    p.syscall();

    p.li32(reg::A0, patch_dst_addr);
    p.li32(reg::A1, patch_src_addr);
    p.li32(reg::A2, f5b_bytes.len() as u32);
    p.addiu(reg::V1, reg::ZERO, 0x5A);
    p.syscall();

    p.addiu(reg::A0, reg::ZERO, 0x5B);
    p.li32(reg::A1, patch_dst_addr);
    p.addiu(reg::V1, reg::ZERO, 0x74);
    p.syscall();

    p.addiu(reg::V1, reg::ZERO, 0x5B);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x14);

    // Clear slot 0x80 to 0 via SetSyscall(0x80, 0) (as DMC/ICO do) and verify
    // both +0x80 and -0x80 safely return -1 without jumping to 0x0000_0000.
    p.addiu(reg::A0, reg::ZERO, 0x80);
    p.mov(reg::A1, reg::ZERO);
    p.addiu(reg::V1, reg::ZERO, 0x74);
    p.syscall();

    p.addiu(reg::V1, reg::ZERO, 0x80);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x18);

    p.addiu(reg::V1, reg::ZERO, -0x80);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x1C);

    let done_pc = p.current_addr();
    let spin = p.here();
    p.beq(reg::ZERO, reg::ZERO, spin);
    p.nop();
    let prog = p.finish();

    m.bus.ram[entry as usize..entry as usize + prog.len()].copy_from_slice(&prog);
    m.bus.ram[fn_83_addr as usize..fn_83_addr as usize + f83_bytes.len()]
        .copy_from_slice(&f83_bytes);
    m.bus.ram[fn_5a_addr as usize..fn_5a_addr as usize + f5a_bytes.len()]
        .copy_from_slice(&f5a_bytes);
    m.bus.ram[patch_src_addr as usize..patch_src_addr as usize + f5b_bytes.len()]
        .copy_from_slice(&f5b_bytes);

    m.ee.pc = entry;
    m.ee.next_pc = entry + 4;
    m.ee.gpr[29].set_lo_u64(0x01FF_FF00);

    let mut log = IoWriteLog::default();
    step_until_pc(&mut m, done_pc, 250_000, &mut log);

    let rd32 = |m: &mut Machine, off: u32| m.bus.read32(out_phys + off, m.now).0;
    assert_eq!(rd32(&mut m, 0x00), 0xFFFF_FFFF, "default 5Ah returns -1");
    assert_eq!(rd32(&mut m, 0x04), 0xFFFF_FFFF, "default 5Bh returns -1");
    assert_eq!(rd32(&mut m, 0x08), 0xFFFF_FFFF, "default 83h returns -1");
    assert_eq!(rd32(&mut m, 0x0C), 0x01F0_0100, "SetSyscall 74h preserves $v0");
    assert_eq!(
        rd32(&mut m, 0x10),
        ps2_bios::ee_kernel::EE_SYSCALL_TABLE_ADDR + 0x83 * 4,
        "patched 83h locates syscall table entry in kernel RAM"
    );
    assert_eq!(
        rd32(&mut m, 0x20),
        0x7002_0C00,
        "positive syscall handler runs in kernel mode with EXL=0, IE=0, EIE=0"
    );
    assert_eq!(
        rd32(&mut m, 0x14),
        0x0200_005B,
        "patched 5Bh at 0x8007_6000 executed nested -7Fh and returned cleanly"
    );
    assert_eq!(rd32(&mut m, 0x18), 0xFFFF_FFFF, "null-cleared +80h safely returns -1");
    assert_eq!(rd32(&mut m, 0x1C), 0xFFFF_FFFF, "null-cleared -80h safely returns -1");
}

#[test]
fn sif_set_dma_77h_and_isif_set_dchain_neg_78h_match_dmac_write_parity() {
    let mut m = boot_to_ready();
    let entry = 0x0010_0000u32;
    let sdd_phys = 0x0020_0100u32;
    let sdd_uc = 0x2020_0100u32;
    let payload_addr = 0x0020_0200u32;
    let out_uc = 0x2020_0000u32;
    let out_phys = 0x0020_0000u32;

    // Overlay EE kernel and deliberately dirty DATA_SIF_HEAD (0x11044) /
    // DATA_SIF_TAIL (0x11048) to prove DATA_SIF_LAST_ID == 0 guards against
    // uninitialized ring indices under overlay_ee_kernel.
    m.install_builtin_ee_kernel(&[]);
    m.bus.ram[0x0001_1044..0x0001_1048].copy_from_slice(&0x0000_0003u32.to_le_bytes());
    m.bus.ram[0x0001_1048..0x0001_104C].copy_from_slice(&0x0000_0009u32.to_le_bytes());

    // Pre-set D_CTRL.DMAE = 1, pending CIS6 in D_STAT (must NOT be W1C-cleared
    // by SifSetDma), and pre-arm channel 5 as active with upper TAG bits +
    // waiting_dreq = true to verify -78h resets active channel 5 cleanly.
    m.bus.dmac.ctrl = 1;
    m.bus.dmac.stat = 1 << 6;
    m.bus.channels[5].chcr = 0x9000_0184;
    m.bus.channels[5].qwc = 7;
    m.bus.channels[5].waiting_dreq = true;

    // Write a 1-descriptor SifDmaTransfer { src, dest, size=16, attr=0 }.
    let write32 = |ram: &mut [u8], addr: u32, v: u32| {
        let off = addr as usize;
        ram[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    write32(&mut m.bus.ram, sdd_phys, payload_addr);
    write32(&mut m.bus.ram, sdd_phys + 4, 0x0000_4000);
    write32(&mut m.bus.ram, sdd_phys + 8, 16);
    write32(&mut m.bus.ram, sdd_phys + 12, 0);

    let mut p = Assembler::new(entry);
    p.li32(reg::S0, out_uc);

    // 1. SifSetDma (77h)
    p.li32(reg::A0, sdd_uc);
    p.addiu(reg::A1, reg::ZERO, 1);
    p.addiu(reg::V1, reg::ZERO, 0x77);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x00);
    let after_77 = p.current_addr();

    // 2. iSifSetDChain (-78h)
    p.addiu(reg::V1, reg::ZERO, -0x78);
    p.syscall();
    let done_pc = p.current_addr();
    let spin = p.here();
    p.beq(reg::ZERO, reg::ZERO, spin);
    p.nop();
    let prog = p.finish();

    m.bus.ram[entry as usize..entry as usize + prog.len()].copy_from_slice(&prog);
    m.ee.pc = entry;
    m.ee.next_pc = entry + 4;
    m.ee.gpr[29].set_lo_u64(0x01FF_FF00);

    let mut log = IoWriteLog::default();
    step_until_pc(&mut m, after_77, 50_000, &mut log);

    // SifSetDma returned ID 1, used slot 0 (0x0004_0000), preserved D_STAT.CIS6,
    // did not spuriously write D_CTRL or D_STAT, bracketed ch 6 setup with
    // D_ENABLEW (1000_F590h), and launched ch 6 with CHCR = 0x0184.
    assert_eq!(m.bus.read32(out_phys, m.now).0, 1);
    assert_ne!(m.bus.dmac.stat & (1 << 6), 0, "SifSetDma must not clear pending D_STAT.CIS6");
    let dmac_writes_77: Vec<(u32, u32)> =
        log.writes.iter().map(|&(a, v, _)| (a, v as u32)).collect();
    assert_eq!(
        dmac_writes_77,
        vec![
            (0x1000_F590, ps2_bus::dmac::D_ENABLER_BOOT | 0x0001_0000), // disable DMAC
            (0x1000_C420, 0x0000_0000),                                 // D6_QWC = 0
            (0x1000_C430, ps2_bios::ee_kernel::EE_SIF_CHAIN_PHYS),      // D6_TADR = slot 0
            (0x1000_F590, ps2_bus::dmac::D_ENABLER_BOOT),               // re-enable DMAC
            (0x1000_C400, 0x0000_0184),                                 // D6_CHCR = 0x0184
        ],
        "SifSetDma DMAC port write sequence mismatch"
    );

    // Now test -78h (`iSifSetDChain`) on already-active channel 5.
    log.writes.clear();
    step_until_pc(&mut m, done_pc, 50_000, &mut log);

    let dmac_writes_78: Vec<(u32, u32)> =
        log.writes.iter().map(|&(a, v, _)| (a, v as u32)).collect();
    assert_eq!(
        dmac_writes_78,
        vec![
            (0x1000_C000, 0x0000_0000), // D5_CHCR = 0 (stop & clear stale TAG)
            (0x1000_C020, 0x0000_0000), // D5_QWC = 0
            (0x1000_C000, 0x0000_0184), // D5_CHCR = 0x0184
        ],
        "iSifSetDChain must emit the exact 3-write DMAC ch 5 reset+arm sequence"
    );
    assert_eq!(m.bus.channels[5].chcr, 0x0184);
    assert_eq!(m.bus.channels[5].qwc, 0);
    assert!(
        !m.bus.channels[5].waiting_dreq,
        "iSifSetDChain clearing STR first must reset waiting_dreq on active ch 5"
    );
}
