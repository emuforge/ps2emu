//! End-to-end `ps2-bios` integration tests covering PR #1 BIOS paths,
//! ISO 9660 extensionless `FOO.;1` lookup, and game-supplied IRX execution
//! (`thbase`, `thsemap`, `sysclib`, `stdio`, `vblank`, and threaded
//! `sifcmd` `sceSifRpcLoop` over custom SID `0x9000_0200`).

use std::path::PathBuf;

use forge_disc::Disc;
use ps2_bios::iop_state::{
    IOP_DMA_DPCR, IOP_DMA_DPCR2, STATE_CDVD_READ_BUF, STATE_IOMAN_DRVS, STATE_LC_UNRESOLVED_COUNT,
    STATE_UDNL_IMG_COUNT,
};
use ps2_bios::irx::{
    EXPORT_NAME_CDVDMAN, EXPORT_NAME_DMACMAN, EXPORT_NAME_IOMAN, EXPORT_NAME_LOADCORE,
    EXPORT_NAME_SECRMAN, EXPORT_NAME_SIFCMD, EXPORT_NAME_SIFMAN, EXPORT_NAME_SIO2MAN,
    EXPORT_NAME_STDIO, EXPORT_NAME_SYSCLIB, EXPORT_NAME_SYSMEM, EXPORT_NAME_THBASE,
    EXPORT_NAME_THSEMAP, EXPORT_NAME_TIMRMAN, EXPORT_NAME_VBLANK, IrxBuilder,
};
use ps2_bios::mips::{Assembler, reg};
use ps2_bios::sif_rpc::{
    SID_CDVDFSV_0596, SID_CDVDFSV_INIT, SID_CDVDFSV_NCMD, SID_CDVDFSV_SCMD, SID_CDVDFSV_SEARCH,
    SID_FILEIO_80000001, SID_FILEIO_80000003, SID_LOADFILE, SID_PADMAN_0, SID_PADMAN_EARLY_0,
    SID_PADMAN_EARLY_1, SID_SDRDRV, SIF_CMD_RESET, SIF_CMD_RPC_BIND, SIF_CMD_RPC_CALL,
    SIF_CMD_RPC_END, SifCmdHeader, SifDmaTransfer, SifRpcBindPkt, SifRpcCallPkt, SifRpcRendPkt,
    encode_init_pkt,
};
use ps2_types::bus::Device;

use crate::{DEFAULT_SIDELOAD_SP, IopTtyRing, Machine, PowerOn, StopReason};

const DVD_SECTOR: usize = 2048;

fn push_iso_dir_record(dir: &mut Vec<u8>, name: &[u8], lba: u32, size: u32, is_dir: bool) {
    let mut rec_len = 33 + name.len();
    if !rec_len.is_multiple_of(2) {
        rec_len += 1;
    }
    let start = dir.len();
    dir.resize(start + rec_len, 0);
    let rec = &mut dir[start..start + rec_len];
    rec[0] = rec_len as u8;
    rec[2..6].copy_from_slice(&lba.to_le_bytes());
    rec[6..10].copy_from_slice(&lba.to_be_bytes());
    rec[10..14].copy_from_slice(&size.to_le_bytes());
    rec[14..18].copy_from_slice(&size.to_be_bytes());
    rec[25] = if is_dir { 0x02 } else { 0x00 };
    rec[28..30].copy_from_slice(&1u16.to_le_bytes());
    rec[30..32].copy_from_slice(&1u16.to_be_bytes());
    rec[32] = name.len() as u8;
    rec[33..33 + name.len()].copy_from_slice(name);
}

fn build_synthetic_iso(files: &[(&str, &[u8])]) -> (Vec<u8>, Vec<(String, u32, u32)>) {
    let root_lba: u32 = 18;
    let mut next_lba: u32 = 20;
    let mut root_dir = Vec::new();
    push_iso_dir_record(&mut root_dir, &[0x00], root_lba, DVD_SECTOR as u32, true);
    push_iso_dir_record(&mut root_dir, &[0x01], root_lba, DVD_SECTOR as u32, true);

    let mut extents: Vec<(u32, &[u8])> = Vec::new();
    let mut table = Vec::new();
    for &(name, data) in files {
        let lba = next_lba;
        let sectors = data.len().div_ceil(DVD_SECTOR).max(1) as u32;
        next_lba += sectors;
        push_iso_dir_record(&mut root_dir, name.as_bytes(), lba, data.len() as u32, false);
        extents.push((lba, data));
        table.push((name.to_owned(), lba, data.len() as u32));
    }

    let total_sectors = next_lba;
    let mut image = vec![0u8; total_sectors as usize * DVD_SECTOR];

    let pvd = &mut image[16 * DVD_SECTOR..17 * DVD_SECTOR];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    pvd[40..72].fill(b' ');
    pvd[40..48].copy_from_slice(b"PS2TESTS");
    pvd[80..84].copy_from_slice(&total_sectors.to_le_bytes());
    pvd[84..88].copy_from_slice(&total_sectors.to_be_bytes());
    pvd[128..130].copy_from_slice(&(DVD_SECTOR as u16).to_le_bytes());
    pvd[130..132].copy_from_slice(&(DVD_SECTOR as u16).to_be_bytes());
    pvd[156] = 34;
    pvd[158..162].copy_from_slice(&root_lba.to_le_bytes());
    pvd[162..166].copy_from_slice(&root_lba.to_be_bytes());
    pvd[166..170].copy_from_slice(&(DVD_SECTOR as u32).to_le_bytes());
    pvd[170..174].copy_from_slice(&(DVD_SECTOR as u32).to_be_bytes());
    pvd[181] = 0x02;
    pvd[188] = 1;
    pvd[189] = 0x00;

    let term = &mut image[17 * DVD_SECTOR..18 * DVD_SECTOR];
    term[0] = 255;
    term[1..6].copy_from_slice(b"CD001");
    term[6] = 1;

    image[18 * DVD_SECTOR..18 * DVD_SECTOR + root_dir.len()].copy_from_slice(&root_dir);
    for (lba, data) in extents {
        let off = lba as usize * DVD_SECTOR;
        image[off..off + data.len()].copy_from_slice(data);
    }
    (image, table)
}

fn open_temp_iso(tag: &str, bytes: &[u8]) -> (PathBuf, Disc) {
    let dir = std::env::temp_dir().join(format!("ps2-core-bios-tests-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let path = dir.join(format!("{tag}.iso"));
    std::fs::write(&path, bytes).expect("write synthetic iso");
    let disc = Disc::open(&path).expect("open synthetic iso");
    (path, disc)
}

fn wrap_ee_elf_with_bss(entry: u32, code: &[u8], bss_len: u32) -> Vec<u8> {
    let ph_off: u32 = 52;
    let code_off: u32 = 52 + 32;
    let filesz = code.len() as u32;
    let memsz = filesz + bss_len;
    let mut elf = vec![0u8; code_off as usize + code.len()];
    elf[0..4].copy_from_slice(b"\x7FELF");
    elf[4] = 1; // ELFCLASS32
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&8u16.to_le_bytes()); // EM_MIPS
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..28].copy_from_slice(&entry.to_le_bytes());
    elf[28..32].copy_from_slice(&ph_off.to_le_bytes());
    elf[40..42].copy_from_slice(&52u16.to_le_bytes());
    elf[42..44].copy_from_slice(&32u16.to_le_bytes());
    elf[44..46].copy_from_slice(&1u16.to_le_bytes());
    let ph = &mut elf[52..84];
    ph[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    ph[4..8].copy_from_slice(&code_off.to_le_bytes());
    ph[8..12].copy_from_slice(&entry.to_le_bytes());
    ph[12..16].copy_from_slice(&entry.to_le_bytes());
    ph[16..20].copy_from_slice(&filesz.to_le_bytes());
    ph[20..24].copy_from_slice(&memsz.to_le_bytes());
    ph[24..28].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    ph[28..32].copy_from_slice(&16u32.to_le_bytes());
    elf[code_off as usize..].copy_from_slice(code);
    elf
}

fn wrap_ee_elf(entry: u32, code: &[u8]) -> Vec<u8> {
    wrap_ee_elf_with_bss(entry, code, 0)
}

/// Emits EE code that sends `len` `SifDmaTransfer` descriptors via syscall `77h`
/// and waits for SIF1 completion (`76h < 0`), optionally waiting for a SIF0
/// `REND` packet (`D_STAT` bit 5).
fn emit_ee_sif_tx(p: &mut Assembler, sdd_addr: u32, len: i16, wait_sif0: bool) {
    // Re-arm SIF0 destination chain (`78h`) and clear stale D_STAT bit 5.
    if wait_sif0 {
        p.li32(reg::T0, 0xB000_E010);
        p.addiu(reg::T1, reg::ZERO, 1 << 5);
        p.sw(reg::T1, reg::T0, 0);
        p.addiu(reg::V1, reg::ZERO, 0x78);
        p.syscall();
    }
    p.li32(reg::A0, sdd_addr);
    p.addiu(reg::A1, reg::ZERO, len);
    p.addiu(reg::V1, reg::ZERO, 0x77);
    p.syscall();
    p.mov(reg::S0, reg::V0);
    let wait_tx = p.here();
    p.mov(reg::A0, reg::S0);
    p.addiu(reg::V1, reg::ZERO, 0x76);
    p.syscall();
    p.bgez(reg::V0, wait_tx);
    p.nop();
    if wait_sif0 {
        let wait_rx = p.here();
        p.li32(reg::T0, 0xB000_E010);
        p.lw(reg::T1, reg::T0, 0);
        p.andi(reg::T1, reg::T1, 1 << 5);
        p.beq(reg::T1, reg::ZERO, wait_rx);
        p.nop();
        p.sw(reg::T1, reg::T0, 0);
    }
}

/// Builds a tiny custom IRX whose `_start` writes `0xCAFE_1234` to IOP RAM
/// `0x001E_0000` and returns `0` (`RESIDENT_END`).
fn build_marker_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    b.asm.bind(lbl_start);
    b.asm.li32(reg::T0, 0x001E_0000);
    b.asm.li32(reg::T1, 0xCAFE_1234);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.finish_elf(lbl_start)
}

/// Builds a custom game-style IRX importing `thbase`, `thsemap`, `sysclib`,
/// `stdio`, `vblank`, and `sifcmd` (`0Eh, 10h, 11h, 13h, 16h`).
///
/// `_start` exercises `sysclib` (`memset`/`sprintf`/`strlen`), prints
/// `"IRX:S:beef:7\n"` via `stdio::printf` (to `IOMAN 07h` TTY ring), exercises
/// `thsemap` (`CreateSema`/`PollSema`/`SignalSema`/`WaitSema`), queries
/// `thbase::GetSystemTime`, registers a `vblank` start handler, and spawns a
/// priority-32 IOP RPC thread running `sceSifSetRpcQueue` +
/// `sceSifRegisterRpc(0x9000_0200)` + `sceSifRpcLoop`.
fn build_custom_rpc_game_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_rpc_thread = b.asm.new_label();
    let lbl_rpc_fn = b.asm.new_label();
    let lbl_vblank_cb = b.asm.new_label();

    let thbase = b.emit_import_table(EXPORT_NAME_THBASE, 0x0102, &[0x04, 0x06, 0x14, 0x22]);
    let imp_create_thread = thbase[0];
    let imp_start_thread = thbase[1];
    let imp_get_tid = thbase[2];
    let imp_get_systime = thbase[3];

    let thsemap = b.emit_import_table(EXPORT_NAME_THSEMAP, 0x0101, &[0x04, 0x06, 0x08, 0x09]);
    let imp_create_sema = thsemap[0];
    let imp_signal_sema = thsemap[1];
    let imp_wait_sema = thsemap[2];
    let imp_poll_sema = thsemap[3];

    let sysclib = b.emit_import_table(EXPORT_NAME_SYSCLIB, 0x0103, &[0x0E, 0x13, 0x1B]);
    let imp_memset = sysclib[0];
    let imp_sprintf = sysclib[1];
    let imp_strlen = sysclib[2];

    let stdio = b.emit_import_table(EXPORT_NAME_STDIO, 0x0103, &[0x04]);
    let imp_printf = stdio[0];

    let vblank = b.emit_import_table(EXPORT_NAME_VBLANK, 0x0101, &[0x08]);
    let imp_reg_vblank = vblank[0];

    let sifcmd = b.emit_import_table(EXPORT_NAME_SIFCMD, 0x0101, &[0x0E, 0x10, 0x11, 0x13, 0x16]);
    let imp_sif_init_rpc = sifcmd[0];
    let _imp_sif_call_rpc = sifcmd[1];
    let imp_sif_reg_rpc = sifcmd[2];
    let imp_sif_set_queue = sifcmd[3];
    let imp_sif_rpc_loop = sifcmd[4];

    // Module `.rodata` and `.data` buffers (relocated via `la_reloc`).
    let str_fmt_sprintf = b.asm.here();
    b.asm.emit_bytes_padded(b"S:%04x:%d\0");
    let str_fmt_printf = b.asm.here();
    b.asm.emit_bytes_padded(b"IRX:%s\n\0");

    let data_vblank_count = b.asm.here();
    b.asm.emit(0);
    let data_sema_ok = b.asm.here();
    b.asm.emit(0);
    let data_sprintf_len = b.asm.here();
    b.asm.emit(0);
    let data_systime = b.asm.here();
    b.asm.emit(0);
    b.asm.emit(0);
    let data_fmt_buf = b.asm.here();
    for _ in 0..16 {
        b.asm.emit(0); // 64 bytes
    }
    let data_qd = b.asm.here();
    for _ in 0..8 {
        b.asm.emit(0); // 32 bytes SifRpcDataQueue
    }
    let data_sd = b.asm.here();
    for _ in 0..20 {
        b.asm.emit(0); // 80 bytes SifRpcServerData
    }
    let data_rpc_buf = b.asm.here();
    for _ in 0..16 {
        b.asm.emit(0); // 64 bytes RPC I/O buffer
    }

    // 00h _start:
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -48);
    b.asm.sw(reg::S0, reg::SP, 32);
    b.asm.sw(reg::S1, reg::SP, 36);
    b.asm.sw(reg::RA, reg::SP, 40);

    // 1. Exercise `sysclib::memset`, `sprintf`, `strlen`, and `stdio::printf`.
    b.la_reloc(reg::A0, data_fmt_buf);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.addiu(reg::A2, reg::ZERO, 64);
    b.jal_reloc(imp_memset);
    b.asm.nop();

    b.la_reloc(reg::A0, data_fmt_buf);
    b.la_reloc(reg::A1, str_fmt_sprintf);
    b.asm.li32(reg::A2, 0xBEEF);
    b.asm.addiu(reg::A3, reg::ZERO, 7);
    b.jal_reloc(imp_sprintf);
    b.asm.nop();

    b.la_reloc(reg::A0, data_fmt_buf);
    b.jal_reloc(imp_strlen);
    b.asm.nop();
    b.la_reloc(reg::T0, data_sprintf_len);
    b.asm.sw(reg::V0, reg::T0, 0);

    b.la_reloc(reg::A0, str_fmt_printf);
    b.la_reloc(reg::A1, data_fmt_buf);
    b.jal_reloc(imp_printf);
    b.asm.nop();

    // 2. Exercise `thsemap`: CreateSema(init=0, max=2) -> PollSema (<0) -> SignalSema x2 -> WaitSema (0).
    //    Build SemaParam on stack SP+16..+32: { attr=0, option=0, initial=0, max=2 }.
    b.asm.sw(reg::ZERO, reg::SP, 16);
    b.asm.sw(reg::ZERO, reg::SP, 20);
    b.asm.sw(reg::ZERO, reg::SP, 24);
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.sw(reg::T0, reg::SP, 28);
    b.asm.addiu(reg::A0, reg::SP, 16);
    b.jal_reloc(imp_create_sema);
    b.asm.nop();
    b.asm.mov(reg::S0, reg::V0); // sid

    b.asm.mov(reg::A0, reg::S0);
    b.jal_reloc(imp_poll_sema);
    b.asm.nop();
    b.asm.mov(reg::S1, reg::V0); // expect < 0

    b.asm.mov(reg::A0, reg::S0);
    b.jal_reloc(imp_signal_sema);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S0);
    b.jal_reloc(imp_signal_sema);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S0);
    b.jal_reloc(imp_wait_sema);
    b.asm.nop();

    // Mark `data_sema_ok = 1` if sid > 0 && poll < 0 && wait == 0.
    let sema_skip = b.asm.new_label();
    b.asm.blez(reg::S0, sema_skip);
    b.asm.nop();
    b.asm.bgez(reg::S1, sema_skip);
    b.asm.nop();
    b.asm.bne(reg::V0, reg::ZERO, sema_skip);
    b.asm.nop();
    b.la_reloc(reg::T0, data_sema_ok);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.bind(sema_skip);

    // 3. Query `thbase::GetSystemTime`.
    b.la_reloc(reg::A0, data_systime);
    b.jal_reloc(imp_get_systime);
    b.asm.nop();

    // 4. Register `vblank` start handler (`end = 0`, `prio = 1`, `arg = &data_vblank_count`).
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.la_reloc(reg::A2, lbl_vblank_cb);
    b.la_reloc(reg::A3, data_vblank_count);
    b.jal_reloc(imp_reg_vblank);
    b.asm.nop();

    // 5. Create & start priority-32 IOP RPC thread (`iop_thread_t` at SP+0..+20):
    //    { attr=0x02000000 (TH_C), option=0, thread=lbl_rpc_thread, stacksize=0x800, priority=32 }.
    b.asm.li32(reg::T0, 0x0200_0000);
    b.asm.sw(reg::T0, reg::SP, 0);
    b.asm.sw(reg::ZERO, reg::SP, 4);
    b.la_reloc(reg::T0, lbl_rpc_thread);
    b.asm.sw(reg::T0, reg::SP, 8);
    b.asm.addiu(reg::T0, reg::ZERO, 0x800);
    b.asm.sw(reg::T0, reg::SP, 12);
    b.asm.addiu(reg::T0, reg::ZERO, 32);
    b.asm.sw(reg::T0, reg::SP, 16);
    b.asm.mov(reg::A0, reg::SP);
    b.jal_reloc(imp_create_thread);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::V0);
    b.asm.mov(reg::A1, reg::ZERO);
    b.jal_reloc(imp_start_thread);
    b.asm.nop();

    b.asm.mov(reg::V0, reg::ZERO); // RESIDENT_END
    b.asm.lw(reg::S0, reg::SP, 32);
    b.asm.lw(reg::S1, reg::SP, 36);
    b.asm.lw(reg::RA, reg::SP, 40);
    b.asm.addiu(reg::SP, reg::SP, 48);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // VBlank start callback: increments `*(u32*)$a0` and returns 1.
    b.asm.bind(lbl_vblank_cb);
    b.asm.lw(reg::T0, reg::A0, 0);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::A0, 0);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // IOP RPC server thread: `sceSifInitRpc` -> `sceSifSetRpcQueue` ->
    // `sceSifRegisterRpc(0x9000_0200)` -> `sceSifRpcLoop(&qd)`.
    b.asm.bind(lbl_rpc_thread);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.mov(reg::A0, reg::ZERO);
    b.jal_reloc(imp_sif_init_rpc);
    b.asm.nop();
    b.jal_reloc(imp_get_tid);
    b.asm.nop();
    b.la_reloc(reg::A0, data_qd);
    b.asm.mov(reg::A1, reg::V0);
    b.jal_reloc(imp_sif_set_queue);
    b.asm.nop();

    b.la_reloc(reg::A0, data_sd);
    b.asm.li32(reg::A1, 0x9000_0200);
    b.la_reloc(reg::A2, lbl_rpc_fn);
    b.la_reloc(reg::A3, data_rpc_buf);
    b.asm.sw(reg::ZERO, reg::SP, 16); // cfunc
    b.asm.sw(reg::ZERO, reg::SP, 20); // cbuf
    b.la_reloc(reg::T0, data_qd);
    b.asm.sw(reg::T0, reg::SP, 24); // qd
    b.jal_reloc(imp_sif_reg_rpc);
    b.asm.nop();

    b.la_reloc(reg::A0, data_qd);
    b.jal_reloc(imp_sif_rpc_loop);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // RPC handler `rpc_fn($a0 = fno, $a1 = buf, $a2 = len) -> buf`:
    //   out[0] = fno
    //   out[1] = in[0] ^ 0xA5A5_5A5A
    //   out[2] = in[1] + 100
    //   out[3] = (vblank_count << 16) | (sema_ok << 8) | sprintf_len
    b.asm.bind(lbl_rpc_fn);
    b.asm.lw(reg::T0, reg::A1, 0);
    b.asm.lw(reg::T1, reg::A1, 4);
    b.asm.li32(reg::T2, 0xA5A5_5A5A);
    b.asm.xor(reg::T0, reg::T0, reg::T2);
    b.asm.addiu(reg::T1, reg::T1, 100);
    b.asm.sw(reg::A0, reg::A1, 0);
    b.asm.sw(reg::T0, reg::A1, 4);
    b.asm.sw(reg::T1, reg::A1, 8);

    b.la_reloc(reg::T3, data_vblank_count);
    b.asm.lw(reg::T4, reg::T3, 0);
    b.la_reloc(reg::T5, data_sema_ok);
    b.asm.lw(reg::T6, reg::T5, 0);
    b.la_reloc(reg::T7, data_sprintf_len);
    b.asm.lw(reg::T8, reg::T7, 0);
    b.asm.nop();
    b.asm.sll(reg::T4, reg::T4, 16);
    b.asm.sll(reg::T6, reg::T6, 8);
    b.asm.or(reg::T4, reg::T4, reg::T6);
    b.asm.or(reg::T4, reg::T4, reg::T8);
    b.asm.sw(reg::T4, reg::A1, 12);
    b.asm.mov(reg::V0, reg::A1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

#[test]
fn ps2_bios_pr1_paths_and_iso9660_trailing_dot_end_to_end() {
    let marker_irx = build_marker_irx();
    let foo_data = b"NOEXT-MATCH-OK!!";
    let (iso_bytes, table) = build_synthetic_iso(&[
        ("FOO.;1", foo_data),
        ("DATA.BIN;1", b"PS2EMU-CDVD-OK!!"),
        ("CUSTOM.IRX;1", &marker_irx),
    ]);
    let foo_lba = table.iter().find(|(n, _, _)| n == "FOO.;1").unwrap().1;
    let (iso_path, disc) = open_temp_iso("pr1-paths", &iso_bytes);

    let mut m = Machine::new(PowerOn::default(), false);
    m.attach_disc(disc);

    // EE test program addresses.
    let entry = 0x0010_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0022_0000u32;
    let out_base = 0x0023_0000u32;
    let ee_cdlfile_dst = 0x0023_0100u32;
    let ee_cdread_dst = 0x0023_0200u32;

    let mut p = Assembler::new(entry);
    let lbl_t3_handler = p.new_label();
    let lbl_after_t3 = p.new_label();

    // 1. Exercise EE syscalls `79h`/`7Ah` (`SifSetReg`/`SifGetReg` on software
    //    `SREG[2]` = `0x8000_0002` and hardware `SIF_REG_SUBADDR` = `2`) and
    //    `6Bh` (`SifStopDma`).
    p.li32(reg::A0, 0x8000_0002);
    p.li32(reg::A1, 0x5566_7788);
    p.addiu(reg::V1, reg::ZERO, 0x79);
    p.syscall();
    p.li32(reg::A0, 0x8000_0002);
    p.addiu(reg::V1, reg::ZERO, 0x7A);
    p.syscall();
    p.li32(reg::T0, out_base);
    p.sw(reg::V0, reg::T0, 0); // out[0] = SifGetReg(0x8000_0002)

    p.addiu(reg::A0, reg::ZERO, 2);
    p.addiu(reg::V1, reg::ZERO, 0x7A);
    p.syscall();
    p.li32(reg::T0, out_base);
    p.sw(reg::V0, reg::T0, 40); // out[10] = SifGetReg(2) == SMCOM (0x3000)

    p.addiu(reg::V1, reg::ZERO, 0x6B);
    p.syscall();
    p.li32(reg::T0, out_base);
    p.sw(reg::V0, reg::T0, 4); // out[1] = SifStopDma() (0)

    // 2. Exercise patched kernel INTC slot `12Ch` (Timer 3) via `SYSCALL 74h`.
    p.addiu(reg::A0, reg::ZERO, 0x12C);
    p.li32(reg::A1, 0x1234_5678); // patched below after resolving `lbl_t3_handler`
    let patch_t3_addr_off = p.byte_len() - 8;
    p.addiu(reg::V1, reg::ZERO, 0x74);
    p.syscall();

    // Arm EE Timer 3 (`1000_1800h`): COUNT=0, COMP=32, MODE=0x0180 (CUE|CMPE, bus/1).
    p.li32(reg::T0, 0xB000_1800);
    p.sw(reg::ZERO, reg::T0, 0x00);
    p.addiu(reg::T1, reg::ZERO, 32);
    p.sw(reg::T1, reg::T0, 0x20);
    p.addiu(reg::T1, reg::ZERO, 0x0180);
    p.sw(reg::T1, reg::T0, 0x10);

    // Wait for patched Timer 3 handler to set `out[2] = 0x7373_7373`.
    let wait_t3 = p.here();
    p.li32(reg::T0, out_base);
    p.lw(reg::T1, reg::T0, 8);
    p.beq(reg::T1, reg::ZERO, wait_t3);
    p.nop();
    p.beq(reg::ZERO, reg::ZERO, lbl_after_t3);
    p.nop();

    // Patched Timer 3 kernel handler (`0x12C`): sets `out[2]`, stops Timer 3, clears EQUF.
    p.bind(lbl_t3_handler);
    let t3_handler_addr = entry + p.byte_len() as u32;
    p.li32(reg::T0, out_base);
    p.li32(reg::T1, 0x7373_7373);
    p.sw(reg::T1, reg::T0, 8);
    p.li32(reg::T0, 0xB000_1800);
    p.addiu(reg::T1, reg::ZERO, 0x0400); // clear EQUF, CUE=0
    p.sw(reg::T1, reg::T0, 0x10);
    p.addiu(reg::V0, reg::ZERO, -1); // stop chain
    p.jr(reg::RA);
    p.nop();

    p.bind(lbl_after_t3);
    // 3. Send SIF_CMD_INIT + SIF_CMD_RESET (`IOPRP250.IMG`).
    let sdd_init = 0x0020_4000u32;
    let sdd_reset = 0x0020_4020u32;
    let sdd_bind = 0x0020_4040u32;
    let sdd_call = 0x0020_4080u32; // 2 descriptors (payload + call pkt)
    let pkt_bind = 0x0020_0080u32;
    let pkt_call = 0x0020_0100u32;
    let payload_buf = 0x0020_1000u32;

    emit_ee_sif_tx(&mut p, sdd_reset, 1, false);
    // Give IOP a slice to process SIF_CMD_RESET, then send SIF_CMD_INIT
    // (SIF_CMD_RESET clears STATE_SIF_EE_RECV, matching real IOP reboot).
    p.addiu(reg::T3, reg::ZERO, 2000);
    let spin_reset = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, spin_reset);
    p.nop();
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);
    p.addiu(reg::T3, reg::ZERO, 2000);
    let spin_init = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, spin_init);
    p.nop();

    // Helper: bind `sid` (stored at pkt_bind+32), fill pkt_call+52 (server) & sdd_call+4 (buff),
    // then call `fno` with `send_size` and `recv_size`.
    let emit_bind = |p: &mut Assembler, sid: u32| {
        p.li32(reg::T0, pkt_bind);
        p.li32(reg::T1, sid);
        p.sw(reg::T1, reg::T0, 32);
        emit_ee_sif_tx(p, sdd_bind, 1, true);
        // Copy REND.server (+36) -> pkt_call+52 and REND.buff (+40) -> sdd_call+4.
        p.li32(reg::T0, ee_rx_rend);
        p.lw(reg::T1, reg::T0, 36); // server
        p.lw(reg::T2, reg::T0, 40); // buff
        p.li32(reg::T3, pkt_call);
        p.sw(reg::T1, reg::T3, 52);
        p.li32(reg::T4, sdd_call);
        p.sw(reg::T2, reg::T4, 4);
    };
    let emit_call = |p: &mut Assembler, fno: u32, send_size: u32, recv_size: u32| {
        p.li32(reg::T0, pkt_call);
        p.li32(reg::T1, fno);
        p.sw(reg::T1, reg::T0, 32); // rpc_number
        p.li32(reg::T1, send_size);
        p.sw(reg::T1, reg::T0, 36); // send_size
        p.li32(reg::T1, recv_size);
        p.sw(reg::T1, reg::T0, 44); // recv_size
        p.li32(reg::T2, sdd_call);
        p.li32(reg::T1, send_size);
        p.sw(reg::T1, reg::T2, 8); // SifDmaTransfer[0].size
        emit_ee_sif_tx(p, sdd_call, 2, true);
    };

    // 4. LOADFILE: `fno=0xFF` (version "2500"), `fno=0x00` cdrom0:\CUSTOM.IRX;1,
    //    `rom0:LIBSD`, and `rom0:SDRDRV`.
    emit_bind(&mut p, SID_LOADFILE);
    emit_call(&mut p, 0xFF, 16, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 12); // out[3] = LOADFILE version word ("2500")

    // Load `cdrom0:\CUSTOM.IRX;1` using 512-byte packet (path at +8).
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0); // arglen = 0
    for (i, chunk) in b"cdrom0:\\CUSTOM.IRX;1\0\0\0\0".chunks(4).enumerate() {
        let w = u32::from_le_bytes(chunk.try_into().unwrap());
        p.li32(reg::T1, w);
        p.sw(reg::T1, reg::T0, (8 + i * 4) as i16);
    }
    emit_call(&mut p, 0x00, 512, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 16); // out[4] = CUSTOM.IRX mod id

    // Load `rom0:LIBSD` and `rom0:SDRDRV` (short path wire).
    for path_bytes in [b"rom0:LIBSD\0\0" as &[u8], b"rom0:SDRDRV\0"] {
        p.li32(reg::T0, payload_buf);
        for (i, chunk) in path_bytes.chunks(4).enumerate() {
            let w = u32::from_le_bytes(chunk.try_into().unwrap());
            p.li32(reg::T1, w);
            p.sw(reg::T1, reg::T0, (i * 4) as i16);
        }
        emit_call(&mut p, 0x00, 32, 16);
    }

    // 5. SDRDRV (`80000701h`): call `0x8000` (`rSdInit`).
    emit_bind(&mut p, SID_SDRDRV);
    p.li32(reg::T0, payload_buf);
    p.li32(reg::T1, 0x8000);
    p.sw(reg::T1, reg::T0, 0);
    p.sw(reg::ZERO, reg::T0, 4);
    emit_call(&mut p, 0, 16, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 20); // out[5] = SDRDRV rSdInit reply (0)

    // 6. CDVDFSV: Init (`80000592h`), S-cmd (`80000593h` fno=0x03 & 0x22),
    //    SearchFile (`80000597h` 300-byte retail wire for `\FOO` -> `FOO.;1`),
    //    and N-cmd (`80000595h` fno=0x01 reading `\FOO`'s sector to EE RAM).
    emit_bind(&mut p, SID_CDVDFSV_INIT);
    emit_call(&mut p, 0, 16, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 24); // out[6] = CdInit (1)

    emit_bind(&mut p, SID_CDVDFSV_SCMD);
    emit_call(&mut p, 0x03, 16, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 28); // out[7] = sceCdGetDiskType

    emit_call(&mut p, 0x22, 16, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 32); // out[8] = sceCdMmode (1)

    // SearchFile 300-byte packet: path at +36 (`"\\FOO\0"`), ee_dest at +292.
    emit_bind(&mut p, SID_CDVDFSV_SEARCH);
    p.li32(reg::T0, payload_buf);
    p.li32(reg::T1, u32::from_le_bytes(*b"\\FOO"));
    p.sw(reg::T1, reg::T0, 36);
    p.sw(reg::ZERO, reg::T0, 40);
    p.li32(reg::T1, ee_cdlfile_dst);
    p.sw(reg::T1, reg::T0, 292);
    emit_call(&mut p, 0, 304, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 36); // out[9] = SearchFile found (1)

    // N-cmd `fno=0x01`: read `sceCdlFILE.lba` (at ee_cdlfile_dst+0), 1 sector into ee_cdread_dst.
    emit_bind(&mut p, SID_CDVDFSV_NCMD);
    p.li32(reg::T0, ee_cdlfile_dst);
    p.lw(reg::T1, reg::T0, 0); // lba from SearchFile!
    p.li32(reg::T2, payload_buf);
    p.sw(reg::T1, reg::T2, 0);
    p.addiu(reg::T1, reg::ZERO, 1);
    p.sw(reg::T1, reg::T2, 4);
    p.li32(reg::T1, ee_cdread_dst);
    p.sw(reg::T1, reg::T2, 8);
    emit_call(&mut p, 0x01, 32, 16);

    // Exit cleanly via `$ra` (`launcher_wait_addr`).
    p.jr(reg::RA);
    p.nop();

    // Patch `li32 $a1, t3_handler_addr` now that its address is known.
    let mut code = p.finish();
    let hi = ((t3_handler_addr >> 16) & 0xFFFF) as u16;
    let lo = (t3_handler_addr & 0xFFFF) as u16;
    let lui_a1 = 0x3C05_0000u32 | u32::from(hi);
    let ori_a1 = 0x34A5_0000u32 | u32::from(lo);
    code[patch_t3_addr_off..patch_t3_addr_off + 4].copy_from_slice(&lui_a1.to_le_bytes());
    code[patch_t3_addr_off + 4..patch_t3_addr_off + 8].copy_from_slice(&ori_a1.to_le_bytes());

    let elf = wrap_ee_elf(entry, &code);
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("bios boot");
    // Verify fast LOADCORE boot finished well inside 1 frame (`< 4.9M` EE cycles).
    assert!(m.now < 4_900_000, "ps2-bios boot exceeded 1-frame budget: {} cycles", m.now);

    let iop_recv = m.read32(0x1000_F210, m.now).0;
    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };

    // Populate static SIF packets and descriptors in EE RAM.
    let pkt_init = 0x0020_0000u32;
    let pkt_reset = 0x0020_0020u32;
    wr(&mut m.bus.ram, pkt_init, &encode_init_pkt(0, ee_rx_rend));
    let mut reset_bytes = [0u8; 96];
    reset_bytes[0..16].copy_from_slice(
        &SifCmdHeader { psize: 96, dsize: 0, dest: 0, cid: SIF_CMD_RESET, opt: 0 }.to_bytes(),
    );
    let reset_arg = b"rom0:UDNL cdrom0:\\IOPRP250.IMG;1\0";
    reset_bytes[16..20].copy_from_slice(&(reset_arg.len() as u32).to_le_bytes());
    reset_bytes[24..24 + reset_arg.len()].copy_from_slice(reset_arg);
    wr(&mut m.bus.ram, pkt_reset, &reset_bytes);

    wr(
        &mut m.bus.ram,
        pkt_bind,
        &SifRpcBindPkt { rec_id: 1, pkt_addr: pkt_bind, rpc_id: 1, client: 0x0018_0000, sid: 0 }
            .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        pkt_call,
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: pkt_call,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 16,
            receive: ee_rx_reply,
            recv_size: 16,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );

    wr(
        &mut m.bus.ram,
        sdd_init,
        &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_reset,
        &SifDmaTransfer { src: pkt_reset, dest: iop_recv, size: 96, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_bind,
        &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call,
        &SifDmaTransfer { src: payload_buf, dest: 0, size: 16, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call + 16,
        &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
    );

    let run = m.run_until_pc(exit_pc, 60, Some(300_000_000));
    assert_eq!(
        run.stop,
        StopReason::ReachedPc,
        "EE failed to finish PR #1 test at 0x{:08X}",
        run.pc
    );

    let rd32 = |buf: &[u8], addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([buf[a], buf[a + 1], buf[a + 2], buf[a + 3]])
    };
    assert_eq!(rd32(&m.bus.ram, out_base), 0x5566_7788, "SifSetReg/SifGetReg (79h/7Ah) SREG[2]");
    assert_eq!(rd32(&m.bus.ram, out_base + 4), 0, "SifStopDma (6Bh)");
    assert_eq!(
        rd32(&m.bus.ram, out_base + 40),
        ps2_bios::iop_state::IOP_SIF1_RECV_ADDR,
        "SifGetReg(2) reads SMCOM"
    );
    assert_eq!(rd32(&m.bus.ram, out_base + 8), 0x7373_7373, "Patched Timer 3 INTC slot 12Ch");
    assert_eq!(
        rd32(&m.bus.ram, out_base + 12),
        u32::from_le_bytes(*b"2500"),
        "SIF_CMD_RESET + LOADFILE FFh"
    );
    assert!(
        (rd32(&m.bus.ram, out_base + 16) as i32) > 0,
        "LOADFILE 00h + MODLOAD cdrom0:\\CUSTOM.IRX;1"
    );
    assert_eq!(rd32(&m.iop.ram, 0x001E_0000), 0xCAFE_1234, "CUSTOM.IRX _start executed on IOP");
    assert_eq!(rd32(&m.bus.ram, out_base + 20), 0, "SDRDRV rSdInit succeeded");
    assert_eq!(m.spu2.read16(0x760, m.now).0, 0x3FFF, "SDRDRV drove LIBSD -> SPU2 MVOL_L");
    assert_eq!(rd32(&m.bus.ram, out_base + 24), 1, "CDVDFSV Init (80000592h)");
    assert_ne!(rd32(&m.bus.ram, out_base + 28), 0, "CDVDFSV S-cmd fno=0x03 disk type");
    assert_eq!(rd32(&m.bus.ram, out_base + 32), 1, "CDVDFSV S-cmd fno=0x22 Mmode");
    assert_eq!(rd32(&m.bus.ram, out_base + 36), 1, "CDVDFSV SearchFile (80000597h) matched \\FOO");
    assert_eq!(
        rd32(&m.bus.ram, ee_cdlfile_dst),
        foo_lba,
        "CDVDMAN 0Ah + CDVDFSV DMA'd exact FOO.;1 LBA"
    );
    assert_eq!(rd32(&m.bus.ram, ee_cdlfile_dst + 4), foo_data.len() as u32);
    assert_eq!(
        &m.bus.ram[ee_cdread_dst as usize..ee_cdread_dst as usize + foo_data.len()],
        foo_data,
        "CDVDFSV N-cmd Read delivered FOO.;1 bytes to EE RAM"
    );

    let _ = std::fs::remove_file(iso_path);
}

#[test]
fn ps2_bios_game_irx_threads_stdio_vblank_and_custom_sif_rpc_end_to_end() {
    let custom_irx = build_custom_rpc_game_irx();
    let (iso_bytes, _) = build_synthetic_iso(&[("GAME.IRX;1", &custom_irx)]);
    let (iso_path, disc) = open_temp_iso("game-irx-rpc", &iso_bytes);

    let mut m = Machine::new(PowerOn::default(), false);
    m.attach_disc(disc);

    let entry = 0x0010_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0022_0000u32;
    let pkt_init = 0x0020_0000u32;
    let pkt_bind = 0x0020_0080u32;
    let pkt_call = 0x0020_0100u32;
    let payload_buf = 0x0020_1000u32;
    let sdd_init = 0x0020_4000u32;
    let sdd_bind = 0x0020_4040u32;
    let sdd_call = 0x0020_4080u32;

    let mut p = Assembler::new(entry);
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);

    // 1. Bind LOADFILE (`80000006h`) and load `cdrom0:\GAME.IRX;1`.
    p.li32(reg::T0, pkt_bind);
    p.li32(reg::T1, SID_LOADFILE);
    p.sw(reg::T1, reg::T0, 32);
    emit_ee_sif_tx(&mut p, sdd_bind, 1, true);
    p.li32(reg::T0, ee_rx_rend);
    p.lw(reg::T1, reg::T0, 36);
    p.lw(reg::T2, reg::T0, 40);
    p.li32(reg::T3, pkt_call);
    p.sw(reg::T1, reg::T3, 52);
    p.li32(reg::T4, sdd_call);
    p.sw(reg::T2, reg::T4, 4);

    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0);
    for (i, chunk) in b"cdrom0:\\GAME.IRX;1\0\0".chunks(4).enumerate() {
        let w = u32::from_le_bytes(chunk.try_into().unwrap());
        p.li32(reg::T1, w);
        p.sw(reg::T1, reg::T0, (8 + i * 4) as i16);
    }
    p.li32(reg::T0, pkt_call);
    p.sw(reg::ZERO, reg::T0, 32); // fno = 0
    p.addiu(reg::T1, reg::ZERO, 512);
    p.sw(reg::T1, reg::T0, 36);
    p.addiu(reg::T1, reg::ZERO, 16);
    p.sw(reg::T1, reg::T0, 44);
    p.li32(reg::T2, sdd_call);
    p.addiu(reg::T1, reg::ZERO, 512);
    p.sw(reg::T1, reg::T2, 8);
    emit_ee_sif_tx(&mut p, sdd_call, 2, true);

    // 2. Wait for at least one VBlankStart edge (`INTC_STAT` bit 2) plus a brief
    //    delay so the IOP `VBLANK` poll hook runs the registered IRX callback.
    p.li32(reg::T0, 0xB000_F000); // INTC_STAT
    p.addiu(reg::T1, reg::ZERO, 1 << 2);
    p.sw(reg::T1, reg::T0, 0); // clear stale VBlankStart
    let wait_vb = p.here();
    p.lw(reg::T2, reg::T0, 0);
    p.and(reg::T2, reg::T2, reg::T1);
    p.beq(reg::T2, reg::ZERO, wait_vb);
    p.nop();
    // Give IOP a few slices to poll VBlankStart in idle_loop.
    p.li32(reg::T3, 8000);
    let spin_vb = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, spin_vb);
    p.nop();

    // 3. Bind custom SID `0x9000_0200` registered by `\GAME.IRX;1`'s IOP RPC thread.
    p.li32(reg::T0, pkt_bind);
    p.li32(reg::T1, 0x9000_0200);
    p.sw(reg::T1, reg::T0, 32);
    emit_ee_sif_tx(&mut p, sdd_bind, 1, true);
    p.li32(reg::T0, ee_rx_rend);
    p.lw(reg::T1, reg::T0, 36);
    p.lw(reg::T2, reg::T0, 40);
    p.li32(reg::T3, pkt_call);
    p.sw(reg::T1, reg::T3, 52);
    p.li32(reg::T4, sdd_call);
    p.sw(reg::T2, reg::T4, 4);

    // 4. Call custom SID `0x9000_0200` `fno = 0x42` with `[0x1234_5678, 5]`.
    p.li32(reg::T0, payload_buf);
    p.li32(reg::T1, 0x1234_5678);
    p.sw(reg::T1, reg::T0, 0);
    p.addiu(reg::T1, reg::ZERO, 5);
    p.sw(reg::T1, reg::T0, 4);

    p.li32(reg::T0, pkt_call);
    p.addiu(reg::T1, reg::ZERO, 0x42);
    p.sw(reg::T1, reg::T0, 32); // rpc_number = 0x42
    p.addiu(reg::T1, reg::ZERO, 16);
    p.sw(reg::T1, reg::T0, 36); // send_size = 16
    p.sw(reg::T1, reg::T0, 44); // recv_size = 16
    p.li32(reg::T2, sdd_call);
    p.sw(reg::T1, reg::T2, 8);
    emit_ee_sif_tx(&mut p, sdd_call, 2, true);

    p.jr(reg::RA);
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("bios boot");
    assert!(m.now < 4_900_000, "ps2-bios boot exceeded 1-frame budget: {} cycles", m.now);

    let iop_recv = m.read32(0x1000_F210, m.now).0;
    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    wr(&mut m.bus.ram, pkt_init, &encode_init_pkt(0, ee_rx_rend));
    wr(
        &mut m.bus.ram,
        pkt_bind,
        &SifRpcBindPkt { rec_id: 1, pkt_addr: pkt_bind, rpc_id: 1, client: 0x0018_0000, sid: 0 }
            .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        pkt_call,
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: pkt_call,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 16,
            receive: ee_rx_reply,
            recv_size: 16,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_init,
        &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_bind,
        &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call,
        &SifDmaTransfer { src: payload_buf, dest: 0, size: 16, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call + 16,
        &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
    );

    let run = m.run_until_pc(exit_pc, 60, Some(300_000_000));
    if run.stop != StopReason::ReachedPc {
        let mut tty = Vec::new();
        let mut cursor = 0u32;
        let _ = m.drain_iop_tty_into(IopTtyRing::BIOS_DEFAULT, &mut cursor, &mut tty);
        let rd_iop = |a: u32| {
            u32::from_le_bytes([
                m.iop.ram[a as usize],
                m.iop.ram[a as usize + 1],
                m.iop.ram[a as usize + 2],
                m.iop.ram[a as usize + 3],
            ])
        };
        let rd_ee = |a: u32| {
            u32::from_le_bytes([
                m.bus.ram[a as usize],
                m.bus.ram[a as usize + 1],
                m.bus.ram[a as usize + 2],
                m.bus.ram[a as usize + 3],
            ])
        };
        panic!(
            "custom game IRX RPC round-trip stalled at EE 0x{:08X} (IOP 0x{:08X}, cur_tid={}, rpc_head=0x{:08X}, rend_cid=0x{:08X}, rend_trig=0x{:08X}, rend_srv=0x{:08X}, tty={:?})",
            run.pc,
            m.iop.cpu.pc,
            rd_iop(0x0C0C),
            rd_iop(0x0460),
            rd_ee(ee_rx_rend + 8),
            rd_ee(ee_rx_rend + 32),
            rd_ee(ee_rx_rend + 36),
            String::from_utf8_lossy(&tty),
        );
    }

    // Verify `REND` echoed `SIF_CMD_RPC_CALL` and valid server pointer.
    let rend_bytes: [u8; 48] =
        m.bus.ram[ee_rx_rend as usize..ee_rx_rend as usize + 48].try_into().unwrap();
    let rend = SifRpcRendPkt::from_bytes(&rend_bytes);
    assert_eq!(rend.header.cid, SIF_CMD_RPC_END);
    assert_eq!(rend.trigger_cid, SIF_CMD_RPC_CALL);
    assert_ne!(rend.server, 0);

    // Verify exact computed reply words from `\GAME.IRX;1`'s threaded RPC server.
    let rd32 = |addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([m.bus.ram[a], m.bus.ram[a + 1], m.bus.ram[a + 2], m.bus.ram[a + 3]])
    };
    assert_eq!(rd32(ee_rx_reply), 0x42, "custom SID 0x90000200 echoed fno");
    assert_eq!(rd32(ee_rx_reply + 4), 0x1234_5678 ^ 0xA5A5_5A5A, "custom RPC xor payload");
    assert_eq!(rd32(ee_rx_reply + 8), 105, "custom RPC add payload");
    let flags = rd32(ee_rx_reply + 12);
    let vblank_count = flags >> 16;
    let sema_ok = (flags >> 8) & 0xFF;
    let sprintf_len = flags & 0xFF;
    assert_eq!(sprintf_len, 8, "sysclib::sprintf(\"S:%04x:%d\", 0xbeef, 7) length == 8");
    assert_eq!(sema_ok, 1, "thsemap CreateSema/PollSema/SignalSema/WaitSema passed");
    assert!(vblank_count >= 1, "vblank RegisterVblankHandler fired at least once");

    // Verify `stdio::printf` landed in the host-observable IOP TTY ring!
    let mut tty = Vec::new();
    let mut cursor = 0u32;
    let _ = m.drain_iop_tty_into(IopTtyRing::BIOS_DEFAULT, &mut cursor, &mut tty);
    let tty_str = String::from_utf8_lossy(&tty);
    assert!(
        tty_str.contains("IRX:S:beef:7\n"),
        "expected STDIO printf output in IOP TTY ring, got {tty_str:?}"
    );

    let _ = std::fs::remove_file(iso_path);
}

fn read_cstr_ee(ram: &[u8], addr: u32) -> String {
    let start = (addr & 0x01FF_FFFF) as usize;
    let end = ram[start..].iter().position(|&b| b == 0).unwrap_or(0);
    String::from_utf8_lossy(&ram[start..start + end]).into_owned()
}

fn emit_copy_cstr(p: &mut Assembler, src_reg: u8, dst_addr: u32) {
    p.mov(reg::T0, src_reg);
    p.li32(reg::T1, dst_addr);
    let done = p.new_label();
    let lp = p.here();
    p.lbu(reg::T2, reg::T0, 0);
    p.sb(reg::T2, reg::T1, 0);
    p.beq(reg::T2, reg::ZERO, done);
    p.nop();
    p.addiu(reg::T0, reg::T0, 1);
    p.addiu(reg::T1, reg::T1, 1);
    p.beq(reg::ZERO, reg::ZERO, lp);
    p.nop();
    p.bind(done);
}

#[test]
fn ps2_bios_cold_boot_osdsys_launches_disc_boot2_elf_end_to_end() {
    let entry = 0x0010_0000u32;
    let out_base = 0x0024_0000u32;
    let argv0_copy = 0x0024_0100u32;

    let mut p = Assembler::new(entry);
    // Record entry args (`$a0 = argc`, `$a1 = argv`), `argv[0]`, and `argv[1]` (NULL).
    p.li32(reg::T8, out_base);
    p.sw(reg::A0, reg::T8, 0); // out[0] = argc
    p.sw(reg::A1, reg::T8, 4); // out[1] = argv
    p.lw(reg::S0, reg::A1, 0); // argv[0]
    p.lw(reg::S1, reg::A1, 4); // argv[1]
    p.sw(reg::S0, reg::T8, 8); // out[2] = argv[0] ptr
    p.sw(reg::S1, reg::T8, 12); // out[3] = argv[1] ptr (0)
    emit_copy_cstr(&mut p, reg::S0, argv0_copy);

    // Emit "OSDSYS-OK\n" to EE KPUTCHAR (`0x1000_F180`).
    p.li32(reg::T0, 0x1000_F180);
    for &b in b"OSDSYS-OK\n" {
        p.addiu(reg::T1, reg::ZERO, i16::from(b));
        p.sb(reg::T1, reg::T0, 0);
    }

    // Write marker word and exit cleanly via SYSCALL 04h (`Exit`).
    p.li32(reg::T8, out_base);
    p.li32(reg::T0, 0x05D5_B007);
    p.sw(reg::T0, reg::T8, 16); // out[4] = marker
    p.addiu(reg::V1, reg::ZERO, 0x04);
    p.syscall();
    p.nop();

    let boot_elf = wrap_ee_elf_with_bss(entry, &p.finish(), 64);
    let system_cnf = b"BOOT2 = cdrom0:\\SLUS_999.99;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
    let (iso_bytes, _) =
        build_synthetic_iso(&[("SYSTEM.CNF;1", system_cnf), ("SLUS_999.99;1", &boot_elf)]);
    let (iso_path, disc) = open_temp_iso("osdsys-cold-boot", &iso_bytes);

    let mut m = Machine::new(PowerOn::default(), false);
    m.attach_disc(disc);
    let exit_pc = m.boot_bios(PowerOn::default());
    assert_eq!(m.ee.pc, ps2_bios::RESET_VECTOR);

    // Allow enough frames for real 333ms CDVD spinup + PVD + SYSTEM.CNF + ELF read.
    let run = m.run_until_pc(exit_pc, 180, Some(900_000_000));
    assert_eq!(
        run.stop,
        StopReason::ReachedPc,
        "cold-boot OSDSYS disc launch stalled at EE 0x{:08X} (IOP 0x{:08X})",
        run.pc,
        m.iop.cpu.pc,
    );

    let rd32 = |addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([m.bus.ram[a], m.bus.ram[a + 1], m.bus.ram[a + 2], m.bus.ram[a + 3]])
    };
    assert_eq!(rd32(out_base + 16), 0x05D5_B007, "BOOT2 ELF executed and wrote marker");
    assert_eq!(rd32(out_base), 1, "argc == 1");
    assert!(rd32(out_base + 4) >= 0x01FF_E000, "argv staged in top user RAM");
    assert_eq!(rd32(out_base + 12), 0, "argv[1] == NULL");
    assert_eq!(
        read_cstr_ee(&m.bus.ram, argv0_copy),
        "cdrom0:\\SLUS_999.99;1",
        "argv[0] matches SYSTEM.CNF BOOT2 path"
    );
    assert_eq!(m.kputchar_output(), b"OSDSYS-OK\n", "BOOT2 ELF wrote KPUTCHAR");

    let _ = std::fs::remove_file(iso_path);
}

#[test]
fn ps2_bios_syscall_06h_loadexecps2_resets_kernel_and_passes_argv() {
    // Stage 2 ELF (`NEXT.ELF;1`): verifies argc == 2, both argv strings, fresh
    // main tid == 1, old tid 2 and old semaphore 0 cleared, and BSS zeroed.
    let next_entry = 0x0012_0000u32;
    let out_base = 0x0026_0000u32;
    let arg0_copy = 0x0026_0100u32;
    let arg1_copy = 0x0026_0200u32;

    let mut p2 = Assembler::new(next_entry);
    p2.li32(reg::T8, out_base);
    p2.sw(reg::A0, reg::T8, 0); // out[0] = argc
    p2.sw(reg::A1, reg::T8, 4); // out[1] = argv
    p2.lw(reg::S0, reg::A1, 0); // argv[0]
    p2.lw(reg::S1, reg::A1, 4); // argv[1]
    p2.lw(reg::S2, reg::A1, 8); // argv[2] (NULL)
    p2.sw(reg::S2, reg::T8, 8); // out[2] = argv[2]
    emit_copy_cstr(&mut p2, reg::S0, arg0_copy);
    emit_copy_cstr(&mut p2, reg::S1, arg1_copy);

    // GetThreadId (2Fh) -> must be 1.
    p2.addiu(reg::V1, reg::ZERO, 0x2F);
    p2.syscall();
    p2.li32(reg::T8, out_base);
    p2.sw(reg::V0, reg::T8, 12); // out[3] = tid (1)

    // ReferThreadStatus (30h) on old cleared helper tid=2 -> must return 0
    // (valid in-range deleted/free TCB slot). Also check out-of-range tid=256 -> -1.
    p2.addiu(reg::A0, reg::ZERO, 2);
    p2.li32(reg::A1, out_base + 0x80);
    p2.addiu(reg::V1, reg::ZERO, 0x30);
    p2.syscall();
    p2.li32(reg::T8, out_base);
    p2.sw(reg::V0, reg::T8, 16); // out[4] = ReferThreadStatus(2) (== 0)
    p2.addiu(reg::A0, reg::ZERO, 256);
    p2.mov(reg::A1, reg::ZERO);
    p2.addiu(reg::V1, reg::ZERO, 0x30);
    p2.syscall();
    p2.li32(reg::T8, out_base);
    p2.sw(reg::V0, reg::T8, 32); // out[8] = ReferThreadStatus(256, NULL) (== -1)

    // PollSema (45h) on old semaphore sid=0 -> must fail (-1).
    p2.mov(reg::A0, reg::ZERO);
    p2.addiu(reg::V1, reg::ZERO, 0x45);
    p2.syscall();
    p2.li32(reg::T8, out_base);
    p2.sw(reg::V0, reg::T8, 20); // out[5] = PollSema(0) (-1)

    // CreateSema (40h) -> must allocate fresh sid=0.
    p2.li32(reg::T0, out_base + 0x40);
    p2.sw(reg::ZERO, reg::T0, 0); // count = 0
    p2.addiu(reg::T1, reg::ZERO, 1);
    p2.sw(reg::T1, reg::T0, 4); // max_count = 1
    p2.sw(reg::ZERO, reg::T0, 8); // init_count = 0
    p2.mov(reg::A0, reg::T0);
    p2.addiu(reg::V1, reg::ZERO, 0x40);
    p2.syscall();
    p2.li32(reg::T8, out_base);
    p2.sw(reg::V0, reg::T8, 24); // out[6] = fresh sid (0)

    // Marker + clean SYSCALL 04h exit.
    p2.li32(reg::T0, 0xC4A1_0002);
    p2.sw(reg::T0, reg::T8, 28); // out[7] = marker
    p2.addiu(reg::V1, reg::ZERO, 0x04);
    p2.syscall();
    p2.nop();

    let next_code = p2.finish();
    let bss_addr = next_entry + next_code.len() as u32;
    let next_elf = wrap_ee_elf_with_bss(next_entry, &next_code, 32);

    let (iso_bytes, _) = build_synthetic_iso(&[("NEXT.ELF;1", &next_elf)]);
    let (iso_path, disc) = open_temp_iso("loadexecps2-chain", &iso_bytes);

    // Stage 1 ELF: creates a helper thread (tid=2) + semaphore (sid=0), dirties
    // `NEXT.ELF`'s future BSS region, then calls SYSCALL 06h(`"cdrom0:\\NEXT.ELF;1"`, 2, argv).
    let entry1 = 0x0010_0000u32;
    let param_base = 0x0025_0000u32;
    let path_addr = 0x0025_0100u32;
    let arg1_addr = 0x0025_0180u32;
    let argv_addr = 0x0025_0200u32;

    let mut p1 = Assembler::new(entry1);
    let helper_fn = p1.new_label();
    let after_helper = p1.new_label();

    p1.beq(reg::ZERO, reg::ZERO, after_helper);
    p1.nop();
    p1.bind(helper_fn);
    let helper_addr = entry1 + p1.byte_len() as u32;
    p1.addiu(reg::V1, reg::ZERO, 0x23); // ExitThread
    p1.syscall();
    p1.nop();

    p1.bind(after_helper);
    // Dirty the target BSS word so we confirm LoadExecPS2 zeroes `p_memsz - p_filesz`.
    p1.li32(reg::T0, bss_addr);
    p1.li32(reg::T1, 0xDEAD_BEEF);
    p1.sw(reg::T1, reg::T0, 0);

    // CreateThread (20h) -> creates tid=2.
    p1.li32(reg::T0, param_base);
    p1.sw(reg::ZERO, reg::T0, 0); // status
    p1.li32(reg::T1, helper_addr);
    p1.sw(reg::T1, reg::T0, 4); // func
    p1.li32(reg::T1, 0x0025_8000);
    p1.sw(reg::T1, reg::T0, 8); // stack
    p1.addiu(reg::T1, reg::ZERO, 0x1000);
    p1.sw(reg::T1, reg::T0, 12); // stack_size
    p1.sw(reg::ZERO, reg::T0, 16); // gp
    p1.addiu(reg::T1, reg::ZERO, 32);
    p1.sw(reg::T1, reg::T0, 20); // init_priority
    p1.mov(reg::A0, reg::T0);
    p1.addiu(reg::V1, reg::ZERO, 0x20);
    p1.syscall();

    // CreateSema (40h) with init_count = 1 -> creates sid=0 (pollable before LoadExecPS2).
    p1.li32(reg::T0, param_base + 0x40);
    p1.addiu(reg::T1, reg::ZERO, 1);
    p1.sw(reg::T1, reg::T0, 0); // count = 1
    p1.sw(reg::T1, reg::T0, 4); // max_count = 1
    p1.sw(reg::T1, reg::T0, 8); // init_count = 1
    p1.mov(reg::A0, reg::T0);
    p1.addiu(reg::V1, reg::ZERO, 0x40);
    p1.syscall();

    // Invoke SYSCALL 06h (`LoadExecPS2(path_addr, 2, argv_addr)`).
    p1.li32(reg::A0, path_addr);
    p1.addiu(reg::A1, reg::ZERO, 2);
    p1.li32(reg::A2, argv_addr);
    p1.addiu(reg::V1, reg::ZERO, 0x06);
    p1.syscall();
    p1.nop();

    let elf1 = wrap_ee_elf(entry1, &p1.finish());

    let mut m = Machine::new(PowerOn::default(), false);
    m.attach_disc(disc);
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf1, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("load elf1");

    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    wr(&mut m.bus.ram, path_addr, b"cdrom0:\\NEXT.ELF;1\0");
    wr(&mut m.bus.ram, arg1_addr, b"--stage=2\0");
    wr(&mut m.bus.ram, argv_addr, &path_addr.to_le_bytes());
    wr(&mut m.bus.ram, argv_addr + 4, &arg1_addr.to_le_bytes());
    wr(&mut m.bus.ram, argv_addr + 8, &0u32.to_le_bytes());

    let run = m.run_until_pc(exit_pc, 180, Some(900_000_000));
    assert_eq!(
        run.stop,
        StopReason::ReachedPc,
        "LoadExecPS2 chain-load stalled at EE 0x{:08X} (IOP 0x{:08X})",
        run.pc,
        m.iop.cpu.pc,
    );

    let rd32 = |addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([m.bus.ram[a], m.bus.ram[a + 1], m.bus.ram[a + 2], m.bus.ram[a + 3]])
    };
    assert_eq!(rd32(out_base + 28), 0xC4A1_0002, "NEXT.ELF executed");
    assert_eq!(rd32(out_base), 2, "NEXT.ELF received argc == 2");
    assert!(rd32(out_base + 4) >= 0x01FF_E000, "argv staged in top user RAM");
    assert_eq!(rd32(out_base + 8), 0, "argv[2] == NULL");
    assert_eq!(read_cstr_ee(&m.bus.ram, arg0_copy), "cdrom0:\\NEXT.ELF;1");
    assert_eq!(read_cstr_ee(&m.bus.ram, arg1_copy), "--stage=2");
    assert_eq!(rd32(out_base + 12), 1, "GetThreadId() == 1 after LoadExecPS2");
    assert_eq!(rd32(out_base + 16), 0, "old helper tid 2 cleared (status == 0)");
    assert_eq!(rd32(out_base + 32) as i32, -1, "out-of-range ReferThreadStatus(256) == -1");
    assert_eq!(rd32(out_base + 20) as i32, -1, "old semaphore 0 cleared");
    assert_eq!(rd32(out_base + 24), 0, "fresh CreateSema allocates sid 0");
    assert_eq!(rd32(bss_addr), 0, "PT_LOAD BSS region zeroed by LoadExecPS2");

    let _ = std::fs::remove_file(iso_path);
}

#[test]
fn ps2_bios_syscall_07h_execps2_resets_state_and_sets_registers() {
    let entry = 0x0010_0000u32;
    let out_base = 0x0027_0000u32;
    let custom_gp = 0x0018_8000u32;
    let custom_argc = 3u32;
    let custom_argv = 0x0027_1000u32;

    let mut p = Assembler::new(entry);
    let lbl_target = p.new_label();
    let lbl_after_target = p.new_label();

    p.beq(reg::ZERO, reg::ZERO, lbl_after_target);
    p.nop();

    // Target function entered via SYSCALL 07h (`ExecPS2`).
    p.bind(lbl_target);
    let target_addr = entry + p.byte_len() as u32;
    p.li32(reg::T0, out_base);
    p.sw(reg::A0, reg::T0, 0); // out[0] = argc
    p.sw(reg::A1, reg::T0, 4); // out[1] = argv
    p.sw(reg::GP, reg::T0, 8); // out[2] = gp
    p.sw(reg::SP, reg::T0, 12); // out[3] = sp
    p.sw(reg::RA, reg::T0, 16); // out[4] = ra (launcher_wait_addr)
    p.sw(reg::S0, reg::T0, 20); // out[5] = $s0 (must be 0)
    p.sw(reg::S7, reg::T0, 24); // out[6] = $s7 (must be 0)
    p.sw(reg::T5, reg::T0, 28); // out[7] = $t5 (must be 0)

    // Verify old semaphore 0 was cleared and GetThreadId() == 1.
    p.mov(reg::S1, reg::RA);
    p.addiu(reg::V1, reg::ZERO, 0x2F);
    p.syscall();
    p.li32(reg::T0, out_base);
    p.sw(reg::V0, reg::T0, 32); // out[8] = tid (1)

    p.mov(reg::A0, reg::ZERO);
    p.addiu(reg::V1, reg::ZERO, 0x45); // PollSema(0)
    p.syscall();
    p.li32(reg::T0, out_base);
    p.sw(reg::V0, reg::T0, 36); // out[9] = PollSema(0) (-1)

    p.li32(reg::T1, 0xE7EC_0007);
    p.sw(reg::T1, reg::T0, 40); // out[10] = marker
    // Return via `$ra` (`launcher_wait_addr`).
    p.jr(reg::S1);
    p.nop();

    p.bind(lbl_after_target);
    // Create a semaphore (sid=0, init_count=1) so we verify ExecPS2 clears it.
    p.li32(reg::T0, out_base + 0x80);
    p.addiu(reg::T1, reg::ZERO, 1);
    p.sw(reg::T1, reg::T0, 0);
    p.sw(reg::T1, reg::T0, 4);
    p.sw(reg::T1, reg::T0, 8);
    p.mov(reg::A0, reg::T0);
    p.addiu(reg::V1, reg::ZERO, 0x40);
    p.syscall();

    // Dirty user registers before calling ExecPS2.
    p.li32(reg::S0, 0x1111_2222);
    p.li32(reg::S7, 0x3333_4444);
    p.li32(reg::T5, 0x5555_6666);

    p.li32(reg::A0, target_addr);
    p.li32(reg::A1, custom_gp);
    p.addiu(reg::A2, reg::ZERO, custom_argc as i16);
    p.li32(reg::A3, custom_argv);
    p.addiu(reg::V1, reg::ZERO, 0x07);
    p.syscall();
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let mut m = Machine::new(PowerOn::default(), false);
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("load elf");

    let run = m.run_until_pc(exit_pc, 10, Some(50_000_000));
    assert_eq!(run.stop, StopReason::ReachedPc, "ExecPS2 target failed at 0x{:08X}", run.pc);

    let rd32 = |addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([m.bus.ram[a], m.bus.ram[a + 1], m.bus.ram[a + 2], m.bus.ram[a + 3]])
    };
    assert_eq!(rd32(out_base + 40), 0xE7EC_0007, "ExecPS2 target executed");
    assert_eq!(rd32(out_base), custom_argc, "$a0 == argc");
    assert_eq!(rd32(out_base + 4), custom_argv, "$a1 == argv");
    assert_eq!(rd32(out_base + 8), custom_gp, "$gp == custom_gp");
    assert_eq!(rd32(out_base + 12), 0x01FF_0000, "$sp == 0x01FF_0000");
    assert_eq!(rd32(out_base + 16), exit_pc, "$ra == launcher_wait_addr");
    assert_eq!(rd32(out_base + 20), 0, "$s0 zeroed");
    assert_eq!(rd32(out_base + 24), 0, "$s7 zeroed");
    assert_eq!(rd32(out_base + 28), 0, "$t5 zeroed");
    assert_eq!(rd32(out_base + 32), 1, "GetThreadId() == 1");
    assert_eq!(rd32(out_base + 36) as i32, -1, "old semaphore cleared by ExecPS2");
}

#[test]
fn ps2_bios_cold_boot_without_disc_reaches_launcher_within_one_frame() {
    let mut m = Machine::new(PowerOn::default(), false);
    let exit_pc = m.boot_bios(PowerOn::default());
    assert_eq!(m.ee.pc, ps2_bios::RESET_VECTOR);

    let run = m.run_until_pc(exit_pc, 1, Some(4_900_000));
    assert_eq!(
        run.stop,
        StopReason::ReachedPc,
        "no-disc cold boot failed to reach launcher_wait_addr 0x{exit_pc:08X} \
         (stopped at 0x{:08X}, cycles={})",
        run.pc,
        m.now,
    );
    assert!(m.now < 4_900_000, "no-disc cold boot exceeded 1 frame: {} EE cycles", m.now);
}

#[test]
fn ps2_bios_mcserv_formats_creates_writes_reads_and_deletes_on_8mb_memcard() {
    use ps2_bios::sif_rpc::{
        SID_LOADFILE, SID_MCSERV, SIF_CMD_INIT, SifCmdHeader, SifRpcBindPkt, SifRpcCallPkt,
    };
    use ps2_sio2::memcard::{CARD_BYTE_SIZE, MemcardState, Superblock};

    let entry = 0x0010_0000u32;
    let out_base = 0x0024_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0020_3000u32;
    let ee_end_param = 0x0020_5000u32;
    let ee_dir_buf = 0x0020_6000u32;
    let ee_read_buf = 0x0020_7000u32;
    let sdd_init = 0x0020_4000u32;
    let sdd_bind = 0x0020_4040u32;
    let sdd_call = 0x0020_4080u32;
    let pkt_init = 0x0020_0040u32;
    let pkt_bind = 0x0020_0080u32;
    let pkt_call = 0x0020_0100u32;
    let payload_buf = 0x0020_1000u32;

    let mut p = Assembler::new(entry);
    // Send SIF_CMD_INIT so IOP learns EE's `ee_rx_rend` buffer.
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);
    p.addiu(reg::T3, reg::ZERO, 2000);
    let spin_init = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, spin_init);
    p.nop();

    let emit_bind = |p: &mut Assembler, sid: u32| {
        p.li32(reg::T0, pkt_bind);
        p.li32(reg::T1, sid);
        p.sw(reg::T1, reg::T0, 32);
        emit_ee_sif_tx(p, sdd_bind, 1, true);
        p.li32(reg::T0, ee_rx_rend);
        p.lw(reg::T1, reg::T0, 36); // server
        p.lw(reg::T2, reg::T0, 40); // buff
        p.li32(reg::T3, pkt_call);
        p.sw(reg::T1, reg::T3, 52);
        p.li32(reg::T4, sdd_call);
        p.sw(reg::T2, reg::T4, 4);
    };

    let emit_call = |p: &mut Assembler, fno: u32, send_size: u32, recv_size: u32| {
        p.li32(reg::T0, pkt_call);
        p.li32(reg::T1, fno);
        p.sw(reg::T1, reg::T0, 32);
        p.li32(reg::T1, send_size);
        p.sw(reg::T1, reg::T0, 36);
        p.li32(reg::T1, recv_size);
        p.sw(reg::T1, reg::T0, 44);
        p.li32(reg::T2, sdd_call);
        p.li32(reg::T1, send_size);
        p.sw(reg::T1, reg::T2, 8);
        emit_ee_sif_tx(p, sdd_call, 2, true);
    };

    // Load `rom0:SIO2MAN`, `rom0:MCMAN`, `rom0:MCSERV` via LOADFILE, then bind MCSERV.
    emit_bind(&mut p, SID_LOADFILE);
    for path_bytes in [b"rom0:SIO2MAN\0\0\0\0" as &[u8], b"rom0:MCMAN\0\0", b"rom0:MCSERV\0"] {
        p.li32(reg::T0, payload_buf);
        for (i, chunk) in path_bytes.chunks(4).enumerate() {
            let w = u32::from_le_bytes(chunk.try_into().unwrap());
            p.li32(reg::T1, w);
            p.sw(reg::T1, reg::T0, (i * 4) as i16);
        }
        emit_call(&mut p, 0x00, 32, 16);
    }
    emit_bind(&mut p, SID_MCSERV);

    // 1. mcInit (0xFE) -> [0, 0x0220, 0x0220].
    emit_call(&mut p, 0xFE, 48, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.lw(reg::T2, reg::T0, 4);
    p.lw(reg::T3, reg::T0, 8);
    p.li32(reg::T8, out_base);
    p.sw(reg::T1, reg::T8, 0); // out[0] = init res
    p.sw(reg::T2, reg::T8, 4); // out[1] = mcserv_ver
    p.sw(reg::T3, reg::T8, 8); // out[2] = mcman_ver

    // 2. mcGetInfo (0x01) on unformatted card -> res=-2, type=2, format@144=0.
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 4); // port=0
    p.sw(reg::ZERO, reg::T0, 8); // slot=0
    p.li32(reg::T1, ee_end_param);
    p.sw(reg::T1, reg::T0, 28); // param=ee_end_param
    emit_call(&mut p, 0x01, 48, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T0, ee_end_param);
    p.lw(reg::T2, reg::T0, 0); // type
    p.lw(reg::T3, reg::T0, 144); // format@+0x90
    p.li32(reg::T8, out_base);
    p.sw(reg::T1, reg::T8, 12); // out[3] = unfmt res (-2)
    p.sw(reg::T2, reg::T8, 16); // out[4] = type (2)
    p.sw(reg::T3, reg::T8, 20); // out[5] = format (0)

    // 3. mcFormat (0x10) -> 0.
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 4);
    p.sw(reg::ZERO, reg::T0, 8);
    emit_call(&mut p, 0x10, 48, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T8, out_base);
    p.sw(reg::T1, reg::T8, 24); // out[6] = format res (0)

    // 4. mcGetInfo (0x01) after format -> free=8134, format@144=1.
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 4);
    p.sw(reg::ZERO, reg::T0, 8);
    p.li32(reg::T1, ee_end_param);
    p.sw(reg::T1, reg::T0, 28);
    emit_call(&mut p, 0x01, 48, 16);
    p.li32(reg::T0, ee_end_param);
    p.lw(reg::T1, reg::T0, 4); // free
    p.lw(reg::T2, reg::T0, 144); // format@+0x90
    p.li32(reg::T8, out_base);
    p.sw(reg::T1, reg::T8, 28); // out[7] = free (8134)
    p.sw(reg::T2, reg::T8, 32); // out[8] = format (1)

    // 5. mcOpen mkdir (0x02, flags=0x40, "/SAVE") -> 0.
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0); // port
    p.sw(reg::ZERO, reg::T0, 4); // slot
    p.addiu(reg::T1, reg::ZERO, 0x40);
    p.sw(reg::T1, reg::T0, 8); // flags = mkdir
    for (i, chunk) in b"/SAVE\0\0\0".chunks(4).enumerate() {
        p.li32(reg::T1, u32::from_le_bytes(chunk.try_into().unwrap()));
        p.sw(reg::T1, reg::T0, (20 + i * 4) as i16);
    }
    emit_call(&mut p, 0x02, 1044, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T8, out_base);
    p.sw(reg::T1, reg::T8, 36); // out[9] = mkdir res (0)

    // 6. mcOpen create file (0x02, flags=0x203, "/SAVE/data.bin") -> fd >= 0.
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0);
    p.sw(reg::ZERO, reg::T0, 4);
    p.addiu(reg::T1, reg::ZERO, 0x203);
    p.sw(reg::T1, reg::T0, 8);
    for (i, chunk) in b"/SAVE/data.bin\0\0".chunks(4).enumerate() {
        p.li32(reg::T1, u32::from_le_bytes(chunk.try_into().unwrap()));
        p.sw(reg::T1, reg::T0, (20 + i * 4) as i16);
    }
    emit_call(&mut p, 0x02, 1044, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::S4, reg::T0, 0); // fd
    p.li32(reg::T8, out_base);
    p.sw(reg::S4, reg::T8, 40); // out[10] = fd

    // 7. mcWrite (0x06): inline 16 bytes "EMUFORGE_PS2_MC!" (size=0, head=16, buf=0).
    p.li32(reg::T0, payload_buf);
    p.sw(reg::S4, reg::T0, 0); // fd
    p.sw(reg::ZERO, reg::T0, 12); // bulk_size = 0
    p.addiu(reg::T1, reg::ZERO, 16);
    p.sw(reg::T1, reg::T0, 20); // head_len = 16
    p.sw(reg::ZERO, reg::T0, 24); // ee_buf = 0
    for (i, chunk) in b"EMUFORGE_PS2_MC!".chunks(4).enumerate() {
        p.li32(reg::T1, u32::from_le_bytes(chunk.try_into().unwrap()));
        p.sw(reg::T1, reg::T0, (32 + i * 4) as i16);
    }
    emit_call(&mut p, 0x06, 48, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T8, out_base);
    p.sw(reg::T1, reg::T8, 44); // out[11] = bytes written (16)

    // 8. mcClose (0x03).
    p.li32(reg::T0, payload_buf);
    p.sw(reg::S4, reg::T0, 0);
    emit_call(&mut p, 0x03, 48, 16);

    // 9. mcGetDir (0x0D, "/SAVE/*", maxent=8, table=ee_dir_buf) -> 3 (".", "..", "data.bin").
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0);
    p.sw(reg::ZERO, reg::T0, 4);
    p.sw(reg::ZERO, reg::T0, 8);
    p.addiu(reg::T1, reg::ZERO, 8);
    p.sw(reg::T1, reg::T0, 12);
    p.li32(reg::T1, ee_dir_buf);
    p.sw(reg::T1, reg::T0, 16);
    for (i, chunk) in b"/SAVE/*\0".chunks(4).enumerate() {
        p.li32(reg::T1, u32::from_le_bytes(chunk.try_into().unwrap()));
        p.sw(reg::T1, reg::T0, (20 + i * 4) as i16);
    }
    emit_call(&mut p, 0x0D, 1044, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T8, out_base);
    p.sw(reg::T1, reg::T8, 48); // out[12] = getdir count (3)

    // 10. mcOpen read-only + mcRead (0x05) into ee_read_buf + mcClose.
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0);
    p.sw(reg::ZERO, reg::T0, 4);
    p.addiu(reg::T1, reg::ZERO, 1); // O_RDONLY
    p.sw(reg::T1, reg::T0, 8);
    for (i, chunk) in b"/SAVE/data.bin\0\0".chunks(4).enumerate() {
        p.li32(reg::T1, u32::from_le_bytes(chunk.try_into().unwrap()));
        p.sw(reg::T1, reg::T0, (20 + i * 4) as i16);
    }
    emit_call(&mut p, 0x02, 1044, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::S4, reg::T0, 0);

    p.li32(reg::T0, payload_buf);
    p.sw(reg::S4, reg::T0, 0); // fd
    p.addiu(reg::T1, reg::ZERO, 16);
    p.sw(reg::T1, reg::T0, 12); // size = 16
    p.li32(reg::T1, ee_read_buf);
    p.sw(reg::T1, reg::T0, 24); // ee_buf
    p.li32(reg::T1, ee_end_param);
    p.sw(reg::T1, reg::T0, 28); // ee_param
    emit_call(&mut p, 0x05, 48, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T8, out_base);
    p.sw(reg::T1, reg::T8, 52); // out[13] = bytes read (16)

    // 10b. mcSeek(0) + mcReadFixAlign (fno = 0x16, 64-byte aligned read) into ee_read_buf + 0x100:
    // 16 bytes < 64 B alignment lands in mcEndParam_t `src2` (`+80`) with `size2 == 16`, `dest2 == ee_read_buf + 0x100`.
    p.li32(reg::T0, payload_buf);
    p.sw(reg::S4, reg::T0, 0); // fd
    p.sw(reg::ZERO, reg::T0, 16); // offset = 0
    p.sw(reg::ZERO, reg::T0, 20); // SEEK_SET
    emit_call(&mut p, 0x04, 48, 16);

    p.li32(reg::T0, payload_buf);
    p.sw(reg::S4, reg::T0, 0); // fd
    p.addiu(reg::T1, reg::ZERO, 16);
    p.sw(reg::T1, reg::T0, 12); // size = 16
    p.li32(reg::T1, ee_read_buf + 0x100);
    p.sw(reg::T1, reg::T0, 24); // ee_buf (64-byte aligned, < 64 B total -> tail in src2)
    p.li32(reg::T1, ee_end_param);
    p.sw(reg::T1, reg::T0, 28); // ee_param
    emit_call(&mut p, 0x16, 48, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T8, out_base);
    p.sw(reg::T1, reg::T8, 60); // out[15] = bytes read via fno=0x16 (16)

    p.li32(reg::T0, payload_buf);
    p.sw(reg::S4, reg::T0, 0);
    emit_call(&mut p, 0x03, 48, 16);

    // 11. mcDelete (0x0F, "/SAVE/data.bin") -> 0.
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0);
    p.sw(reg::ZERO, reg::T0, 4);
    p.sw(reg::ZERO, reg::T0, 8);
    for (i, chunk) in b"/SAVE/data.bin\0\0".chunks(4).enumerate() {
        p.li32(reg::T1, u32::from_le_bytes(chunk.try_into().unwrap()));
        p.sw(reg::T1, reg::T0, (20 + i * 4) as i16);
    }
    emit_call(&mut p, 0x0F, 1044, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T8, out_base);
    p.sw(reg::T1, reg::T8, 56); // out[14] = delete res (0)

    // Done: Exit (04h).
    p.addiu(reg::V1, reg::ZERO, 0x04);
    p.syscall();
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let mut m = Machine::new(PowerOn::default(), false);
    m.sio2.memcards[0] = MemcardState::standard_8mb();
    m.sio2.memcard_data[0] = vec![0xFFu8; CARD_BYTE_SIZE];
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("load elf");

    // Stage SIF packets and SifDmaTransfer descriptors in EE RAM.
    let iop_smcom = 0x0000_3000u32;
    let init_pkt = SifCmdHeader { psize: 24, dsize: 0, dest: 0, cid: SIF_CMD_INIT, opt: 0 };
    let mut init_bytes = [0u8; 32];
    init_bytes[0..16].copy_from_slice(&init_pkt.to_bytes());
    init_bytes[16..20].copy_from_slice(&ee_rx_rend.to_le_bytes());
    m.bus.ram[pkt_init as usize..pkt_init as usize + 32].copy_from_slice(&init_bytes);

    let bind_pkt = SifRpcBindPkt {
        rec_id: 0,
        pkt_addr: ee_rx_rend,
        rpc_id: 1,
        client: 0x0021_8000,
        sid: SID_MCSERV,
    };
    m.bus.ram[pkt_bind as usize..pkt_bind as usize + 48].copy_from_slice(&bind_pkt.to_bytes());

    let call_pkt = SifRpcCallPkt {
        rec_id: 0,
        pkt_addr: ee_rx_rend,
        rpc_id: 2,
        client: 0x0021_8000,
        rpc_number: 0,
        send_size: 48,
        receive: ee_rx_reply,
        recv_size: 16,
        rmode: 1,
        server: 0,
    };
    m.bus.ram[pkt_call as usize..pkt_call as usize + 64].copy_from_slice(&call_pkt.to_bytes());

    let write_sdd = |ram: &mut [u8], addr: u32, src: u32, dst: u32, size: u32, attr: u32| {
        let a = addr as usize;
        ram[a..a + 4].copy_from_slice(&src.to_le_bytes());
        ram[a + 4..a + 8].copy_from_slice(&dst.to_le_bytes());
        ram[a + 8..a + 12].copy_from_slice(&size.to_le_bytes());
        ram[a + 12..a + 16].copy_from_slice(&attr.to_le_bytes());
    };
    write_sdd(&mut m.bus.ram, sdd_init, pkt_init, iop_smcom, 32, 0);
    write_sdd(&mut m.bus.ram, sdd_bind, pkt_bind, iop_smcom, 48, 0);
    write_sdd(&mut m.bus.ram, sdd_call, payload_buf, 0, 48, 0);
    write_sdd(&mut m.bus.ram, sdd_call + 16, pkt_call, iop_smcom, 64, 0);

    let run = m.run_until_pc(exit_pc, 60, Some(300_000_000));
    assert_eq!(
        run.stop,
        StopReason::ReachedPc,
        "MCSERV test stalled at EE 0x{:08X} (IOP 0x{:08X})",
        run.pc,
        m.iop.cpu.pc,
    );

    let rd32 = |addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([m.bus.ram[a], m.bus.ram[a + 1], m.bus.ram[a + 2], m.bus.ram[a + 3]])
    };
    assert_eq!(rd32(out_base), 0, "mcInit result == 0");
    assert_eq!(rd32(out_base + 4), 0x0220, "mcserv version == 0x0220");
    assert_eq!(rd32(out_base + 8), 0x0220, "mcman version == 0x0220");
    assert_eq!(rd32(out_base + 12) as i32, -2, "unformatted mcGetInfo == -2");
    assert_eq!(rd32(out_base + 16), 2, "PS2 memcard type == 2");
    assert_eq!(rd32(out_base + 20), 0, "unformatted format@+0x90 == 0");
    assert_eq!(rd32(out_base + 24), 0, "mcFormat == 0");
    assert_eq!(rd32(out_base + 28), 8134, "free clusters after format == 8134");
    assert_eq!(rd32(out_base + 32), 1, "formatted format@+0x90 == 1");
    assert_eq!(rd32(out_base + 36), 0, "mkdir /SAVE == 0");
    assert!(rd32(out_base + 40) as i32 >= 0, "create file fd >= 0");
    assert_eq!(rd32(out_base + 44), 16, "mcWrite wrote 16 bytes");
    assert_eq!(rd32(out_base + 48), 3, "mcGetDir found ., .., data.bin");
    assert_eq!(rd32(out_base + 52), 16, "mcRead read 16 bytes");
    assert_eq!(
        &m.bus.ram[ee_read_buf as usize..ee_read_buf as usize + 16],
        b"EMUFORGE_PS2_MC!",
        "mcRead payload matches written bytes"
    );
    assert_eq!(rd32(out_base + 60), 16, "mcReadFixAlign (fno=0x16) read 16 bytes");
    assert_eq!(rd32(ee_end_param + 4), 16, "mcReadFixAlign size2 == 16");
    assert_eq!(rd32(ee_end_param + 12), ee_read_buf + 0x100, "mcReadFixAlign dest2");
    assert_eq!(
        &m.bus.ram[(ee_end_param + 80) as usize..(ee_end_param + 96) as usize],
        b"EMUFORGE_PS2_MC!",
        "mcReadFixAlign src2 payload matches written bytes"
    );
    assert_eq!(rd32(out_base + 56), 0, "mcDelete == 0");

    // Verify genuine Sony 8 MB MCFS superblock (`card_flags = 0x2B` + inverted Hamming ECC)
    // on raw flash storage page 0.
    let page0: &[u8; 512] = m.sio2.memcard_data[0][..512].try_into().unwrap();
    let sb = Superblock::parse(page0).expect("valid formatted Sony MCFS superblock");
    assert_eq!(sb.page_size, 512);
    assert_eq!(sb.total_clusters, 8192);
    assert_eq!(sb.alloc_offset, 41);
    assert_eq!(sb.alloc_end, 8135);
    assert_eq!(sb.card_flags, ps2_sio2::memcard::DEFAULT_CARD_FLAGS);
    assert_eq!(
        &m.sio2.memcard_data[0][512..528],
        &ps2_sio2::memcard::compute_page_ecc(page0),
        "McWritePage writes valid inverted Hamming ECC into the 16-byte spare area"
    );
}

#[test]
fn ee_sif_set_dma_queues_back_to_back_transfers_without_dropping() {
    let entry = 0x0010_0000u32;
    let out_base = 0x0020_0000u32;
    let sdd1 = 0x0021_0000u32;
    let sdd2 = 0x0021_0020u32;
    let sdd3 = 0x0021_0040u32;
    let src1 = 0x0022_0000u32; // 16 KB transfer so D6 stays active while sdd2/sdd3 queue
    let src2 = 0x0023_0000u32;
    let src3 = 0x0023_1000u32;
    let iop_dst1 = 0x0018_0000u32;
    let iop_dst2 = 0x0018_5000u32;
    let iop_dst3 = 0x0018_6000u32;

    let mut p = Assembler::new(entry);
    // Queue three SIF1 transfers back-to-back without waiting between them.
    p.li32(reg::A0, sdd1);
    p.addiu(reg::A1, reg::ZERO, 1);
    p.addiu(reg::V1, reg::ZERO, 0x77);
    p.syscall();
    p.mov(reg::S0, reg::V0);

    p.li32(reg::A0, sdd2);
    p.addiu(reg::A1, reg::ZERO, 1);
    p.addiu(reg::V1, reg::ZERO, 0x77);
    p.syscall();
    p.mov(reg::S1, reg::V0);

    p.li32(reg::A0, sdd3);
    p.addiu(reg::A1, reg::ZERO, 1);
    p.addiu(reg::V1, reg::ZERO, 0x77);
    p.syscall();
    p.mov(reg::S2, reg::V0);

    // Record IDs and immediate SifDmaStat(id3) while queued.
    p.li32(reg::T0, out_base);
    p.sw(reg::S0, reg::T0, 0);
    p.sw(reg::S1, reg::T0, 4);
    p.sw(reg::S2, reg::T0, 8);
    p.mov(reg::A0, reg::S2);
    p.addiu(reg::V1, reg::ZERO, 0x76);
    p.syscall();
    p.sw(reg::V0, reg::T0, 12);

    // Wait for id3 to complete via INT1 + SifDmaStat.
    let wait_done = p.here();
    p.mov(reg::A0, reg::S2);
    p.addiu(reg::V1, reg::ZERO, 0x76);
    p.syscall();
    p.bgez(reg::V0, wait_done);
    p.nop();

    let exit_pc = p.current_addr();
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let mut m = Machine::new(PowerOn::default(), false);
    let _ = m.load_elf_with_bios(&elf, PowerOn::default(), 0x01FF_0000).expect("load ELF");

    for i in 0..4096u32 {
        let a = (src1 + i * 4) as usize;
        m.bus.ram[a..a + 4].copy_from_slice(&(0x1100_0000 + i).to_le_bytes());
    }
    for i in 0..64u32 {
        let a = (src2 + i * 4) as usize;
        m.bus.ram[a..a + 4].copy_from_slice(&(0x2200_0000 + i).to_le_bytes());
        let b = (src3 + i * 4) as usize;
        m.bus.ram[b..b + 4].copy_from_slice(&(0x3300_0000 + i).to_le_bytes());
    }
    let write_sdd = |ram: &mut [u8], addr: u32, src: u32, dst: u32, size: u32| {
        let a = addr as usize;
        ram[a..a + 4].copy_from_slice(&src.to_le_bytes());
        ram[a + 4..a + 8].copy_from_slice(&dst.to_le_bytes());
        ram[a + 8..a + 12].copy_from_slice(&size.to_le_bytes());
        ram[a + 12..a + 16].copy_from_slice(&0u32.to_le_bytes());
    };
    write_sdd(&mut m.bus.ram, sdd1, src1, iop_dst1, 16384);
    write_sdd(&mut m.bus.ram, sdd2, src2, iop_dst2, 256);
    write_sdd(&mut m.bus.ram, sdd3, src3, iop_dst3, 256);

    let run = m.run_until_pc(exit_pc, 20, Some(50_000_000));
    assert_eq!(run.stop, StopReason::ReachedPc, "SIF1 ring test stalled at 0x{:08X}", run.pc);
    // Allow IOP DMA ch 10 to finish draining the tail words from the SIF1 FIFO.
    m.run_frame();

    let rd_ee = |addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes(m.bus.ram[a..a + 4].try_into().unwrap())
    };
    let rd_iop = |addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes(m.iop.ram[a..a + 4].try_into().unwrap())
    };
    let id1 = rd_ee(out_base) as i32;
    let id2 = rd_ee(out_base + 4) as i32;
    let id3 = rd_ee(out_base + 8) as i32;
    let stat3_initial = rd_ee(out_base + 12) as i32;
    assert!(id1 > 0 && id2 > id1 && id3 > id2, "non-zero increasing IDs: {id1}, {id2}, {id3}");
    assert!(stat3_initial >= 0, "id3 should be queued/active immediately: {stat3_initial}");

    assert_eq!(rd_iop(iop_dst1), 0x1100_0000);
    assert_eq!(rd_iop(iop_dst1 + 16380), 0x1100_0FFF);
    assert_eq!(rd_iop(iop_dst2), 0x2200_0000);
    assert_eq!(rd_iop(iop_dst2 + 252), 0x2200_003F);
    assert_eq!(rd_iop(iop_dst3), 0x3300_0000);
    assert_eq!(rd_iop(iop_dst3 + 252), 0x3300_003F);
}

/// The recompiler copies a thread's frame fast only where it finds this very loop.
#[test]
fn the_kernel_has_the_copy_that_the_recompiler_knows() {
    let kernel = ps2_bios::build().ee_kernel.image;
    let copy: Vec<u8> = ps2_ee_jit::FRAME_COPY.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(kernel.windows(copy.len()).filter(|w| *w == copy).count(), 1);
}

#[test]
fn ps2_bios_carryover_ioman_dmacman_cdvdman_secrman_and_thbase2a_end_to_end() {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();

    let dmacman = b.emit_import_table(EXPORT_NAME_DMACMAN, 0x0101, &[0x21]);
    let imp_set_prio = dmacman[0];

    let ioman = b.emit_import_table(EXPORT_NAME_IOMAN, 0x0101, &[0x14, 0x15]);
    let imp_add_drv = ioman[0];
    let imp_del_drv = ioman[1];

    let cdvdman = b.emit_import_table(
        EXPORT_NAME_CDVDMAN,
        0x0101,
        &[0x1E, 0x1F, 0x20, 0x21, 0x22, 0x23, 0x24, 0x26],
    );
    let imp_cd_1e = cdvdman[0];
    let imp_cd_1f = cdvdman[1];
    let imp_cd_20 = cdvdman[2];
    let imp_cd_21 = cdvdman[3];
    let imp_cd_22 = cdvdman[4];
    let imp_cd_23 = cdvdman[5];
    let imp_cd_24 = cdvdman[6];
    let imp_cd_26 = cdvdman[7];

    let secrman = b.emit_import_table(EXPORT_NAME_SECRMAN, 0x0103, &[0x02]);
    let imp_secr_02 = secrman[0];

    let thbase = b.emit_import_table(EXPORT_NAME_THBASE, 0x0102, &[0x2A]);
    let imp_thbase_2a = thbase[0];

    let timrman = b.emit_import_table(EXPORT_NAME_TIMRMAN, 0x0101, &[0x04, 0x06, 0x08]);
    let imp_alloc_tmr = timrman[0];
    let imp_free_tmr = timrman[1];
    let imp_get_tmr_stat = timrman[2];

    let str_test = b.asm.here();
    b.asm.emit_bytes_padded(b"tst0\0");
    let dev_test = b.asm.here();
    b.word_reloc(str_test);
    b.asm.emit(0x10);
    b.asm.emit(1);
    b.word_reloc(str_test);
    b.asm.emit(0xCAFE_BABE);

    let dev_null_name = b.asm.here();
    b.asm.emit(0);
    b.asm.emit(0x10);
    b.asm.emit(1);
    b.asm.emit(0);
    b.asm.emit(0);

    let out_addr = 0x001E_3000u32;
    let res_cell = 0x001E_3080u32;

    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::RA, reg::SP, 24);
    b.asm.li32(reg::S0, out_addr);
    b.asm.li32(reg::S1, res_cell);

    // 1. DMACMAN 21h on ch 4 (DPCR) and ch 7 (DPCR2), then capture readbacks.
    b.asm.addiu(reg::A0, reg::ZERO, 4);
    b.asm.addiu(reg::A1, reg::ZERO, 5);
    b.jal_reloc(imp_set_prio);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 7);
    b.asm.addiu(reg::A1, reg::ZERO, 3);
    b.jal_reloc(imp_set_prio);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_DMA_DPCR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T0, IOP_DMA_DPCR2);
    b.asm.sw(reg::T1, reg::S0, 0x48);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.sw(reg::T1, reg::S0, 0x4C);

    // 2. IOMAN AddDrv(NULL) -> -1, AddDrv(null_name) -> -1, AddDrv(&dev_test) -> 0,
    //    DelDrv("tst0") -> 0, DelDrv("tst0") -> -1.
    b.asm.mov(reg::A0, reg::ZERO);
    b.jal_reloc(imp_add_drv);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x00);

    b.la_reloc(reg::A0, dev_null_name);
    b.jal_reloc(imp_add_drv);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x04);

    b.la_reloc(reg::A0, dev_test);
    b.jal_reloc(imp_add_drv);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x08);

    b.la_reloc(reg::A0, str_test);
    b.jal_reloc(imp_del_drv);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x0C);

    b.la_reloc(reg::A0, str_test);
    b.jal_reloc(imp_del_drv);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x10);

    // 3. CDVDMAN 1Eh..=24h, 26h.
    b.jal_reloc(imp_cd_1e);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x14);

    b.asm.addiu(reg::T0, reg::ZERO, 0x77);
    b.asm.sw(reg::T0, reg::S1, 0);
    b.asm.mov(reg::A3, reg::S1);
    b.jal_reloc(imp_cd_1f);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x18);
    b.asm.lw(reg::T0, reg::S1, 0);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S0, 0x1C);

    b.asm.addiu(reg::T0, reg::ZERO, 0x77);
    b.asm.sw(reg::T0, reg::S1, 0);
    b.asm.mov(reg::A0, reg::S1);
    b.jal_reloc(imp_cd_20);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x20);
    b.asm.lw(reg::T0, reg::S1, 0);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S0, 0x24);

    b.asm.addiu(reg::T0, reg::ZERO, 0x77);
    b.asm.sw(reg::T0, reg::S1, 0);
    b.asm.mov(reg::A1, reg::S1);
    b.jal_reloc(imp_cd_21);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x28);

    b.asm.mov(reg::A1, reg::S1);
    b.jal_reloc(imp_cd_22);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x2C);

    b.jal_reloc(imp_cd_23);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x30);

    b.jal_reloc(imp_cd_24);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x34);

    b.jal_reloc(imp_cd_26);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x38);

    // 4. SECRMAN 02h and thbase 2Ah.
    b.jal_reloc(imp_secr_02);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x3C);

    b.jal_reloc(imp_thbase_2a);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x40);

    // 5. TIMEMANI AllocHardTimer capability selection & initial mode setup:
    //    HBlank 16-bit -> Timer 1 with mode 0x0100; SysClock /256 -> Timer 4 with 3<<13;
    //    SysClock /8 16-bit -> Timer 2 with 0x0200. Free all three afterwards.
    b.asm.addiu(reg::A0, reg::ZERO, 4); // HBlank
    b.asm.addiu(reg::A1, reg::ZERO, 16);
    b.asm.addiu(reg::A2, reg::ZERO, 1);
    b.jal_reloc(imp_alloc_tmr);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x50);
    b.asm.mov(reg::A0, reg::V0);
    b.jal_reloc(imp_get_tmr_stat);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x54);

    b.asm.addiu(reg::A0, reg::ZERO, 1); // SysClock
    b.asm.addiu(reg::A1, reg::ZERO, 16);
    b.asm.addiu(reg::A2, reg::ZERO, 256);
    b.jal_reloc(imp_alloc_tmr);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x58);
    b.asm.mov(reg::A0, reg::V0);
    b.jal_reloc(imp_get_tmr_stat);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x5C);

    b.asm.addiu(reg::A0, reg::ZERO, 1); // SysClock
    b.asm.addiu(reg::A1, reg::ZERO, 16);
    b.asm.addiu(reg::A2, reg::ZERO, 8);
    b.jal_reloc(imp_alloc_tmr);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x60);
    b.asm.mov(reg::A0, reg::V0);
    b.jal_reloc(imp_get_tmr_stat);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0x64);

    for off in [0x50i16, 0x58, 0x60] {
        b.asm.lw(reg::A0, reg::S0, off);
        b.asm.nop();
        b.jal_reloc(imp_free_tmr);
        b.asm.nop();
    }

    // Sentinel marking completion.
    b.asm.li32(reg::T0, 0x00CA_FE01);
    b.asm.sw(reg::T0, reg::S0, 0x44);

    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::RA, reg::SP, 24);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    let irx_bytes = b.finish_elf(lbl_start);
    let (iso, _) = build_synthetic_iso(&[("CARRY.IRX;1", &irx_bytes)]);
    let disc = Disc::from_iso_bytes(iso).expect("synthetic ISO");

    let mut m = Machine::new(PowerOn::default(), false);
    m.attach_disc(disc);

    let entry = 0x0010_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0022_0000u32;
    let pkt_init = 0x0020_0000u32;
    let pkt_bind = 0x0020_0080u32;
    let pkt_call = 0x0020_0100u32;
    let payload_buf = 0x0020_1000u32;
    let sdd_init = 0x0020_4000u32;
    let sdd_bind = 0x0020_4040u32;
    let sdd_call = 0x0020_4080u32;

    let mut p = Assembler::new(entry);
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);

    // Bind LOADFILE (`80000006h`) and load `cdrom0:\CARRY.IRX;1`.
    p.li32(reg::T0, pkt_bind);
    p.li32(reg::T1, SID_LOADFILE);
    p.sw(reg::T1, reg::T0, 32);
    emit_ee_sif_tx(&mut p, sdd_bind, 1, true);
    p.li32(reg::T0, ee_rx_rend);
    p.lw(reg::T1, reg::T0, 36);
    p.lw(reg::T2, reg::T0, 40);
    p.li32(reg::T3, pkt_call);
    p.sw(reg::T1, reg::T3, 52);
    p.li32(reg::T4, sdd_call);
    p.sw(reg::T2, reg::T4, 4);

    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0);
    for (i, chunk) in b"cdrom0:\\CARRY.IRX;1\0".chunks(4).enumerate() {
        let w = u32::from_le_bytes(chunk.try_into().unwrap());
        p.li32(reg::T1, w);
        p.sw(reg::T1, reg::T0, (8 + i * 4) as i16);
    }
    p.li32(reg::T0, pkt_call);
    p.sw(reg::ZERO, reg::T0, 32); // fno = 0
    p.addiu(reg::T1, reg::ZERO, 512);
    p.sw(reg::T1, reg::T0, 36);
    p.addiu(reg::T1, reg::ZERO, 16);
    p.sw(reg::T1, reg::T0, 44);
    p.li32(reg::T2, sdd_call);
    p.addiu(reg::T1, reg::ZERO, 512);
    p.sw(reg::T1, reg::T2, 8);
    emit_ee_sif_tx(&mut p, sdd_call, 2, true);

    p.jr(reg::RA);
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("bios boot");
    assert!(m.now < 4_900_000, "ps2-bios boot exceeded 1-frame budget: {} cycles", m.now);

    let iop_recv = m.read32(0x1000_F210, m.now).0;
    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    wr(&mut m.bus.ram, pkt_init, &encode_init_pkt(0, ee_rx_rend));
    wr(
        &mut m.bus.ram,
        pkt_bind,
        &SifRpcBindPkt { rec_id: 1, pkt_addr: pkt_bind, rpc_id: 1, client: 0x0018_0000, sid: 0 }
            .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        pkt_call,
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: pkt_call,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 16,
            receive: ee_rx_reply,
            recv_size: 16,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_init,
        &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_bind,
        &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call,
        &SifDmaTransfer { src: payload_buf, dest: 0, size: 16, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call + 16,
        &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
    );

    let run = m.run_until_pc(exit_pc, 60, Some(300_000_000));
    assert_eq!(run.stop, StopReason::ReachedPc, "carryover test stalled at 0x{:08X}", run.pc);

    let rd_iop = |addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes(m.iop.ram[a..a + 4].try_into().unwrap())
    };
    let read_iop_cstr = |ptr: u32| -> String {
        let mut s = Vec::new();
        let mut a = (ptr & 0x001F_FFFF) as usize;
        while a < m.iop.ram.len() && m.iop.ram[a] != 0 && s.len() < 32 {
            s.push(m.iop.ram[a]);
            a += 1;
        }
        String::from_utf8_lossy(&s).into_owned()
    };

    assert_eq!(rd_iop(out_addr + 0x44), 0x00CA_FE01, "IRX _start must run to completion");
    assert_eq!(rd_iop(out_addr) as i32, -1, "AddDrv(NULL) must fail");
    assert_eq!(rd_iop(out_addr + 0x04) as i32, -1, "AddDrv(null name) must fail");
    assert_eq!(rd_iop(out_addr + 0x08) as i32, 0, "AddDrv(tst0) must succeed");
    assert_eq!(rd_iop(out_addr + 0x0C) as i32, 0, "DelDrv(tst0) must succeed");
    assert_eq!(rd_iop(out_addr + 0x10) as i32, -1, "second DelDrv(tst0) must fail");
    assert_eq!(rd_iop(out_addr + 0x14), 1, "CDVDMAN 1Eh");
    assert_eq!(rd_iop(out_addr + 0x18), 0, "CDVDMAN 1Fh");
    assert_eq!(rd_iop(out_addr + 0x1C), 0, "CDVDMAN 1Fh clears *result");
    assert_eq!(rd_iop(out_addr + 0x20), 0, "CDVDMAN 20h");
    assert_eq!(rd_iop(out_addr + 0x24), 0, "CDVDMAN 20h clears *result");
    assert_eq!(rd_iop(out_addr + 0x28), 0, "CDVDMAN 21h");
    assert_eq!(rd_iop(out_addr + 0x2C), 0, "CDVDMAN 22h");
    assert_eq!(rd_iop(out_addr + 0x30), 0, "CDVDMAN 23h");
    assert_eq!(rd_iop(out_addr + 0x34), 1, "CDVDMAN 24h");
    assert_eq!(rd_iop(out_addr + 0x38), 1, "CDVDMAN 26h");
    assert_eq!(rd_iop(out_addr + 0x3C), 0, "SECRMAN 02h");
    assert_eq!(rd_iop(out_addr + 0x40), 0, "thbase 2Ah");
    assert_eq!(rd_iop(out_addr + 0x50), 1, "AllocHardTimer(HBlank, 16, 1) -> Timer 1");
    assert_eq!(rd_iop(out_addr + 0x54) & 0x63FF, 0x0100, "Timer 1 mode initialized to HBlank");
    assert_eq!(rd_iop(out_addr + 0x58), 4, "AllocHardTimer(SysClock, 16, 256) -> Timer 4");
    assert_eq!(rd_iop(out_addr + 0x5C) & 0x63FF, 3 << 13, "Timer 4 mode initialized to /256");
    assert_eq!(rd_iop(out_addr + 0x60), 2, "AllocHardTimer(SysClock, 16, 8) -> Timer 2");
    assert_eq!(rd_iop(out_addr + 0x64) & 0x63FF, 0x0200, "Timer 2 mode initialized to /8");

    // Verify DMACMAN 21h updated ch 4 priority to 5 (preserving bit 3 enable = 0xD)
    // and ch 7 priority to 3 (preserving bit 3 enable = 0xB).
    let dpcr = rd_iop(out_addr + 0x48);
    let dpcr2 = rd_iop(out_addr + 0x4C);
    assert_eq!((dpcr >> 16) & 0xF, 0xD, "DPCR ch 4 nibble must be enable|5 (got 0x{dpcr:08X})");
    assert_eq!(dpcr2 & 0xF, 0xB, "DPCR2 ch 7 nibble must be enable|3 (got 0x{dpcr2:08X})");

    // Verify boot drivers ("rom0", "cdrom") are registered cleanly with valid IODevice name strings
    // and "tst0" was cleared by DelDrv.
    let mut drv_names = Vec::new();
    for slot in 0..8u32 {
        let name_ptr = rd_iop(STATE_IOMAN_DRVS as u32 + slot * 8);
        if name_ptr != 0 {
            let dev_ptr = rd_iop(STATE_IOMAN_DRVS as u32 + slot * 8 + 4);
            assert_ne!(dev_ptr, 0, "IOMAN slot {slot} must record device_ptr");
            drv_names.push(read_iop_cstr(name_ptr));
        }
    }
    assert_eq!(drv_names, vec!["rom0", "cdrom"]);
}

#[test]
fn ps2_bios_loadfile_wildcard_version_buffered_irx_iopheap_fno_1_to_4_and_udnl_reclaim_end_to_end()
{
    // 1. Build a relocatable `BUFMOD.IRX` that verifies `argc` and `argv[0]`
    //    when started via `LOADFILE fno=0x06` (`SifLoadModuleBuffer`) after
    //    being loaded into IOP RAM via `IOPHEAP fno=0x03` (`LoadIopHeap`).
    let mut mb = IrxBuilder::new();
    let lbl_start = mb.asm.new_label();
    mb.asm.bind(lbl_start);
    let mod_out = 0x001F_4000u32;
    mb.asm.li32(reg::T0, mod_out);
    mb.asm.li32(reg::T1, 0x5032_314F);
    mb.asm.sw(reg::T1, reg::T0, 0);
    mb.asm.sw(reg::A0, reg::T0, 4); // argc
    let no_arg = mb.asm.new_label();
    mb.asm.blez(reg::A0, no_arg);
    mb.asm.nop();
    mb.asm.lw(reg::T2, reg::A1, 0); // argv[0]
    mb.asm.nop();
    mb.asm.lbu(reg::T3, reg::T2, 0);
    mb.asm.lbu(reg::T4, reg::T2, 1);
    mb.asm.lbu(reg::T5, reg::T2, 2);
    mb.asm.lbu(reg::T6, reg::T2, 3);
    mb.asm.nop();
    mb.asm.sll(reg::T4, reg::T4, 8);
    mb.asm.sll(reg::T5, reg::T5, 16);
    mb.asm.sll(reg::T6, reg::T6, 24);
    mb.asm.or(reg::T3, reg::T3, reg::T4);
    mb.asm.or(reg::T3, reg::T3, reg::T5);
    mb.asm.or(reg::T3, reg::T3, reg::T6);
    mb.asm.sw(reg::T3, reg::T0, 8);
    mb.asm.bind(no_arg);
    mb.asm.mov(reg::V0, reg::ZERO); // MODULE_RESIDENT_END
    mb.asm.jr(reg::RA);
    mb.asm.nop();
    let bufmod_irx = mb.finish_elf(lbl_start);

    // 2. Build a 320 KB boot-only `IOPRP24D.IMG` containing `RESET`, `ROMDIR`,
    //    `LOADFILE`, `FILEIO`, `EESYNC`, and `PADDATA` (no on-demand `rom0:`
    //    modules). This tests:
    //    - non-decimal `'D'` + `LOADFILE` presence -> `"...."` wildcard version
    //    - `LOADCORE` reclaiming the 320 KB high-RAM `UDNL` overlay after boot
    //      so a subsequent 1.6 MB `IOPHEAP fno=1` allocation succeeds.
    let eesync_irx = ps2_bios::iop_kernel::build_eesync_irx();
    let dummy_lf = [0u8; 16];
    let dummy_fio = [0u8; 16];
    let pad_blob = vec![0x5Au8; 320 * 1024];
    let align16 = |n: usize| (n + 15) & !15;
    let romdir_entries: [(&str, u32); 7] = [
        ("RESET", 0),
        ("ROMDIR", 7 * 16),
        ("LOADFILE", dummy_lf.len() as u32),
        ("FILEIO", dummy_fio.len() as u32),
        ("EESYNC", eesync_irx.len() as u32),
        ("PADDATA", pad_blob.len() as u32),
        ("", 0),
    ];
    let mut ioprp = Vec::new();
    for (name, size) in romdir_entries {
        let mut rec = [0u8; 16];
        rec[..name.len()].copy_from_slice(name.as_bytes());
        rec[12..16].copy_from_slice(&size.to_le_bytes());
        ioprp.extend_from_slice(&rec);
    }
    ioprp.extend_from_slice(&dummy_lf);
    ioprp.extend_from_slice(&dummy_fio);
    ioprp.extend_from_slice(&eesync_irx);
    ioprp.resize(align16(ioprp.len()), 0);
    ioprp.extend_from_slice(&pad_blob);
    ioprp.resize(align16(ioprp.len()), 0);

    let (iso, _) =
        build_synthetic_iso(&[("BUFMOD.IRX;1", &bufmod_irx), ("IOPRP24D.IMG;1", &ioprp)]);
    let disc = Disc::from_iso_bytes(iso).expect("synthetic ISO");

    let mut m = Machine::new(PowerOn::default(), false);
    m.attach_disc(disc);

    let entry = 0x0010_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0022_0000u32;
    let out_base = 0x0023_0000u32;
    let pkt_init = 0x0020_0000u32;
    let pkt_reset = 0x0020_0080u32;
    let pkt_bind = 0x0020_0100u32;
    let pkt_call = 0x0020_0180u32;
    let payload_buf = 0x0020_1000u32;
    let sdd_init = 0x0020_4000u32;
    let sdd_reset = 0x0020_4020u32;
    let sdd_bind = 0x0020_4040u32;
    let sdd_call = 0x0020_4080u32;

    let emit_bind = |p: &mut Assembler, sid: u32| {
        p.li32(reg::T0, pkt_bind);
        p.li32(reg::T1, sid);
        p.sw(reg::T1, reg::T0, 32);
        emit_ee_sif_tx(p, sdd_bind, 1, true);
        p.li32(reg::T0, ee_rx_rend);
        p.lw(reg::T1, reg::T0, 36); // server
        p.lw(reg::T2, reg::T0, 40); // buff
        p.li32(reg::T3, pkt_call);
        p.sw(reg::T1, reg::T3, 52);
        p.li32(reg::T4, sdd_call);
        p.sw(reg::T2, reg::T4, 4);
    };
    let emit_call = |p: &mut Assembler, fno: u32, send_size: u32, recv_size: u32| {
        p.li32(reg::T0, pkt_call);
        p.li32(reg::T1, fno);
        p.sw(reg::T1, reg::T0, 32);
        p.li32(reg::T1, send_size);
        p.sw(reg::T1, reg::T0, 36);
        p.li32(reg::T1, recv_size);
        p.sw(reg::T1, reg::T0, 44);
        if send_size == 0 {
            emit_ee_sif_tx(p, sdd_call + 16, 1, true);
        } else {
            p.li32(reg::T2, sdd_call);
            p.li32(reg::T1, send_size);
            p.sw(reg::T1, reg::T2, 8);
            emit_ee_sif_tx(p, sdd_call, 2, true);
        }
    };

    let mut p = Assembler::new(entry);
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);

    // A. Cold-boot LOADFILE fno=0xFF (send=0, recv=4) -> "...."
    emit_bind(&mut p, SID_LOADFILE);
    emit_call(&mut p, 0xFF, 0, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 0); // out[0] = cold LOADFILE version

    // B. Cold-boot FILEIO fno=0xFF -> "...."
    emit_bind(&mut p, SID_FILEIO_80000001);
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0);
    emit_call(&mut p, 0xFF, 16, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 4); // out[1] = cold FILEIO version

    // C. IOPHEAP fno=4 (mode=1 last-fit, size=0x1999, addr=0) -> valid high IOP addr
    emit_bind(&mut p, SID_FILEIO_80000003);
    p.li32(reg::T0, payload_buf);
    p.li32(reg::T1, 0x1999);
    p.sw(reg::T1, reg::T0, 0); // size
    p.addiu(reg::T1, reg::ZERO, 1);
    p.sw(reg::T1, reg::T0, 4); // mode = 1 (last-fit)
    p.sw(reg::ZERO, reg::T0, 8); // addr = 0
    emit_call(&mut p, 4, 16, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::S3, reg::T0, 0); // S3 = high IOP buf addr
    p.li32(reg::T2, out_base);
    p.sw(reg::S3, reg::T2, 8); // out[2] = AllocSysMemory(mode=1, 0x1999, 0)

    // D. IOPHEAP fno=3 (LoadIopHeap) loads `cdrom0:\BUFMOD.IRX;1` into S3
    p.li32(reg::T0, payload_buf);
    p.sw(reg::S3, reg::T0, 0); // iop_addr
    for (i, chunk) in b"cdrom0:\\BUFMOD.IRX;1\0\0\0\0".chunks(4).enumerate() {
        let w = u32::from_le_bytes(chunk.try_into().unwrap());
        p.li32(reg::T1, w);
        p.sw(reg::T1, reg::T0, (4 + i * 4) as i16);
    }
    emit_call(&mut p, 3, 32, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 12); // out[3] = LoadIopHeap status (0)

    // E. LOADFILE fno=6 (SifLoadModuleBuffer) starts BUFMOD.IRX from S3 with arg "ARG1"
    emit_bind(&mut p, SID_LOADFILE);
    p.li32(reg::T0, payload_buf);
    p.sw(reg::S3, reg::T0, 0); // iop_buf_ptr
    p.addiu(reg::T1, reg::ZERO, 5);
    p.sw(reg::T1, reg::T0, 4); // arglen = 5 ("ARG1\0")
    p.li32(reg::T1, u32::from_le_bytes(*b"ARG1"));
    p.sw(reg::T1, reg::T0, 0x104);
    p.sw(reg::ZERO, reg::T0, 0x108);
    emit_call(&mut p, 6, 512, 8);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0); // mod_id
    p.lw(reg::T3, reg::T0, 4); // start_ret
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 16); // out[4] = mod_id
    p.sw(reg::T3, reg::T2, 20); // out[5] = start_ret

    // F. IOPHEAP fno=2 frees S3 cleanly
    emit_bind(&mut p, SID_FILEIO_80000003);
    p.li32(reg::T0, payload_buf);
    p.sw(reg::S3, reg::T0, 0);
    emit_call(&mut p, 2, 16, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 24); // out[6] = FreeIopHeap status (0)

    // G. SIF_CMD_RESET with boot-only 320 KB `IOPRP24D.IMG`
    p.li32(reg::T0, 0xB000_F230); // SMFLG
    p.li32(reg::T1, 0x0007_0000);
    p.sw(reg::T1, reg::T0, 0); // W1C
    emit_ee_sif_tx(&mut p, sdd_reset, 1, false);
    let wait_smflg = p.here();
    p.li32(reg::T0, 0xB000_F230);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, 0x0007_0000);
    p.and(reg::T1, reg::T1, reg::T2);
    p.bne(reg::T1, reg::T2, wait_smflg);
    p.nop();

    // Re-init SIFCMD after reboot, query LOADFILE fno=0xFF ("...."), and
    // allocate 0x0019_0000 (1600 KB) via IOPHEAP fno=1 (only fits if 320 KB
    // IOPRP24D.IMG high-RAM reservation was reclaimed by LOADCORE).
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);
    p.addiu(reg::T3, reg::ZERO, 2000);
    let sp_init = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, sp_init);
    p.nop();
    emit_bind(&mut p, SID_LOADFILE);
    emit_call(&mut p, 0xFF, 0, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 28); // out[7] = post-IOPRP24D LOADFILE version ("....")

    emit_bind(&mut p, SID_FILEIO_80000003);
    p.li32(reg::T0, payload_buf);
    p.li32(reg::T1, 0x0019_0000);
    p.sw(reg::T1, reg::T0, 0);
    emit_call(&mut p, 1, 16, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 32); // out[8] = 1600 KB AllocIopHeap address (non-zero!)

    p.jr(reg::RA);
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("bios boot");

    let iop_recv = m.read32(0x1000_F210, m.now).0;
    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    wr(&mut m.bus.ram, pkt_init, &encode_init_pkt(0, ee_rx_rend));
    let mut reset_pkt = [0u8; 96];
    reset_pkt[0..16].copy_from_slice(
        &SifCmdHeader { psize: 96, dsize: 0, dest: 0, cid: SIF_CMD_RESET, opt: 0 }.to_bytes(),
    );
    let reset_cmd = b"rom0:UDNL cdrom0:\\IOPRP24D.IMG;1\0";
    reset_pkt[16..20].copy_from_slice(&(reset_cmd.len() as u32).to_le_bytes());
    reset_pkt[24..24 + reset_cmd.len()].copy_from_slice(reset_cmd);
    wr(&mut m.bus.ram, pkt_reset, &reset_pkt);
    wr(
        &mut m.bus.ram,
        pkt_bind,
        &SifRpcBindPkt { rec_id: 1, pkt_addr: pkt_bind, rpc_id: 1, client: 0x0018_0000, sid: 0 }
            .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        pkt_call,
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: pkt_call,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 16,
            receive: ee_rx_reply,
            recv_size: 16,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_init,
        &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_reset,
        &SifDmaTransfer { src: pkt_reset, dest: iop_recv, size: 96, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_bind,
        &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call,
        &SifDmaTransfer { src: payload_buf, dest: 0, size: 16, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call + 16,
        &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
    );

    let run = m.run_until_pc(exit_pc, 90, Some(450_000_000));
    assert_eq!(run.stop, StopReason::ReachedPc, "Wave P2-1 test stalled at 0x{:08X}", run.pc);

    let rd32 = |buf: &[u8], addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([buf[a], buf[a + 1], buf[a + 2], buf[a + 3]])
    };
    let dots = u32::from_le_bytes(*b"....");
    assert_eq!(
        rd32(&m.bus.ram, out_base),
        dots,
        "cold-boot LOADFILE fno=0xFF must return \"....\""
    );
    assert_eq!(
        rd32(&m.bus.ram, out_base + 4),
        dots,
        "cold-boot FILEIO fno=0xFF must return \"....\""
    );
    let high_addr = rd32(&m.bus.ram, out_base + 8);
    assert!(
        (0x001E_0000..0x001F_0000).contains(&high_addr),
        "IOPHEAP fno=4 mode=1 last-fit must return high IOP RAM addr, got 0x{high_addr:08X}"
    );
    assert_eq!(rd32(&m.bus.ram, out_base + 12), 0, "IOPHEAP fno=3 LoadIopHeap must succeed");
    assert!(
        (rd32(&m.bus.ram, out_base + 16) as i32) > 0,
        "LOADFILE fno=6 SifLoadModuleBuffer must return positive mod_id"
    );
    assert_eq!(rd32(&m.bus.ram, out_base + 20), 0, "BUFMOD.IRX _start must return 0");
    assert_eq!(rd32(&m.iop.ram, mod_out), 0x5032_314F, "BUFMOD.IRX _start must run on IOP");
    assert_eq!(rd32(&m.iop.ram, mod_out + 4), 1, "BUFMOD.IRX must receive argc == 1");
    assert_eq!(
        rd32(&m.iop.ram, mod_out + 8),
        u32::from_le_bytes(*b"ARG1"),
        "BUFMOD.IRX must receive argv[0] == \"ARG1\""
    );
    assert_eq!(rd32(&m.bus.ram, out_base + 24), 0, "IOPHEAP fno=2 FreeIopHeap must succeed");
    assert_eq!(
        rd32(&m.bus.ram, out_base + 28),
        dots,
        "post-IOPRP24D LOADFILE fno=0xFF must return \"....\""
    );
    assert_eq!(
        m.iop.read_ram32(STATE_UDNL_IMG_COUNT as u32),
        0,
        "boot-only IOPRP24D overlay must be cleared after LOADCORE boot"
    );
    let big_alloc = rd32(&m.bus.ram, out_base + 32);
    assert_ne!(
        big_alloc, 0,
        "1.6 MB IOPHEAP fno=1 allocation must succeed after 320 KB UDNL overlay is reclaimed"
    );
}

// === HOM-3091 P2-3 / IOP-BIOS ===

#[test]
fn ps2_bios_udnl_dnas280_style_eesync_large_sif0_dma_and_ioman_adddrv_survive_reboot() {
    // 1. Build a `DNAS280.IMG`-style `EESYNC` overlay IRX whose post-boot
    //    callback allocates 4096 B (> 32-word SIF0 FIFO), writes sentinels at
    //    both ends, queues an asynchronous `SIFMAN 07h` (`sceSifSetDma`) to
    //    EE `0x0008_4000` (`attr = 0`), frees the buffer, and immediately
    //    raises `SMFLG |= 0x40000`.
    let ee_clear_dst = 0x0008_4000u32;
    let mut eb = IrxBuilder::new();
    let e_start = eb.asm.new_label();
    let e_cb = eb.asm.new_label();
    let lc = eb.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x14]);
    let sm = eb.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04, 0x05]);
    let sif = eb.emit_import_table(EXPORT_NAME_SIFMAN, 0x0101, &[0x07, 0x18]);

    eb.asm.bind(e_start);
    eb.asm.addiu(reg::SP, reg::SP, -24);
    eb.asm.sw(reg::RA, reg::SP, 16);
    eb.la_reloc(reg::A0, e_cb);
    eb.asm.addiu(reg::A1, reg::ZERO, 2);
    eb.asm.mov(reg::A2, reg::ZERO);
    eb.jal_reloc(lc[0]);
    eb.asm.nop();
    eb.asm.mov(reg::V0, reg::ZERO);
    eb.asm.lw(reg::RA, reg::SP, 16);
    eb.asm.addiu(reg::SP, reg::SP, 24);
    eb.asm.jr(reg::RA);
    eb.asm.nop();

    eb.asm.bind(e_cb);
    eb.asm.addiu(reg::SP, reg::SP, -48);
    eb.asm.sw(reg::S0, reg::SP, 32);
    eb.asm.sw(reg::RA, reg::SP, 36);
    eb.asm.mov(reg::A0, reg::ZERO);
    eb.asm.addiu(reg::A1, reg::ZERO, 4096);
    eb.asm.mov(reg::A2, reg::ZERO);
    eb.jal_reloc(sm[0]);
    eb.asm.nop();
    eb.asm.mov(reg::S0, reg::V0);
    eb.asm.li32(reg::T0, 0xD280_CAFE);
    eb.asm.sw(reg::T0, reg::S0, 0);
    eb.asm.li32(reg::T0, 0xD280_F00D);
    eb.asm.sw(reg::T0, reg::S0, 4092);
    // SifDmaTransfer at SP+16: { src=S0, dest=0x0008_4000, size=4096, attr=0 }.
    eb.asm.sw(reg::S0, reg::SP, 16);
    eb.asm.li32(reg::T0, ee_clear_dst);
    eb.asm.sw(reg::T0, reg::SP, 20);
    eb.asm.addiu(reg::T0, reg::ZERO, 4096);
    eb.asm.sw(reg::T0, reg::SP, 24);
    eb.asm.sw(reg::ZERO, reg::SP, 28);
    eb.asm.addiu(reg::A0, reg::SP, 16);
    eb.asm.addiu(reg::A1, reg::ZERO, 1);
    eb.jal_reloc(sif[0]);
    eb.asm.nop();
    eb.asm.mov(reg::A0, reg::S0);
    eb.jal_reloc(sm[1]);
    eb.asm.nop();
    eb.asm.li32(reg::A0, 0x0004_0000);
    eb.jal_reloc(sif[1]);
    eb.asm.nop();
    eb.asm.mov(reg::V0, reg::ZERO);
    eb.asm.lw(reg::S0, reg::SP, 32);
    eb.asm.lw(reg::RA, reg::SP, 36);
    eb.asm.addiu(reg::SP, reg::SP, 48);
    eb.asm.jr(reg::RA);
    eb.asm.nop();
    let dnas_eesync = eb.finish_elf(e_start);

    // 2. Pack `DNAS280.IMG` containing `RESET`, `ROMDIR`, and `EESYNC`.
    let align16 = |n: usize| (n + 15) & !15;
    let mut dnas_img = Vec::new();
    for (name, size) in
        [("RESET", 0u32), ("ROMDIR", 4 * 16), ("EESYNC", dnas_eesync.len() as u32), ("", 0)]
    {
        let mut rec = [0u8; 16];
        rec[..name.len()].copy_from_slice(name.as_bytes());
        rec[12..16].copy_from_slice(&size.to_le_bytes());
        dnas_img.extend_from_slice(&rec);
    }
    dnas_img.extend_from_slice(&dnas_eesync);
    dnas_img.resize(align16(dnas_img.len()), 0);

    // 3. Build `ADDDRV.IRX` importing `ioman@0x0101` `[0x14, 0x15]` (`AddDrv` / `DelDrv`)
    //    to verify export retention and resolution after `UDNL` reboot.
    let adddrv_out = 0x001F_4100u32;
    let mut db = IrxBuilder::new();
    let d_start = db.asm.new_label();
    let iom = db.emit_import_table(EXPORT_NAME_IOMAN, 0x0101, &[0x14, 0x15]);
    let drv_name = db.asm.here();
    db.asm.emit_bytes_padded(b"p23t\0");
    let drv_struct = db.asm.here();
    for _ in 0..5 {
        db.asm.emit(0);
    }
    db.asm.bind(d_start);
    db.asm.addiu(reg::SP, reg::SP, -32);
    db.asm.sw(reg::S0, reg::SP, 16);
    db.asm.sw(reg::RA, reg::SP, 20);
    db.la_reloc(reg::S0, drv_struct);
    db.la_reloc(reg::T0, drv_name);
    db.asm.sw(reg::T0, reg::S0, 0); // IODevice.name
    db.asm.mov(reg::A0, reg::S0);
    db.jal_reloc(iom[0]); // AddDrv
    db.asm.nop();
    db.asm.li32(reg::T1, adddrv_out);
    db.asm.sw(reg::V0, reg::T1, 0);
    db.la_reloc(reg::A0, drv_name);
    db.jal_reloc(iom[1]); // DelDrv
    db.asm.nop();
    db.asm.li32(reg::T1, adddrv_out);
    db.asm.sw(reg::V0, reg::T1, 4);
    db.asm.li32(reg::T2, 0x5032_334F);
    db.asm.sw(reg::T2, reg::T1, 8);
    db.asm.mov(reg::V0, reg::ZERO);
    db.asm.lw(reg::S0, reg::SP, 16);
    db.asm.lw(reg::RA, reg::SP, 20);
    db.asm.addiu(reg::SP, reg::SP, 32);
    db.asm.jr(reg::RA);
    db.asm.nop();
    let adddrv_irx = db.finish_elf(d_start);

    let (iso, _) =
        build_synthetic_iso(&[("DNAS280.IMG;1", &dnas_img), ("ADDDRV.IRX;1", &adddrv_irx)]);
    let disc = Disc::from_iso_bytes(iso).expect("synthetic ISO");

    let mut m = Machine::new(PowerOn::default(), false);
    m.attach_disc(disc);

    let entry = 0x0010_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0022_0000u32;
    let out_base = 0x0023_0000u32;
    let pkt_init = 0x0020_0000u32;
    let pkt_reset = 0x0020_0080u32;
    let pkt_bind = 0x0020_0100u32;
    let pkt_call = 0x0020_0180u32;
    let payload_buf = 0x0020_1000u32;
    let sdd_init = 0x0020_4000u32;
    let sdd_reset = 0x0020_4020u32;
    let sdd_bind = 0x0020_4040u32;
    let sdd_call = 0x0020_4080u32;

    let mut p = Assembler::new(entry);
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);

    // Stop EE DMAC ch 5 (`SifStopDma` 6Bh), clear `SMFLG 0x70000`, and trigger
    // `UDNL` reboot on `DNAS280.IMG;1`. Wait for `SMFLG & 0x40000` WHILE ch 5
    // stays stopped (this deadlocked before `SIFMAN 07h` became asynchronous).
    p.addiu(reg::V1, reg::ZERO, 0x6B);
    p.syscall();
    p.li32(reg::T0, 0xB000_F230);
    p.li32(reg::T1, 0x0007_0000);
    p.sw(reg::T1, reg::T0, 0);
    emit_ee_sif_tx(&mut p, sdd_reset, 1, false);

    let wait_smflg = p.here();
    p.li32(reg::T0, 0xB000_F230);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, 0x0007_0000);
    p.and(reg::T1, reg::T1, reg::T2);
    p.bne(reg::T1, reg::T2, wait_smflg);
    p.nop();
    p.li32(reg::T3, out_base);
    p.sw(reg::T1, reg::T3, 0); // out[0] = SMFLG (0x70000)

    // Re-arm EE DMAC ch 5 (`78h`) and wait for the queued 4096-byte `EESYNC`
    // SIF0 transfer to drain cleanly into `0x0008_4000..0x0008_5000`.
    p.addiu(reg::V1, reg::ZERO, 0x78);
    p.syscall();
    let wait_drain = p.here();
    p.li32(reg::T0, ee_clear_dst);
    p.lw(reg::T1, reg::T0, 4092);
    p.li32(reg::T2, 0xD280_F00D);
    p.bne(reg::T1, reg::T2, wait_drain);
    p.nop();
    p.lw(reg::T4, reg::T0, 0);
    p.li32(reg::T3, out_base);
    p.sw(reg::T4, reg::T3, 4); // out[1] = first word
    p.sw(reg::T1, reg::T3, 8); // out[2] = last word

    // Re-init SIFCMD, bind `LOADFILE`, and load `cdrom0:\ADDDRV.IRX;1`.
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);
    p.addiu(reg::T3, reg::ZERO, 2000);
    let sp_init = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, sp_init);
    p.nop();

    p.li32(reg::T0, pkt_bind);
    p.li32(reg::T1, SID_LOADFILE);
    p.sw(reg::T1, reg::T0, 32);
    emit_ee_sif_tx(&mut p, sdd_bind, 1, true);
    p.li32(reg::T0, ee_rx_rend);
    p.lw(reg::T1, reg::T0, 36);
    p.lw(reg::T2, reg::T0, 40);
    p.li32(reg::T3, pkt_call);
    p.sw(reg::T1, reg::T3, 52);
    p.li32(reg::T4, sdd_call);
    p.sw(reg::T2, reg::T4, 4);

    p.li32(reg::T0, pkt_call);
    p.sw(reg::ZERO, reg::T0, 32); // fno = 0 (LoadModule)
    p.addiu(reg::T1, reg::ZERO, 512);
    p.sw(reg::T1, reg::T0, 36);
    p.addiu(reg::T1, reg::ZERO, 8);
    p.sw(reg::T1, reg::T0, 44);
    p.li32(reg::T2, sdd_call);
    p.addiu(reg::T1, reg::ZERO, 512);
    p.sw(reg::T1, reg::T2, 8);
    emit_ee_sif_tx(&mut p, sdd_call, 2, true);

    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.lw(reg::T2, reg::T0, 4);
    p.li32(reg::T3, out_base);
    p.sw(reg::T1, reg::T3, 12); // out[3] = mod_id
    p.sw(reg::T2, reg::T3, 16); // out[4] = start_ret
    p.jr(reg::RA);
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("bios boot");

    let iop_recv = m.read32(0x1000_F210, m.now).0;
    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    wr(&mut m.bus.ram, pkt_init, &encode_init_pkt(0, ee_rx_rend));
    let mut reset_pkt = [0u8; 96];
    reset_pkt[0..16].copy_from_slice(
        &SifCmdHeader { psize: 96, dsize: 0, dest: 0, cid: SIF_CMD_RESET, opt: 0 }.to_bytes(),
    );
    let reset_cmd = b"rom0:UDNL cdrom0:\\DNAS280.IMG;1\0";
    reset_pkt[16..20].copy_from_slice(&(reset_cmd.len() as u32).to_le_bytes());
    reset_pkt[24..24 + reset_cmd.len()].copy_from_slice(reset_cmd);
    wr(&mut m.bus.ram, pkt_reset, &reset_pkt);
    wr(
        &mut m.bus.ram,
        pkt_bind,
        &SifRpcBindPkt { rec_id: 1, pkt_addr: pkt_bind, rpc_id: 1, client: 0x0018_0000, sid: 0 }
            .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        pkt_call,
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: pkt_call,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 512,
            receive: ee_rx_reply,
            recv_size: 8,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );
    let mut lf_payload = [0u8; 512];
    let mod_path = b"cdrom0:\\ADDDRV.IRX;1\0";
    lf_payload[8..8 + mod_path.len()].copy_from_slice(mod_path);
    wr(&mut m.bus.ram, payload_buf, &lf_payload);
    wr(
        &mut m.bus.ram,
        sdd_init,
        &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_reset,
        &SifDmaTransfer { src: pkt_reset, dest: iop_recv, size: 96, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_bind,
        &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call,
        &SifDmaTransfer { src: payload_buf, dest: 0, size: 512, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call + 16,
        &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
    );

    let run = m.run_until_pc(exit_pc, 90, Some(450_000_000));
    assert_eq!(run.stop, StopReason::ReachedPc, "DNAS280 EESYNC test stalled at 0x{:08X}", run.pc);

    let rd32 = |buf: &[u8], addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([buf[a], buf[a + 1], buf[a + 2], buf[a + 3]])
    };
    assert_eq!(rd32(&m.bus.ram, out_base), 0x0007_0000, "EESYNC must set SMFLG 0x40000");
    assert_eq!(rd32(&m.bus.ram, out_base + 4), 0xD280_CAFE, "first word of queued SIF0 DMA");
    assert_eq!(rd32(&m.bus.ram, out_base + 8), 0xD280_F00D, "last word of queued SIF0 DMA");
    assert!((rd32(&m.bus.ram, out_base + 12) as i32) > 0, "ADDDRV.IRX must load after UDNL");
    assert_eq!(rd32(&m.bus.ram, out_base + 16), 0, "ADDDRV.IRX _start must return 0");
    assert_eq!(
        m.iop.read_ram32(STATE_LC_UNRESOLVED_COUNT as u32),
        0,
        "ioman@0x0101:[0x14,0x15] must resolve cleanly after UDNL"
    );
    assert_eq!(rd32(&m.iop.ram, adddrv_out), 0, "IOMAN AddDrv must succeed");
    assert_eq!(rd32(&m.iop.ram, adddrv_out + 4), 0, "IOMAN DelDrv must succeed");
    assert_eq!(rd32(&m.iop.ram, adddrv_out + 8), 0x5032_334F, "ADDDRV.IRX must complete");
}

#[test]
fn ps2_bios_padman_fno1_cmd12_returns_mod_version_and_preserves_cdvd_read_buf() {
    let mut m = Machine::new(PowerOn::default(), false);

    let entry = 0x0010_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0022_0000u32;
    let out_base = 0x0023_0000u32;
    let pkt_init = 0x0020_0000u32;
    let pkt_bind = 0x0020_0100u32;
    let pkt_call = 0x0020_0180u32;
    let payload_sio2 = 0x0020_1000u32;
    let payload_pad = 0x0020_1400u32;
    let payload_cmd12 = 0x0020_1800u32;
    let sdd_init = 0x0020_4000u32;
    let sdd_bind = 0x0020_4040u32;
    let sdd_call = 0x0020_4080u32;

    let emit_bind = |p: &mut Assembler, sid: u32| {
        p.li32(reg::T0, pkt_bind);
        p.li32(reg::T1, sid);
        p.sw(reg::T1, reg::T0, 32);
        emit_ee_sif_tx(p, sdd_bind, 1, true);
        p.li32(reg::T0, ee_rx_rend);
        p.lw(reg::T1, reg::T0, 36);
        p.lw(reg::T2, reg::T0, 40);
        p.li32(reg::T3, pkt_call);
        p.sw(reg::T1, reg::T3, 52);
        p.li32(reg::T4, sdd_call);
        p.sw(reg::T2, reg::T4, 4);
    };
    let emit_call = |p: &mut Assembler, fno: u32, src: u32, send_size: u32, recv_size: u32| {
        p.li32(reg::T0, pkt_call);
        p.li32(reg::T1, fno);
        p.sw(reg::T1, reg::T0, 32);
        p.li32(reg::T1, send_size);
        p.sw(reg::T1, reg::T0, 36);
        p.li32(reg::T1, recv_size);
        p.sw(reg::T1, reg::T0, 44);
        p.li32(reg::T2, sdd_call);
        p.li32(reg::T1, src);
        p.sw(reg::T1, reg::T2, 0);
        p.li32(reg::T1, send_size);
        p.sw(reg::T1, reg::T2, 8);
        emit_ee_sif_tx(p, sdd_call, 2, true);
    };

    let mut p = Assembler::new(entry);
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);
    emit_bind(&mut p, SID_LOADFILE);
    emit_call(&mut p, 0, payload_sio2, 512, 8);
    emit_call(&mut p, 0, payload_pad, 512, 8);
    emit_bind(&mut p, SID_PADMAN_0);
    emit_call(&mut p, 1, payload_cmd12, 128, 128);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 12);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 0);
    p.jr(reg::RA);
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("bios boot");
    let cdvd_buf_before = m.iop.read_ram32(STATE_CDVD_READ_BUF as u32);
    assert_ne!(cdvd_buf_before, 0, "CDVDFSV must allocate STATE_CDVD_READ_BUF at boot");

    let iop_recv = m.read32(0x1000_F210, m.now).0;
    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    wr(&mut m.bus.ram, pkt_init, &encode_init_pkt(0, ee_rx_rend));
    wr(
        &mut m.bus.ram,
        pkt_bind,
        &SifRpcBindPkt { rec_id: 1, pkt_addr: pkt_bind, rpc_id: 1, client: 0x0018_0000, sid: 0 }
            .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        pkt_call,
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: pkt_call,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 128,
            receive: ee_rx_reply,
            recv_size: 128,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );
    let mut sio2_pay = [0u8; 512];
    sio2_pay[8..21].copy_from_slice(b"rom0:SIO2MAN\0");
    wr(&mut m.bus.ram, payload_sio2, &sio2_pay);
    let mut pad_pay = [0u8; 512];
    pad_pay[8..20].copy_from_slice(b"rom0:PADMAN\0");
    wr(&mut m.bus.ram, payload_pad, &pad_pay);
    let mut cmd12_pay = [0u8; 128];
    cmd12_pay[0..4].copy_from_slice(&0x12u32.to_le_bytes());
    wr(&mut m.bus.ram, payload_cmd12, &cmd12_pay);
    wr(
        &mut m.bus.ram,
        sdd_init,
        &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_bind,
        &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call,
        &SifDmaTransfer { src: payload_sio2, dest: 0, size: 512, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call + 16,
        &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
    );

    let run = m.run_until_pc(exit_pc, 60, Some(300_000_000));
    assert_eq!(run.stop, StopReason::ReachedPc, "PADMAN cmd 0x12 test stalled at 0x{:08X}", run.pc);

    let ver =
        u32::from_le_bytes(m.bus.ram[out_base as usize..out_base as usize + 4].try_into().unwrap());
    assert_eq!(ver, 0x0400, "PADMAN fno=1 cmd=0x12 must return 0x0400 (major 4, minor 0)");
    assert_eq!(
        m.iop.read_ram32(STATE_CDVD_READ_BUF as u32),
        cdvd_buf_before,
        "loading rom0:PADMAN must not clobber STATE_CDVD_READ_BUF"
    );
}

#[test]
fn ps2_bios_sifcmd_iop_to_ee_blocking_rpc_yields_via_sema_to_lower_prio_server() {
    // Reproduce the Xenosaga Ep I `SSD`/`RSSD` 4-way handshake:
    // - `T_srv` (prio 10) serves IOP RPC `0x0000_0900`. On `fno = 1`, its
    //   handler wakes `T_cli` (prio 9) via `WakeupThread` BEFORE returning
    //   from the RPC callback (so `T_cli` preempts `T_srv` before `T_srv` can
    //   send `REND` back to EE).
    // - `T_cli` (prio 9) calls blocking `sceSifBindRpc` + `sceSifCallRpc` to
    //   EE server `0x0000_0901`.
    // - EE refuses to reply to `T_cli`'s `BIND` until `T_srv`'s `REND` arrives.
    // This completes only when blocking `sceSifBindRpc`/`sceSifCallRpc` yields
    // via a `thsemap` semaphore in `cd->hdr.sema_id` instead of busy-waiting.
    let iop_out = 0x001F_4200u32;
    let ee_srv_ptr = 0x0046_6000u32;
    let ee_srv_buff = 0x0024_0000u32;
    let ee_srv_cbuff = 0x0024_0100u32;

    let mut xb = IrxBuilder::new();
    let x_start = xb.asm.new_label();
    let x_srv_thread = xb.asm.new_label();
    let x_srv_fn = xb.asm.new_label();
    let x_cli_thread = xb.asm.new_label();

    let th = xb.emit_import_table(EXPORT_NAME_THBASE, 0x0102, &[0x04, 0x06, 0x14, 0x18, 0x19]);
    let imp_create_th = th[0];
    let imp_start_th = th[1];
    let imp_get_tid = th[2];
    let imp_sleep_th = th[3];
    let imp_wakeup_th = th[4];
    let sc = xb.emit_import_table(EXPORT_NAME_SIFCMD, 0x0101, &[0x0F, 0x10, 0x11, 0x13, 0x16]);
    let imp_bind_rpc = sc[0];
    let imp_call_rpc = sc[1];
    let imp_reg_rpc = sc[2];
    let imp_set_queue = sc[3];
    let imp_rpc_loop = sc[4];

    let data_cli_tid = xb.asm.here();
    xb.asm.emit(0);
    let data_qd = xb.asm.here();
    for _ in 0..8 {
        xb.asm.emit(0);
    }
    let data_sd = xb.asm.here();
    for _ in 0..20 {
        xb.asm.emit(0);
    }
    let data_srv_buf = xb.asm.here();
    for _ in 0..16 {
        xb.asm.emit(0);
    }
    let data_cd = xb.asm.here();
    for _ in 0..16 {
        xb.asm.emit(0);
    }
    let data_cli_send = xb.asm.here();
    for _ in 0..4 {
        xb.asm.emit(0);
    }
    let data_cli_recv = xb.asm.here();
    for _ in 0..4 {
        xb.asm.emit(0);
    }

    xb.asm.bind(x_start);
    xb.asm.addiu(reg::SP, reg::SP, -48);
    xb.asm.sw(reg::RA, reg::SP, 40);
    // Start `T_cli` (priority 9) first; it immediately enters `SleepThread`.
    xb.asm.li32(reg::T0, 0x0200_0000);
    xb.asm.sw(reg::T0, reg::SP, 0);
    xb.asm.sw(reg::ZERO, reg::SP, 4);
    xb.la_reloc(reg::T0, x_cli_thread);
    xb.asm.sw(reg::T0, reg::SP, 8);
    xb.asm.addiu(reg::T0, reg::ZERO, 0x800);
    xb.asm.sw(reg::T0, reg::SP, 12);
    xb.asm.addiu(reg::T0, reg::ZERO, 9);
    xb.asm.sw(reg::T0, reg::SP, 16);
    xb.asm.mov(reg::A0, reg::SP);
    xb.jal_reloc(imp_create_th);
    xb.asm.nop();
    xb.la_reloc(reg::T0, data_cli_tid);
    xb.asm.sw(reg::V0, reg::T0, 0);
    xb.asm.mov(reg::A0, reg::V0);
    xb.asm.mov(reg::A1, reg::ZERO);
    xb.jal_reloc(imp_start_th);
    xb.asm.nop();

    // Start `T_srv` (priority 10) serving `0x0000_0900`.
    xb.asm.li32(reg::T0, 0x0200_0000);
    xb.asm.sw(reg::T0, reg::SP, 0);
    xb.asm.sw(reg::ZERO, reg::SP, 4);
    xb.la_reloc(reg::T0, x_srv_thread);
    xb.asm.sw(reg::T0, reg::SP, 8);
    xb.asm.addiu(reg::T0, reg::ZERO, 0x800);
    xb.asm.sw(reg::T0, reg::SP, 12);
    xb.asm.addiu(reg::T0, reg::ZERO, 10);
    xb.asm.sw(reg::T0, reg::SP, 16);
    xb.asm.mov(reg::A0, reg::SP);
    xb.jal_reloc(imp_create_th);
    xb.asm.nop();
    xb.asm.mov(reg::A0, reg::V0);
    xb.asm.mov(reg::A1, reg::ZERO);
    xb.jal_reloc(imp_start_th);
    xb.asm.nop();

    xb.asm.mov(reg::V0, reg::ZERO);
    xb.asm.lw(reg::RA, reg::SP, 40);
    xb.asm.addiu(reg::SP, reg::SP, 48);
    xb.asm.jr(reg::RA);
    xb.asm.nop();

    // `T_srv` (prio 10): register `0x0000_0900` and enter `sceSifRpcLoop`.
    xb.asm.bind(x_srv_thread);
    xb.asm.addiu(reg::SP, reg::SP, -32);
    xb.jal_reloc(imp_get_tid);
    xb.asm.nop();
    xb.la_reloc(reg::A0, data_qd);
    xb.asm.mov(reg::A1, reg::V0);
    xb.jal_reloc(imp_set_queue);
    xb.asm.nop();
    xb.la_reloc(reg::A0, data_sd);
    xb.asm.li32(reg::A1, 0x0000_0900);
    xb.la_reloc(reg::A2, x_srv_fn);
    xb.la_reloc(reg::A3, data_srv_buf);
    xb.asm.sw(reg::ZERO, reg::SP, 16);
    xb.asm.sw(reg::ZERO, reg::SP, 20);
    xb.la_reloc(reg::T0, data_qd);
    xb.asm.sw(reg::T0, reg::SP, 24);
    xb.jal_reloc(imp_reg_rpc);
    xb.asm.nop();
    xb.la_reloc(reg::A0, data_qd);
    xb.jal_reloc(imp_rpc_loop);
    xb.asm.nop();

    // `x_srv_fn(fno, buf, size)` on `T_srv` (prio 10): wake `T_cli` (prio 9)
    // before returning, write `0xABCD_1111` into `buf[0]`, and return `buf`.
    xb.asm.bind(x_srv_fn);
    xb.asm.addiu(reg::SP, reg::SP, -24);
    xb.asm.sw(reg::S0, reg::SP, 16);
    xb.asm.sw(reg::RA, reg::SP, 20);
    xb.asm.mov(reg::S0, reg::A1);
    xb.la_reloc(reg::T0, data_cli_tid);
    xb.asm.lw(reg::A0, reg::T0, 0);
    xb.asm.nop();
    xb.jal_reloc(imp_wakeup_th);
    xb.asm.nop();
    xb.asm.li32(reg::T0, 0xABCD_1111);
    xb.asm.sw(reg::T0, reg::S0, 0);
    xb.asm.mov(reg::V0, reg::S0);
    xb.asm.lw(reg::S0, reg::SP, 16);
    xb.asm.lw(reg::RA, reg::SP, 20);
    xb.asm.addiu(reg::SP, reg::SP, 24);
    xb.asm.jr(reg::RA);
    xb.asm.nop();

    // `T_cli` (prio 9): sleep until woken by `T_srv`, then run blocking
    // `sceSifBindRpc(cd, 0x901, 0)` and `sceSifCallRpc(cd, 2, 0, ...)`.
    xb.asm.bind(x_cli_thread);
    xb.asm.addiu(reg::SP, reg::SP, -48);
    xb.jal_reloc(imp_sleep_th);
    xb.asm.nop();
    xb.asm.li32(reg::T0, iop_out);
    xb.asm.li32(reg::T1, 0x55AA_0001);
    xb.asm.sw(reg::T1, reg::T0, 0);
    xb.la_reloc(reg::A0, data_cd);
    xb.asm.li32(reg::A1, 0x0000_0901);
    xb.asm.mov(reg::A2, reg::ZERO); // mode = 0 (blocking!)
    xb.jal_reloc(imp_bind_rpc);
    xb.asm.nop();
    xb.la_reloc(reg::A0, data_cd);
    xb.asm.addiu(reg::A1, reg::ZERO, 2); // fno = 2
    xb.asm.mov(reg::A2, reg::ZERO); // mode = 0 (blocking!)
    xb.la_reloc(reg::A3, data_cli_send);
    xb.asm.addiu(reg::T0, reg::ZERO, 16);
    xb.asm.sw(reg::T0, reg::SP, 16); // ssize = 16
    xb.la_reloc(reg::T0, data_cli_recv);
    xb.asm.sw(reg::T0, reg::SP, 20); // receive
    xb.asm.addiu(reg::T0, reg::ZERO, 16);
    xb.asm.sw(reg::T0, reg::SP, 24); // rsize = 16
    xb.asm.sw(reg::ZERO, reg::SP, 28); // end_function = NULL
    xb.asm.sw(reg::ZERO, reg::SP, 32); // end_param = NULL
    xb.jal_reloc(imp_call_rpc);
    xb.asm.nop();
    xb.asm.li32(reg::T0, iop_out);
    xb.asm.li32(reg::T1, 0x55AA_0002);
    xb.asm.sw(reg::T1, reg::T0, 0);
    xb.la_reloc(reg::T2, data_cd);
    xb.asm.lw(reg::T3, reg::T2, 0x24); // cd->server
    xb.asm.nop();
    xb.asm.sw(reg::T3, reg::T0, 4);
    xb.jal_reloc(imp_sleep_th);
    xb.asm.nop();
    let xeno_irx = xb.finish_elf(x_start);

    let (iso, _) = build_synthetic_iso(&[("XENO.IRX;1", &xeno_irx)]);
    let disc = Disc::from_iso_bytes(iso).expect("synthetic ISO");

    let mut m = Machine::new(PowerOn::default(), false);
    m.attach_disc(disc);

    let entry = 0x0010_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0022_0000u32;
    let out_base = 0x0023_0000u32;
    let pkt_init = 0x0020_0000u32;
    let pkt_bind = 0x0020_0100u32;
    let pkt_call = 0x0020_0180u32;
    let pkt_ee_rend = 0x0020_0200u32;
    let payload_lf = 0x0020_1000u32;
    let payload_srv = 0x0020_1400u32;
    let sdd_init = 0x0020_4000u32;
    let sdd_bind = 0x0020_4040u32;
    let sdd_call = 0x0020_4080u32;
    let sdd_ee_rend = 0x0020_40C0u32;

    let emit_bind = |p: &mut Assembler, sid: u32| {
        p.li32(reg::T0, pkt_bind);
        p.li32(reg::T1, sid);
        p.sw(reg::T1, reg::T0, 32);
        emit_ee_sif_tx(p, sdd_bind, 1, true);
        p.li32(reg::T0, ee_rx_rend);
        p.lw(reg::T1, reg::T0, 36);
        p.lw(reg::T2, reg::T0, 40);
        p.li32(reg::T3, pkt_call);
        p.sw(reg::T1, reg::T3, 52);
        p.li32(reg::T4, sdd_call);
        p.sw(reg::T2, reg::T4, 4);
    };

    let mut p = Assembler::new(entry);
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);

    // 1. Load `cdrom0:\XENO.IRX;1` via `LOADFILE`.
    emit_bind(&mut p, SID_LOADFILE);
    p.li32(reg::T0, pkt_call);
    p.sw(reg::ZERO, reg::T0, 32);
    p.addiu(reg::T1, reg::ZERO, 512);
    p.sw(reg::T1, reg::T0, 36);
    p.addiu(reg::T1, reg::ZERO, 8);
    p.sw(reg::T1, reg::T0, 44);
    p.li32(reg::T2, sdd_call);
    p.li32(reg::T1, payload_lf);
    p.sw(reg::T1, reg::T2, 0);
    p.addiu(reg::T1, reg::ZERO, 512);
    p.sw(reg::T1, reg::T2, 8);
    emit_ee_sif_tx(&mut p, sdd_call, 2, true);

    // 2. Bind `0x0000_0900` (`T_srv`) and send `fno = 1` WITHOUT blocking inside
    //    `emit_ee_sif_tx`, so we can observe both `T_cli`'s `BIND` (`0x8000_0009`)
    //    and `T_srv`'s `REND` (`0x8000_0008`) arriving over SIF0.
    emit_bind(&mut p, 0x0000_0900);
    p.li32(reg::T0, pkt_call);
    p.addiu(reg::T1, reg::ZERO, 1);
    p.sw(reg::T1, reg::T0, 32); // fno = 1
    p.addiu(reg::T1, reg::ZERO, 16);
    p.sw(reg::T1, reg::T0, 36);
    p.addiu(reg::T1, reg::ZERO, 16);
    p.sw(reg::T1, reg::T0, 44);
    p.li32(reg::T2, sdd_call);
    p.li32(reg::T1, payload_srv);
    p.sw(reg::T1, reg::T2, 0);
    p.addiu(reg::T1, reg::ZERO, 16);
    p.sw(reg::T1, reg::T2, 8);
    // Clear D_STAT bit 5 and arm ch 5 before sending CALL.
    p.li32(reg::T0, 0xB000_E010);
    p.addiu(reg::T1, reg::ZERO, 1 << 5);
    p.sw(reg::T1, reg::T0, 0);
    p.addiu(reg::V1, reg::ZERO, 0x78);
    p.syscall();
    emit_ee_sif_tx(&mut p, sdd_call, 2, false);

    // 3. Wait until BOTH `T_cli`'s `BIND` and `T_srv`'s `REND` arrive,
    //    deliberately NOT replying to `T_cli`'s `BIND` until `T_srv`'s `REND`
    //    has arrived (matching Xenosaga's EE blocking on `T_srv`).
    p.mov(reg::S4, reg::ZERO); // saved iop_client from T_cli BIND
    p.mov(reg::S5, reg::ZERO); // got_srv_rend flag
    let wait_both = p.here();
    let got_pkt = p.here();
    p.li32(reg::T0, 0xB000_E010);
    p.lw(reg::T1, reg::T0, 0);
    p.andi(reg::T1, reg::T1, 1 << 5);
    p.beq(reg::T1, reg::ZERO, got_pkt);
    p.nop();
    p.sw(reg::T1, reg::T0, 0); // W1C D_STAT bit 5

    p.li32(reg::T2, ee_rx_rend);
    p.lw(reg::T3, reg::T2, 8); // cid
    p.lw(reg::T4, reg::T2, 28); // client
    p.addiu(reg::V1, reg::ZERO, 0x78); // re-arm ch 5 for next SIF0 packet
    p.syscall();

    let not_bind = p.new_label();
    p.li32(reg::T5, SIF_CMD_RPC_BIND);
    p.bne(reg::T3, reg::T5, not_bind);
    p.nop();
    p.mov(reg::S4, reg::T4);
    p.bind(not_bind);

    let not_rend = p.new_label();
    p.li32(reg::T5, SIF_CMD_RPC_END);
    p.bne(reg::T3, reg::T5, not_rend);
    p.nop();
    p.addiu(reg::S5, reg::ZERO, 1);
    p.bind(not_rend);

    p.beq(reg::S4, reg::ZERO, wait_both);
    p.nop();
    p.beq(reg::S5, reg::ZERO, wait_both);
    p.nop();

    // Record `T_srv`'s reply word (`0xABCD_1111`).
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 0);

    // 4. Now send EE's `REND` for `T_cli`'s `BIND` and wait for `T_cli`'s `CALL` (fno=2).
    p.li32(reg::T0, pkt_ee_rend);
    p.sw(reg::S4, reg::T0, 28); // client = T_cli cd
    p.li32(reg::T1, SIF_CMD_RPC_BIND);
    p.sw(reg::T1, reg::T0, 32); // trigger_cid = BIND
    p.li32(reg::T1, ee_srv_ptr);
    p.sw(reg::T1, reg::T0, 36);
    p.li32(reg::T1, ee_srv_buff);
    p.sw(reg::T1, reg::T0, 40);
    p.li32(reg::T1, ee_srv_cbuff);
    p.sw(reg::T1, reg::T0, 44);
    emit_ee_sif_tx(&mut p, sdd_ee_rend, 1, true);

    p.li32(reg::T2, ee_rx_rend);
    p.lw(reg::T3, reg::T2, 8); // expect SIF_CMD_RPC_CALL
    p.lw(reg::T4, reg::T2, 32); // expect fno = 2
    p.li32(reg::T5, out_base);
    p.sw(reg::T3, reg::T5, 4);
    p.sw(reg::T4, reg::T5, 8);

    // 5. Send EE's `REND` for `T_cli`'s `CALL` and spin briefly so `T_cli` wakes
    //    from `WaitSema` and writes its completion sentinel in IOP RAM.
    p.li32(reg::T0, pkt_ee_rend);
    p.sw(reg::S4, reg::T0, 28);
    p.li32(reg::T1, SIF_CMD_RPC_CALL);
    p.sw(reg::T1, reg::T0, 32);
    emit_ee_sif_tx(&mut p, sdd_ee_rend, 1, false);
    p.li32(reg::T3, 20_000);
    let wait_done = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, wait_done);
    p.nop();

    p.jr(reg::RA);
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("bios boot");

    let iop_recv = m.read32(0x1000_F210, m.now).0;
    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    wr(&mut m.bus.ram, pkt_init, &encode_init_pkt(0, ee_rx_rend));
    wr(
        &mut m.bus.ram,
        pkt_bind,
        &SifRpcBindPkt { rec_id: 1, pkt_addr: pkt_bind, rpc_id: 1, client: 0x0018_0000, sid: 0 }
            .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        pkt_call,
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: pkt_call,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 16,
            receive: ee_rx_reply,
            recv_size: 16,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );
    let mut ee_rend_raw = [0u8; 48];
    ee_rend_raw[0..16].copy_from_slice(
        &SifCmdHeader { psize: 48, dsize: 0, dest: 0, cid: SIF_CMD_RPC_END, opt: 0 }.to_bytes(),
    );
    ee_rend_raw[24..28].copy_from_slice(&1u32.to_le_bytes()); // rpc_id
    ee_rend_raw[32..36].copy_from_slice(&SIF_CMD_RPC_BIND.to_le_bytes()); // trigger_cid
    ee_rend_raw[36..40].copy_from_slice(&ee_srv_ptr.to_le_bytes());
    ee_rend_raw[40..44].copy_from_slice(&ee_srv_buff.to_le_bytes());
    ee_rend_raw[44..48].copy_from_slice(&ee_srv_cbuff.to_le_bytes());
    wr(&mut m.bus.ram, pkt_ee_rend, &ee_rend_raw);
    let mut lf_pay = [0u8; 512];
    lf_pay[8..28].copy_from_slice(b"cdrom0:\\XENO.IRX;1\0\0");
    wr(&mut m.bus.ram, payload_lf, &lf_pay);
    wr(
        &mut m.bus.ram,
        sdd_init,
        &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_bind,
        &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call,
        &SifDmaTransfer { src: payload_lf, dest: 0, size: 512, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call + 16,
        &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_ee_rend,
        &SifDmaTransfer { src: pkt_ee_rend, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );

    let run = m.run_until_pc(exit_pc, 90, Some(450_000_000));
    assert_eq!(
        run.stop,
        StopReason::ReachedPc,
        "SIFCMD blocking IOP-to-EE sema yield test stalled at 0x{:08X}",
        run.pc
    );

    let rd32 = |buf: &[u8], addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([buf[a], buf[a + 1], buf[a + 2], buf[a + 3]])
    };
    assert_eq!(rd32(&m.bus.ram, out_base), 0xABCD_1111, "T_srv must send its reply/REND");
    assert_eq!(rd32(&m.bus.ram, out_base + 4), SIF_CMD_RPC_CALL, "T_cli must advance to CALL");
    assert_eq!(rd32(&m.bus.ram, out_base + 8), 2, "T_cli CALL fno must be 2");
    assert_eq!(
        rd32(&m.iop.ram, iop_out),
        0x55AA_0002,
        "T_cli must wake from WaitSema and complete blocking CallRpc"
    );
    assert_eq!(rd32(&m.iop.ram, iop_out + 4), ee_srv_ptr, "T_cli cd->server must be populated");
}

// === HOM-3109 Wave P3-1 / Early-SDK CDVDFSV, UDNL, SIO2MAN, PADMAN ===

#[test]
fn ps2_bios_early_sdk_cdvdfsv_0596_292b_search_udnl_ver_and_padman_end_to_end() {
    // 1. Build a synthetic early-SDK `MTAP.IRX` that imports `sio2man` v0101
    //    slot `33h` as `Sio2MtapChangeSlotSet(void *func)` and passes a MIPS
    //    function pointer whose `+0x6C`/`+0x70` words hold `0x2463FFFC` (~610M).
    let iop_mtap_out = 0x001E_0400u32;
    let mut mb = IrxBuilder::new();
    let m_start = mb.asm.new_label();
    let m_cb = mb.asm.new_label();
    let sio_stubs = mb.emit_import_table(EXPORT_NAME_SIO2MAN, 0x0101, &[0x33]);
    let imp_sio_33 = sio_stubs[0];

    mb.asm.bind(m_start);
    mb.asm.addiu(reg::SP, reg::SP, -24);
    mb.asm.sw(reg::RA, reg::SP, 16);
    mb.la_reloc(reg::A0, m_cb);
    mb.jal_reloc(imp_sio_33);
    mb.asm.nop();
    mb.asm.li32(reg::T0, iop_mtap_out);
    mb.asm.li32(reg::T1, 0x3353_4F4B);
    mb.asm.sw(reg::T1, reg::T0, 0);
    mb.asm.mov(reg::V0, reg::ZERO);
    mb.asm.lw(reg::RA, reg::SP, 16);
    mb.asm.addiu(reg::SP, reg::SP, 24);
    mb.asm.jr(reg::RA);
    mb.asm.nop();

    // Callback function starting with MIPS prologue `addiu $sp, $sp, -32` (`0x27BDFFE0`),
    // padded with `0x2463FFFC` past offset `+0x74` so an unguarded `33h` transfer would spin.
    mb.asm.bind(m_cb);
    mb.asm.addiu(reg::SP, reg::SP, -32);
    mb.asm.addiu(reg::SP, reg::SP, 32);
    mb.asm.jr(reg::RA);
    mb.asm.nop();
    for _ in 0..32 {
        mb.asm.emit(0x2463_FFFC);
    }
    let mtap_irx = mb.finish_elf(m_start);

    // 2. Build an early-SDK `IOPRP20.IMG` containing `LOADFILE` and `FILEIO`
    //    entries so `UDNL` exercises `rd_mark_wildcard` and preserves `"2000"`.
    let eesync_irx = ps2_bios::iop_kernel::build_eesync_irx();
    let dummy_lf = [0u8; 16];
    let dummy_fio = [0u8; 16];
    let align16 = |n: usize| (n + 15) & !15;
    let romdir_entries: [(&str, u32); 6] = [
        ("RESET", 0),
        ("ROMDIR", 6 * 16),
        ("LOADFILE", dummy_lf.len() as u32),
        ("FILEIO", dummy_fio.len() as u32),
        ("EESYNC", eesync_irx.len() as u32),
        ("", 0),
    ];
    let mut ioprp20 = Vec::new();
    for (name, size) in romdir_entries {
        let mut rec = [0u8; 16];
        rec[..name.len()].copy_from_slice(name.as_bytes());
        rec[12..16].copy_from_slice(&size.to_le_bytes());
        ioprp20.extend_from_slice(&rec);
    }
    ioprp20.extend_from_slice(&dummy_lf);
    ioprp20.extend_from_slice(&dummy_fio);
    ioprp20.extend_from_slice(&eesync_irx);
    ioprp20.resize(align16(ioprp20.len()), 0);

    let data_blob = b"EARLY-SDK-292B!\0";
    let (iso, table) = build_synthetic_iso(&[
        ("IOPRP20.IMG;1", &ioprp20),
        ("MTAP.IRX;1", &mtap_irx),
        ("DATA.BIN;1", data_blob),
    ]);
    let data_lba = table.iter().find(|e| e.0 == "DATA.BIN;1").expect("DATA.BIN entry").1;
    let disc = Disc::from_iso_bytes(iso).expect("synthetic ISO");

    let mut m = Machine::new(PowerOn::default(), false);
    m.sio2 = ps2_sio2::Sio2::with_default_devices();
    m.attach_disc(disc);

    let entry = 0x0010_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0022_0000u32;
    let ee_cdlfile_dst = 0x0022_1000u32;
    let ee_pad_buf = 0x0022_2000u32;
    let out_base = 0x0023_0000u32;
    let pkt_init = 0x0020_0000u32;
    let pkt_reset = 0x0020_0080u32;
    let pkt_bind = 0x0020_0100u32;
    let pkt_call = 0x0020_0180u32;
    let payload_buf = 0x0020_1000u32;
    let sdd_init = 0x0020_4000u32;
    let sdd_reset = 0x0020_4040u32;
    let sdd_bind = 0x0020_4080u32;
    let sdd_call = 0x0020_40C0u32;

    let emit_bind = |p: &mut Assembler, sid: u32| {
        p.li32(reg::T0, pkt_bind);
        p.li32(reg::T1, sid);
        p.sw(reg::T1, reg::T0, 32);
        emit_ee_sif_tx(p, sdd_bind, 1, true);
        p.li32(reg::T0, ee_rx_rend);
        p.lw(reg::T1, reg::T0, 36); // server
        p.lw(reg::T2, reg::T0, 40); // buff
        p.li32(reg::T3, pkt_call);
        p.sw(reg::T1, reg::T3, 52);
        p.li32(reg::T4, sdd_call);
        p.sw(reg::T2, reg::T4, 4);
    };
    let emit_call = |p: &mut Assembler, fno: u32, send_size: u32, dma_size: u32, recv_size: u32| {
        p.li32(reg::T0, pkt_call);
        p.li32(reg::T1, fno);
        p.sw(reg::T1, reg::T0, 32);
        p.li32(reg::T1, send_size);
        p.sw(reg::T1, reg::T0, 36);
        p.li32(reg::T1, recv_size);
        p.sw(reg::T1, reg::T0, 44);
        p.li32(reg::T2, sdd_call);
        p.li32(reg::T1, dma_size);
        p.sw(reg::T1, reg::T2, 8);
        let ndesc = if dma_size > 0 { 2 } else { 1 };
        let sdd = if dma_size > 0 { sdd_call } else { sdd_call + 16 };
        emit_ee_sif_tx(p, sdd, ndesc, true);
    };

    let mut p = Assembler::new(entry);
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);

    // A. Reboot IOP with `IOPRP20.IMG` and verify `LOADFILE fno=0xFF` returns `"2000"`.
    p.li32(reg::T0, 0xB000_F230); // SMFLG
    p.li32(reg::T1, 0x0007_0000);
    p.sw(reg::T1, reg::T0, 0); // W1C
    emit_ee_sif_tx(&mut p, sdd_reset, 1, false);
    let wait_smflg = p.here();
    p.li32(reg::T0, 0xB000_F230);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, 0x0007_0000);
    p.and(reg::T1, reg::T1, reg::T2);
    p.bne(reg::T1, reg::T2, wait_smflg);
    p.nop();
    emit_ee_sif_tx(&mut p, sdd_init, 1, false);
    p.addiu(reg::T3, reg::ZERO, 2000);
    let sp_init = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, sp_init);
    p.nop();

    emit_bind(&mut p, SID_LOADFILE);
    emit_call(&mut p, 0xFF, 0, 0, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 0); // out[0] = "2000"

    // B. Load `rom0:SIO2MAN`, `rom0:PADMAN`, and `cdrom0:\MTAP.IRX;1`.
    for path in [b"rom0:SIO2MAN\0\0\0\0" as &[u8], b"rom0:PADMAN\0"] {
        p.li32(reg::T0, payload_buf);
        for (i, chunk) in path.chunks(4).enumerate() {
            p.li32(reg::T1, u32::from_le_bytes(chunk.try_into().unwrap()));
            p.sw(reg::T1, reg::T0, (i * 4) as i16);
        }
        emit_call(&mut p, 0x00, 32, 32, 16);
    }
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0); // arglen = 0
    for (i, chunk) in b"cdrom0:\\MTAP.IRX;1\0\0".chunks(4).enumerate() {
        p.li32(reg::T1, u32::from_le_bytes(chunk.try_into().unwrap()));
        p.sw(reg::T1, reg::T0, (8 + i * 4) as i16);
    }
    emit_call(&mut p, 0x00, 512, 512, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 4); // out[1] = MTAP.IRX mod id

    // C. Bind and call `CDVDFSV` `0x80000596`.
    emit_bind(&mut p, SID_CDVDFSV_0596);
    emit_call(&mut p, 1, 16, 16, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 8); // out[2] = 1

    // D. Bind and call `CDVDFSV` `0x80000597` with early-SDK 292-byte (`0x124`)
    //    wire: path `"\\DATA.BIN;1"` at `buf+32`, `ee_dest` at `buf+288`.
    emit_bind(&mut p, SID_CDVDFSV_SEARCH);
    p.li32(reg::T0, payload_buf);
    for off in (0..304i16).step_by(4) {
        p.sw(reg::ZERO, reg::T0, off);
    }
    for (i, chunk) in b"\\DATA.BIN;1\0".chunks(4).enumerate() {
        p.li32(reg::T1, u32::from_le_bytes(chunk.try_into().unwrap()));
        p.sw(reg::T1, reg::T0, (32 + i * 4) as i16);
    }
    p.li32(reg::T1, ee_cdlfile_dst);
    p.sw(reg::T1, reg::T0, 288);
    emit_call(&mut p, 0, 292, 304, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 12); // out[3] = SearchFile found (1)

    // E. Bind SDK 1.5 `PADMAN` `0x8000011F` and `0x8000010F` (also verifying
    //    IOP DMA ch 10 stayed armed after threaded `0x80000597`) and open port 0
    //    with SDK 1.5 `cmd = 0x80000100`.
    emit_bind(&mut p, SID_PADMAN_EARLY_1);
    p.li32(reg::T0, ee_rx_rend);
    p.lw(reg::T1, reg::T0, 36);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 16); // out[4] = 0x8000011F server ptr

    emit_bind(&mut p, SID_PADMAN_EARLY_0);
    p.li32(reg::T0, payload_buf);
    p.li32(reg::T1, 0x8000_0100); // SDK 1.5 PadPortOpen
    p.sw(reg::T1, reg::T0, 0);
    p.sw(reg::ZERO, reg::T0, 4); // port = 0
    p.sw(reg::ZERO, reg::T0, 8); // slot = 0
    p.sw(reg::ZERO, reg::T0, 12);
    p.li32(reg::T1, ee_pad_buf);
    p.sw(reg::T1, reg::T0, 16); // ee_buf
    emit_call(&mut p, 1, 32, 32, 32);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 12);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 20); // out[5] = PadPortOpen reply (1)

    p.jr(reg::RA);
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("bios boot");

    let iop_recv = m.read32(0x1000_F210, m.now).0;
    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    wr(&mut m.bus.ram, pkt_init, &encode_init_pkt(0, ee_rx_rend));
    let mut reset_pkt = [0u8; 96];
    reset_pkt[0..16].copy_from_slice(
        &SifCmdHeader { psize: 96, dsize: 0, dest: 0, cid: SIF_CMD_RESET, opt: 0 }.to_bytes(),
    );
    let reset_cmd = b"rom0:UDNL cdrom0:\\IOPRP20.IMG;1\0";
    reset_pkt[16..20].copy_from_slice(&(reset_cmd.len() as u32).to_le_bytes());
    reset_pkt[24..24 + reset_cmd.len()].copy_from_slice(reset_cmd);
    wr(&mut m.bus.ram, pkt_reset, &reset_pkt);
    wr(
        &mut m.bus.ram,
        pkt_bind,
        &SifRpcBindPkt { rec_id: 1, pkt_addr: pkt_bind, rpc_id: 1, client: 0x0018_0000, sid: 0 }
            .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        pkt_call,
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: pkt_call,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 16,
            receive: ee_rx_reply,
            recv_size: 16,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_init,
        &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_reset,
        &SifDmaTransfer { src: pkt_reset, dest: iop_recv, size: 96, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_bind,
        &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call,
        &SifDmaTransfer { src: payload_buf, dest: 0, size: 16, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call + 16,
        &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
    );

    let run = m.run_until_pc(exit_pc, 90, Some(450_000_000));
    assert_eq!(
        run.stop,
        StopReason::ReachedPc,
        "early-SDK Wave P3-1 test stalled at EE 0x{:08X} (IOP 0x{:08X})",
        run.pc,
        m.iop.cpu.pc,
    );

    let rd32 = |buf: &[u8], addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([buf[a], buf[a + 1], buf[a + 2], buf[a + 3]])
    };
    assert_eq!(
        rd32(&m.bus.ram, out_base),
        u32::from_le_bytes(*b"2000"),
        "post-IOPRP20 LOADFILE fno=0xFF must preserve \"2000\" instead of \"....\""
    );
    assert!((rd32(&m.bus.ram, out_base + 4) as i32) > 0, "MTAP.IRX must load cleanly");
    assert_eq!(
        rd32(&m.iop.ram, iop_mtap_out),
        0x3353_4F4B,
        "SIO2MAN 33h must return cleanly on early MTAPMAN function pointer"
    );
    assert_eq!(rd32(&m.bus.ram, out_base + 8), 1, "CDVDFSV 0x80000596 must return 1");
    assert_eq!(rd32(&m.bus.ram, out_base + 12), 1, "CDVDFSV 0x80000597 292B search must find file");
    assert_eq!(
        rd32(&m.bus.ram, ee_cdlfile_dst),
        data_lba,
        "CDVDFSV 292B search must DMA exact LBA to *(buf+288)"
    );
    assert_eq!(
        rd32(&m.bus.ram, ee_cdlfile_dst + 4),
        data_blob.len() as u32,
        "CDVDFSV 292B search must DMA exact file size to *(buf+288)"
    );
    assert_ne!(rd32(&m.bus.ram, out_base + 16), 0, "PADMAN SDK 1.5 0x8000011F must bind");
    assert_eq!(rd32(&m.bus.ram, out_base + 20), 1, "PADMAN SDK 1.5 PadPortOpen must return 1");
    assert_eq!(
        m.bus.ram[(ee_pad_buf + 0x70) as usize],
        6,
        "PADMAN SDK 1.5 PadPortOpen must DMA live DualShock 2 state (PAD_STATE_STABLE = 6)"
    );
}

#[test]
fn ps2_bios_cdvdfsv_ncmd_read_supports_non_16b_aligned_ee_destinations() {
    // 17-sector patterned blob (34,816 bytes): exercises both single-chunk and
    // multi-chunk (>15-sector) carry-buffer stitching on unaligned EE destinations.
    let total_sectors = 17usize;
    let total_bytes = total_sectors * 2048;
    let mut blob = vec![0u8; total_bytes];
    for (i, byte) in blob.iter_mut().enumerate() {
        let sec = (i / 2048) as u8;
        let off = (i % 2048) as u32;
        *byte =
            sec.wrapping_mul(37).wrapping_add((off & 0xFF) as u8).wrapping_add((off >> 8) as u8);
    }
    let (iso_bytes, lbas) = build_synthetic_iso(&[("STREAM.BIN;1", &blob)]);
    let stream_lba = lbas[0].1;
    let (_iso_path, disc) = open_temp_iso("cdvdfsv-unaligned", &iso_bytes);

    let mut m = Machine::new(PowerOn::default(), false);
    m.attach_disc(disc);

    let entry = 0x0010_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0021_0200u32;
    let pkt_init = 0x0020_0000u32;
    let pkt_bind = 0x0020_0080u32;
    let pkt_call = 0x0020_0100u32;
    let payload_buf = 0x0020_0200u32;
    let sdd_init = 0x0020_0600u32;
    let sdd_bind = 0x0020_0640u32;
    let sdd_call = 0x0020_0680u32;
    let pkt_other_rend = 0x0020_0700u32;
    let sdd_other_reply = 0x0020_0780u32;
    let out_base = 0x0022_0000u32;

    // Two unaligned EE destinations surrounded by sentinel bytes:
    // - `dst_mis8`: +8 misalignment (4B-aligned word-shift fast path, like Final Fantasy X).
    // - `dst_mis5`: +5 odd misalignment (byte-shift path across 17 sectors / 2 chunks).
    let dst_mis8_base = 0x0030_0000u32;
    let dst_mis8 = dst_mis8_base + 8;
    let dst_mis5_base = 0x0031_0000u32;
    let dst_mis5 = dst_mis5_base + 5;

    let emit_tx_wait = |p: &mut Assembler, sdd_addr: u32, count: i16, wait_rend: bool| {
        if wait_rend {
            p.li32(reg::T0, ee_rx_rend);
            p.sw(reg::ZERO, reg::T0, 8);
            p.li32(reg::T0, 0xB000_E010);
            p.addiu(reg::T1, reg::ZERO, 1 << 5);
            p.sw(reg::T1, reg::T0, 0);
            p.addiu(reg::V1, reg::ZERO, 0x78); // SifSetDChain
            p.syscall();
        }
        p.li32(reg::A0, sdd_addr);
        p.addiu(reg::A1, reg::ZERO, count);
        p.addiu(reg::V1, reg::ZERO, 0x77);
        p.syscall();
        p.mov(reg::S0, reg::V0);
        let wait_tx = p.here();
        p.mov(reg::A0, reg::S0);
        p.addiu(reg::V1, reg::ZERO, 0x76);
        p.syscall();
        p.bgez(reg::V0, wait_tx);
        p.nop();
        if wait_rend {
            let wait = p.here();
            let done = p.new_label();
            // Wait for SIF0 ch 5 completion (`D_STAT` bit 5).
            p.li32(reg::T0, 0xB000_E010);
            p.lw(reg::T1, reg::T0, 0);
            p.andi(reg::T1, reg::T1, 1 << 5);
            p.beq(reg::T1, reg::ZERO, wait);
            p.nop();
            p.sw(reg::T1, reg::T0, 0);
            // Service IOP -> EE `8000000Ch` (`OTHER_DATA`) packets issued by
            // `CDVDFSV` `SIFCMD 17h` when pulling head/tail quadwords from EE RAM.
            p.li32(reg::T0, ee_rx_rend);
            p.lw(reg::T1, reg::T0, 8);
            p.li32(reg::T2, 0x8000_000C);
            p.bne(reg::T1, reg::T2, done);
            p.nop();
            p.lw(reg::T3, reg::T0, 28); // receive (rd)
            p.lw(reg::T4, reg::T0, 32); // src (EE)
            p.lw(reg::T5, reg::T0, 36); // dest (IOP)
            p.lw(reg::T6, reg::T0, 40); // size
            p.sw(reg::ZERO, reg::T0, 8);
            // Re-arm SIF0 destination chain (`78h`) BEFORE replying to IOP.
            p.addiu(reg::V1, reg::ZERO, 0x78);
            p.syscall();
            // Populate 48-byte REND reply packet.
            p.li32(reg::T7, pkt_other_rend);
            p.addiu(reg::T8, reg::ZERO, 48);
            p.sw(reg::T8, reg::T7, 0);
            p.sw(reg::ZERO, reg::T7, 4);
            p.li32(reg::T8, 0x8000_0008); // SIF_CMD_RPC_END
            p.sw(reg::T8, reg::T7, 8);
            p.sw(reg::ZERO, reg::T7, 12);
            p.sw(reg::ZERO, reg::T7, 16);
            p.sw(reg::ZERO, reg::T7, 20);
            p.sw(reg::ZERO, reg::T7, 24);
            p.sw(reg::T3, reg::T7, 28); // receive = rd
            p.sw(reg::T2, reg::T7, 32); // trigger_cid = OTHER_DATA
            // Build 2-descriptor SIF1 batch: [data (src -> dest, size), REND (48B -> SMCOM)].
            p.li32(reg::T8, sdd_other_reply);
            p.sw(reg::T4, reg::T8, 0);
            p.sw(reg::T5, reg::T8, 4);
            p.sw(reg::T6, reg::T8, 8);
            p.sw(reg::ZERO, reg::T8, 12);
            p.sw(reg::T7, reg::T8, 16);
            p.li32(reg::T9, 0xB000_F210); // SMCOM
            p.lw(reg::T9, reg::T9, 0);
            p.sw(reg::T9, reg::T8, 20);
            p.addiu(reg::T9, reg::ZERO, 48);
            p.sw(reg::T9, reg::T8, 24);
            p.sw(reg::ZERO, reg::T8, 28);
            p.mov(reg::A0, reg::T8);
            p.addiu(reg::A1, reg::ZERO, 2);
            p.addiu(reg::V1, reg::ZERO, 0x77);
            p.syscall();
            p.mov(reg::S0, reg::V0);
            let wait_otx = p.here();
            p.mov(reg::A0, reg::S0);
            p.addiu(reg::V1, reg::ZERO, 0x76);
            p.syscall();
            p.bgez(reg::V0, wait_otx);
            p.nop();
            p.beq(reg::ZERO, reg::ZERO, wait);
            p.nop();
            p.bind(done);
        }
    };
    let emit_bind = |p: &mut Assembler, sid: u32| {
        p.li32(reg::T0, pkt_bind);
        p.li32(reg::T1, sid);
        p.sw(reg::T1, reg::T0, 32);
        emit_tx_wait(p, sdd_bind, 1, true);
        p.li32(reg::T0, ee_rx_rend);
        p.lw(reg::T1, reg::T0, 36); // server
        p.lw(reg::T2, reg::T0, 40); // buff
        p.li32(reg::T3, pkt_call);
        p.sw(reg::T1, reg::T3, 52);
        p.li32(reg::T4, sdd_call);
        p.sw(reg::T2, reg::T4, 4);
    };
    let emit_call = |p: &mut Assembler, fno: u32, send_size: u32, recv_size: u32| {
        p.li32(reg::T0, pkt_call);
        p.li32(reg::T1, fno);
        p.sw(reg::T1, reg::T0, 32);
        p.li32(reg::T1, send_size);
        p.sw(reg::T1, reg::T0, 36);
        p.li32(reg::T1, recv_size);
        p.sw(reg::T1, reg::T0, 44);
        p.li32(reg::T2, sdd_call);
        p.li32(reg::T1, send_size);
        p.sw(reg::T1, reg::T2, 8);
        emit_tx_wait(p, sdd_call, 2, true);
    };

    let mut p = Assembler::new(entry);
    emit_tx_wait(&mut p, sdd_init, 1, false);
    p.addiu(reg::T3, reg::ZERO, 4000);
    let wait_init = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, wait_init);
    p.nop();
    // Pre-seed ee_rx_reply[0..16] with non-zero sentinels to prove CdInit zeros +4/+8/+12.
    p.li32(reg::T0, ee_rx_reply);
    p.li32(reg::T1, 0xDEAD_BEEF);
    for off in [0i16, 4, 8, 12] {
        p.sw(reg::T1, reg::T0, off);
    }
    emit_bind(&mut p, SID_CDVDFSV_INIT);
    p.li32(reg::T0, payload_buf);
    p.sw(reg::ZERO, reg::T0, 0);
    emit_call(&mut p, 0, 16, 16);
    p.li32(reg::T0, ee_rx_reply);
    p.li32(reg::T2, out_base);
    for off in [0i16, 4, 8, 12] {
        p.lw(reg::T1, reg::T0, off);
        p.sw(reg::T1, reg::T2, off);
    }

    // Bind CDVDFSV N-cmd (`0x80000595`) and issue both unaligned `fno = 0x01` reads.
    emit_bind(&mut p, SID_CDVDFSV_NCMD);

    // Read 1: 2 sectors from `stream_lba` to `dst_mis8` (`+8` misaligned).
    p.li32(reg::T0, payload_buf);
    p.li32(reg::T1, stream_lba);
    p.sw(reg::T1, reg::T0, 0);
    p.addiu(reg::T1, reg::ZERO, 2);
    p.sw(reg::T1, reg::T0, 4);
    p.li32(reg::T1, dst_mis8);
    p.sw(reg::T1, reg::T0, 8);
    emit_call(&mut p, 0x01, 32, 16);

    // Read 2: 17 sectors from `stream_lba` to `dst_mis5` (`+5` odd misaligned, multi-chunk).
    p.li32(reg::T0, payload_buf);
    p.li32(reg::T1, stream_lba);
    p.sw(reg::T1, reg::T0, 0);
    p.addiu(reg::T1, reg::ZERO, total_sectors as i16);
    p.sw(reg::T1, reg::T0, 4);
    p.li32(reg::T1, dst_mis5);
    p.sw(reg::T1, reg::T0, 8);
    emit_call(&mut p, 0x01, 32, 16);

    p.jr(reg::RA);
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("bios boot");
    let iop_recv = m.read32(0x1000_F210, m.now).0;
    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    wr(&mut m.bus.ram, pkt_init, &encode_init_pkt(0, ee_rx_rend));
    wr(
        &mut m.bus.ram,
        pkt_bind,
        &SifRpcBindPkt { rec_id: 1, pkt_addr: pkt_bind, rpc_id: 1, client: 0x0018_0000, sid: 0 }
            .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        pkt_call,
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: pkt_call,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 16,
            receive: ee_rx_reply,
            recv_size: 16,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_init,
        &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_bind,
        &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call,
        &SifDmaTransfer { src: payload_buf, dest: 0, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call + 16,
        &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
    );

    // Fill head/tail guard regions around both unaligned EE destinations with distinct sentinels.
    for i in 0..8usize {
        m.bus.ram[dst_mis8_base as usize + i] = 0xA0 + i as u8;
    }
    for i in 0..8usize {
        m.bus.ram[dst_mis8 as usize + 4096 + i] = 0xB0 + i as u8;
    }
    for i in 0..5usize {
        m.bus.ram[dst_mis5_base as usize + i] = 0xC0 + i as u8;
    }
    for i in 0..11usize {
        m.bus.ram[dst_mis5 as usize + total_bytes + i] = 0xD0 + i as u8;
    }

    let run = m.run_until_pc(exit_pc, 90, Some(450_000_000));
    assert_eq!(
        run.stop,
        StopReason::ReachedPc,
        "CDVDFSV unaligned read test stalled at EE 0x{:08X} (IOP 0x{:08X})",
        run.pc,
        m.iop.cpu.pc,
    );

    let rd32 = |buf: &[u8], addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([buf[a], buf[a + 1], buf[a + 2], buf[a + 3]])
    };
    assert_eq!(rd32(&m.bus.ram, out_base), 1, "CDVDFSV Init +0 must be 1");
    assert_eq!(
        rd32(&m.bus.ram, out_base + 4),
        u32::from(ps2_cdvd::disc_type::PS2_DVD),
        "cold-boot CDVDFSV Init +4 preserves disc_type"
    );
    assert_eq!(rd32(&m.bus.ram, out_base + 8), 0, "cold-boot CDVDFSV Init +8 must be 0");
    assert_eq!(rd32(&m.bus.ram, out_base + 12), 0, "cold-boot CDVDFSV Init +12 must be 0");

    // Verify Case A (+8 misalignment, 2 sectors = 4096 bytes) + head/tail preservation.
    assert_eq!(
        &m.bus.ram[dst_mis8_base as usize..dst_mis8 as usize],
        &[0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7],
        "head bytes before +8 unaligned EE destination must be preserved"
    );
    assert_eq!(
        &m.bus.ram[dst_mis8 as usize..dst_mis8 as usize + 4096],
        &blob[..4096],
        "+8 unaligned 2-sector sceCdRead payload must match disc bytes exactly"
    );
    assert_eq!(
        &m.bus.ram[dst_mis8 as usize + 4096..dst_mis8 as usize + 4096 + 8],
        &[0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7],
        "tail bytes after +8 unaligned EE destination must be preserved"
    );

    // Verify Case B (+5 odd misalignment, 17 sectors = 34816 bytes across 2 chunks) + head/tail.
    assert_eq!(
        &m.bus.ram[dst_mis5_base as usize..dst_mis5 as usize],
        &[0xC0, 0xC1, 0xC2, 0xC3, 0xC4],
        "head bytes before +5 odd unaligned EE destination must be preserved"
    );
    assert_eq!(
        &m.bus.ram[dst_mis5 as usize..dst_mis5 as usize + total_bytes],
        &blob[..],
        "+5 odd unaligned 17-sector multi-chunk sceCdRead payload must match disc bytes exactly"
    );
    assert_eq!(
        &m.bus.ram[dst_mis5 as usize + total_bytes..dst_mis5 as usize + total_bytes + 11],
        &[0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA],
        "tail bytes after +5 odd unaligned EE destination must be preserved"
    );
}

#[test]
fn ps2_bios_loadfile_fno7_8_9_and_fileio_short_open_and_getstat() {
    // End-to-end Wave P3-4 boundary test over real SIF1/SIF0 RPC:
    // 1. FILEIO 0x80000001 fno=0xFF init + short 32-byte retail fno=0x0 open
    //    ("rom0:ROMVER", Jak and Daxter layout) + fno=0x1 close.
    // 2. FILEIO 0x80000001 fno=0xC getstat ("cdrom0:\STARTUP.XFF;1", Shadow of
    //    the Colossus layout) for both 16-byte-aligned and +4 unaligned EE buffers
    //    plus -ENOENT on a missing file.
    // 3. LOADFILE 0x80000006 fno=0x0 load ("rom0:SIO2MAN"), fno=0x9 search by name
    //    ("sio2man" -> >0, "dev9" -> -202), fno=0x7 stop -> {mod_id, 1}, and
    //    fno=0x8 unload -> mod_id (followed by -202 on second stop).
    let startup_blob = vec![0x5Au8; 2500];
    let (iso_bytes, _) = build_synthetic_iso(&[("STARTUP.XFF;1", &startup_blob)]);
    let (_iso_path, disc) = open_temp_iso("p3-4-loadfile-fileio", &iso_bytes);

    let mut m = Machine::new(PowerOn::default(), false);
    m.attach_disc(disc);

    let entry = 0x0010_0000u32;
    let ee_rx_rend = 0x0021_0000u32;
    let ee_rx_reply = 0x0021_0200u32;
    let ee_fio_intr = 0x0021_0400u32;
    let pkt_init = 0x0020_0000u32;
    let pkt_bind = 0x0020_0080u32;
    let pkt_call = 0x0020_0100u32;
    let payload_buf = 0x0020_0200u32;
    let sdd_init = 0x0020_0600u32;
    let sdd_bind = 0x0020_0640u32;
    let sdd_call = 0x0020_0680u32;
    let pkt_other_rend = 0x0020_0700u32;
    let sdd_other_reply = 0x0020_0780u32;
    let out_base = 0x0022_0000u32;

    let stat_aligned = 0x0030_0000u32;
    let stat_mis4_base = 0x0030_0100u32;
    let stat_mis4 = stat_mis4_base + 4;

    // Pre-populated request payloads in EE RAM:
    let req_fio_init = 0x0024_0000u32; // 16 B
    let req_fio_open = 0x0024_0040u32; // 32 B (Jak and Daxter trimmed packet)
    let req_fio_close = 0x0024_0080u32; // 32 B (fd patched at runtime)
    let req_fio_stat_ok = 0x0024_00C0u32; // 48 B (aligned stat)
    let req_fio_stat_mis = 0x0024_0100u32; // 48 B (+4 misaligned stat)
    let req_fio_stat_miss = 0x0024_0140u32; // 48 B (missing file)
    let req_lf_load = 0x0024_0200u32; // 512 B ("rom0:SIO2MAN")
    let req_lf_search_ok = 0x0024_0400u32; // 512 B ("sio2man")
    let req_lf_search_miss = 0x0024_0600u32; // 512 B ("dev9")
    let req_lf_stop = 0x0024_0800u32; // 512 B (mod_id patched at runtime)

    let emit_tx_wait = |p: &mut Assembler, sdd_addr: u32, count: i16, wait_rend: bool| {
        if wait_rend {
            p.li32(reg::T0, ee_rx_rend);
            p.sw(reg::ZERO, reg::T0, 8);
            p.li32(reg::T0, 0xB000_E010);
            p.addiu(reg::T1, reg::ZERO, 1 << 5);
            p.sw(reg::T1, reg::T0, 0);
            p.addiu(reg::V1, reg::ZERO, 0x78); // SifSetDChain
            p.syscall();
        }
        p.li32(reg::A0, sdd_addr);
        p.addiu(reg::A1, reg::ZERO, count);
        p.addiu(reg::V1, reg::ZERO, 0x77);
        p.syscall();
        p.mov(reg::S0, reg::V0);
        let wait_tx = p.here();
        p.mov(reg::A0, reg::S0);
        p.addiu(reg::V1, reg::ZERO, 0x76);
        p.syscall();
        p.bgez(reg::V0, wait_tx);
        p.nop();
        if wait_rend {
            let wait = p.here();
            let check_other = p.new_label();
            let done = p.new_label();
            p.li32(reg::T0, 0xB000_E010);
            p.lw(reg::T1, reg::T0, 0);
            p.andi(reg::T1, reg::T1, 1 << 5);
            p.beq(reg::T1, reg::ZERO, wait);
            p.nop();
            p.sw(reg::T1, reg::T0, 0);
            p.li32(reg::T0, ee_rx_rend);
            p.lw(reg::T1, reg::T0, 8);
            // Ignore `SIF_CMD_FIO` (`0x8000_0011`), re-arm SIF0, and wait for `REND`.
            p.li32(reg::T2, 0x8000_0011);
            p.bne(reg::T1, reg::T2, check_other);
            p.nop();
            p.sw(reg::ZERO, reg::T0, 8);
            p.addiu(reg::V1, reg::ZERO, 0x78);
            p.syscall();
            p.beq(reg::ZERO, reg::ZERO, wait);
            p.nop();
            // Service `OTHER_DATA` (`0x8000_000C`) for unaligned getstat RMW.
            p.bind(check_other);
            p.li32(reg::T2, 0x8000_000C);
            p.bne(reg::T1, reg::T2, done);
            p.nop();
            p.lw(reg::T3, reg::T0, 28);
            p.lw(reg::T4, reg::T0, 32);
            p.lw(reg::T5, reg::T0, 36);
            p.lw(reg::T6, reg::T0, 40);
            p.sw(reg::ZERO, reg::T0, 8);
            p.addiu(reg::V1, reg::ZERO, 0x78);
            p.syscall();
            p.li32(reg::T7, pkt_other_rend);
            p.addiu(reg::T8, reg::ZERO, 48);
            p.sw(reg::T8, reg::T7, 0);
            p.sw(reg::ZERO, reg::T7, 4);
            p.li32(reg::T8, 0x8000_0008);
            p.sw(reg::T8, reg::T7, 8);
            p.sw(reg::ZERO, reg::T7, 12);
            p.sw(reg::ZERO, reg::T7, 16);
            p.sw(reg::ZERO, reg::T7, 20);
            p.sw(reg::ZERO, reg::T7, 24);
            p.sw(reg::T3, reg::T7, 28);
            p.sw(reg::T2, reg::T7, 32);
            p.li32(reg::T8, sdd_other_reply);
            p.sw(reg::T4, reg::T8, 0);
            p.sw(reg::T5, reg::T8, 4);
            p.sw(reg::T6, reg::T8, 8);
            p.sw(reg::ZERO, reg::T8, 12);
            p.sw(reg::T7, reg::T8, 16);
            p.li32(reg::T9, 0xB000_F210);
            p.lw(reg::T9, reg::T9, 0);
            p.sw(reg::T9, reg::T8, 20);
            p.addiu(reg::T9, reg::ZERO, 48);
            p.sw(reg::T9, reg::T8, 24);
            p.sw(reg::ZERO, reg::T8, 28);
            p.mov(reg::A0, reg::T8);
            p.addiu(reg::A1, reg::ZERO, 2);
            p.addiu(reg::V1, reg::ZERO, 0x77);
            p.syscall();
            p.mov(reg::S0, reg::V0);
            let wait_otx = p.here();
            p.mov(reg::A0, reg::S0);
            p.addiu(reg::V1, reg::ZERO, 0x76);
            p.syscall();
            p.bgez(reg::V0, wait_otx);
            p.nop();
            p.beq(reg::ZERO, reg::ZERO, wait);
            p.nop();
            p.bind(done);
        }
    };
    let emit_bind = |p: &mut Assembler, sid: u32| {
        p.li32(reg::T0, pkt_bind);
        p.li32(reg::T1, sid);
        p.sw(reg::T1, reg::T0, 32);
        emit_tx_wait(p, sdd_bind, 1, true);
        p.li32(reg::T0, ee_rx_rend);
        p.lw(reg::T1, reg::T0, 36);
        p.lw(reg::T2, reg::T0, 40);
        p.li32(reg::T3, pkt_call);
        p.sw(reg::T1, reg::T3, 52);
        p.li32(reg::T4, sdd_call);
        p.sw(reg::T2, reg::T4, 4);
    };
    let emit_call_src =
        |p: &mut Assembler, fno: u32, src_addr: u32, send_size: u32, recv_size: u32| {
            p.li32(reg::T0, pkt_call);
            p.li32(reg::T1, fno);
            p.sw(reg::T1, reg::T0, 32);
            p.li32(reg::T1, send_size);
            p.sw(reg::T1, reg::T0, 36);
            p.li32(reg::T1, recv_size);
            p.sw(reg::T1, reg::T0, 44);
            p.li32(reg::T2, sdd_call);
            p.li32(reg::T1, src_addr);
            p.sw(reg::T1, reg::T2, 0);
            p.li32(reg::T1, (send_size + 15) & !15);
            p.sw(reg::T1, reg::T2, 8);
            emit_tx_wait(p, sdd_call, 2, true);
        };

    let mut p = Assembler::new(entry);
    emit_tx_wait(&mut p, sdd_init, 1, false);
    p.addiu(reg::T3, reg::ZERO, 4000);
    let wait_init = p.here();
    p.addiu(reg::T3, reg::T3, -1);
    p.bne(reg::T3, reg::ZERO, wait_init);
    p.nop();

    // 1. Bind FILEIO (`0x80000001`), register `ee_fio_intr` via `fno = 0xFF`.
    emit_bind(&mut p, SID_FILEIO_80000001);
    emit_call_src(&mut p, 0xFF, req_fio_init, 8, 8);
    // Short 32-byte retail `fno = 0x0` open ("rom0:ROMVER").
    emit_call_src(&mut p, 0x00, req_fio_open, 32, 4);
    p.li32(reg::T0, ee_fio_intr);
    p.lw(reg::T1, reg::T0, 16); // opened fd
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 0);
    // Retail `fno = 0x1` close using the opened fd.
    p.li32(reg::T3, req_fio_close);
    p.sw(reg::T1, reg::T3, 12);
    emit_call_src(&mut p, 0x01, req_fio_close, 20, 4);
    p.li32(reg::T0, ee_fio_intr);
    p.lw(reg::T1, reg::T0, 16);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 4);

    // 2. FILEIO `fno = 0xC` getstat (aligned, +4 misaligned, and missing).
    emit_call_src(&mut p, 0x0C, req_fio_stat_ok, 38, 4);
    p.li32(reg::T0, ee_fio_intr);
    p.lw(reg::T1, reg::T0, 16);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 8);

    emit_call_src(&mut p, 0x0C, req_fio_stat_mis, 38, 4);
    p.li32(reg::T0, ee_fio_intr);
    p.lw(reg::T1, reg::T0, 16);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 12);

    emit_call_src(&mut p, 0x0C, req_fio_stat_miss, 38, 4);
    p.li32(reg::T0, ee_fio_intr);
    p.lw(reg::T1, reg::T0, 16);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 16);

    // 3. Bind LOADFILE (`0x80000006`): load `rom0:SIO2MAN`, search by name, stop, unload.
    emit_bind(&mut p, SID_LOADFILE);
    emit_call_src(&mut p, 0x00, req_lf_load, 512, 8);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::S1, reg::T0, 0); // mod_id
    p.li32(reg::T2, out_base);
    p.sw(reg::S1, reg::T2, 20);

    emit_call_src(&mut p, 0x09, req_lf_search_ok, 512, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 24);

    emit_call_src(&mut p, 0x09, req_lf_search_miss, 512, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 28);

    // Stop loaded module (`fno = 0x7`) -> `{ mod_id, 1 }`.
    p.li32(reg::T3, req_lf_stop);
    p.sw(reg::S1, reg::T3, 0);
    emit_call_src(&mut p, 0x07, req_lf_stop, 512, 8);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.lw(reg::T4, reg::T0, 4);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 32);
    p.sw(reg::T4, reg::T2, 36);

    // Unload module (`fno = 0x8`) -> `mod_id`, then second stop -> `-202`.
    emit_call_src(&mut p, 0x08, req_lf_stop, 16, 4);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 40);

    emit_call_src(&mut p, 0x07, req_lf_stop, 512, 8);
    p.li32(reg::T0, ee_rx_reply);
    p.lw(reg::T1, reg::T0, 0);
    p.li32(reg::T2, out_base);
    p.sw(reg::T1, reg::T2, 44);

    p.jr(reg::RA);
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("bios boot");
    let iop_recv = m.read32(0x1000_F210, m.now).0;
    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    let wr32_ee = |ram: &mut [u8], addr: u32, val: u32| {
        ram[addr as usize..addr as usize + 4].copy_from_slice(&val.to_le_bytes());
    };
    wr(&mut m.bus.ram, pkt_init, &encode_init_pkt(0, ee_rx_rend));
    wr(
        &mut m.bus.ram,
        pkt_bind,
        &SifRpcBindPkt { rec_id: 1, pkt_addr: pkt_bind, rpc_id: 1, client: 0x0018_0000, sid: 0 }
            .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        pkt_call,
        &SifRpcCallPkt {
            rec_id: 2,
            pkt_addr: pkt_call,
            rpc_id: 2,
            client: 0x0018_0000,
            rpc_number: 0,
            send_size: 16,
            receive: ee_rx_reply,
            recv_size: 16,
            rmode: 0,
            server: 0,
        }
        .to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_init,
        &SifDmaTransfer { src: pkt_init, dest: iop_recv, size: 32, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_bind,
        &SifDmaTransfer { src: pkt_bind, dest: iop_recv, size: 48, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call,
        &SifDmaTransfer { src: payload_buf, dest: 0, size: 16, attr: 0 }.to_bytes(),
    );
    wr(
        &mut m.bus.ram,
        sdd_call + 16,
        &SifDmaTransfer { src: pkt_call, dest: iop_recv, size: 64, attr: 0 }.to_bytes(),
    );

    // Populate request payloads in EE RAM.
    wr32_ee(&mut m.bus.ram, req_fio_init, ee_fio_intr);
    // Jak and Daxter trimmed 32B open: [sema=5, ee_res, res_sz=4, flags=1, mode=0x400, "rom0:ROMVER\0"]
    wr32_ee(&mut m.bus.ram, req_fio_open, 5);
    wr32_ee(&mut m.bus.ram, req_fio_open + 4, 0x0023_0000);
    wr32_ee(&mut m.bus.ram, req_fio_open + 8, 4);
    wr32_ee(&mut m.bus.ram, req_fio_open + 12, 1);
    wr32_ee(&mut m.bus.ram, req_fio_open + 16, 0x400);
    wr(&mut m.bus.ram, req_fio_open + 20, b"rom0:ROMVER\0");
    // Close header.
    wr32_ee(&mut m.bus.ram, req_fio_close, 5);
    wr32_ee(&mut m.bus.ram, req_fio_close + 4, 0x0023_0000);
    wr32_ee(&mut m.bus.ram, req_fio_close + 8, 4);
    // Shadow of the Colossus getstat payloads.
    for (req, stat_dst, path) in [
        (req_fio_stat_ok, stat_aligned, b"cdrom0:\\STARTUP.XFF;1\0".as_slice()),
        (req_fio_stat_mis, stat_mis4, b"cdrom0:\\STARTUP.XFF;1\0".as_slice()),
        (req_fio_stat_miss, stat_aligned, b"cdrom0:\\MISSING.XFF;1\0".as_slice()),
    ] {
        wr32_ee(&mut m.bus.ram, req, 14);
        wr32_ee(&mut m.bus.ram, req + 4, 0x0023_0000);
        wr32_ee(&mut m.bus.ram, req + 8, 4);
        wr32_ee(&mut m.bus.ram, req + 12, stat_dst);
        wr(&mut m.bus.ram, req + 16, path);
    }
    // Guard bytes around +4 unaligned stat destination.
    wr(&mut m.bus.ram, stat_mis4_base, &[0xE1, 0xE2, 0xE3, 0xE4]);
    wr(&mut m.bus.ram, stat_mis4 + 64, &[0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8]);
    // LOADFILE payloads.
    wr(&mut m.bus.ram, req_lf_load + 8, b"rom0:SIO2MAN\0");
    wr(&mut m.bus.ram, req_lf_search_ok + 8, b"sio2man\0");
    wr(&mut m.bus.ram, req_lf_search_miss + 8, b"dev9\0");

    let run = m.run_until_pc(exit_pc, 90, Some(450_000_000));
    assert_eq!(
        run.stop,
        StopReason::ReachedPc,
        "Wave P3-4 LOADFILE/FILEIO test stalled at EE 0x{:08X} (IOP 0x{:08X})",
        run.pc,
        m.iop.cpu.pc,
    );

    let rd32 = |buf: &[u8], addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([buf[a], buf[a + 1], buf[a + 2], buf[a + 3]])
    };
    let opened_fd = rd32(&m.bus.ram, out_base) as i32;
    assert!(opened_fd >= 3, "trimmed 32B FILEIO open must return valid fd >= 3, got {opened_fd}");
    assert_eq!(rd32(&m.bus.ram, out_base + 4) as i32, 0, "FILEIO close must return 0");
    assert_eq!(rd32(&m.bus.ram, out_base + 8) as i32, 0, "aligned getstat must succeed");
    assert_eq!(rd32(&m.bus.ram, stat_aligned), 0x2124, "aligned IOStat.mode");
    assert_eq!(rd32(&m.bus.ram, stat_aligned + 8), 2500, "aligned IOStat.size");
    assert_eq!(rd32(&m.bus.ram, out_base + 12) as i32, 0, "+4 unaligned getstat must succeed");
    assert_eq!(rd32(&m.bus.ram, stat_mis4), 0x2124, "+4 unaligned IOStat.mode");
    assert_eq!(rd32(&m.bus.ram, stat_mis4 + 8), 2500, "+4 unaligned IOStat.size");
    assert_eq!(
        &m.bus.ram[stat_mis4_base as usize..stat_mis4 as usize],
        &[0xE1, 0xE2, 0xE3, 0xE4],
        "head guard bytes before +4 unaligned IOStat must be preserved"
    );
    assert_eq!(
        &m.bus.ram[(stat_mis4 + 64) as usize..(stat_mis4 + 72) as usize],
        &[0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8],
        "tail guard bytes after +4 unaligned IOStat must be preserved"
    );
    assert_eq!(rd32(&m.bus.ram, out_base + 16) as i32, -2, "missing file getstat must return -2");

    let mod_id = rd32(&m.bus.ram, out_base + 20) as i32;
    assert!(mod_id > 0, "LOADFILE fno=0x0 rom0:SIO2MAN must return positive mod_id");
    assert_eq!(
        rd32(&m.bus.ram, out_base + 24) as i32,
        mod_id,
        "LOADFILE fno=0x9 search \"sio2man\" must find loaded mod_id"
    );
    assert_eq!(
        rd32(&m.bus.ram, out_base + 28) as i32,
        -202,
        "LOADFILE fno=0x9 search \"dev9\" must return -202"
    );
    assert_eq!(rd32(&m.bus.ram, out_base + 32) as i32, mod_id, "LOADFILE fno=0x7 stop mod_id");
    assert_eq!(rd32(&m.bus.ram, out_base + 36) as i32, 1, "LOADFILE fno=0x7 stop result");
    assert_eq!(rd32(&m.bus.ram, out_base + 40) as i32, mod_id, "LOADFILE fno=0x8 unload mod_id");
    assert_eq!(
        rd32(&m.bus.ram, out_base + 44) as i32,
        -202,
        "second LOADFILE fno=0x7 stop after unload must return -202"
    );
}

#[test]
fn ps2_bios_wave_p3_5b_init_main_thread_args_and_zero_based_semaphores() {
    let entry = 0x0010_0000u32;
    let out_base = 0x0028_0000u32;
    let args_buf = 0x0028_0400u32;
    let argv_src = 0x0028_0800u32;
    let str0_src = 0x0028_0840u32;
    let str1_src = 0x0028_0880u32;
    let sema_param = 0x0028_0900u32;
    let sema_stat = 0x0028_0940u32;

    let mut p = Assembler::new(entry);
    let lbl_target = p.new_label();
    let lbl_after_target = p.new_label();

    p.beq(reg::ZERO, reg::ZERO, lbl_after_target);
    p.nop();

    // Target entered via SYSCALL 07h (`ExecPS2`).
    p.bind(lbl_target);
    let target_addr = entry + p.byte_len() as u32;
    p.mov(reg::S1, reg::RA);

    // 1. Call `3Ch` (`InitMainThread`) with explicit stack, stack_size=0, non-NULL args.
    p.li32(reg::A0, 0x0018_4000); // gp
    p.li32(reg::A1, 0x008F_F800); // stack
    p.mov(reg::A2, reg::ZERO); // stack_size = 0
    p.li32(reg::A3, args_buf); // args
    p.li32(reg::T0, 0x0010_00B8); // root
    p.addiu(reg::V1, reg::ZERO, 0x3C);
    p.syscall();
    p.li32(reg::S0, out_base);
    p.sw(reg::V0, reg::S0, 0x00); // expected 0x008F_F800 - 0x2A0

    // 2. Call `3Ch` with stack=-1, stack_size=0x10000, args=NULL.
    p.li32(reg::A0, 0x0018_4000);
    p.addiu(reg::A1, reg::ZERO, -1);
    p.li32(reg::A2, 0x0001_0000);
    p.mov(reg::A3, reg::ZERO);
    p.mov(reg::T0, reg::ZERO);
    p.addiu(reg::V1, reg::ZERO, 0x3C);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x04); // expected 0x01FF_ED60

    // 3. Allocate semaphores via `40h`: must yield 0, then 1, preserve attr/option,
    //    and reuse 0 after `41h` (`DeleteSema(0)`).
    p.li32(reg::T0, sema_param);
    p.sw(reg::ZERO, reg::T0, 0x00); // count
    p.addiu(reg::T1, reg::ZERO, 4);
    p.sw(reg::T1, reg::T0, 0x04); // max_count
    p.addiu(reg::T1, reg::ZERO, 2);
    p.sw(reg::T1, reg::T0, 0x08); // init_count
    p.sw(reg::ZERO, reg::T0, 0x0C); // wait_threads
    p.li32(reg::T1, 0x1357_2468);
    p.sw(reg::T1, reg::T0, 0x10); // attr
    p.li32(reg::T1, 0xCAFE_BABE);
    p.sw(reg::T1, reg::T0, 0x14); // option

    p.mov(reg::A0, reg::T0);
    p.addiu(reg::V1, reg::ZERO, 0x40);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x08); // sid0 == 0

    p.li32(reg::A0, sema_param);
    p.addiu(reg::V1, reg::ZERO, 0x40);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x0C); // sid1 == 1

    // ReferSemaStatus(0, sema_stat) -> 0
    p.mov(reg::A0, reg::ZERO);
    p.li32(reg::A1, sema_stat);
    p.addiu(reg::V1, reg::ZERO, 0x47);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x10); // 0

    // DeleteSema(0) -> 0, DeleteSema(0) again -> -1
    p.mov(reg::A0, reg::ZERO);
    p.addiu(reg::V1, reg::ZERO, 0x41);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x14); // 0

    p.mov(reg::A0, reg::ZERO);
    p.addiu(reg::V1, reg::ZERO, 0x41);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x18); // -1

    // CreateSema again -> reuses slot 0
    p.li32(reg::A0, sema_param);
    p.addiu(reg::V1, reg::ZERO, 0x40);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x1C); // 0

    p.li32(reg::T0, 0x5B00_0001);
    p.sw(reg::T0, reg::S0, 0x20);
    p.jr(reg::S1);
    p.nop();

    // Entry: invoke SYSCALL 07h (`ExecPS2(target_addr, 0x0018_4000, 2, argv_src)`).
    p.bind(lbl_after_target);
    p.li32(reg::A0, target_addr);
    p.li32(reg::A1, 0x0018_4000);
    p.addiu(reg::A2, reg::ZERO, 2);
    p.li32(reg::A3, argv_src);
    p.addiu(reg::V1, reg::ZERO, 0x07);
    p.syscall();
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let mut m = Machine::new(PowerOn::default(), false);
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("load elf");

    let wr = |ram: &mut [u8], addr: u32, bytes: &[u8]| {
        ram[addr as usize..addr as usize + bytes.len()].copy_from_slice(bytes);
    };
    wr(&mut m.bus.ram, str0_src, b"cdrom0:\\TEST.ELF;1\0");
    wr(&mut m.bus.ram, str1_src, b"--flag\0");
    wr(&mut m.bus.ram, argv_src, &str0_src.to_le_bytes());
    wr(&mut m.bus.ram, argv_src + 4, &str1_src.to_le_bytes());
    wr(&mut m.bus.ram, argv_src + 8, &0u32.to_le_bytes());

    let run = m.run_until_pc(exit_pc, 10, Some(50_000_000));
    assert_eq!(run.stop, StopReason::ReachedPc, "p3-5b test stalled at 0x{:08X}", run.pc);

    let rd32 = |addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([m.bus.ram[a], m.bus.ram[a + 1], m.bus.ram[a + 2], m.bus.ram[a + 3]])
    };
    assert_eq!(rd32(out_base + 0x20), 0x5B00_0001, "target ran to completion");
    assert_eq!(rd32(out_base), 0x008F_F800 - 0x2A0, "3Ch explicit stack_size=0 return");
    assert_eq!(rd32(out_base + 0x04), 0x01FF_ED60, "3Ch stack=-1 return");

    // Verify `3Ch` populated `args_buf` (`+0x00 argc`, `+0x04..+0x43 argv[16]`, `+0x44` payload).
    assert_eq!(rd32(args_buf), 2, "args->argc == 2");
    let dst_arg0 = rd32(args_buf + 4);
    let dst_arg1 = rd32(args_buf + 8);
    assert_eq!(dst_arg0, args_buf + 0x44, "args->argv[0] starts at args + 0x44");
    assert_eq!(dst_arg1, args_buf + 0x44 + 19, "args->argv[1] follows NUL-terminated argv[0]");
    assert_eq!(rd32(args_buf + 12), 0, "args->argv[2] == NULL");
    assert_eq!(read_cstr_ee(&m.bus.ram, dst_arg0), "cdrom0:\\TEST.ELF;1");
    assert_eq!(read_cstr_ee(&m.bus.ram, dst_arg1), "--flag");

    // Verify 0-based semaphore allocation, status fields, delete, and slot reuse.
    assert_eq!(rd32(out_base + 0x08), 0, "first CreateSema allocates sid 0");
    assert_eq!(rd32(out_base + 0x0C), 1, "second CreateSema allocates sid 1");
    assert_eq!(rd32(out_base + 0x10), 0, "ReferSemaStatus(0) returns 0");
    assert_eq!(rd32(sema_stat), 2, "sema count");
    assert_eq!(rd32(sema_stat + 0x04), 4, "sema max_count");
    assert_eq!(rd32(sema_stat + 0x08), 2, "sema init_count");
    assert_eq!(rd32(sema_stat + 0x10), 0x1357_2468, "sema attr preserved");
    assert_eq!(rd32(sema_stat + 0x14), 0xCAFE_BABE, "sema option preserved");
    assert_eq!(rd32(out_base + 0x14), 0, "DeleteSema(0) returns 0");
    assert_eq!(rd32(out_base + 0x18) as i32, -1, "double DeleteSema(0) returns -1");
    assert_eq!(rd32(out_base + 0x1C), 0, "CreateSema reuses freed sid 0");
}

#[test]
fn ps2_bios_wave_p3_5b_deci2call_sif_regs_and_uncached_kernel_dcache_isolation() {
    let entry = 0x0010_0000u32;
    let out_base = 0x0029_0000u32;
    // Two cached user-RAM addresses sharing DCache set index `0x400` with
    // `EE_SYSCALL_FRAME_ADDR` (`0x8001_1400`, 64-byte lines, 64 sets = 4 KB/way).
    let dcache_way0 = 0x0024_1400u32;
    let dcache_way1 = 0x0024_2400u32;

    let mut p = Assembler::new(entry);
    p.li32(reg::S0, out_base);

    // 1. Exercise `7Ch` (`Deci2Call`): open (1), close (2), req_send (3), poll (4), 0x10, 0x99.
    for (i, func) in [1i16, 1, 2, 3, 4, 0x10, 0x99].iter().enumerate() {
        p.addiu(reg::A0, reg::ZERO, *func);
        p.mov(reg::A1, reg::ZERO);
        p.addiu(reg::V1, reg::ZERO, 0x7C);
        p.syscall();
        p.sw(reg::V0, reg::S0, (i * 4) as i16);
    }

    // 2. Exercise `79h`/`7Ah` (`SifSetReg`/`SifGetReg`) software SREGs and out-of-range.
    p.li32(reg::A0, 0x8000_0002);
    p.li32(reg::A1, 0x1234_5678);
    p.addiu(reg::V1, reg::ZERO, 0x79);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x1C);

    p.li32(reg::A0, 0x8000_0002);
    p.addiu(reg::V1, reg::ZERO, 0x7A);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x20);

    p.li32(reg::A0, 0x8000_001F);
    p.li32(reg::A1, 0x9ABC_DEF0);
    p.addiu(reg::V1, reg::ZERO, 0x79);
    p.syscall();
    p.li32(reg::A0, 0x8000_001F);
    p.addiu(reg::V1, reg::ZERO, 0x7A);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x24);

    p.li32(reg::A0, 0x8000_0020);
    p.addiu(reg::V1, reg::ZERO, 0x7A);
    p.syscall();
    p.sw(reg::V0, reg::S0, 0x28); // out-of-range -> 0

    // 3. Verify uncached KSEG1 kernel data/frame accesses do not evict dirty
    //    user-RAM DCache lines colliding on set index `0x400`.
    // Flush D-cache first, zero both backing words via uncached KUSEG (`0x20xx_xxxx`),
    // then dirty both ways of set `0x400` via cached KUSEG (`0x00xx_xxxx`).
    p.mov(reg::A0, reg::ZERO);
    p.addiu(reg::V1, reg::ZERO, 0x64); // FlushCache(0)
    p.syscall();

    p.li32(reg::T0, 0x2000_0000 | dcache_way0);
    p.sw(reg::ZERO, reg::T0, 0);
    p.li32(reg::T0, 0x2000_0000 | dcache_way1);
    p.sw(reg::ZERO, reg::T0, 0);

    p.li32(reg::T0, dcache_way0);
    p.li32(reg::T1, 0xAAAA_1111);
    p.sw(reg::T1, reg::T0, 0);
    p.li32(reg::T0, dcache_way1);
    p.li32(reg::T1, 0xBBBB_2222);
    p.sw(reg::T1, reg::T0, 0);

    // Invoke several positive syscalls (`2Fh`, `4Ah`/`4Bh`, `7Ah`, `7Ch`).
    p.addiu(reg::V1, reg::ZERO, 0x2F);
    p.syscall();
    p.li32(reg::A0, out_base + 0x80);
    p.li32(reg::T1, 0x0000_2000);
    p.sw(reg::T1, reg::A0, 0);
    p.addiu(reg::V1, reg::ZERO, 0x4A);
    p.syscall();
    p.li32(reg::A0, out_base + 0x84);
    p.addiu(reg::V1, reg::ZERO, 0x4B);
    p.syscall();
    p.li32(reg::A0, 0x8000_0002);
    p.addiu(reg::V1, reg::ZERO, 0x7A);
    p.syscall();
    p.addiu(reg::A0, reg::ZERO, 3);
    p.mov(reg::A1, reg::ZERO);
    p.addiu(reg::V1, reg::ZERO, 0x7C);
    p.syscall();

    // Read physical RAM directly via uncached KUSEG (`0x20xx_xxxx`): neither
    // dirty line should have been evicted by kernel save-frame/data accesses.
    p.li32(reg::T0, 0x2000_0000 | dcache_way0);
    p.lw(reg::T1, reg::T0, 0);
    p.sw(reg::T1, reg::S0, 0x2C);
    p.li32(reg::T0, 0x2000_0000 | dcache_way1);
    p.lw(reg::T1, reg::T0, 0);
    p.sw(reg::T1, reg::S0, 0x30);

    // Flush D-cache and verify cached values now appear in physical RAM.
    p.mov(reg::A0, reg::ZERO);
    p.addiu(reg::V1, reg::ZERO, 0x64);
    p.syscall();
    p.li32(reg::T0, 0x2000_0000 | dcache_way0);
    p.lw(reg::T1, reg::T0, 0);
    p.sw(reg::T1, reg::S0, 0x34);
    p.li32(reg::T0, 0x2000_0000 | dcache_way1);
    p.lw(reg::T1, reg::T0, 0);
    p.sw(reg::T1, reg::S0, 0x38);

    p.li32(reg::T0, 0x5B00_0002);
    p.sw(reg::T0, reg::S0, 0x3C);
    // Write back all cached `out_base` writes before exiting so host `m.bus.ram` reads see them.
    p.mov(reg::A0, reg::ZERO);
    p.addiu(reg::V1, reg::ZERO, 0x64);
    p.syscall();
    p.addiu(reg::V1, reg::ZERO, 0x04);
    p.syscall();
    p.nop();

    let elf = wrap_ee_elf(entry, &p.finish());
    let mut m = Machine::new(PowerOn::default(), false);
    let (_, exit_pc) =
        m.load_elf_with_bios(&elf, PowerOn::default(), DEFAULT_SIDELOAD_SP).expect("load elf");
    // Enable EE D-cache (`COP0.Config.DCE`) to exercise KSEG1 eviction isolation.
    m.ee.cop0.config |= ps2_ee::cop0::config::DCE;

    let run = m.run_until_pc(exit_pc, 10, Some(50_000_000));
    assert_eq!(
        run.stop,
        StopReason::ReachedPc,
        "p3-5b deci2/dcache test stalled at 0x{:08X}",
        run.pc
    );

    let rd32 = |addr: u32| -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([m.bus.ram[a], m.bus.ram[a + 1], m.bus.ram[a + 2], m.bus.ram[a + 3]])
    };
    assert_eq!(rd32(out_base + 0x3C), 0x5B00_0002, "test completed");
    assert_eq!(rd32(out_base), 1, "Deci2Call(1) open handle == 1");
    assert_eq!(rd32(out_base + 0x04), 1, "Deci2Call(1) second open handle == 1");
    assert_eq!(rd32(out_base + 0x08), 0, "Deci2Call(2) close == 0");
    assert_eq!(rd32(out_base + 0x0C) as i32, -1, "Deci2Call(3) req_send == -1 (no host)");
    assert_eq!(rd32(out_base + 0x10) as i32, -1, "Deci2Call(4) poll == -1 (no host)");
    assert_eq!(rd32(out_base + 0x14) as i32, -1, "Deci2Call(0x10) == -1");
    assert_eq!(rd32(out_base + 0x18) as i32, -1, "Deci2Call(0x99) == -1");

    assert_eq!(rd32(out_base + 0x1C), 0x1234_5678, "SifSetReg(0x80000002) returns written value");
    assert_eq!(rd32(out_base + 0x20), 0x1234_5678, "SifGetReg(0x80000002) reads back value");
    assert_eq!(rd32(out_base + 0x24), 0x9ABC_DEF0, "SifGetReg(0x8000001F) reads back value");
    assert_eq!(rd32(out_base + 0x28), 0, "SifGetReg(0x80000020) out-of-range returns 0");
    assert_eq!(rd32(out_base + 0x84), 0x0000_2000, "4Ah/4Bh round-trip preserved");

    // Verify neither dirty line was evicted by positive syscalls before FlushCache(0).
    assert_eq!(rd32(out_base + 0x2C), 0, "dcache_way0 not evicted by syscalls");
    assert_eq!(rd32(out_base + 0x30), 0, "dcache_way1 not evicted by syscalls");
    assert_eq!(rd32(out_base + 0x34), 0xAAAA_1111, "dcache_way0 written back by FlushCache(0)");
    assert_eq!(rd32(out_base + 0x38), 0xBBBB_2222, "dcache_way1 written back by FlushCache(0)");
}
