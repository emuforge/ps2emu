//! Core on-demand `rom0:` MIPS I (R3000A) IRX modules loaded and called by
//! name (`docs/hw/bios.md`):
//! `SIO2MAN`, `PADMAN`, `MCMAN`, `MCSERV`, `CDVDMAN`, `CDVDFSV`, and `LIBSD`.
//!
//! Every module is assembled deterministically from Rust source into a real
//! relocatable ELF32 MIPS I IRX, packed into `ROMDIR` under its exact `rom0:`
//! name, registers its documented `41C00000h` export table and/or SIF RPC
//! server IDs, and accesses the real hardware MMIO registers and IOP DMA
//! channels of `ps2-sio2` (`1F80_8200h`), `ps2-cdvd` (`1F40_2004h` + IOP DMA
//! ch 3), and `ps2-spu2` (`1F90_0000h` + IOP DMA ch 4/7).
//!
//! Where `ps2tek` leaves RPC wire layouts or struct definitions `(todo)` or
//! unsettled (`PADMAN`, `MCSERV`, `CDVDFSV`, `Sio2Transfer`, `sceSdBatch`,
//! `sceCdRMode`), our minimal provisional contracts are explicitly marked
//! **not known** here and in `docs/hw/bios.md`.

use crate::iop_kernel::sparse_exports;
pub use crate::iop_mc::{build_mcman_irx, build_mcserv_irx};
use crate::iop_state::{
    IOP_CDVD_BASE, IOP_CDVD_SECTOR_BUF, IOP_DMA_DICR, IOP_DMA_DICR2, IOP_DMA_DMACEN,
    IOP_DMA_DMACINTEN, IOP_DMA_DPCR, IOP_DMA_DPCR2, IOP_DMA_HI_BASE, IOP_DMA_LO_BASE, IOP_DMA_SIF0,
    IOP_I_MASK, IOP_SIO2_BASE, IOP_SPU2_BASE, STATE_CDVD_CALLBACK_FN, STATE_CDVD_LOCK,
    STATE_CDVD_READ_BUF, STATE_CDVD_READ_FN, STATE_CDVD_SEARCH_FN, STATE_CDVD_STREAM_LSN,
    STATE_CDVD_YIELD_FN, STATE_INTR_DEPTH, STATE_IOP_RP_VERSION, STATE_PAD_STATE_PTR,
    STATE_REBOOT_CMD, STATE_TH_CUR_TID, emit_wait_sif0_idle,
};
use crate::irx::{
    EXPORT_NAME_CDVDMAN, EXPORT_NAME_INTRMAN, EXPORT_NAME_IOMAN, EXPORT_NAME_LIBSD,
    EXPORT_NAME_LOADCORE, EXPORT_NAME_SDRDRV, EXPORT_NAME_SIFCMD, EXPORT_NAME_SIFMAN,
    EXPORT_NAME_SIO2MAN, EXPORT_NAME_SYSMEM, EXPORT_NAME_THBASE, EXPORT_NAME_VBLANK, IrxBuilder,
};
use crate::mips::{cop0, reg};
use crate::sif_rpc::{
    SID_CDVDFSV_0596, SID_CDVDFSV_DISKREADY, SID_CDVDFSV_DISKREADY_V2, SID_CDVDFSV_INIT,
    SID_CDVDFSV_NCMD, SID_CDVDFSV_SCMD, SID_CDVDFSV_SEARCH, SID_PADMAN_0, SID_PADMAN_1,
    SID_PADMAN_EARLY_0, SID_PADMAN_EARLY_1, SID_SDRDRV,
};

/// Builds the `rom0:SIO2MAN` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP
/// SIO2MAN", "SIO2 Registers").
///
/// Registers `"sio2man"` `v0207` exports (`02h`, `04h`..`1Ah`, `30h`..`3Fh`,
/// `43h`) accessing real `ps2-sio2` hardware at `1F80_8200h` and storing
/// multitap callback hooks (`35h`..`3Ch`).
///
/// **Not known:** exact retail `Sio2Transfer` struct layout for export `19h`
/// (`docs/hw/bios.md`, provisional 20-byte struct used by our `rom0:PADMAN`
/// and `rom0:MCMAN`: `{ port (+0), len (+4), in_buf (+8), out_buf (+12),
/// recv1 (+16) }`), undocumented register offsets `0Fh`..`12h` (`UnkReg78`/
/// `UnkReg7C`), and retail `sio2man` exports `3Dh`, `3Eh`, `3Fh`, and `43h`
/// (not listed in `ps2tek`).
#[must_use]
pub fn build_sio2man_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_exit = b.asm.new_label();
    let lbl_set_ctrl = b.asm.new_label();
    let lbl_get_ctrl = b.asm.new_label();
    let lbl_get_recv1 = b.asm.new_label();
    let lbl_set_pc1 = b.asm.new_label();
    let lbl_get_pc1 = b.asm.new_label();
    let lbl_set_pc2 = b.asm.new_label();
    let lbl_get_pc2 = b.asm.new_label();
    let lbl_get_recv2 = b.asm.new_label();
    let lbl_set_reg = b.asm.new_label();
    let lbl_get_reg = b.asm.new_label();
    let lbl_get_recv3 = b.asm.new_label();
    let lbl_ret_void = b.asm.new_label();
    let lbl_ret_zero = b.asm.new_label();
    let lbl_wr_fifo = b.asm.new_label();
    let lbl_rd_fifo = b.asm.new_label();
    let lbl_set_istat = b.asm.new_label();
    let lbl_get_istat = b.asm.new_label();
    let lbl_init_xfer = b.asm.new_label();
    let lbl_start_xfer = b.asm.new_label();
    let lbl_reset_xfer = b.asm.new_label();
    let lbl_mtap_init = b.asm.new_label();
    let lbl_rm_init = b.asm.new_label();
    let lbl_unk_init = b.asm.new_label();
    let lbl_start_xfer2 = b.asm.new_label();
    let lbl_reset_xfer2 = b.asm.new_label();
    let lbl_mtap_set_change = b.asm.new_label();
    let lbl_mtap_set_max = b.asm.new_label();
    let lbl_mtap_set_max2 = b.asm.new_label();
    let lbl_mtap_set_upd = b.asm.new_label();
    let lbl_mtap_change = b.asm.new_label();
    let lbl_mtap_max = b.asm.new_label();
    let lbl_mtap_max2 = b.asm.new_label();
    let lbl_mtap_upd = b.asm.new_label();
    let lbl_unk_3d = b.asm.new_label();
    let lbl_unk_3e = b.asm.new_label();
    let lbl_unk_3f = b.asm.new_label();
    let lbl_unk_43 = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x02, lbl_exit),
        (0x04, lbl_set_ctrl),
        (0x05, lbl_get_ctrl),
        (0x06, lbl_get_recv1),
        (0x07, lbl_set_pc1),
        (0x08, lbl_get_pc1),
        (0x09, lbl_set_pc2),
        (0x0A, lbl_get_pc2),
        (0x0B, lbl_get_recv2),
        (0x0C, lbl_set_reg),
        (0x0D, lbl_get_reg),
        (0x0E, lbl_get_recv3),
        (0x0F, lbl_ret_void),
        (0x10, lbl_ret_zero),
        (0x11, lbl_ret_void),
        (0x12, lbl_ret_zero),
        (0x13, lbl_wr_fifo),
        (0x14, lbl_rd_fifo),
        (0x15, lbl_set_istat),
        (0x16, lbl_get_istat),
        (0x17, lbl_init_xfer),
        (0x18, lbl_init_xfer),
        (0x19, lbl_start_xfer),
        (0x1A, lbl_reset_xfer),
        (0x30, lbl_mtap_init),
        (0x31, lbl_rm_init),
        (0x32, lbl_unk_init),
        (0x33, lbl_start_xfer2),
        (0x34, lbl_reset_xfer2),
        (0x35, lbl_mtap_set_change),
        (0x36, lbl_mtap_set_max),
        (0x37, lbl_mtap_set_max2),
        (0x38, lbl_mtap_set_upd),
        (0x39, lbl_mtap_change),
        (0x3A, lbl_mtap_max),
        (0x3B, lbl_mtap_max2),
        (0x3C, lbl_mtap_upd),
        (0x3D, lbl_unk_3d),
        (0x3E, lbl_unk_3e),
        (0x3F, lbl_unk_3f),
        (0x43, lbl_unk_43),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_SIO2MAN, 0x0207, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];

    // Module-private multitap callback pointers (4 x 4 bytes, zero-initialized):
    // +0:  mtap_change_slot_cb (35h / 39h)
    // +4:  mtap_get_slot_max_cb (36h / 3Ah)
    // +8:  mtap_get_slot_max2_cb (37h / 3Bh)
    // +12: mtap_update_slots_cb (38h / 3Ch)
    let lbl_sio2_data = b.asm.here();
    for _ in 0..4 {
        b.asm.emit(0);
    }

    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_exit);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_ret_void);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_ret_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Direct SIO2 32-bit register helpers.
    for (lbl, off, is_write) in [
        (lbl_set_ctrl, 0x68i16, true),
        (lbl_get_ctrl, 0x68, false),
        (lbl_get_recv1, 0x6C, false),
        (lbl_get_recv2, 0x70, false),
        (lbl_get_recv3, 0x74, false),
        (lbl_set_istat, 0x80, true),
        (lbl_get_istat, 0x80, false),
    ] {
        b.asm.bind(lbl);
        b.asm.li32(reg::T0, IOP_SIO2_BASE);
        if is_write {
            b.asm.sw(reg::A0, reg::T0, off);
        } else {
            b.asm.lw(reg::V0, reg::T0, off);
            b.asm.nop();
        }
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 07h/08h SEND1 (`0x40 + idx*8`) and 09h/0Ah SEND2 (`0x44 + idx*8`).
    for (set_lbl, get_lbl, base_off) in
        [(lbl_set_pc1, lbl_get_pc1, 0x40u32), (lbl_set_pc2, lbl_get_pc2, 0x44u32)]
    {
        b.asm.bind(set_lbl);
        b.asm.andi(reg::T0, reg::A0, 3);
        b.asm.sll(reg::T0, reg::T0, 3);
        b.asm.li32(reg::T1, IOP_SIO2_BASE + base_off);
        b.asm.addu(reg::T1, reg::T1, reg::T0);
        b.asm.sw(reg::A1, reg::T1, 0);
        b.asm.jr(reg::RA);
        b.asm.nop();

        b.asm.bind(get_lbl);
        b.asm.andi(reg::T0, reg::A0, 3);
        b.asm.sll(reg::T0, reg::T0, 3);
        b.asm.li32(reg::T1, IOP_SIO2_BASE + base_off);
        b.asm.addu(reg::T1, reg::T1, reg::T0);
        b.asm.lw(reg::V0, reg::T1, 0);
        b.asm.nop();
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 0Ch/0Dh SEND3 (`0x00 + idx*4`).
    b.asm.bind(lbl_set_reg);
    b.asm.andi(reg::T0, reg::A0, 15);
    b.asm.sll(reg::T0, reg::T0, 2);
    b.asm.li32(reg::T1, IOP_SIO2_BASE);
    b.asm.addu(reg::T1, reg::T1, reg::T0);
    b.asm.sw(reg::A1, reg::T1, 0);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_get_reg);
    b.asm.andi(reg::T0, reg::A0, 15);
    b.asm.sll(reg::T0, reg::T0, 2);
    b.asm.li32(reg::T1, IOP_SIO2_BASE);
    b.asm.addu(reg::T1, reg::T1, reg::T0);
    b.asm.lw(reg::V0, reg::T1, 0);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 13h Sio2WriteDataFifo($a0 = byte) / 14h Sio2ReadDataFifo().
    b.asm.bind(lbl_wr_fifo);
    b.asm.li32(reg::T0, IOP_SIO2_BASE);
    b.asm.sb(reg::A0, reg::T0, 0x60);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_rd_fifo);
    b.asm.li32(reg::T0, IOP_SIO2_BASE);
    b.asm.lbu(reg::V0, reg::T0, 0x64);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 17h/18h Sio2PadInitTransfer / Sio2McInitTransfer: reset SIO2 FIFOs (`CTRL = 0x3BC`).
    b.asm.bind(lbl_init_xfer);
    b.asm.li32(reg::T0, IOP_SIO2_BASE);
    b.asm.addiu(reg::T1, reg::ZERO, 0x3BC);
    b.asm.sw(reg::T1, reg::T0, 0x68);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 19h Sio2StartTransfer($a0 = Sio2Transfer*):
    // Retail IOP modules (e.g. early-SDK `MTAPMAN.IRX`) pass the standard
    // 148-byte `Sio2Transfer` struct (identical to `33h` `Sio2StartTransfer2`),
    // whereas our built-in `rom0:PADMAN` and `rom0:MCMAN` pass the compact
    // 20-byte struct `{ port (+0), len (+4), in_buf (+8), out_buf (+12),
    // recv1 (+16) }`. Detect the compact struct (`port < 4`, `1 <= len <= 256`,
    // non-null IOP RAM `in_buf`/`out_buf`, `recv1 == 0`) and route all retail
    // 148-byte transfers directly to `lbl_start_xfer2`.
    // Masks IOP interrupts (COP0 Status IEc bit 0) for the duration of the
    // non-reentrant SIO2 FIFO transfer so PADMAN's VBlank IRQ cannot preempt
    // MCMAN mid-transfer, reset SIO2 FIFOs, or steal ISTAT.
    b.asm.bind(lbl_start_xfer);
    b.asm.beq(reg::A0, reg::ZERO, lbl_start_xfer2);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::A0, 0); // port (or stat6c)
    b.asm.lw(reg::T2, reg::A0, 4); // len (or port_ctrl1[0])
    b.asm.lw(reg::T3, reg::A0, 8); // in_buf (or port_ctrl1[1])
    b.asm.lw(reg::T4, reg::A0, 12); // out_buf (or port_ctrl1[2])
    b.asm.lw(reg::T5, reg::A0, 16); // recv1 (or port_ctrl1[3])
    b.asm.nop();
    b.asm.sltiu(reg::T6, reg::T1, 4);
    b.asm.beq(reg::T6, reg::ZERO, lbl_start_xfer2);
    b.asm.nop();
    b.asm.blez(reg::T2, lbl_start_xfer2);
    b.asm.nop();
    b.asm.sltiu(reg::T6, reg::T2, 257);
    b.asm.beq(reg::T6, reg::ZERO, lbl_start_xfer2);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, lbl_start_xfer2);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, lbl_start_xfer2);
    b.asm.nop();
    b.asm.li32(reg::T6, 0x0020_0000);
    b.asm.sltu(reg::T7, reg::T3, reg::T6);
    b.asm.beq(reg::T7, reg::ZERO, lbl_start_xfer2);
    b.asm.nop();
    b.asm.sltu(reg::T7, reg::T4, reg::T6);
    b.asm.beq(reg::T7, reg::ZERO, lbl_start_xfer2);
    b.asm.nop();
    b.asm.bne(reg::T5, reg::ZERO, lbl_start_xfer2);
    b.asm.nop();

    b.asm.mfc0(reg::T7, 12);
    b.asm.addiu(reg::T8, reg::ZERO, !1i16);
    b.asm.and(reg::T8, reg::T7, reg::T8);
    b.asm.mtc0(reg::T8, 12);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_SIO2_BASE);

    // Reset FIFOs & ack ISTAT.
    b.asm.addiu(reg::T5, reg::ZERO, 0x3BC);
    b.asm.sw(reg::T5, reg::T0, 0x68);
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sw(reg::T5, reg::T0, 0x80);

    // Program SEND3[0] = (port & 3) | ((len & 0x1FF) << 18), SEND3[1] = 0.
    b.asm.andi(reg::T5, reg::T1, 3);
    b.asm.andi(reg::T6, reg::T2, 0x1FF);
    b.asm.sll(reg::T6, reg::T6, 18);
    b.asm.or(reg::T5, reg::T5, reg::T6);
    b.asm.sw(reg::T5, reg::T0, 0x00);
    b.asm.sw(reg::ZERO, reg::T0, 0x04);

    // Push `len` command bytes into FIFOIN (`+0x60`).
    b.asm.mov(reg::T5, reg::T2);
    let push_loop = b.asm.here();
    let push_done = b.asm.new_label();
    b.asm.blez(reg::T5, push_done);
    b.asm.nop();
    b.asm.lbu(reg::T6, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.sb(reg::T6, reg::T0, 0x60);
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, push_loop);
    b.asm.nop();
    b.asm.bind(push_done);

    // Start transfer (`CTRL = 1`) and poll `ISTAT` bit 0 (`+0x80`).
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sw(reg::T5, reg::T0, 0x68);
    let wait_sio2 = b.asm.here();
    b.asm.lw(reg::T6, reg::T0, 0x80);
    b.asm.nop();
    b.asm.andi(reg::T6, reg::T6, 1);
    b.asm.beq(reg::T6, reg::ZERO, wait_sio2);
    b.asm.nop();
    b.asm.sw(reg::T5, reg::T0, 0x80); // W1C ISTAT

    // Record RECV1 (`+0x6C`) into `trans->recv1` (`+16`).
    b.asm.lw(reg::T6, reg::T0, 0x6C);
    b.asm.nop();
    b.asm.sw(reg::T6, reg::A0, 16);

    // Pop `len` reply bytes from FIFOOUT (`+0x64`) into `out_buf`.
    b.asm.mov(reg::T5, reg::T2);
    let pop_loop = b.asm.here();
    let pop_done = b.asm.new_label();
    b.asm.blez(reg::T5, pop_done);
    b.asm.nop();
    b.asm.lbu(reg::T6, reg::T0, 0x64);
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.sb(reg::T6, reg::T4, 0);
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, pop_loop);
    b.asm.nop();
    b.asm.bind(pop_done);

    b.asm.mtc0(reg::T7, 12);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Ah Sio2TransferReset / 34h Sio2ResetTransfer2: reset SIO2 FIFOs & ack ISTAT.
    for lbl in [lbl_reset_xfer, lbl_reset_xfer2] {
        b.asm.bind(lbl);
        b.asm.li32(reg::T0, IOP_SIO2_BASE);
        b.asm.addiu(reg::T1, reg::ZERO, 0x3BC);
        b.asm.sw(reg::T1, reg::T0, 0x68);
        b.asm.addiu(reg::T1, reg::ZERO, 1);
        b.asm.sw(reg::T1, reg::T0, 0x80);
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 30h Sio2MtapInitTransfer / 31h Sio2RmInitTransfer / 32h Sio2UnkInitTransfer.
    for lbl in [lbl_mtap_init, lbl_rm_init, lbl_unk_init] {
        b.asm.bind(lbl);
        b.asm.li32(reg::T0, IOP_SIO2_BASE);
        b.asm.addiu(reg::T1, reg::ZERO, 0x3BC);
        b.asm.sw(reg::T1, reg::T0, 0x68);
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 33h Sio2StartTransfer2($a0 = Sio2Transfer*):
    // Observed retail `Sio2Transfer` layout (148 bytes, Kingdom Hearts `xpadman`
    // PIO and Persona 4 `xmcman` DMA):
    //   +0x00: stat6c (out: RECV1)
    //   +0x04..+0x10: port_ctrl1[4] (SEND1[0..4])
    //   +0x14..+0x20: port_ctrl2[4] (SEND2[0..4])
    //   +0x24: stat70 (out: RECV2)
    //   +0x28..+0x64: regdata[16] (SEND3[0..16])
    //   +0x68: stat74 (out: RECV3)
    //   +0x6C: in_size (PIO input byte count)
    //   +0x70: out_size (PIO output byte count)
    //   +0x74: in_buf (PIO input buffer pointer)
    //   +0x78: out_buf (PIO output buffer pointer)
    //   +0x7C..+0x84: in_dma { addr, size (words/block), count (blocks) }
    //   +0x88..+0x90: out_dma { addr, size (words/block), count (blocks) }
    // Masks COP0.Status.IEc for the duration of the non-reentrant SIO2 FIFO transfer.
    b.asm.bind(lbl_start_xfer2);
    let x2_null = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, x2_null);
    b.asm.nop();
    // Early SDK 1.65 `MTAPMAN.IRX` (`IOPRP165.IMG`: Tekken Tag Tournament,
    // TimeSplitters) imports `sio2man` slot `33h` as `Sio2MtapChangeSlotSet`
    // and passes an IOP function pointer (prologue `addiu $sp, $sp, -N`,
    // `0x27BDxxxx`) instead of a 148-byte `Sio2Transfer*` struct. Detect a
    // function pointer or out-of-range PIO sizes (`> 4096`) and route to
    // `lbl_mtap_set_change` instead of spinning in `x2_pio_in_loop`.
    b.asm.lw(reg::T1, reg::A0, 0x00); // stat6c (or first instruction)
    b.asm.lw(reg::T2, reg::A0, 0x6C); // in_size
    b.asm.lw(reg::T3, reg::A0, 0x70); // out_size
    b.asm.nop();
    b.asm.srl(reg::T4, reg::T1, 16);
    b.asm.addiu(reg::T5, reg::ZERO, 0x27BD);
    b.asm.beq(reg::T4, reg::T5, lbl_mtap_set_change);
    b.asm.nop();
    b.asm.sltiu(reg::T4, reg::T2, 4097);
    b.asm.beq(reg::T4, reg::ZERO, lbl_mtap_set_change);
    b.asm.nop();
    b.asm.sltiu(reg::T4, reg::T3, 4097);
    b.asm.beq(reg::T4, reg::ZERO, lbl_mtap_set_change);
    b.asm.nop();
    b.asm.mfc0(reg::T7, 12);
    b.asm.addiu(reg::T8, reg::ZERO, !1i16);
    b.asm.and(reg::T8, reg::T7, reg::T8);
    b.asm.mtc0(reg::T8, 12);
    b.asm.nop();

    b.asm.li32(reg::T0, IOP_SIO2_BASE);
    b.asm.addiu(reg::T1, reg::ZERO, 0x3BC);
    b.asm.sw(reg::T1, reg::T0, 0x68);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T0, 0x80);

    // Program SEND1[0..4] (+0x40, +0x48, +0x50, +0x58) and SEND2[0..4] (+0x44..+0x5C).
    for i in 0..4i16 {
        b.asm.lw(reg::T1, reg::A0, 0x04 + i * 4);
        b.asm.lw(reg::T2, reg::A0, 0x14 + i * 4);
        b.asm.nop();
        b.asm.sw(reg::T1, reg::T0, 0x40 + i * 8);
        b.asm.sw(reg::T2, reg::T0, 0x44 + i * 8);
    }

    // Program SEND3[0..16] (+0x00..+0x3C) from trans + 0x28..+0x64.
    b.asm.addiu(reg::T1, reg::A0, 0x28);
    b.asm.mov(reg::T2, reg::T0);
    b.asm.addiu(reg::T3, reg::ZERO, 16);
    let x2_s3_loop = b.asm.here();
    b.asm.lw(reg::T4, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 4); // fills load-delay slot
    b.asm.sw(reg::T4, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 4);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.bne(reg::T3, reg::ZERO, x2_s3_loop);
    b.asm.nop();

    // Track total bytes pushed into FIFOIN in `$t9`.
    b.asm.mov(reg::T9, reg::ZERO);

    // 1) PIO input: `in_size` (+0x6C) bytes from `in_buf` (+0x74).
    b.asm.lw(reg::T2, reg::A0, 0x6C);
    b.asm.lw(reg::T3, reg::A0, 0x74);
    let x2_pio_in_done = b.asm.new_label();
    b.asm.nop();
    b.asm.blez(reg::T2, x2_pio_in_done);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, x2_pio_in_done);
    b.asm.nop();
    b.asm.addu(reg::T9, reg::T9, reg::T2);
    let x2_pio_in_loop = b.asm.here();
    b.asm.lbu(reg::T4, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1); // fills load-delay slot
    b.asm.sb(reg::T4, reg::T0, 0x60);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, x2_pio_in_loop);
    b.asm.nop();
    b.asm.bind(x2_pio_in_done);

    // 2) DMA input: `in_dma.count` (+0x84) blocks of `in_dma.size` (+0x80) words
    //    from `in_dma.addr` (+0x7C) pushed into FIFOIN (`+0x60`).
    b.asm.lw(reg::T3, reg::A0, 0x7C);
    b.asm.lw(reg::T4, reg::A0, 0x80);
    b.asm.lw(reg::T5, reg::A0, 0x84);
    let x2_dma_in_done = b.asm.new_label();
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, x2_dma_in_done);
    b.asm.nop();
    b.asm.blez(reg::T4, x2_dma_in_done);
    b.asm.nop();
    b.asm.blez(reg::T5, x2_dma_in_done);
    b.asm.nop();
    b.asm.sltiu(reg::T6, reg::T4, 1025);
    b.asm.beq(reg::T6, reg::ZERO, x2_dma_in_done);
    b.asm.nop();
    b.asm.sltiu(reg::T6, reg::T5, 65);
    b.asm.beq(reg::T6, reg::ZERO, x2_dma_in_done);
    b.asm.nop();
    b.asm.sll(reg::T4, reg::T4, 2); // bytes per block = words * 4
    let x2_dma_in_blk = b.asm.here();
    b.asm.mov(reg::T2, reg::T4);
    b.asm.addu(reg::T9, reg::T9, reg::T4);
    let x2_dma_in_byte = b.asm.here();
    b.asm.lbu(reg::T6, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1); // fills load-delay slot
    b.asm.sb(reg::T6, reg::T0, 0x60);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, x2_dma_in_byte);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.bne(reg::T5, reg::ZERO, x2_dma_in_blk);
    b.asm.nop();
    b.asm.bind(x2_dma_in_done);

    // Guard against hanging `ISTAT` poll when active `SEND3` descriptors
    // declare more input bytes than PIO + DMA supplied (`ps2-sio2` keeps
    // `transfer_busy` armed waiting for `SIO2in` DMA when `have < expected`).
    b.asm.addiu(reg::T1, reg::A0, 0x28);
    b.asm.addiu(reg::T2, reg::ZERO, 16);
    b.asm.mov(reg::T3, reg::ZERO); // expected total bytes
    let x2_exp_loop = b.asm.here();
    let x2_exp_done = b.asm.new_label();
    b.asm.lw(reg::T4, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 4); // fills load-delay slot
    b.asm.srl(reg::T4, reg::T4, 18);
    b.asm.andi(reg::T4, reg::T4, 0x1FF);
    b.asm.beq(reg::T4, reg::ZERO, x2_exp_done);
    b.asm.nop();
    b.asm.addu(reg::T3, reg::T3, reg::T4);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, x2_exp_loop);
    b.asm.nop();
    b.asm.bind(x2_exp_done);
    let x2_do_start = b.asm.new_label();
    let x2_skip_hw = b.asm.new_label();
    b.asm.beq(reg::T3, reg::ZERO, x2_do_start);
    b.asm.nop();
    b.asm.sltu(reg::T4, reg::T9, reg::T3); // T9 < expected?
    b.asm.bne(reg::T4, reg::ZERO, x2_skip_hw);
    b.asm.nop();

    // Start transfer (`CTRL = 1`), poll `ISTAT` bit 0, W1C `ISTAT`.
    b.asm.bind(x2_do_start);
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sw(reg::T5, reg::T0, 0x68);
    let x2_wait = b.asm.here();
    b.asm.lw(reg::T6, reg::T0, 0x80);
    b.asm.nop();
    b.asm.andi(reg::T6, reg::T6, 1);
    b.asm.beq(reg::T6, reg::ZERO, x2_wait);
    b.asm.nop();
    b.asm.sw(reg::T5, reg::T0, 0x80);

    // Record RECV1 (+0x6C -> +0x00), RECV2 (+0x70 -> +0x24), RECV3 (+0x74 -> +0x68).
    b.asm.lw(reg::T1, reg::T0, 0x6C);
    b.asm.lw(reg::T2, reg::T0, 0x70);
    b.asm.lw(reg::T3, reg::T0, 0x74);
    b.asm.nop();
    b.asm.sw(reg::T1, reg::A0, 0x00);
    b.asm.sw(reg::T2, reg::A0, 0x24);
    b.asm.sw(reg::T3, reg::A0, 0x68);

    // 3) PIO output: `out_size` (+0x70) bytes into `out_buf` (+0x78).
    b.asm.lw(reg::T2, reg::A0, 0x70);
    b.asm.lw(reg::T3, reg::A0, 0x78);
    let x2_pio_out_done = b.asm.new_label();
    b.asm.nop();
    b.asm.blez(reg::T2, x2_pio_out_done);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, x2_pio_out_done);
    b.asm.nop();
    let x2_pio_out_loop = b.asm.here();
    b.asm.lbu(reg::T4, reg::T0, 0x64);
    b.asm.addiu(reg::T2, reg::T2, -1); // fills load-delay slot
    b.asm.sb(reg::T4, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.bne(reg::T2, reg::ZERO, x2_pio_out_loop);
    b.asm.nop();
    b.asm.bind(x2_pio_out_done);

    // 4) DMA output: `out_dma.count` (+0x90) blocks of `out_dma.size` (+0x8C) words
    //    into `out_dma.addr` (+0x88) popped from FIFOOUT (`+0x64`).
    b.asm.lw(reg::T3, reg::A0, 0x88);
    b.asm.lw(reg::T4, reg::A0, 0x8C);
    b.asm.lw(reg::T5, reg::A0, 0x90);
    let x2_dma_out_done = b.asm.new_label();
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, x2_dma_out_done);
    b.asm.nop();
    b.asm.blez(reg::T4, x2_dma_out_done);
    b.asm.nop();
    b.asm.blez(reg::T5, x2_dma_out_done);
    b.asm.nop();
    b.asm.sltiu(reg::T6, reg::T4, 1025);
    b.asm.beq(reg::T6, reg::ZERO, x2_dma_out_done);
    b.asm.nop();
    b.asm.sltiu(reg::T6, reg::T5, 65);
    b.asm.beq(reg::T6, reg::ZERO, x2_dma_out_done);
    b.asm.nop();
    b.asm.sll(reg::T4, reg::T4, 2); // bytes per block = words * 4
    let x2_dma_out_blk = b.asm.here();
    b.asm.mov(reg::T2, reg::T4);
    let x2_dma_out_byte = b.asm.here();
    b.asm.lbu(reg::T6, reg::T0, 0x64);
    b.asm.addiu(reg::T2, reg::T2, -1); // fills load-delay slot
    b.asm.sb(reg::T6, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.bne(reg::T2, reg::ZERO, x2_dma_out_byte);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.bne(reg::T5, reg::ZERO, x2_dma_out_blk);
    b.asm.nop();
    b.asm.bind(x2_dma_out_done);

    let x2_restore = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, x2_restore);
    b.asm.nop();

    b.asm.bind(x2_skip_hw);
    b.asm.li32(reg::T1, 0x0001_D100);
    b.asm.sw(reg::T1, reg::A0, 0x00);
    b.asm.addiu(reg::T1, reg::ZERO, 0x000F);
    b.asm.sw(reg::T1, reg::A0, 0x24);
    b.asm.sw(reg::ZERO, reg::A0, 0x68);

    b.asm.bind(x2_restore);
    b.asm.mtc0(reg::T7, 12);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(x2_null);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 35h..38h Sio2Mtap*Set($a0 = callback): store multitap callback pointer.
    for (lbl, off) in [
        (lbl_mtap_set_change, 0i16),
        (lbl_mtap_set_max, 4),
        (lbl_mtap_set_max2, 8),
        (lbl_mtap_set_upd, 12),
    ] {
        b.asm.bind(lbl);
        b.la_reloc(reg::T0, lbl_sio2_data);
        b.asm.sw(reg::A0, reg::T0, off);
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 39h..3Ch Sio2Mtap*: tail-call registered callback if non-null, else default.
    for (lbl, off, default_ret) in [
        (lbl_mtap_change, 0i16, 0i16),
        (lbl_mtap_max, 4, 1),
        (lbl_mtap_max2, 8, 1),
        (lbl_mtap_upd, 12, 0),
    ] {
        b.asm.bind(lbl);
        b.la_reloc(reg::T0, lbl_sio2_data);
        b.asm.lw(reg::T1, reg::T0, off);
        b.asm.nop();
        let no_cb = b.asm.new_label();
        b.asm.beq(reg::T1, reg::ZERO, no_cb);
        b.asm.nop();
        b.asm.jr(reg::T1);
        b.asm.nop();
        b.asm.bind(no_cb);
        b.asm.addiu(reg::V0, reg::ZERO, default_ret);
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 3Dh/3Fh: undocumented sio2man@0x0203..0x0207 transfer-acquire/init exports
    // (not listed in `ps2tek`; observed bracketing `33h` `Sio2StartTransfer2` in
    // Kingdom Hearts and Persona 4). Reset SIO2 FIFOs and return 0; exact
    // synchronization/lock semantics remain not known.
    for lbl in [lbl_unk_3d, lbl_unk_3f] {
        b.asm.bind(lbl);
        b.asm.li32(reg::T0, IOP_SIO2_BASE);
        b.asm.addiu(reg::T1, reg::ZERO, 0x3BC);
        b.asm.sw(reg::T1, reg::T0, 0x68);
        b.asm.mov(reg::V0, reg::ZERO);
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 3Eh/43h: undocumented sio2man@0x0203..0x0207 exports (`3Eh` observed
    // immediately after `33h` as transfer-release/reset; `43h` imported by
    // Persona 4 `sio2man@0x0207`). Return 0; exact semantics remain not known.
    for lbl in [lbl_unk_3e, lbl_unk_43] {
        b.asm.bind(lbl);
        b.asm.mov(reg::V0, reg::ZERO);
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    b.finish_elf(lbl_start)
}

/// Builds the `rom0:PADMAN` relocatable ELF32 IRX (`ps2tek`, "SIF RPC System
/// Servers" `80000100h`/`80000101h`, "SIO2 Controller Commands").
///
/// Supports both:
/// - Standard `libpad` `fno == 1` RPC commands observed in retail titles
///   (`0x12` `PadGetModVersion` returning `0x0400`, `0x01` port open registering an EE 256-byte dual pad DMA
///   buffer, `0x00` port close, `0x05` info mode, `0x06` set main mode,
///   `0x0A`/`0x0B` enter/exit press mode, and actuator stubs), plus per-frame
///   `VBLANK` (`RegisterVblankHandler`) polling of real `ps2-sio2` DualShock 2
///   hardware (`43h`/`44h`/`4Fh`/`45h`/`46h`/`47h`/`4Ch`/`41h`/`42h`) and a
///   single chained SIF0 DMA delivering all open EE pad buffers each frame.
/// - Legacy `fno == 0` direct 5-byte DualShock 2 poll for unit tests.
#[must_use]
pub fn build_padman_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_rpc = b.asm.new_label();
    let lbl_vblank = b.asm.new_label();
    let sub_fill_slot = b.asm.new_label();
    let sub_kick_single = b.asm.new_label();
    let sub_apply_mode = b.asm.new_label();
    let sub_sio_cmd = b.asm.new_label();

    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04]);
    let imp_alloc = sm_stubs[0];
    let sc_stubs = b.emit_import_table(EXPORT_NAME_SIFCMD, 0x0101, &[0x11]);
    let imp_reg_rpc = sc_stubs[0];
    let sio_stubs = b.emit_import_table(EXPORT_NAME_SIO2MAN, 0x0101, &[0x19]);
    let imp_sio_xfer = sio_stubs[0];
    let vb_stubs = b.emit_import_table(EXPORT_NAME_VBLANK, 0x0101, &[0x08]);
    let imp_reg_vblank = vb_stubs[0];

    // State block layout (`0x1000` = 4096 bytes allocated via SYSMEM):
    // +0x000..+0x1FF: SID_PADMAN_0 server data + 256 B RPC buffer
    // +0x200..+0x3FF: SID_PADMAN_1 server data + 256 B RPC buffer
    // +0x400..+0x41F: 8 x u32 registered EE pad DMA buffers `(port*4 + slot)`
    // +0x420: u32 frame_counter (starts at 1)
    // +0x424: u32 ds2_init_mask (bit `port` set after DualShock 2 config)
    // +0x428..+0x429: u8[2] port_lock (default 3; updated by cmd 0x06)
    // +0x42A..+0x42B: u8[2] port_offs (default 1; updated by cmd 0x06)
    // +0x42C..+0x42D: u8[2] port_press (default 1; updated by cmd 0x0A/0x0B)
    // +0x440..+0x45F: Sio2Transfer (20 bytes)
    // +0x460..+0x47F: sio_in_buf (32 bytes)
    // +0x480..+0x49F: sio_out_buf (32 bytes)
    // +0x4A0..+0x4FF: 2 x 48-byte per-port SIO2 query metadata (`port*0x30`):
    //   +0..+5:  45h reply payload (model, nrOfModes, modeCurOffs, nrOfActuators, numActComb, 0)
    //   +8..+15: 46h act0[2..6] + act1[2..6] (8 bytes)
    //   +16..+19: 47h comb[2..6] (4 bytes)
    //   +20..+23: 4Ch modeTable[0..2] (u16[2])
    //   +24..+27: [0, buttonMask[0..3]] from 41h
    // +0x500..+0x57F: IOP ch 9 (SIF0) chain tags (up to 8 open slots x 2 tags = 128 B)
    // +0x580..+0x5FF: EE cnt DMAtag quadwords (up to 8 open slots x 16 B = 128 B)
    // +0x600..+0xDFF: 8 x 256-byte per-slot dual pad DMA staging buffers (`idx * 0x100`)
    // +0xE00..+0xFFF: SID_PADMAN_EARLY_0 (0x8000010F) server data + 256 B RPC buffer
    // +0x1000..+0x11FF: SID_PADMAN_EARLY_1 (0x8000011F) server data + 256 B RPC buffer
    const STATE_SIZE: i16 = 0x1200;
    const OFF_EE_BUFS: i16 = 0x400;
    const OFF_FRAME: i16 = 0x420;
    const OFF_DS2_MASK: i16 = 0x424;
    const OFF_PORT_LOCK: i16 = 0x428;
    const OFF_PORT_OFFS: i16 = 0x42A;
    const OFF_PORT_PRESS: i16 = 0x42C;
    const OFF_SIO_XFER: i16 = 0x440;
    const OFF_SIO_IN: i16 = 0x460;
    const OFF_SIO_OUT: i16 = 0x480;
    const OFF_PORT_META: i16 = 0x4A0;
    const PORT_META_STRIDE: i16 = 0x30;
    const OFF_DMA_TAGS: i16 = 0x500;
    const OFF_EE_TAGS: i16 = 0x580;
    const OFF_PAD_BUFS: i16 = 0x600;

    // 00h _start: allocate state block, register 80000100h/80000101h, hook VBlank.
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::S0, reg::SP, 32);
    b.asm.sw(reg::RA, reg::SP, 36);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.addiu(reg::A1, reg::ZERO, STATE_SIZE);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    let done = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, done);
    b.asm.nop();
    b.asm.mov(reg::S0, reg::V0);

    // Zero the state block.
    b.asm.mov(reg::T0, reg::S0);
    b.asm.addiu(reg::T1, reg::S0, STATE_SIZE);
    let z_state = b.asm.here();
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.bne(reg::T0, reg::T1, z_state);
    b.asm.nop();

    b.asm.sw(reg::S0, reg::ZERO, STATE_PAD_STATE_PTR);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S0, OFF_FRAME);

    for (slot_off, sid) in [
        (0i16, SID_PADMAN_0),
        (0x200i16, SID_PADMAN_1),
        (0x0E00i16, SID_PADMAN_EARLY_0),
        (0x1000i16, SID_PADMAN_EARLY_1),
    ] {
        b.asm.addiu(reg::A0, reg::S0, slot_off);
        b.asm.li32(reg::A1, sid);
        b.la_reloc(reg::A2, lbl_rpc);
        b.asm.addiu(reg::A3, reg::S0, slot_off + 0x100);
        b.asm.sw(reg::ZERO, reg::SP, 16);
        b.asm.sw(reg::ZERO, reg::SP, 20);
        b.asm.sw(reg::ZERO, reg::SP, 24);
        b.jal_reloc(imp_reg_rpc);
        b.asm.nop();
    }

    // Register VBlankStart handler via `"vblank"` `08h` (`RegisterVblankHandler`).
    b.asm.mov(reg::A0, reg::ZERO); // end_flag = 0 (VBlankStart)
    b.asm.mov(reg::A1, reg::ZERO); // priority = 0
    b.la_reloc(reg::A2, lbl_vblank);
    b.asm.mov(reg::A3, reg::S0); // arg = state ptr
    b.jal_reloc(imp_reg_vblank);
    b.asm.nop();

    b.asm.bind(done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 32);
    b.asm.lw(reg::RA, reg::SP, 36);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Per-frame VBlank poll callback: increment frame counter, poll every open
    // slot into its dedicated 256-byte staging buffer, and kick a single chained
    // IOP DMA ch 9 (SIF0) transfer covering all open slots so Port 1 is never
    // starved behind Port 0.
    b.asm.bind(lbl_vblank);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 12);
    b.asm.sw(reg::S1, reg::SP, 16);
    b.asm.sw(reg::S2, reg::SP, 20);
    b.asm.sw(reg::S3, reg::SP, 24);
    b.asm.sw(reg::RA, reg::SP, 28);
    b.asm.mov(reg::S0, reg::A0); // state ptr passed as VBlank handler arg
    let vbl_ret = b.asm.new_label();
    b.asm.beq(reg::S0, reg::ZERO, vbl_ret);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, OFF_FRAME);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::S0, OFF_FRAME);

    // Non-blocking guard: skip DMA if IOP DMA ch 9 (`SIF0`) is still active so a
    // VBlank poll never stalls `LOADCORE` or overwrites staging buffers in flight.
    b.asm.li32(reg::T0, IOP_DMA_SIF0);
    b.asm.lw(reg::T1, reg::T0, 8);
    b.asm.lui(reg::T2, 0x0100);
    b.asm.and(reg::T1, reg::T1, reg::T2);
    b.asm.bne(reg::T1, reg::ZERO, vbl_ret);
    b.asm.nop();

    b.asm.mov(reg::S1, reg::ZERO); // idx = 0..7
    b.asm.mov(reg::S2, reg::ZERO); // queued slot count
    let vbl_loop = b.asm.here();
    let vbl_next = b.asm.new_label();
    b.asm.sll(reg::T0, reg::S1, 2);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.lw(reg::S3, reg::T0, OFF_EE_BUFS);
    b.asm.nop();
    b.asm.beq(reg::S3, reg::ZERO, vbl_next);
    b.asm.nop();

    // Fill 256-byte staging buffer at `state + OFF_PAD_BUFS + idx*0x100`.
    b.asm.mov(reg::A0, reg::S1);
    b.jal_reloc(sub_fill_slot);
    b.asm.nop();

    // Append EE cnt DMAtag at `OFF_EE_TAGS + queued*16` and 2 IOP ch 9 tags at
    // `OFF_DMA_TAGS + queued*16`.
    b.asm.sll(reg::T4, reg::S2, 4); // queued * 16
    b.asm.addu(reg::T5, reg::S0, reg::T4); // base + queued*16
    b.asm.addiu(reg::T0, reg::ZERO, 16); // QWC = 256 / 16
    b.asm.sw(reg::T0, reg::T5, OFF_EE_TAGS);
    b.asm.li32(reg::T0, 0x01FF_FFF0);
    b.asm.and(reg::T0, reg::S3, reg::T0);
    b.asm.sw(reg::T0, reg::T5, OFF_EE_TAGS + 4);
    b.asm.sw(reg::ZERO, reg::T5, OFF_EE_TAGS + 8);
    b.asm.sw(reg::ZERO, reg::T5, OFF_EE_TAGS + 12);

    b.asm.li32(reg::T1, 0x001F_FFFF);
    b.asm.addiu(reg::T0, reg::T5, OFF_EE_TAGS);
    b.asm.and(reg::T0, reg::T0, reg::T1);
    b.asm.sw(reg::T0, reg::T5, OFF_DMA_TAGS);
    b.asm.addiu(reg::T0, reg::ZERO, 4);
    b.asm.sw(reg::T0, reg::T5, OFF_DMA_TAGS + 4);

    b.asm.sll(reg::T6, reg::S1, 8); // idx * 0x100
    b.asm.addu(reg::T0, reg::S0, reg::T6);
    b.asm.addiu(reg::T0, reg::T0, OFF_PAD_BUFS);
    b.asm.and(reg::T0, reg::T0, reg::T1);
    b.asm.sw(reg::T0, reg::T5, OFF_DMA_TAGS + 8);
    b.asm.addiu(reg::T0, reg::ZERO, 64);
    b.asm.sw(reg::T0, reg::T5, OFF_DMA_TAGS + 12);

    b.asm.addiu(reg::S2, reg::S2, 1);

    b.asm.bind(vbl_next);
    b.asm.addiu(reg::S1, reg::S1, 1);
    b.asm.sltiu(reg::T0, reg::S1, 8);
    b.asm.bne(reg::T0, reg::ZERO, vbl_loop);
    b.asm.nop();

    // If at least one open slot was queued, mark END=1 on the final tag and kick ch 9.
    b.asm.beq(reg::S2, reg::ZERO, vbl_ret);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::S2, -1);
    b.asm.sll(reg::T4, reg::T4, 4);
    b.asm.addu(reg::T5, reg::S0, reg::T4);
    b.asm.lw(reg::T0, reg::T5, OFF_DMA_TAGS + 8);
    b.asm.lui(reg::T2, 0x8000);
    b.asm.or(reg::T0, reg::T0, reg::T2);
    b.asm.sw(reg::T0, reg::T5, OFF_DMA_TAGS + 8);

    b.asm.li32(reg::T3, IOP_DMA_SIF0);
    b.asm.li32(reg::T1, 0x001F_FFFF);
    b.asm.addiu(reg::T0, reg::S0, OFF_DMA_TAGS);
    b.asm.and(reg::T0, reg::T0, reg::T1);
    b.asm.sw(reg::T0, reg::T3, 12); // D9_TADR
    b.asm.li32(reg::T0, 0x0100_0601); // FROM_RAM | mode 3 | START
    b.asm.sw(reg::T0, reg::T3, 8); // D9_CHCR

    b.asm.bind(vbl_ret);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.lw(reg::S0, reg::SP, 12);
    b.asm.lw(reg::S1, reg::SP, 16);
    b.asm.lw(reg::S2, reg::SP, 20);
    b.asm.lw(reg::S3, reg::SP, 24);
    b.asm.lw(reg::RA, reg::SP, 28);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper: execute one SIO2 transfer using `state + OFF_SIO_IN` / `OFF_SIO_OUT`.
    // `$a0 = port`, `$a1 = len`, `$s0 = state`. Returns `recv1` in `$v0`.
    b.asm.bind(sub_sio_cmd);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 12);
    b.asm.sw(reg::A0, reg::S0, OFF_SIO_XFER);
    b.asm.sw(reg::A1, reg::S0, OFF_SIO_XFER + 4);
    b.asm.addiu(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.sw(reg::T0, reg::S0, OFF_SIO_XFER + 8);
    b.asm.addiu(reg::T0, reg::S0, OFF_SIO_OUT);
    b.asm.sw(reg::T0, reg::S0, OFF_SIO_XFER + 12);
    b.asm.sw(reg::ZERO, reg::S0, OFF_SIO_XFER + 16);
    b.asm.addiu(reg::A0, reg::S0, OFF_SIO_XFER);
    b.jal_reloc(imp_sio_xfer);
    b.asm.nop();
    b.asm.lw(reg::V0, reg::S0, OFF_SIO_XFER + 16); // recv1
    b.asm.lw(reg::RA, reg::SP, 12);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper: apply `port_offs[port]`, `port_lock[port]`, and `port_press[port]`
    // to physical controller `$a0 = port` via `43h -> 44h -> (4Fh) -> 41h -> 43h`.
    // Preserves `$s0..$s3`; expects `$s0 = state`.
    b.asm.bind(sub_apply_mode);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S1, reg::SP, 12);
    b.asm.sw(reg::S2, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.andi(reg::S1, reg::A0, 1); // port (0 or 1)
    // Compute `port_meta = state + OFF_PORT_META + port * PORT_META_STRIDE`.
    b.asm.addiu(reg::S2, reg::S0, OFF_PORT_META);
    let am_p0 = b.asm.new_label();
    b.asm.beq(reg::S1, reg::ZERO, am_p0);
    b.asm.nop();
    b.asm.addiu(reg::S2, reg::S2, PORT_META_STRIDE);
    b.asm.bind(am_p0);

    // 1) 43h Enter config mode.
    for off in (0..12i16).step_by(4) {
        b.asm.sw(reg::ZERO, reg::S0, OFF_SIO_IN + off);
    }
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x43);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 5);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();

    // 2) 44h Set mode (`port_offs[port]`) and lock (`port_lock[port]`).
    for off in (0..12i16).step_by(4) {
        b.asm.sw(reg::ZERO, reg::S0, OFF_SIO_IN + off);
    }
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x44);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.addu(reg::T1, reg::S0, reg::S1);
    b.asm.lbu(reg::T2, reg::T1, OFF_PORT_OFFS);
    b.asm.lbu(reg::T3, reg::T1, OFF_PORT_LOCK);
    b.asm.nop();
    b.asm.sb(reg::T2, reg::S0, OFF_SIO_IN + 3);
    b.asm.sb(reg::T3, reg::S0, OFF_SIO_IN + 4);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();

    // 3) If analog (`port_offs != 0`) and pressure enabled (`port_press != 0`), send 4Fh.
    b.asm.addu(reg::T1, reg::S0, reg::S1);
    b.asm.lbu(reg::T2, reg::T1, OFF_PORT_OFFS);
    b.asm.lbu(reg::T3, reg::T1, OFF_PORT_PRESS);
    b.asm.nop();
    let skip_4f = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, skip_4f);
    b.asm.nop();
    b.asm.beq(reg::T3, reg::ZERO, skip_4f);
    b.asm.nop();
    for off in (0..12i16).step_by(4) {
        b.asm.sw(reg::ZERO, reg::S0, OFF_SIO_IN + off);
    }
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x4F);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.addiu(reg::T0, reg::ZERO, 0xFF);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 4);
    b.asm.addiu(reg::T0, reg::ZERO, 0x03);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 5);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();
    b.asm.bind(skip_4f);

    // 4) 41h Query Masked Mode -> update `port_meta + 24..28`.
    for off in (0..12i16).step_by(4) {
        b.asm.sw(reg::ZERO, reg::S0, OFF_SIO_IN + off);
    }
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x41);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();
    b.asm.sb(reg::ZERO, reg::S2, 24);
    for i in 0..3i16 {
        b.asm.lbu(reg::T0, reg::S0, OFF_SIO_OUT + 3 + i);
        b.asm.nop();
        b.asm.sb(reg::T0, reg::S2, 25 + i);
    }

    // 5) 43h Exit config mode.
    for off in (0..12i16).step_by(4) {
        b.asm.sw(reg::ZERO, reg::S0, OFF_SIO_IN + off);
    }
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x43);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.addiu(reg::T0, reg::ZERO, 0x5A);
    for off in 4..9i16 {
        b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + off);
    }
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();

    b.asm.lw(reg::S1, reg::SP, 12);
    b.asm.lw(reg::S2, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Poll `(port, slot)` at `$a0 = idx (0..7)` and fill its 256-byte staging
    // buffer at `state + OFF_PAD_BUFS + idx*0x100` (128 B + mirrored 128 B with
    // `frame + 1`). Does NOT touch IOP DMA ch 9.
    b.asm.bind(sub_fill_slot);
    b.asm.addiu(reg::SP, reg::SP, -36);
    b.asm.sw(reg::S0, reg::SP, 12);
    b.asm.sw(reg::S1, reg::SP, 16);
    b.asm.sw(reg::S2, reg::SP, 20);
    b.asm.sw(reg::S3, reg::SP, 24);
    b.asm.sw(reg::S4, reg::SP, 28);
    b.asm.sw(reg::RA, reg::SP, 32);

    b.asm.lw(reg::S0, reg::ZERO, STATE_PAD_STATE_PTR);
    b.asm.andi(reg::S1, reg::A0, 7);
    let fill_ret = b.asm.new_label();
    b.asm.beq(reg::S0, reg::ZERO, fill_ret);
    b.asm.nop();

    // `$s2 = state + OFF_PAD_BUFS + idx*0x100` (128 B half 0; half 1 at +0x80).
    b.asm.sll(reg::T0, reg::S1, 8);
    b.asm.addu(reg::S2, reg::S0, reg::T0);
    b.asm.addiu(reg::S2, reg::S2, OFF_PAD_BUFS);

    // Zero 128-byte staging buffer at `$s2`.
    b.asm.mov(reg::T0, reg::S2);
    b.asm.addiu(reg::T1, reg::S2, 0x80);
    let z_dma = b.asm.here();
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.bne(reg::T0, reg::T1, z_dma);
    b.asm.nop();

    // Only slot 0 has a physical controller port (no multitap); slots 1..3 report disconnected.
    let poll_disconn = b.asm.new_label();
    let poll_mirror = b.asm.new_label();
    b.asm.andi(reg::T0, reg::S1, 3); // slot
    b.asm.bne(reg::T0, reg::ZERO, poll_disconn);
    b.asm.nop();
    b.asm.srl(reg::S3, reg::S1, 2); // port (0 or 1)

    // `$s4 = state + OFF_PORT_META + port * PORT_META_STRIDE`.
    b.asm.addiu(reg::S4, reg::S0, OFF_PORT_META);
    let meta_p0 = b.asm.new_label();
    b.asm.beq(reg::S3, reg::ZERO, meta_p0);
    b.asm.nop();
    b.asm.addiu(reg::S4, reg::S4, PORT_META_STRIDE);
    b.asm.bind(meta_p0);

    // If DualShock 2 analog+pressure mode and hardware metadata have not been
    // initialized yet on this port, probe with 42h and configure/query via SIO2.
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sllv(reg::T1, reg::T0, reg::S3); // bit = 1 << port
    b.asm.lw(reg::T2, reg::S0, OFF_DS2_MASK);
    b.asm.nop();
    b.asm.and(reg::T3, reg::T2, reg::T1);
    let skip_ds2_init = b.asm.new_label();
    b.asm.bne(reg::T3, reg::ZERO, skip_ds2_init);
    b.asm.nop();

    // Clear 32-byte sio_in_buf and probe 5-byte 42h.
    for off in (0..24i16).step_by(4) {
        b.asm.sw(reg::ZERO, reg::S0, OFF_SIO_IN + off);
    }
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x42);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 5);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();
    b.asm.li32(reg::T0, 0x0000_1100);
    b.asm.bne(reg::V0, reg::T0, poll_disconn);
    b.asm.nop();

    // Initialize default port config (`offs=1, lock=3, press=1`).
    b.asm.addu(reg::T1, reg::S0, reg::S3);
    b.asm.addiu(reg::T0, reg::ZERO, 3);
    b.asm.sb(reg::T0, reg::T1, OFF_PORT_LOCK);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sb(reg::T0, reg::T1, OFF_PORT_OFFS);
    b.asm.sb(reg::T0, reg::T1, OFF_PORT_PRESS);

    // 1) 43h Enter config mode.
    b.asm.addiu(reg::T0, reg::ZERO, 0x43);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 5);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();

    // 2) 44h Set analog mode + lock: [0x01, 0x44, 0x00, 0x01, 0x03, 0, 0, 0, 0].
    b.asm.addiu(reg::T0, reg::ZERO, 0x44);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.addiu(reg::T0, reg::ZERO, 0x03);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 4);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();

    // 3) 4Fh Enable pressure bytes: [0x01, 0x4F, 0x00, 0xFF, 0xFF, 0x03, 0, 0, 0].
    b.asm.addiu(reg::T0, reg::ZERO, 0x4F);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.addiu(reg::T0, reg::ZERO, 0xFF);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 4);
    b.asm.addiu(reg::T0, reg::ZERO, 0x03);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 5);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();

    // 4) 45h Query Model and Mode -> `port_meta[0..6]`.
    for off in (0..12i16).step_by(4) {
        b.asm.sw(reg::ZERO, reg::S0, OFF_SIO_IN + off);
    }
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x45);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();
    for i in 0..6i16 {
        b.asm.lbu(reg::T0, reg::S0, OFF_SIO_OUT + 3 + i);
        b.asm.nop();
        b.asm.sb(reg::T0, reg::S4, i);
    }

    // 5) 46h Query Act 0 and Act 1 -> `port_meta[8..16]`.
    b.asm.addiu(reg::T0, reg::ZERO, 0x46);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();
    for i in 0..4i16 {
        b.asm.lbu(reg::T0, reg::S0, OFF_SIO_OUT + 5 + i);
        b.asm.nop();
        b.asm.sb(reg::T0, reg::S4, 8 + i);
    }
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();
    for i in 0..4i16 {
        b.asm.lbu(reg::T0, reg::S0, OFF_SIO_OUT + 5 + i);
        b.asm.nop();
        b.asm.sb(reg::T0, reg::S4, 12 + i);
    }

    // 6) 47h Query Comb -> `port_meta[16..20]`.
    b.asm.addiu(reg::T0, reg::ZERO, 0x47);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();
    for i in 0..4i16 {
        b.asm.lbu(reg::T0, reg::S0, OFF_SIO_OUT + 5 + i);
        b.asm.nop();
        b.asm.sb(reg::T0, reg::S4, 16 + i);
    }

    // 7) 4Ch Query Mode 0 and 1 -> `port_meta[20..24]` as `u16[2]`.
    b.asm.addiu(reg::T0, reg::ZERO, 0x4C);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();
    b.asm.lbu(reg::T0, reg::S0, OFF_SIO_OUT + 6);
    b.asm.nop();
    b.asm.sh(reg::T0, reg::S4, 20);
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();
    b.asm.lbu(reg::T0, reg::S0, OFF_SIO_OUT + 6);
    b.asm.nop();
    b.asm.sh(reg::T0, reg::S4, 22);

    // 8) 41h Query Masked Mode -> `port_meta[24..28]`.
    b.asm.addiu(reg::T0, reg::ZERO, 0x41);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();
    b.asm.sb(reg::ZERO, reg::S4, 24);
    for i in 0..3i16 {
        b.asm.lbu(reg::T0, reg::S0, OFF_SIO_OUT + 3 + i);
        b.asm.nop();
        b.asm.sb(reg::T0, reg::S4, 25 + i);
    }

    // 9) 43h Exit config mode: [0x01, 0x43, 0x00, 0x00, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A].
    b.asm.addiu(reg::T0, reg::ZERO, 0x43);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 3);
    b.asm.addiu(reg::T0, reg::ZERO, 0x5A);
    for off in 4..9i16 {
        b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + off);
    }
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();

    // Mark port initialized in `ds2_init_mask`.
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sllv(reg::T1, reg::T0, reg::S3);
    b.asm.lw(reg::T2, reg::S0, OFF_DS2_MASK);
    b.asm.nop();
    b.asm.or(reg::T2, reg::T2, reg::T1);
    b.asm.sw(reg::T2, reg::S0, OFF_DS2_MASK);

    b.asm.bind(skip_ds2_init);
    // Poll 21-byte 42h Read Data (`[0x01, 0x42, 0, ...]`).
    for off in (0..24i16).step_by(4) {
        b.asm.sw(reg::ZERO, reg::S0, OFF_SIO_IN + off);
    }
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x42);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.mov(reg::A0, reg::S3);
    b.asm.addiu(reg::A1, reg::ZERO, 21);
    b.jal_reloc(sub_sio_cmd);
    b.asm.nop();

    b.asm.li32(reg::T0, 0x0000_1100);
    let pad_connected = b.asm.new_label();
    b.asm.beq(reg::V0, reg::T0, pad_connected);
    b.asm.nop();
    // Port disconnected: clear its `ds2_init_mask` bit so reconnect re-initializes it.
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sllv(reg::T1, reg::T0, reg::S3);
    b.asm.nor(reg::T1, reg::T1, reg::ZERO);
    b.asm.lw(reg::T2, reg::S0, OFF_DS2_MASK);
    b.asm.nop();
    b.asm.and(reg::T2, reg::T2, reg::T1);
    b.asm.sw(reg::T2, reg::S0, OFF_DS2_MASK);
    b.asm.beq(reg::ZERO, reg::ZERO, poll_disconn);
    b.asm.nop();

    // Populate connected 128-byte pad DMA struct at `$s2`:
    // +0x00 ok(u8), +0x01 mode(u8), +0x02..+0x13 18B SIO2 42h payload, +0x1F 0x5A,
    // +0x28..+0x2E actAlign(6B)+size(6), +0x30..+0x37 actData (46h),
    // +0x40..+0x43 combData (47h), +0x50..+0x53 modeTable (4Ch),
    // +0x58 frame(u32), +0x60 length(u32=32), +0x64 modeConfig(u8=2),
    // +0x65 modeCurId(u8), +0x66 model(u8, 45h), +0x67 buttonDataReady(u8=1),
    // +0x68 nrOfModes(u8, 45h), +0x69 modeCurOffs(u8), +0x6A nrOfActuators(u8, 45h),
    // +0x6B numActComb(u8, 45h), +0x6C val_c6(u8=1), +0x6D mode(u8), +0x6E modeLock(u8),
    // +0x70 state(u8=6), +0x71 reqState(u8=0), +0x72 ok(u8=1), +0x78..+0x7B buttonInfo(41h).
    b.asm.bind(pad_connected);
    b.asm.sb(reg::ZERO, reg::S2, 0); // data status ok = 0
    b.asm.lbu(reg::T0, reg::S0, OFF_SIO_OUT + 1); // mode byte (0x79 / 0x73 / 0x41)
    b.asm.nop();
    b.asm.sb(reg::T0, reg::S2, 1);
    b.asm.sb(reg::T0, reg::S2, 0x65); // modeCurId
    // Copy 18 bytes (`out[3..21]` -> `dma0[2..20]`: buttons, sticks, 12 pressures).
    b.asm.addiu(reg::T1, reg::S0, OFF_SIO_OUT + 3);
    b.asm.addiu(reg::T2, reg::S2, 2);
    b.asm.addiu(reg::T3, reg::ZERO, 18);
    let cp_btn = b.asm.here();
    b.asm.lbu(reg::T4, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.sb(reg::T4, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.bne(reg::T3, reg::ZERO, cp_btn);
    b.asm.nop();

    b.asm.addiu(reg::T0, reg::ZERO, 0x5A);
    b.asm.sb(reg::T0, reg::S2, 0x1F);

    // Default rumble alignment map `[0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF]` + size `6`.
    b.asm.li32(reg::T0, 0xFFFF_0100);
    b.asm.sw(reg::T0, reg::S2, 0x28);
    b.asm.li32(reg::T0, 0x0006_FFFF);
    b.asm.sw(reg::T0, reg::S2, 0x2C);

    // Copy queried 46h actData (8 B), 47h combData (4 B), 4Ch modeTable (4 B), 41h mask (4 B).
    b.asm.lw(reg::T0, reg::S4, 8);
    b.asm.lw(reg::T1, reg::S4, 12);
    b.asm.lw(reg::T2, reg::S4, 16);
    b.asm.lw(reg::T3, reg::S4, 20);
    b.asm.lw(reg::T4, reg::S4, 24);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S2, 0x30);
    b.asm.sw(reg::T1, reg::S2, 0x34);
    b.asm.sw(reg::T2, reg::S2, 0x40);
    b.asm.sw(reg::T3, reg::S2, 0x50);
    b.asm.sw(reg::T4, reg::S2, 0x78);

    b.asm.lw(reg::T0, reg::S0, OFF_FRAME);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S2, 0x58); // frame
    b.asm.addiu(reg::T0, reg::ZERO, 32);
    b.asm.sw(reg::T0, reg::S2, 0x60); // length = 32
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.sb(reg::T0, reg::S2, 0x64); // modeConfig = 2 (DualShock 2 configured)
    b.asm.lbu(reg::T0, reg::S4, 0); // model from 45h (3 = DualShock 2)
    b.asm.lbu(reg::T1, reg::S4, 1); // nrOfModes from 45h (2)
    b.asm.lbu(reg::T2, reg::S4, 3); // nrOfActuators from 45h (2)
    b.asm.lbu(reg::T3, reg::S4, 4); // numActComb from 45h (1)
    b.asm.nop();
    b.asm.sb(reg::T0, reg::S2, 0x66); // model
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sb(reg::T0, reg::S2, 0x67); // buttonDataReady = 1
    b.asm.sb(reg::T1, reg::S2, 0x68); // nrOfModes
    b.asm.addu(reg::T4, reg::S0, reg::S3);
    b.asm.lbu(reg::T5, reg::T4, OFF_PORT_OFFS);
    b.asm.lbu(reg::T6, reg::T4, OFF_PORT_LOCK);
    b.asm.nop();
    b.asm.sb(reg::T5, reg::S2, 0x69); // modeCurOffs
    b.asm.sb(reg::T2, reg::S2, 0x6A); // nrOfActuators
    b.asm.sb(reg::T3, reg::S2, 0x6B); // numActComb
    b.asm.sb(reg::T0, reg::S2, 0x6C); // val_c6 = 1
    b.asm.sb(reg::T5, reg::S2, 0x6D); // mode
    b.asm.sb(reg::T6, reg::S2, 0x6E); // modeLock
    b.asm.addiu(reg::T1, reg::ZERO, 6);
    b.asm.sb(reg::T1, reg::S2, 0x70); // state = PAD_STATE_STABLE (6)
    b.asm.sb(reg::ZERO, reg::S2, 0x71); // reqState = PAD_RSTAT_COMPLETE (0)
    b.asm.sb(reg::T0, reg::S2, 0x72); // ok = 1
    b.asm.beq(reg::ZERO, reg::ZERO, poll_mirror);
    b.asm.nop();

    // Disconnected slot template.
    b.asm.bind(poll_disconn);
    b.asm.addiu(reg::T0, reg::ZERO, 0xFF);
    b.asm.sb(reg::T0, reg::S2, 0);
    b.asm.sb(reg::T0, reg::S2, 2);
    b.asm.sb(reg::T0, reg::S2, 3);
    b.asm.addiu(reg::T0, reg::ZERO, 0x80);
    for off in 4..8i16 {
        b.asm.sb(reg::T0, reg::S2, off);
    }
    b.asm.lw(reg::T0, reg::S0, OFF_FRAME);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S2, 0x58); // frame
    b.asm.sw(reg::ZERO, reg::S2, 0x60); // length = 0
    b.asm.sb(reg::ZERO, reg::S2, 0x70); // state = PAD_STATE_DISCONN (0)
    b.asm.sb(reg::ZERO, reg::S2, 0x71); // reqState = 0
    b.asm.sb(reg::ZERO, reg::S2, 0x72); // ok = 0

    // Mirror 128 bytes into second half (`$s2 + 0x80`) with `frame + 1`.
    b.asm.bind(poll_mirror);
    b.asm.mov(reg::T0, reg::S2);
    b.asm.addiu(reg::T1, reg::S2, 0x80);
    b.asm.addiu(reg::T2, reg::ZERO, 32);
    let cp_half = b.asm.here();
    b.asm.lw(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.sw(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 4);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, cp_half);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S2, 0x80 + 0x58);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::S2, 0x80 + 0x58);

    b.asm.bind(fill_ret);
    b.asm.lw(reg::S0, reg::SP, 12);
    b.asm.lw(reg::S1, reg::SP, 16);
    b.asm.lw(reg::S2, reg::SP, 20);
    b.asm.lw(reg::S3, reg::SP, 24);
    b.asm.lw(reg::S4, reg::SP, 28);
    b.asm.lw(reg::RA, reg::SP, 32);
    b.asm.addiu(reg::SP, reg::SP, 36);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Immediate single-slot poll + SIF0 DMA kick for RPC commands (`$a0 = idx`).
    b.asm.bind(sub_kick_single);
    b.asm.addiu(reg::SP, reg::SP, -28);
    b.asm.sw(reg::S0, reg::SP, 12);
    b.asm.sw(reg::S1, reg::SP, 16);
    b.asm.sw(reg::S2, reg::SP, 20);
    b.asm.sw(reg::RA, reg::SP, 24);
    b.asm.lw(reg::S0, reg::ZERO, STATE_PAD_STATE_PTR);
    b.asm.andi(reg::S1, reg::A0, 7);
    let ks_ret = b.asm.new_label();
    b.asm.beq(reg::S0, reg::ZERO, ks_ret);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::S1, 2);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.lw(reg::S2, reg::T0, OFF_EE_BUFS);
    b.asm.nop();
    b.asm.beq(reg::S2, reg::ZERO, ks_ret);
    b.asm.nop();

    // Non-blocking guard: skip if IOP DMA ch 9 is currently active.
    b.asm.li32(reg::T0, IOP_DMA_SIF0);
    b.asm.lw(reg::T1, reg::T0, 8);
    b.asm.lui(reg::T2, 0x0100);
    b.asm.and(reg::T1, reg::T1, reg::T2);
    b.asm.bne(reg::T1, reg::ZERO, ks_ret);
    b.asm.nop();

    b.asm.mov(reg::A0, reg::S1);
    b.jal_reloc(sub_fill_slot);
    b.asm.nop();

    // Build 1-slot (2-tag, END=1) IOP ch 9 chain at `OFF_DMA_TAGS` / `OFF_EE_TAGS`.
    b.asm.addiu(reg::T0, reg::ZERO, 16);
    b.asm.sw(reg::T0, reg::S0, OFF_EE_TAGS);
    b.asm.li32(reg::T0, 0x01FF_FFF0);
    b.asm.and(reg::T0, reg::S2, reg::T0);
    b.asm.sw(reg::T0, reg::S0, OFF_EE_TAGS + 4);
    b.asm.sw(reg::ZERO, reg::S0, OFF_EE_TAGS + 8);
    b.asm.sw(reg::ZERO, reg::S0, OFF_EE_TAGS + 12);

    b.asm.li32(reg::T1, 0x001F_FFFF);
    b.asm.addiu(reg::T0, reg::S0, OFF_EE_TAGS);
    b.asm.and(reg::T0, reg::T0, reg::T1);
    b.asm.sw(reg::T0, reg::S0, OFF_DMA_TAGS);
    b.asm.addiu(reg::T0, reg::ZERO, 4);
    b.asm.sw(reg::T0, reg::S0, OFF_DMA_TAGS + 4);

    b.asm.sll(reg::T6, reg::S1, 8);
    b.asm.addu(reg::T0, reg::S0, reg::T6);
    b.asm.addiu(reg::T0, reg::T0, OFF_PAD_BUFS);
    b.asm.and(reg::T0, reg::T0, reg::T1);
    b.asm.lui(reg::T2, 0x8000);
    b.asm.or(reg::T0, reg::T0, reg::T2);
    b.asm.sw(reg::T0, reg::S0, OFF_DMA_TAGS + 8);
    b.asm.addiu(reg::T0, reg::ZERO, 64);
    b.asm.sw(reg::T0, reg::S0, OFF_DMA_TAGS + 12);

    b.asm.li32(reg::T3, IOP_DMA_SIF0);
    b.asm.addiu(reg::T0, reg::S0, OFF_DMA_TAGS);
    b.asm.and(reg::T0, reg::T0, reg::T1);
    b.asm.sw(reg::T0, reg::T3, 12);
    b.asm.li32(reg::T0, 0x0100_0601);
    b.asm.sw(reg::T0, reg::T3, 8);

    b.asm.bind(ks_ret);
    b.asm.lw(reg::S0, reg::SP, 12);
    b.asm.lw(reg::S1, reg::SP, 16);
    b.asm.lw(reg::S2, reg::SP, 20);
    b.asm.lw(reg::RA, reg::SP, 24);
    b.asm.addiu(reg::SP, reg::SP, 28);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // PADMAN RPC handler: `$a0 = fno`, `$a1 = buf`, `$a2 = len`.
    b.asm.bind(lbl_rpc);
    b.asm.addiu(reg::SP, reg::SP, -64);
    b.asm.sw(reg::S0, reg::SP, 48);
    b.asm.sw(reg::S1, reg::SP, 52);
    b.asm.sw(reg::RA, reg::SP, 56);
    b.asm.mov(reg::S0, reg::A1); // buf
    b.asm.lw(reg::S1, reg::ZERO, STATE_PAD_STATE_PTR);
    b.asm.nop();

    let rpc_libpad = b.asm.new_label();
    let rpc_ret = b.asm.new_label();
    b.asm.bne(reg::A0, reg::ZERO, rpc_libpad);
    b.asm.nop();

    // Legacy `fno == 0` direct 5-byte poll (`[recv1, reply_w0, reply_b4]` in `buf[0..12]`).
    b.asm.lw(reg::T0, reg::S0, 0); // port
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::ZERO, 0x01);
    b.asm.sb(reg::T1, reg::SP, 24);
    b.asm.addiu(reg::T1, reg::ZERO, 0x42);
    b.asm.sb(reg::T1, reg::SP, 25);
    b.asm.sb(reg::ZERO, reg::SP, 26);
    b.asm.sb(reg::ZERO, reg::SP, 27);
    b.asm.sb(reg::ZERO, reg::SP, 28);
    b.asm.sw(reg::T0, reg::SP, 0);
    b.asm.addiu(reg::T1, reg::ZERO, 5);
    b.asm.sw(reg::T1, reg::SP, 4);
    b.asm.addiu(reg::T1, reg::SP, 24);
    b.asm.sw(reg::T1, reg::SP, 8);
    b.asm.addiu(reg::T1, reg::SP, 32);
    b.asm.sw(reg::T1, reg::SP, 12);
    b.asm.sw(reg::ZERO, reg::SP, 16);
    b.asm.mov(reg::A0, reg::SP);
    b.jal_reloc(imp_sio_xfer);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::SP, 16); // recv1
    b.asm.lw(reg::T1, reg::SP, 32); // reply bytes 0..3
    b.asm.lbu(reg::T2, reg::SP, 36); // reply byte 4
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S0, 0);
    b.asm.sw(reg::T1, reg::S0, 4);
    b.asm.sw(reg::T2, reg::S0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_ret);
    b.asm.nop();

    // Standard `libpad` (`fno == 1` only): ignore non-1 function numbers (e.g. 0xFE).
    b.asm.bind(rpc_libpad);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.bne(reg::A0, reg::T1, rpc_ret);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, 0); // cmd
    b.asm.nop();
    let try_close = b.asm.new_label();
    let try_info = b.asm.new_label();
    let try_set_mode = b.asm.new_label();
    let try_enter_press = b.asm.new_label();
    let try_exit_press = b.asm.new_label();
    let try_get_modver = b.asm.new_label();
    let rpc_ok1 = b.asm.new_label();

    // 0x01 / 0x80000100 (SDK 1.5) PadPortOpen(port=buf[4], slot=buf[8], ee_buf=buf[16])
    let do_open = b.asm.new_label();
    b.asm.addiu(reg::T1, reg::ZERO, 0x01);
    b.asm.beq(reg::T0, reg::T1, do_open);
    b.asm.nop();
    b.asm.li32(reg::T1, 0x8000_0100);
    b.asm.bne(reg::T0, reg::T1, try_close);
    b.asm.nop();
    b.asm.bind(do_open);
    b.asm.lw(reg::T2, reg::S0, 4); // port
    b.asm.lw(reg::T3, reg::S0, 8); // slot
    b.asm.lw(reg::T4, reg::S0, 16); // ee_buf
    b.asm.nop();
    b.asm.andi(reg::T2, reg::T2, 1);
    b.asm.andi(reg::T3, reg::T3, 3);
    b.asm.sll(reg::T2, reg::T2, 2);
    b.asm.or(reg::T2, reg::T2, reg::T3); // idx = port*4 + slot
    b.asm.sll(reg::T3, reg::T2, 2);
    b.asm.addu(reg::T3, reg::S1, reg::T3);
    b.asm.sw(reg::T4, reg::T3, OFF_EE_BUFS);
    b.asm.mov(reg::A0, reg::T2);
    b.jal_reloc(sub_kick_single);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_ok1);
    b.asm.nop();

    // 0x00 / 0x80000101 (SDK 1.5) PadPortClose(port=buf[4], slot=buf[8])
    b.asm.bind(try_close);
    let do_close = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, do_close);
    b.asm.nop();
    b.asm.li32(reg::T1, 0x8000_0101);
    b.asm.bne(reg::T0, reg::T1, try_info);
    b.asm.nop();
    b.asm.bind(do_close);
    b.asm.lw(reg::T2, reg::S0, 4);
    b.asm.lw(reg::T3, reg::S0, 8);
    b.asm.nop();
    b.asm.andi(reg::T2, reg::T2, 1);
    b.asm.andi(reg::T3, reg::T3, 3);
    b.asm.sll(reg::T2, reg::T2, 2);
    b.asm.or(reg::T2, reg::T2, reg::T3);
    b.asm.sll(reg::T3, reg::T2, 2);
    b.asm.addu(reg::T3, reg::S1, reg::T3);
    b.asm.sw(reg::ZERO, reg::T3, OFF_EE_BUFS);
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_ok1);
    b.asm.nop();

    // 0x05 PadInfoMode(port=buf[4], slot=buf[8], info_mode=buf[12], index=buf[16])
    b.asm.bind(try_info);
    b.asm.addiu(reg::T1, reg::ZERO, 0x05);
    b.asm.bne(reg::T0, reg::T1, try_set_mode);
    b.asm.nop();
    b.asm.lw(reg::T4, reg::S0, 4); // port
    b.asm.lw(reg::T2, reg::S0, 12); // info_mode
    b.asm.nop();
    b.asm.andi(reg::T4, reg::T4, 1);
    b.asm.mov(reg::T3, reg::ZERO);
    let im_chk3 = b.asm.new_label();
    let im_chk4 = b.asm.new_label();
    let im_done = b.asm.new_label();
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.bne(reg::T2, reg::T1, im_chk3);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, 7); // DualShock 2 mode ID
    b.asm.beq(reg::ZERO, reg::ZERO, im_done);
    b.asm.nop();
    b.asm.bind(im_chk3);
    b.asm.addiu(reg::T1, reg::ZERO, 3);
    b.asm.bne(reg::T2, reg::T1, im_chk4);
    b.asm.nop();
    b.asm.addu(reg::T5, reg::S1, reg::T4);
    b.asm.lbu(reg::T3, reg::T5, OFF_PORT_OFFS); // current mode offset
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, im_done);
    b.asm.nop();
    b.asm.bind(im_chk4);
    b.asm.addiu(reg::T1, reg::ZERO, 4);
    b.asm.bne(reg::T2, reg::T1, im_done);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::ZERO, 2); // 2 modes (digital, analog)
    b.asm.bind(im_done);
    b.asm.sw(reg::T3, reg::S0, 12);
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_ret);
    b.asm.nop();

    // 0x06 PadSetMainMode(port=buf[4], slot=buf[8], offs=buf[12], lock=buf[16])
    b.asm.bind(try_set_mode);
    b.asm.addiu(reg::T1, reg::ZERO, 0x06);
    b.asm.bne(reg::T0, reg::T1, try_enter_press);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::S0, 4); // port
    b.asm.lw(reg::T3, reg::S0, 8); // slot
    b.asm.lw(reg::T4, reg::S0, 12); // offs
    b.asm.lw(reg::T5, reg::S0, 16); // lock
    b.asm.nop();
    b.asm.andi(reg::T2, reg::T2, 1);
    b.asm.andi(reg::T3, reg::T3, 3);
    b.asm.andi(reg::T4, reg::T4, 1);
    b.asm.andi(reg::T5, reg::T5, 0xFF);
    b.asm.addu(reg::T6, reg::S1, reg::T2);
    b.asm.sb(reg::T4, reg::T6, OFF_PORT_OFFS);
    b.asm.sb(reg::T5, reg::T6, OFF_PORT_LOCK);
    // Apply hardware mode via SIO2 if slot 0.
    let sm_skip_hw = b.asm.new_label();
    b.asm.bne(reg::T3, reg::ZERO, sm_skip_hw);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::SP, 40);
    b.asm.sw(reg::T3, reg::SP, 44);
    b.asm.sw(reg::S0, reg::SP, 36);
    b.asm.mov(reg::S0, reg::S1); // sub_apply_mode expects $s0 = state
    b.asm.mov(reg::A0, reg::T2);
    b.jal_reloc(sub_apply_mode);
    b.asm.nop();
    b.asm.lw(reg::S0, reg::SP, 36);
    b.asm.lw(reg::T2, reg::SP, 40);
    b.asm.lw(reg::T3, reg::SP, 44);
    b.asm.nop();
    b.asm.bind(sm_skip_hw);
    b.asm.sll(reg::T2, reg::T2, 2);
    b.asm.or(reg::A0, reg::T2, reg::T3);
    b.jal_reloc(sub_kick_single);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S0, 20);
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_ret);
    b.asm.nop();

    // 0x0A PadEnterPressMode / PadSetButtonInfo(port=buf[4], slot=buf[8], mask=buf[12])
    b.asm.bind(try_enter_press);
    b.asm.addiu(reg::T1, reg::ZERO, 0x0A);
    b.asm.bne(reg::T0, reg::T1, try_exit_press);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::S0, 4);
    b.asm.lw(reg::T3, reg::S0, 8);
    b.asm.nop();
    b.asm.andi(reg::T2, reg::T2, 1);
    b.asm.andi(reg::T3, reg::T3, 3);
    b.asm.addu(reg::T6, reg::S1, reg::T2);
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    b.asm.sb(reg::T4, reg::T6, OFF_PORT_PRESS);
    let ep_skip_hw = b.asm.new_label();
    b.asm.bne(reg::T3, reg::ZERO, ep_skip_hw);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::SP, 40);
    b.asm.sw(reg::T3, reg::SP, 44);
    b.asm.sw(reg::S0, reg::SP, 36);
    b.asm.mov(reg::S0, reg::S1);
    b.asm.mov(reg::A0, reg::T2);
    b.jal_reloc(sub_apply_mode);
    b.asm.nop();
    b.asm.lw(reg::S0, reg::SP, 36);
    b.asm.lw(reg::T2, reg::SP, 40);
    b.asm.lw(reg::T3, reg::SP, 44);
    b.asm.nop();
    b.asm.bind(ep_skip_hw);
    b.asm.sll(reg::T2, reg::T2, 2);
    b.asm.or(reg::A0, reg::T2, reg::T3);
    b.jal_reloc(sub_kick_single);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S0, 12);
    b.asm.sw(reg::T0, reg::S0, 16);
    b.asm.sw(reg::T0, reg::S0, 20);
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_ret);
    b.asm.nop();

    // 0x0B PadExitPressMode(port=buf[4], slot=buf[8])
    b.asm.bind(try_exit_press);
    b.asm.addiu(reg::T1, reg::ZERO, 0x0B);
    b.asm.bne(reg::T0, reg::T1, try_get_modver);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::S0, 4);
    b.asm.lw(reg::T3, reg::S0, 8);
    b.asm.nop();
    b.asm.andi(reg::T2, reg::T2, 1);
    b.asm.andi(reg::T3, reg::T3, 3);
    b.asm.addu(reg::T6, reg::S1, reg::T2);
    b.asm.sb(reg::ZERO, reg::T6, OFF_PORT_PRESS);
    let xp_skip_hw = b.asm.new_label();
    b.asm.bne(reg::T3, reg::ZERO, xp_skip_hw);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::SP, 40);
    b.asm.sw(reg::T3, reg::SP, 44);
    b.asm.sw(reg::S0, reg::SP, 36);
    b.asm.mov(reg::S0, reg::S1);
    b.asm.mov(reg::A0, reg::T2);
    b.jal_reloc(sub_apply_mode);
    b.asm.nop();
    b.asm.lw(reg::S0, reg::SP, 36);
    b.asm.lw(reg::T2, reg::SP, 40);
    b.asm.lw(reg::T3, reg::SP, 44);
    b.asm.nop();
    b.asm.bind(xp_skip_hw);
    b.asm.sll(reg::T2, reg::T2, 2);
    b.asm.or(reg::A0, reg::T2, reg::T3);
    b.jal_reloc(sub_kick_single);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S0, 12);
    b.asm.sw(reg::T0, reg::S0, 16);
    b.asm.sw(reg::T0, reg::S0, 20);
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_ret);
    b.asm.nop();

    // 0x12: `PadGetModVersion` returning the major version in `buf[12]`:
    // - SDK 2.0..2.1 (`IOPRP20`, `IOPRP202`, `IOPRP205`, `IOPRP21`): `0x0300`
    //   (observed in Real Pool, Ring of Red, Shadow of Destiny, and WinBack
    //   `scePadInit`, which reject `0x0400` and `1`).
    // - SDK 1.65 and SDK 2.11+ (`IOPRP165`, `IOPRP211+`, cold boot): `0x0400`
    //   (observed in ICO and Devil May Cry `scePadInit` verifying `(ver >> 8) == 4`).
    let try_get_port_max = b.asm.new_label();
    let cmd12_store = b.asm.new_label();
    b.asm.bind(try_get_modver);
    b.asm.addiu(reg::T1, reg::ZERO, 0x12);
    b.asm.bne(reg::T0, reg::T1, try_get_port_max);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::ZERO, STATE_IOP_RP_VERSION);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0300);
    for ver in [*b"2000", *b"2020", *b"2050", *b"2100"] {
        b.asm.li32(reg::T3, u32::from_le_bytes(ver));
        b.asm.beq(reg::T2, reg::T3, cmd12_store);
        b.asm.nop();
    }
    b.asm.addiu(reg::T0, reg::ZERO, 0x0400);
    b.asm.bind(cmd12_store);
    b.asm.sw(reg::T0, reg::S0, 12);
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_ret);
    b.asm.nop();

    // 0x14 PadGetPortMax: returns 2 physical controller ports in `buf[12]` and `buf[20]`.
    b.asm.bind(try_get_port_max);
    b.asm.addiu(reg::T1, reg::ZERO, 0x14);
    b.asm.bne(reg::T0, reg::T1, rpc_ok1);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.sw(reg::T0, reg::S0, 12);
    b.asm.sw(reg::T0, reg::S0, 20);
    b.asm.beq(reg::ZERO, reg::ZERO, rpc_ret);
    b.asm.nop();

    // Default (`0x10` PadInit, `0x0F` PadEnd, `0x0D` PadGetSlotMax = 1 slot,
    // `0x01` PadPortOpen, `0x00` PadPortClose, `0x02` PadEnd alt, `0x08`
    // PadSetActAlign, actuator setters): return 1 at both `buf[12]`
    // (legacy/open/init return slot) and `buf[20]` (`libpad` result slot used
    // by `PadPortOpen`/`PadSetMainMode`/`PadSetButtonInfo`/`PadSetActAlign`).
    b.asm.bind(rpc_ok1);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S0, 12);
    b.asm.sw(reg::T0, reg::S0, 20);

    b.asm.bind(rpc_ret);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 48);
    b.asm.lw(reg::S1, reg::SP, 52);
    b.asm.lw(reg::RA, reg::SP, 56);
    b.asm.addiu(reg::SP, reg::SP, 64);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `rom0:CDVDMAN` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP
/// CDVDMAN", "CDVD I/O Ports", "CDVD N Commands", "CDVD S Commands").
///
/// Registers provisional `"cdvdman"` exports (`04h`..`09h`, `0Bh`..`0Dh`,
/// `0Fh`, `1Ch`, `1Dh`) and registers `"cdrom"` with `IOMAN`, talking directly
/// to real `ps2-cdvd` at `1F40_2004h` and IOP DMA channel 3 (`1F80_10B0h`).
#[must_use]
pub fn build_cdvdman_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_init = b.asm.new_label();
    let lbl_standby = b.asm.new_label();
    let lbl_read = b.asm.new_label();
    let lbl_read_raw = b.asm.new_label();
    let sub_read_sector_cached = b.asm.new_label();
    let lbl_fire_cb = b.asm.new_label();
    let lbl_wait_ncmd_and_cb = b.asm.new_label();
    let lbl_seek = b.asm.new_label();
    let lbl_get_err = b.asm.new_label();
    let lbl_get_toc = b.asm.new_label();
    let lbl_search_file = b.asm.new_label();
    let lbl_sync = b.asm.new_label();
    let lbl_disk_type = b.asm.new_label();
    let lbl_disk_ready = b.asm.new_label();
    let lbl_stop = b.asm.new_label();
    let lbl_status = b.asm.new_label();
    let lbl_apply_scmd = b.asm.new_label();
    let lbl_open_cfg = b.asm.new_label();
    let lbl_close_cfg = b.asm.new_label();
    let lbl_rw_cfg = b.asm.new_label();
    let lbl_read_key = b.asm.new_label();
    let lbl_callback = b.asm.new_label();
    let lbl_ret_one = b.asm.new_label();
    let lbl_ret_zero = b.asm.new_label();
    let lbl_cdvd_lock = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x04, lbl_init),
        (0x05, lbl_standby),
        (0x06, lbl_read),
        (0x07, lbl_seek),
        (0x08, lbl_get_err),
        (0x09, lbl_get_toc),
        (0x0A, lbl_search_file),
        (0x0B, lbl_sync),
        (0x0C, lbl_disk_type),
        (0x0D, lbl_disk_ready),
        (0x0F, lbl_stop),
        (0x1C, lbl_status),
        (0x1D, lbl_apply_scmd),
        (0x1E, lbl_ret_one), // sceCdSetHDMode
        (0x1F, lbl_open_cfg),
        (0x20, lbl_close_cfg),
        (0x21, lbl_rw_cfg), // sceCdReadConfig
        (0x22, lbl_rw_cfg), // sceCdWriteConfig
        (0x23, lbl_read_key),
        (0x24, lbl_ret_one), // sceCdDecSet
        (0x25, lbl_callback),
        (0x26, lbl_ret_one), // sceCdPause
        (0x27, lbl_ret_one),
        (0x2C, lbl_ret_zero), // sceCdGetReadPos (0 when idle after sync read)
        (0x33, lbl_ret_one),
        (0x4B, lbl_ret_one),
        (0x72, lbl_ret_one),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_CDVDMAN, 0x0101, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];
    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04]);
    let imp_alloc = sm_stubs[0];
    let io_stubs = b.emit_import_table(EXPORT_NAME_IOMAN, 0x0101, &[0x14]);
    let imp_add_drv = io_stubs[0];

    // Module-private 16-sector (32 KB) directory sector cache metadata for
    // `sceCdSearchFile` (avoids repeated ISO 9660 / UDF seeks across multi-file
    // directory probes):
    //   +0:      cache_ptr (SYSMEM-allocated 16 x 2048 B sector pool, or 0)
    //   +4:      valid_mask (bits 0..15)
    //   +8:      next_evict (FIFO ring index 0..15)
    //   +12:     cached_disc_type (invalidated when DISC_TYPE changes)
    //   +16..+79: tags[16] (LBA per slot)
    let lbl_cdvd_cache_meta = b.asm.here();
    for _ in 0..20 {
        b.asm.emit(0);
    }

    let cdrom_name = b.asm.here();
    b.asm.emit_bytes_padded(b"cdrom\0");
    // 20-byte `IODevice`: `{ name (+0), type (+4), version (+8), desc (+12), ops (+16) }`.
    let cdrom_dev = b.asm.here();
    b.word_reloc(cdrom_name);
    b.asm.emit(0x10);
    b.asm.emit(1);
    b.word_reloc(cdrom_name);
    b.asm.emit(0);

    // 00h _start: register `"cdvdman"` exports, allocate the 16-sector search
    // cache, enable CDVD IRQ 2 and IOP DMA ch 3 IRQ so `CDVDFSV` `DelayThread`
    // waits wake promptly even when lower-priority game threads spin, publish
    // `lbl_search_file` / `lbl_read_raw` hooks for `IOMAN` `cdrom0:`, and
    // register `"cdrom"`.
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.li32(reg::A1, 16 * 2048);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    b.la_reloc(reg::T0, lbl_cdvd_cache_meta);
    b.asm.sw(reg::V0, reg::T0, 0);
    b.asm.sw(reg::ZERO, reg::T0, 4);
    b.asm.sw(reg::ZERO, reg::T0, 8);
    b.asm.sw(reg::ZERO, reg::T0, 12);
    // Unmask IOP IRQ 2 (CDVD) so CDVD command completion preempts spinning
    // lower-priority threads without leaving an unhandled `DICR` bit latched.
    b.asm.li32(reg::T0, IOP_I_MASK);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.ori(reg::T1, reg::T1, 1 << 2);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.la_reloc(reg::T0, lbl_search_file);
    b.asm.sw(reg::T0, reg::ZERO, STATE_CDVD_SEARCH_FN);
    b.la_reloc(reg::T0, lbl_read_raw);
    b.asm.sw(reg::T0, reg::ZERO, STATE_CDVD_READ_FN);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.la_reloc(reg::A0, cdrom_dev);
    b.jal_reloc(imp_add_drv);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 04h sceCdInit(mode): invalidate sector cache, ack CDVD I_STAT, enable
    // IOP DMA ch 3 (`DPCR` bit 15), and ensure IOP IRQ 2 (CDVD) is unmasked.
    b.asm.bind(lbl_init);
    b.la_reloc(reg::T0, lbl_cdvd_cache_meta);
    b.asm.sw(reg::ZERO, reg::T0, 4); // invalidate cached directory sectors
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.addiu(reg::T1, reg::ZERO, 0x1F);
    b.asm.sb(reg::T1, reg::T0, 0x04); // I_STAT W1C
    b.asm.li32(reg::T0, IOP_DMA_DPCR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 1 << 15);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T0, IOP_I_MASK);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.ori(reg::T1, reg::T1, 1 << 2);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h sceCdStandby(): N-command 02h (`Standby`) + completion callback (5).
    b.asm.bind(lbl_standby);
    let standby_ret = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.jal_reloc(lbl_cdvd_lock);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, standby_ret);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.addiu(reg::T1, reg::ZERO, 0x02);
    b.asm.sb(reg::T1, reg::T0, 0x00);
    b.asm.addiu(reg::A0, reg::ZERO, 5); // SCECdFuncStandby
    b.jal_reloc(lbl_wait_ncmd_and_cb);
    b.asm.nop();
    b.asm.bind(standby_ret);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 06h sceCdRead($a0 = lbn, $a1 = sectors, $a2 = buff, $a3 = mode_ptr):
    // Executes `lbl_read_raw`, then fires any `sceCdCallback` (`25h`) with
    // `SCECdFuncRead` (`1`).
    b.asm.bind(lbl_read);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.jal_reloc(lbl_read_raw);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 1); // SCECdFuncRead
    b.jal_reloc(lbl_fire_cb);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Internal sector read (used by `06h`, `0Ah sceCdSearchFile`, and `IOMAN`
    // `cdrom0:`): reads `sectors` 2048-byte user sectors via real `ps2-cdvd`
    // N-cmd `06h` (CD, 2048 B) or `08h` (DVD, 2064 B -> strips 12-byte DVD
    // header + 4-byte EDC) through IOP DMA ch 3 (`1F80_10B0h`) using
    // `IOP_CDVD_SECTOR_BUF` without firing user `sceCdCallback`.
    b.asm.bind(lbl_read_raw);
    b.asm.addiu(reg::SP, reg::SP, -56);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::S4, reg::SP, 32);
    b.asm.sw(reg::S5, reg::SP, 36);
    b.asm.sw(reg::S6, reg::SP, 40);
    b.asm.sw(reg::S7, reg::SP, 44);
    b.asm.sw(reg::RA, reg::SP, 48);
    b.asm.mov(reg::S0, reg::A0); // lbn
    b.asm.mov(reg::S1, reg::A1); // remaining sectors
    b.asm.mov(reg::S2, reg::A2); // dst buff

    // Ensure IOP DMA ch 3 (CDVD, DPCR bit 15) is enabled.
    b.asm.li32(reg::T0, IOP_DMA_DPCR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 1 << 15);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);

    // Choose CD (512 words, N-cmd 06h, hdr_off 0) vs DVD (516 words, N-cmd 08h, hdr_off 12).
    let is_cd = b.asm.new_label();
    let rd_start = b.asm.new_label();
    let rd_unlock = b.asm.new_label();
    let rd_done = b.asm.new_label();
    b.asm.blez(reg::S1, rd_done);
    b.asm.nop();
    b.jal_reloc(lbl_cdvd_lock);
    b.asm.nop();
    let rd_busy = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, rd_busy);
    b.asm.nop();
    b.asm.li32(reg::S5, IOP_CDVD_BASE);
    b.asm.lbu(reg::T1, reg::S5, 0x0B); // DISC_TYPE
    b.asm.addiu(reg::T2, reg::ZERO, 0x14); // PS2_DVD
    b.asm.bne(reg::T1, reg::T2, is_cd);
    b.asm.nop();
    b.asm.addiu(reg::S3, reg::ZERO, 516); // 2064 / 4 words
    b.asm.addiu(reg::S4, reg::ZERO, 0x08); // ReadDvd
    b.asm.beq(reg::ZERO, reg::ZERO, rd_start);
    b.asm.nop();
    b.asm.bind(is_cd);
    b.asm.addiu(reg::S3, reg::ZERO, 512); // 2048 / 4 words
    b.asm.addiu(reg::S4, reg::ZERO, 0x06); // ReadCd

    // Issue ONE multi-sector N-command (`lbn` 4 B LE, `sectors` 4 B LE, 0, 0, 0)
    // so the drive pays only a single seek for the whole contiguous transfer.
    b.asm.bind(rd_start);
    for shift in [0u8, 8, 16, 24] {
        if shift == 0 {
            b.asm.sb(reg::S0, reg::S5, 0x01);
        } else {
            b.asm.srl(reg::T6, reg::S0, shift);
            b.asm.sb(reg::T6, reg::S5, 0x01);
        }
    }
    for shift in [0u8, 8, 16, 24] {
        if shift == 0 {
            b.asm.sb(reg::S1, reg::S5, 0x01);
        } else {
            b.asm.srl(reg::T6, reg::S1, shift);
            b.asm.sb(reg::T6, reg::S5, 0x01);
        }
    }
    for _ in 0..3 {
        b.asm.sb(reg::ZERO, reg::S5, 0x01);
    }
    b.asm.sb(reg::S4, reg::S5, 0x00);

    // Abort cleanly if the drive immediately rejected the command (e.g. no disc).
    b.asm.lbu(reg::T1, reg::S5, 0x01); // N_STATUS
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 0x01); // ERROR (bit 0)
    b.asm.bne(reg::T1, reg::ZERO, rd_unlock);
    b.asm.nop();

    b.asm.li32(reg::S6, IOP_DMA_LO_BASE + 0x30);
    b.asm.lui(reg::S7, 0x0100); // CHCR START mask
    let rd_loop = b.asm.here();
    // Arm IOP DMA ch 3 (`IOP_DMA_LO_BASE + 0x30`) for 1 sector into `IOP_CDVD_SECTOR_BUF`.
    b.asm.li32(reg::T6, IOP_CDVD_SECTOR_BUF);
    b.asm.sw(reg::T6, reg::S6, 0x0); // MADR
    b.asm.li32(reg::T6, 1 << 16);
    b.asm.or(reg::T6, reg::T6, reg::S3); // BCR = (1 << 16) | block_words
    b.asm.sw(reg::T6, reg::S6, 0x4);
    b.asm.li32(reg::T6, 0x0100_0200); // slice mode 1, FromPeer, START=1
    b.asm.sw(reg::T6, reg::S6, 0x8);

    // Wait for DMA ch 3 START == 0, yielding via `STATE_CDVD_YIELD_FN` when
    // running on a non-idle thread so VBlank, PADMAN, SPU2 AutoDMA audio
    // drivers, and other SIF RPCs never stall during disc streaming.
    let rd_wait = b.asm.here();
    let rd_got_sector = b.asm.new_label();
    let rd_check_done = b.asm.new_label();
    b.asm.lw(reg::T2, reg::S6, 0x08); // D3_CHCR
    b.asm.nop();
    b.asm.and(reg::T2, reg::T2, reg::S7);
    b.asm.beq(reg::T2, reg::ZERO, rd_got_sector);
    b.asm.nop();
    b.asm.lbu(reg::T1, reg::S5, 0x01); // N_STATUS
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 0x80); // BUSY
    b.asm.beq(reg::T1, reg::ZERO, rd_check_done);
    b.asm.nop();
    // Yield if on a worker thread (`cur_tid > 1`), not in IRQ, and yield hook installed.
    b.asm.lw(reg::T8, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.lw(reg::T9, reg::ZERO, STATE_CDVD_YIELD_FN);
    b.asm.lw(reg::T4, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.sltiu(reg::T8, reg::T8, 2); // T8 = 1 if tid < 2
    b.asm.bne(reg::T8, reg::ZERO, rd_wait);
    b.asm.nop();
    b.asm.bne(reg::T4, reg::ZERO, rd_wait);
    b.asm.nop();
    b.asm.beq(reg::T9, reg::ZERO, rd_wait);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T9);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rd_wait);
    b.asm.nop();

    b.asm.bind(rd_check_done);
    // Re-check D3_CHCR in case the final DMA word completed on the N_STATUS read cycle.
    b.asm.lw(reg::T2, reg::S6, 0x08);
    b.asm.nop();
    b.asm.and(reg::T2, reg::T2, reg::S7);
    b.asm.beq(reg::T2, reg::ZERO, rd_got_sector);
    b.asm.nop();
    // N-command finished early without draining DMA (error): stop DMA ch 3 and exit.
    b.asm.sw(reg::ZERO, reg::S6, 0x08);
    b.asm.beq(reg::ZERO, reg::ZERO, rd_unlock);
    b.asm.nop();

    b.asm.bind(rd_got_sector);
    // Copy 512 words (2048 B, 4x unrolled) from `IOP_CDVD_SECTOR_BUF + (12 if DVD else 0)` to `S2`.
    // Overlap-safe even when `S2 == IOP_CDVD_SECTOR_BUF` because dst <= src.
    b.asm.li32(reg::T1, IOP_CDVD_SECTOR_BUF);
    b.asm.addiu(reg::T2, reg::ZERO, 0x08);
    let cp_no_hdr = b.asm.new_label();
    b.asm.bne(reg::S4, reg::T2, cp_no_hdr);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::T1, 12);
    b.asm.bind(cp_no_hdr);
    b.asm.mov(reg::T2, reg::S2);
    b.asm.addiu(reg::T3, reg::ZERO, 128);
    let cp_loop = b.asm.here();
    b.asm.lw(reg::T4, reg::T1, 0);
    b.asm.lw(reg::T6, reg::T1, 4);
    b.asm.lw(reg::T7, reg::T1, 8);
    b.asm.lw(reg::T8, reg::T1, 12);
    b.asm.sw(reg::T4, reg::T2, 0);
    b.asm.sw(reg::T6, reg::T2, 4);
    b.asm.sw(reg::T7, reg::T2, 8);
    b.asm.sw(reg::T8, reg::T2, 12);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.addiu(reg::T2, reg::T2, 16);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.bne(reg::T3, reg::ZERO, cp_loop);
    b.asm.nop();

    b.asm.addiu(reg::S1, reg::S1, -1);
    b.asm.addiu(reg::S2, reg::S2, 2048);
    b.asm.bne(reg::S1, reg::ZERO, rd_loop);
    b.asm.nop();

    // Ensure N_STATUS BUSY has cleared after the final sector drains, then
    // acknowledge CDVD `I_STAT` (`DATA_READY | CMD_COMPLETE`, W1C `0x03`).
    let rd_wait_end = b.asm.here();
    b.asm.lbu(reg::T1, reg::S5, 0x01);
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 0x80);
    b.asm.bne(reg::T1, reg::ZERO, rd_wait_end);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 0x03);
    b.asm.sb(reg::T1, reg::S5, 0x04);

    b.asm.bind(rd_unlock);
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_CDVD_LOCK);

    b.asm.bind(rd_done);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.bind(rd_busy);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::S4, reg::SP, 32);
    b.asm.lw(reg::S5, reg::SP, 36);
    b.asm.lw(reg::S6, reg::SP, 40);
    b.asm.lw(reg::S7, reg::SP, 44);
    b.asm.lw(reg::RA, reg::SP, 48);
    b.asm.addiu(reg::SP, reg::SP, 56);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 07h sceCdSeek($a0 = lbn): 4-byte LE lbn + N-cmd 05h + callback (4).
    b.asm.bind(lbl_seek);
    let seek_ret = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.mov(reg::S0, reg::A0);
    b.jal_reloc(lbl_cdvd_lock);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, seek_ret);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.sb(reg::S0, reg::T0, 0x01);
    b.asm.srl(reg::T1, reg::S0, 8);
    b.asm.sb(reg::T1, reg::T0, 0x01);
    b.asm.srl(reg::T1, reg::S0, 16);
    b.asm.sb(reg::T1, reg::T0, 0x01);
    b.asm.srl(reg::T1, reg::S0, 24);
    b.asm.sb(reg::T1, reg::T0, 0x01);
    b.asm.addiu(reg::T1, reg::ZERO, 0x05);
    b.asm.sb(reg::T1, reg::T0, 0x00);
    b.asm.addiu(reg::A0, reg::ZERO, 4); // SCECdFuncSeek
    b.jal_reloc(lbl_wait_ncmd_and_cb);
    b.asm.nop();
    b.asm.bind(seek_ret);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 08h sceCdGetError()
    b.asm.bind(lbl_get_err);
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.lbu(reg::V0, reg::T0, 0x02);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 09h sceCdGetToc($a0 = toc_buf): arms ch 3 for 516 words (2064 B) and runs N-cmd 09h.
    b.asm.bind(lbl_get_toc);
    let toc_ret = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.mov(reg::S0, reg::A0);
    b.jal_reloc(lbl_cdvd_lock);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, toc_ret);
    b.asm.nop();
    b.asm.li32(reg::T5, IOP_DMA_LO_BASE + 0x30);
    b.asm.li32(reg::T6, 0x001F_FFFF);
    b.asm.and(reg::T6, reg::S0, reg::T6);
    b.asm.sw(reg::T6, reg::T5, 0x0);
    b.asm.li32(reg::T6, (1 << 16) | 516);
    b.asm.sw(reg::T6, reg::T5, 0x4);
    b.asm.li32(reg::T6, 0x0100_0200);
    b.asm.sw(reg::T6, reg::T5, 0x8);
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.addiu(reg::T1, reg::ZERO, 0x09);
    b.asm.sb(reg::T1, reg::T0, 0x00);
    let toc_wait = b.asm.here();
    let toc_done = b.asm.new_label();
    b.asm.lbu(reg::T1, reg::T0, 0x01); // N_STATUS
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 0x80); // BUSY
    b.asm.beq(reg::T1, reg::ZERO, toc_done);
    b.asm.nop();
    b.asm.lw(reg::T8, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.lw(reg::T9, reg::ZERO, STATE_CDVD_YIELD_FN);
    b.asm.lw(reg::T4, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.sltiu(reg::T8, reg::T8, 2);
    b.asm.bne(reg::T8, reg::ZERO, toc_wait);
    b.asm.nop();
    b.asm.bne(reg::T4, reg::ZERO, toc_wait);
    b.asm.nop();
    b.asm.beq(reg::T9, reg::ZERO, toc_wait);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T9);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.beq(reg::ZERO, reg::ZERO, toc_wait);
    b.asm.nop();
    b.asm.bind(toc_done);
    b.asm.addiu(reg::T1, reg::ZERO, 0x03);
    b.asm.sb(reg::T1, reg::T0, 0x04); // ack CDVD I_STAT
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_CDVD_LOCK);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.bind(toc_ret);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Internal cached single-sector reader (`$a0 = lba`) -> populates
    // `IOP_CDVD_SECTOR_BUF` from the 16-sector FIFO ring cache when present,
    // or reads via `lbl_read_raw` and caches on error-free completion.
    b.asm.bind(sub_read_sector_cached);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::RA, reg::SP, 32);
    b.asm.mov(reg::S0, reg::A0); // requested lba
    b.la_reloc(reg::S1, lbl_cdvd_cache_meta);
    b.asm.lw(reg::S2, reg::S1, 0); // cache_ptr
    let rsc_uncached = b.asm.new_label();
    let rsc_hit = b.asm.new_label();
    let rsc_done = b.asm.new_label();
    b.asm.nop();
    b.asm.beq(reg::S2, reg::ZERO, rsc_uncached);
    b.asm.nop();

    // Invalidate cache if `DISC_TYPE` changed or became 0 (disc swap/eject).
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.lbu(reg::T1, reg::T0, 0x0B); // DISC_TYPE
    b.asm.lw(reg::T2, reg::S1, 12); // cached_disc_type
    let rsc_dt_ok = b.asm.new_label();
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, rsc_uncached);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::T2, rsc_dt_ok);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S1, 4); // valid_mask = 0
    b.asm.sw(reg::ZERO, reg::S1, 8); // next_evict = 0
    b.asm.sw(reg::T1, reg::S1, 12); // cached_disc_type = DISC_TYPE
    b.asm.bind(rsc_dt_ok);

    // Scan 16 valid slots for a tag match.
    b.asm.lw(reg::T3, reg::S1, 4); // valid_mask
    b.asm.addiu(reg::T4, reg::S1, 16); // &tags[0]
    b.asm.mov(reg::T0, reg::ZERO); // slot index 0..15
    let rsc_scan = b.asm.here();
    let rsc_scan_next = b.asm.new_label();
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.sllv(reg::T5, reg::T5, reg::T0);
    b.asm.and(reg::T6, reg::T3, reg::T5);
    b.asm.beq(reg::T6, reg::ZERO, rsc_scan_next);
    b.asm.nop();
    b.asm.lw(reg::T7, reg::T4, 0);
    b.asm.nop();
    b.asm.beq(reg::T7, reg::S0, rsc_hit);
    b.asm.nop();
    b.asm.bind(rsc_scan_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T4, reg::T4, 4);
    b.asm.sltiu(reg::T5, reg::T0, 16);
    b.asm.bne(reg::T5, reg::ZERO, rsc_scan);
    b.asm.nop();

    // Cache miss: read sector via `lbl_read_raw` into `IOP_CDVD_SECTOR_BUF`.
    b.asm.mov(reg::A0, reg::S0);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.asm.li32(reg::A2, IOP_CDVD_SECTOR_BUF);
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(lbl_read_raw);
    b.asm.nop();
    // Do not cache if drive reported ERROR (`N_STATUS` bit 0).
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.lbu(reg::T1, reg::T0, 0x01);
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 0x01);
    b.asm.bne(reg::T1, reg::ZERO, rsc_done);
    b.asm.nop();

    // Store into slot `S3 = next_evict & 15` and advance FIFO cursor.
    b.asm.lw(reg::S3, reg::S1, 8);
    b.asm.nop();
    b.asm.andi(reg::S3, reg::S3, 15);
    b.asm.sll(reg::T0, reg::S3, 2);
    b.asm.addu(reg::T0, reg::S1, reg::T0);
    b.asm.sw(reg::S0, reg::T0, 16); // tags[S3] = lba
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sllv(reg::T1, reg::T1, reg::S3);
    b.asm.lw(reg::T2, reg::S1, 4);
    b.asm.nop();
    b.asm.or(reg::T2, reg::T2, reg::T1);
    b.asm.sw(reg::T2, reg::S1, 4); // valid_mask |= 1 << S3
    b.asm.addiu(reg::T0, reg::S3, 1);
    b.asm.andi(reg::T0, reg::T0, 15);
    b.asm.sw(reg::T0, reg::S1, 8); // next_evict = (S3 + 1) & 15

    b.asm.li32(reg::T1, IOP_CDVD_SECTOR_BUF); // src
    b.asm.sll(reg::T2, reg::S3, 11);
    b.asm.addu(reg::T2, reg::S2, reg::T2); // dst = cache_ptr + S3 * 2048
    b.asm.addiu(reg::T3, reg::ZERO, 128);
    let rsc_fill_cp = b.asm.here();
    b.asm.lw(reg::T4, reg::T1, 0);
    b.asm.lw(reg::T5, reg::T1, 4);
    b.asm.lw(reg::T6, reg::T1, 8);
    b.asm.lw(reg::T7, reg::T1, 12);
    b.asm.sw(reg::T4, reg::T2, 0);
    b.asm.sw(reg::T5, reg::T2, 4);
    b.asm.sw(reg::T6, reg::T2, 8);
    b.asm.sw(reg::T7, reg::T2, 12);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.addiu(reg::T2, reg::T2, 16);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.bne(reg::T3, reg::ZERO, rsc_fill_cp);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rsc_done);
    b.asm.nop();

    // Cache hit (`T0 = slot`): copy 2048 B into `IOP_CDVD_SECTOR_BUF`.
    b.asm.bind(rsc_hit);
    b.asm.sll(reg::T1, reg::T0, 11);
    b.asm.addu(reg::T1, reg::S2, reg::T1); // src = cache_ptr + slot * 2048
    b.asm.li32(reg::T2, IOP_CDVD_SECTOR_BUF); // dst
    b.asm.addiu(reg::T3, reg::ZERO, 128);
    let rsc_hit_cp = b.asm.here();
    b.asm.lw(reg::T4, reg::T1, 0);
    b.asm.lw(reg::T5, reg::T1, 4);
    b.asm.lw(reg::T6, reg::T1, 8);
    b.asm.lw(reg::T7, reg::T1, 12);
    b.asm.sw(reg::T4, reg::T2, 0);
    b.asm.sw(reg::T5, reg::T2, 4);
    b.asm.sw(reg::T6, reg::T2, 8);
    b.asm.sw(reg::T7, reg::T2, 12);
    b.asm.addiu(reg::T1, reg::T1, 16);
    b.asm.addiu(reg::T2, reg::T2, 16);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.bne(reg::T3, reg::ZERO, rsc_hit_cp);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rsc_done);
    b.asm.nop();

    b.asm.bind(rsc_uncached);
    b.asm.mov(reg::A0, reg::S0);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.asm.li32(reg::A2, IOP_CDVD_SECTOR_BUF);
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(lbl_read_raw);
    b.asm.nop();

    b.asm.bind(rsc_done);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::RA, reg::SP, 32);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ah sceCdSearchFile($a0 = sceCdlFILE* fp_out, $a1 = const char* path) -> 1 / 0:
    // Checks `DISC_TYPE != 0` at entry (returning 0 immediately when no disc is
    // attached), then walks ECMA-119 (ISO 9660) PVD at LBA 16 or falls back to
    // ECMA-167 / OSTA UDF (AVDP at LBA 256 -> MVDS -> Partition & LVD -> FSD ->
    // Root File Entry -> FID directory walk) through real `lbl_read` (`06h`).
    b.asm.bind(lbl_search_file);
    b.asm.addiu(reg::SP, reg::SP, -56);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::S5, reg::SP, 20);
    b.asm.sw(reg::S6, reg::SP, 24);
    b.asm.sw(reg::S7, reg::SP, 28);
    b.asm.sw(reg::RA, reg::SP, 32);
    b.asm.mov(reg::S0, reg::A0); // fp_out
    b.asm.mov(reg::S1, reg::A1); // path cursor

    let sf_fail = b.asm.new_label();
    let sf_ret = b.asm.new_label();
    let sf_try_udf = b.asm.new_label();

    // 0. Check `DISC_TYPE` (`IOP_CDVD_BASE + 0x0B`): return 0 immediately if no disc.
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.lbu(reg::T1, reg::T0, 0x0B);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, sf_fail);
    b.asm.nop();

    // 1. Skip optional device prefix (`cdrom0:`) if ':' appears before '\\' / '/' / '\0'.
    b.asm.mov(reg::T0, reg::S1);
    let sf_colon_done = b.asm.new_label();
    let sf_colon_loop = b.asm.here();
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, sf_colon_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'\\' as i16);
    b.asm.beq(reg::T1, reg::T2, sf_colon_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'/' as i16);
    b.asm.beq(reg::T1, reg::T2, sf_colon_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b':' as i16);
    let sf_colon_next = b.asm.new_label();
    b.asm.bne(reg::T1, reg::T2, sf_colon_next);
    b.asm.nop();
    b.asm.addiu(reg::S1, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_colon_done);
    b.asm.nop();
    b.asm.bind(sf_colon_next);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_colon_loop);
    b.asm.nop();
    b.asm.bind(sf_colon_done);

    // 2. Read LBA 16 into `IOP_CDVD_SECTOR_BUF` (via directory cache) and check for ISO 9660 PVD (`\x01CD001`).
    //    If not ISO 9660, fall back to ECMA-167 / OSTA UDF (`sf_try_udf`).
    b.asm.addiu(reg::A0, reg::ZERO, 16);
    b.jal_reloc(sub_read_sector_cached);
    b.asm.nop();

    b.asm.li32(reg::T0, IOP_CDVD_SECTOR_BUF);
    for (off, expected) in [
        (0i16, 1i16),
        (1, b'C' as i16),
        (2, b'D' as i16),
        (3, b'0' as i16),
        (4, b'0' as i16),
        (5, b'1' as i16),
    ] {
        b.asm.lbu(reg::T1, reg::T0, off);
        b.asm.addiu(reg::T2, reg::ZERO, expected); // fills load-delay slot
        b.asm.bne(reg::T1, reg::T2, sf_try_udf);
        b.asm.nop();
    }

    // S2 = cur_dir_lba (u32 LE at +158)
    b.asm.lbu(reg::T1, reg::T0, 158);
    b.asm.lbu(reg::T2, reg::T0, 159);
    b.asm.lbu(reg::T3, reg::T0, 160);
    b.asm.lbu(reg::T4, reg::T0, 161);
    b.asm.nop();
    b.asm.sll(reg::T2, reg::T2, 8);
    b.asm.sll(reg::T3, reg::T3, 16);
    b.asm.sll(reg::T4, reg::T4, 24);
    b.asm.or(reg::S2, reg::T1, reg::T2);
    b.asm.or(reg::S2, reg::S2, reg::T3);
    b.asm.or(reg::S2, reg::S2, reg::T4);

    // S3 = cur_dir_size (u32 LE at +166)
    b.asm.lbu(reg::T1, reg::T0, 166);
    b.asm.lbu(reg::T2, reg::T0, 167);
    b.asm.lbu(reg::T3, reg::T0, 168);
    b.asm.lbu(reg::T4, reg::T0, 169);
    b.asm.nop();
    b.asm.sll(reg::T2, reg::T2, 8);
    b.asm.sll(reg::T3, reg::T3, 16);
    b.asm.sll(reg::T4, reg::T4, 24);
    b.asm.or(reg::S3, reg::T1, reg::T2);
    b.asm.or(reg::S3, reg::S3, reg::T3);
    b.asm.or(reg::S3, reg::S3, reg::T4);

    // 3. ISO 9660 component walk loop.
    let sf_comp_loop = b.asm.here();
    // Skip any leading '\\' or '/'.
    let sf_skip_sep_done = b.asm.new_label();
    let sf_skip_sep = b.asm.here();
    b.asm.lbu(reg::T1, reg::S1, 0);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'\\' as i16);
    let sf_adv_sep = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, sf_adv_sep);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'/' as i16);
    b.asm.bne(reg::T1, reg::T2, sf_skip_sep_done);
    b.asm.nop();
    b.asm.bind(sf_adv_sep);
    b.asm.addiu(reg::S1, reg::S1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_skip_sep);
    b.asm.nop();
    b.asm.bind(sf_skip_sep_done);

    // Measure component length S4 (stopping at '\\', '/', ';', or '\0') and set
    // S5 = next cursor after separator (0 if final component).
    b.asm.mov(reg::T0, reg::S1);
    let sf_len_done = b.asm.new_label();
    let sf_len_loop = b.asm.here();
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, sf_len_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'\\' as i16);
    b.asm.beq(reg::T1, reg::T2, sf_len_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'/' as i16);
    b.asm.beq(reg::T1, reg::T2, sf_len_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b';' as i16);
    b.asm.beq(reg::T1, reg::T2, sf_len_done);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_len_loop);
    b.asm.nop();
    b.asm.bind(sf_len_done);
    b.asm.subu(reg::S4, reg::T0, reg::S1); // comp_len
    b.asm.beq(reg::S4, reg::ZERO, sf_fail);
    b.asm.nop();

    // S5 = T0 if *T0 is '\\' or '/', else 0 (final component).
    b.asm.mov(reg::S5, reg::ZERO);
    b.asm.addiu(reg::T2, reg::ZERO, b'\\' as i16);
    let sf_is_dir = b.asm.new_label();
    let sf_set_next_done = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, sf_is_dir);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'/' as i16);
    b.asm.bne(reg::T1, reg::T2, sf_set_next_done);
    b.asm.nop();
    b.asm.bind(sf_is_dir);
    b.asm.mov(reg::S5, reg::T0);
    b.asm.bind(sf_set_next_done);

    // Strip optional trailing '.' from caller component (`\FOO.;1` -> `FOO`).
    let sf_comp_dot_done = b.asm.new_label();
    b.asm.addiu(reg::T2, reg::S4, -1);
    b.asm.addu(reg::T2, reg::S1, reg::T2);
    b.asm.lbu(reg::T3, reg::T2, 0);
    b.asm.addiu(reg::T4, reg::ZERO, b'.' as i16); // fills load-delay slot
    b.asm.bne(reg::T3, reg::T4, sf_comp_dot_done);
    b.asm.nop();
    b.asm.addiu(reg::S4, reg::S4, -1);
    b.asm.beq(reg::S4, reg::ZERO, sf_fail);
    b.asm.nop();
    b.asm.bind(sf_comp_dot_done);

    // 4. Scan sectors of current directory (`S6 = dir_lba`, `S7 = rem_bytes`).
    b.asm.mov(reg::S6, reg::S2);
    b.asm.mov(reg::S7, reg::S3);
    let sf_sec_loop = b.asm.here();
    b.asm.blez(reg::S7, sf_fail);
    b.asm.nop();

    b.asm.mov(reg::A0, reg::S6);
    b.jal_reloc(sub_read_sector_cached);
    b.asm.nop();

    // Walk directory records in `IOP_CDVD_SECTOR_BUF` (`T0 = rec_ptr`, `T8 = sec_end`).
    b.asm.li32(reg::T0, IOP_CDVD_SECTOR_BUF);
    b.asm.addiu(reg::T8, reg::T0, 2048);
    let sf_next_sec = b.asm.new_label();
    let sf_rec_loop = b.asm.here();
    b.asm.sltu(reg::T1, reg::T0, reg::T8);
    b.asm.beq(reg::T1, reg::ZERO, sf_next_sec);
    b.asm.nop();
    b.asm.lbu(reg::T9, reg::T0, 0); // rec_len
    b.asm.nop();
    b.asm.beq(reg::T9, reg::ZERO, sf_next_sec);
    b.asm.nop();

    // Effective record name length = bytes before ';' in rec[33..33+name_len].
    b.asm.lbu(reg::T1, reg::T0, 32); // raw name_len
    b.asm.addiu(reg::T2, reg::T0, 33); // rec_name_ptr
    b.asm.mov(reg::T3, reg::ZERO); // effective len
    let sf_rlen_done = b.asm.new_label();
    let sf_rlen_loop = b.asm.here();
    b.asm.beq(reg::T3, reg::T1, sf_rlen_done);
    b.asm.nop();
    b.asm.addu(reg::T4, reg::T2, reg::T3);
    b.asm.lbu(reg::T5, reg::T4, 0);
    b.asm.addiu(reg::T6, reg::ZERO, b';' as i16);
    b.asm.beq(reg::T5, reg::T6, sf_rlen_done);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_rlen_loop);
    b.asm.nop();
    b.asm.bind(sf_rlen_done);

    // Strip trailing '.' if ISO 9660 name ended with '.' (extensionless file, e.g. `FOO.;1`).
    let sf_rdot_done = b.asm.new_label();
    b.asm.beq(reg::T3, reg::ZERO, sf_rdot_done);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T3, -1);
    b.asm.addu(reg::T4, reg::T2, reg::T4);
    b.asm.lbu(reg::T5, reg::T4, 0);
    b.asm.addiu(reg::T6, reg::ZERO, b'.' as i16); // fills load-delay slot
    b.asm.bne(reg::T5, reg::T6, sf_rdot_done);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.bind(sf_rdot_done);

    let sf_rec_next = b.asm.new_label();
    b.asm.bne(reg::T3, reg::S4, sf_rec_next);
    b.asm.nop();

    // Case-insensitive byte comparison of `T3` bytes between `S1` and `T2`.
    b.asm.mov(reg::T4, reg::ZERO);
    let sf_cmp_match = b.asm.new_label();
    let sf_cmp_loop = b.asm.here();
    b.asm.beq(reg::T4, reg::S4, sf_cmp_match);
    b.asm.nop();
    b.asm.addu(reg::T5, reg::S1, reg::T4);
    b.asm.lbu(reg::T5, reg::T5, 0);
    b.asm.addu(reg::T6, reg::T2, reg::T4);
    b.asm.lbu(reg::T6, reg::T6, 0);
    b.asm.nop();
    // Uppercase T5 if 'a'..='z'
    let sf_u1 = b.asm.new_label();
    b.asm.sltiu(reg::T7, reg::T5, b'a' as i16);
    b.asm.bne(reg::T7, reg::ZERO, sf_u1);
    b.asm.nop();
    b.asm.sltiu(reg::T7, reg::T5, (b'z' + 1) as i16);
    b.asm.beq(reg::T7, reg::ZERO, sf_u1);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::T5, -32);
    b.asm.bind(sf_u1);
    // Uppercase T6 if 'a'..='z'
    let sf_u2 = b.asm.new_label();
    b.asm.sltiu(reg::T7, reg::T6, b'a' as i16);
    b.asm.bne(reg::T7, reg::ZERO, sf_u2);
    b.asm.nop();
    b.asm.sltiu(reg::T7, reg::T6, (b'z' + 1) as i16);
    b.asm.beq(reg::T7, reg::ZERO, sf_u2);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::T6, -32);
    b.asm.bind(sf_u2);
    b.asm.bne(reg::T5, reg::T6, sf_rec_next);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_cmp_loop);
    b.asm.nop();

    // Match! Extract extent_lba (u32 LE at rec+2) into S2 and data_len (u32 LE at rec+10) into S3.
    b.asm.bind(sf_cmp_match);
    b.asm.lbu(reg::T1, reg::T0, 2);
    b.asm.lbu(reg::T2, reg::T0, 3);
    b.asm.lbu(reg::T3, reg::T0, 4);
    b.asm.lbu(reg::T4, reg::T0, 5);
    b.asm.nop();
    b.asm.sll(reg::T2, reg::T2, 8);
    b.asm.sll(reg::T3, reg::T3, 16);
    b.asm.sll(reg::T4, reg::T4, 24);
    b.asm.or(reg::S2, reg::T1, reg::T2);
    b.asm.or(reg::S2, reg::S2, reg::T3);
    b.asm.or(reg::S2, reg::S2, reg::T4);

    b.asm.lbu(reg::T1, reg::T0, 10);
    b.asm.lbu(reg::T2, reg::T0, 11);
    b.asm.lbu(reg::T3, reg::T0, 12);
    b.asm.lbu(reg::T4, reg::T0, 13);
    b.asm.nop();
    b.asm.sll(reg::T2, reg::T2, 8);
    b.asm.sll(reg::T3, reg::T3, 16);
    b.asm.sll(reg::T4, reg::T4, 24);
    b.asm.or(reg::S3, reg::T1, reg::T2);
    b.asm.or(reg::S3, reg::S3, reg::T3);
    b.asm.or(reg::S3, reg::S3, reg::T4);

    // If S5 != 0, descend into subdirectory (`S1 = S5`, continue component loop).
    let sf_found_file = b.asm.new_label();
    b.asm.beq(reg::S5, reg::ZERO, sf_found_file);
    b.asm.nop();
    b.asm.mov(reg::S1, reg::S5);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_comp_loop);
    b.asm.nop();

    // Final component matched! Populate `sceCdlFILE` at `S0`:
    // `+0: lsn`, `+4: size`, `+8..+24: name[16]`, `+24..+32: date[8]`.
    b.asm.bind(sf_found_file);
    b.asm.sw(reg::S2, reg::S0, 0);
    b.asm.sw(reg::S3, reg::S0, 4);
    b.asm.sw(reg::ZERO, reg::S0, 8);
    b.asm.sw(reg::ZERO, reg::S0, 12);
    b.asm.sw(reg::ZERO, reg::S0, 16);
    b.asm.sw(reg::ZERO, reg::S0, 20);
    // Copy up to 15 bytes of raw ISO name + NUL into `S0 + 8`.
    b.asm.lbu(reg::T1, reg::T0, 32);
    b.asm.addiu(reg::T2, reg::T0, 33);
    b.asm.addiu(reg::T3, reg::S0, 8);
    b.asm.mov(reg::T4, reg::ZERO);
    let sf_ncopy_done = b.asm.new_label();
    let sf_ncopy = b.asm.here();
    b.asm.sltiu(reg::T5, reg::T4, 15);
    b.asm.beq(reg::T5, reg::ZERO, sf_ncopy_done);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::T1, sf_ncopy_done);
    b.asm.nop();
    b.asm.lbu(reg::T5, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.sb(reg::T5, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_ncopy);
    b.asm.nop();
    b.asm.bind(sf_ncopy_done);
    b.asm.sb(reg::ZERO, reg::T3, 0);
    b.asm.sw(reg::ZERO, reg::S0, 24);
    b.asm.sw(reg::ZERO, reg::S0, 28);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_ret);
    b.asm.nop();

    b.asm.bind(sf_rec_next);
    b.asm.addu(reg::T0, reg::T0, reg::T9);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_rec_loop);
    b.asm.nop();

    b.asm.bind(sf_next_sec);
    b.asm.addiu(reg::S6, reg::S6, 1);
    b.asm.addiu(reg::S7, reg::S7, -2048);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_sec_loop);
    b.asm.nop();

    // ------------------------------------------------------------------------
    // ECMA-167 / OSTA UDF fallback (`sf_try_udf`):
    // AVDP (LBA 256, tag 2) -> MVDS (Partition tag 5 & LVD tag 6) ->
    // FSD (tag 256) -> Root File Entry (tag 261/266) -> FID (tag 257) walk.
    // ------------------------------------------------------------------------
    b.asm.bind(sf_try_udf);
    // Helper closure: reads unaligned little-endian u32 at `base + off` into `dst`
    // using `$t1..$t4` (load-delay safe).
    let emit_u32_le = |asm: &mut crate::mips::Assembler, dst: u8, base: u8, off: i16| {
        asm.lbu(reg::T1, base, off);
        asm.lbu(reg::T2, base, off + 1);
        asm.lbu(reg::T3, base, off + 2);
        asm.lbu(reg::T4, base, off + 3);
        asm.nop();
        asm.sll(reg::T2, reg::T2, 8);
        asm.sll(reg::T3, reg::T3, 16);
        asm.sll(reg::T4, reg::T4, 24);
        asm.or(dst, reg::T1, reg::T2);
        asm.or(dst, dst, reg::T3);
        asm.or(dst, dst, reg::T4);
    };

    // 1. Read Anchor Volume Descriptor Pointer (AVDP) at sector 256.
    b.asm.addiu(reg::A0, reg::ZERO, 256);
    b.jal_reloc(sub_read_sector_cached);
    b.asm.nop();

    b.asm.li32(reg::T0, IOP_CDVD_SECTOR_BUF);
    b.asm.lhu(reg::T1, reg::T0, 0); // tag id
    b.asm.addiu(reg::T2, reg::ZERO, 2); // TAG_AVDP = 2
    b.asm.bne(reg::T1, reg::T2, sf_fail);
    b.asm.nop();
    b.asm.lw(reg::S7, reg::T0, 16); // mvds_len
    b.asm.lw(reg::S6, reg::T0, 20); // mvds_loc
    b.asm.nop();
    b.asm.srl(reg::S7, reg::S7, 11); // mvds_sectors = mvds_len / 2048
    b.asm.blez(reg::S7, sf_fail);
    b.asm.nop();
    b.asm.sltiu(reg::T1, reg::S7, 65);
    let udf_vds_cap_ok = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, udf_vds_cap_ok);
    b.asm.nop();
    b.asm.addiu(reg::S7, reg::ZERO, 64);
    b.asm.bind(udf_vds_cap_ok);

    // 2. Walk MVDS for Partition Descriptor (tag 5) and Logical Volume Descriptor (tag 6).
    b.asm.addiu(reg::S2, reg::ZERO, -1); // part_start sentinel
    b.asm.addiu(reg::S3, reg::ZERO, -1); // fsd_block sentinel
    let udf_vds_loop = b.asm.here();
    let udf_vds_done = b.asm.new_label();
    let udf_vds_next = b.asm.new_label();
    b.asm.blez(reg::S7, udf_vds_done);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S6);
    b.jal_reloc(sub_read_sector_cached);
    b.asm.nop();

    b.asm.li32(reg::T0, IOP_CDVD_SECTOR_BUF);
    b.asm.lhu(reg::T1, reg::T0, 0); // tag id
    b.asm.addiu(reg::T2, reg::ZERO, 8); // TAG_TERMINATING
    b.asm.beq(reg::T1, reg::T2, udf_vds_done);
    b.asm.nop();
    let udf_chk_lvd = b.asm.new_label();
    let udf_chk_vdp = b.asm.new_label();
    b.asm.addiu(reg::T2, reg::ZERO, 5); // TAG_PARTITION
    b.asm.bne(reg::T1, reg::T2, udf_chk_lvd);
    b.asm.nop();
    b.asm.lw(reg::S2, reg::T0, 188); // Partition Starting Location
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, udf_vds_next);
    b.asm.nop();
    b.asm.bind(udf_chk_lvd);
    b.asm.addiu(reg::T2, reg::ZERO, 6); // TAG_LOGICAL_VOLUME
    b.asm.bne(reg::T1, reg::T2, udf_chk_vdp);
    b.asm.nop();
    b.asm.lw(reg::S3, reg::T0, 252); // FSD block (LongAd at BP 248..264 -> block at +252)
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, udf_vds_next);
    b.asm.nop();
    b.asm.bind(udf_chk_vdp);
    b.asm.addiu(reg::T2, reg::ZERO, 3); // TAG_VOLUME_DESCRIPTOR_POINTER
    b.asm.bne(reg::T1, reg::T2, udf_vds_next);
    b.asm.nop();
    b.asm.lw(reg::S7, reg::T0, 20); // next VDS length
    b.asm.lw(reg::S6, reg::T0, 24); // next VDS location
    b.asm.nop();
    b.asm.srl(reg::S7, reg::S7, 11);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_vds_loop);
    b.asm.nop();
    b.asm.bind(udf_vds_next);
    b.asm.addiu(reg::S6, reg::S6, 1);
    b.asm.addiu(reg::S7, reg::S7, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_vds_loop);
    b.asm.nop();

    b.asm.bind(udf_vds_done);
    b.asm.addiu(reg::T1, reg::ZERO, -1);
    b.asm.beq(reg::S2, reg::T1, sf_fail);
    b.asm.nop();
    b.asm.beq(reg::S3, reg::T1, sf_fail);
    b.asm.nop();
    b.asm.sw(reg::S2, reg::SP, 36); // save part_start

    // 3. Read File Set Descriptor (tag 256) at `part_start + fsd_block`.
    b.asm.addu(reg::A0, reg::S2, reg::S3);
    b.jal_reloc(sub_read_sector_cached);
    b.asm.nop();

    b.asm.li32(reg::T0, IOP_CDVD_SECTOR_BUF);
    b.asm.lhu(reg::T1, reg::T0, 0);
    b.asm.addiu(reg::T2, reg::ZERO, 256); // TAG_FILE_SET
    b.asm.bne(reg::T1, reg::T2, sf_fail);
    b.asm.nop();
    b.asm.lw(reg::S2, reg::T0, 404); // Root Directory ICB block (LongAd at BP 400..416)
    b.asm.nop();

    // 4. UDF component walk loop (`S2 = current directory ICB block`, `S1 = path cursor`).
    let udf_comp_loop = b.asm.here();
    let udf_skip_sep_done = b.asm.new_label();
    let udf_skip_sep = b.asm.here();
    b.asm.lbu(reg::T1, reg::S1, 0);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'\\' as i16);
    let udf_adv_sep = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, udf_adv_sep);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'/' as i16);
    b.asm.bne(reg::T1, reg::T2, udf_skip_sep_done);
    b.asm.nop();
    b.asm.bind(udf_adv_sep);
    b.asm.addiu(reg::S1, reg::S1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_skip_sep);
    b.asm.nop();
    b.asm.bind(udf_skip_sep_done);

    // Measure component length `S4` and next cursor `S5` (0 if final component).
    b.asm.mov(reg::T0, reg::S1);
    let udf_len_done = b.asm.new_label();
    let udf_len_loop = b.asm.here();
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, udf_len_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'\\' as i16);
    b.asm.beq(reg::T1, reg::T2, udf_len_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'/' as i16);
    b.asm.beq(reg::T1, reg::T2, udf_len_done);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b';' as i16);
    b.asm.beq(reg::T1, reg::T2, udf_len_done);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_len_loop);
    b.asm.nop();
    b.asm.bind(udf_len_done);
    b.asm.subu(reg::S4, reg::T0, reg::S1);
    b.asm.beq(reg::S4, reg::ZERO, sf_fail);
    b.asm.nop();

    b.asm.mov(reg::S5, reg::ZERO);
    let udf_is_dir_sep = b.asm.new_label();
    let udf_next_set = b.asm.new_label();
    b.asm.addiu(reg::T2, reg::ZERO, b'\\' as i16);
    b.asm.beq(reg::T1, reg::T2, udf_is_dir_sep);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, b'/' as i16);
    b.asm.bne(reg::T1, reg::T2, udf_next_set);
    b.asm.nop();
    b.asm.bind(udf_is_dir_sep);
    b.asm.mov(reg::S5, reg::T0);
    b.asm.bind(udf_next_set);

    // Strip optional trailing '.' from caller component (`\FOO.;1` -> `FOO`).
    let udf_cdot_done = b.asm.new_label();
    b.asm.addiu(reg::T2, reg::S4, -1);
    b.asm.addu(reg::T2, reg::S1, reg::T2);
    b.asm.lbu(reg::T3, reg::T2, 0);
    b.asm.addiu(reg::T4, reg::ZERO, b'.' as i16);
    b.asm.bne(reg::T3, reg::T4, udf_cdot_done);
    b.asm.nop();
    b.asm.addiu(reg::S4, reg::S4, -1);
    b.asm.beq(reg::S4, reg::ZERO, sf_fail);
    b.asm.nop();
    b.asm.bind(udf_cdot_done);

    // Read current directory File Entry (tag 261 or 266) at `part_start + S2`.
    b.asm.lw(reg::T0, reg::SP, 36); // part_start
    b.asm.nop();
    b.asm.addu(reg::A0, reg::T0, reg::S2);
    b.jal_reloc(sub_read_sector_cached);
    b.asm.nop();

    b.asm.li32(reg::T0, IOP_CDVD_SECTOR_BUF);
    b.asm.lhu(reg::T1, reg::T0, 0); // tag id
    b.asm.addiu(reg::T2, reg::ZERO, 261); // TAG_FILE_ENTRY
    let udf_fe_ext = b.asm.new_label();
    let udf_fe_parsed = b.asm.new_label();
    b.asm.bne(reg::T1, reg::T2, udf_fe_ext);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T0, 168); // L_EA
    b.asm.addiu(reg::T4, reg::ZERO, 176); // ea_base
    b.asm.beq(reg::ZERO, reg::ZERO, udf_fe_parsed);
    b.asm.nop();
    b.asm.bind(udf_fe_ext);
    b.asm.addiu(reg::T2, reg::ZERO, 266); // TAG_EXTENDED_FILE_ENTRY
    b.asm.bne(reg::T1, reg::T2, sf_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T0, 208); // L_EA
    b.asm.addiu(reg::T4, reg::ZERO, 216); // ea_base
    b.asm.bind(udf_fe_parsed);
    b.asm.addu(reg::T5, reg::T4, reg::T3); // ad_start offset inside sector
    b.asm.lw(reg::S7, reg::T0, 56); // info_length (low 32)
    b.asm.lhu(reg::T6, reg::T0, 34); // icb_flags
    b.asm.nop();
    b.asm.andi(reg::T6, reg::T6, 7); // ad_type

    // `ad_type == 3`: inline FIDs directly inside the File Entry sector.
    let udf_dir_ext = b.asm.new_label();
    let udf_fid_loop = b.asm.new_label();
    b.asm.addiu(reg::T7, reg::ZERO, 3);
    b.asm.bne(reg::T6, reg::T7, udf_dir_ext);
    b.asm.nop();
    b.asm.addu(reg::T0, reg::T0, reg::T5); // T0 = inline FID start
    b.asm.addu(reg::T8, reg::T0, reg::S7); // T8 = inline FID end
    b.asm.mov(reg::S7, reg::ZERO); // no more sectors after inline data
    b.asm.beq(reg::ZERO, reg::ZERO, udf_fid_loop);
    b.asm.nop();

    // `ad_type == 0` (short_ad) or `1` (long_ad): block number is at `ad_start + 4`.
    b.asm.bind(udf_dir_ext);
    b.asm.sltiu(reg::T7, reg::T6, 2);
    b.asm.beq(reg::T7, reg::ZERO, sf_fail);
    b.asm.nop();
    b.asm.addu(reg::T0, reg::T0, reg::T5);
    emit_u32_le(&mut b.asm, reg::S6, reg::T0, 4); // dir extent block
    b.asm.lw(reg::T1, reg::SP, 36); // part_start
    b.asm.nop();
    b.asm.addu(reg::S6, reg::S6, reg::T1); // dir_lba

    let udf_sec_loop = b.asm.here();
    b.asm.blez(reg::S7, sf_fail);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S6);
    b.jal_reloc(sub_read_sector_cached);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_CDVD_SECTOR_BUF);
    b.asm.mov(reg::T1, reg::S7);
    b.asm.sltiu(reg::T2, reg::T1, 2049);
    let udf_chunk_ok = b.asm.new_label();
    b.asm.bne(reg::T2, reg::ZERO, udf_chunk_ok);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 2048);
    b.asm.bind(udf_chunk_ok);
    b.asm.addu(reg::T8, reg::T0, reg::T1);

    // Walk File Identifier Descriptors (tag 257) in `[T0, T8)`.
    let udf_next_sec = b.asm.new_label();
    let udf_fid_next = b.asm.new_label();
    b.asm.bind(udf_fid_loop);
    b.asm.addiu(reg::T1, reg::T0, 38);
    b.asm.sltu(reg::T2, reg::T8, reg::T1); // T8 < T0 + 38?
    b.asm.bne(reg::T2, reg::ZERO, udf_next_sec);
    b.asm.nop();
    // Verify FID tag_id == 257 (`0x0101` LE).
    b.asm.lbu(reg::T1, reg::T0, 0);
    b.asm.lbu(reg::T2, reg::T0, 1);
    b.asm.nop();
    b.asm.sll(reg::T2, reg::T2, 8);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.addiu(reg::T2, reg::ZERO, 257);
    b.asm.bne(reg::T1, reg::T2, udf_next_sec);
    b.asm.nop();

    // Compute `fid_len = (38 + L_IU + L_FI + 3) & !3` into `$t9`.
    b.asm.lbu(reg::T3, reg::T0, 19); // L_FI
    b.asm.lbu(reg::T4, reg::T0, 36); // L_IU lo
    b.asm.lbu(reg::T5, reg::T0, 37); // L_IU hi
    b.asm.nop();
    b.asm.sll(reg::T5, reg::T5, 8);
    b.asm.or(reg::T4, reg::T4, reg::T5); // L_IU
    b.asm.addiu(reg::T9, reg::T4, 38);
    b.asm.addu(reg::T9, reg::T9, reg::T3);
    b.asm.addiu(reg::T9, reg::T9, 3);
    b.asm.addiu(reg::T1, reg::ZERO, -4);
    b.asm.and(reg::T9, reg::T9, reg::T1);
    b.asm.beq(reg::T9, reg::ZERO, udf_next_sec);
    b.asm.nop();

    // Skip deleted (bit 2) and parent (bit 3) entries, and empty names (`L_FI < 2`).
    b.asm.lbu(reg::T1, reg::T0, 18); // File Characteristics
    b.asm.sltiu(reg::T2, reg::T3, 2); // fills load-delay slot
    b.asm.bne(reg::T2, reg::ZERO, udf_fid_next);
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 0x0C);
    b.asm.bne(reg::T1, reg::ZERO, udf_fid_next);
    b.asm.nop();

    // Decode OSTA CS0 name at `name_ptr = T0 + 38 + L_IU`:
    //   comp_id == 8  -> char_ptr = name_ptr + 1, char_len = L_FI - 1, stride = 1
    //   comp_id == 16 -> char_ptr = name_ptr + 2, char_len = (L_FI - 1) >> 1, stride = 2
    b.asm.addiu(reg::T2, reg::T0, 38);
    b.asm.addu(reg::T2, reg::T2, reg::T4); // name_ptr
    b.asm.lbu(reg::T1, reg::T2, 0); // comp_id
    b.asm.addiu(reg::T5, reg::ZERO, 8);
    let udf_try_cs16 = b.asm.new_label();
    let udf_cs_ready = b.asm.new_label();
    b.asm.bne(reg::T1, reg::T5, udf_try_cs16);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T2, 1); // char_ptr
    b.asm.addiu(reg::T3, reg::T3, -1); // char_len
    b.asm.addiu(reg::T5, reg::ZERO, 1); // stride = 1
    b.asm.beq(reg::ZERO, reg::ZERO, udf_cs_ready);
    b.asm.nop();
    b.asm.bind(udf_try_cs16);
    b.asm.addiu(reg::T5, reg::ZERO, 16);
    b.asm.bne(reg::T1, reg::T5, udf_fid_next);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T2, 2); // char_ptr (low byte of first BE u16)
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.srl(reg::T3, reg::T3, 1); // char_len
    b.asm.addiu(reg::T5, reg::ZERO, 2); // stride = 2

    b.asm.bind(udf_cs_ready);
    b.asm.bne(reg::T3, reg::S4, udf_fid_next);
    b.asm.nop();

    // Case-insensitive ASCII comparison of `S4` chars between `S1` and `T2` (stride `T5`).
    b.asm.mov(reg::T4, reg::ZERO); // index i
    b.asm.mov(reg::T6, reg::T2); // cursor in FID name
    let udf_cmp_match = b.asm.new_label();
    let udf_cmp_loop = b.asm.here();
    b.asm.beq(reg::T4, reg::S4, udf_cmp_match);
    b.asm.nop();
    b.asm.addu(reg::T1, reg::S1, reg::T4);
    b.asm.lbu(reg::T1, reg::T1, 0);
    b.asm.lbu(reg::T7, reg::T6, 0);
    b.asm.nop();
    let udf_u1 = b.asm.new_label();
    b.asm.sltiu(reg::T3, reg::T1, b'a' as i16);
    b.asm.bne(reg::T3, reg::ZERO, udf_u1);
    b.asm.nop();
    b.asm.sltiu(reg::T3, reg::T1, (b'z' + 1) as i16);
    b.asm.beq(reg::T3, reg::ZERO, udf_u1);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::T1, -32);
    b.asm.bind(udf_u1);
    let udf_u2 = b.asm.new_label();
    b.asm.sltiu(reg::T3, reg::T7, b'a' as i16);
    b.asm.bne(reg::T3, reg::ZERO, udf_u2);
    b.asm.nop();
    b.asm.sltiu(reg::T3, reg::T7, (b'z' + 1) as i16);
    b.asm.beq(reg::T3, reg::ZERO, udf_u2);
    b.asm.nop();
    b.asm.addiu(reg::T7, reg::T7, -32);
    b.asm.bind(udf_u2);
    b.asm.bne(reg::T1, reg::T7, udf_fid_next);
    b.asm.nop();
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.addu(reg::T6, reg::T6, reg::T5);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_cmp_loop);
    b.asm.nop();

    // Matched! Save `char_ptr` (`T2`) and `stride` (`T5`), extract child ICB block (`T0 + 24`).
    b.asm.bind(udf_cmp_match);
    b.asm.sw(reg::T2, reg::SP, 44);
    b.asm.sw(reg::T5, reg::SP, 40);
    emit_u32_le(&mut b.asm, reg::S2, reg::T0, 24);

    // If `S5 != 0`, descend into subdirectory (`S1 = S5`, continue component walk).
    let udf_found_file = b.asm.new_label();
    b.asm.beq(reg::S5, reg::ZERO, udf_found_file);
    b.asm.nop();
    b.asm.mov(reg::S1, reg::S5);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_comp_loop);
    b.asm.nop();

    // Final component matched: copy up to 15 ASCII chars into `S0 + 8` while
    // `IOP_CDVD_SECTOR_BUF` still holds the FID, then read the file's File Entry.
    b.asm.bind(udf_found_file);
    b.asm.sw(reg::ZERO, reg::S0, 8);
    b.asm.sw(reg::ZERO, reg::S0, 12);
    b.asm.sw(reg::ZERO, reg::S0, 16);
    b.asm.sw(reg::ZERO, reg::S0, 20);
    b.asm.lw(reg::T2, reg::SP, 44); // char_ptr
    b.asm.lw(reg::T5, reg::SP, 40); // stride
    b.asm.addiu(reg::T3, reg::S0, 8); // dst name[16]
    b.asm.mov(reg::T4, reg::ZERO);
    let udf_ncp_done = b.asm.new_label();
    let udf_ncp = b.asm.here();
    b.asm.sltiu(reg::T1, reg::T4, 15);
    b.asm.beq(reg::T1, reg::ZERO, udf_ncp_done);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::S4, udf_ncp_done);
    b.asm.nop();
    b.asm.lbu(reg::T1, reg::T2, 0);
    b.asm.addu(reg::T2, reg::T2, reg::T5);
    b.asm.sb(reg::T1, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_ncp);
    b.asm.nop();
    b.asm.bind(udf_ncp_done);
    b.asm.sb(reg::ZERO, reg::T3, 0);

    // Read child File Entry at `part_start + S2`.
    b.asm.lw(reg::T0, reg::SP, 36); // part_start
    b.asm.nop();
    b.asm.addu(reg::A0, reg::T0, reg::S2);
    b.jal_reloc(sub_read_sector_cached);
    b.asm.nop();

    b.asm.li32(reg::T0, IOP_CDVD_SECTOR_BUF);
    b.asm.lhu(reg::T1, reg::T0, 0);
    b.asm.addiu(reg::T2, reg::ZERO, 261); // TAG_FILE_ENTRY
    let udf_cfe_ext = b.asm.new_label();
    let udf_cfe_parsed = b.asm.new_label();
    b.asm.bne(reg::T1, reg::T2, udf_cfe_ext);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T0, 168); // L_EA
    b.asm.addiu(reg::T4, reg::ZERO, 176);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_cfe_parsed);
    b.asm.nop();
    b.asm.bind(udf_cfe_ext);
    b.asm.addiu(reg::T2, reg::ZERO, 266); // TAG_EXTENDED_FILE_ENTRY
    b.asm.bne(reg::T1, reg::T2, sf_fail);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T0, 208); // L_EA
    b.asm.addiu(reg::T4, reg::ZERO, 216);
    b.asm.bind(udf_cfe_parsed);
    b.asm.addu(reg::T5, reg::T4, reg::T3); // ad_start
    b.asm.lw(reg::S3, reg::T0, 56); // file_size
    b.asm.lhu(reg::T6, reg::T0, 34); // icb_flags
    b.asm.nop();
    b.asm.andi(reg::T6, reg::T6, 7); // ad_type
    b.asm.addu(reg::T0, reg::T0, reg::T5);

    let udf_ad_ext = b.asm.new_label();
    let udf_have_blk = b.asm.new_label();
    b.asm.sltiu(reg::T7, reg::T6, 2); // ad_type 0 (short_ad) or 1 (long_ad)
    b.asm.beq(reg::T7, reg::ZERO, udf_ad_ext);
    b.asm.nop();
    emit_u32_le(&mut b.asm, reg::S2, reg::T0, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_have_blk);
    b.asm.nop();
    b.asm.bind(udf_ad_ext);
    b.asm.addiu(reg::T7, reg::ZERO, 2); // ad_type 2 (ext_ad)
    b.asm.bne(reg::T6, reg::T7, sf_fail);
    b.asm.nop();
    emit_u32_le(&mut b.asm, reg::S2, reg::T0, 12);

    b.asm.bind(udf_have_blk);
    b.asm.lw(reg::T1, reg::SP, 36); // part_start
    b.asm.nop();
    b.asm.addu(reg::S2, reg::S2, reg::T1); // file_lba
    b.asm.sw(reg::S2, reg::S0, 0);
    b.asm.sw(reg::S3, reg::S0, 4);
    b.asm.sw(reg::ZERO, reg::S0, 24);
    b.asm.sw(reg::ZERO, reg::S0, 28);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sf_ret);
    b.asm.nop();

    b.asm.bind(udf_fid_next);
    b.asm.addu(reg::T0, reg::T0, reg::T9);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_fid_loop);
    b.asm.nop();

    b.asm.bind(udf_next_sec);
    b.asm.addiu(reg::S6, reg::S6, 1);
    b.asm.addiu(reg::S7, reg::S7, -2048);
    b.asm.beq(reg::ZERO, reg::ZERO, udf_sec_loop);
    b.asm.nop();

    b.asm.bind(sf_fail);
    b.asm.mov(reg::V0, reg::ZERO);

    b.asm.bind(sf_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::S5, reg::SP, 20);
    b.asm.lw(reg::S6, reg::SP, 24);
    b.asm.lw(reg::S7, reg::SP, 28);
    b.asm.lw(reg::RA, reg::SP, 32);
    b.asm.addiu(reg::SP, reg::SP, 56);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Bh sceCdSync($a0 = mode: 0 blocking, 1 non-blocking)
    b.asm.bind(lbl_sync);
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.li32(reg::T5, IOP_DMA_LO_BASE + 0x30);
    let sync_nb = b.asm.new_label();
    b.asm.bne(reg::A0, reg::ZERO, sync_nb);
    b.asm.nop();
    let sync_wait = b.asm.here();
    b.asm.lbu(reg::T1, reg::T0, 0x01); // N_STATUS
    b.asm.lw(reg::T2, reg::T5, 0x08); // D3_CHCR
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 0x80); // BUSY
    b.asm.bne(reg::T1, reg::ZERO, sync_wait);
    b.asm.nop();
    b.asm.lui(reg::T3, 0x0100);
    b.asm.and(reg::T2, reg::T2, reg::T3);
    b.asm.bne(reg::T2, reg::ZERO, sync_wait);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(sync_nb);
    b.asm.lbu(reg::T1, reg::T0, 0x01);
    b.asm.nop();
    b.asm.srl(reg::V0, reg::T1, 7);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Ch sceCdGetDiskType()
    b.asm.bind(lbl_disk_type);
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.lbu(reg::V0, reg::T0, 0x0B);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Dh sceCdDiskReady($a0 = mode): returns 2 (ready) or 6 (not ready).
    b.asm.bind(lbl_disk_ready);
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.lbu(reg::T1, reg::T0, 0x01);
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 0x80);
    let dr_busy = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, dr_busy);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 2);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(dr_busy);
    b.asm.addiu(reg::V0, reg::ZERO, 6);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Fh sceCdStop(): invalidate sector cache, N-cmd 03h + completion callback (6).
    b.asm.bind(lbl_stop);
    let stop_ret = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.jal_reloc(lbl_cdvd_lock);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, stop_ret);
    b.asm.nop();
    b.la_reloc(reg::T0, lbl_cdvd_cache_meta);
    b.asm.sw(reg::ZERO, reg::T0, 4);
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.addiu(reg::T1, reg::ZERO, 0x03);
    b.asm.sb(reg::T1, reg::T0, 0x00);
    b.asm.addiu(reg::A0, reg::ZERO, 6); // SCECdFuncStop
    b.jal_reloc(lbl_wait_ncmd_and_cb);
    b.asm.nop();
    b.asm.bind(stop_ret);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Internal helper: acquires `STATE_CDVD_LOCK` before issuing an N-command
    // or arming IOP DMA ch 3, yielding via `STATE_CDVD_YIELD_FN` while another
    // thread holds the drive so concurrent `sceCdRead` and `sceCdSearchFile`
    // calls serialize cleanly instead of clobbering `N_CMD` and `D3_CHCR`.
    b.asm.bind(lbl_cdvd_lock);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::RA, reg::SP, 16);
    let lock_try = b.asm.here();
    let lock_yield = b.asm.new_label();
    let lock_done = b.asm.new_label();
    b.asm.mfc0(reg::T0, cop0::STATUS);
    b.asm.addiu(reg::T1, reg::ZERO, -2);
    b.asm.and(reg::T1, reg::T0, reg::T1);
    b.asm.mtc0(reg::T1, cop0::STATUS);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::ZERO, STATE_CDVD_LOCK);
    b.asm.nop();
    b.asm.bne(reg::T2, reg::ZERO, lock_yield);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.sw(reg::T2, reg::ZERO, STATE_CDVD_LOCK);
    b.asm.mtc0(reg::T0, cop0::STATUS);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, lock_done);
    b.asm.nop();

    b.asm.bind(lock_yield);
    b.asm.mtc0(reg::T0, cop0::STATUS);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::T8, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.lw(reg::T9, reg::ZERO, STATE_CDVD_YIELD_FN);
    b.asm.lw(reg::T4, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.sltiu(reg::T8, reg::T8, 2);
    b.asm.bne(reg::T8, reg::ZERO, lock_done);
    b.asm.nop();
    b.asm.bne(reg::T4, reg::ZERO, lock_done);
    b.asm.nop();
    b.asm.beq(reg::T9, reg::ZERO, lock_done);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T9);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, lock_try);
    b.asm.nop();

    b.asm.bind(lock_done);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Internal helper: waits for N_STATUS BUSY == 0 (yielding on worker threads
    // outside interrupt context), then invokes `lbl_fire_cb($a0)` and returns 1.
    b.asm.bind(lbl_wait_ncmd_and_cb);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.mov(reg::S0, reg::A0); // func_code
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    let wn_loop = b.asm.here();
    let wn_done = b.asm.new_label();
    b.asm.lbu(reg::T1, reg::T0, 0x01); // N_STATUS
    b.asm.nop();
    b.asm.andi(reg::T1, reg::T1, 0x80); // BUSY
    b.asm.beq(reg::T1, reg::ZERO, wn_done);
    b.asm.nop();
    b.asm.lw(reg::T8, reg::ZERO, STATE_TH_CUR_TID);
    b.asm.lw(reg::T9, reg::ZERO, STATE_CDVD_YIELD_FN);
    b.asm.lw(reg::T4, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.sltiu(reg::T8, reg::T8, 2);
    b.asm.bne(reg::T8, reg::ZERO, wn_loop);
    b.asm.nop();
    b.asm.bne(reg::T4, reg::ZERO, wn_loop);
    b.asm.nop();
    b.asm.beq(reg::T9, reg::ZERO, wn_loop);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T9);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.beq(reg::ZERO, reg::ZERO, wn_loop);
    b.asm.nop();
    b.asm.bind(wn_done);
    b.asm.addiu(reg::T1, reg::ZERO, 0x03);
    b.asm.sb(reg::T1, reg::T0, 0x04); // ack CDVD I_STAT (DATA_READY | CMD_COMPLETE)
    b.asm.sw(reg::ZERO, reg::ZERO, STATE_CDVD_LOCK);
    b.asm.mov(reg::A0, reg::S0);
    b.jal_reloc(lbl_fire_cb);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Internal helper: invokes `STATE_CDVD_CALLBACK_FN($a0)` inside interrupt
    // context (`STATE_INTR_DEPTH = 1`), preserving prior depth across calls.
    b.asm.bind(lbl_fire_cb);
    b.asm.lw(reg::T0, reg::ZERO, STATE_CDVD_CALLBACK_FN);
    b.asm.nop();
    let cb_skip = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, cb_skip);
    b.asm.nop();
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.lw(reg::S0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.jalr(reg::RA, reg::T0);
    b.asm.nop();
    b.asm.sw(reg::S0, reg::ZERO, STATE_INTR_DEPTH);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.bind(cb_skip);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Ch sceCdStatus()
    b.asm.bind(lbl_status);
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.lbu(reg::V0, reg::T0, 0x06);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Dh sceCdApplySCmd($a0 = cmd, $a1 = input, $a2 = size, $a3 = output):
    // Pushes `size` input bytes to S_PARAM (`+0x13`), triggers S_CMD (`+0x12`),
    // waits for S_STATUS bit 7 (BUSY) == 0, drains S_RESULT (`+0x14`) while
    // bit 6 (NO_DATA) == 0.
    b.asm.bind(lbl_apply_scmd);
    b.asm.li32(reg::T0, IOP_CDVD_BASE);
    b.asm.mov(reg::T1, reg::A1);
    b.asm.mov(reg::T2, reg::A2);
    let sp_loop = b.asm.here();
    let sp_done = b.asm.new_label();
    b.asm.blez(reg::T2, sp_done);
    b.asm.nop();
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.sb(reg::T3, reg::T0, 0x13);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, sp_loop);
    b.asm.nop();
    b.asm.bind(sp_done);

    b.asm.sb(reg::A0, reg::T0, 0x12); // S_CMD
    let s_wait = b.asm.here();
    b.asm.lbu(reg::T3, reg::T0, 0x13); // S_STATUS
    b.asm.nop();
    b.asm.andi(reg::T4, reg::T3, 0x80);
    b.asm.bne(reg::T4, reg::ZERO, s_wait);
    b.asm.nop();

    b.asm.mov(reg::T1, reg::A3);
    let sr_loop = b.asm.here();
    let sr_done = b.asm.new_label();
    b.asm.lbu(reg::T3, reg::T0, 0x13); // S_STATUS
    b.asm.nop();
    b.asm.andi(reg::T4, reg::T3, 0x40); // NO_DATA
    b.asm.bne(reg::T4, reg::ZERO, sr_done);
    b.asm.nop();
    b.asm.lbu(reg::T5, reg::T0, 0x14); // S_RESULT
    b.asm.nop();
    b.asm.beq(reg::T1, reg::ZERO, sr_loop);
    b.asm.nop();
    b.asm.sb(reg::T5, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, sr_loop);
    b.asm.nop();
    b.asm.bind(sr_done);

    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Fh sceCdOpenConfig($a0 = block, $a1 = mode, $a2 = block_count, $a3 = result*) -> 0
    b.asm.bind(lbl_open_cfg);
    let oc_null = b.asm.new_label();
    b.asm.beq(reg::A3, reg::ZERO, oc_null);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::A3, 0);
    b.asm.bind(oc_null);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 20h sceCdCloseConfig($a0 = result*) -> 0
    b.asm.bind(lbl_close_cfg);
    let cc_null = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, cc_null);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::A0, 0);
    b.asm.bind(cc_null);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 21h/22h sceCdReadConfig/sceCdWriteConfig($a0 = buff, $a1 = result*) -> 0
    b.asm.bind(lbl_rw_cfg);
    let rwc_null = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, rwc_null);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::A1, 0);
    b.asm.bind(rwc_null);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 23h sceCdReadKey($a0, $a1, $a2, $a3) -> 0 (no MagicGate keys).
    b.asm.bind(lbl_read_key);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 25h sceCdCallback($a0 = func): records completion callback and returns previous.
    b.asm.bind(lbl_callback);
    b.asm.lw(reg::V0, reg::ZERO, STATE_CDVD_CALLBACK_FN);
    b.asm.sw(reg::A0, reg::ZERO, STATE_CDVD_CALLBACK_FN);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Eh / 24h / 26h / 27h / 33h / 4Bh / 72h (`sceCdMmode`, `ps2tek` "BIOS IOP CDVDMAN"): return 1.
    b.asm.bind(lbl_ret_one);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 2Ch sceCdGetReadPos(): returns 0 when no async read is in progress.
    b.asm.bind(lbl_ret_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `rom0:CDVDFSV` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP
/// CDVDFSV", "SIF RPC System Servers").
///
/// Registers the documented SIF RPC servers (`80000592h` Init, `80000593h`
/// SCmd, `80000595h` NCmd, `80000597h` SearchFile, `8000059Ah` DiskReady,
/// `8000059Ch` DiskReady v2) plus the early-SDK server `80000596h` probed
/// during `sceCdInit` on `IOPRP15..22` titles. Both `80000595h` and
/// `80000597h` run on a priority-32 `THREADMAN` worker thread so CDVD
/// operations serialize cleanly and keep IOP DMA ch 10 (`SIF1`) armed.
///
/// **Not known:** exact retail RPC payload structs (`docs/hw/bios.md`).
/// Minimal provisional handlers bridge directly to `CDVDMAN`.
#[must_use]
pub fn build_cdvdfsv_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_ncmd_thread = b.asm.new_label();
    let lbl_cdvd_yield = b.asm.new_label();
    let lbl_rpc_init = b.asm.new_label();
    let lbl_rpc_scmd = b.asm.new_label();
    let lbl_rpc_ncmd = b.asm.new_label();
    let lbl_rpc_0596 = b.asm.new_label();
    let lbl_rpc_search = b.asm.new_label();
    let lbl_rpc_ready = b.asm.new_label();
    let sub_cd_read_to_ee = b.asm.new_label();
    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04]);
    let imp_alloc = sm_stubs[0];
    let sc_stubs = b.emit_import_table(EXPORT_NAME_SIFCMD, 0x0101, &[0x11, 0x13, 0x16, 0x17]);
    let imp_reg_rpc = sc_stubs[0];
    let imp_set_queue = sc_stubs[1];
    let imp_rpc_loop = sc_stubs[2];
    let imp_get_other_data = sc_stubs[3];
    let th_stubs = b.emit_import_table(EXPORT_NAME_THBASE, 0x0101, &[0x04, 0x06, 0x14, 0x21]);
    let imp_create_th = th_stubs[0];
    let imp_start_th = th_stubs[1];
    let imp_get_tid = th_stubs[2];
    let imp_delay_th = th_stubs[3];
    let sif_stubs = b.emit_import_table(EXPORT_NAME_SIFMAN, 0x0101, &[0x07]);
    let imp_sif_set_dma = sif_stubs[0];
    let cd_stubs = b.emit_import_table(
        EXPORT_NAME_CDVDMAN,
        0x0101,
        &[0x04, 0x05, 0x06, 0x07, 0x0A, 0x0B, 0x0C, 0x0D, 0x0F, 0x1C, 0x1D],
    );
    let imp_cd_init = cd_stubs[0];
    let imp_cd_standby = cd_stubs[1];
    let imp_cd_read = cd_stubs[2];
    let imp_cd_seek = cd_stubs[3];
    let imp_cd_search = cd_stubs[4];
    let imp_cd_sync = cd_stubs[5];
    let imp_cd_type = cd_stubs[6];
    let imp_cd_ready = cd_stubs[7];
    let imp_cd_stop = cd_stubs[8];
    let imp_cd_status = cd_stubs[9];
    let imp_cd_scmd = cd_stubs[10];

    // Module-private `sceCdSt*` streaming state (2 words):
    //   +0: stream_bufmax (set by `StInit` cmd=5; fallback 16 when 0)
    //   +4: stream_active (1 after `StStart`/`StSeek`/`StResume`, 0 after `StInit`/`StStop`)
    let lbl_stream_state = b.asm.here();
    b.asm.emit(0);
    b.asm.emit(0);

    // 00h _start: register the 5 fast non-blocking servers inline, install the
    // `STATE_CDVD_YIELD_FN` helper, allocate the 32 KB multi-sector read buffer,
    // and spawn a priority-32 `THREADMAN` RPC server thread for `80000595h`
    // (`CdNCmd`) and `80000597h` (`CdSearchFile`).
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::S0, reg::SP, 32);
    b.asm.sw(reg::RA, reg::SP, 36);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.addiu(reg::A1, reg::ZERO, 3200); // 5 x 640 B inline server slots
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    let done = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, done);
    b.asm.nop();
    b.asm.mov(reg::S0, reg::V0);

    for (idx, (sid, handler)) in [
        (SID_CDVDFSV_INIT, lbl_rpc_init),
        (SID_CDVDFSV_SCMD, lbl_rpc_scmd),
        (SID_CDVDFSV_0596, lbl_rpc_0596),
        (SID_CDVDFSV_DISKREADY, lbl_rpc_ready),
        (SID_CDVDFSV_DISKREADY_V2, lbl_rpc_ready),
    ]
    .into_iter()
    .enumerate()
    {
        let off = (idx * 640) as i16;
        b.asm.addiu(reg::A0, reg::S0, off); // sd (+0..+72)
        b.asm.li32(reg::A1, sid);
        b.la_reloc(reg::A2, handler);
        b.asm.addiu(reg::A3, reg::S0, off + 128); // 512 B RPC buffer
        b.asm.sw(reg::ZERO, reg::SP, 16);
        b.asm.sw(reg::ZERO, reg::SP, 20);
        b.asm.sw(reg::ZERO, reg::SP, 24);
        b.jal_reloc(imp_reg_rpc);
        b.asm.nop();
    }

    // Allocate 32 KB (16-sector) staging buffer for multi-sector `sceCdRead` / `StRead`.
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.li32(reg::A1, 32768);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::ZERO, STATE_CDVD_READ_BUF);

    // Install yield helper for `CDVDMAN` sector waits.
    b.la_reloc(reg::T0, lbl_cdvd_yield);
    b.asm.sw(reg::T0, reg::ZERO, STATE_CDVD_YIELD_FN);

    // Spawn priority-32 `THREADMAN` thread (4 KB stack) for `SID_CDVDFSV_NCMD`.
    b.asm.li32(reg::T0, 0x0200_0000); // TH_C
    b.asm.sw(reg::T0, reg::SP, 0); // attr
    b.asm.sw(reg::ZERO, reg::SP, 4); // option
    b.la_reloc(reg::T0, lbl_ncmd_thread);
    b.asm.sw(reg::T0, reg::SP, 8); // entry
    b.asm.li32(reg::T0, 0x1000); // 4 KB stack
    b.asm.sw(reg::T0, reg::SP, 12); // stacksize
    b.asm.addiu(reg::T0, reg::ZERO, 32); // priority 32 (below audio/VBlank drivers)
    b.asm.sw(reg::T0, reg::SP, 16); // priority
    b.asm.mov(reg::A0, reg::SP);
    b.jal_reloc(imp_create_th);
    b.asm.nop();
    b.asm.blez(reg::V0, done);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::V0);
    b.asm.mov(reg::A1, reg::ZERO);
    b.jal_reloc(imp_start_th);
    b.asm.nop();

    b.asm.bind(done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 32);
    b.asm.lw(reg::RA, reg::SP, 36);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Yield helper called by `CDVDMAN` during DMA sector waits: sleep 1 us so
    // `LOADCORE`'s idle loop and hardware CDVD/DMA IRQs service VBlank, SPU2
    // AutoDMA, PADMAN, and game threads without deadlocking behind spinning
    // lower-priority threads.
    b.asm.bind(lbl_cdvd_yield);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::A0, reg::ZERO, 1);
    b.jal_reloc(imp_delay_th);
    b.asm.nop();
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Priority-32 RPC server thread for `SID_CDVDFSV_NCMD` (`80000595h`) and
    // `SID_CDVDFSV_SEARCH` (`80000597h`). Running both on the worker queue
    // serializes CDVD hardware access, keeps IOP DMA ch 10 (`SIF1`) armed, and
    // lets `CDVDMAN` yield cleanly via `DelayThread(1)` without stalling
    // VBlank, SPU2 AutoDMA, or other SIF1 packets.
    b.asm.bind(lbl_ncmd_thread);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.mov(reg::A0, reg::ZERO);
    // qd (+0), 2x80B sds (+64,+144), 1024B ncmd_buf (+256 for 788B sceCdReadChain),
    // and 512B search_buf (+1280).
    b.asm.addiu(reg::A1, reg::ZERO, 2048);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    let ncmd_th_fail = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, ncmd_th_fail);
    b.asm.nop();
    b.asm.mov(reg::S0, reg::V0);
    b.jal_reloc(imp_get_tid);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S0); // qd
    b.asm.mov(reg::A1, reg::V0); // thread_id
    b.jal_reloc(imp_set_queue);
    b.asm.nop();
    for (sd_off, sid, handler, buf_off) in [
        (64i16, SID_CDVDFSV_NCMD, lbl_rpc_ncmd, 256i16),
        (144i16, SID_CDVDFSV_SEARCH, lbl_rpc_search, 1280i16),
    ] {
        b.asm.addiu(reg::A0, reg::S0, sd_off);
        b.asm.li32(reg::A1, sid);
        b.la_reloc(reg::A2, handler);
        b.asm.addiu(reg::A3, reg::S0, buf_off);
        b.asm.sw(reg::ZERO, reg::SP, 16); // cfunc
        b.asm.sw(reg::ZERO, reg::SP, 20); // cbuf
        b.asm.sw(reg::S0, reg::SP, 24); // qd
        b.jal_reloc(imp_reg_rpc);
        b.asm.nop();
    }
    b.asm.mov(reg::A0, reg::S0);
    b.jal_reloc(imp_rpc_loop);
    b.asm.nop();
    b.asm.bind(ncmd_th_fail);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 80000596h early-SDK CDVDFSV server (observed bound and called during
    // `sceCdInit` on `IOPRP15..22` titles such as DOA2 - Hardcore, Tekken Tag
    // Tournament, TimeSplitters, Onimusha, Armored Core 2, Klonoa 2, and
    // Resident Evil CVX). Exact subcommand table beyond returning `1` in
    // `buf[0]` is not known.
    b.asm.bind(lbl_rpc_0596);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::A1, 0);
    b.asm.mov(reg::V0, reg::A1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 80000592h CdInit RPC:
    // - Cold boot (`STATE_REBOOT_CMD[0] == 0`): `[1, disc_type, 0, 0]`.
    // - Post-`SIF_CMD_RESET` (`STATE_REBOOT_CMD[0] != 0`): `[1, 0x0250, 0x0250, 0]`
    //   (`cdvdfsv_ver` and `cdvdman_ver` 16-bit non-zero version halfwords at
    //   `+4..+5` and `+8..+9`, `0` at `+12`), observed via boundary comparisons
    //   on Suikoden III (`IOPRP23`) and Castlevania - Lament of Innocence
    //   (`IOPRP250`), where Konami's `sceCdInit` wrapper retries `BIND`+`CALL
    //   0x80000592` until post-reboot version halfwords are non-zero. Exact
    //   retail BCD version values across `IOPRP` revisions are not known.
    b.asm.bind(lbl_rpc_init);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.mov(reg::S0, reg::A1);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_cd_init);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    let init_post_reboot = b.asm.new_label();
    let init_done = b.asm.new_label();
    b.asm.lbu(reg::T0, reg::ZERO, STATE_REBOOT_CMD);
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, init_post_reboot);
    b.asm.nop();
    b.jal_reloc(imp_cd_type);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 4);
    b.asm.sw(reg::ZERO, reg::S0, 8);
    b.asm.sw(reg::ZERO, reg::S0, 12);
    b.asm.beq(reg::ZERO, reg::ZERO, init_done);
    b.asm.nop();
    b.asm.bind(init_post_reboot);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0250);
    b.asm.sw(reg::T0, reg::S0, 4);
    b.asm.sw(reg::T0, reg::S0, 8);
    b.asm.sw(reg::ZERO, reg::S0, 12);
    b.asm.bind(init_done);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 80000593h CdSCmd RPC: dispatches by `fno` (`$a0`).
    // Grounded on retail game boundary observations (Soulcalibur II `SLUS_206.43`):
    // `fno = 0x03` (`sceCdGetDiskType`) and `fno = 0x22` (`sceCdMmode`).
    // Remaining `fno` dispatches (`0x01`, `0x04`, `0x05`, `0x0B`, `0x0C`) are
    // provisional/unverified until settled by boundary observations.
    b.asm.bind(lbl_rpc_scmd);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.mov(reg::S0, reg::A1);
    let scmd_try_03 = b.asm.new_label();
    let scmd_try_04 = b.asm.new_label();
    let scmd_try_05 = b.asm.new_label();
    let scmd_try_0b = b.asm.new_label();
    let scmd_raw = b.asm.new_label();
    let scmd_try_0c = b.asm.new_label();
    let scmd_ok1 = b.asm.new_label();
    let scmd_ret = b.asm.new_label();

    // fno = 0x00 (provisional test wire when `send_size >= 8`, else safe ok=1
    // for short late-SDK status probes such as FFXII `send=4`) or 0x0B
    // (`sceCdApplySCmd`): raw S-cmd forwarding.
    let scmd_not_00 = b.asm.new_label();
    b.asm.bne(reg::A0, reg::ZERO, scmd_not_00);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A2, 8);
    b.asm.bne(reg::T0, reg::ZERO, scmd_ok1);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, scmd_raw);
    b.asm.nop();
    b.asm.bind(scmd_not_00);

    // fno = 0x01: sceCdReadClock -> S-cmd 08h into buf+4, ret=1 at buf+0.
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.bne(reg::A0, reg::T0, scmd_try_03);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 0x08);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.mov(reg::A2, reg::ZERO);
    b.asm.addiu(reg::A3, reg::S0, 4);
    b.jal_reloc(imp_cd_scmd);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, scmd_ret);
    b.asm.nop();

    // fno = 0x03: sceCdGetDiskType -> CDVDMAN 0Ch (`0x14` PS2DVD, `0x12` PS2CD, etc.).
    b.asm.bind(scmd_try_03);
    b.asm.addiu(reg::T0, reg::ZERO, 0x03);
    b.asm.bne(reg::A0, reg::T0, scmd_try_04);
    b.asm.nop();
    b.jal_reloc(imp_cd_type);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, scmd_ret);
    b.asm.nop();

    // fno = 0x04: sceCdGetError -> 0 (SCECdErNO).
    b.asm.bind(scmd_try_04);
    b.asm.addiu(reg::T0, reg::ZERO, 0x04);
    b.asm.bne(reg::A0, reg::T0, scmd_try_05);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, scmd_ret);
    b.asm.nop();

    // fno = 0x05: sceCdTrayReq -> [1, 0] (success, tray not opened).
    b.asm.bind(scmd_try_05);
    b.asm.addiu(reg::T0, reg::ZERO, 0x05);
    b.asm.bne(reg::A0, reg::T0, scmd_try_0c);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S0, 0);
    b.asm.sw(reg::ZERO, reg::S0, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, scmd_ret);
    b.asm.nop();

    // fno = 0x0C: sceCdStatus -> CDVDMAN 1Ch.
    b.asm.bind(scmd_try_0c);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0C);
    b.asm.bne(reg::A0, reg::T0, scmd_try_0b);
    b.asm.nop();
    b.jal_reloc(imp_cd_status);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, scmd_ret);
    b.asm.nop();

    // fno = 0x0B: sceCdApplySCmd -> raw S-cmd forwarding.
    b.asm.bind(scmd_try_0b);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0B);
    b.asm.bne(reg::A0, reg::T0, scmd_ok1);
    b.asm.nop();
    b.asm.bind(scmd_raw);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.addiu(reg::A1, reg::S0, 8);
    b.asm.lw(reg::A2, reg::S0, 4);
    b.asm.addiu(reg::A3, reg::S0, 16);
    b.jal_reloc(imp_cd_scmd);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, scmd_ret);
    b.asm.nop();

    // fno = 0x22 (sceCdMmode) and other S-cmd helpers: return 1 (success).
    b.asm.bind(scmd_ok1);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S0, 0);

    b.asm.bind(scmd_ret);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 80000595h CdNCmd RPC: dispatches `fno = 0x01` (`sceCdRead` -> CDVDMAN
    // 06h -> SIFMAN 07h DMA to EE RAM), `0x05` (`sceCdSeek`), `0x06` (`Standby`),
    // `0x07` (`Stop`), `0x09` (`sceCdStream`), `0x0D` (`sceCdReadIOPm` ->
    // CDVDMAN 06h directly into IOP RAM), and other N-commands.
    b.asm.bind(lbl_rpc_ncmd);
    b.asm.addiu(reg::SP, reg::SP, -48);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::S2, reg::SP, 24);
    b.asm.sw(reg::S3, reg::SP, 28);
    b.asm.sw(reg::S4, reg::SP, 32);
    b.asm.sw(reg::RA, reg::SP, 36);
    b.asm.mov(reg::S0, reg::A1); // buf
    b.asm.mov(reg::S1, reg::A2); // send_size
    let ncmd_try_05 = b.asm.new_label();
    let ncmd_try_06 = b.asm.new_label();
    let ncmd_try_07 = b.asm.new_label();
    let ncmd_try_09 = b.asm.new_label();
    let ncmd_try_0d = b.asm.new_label();
    let ncmd_try_0f = b.asm.new_label();
    let ncmd_ok1 = b.asm.new_label();
    let ncmd_ret = b.asm.new_label();
    let sub_ncmd_writeback = b.asm.new_label();

    // fno = 0x01: sceCdRead `{ lbn (+0), sectors (+4), ee_buf (+8), rmode (+12),
    // ee_fixup_ptr (+16), ee_read_pos_ptr (+20) }`.
    // Delegates to `sub_cd_read_to_ee` which streams 16-sector (32 KB) chunks
    // for 16-byte-aligned EE destinations and performs 16-byte-aligned RMW
    // head/tail staging via `SIFCMD 17h` (`sceSifGetOtherData`) for unaligned
    // EE destinations, then writes back `buff[4]` (cleared `size1`/`size2`) and
    // `buff[5]` (`sectors * 2048` read progress) when `send_size >= 20` / `24`.
    b.asm.addiu(reg::T0, reg::ZERO, 0x01);
    b.asm.bne(reg::A0, reg::T0, ncmd_try_05);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S0, 0); // lbn
    b.asm.lw(reg::S2, reg::S0, 4); // sectors
    b.asm.lw(reg::A2, reg::S0, 8); // ee_buf
    b.asm.lw(reg::S3, reg::S0, 16); // buff[4] (ee_fixup_ptr)
    b.asm.lw(reg::S4, reg::S0, 20); // buff[5] (ee_read_pos_ptr)
    b.asm.mov(reg::A1, reg::S2);
    b.jal_reloc(sub_cd_read_to_ee);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::S3);
    b.asm.mov(reg::A2, reg::S4);
    b.asm.mov(reg::A3, reg::S1);
    b.jal_reloc(sub_ncmd_writeback);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ok1);
    b.asm.nop();

    // fno = 0x05: sceCdSeek(buf[0]) + sync.
    b.asm.bind(ncmd_try_05);
    b.asm.addiu(reg::T0, reg::ZERO, 0x05);
    b.asm.bne(reg::A0, reg::T0, ncmd_try_06);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_cd_seek);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::ZERO);
    b.jal_reloc(imp_cd_sync);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ok1);
    b.asm.nop();

    // fno = 0x06: sceCdStandby + sync.
    b.asm.bind(ncmd_try_06);
    b.asm.addiu(reg::T0, reg::ZERO, 0x06);
    b.asm.bne(reg::A0, reg::T0, ncmd_try_07);
    b.asm.nop();
    b.jal_reloc(imp_cd_standby);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::ZERO);
    b.jal_reloc(imp_cd_sync);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ok1);
    b.asm.nop();

    // fno = 0x07: sceCdStop + sync.
    b.asm.bind(ncmd_try_07);
    b.asm.addiu(reg::T0, reg::ZERO, 0x07);
    b.asm.bne(reg::A0, reg::T0, ncmd_try_09);
    b.asm.nop();
    b.jal_reloc(imp_cd_stop);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::ZERO);
    b.jal_reloc(imp_cd_sync);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ok1);
    b.asm.nop();

    // fno = 0x09: sceCdStream `{ p0 (+0), p1 (+4), p2 (+8), cmd (+12), p4 (+16) }`.
    // Observed on GTA III, Maximo, FlatOut, FlatOut 2, and Xenosaga:
    // - `cmd = 5` (`StInit`): records `bufmax = p0`, clears `stream_active`, returns `1`.
    // - `cmd = 1` / `4` / `9` (`StStart` / `StSeek`): sets `STATE_CDVD_STREAM_LSN = p0`,
    //   marks `stream_active = 1`, returns `1`.
    // - `cmd = 2` (`StRead`): `p0 = mode`, `p1 = sectors`, `p2 = ee_buf`; reads
    //   `sectors` starting at `STATE_CDVD_STREAM_LSN`, DMAs 2048 B/sector to
    //   `ee_buf`, advances `STATE_CDVD_STREAM_LSN`, returns `sectors` in `buf[0]`.
    // - `cmd = 3` (`StStop`): clears `stream_active = 0`, returns `1`.
    // - `cmd = 6` (`StStat`): returns `0` when inactive, else `stream_bufmax`
    //   (fallback `16` if `StInit` was not called).
    // - `cmd = 7` / `8` (`StPause` / `StResume`): `StResume` sets `stream_active = 1`, returns `1`.
    b.asm.bind(ncmd_try_09);
    b.asm.addiu(reg::T0, reg::ZERO, 0x09);
    b.asm.bne(reg::A0, reg::T0, ncmd_try_0d);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, 12); // stream subcommand
    b.asm.nop();

    let st_try_read = b.asm.new_label();
    let st_try_stop = b.asm.new_label();
    let st_try_init = b.asm.new_label();
    let st_try_stat = b.asm.new_label();
    let st_try_resume = b.asm.new_label();
    let st_set_lsn = b.asm.new_label();

    // cmd == 1 (StStart), 4 (StSeek), or 9 (StStart alt): record starting LSN and activate.
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.beq(reg::T0, reg::T1, st_set_lsn);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 4);
    b.asm.beq(reg::T0, reg::T1, st_set_lsn);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 9);
    b.asm.bne(reg::T0, reg::T1, st_try_read);
    b.asm.nop();
    b.asm.bind(st_set_lsn);
    b.asm.lw(reg::T1, reg::S0, 0);
    b.la_reloc(reg::T2, lbl_stream_state);
    b.asm.sw(reg::T1, reg::ZERO, STATE_CDVD_STREAM_LSN);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T2, 4); // stream_active = 1
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ok1);
    b.asm.nop();

    // cmd == 2 (StRead): read `sectors` (`buf[4]`) into `ee_buf` (`buf[8]`).
    b.asm.bind(st_try_read);
    b.asm.addiu(reg::T1, reg::ZERO, 2);
    b.asm.bne(reg::T0, reg::T1, st_try_stop);
    b.asm.nop();
    b.asm.lw(reg::S1, reg::ZERO, STATE_CDVD_STREAM_LSN); // lsn
    b.asm.lw(reg::S2, reg::S0, 4); // sectors
    b.asm.lw(reg::S3, reg::S0, 8); // ee_buf
    b.asm.nop();
    let st_read_zero = b.asm.new_label();
    b.asm.blez(reg::S2, st_read_zero);
    b.asm.nop();
    b.asm.beq(reg::S3, reg::ZERO, st_read_zero);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_cd_read_to_ee);
    b.asm.nop();
    b.asm.addu(reg::S1, reg::S1, reg::S2);
    b.asm.sw(reg::S1, reg::ZERO, STATE_CDVD_STREAM_LSN);
    b.asm.sw(reg::S2, reg::S0, 0); // sectors read
    b.asm.sw(reg::ZERO, reg::S0, 4); // SCECdErNO
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ret);
    b.asm.nop();

    b.asm.bind(st_read_zero);
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.sw(reg::ZERO, reg::S0, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ret);
    b.asm.nop();

    // cmd == 3 (StStop): mark stream inactive.
    b.asm.bind(st_try_stop);
    b.asm.addiu(reg::T1, reg::ZERO, 3);
    b.asm.bne(reg::T0, reg::T1, st_try_init);
    b.asm.nop();
    b.la_reloc(reg::T2, lbl_stream_state);
    b.asm.sw(reg::ZERO, reg::T2, 4); // stream_active = 0
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ok1);
    b.asm.nop();

    // cmd == 5 (StInit): store `bufmax = buf[0]` and mark stream inactive.
    b.asm.bind(st_try_init);
    b.asm.addiu(reg::T1, reg::ZERO, 5);
    b.asm.bne(reg::T0, reg::T1, st_try_stat);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S0, 0);
    b.la_reloc(reg::T2, lbl_stream_state);
    b.asm.sw(reg::T1, reg::T2, 0); // stream_bufmax = bufmax
    b.asm.sw(reg::ZERO, reg::T2, 4); // stream_active = 0
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ok1);
    b.asm.nop();

    // cmd == 6 (StStat): report `0` when inactive, else `stream_bufmax` (fallback 16).
    b.asm.bind(st_try_stat);
    b.asm.addiu(reg::T1, reg::ZERO, 6);
    b.asm.bne(reg::T0, reg::T1, st_try_resume);
    b.asm.nop();
    b.la_reloc(reg::T2, lbl_stream_state);
    b.asm.lw(reg::T3, reg::T2, 4); // stream_active
    b.asm.lw(reg::T1, reg::T2, 0); // stream_bufmax
    let st_stat_store = b.asm.new_label();
    b.asm.nop();
    b.asm.bne(reg::T3, reg::ZERO, st_stat_store);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ret);
    b.asm.nop();
    b.asm.bind(st_stat_store);
    let st_stat_have_max = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, st_stat_have_max);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 16);
    b.asm.bind(st_stat_have_max);
    b.asm.sw(reg::T1, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ret);
    b.asm.nop();

    // cmd == 8 (StResume): mark stream active.
    b.asm.bind(st_try_resume);
    b.asm.addiu(reg::T1, reg::ZERO, 8);
    b.asm.bne(reg::T0, reg::T1, ncmd_ok1);
    b.asm.nop();
    b.la_reloc(reg::T2, lbl_stream_state);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T2, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ok1);
    b.asm.nop();

    // fno = 0x0D: sceCdReadIOPm `{ lbn (+0), sectors (+4), iop_buf (+8), rmode (+12),
    // ee_fixup_ptr (+16), ee_read_pos_ptr (+20) }`.
    // Reads `sectors` 2048-byte user sectors directly into IOP RAM at `iop_buf`
    // via `CDVDMAN 06h` (`sceCdRead`), writes back `buff[4]`/`buff[5]` if
    // present, and returns `1` in `buf[0]`.
    b.asm.bind(ncmd_try_0d);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0D);
    b.asm.bne(reg::A0, reg::T0, ncmd_try_0f);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S0, 0); // lbn
    b.asm.lw(reg::S2, reg::S0, 4); // sectors
    b.asm.lw(reg::A2, reg::S0, 8); // iop_buf
    b.asm.lw(reg::S3, reg::S0, 16); // buff[4]
    b.asm.lw(reg::S4, reg::S0, 20); // buff[5]
    b.asm.addiu(reg::A3, reg::S0, 12); // rmode ptr
    b.asm.mov(reg::A1, reg::S2);
    b.asm.beq(reg::A2, reg::ZERO, ncmd_ok1);
    b.asm.nop();
    b.jal_reloc(imp_cd_read);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::S3);
    b.asm.mov(reg::A2, reg::S4);
    b.asm.mov(reg::A3, reg::S1);
    b.jal_reloc(sub_ncmd_writeback);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, ncmd_ok1);
    b.asm.nop();

    // fno = 0x0F: sceCdReadChain (observed on Need for Speed - Hot Pursuit 2,
    // `send = 788`): up to 64 entries of 12 bytes `{ lbn (+0), sectors (+4),
    // dest (+8) }` terminated by `0xFFFF_FFFF` in `lbn` or `sectors`. Bit 0 of
    // `dest` selects IOP RAM (`dest & !1`) vs EE RAM (`dest`).
    b.asm.bind(ncmd_try_0f);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0F);
    b.asm.bne(reg::A0, reg::T0, ncmd_ok1);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::S0); // entry cursor
    b.asm.addiu(reg::T0, reg::ZERO, 768); // 64 * 12 bytes max
    b.asm.sltu(reg::T1, reg::S1, reg::T0);
    let rc_bound_ok = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, rc_bound_ok);
    b.asm.nop();
    b.asm.mov(reg::T0, reg::S1);
    b.asm.bind(rc_bound_ok);
    b.asm.addu(reg::S3, reg::S0, reg::T0); // end_ptr
    let rc_loop = b.asm.here();
    b.asm.addiu(reg::T0, reg::S2, 12);
    b.asm.sltu(reg::T1, reg::S3, reg::T0);
    b.asm.bne(reg::T1, reg::ZERO, ncmd_ok1);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S2, 0); // lbn
    b.asm.lw(reg::A1, reg::S2, 4); // sectors
    b.asm.lw(reg::A2, reg::S2, 8); // dest
    b.asm.addiu(reg::T0, reg::ZERO, -1); // 0xFFFF_FFFF sentinel
    b.asm.beq(reg::A0, reg::T0, ncmd_ok1);
    b.asm.nop();
    b.asm.beq(reg::A1, reg::T0, ncmd_ok1);
    b.asm.nop();
    b.asm.blez(reg::A1, ncmd_ok1);
    b.asm.nop();
    b.asm.beq(reg::A2, reg::ZERO, ncmd_ok1);
    b.asm.nop();
    let rc_to_ee = b.asm.new_label();
    let rc_next = b.asm.new_label();
    b.asm.andi(reg::T1, reg::A2, 1);
    b.asm.beq(reg::T1, reg::ZERO, rc_to_ee);
    b.asm.nop();
    // IOP RAM destination (`dest & !1`).
    b.asm.addiu(reg::T2, reg::ZERO, -2);
    b.asm.and(reg::A2, reg::A2, reg::T2);
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(imp_cd_read);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rc_next);
    b.asm.nop();
    b.asm.bind(rc_to_ee);
    b.jal_reloc(sub_cd_read_to_ee);
    b.asm.nop();
    b.asm.bind(rc_next);
    b.asm.addiu(reg::S2, reg::S2, 12);
    b.asm.beq(reg::ZERO, reg::ZERO, rc_loop);
    b.asm.nop();

    b.asm.bind(ncmd_ok1);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S0, 0);

    b.asm.bind(ncmd_ret);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::S2, reg::SP, 24);
    b.asm.lw(reg::S3, reg::SP, 28);
    b.asm.lw(reg::S4, reg::SP, 32);
    b.asm.lw(reg::RA, reg::SP, 36);
    b.asm.addiu(reg::SP, reg::SP, 48);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper `sub_ncmd_writeback($a0 = sectors, $a1 = buff4, $a2 = buff5, $a3 = send_size)`:
    // Writes back early-SDK `CDVDFSV 0x80000595` completion/progress fields to
    // EE RAM via `SIFMAN 07h` (`attr = 0`) using the 16-byte-aligned scratch
    // quadword at `STATE_CDVD_READ_BUF + 0x7FE0`:
    // - `buff[4]` (`send_size >= 20`, non-null): zeros `{ size1, size2, dest1, dest2 }`
    //   so EE `end_function` sees no unaligned fixup bytes pending (our reader
    //   already handles exact unaligned writes).
    // - `buff[5]` (`send_size >= 24`, non-null): writes `sectors * 2048` into
    //   the EE `_read_pos` slot read by `sceCdGetReadPos()`.
    b.asm.bind(sub_ncmd_writeback);
    let wb_chk_b5 = b.asm.new_label();
    let wb_done = b.asm.new_label();
    b.asm.addiu(reg::SP, reg::SP, -48);
    b.asm.sw(reg::S0, reg::SP, 20);
    b.asm.sw(reg::S1, reg::SP, 24);
    b.asm.sw(reg::S2, reg::SP, 28);
    b.asm.sw(reg::S3, reg::SP, 32);
    b.asm.sw(reg::S4, reg::SP, 36);
    b.asm.sw(reg::RA, reg::SP, 40);
    b.asm.lw(reg::S0, reg::ZERO, STATE_CDVD_READ_BUF);
    b.asm.mov(reg::S1, reg::A0); // sectors
    b.asm.mov(reg::S2, reg::A1); // buff[4]
    b.asm.mov(reg::S3, reg::A2); // buff[5]
    b.asm.mov(reg::S4, reg::A3); // send_size
    b.asm.beq(reg::S0, reg::ZERO, wb_done);
    b.asm.nop();
    b.asm.addiu(reg::S0, reg::S0, 0x7FE0); // 32-byte aligned 16 B scratch

    // 1. buff[4] fixup header zeroing (`send_size >= 20 && buff[4] != 0`).
    b.asm.sltiu(reg::T0, reg::S4, 20);
    b.asm.bne(reg::T0, reg::ZERO, wb_chk_b5);
    b.asm.nop();
    b.asm.beq(reg::S2, reg::ZERO, wb_chk_b5);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.sw(reg::ZERO, reg::S0, 4);
    b.asm.sw(reg::ZERO, reg::S0, 8);
    b.asm.sw(reg::ZERO, reg::S0, 12);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S2, reg::SP, 4);
    b.asm.addiu(reg::T0, reg::ZERO, 16);
    b.asm.sw(reg::T0, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12); // attr = 0
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);

    // 2. buff[5] read progress writeback (`send_size >= 24 && buff[5] != 0`).
    b.asm.bind(wb_chk_b5);
    b.asm.sltiu(reg::T0, reg::S4, 24);
    b.asm.bne(reg::T0, reg::ZERO, wb_done);
    b.asm.nop();
    b.asm.beq(reg::S3, reg::ZERO, wb_done);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::S1, 11); // sectors * 2048
    b.asm.sw(reg::T0, reg::S0, 0);
    b.asm.sw(reg::ZERO, reg::S0, 4);
    b.asm.sw(reg::ZERO, reg::S0, 8);
    b.asm.sw(reg::ZERO, reg::S0, 12);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S3, reg::SP, 4);
    b.asm.addiu(reg::T0, reg::ZERO, 16);
    b.asm.sw(reg::T0, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12); // attr = 0
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);

    b.asm.bind(wb_done);
    b.asm.lw(reg::S0, reg::SP, 20);
    b.asm.lw(reg::S1, reg::SP, 24);
    b.asm.lw(reg::S2, reg::SP, 28);
    b.asm.lw(reg::S3, reg::SP, 32);
    b.asm.lw(reg::S4, reg::SP, 36);
    b.asm.lw(reg::RA, reg::SP, 40);
    b.asm.addiu(reg::SP, reg::SP, 48);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper `sub_cd_read_to_ee($a0 = lbn, $a1 = sectors, $a2 = ee_buf)`:
    // Reads `sectors` 2048-byte disc sectors starting at `lbn` into EE RAM at
    // `ee_buf`.
    // - When `(ee_buf & 0xF) == 0`, streams up to 16 sectors (32 KB) per
    //   `CDVDMAN 06h` + `SIFMAN 07h` (`attr = 0`) transfer.
    // - When `(ee_buf & 0xF) != 0` (observed on Final Fantasy X `0x0064fae8`,
    //   `0x00654ae8`), pulls the 16-byte head and tail quadwords from EE RAM
    //   via `SIFCMD 17h` (`sceSifGetOtherData`), splices up to 15 sectors per
    //   chunk into the 32 KB `STATE_CDVD_READ_BUF` at offset `mis = ee_buf & 0xF`,
    //   and DMAs 16-byte-aligned quadwords back over SIF0 while preserving
    //   surrounding EE head/tail bytes verbatim.
    b.asm.bind(sub_cd_read_to_ee);
    b.asm.addiu(reg::SP, reg::SP, -64);
    b.asm.sw(reg::S0, reg::SP, 20);
    b.asm.sw(reg::S1, reg::SP, 24);
    b.asm.sw(reg::S2, reg::SP, 28);
    b.asm.sw(reg::S3, reg::SP, 32);
    b.asm.sw(reg::S4, reg::SP, 36);
    b.asm.sw(reg::S5, reg::SP, 40);
    b.asm.sw(reg::S6, reg::SP, 44);
    b.asm.sw(reg::S7, reg::SP, 48);
    b.asm.sw(reg::RA, reg::SP, 52);
    b.asm.mov(reg::S0, reg::A0); // lbn
    b.asm.mov(reg::S1, reg::A1); // rem_sectors
    b.asm.mov(reg::S2, reg::A2); // ee_buf

    let rd_ee_ret = b.asm.new_label();
    let rd_ee_aligned_loop = b.asm.new_label();
    b.asm.blez(reg::S1, rd_ee_ret);
    b.asm.nop();
    b.asm.andi(reg::S3, reg::S2, 0x000F); // mis = ee_buf & 0xF
    b.asm.lw(reg::S4, reg::ZERO, STATE_CDVD_READ_BUF);
    b.asm.nop();
    b.asm.beq(reg::S3, reg::ZERO, rd_ee_aligned_loop);
    b.asm.nop();
    b.asm.beq(reg::S4, reg::ZERO, rd_ee_aligned_loop);
    b.asm.nop();

    // Unaligned EE destination path (`1 <= mis <= 15`, `S4 = 32 KB read_buf`).
    // Top of `read_buf` holds aligned scratch buffers:
    //   `S4 + 0x7FA0`: 48 B `SifRpcReceiveData`
    //   `S4 + 0x7FE0`: 16 B `head_qw`
    //   `S4 + 0x7FF0`: 16 B `tail_qw`
    b.asm.addiu(reg::T0, reg::ZERO, -16);
    b.asm.and(reg::S2, reg::S2, reg::T0); // ee_aligned = ee_buf & !0xF

    // 1. Pull head 16 B at `ee_aligned` into `S4 + 0x7FE0`.
    b.asm.addiu(reg::A0, reg::S4, 0x7FA0);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::S4, 0x7FE0);
    b.asm.addiu(reg::A3, reg::ZERO, 16);
    b.asm.sw(reg::ZERO, reg::SP, 16); // mode = 0
    b.jal_reloc(imp_get_other_data);
    b.asm.nop();

    // 2. Pull tail 16 B at `ee_aligned + sectors * 2048` into `S4 + 0x7FF0`.
    b.asm.sll(reg::T0, reg::S1, 11);
    b.asm.addiu(reg::A0, reg::S4, 0x7FA0);
    b.asm.addu(reg::A1, reg::S2, reg::T0);
    b.asm.addiu(reg::A2, reg::S4, 0x7FF0);
    b.asm.addiu(reg::A3, reg::ZERO, 16);
    b.asm.sw(reg::ZERO, reg::SP, 16); // mode = 0
    b.jal_reloc(imp_get_other_data);
    b.asm.nop();

    // 3. Seed `read_buf[0..mis]` from `head_qw[0..mis]`.
    b.asm.addiu(reg::T0, reg::S4, 0x7FE0);
    b.asm.mov(reg::T1, reg::S4);
    b.asm.mov(reg::T2, reg::S3);
    let ua_head_cp = b.asm.here();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, ua_head_cp);
    b.asm.nop();

    // 4. Stream chunks of up to 15 sectors (`15 * 2048 + 16 = 30736 <= 0x7FA0`).
    let ua_loop = b.asm.here();
    b.asm.blez(reg::S1, rd_ee_ret);
    b.asm.nop();
    b.asm.addiu(reg::S5, reg::ZERO, 15);
    b.asm.slt(reg::T0, reg::S1, reg::S5);
    let ua_cap_ok = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, ua_cap_ok);
    b.asm.nop();
    b.asm.mov(reg::S5, reg::S1);
    b.asm.bind(ua_cap_ok);

    // Read `S5` sectors into `read_buf + 16` (16B aligned for fast word copies).
    b.asm.mov(reg::A0, reg::S0);
    b.asm.mov(reg::A1, reg::S5);
    b.asm.addiu(reg::A2, reg::S4, 16);
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(imp_cd_read);
    b.asm.nop();

    // Shift `S6 = S5 * 2048` bytes left from `S4 + 16` to `S4 + mis` (overlap-safe: dst < src).
    b.asm.sll(reg::S6, reg::S5, 11);
    b.asm.addiu(reg::T0, reg::S4, 16); // src
    b.asm.addu(reg::T1, reg::S4, reg::S3); // dst
    b.asm.mov(reg::T2, reg::S6); // rem bytes
    b.asm.andi(reg::T3, reg::S3, 3);
    let ua_shift_byte = b.asm.new_label();
    let ua_shift_done = b.asm.new_label();
    b.asm.bne(reg::T3, reg::ZERO, ua_shift_byte);
    b.asm.nop();
    let ua_shift_word = b.asm.here();
    b.asm.lw(reg::T4, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.sw(reg::T4, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 4);
    b.asm.addiu(reg::T2, reg::T2, -4);
    b.asm.bne(reg::T2, reg::ZERO, ua_shift_word);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, ua_shift_done);
    b.asm.nop();

    b.asm.bind(ua_shift_byte);
    b.asm.lbu(reg::T4, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T4, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, ua_shift_byte);
    b.asm.nop();

    // If final chunk (`S1 == S5`), append `tail_qw[mis..16]` and DMA `S6 + 16` B;
    // otherwise DMA `S6` B and carry `read_buf[S6..S6+mis]` into `read_buf[0..mis]`.
    b.asm.bind(ua_shift_done);
    b.asm.mov(reg::S7, reg::S6); // dma_bytes = chunk_bytes
    let ua_do_dma = b.asm.new_label();
    b.asm.bne(reg::S1, reg::S5, ua_do_dma);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S4, 0x7FF0);
    b.asm.addu(reg::T0, reg::T0, reg::S3); // tail_qw + mis
    b.asm.addu(reg::T1, reg::S4, reg::S6);
    b.asm.addu(reg::T1, reg::T1, reg::S3); // read_buf + chunk_bytes + mis
    b.asm.addiu(reg::T2, reg::ZERO, 16);
    b.asm.subu(reg::T2, reg::T2, reg::S3); // 16 - mis
    let ua_tail_cp = b.asm.here();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, ua_tail_cp);
    b.asm.nop();
    b.asm.addiu(reg::S7, reg::S6, 16); // final chunk includes trailing quadword

    b.asm.bind(ua_do_dma);
    b.asm.sw(reg::S4, reg::SP, 0); // src = read_buf
    b.asm.sw(reg::S2, reg::SP, 4); // dest = ee_aligned
    b.asm.sw(reg::S7, reg::SP, 8); // size
    b.asm.sw(reg::ZERO, reg::SP, 12); // attr = 0
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);

    b.asm.addu(reg::S0, reg::S0, reg::S5);
    b.asm.subu(reg::S1, reg::S1, reg::S5);
    b.asm.addu(reg::S2, reg::S2, reg::S6);
    b.asm.blez(reg::S1, rd_ee_ret);
    b.asm.nop();

    // Copy carry bytes `read_buf[chunk_bytes .. chunk_bytes + mis]` -> `read_buf[0..mis]`.
    b.asm.addu(reg::T0, reg::S4, reg::S6);
    b.asm.mov(reg::T1, reg::S4);
    b.asm.mov(reg::T2, reg::S3);
    let ua_carry_cp = b.asm.here();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, ua_carry_cp);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, ua_loop);
    b.asm.nop();

    // Aligned fast path (`(ee_buf & 0xF) == 0`, or fallback if `read_buf == 0`):
    // stream up to 16 sectors (32 KB) per `CDVDMAN 06h` + `SIFMAN 07h` transfer.
    b.asm.bind(rd_ee_aligned_loop);
    b.asm.blez(reg::S1, rd_ee_ret);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::ZERO, STATE_CDVD_READ_BUF);
    b.asm.addiu(reg::S5, reg::ZERO, 16);
    let nrd_have_buf = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, nrd_have_buf);
    b.asm.nop();
    b.asm.li32(reg::T0, IOP_CDVD_SECTOR_BUF);
    b.asm.addiu(reg::S5, reg::ZERO, 1);
    b.asm.bind(nrd_have_buf);
    b.asm.slt(reg::T1, reg::S1, reg::S5);
    let nrd_cap_ok = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, nrd_cap_ok);
    b.asm.nop();
    b.asm.mov(reg::S5, reg::S1);
    b.asm.bind(nrd_cap_ok);
    b.asm.sw(reg::T0, reg::SP, 0); // save buf in SifDmaTransfer.src
    b.asm.mov(reg::A0, reg::S0);
    b.asm.mov(reg::A1, reg::S5);
    b.asm.mov(reg::A2, reg::T0);
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(imp_cd_read);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::S5, 11); // chunk * 2048
    b.asm.sw(reg::S2, reg::SP, 4);
    b.asm.sw(reg::T0, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12);
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.sll(reg::T0, reg::S5, 11);
    b.asm.addu(reg::S0, reg::S0, reg::S5);
    b.asm.subu(reg::S1, reg::S1, reg::S5);
    b.asm.addu(reg::S2, reg::S2, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, rd_ee_aligned_loop);
    b.asm.nop();

    b.asm.bind(rd_ee_ret);
    b.asm.lw(reg::S0, reg::SP, 20);
    b.asm.lw(reg::S1, reg::SP, 24);
    b.asm.lw(reg::S2, reg::SP, 28);
    b.asm.lw(reg::S3, reg::SP, 32);
    b.asm.lw(reg::S4, reg::SP, 36);
    b.asm.lw(reg::S5, reg::SP, 40);
    b.asm.lw(reg::S6, reg::SP, 44);
    b.asm.lw(reg::S7, reg::SP, 48);
    b.asm.lw(reg::RA, reg::SP, 52);
    b.asm.addiu(reg::SP, reg::SP, 64);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 80000597h CdSearchFile RPC:
    // - Retail 300-byte (`0x12C`) wire (`send_size >= 296`): `{ sceCdlFILE[36] (+0),
    //   path[256] (+36), ee_dest (+292), layer (+296) }`, `recv_size = 4`: DMAs
    //   the 36-byte `sceCdlFILE` to `ee_dest` via `SIFMAN 07h` (`attr = 0`) and
    //   returns `found` (`1` or `0`) at `buf+0`.
    // - Early-SDK 292-byte (`0x124`) retail wire (`send_size >= 292` with
    //   non-NUL path byte at `buf+32`, observed on `IOPRP15..22` titles):
    //   `{ sceCdlFILE[32] (+0), path[256] (+32), ee_dest (+288) }`, `recv_size = 4`:
    //   DMAs the 32-byte `sceCdlFILE` to `ee_dest` via `SIFMAN 07h` (`attr = 0`)
    //   and returns `found` (`1` or `0`) at `buf+0`.
    // - Short / kernel wire (`send_size < 292` or `buf[32] == 0`, used by
    //   `ee_kernel.rs` and unit tests): path at `buf+36`, fills `sceCdlFILE`
    //   at `buf+0..32`, and writes `found` at `buf+32`.
    b.asm.bind(lbl_rpc_search);
    b.asm.addiu(reg::SP, reg::SP, -64);
    b.asm.sw(reg::S0, reg::SP, 20);
    b.asm.sw(reg::S1, reg::SP, 24);
    b.asm.sw(reg::S2, reg::SP, 28);
    b.asm.sw(reg::S3, reg::SP, 32);
    b.asm.sw(reg::S4, reg::SP, 36);
    b.asm.sw(reg::S5, reg::SP, 40);
    b.asm.sw(reg::RA, reg::SP, 44);
    b.asm.mov(reg::S0, reg::A1); // buf
    b.asm.mov(reg::S1, reg::A2); // send_size

    let srch_check_early = b.asm.new_label();
    let srch_short = b.asm.new_label();
    let srch_dma = b.asm.new_label();
    let srch_dma_direct = b.asm.new_label();
    let srch_no_dma = b.asm.new_label();
    let srch_done = b.asm.new_label();

    b.asm.sltiu(reg::T0, reg::S1, 296);
    b.asm.bne(reg::T0, reg::ZERO, srch_check_early);
    b.asm.nop();

    // 300-byte retail wire: path at +36, 36-byte DMA to `*(buf+292)`.
    b.asm.mov(reg::A0, reg::S0);
    b.asm.addiu(reg::A1, reg::S0, 36);
    b.jal_reloc(imp_cd_search);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::V0);
    b.asm.sw(reg::ZERO, reg::S0, 32);
    b.asm.beq(reg::S2, reg::ZERO, srch_no_dma);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S0, 292); // ee_dest (+0x124)
    b.asm.addiu(reg::T0, reg::ZERO, 36);
    b.asm.beq(reg::ZERO, reg::ZERO, srch_dma);
    b.asm.nop();

    // Early-SDK 292-byte retail wire if `send_size >= 292 && buf[32] != 0`.
    b.asm.bind(srch_check_early);
    b.asm.sltiu(reg::T0, reg::S1, 292);
    b.asm.bne(reg::T0, reg::ZERO, srch_short);
    b.asm.nop();
    b.asm.lbu(reg::T0, reg::S0, 32);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, srch_short);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S0);
    b.asm.addiu(reg::A1, reg::S0, 32);
    b.jal_reloc(imp_cd_search);
    b.asm.nop();
    b.asm.mov(reg::S2, reg::V0);
    b.asm.beq(reg::S2, reg::ZERO, srch_no_dma);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S0, 288); // ee_dest (+0x120)
    b.asm.addiu(reg::T0, reg::ZERO, 32);

    // DMA `T0` bytes (`32` or `36`) from `S0` to `T1` (`ee_dest`). Because
    // `SIFMAN 07h` aligns `dest` down to 16 bytes, any non-16B-aligned
    // `ee_dest` uses a 16-byte-aligned RMW staging buffer
    // (`STATE_CDVD_READ_BUF + 0x7F00`, 64 B) via `SIFCMD 17h`
    // (`sceSifGetOtherData`) so surrounding EE bytes are never clobbered.
    // 16B-aligned destinations (standard 64B-aligned `libcdvd` buffers and
    // minimal EE clients without an `OTHER_DATA` handler) use direct SIF0 DMA.
    b.asm.bind(srch_dma);
    b.asm.beq(reg::T1, reg::ZERO, srch_no_dma);
    b.asm.nop();
    b.asm.andi(reg::T2, reg::T1, 0x000F);
    b.asm.beq(reg::T2, reg::ZERO, srch_dma_direct);
    b.asm.nop();
    b.asm.lw(reg::S4, reg::ZERO, STATE_CDVD_READ_BUF);
    b.asm.nop();
    b.asm.beq(reg::S4, reg::ZERO, srch_dma_direct);
    b.asm.nop();

    b.asm.mov(reg::S3, reg::T1); // ee_dest
    b.asm.mov(reg::S5, reg::T0); // copy_len (32 or 36)
    b.asm.andi(reg::T2, reg::S3, 0x000F); // mis = ee_dest & 0xF
    b.asm.addiu(reg::T3, reg::ZERO, -16);
    b.asm.and(reg::T4, reg::S3, reg::T3); // ee_aligned = ee_dest & !0xF
    b.asm.addu(reg::T5, reg::T2, reg::S5);
    b.asm.addiu(reg::T5, reg::T5, 15);
    b.asm.and(reg::T5, reg::T5, reg::T3); // dma_len in {32, 48, 64}
    b.asm.sw(reg::T2, reg::SP, 48); // save mis
    b.asm.sw(reg::T4, reg::SP, 52); // save ee_aligned
    b.asm.sw(reg::T5, reg::SP, 56); // save dma_len

    // Pull `dma_len` bytes from `ee_aligned` into `S4 + 0x7F00`.
    b.asm.addiu(reg::A0, reg::S4, 0x7F40); // 48 B SifRpcReceiveData
    b.asm.mov(reg::A1, reg::T4);
    b.asm.addiu(reg::A2, reg::S4, 0x7F00); // 64 B aligned RMW staging
    b.asm.mov(reg::A3, reg::T5);
    b.asm.sw(reg::ZERO, reg::SP, 16); // mode = 0
    b.jal_reloc(imp_get_other_data);
    b.asm.nop();

    // Splice `S5` bytes of `sceCdlFILE` (`S0`) into `S4 + 0x7F00 + mis`.
    b.asm.lw(reg::T2, reg::SP, 48); // mis
    b.asm.mov(reg::T0, reg::S0);
    b.asm.addiu(reg::T1, reg::S4, 0x7F00);
    b.asm.addu(reg::T1, reg::T1, reg::T2);
    b.asm.mov(reg::T3, reg::S5);
    let srch_cp = b.asm.here();
    b.asm.lbu(reg::T4, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T4, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.bne(reg::T3, reg::ZERO, srch_cp);
    b.asm.nop();

    // Write back `dma_len` aligned bytes to `ee_aligned`.
    b.asm.lw(reg::T4, reg::SP, 52); // ee_aligned
    b.asm.lw(reg::T5, reg::SP, 56); // dma_len
    b.asm.addiu(reg::T0, reg::S4, 0x7F00);
    b.asm.sw(reg::T0, reg::SP, 0);
    b.asm.sw(reg::T4, reg::SP, 4);
    b.asm.sw(reg::T5, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12); // attr = 0
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.beq(reg::ZERO, reg::ZERO, srch_no_dma);
    b.asm.nop();

    b.asm.bind(srch_dma_direct);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::T1, reg::SP, 4);
    b.asm.sw(reg::T0, reg::SP, 8);
    b.asm.sw(reg::ZERO, reg::SP, 12); // attr = 0 (cnt, keep EE D5 armed)
    b.asm.mov(reg::A0, reg::SP);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);

    b.asm.bind(srch_no_dma);
    b.asm.sw(reg::S2, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, srch_done);
    b.asm.nop();

    b.asm.bind(srch_short);
    b.asm.mov(reg::A0, reg::S0);
    b.asm.addiu(reg::A1, reg::S0, 36);
    b.jal_reloc(imp_cd_search);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 32);

    b.asm.bind(srch_done);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 20);
    b.asm.lw(reg::S1, reg::SP, 24);
    b.asm.lw(reg::S2, reg::SP, 28);
    b.asm.lw(reg::S3, reg::SP, 32);
    b.asm.lw(reg::S4, reg::SP, 36);
    b.asm.lw(reg::S5, reg::SP, 40);
    b.asm.lw(reg::RA, reg::SP, 44);
    b.asm.addiu(reg::SP, reg::SP, 64);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 8000059Ah CdDiskReady RPC -> `CDVDMAN` `0Dh`.
    b.asm.bind(lbl_rpc_ready);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.mov(reg::S0, reg::A1);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_cd_ready);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `rom0:LIBSD` relocatable ELF32 IRX (`ps2tek`, "BIOS IOP LIBSD",
/// "I/O Maps" SPU2, "SPU2 AutoDMA").
///
/// Registers `"libsd"` version `0x0105` with exports `00h`, `02h`, and
/// `04h`..`21h` driving real `ps2-spu2` registers at `1F90_0000h` and IOP DMA
/// channels 4 (Core 0) and 7 (Core 1).
///
/// - `05h`/`06h` (`SetParam`/`GetParam`): decodes `SD_VP_*` voice params
///   (`0x0000..0x072F`: `VOLL`, `VOLR`, `PITCH`, `ADSR1`, `ADSR2`, `ENVX`,
///   `VOLXL`, `VOLXR`), `SD_P_MMIX` (`0x0880`), and `SD_P_MVOLL..SD_P_MVOLXR`
///   (`0x0980..0x1281`) for both Core 0 and Core 1.
/// - `07h`/`08h` (`SetSwitch`/`GetSwitch`): decodes `SD_S_PMON` (`0x1300`)
///   through `SD_S_VMIXER` (`0x1B00`, including `SD_S_KON` `0x1500`,
///   `SD_S_KOFF` `0x1600`, `SD_S_ENDX` `0x1700`, and `SD_S_VMIXL`/`VMIXR`
///   `0x1800`/`0x1A00`), plus legacy test indices `0..2`.
/// - `09h`/`0Ah` (`SetAddr`/`GetAddr`): decodes `SD_VA_SSA`/`LSAX`/`NAX`
///   (`0x2040..0x226F`) and core addresses `SD_A_ESA`/`TSA`/`IRQA`
///   (`0x1C00`/`0x1E00`/`0x1F00`), converting byte addresses to SPU2 halfwords.
/// - `0Bh`/`0Ch` (`SetCoreAttr`/`GetCoreAttr`): updates `ATTR` bits for
///   `SD_C_EFFECT_ENABLE` (1), `SD_C_IRQ_ENABLE` (2), `SD_C_MUTE_ENABLE` (3),
///   and `SD_C_NOISE_CLK` (4) without clobbering core enable (`0x8000`).
/// - `0Dh`/`0Eh` (`Note2Pitch`/`Pitch2Note`): 12-TET pitch conversion with
///   base `0x1000`.
/// - `0Fh`/`10h` (`ProcBatch`/`ProcBatchEx`): clears `result[0..num]` if
///   non-null and returns `0` (`sceSdBatch` layout not yet implemented).
/// - `11h` (`VoiceTrans`) / `13h` (`VoiceTransStatus`): transfers `size` bytes
///   from IOP RAM `addr` to SPU2 byte address `spuaddr` via real IOP DMA ch 4
///   (Core 0) or ch 7 (Core 1).
/// - `12h`/`14h`/`1Eh` (`BlockTrans`/`BlockTransStatus`/`StopTrans`): drives
///   double-buffered SPU2 AutoDMA (`ADMA_CTRL` + ch 4/7 loop re-arm on IRQ 3).
/// - `15h`/`16h`/`1Ah`..`1Dh`: stores callback and interrupt handler pointers
///   and arguments in module `.data`, returning previous callbacks / stored
///   arguments cleanly.
/// - `17h`..`19h`/`1Fh`..`21h`: effect configuration/clear stubs returning `0`.
#[must_use]
pub fn build_libsd_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_quit = b.asm.new_label();
    let lbl_init = b.asm.new_label();
    let lbl_set_param = b.asm.new_label();
    let lbl_get_param = b.asm.new_label();
    let lbl_set_switch = b.asm.new_label();
    let lbl_get_switch = b.asm.new_label();
    let lbl_set_addr = b.asm.new_label();
    let lbl_get_addr = b.asm.new_label();
    let lbl_set_attr = b.asm.new_label();
    let lbl_get_attr = b.asm.new_label();
    let lbl_note2pitch = b.asm.new_label();
    let lbl_pitch2note = b.asm.new_label();
    let lbl_proc_batch = b.asm.new_label();
    let lbl_voice_trans = b.asm.new_label();
    let lbl_block_trans = b.asm.new_label();
    let lbl_voice_stat = b.asm.new_label();
    let lbl_block_stat = b.asm.new_label();
    let lbl_set_trans_cb = b.asm.new_label();
    let lbl_set_irq_cb = b.asm.new_label();
    let lbl_ret_zero = b.asm.new_label();
    let lbl_ret_void = b.asm.new_label();
    let lbl_set_trans_intr = b.asm.new_label();
    let lbl_set_spu2_intr = b.asm.new_label();
    let lbl_get_trans_arg = b.asm.new_label();
    let lbl_get_spu2_arg = b.asm.new_label();
    let lbl_stop_trans = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x02, lbl_quit),
        (0x04, lbl_init),
        (0x05, lbl_set_param),
        (0x06, lbl_get_param),
        (0x07, lbl_set_switch),
        (0x08, lbl_get_switch),
        (0x09, lbl_set_addr),
        (0x0A, lbl_get_addr),
        (0x0B, lbl_set_attr),
        (0x0C, lbl_get_attr),
        (0x0D, lbl_note2pitch),
        (0x0E, lbl_pitch2note),
        (0x0F, lbl_proc_batch),
        (0x10, lbl_proc_batch), // sceSdProcBatchEx
        (0x11, lbl_voice_trans),
        (0x12, lbl_block_trans),
        (0x13, lbl_voice_stat),
        (0x14, lbl_block_stat),
        (0x15, lbl_set_trans_cb),
        (0x16, lbl_set_irq_cb),
        (0x17, lbl_ret_zero), // sceSdSetEffectAttr
        (0x18, lbl_ret_void), // sceSdGetEffectAttr
        (0x19, lbl_ret_zero), // sceSdClearEffectWorkArea
        (0x1A, lbl_set_trans_intr),
        (0x1B, lbl_set_spu2_intr),
        (0x1C, lbl_get_trans_arg),
        (0x1D, lbl_get_spu2_arg),
        (0x1E, lbl_stop_trans),
        (0x1F, lbl_ret_zero), // sceSdCleanEffectWorkArea
        (0x20, lbl_ret_zero), // sceSdSetEffectMode
        (0x21, lbl_ret_zero), // sceSdSetEffectModeParams
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_LIBSD, 0x0105, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];
    let im_stubs = b.emit_import_table(EXPORT_NAME_INTRMAN, 0x0101, &[0x04, 0x06]);
    let imp_reg_intr = im_stubs[0];
    let imp_en_intr = im_stubs[1];
    let lbl_dma_irq = b.asm.new_label();
    let lbl_spu2_irq = b.asm.new_label();

    // 12-TET semitone pitch table: round(4096 * 2^(k/12)) for k = 0..11.
    let lbl_pitch_table = b.asm.here();
    let semitone_pitches: [u16; 12] = [
        0x1000, 0x10F3, 0x11F5, 0x1306, 0x1428, 0x155B, 0x16A0, 0x17F9, 0x1965, 0x1AE8, 0x1C82,
        0x1E34,
    ];
    for pair in semitone_pitches.as_chunks::<2>().0 {
        b.asm.emit(u32::from(pair[0]) | (u32::from(pair[1]) << 16));
    }

    // Module-private mutable callback/status words (19 x 4 bytes, zero-initialized):
    // +0..+8:   sd_trans_cb[2] (15h)
    // +8:       sd_irq_cb (16h)
    // +12..+20: sd_trans_intr_fn[2] (1Ah)
    // +20..+28: sd_trans_intr_arg[2] (1Ah / 1Ch)
    // +28:      sd_spu2_intr_fn (1Bh)
    // +32:      sd_spu2_intr_arg (1Bh / 1Dh)
    // +36..+44: sd_block_active[2] (12h / 14h / 1Eh)
    // +44..+52: sd_block_buf[2] (base IOP RAM address)
    // +52..+60: sd_block_half_size[2] (half-buffer byte length)
    // +60..+68: sd_block_mode[2] (mode flags; bit 4 = SD_TRANS_LOOP)
    // +68..+76: sd_block_half_idx[2] (active half index: 0 or 1)
    let lbl_sd_data = b.asm.here();
    for _ in 0..19 {
        b.asm.emit(0);
    }

    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_quit);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 04h sceSdInit(flag): enable SPU2 Core 0 & Core 1 master/AutoDMA volume,
    // voice mix enables, core ATTR, IOP DMA ch 4 & ch 7, and register IOP
    // IRQ 3 (DMA) and IRQ 9 (SPU2) completion handlers.
    b.asm.bind(lbl_init);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.asm.li32(reg::T0, IOP_SPU2_BASE);
    b.asm.addiu(reg::T1, reg::ZERO, 0x3FFF);
    b.asm.sh(reg::T1, reg::T0, 0x760); // Core 0 MVOL_L
    b.asm.sh(reg::T1, reg::T0, 0x762); // Core 0 MVOL_R
    b.asm.sh(reg::T1, reg::T0, 0x788); // Core 1 MVOL_L
    b.asm.sh(reg::T1, reg::T0, 0x78A); // Core 1 MVOL_R
    b.asm.addiu(reg::T1, reg::ZERO, 0x7FFF);
    b.asm.sh(reg::T1, reg::T0, 0x768); // Core 0 AVOL_L
    b.asm.sh(reg::T1, reg::T0, 0x76A); // Core 0 AVOL_R
    b.asm.sh(reg::T1, reg::T0, 0x76C); // Core 0 BVOL_L (AutoDMA volume)
    b.asm.sh(reg::T1, reg::T0, 0x76E); // Core 0 BVOL_R
    b.asm.sh(reg::T1, reg::T0, 0x790); // Core 1 AVOL_L (Core 0 -> Core 1 volume)
    b.asm.sh(reg::T1, reg::T0, 0x792); // Core 1 AVOL_R
    b.asm.sh(reg::T1, reg::T0, 0x794); // Core 1 BVOL_L (AutoDMA volume)
    b.asm.sh(reg::T1, reg::T0, 0x796); // Core 1 BVOL_R
    b.asm.addiu(reg::T1, reg::ZERO, -1); // 0xFFFF
    b.asm.addiu(reg::T2, reg::ZERO, 0x00FF);
    for core_off in [0i16, 0x400i16] {
        b.asm.sh(reg::T1, reg::T0, core_off + 0x188); // VMIXL_LO
        b.asm.sh(reg::T2, reg::T0, core_off + 0x18A); // VMIXL_HI
        b.asm.sh(reg::T1, reg::T0, core_off + 0x190); // VMIXR_LO
        b.asm.sh(reg::T2, reg::T0, core_off + 0x192); // VMIXR_HI
    }
    b.asm.addiu(reg::T1, reg::ZERO, 0x0FFC);
    b.asm.sh(reg::T1, reg::T0, 0x198); // Core 0 MMIX
    b.asm.sh(reg::T1, reg::T0, 0x598); // Core 1 MMIX
    b.asm.li32(reg::T1, 0xC000); // Core enable + unmute
    b.asm.sh(reg::T1, reg::T0, 0x19A); // Core 0 ATTR
    b.asm.sh(reg::T1, reg::T0, 0x59A); // Core 1 ATTR
    // Enable ch 4 (DPCR bit 19) and ch 7 (DPCR2 bit 3) + DMAC global & IRQ masks.
    b.asm.li32(reg::T0, IOP_DMA_DPCR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 1 << 19);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T0, IOP_DMA_DPCR2);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.nop();
    b.asm.ori(reg::T1, reg::T1, 1 << 3);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T0, IOP_DMA_DMACEN);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T0, IOP_DMA_DMACINTEN);
    b.asm.sw(reg::T1, reg::T0, 0);
    // DICR: enable master IRQ (bit 23) + ch 4 IRQ mask (bit 20), preserve low 24 bits.
    b.asm.li32(reg::T0, IOP_DMA_DICR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 0x00FF_FFFF);
    b.asm.and(reg::T1, reg::T1, reg::T2);
    b.asm.li32(reg::T2, (1 << 23) | (1 << 20));
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    // DICR2: enable ch 7 IRQ mask (bit 16), preserve low 24 bits.
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 0x00FF_FFFF);
    b.asm.and(reg::T1, reg::T1, reg::T2);
    b.asm.li32(reg::T2, 1 << 16);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    // Register & enable IRQ 3 (DMA) and IRQ 9 (SPU2).
    b.asm.addiu(reg::A0, reg::ZERO, 3);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.la_reloc(reg::A2, lbl_dma_irq);
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(imp_reg_intr);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 3);
    b.jal_reloc(imp_en_intr);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 9);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.la_reloc(reg::A2, lbl_spu2_irq);
    b.asm.mov(reg::A3, reg::ZERO);
    b.jal_reloc(imp_reg_intr);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 9);
    b.jal_reloc(imp_en_intr);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h sceSdSetParam($a0 = entry, $a1 = val) / 06h sceSdGetParam($a0 = entry).
    // Sony LIBSD entry encoding:
    // - Voice params (`(entry & 0x80) == 0`, `id = entry >> 8` in `0..=7`):
    //   `core = entry & 1`, `voice = (entry >> 1) & 0x1F` (`0..23`) ->
    //   `SPU2_BASE + core*0x400 + voice*16 + id*2` (`VOLL..VOLXR`).
    // - Core params (`(entry & 0x80) != 0` or `id >= 8`):
    //   `0x08` (`SD_P_MMIX`) -> `core*0x400 + 0x198`,
    //   `0x09..=0x12` (`SD_P_MVOLL..SD_P_MVOLXR`) -> `0x760 + core*0x28 + (id - 9)*2`.
    for (lbl, is_write) in [(lbl_set_param, true), (lbl_get_param, false)] {
        b.asm.bind(lbl);
        b.asm.andi(reg::T0, reg::A0, 1); // core (0 or 1)
        b.asm.srl(reg::T2, reg::A0, 8);
        b.asm.andi(reg::T2, reg::T2, 0xFF); // id
        b.asm.andi(reg::T3, reg::A0, 0x0080); // core-param bit
        let sp_core = b.asm.new_label();
        let sp_mmix = b.asm.new_label();
        let sp_done = b.asm.new_label();
        let sp_go = b.asm.new_label();
        b.asm.bne(reg::T3, reg::ZERO, sp_core);
        b.asm.nop();
        b.asm.sltiu(reg::T4, reg::T2, 8);
        b.asm.beq(reg::T4, reg::ZERO, sp_core);
        b.asm.nop();
        // Voice param (`SD_VP_*`, id 0..=7).
        b.asm.srl(reg::T4, reg::A0, 1);
        b.asm.andi(reg::T4, reg::T4, 0x1F); // voice 0..23
        b.asm.sltiu(reg::T5, reg::T4, 24);
        b.asm.beq(reg::T5, reg::ZERO, sp_done);
        b.asm.nop();
        b.asm.sll(reg::T1, reg::T0, 10); // core * 0x400
        b.asm.sll(reg::T4, reg::T4, 4); // voice * 16
        b.asm.addu(reg::T1, reg::T1, reg::T4);
        b.asm.sll(reg::T2, reg::T2, 1); // id * 2
        b.asm.addu(reg::T1, reg::T1, reg::T2);
        b.asm.beq(reg::ZERO, reg::ZERO, sp_go);
        b.asm.nop();

        // Core param (`SD_P_*`).
        b.asm.bind(sp_core);
        b.asm.addiu(reg::T4, reg::ZERO, 8);
        b.asm.beq(reg::T2, reg::T4, sp_mmix);
        b.asm.nop();
        b.asm.addiu(reg::T4, reg::T2, -9);
        b.asm.sltiu(reg::T5, reg::T4, 10); // 0x09..=0x12 (MVOLL..MVOLXR)
        b.asm.beq(reg::T5, reg::ZERO, sp_done);
        b.asm.nop();
        // 0x760 + core * 0x28 + (id - 9) * 2
        b.asm.sll(reg::T5, reg::T0, 5); // core * 32
        b.asm.sll(reg::T6, reg::T0, 3); // core * 8
        b.asm.addu(reg::T1, reg::T5, reg::T6); // core * 0x28
        b.asm.sll(reg::T4, reg::T4, 1); // (id - 9) * 2
        b.asm.addu(reg::T1, reg::T1, reg::T4);
        b.asm.addiu(reg::T1, reg::T1, 0x760);
        b.asm.beq(reg::ZERO, reg::ZERO, sp_go);
        b.asm.nop();

        b.asm.bind(sp_mmix);
        b.asm.sll(reg::T1, reg::T0, 10);
        b.asm.addiu(reg::T1, reg::T1, 0x198);

        b.asm.bind(sp_go);
        b.asm.li32(reg::T3, IOP_SPU2_BASE);
        b.asm.addu(reg::T1, reg::T3, reg::T1);
        if is_write {
            b.asm.sh(reg::A1, reg::T1, 0);
        } else {
            b.asm.lhu(reg::V0, reg::T1, 0);
            b.asm.nop();
            b.asm.jr(reg::RA);
            b.asm.nop();
        }
        b.asm.bind(sp_done);
        if !is_write {
            b.asm.mov(reg::V0, reg::ZERO);
        }
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 07h sceSdSetSwitch($a0 = entry, $a1 = mask24) / 08h sceSdGetSwitch($a0 = entry).
    // Sony LIBSD `SD_S_*`: `0x13` PMON (+0x180), `0x14` NON (+0x184), `0x15` KON (+0x1A0),
    // `0x16` KOFF (+0x1A4), `0x17` ENDX (+0x340), `0x18` VMIXL (+0x188),
    // `0x19` VMIXEL (+0x18C), `0x1A` VMIXR (+0x190), `0x1B` VMIXER (+0x194), plus legacy `0..2`.
    for (lbl, is_write) in [(lbl_set_switch, true), (lbl_get_switch, false)] {
        b.asm.bind(lbl);
        b.asm.andi(reg::T0, reg::A0, 1);
        b.asm.sll(reg::T0, reg::T0, 10); // core * 0x400
        b.asm.li32(reg::T1, IOP_SPU2_BASE);
        b.asm.addu(reg::T1, reg::T1, reg::T0);
        b.asm.srl(reg::T2, reg::A0, 8);
        b.asm.andi(reg::T2, reg::T2, 0xFF);
        let sw_go = b.asm.new_label();
        let sw_done = b.asm.new_label();
        let sw_cases: &[(i16, i16)] = &[
            (0x13, 0x180), // SD_S_PMON
            (0x14, 0x184), // SD_S_NON
            (0x15, 0x1A0), // SD_S_KON
            (0x16, 0x1A4), // SD_S_KOFF
            (0x17, 0x340), // SD_S_ENDX
            (0x18, 0x188), // SD_S_VMIXL
            (0x19, 0x18C), // SD_S_VMIXEL
            (0x1A, 0x190), // SD_S_VMIXR
            (0x1B, 0x194), // SD_S_VMIXER
            (0x00, 0x1A0), // legacy test KON
            (0x01, 0x1A4), // legacy test KOFF
            (0x02, 0x340), // legacy test ENDX
        ];
        for &(id, off) in sw_cases {
            let next = b.asm.new_label();
            b.asm.addiu(reg::T3, reg::ZERO, id);
            b.asm.bne(reg::T2, reg::T3, next);
            b.asm.nop();
            b.asm.addiu(reg::T1, reg::T1, off);
            b.asm.beq(reg::ZERO, reg::ZERO, sw_go);
            b.asm.nop();
            b.asm.bind(next);
        }
        b.asm.beq(reg::ZERO, reg::ZERO, sw_done);
        b.asm.nop();

        b.asm.bind(sw_go);
        if is_write {
            b.asm.sh(reg::A1, reg::T1, 0);
            b.asm.srl(reg::T3, reg::A1, 16);
            b.asm.sh(reg::T3, reg::T1, 2);
        } else {
            b.asm.lhu(reg::T3, reg::T1, 0);
            b.asm.lhu(reg::T4, reg::T1, 2);
            b.asm.nop();
            b.asm.sll(reg::T4, reg::T4, 16);
            b.asm.or(reg::V0, reg::T3, reg::T4);
            b.asm.jr(reg::RA);
            b.asm.nop();
        }
        b.asm.bind(sw_done);
        if !is_write {
            b.asm.mov(reg::V0, reg::ZERO);
        }
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 09h sceSdSetAddr($a0 = entry, $a1 = byte_addr) / 0Ah sceSdGetAddr($a0 = entry).
    // Sony LIBSD:
    // - Voice addresses (`(entry & 0x40) != 0`, `id = entry >> 8` in `0x20..=0x22`):
    //   `SD_VA_SSA` (0x2040), `SD_VA_LSAX` (0x2140), `SD_VA_NAX` (0x2240) ->
    //   `core*0x400 + 0x1C0 + voice*12 + (id - 0x20)*4`.
    // - Core addresses: `0x1C` ESA (+0x2E0), `0x1E`/0 TSA (+0x1A8), `0x1F`/1 IRQA (+0x19C).
    for (lbl, is_write) in [(lbl_set_addr, true), (lbl_get_addr, false)] {
        b.asm.bind(lbl);
        b.asm.andi(reg::T0, reg::A0, 1);
        b.asm.sll(reg::T0, reg::T0, 10); // core * 0x400
        b.asm.li32(reg::T1, IOP_SPU2_BASE);
        b.asm.addu(reg::T1, reg::T1, reg::T0);
        b.asm.srl(reg::T2, reg::A0, 8);
        b.asm.andi(reg::T2, reg::T2, 0xFF);
        let addr_go = b.asm.new_label();
        let addr_done = b.asm.new_label();
        let addr_core = b.asm.new_label();
        b.asm.andi(reg::T3, reg::A0, 0x0040);
        b.asm.beq(reg::T3, reg::ZERO, addr_core);
        b.asm.nop();
        // Voice address (`SD_VA_SSA` 0x20, `SD_VA_LSAX` 0x21, `SD_VA_NAX` 0x22).
        b.asm.addiu(reg::T4, reg::T2, -0x20);
        b.asm.sltiu(reg::T5, reg::T4, 3);
        b.asm.beq(reg::T5, reg::ZERO, addr_done);
        b.asm.nop();
        b.asm.srl(reg::T5, reg::A0, 1);
        b.asm.andi(reg::T5, reg::T5, 0x1F); // voice 0..23
        b.asm.sltiu(reg::T6, reg::T5, 24);
        b.asm.beq(reg::T6, reg::ZERO, addr_done);
        b.asm.nop();
        // voice * 12 = (voice << 3) + (voice << 2)
        b.asm.sll(reg::T6, reg::T5, 3);
        b.asm.sll(reg::T7, reg::T5, 2);
        b.asm.addu(reg::T5, reg::T6, reg::T7);
        b.asm.sll(reg::T4, reg::T4, 2); // slot * 4
        b.asm.addu(reg::T5, reg::T5, reg::T4);
        b.asm.addiu(reg::T5, reg::T5, 0x1C0);
        b.asm.addu(reg::T1, reg::T1, reg::T5);
        b.asm.beq(reg::ZERO, reg::ZERO, addr_go);
        b.asm.nop();

        b.asm.bind(addr_core);
        let addr_cases: &[(i16, i16)] = &[
            (0x1E, 0x1A8), // SD_A_TSA
            (0x1F, 0x19C), // SD_A_IRQA
            (0x1C, 0x2E0), // SD_A_ESA
            (0x00, 0x1A8), // legacy test TSA
            (0x01, 0x19C), // legacy test IRQA
        ];
        for &(id, off) in addr_cases {
            let next = b.asm.new_label();
            b.asm.addiu(reg::T3, reg::ZERO, id);
            b.asm.bne(reg::T2, reg::T3, next);
            b.asm.nop();
            b.asm.addiu(reg::T1, reg::T1, off);
            b.asm.beq(reg::ZERO, reg::ZERO, addr_go);
            b.asm.nop();
            b.asm.bind(next);
        }
        b.asm.beq(reg::ZERO, reg::ZERO, addr_done);
        b.asm.nop();

        b.asm.bind(addr_go);
        if is_write {
            // Convert byte address to SPU2 halfword address (`val >> 1`).
            b.asm.srl(reg::T3, reg::A1, 1);
            b.asm.srl(reg::T4, reg::T3, 16);
            b.asm.sh(reg::T4, reg::T1, 0); // HI
            b.asm.sh(reg::T3, reg::T1, 2); // LO
        } else {
            b.asm.lhu(reg::T4, reg::T1, 0); // HI
            b.asm.lhu(reg::T3, reg::T1, 2); // LO
            b.asm.nop();
            b.asm.sll(reg::T4, reg::T4, 16);
            b.asm.or(reg::V0, reg::T3, reg::T4);
            b.asm.sll(reg::V0, reg::V0, 1); // halfword -> byte address
            b.asm.jr(reg::RA);
            b.asm.nop();
        }
        b.asm.bind(addr_done);
        if !is_write {
            b.asm.mov(reg::V0, reg::ZERO);
        }
        b.asm.jr(reg::RA);
        b.asm.nop();
    }

    // 0Bh sceSdSetCoreAttr($a0 = entry, $a1 = val) / 0Ch sceSdGetCoreAttr($a0 = entry).
    // Sony LIBSD `entry = (attr_id << 1) | core`:
    // - 1 (`SD_C_EFFECT_ENABLE`): ATTR bit 7 (`0x0080`)
    // - 2 (`SD_C_IRQ_ENABLE`):    ATTR bit 6 (`0x0040`)
    // - 3 (`SD_C_MUTE_ENABLE`):   ATTR bit 14 (`0x4000`, 0 = unmuted/set, 1 = muted/clear)
    // - 4 (`SD_C_NOISE_CLK`):     ATTR bits 8..13 (`0x3F00`)
    b.asm.bind(lbl_set_attr);
    b.asm.andi(reg::T0, reg::A0, 1);
    b.asm.sll(reg::T0, reg::T0, 10);
    b.asm.li32(reg::T1, IOP_SPU2_BASE + 0x19A);
    b.asm.addu(reg::T1, reg::T1, reg::T0);
    b.asm.lhu(reg::T2, reg::T1, 0); // current ATTR
    b.asm.srl(reg::T3, reg::A0, 1);
    b.asm.andi(reg::T3, reg::T3, 7); // attr_id
    let ca_chk2 = b.asm.new_label();
    let ca_chk3 = b.asm.new_label();
    let ca_chk4 = b.asm.new_label();
    let ca_store = b.asm.new_label();
    let ca_done = b.asm.new_label();
    // 1: EFFECT_ENABLE (bit 7 = 0x0080)
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    b.asm.bne(reg::T3, reg::T4, ca_chk2);
    b.asm.nop();
    b.asm.li32(reg::T5, !0x0080u32);
    b.asm.and(reg::T2, reg::T2, reg::T5);
    b.asm.beq(reg::A1, reg::ZERO, ca_store);
    b.asm.nop();
    b.asm.ori(reg::T2, reg::T2, 0x0080);
    b.asm.beq(reg::ZERO, reg::ZERO, ca_store);
    b.asm.nop();
    // 2: IRQ_ENABLE (bit 6 = 0x0040)
    b.asm.bind(ca_chk2);
    b.asm.addiu(reg::T4, reg::ZERO, 2);
    b.asm.bne(reg::T3, reg::T4, ca_chk3);
    b.asm.nop();
    b.asm.li32(reg::T5, !0x0040u32);
    b.asm.and(reg::T2, reg::T2, reg::T5);
    b.asm.beq(reg::A1, reg::ZERO, ca_store);
    b.asm.nop();
    b.asm.ori(reg::T2, reg::T2, 0x0040);
    b.asm.beq(reg::ZERO, reg::ZERO, ca_store);
    b.asm.nop();
    // 3: MUTE_ENABLE (bit 14 = 0x4000; val == 0 -> unmuted/bit14=1, val != 0 -> muted/bit14=0)
    b.asm.bind(ca_chk3);
    b.asm.addiu(reg::T4, reg::ZERO, 3);
    b.asm.bne(reg::T3, reg::T4, ca_chk4);
    b.asm.nop();
    b.asm.li32(reg::T5, !0x4000u32);
    b.asm.and(reg::T2, reg::T2, reg::T5);
    b.asm.bne(reg::A1, reg::ZERO, ca_store);
    b.asm.nop();
    b.asm.ori(reg::T2, reg::T2, 0x4000);
    b.asm.beq(reg::ZERO, reg::ZERO, ca_store);
    b.asm.nop();
    // 4: NOISE_CLK (bits 8..13)
    b.asm.bind(ca_chk4);
    b.asm.addiu(reg::T4, reg::ZERO, 4);
    b.asm.bne(reg::T3, reg::T4, ca_done);
    b.asm.nop();
    b.asm.li32(reg::T5, !0x3F00u32);
    b.asm.and(reg::T2, reg::T2, reg::T5);
    b.asm.andi(reg::T4, reg::A1, 0x3F);
    b.asm.sll(reg::T4, reg::T4, 8);
    b.asm.or(reg::T2, reg::T2, reg::T4);
    b.asm.bind(ca_store);
    b.asm.sh(reg::T2, reg::T1, 0);
    b.asm.bind(ca_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(lbl_get_attr);
    b.asm.andi(reg::T0, reg::A0, 1);
    b.asm.sll(reg::T0, reg::T0, 10);
    b.asm.li32(reg::T1, IOP_SPU2_BASE + 0x19A);
    b.asm.addu(reg::T1, reg::T1, reg::T0);
    b.asm.lhu(reg::T2, reg::T1, 0);
    b.asm.srl(reg::T3, reg::A0, 1);
    b.asm.andi(reg::T3, reg::T3, 7);
    let ga_chk2 = b.asm.new_label();
    let ga_chk3 = b.asm.new_label();
    let ga_chk4 = b.asm.new_label();
    let ga_zero = b.asm.new_label();
    let ga_ret = b.asm.new_label();
    b.asm.addiu(reg::T4, reg::ZERO, 1);
    b.asm.bne(reg::T3, reg::T4, ga_chk2);
    b.asm.nop();
    b.asm.srl(reg::V0, reg::T2, 7);
    b.asm.andi(reg::V0, reg::V0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, ga_ret);
    b.asm.nop();
    b.asm.bind(ga_chk2);
    b.asm.addiu(reg::T4, reg::ZERO, 2);
    b.asm.bne(reg::T3, reg::T4, ga_chk3);
    b.asm.nop();
    b.asm.srl(reg::V0, reg::T2, 6);
    b.asm.andi(reg::V0, reg::V0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, ga_ret);
    b.asm.nop();
    b.asm.bind(ga_chk3);
    b.asm.addiu(reg::T4, reg::ZERO, 3);
    b.asm.bne(reg::T3, reg::T4, ga_chk4);
    b.asm.nop();
    b.asm.srl(reg::V0, reg::T2, 14);
    b.asm.andi(reg::V0, reg::V0, 1);
    b.asm.xori(reg::V0, reg::V0, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, ga_ret);
    b.asm.nop();
    b.asm.bind(ga_chk4);
    b.asm.addiu(reg::T4, reg::ZERO, 4);
    b.asm.bne(reg::T3, reg::T4, ga_zero);
    b.asm.nop();
    b.asm.srl(reg::V0, reg::T2, 8);
    b.asm.andi(reg::V0, reg::V0, 0x3F);
    b.asm.beq(reg::ZERO, reg::ZERO, ga_ret);
    b.asm.nop();
    b.asm.bind(ga_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bind(ga_ret);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 11h sceSdVoiceTrans($a0 = chan, $a1 = mode, $a2 = iop_addr, $a3 = spu_byte_addr, SP+16 = size):
    // Programs Core 0/1 TSA. When `mode & 0x08` (`SD_TRANS_BY_IO`) is set, transfers
    // halfwords directly via `SPU2 DATA` (`+0x1AC`) without disturbing AutoDMA or DMA
    // channels; otherwise disables AutoDMA on this core and starts IOP DMA ch 4 or 7.
    b.asm.bind(lbl_voice_trans);
    b.asm.lw(reg::T7, reg::SP, 16); // size in bytes
    b.asm.andi(reg::T0, reg::A0, 1); // core 0 or 1
    let vt_zero = b.asm.new_label();
    b.asm.beq(reg::T7, reg::ZERO, vt_zero);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::T0, 10);
    b.asm.li32(reg::T2, IOP_SPU2_BASE);
    b.asm.addu(reg::T2, reg::T2, reg::T1);
    // Write TSA = spu_byte_addr >> 1 (halfword address).
    b.asm.srl(reg::T3, reg::A3, 1);
    b.asm.srl(reg::T4, reg::T3, 16);
    b.asm.sh(reg::T4, reg::T2, 0x1A8); // TSA_HI
    b.asm.sh(reg::T3, reg::T2, 0x1AA); // TSA_LO

    // Check `mode & 0x08` (`SD_TRANS_BY_IO`): programmed I/O through `DATA` (`+0x1AC`).
    let vt_by_dma = b.asm.new_label();
    b.asm.andi(reg::T3, reg::A1, 0x08);
    b.asm.beq(reg::T3, reg::ZERO, vt_by_dma);
    b.asm.nop();
    b.asm.mov(reg::T6, reg::A2); // iop cursor
    b.asm.srl(reg::T5, reg::T7, 1); // halfword count
    let vt_io_read = b.asm.new_label();
    let vt_io_done = b.asm.new_label();
    b.asm.andi(reg::T3, reg::A1, 1);
    b.asm.bne(reg::T3, reg::ZERO, vt_io_read);
    b.asm.nop();
    let vt_io_wloop = b.asm.here();
    b.asm.beq(reg::T5, reg::ZERO, vt_io_done);
    b.asm.nop();
    b.asm.lhu(reg::T4, reg::T6, 0);
    b.asm.addiu(reg::T6, reg::T6, 2); // fills load-delay slot
    b.asm.sh(reg::T4, reg::T2, 0x1AC); // DATA
    b.asm.addiu(reg::T5, reg::T5, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, vt_io_wloop);
    b.asm.nop();
    b.asm.bind(vt_io_read);
    let vt_io_rloop = b.asm.here();
    b.asm.beq(reg::T5, reg::ZERO, vt_io_done);
    b.asm.nop();
    b.asm.lhu(reg::T4, reg::T2, 0x1AC); // DATA
    b.asm.addiu(reg::T5, reg::T5, -1); // fills load-delay slot
    b.asm.sh(reg::T4, reg::T6, 0);
    b.asm.addiu(reg::T6, reg::T6, 2);
    b.asm.beq(reg::ZERO, reg::ZERO, vt_io_rloop);
    b.asm.nop();
    b.asm.bind(vt_io_done);
    b.asm.mov(reg::V0, reg::T7);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(vt_by_dma);
    // Clear AutoDMA on this core and mark block_active[core] = 0.
    b.asm.sh(reg::ZERO, reg::T2, 0x1B0); // ADMA_CTRL = 0
    b.la_reloc(reg::T3, lbl_sd_data);
    b.asm.sll(reg::T4, reg::T0, 2);
    b.asm.addu(reg::T3, reg::T3, reg::T4);
    b.asm.sw(reg::ZERO, reg::T3, 36); // sd_block_active[chan] = 0

    // Select DMA channel base: Core 0 -> ch 4 (`1F80_10C0h`), Core 1 -> ch 7 (`1F80_1500h`).
    let vt_core1 = b.asm.new_label();
    let vt_dma = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, vt_core1);
    b.asm.nop();
    b.asm.li32(reg::T5, IOP_DMA_LO_BASE + 0x40);
    b.asm.beq(reg::ZERO, reg::ZERO, vt_dma);
    b.asm.nop();
    b.asm.bind(vt_core1);
    b.asm.li32(reg::T5, IOP_DMA_HI_BASE);

    b.asm.bind(vt_dma);
    b.asm.li32(reg::T6, 0x001F_FFFF);
    b.asm.and(reg::T6, reg::A2, reg::T6);
    b.asm.sw(reg::T6, reg::T5, 0x0); // MADR
    // mode bit 0 == 0 -> write (FROM_RAM = 1), mode bit 0 == 1 -> read (FROM_RAM = 0).
    b.asm.andi(reg::T1, reg::A1, 1);
    b.asm.xori(reg::T1, reg::T1, 1);
    let vt_small = b.asm.new_label();
    let vt_slice = b.asm.new_label();
    let vt_go = b.asm.new_label();
    // Use burst mode (exact 32-bit word count) for transfers < 64 B or non-64-byte-aligned
    // transfers <= 256 KB so DMA never over-transfers past the caller's buffer.
    b.asm.sltiu(reg::T3, reg::T7, 64);
    b.asm.bne(reg::T3, reg::ZERO, vt_small);
    b.asm.nop();
    b.asm.andi(reg::T3, reg::T7, 63);
    b.asm.beq(reg::T3, reg::ZERO, vt_slice);
    b.asm.nop();
    b.asm.li32(reg::T4, 0x0004_0001);
    b.asm.sltu(reg::T3, reg::T7, reg::T4);
    b.asm.bne(reg::T3, reg::ZERO, vt_small);
    b.asm.nop();
    // Slice mode: BS = 16 words (64 bytes), BA = (size + 63) >> 6, CHCR sync=1 (0x0100_0200).
    b.asm.bind(vt_slice);
    b.asm.addiu(reg::T6, reg::T7, 63);
    b.asm.srl(reg::T6, reg::T6, 6);
    b.asm.sll(reg::T6, reg::T6, 16);
    b.asm.ori(reg::T6, reg::T6, 16);
    b.asm.sw(reg::T6, reg::T5, 0x4); // BCR
    b.asm.li32(reg::T2, 0x0100_0200);
    b.asm.beq(reg::ZERO, reg::ZERO, vt_go);
    b.asm.nop();
    b.asm.bind(vt_small);
    b.asm.addiu(reg::T6, reg::T7, 3);
    b.asm.srl(reg::T6, reg::T6, 2); // words = ceil(size / 4)
    b.asm.andi(reg::T6, reg::T6, 0xFFFF);
    b.asm.sw(reg::T6, reg::T5, 0x4); // BCR (burst mode)
    b.asm.lui(reg::T2, 0x0100); // CHCR_START (burst)
    b.asm.bind(vt_go);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T5, 0x8); // CHCR
    b.asm.bind(vt_zero);
    b.asm.mov(reg::V0, reg::T7);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 13h sceSdVoiceTransStatus($a0 = chan, $a1 = flag: 1 = wait, 0 = poll).
    b.asm.bind(lbl_voice_stat);
    b.asm.andi(reg::T0, reg::A0, 1);
    let vs_core1 = b.asm.new_label();
    let vs_check = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, vs_core1);
    b.asm.nop();
    b.asm.li32(reg::T5, IOP_DMA_LO_BASE + 0x40);
    b.asm.beq(reg::ZERO, reg::ZERO, vs_check);
    b.asm.nop();
    b.asm.bind(vs_core1);
    b.asm.li32(reg::T5, IOP_DMA_HI_BASE);

    b.asm.bind(vs_check);
    let vs_poll = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, vs_poll);
    b.asm.nop();
    let vs_wait = b.asm.here();
    b.asm.lw(reg::T1, reg::T5, 0x8);
    b.asm.lui(reg::T2, 0x0100);
    b.asm.and(reg::T1, reg::T1, reg::T2);
    b.asm.bne(reg::T1, reg::ZERO, vs_wait);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.asm.bind(vs_poll);
    b.asm.lw(reg::T1, reg::T5, 0x8);
    b.asm.lui(reg::T2, 0x0100);
    b.asm.and(reg::T1, reg::T1, reg::T2);
    b.asm.sltiu(reg::V0, reg::T1, 1); // 1 if done, 0 if busy
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Dh ushort sceSdNote2Pitch($a0 = center_note, $a1 = center_fine, $a2 = note, $a3 = fine)
    b.asm.bind(lbl_note2pitch);
    b.asm.andi(reg::T0, reg::A0, 0xFFFF);
    b.asm.andi(reg::T1, reg::A2, 0xFFFF);
    b.asm.subu(reg::T2, reg::T1, reg::T0); // delta semitones
    b.asm.mov(reg::T3, reg::ZERO); // octaves
    let n2p_pos = b.asm.new_label();
    let n2p_neg_loop = b.asm.here();
    b.asm.bgez(reg::T2, n2p_pos);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T2, 12);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, n2p_neg_loop);
    b.asm.nop();
    b.asm.bind(n2p_pos);
    let n2p_lookup = b.asm.new_label();
    let n2p_pos_loop = b.asm.here();
    b.asm.slti(reg::T4, reg::T2, 12);
    b.asm.bne(reg::T4, reg::ZERO, n2p_lookup);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T2, -12);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, n2p_pos_loop);
    b.asm.nop();
    b.asm.bind(n2p_lookup);
    b.la_reloc(reg::T0, lbl_pitch_table);
    b.asm.sll(reg::T2, reg::T2, 1);
    b.asm.addu(reg::T0, reg::T0, reg::T2);
    b.asm.lhu(reg::V0, reg::T0, 0);
    b.asm.nop();
    let n2p_shift_down = b.asm.new_label();
    let n2p_clamp = b.asm.new_label();
    let n2p_ret = b.asm.new_label();
    b.asm.beq(reg::T3, reg::ZERO, n2p_clamp);
    b.asm.nop();
    b.asm.bltz(reg::T3, n2p_shift_down);
    b.asm.nop();
    // Positive octave shift: if oct >= 2 -> clamp directly to 0x3FFF.
    b.asm.slti(reg::T4, reg::T3, 2);
    let n2p_max = b.asm.new_label();
    b.asm.beq(reg::T4, reg::ZERO, n2p_max);
    b.asm.nop();
    b.asm.sllv(reg::V0, reg::V0, reg::T3);
    b.asm.beq(reg::ZERO, reg::ZERO, n2p_clamp);
    b.asm.nop();
    b.asm.bind(n2p_shift_down);
    b.asm.subu(reg::T3, reg::ZERO, reg::T3);
    b.asm.sltiu(reg::T4, reg::T3, 16);
    let n2p_zero = b.asm.new_label();
    b.asm.beq(reg::T4, reg::ZERO, n2p_zero);
    b.asm.nop();
    b.asm.srlv(reg::V0, reg::V0, reg::T3);
    b.asm.beq(reg::ZERO, reg::ZERO, n2p_clamp);
    b.asm.nop();
    b.asm.bind(n2p_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, n2p_ret);
    b.asm.nop();
    b.asm.bind(n2p_clamp);
    b.asm.addiu(reg::T4, reg::ZERO, 0x3FFF);
    b.asm.sltu(reg::T5, reg::T4, reg::V0); // 0x3FFF < V0?
    b.asm.beq(reg::T5, reg::ZERO, n2p_ret);
    b.asm.nop();
    b.asm.bind(n2p_max);
    b.asm.addiu(reg::V0, reg::ZERO, 0x3FFF);
    b.asm.bind(n2p_ret);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Eh ushort sceSdPitch2Note($a0 = center_note, $a1 = center_fine, $a2 = pitch)
    b.asm.bind(lbl_pitch2note);
    b.asm.andi(reg::T0, reg::A2, 0xFFFF);
    let p2n_zero = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, p2n_zero);
    b.asm.nop();
    b.asm.mov(reg::T1, reg::ZERO); // octaves
    let p2n_norm_hi = b.asm.new_label();
    let p2n_norm_lo = b.asm.here();
    b.asm.sltiu(reg::T2, reg::T0, 0x1000);
    b.asm.beq(reg::T2, reg::ZERO, p2n_norm_hi);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, p2n_norm_lo);
    b.asm.nop();
    b.asm.bind(p2n_norm_hi);
    let p2n_scan = b.asm.new_label();
    let p2n_hi_loop = b.asm.here();
    b.asm.sltiu(reg::T2, reg::T0, 0x2000);
    b.asm.bne(reg::T2, reg::ZERO, p2n_scan);
    b.asm.nop();
    b.asm.srl(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, p2n_hi_loop);
    b.asm.nop();
    b.asm.bind(p2n_scan);
    b.la_reloc(reg::T3, lbl_pitch_table);
    b.asm.addiu(reg::T2, reg::ZERO, 11); // semi = 11..0
    let p2n_found = b.asm.new_label();
    let p2n_scan_loop = b.asm.here();
    b.asm.sll(reg::T4, reg::T2, 1);
    b.asm.addu(reg::T4, reg::T3, reg::T4);
    b.asm.lhu(reg::T5, reg::T4, 0);
    b.asm.nop();
    b.asm.sltu(reg::T6, reg::T0, reg::T5); // p < table[semi]?
    b.asm.beq(reg::T6, reg::ZERO, p2n_found);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, p2n_found);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, p2n_scan_loop);
    b.asm.nop();
    b.asm.bind(p2n_found);
    // note = center_note + oct * 12 + semi, clamped to 0..=127.
    b.asm.sll(reg::T4, reg::T1, 3);
    b.asm.sll(reg::T5, reg::T1, 2);
    b.asm.addu(reg::T4, reg::T4, reg::T5); // oct * 12
    b.asm.andi(reg::T5, reg::A0, 0xFFFF);
    b.asm.addu(reg::T5, reg::T5, reg::T4);
    b.asm.addu(reg::T5, reg::T5, reg::T2);
    let p2n_not_neg = b.asm.new_label();
    b.asm.bgez(reg::T5, p2n_not_neg);
    b.asm.nop();
    b.asm.mov(reg::T5, reg::ZERO);
    b.asm.bind(p2n_not_neg);
    b.asm.slti(reg::T6, reg::T5, 128);
    let p2n_pack = b.asm.new_label();
    b.asm.bne(reg::T6, reg::ZERO, p2n_pack);
    b.asm.nop();
    b.asm.addiu(reg::T5, reg::ZERO, 127);
    b.asm.bind(p2n_pack);
    b.asm.sll(reg::V0, reg::T5, 8);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(p2n_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 0Fh sceSdProcBatch / 10h sceSdProcBatchEx($a0 = batch, $a1 = result, $a2 = num):
    // Clears `result[0..num]` if non-null and returns 0 (`sceSdBatch` layout not known).
    b.asm.bind(lbl_proc_batch);
    let pb_done = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, pb_done);
    b.asm.nop();
    b.asm.mov(reg::T0, reg::A1);
    b.asm.mov(reg::T1, reg::A2);
    let pb_loop = b.asm.here();
    b.asm.blez(reg::T1, pb_done);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, pb_loop);
    b.asm.nop();
    b.asm.bind(pb_done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 12h int sceSdBlockTrans($a0 = chan, $a1 = mode, $a2 = addr, $a3 = size, ...)
    // Sony LIBSD mode bits 0..1: 0 = WRITE, 1 = READ, 2 = STOP, 3 = WRITE_FROM;
    // bit 4 (`0x10`) = SD_TRANS_LOOP. Stops on `mode & 3 == 2` or `size == 0`;
    // otherwise configures real SPU2 AutoDMA (`ADMA_CTRL`) and starts IOP DMA ch 4/7.
    b.asm.bind(lbl_block_trans);
    b.asm.andi(reg::T0, reg::A1, 3);
    b.asm.addiu(reg::T1, reg::ZERO, 2); // SD_TRANS_MODE_STOP
    b.asm.beq(reg::T0, reg::T1, lbl_stop_trans);
    b.asm.nop();
    b.asm.beq(reg::A3, reg::ZERO, lbl_stop_trans);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::A0, 1); // chan = 0 or 1
    b.la_reloc(reg::T1, lbl_sd_data);
    b.asm.sll(reg::T2, reg::T0, 2);
    b.asm.addu(reg::T1, reg::T1, reg::T2);
    b.asm.addiu(reg::T3, reg::ZERO, 1);
    b.asm.sw(reg::T3, reg::T1, 36); // sd_block_active[chan] = 1
    b.asm.li32(reg::T4, 0x001F_FFFF);
    b.asm.and(reg::T4, reg::A2, reg::T4);
    b.asm.sw(reg::T4, reg::T1, 44); // sd_block_buf[chan] = addr & 0x1FFFFF
    // Double-buffer (`size / 2`) when `SD_TRANS_LOOP` (`mode & 0x10`) is set;
    // transfer the full `size` in one shot when non-looping.
    b.asm.mov(reg::T5, reg::A3);
    b.asm.andi(reg::T6, reg::A1, 0x10);
    let bt_chunk_ok = b.asm.new_label();
    b.asm.beq(reg::T6, reg::ZERO, bt_chunk_ok);
    b.asm.nop();
    b.asm.srl(reg::T5, reg::A3, 1); // half_size = size / 2
    b.asm.bind(bt_chunk_ok);
    b.asm.sw(reg::T5, reg::T1, 52); // sd_block_half_size[chan]
    b.asm.sw(reg::A1, reg::T1, 60); // sd_block_mode[chan]
    b.asm.sw(reg::ZERO, reg::T1, 68); // sd_block_half_idx[chan] = 0
    // Enable SPU2 AutoDMA write on this core (`ADMA_CTRL = 1 << chan`).
    b.asm.sll(reg::T6, reg::T0, 10);
    b.asm.li32(reg::T7, IOP_SPU2_BASE + 0x1B0);
    b.asm.addu(reg::T7, reg::T7, reg::T6);
    b.asm.sllv(reg::T3, reg::T3, reg::T0); // 1 for Core 0, 2 for Core 1
    b.asm.sh(reg::T3, reg::T7, 0);
    // Select DMA channel base: Core 0 -> ch 4, Core 1 -> ch 7.
    let bt_core1 = b.asm.new_label();
    let bt_arm = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, bt_core1);
    b.asm.nop();
    b.asm.li32(reg::T7, IOP_DMA_LO_BASE + 0x40);
    b.asm.beq(reg::ZERO, reg::ZERO, bt_arm);
    b.asm.nop();
    b.asm.bind(bt_core1);
    b.asm.li32(reg::T7, IOP_DMA_HI_BASE);
    b.asm.bind(bt_arm);
    // Support `SD_TRANS_MODE_WRITE_FROM` (`(mode & 3) == 3`): 5th arg at `16($sp)`
    // gives the initial IOP start address within `[buf, buf + size)`.
    b.asm.mov(reg::T8, reg::T4); // initial MADR = buf
    b.asm.mov(reg::T9, reg::T5); // initial remaining bytes in half = half_size
    b.asm.andi(reg::T2, reg::A1, 3);
    b.asm.addiu(reg::T3, reg::ZERO, 3);
    let bt_start_ready = b.asm.new_label();
    b.asm.bne(reg::T2, reg::T3, bt_start_ready);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::SP, 16); // start_addr
    b.asm.li32(reg::T3, 0x001F_FFFF);
    b.asm.and(reg::T2, reg::T2, reg::T3);
    b.asm.addu(reg::T3, reg::T4, reg::A3); // buf_end = buf + size
    b.asm.sltu(reg::T6, reg::T2, reg::T4); // start < buf?
    b.asm.bne(reg::T6, reg::ZERO, bt_start_ready);
    b.asm.nop();
    b.asm.sltu(reg::T6, reg::T2, reg::T3); // start < buf_end?
    b.asm.beq(reg::T6, reg::ZERO, bt_start_ready);
    b.asm.nop();
    b.asm.mov(reg::T8, reg::T2); // MADR = start_addr
    b.asm.addu(reg::T6, reg::T4, reg::T5); // half1 = buf + half_size
    let bt_wf_h0 = b.asm.new_label();
    b.asm.sltu(reg::T9, reg::T2, reg::T6); // start < half1?
    b.asm.bne(reg::T9, reg::ZERO, bt_wf_h0);
    b.asm.nop();
    b.asm.addiu(reg::T9, reg::ZERO, 1);
    b.asm.sw(reg::T9, reg::T1, 68); // sd_block_half_idx[chan] = 1
    b.asm.subu(reg::T9, reg::T3, reg::T2); // rem = buf_end - start_addr
    b.asm.beq(reg::ZERO, reg::ZERO, bt_start_ready);
    b.asm.nop();
    b.asm.bind(bt_wf_h0);
    b.asm.subu(reg::T9, reg::T6, reg::T2); // rem = half1 - start_addr
    b.asm.bind(bt_start_ready);
    b.asm.sw(reg::T8, reg::T7, 0x0); // MADR
    b.asm.srl(reg::T6, reg::T9, 6); // blocks = rem / 64
    let bt_blocks_ok = b.asm.new_label();
    b.asm.bne(reg::T6, reg::ZERO, bt_blocks_ok);
    b.asm.nop();
    b.asm.addiu(reg::T6, reg::ZERO, 1);
    b.asm.bind(bt_blocks_ok);
    b.asm.sll(reg::T6, reg::T6, 16);
    b.asm.ori(reg::T6, reg::T6, 16); // BS = 16 words (64 bytes)
    b.asm.sw(reg::T6, reg::T7, 0x4); // BCR
    b.asm.li32(reg::T6, 0x0100_0201); // CHCR: start + slice sync + from RAM
    b.asm.sw(reg::T6, reg::T7, 0x8); // CHCR
    b.asm.mov(reg::V0, reg::A3); // return transferred size on success
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 14h uint sceSdBlockTransStatus($a0 = chan, $a1 = flag):
    // Returns 0 when inactive, or `(half_idx << 24) | cur_madr` when active.
    b.asm.bind(lbl_block_stat);
    b.asm.andi(reg::T0, reg::A0, 1);
    b.la_reloc(reg::T1, lbl_sd_data);
    b.asm.sll(reg::T2, reg::T0, 2);
    b.asm.addu(reg::T1, reg::T1, reg::T2);
    b.asm.lw(reg::T3, reg::T1, 36); // sd_block_active[chan]
    b.asm.lw(reg::T4, reg::T1, 68); // sd_block_half_idx[chan]
    let bs_ret = b.asm.new_label();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::T3, reg::ZERO, bs_ret);
    b.asm.nop();
    let bs_core1 = b.asm.new_label();
    let bs_read = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, bs_core1);
    b.asm.nop();
    b.asm.li32(reg::T5, IOP_DMA_LO_BASE + 0x40);
    b.asm.beq(reg::ZERO, reg::ZERO, bs_read);
    b.asm.nop();
    b.asm.bind(bs_core1);
    b.asm.li32(reg::T5, IOP_DMA_HI_BASE);
    b.asm.bind(bs_read);
    b.asm.lw(reg::T6, reg::T5, 0x0); // current MADR
    b.asm.li32(reg::T7, 0x00FF_FFFF); // fills load-delay slot
    b.asm.and(reg::T6, reg::T6, reg::T7);
    b.asm.sll(reg::T4, reg::T4, 24);
    b.asm.or(reg::V0, reg::T4, reg::T6);
    b.asm.bind(bs_ret);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 15h SdIntrCallback sceSdSetTransCallback($a0 = core, $a1 = cb)
    b.asm.bind(lbl_set_trans_cb);
    b.la_reloc(reg::T0, lbl_sd_data);
    b.asm.andi(reg::T1, reg::A0, 1);
    b.asm.sll(reg::T1, reg::T1, 2);
    b.asm.addu(reg::T0, reg::T0, reg::T1);
    b.asm.lw(reg::V0, reg::T0, 0);
    b.asm.sw(reg::A1, reg::T0, 0); // fills load-delay slot
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 16h SdIntrCallback sceSdSetIRQCallback($a0 = cb)
    b.asm.bind(lbl_set_irq_cb);
    b.la_reloc(reg::T0, lbl_sd_data);
    b.asm.lw(reg::V0, reg::T0, 8);
    b.asm.sw(reg::A0, reg::T0, 8); // fills load-delay slot
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 17h/19h/1Fh/20h/21h: effect config/clear stubs returning 0 (`sceSdEffectAttr` not known).
    b.asm.bind(lbl_ret_zero);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 18h void sceSdGetEffectAttr($a0 = core, $a1 = attr): no-op (`sceSdEffectAttr` not known).
    b.asm.bind(lbl_ret_void);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Ah sceSdTransIntrHandler sceSdSetTransIntrHandler($a0 = chan, $a1 = func, $a2 = arg)
    b.asm.bind(lbl_set_trans_intr);
    b.la_reloc(reg::T0, lbl_sd_data);
    b.asm.andi(reg::T1, reg::A0, 1);
    b.asm.sll(reg::T1, reg::T1, 2);
    b.asm.addu(reg::T0, reg::T0, reg::T1);
    b.asm.lw(reg::V0, reg::T0, 12); // old sd_trans_intr_fn[chan & 1]
    b.asm.sw(reg::A1, reg::T0, 12); // fills load-delay slot
    b.asm.sw(reg::A2, reg::T0, 20); // sd_trans_intr_arg[chan & 1]
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Bh sceSdSpu2IntrHandler sceSdSetSpu2IntrHandler($a0 = func, $a1 = arg)
    b.asm.bind(lbl_set_spu2_intr);
    b.la_reloc(reg::T0, lbl_sd_data);
    b.asm.lw(reg::V0, reg::T0, 28); // old sd_spu2_intr_fn
    b.asm.sw(reg::A0, reg::T0, 28); // fills load-delay slot
    b.asm.sw(reg::A1, reg::T0, 32); // sd_spu2_intr_arg
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Ch void* sceSdGetTransIntrHandlerArgument($a0 = chan)
    b.asm.bind(lbl_get_trans_arg);
    b.la_reloc(reg::T0, lbl_sd_data);
    b.asm.andi(reg::T1, reg::A0, 1);
    b.asm.sll(reg::T1, reg::T1, 2);
    b.asm.addu(reg::T0, reg::T0, reg::T1);
    b.asm.lw(reg::V0, reg::T0, 20);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Dh void* sceSdGetSpu2IntrHandlerArgument()
    b.asm.bind(lbl_get_spu2_arg);
    b.la_reloc(reg::T0, lbl_sd_data);
    b.asm.lw(reg::V0, reg::T0, 32);
    b.asm.nop();
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 1Eh int sceSdStopTrans($a0 = chan): halts DMA ch 4/7, clears ADMA_CTRL and block active flag.
    b.asm.bind(lbl_stop_trans);
    b.asm.andi(reg::T0, reg::A0, 1);
    b.asm.sll(reg::T4, reg::T0, 10);
    b.asm.li32(reg::T6, IOP_SPU2_BASE + 0x1B0);
    b.asm.addu(reg::T6, reg::T6, reg::T4);
    b.asm.sh(reg::ZERO, reg::T6, 0); // ADMA_CTRL = 0
    let st_core1 = b.asm.new_label();
    let st_clear = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, st_core1);
    b.asm.nop();
    b.asm.li32(reg::T5, IOP_DMA_LO_BASE + 0x40);
    b.asm.beq(reg::ZERO, reg::ZERO, st_clear);
    b.asm.nop();
    b.asm.bind(st_core1);
    b.asm.li32(reg::T5, IOP_DMA_HI_BASE);
    b.asm.bind(st_clear);
    b.asm.lw(reg::T1, reg::T5, 0x8);
    b.asm.li32(reg::T2, !0x0100_0000u32); // fills load-delay slot
    b.asm.and(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T5, 0x8);
    b.la_reloc(reg::T3, lbl_sd_data);
    b.asm.sll(reg::T0, reg::T0, 2);
    b.asm.addu(reg::T3, reg::T3, reg::T0);
    b.asm.sw(reg::ZERO, reg::T3, 36);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // IOP IRQ 3 (DMA) completion handler for SPU2 Core 0 (ch 4, DICR bit 28)
    // and Core 1 (ch 7, DICR2 bit 24): re-arms AutoDMA loop buffers and invokes
    // registered `sceSdSetTransIntrHandler` / `sceSdSetTransCallback` handlers.
    // Reserves `0($sp)..15($sp)` as the MIPS O32 callee argument home area.
    b.asm.bind(lbl_dma_irq);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 16);
    b.asm.sw(reg::S1, reg::SP, 20);
    b.asm.sw(reg::RA, reg::SP, 24);
    b.la_reloc(reg::S0, lbl_sd_data);

    // Check Core 0 (ch 4: DICR bit 28).
    let dma_chk_c1 = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_DMA_DICR);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 1 << 28); // fills load-delay slot
    b.asm.and(reg::T3, reg::T1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, dma_chk_c1);
    b.asm.nop();
    // W1C bit 28 while preserving low 24 bits (masks & master enable).
    b.asm.li32(reg::T3, 0x00FF_FFFF);
    b.asm.and(reg::T1, reg::T1, reg::T3);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    // If Core 0 block transfer is active, re-arm loop or finish.
    let c0_call_cb = b.asm.new_label();
    let c0_stop_blk = b.asm.new_label();
    b.asm.lw(reg::T4, reg::S0, 36); // sd_block_active[0]
    b.asm.lw(reg::T5, reg::S0, 60); // sd_block_mode[0]
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, c0_call_cb);
    b.asm.nop();
    b.asm.andi(reg::T5, reg::T5, 0x10); // SD_TRANS_LOOP
    b.asm.beq(reg::T5, reg::ZERO, c0_stop_blk);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::S0, 68); // half_idx ^= 1
    b.asm.lw(reg::T7, reg::S0, 44); // buf
    b.asm.lw(reg::T8, reg::S0, 52); // half_size
    b.asm.xori(reg::T6, reg::T6, 1);
    b.asm.sw(reg::T6, reg::S0, 68);
    let c0_h0 = b.asm.new_label();
    b.asm.beq(reg::T6, reg::ZERO, c0_h0);
    b.asm.nop();
    b.asm.addu(reg::T7, reg::T7, reg::T8);
    b.asm.bind(c0_h0);
    b.asm.li32(reg::T0, IOP_DMA_LO_BASE + 0x40);
    b.asm.sw(reg::T7, reg::T0, 0x0); // MADR
    b.asm.srl(reg::T9, reg::T8, 6);
    let c0_bok = b.asm.new_label();
    b.asm.bne(reg::T9, reg::ZERO, c0_bok);
    b.asm.nop();
    b.asm.addiu(reg::T9, reg::ZERO, 1);
    b.asm.bind(c0_bok);
    b.asm.sll(reg::T9, reg::T9, 16);
    b.asm.ori(reg::T9, reg::T9, 16);
    b.asm.sw(reg::T9, reg::T0, 0x4); // BCR
    b.asm.li32(reg::T9, 0x0100_0201);
    b.asm.sw(reg::T9, reg::T0, 0x8); // CHCR
    b.asm.beq(reg::ZERO, reg::ZERO, c0_call_cb);
    b.asm.nop();
    b.asm.bind(c0_stop_blk);
    b.asm.sw(reg::ZERO, reg::S0, 36);
    b.asm.li32(reg::T0, IOP_SPU2_BASE + 0x1B0);
    b.asm.sh(reg::ZERO, reg::T0, 0);
    // Invoke trans_intr_fn[0](0, arg) or trans_cb[0](0, 0).
    b.asm.bind(c0_call_cb);
    let c0_try_old = b.asm.new_label();
    b.asm.lw(reg::T4, reg::S0, 12); // trans_intr_fn[0]
    b.asm.lw(reg::A1, reg::S0, 20); // trans_intr_arg[0]
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, c0_try_old);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, dma_chk_c1);
    b.asm.nop();
    b.asm.bind(c0_try_old);
    b.asm.lw(reg::T4, reg::S0, 0); // trans_cb[0]
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, dma_chk_c1);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();

    // Check Core 1 (ch 7: DICR2 bit 24).
    b.asm.bind(dma_chk_c1);
    let dma_irq_done = b.asm.new_label();
    b.asm.li32(reg::T0, IOP_DMA_DICR2);
    b.asm.lw(reg::T1, reg::T0, 0);
    b.asm.li32(reg::T2, 1 << 24); // fills load-delay slot
    b.asm.and(reg::T3, reg::T1, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, dma_irq_done);
    b.asm.nop();
    b.asm.li32(reg::T3, 0x00FF_FFFF);
    b.asm.and(reg::T1, reg::T1, reg::T3);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sw(reg::T1, reg::T0, 0);
    let c1_call_cb = b.asm.new_label();
    let c1_stop_blk = b.asm.new_label();
    b.asm.lw(reg::T4, reg::S0, 40); // sd_block_active[1]
    b.asm.lw(reg::T5, reg::S0, 64); // sd_block_mode[1]
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, c1_call_cb);
    b.asm.nop();
    b.asm.andi(reg::T5, reg::T5, 0x10);
    b.asm.beq(reg::T5, reg::ZERO, c1_stop_blk);
    b.asm.nop();
    b.asm.lw(reg::T6, reg::S0, 72); // half_idx[1] ^= 1
    b.asm.lw(reg::T7, reg::S0, 48); // buf[1]
    b.asm.lw(reg::T8, reg::S0, 56); // half_size[1]
    b.asm.xori(reg::T6, reg::T6, 1);
    b.asm.sw(reg::T6, reg::S0, 72);
    let c1_h0 = b.asm.new_label();
    b.asm.beq(reg::T6, reg::ZERO, c1_h0);
    b.asm.nop();
    b.asm.addu(reg::T7, reg::T7, reg::T8);
    b.asm.bind(c1_h0);
    b.asm.li32(reg::T0, IOP_DMA_HI_BASE);
    b.asm.sw(reg::T7, reg::T0, 0x0); // MADR
    b.asm.srl(reg::T9, reg::T8, 6);
    let c1_bok = b.asm.new_label();
    b.asm.bne(reg::T9, reg::ZERO, c1_bok);
    b.asm.nop();
    b.asm.addiu(reg::T9, reg::ZERO, 1);
    b.asm.bind(c1_bok);
    b.asm.sll(reg::T9, reg::T9, 16);
    b.asm.ori(reg::T9, reg::T9, 16);
    b.asm.sw(reg::T9, reg::T0, 0x4); // BCR
    b.asm.li32(reg::T9, 0x0100_0201);
    b.asm.sw(reg::T9, reg::T0, 0x8); // CHCR
    b.asm.beq(reg::ZERO, reg::ZERO, c1_call_cb);
    b.asm.nop();
    b.asm.bind(c1_stop_blk);
    b.asm.sw(reg::ZERO, reg::S0, 40);
    b.asm.li32(reg::T0, IOP_SPU2_BASE + 0x5B0);
    b.asm.sh(reg::ZERO, reg::T0, 0);
    b.asm.bind(c1_call_cb);
    let c1_try_old = b.asm.new_label();
    b.asm.lw(reg::T4, reg::S0, 16); // trans_intr_fn[1]
    b.asm.lw(reg::A1, reg::S0, 24); // trans_intr_arg[1]
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, c1_try_old);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 1);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, dma_irq_done);
    b.asm.nop();
    b.asm.bind(c1_try_old);
    b.asm.lw(reg::T4, reg::S0, 4); // trans_cb[1]
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, dma_irq_done);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 1);
    b.asm.mov(reg::A1, reg::ZERO);
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();

    b.asm.bind(dma_irq_done);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.lw(reg::S0, reg::SP, 16);
    b.asm.lw(reg::S1, reg::SP, 20);
    b.asm.lw(reg::RA, reg::SP, 24);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // IOP IRQ 9 (SPU2 IRQA) handler.
    // Reserves `0($sp)..15($sp)` as the MIPS O32 callee argument home area.
    b.asm.bind(lbl_spu2_irq);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::RA, reg::SP, 16);
    // Build core bitmask (`bit 0` = Core 0, `bit 1` = Core 1) from each core's
    // `ATTR` IRQ-enable bit (`0x0040`), falling back to `1` if neither is set.
    b.asm.li32(reg::T1, IOP_SPU2_BASE);
    b.asm.lhu(reg::T2, reg::T1, 0x19A); // Core 0 ATTR
    b.asm.lhu(reg::T3, reg::T1, 0x59A); // Core 1 ATTR
    b.asm.nop();
    b.asm.srl(reg::T2, reg::T2, 6);
    b.asm.andi(reg::T2, reg::T2, 1);
    b.asm.srl(reg::T3, reg::T3, 5);
    b.asm.andi(reg::T3, reg::T3, 2);
    b.asm.or(reg::A0, reg::T2, reg::T3);
    let spu_mask_ok = b.asm.new_label();
    b.asm.bne(reg::A0, reg::ZERO, spu_mask_ok);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::ZERO, 1);
    b.asm.bind(spu_mask_ok);
    b.la_reloc(reg::T0, lbl_sd_data);
    let spu_try_old = b.asm.new_label();
    let spu_done = b.asm.new_label();
    b.asm.lw(reg::T4, reg::T0, 28); // spu2_intr_fn
    b.asm.lw(reg::A1, reg::T0, 32); // spu2_intr_arg
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, spu_try_old);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, spu_done);
    b.asm.nop();
    b.asm.bind(spu_try_old);
    b.asm.lw(reg::T4, reg::T0, 8); // sd_irq_cb
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, spu_done);
    b.asm.nop();
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    b.asm.bind(spu_done);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `rom0:SDRDRV` relocatable ELF32 IRX (`sceSdRemote` SIF RPC server
/// `80000701h` bridging EE sound-remote calls to `LIBSD`).
///
/// Forwards `0x8000..=0x8100` (`rSdInit` through `rSdBlockTransStatus`, step
/// `0x10`, mapping 1-to-1 to `LIBSD` exports `04h..=14h`) and `0x81A0`
/// (`rSdStopTrans` -> `LIBSD` `1Eh`), passing up to five arguments
/// (`buf+4..+20`, 5th argument at `16($sp)`) and writing the return value to
/// `buf+0`.
#[must_use]
pub fn build_sdrdrv_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_rpc = b.asm.new_label();
    let lbl_sdr_exp05 = b.asm.new_label();

    let exports = sparse_exports(&[(0x00, lbl_start), (0x05, lbl_sdr_exp05)]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_SDRDRV, 0x0101, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];
    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04]);
    let imp_alloc = sm_stubs[0];
    let sc_stubs = b.emit_import_table(EXPORT_NAME_SIFCMD, 0x0101, &[0x11]);
    let imp_reg_rpc = sc_stubs[0];
    let sd_stubs = b.emit_import_table(
        EXPORT_NAME_LIBSD,
        0x0101,
        &[
            0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11,
            0x12, 0x13, 0x14, 0x1E,
        ],
    );

    // Module-private user command table (4 slots x 12 bytes: `{ cmd, func, arg }`,
    // registered via `"sdrdrv"` export `05h`).
    let lbl_sdr_data = b.asm.here();
    for _ in 0..12 {
        b.asm.emit(0);
    }

    // 00h _start: register `"sdrdrv"` v0101 export table, allocate 512 B
    // (SifRpcServerData + 384 B buffer), and register SIF RPC server 80000701h.
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::RA, reg::SP, 28);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.addiu(reg::A1, reg::ZERO, 512);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    let done = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, done);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::V0);
    b.asm.li32(reg::A1, SID_SDRDRV);
    b.la_reloc(reg::A2, lbl_rpc);
    b.asm.addiu(reg::A3, reg::V0, 128);
    b.asm.sw(reg::ZERO, reg::SP, 16);
    b.asm.sw(reg::ZERO, reg::SP, 20);
    b.asm.sw(reg::ZERO, reg::SP, 24);
    b.jal_reloc(imp_reg_rpc);
    b.asm.nop();

    b.asm.bind(done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 28);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 05h: `"sdrdrv"` v0101 user command handler registration (observed on
    // Persona 4 passing `(cmd=0x90f0, func=0x38130, arg=0x2c)` followed by
    // `80000701h` RPC calls with `fno=0x90f0`). Stores up to 4 `{ cmd, func, arg }`
    // entries; exact semantics of `$a2` and return convention remain not known.
    b.asm.bind(lbl_sdr_exp05);
    b.la_reloc(reg::T0, lbl_sdr_data);
    b.asm.addiu(reg::T1, reg::T0, 48);
    let exp05_loop = b.asm.here();
    let exp05_store = b.asm.new_label();
    let exp05_full = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, exp05_full);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T0, 0);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, exp05_store);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::A0, exp05_store);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 12);
    b.asm.beq(reg::ZERO, reg::ZERO, exp05_loop);
    b.asm.nop();
    b.asm.bind(exp05_store);
    b.asm.sw(reg::A0, reg::T0, 0);
    b.asm.sw(reg::A1, reg::T0, 4);
    b.asm.sw(reg::A2, reg::T0, 8);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(exp05_full);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // 80000701h sceSdRemote RPC: dispatches `cmd = buf[0]` (or `$a0` if `buf[0]`
    // is not `0x8xxx`) to the corresponding `LIBSD` export with arguments from
    // `buf[4..=20]` and stores the return value in `buf[0]`, or dispatches
    // registered `"sdrdrv"` `05h` user command callbacks.
    // Stack frame (64 B): `0..15` O32 arg home, `16($sp)` 5th arg, `24($sp)` `$s0`,
    // `28($sp)` `$s1`, `32($sp)` `$s2`, `36($sp)` `$ra`.
    b.asm.bind(lbl_rpc);
    b.asm.addiu(reg::SP, reg::SP, -64);
    b.asm.sw(reg::S0, reg::SP, 24);
    b.asm.sw(reg::S1, reg::SP, 28);
    b.asm.sw(reg::S2, reg::SP, 32);
    b.asm.sw(reg::RA, reg::SP, 36);
    b.asm.mov(reg::S0, reg::A1); // buf
    b.asm.mov(reg::S1, reg::A2); // size
    b.asm.mov(reg::S2, reg::A0); // fno

    // Select command ID from `buf[0]` (masked to 16 bits), falling back to `$a0` (`fno`).
    b.asm.lw(reg::T0, reg::S0, 0);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T0, 0xFFFF);
    b.asm.andi(reg::T1, reg::T0, 0xF000);
    b.asm.li32(reg::T2, 0x8000);
    let cmd_ready = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, cmd_ready);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S2, 0xFFFF);
    b.asm.bind(cmd_ready);

    // Preload all 5 arguments from `buf+4..+20`.
    b.asm.lw(reg::A0, reg::S0, 4);
    b.asm.lw(reg::A1, reg::S0, 8);
    b.asm.lw(reg::A2, reg::S0, 12);
    b.asm.lw(reg::A3, reg::S0, 16);
    b.asm.lw(reg::T3, reg::S0, 20);
    b.asm.nop();
    b.asm.sw(reg::T3, reg::SP, 16);

    let store_ret = b.asm.new_label();
    let rpc_done = b.asm.new_label();
    let cmds: [(u32, crate::mips::Label); 18] = [
        (0x8000, sd_stubs[0]),  // rSdInit (04h)
        (0x8010, sd_stubs[1]),  // rSdSetParam (05h)
        (0x8020, sd_stubs[2]),  // rSdGetParam (06h)
        (0x8030, sd_stubs[3]),  // rSdSetSwitch (07h)
        (0x8040, sd_stubs[4]),  // rSdGetSwitch (08h)
        (0x8050, sd_stubs[5]),  // rSdSetAddr (09h)
        (0x8060, sd_stubs[6]),  // rSdGetAddr (0Ah)
        (0x8070, sd_stubs[7]),  // rSdSetCoreAttr (0Bh)
        (0x8080, sd_stubs[8]),  // rSdGetCoreAttr (0Ch)
        (0x8090, sd_stubs[9]),  // rSdNote2Pitch (0Dh)
        (0x80A0, sd_stubs[10]), // rSdPitch2Note (0Eh)
        (0x80B0, sd_stubs[11]), // rSdProcBatch (0Fh)
        (0x80C0, sd_stubs[12]), // rSdProcBatchEx (10h)
        (0x80D0, sd_stubs[13]), // rSdVoiceTrans (11h)
        (0x80E0, sd_stubs[14]), // rSdBlockTrans (12h)
        (0x80F0, sd_stubs[15]), // rSdVoiceTransStatus (13h)
        (0x8100, sd_stubs[16]), // rSdBlockTransStatus (14h)
        (0x81A0, sd_stubs[17]), // rSdStopTrans (1Eh)
    ];
    for (cmd_id, stub_lbl) in cmds {
        let next = b.asm.new_label();
        b.asm.li32(reg::T1, cmd_id);
        b.asm.bne(reg::T0, reg::T1, next);
        b.asm.nop();
        b.jal_reloc(stub_lbl);
        b.asm.nop();
        b.asm.beq(reg::ZERO, reg::ZERO, store_ret);
        b.asm.nop();
        b.asm.bind(next);
    }

    // Check user command table populated by `"sdrdrv"` export `05h`.
    b.la_reloc(reg::T1, lbl_sdr_data);
    b.asm.addiu(reg::T2, reg::T1, 48);
    let usr_loop = b.asm.here();
    let usr_next = b.asm.new_label();
    let usr_unhandled = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, usr_unhandled);
    b.asm.nop();
    b.asm.lw(reg::T3, reg::T1, 0); // cmd
    b.asm.lw(reg::T4, reg::T1, 4); // func
    b.asm.nop();
    b.asm.bne(reg::T3, reg::T0, usr_next);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, usr_next);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S2); // fno
    b.asm.mov(reg::A1, reg::S0); // buf
    b.asm.mov(reg::A2, reg::S1); // size
    b.asm.jalr(reg::RA, reg::T4);
    b.asm.nop();
    // If the user callback returned `buf` (SifRpcFunc convention), preserve
    // `buf[0]`; otherwise store its scalar return value into `buf[0]`.
    b.asm.beq(reg::V0, reg::S0, rpc_done);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, store_ret);
    b.asm.nop();
    b.asm.bind(usr_next);
    b.asm.addiu(reg::T1, reg::T1, 12);
    b.asm.beq(reg::ZERO, reg::ZERO, usr_loop);
    b.asm.nop();

    // Unhandled command (e.g. callbacks / effects): return 0.
    b.asm.bind(usr_unhandled);
    b.asm.mov(reg::V0, reg::ZERO);

    b.asm.bind(store_ret);
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.bind(rpc_done);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 24);
    b.asm.lw(reg::S1, reg::SP, 28);
    b.asm.lw(reg::S2, reg::SP, 32);
    b.asm.lw(reg::RA, reg::SP, 36);
    b.asm.addiu(reg::SP, reg::SP, 64);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iop_state::IOP_RAM_SIZE;
    use crate::irx::{EXPORT_MAGIC, IMPORT_MAGIC, LoadCoreLinker, relocate_irx_elf};

    fn rd32(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn find_magic(buf: &[u8], base: u32, magic: u32) -> Vec<u32> {
        (0..buf.len().saturating_sub(20))
            .step_by(4)
            .filter(|&off| rd32(buf, off) == magic)
            .map(|off| base + off as u32)
            .collect()
    }

    #[test]
    fn libsd_relocates_exports_v0105_and_all_documented_slots() {
        let elf = build_libsd_irx();
        let rel = relocate_irx_elf(&elf, 0x0001_0000).expect("LIBSD relocates");
        let exps = find_magic(&rel.image, rel.load_base, EXPORT_MAGIC);
        assert_eq!(exps.len(), 1);
        let exp_off = (exps[0] - rel.load_base) as usize;
        assert_eq!(rd32(&rel.image, exp_off + 8) & 0xFFFF, 0x0105);
        assert_eq!(&rel.image[exp_off + 12..exp_off + 20], b"libsd\0\0\0");

        let unimpl_slot = rd32(&rel.image, exp_off + 20 + 4);
        assert_ne!(unimpl_slot, 0);
        assert_eq!(rd32(&rel.image, exp_off + 20 + 3 * 4), unimpl_slot);
        for idx in [0x00, 0x02].into_iter().chain(0x04..=0x21) {
            let addr = rd32(&rel.image, exp_off + 20 + idx * 4);
            assert_ne!(addr, 0, "libsd export 0x{idx:02X} is zero");
            assert_ne!(addr, unimpl_slot, "libsd export 0x{idx:02X} hit unimpl stub");
            assert!(addr >= rel.load_base && addr < rel.load_base + rel.image.len() as u32);
        }
        assert_eq!(rd32(&rel.image, exp_off + 20 + 0x22 * 4), 0);
    }

    #[test]
    fn cdvdman_and_cdvdfsv_relocate_and_link_all_cdvdman_imports() {
        let mut ram = vec![0u8; IOP_RAM_SIZE as usize];
        let cdvdman = relocate_irx_elf(&build_cdvdman_irx(), 0x0001_0000).expect("CDVDMAN");
        let cdvdfsv = relocate_irx_elf(&build_cdvdfsv_irx(), 0x0002_0000).expect("CDVDFSV");
        ram[0x0001_0000..0x0001_0000 + cdvdman.image.len()].copy_from_slice(&cdvdman.image);
        ram[0x0002_0000..0x0002_0000 + cdvdfsv.image.len()].copy_from_slice(&cdvdfsv.image);

        let cd_exps = find_magic(&cdvdman.image, cdvdman.load_base, EXPORT_MAGIC);
        assert_eq!(cd_exps.len(), 1);
        let mut linker = LoadCoreLinker::default();
        assert!(linker.register_export(&mut ram, cd_exps[0]));

        let fsv_imps = find_magic(&cdvdfsv.image, cdvdfsv.load_base, IMPORT_MAGIC);
        let mut patched = 0usize;
        for imp in fsv_imps {
            patched += linker.link_import(&mut ram, imp);
        }
        assert_eq!(patched, 11, "CDVDFSV must link all 11 CDVDMAN imports");

        // Verify provisional CDVDMAN export 0x72 is populated.
        let cd_off = (cd_exps[0] - cdvdman.load_base) as usize;
        assert_ne!(rd32(&cdvdman.image, cd_off + 20 + 0x72 * 4), 0);
    }

    #[test]
    fn sdrdrv_relocates_and_links_all_18_libsd_imports() {
        let mut ram = vec![0u8; IOP_RAM_SIZE as usize];
        let libsd = relocate_irx_elf(&build_libsd_irx(), 0x0001_0000).expect("LIBSD");
        let sdrdrv = relocate_irx_elf(&build_sdrdrv_irx(), 0x0002_0000).expect("SDRDRV");
        ram[0x0001_0000..0x0001_0000 + libsd.image.len()].copy_from_slice(&libsd.image);
        ram[0x0002_0000..0x0002_0000 + sdrdrv.image.len()].copy_from_slice(&sdrdrv.image);

        let sd_exps = find_magic(&libsd.image, libsd.load_base, EXPORT_MAGIC);
        assert_eq!(sd_exps.len(), 1);
        let mut linker = LoadCoreLinker::default();
        assert!(linker.register_export(&mut ram, sd_exps[0]));

        let sdr_imps = find_magic(&sdrdrv.image, sdrdrv.load_base, IMPORT_MAGIC);
        let mut patched = 0usize;
        for imp in sdr_imps {
            patched += linker.link_import(&mut ram, imp);
        }
        assert_eq!(patched, 18, "SDRDRV must link all 18 LIBSD imports (04h..=14h, 1Eh)");
    }

    #[test]
    fn sio2man_relocates_exports_v0207_and_links_all_observed_versions() {
        let mut ram = vec![0u8; IOP_RAM_SIZE as usize];
        let sio2 = relocate_irx_elf(&build_sio2man_irx(), 0x0001_0000).expect("SIO2MAN");
        ram[0x0001_0000..0x0001_0000 + sio2.image.len()].copy_from_slice(&sio2.image);

        let exps = find_magic(&sio2.image, sio2.load_base, EXPORT_MAGIC);
        assert_eq!(exps.len(), 1);
        let exp_off = (exps[0] - sio2.load_base) as usize;
        assert_eq!(rd32(&sio2.image, exp_off + 8) & 0xFFFF, 0x0207);
        assert_eq!(&sio2.image[exp_off + 12..exp_off + 20], b"sio2man\0");

        let unimpl_slot = rd32(&sio2.image, exp_off + 20 + 4);
        assert_ne!(unimpl_slot, 0);
        let required: Vec<usize> =
            [0x00, 0x02].into_iter().chain(0x04..=0x1A).chain(0x30..=0x3F).chain([0x43]).collect();
        for idx in required {
            let addr = rd32(&sio2.image, exp_off + 20 + idx * 4);
            assert_ne!(addr, 0, "sio2man export 0x{idx:02X} is zero");
            assert_ne!(addr, unimpl_slot, "sio2man export 0x{idx:02X} hit unimpl stub");
            assert!(addr >= sio2.load_base && addr < sio2.load_base + sio2.image.len() as u32);
        }
        assert_eq!(rd32(&sio2.image, exp_off + 20 + 0x44 * 4), 0);

        // Verify import tables requesting v0101, v0203, v0204, and v0207 all link cleanly.
        let mut linker = LoadCoreLinker::default();
        assert!(linker.register_export(&mut ram, exps[0]));
        for (ver, indices) in [
            (0x0101u16, &[0x19u16][..]),
            (0x0203, &[0x30, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x3D, 0x3E]),
            (0x0204, &[0x33, 0x3D, 0x3E, 0x3F]),
            (0x0207, &[0x33, 0x3E, 0x3F, 0x43]),
        ] {
            let mut client = IrxBuilder::new();
            let lbl = client.asm.new_label();
            let _ = client.emit_import_table(EXPORT_NAME_SIO2MAN, ver, indices);
            client.asm.bind(lbl);
            client.asm.jr(reg::RA);
            client.asm.nop();
            let rel = relocate_irx_elf(&client.finish_elf(lbl), 0x0002_0000).expect("client");
            ram[0x0002_0000..0x0002_0000 + rel.image.len()].copy_from_slice(&rel.image);
            let imps = find_magic(&rel.image, rel.load_base, IMPORT_MAGIC);
            assert_eq!(imps.len(), 1);
            assert_eq!(
                linker.link_import(&mut ram, imps[0]),
                indices.len(),
                "sio2man@0x{ver:04X} must link all {} imports",
                indices.len()
            );
        }
    }

    #[test]
    fn sdrdrv_exports_v0101_slot_05_and_links_client_import() {
        let mut ram = vec![0u8; IOP_RAM_SIZE as usize];
        let sdrdrv = relocate_irx_elf(&build_sdrdrv_irx(), 0x0001_0000).expect("SDRDRV");
        ram[0x0001_0000..0x0001_0000 + sdrdrv.image.len()].copy_from_slice(&sdrdrv.image);

        let exps = find_magic(&sdrdrv.image, sdrdrv.load_base, EXPORT_MAGIC);
        assert_eq!(exps.len(), 1);
        let exp_off = (exps[0] - sdrdrv.load_base) as usize;
        assert_eq!(rd32(&sdrdrv.image, exp_off + 8) & 0xFFFF, 0x0101);
        assert_eq!(&sdrdrv.image[exp_off + 12..exp_off + 20], b"sdrdrv\0\0");
        let unimpl_slot = rd32(&sdrdrv.image, exp_off + 20 + 4);
        let slot05 = rd32(&sdrdrv.image, exp_off + 20 + 5 * 4);
        assert_ne!(slot05, 0);
        assert_ne!(slot05, unimpl_slot);
        assert_eq!(rd32(&sdrdrv.image, exp_off + 20 + 6 * 4), 0);

        let mut linker = LoadCoreLinker::default();
        assert!(linker.register_export(&mut ram, exps[0]));
        let mut client = IrxBuilder::new();
        let lbl = client.asm.new_label();
        let _ = client.emit_import_table(EXPORT_NAME_SDRDRV, 0x0101, &[0x05]);
        client.asm.bind(lbl);
        client.asm.jr(reg::RA);
        client.asm.nop();
        let rel = relocate_irx_elf(&client.finish_elf(lbl), 0x0002_0000).expect("client");
        ram[0x0002_0000..0x0002_0000 + rel.image.len()].copy_from_slice(&rel.image);
        let imps = find_magic(&rel.image, rel.load_base, IMPORT_MAGIC);
        assert_eq!(linker.link_import(&mut ram, imps[0]), 1);
    }

    #[test]
    fn padman_returns_mod_version_0x0400_for_cmd12_and_does_not_overwrite_cdvd_read_buf() {
        let padman = relocate_irx_elf(&build_padman_irx(), 0x0001_0000).expect("PADMAN");
        let words: Vec<u32> =
            padman.image.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        // `addiu $t1, $zero, 0x12` followed by `addiu $t0, $zero, 0x0400` and `sw $t0, 12($s0)`.
        let addiu_t1_12 = 0x2409_0012u32;
        let addiu_t0_0400 = 0x2408_0400u32;
        let sw_t0_12_s0 = 0xAE08_000Cu32;
        assert!(words.contains(&addiu_t1_12), "PADMAN must dispatch cmd 0x12 (PadGetModVersion)");
        assert!(
            words.windows(2).any(|w| w == [addiu_t0_0400, sw_t0_12_s0]),
            "PADMAN cmd 0x12 must store 0x0400 in buf[12]"
        );
        // Must NOT write `STATE_CDVD_READ_BUF` (`sw $v0, 0x0CBC($zero)`).
        let sw_v0_cdvd_buf = 0xAC02_0000u32 | (STATE_CDVD_READ_BUF as u16 as u32);
        assert!(
            !words.contains(&sw_v0_cdvd_buf),
            "PADMAN must not allocate or overwrite STATE_CDVD_READ_BUF"
        );
    }

    #[test]
    fn cdvdfsv_registers_0596_and_early_292_byte_searchfile_wire() {
        let cdvdfsv = relocate_irx_elf(&build_cdvdfsv_irx(), 0x0001_0000).expect("CDVDFSV");
        let words: Vec<u32> =
            cdvdfsv.image.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        // `li32 $a1, 0x8000_0596` -> `lui $a1, 0x8000; ori $a1, $a1, 0x0596`.
        let lui_a1_8000 = 0x3C05_8000u32;
        let ori_a1_0596 = 0x34A5_0596u32;
        assert!(
            words.windows(2).any(|w| w == [lui_a1_8000, ori_a1_0596]),
            "CDVDFSV must register SID_CDVDFSV_0596 (0x80000596)"
        );
        // Early-SDK 292-byte SearchFile checks `sltiu $t0, $s1, 292` and loads `ee_dest` at `288($s0)`.
        let sltiu_t0_s1_292 = 0x2E28_0124u32;
        let lw_t1_288_s0 = 0x8E09_0120u32;
        assert!(words.contains(&sltiu_t0_s1_292), "CDVDFSV SearchFile must detect 292-byte wire");
        assert!(
            words.contains(&lw_t1_288_s0),
            "CDVDFSV SearchFile 292-byte wire must read ee_dest from offset +288"
        );
    }

    #[test]
    fn sio2man_33h_guards_early_mtapman_fn_pointer_and_padman_exposes_sdk15_sids() {
        let sio2man = relocate_irx_elf(&build_sio2man_irx(), 0x0001_0000).expect("SIO2MAN");
        let sio_words: Vec<u32> =
            sio2man.image.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        // `addiu $t5, $zero, 0x27BD` prologue guard + `sltiu $t4, $t2, 4097` PIO bound.
        let addiu_t5_27bd = 0x240D_27BDu32;
        let sltiu_t4_t2_4097 = 0x2D4C_1001u32;
        assert!(
            sio_words.contains(&addiu_t5_27bd),
            "SIO2MAN 33h must detect MIPS prologue 0x27BDxxxx from early MTAPMAN"
        );
        assert!(
            sio_words.contains(&sltiu_t4_t2_4097),
            "SIO2MAN 33h must bound PIO size before entering x2_pio_in_loop"
        );

        let padman = relocate_irx_elf(&build_padman_irx(), 0x0001_0000).expect("PADMAN");
        let pad_words: Vec<u32> =
            padman.image.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let lui_a1_8000 = 0x3C05_8000u32;
        let ori_a1_010f = 0x34A5_010Fu32;
        let ori_a1_011f = 0x34A5_011Fu32;
        assert!(
            pad_words.windows(2).any(|w| w == [lui_a1_8000, ori_a1_010f]),
            "PADMAN must register SDK 1.5 SID 0x8000010F"
        );
        assert!(
            pad_words.windows(2).any(|w| w == [lui_a1_8000, ori_a1_011f]),
            "PADMAN must register SDK 1.5 SID 0x8000011F"
        );
        // SDK 1.5 PadPortOpen (`0x80000100`) and PadPortClose (`0x80000101`).
        let lui_t1_8000 = 0x3C09_8000u32;
        let ori_t1_0100 = 0x3529_0100u32;
        let ori_t1_0101 = 0x3529_0101u32;
        assert!(
            pad_words.windows(2).any(|w| w == [lui_t1_8000, ori_t1_0100]),
            "PADMAN must dispatch SDK 1.5 PadPortOpen cmd 0x80000100"
        );
        assert!(
            pad_words.windows(2).any(|w| w == [lui_t1_8000, ori_t1_0101]),
            "PADMAN must dispatch SDK 1.5 PadPortClose cmd 0x80000101"
        );
    }

    #[test]
    fn cdvdfsv_imports_sifcmd_17h_and_clears_cdinit_tail_words() {
        let cdvdfsv = relocate_irx_elf(&build_cdvdfsv_irx(), 0x0001_0000).expect("CDVDFSV");
        let words: Vec<u32> =
            cdvdfsv.image.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        // `sifcmd` import stub `0x17` (`sceSifGetOtherData`): `jr $ra; addiu $zero, $zero, 0x0017`.
        let jr_ra = 0x03E0_0008u32;
        let stub_17 = 0x2400_0017u32;
        assert!(
            words.windows(2).any(|w| w == [jr_ra, stub_17]),
            "CDVDFSV must import sifcmd 17h (sceSifGetOtherData) for unaligned EE staging"
        );
        // `lbl_rpc_init` returns 16-bit non-zero versions at `S0+4`/`S0+8` and `0` at `S0+12`.
        let addiu_t0_0250 = 0x2408_0250u32;
        let sw_t0_s0_4 = 0xAE08_0004u32;
        let sw_t0_s0_8 = 0xAE08_0008u32;
        let sw_zero_s0_12 = 0xAE00_000Cu32;
        assert!(
            words.windows(4).any(|w| w == [addiu_t0_0250, sw_t0_s0_4, sw_t0_s0_8, sw_zero_s0_12]),
            "CDVDFSV 0x80000592 CdInit must return version halfwords at +4/+8 and 0 at +12"
        );
    }
}
