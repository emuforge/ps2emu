//! Full PlayStation 2 8 MB Memory Card Filesystem (`MCMAN`) and SIF RPC server
//! (`MCSERV`, `80000400h`), assembled deterministically into relocatable ELF32
//! MIPS I (R3000A) IRX modules from Rust source (`docs/hw/bios.md`).
//!
//! Drives real `ps2-sio2` flash commands (`11h`, `21h`, `22h`, `23h`, `42h`,
//! `43h`, `81h`, `82h`) via `SIO2MAN` `19h` to format, read, write, list,
//! rename, and delete files and directories on standard Sony 8 MB PS2 memory
//! card images (`512`-byte pages + `16`-byte ECC spare, `2` pages/cluster,
//! `16` pages/erase block, `8192` clusters, `alloc_offset = 41`,
//! `alloc_end = 8135`, indirect FAT at cluster `8`, FAT at clusters `9..=40`,
//! root directory at relative cluster `0` = physical cluster `41`).
//!
//! Every MIPS I load (`lw`, `lh`, `lhu`, `lb`, `lbu`) respects the R3000A
//! load-delay slot so `forge-r3000` executes every routine cleanly.

use crate::iop_kernel::sparse_exports;
use crate::iop_state::{STATE_MC_STATE_PTR, emit_wait_sif0_idle};
use crate::irx::{
    EXPORT_NAME_LOADCORE, EXPORT_NAME_MCMAN, EXPORT_NAME_SIFCMD, EXPORT_NAME_SIFMAN,
    EXPORT_NAME_SIO2MAN, EXPORT_NAME_SYSMEM, IrxBuilder,
};
use crate::mips::reg;
use crate::sif_rpc::SID_MCSERV;

// ---------------------------------------------------------------------------
// Workspace layout (16 KB = 0x4000 bytes allocated via SYSMEM at STATE_MC_STATE_PTR).
// ---------------------------------------------------------------------------

const WORKSPACE_SIZE: i16 = 0x4000;

// Per-port card state: 2 ports x 64 bytes (`0x0000..0x007F`).
const P_DETECTED: i16 = 0x00;
const P_FORMATTED: i16 = 0x04;
const P_SEEN: i16 = 0x08;
const P_FREE_CLUSTERS: i16 = 0x0C;
const P_ALLOC_OFFSET: i16 = 0x10;
const P_ALLOC_END: i16 = 0x14;
const P_ROOT_CLUSTER: i16 = 0x18;
const P_CWD_CLUSTER: i16 = 0x1C;

// Per-port McGetDir continuation state: 2 ports x 64 bytes (`0x0080..0x00FF`).
const OFF_GETDIR_STATE: i16 = 0x0080;
const GD_ACTIVE: i16 = 0x00;
const GD_CUR_CLUST: i16 = 0x04;
const GD_NEXT_IDX: i16 = 0x08;
const GD_TOTAL: i16 = 0x0C;
const GD_PAT: i16 = 0x10; // 48-byte NUL-terminated saved leaf wildcard pattern

// Open file handles: 8 handles x 64 bytes (`0x0100..0x02FF`).
const OFF_HANDLES: i16 = 0x0100;
const MAX_HANDLES: i16 = 8;
const H_IN_USE: i16 = 0x00;
const H_PORT: i16 = 0x04;
const H_SLOT: i16 = 0x08;
const H_FLAGS: i16 = 0x0C;
const H_DIR_PAGE: i16 = 0x10;
const H_FIRST_CLUST: i16 = 0x14;
const H_FILE_SIZE: i16 = 0x18;
const H_POS: i16 = 0x1C;
const H_DIRTY: i16 = 0x20;
const H_PARENT_CLUST: i16 = 0x24;

// SIO2 transfer buffers & staging (`0x0300..0x04FF`).
const OFF_SIO_XFER: i16 = 0x0300;
const OFF_SIO_IN: i16 = 0x0320;
const OFF_SIO_OUT: i16 = 0x03C0;

// Three dedicated 512-byte flash page buffers so dir, FAT, and data I/O never alias.
const OFF_PAGE_A: i16 = 0x0500; // Dir entry / superblock (512 B)
const OFF_PAGE_B: i16 = 0x0700; // FAT page (512 B)
const OFF_PAGE_C: i16 = 0x0900; // File data page (512 B)
const OFF_NAME_SCRATCH: i16 = 0x0F00; // 64 B component name scratch

// Standard PS2 8 MB MCFS constants (`ps2tek`, "SIO2 PS2 Memcard Filesystem").
const MC_ALLOC_OFFSET: i16 = 41;
const MC_ALLOC_END: i16 = 8135;
const MC_FAT_START_PAGE: i16 = 18; // Cluster 9 * 2 pages/cluster
const MC_FAT_PAGE_COUNT: i16 = 64; // 32 clusters * 2 pages/cluster = 8192 FAT entries
const MC_MODE_FILE: u16 = 0x8417; // EXISTS | HIDDEN | FILE | R | W | X
const MC_MODE_DIR: u16 = 0x8427; // EXISTS | HIDDEN | DIR | R | W | X
const MC_FAT_FREE: u32 = 0x7FFF_FFFF;

// Standard PS2 libmc return / error codes.
const MC_RES_CHANGED: i16 = -1;
const MC_RES_NO_FORMAT: i16 = -2;
const MC_RES_FULL: i16 = -3;
const MC_RES_NO_ENTRY: i16 = -4;
const MC_RES_LIMIT_HANDLE: i16 = -7;
const MC_RES_FAIL_IO: i16 = -8;
const MC_RES_NO_CARD: i16 = -10;

/// Builds the `rom0:MCMAN` relocatable ELF32 IRX implementing real Sony 8 MB
/// PS2 Memory Card Filesystem (MCFS) operations over `SIO2MAN` `19h`.
///
/// Exports `"mcman"` v0x0220:
/// - `00h` `_start`
/// - `05h` `McDetectCard(port, slot)` -> `0` detected, `-1` not detected
/// - `06h` `McOpen(port, slot, name, flags)` -> `fd >= 0` or error (flags `0x40` = mkdir)
/// - `07h` `McClose(fd)` -> `0` or error
/// - `08h` `McRead(fd, buf, size)` -> bytes read or error
/// - `09h` `McWrite(fd, buf, size)` -> bytes written or error
/// - `0Ah` `McSeek(fd, offset, origin)` -> new position or error
/// - `0Bh` `McFormat(port, slot)` -> `0` or error
/// - `0Ch` `McGetDir(port, slot, name, flags, maxent, table)` -> count or error
/// - `0Dh` `McDelete(port, slot, name, flags)` -> `0` or error
/// - `0Eh` `McFlush(fd)` -> `0` or error
/// - `0Fh` `McChDir(port, slot, newdir, curdir)` -> `0` or error
/// - `10h` `McSetFileInfo(port, slot, name, info, flags)` -> `0` or error
/// - `11h` `McEraseBlock(port, slot, block)` -> `0` or `-1`
/// - `12h` `McReadPage(port, slot, page, buf)` -> `0` or `-1`
/// - `13h` `McWritePage(port, slot, page, buf)` -> `0` or `-1`
/// - `24h` `McGetInfo(port, slot, out3)` -> `0`/`-1`/`-2`/`-10`
/// - `25h` `McUnformat(port, slot)` -> `0` or error
/// - `26h` `McGetEntSpace(port, slot, path)` -> free slots or error
/// - `27h` `McGetMcType(port, slot)` -> `2` (PS2) or `0`
/// - `28h` `McRename(port, slot, oldname, newname)` -> `0` or error
#[must_use]
pub fn build_mcman_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_detect = b.asm.new_label();
    let lbl_open = b.asm.new_label();
    let lbl_close = b.asm.new_label();
    let lbl_read = b.asm.new_label();
    let lbl_write = b.asm.new_label();
    let lbl_seek = b.asm.new_label();
    let lbl_format = b.asm.new_label();
    let lbl_getdir = b.asm.new_label();
    let lbl_delete = b.asm.new_label();
    let lbl_flush = b.asm.new_label();
    let lbl_chdir = b.asm.new_label();
    let lbl_setinfo = b.asm.new_label();
    let lbl_erase_block = b.asm.new_label();
    let lbl_read_page = b.asm.new_label();
    let lbl_write_page = b.asm.new_label();
    let lbl_get_info = b.asm.new_label();
    let lbl_unformat = b.asm.new_label();
    let lbl_get_ent_space = b.asm.new_label();
    let lbl_get_type = b.asm.new_label();
    let lbl_rename = b.asm.new_label();

    // Internal subroutines.
    let sub_sio_xfer = b.asm.new_label();
    let sub_ensure_card = b.asm.new_label();
    let sub_fat_get = b.asm.new_label();
    let sub_fat_set = b.asm.new_label();
    let sub_fat_alloc = b.asm.new_label();
    let sub_fat_free_chain = b.asm.new_label();
    let sub_cluster_page = b.asm.new_label();
    let sub_dir_find = b.asm.new_label();
    let sub_dir_add_slot = b.asm.new_label();
    let sub_resolve_parent = b.asm.new_label();
    let sub_wildcard_match = b.asm.new_label();
    let sub_zero_buf = b.asm.new_label();

    let exports = sparse_exports(&[
        (0x00, lbl_start),
        (0x05, lbl_detect),
        (0x06, lbl_open),
        (0x07, lbl_close),
        (0x08, lbl_read),
        (0x09, lbl_write),
        (0x0A, lbl_seek),
        (0x0B, lbl_format),
        (0x0C, lbl_getdir),
        (0x0D, lbl_delete),
        (0x0E, lbl_flush),
        (0x0F, lbl_chdir),
        (0x10, lbl_setinfo),
        (0x11, lbl_erase_block),
        (0x12, lbl_read_page),
        (0x13, lbl_write_page),
        (0x24, lbl_get_info),
        (0x25, lbl_unformat),
        (0x26, lbl_get_ent_space),
        (0x27, lbl_get_type),
        (0x28, lbl_rename),
    ]);
    let exp_tbl = b.emit_export_table(EXPORT_NAME_MCMAN, 0x0220, &exports);
    let lc_stubs = b.emit_import_table(EXPORT_NAME_LOADCORE, 0x0101, &[0x06]);
    let imp_reg_lib = lc_stubs[0];
    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04]);
    let imp_alloc = sm_stubs[0];
    let sio_stubs = b.emit_import_table(EXPORT_NAME_SIO2MAN, 0x0101, &[0x19]);
    let imp_sio_xfer = sio_stubs[0];

    // Embedded 36-byte superblock magic + version string ("Sony PS2 Memory Card Format 1.2.0.0\0").
    let lbl_sb_magic = b.asm.here();
    b.asm.emit_bytes_padded(b"Sony PS2 Memory Card Format 1.2.0.0\0");

    // Embedded 256-byte Sony PS2 Hamming ECC column/overall parity table.
    let lbl_ecc_table = b.asm.here();
    let ecc_table: [u8; 256] = std::array::from_fn(|i| {
        let byte = i as u8;
        let p_all = (byte.count_ones() & 1) as u8;
        let p_hi4 = ((byte & 0xF0).count_ones() & 1) as u8;
        let p_cc = ((byte & 0xCC).count_ones() & 1) as u8;
        let p_aa = ((byte & 0xAA).count_ones() & 1) as u8;
        let p_lo4 = ((byte & 0x0F).count_ones() & 1) as u8;
        let p_33 = ((byte & 0x33).count_ones() & 1) as u8;
        let p_55 = ((byte & 0x55).count_ones() & 1) as u8;
        (p_all << 7) | (p_hi4 << 6) | (p_cc << 5) | (p_aa << 4) | (p_lo4 << 2) | (p_33 << 1) | p_55
    });
    b.asm.emit_bytes_padded(&ecc_table);

    // -----------------------------------------------------------------------
    // 00h _start: allocate & zero 16 KB workspace, save pointer, register exports.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.addiu(reg::A1, reg::ZERO, WORKSPACE_SIZE);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::ZERO, STATE_MC_STATE_PTR);
    let start_reg = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, start_reg);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::V0);
    b.asm.addiu(reg::A1, reg::ZERO, WORKSPACE_SIZE);
    b.jal_reloc(sub_zero_buf);
    b.asm.nop();
    b.asm.bind(start_reg);
    b.la_reloc(reg::A0, exp_tbl);
    b.jal_reloc(imp_reg_lib);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_zero_buf($a0 = ptr, $a1 = byte_len multiple of 4)
    // -----------------------------------------------------------------------
    b.asm.bind(sub_zero_buf);
    let zb_done = b.asm.new_label();
    let zb_loop = b.asm.here();
    b.asm.blez(reg::A1, zb_done);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::A0, 0);
    b.asm.addiu(reg::A0, reg::A0, 4);
    b.asm.addiu(reg::A1, reg::A1, -4);
    b.asm.beq(reg::ZERO, reg::ZERO, zb_loop);
    b.asm.nop();
    b.asm.bind(zb_done);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_sio_xfer($a0 = port, $a1 = len): runs SIO2 transfer using
    // workspace OFF_SIO_IN -> OFF_SIO_OUT, returns recv1 in $v0.
    // -----------------------------------------------------------------------
    b.asm.bind(sub_sio_xfer);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.andi(reg::T0, reg::A0, 1); // fills load-delay slot
    b.asm.sw(reg::T0, reg::S0, OFF_SIO_XFER);
    b.asm.sw(reg::A1, reg::S0, OFF_SIO_XFER + 4);
    b.asm.addiu(reg::T1, reg::S0, OFF_SIO_IN);
    b.asm.sw(reg::T1, reg::S0, OFF_SIO_XFER + 8);
    b.asm.addiu(reg::T1, reg::S0, OFF_SIO_OUT);
    b.asm.sw(reg::T1, reg::S0, OFF_SIO_XFER + 12);
    b.asm.sw(reg::ZERO, reg::S0, OFF_SIO_XFER + 16);
    b.asm.addiu(reg::A0, reg::S0, OFF_SIO_XFER);
    b.jal_reloc(imp_sio_xfer);
    b.asm.nop();
    b.asm.lw(reg::V0, reg::S0, OFF_SIO_XFER + 16);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 05h McDetectCard($a0 = port, $a1 = slot): probe `[0x81, 0x11, 0x00, 0x00]`.
    // Returns 0 when connected on slot 0 (RECV1 == 0x1100 && out[2] == 0x2B), else -1.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_detect);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::RA, reg::SP, 4);
    let det_fail = b.asm.new_label();
    b.asm.bne(reg::A1, reg::ZERO, det_fail); // only slot 0 supported
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::A0, 2);
    b.asm.beq(reg::T0, reg::ZERO, det_fail);
    b.asm.nop();
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, 0x81);
    b.asm.sb(reg::T1, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T1, reg::ZERO, 0x11);
    b.asm.sb(reg::T1, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 2);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 3);
    b.asm.addiu(reg::A1, reg::ZERO, 4);
    b.jal_reloc(sub_sio_xfer);
    b.asm.nop();
    b.asm.li32(reg::T0, 0x0000_1100);
    b.asm.bne(reg::V0, reg::T0, det_fail);
    b.asm.nop();
    b.asm.lbu(reg::T1, reg::S0, OFF_SIO_OUT + 2);
    b.asm.addiu(reg::T2, reg::ZERO, 0x2B);
    b.asm.bne(reg::T1, reg::T2, det_fail);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    let det_ret = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, det_ret);
    b.asm.nop();
    b.asm.bind(det_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.bind(det_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::RA, reg::SP, 4);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 27h McGetMcType($a0 = port, $a1 = slot): returns 2 (PS2) if detected, else 0.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_get_type);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    b.jal_reloc(lbl_detect);
    b.asm.nop();
    let gt_none = b.asm.new_label();
    b.asm.bne(reg::V0, reg::ZERO, gt_none);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, 2);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(gt_none);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 11h McEraseBlock($a0 = port, $a1 = slot, $a2 = block):
    // Issues 21h Start Erase (page = block * 16) + 82h Erase Block.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_erase_block);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::RA, reg::SP, 8);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.andi(reg::S1, reg::A0, 1);
    b.asm.sll(reg::T0, reg::A2, 4); // page = block * 16
    b.asm.addiu(reg::T1, reg::ZERO, 0x81);
    b.asm.sb(reg::T1, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T1, reg::ZERO, 0x21);
    b.asm.sb(reg::T1, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 2);
    b.asm.srl(reg::T1, reg::T0, 8);
    b.asm.sb(reg::T1, reg::S0, OFF_SIO_IN + 3);
    b.asm.srl(reg::T1, reg::T0, 16);
    b.asm.sb(reg::T1, reg::S0, OFF_SIO_IN + 4);
    b.asm.srl(reg::T1, reg::T0, 24);
    b.asm.sb(reg::T1, reg::S0, OFF_SIO_IN + 5);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 6);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 7);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 8);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_xfer);
    b.asm.nop();
    let eb_fail = b.asm.new_label();
    b.asm.li32(reg::T0, 0x0000_1100);
    b.asm.bne(reg::V0, reg::T0, eb_fail);
    b.asm.nop();
    // 82h Erase Block (4 bytes).
    b.asm.addiu(reg::T1, reg::ZERO, 0x81);
    b.asm.sb(reg::T1, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T1, reg::ZERO, 0x82);
    b.asm.sb(reg::T1, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 2);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 4);
    b.jal_reloc(sub_sio_xfer);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    let eb_ret = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, eb_ret);
    b.asm.nop();
    b.asm.bind(eb_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.bind(eb_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::RA, reg::SP, 8);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 12h McReadPage($a0 = port, $a1 = slot, $a2 = page, $a3 = buff):
    // 23h Start Read + 4 x 43h Read Data (128 B) + 81h End.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_read_page);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.andi(reg::S1, reg::A0, 1); // port
    b.asm.mov(reg::S2, reg::A3); // dst cursor

    // 23h Start Read (9 bytes).
    b.asm.addiu(reg::T0, reg::ZERO, 0x81);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x23);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::A2, reg::S0, OFF_SIO_IN + 2);
    b.asm.srl(reg::T0, reg::A2, 8);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.srl(reg::T0, reg::A2, 16);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 4);
    b.asm.srl(reg::T0, reg::A2, 24);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 5);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 6);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 7);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 8);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_xfer);
    b.asm.nop();
    let rp_fail = b.asm.new_label();
    b.asm.li32(reg::T0, 0x0000_1100);
    b.asm.bne(reg::V0, reg::T0, rp_fail);
    b.asm.nop();

    // 4 x 128-byte 43h Read Data (134 bytes each; payload begins at OFF_SIO_OUT + 4).
    b.asm.addiu(reg::S3, reg::ZERO, 4);
    let rp_loop = b.asm.here();
    b.asm.addiu(reg::T0, reg::ZERO, 0x81);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x43);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.addiu(reg::T0, reg::ZERO, 128);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 2);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 134);
    b.jal_reloc(sub_sio_xfer);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S0, OFF_SIO_OUT + 4);
    b.asm.addiu(reg::T1, reg::ZERO, 128);
    let rp_cp = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T2, reg::S2, 0);
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.bne(reg::T1, reg::ZERO, rp_cp);
    b.asm.nop();
    b.asm.addiu(reg::S3, reg::S3, -1);
    b.asm.bne(reg::S3, reg::ZERO, rp_loop);
    b.asm.nop();

    // 81h End (4 bytes).
    b.asm.addiu(reg::T0, reg::ZERO, 0x81);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 2);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 4);
    b.jal_reloc(sub_sio_xfer);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    let rp_ret = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, rp_ret);
    b.asm.nop();
    b.asm.bind(rp_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.bind(rp_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 13h McWritePage($a0 = port, $a1 = slot, $a2 = page, $a3 = buff):
    // 22h Start Write + 4 x 42h Write Data (128 B) + 42h Write Data (16 B ECC spare) + 81h End.
    // Stack frame (48 B): SP+0..20 saved $s0..$s4, $ra; SP+24..39 local 16-byte ECC spare.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_write_page);
    b.asm.addiu(reg::SP, reg::SP, -48);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.andi(reg::S1, reg::A0, 1); // port
    b.asm.mov(reg::S2, reg::A3); // src cursor
    b.asm.addiu(reg::S4, reg::SP, 24); // ECC spare write cursor

    // 22h Start Write (9 bytes).
    b.asm.addiu(reg::T0, reg::ZERO, 0x81);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x22);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::A2, reg::S0, OFF_SIO_IN + 2);
    b.asm.srl(reg::T0, reg::A2, 8);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.srl(reg::T0, reg::A2, 16);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 4);
    b.asm.srl(reg::T0, reg::A2, 24);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 5);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 6);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 7);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 8);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 9);
    b.jal_reloc(sub_sio_xfer);
    b.asm.nop();
    let wp_fail = b.asm.new_label();
    b.asm.li32(reg::T0, 0x0000_1100);
    b.asm.bne(reg::V0, reg::T0, wp_fail);
    b.asm.nop();

    // 4 x 128-byte 42h Write Data (134 bytes each), computing 3-byte inverted Hamming ECC per chunk.
    b.asm.addiu(reg::S3, reg::ZERO, 4);
    let wp_loop = b.asm.here();
    b.asm.addiu(reg::T0, reg::ZERO, 0x81);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x42);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.addiu(reg::T0, reg::ZERO, 128);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 2);
    b.asm.addiu(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.addiu(reg::T1, reg::ZERO, 128);
    b.asm.mov(reg::T3, reg::ZERO); // xor checksum
    b.la_reloc(reg::T4, lbl_ecc_table);
    b.asm.mov(reg::T5, reg::ZERO); // cp
    b.asm.mov(reg::T6, reg::ZERO); // lp0
    b.asm.mov(reg::T7, reg::ZERO); // lp1
    b.asm.mov(reg::T8, reg::ZERO); // idx (0..128)
    b.asm.addiu(reg::T9, reg::ZERO, 0xFF); // !idx & 0xFF
    let wp_cp = b.asm.here();
    b.asm.lbu(reg::T2, reg::S2, 0);
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.sb(reg::T2, reg::T0, 0);
    b.asm.xor(reg::T3, reg::T3, reg::T2);
    b.asm.addu(reg::V0, reg::T4, reg::T2);
    b.asm.lbu(reg::V1, reg::V0, 0);
    b.asm.nop();
    b.asm.xor(reg::T5, reg::T5, reg::V1);
    b.asm.andi(reg::A0, reg::V1, 0x80);
    let wp_ecc_even = b.asm.new_label();
    b.asm.beq(reg::A0, reg::ZERO, wp_ecc_even);
    b.asm.nop();
    b.asm.xor(reg::T6, reg::T6, reg::T9);
    b.asm.xor(reg::T7, reg::T7, reg::T8);
    b.asm.bind(wp_ecc_even);
    b.asm.addiu(reg::T8, reg::T8, 1);
    b.asm.addiu(reg::T9, reg::T9, -1);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.bne(reg::T1, reg::ZERO, wp_cp);
    b.asm.nop();
    b.asm.nor(reg::T5, reg::ZERO, reg::T5);
    b.asm.andi(reg::T5, reg::T5, 0x77);
    b.asm.sb(reg::T5, reg::S4, 0);
    b.asm.nor(reg::T6, reg::ZERO, reg::T6);
    b.asm.andi(reg::T6, reg::T6, 0x7F);
    b.asm.sb(reg::T6, reg::S4, 1);
    b.asm.nor(reg::T7, reg::ZERO, reg::T7);
    b.asm.andi(reg::T7, reg::T7, 0x7F);
    b.asm.sb(reg::T7, reg::S4, 2);
    b.asm.addiu(reg::S4, reg::S4, 3);
    b.asm.sb(reg::T3, reg::S0, OFF_SIO_IN + 131);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 132);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 133);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 134);
    b.jal_reloc(sub_sio_xfer);
    b.asm.nop();
    b.asm.addiu(reg::S3, reg::S3, -1);
    b.asm.bne(reg::S3, reg::ZERO, wp_loop);
    b.asm.nop();

    // 16-byte 42h Write Data (22 bytes) for the ECC spare area (12 ECC bytes + 4 x 0xFF).
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.sw(reg::T0, reg::SP, 36);
    b.asm.addiu(reg::T0, reg::ZERO, 0x81);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.addiu(reg::T0, reg::ZERO, 0x42);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.addiu(reg::T0, reg::ZERO, 16);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 2);
    b.asm.addiu(reg::T0, reg::S0, OFF_SIO_IN + 3);
    b.asm.addiu(reg::T4, reg::SP, 24);
    b.asm.addiu(reg::T1, reg::ZERO, 16);
    b.asm.mov(reg::T3, reg::ZERO);
    let wp_spare_cp = b.asm.here();
    b.asm.lbu(reg::T2, reg::T4, 0);
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.sb(reg::T2, reg::T0, 0);
    b.asm.xor(reg::T3, reg::T3, reg::T2);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.bne(reg::T1, reg::ZERO, wp_spare_cp);
    b.asm.nop();
    b.asm.sb(reg::T3, reg::S0, OFF_SIO_IN + 19);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 20);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 21);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 22);
    b.jal_reloc(sub_sio_xfer);
    b.asm.nop();

    // 81h End (4 bytes).
    b.asm.addiu(reg::T0, reg::ZERO, 0x81);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN);
    b.asm.sb(reg::T0, reg::S0, OFF_SIO_IN + 1);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 2);
    b.asm.sb(reg::ZERO, reg::S0, OFF_SIO_IN + 3);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.addiu(reg::A1, reg::ZERO, 4);
    b.jal_reloc(sub_sio_xfer);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    let wp_ret = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, wp_ret);
    b.asm.nop();
    b.asm.bind(wp_fail);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.bind(wp_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 48);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_ensure_card($a0 = port, $a1 = slot) ->
    //   0 if connected & formatted,
    //   MC_RES_NO_FORMAT (-2) if connected & unformatted,
    //   MC_RES_NO_CARD (-10) if disconnected.
    // Updates port state block (`state + port * 64`).
    // -----------------------------------------------------------------------
    b.asm.bind(sub_ensure_card);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.mov(reg::S1, reg::A0); // port
    b.asm.mov(reg::S2, reg::A1); // slot
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.nop();

    // Detect card via SIO2.
    b.jal_reloc(lbl_detect);
    b.asm.nop();
    let ec_nocard = b.asm.new_label();
    b.asm.bne(reg::V0, reg::ZERO, ec_nocard);
    b.asm.nop();

    // Compute port state pointer S3 = S0 + (port & 1) * 64.
    b.asm.andi(reg::T0, reg::S1, 1);
    b.asm.sll(reg::T0, reg::T0, 6);
    b.asm.addu(reg::S3, reg::S0, reg::T0);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S3, P_DETECTED);

    // Read page 0 (superblock) into OFF_PAGE_A.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::ZERO);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.bne(reg::V0, reg::ZERO, ec_nocard);
    b.asm.nop();

    // Verify 28-byte superblock magic "Sony PS2 Memory Card Format ".
    b.asm.addiu(reg::T0, reg::S0, OFF_PAGE_A);
    b.la_reloc(reg::T1, lbl_sb_magic);
    b.asm.addiu(reg::T2, reg::ZERO, 28);
    let ec_unfmt = b.asm.new_label();
    let ec_cmp = b.asm.here();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.lbu(reg::T4, reg::T1, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.bne(reg::T3, reg::T4, ec_unfmt);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, ec_cmp);
    b.asm.nop();

    // Formatted! Read alloc_offset (+52), alloc_end (+56), root_cluster (+60).
    b.asm.lw(reg::T0, reg::S0, OFF_PAGE_A + 52);
    b.asm.lw(reg::T1, reg::S0, OFF_PAGE_A + 56);
    b.asm.lw(reg::T2, reg::S0, OFF_PAGE_A + 60);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S3, P_ALLOC_OFFSET);
    b.asm.sw(reg::T1, reg::S3, P_ALLOC_END);
    b.asm.sw(reg::T2, reg::S3, P_ROOT_CLUSTER);

    // If not already cached as formatted, count free clusters across FAT pages 18..82.
    b.asm.lw(reg::T3, reg::S3, P_FORMATTED);
    b.asm.nop();
    let ec_ok = b.asm.new_label();
    b.asm.bne(reg::T3, reg::ZERO, ec_ok);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S3, P_FORMATTED);
    b.asm.sw(reg::T2, reg::S3, P_CWD_CLUSTER);

    // Scan FAT pages 18..82 counting entries == MC_FAT_FREE (0x7FFF_FFFF) up to alloc_end.
    b.asm.mov(reg::S4, reg::ZERO); // free count
    b.asm.mov(reg::T9, reg::ZERO); // cluster index
    b.asm.addiu(reg::T8, reg::ZERO, MC_FAT_START_PAGE); // page
    let ec_fat_done = b.asm.new_label();
    let ec_fat_page = b.asm.here();
    b.asm.lw(reg::T0, reg::S3, P_ALLOC_END);
    b.asm.nop();
    b.asm.sltu(reg::T1, reg::T9, reg::T0);
    b.asm.beq(reg::T1, reg::ZERO, ec_fat_done);
    b.asm.nop();
    b.asm.sw(reg::T8, reg::SP, 24);
    b.asm.sw(reg::T9, reg::SP, 28);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::T8);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_B);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.lw(reg::T8, reg::SP, 24);
    b.asm.lw(reg::T9, reg::SP, 28);
    b.asm.lw(reg::T5, reg::S3, P_ALLOC_END);
    b.asm.addiu(reg::T0, reg::S0, OFF_PAGE_B);
    b.asm.addiu(reg::T1, reg::ZERO, 128);
    b.asm.li32(reg::T2, MC_FAT_FREE);
    let ec_fat_word = b.asm.here();
    b.asm.sltu(reg::T3, reg::T9, reg::T5);
    b.asm.beq(reg::T3, reg::ZERO, ec_fat_done);
    b.asm.nop();
    b.asm.lw(reg::T4, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    let ec_not_free = b.asm.new_label();
    b.asm.bne(reg::T4, reg::T2, ec_not_free);
    b.asm.nop();
    b.asm.addiu(reg::S4, reg::S4, 1);
    b.asm.bind(ec_not_free);
    b.asm.addiu(reg::T9, reg::T9, 1);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.bne(reg::T1, reg::ZERO, ec_fat_word);
    b.asm.nop();
    b.asm.addiu(reg::T8, reg::T8, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, ec_fat_page);
    b.asm.nop();
    b.asm.bind(ec_fat_done);
    b.asm.sw(reg::S4, reg::S3, P_FREE_CLUSTERS);

    b.asm.bind(ec_ok);
    b.asm.mov(reg::V0, reg::ZERO);
    let ec_ret = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, ec_ret);
    b.asm.nop();

    b.asm.bind(ec_unfmt);
    b.asm.sw(reg::ZERO, reg::S3, P_FORMATTED);
    b.asm.sw(reg::ZERO, reg::S3, P_FREE_CLUSTERS);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_FORMAT);
    b.asm.beq(reg::ZERO, reg::ZERO, ec_ret);
    b.asm.nop();

    b.asm.bind(ec_nocard);
    let ec_nc_ret = b.asm.new_label();
    // Only slot 0 owns the per-port cached state; probing slot >= 1 must not
    // wipe slot 0's P_DETECTED / P_FORMATTED / P_SEEN flags.
    b.asm.bne(reg::S2, reg::ZERO, ec_nc_ret);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::S1, 2);
    b.asm.beq(reg::T0, reg::ZERO, ec_nc_ret);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::S1, 6);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.sw(reg::ZERO, reg::T0, P_DETECTED);
    b.asm.sw(reg::ZERO, reg::T0, P_FORMATTED);
    b.asm.sw(reg::ZERO, reg::T0, P_SEEN);
    b.asm.sw(reg::ZERO, reg::T0, OFF_GETDIR_STATE + GD_ACTIVE);
    b.asm.bind(ec_nc_ret);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_CARD);

    b.asm.bind(ec_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 24h McGetInfo($a0 = port, $a1 = slot, $a2 = out3_ptr) ->
    //   0 (same formatted), -1 (new formatted), -2 (unformatted), -10 (no card).
    // Writes `[type, free_clusters, formatted]` at `out3_ptr` if non-null.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_get_info);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::RA, reg::SP, 12);
    b.asm.mov(reg::S1, reg::A0);
    b.asm.mov(reg::S2, reg::A2);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.nop();

    b.jal_reloc(sub_ensure_card);
    b.asm.nop();
    let gi_nocard = b.asm.new_label();
    let gi_unfmt = b.asm.new_label();
    let gi_ret = b.asm.new_label();
    b.asm.addiu(reg::T0, reg::ZERO, MC_RES_NO_CARD);
    b.asm.beq(reg::V0, reg::T0, gi_nocard);
    b.asm.nop();
    b.asm.andi(reg::T1, reg::S1, 1);
    b.asm.sll(reg::T1, reg::T1, 6);
    b.asm.addu(reg::T1, reg::S0, reg::T1); // port state ptr
    b.asm.addiu(reg::T0, reg::ZERO, MC_RES_NO_FORMAT);
    b.asm.beq(reg::V0, reg::T0, gi_unfmt);
    b.asm.nop();

    // Connected & formatted!
    let gi_no_out1 = b.asm.new_label();
    b.asm.beq(reg::S2, reg::ZERO, gi_no_out1);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 2); // PS2 card
    b.asm.sw(reg::T2, reg::S2, 0);
    b.asm.lw(reg::T2, reg::T1, P_FREE_CLUSTERS);
    b.asm.nop();
    b.asm.sw(reg::T2, reg::S2, 4);
    b.asm.addiu(reg::T2, reg::ZERO, 1); // formatted = 1
    b.asm.sw(reg::T2, reg::S2, 8);
    b.asm.bind(gi_no_out1);
    b.asm.lw(reg::T2, reg::T1, P_SEEN);
    b.asm.addiu(reg::T3, reg::ZERO, 1);
    b.asm.sw(reg::T3, reg::T1, P_SEEN);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T2, reg::ZERO, gi_ret);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_CHANGED); // -1 on first detection
    b.asm.beq(reg::ZERO, reg::ZERO, gi_ret);
    b.asm.nop();

    // Connected & unformatted!
    b.asm.bind(gi_unfmt);
    let gi_no_out2 = b.asm.new_label();
    b.asm.beq(reg::S2, reg::ZERO, gi_no_out2);
    b.asm.nop();
    b.asm.addiu(reg::T2, reg::ZERO, 2); // PS2 card
    b.asm.sw(reg::T2, reg::S2, 0);
    b.asm.sw(reg::ZERO, reg::S2, 4); // free = 0
    b.asm.sw(reg::ZERO, reg::S2, 8); // format = 0
    b.asm.bind(gi_no_out2);
    b.asm.lw(reg::T2, reg::T1, P_SEEN);
    b.asm.addiu(reg::T3, reg::ZERO, 1);
    b.asm.sw(reg::T3, reg::T1, P_SEEN);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bne(reg::T2, reg::ZERO, gi_ret);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_FORMAT);
    b.asm.beq(reg::ZERO, reg::ZERO, gi_ret);
    b.asm.nop();

    // No card.
    b.asm.bind(gi_nocard);
    let gi_no_out3 = b.asm.new_label();
    b.asm.beq(reg::S2, reg::ZERO, gi_no_out3);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S2, 0);
    b.asm.sw(reg::ZERO, reg::S2, 4);
    b.asm.sw(reg::ZERO, reg::S2, 8);
    b.asm.bind(gi_no_out3);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_CARD);

    b.asm.bind(gi_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::RA, reg::SP, 12);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_cluster_page($a0 = port, $a1 = rel_cluster) -> physical page (rel + alloc_offset) * 2
    // -----------------------------------------------------------------------
    b.asm.bind(sub_cluster_page);
    b.asm.lw(reg::T0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.andi(reg::T1, reg::A0, 1);
    b.asm.sll(reg::T1, reg::T1, 6);
    b.asm.addu(reg::T0, reg::T0, reg::T1);
    b.asm.lw(reg::T2, reg::T0, P_ALLOC_OFFSET);
    b.asm.nop();
    b.asm.addu(reg::V0, reg::A1, reg::T2);
    b.asm.sll(reg::V0, reg::V0, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_fat_get($a0 = port, $a1 = slot, $a2 = rel_cluster) -> FAT u32 entry
    // Uses OFF_PAGE_B.
    // -----------------------------------------------------------------------
    b.asm.bind(sub_fat_get);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::RA, reg::SP, 8);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.andi(reg::S1, reg::A2, 127); // word index within page
    b.asm.srl(reg::A2, reg::A2, 7);
    b.asm.addiu(reg::A2, reg::A2, MC_FAT_START_PAGE);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_B);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.sll(reg::S1, reg::S1, 2);
    b.asm.addu(reg::T0, reg::S0, reg::S1);
    b.asm.lw(reg::V0, reg::T0, OFF_PAGE_B);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::RA, reg::SP, 8);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_fat_set($a0 = port, $a1 = slot, $a2 = rel_cluster, $a3 = val)
    // Uses OFF_PAGE_B.
    // -----------------------------------------------------------------------
    b.asm.bind(sub_fat_set);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0); // port
    b.asm.mov(reg::S2, reg::A1); // slot
    b.asm.andi(reg::S3, reg::A2, 127); // word idx
    b.asm.mov(reg::S4, reg::A3); // new val
    b.asm.srl(reg::A2, reg::A2, 7);
    b.asm.addiu(reg::A2, reg::A2, MC_FAT_START_PAGE);
    b.asm.sw(reg::A2, reg::SP, 24); // save page
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_B);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::S3, 2);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.sw(reg::S4, reg::T0, OFF_PAGE_B);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.lw(reg::A2, reg::SP, 24);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_B);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_fat_alloc($a0 = port, $a1 = slot) -> rel_cluster (>= 0) or MC_RES_FULL (-3).
    // Scans FAT pages 18..82 for MC_FAT_FREE, marks it MC_FAT_EOF, decrements free count.
    // -----------------------------------------------------------------------
    b.asm.bind(sub_fat_alloc);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0); // port
    b.asm.mov(reg::S2, reg::A1); // slot
    b.asm.andi(reg::T0, reg::S1, 1);
    b.asm.sll(reg::T0, reg::T0, 6);
    b.asm.addu(reg::S3, reg::S0, reg::T0); // port state ptr
    b.asm.mov(reg::S4, reg::ZERO); // page offset 0..64

    let fa_full = b.asm.new_label();
    let fa_ret = b.asm.new_label();
    let fa_page_loop = b.asm.here();
    b.asm.sltiu(reg::T0, reg::S4, MC_FAT_PAGE_COUNT);
    b.asm.beq(reg::T0, reg::ZERO, fa_full);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::S4, MC_FAT_START_PAGE);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_B);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();

    b.asm.lw(reg::T5, reg::S3, P_ALLOC_END);
    b.asm.sll(reg::T6, reg::S4, 7); // base cluster index = page_off * 128
    b.asm.li32(reg::T7, MC_FAT_FREE);
    b.asm.mov(reg::T1, reg::ZERO); // word index 0..128
    let fa_word_loop = b.asm.here();
    b.asm.addu(reg::T2, reg::T6, reg::T1);
    b.asm.sltu(reg::T3, reg::T2, reg::T5);
    b.asm.beq(reg::T3, reg::ZERO, fa_full);
    b.asm.nop();
    b.asm.sll(reg::T3, reg::T1, 2);
    b.asm.addu(reg::T3, reg::S0, reg::T3);
    b.asm.lw(reg::T4, reg::T3, OFF_PAGE_B);
    b.asm.nop();
    let fa_next_w = b.asm.new_label();
    b.asm.bne(reg::T4, reg::T7, fa_next_w);
    b.asm.nop();

    // Found free cluster T2! Mark EOF, write back page, decrement free_clusters.
    b.asm.addiu(reg::T4, reg::ZERO, -1); // 0xFFFF_FFFF
    b.asm.sw(reg::T4, reg::T3, OFF_PAGE_B);
    b.asm.sw(reg::T2, reg::SP, 24);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::S4, MC_FAT_START_PAGE);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_B);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S3, P_FREE_CLUSTERS);
    b.asm.nop();
    let fa_no_dec = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, fa_no_dec);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, -1);
    b.asm.sw(reg::T0, reg::S3, P_FREE_CLUSTERS);
    b.asm.bind(fa_no_dec);
    b.asm.lw(reg::V0, reg::SP, 24);
    b.asm.beq(reg::ZERO, reg::ZERO, fa_ret);
    b.asm.nop();

    b.asm.bind(fa_next_w);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.sltiu(reg::T3, reg::T1, 128);
    b.asm.bne(reg::T3, reg::ZERO, fa_word_loop);
    b.asm.nop();
    b.asm.addiu(reg::S4, reg::S4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, fa_page_loop);
    b.asm.nop();

    b.asm.bind(fa_full);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_FULL);

    b.asm.bind(fa_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_fat_free_chain($a0 = port, $a1 = slot, $a2 = first_cluster)
    // -----------------------------------------------------------------------
    b.asm.bind(sub_fat_free_chain);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0);
    b.asm.mov(reg::S2, reg::A1);
    b.asm.mov(reg::S3, reg::A2); // cur cluster
    b.asm.andi(reg::T0, reg::S1, 1);
    b.asm.sll(reg::T0, reg::T0, 6);
    b.asm.addu(reg::S4, reg::S0, reg::T0); // port state

    let fc_done = b.asm.new_label();
    let fc_loop = b.asm.here();
    b.asm.lw(reg::T0, reg::S4, P_ALLOC_END);
    b.asm.nop();
    b.asm.sltu(reg::T1, reg::S3, reg::T0);
    b.asm.beq(reg::T1, reg::ZERO, fc_done);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_fat_get);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::SP, 24); // save raw next
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.asm.li32(reg::A3, MC_FAT_FREE);
    b.jal_reloc(sub_fat_set);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S4, P_FREE_CLUSTERS);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sw(reg::T0, reg::S4, P_FREE_CLUSTERS);
    b.asm.lw(reg::T1, reg::SP, 24);
    b.asm.addiu(reg::T2, reg::ZERO, -1); // EOF
    b.asm.beq(reg::T1, reg::T2, fc_done);
    b.asm.nop();
    b.asm.bgez(reg::T1, fc_done); // bit 31 clear -> unallocated
    b.asm.nop();
    b.asm.li32(reg::T2, 0x7FFF_FFFF);
    b.asm.and(reg::S3, reg::T1, reg::T2);
    b.asm.beq(reg::ZERO, reg::ZERO, fc_loop);
    b.asm.nop();

    b.asm.bind(fc_done);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 0Bh McFormat($a0 = port, $a1 = slot) -> 0 or error
    // Formats a genuine Sony 8 MB PS2 MCFS image on real ps2-sio2 flash.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_format);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0); // port
    b.asm.mov(reg::S2, reg::A1); // slot

    b.jal_reloc(lbl_detect);
    b.asm.nop();
    let fmt_nocard = b.asm.new_label();
    b.asm.bne(reg::V0, reg::ZERO, fmt_nocard);
    b.asm.nop();

    // 1. Erase blocks 0..6 (superblock, indirect FAT, FAT, root dir).
    b.asm.mov(reg::S3, reg::ZERO);
    let fmt_erase = b.asm.here();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(lbl_erase_block);
    b.asm.nop();
    b.asm.addiu(reg::S3, reg::S3, 1);
    b.asm.sltiu(reg::T0, reg::S3, 7);
    b.asm.bne(reg::T0, reg::ZERO, fmt_erase);
    b.asm.nop();

    // 2. Build Superblock in OFF_PAGE_A and write page 0.
    b.asm.addiu(reg::A0, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::A1, reg::ZERO, 512);
    b.jal_reloc(sub_zero_buf);
    b.asm.nop();
    // Copy 36-byte magic+version "Sony PS2 Memory Card Format 1.2.0.0\0".
    b.la_reloc(reg::T0, lbl_sb_magic);
    b.asm.addiu(reg::T1, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::T2, reg::ZERO, 36);
    let fmt_cp_m = b.asm.here();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, fmt_cp_m);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 512);
    b.asm.sh(reg::T0, reg::S0, OFF_PAGE_A + 40); // page_len
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.sh(reg::T0, reg::S0, OFF_PAGE_A + 42); // pages_per_cluster
    b.asm.addiu(reg::T0, reg::ZERO, 16);
    b.asm.sh(reg::T0, reg::S0, OFF_PAGE_A + 44); // pages_per_block
    b.asm.addiu(reg::T0, reg::ZERO, -256);
    b.asm.sh(reg::T0, reg::S0, OFF_PAGE_A + 46); // 0xFF00
    b.asm.addiu(reg::T0, reg::ZERO, 8192);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 48); // clusters_per_card
    b.asm.addiu(reg::T0, reg::ZERO, MC_ALLOC_OFFSET);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 52); // alloc_offset = 41
    b.asm.addiu(reg::T0, reg::ZERO, MC_ALLOC_END);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 56); // alloc_end = 8135
    b.asm.sw(reg::ZERO, reg::S0, OFF_PAGE_A + 60); // rootdir_cluster = 0
    b.asm.addiu(reg::T0, reg::ZERO, 1023);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 64); // backup_block1
    b.asm.addiu(reg::T0, reg::ZERO, 1022);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 68); // backup_block2
    b.asm.addiu(reg::T0, reg::ZERO, 8);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 80); // ifc_list[0] = cluster 8
    // bad_block_list[0..32] at +208..+336 = -1.
    b.asm.addiu(reg::T0, reg::S0, OFF_PAGE_A + 208);
    b.asm.addiu(reg::T1, reg::ZERO, 32);
    b.asm.addiu(reg::T2, reg::ZERO, -1);
    let fmt_bb = b.asm.here();
    b.asm.sw(reg::T2, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.bne(reg::T1, reg::ZERO, fmt_bb);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.sb(reg::T0, reg::S0, OFF_PAGE_A + 336); // card_type = 2 (0x150)
    b.asm.addiu(reg::T0, reg::ZERO, 0x2B);
    b.asm.sb(reg::T0, reg::S0, OFF_PAGE_A + 337); // card_flags = 0x2B (0x151: CF_USE_ECC, erased = 0xFF)

    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::ZERO);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();

    // 3. Write Indirect FAT cluster 8 (pages 16 & 17): entries 0..32 = 9..=40, rest -1.
    b.asm.addiu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::T1, reg::ZERO, 128);
    b.asm.addiu(reg::T2, reg::ZERO, -1);
    let fmt_ifc_f = b.asm.here();
    b.asm.sw(reg::T2, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.bne(reg::T1, reg::ZERO, fmt_ifc_f);
    b.asm.nop();
    // Write page 17 (all -1).
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::ZERO, 17);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    // Fill entries 0..32 with 9..=40 and write page 16.
    b.asm.addiu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::T1, reg::ZERO, 9);
    b.asm.addiu(reg::T2, reg::ZERO, 41);
    let fmt_ifc_s = b.asm.here();
    b.asm.sw(reg::T1, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.bne(reg::T1, reg::T2, fmt_ifc_s);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::ZERO, 16);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();

    // 4. Write FAT pages 18..82 (all MC_FAT_FREE except entry 0 on page 18 = MC_FAT_EOF).
    b.asm.addiu(reg::T0, reg::S0, OFF_PAGE_B);
    b.asm.addiu(reg::T1, reg::ZERO, 128);
    b.asm.li32(reg::T2, MC_FAT_FREE);
    let fmt_fat_fill = b.asm.here();
    b.asm.sw(reg::T2, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.addiu(reg::T1, reg::T1, -1);
    b.asm.bne(reg::T1, reg::ZERO, fmt_fat_fill);
    b.asm.nop();
    // Write pages 19..82 as all free.
    b.asm.addiu(reg::S3, reg::ZERO, MC_FAT_START_PAGE + 1);
    let fmt_fat_pages = b.asm.here();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_B);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    b.asm.addiu(reg::S3, reg::S3, 1);
    b.asm.sltiu(reg::T0, reg::S3, MC_FAT_START_PAGE + MC_FAT_PAGE_COUNT);
    b.asm.bne(reg::T0, reg::ZERO, fmt_fat_pages);
    b.asm.nop();
    // Entry 0 (root dir) = EOF, write page 18.
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_B);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::ZERO, MC_FAT_START_PAGE);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_B);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();

    // 5. Write Root Directory `.` (page 82) and `..` (page 83) at physical cluster 41.
    b.asm.addiu(reg::A0, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::A1, reg::ZERO, 512);
    b.jal_reloc(sub_zero_buf);
    b.asm.nop();
    b.asm.li32(reg::T0, u32::from(MC_MODE_DIR));
    b.asm.sh(reg::T0, reg::S0, OFF_PAGE_A); // mode = 0x8427
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 4); // length = 2 entries ('.', '..')
    b.asm.addiu(reg::T0, reg::ZERO, b'.' as i16);
    b.asm.sb(reg::T0, reg::S0, OFF_PAGE_A + 64); // name = "."
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::ZERO, MC_ALLOC_OFFSET * 2);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();

    b.asm.sw(reg::ZERO, reg::S0, OFF_PAGE_A + 4); // length = 0 for ".."
    b.asm.addiu(reg::T0, reg::ZERO, b'.' as i16);
    b.asm.sb(reg::T0, reg::S0, OFF_PAGE_A + 65); // name = ".."
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::ZERO, MC_ALLOC_OFFSET * 2 + 1);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();

    // Update cached port state.
    b.asm.andi(reg::T0, reg::S1, 1);
    b.asm.sll(reg::T0, reg::T0, 6);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.addiu(reg::T1, reg::ZERO, 1);
    b.asm.sw(reg::T1, reg::T0, P_DETECTED);
    b.asm.sw(reg::T1, reg::T0, P_FORMATTED);
    b.asm.sw(reg::T1, reg::T0, P_SEEN);
    b.asm.addiu(reg::T1, reg::ZERO, MC_ALLOC_END - 1); // 8134 free clusters
    b.asm.sw(reg::T1, reg::T0, P_FREE_CLUSTERS);
    b.asm.addiu(reg::T1, reg::ZERO, MC_ALLOC_OFFSET);
    b.asm.sw(reg::T1, reg::T0, P_ALLOC_OFFSET);
    b.asm.addiu(reg::T1, reg::ZERO, MC_ALLOC_END);
    b.asm.sw(reg::T1, reg::T0, P_ALLOC_END);
    b.asm.sw(reg::ZERO, reg::T0, P_ROOT_CLUSTER);
    b.asm.sw(reg::ZERO, reg::T0, P_CWD_CLUSTER);
    b.asm.sw(reg::ZERO, reg::T0, OFF_GETDIR_STATE + GD_ACTIVE);

    b.asm.mov(reg::V0, reg::ZERO);
    let fmt_ret = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, fmt_ret);
    b.asm.nop();
    b.asm.bind(fmt_nocard);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_CARD);
    b.asm.bind(fmt_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 25h McUnformat($a0 = port, $a1 = slot) -> erases block 0 (superblock).
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_unformat);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::RA, reg::SP, 8);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(lbl_erase_block);
    b.asm.nop();
    let unf_err = b.asm.new_label();
    b.asm.bne(reg::V0, reg::ZERO, unf_err);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S1, 1);
    b.asm.sll(reg::T0, reg::T0, 6);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.sw(reg::ZERO, reg::T0, P_FORMATTED);
    b.asm.sw(reg::ZERO, reg::T0, P_FREE_CLUSTERS);
    b.asm.sw(reg::ZERO, reg::T0, OFF_GETDIR_STATE + GD_ACTIVE);
    b.asm.mov(reg::V0, reg::ZERO);
    let unf_ret = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, unf_ret);
    b.asm.nop();
    b.asm.bind(unf_err);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_CARD);
    b.asm.bind(unf_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::RA, reg::SP, 8);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_wildcard_match($a0 = pattern, $a1 = name) -> 1 if match else 0.
    // Supports '*' (zero or more chars) and '?' (single char) matching.
    // -----------------------------------------------------------------------
    b.asm.bind(sub_wildcard_match);
    b.asm.mov(reg::T0, reg::A0); // pat
    b.asm.mov(reg::T1, reg::A1); // str
    b.asm.mov(reg::T2, reg::ZERO); // star_pat
    b.asm.mov(reg::T3, reg::ZERO); // star_str
    let wm_yes = b.asm.new_label();
    let wm_no = b.asm.new_label();
    let wm_loop = b.asm.here();
    b.asm.lbu(reg::T4, reg::T0, 0); // *pat
    b.asm.lbu(reg::T5, reg::T1, 0); // *str
    b.asm.nop();
    // If *pat == '*', record star_pat = ++pat, star_str = str.
    b.asm.addiu(reg::T6, reg::ZERO, b'*' as i16);
    let wm_not_star = b.asm.new_label();
    b.asm.bne(reg::T4, reg::T6, wm_not_star);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.mov(reg::T2, reg::T0);
    b.asm.mov(reg::T3, reg::T1);
    b.asm.beq(reg::ZERO, reg::ZERO, wm_loop);
    b.asm.nop();
    b.asm.bind(wm_not_star);
    // If *str == 0: match iff *pat == 0.
    let wm_str_nz = b.asm.new_label();
    b.asm.bne(reg::T5, reg::ZERO, wm_str_nz);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::ZERO, wm_yes);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, wm_no);
    b.asm.nop();
    b.asm.bind(wm_str_nz);
    // Match single char if *pat == '?' or *pat == *str.
    let wm_adv = b.asm.new_label();
    b.asm.addiu(reg::T6, reg::ZERO, b'?' as i16);
    b.asm.beq(reg::T4, reg::T6, wm_adv);
    b.asm.nop();
    b.asm.beq(reg::T4, reg::T5, wm_adv);
    b.asm.nop();
    // Mismatch: backtrack to last '*' if any.
    b.asm.beq(reg::T2, reg::ZERO, wm_no);
    b.asm.nop();
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.mov(reg::T1, reg::T3);
    b.asm.mov(reg::T0, reg::T2);
    b.asm.beq(reg::ZERO, reg::ZERO, wm_loop);
    b.asm.nop();
    b.asm.bind(wm_adv);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, wm_loop);
    b.asm.nop();
    b.asm.bind(wm_yes);
    b.asm.addiu(reg::V0, reg::ZERO, 1);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(wm_no);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_dir_find($a0 = port, $a1 = slot, $a2 = dir_cluster, $a3 = name_ptr) ->
    //   $v0 = flash page of matching entry (loaded in OFF_PAGE_A), or -1 if not found.
    //   $v1 = entry index within dir (or total dir entry count when not found).
    // -----------------------------------------------------------------------
    b.asm.bind(sub_dir_find);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::S5, reg::SP, 20);
    b.asm.sw(reg::S6, reg::SP, 24);
    b.asm.sw(reg::S7, reg::SP, 28);
    b.asm.sw(reg::RA, reg::SP, 32);

    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0); // port
    b.asm.mov(reg::S2, reg::A1); // slot
    b.asm.mov(reg::S3, reg::A2); // cur cluster
    b.asm.mov(reg::S4, reg::A3); // target name

    // Read entry 0 ('.') of dir_cluster to get entry count S5.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S3);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::V0);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.lw(reg::S5, reg::S0, OFF_PAGE_A + 4); // total entries in dir
    b.asm.mov(reg::S6, reg::ZERO); // entry index 0..S5
    let df_not_found = b.asm.new_label();
    let df_ret = b.asm.new_label();

    let df_loop = b.asm.here();
    b.asm.sltu(reg::T0, reg::S6, reg::S5);
    b.asm.beq(reg::T0, reg::ZERO, df_not_found);
    b.asm.nop();

    // Compute flash page for entry S6 in cluster S3: subpage = S6 & 1.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S3);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S6, 1);
    b.asm.addu(reg::S7, reg::V0, reg::T0); // entry flash page
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S7);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();

    // Check EXISTS bit (0x8000) in mode (+0) and exact string compare with name (+64).
    b.asm.lhu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.andi(reg::T1, reg::ZERO, 0); // fills load-delay slot
    b.asm.andi(reg::T0, reg::T0, 0x8000);
    let df_next = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, df_next);
    b.asm.nop();

    b.asm.addiu(reg::T0, reg::S0, OFF_PAGE_A + 64);
    b.asm.mov(reg::T1, reg::S4);
    let df_matched = b.asm.new_label();
    let df_cmp = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.lbu(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.bne(reg::T2, reg::T3, df_next);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.beq(reg::T2, reg::ZERO, df_matched);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, df_cmp);
    b.asm.nop();

    b.asm.bind(df_matched);
    b.asm.mov(reg::V0, reg::S7);
    b.asm.mov(reg::V1, reg::S6);
    b.asm.beq(reg::ZERO, reg::ZERO, df_ret);
    b.asm.nop();

    b.asm.bind(df_next);
    b.asm.addiu(reg::S6, reg::S6, 1);
    // Advance cluster S3 every 2 entries (when (S6 & 1) == 0 and S6 < S5).
    b.asm.andi(reg::T0, reg::S6, 1);
    b.asm.bne(reg::T0, reg::ZERO, df_loop);
    b.asm.nop();
    b.asm.sltu(reg::T0, reg::S6, reg::S5);
    b.asm.beq(reg::T0, reg::ZERO, df_not_found);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_fat_get);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.beq(reg::V0, reg::T0, df_not_found);
    b.asm.nop();
    b.asm.bgez(reg::V0, df_not_found);
    b.asm.nop();
    b.asm.li32(reg::T0, 0x7FFF_FFFF);
    b.asm.and(reg::S3, reg::V0, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, df_loop);
    b.asm.nop();

    b.asm.bind(df_not_found);
    b.asm.addiu(reg::V0, reg::ZERO, -1);
    b.asm.mov(reg::V1, reg::S5);

    b.asm.bind(df_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::S5, reg::SP, 20);
    b.asm.lw(reg::S6, reg::SP, 24);
    b.asm.lw(reg::S7, reg::SP, 28);
    b.asm.lw(reg::RA, reg::SP, 32);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_dir_add_slot($a0 = port, $a1 = slot, $a2 = dir_cluster) ->
    //   $v0 = flash page of free/appended entry slot (or < 0 error MC_RES_FULL).
    //   $v1 = entry index.
    // Reuses a deleted slot (mode & 0x8000 == 0) if present, else extends dir
    // (allocating a new FAT cluster when entry_count is even) and bumps `.` length.
    // -----------------------------------------------------------------------
    b.asm.bind(sub_dir_add_slot);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::S5, reg::SP, 20);
    b.asm.sw(reg::S6, reg::SP, 24);
    b.asm.sw(reg::S7, reg::SP, 28);
    b.asm.sw(reg::RA, reg::SP, 32);

    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0); // port
    b.asm.mov(reg::S2, reg::A1); // slot
    b.asm.mov(reg::S3, reg::A2); // root dir_cluster
    b.asm.mov(reg::S4, reg::A2); // cur cluster

    // Read entry 0 ('.') to get entry count S5.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S3);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::SP, 36); // save dir page 0
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::V0);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.lw(reg::S5, reg::S0, OFF_PAGE_A + 4); // total entries
    b.asm.mov(reg::S6, reg::ZERO); // idx = 0..S5

    let da_append = b.asm.new_label();
    let da_ret = b.asm.new_label();
    let da_scan = b.asm.here();
    b.asm.sltu(reg::T0, reg::S6, reg::S5);
    b.asm.beq(reg::T0, reg::ZERO, da_append);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S4);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S6, 1);
    b.asm.addu(reg::S7, reg::V0, reg::T0);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S7);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.lhu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T0, 0x8000);
    let da_in_use = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, da_in_use);
    b.asm.nop();
    // Found deleted slot at S7, idx S6!
    b.asm.mov(reg::V0, reg::S7);
    b.asm.mov(reg::V1, reg::S6);
    b.asm.beq(reg::ZERO, reg::ZERO, da_ret);
    b.asm.nop();

    b.asm.bind(da_in_use);
    b.asm.addiu(reg::S6, reg::S6, 1);
    b.asm.andi(reg::T0, reg::S6, 1);
    b.asm.bne(reg::T0, reg::ZERO, da_scan);
    b.asm.nop();
    b.asm.sltu(reg::T0, reg::S6, reg::S5);
    b.asm.beq(reg::T0, reg::ZERO, da_append);
    b.asm.nop();
    // Follow chain to next cluster.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S4);
    b.jal_reloc(sub_fat_get);
    b.asm.nop();
    b.asm.li32(reg::T0, 0x7FFF_FFFF);
    b.asm.and(reg::S4, reg::V0, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, da_scan);
    b.asm.nop();

    // Append at index S5. If (S5 & 1) == 0, allocate a new cluster and link from S4!
    b.asm.bind(da_append);
    b.asm.andi(reg::T0, reg::S5, 1);
    let da_have_cluster = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, da_have_cluster);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.jal_reloc(sub_fat_alloc);
    b.asm.nop();
    b.asm.bltz(reg::V0, da_ret); // MC_RES_FULL
    b.asm.nop();
    b.asm.mov(reg::S7, reg::V0); // new cluster
    // Link S4 -> 0x8000_0000 | S7.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S4);
    b.asm.lui(reg::T0, 0x8000);
    b.asm.or(reg::A3, reg::S7, reg::T0);
    b.jal_reloc(sub_fat_set);
    b.asm.nop();
    b.asm.mov(reg::S4, reg::S7);
    // Zero both pages of new dir cluster so the second slot is clean (EXISTS = 0).
    b.asm.addiu(reg::A0, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::A1, reg::ZERO, 512);
    b.jal_reloc(sub_zero_buf);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S4);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.addiu(reg::A2, reg::V0, 1);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();

    b.asm.bind(da_have_cluster);
    // Compute flash page for new entry at index S5 in cluster S4.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S4);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S5, 1);
    b.asm.addu(reg::S7, reg::V0, reg::T0); // target page

    // Increment '.' entry length (S5 + 1) on dir page 0!
    b.asm.lw(reg::A2, reg::SP, 36);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::S5, 1);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 4);
    b.asm.lw(reg::A2, reg::SP, 36);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();

    b.asm.mov(reg::V0, reg::S7);
    b.asm.mov(reg::V1, reg::S5);

    b.asm.bind(da_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::S5, reg::SP, 20);
    b.asm.lw(reg::S6, reg::SP, 24);
    b.asm.lw(reg::S7, reg::SP, 28);
    b.asm.lw(reg::RA, reg::SP, 32);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // Helper: sub_resolve_parent($a0 = port, $a1 = slot, $a2 = path_ptr) ->
    //   $v0 = parent_dir_cluster (>= 0) or MC_RES_NO_ENTRY (-4)
    //   $v1 = pointer to NUL-terminated leaf name in OFF_NAME_SCRATCH (empty if path is "/")
    // Walks intermediate directories from root (if leading '/') or cwd_cluster.
    // -----------------------------------------------------------------------
    b.asm.bind(sub_resolve_parent);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0); // port
    b.asm.mov(reg::S2, reg::A1); // slot
    b.asm.mov(reg::S4, reg::A2); // path cursor

    // Starting dir: root (0) if *path == '/' or '\\', else cwd_cluster.
    b.asm.andi(reg::T0, reg::S1, 1);
    b.asm.sll(reg::T0, reg::T0, 6);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.lbu(reg::T1, reg::S4, 0);
    b.asm.lw(reg::S3, reg::T0, P_CWD_CLUSTER); // fills load-delay slot
    b.asm.addiu(reg::T2, reg::ZERO, b'/' as i16);
    let rp_chk_bs = b.asm.new_label();
    let rp_use_root = b.asm.new_label();
    let rp_walk = b.asm.new_label();
    b.asm.beq(reg::T1, reg::T2, rp_use_root);
    b.asm.nop();
    b.asm.bind(rp_chk_bs);
    b.asm.addiu(reg::T2, reg::ZERO, b'\\' as i16);
    b.asm.bne(reg::T1, reg::T2, rp_walk);
    b.asm.nop();
    b.asm.bind(rp_use_root);
    b.asm.lw(reg::S3, reg::T0, P_ROOT_CLUSTER);
    b.asm.nop();

    let rp_err = b.asm.new_label();
    let rp_done = b.asm.new_label();
    b.asm.bind(rp_walk);
    // Skip any leading '/' or '\\'.
    let rp_skip = b.asm.here();
    b.asm.lbu(reg::T0, reg::S4, 0);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'/' as i16);
    let rp_adv = b.asm.new_label();
    let rp_skip_done = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, rp_adv);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'\\' as i16);
    b.asm.bne(reg::T0, reg::T1, rp_skip_done);
    b.asm.nop();
    b.asm.bind(rp_adv);
    b.asm.addiu(reg::S4, reg::S4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, rp_skip);
    b.asm.nop();
    b.asm.bind(rp_skip_done);

    // Copy next component (up to 31 bytes) into OFF_NAME_SCRATCH.
    b.asm.addiu(reg::T2, reg::S0, OFF_NAME_SCRATCH);
    b.asm.mov(reg::T3, reg::ZERO);
    let rp_cp_done = b.asm.new_label();
    let rp_cp_loop = b.asm.here();
    b.asm.lbu(reg::T0, reg::S4, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, rp_cp_done);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'/' as i16);
    b.asm.beq(reg::T0, reg::T1, rp_cp_done);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'\\' as i16);
    b.asm.beq(reg::T0, reg::T1, rp_cp_done);
    b.asm.nop();
    b.asm.sltiu(reg::T1, reg::T3, 31);
    let rp_cp_skip_st = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, rp_cp_skip_st);
    b.asm.nop();
    b.asm.sb(reg::T0, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.bind(rp_cp_skip_st);
    b.asm.addiu(reg::S4, reg::S4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, rp_cp_loop);
    b.asm.nop();
    b.asm.bind(rp_cp_done);
    b.asm.sb(reg::ZERO, reg::T2, 0); // NUL terminate leaf/component

    // Check if there are any non-separator chars after S4. If not, this is the leaf!
    b.asm.mov(reg::T4, reg::S4);
    let rp_chk_more = b.asm.here();
    b.asm.lbu(reg::T0, reg::T4, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, rp_done); // trailing slash or NUL -> done!
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'/' as i16);
    let rp_more_adv = b.asm.new_label();
    let rp_descend = b.asm.new_label();
    b.asm.beq(reg::T0, reg::T1, rp_more_adv);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'\\' as i16);
    b.asm.bne(reg::T0, reg::T1, rp_descend);
    b.asm.nop();
    b.asm.bind(rp_more_adv);
    b.asm.addiu(reg::T4, reg::T4, 1);
    b.asm.beq(reg::ZERO, reg::ZERO, rp_chk_more);
    b.asm.nop();

    // Intermediate directory component: look it up in S3 and descend!
    b.asm.bind(rp_descend);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.asm.addiu(reg::A3, reg::S0, OFF_NAME_SCRATCH);
    b.jal_reloc(sub_dir_find);
    b.asm.nop();
    b.asm.bltz(reg::V0, rp_err);
    b.asm.nop();
    // Verify it is a directory (mode & 0x20 != 0) and take its cluster (+16).
    b.asm.lhu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.lw(reg::S3, reg::S0, OFF_PAGE_A + 16);
    b.asm.andi(reg::T0, reg::T0, 0x0020);
    b.asm.beq(reg::T0, reg::ZERO, rp_err);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, rp_walk);
    b.asm.nop();

    b.asm.bind(rp_done);
    b.asm.mov(reg::V0, reg::S3);
    b.asm.addiu(reg::V1, reg::S0, OFF_NAME_SCRATCH);
    let rp_exit = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, rp_exit);
    b.asm.nop();

    b.asm.bind(rp_err);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);
    b.asm.mov(reg::V1, reg::ZERO);

    b.asm.bind(rp_exit);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 06h McOpen($a0 = port, $a1 = slot, $a2 = name, $a3 = flags) -> fd >= 0 or error
    // Supports `flags & 0x40` (PS2 mkdir -> returns 0) and standard file open/create/trunc.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_open);
    b.asm.addiu(reg::SP, reg::SP, -48);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::S5, reg::SP, 20);
    b.asm.sw(reg::S6, reg::SP, 24);
    b.asm.sw(reg::S7, reg::SP, 28);
    b.asm.sw(reg::RA, reg::SP, 32);

    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0); // port
    b.asm.mov(reg::S2, reg::A1); // slot
    b.asm.mov(reg::S3, reg::A2); // path
    b.asm.mov(reg::S4, reg::A3); // flags

    let op_ret = b.asm.new_label();
    b.jal_reloc(sub_ensure_card);
    b.asm.nop();
    b.asm.bltz(reg::V0, op_ret);
    b.asm.nop();

    // Resolve parent directory and leaf name.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_resolve_parent);
    b.asm.nop();
    b.asm.bltz(reg::V0, op_ret);
    b.asm.nop();
    b.asm.mov(reg::S5, reg::V0); // parent_dir_cluster
    b.asm.mov(reg::S6, reg::V1); // leaf_name ptr (OFF_NAME_SCRATCH)

    // Reject empty leaf name.
    b.asm.lbu(reg::T0, reg::S6, 0);
    b.asm.nop();
    let op_nonempty = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, op_nonempty);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);
    b.asm.beq(reg::ZERO, reg::ZERO, op_ret);
    b.asm.nop();
    b.asm.bind(op_nonempty);

    // Search parent directory for existing entry.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S5);
    b.asm.mov(reg::A3, reg::S6);
    b.jal_reloc(sub_dir_find);
    b.asm.nop();
    b.asm.mov(reg::S7, reg::V0); // entry flash page or -1

    // Check MKDIR flag (`0x40`).
    b.asm.andi(reg::T0, reg::S4, 0x0040);
    let op_not_mkdir = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, op_not_mkdir);
    b.asm.nop();
    // MKDIR: if entry already exists -> MC_RES_NO_ENTRY or MC_RES_DENIED (-4).
    let mk_new = b.asm.new_label();
    b.asm.bltz(reg::S7, mk_new);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);
    b.asm.beq(reg::ZERO, reg::ZERO, op_ret);
    b.asm.nop();
    b.asm.bind(mk_new);
    // Allocate 1 cluster for new directory.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.jal_reloc(sub_fat_alloc);
    b.asm.nop();
    b.asm.bltz(reg::V0, op_ret);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::SP, 36); // new_dir_cluster
    // Add entry slot in parent dir S5.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S5);
    b.jal_reloc(sub_dir_add_slot);
    b.asm.nop();
    b.asm.bltz(reg::V0, op_ret);
    b.asm.nop();
    b.asm.mov(reg::S7, reg::V0); // parent slot page
    b.asm.sw(reg::V1, reg::SP, 40); // parent entry index
    // Build directory entry in OFF_PAGE_A and write to S7.
    b.asm.addiu(reg::A0, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::A1, reg::ZERO, 512);
    b.jal_reloc(sub_zero_buf);
    b.asm.nop();
    b.asm.li32(reg::T0, u32::from(MC_MODE_DIR));
    b.asm.sh(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 4); // length = 2
    b.asm.lw(reg::T0, reg::SP, 36);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 16); // cluster = new_dir_cluster
    // Copy leaf name into +64.
    b.asm.mov(reg::T0, reg::S6);
    b.asm.addiu(reg::T1, reg::S0, OFF_PAGE_A + 64);
    let mk_cp = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T2, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.bne(reg::T2, reg::ZERO, mk_cp);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S7);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    // Initialize '.' and '..' in new_dir_cluster.
    b.asm.addiu(reg::A0, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::A1, reg::ZERO, 512);
    b.jal_reloc(sub_zero_buf);
    b.asm.nop();
    b.asm.li32(reg::T0, u32::from(MC_MODE_DIR));
    b.asm.sh(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::T0, reg::ZERO, 2);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 4);
    b.asm.sw(reg::S5, reg::S0, OFF_PAGE_A + 16); // '.' points to parent cluster
    b.asm.lw(reg::T0, reg::SP, 40);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 20); // dir_entry index in parent
    b.asm.addiu(reg::T0, reg::ZERO, b'.' as i16);
    b.asm.sb(reg::T0, reg::S0, OFF_PAGE_A + 64);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.lw(reg::A1, reg::SP, 36);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.mov(reg::S7, reg::V0);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S7);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S0, OFF_PAGE_A + 4);
    b.asm.sw(reg::S5, reg::S0, OFF_PAGE_A + 16);
    b.asm.sw(reg::ZERO, reg::S0, OFF_PAGE_A + 20);
    b.asm.addiu(reg::T0, reg::ZERO, b'.' as i16);
    b.asm.sb(reg::T0, reg::S0, OFF_PAGE_A + 65);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::S7, 1);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, op_ret);
    b.asm.nop();

    // Regular file open: find a free handle slot 0..7.
    b.asm.bind(op_not_mkdir);
    b.asm.mov(reg::T0, reg::ZERO); // fd
    let op_got_fd = b.asm.new_label();
    let op_find_fd = b.asm.here();
    b.asm.sll(reg::T1, reg::T0, 6);
    b.asm.addu(reg::T1, reg::S0, reg::T1);
    b.asm.lw(reg::T2, reg::T1, OFF_HANDLES + H_IN_USE);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, op_got_fd);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sltiu(reg::T2, reg::T0, MAX_HANDLES);
    b.asm.bne(reg::T2, reg::ZERO, op_find_fd);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_LIMIT_HANDLE);
    b.asm.beq(reg::ZERO, reg::ZERO, op_ret);
    b.asm.nop();

    b.asm.bind(op_got_fd);
    b.asm.sw(reg::T0, reg::SP, 36); // save fd
    b.asm.sw(reg::T1, reg::SP, 40); // save handle_base - OFF_HANDLES

    // If file exists (S7 >= 0), handle O_TRUNC (0x0400) or O_CREAT|O_WRONLY.
    let op_create_file = b.asm.new_label();
    b.asm.bltz(reg::S7, op_create_file);
    b.asm.nop();
    // Existing entry is already in OFF_PAGE_A! Reject opening a directory as a file.
    b.asm.lhu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T0, 0x0020);
    let op_is_file = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, op_is_file);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);
    b.asm.beq(reg::ZERO, reg::ZERO, op_ret);
    b.asm.nop();

    b.asm.bind(op_is_file);
    b.asm.lw(reg::T2, reg::S0, OFF_PAGE_A + 4); // file_size
    b.asm.lw(reg::T3, reg::S0, OFF_PAGE_A + 16); // first_cluster
    b.asm.andi(reg::T4, reg::S4, 0x0400); // O_TRUNC (or O_CREAT 0x0200 + O_WRONLY 0x0002)
    let op_no_trunc = b.asm.new_label();
    b.asm.beq(reg::T4, reg::ZERO, op_no_trunc);
    b.asm.nop();
    // Truncate: free existing cluster chain and reset size=0, first_cluster=-1.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::T3);
    b.jal_reloc(sub_fat_free_chain);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S0, OFF_PAGE_A + 4);
    b.asm.addiu(reg::T3, reg::ZERO, -1);
    b.asm.sw(reg::T3, reg::S0, OFF_PAGE_A + 16);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S7);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    b.asm.mov(reg::T2, reg::ZERO);
    b.asm.addiu(reg::T3, reg::ZERO, -1);
    b.asm.bind(op_no_trunc);
    let op_fill_handle = b.asm.new_label();
    b.asm.beq(reg::ZERO, reg::ZERO, op_fill_handle);
    b.asm.nop();

    // File does not exist: require O_CREAT (0x0200).
    b.asm.bind(op_create_file);
    b.asm.andi(reg::T0, reg::S4, 0x0200);
    let op_do_create = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, op_do_create);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);
    b.asm.beq(reg::ZERO, reg::ZERO, op_ret);
    b.asm.nop();

    b.asm.bind(op_do_create);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S5);
    b.jal_reloc(sub_dir_add_slot);
    b.asm.nop();
    b.asm.bltz(reg::V0, op_ret);
    b.asm.nop();
    b.asm.mov(reg::S7, reg::V0); // new entry flash page
    b.asm.addiu(reg::A0, reg::S0, OFF_PAGE_A);
    b.asm.addiu(reg::A1, reg::ZERO, 512);
    b.jal_reloc(sub_zero_buf);
    b.asm.nop();
    b.asm.li32(reg::T0, u32::from(MC_MODE_FILE));
    b.asm.sh(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.sw(reg::ZERO, reg::S0, OFF_PAGE_A + 4); // size = 0
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 16); // first_cluster = -1
    b.asm.mov(reg::T0, reg::S6);
    b.asm.addiu(reg::T1, reg::S0, OFF_PAGE_A + 64);
    let cf_cp = b.asm.here();
    b.asm.lbu(reg::T2, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T2, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.bne(reg::T2, reg::ZERO, cf_cp);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S7);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    b.asm.mov(reg::T2, reg::ZERO); // size = 0
    b.asm.addiu(reg::T3, reg::ZERO, -1); // first_cluster = -1

    // Populate handle slot and return fd.
    b.asm.bind(op_fill_handle);
    b.asm.lw(reg::T1, reg::SP, 40);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::T1, OFF_HANDLES + H_IN_USE);
    b.asm.sw(reg::S1, reg::T1, OFF_HANDLES + H_PORT);
    b.asm.sw(reg::S2, reg::T1, OFF_HANDLES + H_SLOT);
    b.asm.sw(reg::S4, reg::T1, OFF_HANDLES + H_FLAGS);
    b.asm.sw(reg::S7, reg::T1, OFF_HANDLES + H_DIR_PAGE);
    b.asm.sw(reg::T3, reg::T1, OFF_HANDLES + H_FIRST_CLUST);
    b.asm.sw(reg::T2, reg::T1, OFF_HANDLES + H_FILE_SIZE);
    b.asm.sw(reg::ZERO, reg::T1, OFF_HANDLES + H_POS);
    b.asm.sw(reg::ZERO, reg::T1, OFF_HANDLES + H_DIRTY);
    b.asm.sw(reg::S5, reg::T1, OFF_HANDLES + H_PARENT_CLUST);
    b.asm.lw(reg::V0, reg::SP, 36); // fd

    b.asm.bind(op_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::S5, reg::SP, 20);
    b.asm.lw(reg::S6, reg::SP, 24);
    b.asm.lw(reg::S7, reg::SP, 28);
    b.asm.lw(reg::RA, reg::SP, 32);
    b.asm.addiu(reg::SP, reg::SP, 48);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 0Eh McFlush($a0 = fd) -> writes dirty file_size & first_cluster back to dir_page.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_flush);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::RA, reg::SP, 8);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    let fl_bad = b.asm.new_label();
    let fl_ok = b.asm.new_label();
    let fl_ret = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, MAX_HANDLES);
    b.asm.beq(reg::T0, reg::ZERO, fl_bad);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::A0, 6);
    b.asm.addu(reg::S1, reg::S0, reg::T0);
    b.asm.lw(reg::T1, reg::S1, OFF_HANDLES + H_IN_USE);
    b.asm.lw(reg::T2, reg::S1, OFF_HANDLES + H_DIRTY);
    b.asm.beq(reg::T1, reg::ZERO, fl_bad);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, fl_ok);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.lw(reg::A2, reg::S1, OFF_HANDLES + H_DIR_PAGE);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S1, OFF_HANDLES + H_FILE_SIZE);
    b.asm.lw(reg::T1, reg::S1, OFF_HANDLES + H_FIRST_CLUST);
    b.asm.nop();
    b.asm.sw(reg::T0, reg::S0, OFF_PAGE_A + 4);
    b.asm.sw(reg::T1, reg::S0, OFF_PAGE_A + 16);
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.lw(reg::A2, reg::S1, OFF_HANDLES + H_DIR_PAGE);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::S1, OFF_HANDLES + H_DIRTY);
    b.asm.bind(fl_ok);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, fl_ret);
    b.asm.nop();
    b.asm.bind(fl_bad);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_FAIL_IO);
    b.asm.bind(fl_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::RA, reg::SP, 8);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 07h McClose($a0 = fd): flushes and releases handle.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_close);
    b.asm.addiu(reg::SP, reg::SP, -24);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::RA, reg::SP, 8);
    b.asm.mov(reg::S1, reg::A0);
    b.jal_reloc(lbl_flush);
    b.asm.nop();
    let cl_ret = b.asm.new_label();
    b.asm.bltz(reg::V0, cl_ret);
    b.asm.nop();
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.sll(reg::T0, reg::S1, 6);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.sw(reg::ZERO, reg::T0, OFF_HANDLES + H_IN_USE);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bind(cl_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::RA, reg::SP, 8);
    b.asm.addiu(reg::SP, reg::SP, 24);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 0Ah McSeek($a0 = fd, $a1 = offset, $a2 = origin: 0=SET, 1=CUR, 2=END) -> new_pos
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_seek);
    b.asm.lw(reg::T0, reg::ZERO, STATE_MC_STATE_PTR);
    let sk_bad = b.asm.new_label();
    b.asm.sltiu(reg::T1, reg::A0, MAX_HANDLES);
    b.asm.beq(reg::T1, reg::ZERO, sk_bad);
    b.asm.nop();
    b.asm.sll(reg::T1, reg::A0, 6);
    b.asm.addu(reg::T0, reg::T0, reg::T1);
    b.asm.lw(reg::T2, reg::T0, OFF_HANDLES + H_IN_USE);
    b.asm.lw(reg::T3, reg::T0, OFF_HANDLES + H_POS);
    b.asm.lw(reg::T4, reg::T0, OFF_HANDLES + H_FILE_SIZE);
    b.asm.beq(reg::T2, reg::ZERO, sk_bad);
    b.asm.nop();
    let sk_cur = b.asm.new_label();
    let sk_end = b.asm.new_label();
    let sk_apply = b.asm.new_label();
    b.asm.bne(reg::A2, reg::ZERO, sk_cur);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::A1);
    b.asm.beq(reg::ZERO, reg::ZERO, sk_apply);
    b.asm.nop();
    b.asm.bind(sk_cur);
    b.asm.addiu(reg::T5, reg::ZERO, 1);
    b.asm.bne(reg::A2, reg::T5, sk_end);
    b.asm.nop();
    b.asm.addu(reg::V0, reg::T3, reg::A1);
    b.asm.beq(reg::ZERO, reg::ZERO, sk_apply);
    b.asm.nop();
    b.asm.bind(sk_end);
    b.asm.addu(reg::V0, reg::T4, reg::A1);
    b.asm.bind(sk_apply);
    let sk_nonneg = b.asm.new_label();
    b.asm.bgez(reg::V0, sk_nonneg);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.bind(sk_nonneg);
    b.asm.sw(reg::V0, reg::T0, OFF_HANDLES + H_POS);
    b.asm.jr(reg::RA);
    b.asm.nop();
    b.asm.bind(sk_bad);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_FAIL_IO);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 08h McRead($a0 = fd, $a1 = dst_buf, $a2 = size) -> bytes_read (>= 0) or error
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_read);
    b.asm.addiu(reg::SP, reg::SP, -48);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::S5, reg::SP, 20);
    b.asm.sw(reg::S6, reg::SP, 24);
    b.asm.sw(reg::S7, reg::SP, 28);
    b.asm.sw(reg::RA, reg::SP, 32);

    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    let rd_bad = b.asm.new_label();
    let rd_done = b.asm.new_label();
    let rd_ret = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, MAX_HANDLES);
    b.asm.beq(reg::T0, reg::ZERO, rd_bad);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::A0, 6);
    b.asm.addu(reg::S1, reg::S0, reg::T0); // handle slot
    b.asm.lw(reg::T1, reg::S1, OFF_HANDLES + H_IN_USE);
    b.asm.mov(reg::S2, reg::A1); // dst cursor
    b.asm.beq(reg::T1, reg::ZERO, rd_bad);
    b.asm.nop();

    // Clamp size to remaining bytes in file (`file_size - pos`).
    b.asm.lw(reg::S4, reg::S1, OFF_HANDLES + H_POS);
    b.asm.lw(reg::T2, reg::S1, OFF_HANDLES + H_FILE_SIZE);
    b.asm.mov(reg::S5, reg::ZERO); // total bytes read
    b.asm.sltu(reg::T3, reg::S4, reg::T2);
    b.asm.beq(reg::T3, reg::ZERO, rd_done);
    b.asm.nop();
    b.asm.subu(reg::T2, reg::T2, reg::S4); // avail
    b.asm.mov(reg::S3, reg::A2); // remaining to read
    b.asm.sltu(reg::T3, reg::T2, reg::S3);
    let rd_sz_ok = b.asm.new_label();
    b.asm.beq(reg::T3, reg::ZERO, rd_sz_ok);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::T2);
    b.asm.bind(rd_sz_ok);
    b.asm.blez(reg::S3, rd_done);
    b.asm.nop();

    // Walk FAT chain to cluster `pos >> 10`.
    b.asm.lw(reg::S6, reg::S1, OFF_HANDLES + H_FIRST_CLUST);
    b.asm.srl(reg::S7, reg::S4, 10); // clusters to skip
    let rd_walk_done = b.asm.new_label();
    let rd_walk = b.asm.here();
    b.asm.bltz(reg::S6, rd_done);
    b.asm.nop();
    b.asm.beq(reg::S7, reg::ZERO, rd_walk_done);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.mov(reg::A2, reg::S6);
    b.jal_reloc(sub_fat_get);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.beq(reg::V0, reg::T0, rd_done);
    b.asm.nop();
    b.asm.li32(reg::T0, 0x7FFF_FFFF);
    b.asm.and(reg::S6, reg::V0, reg::T0);
    b.asm.addiu(reg::S7, reg::S7, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, rd_walk);
    b.asm.nop();
    b.asm.bind(rd_walk_done);

    // Page-by-page read loop (`S3 = rem`, `S4 = pos`, `S5 = read`, `S6 = cur_cluster`).
    let rd_loop = b.asm.here();
    b.asm.blez(reg::S3, rd_done);
    b.asm.nop();
    b.asm.bltz(reg::S6, rd_done);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.mov(reg::A1, reg::S6);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.srl(reg::T0, reg::S4, 9);
    b.asm.andi(reg::T0, reg::T0, 1); // subpage 0 or 1
    b.asm.addu(reg::A2, reg::V0, reg::T0);
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_C);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();

    // chunk = min(S3, 512 - (pos & 511)).
    b.asm.andi(reg::T0, reg::S4, 511);
    b.asm.addiu(reg::T1, reg::ZERO, 512);
    b.asm.subu(reg::T1, reg::T1, reg::T0);
    b.asm.sltu(reg::T2, reg::S3, reg::T1);
    let rd_c_ok = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, rd_c_ok);
    b.asm.nop();
    b.asm.mov(reg::T1, reg::S3);
    b.asm.bind(rd_c_ok);
    // Copy T1 bytes from OFF_PAGE_C + T0 to S2.
    b.asm.addu(reg::T3, reg::S0, reg::T0);
    b.asm.addiu(reg::T3, reg::T3, OFF_PAGE_C);
    b.asm.mov(reg::T4, reg::T1);
    let rd_cp = b.asm.here();
    b.asm.lbu(reg::T5, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.sb(reg::T5, reg::S2, 0);
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.addiu(reg::T4, reg::T4, -1);
    b.asm.bne(reg::T4, reg::ZERO, rd_cp);
    b.asm.nop();

    b.asm.addu(reg::S4, reg::S4, reg::T1);
    b.asm.addu(reg::S5, reg::S5, reg::T1);
    b.asm.subu(reg::S3, reg::S3, reg::T1);
    // If more to read and crossed 1024-byte cluster boundary ((S4 & 1023) == 0), follow FAT!
    b.asm.blez(reg::S3, rd_done);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S4, 1023);
    b.asm.bne(reg::T0, reg::ZERO, rd_loop);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.mov(reg::A2, reg::S6);
    b.jal_reloc(sub_fat_get);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.beq(reg::V0, reg::T0, rd_done);
    b.asm.nop();
    b.asm.li32(reg::T0, 0x7FFF_FFFF);
    b.asm.and(reg::S6, reg::V0, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, rd_loop);
    b.asm.nop();

    b.asm.bind(rd_done);
    b.asm.sw(reg::S4, reg::S1, OFF_HANDLES + H_POS);
    b.asm.mov(reg::V0, reg::S5);
    b.asm.beq(reg::ZERO, reg::ZERO, rd_ret);
    b.asm.nop();

    b.asm.bind(rd_bad);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_FAIL_IO);

    b.asm.bind(rd_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::S5, reg::SP, 20);
    b.asm.lw(reg::S6, reg::SP, 24);
    b.asm.lw(reg::S7, reg::SP, 28);
    b.asm.lw(reg::RA, reg::SP, 32);
    b.asm.addiu(reg::SP, reg::SP, 48);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 09h McWrite($a0 = fd, $a1 = src_buf, $a2 = size) -> bytes_written or error
    // Allocates FAT clusters on demand, performs read-modify-write for partial
    // pages, updates pos/file_size, and marks handle dirty for flush/close.
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_write);
    b.asm.addiu(reg::SP, reg::SP, -48);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::S5, reg::SP, 20);
    b.asm.sw(reg::S6, reg::SP, 24);
    b.asm.sw(reg::S7, reg::SP, 28);
    b.asm.sw(reg::RA, reg::SP, 32);

    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    let wr_bad = b.asm.new_label();
    let wr_done = b.asm.new_label();
    let wr_ret = b.asm.new_label();
    b.asm.sltiu(reg::T0, reg::A0, MAX_HANDLES);
    b.asm.beq(reg::T0, reg::ZERO, wr_bad);
    b.asm.nop();
    b.asm.sll(reg::T0, reg::A0, 6);
    b.asm.addu(reg::S1, reg::S0, reg::T0);
    b.asm.lw(reg::T1, reg::S1, OFF_HANDLES + H_IN_USE);
    b.asm.mov(reg::S2, reg::A1); // src cursor
    b.asm.mov(reg::S3, reg::A2); // remaining bytes
    b.asm.beq(reg::T1, reg::ZERO, wr_bad);
    b.asm.nop();
    b.asm.lw(reg::S4, reg::S1, OFF_HANDLES + H_POS);
    b.asm.mov(reg::S5, reg::ZERO); // written
    b.asm.blez(reg::S3, wr_done);
    b.asm.nop();

    // Ensure first cluster exists.
    b.asm.lw(reg::S6, reg::S1, OFF_HANDLES + H_FIRST_CLUST);
    b.asm.nop();
    let wr_has_first = b.asm.new_label();
    b.asm.bgez(reg::S6, wr_has_first);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.jal_reloc(sub_fat_alloc);
    b.asm.nop();
    b.asm.bltz(reg::V0, wr_ret);
    b.asm.nop();
    b.asm.mov(reg::S6, reg::V0);
    b.asm.sw(reg::S6, reg::S1, OFF_HANDLES + H_FIRST_CLUST);
    b.asm.addiu(reg::T0, reg::ZERO, 1);
    b.asm.sw(reg::T0, reg::S1, OFF_HANDLES + H_DIRTY);

    b.asm.bind(wr_has_first);
    // Walk (or extend) FAT chain to cluster `pos >> 10`.
    b.asm.srl(reg::S7, reg::S4, 10);
    let wr_walk_done = b.asm.new_label();
    let wr_walk = b.asm.here();
    b.asm.beq(reg::S7, reg::ZERO, wr_walk_done);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.mov(reg::A2, reg::S6);
    b.jal_reloc(sub_fat_get);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    let wr_walk_next = b.asm.new_label();
    b.asm.bne(reg::V0, reg::T0, wr_walk_next);
    b.asm.nop();
    // Extend chain with a freshly allocated cluster.
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.jal_reloc(sub_fat_alloc);
    b.asm.nop();
    b.asm.bltz(reg::V0, wr_ret);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::SP, 36);
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.mov(reg::A2, reg::S6);
    b.asm.lui(reg::T0, 0x8000);
    b.asm.or(reg::A3, reg::V0, reg::T0);
    b.jal_reloc(sub_fat_set);
    b.asm.nop();
    b.asm.lw(reg::S6, reg::SP, 36);
    b.asm.addiu(reg::S7, reg::S7, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, wr_walk);
    b.asm.nop();
    b.asm.bind(wr_walk_next);
    b.asm.li32(reg::T0, 0x7FFF_FFFF);
    b.asm.and(reg::S6, reg::V0, reg::T0);
    b.asm.addiu(reg::S7, reg::S7, -1);
    b.asm.beq(reg::ZERO, reg::ZERO, wr_walk);
    b.asm.nop();
    b.asm.bind(wr_walk_done);

    // Page-by-page write loop.
    let wr_loop = b.asm.here();
    b.asm.blez(reg::S3, wr_done);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.mov(reg::A1, reg::S6);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.srl(reg::T0, reg::S4, 9);
    b.asm.andi(reg::T0, reg::T0, 1);
    b.asm.addu(reg::S7, reg::V0, reg::T0); // target flash page

    // chunk = min(S3, 512 - (pos & 511)).
    b.asm.andi(reg::T0, reg::S4, 511);
    b.asm.addiu(reg::T1, reg::ZERO, 512);
    b.asm.subu(reg::T1, reg::T1, reg::T0);
    b.asm.sltu(reg::T2, reg::S3, reg::T1);
    let wr_c_ok = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, wr_c_ok);
    b.asm.nop();
    b.asm.mov(reg::T1, reg::S3);
    b.asm.bind(wr_c_ok);
    b.asm.sw(reg::T0, reg::SP, 36); // page_off
    b.asm.sw(reg::T1, reg::SP, 40); // chunk

    // If partial page write (chunk < 512), read existing page first into OFF_PAGE_C.
    b.asm.sltiu(reg::T2, reg::T1, 512);
    let wr_skip_rmw = b.asm.new_label();
    b.asm.beq(reg::T2, reg::ZERO, wr_skip_rmw);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.mov(reg::A2, reg::S7);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_C);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.bind(wr_skip_rmw);

    // Copy chunk bytes from S2 into OFF_PAGE_C + page_off.
    b.asm.lw(reg::T0, reg::SP, 36);
    b.asm.lw(reg::T1, reg::SP, 40);
    b.asm.nop();
    b.asm.addu(reg::T3, reg::S0, reg::T0);
    b.asm.addiu(reg::T3, reg::T3, OFF_PAGE_C);
    b.asm.mov(reg::T4, reg::T1);
    let wr_cp = b.asm.here();
    b.asm.lbu(reg::T5, reg::S2, 0);
    b.asm.addiu(reg::S2, reg::S2, 1);
    b.asm.sb(reg::T5, reg::T3, 0);
    b.asm.addiu(reg::T3, reg::T3, 1);
    b.asm.addiu(reg::T4, reg::T4, -1);
    b.asm.bne(reg::T4, reg::ZERO, wr_cp);
    b.asm.nop();

    // Write page S7 back to flash.
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.mov(reg::A2, reg::S7);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_C);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();

    b.asm.lw(reg::T1, reg::SP, 40);
    b.asm.nop();
    b.asm.addu(reg::S4, reg::S4, reg::T1);
    b.asm.addu(reg::S5, reg::S5, reg::T1);
    b.asm.subu(reg::S3, reg::S3, reg::T1);
    // Update file_size if S4 > file_size.
    b.asm.lw(reg::T2, reg::S1, OFF_HANDLES + H_FILE_SIZE);
    b.asm.addiu(reg::T3, reg::ZERO, 1);
    b.asm.sw(reg::T3, reg::S1, OFF_HANDLES + H_DIRTY);
    b.asm.sltu(reg::T4, reg::T2, reg::S4);
    let wr_no_grow = b.asm.new_label();
    b.asm.beq(reg::T4, reg::ZERO, wr_no_grow);
    b.asm.nop();
    b.asm.sw(reg::S4, reg::S1, OFF_HANDLES + H_FILE_SIZE);
    b.asm.bind(wr_no_grow);

    // If more bytes remain and crossed cluster boundary ((S4 & 1023) == 0), follow/alloc next cluster!
    b.asm.blez(reg::S3, wr_done);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S4, 1023);
    b.asm.bne(reg::T0, reg::ZERO, wr_loop);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.mov(reg::A2, reg::S6);
    b.jal_reloc(sub_fat_get);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    let wr_has_next = b.asm.new_label();
    b.asm.bne(reg::V0, reg::T0, wr_has_next);
    b.asm.nop();
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.jal_reloc(sub_fat_alloc);
    b.asm.nop();
    b.asm.bltz(reg::V0, wr_done);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::SP, 36);
    b.asm.lw(reg::A0, reg::S1, OFF_HANDLES + H_PORT);
    b.asm.lw(reg::A1, reg::S1, OFF_HANDLES + H_SLOT);
    b.asm.mov(reg::A2, reg::S6);
    b.asm.lui(reg::T0, 0x8000);
    b.asm.or(reg::A3, reg::V0, reg::T0);
    b.jal_reloc(sub_fat_set);
    b.asm.nop();
    b.asm.lw(reg::S6, reg::SP, 36);
    b.asm.beq(reg::ZERO, reg::ZERO, wr_loop);
    b.asm.nop();
    b.asm.bind(wr_has_next);
    b.asm.li32(reg::T0, 0x7FFF_FFFF);
    b.asm.and(reg::S6, reg::V0, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, wr_loop);
    b.asm.nop();

    b.asm.bind(wr_done);
    b.asm.sw(reg::S4, reg::S1, OFF_HANDLES + H_POS);
    b.asm.mov(reg::V0, reg::S5);
    b.asm.beq(reg::ZERO, reg::ZERO, wr_ret);
    b.asm.nop();

    b.asm.bind(wr_bad);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_FAIL_IO);

    b.asm.bind(wr_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::S5, reg::SP, 20);
    b.asm.lw(reg::S6, reg::SP, 24);
    b.asm.lw(reg::S7, reg::SP, 28);
    b.asm.lw(reg::RA, reg::SP, 32);
    b.asm.addiu(reg::SP, reg::SP, 48);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 0Ch McGetDir($a0 = port, $a1 = slot, $a2 = pattern_path, $a3 = flags,
    //              SP+16 = maxent, SP+20 = table_buf) -> matched count (>= 0) or error
    // Populates 64-byte `sceMcTblGetDir` entries in `table_buf`.
    // Supports `flags == 0` (start new search) and `flags != 0` (continue
    // previous search from the per-port cursor stored in OFF_GETDIR_STATE).
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_getdir);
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

    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0); // port
    b.asm.mov(reg::S2, reg::A1); // slot
    b.asm.mov(reg::S3, reg::A2); // pattern path
    b.asm.sw(reg::A3, reg::SP, 44); // flags (0 = new, != 0 = continue)
    b.asm.lw(reg::S6, reg::SP, 56 + 16); // maxent
    b.asm.lw(reg::S7, reg::SP, 56 + 20); // table_buf cursor

    // Per-port continuation state pointer -> SP+40.
    b.asm.andi(reg::T0, reg::S1, 1);
    b.asm.sll(reg::T0, reg::T0, 6);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.addiu(reg::T0, reg::T0, OFF_GETDIR_STATE);
    b.asm.sw(reg::T0, reg::SP, 40);

    let gd_ret = b.asm.new_label();
    let gd_continue = b.asm.new_label();
    let gd_loop_entry = b.asm.new_label();
    b.jal_reloc(sub_ensure_card);
    b.asm.nop();
    b.asm.bltz(reg::V0, gd_ret);
    b.asm.nop();

    b.asm.lw(reg::T0, reg::SP, 44); // flags
    b.asm.nop();
    b.asm.bne(reg::T0, reg::ZERO, gd_continue);
    b.asm.nop();

    // flags == 0: start a fresh directory search.
    b.asm.lw(reg::T1, reg::SP, 40);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, GD_ACTIVE);

    // Resolve parent directory and leaf wildcard pattern.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_resolve_parent);
    b.asm.nop();
    b.asm.bltz(reg::V0, gd_ret);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::V0); // dir_cluster
    // If leaf pattern is empty (e.g. "/"), default pattern to "*".
    b.asm.lbu(reg::T0, reg::V1, 0);
    b.asm.nop();
    let gd_pat_ok = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, gd_pat_ok);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, b'*' as i16);
    b.asm.sb(reg::T0, reg::V1, 0);
    b.asm.sb(reg::ZERO, reg::V1, 1);
    b.asm.bind(gd_pat_ok);

    // Save pattern into per-port GD_PAT (up to 47 bytes + NUL) for mode=1 continuation.
    b.asm.lw(reg::T1, reg::SP, 40);
    b.asm.mov(reg::T0, reg::V1);
    b.asm.addiu(reg::T1, reg::T1, GD_PAT);
    b.asm.addiu(reg::T2, reg::ZERO, 47);
    let gd_pat_done = b.asm.new_label();
    let gd_pat_cp = b.asm.here();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T3, reg::T1, 0);
    b.asm.beq(reg::T3, reg::ZERO, gd_pat_done);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, gd_pat_cp);
    b.asm.nop();
    b.asm.sb(reg::ZERO, reg::T1, 0);
    b.asm.bind(gd_pat_done);

    // Read entry 0 ('.') to get total entry count (SP+36 and GD_TOTAL).
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S3);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::V0);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::S0, OFF_PAGE_A + 4);
    b.asm.lw(reg::T1, reg::SP, 40);
    b.asm.sw(reg::T0, reg::SP, 36); // total entries
    b.asm.sw(reg::T0, reg::T1, GD_TOTAL);
    b.asm.addiu(reg::T2, reg::ZERO, 1);
    b.asm.sw(reg::T2, reg::T1, GD_ACTIVE);
    b.asm.mov(reg::S4, reg::ZERO); // entry idx
    b.asm.mov(reg::S5, reg::ZERO); // matched count
    b.asm.beq(reg::ZERO, reg::ZERO, gd_loop_entry);
    b.asm.nop();

    // flags != 0: resume from saved per-port cursor.
    b.asm.bind(gd_continue);
    b.asm.lw(reg::T1, reg::SP, 40);
    b.asm.nop();
    b.asm.lw(reg::T2, reg::T1, GD_ACTIVE);
    b.asm.nop();
    let gd_cont_active = b.asm.new_label();
    b.asm.bne(reg::T2, reg::ZERO, gd_cont_active);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.beq(reg::ZERO, reg::ZERO, gd_ret);
    b.asm.nop();
    b.asm.bind(gd_cont_active);
    b.asm.lw(reg::S3, reg::T1, GD_CUR_CLUST);
    b.asm.lw(reg::S4, reg::T1, GD_NEXT_IDX);
    b.asm.lw(reg::T0, reg::T1, GD_TOTAL);
    b.asm.mov(reg::S5, reg::ZERO); // matched count
    b.asm.sw(reg::T0, reg::SP, 36);

    let gd_exhausted = b.asm.new_label();
    let gd_paused = b.asm.new_label();
    b.asm.bind(gd_loop_entry);
    let gd_loop = b.asm.here();
    b.asm.lw(reg::T0, reg::SP, 36);
    b.asm.nop();
    b.asm.sltu(reg::T1, reg::S4, reg::T0);
    b.asm.beq(reg::T1, reg::ZERO, gd_exhausted);
    b.asm.nop();
    b.asm.slt(reg::T1, reg::S5, reg::S6);
    b.asm.beq(reg::T1, reg::ZERO, gd_paused);
    b.asm.nop();

    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S3);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S4, 1);
    b.asm.addu(reg::A2, reg::V0, reg::T0);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();

    let gd_next = b.asm.new_label();
    b.asm.lhu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T0, 0x8000);
    b.asm.beq(reg::T0, reg::ZERO, gd_next);
    b.asm.nop();

    b.asm.lw(reg::A0, reg::SP, 40);
    b.asm.addiu(reg::A1, reg::S0, OFF_PAGE_A + 64);
    b.asm.addiu(reg::A0, reg::A0, GD_PAT);
    b.jal_reloc(sub_wildcard_match);
    b.asm.nop();
    b.asm.beq(reg::V0, reg::ZERO, gd_next);
    b.asm.nop();

    // Fill 64-byte `sceMcTblGetDir` at S7 if non-null!
    let gd_no_tbl = b.asm.new_label();
    b.asm.beq(reg::S7, reg::ZERO, gd_no_tbl);
    b.asm.nop();
    // +0..+8: created (from OFF_PAGE_A + 8..16)
    b.asm.lw(reg::T0, reg::S0, OFF_PAGE_A + 8);
    b.asm.lw(reg::T1, reg::S0, OFF_PAGE_A + 12);
    b.asm.sw(reg::T0, reg::S7, 0);
    b.asm.sw(reg::T1, reg::S7, 4);
    // +8..+16: modified (from OFF_PAGE_A + 24..32)
    b.asm.lw(reg::T0, reg::S0, OFF_PAGE_A + 24);
    b.asm.lw(reg::T1, reg::S0, OFF_PAGE_A + 28);
    b.asm.sw(reg::T0, reg::S7, 8);
    b.asm.sw(reg::T1, reg::S7, 12);
    // +16: file_size (from OFF_PAGE_A + 4)
    b.asm.lw(reg::T0, reg::S0, OFF_PAGE_A + 4);
    b.asm.lhu(reg::T1, reg::S0, OFF_PAGE_A); // attr_file (mode)
    b.asm.sw(reg::T0, reg::S7, 16);
    b.asm.sh(reg::T1, reg::S7, 20);
    b.asm.sh(reg::ZERO, reg::S7, 22);
    b.asm.sw(reg::ZERO, reg::S7, 24);
    b.asm.sw(reg::ZERO, reg::S7, 28);
    // +32..+64: name (32 bytes from OFF_PAGE_A + 64..96)
    b.asm.addiu(reg::T0, reg::S0, OFF_PAGE_A + 64);
    b.asm.addiu(reg::T1, reg::S7, 32);
    b.asm.addiu(reg::T2, reg::ZERO, 8);
    let gd_cp_n = b.asm.here();
    b.asm.lw(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 4);
    b.asm.sw(reg::T3, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 4);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, gd_cp_n);
    b.asm.nop();
    b.asm.addiu(reg::S7, reg::S7, 64);
    b.asm.bind(gd_no_tbl);
    b.asm.addiu(reg::S5, reg::S5, 1);

    b.asm.bind(gd_next);
    b.asm.addiu(reg::S4, reg::S4, 1);
    b.asm.andi(reg::T0, reg::S4, 1);
    b.asm.bne(reg::T0, reg::ZERO, gd_loop);
    b.asm.nop();
    b.asm.lw(reg::T0, reg::SP, 36);
    b.asm.nop();
    b.asm.sltu(reg::T1, reg::S4, reg::T0);
    b.asm.beq(reg::T1, reg::ZERO, gd_exhausted);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_fat_get);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.beq(reg::V0, reg::T0, gd_exhausted);
    b.asm.nop();
    b.asm.bgez(reg::V0, gd_exhausted);
    b.asm.nop();
    b.asm.li32(reg::T0, 0x7FFF_FFFF);
    b.asm.and(reg::S3, reg::V0, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, gd_loop);
    b.asm.nop();

    b.asm.bind(gd_exhausted);
    b.asm.lw(reg::T1, reg::SP, 40);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, GD_ACTIVE);
    b.asm.sw(reg::S3, reg::T1, GD_CUR_CLUST);
    b.asm.sw(reg::S4, reg::T1, GD_NEXT_IDX);
    b.asm.mov(reg::V0, reg::S5);
    b.asm.beq(reg::ZERO, reg::ZERO, gd_ret);
    b.asm.nop();

    b.asm.bind(gd_paused);
    b.asm.lw(reg::T1, reg::SP, 40);
    b.asm.nop();
    b.asm.sw(reg::S3, reg::T1, GD_CUR_CLUST);
    b.asm.sw(reg::S4, reg::T1, GD_NEXT_IDX);
    b.asm.mov(reg::V0, reg::S5);

    b.asm.bind(gd_ret);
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

    // -----------------------------------------------------------------------
    // 0Dh McDelete($a0 = port, $a1 = slot, $a2 = path, $a3 = flags) -> 0 or error
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_delete);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::RA, reg::SP, 16);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0);
    b.asm.mov(reg::S2, reg::A1);
    b.asm.mov(reg::S3, reg::A2);

    let del_ret = b.asm.new_label();
    b.jal_reloc(sub_ensure_card);
    b.asm.nop();
    b.asm.bltz(reg::V0, del_ret);
    b.asm.nop();

    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_resolve_parent);
    b.asm.nop();
    b.asm.bltz(reg::V0, del_ret);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::V0);
    b.asm.mov(reg::A3, reg::V1);
    b.jal_reloc(sub_dir_find);
    b.asm.nop();
    let del_found = b.asm.new_label();
    b.asm.bgez(reg::V0, del_found);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);
    b.asm.beq(reg::ZERO, reg::ZERO, del_ret);
    b.asm.nop();

    b.asm.bind(del_found);
    b.asm.mov(reg::S3, reg::V0); // entry flash page (data is in OFF_PAGE_A)
    b.asm.lw(reg::A2, reg::S0, OFF_PAGE_A + 16); // first_cluster
    b.asm.lhu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T0, 0x7FFF); // clear EXISTS bit
    b.asm.sh(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.sw(reg::A2, reg::SP, 20);
    // Write cleared dir entry back to flash.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    // Free FAT cluster chain.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.lw(reg::A2, reg::SP, 20);
    b.jal_reloc(sub_fat_free_chain);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);

    b.asm.bind(del_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::RA, reg::SP, 16);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 0Fh McChDir($a0 = port, $a1 = slot, $a2 = newdir, $a3 = curdir_out) -> 0 or error
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_chdir);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0);
    b.asm.mov(reg::S2, reg::A1);
    b.asm.mov(reg::S3, reg::A2);
    b.asm.mov(reg::S4, reg::A3);

    let cd_ret = b.asm.new_label();
    b.jal_reloc(sub_ensure_card);
    b.asm.nop();
    b.asm.bltz(reg::V0, cd_ret);
    b.asm.nop();

    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_resolve_parent);
    b.asm.nop();
    b.asm.bltz(reg::V0, cd_ret);
    b.asm.nop();
    b.asm.mov(reg::T8, reg::V0); // parent dir cluster
    b.asm.lbu(reg::T0, reg::V1, 0);
    b.asm.nop();
    let cd_set_cwd = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, cd_set_cwd); // "/" -> root
    b.asm.nop();
    // Find leaf directory inside parent cluster.
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::T8);
    b.asm.mov(reg::A3, reg::V1);
    b.jal_reloc(sub_dir_find);
    b.asm.nop();
    let cd_found = b.asm.new_label();
    b.asm.bgez(reg::V0, cd_found);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);
    b.asm.beq(reg::ZERO, reg::ZERO, cd_ret);
    b.asm.nop();
    b.asm.bind(cd_found);
    b.asm.lhu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.lw(reg::T8, reg::S0, OFF_PAGE_A + 16);
    b.asm.andi(reg::T0, reg::T0, 0x0020);
    b.asm.bne(reg::T0, reg::ZERO, cd_set_cwd);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);
    b.asm.beq(reg::ZERO, reg::ZERO, cd_ret);
    b.asm.nop();

    b.asm.bind(cd_set_cwd);
    b.asm.andi(reg::T0, reg::S1, 1);
    b.asm.sll(reg::T0, reg::T0, 6);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.sw(reg::T8, reg::T0, P_CWD_CLUSTER);
    let cd_no_out = b.asm.new_label();
    b.asm.beq(reg::S4, reg::ZERO, cd_no_out);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, b'/' as i16);
    b.asm.sb(reg::T0, reg::S4, 0);
    b.asm.sb(reg::ZERO, reg::S4, 1);
    b.asm.bind(cd_no_out);
    b.asm.mov(reg::V0, reg::ZERO);

    b.asm.bind(cd_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 10h McSetFileInfo($a0 = port, $a1 = slot, $a2 = name, $a3 = info_ptr, SP+16 = flags)
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_setinfo);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0);
    b.asm.mov(reg::S2, reg::A1);
    b.asm.mov(reg::S3, reg::A2);
    b.asm.mov(reg::S4, reg::A3);

    let si_ret = b.asm.new_label();
    b.jal_reloc(sub_ensure_card);
    b.asm.nop();
    b.asm.bltz(reg::V0, si_ret);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_resolve_parent);
    b.asm.nop();
    b.asm.bltz(reg::V0, si_ret);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::V0);
    b.asm.mov(reg::A3, reg::V1);
    b.jal_reloc(sub_dir_find);
    b.asm.nop();
    let si_found = b.asm.new_label();
    b.asm.bgez(reg::V0, si_found);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);
    b.asm.beq(reg::ZERO, reg::ZERO, si_ret);
    b.asm.nop();

    b.asm.bind(si_found);
    b.asm.mov(reg::S3, reg::V0); // entry page
    b.asm.lw(reg::T8, reg::SP, 32 + 16); // flags
    let si_no_info = b.asm.new_label();
    b.asm.beq(reg::S4, reg::ZERO, si_no_info);
    b.asm.nop();
    // bit 0: created (+0..+8 -> page +8..+16)
    b.asm.andi(reg::T0, reg::T8, 1);
    let si_chk2 = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, si_chk2);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S4, 0);
    b.asm.lw(reg::T2, reg::S4, 4);
    b.asm.sw(reg::T1, reg::S0, OFF_PAGE_A + 8);
    b.asm.sw(reg::T2, reg::S0, OFF_PAGE_A + 12);
    // bit 1: modified (+8..+16 -> page +24..+32)
    b.asm.bind(si_chk2);
    b.asm.andi(reg::T0, reg::T8, 2);
    let si_chk4 = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, si_chk4);
    b.asm.nop();
    b.asm.lw(reg::T1, reg::S4, 8);
    b.asm.lw(reg::T2, reg::S4, 12);
    b.asm.sw(reg::T1, reg::S0, OFF_PAGE_A + 24);
    b.asm.sw(reg::T2, reg::S0, OFF_PAGE_A + 28);
    // bit 2: attr_file (+20 -> page +0, preserve EXISTS/FILE/DIR bits)
    b.asm.bind(si_chk4);
    b.asm.andi(reg::T0, reg::T8, 4);
    let si_chk10 = b.asm.new_label();
    b.asm.beq(reg::T0, reg::ZERO, si_chk10);
    b.asm.nop();
    b.asm.lhu(reg::T1, reg::S4, 20);
    b.asm.lhu(reg::T2, reg::S0, OFF_PAGE_A);
    b.asm.nop();
    b.asm.andi(reg::T2, reg::T2, 0x8030);
    b.asm.andi(reg::T1, reg::T1, 0x7FCF);
    b.asm.or(reg::T1, reg::T1, reg::T2);
    b.asm.sh(reg::T1, reg::S0, OFF_PAGE_A);
    // bit 4 (0x10): rename via sceMcRename (name[32] at info+32 -> page+64..+96)
    b.asm.bind(si_chk10);
    b.asm.andi(reg::T0, reg::T8, 0x10);
    b.asm.beq(reg::T0, reg::ZERO, si_no_info);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::S4, 32);
    b.asm.addiu(reg::T2, reg::S0, OFF_PAGE_A + 64);
    b.asm.addiu(reg::T3, reg::ZERO, 32);
    let si_rn_cp = b.asm.here();
    b.asm.lbu(reg::T4, reg::T1, 0);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.sb(reg::T4, reg::T2, 0);
    b.asm.addiu(reg::T2, reg::T2, 1);
    b.asm.addiu(reg::T3, reg::T3, -1);
    b.asm.bne(reg::T3, reg::ZERO, si_rn_cp);
    b.asm.nop();

    b.asm.bind(si_no_info);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);

    b.asm.bind(si_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 26h McGetEntSpace($a0 = port, $a1 = slot, $a2 = path) -> free entry slots
    // Resolves `path` to an existing directory (returning MC_RES_NO_ENTRY -4 if
    // missing or not a directory) and counts reusable/free entry slots inside
    // its allocated clusters (deleted entries + odd-length trailing slot).
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_get_ent_space);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::S5, reg::SP, 20);
    b.asm.sw(reg::S6, reg::SP, 24);
    b.asm.sw(reg::RA, reg::SP, 28);

    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0); // port
    b.asm.mov(reg::S2, reg::A1); // slot
    b.asm.mov(reg::S3, reg::A2); // path

    let ges_ret = b.asm.new_label();
    let ges_no_entry = b.asm.new_label();
    let ges_have_dir = b.asm.new_label();
    b.jal_reloc(sub_ensure_card);
    b.asm.nop();
    b.asm.bltz(reg::V0, ges_ret);
    b.asm.nop();

    // Null or empty path targets the port's root directory.
    let ges_use_root = b.asm.new_label();
    b.asm.beq(reg::S3, reg::ZERO, ges_use_root);
    b.asm.nop();
    b.asm.lbu(reg::T0, reg::S3, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, ges_use_root);
    b.asm.nop();

    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_resolve_parent);
    b.asm.nop();
    b.asm.bltz(reg::V0, ges_ret);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::V0); // parent_dir_cluster

    // Empty leaf (e.g. "/") or "." refers directly to parent_dir_cluster.
    b.asm.lbu(reg::T0, reg::V1, 0);
    b.asm.nop();
    b.asm.beq(reg::T0, reg::ZERO, ges_have_dir);
    b.asm.nop();
    b.asm.addiu(reg::T1, reg::ZERO, b'.' as i16);
    let ges_lookup_leaf = b.asm.new_label();
    b.asm.bne(reg::T0, reg::T1, ges_lookup_leaf);
    b.asm.nop();
    b.asm.lbu(reg::T2, reg::V1, 1);
    b.asm.nop();
    b.asm.beq(reg::T2, reg::ZERO, ges_have_dir);
    b.asm.nop();

    b.asm.bind(ges_lookup_leaf);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.asm.mov(reg::A3, reg::V1);
    b.jal_reloc(sub_dir_find);
    b.asm.nop();
    b.asm.bltz(reg::V0, ges_no_entry);
    b.asm.nop();
    // Verify entry is a directory (mode & 0x0020 != 0) and take its cluster.
    b.asm.lhu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.lw(reg::S3, reg::S0, OFF_PAGE_A + 16);
    b.asm.andi(reg::T0, reg::T0, 0x0020);
    b.asm.beq(reg::T0, reg::ZERO, ges_no_entry);
    b.asm.nop();
    b.asm.beq(reg::ZERO, reg::ZERO, ges_have_dir);
    b.asm.nop();

    b.asm.bind(ges_use_root);
    b.asm.andi(reg::T0, reg::S1, 1);
    b.asm.sll(reg::T0, reg::T0, 6);
    b.asm.addu(reg::T0, reg::S0, reg::T0);
    b.asm.lw(reg::S3, reg::T0, P_ROOT_CLUSTER);
    b.asm.nop();

    // Count free/reusable entry slots inside target directory S3.
    b.asm.bind(ges_have_dir);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S3);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::V0);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.lw(reg::S5, reg::S0, OFF_PAGE_A + 4); // total entries
    b.asm.mov(reg::S4, reg::ZERO); // idx
    b.asm.andi(reg::S6, reg::S5, 1); // +1 if last cluster has an unused odd slot

    let ges_done = b.asm.new_label();
    let ges_scan = b.asm.here();
    b.asm.sltu(reg::T0, reg::S4, reg::S5);
    b.asm.beq(reg::T0, reg::ZERO, ges_done);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S3);
    b.jal_reloc(sub_cluster_page);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::S4, 1);
    b.asm.addu(reg::A2, reg::V0, reg::T0);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_read_page);
    b.asm.nop();
    b.asm.lhu(reg::T0, reg::S0, OFF_PAGE_A);
    b.asm.nop();
    b.asm.andi(reg::T0, reg::T0, 0x8000);
    let ges_next = b.asm.new_label();
    b.asm.bne(reg::T0, reg::ZERO, ges_next);
    b.asm.nop();
    b.asm.addiu(reg::S6, reg::S6, 1); // deleted entry slot is reusable
    b.asm.bind(ges_next);
    b.asm.addiu(reg::S4, reg::S4, 1);
    b.asm.andi(reg::T0, reg::S4, 1);
    b.asm.bne(reg::T0, reg::ZERO, ges_scan);
    b.asm.nop();
    b.asm.sltu(reg::T0, reg::S4, reg::S5);
    b.asm.beq(reg::T0, reg::ZERO, ges_done);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_fat_get);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, -1);
    b.asm.beq(reg::V0, reg::T0, ges_done);
    b.asm.nop();
    b.asm.bgez(reg::V0, ges_done);
    b.asm.nop();
    b.asm.li32(reg::T0, 0x7FFF_FFFF);
    b.asm.and(reg::S3, reg::V0, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, ges_scan);
    b.asm.nop();

    b.asm.bind(ges_done);
    b.asm.mov(reg::V0, reg::S6);
    b.asm.beq(reg::ZERO, reg::ZERO, ges_ret);
    b.asm.nop();

    b.asm.bind(ges_no_entry);
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);

    b.asm.bind(ges_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::S5, reg::SP, 20);
    b.asm.lw(reg::S6, reg::SP, 24);
    b.asm.lw(reg::RA, reg::SP, 28);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 28h McRename($a0 = port, $a1 = slot, $a2 = old_path, $a3 = new_name) -> 0 or error
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_rename);
    b.asm.addiu(reg::SP, reg::SP, -32);
    b.asm.sw(reg::S0, reg::SP, 0);
    b.asm.sw(reg::S1, reg::SP, 4);
    b.asm.sw(reg::S2, reg::SP, 8);
    b.asm.sw(reg::S3, reg::SP, 12);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.asm.sw(reg::RA, reg::SP, 20);
    b.asm.lw(reg::S0, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.mov(reg::S1, reg::A0);
    b.asm.mov(reg::S2, reg::A1);
    b.asm.mov(reg::S3, reg::A2);
    b.asm.mov(reg::S4, reg::A3);

    let rn_ret = b.asm.new_label();
    b.jal_reloc(sub_ensure_card);
    b.asm.nop();
    b.asm.bltz(reg::V0, rn_ret);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.jal_reloc(sub_resolve_parent);
    b.asm.nop();
    b.asm.bltz(reg::V0, rn_ret);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::V0);
    b.asm.mov(reg::A3, reg::V1);
    b.jal_reloc(sub_dir_find);
    b.asm.nop();
    let rn_found = b.asm.new_label();
    b.asm.bgez(reg::V0, rn_found);
    b.asm.nop();
    b.asm.addiu(reg::V0, reg::ZERO, MC_RES_NO_ENTRY);
    b.asm.beq(reg::ZERO, reg::ZERO, rn_ret);
    b.asm.nop();

    b.asm.bind(rn_found);
    b.asm.mov(reg::S3, reg::V0);
    // Clear 32-byte name slot at OFF_PAGE_A + 64 and copy new_name (up to 31 chars).
    b.asm.addiu(reg::A0, reg::S0, OFF_PAGE_A + 64);
    b.asm.addiu(reg::A1, reg::ZERO, 32);
    b.jal_reloc(sub_zero_buf);
    b.asm.nop();
    b.asm.mov(reg::T0, reg::S4);
    b.asm.addiu(reg::T1, reg::S0, OFF_PAGE_A + 64);
    b.asm.addiu(reg::T2, reg::ZERO, 31);
    let rn_cp = b.asm.here();
    let rn_cp_done = b.asm.new_label();
    b.asm.lbu(reg::T3, reg::T0, 0);
    b.asm.addiu(reg::T0, reg::T0, 1);
    b.asm.sb(reg::T3, reg::T1, 0);
    b.asm.beq(reg::T3, reg::ZERO, rn_cp_done);
    b.asm.addiu(reg::T1, reg::T1, 1);
    b.asm.addiu(reg::T2, reg::T2, -1);
    b.asm.bne(reg::T2, reg::ZERO, rn_cp);
    b.asm.nop();
    b.asm.bind(rn_cp_done);
    b.asm.mov(reg::A0, reg::S1);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.mov(reg::A2, reg::S3);
    b.asm.addiu(reg::A3, reg::S0, OFF_PAGE_A);
    b.jal_reloc(lbl_write_page);
    b.asm.nop();
    b.asm.mov(reg::V0, reg::ZERO);

    b.asm.bind(rn_ret);
    b.asm.lw(reg::S0, reg::SP, 0);
    b.asm.lw(reg::S1, reg::SP, 4);
    b.asm.lw(reg::S2, reg::SP, 8);
    b.asm.lw(reg::S3, reg::SP, 12);
    b.asm.lw(reg::S4, reg::SP, 16);
    b.asm.lw(reg::RA, reg::SP, 20);
    b.asm.addiu(reg::SP, reg::SP, 32);
    b.asm.jr(reg::RA);
    b.asm.nop();

    b.finish_elf(lbl_start)
}

/// Builds the `rom0:MCSERV` relocatable ELF32 IRX implementing the `80000400h`
/// SIF RPC memory card server (`libmc` v1 `0xFE / 0x01..0x13` and `xmcserv`
/// `0x70..0x82` aliases, plus legacy `fno = 0` probe for unit tests).
#[must_use]
pub fn build_mcserv_irx() -> Vec<u8> {
    let mut b = IrxBuilder::new();
    let lbl_start = b.asm.new_label();
    let lbl_rpc = b.asm.new_label();

    let sm_stubs = b.emit_import_table(EXPORT_NAME_SYSMEM, 0x0101, &[0x04]);
    let imp_alloc = sm_stubs[0];
    let sc_stubs = b.emit_import_table(EXPORT_NAME_SIFCMD, 0x0101, &[0x11, 0x17]);
    let imp_reg_rpc = sc_stubs[0];
    let imp_get_other = sc_stubs[1];
    let sf_stubs = b.emit_import_table(EXPORT_NAME_SIFMAN, 0x0101, &[0x07]);
    let imp_sif_set_dma = sf_stubs[0];
    let mc_stubs = b.emit_import_table(
        EXPORT_NAME_MCMAN,
        0x0101,
        &[
            0x05, // [0] McDetectCard
            0x06, // [1] McOpen
            0x07, // [2] McClose
            0x08, // [3] McRead
            0x09, // [4] McWrite
            0x0A, // [5] McSeek
            0x0B, // [6] McFormat
            0x0C, // [7] McGetDir
            0x0D, // [8] McDelete
            0x0E, // [9] McFlush
            0x0F, // [10] McChDir
            0x10, // [11] McSetFileInfo
            0x24, // [12] McGetInfo
            0x25, // [13] McUnformat
            0x26, // [14] McGetEntSpace
            0x27, // [15] McGetMcType
            0x28, // [16] McRename
        ],
    );
    let imp_mc_detect = mc_stubs[0];
    let imp_mc_open = mc_stubs[1];
    let imp_mc_close = mc_stubs[2];
    let imp_mc_read = mc_stubs[3];
    let imp_mc_write = mc_stubs[4];
    let imp_mc_seek = mc_stubs[5];
    let imp_mc_format = mc_stubs[6];
    let imp_mc_getdir = mc_stubs[7];
    let imp_mc_delete = mc_stubs[8];
    let imp_mc_flush = mc_stubs[9];
    let imp_mc_chdir = mc_stubs[10];
    let imp_mc_setinfo = mc_stubs[11];
    let imp_mc_getinfo = mc_stubs[12];
    let imp_mc_unformat = mc_stubs[13];
    let imp_mc_entspace = mc_stubs[14];
    let imp_mc_type = mc_stubs[15];
    let imp_mc_rename = mc_stubs[16];

    // Allocated buffer layout (`0x2800` = 10 KB via SYSMEM):
    // +0x0000..+0x00FF: SifRpcServerData (256 B)
    // +0x0100..+0x08FF: 2048 B RPC send/recv buffer (fits 1044 B mcNameParam_t!)
    // +0x0900..+0x09BF: 192 B mcEndParam_t (0xC0 bytes; format at +0x08 and +0x90, src2 at +0x50)
    // +0x09C0..+0x09FF: SifDmaTransfer (16 B) + SifRpcReceiveData (32 B)
    // +0x0A00..+0x27FF: 7680 B data staging buffer (for mcRead, mcWrite, mcGetDir, curdir)
    const RPC_BUF_SIZE: i16 = 0x2800;
    const OFF_END_PARAM: i16 = 0x0800; // relative to rpc_buf (+0x0100) -> +0x0900 (192 B)
    const OFF_DMA_DESC: i16 = 0x08C0; // relative to rpc_buf -> +0x09C0 (16 B)
    const OFF_RDATA: i16 = 0x08E0; // relative to rpc_buf -> +0x09E0 (SifRpcReceiveData)
    const OFF_STAGE: i16 = 0x0900; // relative to rpc_buf -> +0x0A00 (7680 B; 4096 B chunk)
    const STAGE_CHUNK: i16 = 4096;

    // 00h _start: allocate 10 KB and register SID_MCSERV (80000400h).
    b.asm.bind(lbl_start);
    b.asm.addiu(reg::SP, reg::SP, -40);
    b.asm.sw(reg::S0, reg::SP, 32);
    b.asm.sw(reg::RA, reg::SP, 36);
    b.asm.mov(reg::A0, reg::ZERO);
    b.asm.addiu(reg::A1, reg::ZERO, RPC_BUF_SIZE);
    b.asm.mov(reg::A2, reg::ZERO);
    b.jal_reloc(imp_alloc);
    b.asm.nop();
    let done = b.asm.new_label();
    b.asm.beq(reg::V0, reg::ZERO, done);
    b.asm.nop();
    b.asm.mov(reg::S0, reg::V0);
    b.asm.mov(reg::A0, reg::S0);
    b.asm.li32(reg::A1, SID_MCSERV);
    b.la_reloc(reg::A2, lbl_rpc);
    b.asm.addiu(reg::A3, reg::S0, 0x100);
    b.asm.sw(reg::ZERO, reg::SP, 16);
    b.asm.sw(reg::ZERO, reg::SP, 20);
    b.asm.sw(reg::ZERO, reg::SP, 24);
    b.jal_reloc(imp_reg_rpc);
    b.asm.nop();
    b.asm.bind(done);
    b.asm.mov(reg::V0, reg::ZERO);
    b.asm.lw(reg::S0, reg::SP, 32);
    b.asm.lw(reg::RA, reg::SP, 36);
    b.asm.addiu(reg::SP, reg::SP, 40);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // Helper: DMA `size` bytes from IOP `src` ($a0) to EE `dst` ($a1), size in $a2 (`attr = 0`).
    let sub_dma_to_ee = b.asm.new_label();
    b.asm.bind(sub_dma_to_ee);
    b.asm.addiu(reg::SP, reg::SP, -16);
    b.asm.sw(reg::RA, reg::SP, 0);
    let dte_skip = b.asm.new_label();
    b.asm.beq(reg::A1, reg::ZERO, dte_skip);
    b.asm.nop();
    b.asm.blez(reg::A2, dte_skip);
    b.asm.nop();
    b.asm.sw(reg::A0, reg::S0, OFF_DMA_DESC);
    b.asm.sw(reg::A1, reg::S0, OFF_DMA_DESC + 4);
    b.asm.sw(reg::A2, reg::S0, OFF_DMA_DESC + 8);
    b.asm.sw(reg::ZERO, reg::S0, OFF_DMA_DESC + 12); // attr = 0 (cnt)
    b.asm.addiu(reg::A0, reg::S0, OFF_DMA_DESC);
    b.asm.addiu(reg::A1, reg::ZERO, 1);
    b.jal_reloc(imp_sif_set_dma);
    b.asm.nop();
    emit_wait_sif0_idle(&mut b.asm);
    b.asm.bind(dte_skip);
    b.asm.lw(reg::RA, reg::SP, 0);
    b.asm.addiu(reg::SP, reg::SP, 16);
    b.asm.jr(reg::RA);
    b.asm.nop();

    // -----------------------------------------------------------------------
    // 80000400h MCSERV RPC dispatcher: $a0 = fno, $a1 = buf, $a2 = send_size
    // -----------------------------------------------------------------------
    b.asm.bind(lbl_rpc);
    b.asm.addiu(reg::SP, reg::SP, -56);
    b.asm.sw(reg::S0, reg::SP, 24);
    b.asm.sw(reg::S1, reg::SP, 28);
    b.asm.sw(reg::S2, reg::SP, 32);
    b.asm.sw(reg::S3, reg::SP, 36);
    b.asm.sw(reg::S4, reg::SP, 40);
    b.asm.sw(reg::S5, reg::SP, 44);
    b.asm.sw(reg::S6, reg::SP, 48);
    b.asm.sw(reg::RA, reg::SP, 52);

    b.asm.mov(reg::S0, reg::A1); // rpc_buf
    b.asm.mov(reg::S1, reg::A0); // fno

    let h_legacy0 = b.asm.new_label();
    let h_init = b.asm.new_label();
    let h_getinfo = b.asm.new_label();
    let h_open = b.asm.new_label();
    let h_close = b.asm.new_label();
    let h_seek = b.asm.new_label();
    let h_read = b.asm.new_label();
    let h_read64 = b.asm.new_label();
    let h_write = b.asm.new_label();
    let h_flush = b.asm.new_label();
    let h_mkdir = b.asm.new_label();
    let h_chdir = b.asm.new_label();
    let h_getdir = b.asm.new_label();
    let h_setinfo = b.asm.new_label();
    let h_delete = b.asm.new_label();
    let h_format = b.asm.new_label();
    let h_unformat = b.asm.new_label();
    let h_entspace = b.asm.new_label();
    let h_rename = b.asm.new_label();
    let h_slotmax = b.asm.new_label();
    let h_ok0 = b.asm.new_label();
    let h_ret = b.asm.new_label();

    // Dispatch table matching Sony SDK MCSERV (`0xFE, 0x01..0x16`) and XMCSERV (`0x70..0x82`).
    let cases: &[(i16, crate::mips::Label)] = &[
        (0x00, h_legacy0),
        (0xFE, h_init),
        (0x70, h_init),
        (0x01, h_getinfo),
        (0x78, h_getinfo),
        (0x02, h_open),
        (0x71, h_open),
        (0x03, h_close),
        (0x72, h_close),
        (0x04, h_seek),
        (0x75, h_seek),
        (0x05, h_read),
        (0x73, h_read),
        (0x16, h_read64),
        (0x06, h_write),
        (0x74, h_write),
        (0x0A, h_flush),
        (0x7A, h_flush),
        (0x0B, h_mkdir),
        (0x0C, h_chdir),
        (0x7B, h_chdir),
        (0x0D, h_getdir),
        (0x76, h_getdir),
        (0x0E, h_setinfo),
        (0x7C, h_setinfo),
        (0x0F, h_delete),
        (0x79, h_delete),
        (0x10, h_format),
        (0x77, h_format),
        (0x11, h_unformat),
        (0x80, h_unformat),
        (0x12, h_entspace),
        (0x81, h_entspace),
        (0x13, h_rename),
        (0x82, h_rename),
        (0x15, h_slotmax),
    ];
    for &(fno, target) in cases {
        b.asm.addiu(reg::T0, reg::ZERO, fno);
        b.asm.beq(reg::S1, reg::T0, target);
        b.asm.nop();
    }
    b.asm.beq(reg::ZERO, reg::ZERO, h_ok0);
    b.asm.nop();

    // fno = 0x00: legacy unit-test probe `{ port, slot } -> [detect, type]`.
    b.asm.bind(h_legacy0);
    b.asm.lw(reg::S2, reg::S0, 0);
    b.asm.lw(reg::S3, reg::S0, 4);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::S3);
    b.jal_reloc(imp_mc_detect);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::S3);
    b.jal_reloc(imp_mc_type);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 4);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0xFE / 0x70: mcInit -> `[0, 0x0220, 0x0220]` (satisfies SDK 1.x..3.x version checks).
    // Resets per-port P_SEEN and McGetDir cursor so a fresh mcInit always observes
    // initial card-change detection cleanly.
    b.asm.bind(h_init);
    b.asm.lw(reg::T1, reg::ZERO, STATE_MC_STATE_PTR);
    b.asm.nop();
    let init_no_ws = b.asm.new_label();
    b.asm.beq(reg::T1, reg::ZERO, init_no_ws);
    b.asm.nop();
    b.asm.sw(reg::ZERO, reg::T1, P_SEEN);
    b.asm.sw(reg::ZERO, reg::T1, 64 + P_SEEN);
    b.asm.sw(reg::ZERO, reg::T1, OFF_GETDIR_STATE + GD_ACTIVE);
    b.asm.sw(reg::ZERO, reg::T1, OFF_GETDIR_STATE + 64 + GD_ACTIVE);
    b.asm.bind(init_no_ws);
    b.asm.sw(reg::ZERO, reg::S0, 0);
    b.asm.addiu(reg::T0, reg::ZERO, 0x0220);
    b.asm.sw(reg::T0, reg::S0, 4);
    b.asm.sw(reg::T0, reg::S0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x01 / 0x78: mcGetInfo (mcDescParam_t: port=+4, slot=+8, param=+28).
    // Calls MCMAN::McGetInfo, populates 192-byte mcEndParam_t (type=+0, free=+4,
    // format=+8 for xmcserv, format=+48/+0x30 for 64-byte early mcEndParam_t,
    // and format=+144/+0x90 for SDK 2.x/3.x mcserv, res=+12),
    // DMAs 192 bytes to EE `param` if non-null, and returns `[res, type, free]`.
    b.asm.bind(h_getinfo);
    for off in (0..192i16).step_by(4) {
        b.asm.sw(reg::ZERO, reg::S0, OFF_END_PARAM + off);
    }
    b.asm.lw(reg::A0, reg::S0, 4); // port
    b.asm.lw(reg::A1, reg::S0, 8); // slot
    b.asm.lw(reg::S2, reg::S0, 28); // EE param ptr (mcEndParam_t)
    b.asm.addiu(reg::A2, reg::S0, OFF_END_PARAM);
    b.jal_reloc(imp_mc_getinfo);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::V0); // res
    b.asm.lw(reg::T2, reg::S0, OFF_END_PARAM + 8); // format (0 or 1)
    b.asm.nop();
    b.asm.sw(reg::T2, reg::S0, OFF_END_PARAM + 48); // format at +0x30 for 64-byte mcEndParam_t
    b.asm.sw(reg::T2, reg::S0, OFF_END_PARAM + 144); // format at +0x90 for SDK 2.x/3.x mcserv
    b.asm.sw(reg::S3, reg::S0, OFF_END_PARAM + 12);
    b.asm.addiu(reg::A0, reg::S0, OFF_END_PARAM);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::ZERO, 192);
    b.jal_reloc(sub_dma_to_ee);
    b.asm.nop();
    b.asm.sw(reg::S3, reg::S0, 0);
    b.asm.lw(reg::T0, reg::S0, OFF_END_PARAM);
    b.asm.lw(reg::T1, reg::S0, OFF_END_PARAM + 4);
    b.asm.sw(reg::T0, reg::S0, 4);
    b.asm.sw(reg::T1, reg::S0, 8);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x02 / 0x71: mcOpen (mcNameParam_t: port=+0, slot=+4, flags=+8, name=+20).
    b.asm.bind(h_open);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.lw(reg::A1, reg::S0, 4);
    b.asm.addiu(reg::A2, reg::S0, 20);
    b.asm.lw(reg::A3, reg::S0, 8);
    b.asm.nop();
    b.jal_reloc(imp_mc_open);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x03 / 0x72: mcClose (mcDescParam_t: fd=+0).
    b.asm.bind(h_close);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_mc_close);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x04 / 0x75: mcSeek (mcDescParam_t: fd=+0, offset=+16, origin=+20).
    b.asm.bind(h_seek);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.lw(reg::A1, reg::S0, 16);
    b.asm.lw(reg::A2, reg::S0, 20);
    b.asm.nop();
    b.jal_reloc(imp_mc_seek);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x05 / 0x73: mcRead (16-byte DMA alignment),
    // fno = 0x16: mcReadFixAlign / mcRead2 (64-byte EE D-cache line alignment,
    // used by SDK 2.x/3.x `libmc` when `mcserv` reports version >= 0x020A).
    // Both use `mcDescParam_t` (`fd=+0, size=+12, buffer=+24, param=+28`) and
    // return leading/trailing unaligned fragments via 192-byte `mcEndParam_t`
    // (`size1=+0, size2=+4, dest1=+8, dest2=+12, src1[64]=+16, src2[64]=+80`).
    for (entry_lbl, align) in [(h_read, 16i16), (h_read64, 64i16)] {
        let align_mask = align - 1;
        b.asm.bind(entry_lbl);
        b.asm.lw(reg::S2, reg::S0, 0); // fd
        b.asm.lw(reg::S3, reg::S0, 12); // remaining size
        b.asm.lw(reg::S4, reg::S0, 24); // ee_buf
        b.asm.lw(reg::S5, reg::S0, 28); // ee_param (mcEndParam_t)
        b.asm.mov(reg::S6, reg::ZERO); // total read
        // Zero 192-byte mcEndParam_t at OFF_END_PARAM.
        for off in (0..192i16).step_by(4) {
            b.asm.sw(reg::ZERO, reg::S0, OFF_END_PARAM + off);
        }

        // 1. Leading unaligned bytes: size1 = (align - (ee_buf & mask)) & mask, clamped to S3.
        b.asm.andi(reg::T0, reg::S4, align_mask as u16);
        let mrd_aligned = b.asm.new_label();
        let mrd_finish = b.asm.new_label();
        b.asm.beq(reg::T0, reg::ZERO, mrd_aligned);
        b.asm.nop();
        b.asm.blez(reg::S3, mrd_aligned);
        b.asm.nop();
        b.asm.addiu(reg::T1, reg::ZERO, align);
        b.asm.subu(reg::T1, reg::T1, reg::T0); // align - (ee_buf & mask)
        b.asm.sltu(reg::T2, reg::S3, reg::T1);
        let mrd_s1_ok = b.asm.new_label();
        b.asm.beq(reg::T2, reg::ZERO, mrd_s1_ok);
        b.asm.nop();
        b.asm.mov(reg::T1, reg::S3);
        b.asm.bind(mrd_s1_ok);
        b.asm.sw(reg::T1, reg::SP, 16); // requested leading length
        b.asm.mov(reg::A0, reg::S2);
        b.asm.addiu(reg::A1, reg::S0, OFF_END_PARAM + 16); // src1[64]
        b.asm.mov(reg::A2, reg::T1);
        b.jal_reloc(imp_mc_read);
        b.asm.nop();
        let mrd_s1_nonneg = b.asm.new_label();
        b.asm.bgez(reg::V0, mrd_s1_nonneg);
        b.asm.nop();
        b.asm.mov(reg::S6, reg::V0); // propagate negative error
        b.asm.beq(reg::ZERO, reg::ZERO, mrd_finish);
        b.asm.nop();
        b.asm.bind(mrd_s1_nonneg);
        b.asm.beq(reg::V0, reg::ZERO, mrd_finish);
        b.asm.nop();
        b.asm.sw(reg::V0, reg::S0, OFF_END_PARAM); // size1
        b.asm.sw(reg::S4, reg::S0, OFF_END_PARAM + 8); // dest1
        b.asm.addu(reg::S6, reg::S6, reg::V0);
        b.asm.addu(reg::S4, reg::S4, reg::V0);
        b.asm.subu(reg::S3, reg::S3, reg::V0);
        // Short read before reaching the aligned boundary: stop now.
        b.asm.lw(reg::T1, reg::SP, 16);
        b.asm.nop();
        b.asm.bne(reg::V0, reg::T1, mrd_finish);
        b.asm.nop();

        // 2. `align`-byte aligned bulk chunks (up to 4096 B each) DMA'd directly to EE `S4`.
        b.asm.bind(mrd_aligned);
        let mrd_tail = b.asm.new_label();
        let mrd_bulk = b.asm.here();
        b.asm.sltiu(reg::T0, reg::S3, align);
        b.asm.bne(reg::T0, reg::ZERO, mrd_tail);
        b.asm.nop();
        // chunk = min(S3 & !mask, STAGE_CHUNK).
        b.asm.addiu(reg::T1, reg::ZERO, !align_mask);
        b.asm.and(reg::T1, reg::S3, reg::T1);
        b.asm.sltiu(reg::T2, reg::T1, STAGE_CHUNK);
        let mrd_bk_ok = b.asm.new_label();
        b.asm.bne(reg::T2, reg::ZERO, mrd_bk_ok);
        b.asm.nop();
        b.asm.addiu(reg::T1, reg::ZERO, STAGE_CHUNK);
        b.asm.bind(mrd_bk_ok);
        b.asm.mov(reg::A0, reg::S2);
        b.asm.addiu(reg::A1, reg::S0, OFF_STAGE);
        b.asm.mov(reg::A2, reg::T1);
        b.jal_reloc(imp_mc_read);
        b.asm.nop();
        let mrd_bk_nonneg = b.asm.new_label();
        b.asm.bgez(reg::V0, mrd_bk_nonneg);
        b.asm.nop();
        b.asm.bne(reg::S6, reg::ZERO, mrd_finish);
        b.asm.nop();
        b.asm.mov(reg::S6, reg::V0);
        b.asm.beq(reg::ZERO, reg::ZERO, mrd_finish);
        b.asm.nop();
        b.asm.bind(mrd_bk_nonneg);
        b.asm.beq(reg::V0, reg::ZERO, mrd_finish);
        b.asm.nop();
        b.asm.sw(reg::V0, reg::SP, 16); // actual read bytes
        // Aligned portion = V0 & !mask, trailing = V0 & mask.
        b.asm.addiu(reg::T2, reg::ZERO, !align_mask);
        b.asm.and(reg::T3, reg::V0, reg::T2);
        let mrd_no_dma = b.asm.new_label();
        b.asm.beq(reg::T3, reg::ZERO, mrd_no_dma);
        b.asm.nop();
        b.asm.addiu(reg::A0, reg::S0, OFF_STAGE);
        b.asm.mov(reg::A1, reg::S4);
        b.asm.mov(reg::A2, reg::T3);
        b.jal_reloc(sub_dma_to_ee);
        b.asm.nop();
        b.asm.bind(mrd_no_dma);
        b.asm.lw(reg::T0, reg::SP, 16); // V0
        b.asm.addiu(reg::T2, reg::ZERO, !align_mask);
        b.asm.and(reg::T3, reg::T0, reg::T2); // aligned
        b.asm.andi(reg::T4, reg::T0, align_mask as u16); // short-read tail
        b.asm.addu(reg::S4, reg::S4, reg::T3);
        b.asm.addu(reg::S6, reg::S6, reg::T0);
        b.asm.subu(reg::S3, reg::S3, reg::T0);
        b.asm.beq(reg::T4, reg::ZERO, mrd_bulk);
        b.asm.nop();
        // Copy short-read tail into src2[64] (+80) and stop.
        b.asm.sw(reg::T4, reg::S0, OFF_END_PARAM + 4); // size2
        b.asm.sw(reg::S4, reg::S0, OFF_END_PARAM + 12); // dest2
        b.asm.addu(reg::T5, reg::S0, reg::T3);
        b.asm.addiu(reg::T5, reg::T5, OFF_STAGE);
        b.asm.addiu(reg::T6, reg::S0, OFF_END_PARAM + 80);
        let mrd_st = b.asm.here();
        b.asm.lbu(reg::T7, reg::T5, 0);
        b.asm.addiu(reg::T5, reg::T5, 1);
        b.asm.sb(reg::T7, reg::T6, 0);
        b.asm.addiu(reg::T6, reg::T6, 1);
        b.asm.addiu(reg::T4, reg::T4, -1);
        b.asm.bne(reg::T4, reg::ZERO, mrd_st);
        b.asm.nop();
        b.asm.beq(reg::ZERO, reg::ZERO, mrd_finish);
        b.asm.nop();

        // 3. Remaining 1..(align-1) tail bytes -> src2[64] (+80).
        b.asm.bind(mrd_tail);
        b.asm.blez(reg::S3, mrd_finish);
        b.asm.nop();
        b.asm.mov(reg::A0, reg::S2);
        b.asm.addiu(reg::A1, reg::S0, OFF_END_PARAM + 80);
        b.asm.mov(reg::A2, reg::S3);
        b.jal_reloc(imp_mc_read);
        b.asm.nop();
        let mrd_tl_nonneg = b.asm.new_label();
        b.asm.bgez(reg::V0, mrd_tl_nonneg);
        b.asm.nop();
        b.asm.bne(reg::S6, reg::ZERO, mrd_finish);
        b.asm.nop();
        b.asm.mov(reg::S6, reg::V0);
        b.asm.beq(reg::ZERO, reg::ZERO, mrd_finish);
        b.asm.nop();
        b.asm.bind(mrd_tl_nonneg);
        b.asm.beq(reg::V0, reg::ZERO, mrd_finish);
        b.asm.nop();
        b.asm.sw(reg::V0, reg::S0, OFF_END_PARAM + 4); // size2
        b.asm.sw(reg::S4, reg::S0, OFF_END_PARAM + 12); // dest2
        b.asm.addu(reg::S6, reg::S6, reg::V0);

        b.asm.bind(mrd_finish);
        // DMA 192-byte mcEndParam_t to EE `S5` if non-null.
        b.asm.addiu(reg::A0, reg::S0, OFF_END_PARAM);
        b.asm.mov(reg::A1, reg::S5);
        b.asm.addiu(reg::A2, reg::ZERO, 192);
        b.jal_reloc(sub_dma_to_ee);
        b.asm.nop();
        b.asm.sw(reg::S6, reg::S0, 0);
        b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
        b.asm.nop();
    }

    // fno = 0x06 / 0x74: mcWrite (mcDescParam_t: fd=+0, size=bulk_size(+12),
    //   origin=head_len(+20), buffer=ee_src+head_len(+24), data[16]=+32).
    // Sony libmc puts the leading unaligned bytes (0..16, or the whole write if < 17)
    // into `data[0..head_len]`, sets `size` to the REMAINING bulk bytes, and advances
    // `buffer` past `head_len`! Write `data[0..head_len]` first, then pull `size` bytes
    // from EE `buffer` in 4 KB chunks via `sceSifGetOtherData`.
    b.asm.bind(h_write);
    b.asm.lw(reg::S2, reg::S0, 0); // fd
    b.asm.lw(reg::S3, reg::S0, 12); // remaining bulk size (excludes head_len!)
    b.asm.lw(reg::S4, reg::S0, 20); // head_len (0..16)
    b.asm.lw(reg::S5, reg::S0, 24); // ee_buf (already advanced past head_len!)
    b.asm.mov(reg::S6, reg::ZERO); // total written
    b.asm.mov(reg::V0, reg::ZERO);

    let mwr_no_head = b.asm.new_label();
    let mwr_done = b.asm.new_label();
    b.asm.blez(reg::S4, mwr_no_head);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::S4, 17);
    b.asm.beq(reg::T0, reg::ZERO, mwr_no_head);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S2);
    b.asm.addiu(reg::A1, reg::S0, 32); // data[16]
    b.asm.mov(reg::A2, reg::S4);
    b.jal_reloc(imp_mc_write);
    b.asm.nop();
    b.asm.bltz(reg::V0, mwr_done);
    b.asm.nop();
    b.asm.addu(reg::S6, reg::S6, reg::V0);

    b.asm.bind(mwr_no_head);
    b.asm.beq(reg::S5, reg::ZERO, mwr_done);
    b.asm.nop();
    let mwr_loop = b.asm.here();
    b.asm.blez(reg::S3, mwr_done);
    b.asm.nop();
    b.asm.mov(reg::T0, reg::S3);
    b.asm.sltiu(reg::T1, reg::T0, STAGE_CHUNK);
    let mwr_ch_ok = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, mwr_ch_ok);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, STAGE_CHUNK);
    b.asm.bind(mwr_ch_ok);
    b.asm.sw(reg::T0, reg::SP, 20); // save chunk size
    // Pull rounded-up 16-byte chunk from EE RAM S5 into OFF_STAGE via sceSifGetOtherData.
    b.asm.addiu(reg::A3, reg::T0, 15);
    b.asm.addiu(reg::T2, reg::ZERO, !15i16);
    b.asm.and(reg::A3, reg::A3, reg::T2);
    b.asm.addiu(reg::A0, reg::S0, OFF_RDATA);
    b.asm.mov(reg::A1, reg::S5);
    b.asm.addiu(reg::A2, reg::S0, OFF_STAGE);
    b.asm.sw(reg::ZERO, reg::SP, 16); // mode = 0
    b.jal_reloc(imp_get_other);
    b.asm.nop();
    // Write chunk bytes from OFF_STAGE to file S2.
    b.asm.mov(reg::A0, reg::S2);
    b.asm.addiu(reg::A1, reg::S0, OFF_STAGE);
    b.asm.lw(reg::A2, reg::SP, 20);
    b.jal_reloc(imp_mc_write);
    b.asm.nop();
    b.asm.bltz(reg::V0, mwr_done);
    b.asm.nop();
    b.asm.addu(reg::S6, reg::S6, reg::V0);
    b.asm.lw(reg::T0, reg::SP, 20);
    b.asm.nop();
    b.asm.addu(reg::S5, reg::S5, reg::T0);
    b.asm.subu(reg::S3, reg::S3, reg::T0);
    b.asm.beq(reg::ZERO, reg::ZERO, mwr_loop);
    b.asm.nop();

    b.asm.bind(mwr_done);
    let mwr_store_tot = b.asm.new_label();
    b.asm.bgez(reg::V0, mwr_store_tot);
    b.asm.nop();
    b.asm.mov(reg::S6, reg::V0); // propagate negative error
    b.asm.bind(mwr_store_tot);
    b.asm.sw(reg::S6, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x0A / 0x7A: mcFlush (fd=+0).
    b.asm.bind(h_flush);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.nop();
    b.jal_reloc(imp_mc_flush);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x0B: mcMkDir (mcNameParam_t: port=+0, slot=+4, name=+20; flags = 0x40).
    b.asm.bind(h_mkdir);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.lw(reg::A1, reg::S0, 4);
    b.asm.addiu(reg::A2, reg::S0, 20);
    b.asm.addiu(reg::A3, reg::ZERO, 0x0040);
    b.jal_reloc(imp_mc_open);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x0C / 0x7B: mcChDir (mcNameParam_t: port=+0, slot=+4, mcT=ee_curdir(+16), name=+20).
    b.asm.bind(h_chdir);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.lw(reg::A1, reg::S0, 4);
    b.asm.lw(reg::S2, reg::S0, 16); // ee curdir dst
    b.asm.addiu(reg::A2, reg::S0, 20);
    b.asm.addiu(reg::A3, reg::S0, OFF_STAGE);
    b.jal_reloc(imp_mc_chdir);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::V0);
    let mcd_done = b.asm.new_label();
    b.asm.bltz(reg::S3, mcd_done);
    b.asm.nop();
    b.asm.beq(reg::S2, reg::ZERO, mcd_done);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::S0, OFF_STAGE);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.addiu(reg::A2, reg::ZERO, 64);
    b.jal_reloc(sub_dma_to_ee);
    b.asm.nop();
    b.asm.bind(mcd_done);
    b.asm.sw(reg::S3, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x0D / 0x76: mcGetDir (mcNameParam_t: port=+0, slot=+4, flags=+8, maxent=+12, mcT=+16, name=+20).
    // Fills up to 64 entries (4096 B) into OFF_STAGE and DMAs `count * 64` bytes to EE `mcT`.
    b.asm.bind(h_getdir);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.lw(reg::A1, reg::S0, 4);
    b.asm.lw(reg::A3, reg::S0, 8);
    b.asm.lw(reg::T0, reg::S0, 12); // maxent
    b.asm.lw(reg::S2, reg::S0, 16); // ee mcT
    b.asm.sltiu(reg::T1, reg::T0, 65);
    let mgd_m_ok = b.asm.new_label();
    b.asm.bne(reg::T1, reg::ZERO, mgd_m_ok);
    b.asm.nop();
    b.asm.addiu(reg::T0, reg::ZERO, 64);
    b.asm.bind(mgd_m_ok);
    b.asm.addiu(reg::A2, reg::S0, 20);
    b.asm.sw(reg::T0, reg::SP, 16); // maxent
    b.asm.addiu(reg::T1, reg::S0, OFF_STAGE);
    b.asm.sw(reg::T1, reg::SP, 20); // table_buf
    b.jal_reloc(imp_mc_getdir);
    b.asm.nop();
    b.asm.mov(reg::S3, reg::V0); // matched count or error
    let mgd_done = b.asm.new_label();
    b.asm.blez(reg::S3, mgd_done);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::S0, OFF_STAGE);
    b.asm.mov(reg::A1, reg::S2);
    b.asm.sll(reg::A2, reg::S3, 6); // count * 64 bytes
    b.jal_reloc(sub_dma_to_ee);
    b.asm.nop();
    b.asm.bind(mgd_done);
    b.asm.sw(reg::S3, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x0E / 0x7C: mcSetFileInfo (mcNameParam_t: port=+0, slot=+4, flags=+8, mcT=ee_info(+16), name=+20).
    b.asm.bind(h_setinfo);
    b.asm.lw(reg::S2, reg::S0, 0); // port
    b.asm.lw(reg::S3, reg::S0, 4); // slot
    b.asm.lw(reg::S4, reg::S0, 8); // flags
    b.asm.lw(reg::S5, reg::S0, 16); // ee info ptr
    b.asm.nop();
    let msi_no_pull = b.asm.new_label();
    b.asm.beq(reg::S5, reg::ZERO, msi_no_pull);
    b.asm.nop();
    b.asm.addiu(reg::A0, reg::S0, OFF_RDATA);
    b.asm.mov(reg::A1, reg::S5);
    b.asm.addiu(reg::A2, reg::S0, OFF_STAGE);
    b.asm.addiu(reg::A3, reg::ZERO, 64);
    b.asm.sw(reg::ZERO, reg::SP, 16);
    b.jal_reloc(imp_get_other);
    b.asm.nop();
    b.asm.bind(msi_no_pull);
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::S3);
    b.asm.addiu(reg::A2, reg::S0, 20);
    b.asm.addiu(reg::A3, reg::S0, OFF_STAGE);
    b.asm.sw(reg::S4, reg::SP, 16);
    b.jal_reloc(imp_mc_setinfo);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x0F / 0x79: mcDelete (mcNameParam_t: port=+0, slot=+4, flags=+8, name=+20).
    b.asm.bind(h_delete);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.lw(reg::A1, reg::S0, 4);
    b.asm.addiu(reg::A2, reg::S0, 20);
    b.asm.lw(reg::A3, reg::S0, 8);
    b.asm.nop();
    b.jal_reloc(imp_mc_delete);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x10 / 0x77: mcFormat (mcDescParam_t: port=+4, slot=+8).
    b.asm.bind(h_format);
    b.asm.lw(reg::A0, reg::S0, 4);
    b.asm.lw(reg::A1, reg::S0, 8);
    b.asm.nop();
    b.jal_reloc(imp_mc_format);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x11 / 0x80: mcUnformat (mcDescParam_t: port=+4, slot=+8).
    b.asm.bind(h_unformat);
    b.asm.lw(reg::A0, reg::S0, 4);
    b.asm.lw(reg::A1, reg::S0, 8);
    b.asm.nop();
    b.jal_reloc(imp_mc_unformat);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x12 / 0x81: mcGetEntSpace (mcNameParam_t: port=+0, slot=+4, name=+20).
    b.asm.bind(h_entspace);
    b.asm.lw(reg::A0, reg::S0, 0);
    b.asm.lw(reg::A1, reg::S0, 4);
    b.asm.addiu(reg::A2, reg::S0, 20);
    b.jal_reloc(imp_mc_entspace);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x13 / 0x82: mcRename (mcNameParam_t: port=+0, slot=+4, mcT=ee_newname(+16), name=+20).
    b.asm.bind(h_rename);
    b.asm.lw(reg::S2, reg::S0, 0);
    b.asm.lw(reg::S3, reg::S0, 4);
    b.asm.lw(reg::S4, reg::S0, 16); // ee new name ptr
    b.asm.addiu(reg::A0, reg::S0, OFF_RDATA);
    b.asm.mov(reg::A1, reg::S4);
    b.asm.addiu(reg::A2, reg::S0, OFF_STAGE);
    b.asm.addiu(reg::A3, reg::ZERO, 64);
    b.asm.sw(reg::ZERO, reg::SP, 16);
    b.jal_reloc(imp_get_other);
    b.asm.nop();
    b.asm.mov(reg::A0, reg::S2);
    b.asm.mov(reg::A1, reg::S3);
    b.asm.addiu(reg::A2, reg::S0, 20);
    b.asm.addiu(reg::A3, reg::S0, OFF_STAGE);
    b.jal_reloc(imp_mc_rename);
    b.asm.nop();
    b.asm.sw(reg::V0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // fno = 0x15: mcGetSlotMax (port at +4) -> 1 slot for ports 0..1, 0 otherwise.
    b.asm.bind(h_slotmax);
    b.asm.lw(reg::T1, reg::S0, 4);
    b.asm.nop();
    b.asm.sltiu(reg::T0, reg::T1, 2);
    b.asm.sw(reg::T0, reg::S0, 0);
    b.asm.beq(reg::ZERO, reg::ZERO, h_ret);
    b.asm.nop();

    // Default (e.g. 0x13/0x14 mcChangeThreadPriority): return 0.
    b.asm.bind(h_ok0);
    b.asm.sw(reg::ZERO, reg::S0, 0);

    b.asm.bind(h_ret);
    b.asm.mov(reg::V0, reg::S0);
    b.asm.lw(reg::S0, reg::SP, 24);
    b.asm.lw(reg::S1, reg::SP, 28);
    b.asm.lw(reg::S2, reg::SP, 32);
    b.asm.lw(reg::S3, reg::SP, 36);
    b.asm.lw(reg::S4, reg::SP, 40);
    b.asm.lw(reg::S5, reg::SP, 44);
    b.asm.lw(reg::S6, reg::SP, 48);
    b.asm.lw(reg::RA, reg::SP, 52);
    b.asm.addiu(reg::SP, reg::SP, 56);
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
    fn mcman_and_mcserv_relocate_and_link_all_17_mcman_imports() {
        let mut ram = vec![0u8; IOP_RAM_SIZE as usize];
        let mcman = relocate_irx_elf(&build_mcman_irx(), 0x0001_0000).expect("MCMAN");
        let mcserv = relocate_irx_elf(&build_mcserv_irx(), 0x0002_0000).expect("MCSERV");
        ram[0x0001_0000..0x0001_0000 + mcman.image.len()].copy_from_slice(&mcman.image);
        ram[0x0002_0000..0x0002_0000 + mcserv.image.len()].copy_from_slice(&mcserv.image);

        let exps = find_magic(&mcman.image, mcman.load_base, EXPORT_MAGIC);
        assert_eq!(exps.len(), 1);
        let exp_off = (exps[0] - mcman.load_base) as usize;
        assert_eq!(rd32(&mcman.image, exp_off + 8) & 0xFFFF, 0x0220);
        assert_eq!(&mcman.image[exp_off + 12..exp_off + 20], b"mcman\0\0\0");

        let mut linker = LoadCoreLinker::default();
        assert!(linker.register_export(&mut ram, exps[0]));
        let imps = find_magic(&mcserv.image, mcserv.load_base, IMPORT_MAGIC);
        let mut mc_patched = 0usize;
        for imp in imps {
            mc_patched += linker.link_import(&mut ram, imp);
        }
        assert_eq!(mc_patched, 17, "MCSERV must link all 17 MCMAN imports");
    }
}
