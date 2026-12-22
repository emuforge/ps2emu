//! GS host-to-local (`GIF -> VRAM`), local-to-host (`VRAM -> GIF`), and
//! local-to-local (`VRAM -> VRAM`) transfers.
//!
//! All register fields, coordinate wrapping (`% 2048`), transmission orders,
//! and pixel packing rules follow ps2tek ("GS Transfers").

use crate::regs::TransferState;
use crate::vram::{Psm, read_pixel_raw, write_pixel_raw};

/// Starts a transfer when `TRXDIR` (`53h`) is written (ps2tek, "GS
/// Transfers"). Local-to-local (`2`) executes immediately and deactivates.
pub fn start_transfer(vram: &mut [u8], tr: &mut TransferState, dir: u8) {
    tr.trxdir = dir & 0x3;
    tr.tx = 0;
    tr.ty = 0;
    tr.carry = [0; 3];
    tr.carry_len = 0;
    let (w, h) = tr.size();
    if w == 0 || h == 0 {
        tr.trxdir = 3;
        return;
    }
    if tr.trxdir == 2 {
        exec_local_to_local(vram, tr);
        tr.trxdir = 3;
    }
}

/// Writes one 64-bit `HWREG` doubleword into VRAM for an active host-to-local
/// transfer (`TRXDIR == 0`; ps2tek, "GS Transfers").
pub fn write_hwreg(vram: &mut [u8], tr: &mut TransferState, value: u64) {
    if tr.trxdir != 0 {
        return;
    }
    let (w, h) = tr.size();
    if w == 0 || h == 0 || u32::from(tr.ty) >= h {
        tr.trxdir = 3;
        return;
    }
    let dbp = tr.dbp();
    let dbw = tr.dbw();
    let dpsm = tr.dpsm();
    let (dsax, dsay) = tr.dst_pos();

    let tx = u32::from(tr.tx);
    let ty = u32::from(tr.ty);

    match dpsm.transfer_bpp() {
        32 => {
            if tx + 2 <= w {
                let y = (dsay + ty) & 0x7FF;
                let x0 = (dsax + tx) & 0x7FF;
                let x1 = (dsax + tx + 1) & 0x7FF;
                write_pixel_raw(vram, dbp, dbw, dpsm, x0, y, value as u32);
                write_pixel_raw(vram, dbp, dbw, dpsm, x1, y, (value >> 32) as u32);
                advance_cursor_n(tr, 2, w, h);
            } else {
                for i in 0..2 {
                    if !active_cursor(tr, h) {
                        break;
                    }
                    let px = ((value >> (i * 32)) & 0xFFFF_FFFF) as u32;
                    let (x, y) = dst_xy(dsax, dsay, tr);
                    write_pixel_raw(vram, dbp, dbw, dpsm, x, y, px);
                    advance_cursor(tr, w, h);
                }
            }
        }
        24 => {
            // 24-bit pixels pack 3 bytes per pixel across consecutive 64-bit
            // doublewords (8 bytes = 2.666 pixels).
            let bytes = value.to_le_bytes();
            for &b in &bytes {
                if !active_cursor(tr, h) {
                    break;
                }
                tr.carry[usize::from(tr.carry_len)] = b;
                tr.carry_len += 1;
                if tr.carry_len == 3 {
                    let px = u32::from(tr.carry[0])
                        | (u32::from(tr.carry[1]) << 8)
                        | (u32::from(tr.carry[2]) << 16);
                    let (x, y) = dst_xy(dsax, dsay, tr);
                    write_pixel_raw(vram, dbp, dbw, dpsm, x, y, px);
                    tr.carry_len = 0;
                    advance_cursor(tr, w, h);
                }
            }
        }
        16 => {
            if tx + 4 <= w {
                let y = (dsay + ty) & 0x7FF;
                for i in 0..4u32 {
                    let px = ((value >> (i * 16)) & 0xFFFF) as u32;
                    write_pixel_raw(vram, dbp, dbw, dpsm, (dsax + tx + i) & 0x7FF, y, px);
                }
                advance_cursor_n(tr, 4, w, h);
            } else {
                for i in 0..4 {
                    if !active_cursor(tr, h) {
                        break;
                    }
                    let px = ((value >> (i * 16)) & 0xFFFF) as u32;
                    let (x, y) = dst_xy(dsax, dsay, tr);
                    write_pixel_raw(vram, dbp, dbw, dpsm, x, y, px);
                    advance_cursor(tr, w, h);
                }
            }
        }
        8 => {
            if tx + 8 <= w {
                let y = (dsay + ty) & 0x7FF;
                for i in 0..8u32 {
                    let px = ((value >> (i * 8)) & 0xFF) as u32;
                    write_pixel_raw(vram, dbp, dbw, dpsm, (dsax + tx + i) & 0x7FF, y, px);
                }
                advance_cursor_n(tr, 8, w, h);
            } else {
                for i in 0..8 {
                    if !active_cursor(tr, h) {
                        break;
                    }
                    let px = ((value >> (i * 8)) & 0xFF) as u32;
                    let (x, y) = dst_xy(dsax, dsay, tr);
                    write_pixel_raw(vram, dbp, dbw, dpsm, x, y, px);
                    advance_cursor(tr, w, h);
                }
            }
        }
        4 => {
            // ps2tek: "PSMCT4 will have 16 4-bit pixels per doubleword."
            if tx + 16 <= w {
                let y = (dsay + ty) & 0x7FF;
                for i in 0..16u32 {
                    let px = ((value >> (i * 4)) & 0x0F) as u32;
                    write_pixel_raw(vram, dbp, dbw, dpsm, (dsax + tx + i) & 0x7FF, y, px);
                }
                advance_cursor_n(tr, 16, w, h);
            } else {
                for i in 0..16 {
                    if !active_cursor(tr, h) {
                        break;
                    }
                    let px = ((value >> (i * 4)) & 0x0F) as u32;
                    let (x, y) = dst_xy(dsax, dsay, tr);
                    write_pixel_raw(vram, dbp, dbw, dpsm, x, y, px);
                    advance_cursor(tr, w, h);
                }
            }
        }
        _ => {}
    }
}

#[inline(always)]
fn advance_cursor_n(tr: &mut TransferState, n: u32, w: u32, h: u32) {
    let next_x = u32::from(tr.tx) + n;
    if next_x >= w {
        tr.tx = 0;
        let next_y = u32::from(tr.ty) + 1;
        tr.ty = next_y as u16;
        if next_y >= h {
            tr.trxdir = 3;
        }
    } else {
        tr.tx = next_x as u16;
    }
}

/// Reads one 64-bit doubleword from VRAM for an active local-to-host transfer
/// (`TRXDIR == 1`; ps2tek, "GS Transfers"). Returns `None` when no transfer is
/// active or all pixels have been read.
pub fn read_hwreg(vram: &[u8], tr: &mut TransferState) -> Option<u64> {
    if tr.trxdir != 1 {
        return None;
    }
    let (w, h) = tr.size();
    if w == 0 || h == 0 || (u32::from(tr.ty) >= h && tr.carry_len == 0) {
        tr.trxdir = 3;
        return None;
    }
    let sbp = tr.sbp();
    let sbw = tr.sbw();
    let spsm = tr.spsm();
    let (ssax, ssay) = tr.src_pos();

    let out = match spsm.transfer_bpp() {
        32 => {
            let mut v = 0u64;
            for i in 0..2 {
                if !active_cursor(tr, h) {
                    break;
                }
                let (x, y) = dst_xy(ssax, ssay, tr);
                let px = u64::from(read_pixel_raw(vram, sbp, sbw, spsm, x, y));
                v |= px << (i * 32);
                advance_cursor(tr, w, h);
            }
            v
        }
        24 => {
            let mut bytes = [0u8; 8];
            let mut pos = 0usize;
            while pos < 8 {
                if tr.carry_len > 0 {
                    bytes[pos] = tr.carry[0];
                    tr.carry[0] = tr.carry[1];
                    tr.carry[1] = tr.carry[2];
                    tr.carry[2] = 0;
                    tr.carry_len -= 1;
                    pos += 1;
                } else if active_cursor(tr, h) {
                    let (x, y) = dst_xy(ssax, ssay, tr);
                    let px = read_pixel_raw(vram, sbp, sbw, spsm, x, y);
                    tr.carry[0] = (px & 0xFF) as u8;
                    tr.carry[1] = ((px >> 8) & 0xFF) as u8;
                    tr.carry[2] = ((px >> 16) & 0xFF) as u8;
                    tr.carry_len = 3;
                    advance_cursor(tr, w, h);
                } else {
                    break;
                }
            }
            u64::from_le_bytes(bytes)
        }
        16 => {
            let mut v = 0u64;
            for i in 0..4 {
                if !active_cursor(tr, h) {
                    break;
                }
                let (x, y) = dst_xy(ssax, ssay, tr);
                let px = u64::from(read_pixel_raw(vram, sbp, sbw, spsm, x, y) & 0xFFFF);
                v |= px << (i * 16);
                advance_cursor(tr, w, h);
            }
            v
        }
        8 => {
            let mut v = 0u64;
            for i in 0..8 {
                if !active_cursor(tr, h) {
                    break;
                }
                let (x, y) = dst_xy(ssax, ssay, tr);
                let px = u64::from(read_pixel_raw(vram, sbp, sbw, spsm, x, y) & 0xFF);
                v |= px << (i * 8);
                advance_cursor(tr, w, h);
            }
            v
        }
        4 => {
            let mut v = 0u64;
            for i in 0..16 {
                if !active_cursor(tr, h) {
                    break;
                }
                let (x, y) = dst_xy(ssax, ssay, tr);
                let px = u64::from(read_pixel_raw(vram, sbp, sbw, spsm, x, y) & 0x0F);
                v |= px << (i * 4);
                advance_cursor(tr, w, h);
            }
            v
        }
        _ => 0,
    };

    if u32::from(tr.ty) >= h && tr.carry_len == 0 {
        tr.trxdir = 3;
    }
    Some(out)
}

/// Executes a local-to-local (`VRAM -> VRAM`) transfer (`TRXDIR == 2`) in the
/// scan direction selected by `TRXPOS` bits 59..=60 (ps2tek, "GS Transfers"):
/// - `0`: Upper-left -> lower-right
/// - `1`: Lower-left -> upper-right
/// - `2`: Upper-right -> lower-left
/// - `3`: Lower-right -> upper-left
fn exec_local_to_local(vram: &mut [u8], tr: &TransferState) {
    let sbp = tr.sbp();
    let sbw = tr.sbw();
    let spsm: Psm = tr.spsm();
    let dbp = tr.dbp();
    let dbw = tr.dbw();
    let dpsm: Psm = tr.dpsm();
    let (ssax, ssay) = tr.src_pos();
    let (dsax, dsay) = tr.dst_pos();
    let (w, h) = tr.size();
    let dir = tr.local_dir();

    let rev_x = (dir & 2) != 0;
    let rev_y = (dir & 1) != 0;

    for row in 0..h {
        let dy = if rev_y { h - 1 - row } else { row };
        let sy = (ssay + dy) & 0x7FF;
        let ty = (dsay + dy) & 0x7FF;
        for col in 0..w {
            let dx = if rev_x { w - 1 - col } else { col };
            let sx = (ssax + dx) & 0x7FF;
            let tx = (dsax + dx) & 0x7FF;
            let px = read_pixel_raw(vram, sbp, sbw, spsm, sx, sy);
            write_pixel_raw(vram, dbp, dbw, dpsm, tx, ty, px);
        }
    }
}

#[inline]
const fn active_cursor(tr: &TransferState, h: u32) -> bool {
    (tr.ty as u32) < h
}

/// Wraps transfer coordinates modulo 2048 (ps2tek, "GS Transfers").
#[inline]
const fn dst_xy(base_x: u32, base_y: u32, tr: &TransferState) -> (u32, u32) {
    ((base_x + tr.tx as u32) & 0x7FF, (base_y + tr.ty as u32) & 0x7FF)
}

#[inline]
fn advance_cursor(tr: &mut TransferState, w: u32, h: u32) {
    tr.tx += 1;
    if u32::from(tr.tx) >= w {
        tr.tx = 0;
        tr.ty += 1;
        if u32::from(tr.ty) >= h && tr.trxdir == 0 {
            tr.trxdir = 3;
            tr.carry_len = 0;
        }
    }
}
