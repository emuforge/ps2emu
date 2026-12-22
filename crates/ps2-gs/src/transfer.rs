//! GS host-to-local (`GIF -> VRAM`), local-to-host (`VRAM -> GIF`), and
//! local-to-local (`VRAM -> VRAM`) transfers.
//!
//! All register fields, coordinate wrapping (`% 2048`), transmission orders,
//! and pixel packing rules follow ps2tek ("GS Transfers").

use crate::regs::TransferState;
use crate::vram::{
    Psm, read_pixel_raw, write_ct4_32, write_ct4_hex, write_ct8_16, write_ct8_oct, write_ct16_quad,
    write_ct32_pair, write_pixel_raw,
};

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

/// Writes a slice of 128-bit GIF `IMAGE`-mode quadwords (`lo` then `hi`) into
/// VRAM for an active host-to-local transfer (`TRXDIR == 0`), hoisting register
/// decoding out of the inner loop.
pub fn write_hwreg_qwords(vram: &mut [u8], tr: &mut TransferState, qwords: &[u128]) {
    if tr.trxdir != 0 || qwords.is_empty() {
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

    match dpsm {
        Psm::Ct32 | Psm::Z32 => {
            for &qw in qwords {
                if tr.trxdir != 0 {
                    break;
                }
                let lo = qw as u64;
                let hi = (qw >> 64) as u64;
                let tx = u32::from(tr.tx);
                let ty = u32::from(tr.ty);
                let x0 = (dsax + tx) & 0x7FF;
                if tx + 4 <= w && (x0 & 1) == 0 {
                    let y = (dsay + ty) & 0x7FF;
                    write_ct32_pair(vram, dbp, dbw, dpsm, x0, y, lo);
                    write_ct32_pair(vram, dbp, dbw, dpsm, (x0 + 2) & 0x7FF, y, hi);
                    advance_cursor_n(tr, 4, w, h);
                } else {
                    write_hwreg(vram, tr, lo);
                    write_hwreg(vram, tr, hi);
                }
            }
        }
        Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => {
            for &qw in qwords {
                if tr.trxdir != 0 {
                    break;
                }
                let lo = qw as u64;
                let hi = (qw >> 64) as u64;
                let tx = u32::from(tr.tx);
                let ty = u32::from(tr.ty);
                let x0 = (dsax + tx) & 0x7FF;
                if tx + 8 <= w && (x0 & 3) == 0 {
                    let y = (dsay + ty) & 0x7FF;
                    write_ct16_quad(vram, dbp, dbw, dpsm, x0, y, lo);
                    write_ct16_quad(vram, dbp, dbw, dpsm, (x0 + 4) & 0x7FF, y, hi);
                    advance_cursor_n(tr, 8, w, h);
                } else {
                    write_hwreg(vram, tr, lo);
                    write_hwreg(vram, tr, hi);
                }
            }
        }
        Psm::Ct8 => {
            for &qw in qwords {
                if tr.trxdir != 0 {
                    break;
                }
                let lo = qw as u64;
                let hi = (qw >> 64) as u64;
                let tx = u32::from(tr.tx);
                let ty = u32::from(tr.ty);
                let x0 = (dsax + tx) & 0x7FF;
                if tx + 16 <= w && (x0 & 15) == 0 {
                    let y = (dsay + ty) & 0x7FF;
                    write_ct8_16(vram, dbp, dbw, x0, y, lo, hi);
                    advance_cursor_n(tr, 16, w, h);
                } else if tx + 16 <= w && (x0 & 7) == 0 {
                    let y = (dsay + ty) & 0x7FF;
                    write_ct8_oct(vram, dbp, dbw, x0, y, lo);
                    write_ct8_oct(vram, dbp, dbw, (x0 + 8) & 0x7FF, y, hi);
                    advance_cursor_n(tr, 16, w, h);
                } else {
                    write_hwreg(vram, tr, lo);
                    write_hwreg(vram, tr, hi);
                }
            }
        }
        Psm::Ct4 => {
            for &qw in qwords {
                if tr.trxdir != 0 {
                    break;
                }
                let lo = qw as u64;
                let hi = (qw >> 64) as u64;
                let tx = u32::from(tr.tx);
                let ty = u32::from(tr.ty);
                let x0 = (dsax + tx) & 0x7FF;
                if tx + 32 <= w && (x0 & 31) == 0 {
                    let y = (dsay + ty) & 0x7FF;
                    write_ct4_32(vram, dbp, dbw, x0, y, lo, hi);
                    advance_cursor_n(tr, 32, w, h);
                } else if tx + 32 <= w && (x0 & 15) == 0 {
                    let y = (dsay + ty) & 0x7FF;
                    write_ct4_hex(vram, dbp, dbw, x0, y, lo);
                    write_ct4_hex(vram, dbp, dbw, (x0 + 16) & 0x7FF, y, hi);
                    advance_cursor_n(tr, 32, w, h);
                } else {
                    write_hwreg(vram, tr, lo);
                    write_hwreg(vram, tr, hi);
                }
            }
        }
        _ => {
            for &qw in qwords {
                if tr.trxdir != 0 {
                    break;
                }
                write_hwreg(vram, tr, qw as u64);
                write_hwreg(vram, tr, (qw >> 64) as u64);
            }
        }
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
                if (x0 & 1) == 0 && matches!(dpsm, Psm::Ct32 | Psm::Z32) {
                    write_ct32_pair(vram, dbp, dbw, dpsm, x0, y, value);
                } else {
                    let x1 = (dsax + tx + 1) & 0x7FF;
                    write_pixel_raw(vram, dbp, dbw, dpsm, x0, y, value as u32);
                    write_pixel_raw(vram, dbp, dbw, dpsm, x1, y, (value >> 32) as u32);
                }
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
                let x0 = (dsax + tx) & 0x7FF;
                if (x0 & 3) == 0 && matches!(dpsm, Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S) {
                    write_ct16_quad(vram, dbp, dbw, dpsm, x0, y, value);
                } else {
                    for i in 0..4u32 {
                        let px = ((value >> (i * 16)) & 0xFFFF) as u32;
                        write_pixel_raw(vram, dbp, dbw, dpsm, (x0 + i) & 0x7FF, y, px);
                    }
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
                let x0 = (dsax + tx) & 0x7FF;
                if (x0 & 7) == 0 && dpsm == Psm::Ct8 {
                    write_ct8_oct(vram, dbp, dbw, x0, y, value);
                } else {
                    for i in 0..8u32 {
                        let px = ((value >> (i * 8)) & 0xFF) as u32;
                        write_pixel_raw(vram, dbp, dbw, dpsm, (x0 + i) & 0x7FF, y, px);
                    }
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
                let x0 = (dsax + tx) & 0x7FF;
                if (x0 & 15) == 0 && dpsm == Psm::Ct4 {
                    write_ct4_hex(vram, dbp, dbw, x0, y, value);
                } else {
                    for i in 0..16u32 {
                        let px = ((value >> (i * 4)) & 0x0F) as u32;
                        write_pixel_raw(vram, dbp, dbw, dpsm, (x0 + i) & 0x7FF, y, px);
                    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vram::VRAM_LEN;

    #[test]
    fn fast_hwreg_scanline_writes_match_pixel_by_pixel_for_all_psms() {
        for (psm, bpp, step) in [
            (Psm::Ct32, 32u32, 2u32),
            (Psm::Z32, 32, 2),
            (Psm::Ct16, 16, 4),
            (Psm::Ct16S, 16, 4),
            (Psm::Ct8, 8, 8),
            (Psm::Ct4, 4, 16),
        ] {
            let mut vram_fast = vec![0xA5u8; VRAM_LEN];
            let mut vram_ref = vec![0xA5u8; VRAM_LEN];
            let dbp = 64u32;
            let dbw = 4u32; // 256 px wide
            let w = 64u32;
            let h = 32u32;
            let mut tr = TransferState {
                bitbltbuf: (u64::from(dbp) << 32)
                    | (u64::from(dbw) << 48)
                    | (u64::from(psm as u8) << 56),
                trxpos: 0,
                trxreg: u64::from(w) | (u64::from(h) << 32),
                trxdir: 0,
                ..TransferState::default()
            };
            let mut seed = 0x1234_5678_9ABC_DEF0u64 ^ u64::from(psm as u8);
            for y in 0..h {
                let mut x = 0u32;
                while x < w {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    write_hwreg(&mut vram_fast, &mut tr, seed);
                    let mask = if bpp == 32 { 0xFFFF_FFFF } else { (1u32 << bpp) - 1 };
                    for i in 0..step {
                        let px = ((seed >> (i * bpp)) as u32) & mask;
                        write_pixel_raw(&mut vram_ref, dbp, dbw, psm, x + i, y, px);
                    }
                    x += step;
                }
            }
            assert_eq!(vram_fast, vram_ref, "VRAM mismatch for {psm:?}");
        }
    }
}
