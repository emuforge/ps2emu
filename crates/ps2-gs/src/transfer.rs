//! GS host-to-local (`GIF -> VRAM`), local-to-host (`VRAM -> GIF`), and
//! local-to-local (`VRAM -> VRAM`) transfers.
//!
//! All register fields, coordinate wrapping (`% 2048`), transmission orders,
//! and pixel packing rules follow ps2tek ("GS Transfers").

use crate::regs::TransferState;
use crate::vram::{
    Psm, RowCt16, RowCt32, VRAM_LEN, read_pixel_raw, write_ct4_hex, write_ct8_oct, write_ct16_quad,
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
/// VRAM for an active host-to-local transfer (`TRXDIR == 0`).
pub fn write_hwreg_qwords(vram: &mut [u8], tr: &mut TransferState, qwords: &[u128]) {
    let mut buf = [[0u8; 16]; 64];
    for group in qwords.chunks(64) {
        if tr.trxdir != 0 {
            break;
        }
        for (dst, &qw) in buf[..group.len()].iter_mut().zip(group) {
            *dst = qw.to_le_bytes();
        }
        write_hwreg_chunks(vram, tr, &buf[..group.len()]);
    }
}

/// Zero-copy batched GIF `IMAGE`-mode upload from a contiguous 16-byte-aligned
/// DMA byte slice into VRAM (`TRXDIR == 0`), hoisting register decoding and
/// per-scanline swizzle math out of the inner loop without `u128` staging.
pub fn write_hwreg_bytes(vram: &mut [u8], tr: &mut TransferState, bytes: &[u8]) {
    write_hwreg_chunks(vram, tr, bytes.as_chunks::<16>().0);
}

#[inline(always)]
fn store_col_ct32(
    dst: &mut [u8; 64],
    r0_0: &[u8; 16],
    r0_1: &[u8; 16],
    r1_0: &[u8; 16],
    r1_1: &[u8; 16],
) {
    let qs = dst.as_chunks_mut::<8>().0;
    qs[0].copy_from_slice(&r0_0[0..8]);
    qs[1].copy_from_slice(&r1_0[0..8]);
    qs[2].copy_from_slice(&r0_0[8..16]);
    qs[3].copy_from_slice(&r1_0[8..16]);
    qs[4].copy_from_slice(&r0_1[0..8]);
    qs[5].copy_from_slice(&r1_1[0..8]);
    qs[6].copy_from_slice(&r0_1[8..16]);
    qs[7].copy_from_slice(&r1_1[8..16]);
}

#[inline(always)]
fn store_col_ct16(
    dst: &mut [u8; 64],
    r0_0: &[u8; 16],
    r0_1: &[u8; 16],
    r1_0: &[u8; 16],
    r1_1: &[u8; 16],
) {
    #[inline(always)]
    fn pair(a: &[u8; 16], b: &[u8; 16], lane: usize) -> [u8; 4] {
        let i = lane * 2;
        [a[i], a[i + 1], b[i], b[i + 1]]
    }
    let ws = dst.as_chunks_mut::<4>().0;
    ws[0] = pair(r0_0, r0_1, 0);
    ws[1] = pair(r0_0, r0_1, 1);
    ws[2] = pair(r1_0, r1_1, 0);
    ws[3] = pair(r1_0, r1_1, 1);
    ws[4] = pair(r0_0, r0_1, 2);
    ws[5] = pair(r0_0, r0_1, 3);
    ws[6] = pair(r1_0, r1_1, 2);
    ws[7] = pair(r1_0, r1_1, 3);
    ws[8] = pair(r0_0, r0_1, 4);
    ws[9] = pair(r0_0, r0_1, 5);
    ws[10] = pair(r1_0, r1_1, 4);
    ws[11] = pair(r1_0, r1_1, 5);
    ws[12] = pair(r0_0, r0_1, 6);
    ws[13] = pair(r0_0, r0_1, 7);
    ws[14] = pair(r1_0, r1_1, 6);
    ws[15] = pair(r1_0, r1_1, 7);
}

#[inline(always)]
fn store_col_ct8(
    dst: &mut [u8; 64],
    r0: &[u8; 16],
    r1: &[u8; 16],
    r2: &[u8; 16],
    r3: &[u8; 16],
    odd_col: bool,
) {
    #[inline(always)]
    fn pack(a: &[u8; 16], b: &[u8; 16], l0: usize, l1: usize) -> [u8; 4] {
        [a[l0], b[l1], a[l0 + 8], b[l1 + 8]]
    }
    let ws = dst.as_chunks_mut::<4>().0;
    if odd_col {
        ws[0] = pack(r0, r2, 4, 0);
        ws[1] = pack(r0, r2, 5, 1);
        ws[2] = pack(r1, r3, 4, 0);
        ws[3] = pack(r1, r3, 5, 1);
        ws[4] = pack(r0, r2, 6, 2);
        ws[5] = pack(r0, r2, 7, 3);
        ws[6] = pack(r1, r3, 6, 2);
        ws[7] = pack(r1, r3, 7, 3);
        ws[8] = pack(r0, r2, 0, 4);
        ws[9] = pack(r0, r2, 1, 5);
        ws[10] = pack(r1, r3, 0, 4);
        ws[11] = pack(r1, r3, 1, 5);
        ws[12] = pack(r0, r2, 2, 6);
        ws[13] = pack(r0, r2, 3, 7);
        ws[14] = pack(r1, r3, 2, 6);
        ws[15] = pack(r1, r3, 3, 7);
    } else {
        ws[0] = pack(r0, r2, 0, 4);
        ws[1] = pack(r0, r2, 1, 5);
        ws[2] = pack(r1, r3, 0, 4);
        ws[3] = pack(r1, r3, 1, 5);
        ws[4] = pack(r0, r2, 2, 6);
        ws[5] = pack(r0, r2, 3, 7);
        ws[6] = pack(r1, r3, 2, 6);
        ws[7] = pack(r1, r3, 3, 7);
        ws[8] = pack(r0, r2, 4, 0);
        ws[9] = pack(r0, r2, 5, 1);
        ws[10] = pack(r1, r3, 4, 0);
        ws[11] = pack(r1, r3, 5, 1);
        ws[12] = pack(r0, r2, 6, 2);
        ws[13] = pack(r0, r2, 7, 3);
        ws[14] = pack(r1, r3, 6, 2);
        ws[15] = pack(r1, r3, 7, 3);
    }
}

#[inline(always)]
fn store_col_ct4(
    dst: &mut [u8; 64],
    r0: &[u8; 16],
    r1: &[u8; 16],
    r2: &[u8; 16],
    r3: &[u8; 16],
    odd_col: bool,
) {
    #[inline(always)]
    fn load_u32x4(b: &[u8; 16], rot16: bool) -> [u32; 4] {
        let mut ws = [
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        ];
        if rot16 {
            ws[0] = ws[0].rotate_right(16);
            ws[1] = ws[1].rotate_right(16);
            ws[2] = ws[2].rotate_right(16);
            ws[3] = ws[3].rotate_right(16);
        }
        ws
    }
    const ROW0: [usize; 8] = [0, 1, 4, 5, 8, 9, 12, 13];
    const ROW1: [usize; 8] = [2, 3, 6, 7, 10, 11, 14, 15];
    let a = load_u32x4(r0, odd_col);
    let b = load_u32x4(r1, odd_col);
    let c = load_u32x4(r2, !odd_col);
    let d = load_u32x4(r3, !odd_col);
    let ws = dst.as_chunks_mut::<4>().0;
    for lane in 0..8 {
        let sh = lane * 4;
        let lo0 = ((a[0] >> sh) & 0x0F)
            | (((a[1] >> sh) & 0x0F) << 8)
            | (((a[2] >> sh) & 0x0F) << 16)
            | (((a[3] >> sh) & 0x0F) << 24);
        let hi0 = ((c[0] >> sh) & 0x0F)
            | (((c[1] >> sh) & 0x0F) << 8)
            | (((c[2] >> sh) & 0x0F) << 16)
            | (((c[3] >> sh) & 0x0F) << 24);
        ws[ROW0[lane]] = (lo0 | (hi0 << 4)).to_le_bytes();

        let lo1 = ((b[0] >> sh) & 0x0F)
            | (((b[1] >> sh) & 0x0F) << 8)
            | (((b[2] >> sh) & 0x0F) << 16)
            | (((b[3] >> sh) & 0x0F) << 24);
        let hi1 = ((d[0] >> sh) & 0x0F)
            | (((d[1] >> sh) & 0x0F) << 8)
            | (((d[2] >> sh) & 0x0F) << 16)
            | (((d[3] >> sh) & 0x0F) << 24);
        ws[ROW1[lane]] = (lo1 | (hi1 << 4)).to_le_bytes();
    }
}

fn write_hwreg_chunks(vram: &mut [u8], tr: &mut TransferState, qwords: &[[u8; 16]]) {
    if tr.trxdir != 0 || qwords.is_empty() || vram.len() < crate::vram::VRAM_LEN {
        return;
    }
    let (w, h) = tr.size();
    if w == 0 || h == 0 || u32::from(tr.ty) >= h {
        tr.trxdir = 3;
        return;
    }
    let vram_arr: &mut [u8; crate::vram::VRAM_LEN] =
        (&mut vram[..crate::vram::VRAM_LEN]).try_into().unwrap();
    let dbp = tr.dbp();
    let dbw = tr.dbw();
    let dpsm = tr.dpsm();
    let (dsax, dsay) = tr.dst_pos();
    let bw_b = if dbw == 0 { 1 } else { dbw };
    // Every GS column is 16 words (64 bytes), and all block/page bases align to
    // multiples of 4 columns (1 block = 4 columns, 1 page = 128 columns).
    let base_cols = (dbp as usize) * 4;
    const COL_MASK: usize = (crate::vram::VRAM_LEN / 64) - 1;
    #[inline(always)]
    fn qw_lo_bytes(qw: &[u8; 16]) -> [u8; 8] {
        [qw[0], qw[1], qw[2], qw[3], qw[4], qw[5], qw[6], qw[7]]
    }
    #[inline(always)]
    fn qw_hi_bytes(qw: &[u8; 16]) -> [u8; 8] {
        [qw[8], qw[9], qw[10], qw[11], qw[12], qw[13], qw[14], qw[15]]
    }
    #[inline(always)]
    fn qw_lo_u64(qw: &[u8; 16]) -> u64 {
        u64::from_le_bytes(qw_lo_bytes(qw))
    }
    #[inline(always)]
    fn qw_hi_u64(qw: &[u8; 16]) -> u64 {
        u64::from_le_bytes(qw_hi_bytes(qw))
    }

    match dpsm {
        Psm::Ct32 | Psm::Z32 => {
            let z_xor = if matches!(dpsm, Psm::Z32) { 24usize } else { 0usize };
            let mut i = 0usize;
            while i < qwords.len() && tr.trxdir == 0 {
                let mut tx = u32::from(tr.tx);
                let ty = u32::from(tr.ty);
                let x0 = (dsax + tx) & 0x7FF;
                let y = (dsay + ty) & 0x7FF;
                if tx == 0
                    && (dsax & 7) == 0
                    && (w & 7) == 0
                    && (y & 1) == 0
                    && ty + 2 <= h
                    && qwords.len() - i >= ((w / 4) as usize) * 2
                {
                    let row_qws = (w / 4) as usize;
                    let page_y = ((y >> 5) * bw_b) as usize;
                    let by = ((y & 31) >> 3) as usize;
                    let col = ((y & 7) >> 1) as usize;
                    let blk_col: [usize; 8] = core::array::from_fn(|bx| {
                        (crate::vram::block_32(by, bx) ^ z_xor) * 4 + col
                    });
                    let vram_cols = vram_arr.as_chunks_mut::<64>().0;
                    let r0 = &qwords[i..i + row_qws];
                    let r1 = &qwords[i + row_qws..i + row_qws * 2];
                    let mut cur_x = x0;
                    let mut k = 0usize;
                    while k < row_qws {
                        let p = page_y + (cur_x >> 6) as usize;
                        let c = &mut vram_cols[(base_cols
                            + p * 128
                            + blk_col[((cur_x & 63) >> 3) as usize])
                            & COL_MASK];
                        store_col_ct32(c, &r0[k], &r0[k + 1], &r1[k], &r1[k + 1]);
                        cur_x = (cur_x + 8) & 0x7FF;
                        k += 2;
                    }
                    i += row_qws * 2;
                    let next_y = ty + 2;
                    tr.ty = next_y as u16;
                    if next_y >= h {
                        tr.trxdir = 3;
                    }
                    continue;
                }
                if tx + 4 <= w && (x0 & 1) == 0 {
                    let y = (dsay + ty) & 0x7FF;
                    let row_qws = ((w - tx) / 4) as usize;
                    let n = row_qws.min(qwords.len() - i);
                    let page_y = ((y >> 5) * bw_b) as usize;
                    let by = ((y & 31) >> 3) as usize;
                    let ly = (y & 7) as usize;
                    let col = ly >> 1;
                    let col_row = ly & 1;
                    let blk_col: [usize; 8] = core::array::from_fn(|bx| {
                        (crate::vram::block_32(by, bx) ^ z_xor) * 4 + col
                    });
                    let vram_cols = vram_arr.as_chunks_mut::<64>().0;
                    let mut cur_x0 = x0;
                    let mut q_idx = i;
                    let q_end = i + n;
                    if (cur_x0 & 7) == 0 {
                        // 8-pixel (2-quadword) block-aligned fast path: one column
                        // lookup per 32 bytes and zero per-pixel bounds checks.
                        if col_row == 0 {
                            while q_idx + 2 <= q_end {
                                let qw0 = &qwords[q_idx];
                                let qw1 = &qwords[q_idx + 1];
                                let p = page_y + (cur_x0 >> 6) as usize;
                                let c = &mut vram_cols[(base_cols
                                    + p * 128
                                    + blk_col[((cur_x0 & 63) >> 3) as usize])
                                    & COL_MASK];
                                let qs = c.as_chunks_mut::<8>().0;
                                qs[0] = qw_lo_bytes(qw0);
                                qs[2] = qw_hi_bytes(qw0);
                                qs[4] = qw_lo_bytes(qw1);
                                qs[6] = qw_hi_bytes(qw1);
                                cur_x0 = (cur_x0 + 8) & 0x7FF;
                                q_idx += 2;
                            }
                        } else {
                            while q_idx + 2 <= q_end {
                                let qw0 = &qwords[q_idx];
                                let qw1 = &qwords[q_idx + 1];
                                let p = page_y + (cur_x0 >> 6) as usize;
                                let c = &mut vram_cols[(base_cols
                                    + p * 128
                                    + blk_col[((cur_x0 & 63) >> 3) as usize])
                                    & COL_MASK];
                                let qs = c.as_chunks_mut::<8>().0;
                                qs[1] = qw_lo_bytes(qw0);
                                qs[3] = qw_hi_bytes(qw0);
                                qs[5] = qw_lo_bytes(qw1);
                                qs[7] = qw_hi_bytes(qw1);
                                cur_x0 = (cur_x0 + 8) & 0x7FF;
                                q_idx += 2;
                            }
                        }
                    }
                    if (cur_x0 & 3) == 0 {
                        while q_idx < q_end {
                            let qw = &qwords[q_idx];
                            let p = page_y + (cur_x0 >> 6) as usize;
                            let c = &mut vram_cols[(base_cols
                                + p * 128
                                + blk_col[((cur_x0 & 63) >> 3) as usize])
                                & COL_MASK];
                            let qs = c.as_chunks_mut::<8>().0;
                            let q0 = ((cur_x0 & 7) as usize) | col_row;
                            qs[q0] = qw_lo_bytes(qw);
                            qs[q0 + 2] = qw_hi_bytes(qw);
                            cur_x0 = (cur_x0 + 4) & 0x7FF;
                            q_idx += 1;
                        }
                    } else {
                        while q_idx < q_end {
                            let qw = &qwords[q_idx];
                            let cur_x2 = (cur_x0 + 2) & 0x7FF;
                            let p0 = page_y + (cur_x0 >> 6) as usize;
                            let c0 = &mut vram_cols[(base_cols
                                + p0 * 128
                                + blk_col[((cur_x0 & 63) >> 3) as usize])
                                & COL_MASK];
                            c0.as_chunks_mut::<8>().0[((cur_x0 & 7) as usize) | col_row] =
                                qw_lo_bytes(qw);
                            let p1 = page_y + (cur_x2 >> 6) as usize;
                            let c1 = &mut vram_cols[(base_cols
                                + p1 * 128
                                + blk_col[((cur_x2 & 63) >> 3) as usize])
                                & COL_MASK];
                            c1.as_chunks_mut::<8>().0[((cur_x2 & 7) as usize) | col_row] =
                                qw_hi_bytes(qw);
                            cur_x0 = (cur_x0 + 4) & 0x7FF;
                            q_idx += 1;
                        }
                    }
                    tx += (n as u32) * 4;
                    i = q_end;
                    if tx >= w {
                        tr.tx = 0;
                        let next_y = ty + 1;
                        tr.ty = next_y as u16;
                        if next_y >= h {
                            tr.trxdir = 3;
                        }
                    } else {
                        tr.tx = tx as u16;
                    }
                } else {
                    let qw = &qwords[i];
                    write_hwreg(vram_arr, tr, qw_lo_u64(qw));
                    write_hwreg(vram_arr, tr, qw_hi_u64(qw));
                    i += 1;
                }
            }
        }
        Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S => {
            let is_s = matches!(dpsm, Psm::Ct16S | Psm::Z16S);
            let z_xor = if matches!(dpsm, Psm::Z16 | Psm::Z16S) { 24usize } else { 0usize };
            let mut i = 0usize;
            while i < qwords.len() && tr.trxdir == 0 {
                let mut tx = u32::from(tr.tx);
                let ty = u32::from(tr.ty);
                let x0 = (dsax + tx) & 0x7FF;
                let y = (dsay + ty) & 0x7FF;
                if tx == 0
                    && (dsax & 15) == 0
                    && (w & 15) == 0
                    && (y & 1) == 0
                    && ty + 2 <= h
                    && qwords.len() - i >= ((w / 8) as usize) * 2
                {
                    let row_qws = (w / 8) as usize;
                    let page_y = ((y >> 6) * bw_b) as usize;
                    let by = ((y & 63) >> 3) as usize;
                    let col = ((y & 7) >> 1) as usize;
                    let blk_col: [usize; 4] = core::array::from_fn(|bx| {
                        let b = if is_s {
                            crate::vram::block_16s(by, bx)
                        } else {
                            crate::vram::block_16(by, bx)
                        };
                        (b ^ z_xor) * 4 + col
                    });
                    let vram_cols = vram_arr.as_chunks_mut::<64>().0;
                    let r0 = &qwords[i..i + row_qws];
                    let r1 = &qwords[i + row_qws..i + row_qws * 2];
                    let mut x = x0;
                    let mut k = 0usize;
                    while k < row_qws {
                        let page = page_y + (x >> 6) as usize;
                        let c = &mut vram_cols[(base_cols
                            + page * 128
                            + blk_col[((x & 63) >> 4) as usize])
                            & COL_MASK];
                        store_col_ct16(c, &r0[k], &r0[k + 1], &r1[k], &r1[k + 1]);
                        x = (x + 16) & 0x7FF;
                        k += 2;
                    }
                    i += row_qws * 2;
                    let next_y = ty + 2;
                    tr.ty = next_y as u16;
                    if next_y >= h {
                        tr.trxdir = 3;
                    }
                    continue;
                }
                if tx + 8 <= w && (x0 & 7) == 0 {
                    let y = (dsay + ty) & 0x7FF;
                    let row_qws = ((w - tx) / 8) as usize;
                    let n = row_qws.min(qwords.len() - i);
                    let page_y = ((y >> 6) * bw_b) as usize;
                    let by = ((y & 63) >> 3) as usize;
                    let ly = (y & 7) as usize;
                    let col = ly >> 1;
                    let col_row = ly & 1;
                    let blk_col: [usize; 4] = core::array::from_fn(|bx| {
                        let b = if is_s {
                            crate::vram::block_16s(by, bx)
                        } else {
                            crate::vram::block_16(by, bx)
                        };
                        (b ^ z_xor) * 4 + col
                    });
                    let cols: [usize; 8] =
                        core::array::from_fn(|k| crate::vram::col_32(col_row, k) << 1);
                    let vram_cols = vram_arr.as_chunks_mut::<64>().0;
                    let mut x = x0;
                    for bytes in &qwords[i..i + n] {
                        let page = page_y + (x >> 6) as usize;
                        let c = &mut vram_cols[(base_cols
                            + page * 128
                            + blk_col[((x & 63) >> 4) as usize])
                            & COL_MASK];
                        let hs = c.as_chunks_mut::<2>().0;
                        let sub = ((x & 15) >> 3) as usize;
                        for (lane, &col_half) in cols.iter().enumerate() {
                            hs[(col_half | sub) & 31] = [bytes[lane * 2], bytes[lane * 2 + 1]];
                        }
                        x = (x + 8) & 0x7FF;
                    }
                    tx += (n as u32) * 8;
                    i += n;
                    if tx >= w {
                        tr.tx = 0;
                        let next_y = ty + 1;
                        tr.ty = next_y as u16;
                        if next_y >= h {
                            tr.trxdir = 3;
                        }
                    } else {
                        tr.tx = tx as u16;
                    }
                } else {
                    let qw = &qwords[i];
                    let lo = qw_lo_u64(qw);
                    let hi = qw_hi_u64(qw);
                    if tx + 8 <= w && (x0 & 3) == 0 {
                        let y = (dsay + ty) & 0x7FF;
                        write_ct16_quad(vram_arr, dbp, dbw, dpsm, x0, y, lo);
                        write_ct16_quad(vram_arr, dbp, dbw, dpsm, (x0 + 4) & 0x7FF, y, hi);
                        advance_cursor_n(tr, 8, w, h);
                    } else {
                        write_hwreg(vram_arr, tr, lo);
                        write_hwreg(vram_arr, tr, hi);
                    }
                    i += 1;
                }
            }
        }
        Psm::Ct8 => {
            let ppr = (bw_b >> 1).max(1) as usize;
            let mut i = 0usize;
            while i < qwords.len() && tr.trxdir == 0 {
                let mut tx = u32::from(tr.tx);
                let ty = u32::from(tr.ty);
                let x0 = (dsax + tx) & 0x7FF;
                let y = (dsay + ty) & 0x7FF;
                if tx == 0
                    && (dsax & 15) == 0
                    && (w & 15) == 0
                    && (y & 3) == 0
                    && ty + 4 <= h
                    && qwords.len() - i >= ((w / 16) as usize) * 4
                {
                    let row_qws = (w / 16) as usize;
                    let page_y = ((y >> 6) as usize) * ppr;
                    let by = ((y & 63) >> 4) as usize;
                    let col = ((y & 15) >> 2) as usize;
                    let odd_col = (col & 1) != 0;
                    let blk_col: [usize; 8] =
                        core::array::from_fn(|bx| crate::vram::block_32(by, bx) * 4 + col);
                    let vram_cols = vram_arr.as_chunks_mut::<64>().0;
                    let r0 = &qwords[i..i + row_qws];
                    let r1 = &qwords[i + row_qws..i + row_qws * 2];
                    let r2 = &qwords[i + row_qws * 2..i + row_qws * 3];
                    let r3 = &qwords[i + row_qws * 3..i + row_qws * 4];
                    let mut x = x0;
                    for k in 0..row_qws {
                        let page = page_y + (x >> 7) as usize;
                        let c = &mut vram_cols[(base_cols
                            + page * 128
                            + blk_col[((x & 127) >> 4) as usize])
                            & COL_MASK];
                        store_col_ct8(c, &r0[k], &r1[k], &r2[k], &r3[k], odd_col);
                        x = (x + 16) & 0x7FF;
                    }
                    i += row_qws * 4;
                    let next_y = ty + 4;
                    tr.ty = next_y as u16;
                    if next_y >= h {
                        tr.trxdir = 3;
                    }
                    continue;
                }
                if tx + 16 <= w && (x0 & 15) == 0 {
                    let y = (dsay + ty) & 0x7FF;
                    let row_qws = ((w - tx) / 16) as usize;
                    let n = row_qws.min(qwords.len() - i);
                    let page_y = ((y >> 6) as usize) * ppr;
                    let by = ((y & 63) >> 4) as usize;
                    let ly = (y & 15) as usize;
                    let col = ly >> 2;
                    let cy = ly & 3;
                    let xor = ((col ^ (cy >> 1)) & 1) << 2;
                    let sub0 = cy >> 1;
                    let row_idx = cy & 1;
                    let blk_col: [usize; 8] =
                        core::array::from_fn(|bx| crate::vram::block_32(by, bx) * 4 + col);
                    let cols: [usize; 8] =
                        core::array::from_fn(|lane| crate::vram::col_32(row_idx, lane ^ xor));
                    let vram_cols = vram_arr.as_chunks_mut::<64>().0;
                    let mut x = x0;
                    if sub0 == 0 {
                        for qw in &qwords[i..i + n] {
                            let page = page_y + (x >> 7) as usize;
                            let c = &mut vram_cols[(base_cols
                                + page * 128
                                + blk_col[((x & 127) >> 4) as usize])
                                & COL_MASK];
                            let ws = c.as_chunks_mut::<4>().0;
                            for (lane, &cw) in cols.iter().enumerate() {
                                let w = &mut ws[cw & 15];
                                w[0] = qw[lane];
                                w[2] = qw[lane + 8];
                            }
                            x = (x + 16) & 0x7FF;
                        }
                    } else {
                        for qw in &qwords[i..i + n] {
                            let page = page_y + (x >> 7) as usize;
                            let c = &mut vram_cols[(base_cols
                                + page * 128
                                + blk_col[((x & 127) >> 4) as usize])
                                & COL_MASK];
                            let ws = c.as_chunks_mut::<4>().0;
                            for (lane, &cw) in cols.iter().enumerate() {
                                let w = &mut ws[cw & 15];
                                w[1] = qw[lane];
                                w[3] = qw[lane + 8];
                            }
                            x = (x + 16) & 0x7FF;
                        }
                    }
                    tx += (n as u32) * 16;
                    i += n;
                    if tx >= w {
                        tr.tx = 0;
                        let next_y = ty + 1;
                        tr.ty = next_y as u16;
                        if next_y >= h {
                            tr.trxdir = 3;
                        }
                    } else {
                        tr.tx = tx as u16;
                    }
                } else {
                    let qw = &qwords[i];
                    let lo = qw_lo_u64(qw);
                    let hi = qw_hi_u64(qw);
                    if tx + 16 <= w && (x0 & 7) == 0 {
                        let y = (dsay + ty) & 0x7FF;
                        write_ct8_oct(vram_arr, dbp, dbw, x0, y, lo);
                        write_ct8_oct(vram_arr, dbp, dbw, (x0 + 8) & 0x7FF, y, hi);
                        advance_cursor_n(tr, 16, w, h);
                    } else {
                        write_hwreg(vram_arr, tr, lo);
                        write_hwreg(vram_arr, tr, hi);
                    }
                    i += 1;
                }
            }
        }
        Psm::Ct4 => {
            let ppr = (bw_b >> 1).max(1) as usize;
            let mut i = 0usize;
            while i < qwords.len() && tr.trxdir == 0 {
                let mut tx = u32::from(tr.tx);
                let ty = u32::from(tr.ty);
                let x0 = (dsax + tx) & 0x7FF;
                let y = (dsay + ty) & 0x7FF;
                if tx == 0
                    && (dsax & 31) == 0
                    && (w & 31) == 0
                    && (y & 3) == 0
                    && ty + 4 <= h
                    && qwords.len() - i >= ((w / 32) as usize) * 4
                {
                    let row_qws = (w / 32) as usize;
                    let page_y = ((y >> 7) as usize) * ppr;
                    let by = ((y & 127) >> 4) as usize;
                    let col = ((y & 15) >> 2) as usize;
                    let odd_col = (col & 1) != 0;
                    let blk_col: [usize; 4] =
                        core::array::from_fn(|bx| crate::vram::block_16(by, bx) * 4 + col);
                    let vram_cols = vram_arr.as_chunks_mut::<64>().0;
                    let r0 = &qwords[i..i + row_qws];
                    let r1 = &qwords[i + row_qws..i + row_qws * 2];
                    let r2 = &qwords[i + row_qws * 2..i + row_qws * 3];
                    let r3 = &qwords[i + row_qws * 3..i + row_qws * 4];
                    let mut x = x0;
                    for k in 0..row_qws {
                        let page = page_y + (x >> 7) as usize;
                        let c = &mut vram_cols[(base_cols
                            + page * 128
                            + blk_col[((x & 127) >> 5) as usize])
                            & COL_MASK];
                        store_col_ct4(c, &r0[k], &r1[k], &r2[k], &r3[k], odd_col);
                        x = (x + 32) & 0x7FF;
                    }
                    i += row_qws * 4;
                    let next_y = ty + 4;
                    tr.ty = next_y as u16;
                    if next_y >= h {
                        tr.trxdir = 3;
                    }
                    continue;
                }
                if tx + 32 <= w && (x0 & 31) == 0 {
                    let y = (dsay + ty) & 0x7FF;
                    let row_qws = ((w - tx) / 32) as usize;
                    let n = row_qws.min(qwords.len() - i);
                    let page_y = ((y >> 7) as usize) * ppr;
                    let by = ((y & 127) >> 4) as usize;
                    let ly = (y & 15) as usize;
                    let col = ly >> 2;
                    let cy = ly & 3;
                    let xor = ((col ^ (cy >> 1)) & 1) << 2;
                    let row_idx = cy & 1;
                    let hi_nib = (cy >> 1) != 0;
                    let blk_col: [usize; 4] =
                        core::array::from_fn(|bx| crate::vram::block_16(by, bx) * 4 + col);
                    let cols: [usize; 8] =
                        core::array::from_fn(|lane| crate::vram::col_32(row_idx, lane ^ xor));
                    let vram_cols = vram_arr.as_chunks_mut::<64>().0;
                    let mut x = x0;
                    let (keep_mask, nib_shift) =
                        if hi_nib { (0x0F0F_0F0Fu32, 4u32) } else { (0xF0F0_F0F0u32, 0u32) };
                    for qw in &qwords[i..i + n] {
                        let page = page_y + (x >> 7) as usize;
                        let c = &mut vram_cols[(base_cols
                            + page * 128
                            + blk_col[((x & 127) >> 5) as usize])
                            & COL_MASK];
                        let ws = c.as_chunks_mut::<4>().0;
                        let w0 = u32::from_le_bytes([qw[0], qw[1], qw[2], qw[3]]);
                        let w1 = u32::from_le_bytes([qw[4], qw[5], qw[6], qw[7]]);
                        let w2 = u32::from_le_bytes([qw[8], qw[9], qw[10], qw[11]]);
                        let w3 = u32::from_le_bytes([qw[12], qw[13], qw[14], qw[15]]);
                        for (lane, &cw) in cols.iter().enumerate() {
                            let slot = &mut ws[cw & 15];
                            let sh = lane * 4;
                            let packed = ((w0 >> sh) & 0x0F)
                                | (((w1 >> sh) & 0x0F) << 8)
                                | (((w2 >> sh) & 0x0F) << 16)
                                | (((w3 >> sh) & 0x0F) << 24);
                            let old = u32::from_le_bytes(*slot);
                            *slot = ((old & keep_mask) | (packed << nib_shift)).to_le_bytes();
                        }
                        x = (x + 32) & 0x7FF;
                    }
                    tx += (n as u32) * 32;
                    i += n;
                    if tx >= w {
                        tr.tx = 0;
                        let next_y = ty + 1;
                        tr.ty = next_y as u16;
                        if next_y >= h {
                            tr.trxdir = 3;
                        }
                    } else {
                        tr.tx = tx as u16;
                    }
                } else {
                    let qw = &qwords[i];
                    let lo = qw_lo_u64(qw);
                    let hi = qw_hi_u64(qw);
                    if tx + 32 <= w && (x0 & 15) == 0 {
                        let y = (dsay + ty) & 0x7FF;
                        write_ct4_hex(vram_arr, dbp, dbw, x0, y, lo);
                        write_ct4_hex(vram_arr, dbp, dbw, (x0 + 16) & 0x7FF, y, hi);
                        advance_cursor_n(tr, 32, w, h);
                    } else {
                        write_hwreg(vram_arr, tr, lo);
                        write_hwreg(vram_arr, tr, hi);
                    }
                    i += 1;
                }
            }
        }
        _ => {
            for qw in qwords {
                if tr.trxdir != 0 {
                    break;
                }
                write_hwreg(vram_arr, tr, qw_lo_u64(qw));
                write_hwreg(vram_arr, tr, qw_hi_u64(qw));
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

    if vram.len() >= VRAM_LEN
        && matches!(spsm, Psm::Ct32 | Psm::Z32)
        && matches!(dpsm, Psm::Ct32 | Psm::Z32)
    {
        let s_xor = if spsm == Psm::Z32 { 24 } else { 0 };
        let d_xor = if dpsm == Psm::Z32 { 24 } else { 0 };
        let words = vram[..VRAM_LEN].as_chunks_mut::<4>().0;
        for row in 0..h {
            let dy = if rev_y { h - 1 - row } else { row };
            let srow = RowCt32::new(sbp, sbw, (ssay + dy) & 0x7FF, s_xor);
            let drow = RowCt32::new(dbp, dbw, (dsay + dy) & 0x7FF, d_xor);
            for col in 0..w {
                let dx = if rev_x { w - 1 - col } else { col };
                let sw = srow.word_addr((ssax + dx) & 0x7FF);
                let dw = drow.word_addr((dsax + dx) & 0x7FF);
                words[dw] = words[sw];
            }
        }
        return;
    }

    if vram.len() >= VRAM_LEN
        && matches!(spsm, Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S)
        && matches!(dpsm, Psm::Ct16 | Psm::Ct16S | Psm::Z16 | Psm::Z16S)
    {
        let words = vram[..VRAM_LEN].as_chunks_mut::<4>().0;
        for row in 0..h {
            let dy = if rev_y { h - 1 - row } else { row };
            let srow = RowCt16::new(sbp, sbw, (ssay + dy) & 0x7FF, spsm);
            let drow = RowCt16::new(dbp, dbw, (dsay + dy) & 0x7FF, dpsm);
            for col in 0..w {
                let dx = if rev_x { w - 1 - col } else { col };
                let (sw, ss) = srow.word_and_shift((ssax + dx) & 0x7FF);
                let (dw, ds) = drow.word_and_shift((dsax + dx) & 0x7FF);
                let px = (u32::from_le_bytes(words[sw]) >> ss) & 0xFFFF;
                let old = u32::from_le_bytes(words[dw]);
                words[dw] = ((old & !(0xFFFF << ds)) | (px << ds)).to_le_bytes();
            }
        }
        return;
    }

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

    #[test]
    fn multi_row_column_hwreg_chunks_match_pixel_by_pixel_for_all_psms() {
        for (psm, bpp, w, h, dsax, dsay) in [
            (Psm::Ct32, 32u32, 128u32, 48u32, 16u32, 6u32),
            (Psm::Z32, 32, 128, 48, 8, 2),
            (Psm::Ct16, 16, 128, 48, 16, 4),
            (Psm::Ct16S, 16, 128, 48, 32, 6),
            (Psm::Z16, 16, 128, 48, 16, 2),
            (Psm::Z16S, 16, 128, 48, 0, 8),
            (Psm::Ct8, 8, 256, 64, 32, 4),
            (Psm::Ct8, 8, 256, 64, 16, 8),
            (Psm::Ct4, 4, 256, 64, 64, 4),
            (Psm::Ct4, 4, 256, 64, 32, 12),
        ] {
            let mut vram_fast = vec![0x5Au8; VRAM_LEN];
            let mut vram_ref = vec![0x5Au8; VRAM_LEN];
            let dbp = 96u32;
            let dbw = 4u32;
            let tr_init = TransferState {
                bitbltbuf: (u64::from(dbp) << 32)
                    | (u64::from(dbw) << 48)
                    | (u64::from(psm as u8) << 56),
                trxpos: (u64::from(dsax) << 32) | (u64::from(dsay) << 48),
                trxreg: u64::from(w) | (u64::from(h) << 32),
                trxdir: 0,
                ..TransferState::default()
            };
            let total_bytes = (w as usize * h as usize * bpp as usize) / 8;
            let mut data = vec![0u8; total_bytes];
            let mut seed = 0xCAFE_BABE_1234_5678u64 ^ u64::from(psm as u8) ^ (u64::from(dsay) << 16);
            for chunk in data.chunks_exact_mut(8) {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                chunk.copy_from_slice(&seed.to_le_bytes());
            }
            let mut tr_fast = tr_init;
            write_hwreg_bytes(&mut vram_fast, &mut tr_fast, &data);

            let mut tr_ref = tr_init;
            for chunk in data.chunks_exact(8) {
                write_hwreg(&mut vram_ref, &mut tr_ref, u64::from_le_bytes(chunk.try_into().unwrap()));
            }
            assert_eq!(tr_fast.trxdir, tr_ref.trxdir, "trxdir mismatch for {psm:?}");
            assert_eq!(vram_fast, vram_ref, "VRAM mismatch for {psm:?} ({dsax},{dsay})");
        }
    }
}
