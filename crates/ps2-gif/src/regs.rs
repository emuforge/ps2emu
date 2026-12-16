//! GIF I/O register offsets and bit definitions.
//!
//! All register offsets and bit meanings are from ps2tek ("I/O Maps" and
//! "GIF I/O"), at the commit named in `docs/hw/README.md`.

/// Register offsets from the start of [`ps2_types::map::IoBlock::Gif`]
/// (`0x1000_3000`; ps2tek, "I/O Maps" and "GIF I/O").
pub mod offset {
    /// `10003000h` `GIF_CTRL` (W): bit 0 reset, bit 3 temporary stop.
    pub const CTRL: u32 = 0x00;
    /// `10003010h` `GIF_MODE` (W): bit 0 mask PATH3, bit 2 intermittent mode.
    pub const MODE: u32 = 0x10;
    /// `10003020h` `GIF_STAT` (R): GIF status.
    pub const STAT: u32 = 0x20;
    /// `10003040h` `GIF_TAG0` (R, paused only): bits 0..=31 of last GIFtag.
    pub const TAG0: u32 = 0x40;
    /// `10003050h` `GIF_TAG1` (R, paused only): bits 32..=63 of last GIFtag.
    pub const TAG1: u32 = 0x50;
    /// `10003060h` `GIF_TAG2` (R, paused only): bits 64..=95 of last GIFtag.
    pub const TAG2: u32 = 0x60;
    /// `10003070h` `GIF_TAG3` (R, paused only): bits 96..=127 of last GIFtag.
    pub const TAG3: u32 = 0x70;
    /// `10003080h` `GIF_CNT` (R, paused only): transfer status counter.
    pub const CNT: u32 = 0x80;
    /// `10003090h` `GIF_P3CNT` (R, paused only): interrupted PATH3 loop counter.
    pub const P3CNT: u32 = 0x90;
    /// `100030A0h` `GIF_P3TAG` (R, paused only): interrupted PATH3 GIFtag bits
    /// 0..=31.
    pub const P3TAG: u32 = 0xA0;
}

/// Bit masks for `GIF_CTRL` (`10003000h`; ps2tek, "GIF I/O").
pub mod ctrl {
    /// Bit 0: reset GIF.
    pub const RST: u32 = 1;
    /// Bit 3: temporary stop (`1` = stop transfers, `0` = restart transfers).
    pub const PSE: u32 = 1 << 3;
}

/// Bit masks for `GIF_MODE` (`10003010h`; ps2tek, "GIF I/O").
pub mod mode {
    /// Bit 0: mask PATH3 (`1` = mask; deferred until ongoing GIF DMA ends).
    pub const M3R: u32 = 1;
    /// Bit 2: intermittent mode (exact interruption rules not known; see
    /// `docs/hw/gif.md`).
    pub const IMT: u32 = 1 << 2;
}

/// Bit positions and masks for `GIF_STAT` (`10003020h`; ps2tek, "GIF I/O").
pub mod stat {
    /// Bit 0: PATH3 masked by `GIF_MODE`.
    pub const M3R: u32 = 1;
    /// Bit 1: PATH3 masked by VIF1 `MSKPATH3`.
    pub const M3P: u32 = 1 << 1;
    /// Bit 2: intermittent mode activated.
    pub const IMT: u32 = 1 << 2;
    /// Bit 3: temporary stop (`GIF_CTRL` bit 3).
    pub const PSE: u32 = 1 << 3;
    /// Bit 5: PATH3 interrupted (ps2tek: "by intermittent mode?").
    pub const IP3: u32 = 1 << 5;
    /// Bit 6: PATH3 queued.
    pub const P3Q: u32 = 1 << 6;
    /// Bit 7: PATH2 queued.
    pub const P2Q: u32 = 1 << 7;
    /// Bit 8: PATH1 queued.
    pub const P1Q: u32 = 1 << 8;
    /// Bit 9: output path (`1` = transfer ongoing).
    pub const OPH: u32 = 1 << 9;
    /// Bits 10..=11 shift: active path (`0=Idle`, `1=PATH1`, `2=PATH2`,
    /// `3=PATH3`).
    pub const APU_SHIFT: u32 = 10;
    /// Bit 12: transfer direction (`0=EE->GS`, `1=GS->EE`).
    pub const DIR: u32 = 1 << 12;
    /// Bits 24..=28 shift: quadwords in the PATH3 FIFO (`0..=16`).
    pub const FQC_SHIFT: u32 = 24;
}
