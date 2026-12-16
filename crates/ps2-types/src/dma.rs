//! DMA: the channels, and the handshake with the part at each one's other end.
//!
//! A DMA controller never reaches into a part. It asks it whether it wants to
//! move data ([`DmaPeer::dreq`]), gives it or takes from it a number of units
//! ([`DmaPeer::transfer_qwords`], plus [`DmaPeer::transfer_tag_upper`] for
//! `CHCR.TTE`), and tells it when the transfer has ended ([`DmaPeer::end`]).
//! The part says how many it took or gave, so a full FIFO holds the channel up
//! without either side knowing the other's insides.
//!
//! The Emotion Engine's DMAC moves quadwords ([`DmaPeer`]); the I/O processor's
//! DMA moves 32-bit words ([`IopDmaPeer`]).

use crate::Cycle;

/// 128 bits: what the EE's DMAC moves at once (ps2tek, "DMA Controller (DMAC)").
pub type Qword = u128;

/// Which way data goes, seen from memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// From memory to the part.
    ToPeer,
    /// From the part to memory.
    FromPeer,
}

/// The part at the other end of one of the Emotion Engine's DMA channels.
///
/// In destination chain mode, the first quadword that a part gives of each
/// packet is the DMA tag (ps2tek, "DMAC Chain Mode"): SIF0 and SPR_FROM work so.
pub trait DmaPeer {
    /// Whether the part asks for a transfer at `now` (its DMA request).
    fn dreq(&mut self, now: Cycle) -> bool;
    /// Moves up to `data.len()` quadwords: takes them from `data` with
    /// [`Direction::ToPeer`], or fills `data` from its start with
    /// [`Direction::FromPeer`]. Returns how many were moved, which is fewer
    /// when the part cannot take or give more now.
    fn transfer_qwords(&mut self, dir: Direction, data: &mut [Qword], now: Cycle) -> usize;
    /// Transfers the upper 64 bits (bits 64..127) of a source-chain DMAtag
    /// before `QWC` when `CHCR.TTE` is set (ps2tek, "DMAC Chain Mode").
    ///
    /// Returns `true` if accepted, or `false` if the peer cannot accept it now
    /// (holding up the channel as a short [`Self::transfer_qwords`] does). Used
    /// by VIF0 and VIF1, where those 64 bits hold two 32-bit VIFcodes; peers
    /// without `TTE` behavior ignore it and return `true` by default.
    fn transfer_tag_upper(&mut self, _upper: u64, _now: Cycle) -> bool {
        true
    }
    /// The channel's transfer has ended.
    fn end(&mut self, now: Cycle);
}

/// The part at the other end of one of the I/O processor's DMA channels.
///
/// The same handshake as [`DmaPeer`], in 32-bit words.
pub trait IopDmaPeer {
    /// Whether the part asks for a transfer at `now`.
    fn dreq(&mut self, now: Cycle) -> bool;
    /// Moves up to `data.len()` words, as [`DmaPeer::transfer_qwords`] does.
    fn transfer_words(&mut self, dir: Direction, data: &mut [u32], now: Cycle) -> usize;
    /// The channel's transfer has ended.
    fn end(&mut self, now: Cycle);
}

/// The Emotion Engine's DMA channels, by their numbers (ps2tek, "I/O Maps" and
/// "DMAC I/O").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EeChannel {
    /// To VIF0.
    Vif0 = 0,
    /// To or from VIF1, which also feeds the GIF's PATH2.
    Vif1 = 1,
    /// To the GIF: PATH3.
    Gif = 2,
    /// From the IPU.
    IpuFrom = 3,
    /// To the IPU.
    IpuTo = 4,
    /// SIF0: from the I/O processor.
    Sif0 = 5,
    /// SIF1: to the I/O processor.
    Sif1 = 6,
    /// SIF2: either way, for PlayStation mode and debugging.
    Sif2 = 7,
    /// From the scratchpad.
    SprFrom = 8,
    /// To the scratchpad.
    SprTo = 9,
}

impl EeChannel {
    /// Every channel, by number.
    pub const ALL: [Self; 10] = [
        Self::Vif0,
        Self::Vif1,
        Self::Gif,
        Self::IpuFrom,
        Self::IpuTo,
        Self::Sif0,
        Self::Sif1,
        Self::Sif2,
        Self::SprFrom,
        Self::SprTo,
    ];

    /// The physical address of the channel's registers (ps2tek, "I/O Maps").
    #[must_use]
    pub const fn base(self) -> u32 {
        match self {
            Self::Vif0 => 0x1000_8000,
            Self::Vif1 => 0x1000_9000,
            Self::Gif => 0x1000_A000,
            Self::IpuFrom => 0x1000_B000,
            Self::IpuTo => 0x1000_B400,
            Self::Sif0 => 0x1000_C000,
            Self::Sif1 => 0x1000_C400,
            Self::Sif2 => 0x1000_C800,
            Self::SprFrom => 0x1000_D000,
            Self::SprTo => 0x1000_D400,
        }
    }
}

/// The I/O processor's DMA channels, by their numbers (ps2tek, "I/O Maps").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IopChannel {
    /// MDEC in (PlayStation mode).
    MdecIn = 0,
    /// MDEC out (PlayStation mode).
    MdecOut = 1,
    /// SIF2; the GPU in PlayStation mode.
    Sif2 = 2,
    /// The CD and DVD drive.
    Cdvd = 3,
    /// SPU2, core 0.
    Spu2Core0 = 4,
    /// PIO.
    Pio = 5,
    /// The ordering table clear (PlayStation mode).
    Otc = 6,
    /// SPU2, core 1.
    Spu2Core1 = 7,
    /// DEV9, the expansion bay.
    Dev9 = 8,
    /// SIF0: to the Emotion Engine.
    Sif0 = 9,
    /// SIF1: from the Emotion Engine.
    Sif1 = 10,
    /// SIO2 in.
    Sio2In = 11,
    /// SIO2 out.
    Sio2Out = 12,
}

impl IopChannel {
    /// The physical address of the channel's registers, as the I/O processor
    /// sees it (ps2tek, "I/O Maps"): 1F801080h on in steps of 10h for channels
    /// 0 to 6, and 1F801500h on for 7 to 12.
    #[must_use]
    pub const fn base(self) -> u32 {
        let n = self as u32;
        if n < 7 { 0x1F80_1080 + n * 0x10 } else { 0x1F80_1500 + (n - 7) * 0x10 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ee_channels_are_listed_by_their_numbers() {
        for (n, ch) in EeChannel::ALL.iter().enumerate() {
            assert_eq!(*ch as usize, n);
        }
    }

    #[test]
    fn iop_channel_bases_are_the_documented_ones() {
        assert_eq!(IopChannel::Sif2.base(), 0x1F80_10A0);
        assert_eq!(IopChannel::Otc.base(), 0x1F80_10E0);
        assert_eq!(IopChannel::Spu2Core1.base(), 0x1F80_1500);
        assert_eq!(IopChannel::Sif0.base(), 0x1F80_1520);
        assert_eq!(IopChannel::Sio2Out.base(), 0x1F80_1550);
    }
}
