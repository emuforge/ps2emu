//! The Emotion Engine's physical memory map.
//!
//! The EE turns a virtual address into a physical one (its TLB and segments are
//! in `ps2-ee`) and the bus finds the part that answers with [`decode`]. Each
//! part is given offsets from the start of its own region, never whole
//! addresses. All of it is from ps2tek, "Memory Map" and "I/O Maps".
//!
//! Not known: what answers in the gaps between regions, and whether a region
//! repeats (mirrors) beyond its size. A test program that reads and writes
//! there would settle it; until then [`decode`] finds nothing there and the bus
//! says so in its log.

/// A part of the physical address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Region {
    /// Main RAM, 32 MB.
    Ram,
    /// The EE's I/O registers, 64 KB: see [`IoBlock`].
    Io,
    /// VU0's code memory, 4 KB.
    Vu0Code,
    /// VU0's data memory, 4 KB.
    Vu0Data,
    /// VU1's code memory, 16 KB.
    Vu1Code,
    /// VU1's data memory, 16 KB.
    Vu1Data,
    /// The GS's privileged registers, 8 KB.
    GsPrivileged,
    /// The I/O processor's RAM, 2 MB, as the EE sees it.
    IopRam,
    /// The BIOS ROM, 4 MB.
    Rom,
}

/// Where a region starts and how long it is, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// The first physical address.
    pub start: u32,
    /// Its length in bytes.
    pub len: u32,
}

impl Span {
    /// The offset of `addr` in this span, if it is in it.
    #[must_use]
    pub const fn offset(self, addr: u32) -> Option<u32> {
        let off = addr.wrapping_sub(self.start);
        if off < self.len { Some(off) } else { None }
    }
}

/// Every region, in the order of their addresses.
pub const REGIONS: [(Region, Span); 9] = [
    (Region::Ram, Span { start: 0x0000_0000, len: 32 << 20 }),
    (Region::Io, Span { start: 0x1000_0000, len: 64 << 10 }),
    (Region::Vu0Code, Span { start: 0x1100_0000, len: 4 << 10 }),
    (Region::Vu0Data, Span { start: 0x1100_4000, len: 4 << 10 }),
    (Region::Vu1Code, Span { start: 0x1100_8000, len: 16 << 10 }),
    (Region::Vu1Data, Span { start: 0x1100_C000, len: 16 << 10 }),
    (Region::GsPrivileged, Span { start: 0x1200_0000, len: 8 << 10 }),
    (Region::IopRam, Span { start: 0x1C00_0000, len: 2 << 20 }),
    (Region::Rom, Span { start: 0x1FC0_0000, len: 4 << 20 }),
];

/// The region of a physical address, and the offset in it.
#[must_use]
pub fn decode(phys: u32) -> Option<(Region, u32)> {
    REGIONS.iter().find_map(|&(region, span)| span.offset(phys).map(|off| (region, off)))
}

/// The scratchpad's virtual address. It has no physical address: the EE reaches
/// it through its virtual map and the TLB, and the DMAC through bit 31 of a
/// channel's address (ps2tek, "Memory Map", "EE COP0 Memory Management" and
/// "DMAC I/O").
pub const SCRATCHPAD_VIRTUAL: u32 = 0x7000_0000;

/// The scratchpad's size: 16 KB (ps2tek, "Memory Map").
pub const SCRATCHPAD_LEN: u32 = 16 << 10;

/// A block of the EE's I/O registers.
///
/// The blocks and where they start are ps2tek's ("I/O Maps"). How long each is
/// here is ours: each runs to where the next one starts, and the part that owns
/// it answers for the offsets in it that the document does not name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IoBlock {
    /// The four timers, at 800h apart.
    Timers,
    /// The IPU's registers.
    Ipu,
    /// The GIF's registers.
    Gif,
    /// VIF0's registers.
    Vif0,
    /// VIF1's registers.
    Vif1,
    /// VIF0's direct CPU FIFO (`10004000h`).
    Vif0Fifo,
    /// VIF1's direct CPU FIFO (`10005000h`).
    Vif1Fifo,
    /// The GIF's FIFO.
    GifFifo,
    /// The IPU's FIFOs: out at +0h, in at +10h.
    IpuFifo,
    /// The DMAC's channels, from channel 0 at +0h: see [`crate::dma::EeChannel`].
    DmacChannels,
    /// The DMAC's own registers (`D_CTRL` and on).
    Dmac,
    /// The interrupt controller (`INTC_STAT` at +0h, `INTC_MASK` at +10h).
    Intc,
    /// The SIF's registers, as the EE sees them.
    Sif,
    /// The rest of the last page, in two spans around the SIF: `KPUTCHAR` at
    /// F180h, the memory controller at F430h and F440h, and the DMAC's
    /// `D_ENABLER` (F520h) and `D_ENABLEW` (F590h). Its offsets are counted
    /// from F000h, so that they are the same in both spans.
    Misc,
}

/// Every block, with its span as an offset from the start of [`Region::Io`].
///
/// VIF0/VIF1 direct CPU FIFOs at `4000h` and `5000h` are confirmed by
/// `ps2autotests` (`tests/dma/vif/basic.elf`).
pub const IO_BLOCKS: [(IoBlock, Span); 15] = [
    (IoBlock::Timers, Span { start: 0x0000, len: 0x2000 }),
    (IoBlock::Ipu, Span { start: 0x2000, len: 0x1000 }),
    (IoBlock::Gif, Span { start: 0x3000, len: 0x800 }),
    (IoBlock::Vif0, Span { start: 0x3800, len: 0x400 }),
    (IoBlock::Vif1, Span { start: 0x3C00, len: 0x400 }),
    (IoBlock::Vif0Fifo, Span { start: 0x4000, len: 0x1000 }),
    (IoBlock::Vif1Fifo, Span { start: 0x5000, len: 0x1000 }),
    (IoBlock::GifFifo, Span { start: 0x6000, len: 0x1000 }),
    (IoBlock::IpuFifo, Span { start: 0x7000, len: 0x1000 }),
    (IoBlock::DmacChannels, Span { start: 0x8000, len: 0x6000 }),
    (IoBlock::Dmac, Span { start: 0xE000, len: 0x1000 }),
    (IoBlock::Intc, Span { start: 0xF000, len: 0x100 }),
    (IoBlock::Misc, Span { start: 0xF100, len: 0x100 }),
    (IoBlock::Sif, Span { start: 0xF200, len: 0x100 }),
    (IoBlock::Misc, Span { start: 0xF300, len: 0xD00 }),
];

/// The I/O block of an offset in [`Region::Io`], and the offset in it.
#[must_use]
pub fn decode_io(offset: u32) -> Option<(IoBlock, u32)> {
    let (block, span) =
        IO_BLOCKS.iter().copied().find(|&(_, span)| span.offset(offset).is_some())?;
    let base = if block == IoBlock::Misc { 0xF000 } else { span.start };
    Some((block, offset - base))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_do_not_overlap_and_are_in_order() {
        for pair in REGIONS.windows(2) {
            let (a, b) = (pair[0].1, pair[1].1);
            assert!(a.start + a.len <= b.start, "{:?} and {:?}", pair[0].0, pair[1].0);
        }
    }

    #[test]
    fn io_blocks_do_not_overlap_and_end_at_64_kb() {
        for pair in IO_BLOCKS.windows(2) {
            let (a, b) = (pair[0].1, pair[1].1);
            assert!(a.start + a.len <= b.start, "{:?} and {:?}", pair[0].0, pair[1].0);
        }
        let last = IO_BLOCKS[IO_BLOCKS.len() - 1].1;
        assert_eq!(last.start + last.len, 64 << 10);
    }

    #[test]
    fn the_documented_registers_land_in_their_blocks() {
        assert_eq!(decode(0x1000_F000), Some((Region::Io, 0xF000)));
        assert_eq!(decode_io(0xF010), Some((IoBlock::Intc, 0x10)));
        assert_eq!(decode_io(0xF240), Some((IoBlock::Sif, 0x40)));
        assert_eq!(decode_io(0xE010), Some((IoBlock::Dmac, 0x10)));
        assert_eq!(decode_io(0xC400), Some((IoBlock::DmacChannels, 0x4400)));
        assert_eq!(decode_io(0x1800), Some((IoBlock::Timers, 0x1800)));
        assert_eq!(decode_io(0x3C00), Some((IoBlock::Vif1, 0)));
        assert_eq!(decode_io(0x7010), Some((IoBlock::IpuFifo, 0x10)));
        assert_eq!(decode_io(0xF180), Some((IoBlock::Misc, 0x180)));
        assert_eq!(decode_io(0xF590), Some((IoBlock::Misc, 0x590)));
        assert_eq!(decode_io(0x4000), Some((IoBlock::Vif0Fifo, 0)));
        assert_eq!(decode_io(0x5000), Some((IoBlock::Vif1Fifo, 0)));
        assert_eq!(decode(0x1200_1080), Some((Region::GsPrivileged, 0x1080)));
        assert_eq!(decode(0x1FFF_FFFF), Some((Region::Rom, (4 << 20) - 1)));
        assert_eq!(decode(0x0200_0000), None);
    }
}
