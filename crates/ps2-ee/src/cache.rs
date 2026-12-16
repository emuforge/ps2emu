//! The Emotion Engine's instruction and data caches (visible behaviour).
//!
//! Structure and replacement rules are from ps2tek ("EE COP0 Caches"):
//! - Instruction cache: 16 KB total, 128 lines, 2 ways per line, 64 bytes
//!   (4 quadwords) per way. Tag holds `valid`, `lrf` and `pfn` (physical bits
//!   31..12, 20-bit tag per TX79 Rev. 2.0 p. C-9; 7-bit index is virtual bits
//!   12..6, 6-bit offset is bits 5..0).
//! - Data cache: 8 KB total, 64 lines, 2 ways per line, 64 bytes (4 quadwords)
//!   per way. Tag holds `dirty`, `valid`, `lrf`, `locked` and `pfn` (physical
//!   bits 31..12; 6-bit index is virtual bits 11..6, 6-bit offset is bits 5..0).
//!   (Note: ps2tek's ASCII bit-range header has an off-by-one on the upper
//!   index bit while its text states 7-bit icache index, 6-bit dcache index,
//!   128/64 lines, 64-byte ways, 16 KB / 8 KB total.)
//! - Replacement: Least Recently Filled (LRF). If either way is invalid, use
//!   the first invalid way; otherwise pick `way0.lrf ^ way1.lrf` and flip the
//!   selected way's `lrf` bit. In the data cache, a locked way is never
//!   evicted.
//! - Misses fill 4 quadwords (64 bytes) from physical memory through
//!   [`EeBus::read128`]; dirty data-cache evictions write 4 quadwords back
//!   through [`EeBus::write128`].
//!
//! Cache data bytes are stored in pre-allocated `Vec<u8>` buffers (no
//! allocation while running) so savestates record them compactly via
//! `forge-state`.

use forge_state::state_struct;
use ps2_types::Cycle;
use ps2_types::bus::{Cost, EeBus};

/// Bytes per cache way (4 quadwords; ps2tek, "EE COP0 Caches").
pub const LINE_BYTES: usize = 64;
/// Ways per cache line (ps2tek, "EE COP0 Caches").
pub const WAYS: usize = 2;
/// Number of lines in the 16 KB instruction cache (ps2tek, "EE COP0 Caches").
pub const ICACHE_LINES: usize = 128;
/// Number of lines in the 8 KB data cache (ps2tek, "EE COP0 Caches").
pub const DCACHE_LINES: usize = 64;
/// Total instruction cache data size in bytes (16 KB).
pub const ICACHE_DATA_LEN: usize = ICACHE_LINES * WAYS * LINE_BYTES;
/// Total data cache data size in bytes (8 KB).
pub const DCACHE_DATA_LEN: usize = DCACHE_LINES * WAYS * LINE_BYTES;

/// Tag of one way in the instruction cache (ps2tek, "EE COP0 Caches"; TX79
/// Rev. 2.0, p. C-9).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ICacheTag {
    /// Physical frame bits `phys[31:12]` (20-bit tag; `vaddr[12]` is virtual
    /// because minimum TLB page size is 4 KB).
    pub pfn: u32,
    /// `V` - way contains valid data.
    pub valid: bool,
    /// `R` - LRF replacement bit.
    pub lrf: bool,
}

state_struct!(ICacheTag { pfn, valid, lrf });

/// Tag of one way in the data cache (ps2tek, "EE COP0 Caches").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DCacheTag {
    /// Physical frame bits `phys[31:12]` (64 lines * 64 B = 4 KB per way).
    pub pfn: u32,
    /// `V` - way contains valid data.
    pub valid: bool,
    /// `D` - way was written and must be written back on eviction or flush.
    pub dirty: bool,
    /// `R` - LRF replacement bit.
    pub lrf: bool,
    /// `L` - way is locked and cannot be evicted by replacement.
    pub locked: bool,
}

state_struct!(DCacheTag { pfn, valid, dirty, lrf, locked });

/// The Emotion Engine's 16 KB instruction cache and 8 KB data cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Caches {
    /// Instruction cache tags: `[line][way]`, 128 lines x 2 ways.
    pub icache_tags: [[ICacheTag; WAYS]; ICACHE_LINES],
    /// Instruction cache data: 16 KB (`(line * 2 + way) * 64 + offset`).
    pub icache_data: Vec<u8>,
    /// Data cache tags: `[line][way]`, 64 lines x 2 ways.
    pub dcache_tags: [[DCacheTag; WAYS]; DCACHE_LINES],
    /// Data cache data: 8 KB (`(line * 2 + way) * 64 + offset`).
    pub dcache_data: Vec<u8>,
}

state_struct!(Caches { icache_tags, icache_data, dcache_tags, dcache_data });

impl Default for Caches {
    fn default() -> Self {
        Self::new()
    }
}

impl Caches {
    /// Allocates empty, invalidated instruction and data caches.
    #[must_use]
    pub fn new() -> Self {
        Self {
            icache_tags: [[ICacheTag::default(); WAYS]; ICACHE_LINES],
            icache_data: vec![0; ICACHE_DATA_LEN],
            dcache_tags: [[DCacheTag::default(); WAYS]; DCACHE_LINES],
            dcache_data: vec![0; DCACHE_DATA_LEN],
        }
    }

    /// Invalidates all tags and zeroes cache storage without reallocating.
    pub fn reset(&mut self) {
        self.icache_tags = [[ICacheTag::default(); WAYS]; ICACHE_LINES];
        if self.icache_data.len() != ICACHE_DATA_LEN {
            self.icache_data.resize(ICACHE_DATA_LEN, 0);
        }
        self.icache_data.fill(0);
        self.dcache_tags = [[DCacheTag::default(); WAYS]; DCACHE_LINES];
        if self.dcache_data.len() != DCACHE_DATA_LEN {
            self.dcache_data.resize(DCACHE_DATA_LEN, 0);
        }
        self.dcache_data.fill(0);
    }

    /// Ensures backing buffers have the expected sizes after a savestate load.
    pub fn normalize_after_load(&mut self) {
        if self.icache_data.len() != ICACHE_DATA_LEN {
            self.icache_data.resize(ICACHE_DATA_LEN, 0);
        }
        if self.dcache_data.len() != DCACHE_DATA_LEN {
            self.dcache_data.resize(DCACHE_DATA_LEN, 0);
        }
    }

    #[inline]
    const fn icache_slice_start(line: usize, way: usize) -> usize {
        (line * WAYS + way) * LINE_BYTES
    }

    #[inline]
    const fn dcache_slice_start(line: usize, way: usize) -> usize {
        (line * WAYS + way) * LINE_BYTES
    }

    /// Fetches a 32-bit instruction word through the 16 KB instruction cache
    /// (ps2tek, "EE COP0 Caches").
    pub fn fetch32(
        &mut self,
        vaddr: u32,
        phys: u32,
        now: Cycle,
        bus: &mut impl EeBus,
    ) -> (u32, Cost) {
        let line = ((vaddr >> 6) & 0x7F) as usize;
        let offset = (vaddr & 0x3C) as usize;
        let pfn = phys >> 12;

        let hit_way = self.icache_tags[line].iter().position(|tag| tag.valid && tag.pfn == pfn);

        let (way, cost) = if let Some(way) = hit_way {
            (way, 0)
        } else {
            let way = if !self.icache_tags[line][0].valid {
                0
            } else if !self.icache_tags[line][1].valid {
                1
            } else {
                usize::from(self.icache_tags[line][0].lrf ^ self.icache_tags[line][1].lrf)
            };

            let fill_base = phys & !0x3F;
            let start = Self::icache_slice_start(line, way);
            let mut cost: Cost = 0;
            for qw in 0..4u32 {
                let (val, c) = bus.read128(fill_base + qw * 16, now);
                cost = cost.saturating_add(c);
                let dst = start + (qw as usize) * 16;
                self.icache_data[dst..dst + 16].copy_from_slice(&val.to_le_bytes());
            }
            // ps2tek ("EE COP0 Caches"): filling 4 quadwords takes at least
            // four bus cycles (8 EE cycles).
            if cost < 8 {
                cost = 8;
            }
            let prev_lrf = self.icache_tags[line][way].lrf;
            self.icache_tags[line][way] = ICacheTag { pfn, valid: true, lrf: !prev_lrf };
            (way, cost)
        };

        let at = Self::icache_slice_start(line, way) + offset;
        let word = u32::from_le_bytes([
            self.icache_data[at],
            self.icache_data[at + 1],
            self.icache_data[at + 2],
            self.icache_data[at + 3],
        ]);
        (word, cost)
    }

    /// Writes back a dirty data-cache way to physical memory through `bus`.
    fn writeback_dcache_way(
        &mut self,
        line: usize,
        way: usize,
        now: Cycle,
        bus: &mut impl EeBus,
    ) -> Cost {
        let tag = self.dcache_tags[line][way];
        if !(tag.valid && tag.dirty) {
            return 0;
        }
        let base_phys = (tag.pfn << 12) | ((line as u32) << 6);
        let start = Self::dcache_slice_start(line, way);
        let mut cost: Cost = 0;
        for qw in 0..4u32 {
            let src = start + (qw as usize) * 16;
            let mut bytes = [0u8; 16];
            bytes.copy_from_slice(&self.dcache_data[src..src + 16]);
            let val = u128::from_le_bytes(bytes);
            cost = cost.saturating_add(bus.write128(base_phys + qw * 16, val, now));
        }
        self.dcache_tags[line][way].dirty = false;
        cost
    }

    /// Ensures the line containing `(vaddr, phys)` is resident in the data
    /// cache, returning `(line, way, cost)` (ps2tek, "EE COP0 Caches").
    fn dcache_lookup_or_fill(
        &mut self,
        vaddr: u32,
        phys: u32,
        now: Cycle,
        bus: &mut impl EeBus,
    ) -> (usize, usize, Cost) {
        let line = ((vaddr >> 6) & 0x3F) as usize;
        let pfn = phys >> 12;

        if let Some(way) = self.dcache_tags[line].iter().position(|tag| tag.valid && tag.pfn == pfn)
        {
            return (line, way, 0);
        }

        // LRF selection with lock override (ps2tek, "EE COP0 Caches").
        let way = if self.dcache_tags[line][0].locked {
            1
        } else if self.dcache_tags[line][1].locked || !self.dcache_tags[line][0].valid {
            0
        } else if !self.dcache_tags[line][1].valid {
            1
        } else {
            usize::from(self.dcache_tags[line][0].lrf ^ self.dcache_tags[line][1].lrf)
        };

        let mut cost = self.writeback_dcache_way(line, way, now, bus);
        let fill_base = phys & !0x3F;
        let start = Self::dcache_slice_start(line, way);
        let mut fill_cost: Cost = 0;
        for qw in 0..4u32 {
            let (val, c) = bus.read128(fill_base + qw * 16, now);
            fill_cost = fill_cost.saturating_add(c);
            let dst = start + (qw as usize) * 16;
            self.dcache_data[dst..dst + 16].copy_from_slice(&val.to_le_bytes());
        }
        if fill_cost < 8 {
            fill_cost = 8;
        }
        cost = cost.saturating_add(fill_cost);

        let prev = self.dcache_tags[line][way];
        self.dcache_tags[line][way] =
            DCacheTag { pfn, valid: true, dirty: false, lrf: !prev.lrf, locked: prev.locked };
        (line, way, cost)
    }

    /// Reads `N` bytes (1, 2, 4, 8, or 16, aligned within a 64-byte line)
    /// through the data cache.
    pub fn dcache_read<const N: usize>(
        &mut self,
        vaddr: u32,
        phys: u32,
        now: Cycle,
        bus: &mut impl EeBus,
    ) -> ([u8; N], Cost) {
        let (line, way, cost) = self.dcache_lookup_or_fill(vaddr, phys, now, bus);
        let offset = (vaddr & 0x3F) as usize;
        let start = Self::dcache_slice_start(line, way) + offset;
        let mut out = [0u8; N];
        out.copy_from_slice(&self.dcache_data[start..start + N]);
        (out, cost)
    }

    /// Writes `N` bytes (1, 2, 4, 8, or 16, aligned within a 64-byte line)
    /// through the write-back data cache, marking the way dirty.
    pub fn dcache_write<const N: usize>(
        &mut self,
        vaddr: u32,
        phys: u32,
        bytes: [u8; N],
        now: Cycle,
        bus: &mut impl EeBus,
    ) -> Cost {
        let (line, way, cost) = self.dcache_lookup_or_fill(vaddr, phys, now, bus);
        let offset = (vaddr & 0x3F) as usize;
        let start = Self::dcache_slice_start(line, way) + offset;
        self.dcache_data[start..start + N].copy_from_slice(&bytes);
        self.dcache_tags[line][way].dirty = true;
        cost
    }

    /// Invalidates one indexed instruction-cache line and way (`CACHE IXIN`,
    /// TX79 Rev. 2.0, p. C-9). `LRF` is unchanged.
    pub fn icache_index_invalidate(&mut self, line: usize, way: usize) {
        if line < ICACHE_LINES && way < WAYS {
            self.icache_tags[line][way].valid = false;
        }
    }

    /// Reads an instruction-cache tag into the `TagLo` format (`CACHE IXLTG`,
    /// TX79 Rev. 2.0, p. C-9): bit 4 = `LRF`, bit 5 = `Valid`, bits 31..12 =
    /// `Tag[19:0]`.
    #[must_use]
    pub fn icache_index_load_tag(&self, line: usize, way: usize) -> u32 {
        if line >= ICACHE_LINES || way >= WAYS {
            return 0;
        }
        let tag = self.icache_tags[line][way];
        (tag.pfn << 12) | (u32::from(tag.valid) << 5) | (u32::from(tag.lrf) << 4)
    }

    /// Writes an instruction-cache tag from `TagLo` (`CACHE IXSTG`, TX79
    /// Rev. 2.0, p. C-9).
    pub fn icache_index_store_tag(&mut self, line: usize, way: usize, tag_lo: u32) {
        if line < ICACHE_LINES && way < WAYS {
            self.icache_tags[line][way] = ICacheTag {
                pfn: tag_lo >> 12,
                valid: (tag_lo & (1 << 5)) != 0,
                lrf: (tag_lo & (1 << 4)) != 0,
            };
        }
    }

    /// Reads one 32-bit word from the instruction-cache data array (`CACHE IXLDT`,
    /// TX79 Rev. 2.0, p. C-10).
    #[must_use]
    pub fn icache_index_load_data(&self, vaddr: u32, way: usize) -> u32 {
        let line = ((vaddr >> 6) & 0x7F) as usize;
        let offset = (vaddr & 0x3C) as usize;
        if way >= WAYS {
            return 0;
        }
        let at = Self::icache_slice_start(line, way) + offset;
        u32::from_le_bytes([
            self.icache_data[at],
            self.icache_data[at + 1],
            self.icache_data[at + 2],
            self.icache_data[at + 3],
        ])
    }

    /// Writes one 32-bit word to the instruction-cache data array (`CACHE IXSDT`,
    /// TX79 Rev. 2.0, p. C-10).
    pub fn icache_index_store_data(&mut self, vaddr: u32, way: usize, word: u32) {
        let line = ((vaddr >> 6) & 0x7F) as usize;
        let offset = (vaddr & 0x3C) as usize;
        if way < WAYS {
            let at = Self::icache_slice_start(line, way) + offset;
            self.icache_data[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }

    /// Fills one 64-byte line into the instruction cache via LRF replacement
    /// (`CACHE IFL`, TX79 Rev. 2.0, p. C-10).
    ///
    /// If `phys[31:12]` is already valid in one way of the set, that way is
    /// refreshed in place so `IFL` cannot create duplicate valid tags in both
    /// ways.
    pub fn icache_fill(&mut self, vaddr: u32, phys: u32, now: Cycle, bus: &mut impl EeBus) -> Cost {
        let line = ((vaddr >> 6) & 0x7F) as usize;
        let pfn = phys >> 12;
        let way = if let Some(hit_way) =
            self.icache_tags[line].iter().position(|tag| tag.valid && tag.pfn == pfn)
        {
            hit_way
        } else if !self.icache_tags[line][0].valid {
            0
        } else if !self.icache_tags[line][1].valid {
            1
        } else {
            usize::from(self.icache_tags[line][0].lrf ^ self.icache_tags[line][1].lrf)
        };
        let fill_base = phys & !0x3F;
        let start = Self::icache_slice_start(line, way);
        let mut cost: Cost = 0;
        for qw in 0..4u32 {
            let (val, c) = bus.read128(fill_base + qw * 16, now);
            cost = cost.saturating_add(c);
            let dst = start + (qw as usize) * 16;
            self.icache_data[dst..dst + 16].copy_from_slice(&val.to_le_bytes());
        }
        if cost < 8 {
            cost = 8;
        }
        let prev_lrf = self.icache_tags[line][way].lrf;
        self.icache_tags[line][way] = ICacheTag { pfn, valid: true, lrf: !prev_lrf };
        cost
    }

    /// Invalidates a matching instruction-cache way for `(vaddr, phys)` (`CACHE
    /// IHIN`, TX79 Rev. 2.0, p. C-9).
    ///
    /// Per TX79 Rev. 2.0 Table 4-12 (p. 4-17), `Status.CH` records Data Cache
    /// hit-invalidate / hit-writeback-invalidate results only, not `IHIN`.
    pub fn icache_hit_invalidate(&mut self, vaddr: u32, phys: u32) {
        let line = ((vaddr >> 6) & 0x7F) as usize;
        let pfn = phys >> 12;
        for tag in &mut self.icache_tags[line] {
            if tag.valid && tag.pfn == pfn {
                tag.valid = false;
                return;
            }
        }
    }

    /// Reads a data-cache tag into `TagLo` format (`CACHE DXLTG`, TX79 Rev. 2.0,
    /// p. C-11): bit 3 = `Lock`, bit 4 = `LRF`, bit 5 = `Valid`, bit 6 = `Dirty`,
    /// bits 31..12 = `Tag[31:12]`.
    #[must_use]
    pub fn dcache_index_load_tag(&self, line: usize, way: usize) -> u32 {
        if line >= DCACHE_LINES || way >= WAYS {
            return 0;
        }
        let tag = self.dcache_tags[line][way];
        (tag.pfn << 12)
            | (u32::from(tag.dirty) << 6)
            | (u32::from(tag.valid) << 5)
            | (u32::from(tag.lrf) << 4)
            | (u32::from(tag.locked) << 3)
    }

    /// Writes a data-cache tag from `TagLo` (`CACHE DXSTG`, TX79 Rev. 2.0,
    /// p. C-11: `Dirty = TagLo[6] & TagLo[5]`).
    pub fn dcache_index_store_tag(&mut self, line: usize, way: usize, tag_lo: u32) {
        if line < DCACHE_LINES && way < WAYS {
            let valid = (tag_lo & (1 << 5)) != 0;
            self.dcache_tags[line][way] = DCacheTag {
                pfn: tag_lo >> 12,
                valid,
                dirty: valid && (tag_lo & (1 << 6)) != 0,
                lrf: (tag_lo & (1 << 4)) != 0,
                locked: (tag_lo & (1 << 3)) != 0,
            };
        }
    }

    /// Reads one 32-bit word from the data-cache data array (`CACHE DXLDT`,
    /// TX79 Rev. 2.0, p. C-12).
    #[must_use]
    pub fn dcache_index_load_data(&self, vaddr: u32, way: usize) -> u32 {
        let line = ((vaddr >> 6) & 0x3F) as usize;
        let offset = (vaddr & 0x3C) as usize;
        if way >= WAYS {
            return 0;
        }
        let at = Self::dcache_slice_start(line, way) + offset;
        u32::from_le_bytes([
            self.dcache_data[at],
            self.dcache_data[at + 1],
            self.dcache_data[at + 2],
            self.dcache_data[at + 3],
        ])
    }

    /// Writes one 32-bit word to the data-cache data array (`CACHE DXSDT`,
    /// TX79 Rev. 2.0, p. C-12).
    pub fn dcache_index_store_data(&mut self, vaddr: u32, way: usize, word: u32) {
        let line = ((vaddr >> 6) & 0x3F) as usize;
        let offset = (vaddr & 0x3C) as usize;
        if way < WAYS {
            let at = Self::dcache_slice_start(line, way) + offset;
            self.dcache_data[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }

    /// Writes back (when `writeback` is true) and invalidates one indexed
    /// data-cache way (`CACHE DXWBIN` / `DXIN`, TX79 Rev. 2.0, Table C-2).
    /// Clears `Lock`, `Dirty` and `Valid`, leaving `LRF` unchanged.
    pub fn dcache_index_invalidate(
        &mut self,
        line: usize,
        way: usize,
        writeback: bool,
        now: Cycle,
        bus: &mut impl EeBus,
    ) -> Cost {
        if line >= DCACHE_LINES || way >= WAYS {
            return 0;
        }
        let cost = if writeback { self.writeback_dcache_way(line, way, now, bus) } else { 0 };
        self.dcache_tags[line][way].valid = false;
        self.dcache_tags[line][way].dirty = false;
        self.dcache_tags[line][way].locked = false;
        cost
    }

    /// Hit-based data-cache writeback and/or invalidate for `(vaddr, phys)`,
    /// returning `(hit, cost)` so the caller can update `Status.CH` (`CACHE
    /// DHIN`, `DHWBIN`, `DHWOIN`, TX79 Rev. 2.0, Table C-2).
    pub fn dcache_hit_op(
        &mut self,
        vaddr: u32,
        phys: u32,
        writeback: bool,
        invalidate: bool,
        now: Cycle,
        bus: &mut impl EeBus,
    ) -> (bool, Cost) {
        let line = ((vaddr >> 6) & 0x3F) as usize;
        let pfn = phys >> 12;
        if let Some(way) = self.dcache_tags[line].iter().position(|tag| tag.valid && tag.pfn == pfn)
        {
            let cost = if writeback { self.writeback_dcache_way(line, way, now, bus) } else { 0 };
            if invalidate {
                self.dcache_tags[line][way].valid = false;
                self.dcache_tags[line][way].dirty = false;
                self.dcache_tags[line][way].locked = false;
            }
            return (true, cost);
        }
        (false, 0)
    }

    /// Flushes all dirty data-cache lines to `bus` without invalidating them.
    pub fn flush_all_dcache(&mut self, now: Cycle, bus: &mut impl EeBus) -> Cost {
        let mut cost: Cost = 0;
        for line in 0..DCACHE_LINES {
            for way in 0..WAYS {
                cost = cost.saturating_add(self.writeback_dcache_way(line, way, now, bus));
            }
        }
        cost
    }
}
