//! PlayStation 2 8 MB Flash Memory Card protocol and superblock helpers.
//!
//! All commands, default geometry (`512`-byte page + `16`-byte ECC spare, `16` pages per erase
//! block, `16,384` total pages), and superblock fields come from ps2tek, "SIO2 PS2 Memcards"
//! and "SIO2 PS2 Memcard Filesystem".
//!
//! Flash memory bytes live outside the savestate (`docs/savestates.md` and Commandment 6:
//! loading a savestate never overwrites player save data).

use forge_state::state_struct;

/// Peripheral selection byte for a memory card (ps2tek, "SIO2 Registers").
pub const PERIPHERAL_ID: u8 = 0x81;

/// User data bytes per page on a standard Sony 8 MB memory card (ps2tek, "SIO2 PS2 Memcards").
pub const PAGE_DATA_SIZE: u16 = 512;
/// ECC spare bytes per page (ps2tek, "SIO2 PS2 Memcards").
pub const PAGE_SPARE_SIZE: u16 = 16;
/// Raw bytes per page including ECC spare (`512 + 16 = 528`).
pub const RAW_PAGE_SIZE: usize = (PAGE_DATA_SIZE + PAGE_SPARE_SIZE) as usize;
/// Pages per erase block on a standard 8 MB card (`16`).
pub const PAGES_PER_ERASE_BLOCK: u16 = 16;
/// Total pages on a standard 8 MB card (`16,384`).
pub const TOTAL_PAGES: u32 = 16_384;
/// Total raw byte size of a standard 8 MB memory card (`528 * 16,384 = 8,650,752`).
pub const CARD_BYTE_SIZE: usize = RAW_PAGE_SIZE * TOTAL_PAGES as usize;
/// Default command terminator byte on reset (`0x55`, ps2tek "SIO2 PS2 Memcards").
pub const DEFAULT_TERMINATOR: u8 = 0x55;
/// Standard reply acknowledgement byte (`0x2B`, ps2tek "SIO2 PS2 Memcards").
pub const REPLY_ACK: u8 = 0x2B;
/// Superblock magic string (28 bytes, ps2tek "SIO2 PS2 Memcard Filesystem").
pub const SUPERBLOCK_MAGIC: &[u8; 28] = b"Sony PS2 Memory Card Format ";
/// Standard Sony 8 MB memory card `card_flags` (`0x2B`: `CF_USE_ECC | 0x02 | CF_BAD_BLOCK | 0x20`,
/// with erased flash bytes reading as `0xFF`).
pub const DEFAULT_CARD_FLAGS: u8 = 0x2B;

/// Precomputed 256-entry Sony PS2 memory card Hamming ECC column/overall parity table.
const ECC_XOR_TABLE: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let p_all = (b.count_ones() & 1) as u8;
        let p_hi4 = ((b & 0xF0).count_ones() & 1) as u8;
        let p_cc = ((b & 0xCC).count_ones() & 1) as u8;
        let p_aa = ((b & 0xAA).count_ones() & 1) as u8;
        let p_lo4 = ((b & 0x0F).count_ones() & 1) as u8;
        let p_33 = ((b & 0x33).count_ones() & 1) as u8;
        let p_55 = ((b & 0x55).count_ones() & 1) as u8;
        table[i] = (p_all << 7)
            | (p_hi4 << 6)
            | (p_cc << 5)
            | (p_aa << 4)
            | (p_lo4 << 2)
            | (p_33 << 1)
            | p_55;
        i += 1;
    }
    table
};

/// Computes the 3-byte inverted Hamming ECC for one 128-byte memory card chunk
/// (matching Sony `mcman`/`libmc` ECC format for cards with `CF_USE_ECC` set).
#[must_use]
pub fn compute_ecc_128(chunk: &[u8; 128]) -> [u8; 3] {
    let mut cp = 0u8;
    let mut lp0 = 0u8;
    let mut lp1 = 0u8;
    for (idx, &byte) in chunk.iter().enumerate() {
        let x = ECC_XOR_TABLE[usize::from(byte)];
        cp ^= x;
        if (x & 0x80) != 0 {
            lp0 ^= !idx as u8;
            lp1 ^= idx as u8;
        }
    }
    [!cp & 0x77, !lp0 & 0x7F, !lp1 & 0x7F]
}

/// Computes the 16-byte ECC spare area (four 3-byte chunk ECCs followed by four `0xFF` bytes)
/// for one 512-byte memory card page.
#[must_use]
pub fn compute_page_ecc(page: &[u8; PAGE_DATA_SIZE as usize]) -> [u8; PAGE_SPARE_SIZE as usize] {
    let mut spare = [0xFFu8; PAGE_SPARE_SIZE as usize];
    for (chunk_idx, chunk) in page.as_chunks::<128>().0.iter().enumerate() {
        let ecc = compute_ecc_128(chunk);
        let dst = chunk_idx * 3;
        spare[dst..dst + 3].copy_from_slice(&ecc);
    }
    spare
}

/// Protocol state of one PS2 memory card slot (saved in the `SIO2` savestate section;
/// the 8 MB flash bytes themselves are stored separately so savestates never lose saves).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemcardState {
    /// Whether a memory card is inserted in this slot.
    pub connected: bool,
    /// Current command terminator byte (defaults to `0x55`, changed via `27h Set Terminator`).
    pub terminator: u8,
    /// Page (sector) address selected by `21h` / `22h` / `23h`.
    pub active_page: u32,
    /// Byte offset within the current raw 528-byte page for `42h Write Data` / `43h Read Data`.
    pub byte_offset: u16,
    /// Reported data bytes per page (default `512`).
    pub page_size: u16,
    /// Reported pages per erase block (default `16`).
    pub erase_block_pages: u16,
    /// Reported total page count (default `16,384`).
    pub total_pages: u32,
}

impl Default for MemcardState {
    fn default() -> Self {
        Self {
            connected: false,
            terminator: DEFAULT_TERMINATOR,
            active_page: 0,
            byte_offset: 0,
            page_size: PAGE_DATA_SIZE,
            erase_block_pages: PAGES_PER_ERASE_BLOCK,
            total_pages: TOTAL_PAGES,
        }
    }
}

state_struct!(MemcardState {
    connected,
    terminator,
    active_page,
    byte_offset,
    page_size,
    erase_block_pages,
    total_pages,
});

impl MemcardState {
    /// Creates a connected standard 8 MB PS2 memory card state.
    #[must_use]
    pub fn standard_8mb() -> Self {
        Self { connected: true, ..Self::default() }
    }

    /// Resets memory card protocol state back to power-on defaults while
    /// preserving physical insertion (`connected`) and card geometry.
    pub fn reset_power_on(&mut self) {
        self.terminator = DEFAULT_TERMINATOR;
        self.active_page = 0;
        self.byte_offset = 0;
    }

    /// Raw bytes per page (`page_size + 16`).
    #[must_use]
    pub const fn raw_page_size(&self) -> usize {
        self.page_size as usize + PAGE_SPARE_SIZE as usize
    }

    /// Processes one memory card command frame `cmd` (starting with peripheral byte `0x81`)
    /// against `storage` (raw card flash bytes) and writes the reply into `out`.
    ///
    /// Returns `0` when disconnected. Allocates no heap memory.
    pub fn execute(&mut self, storage: &mut [u8], cmd: &[u8], out: &mut [u8]) -> usize {
        if !self.connected || cmd.len() < 2 || out.len() < cmd.len() {
            return 0;
        }
        let len = cmd.len();
        out[..len].fill(0xFF);
        let opcode = cmd[1];
        let term = self.terminator;

        // Every PS2 SIO2 memory card transaction clocks out `0xFF` during both byte 0
        // (peripheral address `0x81`) and byte 1 (command opcode), so the card's first
        // response byte (`0x2B` ACK or payload) begins at byte index 2 (or after
        // command parameters).
        match opcode {
            // 11h Probe / 12h Flush / 81h Read/Write End:
            // Command: [81, op, 00, 00] (4 B) -> Reply: [FF, FF, 2B, term]
            0x11 | 0x12 | 0x81 => {
                if len >= 4 {
                    out[2] = REPLY_ACK;
                    out[3] = term;
                }
            }
            // 21h Start Erase / 22h Start Write / 23h Start Read:
            // Command: [81, op, addr0..addr3, xor, 00, 00] (9 B)
            // Reply:   [FF, FF, FF, FF, FF, FF, FF, 2B, term]
            0x21..=0x23 => {
                if len >= 6 {
                    self.active_page = u32::from_le_bytes([cmd[2], cmd[3], cmd[4], cmd[5]]);
                    self.byte_offset = 0;
                }
                if len >= 9 {
                    out[7] = REPLY_ACK;
                    out[8] = term;
                }
            }
            // 26h Get Specs:
            // Command: [81, 26, 00*11] (13 B)
            // Reply:   [FF, FF, 2B, page_size(2 LE), erase_block(2 LE), total_pages(4 LE), xor, term]
            0x26 => {
                if len >= 13 {
                    let ps = self.page_size.to_le_bytes();
                    let eb = self.erase_block_pages.to_le_bytes();
                    let tp = self.total_pages.to_le_bytes();
                    let xor = ps[0] ^ ps[1] ^ eb[0] ^ eb[1] ^ tp[0] ^ tp[1] ^ tp[2] ^ tp[3];
                    out[2] = REPLY_ACK;
                    out[3] = ps[0];
                    out[4] = ps[1];
                    out[5] = eb[0];
                    out[6] = eb[1];
                    out[7] = tp[0];
                    out[8] = tp[1];
                    out[9] = tp[2];
                    out[10] = tp[3];
                    out[11] = xor;
                    out[12] = term;
                }
            }
            // 27h Set Terminator:
            // Command: [81, 27, new_term, 00, 00] (5 B) -> Reply: [FF, FF, FF, 2B, old_term]
            0x27 => {
                if len >= 5 {
                    let old = self.terminator;
                    self.terminator = cmd[2];
                    out[3] = REPLY_ACK;
                    out[4] = old;
                }
            }
            // 28h Get Terminator:
            // Command: [81, 28, 00, 00, 00] (5 B) -> Reply: [FF, FF, 2B, term, 55]
            0x28 => {
                if len >= 5 {
                    out[2] = REPLY_ACK;
                    out[3] = term;
                    out[4] = DEFAULT_TERMINATOR;
                }
            }
            // 42h Write Data:
            // Command: [81, 42, size, data[0..size], xor, 00, 00] (size + 6 B)
            // Reply:   [FF, FF, 2B, term, ..., 2B, term]
            0x42 => {
                if len >= 6 {
                    let count = usize::from(cmd[2]).min(len.saturating_sub(6));
                    let raw_page = self.raw_page_size();
                    let base = (self.active_page as usize)
                        .saturating_mul(raw_page)
                        .saturating_add(usize::from(self.byte_offset));
                    for i in 0..count {
                        if let Some(dst_idx) = base.checked_add(i)
                            && dst_idx < storage.len()
                        {
                            storage[dst_idx] = cmd[3 + i];
                        }
                    }
                    self.byte_offset = self.byte_offset.saturating_add(count as u16);
                    out[2] = REPLY_ACK;
                    out[3] = term;
                    out[len - 2] = REPLY_ACK;
                    out[len - 1] = term;
                }
            }
            // 43h Read Data (note: ps2tek's table body has a typo "Command: 42" under 43h):
            // Command: [81, 43, size, 00*(size+3)] (size + 6 B; retail XMCMAN issues up to
            //          250-byte / 0xFA chunks in 256-byte frames for multi-page reads)
            // Reply:   [FF, FF, 2B, term, data[0..size], xor, term]
            0x43 => {
                if len >= 6 {
                    let count = usize::from(cmd[2]).min(len.saturating_sub(6));
                    let raw_page = self.raw_page_size();
                    let base = (self.active_page as usize)
                        .saturating_mul(raw_page)
                        .saturating_add(usize::from(self.byte_offset));
                    out[2] = REPLY_ACK;
                    out[3] = term;
                    let mut xor = 0u8;
                    for i in 0..count {
                        let b = base
                            .checked_add(i)
                            .and_then(|idx| storage.get(idx).copied())
                            .unwrap_or(0xFF);
                        out[4 + i] = b;
                        xor ^= b;
                    }
                    self.byte_offset = self.byte_offset.saturating_add(count as u16);
                    out[4 + count] = xor;
                    out[len - 1] = term;
                }
            }
            // 82h Erase Block: fills `(page_size + 16) * erase_block_pages` bytes with 0xFF.
            // Command: [81, 82, 00, 00] (4 B) -> Reply: [FF, FF, 2B, term]
            0x82 => {
                let raw_page = self.raw_page_size();
                let block_pages = u32::from(self.erase_block_pages).max(1);
                let aligned_page = (self.active_page / block_pages) * block_pages;
                let start = (aligned_page as usize).saturating_mul(raw_page);
                let block_bytes = (block_pages as usize).saturating_mul(raw_page);
                let end = start.saturating_add(block_bytes).min(storage.len());
                if start < end {
                    storage[start..end].fill(0xFF);
                }
                if len >= 4 {
                    out[2] = REPLY_ACK;
                    out[3] = term;
                }
            }
            // BFh UnkBF / F3h AuthF3 / F7h AuthF7:
            // Command: [81, op, xx, 00, 00] (5 B) -> Reply: [FF, FF, FF, 2B, term]
            0xBF | 0xF3 | 0xF7 => {
                if len >= 5 {
                    out[3] = REPLY_ACK;
                    out[4] = term;
                }
            }
            // F0h AuthXorF0: ps2tek notes exact SECRMAN XOR algorithm as TODO ("not known").
            0xF0 => {
                if len >= 5 {
                    out[3] = REPLY_ACK;
                    out[len - 1] = term;
                }
            }
            // Unknown or non-PS2 commands (e.g. PS1 memory card probe `81 52 00`):
            // leave reply pulled high (`0xFF`) and return `0` so SIO2 reports no ACK
            // (`RECV1 = 0x1D100`) instead of falsely acknowledging with `2B`.
            _ => {
                out[..len].fill(0xFF);
                return 0;
            }
        }
        len
    }
}

/// Parsed fields of a PS2 memory card superblock (page 0, ps2tek "SIO2 PS2 Memcard Filesystem").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Superblock {
    /// Bytes per page (default `512`).
    pub page_size: u16,
    /// Pages per cluster (default `2`).
    pub pages_per_cluster: u16,
    /// Pages per erase block (default `16`).
    pub pages_per_erase_block: u16,
    /// Total clusters in the card (default `8,192`).
    pub total_clusters: u32,
    /// First allocatable cluster offset.
    pub alloc_offset: u32,
    /// Cluster count after `alloc_offset`.
    pub alloc_end: u32,
    /// Root directory cluster relative to `alloc_offset` (default `0`).
    pub root_dir_cluster: u32,
    /// Primary backup erase block (default `1,023`).
    pub backup_block1: u32,
    /// Secondary backup erase block (default `1,022`).
    pub backup_block2: u32,
    /// Memory card type (`2` = PS2 memory card).
    pub card_type: u8,
    /// Card flags (default `0x2B`: ECC enabled, bad-block support, erased = `0xFF`).
    pub card_flags: u8,
}

impl Superblock {
    /// Formats a default 8 MB PS2 memory card superblock into page 0 (`512` bytes).
    pub fn format_default(page: &mut [u8; PAGE_DATA_SIZE as usize]) {
        page.fill(0);
        page[0..28].copy_from_slice(SUPERBLOCK_MAGIC);
        page[28..35].copy_from_slice(b"1.2.0.0");
        page[40..42].copy_from_slice(&PAGE_DATA_SIZE.to_le_bytes());
        page[42..44].copy_from_slice(&2u16.to_le_bytes());
        page[44..46].copy_from_slice(&PAGES_PER_ERASE_BLOCK.to_le_bytes());
        page[46..48].copy_from_slice(&(-256i16).to_le_bytes());
        page[48..52].copy_from_slice(&8192u32.to_le_bytes());
        page[52..56].copy_from_slice(&41u32.to_le_bytes());
        page[56..60].copy_from_slice(&8135u32.to_le_bytes());
        page[60..64].copy_from_slice(&0u32.to_le_bytes());
        page[64..68].copy_from_slice(&1023u32.to_le_bytes());
        page[68..72].copy_from_slice(&1022u32.to_le_bytes());
        // Indirect FAT cluster index 0 = cluster 8.
        page[80..84].copy_from_slice(&8u32.to_le_bytes());
        // Bad block list (32 entries at bytes 208..336): -1 = unused.
        for entry in page[208..336].as_chunks_mut::<4>().0 {
            entry.copy_from_slice(&(-1i32).to_le_bytes());
        }
        // Superblock byte 0x150 (336) = card_type, byte 0x151 (337) = card_flags.
        page[336] = 2;
        page[337] = DEFAULT_CARD_FLAGS;
    }

    /// Formats a standard 8 MB PS2 memory card image (superblock, indirect FAT,
    /// FAT, and empty root directory) with valid 16-byte ECC spare areas on every
    /// written page, matching a factory-formatted Sony 8 MB card.
    #[must_use]
    pub fn format_8mb_image() -> Vec<u8> {
        let mut image = vec![0xFFu8; CARD_BYTE_SIZE];
        let write_page = |img: &mut [u8], page_idx: usize, data: &[u8; PAGE_DATA_SIZE as usize]| {
            let base = page_idx * RAW_PAGE_SIZE;
            img[base..base + PAGE_DATA_SIZE as usize].copy_from_slice(data);
            let spare = compute_page_ecc(data);
            img[base + PAGE_DATA_SIZE as usize..base + RAW_PAGE_SIZE].copy_from_slice(&spare);
        };

        // Page 0: Superblock.
        let mut page = [0u8; PAGE_DATA_SIZE as usize];
        Self::format_default(&mut page);
        write_page(&mut image, 0, &page);

        // Indirect FAT cluster 8 (pages 16 & 17).
        for chunk in page.as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&u32::MAX.to_le_bytes());
        }
        write_page(&mut image, 17, &page);
        for (i, chunk) in page.as_chunks_mut::<4>().0.iter_mut().take(32).enumerate() {
            chunk.copy_from_slice(&(9u32 + i as u32).to_le_bytes());
        }
        write_page(&mut image, 16, &page);

        // FAT pages 18..82: all free (0x7FFF_FFFF) except entry 0 (root dir = EOF).
        for chunk in page.as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        }
        for fat_page in 19..82 {
            write_page(&mut image, fat_page, &page);
        }
        page[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        write_page(&mut image, 18, &page);

        // Root directory cluster 41 (pages 82 = ".", 83 = "..").
        page.fill(0);
        page[0..2].copy_from_slice(&0x8427u16.to_le_bytes());
        page[4..8].copy_from_slice(&2u32.to_le_bytes());
        page[64] = b'.';
        write_page(&mut image, 82, &page);

        page[4..8].copy_from_slice(&0u32.to_le_bytes());
        page[65] = b'.';
        write_page(&mut image, 83, &page);

        image
    }

    /// Upgrades a legacy 8 MB card formatted without ECC or with legacy misplaced
    /// superblock `card_type`/`card_flags` bytes (`0x180`/`0x181` instead of
    /// `0x150`/`0x151`) to standard Sony `card_type = 2`, `card_flags = 0x2B` with
    /// valid Hamming ECC spare bytes on every written page. Returns `true` if migrated.
    pub fn migrate_legacy_card(image: &mut [u8]) -> bool {
        if image.len() != CARD_BYTE_SIZE {
            return false;
        }
        let Ok(page0) =
            <&[u8; PAGE_DATA_SIZE as usize]>::try_from(&image[..PAGE_DATA_SIZE as usize])
        else {
            return false;
        };
        if &page0[0..28] != SUPERBLOCK_MAGIC {
            return false;
        }
        let misplaced_fields = page0[336] == 0
            && page0[337] == 0
            && page0[384] == 2
            && matches!(page0[385], 0x52 | DEFAULT_CARD_FLAGS);
        let legacy_no_ecc = page0[336] == 2
            && page0[337] == 0x52
            && image[PAGE_DATA_SIZE as usize..RAW_PAGE_SIZE].iter().all(|&b| b == 0xFF);
        if !misplaced_fields && !legacy_no_ecc {
            return false;
        }
        image[336] = 2;
        image[337] = DEFAULT_CARD_FLAGS;
        if misplaced_fields {
            image[384] = 0;
            image[385] = 0;
        }
        let page0_data: &[u8; PAGE_DATA_SIZE as usize] =
            image[..PAGE_DATA_SIZE as usize].try_into().expect("page 0 is 512 bytes");
        let page0_spare = compute_page_ecc(page0_data);
        image[PAGE_DATA_SIZE as usize..RAW_PAGE_SIZE].copy_from_slice(&page0_spare);
        for page_idx in 1..TOTAL_PAGES as usize {
            let base = page_idx * RAW_PAGE_SIZE;
            let spare_start = base + PAGE_DATA_SIZE as usize;
            let spare_end = base + RAW_PAGE_SIZE;
            if image[base..spare_start].iter().all(|&b| b == 0xFF) {
                continue;
            }
            if !image[spare_start..spare_end].iter().all(|&b| b == 0xFF) {
                continue;
            }
            let data: &[u8; PAGE_DATA_SIZE as usize] =
                image[base..spare_start].try_into().expect("page slice is 512 bytes");
            let spare = compute_page_ecc(data);
            image[spare_start..spare_end].copy_from_slice(&spare);
        }
        true
    }

    /// Parses a 512-byte page as a PS2 memory card superblock.
    #[must_use]
    pub fn parse(page: &[u8; PAGE_DATA_SIZE as usize]) -> Option<Self> {
        if &page[0..28] != SUPERBLOCK_MAGIC {
            return None;
        }
        Some(Self {
            page_size: u16::from_le_bytes([page[40], page[41]]),
            pages_per_cluster: u16::from_le_bytes([page[42], page[43]]),
            pages_per_erase_block: u16::from_le_bytes([page[44], page[45]]),
            total_clusters: u32::from_le_bytes([page[48], page[49], page[50], page[51]]),
            alloc_offset: u32::from_le_bytes([page[52], page[53], page[54], page[55]]),
            alloc_end: u32::from_le_bytes([page[56], page[57], page[58], page[59]]),
            root_dir_cluster: u32::from_le_bytes([page[60], page[61], page[62], page[63]]),
            backup_block1: u32::from_le_bytes([page[64], page[65], page[66], page[67]]),
            backup_block2: u32::from_le_bytes([page[68], page[69], page[70], page[71]]),
            card_type: page[336],
            card_flags: page[337],
        })
    }
}
