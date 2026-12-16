//! `ROMDIR` / `EXTINFO` / `ROMVER` 4 MB ROM image layout and structural reader.
//!
//! Layout rules follow `ps2tek` ("BIOS File Structure", "BIOS IOP REBOOT"):
//! - Readers locate `ROMDIR` by finding the first `"RESET"` entry in the image.
//! - Each directory entry is 16 bytes: 10-byte null-terminated ASCII name,
//!   2-byte little-endian `ext_info_size`, and 4-byte little-endian `file_size`.
//! - A file's byte offset in the image is the sum of the `file_size` fields of
//!   all earlier entries.
//!
//! Not known: whether retail `ROMDRV` / `UDNL` round non-16-byte-aligned
//! `file_size` entries up to 16 bytes, whether they stop at `ROMDIR`'s own
//! `file_size` or at a zero terminator entry, the exact `EXTINFO` record format,
//! and the exact 16-byte `ROMVER` field layout (`docs/hw/bios.md`). Our own ROM
//! pads every entry to a 16-byte boundary, sets `ROMDIR`'s exact `file_size`,
//! and appends a 16-byte zero terminator entry so any compliant reader works.

/// Size of the PlayStation 2 BIOS ROM in bytes: 4 MB (ps2tek, "Memory Map").
pub const ROM_LEN: usize = 4 << 20;

/// Size of one `ROMDIR` directory entry in bytes (ps2tek, "BIOS File Structure").
pub const ENTRY_LEN: usize = 16;

/// Maximum ASCII filename length inside a 10-byte `ROMDIR` name field.
pub const MAX_NAME_LEN: usize = 10;

/// Error returned when structurally validating a 4 MB BIOS ROM image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RomError {
    /// Image length is not exactly 4 MB (`ROM_LEN`).
    WrongSize(usize),
    /// No valid `"RESET"` `ROMDIR` header entry was found in the image.
    MissingRomDir,
    /// A `ROMDIR` entry describes a byte range extending past the image end.
    TruncatedEntry {
        /// Entry index in `ROMDIR`.
        index: usize,
        /// Byte offset where the file begins.
        offset: usize,
        /// Declared file size in bytes.
        size: usize,
    },
}

impl std::fmt::Display for RomError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WrongSize(len) => {
                write!(f, "BIOS ROM must be exactly {ROM_LEN} bytes (4 MB), got {len}")
            }
            Self::MissingRomDir => {
                write!(f, "BIOS ROM has no readable ROMDIR \"RESET\" entry")
            }
            Self::TruncatedEntry { index, offset, size } => {
                write!(f, "ROMDIR entry {index} (offset 0x{offset:X}, size 0x{size:X}) exceeds ROM")
            }
        }
    }
}

impl std::error::Error for RomError {}

/// One parsed entry from a `ROMDIR` table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RomDirEntry {
    /// ASCII entry name (without trailing NUL padding).
    pub name: String,
    /// Byte length of this entry's record in `EXTINFO`.
    pub ext_info_size: u16,
    /// Byte length of the file payload.
    pub file_size: u32,
    /// Byte offset of the file payload from the start of the ROM image.
    pub offset: usize,
}

/// Structural summary returned by [`validate_rom_structure`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RomDirSummary {
    /// Byte offset of the `ROMDIR` table inside the image.
    pub romdir_offset: usize,
    /// Number of non-empty entries in `ROMDIR`.
    pub entry_count: usize,
}

/// One file to pack into a `ROMDIR` image.
#[derive(Clone, Debug)]
pub struct RomFile {
    /// Entry name (up to 10 ASCII bytes; trailing bytes NUL-padded).
    pub name: &'static str,
    /// File payload bytes (padded to a 16-byte boundary by [`build_romdir_image`]).
    pub data: Vec<u8>,
}

/// Rounds `len` up to the next 16-byte boundary.
#[must_use]
pub const fn align16(len: usize) -> usize {
    (len + 15) & !15
}

/// Encodes one 16-byte `ROMDIR` entry (ps2tek, "BIOS File Structure").
#[must_use]
pub fn encode_entry(name: &str, ext_info_size: u16, file_size: u32) -> [u8; ENTRY_LEN] {
    let mut out = [0u8; ENTRY_LEN];
    let bytes = name.as_bytes();
    assert!(bytes.len() <= MAX_NAME_LEN, "ROMDIR name `{name}` exceeds {MAX_NAME_LEN} bytes");
    out[..bytes.len()].copy_from_slice(bytes);
    out[10..12].copy_from_slice(&ext_info_size.to_le_bytes());
    out[12..16].copy_from_slice(&file_size.to_le_bytes());
    out
}

/// Packs `reset_payload` (at offset `0`, named `"RESET"`) and `extra_files`
/// into a deterministic 4 MB (`ROM_LEN`) `ROMDIR` image.
///
/// Layout order:
/// 1. `"RESET"` (aligned to 16 bytes, at offset `0`)
/// 2. `"ROMDIR"` (exact entry table + 16-byte zero terminator)
/// 3. `"EXTINFO"` (empty 16-byte-aligned record; exact format not known)
/// 4. Each file in `extra_files` (padded to 16 bytes)
///
/// # Panics
/// Panics if the combined files exceed [`ROM_LEN`] or any name exceeds 10 bytes.
#[must_use]
pub fn build_romdir_image(reset_payload: Vec<u8>, extra_files: Vec<RomFile>) -> Vec<u8> {
    let reset_size = align16(reset_payload.len());
    // Entries: RESET, ROMDIR, EXTINFO, extra_files..., plus one zero terminator entry.
    let total_entries = 3 + extra_files.len() + 1;
    let romdir_size = total_entries * ENTRY_LEN;
    let extinfo_size = 0usize;

    let mut rom = vec![0u8; ROM_LEN];
    let mut cursor = 0usize;

    // 1. RESET at offset 0.
    assert!(cursor + reset_size <= ROM_LEN, "RESET exceeds ROM_LEN");
    rom[cursor..cursor + reset_payload.len()].copy_from_slice(&reset_payload);
    cursor += reset_size;

    // 2. ROMDIR immediately after RESET.
    let romdir_offset = cursor;
    assert!(romdir_offset + romdir_size <= ROM_LEN, "ROMDIR exceeds ROM_LEN");
    let mut dir_cursor = romdir_offset;
    let write_dir = |buf: &mut [u8], pos: &mut usize, name: &str, size: usize| {
        let entry = encode_entry(name, 0, size as u32);
        buf[*pos..*pos + ENTRY_LEN].copy_from_slice(&entry);
        *pos += ENTRY_LEN;
    };
    write_dir(&mut rom, &mut dir_cursor, "RESET", reset_size);
    write_dir(&mut rom, &mut dir_cursor, "ROMDIR", romdir_size);
    write_dir(&mut rom, &mut dir_cursor, "EXTINFO", extinfo_size);
    for file in &extra_files {
        let padded = align16(file.data.len());
        write_dir(&mut rom, &mut dir_cursor, file.name, padded);
    }
    // Zero terminator entry is already zeroed.
    cursor += romdir_size;

    // 3. EXTINFO (0 bytes).
    cursor += extinfo_size;

    // 4. Extra file payloads.
    for file in &extra_files {
        let padded = align16(file.data.len());
        assert!(cursor + padded <= ROM_LEN, "ROM file `{}` exceeds ROM_LEN", file.name);
        rom[cursor..cursor + file.data.len()].copy_from_slice(&file.data);
        cursor += padded;
    }

    rom
}

/// Parses `ROMDIR` entries from any `ROMDIR`-formatted image (`rom0:` or `IOPRP`).
///
/// Locates the first 16-byte-aligned `"RESET\0\0\0\0\0"` entry whose
/// `file_size` equals its own byte offset (or falls back to the first matching
/// `"RESET"` header entry).
#[must_use]
pub fn parse_romdir(image: &[u8]) -> Option<(usize, Vec<RomDirEntry>)> {
    let reset_tag = b"RESET\0\0\0\0\0";
    let mut romdir_offset = None;

    let mut off = 0usize;
    while off + ENTRY_LEN <= image.len() {
        if &image[off..off + MAX_NAME_LEN] == reset_tag {
            let reset_size = u32::from_le_bytes([
                image[off + 12],
                image[off + 13],
                image[off + 14],
                image[off + 15],
            ]) as usize;
            // In standard ROMDIR images, ROMDIR immediately follows RESET, so
            // RESET's file_size equals romdir_offset (and is non-zero).
            if reset_size == off && reset_size > 0 {
                romdir_offset = Some(off);
                break;
            }
            if romdir_offset.is_none() && reset_size > 0 && reset_size <= image.len() {
                romdir_offset = Some(off);
            }
        }
        off += ENTRY_LEN;
    }

    let romdir_offset = romdir_offset?;
    let mut entries = Vec::new();
    let mut dir_pos = romdir_offset;
    let mut file_offset = 0usize;
    let mut romdir_end: Option<usize> = None;

    while dir_pos + ENTRY_LEN <= image.len() {
        if let Some(end) = romdir_end
            && dir_pos >= end
        {
            break;
        }
        let raw = &image[dir_pos..dir_pos + ENTRY_LEN];
        if raw.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = raw[..MAX_NAME_LEN].iter().position(|&b| b == 0).unwrap_or(MAX_NAME_LEN);
        if name_end == 0 {
            break;
        }
        let name = String::from_utf8_lossy(&raw[..name_end]).into_owned();
        let ext_info_size = u16::from_le_bytes([raw[10], raw[11]]);
        let file_size = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        if name == "ROMDIR" && file_size > 0 {
            romdir_end = Some(romdir_offset.saturating_add(file_size as usize));
        }
        entries.push(RomDirEntry { name, ext_info_size, file_size, offset: file_offset });
        file_offset = file_offset.saturating_add(align16(file_size as usize));
        dir_pos += ENTRY_LEN;
    }

    if entries.is_empty() { None } else { Some((romdir_offset, entries)) }
}

/// Structurally validates a 4 MB BIOS ROM image without any hash table or
/// dump-specific knowledge (`ATTRIBUTION.md`, `docs/hw/bios.md`).
///
/// Checks only:
/// 1. Exact 4 MB (`ROM_LEN`) size.
/// 2. A readable `ROMDIR` beginning with `"RESET"`.
/// 3. Every listed file fits within the 4 MB image.
///
/// # Errors
/// Returns [`RomError`] if the file is not structurally a 4 MB `ROMDIR` image.
pub fn validate_rom_structure(image: &[u8]) -> Result<RomDirSummary, RomError> {
    if image.len() != ROM_LEN {
        return Err(RomError::WrongSize(image.len()));
    }
    let (romdir_offset, entries) = parse_romdir(image).ok_or(RomError::MissingRomDir)?;
    for (index, entry) in entries.iter().enumerate() {
        let size = entry.file_size as usize;
        if entry.offset.checked_add(size).is_none_or(|end| end > image.len()) {
            return Err(RomError::TruncatedEntry { index, offset: entry.offset, size });
        }
    }
    Ok(RomDirSummary { romdir_offset, entry_count: entries.len() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_and_parses_4mb_romdir_image() {
        let rom = build_romdir_image(
            vec![0xAA; 20],
            vec![
                RomFile { name: "ROMVER", data: b"0100EC20261216\n\0".to_vec() },
                RomFile { name: "IOPBTCONF", data: b"@800\nSYSMEM\n".to_vec() },
            ],
        );
        assert_eq!(rom.len(), ROM_LEN);
        let summary = validate_rom_structure(&rom).expect("valid structure");
        assert_eq!(summary.romdir_offset, 32);
        assert_eq!(summary.entry_count, 5);

        let (_, entries) = parse_romdir(&rom).expect("parses romdir");
        assert_eq!(entries[0].name, "RESET");
        assert_eq!(entries[0].offset, 0);
        assert_eq!(entries[0].file_size, 32);
        assert_eq!(entries[1].name, "ROMDIR");
        assert_eq!(entries[1].offset, 32);
        assert_eq!(entries[3].name, "ROMVER");
        assert_eq!(&rom[entries[3].offset..entries[3].offset + 16], b"0100EC20261216\n\0");
        assert_eq!(entries[4].name, "IOPBTCONF");
        assert!(rom[entries[4].offset..entries[4].offset + 12].starts_with(b"@800\nSYSMEM\n"));
    }

    #[test]
    fn rejects_wrong_size_and_missing_romdir() {
        assert_eq!(validate_rom_structure(&[0u8; 64]), Err(RomError::WrongSize(64)));
        let empty = vec![0u8; ROM_LEN];
        assert_eq!(validate_rom_structure(&empty), Err(RomError::MissingRomDir));
    }
}
