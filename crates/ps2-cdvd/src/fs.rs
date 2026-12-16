//! Read-only disc file system reader for PlayStation 2 CD-ROM and DVD-ROM images.
//!
//! Supports both **ECMA-119 (ISO 9660)** (Primary Volume Descriptor at LBA 16, directory tree
//! traversal, ASCII case-insensitive matching ignoring `;version` suffixes) and
//! **ECMA-167 / OSTA UDF** (via [`forge_disc::udf::Volume`]).
//!
//! All reads are bounded and validated against the disc length so malformed images return `Err`
//! without panicking or over-allocating.
#![forbid(unsafe_code)]

use forge_disc::{DVD_SECTOR, Disc, udf};

/// Maximum file size read by [`read_file`] (32 MiB, sufficient for PS2 executables and configs).
pub const MAX_FILE_BYTES: usize = 32 * 1024 * 1024;

/// First logical sector of the ECMA-119 Volume Descriptor Set (ECMA-119, clause 6.2.1).
const PVD_START_SECTOR: u32 = 16;

/// Maximum number of ECMA-119 Volume Descriptor sectors scanned from sector 16.
const MAX_VD_SECTORS: u32 = 16;

/// ECMA-119 Volume Descriptor Type: Primary Volume Descriptor (clause 8.4).
const VD_TYPE_PRIMARY: u8 = 1;

/// ECMA-119 Volume Descriptor Type: Volume Descriptor Set Terminator (clause 8.3).
const VD_TYPE_TERMINATOR: u8 = 255;

/// ECMA-119 Standard Identifier (`"CD001"`, clause 8.4.2).
const ISO_STANDARD_ID: &[u8; 5] = b"CD001";

/// ECMA-119 Directory Record File Flag bit 1: entry is a directory (clause 9.1.6).
const FLAG_DIRECTORY: u8 = 0x02;

/// ECMA-119 Directory Record File Flag bit 7: non-final extent of a multi-extent file
/// (clause 9.1.6).
const FLAG_MULTI_EXTENT: u8 = 0x80;

/// Safety cap on a single ISO 9660 directory extent size (4 MiB).
const MAX_DIR_BYTES: usize = 4 * 1024 * 1024;

/// Safety cap on path segment depth.
const MAX_PATH_DEPTH: usize = 32;

/// Safety cap on extents collected for a multi-extent ISO 9660 file.
const MAX_FILE_EXTENTS: usize = 256;

/// Reads a file from `disc` by path `segments` (e.g. `&["SUBDIR", "SCES_500.03"]`), trying
/// ECMA-119 ISO 9660 first and falling back to ECMA-167 / OSTA UDF.
///
/// Path matching ignores ASCII case and strips ISO 9660 `;version` suffixes (such as `;1`).
/// File reads are capped at [`MAX_FILE_BYTES`] (32 MiB).
///
/// # Errors
///
/// Returns a human-readable error if `segments` is invalid, neither ISO 9660 nor UDF contains
/// the file, the target is a directory, the file exceeds [`MAX_FILE_BYTES`], or the disc
/// metadata is malformed.
pub fn read_file(disc: &mut Disc, segments: &[&str]) -> Result<Vec<u8>, String> {
    read_file_with_limit(disc, segments, MAX_FILE_BYTES)
}

/// Reads a file from `disc` by path `segments`, capping the returned byte length at `max_bytes`.
///
/// Tries ECMA-119 ISO 9660 first and falls back to ECMA-167 / OSTA UDF when ISO 9660 is absent
/// or does not contain the requested path.
///
/// # Errors
///
/// Returns a human-readable error if `segments` is invalid, the file is missing or is a
/// directory, the file exceeds `max_bytes`, or the disc metadata is malformed.
pub fn read_file_with_limit(
    disc: &mut Disc,
    segments: &[&str],
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    validate_segments(segments)?;

    let iso_err = match iso9660_read_file(disc, segments, max_bytes) {
        Ok(bytes) => return Ok(bytes),
        Err(IsoError::LimitExceeded(msg)) => return Err(msg),
        Err(IsoError::NoVolume(msg) | IsoError::NotFound(msg) | IsoError::Other(msg)) => msg,
    };

    if udf::has_udf(disc) { udf_read_file(disc, segments, max_bytes) } else { Err(iso_err) }
}

/// Reads `SYSTEM.CNF` from the root directory of `disc`.
///
/// # Errors
///
/// Returns a human-readable error if `SYSTEM.CNF` cannot be found or read from either ISO 9660
/// or UDF.
pub fn read_system_cnf(disc: &mut Disc) -> Result<Vec<u8>, String> {
    read_file(disc, &["SYSTEM.CNF"])
}

/// Returns the trimmed non-empty volume label of `disc`, checking the ECMA-119 ISO 9660 Primary
/// Volume Descriptor first and falling back to the ECMA-167 / OSTA UDF Logical Volume Identifier.
#[must_use]
pub fn volume_label(disc: &mut Disc) -> Option<String> {
    if let Ok(pvd) = read_pvd(disc)
        && !pvd.volume_id.is_empty()
    {
        return Some(pvd.volume_id);
    }
    if udf::has_udf(disc)
        && let Ok(vol) = udf::Volume::open(disc)
    {
        let label = vol.logical_volume_id().trim();
        if !label.is_empty() {
            return Some(label.to_owned());
        }
    }
    None
}

/// Parsed fields from an ECMA-119 Primary Volume Descriptor (clause 8.4).
struct PrimaryVolumeDescriptor {
    volume_id: String,
    root_lba: u32,
    root_len: u32,
}

/// Internal classification of ISO 9660 lookup errors so callers know when to fall back to UDF.
enum IsoError {
    NoVolume(String),
    NotFound(String),
    LimitExceeded(String),
    Other(String),
}

enum VisitControl {
    Continue,
    Stop,
}

fn validate_segments(segments: &[&str]) -> Result<(), String> {
    if segments.is_empty() {
        return Err("disc path must contain at least one segment".into());
    }
    if segments.len() > MAX_PATH_DEPTH {
        return Err("disc path exceeds maximum directory depth".into());
    }
    for &seg in segments {
        if seg.is_empty() || seg == "." || seg == ".." || seg.contains('/') || seg.contains('\\') {
            return Err(format!("invalid disc path segment: {seg:?}"));
        }
    }
    Ok(())
}

/// Reads and validates the ECMA-119 Primary Volume Descriptor starting at LBA 16.
fn read_pvd(disc: &mut Disc) -> Result<PrimaryVolumeDescriptor, String> {
    let total = disc.sectors();
    let limit = total.min(PVD_START_SECTOR.saturating_add(MAX_VD_SECTORS));
    let mut sector = [0u8; DVD_SECTOR];

    for lba in PVD_START_SECTOR..limit {
        disc.read_user_sector(lba, &mut sector)
            .map_err(|e| format!("cannot read ISO 9660 volume descriptor at sector {lba}: {e}"))?;
        if &sector[1..6] != ISO_STANDARD_ID || sector[6] != 1 {
            break;
        }
        match sector[0] {
            VD_TYPE_PRIMARY => return parse_pvd(&sector, total),
            VD_TYPE_TERMINATOR => break,
            _ => {}
        }
    }
    Err("no valid ISO 9660 Primary Volume Descriptor found".into())
}

fn parse_pvd(
    sector: &[u8; DVD_SECTOR],
    total_sectors: u32,
) -> Result<PrimaryVolumeDescriptor, String> {
    // ECMA-119 8.4.19: Logical Block Size (BP 129..132, LSB-first at 128..130).
    let block_size = u16::from_le_bytes([sector[128], sector[129]]);
    if usize::from(block_size) != DVD_SECTOR {
        return Err(format!("unsupported ISO 9660 logical block size {block_size}"));
    }

    // ECMA-119 8.4.18: Directory Record for Root Directory (BP 157..190, 34 bytes).
    let root = &sector[156..190];
    if root[0] != 34 {
        return Err(format!("malformed ISO 9660 root directory record length {}", root[0]));
    }
    if (root[25] & FLAG_DIRECTORY) == 0 {
        return Err("ISO 9660 root directory record is missing the directory flag".into());
    }
    let root_ear = u32::from(root[1]);
    let root_extent = u32::from_le_bytes([root[2], root[3], root[4], root[5]]);
    let root_lba = root_extent
        .checked_add(root_ear)
        .ok_or_else(|| "ISO 9660 root directory LBA overflow".to_string())?;
    let root_len = u32::from_le_bytes([root[10], root[11], root[12], root[13]]);
    if root_len == 0 {
        return Err("ISO 9660 root directory has zero length".into());
    }
    validate_extent(root_lba, root_len, MAX_DIR_BYTES, total_sectors, "root directory")?;

    // ECMA-119 8.4.6: Volume Identifier (BP 41..72, 32 d-characters).
    let volume_id = decode_iso_text(&sector[40..72]);
    Ok(PrimaryVolumeDescriptor { volume_id, root_lba, root_len })
}

fn decode_iso_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace())
        .to_owned()
}

fn validate_extent(
    lba: u32,
    len: u32,
    max_bytes: usize,
    total_sectors: u32,
    label: &str,
) -> Result<(), String> {
    if (len as usize) > max_bytes {
        return Err(format!("ISO 9660 {label} size {len} exceeds limit of {max_bytes} bytes"));
    }
    let sectors = len.div_ceil(DVD_SECTOR as u32);
    let end = lba.checked_add(sectors).ok_or_else(|| format!("ISO 9660 {label} LBA overflow"))?;
    if end > total_sectors {
        return Err(format!(
            "ISO 9660 {label} extent ({lba}..{end}) exceeds disc length {total_sectors}"
        ));
    }
    Ok(())
}

/// Strips any ECMA-119 `;version` suffix and a single trailing `.` (used for extensionless files
/// stored as `NAME.;1` per ECMA-119 clause 7.5.1).
fn strip_iso_version_bytes(raw: &[u8]) -> &[u8] {
    let without_ver = match raw.iter().position(|&b| b == b';') {
        Some(idx) => &raw[..idx],
        None => raw,
    };
    without_ver.strip_suffix(b".").unwrap_or(without_ver)
}

fn strip_iso_version_str(name: &str) -> &str {
    let without_ver = name.split_once(';').map_or(name, |(base, _)| base);
    without_ver.strip_suffix('.').unwrap_or(without_ver)
}

fn iso_name_matches(entry_fi: &[u8], target: &str) -> bool {
    let entry_base = strip_iso_version_bytes(entry_fi);
    let target_base = strip_iso_version_str(target).as_bytes();
    entry_base.eq_ignore_ascii_case(target_base)
}

/// Visits every non-special (`'.'` / `'..'`) directory record in an ECMA-119 directory extent.
fn visit_iso_dir(
    disc: &mut Disc,
    dir_lba: u32,
    dir_len: u32,
    mut visit: impl FnMut(&[u8], u8, u32, u32) -> Result<VisitControl, IsoError>,
) -> Result<(), IsoError> {
    let dir_sectors = dir_len.div_ceil(DVD_SECTOR as u32);
    let mut sector_buf = [0u8; DVD_SECTOR];
    let mut remaining = dir_len as usize;

    for sector_idx in 0..dir_sectors {
        let lba = dir_lba
            .checked_add(sector_idx)
            .ok_or_else(|| IsoError::Other("ISO 9660 directory LBA overflow".into()))?;
        disc.read_user_sector(lba, &mut sector_buf).map_err(|e| {
            IsoError::Other(format!("cannot read ISO 9660 directory sector {lba}: {e}"))
        })?;
        let sector_limit = remaining.min(DVD_SECTOR);
        remaining -= sector_limit;

        let mut pos = 0usize;
        while pos < sector_limit {
            let rec_len = usize::from(sector_buf[pos]);
            if rec_len == 0 {
                // Zero-padded remainder of this logical sector (ECMA-119, clause 6.8.1.1).
                break;
            }
            if rec_len < 34 || pos + rec_len > sector_limit {
                return Err(IsoError::Other("malformed ISO 9660 directory record length".into()));
            }
            let rec = &sector_buf[pos..pos + rec_len];
            pos += rec_len;

            let fi_len = usize::from(rec[32]);
            if 33 + fi_len > rec_len {
                return Err(IsoError::Other("malformed ISO 9660 file identifier length".into()));
            }
            let fi = &rec[33..33 + fi_len];
            // Skip self (0x00) and parent (0x01) directory entries (ECMA-119, clause 9.1.11).
            if fi == [0x00] || fi == [0x01] {
                continue;
            }

            let ear_len = u32::from(rec[1]);
            let extent_lba = u32::from_le_bytes([rec[2], rec[3], rec[4], rec[5]])
                .checked_add(ear_len)
                .ok_or_else(|| IsoError::Other("ISO 9660 extent LBA overflow".into()))?;
            let data_len = u32::from_le_bytes([rec[10], rec[11], rec[12], rec[13]]);
            let flags = rec[25];

            if matches!(visit(fi, flags, extent_lba, data_len)?, VisitControl::Stop) {
                return Ok(());
            }
        }
    }
    Ok(())
}

fn find_iso_subdir(
    disc: &mut Disc,
    dir_lba: u32,
    dir_len: u32,
    target: &str,
) -> Result<(u32, u32), IsoError> {
    let mut found = None;
    visit_iso_dir(disc, dir_lba, dir_len, |fi, flags, extent_lba, data_len| {
        if !iso_name_matches(fi, target) {
            return Ok(VisitControl::Continue);
        }
        if (flags & FLAG_DIRECTORY) == 0 {
            return Err(IsoError::NotFound(format!(
                "ISO 9660 path component {target:?} is not a directory"
            )));
        }
        found = Some((extent_lba, data_len));
        Ok(VisitControl::Stop)
    })?;
    found.ok_or_else(|| IsoError::NotFound(format!("ISO 9660 directory not found: {target}")))
}

fn find_iso_file_extents(
    disc: &mut Disc,
    dir_lba: u32,
    dir_len: u32,
    target: &str,
) -> Result<Vec<(u32, u32)>, IsoError> {
    let mut extents = Vec::new();
    let mut finished = false;
    visit_iso_dir(disc, dir_lba, dir_len, |fi, flags, extent_lba, data_len| {
        if !iso_name_matches(fi, target) {
            return Ok(VisitControl::Continue);
        }
        if (flags & FLAG_DIRECTORY) != 0 {
            return Err(IsoError::Other(format!(
                "ISO 9660 path {target:?} is a directory, not a file"
            )));
        }
        if extents.len() >= MAX_FILE_EXTENTS {
            return Err(IsoError::Other("ISO 9660 file has too many extents".into()));
        }
        extents.push((extent_lba, data_len));
        if (flags & FLAG_MULTI_EXTENT) == 0 {
            finished = true;
            return Ok(VisitControl::Stop);
        }
        Ok(VisitControl::Continue)
    })?;
    if extents.is_empty() {
        return Err(IsoError::NotFound(format!("ISO 9660 file not found: {target}")));
    }
    if !finished {
        return Err(IsoError::Other(format!(
            "ISO 9660 multi-extent file {target:?} is incomplete"
        )));
    }
    Ok(extents)
}

fn read_iso_extents(
    disc: &mut Disc,
    extents: &[(u32, u32)],
    max_bytes: usize,
    total_sectors: u32,
) -> Result<Vec<u8>, IsoError> {
    let mut total_len = 0usize;
    for &(lba, len) in extents {
        let len_usize = usize::try_from(len).map_err(|_| {
            IsoError::LimitExceeded("ISO 9660 file size exceeds platform limit".into())
        })?;
        total_len = total_len.checked_add(len_usize).ok_or_else(|| {
            IsoError::LimitExceeded(format!(
                "ISO 9660 file size exceeds limit of {max_bytes} bytes"
            ))
        })?;
        if total_len > max_bytes {
            return Err(IsoError::LimitExceeded(format!(
                "ISO 9660 file size {total_len} exceeds limit of {max_bytes} bytes"
            )));
        }
        validate_extent(lba, len, max_bytes, total_sectors, "file").map_err(IsoError::Other)?;
    }

    let mut out = Vec::new();
    out.try_reserve_exact(total_len)
        .map_err(|_| IsoError::LimitExceeded("ISO 9660 file exceeds available memory".into()))?;
    let mut sector_buf = [0u8; DVD_SECTOR];

    for &(lba, len) in extents {
        let mut remaining = len as usize;
        let mut sector_idx = 0u32;
        while remaining > 0 {
            let cur_lba = lba
                .checked_add(sector_idx)
                .ok_or_else(|| IsoError::Other("ISO 9660 file LBA overflow".into()))?;
            disc.read_user_sector(cur_lba, &mut sector_buf).map_err(|e| {
                IsoError::Other(format!("cannot read ISO 9660 file sector {cur_lba}: {e}"))
            })?;
            let take = remaining.min(DVD_SECTOR);
            out.extend_from_slice(&sector_buf[..take]);
            remaining -= take;
            sector_idx += 1;
        }
    }
    Ok(out)
}

fn iso9660_read_file(
    disc: &mut Disc,
    segments: &[&str],
    max_bytes: usize,
) -> Result<Vec<u8>, IsoError> {
    let pvd = read_pvd(disc).map_err(IsoError::NoVolume)?;
    let total_sectors = disc.sectors();
    let mut dir_lba = pvd.root_lba;
    let mut dir_len = pvd.root_len;

    for (idx, &segment) in segments.iter().enumerate() {
        let is_last = idx + 1 == segments.len();
        if !is_last {
            let (next_lba, next_len) = find_iso_subdir(disc, dir_lba, dir_len, segment)?;
            validate_extent(next_lba, next_len, MAX_DIR_BYTES, total_sectors, "directory")
                .map_err(IsoError::Other)?;
            if next_len == 0 {
                return Err(IsoError::Other(format!(
                    "ISO 9660 directory {segment:?} has zero length"
                )));
            }
            dir_lba = next_lba;
            dir_len = next_len;
        } else {
            let extents = find_iso_file_extents(disc, dir_lba, dir_len, segment)?;
            return read_iso_extents(disc, &extents, max_bytes, total_sectors);
        }
    }
    unreachable!("segments was validated non-empty")
}

fn udf_read_file(disc: &mut Disc, segments: &[&str], max_bytes: usize) -> Result<Vec<u8>, String> {
    let vol = udf::Volume::open(disc)?;
    let path = segments
        .iter()
        .map(|s| s.split_once(';').map_or(*s, |(base, _)| base))
        .collect::<Vec<_>>()
        .join("/");
    let entry = vol
        .find_ignore_ascii_case(disc, &path)?
        .ok_or_else(|| format!("UDF file not found: {path}"))?;
    if entry.kind != udf::EntryKind::File {
        return Err(format!("UDF path {path:?} is not a regular file"));
    }
    if entry.size > max_bytes as u64 {
        return Err(format!(
            "UDF file {path:?} size {} exceeds limit of {max_bytes} bytes",
            entry.size
        ));
    }
    vol.read_file(disc, &entry)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sector_mut(image: &mut [u8], lba: u32) -> &mut [u8] {
        let start = lba as usize * DVD_SECTOR;
        &mut image[start..start + DVD_SECTOR]
    }

    fn write_both_u16(dst: &mut [u8], value: u16) {
        dst[0..2].copy_from_slice(&value.to_le_bytes());
        dst[2..4].copy_from_slice(&value.to_be_bytes());
    }

    fn write_both_u32(dst: &mut [u8], value: u32) {
        dst[0..4].copy_from_slice(&value.to_le_bytes());
        dst[4..8].copy_from_slice(&value.to_be_bytes());
    }

    /// Encodes one ECMA-119 Directory Record (clause 9.1).
    fn encode_iso_record(fi: &[u8], lba: u32, len: u32, flags: u8) -> Vec<u8> {
        let pad = usize::from(fi.len().is_multiple_of(2));
        let rec_len = 33 + fi.len() + pad;
        let mut rec = vec![0u8; rec_len];
        rec[0] = rec_len as u8;
        write_both_u32(&mut rec[2..10], lba);
        write_both_u32(&mut rec[10..18], len);
        rec[25] = flags;
        write_both_u16(&mut rec[28..32], 1);
        rec[32] = fi.len() as u8;
        rec[33..33 + fi.len()].copy_from_slice(fi);
        rec
    }

    fn write_iso_pvd(
        sector: &mut [u8],
        volume_id: &str,
        volume_sectors: u32,
        root_lba: u32,
        root_len: u32,
    ) {
        sector.fill(0);
        sector[0] = VD_TYPE_PRIMARY;
        sector[1..6].copy_from_slice(ISO_STANDARD_ID);
        sector[6] = 1;
        sector[40..72].fill(b' ');
        let id_bytes = volume_id.as_bytes();
        let copy_len = id_bytes.len().min(32);
        sector[40..40 + copy_len].copy_from_slice(&id_bytes[..copy_len]);
        write_both_u32(&mut sector[80..88], volume_sectors);
        write_both_u16(&mut sector[128..132], DVD_SECTOR as u16);

        let root_rec = encode_iso_record(&[0x00], root_lba, root_len, FLAG_DIRECTORY);
        assert_eq!(root_rec.len(), 34);
        sector[156..190].copy_from_slice(&root_rec);
    }

    /// Builds a synthetic ECMA-119 ISO 9660 disc image with:
    /// - Volume ID `"SLUS_20062"`
    /// - `/SYSTEM.CNF;1`
    /// - `/README.;1` (extensionless file)
    /// - `/SUBDIR/SCES_500.03;1` (2,500-byte multi-sector file)
    fn build_iso9660_image() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        const TOTAL_SECTORS: u32 = 32;
        const ROOT_LBA: u32 = 18;
        const SUBDIR_LBA: u32 = 19;
        const SYS_CNF_LBA: u32 = 20;
        const README_LBA: u32 = 21;
        const ELF_LBA: u32 = 22;

        let sys_cnf =
            b"BOOT2 = cdrom0:\\SUBDIR\\SCES_500.03;1\r\nVER = 1.00\r\nVMODE = PAL\r\n".to_vec();
        let readme = b"Read me".to_vec();
        let elf_bytes: Vec<u8> = (0..2500usize).map(|i| ((i * 29) ^ 0x5A) as u8).collect();

        let mut image = vec![0u8; TOTAL_SECTORS as usize * DVD_SECTOR];

        // Build root directory sector (LBA 18).
        let mut root_dir = Vec::new();
        root_dir.extend(encode_iso_record(&[0x00], ROOT_LBA, DVD_SECTOR as u32, FLAG_DIRECTORY));
        root_dir.extend(encode_iso_record(&[0x01], ROOT_LBA, DVD_SECTOR as u32, FLAG_DIRECTORY));
        root_dir.extend(encode_iso_record(b"SYSTEM.CNF;1", SYS_CNF_LBA, sys_cnf.len() as u32, 0));
        root_dir.extend(encode_iso_record(b"README.;1", README_LBA, readme.len() as u32, 0));
        root_dir.extend(encode_iso_record(
            b"SUBDIR",
            SUBDIR_LBA,
            DVD_SECTOR as u32,
            FLAG_DIRECTORY,
        ));
        sector_mut(&mut image, ROOT_LBA)[..root_dir.len()].copy_from_slice(&root_dir);

        // Build SUBDIR sector (LBA 19).
        let mut sub_dir = Vec::new();
        sub_dir.extend(encode_iso_record(&[0x00], SUBDIR_LBA, DVD_SECTOR as u32, FLAG_DIRECTORY));
        sub_dir.extend(encode_iso_record(&[0x01], ROOT_LBA, DVD_SECTOR as u32, FLAG_DIRECTORY));
        sub_dir.extend(encode_iso_record(b"SCES_500.03;1", ELF_LBA, elf_bytes.len() as u32, 0));
        sector_mut(&mut image, SUBDIR_LBA)[..sub_dir.len()].copy_from_slice(&sub_dir);

        // Write PVD (LBA 16) and Volume Descriptor Set Terminator (LBA 17).
        write_iso_pvd(
            sector_mut(&mut image, 16),
            "SLUS_20062",
            TOTAL_SECTORS,
            ROOT_LBA,
            DVD_SECTOR as u32,
        );
        let term = sector_mut(&mut image, 17);
        term[0] = VD_TYPE_TERMINATOR;
        term[1..6].copy_from_slice(ISO_STANDARD_ID);
        term[6] = 1;

        // Write file payloads.
        sector_mut(&mut image, SYS_CNF_LBA)[..sys_cnf.len()].copy_from_slice(&sys_cnf);
        sector_mut(&mut image, README_LBA)[..readme.len()].copy_from_slice(&readme);
        sector_mut(&mut image, ELF_LBA).copy_from_slice(&elf_bytes[..DVD_SECTOR]);
        sector_mut(&mut image, ELF_LBA + 1)[..elf_bytes.len() - DVD_SECTOR]
            .copy_from_slice(&elf_bytes[DVD_SECTOR..]);

        (image, sys_cnf, elf_bytes)
    }

    fn stamp_udf_tag(buf: &mut [u8], id: u16, location: u32, crc_len: u16) {
        buf[0..2].copy_from_slice(&id.to_le_bytes());
        buf[2..4].copy_from_slice(&2u16.to_le_bytes());
        buf[5] = 0;
        buf[6..8].copy_from_slice(&1u16.to_le_bytes());
        let crc = if crc_len > 0 { udf::crc_itu_t(&buf[16..16 + usize::from(crc_len)]) } else { 0 };
        buf[8..10].copy_from_slice(&crc.to_le_bytes());
        buf[10..12].copy_from_slice(&crc_len.to_le_bytes());
        buf[12..16].copy_from_slice(&location.to_le_bytes());
        let mut tag = [0u8; 16];
        tag.copy_from_slice(&buf[..16]);
        buf[4] = udf::tag_checksum(&tag);
    }

    fn write_udf_dstring(field: &mut [u8], text: &str) {
        field.fill(0);
        field[0] = 8;
        let bytes = text.as_bytes();
        field[1..1 + bytes.len()].copy_from_slice(bytes);
        *field.last_mut().expect("non-empty dstring") = (1 + bytes.len()) as u8;
    }

    fn build_udf_fid(
        location: u32,
        characteristics: u8,
        icb_block: u32,
        icb_part: u16,
        name: Option<&str>,
    ) -> Vec<u8> {
        let mut fi = Vec::new();
        if let Some(name) = name {
            fi.push(8u8);
            fi.extend_from_slice(name.as_bytes());
        }
        let total = (38 + fi.len() + 3) & !3;
        let mut buf = vec![0u8; total];
        buf[16..18].copy_from_slice(&1u16.to_le_bytes());
        buf[18] = characteristics;
        buf[19] = fi.len() as u8;
        buf[20..24].copy_from_slice(&(DVD_SECTOR as u32).to_le_bytes());
        buf[24..28].copy_from_slice(&icb_block.to_le_bytes());
        buf[28..30].copy_from_slice(&icb_part.to_le_bytes());
        buf[38..38 + fi.len()].copy_from_slice(&fi);
        stamp_udf_tag(&mut buf, udf::TAG_FILE_IDENTIFIER, location, (total - 16) as u16);
        buf
    }

    /// Builds a minimal ECMA-167 / OSTA UDF DVD image containing `/SYSTEM.CNF` and
    /// `/SUBDIR/SCES_500.03` with logical volume ID `"PS2_UDF_DISC"`.
    fn build_udf_image() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        const TOTAL_SECTORS: u32 = 280;
        const PART_START: u32 = 260;
        const PART_LEN: u32 = 20;

        let sys_cnf = b"BOOT2 = cdrom0:\\SUBDIR\\SCES_500.03;1\r\nVER = 1.02\r\n".to_vec();
        let elf_bytes = b"\x7FELF_UDF_PAYLOAD".to_vec();
        let mut image = vec![0u8; TOTAL_SECTORS as usize * DVD_SECTOR];

        // VRS: BEA01 at 16, NSR02 at 17, TEA01 at 18 (no ISO 9660 PVD).
        sector_mut(&mut image, 16)[1..6].copy_from_slice(b"BEA01");
        sector_mut(&mut image, 16)[6] = 1;
        sector_mut(&mut image, 17)[1..6].copy_from_slice(b"NSR02");
        sector_mut(&mut image, 17)[6] = 1;
        sector_mut(&mut image, 18)[1..6].copy_from_slice(b"TEA01");
        sector_mut(&mut image, 18)[6] = 1;

        // Main VDS at 32..36.
        {
            let pd = sector_mut(&mut image, 32);
            pd[20..22].copy_from_slice(&1u16.to_le_bytes());
            pd[22..24].copy_from_slice(&0u16.to_le_bytes());
            pd[188..192].copy_from_slice(&PART_START.to_le_bytes());
            pd[192..196].copy_from_slice(&PART_LEN.to_le_bytes());
            stamp_udf_tag(pd, udf::TAG_PARTITION, 32, 496);
        }
        {
            let lvd = sector_mut(&mut image, 33);
            write_udf_dstring(&mut lvd[84..212], "PS2_UDF_DISC");
            lvd[212..216].copy_from_slice(&(DVD_SECTOR as u32).to_le_bytes());
            lvd[248..252].copy_from_slice(&(DVD_SECTOR as u32).to_le_bytes());
            lvd[252..256].copy_from_slice(&0u32.to_le_bytes());
            lvd[256..258].copy_from_slice(&0u16.to_le_bytes());
            lvd[264..268].copy_from_slice(&6u32.to_le_bytes());
            lvd[268..272].copy_from_slice(&1u32.to_le_bytes());
            lvd[440] = 1;
            lvd[441] = 6;
            lvd[442..444].copy_from_slice(&1u16.to_le_bytes());
            lvd[444..446].copy_from_slice(&0u16.to_le_bytes());
            stamp_udf_tag(lvd, udf::TAG_LOGICAL_VOLUME, 33, 446 - 16);
        }
        stamp_udf_tag(sector_mut(&mut image, 34), udf::TAG_TERMINATING, 34, 496);

        // AVDP at 256.
        {
            let avdp = sector_mut(&mut image, 256);
            avdp[16..20].copy_from_slice(&(4 * DVD_SECTOR as u32).to_le_bytes());
            avdp[20..24].copy_from_slice(&32u32.to_le_bytes());
            stamp_udf_tag(avdp, udf::TAG_ANCHOR_VOLUME_DESCRIPTOR_POINTER, 256, 496);
        }

        // Partition block 0: FSD pointing to root directory ICB at block 1.
        {
            let fsd = sector_mut(&mut image, PART_START);
            fsd[400..404].copy_from_slice(&(DVD_SECTOR as u32).to_le_bytes());
            fsd[404..408].copy_from_slice(&1u32.to_le_bytes());
            fsd[408..410].copy_from_slice(&0u16.to_le_bytes());
            stamp_udf_tag(fsd, udf::TAG_FILE_SET, 0, 496);
        }

        // Root directory FIDs at block 2.
        let mut root_fids = Vec::new();
        root_fids.extend(build_udf_fid(2, 0x0A, 1, 0, None));
        root_fids.extend(build_udf_fid(2, 0x00, 3, 0, Some("SYSTEM.CNF")));
        root_fids.extend(build_udf_fid(2, 0x02, 5, 0, Some("SUBDIR")));
        sector_mut(&mut image, PART_START + 2)[..root_fids.len()].copy_from_slice(&root_fids);

        // Root directory FE at block 1.
        {
            let fe = sector_mut(&mut image, PART_START + 1);
            fe[27] = 4;
            fe[56..64].copy_from_slice(&(root_fids.len() as u64).to_le_bytes());
            fe[172..176].copy_from_slice(&8u32.to_le_bytes());
            fe[176..180].copy_from_slice(&(root_fids.len() as u32).to_le_bytes());
            fe[180..184].copy_from_slice(&2u32.to_le_bytes());
            stamp_udf_tag(fe, udf::TAG_FILE_ENTRY, 1, 184 - 16);
        }

        // SYSTEM.CNF FE at block 3, data at block 4.
        sector_mut(&mut image, PART_START + 4)[..sys_cnf.len()].copy_from_slice(&sys_cnf);
        {
            let fe = sector_mut(&mut image, PART_START + 3);
            fe[27] = 5;
            fe[56..64].copy_from_slice(&(sys_cnf.len() as u64).to_le_bytes());
            fe[172..176].copy_from_slice(&8u32.to_le_bytes());
            fe[176..180].copy_from_slice(&(sys_cnf.len() as u32).to_le_bytes());
            fe[180..184].copy_from_slice(&4u32.to_le_bytes());
            stamp_udf_tag(fe, udf::TAG_FILE_ENTRY, 3, 184 - 16);
        }

        // SUBDIR FE at block 5 with inline FIDs pointing to SCES_500.03 at block 6.
        let mut sub_fids = Vec::new();
        sub_fids.extend(build_udf_fid(5, 0x0A, 1, 0, None));
        sub_fids.extend(build_udf_fid(5, 0x00, 6, 0, Some("SCES_500.03")));
        {
            let fe = sector_mut(&mut image, PART_START + 5);
            fe[27] = 4;
            fe[34..36].copy_from_slice(&3u16.to_le_bytes());
            fe[56..64].copy_from_slice(&(sub_fids.len() as u64).to_le_bytes());
            fe[172..176].copy_from_slice(&(sub_fids.len() as u32).to_le_bytes());
            fe[176..176 + sub_fids.len()].copy_from_slice(&sub_fids);
            stamp_udf_tag(fe, udf::TAG_FILE_ENTRY, 5, (176 + sub_fids.len() - 16) as u16);
        }

        // SCES_500.03 FE at block 6 with inline payload.
        {
            let fe = sector_mut(&mut image, PART_START + 6);
            fe[27] = 5;
            fe[34..36].copy_from_slice(&3u16.to_le_bytes());
            fe[56..64].copy_from_slice(&(elf_bytes.len() as u64).to_le_bytes());
            fe[172..176].copy_from_slice(&(elf_bytes.len() as u32).to_le_bytes());
            fe[176..176 + elf_bytes.len()].copy_from_slice(&elf_bytes);
            stamp_udf_tag(fe, udf::TAG_FILE_ENTRY, 6, (176 + elf_bytes.len() - 16) as u16);
        }

        (image, sys_cnf, elf_bytes)
    }

    #[test]
    fn iso9660_reads_system_cnf_subdirs_case_insensitively_and_strips_version_suffix() {
        let (image, sys_cnf, elf_bytes) = build_iso9660_image();
        let mut disc = Disc::from_iso_bytes(image).expect("valid synthetic ISO 9660 image");

        assert_eq!(volume_label(&mut disc).as_deref(), Some("SLUS_20062"));
        assert_eq!(read_system_cnf(&mut disc).expect("SYSTEM.CNF"), sys_cnf);
        assert_eq!(read_file(&mut disc, &["system.cnf"]).expect("lowercase lookup"), sys_cnf);
        assert_eq!(read_file(&mut disc, &["SYSTEM.CNF;1"]).expect(";1 suffix lookup"), sys_cnf);
        assert_eq!(read_file(&mut disc, &["README"]).expect("extensionless README.;1"), b"Read me");

        // Subdirectory + multi-sector payload (> 2,048 bytes).
        assert_eq!(
            read_file(&mut disc, &["SUBDIR", "SCES_500.03"]).expect("subdir ELF"),
            elf_bytes
        );
        assert_eq!(
            read_file(&mut disc, &["subdir", "sces_500.03;1"]).expect("case-insensitive subdir"),
            elf_bytes
        );

        // Missing files, directory-as-file, invalid segments, and size cap return Err.
        assert!(read_file(&mut disc, &["NO_SUCH.FILE"]).is_err());
        assert!(read_file(&mut disc, &["SUBDIR", "MISSING.ELF"]).is_err());
        assert!(read_file(&mut disc, &["MISSING_DIR", "SCES_500.03"]).is_err());
        assert!(read_file(&mut disc, &["SUBDIR"]).is_err());
        assert!(read_file(&mut disc, &[]).is_err());
        assert!(read_file(&mut disc, &[""]).is_err());
        assert!(read_file(&mut disc, &[".."]).is_err());
        assert!(read_file(&mut disc, &["SUBDIR/SCES_500.03"]).is_err());
        assert!(read_file_with_limit(&mut disc, &["SUBDIR", "SCES_500.03"], 1024).is_err());
    }

    #[test]
    fn udf_reads_system_cnf_subdirs_and_volume_label() {
        let (image, sys_cnf, elf_bytes) = build_udf_image();
        let mut disc = Disc::from_iso_bytes(image).expect("valid synthetic UDF image");

        assert_eq!(volume_label(&mut disc).as_deref(), Some("PS2_UDF_DISC"));
        assert_eq!(read_system_cnf(&mut disc).expect("UDF SYSTEM.CNF"), sys_cnf);
        assert_eq!(
            read_file(&mut disc, &["SUBDIR", "SCES_500.03"]).expect("UDF subdir ELF"),
            elf_bytes
        );
        assert_eq!(
            read_file(&mut disc, &["subdir", "sces_500.03;1"]).expect("UDF case + ;1 strip"),
            elf_bytes
        );
        assert!(read_file(&mut disc, &["SUBDIR", "MISSING.ELF"]).is_err());
        assert!(read_file(&mut disc, &["SUBDIR"]).is_err());
        assert!(read_file_with_limit(&mut disc, &["SUBDIR", "SCES_500.03"], 4).is_err());
    }

    #[test]
    fn malformed_pvds_and_directory_records_return_err_without_panicking() {
        // 1. Short disc (< 16 sectors).
        let mut short_disc = Disc::from_iso_bytes(vec![0u8; 4 * DVD_SECTOR]).expect("short disc");
        assert_eq!(volume_label(&mut short_disc), None);
        assert!(read_system_cnf(&mut short_disc).is_err());

        // 2. Bad PVD signature ("CD999").
        let (mut bad_sig, _, _) = build_iso9660_image();
        sector_mut(&mut bad_sig, 16)[1..6].copy_from_slice(b"CD999");
        let mut disc_sig = Disc::from_iso_bytes(bad_sig).expect("bad sig disc");
        assert_eq!(volume_label(&mut disc_sig), None);
        assert!(read_system_cnf(&mut disc_sig).is_err());

        // 3. Unsupported logical block size (512).
        let (mut bad_blk, _, _) = build_iso9660_image();
        write_both_u16(&mut sector_mut(&mut bad_blk, 16)[128..132], 512);
        let mut disc_blk = Disc::from_iso_bytes(bad_blk).expect("bad block size disc");
        assert_eq!(volume_label(&mut disc_blk), None);
        assert!(read_system_cnf(&mut disc_blk).is_err());

        // 4. Root directory record missing directory flag or pointing past disc end.
        let (mut bad_root, _, _) = build_iso9660_image();
        sector_mut(&mut bad_root, 16)[156 + 25] = 0;
        let mut disc_root = Disc::from_iso_bytes(bad_root).expect("bad root flags disc");
        assert!(read_system_cnf(&mut disc_root).is_err());

        let (mut oob_root, _, _) = build_iso9660_image();
        write_both_u32(&mut sector_mut(&mut oob_root, 16)[156 + 2..156 + 10], 999_999);
        let mut disc_oob = Disc::from_iso_bytes(oob_root).expect("oob root disc");
        assert!(read_system_cnf(&mut disc_oob).is_err());

        // 5. Corrupt directory record length (< 34) in root directory.
        let (mut bad_dir, _, _) = build_iso9660_image();
        sector_mut(&mut bad_dir, 18)[0] = 10;
        let mut disc_dir = Disc::from_iso_bytes(bad_dir).expect("bad dir record disc");
        assert!(read_system_cnf(&mut disc_dir).is_err());

        // 6. Malicious 3 GiB file length in directory record must be rejected without allocating.
        let (mut huge_file, _, _) = build_iso9660_image();
        // Root dir has '.' (34 bytes) + '..' (34 bytes), then SYSTEM.CNF;1 at offset 68.
        write_both_u32(&mut sector_mut(&mut huge_file, 18)[68 + 10..68 + 18], 0xC000_0000);
        let mut disc_huge = Disc::from_iso_bytes(huge_file).expect("huge file disc");
        assert!(read_system_cnf(&mut disc_huge).is_err());
    }
}
