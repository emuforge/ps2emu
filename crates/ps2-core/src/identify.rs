//! Canonical PlayStation 2 title identification for optical discs (`.iso`,
//! `.cue`, `.chd`) and standalone `.elf` executables.
//!
//! `TitleIdentity::id` is permanently lowercase ASCII (`[a-z0-9_-]`, 1..=64
//! bytes) so it satisfies `forge-lab`'s title id validation:
//! - **Retail PS2 disc** (`SYSTEM.CNF` `BOOT2` basename matching
//!   `^[A-Za-z]{4}_[0-9]{3}\.[0-9]{2}$`): `id = "aaaa-nnnnn"` (lowercase),
//!   `serial = Some("AAAA-NNNNN")` (uppercase), `region`, `version`, and
//!   `label` (volume identifier if non-empty, else `serial`).
//! - **Homebrew PS2 disc** (`SYSTEM.CNF` with valid non-retail `BOOT2`):
//!   `id` = lowercase 40-char hex SHA-1 of the `BOOT2` executable bytes on
//!   disc, `serial = None`.
//! - **Standalone `.elf`**: validated via [`crate::elf::parse_elf`]; `id` =
//!   lowercase 40-char hex SHA-1 of the raw ELF bytes, `serial = None`.
//! - **PlayStation 1 disc** (`BOOT` without `BOOT2`): rejected with an
//!   explicit error.
//!
//! Disc file reads support ECMA-119 (ISO 9660, Primary Volume Descriptor at
//! LBA 16) with ECMA-167 / OSTA UDF fallback via [`forge_disc::udf::Volume`].

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::io::Read;
use std::path::Path;

use forge_disc::Disc;
use ps2_bios::system_cnf::{self, RegionCode, VideoMode};
use ps2_cdvd::fs as disc_fs;
use sha1::{Digest, Sha1};

use crate::elf::parse_elf;

/// Maximum byte size read for `SYSTEM.CNF` (64 KiB).
const MAX_SYSTEM_CNF_BYTES: usize = 64 << 10;
/// Maximum byte size read for a disc executable or standalone `.elf` (64 MiB).
const MAX_ELF_BYTES: usize = 64 << 20;

/// Classification of identified PlayStation 2 media.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaKind {
    /// Retail PlayStation 2 optical disc with a standard `AAAA-NNNNN` serial.
    RetailDisc,
    /// Homebrew PlayStation 2 optical disc with a non-retail `BOOT2` path.
    HomebrewDisc,
    /// Standalone PlayStation 2 ELF32 little-endian MIPS executable.
    StandaloneElf,
}

/// Canonical identity of a PlayStation 2 disc image or standalone `.elf`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TitleIdentity {
    /// Canonical lowercase emuforge title id (`aaaa-nnnnn` or 40-char hex SHA-1).
    pub id: String,
    /// Optional volume label or title string.
    pub label: Option<String>,
    /// Canonical uppercase serial (`AAAA-NNNNN`) for retail discs, or `None`.
    pub serial: Option<String>,
    /// Region code (`"NA"`, `"EU"`, `"JP"`, `"KR"`, `"CH"`, or `"AS"`), if known.
    pub region: Option<String>,
    /// Version string from `SYSTEM.CNF` `VER`, if present.
    pub version: Option<String>,
    /// Video mode declared by `SYSTEM.CNF` `VMODE`, if present.
    pub video_mode: Option<VideoMode>,
    /// Normalized `BOOT2` path components on disc (empty for standalone `.elf`).
    pub boot_path: Vec<String>,
    /// Kind of identified media.
    pub kind: MediaKind,
}

/// Computes the 40-character lowercase hexadecimal SHA-1 digest of `bytes`.
#[must_use]
pub fn sha1_hex(bytes: &[u8]) -> String {
    let digest = Sha1::digest(bytes);
    let mut out = String::with_capacity(40);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Identifies a PlayStation 2 disc image (`.iso`, `.cue`, `.chd`) or
/// standalone `.elf` at `path`.
///
/// # Errors
/// Returns a human-readable error if the file cannot be read, has an
/// unsupported extension, is a PlayStation 1 disc, lacks a valid `SYSTEM.CNF`
/// / `BOOT2`, or is not a valid ELF32 little-endian MIPS executable.
pub fn identify_path(path: &Path) -> Result<TitleIdentity, String> {
    let ext = path.extension().and_then(OsStr::to_str).unwrap_or("");
    if ext.eq_ignore_ascii_case("elf") {
        let mut file = forge_disc::opened::open(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let mut bytes = Vec::new();
        file.by_ref()
            .take((MAX_ELF_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if bytes.len() > MAX_ELF_BYTES {
            return Err(format!(
                "{}: ELF exceeds maximum size of {} bytes",
                path.display(),
                MAX_ELF_BYTES
            ));
        }
        let stem = path.file_stem().and_then(OsStr::to_str).filter(|s| !s.is_empty());
        return identify_elf_bytes(&bytes, stem).map_err(|e| format!("{}: {e}", path.display()));
    }

    if ext.eq_ignore_ascii_case("iso")
        || ext.eq_ignore_ascii_case("cue")
        || ext.eq_ignore_ascii_case("chd")
    {
        let mut disc = Disc::open(path)?;
        return identify_disc(&mut disc).map_err(|e| format!("{}: {e}", path.display()));
    }

    Err(format!("{}: unsupported file type (expected .iso, .cue, .chd, or .elf)", path.display()))
}

/// Validates and identifies a standalone PlayStation 2 `.elf` image from raw
/// bytes.
///
/// # Errors
/// Returns an error if `bytes` is not a valid ELF32 little-endian MIPS
/// executable targeting EE main RAM.
pub fn identify_elf_bytes(bytes: &[u8], label: Option<&str>) -> Result<TitleIdentity, String> {
    let _ = parse_elf(bytes).map_err(|e| format!("invalid PlayStation 2 ELF: {e}"))?;
    let clean_label = label.map(str::trim).filter(|s| !s.is_empty()).map(ToOwned::to_owned);
    Ok(TitleIdentity {
        id: sha1_hex(bytes),
        label: clean_label,
        serial: None,
        region: None,
        version: None,
        video_mode: None,
        boot_path: Vec::new(),
        kind: MediaKind::StandaloneElf,
    })
}

/// Identifies a PlayStation 2 optical disc image by reading `SYSTEM.CNF` via
/// ECMA-119 (ISO 9660) or ECMA-167 / OSTA UDF.
///
/// # Errors
/// Returns an error if `SYSTEM.CNF` is absent, describes a PlayStation 1 disc
/// (`BOOT` without `BOOT2`), lacks `BOOT2`, or (for homebrew discs) its
/// `BOOT2` executable cannot be read from the disc.
pub fn identify_disc(disc: &mut Disc) -> Result<TitleIdentity, String> {
    let cnf_bytes = read_disc_file_capped(disc, &["SYSTEM.CNF"], MAX_SYSTEM_CNF_BYTES)
        .map_err(|e| format!("cannot read SYSTEM.CNF from disc: {e}"))?;
    let cnf = system_cnf::parse(&cnf_bytes).map_err(|e| format!("{e}"))?;
    let vol_label = read_disc_volume_label(disc);

    if let Some(serial) = cnf.serial {
        let id = serial.to_ascii_lowercase();
        let region = resolve_region(cnf.region, cnf.video_mode).map(ToOwned::to_owned);
        let label = vol_label.or_else(|| Some(serial.clone()));
        Ok(TitleIdentity {
            id,
            label,
            serial: Some(serial),
            region,
            version: cnf.version,
            video_mode: cnf.video_mode,
            boot_path: cnf.boot_path,
            kind: MediaKind::RetailDisc,
        })
    } else {
        let boot_refs: Vec<&str> = cnf.boot_path.iter().map(String::as_str).collect();
        let boot_bytes = read_disc_file_capped(disc, &boot_refs, MAX_ELF_BYTES)
            .map_err(|e| format!("cannot read homebrew BOOT2 executable ({}): {e}", cnf.boot2))?;
        Ok(TitleIdentity {
            id: sha1_hex(&boot_bytes),
            label: vol_label,
            serial: None,
            region: None,
            version: cnf.version,
            video_mode: cnf.video_mode,
            boot_path: cnf.boot_path,
            kind: MediaKind::HomebrewDisc,
        })
    }
}

/// Reads a file from `disc` at path `components` (case-insensitive, ignoring
/// ISO 9660 `;1` version suffixes), trying ECMA-119 ISO 9660 first and
/// falling back to ECMA-167 / OSTA UDF.
///
/// # Errors
/// Returns an error if the file cannot be located or exceeds 64 MiB.
pub fn read_disc_file(disc: &mut Disc, components: &[&str]) -> Result<Vec<u8>, String> {
    read_disc_file_capped(disc, components, MAX_ELF_BYTES)
}

/// Reads the disc's volume identifier from ECMA-119 ISO 9660 PVD or ECMA-167 /
/// OSTA UDF Logical Volume Descriptor, returning `None` when empty or absent.
#[must_use]
pub fn read_disc_volume_label(disc: &mut Disc) -> Option<String> {
    disc_fs::volume_label(disc)
}

fn read_disc_file_capped(
    disc: &mut Disc,
    components: &[&str],
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    disc_fs::read_file_with_limit(disc, components, max_bytes)
}

const fn region_code_str(region: RegionCode) -> &'static str {
    match region {
        RegionCode::Na => "NA",
        RegionCode::Eu => "EU",
        RegionCode::Jp => "JP",
        RegionCode::Kr => "KR",
        RegionCode::Ch => "CH",
        RegionCode::As => "AS",
    }
}

/// Maps the parsed serial region to its canonical string, cross-checking
/// `VMODE` when the serial prefix did not identify a region.
const fn resolve_region(
    region: Option<RegionCode>,
    video_mode: Option<VideoMode>,
) -> Option<&'static str> {
    if let Some(code) = region {
        return Some(region_code_str(code));
    }
    match video_mode {
        Some(VideoMode::Pal) => Some("EU"),
        Some(VideoMode::Ntsc) | None => None,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use forge_disc::DVD_SECTOR;

    use super::*;
    use crate::elf::build_test_elf;

    /// Matches `forge_lab::data::Title::validate`'s `word(&self.id)` check.
    fn is_valid_forge_lab_id(id: &str) -> bool {
        let plain = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_".contains(&b);
        (1..=64).contains(&id.len()) && id.bytes().all(plain)
    }

    fn push_dir_record(buf: &mut Vec<u8>, name: &[u8], lba: u32, len: u32, is_dir: bool) {
        let pad = usize::from(name.len().is_multiple_of(2));
        let rec_len = 33 + name.len() + pad;
        let start = buf.len();
        buf.resize(start + rec_len, 0);
        buf[start] = rec_len as u8;
        buf[start + 2..start + 6].copy_from_slice(&lba.to_le_bytes());
        buf[start + 6..start + 10].copy_from_slice(&lba.to_be_bytes());
        buf[start + 10..start + 14].copy_from_slice(&len.to_le_bytes());
        buf[start + 14..start + 18].copy_from_slice(&len.to_be_bytes());
        buf[start + 25] = if is_dir { 0x02 } else { 0x00 };
        buf[start + 28..start + 30].copy_from_slice(&1u16.to_le_bytes());
        buf[start + 30..start + 32].copy_from_slice(&1u16.to_be_bytes());
        buf[start + 32] = name.len() as u8;
        buf[start + 33..start + 33 + name.len()].copy_from_slice(name);
    }

    type IsoFile<'a> = (&'a str, &'a [u8]);

    /// Builds a minimal ECMA-119 ISO 9660 disc image containing root files and
    /// an optional single subdirectory.
    fn build_iso(
        volume_id: &str,
        root_files: &[IsoFile<'_>],
        subdir: Option<(&str, &[IsoFile<'_>])>,
    ) -> Vec<u8> {
        // Layout:
        // 0..16: system area
        // 16: PVD
        // 17: Volume Descriptor Set Terminator
        // 18: root directory (1 sector)
        // 19: optional subdirectory (1 sector)
        // 20..: file extents
        let root_lba: u32 = 18;
        let mut next_lba: u32 = if subdir.is_some() { 20 } else { 19 };
        let mut file_extents: Vec<(u32, &[u8])> = Vec::new();

        let mut root_dir = Vec::new();
        push_dir_record(&mut root_dir, &[0x00], root_lba, DVD_SECTOR as u32, true);
        push_dir_record(&mut root_dir, &[0x01], root_lba, DVD_SECTOR as u32, true);

        for &(name, data) in root_files {
            let lba = next_lba;
            let sectors = data.len().div_ceil(DVD_SECTOR).max(1) as u32;
            next_lba += sectors;
            push_dir_record(&mut root_dir, name.as_bytes(), lba, data.len() as u32, false);
            file_extents.push((lba, data));
        }

        let mut sub_dir_bytes = Vec::new();
        if let Some((sub_name, sub_files)) = subdir {
            let sub_lba: u32 = 19;
            push_dir_record(&mut root_dir, sub_name.as_bytes(), sub_lba, DVD_SECTOR as u32, true);
            push_dir_record(&mut sub_dir_bytes, &[0x00], sub_lba, DVD_SECTOR as u32, true);
            push_dir_record(&mut sub_dir_bytes, &[0x01], root_lba, DVD_SECTOR as u32, true);
            for &(name, data) in sub_files {
                let lba = next_lba;
                let sectors = data.len().div_ceil(DVD_SECTOR).max(1) as u32;
                next_lba += sectors;
                push_dir_record(&mut sub_dir_bytes, name.as_bytes(), lba, data.len() as u32, false);
                file_extents.push((lba, data));
            }
        }

        let total_sectors = next_lba;
        let mut image = vec![0u8; total_sectors as usize * DVD_SECTOR];

        // Sector 16: Primary Volume Descriptor.
        let pvd = &mut image[16 * DVD_SECTOR..17 * DVD_SECTOR];
        pvd[0] = 1;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[6] = 1;
        pvd[40..72].fill(b' ');
        let vol_bytes = volume_id.as_bytes();
        let copy_len = vol_bytes.len().min(32);
        pvd[40..40 + copy_len].copy_from_slice(&vol_bytes[..copy_len]);
        pvd[80..84].copy_from_slice(&total_sectors.to_le_bytes());
        pvd[84..88].copy_from_slice(&total_sectors.to_be_bytes());
        pvd[128..130].copy_from_slice(&(DVD_SECTOR as u16).to_le_bytes());
        pvd[130..132].copy_from_slice(&(DVD_SECTOR as u16).to_be_bytes());
        // Root directory record at offset 156 (34 bytes).
        pvd[156] = 34;
        pvd[158..162].copy_from_slice(&root_lba.to_le_bytes());
        pvd[162..166].copy_from_slice(&root_lba.to_be_bytes());
        pvd[166..170].copy_from_slice(&(DVD_SECTOR as u32).to_le_bytes());
        pvd[170..174].copy_from_slice(&(DVD_SECTOR as u32).to_be_bytes());
        pvd[181] = 0x02;
        pvd[188] = 1;
        pvd[189] = 0x00;

        // Sector 17: Volume Descriptor Set Terminator.
        let term = &mut image[17 * DVD_SECTOR..18 * DVD_SECTOR];
        term[0] = 255;
        term[1..6].copy_from_slice(b"CD001");
        term[6] = 1;

        // Sector 18: root directory.
        image[18 * DVD_SECTOR..18 * DVD_SECTOR + root_dir.len()].copy_from_slice(&root_dir);
        if !sub_dir_bytes.is_empty() {
            image[19 * DVD_SECTOR..19 * DVD_SECTOR + sub_dir_bytes.len()]
                .copy_from_slice(&sub_dir_bytes);
        }

        // File extents.
        for (lba, data) in file_extents {
            let start = lba as usize * DVD_SECTOR;
            image[start..start + data.len()].copy_from_slice(data);
        }

        image
    }

    fn temp_file(name: &str, bytes: &[u8]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ps2-core-identify-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join(name);
        std::fs::write(&path, bytes).expect("write temp media");
        path
    }

    #[test]
    fn retail_ntsc_pal_and_jp_discs_produce_lowercase_ids_and_uppercase_serials() {
        // NTSC retail disc with volume label.
        let ntsc_cnf = b"BOOT2 = cdrom0:\\SLUS_200.62;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
        let ntsc_iso = build_iso("TEST_NTSC_VOL", &[("SYSTEM.CNF;1", ntsc_cnf)], None);
        let ntsc_path = temp_file("ntsc_retail.iso", &ntsc_iso);
        let ntsc = identify_path(&ntsc_path).expect("NTSC retail disc identifies");
        assert_eq!(ntsc.id, "slus-20062");
        assert!(is_valid_forge_lab_id(&ntsc.id));
        assert_eq!(ntsc.serial.as_deref(), Some("SLUS-20062"));
        assert_eq!(ntsc.region.as_deref(), Some("NA"));
        assert_eq!(ntsc.version.as_deref(), Some("1.00"));
        assert_eq!(ntsc.label.as_deref(), Some("TEST_NTSC_VOL"));
        assert_eq!(ntsc.video_mode, Some(VideoMode::Ntsc));
        assert_eq!(ntsc.kind, MediaKind::RetailDisc);

        // PAL retail disc in subdirectory with empty volume label (falls back to serial).
        let pal_cnf = b"BOOT2 = cdrom0:\\SUBDIR\\SCES_500.03;1\nVER = 2.01\nVMODE = PAL\n";
        let pal_iso = build_iso("", &[("SYSTEM.CNF;1", pal_cnf)], Some(("SUBDIR", &[])));
        let mut pal_disc = Disc::from_iso_bytes(pal_iso).expect("valid PAL ISO");
        let pal = identify_disc(&mut pal_disc).expect("PAL retail disc identifies");
        assert_eq!(pal.id, "sces-50003");
        assert!(is_valid_forge_lab_id(&pal.id));
        assert_eq!(pal.serial.as_deref(), Some("SCES-50003"));
        assert_eq!(pal.region.as_deref(), Some("EU"));
        assert_eq!(pal.version.as_deref(), Some("2.01"));
        assert_eq!(pal.label.as_deref(), Some("SCES-50003"));
        assert_eq!(pal.video_mode, Some(VideoMode::Pal));
        assert_eq!(pal.boot_path, vec!["SUBDIR", "SCES_500.03"]);
        assert_eq!(pal.kind, MediaKind::RetailDisc);

        // JP retail disc with lowercase BOOT2 and omitted VMODE.
        let jp_cnf = b"BOOT2=cdrom0:/slpm_650.52\n";
        let jp_iso = build_iso("JP_TITLE", &[("SYSTEM.CNF;1", jp_cnf)], None);
        let mut jp_disc = Disc::from_iso_bytes(jp_iso).expect("valid JP ISO");
        let jp = identify_disc(&mut jp_disc).expect("JP retail disc identifies");
        assert_eq!(jp.id, "slpm-65052");
        assert!(is_valid_forge_lab_id(&jp.id));
        assert_eq!(jp.serial.as_deref(), Some("SLPM-65052"));
        assert_eq!(jp.region.as_deref(), Some("JP"));
        assert_eq!(jp.version, None);
        assert_eq!(jp.label.as_deref(), Some("JP_TITLE"));
        assert_eq!(jp.kind, MediaKind::RetailDisc);

        let _ = std::fs::remove_file(&ntsc_path);
    }

    #[test]
    fn homebrew_disc_hashes_boot2_executable_bytes_with_no_serial() {
        let elf_bytes = build_test_elf(0x0010_0000, &[(0x0010_0000, &[0x00, 0x00, 0x00, 0x00], 4)]);
        let cnf = b"BOOT2 = cdrom0:\\APPS\\MAIN.ELF;1\r\nVER = 0.2\r\nVMODE = NTSC\r\n";
        let iso = build_iso(
            "HOMEBREW_DISC",
            &[("SYSTEM.CNF;1", cnf)],
            Some(("APPS", &[("MAIN.ELF;1", &elf_bytes)])),
        );
        let mut disc = Disc::from_iso_bytes(iso).expect("valid homebrew ISO");
        let id = identify_disc(&mut disc).expect("homebrew disc identifies");
        assert_eq!(id.id, sha1_hex(&elf_bytes));
        assert_eq!(id.id.len(), 40);
        assert!(is_valid_forge_lab_id(&id.id));
        assert_eq!(id.serial, None);
        assert_eq!(id.label.as_deref(), Some("HOMEBREW_DISC"));
        assert_eq!(id.version.as_deref(), Some("0.2"));
        assert_eq!(id.kind, MediaKind::HomebrewDisc);
    }

    #[test]
    fn standalone_elf_hashes_raw_bytes_and_rejects_invalid_elf() {
        let elf_bytes = build_test_elf(0x0010_0000, &[(0x0010_0000, &[0x08, 0x00, 0x04, 0x00], 8)]);
        let elf_path = temp_file("demo.elf", &elf_bytes);
        let id = identify_path(&elf_path).expect("standalone ELF identifies");
        assert_eq!(id.id, sha1_hex(&elf_bytes));
        assert_eq!(id.id.len(), 40);
        assert!(is_valid_forge_lab_id(&id.id));
        assert_eq!(id.serial, None);
        assert_eq!(id.label.as_deref(), Some("demo"));
        assert_eq!(id.kind, MediaKind::StandaloneElf);

        let bad_path = temp_file("corrupt.elf", b"not an elf");
        let err = identify_path(&bad_path).unwrap_err();
        assert!(err.contains("ELF"), "unexpected error: {err}");

        let _ = std::fs::remove_file(&elf_path);
        let _ = std::fs::remove_file(&bad_path);
    }

    #[test]
    fn playstation_1_disc_with_boot_without_boot2_is_rejected() {
        let ps1_cnf = b"BOOT = cdrom:\\SLUS_001.23;1\r\nTCB = 4\r\nEVENT = 10\r\n";
        let iso = build_iso("PS1_DISC", &[("SYSTEM.CNF;1", ps1_cnf)], None);
        let mut disc = Disc::from_iso_bytes(iso).expect("valid ISO container");
        let err = identify_disc(&mut disc).unwrap_err();
        assert!(
            err.contains("PlayStation 1") || err.contains("BOOT2"),
            "expected explicit PS1 rejection, got: {err}"
        );
    }
}
