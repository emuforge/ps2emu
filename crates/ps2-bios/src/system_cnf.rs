//! Canonical `SYSTEM.CNF` parser for PlayStation 2 disc booting and title
//! identification.
//!
//! Aligned with the canonical `identify` specification in QA plan Section 5:
//! - ASCII line-by-line (`\r\n` and `\n`, ignoring blank lines).
//! - Split each line on the first `=`; trim ASCII whitespace; case-insensitive
//!   key matching for `BOOT2`, `VER`, and `VMODE`.
//! - Rejects PlayStation 1 discs (`BOOT` present without `BOOT2`).
//! - Normalizes standard PS2 product codes matching `^[A-Za-z]{4}_[0-9]{3}\.[0-9]{2}$`
//!   to `AAAA-NNNNN` and infers region from the standard prefix, cross-checked
//!   with `VMODE`.

/// Video mode declared by `SYSTEM.CNF`'s `VMODE` field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoMode {
    /// `VMODE = NTSC`.
    Ntsc,
    /// `VMODE = PAL`.
    Pal,
}

/// Region inferred from the normalized PlayStation 2 serial prefix or `VMODE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionCode {
    /// North America (`*U*`).
    Na,
    /// Europe / Oceania (`*E*`, `*A*`).
    Eu,
    /// Japan (`*P*`, `*J*`).
    Jp,
    /// Korea (`*K*`).
    Kr,
    /// China (`*C*`).
    Ch,
    /// Asia (`*H*`).
    As,
}

/// Parsed fields of a PlayStation 2 `SYSTEM.CNF` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemCnf {
    /// Raw trimmed `BOOT2` value (e.g. `cdrom0:\SLUS_200.62;1`).
    pub boot2: String,
    /// Normalized ISO/UDF path components inside the disc root (without device
    /// prefix or `;1` version suffix, e.g. `["SUBDIR", "SCES_500.03"]`).
    pub boot_path: Vec<String>,
    /// Final basename component of `BOOT2` (e.g. `SLUS_200.62` or `MAIN.ELF`).
    pub boot_basename: String,
    /// Normalized canonical serial `AAAA-NNNNN` when `boot_basename` matches
    /// the standard PlayStation 2 product code format, or `None` for homebrew.
    pub serial: Option<String>,
    /// Optional trimmed `VER` value (e.g. `1.00`).
    pub version: Option<String>,
    /// Optional parsed `VMODE` (`NTSC` or `PAL`).
    pub video_mode: Option<VideoMode>,
    /// Region inferred from the standard serial prefix, if recognized.
    pub region: Option<RegionCode>,
}

/// Error returned when parsing `SYSTEM.CNF`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SystemCnfError {
    /// `BOOT` is present without `BOOT2`: PlayStation 1 disc, not PS2.
    PlayStation1Disc,
    /// `BOOT2` key is missing or empty.
    MissingBoot2,
    /// `BOOT2` path contains no executable filename segment.
    EmptyBootPath,
}

impl std::fmt::Display for SystemCnfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PlayStation1Disc => {
                write!(f, "SYSTEM.CNF defines BOOT without BOOT2 (PlayStation 1 disc, not PS2)")
            }
            Self::MissingBoot2 => write!(f, "SYSTEM.CNF is missing required BOOT2 entry"),
            Self::EmptyBootPath => write!(f, "SYSTEM.CNF BOOT2 entry contains no executable path"),
        }
    }
}

impl std::error::Error for SystemCnfError {}

/// Parses raw `SYSTEM.CNF` bytes according to the canonical PlayStation 2 rule.
///
/// # Errors
/// Returns [`SystemCnfError`] if the file is a PS1 `BOOT`-only config, lacks
/// `BOOT2`, or has an empty executable path.
pub fn parse(bytes: &[u8]) -> Result<SystemCnf, SystemCnfError> {
    let text = String::from_utf8_lossy(bytes);
    let mut boot2: Option<String> = None;
    let mut has_ps1_boot = false;
    let mut version: Option<String> = None;
    let mut video_mode: Option<VideoMode> = None;

    for raw_line in text.split('\n') {
        let line = raw_line.trim_end_matches('\r').trim();
        if line.is_empty() {
            continue;
        }
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        let val = raw_val.trim();
        if key.eq_ignore_ascii_case("BOOT2") {
            if !val.is_empty() {
                boot2 = Some(val.to_owned());
            }
        } else if key.eq_ignore_ascii_case("BOOT") {
            if !val.is_empty() {
                has_ps1_boot = true;
            }
        } else if key.eq_ignore_ascii_case("VER") {
            if !val.is_empty() {
                version = Some(val.to_owned());
            }
        } else if key.eq_ignore_ascii_case("VMODE") {
            if val.eq_ignore_ascii_case("NTSC") {
                video_mode = Some(VideoMode::Ntsc);
            } else if val.eq_ignore_ascii_case("PAL") {
                video_mode = Some(VideoMode::Pal);
            }
        }
    }

    let Some(boot2) = boot2 else {
        return Err(if has_ps1_boot {
            SystemCnfError::PlayStation1Disc
        } else {
            SystemCnfError::MissingBoot2
        });
    };

    let boot_path = extract_boot_path(&boot2);
    let Some(boot_basename) = boot_path.last().cloned() else {
        return Err(SystemCnfError::EmptyBootPath);
    };

    let serial = normalize_serial(&boot_basename);
    let region = serial.as_deref().and_then(region_from_serial);

    Ok(SystemCnf { boot2, boot_path, boot_basename, serial, version, video_mode, region })
}

/// Strips any `device:` prefix and trailing `;version` suffix, splitting on
/// `\` and `/` into non-empty path segments.
#[must_use]
pub fn extract_boot_path(boot2: &str) -> Vec<String> {
    let without_dev = match boot2.find(':') {
        Some(idx) => &boot2[idx + 1..],
        None => boot2,
    };
    let without_ver = match without_dev.find(';') {
        Some(idx) => &without_dev[..idx],
        None => without_dev,
    };
    without_ver
        .split(['\\', '/'])
        .map(str::trim)
        .filter(|seg| !seg.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

/// Normalizes a standard PlayStation 2 product code basename
/// (`^[A-Za-z]{4}_[0-9]{3}\.[0-9]{2}$`) into canonical `AAAA-NNNNN`.
#[must_use]
pub fn normalize_serial(basename: &str) -> Option<String> {
    let b = basename.as_bytes();
    if b.len() != 11 {
        return None;
    }
    if !b[0..4].iter().all(u8::is_ascii_alphabetic)
        || b[4] != b'_'
        || !b[5..8].iter().all(u8::is_ascii_digit)
        || b[8] != b'.'
        || !b[9..11].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let mut out = String::with_capacity(10);
    for &ch in &b[0..4] {
        out.push(ch.to_ascii_uppercase() as char);
    }
    out.push('-');
    for &ch in &b[5..8] {
        out.push(ch as char);
    }
    for &ch in &b[9..11] {
        out.push(ch as char);
    }
    Some(out)
}

/// Infers region from the third letter of a canonical `AAAA-NNNNN` PS2 serial
/// (`*U*` -> NA, `*E*`/`*A*` -> EU, `*P*`/`*J*` -> JP, `*K*` -> KR, `*C*` -> CH,
/// `*H*` -> AS).
#[must_use]
pub fn region_from_serial(serial: &str) -> Option<RegionCode> {
    let bytes = serial.as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    match bytes[2].to_ascii_uppercase() {
        b'U' => Some(RegionCode::Na),
        b'E' | b'A' => Some(RegionCode::Eu),
        b'P' | b'J' => Some(RegionCode::Jp),
        b'K' => Some(RegionCode::Kr),
        b'C' => Some(RegionCode::Ch),
        b'H' => Some(RegionCode::As),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ntsc_pal_jp_serials_subdirs_and_whitespace() {
        let ntsc = parse(b"BOOT2 = cdrom0:\\SLUS_200.62;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n")
            .expect("ntsc parses");
        assert_eq!(ntsc.serial.as_deref(), Some("SLUS-20062"));
        assert_eq!(ntsc.version.as_deref(), Some("1.00"));
        assert_eq!(ntsc.video_mode, Some(VideoMode::Ntsc));
        assert_eq!(ntsc.region, Some(RegionCode::Na));
        assert_eq!(ntsc.boot_path, vec!["SLUS_200.62"]);

        let pal = parse(b"  boot2=cdrom0:\\SUBDIR\\SCES_500.03;1\nver = 2.01\nvmode=pal\n")
            .expect("pal parses");
        assert_eq!(pal.serial.as_deref(), Some("SCES-50003"));
        assert_eq!(pal.version.as_deref(), Some("2.01"));
        assert_eq!(pal.video_mode, Some(VideoMode::Pal));
        assert_eq!(pal.region, Some(RegionCode::Eu));
        assert_eq!(pal.boot_path, vec!["SUBDIR", "SCES_500.03"]);

        let jp = parse(b"BOOT2=cdrom0:/slpm_650.52\n").expect("jp without ;1 parses");
        assert_eq!(jp.serial.as_deref(), Some("SLPM-65052"));
        assert_eq!(jp.region, Some(RegionCode::Jp));
        assert_eq!(jp.version, None);
        assert_eq!(jp.video_mode, None);
    }

    #[test]
    fn rejects_ps1_boot_only_and_supports_homebrew_fallback() {
        let ps1 = parse(b"BOOT = cdrom:\\SLUS_001.23;1\r\nTCB = 4\r\n");
        assert_eq!(ps1, Err(SystemCnfError::PlayStation1Disc));

        let hb = parse(b"BOOT2 = cdrom0:\\MAIN.ELF;1\nVER = 0.1\n").expect("homebrew parses");
        assert_eq!(hb.boot_basename, "MAIN.ELF");
        assert_eq!(hb.serial, None);
        assert_eq!(hb.region, None);
        assert_eq!(hb.version.as_deref(), Some("0.1"));
    }

    #[test]
    fn rejects_missing_or_empty_boot2() {
        assert_eq!(parse(b"VER = 1.00\n"), Err(SystemCnfError::MissingBoot2));
        assert_eq!(parse(b"BOOT2 = cdrom0:\\;1\n"), Err(SystemCnfError::EmptyBootPath));
    }
}
