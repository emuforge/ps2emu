//! Canonical PlayStation 2 title identification for `ps2emu-lab`.
//!
//! Delegates all disc (`SYSTEM.CNF`, ECMA-119 ISO 9660, ECMA-167 / OSTA UDF)
//! and ELF32 identification directly to [`ps2_core::identify`] so
//! `apps/ps2emu`, `apps/ps2emu-core`, `apps/ps2emu-lab`, and
//! `ps2emu-compatibility/titles.json` always agree on every title id.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use forge_disc::Disc;
use ps2_bios::system_cnf::{self, SystemCnf, VideoMode};
pub(crate) use ps2_core::identify::MediaKind;
#[cfg(test)]
pub(crate) use ps2_core::identify::sha1_hex;

/// Supported file extensions (lowercase, without leading dot) for PS2 media.
pub(crate) const MEDIA_EXTENSIONS: &[&str] = &["iso", "cue", "chd", "elf"];

/// Canonical title identity shared across `identify`, `sweep`, `pack`, `serve`,
/// and `reload`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TitleIdentity {
    /// Permanently lowercase title identifier valid for `forge_lab::data::Title`.
    pub id: String,
    /// Lowercase release token valid for `forge_lab::data::Run::release`.
    pub release: String,
    /// Canonical uppercase `AAAA-NNNNN` serial for retail PS2 discs, else `None`.
    pub serial: Option<String>,
    /// Region code inferred from the serial prefix (`NA`, `EU`, `JP`, `KR`, `CH`, `AS`).
    pub region: Option<String>,
    /// Optional raw `VER` string from `SYSTEM.CNF`.
    pub version: Option<String>,
    /// Optional `VMODE` from `SYSTEM.CNF`.
    pub video_mode: Option<VideoMode>,
    /// Human-readable display label (volume identifier, serial, or filename stem).
    pub label: String,
    /// Media category.
    pub kind: MediaKind,
}

impl TitleIdentity {
    /// Whether this title should default to PAL video timing.
    #[must_use]
    pub(crate) fn is_pal(&self) -> bool {
        match self.video_mode {
            Some(VideoMode::Pal) => true,
            Some(VideoMode::Ntsc) => false,
            None => self.region.as_deref() == Some("EU"),
        }
    }

    fn from_core(core: ps2_core::identify::TitleIdentity) -> Self {
        let release = release_word(core.version.as_deref());
        let label = core
            .label
            .or_else(|| core.serial.clone())
            .or_else(|| core.boot_path.last().cloned())
            .unwrap_or_else(|| core.id[..core.id.len().min(12)].to_owned());
        Self {
            id: core.id,
            release,
            serial: core.serial,
            region: core.region,
            version: core.version,
            video_mode: core.video_mode,
            label,
            kind: core.kind,
        }
    }
}

/// Converts an optional `SYSTEM.CNF` `VER` string into a valid lowercase
/// `forge_lab` release word (`[a-z0-9_-]`, length 1..=32), defaulting to `"0"`.
pub(crate) fn release_word(version: Option<&str>) -> String {
    let Some(raw) = version else {
        return "0".to_owned();
    };
    let mut out = String::new();
    for ch in raw.trim().chars() {
        if out.len() >= 32 {
            break;
        }
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_' {
            out.push(c);
        } else if c == '.' {
            out.push('-');
        }
    }
    if out.is_empty() { "0".to_owned() } else { out }
}

/// Reads and parses `SYSTEM.CNF` plus the `BOOT2` ELF bytes from `disc`.
pub(crate) fn read_disc_boot_elf(disc: &mut Disc) -> Result<(SystemCnf, Vec<u8>), String> {
    let cnf_bytes = ps2_core::identify::read_disc_file(disc, &["SYSTEM.CNF"])
        .map_err(|_| "disc does not contain SYSTEM.CNF".to_owned())?;
    let cnf = system_cnf::parse(&cnf_bytes).map_err(|e| e.to_string())?;
    let path_refs: Vec<&str> = cnf.boot_path.iter().map(String::as_str).collect();
    let elf_bytes = ps2_core::identify::read_disc_file(disc, &path_refs)
        .map_err(|e| format!("cannot read BOOT2 executable {}: {e}", cnf.boot2))?;
    Ok((cnf, elf_bytes))
}

/// Identifies a PlayStation 2 optical disc image already opened in `disc`.
pub(crate) fn identify_disc(disc: &mut Disc) -> Result<TitleIdentity, String> {
    ps2_core::identify::identify_disc(disc).map(TitleIdentity::from_core)
}

/// Identifies a standalone `.elf` file from its raw bytes.
#[cfg(test)]
pub(crate) fn identify_elf_bytes(
    bytes: &[u8],
    label_hint: Option<&str>,
) -> Result<TitleIdentity, String> {
    ps2_core::identify::identify_elf_bytes(bytes, label_hint).map(TitleIdentity::from_core)
}

/// Reads a file strictly read-only into memory.
pub(crate) fn read_readonly(path: &Path) -> Result<Vec<u8>, String> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes)
}

/// Identifies a standalone `.elf` or optical disc image (`.iso`, `.cue`, `.chd`,
/// or `.zip` containing a disc) strictly read-only.
pub(crate) fn identify_path(path: &Path) -> Result<TitleIdentity, String> {
    let ext =
        path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();
    if ext == "zip" {
        let mut disc = Disc::open_start(path)?;
        return identify_disc(&mut disc);
    }
    ps2_core::identify::identify_path(path).map(TitleIdentity::from_core)
}

/// Returns whether `path` has a supported PlayStation 2 media extension.
fn is_media_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    MEDIA_EXTENSIONS.contains(&lower.as_str()) || (lower == "zip" && Disc::is_in_zip(path))
}

fn collect_media(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if meta.is_dir() {
        let entries = std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", path.display()))?;
            let child = entry.path();
            if child.is_dir() {
                collect_media(&child, out)?;
            } else if child.is_file() && is_media_file(&child) {
                out.push(child);
            }
        }
    }
    Ok(())
}

/// Finds all PlayStation 2 game files named directly or under directories in
/// `paths`, returning them sorted and deduplicated.
pub(crate) fn find_games(paths: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    for raw in paths {
        collect_media(Path::new(raw), &mut found)?;
    }
    found.sort();
    found.dedup();
    if found.is_empty() {
        return Err("no PS2 games found; pass .iso, .cue, .chd, or .elf files or folders".into());
    }
    Ok(found)
}
