//! Stamps `PS2EMU_LAB_COMMIT` with the 12-character lowercase git HEAD commit
//! hash plus `-dirty` when the working tree has uncommitted changes (or
//! `000000000000-dirty` when git metadata is unavailable), so `ps2emu-lab pack`
//! refuses builds with local changes.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

const FALLBACK: &str = "000000000000-dirty";

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).current_dir(dir).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

fn emit_git_rerun_hints(manifest_dir: &Path) {
    let Some(raw) = git(manifest_dir, &["rev-parse", "--git-dir"]) else {
        return;
    };
    let git_dir = PathBuf::from(raw.trim());
    let git_dir = if git_dir.is_absolute() { git_dir } else { manifest_dir.join(git_dir) };
    let head_path = git_dir.join("HEAD");
    if head_path.is_file() {
        println!("cargo:rerun-if-changed={}", head_path.display());
        if let Ok(head_text) = std::fs::read_to_string(&head_path)
            && let Some(reference) = head_text.trim().strip_prefix("ref:")
        {
            let ref_path = git_dir.join(reference.trim());
            if ref_path.is_file() {
                println!("cargo:rerun-if-changed={}", ref_path.display());
            }
        }
    }
    let index_path = git_dir.join("index");
    if index_path.is_file() {
        println!("cargo:rerun-if-changed={}", index_path.display());
    }
}

fn resolve_commit(manifest_dir: &Path) -> String {
    let Some(head) = git(manifest_dir, &["rev-parse", "HEAD"]) else {
        return FALLBACK.to_owned();
    };
    let head = head.trim();
    if head.len() < 12 || !head[..12].bytes().all(|b| b.is_ascii_hexdigit()) {
        return FALLBACK.to_owned();
    }
    let short = head[..12].to_ascii_lowercase();
    let dirty = match git(manifest_dir, &["status", "--porcelain"]) {
        Some(status) => !status.trim().is_empty(),
        None => true,
    };
    if dirty { format!("{short}-dirty") } else { short }
}

fn main() {
    println!("cargo:rerun-if-env-changed=PS2EMU_LAB_COMMIT");
    let manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    emit_git_rerun_hints(&manifest_dir);
    let commit = resolve_commit(&manifest_dir);
    println!("cargo:rustc-env=PS2EMU_LAB_COMMIT={commit}");
}
