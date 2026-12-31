//! Unattended batch sweeping, summary reporting, batch packing, and savestate
//! reload determinism checking on top of `forge-lab`.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use forge_lab::batch::{self, Found, tenths};
use forge_lab::data::{self, Batch, Movie, Run, SHOWN};
use forge_lab::picture::{Control, Print};
use forge_lab::queue::{self, Ended};
use forge_lab::report::{Outcome, Stage, Who, signature, today};
use serde::{Deserialize, Serialize};

use crate::identify::{self, TitleIdentity};
use crate::session::{JPEG_QUALITY, Ps2Session};

/// Emulator id registered in `ps2emu-compatibility/emulator.json`.
pub(crate) const EMULATOR_ID: &str = "ps2emu";
/// Console system id registered in `ps2emu-compatibility/emulator.json`.
pub(crate) const SYSTEM_ID: &str = "ps2";
/// Compatibility database repository (`owner/name`).
pub(crate) const COMPAT_REPO: &str = "emuforge/ps2emu-compatibility";
/// Build commit stamped by `build.rs` (12 lowercase hex chars, or `...-dirty`).
pub(crate) const COMMIT: &str = env!("PS2EMU_LAB_COMMIT");

/// Per-run record filename inside each run folder.
const RECORD_FILE: &str = "sweep.json";
/// How often to inspect the framebuffer during a sweep, in frames.
///
/// Chosen odd (~0.5 s at 60 Hz) so consecutive inspections alternate between
/// odd and even frames, ensuring titles that alternate interlaced fields or
/// double-buffered `DISPFB` pages with one blank buffer are never hidden from
/// even-only sampling.
const LOOK_EVERY: u32 = 29;

/// Returns whether sweep frame `frame` (`1..=total_frames`) should inspect the
/// display framebuffer and persist a checkpoint.
#[must_use]
pub(crate) const fn should_inspect_frame(frame: u32, total_frames: u32) -> bool {
    frame.is_multiple_of(LOOK_EVERY) || frame == total_frames
}
/// Frames after the first picture before unattended presses begin.
const FIRST_PRESS: u32 = 240;
/// Mean greyscale distance above which a picture counts as a new scene.
const NEW_SCENE: f64 = 12.0;
/// Maximum distinct scenes kept in memory before selecting `SHOWN` (2) JPEGs.
const SCENES_KEPT: usize = 24;
/// Subprocess wall-clock timeout multiplier per emulated second.
const LIMIT_MULTIPLIER: u64 = 8;

/// Per-run JSON record written beside a title's sweep pictures.
///
/// Never stores host file paths or game filenames.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Record {
    /// Canonical lowercase title id.
    pub id: String,
    /// Lowercase release token (e.g. `1-00` or `0`).
    pub release: String,
    /// Display label from the disc/ELF metadata.
    pub name: String,
    /// Lab build commit (`PS2EMU_LAB_COMMIT`).
    pub commit: String,
    /// UTC date (`YYYY-MM-DD`).
    pub date: String,
    /// How the run ended.
    pub outcome: Outcome,
    /// Cause text (normalized via `signature` before publishing).
    pub why: String,
    /// Emulated seconds executed.
    pub seconds: f64,
    /// Emulated seconds until the first non-blank picture, if any.
    pub first_picture: Option<f64>,
    /// Number of distinct non-blank scenes seen.
    pub scenes: u32,
    /// Control proof measurement, if performed.
    #[serde(default)]
    pub control: Option<Control>,
    /// Who vouched for `in-game` or `playable`, if anyone.
    #[serde(default)]
    pub vouched: Option<Who>,
    /// Movie credit for `playable` runs, if any.
    #[serde(default)]
    pub movie: Option<Movie>,
    /// Peak SPU2 audio amplitude observed across the run (`Some(0)` = silence).
    /// Kept in local sweep records and never published in batches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_peak: Option<u16>,
    /// Last EE/IOP program counters recorded at the most recent checkpoint.
    /// Kept in local sweep records and never published in batches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_pc: Option<String>,
}

impl Record {
    /// Creates an initial record marked `Crashed` before launching the child
    /// subprocess so an abrupt crash still leaves a valid record.
    pub(crate) fn new(commit: &str, identity: &TitleIdentity) -> Self {
        Self {
            id: identity.id.clone(),
            release: identity.release.clone(),
            name: identity.label.clone(),
            commit: commit.to_owned(),
            date: today(),
            outcome: Outcome::Crashed,
            why: String::new(),
            seconds: 0.0,
            first_picture: None,
            scenes: 0,
            control: None,
            vouched: None,
            movie: None,
            audio_peak: None,
            last_pc: None,
        }
    }

    /// Run output folder under `out` (`<id>-<release>`).
    pub(crate) fn folder(&self, out: &Path) -> PathBuf {
        out.join(format!("{}-{}", self.id, self.release))
    }

    /// Reads `sweep.json` from `folder`.
    pub(crate) fn read(folder: &Path) -> Result<Self, String> {
        let path = folder.join(RECORD_FILE);
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Atomically writes `sweep.json` into `folder` via a sibling temp file
    /// and rename so a mid-write timeout kill never corrupts persisted progress.
    pub(crate) fn write(&self, folder: &Path) -> Result<(), String> {
        let path = folder.join(RECORD_FILE);
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        write_atomic(&path, text.as_bytes())
    }

    /// Computes the compatibility [`Stage`] backed by this record's evidence.
    pub(crate) fn stage(&self) -> Stage {
        match (&self.movie, self.control.filter(Control::proven), self.vouched) {
            (Some(_), _, Some(_)) => Stage::Playable,
            (_, Some(_), Some(_)) => Stage::InGame,
            (_, Some(_), None) => Stage::Responds,
            _ if self.first_picture.is_some() => Stage::Picture,
            _ => Stage::Nothing,
        }
    }

    /// Converts this local record into a publishable `forge_lab::data::Run`.
    pub(crate) fn to_run(&self) -> Run {
        let stage = self.stage();
        Run {
            title: self.id.clone(),
            release: self.release.clone(),
            backend: "interpreter".into(),
            method: Who::Unattended,
            stage,
            outcome: self.outcome,
            reason: signature(&self.why),
            seconds: tenths(self.seconds),
            first_picture: self.first_picture.map(tenths),
            scenes: self.scenes,
            control: self.control,
            vouched: self.vouched.filter(|_| stage >= Stage::InGame),
            movie: self.movie.clone().filter(|_| stage == Stage::Playable),
            pictures: 0,
        }
    }
}

/// Refuses titles listed in `forge_lab::data::BLOCKED` for `system`.
pub(crate) fn check_not_blocked(system: &str, id: &str) -> Result<(), String> {
    if data::is_blocked(system, id) {
        Err(format!("title '{id}' is blocked for system '{system}' (forge_lab::data::BLOCKED)"))
    } else {
        Ok(())
    }
}

/// Atomically writes `bytes` to `path` by writing a sibling `.tmp` file and
/// renaming it into place.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut tmp_name = path
        .file_name()
        .map(|n| n.to_os_string())
        .ok_or_else(|| format!("{}: missing file name", path.display()))?;
    tmp_name.push(".tmp");
    let tmp = path.with_file_name(tmp_name);
    std::fs::write(&tmp, bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// Removes any leftover `.tmp` files in `folder` after a killed subprocess.
fn cleanup_temp_files(folder: &Path) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "tmp") {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// Formats the current EE and IOP PCs for local progress checkpoints.
fn format_last_pc(ee_pc: u32, iop_pc: u32) -> String {
    format!("ee=0x{ee_pc:08x} iop=0x{iop_pc:08x}")
}

/// Returns existing JPEG scene files in `folder` (`scene00.jpg`, `scene01.jpg`, ...).
pub(crate) fn scene_files(folder: &Path) -> Vec<PathBuf> {
    (0..SCENES_KEPT)
        .map(|n| folder.join(format!("scene{n:02}.jpg")))
        .take_while(|p| p.is_file())
        .collect()
}

/// Reads every valid `sweep.json` record directly under `out`, sorted by
/// `(id, release)`.
pub(crate) fn all_records(out: &Path) -> Vec<(PathBuf, Record)> {
    let mut records = Vec::new();
    let Ok(entries) = std::fs::read_dir(out) else {
        return records;
    };
    for entry in entries.flatten() {
        let folder = entry.path();
        if folder.join(RECORD_FILE).is_file() {
            match Record::read(&folder) {
                Ok(record) => records.push((folder, record)),
                Err(why) => eprintln!("left out: {why}"),
            }
        }
    }
    records.sort_by(|(_, a), (_, b)| (&a.id, &a.release).cmp(&(&b.id, &b.release)));
    records
}

/// Unattended button schedule mirroring `forge-sweep`.
fn unattended_buttons(since_first: u32, second_half: bool) -> Vec<String> {
    let Some(time) = since_first.checked_sub(FIRST_PRESS) else {
        return Vec::new();
    };
    let (turn, at) = (time / 100, time % 100);
    let mut out = Vec::new();
    if second_half {
        out.push("right".to_owned());
        if at < 10 {
            out.push("cross".to_owned());
        } else if (50..60).contains(&at) {
            out.push("circle".to_owned());
        }
    } else if at < 10 {
        if turn.is_multiple_of(2) {
            out.push("start".to_owned());
        } else {
            out.push("cross".to_owned());
        }
    }
    out
}

/// Runs a single title inside the current process (`sweep --run-one`), writing
/// its `sweep.json` record and up to 2 JPEG pictures (`forge_lab::data::chosen`)
/// into `folder`.
pub(crate) fn run_one_with_commit(
    game: &Path,
    seconds: u64,
    folder: &Path,
    commit: &str,
) -> Result<Record, String> {
    let ident = identify::identify_path(game)?;
    check_not_blocked(SYSTEM_ID, &ident.id)?;
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    for old in scene_files(folder) {
        std::fs::remove_file(&old).map_err(|e| format!("{}: {e}", old.display()))?;
    }

    let mut record = Record::new(commit, &ident);
    let mut session = match Ps2Session::open(game, ident) {
        Ok(session) => session,
        Err(why) => {
            record.outcome = Outcome::BootError;
            record.why = signature(&why);
            record.audio_peak = None;
            record.write(folder)?;
            return Ok(record);
        }
    };

    let rate = session.rate();
    let total_frames = ((seconds as f64) * rate).round().max(1.0) as u32;
    let mut seen: Vec<Print> = Vec::new();
    let mut scene_jpegs: Vec<Vec<u8>> = Vec::new();
    let mut first_frame: Option<u32> = None;

    for frame in 1..=total_frames {
        let since = first_frame.map_or(0, |f| frame.saturating_sub(f));
        let held = unattended_buttons(since, frame > total_frames / 2);
        if held.is_empty() {
            session.clear_buttons();
        } else {
            let _ = session.set_buttons(&held);
        }
        session.step_frame();
        record.seconds = f64::from(frame) / rate;

        if should_inspect_frame(frame, total_frames) {
            if let Some(print) = session.print().filter(|p| !p.is_blank()) {
                if first_frame.is_none() {
                    first_frame = Some(frame);
                    record.first_picture = Some(record.seconds);
                }
                if seen.iter().all(|other| other.distance(&print) > NEW_SCENE) {
                    if scene_jpegs.len() < SCENES_KEPT
                        && let Ok(jpg) = session.encode_jpeg(JPEG_QUALITY)
                    {
                        let idx = scene_jpegs.len();
                        let path = folder.join(format!("scene{idx:02}.jpg"));
                        write_atomic(&path, &jpg)?;
                        scene_jpegs.push(jpg);
                    }
                    seen.push(print);
                }
            }
            record.scenes = u32::try_from(seen.len()).unwrap_or(u32::MAX);
            record.audio_peak = Some(session.audio_peak());
            record.last_pc = Some(format_last_pc(session.ee_pc(), session.iop_pc()));
            record.write(folder)?;
        }
    }

    // Prune incrementally written scene JPEGs down to up to `SHOWN` (2) middle
    // pictures selected via `forge_lab::data::chosen`.
    let chosen_range = data::chosen(scene_jpegs.len());
    let chosen_count = chosen_range.len();
    for (idx, jpg) in scene_jpegs[chosen_range].iter().enumerate() {
        let path = folder.join(format!("scene{idx:02}.jpg"));
        write_atomic(&path, jpg)?;
    }
    for extra in chosen_count..scene_jpegs.len() {
        let path = folder.join(format!("scene{extra:02}.jpg"));
        let _ = std::fs::remove_file(&path);
    }

    record.outcome = Outcome::Running;
    record.why.clear();
    record.scenes = u32::try_from(seen.len()).unwrap_or(u32::MAX);
    record.audio_peak = Some(session.audio_peak());
    record.last_pc = Some(format_last_pc(session.ee_pc(), session.iop_pc()));
    record.write(folder)?;
    Ok(record)
}

/// Finalizes a subprocess run's `sweep.json` record after `queue::supervise`
/// finishes, preserving any incremental progress persisted by the child before
/// a wall-clock timeout or crash.
pub(crate) fn finalize_subprocess_record(
    folder: &Path,
    ended: Ended,
    fallback: &Record,
) -> Result<Record, String> {
    cleanup_temp_files(folder);
    let mut result = Record::read(folder).unwrap_or_else(|_| fallback.clone());
    match ended {
        Ended::Done => return Ok(result),
        Ended::Crashed => {
            result.outcome = Outcome::Crashed;
        }
        Ended::TimedOut => {
            result.outcome = Outcome::Hung;
            result.why = match result.last_pc.as_deref() {
                Some(pc) => format!("wall-clock timeout at {:.1}s ({pc})", result.seconds),
                None => format!("wall-clock timeout at {:.1}s", result.seconds),
            };
        }
    }
    result.write(folder)?;
    Ok(result)
}

/// Runs a single title in an isolated child subprocess with a wall-clock limit.
fn sweep_subprocess(
    program: &Path,
    game: &Path,
    record: &Record,
    folder: &Path,
    seconds: u64,
) -> Result<Record, String> {
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    for old in scene_files(folder) {
        std::fs::remove_file(&old).map_err(|e| format!("{}: {e}", old.display()))?;
    }
    record.write(folder)?;

    let mut command = Command::new(program);
    command
        .args(["sweep", "--run-one"])
        .arg(game)
        .args(["--seconds", &seconds.to_string(), "--out"])
        .arg(folder)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let limit = Duration::from_secs(60 + LIMIT_MULTIPLIER * seconds);
    let ended = queue::supervise(&mut command, limit).map_err(|e| e.to_string())?;

    finalize_subprocess_record(folder, ended, record)
}

/// Discovers titles in `paths`, refuses blocked titles, and runs each eligible
/// release in its own subprocess using `forge_lab::queue::each`.
pub(crate) fn sweep(
    paths: &[String],
    jobs: usize,
    seconds: u64,
    again: Option<Outcome>,
    out: &Path,
) -> Result<(), String> {
    let files = identify::find_games(paths)?;
    println!("{} files to inspect", files.len());

    let mut work: BTreeMap<PathBuf, (PathBuf, Record)> = BTreeMap::new();
    let mut skipped: BTreeMap<&'static str, usize> = BTreeMap::new();
    for path in files {
        let ident = match identify::identify_path(&path) {
            Ok(ident) => ident,
            Err(_) => {
                *skipped.entry("unrecognized or unreadable").or_default() += 1;
                continue;
            }
        };
        if check_not_blocked(SYSTEM_ID, &ident.id).is_err() {
            *skipped.entry("blocked by forge_lab::data::BLOCKED").or_default() += 1;
            continue;
        }
        let record = Record::new(COMMIT, &ident);
        let folder = record.folder(out);
        match work.entry(folder) {
            Entry::Vacant(entry) => {
                entry.insert((path, record));
            }
            Entry::Occupied(_) => {
                *skipped.entry("duplicate release").or_default() += 1;
            }
        }
    }
    for (why, count) in skipped {
        println!("skipped: {count:5}  {why}");
    }

    let total_found = work.len();
    work.retain(|folder, (_, record)| {
        let prev = Record::read(folder).ok();
        match again {
            Some(outcome) => prev.is_some_and(|r| r.outcome == outcome),
            None => prev.is_none_or(|r| r.commit != record.commit),
        }
    });

    let program = std::env::current_exe().map_err(|e| e.to_string())?;
    let to_run = work.len();
    let done = AtomicUsize::new(0);
    println!("{to_run} of {total_found} releases to run, {jobs} worker(s), {seconds} s each");

    queue::each(work.into_iter().collect(), jobs, |(folder, (path, record))| {
        let idx = done.fetch_add(1, Ordering::Relaxed) + 1;
        match sweep_subprocess(&program, &path, &record, &folder, seconds) {
            Ok(done_rec) => {
                let silent =
                    if done_rec.outcome == Outcome::Running && done_rec.audio_peak == Some(0) {
                        " [silent audio]"
                    } else {
                        ""
                    };
                println!(
                    "[{idx}/{to_run}] {} ({}): {} {}{silent}",
                    done_rec.name,
                    done_rec.release,
                    done_rec.outcome.name(),
                    done_rec.why
                );
            }
            Err(why) => eprintln!("[{idx}/{to_run}] {}: {why}", folder.display()),
        }
    });

    print_summary(out);
    Ok(())
}

/// Aggregated summary of sweep records grouped by stage and normalized cause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SummaryReport {
    /// Counts per compatibility stage (`Stage::ALL` order).
    pub stages: [(Stage, usize); 5],
    /// Total records summarized.
    pub total: usize,
    /// Records that showed at least one non-blank picture.
    pub with_picture: usize,
    /// Failure / pictureless buckets keyed by `(outcome_name, signature)` sorted
    /// by descending count.
    pub causes: Vec<((&'static str, String), Vec<String>)>,
    /// Running titles with non-zero `audio_peak`.
    pub audible: usize,
    /// Running titles with `audio_peak == Some(0)`.
    pub silent: Vec<String>,
}

/// Aggregates `records` into stage counts, `signature`-grouped failure causes,
/// and audio statistics.
pub(crate) fn summarize_records(records: &[Record]) -> SummaryReport {
    let mut stages = [
        (Stage::Nothing, 0),
        (Stage::Picture, 0),
        (Stage::Responds, 0),
        (Stage::InGame, 0),
        (Stage::Playable, 0),
    ];
    let mut with_picture = 0usize;
    let mut cause_map: BTreeMap<(&'static str, String), Vec<String>> = BTreeMap::new();
    let mut audible = 0usize;
    let mut silent = Vec::new();

    for rec in records {
        let stage = rec.stage();
        for (s, count) in &mut stages {
            if *s == stage {
                *count += 1;
            }
        }
        if rec.first_picture.is_some() {
            with_picture += 1;
        }
        match (rec.outcome, rec.first_picture) {
            (Outcome::Running, Some(_)) => {}
            (Outcome::Running, None) => {
                cause_map
                    .entry((rec.outcome.name(), "without a picture".to_owned()))
                    .or_default()
                    .push(rec.name.clone());
            }
            _ => {
                cause_map
                    .entry((rec.outcome.name(), signature(&rec.why)))
                    .or_default()
                    .push(rec.name.clone());
            }
        }
        if rec.outcome == Outcome::Running {
            match rec.audio_peak {
                Some(0) => silent.push(rec.name.clone()),
                Some(_) => audible += 1,
                None => {}
            }
        }
    }

    let mut causes: Vec<_> = cause_map.into_iter().collect();
    causes.sort_by(|(ka, va), (kb, vb)| vb.len().cmp(&va.len()).then_with(|| ka.cmp(kb)));

    SummaryReport { stages, total: records.len(), with_picture, causes, audible, silent }
}

/// Prints the summary report for all sweep records under `out`.
pub(crate) fn print_summary(out: &Path) {
    let records: Vec<Record> = all_records(out).into_iter().map(|(_, r)| r).collect();
    let report = summarize_records(&records);
    for (stage, count) in report.stages {
        println!("{count:5}  {}", stage.name());
    }
    println!(
        "{} releases in {}, {} with a picture",
        report.total,
        out.display(),
        report.with_picture
    );
    for ((outcome, why), names) in &report.causes {
        let preview = names.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
        println!("{:5}  {outcome} {why} ({preview})", names.len());
    }
    if report.audible > 0 || !report.silent.is_empty() {
        if report.silent.is_empty() {
            println!("audio: {} audible, 0 silent", report.audible);
        } else {
            let preview = report.silent.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
            println!(
                "audio: {} audible, {} silent ({preview})",
                report.audible,
                report.silent.len()
            );
        }
    }
}

/// Packs current-commit runs from `out` into a new batch directory `to`,
/// validating against `database_dir` (`emulator.json` and `titles.json`) and
/// calling `forge_lab::batch::write` (which refuses `-dirty` builds).
pub(crate) fn pack_with_commit(
    to: &Path,
    database_dir: &Path,
    out: &Path,
    commit: &str,
) -> Result<Batch, String> {
    let database = data::load(database_dir).map_err(|wrong| wrong.join("\n"))?;
    if (&*database.emulator.id, &*database.emulator.system) != (EMULATOR_ID, SYSTEM_ID) {
        return Err("the database is for another emulator or console".into());
    }

    let mut found = Vec::new();
    let mut unknown_titles = Vec::new();
    let mut skipped_other_commit = 0usize;

    for (folder, record) in all_records(out) {
        if record.commit != commit {
            skipped_other_commit += 1;
            continue;
        }
        if check_not_blocked(SYSTEM_ID, &record.id).is_err() {
            continue;
        }
        let Some(title) = database.titles.get(&record.id) else {
            unknown_titles.push(record.id.clone());
            continue;
        };
        title.validate().map_err(|why| format!("titles.json: {}: {why}", title.id))?;

        let pictures = if title.pictures {
            let all_pics = scene_files(&folder);
            let range = data::chosen(all_pics.len());
            all_pics[range].to_vec()
        } else {
            Vec::new()
        };
        if pictures.len() > SHOWN {
            return Err(format!("{}: more than {SHOWN} pictures", record.id));
        }
        found.push(Found { run: record.to_run(), pictures });
    }

    if !unknown_titles.is_empty() {
        unknown_titles.sort();
        unknown_titles.dedup();
        return Err(format!(
            "titles missing from {}/titles.json: {}",
            database_dir.display(),
            unknown_titles.join(", ")
        ));
    }

    let host = batch::host("not used");
    let batch = batch::write(to, EMULATOR_ID, COMPAT_REPO, commit, host, found)?;
    println!(
        "{}: {} runs, {:.1} MB of pictures; {skipped_other_commit} other-build record(s) skipped",
        to.join(&batch.id).display(),
        batch.runs.len(),
        batch.media.as_ref().map_or(0.0, |m| m.bytes as f64 / 1e6)
    );
    Ok(batch)
}

/// Runs two headless `Machine` instances on `game`, saves state halfway from
/// the first, dirties and loads that state into the second, and verifies every
/// subsequent frame matches identically.
pub(crate) fn reload(
    game: &Path,
    seconds: u64,
    frames_override: Option<u32>,
) -> Result<u32, String> {
    let ident = identify::identify_path(game)?;
    check_not_blocked(SYSTEM_ID, &ident.id)?;
    let mut first = Ps2Session::open(game, ident.clone())?;
    let mut second = Ps2Session::open(game, ident)?;

    let rate = first.rate();
    let total_frames =
        frames_override.unwrap_or_else(|| ((seconds as f64) * rate).round() as u32).max(2);
    let half = (total_frames / 2).max(1);
    let dirty = (half / 2).max(1);
    let verify_frames = (total_frames - half).max(1);

    for _ in 0..half {
        first.step_frame();
    }
    let state = first.save_state();

    // Advance the second instance before loading to confirm load_state replaces
    // all mutable state completely.
    for _ in 0..dirty {
        second.step_frame();
    }
    second.load_state(&state)?;

    let mut buf_a = Vec::new();
    let mut buf_b = Vec::new();
    for step in 0..verify_frames {
        first.step_frame();
        second.step_frame();
        let digest_a = first.frame_digest(&mut buf_a);
        let digest_b = second.frame_digest(&mut buf_b);
        if digest_a != digest_b {
            return Err(format!(
                "frame {} differed after reloading savestate from frame {half}",
                half + step + 1
            ));
        }
    }
    Ok(verify_frames)
}
