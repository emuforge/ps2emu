//! Unit and integration tests for `ps2emu-lab` using synthetic in-memory `.elf`
//! and ECMA-119 ISO 9660 images.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use forge_disc::{DVD_SECTOR, Disc};
use forge_lab::data::{self, BLOCKED, Emulator, SCHEMA, SHOWN, Title};
use forge_lab::queue::Ended;
use forge_lab::report::{Outcome, Stage};
use ps2_core::elf;

use crate::identify::{self, MediaKind};
use crate::server::{DispatchOutcome, InteractiveSession};
use crate::session::{self, JPEG_QUALITY, Ps2Session};
use crate::sweep::{self, Record};

/// Allocates a unique scratch directory for one test.
fn scratch(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("ps2emu-lab-{}-{seq}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// Builds a minimal valid ELF32 little-endian MIPS executable.
fn make_elf(entry: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; elf::EHDR_SIZE + elf::PHDR_SIZE];
    out[0..4].copy_from_slice(&elf::ELF_MAGIC);
    out[4] = elf::ELFCLASS32;
    out[5] = elf::ELFDATA2LSB;
    out[6] = elf::EV_CURRENT;
    out[16..18].copy_from_slice(&elf::ET_EXEC.to_le_bytes());
    out[18..20].copy_from_slice(&elf::EM_MIPS.to_le_bytes());
    out[20..24].copy_from_slice(&u32::from(elf::EV_CURRENT).to_le_bytes());
    out[24..28].copy_from_slice(&entry.to_le_bytes());
    out[28..32].copy_from_slice(&(elf::EHDR_SIZE as u32).to_le_bytes());
    out[40..42].copy_from_slice(&(elf::EHDR_SIZE as u16).to_le_bytes());
    out[42..44].copy_from_slice(&(elf::PHDR_SIZE as u16).to_le_bytes());
    out[44..46].copy_from_slice(&1u16.to_le_bytes());

    let data_off = out.len() as u32;
    out.extend_from_slice(payload);
    let base = elf::EHDR_SIZE;
    out[base..base + 4].copy_from_slice(&elf::PT_LOAD.to_le_bytes());
    out[base + 4..base + 8].copy_from_slice(&data_off.to_le_bytes());
    out[base + 8..base + 12].copy_from_slice(&entry.to_le_bytes());
    out[base + 12..base + 16].copy_from_slice(&entry.to_le_bytes());
    out[base + 16..base + 20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    out[base + 20..base + 24].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    out[base + 24..base + 28].copy_from_slice(&5u32.to_le_bytes());
    out[base + 28..base + 32].copy_from_slice(&4u32.to_le_bytes());
    out
}

/// Encodes a tight R5900 self-loop (`beq $zero, $zero, -1; nop`) at `entry`.
fn make_spin_elf(entry: u32) -> Vec<u8> {
    let beq_self: u32 = (4u32 << 26) | 0xFFFF;
    let nop: u32 = 0;
    let mut payload = Vec::with_capacity(8);
    payload.extend_from_slice(&beq_self.to_le_bytes());
    payload.extend_from_slice(&nop.to_le_bytes());
    make_elf(entry, &payload)
}

/// Encodes one ECMA-119 directory record (Clause 9.1).
fn encode_iso_dir_record(lba: u32, size: u32, is_dir: bool, name: &[u8]) -> Vec<u8> {
    let raw_len = 33 + name.len();
    let len = (raw_len + 1) & !1;
    let mut rec = vec![0u8; len];
    rec[0] = len as u8;
    rec[2..6].copy_from_slice(&lba.to_le_bytes());
    rec[6..10].copy_from_slice(&lba.to_be_bytes());
    rec[10..14].copy_from_slice(&size.to_le_bytes());
    rec[14..18].copy_from_slice(&size.to_be_bytes());
    rec[25] = if is_dir { 0x02 } else { 0x00 };
    rec[28..30].copy_from_slice(&1u16.to_le_bytes());
    rec[30..32].copy_from_slice(&1u16.to_be_bytes());
    rec[32] = name.len() as u8;
    rec[33..33 + name.len()].copy_from_slice(name);
    rec
}

type IsoFile<'a> = (&'a str, &'a [u8]);

/// Builds a synthetic ECMA-119 ISO 9660 disc image with optional subdirectory.
fn make_iso(
    volume_label: &str,
    root_files: &[IsoFile<'_>],
    subdir: Option<(&str, &[IsoFile<'_>])>,
) -> Vec<u8> {
    let root_lba: u32 = 18;
    let mut next_lba: u32 = if subdir.is_some() { 20 } else { 19 };
    let subdir_lba: u32 = 19;

    let mut root_dir = Vec::new();
    root_dir.extend_from_slice(&encode_iso_dir_record(root_lba, DVD_SECTOR as u32, true, &[0x00]));
    root_dir.extend_from_slice(&encode_iso_dir_record(root_lba, DVD_SECTOR as u32, true, &[0x01]));

    let mut file_extents: Vec<(u32, &[u8])> = Vec::new();
    for &(name, data) in root_files {
        let lba = next_lba;
        let sectors = data.len().div_ceil(DVD_SECTOR).max(1) as u32;
        next_lba += sectors;
        root_dir.extend_from_slice(&encode_iso_dir_record(
            lba,
            data.len() as u32,
            false,
            name.as_bytes(),
        ));
        file_extents.push((lba, data));
    }

    let mut sub_dir = Vec::new();
    if let Some((sub_name, sub_files)) = subdir {
        root_dir.extend_from_slice(&encode_iso_dir_record(
            subdir_lba,
            DVD_SECTOR as u32,
            true,
            sub_name.as_bytes(),
        ));
        sub_dir.extend_from_slice(&encode_iso_dir_record(
            subdir_lba,
            DVD_SECTOR as u32,
            true,
            &[0x00],
        ));
        sub_dir.extend_from_slice(&encode_iso_dir_record(
            root_lba,
            DVD_SECTOR as u32,
            true,
            &[0x01],
        ));
        for &(name, data) in sub_files {
            let lba = next_lba;
            let sectors = data.len().div_ceil(DVD_SECTOR).max(1) as u32;
            next_lba += sectors;
            sub_dir.extend_from_slice(&encode_iso_dir_record(
                lba,
                data.len() as u32,
                false,
                name.as_bytes(),
            ));
            file_extents.push((lba, data));
        }
    }

    let total_sectors = next_lba.max(24);
    let mut iso = vec![0u8; total_sectors as usize * DVD_SECTOR];

    // Sector 16: Primary Volume Descriptor.
    let pvd = &mut iso[16 * DVD_SECTOR..17 * DVD_SECTOR];
    pvd[0] = 0x01;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 0x01;
    pvd[40..72].fill(b' ');
    let label_bytes = volume_label.as_bytes();
    let label_len = label_bytes.len().min(32);
    pvd[40..40 + label_len].copy_from_slice(&label_bytes[..label_len]);
    pvd[80..84].copy_from_slice(&total_sectors.to_le_bytes());
    pvd[84..88].copy_from_slice(&total_sectors.to_be_bytes());
    pvd[128..130].copy_from_slice(&(DVD_SECTOR as u16).to_le_bytes());
    pvd[130..132].copy_from_slice(&(DVD_SECTOR as u16).to_be_bytes());
    let root_rec = encode_iso_dir_record(root_lba, DVD_SECTOR as u32, true, &[0x00]);
    pvd[156..156 + root_rec.len()].copy_from_slice(&root_rec);

    // Sector 17: Volume Descriptor Set Terminator.
    let term = &mut iso[17 * DVD_SECTOR..18 * DVD_SECTOR];
    term[0] = 0xFF;
    term[1..6].copy_from_slice(b"CD001");
    term[6] = 0x01;

    // Sector 18: Root directory.
    iso[root_lba as usize * DVD_SECTOR..root_lba as usize * DVD_SECTOR + root_dir.len()]
        .copy_from_slice(&root_dir);

    // Sector 19: Optional subdirectory.
    if subdir.is_some() {
        iso[subdir_lba as usize * DVD_SECTOR..subdir_lba as usize * DVD_SECTOR + sub_dir.len()]
            .copy_from_slice(&sub_dir);
    }

    // File extents.
    for (lba, data) in file_extents {
        let start = lba as usize * DVD_SECTOR;
        iso[start..start + data.len()].copy_from_slice(data);
    }

    iso
}

/// Writes a minimal valid `ps2emu-compatibility` database into `dir`.
fn write_compat_db(dir: &Path, titles: &[Title]) {
    std::fs::create_dir_all(dir.join("results")).expect("create db results dir");
    let emulator = Emulator {
        schema: SCHEMA,
        id: "ps2emu".into(),
        system: "ps2".into(),
        system_name: "PlayStation 2".into(),
        about: "A PlayStation 2 emulator in Rust.".into(),
        source: "emuforge/ps2emu".into(),
        docs: "/ps2emu/".into(),
        media: "/ps2emu-compatibility/".into(),
    };
    std::fs::write(
        dir.join("emulator.json"),
        serde_json::to_string_pretty(&emulator).expect("serialize emulator"),
    )
    .expect("write emulator.json");
    std::fs::write(
        dir.join("titles.json"),
        serde_json::to_string_pretty(titles).expect("serialize titles"),
    )
    .expect("write titles.json");
}

#[test]
fn identify_retail_ps2_iso_produces_lowercase_id_serial_region_version_and_label() {
    let elf = make_spin_elf(0x0010_0000);
    let ntsc_cnf = b"BOOT2 = cdrom0:\\SLUS_200.62;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
    let ntsc_iso =
        make_iso("TEST_NTSC", &[("SYSTEM.CNF;1", ntsc_cnf), ("SLUS_200.62;1", &elf)], None);
    let mut disc = Disc::from_iso_bytes(ntsc_iso).expect("valid ntsc iso");
    let ident = identify::identify_disc(&mut disc).expect("identifies ntsc");
    assert_eq!(ident.id, "slus-20062");
    assert_eq!(ident.serial.as_deref(), Some("SLUS-20062"));
    assert_eq!(ident.region.as_deref(), Some("NA"));
    assert_eq!(ident.version.as_deref(), Some("1.00"));
    assert_eq!(ident.release, "1-00");
    assert_eq!(ident.label, "TEST_NTSC");
    assert_eq!(ident.kind, MediaKind::RetailDisc);
    assert!(!ident.is_pal());

    let pal_cnf = b"BOOT2 = cdrom0:\\SUBDIR\\SCES_500.03;1\nVER = 2.01\nVMODE = PAL\n";
    let pal_iso =
        make_iso("", &[("SYSTEM.CNF;1", pal_cnf)], Some(("SUBDIR", &[("SCES_500.03;1", &elf)])));
    let mut pal_disc = Disc::from_iso_bytes(pal_iso).expect("valid pal iso");
    let pal_ident = identify::identify_disc(&mut pal_disc).expect("identifies pal");
    assert_eq!(pal_ident.id, "sces-50003");
    assert_eq!(pal_ident.serial.as_deref(), Some("SCES-50003"));
    assert_eq!(pal_ident.region.as_deref(), Some("EU"));
    assert_eq!(pal_ident.release, "2-01");
    assert_eq!(pal_ident.label, "SCES-50003");
    assert!(pal_ident.is_pal());
}

#[test]
fn identify_homebrew_iso_and_standalone_elf_use_lowercase_sha1() {
    let elf = make_spin_elf(0x0010_0000);
    let expected_sha1 = identify::sha1_hex(&elf);
    assert_eq!(expected_sha1.len(), 40);
    assert!(expected_sha1.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));

    let hb_cnf = b"BOOT2 = cdrom0:\\MAIN.ELF;1\nVER = 0.10\n";
    let hb_iso = make_iso("HOMEBREW", &[("SYSTEM.CNF;1", hb_cnf), ("MAIN.ELF;1", &elf)], None);
    let mut disc = Disc::from_iso_bytes(hb_iso).expect("valid homebrew iso");
    let hb_ident = identify::identify_disc(&mut disc).expect("identifies homebrew");
    assert_eq!(hb_ident.id, expected_sha1);
    assert_eq!(hb_ident.serial, None);
    assert_eq!(hb_ident.kind, MediaKind::HomebrewDisc);
    assert_eq!(hb_ident.label, "HOMEBREW");

    let elf_ident = identify::identify_elf_bytes(&elf, Some("demo")).expect("identifies elf");
    assert_eq!(elf_ident.id, expected_sha1);
    assert_eq!(elf_ident.serial, None);
    assert_eq!(elf_ident.release, "0");
    assert_eq!(elf_ident.label, "demo");
    assert_eq!(elf_ident.kind, MediaKind::StandaloneElf);

    assert!(identify::identify_elf_bytes(b"not-an-elf", None).is_err());
}

#[test]
fn identify_rejects_ps1_boot_only_disc() {
    let ps1_cnf = b"BOOT = cdrom:\\SLUS_001.23;1\r\nTCB = 4\r\n";
    let iso = make_iso("PS1_DISC", &[("SYSTEM.CNF;1", ps1_cnf)], None);
    let mut disc = Disc::from_iso_bytes(iso).expect("valid iso container");
    let err = identify::identify_disc(&mut disc).unwrap_err();
    assert!(err.contains("PlayStation 1"), "unexpected error: {err}");
}

#[test]
fn blocked_title_check_refuses_every_forge_blocked_entry() {
    assert!(sweep::check_not_blocked("ps2", "slus-20062").is_ok());
    assert!(!BLOCKED.is_empty());
    for &(system, id, _) in BLOCKED {
        let err = sweep::check_not_blocked(system, id).unwrap_err();
        assert!(err.contains("blocked"), "unexpected error: {err}");
    }
}

#[test]
fn read_only_guarantee_never_modifies_media_and_handles_readonly_files() {
    let dir = scratch("readonly");
    let elf = make_spin_elf(0x0010_0000);
    let elf_path = dir.join("demo.elf");
    std::fs::write(&elf_path, &elf).expect("write elf");

    let cnf = b"BOOT2 = cdrom0:\\SLUS_200.62;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
    let iso = make_iso("RO_TEST", &[("SYSTEM.CNF;1", cnf), ("SLUS_200.62;1", &elf)], None);
    let iso_path = dir.join("game.iso");
    std::fs::write(&iso_path, &iso).expect("write iso");

    // Mark both files strictly read-only.
    for path in [&elf_path, &iso_path] {
        let mut perms = std::fs::metadata(path).expect("metadata").permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(path, perms).expect("set readonly");
    }

    let elf_ident = identify::identify_path(&elf_path).expect("identify readonly elf");
    assert_eq!(elf_ident.kind, MediaKind::StandaloneElf);
    let iso_ident = identify::identify_path(&iso_path).expect("identify readonly iso");
    assert_eq!(iso_ident.id, "slus-20062");

    let run_dir = dir.join("run");
    let rec = sweep::run_one_with_commit(&iso_path, 1, &run_dir, "0123456789ab")
        .expect("run_one on readonly iso");
    assert_eq!(rec.outcome, Outcome::Running);
    assert!(rec.audio_peak.is_some());
    assert!(sweep::scene_files(&run_dir).len() <= SHOWN);

    let checked = sweep::reload(&elf_path, 1, Some(4)).expect("reload on readonly elf");
    assert_eq!(checked, 2);

    assert_eq!(std::fs::read(&elf_path).expect("read elf"), elf);
    assert_eq!(std::fs::read(&iso_path).expect("read iso"), iso);

    // Restore write permissions before removing temp dir.
    for path in [&elf_path, &iso_path] {
        let mut perms = std::fs::metadata(path).expect("metadata").permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        let _ = std::fs::set_permissions(path, perms);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pack_refuses_dirty_build_and_validates_titles_json() {
    let dir = scratch("pack");
    let db_dir = dir.join("db");
    let lab_dir = dir.join("lab");

    let titles = [
        Title {
            id: "slpm-65052".into(),
            name: "No Pictures Title".into(),
            aliases: Vec::new(),
            publisher: String::new(),
            pictures: false,
            known: Vec::new(),
        },
        Title {
            id: "slus-20062".into(),
            name: "Sample Title".into(),
            aliases: Vec::new(),
            publisher: String::new(),
            pictures: true,
            known: Vec::new(),
        },
    ];
    write_compat_db(&db_dir, &titles);

    let dirty_commit = "0123456789ab-dirty";
    let dirty_folder = lab_dir.join("slus-20062-1-00");
    std::fs::create_dir_all(&dirty_folder).expect("create dirty run dir");
    let dirty_rec = Record {
        id: "slus-20062".into(),
        release: "1-00".into(),
        name: "Sample Title".into(),
        commit: dirty_commit.into(),
        date: "2026-12-16".into(),
        outcome: Outcome::Running,
        why: String::new(),
        seconds: 10.0,
        first_picture: Some(1.0),
        scenes: 1,
        control: None,
        vouched: None,
        movie: None,
        audio_peak: Some(128),
        last_pc: None,
    };
    dirty_rec.write(&dirty_folder).expect("write dirty record");

    let dirty_out = dir.join("packed-dirty");
    let err = sweep::pack_with_commit(&dirty_out, &db_dir, &lab_dir, dirty_commit).unwrap_err();
    assert!(err.contains("local changes"), "unexpected dirty-pack error: {err}");
    assert!(!dirty_out.exists(), "dirty pack must not create output directory");

    // Unknown title must be rejected against titles.json.
    let clean_commit = "0123456789ab";
    let unknown_folder = lab_dir.join("sces-99999-1-00");
    std::fs::create_dir_all(&unknown_folder).expect("create unknown run dir");
    let unknown_rec =
        Record { id: "sces-99999".into(), commit: clean_commit.into(), ..dirty_rec.clone() };
    unknown_rec.write(&unknown_folder).expect("write unknown record");
    let unknown_out = dir.join("packed-unknown");
    let err = sweep::pack_with_commit(&unknown_out, &db_dir, &lab_dir, clean_commit).unwrap_err();
    assert!(err.contains("sces-99999"), "expected missing title error, got: {err}");
    assert!(!unknown_out.exists());
    std::fs::remove_dir_all(&unknown_folder).expect("remove unknown folder");

    // Clean commit with valid titles, JPEG pictures, and pictures=false respected.
    let rgba: Vec<u8> = (0..64 * 48).flat_map(|i| [(i % 256) as u8, 64, 192, 0xFF]).collect();
    let jpg = session::encode_jpeg_rgba(64, 48, &rgba, JPEG_QUALITY).expect("encode jpeg");
    assert!(jpg.starts_with(&[0xFF, 0xD8]) && jpg.ends_with(&[0xFF, 0xD9]));

    let clean_rec = Record { commit: clean_commit.into(), ..dirty_rec.clone() };
    clean_rec.write(&dirty_folder).expect("overwrite with clean record");
    for n in 0..4 {
        std::fs::write(dirty_folder.join(format!("scene{n:02}.jpg")), &jpg).expect("write jpg");
    }

    let hidden_folder = lab_dir.join("slpm-65052-1-00");
    std::fs::create_dir_all(&hidden_folder).expect("create hidden run dir");
    let hidden_rec = Record {
        id: "slpm-65052".into(),
        name: "No Pictures Title".into(),
        commit: clean_commit.into(),
        ..dirty_rec
    };
    hidden_rec.write(&hidden_folder).expect("write hidden record");
    std::fs::write(hidden_folder.join("scene00.jpg"), &jpg).expect("write hidden jpg");

    let clean_out = dir.join("packed-clean");
    let batch =
        sweep::pack_with_commit(&clean_out, &db_dir, &lab_dir, clean_commit).expect("clean pack");
    assert_eq!(batch.runs.len(), 2);
    let shown_run = batch.runs.iter().find(|r| r.title == "slus-20062").expect("slus run");
    let hidden_run = batch.runs.iter().find(|r| r.title == "slpm-65052").expect("slpm run");
    assert_eq!(shown_run.pictures as usize, SHOWN);
    assert_eq!(hidden_run.pictures, 0);
    assert!(clean_out.join(format!("{}.json", batch.id)).is_file());
    assert!(clean_out.join(format!("{}.tar", batch.id)).is_file());

    // Copying the packed batch into the compatibility DB passes forge_lab::data::load.
    std::fs::copy(
        clean_out.join(format!("{}.json", batch.id)),
        db_dir.join("results").join(format!("{}.json", batch.id)),
    )
    .expect("copy batch json");
    let loaded = data::load(&db_dir).expect("database validates with packed batch");
    assert_eq!(loaded.batches.len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reload_round_trip_matches_across_savestate_on_elf_and_iso() {
    let dir = scratch("reload");
    let elf = make_spin_elf(0x0010_0000);
    let elf_path = dir.join("spin.elf");
    std::fs::write(&elf_path, &elf).expect("write elf");
    assert_eq!(sweep::reload(&elf_path, 1, Some(4)).expect("elf reload"), 2);

    let cnf = b"BOOT2 = cdrom0:\\SLUS_200.62;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
    let iso = make_iso("RELOAD_ISO", &[("SYSTEM.CNF;1", cnf), ("SLUS_200.62;1", &elf)], None);
    let iso_path = dir.join("spin.iso");
    std::fs::write(&iso_path, &iso).expect("write iso");
    assert_eq!(sweep::reload(&iso_path, 1, Some(4)).expect("iso reload"), 2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn summary_groups_outcomes_and_normalizes_causes_with_signature() {
    let base = Record {
        id: "slus-20062".into(),
        release: "1-00".into(),
        name: "Title A".into(),
        commit: "0123456789ab".into(),
        date: "2026-12-16".into(),
        outcome: Outcome::Running,
        why: String::new(),
        seconds: 10.0,
        first_picture: Some(1.0),
        scenes: 2,
        control: None,
        vouched: None,
        movie: None,
        audio_peak: Some(500),
        last_pc: None,
    };
    let records = [
        base.clone(),
        Record {
            id: "slus-20063".into(),
            name: "Title B".into(),
            first_picture: None,
            scenes: 0,
            audio_peak: Some(0),
            ..base.clone()
        },
        Record {
            id: "slus-20064".into(),
            name: "Title C".into(),
            outcome: Outcome::Fatal,
            why: "ee fault at 0x00101234 in /home/alice/games/c.iso".into(),
            first_picture: None,
            audio_peak: None,
            ..base.clone()
        },
        Record {
            id: "slus-20065".into(),
            name: "Title D".into(),
            outcome: Outcome::Fatal,
            why: "ee fault at 0x0010abcd in /home/bob/games/d.iso".into(),
            first_picture: None,
            audio_peak: None,
            ..base.clone()
        },
        Record {
            id: "slus-20066".into(),
            name: "Title E".into(),
            outcome: Outcome::BootError,
            why: "disc does not contain SYSTEM.CNF".into(),
            first_picture: None,
            audio_peak: None,
            ..base
        },
    ];

    let report = sweep::summarize_records(&records);
    assert_eq!(report.total, 5);
    assert_eq!(report.with_picture, 1);
    assert_eq!(report.stages[0], (Stage::Nothing, 4));
    assert_eq!(report.stages[1], (Stage::Picture, 1));
    assert_eq!(report.audible, 1);
    assert_eq!(report.silent, ["Title B"]);

    // Both Fatal failures collapse into one normalized signature bucket without host paths.
    let ((outcome, sig), names) = &report.causes[0];
    assert_eq!(*outcome, "fatal");
    assert_eq!(names.len(), 2);
    assert!(!sig.contains("alice") && !sig.contains("bob"), "path leaked: {sig}");
    assert_eq!(sig, "ee fault at # in");
}

#[test]
fn interactive_session_dispatches_forge_lab_commands_and_rejects_bad_inputs() {
    let dir = scratch("interactive");
    let elf = make_spin_elf(0x0010_0000);
    let ident = identify::identify_elf_bytes(&elf, Some("spin")).expect("ident");
    let session = Ps2Session::from_elf_and_disc(&elf, None, ident).expect("session");
    let mut interactive = InteractiveSession::new(session, dir.clone()).expect("interactive");

    let out = interactive.execute_line("wait 34; press cross+start 17 17; save cp1").expect("run");
    assert!(matches!(out, DispatchOutcome::Continue(_)));
    assert!(dir.join("states/cp1.state").is_file());
    assert!(dir.join("screen.jpg").is_file());

    let out = interactive.execute_line("wait 34; load cp1; settle 50 34; prove 34").expect("run2");
    assert!(matches!(out, DispatchOutcome::Continue(ref msg) if msg.contains("prove(")));

    // Path traversal and unknown buttons are rejected.
    assert!(interactive.execute_line("save ../escape").is_err());
    assert!(interactive.execute_line("press nonexistent 20 20").is_err());

    let quit = interactive.execute_line("quit").expect("quit");
    assert!(matches!(quit, DispatchOutcome::Quit(_)));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn serve_and_ask_round_trip_over_unix_socket() {
    use std::os::unix::net::UnixListener;

    let dir = scratch("ipc");
    let elf = make_spin_elf(0x0010_0000);
    let ident = identify::identify_elf_bytes(&elf, Some("ipc")).expect("ident");
    let session = Ps2Session::from_elf_and_disc(&elf, None, ident).expect("session");
    let mut interactive = InteractiveSession::new(session, dir.clone()).expect("interactive");

    let socket_path = dir.join("socket");
    let listener = UnixListener::bind(&socket_path).expect("bind unix socket");

    std::thread::scope(|scope| {
        let server_handle = scope.spawn(move || {
            crate::server::serve_listener(&listener, &mut interactive).expect("serve loop");
        });

        let r1 = crate::server::ask(&socket_path, "wait 34; save slot1").expect("ask wait+save");
        assert!(r1.starts_with("ok "), "unexpected reply: {r1}");
        assert!(dir.join("states/slot1.state").is_file());

        let r2 = crate::server::ask(&socket_path, "load slot1; press up 17 17").expect("ask load");
        assert!(r2.starts_with("ok "), "unexpected reply: {r2}");

        assert!(crate::server::ask(&socket_path, "save ../nope").is_err());
        assert!(crate::server::ask(&socket_path, "press bogus 17 17").is_err());

        let r3 = crate::server::ask(&socket_path, "quit").expect("ask quit");
        assert!(r3.starts_with("ok quit"), "unexpected quit reply: {r3}");

        server_handle.join().expect("server thread joined cleanly");
    });

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stamped_commit_has_12_lowercase_hex_chars_with_optional_dirty_suffix() {
    let raw = sweep::COMMIT;
    let hex = raw.strip_suffix("-dirty").unwrap_or(raw);
    assert_eq!(hex.len(), 12, "unexpected PS2EMU_LAB_COMMIT: {raw}");
    assert!(
        hex.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "non-hex commit stamp: {raw}"
    );
}

#[test]
fn disc_session_boots_through_ps2_bios_and_standalone_elf_sideloads() {
    let elf = make_spin_elf(0x0010_0000);
    let cnf = b"BOOT2 = cdrom0:\\SLUS_200.62;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
    let iso = make_iso("BIOS_BOOT", &[("SYSTEM.CNF;1", cnf), ("SLUS_200.62;1", &elf)], None);
    let mut disc = Disc::from_iso_bytes(iso).expect("valid iso");
    let disc_ident = identify::identify_disc(&mut disc).expect("identify disc");

    let disc_session =
        Ps2Session::from_elf_and_disc(&elf, Some(disc), disc_ident).expect("disc session boots");
    assert_eq!(disc_session.machine().pc(), 0x0010_0000);
    assert!(disc_session.machine().now > 0);
    assert_eq!(disc_session.machine().sif.smflg & 0x0007_0000, 0x0007_0000);
    assert_eq!(disc_session.machine().ee.cop0.status, 0x7003_0C01);
    assert_ne!(disc_session.machine().cdvd.disc_type, 0);
    assert!(disc_session.machine().sio2.pads[0].connected);

    let elf_ident = identify::identify_elf_bytes(&elf, Some("spin")).expect("identify elf");
    let elf_session =
        Ps2Session::from_elf_and_disc(&elf, None, elf_ident).expect("standalone elf sideloads");
    assert_eq!(elf_session.machine().pc(), 0x0010_0000);
    assert_eq!(elf_session.machine().now, 0);
    assert_eq!(elf_session.machine().sif.smflg, 0);
    assert_ne!(elf_session.machine().ee.cop0.status, 0x7003_0C01);
    assert!(elf_session.machine().sio2.pads[0].connected);
}

#[test]
fn session_readout_uses_pcrtc_dispfb1_and_display1_pixels() {
    use ps2_gs::Privileged;
    use ps2_gs::vram::{Psm, write_pixel_raw};

    let elf = make_spin_elf(0x0010_0000);
    let ident = identify::identify_elf_bytes(&elf, Some("pcrtc")).expect("identify elf");
    let mut session = Ps2Session::from_elf_and_disc(&elf, None, ident).expect("session");

    // Populate a non-black pixel in VRAM page 70 (stride 2 blocks = 128 px).
    write_pixel_raw(&mut session.machine_mut().gs.vram, 70 * 32, 2, Psm::Ct32, 15, 12, 0x8056_3412);

    // Program PCRTC circuit 1: PMODE.EN1=1, DISPFB1 FBP=70 FBW=2 PSM=Ct32,
    // DISPLAY1 MAGH=3 DW=511 DH=127 -> 128x128.
    let dispfb1 = 70u64 | (2u64 << 9);
    let display1 = (3u64 << 23) | (511u64 << 32) | (127u64 << 44);
    session.machine_mut().gs.set_privileged_reg(Privileged::Pmode, 0x1);
    session.machine_mut().gs.set_privileged_reg(Privileged::Dispfb1, dispfb1);
    session.machine_mut().gs.set_privileged_reg(Privileged::Display1, display1);

    let (w, h, rgba) = session.readout();
    assert_eq!((w, h), (128, 128));
    assert_eq!(rgba.len(), 128 * 128 * 4);
    let hit = (12 * 128 + 15) * 4;
    assert_eq!(&rgba[hit..hit + 4], &[0x12, 0x34, 0x56, 0xFF]);
    assert_eq!(&rgba[0..4], &[0x00, 0x00, 0x00, 0xFF]);
    assert!(session.print().is_some());
}

#[test]
fn timeout_recovery_preserves_partial_progress_stage_picture_and_packs_cleanly() {
    let dir = scratch("timeout-partial");
    let db_dir = dir.join("db");
    let lab_dir = dir.join("lab");
    let run_dir = lab_dir.join("slus-20062-1-00");
    std::fs::create_dir_all(&run_dir).expect("create run dir");

    let titles = [Title {
        id: "slus-20062".into(),
        name: "Heavy Render Title".into(),
        aliases: Vec::new(),
        publisher: String::new(),
        pictures: true,
        known: Vec::new(),
    }];
    write_compat_db(&db_dir, &titles);

    let commit = "0123456789ab";
    let fallback = Record {
        id: "slus-20062".into(),
        release: "1-00".into(),
        name: "Heavy Render Title".into(),
        commit: commit.into(),
        date: "2026-12-27".into(),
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
    };

    // Simulate incremental child progress saved before the parent hit the wall-clock limit.
    let checkpoint = Record {
        seconds: 14.5,
        first_picture: Some(2.0),
        scenes: 3,
        audio_peak: Some(4200),
        last_pc: Some("ee=0x00123456 iop=0x00010200".into()),
        ..fallback.clone()
    };
    checkpoint.write(&run_dir).expect("write checkpoint");

    // Simulate 3 scene JPEGs captured before timeout plus a leftover temp file.
    let rgba: Vec<u8> = (0..64 * 48).flat_map(|i| [(i % 256) as u8, 128, 64, 0xFF]).collect();
    let jpg = session::encode_jpeg_rgba(64, 48, &rgba, JPEG_QUALITY).expect("encode jpeg");
    for n in 0..3 {
        std::fs::write(run_dir.join(format!("scene{n:02}.jpg")), &jpg).expect("write scene jpg");
    }
    std::fs::write(run_dir.join("sweep.json.tmp"), b"truncated").expect("write stray tmp");

    let recovered =
        sweep::finalize_subprocess_record(&run_dir, Ended::TimedOut, &fallback).expect("finalize");
    assert_eq!(recovered.outcome, Outcome::Hung);
    assert_eq!(recovered.stage(), Stage::Picture);
    assert_eq!(recovered.seconds, 14.5);
    assert_eq!(recovered.first_picture, Some(2.0));
    assert_eq!(recovered.scenes, 3);
    assert_eq!(recovered.audio_peak, Some(4200));
    assert_eq!(recovered.last_pc.as_deref(), Some("ee=0x00123456 iop=0x00010200"));
    assert!(
        recovered.why.contains("14.5s") && recovered.why.contains("ee=0x00123456"),
        "unexpected timeout reason: {}",
        recovered.why
    );
    assert!(!run_dir.join("sweep.json.tmp").exists(), "temp file must be removed");

    // Reload from disk to prove atomic persistence and verify Run / summary / pack compatibility.
    let on_disk = Record::read(&run_dir).expect("read finalized sweep.json");
    assert_eq!(on_disk.outcome, Outcome::Hung);
    assert_eq!(on_disk.stage(), Stage::Picture);
    let run = on_disk.to_run();
    assert_eq!(run.stage, Stage::Picture);
    assert_eq!(run.outcome, Outcome::Hung);
    assert_eq!(run.seconds, 14.5);
    assert_eq!(run.first_picture, Some(2.0));
    assert_eq!(run.scenes, 3);

    let summary = sweep::summarize_records(&[on_disk]);
    assert_eq!(summary.stages[1], (Stage::Picture, 1));
    assert_eq!(summary.with_picture, 1);

    let pack_out = dir.join("packed");
    let batch = sweep::pack_with_commit(&pack_out, &db_dir, &lab_dir, commit).expect("pack");
    assert_eq!(batch.runs.len(), 1);
    assert_eq!(batch.runs[0].stage, Stage::Picture);
    assert_eq!(batch.runs[0].outcome, Outcome::Hung);
    assert_eq!(batch.runs[0].pictures as usize, SHOWN);

    std::fs::copy(
        pack_out.join(format!("{}.json", batch.id)),
        db_dir.join("results").join(format!("{}.json", batch.id)),
    )
    .expect("copy batch json");
    let loaded = data::load(&db_dir).expect("forge-lab validates packed timed-out batch");
    assert_eq!(loaded.batches.len(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_one_persists_last_pc_and_leaves_no_temp_files() {
    let dir = scratch("checkpoint");
    let elf = make_spin_elf(0x0010_0000);
    let elf_path = dir.join("spin.elf");
    std::fs::write(&elf_path, &elf).expect("write elf");

    let run_dir = dir.join("run");
    let rec = sweep::run_one_with_commit(&elf_path, 1, &run_dir, "0123456789ab").expect("run_one");
    assert_eq!(rec.outcome, Outcome::Running);
    assert!(rec.seconds >= 0.9, "unexpected seconds: {}", rec.seconds);
    assert!(rec.audio_peak.is_some());
    assert!(
        rec.last_pc.as_deref().is_some_and(|s| s.starts_with("ee=0x") && s.contains(" iop=0x")),
        "missing last_pc: {:?}",
        rec.last_pc
    );
    assert!(!run_dir.join("sweep.json.tmp").exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sweep_inspection_cadence_covers_both_odd_and_even_frames() {
    for total_frames in [60u32, 1500, 1800] {
        let sampled: Vec<u32> =
            (1..=total_frames).filter(|&f| sweep::should_inspect_frame(f, total_frames)).collect();
        let odd_count = sampled.iter().filter(|&&f| f % 2 == 1).count();
        let even_count = sampled.iter().filter(|&&f| f % 2 == 0).count();
        assert!(odd_count > 0, "cadence never sampled odd frames for total={total_frames}");
        assert!(even_count > 0, "cadence never sampled even frames for total={total_frames}");
        assert_eq!(sampled.last().copied(), Some(total_frames));
    }
}
