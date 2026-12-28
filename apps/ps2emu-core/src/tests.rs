//! Integration tests for `apps/ps2emu-core` (`forge-c` v0.2 export).
//!
//! Verifies `emuforge_hello`, `emuforge_identify` parity with `ps2-core`,
//! `Pace::Own` live core semantics, `emuforge_card_data` 8 MB memory card
//! persistence across savestate load, and clean unload/reload in one process.

use std::ffi::{CStr, CString, c_void};
use std::mem::size_of;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use forge_app::session::Session;
use forge_app::standalone::{Input, PLAYERS, Pace, Waker};
use forge_c::ffi::{INTERFACE, Options, ScreenHostC};
use forge_c::host::Found;
use forge_disc::DVD_SECTOR;
use ps2_core::elf::{
    EHDR_SIZE, ELF_MAGIC, ELFCLASS32, ELFDATA2LSB, EM_MIPS, ET_EXEC, EV_CURRENT, PHDR_SIZE, PT_LOAD,
};
use ps2_core::identify::identify_path;
use ps2_sio2::memcard::CARD_BYTE_SIZE;
use serde_json::Value;

use super::*;

fn build_nop_loop_elf() -> Vec<u8> {
    // Entry at 0x0010_0000: `j 0x0010_0000; nop`.
    let code: [u8; 8] = [0x00, 0x00, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00];
    let entry: u32 = 0x0010_0000;
    let phoff = EHDR_SIZE as u32;
    let mut out = vec![0u8; EHDR_SIZE + PHDR_SIZE];
    out[0..4].copy_from_slice(&ELF_MAGIC);
    out[4] = ELFCLASS32;
    out[5] = ELFDATA2LSB;
    out[6] = EV_CURRENT;
    out[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    out[18..20].copy_from_slice(&EM_MIPS.to_le_bytes());
    out[20..24].copy_from_slice(&u32::from(EV_CURRENT).to_le_bytes());
    out[24..28].copy_from_slice(&entry.to_le_bytes());
    out[28..32].copy_from_slice(&phoff.to_le_bytes());
    out[40..42].copy_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
    out[42..44].copy_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
    out[44..46].copy_from_slice(&1u16.to_le_bytes());
    let data_off = out.len() as u32;
    out.extend_from_slice(&code);
    let b = EHDR_SIZE;
    out[b..b + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
    out[b + 4..b + 8].copy_from_slice(&data_off.to_le_bytes());
    out[b + 8..b + 12].copy_from_slice(&entry.to_le_bytes());
    out[b + 12..b + 16].copy_from_slice(&entry.to_le_bytes());
    out[b + 16..b + 20].copy_from_slice(&(code.len() as u32).to_le_bytes());
    out[b + 20..b + 24].copy_from_slice(&(code.len() as u32).to_le_bytes());
    out[b + 24..b + 28].copy_from_slice(&5u32.to_le_bytes());
    out[b + 28..b + 32].copy_from_slice(&4u32.to_le_bytes());
    out
}

fn build_single_file_iso(volume_id: &str, filename: &str, payload: &[u8]) -> Vec<u8> {
    let root_lba: u32 = 18;
    let file_lba: u32 = 19;
    let file_sectors = payload.len().div_ceil(DVD_SECTOR).max(1) as u32;
    let total_sectors = file_lba + file_sectors;
    let mut image = vec![0u8; total_sectors as usize * DVD_SECTOR];

    let pvd = &mut image[16 * DVD_SECTOR..17 * DVD_SECTOR];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    pvd[40..72].fill(b' ');
    let vol = volume_id.as_bytes();
    let copy_len = vol.len().min(32);
    pvd[40..40 + copy_len].copy_from_slice(&vol[..copy_len]);
    pvd[80..84].copy_from_slice(&total_sectors.to_le_bytes());
    pvd[84..88].copy_from_slice(&total_sectors.to_be_bytes());
    pvd[128..130].copy_from_slice(&(DVD_SECTOR as u16).to_le_bytes());
    pvd[130..132].copy_from_slice(&(DVD_SECTOR as u16).to_be_bytes());
    pvd[156] = 34;
    pvd[158..162].copy_from_slice(&root_lba.to_le_bytes());
    pvd[162..166].copy_from_slice(&root_lba.to_be_bytes());
    pvd[166..170].copy_from_slice(&(DVD_SECTOR as u32).to_le_bytes());
    pvd[170..174].copy_from_slice(&(DVD_SECTOR as u32).to_be_bytes());
    pvd[181] = 0x02;
    pvd[188] = 1;
    pvd[189] = 0x00;

    let term = &mut image[17 * DVD_SECTOR..18 * DVD_SECTOR];
    term[0] = 255;
    term[1..6].copy_from_slice(b"CD001");
    term[6] = 1;

    let mut dir = Vec::new();
    let push = |buf: &mut Vec<u8>, name: &[u8], lba: u32, len: u32, is_dir: bool| {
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
    };
    push(&mut dir, &[0x00], root_lba, DVD_SECTOR as u32, true);
    push(&mut dir, &[0x01], root_lba, DVD_SECTOR as u32, true);
    push(&mut dir, filename.as_bytes(), file_lba, payload.len() as u32, false);
    image[18 * DVD_SECTOR..18 * DVD_SECTOR + dir.len()].copy_from_slice(&dir);
    image[19 * DVD_SECTOR..19 * DVD_SECTOR + payload.len()].copy_from_slice(payload);
    image
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ps2emu-core-c-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

unsafe extern "C" fn test_waker(ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: `ctx` points to a live `AtomicUsize` for the duration of the session.
        let count = unsafe { &*(ctx.cast::<AtomicUsize>()) };
        count.fetch_add(1, Ordering::AcqRel);
    }
}

unsafe extern "C" fn test_map_pixels(
    ctx: *mut c_void,
    width: u32,
    height: u32,
    out_len: *mut usize,
) -> *mut u8 {
    // SAFETY: `ctx` points to a live `Vec<u8>` owned by the test caller.
    let buf = unsafe { &mut *(ctx.cast::<Vec<u8>>()) };
    let needed = width as usize * height as usize * 4;
    buf.resize(needed, 0);
    // SAFETY: `out_len` is writable per `emuforge.h`.
    unsafe {
        if let Some(len) = out_len.as_mut() {
            *len = buf.len();
        }
    }
    buf.as_mut_ptr()
}

#[test]
fn emuforge_hello_and_assets_expose_ps2_metadata() {
    assert_eq!(emuforge_interface(), INTERFACE);

    let hello_ptr = emuforge_hello();
    assert!(!hello_ptr.is_null());
    // SAFETY: `emuforge_hello` returns a lent NUL-terminated UTF-8 JSON string.
    let hello_str = unsafe { CStr::from_ptr(hello_ptr) }.to_str().expect("valid UTF-8");
    let hello: Value = serde_json::from_str(hello_str).expect("valid hello JSON");

    assert_eq!(hello["abi"], INTERFACE);
    assert_eq!(hello["emulator"]["name"], "ps2emu");
    assert_eq!(hello["emulator"]["system_id"], "ps2");
    assert_eq!(hello["emulator"]["system_name"], "PlayStation 2");
    assert_eq!(hello["emulator"]["license"], "MPL-2.0");
    assert_eq!(hello["emulator"]["repository"], "emuforge/ps2emu");
    assert_eq!(hello["emulator"]["opens"], "paths");
    assert_eq!(hello["emulator"]["own_screen"], false);
    assert_eq!(hello["buttons_schema"].as_array().expect("buttons array").len(), 16);
    assert_eq!(hello["settings_schema"].as_array().expect("settings array").len(), 11);
    assert_eq!(hello["assets"]["controller_svg"], true);
    assert_eq!(hello["assets"]["controller_layout"], true);
    assert_eq!(hello["assets"]["icon_png"], true);
    assert_eq!(hello["assets"]["identify"], true);

    assert!(!emuforge_controller_svg().is_null());
    assert!(!emuforge_controller_layout().is_null());
    let mut icon_len = 0usize;
    // SAFETY: `icon_len` is a valid writable `usize`.
    let icon_ptr = unsafe { emuforge_icon_png(&raw mut icon_len) };
    assert!(!icon_ptr.is_null());
    assert!(icon_len > 8);
}

#[test]
fn emuforge_identify_matches_ps2_core_for_retail_disc_elf_and_ps1_rejection() {
    let dir = temp_dir("identify");
    let found = Found::from_table(forge_c::table!()).expect("build host Found table");

    // 1. Retail NTSC disc.
    let cnf = b"BOOT2 = cdrom0:\\SLUS_200.62;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n";
    let iso_path = dir.join("retail.iso");
    std::fs::write(&iso_path, build_single_file_iso("PS2_TEST_VOL", "SYSTEM.CNF;1", cnf))
        .expect("write retail iso");
    let core_id = identify_path(&iso_path).expect("ps2-core identifies retail iso");
    let c_id = found.identify(&iso_path).expect("emuforge_identify identifies retail iso");
    assert_eq!(c_id.id, core_id.id);
    assert_eq!(c_id.id, "slus-20062");
    assert_eq!(c_id.serial, core_id.serial);
    assert_eq!(c_id.serial.as_deref(), Some("SLUS-20062"));
    assert_eq!(c_id.region, core_id.region);
    assert_eq!(c_id.version, core_id.version);
    assert_eq!(c_id.label, core_id.label);

    // 2. Standalone ELF.
    let elf_path = dir.join("demo.elf");
    std::fs::write(&elf_path, build_nop_loop_elf()).expect("write elf");
    let core_elf = identify_path(&elf_path).expect("ps2-core identifies elf");
    let c_elf = found.identify(&elf_path).expect("emuforge_identify identifies elf");
    assert_eq!(c_elf.id, core_elf.id);
    assert_eq!(c_elf.id.len(), 40);
    assert_eq!(c_elf.serial, None);

    // 3. PS1 disc rejected.
    let ps1_path = dir.join("ps1.iso");
    std::fs::write(
        &ps1_path,
        build_single_file_iso("PS1_DISC", "SYSTEM.CNF;1", b"BOOT = cdrom:\\SLUS_001.23;1\r\n"),
    )
    .expect("write ps1 iso");
    let err = found.identify(&ps1_path).unwrap_err();
    assert!(
        err.contains("PlayStation 1") || err.contains("BOOT2"),
        "expected PS1 rejection, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pace_own_memcard_persistence_across_savestate_and_unload_reload_in_one_process() {
    let dir = temp_dir("pace-card-reload");
    let data_dir = dir.join("data");
    let elf_path = dir.join("loop.elf");
    std::fs::write(&elf_path, build_nop_loop_elf()).expect("write test elf");

    // Pre-populate port 1 8 MB memory card with a recognizable marker.
    let cards_dir = data_dir.join("cards");
    std::fs::create_dir_all(&cards_dir).expect("create cards dir");
    let mut initial_card = vec![0xFFu8; CARD_BYTE_SIZE];
    initial_card[0..16].copy_from_slice(b"PS2MC_PERSIST_01");
    initial_card[0x1000] = 0xA5;
    std::fs::write(cards_dir.join("port1.sav"), &initial_card).expect("write port1.sav");

    let c_game = CString::new(elf_path.to_string_lossy().as_bytes()).expect("c_game");
    let c_data = CString::new(data_dir.to_string_lossy().as_bytes()).expect("c_data");

    // First session via raw C ABI: verify Pace::Own, waker, present, card persistence across load.
    let wakes = AtomicUsize::new(0);
    let mut opts = Options::new(c_game.as_ptr(), c_data.as_ptr(), ptr::null());
    opts.waker = Some(test_waker);
    opts.waker_ctx = (&raw const wakes).cast_mut().cast();

    let mut err_ptr: *mut std::ffi::c_char = ptr::null_mut();
    // SAFETY: `opts` and `err_ptr` follow `emuforge.h`.
    let session = unsafe { emuforge_open(&raw const opts, &raw mut err_ptr) };
    assert!(!session.is_null(), "emuforge_open must succeed");
    assert!(err_ptr.is_null());

    // SAFETY: `session` is open and valid.
    assert_eq!(unsafe { emuforge_pace(session) }, 1, "PS2 must report Pace::Own (1)");

    // Verify emuforge_session_info reports Pace::Own, 4 axes, 12 analog buttons,
    // and 5 memory regions.
    // SAFETY: `session` is open and valid.
    let info_ptr = unsafe { emuforge_session_info(session) };
    assert!(!info_ptr.is_null());
    // SAFETY: `info_ptr` is a NUL-terminated UTF-8 JSON string owned by the caller.
    let info_json: Value =
        serde_json::from_str(unsafe { CStr::from_ptr(info_ptr) }.to_str().expect("valid UTF-8"))
            .expect("valid session_info JSON");
    // SAFETY: `info_ptr` was allocated by `emuforge_session_info`.
    unsafe { emuforge_free(info_ptr) };
    assert_eq!(info_json["pace"], "own");
    assert_eq!(info_json["axes"].as_array().expect("axes").len(), 4);
    assert_eq!(info_json["analog"].as_array().expect("analog").len(), 12);
    assert_eq!(info_json["memory"].as_array().expect("memory").len(), 5);
    assert_eq!(info_json["sound_rate"], 48_000.0);

    // Wait for worker thread to produce its first frame and wake the callback.
    let deadline = Instant::now() + Duration::from_secs(15);
    while wakes.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(wakes.load(Ordering::Acquire) >= 1, "Pace::Own worker must invoke waker");

    // Pause cleanly at frame boundary and verify emuforge_present returns 1 then 0.
    // SAFETY: `session` is open and valid.
    unsafe { emuforge_set_running(session, 0) };
    let mut pixels: Vec<u8> = Vec::new();
    let host = ScreenHostC {
        size: size_of::<ScreenHostC>() as u32,
        ctx: (&raw mut pixels).cast(),
        map_pixels: Some(test_map_pixels),
        viewport: None,
        sharing: None,
        share_buffers: None,
        show_shared: None,
        accepts_dmabuf: None,
        show_dmabuf: None,
        accepts_dmabuf_ring: None,
        show_dmabuf_async: None,
        wait_dmabuf: None,
        accepts_iosurface: None,
        show_iosurface: None,
        accepts_iosurface_ring: None,
        show_iosurface_async: None,
        wait_iosurface: None,
        accepts_hardware: None,
        show_hardware: None,
    };
    // SAFETY: `session` and `host` are valid.
    assert_eq!(unsafe { emuforge_present(session, &raw const host) }, 1);
    assert_eq!(pixels.len(), 640 * 448 * 4);
    // SAFETY: `session` and `host` are valid.
    assert_eq!(unsafe { emuforge_present(session, &raw const host) }, 0);

    // Check emuforge_card_data before savestate save/load.
    let mut card_len = 0usize;
    // SAFETY: `session` and `card_len` are valid.
    let card_ptr = unsafe { emuforge_card_data(session, 0, &raw mut card_len) };
    assert!(!card_ptr.is_null());
    assert_eq!(card_len, CARD_BYTE_SIZE);
    // SAFETY: `card_ptr` points to `card_len` lent bytes while `session` is open.
    let card_slice = unsafe { std::slice::from_raw_parts(card_ptr, card_len) };
    assert_eq!(&card_slice[0..16], b"PS2MC_PERSIST_01");
    assert_eq!(card_slice[0x1000], 0xA5);

    // Port 2 card is disabled by default.
    let mut card2_len = 0usize;
    // SAFETY: `session` and `card2_len` are valid.
    let card2_ptr = unsafe { emuforge_card_data(session, 1, &raw mut card2_len) };
    assert!(card2_ptr.is_null());
    assert_eq!(card2_len, 0);

    // Save state, reload state, and confirm memory card data is preserved intact.
    let mut state_len = 0usize;
    // SAFETY: `session` and `state_len` are valid.
    let state_ptr = unsafe { emuforge_save(session, &raw mut state_len) };
    assert!(!state_ptr.is_null());
    assert!(state_len > 0);
    // SAFETY: `session`, `state_ptr`, and `state_len` are valid.
    assert_eq!(unsafe { emuforge_load(session, state_ptr, state_len) }, 0);
    // SAFETY: `state_ptr` was allocated by `emuforge_save` with `state_len`.
    unsafe { emuforge_free_bytes(state_ptr, state_len) };

    let mut card_len_after = 0usize;
    // SAFETY: `session` and `card_len_after` are valid.
    let card_ptr_after = unsafe { emuforge_card_data(session, 0, &raw mut card_len_after) };
    assert!(!card_ptr_after.is_null());
    assert_eq!(card_len_after, CARD_BYTE_SIZE);
    // SAFETY: `card_ptr_after` points to `card_len_after` lent bytes.
    let card_after = unsafe { std::slice::from_raw_parts(card_ptr_after, card_len_after) };
    assert_eq!(&card_after[0..16], b"PS2MC_PERSIST_01");
    assert_eq!(card_after[0x1000], 0xA5);

    // Unload session 1 cleanly.
    // SAFETY: `session` is valid and closed once.
    unsafe { emuforge_close(session) };

    // Reload session 2 in the same process via `forge_c::host::Found` + `Session::open`.
    let found = Found::from_table(forge_c::table!()).expect("host Found from table");
    let core = found.core().expect("dynamic Core from table");
    let input = [Input::default(); PLAYERS];
    {
        let mut session2 = Session::open(core, &elf_path, &data_dir, false, &[], Waker::none())
            .expect("reload session 2 in same process");
        assert_eq!(session2.pace(), Pace::Own);
        session2.step(&input).expect("non-blocking step on reloaded session");
        let port1 = session2.console_ref().card(0).expect("port 1 card persisted across reload");
        assert_eq!(port1.len(), CARD_BYTE_SIZE);
        assert_eq!(&port1[0..16], b"PS2MC_PERSIST_01");
        assert_eq!(port1[0x1000], 0xA5);
        session2.console().turn_off();
    }

    // Verify port1.sav on disk remained intact after unload/reload.
    let persisted = std::fs::read(cards_dir.join("port1.sav")).expect("read persisted port1.sav");
    assert_eq!(persisted.len(), CARD_BYTE_SIZE);
    assert_eq!(&persisted[0..16], b"PS2MC_PERSIST_01");
    assert_eq!(persisted[0x1000], 0xA5);

    let _ = std::fs::remove_dir_all(&dir);
}
