//! PlayStation 2 standalone app and `forge-app` live core (`Pace::Own`) adapter.
//!
//! Exposes [`EMULATOR`], [`CORE`], [`ASSETS`], [`DESKTOP`], [`load_path`], and
//! [`identify_for_c`] so both the standalone binary (`src/main.rs`), the
//! `forge-c` shared library (`apps/ps2emu-core`), and multi-core front ends
//! share one implementation.
#![cfg_attr(not(target_os = "android"), forbid(unsafe_code))]
#![deny(unsafe_code)]

#[cfg(unix)]
use std::collections::VecDeque;
use std::io::Read;
#[cfg(unix)]
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use forge_app::desktop;
use forge_app::screen::Screen;
#[cfg(unix)]
use forge_app::screen::{
    DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR, DmabufPicture, SharedBuffer, SharedPicture,
};
use forge_app::standalone::{
    Axis, Button, Console, Core, Emulator, Input, Memory, Opens, PLAYERS, Pace, Setting, SoundFeed,
    Start, Values, Waker,
};
use forge_disc::Disc;
use ps2_bios::system_cnf::VideoMode;
use ps2_core::identify::{
    MediaKind, TitleIdentity, identify_elf_bytes, identify_path, read_disc_file,
};
use ps2_core::{CpuMode, Machine, PowerOn, VideoStandard};
use ps2_gs::{GsDeinterlaceMode, GsRenderConfig, GsTextureFilter};
use ps2_gs_vk::VulkanGsBackend;
use ps2_sio2::memcard::{CARD_BYTE_SIZE, MemcardState, Superblock};
use ps2_sio2::pad::{Pad, PadInput, buttons as pad_buttons};
use ps2_types::clock::EE_HZ;

/// Embedded brand-free PlayStation 2 controller diagram SVG.
const CONTROLLER_SVG: &str = include_str!("../../../assets/controller/ps2emu-controller.svg");
/// Embedded controller hotspot and stick layout TOML.
const CONTROLLER_LAYOUT: &str = include_str!("../../../assets/controller/ps2emu-layout.toml");
/// Embedded emulator icon PNG bytes.
const ICON_PNG: &[u8] = include_bytes!("../../../packaging/linux/ps2emu.png");
/// Embedded Linux Freedesktop `.desktop` entry.
const DESKTOP_ENTRY: &str = include_str!("../../../packaging/linux/ps2emu.desktop");

/// Setting index: graphics renderer (`Automatic`, `Vulkan`, `Software`).
pub const SETTING_GPU: usize = 0;
/// Setting index: internal render resolution (`1x`, `2x`, `3x`, `4x`, `6x`, `8x`).
pub const SETTING_RENDER_SCALE: usize = 1;
/// Setting index: FXAA post-process anti-aliasing (`Off`, `On`).
pub const SETTING_FXAA: usize = 2;
/// Setting index: anisotropic texture filtering (`Off`, `2x`, `4x`, `8x`, `16x`).
pub const SETTING_ANISOTROPY: usize = 3;
/// Setting index: texture filtering override (`Native`, `Bilinear`, `Nearest`).
pub const SETTING_TEXTURE_FILTER: usize = 4;
/// Setting index: interlaced deinterlacing mode (`Bob`, `Blend`, `Weave`).
pub const SETTING_DEINTERLACE: usize = 5;
/// Setting index: console region (`Auto`, `NTSC-U/C`, `NTSC-J`, `PAL`).
pub const SETTING_REGION: usize = 6;
/// Setting index: optical disc speed (`Console`, `Fast`).
pub const SETTING_DISC_SPEED: usize = 7;
/// Setting index: CPU execution engine (`Automatic`, `JIT`, `Interpreter`).
pub const SETTING_CPU: usize = 8;
/// Setting index: port 1 8 MB memory card presence.
pub const SETTING_PORT1_CARD: usize = 9;
/// Setting index: port 2 8 MB memory card presence.
pub const SETTING_PORT2_CARD: usize = 10;

/// Maximum pre-allocated RGBA8888 display buffer size (1024 x 512 x 4 = 2 MiB).
const MAX_FRAME_WIDTH: u16 = 1024;
const MAX_FRAME_HEIGHT: u16 = 512;
const MAX_FRAME_BYTES: usize = MAX_FRAME_WIDTH as usize * MAX_FRAME_HEIGHT as usize * 4;
/// Maximum overrun debt carried across frames (`frame_duration / 4`, ~4.17 ms
/// at 59.94 Hz) when falling back to wall-clock pacing (headless / no audio).
const MAX_PACE_DEBT_DIVISOR: u32 = 4;
/// Minimum target cushion in console stereo frames when pacing against `SoundFeed`.
/// Android AAudio benefits from a ~75 ms cushion (3600 frames) to absorb Mali GPU
/// and SurfaceFlinger scheduling jitter without silence cliffs.
#[cfg(target_os = "android")]
const AUDIO_PACE_MIN_TARGET: usize = 3600;
/// Minimum target cushion in console stereo frames when pacing against `SoundFeed`
/// (~2.5 NTSC frames = 41.7 ms at 48 kHz, well above forge-app's 512-frame period).
#[cfg(not(target_os = "android"))]
const AUDIO_PACE_MIN_TARGET: usize = 2000;
/// If `SoundFeed::on_drained` has not fired within this window, treat the audio sink
/// as stalled or headless and fall back to wall-clock pacing automatically.
const AUDIO_DRAIN_STALE_TIMEOUT: Duration = Duration::from_millis(250);
/// Quiet frames after the last SIO2 memory card write before publishing a debounced
/// snapshot (~0.5 s at 60 Hz), avoiding per-frame 8.25 MiB copies during save bursts.
const CARD_SYNC_QUIET_FRAMES: u32 = 30;
/// Maximum frames a dirty memory card waits before publishing during continuous writes.
const CARD_SYNC_MAX_AGE_FRAMES: u32 = 180;
/// Default display width in pixels before the first GS frame readout.
const DEFAULT_WIDTH: u16 = 640;
/// Default NTSC display height in pixels.
const DEFAULT_HEIGHT_NTSC: u16 = 448;
/// Default PAL display height in pixels.
const DEFAULT_HEIGHT_PAL: u16 = 512;
/// Maximum standalone `.elf` file size accepted by [`load_path`] (64 MiB).
const MAX_ELF_BYTES: usize = 64 << 20;

/// DualShock 2 buttons in bit-index order (16 buttons).
pub static BUTTONS: [Button; 16] = [
    Button { name: "up", pad: "up" },
    Button { name: "down", pad: "down" },
    Button { name: "left", pad: "left" },
    Button { name: "right", pad: "right" },
    Button { name: "cross", pad: "south" },
    Button { name: "circle", pad: "east" },
    Button { name: "square", pad: "west" },
    Button { name: "triangle", pad: "north" },
    Button { name: "l1", pad: "l1" },
    Button { name: "r1", pad: "r1" },
    Button { name: "l2", pad: "l2" },
    Button { name: "r2", pad: "r2" },
    Button { name: "l3", pad: "l3" },
    Button { name: "r3", pad: "r3" },
    Button { name: "select", pad: "select" },
    Button { name: "start", pad: "start" },
];

/// DualShock 2 analog stick axes (4 axes).
pub static AXES: [Axis; 4] = [
    Axis { names: ["left_stick_left", "left_stick_right"], pad: "left_x", keys: i16::MAX },
    Axis { names: ["left_stick_down", "left_stick_up"], pad: "left_y", keys: i16::MAX },
    Axis { names: ["right_stick_left", "right_stick_right"], pad: "right_x", keys: i16::MAX },
    Axis { names: ["right_stick_down", "right_stick_up"], pad: "right_y", keys: i16::MAX },
];

/// Indices into [`BUTTONS`] for the 12 DualShock 2 pressure-sensitive buttons in
/// ps2tek order (Right, Left, Up, Down, Triangle, Circle, Cross, Square, L1, R1, L2, R2).
pub static ANALOG: [usize; 12] = [3, 2, 0, 1, 7, 5, 4, 6, 8, 9, 10, 11];

/// Flat core settings list ordered most-used to least-used (Commandment 5).
pub static SETTINGS: [Setting; 11] = [
    Setting {
        name: "gpu",
        label: "Renderer",
        values: Values::Choice(&["Automatic", "Vulkan", "Software"]),
        default: 0,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "render_scale",
        label: "Internal resolution",
        values: Values::Choice(&["1x", "2x", "3x", "4x", "6x", "8x"]),
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "fxaa",
        label: "FXAA anti-aliasing",
        values: Values::Toggle,
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "anisotropy",
        label: "Anisotropic filtering",
        values: Values::Choice(&["Off", "2x", "4x", "8x", "16x"]),
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "texture_filter",
        label: "Texture filtering",
        values: Values::Choice(&["Native", "Bilinear", "Nearest"]),
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "deinterlace",
        label: "Deinterlacing",
        values: Values::Choice(&["Bob", "Blend", "Weave"]),
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: true,
    },
    Setting {
        name: "region",
        label: "Region",
        values: Values::Choice(&["Auto", "NTSC-U/C", "NTSC-J", "PAL"]),
        default: 0,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "disc_speed",
        label: "Disc speed",
        values: Values::Choice(&["Console", "Fast"]),
        default: 0,
        at_reset: false,
        on_controls: false,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "cpu",
        label: "CPU",
        values: Values::Choice(&["Automatic", "JIT", "Interpreter"]),
        default: 0,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "port1_card",
        label: "Memory card 1",
        values: Values::Toggle,
        default: 1,
        at_reset: true,
        on_controls: true,
        excludes: "",
        per_game: false,
    },
    Setting {
        name: "port2_card",
        label: "Memory card 2",
        values: Values::Toggle,
        default: 0,
        at_reset: true,
        on_controls: true,
        excludes: "",
        per_game: false,
    },
];

/// PlayStation 2 memory regions exposed to tools and scripts.
pub static MEMORY: [Memory; 5] = [
    Memory { name: "ee_ram", size: 32 << 20, about: "Emotion Engine main RAM (32 MiB)" },
    Memory { name: "scratchpad", size: 16 << 10, about: "Emotion Engine scratchpad RAM (16 KiB)" },
    Memory {
        name: "iop_ram",
        size: ps2_core::IOP_RAM_LEN as u64,
        about: "I/O Processor main RAM (2 MiB)",
    },
    Memory {
        name: "vram",
        size: ps2_gs::VRAM_LEN as u64,
        about: "Graphics Synthesizer local VRAM (4 MiB)",
    },
    Memory { name: "spu2_ram", size: ps2_spu2::RAM_LEN as u64, about: "SPU2 sound RAM (2 MiB)" },
];

/// Emulator descriptor for `forge-app`.
pub static EMULATOR: Emulator = Emulator {
    name: "ps2emu",
    version: env!("CARGO_PKG_VERSION"),
    commit: option_env!("EMUFORGE_BUILD_COMMIT"),
    files: &["iso", "cue", "chd", "elf"],
    buttons: &BUTTONS,
    own_screen: false,
    settings: &SETTINGS,
    help: "PlayStation 2 emulator (.iso, .cue, .chd, .elf). Built-in BIOS; no ROM needed.\n",
    load: load_bytes,
};

/// Core descriptor combining [`EMULATOR`] with path-based disc/ELF loading.
pub static CORE: Core = Core { emulator: &EMULATOR, opens: Opens::Paths(load_path) };

/// Desktop integration metadata (app id, icon PNG, `.desktop` entry).
pub static DESKTOP: desktop::App =
    desktop::App { id: "ps2emu", icon: Some(ICON_PNG), entry: Some(DESKTOP_ENTRY) };

/// Integrator assets and canonical identifier exported through `forge-c` v0.2.
pub static ASSETS: forge_c::Assets = forge_c::Assets {
    system_id: "ps2",
    system_name: "PlayStation 2",
    controller_svg: Some(CONTROLLER_SVG),
    controller_layout: Some(CONTROLLER_LAYOUT),
    icon_png: Some(ICON_PNG),
    license: "MPL-2.0",
    repository: "emuforge/ps2emu",
    identify: Some(identify_for_c),
};

/// Canonical game identification callback for `forge-c`'s `emuforge_identify`.
///
/// # Errors
/// Returns an error if `path` cannot be identified as a valid PlayStation 2
/// disc image or standalone `.elf`.
pub fn identify_for_c(path: &Path) -> Result<forge_c::Identity, String> {
    let id = identify_path(path)?;
    Ok(forge_c::Identity {
        id: id.id,
        label: id.label,
        serial: id.serial,
        region: id.region,
        version: id.version,
        header_skip: 0,
    })
}

/// Android NativeActivity entry point.
#[cfg(all(target_os = "android", feature = "activity"))]
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub fn android_main(app: forge_app::standalone::AndroidApp) {
    forge_app::standalone::android_main_with_paths(&EMULATOR, load_path, app);
}

/// Resolves the active [`VideoStandard`] from the `region` setting and parsed
/// media identity.
fn resolve_video_standard(region_setting: i32, identity: &TitleIdentity) -> VideoStandard {
    match region_setting {
        1 | 2 => VideoStandard::Ntsc,
        3 => VideoStandard::Pal,
        _ => match identity.video_mode {
            Some(VideoMode::Pal) => VideoStandard::Pal,
            Some(VideoMode::Ntsc) => VideoStandard::Ntsc,
            None => {
                if identity.region.as_deref() == Some("EU") {
                    VideoStandard::Pal
                } else {
                    VideoStandard::Ntsc
                }
            }
        },
    }
}

/// Scales a signed horizontal stick axis (`-32767..=32767`, right positive) to
/// DualShock 2's `0x00..=0xFF` range (`0x80` centered).
#[must_use]
pub fn scale_axis_x(v: i16) -> u8 {
    if v == 0 { 0x80 } else { (((i32::from(v) + 32_768) * 255) / 65_535).clamp(0, 255) as u8 }
}

/// Scales a signed vertical stick axis (`-32767..=32767`, up positive) to
/// DualShock 2's `0x00..=0xFF` range (`0x00` up, `0x80` centered, `0xFF` down).
#[must_use]
pub fn scale_axis_y(v: i16) -> u8 {
    if v == 0 { 0x80 } else { (((-i32::from(v) + 32_768) * 255) / 65_535).clamp(0, 255) as u8 }
}

/// Converts a `forge-app` [`Input`] into a DualShock 2 [`PadInput`].
#[must_use]
pub fn input_to_pad(input: &Input) -> PadInput {
    let b = input.buttons;
    let mut mask = 0xFFFFu16;
    let map: [(u32, u16); 16] = [
        (1 << 0, pad_buttons::UP),
        (1 << 1, pad_buttons::DOWN),
        (1 << 2, pad_buttons::LEFT),
        (1 << 3, pad_buttons::RIGHT),
        (1 << 4, pad_buttons::CROSS),
        (1 << 5, pad_buttons::CIRCLE),
        (1 << 6, pad_buttons::SQUARE),
        (1 << 7, pad_buttons::TRIANGLE),
        (1 << 8, pad_buttons::L1),
        (1 << 9, pad_buttons::R1),
        (1 << 10, pad_buttons::L2),
        (1 << 11, pad_buttons::R2),
        (1 << 12, pad_buttons::L3),
        (1 << 13, pad_buttons::R3),
        (1 << 14, pad_buttons::SELECT),
        (1 << 15, pad_buttons::START),
    ];
    for (src_bit, dst_bit) in map {
        if (b & src_bit) != 0 {
            mask &= !dst_bit;
        }
    }

    let mut pressures = [0u8; 12];
    for (i, &btn_idx) in ANALOG.iter().enumerate() {
        let p = input.pressure[i];
        pressures[i] = if p != 0 {
            p
        } else if (b & (1u32 << btn_idx)) != 0 {
            0xFF
        } else {
            0
        };
    }

    PadInput {
        buttons: mask,
        lx: scale_axis_x(input.axes[0]),
        ly: scale_axis_y(input.axes[1]),
        rx: scale_axis_x(input.axes[2]),
        ry: scale_axis_y(input.axes[3]),
        pressures,
    }
}

/// Reads an RGBA8888 frame from `machine` into `out_rgba` (using pipelined
/// async Vulkan rendering when active so GPU work overlaps the next frame's
/// CPU emulation, or 1x software readout otherwise), returning
/// `(width, height, byte_len)`.
fn readout_display(machine: &mut Machine, out_rgba: &mut Vec<u8>) -> (u32, u32, usize) {
    let (w, h) = machine.gs.readout_display_frame_pipelined(out_rgba);
    let len = out_rgba.len();
    (w, h, len)
}

/// Reads the current RGBA8888 frame synchronously (used on `reset` and
/// `load_state` so the newly restored frame is immediately visible even when
/// paused, rather than returning a stale pipelined slot).
fn readout_display_immediate(machine: &mut Machine, out_rgba: &mut Vec<u8>) -> (u32, u32, usize) {
    let (w, h) = machine.gs.readout_display_frame_scaled(out_rgba);
    let len = out_rgba.len();
    (w, h, len)
}

fn decode_render_scale(choice: i32) -> u32 {
    match choice {
        1 => 2,
        2 => 3,
        3 => 4,
        4 => 6,
        5 => 8,
        _ => 1,
    }
}

fn decode_anisotropy(choice: i32) -> u32 {
    match choice {
        1 => 2,
        2 => 4,
        3 => 8,
        4 => 16,
        _ => 1,
    }
}

fn decode_texture_filter(choice: i32) -> GsTextureFilter {
    match choice {
        1 => GsTextureFilter::Bilinear,
        2 => GsTextureFilter::Nearest,
        _ => GsTextureFilter::Native,
    }
}

fn decode_deinterlace(choice: i32) -> GsDeinterlaceMode {
    match choice {
        1 => GsDeinterlaceMode::Blend,
        2 => GsDeinterlaceMode::Weave,
        _ => GsDeinterlaceMode::Bob,
    }
}

/// Boots either a disc executable through built-in `ps2-bios`
/// (`load_elf_with_bios`), a standalone sideloaded ELF (with built-in EE kernel
/// overlay), or resets cleanly at `BFC00000h` with built-in `ps2-bios`.
fn boot_machine(
    machine: &mut Machine,
    boot_elf: Option<&[u8]>,
    is_disc: bool,
) -> Result<(), String> {
    if let Some(elf_bytes) = boot_elf {
        if is_disc {
            machine
                .load_elf_with_bios(elf_bytes, PowerOn::default(), ps2_core::DEFAULT_SIDELOAD_SP)
                .map_err(|e| format!("failed to boot PlayStation 2 disc executable: {e}"))?;
        } else {
            let parsed = ps2_core::elf::parse_elf(elf_bytes)
                .map_err(|e| format!("invalid PlayStation 2 executable: {e}"))?;
            let preserve: Vec<(u32, u32)> = parsed
                .segments
                .iter()
                .map(|seg| (seg.ram_offset as u32, (seg.ram_offset + seg.memsz) as u32))
                .collect();
            machine
                .load_elf(elf_bytes)
                .map_err(|e| format!("failed to load PlayStation 2 executable: {e}"))?;
            machine.install_builtin_ee_kernel(&preserve);
        }
    } else {
        machine.reset(PowerOn::default());
        machine.install_bios_rom(ps2_bios::build_rom());
    }
    Ok(())
}

/// Turns on a PlayStation 2 console from a disc image (`.iso`, `.cue`, `.chd`)
/// or standalone `.elf` path using the built-in `ps2-bios`.
///
/// # Errors
/// Returns a human-readable error if the media cannot be read or identified,
/// is a PlayStation 1 disc, or an existing port memory card save has an
/// invalid byte size.
pub fn load_path(path: &Path, start: &Start) -> Result<Box<dyn Console>, String> {
    let identity = identify_path(path)?;
    match identity.kind {
        MediaKind::StandaloneElf => {
            let mut file = forge_disc::opened::open(path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let mut elf_bytes = Vec::new();
            file.by_ref()
                .take((MAX_ELF_BYTES + 1) as u64)
                .read_to_end(&mut elf_bytes)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            if elf_bytes.len() > MAX_ELF_BYTES {
                return Err(format!("{}: ELF exceeds {} bytes", path.display(), MAX_ELF_BYTES));
            }
            Ps2Console::start(identity, None, Some(elf_bytes), start)
        }
        MediaKind::RetailDisc | MediaKind::HomebrewDisc => {
            let mut disc = Disc::open(path)?;
            let boot_refs: Vec<&str> = identity.boot_path.iter().map(String::as_str).collect();
            let boot_elf = read_disc_file(&mut disc, &boot_refs)
                .ok()
                .filter(|bytes| ps2_core::elf::parse_elf(bytes).is_ok());
            Ps2Console::start(identity, Some(disc), boot_elf, start)
        }
    }
}

/// Fallback [`Emulator::load`] handler supporting in-memory standalone `.elf`
/// bytes while directing disc images to path-based loading.
fn load_bytes(bytes: &[u8], start: &Start) -> Result<Box<dyn Console>, String> {
    let identity = identify_elf_bytes(bytes, start.game_name()).map_err(|_| {
        "PlayStation 2 disc images (.iso, .cue, .chd) must be opened by path".to_owned()
    })?;
    Ps2Console::start(identity, None, Some(bytes.to_vec()), start)
}

/// Worker thread synchronization gate.
///
/// Lock order invariant: `gate` is never held while locking `machine`, so
/// deadlock between the host thread and worker thread is impossible.
#[derive(Debug)]
struct Gate {
    running: bool,
    shutdown: bool,
    host_wants_machine: bool,
    worker_in_frame: bool,
    worker_exited: bool,
}

/// Live host-to-worker inputs and runtime-mutable settings.
#[derive(Debug)]
struct LiveInput {
    inputs: [Input; PLAYERS],
    plugged: [bool; 2],
    fast_disc: bool,
    rumble_enabled: bool,
    motors: [[f32; 2]; 2],
    render_config: GsRenderConfig,
    render_config_dirty: bool,
}

/// Triple-buffered RGBA8888 mailbox plus Unix external-memory GPU sharing
/// handoff shared between the worker thread and host UI thread.
///
/// For CPU readback, the worker writes into its private `local_rgba`, swaps
/// with `frame.rgba` under `Shared::frame`, and the host swaps `frame.rgba`
/// with its private `present_rgba` under the same lock before copying into
/// `Screen::pixels` outside the lock.
///
/// For zero-copy Unix `Screen::share` / `Screen::shared`, the worker queues
/// exported `new_buffers` and `pending_shared` descriptors in FIFO order, and
/// the host reports buffer IDs released by OpenGL back via `released_ids`.
#[derive(Debug)]
struct SharedFrame {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    ready: bool,
    #[cfg(unix)]
    new_buffers: Vec<ps2_gs_vk::SharedBufferExport>,
    #[cfg(unix)]
    pending_shared: VecDeque<ps2_gs_vk::SharedFrame>,
    #[cfg(unix)]
    released_ids: Vec<u32>,
    #[cfg(unix)]
    pending_dmabuf: VecDeque<ps2_gs_vk::DmabufFrame>,
    #[cfg(unix)]
    dmabuf_released_ids: Vec<u32>,
    /// The newest picture that the system shows from where it is.
    #[cfg(any(target_os = "android", target_os = "macos"))]
    picture: Option<forge_app::gpu_picture::Frame>,
}

#[cfg(unix)]
impl SharedFrame {
    /// Queues one Vulkan-exported shared frame for OpenGL presentation in FIFO order.
    ///
    /// Once `VulkanGsBackend::render_display_shared` produces a `SharedPresent`,
    /// the slot's external `ready` semaphore has already been signaled by Vulkan, so
    /// the frame must always be delivered to `Screen::shared` (never pushed directly
    /// into `released_ids` without OpenGL signaling `released`).
    fn enqueue_shared_present(&mut self, present: ps2_gs_vk::SharedPresent) {
        if !present.new_buffers.is_empty() {
            self.new_buffers = present.new_buffers;
            self.pending_shared.clear();
            self.released_ids.clear();
        }
        self.pending_shared.push_back(present.frame);
    }
}

/// Debounced memory card snapshot mailbox passed from worker to host via O(1)
/// `Vec<u8>` buffer swap, avoiding `with_machine()` stalls and 8.25 MiB copies
/// on the UI thread during gameplay saves.
#[derive(Debug)]
struct SharedCards {
    snapshots: [Option<Vec<u8>>; 2],
    dirty: [bool; 2],
}

/// Shared state between [`Ps2Console`] (host thread) and its background worker thread.
struct Shared {
    gate: Mutex<Gate>,
    cvar: Condvar,
    machine: Mutex<Machine>,
    live: Mutex<LiveInput>,
    frame: Mutex<SharedFrame>,
    cards: Mutex<SharedCards>,
    card_snapshot_ready: AtomicBool,
    sound_feed: Mutex<Option<SoundFeed>>,
    sound_feed_dirty: AtomicBool,
    audio_drained_at: Arc<AtomicU64>,
    #[cfg(unix)]
    sharing_enabled: AtomicBool,
    #[cfg(unix)]
    sharing_disable_req: AtomicBool,
    #[cfg(unix)]
    dmabuf_enabled: AtomicBool,
    #[cfg(unix)]
    dmabuf_disable_req: AtomicBool,
    /// Whether the GS can make pictures that the system shows from where they are.
    #[cfg(any(target_os = "android", target_os = "macos"))]
    can_show_pictures: AtomicBool,
    /// Whether the screen takes them.
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pictures_wanted: AtomicBool,
    waker: Waker,
}

/// Runs `f` with exclusive access to `shared.machine` at a clean frame boundary.
/// Publishes a refreshed display frame after a host-side `reset` or `load_state`
/// transition without mixing CPU `Screen::pixels` frames into an active GPU
/// sharing or DMA-BUF ring (which would release a shared slot without signaling
/// its external Vulkan `released` semaphore).
fn refresh_frame_after_host_transition(shared: &Shared, machine: &mut Machine) {
    #[cfg(unix)]
    let released = {
        let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
        frame.ready = false;
        let stale: Vec<u32> = frame.pending_dmabuf.drain(..).map(|pic| pic.id).collect();
        frame.dmabuf_released_ids.extend(stale);
        std::mem::take(&mut frame.released_ids)
    };
    #[cfg(not(unix))]
    {
        let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
        frame.ready = false;
    }

    #[cfg(unix)]
    if shared.dmabuf_enabled.load(Ordering::Acquire) {
        return;
    }

    #[cfg(any(target_os = "android", target_os = "macos"))]
    if shared.can_show_pictures.load(Ordering::Acquire)
        && shared.pictures_wanted.load(Ordering::Acquire)
    {
        return;
    }

    #[cfg(unix)]
    if shared.sharing_disable_req.swap(false, Ordering::AcqRel) {
        if let Some(backend) = machine.gs.backend_mut()
            && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGsBackend>()
        {
            vk.disable_sharing();
        }
        shared.sharing_enabled.store(false, Ordering::Release);
    }

    #[cfg(unix)]
    if shared.sharing_enabled.load(Ordering::Acquire) {
        let (circuit, interlaced, odd) = machine.gs.prepare_display_backend();
        if let Some(backend) = machine.gs.backend_mut()
            && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGsBackend>()
        {
            for id in released {
                vk.mark_shared_released(id);
            }
            match vk.render_display_shared(circuit, interlaced, odd) {
                Ok(Some(present)) => {
                    let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                    frame.enqueue_shared_present(present);
                    return;
                }
                Ok(None) => return,
                Err(e) => {
                    log::warn!("pictures are copied from now on: {e}");
                    shared.sharing_enabled.store(false, Ordering::Release);
                    vk.disable_sharing();
                }
            }
        } else {
            return;
        }
    }

    let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
    let (w, h, len) = readout_display_immediate(machine, &mut frame.rgba);
    if len > 0 {
        frame.width = w;
        frame.height = h;
        frame.ready = true;
    }
}

fn with_machine<R>(shared: &Shared, f: impl FnOnce(&mut Machine) -> R) -> R {
    {
        let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
        gate.host_wants_machine = true;
        shared.cvar.notify_all();
        while gate.worker_in_frame && !gate.worker_exited {
            gate = shared.cvar.wait(gate).unwrap_or_else(PoisonError::into_inner);
        }
    }
    let result = {
        let mut machine = shared.machine.lock().unwrap_or_else(PoisonError::into_inner);
        f(&mut machine)
    };
    {
        let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
        gate.host_wants_machine = false;
        shared.cvar.notify_all();
    }
    result
}

/// Live (`Pace::Own`) PlayStation 2 console adapter for `forge-app` and `forge-c`.
pub struct Ps2Console {
    identity: TitleIdentity,
    video: VideoStandard,
    boot_elf: Option<Vec<u8>>,
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    last_size: (u32, u32),
    /// Host-owned RGBA8888 staging buffer swapped with `SharedFrame::rgba`
    /// under lock so copying into `Screen::pixels` never blocks the worker.
    present_rgba: Vec<u8>,
    /// Vulkan `(device_uuid, driver_uuid)` when external-memory FD sharing is
    /// supported on the active GPU backend.
    #[cfg(unix)]
    vk_sharing_ids: Option<([u8; 16], [u8; 16])>,
    /// True once `present()` has checked `screen.sharing()` against the active GPU.
    #[cfg(unix)]
    sharing_probed: bool,
    /// Shared buffer ID currently held by OpenGL (`gl_state.holding`).
    #[cfg(unix)]
    held_shared_id: Option<u32>,
    /// Whether the active Vulkan GS backend supports Linux DRM PRIME DMA-BUF export.
    #[cfg(unix)]
    dmabuf_supported: bool,
    /// True once `present()` has probed `screen.accepts_dmabuf()`.
    #[cfg(unix)]
    dmabuf_probed: bool,
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pictures: forge_app::gpu_picture::GpuPictures,
    /// DMA-BUF frames currently queued in an ABI 0.5 streaming encoder ring (max 2 in-flight).
    #[cfg(unix)]
    dmabuf_in_flight: VecDeque<(u32, Arc<OwnedFd>)>,
    /// Pre-allocated host-side memory card snapshots returned by [`Console::card`].
    card_snapshots: [Option<Vec<u8>>; 2],
    /// Monotonic per-port write generation bumped whenever `card_snapshots[port]` changes.
    card_generations: [u64; 2],
}

impl Ps2Console {
    fn start(
        identity: TitleIdentity,
        disc: Option<Disc>,
        boot_elf: Option<Vec<u8>>,
        start: &Start,
    ) -> Result<Box<dyn Console>, String> {
        let gpu_setting = start.get(SETTING_GPU).copied().unwrap_or(0);
        let render_config = GsRenderConfig {
            render_scale: decode_render_scale(
                start.get(SETTING_RENDER_SCALE).copied().unwrap_or(0),
            ),
            fxaa: start.get(SETTING_FXAA).copied().unwrap_or(0) != 0,
            anisotropy: decode_anisotropy(start.get(SETTING_ANISOTROPY).copied().unwrap_or(0)),
            texture_filter: decode_texture_filter(
                start.get(SETTING_TEXTURE_FILTER).copied().unwrap_or(0),
            ),
            deinterlace: decode_deinterlace(start.get(SETTING_DEINTERLACE).copied().unwrap_or(0)),
        };
        let region_setting = start.get(SETTING_REGION).copied().unwrap_or(0);
        let fast_disc = start.get(SETTING_DISC_SPEED).copied().unwrap_or(0) != 0;
        let cpu_mode = match start.get(SETTING_CPU).copied().unwrap_or(0) {
            2 => CpuMode::Interpreter,
            _ => CpuMode::Jit,
        };
        let card_enabled = [
            start.get(SETTING_PORT1_CARD).copied().unwrap_or(1) != 0,
            start.get(SETTING_PORT2_CARD).copied().unwrap_or(0) != 0,
        ];

        // Load and validate external 8 MB memory cards before starting worker thread.
        let mut card_snapshots: [Option<Vec<u8>>; 2] = [None, None];
        for (port, &enabled) in card_enabled.iter().enumerate() {
            if !enabled {
                continue;
            }
            let bytes = match start.card(port)? {
                Some(mut existing) => {
                    if existing.len() != CARD_BYTE_SIZE {
                        return Err(start.wrong_card(
                            port,
                            &format!(
                                "expected a {CARD_BYTE_SIZE}-byte PS2 memory card, got {} bytes",
                                existing.len()
                            ),
                        ));
                    }
                    if Superblock::migrate_legacy_card(&mut existing) {
                        log::info!(
                            "migrated legacy port {} PS2 memory card to standard 0x2B ECC format",
                            port + 1
                        );
                    }
                    existing
                }
                None => Superblock::format_8mb_image(),
            };
            card_snapshots[port] = Some(bytes);
        }

        let video = resolve_video_standard(region_setting, &identity);
        let mut machine = Machine::new(PowerOn::default(), video.is_pal());
        machine.set_cpu_mode(cpu_mode);
        if cpu_mode == CpuMode::Jit {
            machine.set_fast_math(true);
        }
        #[cfg(unix)]
        let mut vk_sharing_ids: Option<([u8; 16], [u8; 16])> = None;
        #[cfg(unix)]
        let mut dmabuf_supported = false;
        #[cfg(any(target_os = "android", target_os = "macos"))]
        let mut can_show_pictures = false;
        match gpu_setting {
            1 => {
                let vk = VulkanGsBackend::new(render_config)?;
                #[cfg(unix)]
                if vk.supports_sharing() {
                    vk_sharing_ids = Some((vk.device_uuid(), vk.driver_uuid()));
                }
                #[cfg(unix)]
                {
                    dmabuf_supported = vk.supports_dmabuf();
                }
                #[cfg(any(target_os = "android", target_os = "macos"))]
                {
                    can_show_pictures = vk.shows_pictures();
                }
                machine.gs.set_backend(Some(Box::new(vk)));
            }
            0 => {
                if let Ok(vk) = VulkanGsBackend::new(render_config) {
                    #[cfg(unix)]
                    if vk.supports_sharing() {
                        vk_sharing_ids = Some((vk.device_uuid(), vk.driver_uuid()));
                    }
                    #[cfg(unix)]
                    {
                        dmabuf_supported = vk.supports_dmabuf();
                    }
                    #[cfg(any(target_os = "android", target_os = "macos"))]
                    {
                        can_show_pictures = vk.shows_pictures();
                    }
                    machine.gs.set_backend(Some(Box::new(vk)));
                }
            }
            _ => {}
        }
        machine.install_bios_rom(ps2_bios::build_rom());
        machine.sio2.pads[0] = Pad::dualshock2();
        machine.sio2.pads[1] = Pad::default();

        for (port, snap) in card_snapshots.iter().enumerate() {
            if let Some(bytes) = snap {
                machine.sio2.memcards[port] = MemcardState::standard_8mb();
                machine.sio2.memcard_data[port] = bytes.clone();
            } else {
                machine.sio2.memcards[port] = MemcardState::default();
                machine.sio2.memcard_data[port].clear();
            }
        }

        if let Some(disc) = disc {
            machine.attach_disc(disc);
        }

        let is_disc = identity.kind != MediaKind::StandaloneElf;
        boot_machine(&mut machine, boot_elf.as_deref(), is_disc)?;

        let default_h = if video.is_pal() { DEFAULT_HEIGHT_PAL } else { DEFAULT_HEIGHT_NTSC };
        let frame_rate = EE_HZ as f64 / video.ee_cycles_per_frame() as f64;
        let frame_duration = Duration::from_secs_f64(1.0 / frame_rate);
        let samples_per_frame = (48_000.0 / frame_rate).round() as usize;

        let shared = Arc::new(Shared {
            gate: Mutex::new(Gate {
                running: true,
                shutdown: false,
                host_wants_machine: false,
                worker_in_frame: false,
                worker_exited: false,
            }),
            cvar: Condvar::new(),
            machine: Mutex::new(machine),
            live: Mutex::new(LiveInput {
                inputs: [Input::default(); PLAYERS],
                plugged: [true, false],
                fast_disc,
                rumble_enabled: true,
                motors: [[0.0, 0.0]; 2],
                render_config,
                render_config_dirty: false,
            }),
            frame: Mutex::new(SharedFrame {
                rgba: vec![0u8; MAX_FRAME_BYTES],
                width: u32::from(DEFAULT_WIDTH),
                height: u32::from(default_h),
                ready: false,
                #[cfg(unix)]
                new_buffers: Vec::new(),
                #[cfg(unix)]
                pending_shared: VecDeque::new(),
                #[cfg(unix)]
                released_ids: Vec::new(),
                #[cfg(unix)]
                pending_dmabuf: VecDeque::new(),
                #[cfg(unix)]
                dmabuf_released_ids: Vec::new(),
                #[cfg(any(target_os = "android", target_os = "macos"))]
                picture: None,
            }),
            cards: Mutex::new(SharedCards { snapshots: [None, None], dirty: [false, false] }),
            card_snapshot_ready: AtomicBool::new(false),
            sound_feed: Mutex::new(None),
            sound_feed_dirty: AtomicBool::new(false),
            audio_drained_at: Arc::new(AtomicU64::new(0)),
            #[cfg(unix)]
            sharing_enabled: AtomicBool::new(false),
            #[cfg(unix)]
            sharing_disable_req: AtomicBool::new(false),
            #[cfg(unix)]
            dmabuf_enabled: AtomicBool::new(false),
            #[cfg(unix)]
            dmabuf_disable_req: AtomicBool::new(false),
            #[cfg(any(target_os = "android", target_os = "macos"))]
            can_show_pictures: AtomicBool::new(can_show_pictures),
            #[cfg(any(target_os = "android", target_os = "macos"))]
            pictures_wanted: AtomicBool::new(false),
            waker: start.waker(),
        });

        let worker_shared = Arc::clone(&shared);
        #[cfg(target_os = "android")]
        let app_thread = forge_app::android_perf::current_thread();
        #[cfg(not(target_os = "android"))]
        let app_thread = 0;
        let worker = thread::Builder::new()
            .name("ps2emu-worker".into())
            .spawn(move || {
                worker_loop(worker_shared, frame_duration, samples_per_frame, app_thread);
            })
            .map_err(|e| format!("cannot start PlayStation 2 worker thread: {e}"))?;

        Ok(Box::new(Self {
            identity,
            video,
            boot_elf,
            shared,
            worker: Some(worker),
            last_size: (u32::from(DEFAULT_WIDTH), u32::from(default_h)),
            present_rgba: vec![0u8; MAX_FRAME_BYTES],
            #[cfg(unix)]
            vk_sharing_ids,
            #[cfg(unix)]
            sharing_probed: false,
            #[cfg(unix)]
            held_shared_id: None,
            #[cfg(unix)]
            dmabuf_supported,
            #[cfg(unix)]
            dmabuf_probed: false,
            #[cfg(any(target_os = "android", target_os = "macos"))]
            pictures: forge_app::gpu_picture::GpuPictures::default(),
            #[cfg(unix)]
            dmabuf_in_flight: VecDeque::with_capacity(4),
            card_snapshots,
            card_generations: [0, 0],
        }))
    }

    /// Copies the live memory card bytes out of `machine.sio2` into the
    /// pre-allocated host snapshots without reallocating. Called only at
    /// explicit host boundaries (pause, savestate, reset, shutdown).
    fn sync_cards_from_machine(&mut self) {
        let snapshots = &mut self.card_snapshots;
        let generations = &mut self.card_generations;
        let shared_cards = &self.shared.cards;
        let ready_flag = &self.shared.card_snapshot_ready;
        with_machine(&self.shared, |machine| {
            ready_flag.store(false, Ordering::Release);
            {
                let mut cards = shared_cards.lock().unwrap_or_else(PoisonError::into_inner);
                cards.dirty = [false, false];
            }
            for port in 0..2 {
                if let Some(snap) = snapshots[port].as_mut() {
                    let src = &machine.sio2.memcard_data[port];
                    if src.len() == snap.len() && snap.as_slice() != src.as_slice() {
                        snap.copy_from_slice(src);
                        generations[port] = generations[port].wrapping_add(1);
                    }
                }
            }
        });
    }

    /// Swaps in any debounced memory card snapshot published by the worker in O(1)
    /// without stalling the worker thread or copying 8.25 MiB on the UI thread.
    fn sync_cards_if_dirty(&mut self) {
        if !self.shared.card_snapshot_ready.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut cards = self.shared.cards.lock().unwrap_or_else(PoisonError::into_inner);
        for port in 0..2 {
            if cards.dirty[port] {
                if let (Some(dst), Some(src)) =
                    (self.card_snapshots[port].as_mut(), cards.snapshots[port].as_mut())
                    && dst.len() == src.len()
                {
                    std::mem::swap(dst, src);
                    self.card_generations[port] = self.card_generations[port].wrapping_add(1);
                }
                cards.dirty[port] = false;
            }
        }
    }

    /// Stops and joins the background worker thread cleanly (idempotent).
    fn stop_worker(&mut self) {
        {
            let mut gate = self.shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
            gate.shutdown = true;
            gate.running = false;
            self.shared.cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.sync_cards_from_machine();
    }

    /// Stops emulation, syncs memory cards, and frees GPU/DMA-BUF/worker-thread
    /// resources immediately (idempotent). Called from `Console::turn_off` and
    /// `Drop` so a replacement console during power cycle never overlaps the
    /// prior Vulkan device, DMA-BUF ring, or `ps2-vu1-gif` thread.
    fn shutdown_resources(&mut self) {
        self.stop_worker();
        #[cfg(unix)]
        {
            self.dmabuf_in_flight.clear();
            self.held_shared_id = None;
        }
        {
            let mut frame = self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            frame.ready = false;
            #[cfg(unix)]
            {
                frame.new_buffers.clear();
                frame.pending_shared.clear();
                frame.released_ids.clear();
                frame.pending_dmabuf.clear();
                frame.dmabuf_released_ids.clear();
            }
        }
        let mut machine = self.shared.machine.lock().unwrap_or_else(PoisonError::into_inner);
        machine.release_host_resources();
    }
}

impl Drop for Ps2Console {
    fn drop(&mut self) {
        self.shutdown_resources();
    }
}

/// Computes the target queued stereo-frame watermark for `SoundFeed` audio-clock pacing.
///
/// Keeps roughly 2 console frames above one audio device period (~2000-2400 stereo frames,
/// or 42-50 ms at 48 kHz for a 512-frame period) so a single slow frame or GPU compile never
/// starves the ring below `period` into a silence cliff, while bounding latency within the
/// ring capacity.
fn audio_pace_target(period: usize, capacity: usize, samples_per_frame: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    #[cfg(target_os = "android")]
    let frame_cushion = samples_per_frame.saturating_mul(3);
    #[cfg(not(target_os = "android"))]
    let frame_cushion = samples_per_frame.saturating_mul(2);
    let desired = period.saturating_add(frame_cushion).max(AUDIO_PACE_MIN_TARGET);
    let ceiling = capacity.saturating_sub(samples_per_frame).max(period).min(capacity);
    desired.min(ceiling)
}

/// When frames start while a sound device plays: on an even clock that follows the device.
///
/// A device takes sound in periods, often of 10.7 ms. Frames that wait for a period start on
/// that grid, some early and some late. So the wall clock times the frames, and the fill of
/// the sound buffer only makes a frame up to [`Self::MOST`] longer or shorter, which keeps
/// both in step.
struct FrameClock {
    next: Instant,
    /// Stereo frames over the target, smoothed.
    over: f64,
    /// The buffer ran low, and frames follow each other until it is back at the target.
    filling: bool,
    /// How long after its start a frame's picture is shown.
    show_after: Duration,
}

impl FrameClock {
    /// The largest change of a frame's length, as a share of it.
    const MOST: f64 = 0.005;
    /// How much of a new reading goes in the smoothed one.
    const SMOOTH: f64 = 0.05;
    /// A frame's share of its length on Android while the buffer is refilled.
    const REFILL_FACTOR: f64 = 0.90;
    /// The same while it fills for the first time.
    const PRIME_FACTOR: f64 = 0.50;

    const fn new(now: Instant) -> Self {
        Self { next: now, over: 0.0, filling: true, show_after: Duration::ZERO }
    }

    /// How long after its start to show the picture of a frame that took `work`.
    ///
    /// Frames take a different time each, and pictures that are shown as soon as they are ready
    /// come unevenly. So they are shown as late as the slowest of the last frames was ready,
    /// which goes down by a hundredth with each frame.
    fn show_after(&mut self, work: Duration, frame: Duration) -> Duration {
        if self.filling {
            self.show_after = Duration::ZERO;
            return work;
        }
        self.show_after = self.show_after.mul_f64(0.99).max(work).min(frame.mul_f64(0.9));
        self.show_after
    }

    /// How the buffer fills on Android: frames come closer together, and never all at once, which
    /// would show as a jump. `None` when it is full enough for the even clock.
    fn fill_evenly(
        &mut self,
        now: Instant,
        frame: Duration,
        over: f64,
        samples_per_frame: usize,
    ) -> Option<Instant> {
        let closer = if self.filling {
            if over >= 0.0 {
                self.filling = false;
                self.over = 0.0;
                self.next = now + frame;
                return Some(self.next);
            }
            Self::PRIME_FACTOR
        } else if over < -(samples_per_frame as f64 * 1.25) {
            self.over = 0.0;
            Self::REFILL_FACTOR
        } else {
            return None;
        };
        self.next += frame.mul_f64(closer);
        if now.saturating_duration_since(self.next) > frame {
            self.next = now;
        }
        Some(self.next)
    }

    /// When the next frame starts, after one has ended at `now`. `queued` stereo frames wait,
    /// the last period was taken `since_drain` ago, and `period` is its length.
    fn after_frame(
        &mut self,
        now: Instant,
        frame: Duration,
        queued: usize,
        since_drain: Duration,
        [period, target, samples_per_frame]: [usize; 3],
    ) -> Instant {
        // What the device has played of its last period is gone from the buffer already, so
        // the fill between two periods is worked out from the time.
        let a_second = samples_per_frame as f64 / frame.as_secs_f64();
        let played = (since_drain.as_secs_f64() * a_second).min(period as f64);
        let over = queued as f64 - played + period as f64 / 2.0 - target as f64;
        if cfg!(target_os = "android") {
            if let Some(next) = self.fill_evenly(now, frame, over, samples_per_frame) {
                return next;
            }
        } else {
            self.filling =
                if self.filling { over < 0.0 } else { over < -(samples_per_frame as f64 * 0.75) };
            if self.filling {
                self.over = 0.0;
                self.show_after = Duration::ZERO;
                self.next = now;
                return now;
            }
        }
        self.over += (over - self.over) * Self::SMOOTH;
        let change = (self.over / target.max(1) as f64 * 0.05).clamp(-Self::MOST, Self::MOST);
        self.next += frame.mul_f64(1.0 + change);
        // A frame that took too long is made up for by the next ones, but not by many.
        if now.saturating_duration_since(self.next) > frame {
            self.next = now;
        }
        self.next
    }
}

/// Advances `next_deadline` by one `frame_duration` and returns the remaining
/// sleep time when ahead of `now`. Used as the wall-clock fallback when no
/// live audio sink is draining.
fn advance_frame_deadline(
    next_deadline: &mut Instant,
    now: Instant,
    frame_duration: Duration,
) -> Option<Duration> {
    *next_deadline += frame_duration;
    if let Some(remaining) = next_deadline.checked_duration_since(now) {
        Some(remaining)
    } else {
        if now.saturating_duration_since(*next_deadline) > frame_duration / MAX_PACE_DEBT_DIVISOR {
            *next_deadline = now;
        }
        None
    }
}

/// Sleeps until `at`, or until the app pauses the game, wants the machine or shuts down.
/// Returns `true` if the session remained running uninterrupted through the wait.
fn wait_until(shared: &Shared, at: Instant) -> bool {
    if at <= Instant::now() {
        let gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
        return gate.running && !gate.shutdown && !gate.host_wants_machine;
    }
    let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
    while let Some(remaining) = at.checked_duration_since(Instant::now()) {
        if !gate.running || gate.shutdown || gate.host_wants_machine {
            return false;
        }
        gate = shared.cvar.wait_timeout(gate, remaining).unwrap_or_else(PoisonError::into_inner).0;
    }
    gate.running && !gate.shutdown && !gate.host_wants_machine
}

/// What Android is told about the frames: the threads that make one are the worker, the app's own,
/// the GS and VU1. The last two start late, so they are looked for until both are there.
#[cfg(target_os = "android")]
struct FrameHints {
    hints: Option<forge_app::android_perf::PerfHints>,
    app_thread: i32,
    frames: u32,
    helpers: usize,
}

#[cfg(target_os = "android")]
impl FrameHints {
    const HELPERS: [&str; 2] = ["ps2-gs-vk", "ps2-vu1-gif"];

    const fn new(app_thread: i32) -> Self {
        Self { hints: None, app_thread, frames: 0, helpers: 0 }
    }

    fn frame(&mut self, work: Duration, target: Duration) {
        use forge_app::android_perf::{PerfHints, current_thread, threads_named};
        if self.frames == 0 {
            self.hints = PerfHints::new(target, &[current_thread(), self.app_thread]);
        }
        if let Some(hints) = &mut self.hints {
            if self.helpers < Self::HELPERS.len() && self.frames.is_multiple_of(60) {
                let helpers = threads_named(&Self::HELPERS);
                self.helpers = helpers.into_iter().filter(|&t| hints.add_thread(t)).count();
            }
            hints.frame(work, target);
        }
        self.frames = self.frames.wrapping_add(1).max(1);
    }

    /// The game was paused: the hints start again with its next frame.
    fn rest(&mut self) {
        *self = Self::new(self.app_thread);
    }
}

/// Background live-core execution loop for [`Ps2Console`].
fn worker_loop(
    shared: Arc<Shared>,
    frame_duration: Duration,
    samples_per_frame: usize,
    app_thread: i32,
) {
    #[cfg(not(target_os = "android"))]
    let _ = app_thread;
    let mut local_rgba = vec![0u8; MAX_FRAME_BYTES];
    let mut pcm = [0i16; ps2_spu2::SAMPLE_RING_CAPACITY];
    let mut cached_feed: Option<SoundFeed> = None;
    let started = Instant::now();
    let mut prev_motors = [[0.0f32; 2]; 2];
    let mut next_deadline = Instant::now();
    let mut clock = FrameClock::new(next_deadline);
    let mut card_pending = [false; 2];
    let mut card_quiet_frames = [0u32; 2];
    let mut card_dirty_age = [0u32; 2];
    let mut card_staging: [Option<Vec<u8>>; 2] = [None, None];
    #[cfg(target_os = "android")]
    let mut hints = FrameHints::new(app_thread);
    #[cfg(any(target_os = "android", target_os = "macos"))]
    let mut pictures_made = false;

    loop {
        {
            let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
            let mut waited = false;
            while (!gate.running || gate.host_wants_machine) && !gate.shutdown {
                waited = true;
                gate = shared.cvar.wait(gate).unwrap_or_else(PoisonError::into_inner);
            }
            if gate.shutdown {
                gate.worker_exited = true;
                shared.cvar.notify_all();
                return;
            }
            if waited {
                #[cfg(target_os = "android")]
                hints.rest();
                next_deadline = Instant::now();
                let at = started.elapsed().as_micros() as u64;
                shared.audio_drained_at.store(at, Ordering::Release);
                clock = FrameClock::new(next_deadline);
            }
            gate.worker_in_frame = true;
        }
        let frame_began = Instant::now();

        // Refresh cached SoundFeed and wire its `on_drained` wakeup callback
        // before running the frame so newly attached devices immediately wake pacing.
        if shared.sound_feed_dirty.swap(false, Ordering::AcqRel) {
            cached_feed = shared.sound_feed.lock().unwrap_or_else(PoisonError::into_inner).clone();
            clock = FrameClock::new(frame_began);
            if let Some(ref feed) = cached_feed {
                // Capture only the standalone `Arc<AtomicU64>` (never `Arc<Shared>`)
                // so `SoundFeed::on_drained` cannot form a reference cycle with `Shared`.
                let drained_atom = Arc::clone(&shared.audio_drained_at);
                let drained_at = move || {
                    let at = started.elapsed().as_micros() as u64;
                    drained_atom.store(at, Ordering::Release);
                };
                drained_at();
                feed.on_drained(Arc::new(drained_at));
            }
        }

        let (published_cpu, published_shared, width, height, byte_len, pushed_stereo_frames) = {
            let (inputs, plugged, fast_disc, rumble_enabled, new_render_cfg) = {
                let mut live = shared.live.lock().unwrap_or_else(PoisonError::into_inner);
                let cfg = if live.render_config_dirty {
                    live.render_config_dirty = false;
                    Some(live.render_config)
                } else {
                    None
                };
                (live.inputs, live.plugged, live.fast_disc, live.rumble_enabled, cfg)
            };

            let mut machine = shared.machine.lock().unwrap_or_else(PoisonError::into_inner);
            machine.cdvd.fast_disc = fast_disc;
            if let Some(cfg) = new_render_cfg
                && let Some(backend) = machine.gs.backend_mut()
            {
                backend.set_config(cfg);
            }
            for ((pad, &is_plugged), input) in
                machine.sio2.pads.iter_mut().zip(plugged.iter()).zip(inputs.iter())
            {
                pad.set_connected(is_plugged);
                if is_plugged {
                    pad.input = input_to_pad(input);
                }
            }

            let mc_before = machine.sio2.memcard_write_gen;

            machine.run_frame();

            // Drain SPU2 stereo PCM immediately after `run_frame()` and BEFORE Vulkan
            // display/present so GPU fence waits or readbacks never jitter audio delivery.
            let mut pushed_stereo_frames = 0usize;
            loop {
                let n = machine.drain_sound(&mut pcm);
                if n == 0 {
                    break;
                }
                if let Some(ref feed) = cached_feed {
                    feed.push(&pcm[..n]);
                }
                pushed_stereo_frames += n / 2;
            }

            let motors = if rumble_enabled {
                [machine.sio2.pads[0].motors_normalized(), machine.sio2.pads[1].motors_normalized()]
            } else {
                [[0.0, 0.0]; 2]
            };
            if motors != prev_motors {
                prev_motors = motors;
                let mut live = shared.live.lock().unwrap_or_else(PoisonError::into_inner);
                live.motors = motors;
            }

            #[cfg(unix)]
            let mut used_shared = false;
            #[cfg(not(unix))]
            let used_shared = false;
            #[cfg(unix)]
            let mut shared_present: Option<ps2_gs_vk::SharedPresent> = None;
            #[cfg(unix)]
            let mut dmabuf_present: Option<ps2_gs_vk::DmabufFrame> = None;
            #[cfg(any(target_os = "android", target_os = "macos"))]
            let mut picture = None;
            #[cfg(unix)]
            {
                #[cfg(any(target_os = "android", target_os = "macos"))]
                let show_pictures = shared.can_show_pictures.load(Ordering::Acquire)
                    && shared.pictures_wanted.load(Ordering::Acquire);
                #[cfg(not(any(target_os = "android", target_os = "macos")))]
                let show_pictures = false;
                #[cfg(any(target_os = "android", target_os = "macos"))]
                if std::mem::replace(&mut pictures_made, show_pictures)
                    && !show_pictures
                    && let Some(backend) = machine.gs.backend_mut()
                    && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGsBackend>()
                {
                    vk.disable_pictures();
                }
                if shared.sharing_disable_req.swap(false, Ordering::AcqRel)
                    && let Some(backend) = machine.gs.backend_mut()
                    && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGsBackend>()
                {
                    vk.disable_sharing();
                }
                if shared.dmabuf_disable_req.swap(false, Ordering::AcqRel)
                    && let Some(backend) = machine.gs.backend_mut()
                    && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGsBackend>()
                {
                    vk.disable_dmabuf();
                }
                if show_pictures {
                    #[cfg(any(target_os = "android", target_os = "macos"))]
                    {
                        let (circuit, interlaced, odd) = machine.gs.prepare_display_backend();
                        if let Some(backend) = machine.gs.backend_mut()
                            && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGsBackend>()
                        {
                            match vk.render_display_picture(circuit, interlaced, odd) {
                                Ok(made) => {
                                    used_shared = true;
                                    picture = made;
                                }
                                Err(e) => {
                                    log::warn!("pictures are copied from now on: {e}");
                                    shared.can_show_pictures.store(false, Ordering::Release);
                                }
                            }
                        }
                    }
                } else if shared.dmabuf_enabled.load(Ordering::Acquire) {
                    let released = {
                        let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                        std::mem::take(&mut frame.dmabuf_released_ids)
                    };
                    let (circuit, interlaced, odd) = machine.gs.prepare_display_backend();
                    if let Some(backend) = machine.gs.backend_mut()
                        && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGsBackend>()
                    {
                        vk.set_dmabuf_pipeline_depth(2);
                        for id in released {
                            vk.mark_dmabuf_released(id);
                        }
                        match vk.render_display_dmabuf(circuit, interlaced, odd) {
                            Ok(present) => {
                                used_shared = true;
                                dmabuf_present = present;
                            }
                            Err(e) => {
                                log::warn!(
                                    "DMA-BUF zero-copy unavailable ({e}), falling back to memory"
                                );
                                shared.dmabuf_enabled.store(false, Ordering::Release);
                                vk.disable_dmabuf();
                            }
                        }
                    }
                } else if shared.sharing_enabled.load(Ordering::Acquire) {
                    let released = {
                        let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                        std::mem::take(&mut frame.released_ids)
                    };
                    let (circuit, interlaced, odd) = machine.gs.prepare_display_backend();
                    if let Some(backend) = machine.gs.backend_mut()
                        && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGsBackend>()
                    {
                        for id in released {
                            vk.mark_shared_released(id);
                        }
                        match vk.render_display_shared(circuit, interlaced, odd) {
                            Ok(present) => {
                                used_shared = true;
                                shared_present = present;
                            }
                            Err(e) => {
                                log::warn!("pictures are copied from now on: {e}");
                                shared.sharing_enabled.store(false, Ordering::Release);
                                vk.disable_sharing();
                            }
                        }
                    }
                }
            }
            #[cfg(not(unix))]
            let shared_present: Option<()> = None;
            #[cfg(not(unix))]
            let dmabuf_present: Option<()> = None;
            #[cfg(not(any(target_os = "android", target_os = "macos")))]
            let picture: Option<()> = None;

            let (w, h, len) = if used_shared {
                (0, 0, 0)
            } else {
                readout_display(&mut machine, &mut local_rgba)
            };

            // Debounce memory card snapshot publication onto the worker thread so save bursts
            // never stall both threads with `with_machine()` on every write frame.
            let mut published_any_card = false;
            for port in 0..2 {
                if !machine.sio2.memcards[port].connected {
                    card_pending[port] = false;
                    card_quiet_frames[port] = 0;
                    card_dirty_age[port] = 0;
                    continue;
                }
                let touched = machine.sio2.memcard_write_gen[port] != mc_before[port];
                if touched {
                    card_pending[port] = true;
                    card_quiet_frames[port] = 0;
                }
                if card_pending[port] {
                    card_dirty_age[port] = card_dirty_age[port].saturating_add(1);
                    if !touched {
                        card_quiet_frames[port] = card_quiet_frames[port].saturating_add(1);
                    }
                    if card_quiet_frames[port] >= CARD_SYNC_QUIET_FRAMES
                        || card_dirty_age[port] >= CARD_SYNC_MAX_AGE_FRAMES
                    {
                        let src = &machine.sio2.memcard_data[port];
                        if src.len() == CARD_BYTE_SIZE {
                            let buf =
                                card_staging[port].get_or_insert_with(|| vec![0u8; CARD_BYTE_SIZE]);
                            buf.copy_from_slice(src);
                            let mut cards =
                                shared.cards.lock().unwrap_or_else(PoisonError::into_inner);
                            let dst = cards.snapshots[port]
                                .get_or_insert_with(|| vec![0u8; CARD_BYTE_SIZE]);
                            std::mem::swap(buf, dst);
                            cards.dirty[port] = true;
                            published_any_card = true;
                        }
                        card_pending[port] = false;
                        card_quiet_frames[port] = 0;
                        card_dirty_age[port] = 0;
                    }
                }
            }
            if published_any_card {
                shared.card_snapshot_ready.store(true, Ordering::Release);
            }

            (
                len > 0,
                (used_shared, shared_present, dmabuf_present, picture),
                w,
                h,
                len,
                pushed_stereo_frames,
            )
        };

        let (used_shared, shared_present, dmabuf_present, picture) = published_shared;

        {
            let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
            gate.worker_in_frame = false;
            if gate.host_wants_machine || !gate.running || gate.shutdown {
                shared.cvar.notify_all();
            }
        }

        // Wake the host when a frame was published. On the initial CPU-readback
        // Vulkan priming frame (`!used_shared && byte_len == 0`), skip sleeping
        // and immediately proceed to frame 1.
        if !used_shared && byte_len == 0 {
            next_deadline = Instant::now();
            continue;
        }
        let mut publish = true;
        if let Some(ref feed) = cached_feed
            && pushed_stereo_frames > 0
            && feed.capacity() > 0
        {
            let target = audio_pace_target(feed.period(), feed.capacity(), samples_per_frame);
            // Android's compositor evens the pictures out, and holding one back drops frames there.
            if !cfg!(target_os = "android") && !clock.filling && feed.queued() >= target {
                let show = frame_began + clock.show_after(frame_began.elapsed(), frame_duration);
                publish = wait_until(&shared, show);
            }
        }

        if !publish {
            #[cfg(unix)]
            if let Some(present) = dmabuf_present {
                shared
                    .frame
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .dmabuf_released_ids
                    .push(present.id);
            }
            // A `SharedPresent` already transitioned its Vulkan ring slot to
            // `InUseByHost` and signaled its external `ready` semaphore. Never
            // push its ID directly into `released_ids` without OpenGL presenting
            // it, or Vulkan will wait forever on an unsignaled `released` semaphore
            // two frames later (e.g. when Save State or Pause interrupts `wait_until`).
            #[cfg(unix)]
            if let Some(present) = shared_present {
                shared
                    .frame
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .enqueue_shared_present(present);
                shared.waker.wake();
            }
            continue;
        }

        // Publish into `shared.frame` after the `show_after` wait so polling hosts
        // (such as `emuserver-session`) cannot steal frames ahead of the smoothed schedule.
        #[cfg(any(target_os = "android", target_os = "macos"))]
        if picture.is_some() {
            shared.frame.lock().unwrap_or_else(PoisonError::into_inner).picture = picture;
        }
        #[cfg(not(any(target_os = "android", target_os = "macos")))]
        let _ = picture;
        #[cfg(unix)]
        if let Some(present) = dmabuf_present {
            let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            frame.pending_dmabuf.push_back(present);
        }
        #[cfg(not(unix))]
        let _ = dmabuf_present;
        #[cfg(unix)]
        if let Some(present) = shared_present {
            let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            frame.enqueue_shared_present(present);
        }
        #[cfg(not(unix))]
        let _ = shared_present;

        if published_cpu {
            let mut frame = shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            std::mem::swap(&mut frame.rgba, &mut local_rgba);
            frame.width = width;
            frame.height = height;
            frame.ready = true;
        }
        shared.waker.wake();
        #[cfg(target_os = "android")]
        hints.frame(frame_began.elapsed(), frame_duration);

        // While a sound device takes sound, `FrameClock` says when the next frame starts.
        // Without one, the wall clock does alone.
        let audio_paced = if let Some(ref feed) = cached_feed
            && pushed_stereo_frames > 0
            && feed.capacity() > 0
        {
            let target = audio_pace_target(feed.period(), feed.capacity(), samples_per_frame);
            let now = Instant::now();
            let drained_at = shared.audio_drained_at.load(Ordering::Acquire);
            let since_drain =
                now.saturating_duration_since(started + Duration::from_micros(drained_at));
            if feed.queued() >= target && since_drain >= AUDIO_DRAIN_STALE_TIMEOUT {
                false
            } else {
                let sizes = [feed.period(), target, samples_per_frame];
                let start =
                    clock.after_frame(now, frame_duration, feed.queued(), since_drain, sizes);
                wait_until(&shared, start);
                next_deadline = Instant::now();
                true
            }
        } else {
            false
        };

        if !audio_paced {
            let now = Instant::now();
            if advance_frame_deadline(&mut next_deadline, now, frame_duration).is_some() {
                let mut gate = shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
                while let Some(remaining) = next_deadline.checked_duration_since(Instant::now()) {
                    if !gate.running || gate.shutdown || gate.host_wants_machine {
                        next_deadline = Instant::now();
                        break;
                    }
                    let (g, _) = shared
                        .cvar
                        .wait_timeout(gate, remaining)
                        .unwrap_or_else(PoisonError::into_inner);
                    gate = g;
                }
            }
        }
    }
}

impl Console for Ps2Console {
    fn data(&self) -> Vec<u8> {
        self.identity.id.as_bytes().to_vec()
    }

    fn game_id(&self) -> Option<String> {
        Some(self.identity.id.clone())
    }

    fn title(&self) -> Option<String> {
        self.identity.label.clone().or_else(|| self.identity.serial.clone())
    }

    fn about(&self) -> (&'static str, String) {
        if let Some(serial) = &self.identity.serial {
            ("Serial", serial.clone())
        } else {
            let prefix_len = self.identity.id.len().min(12);
            ("ELF", self.identity.id[..prefix_len].to_owned())
        }
    }

    fn pace(&self) -> Pace {
        Pace::Own
    }

    fn run(&mut self, running: bool) {
        {
            let mut gate = self.shared.gate.lock().unwrap_or_else(PoisonError::into_inner);
            gate.running = running;
            self.shared.cvar.notify_all();
            if !running {
                while gate.worker_in_frame && !gate.worker_exited {
                    gate = self.shared.cvar.wait(gate).unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
        if !running {
            self.sync_cards_from_machine();
        }
    }

    fn sound_feed(&mut self, feed: SoundFeed) {
        let mut slot = self.shared.sound_feed.lock().unwrap_or_else(PoisonError::into_inner);
        *slot = Some(feed);
        self.shared.sound_feed_dirty.store(true, Ordering::Release);
    }

    fn step(&mut self, input: &[Input; PLAYERS]) -> Result<(), String> {
        {
            let mut live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
            live.inputs = *input;
        }
        self.sync_cards_if_dirty();
        Ok(())
    }

    fn axes(&self) -> &'static [Axis] {
        &AXES
    }

    fn analog(&self) -> &'static [usize] {
        &ANALOG
    }

    fn rumbles(&self) -> bool {
        true
    }

    fn set_rumble(&mut self, on: bool) {
        let mut live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
        live.rumble_enabled = on;
    }

    fn motors(&self, player: usize) -> [f32; 2] {
        let live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
        if !live.rumble_enabled || player >= 2 {
            return [0.0, 0.0];
        }
        live.motors[player]
    }

    fn plug(&mut self, player: usize, plugged: bool) {
        if player < 2 {
            let mut live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
            live.plugged[player] = plugged;
        }
    }

    fn turn_off(&mut self) {
        self.shutdown_resources();
    }

    fn reset(&mut self) -> bool {
        let boot_elf = self.boot_elf.clone();
        let is_disc = self.identity.kind != MediaKind::StandaloneElf;
        {
            let mut live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
            live.motors = [[0.0, 0.0]; 2];
        }
        let res = with_machine(&self.shared, |machine| {
            let boot = boot_machine(machine, boot_elf.as_deref(), is_disc);
            if boot.is_ok() {
                refresh_frame_after_host_transition(&self.shared, machine);
            }
            boot
        });
        self.sync_cards_from_machine();
        if res.is_ok() {
            self.shared.waker.wake();
            true
        } else {
            false
        }
    }

    fn present(&mut self, screen: &mut Screen<'_>) -> Result<(), String> {
        #[cfg(unix)]
        if screen.accepts_dmabuf() {
            if !self.dmabuf_probed {
                self.dmabuf_probed = true;
                if self.dmabuf_supported {
                    log::info!("streaming pictures stay on the GPU (DMA-BUF ring)");
                    self.shared.dmabuf_enabled.store(true, Ordering::Release);
                } else {
                    log::info!("DMA-BUF export unavailable; streaming pictures will be copied");
                }
            }
        } else if self.shared.dmabuf_enabled.load(Ordering::Acquire) {
            self.dmabuf_probed = false;
            self.shared.dmabuf_enabled.store(false, Ordering::Release);
            self.shared.dmabuf_disable_req.store(true, Ordering::Release);
            self.dmabuf_in_flight.clear();
        }

        #[cfg(any(target_os = "android", target_os = "macos"))]
        let pictures_wanted = self.pictures.wanted(screen);
        #[cfg(all(unix, not(any(target_os = "android", target_os = "macos"))))]
        let pictures_wanted = false;
        #[cfg(any(target_os = "android", target_os = "macos"))]
        self.shared.pictures_wanted.store(pictures_wanted, Ordering::Release);

        #[cfg(unix)]
        let mut sharing_dropped = false;
        #[cfg(unix)]
        {
            match screen.sharing() {
                // The app also asks for a picture before its window can share one.
                None if self.shared.sharing_enabled.load(Ordering::Acquire) => {
                    self.sharing_probed = false;
                    self.shared.sharing_enabled.store(false, Ordering::Release);
                    self.shared.sharing_disable_req.store(true, Ordering::Release);
                    self.held_shared_id = None;
                    sharing_dropped = true;
                }
                Some(app)
                    if !self.sharing_probed
                        && !pictures_wanted
                        && !self.shared.dmabuf_enabled.load(Ordering::Acquire) =>
                {
                    self.sharing_probed = true;
                    let gs = self.vk_sharing_ids;
                    if gs.is_some_and(|(device, driver)| app.accepts(device, driver)) {
                        log::info!("pictures stay on the GPU");
                        self.shared.sharing_enabled.store(true, Ordering::Release);
                    } else {
                        log::info!("pictures are copied: the GS has {gs:02x?}, the app {app:02x?}");
                    }
                }
                _ => {}
            }
        }

        #[cfg(unix)]
        let (new_bufs, shared_q, dmabuf_q, shown_cpu) = {
            let mut frame = self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            let new_bufs = std::mem::take(&mut frame.new_buffers);
            let shared_q = std::mem::take(&mut frame.pending_shared);
            let dmabuf_q = std::mem::take(&mut frame.pending_dmabuf);
            let shown_cpu = if !frame.ready {
                None
            } else {
                let size = (frame.width, frame.height);
                std::mem::swap(&mut frame.rgba, &mut self.present_rgba);
                frame.ready = false;
                Some(size)
            };
            (new_bufs, shared_q, dmabuf_q, shown_cpu)
        };
        #[cfg(not(unix))]
        let shown_cpu = {
            let mut frame = self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
            if !frame.ready {
                None
            } else {
                let size = (frame.width, frame.height);
                std::mem::swap(&mut frame.rgba, &mut self.present_rgba);
                frame.ready = false;
                Some(size)
            }
        };

        #[cfg(any(target_os = "android", target_os = "macos"))]
        {
            let picture =
                self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner).picture.take();
            if let Some(picture) = picture {
                let size = picture.size;
                match self.pictures.show(screen, picture) {
                    Ok(()) => self.last_size = size,
                    Err(e) => log::warn!("pictures are copied from now on: {e}"),
                }
            }
        }

        #[cfg(unix)]
        if !dmabuf_q.is_empty() {
            if !screen.accepts_dmabuf() {
                let released: Vec<u32> = dmabuf_q.into_iter().map(|p| p.id).collect();
                let mut frame = self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                frame.dmabuf_released_ids.extend(released);
            } else {
                let async_ring = screen.accepts_dmabuf_ring();
                let mut newly_released = Vec::new();
                let mut ok = Ok(());
                for pic in dmabuf_q {
                    let dmabuf_pic = DmabufPicture {
                        fd: pic.fd.as_raw_fd(),
                        size: pic.size,
                        offset: pic.offset,
                        stride: pic.stride,
                        drm_format: DRM_FORMAT_ABGR8888,
                        modifier: DRM_FORMAT_MOD_LINEAR,
                    };
                    if async_ring {
                        ok = screen.dmabuf_push(u64::from(pic.id), dmabuf_pic);
                        if ok.is_ok() {
                            self.last_size = pic.size;
                            self.dmabuf_in_flight.push_back((pic.id, pic.fd));
                            while self.dmabuf_in_flight.len() > 2 {
                                if let Some((old_id, _old_fd)) = self.dmabuf_in_flight.pop_front() {
                                    screen.dmabuf_wait(u64::from(old_id));
                                    newly_released.push(old_id);
                                }
                            }
                        } else {
                            newly_released.push(pic.id);
                            break;
                        }
                    } else {
                        ok = screen.dmabuf(dmabuf_pic);
                        if ok.is_ok() {
                            self.last_size = pic.size;
                        }
                        newly_released.push(pic.id);
                        if ok.is_err() {
                            break;
                        }
                    }
                }
                if !newly_released.is_empty() {
                    let mut frame =
                        self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                    frame.dmabuf_released_ids.extend(newly_released);
                }
                if let Err(e) = ok {
                    log::warn!("DMA-BUF zero-copy unavailable ({e}), falling back to memory");
                    if async_ring {
                        screen.dmabuf_wait(0);
                    }
                    self.dmabuf_in_flight.clear();
                    self.shared.dmabuf_enabled.store(false, Ordering::Release);
                    self.shared.dmabuf_disable_req.store(true, Ordering::Release);
                }
            }
        }

        #[cfg(unix)]
        if !new_bufs.is_empty() || !shared_q.is_empty() {
            if screen.sharing().is_none() {
                self.shared.sharing_enabled.store(false, Ordering::Release);
                self.shared.sharing_disable_req.store(true, Ordering::Release);
                self.held_shared_id = None;
            } else {
                let mut ok = Ok(());
                if !new_bufs.is_empty() {
                    let exported: Vec<SharedBuffer> = new_bufs
                        .into_iter()
                        .map(|b| SharedBuffer {
                            id: b.id,
                            memory: b.memory,
                            allocation: b.allocation,
                            size: b.size,
                            dedicated: b.dedicated,
                            ready: b.ready,
                            released: b.released,
                        })
                        .collect();
                    self.held_shared_id = None;
                    ok = screen.share(exported);
                }
                if ok.is_ok() {
                    let mut newly_released = Vec::new();
                    for pic in shared_q {
                        let shared_pic = SharedPicture {
                            id: pic.id,
                            size: pic.size,
                            offset: pic.offset,
                            stride: pic.stride,
                        };
                        ok = screen.shared(shared_pic);
                        if ok.is_ok() {
                            if let Some(old_id) = self.held_shared_id.replace(pic.id)
                                && old_id != pic.id
                            {
                                newly_released.push(old_id);
                            }
                            self.last_size = pic.size;
                        } else {
                            break;
                        }
                    }
                    if !newly_released.is_empty() {
                        let mut frame =
                            self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                        frame.released_ids.extend(newly_released);
                    }
                }
                if let Err(e) = ok {
                    log::warn!("pictures are copied from now on: {e}");
                    self.shared.sharing_enabled.store(false, Ordering::Release);
                    self.shared.sharing_disable_req.store(true, Ordering::Release);
                    self.held_shared_id = None;
                }
            }
        }

        #[cfg(unix)]
        let shown_cpu = if sharing_dropped && shown_cpu.is_none() {
            let (w, h, len) = with_machine(&self.shared, |machine| {
                if self.shared.sharing_disable_req.swap(false, Ordering::AcqRel)
                    && let Some(backend) = machine.gs.backend_mut()
                    && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGsBackend>()
                {
                    vk.disable_sharing();
                }
                readout_display_immediate(machine, &mut self.present_rgba)
            });
            (len > 0).then_some((w, h))
        } else {
            shown_cpu
        };

        #[cfg(unix)]
        let skip_cpu = self.shared.dmabuf_enabled.load(Ordering::Acquire)
            || self.shared.sharing_enabled.load(Ordering::Acquire);
        #[cfg(not(unix))]
        let skip_cpu = false;
        if let Some((w, h)) = shown_cpu
            && !skip_cpu
        {
            let needed = w as usize * h as usize * 4;
            if self.present_rgba.len() >= needed {
                let dst = screen.pixels(w, h);
                if dst.len() == needed {
                    dst.copy_from_slice(&self.present_rgba[..needed]);
                }
                #[cfg(unix)]
                if let Some(old_id) = self.held_shared_id.take() {
                    let mut frame =
                        self.shared.frame.lock().unwrap_or_else(PoisonError::into_inner);
                    frame.released_ids.push(old_id);
                }
            }
            self.last_size = (w, h);
        }
        self.sync_cards_if_dirty();
        Ok(())
    }

    fn square(&self) -> f64 {
        let (w, h) = self.last_size;
        if h == 0 { 4.0 / 3.0 } else { f64::from(w) / f64::from(h) }
    }

    fn sound(&self) -> &[i16] {
        &[]
    }

    fn sound_rate(&self) -> f64 {
        48_000.0
    }

    fn frame_rate(&self) -> f64 {
        EE_HZ as f64 / self.video.ee_cycles_per_frame() as f64
    }

    fn set(&mut self, setting: usize, value: i32) {
        let mut live = self.shared.live.lock().unwrap_or_else(PoisonError::into_inner);
        match setting {
            SETTING_DISC_SPEED => live.fast_disc = value != 0,
            SETTING_RENDER_SCALE => {
                live.render_config.render_scale = decode_render_scale(value);
                live.render_config_dirty = true;
            }
            SETTING_FXAA => {
                live.render_config.fxaa = value != 0;
                live.render_config_dirty = true;
            }
            SETTING_ANISOTROPY => {
                live.render_config.anisotropy = decode_anisotropy(value);
                live.render_config_dirty = true;
            }
            SETTING_TEXTURE_FILTER => {
                live.render_config.texture_filter = decode_texture_filter(value);
                live.render_config_dirty = true;
            }
            SETTING_DEINTERLACE => {
                live.render_config.deinterlace = decode_deinterlace(value);
                live.render_config_dirty = true;
            }
            _ => {}
        }
    }

    fn save(&mut self) -> Result<Vec<u8>, String> {
        let bytes = with_machine(&self.shared, Machine::save_state);
        self.sync_cards_from_machine();
        Ok(bytes)
    }

    fn load_state(&mut self, state: &[u8]) -> Result<(), String> {
        let result = with_machine(&self.shared, |machine| {
            machine.load_all(state)?;
            refresh_frame_after_host_transition(&self.shared, machine);
            Ok::<(), String>(())
        });
        self.sync_cards_from_machine();
        if result.is_ok() {
            self.shared.waker.wake();
        }
        result
    }

    fn battery(&self) -> Option<&[u8]> {
        None
    }

    fn card(&self, port: usize) -> Option<&[u8]> {
        self.card_snapshots.get(port)?.as_deref()
    }

    fn card_generation(&self, port: usize) -> Option<u64> {
        self.card_snapshots.get(port)?.as_ref()?;
        self.card_generations.get(port).copied()
    }

    fn memory(&self) -> &'static [Memory] {
        &MEMORY
    }

    fn read_memory(&mut self, region: usize, at: u64, into: &mut [u8]) -> Result<(), String> {
        with_machine(&self.shared, |machine| {
            let slice: &[u8] = match region {
                0 => &machine.bus.ram,
                1 => &machine.bus.scratchpad,
                2 => &machine.iop.ram,
                3 => &machine.gs.vram,
                4 => &machine.spu2.ram,
                _ => return Err(format!("unknown memory region {region}")),
            };
            let start = usize::try_from(at).map_err(|_| "memory offset out of range".to_owned())?;
            let end = start
                .checked_add(into.len())
                .filter(|&end| end <= slice.len())
                .ok_or_else(|| format!("read out of range for region {region}"))?;
            into.copy_from_slice(&slice[start..end]);
            Ok(())
        })
    }

    fn write_memory(&mut self, region: usize, at: u64, from: &[u8]) -> Result<(), String> {
        with_machine(&self.shared, |machine| {
            let slice: &mut [u8] = match region {
                0 => &mut machine.bus.ram,
                1 => &mut machine.bus.scratchpad,
                2 => &mut machine.iop.ram,
                3 => &mut machine.gs.vram,
                4 => &mut machine.spu2.ram,
                _ => return Err(format!("unknown memory region {region}")),
            };
            let start = usize::try_from(at).map_err(|_| "memory offset out of range".to_owned())?;
            let end = start
                .checked_add(from.len())
                .filter(|&end| end <= slice.len())
                .ok_or_else(|| format!("write out of range for region {region}"))?;
            slice[start..end].copy_from_slice(from);
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use forge_app::session::Session;
    use ps2_core::elf::{
        EHDR_SIZE, ELF_MAGIC, ELFCLASS32, ELFDATA2LSB, EM_MIPS, ET_EXEC, EV_CURRENT, PHDR_SIZE,
        PT_LOAD,
    };

    use super::*;

    fn build_nop_loop_elf() -> Vec<u8> {
        // Entry at 0x0010_0000: `j 0x0010_0000; nop`.
        let code: [u8; 8] = [
            0x00, 0x00, 0x04, 0x08, // j 0x0010_0000
            0x00, 0x00, 0x00, 0x00, // nop
        ];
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

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ps2emu-app-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn pictures_are_shown_as_late_as_the_slow_frames_need() {
        let frame = Duration::from_micros(16_683);
        let ms = Duration::from_millis;
        let mut clock = FrameClock::new(Instant::now());
        assert_eq!(clock.show_after(ms(9), frame), ms(9), "at once while the buffer fills");
        clock.filling = false;
        assert_eq!(clock.show_after(ms(12), frame), ms(12));
        let next = clock.show_after(ms(8), frame);
        assert!(next > ms(11) && next < ms(12));
        assert!(clock.show_after(ms(40), frame) < frame);
    }

    #[test]
    fn android_fills_the_buffer_with_frames_that_come_closer_together() {
        let (frame, t0) = (Duration::from_millis(16), Instant::now());
        let mut clock = FrameClock::new(t0);
        assert_eq!(clock.fill_evenly(t0, frame, -900.0, 800), Some(t0 + frame / 2));
        assert_eq!(clock.fill_evenly(t0 + frame, frame, 10.0, 800), Some(t0 + frame * 2));
        assert_eq!(clock.fill_evenly(t0, frame, -900.0, 800), None, "low, and not yet too low");
        let next = clock.fill_evenly(t0, frame, -1100.0, 800).expect("a refill");
        assert!(next > t0 + frame * 2 && next < t0 + frame * 3);
    }

    #[test]
    fn controls_axes_analog_settings_and_memory_tables_match_design_lock() {
        assert_eq!(BUTTONS.len(), 16);
        assert_eq!(AXES.len(), 4);
        assert_eq!(ANALOG, [3, 2, 0, 1, 7, 5, 4, 6, 8, 9, 10, 11]);
        assert_eq!(SETTINGS.len(), 11);
        assert_eq!(SETTINGS[0].name, "gpu");
        assert_eq!(SETTINGS[1].name, "render_scale");
        assert_eq!(SETTINGS[2].name, "fxaa");
        assert_eq!(SETTINGS[3].name, "anisotropy");
        assert_eq!(SETTINGS[4].name, "texture_filter");
        assert_eq!(SETTINGS[5].name, "deinterlace");
        assert_eq!(SETTINGS[6].name, "region");
        assert_eq!(SETTINGS[7].name, "disc_speed");
        assert_eq!(SETTINGS[8].name, "cpu");
        assert_eq!(SETTINGS[9].name, "port1_card");
        assert_eq!(SETTINGS[10].name, "port2_card");
        assert_eq!(MEMORY.len(), 5);
        assert_eq!(MEMORY[0].name, "ee_ram");
        assert_eq!(MEMORY[1].name, "scratchpad");
        assert_eq!(MEMORY[2].name, "iop_ram");
        assert_eq!(MEMORY[3].name, "vram");
        assert_eq!(MEMORY[4].name, "spu2_ram");
    }

    #[test]
    fn dualshock2_axis_scaling_and_button_mapping_match_ps2tek() {
        assert_eq!(scale_axis_x(0), 0x80);
        assert_eq!(scale_axis_y(0), 0x80);
        assert_eq!(scale_axis_x(i16::MAX), 0xFF);
        assert_eq!(scale_axis_x(-i16::MAX), 0x00);
        assert_eq!(scale_axis_y(i16::MAX), 0x00);
        assert_eq!(scale_axis_y(-i16::MAX), 0xFF);

        // Press Cross (bit 4) and Start (bit 15), set Right pressure (ANALOG[0] = bit 3) = 123.
        let mut pressure = [0u8; 16];
        pressure[0] = 123;
        let input = Input {
            buttons: (1 << 4) | (1 << 15),
            axes: [i16::MAX, i16::MAX, -i16::MAX, -i16::MAX],
            pressure,
        };
        let pad = input_to_pad(&input);
        assert_eq!(pad.buttons, !pad_buttons::CROSS & !pad_buttons::START);
        assert_eq!((pad.lx, pad.ly, pad.rx, pad.ry), (0xFF, 0x00, 0x00, 0xFF));
        assert_eq!(pad.pressures[0], 123); // Right analog pressure
        assert_eq!(pad.pressures[6], 0xFF); // Cross digital press -> full pressure
    }

    #[test]
    fn live_core_runs_produces_frame_preserves_memcard_and_shuts_down_cleanly() {
        let dir = temp_dir("live-core");
        let data_dir = dir.join("data");
        let elf = build_nop_loop_elf();
        let elf_path = dir.join("loop.elf");
        std::fs::write(&elf_path, &elf).expect("write test elf");

        // Pre-populate a valid 8 MB memory card on port 1 with a recognizable marker.
        let cards_dir = data_dir.join("cards");
        std::fs::create_dir_all(&cards_dir).expect("create cards dir");
        let mut card = vec![0xFFu8; CARD_BYTE_SIZE];
        card[0..4].copy_from_slice(b"MC01");
        std::fs::write(cards_dir.join("port1.sav"), &card).expect("write port1 card");

        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_cb = Arc::clone(&wakes);
        let waker = Waker::from_fn(move || {
            wakes_cb.fetch_add(1, Ordering::AcqRel);
        });

        let mut session =
            Session::open(CORE, &elf_path, &data_dir, false, &[], waker).expect("open ELF session");
        assert_eq!(session.pace(), Pace::Own);
        assert_eq!(session.id(), ps2_core::identify::sha1_hex(&elf));

        // Wait up to 15 seconds for the worker thread to produce its first frame.
        let deadline = Instant::now() + Duration::from_secs(15);
        while wakes.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(wakes.load(Ordering::Acquire) >= 1, "worker thread must wake host on first frame");

        // Pause cleanly and verify present() returns a picture once and then unchanged.
        session.console().run(false);
        let mut mem = Vec::new();
        let mut scratch = Vec::new();
        {
            let mut screen = Screen::in_memory(&mut mem, &mut scratch);
            session.console().present(&mut screen).expect("first present succeeds");
        }
        assert_eq!(mem.len(), 640 * 448 * 4);
        mem.clear();
        {
            let mut screen = Screen::in_memory(&mut mem, &mut scratch);
            session.console().present(&mut screen).expect("second present unchanged");
        }
        assert!(mem.is_empty(), "present() must leave screen untouched when no new frame is ready");

        // Verify savestate save/load succeeds and preserves memory card flash bytes.
        let saved = session.console().save().expect("save state");
        assert!(!saved.is_empty());
        session.console().load_state(&saved).expect("load state");
        let port1 = session.console_ref().card(0).expect("port 1 memory card attached");
        assert_eq!(port1.len(), CARD_BYTE_SIZE);
        assert_eq!(&port1[0..4], b"MC01");
        assert!(session.console_ref().card(1).is_none());

        // Verify memory inspection on ee_ram.
        let mut word = [0u8; 4];
        session.console().read_memory(0, 0x0010_0000, &mut word).expect("read ee_ram");
        assert_eq!(word, [0x00, 0x00, 0x04, 0x08]);

        session.console().turn_off();
        drop(session);

        // Corrupt card size must be rejected via Start::wrong_card without overwriting the file.
        std::fs::write(cards_dir.join("port1.sav"), b"too-short").expect("write corrupt card");
        let err = Session::open(CORE, &elf_path, &data_dir, false, &[], Waker::none())
            .map(|_| ())
            .unwrap_err();
        assert!(err.contains("port1.sav"), "unexpected card error: {err}");
        assert_eq!(std::fs::read(cards_dir.join("port1.sav")).expect("read back"), b"too-short");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn packaging_icons_and_logo_assets_are_valid() {
        // Linux icon (256x256 PNG) embedded via DESKTOP / ASSETS.
        assert!(ICON_PNG.len() > 24);
        assert_eq!(&ICON_PNG[0..8], b"\x89PNG\r\n\x1a\n");
        let w = u32::from_be_bytes(ICON_PNG[16..20].try_into().unwrap());
        let h = u32::from_be_bytes(ICON_PNG[20..24].try_into().unwrap());
        assert_eq!((w, h), (256, 256));

        // Android adaptive icon (432x432 PNG) and plate background hex.
        let android_png = include_bytes!("../../../packaging/android/icon.png");
        assert_eq!(&android_png[0..8], b"\x89PNG\r\n\x1a\n");
        let aw = u32::from_be_bytes(android_png[16..20].try_into().unwrap());
        let ah = u32::from_be_bytes(android_png[20..24].try_into().unwrap());
        assert_eq!((aw, ah), (432, 432));
        let android_bg = include_str!("../../../packaging/android/background").trim();
        assert_eq!(android_bg, "#0A0E16");

        // Logo SVGs follow guides/logos.md (shared emu path, aria-label).
        let text_svg = include_str!("../../../assets/logo/ps2emu-text.svg");
        let icon_svg = include_str!("../../../assets/logo/ps2emu-icon.svg");
        let mark_svg = include_str!("../../../assets/logo/ps2emu-mark.svg");
        assert!(text_svg.contains("aria-label=\"ps2emu\""));
        assert!(text_svg.contains("M135.36 79.44L135.36 54.91L144.01 46.17"));
        assert!(icon_svg.contains("viewBox=\"0 0 120 120\""));
        assert!(mark_svg.contains("aria-label=\"ps2emu\""));
    }

    fn build_minimal_iso() -> Vec<u8> {
        let total_sectors: u32 = 24;
        let mut iso = vec![0u8; total_sectors as usize * forge_disc::DVD_SECTOR];
        let pvd = &mut iso[16 * forge_disc::DVD_SECTOR..17 * forge_disc::DVD_SECTOR];
        pvd[0] = 0x01;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[6] = 0x01;
        pvd[80..84].copy_from_slice(&total_sectors.to_le_bytes());
        pvd[84..88].copy_from_slice(&total_sectors.to_be_bytes());
        pvd[128..130].copy_from_slice(&(forge_disc::DVD_SECTOR as u16).to_le_bytes());
        pvd[130..132].copy_from_slice(&(forge_disc::DVD_SECTOR as u16).to_be_bytes());
        let term = &mut iso[17 * forge_disc::DVD_SECTOR..18 * forge_disc::DVD_SECTOR];
        term[0] = 0xFF;
        term[1..6].copy_from_slice(b"CD001");
        term[6] = 0x01;
        iso
    }

    #[test]
    fn readout_display_uses_pcrtc_dispfb1_display1_and_pmode_en1() {
        use ps2_gs::Privileged;
        use ps2_gs::vram::{Psm, write_pixel_raw};

        let mut machine = Machine::new(PowerOn::default(), false);
        // Write a bright pixel into non-zero VRAM page 70 (stride 2 blocks = 128 px).
        write_pixel_raw(&mut machine.gs.vram, 70 * 32, 2, Psm::Ct32, 15, 12, 0x8056_3412);

        // Program PCRTC circuit 1: PMODE.EN1=1, DISPFB1 FBP=70 FBW=2 PSM=Ct32,
        // DISPLAY1 MAGH=3 DW=511 DH=127 -> 128x128.
        let dispfb1 = 70u64 | (2u64 << 9);
        let display1 = (3u64 << 23) | (511u64 << 32) | (127u64 << 44);
        machine.gs.set_privileged_reg(Privileged::Pmode, 0x1);
        machine.gs.set_privileged_reg(Privileged::Dispfb1, dispfb1);
        machine.gs.set_privileged_reg(Privileged::Display1, display1);

        let mut rgba = vec![0u8; MAX_FRAME_BYTES];
        let (w, h, len) = readout_display(&mut machine, &mut rgba);
        assert_eq!((w, h, len), (128, 128, 128 * 128 * 4));
        let hit = (12 * 128 + 15) * 4;
        assert_eq!(&rgba[hit..hit + 4], &[0x12, 0x34, 0x56, 0xFF]);
        assert_eq!(&rgba[0..4], &[0x00, 0x00, 0x00, 0xFF]);
    }

    #[test]
    fn readout_display_line_doubles_interlaced_frame_mode() {
        use ps2_gs::Privileged;
        use ps2_gs::vram::{Psm, write_fb_rgba32};

        let mut machine = Machine::new(PowerOn::default(), false);
        // PMODE: EN2 = 1; SMODE2: INT = 1, FFMD = 1 (interlaced FRAME mode).
        machine.gs.set_privileged_reg(Privileged::Pmode, 0x62);
        machine.gs.set_privileged_reg(Privileged::Smode2, 0x3);
        // DISPFB2: FBP = 0x8C, FBW = 10 (640px), PSM = PSMCT24 (1).
        machine.gs.set_privileged_reg(Privileged::Dispfb2, 0x948C);
        // DISPLAY2: MAGH = 3 (4x), MAGV = 0 (1x), DW = 0x9FF (640px), DH = 0x1BF (448px).
        machine.gs.set_privileged_reg(Privileged::Display2, 0x001B_F9FF_0183_7284);

        write_fb_rgba32(&mut machine.gs.vram, 0x8C * 32, 10, Psm::Ct24, 10, 100, 0x0033_2211);
        let mut rgba = vec![0u8; MAX_FRAME_BYTES];
        let (w, h, len) = readout_display(&mut machine, &mut rgba);
        assert_eq!((w, h, len), (640, 448, 640 * 448 * 4));
        // `odd_field == false` places field row 100 on even display scanline 200
        // and linearly interpolates missing odd scanlines 199 and 201.
        let exact_off = (200 * 640 + 10) * 4;
        assert_eq!(&rgba[exact_off..exact_off + 4], &[0x11, 0x22, 0x33, 0xFF]);
        for interp_row in [199usize, 201] {
            let off = (interp_row * 640 + 10) * 4;
            assert_eq!(&rgba[off..off + 4], &[0x09, 0x11, 0x1A, 0xFF]);
        }
        // `odd_field == true` places field row 100 on odd display scanline 201.
        machine.gs.odd_field = true;
        let (w2, h2, len2) = readout_display(&mut machine, &mut rgba);
        assert_eq!((w2, h2, len2), (640, 448, 640 * 448 * 4));
        let odd_off = (201 * 640 + 10) * 4;
        assert_eq!(&rgba[odd_off..odd_off + 4], &[0x11, 0x22, 0x33, 0xFF]);
    }

    #[test]
    fn boot_machine_uses_bios_for_discs_and_preserves_standalone_elf_sideload() {
        let elf = build_nop_loop_elf();
        let disc = Disc::from_iso_bytes(build_minimal_iso()).expect("valid minimal iso");

        let mut machine = Machine::new(PowerOn::default(), false);
        machine.sio2.pads[0] = Pad::dualshock2();
        machine.sio2.memcards[0] = MemcardState::standard_8mb();
        let mut card = vec![0xFFu8; CARD_BYTE_SIZE];
        card[0..4].copy_from_slice(b"MC01");
        machine.sio2.memcard_data[0] = card;
        machine.attach_disc(disc);

        // Disc boot runs through load_elf_with_bios while preserving disc, pad, and memcard.
        boot_machine(&mut machine, Some(&elf), true).expect("disc boots with ps2-bios");
        assert_eq!(machine.pc(), 0x0010_0000);
        assert!(machine.now > 0);
        assert_eq!(machine.sif.smflg & 0x0007_0000, 0x0007_0000);
        assert_eq!(machine.ee.cop0.status, 0x7003_0C01);
        assert_ne!(machine.cdvd.disc_type, 0);
        assert!(machine.sio2.pads[0].connected);
        assert_eq!(&machine.sio2.memcard_data[0][0..4], b"MC01");

        // Standalone ELF keeps direct sideloading with built-in EE kernel overlay.
        boot_machine(&mut machine, Some(&elf), false).expect("standalone elf sideloads");
        assert_eq!(machine.pc(), 0x0010_0000);
        assert_eq!(machine.now, 0);
        assert_eq!(machine.sif.smflg, 0);
        assert_ne!(machine.ee.cop0.status, 0x7003_0C01);

        // Disc without ELF resets cleanly to BIOS entry at BFC00000h.
        boot_machine(&mut machine, None, true).expect("disc without elf resets to bios");
        assert_eq!(machine.pc(), 0xBFC0_0000);
        assert_eq!(machine.now, 0);
    }

    #[test]
    fn advance_frame_deadline_paces_steadily_and_clamps_hitches() {
        let frame = Duration::from_micros(16_683);
        let t0 = Instant::now();

        // Fast frame (10 ms): returns remaining sleep time (~6.683 ms).
        let mut deadline = t0;
        let rem = advance_frame_deadline(&mut deadline, t0 + Duration::from_millis(10), frame);
        assert_eq!(rem, Some(Duration::from_micros(6_683)));
        assert_eq!(deadline, t0 + frame);

        // Small overrun (2 ms <= frame/4): carries debt so the next fast frame
        // re-locks onto the exact 59.94 Hz grid for audio sync.
        let mut deadline = t0;
        let t1 = t0 + frame + Duration::from_millis(2);
        assert_eq!(advance_frame_deadline(&mut deadline, t1, frame), None);
        assert_eq!(deadline, t0 + frame);
        let t2 = t1 + Duration::from_millis(12);
        let rem2 = advance_frame_deadline(&mut deadline, t2, frame);
        assert_eq!(rem2, Some(frame - Duration::from_millis(14)));

        // Large hitch (25 ms overrun > frame/4): resets deadline to `now` so
        // the following light frame sleeps cleanly instead of bursting.
        let mut deadline = t0;
        let hitch_now = t0 + frame + Duration::from_millis(25);
        assert_eq!(advance_frame_deadline(&mut deadline, hitch_now, frame), None);
        assert_eq!(deadline, hitch_now);
        let next_now = hitch_now + Duration::from_millis(10);
        let rem_after_hitch = advance_frame_deadline(&mut deadline, next_now, frame);
        assert_eq!(rem_after_hitch, Some(frame - Duration::from_millis(10)));
    }

    #[test]
    fn audio_pace_target_computes_safe_cushion_across_periods_and_capacities() {
        // Standard Linux PipeWire/PulseAudio 512-frame period, NTSC 800 frames/f -> 2112 frames (~44 ms).
        assert_eq!(audio_pace_target(512, 16_384, 800), 2112);
        // PAL 960 frames/f -> 2432 frames (~50.7 ms).
        assert_eq!(audio_pace_target(512, 16_384, 960), 2432);
        // Small 256-frame period still keeps at least AUDIO_PACE_MIN_TARGET (2000 frames).
        assert_eq!(audio_pace_target(256, 16_384, 800), 2000);
        // Large 1024-frame period keeps 2 frames above period -> 2624 frames.
        assert_eq!(audio_pace_target(1024, 16_384, 800), 2624);
        // Small ring capacity clamps cleanly without overflowing.
        assert_eq!(audio_pace_target(512, 1024, 800), 512);
        assert_eq!(audio_pace_target(512, 0, 800), 0);
    }

    /// Runs [`FrameClock`] against a device whose clock is off by `error`, with frames that take
    /// 6 to 13 ms and one of `slow` ms. Returns the lengths of the frames after the first 300,
    /// in ms, and how often the device found too little sound after them.
    fn frames_on_the_clock(period: usize, error: f64, slow: u64) -> (Vec<f64>, u32) {
        const SAMPLES: usize = 801;
        let frame = Duration::from_secs_f64(1.0 / 59.94);
        let target = audio_pace_target(period, 8192, SAMPLES);
        let device = Duration::from_secs_f64(period as f64 / 48_000.0 * (1.0 + error));
        let start = Instant::now();
        let mut clock = FrameClock::new(start);
        let (mut now, mut drained, mut queued) = (start, start, 0usize);
        let (mut lengths, mut silent) = (Vec::new(), 0);
        for n in 0..6000u64 {
            let began = now;
            let work = if n == 3000 { slow } else { 6 + n * 7 % 8 };
            now += Duration::from_millis(work);
            let mut take = |until: Instant, queued: &mut usize| {
                while drained + device <= until {
                    drained += device;
                    silent += u32::from(*queued < period && n > 300);
                    *queued = queued.saturating_sub(period);
                }
                until - drained
            };
            let since = take(now, &mut queued);
            queued += SAMPLES;
            let next = clock.after_frame(now, frame, queued, since, [period, target, SAMPLES]);
            if next > now {
                now = next;
                take(now, &mut queued);
            }
            if n > 300 {
                lengths.push((now - began).as_secs_f64() * 1000.0);
            }
        }
        (lengths, silent)
    }

    #[test]
    fn frames_start_evenly_whatever_the_sound_device_takes_at_once() {
        for period in [256, 512, 1024] {
            for error in [-0.002, 0.0, 0.002] {
                let (lengths, silent) = frames_on_the_clock(period, error, 10);
                assert_eq!(silent, 0, "period {period}, error {error}");
                for ms in lengths {
                    assert!((ms - 16.683).abs() < 0.2, "{ms} ms, period {period}, error {error}");
                }
            }
        }
    }

    #[test]
    fn one_slow_frame_does_not_leave_the_clock_uneven() {
        let (lengths, _) = frames_on_the_clock(512, 0.0, 45);
        let off = lengths.iter().filter(|ms| (*ms - 16.683).abs() > 0.2).count();
        assert!(off <= 8, "{off} frames were off");
    }

    #[test]
    fn live_core_audio_clock_pacing_registers_on_drained_and_paces_to_target() {
        use forge_app::standalone::SoundSink;

        struct MockAudioSink {
            queued: AtomicUsize,
            pushed_frames: AtomicUsize,
            period: usize,
            capacity: usize,
            cb: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
        }
        impl MockAudioSink {
            fn drain(&self, frames: usize) {
                let mut cur = self.queued.load(Ordering::Acquire);
                loop {
                    let next = cur.saturating_sub(frames);
                    match self.queued.compare_exchange_weak(
                        cur,
                        next,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(actual) => cur = actual,
                    }
                }
                if let Some(cb) = self.cb.lock().unwrap().clone() {
                    cb();
                }
            }
        }
        impl SoundSink for MockAudioSink {
            fn push(&self, samples: &[i16]) {
                let frames = samples.len() / 2;
                self.pushed_frames.fetch_add(frames, Ordering::AcqRel);
                self.queued.fetch_add(frames, Ordering::AcqRel);
            }
            fn queued(&self) -> usize {
                self.queued.load(Ordering::Acquire)
            }
            fn period(&self) -> usize {
                self.period
            }
            fn capacity(&self) -> usize {
                self.capacity
            }
            fn on_drained(&self, drained: Arc<dyn Fn() + Send + Sync>) {
                *self.cb.lock().unwrap() = Some(drained);
            }
        }

        let dir = temp_dir("audio-pace");
        let data_dir = dir.join("data");
        let elf_path = dir.join("loop.elf");
        std::fs::write(&elf_path, build_nop_loop_elf()).expect("write test elf");

        let sink = Arc::new(MockAudioSink {
            queued: AtomicUsize::new(0),
            pushed_frames: AtomicUsize::new(0),
            period: 512,
            capacity: 16_384,
            cb: Mutex::new(None),
        });
        let mut session =
            Session::open(CORE, &elf_path, &data_dir, false, &[], Waker::none()).expect("open");
        session.console().sound_feed(SoundFeed::from_sink(Arc::clone(&sink) as Arc<dyn SoundSink>));

        // Wait for the worker to register `on_drained` and prime the ring to target (>= 2112).
        let deadline = Instant::now() + Duration::from_secs(10);
        while (sink.cb.lock().unwrap().is_none() || sink.queued() < 2000)
            && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(sink.cb.lock().unwrap().is_some(), "worker must register on_drained callback");
        let primed = sink.pushed_frames.load(Ordering::Acquire);
        assert!(primed >= 2000, "worker must prime audio ring to target cushion, got {primed}");

        // Draining below target via `on_drained` must wake the worker and produce more audio.
        sink.drain(sink.queued());
        let wake_deadline = Instant::now() + Duration::from_secs(5);
        while sink.pushed_frames.load(Ordering::Acquire) == primed && Instant::now() < wake_deadline
        {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            sink.pushed_frames.load(Ordering::Acquire) > primed,
            "on_drained wakeup must resume frame production immediately"
        );

        session.console().turn_off();
        drop(session);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn live_core_present_uses_screen_share_when_host_accepts_and_falls_back_cleanly() {
        use forge_app::screen::{ScreenHost, Sharing};

        let Ok(vk_probe) = VulkanGsBackend::new(GsRenderConfig::default()) else {
            return;
        };
        if !vk_probe.supports_sharing() {
            return;
        }
        let dev_uuid = vk_probe.device_uuid();
        let drv_uuid = vk_probe.driver_uuid();
        drop(vk_probe);

        struct MockHost {
            sharing: Option<Sharing>,
            imported_counts: Vec<usize>,
            shown_shared: Vec<SharedPicture>,
            fail_shared: bool,
            pixels: Vec<u8>,
            pixel_calls: usize,
        }
        impl ScreenHost for MockHost {
            fn map_pixels(&mut self, width: u32, height: u32) -> &mut [u8] {
                self.pixel_calls += 1;
                self.pixels.resize(width as usize * height as usize * 4, 0);
                &mut self.pixels
            }
            fn sharing(&self) -> Option<Sharing> {
                self.sharing.clone()
            }
            fn share(&mut self, buffers: Vec<SharedBuffer>) -> Result<(), String> {
                self.imported_counts.push(buffers.len());
                Ok(())
            }
            fn shared(&mut self, picture: SharedPicture) -> Result<(), String> {
                if self.fail_shared {
                    return Err("simulated share failure".into());
                }
                self.shown_shared.push(picture);
                Ok(())
            }
        }

        let dir = temp_dir("screen-share");
        let data_dir = dir.join("data");
        let elf_path = dir.join("loop.elf");
        std::fs::write(&elf_path, build_nop_loop_elf()).expect("write test elf");

        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_cb = Arc::clone(&wakes);
        let waker = Waker::from_fn(move || {
            wakes_cb.fetch_add(1, Ordering::AcqRel);
        });
        let mut session =
            Session::open(CORE, &elf_path, &data_dir, false, &[], waker).expect("open session");

        let mut host = MockHost {
            sharing: Some(Sharing { devices: vec![dev_uuid], driver: drv_uuid }),
            imported_counts: Vec::new(),
            shown_shared: Vec::new(),
            fail_shared: false,
            pixels: Vec::new(),
            pixel_calls: 0,
        };
        let mut mem = Vec::new();
        let mut scratch = Vec::new();

        // The app asks for a picture before it has a window.
        {
            let (mut memory, mut scratch) = (Vec::new(), Vec::new());
            let mut screen = Screen::in_memory(&mut memory, &mut scratch);
            session.console().present(&mut screen).expect("present without a window");
        }

        // The first present with a window that can share enables it.
        {
            let mut screen = Screen::with_host(&mut host, &mut mem, &mut scratch);
            session.console().present(&mut screen).expect("probe present");
        }

        // Wait up to 10s for the worker to publish a 1x shared frame and present it.
        let deadline = Instant::now() + Duration::from_secs(10);
        while host.shown_shared.is_empty() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
            let mut screen = Screen::with_host(&mut host, &mut mem, &mut scratch);
            session.console().present(&mut screen).expect("shared 1x present");
        }
        assert_eq!(host.imported_counts.len(), 1, "must import shared buffers once at 1x");
        let ring_slots = host.imported_counts[0];
        assert!((3..=4).contains(&ring_slots), "expected 3 or 4 ring slots, got {ring_slots}");
        assert!(!host.shown_shared.is_empty(), "must present at least one shared picture");
        assert_eq!(host.shown_shared[0].size, (640, 448));

        // Hot-switch render_scale 1x -> 2x while sharing is active: ring must
        // re-export larger buffers and present a 1280x896 shared picture.
        session.console().run(false);
        session.console().set(SETTING_RENDER_SCALE, 1);
        session.console().run(true);
        let scale_deadline = Instant::now() + Duration::from_secs(10);
        while !host.shown_shared.iter().any(|p| p.size == (1280, 896))
            && Instant::now() < scale_deadline
        {
            thread::sleep(Duration::from_millis(5));
            let mut screen = Screen::with_host(&mut host, &mut mem, &mut scratch);
            session.console().present(&mut screen).expect("shared 2x present");
        }
        assert_eq!(
            host.imported_counts,
            vec![ring_slots, ring_slots],
            "1x -> 2x must re-import shared ring buffers"
        );
        assert!(
            host.shown_shared.iter().any(|p| p.size == (1280, 896)),
            "must present 2x (1280x896) shared picture after scale switch"
        );

        // Pause and soft-reset while sharing remains active: must present a
        // fresh `Screen::shared` picture without calling `Screen::pixels`
        // (which would release `held_shared_id` without signaling its external
        // Vulkan `released` semaphore).
        session.console().run(false);
        let shared_before_reset = host.shown_shared.len();
        let pixels_before_shared_reset = host.pixel_calls;
        assert!(session.console().reset());
        {
            let mut screen = Screen::with_host(&mut host, &mut mem, &mut scratch);
            session.console().present(&mut screen).expect("post-shared-reset present");
        }
        assert!(
            host.shown_shared.len() > shared_before_reset,
            "soft reset while sharing is active must present via Screen::shared"
        );
        assert_eq!(
            host.pixel_calls, pixels_before_shared_reset,
            "soft reset while sharing is active must not call Screen::pixels"
        );

        // Now withdraw sharing and verify fallback to Screen::pixels cleanly.
        assert!(session.console().reset());
        host.sharing = None;
        let pixels_before = host.pixel_calls;
        {
            let mut screen = Screen::with_host(&mut host, &mut mem, &mut scratch);
            session.console().present(&mut screen).expect("post-reset fallback present");
        }
        assert!(
            host.pixel_calls > pixels_before,
            "reset + non-sharing host must present via Screen::pixels cleanly"
        );

        session.console().run(true);
        let pixels_after_reset = host.pixel_calls;
        let fallback_deadline = Instant::now() + Duration::from_secs(10);
        while host.pixel_calls == pixels_after_reset && Instant::now() < fallback_deadline {
            thread::sleep(Duration::from_millis(5));
            let mut screen = Screen::with_host(&mut host, &mut mem, &mut scratch);
            session.console().present(&mut screen).expect("fallback present");
        }
        assert!(
            host.pixel_calls > pixels_after_reset,
            "worker must continue presenting via Screen::pixels after sharing fallback"
        );

        session.console().turn_off();
        drop(session);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn live_core_dmabuf_ring_survives_soft_reset_and_power_cycle_without_cpu_pixels_or_id_collision()
     {
        use forge_app::screen::ScreenHost;
        use forge_app::standalone::SoundSink;

        let Ok(vk_probe) = VulkanGsBackend::new(GsRenderConfig::default()) else {
            return;
        };
        if !vk_probe.supports_dmabuf() {
            return;
        }
        drop(vk_probe);

        struct DmabufMockHost {
            dmabuf_pushes: Vec<(u64, (u32, u32))>,
            dmabuf_waits: Vec<u64>,
            pixel_calls: usize,
            pixels: Vec<u8>,
        }
        impl ScreenHost for DmabufMockHost {
            fn map_pixels(&mut self, width: u32, height: u32) -> &mut [u8] {
                self.pixel_calls += 1;
                self.pixels.resize(width as usize * height as usize * 4, 0);
                &mut self.pixels
            }
            fn accepts_dmabuf(&self) -> bool {
                true
            }
            fn accepts_dmabuf_ring(&self) -> bool {
                true
            }
            fn dmabuf_push(&mut self, id: u64, picture: DmabufPicture) -> Result<(), String> {
                self.dmabuf_pushes.push((id, picture.size));
                Ok(())
            }
            fn dmabuf_wait(&mut self, id: u64) {
                self.dmabuf_waits.push(id);
            }
        }
        struct CountingSink {
            frames: AtomicUsize,
        }
        impl SoundSink for CountingSink {
            fn push(&self, samples: &[i16]) {
                self.frames.fetch_add(samples.len() / 2, Ordering::Relaxed);
            }
            fn queued(&self) -> usize {
                0
            }
            fn period(&self) -> usize {
                512
            }
            fn capacity(&self) -> usize {
                16_384
            }
            fn on_drained(&self, _drained: Arc<dyn Fn() + Send + Sync>) {}
        }

        let dir = temp_dir("dmabuf-reset-cycle");
        let data_dir = dir.join("data");
        let elf_path = dir.join("loop.elf");
        std::fs::write(&elf_path, build_nop_loop_elf()).expect("write test elf");

        let sink = Arc::new(CountingSink { frames: AtomicUsize::new(0) });
        let mut session =
            Session::open(CORE, &elf_path, &data_dir, false, &[], Waker::none()).expect("open");
        session.console().sound_feed(SoundFeed::from_sink(Arc::clone(&sink) as Arc<dyn SoundSink>));
        let mut host = DmabufMockHost {
            dmabuf_pushes: Vec::new(),
            dmabuf_waits: Vec::new(),
            pixel_calls: 0,
            pixels: Vec::new(),
        };
        let (mut mem, mut scratch) = (Vec::new(), Vec::new());

        let t0 = Instant::now();
        while host.dmabuf_pushes.len() < 10 && t0.elapsed() < Duration::from_secs(10) {
            let mut screen = Screen::with_host(&mut host, &mut mem, &mut scratch);
            session.console().present(&mut screen).expect("initial dmabuf present");
            thread::sleep(Duration::from_millis(2));
        }
        assert!(host.dmabuf_pushes.len() >= 10, "initial boot must deliver DMA-BUF frames");
        assert_eq!(host.pixel_calls, 0, "DMA-BUF host must never receive CPU screen.pixels()");
        assert!(sink.frames.load(Ordering::Relaxed) > 1000, "initial boot must push audio");
        let mut prev_max_id = host.dmabuf_pushes.iter().map(|&(id, _)| id).max().unwrap_or(0);

        // Soft reset while DMA-BUF ring is active.
        assert!(session.console().reset());
        host.dmabuf_pushes.clear();
        sink.frames.store(0, Ordering::Relaxed);
        let t1 = Instant::now();
        while host.dmabuf_pushes.len() < 10 && t1.elapsed() < Duration::from_secs(10) {
            let mut screen = Screen::with_host(&mut host, &mut mem, &mut scratch);
            session.console().present(&mut screen).expect("post-soft-reset present");
            thread::sleep(Duration::from_millis(2));
        }
        assert!(host.dmabuf_pushes.len() >= 10, "soft reset must resume DMA-BUF frames");
        assert_eq!(host.pixel_calls, 0, "soft reset must not invoke screen.pixels() on DMA-BUF");
        assert!(sink.frames.load(Ordering::Relaxed) > 1000, "soft reset must keep pushing audio");
        prev_max_id =
            prev_max_id.max(host.dmabuf_pushes.iter().map(|&(id, _)| id).max().unwrap_or(0));

        // Power cycle twice in the same process: slot IDs must stay unique and audio/video flow.
        for cycle in 1..=2 {
            session.power_cycle().expect("power cycle");
            sink.frames.store(0, Ordering::Relaxed);
            session
                .console()
                .sound_feed(SoundFeed::from_sink(Arc::clone(&sink) as Arc<dyn SoundSink>));
            host.dmabuf_pushes.clear();
            let tc = Instant::now();
            while host.dmabuf_pushes.len() < 10 && tc.elapsed() < Duration::from_secs(10) {
                let mut screen = Screen::with_host(&mut host, &mut mem, &mut scratch);
                session.console().present(&mut screen).expect("post-power-cycle present");
                thread::sleep(Duration::from_millis(2));
            }
            assert!(host.dmabuf_pushes.len() >= 10, "power cycle {cycle} must deliver DMA-BUF");
            assert_eq!(
                host.pixel_calls, 0,
                "power cycle {cycle} must not invoke screen.pixels() on DMA-BUF"
            );
            let min_id = host.dmabuf_pushes.iter().map(|&(id, _)| id).min().unwrap();
            assert!(
                min_id > prev_max_id,
                "power cycle {cycle} slot ID {min_id} collided with previous max {prev_max_id}"
            );
            assert!(
                sink.frames.load(Ordering::Relaxed) > 1000,
                "power cycle {cycle} must push audio"
            );
            prev_max_id = host.dmabuf_pushes.iter().map(|&(id, _)| id).max().unwrap();
        }

        session.console().turn_off();
        drop(session);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frame_clock_resets_show_after_on_fill_and_absorbs_alternating_heavy_light_frames() {
        let frame = Duration::from_secs_f64(1.0 / 59.94);
        let ms = Duration::from_millis;

        // Entering `filling` resets a latched `show_after` so fast recovery frames do not sleep.
        let t0 = Instant::now();
        let mut clock = FrameClock::new(t0);
        clock.filling = false;
        assert!(clock.show_after(ms(24), frame) > ms(14));
        let _ = clock.after_frame(t0 + ms(24), frame, 1000, Duration::ZERO, [512, 2112, 800]);
        assert!(clock.filling);
        assert_eq!(clock.show_after, Duration::ZERO);

        // Alternating 24 ms / 9 ms frames (average 16.5 ms < 16.683 ms) must sustain zero
        // audio underruns across both 512-frame and 960-frame audio device periods.
        for period in [512usize, 960] {
            const SAMPLES: usize = 800;
            let target = audio_pace_target(period, 16_384, SAMPLES);
            let device = Duration::from_secs_f64(period as f64 / 48_000.0);
            let start = Instant::now();
            let mut clock = FrameClock::new(start);
            let (mut now, mut drained, mut queued) = (start, start, 0usize);
            let mut underruns = 0u32;

            for i in 0..900u64 {
                let began = now;
                let work = if i % 2 == 0 { ms(24) } else { ms(9) };
                now += work;
                let mut take = |until: Instant, queued: &mut usize| {
                    while drained + device <= until {
                        drained += device;
                        if i > 30 && *queued < period {
                            underruns += 1;
                        }
                        *queued = queued.saturating_sub(period);
                    }
                    until - drained
                };
                let _ = take(now, &mut queued);
                queued += SAMPLES;
                if !clock.filling && queued >= target {
                    let show = began + clock.show_after(now - began, frame);
                    if show > now {
                        now = show;
                        let _ = take(now, &mut queued);
                    }
                }
                let since = take(now, &mut queued);
                let next = clock.after_frame(now, frame, queued, since, [period, target, SAMPLES]);
                if next > now {
                    now = next;
                    let _ = take(now, &mut queued);
                }
            }
            assert_eq!(
                underruns, 0,
                "alternating 24ms/9ms frames must not starve audio for period {period}"
            );
        }
    }
}
