//! Runs `ps2-core` without a window, for developers: sideloads an ELF32
//! little-endian MIPS executable straight into EE main RAM (no BIOS needed),
//! runs the core headless for N frames or until a target PC, and implements the
//! `run`, `verify`, `core`, and `reload` commands that forge's `tools/builds.py`
//! uses (`docs/development.md`).
#![forbid(unsafe_code)]

#[cfg(feature = "firmware")]
mod compare;

use std::ffi::OsStr;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use forge_disc::Disc;
use ps2_core::elf;
use ps2_core::identify::{identify_disc, read_disc_file};
use ps2_core::{
    CpuMode, DEFAULT_SIDELOAD_SP, IopTtyRing, KPUTCHAR_CAP, Machine, MachineObserver, PowerOn,
    RunOptions, RunSummary, Settings, StepObserver, StopReason, VideoStandard,
};
use ps2_gs::{GsDeinterlaceMode, GsRenderConfig, GsTextureFilter};
use ps2_gs_vk::VulkanGsBackend;
use ps2_sio2::memcard::{MemcardState, Superblock};
use ps2_sio2::pad::{Pad, buttons as pad_buttons};
use ps2_types::Cycle;

const DEFAULT_FRAMES: usize = 60;
const DEFAULT_UNTIL_PC_FRAMES: usize = 600;
const EE_COMMON_VECTOR: u32 = 0x8000_0180;
const EXC_CODE_SYSCALL: u32 = 8;
const DEFAULT_IOP_SIF1_RECV_ADDR: u32 = 0x0000_3000;
const SIF_CMD_RESET: u32 = 0x8000_0003;
const SIF_CMD_RPC_BIND: u32 = 0x8000_0009;
const SIF_CMD_RPC_CALL: u32 = 0x8000_000A;
const TRACE_SYSCALLS_LINE_CAP: usize = 512;

const USAGE: &str = "\
usage: ps2emu-dev COMMAND ELF [options]

  run      runs the ELF headless and ends with a JSON line containing frames, cycles,
           pc, stop, us (CPU microseconds per frame) and ram (hash of EE main RAM)
  verify   hashes of each frame's memory, picture, sound and state, 8 bytes each, to --out
  core     8-byte hash of each frame's program-visible memory and state, to --out; with
           --headless it has to match without
  reload   loads states in the middle, after running another instance ahead, and compares
           what follows
  info     parses the ELF and prints its entry point and PT_LOAD segments

forge's tools/builds.py uses run, verify, core and reload to compare two builds. verify, core and
reload draw in software from power-on, and refuse the options that they do not use.

  --frames N            number of frames to run (default 60, or 600 with --until-pc)
  --until-pc HEX        `run`: stop as soon as the EE PC equals HEX (alias: --stop-pc)
  --until-word HEX:HEX  `run`: stop after the first frame that leaves VALUE in the word of EE RAM
                        at ADDR (ADDR:VALUE), and fail when none does
  --dump-ram PATH       `run`: write EE main RAM to PATH at the end
  --max-cycles N        `run`: stop after at most N EE cycles (alias: --cycles)
  --out FILE            `verify` and `core`: output path for per-frame hashes
  --pal                 use PAL timing (312 lines) instead of NTSC (262 lines)
  --headless            disable host picture/sound rendering
  --times N             `run`: repeat this many times (default 1)
  --ram-fill BYTE       power-on RAM fill byte, decimal or 0x hex (default 0)
  --seed N              power-on deterministic seed (default 0)
  --sp HEX              initial EE $sp for ELF sideloading (default 0x02000000)
  --regs                `run`: print final EE PC and GPR summary to stderr
  --dump-addr HEX:LEN   `run`: hex-dump LEN bytes of EE RAM or scratchpad at HEX to stderr
  --kputchar            `run`: print bytes written to KPUTCHAR (0x1000F180) and IOP TTY to stderr
  --bios                `run`: boot built-in ps2-bios before loading the ELF (alias: --with-bios)
  --irx                 `run`: load and execute an IOP .irx module under built-in ps2-bios
                        (auto-enabled when the input file has a .irx extension)
  --trace-syscalls      `run`: log EE SYSCALL entries and SIF1 BIND/CALL packets to stderr
  --trace-sif           `run`: log SIF1 RESET/BIND/CALL packets to stderr (without syscall spam)
  --dump-frame PATH     `run`: write the final displayed frame to PATH: every pixel as it is
                        when it ends in .ppm, as JPEG when it ends in .jpg or .jpeg. With
                        --diag-last, {f} in PATH stands for the frame's number
  --dump-audio PATH     `run`: write drained stereo SPU2 audio as 48 kHz WAV to PATH
  --load-state PATH     `run`: load a ps2emu savestate before running frames
  --load-after N        `run`: play N frames first and load the state of --load-state into the
                        same machine, as the app does. The run after it is the same as without
  --play-from PATH      `run`: the savestate that --load-after plays, instead of from power-on
  --save-state PATH     `run`: save a ps2emu savestate after running frames
  --slice N             `run`: override processor slice length in EE cycles
  --cpu MODE            EE CPU backend: auto, jit (default), or interpreter
  --gfx MODE            `run`: how the recompilers' VIF1, VU1 and GIF run: threaded (default),
                        inline (same times, no thread) or lockstep (with the DMAC)
  --gpu MODE            GS renderer: software (default) or vulkan
  --scale N             Vulkan internal resolution multiplier 1..8 (default 1)
  --fxaa                enable Vulkan FXAA anti-aliasing
  --aniso N             Vulkan anisotropic filtering 1, 2, 4, 8, or 16 (default 1)
  --filter MODE         Vulkan texture filter: native, bilinear, or nearest
  --deinterlace MODE    Vulkan deinterlace mode: bob, blend, or weave
  --memcard             attach a formatted 8 MB PS2 memory card in port 1
  --memcard-file PATH   attach an existing 8 MB PS2 memory card image in port 1
  --press F:BTN:LEN     hold pad 1 button BTN starting at frame F for LEN frames
  --diag-last N         print per-frame GS/SPU2/timing diagnostics for the last N frames

When built with `--features firmware`, two extra commands compare a local BIOS dump against
built-in `ps2-bios` at the boundary:
  compare               per-call boundary comparison (uses 4 KiB dirty-page tracking; supports
                        --firmware PATH, --load-fw-state PATH, --save-fw-state PATH,
                        --max-calls-per-entry N [default 128; 0 = unlimited], --detail N, --only HEX)
  boundary-diff         full-run black-box boundary trace/diff (counts EE user-RAM syscalls by
                        default at JIT speed; pass --trace-syscalls for return values and
                        per-tick IOP events, or --no-count-syscalls to skip syscall counting)

It ends with status 3 when the core refuses the ELF.
";

/// The options of `verify`, `core` and `reload`.
const HASH_OPTIONS: [&str; 8] =
    ["--frames", "--out", "--pal", "--headless", "--ram-fill", "--seed", "--sp", "--cpu"];

/// How `--dump-frame` writes a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PictureFormat {
    Ppm,
    Jpeg,
}

impl PictureFormat {
    fn of(path: &str) -> Result<Self, String> {
        let ending = Path::new(path).extension().and_then(OsStr::to_str).unwrap_or("");
        match ending.to_ascii_lowercase().as_str() {
            "ppm" => Ok(Self::Ppm),
            "jpg" | "jpeg" => Ok(Self::Jpeg),
            _ => Err(format!("--dump-frame {path}: the name has to end in .ppm, .jpg or .jpeg")),
        }
    }

    /// The picture's red, green and blue as a file. Alpha is left out.
    fn encode(self, w: u32, h: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
        let rgb = rgba.as_chunks::<4>().0.iter().flat_map(|px| [px[0], px[1], px[2]]);
        match self {
            Self::Ppm => {
                Ok(format!("P6\n{w} {h}\n255\n").into_bytes().into_iter().chain(rgb).collect())
            }
            Self::Jpeg => {
                let rgb: Vec<u8> = rgb.collect();
                let mut out = Vec::new();
                jpeg_encoder::Encoder::new(&mut out, 92)
                    .encode(&rgb, w as u16, h as u16, jpeg_encoder::ColorType::Rgb)
                    .map_err(|e| format!("jpeg encode failed: {e}"))?;
                Ok(out)
            }
        }
    }
}

/// How long a frame may take, for Android's performance hints.
#[cfg(target_os = "android")]
const HINT_FRAME: std::time::Duration = std::time::Duration::from_micros(16_683);

fn write_picture(path: &str, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
    let bytes = PictureFormat::of(path)?.encode(w, h, rgba).map_err(|e| format!("{path}: {e}"))?;
    std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))
}

/// A requested EE memory dump range (`--dump-addr HEX:LEN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DumpRange {
    addr: u32,
    len: usize,
}

/// A scheduled button press (`--press FRAME:BTN:LEN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PadPress {
    start_frame: usize,
    end_frame: usize,
    mask: u16,
}

/// Parsed command-line options for `ps2emu-dev`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Options {
    command: String,
    elf_path: String,
    frames: Option<usize>,
    until_pc: Option<u32>,
    /// Stop after the first frame that leaves this value in this word of EE main RAM.
    until_word: Option<(u32, u32)>,
    /// Where to write EE main RAM at the end.
    dump_ram: Option<String>,
    max_cycles: Option<Cycle>,
    out: Option<String>,
    pal: bool,
    headless: bool,
    times: usize,
    ram_fill: u8,
    seed: u64,
    sp: u32,
    regs: bool,
    dump_addr: Option<DumpRange>,
    kputchar: bool,
    bios: bool,
    irx: bool,
    trace_syscalls: bool,
    trace_sif: bool,
    dump_frame: Option<String>,
    dump_audio: Option<String>,
    load_state: Option<String>,
    load_after: usize,
    play_from: Option<String>,
    save_state: Option<String>,
    slice_cycles: Option<Cycle>,
    cpu_mode: CpuMode,
    use_vulkan: bool,
    render_config: GsRenderConfig,
    memcard: bool,
    memcard_file: Option<String>,
    dump_memcard: Option<String>,
    presses: Vec<PadPress>,
    diag_last: usize,
    gfx: ps2_core::GfxMode,
    fast_math: bool,
    #[cfg(feature = "firmware")]
    firmware: Option<String>,
    #[cfg(feature = "firmware")]
    detail: usize,
    #[cfg(feature = "firmware")]
    only: Option<u32>,
    #[cfg(feature = "firmware")]
    boot_frames: usize,
    #[cfg(feature = "firmware")]
    direct_boot: bool,
    #[cfg(feature = "firmware")]
    load_fw_state: Option<String>,
    #[cfg(feature = "firmware")]
    save_fw_state: Option<String>,
    #[cfg(feature = "firmware")]
    dump_fw_frame: Option<String>,
    #[cfg(feature = "firmware")]
    dump_ours_frame: Option<String>,
    #[cfg(feature = "firmware")]
    max_calls_per_entry: usize,
    #[cfg(feature = "firmware")]
    no_count_syscalls: bool,
}

impl Options {
    fn settings(&self) -> Settings {
        Settings {
            video: if self.pal { VideoStandard::Pal } else { VideoStandard::Ntsc },
            power_on: PowerOn { ram_fill: self.ram_fill, seed: self.seed },
        }
    }

    fn is_irx_mode(&self) -> bool {
        self.irx
            || Path::new(&self.elf_path)
                .extension()
                .and_then(OsStr::to_str)
                .is_some_and(|e| e.eq_ignore_ascii_case("irx"))
    }

    fn effective_frames(&self) -> usize {
        self.frames.unwrap_or(if self.until_pc.is_some() {
            DEFAULT_UNTIL_PC_FRAMES
        } else {
            DEFAULT_FRAMES
        })
    }
}

/// Parses a hex `u32` with an optional `0x`/`0X` prefix.
fn parse_hex_u32(text: &str) -> Result<u32, String> {
    let hex = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")).unwrap_or(text);
    u32::from_str_radix(hex, 16).map_err(|_| format!("invalid hex address `{text}`"))
}

/// `ADDR:VALUE`, both hexadecimal, for a word of EE main RAM.
fn parse_word(text: &str) -> Result<(u32, u32), String> {
    let (addr, value) = text
        .split_once(':')
        .ok_or_else(|| format!("--until-word expects ADDR:VALUE, got `{text}`"))?;
    let addr = parse_hex_u32(addr)?;
    if !addr.is_multiple_of(4) || addr >= 32 << 20 {
        return Err(format!("--until-word needs a word of EE main RAM, got `{text}`"));
    }
    Ok((addr, parse_hex_u32(value)?))
}

fn word_is(ram: &[u8], (addr, value): (u32, u32)) -> bool {
    let at = addr as usize;
    ram[at..at + 4] == value.to_le_bytes()
}

/// Parses a decimal or `0x`-prefixed hex `usize`.
fn parse_usize(text: &str) -> Result<usize, String> {
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        usize::from_str_radix(hex, 16).map_err(|_| format!("invalid length `{text}`"))
    } else {
        text.parse::<usize>().map_err(|_| format!("invalid length `{text}`"))
    }
}

/// Parses a decimal or `0x`-prefixed hex byte.
fn parse_byte(text: &str) -> Result<u8, String> {
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        u8::from_str_radix(hex, 16).map_err(|_| format!("invalid byte `{text}`"))
    } else {
        text.parse::<u8>().map_err(|_| format!("invalid byte `{text}`"))
    }
}

/// Parses `--dump-addr HEX:LEN`.
fn parse_dump_range(text: &str) -> Result<DumpRange, String> {
    let Some((addr_str, len_str)) = text.split_once(':') else {
        return Err(format!("--dump-addr expects HEX:LEN, got `{text}`"));
    };
    let addr = parse_hex_u32(addr_str)?;
    let len = parse_usize(len_str)?;
    if len == 0 {
        return Err("--dump-addr length must be at least 1".into());
    }
    Ok(DumpRange { addr, len })
}

/// Parses `--press FRAME:BTN:LEN`.
fn parse_press(text: &str) -> Result<PadPress, String> {
    let parts: Vec<&str> = text.split(':').collect();
    let [start_s, btn_s, len_s] = parts.as_slice() else {
        return Err(format!("--press expects FRAME:BTN:LEN, got `{text}`"));
    };
    let start_frame: usize =
        start_s.parse().map_err(|_| format!("invalid frame `{start_s}` in --press"))?;
    let len: usize = len_s.parse().map_err(|_| format!("invalid len `{len_s}` in --press"))?;
    let mask = match btn_s.to_ascii_lowercase().as_str() {
        "start" => pad_buttons::START,
        "select" => pad_buttons::SELECT,
        "cross" | "x" => pad_buttons::CROSS,
        "circle" | "o" => pad_buttons::CIRCLE,
        "square" => pad_buttons::SQUARE,
        "triangle" => pad_buttons::TRIANGLE,
        "up" => pad_buttons::UP,
        "down" => pad_buttons::DOWN,
        "left" => pad_buttons::LEFT,
        "right" => pad_buttons::RIGHT,
        "l1" => pad_buttons::L1,
        "r1" => pad_buttons::R1,
        _ => return Err(format!("unknown button `{btn_s}` in --press")),
    };
    Ok(PadPress { start_frame, end_frame: start_frame.saturating_add(len), mask })
}

/// Consumes the next CLI argument for `name`, advancing `i`.
fn next_arg<'a>(rest: &'a [String], i: &mut usize, name: &str) -> Result<&'a str, String> {
    *i += 1;
    rest.get(*i).map(String::as_str).ok_or_else(|| format!("{name} needs a value"))
}

/// Parses CLI arguments (excluding argv[0]).
fn parse_args(args: &[String]) -> Result<Options, String> {
    let [command, elf_path, rest @ ..] = args else {
        return Err(USAGE.into());
    };
    let mut opts = Options {
        command: command.clone(),
        elf_path: elf_path.clone(),
        frames: None,
        until_pc: None,
        until_word: None,
        dump_ram: None,
        max_cycles: None,
        out: None,
        pal: false,
        headless: false,
        times: 1,
        ram_fill: 0,
        seed: 0,
        sp: DEFAULT_SIDELOAD_SP,
        regs: false,
        dump_addr: None,
        kputchar: false,
        bios: false,
        irx: false,
        trace_syscalls: false,
        trace_sif: false,
        dump_frame: None,
        dump_audio: None,
        load_state: None,
        load_after: 0,
        play_from: None,
        save_state: None,
        slice_cycles: None,
        cpu_mode: CpuMode::Jit,
        use_vulkan: false,
        render_config: GsRenderConfig::default(),
        memcard: false,
        memcard_file: None,
        dump_memcard: None,
        presses: Vec::new(),
        diag_last: 0,
        gfx: ps2_core::GfxMode::Threaded,
        fast_math: false,
        #[cfg(feature = "firmware")]
        firmware: None,
        #[cfg(feature = "firmware")]
        detail: 0,
        #[cfg(feature = "firmware")]
        only: None,
        #[cfg(feature = "firmware")]
        boot_frames: compare::DEFAULT_BOUNDARY_BOOT_FRAMES,
        #[cfg(feature = "firmware")]
        direct_boot: false,
        #[cfg(feature = "firmware")]
        load_fw_state: None,
        #[cfg(feature = "firmware")]
        save_fw_state: None,
        #[cfg(feature = "firmware")]
        dump_fw_frame: None,
        #[cfg(feature = "firmware")]
        dump_ours_frame: None,
        #[cfg(feature = "firmware")]
        max_calls_per_entry: compare::DEFAULT_MAX_CALLS_PER_ENTRY,
        #[cfg(feature = "firmware")]
        no_count_syscalls: false,
    };

    let mut i = 0;
    while i < rest.len() {
        let flag = rest[i].as_str();
        if matches!(opts.command.as_str(), "verify" | "core" | "reload")
            && !HASH_OPTIONS.contains(&flag)
        {
            return Err(format!("`{}` does not use {flag}", opts.command));
        }
        match flag {
            "--frames" => {
                let raw = next_arg(rest, &mut i, "--frames")?;
                opts.frames = Some(raw.parse().map_err(|_| format!("--frames {raw}?"))?);
            }
            "--until-pc" | "--stop-pc" => {
                let raw = next_arg(rest, &mut i, flag)?;
                opts.until_pc = Some(parse_hex_u32(raw)?);
            }
            "--until-word" => {
                opts.until_word = Some(parse_word(next_arg(rest, &mut i, "--until-word")?)?);
            }
            "--dump-ram" => {
                opts.dump_ram = Some(next_arg(rest, &mut i, "--dump-ram")?.to_owned());
            }
            "--max-cycles" | "--cycles" => {
                let raw = next_arg(rest, &mut i, flag)?;
                opts.max_cycles = Some(raw.parse().map_err(|_| format!("{flag} {raw}?"))?);
            }
            "--out" => {
                opts.out = Some(next_arg(rest, &mut i, "--out")?.to_owned());
            }
            "--pal" => opts.pal = true,
            "--headless" => opts.headless = true,
            "--times" => {
                let raw = next_arg(rest, &mut i, "--times")?;
                let times: usize = raw.parse().map_err(|_| format!("--times {raw}?"))?;
                if times == 0 {
                    return Err("--times must be at least 1".into());
                }
                opts.times = times;
            }
            "--ram-fill" => {
                let raw = next_arg(rest, &mut i, "--ram-fill")?;
                opts.ram_fill = parse_byte(raw)?;
            }
            "--seed" => {
                let raw = next_arg(rest, &mut i, "--seed")?;
                opts.seed = raw.parse().map_err(|_| format!("--seed {raw}?"))?;
            }
            "--sp" => {
                let raw = next_arg(rest, &mut i, "--sp")?;
                opts.sp = parse_hex_u32(raw)?;
            }
            "--regs" => opts.regs = true,
            "--dump-addr" => {
                let raw = next_arg(rest, &mut i, "--dump-addr")?;
                opts.dump_addr = Some(parse_dump_range(raw)?);
            }
            "--kputchar" => opts.kputchar = true,
            "--bios" | "--with-bios" => opts.bios = true,
            "--irx" => opts.irx = true,
            "--trace-syscalls" => opts.trace_syscalls = true,
            "--trace-sif" => opts.trace_sif = true,
            "--dump-frame" => {
                let path = next_arg(rest, &mut i, "--dump-frame")?;
                PictureFormat::of(path)?;
                opts.dump_frame = Some(path.to_owned());
            }
            "--dump-audio" => {
                opts.dump_audio = Some(next_arg(rest, &mut i, "--dump-audio")?.to_owned());
            }
            "--load-state" => {
                opts.load_state = Some(next_arg(rest, &mut i, "--load-state")?.to_owned());
            }
            "--load-after" => {
                let raw = next_arg(rest, &mut i, "--load-after")?;
                opts.load_after = raw.parse().map_err(|_| format!("--load-after {raw}?"))?;
            }
            "--play-from" => {
                opts.play_from = Some(next_arg(rest, &mut i, "--play-from")?.to_owned());
            }
            "--save-state" => {
                opts.save_state = Some(next_arg(rest, &mut i, "--save-state")?.to_owned());
            }
            "--slice" => {
                let raw = next_arg(rest, &mut i, "--slice")?;
                let slice: Cycle = raw.parse().map_err(|_| format!("--slice {raw}?"))?;
                if slice == 0 {
                    return Err("--slice must be at least 1".into());
                }
                opts.slice_cycles = Some(slice);
            }
            "--cpu" => {
                let raw = next_arg(rest, &mut i, "--cpu")?;
                opts.cpu_mode = match raw {
                    "auto" | "jit" => CpuMode::Jit,
                    "interpreter" | "interp" => CpuMode::Interpreter,
                    _ => return Err(format!("--cpu expects auto|jit|interpreter, got `{raw}`")),
                };
            }
            "--gpu" => {
                let raw = next_arg(rest, &mut i, "--gpu")?;
                opts.use_vulkan = match raw {
                    "vulkan" | "vk" => true,
                    "software" | "sw" => false,
                    _ => return Err(format!("--gpu expects software|vulkan, got `{raw}`")),
                };
            }
            "--scale" => {
                let raw = next_arg(rest, &mut i, "--scale")?;
                let s: u32 = raw.parse().map_err(|_| format!("--scale {raw}?"))?;
                opts.render_config.render_scale = s.clamp(1, 8);
            }
            "--fxaa" => opts.render_config.fxaa = true,
            "--aniso" => {
                let raw = next_arg(rest, &mut i, "--aniso")?;
                let a: u32 = raw.parse().map_err(|_| format!("--aniso {raw}?"))?;
                opts.render_config.anisotropy = a.clamp(1, 16);
            }
            "--filter" => {
                let raw = next_arg(rest, &mut i, "--filter")?;
                opts.render_config.texture_filter = match raw {
                    "native" => GsTextureFilter::Native,
                    "bilinear" => GsTextureFilter::Bilinear,
                    "nearest" => GsTextureFilter::Nearest,
                    _ => {
                        return Err(format!(
                            "--filter expects native|bilinear|nearest, got `{raw}`"
                        ));
                    }
                };
            }
            "--deinterlace" => {
                let raw = next_arg(rest, &mut i, "--deinterlace")?;
                opts.render_config.deinterlace = match raw {
                    "bob" => GsDeinterlaceMode::Bob,
                    "blend" => GsDeinterlaceMode::Blend,
                    "weave" => GsDeinterlaceMode::Weave,
                    _ => return Err(format!("--deinterlace expects bob|blend|weave, got `{raw}`")),
                };
            }
            "--memcard" => opts.memcard = true,
            "--memcard-file" => {
                opts.memcard = true;
                opts.memcard_file = Some(next_arg(rest, &mut i, "--memcard-file")?.to_owned());
            }
            "--dump-memcard" => {
                opts.dump_memcard = Some(next_arg(rest, &mut i, "--dump-memcard")?.to_owned());
            }
            "--press" => {
                let raw = next_arg(rest, &mut i, "--press")?;
                opts.presses.push(parse_press(raw)?);
            }
            "--gfx" => {
                opts.gfx = match next_arg(rest, &mut i, "--gfx")? {
                    "threaded" => ps2_core::GfxMode::Threaded,
                    "inline" => ps2_core::GfxMode::Inline,
                    "lockstep" => ps2_core::GfxMode::Lockstep,
                    raw => return Err(format!("--gfx {raw}?")),
                };
            }
            "--diag-last" => {
                let raw = next_arg(rest, &mut i, "--diag-last")?;
                opts.diag_last = raw.parse().map_err(|_| format!("--diag-last {raw}?"))?;
            }
            "--fast-math" => opts.fast_math = true,
            #[cfg(feature = "firmware")]
            "--firmware" => {
                opts.firmware = Some(next_arg(rest, &mut i, "--firmware")?.to_owned());
            }
            #[cfg(feature = "firmware")]
            "--detail" => {
                let raw = next_arg(rest, &mut i, "--detail")?;
                opts.detail = raw.parse().map_err(|_| format!("--detail {raw}?"))?;
            }
            #[cfg(feature = "firmware")]
            "--only" => {
                let raw = next_arg(rest, &mut i, "--only")?;
                opts.only = Some(parse_hex_u32(raw)?);
            }
            #[cfg(feature = "firmware")]
            "--boot-frames" => {
                let raw = next_arg(rest, &mut i, "--boot-frames")?;
                opts.boot_frames = raw.parse().map_err(|_| format!("--boot-frames {raw}?"))?;
            }
            #[cfg(feature = "firmware")]
            "--direct-boot" => opts.direct_boot = true,
            #[cfg(feature = "firmware")]
            "--load-fw-state" => {
                opts.load_fw_state = Some(next_arg(rest, &mut i, "--load-fw-state")?.to_owned());
            }
            #[cfg(feature = "firmware")]
            "--save-fw-state" => {
                opts.save_fw_state = Some(next_arg(rest, &mut i, "--save-fw-state")?.to_owned());
            }
            #[cfg(feature = "firmware")]
            "--dump-fw-frame" => {
                opts.dump_fw_frame = Some(next_arg(rest, &mut i, "--dump-fw-frame")?.to_owned());
            }
            #[cfg(feature = "firmware")]
            "--dump-ours-frame" => {
                opts.dump_ours_frame =
                    Some(next_arg(rest, &mut i, "--dump-ours-frame")?.to_owned());
            }
            #[cfg(feature = "firmware")]
            "--max-calls-per-entry" => {
                let raw = next_arg(rest, &mut i, "--max-calls-per-entry")?;
                opts.max_calls_per_entry =
                    raw.parse().map_err(|_| format!("--max-calls-per-entry {raw}?"))?;
            }
            #[cfg(feature = "firmware")]
            "--no-count-syscalls" => opts.no_count_syscalls = true,
            other => return Err(format!("unknown option `{other}`")),
        }
        i += 1;
    }
    if opts.diag_last == 0 && opts.dump_frame.as_ref().is_some_and(|path| path.contains("{f}")) {
        return Err("--dump-frame with {f} needs --diag-last".into());
    }
    if opts.load_after > 0 && opts.load_state.is_none() {
        return Err("--load-after needs --load-state".into());
    }
    if opts.play_from.is_some() && opts.load_after == 0 {
        return Err("--play-from needs --load-after".into());
    }
    Ok(opts)
}

/// A quick hash of bytes. It only tells whether something is the same.
fn hash_bytes(mut h: u64, data: &[u8]) -> u64 {
    let (words, rest) = data.as_chunks::<8>();
    for word in words {
        h = (h ^ u64::from_le_bytes(*word)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
    rest.iter().fold(h, |h, &byte| (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3))
}

/// Hashes 16-bit little-endian audio samples without allocating.
fn hash_samples(mut h: u64, samples: &[i16]) -> u64 {
    for &sample in samples {
        h = hash_bytes(h, &sample.to_le_bytes());
    }
    h
}

/// Seconds that this thread ran for, without time when others had the CPU.
/// Falls back to elapsed wall time where `/proc/thread-self/schedstat` is absent.
fn cpu_seconds(start: Instant) -> f64 {
    let ran = std::fs::read_to_string("/proc/thread-self/schedstat").ok();
    let ran = ran.and_then(|text| text.split(' ').next()?.parse::<f64>().ok());
    ran.map_or_else(|| start.elapsed().as_secs_f64(), |ns| ns / 1e9)
}

/// Builds a machine with the ELF loaded (optionally attaching a read-only disc
/// and booting built-in `ps2-bios`), returning `(machine, exit_pc)` or a
/// `refused: ...` error on bad ELFs.
fn load_machine_for_opts(
    elf_bytes: &[u8],
    disc: Option<Disc>,
    settings: Settings,
    sp: u32,
    headless: bool,
    bios: bool,
    cpu_mode: CpuMode,
) -> Result<(Machine, Option<u32>), String> {
    let mut machine = Machine::with_settings(settings);
    machine.set_headless(headless);
    machine.set_cpu_mode(cpu_mode);
    if let Some(disc) = disc {
        machine.attach_disc(disc);
    }
    if bios {
        let (_loaded, exit_pc) = machine
            .load_elf_with_bios(elf_bytes, settings.power_on, sp)
            .map_err(|e| format!("refused: {e}"))?;
        Ok((machine, Some(exit_pc)))
    } else {
        machine
            .load_elf_with_options(elf_bytes, settings.power_on, sp)
            .map_err(|e| format!("refused: {e}"))?;
        Ok((machine, None))
    }
}

/// Builds a bare-metal machine with the ELF sideloaded, returning a
/// `refused: ...` error on bad ELFs.
fn load_machine(
    elf_bytes: &[u8],
    settings: Settings,
    sp: u32,
    headless: bool,
    cpu_mode: CpuMode,
) -> Result<Machine, String> {
    load_machine_for_opts(elf_bytes, None, settings, sp, headless, false, cpu_mode).map(|(m, _)| m)
}

/// The four per-frame hashes written by `verify`: memory, picture, sound, state.
fn frame_hashes(machine: &mut Machine, state_buf: &mut Vec<u8>) -> [u64; 4] {
    let memory = hash_bytes(hash_bytes(1, machine.ram()), machine.scratchpad());
    let picture = hash_bytes(1, machine.picture());
    let sound = hash_samples(1, machine.sound());
    machine.save_state_into(state_buf);
    let state = hash_bytes(1, state_buf);
    [memory, picture, sound, state]
}

/// The single per-frame hash written by `core`: program-visible memory and state.
fn core_hash(machine: &mut Machine, state_buf: &mut Vec<u8>) -> u64 {
    machine.save_state_into(state_buf);
    let h = hash_bytes(1, machine.ram());
    let h = hash_bytes(h, machine.scratchpad());
    hash_bytes(h, state_buf)
}

/// Runs `verify` or `core`, writing binary little-endian hashes into `out`.
#[allow(clippy::too_many_arguments)]
fn run_hashes(
    command: &str,
    elf_bytes: &[u8],
    settings: Settings,
    sp: u32,
    headless: bool,
    cpu_mode: CpuMode,
    frames: usize,
    out: &mut impl Write,
) -> Result<(), String> {
    let mut machine = load_machine(elf_bytes, settings, sp, headless, cpu_mode)?;
    let mut state_buf = Vec::new();
    for _ in 0..frames {
        machine.run_frame();
        if command == "core" {
            let h = core_hash(&mut machine, &mut state_buf);
            out.write_all(&h.to_le_bytes()).map_err(|e| e.to_string())?;
        } else {
            for h in frame_hashes(&mut machine, &mut state_buf) {
                out.write_all(&h.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
    }
    out.flush().map_err(|e| e.to_string())
}

/// Runs `reload`: saves states along the run, runs a second instance ahead
/// (alternating `--headless`), loads each saved state into it, and checks that
/// every following frame matches.
fn run_reload(
    elf_bytes: &[u8],
    settings: Settings,
    sp: u32,
    cpu_mode: CpuMode,
    frames: usize,
) -> Result<usize, String> {
    let mut old = load_machine(elf_bytes, settings, sp, false, cpu_mode)?;
    let mut other = load_machine(elf_bytes, settings, sp, false, cpu_mode)?;
    let mut state_buf = Vec::new();
    let mut old_buf = Vec::new();
    let mut other_buf = Vec::new();
    let mut checked = 0usize;

    if frames < 500 {
        let checkpoint = (frames / 2).max(usize::from(frames > 0));
        let dirty = (frames / 4).max(1);
        let verify_len = frames.saturating_sub(checkpoint).max(1);
        for _ in 0..checkpoint {
            old.run_frame();
        }
        old.save_state_into(&mut state_buf);
        other.set_headless(true);
        for _ in 0..dirty {
            other.run_frame();
        }
        other.set_headless(false);
        other.load_all(&state_buf)?;
        for offset in 0..verify_len {
            old.run_frame();
            other.run_frame();
            if frame_hashes(&mut old, &mut old_buf) != frame_hashes(&mut other, &mut other_buf) {
                let f = checkpoint + offset;
                return Err(format!("frame {f} differs, after the state of frame {checkpoint}"));
            }
            checked += 1;
        }
        return Ok(checked);
    }

    let mut frame = 0usize;
    while frame < frames {
        old.run_frame();
        frame += 1;
        if frame < 400 || frame % 500 != 400 {
            continue;
        }
        old.save_state_into(&mut state_buf);
        other.set_headless(frame % 1000 < 500);
        for _ in frame..(frame + 90).min(frames) {
            other.run_frame();
        }
        other.set_headless(false);
        other.load_all(&state_buf)?;
        for f in frame..(frame + 60).min(frames) {
            old.run_frame();
            other.run_frame();
            if frame_hashes(&mut old, &mut old_buf) != frame_hashes(&mut other, &mut other_buf) {
                return Err(format!("frame {f} differs, after the state of frame {frame}"));
            }
            checked += 1;
        }
        frame = (frame + 60).min(frames);
    }
    Ok(checked)
}

/// Formats the `run` JSON output line (`us` and `ram` as required by `tools/builds.py`).
fn format_run_json(summary: RunSummary, us: f64, ram: u64) -> String {
    let stop_str = match summary.stop {
        StopReason::FrameLimit => "frames",
        StopReason::CycleLimit => "cycles",
        StopReason::ReachedPc => "pc",
        StopReason::Exited => "exit",
    };
    let RunSummary { frames, cycles, pc, .. } = summary;
    format!(
        "{{\"frames\":{frames},\"cycles\":{cycles},\"pc\":\"0x{pc:08x}\",\"stop\":\"{stop_str}\",\"us\":{us:.2},\"ram\":\"{ram:016x}\"}}"
    )
}

/// Zero-cost observer used by `run_traced` to step via [`Machine::step_ee_observed`].
struct TraceNoopObserver;

impl StepObserver for TraceNoopObserver {}
impl MachineObserver for TraceNoopObserver {}

/// Writes one bounded trace line (or a single truncation marker when `cap` is
/// reached) without mutating guest state.
fn write_trace_line(out: &mut impl Write, logged: &mut usize, cap: usize, line: &str) {
    if *logged < cap {
        let _ = writeln!(out, "{line}");
        *logged += 1;
    } else if *logged == cap {
        let _ = writeln!(out, "[trace] ... truncated after {cap} lines");
        *logged += 1;
    }
}

/// Formats an EE `SYSCALL` entry captured at `0x8000_0180` (`ExcCode == 8`).
fn format_syscall_trace(v1: i32, a0: u32, a1: u32, a2: u32, a3: u32, epc: u32) -> String {
    if v1 < 0 {
        let mag = v1.unsigned_abs();
        format!(
            "[trace] syscall v1=-0x{mag:02x} ({v1}) a0=0x{a0:08x} a1=0x{a1:08x} a2=0x{a2:08x} a3=0x{a3:08x} epc=0x{epc:08x}"
        )
    } else {
        format!(
            "[trace] syscall v1=0x{v1:02x} ({v1}) a0=0x{a0:08x} a1=0x{a1:08x} a2=0x{a2:08x} a3=0x{a3:08x} epc=0x{epc:08x}"
        )
    }
}

/// Reads a little-endian `u32` from a 64-byte SIF1 packet buffer.
fn pkt_u32(pkt: &[u8; 64], off: usize) -> u32 {
    u32::from_le_bytes([pkt[off], pkt[off + 1], pkt[off + 2], pkt[off + 3]])
}

/// Snapshots the 64-byte IOP SIF1 receive buffer at `SMCOM` (falling back to
/// `0x0000_3000`) without mutating guest IOP RAM.
fn read_sif1_recv_pkt(machine: &Machine) -> Option<[u8; 64]> {
    let ram = &machine.iop.ram;
    let addr = if machine.sif.smcom != 0
        && (machine.sif.smcom as usize).checked_add(64).is_some_and(|end| end <= ram.len())
    {
        machine.sif.smcom as usize
    } else {
        DEFAULT_IOP_SIF1_RECV_ADDR as usize
    };
    let slice = ram.get(addr..addr + 64)?;
    let mut pkt = [0u8; 64];
    pkt.copy_from_slice(slice);
    Some(pkt)
}

/// Formats a SIF1 `RESET`, `BIND`, or `CALL` packet observed in IOP RAM.
fn format_sif1_trace(machine: &Machine, pkt: &[u8; 64]) -> Option<String> {
    let cid = pkt_u32(pkt, 8);
    match cid {
        SIF_CMD_RESET => {
            let arglen = (pkt_u32(pkt, 16) as usize).min(40);
            let mode = pkt_u32(pkt, 20);
            let arg: String = pkt[24..24 + arglen]
                .iter()
                .take_while(|&&b| b != 0)
                .map(|&b| if (0x20..=0x7E).contains(&b) { b as char } else { '.' })
                .collect();
            Some(format!("[trace] sif1 RESET mode=0x{mode:08x} arglen={arglen} arg=\"{arg}\""))
        }
        SIF_CMD_RPC_BIND => {
            let rec_id = pkt_u32(pkt, 16);
            let rpc_id = pkt_u32(pkt, 24);
            let client = pkt_u32(pkt, 28);
            let sid = pkt_u32(pkt, 32);
            Some(format!(
                "[trace] sif1 BIND sid=0x{sid:08x} client=0x{client:08x} rpc_id=0x{rpc_id:08x} rec_id=0x{rec_id:08x}"
            ))
        }
        SIF_CMD_RPC_CALL => {
            let fno = pkt_u32(pkt, 32);
            let send_size = pkt_u32(pkt, 36);
            let receive = pkt_u32(pkt, 40);
            let recv_size = pkt_u32(pkt, 44);
            let rmode = pkt_u32(pkt, 48);
            let server = pkt_u32(pkt, 52);
            let ram_len = machine.iop.ram.len();
            if server != 0 && (server as usize).checked_add(12).is_some_and(|e| e <= ram_len) {
                let sid = machine.iop.read_ram32(server);
                let buff = machine.iop.read_ram32(server + 8);
                if send_size > 0
                    && buff != 0
                    && (buff as usize).checked_add(16).is_some_and(|e| e <= ram_len)
                {
                    let w0 = machine.iop.read_ram32(buff);
                    let w1 = machine.iop.read_ram32(buff + 4);
                    let w2 = machine.iop.read_ram32(buff + 8);
                    let w3 = machine.iop.read_ram32(buff + 12);
                    if send_size > 16
                        && (buff as usize).checked_add(32).is_some_and(|e| e <= ram_len)
                    {
                        let w4 = machine.iop.read_ram32(buff + 16);
                        let w5 = machine.iop.read_ram32(buff + 20);
                        let w6 = machine.iop.read_ram32(buff + 24);
                        let w7 = machine.iop.read_ram32(buff + 28);
                        let extra32 = if send_size >= 48
                            && (buff as usize).checked_add(48).is_some_and(|e| e <= ram_len)
                        {
                            let w8 = machine.iop.read_ram32(buff + 32);
                            let w9 = machine.iop.read_ram32(buff + 36);
                            let w10 = machine.iop.read_ram32(buff + 40);
                            let w11 = machine.iop.read_ram32(buff + 44);
                            format!(" buff32=[0x{w8:08x},0x{w9:08x},0x{w10:08x},0x{w11:08x}]")
                        } else {
                            String::new()
                        };
                        let start = buff as usize;
                        let preview_len = (send_size as usize).min(64).min(ram_len - start);
                        let ascii: String = machine.iop.ram[start..start + preview_len]
                            .iter()
                            .map(|&b| if (0x20..=0x7E).contains(&b) { b as char } else { '.' })
                            .collect();
                        return Some(format!(
                            "[trace] sif1 CALL sid=0x{sid:08x} fno=0x{fno:x} send={send_size} recv=0x{receive:08x} recv_size={recv_size} rmode=0x{rmode:x} server=0x{server:08x} buff=[0x{w0:08x},0x{w1:08x},0x{w2:08x},0x{w3:08x}] buff16=[0x{w4:08x},0x{w5:08x},0x{w6:08x},0x{w7:08x}]{extra32} ascii=\"{ascii}\""
                        ));
                    }
                    return Some(format!(
                        "[trace] sif1 CALL sid=0x{sid:08x} fno=0x{fno:x} send={send_size} recv=0x{receive:08x} recv_size={recv_size} rmode=0x{rmode:x} server=0x{server:08x} buff=[0x{w0:08x},0x{w1:08x},0x{w2:08x},0x{w3:08x}]"
                    ));
                }
                return Some(format!(
                    "[trace] sif1 CALL sid=0x{sid:08x} fno=0x{fno:x} send={send_size} recv=0x{receive:08x} recv_size={recv_size} rmode=0x{rmode:x} server=0x{server:08x}"
                ));
            }
            Some(format!(
                "[trace] sif1 CALL fno=0x{fno:x} send={send_size} recv=0x{receive:08x} recv_size={recv_size} rmode=0x{rmode:x} server=0x{server:08x}"
            ))
        }
        _ => None,
    }
}

/// Drains buffered `KPUTCHAR` and optional read-only IOP TTY ring bytes into `sink`.
fn drain_traced_sinks(
    machine: &mut Machine,
    sink: &mut Option<&mut Vec<u8>>,
    ring: Option<IopTtyRing>,
    tty_read_pos: &mut u32,
) {
    if let Some(out) = sink.as_deref_mut() {
        let _ = machine.drain_kputchar_into(out);
        if let Some(r) = ring {
            let _ = machine.drain_iop_tty_into(r, tty_read_pos, out);
        }
    }
}

/// Runs `machine` via [`Machine::step_ee_observed`] while logging optional EE
/// `SYSCALL` entries (`0x8000_0180`, `ExcCode == 8`) and changed SIF1
/// `RESET`/`BIND`/`CALL` packets in IOP RAM (`SMCOM` / `0x0000_3000`) to
/// `trace_out` up to `line_cap` lines, without mutating guest state.
fn run_traced(
    machine: &mut Machine,
    mut opts: RunOptions<'_>,
    trace_syscalls: bool,
    trace_out: &mut impl Write,
    line_cap: usize,
) -> RunSummary {
    let start_cycle = machine.now;
    machine.ee.at = machine.now;
    machine.refresh_deadline();
    if machine.deadline().reached(machine.now) {
        machine.catch_up_due();
    }
    let mut tty_read_pos = opts.iop_tty_ring.map_or(0, |ring| machine.iop_tty_pos(ring));
    let mut last_sif1_pkt = read_sif1_recv_pkt(machine).unwrap_or([0u8; 64]);
    let mut lines_logged = 0usize;
    let mut observer = TraceNoopObserver;

    if opts.target_pc == Some(machine.ee.pc) {
        drain_traced_sinks(machine, &mut opts.kputchar_sink, opts.iop_tty_ring, &mut tty_read_pos);
        return RunSummary { stop: StopReason::ReachedPc, frames: 0, cycles: 0, pc: machine.ee.pc };
    }
    if opts.exit_pc == Some(machine.ee.pc) {
        drain_traced_sinks(machine, &mut opts.kputchar_sink, opts.iop_tty_ring, &mut tty_read_pos);
        return RunSummary { stop: StopReason::Exited, frames: 0, cycles: 0, pc: machine.ee.pc };
    }

    let cpf = machine.frame_clock().cycles_per_frame();
    let cycle_cap = opts.max_cycles.map(|limit| start_cycle.saturating_add(limit));
    let mut frames_done = 0usize;

    while frames_done < opts.max_frames {
        let frame_end = machine.now.saturating_add(cpf);
        let segment_end = cycle_cap.map_or(frame_end, |cap| frame_end.min(cap));
        while machine.now < segment_end {
            let prev_pc = machine.ee.pc;
            let prev_iop_at = machine.iop.at;
            let _ = machine.step_ee_observed(&mut observer);

            if trace_syscalls && machine.ee.pc == EE_COMMON_VECTOR && prev_pc != EE_COMMON_VECTOR {
                let exc_code = (machine.ee.cop0.cause_value() >> 2) & 0x1F;
                if exc_code == EXC_CODE_SYSCALL {
                    let line = format_syscall_trace(
                        machine.ee.gpr[3].lo_u32() as i32,
                        machine.ee.gpr[4].lo_u32(),
                        machine.ee.gpr[5].lo_u32(),
                        machine.ee.gpr[6].lo_u32(),
                        machine.ee.gpr[7].lo_u32(),
                        machine.ee.cop0.epc,
                    );
                    write_trace_line(trace_out, &mut lines_logged, line_cap, &line);
                }
            }

            if machine.iop.at != prev_iop_at
                && let Some(pkt) = read_sif1_recv_pkt(machine)
                && pkt != last_sif1_pkt
            {
                last_sif1_pkt = pkt;
                if let Some(line) = format_sif1_trace(machine, &pkt) {
                    write_trace_line(trace_out, &mut lines_logged, line_cap, &line);
                }
            }

            if let Some(out) = opts.kputchar_sink.as_deref_mut() {
                if machine.iop.at != prev_iop_at {
                    let _ = machine.drain_kputchar_into(out);
                    if let Some(ring) = opts.iop_tty_ring {
                        let _ = machine.drain_iop_tty_into(ring, &mut tty_read_pos, out);
                    }
                } else if machine.kputchar_output().len() >= KPUTCHAR_CAP / 2 {
                    let _ = machine.drain_kputchar_into(out);
                }
            }

            if opts.target_pc == Some(machine.ee.pc) {
                drain_traced_sinks(
                    machine,
                    &mut opts.kputchar_sink,
                    opts.iop_tty_ring,
                    &mut tty_read_pos,
                );
                return RunSummary {
                    stop: StopReason::ReachedPc,
                    frames: frames_done,
                    cycles: machine.now - start_cycle,
                    pc: machine.ee.pc,
                };
            }
            if opts.exit_pc == Some(machine.ee.pc) {
                drain_traced_sinks(
                    machine,
                    &mut opts.kputchar_sink,
                    opts.iop_tty_ring,
                    &mut tty_read_pos,
                );
                return RunSummary {
                    stop: StopReason::Exited,
                    frames: frames_done,
                    cycles: machine.now - start_cycle,
                    pc: machine.ee.pc,
                };
            }
        }
        if machine.now >= frame_end {
            frames_done += 1;
        }
        drain_traced_sinks(machine, &mut opts.kputchar_sink, opts.iop_tty_ring, &mut tty_read_pos);
        if let Some(cap) = cycle_cap
            && machine.now >= cap
        {
            return RunSummary {
                stop: StopReason::CycleLimit,
                frames: frames_done,
                cycles: machine.now - start_cycle,
                pc: machine.ee.pc,
            };
        }
    }

    drain_traced_sinks(machine, &mut opts.kputchar_sink, opts.iop_tty_ring, &mut tty_read_pos);
    RunSummary {
        stop: StopReason::FrameLimit,
        frames: frames_done,
        cycles: machine.now - start_cycle,
        pc: machine.ee.pc,
    }
}

/// Formats a slice of EE main RAM or scratchpad at `range` as hex lines.
fn format_memory_dump(machine: &Machine, range: DumpRange) -> Result<String, String> {
    let len_u32 = u32::try_from(range.len).map_err(|_| "--dump-addr length overflows u32")?;
    let bytes: &[u8] = if let Some(off) = elf::virtual_ram_offset(range.addr, len_u32) {
        &machine.ram()[off..off + range.len]
    } else if range.addr >= 0x7000_0000
        && range.addr.checked_add(len_u32).is_some_and(|end| end <= 0x7000_4000)
    {
        let off = (range.addr - 0x7000_0000) as usize;
        &machine.scratchpad()[off..off + range.len]
    } else {
        return Err(format!(
            "--dump-addr 0x{:08x}:{} is outside EE main RAM and scratchpad",
            range.addr, range.len
        ));
    };

    let mut out = String::new();
    for (row, chunk) in bytes.chunks(16).enumerate() {
        let base = range.addr.wrapping_add((row * 16) as u32);
        out.push_str(&format!("0x{base:08x}:"));
        for byte in chunk {
            out.push_str(&format!(" {byte:02x}"));
        }
        out.push('\n');
    }
    Ok(out)
}

/// Formats a compact EE register summary for `--regs`.
fn format_regs(machine: &Machine) -> String {
    let mut out = format!(
        "pc=0x{:08x} cycles={} status=0x{:08x} cause=0x{:08x}\n",
        machine.pc(),
        machine.now,
        machine.ee.cop0.status,
        machine.ee.cop0.cause_value()
    );
    for row in 0..8 {
        for col in 0..4 {
            let idx = row * 4 + col;
            let lo = machine.ee.gpr[idx].lo_u64();
            if col > 0 {
                out.push(' ');
            }
            out.push_str(&format!("r{idx:02}=0x{lo:016x}"));
        }
        out.push('\n');
    }
    let audio_peak = machine.spu2.sample_ring.iter().map(|&s| s.unsigned_abs()).max().unwrap_or(0);
    let mc_ptr = machine.iop.read_ram32(0x0000_0CA8);
    let mc_state = if (mc_ptr as usize) + 32 <= machine.iop.ram.len() && mc_ptr != 0 {
        format!(
            "mc_ptr=0x{:08x} det={} fmt={} seen={} free={} off={} end={} root={} cwd={}",
            mc_ptr,
            machine.iop.read_ram32(mc_ptr),
            machine.iop.read_ram32(mc_ptr + 4),
            machine.iop.read_ram32(mc_ptr + 8),
            machine.iop.read_ram32(mc_ptr + 12),
            machine.iop.read_ram32(mc_ptr + 16),
            machine.iop.read_ram32(mc_ptr + 20),
            machine.iop.read_ram32(mc_ptr + 24),
            machine.iop.read_ram32(mc_ptr + 28),
        )
    } else {
        format!("mc_ptr=0x{mc_ptr:08x}")
    };
    out.push_str(&format!(
        "hw: iop_pc=0x{:08x} smflg=0x{:08x} smcom=0x{:08x} {mc_state} cdvd_status=0x{:02x} cdvd_ncmd=0x{:02x} cdvd_istat=0x{:02x} vu1_run={} pad0_btn=0x{:04x} audio_peak={}\n",
        machine.iop.cpu.pc,
        machine.sif.smflg,
        machine.sif.smcom,
        machine.cdvd.status,
        machine.cdvd.n_command,
        machine.cdvd.i_stat,
        machine.vus.vu1.running,
        machine.sio2.pads[0].input.buttons,
        audio_peak,
    ));
    let unres_cnt = machine.iop.read_ram32(0x0000_0C04);
    let mut unres_names = Vec::new();
    let mut imp_ptr = machine.iop.read_ram32(0x0000_0214);
    let mut guard = 0usize;
    while imp_ptr != 0 && (imp_ptr as usize) + 20 <= machine.iop.ram.len() && guard < 128 {
        guard += 1;
        let magic = machine.iop.read_ram32(imp_ptr);
        if magic != 0x41E0_0000 {
            break;
        }
        let ver = machine.iop.read_ram32(imp_ptr + 8) & 0xFFFF;
        let name: String = (0..8u32)
            .map(|i| machine.iop.ram[(imp_ptr + 12 + i) as usize])
            .take_while(|&b| b != 0)
            .map(|b| if (0x20..=0x7E).contains(&b) { b as char } else { '?' })
            .collect();
        // Walk 8-byte stub entries until terminator word == 0; record any stub
        // still left as unpatched `jr $ra` (0x03E00008) along with its index.
        let mut s_off = imp_ptr + 20;
        let mut missing_idxs = Vec::new();
        while (s_off as usize) + 8 <= machine.iop.ram.len() {
            let w0 = machine.iop.read_ram32(s_off);
            let w1 = machine.iop.read_ram32(s_off + 4);
            if w0 == 0 && w1 == 0 {
                break;
            }
            if w0 == 0x03E0_0008 && (w1 >> 16) == 0x2400 {
                missing_idxs.push(format!("0x{:02x}", w1 & 0xFFFF));
            }
            s_off += 8;
        }
        if !missing_idxs.is_empty() {
            unres_names.push(format!("{name}@0x{ver:04x}:[{}]", missing_idxs.join(",")));
        }
        imp_ptr = machine.iop.read_ram32(imp_ptr + 4);
    }
    let mut th_desc = Vec::new();
    for tid in 1..60u32 {
        let tcb = 0x3100 + tid * 128;
        let status = machine.iop.read_ram32(tcb);
        if status != 0 {
            let prio = machine.iop.read_ram32(tcb + 0x1C);
            let wait_type = machine.iop.read_ram32(tcb + 0x20);
            let wait_id = machine.iop.read_ram32(tcb + 0x24);
            let pc = machine.iop.read_ram32(tcb + 0x68);
            th_desc
                .push(format!("t{tid}(st={status},p={prio},w={wait_type}:{wait_id},pc=0x{pc:x})"));
        }
    }
    out.push_str(&format!(
        "iop_diag: unres={unres_cnt} {:?} threads=[{}]\n",
        unres_names,
        th_desc.join(" ")
    ));
    if let Some(stats) = machine.ee_jit_stats() {
        out.push_str(&format!(
            "jit: blocks={} entries={} interp={} smc={} page_inv={} dma_inv={} flushes={} limit={} uncomp={} near={} slow={} last_slow=0x{:08x}:0x{:08x} cnone={} last_cnone=0x{:08x}:0x{:08x}\n",
            stats.blocks_compiled,
            stats.entries,
            stats.interp_steps,
            stats.smc_hits,
            stats.page_invalidations,
            stats.dma_invalidations,
            stats.full_flushes,
            stats.exit_limit,
            stats.exit_uncompiled,
            stats.exit_near_limit,
            stats.exit_interp_step,
            stats.last_slow_pc,
            stats.last_slow_word,
            stats.compile_none,
            stats.last_cnone_pc,
            stats.last_cnone_word,
        ));
    }
    if let Some(vstats) = machine.vu0_jit_stats() {
        out.push_str(&format!(
            "vu0_jit: blocks={} entries={} flushes={} interp_cycles={} last_interp=0x{:04x}:u=0x{:08x}:l=0x{:08x}\n",
            vstats.blocks_compiled,
            vstats.entries,
            vstats.flushes,
            vstats.interp_cycles,
            vstats.last_interp_tpc,
            vstats.last_interp_upper,
            vstats.last_interp_lower,
        ));
    }
    if let Some(vstats) = machine.vu1_jit_stats() {
        out.push_str(&format!(
            "vu1_jit: blocks={} entries={} flushes={} interp_cycles={} last_interp=0x{:04x}:u=0x{:08x}:l=0x{:08x}\n",
            vstats.blocks_compiled,
            vstats.entries,
            vstats.flushes,
            vstats.interp_cycles,
            vstats.last_interp_tpc,
            vstats.last_interp_upper,
            vstats.last_interp_lower,
        ));
    }
    if let Some(istats) = machine.iop_jit_stats() {
        out.push_str(&format!(
            "iop_jit: blocks={} entries={} interp={} smc={} page_inv={} flushes={}\n",
            istats.blocks_compiled,
            istats.entries,
            istats.interp_steps,
            istats.smc_hits,
            istats.page_invalidations,
            istats.flushes,
        ));
    }
    let spu_ram_nz = machine.spu2.ram.iter().filter(|&&b| b != 0).count();
    out.push_str(&format!(
        "spu2: c0(kon=0x{:06x} act=0x{:06x} adma=0x{:04x} attr=0x{:04x} vmixl=0x{:06x} vmixr=0x{:06x} tsa=0x{:05x}) c1(kon=0x{:06x} act=0x{:06x} adma=0x{:04x} attr=0x{:04x} vmixl=0x{:06x} vmixr=0x{:06x} tsa=0x{:05x}) mvol=(0x{:04x},0x{:04x}) c1_mvol=(0x{:04x},0x{:04x}) ram_nz={}\n",
        machine.spu2.cores[0].kon,
        machine.spu2.cores[0].active_voices,
        machine.spu2.cores[0].adma_ctrl,
        machine.spu2.cores[0].attr,
        machine.spu2.cores[0].vmixl,
        machine.spu2.cores[0].vmixr,
        machine.spu2.cores[0].tsa,
        machine.spu2.cores[1].kon,
        machine.spu2.cores[1].active_voices,
        machine.spu2.cores[1].adma_ctrl,
        machine.spu2.cores[1].attr,
        machine.spu2.cores[1].vmixl,
        machine.spu2.cores[1].vmixr,
        machine.spu2.cores[1].tsa,
        machine.spu2.mvol_l,
        machine.spu2.mvol_r,
        machine.spu2.c1_mvol_l,
        machine.spu2.c1_mvol_r,
        spu_ram_nz,
    ));
    out
}

fn dispatch(opts: &Options, elf_bytes: &[u8], disc_path: Option<&Path>) -> Result<(), String> {
    let settings = opts.settings();
    let frames = opts.effective_frames();

    // Standard-build invariant (`guides/firmware.md`, `docs/hw/bios.md`):
    // measured commands refuse to start when `--features firmware` is enabled.
    #[cfg(feature = "firmware")]
    if matches!(opts.command.as_str(), "run" | "verify" | "core" | "reload") {
        return Err(
            "measured commands (run, verify, core, reload) refuse to run in a --features firmware build"
                .into(),
        );
    }

    match opts.command.as_str() {
        #[cfg(feature = "firmware")]
        "compare" => {
            let fw_path =
                opts.firmware.as_deref().ok_or("--firmware PATH is needed for compare")?;
            let max_calls_per_entry =
                (opts.max_calls_per_entry > 0).then_some(opts.max_calls_per_entry);
            let report = compare::run_compare(compare::CompareRequest {
                elf_bytes,
                disc_path,
                settings,
                initial_sp: opts.sp,
                firmware_path: fw_path,
                load_fw_state: opts.load_fw_state.as_deref(),
                save_fw_state: opts.save_fw_state.as_deref(),
                frames,
                detail: opts.detail,
                only: opts.only,
                max_calls_per_entry,
            })?;
            print!("{report}");
        }
        #[cfg(feature = "firmware")]
        "boundary-diff" => {
            let fw_path =
                opts.firmware.as_deref().ok_or("--firmware PATH is needed for boundary-diff")?;
            let presses: Vec<(usize, usize, u16)> =
                opts.presses.iter().map(|p| (p.start_frame, p.end_frame, p.mask)).collect();
            let report = compare::run_boundary_diff(compare::BoundaryRequest {
                elf_bytes,
                disc_path,
                settings,
                initial_sp: opts.sp,
                firmware_path: fw_path,
                frames,
                boot_frames: opts.boot_frames,
                direct_boot: opts.direct_boot,
                cpu_mode: opts.cpu_mode,
                use_vulkan: opts.use_vulkan,
                render_config: opts.render_config,
                memcard: opts.memcard,
                memcard_file: opts.memcard_file.as_deref(),
                presses: &presses,
                trace_syscalls: opts.trace_syscalls,
                count_syscalls: !opts.no_count_syscalls,
                detail: opts.detail,
                load_fw_state: opts.load_fw_state.as_deref(),
                save_fw_state: opts.save_fw_state.as_deref(),
                dump_fw_frame: opts.dump_fw_frame.as_deref(),
                dump_ours_frame: opts.dump_ours_frame.as_deref(),
            })?;
            print!("{report}");
        }
        "info" => {
            if elf_bytes.len() >= elf::EHDR_SIZE && elf_bytes[0..4] == elf::ELF_MAGIC {
                let entry = u32::from_le_bytes(elf_bytes[24..28].try_into().unwrap_or([0; 4]));
                let phoff = u32::from_le_bytes(elf_bytes[28..32].try_into().unwrap_or([0; 4]));
                let flags = u32::from_le_bytes(elf_bytes[36..40].try_into().unwrap_or([0; 4]));
                let phentsize = u16::from_le_bytes(elf_bytes[42..44].try_into().unwrap_or([0; 2]));
                let phnum = u16::from_le_bytes(elf_bytes[44..46].try_into().unwrap_or([0; 2]));
                println!(
                    "raw_ehdr: entry=0x{entry:08x} phoff=0x{phoff:x} flags=0x{flags:08x} phentsize={phentsize} phnum={phnum}"
                );
                for i in 0..usize::from(phnum) {
                    let base = phoff as usize + i * usize::from(phentsize);
                    if base + elf::PHDR_SIZE <= elf_bytes.len() {
                        let p_type = u32::from_le_bytes(
                            elf_bytes[base..base + 4].try_into().unwrap_or([0; 4]),
                        );
                        let p_off = u32::from_le_bytes(
                            elf_bytes[base + 4..base + 8].try_into().unwrap_or([0; 4]),
                        );
                        let p_vaddr = u32::from_le_bytes(
                            elf_bytes[base + 8..base + 12].try_into().unwrap_or([0; 4]),
                        );
                        let p_paddr = u32::from_le_bytes(
                            elf_bytes[base + 12..base + 16].try_into().unwrap_or([0; 4]),
                        );
                        let p_filesz = u32::from_le_bytes(
                            elf_bytes[base + 16..base + 20].try_into().unwrap_or([0; 4]),
                        );
                        let p_memsz = u32::from_le_bytes(
                            elf_bytes[base + 20..base + 24].try_into().unwrap_or([0; 4]),
                        );
                        let p_flags = u32::from_le_bytes(
                            elf_bytes[base + 24..base + 28].try_into().unwrap_or([0; 4]),
                        );
                        println!(
                            "  raw[{i}] type={p_type} off=0x{p_off:x} vaddr=0x{p_vaddr:08x} paddr=0x{p_paddr:08x} filesz=0x{p_filesz:x} memsz=0x{p_memsz:x} flags=0x{p_flags:x}"
                        );
                    }
                }
            }
            let image = elf::parse(elf_bytes).map_err(|e| format!("refused: {e}"))?;
            println!(
                "entry=0x{:08x} flags=0x{:08x} phnum={} load_segments={}",
                image.header.entry,
                image.header.flags,
                image.header.phnum,
                image.segments.len()
            );
            for (i, seg) in image.segments.iter().enumerate() {
                println!(
                    "  [{i}] vaddr=0x{:08x} paddr=0x{:08x} ram=0x{:08x} filesz=0x{:x} memsz=0x{:x} flags=0x{:x}",
                    seg.vaddr, seg.paddr, seg.ram_offset, seg.filesz, seg.memsz, seg.flags
                );
            }
        }
        "run" => {
            let is_irx = opts.is_irx_mode();
            for _ in 0..opts.times {
                let read = |path: &str| std::fs::read(path).map_err(|e| format!("{path}: {e}"));
                let first =
                    if opts.load_after > 0 { &opts.play_from } else { &opts.load_state }.as_deref();
                let (mut machine, mut exit_pc) = if let Some(state_path) = first {
                    let state_bytes = read(state_path)?;
                    let mut m = Machine::with_settings(settings);
                    m.set_headless(opts.headless);
                    m.set_cpu_mode(opts.cpu_mode);
                    if let Some(disc_p) = disc_path {
                        m.attach_disc(Disc::open(disc_p)?);
                    }
                    m.load_all(&state_bytes)?;
                    (m, None)
                } else if is_irx {
                    let mut m = Machine::with_settings(settings);
                    m.set_headless(opts.headless);
                    m.set_cpu_mode(opts.cpu_mode);
                    let exit_pc = m.load_irx_with_bios(elf_bytes, settings.power_on)?;
                    (m, Some(exit_pc))
                } else {
                    let disc = disc_path.map(Disc::open).transpose()?;
                    load_machine_for_opts(
                        elf_bytes,
                        disc,
                        settings,
                        opts.sp,
                        opts.headless,
                        opts.bios,
                        opts.cpu_mode,
                    )?
                };
                if let Some(slice) = opts.slice_cycles {
                    machine.slice_cycles = slice;
                    machine.refresh_deadline();
                }
                if opts.memcard && first.is_none() {
                    machine.sio2.memcards[0] = MemcardState::standard_8mb();
                    machine.sio2.memcard_data[0] = if let Some(path) = opts.memcard_file.as_deref()
                    {
                        read(path)?
                    } else {
                        Superblock::format_8mb_image()
                    };
                }
                if !opts.presses.is_empty() && first.is_none() {
                    machine.sio2.pads[0] = Pad::dualshock2();
                }
                #[cfg(target_os = "android")]
                let mut vk_tid: Option<i32> = None;
                if opts.use_vulkan {
                    let vk = VulkanGsBackend::new(opts.render_config)?;
                    #[cfg(target_os = "android")]
                    {
                        vk_tid = vk.worker_tid();
                    }
                    machine.gs.set_backend(Some(Box::new(vk)));
                }
                #[cfg(target_os = "android")]
                let mut hints = if std::env::var_os("PS2EMU_NO_ANDROID_PERF").is_none() {
                    let threads: Vec<i32> = [forge_app::android_perf::current_thread()]
                        .into_iter()
                        .chain(vk_tid)
                        .collect();
                    forge_app::android_perf::PerfHints::new(HINT_FRAME, &threads)
                } else {
                    None
                };
                let mut kputchar_sink = opts.kputchar.then(Vec::new);
                machine.set_gfx_mode(opts.gfx);
                machine.set_fast_math(opts.fast_math);
                if let Some(path) = opts.load_state.as_deref().filter(|_| opts.load_after > 0) {
                    let state = read(path)?;
                    let played = machine.run_headless_with_options(RunOptions {
                        max_frames: opts.load_after,
                        ..RunOptions::default()
                    });
                    if played.frames < opts.load_after {
                        return Err(format!("it stopped after {} frames of play", played.frames));
                    }
                    machine.load_all(&state)?;
                    // As in a run that loads it at the start.
                    exit_pc = None;
                }
                let run_opts = RunOptions {
                    max_frames: frames,
                    max_cycles: opts.max_cycles,
                    target_pc: opts.until_pc,
                    exit_pc,
                    kputchar_sink: kputchar_sink.as_mut(),
                    iop_tty_ring: (opts.bios || is_irx).then_some(IopTtyRing::BIOS_DEFAULT),
                };
                let start = Instant::now();
                let before = cpu_seconds(start);
                let summary = if opts.trace_syscalls || opts.trace_sif {
                    let mut stderr = std::io::stderr().lock();
                    let cap = if opts.trace_syscalls { TRACE_SYSCALLS_LINE_CAP } else { 4096 };
                    run_traced(&mut machine, run_opts, opts.trace_syscalls, &mut stderr, cap)
                } else if !opts.presses.is_empty()
                    || opts.diag_last > 0
                    || opts.until_word.is_some()
                    || opts.dump_audio.is_some()
                {
                    let start_cyc = machine.now;
                    let diag_from = frames.saturating_sub(opts.diag_last);
                    let mut rgba_tmp = Vec::new();
                    let mut pcm_tmp = [0i16; 4096];
                    let mut wav_samples: Vec<i16> = Vec::new();
                    let mut ran = 0;
                    for f in 0..frames {
                        let mut mask = 0xFFFFu16;
                        for p in &opts.presses {
                            if f >= p.start_frame && f < p.end_frame {
                                mask &= !p.mask;
                            }
                        }
                        machine.sio2.pads[0].input.buttons = mask;
                        let ft0 = Instant::now();
                        let prev_flushes = machine
                            .gs
                            .backend_mut()
                            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                            .map_or(0, |vk| vk.flush_count);
                        let prev_verts = machine
                            .gs
                            .backend_mut()
                            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                            .map_or(0, |vk| vk.total_vertices);
                        let prev_vram = machine
                            .gs
                            .backend_mut()
                            .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                            .map_or(0, |vk| vk.total_vram_upload_bytes);
                        machine.run_frame();
                        if opts.use_vulkan && !(opts.diag_last > 0 && f >= diag_from) {
                            let _ = machine.gs.readout_display_frame_pipelined(&mut rgba_tmp);
                        }
                        ran = f + 1;
                        #[cfg(target_os = "android")]
                        if let Some(hints) = &mut hints {
                            hints.frame(ft0.elapsed(), HINT_FRAME);
                        }
                        let run_ms = ft0.elapsed().as_secs_f64() * 1e3;
                        let mut audio_peak = 0u16;
                        let mut drained = 0usize;
                        loop {
                            let n = machine.drain_sound(&mut pcm_tmp);
                            if n == 0 {
                                break;
                            }
                            drained += n;
                            if opts.dump_audio.is_some() {
                                wav_samples.extend_from_slice(&pcm_tmp[..n]);
                            }
                            for &s in &pcm_tmp[..n] {
                                audio_peak = audio_peak.max(s.unsigned_abs());
                            }
                        }
                        if opts.diag_last > 0 && f >= diag_from {
                            let rt0 = Instant::now();
                            let (w, h) = machine.gs.readout_display_frame_scaled(&mut rgba_tmp);
                            let rd_ms = rt0.elapsed().as_secs_f64() * 1e3;
                            let mut luma_sum = 0u64;
                            let mut px_cnt = 0u64;
                            for px in rgba_tmp.as_chunks::<4>().0.iter().step_by(16) {
                                luma_sum += u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]);
                                px_cnt += 3;
                            }
                            let luma =
                                if px_cnt > 0 { luma_sum as f64 / px_cnt as f64 } else { 0.0 };
                            let circ = machine.gs.display_circuit();
                            let pmode = machine.gs.privileged_reg(ps2_gs::Privileged::Pmode);
                            let dfb1 = machine.gs.privileged_reg(ps2_gs::Privileged::Dispfb1);
                            let dfb2 = machine.gs.privileged_reg(ps2_gs::Privileged::Dispfb2);
                            let sm2 = machine.gs.privileged_reg(ps2_gs::Privileged::Smode2);
                            let (flushes, verts, vram_kb) = machine
                                .gs
                                .backend_mut()
                                .and_then(|b| b.as_any_mut().downcast_mut::<VulkanGsBackend>())
                                .map_or((0, 0, 0), |vk| {
                                    (
                                        vk.flush_count - prev_flushes,
                                        vk.total_vertices - prev_verts,
                                        (vk.total_vram_upload_bytes - prev_vram) / 1024,
                                    )
                                });
                            let d4 = machine.iop.channels[4];
                            let d7 = machine.iop.channels[7];
                            eprintln!(
                                "[diag f={f:04}] run={run_ms:5.2}ms rd={rd_ms:4.2}ms luma={luma:5.1} \
                                 pmode=0x{pmode:x} dfb1=0x{dfb1:x} dfb2=0x{dfb2:x} sm2=0x{sm2:x} odd={} \
                                 circ=(fbp=0x{:x},fbw={},{}x{}) f1=0x{:x} vk=(fl={flushes},v={verts},up={vram_kb}KB) \
                                 spu=(adma={:x}/{:x},act={:06x}/{:06x},peak={audio_peak},n={drained}) \
                                 dma4=(m={:06x},b={:08x},c={:08x}) dma7=(m={:06x},b={:08x},c={:08x}) \
                                 dicr=({:08x},{:08x}) size={}x{}",
                                u8::from(machine.gs.odd_field),
                                circ.fbp_pages,
                                circ.fbw_blocks,
                                circ.width,
                                circ.height,
                                machine.gs.contexts[0].frame & 0xFFFF,
                                machine.spu2.cores[0].adma_ctrl,
                                machine.spu2.cores[1].adma_ctrl,
                                machine.spu2.cores[0].active_voices,
                                machine.spu2.cores[1].active_voices,
                                d4.madr,
                                d4.bcr,
                                d4.chcr,
                                d7.madr,
                                d7.bcr,
                                d7.chcr,
                                machine.iop.dma_control[1],
                                machine.iop.dma_control[3],
                                w,
                                h,
                            );
                            if let Some(tpl) = opts.dump_frame.as_deref()
                                && tpl.contains("{f}")
                                && w > 0
                                && h > 0
                                && !rgba_tmp.is_empty()
                            {
                                let out_p = tpl.replace("{f}", &format!("{f:04}"));
                                write_picture(&out_p, w, h, &rgba_tmp)?;
                            }
                        }
                        if opts.until_word.is_some_and(|word| word_is(machine.ram(), word)) {
                            break;
                        }
                    }
                    if opts.diag_last > 0 {
                        if let Some(s) = machine.ee_jit_stats() {
                            eprintln!(
                                "[jit ee] blocks={} inv={} dma_inv={} smc={} flushes={} entries={} interp={} lim={} uncomp={} near={} slow={} cnone={} last_slow=0x{:08x}(0x{:08x}) last_cnone=0x{:08x}(0x{:08x})",
                                s.blocks_compiled,
                                s.page_invalidations,
                                s.dma_invalidations,
                                s.smc_hits,
                                s.full_flushes,
                                s.entries,
                                s.interp_steps,
                                s.exit_limit,
                                s.exit_uncompiled,
                                s.exit_near_limit,
                                s.exit_interp_step,
                                s.compile_none,
                                s.last_slow_pc,
                                s.last_slow_word,
                                s.last_cnone_pc,
                                s.last_cnone_word,
                            );
                        }
                        if let Some(s) = machine.vu0_jit_stats() {
                            eprintln!("[jit vu0] {s:?}");
                        }
                        if let Some(s) = machine.vu1_jit_stats() {
                            eprintln!("[jit vu1] {s:?}");
                        }
                        if let Some(s) = machine.iop_jit_stats() {
                            eprintln!("[jit iop] {s:?}");
                        }
                        eprintln!("[gfx] {:?}", machine.gfx_stats());
                    }
                    if let Some(wav_path) = opts.dump_audio.as_deref() {
                        let data_bytes = (wav_samples.len() * 2) as u32;
                        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
                        wav.extend_from_slice(b"RIFF");
                        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
                        wav.extend_from_slice(b"WAVEfmt ");
                        wav.extend_from_slice(&16u32.to_le_bytes());
                        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
                        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
                        wav.extend_from_slice(&48_000u32.to_le_bytes());
                        wav.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
                        wav.extend_from_slice(&4u16.to_le_bytes());
                        wav.extend_from_slice(&16u16.to_le_bytes());
                        wav.extend_from_slice(b"data");
                        wav.extend_from_slice(&data_bytes.to_le_bytes());
                        for s in &wav_samples {
                            wav.extend_from_slice(&s.to_le_bytes());
                        }
                        std::fs::write(wav_path, &wav).map_err(|e| format!("{wav_path}: {e}"))?;
                    }
                    RunSummary {
                        stop: StopReason::FrameLimit,
                        frames: ran,
                        cycles: machine.now.saturating_sub(start_cyc),
                        pc: machine.ee.pc,
                    }
                } else {
                    machine.run_headless_with_options(run_opts)
                };
                let elapsed_s = (cpu_seconds(start) - before).max(0.0);
                if let Some(path) = opts.save_state.as_deref() {
                    let bytes = machine.save_state();
                    std::fs::write(path, bytes).map_err(|e| format!("{path}: {e}"))?;
                }
                if let Some(path) = opts.dump_ram.as_deref() {
                    std::fs::write(path, machine.ram()).map_err(|e| format!("{path}: {e}"))?;
                }
                if let Some(path) = opts.dump_memcard.as_deref()
                    && !machine.sio2.memcard_data[0].is_empty()
                {
                    std::fs::write(path, &machine.sio2.memcard_data[0])
                        .map_err(|e| format!("{path}: {e}"))?;
                }
                if let Some(path) = opts.dump_frame.as_deref()
                    && !path.contains("{f}")
                {
                    let mut rgba = Vec::new();
                    let (w, h) = machine.gs.readout_display_frame_scaled(&mut rgba);
                    if w > 0 && h > 0 && !rgba.is_empty() {
                        write_picture(path, w, h, &rgba)?;
                    }
                }
                let denom = summary.frames.max(1) as f64;
                let us = elapsed_s * 1e6 / denom;
                let ram = hash_bytes(1, machine.ram());
                if let Some(bytes) = kputchar_sink {
                    let text = String::from_utf8_lossy(&bytes);
                    eprint!("{text}");
                }
                if opts.regs {
                    eprint!("{}", format_regs(&machine));
                }
                if let Some(range) = opts.dump_addr {
                    eprint!("{}", format_memory_dump(&machine, range)?);
                }
                println!("{}", format_run_json(summary, us, ram));
                if let Some(word) = opts.until_word
                    && !word_is(machine.ram(), word)
                {
                    let (addr, value) = word;
                    return Err(format!(
                        "0x{addr:08x} did not become 0x{value:08x} within {frames} frames"
                    ));
                }
                if let Some(target_pc) = opts.until_pc
                    && summary.stop != StopReason::ReachedPc
                {
                    let stopped = summary.pc;
                    return Err(format!(
                        "target PC 0x{target_pc:08x} not reached within {frames} frames (stopped at 0x{stopped:08x})"
                    ));
                }
            }
        }
        "verify" | "core" => {
            let out_path = opts.out.as_deref().ok_or("--out is needed")?;
            let file = File::create(out_path).map_err(|e| format!("{out_path}: {e}"))?;
            let mut writer = BufWriter::new(file);
            run_hashes(
                &opts.command,
                elf_bytes,
                settings,
                opts.sp,
                opts.headless,
                opts.cpu_mode,
                frames,
                &mut writer,
            )?;
            println!("{frames} frames");
        }
        "reload" => {
            let checked = run_reload(elf_bytes, settings, opts.sp, opts.cpu_mode, frames)?;
            println!("{checked} frames after loading were the same");
        }
        other => return Err(format!("unknown command `{other}`\n\n{USAGE}")),
    }
    Ok(())
}

fn load_input_media(path: &Path) -> Result<(Vec<u8>, Option<&Path>), String> {
    let ext = path.extension().and_then(OsStr::to_str).unwrap_or("");
    if ext.eq_ignore_ascii_case("iso")
        || ext.eq_ignore_ascii_case("cue")
        || ext.eq_ignore_ascii_case("chd")
    {
        let mut disc = Disc::open(path)?;
        let identity = identify_disc(&mut disc)?;
        let boot_refs: Vec<&str> = identity.boot_path.iter().map(String::as_str).collect();
        let elf_bytes = read_disc_file(&mut disc, &boot_refs)?;
        return Ok((elf_bytes, Some(path)));
    }
    let elf_bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((elf_bytes, None))
}

fn run(args: &[String]) -> Result<(), String> {
    if args.first().is_some_and(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return Ok(());
    }
    let opts = parse_args(args)?;
    let path = Path::new(&opts.elf_path);
    let (elf_bytes, disc_path) = load_input_media(path)?;
    dispatch(&opts, &elf_bytes, disc_path)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ps2emu-dev: {e}");
            if e.starts_with("refused: ") { ExitCode::from(3) } else { ExitCode::FAILURE }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a minimal valid ELF32 little-endian MIPS executable for CLI tests.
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
        let beq_self = (4u32 << 26) | 0xFFFF;
        let nop = 0u32;
        let mut payload = Vec::with_capacity(8);
        payload.extend_from_slice(&beq_self.to_le_bytes());
        payload.extend_from_slice(&nop.to_le_bytes());
        make_elf(entry, &payload)
    }

    /// Encodes a small R5900 program that writes `0x42` to `0x0020_0000` and
    /// then spins at `entry + 0x0C`.
    fn make_store_and_loop_elf(entry: u32) -> (Vec<u8>, u32) {
        let words: [u32; 5] = [
            (15u32 << 26) | (8u32 << 16) | 0x0020,       // lui $t0, 0x0020
            (9u32 << 26) | (9u32 << 16) | 0x0042,        // addiu $t1, $zero, 0x42
            (43u32 << 26) | (8u32 << 21) | (9u32 << 16), // sw $t1, 0($t0)
            (4u32 << 26) | 0xFFFF,                       // beq $zero, $zero, -1 (main loop)
            0,                                           // nop
        ];
        let mut payload = Vec::with_capacity(words.len() * 4);
        for w in words {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        (make_elf(entry, &payload), entry + 0x0C)
    }

    #[test]
    fn cli_parses_run_with_until_pc_stop_pc_aliases_and_inspection_flags() {
        let args: Vec<String> = [
            "run",
            "test.elf",
            "--frames",
            "120",
            "--stop-pc",
            "0x00100140",
            "--cycles",
            "50000",
            "--pal",
            "--headless",
            "--ram-fill",
            "0xAA",
            "--times",
            "2",
            "--sp",
            "0x01FFFF00",
            "--regs",
            "--dump-addr",
            "0x00200000:16",
            "--kputchar",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let opts = parse_args(&args).expect("valid args");
        assert_eq!(opts.command, "run");
        assert_eq!(opts.elf_path, "test.elf");
        assert_eq!(opts.effective_frames(), 120);
        assert_eq!(opts.until_pc, Some(0x0010_0140));
        assert_eq!(opts.max_cycles, Some(50_000));
        assert!(opts.pal);
        assert!(opts.headless);
        assert_eq!(opts.ram_fill, 0xAA);
        assert_eq!(opts.times, 2);
        assert_eq!(opts.sp, 0x01FF_FF00);
        assert!(opts.regs);
        assert_eq!(opts.dump_addr, Some(DumpRange { addr: 0x0020_0000, len: 16 }));
        assert!(opts.kputchar);
    }

    #[test]
    fn cli_rejects_unknown_flags_and_zero_times() {
        let bad: Vec<String> = ["run", "a.elf", "--nope"].into_iter().map(String::from).collect();
        assert!(parse_args(&bad).is_err());

        let zero: Vec<String> =
            ["run", "a.elf", "--times", "0"].into_iter().map(String::from).collect();
        assert!(parse_args(&zero).is_err());

        let bad_dump: Vec<String> =
            ["run", "a.elf", "--dump-addr", "0x00100000"].into_iter().map(String::from).collect();
        assert!(parse_args(&bad_dump).is_err());
    }

    #[test]
    fn hash_commands_refuse_options_that_they_do_not_use() {
        let parse = |args: &[&str]| parse_args(&args.iter().map(|&a| a.into()).collect::<Vec<_>>());
        for command in ["verify", "core", "reload"] {
            for option in [["--gpu", "vulkan"], ["--load-state", "a.state"], ["--scale", "2"]] {
                let err = parse(&[command, "a.elf", option[0], option[1]]).unwrap_err();
                assert!(err.contains(option[0]), "{command}: {err}");
                assert!(parse(&["run", "a.elf", option[0], option[1]]).is_ok());
            }
            assert!(parse(&[command, "a.elf", "--out", "f", "--headless", "--seed", "1"]).is_ok());
        }
    }

    #[test]
    fn a_ppm_picture_keeps_every_pixel() {
        let rgba = [1, 2, 3, 128, 254, 0, 255, 0];
        let ppm = PictureFormat::of("a.ppm").unwrap().encode(2, 1, &rgba).unwrap();
        assert_eq!(ppm, b"P6\n2 1\n255\n\x01\x02\x03\xFE\x00\xFF");
        assert_eq!(PictureFormat::of("a.JPG"), Ok(PictureFormat::Jpeg));
        assert!(PictureFormat::of("a.png").is_err());
        let args =
            ["run", "a.elf", "--dump-frame", "{f}.ppm", "--diag-last", "2"].map(String::from);
        assert!(parse_args(&args).is_ok());
        assert!(parse_args(&args[..4]).is_err());
    }

    #[test]
    fn verify_writes_32_bytes_per_frame_and_core_matches_with_headless() {
        let elf = make_spin_elf(0x0010_0000);
        let settings = Settings::default();

        let mut verify_out = Vec::new();
        run_hashes(
            "verify",
            &elf,
            settings,
            DEFAULT_SIDELOAD_SP,
            false,
            CpuMode::Jit,
            1,
            &mut verify_out,
        )
        .expect("verify succeeds");
        assert_eq!(verify_out.len(), 32);

        let mut core_normal = Vec::new();
        let mut core_headless = Vec::new();
        run_hashes(
            "core",
            &elf,
            settings,
            DEFAULT_SIDELOAD_SP,
            false,
            CpuMode::Jit,
            1,
            &mut core_normal,
        )
        .expect("core succeeds");
        run_hashes(
            "core",
            &elf,
            settings,
            DEFAULT_SIDELOAD_SP,
            true,
            CpuMode::Jit,
            1,
            &mut core_headless,
        )
        .expect("core --headless succeeds");
        assert_eq!(core_normal.len(), 8);
        assert_eq!(core_normal, core_headless);
    }

    #[test]
    fn reload_succeeds_and_checks_frames() {
        let elf = make_spin_elf(0x0010_0000);
        let checked = run_reload(&elf, Settings::default(), DEFAULT_SIDELOAD_SP, CpuMode::Jit, 2)
            .expect("reload succeeds");
        assert_eq!(checked, 1);
    }

    #[test]
    fn bad_elf_returns_refused_error_for_status_3() {
        let err = load_machine(
            b"not an elf",
            Settings::default(),
            DEFAULT_SIDELOAD_SP,
            false,
            CpuMode::Jit,
        )
        .unwrap_err();
        assert!(err.starts_with("refused: "), "unexpected error: {err}");
    }

    #[test]
    fn run_json_contains_us_and_ram_keys_for_builds_py() {
        let summary = RunSummary {
            stop: StopReason::FrameLimit,
            frames: 10,
            cycles: 49_098_800,
            pc: 0x0010_0000,
        };
        let line = format_run_json(summary, 12.5, 0xAB);
        assert!(line.contains("\"us\":12.50"));
        assert!(line.contains("\"ram\":\"00000000000000ab\""));
        assert!(line.contains("\"pc\":\"0x00100000\""));
        assert!(line.contains("\"stop\":\"frames\""));
    }

    #[test]
    #[cfg(not(feature = "firmware"))]
    fn dispatch_run_until_pc_reaches_main_loop_and_fails_when_unreachable() {
        let (elf, main_loop) = make_store_and_loop_elf(0x0010_0000);
        let ok_opts = Options {
            command: "run".into(),
            elf_path: "mem.elf".into(),
            frames: Some(1),
            until_pc: Some(main_loop),
            until_word: None,
            dump_ram: None,
            max_cycles: Some(10_000),
            out: None,
            pal: false,
            headless: true,
            times: 1,
            ram_fill: 0,
            seed: 0,
            sp: DEFAULT_SIDELOAD_SP,
            regs: true,
            dump_addr: Some(DumpRange { addr: 0x0020_0000, len: 4 }),
            kputchar: false,
            bios: false,
            memcard: false,
            memcard_file: None,
            dump_memcard: None,
            irx: false,
            trace_syscalls: false,
            trace_sif: false,
            dump_frame: None,
            dump_audio: None,
            load_state: None,
            load_after: 0,
            play_from: None,
            save_state: None,
            slice_cycles: None,
            cpu_mode: CpuMode::Jit,
            use_vulkan: false,
            render_config: GsRenderConfig::default(),
            presses: Vec::new(),
            diag_last: 0,
            gfx: ps2_core::GfxMode::Threaded,
            fast_math: false,
        };
        assert!(dispatch(&ok_opts, &elf, None).is_ok());

        let miss_opts = Options { until_pc: Some(0x0010_0040), max_cycles: Some(200), ..ok_opts };
        assert!(dispatch(&miss_opts, &elf, None).is_err());
    }

    #[test]
    fn until_word_takes_a_word_of_main_ram_and_refuses_anything_else() {
        assert_eq!(parse_word("200000:2a"), Ok((0x0020_0000, 0x2A)));
        assert!(parse_word("200002:2a").is_err());
        assert!(parse_word("2000000:2a").is_err());
        assert!(parse_word("200000").is_err());
    }

    #[test]
    #[cfg(not(feature = "firmware"))]
    fn dispatch_run_until_word_stops_when_ram_has_the_value_and_fails_when_it_never_does() {
        let (elf, _) = make_store_and_loop_elf(0x0010_0000);
        let run = |more: &[&str]| {
            let mut args = vec!["run".to_owned(), "store.elf".to_owned(), "--headless".to_owned()];
            args.extend(more.iter().map(|arg| (*arg).to_owned()));
            dispatch(&parse_args(&args).expect("options are right"), &elf, None)
        };
        let ram = std::env::temp_dir().join(format!("ps2emu-until-word-{}", std::process::id()));
        let path = ram.to_str().expect("a temporary path is text");
        run(&["--frames", "2", "--dump-ram", path]).expect("runs");
        let bytes = std::fs::read(&ram).expect("RAM is written");
        std::fs::remove_file(&ram).expect("it is ours");
        assert_eq!(bytes.len(), 32 << 20);
        let stored =
            u32::from_le_bytes(bytes[0x0020_0000..0x0020_0004].try_into().expect("a word"));
        assert_ne!(stored, 0);
        run(&["--frames", "2", "--until-word", &format!("200000:{stored:x}")]).expect("is there");
        assert!(run(&["--frames", "2", "--until-word", &format!("200000:{:x}", !stored)]).is_err());
    }

    /// A state of one program is loaded while another one runs at the same addresses.
    #[test]
    #[cfg(not(feature = "firmware"))]
    fn a_state_loaded_after_play_goes_on_as_one_loaded_at_the_start() {
        // lui $8, 0x20; then for ever: addiu $9, $9, STEP; sw $9, 0($8); beq $0, $0, -3; nop
        let counts_by = |step: u32| {
            let words = [0x3C08_0020, 0x2529_0000 | step, 0xAD09_0000, 0x1000_FFFD, 0];
            make_elf(0x0010_0000, &words.map(u32::to_le_bytes).concat())
        };
        let (ours, other) = (counts_by(1), counts_by(3));
        let dir = std::env::temp_dir();
        let path = |name: &str| {
            let file = dir.join(format!("ps2emu-load-after-{}-{name}", std::process::id()));
            file.to_str().expect("a temporary path is text").to_owned()
        };
        let run = |elf: &[u8], more: &[&str]| {
            let args = ["run", "a.elf", "--headless", "--frames", "2"];
            let args: Vec<_> = args.iter().chain(more).map(|arg| (*arg).to_owned()).collect();
            dispatch(&parse_args(&args)?, elf, None)
        };
        let (state, ram) = (path("state"), path("ram"));
        let dump = |elf: &[u8], more: &[&str]| {
            run(elf, &[more, &["--dump-ram", &ram]].concat()).expect("runs");
            std::fs::read(&ram).expect("RAM is written")
        };
        run(&ours, &["--save-state", &state]).expect("saves");
        let at_start = dump(&ours, &["--load-state", &state]);
        assert!(dump(&other, &[]) != at_start, "the programs differ");
        assert!(dump(&other, &["--load-state", &state, "--load-after", "2"]) == at_start);
        assert!(run(&ours, &["--load-after", "2"]).is_err());
        assert!(run(&ours, &["--load-state", &state, "--play-from", &state]).is_err());
        for file in [&state, &ram] {
            std::fs::remove_file(file).expect("it is ours");
        }
    }

    #[test]
    fn memory_dump_formats_ram_and_scratchpad_and_rejects_unmapped_ranges() {
        let (elf, main_loop) = make_store_and_loop_elf(0x0010_0000);
        let mut machine =
            load_machine(&elf, Settings::default(), DEFAULT_SIDELOAD_SP, true, CpuMode::Jit)
                .expect("loads");
        let summary = machine.run_until_pc(main_loop, 1, Some(1_000));
        assert_eq!(summary.stop, StopReason::ReachedPc);

        let dump = format_memory_dump(&machine, DumpRange { addr: 0x0020_0000, len: 4 })
            .expect("RAM dump");
        assert_eq!(dump, "0x00200000: 42 00 00 00\n");

        let spr = format_memory_dump(&machine, DumpRange { addr: 0x7000_0000, len: 4 })
            .expect("scratchpad dump");
        assert_eq!(spr, "0x70000000: 00 00 00 00\n");

        assert!(format_memory_dump(&machine, DumpRange { addr: 0x1FC0_0000, len: 4 }).is_err());
    }

    #[test]
    #[cfg(feature = "firmware")]
    fn measured_commands_refuse_to_run_when_firmware_feature_is_enabled() {
        let elf = make_spin_elf(0x0010_0000);
        for cmd in ["run", "verify", "core", "reload"] {
            let args: Vec<String> = [cmd, "test.elf"].into_iter().map(String::from).collect();
            let opts = parse_args(&args).expect("parses");
            let err = dispatch(&opts, &elf, None).unwrap_err();
            assert!(err.contains("refuse to run"), "unexpected error for {cmd}: {err}");
        }
    }

    /// Encodes an R5900 program that streams `count` bytes to `KPUTCHAR`
    /// (`0x1000_F180`), invokes `SYSCALL 0x7F`, `SYSCALL -0x7F`, and
    /// `SYSCALL 0x04` (`Exit`), then spins as fallback.
    fn make_bios_kputchar_and_exit_elf(entry: u32, count: u16) -> Vec<u8> {
        let words: [u32; 19] = [
            (15u32 << 26) | (8u32 << 16) | 0x1000, // 00: lui $t0, 0x1000
            (13u32 << 26) | (8u32 << 21) | (8u32 << 16) | 0xF180, // 04: ori $t0, $t0, 0xF180
            (9u32 << 26) | (9u32 << 16),           // 08: addiu $t1, $zero, 0
            (13u32 << 26) | (10u32 << 16) | u32::from(count), // 0C: ori $t2, $zero, count
            (12u32 << 26) | (9u32 << 21) | (11u32 << 16) | 0x000F, // 10: andi $t3, $t1, 15
            (9u32 << 26) | (11u32 << 21) | (11u32 << 16) | u32::from(b'a'), // 14: + 'a'
            (40u32 << 26) | (8u32 << 21) | (11u32 << 16), // 18: sb $t3, 0($t0)
            (9u32 << 26) | (9u32 << 21) | (9u32 << 16) | 1, // 1C: addiu $t1, $t1, 1
            (5u32 << 26) | (9u32 << 21) | (10u32 << 16) | u32::from((-5i16) as u16), // 20: bne -5
            0,                                     // 24: nop
            (9u32 << 26) | (4u32 << 16) | 0x0042,  // 28: addiu $a0, $zero, 0x42
            (9u32 << 26) | (3u32 << 16) | 0x007F,  // 2C: addiu $v1, $zero, 0x7F
            0x0000_000C,                           // 30: syscall (GetMemorySize)
            (9u32 << 26) | (3u32 << 16) | u32::from((-0x7Fi16) as u16), // 34: $v1 = -0x7F
            0x0000_000C,                           // 38: syscall (-0x7F)
            (9u32 << 26) | (3u32 << 16) | 0x0004,  // 3C: addiu $v1, $zero, 0x04
            0x0000_000C,                           // 40: syscall (Exit)
            (4u32 << 26) | 0xFFFF,                 // 44: beq $zero, $zero, -1
            0,                                     // 48: nop
        ];
        let mut payload = Vec::with_capacity(words.len() * 4);
        for w in words {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        make_elf(entry, &payload)
    }

    #[test]
    fn cli_parses_bios_with_bios_and_trace_syscalls_flags() {
        let bare: Vec<String> = ["run", "a.elf"].into_iter().map(String::from).collect();
        let opts = parse_args(&bare).expect("parses bare");
        assert!(!opts.bios);
        assert!(!opts.trace_syscalls);

        let with_bios: Vec<String> =
            ["run", "a.elf", "--bios", "--trace-syscalls"].into_iter().map(String::from).collect();
        let opts = parse_args(&with_bios).expect("parses --bios --trace-syscalls");
        assert!(opts.bios);
        assert!(opts.trace_syscalls);

        let alias: Vec<String> =
            ["run", "a.elf", "--with-bios"].into_iter().map(String::from).collect();
        let opts = parse_args(&alias).expect("parses --with-bios");
        assert!(opts.bios);
        assert!(!opts.trace_syscalls);
    }

    #[test]
    fn run_json_formats_exited_stop_reason() {
        let summary =
            RunSummary { stop: StopReason::Exited, frames: 0, cycles: 12_345, pc: 0x8000_1234 };
        let line = format_run_json(summary, 5.25, 0x1234);
        assert!(line.contains("\"stop\":\"exit\""));
        assert!(line.contains("\"pc\":\"0x80001234\""));
    }

    #[test]
    fn run_traced_logs_syscalls_streams_kputchar_and_stops_on_exit() {
        let entry = 0x0010_0000u32;
        let count: u16 = 5000;
        let elf = make_bios_kputchar_and_exit_elf(entry, count);

        let (mut machine, exit_pc) = load_machine_for_opts(
            &elf,
            None,
            Settings::default(),
            DEFAULT_SIDELOAD_SP,
            true,
            true,
            CpuMode::Jit,
        )
        .expect("loads with BIOS");
        assert!(exit_pc.is_some());

        let mut sink = Vec::new();
        let mut trace_buf = Vec::new();
        let summary = run_traced(
            &mut machine,
            RunOptions {
                max_frames: 1,
                max_cycles: Some(250_000),
                target_pc: None,
                exit_pc,
                kputchar_sink: Some(&mut sink),
                iop_tty_ring: Some(IopTtyRing::BIOS_DEFAULT),
            },
            true,
            &mut trace_buf,
            TRACE_SYSCALLS_LINE_CAP,
        );
        assert_eq!(summary.stop, StopReason::Exited);
        assert_eq!(Some(summary.pc), exit_pc);

        let expected: Vec<u8> = (0..usize::from(count)).map(|i| b'a' + (i as u8 & 0x0F)).collect();
        assert_eq!(sink, expected);

        let trace = String::from_utf8(trace_buf).expect("valid utf8 trace");
        assert!(trace.contains("syscall v1=0x7f (127) a0=0x00000042"), "trace:\n{trace}");
        assert!(trace.contains("epc=0x00100030"), "trace:\n{trace}");
        assert!(trace.contains("syscall v1=-0x7f (-127)"), "trace:\n{trace}");
        assert!(trace.contains("epc=0x00100038"), "trace:\n{trace}");
        assert!(trace.contains("syscall v1=0x04 (4)"), "trace:\n{trace}");
        assert!(trace.contains("epc=0x00100040"), "trace:\n{trace}");
    }

    #[test]
    fn sif1_trace_formats_bind_and_call_packets_and_enforces_line_cap() {
        let mut machine = Machine::new(PowerOn::default(), false);

        // Synthetic BIND packet (`8000_0009h`) for FILEIO (`8000_0001h`).
        let mut bind_pkt = [0u8; 64];
        bind_pkt[8..12].copy_from_slice(&SIF_CMD_RPC_BIND.to_le_bytes());
        bind_pkt[16..20].copy_from_slice(&1u32.to_le_bytes());
        bind_pkt[24..28].copy_from_slice(&2u32.to_le_bytes());
        bind_pkt[28..32].copy_from_slice(&0x0018_0000u32.to_le_bytes());
        bind_pkt[32..36].copy_from_slice(&0x8000_0001u32.to_le_bytes());
        let bind_line = format_sif1_trace(&machine, &bind_pkt).expect("formats BIND");
        assert!(bind_line.contains("sif1 BIND sid=0x80000001 client=0x00180000"));

        // Synthetic CALL packet (`8000_000Ah`) pointing to server struct + buff in IOP RAM.
        let srv_addr = 0x0001_0000u32;
        let buff_addr = 0x0001_0100u32;
        machine.iop.write_ram32(srv_addr, 0x8000_0001);
        machine.iop.write_ram32(srv_addr + 8, buff_addr);
        machine.iop.write_ram32(buff_addr, 1);
        machine.iop.write_ram32(buff_addr + 4, 0xDEAD_BEEF);
        let mut call_pkt = [0u8; 64];
        call_pkt[8..12].copy_from_slice(&SIF_CMD_RPC_CALL.to_le_bytes());
        call_pkt[32..36].copy_from_slice(&3u32.to_le_bytes()); // fno = 3
        call_pkt[36..40].copy_from_slice(&16u32.to_le_bytes()); // send_size
        call_pkt[40..44].copy_from_slice(&0x0022_0000u32.to_le_bytes()); // receive
        call_pkt[44..48].copy_from_slice(&16u32.to_le_bytes()); // recv_size
        call_pkt[52..56].copy_from_slice(&srv_addr.to_le_bytes()); // server
        let call_line = format_sif1_trace(&machine, &call_pkt).expect("formats CALL");
        assert!(call_line.contains("sif1 CALL sid=0x80000001 fno=0x3 send=16"));
        assert!(call_line.contains("buff=[0x00000001,0xdeadbeef,0x00000000,0x00000000]"));

        // Line cap writes `cap` lines plus one truncation marker, ignoring the rest.
        let mut out = Vec::new();
        let mut logged = 0usize;
        for i in 0..5 {
            write_trace_line(&mut out, &mut logged, 2, &format!("line {i}"));
        }
        let text = String::from_utf8(out).expect("utf8");
        assert_eq!(text.lines().count(), 3);
        assert!(text.contains("truncated after 2 lines"));
    }

    #[test]
    #[cfg(not(feature = "firmware"))]
    fn dispatch_run_with_bios_kputchar_and_trace_syscalls_succeeds() {
        let elf = make_bios_kputchar_and_exit_elf(0x0010_0000, 64);
        let args: Vec<String> = [
            "run",
            "bios.elf",
            "--bios",
            "--kputchar",
            "--trace-syscalls",
            "--frames",
            "1",
            "--max-cycles",
            "200000",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let opts = parse_args(&args).expect("parses");
        assert!(dispatch(&opts, &elf, None).is_ok());
    }

    #[test]
    fn cli_detects_irx_extension_and_explicit_irx_flag() {
        let by_ext: Vec<String> = ["run", "tests/alu.irx"].into_iter().map(String::from).collect();
        let opts = parse_args(&by_ext).expect("parses .irx");
        assert!(!opts.irx);
        assert!(opts.is_irx_mode());

        let by_flag: Vec<String> =
            ["run", "module.bin", "--irx"].into_iter().map(String::from).collect();
        let opts = parse_args(&by_flag).expect("parses --irx");
        assert!(opts.irx);
        assert!(opts.is_irx_mode());

        let elf_only: Vec<String> = ["run", "test.elf"].into_iter().map(String::from).collect();
        let opts = parse_args(&elf_only).expect("parses .elf");
        assert!(!opts.is_irx_mode());
    }

    #[test]
    #[cfg(not(feature = "firmware"))]
    fn dispatch_run_irx_mode_executes_module_and_exits_cleanly() {
        // Minimal valid ELF32 MIPS relocatable IRX (`addiu $v0, $zero, 1; jr $ra; nop`).
        let words: [u32; 3] = [
            0x2402_0001, // addiu $v0, $zero, 1 (MODULE_NO_RESIDENT_END)
            0x03E0_0008, // jr $ra
            0x0000_0000, // nop
        ];
        let mut payload = Vec::with_capacity(words.len() * 4);
        for w in words {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        let mut irx_bytes = vec![0u8; elf::EHDR_SIZE + elf::PHDR_SIZE];
        irx_bytes[0..4].copy_from_slice(&elf::ELF_MAGIC);
        irx_bytes[4] = elf::ELFCLASS32;
        irx_bytes[5] = elf::ELFDATA2LSB;
        irx_bytes[6] = elf::EV_CURRENT;
        irx_bytes[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        irx_bytes[18..20].copy_from_slice(&elf::EM_MIPS.to_le_bytes());
        irx_bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        irx_bytes[24..28].copy_from_slice(&0u32.to_le_bytes()); // e_entry = 0
        irx_bytes[28..32].copy_from_slice(&(elf::EHDR_SIZE as u32).to_le_bytes());
        irx_bytes[40..42].copy_from_slice(&(elf::EHDR_SIZE as u16).to_le_bytes());
        irx_bytes[42..44].copy_from_slice(&(elf::PHDR_SIZE as u16).to_le_bytes());
        irx_bytes[44..46].copy_from_slice(&1u16.to_le_bytes());
        let data_off = irx_bytes.len() as u32;
        irx_bytes.extend_from_slice(&payload);
        let ph = elf::EHDR_SIZE;
        irx_bytes[ph..ph + 4].copy_from_slice(&elf::PT_LOAD.to_le_bytes());
        irx_bytes[ph + 4..ph + 8].copy_from_slice(&data_off.to_le_bytes());
        irx_bytes[ph + 16..ph + 20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        irx_bytes[ph + 20..ph + 24].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        irx_bytes[ph + 24..ph + 28].copy_from_slice(&7u32.to_le_bytes());
        irx_bytes[ph + 28..ph + 32].copy_from_slice(&16u32.to_le_bytes());

        let args: Vec<String> =
            ["run", "smoke.irx", "--headless", "--kputchar", "--max-cycles", "5000000"]
                .into_iter()
                .map(String::from)
                .collect();
        let opts = parse_args(&args).expect("parses");
        assert!(dispatch(&opts, &irx_bytes, None).is_ok());
    }

    #[test]
    #[cfg(feature = "firmware")]
    fn cli_parses_compare_load_fw_state_max_calls_and_boundary_diff_no_count_syscalls() {
        let cmp_args: Vec<String> = [
            "compare",
            "game.elf",
            "--firmware",
            "/tmp/fw.bin",
            "--load-fw-state",
            "/tmp/fw.state",
            "--max-calls-per-entry",
            "32",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let opts = parse_args(&cmp_args).expect("parses compare flags");
        assert_eq!(opts.load_fw_state.as_deref(), Some("/tmp/fw.state"));
        assert_eq!(opts.max_calls_per_entry, 32);
        assert!(!opts.no_count_syscalls);

        let bdiff_args: Vec<String> =
            ["boundary-diff", "game.elf", "--firmware", "/tmp/fw.bin", "--no-count-syscalls"]
                .into_iter()
                .map(String::from)
                .collect();
        let bopts = parse_args(&bdiff_args).expect("parses boundary-diff flags");
        assert!(bopts.no_count_syscalls);
        assert_eq!(bopts.max_calls_per_entry, compare::DEFAULT_MAX_CALLS_PER_ENTRY);
    }
}
