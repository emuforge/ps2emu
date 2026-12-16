//! Runs `ps2emu-core` without a window, for developers: sideloads an ELF32
//! little-endian MIPS executable straight into EE main RAM (no BIOS needed),
//! runs the core headless for N frames or until a target PC, and implements the
//! `run`, `verify`, `core`, and `reload` commands that forge's `tools/builds.py`
//! uses (`docs/development.md`).
#![forbid(unsafe_code)]

#[cfg(feature = "firmware")]
mod compare;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;
use std::time::Instant;

use ps2_types::Cycle;
use ps2emu_core::elf;
use ps2emu_core::{
    DEFAULT_SIDELOAD_SP, Machine, PowerOn, RunSummary, Settings, StopReason, VideoStandard,
};

const DEFAULT_FRAMES: usize = 60;
const DEFAULT_UNTIL_PC_FRAMES: usize = 600;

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

forge's tools/builds.py uses run, verify, core and reload to compare two builds.

  --frames N            number of frames to run (default 60, or 600 with --until-pc)
  --until-pc HEX        `run`: stop as soon as the EE PC equals HEX (alias: --stop-pc)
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
  --kputchar            `run`: print bytes written to KPUTCHAR (0x1000F180) to stderr

It ends with status 3 when the core refuses the ELF.
";

/// A requested EE memory dump range (`--dump-addr HEX:LEN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DumpRange {
    addr: u32,
    len: usize,
}

/// Parsed command-line options for `ps2emu-dev`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Options {
    command: String,
    elf_path: String,
    frames: Option<usize>,
    until_pc: Option<u32>,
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
    #[cfg(feature = "firmware")]
    firmware: Option<String>,
    #[cfg(feature = "firmware")]
    detail: usize,
    #[cfg(feature = "firmware")]
    only: Option<u32>,
}

impl Options {
    fn settings(&self) -> Settings {
        Settings {
            video: if self.pal { VideoStandard::Pal } else { VideoStandard::Ntsc },
            power_on: PowerOn { ram_fill: self.ram_fill, seed: self.seed },
        }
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
        #[cfg(feature = "firmware")]
        firmware: None,
        #[cfg(feature = "firmware")]
        detail: 0,
        #[cfg(feature = "firmware")]
        only: None,
    };

    let mut i = 0;
    while i < rest.len() {
        let flag = rest[i].as_str();
        match flag {
            "--frames" => {
                let raw = next_arg(rest, &mut i, "--frames")?;
                opts.frames = Some(raw.parse().map_err(|_| format!("--frames {raw}?"))?);
            }
            "--until-pc" | "--stop-pc" => {
                let raw = next_arg(rest, &mut i, flag)?;
                opts.until_pc = Some(parse_hex_u32(raw)?);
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
            other => return Err(format!("unknown option `{other}`")),
        }
        i += 1;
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

/// Builds a machine with the ELF loaded, returning a `refused: ...` error on bad ELFs.
fn load_machine(
    elf_bytes: &[u8],
    settings: Settings,
    sp: u32,
    headless: bool,
) -> Result<Machine, String> {
    let mut machine = Machine::with_settings(settings);
    machine.set_headless(headless);
    machine
        .load_elf_with_options(elf_bytes, settings.power_on, sp)
        .map_err(|e| format!("refused: {e}"))?;
    Ok(machine)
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
fn run_hashes(
    command: &str,
    elf_bytes: &[u8],
    settings: Settings,
    sp: u32,
    headless: bool,
    frames: usize,
    out: &mut impl Write,
) -> Result<(), String> {
    let mut machine = load_machine(elf_bytes, settings, sp, headless)?;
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
    frames: usize,
) -> Result<usize, String> {
    let mut old = load_machine(elf_bytes, settings, sp, false)?;
    let mut other = load_machine(elf_bytes, settings, sp, false)?;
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
    };
    let RunSummary { frames, cycles, pc, .. } = summary;
    format!(
        "{{\"frames\":{frames},\"cycles\":{cycles},\"pc\":\"0x{pc:08x}\",\"stop\":\"{stop_str}\",\"us\":{us:.2},\"ram\":\"{ram:016x}\"}}"
    )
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
    out
}

fn dispatch(opts: &Options, elf_bytes: &[u8]) -> Result<(), String> {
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
            let report = compare::run_compare(
                elf_bytes,
                settings,
                opts.sp,
                fw_path,
                frames,
                opts.detail,
                opts.only,
            )?;
            print!("{report}");
        }
        "info" => {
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
            for _ in 0..opts.times {
                let mut machine = load_machine(elf_bytes, settings, opts.sp, opts.headless)?;
                let start = Instant::now();
                let before = cpu_seconds(start);
                let summary = machine.run_headless(frames, opts.max_cycles, opts.until_pc);
                let elapsed_s = (cpu_seconds(start) - before).max(0.0);
                let denom = summary.frames.max(1) as f64;
                let us = elapsed_s * 1e6 / denom;
                let ram = hash_bytes(1, machine.ram());
                if opts.kputchar {
                    let text = String::from_utf8_lossy(machine.kputchar_output());
                    eprint!("{text}");
                }
                if opts.regs {
                    eprint!("{}", format_regs(&machine));
                }
                if let Some(range) = opts.dump_addr {
                    eprint!("{}", format_memory_dump(&machine, range)?);
                }
                println!("{}", format_run_json(summary, us, ram));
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
                frames,
                &mut writer,
            )?;
            println!("{frames} frames");
        }
        "reload" => {
            let checked = run_reload(elf_bytes, settings, opts.sp, frames)?;
            println!("{checked} frames after loading were the same");
        }
        other => return Err(format!("unknown command `{other}`\n\n{USAGE}")),
    }
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    if args.first().is_some_and(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return Ok(());
    }
    let opts = parse_args(args)?;
    let elf_bytes = std::fs::read(&opts.elf_path).map_err(|e| format!("{}: {e}", opts.elf_path))?;
    dispatch(&opts, &elf_bytes)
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
    fn verify_writes_32_bytes_per_frame_and_core_matches_with_headless() {
        let elf = make_spin_elf(0x0010_0000);
        let settings = Settings::default();

        let mut verify_out = Vec::new();
        run_hashes("verify", &elf, settings, DEFAULT_SIDELOAD_SP, false, 1, &mut verify_out)
            .expect("verify succeeds");
        assert_eq!(verify_out.len(), 32);

        let mut core_normal = Vec::new();
        let mut core_headless = Vec::new();
        run_hashes("core", &elf, settings, DEFAULT_SIDELOAD_SP, false, 1, &mut core_normal)
            .expect("core succeeds");
        run_hashes("core", &elf, settings, DEFAULT_SIDELOAD_SP, true, 1, &mut core_headless)
            .expect("core --headless succeeds");
        assert_eq!(core_normal.len(), 8);
        assert_eq!(core_normal, core_headless);
    }

    #[test]
    fn reload_succeeds_and_checks_frames() {
        let elf = make_spin_elf(0x0010_0000);
        let checked =
            run_reload(&elf, Settings::default(), DEFAULT_SIDELOAD_SP, 2).expect("reload succeeds");
        assert_eq!(checked, 1);
    }

    #[test]
    fn bad_elf_returns_refused_error_for_status_3() {
        let err = load_machine(b"not an elf", Settings::default(), DEFAULT_SIDELOAD_SP, false)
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
        };
        assert!(dispatch(&ok_opts, &elf).is_ok());

        let miss_opts = Options { until_pc: Some(0x0010_0040), max_cycles: Some(200), ..ok_opts };
        assert!(dispatch(&miss_opts, &elf).is_err());
    }

    #[test]
    fn memory_dump_formats_ram_and_scratchpad_and_rejects_unmapped_ranges() {
        let (elf, main_loop) = make_store_and_loop_elf(0x0010_0000);
        let mut machine =
            load_machine(&elf, Settings::default(), DEFAULT_SIDELOAD_SP, true).expect("loads");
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
            let err = dispatch(&opts, &elf).unwrap_err();
            assert!(err.contains("refuse to run"), "unexpected error for {cmd}: {err}");
        }
    }
}
