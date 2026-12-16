//! Unattended batch runner and interactive session lab for `ps2emu`.
//!
//! Built on `forge-lab`, `ps2-core`, `ps2-bios`, `forge-disc`, and
//! `jpeg-encoder`. Opens all game media strictly read-only, runs each swept
//! title in an isolated subprocess with a wall-clock timeout, refuses titles
//! listed in `forge_lab::data::BLOCKED`, and refuses to `pack` builds stamped
//! with `-dirty` by `build.rs`.
#![forbid(unsafe_code)]

mod identify;
mod server;
mod session;
mod sweep;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use forge_lab::report::Outcome;

const LONGEST_SECONDS: u64 = 3600;
const MAX_JOBS: u64 = 256;
const DEFAULT_OUT: &str = "local/lab";
const DEFAULT_SERVE_OUT: &str = "local/lab/serve";

const USAGE: &str = "\
usage:
  ps2emu-lab identify GAME|FOLDER...
      identify PlayStation 2 discs (.iso/.cue/.chd) and standalone .elf files
  ps2emu-lab sweep GAME|FOLDER... [--jobs N] [--seconds N] [--again OUTCOME] [--out DIR]
      run each title in its own subprocess with a wall-clock timeout, writing
      sweep.json and up to 2 JPEG pictures per release
  ps2emu-lab summary [--out DIR]
      group sweep outcomes and failure causes by normalized signature
  ps2emu-lab pack FOLDER --database DIR [--out DIR]
      validate runs against DIR/titles.json and write a publishable batch JSON
      and pictures tar to new FOLDER (refuses -dirty builds)
  ps2emu-lab serve GAME [--out DIR]
      open GAME read-only and accept interactive commands on OUT/socket
  ps2emu-lab ask SOCKET COMMAND...
      send semicolon-separated forge-lab commands to a running serve socket
  ps2emu-lab reload GAME [--seconds N] [--frames N]
      run two headless consoles, reload state halfway, and verify frames match

OUTCOME: running relaunched exited fatal boot-error crashed hung
DIR defaults to local/lab (local/lab/serve for serve). Games are opened read-only.
";

#[derive(Debug)]
struct ParsedArgs {
    plain: Vec<String>,
    options: BTreeMap<String, String>,
    flags: BTreeSet<String>,
}

impl ParsedArgs {
    fn parse(args: &[String], known_opts: &[&str], known_flags: &[&str]) -> Result<Self, String> {
        let mut plain = Vec::new();
        let mut options = BTreeMap::new();
        let mut flags = BTreeSet::new();
        let mut iter = args.iter();
        while let Some(arg) = iter.next() {
            match arg.strip_prefix("--") {
                None => plain.push(arg.clone()),
                Some(name) if known_opts.contains(&name) => {
                    let value = iter.next().ok_or_else(|| format!("--{name} needs a value"))?;
                    options.insert(name.to_owned(), value.clone());
                }
                Some(name) if known_flags.contains(&name) => {
                    flags.insert(name.to_owned());
                }
                Some(name) => return Err(format!("unknown option --{name}")),
            }
        }
        Ok(Self { plain, options, flags })
    }

    fn number(&self, name: &str, default: u64, min: u64, max: u64) -> Result<u64, String> {
        let Some(raw) = self.options.get(name) else {
            return Ok(default);
        };
        raw.parse::<u64>()
            .ok()
            .filter(|n| (min..=max).contains(n))
            .ok_or_else(|| format!("--{name} must be an integer from {min} to {max}"))
    }

    fn out(&self, default: &str) -> PathBuf {
        self.options.get("out").map_or_else(|| PathBuf::from(default), PathBuf::from)
    }

    fn one_path(&self) -> Result<&Path, String> {
        match self.plain.as_slice() {
            [one] => Ok(Path::new(one)),
            _ => Err("exactly one path is required".into()),
        }
    }
}

fn cmd_identify(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &[], &[])?;
    let files = identify::find_games(&parsed.plain)?;
    let mut errors = 0usize;
    for path in &files {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        match identify::identify_path(path) {
            Ok(ident) => {
                let serial = ident.serial.as_deref().unwrap_or("-");
                let region = ident.region.as_deref().unwrap_or("-");
                let version = ident.version.as_deref().unwrap_or("-");
                println!(
                    "{}\t{}\t{serial}\t{region}\t{version}\t{}\t{name}",
                    ident.id, ident.release, ident.label
                );
            }
            Err(why) => {
                eprintln!("{name}: {why}");
                errors += 1;
            }
        }
    }
    if errors > 0 && errors == files.len() {
        return Err(format!("failed to identify all {errors} file(s)"));
    }
    Ok(())
}

fn cmd_sweep(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &["jobs", "seconds", "again", "out"], &["run-one"])?;
    let seconds = parsed.number("seconds", 60, 1, LONGEST_SECONDS)?;
    let out = parsed.out(DEFAULT_OUT);

    if parsed.flags.contains("run-one") {
        let game = parsed.one_path()?;
        let _ = sweep::run_one_with_commit(game, seconds, &out, sweep::COMMIT)?;
        return Ok(());
    }

    let jobs = usize::try_from(parsed.number("jobs", 4, 1, MAX_JOBS)?).unwrap_or(1);
    let again = parsed
        .options
        .get("again")
        .map(|name| {
            Outcome::ALL
                .into_iter()
                .find(|o| o.name() == name)
                .ok_or_else(|| format!("unknown outcome '{name}'"))
        })
        .transpose()?;
    sweep::sweep(&parsed.plain, jobs, seconds, again, &out)
}

fn cmd_summary(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &["out"], &[])?;
    if !parsed.plain.is_empty() {
        return Err("summary takes no positional arguments, only --out DIR".into());
    }
    sweep::print_summary(&parsed.out(DEFAULT_OUT));
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &["database", "out"], &[])?;
    let to = parsed.one_path()?;
    let database = parsed.options.get("database").ok_or("--database DIR is required")?;
    let out = parsed.out(DEFAULT_OUT);
    let _ = sweep::pack_with_commit(to, Path::new(database), &out, sweep::COMMIT)?;
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &["out"], &[])?;
    let game = parsed.one_path()?;
    let out = parsed.out(DEFAULT_SERVE_OUT);
    server::serve(game, &out)
}

fn cmd_ask(args: &[String]) -> Result<(), String> {
    let Some((socket, rest)) = args.split_first() else {
        return Err("ask requires SOCKET COMMAND...".into());
    };
    if rest.is_empty() {
        return Err("ask requires at least one COMMAND".into());
    }
    let line = rest.join(" ");
    let reply = server::ask(Path::new(socket), &line)?;
    println!("{reply}");
    Ok(())
}

fn cmd_reload(args: &[String]) -> Result<(), String> {
    let parsed = ParsedArgs::parse(args, &["seconds", "frames"], &[])?;
    let game = parsed.one_path()?;
    let seconds = parsed.number("seconds", 2, 1, LONGEST_SECONDS)?;
    let frames = if parsed.options.contains_key("frames") {
        let n = parsed.number("frames", 2, 2, LONGEST_SECONDS * 60)?;
        Some(u32::try_from(n).unwrap_or(u32::MAX))
    } else {
        None
    };
    let checked = sweep::reload(game, seconds, frames)?;
    println!("{checked} frames matched after reload");
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    let Some((command, rest)) = args.split_first() else {
        eprint!("{USAGE}");
        return Err("no command given".into());
    };
    match command.as_str() {
        "identify" => cmd_identify(rest),
        "sweep" => cmd_sweep(rest),
        "summary" => cmd_summary(rest),
        "pack" => cmd_pack(rest),
        "serve" => cmd_serve(rest),
        "ask" => cmd_ask(rest),
        "reload" => cmd_reload(rest),
        "help" | "--help" | "-h" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command '{other}'; see ps2emu-lab help")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("ps2emu-lab: {why}");
            ExitCode::FAILURE
        }
    }
}
