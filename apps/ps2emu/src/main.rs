//! Standalone PlayStation 2 emulator binary.
//!
//! Registers desktop metadata ([`ps2emu::DESKTOP`]) and launches `forge-app`'s
//! standalone mode using [`ps2emu::EMULATOR`] and [`ps2emu::load_path`].
#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    forge_app::desktop::set(ps2emu::DESKTOP);
    forge_app::standalone::main_with_paths(&ps2emu::EMULATOR, ps2emu::load_path)
}
