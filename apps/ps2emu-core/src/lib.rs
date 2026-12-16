//! PlayStation 2 emulator shared library exporting emuforge's C API (`forge-c` v0.2).
//!
//! Exports only `emuforge_*` symbols via [`forge_c::export!`] (no libretro
//! export; PlayStation 2 is a live core). All emulation logic and assets live
//! in [`ps2emu`].

forge_c::export!(ps2emu::CORE, ps2emu::ASSETS);

#[cfg(test)]
mod tests;
