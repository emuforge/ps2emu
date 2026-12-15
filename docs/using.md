# Using ps2emu

How to run games, configure controls and settings, manage savestates, and use ps2emu across supported
platforms. Replace the placeholders below as the standalone app and core modes are implemented.

## Starting a game

Document the supported game file formats, starting `ps2emu` with no arguments (file picker), and
running from the command line (`ps2emu path/to/game [options]`), along with the shared `forge-app`
CLI flags and exit codes.

## Controls

Document gamepad and keyboard support, shared emulator hotkeys (`F1`/`Escape`, `F2`/`F4`,
`F6`/`F7`, `F11`, `F12`, fast forward, rewind if stepped), and the default console controller
mapping table.

## Settings

Document the shared `forge-app` menu settings and any console-specific settings (values, defaults,
and whether they apply immediately or on reset).

## Data directory and savestates

Document where settings, controls, console saves, screenshots, and savestate slots live on Linux,
macOS, Windows, and Android, and link to [Savestates](savestates.md).

## Platform notes and front ends

Document platform-specific details (Linux glibc/musl, Windows, macOS, iOS, Android, WebAssembly)
and how to use `ps2emu` as a libretro or `forge-c` core.
