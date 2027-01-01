# Using ps2emu

How to run PlayStation 2 disc images and ELF executables, configure DualShock 2 controls and settings, manage memory cards and savestates, and use ps2emu across supported platforms.

## Starting a game

ps2emu loads these PlayStation 2 file formats directly (no separate console BIOS file is required; see [the BIOS](hw/bios.md)):

| Format | Description |
|---|---|
| `.iso` | Uncompressed DVD-ROM or CD-ROM disc image (ISO 9660 / UDF) |
| `.cue` | CD-ROM cue sheet with its companion track file(s) beside it |
| `.chd` | Compressed MAME CHD CD-ROM or DVD-ROM disc image (including v5 DVD CHD) |
| `.elf` | Standalone ELF32 little-endian MIPS executable |

PlayStation 1 discs (`SYSTEM.CNF` with `BOOT` and no `BOOT2`) are rejected with an error.

Running `ps2emu` with no arguments opens the file picker. From the command line:

```text
ps2emu [GAME] [options]
```

Options and `GAME` may appear in any order, and option values may also be written as `--name=value`.

| Option | Effect |
|---|---|
| `--fullscreen` | Start in fullscreen and save the setting |
| `--volume N` | Set output volume (`0` to `100`) for this run |
| `--cpu NAME` | Choose the CPU backend for this run (`automatic`, `jit`, or `interpreter`) |
| `--state STATE` | Start from a savestate: a slot number (`0` to `9`) or a file path |
| `--data-dir DIR` | Override where saves, memory cards, savestates, screenshots, and settings live |
| `--log LEVEL` | Log verbosity: `off`, `error`, `warn`, `info` (default), `debug`, or `trace` |
| `--frames N` | Stop after `N` frames (for unattended runs) |
| `--screenshot-at N` | Save a JPEG screenshot after `N` frames |
| `--screenshot-dir DIR` | Override where screenshots are saved (default: `screenshots/` in the data directory) |
| `--env NAME=VALUE` | Set an environment variable before the core starts |
| `--play-record FILE` | Write a session record to `FILE` when the game exits |
| `--control[=PATH]` | Open the Unix control socket at `PATH` or `$XDG_RUNTIME_DIR/emuforge/ps2emu-<pid>.sock` |
| `--core` | Run as a front-end core process controlled with JSON on stdin and stdout (takes no `GAME`, hides the menu) |
| `--install-desktop` | Install `ps2emu.desktop` and the 256x256 PNG icon into `~/.local/share` on Linux |
| `--version`, `-V` | Print the version (and build commit when stamped) and exit |
| `--help`, `-h` | Print command-line usage and exit |

Exit codes:

| Code | Meaning |
|---|---|
| `0` | Exited normally |
| `1` | The game could not start |
| `2` | The command line was invalid |
| `3` | The running game stopped with an error |

## Controls

ps2emu is gamepad-first: any standard gamepad on any port works immediately when plugged in, and the keyboard controls Player 1. DualShock 2 analog sticks, 12 pressure-sensitive buttons, and both rumble motors are supported. Every control can be remapped from the in-game menu (`Controls`) or edited in `controls.txt`.

### Hotkeys

Keyboard hotkeys work at any time, including while the menu is open. Gamepad chord hotkeys hold the `Hotkey Enable` button (`Select` by default, with a 5-frame block delay so quick taps still reach the game). All hotkeys can be customized in `hotkeys.txt`.

| Action | Keyboard | Gamepad default |
|---|---|---|
| Open / close menu | `F1` or `Escape` | `Guide`, `L3 + R3`, or `Select + Square` (`west`) |
| Save state to selected slot | `F2` | `Select + R1` |
| Load state from selected slot | `F4` | `Select + L1` |
| Previous savestate slot | `F6` | `Select + D-Pad Left` |
| Next savestate slot | `F7` | `Select + D-Pad Right` |
| Reset console | `F9` | `Select + Triangle` (`north`) |
| Toggle fullscreen | `F11`, `Alt+Enter`, or double-click | Unbound |
| Take screenshot | `F12` | `Select + R2` |
| Quit game | Menu -> `Quit` | `Select + Start` |

ps2emu is a live core (`Pace::Own`) with no replay standard, so fast forward and rewind are not active.

### Default DualShock 2 mapping

Because the DualShock 2 has dedicated analog sticks, `W`/`A`/`S`/`D` control the left stick and the arrow keys control the D-Pad independently. Twelve buttons report DualShock 2 analog pressure (`0` to `255` from analog triggers/buttons on gamepads, or `255` when pressed on a keyboard).

| DualShock 2 control | Control name | Standard gamepad | Keyboard (Player 1) | Analog pressure |
|---|---|---|---|---|
| D-Pad Up | `up` | D-Pad Up (`up`) | `ArrowUp` | Yes |
| D-Pad Down | `down` | D-Pad Down (`down`) | `ArrowDown` | Yes |
| D-Pad Left | `left` | D-Pad Left (`left`) | `ArrowLeft` | Yes |
| D-Pad Right | `right` | D-Pad Right (`right`) | `ArrowRight` | Yes |
| Cross | `cross` | South (`south`) | `Z` | Yes |
| Circle | `circle` | East (`east`) | `X` | Yes |
| Square | `square` | West (`west`) | `C` | Yes |
| Triangle | `triangle` | North (`north`) | `V` | Yes |
| L1 | `l1` | L1 / LB (`l1`) | `1` | Yes |
| R1 | `r1` | R1 / RB (`r1`) | `2` | Yes |
| L2 | `l2` | L2 / LT (`l2`) | `Q` | Yes |
| R2 | `r2` | R2 / RT (`r2`) | `E` | Yes |
| L3 | `l3` | Left Stick Click (`l3`) | `F` | No |
| R3 | `r3` | Right Stick Click (`r3`) | `H` | No |
| Select | `select` | Select / Back (`select`) | `Backspace` | No |
| Start | `start` | Start / Options (`start`) | `Enter` / `NumpadEnter` | No |
| Left Stick X | `left_stick_left`, `left_stick_right` | Left Stick X (`left_x`) | `A`, `D` | Axis |
| Left Stick Y | `left_stick_down`, `left_stick_up` | Left Stick Y (`left_y`) | `S`, `W` | Axis |
| Right Stick X | `right_stick_left`, `right_stick_right` | Right Stick X (`right_x`) | `J`, `L` | Axis |
| Right Stick Y | `right_stick_down`, `right_stick_up` | Right Stick Y (`right_y`) | `K`, `I` | Axis |

## Settings

Settings are exposed as one flat list stored in `settings.txt` and edited from the in-game menu (memory card toggles appear at the top of the `Controls` page).

| Setting (`settings.txt`) | Menu label | Values | Default | Applies |
|---|---|---|---|---|
| `fullscreen` | Fullscreen | Off, On | Off | Live |
| `aspect` | Aspect | `4:3`, `Console`, `Stretch`, `16:9` | `4:3` | Live |
| `integer_scale` | Integer scaling | Off, On | Off | Live |
| `vsync` | VSync | Off, On | Off | Live |
| `show_fps` | Show FPS | Off, On | Off | Live |
| `volume` | Volume | `0%` to `100%` (step `5%`) | `100%` | Live |
| `gpu` | Renderer | `Automatic`, `Vulkan`, `Software` | `Automatic` | At reset |
| `render_scale` | Internal resolution | `1x`, `2x`, `3x`, `4x`, `6x`, `8x` | `1x` | Live |
| `fxaa` | FXAA anti-aliasing | Off, On | Off | Live |
| `anisotropy` | Anisotropic filtering | `Off`, `2x`, `4x`, `8x`, `16x` | `Off` | Live |
| `texture_filter` | Texture filtering | `Native`, `Bilinear`, `Nearest` | `Native` | Live |
| `deinterlace` | Deinterlacing | `Bob`, `Blend`, `Weave` | `Bob` | Live |
| `region` | Region | `Auto`, `NTSC-U/C`, `NTSC-J`, `PAL` | `Auto` | At reset |
| `disc_speed` | Disc speed | `Console`, `Fast` | `Console` | Live |
| `cpu` | CPU | `Automatic`, `JIT`, `Interpreter` | `Automatic` | At reset |
| `port1_card` | Memory card 1 | Off, On (in `Controls`) | On | At reset |
| `port2_card` | Memory card 2 | Off, On (in `Controls`) | Off | At reset |
| `rumble` | Rumble | Off, On | On | Live |

Rumble pauses automatically whenever the in-game menu is open.

## Data directory and savestates

Default data directory per platform (override with `--data-dir DIR`):

| Platform | Default path |
|---|---|
| Linux | `$XDG_DATA_HOME/ps2emu` (or `~/.local/share/ps2emu`) |
| macOS | `~/Library/Application Support/ps2emu` |
| Windows | `%APPDATA%\ps2emu` |
| Android | `Android/data/org.emuforge.ps2emu/files` |

Files inside the data directory:

```text
<data-dir>/
  settings.txt                  # flat app and PlayStation 2 settings
  controls.txt                  # DualShock 2 gamepad and keyboard mappings
  hotkeys.txt                   # keyboard hotkeys and gamepad hotkey chords
  cards/
    port1.sav                   # 8 MB (8,650,752-byte) memory card in slot 1
    port2.sav                   # 8 MB (8,650,752-byte) memory card in slot 2
  states/<title-id>/
    slot0.state .. slot9.state  # ten savestate slots for each title
    slot0.bmp .. slot9.bmp      # preview picture for each occupied slot
  screenshots/
    *.jpg                       # screenshots taken with F12 or --screenshot-at
```

**Memory cards are preserved across savestates.** `cards/port1.sav` and `cards/port2.sav` store the console's raw 8 MB flash memory cards (with ECC bytes) as independent files excluded from savestates, so loading an older savestate never overwrites your memory card saves. If an existing card file has the wrong byte size, ps2emu reports the error without overwriting it.

Each title's savestates live under its canonical lowercase title ID: the disc serial (`slus-20062`) for retail PS2 discs, the 40-character lowercase SHA-1 of the `BOOT2` executable for homebrew discs, or the SHA-1 of the `.elf` file for standalone executables. See [Savestates](savestates.md) for the section format and versioning rules.

## Platform notes and front ends

- **Linux:** Published for `x86_64` and `aarch64` on both glibc (floor 2.28) and musl as standalone AppImages and `.tar.gz` archives, with native `x86_64` and `AArch64` (+ 128-bit NEON) JITs and Vulkan 1.1 hardware rendering. Run `ps2emu --install-desktop` to install `ps2emu.desktop` and the 256x256 PNG icon into `~/.local/share` so Wayland and X11 desktops match the window (`StartupWMClass=ps2emu`).
- **macOS:** Published as an Apple Silicon (`arm64`) `ps2emu.app` bundle for macOS 12 and later with bundled `libMoltenVK.dylib` (Metal-backed Vulkan 1.1 hardware rendering with trimmed startup pipeline prewarm and zero-copy `forge-gpu-picture` shared picture ring) and native `AArch64` (+ 128-bit NEON) EE, VU0/VU1, and IOP JITs on `MAP_JIT`. Bundles are ad-hoc signed rather than notarized; on first launch, allow the app in System Settings under Privacy & Security.
- **Windows:** Published as a portable `x86_64` zip with the MSVC CRT linked statically (no separate Visual C++ Redistributable required), native Win64 `x86_64` EE, VU0/VU1, and IOP JITs, and Vulkan 1.1 hardware rendering.
- **Android:** Published as an `arm64-v8a` APK (`org.emuforge.ps2emu`) with native `AArch64` (+ 128-bit NEON) EE, VU0/VU1, and IOP JITs, Vulkan 1.1 hardware rendering with app-private `VkPipelineCache` persistence, trimmed Mali startup pipeline prewarm, zero-copy `AHardwareBuffer` presentation (`forge-gpu-picture`), ADPF performance hints across hot worker/app/GS/VU1 threads, and a portrait and landscape DualShock 2 touch controls overlay (dual sticks, `L1`/`L2`/`L3`, `R1`/`R2`/`R3`, D-pad, face buttons, Select, and Start). Starting the app without arguments opens the Android file picker.
- **`forge-c` live core (`apps/ps2emu-core`):** Because PlayStation 2 is a live core (`Pace::Own`), front ends load the native `forge-c` shared library (`libps2emu_core.so` on Linux/Android, `libps2emu_core.dylib` on macOS, `ps2emu_core.dll` on Windows) published in each platform's `-core.zip` archive. It exports `emuforge_*` with waker, audio-host, zero-copy GPU sharing / DMA-BUF, embedded black DualShock 2 controller SVG and 24-hotspot layout TOML (with analog stick and `L2`/`R2` trigger gauges), icon PNG, and canonical `emuforge_identify`. ps2emu does not publish a libretro dual-export library and has no WebAssembly build yet (deferred until the interpreters are measured; see [Features](features.md)).
