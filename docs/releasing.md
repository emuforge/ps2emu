# Releasing

What the repository's workflows build, and where it ends up. This page stays aligned with
`.github/workflows/ci.yml` and `.github/workflows/report.yml`.

## Pre-releases and stable releases

A push to `main` runs `ci.yml`, which calls `emuforge/forge`'s shared `emulator.yml` and
`emulator-release.yml` workflows (with `linux_arm64: true`, `linux_musl: true`, `macos: true`,
`macos_archs: arm64`, `macos_moltenvk: true`, and `windows: true`). When every job passes,
CI publishes a GitHub pre-release named by the 7-character commit SHA (`ps2emu-<commit>-...`).

Pushing a version tag (such as `0.2.1`) through `./harness release ps2emu <version> --yes`
publishes a stable release with clean filenames (`ps2emu-...`, omitting the commit SHA so
`/releases/latest/download/...` stays constant) and GitHub build provenance attestations. Verify
any downloaded release artifact with:

```text
gh attestation verify <file> --repo emuforge/ps2emu --signer-repo emuforge/forge
```

Update [Releases](releases.md) with a `## <version>` section on `main` and wait for `main` CI to
pass before cutting any version tag (or pass `--with-main` to `./harness release` to send `main`
and the version tag together in a single CI build).

## Published artifacts

In the table below, `<prefix>` is `ps2emu-<commit>` on pre-releases from `main` (or
`ps2emu-<tag>` on pre-release tags containing `-`), and `ps2emu` on stable version tags.

| Platform | Artifact | Contents |
|---|---|---|
| Linux x86_64 (glibc 2.28+) | `<prefix>-x86_64-linux-glibc.AppImage` | Standalone `ps2emu` AppImage with desktop entry, icon, and license texts |
| Linux x86_64 (glibc 2.28+) | `<prefix>-x86_64-linux-glibc.tar.gz` | Standalone `ps2emu` tarball with license texts |
| Linux x86_64 (glibc 2.28+) | `<prefix>-x86_64-linux-core.zip` | Pure `forge-c` live core (`libps2emu_core.so`) |
| Linux x86_64 (glibc 2.28+) | `<prefix>-x86_64-linux-lab.tar.gz` | Unattended batch runner (`ps2emu-lab`) |
| Linux aarch64 (glibc 2.28+) | `<prefix>-aarch64-linux-glibc.AppImage` | Standalone `ps2emu` AppImage |
| Linux aarch64 (glibc 2.28+) | `<prefix>-aarch64-linux-glibc.tar.gz` | Standalone `ps2emu` tarball |
| Linux aarch64 (glibc 2.28+) | `<prefix>-aarch64-linux-core.zip` | Pure `forge-c` live core (`libps2emu_core.so`) |
| Linux aarch64 (glibc 2.28+) | `<prefix>-aarch64-linux-lab.tar.gz` | Unattended batch runner (`ps2emu-lab`) |
| Linux x86_64 (musl) | `<prefix>-x86_64-linux-musl.AppImage` | Standalone musl `ps2emu` AppImage |
| Linux x86_64 (musl) | `<prefix>-x86_64-linux-musl.tar.gz` | Standalone musl `ps2emu` tarball |
| Linux x86_64 (musl) | `<prefix>-x86_64-linux-musl-core.zip` | Pure `forge-c` musl core (`libps2emu_core.so`) |
| Linux x86_64 (musl) | `<prefix>-x86_64-linux-musl-lab.tar.gz` | Unattended musl batch runner (`ps2emu-lab`) |
| Linux aarch64 (musl) | `<prefix>-aarch64-linux-musl.AppImage` | Standalone musl `ps2emu` AppImage |
| Linux aarch64 (musl) | `<prefix>-aarch64-linux-musl.tar.gz` | Standalone musl `ps2emu` tarball |
| Linux aarch64 (musl) | `<prefix>-aarch64-linux-musl-core.zip` | Pure `forge-c` musl core (`libps2emu_core.so`) |
| Linux aarch64 (musl) | `<prefix>-aarch64-linux-musl-lab.tar.gz` | Unattended musl batch runner (`ps2emu-lab`) |
| Android arm64 | `<prefix>-arm64-android.apk` | Signed Android APK (`org.emuforge.ps2emu`) |
| Android arm64 | `<prefix>-arm64-android-core.zip` | Pure `forge-c` Android core (`libps2emu_core.so`) |
| macOS arm64 (Apple Silicon) | `<prefix>-arm64-macos.zip` | Ad-hoc signed `ps2emu.app` bundle (macOS 12+) with bundled `libMoltenVK.dylib` (`packaging/macos/ps2emu.entitlements` ready for hardened-runtime `MAP_JIT` signing) |
| macOS arm64 (Apple Silicon) | `<prefix>-arm64-macos-core.zip` | Pure `forge-c` arm64 core (`libps2emu_core.dylib`) |
| Windows x86_64 | `<prefix>-x86_64-windows.zip` | Portable `ps2emu/ps2emu.exe` folder (static MSVC CRT) |
| Windows x86_64 | `<prefix>-x86_64-windows-core.zip` | Pure `forge-c` Windows core (`ps2emu_core.dll`) |
| Checksums | `SHA256SUMS` | SHA-256 checksums for every published artifact |
| CI report | `ci-report.json` | Attached by `report.yml` after `ci.yml` finishes (not in `SHA256SUMS`) |
| Provenance | GitHub attestations | Signed SLSA build provenance for `dist/*`, verified via `gh attestation verify` |

Stripped Linux debug symbols (`debug-linux-*`) and Windows PDBs are kept as CI run artifacts (14 days
for nightlies, 90 days for stable version tags) rather than published release assets, so player
downloads stay small while crash backtraces remain symbolizable.

Because `ps2emu` is a live core (`apps/ps2emu-core`) with no `apps/ps2emu-libretro` or
`apps/ps2emu-wasm` crate, `emulator-release.yml` publishes `-core.zip` archives in place of
libretro zips and skips WebAssembly packaging. iOS packaging is not enabled in `ci.yml`.

## Local release builds

With a sibling checkout of `emuforge/forge` at `../forge`, every CI release package can be built
and smoke-tested locally (nothing is uploaded or pushed):

```text
# Linux glibc (x86_64 or aarch64, matching host architecture)
../forge/release/build-linux.sh .
../forge/release/check-linux.sh ps2emu target/release-linux/dist "$(git rev-parse --short=7 HEAD)-local"

# Linux musl
LIBC=musl ../forge/release/build-linux.sh .
LIBC=musl ../forge/release/check-linux.sh ps2emu target/release-linux-musl/dist "$(git rev-parse --short=7 HEAD)-local"

# Android arm64 (requires ANDROID_HOME)
../forge/release/build-android.sh . "$(git rev-parse --short=7 HEAD)-local"

# macOS (run on Apple Silicon macOS with Homebrew molten-vk)
ARCHS=arm64 MOLTENVK=brew ../forge/release/build-macos.sh .

# Windows (run on Windows in Git Bash / MSYS2)
../forge/release/build-windows.sh .
```

## Workflows

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | pull requests, pushes to `main`, version tags | calls `emuforge/forge`'s `emulator.yml` (format, clippy, tests, cargo-deny, `forge-docs`) and `emulator-release.yml` (`linux_arm64: true`, `linux_musl: true`, `macos: true`, `macos_archs: arm64`, `macos_moltenvk: true`, `windows: true`) |
| `report.yml` | completion of `ci.yml` | calls `emuforge/forge`'s `build-report.yml` to attach `ci-report.json`, notify Discord, and refresh hub and site |
