# Releasing

What the repository's workflows build, and where it ends up. Keep this page aligned with
`.github/workflows/ci.yml` and `.github/workflows/report.yml`.

## Pre-releases and stable releases

A push to `main` runs `ci.yml`, which calls `emuforge/forge`'s shared `emulator.yml` and
`emulator-release.yml` workflows. When every job passes, CI publishes a GitHub pre-release named by
the 7-character commit SHA (`ps2emu-<commit>-...`). Pushing a version tag (such as `0.1.0`) through
`./harness release ps2emu <version> --yes` publishes a stable release with clean filenames
(`ps2emu-<platform>...`) and build provenance attestations (`gh attestation verify`).

Update [Releases](releases.md) with a `## <version>` section on `main` before cutting any version
tag.

## Published artifacts

Replace this section with a table of every artifact published by `ci.yml` (Linux glibc/musl
x86-64/arm64, macOS, Windows, iOS, Android, libretro / `forge-c` cores, WebAssembly, `SHA256SUMS`,
and `ci-report.json`).

## Local release builds

Document the sibling `../forge/release/build-*.sh` and `check-*.sh` commands for reproducing
release packages locally.

## Workflows

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | pull requests, pushes to `main`, version tags | calls `emuforge/forge`'s `emulator.yml` and `emulator-release.yml` |
| `report.yml` | completion of `ci.yml` | calls `emuforge/forge`'s `build-report.yml` to attach `ci-report.json`, notify Discord, and refresh hub and site |
