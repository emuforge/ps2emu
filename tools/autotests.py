#!/usr/bin/env python3
"""Runs every ps2autotests program and compares what it prints with what a console printed.

    tools/autotests.py [BIN] [--tests DIR] [-j N] [--only TEXT] [--show N] [--cpu MODE]

BIN is a `ps2emu-dev`, target/release/ps2emu-dev when it is not given. The tests are outside the
repository, in $PS2_TESTS/ps2autotests or ~/emuforge/ps2-tests/ps2autotests, at the commit that
ATTRIBUTION.md names. Their programs are in that repository, so nothing is built.

Each program runs twice: compiled, as games run, with VIF1, VU1 and the GIF on the graphics
thread, and interpreted. The two are counted apart. --cpu runs only one of them.

A test passes when its output is the recorded one, byte for byte apart from line ends, and it
ended by itself. Output is compared up to the first `-- TEST END`, where the suite's own recorder
(gentest.py) stopped reading the console: what a program prints after it is not known. KNOWN lists
the lines that are known to differ, and why: the command succeeds when exactly those differ, so
that a change for the worse and one for the better are both seen.
"""

import argparse
import concurrent.futures
import difflib
import json
import os
import pathlib
import platform
import subprocess
import sys

COMMIT = "97469ffbed8631277b94e28d01dabd702aa97ef3"
ROOT = pathlib.Path(__file__).resolve().parent.parent
MODES = {"compiled": "jit", "interpreted": "interpreter"}
EFU = "last place of the EFU's quotients (ERCPR, ERSQRT, ERLENG)"
# For each mode, the programs that differ: how many lines, and why.
KNOWN = {
    "compiled": {
        "vu/lower/efu.elf": (6, EFU),
    },
    "interpreted": {
        "vu/lower/efu.elf": (6, EFU),
    },
}
if platform.machine().lower() in ("arm64", "aarch64"):
    KNOWN["compiled"] |= {
        "vu/lower/fdivdelay.elf": (24, "no FMAC stalls in compiled code: Q changes up to 3 pairs late"),
        "vu/games/triace.elf": (1, "a plain NEON sum keeps bits that the VU's aligner drops"),
    }
END = "-- TEST END"
CYCLES = 1_000_000_000


def run(binary, program, tests, mode):
    """(name, lines that differ, difference, how it ended)"""
    name = str(program.relative_to(tests))
    command = [binary, "run", program, "--bios", "--headless", "--kputchar", "--frames", "100000",
               "--max-cycles", str(CYCLES), "--cpu", MODES[mode]]
    try:
        done = subprocess.run(command, capture_output=True, timeout=50)
    except subprocess.TimeoutExpired:
        return name, -1, [], "no end within 50 seconds"
    try:
        stop = json.loads(done.stdout.splitlines()[-1])["stop"]
    except (IndexError, KeyError, ValueError):
        return name, -1, [], f"status {done.returncode}: " + done.stderr.decode(errors="replace")[-200:]
    ours = done.stderr.decode(errors="replace").replace("\r\n", "\n").splitlines()
    if END in ours:
        ours = ours[:ours.index(END) + 1]
    want = program.with_suffix(".expected").read_text(errors="replace").replace("\r\n", "\n").splitlines()
    difference = list(difflib.unified_diff(want, ours, "console", "ours", lineterm="", n=0))
    lost = sum(line.startswith("-") for line in difference[2:])
    gained = sum(line.startswith("+") for line in difference[2:])
    # With no line too many or too few, the lines are compared in place.
    in_place = sum(w != o for w, o in zip(want, ours)) if len(want) == len(ours) else max(lost, gained)
    return name, in_place, difference, stop


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", nargs="?", default=ROOT / "target/release/ps2emu-dev")
    folder = os.environ.get("PS2_TESTS", pathlib.Path.home() / "emuforge/ps2-tests")
    parser.add_argument("--tests", type=pathlib.Path, default=pathlib.Path(folder) / "ps2autotests")
    parser.add_argument("-j", "--jobs", type=int, default=7)
    parser.add_argument("--only", default="", help="only tests with this in their path")
    parser.add_argument("--cpu", choices=MODES, help="only this mode")
    parser.add_argument("--show", type=int, default=6, help="lines of each difference to print")
    options = parser.parse_args()

    tests = options.tests / "tests"
    programs = sorted(p for p in tests.glob("**/*") if p.suffix in (".elf", ".irx") and options.only in str(p.relative_to(tests)))
    if not programs:
        sys.exit(f"no test programs in {tests}: fetch ps2autotests at {COMMIT}")
    head = subprocess.run(["git", "-C", options.tests, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        sys.exit(f"{options.tests} is at {head or 'no commit'}, not at {COMMIT}")
    missing = [p for p in programs if not p.with_suffix(".expected").exists()]
    if missing:
        sys.exit(f"no recorded output for {missing}")

    modes = [options.cpu] if options.cpu else list(MODES)
    jobs = [(mode, p) for mode in modes for p in programs]
    with concurrent.futures.ThreadPoolExecutor(options.jobs) as pool:
        results = list(pool.map(lambda job: run(options.binary, job[1], tests, job[0]), jobs))
    unexpected = 0
    for mode in modes:
        ran = [r for (m, _), r in zip(jobs, results) if m == mode]
        counts = []
        for kind, part in ((".elf", "EE"), (".irx", "IOP")):
            here = [r for r in ran if r[0].endswith(kind)]
            if here:
                passed = sum(r[1] == 0 and r[3] == "exit" for r in here)
                counts.append(f"{part} {passed} of {len(here)}")
        print(f"{mode}: {', '.join(counts)} match the console")
        for name, lines, difference, stop in ran:
            known, why = KNOWN[mode].get(name, (0, ""))
            if lines == known and stop == "exit":
                if known:
                    print(f"  {name}: {lines} lines differ, as known: {why}")
                continue
            unexpected += 1
            print(f"  {name}: {lines} lines differ ({known} known), ended by: {stop}")
            for line in difference[2:2 + options.show]:
                print("     ", line)
    sys.exit(1 if unexpected else 0)


if __name__ == "__main__":
    main()
