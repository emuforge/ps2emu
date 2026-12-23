#!/usr/bin/env python3
"""Finds fields in which part of the picture jumps and does not follow from the fields around it.

    tools/motion.py BIN DISC STATE [--press FIELD:BUTTON:LENGTH]... [--frames N] [--out DIR] [-- OPTIONS]
    tools/motion.py --fields DIR [--out DIR]
    tools/motion.py --self-test

BIN is a `ps2emu-dev`. It runs from the savestate STATE with the given presses, and every field is
judged. OPTIONS go to BIN. The sheets are pictures of a game, so DIR is outside the repository
(the default is in the temporary folder), and nothing in it is committed.

How a field is judged: the picture is cut into blocks of 32x32 pixels. Each block is looked for up to
32 pixels away in the field before and in the one after, and what is left over is its difference. A
block is odd when it is in neither of them, or when both have something there that it lacks, while the
two agree with each other. The same is done for a picture that stays for two fields, as games that draw 30 pictures a second show each one twice.
So a thing that moves, a camera that pans and a cut to another scene are not odd. A flash of one or two
fields is, and so is a very fast move over a still background: look at the sheet.

What it cannot see: a fault that stays for three fields or more, one that is smaller than a few
blocks, and a thing that jumps to a new place and stays there.

It needs numpy and Pillow, and exits with 1 when a field is flagged.
"""

import argparse
import concurrent.futures
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parent.parent
WIDTH, HEIGHT, BLOCK, REACH = 160, 112, 8, 8  # of the reduced picture, a quarter of 640x448
STRONGEST = 6  # blocks that a field's score is the mean of
# In Soulcalibur II, fields with a misplaced or missing fighter scored 16.0, 15.1 and 7.6, and two runs
# without such a field up to 5.2 and once 6.5.
LIMIT = 5.5


def small(path):
    with Image.open(path) as picture:
        reduced = picture.convert("RGB").resize((WIDTH, HEIGHT), Image.BOX)
    return numpy.asarray(reduced).astype(numpy.int16)


def spread(picture, choose):
    """The least or the greatest value of each channel among a pixel and its eight neighbours."""
    around = numpy.pad(picture, ((1, 1), (1, 1), (0, 0)), mode="edge")
    places = [around[y : y + HEIGHT, x : x + WIDTH] for y in range(3) for x in range(3)]
    return choose.reduce(places)


def difference(a, b):
    """For each block of `a`, how far it is from the most similar place in `b`, 0 to 255.

    A pixel is compared with the range of its neighbours too, so that thin lines, which shimmer when
    the camera moves, do not count, and every second place is enough.
    """
    margin = ((REACH, REACH), (REACH, REACH), (0, 0))
    low = numpy.pad(spread(b, numpy.minimum), margin, mode="edge")
    high = numpy.pad(spread(b, numpy.maximum), margin, mode="edge")
    best = numpy.full((HEIGHT // BLOCK, WIDTH // BLOCK), 255.0)
    for y in range(0, 2 * REACH + 1, 2):
        for x in range(0, 2 * REACH + 1, 2):
            place = numpy.s_[y : y + HEIGHT, x : x + WIDTH]
            off = numpy.maximum(numpy.maximum(a - high[place], low[place] - a), 0)
            blocks = off.sum(2, dtype=numpy.int32).reshape(HEIGHT // BLOCK, BLOCK, WIDTH // BLOCK, BLOCK)
            numpy.minimum(best, blocks.sum((1, 3)) / (3 * BLOCK * BLOCK), out=best)
    return best


def judge(pictures):
    """How odd each block is in the pictures between the first and the last given."""
    before, inside, after = pictures[0], pictures[1:-1], pictures[-1]
    own = [numpy.minimum(difference(p, before), difference(p, after)) for p in inside]
    gone = [numpy.minimum(difference(before, p), difference(after, p)) for p in inside]
    odd = numpy.maximum(numpy.minimum.reduce(own), numpy.minimum.reduce(gone))
    return odd - difference(before, after)


def score(odd):
    return float(numpy.sort(odd.ravel())[-STRONGEST:].mean())


def look(pictures, jobs):
    """[(field, how many fields it lasts, score, blocks)], the strongest of each group of fields that touch."""
    work = [(f, n) for n in (1, 2) for f in range(1, len(pictures) - n)]
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        judged = pool.map(judge, [pictures[f - 1 : f + n + 1] for f, n in work], chunksize=8)
        found = [(f, n, score(odd), odd) for (f, n), odd in zip(work, judged)]
    flagged, taken = [], set()
    for entry in sorted(found, key=lambda e: -e[2]):
        if entry[2] < LIMIT:
            break
        if not taken & set(range(entry[0] - 1, entry[0] + entry[1] + 1)):
            flagged.append(entry)
        taken |= set(range(entry[0], entry[0] + entry[1]))
    return sorted(flagged, key=lambda e: e[0]), found


def sheet(paths, entry, out):
    field, length, strength, odd = entry
    shown = range(max(0, field - 2), min(len(paths), field + length + 2))
    page = Image.new("RGB", (480 * 3, 356 * ((len(shown) + 2) // 3)))
    draw = ImageDraw.Draw(page)
    for place, f in enumerate(shown):
        x, y = place % 3 * 480, place // 3 * 356
        with Image.open(paths[f]) as picture:
            page.paste(picture.convert("RGB").resize((480, 336)), (x, y + 20))
        inside = field <= f < field + length
        draw.text((x + 4, y + 4), f"field {f}" + (f"  score {strength:.1f}" if inside else ""), "white")
        for by, bx in numpy.argwhere(odd >= LIMIT) if inside else []:
            left, top = x + bx * 24, y + 20 + by * 24
            draw.rectangle((left, top, left + 23, top + 23), outline="yellow")
    name = out / f"field-{field:04}.jpg"
    page.save(name, quality=88)
    return name


def self_test(jobs):
    """A thing walks over a background that pans. It must be flagged only where it is misplaced."""
    noise = numpy.random.default_rng(1)
    coarse = noise.integers(40, 200, (HEIGHT // 4 + 1, WIDTH // 2, 3), dtype=numpy.uint8)
    world = numpy.asarray(Image.fromarray(coarse).resize((WIDTH * 2, HEIGHT), Image.BILINEAR))

    def scene(f, moved=0, there=True):
        picture = world[:, f * 2 : f * 2 + WIDTH].astype(numpy.int16).copy()
        x = 20 + f * 2 + moved
        if there:
            picture[40:80, x : x + 20] = (230, 20, 20)
        return picture

    def flagged(wrong, twice=False, cut=None, gone=None):
        step = 2 if twice else 1
        fields = [scene(f // step, 60 if f in wrong else 0, f != gone) for f in range(30)]
        if cut:
            fields[cut:] = [255 - picture for picture in fields[cut:]]
        return [(f, n) for f, n, *_ in look(fields, jobs)[0]]

    cases = [
        ("a walk and a pan", flagged([]), []),
        ("one wrong field", flagged([12]), [(12, 1)]),
        ("two wrong fields, each picture shown twice", flagged([12, 13], twice=True), [(12, 2)]),
        ("a field without the thing", flagged([], gone=12), [(12, 1)]),
        ("a cut to another scene", flagged([], cut=15), []),
    ]
    for name, got, wanted in cases:
        print(f"{'ok' if got == wanted else 'FAILED'}: {name}: {got}")
    return 0 if all(got == wanted for _, got, wanted in cases) else 1


def run(options, folder):
    command = [options.bin, "run", options.disc, "--bios", "--memcard", "--gpu", "vulkan"]
    command += ["--load-state", options.state, "--frames", str(options.frames)]
    command += ["--diag-last", str(options.frames), "--dump-frame", f"{folder}/{{f}}.jpg"]
    for press in options.press:
        command += ["--press", press]
    done = subprocess.run(command + options.options, capture_output=True, text=True, errors="replace")
    ram = re.search(r'"ram":"(\w+)"', done.stdout + done.stderr)
    if done.returncode or not ram:
        sys.exit(f"{options.bin} failed:\n{(done.stdout + done.stderr)[-2000:]}")
    return ram[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bin", nargs="?")
    parser.add_argument("disc", nargs="?")
    parser.add_argument("state", nargs="?")
    parser.add_argument("--press", action="append", default=[], metavar="FIELD:BUTTON:LENGTH")
    parser.add_argument("--frames", type=int, default=260)
    parser.add_argument("--fields", type=pathlib.Path, help="judge the pictures 0000.jpg and on in this folder")
    parser.add_argument("--out", type=pathlib.Path, help="folder for the sheets")
    parser.add_argument("--top", type=int, default=0, help="also list the N highest scores")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("-j", "--jobs", type=int, default=min(7, os.cpu_count() or 1))
    given = sys.argv[1:]
    end = given.index("--") if "--" in given else len(given)
    options = parser.parse_args(given[:end])
    options.options = given[end + 1 :]
    if options.self_test:
        return self_test(options.jobs)
    if not options.fields and not options.state:
        parser.error("BIN, DISC and STATE, or --fields DIR")
    out = options.out or pathlib.Path(tempfile.mkdtemp(prefix="motion-"))
    if ROOT in [out.resolve(), *out.resolve().parents]:
        parser.error("--out is inside the repository, and the sheets are pictures of a game")
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fields-", dir=out) as folder:
        source = options.fields or pathlib.Path(folder)
        if not options.fields:
            print(f"RAM {run(options, folder)}")
        paths = sorted(p for p in source.glob("*.jpg") if p.stem.isdigit())
        if not options.fields:
            paths = paths[: options.frames]  # the last picture is written twice
        with concurrent.futures.ThreadPoolExecutor(options.jobs) as pool:
            pictures = list(pool.map(small, paths))
        flagged, found = look(pictures, options.jobs)
        repeated = sum(numpy.abs(a - b).mean() < 0.5 for a, b in zip(pictures, pictures[1:]))
        for entry in flagged:
            lasts = "" if entry[1] == 1 else f" to {entry[0] + 1}"
            print(f"field {entry[0]}{lasts}: score {entry[2]:.1f}, {sheet(paths, entry, out)}")
    print(f"{len(paths)} fields, {repeated} the same as the one before, {len(flagged)} flagged")
    for f, n, strength, _ in sorted(found, key=lambda e: -e[2])[: options.top]:
        print(f"  field {f}, {n} long: {strength:.1f}")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
