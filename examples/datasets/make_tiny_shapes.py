#!/usr/bin/env python3
"""Writes tiny_shapes/: small made-up pictures with captions, for the example of
pictures and texts (cyxgraph/pictures_and_texts/).

200 pictures of 32 x 32, each of one shape on a dark ground. What can be said of
one is its shape (4), colour (6), size (2) and place (5): no two pictures agree in
all four. captions.csv has two rows a picture, side by side, that say the same in
other words:

    file               caption                                 shape
    pictures/000.png   a large red circle on the left          circle
    pictures/000.png   left: big circle in red                 circle

The pictures are drawn by a rule and the captions are written by one, so there is
no licence to follow but the repository's.

The same files come out on every machine: a fixed seed, whole numbers, and PNG
files whose pixels are stored without compression. Python 3.8 or later, nothing
to install:

    python examples/datasets/make_tiny_shapes.py [folder]
"""

import csv
import random
import struct
import sys
import zlib
from pathlib import Path

SEED = 222
SIDE = 32
PICTURES = 200
LEVELS = 8  # shades of the ground and of the shape, so that no surface is flat

COLOURS = {"red": (230, 40, 40), "green": (40, 200, 60), "blue": (60, 90, 240), "yellow": (235, 215, 40),
           "purple": (170, 60, 210), "white": (235, 235, 235)}
PLACES = {"left": (9, 16), "right": (23, 16), "top": (16, 9), "bottom": (16, 23), "middle": (16, 16)}
SAID = {"left": "on the left", "right": "on the right", "top": "at the top", "bottom": "at the bottom",
        "middle": "in the middle"}
RADIUS = {"small": 4, "large": 8}
OTHER_WORD = {"small": "little", "large": "big"}


def inside(shape, x, y, r):
    """Whether the point x, y from the middle of a shape of radius r lies in it."""
    if shape == "circle":
        return x * x + y * y <= r * r
    if shape == "square":
        return 5 * max(abs(x), abs(y)) <= 4 * r
    if shape == "triangle":
        return -r <= y <= r and 2 * abs(x) <= y + r
    return max(abs(x), abs(y)) <= r and min(abs(x), abs(y)) * 3 <= r  # cross


def png(pixels, palette):
    """A PNG of 4 bits a pixel, its palette and its rows as they are."""
    def part(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\0" + bytes(row[x] << 4 | row[x + 1] for x in range(0, SIDE, 2)) for row in pixels)
    stored = b"\x78\x01\x01" + struct.pack("<HH", len(rows), 0xFFFF ^ len(rows)) + rows + struct.pack(">I", zlib.adler32(rows))
    return (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", SIDE, SIDE, 4, 3, 0, 0, 0)) +
            part(b"PLTE", bytes(v for colour in palette for v in colour)) + part(b"IDAT", stored) + part(b"IEND", b""))


def draw(rng, shape, colour, size, place):
    ground = rng.randrange(20, 60)
    palette = [(ground + 3 * i,) * 3 for i in range(LEVELS)]
    palette += [tuple(v * (93 + i) // 100 for v in COLOURS[colour]) for i in range(LEVELS)]
    middle_x, middle_y = (at + rng.randrange(-1, 2) for at in PLACES[place])
    return png([[LEVELS * inside(shape, x - middle_x, y - middle_y, RADIUS[size]) + rng.randrange(LEVELS)
                 for x in range(SIDE)] for y in range(SIDE)], palette)


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "tiny_shapes"
    (folder / "pictures").mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    every = [(shape, colour, size, place) for shape in ("circle", "square", "triangle", "cross") for colour in COLOURS
             for size in RADIUS for place in PLACES]
    rng.shuffle(every)
    with open(folder / "captions.csv", "w", newline="", encoding="utf-8") as out:
        table = csv.writer(out, lineterminator="\n")
        table.writerow(["file", "caption", "shape"])
        for number, (shape, colour, size, place) in enumerate(every[:PICTURES]):
            name = f"pictures/{number:03d}.png"
            (folder / name).write_bytes(draw(rng, shape, colour, size, place))
            table.writerow([name, f"a {size} {colour} {shape} {SAID[place]}", shape])
            table.writerow([name, f"{place}: {OTHER_WORD[size]} {shape} in {colour}", shape])
    print(f"{PICTURES} pictures and {2 * PICTURES} captions in {folder}")


if __name__ == "__main__":
    main()
