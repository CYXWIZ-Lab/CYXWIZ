#!/usr/bin/env python3
"""Writes noisy_digits/: a voice under three noises, and the same voice without
them, to clean with the noise removal example
(cyxgraph/noise_removal/noise_removal.cyxgraph).

  clean.wav   the digits 3 1 4 1 5 9 2 6, spoken by one person
  fan.wav     the same with a fan beside it: its air, and the drone of the blades
  shower.wav  with running water: a bright, steady hiss
  wind.wav    with wind on the microphone: a dull roar in gusts

The voice is speaker "lucas" of spoken_digits/ (Free Spoken Digit Dataset, CC
BY-SA 4.0), a voice the example's training never hears: its Data Split keeps it
for the Test part. The noises are made here, and none of them is in
noises_and_rooms/, so the training never hears them either. In each noisy file
the voice stands 5 dB above the noise.

All files are 8 kHz, one channel, 16 bits. The same files come out on every
machine: a fixed seed, and only operations whose result IEEE 754 fixes (see
make_tiny_speech.py, whose sine table this uses). Python 3.8 or later, nothing
to install:

    python examples/datasets/make_noisy_digits.py [folder]
"""

import math
import random
import struct
import sys
import wave
from pathlib import Path

from make_noises_and_rooms import low_pass, white
from make_tiny_speech import sine

SEED = 251214
RATE = 8000
DIGITS = "31415926"
SPEAKER = "lucas"
PAUSE = 0.3  # seconds before, between and after the digits
PEAK = 0.4
FIVE_DB = 0.5623413251903491  # 10^(-5 / 20): the noise's level under the voice


def digit(name, take):
    """The samples of one recording, -1 to 1."""
    path = Path(__file__).resolve().parent / "spoken_digits" / name / ("%s_%s_%d.wav" % (name, SPEAKER, take))
    with wave.open(str(path), "rb") as recording:
        assert (recording.getframerate(), recording.getnchannels(), recording.getsampwidth()) == (RATE, 1, 2), path
        data = recording.readframes(recording.getnframes())
    return [v / 32768.0 for v in struct.unpack("<%dh" % (len(data) // 2), data)]


def voice():
    pause = [0.0] * int(PAUSE * RATE)
    out = list(pause)
    for place, name in enumerate(DIGITS):
        out += digit(name, place) + pause
    loudest = max(abs(v) for v in out)
    return [v * PEAK / loudest for v in out]


def fan(rng, count):
    """The air, and 6 dB below it blades that pass 118 times a second with
    their overtones."""
    sizes = (1.0, 0.7, 0.5, 0.35, 0.2, 0.15)
    starts = [rng.random() for _ in sizes]
    air = low_pass([white(rng) for _ in range(count)], 0.45)
    out = []
    for n in range(count):
        t = n / RATE
        turns = 118.0 * t + 0.2 * sine(0.31 * t)  # the speed wanders a little
        value = 0.0
        for k, (size, start) in enumerate(zip(sizes, starts), 1):
            value += size * sine(k * turns + start)
        out.append(value * (0.85 + 0.15 * sine(4.2 * t)) + 12.5 * air[n])
    return out


def shower(rng, count):
    """What a hiss holds above its dull part."""
    hiss = [white(rng) for _ in range(count)]
    dull = low_pass(hiss, 0.35)
    return [hiss[n] - 0.8 * dull[n] for n in range(count)]


def wind(rng, count):
    """A roar whose level follows a slow random line: gusts."""
    roar = low_pass([white(rng) for _ in range(count)], 0.12)
    line, at, aim, out = [], 0.4, 0.4, []
    for n in range(count):
        if n % (RATE // 3) == 0:
            aim = 0.15 + 0.85 * rng.random()
        at += (aim - at) * 6.0 / RATE
        line.append(at)
    for value, level in zip(roar, line):
        out.append(value * level)
    return out


def power(samples):
    total = 0.0
    for v in samples:
        total += v * v
    return total


def write(path, samples):
    values = [int(v * 32768.0 + (0.5 if v >= 0 else -0.5)) for v in samples]
    assert max(abs(v) for v in values) < 32768, path
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(struct.pack("<%dh" % len(values), *values))


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "noisy_digits"
    rng = random.Random(SEED)
    clean = voice()
    write(folder / "clean.wav", clean)
    for name, make in (("fan", fan), ("shower", shower), ("wind", wind)):
        noise = make(rng, len(clean))
        level = FIVE_DB * math.sqrt(power(clean) / power(noise))
        write(folder / (name + ".wav"), [v + level * n for v, n in zip(clean, noise)])
    print("a voice of %.1f s, clean and under 3 noises, in %s" % (len(clean) / RATE, folder))


if __name__ == "__main__":
    main()
