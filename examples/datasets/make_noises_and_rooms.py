#!/usr/bin/env python3
"""Writes noises_and_rooms/: small made-up noise recordings and room responses
for the Audio Augmentation example
(cyxgraph/audio/test_14_noise_and_rooms.cyxgraph).

Nothing was recorded, so there is no licence to follow but the repository's.

  noises/hum      a mains hum with its overtones, at 50 and at 60 Hz
  noises/machine  one thump of a machine, 0.4 s: the Engine repeats it
  noises/rain     a hiss with drops
  noises/traffic  a low rumble that swells and falls
  rooms/small     two rooms whose low echo falls by 60 dB in 0.2 and 0.35 s
  rooms/large     two whose low echo takes 0.6 and 0.9 s

A room response is what a microphone would hear of one click: the click, a few
early reflections, then an echo that dies away, its high frequencies twice as
fast as its low ones. All files are 16 kHz, so the example (8 kHz) also shows
the Engine taking them to the run's sample rate.

The same files come out on every machine: a fixed seed, and only operations
whose result IEEE 754 fixes (see make_tiny_speech.py, whose sine table this
uses). Python 3.8 or later, nothing to install:

    python examples/datasets/make_noises_and_rooms.py [folder]
"""

import random
import struct
import sys
import wave
from pathlib import Path

from make_tiny_speech import sine

SEED = 25121
RATE = 16000
SECONDS = 1.5
SIXTY_DB = 6.907755278982137  # ln(1000): a level that falls by 60 dB
EARLY = 7  # reflections before the echo is dense


def white(rng):
    """Noise between -1 and 1, near a bell curve."""
    return (rng.random() + rng.random() + rng.random() + rng.random()) / 2.0 - 1.0


def low_pass(samples, share):
    """One pole: `share` of each new sample. The smaller, the duller."""
    out, held = [], 0.0
    for v in samples:
        held += share * (v - held)
        out.append(held)
    return out


def fall(seconds):
    """What a level keeps from one sample to the next to fall by 60 dB in `seconds`."""
    return 1.0 - SIXTY_DB / (seconds * RATE)


def hum(rng, hz):
    sizes = (1.0, 0.6, 0.45, 0.2, 0.25, 0.1, 0.12)
    starts = [rng.random() for _ in sizes]
    out = []
    for n in range(int(SECONDS * RATE)):
        value = 0.02 * white(rng)
        for k, (size, start) in enumerate(zip(sizes, starts), 1):
            value += size * sine(hz * k * n / RATE + start)
        out.append(value)
    return out


def machine(rng):
    """A thump of 70 Hz and the clack after it."""
    samples = int(0.4 * RATE)
    thump, clack = 1.0, 0.0
    out = []
    for n in range(samples):
        if n == samples // 3:
            clack = 0.5
        out.append(thump * sine(70.0 * n / RATE) + clack * white(rng) + 0.01 * white(rng))
        thump *= fall(0.25)
        clack *= fall(0.05)
    return out


def rain(rng, drops):
    out = [0.12 * white(rng) for _ in range(int(SECONDS * RATE))]
    for _ in range(drops):
        first, hz, level = int(rng.random() * len(out)), 1500.0 + 3000.0 * rng.random(), 0.2 + 0.6 * rng.random()
        for n in range(first, min(len(out), first + RATE // 50)):
            out[n] += level * sine(hz * (n - first) / RATE)
            level *= fall(0.015)
    return out


def traffic(rng, swell_hz):
    rumble = low_pass(low_pass([white(rng) for _ in range(int(SECONDS * RATE))], 0.05), 0.08)
    start = rng.random()
    return [v * (0.65 + 0.35 * sine(swell_hz * n / RATE + start)) for n, v in enumerate(rumble)]


def room(rng, seconds):
    """A click after 1 ms, reflections within 30 ms, and the echo."""
    first = RATE // 1000
    out = [0.0] * (first + int(seconds * RATE))
    out[first] = 1.0
    for k in range(1, EARLY + 1):
        at = first + int(RATE * 0.004 * (k + rng.random()))
        out[at] += (0.45 if rng.random() < 0.5 else -0.45) / k
    noise = [white(rng) for _ in range(len(out))]
    low = low_pass(noise, 0.25)
    keep_low, keep_high = fall(seconds), fall(seconds / 2.0)
    level_low = level_high = 0.12
    for n in range(first + 1, len(out)):
        out[n] += level_low * low[n] + level_high * (noise[n] - low[n])
        level_low *= keep_low
        level_high *= keep_high
    return out


def write(path, samples, peak):
    """16-bit, the largest value at `peak`."""
    scale = peak * 32767.0 / max(abs(v) for v in samples)
    values = [int(v * scale + (0.5 if v >= 0 else -0.5)) for v in samples]
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(struct.pack("<%dh" % len(values), *values))
    return len(values) / RATE


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "noises_and_rooms"
    rng = random.Random(SEED)
    noises, rooms = folder / "noises", folder / "rooms"
    seconds = 0.0
    seconds += write(noises / "hum" / "hum_50.wav", hum(rng, 50.0), 0.5)
    seconds += write(noises / "hum" / "hum_60.wav", hum(rng, 60.0), 0.5)
    seconds += write(noises / "machine" / "thump.wav", machine(rng), 0.7)
    seconds += write(noises / "rain" / "light.wav", rain(rng, 25), 0.5)
    seconds += write(noises / "rain" / "heavy.wav", rain(rng, 120), 0.7)
    seconds += write(noises / "traffic" / "far.wav", traffic(rng, 0.7), 0.5)
    seconds += write(noises / "traffic" / "near.wav", traffic(rng, 1.3), 0.8)
    for name, size, echo in (("bedroom", "small", 0.2), ("office", "small", 0.35), ("classroom", "large", 0.6),
                             ("hall", "large", 0.9)):
        seconds += write(rooms / size / (name + ".wav"), room(rng, echo), 0.9)
    print("7 noises and 4 rooms, %.1f s, in %s" % (seconds, folder))


if __name__ == "__main__":
    main()
