#!/usr/bin/env python3
"""Writes tiny_speech/: a small made-up paired speech set for the text to
speech example (cyxgraph/speech/tiny_tts.cyxgraph).

No recording of a person is in it and no word means anything: each character
is one sound, so what a trained model says can be checked by ear or by
measuring it.

  a e i o u l m n   a tone with two overtones, at the character's own pitch
  s f               a hiss, high (s) or lower (f)
  space             silence

Three speakers differ in pitch (every tone times 0.8, 1 or 1.25), in how
strong the overtones are, and in speed. A character lasts a whole number of
Mel frames (128 samples at 8 kHz), fewer for a faster speaker; the durations
column of utterances.csv holds them exactly.

The same files come out on every machine: a fixed seed, and only operations
whose result IEEE 754 fixes (no math.sin, no numpy, no sum() of floats, which
adds up differently since Python 3.12). Python 3.8 or later,
nothing to install:

    python examples/datasets/make_tiny_speech.py [folder]
"""

import random
import struct
import sys
import wave
from pathlib import Path

SEED = 25120
RATE = 8000
HOP = 128  # samples of a Mel frame: the graph's Mel Spectrogram hop length
UTTERANCES = 360

# Pitch in Hz of the speaker "mid", and frames at speed 1.
TONES = {"a": 400, "e": 480, "i": 576, "o": 691, "u": 829, "l": 995, "m": 1194, "n": 1433}
HISSES = {"s": (2800, 3700), "f": (1700, 2500)}  # the band in Hz
FRAMES = {"a": 6, "e": 6, "i": 5, "o": 6, "u": 5, "l": 4, "m": 4, "n": 4, "s": 5, "f": 4, " ": 3}

# name: (pitch, speed, the overtones' sizes)
SPEAKERS = {"low": (0.8, 0.8, (0.3, 0.15)), "mid": (1.0, 1.0, (0.1, 0.25)), "high": (1.25, 1.25, (0.1, 0.05))}

VOWELS = "aeiou"
CONSONANTS = "lmnsf"

PEAK = 0.35
FADE = 40        # samples a sound takes to rise and to fall
HISS_WAVES = 24  # sines a hiss is made of

TABLE = 4096


def sine_table():
    """One turn of a sine, from its series: +, * and / only, so the same
    everywhere."""
    pi = 3.141592653589793
    quarter = []
    for i in range(TABLE // 4 + 1):
        x = 2.0 * pi * i / TABLE
        term = total = x
        for n in range(1, 12):
            term = -term * x * x / ((2 * n) * (2 * n + 1))
            total += term
        quarter.append(total)
    half = quarter + quarter[-2:0:-1]
    return half + [-v for v in half]


SINE = sine_table()


def sine(turns):
    """sin(2 pi turns), read between two entries of the table."""
    at = (turns - int(turns)) * TABLE
    i = int(at)
    return SINE[i % TABLE] + (SINE[(i + 1) % TABLE] - SINE[i % TABLE]) * (at - i)


def durations_of(text, speed):
    """Mel frames of each character."""
    return [int(FRAMES[c] / speed + 0.5) for c in text]


def waves_of(character, speaker, rng):
    """A character's sines: (Hz, size, where each starts in its turn)."""
    pitch, _, overtones = SPEAKERS[speaker]
    if character in TONES:
        waves = [(TONES[character] * pitch, 1.0, 0.0)]
        waves += [(TONES[character] * pitch * k, size, 0.0) for k, size in enumerate(overtones, 2)]
        total = 1.0 + overtones[0] + overtones[1]
        return [(hz, PEAK * size / total, start) for hz, size, start in waves]
    if character in HISSES:
        low, high = HISSES[character]
        return [(low + (high - low) * rng.random(), PEAK / 6, rng.random()) for _ in range(HISS_WAVES)]
    return []


def speak(text, speaker, durations, rng):
    """The samples. Frame k of the Mel is centred on sample k * HOP, so a
    character's sound starts half a hop before its first frame's centre, and
    the recording gives exactly sum(durations) frames."""
    samples = []
    start = 0
    for character, frames in zip(text, durations):
        end = start + frames
        first, stop = max(0, start * HOP - HOP // 2), end * HOP - HOP // 2
        waves = waves_of(character, speaker, rng)
        for s in range(first, stop):
            edge = min(s - first + 1, stop - s, FADE) / FADE
            rise = edge * edge * (3.0 - 2.0 * edge)
            t = (s - first) / RATE
            value = 0.0
            for hz, size, at in waves:
                value += size * sine(hz * t + at)
            samples.append(rise * value)
        start = end
    return samples


def make_text(rng):
    """One to three made-up words of consonant and vowel."""
    def pick(letters):
        return letters[int(rng.random() * len(letters))]

    words = []
    for _ in range(1 + int(rng.random() * 3)):
        word = pick(CONSONANTS) + pick(VOWELS) if rng.random() < 0.75 else pick(VOWELS)
        if rng.random() < 0.4:
            word += pick(CONSONANTS)
        words.append(word)
    return " ".join(words)


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "tiny_speech"
    (folder / "wavs").mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    names = list(SPEAKERS)
    seen = set()
    lines = ["file,text,speaker,durations"]
    seconds = 0.0
    while len(seen) < UTTERANCES:
        text = make_text(rng)
        if len(text) < 3 or text in seen:
            continue  # no text twice, whoever says it: a held-out text was never heard
        row = len(seen)
        seen.add(text)
        speaker = names[row % len(names)]
        durations = durations_of(text, SPEAKERS[speaker][1])
        values = [int(v * 32767.0 + (0.5 if v >= 0 else -0.5)) for v in speak(text, speaker, durations, rng)]
        name = "wavs/u%03d.wav" % row
        with wave.open(str(folder / name), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes(struct.pack("<%dh" % len(values), *values))
        lines.append("%s,%s,%s,%s" % (name, text, speaker, " ".join(map(str, durations))))
        seconds += len(values) / RATE
    (folder / "utterances.csv").write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    print("%d recordings, %.0f s, in %s" % (len(seen), seconds, folder))


if __name__ == "__main__":
    main()
