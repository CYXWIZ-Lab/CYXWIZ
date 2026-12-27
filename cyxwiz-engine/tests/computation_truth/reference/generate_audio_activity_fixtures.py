#!/usr/bin/env python3
"""Fixtures for voice activity and silence trimming (cyxwiz/audio_dsp.h:
VoiceActivity, TrimSilence).

No library computes this rule, so the reference is the rule itself written out
clip by clip and frame by frame in float64, with nothing batched and none of
the Engine's shortcuts: each frame's samples are fetched one by one from the
mirrored clip, each band is a triangle evaluated at each frequency, each run of
active frames is found by walking along it, each sample looks for its nearest
frame among all of them.

The clips are made here from seeded noise and tones (no recording is used),
rounded to four decimals to keep the file small:
  0  pink noise with two sounds
  1  louder white noise with one sound, 5000 own samples; large values after them
  2  digital silence, a sound, and a hiss 66 dB under it
  3  digital silence
  4  120 own samples: no frame of its own where n_fft / 2 is not less

Cases (fixtures/audio_activity_reference.json):
  marks  for each frame setting (one whose FFT is too coarse for the lowest mel
         bands: their filters are all zero): twelve thresholds from 0.05 to
         3000 without hold and shortest, which pin the score of every frame
         down from both sides, then the defaults, a long hold, a long shortest
         run, a wide range, a short hold. A threshold within 0.1 % of any
         frame's score is moved, so float32 rounding cannot flip a mark
  trim   the clips by the short hold's marks, the ends or all silence taken
         away: the samples left and a checksum of each clip

Run it with any Python 3 with numpy, then record the fixture:

    python generate_audio_activity_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update audio_activity_reference.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "audio_activity_reference.json"
SAMPLES = 6400
LENGTHS = [6400, 5000, 6400, 6400, 120]
DEFAULTS = {"threshold": 0.4, "range_db": 60.0, "shortest_ms": 60.0, "hold_ms": 100.0}


def sounds() -> np.ndarray:
    rng = np.random.default_rng(25122)
    t = np.arange(SAMPLES) / 8000.0

    def sound(first: int, count: int, hz: float, level: float) -> np.ndarray:
        out = np.zeros(SAMPLES)
        n = np.arange(count)
        shape = np.sin(math.pi * (n + 0.5) / count) ** 0.5
        out[first:first + count] = level * shape * sum(np.sin(2 * math.pi * hz * k * n / 8000.0) / k for k in (1, 2, 3, 5))
        return out

    spectrum = np.fft.rfft(rng.standard_normal(SAMPLES))
    pink = np.fft.irfft(spectrum / np.sqrt(np.maximum(np.arange(len(spectrum)), 1)), SAMPLES)
    clips = np.zeros((5, SAMPLES))
    clips[0] = 0.02 * pink / pink.std() + sound(1500, 1100, 210.0, 0.2) + sound(4000, 700, 330.0, 0.05)
    clips[1] = 0.05 * rng.standard_normal(SAMPLES) + sound(2300, 900, 150.0, 0.12)
    clips[2] = sound(2000, 1500, 180.0, 0.9)
    clips[2, 4600:5600] = 0.0004 * rng.standard_normal(1000)
    clips[4] = 0.1 * np.sin(2 * math.pi * 300 * t)
    clips = np.round(clips, 4).astype(np.float32)
    for c, own in enumerate(LENGTHS):
        clips[c, own:] = 1000.0
    return clips


SOUNDS = sounds()


def frame_count(own: int, s: dict[str, Any]) -> int:
    pad = s["n_fft"] // 2 if s["center"] else 0
    if own < 1 or (s["center"] and own <= pad) or own + 2 * pad < s["n_fft"]:
        return 0
    return 1 + (own + 2 * pad - s["n_fft"]) // s["hop_length"]


def bands(s: dict[str, Any]) -> list[np.ndarray]:
    """The 40 triangles over the FFT's frequencies, without the all-zero ones."""
    top = min(8000.0, float(s["sample_rate"] // 2))
    low, high = 2595.0 * math.log10(1 + 80.0 / 700.0), 2595.0 * math.log10(1 + top / 700.0)
    edges = [700.0 * (10 ** ((low + (high - low) * k / 41) / 2595.0) - 1.0) for k in range(42)]
    bins = s["n_fft"] // 2 + 1
    out = []
    for b in range(40):
        row = np.zeros(bins)
        for k in range(bins):
            hz = k * (s["sample_rate"] // 2) / (bins - 1)
            row[k] = max(0.0, min((hz - edges[b]) / (edges[b + 1] - edges[b]), (edges[b + 2] - hz) / (edges[b + 2] - edges[b + 1])))
        if row.max() > 0:
            out.append(row)
    return out


def score(clip: np.ndarray, s: dict[str, Any], range_db: float) -> list[float]:
    """The score of each frame of a clip that is alone."""
    frames, n_fft, hop = frame_count(len(clip), s), s["n_fft"], s["hop_length"]
    if frames == 0:
        return []
    before = n_fft // 2 if s["center"] else 0
    window = np.zeros(n_fft)
    left = (n_fft - s["win_length"]) // 2
    for i in range(s["win_length"]):
        c = math.cos(2 * math.pi * i / s["win_length"])
        window[left + i] = 0.5 - 0.5 * c if s["window"] == "hann" else 0.54 - 0.46 * c

    def sample(i: int) -> float:
        while not 0 <= i < len(clip):
            i = -i if i < 0 else 2 * (len(clip) - 1) - i
        return float(clip[i])

    triangles = bands(s)
    power = []
    for t in range(frames):
        x = np.array([sample(t * hop - before + i) for i in range(n_fft)]) * window
        spectrum = np.abs(np.fft.rfft(x)) ** 2
        power.append([float(row @ spectrum) for row in triangles])
    reach = max(1, math.floor(0.020 * s["sample_rate"] / hop + 0.5))
    smooth = []
    for t in range(frames):
        around = power[max(0, t - reach):t + reach + 1]
        smooth.append([sum(p[b] for p in around) / len(around) for b in range(len(triangles))])
    level = [sum(row) / len(row) for row in smooth]
    loudest = max(level)
    if loudest == 0.0:
        return [0.0] * frames
    limit = sorted(level)[(frames + 9) // 10 - 1]
    quiet = [t for t in range(frames) if level[t] <= limit]
    out = []
    background = [max(sum(smooth[t][b] for t in quiet) / len(quiet), loudest * 10 ** (-range_db / 10))
                  for b in range(len(triangles))]
    for t in range(frames):
        ratios = [max(1.0, smooth[t][b] / background[b]) for b in range(len(triangles))]
        out.append(sum(r - 1.0 - math.log(r) for r in ratios) / len(ratios))
    return out


def marks(scores: list[float], s: dict[str, Any], a: dict[str, float]) -> list[int]:
    per_ms = s["sample_rate"] / s["hop_length"] / 1000.0
    shortest = math.floor(a["shortest_ms"] * per_ms + 0.5)
    hold = math.floor(a["hold_ms"] * per_ms + 0.5)
    active = [v > a["threshold"] for v in scores]
    out = [0] * len(scores)
    t = 0
    while t < len(active):
        if not active[t]:
            t += 1
            continue
        end = t
        while end < len(active) and active[end]:
            end += 1
        if end - t >= shortest:
            for f in range(max(0, t - hold), min(len(out), end + hold)):
                out[f] = 1
        t = end
    return out


def away(threshold: float, scores: list[float]) -> float:
    while any(abs(v / threshold - 1.0) < 1e-3 for v in scores):
        threshold *= 1.003
    return round(threshold, 6)


def setting(rate: int, n_fft: int, win: int, hop: int, window: str, center: bool) -> dict[str, Any]:
    return {"sample_rate": rate, "n_fft": n_fft, "win_length": win, "hop_length": hop, "window": window, "center": center}


def cases() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    marked, trimmed = [], []
    for name, s in [("8k_256_80", setting(8000, 256, 256, 80, "hann", True)),
                    ("16k_512_400_160_no_center", setting(16000, 512, 400, 160, "hamming", False)),
                    ("8k_200_77", setting(8000, 200, 200, 77, "hann", True)),
                    ("16k_128_100_empty_bands", setting(16000, 128, 128, 100, "hann", True))]:
        frames = frame_count(SAMPLES, s)
        scores = {r: [score(SOUNDS[c, :own], s, r) for c, own in enumerate(LENGTHS)] for r in (60.0, 80.0)}
        settings = [DEFAULTS | {"threshold": 0.05 * (3000 / 0.05) ** (k / 11), "shortest_ms": 0.0, "hold_ms": 0.0}
                    for k in range(12)]
        settings += [DEFAULTS, DEFAULTS | {"hold_ms": 250.0, "shortest_ms": 0.0}, DEFAULTS | {"shortest_ms": 150.0, "hold_ms": 30.0},
                     DEFAULTS | {"range_db": 80.0, "hold_ms": 0.0}, DEFAULTS | {"hold_ms": 20.0}]
        runs = []
        for a in settings:
            of_range = scores[a["range_db"]]
            a = a | {"threshold": away(a["threshold"], [v for clip in of_range for v in clip])}
            found = [marks(clip, s, a) for clip in of_range]
            runs.append({"activity": a, "marks": ["".join(map(str, m)).ljust(frames, "0") for m in found]})
        marked.append({"name": name, "spec": s, "frames": frames,
                       "own_frames": [frame_count(own, s) for own in LENGTHS], "runs": runs})
        chosen = runs[-1]["marks"]  # a hold short enough to leave the pause between clip 0's sounds
        for trim in ("ends", "all"):
            out, kept = np.zeros((len(LENGTHS), SAMPLES), np.float32), []
            for c, own in enumerate(LENGTHS):
                count = frame_count(own, s)
                on = [t for t in range(count) if chosen[c][t] == "1"]
                n = 0
                for i in range(own if on else 0):
                    middle = lambda t: t * s["hop_length"] + (0 if s["center"] else s["n_fft"] // 2)
                    t = min(range(count), key=lambda f: (abs(i - middle(f)), -f))
                    if (on[0] <= t <= on[-1]) if trim == "ends" else t in on:
                        out[c, n] = SOUNDS[c, i]
                        n += 1
                kept.append(n)
            # The samples are in the file already: what stands where goes in as a checksum.
            trimmed.append({"name": f"{name}_{trim}", "spec": s, "marks": chosen, "trim": trim, "kept": kept,
                            "checksum": [checksum(out[c]) for c in range(len(LENGTHS))]})
    return marked, trimmed


def checksum(clip: np.ndarray) -> int:
    """FNV-1a over the float32 values' bytes: which samples stand where, exactly."""
    h = 0xCBF29CE484222325
    for byte in clip.astype("<f4").tobytes():
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def payload() -> dict[str, Any]:
    marked, trimmed = cases()
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_audio_activity_fixtures.py",
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__},
        "samples": SAMPLES,
        "lengths": LENGTHS,
        "sounds": [round(float(v), 4) for v in SOUNDS.reshape(-1)],
        "marks": marked,
        "trim": trimmed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(json.dumps(payload(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.output.name}")


if __name__ == "__main__":
    main()
