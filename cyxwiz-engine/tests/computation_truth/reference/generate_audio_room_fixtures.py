#!/usr/bin/env python3
"""torchaudio fixtures for rooms and recorded noise (cyxwiz/audio_dsp.h:
Convolve, AddRoomEcho, MakeRoomResponses, RecordingPieces).

Everything is made here from seeded noise, no recording is used. Sounds and
responses are float32 and stored [clips, samples]; the results are computed in
float64 from them.

Cases (fixtures/audio_room_torchaudio.json):
  convolve    torchaudio.functional.fftconvolve(mode "full"): one kernel per
              clip and one for all, one tap, more taps than samples, and a clip
              of several of the Engine's transforms
  echo        a response with noise before its direct sound, a direct sound
              below 0 and one in the middle; a clip shorter than the batch with
              large values after it, which must stay and must not sound. The
              result by its definition: fftconvolve(x, h[p:] / h[p]), p the
              largest |h|, on the clip alone, cut to its length
  made        MakeRoomResponses's formula in numpy float64, its noise from
              CounterNormal's own formula. A line through Schroeder's backward
              sum, which knows nothing of the formula, must fall 60 dB in
              rt60 seconds to within a tenth, or this script stops
  pieces      pieces of recordings copied sample by sample in a loop

Run it with the oracle venv (see the computation_truth README), then record the
fixture:

    <venv>/Scripts/python generate_audio_room_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update audio_room_torchaudio.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "audio_room_torchaudio.json"


def values(a: Any) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in np.asarray(a, dtype=np.float64).reshape(-1).tolist()]


def full(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """fftconvolve(mode "full") of one clip in float64."""
    return AF.fftconvolve(torch.from_numpy(x.astype(np.float64)), torch.from_numpy(h.astype(np.float64)), mode="full").numpy()


def convolve_cases(rng: np.random.Generator) -> list[dict[str, Any]]:
    cases = []
    for name, samples, clips, taps, kernels in [
        ("one_tap", 60, 2, 1, 2),
        ("a_kernel_per_clip", 300, 2, 37, 2),
        ("one_kernel_for_all", 300, 3, 90, 1),
        ("more_taps_than_samples", 50, 2, 333, 2),
        ("several_transforms", 1500, 2, 20, 2),
    ]:
        x = rng.uniform(-1, 1, (clips, samples)).astype(np.float32)
        h = rng.uniform(-1, 1, (kernels, taps)).astype(np.float32)
        out = np.stack([full(x[c], h[c if kernels > 1 else 0]) for c in range(clips)])
        cases.append({"name": name, "samples": samples, "clips": clips, "taps": taps, "kernels": kernels,
                      "waveforms": values(x), "kernel": values(h), "expected": values(out)})
    return cases


def echo_case(rng: np.random.Generator) -> dict[str, Any]:
    samples, taps = 700, 240
    lengths = [700, 451, 700]
    x = rng.uniform(-0.5, 0.5, (3, samples)).astype(np.float32)
    x[1, lengths[1]:] = 1000.0  # after the clip's own samples: stays, and makes no echo
    h = np.zeros((3, taps), np.float32)
    for c, (direct, value) in enumerate([(17, 0.8), (31, -0.6), (0, 1.5)]):
        t = np.arange(taps - direct)
        h[c, direct:] = 0.3 * np.exp(-t / 60.0) * rng.uniform(-1, 1, taps - direct)
        h[c, :direct] = 0.01 * rng.uniform(-1, 1, direct)
        h[c, direct] = value
    out = x.astype(np.float64)
    for c, own in enumerate(lengths):
        p = int(np.argmax(np.abs(h[c])))
        response = h[c, p:].astype(np.float64) / np.float64(h[c, p])
        out[c, :own] = full(x[c, :own], response)[:own]
    return {"samples": samples, "taps": taps, "lengths": lengths, "waveforms": values(x), "responses": values(h),
            "expected": values(out)}


def counter_hash(z: np.ndarray) -> np.ndarray:
    """SplitMix64's finaliser on uint64 (numpy wraps the products)."""
    with np.errstate(over="ignore"):
        z = (z + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def counter_normal(samples: int, key: int) -> np.ndarray:
    """CounterNormal's values for one key, float64: Box-Muller of two uniforms."""
    at = np.arange(samples, dtype=np.uint64) * np.uint64(2)

    def uniform(index: np.ndarray) -> np.ndarray:
        h = counter_hash(np.uint64(key) ^ counter_hash(index))
        return ((h >> np.uint64(41)) * np.uint64(2) + np.uint64(1)).astype(np.float64) / 2.0**24

    return np.sqrt(-2.0 * np.log(1.0 - uniform(at))) * np.cos(2.0 * math.pi * uniform(at + np.uint64(1)))


def made_case() -> dict[str, Any]:
    taps, rate = 800, 8000
    rooms = [(0.1, 6.0, 1), (0.05, 0.0, 0x0123456789ABCDEF), (0.3, -3.0, 0xFFFFFFFFFFFFFFFF), (0.2, math.inf, 7)]
    out = []
    for rt60, ratio, key in rooms:
        i = np.arange(taps)
        tail = counter_normal(taps, key) * 10.0 ** (-3.0 * i / (rate * rt60))
        tail[0] = 0.0
        tail *= math.sqrt(10.0 ** (-ratio / 10.0) / np.sum(tail * tail))
        response = tail.copy()
        response[0] = 1.0
        out.append(response)
        if math.isinf(ratio):
            continue
        # Schroeder: the energy still to come, in dB; a line over its first 20 dB.
        left = 10.0 * np.log10(np.cumsum((tail * tail)[::-1])[::-1] / np.sum(tail * tail))
        used = (left > -20.0) & (i > 0) & (i < taps // 2)
        fall = float(np.polyfit(i[used] / rate, left[used], 1)[0])
        if abs(fall * rt60 / -60.0 - 1.0) > 0.1:
            raise SystemExit(f"rt60 {rt60} s: the response falls {-fall:.0f} dB a second, not {60 / rt60:.0f}")
    return {"taps": taps, "sample_rate": rate, "rt60": [r[0] for r in rooms],
            "direct_to_echo_db": [None if math.isinf(r[1]) else r[1] for r in rooms],
            "keys": [str(r[2]) for r in rooms], "expected": values(np.stack(out))}


def pieces_case(rng: np.random.Generator) -> dict[str, Any]:
    lengths = [5, 40, 301]
    recordings = rng.uniform(-1, 1, sum(lengths)).astype(np.float32)
    firsts = [0, 5, 45]
    samples = 120
    drawn = [(2, 0), (2, 290), (1, 39), (0, 3), (1, 0)]  # (recording, start)
    out = np.zeros((len(drawn), samples), np.float32)
    for p, (r, start) in enumerate(drawn):
        at = start
        for i in range(samples):
            out[p, i] = recordings[firsts[r] + at]
            at = at + 1 if at + 1 < lengths[r] else 0
    return {"samples": samples, "recordings": values(recordings), "firsts": [firsts[r] for r, _ in drawn],
            "lengths": [lengths[r] for r, _ in drawn], "starts": [s for _, s in drawn], "expected": values(out)}


def payload() -> dict[str, Any]:
    rng = np.random.default_rng(25121)
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_audio_room_fixtures.py",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "torchaudio": torchaudio.__version__, "numpy": np.__version__},
        "convolve": convolve_cases(rng),
        "echo": echo_case(rng),
        "made": made_case(),
        "pieces": pieces_case(rng),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.write_text(json.dumps(payload(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.output.name}")


if __name__ == "__main__":
    main()
