#!/usr/bin/env python3
"""Durations counted in another unit, made Mel frames (TOFIX251 251.16b).

NumPy's float64 is the reference for SpeechDurationsToMelFrames
(paired_speech_text.cpp): a character ends at the running sum of its row's
numbers in seconds, rounded to a Mel frame, np.round(end * rate / hop) with
halves to even, and lasts from the end before it to its own. FastSpeech 2's
preparation rounds interval ends the same way. Each case keeps the cell's
text, so what is read from it is compared too.

Cases: one drawn set of recordings of 1 to 180 characters, whose exact times
are written as frames of other hops and sample rates, as seconds with 2, 3 and
6 decimals and as milliseconds (whole and with a decimal), for three Mel
settings; ends that fall on half a frame; characters of 0.

    python generate_speech_durations_fixtures.py    (NumPy only)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "speech_durations_numpy.json"
MELS = [(128, 8000), (256, 22050), (300, 24000)]
FRAMES = [(256, 22050), (512, 44100), (160, 16000), (64, 8000), (1024, 48000), (128, 8000)]
LENGTHS = [1, 2, 7, 40, 180]


def seconds_of(ends: np.ndarray, unit: str, hop: int, rate: int) -> np.ndarray:
    if unit == "frames":
        return ends * hop / rate
    return ends / 1000.0 if unit == "milliseconds" else ends


def mel_frames(cell: str, unit: str, hop: int, rate: int, mel_hop: int, mel_rate: int) -> list[int]:
    ends = np.cumsum(np.array([float(part) for part in cell.split()], dtype=np.float64))
    at = np.round(seconds_of(ends, unit, hop, rate) * mel_rate / mel_hop).astype(np.int64)
    return np.diff(np.concatenate([[0], at])).tolist()


def main() -> None:
    draws = np.random.default_rng(251162)
    rows = [np.where(draws.random(n) < 0.03, 0.0, draws.uniform(0.01, 0.16, n)) for n in LENGTHS]
    cells: list[tuple[str, int, int, str]] = []
    for row in rows:
        for hop, rate in FRAMES:
            ends = np.round(np.cumsum(row) * rate / hop).astype(np.int64)
            cells.append(("frames", hop, rate, " ".join(map(str, np.diff(np.concatenate([[0], ends]))))))
        for places in (2, 3, 6):
            cells.append(("seconds", 0, 0, " ".join(f"{d:.{places}f}" for d in row)))
        for places in (0, 1):
            cells.append(("milliseconds", 0, 0, " ".join(f"{1000 * d:.{places}f}" for d in row)))
    # Ends on half a frame of 128 at 8000 (16 ms): 0.5, 1.5, 2.5, 3.5, exact in float64.
    cells.append(("milliseconds", 0, 0, "8 16 16 16"))
    cells.append(("frames", 64, 8000, "1 2 2 2 0 1"))
    cells.append(("seconds", 0, 0, "0 .5 1. 0"))
    cases = []
    for unit, hop, rate, cell in cells:
        for mel_hop, mel_rate in MELS:
            cases.append({"unit": unit, "hop": hop, "rate": rate, "mel_hop": mel_hop, "mel_rate": mel_rate, "cell": cell,
                          "mel_frames": mel_frames(cell, unit, hop, rate, mel_hop, mel_rate)})
    characters = sum(len(c["mel_frames"]) for c in cases)
    # What rounding each character on its own would give: far off on long rows.
    def alone(c: dict) -> int:
        each = np.array([float(p) for p in c["cell"].split()])
        return abs(int(np.round(seconds_of(each, c["unit"], c["hop"], c["rate"]) * c["mel_rate"] / c["mel_hop"]).sum()) -
                   sum(c["mel_frames"]))
    worst = max(alone(c) for c in cases)
    fixture = {"summary": f"{len(cases)} cells, {characters} characters; each character rounded on its own would be up "
                          f"to {worst} frames off",
               "numpy_version": np.__version__, "cases": cases}
    OUTPUT.write_text(json.dumps(fixture, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(fixture["summary"])


if __name__ == "__main__":
    main()
