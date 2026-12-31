#!/usr/bin/env python3
"""torch and torchaudio fixtures for bringing recordings to one level
(cyxwiz/audio_dsp.h: EvenLevel).

The level of a clip is torch's sqrt(mean(x^2)) in float64 and its peak
max(|x|); torchaudio.functional.gain multiplies it by the gain in dB they give.
Each clip is computed alone, cut to its own samples: the reference holds no
padding.

The clips are made here from seeded noise and tones (no recording is used),
rounded to five decimals:
  0  pink noise near -40 dB with a sound
  1  a loud tone clipped at full scale, 900 own samples
  2  a quiet hiss with one click at 0.9: the peak limit holds it back
  3  digital silence
  4  a hiss at -90 dB: the most gain holds it back
  5  one sample

Cases (fixtures/audio_level_reference.json), each a level, a peak limit and a
most gain: the gain of every clip in dB, its level and peak after it, and for the
two cases of WAVEFORMS the samples of clips 0 to 2 as torchaudio leaves them.

Run it in the oracle venv, then record the fixture:

    <venv>/Scripts/python generate_audio_level_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update audio_level_reference.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "audio_level_reference.json"
SAMPLES = 1500
LENGTHS = [1500, 900, 1500, 1500, 1200, 1]
LEVELS = {
    "defaults": (-23.0, -1.0, 40.0),
    "loud": (-12.0, -0.5, 60.0),
    "peak_at_the_level": (-20.0, -20.0, 40.0),
    "never_louder": (-23.0, -1.0, 0.0),
    "soft": (-60.0, 0.0, 120.0),
}
WAVEFORMS = ("defaults", "peak_at_the_level")


def values(a: Any) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in np.asarray(a, dtype=np.float64).reshape(-1).tolist()]


def sounds() -> np.ndarray:
    rng = np.random.default_rng(13722)
    t = np.arange(SAMPLES) / 8000.0
    spectrum = np.fft.rfft(rng.standard_normal(SAMPLES))
    pink = np.fft.irfft(spectrum / np.sqrt(np.maximum(np.arange(len(spectrum)), 1)), SAMPLES)
    clips = np.zeros((len(LENGTHS), SAMPLES))
    clips[0] = 0.008 * pink / pink.std() + 0.02 * np.sin(2 * math.pi * 210 * t) * (t > 0.1)
    clips[1] = np.clip(1.6 * np.sin(2 * math.pi * 330 * t), -1.0, 1.0)
    clips[2] = 0.002 * rng.standard_normal(SAMPLES)
    clips[2, 700] = -0.9
    clips[4] = 10 ** (-90 / 20) * rng.standard_normal(SAMPLES)
    clips[5] = 0.25
    clips = np.round(clips, 5).astype(np.float32)
    for c, own in enumerate(LENGTHS):
        clips[c, own:] = 0.0
    return clips


def even(clip: np.ndarray, target_db: float, peak_db: float, most_gain_db: float) -> tuple[float, torch.Tensor]:
    x = torch.from_numpy(clip.astype(np.float64))
    rms, peak = x.square().mean().sqrt(), x.abs().max()
    if peak == 0:
        return 0.0, x
    gain_db = min(target_db - 20 * math.log10(rms), peak_db - 20 * math.log10(peak), most_gain_db)
    return gain_db, torchaudio.functional.gain(x, gain_db)


def decibels(amplitude: float) -> float | None:
    return float(f"{20 * math.log10(amplitude):.9g}") if amplitude > 0 else None


def build() -> dict[str, Any]:
    clips = sounds()
    cases = []
    for name, (target, peak, most) in LEVELS.items():
        gains, levels, peaks, out = [], [], [], []
        for c, own in enumerate(LENGTHS):
            gain_db, after = even(clips[c, :own], target, peak, most)
            gains.append(float(f"{gain_db:.9g}"))
            levels.append(decibels(float(after.square().mean().sqrt())))
            peaks.append(decibels(float(after.abs().max())))
            if c < 3 and name in WAVEFORMS:
                out.append(values(after.numpy()))
        cases.append({"name": name, "target_db": target, "peak_db": peak, "most_gain_db": most, "gain_db": gains,
                      "level_db": levels, "peak_after_db": peaks, "waveforms": out})
    return {
        "schema_version": SCHEMA_VERSION,
        "versions": {"torch": torch.__version__, "torchaudio": torchaudio.__version__, "numpy": np.__version__},
        "generator": Path(__file__).name,
        "samples": SAMPLES,
        "lengths": LENGTHS,
        "sounds": [float(f"{v:.5g}") for v in clips.reshape(-1).tolist()],
        "level": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    output.write_text(json.dumps(build(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"{output}: {output.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
