#!/usr/bin/env python3
"""torchaudio fixtures for Kaldi's filterbank features and pre-emphasis
(cyxwiz/audio_dsp.h: KaldiFbank, KaldiFrameCount, Preemphasis).

The clips are made here from seeded noise and tones; the second lies off zero,
so that a frame's mean matters. Features are stored in the Engine's layout,
(mels, frames, clips) column-major: the row-major [clips, frames, mels]
torchaudio gives for each clip.

Cases (fixtures/audio_kaldi_torchaudio.json):
  fbank        torchaudio.compliance.kaldi.fbank(dither=0) in float64, clip by
               clip: its defaults, frames past the clip's ends, the other
               windows, frames that are no power of two, magnitudes, linear
               energies, three sample rates (22050 Hz x 25 ms is no whole
               number of samples), samples times 32768
  lengths      a batch of clips of 2000, 1333 and 420 own samples, each clip
               alone; the batch holds large values after them
  short        a clip shorter than a frame without snip_edges, which torchaudio
               refuses: the clip is laid out here sample by sample, back and
               forth, and torchaudio reads whole frames of that
  preemphasis  torchaudio.functional.preemphasis, 0.97 and 0.5

Run it with the oracle venv (see the computation_truth README), then record the
fixture:

    <venv>/Scripts/python generate_audio_kaldi_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update audio_kaldi_torchaudio.json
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
import torchaudio.compliance.kaldi as kaldi
import torchaudio.functional as AF

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "audio_kaldi_torchaudio.json"
SAMPLES = 2000


def values(a: Any) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in np.asarray(a, dtype=np.float64).reshape(-1).tolist()]


def sounds() -> np.ndarray:
    rng = np.random.default_rng(25123)
    t = np.arange(SAMPLES) / 16000.0
    first = 0.4 * np.sin(2 * math.pi * 300 * t) + 0.05 * rng.standard_normal(SAMPLES)
    second = 0.25 + 0.1 * np.sin(2 * math.pi * (200 * t + 12000 * t * t)) + 0.01 * rng.standard_normal(SAMPLES)
    return np.stack([first, second]).astype(np.float32)


SOUNDS = sounds()
DEFAULTS = dict(sample_rate=16000, frame_length_ms=25.0, frame_shift_ms=10.0, window="povey", preemphasis=0.97,
                remove_dc_offset=True, round_to_power_of_two=True, snip_edges=True, n_mels=23, f_min=20.0, f_max=0.0,
                use_power=True, use_log=True)


def fbank(clip: np.ndarray, s: dict[str, Any]) -> np.ndarray:
    """[frames, mels] of one clip."""
    names = {"hann": "hanning", "hamming": "hamming", "povey": "povey", "rectangular": "rectangular"}
    return kaldi.fbank(
        torch.from_numpy(clip.astype(np.float64)).unsqueeze(0), dither=0.0, sample_frequency=float(s["sample_rate"]),
        frame_length=s["frame_length_ms"], frame_shift=s["frame_shift_ms"], window_type=names[s["window"]],
        preemphasis_coefficient=s["preemphasis"], remove_dc_offset=s["remove_dc_offset"],
        round_to_power_of_two=s["round_to_power_of_two"], snip_edges=s["snip_edges"], num_mel_bins=s["n_mels"],
        low_freq=s["f_min"], high_freq=s["f_max"], use_power=s["use_power"], use_log_fbank=s["use_log"]).numpy()


def fbank_cases() -> list[dict[str, Any]]:
    cases = []
    for name, scale, changed in [
        ("defaults", 1.0, {}),
        ("frames_past_the_ends", 1.0, dict(snip_edges=False)),
        ("hann_40_mels_f_max_from_nyquist", 1.0, dict(window="hann", n_mels=40, f_max=-400.0)),
        ("hamming_magnitude_linear", 1.0, dict(window="hamming", use_power=False, use_log=False)),
        ("rectangular_frame_400", 1.0, dict(window="rectangular", round_to_power_of_two=False, remove_dc_offset=False,
                                            preemphasis=0.0, f_max=7600.0)),
        ("rate_8000", 1.0, dict(sample_rate=8000, n_mels=15)),
        ("rate_22050_ends", 1.0, dict(sample_rate=22050, snip_edges=False, preemphasis=0.9)),
        ("shift_above_half_a_frame", 1.0, dict(frame_shift_ms=30.0, snip_edges=False)),
        ("samples_times_32768", 32768.0, {}),
    ]:
        s = DEFAULTS | changed
        out = np.stack([fbank(clip * np.float32(scale), s) for clip in SOUNDS])
        cases.append({"name": name, "settings": s, "scale": scale, "frames": out.shape[1], "expected": values(out)})
    return cases


def lengths_cases() -> list[dict[str, Any]]:
    lengths = [2000, 1333, 420]
    batch = np.stack([SOUNDS[0], SOUNDS[1], SOUNDS[0][::-1]]).copy()
    for c, own in enumerate(lengths):
        batch[c, own:] = 1000.0
    cases = []
    for snip in (True, False):
        s = DEFAULTS | dict(snip_edges=snip)
        alone = [fbank(batch[c, :own], s) for c, own in enumerate(lengths)]
        out = np.zeros((3, alone[0].shape[0], s["n_mels"]))
        for c, features in enumerate(alone):
            out[c, :features.shape[0]] = features
        cases.append({"name": "snip" if snip else "ends", "settings": s, "lengths": lengths,
                      "own_frames": [f.shape[0] for f in alone], "waveforms": values(batch),
                      "frames": out.shape[1], "expected": values(out)})
    return cases


def short_case() -> dict[str, Any]:
    samples = 90  # a frame of 400: the clip back and forth more than four times
    s = DEFAULTS | dict(snip_edges=False)
    clip = SOUNDS[0][:samples]
    frames = (samples + 80) // 160
    before = 200 - 80
    laid = []
    for i in range(-before, frames * 160 + 400):
        while not 0 <= i < samples:
            i = -1 - i if i < 0 else 2 * samples - 1 - i
        laid.append(clip[i])
    out = fbank(np.array(laid, np.float32), DEFAULTS)[:frames]
    return {"name": "short", "settings": s, "samples": samples, "frames": frames, "expected": values(out)}


def preemphasis_cases() -> list[dict[str, Any]]:
    x = torch.from_numpy(SOUNDS.astype(np.float64))
    return [{"coefficient": c, "expected": values(AF.preemphasis(x, c)[:, :400].numpy())} for c in (0.97, 0.5)]


def payload() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_audio_kaldi_fixtures.py",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "torchaudio": torchaudio.__version__, "numpy": np.__version__},
        "samples": SAMPLES,
        "clips": SOUNDS.shape[0],
        "sounds": values(SOUNDS),
        "fbank": fbank_cases(),
        "lengths": lengths_cases(),
        "short": short_case(),
        "preemphasis": preemphasis_cases(),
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
