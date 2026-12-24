#!/usr/bin/env python3
"""librosa fixtures for PCEN, chroma and the values per frame
(cyxwiz/audio_dsp.h: Pcen, ChromaFilterbank, ChromaSpectrogram, RmsEnergy,
ZeroCrossingRate, SpectralCentroid, SpectralBandwidth, SpectralRolloff).

The clips are made here from seeded noise and tones; one ends in digital
silence. Features are stored in the Engine's layout, (rows, frames, clips)
column-major: the row-major [clips, frames, rows] order (librosa gives [clips,
rows, frames]). The spectrograms the functions read are float32 and stored with
the case; the results are computed in float64 from them.

Cases (fixtures/audio_measures_librosa.json):
  waveform  librosa.feature.rms and zero_crossing_rate on frames laid out with
            numpy.pad as the Engine's PadMode says (center=False): reflect,
            constant (librosa's own padding for rms), edge (its own for the
            crossings), no padding, an odd frame. The clips hold exact zeros and
            values of 1e-11, below librosa's threshold
  spectral  spectral_centroid, spectral_bandwidth(p=2), spectral_rolloff at
            0.85 and 0.5 of a magnitude and a power spectrogram. No frame's
            rolloff lies near a tie: a bin's running sum is never within 1e-4
            of the share (this script stops if one is), so float32 rounding
            cannot move it by a bin
  chroma    filters.chroma and chroma_stft(S, tuning) for 12, 24 and 7 classes,
            tuned and not, power spectrograms
  pcen      librosa.pcen with `zi` = (1 - b) x the first frame, b its own
            smoothing coefficient: the smoother starts at the first frame. Its
            defaults, other settings, bias 0, one frame, a time constant below
            a frame

Run it in a venv with librosa 1.1.0 (see the computation_truth README), then
record the fixture:

    <venv>/Scripts/python generate_audio_measures_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update audio_measures_librosa.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import scipy

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "audio_measures_librosa.json"
SAMPLES = 2400
PAD = {"reflect": "reflect", "constant": "constant", "replicate": "edge"}


def values(a: Any) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in np.asarray(a, dtype=np.float64).reshape(-1).tolist()]


def engine_order(features: np.ndarray) -> np.ndarray:
    """librosa [clips, rows, frames] -> the Engine's [clips, frames, rows]."""
    return np.swapaxes(features, -1, -2)


def sounds() -> np.ndarray:
    rng = np.random.default_rng(25124)
    t = np.arange(SAMPLES) / 16000.0
    chord = sum(np.sin(2 * math.pi * f * t) for f in (440.0, 554.37, 659.26)) / 6 + 0.01 * rng.standard_normal(SAMPLES)
    noise = 0.3 * rng.standard_normal(SAMPLES) * np.exp(-t * 20)
    noise[200:230] = 0.0
    noise[230:260] = -1e-11  # under the crossings' threshold: a zero
    noise[1500:] = 0.0
    return np.stack([chord, noise]).astype(np.float32)


SOUNDS = sounds()


def spectrogram(n_fft: int, hop: int, power: float) -> np.ndarray:
    """[clips, bins, frames] float32: what the cases feed the Engine."""
    s = librosa.stft(SOUNDS.astype(np.float64), n_fft=n_fft, hop_length=hop, pad_mode="reflect")
    return (np.abs(s) ** power).astype(np.float32)


def waveform_cases() -> list[dict[str, Any]]:
    cases = []
    for n_fft, hop, center, mode in [(400, 160, True, "reflect"), (512, 128, True, "constant"), (256, 100, True, "replicate"),
                                     (375, 120, True, "reflect"), (300, 77, False, "reflect")]:
        x = SOUNDS.astype(np.float64)
        if center:
            x = np.pad(x, ((0, 0), (n_fft // 2, n_fft // 2)), mode=PAD[mode])
        rms = librosa.feature.rms(y=x, frame_length=n_fft, hop_length=hop, center=False, dtype=np.float64)
        crossings = librosa.feature.zero_crossing_rate(x, frame_length=n_fft, hop_length=hop, center=False)
        cases.append({"n_fft": n_fft, "hop_length": hop, "center": center, "pad_mode": mode, "frames": rms.shape[-1],
                      "rms": values(engine_order(rms)), "zero_crossing_rate": values(engine_order(crossings))})
    return cases


def spectral_cases() -> list[dict[str, Any]]:
    cases = []
    for rate, n_fft, hop, power in [(16000, 256, 200, 1.0), (22050, 200, 200, 2.0), (8000, 125, 100, 1.0)]:
        s = spectrogram(n_fft, hop, power)
        wide = s.astype(np.float64)
        case = {"sample_rate": rate, "n_fft": n_fft, "hop_length": hop, "power": power, "frames": s.shape[-1],
                "spectrogram": values(engine_order(s)),
                "centroid": values(engine_order(librosa.feature.spectral_centroid(S=wide, sr=rate, n_fft=n_fft))),
                "bandwidth": values(engine_order(librosa.feature.spectral_bandwidth(S=wide, sr=rate, n_fft=n_fft))),
                "shares": [0.85, 0.5], "rolloff": []}
        for share in case["shares"]:
            total = np.cumsum(wide, axis=1)
            relative = np.abs(total / np.maximum(total[:, -1:], 1e-300) - share)
            if relative[np.broadcast_to(total[:, -1:] > 0, total.shape)].min() < 1e-4:
                raise SystemExit(f"rolloff {share} at n_fft {n_fft} is near a tie: change the clips")
            case["rolloff"].append(values(engine_order(
                librosa.feature.spectral_rolloff(S=wide, sr=rate, n_fft=n_fft, roll_percent=share))))
        cases.append(case)
    return cases


def chroma_cases() -> list[dict[str, Any]]:
    cases = []
    for rate, n_fft, classes, tuning in [(16000, 512, 12, 0.0), (22050, 400, 24, 0.25), (8000, 125, 7, -0.4)]:
        s = spectrogram(n_fft, 400, 2.0)
        table = librosa.filters.chroma(sr=rate, n_fft=n_fft, n_chroma=classes, tuning=tuning, dtype=np.float64)
        out = librosa.feature.chroma_stft(S=s.astype(np.float64), sr=rate, n_fft=n_fft, n_chroma=classes, tuning=tuning,
                                          dtype=np.float64)
        cases.append({"sample_rate": rate, "n_fft": n_fft, "n_chroma": classes, "tuning": tuning, "frames": s.shape[-1],
                      "filterbank": values(table), "spectrogram": values(engine_order(s)),
                      "expected": values(engine_order(out))})
    return cases


def pcen_cases() -> list[dict[str, Any]]:
    cases = []
    rate, hop = 16000, 160
    mel = librosa.feature.melspectrogram(y=SOUNDS.astype(np.float64), sr=rate, n_fft=400, hop_length=hop, n_mels=20,
                                         pad_mode="reflect").astype(np.float32)
    defaults = dict(gain=0.98, bias=2.0, power=0.5, time_constant=0.4, epsilon=1e-6)
    for name, scale, frames, changed in [
        ("defaults", 1.0, None, {}),
        ("samples_times_32768", 32768.0**2, None, {}),
        ("other_settings", 1.0, None, dict(gain=0.6, bias=10.0, power=0.25, time_constant=0.06, epsilon=1e-3)),
        ("bias_0", 1.0, None, dict(bias=0.0)),
        ("one_frame", 1.0, 1, {}),
        ("under_a_frame", 1.0, None, dict(time_constant=0.004)),
    ]:
        s = defaults | changed
        energies = (mel[..., :frames] * np.float32(scale)).astype(np.float32)
        t = s["time_constant"] * rate / hop
        b = (math.sqrt(1 + 4 * t**2) - 1) / (2 * t**2)
        wide = energies.astype(np.float64)
        out = librosa.pcen(wide, sr=rate, hop_length=hop, gain=s["gain"], bias=s["bias"], power=s["power"],
                           time_constant=s["time_constant"], eps=s["epsilon"], zi=(1 - b) * wide[..., :1])
        cases.append({"name": name, "sample_rate": rate, "hop_length": hop, "settings": s, "rows": energies.shape[1],
                      "frames": energies.shape[2], "energies": values(engine_order(energies)),
                      "expected": values(engine_order(out))})
    return cases


def payload() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_audio_measures_fixtures.py",
        "versions": {"python": sys.version.split()[0], "librosa": librosa.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "samples": SAMPLES,
        "clips": SOUNDS.shape[0],
        "sounds": values(SOUNDS),
        "waveform": waveform_cases(),
        "spectral": spectral_cases(),
        "chroma": chroma_cases(),
        "pcen": pcen_cases(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(json.dumps(payload(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.output.name}")


if __name__ == "__main__":
    main()
