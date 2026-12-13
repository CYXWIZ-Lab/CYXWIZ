#!/usr/bin/env python3
"""torchaudio fixtures for the audio feature nodes, per option
(fixtures/audio_nodes_torchaudio.json).

Each case is a Spectrogram, Mel Spectrogram or MFCC node: the parameters it
holds besides its defaults, as the graph saves them, and what
torchaudio.transforms gives for them on every clip. test_audio_training puts
the node in a graph, compiles it, computes the features with what the compiler
read, and compares. A case without parameters is the node as it is dropped on
the canvas: torchaudio's own defaults, in dB with top_db 80.

A clip is transformed alone (AmplitudeToDB takes one top_db over a 3-D batch;
the Engine's is each clip's own). Values are the Engine's layout, [clips,
frames, bins] row-major (torchaudio's [bins, frames] transposed).

Run it with the oracle venv (see the computation_truth README), then record it:

    D:/dev/tools/oracle-venv/Scripts/python.exe generate_audio_node_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update audio_nodes_torchaudio.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torchaudio
import torchaudio.functional as AF
import torchaudio.transforms as AT

OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "audio_nodes_torchaudio.json"
RATE = 8000
SAMPLES = 900
WINDOWS = {"hann": torch.hann_window, "hamming": torch.hamming_window, "rectangular": torch.ones}


def clips() -> torch.Tensor:
    """Two clips at 8 kHz, float32: two tones in noise, and a much quieter
    sweep that dies away to near-silence, so that top_db raises some of its
    values and one top_db over both clips would raise others."""
    g = torch.Generator().manual_seed(2516)
    t = torch.arange(SAMPLES, dtype=torch.float64) / RATE
    noise = torch.randn(2, SAMPLES, generator=g, dtype=torch.float64)
    tones = 0.4 * torch.sin(2 * math.pi * 330 * t) + 0.2 * torch.sin(2 * math.pi * 1900 * t) + 0.02 * noise[0]
    sweep = torch.sin(2 * math.pi * (100 * t + 0.5 * (3700 / t[-1].item()) * t * t))
    fading = 0.02 * torch.exp(-t * 60) * sweep + 1e-7 * noise[1]
    return torch.stack([tones, fading]).float()


CLIPS = clips()


def scaled(features: torch.Tensor, scale: str, power: int, top_db: float, floor: float) -> torch.Tensor:
    if scale == "linear":
        return features
    if scale == "log":
        return torch.log(torch.clamp(features, min=floor))
    to_db = AT.AmplitudeToDB("power" if power == 2 else "magnitude", top_db=top_db if top_db > 0 else None)
    assert to_db.amin == 1e-10 == floor
    return to_db(features)


def transform(node: str, p: dict[str, str]) -> Callable[[torch.Tensor], torch.Tensor]:
    """The node's parameters, defaults filled in, as torchaudio's transform of
    one clip."""
    n_fft = int(p.get("n_fft", 400))
    win = int(p.get("win_length", 0)) or n_fft
    stft = dict(n_fft=n_fft, win_length=win, hop_length=int(p.get("hop_length", 0)) or win // 2,
                window_fn=WINDOWS[p.get("window", "hann")], center=p.get("center", "true") == "true",
                pad_mode=p.get("pad_mode", "reflect"), power=float(p.get("power", 2)))
    scale = dict(scale=p.get("scale", "db"), power=int(p.get("power", 2)), top_db=float(p.get("top_db", 80)),
                 floor=float(p.get("floor", 1e-10)))
    if node == "Spectrogram":
        return lambda x: scaled(AT.Spectrogram(**stft)(x), **scale)
    mel_args = dict(stft, n_mels=int(p.get("n_mels", 128)), f_min=float(p.get("fmin", 0)),
                    f_max=float(p.get("fmax", 0)) or None, mel_scale=p.get("mel_scale", "htk"),
                    norm=None if p.get("mel_norm", "none") == "none" else p["mel_norm"])
    if node == "MelSpectrogram":
        return lambda x: scaled(AT.MelSpectrogram(sample_rate=RATE, **mel_args)(x), **scale)
    n_mfcc = int(p.get("n_mfcc", 40))
    if scale["scale"] == "db":
        # AT.MFCC fixes top_db at 80.
        assert scale["top_db"] == 80
        return AT.MFCC(sample_rate=RATE, n_mfcc=n_mfcc, melkwargs=mel_args)
    dct = AF.create_dct(n_mfcc, mel_args["n_mels"], "ortho")
    mel = AT.MelSpectrogram(sample_rate=RATE, **mel_args)
    return lambda x: torch.matmul(scaled(mel(x), **scale).transpose(-1, -2), dct).transpose(-1, -2)


SMALL = {"n_fft": "256", "hop_length": "100", "n_mels": "20"}

CASES: list[tuple[str, str, dict[str, str]]] = [
    ("spectrogram, as dropped", "Spectrogram", {}),
    ("spectrogram, linear power", "Spectrogram", {"n_fft": "128", "scale": "linear"}),
    ("spectrogram, linear magnitude", "Spectrogram", {"n_fft": "128", "scale": "linear", "power": "1"}),
    ("spectrogram, dB of the magnitude", "Spectrogram", {"n_fft": "128", "power": "1"}),
    # One bin at a floor of 1e-10 is the float32 FFT's rounding; a mel band sums several.
    ("spectrogram, natural log, floor 1e-8", "Spectrogram", {"n_fft": "128", "scale": "log", "floor": "1e-8"}),
    ("mel, as dropped", "MelSpectrogram", {}),
    ("mel, dB", "MelSpectrogram", dict(SMALL)),
    ("mel, natural log", "MelSpectrogram", dict(SMALL, scale="log")),
    ("mel, linear", "MelSpectrogram", dict(SMALL, scale="linear")),
    ("mel, dB without a limit", "MelSpectrogram", dict(SMALL, top_db="0")),
    ("mel, dB, top dB 30", "MelSpectrogram", dict(SMALL, top_db="30")),
    ("mel, natural log, floor 0.001", "MelSpectrogram", dict(SMALL, scale="log", floor="0.001")),
    ("mel, window 200 of 256, Hamming", "MelSpectrogram", dict(SMALL, win_length="200", window="hamming")),
    ("mel, rectangular window", "MelSpectrogram", dict(SMALL, window="rectangular")),
    ("mel, frames not centred", "MelSpectrogram", dict(SMALL, center="false")),
    ("mel, ends padded with zeros", "MelSpectrogram", dict(SMALL, pad_mode="constant")),
    ("mel, ends padded with the edge sample", "MelSpectrogram", dict(SMALL, pad_mode="replicate")),
    ("mel, Slaney scale and norm, 100 to 3000 Hz, magnitude", "MelSpectrogram",
     dict(SMALL, mel_scale="slaney", mel_norm="slaney", fmin="100", fmax="3000", power="1")),
    ("MFCC, as dropped", "MFCC", {}),
    ("MFCC, 13 of 20 bands", "MFCC", dict(SMALL, n_mfcc="13")),
    ("MFCC, of the natural log", "MFCC", dict(SMALL, n_mfcc="13", scale="log")),
]


def values(t: torch.Tensor) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in t.detach().reshape(-1).double().tolist()]


def case(name: str, node: str, parameters: dict[str, str]) -> dict[str, Any]:
    features = torch.stack([transform(node, parameters)(clip) for clip in CLIPS])
    return {"name": name, "node": node, "parameters": parameters, "bins": features.shape[1],
            "frames": features.shape[2], "out": values(features.transpose(-1, -2).contiguous())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    payload = {
        "schema_version": 1,
        "generator": "generate_audio_node_fixtures.py",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "torchaudio": torchaudio.__version__},
        "sample_rate": RATE, "samples": SAMPLES, "clips": [values(clip) for clip in CLIPS],
        "cases": [case(*c) for c in CASES],
    }
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.output}: {len(CASES)} cases")


if __name__ == "__main__":
    main()
