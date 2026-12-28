#!/usr/bin/env python3
"""PyTorch fixtures for Apply Mask (cyxwiz/audio_layers.h) and what it is made of
(cyxwiz/audio_dsp.h: Stft, StftAdjoint, InverseStft, InverseStftAdjoint by own
lengths).

The reference is torch.stft and torch.istft on each clip alone, in float64, with
autograd for every gradient. Everything is made here from seeded noise; the
inputs have four decimals, so the file holds them exactly and the Engine reads
the same float32 values.

Cases (fixtures/apply_mask_pytorch.json), one per STFT setting, each a batch of
clips of different lengths that the hop does not divide:
  hann_quarter_hop   n_fft 64, window 64, hop 16, center; one clip is shorter than
                     half the FFT and has no frame: 0, and gradients of 0
  hann_short_window  n_fft 80, window 50, hop 25 (half the window), center
  hamming_no_center  n_fft 48, window 48, hop 16, no center
  odd                n_fft 45, window 36, hop 12, center
  constant           n_fft 64, window 48, hop 12, center, zeros around the clip;
                     one clip is shorter than half the FFT
  replicate          n_fft 48, window 48, hop 12, center, the end samples repeated;
                     one clip is shorter than half the FFT

Of each clip, frames first, then columns, the Engine's order:
  sound     [samples]
  mask      [frames, 2 bins]: a complex mask, real parts, then imaginary parts; its
            real half is the magnitude mask, and the whole of it is also the
            spectrum given to InverseStft and the gradient given to StftAdjoint
  given     [samples]: the gradient of the output
  istft     InverseStft(mask); stft_adjoint: StftAdjoint(mask)
  complex, magnitude   Apply Mask's output, the mask's gradient and the sound's
            (magnitude only where the case has it)
"float32_noise" is how far torch's own float32 result is from its float64 one, the
largest difference in a clip over the clip's largest value, the worst clip.

Run it with the oracle venv (see the computation_truth README), then record the
fixture:

    <venv>/Scripts/python generate_apply_mask_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update apply_mask_pytorch.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "apply_mask_pytorch.json"

CASES = [
    # name, n_fft, win_length, hop_length, window, center, pad_mode, magnitude too, samples of each clip
    ("hann_quarter_hop", 64, 64, 16, "hann", True, "reflect", True, [253, 150, 201, 30]),
    ("hann_short_window", 80, 50, 25, "hann", True, "reflect", True, [253, 150, 201]),
    ("hamming_no_center", 48, 48, 16, "hamming", False, "reflect", True, [203, 120, 171]),
    ("odd", 45, 36, 12, "hann", True, "reflect", False, [153, 100, 121]),
    ("constant", 64, 48, 12, "hann", True, "constant", False, [153, 20, 121]),
    ("replicate", 48, 48, 12, "hann", True, "replicate", False, [153, 20, 121]),
]


def values(a: torch.Tensor) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in a.detach().reshape(-1).double().tolist()]


def drawn(rng: np.random.Generator, scale: float, *shape: int) -> torch.Tensor:
    return torch.from_numpy(np.round(rng.uniform(-scale, scale, shape), 4).astype(np.float32))


class Setting:
    def __init__(self, n_fft: int, win_length: int, hop_length: int, window: str, center: bool, pad_mode: str) -> None:
        self.n_fft, self.win_length, self.hop_length = n_fft, win_length, hop_length
        self.window, self.center, self.pad_mode = window, center, pad_mode
        self.bins = n_fft // 2 + 1

    def frames(self, samples: int) -> int:
        pad = self.n_fft // 2 if self.center else 0
        if self.center and self.pad_mode == "reflect" and samples <= pad:
            return 0
        return max(0, 1 + (samples + 2 * pad - self.n_fft) // self.hop_length)

    def _window(self, dtype: torch.dtype) -> torch.Tensor:
        make = {"hann": torch.hann_window, "hamming": torch.hamming_window}[self.window]
        return make(self.win_length, periodic=True, dtype=dtype)

    def stft(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stft(x, self.n_fft, self.hop_length, self.win_length, self._window(x.dtype), center=self.center,
                          pad_mode=self.pad_mode, normalized=False, onesided=True, return_complex=True)

    def istft(self, z: torch.Tensor, samples: int) -> torch.Tensor:
        real = torch.float32 if z.dtype == torch.complex64 else torch.float64
        with warnings.catch_warnings():
            # A clip that goes on past its last frame: zeros there, as wanted.
            warnings.simplefilter("ignore")
            return torch.istft(z, self.n_fft, self.hop_length, self.win_length, self._window(real), center=self.center,
                               normalized=False, onesided=True, length=samples)


def as_complex(columns: torch.Tensor) -> torch.Tensor:
    """[frames, 2 bins] real -> torch's [bins, frames] complex."""
    bins = columns.shape[1] // 2
    return torch.complex(columns[:, :bins], columns[:, bins:]).T


def results(s: Setting, sound: torch.Tensor, mask: torch.Tensor, given: torch.Tensor,
            magnitude: bool) -> dict[str, torch.Tensor]:
    """Everything the case holds, in the inputs' own precision."""
    samples = sound.shape[0]
    out = {"istft": s.istft(as_complex(mask), samples)}
    x = sound.clone().requires_grad_()
    s.stft(x).backward(as_complex(mask))
    out["stft_adjoint"] = x.grad
    for kind in ["complex", "magnitude"] if magnitude else ["complex"]:
        x = sound.clone().requires_grad_()
        m = (mask if kind == "complex" else mask[:, :s.bins]).clone().requires_grad_()
        y = s.istft(s.stft(x) * (as_complex(m) if kind == "complex" else m.T), samples)
        y.backward(given)
        out |= {f"{kind}_out": y, f"{kind}_mask_gradient": m.grad, f"{kind}_sound_gradient": x.grad}
    return out


def case(rng: np.random.Generator, name: str, *settings: Any) -> dict[str, Any]:
    *stft, magnitude, lengths = settings
    s = Setting(*stft)
    clips, noise = [], {}
    for samples in lengths:
        frames = s.frames(samples)
        clip: dict[str, Any] = {"samples": samples, "frames": frames}
        sound, mask, given = drawn(rng, 0.5, samples), drawn(rng, 1.0, frames, 2 * s.bins), drawn(rng, 1.0, samples)
        clip |= {"sound": values(sound), "mask": values(mask), "given": values(given)}
        if frames > 0:
            exact = results(s, sound.double(), mask.double(), given.double(), magnitude)
            rounded = results(s, sound, mask, given, magnitude)
            for key, value in exact.items():
                clip[key] = values(value)
                error = float((rounded[key].double() - value).detach().abs().max() / value.detach().abs().max())
                noise[key] = max(noise.get(key, 0.0), float(f"{error:.3g}"))
        clips.append(clip)
    return {"name": name, "n_fft": s.n_fft, "win_length": s.win_length, "hop_length": s.hop_length,
            "window": s.window, "center": s.center, "pad_mode": s.pad_mode, "magnitude": magnitude, "bins": s.bins,
            "float32_noise": noise, "clips": clips}


def payload() -> dict[str, Any]:
    rng = np.random.default_rng(25125)
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_apply_mask_fixtures.py",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
        "cases": [case(rng, *c) for c in CASES],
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
