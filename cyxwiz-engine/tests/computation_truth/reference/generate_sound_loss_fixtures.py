#!/usr/bin/env python3
"""PyTorch fixtures for the losses that compare sounds (cyxwiz/losses/audio.h:
SISDRLoss, MultiResolutionStftLoss), alone and behind Apply Mask.

The reference is each loss's formula written with torch, on each clip alone, in
float64, with autograd for the gradient of the prediction. Everything is made
here from seeded noise; the inputs have four decimals, so the file holds them
exactly and the Engine reads the same float32 values.

  si_sdr   -10 log10((|a s|^2 + eps) / (|e - a s|^2 + eps)), a = <e, s> / (|s|^2
           + eps), with and without the means taken off; 0 for a target of |s|^2 <= eps
  stft     per resolution |S - E| / |S| + mean |log S - log E| with magnitudes
           sqrt(re^2 + im^2 + floor) of torch.stft (periodic Hann, center,
           reflect); the mean over the resolutions, one without a frame counting 0;
           the first term 0 where the target's mean power is not above the floor

Cases (fixtures/sound_losses_pytorch.json):
  clips    clips of different lengths, each a target, a prediction near it, and an
           offset on both: SI-SDR with and without zero_mean, and the STFT loss at
           three small resolutions with both terms and with each alone; one clip is
           too short for the largest resolution
  edges    a silent target, a silent prediction, a prediction equal to the target,
           and a target of 0.0001 whose power is above the floor in the two longer
           windows and under it in the shortest, for both losses; the silent ones
           are shorter than the batch, so that what counts after a clip's own
           frames shows against a silent target
  default  the STFT loss at each of the three default resolutions at 8000 Hz
  chain    a mask, magnitude and complex, applied to a sound (torch.istft(mask x
           torch.stft)), into the mean of each loss over the clips: the mask's
           gradient
"float32_noise" is how far torch's own float32 result is from its float64 one:
for a loss the difference, for a gradient the largest difference in a clip over
its largest value; the worst clip of a case.

Run it with the oracle venv (see the computation_truth README), then record the
fixture:

    <venv>/Scripts/python generate_sound_loss_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update sound_losses_pytorch.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "sound_losses_pytorch.json"

EPS = 1e-8
POWER_FLOOR = 1e-7
SMALL = [(64, 50, 16), (128, 100, 32), (32, 24, 8)]  # n_fft, win_length, hop_length
DEFAULT_8000 = [(256, 200, 40), (512, 400, 80), (128, 80, 16)]  # 25/5, 50/10 and 10/2 ms at 8000 Hz
LENGTHS = [301, 180, 243, 50]  # 50 samples: no frame at n_fft 128

LossOf = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def values(a: torch.Tensor) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in a.detach().reshape(-1).double().tolist()]


def rounded(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.round(a, 4).astype(np.float32))


def si_sdr(e: torch.Tensor, s: torch.Tensor, zero_mean: bool = False) -> torch.Tensor:
    if zero_mean:
        e, s = e - e.mean(), s - s.mean()
    if float((s * s).sum()) <= EPS:
        return 0.0 * e.sum()
    a = (e * s).sum() / ((s * s).sum() + EPS)
    return -10.0 * torch.log10((((a * s) ** 2).sum() + EPS) / (((e - a * s) ** 2).sum() + EPS))


def stft_loss(e: torch.Tensor, s: torch.Tensor, resolutions: list[tuple[int, int, int]], convergence: float = 1.0,
              magnitude: float = 1.0) -> torch.Tensor:
    total = 0.0 * e.sum()
    for n_fft, win_length, hop_length in resolutions:
        if e.shape[0] <= n_fft // 2:
            continue
        window = torch.hann_window(win_length, periodic=True, dtype=e.dtype)

        def magnitudes(x: torch.Tensor) -> torch.Tensor:
            z = torch.stft(x, n_fft, hop_length, win_length, window, center=True, pad_mode="reflect",
                           normalized=False, onesided=True, return_complex=True)
            return torch.sqrt(z.real ** 2 + z.imag ** 2 + POWER_FLOOR)

        big_e, big_s = magnitudes(e), magnitudes(s)
        if float((big_s ** 2).mean()) > 2 * POWER_FLOOR:
            total = total + convergence * torch.linalg.vector_norm(big_s - big_e) / torch.linalg.vector_norm(big_s)
        total = total + magnitude * (big_s.log() - big_e.log()).abs().mean()
    return total / len(resolutions)


def loss_and_gradient(loss: LossOf, e: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    e = e.clone().requires_grad_()
    value = loss(e, s)
    value.backward()
    return value.detach(), e.grad


def of_clips(loss: LossOf, clips: list[tuple[torch.Tensor, torch.Tensor]]) -> dict[str, Any]:
    """Each clip's loss and gradient, one after another, and the float32 noise of both."""
    losses, gradients, loss_noise, gradient_noise = [], [], 0.0, 0.0
    for e, s in clips:
        value, gradient = loss_and_gradient(loss, e.double(), s.double())
        value32, gradient32 = loss_and_gradient(loss, e, s)
        losses.append(value)
        gradients.append(gradient)
        loss_noise = max(loss_noise, float((value32.double() - value).abs()))
        largest = float(gradient.abs().max())
        gradient_noise = max(gradient_noise, float((gradient32.double() - gradient).abs().max()) / (largest or 1.0))
    return {"loss": values(torch.stack(losses)), "gradient": values(torch.cat(gradients)),
            "loss_noise": float(f"{loss_noise:.3g}"), "gradient_noise": float(f"{gradient_noise:.3g}")}


def stored(clips: list[tuple[torch.Tensor, torch.Tensor]]) -> dict[str, Any]:
    return {"lengths": [e.shape[0] for e, _ in clips], "prediction": values(torch.cat([e for e, _ in clips])),
            "target": values(torch.cat([s for _, s in clips]))}


def pair(rng: np.random.Generator, samples: int, offset: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """A prediction near its target: two tones that swell, and noise on the prediction."""
    t = np.arange(samples)
    f, g = rng.uniform(0.02, 0.09), rng.uniform(0.15, 0.4)
    target = (0.4 * np.sin(2 * np.pi * f * t) + 0.2 * np.sin(2 * np.pi * g * t)) * (0.6 + 0.4 * np.sin(t / 40.0))
    prediction = 0.8 * target + rng.normal(0.0, 0.06, samples)
    return rounded(prediction + offset), rounded(target + 0.5 * offset)


def clips_case(rng: np.random.Generator) -> dict[str, Any]:
    clips = [pair(rng, n, 0.1) for n in LENGTHS]
    return stored(clips) | {
        "resolutions": SMALL,
        "si_sdr": of_clips(si_sdr, clips),
        "si_sdr_zero_mean": of_clips(lambda e, s: si_sdr(e, s, True), clips),
        "stft": of_clips(lambda e, s: stft_loss(e, s, SMALL), clips),
        "stft_convergence": of_clips(lambda e, s: stft_loss(e, s, SMALL, 1.0, 0.0), clips),
        "stft_magnitude": of_clips(lambda e, s: stft_loss(e, s, SMALL, 0.0, 0.5), clips),
    }


def edges_case(rng: np.random.Generator) -> dict[str, Any]:
    noise = rounded(rng.normal(0.0, 0.1, 200))
    silence = torch.zeros(200)
    # In the order the test names them; the silent ones shorter than the batch.
    faint = rounded(np.where(np.arange(190) % 7 < 3, 1e-4, -1e-4) * np.where(np.arange(190) % 5 < 2, 1, -1))
    clips = [(noise[:170], silence[:170]), (silence[:140], noise[:140]), (noise, noise), (noise[:190], faint)]
    powers = [float(torch.stft(faint.double(), n, h, w, torch.hann_window(w, dtype=torch.float64), center=True,
                               pad_mode="reflect", return_complex=True).abs().square().mean()) for n, w, h in SMALL]
    assert powers[0] > 1.3 * POWER_FLOOR and powers[1] > 1.3 * POWER_FLOOR and powers[2] < 0.95 * POWER_FLOOR, powers
    return stored(clips) | {
        "resolutions": SMALL,
        "si_sdr": of_clips(si_sdr, clips),
        "stft": of_clips(lambda e, s: stft_loss(e, s, SMALL), clips),
    }


def default_case(rng: np.random.Generator) -> dict[str, Any]:
    clips = [pair(rng, n) for n in [401, 330]]
    return stored(clips) | {
        "sample_rate": 8000,
        "resolutions": DEFAULT_8000,
        "stft": [of_clips(lambda e, s, r=r: stft_loss(e, s, [r]), clips) for r in DEFAULT_8000],
    }


def chain_case(rng: np.random.Generator) -> dict[str, Any]:
    n_fft, win_length, hop_length = 64, 64, 16
    bins = n_fft // 2 + 1
    clips = [pair(rng, n) for n in [253, 150, 201]]
    masks = [torch.from_numpy(np.round(rng.uniform(0.0, 1.0, (1 + s.shape[0] // hop_length, 2 * bins)), 4)
                              .astype(np.float32)) for _, s in clips]
    losses = {"si_sdr": si_sdr, "stft": lambda e, s: stft_loss(e, s, SMALL)}

    def chain(loss: LossOf, kind: str, dtype: torch.dtype) -> tuple[torch.Tensor, list[torch.Tensor]]:
        window = torch.hann_window(win_length, periodic=True, dtype=dtype)
        given = [(m if kind == "complex" else m[:, :bins]).to(dtype).clone().requires_grad_() for m in masks]
        total = 0.0
        for (sound, target), m in zip(clips, given):
            z = torch.stft(sound.to(dtype), n_fft, hop_length, win_length, window, center=True, pad_mode="reflect",
                           return_complex=True)
            factor = torch.complex(m[:, :bins], m[:, bins:]).T if kind == "complex" else m.T
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y = torch.istft(z * factor, n_fft, hop_length, win_length, window, center=True, length=sound.shape[0])
            total = total + loss(y, target.to(dtype)) / len(clips)
        total.backward()
        return total.detach(), [m.grad for m in given]

    out = stored(clips) | {"n_fft": n_fft, "win_length": win_length, "hop_length": hop_length, "bins": bins,
                           "resolutions": SMALL, "mask": values(torch.cat(masks))}
    for name, loss in losses.items():
        for kind in ["magnitude", "complex"]:
            value, gradients = chain(loss, kind, torch.float64)
            value32, gradients32 = chain(loss, kind, torch.float32)
            noise = max(float((b.double() - a).abs().max() / a.abs().max()) for a, b in zip(gradients, gradients32))
            out[f"{name}_{kind}"] = {"loss": values(value), "mask_gradient": values(torch.cat(gradients)),
                                     "loss_noise": float(f"{float((value32.double() - value).abs()):.3g}"),
                                     "gradient_noise": float(f"{noise:.3g}")}
    return out


def payload() -> dict[str, Any]:
    rng = np.random.default_rng(25126)
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_sound_loss_fixtures.py",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
        "eps": EPS,
        "power_floor": POWER_FLOOR,
        "clips": clips_case(rng),
        "edges": edges_case(rng),
        "default": default_case(rng),
        "chain": chain_case(rng),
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
