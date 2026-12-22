#!/usr/bin/env python3
"""torchaudio fixtures for the way back from a mel spectrogram to sound
(cyxwiz/audio_dsp.h: InverseStft, UnscaleFeatures, InverseMelScale, GriffinLim,
MelToAudio).

Features are stored in the Engine's layout, (bins, frames, clips) column-major:
the row-major [clips, frames, bins] order written here (torch gives [clips,
bins, frames]). Sounds are [clips, samples]. Every clip of a case has the same
length.

Cases (fixtures/audio_synthesis_torchaudio.json):
  istft            torch.istft of spectra that are no sound's STFT (an STFT
                   with every value scaled, and imaginary parts in the first and
                   the last bin): Hann, Hamming and rectangular windows,
                   win_length < n_fft, center on and off, n_fft 400, 256, 512,
                   257 (prime) and 262 (2 x 131: both Bluestein on OpenCL) and
                   375 (odd); no length, a shorter one, one inside the last
                   frame's tail and one past it (zeros). "float32_noise" is
                   how far torch's float32 result is from its float64 one
                   (largest difference / largest value): the last samples of
                   the frames are divided by a window that is nearly 0
  inverse_mel      torchaudio.transforms.InverseMelScale(driver="gelsd"), mels
                   with full rank, with an all-zero band, and more bands than
                   the FFT has bins for; one mel spectrogram no spectrogram has
  refine           the multiplicative update in numpy float64 from the same
                   start, its error |F'S - M| / |M| after some steps, and the
                   smallest error there is (scipy.optimize.nnls, frame by frame)
  griffinlim       torchaudio.functional.griffinlim(rand_init=False): momentum
                   0.99 and 0, power 1 and 2, with and without a length;
                   "float32_noise" as above: the rounding that the steps grow
  mel_to_audio     ln and dB mel spectrograms through torchaudio's own steps

Run it with the oracle venv (see the computation_truth README), then record the
fixture:

    <venv>/Scripts/python generate_audio_synthesis_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update audio_synthesis_torchaudio.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch
import torchaudio
import torchaudio.functional as AF
import torchaudio.transforms as AT
from scipy.optimize import nnls

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "audio_synthesis_torchaudio.json"
RATE = 8000
SAMPLES = 1200


def values(t: torch.Tensor) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in t.detach().reshape(-1).double().tolist()]


def engine_order(features: torch.Tensor) -> torch.Tensor:
    """[clips, bins, frames] -> the Engine's [clips, frames, bins]."""
    return features.transpose(-1, -2).contiguous()


def sounds() -> torch.Tensor:
    """Two clips of 0.15 s, float64 [clips, samples]: a voice-like one (a gliding
    pitch with ten harmonics, loud and quiet) and a quiet tone in noise."""
    g = torch.Generator().manual_seed(25117)
    t = torch.arange(SAMPLES, dtype=torch.float64) / RATE
    phase = 2 * math.pi * (130 * t + 0.5 * 300 * t * t)
    voice = sum(torch.sin(k * phase + 0.7 * k * k) / k for k in range(1, 11))
    voice = 0.25 * voice * (0.55 + 0.45 * torch.sin(2 * math.pi * 9 * t))
    voice = voice + 0.003 * torch.randn(SAMPLES, generator=g, dtype=torch.float64)
    tone = 0.04 * torch.sin(2 * math.pi * 1500 * t) + 0.01 * torch.randn(SAMPLES, generator=g, dtype=torch.float64)
    return torch.stack([voice, tone])


SOUNDS = sounds()


def window_of(s: dict[str, Any], dtype: torch.dtype) -> torch.Tensor:
    make = {"hann": torch.hann_window, "hamming": torch.hamming_window}.get(s["window"])
    if make is None:
        return torch.ones(s["win_length"], dtype=dtype)
    return make(s["win_length"], periodic=True, dtype=dtype)


def stft(x: torch.Tensor, s: dict[str, Any]) -> torch.Tensor:
    return torch.stft(x, s["n_fft"], s["hop_length"], s["win_length"], window_of(s, x.dtype), center=s["center"],
                      pad_mode="reflect", normalized=False, onesided=True, return_complex=True)


def setting(n_fft: int, win_length: int, hop_length: int, window: str = "hann", center: bool = True) -> dict[str, Any]:
    return dict(n_fft=n_fft, win_length=win_length, hop_length=hop_length, window=window, center=center)


def istft_cases() -> list[dict[str, Any]]:
    g = torch.Generator().manual_seed(1)
    cases = []
    for name, s, length in [
        ("hann_400", setting(400, 400, 160), 0),
        ("hann_400_shorter", setting(400, 400, 160), 1000),
        ("hann_400_in_the_tail", setting(400, 400, 160), 1250),
        ("hann_400_past_the_tail", setting(400, 400, 160), 1500),
        ("hamming_256", setting(256, 256, 64, "hamming"), 0),
        ("hann_win_lt_nfft", setting(512, 400, 130), 0),
        ("hann_257_prime", setting(257, 257, 100), 0),
        ("hann_262_even_prime_factor", setting(262, 262, 80), 1200),
        ("hann_375_odd", setting(375, 300, 120), 0),
        ("rectangular_no_center", setting(256, 256, 128, "rectangular", False), 0),
        ("hamming_no_center", setting(256, 256, 100, "hamming", False), 1100),
    ]:
        z = stft(SOUNDS.float(), s)
        z = z * (0.5 + torch.rand(z.shape, generator=g)) + 0.05 * torch.randn(z.shape, generator=g, dtype=z.dtype)
        out = torch.istft(z, s["n_fft"], s["hop_length"], s["win_length"], window_of(s, torch.float32),
                          center=s["center"], normalized=False, onesided=True, length=length or None)
        exact = torch.istft(z.to(torch.complex128), s["n_fft"], s["hop_length"], s["win_length"],
                            window_of(s, torch.float64), center=s["center"], normalized=False, onesided=True,
                            length=length or None)
        noise = float((out.double() - exact).abs().max() / exact.abs().max())
        ordered = engine_order(z)
        cases.append({"name": name, **s, "length": length, "bins": z.shape[1], "frames": z.shape[2],
                      "samples": out.shape[1], "float32_noise": noise, "re": values(ordered.real),
                      "im": values(ordered.imag), "out": values(out)})
    return cases


MEL_CASES = {
    "full_rank_256_24": (dict(n_fft=256, hop_length=128, sample_rate=8000), dict(n_mels=24)),
    "slaney_1024_80": (dict(n_fft=1024, hop_length=256, sample_rate=22050),
                       dict(n_mels=80, f_max=8000.0, norm="slaney", mel_scale="slaney")),
    "one_empty_band_512_128": (dict(n_fft=512, hop_length=256, sample_rate=16000), dict(n_mels=128)),
    "more_bands_than_bins_128_90": (dict(n_fft=128, hop_length=128, sample_rate=8000), dict(n_mels=90, f_min=50.0)),
}


def filters_of(name: str) -> torch.Tensor:
    s, mel = MEL_CASES[name]
    f_max = mel.get("f_max", float(s["sample_rate"] // 2))
    return AF.melscale_fbanks(s["n_fft"] // 2 + 1, mel.get("f_min", 0.0), f_max,
                              mel["n_mels"], s["sample_rate"], mel.get("norm"), mel.get("mel_scale", "htk"))


def described(name: str) -> dict[str, Any]:
    s, mel = MEL_CASES[name]
    return {**s, "win_length": s["n_fft"], "window": "hann", "center": True, "n_mels": mel["n_mels"],
            "f_min": mel.get("f_min", 0.0), "f_max": mel.get("f_max", float(s["sample_rate"] // 2)),
            "norm": mel.get("norm") or "none", "mel_scale": mel.get("mel_scale", "htk")}


def mel_power(name: str) -> torch.Tensor:
    """The linear mel spectrogram of the two sounds, power 2, float32."""
    s = described(name)
    return torch.matmul(filters_of(name).T, stft(SOUNDS.float(), s).abs().pow(2))


def inverse_mel(name: str, mel: torch.Tensor) -> torch.Tensor:
    s, options = MEL_CASES[name]
    back = AT.InverseMelScale(s["n_fft"] // 2 + 1, options["n_mels"], s["sample_rate"], options.get("f_min", 0.0),
                              options.get("f_max"), options.get("norm"), options.get("mel_scale", "htk"),
                              driver="gelsd")
    return torch.stack([back(clip) for clip in mel])


REFINE_STEPS = [0, 1, 2, 5, 10, 50, 1000]


def refined(filters: np.ndarray, mel: np.ndarray) -> dict[str, Any]:
    """Lee and Seung's update in float64 on [bands, columns]: the solution after
    50 steps, the error after REFINE_STEPS and the least error there is."""
    inverse = np.linalg.pinv(filters.T, rcond=np.finfo(np.float32).eps * max(filters.shape))
    s = np.maximum(inverse @ mel, 0.0)
    norm = np.linalg.norm(mel)
    errors = [float(np.linalg.norm(filters.T @ s - mel) / norm)]
    s = np.maximum(s, 1e-6 * s.max(axis=0))
    wanted = filters @ mel
    after_50 = None
    for step in range(1, max(REFINE_STEPS) + 1):
        given = filters @ (filters.T @ s)
        s = s * np.divide(wanted, given, out=np.zeros_like(given), where=given > 0)
        if step in REFINE_STEPS:
            errors.append(float(np.linalg.norm(filters.T @ s - mel) / norm))
        if step == 50:
            after_50 = s
    best = math.sqrt(sum(nnls(filters.T, mel[:, c], maxiter=100000)[1] ** 2 for c in range(mel.shape[1])))
    return {"steps": REFINE_STEPS, "errors": errors, "least_error": float(best / norm), "after_50": after_50}


def mel_cases() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inverse, refine = [], []
    g = torch.Generator().manual_seed(2)
    inputs = [(name, name, mel_power(name)) for name in MEL_CASES]
    # Neighbouring bands share bins: random energies are no spectrogram's.
    inputs.append(("no_spectrograms_256_24", "full_rank_256_24", torch.rand(2, 24, 6, generator=g) ** 4))
    for name, filters_name, mel in inputs:
        base = {"name": name, **described(filters_name), "power": 2.0, "frames": mel.shape[2]}
        out = inverse_mel(filters_name, mel)
        inverse.append({**base, "mel": values(engine_order(mel)), "out": values(engine_order(out))})
        columns = engine_order(mel).reshape(-1, mel.shape[1]).T.double().numpy()  # clips x frames columns
        r = refined(filters_of(filters_name).double().numpy(), columns)
        r["after_50"] = values(torch.from_numpy(r["after_50"].T.copy()))
        refine.append({"name": name, **r})
    return inverse, refine


def griffin_lim(magnitudes: torch.Tensor, s: dict[str, Any], power: float, steps: int, momentum: float,
                length: int) -> torch.Tensor:
    return AF.griffinlim(magnitudes, window_of(s, magnitudes.dtype), s["n_fft"], s["hop_length"], s["win_length"],
                         power, steps, momentum, length or None, False)


def griffinlim_cases() -> list[dict[str, Any]]:
    cases = []
    for name, s, power, steps, momentum, length in [
        ("power1_256_64", setting(256, 256, 64), 1.0, 32, 0.99, 0),
        ("power2_256_64", setting(256, 256, 64), 2.0, 32, 0.99, 1200),
        ("power1_no_momentum", setting(256, 256, 64), 1.0, 32, 0.0, 1200),
        ("power2_no_momentum_400_160", setting(400, 400, 160), 2.0, 32, 0.0, 0),
        ("hamming_win_lt_nfft", setting(512, 400, 128, "hamming"), 2.0, 16, 0.99, 1200),
        ("prime_257", setting(257, 257, 64), 1.0, 8, 0.99, 0),
        ("one_step", setting(256, 256, 64), 2.0, 1, 0.99, 0),
        ("no_step", setting(256, 256, 64), 2.0, 0, 0.99, 0),
    ]:
        exact = stft(SOUNDS, s).abs().pow(power)
        magnitudes = exact.float()
        out = griffin_lim(magnitudes, s, power, steps, momentum, length)
        exact_out = griffin_lim(magnitudes.double(), s, power, steps, momentum, length)
        noise = float((out.double() - exact_out).abs().max() / exact_out.abs().max())
        cases.append({"name": name, **s, "power": power, "steps": steps, "momentum": momentum, "length": length,
                      "frames": magnitudes.shape[2], "samples": out.shape[1], "float32_noise": noise,
                      "magnitudes": values(engine_order(magnitudes)), "out": values(out)})
    return cases


# A least-squares spectrogram is no sound's: the steps move its phases far and
# grow float32's rounding (1 % after 32), so the chain is compared after 8.
CHAIN_STEPS = 8


def mel_to_audio_cases() -> list[dict[str, Any]]:
    cases = []
    s = {**described("full_rank_256_24"), "hop_length": 64}
    mel = torch.matmul(filters_of("full_rank_256_24").T, stft(SOUNDS.float(), s).abs().pow(2))
    for name, scale in [("ln", "log"), ("dB", "decibel")]:
        if scale == "log":
            features = torch.log(torch.clamp(mel, min=1e-10))
            linear = torch.exp(features)
        else:
            features = AT.AmplitudeToDB("power", top_db=None)(mel)
            linear = AF.DB_to_amplitude(features, 1.0, 1.0)
        spectrogram = inverse_mel("full_rank_256_24", linear)
        out = griffin_lim(spectrogram, s, 2.0, CHAIN_STEPS, 0.99, SAMPLES)
        exact = griffin_lim(spectrogram.double(), s, 2.0, CHAIN_STEPS, 0.99, SAMPLES)
        cases.append({"name": name, **s, "power": 2.0, "scale": scale, "steps": CHAIN_STEPS, "momentum": 0.99,
                      "length": SAMPLES, "frames": mel.shape[2],
                      "float32_noise": float((out.double() - exact).abs().max() / exact.abs().max()),
                      "linear": values(engine_order(linear)), "features": values(engine_order(features)),
                      "out": values(out)})
    return cases


def payload() -> dict[str, Any]:
    inverse, refine = mel_cases()
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_audio_synthesis_fixtures.py",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "torchaudio": torchaudio.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "sample_rate": RATE,
        "clips": SOUNDS.shape[0],
        "samples": SAMPLES,
        "sounds": values(SOUNDS.float()),
        "istft": istft_cases(),
        "inverse_mel": inverse,
        "refine": refine,
        "griffinlim": griffinlim_cases(),
        "mel_to_audio": mel_to_audio_cases(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    # torch warns that one istft length is past the frames, and torchaudio that
    # some bands are all zero: both are cases here.
    warnings.filterwarnings("ignore", category=UserWarning)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    args.output.write_text(json.dumps(payload(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.output.name}")


if __name__ == "__main__":
    main()
