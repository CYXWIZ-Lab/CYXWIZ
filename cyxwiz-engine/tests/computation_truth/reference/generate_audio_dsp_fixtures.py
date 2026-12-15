#!/usr/bin/env python3
"""torchaudio fixtures for the Engine's audio DSP core (cyxwiz/audio_dsp.h).

torchaudio is the oracle for the audio features: torch.stft and
torchaudio.functional / torchaudio.transforms DSP only (no torchaudio I/O).
Each case stores its settings, the input clips and torchaudio's output in the
Engine's layout: features (bins, frames, clips) column-major, which is the
row-major [clips, frames, bins] order written here (torchaudio gives
[clips, bins, frames]). Clips are float32 and every clip of a case has the
same length.

Cases (fixtures/audio_dsp_torchaudio.json):
  stft             torch.stft: periodic Hann / Hamming / rectangular windows,
                   reflect / constant / replicate padding, center on and off,
                   win_length < n_fft, n_fft 400, 257 (prime: Bluestein on
                   OpenCL) and 375 (odd, ArrayFire's own real FFT)
  melscale_fbanks  torchaudio.functional.melscale_fbanks, htk / slaney scale x
                   none / slaney norm, with the count of all-zero filters
  dct              torchaudio.functional.create_dct(norm "ortho")
  mel_spectrogram  torchaudio.transforms.MelSpectrogram
  amplitude_to_db  torchaudio.transforms.AmplitudeToDB, one clip at a time
                   (the per-clip top_db the Engine computes); "joint_3d" keeps
                   what torchaudio gives a 3-D batch (one top_db over all
                   clips) to show the two differ
  log              torch.log(torch.clamp(mel, min=floor))
  mfcc             torchaudio.transforms.MFCC, one clip at a time, and the DCT
                   of ln(max(mel, 1e-10)) for the Engine's Log scale

Cases (fixtures/audio_resample_torchaudio.json):
  resample         torchaudio.functional.resample (sinc_interp_hann, width 6,
                   rolloff 0.99) 44.1 -> 16, 8 -> 16, 22.05 -> 16 and
                   48 -> 22.05 kHz on a tone, a sweep and noise; the RMS
                   torchaudio leaves of a 10 kHz tone taken from 44.1 to 16 kHz
  long             150 s of 8 kHz noise (a formula the test repeats) taken to
                   16 kHz: every 997th value, the ends, and the values around
                   the places where the Engine splits the clip into blocks

Cases (fixtures/audio_decode_scipy.json):
  WAV files written and read back by scipy.io.wavfile: 8, 16, 24 and 32 bit
  integers and 32 bit floats, 1, 2 and 6 channels: the file's bytes and
  scipy's samples scaled to [-1, 1) and averaged over the channels

Cases (fixtures/audio_augment_torchaudio.json), the training augmentations:
  hash, uniforms   SplitMix64 (CounterHash) and CounterUniform worked out in
                   numpy uint64 (64-bit values as decimal strings)
  counter_normal   CounterNormal: Box-Muller of two exact uniforms in float64
  gain             torchaudio.functional.gain, one gain per clip
  add_noise        torchaudio.functional.add_noise(waveform, noise, snr,
                   lengths) with CounterNormal's noise; one clip shorter than
                   the batch (zeros after it) and one silent clip
  masks            torchaudio.functional.mask_along_axis_iid with torch.rand
                   replaced by given numbers (frequency and time masks, two
                   masks one after the other, a mask wider than the axis):
                   the numbers, the spans torch takes and its output

Cases (fixtures/audio_deltas_torchaudio.json), delta features:
  deltas           torchaudio.functional.compute_deltas (replicate padding)
                   and the delta-delta (compute_deltas twice) along the frames:
                   win_length 3, 4 (torchaudio's window 3), 5 and 9 on the MFCC
                   of the two clips and on random values; one frame; three
                   frames under a window of nine
  lengths          a batch of clips of 50, 37, 3 and 1 own frames out of 50:
                   each clip's deltas computed by torchaudio on its own frames
                   alone, zeros after them; the batch holds large values after
                   each clip's frames, which must never be read

Run it with the oracle venv (Python 3.12, torch
2.10.0+cpu, torchaudio 2.10.0+cpu, numpy, scipy; see the computation_truth
README), then record the fixtures:

    <venv>/Scripts/python generate_audio_dsp_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update audio_dsp_torchaudio.json audio_resample_torchaudio.json audio_decode_scipy.json audio_augment_torchaudio.json audio_deltas_torchaudio.json
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
import torchaudio.transforms as AT
from scipy.io import wavfile

SCHEMA_VERSION = 1
FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
DSP_OUTPUT = FIXTURES / "audio_dsp_torchaudio.json"
RESAMPLE_OUTPUT = FIXTURES / "audio_resample_torchaudio.json"
DECODE_OUTPUT = FIXTURES / "audio_decode_scipy.json"
AUGMENT_OUTPUT = FIXTURES / "audio_augment_torchaudio.json"
DELTAS_OUTPUT = FIXTURES / "audio_deltas_torchaudio.json"
RATE = 16000


def values(t: torch.Tensor) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in t.detach().reshape(-1).double().tolist()]


def engine_order(features: torch.Tensor) -> torch.Tensor:
    """torchaudio [clips, bins, frames] -> the Engine's [clips, frames, bins]."""
    return features.transpose(-1, -2).contiguous()


def clip_set() -> dict[str, torch.Tensor]:
    """Two 0.1 s clips at 16 kHz, float32. The second is quieter, so a top_db
    over both clips differs from each clip's own."""
    g = torch.Generator().manual_seed(251)
    t = torch.arange(1600, dtype=torch.float64) / RATE
    noise = torch.randn(1600, generator=g, dtype=torch.float64)
    tone = 0.3 * noise + 0.5 * torch.sin(2 * math.pi * 440 * t) + 0.2 * torch.sin(2 * math.pi * 3000 * t)
    # A linear chirp 100 Hz -> 7 kHz over the clip, plus a little noise.
    phase = 2 * math.pi * (100 * t + 0.5 * (6900 / t[-1].item()) * t * t)
    chirp = 0.05 * torch.sin(phase) + 0.001 * torch.randn(1600, generator=g, dtype=torch.float64)
    return {"noise_tone": tone.float(), "quiet_chirp": chirp.float()}


CLIPS = clip_set()
BATCH = torch.stack([CLIPS["noise_tone"], CLIPS["quiet_chirp"]])  # [clips, samples]


def window_fn(name: str, length: int) -> torch.Tensor:
    if name == "hann":
        return torch.hann_window(length, periodic=True)
    if name == "hamming":
        return torch.hamming_window(length, periodic=True)
    if name == "rectangular":
        return torch.ones(length)
    raise ValueError(name)


def stft_cases() -> list[dict[str, Any]]:
    settings = [
        ("hann_reflect_400", dict(n_fft=400, win_length=400, hop_length=160, window="hann", center=True, pad_mode="reflect")),
        ("hann_reflect_win_lt_nfft", dict(n_fft=512, win_length=400, hop_length=160, window="hann", center=True, pad_mode="reflect")),
        ("hamming_constant", dict(n_fft=256, win_length=256, hop_length=64, window="hamming", center=True, pad_mode="constant")),
        ("rectangular_no_center", dict(n_fft=256, win_length=256, hop_length=128, window="rectangular", center=False, pad_mode="reflect")),
        ("hann_reflect_257_prime", dict(n_fft=257, win_length=257, hop_length=100, window="hann", center=True, pad_mode="reflect")),
        ("hann_replicate_375_odd", dict(n_fft=375, win_length=300, hop_length=120, window="hann", center=True, pad_mode="replicate")),
    ]
    cases = []
    for name, s in settings:
        spectrum = torch.stft(BATCH, n_fft=s["n_fft"], hop_length=s["hop_length"], win_length=s["win_length"],
                              window=window_fn(s["window"], s["win_length"]), center=s["center"],
                              pad_mode=s["pad_mode"], normalized=False, onesided=True, return_complex=True)
        ordered = engine_order(spectrum)
        cases.append({"name": name, **s, "bins": spectrum.shape[1], "frames": spectrum.shape[2],
                      "re": values(ordered.real), "im": values(ordered.imag)})
    return cases


def fbank_cases() -> list[dict[str, Any]]:
    settings = [
        ("htk_none_512_128_16k", dict(n_fft=512, n_mels=128, sample_rate=16000, f_min=0.0, f_max=8000.0, mel_scale="htk", norm=None)),
        ("htk_none_400_80_16k", dict(n_fft=400, n_mels=80, sample_rate=16000, f_min=0.0, f_max=8000.0, mel_scale="htk", norm=None)),
        ("htk_slaney_256_40_16k", dict(n_fft=256, n_mels=40, sample_rate=16000, f_min=0.0, f_max=8000.0, mel_scale="htk", norm="slaney")),
        ("slaney_none_256_40_16k", dict(n_fft=256, n_mels=40, sample_rate=16000, f_min=0.0, f_max=8000.0, mel_scale="slaney", norm=None)),
        ("slaney_slaney_1024_64_22k", dict(n_fft=1024, n_mels=64, sample_rate=22050, f_min=20.0, f_max=7600.0, mel_scale="slaney", norm="slaney")),
    ]
    cases = []
    for name, s in settings:
        fb = AF.melscale_fbanks(s["n_fft"] // 2 + 1, s["f_min"], s["f_max"], s["n_mels"], s["sample_rate"],
                                s["norm"], s["mel_scale"])
        empty = int((fb.max(dim=0).values == 0).sum())
        cases.append({"name": name, **s, "norm": s["norm"] or "none", "empty_filters": empty,
                      "fb": values(fb.t())})  # (bins, n_mels) column-major
    return cases


def dct_cases() -> list[dict[str, Any]]:
    cases = []
    for n_mfcc, n_mels in [(13, 40), (40, 128)]:
        dct = AF.create_dct(n_mfcc, n_mels, "ortho")  # (n_mels, n_mfcc)
        cases.append({"name": f"ortho_{n_mfcc}_{n_mels}", "n_mfcc": n_mfcc, "n_mels": n_mels, "dct": values(dct.t())})
    return cases


MEL_SETTINGS = {
    "defaults": dict(sample_rate=RATE),
    "engine_node_512_128": dict(sample_rate=RATE, n_fft=512, hop_length=256, n_mels=128),
    "slaney_magnitude": dict(sample_rate=RATE, n_fft=512, hop_length=128, f_min=50.0, f_max=7000.0, n_mels=64,
                             power=1.0, norm="slaney", mel_scale="slaney"),
}


def mel_of(name: str) -> torch.Tensor:
    return AT.MelSpectrogram(**MEL_SETTINGS[name])(BATCH)  # [clips, n_mels, frames]


def described(settings: dict[str, Any]) -> dict[str, Any]:
    """Every setting the Engine needs, torchaudio's defaults filled in."""
    full = dict(sample_rate=RATE, n_fft=400, win_length=None, hop_length=None, f_min=0.0, f_max=None, n_mels=128,
                power=2.0, norm=None, mel_scale="htk")
    full.update(settings)
    full["win_length"] = full["win_length"] or full["n_fft"]
    full["hop_length"] = full["hop_length"] or full["win_length"] // 2
    full["f_max"] = full["f_max"] or float(full["sample_rate"] // 2)
    full["norm"] = full["norm"] or "none"
    return full


def mel_cases() -> list[dict[str, Any]]:
    return [{"name": name, **described(s), "out": values(engine_order(mel_of(name)))} for name, s in MEL_SETTINGS.items()]


def per_clip(fn, batch: torch.Tensor) -> torch.Tensor:
    return torch.stack([fn(batch[i]) for i in range(batch.shape[0])])


def db_cases() -> list[dict[str, Any]]:
    power_mel = mel_of("defaults")
    magnitude_mel = mel_of("slaney_magnitude")
    to_db80 = AT.AmplitudeToDB("power", top_db=80.0)
    per_clip_db = per_clip(to_db80, power_mel)
    joint = to_db80(power_mel)  # a 3-D batch: one top_db over every clip
    return [
        {"name": "power_top80", "mel": "defaults", "multiplier": 10.0, "top_db": 80.0, "out": values(engine_order(per_clip_db))},
        {"name": "magnitude_no_top", "mel": "slaney_magnitude", "multiplier": 20.0, "top_db": 0.0,
         "out": values(engine_order(per_clip(AT.AmplitudeToDB("magnitude", top_db=None), magnitude_mel)))},
        {"name": "joint_3d", "mel": "defaults", "multiplier": 10.0, "top_db": 80.0,
         "largest_difference_from_per_clip": float((joint - per_clip_db).abs().max()),
         "out": values(engine_order(joint))},
    ]


def log_cases() -> list[dict[str, Any]]:
    mel = mel_of("defaults")
    return [{"name": "ln_floor_1e-10", "mel": "defaults", "floor": 1e-10,
             "out": values(engine_order(torch.log(torch.clamp(mel, min=1e-10))))}]


def mfcc_cases() -> list[dict[str, Any]]:
    small_mel = dict(n_fft=512, hop_length=160, n_mels=40, f_min=20.0, f_max=7600.0)
    cases = []
    for name, n_mfcc, melkwargs in [("defaults", 40, {}), ("small_13_40", 13, small_mel)]:
        transform = AT.MFCC(sample_rate=RATE, n_mfcc=n_mfcc, melkwargs=dict(melkwargs))
        out = per_clip(transform, BATCH)
        cases.append({"name": name, "n_mfcc": n_mfcc, "top_db": 80.0, "scale": "decibel",
                      **described(dict(sample_rate=RATE, **melkwargs)), "out": values(engine_order(out))})
    mel = AT.MelSpectrogram(sample_rate=RATE, **small_mel)(BATCH)
    dct = AF.create_dct(13, 40, "ortho")
    log_mfcc = torch.matmul(torch.log(torch.clamp(mel, min=1e-10)).transpose(-1, -2), dct).transpose(-1, -2)
    cases.append({"name": "log_floor_13_40", "n_mfcc": 13, "floor": 1e-10, "scale": "log",
                  **described(dict(sample_rate=RATE, **small_mel)), "out": values(engine_order(log_mfcc))})
    return cases


def versions() -> dict[str, str]:
    import numpy
    return {"python": sys.version.split()[0], "torch": torch.__version__, "torchaudio": torchaudio.__version__,
            "numpy": numpy.__version__}


def dsp_payload() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_audio_dsp_fixtures.py",
        "versions": versions(),
        "sample_rate": RATE,
        "clips": {name: values(clip) for name, clip in CLIPS.items()},
        "batch": list(CLIPS),
        "cases": {
            "stft": stft_cases(),
            "melscale_fbanks": fbank_cases(),
            "dct": dct_cases(),
            "mel_spectrogram": mel_cases(),
            "amplitude_to_db": db_cases(),
            "log": log_cases(),
            "mfcc": mfcc_cases(),
        },
    }


RESAMPLE_PAIRS = [(44100, 16000), (8000, 16000), (22050, 16000), (48000, 22050)]


def resample_signals(rate: int) -> torch.Tensor:
    """0.05 s at `rate`, float32 [3, samples]: a 1 kHz tone, a linear sweep from
    50 Hz to 95 % of the Nyquist frequency (the top of it must be filtered
    away when going down) and white noise."""
    n = int(round(rate * 0.05))
    t = torch.arange(n, dtype=torch.float64) / rate
    g = torch.Generator().manual_seed(rate)
    tone = 0.7 * torch.sin(2 * math.pi * 1000 * t)
    top = 0.95 * rate / 2
    sweep = 0.6 * torch.sin(2 * math.pi * (50 * t + 0.5 * ((top - 50) / t[-1].item()) * t * t))
    noise = 0.3 * torch.randn(n, generator=g, dtype=torch.float64)
    return torch.stack([tone, sweep, noise]).float()


LONG_SAMPLES = 150 * 8000


def long_noise(samples: int) -> torch.Tensor:
    """16-bit noise from a linear congruential generator, / 32768: the test makes
    the same values, so the fixture stores none of them."""
    out = np.empty(samples, dtype=np.float32)
    state = 251
    for i in range(samples):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = ((state >> 15) - 32768) / 32768.0
    return torch.from_numpy(out)


def long_resample() -> dict[str, Any]:
    """The Engine reads at most 2^24 framed values (15 per input sample here) in
    one product, so this clip takes two blocks; the split must not show."""
    out = AF.resample(long_noise(LONG_SAMPLES), 8000, 16000)
    n = out.shape[0]
    split = 2 * ((1 << 24) // 15)
    picked = sorted({*range(0, n, 997), *range(40), *range(n - 40, n), *range(split - 40, split + 40)})
    return {"orig_rate": 8000, "new_rate": 16000, "samples": LONG_SAMPLES, "out_samples": n, "seed": 251,
            "indices": picked, "out": values(out[picked])}


def resample_payload() -> dict[str, Any]:
    cases = []
    for orig, new in RESAMPLE_PAIRS:
        signals = resample_signals(orig)
        out = AF.resample(signals, orig, new)  # sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99
        cases.append({"name": f"{orig}_to_{new}", "orig_rate": orig, "new_rate": new,
                      "signals": ["tone_1k", "sweep", "noise"], "samples": signals.shape[1],
                      "out_samples": out.shape[1], "input": values(signals), "out": values(out)})
    # 10 kHz at 44.1 kHz is above 16 kHz's Nyquist frequency: resampling must
    # remove it, not fold it to 6 kHz.
    t = torch.arange(44100, dtype=torch.float64) / 44100
    alias = torch.sin(2 * math.pi * 10000 * t).float()
    rms = float(AF.resample(alias, 44100, 16000).pow(2).mean().sqrt())
    return {"schema_version": SCHEMA_VERSION, "generator": "generate_audio_dsp_fixtures.py", "versions": versions(),
            "cases": cases, "long": long_resample(),
            "alias_10k_44100_to_16000": {"input_rms": float(alias.pow(2).mean().sqrt()), "output_rms": rms}}


def decode_payload() -> dict[str, Any]:
    """scipy reads what it wrote; its integers are left as they are in the file
    (24-bit samples in the top three bytes of an int32), so full scale is the
    type's, and 8-bit WAV is unsigned around 128."""
    rng = np.random.default_rng(251)
    cases = []
    for name, dtype, channels, rate in [("pcm8_mono", np.uint8, 1, 8000), ("pcm16_mono", np.int16, 1, 8000),
                                        ("pcm16_stereo", np.int16, 2, 44100), ("pcm24_stereo", None, 2, 22050),
                                        ("pcm32_six", np.int32, 6, 48000), ("float32_stereo", np.float32, 2, 16000)]:
        frames = 300
        wave = rng.uniform(-1.0, 1.0, size=(frames, channels))
        buffer = io.BytesIO()
        if name == "pcm24_stereo":
            # wavfile.write has no 24-bit form: the standard 44-byte header by hand.
            pcm = np.round(wave * (2**23 - 1)).astype("<i4")
            data = pcm.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
            block = 3 * channels
            buffer.write(b"RIFF" + (36 + len(data)).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") +
                         (1).to_bytes(2, "little") + channels.to_bytes(2, "little") + rate.to_bytes(4, "little") +
                         (rate * block).to_bytes(4, "little") + block.to_bytes(2, "little") + (24).to_bytes(2, "little") +
                         b"data" + len(data).to_bytes(4, "little") + data)
        else:
            if dtype is np.float32:
                samples = wave.astype(np.float32)
            elif dtype is np.uint8:
                samples = np.round(wave * 127 + 128).astype(np.uint8)
            else:
                samples = np.round(wave * np.iinfo(dtype).max).astype(dtype)
            wavfile.write(buffer, rate, samples if channels > 1 else samples[:, 0])
        read_rate, read = wavfile.read(io.BytesIO(buffer.getvalue()))
        read = read.reshape(frames, channels)
        if read.dtype == np.uint8:
            scaled = (read.astype(np.float64) - 128) / 128
        elif read.dtype == np.float32:
            scaled = read.astype(np.float64)
        else:
            scaled = read.astype(np.float64) / (np.iinfo(read.dtype).max + 1.0)
        cases.append({"name": name, "rate": int(read_rate), "channels": channels, "frames": frames,
                      "wav_hex": buffer.getvalue().hex(),
                      "mono": [float(f"{v:.9g}") for v in scaled.mean(axis=1).tolist()]})
    return {"schema_version": SCHEMA_VERSION, "generator": "generate_audio_dsp_fixtures.py",
            "versions": {**versions(), "scipy": __import__("scipy").__version__}, "cases": cases}


MASK64 = (1 << 64) - 1


def counter_hash(z: np.ndarray) -> np.ndarray:
    """SplitMix64's finaliser on uint64 (numpy wraps the products)."""
    with np.errstate(over="ignore"):
        z = (z + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def counter_uniform(key: np.ndarray, index: np.ndarray) -> np.ndarray:
    """(2 (h >> 41) + 1) / 2^24, exact in float32."""
    h = counter_hash(key ^ counter_hash(index))
    return ((h >> np.uint64(41)) * np.uint64(2) + np.uint64(1)).astype(np.float64) / 2.0**24


def counter_normal(samples: int, keys: list[int]) -> np.ndarray:
    """[clips, samples] float32: Box-Muller in float64 of the two uniforms."""
    key = np.array(keys, dtype=np.uint64)[:, None]
    twice = (np.arange(samples, dtype=np.uint64) * np.uint64(2))[None, :]
    u = counter_uniform(key, twice)
    v = counter_uniform(key, twice + np.uint64(1))
    return (np.sqrt(-2.0 * np.log(1.0 - u)) * np.cos(2.0 * math.pi * v)).astype(np.float32)


NOISE_KEYS = [0x0123456789ABCDEF, 251, 0xFFFFFFFFFFFFFFFF]


def masked_iid(specgram: torch.Tensor, mask_param: int, axis: int, widths: list[float],
               starts: list[float]) -> torch.Tensor:
    """mask_along_axis_iid with its two torch.rand draws replaced by the given
    numbers (float32, one per clip)."""
    given = [torch.tensor(widths, dtype=torch.float32), torch.tensor(starts, dtype=torch.float32)]
    real_rand = torch.rand

    def rand(*args, **kwargs):  # noqa: ARG001 - the shapes are torchaudio's
        return given.pop(0).clone()

    torch.rand = rand
    try:
        return AF.mask_along_axis_iid(specgram, mask_param, 0.0, axis)
    finally:
        torch.rand = real_rand


def torch_span(width: float, start: float, mask_param: int, size: int) -> tuple[int, int]:
    """The span mask_along_axis_iid masks for these numbers, in float32 as torch."""
    value = torch.tensor([width], dtype=torch.float32) * mask_param
    low = torch.tensor([start], dtype=torch.float32) * (size - value)
    return int(low.long()), int(low.long() + value.long())


def augment_payload() -> dict[str, Any]:
    hash_inputs = [0, 1, 251, 0x9E3779B97F4A7C15, MASK64]
    hashes = counter_hash(np.array(hash_inputs, dtype=np.uint64))
    uniform_key, uniform_indices = 0x0123456789ABCDEF, [0, 1, 2, 3, 1000, 1 << 40]
    uniforms = counter_uniform(np.full(len(uniform_indices), uniform_key, dtype=np.uint64),
                               np.array(uniform_indices, dtype=np.uint64))
    samples = BATCH.shape[1]
    noise = counter_normal(samples, NOISE_KEYS)

    gains = [-6.0, 3.5]
    gained = torch.stack([AF.gain(BATCH[c], gains[c]) for c in range(BATCH.shape[0])])

    # The second clip is 1200 samples in a 1600-sample batch (zeros after it,
    # as a batch pads it); the third is silent.
    waves = torch.stack([BATCH[0], BATCH[1].clone(), torch.zeros(samples)])
    waves[1, 1200:] = 0.0
    snr = torch.tensor([10.0, 0.0, 20.0])
    lengths = torch.tensor([samples, 1200, samples])
    noisy = AF.add_noise(waves, torch.from_numpy(noise), snr, lengths)

    g = torch.Generator().manual_seed(2519)
    spec = torch.randn(2, 40, 50, generator=g, dtype=torch.float32)  # torchaudio's (clips, bins, frames)
    mask_cases = []
    for name, axis, mask_param, draws in [
        ("frequency", 1, 10, [([0.75, 0.31], [0.5, 0.9])]),
        ("time", 2, 20, [([0.42, 0.99], [0.13, 0.66])]),
        ("time_two_masks", 2, 12, [([0.5, 0.25], [0.1, 0.8]), ([0.9, 0.6], [0.7, 0.05])]),
        ("frequency_wider_than_axis", 1, 60, [([0.95, 0.2], [0.4, 0.5])]),
    ]:
        out = spec.clone()
        firsts, ends = [], []
        size = spec.shape[axis]
        for widths, starts in draws:
            out = masked_iid(out, mask_param, axis, widths, starts)
            spans = [torch_span(w, s, mask_param, size) for w, s in zip(widths, starts)]
            firsts.append([f for f, _ in spans])
            ends.append([e for _, e in spans])
        mask_cases.append({"name": name, "engine_axis": 0 if axis == 1 else 1, "mask_param": mask_param, "size": size,
                           "widths": [d[0] for d in draws], "starts": [d[1] for d in draws], "firsts": firsts,
                           "ends": ends, "out": values(engine_order(out))})
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_audio_dsp_fixtures.py",
        "versions": versions(),
        "hash": [[str(z), str(int(h))] for z, h in zip(hash_inputs, hashes)],
        "uniforms": {"key": str(uniform_key), "indices": [str(i) for i in uniform_indices],
                     "values": [float(u) for u in uniforms]},
        "clips": {name: values(clip) for name, clip in CLIPS.items()},
        "batch": list(CLIPS),
        "counter_normal": {"keys": [str(k) for k in NOISE_KEYS], "samples": samples, "values": values(torch.from_numpy(noise))},
        "gain": {"gain_db": gains, "out": values(gained)},
        "add_noise": {"snr_db": snr.tolist(), "lengths": lengths.tolist(), "waveforms": values(waves), "out": values(noisy)},
        "masks": {"bins": spec.shape[1], "frames": spec.shape[2], "clips": spec.shape[0],
                   "features": values(engine_order(spec)), "cases": mask_cases},
    }


def delta_pair(features: torch.Tensor, win_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """compute_deltas and the delta-delta (compute_deltas of the deltas) of
    [clips, bins, frames]."""
    delta = AF.compute_deltas(features, win_length=win_length)
    return delta, AF.compute_deltas(delta, win_length=win_length)


def deltas_payload() -> dict[str, Any]:
    g = torch.Generator().manual_seed(25110)
    small_mel = dict(n_fft=512, hop_length=160, n_mels=40, f_min=20.0, f_max=7600.0)
    inputs = {
        "mfcc_13": per_clip(AT.MFCC(sample_rate=RATE, n_mfcc=13, melkwargs=small_mel), BATCH),  # [2, 13, 11]
        "random_20x50": torch.randn(2, 20, 50, generator=g, dtype=torch.float32) * 10.0,
        "one_frame": torch.randn(1, 6, 1, generator=g, dtype=torch.float32),
        "three_frames": torch.randn(1, 6, 3, generator=g, dtype=torch.float32),
    }
    cases = []
    for name, source, win_length in [
        ("mfcc_win3", "mfcc_13", 3), ("mfcc_win4", "mfcc_13", 4), ("mfcc_win5", "mfcc_13", 5),
        ("mfcc_win9", "mfcc_13", 9), ("random_win5", "random_20x50", 5), ("random_win9", "random_20x50", 9),
        ("one_frame_win5", "one_frame", 5), ("three_frames_win9", "three_frames", 9),
    ]:
        delta, delta2 = delta_pair(inputs[source], win_length)
        cases.append({"name": name, "input": source, "win_length": win_length,
                      "delta": values(engine_order(delta)), "delta_delta": values(engine_order(delta2))})

    # Clips of different lengths in one batch: torchaudio on each clip's own
    # frames alone, zeros after them. The batch's values after a clip's frames
    # are large, so reading one shows.
    lengths = [50, 37, 3, 1]
    bins, frames = 8, 50
    batch = torch.randn(len(lengths), bins, frames, generator=g, dtype=torch.float32)
    for c, own in enumerate(lengths):
        batch[c, :, own:] = 1.0e4 + 1.0e3 * torch.rand(bins, frames - own, generator=g)
    length_cases = []
    for win_length in (5, 9):
        delta = torch.zeros_like(batch)
        delta2 = torch.zeros_like(batch)
        for c, own in enumerate(lengths):
            d, dd = delta_pair(batch[c : c + 1, :, :own], win_length)
            delta[c, :, :own] = d[0]
            delta2[c, :, :own] = dd[0]
        length_cases.append({"name": f"lengths_win{win_length}", "win_length": win_length,
                             "delta": values(engine_order(delta)), "delta_delta": values(engine_order(delta2))})
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_audio_dsp_fixtures.py",
        "versions": versions(),
        "inputs": {name: {"clips": t.shape[0], "bins": t.shape[1], "frames": t.shape[2],
                          "features": values(engine_order(t))} for name, t in inputs.items()},
        "cases": cases,
        "lengths": {"clips": len(lengths), "bins": bins, "frames": frames, "lengths": lengths,
                    "features": values(engine_order(batch)), "cases": length_cases},
    }


def write(path: Path, payload: dict[str, Any]) -> None:
    # One line: it is nearly all numbers (half the size of an indented file).
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dsp-output", type=Path, default=DSP_OUTPUT)
    parser.add_argument("--resample-output", type=Path, default=RESAMPLE_OUTPUT)
    parser.add_argument("--decode-output", type=Path, default=DECODE_OUTPUT)
    parser.add_argument("--augment-output", type=Path, default=AUGMENT_OUTPUT)
    parser.add_argument("--deltas-output", type=Path, default=DELTAS_OUTPUT)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    write(args.dsp_output, dsp_payload())
    write(args.resample_output, resample_payload())
    write(args.decode_output, decode_payload())
    write(args.augment_output, augment_payload())
    write(args.deltas_output, deltas_payload())


if __name__ == "__main__":
    main()
