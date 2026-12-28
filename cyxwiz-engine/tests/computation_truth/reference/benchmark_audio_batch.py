"""Measure WAV decoding through synchronized host-visible Mel features.

Use --runtime <build>/bin/Release and --backend cpu or cuda. Add --dll-dir
for each DLL search folder. To compare compatible extension builds, run
once with --save-dir and then again with --compare-dir in a fresh process.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
import wave

import numpy as np


def measure(cx, device, args, folder, rate):
    rng = np.random.default_rng(63)
    paths = []
    for i in range(6):
        path = folder / f"speech_{i}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", ""))
            pcm = rng.integers(-12000, 12000, rate * 5 + i * 11, dtype=np.int16)
            wav.writeframes(pcm.astype("<i2").tobytes())
        paths.append(path)

    def run():
        start = time.perf_counter()
        x, lengths = cx.AudioProcessing.load_batch(
            paths, 16000, max_samples=48000, clip_mode="random", training=True,
            draw_round=98143, row_ids=list(range(6)), feature="mel", scale="log",
            n_mels=64, n_fft=512, hop_length=160)
        values = x.to_numpy()  # Wait for the device, including the output transfer.
        elapsed = (time.perf_counter() - start) * 1000
        assert lengths == [301] * 6 and values.shape == (6, 301, 64) and np.isfinite(values).all()
        return elapsed, values

    first, expected = run()
    for _ in range(2):
        run()
    times = []
    for _ in range(args.repetitions):
        elapsed, actual = run()
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        times.append(elapsed)
    assert device.is_active()
    median = statistics.median(times)
    result = dict(rate=rate, first_ms=first, median_ms=median, clips_per_second=6000/median,
                  samples_ms=times, memory_after_batch=cx.system.device_memory_held())
    name = f"mel-{args.backend}-{rate}.npy"
    if args.save_dir:
        args.save_dir.mkdir(exist_ok=True, parents=True)
        np.save(args.save_dir / name, expected)
    elif args.compare_dir:
        original = np.load(args.compare_dir / name, allow_pickle=False)
        np.testing.assert_allclose(original, expected, atol=2e-4, rtol=3e-5)
        result["max_reference_error"] = float(np.max(np.abs(expected-original)))
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--module-dir", type=Path, help="Optional directory of a compatible PyCyxWiz extension")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dll-dir", action="append", type=Path, default=[])
    parser.add_argument("--repetitions", type=int, default=9)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--save-dir", type=Path)
    output.add_argument("--compare-dir", type=Path)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("Use at least one timed batch")
    dirs = [str(p.resolve()) for p in (args.runtime, *args.dll_dir)]
    os.environ["PATH"] = os.pathsep.join([*dirs, os.environ["PATH"]])
    os.environ["AF_BACKEND"] = args.backend
    if os.name == "nt":
        handles = [os.add_dll_directory(p) for p in dirs]
    sys.path.insert(0, str((args.module_dir or args.runtime).resolve()))
    import pycyxwiz as cx

    if not cx.initialize():
        raise RuntimeError("Could not initialize PyCyxWiz")
    device = cx.Device(getattr(cx.DeviceType, args.backend.upper()), 0)
    result = device.activate_exact(True)
    if not (result.success and result.execution_validated and device.is_active()):
        raise RuntimeError(result.message)
    print("Validated device", device.get_type(), device.get_info().name, cx.__file__)
    with tempfile.TemporaryDirectory() as folder:
        for rate in (44100, 16000):
            measure(cx, device, args, Path(folder), rate)
    print("PASS")


if __name__ == "__main__":
    main()
