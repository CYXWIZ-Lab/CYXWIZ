"""Measure WAV decoding through synchronized host-visible Mel features.

Use --runtime <build>/bin/Release, --backend BACKEND and --device N. Add --dll-dir
for each DLL search folder. To compare compatible extension builds, run
once with --save-dir and then again with --compare-dir in a fresh process.
Compare --bank-storage device and stream separately from unaugmented runs.
Use --sample-memory for additional untimed runs with a polling thread.
Use --first-rate 16000 to isolate the matched-rate cold start. Compare
--clip-cache with the default reader using identical seeds and saved outputs.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
from arrayfire_test_device import activate_device, add_device_arguments
import tempfile
import time
import wave

import numpy as np


def sample_memory(cx, run):
    """Separate instrumented runs. A sample can miss a short-lived allocation."""
    import threading

    stop = threading.Event()
    samples = []

    def poll():
        while not stop.is_set():
            held = cx.system.device_memory_held()
            if held["known"]:
                samples.append(held["in_use_bytes"])
            time.sleep(0.0005)

    thread = threading.Thread(target=poll)
    thread.start()
    try:
        for _ in range(20):
            run()
    finally:
        stop.set()
        thread.join()
    return dict(count=len(samples), largest_live_bytes=max(samples, default=None))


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

    options = {}
    if args.clip_cache:
        options["clip_cache"] = cx.AudioClipCache()
    bank = {}
    if args.bank_storage:
        # Eight independent two-minute recordings, ~59 MiB as float32.
        # Use the same corpus for both rates and both storage modes.
        sources = []
        data = np.random.default_rng(64)
        for i in range(8):
            path = folder / f"noise_{i}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                pcm = data.integers(-4000, 4000, 120 * 16000, dtype=np.int16)
                wav.writeframes(pcm.astype("<i2").tobytes())
            sources.append(path)
        before = cx.system.device_memory_held()
        start = time.perf_counter()
        options["noise_bank"] = cx.AudioRecordings(sources, 16000, storage=args.bank_storage)
        options["recorded_noise_probability"] = 1.0
        bank = dict(storage=args.bank_storage, setup_ms=(time.perf_counter() - start) * 1000,
                    memory_before_bank=before, memory_after_bank=cx.system.device_memory_held())

    def run():
        start = time.perf_counter()
        x, lengths = cx.AudioProcessing.load_batch(
            paths, 16000, max_samples=48000, clip_mode="random", training=True,
            draw_round=98143, row_ids=list(range(6)), feature="mel", scale="log",
            n_mels=64, n_fft=512, hop_length=160, **options)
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
    result = dict(backend=args.backend, device_id=args.device, rate=rate,
                  first_ms=first, median_ms=median, clips_per_second=6000/median,
                  samples_ms=times, memory_after_batch=cx.system.device_memory_held())
    result.update(bank)
    if args.clip_cache:
        result["clip_bytes"] = options["clip_cache"].bytes_used
    if args.sample_memory:
        result["live_samples"] = sample_memory(cx, run)
    prefix = "noise" if args.bank_storage else "mel"
    suffix = f"-{args.device}" if args.device else ""
    name = f"{prefix}-{args.backend}{suffix}-{rate}.npy"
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
    add_device_arguments(parser)
    parser.add_argument("--dll-dir", action="append", type=Path, default=[])
    parser.add_argument("--first-rate", type=int, choices=(44100, 16000), default=44100)
    parser.add_argument("--repetitions", type=int, default=9)
    parser.add_argument("--bank-storage", choices=("device", "stream"))
    parser.add_argument("--clip-cache", action="store_true")
    parser.add_argument("--sample-memory", action="store_true")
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
    start = time.perf_counter()
    import pycyxwiz as cx
    imported = time.perf_counter()

    init = time.perf_counter()
    if not cx.initialize():
        raise RuntimeError("Could not initialize PyCyxWiz")
    initialized = time.perf_counter()
    device = activate_device(cx, args, verbose=False)
    activated = time.perf_counter()
    print(json.dumps(dict(import_ms=1000*(imported-start), initialize_ms=1000*(initialized-init),
                          activate_ms=1000*(activated-initialized))))
    print("Validated device", device.get_type(), device.get_device_id(), device.get_info().name, cx.__file__)
    with tempfile.TemporaryDirectory() as folder:
        for rate in (args.first_rate, 16000 if args.first_rate == 44100 else 44100):
            measure(cx, device, args, Path(folder), rate)
    print("PASS")


if __name__ == "__main__":
    main()
