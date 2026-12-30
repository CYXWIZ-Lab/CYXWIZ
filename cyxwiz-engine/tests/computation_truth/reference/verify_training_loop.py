"""Check the training-loop benchmark's device, step accounting and invalid inputs.

Pass the path to cyxwiz-bench-training-loop. The executable honors the same
CYXWIZ_TEST_ARRAYFIRE_BACKEND and device index as the training oracle.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "cyxwiz-backend/python/tests"))
from pycyxwiz_test_env import _device_index, test_device_switch  # noqa: E402


def run(args, *, invalid=False, env=None):
    result = subprocess.run([str(executable), *args], env=env, capture_output=True,
                            text=True, errors="replace", timeout=600,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    epochs = [row for row in rows if "epoch" in row]
    if invalid:
        expected = "training benchmark:" if args else "CYXWIZ_TEST_ARRAYFIRE_BACKEND"
        if result.returncode != 1 or epochs or expected not in result.stderr:
            raise RuntimeError(f"expected a diagnostic and no timings for {args}: {result}")
        return
    if result.returncode or len(epochs) != 2:
        raise RuntimeError(f"benchmark failed or incomplete: {result}")
    backend = test_device_switch()
    if backend == "default":
        backend = "cpu"
    index = _device_index(backend)
    if f"every run (1) on arrayfire_{backend} {index}, strict" not in result.stdout:
        raise RuntimeError(f"training route not verified: {result.stdout}")
    for number, row in enumerate(epochs, 1):
        if (row["epoch"] != number or row["warmup"] != (number == 1) or
                row["backend"] != backend or row["device"] != index or
                row["train_samples"] != 1053 or row["train_batches"] != 33 or
                row["optimizer_steps"] != 9 or row["reduction"] != "mean" or
                row["optimizer"] != "adam" or row["accum"] != 4 or
                not math.isfinite(row["train_loss"]) or not 0 < row["train_samples_per_second"] < math.inf):
            raise RuntimeError(f"unexpected epoch: {row}")
    print(f"verified {backend} {index}, two epochs of 33 batches and nine steps each")


if __name__ == "__main__":
    executable = Path(sys.argv[1]).resolve(strict=True)
    # TestDeviceStartup activates the selected device before main. CLI
    # validation is independent of the GPU, so avoid nine GPU startups.
    parse_env = dict(os.environ, AF_BACKEND="cpu", CYXWIZ_TEST_ARRAYFIRE_BACKEND="cpu")
    for bad in (["--classes", "0"], ["--rows", "12oops"], ["--rows", "1000000000", "--nnz", "8"],
                ["--epochs", "1", "--warmup", "1"], ["--accum", "0"], ["--accum", "100001"],
                ["--batch"], ["--features", "2147483648"], ["--optimizer", "unknown"]):
        run(bad, invalid=True, env=parse_env)
    run([], invalid=True, env=dict(os.environ, CYXWIZ_TEST_ARRAYFIRE_BACKEND="invalid"))
    run("--rows 1317 --features 128 --nnz 8 --classes 7 --batch 32 --epochs 2 "
        "--warmup 1 --checkpoint 0 --optimizer adam --accum 4 --reduction mean".split())
