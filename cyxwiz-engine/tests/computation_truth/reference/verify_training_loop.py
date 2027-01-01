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


def run(args, *, invalid=False, env=None, accum=4, dropout=0.3):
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
    stages = {row["stage"] for row in rows if row.get("count", 0) > 0 and "stage" in row}
    for position in ("02", "05"):
        if f"ModelForward {position} Dropout(p={dropout:.6f})" not in stages:
            raise RuntimeError(f"wrong effective dropout at layer {position}: {stages}")
    updates = 1 + 32 // accum
    measured = {row["stage"]: row for row in rows if "stage" in row}
    if (not all(row["warmup_epochs_excluded"] == 1 for row in measured.values()) or
            measured["UpdateParameters"]["count"] != updates or measured["Forward"]["count"] != 33):
        raise RuntimeError(f"stage timings must cover only the measured epoch: {measured}")
    for number, row in enumerate(epochs, 1):
        if (row["epoch"] != number or row["warmup"] != (number == 1) or
                row["backend"] != backend or row["device"] != index or
                row["train_samples"] != 1053 or row["train_batches"] != 33 or
                row["optimizer_steps"] != updates or row["reduction"] != "mean" or
                row["optimizer"] != "adam" or row["accum"] != accum or
                not math.isclose(row["dropout"], dropout, abs_tol=1e-6) or
                not math.isfinite(row["train_loss"]) or not 0 < row["train_samples_per_second"] < math.inf):
            raise RuntimeError(f"unexpected epoch: {row}")
    print(f"verified {backend} {index}, two epochs of 33 batches and {updates} steps each, dropout {dropout}")


if __name__ == "__main__":
    executable = Path(sys.argv[1]).resolve(strict=True)
    # TestDeviceStartup activates the selected device before main. CLI
    # validation is independent of the GPU, so avoid repeated GPU startups.
    parse_env = dict(os.environ, AF_BACKEND="cpu", CYXWIZ_TEST_ARRAYFIRE_BACKEND="cpu")
    for bad in (["--classes", "0"], ["--rows", "12oops"], ["--rows", "1000000000", "--nnz", "8"],
                ["--epochs", "1", "--warmup", "1"], ["--accum", "0"], ["--accum", "100001"],
                ["--batch"], ["--features", "2147483648"], ["--optimizer", "unknown"],
                ["--dropout", "nan"], ["--dropout", "1.01"], ["--dropout", "0.25bad"],
                ["--dropout", "1e-50"], ["--dropout", "0.999999999"]):
        run(bad, invalid=True, env=parse_env)
    run([], invalid=True, env=dict(os.environ, CYXWIZ_TEST_ARRAYFIRE_BACKEND="invalid"))
    workload = ("--rows 1317 --features 128 --nnz 8 --classes 7 --batch 32 --epochs 2 "
                "--warmup 1 --checkpoint 0 --optimizer adam --reduction mean").split()
    run([*workload, "--accum", "4"])
    run([*workload, "--accum", "1", "--dropout", "0.5"], accum=1, dropout=0.5)
