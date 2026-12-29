"""Compare generated PyTorch rates to the corresponding Engine scheduler.

Run with --runtime <build>/bin/Release and --dll-dir for dependencies.
The child executable must be a trusted build of test_code_export.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runtime", required=True, type=Path)
parser.add_argument("--dll-dir", action="append", type=Path, default=[])
args = parser.parse_args()
runtime = args.runtime.resolve()
env = os.environ.copy()
env["PATH"] = os.pathsep.join([str(runtime), *(str(p.resolve()) for p in args.dll_dir), env["PATH"]])
exe = "test_code_export.exe" if os.name == "nt" else "test_code_export"
output = subprocess.check_output([runtime / exe, "--dump-optimizer-schedules"], env=env, text=True)
torch.set_num_threads(1)

for name, steps in (("warmup_half", 20), ("cycle_zero", 4), ("cycle_peak", 4)):
    code = output.split(f"BEGIN {name}\n", 1)[1].split(f"\nEND {name}", 1)[0]
    native = json.loads(output.split(f"RATES {name} ", 1)[1].splitlines()[0])
    if len(native) != steps + 1 or code.count("total_updates = 1000  #") != 1:
        raise AssertionError(f"{name}: incomplete schedule fixture")
    scope = {"__name__": "__main__"}
    code = code.replace("total_updates = 1000  #", f"total_updates = {steps}  #")
    exec(compile(code, f"<exported {name}>", "exec"), scope)
    optimizer, scheduler = scope["optimizer"], scope["scheduler"]
    if not isinstance(optimizer, torch.optim.Adamax):
        raise AssertionError(f"{name}: expected Adamax")
    worst = 0.0
    for completed, expected in enumerate(native):
        actual = optimizer.param_groups[0]["lr"]
        if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14):
            raise AssertionError(f"{name} after {completed} steps: torch {actual}, Engine {expected}")
        worst = max(worst, abs(actual - expected))
        if completed < steps:
            optimizer.step()
            scheduler.step()
    print(f"PASS {name}, {steps} updates plus terminal rate, max absolute error {worst:.3g}")
