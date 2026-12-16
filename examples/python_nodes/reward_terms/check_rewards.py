# SPDX-License-Identifier: Apache-2.0
# Part of the CyxWiz plugin SDK examples (see cmake/sdk/NOTICE).
"""Checks the example reward terms against numbers worked out by hand.

    python check_rewards.py <folder holding pycyxwiz> [<folder of its DLLs>]
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
folder = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
dll_folder = sys.argv[2] if len(sys.argv) > 2 else folder
for d in (folder, dll_folder, r"C:\Program Files\ArrayFire\v3\lib"):
    if os.path.isdir(d) and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(d)
os.environ["PATH"] = os.pathsep.join([folder, dll_folder]) + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, folder)
sys.path.insert(0, HERE)

import pycyxwiz as cyx  # noqa: E402
from pycyxwiz import nodes  # noqa: E402

import locomotion_rewards as rewards  # noqa: E402


def tensor(rows):
    made = cyx.Tensor.zeros([len(rows), len(rows[0])])
    for i, row in enumerate(rows):
        for k, number in enumerate(row):
            made.set(i, k, number)
    return made


step = nodes.Step(2, seconds=0.02, action=tensor([[1.0, -1.0], [0.5, 0.0]]),
                  quantities={"torso.position": tensor([[3.0, 0.0, 1.25], [0.0, 0.0, 0.5]]),
                              "torso.velocity": tensor([[1.0, 0.0, 0.0], [0.5, 2.0, 0.0]])})
cases = [
    (rewards.TargetHeight, {"body": "torso.position"}, [1.0, 0.25]),
    (rewards.SpeedMatch, {"velocity": "torso.velocity"}, [1.0, math.exp(-1.0)]),
    (rewards.ActionCost, {}, [1.0, 0.125]),
]
failures = 0
for cls, settings, expected in cases:
    answer = nodes.create(cls, settings).value(step).reshape([2])
    got = [float(answer.at(i)) for i in range(2)]
    ok = all(abs(a - b) < 1e-6 for a, b in zip(got, expected)) and nodes.check_term(cls, action_size=2).passed
    failures += 0 if ok else 1
    print("%-4s %s: %s" % ("ok" if ok else "FAIL", cls.__name__, got))
sys.exit(1 if failures else 0)
