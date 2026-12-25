#!/usr/bin/env python3
"""The PyTorch code of a speaker model's layers against the Engine's fixtures.

The Engine's PyTorch export writes four classes for a graph that tells people
apart: AttentivePool, CosineDense, SqueezeExcitation and AngularMarginLoss
(core/code_export.cpp). This runs their text, taken from the source file, on the
cases of fixtures/speaker_layers_pytorch.json, which the Engine's own layers are
tested on (tests/oracle/test_oracle_speaker_layers.cpp): the same outputs and
the same gradients prove that the exported script trains the Engine's model.

What it checks beside the numbers: each class reads its widths on the first
forward pass and makes the weights the Engine makes, and what lies in the padded
steps (here a large number) is never read.

    <venv>/Scripts/python verify_speaker_code_export.py
Exit code 0 when every case agrees.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve()
SOURCE = HERE.parents[3] / "src" / "core" / "code_export.cpp"
FIXTURE = HERE.parent.parent / "fixtures" / "speaker_layers_pytorch.json"
# float32 against float64 references of a few layers' depth.
TOLERANCE = 2e-5


def exported(name: str) -> Any:
    """The class the export writes, from its first `code +=` line to the last
    one that follows it."""
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    first = next(i for i, line in enumerate(lines) if line.strip().startswith(f'code += "class {name}('))
    text = ""
    for line in lines[first:]:
        line = line.strip()
        if not line.startswith('code += "'):
            break
        text += line[len('code += "'):-2].encode("utf-8").decode("unicode_escape")
    scope: dict[str, Any] = {"torch": torch, "nn": nn, "F": F, "math": math}
    exec(compile(text, f"{SOURCE.name} ({name})", "exec"), scope)
    return scope[name]


def tensor(values: list[float], shape: list[int] | tuple[int, ...]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32).reshape(shape)


class Check:
    def __init__(self) -> None:
        self.failures = 0

    def near(self, what: str, actual: torch.Tensor, expected: list[float], noise: float = 0.0) -> None:
        wanted = torch.tensor(expected, dtype=torch.float64)
        got = actual.detach().double().reshape(-1)
        largest = max(float(wanted.abs().max()), 1e-3)
        off = float((got - wanted).abs().max()) / largest if got.shape == wanted.shape else float("inf")
        good = off <= max(TOLERANCE, 4.0 * noise)
        self.failures += not good
        print(f"  {'ok  ' if good else 'FAIL'} {what}: off by {off:.2g} of its largest value")

    def true(self, what: str, good: bool) -> None:
        self.failures += not good
        print(f"  {'ok  ' if good else 'FAIL'} {what}")


def run(check: Check, name: str, layer: nn.Module, case: dict[str, Any], shape: list[int], lengths: list[int] | None,
        weights: list[str], output_shape: list[int]) -> None:
    x = tensor(case["leaves"]["x"], shape)
    for row, steps in enumerate(lengths or []):
        x[row, steps:] = 1e6  # the padding is never read
    given = () if lengths is None else (torch.tensor(lengths),)
    with torch.no_grad():
        layer(x, *given)  # reads the widths
    made = {key: list(value.shape) for key, value in layer.named_parameters()}
    for key in weights:
        parameter = getattr(layer, key)
        with torch.no_grad():
            parameter.copy_(tensor(case["leaves"][key], parameter.shape))
    check.true(f"{name}: its weights are {made}", sorted(made) == sorted(weights))
    x.requires_grad_()
    out = layer(x, *given)
    check.true(f"{name}: gives {output_shape}", list(out.shape) == output_shape)
    out.backward(tensor(case["upstream"], out.shape))
    noise = case["noise"]
    check.near(f"{name}: output", out, case["output"], noise["output"])
    check.near(f"{name}: gradient of x", x.grad, case["gradient"]["x"], noise["x"])
    for key in weights:
        if key in case["gradient"]:
            check.near(f"{name}: gradient of {key}", getattr(layer, key).grad, case["gradient"][key], noise[key])


def main() -> int:
    warnings.filterwarnings("ignore", message="Lazy modules are a new feature")
    torch.set_num_threads(2)
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    check = Check()

    pool = exported("AttentivePool")
    for case in data["attentive_pool"]:
        shape = [case["batch"], case["steps"], case["channels"]]
        run(check, f"AttentivePool {case['name']}", pool(case["attention"], case["context"]), case, shape,
            case["lengths"], ["attention_weight", "attention_bias", "score_weight", "score_bias"],
            [case["batch"], 2 * case["channels"]])

    cosine = exported("CosineDense")
    for case in data["cosine_dense"]:
        run(check, f"CosineDense {case['name']}", cosine(case["classes"], case["scale"]), case, case["shape"], None,
            ["weight"], case["shape"][:-1] + [case["classes"]])

    squeeze = exported("SqueezeExcitation")
    for case in data["squeeze"]:
        settings = {"activation": "hardswish", "gate": "hardsigmoid", "bias": False} if case["hard"] else {}
        shape = [case["batch"], case["steps"], case["channels"]]
        run(check, f"SqueezeExcitation {case['name']}", squeeze(case["squeeze"], **settings), case, shape,
            case["lengths"], ["reduce_weight", "expand_weight"] + ([] if case["hard"] else ["reduce_bias", "expand_bias"]),
            shape)
    # The export writes a feature map's places as the steps.
    layer = squeeze(reduction=2)
    image = torch.arange(48.0).reshape(1, 4, 3, 4) / 48.0
    gated = layer(image.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(image.shape)
    ratio = gated / image.clamp_min(1e-6)
    check.true("SqueezeExcitation on a feature map: one gate for a channel, from 4 // 2 hidden values",
               list(layer.reduce_weight.shape) == [2, 4] and
               all(float(ratio[0, c].detach().reshape(-1)[1:].std()) < 1e-6 for c in range(4)))

    loss = exported("AngularMarginLoss")
    for case in data["margin"]:
        scores = tensor(case["scores"], case["shape"]).requires_grad_()
        targets = torch.tensor(case["targets"])
        value = loss(case["scale"], case["margin"])(scores.reshape(-1, case["shape"][-1]), targets)
        value.backward()
        wanted = case["mean"]
        check.near(f"AngularMarginLoss {case['name']}: value", value, wanted["output"], wanted["noise"]["output"])
        check.near(f"AngularMarginLoss {case['name']}: gradient", scores.grad, wanted["gradient"]["x"],
                   wanted["noise"]["x"])

    print("PASS" if check.failures == 0 else f"FAIL ({check.failures})")
    return 0 if check.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
