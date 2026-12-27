#!/usr/bin/env python3
"""The PyTorch code of two encoders that learn matching pairs against the
Engine's fixtures.

The Engine's PyTorch export writes two classes for such a graph: PairedEmbeddings
and MatchingPairsLoss (core/code_export.cpp). This runs their text, taken from the
source file, on every case of fixtures/matching_pairs_pytorch.json, which the
Engine's own layer and loss are tested on
(tests/oracle/test_oracle_matching_pairs.cpp), in the Softmax and the Sigmoid
form: rows of the same item, one row, only one item, rows of zeros and shorter
than the length floor, and scores of 100 and -100. The same output, loss and
gradients say that the exported script trains the Engine's model; how the example
loop steps it is tested by the training oracle (tests/oracle/test_oracle_train.cpp).

    <venv>/Scripts/python verify_matching_pairs_code_export.py
Exit code 0 when every case agrees.
"""

from __future__ import annotations

import json
import math
import re
import sys
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from generate_matching_pairs_fixtures import FORMS, OUTPUT
from verify_speaker_code_export import SOURCE, Check, tensor


def exported(name: str) -> Any:
    """The class the export writes, a raw string of its own in the source."""
    text = re.search(rf'R"\((class {name}\(.*?)\n\)";', SOURCE.read_text(encoding="utf-8"), re.DOTALL).group(1)
    scope: dict[str, Any] = {"torch": torch, "nn": nn, "F": F, "math": math}
    exec(compile(text, f"{SOURCE.name} ({name})", "exec"), scope)
    return scope[name]


def run(check: Check, form: str, layer_type: Any, loss_type: Any, case: dict[str, Any]) -> None:
    name = f"{form} {case['name']}"
    rows, leaves = case["rows"], case["leaves"]
    a, b = (tensor(leaves[side], (rows, case["numbers"])).requires_grad_() for side in ("a", "b"))
    layer = layer_type(1.0, *([0.0] if form == "sigmoid" else []))
    learned = dict(layer.named_parameters())
    check.true(f"{name}: learns {', '.join(learned)}", sorted(learned) == sorted(set(leaves) - {"a", "b"}))
    with torch.no_grad():
        for key, parameter in learned.items():
            parameter.copy_(tensor(leaves[key], (1,)))
    output = layer(a, b)
    output.retain_grad()
    # As a text: an item's characters, padded with 0.
    loss = loss_type(form)(output, torch.tensor([[1 + item, 1, 0] for item in case["items"]]))
    loss.backward()

    def near(what: str, actual: torch.Tensor, expected: list[float]) -> None:
        parts = rows if case["by_row"] and what in ("a", "b", "output", "pairs") else 1
        size = len(expected) // parts
        for part, mine in enumerate(actual.detach().reshape(parts, -1)):
            check.near(f"{name}: {what}" + (f", row {part}" if parts > 1 else ""), mine,
                       expected[part * size:(part + 1) * size], case["noise"].get(what, 0.0))

    near("output", output, case["output"])
    near("loss", loss, case["loss"])
    for what, gradient in {"a": a.grad, "b": b.grad, "pairs": output.grad,
                           **{key: p.grad for key, p in learned.items()}}.items():
        near(what, gradient, case["gradient"][what])


def main() -> int:
    torch.set_num_threads(2)
    data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    check = Check()
    layer, loss = exported("PairedEmbeddings"), exported("MatchingPairsLoss")
    for form in FORMS:
        for case in data[form]["cases"]:
            run(check, form, layer, loss, case)
    for start in (1 / 0.07, 100.0):
        with torch.no_grad():
            check.true(f"a start scale of {start:.6g} is the scale of the first scores",
                       abs(float(layer(start).log_scale.exp()) - start) < 1e-5 * start)
    print("PASS" if check.failures == 0 else f"FAIL ({check.failures})")
    return 0 if check.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
