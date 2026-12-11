#!/usr/bin/env python3
"""Generate the PyTorch fixture for class_weight=balanced on Cross Entropy.

The 5:1 fixture: six Train items, five of class 0 and one of class 1, two
class outputs. The balanced weights are n / (K x n_c) (scikit-learn's
"balanced", which the Engine's Cross Entropy node computes from the Train
part): 6 / (2 x 5) = 0.6 and 6 / (2 x 1) = 3. The reference loss is
torch.nn.CrossEntropyLoss(weight=w) with class-index (int64) targets and the
mean reduction: sum_i w[y_i] * l_i / sum_i w[y_i].

The logits are one row per class (every item of class c has the logits
logits_by_class[c]), so the loss does not depend on the order a batcher
serves the items in. The unweighted loss is written too: a loss built
without the weights must not match. So is the loss for one-hot float
targets (PyTorch's probability-target form, the mean over the rows:
sum_i w[y_i] * l_i / N), the form a graph with a One-Hot node trains on.

    py -3.12 generate_class_weight_fixtures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

SCHEMA_VERSION = 1
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "class_weight_balanced_pytorch.json"
TRAIN_LABELS = [0, 0, 0, 0, 0, 1]
CLASSES = 2
LOGITS_BY_CLASS = [[0.75, -0.5], [0.25, 1.25]]


def balanced_weights(labels: list[int], classes: int) -> list[float]:
    counts = [labels.count(c) for c in range(classes)]
    return [len(labels) / (classes * n) for n in counts]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output = parser.parse_args().output

    weights = balanced_weights(TRAIN_LABELS, CLASSES)
    targets = torch.tensor(TRAIN_LABELS, dtype=torch.int64)
    logits = torch.tensor([LOGITS_BY_CLASS[c] for c in TRAIN_LABELS], dtype=torch.float32)
    weighted = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))(logits, targets)
    unweighted = torch.nn.CrossEntropyLoss()(logits, targets)
    one_hot = torch.nn.functional.one_hot(targets, CLASSES).to(torch.float32)
    weighted_one_hot = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))(logits, one_hot)

    fixture = {
        "schema_version": SCHEMA_VERSION,
        "generator": "cyxwiz-engine/tests/computation_truth/reference/generate_class_weight_fixtures.py",
        "torch_version": torch.__version__,
        "reference": "torch.nn.CrossEntropyLoss(weight=w), mean reduction: int64 class-index targets "
                     "(loss) and one-hot float targets (loss_one_hot_targets)",
        "cases": {
            "five_to_one": {
                "train_labels": TRAIN_LABELS,
                "classes": CLASSES,
                "class_weights": weights,
                "logits_by_class": LOGITS_BY_CLASS,
                "loss": float(weighted.item()),
                "unweighted_loss": float(unweighted.item()),
                "loss_one_hot_targets": float(weighted_one_hot.item()),
                "tolerance": 1e-6,
            }
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
