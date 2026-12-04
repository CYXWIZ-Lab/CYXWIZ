#!/usr/bin/env python3
"""Generate the PyTorch fixture for the run's target form (role transform).

Every class-index loss (Cross Entropy, NLL, Focal) trains on int class
indices, whatever data the rows come from (a table, images, audio) and
whether the graph holds a One-Hot node; a continuous loss on images or audio
trains on the CSV's numbers. The references:

- nll_five_to_one: torch.nn.NLLLoss on log_softmax(logits) with int64
  class-index targets (six items, five of class 0 and one of class 1; the
  logits are one row per class, so the loss does not depend on the order a
  batcher serves the items in).
- weighted_ce_five_to_one: torch.nn.CrossEntropyLoss(weight=w) with manual
  weights [1, 4] on the same items: class-index targets divide by the weight
  sum, sum_i w[y_i] * l_i / sum_i w[y_i] (loss); one-hot float targets divide
  by the rows, sum_i w[y_i] * l_i / N (loss_one_hot_targets), the form a
  graph with a One-Hot node once trained on.
- mse_image_ages: torch.nn.MSELoss on an image CSV's numbers (ages 7, 21,
  35) against a fixed prediction per value.

    py -3.12 generate_role_transform_fixtures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

SCHEMA_VERSION = 1
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "role_transform_pytorch.json"
TRAIN_LABELS = [0, 0, 0, 0, 0, 1]
CLASSES = 2
LOGITS_BY_CLASS = [[0.75, -0.5], [0.25, 1.25]]
MANUAL_WEIGHTS = [1.0, 4.0]
AGES = [7.0, 21.0, 35.0]
PREDICTION_BY_AGE = [10.0, 20.0, 30.0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output = parser.parse_args().output

    targets = torch.tensor(TRAIN_LABELS, dtype=torch.int64)
    logits = torch.tensor([LOGITS_BY_CLASS[c] for c in TRAIN_LABELS], dtype=torch.float32)
    log_probabilities = torch.log_softmax(logits, dim=1)
    nll = torch.nn.NLLLoss()(log_probabilities, targets)

    weights = torch.tensor(MANUAL_WEIGHTS, dtype=torch.float32)
    weighted = torch.nn.CrossEntropyLoss(weight=weights)(logits, targets)
    one_hot = torch.nn.functional.one_hot(targets, CLASSES).to(torch.float32)
    weighted_one_hot = torch.nn.CrossEntropyLoss(weight=weights)(logits, one_hot)

    ages = torch.tensor(AGES, dtype=torch.float32).reshape(-1, 1)
    predictions = torch.tensor(PREDICTION_BY_AGE, dtype=torch.float32).reshape(-1, 1)
    mse = torch.nn.MSELoss()(predictions, ages)

    fixture = {
        "schema_version": SCHEMA_VERSION,
        "generator": "cyxwiz-engine/tests/computation_truth/reference/generate_role_transform_fixtures.py",
        "torch_version": torch.__version__,
        "reference": "torch.nn.NLLLoss and torch.nn.CrossEntropyLoss(weight=w) with int64 class-index targets "
                     "(mean reduction); torch.nn.MSELoss on float targets",
        "cases": {
            "nll_five_to_one": {
                "train_labels": TRAIN_LABELS,
                "classes": CLASSES,
                "log_probabilities_by_class": torch.log_softmax(
                    torch.tensor(LOGITS_BY_CLASS, dtype=torch.float32), dim=1).tolist(),
                "loss": float(nll.item()),
                "tolerance": 1e-6,
            },
            "weighted_ce_five_to_one": {
                "train_labels": TRAIN_LABELS,
                "classes": CLASSES,
                "class_weights": MANUAL_WEIGHTS,
                "logits_by_class": LOGITS_BY_CLASS,
                "loss": float(weighted.item()),
                "loss_one_hot_targets": float(weighted_one_hot.item()),
                "tolerance": 1e-6,
            },
            "mse_image_ages": {
                "values": AGES,
                "prediction_by_value": PREDICTION_BY_AGE,
                "loss": float(mse.item()),
                "tolerance": 1e-5,
            },
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
