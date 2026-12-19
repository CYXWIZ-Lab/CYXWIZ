#!/usr/bin/env python3
"""Normalize from the training rows on a table, against PyTorch.

Per: Each column standardises every feature column by its own mean and
standard deviation, measured on the Train rows only (population std,
correction 0, as scikit-learn's StandardScaler and the Engine measure), and
scales the Validation and Test rows with the same values. A constant column
(scikit-learn's _is_constant_feature rule: var <= n * eps * var + (n * mean *
eps)^2) is divided by 1, so it becomes 0. Written in torch the plain way, in
float64:

    mean_c = mean over the Train rows of x[:, c]
    scale_c = sqrt(mean over the Train rows of (x[:, c] - mean_c)^2), or 1
    scaled[r, c] = (x[r, c] - mean_c) / scale_c        (every row)

Per: One value pools every Train value into one mean and std; the ratio of
the widest column std to the narrowest (constant columns left out) is what the
run start compares with its 100 times threshold for the note.

The table (60 rows, synthetic, a fixed seed) has columns in different units:
a 0/1 flag, a count in the thousands, a small fraction, a constant column and
a score near 50, then a 0/1 label and the split (`__partition__`: rows 0-39
Train, 40-49 Validation, 50-59 Test). Every value is a float32 number (the
Engine reads the features as float32).

    python generate_normalize_columns_fixtures.py   (in an environment with torch)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

SCHEMA_VERSION = 1
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "normalize_columns_pytorch.json"
ROWS = 60
TRAIN, VALIDATION = 40, 10
SPREAD_RATIO_NOTE = 100.0


def float32_values(values: torch.Tensor) -> torch.Tensor:
    return values.to(torch.float32).to(torch.float64)


def constant_columns(mean: torch.Tensor, var: torch.Tensor, n: int) -> torch.Tensor:
    eps = torch.finfo(torch.float64).eps
    return var <= n * eps * var + (n * mean * eps) ** 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output = parser.parse_args().output

    generator = torch.Generator().manual_seed(20261219)
    flag = (torch.rand(ROWS, generator=generator, dtype=torch.float64) < 0.4).to(torch.float64)
    count = torch.round(torch.rand(ROWS, generator=generator, dtype=torch.float64) * 8000.0 + 200.0)
    fraction = float32_values(torch.rand(ROWS, generator=generator, dtype=torch.float64) * 0.01)
    constant = torch.full((ROWS,), 7.0, dtype=torch.float64)
    score = float32_values(torch.randn(ROWS, generator=generator, dtype=torch.float64) * 10.0 + 50.0)
    names = ["flag", "count", "fraction", "constant", "score"]
    x = torch.stack([flag, count, fraction, constant, score], dim=1)
    label = ((count / 1000.0 + 3.0 * flag + (score - 50.0) / 10.0) > 5.5).to(torch.int64)
    partition = [0] * TRAIN + [1] * VALIDATION + [2] * (ROWS - TRAIN - VALIDATION)

    train = x[:TRAIN]
    mean = train.mean(dim=0)
    var = train.var(dim=0, correction=0)
    constant_mask = constant_columns(mean, var, TRAIN)
    scale = torch.where(constant_mask, torch.ones_like(var), var.sqrt())
    scaled = (x - mean) / scale
    if not bool(constant_mask[3]) or bool(constant_mask[:3].any()) or bool(constant_mask[4]):
        sys.exit("the constant column must be the only constant one")

    every = train.reshape(-1)
    one_mean = every.mean()
    one_std = every.var(correction=0).sqrt()
    varying = var.sqrt()[~constant_mask]
    ratio = float(varying.max() / varying.min())

    fixture = {
        "schema_version": SCHEMA_VERSION,
        "generator": "cyxwiz-engine/tests/computation_truth/reference/generate_normalize_columns_fixtures.py",
        "torch_version": torch.__version__,
        "reference": "per-feature standardisation in torch, float64: the Train rows' mean and population std "
                     "(correction 0, as sklearn.preprocessing.StandardScaler), a constant column scaled by 1 "
                     "(scikit-learn's zero-variance rule); One value pools every Train value",
        "table": {
            "features": {name: x[:, i].tolist() for i, name in enumerate(names)},
            "feature_order": names,
            "label": label.tolist(),
            "partition": partition,
        },
        "cases": {
            "each_column": {
                "train_rows": TRAIN,
                "mean": mean.tolist(),
                "scale": scale.tolist(),
                "constant": constant_mask.tolist(),
                "scaled": scaled.tolist(),
                "tolerance": {"statistics_relative": 1e-6, "scaled_absolute": 1e-5, "scaled_relative": 1e-5},
            },
            "one_value": {
                "mean": float(one_mean),
                "std": float(one_std),
                "column_std_ratio": ratio,
                "note_threshold": SPREAD_RATIO_NOTE,
                "note": ratio > SPREAD_RATIO_NOTE,
                "tolerance": {"statistics_relative": 1e-6},
            },
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
