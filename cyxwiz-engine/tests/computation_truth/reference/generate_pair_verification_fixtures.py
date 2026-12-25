#!/usr/bin/env python3
"""NumPy fixtures for ComputePairVerification
(cyxwiz-engine/src/core/metric_learning_metrics.h): every pair of rows compared,
the equal error rate, its threshold and the least detection cost.

The reference counts, for each distinct score, the pairs that score it or more
among the pairs of one class and among the others, each in its own sorted list,
and takes the two rates from the counts: no cumulative sum over one list of all
pairs, as the Engine makes. The equal error rate is then the crossing of the
straight line between the two neighbouring points, solved for the line's own
parameter; numpy.interp over all points must give the same rate.

The counts of the scores in equal steps come from the steps' edges and a binary
search, where the Engine works out each score's step number.

Scores are worked out in float64, the cosine with torch.nn.functional.normalize's
rule at eps 1e-6, and rounded to float32: equal float32 scores are one point.

Cases (fixtures/pair_verification_numpy.json), each with both scores:
  random     classes that overlap
  ties       rows of +1 and -1, whose scores take five values: the crossing lies
             inside a run of equal scores
  apart      every pair of one class above every other: rate 0, threshold halfway
  reversed   every pair of one class below every other (the cosine): rate 1
  equal      one score for all pairs: rate 0.5
  one_pair   a single pair of one class
  zero_row   a row of zeros among the others
"large" is 4096 rows (8.4 M pairs) made from a small generator the test repeats,
so that only its results are stored.

Run it with the oracle venv (see the computation_truth README), then record the
fixture:

    <venv>/Scripts/python generate_pair_verification_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update pair_verification_numpy.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "pair_verification_numpy.json"
NORM_FLOOR = 1e-6


def pair_scores(rows: np.ndarray, cosine: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The float32 score of every pair i < j, with i and j."""
    x = rows.astype(np.float64)
    if cosine:
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), NORM_FLOOR)
    first, second, scores = [], [], []
    for i in range(len(x) - 1):
        rest = x[i + 1:]
        score = rest @ x[i] if cosine else -np.linalg.norm(rest - x[i], axis=1)
        first.append(np.full(len(rest), i))
        second.append(np.arange(i + 1, len(x)))
        scores.append(score.astype(np.float32))
    return np.concatenate(scores), np.concatenate(first), np.concatenate(second)


def score_steps(scores: np.ndarray, low: float, high: float, steps: int) -> list[int]:
    """How many scores lie in each of `steps` equal steps; the last holds `high` too."""
    if high <= low:
        return [len(scores)] + [0] * (steps - 1)
    edges = low + (high - low) * np.arange(1, steps) / steps
    return np.bincount(np.searchsorted(edges, scores.astype(np.float64), side="right"), minlength=steps).tolist()


def verification(rows: np.ndarray, classes: np.ndarray, cosine: bool, steps: int) -> dict[str, Any]:
    scores, i, j = pair_scores(rows, cosine)
    of_one_class = classes[i] == classes[j]
    same, other = np.sort(scores[of_one_class]), np.sort(scores[~of_one_class])
    points = np.unique(scores)[::-1]  # the distinct scores, the highest first
    accepted_same = len(same) - np.searchsorted(same, points, side="left")
    accepted_other = len(other) - np.searchsorted(other, points, side="left")
    p_fa = np.concatenate([[0.0], accepted_other / len(other)])
    p_miss = np.concatenate([[1.0], 1.0 - accepted_same / len(same)])
    # In whole numbers, so that equal rates compare equal.
    crossed = np.concatenate([[False], accepted_other * len(same) >= (len(same) - accepted_same) * len(other)])
    k = int(np.argmax(crossed))
    # P_fa(j) + a (P_fa(k) - P_fa(j)) = P_miss(j) + a (P_miss(k) - P_miss(j))
    a = (p_miss[k - 1] - p_fa[k - 1]) / ((p_fa[k] - p_fa[k - 1]) - (p_miss[k] - p_miss[k - 1]))
    rate = p_fa[k - 1] + a * (p_fa[k] - p_fa[k - 1])
    assert abs(rate - np.interp(0.0, p_fa - p_miss, p_fa)) < 1e-12
    halfway = np.append((points[:-1].astype(np.float64) + points[1:]) / 2.0, float(points[-1]))
    threshold = halfway[k - 1] if k == 1 else halfway[k - 2] + a * (halfway[k - 1] - halfway[k - 2])
    cost = ((0.01 * p_miss + 0.99 * p_fa) / min(0.01, 0.99)).min()
    low, high = (-1.0, 1.0) if cosine else (float(scores.min()), float(scores.max()))
    return {"same_pairs": len(same), "other_pairs": len(other), "equal_error_rate": float(rate),
            "threshold": float(threshold), "min_detection_cost": float(cost), "points": len(points),
            "from": low, "to": high, "same_steps": score_steps(same, low, high, steps),
            "other_steps": score_steps(other, low, high, steps)}


def case(name: str, rows: np.ndarray, classes: list[int]) -> dict[str, Any]:
    rows = np.round(rows, 4).astype(np.float32)
    ids = np.asarray(classes)
    return {"name": name, "rows": rows.shape[0], "features": rows.shape[1],
            "embeddings": [float(f"{v:.9g}") for v in rows.reshape(-1).tolist()], "class_ids": ids.tolist(),
            "cosine": verification(rows, ids, True, 7), "distance": verification(rows, ids, False, 7)}


def cases() -> list[dict[str, Any]]:
    rng = np.random.default_rng(25122)
    classes = [i % 4 for i in range(24)]
    centres = rng.normal(0.0, 1.0, (4, 5))
    signs = rng.choice([-1.0, 1.0], (4, 4))
    flips = np.where(rng.uniform(0.0, 1.0, (20, 4)) < 0.25, -1.0, 1.0)
    alone = rng.normal(0.0, 1.0, (6, 4))
    alone[5] = alone[2] + rng.normal(0.0, 0.9, 4)
    out = [
        case("random", centres[classes] + rng.normal(0.0, 0.5, (24, 5)), classes),
        case("ties", signs[[i % 4 for i in range(20)]] * flips, [i % 4 for i in range(20)]),
        case("apart", np.eye(3)[[0, 0, 1, 1, 2]] * 5.0 + rng.normal(0.0, 0.05, (5, 3)), [7, 7, -3, -3, 9]),
        case("reversed", np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]), [0, 0, 1, 1]),
        case("equal", np.full((4, 4), 0.5), [0, 0, 1, 1]),
        case("one_pair", alone, [0, 1, 2, 3, 4, 2]),
        case("zero_row", np.concatenate([rng.normal(0.0, 1.0, (7, 4)), np.zeros((1, 4))]), [0, 1, 0, 1, 0, 1, 0, 1]),
    ]
    by_name = {c["name"]: c for c in out}
    assert by_name["ties"]["cosine"]["points"] <= 5
    assert by_name["apart"]["cosine"]["equal_error_rate"] == by_name["apart"]["distance"]["equal_error_rate"] == 0.0
    assert by_name["reversed"]["cosine"]["equal_error_rate"] == 1.0
    assert all(0.0 < by_name["one_pair"][score]["equal_error_rate"] < 0.5 for score in ["cosine", "distance"])
    assert by_name["equal"]["cosine"]["equal_error_rate"] == by_name["equal"]["distance"]["equal_error_rate"] == 0.5
    return out


def drawn(count: int, seed: int) -> np.ndarray:
    """The test's Drawn(count, seed): values in -1 .. 1."""
    out = np.empty(count, np.float32)
    state = (seed * 2654435761 + 1) % 2**32
    for i in range(count):
        state = (state * 1664525 + 1013904223) % 2**32
        out[i] = (state >> 8) / 8388608.0 - 1.0
    return out


def large_case() -> dict[str, Any]:
    rows, features, classes = 4096, 24, 64
    ids = np.arange(rows) % classes
    centres = drawn(classes * features, 5).reshape(classes, features)
    noise = drawn(rows * features, 6).reshape(rows, features)
    embeddings = (centres[ids] + noise).astype(np.float32)
    return {"rows": rows, "features": features, "classes": classes, "centre_seed": 5, "noise_seed": 6,
            "cosine": verification(embeddings, ids, True, 36), "distance": verification(embeddings, ids, False, 36)}


def payload() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_pair_verification_fixtures.py",
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__},
        "cases": cases(),
        "large": large_case(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(json.dumps(payload(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.output.name}")


if __name__ == "__main__":
    main()
