#!/usr/bin/env python3
"""NumPy fixtures for SearchRows (cyxwiz-engine/src/core/metric_learning_metrics.h):
for each row, every candidate in the order of its score, and where the best of the
row's right answers stands. And for the mean recall of matching pairs, which reads it
(core/pair_recall_collector.h).

The reference scores one row against one candidate at a time in float64, sorts the
candidates (by the score, then by the candidate's number), and walks down the
list to the first candidate of the row's own item. No matrix
product, no maximum of the right answers and no count of the candidates ahead, as
the Engine makes them. A candidate whose score is not a number is taken off the
list before the sort.

What is stored are counts, and the Engine must give the same ones. So no case may
hang on the last digits of a float32: `sure` works every hit out again with each
wrong candidate moved a little up and a little down, and refuses a case where one
changes. The cases with equal scores use halves and quarters, which float32 adds
and multiplies without rounding.

Cases (fixtures/row_search_numpy.json), each by dot product and by distance:
  one_each       the i-th row and the i-th candidate are one item
  repeated       items of several rows; any of them is a right answer
  few            six candidates, fewer than the largest k
  equal          many equal scores between right and wrong candidates
  constant       every row and every candidate the same numbers
  constant_side  only the candidates the same numbers
  no_answer      more candidates than rows, and rows whose item no candidate has
  one            one row, one candidate
  self           the rows search each other, each leaving itself out
  self_constant  the same with equal numbers in every row
  not_a_number   a row and a candidate that hold a NaN
A case whose rows and candidates are the two sides of the same samples has "pairs"
too: the search from the candidates to the rows, by dot product, and "chance", the
share of the rows that find their item among k of the n candidates drawn blindly:
1 - C(n - m, k) / C(n, k) for a row whose item has m of them, counted in whole
numbers.

"large" is 3000 rows against 3000 candidates (9 M scores, several blocks), made
from a small generator the test repeats, so that only its results are stored.

Run it with the oracle venv (see the computation_truth README), then record the
fixture:

    <venv>/Scripts/python generate_row_search_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update row_search_numpy.json
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "row_search_numpy.json"
SEARCHES = ("dot", "distance")


def scores_of(row: np.ndarray, candidates: np.ndarray, search: str) -> np.ndarray:
    """One row's score for each candidate, higher is better."""
    x, y = row.astype(np.float64), candidates.astype(np.float64)
    return (y * x).sum(axis=1) if search == "dot" else -np.sqrt(((y - x) ** 2).sum(axis=1))


def best_rank(scores: np.ndarray, right: np.ndarray, left_out: int | None) -> int:
    """The place of the first right answer in the sorted list, from 1; 0 for none."""
    numbers = np.arange(len(scores))
    listed = numbers[~np.isnan(scores) & (numbers != left_out)]
    listed = listed[np.lexsort((listed, -scores[listed]))]  # by the score, then by the number
    places = np.flatnonzero(right[listed])
    return int(places[0]) + 1 if len(places) else 0


def sure(scores: np.ndarray, right: np.ndarray, left_out: int | None, ks: list[int], margin: float) -> bool:
    """Every hit stays what it is with the wrong candidates a little higher or lower."""
    hits = []
    for step in (-margin, margin):
        rank = best_rank(scores + np.where(right, 0.0, step), right, left_out)
        hits.append([0 < rank <= k for k in ks])
    return hits[0] == hits[1]


def search(rows: np.ndarray, candidates: np.ndarray, row_items: np.ndarray, items: np.ndarray, ks: list[int],
           by: str, self_left_out: bool, exact: bool) -> dict[str, Any]:
    ranks = []
    for i, row in enumerate(rows):
        scores = scores_of(row, candidates, by)
        right = items == row_items[i]
        left_out = i if self_left_out else None
        ranks.append(best_rank(scores, right, left_out))
        if not exact:
            # Ten thousand times what a float32 may be off, for its largest score.
            margin = 1e-3 * float(np.nanmax(np.abs(scores))) if np.isfinite(scores).any() else 0.0
            if len(rows) > 1000:
                margin *= 1e-2
            assert sure(scores, right, left_out, ks, margin), f"row {i}, by {by}: a hit hangs on rounding"
    return {"found": [sum(0 < rank <= k for rank in ranks) for k in ks], "answered": sum(rank > 0 for rank in ranks),
            "reciprocal_rank_sum": sum(1.0 / rank for rank in ranks if rank)}


def chance(items: list[int], k: int) -> float:
    n = len(items)
    missed = sum(Fraction(comb(n - items.count(item), min(k, n)), comb(n, min(k, n))) for item in items)
    return float(1 - missed / n)


def case(name: str, rows: np.ndarray, candidates: np.ndarray, row_items: list[int], items: list[int],
         ks: list[int], self_left_out: bool = False, exact: bool = False, nan_row: int = -1,
         nan_candidate: int = -1) -> dict[str, Any]:
    rows, candidates = (np.round(m, 4).astype(np.float32) for m in (rows, candidates))
    stored = {side: [float(f"{v:.9g}") for v in m.reshape(-1).tolist()]
              for side, m in (("row_values", rows), ("candidate_values", candidates))}
    if nan_row >= 0:
        rows[nan_row, 0] = np.nan
    if nan_candidate >= 0:
        candidates[nan_candidate, 0] = np.nan
    results = {by: search(rows, candidates, np.asarray(row_items), np.asarray(items), ks, by, self_left_out, exact)
               for by in SEARCHES}
    if row_items == items and not self_left_out:
        back = search(candidates, rows, np.asarray(items), np.asarray(row_items), ks, "dot", False, exact)
        results["pairs"] = {"back": back["found"], "chance": [chance(items, k) for k in ks]}
    return {"name": name, "rows": len(rows), "candidates": len(candidates), "features": rows.shape[1], **stored,
            "row_items": row_items, "candidate_items": items, "ks": ks, "leave_out_self": self_left_out,
            "nan_row": nan_row, "nan_candidate": nan_candidate, **results}


def two_sides(rng: np.random.Generator, items: list[int], features: int, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """A row and a candidate for each entry of `items`, both near the item's own point."""
    centres = rng.normal(0.0, 1.0, (max(items) + 1, features))
    return tuple(centres[items] + rng.normal(0.0, noise, (len(items), features)) for _ in range(2))


def cases() -> list[dict[str, Any]]:
    rng = np.random.default_rng(22252)
    ks = [1, 5, 10]
    each = list(range(24))
    repeated = [int(v) for v in rng.integers(0, 9, 26)]
    few = [0, 1, 2, 1, 3, 4]
    halves = rng.integers(-2, 3, (2, 20, 4)) / 2.0
    equal_items = [i % 8 for i in range(20)]
    constant = np.full((16, 5), 0.25)
    own = [i % 5 for i in range(17)] + [9]
    out = [
        case("one_each", *two_sides(rng, each, 5, 0.9), each, each, ks),
        case("repeated", *two_sides(rng, repeated, 6, 1.1), repeated, repeated, ks),
        case("few", *two_sides(rng, few, 4, 1.2), few, few, ks),
        case("equal", halves[0], halves[1], equal_items, equal_items, ks, exact=True),
        case("constant", constant, constant, list(range(16)), list(range(16)), ks, exact=True),
        case("constant_side", rng.integers(-4, 5, (16, 5)) / 4.0, constant, list(range(16)), list(range(16)), ks,
             exact=True),
        case("no_answer", rng.normal(0.0, 1.0, (7, 4)), rng.normal(0.0, 1.0, (15, 4)), [0, 1, 2, 30, 4, 31, 6],
             [i % 8 for i in range(15)], ks),
        case("one", np.array([[0.5, -1.0]]), np.array([[-0.25, 1.0]]), [3], [3], ks),
        case("self", *([two_sides(rng, own, 5, 1.0)[0]] * 2), own, own, ks, self_left_out=True),
        case("self_constant", constant, constant, [i % 6 for i in range(16)], [i % 6 for i in range(16)], ks,
             self_left_out=True, exact=True),
        case("not_a_number", *two_sides(rng, repeated, 6, 0.6), repeated, repeated, ks, nan_row=3, nan_candidate=11),
    ]
    by_name = {c["name"]: c for c in out}
    # What the equal scores must come to: k of 16 rows, luck's share and no more.
    assert all(by_name[name][by]["found"] == [1, 5, 10] for name in ("constant", "constant_side") for by in SEARCHES)
    assert all(by_name["few"][by]["found"][2] == 6 for by in SEARCHES)
    assert all(0 < by_name["repeated"][by]["found"][0] < by_name["repeated"][by]["found"][2] for by in SEARCHES)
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
    rows, features, items, ks = 3000, 16, 2600, [1, 5, 10]
    ids = np.arange(rows) % items
    centres = drawn(items * features, 11).reshape(items, features)
    sides = [(centres[ids] + drawn(rows * features, seed).reshape(rows, features)).astype(np.float32)
             for seed in (12, 13)]
    return {"rows": rows, "features": features, "items": items, "centre_seed": 11, "row_seed": 12,
            "candidate_seed": 13, "ks": ks,
            **{by: search(sides[0], sides[1], ids, ids, ks, by, False, False) for by in SEARCHES}}


def payload() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_row_search_fixtures.py",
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
