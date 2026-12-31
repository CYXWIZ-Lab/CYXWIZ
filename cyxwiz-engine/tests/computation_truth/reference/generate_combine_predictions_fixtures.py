"""Truth for the Combine Predictions node (test_combine_predictions): pandas ranks and weighted means on a
table with ties, missing values and groups, so the node's blend can be checked row by row.

Table: 200 rows, numpy default_rng(2744).
  p1  21 levels between 0 and 1 (many ties)
  p2  a normal draw kept to two decimals (some ties)
  t3  a predicted time, whole numbers 1 .. 51 (lower means sooner; the node reads them as integers)
  g   a, b, c in shares of about 0.55, 0.30, 0.15
No value in p1 on rows i % 17 == 3, in p2 on i % 23 == 5, in t3 on i % 29 == 7; no group on i % 31 == 11.

Reference, per case: a lower-means-sooner column is negated; with rank average each column becomes
Series.rank(pct=True) (pandas' defaults: ties share the average rank, a missing value takes no rank and
is not counted), taken inside each group with groupby(g) when the case has a group column (a row
without a group takes no rank); the weights are scaled to sum to 1 and the blend is the weighted sum
in column order. A row with a missing term has no blend. With mean the columns are blended as they are
and the group column is not read.

Cases: rank average inside g with weights 3, 2, 1; one ranking of every row with equal weights; the mean
with weights 3, 2, 1; rank average of two columns inside g with none turned round.

Run (pandas as pinned in requirements.txt; numpy comes with it):
  python generate_combine_predictions_fixtures.py
then record it: python scripts/checks/check_oracle_fixtures.py <repo root> --update combine_predictions_pandas.json
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "combine_predictions_pandas.json"
ROWS = 200


def table():
    rng = np.random.default_rng(2744)
    p1 = [round(float(v), 2) for v in np.round(rng.random(ROWS) * 20.0) / 20.0]
    p2 = [round(float(v), 2) for v in rng.normal(size=ROWS)]
    t3 = [float(v) for v in rng.integers(1, 52, size=ROWS)]
    draw = rng.random(ROWS)
    group = ["a" if v < 0.55 else "b" if v < 0.85 else "c" for v in draw]
    for i in range(ROWS):
        if i % 17 == 3:
            p1[i] = None
        if i % 23 == 5:
            p2[i] = None
        if i % 29 == 7:
            t3[i] = None
        if i % 31 == 11:
            group[i] = None
    return {"p1": p1, "p2": p2, "t3": t3, "g": group}


def blend(frame, columns, lower, weights, method, group_col):
    weights = weights or [1.0] * len(columns)
    total = float(sum(weights))
    combined = None
    for name, weight in zip(columns, weights):
        values = -frame[name] if name in lower else frame[name]
        if method == "rank_average":
            values = values.groupby(frame[group_col]).rank(pct=True) if group_col else values.rank(pct=True)
        term = (float(weight) / total) * values
        combined = term if combined is None else combined + term
    return [None if math.isnan(v) else float(v) for v in combined.tolist()]


def main():
    rows = table()
    frame = pd.DataFrame({"p1": pd.Series(rows["p1"], dtype="float64"),
                          "p2": pd.Series(rows["p2"], dtype="float64"),
                          "t3": pd.Series(rows["t3"], dtype="float64"),
                          "g": pd.Series(rows["g"], dtype="object")})
    cases = []
    for label, columns, lower, weights, method, group_col in [
            ("groups_lower_weighted", ["p1", "p2", "t3"], ["t3"], [3, 2, 1], "rank_average", "g"),
            ("one_ranking_equal_weights", ["p1", "p2", "t3"], ["t3"], [], "rank_average", ""),
            ("mean_weighted", ["p1", "p2", "t3"], ["t3"], [3, 2, 1], "mean", ""),
            ("groups_two_columns", ["p1", "p2"], [], [], "rank_average", "g")]:
        cases.append({"label": label, "columns": columns, "lower_is_sooner": lower, "weights": weights,
                      "method": method, "group_col": group_col,
                      "outputs": blend(frame, columns, lower, weights, method, group_col)})
    fixture = {
        "about": "Combine Predictions against pandas " + pd.__version__ + ": rank(pct=True), inside groups "
                 "with groupby, and weighted means; null = no value. Written by "
                 "reference/generate_combine_predictions_fixtures.py.",
        "rows": rows,
        "cases": cases,
    }
    OUT.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8", newline="\n")
    empty = [sum(1 for v in case["outputs"] if v is None) for case in cases]
    print("wrote", OUT, "-", ROWS, "rows,", len(cases), "cases, rows without a blend per case:", empty)


if __name__ == "__main__":
    main()
