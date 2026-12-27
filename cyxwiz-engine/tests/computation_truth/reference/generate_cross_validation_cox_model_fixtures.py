"""Truth for cross-validation of a Cox Model graph (rows -> Cox Model -> Data Split, no loss): lifelines
fits the same classic Cox model on each fold's training rows and scores the rows the fold holds out, on
the same rows and the same given folds the C++ test hands to the Engine
(test_cross_validation_cox_model), so the Engine's fold scores and coefficients can be checked exactly.

Rows: the time-to-event cross-validation fixture's (cross_validation_time_to_event.json, written by
generate_cross_validation_time_to_event_fixtures.py from the example's rule, seed 269): 1,500 rows, id,
x1 x2 x3 (4 decimals), duration, event, group, variant. Read from that file, not made again, so both
cross-validation truths stand on the same table. One more column here, flag: 1 on a fixed quarter of
the rows of fold 2 of repeat 1 (rng 2723), 0 on every other row, so that fold's training rows hold one
value of it and the Engine leaves it out of that fold's fit.
Given folds: repeat 1 is that fixture's fold of each row (event-stratified, rng 272); repeat 3 is a
second set dealt here the same way with rng 274. The C++ test hands each to the Engine as given folds
(one repeat each), so the fits and scores are compared on the same folds; the Engine's own draw of a
repeat's folds is not compared here.
Fit, per fold set, penalizer p in {0.0, 0.1} and fold k: lifelines CoxPHFitter(penalizer=p,
l1_ratio=0) (Efron ties, fit_options precision 1e-12, r_precision 1e-14, max_steps 500) on the rows
not in fold k, features x1 x2 x3 rounded to float32 first (the Cox Model node reads features as
float32), time and event as they are. Score: the held-out rows' concordance_index(T, -partial_hazard,
E) with their float32 features, plain, and stratified by variant (each stratum's C-index, then the
mean of those with a comparable pair).
Left-out column: on repeat 1's folds with features x1 x2 x3 flag, p = 0.1. Fold 2's training rows hold
flag = 0 only: lifelines fits that fold without flag (the Engine's coefficient for it must be 0, the
others and the C-index these); the other folds with it.
Fit on all rows (after a cross-validation, TOFIX272 272.4): the Cox Model fitted once on the pool, every
row but repeat 1's fold 5, p = 0.1, x1 x2 x3; the test rows are that fold, which the C++ test hands to the
Engine as the Data Split's separate Test input. Its coefficients and the test rows' C-index, plain and
inside variant, with the pool's and the test rows' counts (key "all_rows", added after the others so
their values stay as they were).
Sanity figure only (not compared): lifelines' own k_fold_cross_validation(CoxPHFitter(penalizer=0.1),
k=5, scoring_method="concordance_index", seed 272) on x1 x2 x3, which draws unstratified folds of its
own.

Run (lifelines, numpy, pandas; the oracle venv D:/dev/tools/venvs/tte-oracle):
  python generate_cross_validation_cox_model_fixtures.py
"""
import json
import os

import numpy as np
import pandas as pd
import lifelines
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index, k_fold_cross_validation

FOLDS = 5
PENALIZERS = (0.0, 0.1)
STRATA = "variant"
FIT_OPTIONS = {"precision": 1e-12, "r_precision": 1e-14, "max_steps": 500}
FLAG_FOLD = 2  # 1-based: the fold whose training rows hold one value of flag
FLAG_PENALIZER = 0.1
ALL_ROWS_TEST_FOLD = 5  # 1-based: repeat 1's fold that is the test rows of the fit on all rows
ALL_ROWS_PENALIZER = 0.1

here = os.path.dirname(os.path.abspath(__file__))
fixtures = os.path.join(here, "..", "fixtures")
with open(os.path.join(fixtures, "cross_validation_time_to_event.json")) as f:
    source = json.load(f)
columns = source["columns"]
n = len(columns["id"])
duration = np.asarray(columns["duration"], dtype=np.float64)
event = np.asarray(columns["event"], dtype=np.int64)
variant = np.asarray(columns["variant"])
features = {name: np.asarray(columns[name], dtype=np.float64) for name in ("x1", "x2", "x3")}

# Repeat 1: the fixture's folds; repeat 3: dealt the same way (each event class shuffled, then dealt
# round-robin) with the seed + repeat - 1.
fold_sets = {1: np.asarray(source["fold"], dtype=np.int64) - 1}
plan = np.random.default_rng(272 + 2)
dealt = np.zeros(n, dtype=np.int64)
for e in (0, 1):
    members = plan.permutation(np.flatnonzero(event == e))
    dealt[members] = np.arange(len(members)) % FOLDS
fold_sets[3] = dealt

# flag: 1 on a quarter of repeat 1's fold FLAG_FOLD, 0 elsewhere.
flag = np.zeros(n, dtype=np.int64)
inside = np.flatnonzero(fold_sets[1] == FLAG_FOLD - 1)
flag[np.random.default_rng(2723).choice(inside, size=len(inside) // 4, replace=False)] = 1
features["flag"] = flag.astype(np.float64)


def f32(values):
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def c_index(rows, risk, strata):
    if not strata:
        return float(concordance_index(duration[rows], -risk, event[rows])), {}
    per = {}
    for s in sorted(set(variant[rows])):
        within = variant[rows] == s
        try:
            per[s] = float(concordance_index(duration[rows][within], -risk[within], event[rows][within]))
        except ZeroDivisionError:  # no comparable pair: left out of the mean
            continue
    return float(np.mean(list(per.values()))), per


def fit_fold(fold_of_row, k, names, penalizer):
    train = np.flatnonzero(fold_of_row != k)
    held = np.flatnonzero(fold_of_row == k)
    # A column with one value in every training row is left out of the fit (coefficient 0).
    used = [name for name in names if np.ptp(f32(features[name][train])) > 0.0]
    frame = pd.DataFrame({name: f32(features[name][train]) for name in used})
    frame["T"] = duration[train]
    frame["E"] = event[train]
    fitter = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0)
    fitter.fit(frame, "T", "E", fit_options=FIT_OPTIONS)
    held_frame = pd.DataFrame({name: f32(features[name][held]) for name in used})
    partial_hazard = fitter.predict_partial_hazard(held_frame).to_numpy()
    plain, _ = c_index(held, partial_hazard, "")
    strata, per = c_index(held, partial_hazard, STRATA)
    coef = {name: (float(fitter.params_[name]) if name in used else 0.0) for name in names}
    return {"fold": k + 1, "train_rows": int(len(train)), "val_rows": int(len(held)),
            "val_events": int(event[held].sum()), "left_out": [name for name in names if name not in used],
            "coef": coef, "c_index": plain, "c_index_strata": strata, "strata": per}


runs = []
for repeat in (1, 3):
    for penalizer in PENALIZERS:
        runs.append({"repeat": repeat, "penalizer": penalizer, "features": ["x1", "x2", "x3"],
                     "folds": [fit_fold(fold_sets[repeat], k, ["x1", "x2", "x3"], penalizer) for k in range(FOLDS)]})
left_out_run = {"repeat": 1, "penalizer": FLAG_PENALIZER, "features": ["x1", "x2", "x3", "flag"],
                "folds": [fit_fold(fold_sets[1], k, ["x1", "x2", "x3", "flag"], FLAG_PENALIZER) for k in range(FOLDS)]}
assert left_out_run["folds"][FLAG_FOLD - 1]["left_out"] == ["flag"]
assert all(not f["left_out"] for i, f in enumerate(left_out_run["folds"]) if i != FLAG_FOLD - 1)

# Sanity only: lifelines' own k-fold (its own unstratified folds).
frame = pd.DataFrame({name: f32(features[name]) for name in ("x1", "x2", "x3")})
frame["T"] = duration
frame["E"] = event
sanity = k_fold_cross_validation(CoxPHFitter(penalizer=0.1), frame, "T", "E", k=FOLDS,
                                 scoring_method="concordance_index", seed=272)

out = {"schema_version": 1,
       "oracle": {"name": "lifelines CoxPHFitter", "lifelines": lifelines.__version__, "numpy": np.__version__,
                  "pandas": pd.__version__},
       "rows_from": "cross_validation_time_to_event.json",
       "graph": {"time_column": "duration", "event_column": "event", "ties": "efron",
                 "train_ratio": 0.85, "val_ratio": 0.15, "test_ratio": 0.0},
       "strata_column": STRATA,
       "flag": flag.tolist(),
       "fold_sets": {str(repeat): (fold_sets[repeat] + 1).tolist() for repeat in (1, 3)},
       "runs": runs,
       "left_out": left_out_run,
       "lifelines_k_fold": {"k": FOLDS, "penalizer": 0.1, "seed": 272, "scores": [float(s) for s in sanity],
                            "mean": float(np.mean(sanity)), "sd": float(np.std(sanity, ddof=1))}}

# Fit on all rows: one fit on the pool (every row outside the test fold), the test fold scored.
all_rows_fit = fit_fold(fold_sets[1], ALL_ROWS_TEST_FOLD - 1, ["x1", "x2", "x3"], ALL_ROWS_PENALIZER)
assert not all_rows_fit["left_out"]
pool = fold_sets[1] != ALL_ROWS_TEST_FOLD - 1
out["all_rows"] = {"test_fold_of_repeat_1": ALL_ROWS_TEST_FOLD, "penalizer": ALL_ROWS_PENALIZER,
                   "features": ["x1", "x2", "x3"], "pool_rows": all_rows_fit["train_rows"],
                   "pool_events": int(event[pool].sum()), "test_rows": all_rows_fit["val_rows"],
                   "test_events": all_rows_fit["val_events"], "coef": all_rows_fit["coef"],
                   "c_index": all_rows_fit["c_index"], "c_index_strata": all_rows_fit["c_index_strata"],
                   "strata": all_rows_fit["strata"]}
path = os.path.join(fixtures, "cross_validation_cox_model.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1)
print("wrote", os.path.normpath(path))
for run in runs + [left_out_run]:
    for fold in run["folds"]:
        print("repeat %d penalizer %.1f fold %d: %d / %d rows (%d events), C %.6f, strata C %.6f, coef %s%s"
              % (run["repeat"], run["penalizer"], fold["fold"], fold["train_rows"], fold["val_rows"],
                 fold["val_events"], fold["c_index"], fold["c_index_strata"],
                 " ".join("%s %.6f" % (k, v) for k, v in fold["coef"].items()),
                 " (left out: %s)" % ", ".join(fold["left_out"]) if fold["left_out"] else ""))
print("lifelines k_fold_cross_validation (its own folds, sanity only): %.4f +- %.4f" % (out["lifelines_k_fold"]["mean"],
                                                                                         out["lifelines_k_fold"]["sd"]))
a = out["all_rows"]
print("fit on all rows: %d pool rows (%d events), %d test rows (%d events), C %.6f, strata C %.6f, coef %s"
      % (a["pool_rows"], a["pool_events"], a["test_rows"], a["test_events"], a["c_index"], a["c_index_strata"],
         " ".join("%s %.6f" % (k, v) for k, v in a["coef"].items())))
