"""Cross-validation of graphs that fit model steps: every fold's score from other packages.

One synthetic table of 300 rows with given folds (1..5). For each fold the reference fits its own models on the
other four folds and scores the fold's rows:

- time to event: lifelines' CoxPHFitter (log partial hazard), xgboost's survival:cox (tree_method exact, margins),
  a blend of the two by pandas' rank(pct=True) inside each group, weighted; lifelines' concordance_index. The blend
  ranks every row of a group, the fold's training rows too, as the Combine Predictions node does.
- numbers: scikit-learn's GradientBoostingRegressor and the mean of two of them; RMSE, MAE, R-squared.
- classes: scikit-learn's DecisionTreeClassifier; accuracy and macro F1 over all classes.

What makes the comparison fair is asserted: no tied times; no node split that the Engine's boosted trees would not
split (rows <= 2 x min_samples_leaf); and for the C-index no two different risks closer than the packages'
rounding (xgboost keeps its sums in float32), so no pair can change its order by rounding. A blend's scores are
rounded to 12 digits first: rank sums that are equal are ties.

All data is synthetic, drawn from a fixed seed.

    python generate_cross_validation_model_steps_fixtures.py   (torch, lifelines, scikit-learn and xgboost-cpu, requirements.txt)
"""

import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import CoxPHFitter
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeClassifier

from generate_gradient_boosting_time_to_event_fixtures import smallest_split_node
from generate_time_to_event_fixtures import c_index_of, cox_data, floats

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "cross_validation_model_steps.json"
FOLDS = 5
NAMES = ["x1", "x2", "x3", "x4", "x5"]
LEAF = 9  # rows in a leaf of the number models: with it no split of exactly 18 rows comes up (asserted)


def make_table():
    rng = np.random.default_rng(27430)
    x, time, event = cox_data(rng, 300, 5, [1.0, 10.0, 0.1, 2.0, 1.0], [0.8, -0.6, 0.4, 0.0, 0.0], False, 0.8)
    x = x.astype(np.float32).astype(np.float64)
    assert len(np.unique(time)) == len(time)
    z = (x - x.mean(0)) / x.std(0)
    number = 3.0 + 2.0 * z[:, 0] - z[:, 1] * (z[:, 2] > 0) + rng.normal(0.0, 0.5, len(x))
    score = z[:, 0] + 0.5 * z[:, 3] + rng.normal(0.0, 0.4, len(x))
    label = np.digitize(score, [-0.4, 0.6])
    group = np.where(rng.random(len(x)) < 0.4, "a", "b")
    fold = rng.permutation(np.arange(len(x)) % FOLDS) + 1
    return dict(x=x, time=time, event=event, number=number, label=label, group=group, fold=fold)


# Each fold's fits, made once: the blend reads the two that are scored alone.
def once_per_fold(fit):
    kept = {}

    @functools.wraps(fit)
    def wrapped(d, train):
        key = train.tobytes()
        if key not in kept:
            kept[key] = fit(d, train)
        return kept[key]

    return wrapped


@once_per_fold
def cox_risk(d, train):
    frame = pd.DataFrame(d["x"], columns=NAMES).assign(time=d["time"], event=d["event"])
    fit = CoxPHFitter().fit(frame[train], "time", "event", fit_options={"precision": 1e-12, "r_precision": 1e-14})
    return fit.predict_log_partial_hazard(frame[NAMES]).to_numpy(np.float64)


BOOST = dict(rounds=20, depth=2, rate=0.1, l2=1.0, leaf_weight=1.0)


@once_per_fold
def boosted_risk(d, train):
    x = d["x"].astype(np.float32)
    data = xgb.DMatrix(x[train], label=np.where(d["event"][train] > 0, d["time"][train], -d["time"][train]))
    model = xgb.train({"objective": "survival:cox", "tree_method": "exact", "max_depth": BOOST["depth"],
                       "eta": BOOST["rate"], "reg_lambda": BOOST["l2"], "min_child_weight": BOOST["leaf_weight"],
                       "base_score": 1.0, "nthread": 1}, data, BOOST["rounds"])
    assert smallest_split_node(model, x[train]) > 2
    return model.predict(xgb.DMatrix(x), output_margin=True).astype(np.float64)


def blended_risk(d, train):
    frame = pd.DataFrame({"cox": cox_risk(d, train), "trees": boosted_risk(d, train), "group": d["group"]})
    ranks = frame.groupby("group")[["cox", "trees"]].rank(pct=True)
    # Different ranks can add up to the same score: a tie, whatever the last bit of the sum says.
    return ((2.0 * ranks["cox"] + ranks["trees"]) / 3.0).round(12).to_numpy(np.float64)


def boosted_number(d, train, columns, settings):
    model = GradientBoostingRegressor(random_state=0, min_samples_leaf=LEAF, **settings).fit(d["x"][train][:, columns], d["number"][train])
    for tree in model.estimators_[:, 0]:
        split = tree.tree_.children_left >= 0
        assert not split.any() or tree.tree_.n_node_samples[split].min() > 2 * LEAF
    return model.predict(d["x"][:, columns])


def tree_label(d, train):
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0).fit(d["x"][train], d["label"][train])
    others = [DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=s).fit(d["x"][train], d["label"][train])
              for s in range(1, 6)]
    predicted = model.predict(d["x"])
    assert all((o.predict(d["x"]) == predicted).all() for o in others), "two splits tie: the order of the columns would decide"
    return predicted


def case(d, label, steps, answer, score, tolerance):
    folds = []
    for k in range(1, FOLDS + 1):
        held = d["fold"] == k
        folds.append(score(d, answer(d, ~held), held))
    print(f"  {label}: " + ", ".join(f"{list(f.values())[0]:.4f}" for f in folds))
    return {"label": label, "steps": [{"type": t, "parameters": p} for t, p in steps], "folds": folds, "tolerance": tolerance}


def concordance(d, risk, held):
    values = np.unique(risk[held])
    gaps = np.diff(values)
    # Rows that fall in the same leaves have exactly the same risk (a tie in both); any other pair must be clear.
    assert gaps[gaps > 0].min() > 2e-6, f"two risks {gaps[gaps > 0].min():.1e} apart: rounding could order them"
    return {"c_index": float(c_index_of(d["time"][held], d["event"][held], risk[held]))}


def number_scores(d, predicted, held):
    y, p = d["number"][held], predicted[held]
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)), "r2": float(r2_score(y, p))}


def class_scores(d, predicted, held):
    y, p = d["label"][held], predicted[held]
    return {"accuracy": float(accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0))}


def main():
    d = make_table()
    features = ",".join(NAMES)
    survival = {"target_col": "time", "event_column": "event", "feature_cols": features}
    cox = ("CoxModel", {**survival, "prediction_col": "risk_cox"})
    trees = ("GradientBoostingClassifier", {**survival, "objective": "time_to_event", "prediction_col": "risk_trees",
                                            "n_estimators": "20", "max_depth": "2", "learning_rate": "0.1", "l2": "1", "min_child_weight": "1"})
    blend = ("CombinePredictions", {"columns": "risk_cox, risk_trees", "weights": "2, 1", "group_col": "group",
                                    "method": "rank_average", "output_col": "risk_combined"})
    number = {"objective": "numbers", "target_col": "number", "min_samples_leaf": str(LEAF), "max_depth": "2"}
    first = dict(n_estimators=40, learning_rate=0.1, max_depth=2)
    second = dict(n_estimators=20, learning_rate=0.3, max_depth=2)
    numbers_a = ("GradientBoostingClassifier", {**number, "feature_cols": features, "prediction_col": "number_a", "n_estimators": "40", "learning_rate": "0.1"})
    numbers_b = ("GradientBoostingClassifier", {**number, "feature_cols": "x1,x2", "prediction_col": "number_b", "n_estimators": "20", "learning_rate": "0.3"})
    mean = ("CombinePredictions", {"columns": "number_a, number_b", "method": "mean", "output_col": "number_mean"})
    whole, pair = [0, 1, 2, 3, 4], [0, 1]
    cases = [
        case(d, "Cox Model", [cox], cox_risk, concordance, 1e-9),
        case(d, "Gradient Boosting, time to event", [trees], boosted_risk, concordance, 1e-9),
        case(d, "blend of the two, ranked inside each group", [cox, trees, blend], blended_risk, concordance, 1e-9),
        case(d, "Gradient Boosting, numbers", [numbers_a], lambda d, t: boosted_number(d, t, whole, first), number_scores, 1e-9),
        case(d, "mean of two number models", [numbers_a, numbers_b, mean],
             lambda d, t: (boosted_number(d, t, whole, first) + boosted_number(d, t, pair, second)) / 2.0, number_scores, 1e-9),
        case(d, "Decision Tree", [("DecisionTreeClassifier", {"target_col": "label", "feature_cols": features, "max_depth": "3",
                                                              "min_samples_leaf": "10", "prediction_col": "class"})],
             tree_label, class_scores, 1e-6),
    ]
    out = {"features": [floats(row) for row in d["x"]], "feature_names": NAMES, "time": floats(d["time"]),
           "event": [int(v) for v in d["event"]], "number": floats(d["number"]), "label": [int(v) for v in d["label"]],
           "group": list(d["group"]), "fold_of_row": [int(v) for v in d["fold"]], "cases": cases}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
