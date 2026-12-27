"""Gradient Boosting's time-to-event objective: its gradients against PyTorch, its trees against xgboost.

row_gradients: per-row g and h of the Breslow negative log partial likelihood (the sum over the events, not
the mean) at given margins, by torch autograd in float64: g = d loss / d margin, h = the Hessian's diagonal.
Every row with a tied time is in the risk set of each event at that time. The closed form the Engine uses
(g = w R - event, h = w R - w^2 Q, with w = exp(margin)) is asserted here within 1e-10. Cases: distinct
times, tied times, heavy censoring, every row an event, large margins, zero margins, a single event.

boosted: xgboost's survival:cox with tree_method exact, on tables without tied times: it adds up a tie row by
row, which is not the exact Breslow gradient, so a tie would compare two different losses. Each case gives the
margins minus their mean (a constant moves no Cox gradient, and xgboost adds its base score), the C-index of
the fitted rows and the number of splits. xgboost keeps g, h and the features in float32, so the features here
are exact float32 values and the margins agree to about 2e-6, not to rounding. The Engine does not split a node
of two rows with one row a leaf allowed (rows <= 2 x min_samples_leaf), xgboost would: each case asserts that
no node of two rows was split.

All data is synthetic, drawn from fixed seeds.

    python generate_gradient_boosting_time_to_event_fixtures.py   (torch, lifelines and xgboost-cpu, requirements.txt)
"""

import json
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb

from generate_time_to_event_fixtures import c_index_of, cox_data, floats

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "gradient_boosting_time_to_event.json"


def negative_log_likelihood(margin, time, event):
    at_risk = time.unsqueeze(0) >= time.unsqueeze(1)  # [i, j]: j is at risk at i's time
    masked = torch.where(at_risk, margin.unsqueeze(0), torch.tensor(float("-inf"), dtype=torch.float64))
    return -(event * (margin - torch.logsumexp(masked, dim=1))).sum()


def closed_form(time, event, margin):
    w = np.exp(margin)
    times = np.unique(time[event > 0])
    at_risk = np.array([w[time >= k].sum() for k in times])
    deaths = np.array([event[time == k].sum() for k in times])
    r = np.array([(deaths[times <= t] / at_risk[times <= t]).sum() for t in time])
    q = np.array([(deaths[times <= t] / at_risk[times <= t] ** 2).sum() for t in time])
    return w * r - event, w * r - w * w * q


def gradient_case(label, time, event, margin):
    time, event, margin = (np.asarray(v, dtype=np.float64) for v in (time, event, margin))
    t, e = torch.tensor(time), torch.tensor(event)
    m = torch.tensor(margin, requires_grad=True)
    g = torch.autograd.grad(negative_log_likelihood(m, t, e), m)[0].numpy()
    hessian = torch.autograd.functional.hessian(lambda v: negative_log_likelihood(v, t, e), m.detach())
    h = torch.diagonal(hessian).numpy()
    closed_g, closed_h = closed_form(time, event, margin)
    worst = max(np.abs(closed_g - g).max(), np.abs(closed_h - h).max())
    assert worst < 1e-10, (label, worst)
    print(f"  {label}: {len(time)} rows, {int(event.sum())} events, closed form within {worst:.1e}")
    return {"label": label, "time": floats(time), "event": [int(v) for v in event], "margin": floats(margin),
            "g": floats(g), "h": floats(h), "events": int(event.sum()), "distinct_times": int(len(np.unique(time)))}


def gradient_cases():
    rng = np.random.default_rng(27422)

    def drawn(label, n, ties, censored, spread):
        time = np.round(rng.exponential(10.0, n)) + 1.0 if ties else rng.exponential(10.0, n) + 0.01
        event = (rng.random(n) > censored).astype(float)
        return gradient_case(label, time, event, rng.normal(0.0, spread, n))

    cases = [drawn("distinct times", 40, False, 0.3, 1.0),
             drawn("tied times", 60, True, 0.3, 1.0),
             drawn("heavy censoring, tied times", 50, True, 0.85, 0.7),
             drawn("every row an event, tied times", 30, True, 0.0, 1.0),
             drawn("large margins", 40, False, 0.4, 6.0),
             drawn("zero margins, tied times", 25, True, 0.5, 0.0),
             gradient_case("one event, a tied censored row", [5, 3, 8, 3, 1], [0, 1, 0, 0, 0], [0.2, -0.4, 1.0, 0.0, 0.3])]
    assert all(c["events"] > 0 for c in cases)
    return cases


def smallest_split_node(model, x):
    """Rows of the smallest node the model splits."""
    frame = model.trees_to_dataframe()
    smallest = len(x)
    for _, tree in frame.groupby("Tree"):
        nodes = tree.set_index("ID")
        stack = [(nodes.index[0], np.arange(len(x)))]
        while stack:
            name, rows = stack.pop()
            node = nodes.loc[name]
            if node["Feature"] == "Leaf":
                continue
            smallest = min(smallest, len(rows))
            left = x[rows, int(node["Feature"][1:])] < np.float32(node["Split"])
            stack += [(node["Yes"], rows[left]), (node["No"], rows[~left])]
    return smallest


def boosted_case(label, x, time, event, rounds, depth, learning_rate, l2, min_child_weight):
    x = x.astype(np.float32)
    assert len(np.unique(time)) == len(time), f"{label}: tables without tied times only"
    data = xgb.DMatrix(x, label=np.where(event > 0, time, -time))
    model = xgb.train({"objective": "survival:cox", "tree_method": "exact", "max_depth": depth, "eta": learning_rate,
                       "reg_lambda": l2, "min_child_weight": min_child_weight, "gamma": 0.0, "subsample": 1.0,
                       "colsample_bytree": 1.0, "base_score": 1.0, "nthread": 1}, data, rounds)
    margin = model.predict(data, output_margin=True).astype(np.float64)
    splits = int((model.trees_to_dataframe()["Feature"] != "Leaf").sum())
    smallest = smallest_split_node(model, x)
    assert smallest > 2, f"{label}: a node of {smallest} rows was split"
    c_index = float(c_index_of(time, event, margin))
    print(f"  {label}: {len(time)} rows, {int(event.sum())} events, {splits} splits, smallest split node {smallest} rows, "
          f"C-index {c_index:.6f}")
    return {"label": label, "features": [floats(row) for row in x], "time": floats(time),
            "event": [int(v) for v in event], "rounds": rounds, "max_depth": depth, "learning_rate": learning_rate,
            "l2": l2, "min_child_weight": min_child_weight, "margin_centred": floats(margin - margin.mean()),
            "c_index": c_index, "splits": splits}


def boosted_cases():
    rng = np.random.default_rng(27423)
    table = cox_data(rng, 300, 5, [1.0, 10.0, 0.1, 2.0, 1.0], [0.8, -0.6, 0.4, 0.0, 0.0], False, 0.8)
    return [boosted_case("depth 3, l2 1, min child weight 1, 20 rounds", *table, 20, 3, 0.3, 1.0, 1.0),
            boosted_case("depth 3, l2 1, 20 rounds", *table, 20, 3, 0.1, 1.0, 0.0),
            boosted_case("depth 2, min child weight 1, 30 rounds", *table, 30, 2, 0.1, 0.0, 1.0),
            boosted_case("depth 4, min child weight 3, 10 rounds", *table, 10, 4, 0.2, 0.0, 3.0),
            boosted_case("depth 3, l2 1, one round", *table, 1, 3, 0.3, 1.0, 0.0)]


def main():
    out = {"torch": torch.__version__.split("+")[0], "xgboost": xgb.__version__,
           "row_gradients": gradient_cases(), "boosted": boosted_cases()}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
