"""Truth for cross-validation of a time-to-event graph (Cox Loss): PyTorch trains the same graph the
C++ test trains (test_computation_truth_cross_validation), on the same folds and the same validation
parts, with several seeds, so the Engine's fold scores can be checked against the spread of real
training.

Data: the time-to-event example's rule (examples/cyxgraph/time_to_event/make_data.py, seed 269):
1,500 rows, x1 x2 x3 standard normal (written to 4 decimals, as the example's CSV), log risk
0.8 x1 - 0.5 x2, an exponential time to the event censored at a uniform 20 to 220 follow-up
(rounded to 0.1, at least 0.1), group and variant A / B. Columns id, x1, x2, x3, duration, event,
group, variant.
Folds: 5, stratified by the event (each event class shuffled, then dealt round-robin), fixed here
and written to the fixture (the test hands them to the runner).
Validation parts: for each fold, 15% of its training rows (the graph's Data Split 85 / 15 / 0:
validation over training and validation), stratified by the event (each event class of the fold's
training rows shuffled, its first round(0.15 n) rows), written to the fixture as well.
Graph: Dense 3 -> 1 (Xavier uniform, zero bias, as the Engine's Dense), Cox Loss (the negative
partial log-likelihood, Breslow ties, mean over the batch's events), SGD lr 0.1, the whole fold's
training part as one batch, EPOCHS epochs, no early stop.
Per fold and seed: after each epoch the validation part's C-index (lifelines
concordance_index(T, -risk, E); stratified: the mean over the strata of `variant` that have a
comparable pair); the best epoch is the first with the highest; the held-out fold is scored with that
epoch's weights. Twice: without strata and with the strata column `variant` (the best epoch then
chosen by the stratified C-index, as the Engine's validation C-index with a strata column).
Recorded per fold: rows and events, and over SEEDS seeds the held-out C-index (mean, sd), each
stratum's (mean, sd), and the best validation C-index and the best epoch (min, max).
One more run starts from fixed weights (Xavier uniform with seed INIT_SEED, zero bias), written as a
PyTorch state-dict to fixtures/cross_validation_time_to_event_init.pth under the test graph's node
name ("risk.weight", "risk.bias") and as numbers in the fixture ("init"): the Engine starts every
fold from the same file, so this run's validation C-index after every epoch, its best epoch and best
validation C-index and its held-out C-index (each stratum's too) are compared run for run ("exact"
per fold and mode). The best epoch and the best validation C-index move with the draw of the
initial weights (epochs 2 .. 50 over the seeds in one fold), so only this run can check them tightly.

Run (torch, numpy, lifelines; the oracle venv D:/dev/tools/venvs/tte-oracle):
  python generate_cross_validation_time_to_event_fixtures.py
"""
import json
import os

import numpy as np
import torch
from lifelines.utils import concordance_index

FOLDS = 5
SEEDS = 8
EPOCHS = 60
LR = 0.1
VALIDATION_SHARE = 0.15
STRATA = "variant"

# The example's rows (make_data.py).
rng = np.random.default_rng(269)
n = 1500
x = rng.standard_normal((n, 3))
log_risk = 0.8 * x[:, 0] - 0.5 * x[:, 1]
event_time = rng.exponential(1.0 / (0.01 * np.exp(log_risk)))
follow_up = rng.uniform(20.0, 220.0, n)
duration = np.maximum(np.round(np.minimum(event_time, follow_up), 1), 0.1)
event = (event_time <= follow_up).astype(int)
group = rng.choice(["A", "B"], n)
variant = rng.choice(["A", "B"], n)
X = np.round(x, 4)

# Folds stratified by the event.
plan = np.random.default_rng(272)
fold = np.zeros(n, dtype=np.int64)
for e in (0, 1):
    members = plan.permutation(np.flatnonzero(event == e))
    fold[members] = np.arange(len(members)) % FOLDS

# Each fold's validation part: 15% of its training rows, stratified by the event.
validation = []
for k in range(FOLDS):
    part = []
    for e in (0, 1):
        members = plan.permutation(np.flatnonzero((fold != k) & (event == e)))
        part.extend(members[: int(round(VALIDATION_SHARE * len(members)))].tolist())
    validation.append(sorted(part))


def cox_loss(eta, time, ev):
    risk_set = time[None, :] >= time[:, None]  # [i, j]: j in i's risk set
    masked = eta[None, :].expand(len(eta), len(eta)).masked_fill(~risk_set, float("-inf"))
    log_risk_set = torch.logsumexp(masked, dim=1)
    return -(ev * (eta - log_risk_set)).sum() / ev.sum()


def c_index(rows, risk, strata):
    if not strata:
        return concordance_index(duration[rows], -risk, event[rows]), {}
    per = {}
    for s in sorted(set(variant[rows])):
        inside = variant[rows] == s
        try:
            per[s] = concordance_index(duration[rows][inside], -risk[inside], event[rows][inside])
        except ZeroDivisionError:  # no comparable pair: left out of the mean
            continue
    return float(np.mean(list(per.values()))), per


def run(train_rows, val_rows, held_rows, seed, strata, start=None):
    torch.manual_seed(seed)
    dense = torch.nn.Linear(3, 1).double()
    torch.nn.init.xavier_uniform_(dense.weight)
    torch.nn.init.zeros_(dense.bias)
    if start is not None:
        with torch.no_grad():
            dense.weight.copy_(start["risk.weight"].double())
            dense.bias.copy_(start["risk.bias"].double())
    opt = torch.optim.SGD(dense.parameters(), lr=LR)
    xt, tt = torch.from_numpy(X[train_rows]), torch.from_numpy(duration[train_rows])
    et = torch.from_numpy(event[train_rows].astype(np.float64))
    best, best_epoch, best_state = None, 0, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        opt.zero_grad()
        cox_loss(dense(xt).squeeze(1), tt, et).backward()
        opt.step()
        with torch.no_grad():
            risk = dense(torch.from_numpy(X[val_rows])).squeeze(1).numpy()
        c, _ = c_index(val_rows, risk, strata)
        history.append(float(c))
        if best is None or c > best:
            best, best_epoch = c, epoch
            best_state = {key: value.clone() for key, value in dense.state_dict().items()}
    dense.load_state_dict(best_state)
    with torch.no_grad():
        risk = dense(torch.from_numpy(X[held_rows])).squeeze(1).numpy()
    held, per = c_index(held_rows, risk, strata)
    return held, per, best_epoch, best, history


# The fixed starting weights of the run compared run for run, in float32 as the Engine holds them.
INIT_SEED = 0
torch.manual_seed(INIT_SEED)
_init = torch.nn.Linear(3, 1)
torch.nn.init.xavier_uniform_(_init.weight)
torch.nn.init.zeros_(_init.bias)
START = {"risk.weight": _init.weight.detach().float().clone(), "risk.bias": _init.bias.detach().float().clone()}
init_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures",
                         "cross_validation_time_to_event_init.pth")
torch.save(START, init_path)


per_fold = []
for k in range(FOLDS):
    held_rows = np.flatnonzero(fold == k)
    val_rows = np.array(validation[k], dtype=np.int64)
    train_rows = np.setdiff1d(np.flatnonzero(fold != k), val_rows)
    entry = {"fold": k + 1, "train_rows": int(len(train_rows)), "fit_val_rows": int(len(val_rows)),
             "val_rows": int(len(held_rows)), "val_events": int(event[held_rows].sum()),
             "fit_val_events": int(event[val_rows].sum())}
    for name, strata in (("plain", ""), ("strata", STRATA)):
        results = [run(train_rows, val_rows, held_rows, s, strata) for s in range(SEEDS)]
        held = [r[0] for r in results]
        epochs = [r[2] for r in results]
        block = {"c_index_mean": float(np.mean(held)), "c_index_sd": float(np.std(held)),
                 "best_epoch_min": int(min(epochs)), "best_epoch_max": int(max(epochs)),
                 "best_val_c_index_min": float(min(r[3] for r in results)),
                 "best_val_c_index_max": float(max(r[3] for r in results))}
        if strata:
            block["strata"] = {s: {"mean": float(np.mean([r[1][s] for r in results])),
                                   "sd": float(np.std([r[1][s] for r in results]))}
                               for s in sorted(results[0][1])}
        held_c, per, best_epoch, best_val, history = run(train_rows, val_rows, held_rows, 0, strata, START)
        block["exact"] = {"c_index": float(held_c), "strata": {s: float(v) for s, v in sorted(per.items())},
                          "best_epoch": int(best_epoch), "best_val_c_index": float(best_val),
                          "val_c_index_history": history}
        entry[name] = block
    per_fold.append(entry)

out = {"schema_version": 1,
       "oracle": {"name": "PyTorch + lifelines", "torch": torch.__version__,
                  "lifelines": __import__("lifelines").__version__},
       "graph": {"units": 1, "loss": "Cox (Breslow)", "optimizer": "SGD", "learning_rate": LR, "epochs": EPOCHS,
                 "train_ratio": 0.85, "val_ratio": VALIDATION_SHARE, "test_ratio": 0.0},
       "seeds": SEEDS, "strata_column": STRATA,
       "init": {"file": "cross_validation_time_to_event_init.pth", "seed": INIT_SEED,
                "weight": START["risk.weight"].double().flatten().tolist(),
                "bias": START["risk.bias"].double().tolist()},
       "columns": {"id": [f"r{i + 1:04d}" for i in range(n)],
                   "x1": X[:, 0].tolist(), "x2": X[:, 1].tolist(), "x3": X[:, 2].tolist(),
                   "duration": [round(float(v), 1) for v in duration], "event": event.tolist(),
                   "group": group.tolist(), "variant": variant.tolist()},
       "fold": (fold + 1).tolist(), "validation_rows": validation, "folds": per_fold}
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "cross_validation_time_to_event.json")
with open(path, "w") as f:
    json.dump(out, f, indent=1)
print("wrote", os.path.normpath(path))
print("%d rows, %d events" % (n, event.sum()))
for p in per_fold:
    for name in ("plain", "strata"):
        e = p[name]["exact"]
        print("fold %d %s, fixed start: held-out C %.4f, best epoch %d, best validation C %.4f"
              % (p["fold"], name, e["c_index"], e["best_epoch"], e["best_val_c_index"]))
    print("fold %d: %d / %d / %d rows (%d held-out events); plain C %.4f +- %.4f epochs %d-%d; strata C %.4f +- %.4f "
          "epochs %d-%d" % (p["fold"], p["train_rows"], p["fit_val_rows"], p["val_rows"], p["val_events"],
                            p["plain"]["c_index_mean"], p["plain"]["c_index_sd"], p["plain"]["best_epoch_min"],
                            p["plain"]["best_epoch_max"], p["strata"]["c_index_mean"], p["strata"]["c_index_sd"],
                            p["strata"]["best_epoch_min"], p["strata"]["best_epoch_max"]))
