"""Time-to-event references: the Cox Loss against PyTorch, the C-index against lifelines.

Cox Loss (core/cox_loss.h): the negative Cox partial log-likelihood with
Breslow's handling of tied times, mean over the batch's events, written in
torch the plain way (the [B, B] risk-set mask and logsumexp), in float64, its
gradient by autograd:

    loss = -(1 / E) * sum_i e_i * (eta_i - logsumexp_{j: t_j >= t_i} eta_j)

A batch with no event gives 0 and a zero gradient. Cases: distinct times, tied
times (events and censored rows sharing a time), one event, every row an
event, no event, large log risks (exp would overflow float32 without a
shift), log risks spread over 160 and over 600 (one shift for the batch would
underflow the late rows' risk sets), log risks near 1000, a single row.

C-index (core/concordance_index.h): lifelines.utils.concordance_index(T,
-risk, E), Harrell's C-index with lifelines' rules for tied times and tied
predictions; cases with ties in time, ties in risk, heavy censoring, and
stratified cases (the C-index per stratum, then the plain mean over the strata
that have a comparable pair).

All data is synthetic (columns time, event, risk, stratum), drawn from fixed
seeds.

    python generate_time_to_event_fixtures.py   (in an environment with torch and lifelines)
"""

import json
from pathlib import Path

import numpy as np
import torch
from lifelines.utils import concordance_index

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "time_to_event_pytorch_lifelines.json"


def floats(values):
    return [round(float(v), 12) for v in values]


def cox_loss(eta, time, event):
    risk_set = time[None, :] >= time[:, None]  # [i, j]: j in i's risk set
    masked = eta[None, :].expand(len(eta), len(eta)).masked_fill(~risk_set, float("-inf"))
    log_risk = torch.logsumexp(masked, dim=1)
    events = event.sum()
    if float(events) == 0.0:
        return (eta * 0.0).sum()
    return -(event * (eta - log_risk)).sum() / events


def f32(values):
    # The Engine reads Float32: the reference starts from the same values.
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def cox_case(name, time, event, eta):
    time, event, eta = f32(time), f32(event), f32(eta)
    eta_t = torch.tensor(eta, dtype=torch.float64, requires_grad=True)
    time_t = torch.tensor(time, dtype=torch.float64)
    event_t = torch.tensor(event, dtype=torch.float64)
    loss = cox_loss(eta_t, time_t, event_t)
    loss.backward()
    return {"name": name, "time": floats(time), "event": floats(event), "eta": floats(eta),
            "loss": round(float(loss), 12), "events": float(event_t.sum()), "gradient": floats(eta_t.grad)}


def cox_cases():
    rng = np.random.default_rng(20261219)
    cases = []
    n = 24
    time = rng.exponential(300.0, n).round(3) + 1.0
    event = (rng.random(n) < 0.6).astype(float)
    cases.append(cox_case("distinct times", time, event, rng.normal(0.0, 1.0, n)))
    # Integer days: many ties, events and censored rows sharing a time.
    time = rng.integers(1, 9, 40).astype(float)
    event = (rng.random(40) < 0.5).astype(float)
    cases.append(cox_case("tied times", time, event, rng.normal(0.0, 1.0, 40)))
    time = rng.integers(1, 30, 16).astype(float)
    event = np.zeros(16)
    event[5] = 1.0
    cases.append(cox_case("one event", time, event, rng.normal(0.0, 0.5, 16)))
    time = rng.integers(1, 6, 12).astype(float)
    cases.append(cox_case("every row an event", time, np.ones(12), rng.normal(0.0, 1.0, 12)))
    cases.append(cox_case("no event", rng.integers(1, 50, 10).astype(float), np.zeros(10), rng.normal(0.0, 1.0, 10)))
    time = rng.exponential(50.0, 20).round(1) + 0.5
    event = (rng.random(20) < 0.7).astype(float)
    cases.append(cox_case("large log risks", time, event, rng.normal(90.0, 8.0, 20)))
    cases.append(cox_case("one row", np.array([5.0]), np.array([1.0]), np.array([0.3])))
    # Log risks spread over more than 100 (late rows far below the largest):
    # one shift for the whole batch would underflow their risk sets to 0.
    time = rng.exponential(50.0, 30).round(1) + 0.5
    event = (rng.random(30) < 0.7).astype(float)
    eta = np.linspace(80.0, -80.0, 30) + rng.normal(0.0, 2.0, 30)
    cases.append(cox_case("log risks spread over 160", np.sort(time), event, eta))
    time = rng.integers(1, 10, 40).astype(float)
    event = (rng.random(40) < 0.6).astype(float)
    eta = np.where(rng.random(40) < 0.5, rng.normal(300.0, 50.0, 40), rng.normal(-300.0, 50.0, 40))
    cases.append(cox_case("log risks spread over 600, tied times", time, event, eta))
    # Very large positive log risks: exp would overflow even in float64.
    time = rng.exponential(30.0, 20).round(1) + 0.5
    event = (rng.random(20) < 0.6).astype(float)
    cases.append(cox_case("log risks near 1000", time, event, rng.normal(1000.0, 5.0, 20)))
    # A larger batch, with ties, as a whole-training-set batch would be.
    time = rng.integers(1, 400, 600).astype(float)
    event = (rng.random(600) < 0.45).astype(float)
    cases.append(cox_case("600 rows", time, event, rng.normal(0.0, 1.0, 600)))
    return cases


def c_index(time, event, risk):
    return float(concordance_index(time, -np.asarray(risk), event))


def concordance_case(name, time, event, risk, strata=None):
    time, event, risk = f32(time), f32(event), f32(risk)
    case = {"name": name, "time": floats(time), "event": floats(event), "risk": floats(risk)}
    if strata is None:
        case["c_index"] = round(c_index(time, event, risk), 12)
        return case
    case["strata"] = [str(s) for s in strata]
    per = {}
    for s in dict.fromkeys(case["strata"]):
        rows = [i for i, label in enumerate(case["strata"]) if label == s]
        try:
            per[s] = round(c_index(np.asarray(time)[rows], np.asarray(event)[rows], np.asarray(risk)[rows]), 12)
        except ZeroDivisionError:
            per[s] = None  # no comparable pair: left out of the mean
    scored = [v for v in per.values() if v is not None]
    case["per_stratum"] = per
    case["c_index"] = round(sum(scored) / len(scored), 12)
    return case


def concordance_cases():
    rng = np.random.default_rng(1219)
    cases = []
    n = 50
    time = rng.exponential(200.0, n).round(2) + 1.0
    event = (rng.random(n) < 0.6).astype(float)
    cases.append(concordance_case("distinct times", time, event, rng.normal(0.0, 1.0, n)))
    # Ties in time (whole days) and in risk (risks rounded to one decimal).
    time = rng.integers(1, 12, 80).astype(float)
    event = (rng.random(80) < 0.5).astype(float)
    cases.append(concordance_case("tied times and risks", time, event, rng.normal(0.0, 1.0, 80).round(1)))
    # Heavy censoring.
    time = rng.integers(1, 100, 60).astype(float)
    event = (rng.random(60) < 0.15).astype(float)
    cases.append(concordance_case("heavy censoring", time, event, rng.normal(0.0, 1.0, 60)))
    # A risk that knows the time: concordant except for ties.
    time = rng.integers(1, 20, 40).astype(float)
    event = (rng.random(40) < 0.6).astype(float)
    cases.append(concordance_case("risk from the time", time, event, -time))
    # Every risk equal: every comparable pair a tie, C = 0.5.
    cases.append(concordance_case("equal risks", time, event, np.zeros(40)))
    # An event and a censored row at the same time, the event riskier.
    cases.append(concordance_case("same-time pair", np.array([5.0, 5.0, 9.0]), np.array([1.0, 0.0, 0.0]),
                                  np.array([2.0, 1.0, 0.0])))
    # Strata: two groups with different orderings, and a third with no comparable pair.
    time = rng.integers(1, 60, 90).astype(float)
    event = (rng.random(90) < 0.55).astype(float)
    risk = rng.normal(0.0, 1.0, 90)
    strata = np.where(rng.random(90) < 0.5, "A", "B")
    cases.append(concordance_case("two strata", time, event, risk, strata))
    strata3 = list(strata) + ["C", "C"]
    cases.append(concordance_case("a stratum without pairs", np.append(time, [3.0, 4.0]),
                                  np.append(event, [0.0, 0.0]), np.append(risk, [0.1, 0.2]), strata3))
    # A larger set, so the O(n log n) count is exercised against lifelines.
    time = rng.integers(1, 1000, 3000).astype(float)
    event = (rng.random(3000) < 0.5).astype(float)
    cases.append(concordance_case("3000 rows", time, event, (rng.normal(0.0, 1.0, 3000) - time / 500.0).round(3)))
    return cases


def main():
    fixture = {
        "torch": torch.__version__,
        "lifelines": __import__("lifelines").__version__,
        "cox_loss": cox_cases(),
        "concordance": concordance_cases(),
    }
    OUT.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
