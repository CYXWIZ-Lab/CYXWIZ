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

Cox model (core/cox_model.h, TOFIX269 269.2): lifelines'
CoxPHFitter(penalizer=p, l1_ratio=0) - Efron's ties, its objective the log
partial likelihood minus n * p * 0.5 * ||b||^2 on the features standardised
with the rows' mean and sd (n - 1) - fitted to a tight tolerance
(fit_options precision 1e-12, r_precision 1e-14): coefficients, standard
errors, p-values, the penalised log-likelihood, the C-index on the fitted rows
and each row's log partial hazard. Breslow's ties (lifelines has none) against
the same objective written in torch, maximised by Newton's method with
autograd's gradient and Hessian in float64; its standard errors from the
inverse negative Hessian. Cases: distinct times (Efron = Breslow), tied times
with features on different scales, a penalizer, heavy censoring, Breslow with
tied times.

Cox model with an L1 share (TOFIX274 274.3): lifelines'
CoxPHFitter(penalizer=p, l1_ratio=r), Efron's ties, fitted to the same tight
tolerance. Its penalty, as its code computes it (the half on the L2 part only,
the elastic net of scikit-learn; its documentation writes the half on both
parts), is n * p * (r * |b| + 0.5 * (1 - r) * b^2) summed over the
standardised coefficients, the absolute value smoothed ever more sharply with
each step: so a coefficient the exact solution sets to 0 comes out near 1e-12,
never exactly 0, and counts as zero here when its standardised value is below
1e-8. One table (400 rows, 6 features on different scales, two of them without
effect, tied times) at four settings that leave 1, 3, 1 and 5 coefficients at
zero: coefficients, standard errors (lifelines' are those of the non-zero set:
its smoothed penalty's curvature at a zero coefficient is so large that the
coefficient drops out of the inverse) and the penalised log-likelihood.

Kaplan-Meier and log-rank (core/time_to_event_explore.h, TOFIX269 269.3):
lifelines' KaplanMeierFitter (each observed time's survival, number at risk,
events and censored rows; the median survival time, inf when not reached) and
multivariate_logrank_test (chi-square, degrees of freedom, p-value). Cases with
tied times shared by events and censored rows, heavy censoring, a curve that
never reaches 0.5, two groups and four groups, and a group with no row at risk
at any event time, in the middle (a singular variance: lifelines'
pseudo-inverse) and last (left out of the variance, so not singular).

All data is synthetic (columns time, event, risk, stratum, group, x1..x4),
drawn from fixed seeds.

    python generate_time_to_event_fixtures.py   (in an environment with torch and lifelines)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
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


def cox_data(rng, n, d, scales, beta, integer_times, censor_rate):
    x = rng.normal(0.0, 1.0, (n, d)) * np.asarray(scales)[None, :]
    rate = 0.05 * np.exp((x / np.asarray(scales)[None, :]) @ np.asarray(beta))
    t = rng.exponential(1.0 / rate)
    c = rng.exponential(1.0 / (0.05 * censor_rate), n)
    time = np.minimum(t, c)
    time = np.ceil(time) if integer_times else np.round(time, 4) + 0.001
    event = (t <= c).astype(float)
    return f32(x.ravel()).reshape(n, d), f32(time), event


def breslow_torch(x, time, event, penalizer):
    """Breslow's penalised partial likelihood on standardised x, maximised by Newton in float64."""
    n, d = x.shape
    mean, sd = x.mean(0), x.std(0, ddof=1)
    z = torch.tensor((x - mean) / sd, dtype=torch.float64)
    t = torch.tensor(time, dtype=torch.float64)
    e = torch.tensor(event, dtype=torch.float64)
    at_risk = t[None, :] >= t[:, None]  # [i, j]: j in i's risk set

    def objective(b):
        eta = z @ b
        masked = eta[None, :].expand(n, n).masked_fill(~at_risk, float("-inf"))
        ll = (e * (eta - torch.logsumexp(masked, dim=1))).sum()
        return ll - 0.5 * n * penalizer * (b * b).sum()

    b = torch.zeros(d, dtype=torch.float64)
    for _ in range(100):
        g = torch.autograd.functional.jacobian(objective, b)
        h = torch.autograd.functional.hessian(objective, b)
        step = torch.linalg.solve(-h, g)
        b = b + step
        if float(step.abs().max()) < 1e-14:
            break
    h = torch.autograd.functional.hessian(objective, b)
    variance = torch.linalg.inv(-h).numpy() / np.outer(sd, sd)
    coef = b.numpy() / sd
    se = np.sqrt(np.diag(variance))
    from scipy.stats import chi2
    return coef, se, chi2.sf((coef / se) ** 2, 1), float(objective(b)), mean


def cox_model_case(name, x, time, event, penalizer, ties):
    n, d = x.shape
    names = [f"x{k + 1}" for k in range(d)]
    case = {"name": name, "penalizer": penalizer, "ties": ties, "features": names,
            "x": [floats(row) for row in x], "time": floats(time), "event": floats(event)}
    if ties == "efron":
        frame = pd.DataFrame(x, columns=names).assign(time=time, event=event)
        fitter = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0)
        fitter.fit(frame, "time", "event", fit_options={"precision": 1e-12, "r_precision": 1e-14, "max_steps": 500})
        coef = fitter.params_.values
        se = fitter.standard_errors_.values
        p = fitter.summary["p"].values
        ll = float(fitter.log_likelihood_)
        risk = fitter.predict_log_partial_hazard(frame[names]).values
        c_index = float(fitter.concordance_index_)
        case["oracle"] = "lifelines CoxPHFitter " + __import__("lifelines").__version__
    else:
        coef, se, p, ll, mean = breslow_torch(x, time, event, penalizer)
        risk = (x - mean) @ coef
        c_index = c_index_of(time, event, risk)
        case["oracle"] = "torch " + torch.__version__ + " Newton on the Breslow partial likelihood"
    case.update({"coef": floats(coef), "standard_error": floats(se), "p_value": [float(v) for v in p],
                 "penalised_log_likelihood": round(ll, 12), "risk": floats(risk), "c_index": round(c_index, 12)})
    return case


def c_index_of(time, event, risk):
    return float(concordance_index(time, -np.asarray(risk), event))


def cox_model_cases():
    rng = np.random.default_rng(2692)
    cases = []
    x, time, event = cox_data(rng, 60, 3, [1.0, 1.0, 1.0], [0.8, -0.5, 0.0], False, 0.6)
    cases.append(cox_model_case("distinct times, no penalty", x, time, event, 0.0, "efron"))
    cases.append(cox_model_case("distinct times, no penalty, breslow", x, time, event, 0.0, "breslow"))
    x, time, event = cox_data(rng, 150, 4, [1.0, 100.0, 0.01, 5.0], [0.6, -0.4, 0.3, 0.0], True, 0.8)
    cases.append(cox_model_case("tied times, scaled features, no penalty", x, time, event, 0.0, "efron"))
    cases.append(cox_model_case("tied times, scaled features, penalizer 0.1", x, time, event, 0.1, "efron"))
    cases.append(cox_model_case("tied times, scaled features, penalizer 0.1, breslow", x, time, event, 0.1, "breslow"))
    x, time, event = cox_data(rng, 200, 2, [2.0, 1.0], [1.0, 0.5], True, 4.0)
    cases.append(cox_model_case("heavy censoring, penalizer 0.5", x, time, event, 0.5, "efron"))
    return cases


def cox_l1_cases():
    rng = np.random.default_rng(2743)
    x, time, event = cox_data(rng, 400, 6, [1.0, 100.0, 0.01, 5.0, 1.0, 2.0], [0.9, -0.6, 0.35, 0.15, 0.0, 0.0], True, 0.8)
    names = [f"x{k + 1}" for k in range(x.shape[1])]
    frame = pd.DataFrame(x, columns=names).assign(time=time, event=event)
    sd = x.std(0, ddof=1)
    cases = []
    for penalizer, l1_ratio in [(0.05, 0.5), (0.1, 1.0), (0.02, 0.9), (0.3, 1.0)]:
        fitter = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
        fitter.fit(frame, "time", "event", fit_options={"precision": 1e-12, "r_precision": 1e-14, "max_steps": 500})
        coef = fitter.params_.values
        cases.append({"name": f"penalizer {penalizer}, L1 share {l1_ratio}", "penalizer": penalizer, "l1_ratio": l1_ratio,
                      "coef": floats(coef), "zero": [bool(abs(b) < 1e-8) for b in coef * sd],
                      "standard_error": floats(fitter.standard_errors_.values),
                      "penalised_log_likelihood": round(float(fitter.log_likelihood_), 12)})
    return {"oracle": "lifelines CoxPHFitter " + __import__("lifelines").__version__, "ties": "efron", "features": names,
            "x": [floats(row) for row in x], "time": floats(time), "event": floats(event), "cases": cases}


def kaplan_meier_case(name, time, event):
    time, event = f32(time), f32(event)
    kmf = KaplanMeierFitter().fit(time, event)
    table = kmf.event_table
    sf = kmf.survival_function_
    observed = [t for t in table.index if t > 0 or table.loc[t, "observed"] + table.loc[t, "censored"] > 0]
    median = float(kmf.median_survival_time_)
    return {"name": name, "time": floats(time), "event": floats(event), "times": floats(observed),
            "survival": [round(float(sf.loc[t].iloc[0]), 14) for t in observed],
            "at_risk": [int(table.loc[t, "at_risk"]) for t in observed],
            "events": [int(table.loc[t, "observed"]) for t in observed],
            "censored": [int(table.loc[t, "censored"]) for t in observed],
            "median": None if not np.isfinite(median) else median}


def kaplan_meier_cases():
    rng = np.random.default_rng(2693)
    cases = []
    time = rng.integers(1, 15, 60).astype(float)
    event = (rng.random(60) < 0.6).astype(float)
    cases.append(kaplan_meier_case("tied times, events and censored rows sharing a time", time, event))
    time = rng.exponential(100.0, 80).round(2) + 0.5
    event = (rng.random(80) < 0.08).astype(float)
    cases.append(kaplan_meier_case("heavy censoring, median not reached", time, event))
    time = rng.exponential(40.0, 300).round(0) + 1.0
    event = (rng.random(300) < 0.7).astype(float)
    cases.append(kaplan_meier_case("300 rows", time, event))
    cases.append(kaplan_meier_case("every row an event", np.array([3.0, 1.0, 2.0, 2.0, 5.0]), np.ones(5)))
    return cases


def log_rank_case(name, time, event, group):
    time, event = f32(time), f32(event)
    result = multivariate_logrank_test(time, np.asarray(group), event)
    return {"name": name, "time": floats(time), "event": floats(event), "group": [int(g) for g in group],
            "groups": int(np.max(group)) + 1, "chi_square": round(float(result.test_statistic), 12),
            "df": int(result.degrees_of_freedom), "p_value": float(result.p_value)}


def log_rank_cases():
    rng = np.random.default_rng(2694)
    cases = []
    n = 200
    group = rng.integers(0, 2, n)
    time = np.ceil(rng.exponential(1.0 / (0.02 * np.where(group == 1, 1.6, 1.0))))
    event = (rng.random(n) < 0.7).astype(float)
    cases.append(log_rank_case("two groups, tied times", time, event, group))
    group = rng.integers(0, 4, 400)
    time = rng.exponential(1.0 / (0.01 * np.array([1.0, 1.3, 1.7, 2.8])[group])).round(1) + 0.1
    follow = rng.uniform(20.0, 250.0, 400)
    event = (time <= follow).astype(float)
    time = np.minimum(time, follow).round(1) + 0.1
    cases.append(log_rank_case("four groups, censored by follow-up", time, event, group))
    group = rng.integers(0, 3, 90)
    time = rng.integers(1, 30, 90).astype(float)
    event = (rng.random(90) < 0.5).astype(float)
    cases.append(log_rank_case("three groups, no difference", time, event, group))
    # A group with no row at risk at any event time (every row censored before
    # the first event): V is singular and lifelines answers with its
    # pseudo-inverse, on groups - 1 df.
    g0 = rng.exponential(20.0, 40).round(1) + 5.0
    g2 = rng.exponential(12.0, 40).round(1) + 5.0
    time = np.concatenate([g0, [1.0, 1.5, 2.0, 2.5, 3.0, 4.0], g2])
    event = np.concatenate([(rng.random(40) < 0.8), np.zeros(6), (rng.random(40) < 0.8)]).astype(float)
    group = np.array([0] * 40 + [1] * 6 + [2] * 40)
    cases.append(log_rank_case("three groups, one never at risk at an event", time, event, group))
    # The same with the LAST group never at risk at an event: lifelines leaves
    # the last group out of V, so V is not singular there and the answer is
    # the plain inverse's (the pseudo-inverse is not needed).
    time = np.concatenate([g0, g2, [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]])
    event = np.concatenate([event[:40], event[46:], np.zeros(6)])
    group = np.array([0] * 40 + [1] * 40 + [2] * 6)
    cases.append(log_rank_case("three groups, the last never at risk at an event", time, event, group))
    return cases


def main():
    fixture = {
        "torch": torch.__version__,
        "lifelines": __import__("lifelines").__version__,
        "cox_loss": cox_cases(),
        "concordance": concordance_cases(),
        "cox_model": cox_model_cases(),
        "cox_model_l1": cox_l1_cases(),
        "kaplan_meier": kaplan_meier_cases(),
        "log_rank": log_rank_cases(),
    }
    OUT.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
