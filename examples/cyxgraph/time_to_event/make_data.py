"""Makes the time-to-event example's data: time_to_event.csv.

1,500 made-up rows with a time column and an event column, so the Engine's
Cox Loss and C-index can be tried without a download. Each row has three
measures x1, x2, x3 (standard normal); its true log risk is
0.8 * x1 - 0.5 * x2 (x3 is noise). The time to the event is exponential with
rate 0.01 * exp(log risk); each row is followed up for a uniform 20 to 220
time units, and a row whose event comes later is censored at that time
(event 0). Columns:

- id: "r0001" ... (text: not a feature)
- x1, x2, x3: the measures (the features)
- duration: the time to the event or to the end of follow-up, above 0
- event: 1 the event happened, 0 censored
- group: "A" or "B", at random (text: not a feature)
- variant: "A" or "B", at random; the Cox Loss's strata column in the graph

Run from anywhere: python make_data.py. Needs numpy; with lifelines installed
it also prints the reference C-indexes below.
"""
import csv
import os

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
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

with open(os.path.join(here, "time_to_event.csv"), "w", newline="", encoding="utf-8") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["id", "x1", "x2", "x3", "duration", "event", "group", "variant"])
    for i in range(n):
        out.writerow([f"r{i + 1:04d}", f"{x[i, 0]:.4f}", f"{x[i, 1]:.4f}", f"{x[i, 2]:.4f}",
                      f"{duration[i]:.1f}", event[i], group[i], variant[i]])

print(f"{n} rows, {event.sum()} events, {n - event.sum()} censored ({100.0 * (n - event.sum()) / n:.0f}%), "
      f"time {duration.min():.1f} to {duration.max():.1f}")
try:
    import pandas as pd
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index
except ImportError:
    print("lifelines not installed: no reference C-index")
else:
    true_c = concordance_index(duration, -log_risk, event)
    print(f"C-index of the true log risk, every row: {true_c:.3f}")
    frame = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "x3": x[:, 2], "duration": duration, "event": event})
    fitter = CoxPHFitter().fit(frame, "duration", "event")
    print(f"lifelines CoxPHFitter on every row: C-index {fitter.concordance_index_:.3f}, "
          f"coefficients x1 {fitter.params_['x1']:.3f}, x2 {fitter.params_['x2']:.3f}, x3 {fitter.params_['x3']:.3f}")
