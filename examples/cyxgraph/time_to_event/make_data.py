"""Makes the time-to-event example's data: time_to_event.csv, and the two tables
of time_to_event_two_tables.cyxgraph with files of new rows for them.

time_to_event.csv: 1,500 made-up rows with a time column and an event column,
so the Engine's Cox Loss and C-index can be tried without a download. Each row
has three measures x1, x2, x3 (standard normal); its true log risk is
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

units.csv and readings.csv: 400 made-up units, and 3 to 6 readings of each.
Every 20th unit has no reading. A unit has the measures x1 and x2 and a level
no file holds (standard normal); its readings lie around that level, and its
true log risk is 0.8 * x1 - 0.5 * x2 + 0.6 * level. Its time and event are made
as above. Columns:

- units.csv: unit_id (1 to 400), x1, x2, duration, event
- readings.csv: unit_id, day (1, 2, ...), reading

new_units.csv and new_readings.csv: 40 more units (401 to 440), made the same
way, with 3 readings each and none for every 20th. They have no duration and no
event: what is asked of them is their risk.

Run from anywhere: python make_data.py. Needs numpy; with lifelines installed
it also prints the reference C-indexes of time_to_event.csv.
"""
import csv
import os

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))


def write_csv(name, header, rows):
    with open(os.path.join(here, name), "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header)
        out.writerows(rows)


def times_and_events(rng, log_risk):
    event_time = rng.exponential(1.0 / (0.01 * np.exp(log_risk)))
    follow_up = rng.uniform(20.0, 220.0, len(log_risk))
    return np.maximum(np.round(np.minimum(event_time, follow_up), 1), 0.1), (event_time <= follow_up).astype(int)


def make_units(rng, ids, days):
    """The two measures and the true log risk of each unit, and the readings: `days` of them for each."""
    x = rng.standard_normal((len(ids), 2))
    level = rng.standard_normal(len(ids))
    readings = [[unit, day, f"{value + 0.5 * rng.standard_normal():.3f}"]
                for unit, value, count in zip(ids, level, days) if unit % 20 for day in range(1, count + 1)]
    return x, 0.8 * x[:, 0] - 0.5 * x[:, 1] + 0.6 * level, readings


# ---- time_to_event.csv ----

rng = np.random.default_rng(269)
n = 1500
x = rng.standard_normal((n, 3))
log_risk = 0.8 * x[:, 0] - 0.5 * x[:, 1]
duration, event = times_and_events(rng, log_risk)
group = rng.choice(["A", "B"], n)
variant = rng.choice(["A", "B"], n)
write_csv("time_to_event.csv", ["id", "x1", "x2", "x3", "duration", "event", "group", "variant"],
          [[f"r{i + 1:04d}", f"{x[i, 0]:.4f}", f"{x[i, 1]:.4f}", f"{x[i, 2]:.4f}",
            f"{duration[i]:.1f}", event[i], group[i], variant[i]] for i in range(n)])
print(f"{n} rows, {event.sum()} events, {n - event.sum()} censored ({100.0 * (n - event.sum()) / n:.0f}%), "
      f"time {duration.min():.1f} to {duration.max():.1f}")

# ---- Units and their readings ----

units_rng = np.random.default_rng(188)  # of their own: the rows above stay as they are
ids = range(1, 401)
measures, unit_risk, readings = make_units(units_rng, ids, units_rng.integers(3, 7, len(ids)))
unit_duration, unit_event = times_and_events(units_rng, unit_risk)
write_csv("units.csv", ["unit_id", "x1", "x2", "duration", "event"],
          [[unit, f"{a:.4f}", f"{b:.4f}", f"{time:.1f}", happened]
           for unit, (a, b), time, happened in zip(ids, measures, unit_duration, unit_event)])
write_csv("readings.csv", ["unit_id", "day", "reading"], readings)

new_ids = range(401, 441)
new_measures, _, new_readings = make_units(units_rng, new_ids, [3] * len(new_ids))
write_csv("new_units.csv", ["unit_id", "x1", "x2"],
          [[unit, f"{a:.4f}", f"{b:.4f}"] for unit, (a, b) in zip(new_ids, new_measures)])
write_csv("new_readings.csv", ["unit_id", "day", "reading"], new_readings)
print(f"{len(ids)} units ({unit_event.sum()} events) with {len(readings)} readings; "
      f"{len(new_ids)} new units with {len(new_readings)} readings")

# ---- The reference of time_to_event.csv ----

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
