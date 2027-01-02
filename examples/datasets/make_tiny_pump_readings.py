#!/usr/bin/env python3
"""Writes tiny_pump_readings.csv: made-up readings of six sensors on one water
pump, for the example that finds odd rows (cyxgraph/odd_readings/).

2000 rows in the order of time. Two things that no sensor reads drive a healthy
pump: how fast it turns, and how warm the room is. Each reading follows from
those two, with a little noise of its own:

    current      ampere, what the motor draws
    flow         litres a minute
    pressure     bar at the outlet
    vibration    millimetres a second
    bearing      degrees of the bearing
    casing       degrees of the motor's casing

The first 1600 rows are all normal. Among the last 400 are 40 odd ones, in the
column `state`: one or two readings do not fit the others (a blocked outlet, a dry
bearing, a worn impeller, a stuck sensor). Every odd reading stays inside the
range the sensor has on normal rows, so that no limit on one sensor shows it.

There is no licence to follow but the repository's. The same file comes out on
every machine: a fixed seed and rounded numbers. Python 3.8 or later, nothing to
install:

    python examples/datasets/make_tiny_pump_readings.py [file]
"""

import csv
import random
import sys
from pathlib import Path

SEED = 222
ROWS, LAST, ODD = 2000, 400, 40
SENSORS = ("current", "flow", "pressure", "vibration", "bearing", "casing")
NOISE = {"current": 0.12, "flow": 1.5, "pressure": 0.04, "vibration": 0.05, "bearing": 0.7, "casing": 0.7}


def healthy(speed, room, rng):
    """What the sensors read at a speed between 0 and 1 in a room of `room` degrees."""
    true = {
        "current": 4.0 + 7.0 * speed ** 2,
        "flow": 40.0 + 110.0 * speed,
        "pressure": 1.2 + 2.6 * speed ** 2,
        "vibration": 0.8 + 1.7 * speed,
        "bearing": room + 12.0 + 22.0 * speed,
        "casing": room + 15.0 + 30.0 * speed ** 2,
    }
    return {name: value + rng.gauss(0.0, NOISE[name]) for name, value in true.items()}


def conditions(rng):
    return rng.random(), rng.uniform(14.0, 30.0)


def odd(kind, rng):
    """A row whose readings do not belong together."""
    speed, room = conditions(rng)
    row = healthy(speed, room, rng)
    other = healthy(*conditions(rng), rng)
    if kind == 0:  # the outlet is blocked: little flow, much pressure
        speed = rng.uniform(0.3, 0.9)
        row = healthy(speed, room, rng)
        row["flow"] -= rng.uniform(15.0, 40.0) * speed
        row["pressure"] += rng.uniform(0.3, 0.8)
    elif kind == 1:  # the bearing runs dry: warm and rough for its speed
        speed = rng.uniform(0.1, 0.6)
        row = healthy(speed, room, rng)
        row["bearing"] += rng.uniform(5.0, 10.0)
        row["vibration"] += rng.uniform(0.2, 0.6)
    elif kind == 2:  # the impeller is worn: the motor works, the water does not move
        speed = rng.uniform(0.4, 1.0)
        row = healthy(speed, room, rng)
        row["flow"] -= rng.uniform(15.0, 40.0)
        row["pressure"] -= rng.uniform(0.3, 0.7)
    else:  # one sensor is stuck on what it read at another time
        stuck = rng.choice(SENSORS)
        row[stuck] = other[stuck]
    return row


def main():
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("tiny_pump_readings.csv")
    rng = random.Random(SEED)
    rows = [(healthy(*conditions(rng), rng), "normal") for _ in range(ROWS)]
    ranges = {name: (min(r[name] for r, _ in rows), max(r[name] for r, _ in rows)) for name in SENSORS}
    for number, at in enumerate(sorted(rng.sample(range(ROWS - LAST, ROWS), ODD))):
        row = odd(number % 4, rng)
        while any(not ranges[name][0] < row[name] < ranges[name][1] for name in SENSORS):
            row = odd(number % 4, rng)
        rows[at] = (row, "odd")
    with open(target, "w", newline="\n", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow((*SENSORS, "state"))
        for row, state in rows:
            writer.writerow((*(f"{row[name]:.2f}" for name in SENSORS), state))
    print(f"wrote {target}: {ROWS} rows, {ODD} odd ones among the last {LAST}")


if __name__ == "__main__":
    main()
