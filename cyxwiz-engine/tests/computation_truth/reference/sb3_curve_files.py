"""The reference-curve files of generate_ppo_sb3_curves.py and the off-policy generators (SAC, TD3, DQN):
read, merge one
run's tasks and seeds over a file, and write it with one row per line (resources/rl_reference/*.json).

A file records the library versions its runs were made with ("versions"). Runs of other versions are
never merged into it: a re-recording replaces the whole file (--merge ... --supersede), and the runs it
replaces stay in the file's "history" as a summary (versions, and per task and seed the step that first
reached the target and the final mean return), so earlier numbers are never lost."""

from __future__ import annotations

import datetime
import json
import math
from pathlib import Path


def Short(value):
    """Five significant digits; None (JSON null) for a value not logged yet (NaN)."""
    value = float(value)
    return float(f"{value:.5g}") if math.isfinite(value) else None


def Read(path):
    """A report written by WriteReport, or None when there is none."""
    if not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def Merge(old, new, order):
    """`new` over `old`: its tasks replace the same seeds of the same task, the rest stays; tasks sorted by
    `order` (task ids). Refuses runs of another SB3 or another library version, or a task recorded under
    other settings: a reference mixing them would not be any one run's curve."""
    if old is None:
        return new
    if old.get("versions") != new.get("versions"):
        raise ValueError(f"cannot merge runs of {new.get('versions')} into a file of {old.get('versions')}; "
                         "record every task and seed again and replace the file with --supersede")
    tasks = {t["id"]: t for t in old["tasks"]}
    for task in new["tasks"]:
        if task["id"] in tasks:
            settings = {k: v for k, v in task.items() if k != "runs"}
            recorded = {k: v for k, v in tasks[task["id"]].items() if k != "runs"}
            if settings != recorded:
                raise ValueError(f"{task['id']}: the new runs' settings {settings} differ from the recorded "
                                 f"{recorded}; record all its seeds again under the new settings")
            kept = [r for r in tasks[task["id"]]["runs"] if r["seed"] not in {n["seed"] for n in task["runs"]}]
            task = dict(task, runs=sorted(kept + task["runs"], key=lambda r: r["seed"]))
        tasks[task["id"]] = task
    merged = dict(new, tasks=sorted(tasks.values(), key=lambda t: order.index(t["id"]) if t["id"] in order else 99))
    if "history" in old:
        merged["history"] = old["history"]
    return merged


def Summary(report, replaced_on):
    """What a history entry keeps of a replaced report: its versions and, per task and seed, the step that
    first reached the target (null: never) and the final mean return (the last row's)."""
    return {"versions": report.get("versions"), "replaced_on": replaced_on,
            "tasks": [{"id": task["id"], "target": task.get("target"),
                       "runs": [{"seed": run["seed"], "reached_target_at": run.get("reached_target_at"),
                                 "final_mean_return": run["updates"][-1][1] if run["updates"] else None}
                                for run in task["runs"]]}
                      for task in report["tasks"]]}


def Supersede(old, new, replaced_on=None):
    """`new`, a re-recording on other library versions, in place of `old`, whose runs move into the
    history. Refuses a `new` that misses a task or seed `old` holds: the file would lose a reference."""
    if old is None:
        return new
    held = {(t["id"], r["seed"]) for t in new["tasks"] for r in t["runs"]}
    missing = sorted({(t["id"], r["seed"]) for t in old["tasks"] for r in t["runs"]} - held)
    if missing:
        raise ValueError(f"the re-recording misses {missing}: record every task and seed the file holds")
    if old.get("versions") == new.get("versions"):
        raise ValueError("the runs have the file's own versions: merge them (--merge without --supersede)")
    replaced_on = replaced_on or datetime.date.today().isoformat()
    return dict(new, history=old.get("history", []) + [Summary(old, replaced_on)])


def MergeCommand(output, parts, order, supersede):
    """--merge: the part files into `output`. With `supersede`, the parts are a re-recording on other
    versions: they replace the file, whose runs move into its history."""
    report = None if supersede else Read(output)
    for part in parts:
        report = Merge(report, Read(part), order)
    if supersede:
        report = Supersede(Read(output), report)
    WriteReport(output, report)
    print(f"{'replaced' if supersede else 'merged'} {len(parts)} part(s) into {output}")


def WriteReport(path, report):
    """JSON with one row per line; a value not logged yet is null (strict JSON, as the Engine reads it)."""
    rows = {}
    for task in report["tasks"]:
        for run in task["runs"]:
            token = f"@rows{len(rows)}@"
            rows[token] = [[None if isinstance(v, float) and not math.isfinite(v) else v for v in r]
                           for r in run["updates"]]
            run["updates"] = token
    text = json.dumps(report, indent=1, allow_nan=False)
    for token, updates in rows.items():
        text = text.replace(json.dumps(token),
                            "[\n" + ",\n".join(json.dumps(r, allow_nan=False) for r in updates) + "]")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
