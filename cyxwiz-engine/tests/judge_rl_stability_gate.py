#!/usr/bin/env python3
"""Judge the PPO stability gate: the Engine's runs against Stable-Baselines3's recorded runs.

cyxwiz-rl-stability-gate trains one task and seed per process and writes a report; this
judges a set of those reports, per task and device, against the runs SB3 recorded on the
same environments with the same settings (resources/rl_reference/ppo_sb3_curves.json):

    python judge_rl_stability_gate.py <report.json or folder> [...] [--reference <rl_reference folder>]

A task whose gate run stops at its target return (tests/data/rl_gate_configs.json,
"stops_at_return") is judged by when it reaches the target (CartPole-v1, InvertedPendulum-v5):
  - the success rate (the share of seeds whose mean return of the last 100 episodes reaches the
    target within the step budget) is not below SB3's;
  - the median step at which the successful seeds reach it is inside SB3's range (SB3's
    earliest to latest reach, both included).
  A single seed that reaches the target outside SB3's range is reported, not failing: at ten
  seeds which seeds are slow is noise (the owner's rule of 2026-12-09; the earlier rule, every
  seed inside SB3's range, failed on builds that learn alike).
A task whose gate run goes its whole budget (HalfCheetah-v5) is judged by its final mean return:
every seed's is at least 80 % of SB3's mean final return, and the seeds' mean is at least SB3's
lowest seed.

A group needs at least as many finished seeds as SB3 recorded for the task (ten for
InvertedPendulum). A report still "Running" (a run cut off) is not finished; a run that left its
expected compute path ("Wrong compute path: ..."), a run that failed or was stopped (any outcome but
"Finished"), and a run with a smaller step budget than SB3's (CYXWIZ_GATE_STEPS) fail their group. Prints one line per group (and
one per reported seed) and exits 1 when any group fails or is incomplete. Only the PPO gate is
judged here: SAC, TD3 and DQN reports are refused, their gates keep their own rules
(docs/usage/rl_training.md).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REFERENCE = HERE.parent / "resources" / "rl_reference"
GATE_CONFIGS = HERE / "data" / "rl_gate_configs.json"
FINAL_RETURN_FLOOR = 0.8  # of SB3's mean final return, for every seed of a whole-budget task


@dataclass
class Verdict:
    passed: bool
    line: str  # the group's verdict
    reported: list = field(default_factory=list)  # seeds outside SB3's range: said, not failing


def JudgeReach(ours: dict, theirs: list, target: float) -> Verdict:
    """ours: seed -> step that first reached the target (None: never); theirs: SB3's, per recorded seed."""
    our_hits = sorted(a for a in ours.values() if a is not None)
    their_hits = sorted(a for a in theirs if a is not None)
    rate = f"{len(our_hits)} of {len(ours)} reach {target:g} (SB3 {len(their_hits)} of {len(theirs)})"
    if not their_hits:
        return Verdict(False, f"{rate}; SB3 never reached it, so there is no range to judge by")
    low, high = their_hits[0], their_hits[-1]
    span = f"SB3's range {low:,}-{high:,}"
    # not below SB3's rate: ours / n_ours >= theirs / n_theirs, in whole numbers
    rate_ok = len(our_hits) * len(theirs) >= len(their_hits) * len(ours)
    if not our_hits:
        return Verdict(False, f"{rate}; no seed reached it, {span}")
    median = statistics.median(our_hits)
    median_ok = low <= median <= high
    reported = [f"seed {seed} reached it at {at:,}, outside {span} (reported, not failing)"
                for seed, at in sorted(ours.items()) if at is not None and not low <= at <= high]
    why = [] if rate_ok else ["success rate below SB3's"]
    why += [] if median_ok else [f"median reach {median:,.0f} outside {span}"]
    return Verdict(rate_ok and median_ok,
                   f"{rate}; median reach {median:,.0f}, {span}" + (f": {'; '.join(why)}" if why else ""),
                   reported)


def JudgeFinalReturn(ours: dict, theirs: list) -> Verdict:
    """ours: seed -> final mean return; theirs: SB3's final mean return per recorded seed."""
    floor = FINAL_RETURN_FLOOR * statistics.mean(theirs)
    mean = statistics.mean(ours.values())
    ok = min(ours.values()) >= floor and mean >= min(theirs)
    finals = ", ".join(f"{v:,.1f}" for _, v in sorted(ours.items()))
    return Verdict(ok, f"final mean return {finals} (mean {mean:,.1f}); every seed at least {floor:,.1f} "
                       f"(80 % of SB3's mean) and the mean at least SB3's lowest {min(theirs):,.1f}")


def ReadReports(paths: list) -> list:
    reports = []
    for path in paths:
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        for file in files:
            report = json.loads(file.read_text(encoding="utf-8"))
            if isinstance(report, dict) and "task" in report and "seed" in report and "learner" in report:
                reports.append(report)
    return reports


def DeviceKind(report: dict) -> str:
    """The device the run trained on, by kind: "cpu 0 (...)" -> "cpu" """
    device = str(report.get("device") or "?")
    return device.split()[0].lower() if device.split() else "?"


def SB3Task(reference: dict, task: str) -> dict:
    for entry in reference["tasks"]:
        if entry["id"] == task:
            return entry
    raise SystemExit(f"ppo_sb3_curves.json records no task {task}")


def Judge(reports: list, reference: dict, configs: dict) -> int:
    """Prints a verdict per (task, device) and returns the number of groups that fail or are incomplete."""
    groups = {}
    for report in reports:
        if str(report["learner"]).upper() != "PPO":
            raise SystemExit(f"{report['learner']} report ({report['task']} seed {report['seed']}): only the PPO "
                             "gate is judged here")
        group = groups.setdefault((report["task"], DeviceKind(report)), {})
        seed = int(report["seed"])
        if seed in group:
            raise SystemExit(f"two reports for PPO {report['task']} {DeviceKind(report)} seed {seed}: "
                             "judge one report per seed")
        group[seed] = report
    failed = 0
    return_column = reference["columns"].index("rollout/ep_rew_mean")
    for (task, device), runs in sorted(groups.items()):
        label = f"PPO {task} {device}"
        config = configs.get(f"ppo {task}")
        if config is None:
            raise SystemExit(f"{label}: tests/data/rl_gate_configs.json has no PPO gate task {task}")
        sb3 = SB3Task(reference, task)
        finished = {s: r for s, r in runs.items() if r.get("outcome") != "Running"}
        if len(finished) < len(sb3["runs"]):
            print(f"INCOMPLETE {label}: {len(finished)} finished seeds, SB3 recorded {len(sb3['runs'])}")
            failed += 1
            continue
        off_path = sorted(s for s, r in finished.items() if str(r.get("outcome", "")).startswith("Wrong compute path"))
        if off_path:
            print(f"FAIL {label}: seeds {off_path} left their expected compute path "
                  f"({finished[off_path[0]]['outcome']})")
            failed += 1
            continue
        not_done = sorted(s for s, r in finished.items() if r.get("outcome") != "Finished")
        if not_done:
            print(f"FAIL {label}: seeds {not_done} did not finish "
                  f"({'; '.join(str(finished[s].get('outcome')) for s in not_done)})")
            failed += 1
            continue
        short = sorted(s for s, r in finished.items()
                       if r.get("total_timesteps") is not None and sb3.get("total_timesteps") is not None
                       and int(r["total_timesteps"]) < int(sb3["total_timesteps"]))
        if short:
            print(f"FAIL {label}: seeds {short} ran a smaller step budget than SB3's "
                  f"{int(sb3['total_timesteps']):,}")
            failed += 1
            continue
        if config.get("stops_at_return") is not None:
            verdict = JudgeReach({s: r.get("reached_target_at") for s, r in finished.items()},
                                 [run["reached_target_at"] for run in sb3["runs"]], float(sb3["target"]))
        else:
            verdict = JudgeFinalReturn({s: float(r["final_mean_return"]) for s, r in finished.items()},
                                       [float(run["updates"][-1][return_column]) for run in sb3["runs"]])
        print(f"{'PASS' if verdict.passed else 'FAIL'} {label}: {verdict.line}")
        for line in verdict.reported:
            print(f"     {line}")
        failed += 0 if verdict.passed else 1
    return failed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("reports", type=Path, nargs="+", help="gate reports, or folders of them")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="the folder of ppo_sb3_curves.json (default: the Engine's resources/rl_reference)")
    parser.add_argument("--configs", type=Path, default=GATE_CONFIGS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    reports = ReadReports(args.reports)
    if not reports:
        raise SystemExit("no gate reports found")
    reference = json.loads((args.reference / "ppo_sb3_curves.json").read_text(encoding="utf-8"))
    configs = json.loads(args.configs.read_text(encoding="utf-8"))["configurations"]
    print(f"SB3 reference: {', '.join(f'{k} {v}' for k, v in reference.get('versions', {}).items())}")
    return 1 if Judge(reports, reference, configs) else 0


if __name__ == "__main__":
    sys.exit(main())
