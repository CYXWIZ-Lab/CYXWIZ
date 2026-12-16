#!/usr/bin/env python3
"""The PPO stability gate's judge (judge_rl_stability_gate.py) keeps the owner's reach rule:
the success rate is not below SB3's and the median reach of the successful seeds is inside
SB3's range; one seed outside the range is reported, not failing. Python only, no build.

    python test_judge_rl_stability_gate.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_rl_stability_gate as judge  # noqa: E402

FAILURES = []

# SB3's ten seeds on MuJoCo 3.17.0 (now the reference file's history): 9 of 10 reach 950,
# range 120,832-229,376
SB3_TEN = [161792, 120832, 135168, 120832, 200704, 126976, 120832, None, 229376, 124928]


def Check(condition: bool, what: str) -> None:
    print(f"{'ok  ' if condition else 'FAIL'} {what}")
    if not condition:
        FAILURES.append(what)


def Seeds(reaches: list) -> dict:
    return {seed: at for seed, at in enumerate(reaches, start=1)}


def ReachRule() -> None:
    # one seed (258,048) beyond SB3's latest, 9 of 10, median inside: passes, and the seed is reported
    one_out = judge.JudgeReach(Seeds([258048, 126976, 122880, None, 133120, 124928, 122880, 122880, 219136, 149504]),
                               SB3_TEN, 950.0)
    Check(one_out.passed, "one seed outside SB3's range passes when the rate and the median hold")
    Check(len(one_out.reported) == 1 and "seed 1" in one_out.reported[0] and "258,048" in one_out.reported[0] and
          "not failing" in one_out.reported[0], "the seed outside the range is reported")
    # 8 of 10 against SB3's 9 of 10: fails, whatever the reaches
    lower_rate = judge.JudgeReach(Seeds([126976, None, 122880, None, 133120, 124928, 122880, 122880, 219136, 149504]),
                                  SB3_TEN, 950.0)
    Check(not lower_rate.passed and "success rate below SB3's" in lower_rate.line,
          "a success rate below SB3's fails")
    # 10 of 10, but most seeds after SB3's latest: the median is outside the range and fails
    late = judge.JudgeReach(Seeds([258048, 260096, 240000, 250000, 245000, 126976, 239000, 241000, 255000, 122880]),
                            SB3_TEN, 950.0)
    Check(not late.passed and "median reach" in late.line and "outside" in late.line,
          "a median reach later than SB3's latest fails")
    # the range is both ends: a median before SB3's earliest is outside it too
    early = judge.JudgeReach(Seeds([60000] * 10), SB3_TEN, 950.0)
    Check(not early.passed, "a median reach before SB3's earliest is outside the range")
    # every seed inside: passes with nothing reported
    inside = judge.JudgeReach(Seeds([120832, 126976, 122880, None, 133120, 124928, 122880, 122880, 219136, 149504]),
                              SB3_TEN, 950.0)
    Check(inside.passed and not inside.reported, "every seed inside the range passes with no report")
    # a rate compared as a share: 3 of 3 against SB3's 9 of 10 is not lower
    Check(judge.JudgeReach(Seeds([130000, 140000, 150000]), SB3_TEN, 950.0).passed,
          "the success rate is a share, not a count")
    Check(not judge.JudgeReach(Seeds([None] * 10), SB3_TEN, 950.0).passed, "no seed reaching the target fails")
    Check(not judge.JudgeReach(Seeds([130000]), [None, None], 950.0).passed,
          "SB3 never reaching the target leaves no range: not a pass")


def Report(task: str, seed: int, reached, final: float, outcome: str = "Finished") -> dict:
    return {"task": task, "seed": seed, "learner": "PPO", "device": "cpu 0 (test)", "outcome": outcome,
            "reached_target_at": reached, "final_mean_return": final}


def Run(folder: Path, reference: Path, configs: Path) -> tuple:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = judge.main([str(folder), "--reference", str(reference), "--configs", str(configs)])
    return code, out.getvalue()


def CommandLine() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        reference = root / "reference"
        reference.mkdir()
        sb3 = {"versions": {"mujoco": "test"}, "columns": ["time/total_timesteps", "rollout/ep_rew_mean"], "tasks": [
            {"id": "InvertedPendulum-v5", "target": 950.0,
             "runs": [{"seed": s, "reached_target_at": a, "updates": [[300000, 960.0]]}
                      for s, a in Seeds(SB3_TEN).items()]},
            {"id": "HalfCheetah-v5", "target": 4800.0, "total_timesteps": 1000000,
             "runs": [{"seed": s, "reached_target_at": None, "updates": [[1000448, f]]}
                      for s, f in Seeds([2973.2, 4651.1, 4660.6]).items()]}]}
        (reference / "ppo_sb3_curves.json").write_text(json.dumps(sb3), encoding="utf-8")
        configs = root / "configs.json"
        configs.write_text(json.dumps({"configurations": {
            "ppo InvertedPendulum-v5": {"stops_at_return": 950.0},
            "ppo HalfCheetah-v5": {"stops_at_return": None}}}), encoding="utf-8")

        pendulum = root / "pendulum"
        pendulum.mkdir()
        for seed, at in Seeds([258048, None, 260096, 126976, 182272, 120832, 124928, 124928, 208896, None]).items():
            (pendulum / f"s{seed}.json").write_text(json.dumps(Report("InvertedPendulum-v5", seed, at, 955.0)),
                                                    encoding="utf-8")
        code, text = Run(pendulum, reference, configs)
        Check(code == 1 and "FAIL PPO InvertedPendulum-v5 cpu" in text,
              "the 2026-11-27 CPU seeds (8 of 10) fail on their rate")

        for seed in (2, 10):  # those two seeds reach it too: 10 of 10, median inside, two seeds reported
            (pendulum / f"s{seed}.json").write_text(json.dumps(Report("InvertedPendulum-v5", seed, 150000, 955.0)),
                                                    encoding="utf-8")
        code, text = Run(pendulum, reference, configs)
        Check(code == 0 and "PASS PPO InvertedPendulum-v5 cpu" in text and text.count("not failing") == 2,
              "the command line passes a group with two seeds outside the range, and reports both")

        (pendulum / "s10.json").write_text(json.dumps(Report("InvertedPendulum-v5", 10, None, 900.0, "Running")),
                                           encoding="utf-8")
        code, text = Run(pendulum, reference, configs)
        Check(code == 1 and "INCOMPLETE" in text, "a run still Running leaves the group incomplete")

        cheetah = root / "cheetah"
        cheetah.mkdir()
        for seed, final in Seeds([5136.2, 5269.7, 5000.6]).items():
            (cheetah / f"s{seed}.json").write_text(json.dumps(Report("HalfCheetah-v5", seed, None, final)),
                                                   encoding="utf-8")
        code, text = Run(cheetah, reference, configs)
        Check(code == 0 and "PASS PPO HalfCheetah-v5 cpu" in text, "a whole-budget task is judged by its final return")
        (cheetah / "s3.json").write_text(json.dumps(Report("HalfCheetah-v5", 3, None, 3000.0)), encoding="utf-8")
        code, text = Run(cheetah, reference, configs)
        Check(code == 1 and "FAIL PPO HalfCheetah-v5" in text, "a seed below 80 % of SB3's mean final return fails")
        (cheetah / "s3.json").write_text(json.dumps(Report("HalfCheetah-v5", 3, None, None, "Stopped")),
                                         encoding="utf-8")
        code, text = Run(cheetah, reference, configs)
        Check(code == 1 and "did not finish" in text and "Stopped" in text,
              "a stopped run fails its group and is named, not judged by its partial return")
        capped = dict(Report("HalfCheetah-v5", 3, None, 5100.0), total_timesteps=200000)
        (cheetah / "s3.json").write_text(json.dumps(capped), encoding="utf-8")
        code, text = Run(cheetah, reference, configs)
        Check(code == 1 and "smaller step budget" in text, "a run on a capped step budget fails its group")
        (cheetah / "s3.json").write_text(json.dumps(Report("HalfCheetah-v5", 3, None, 5100.0)), encoding="utf-8")
        (cheetah / "s3_again.json").write_text(json.dumps(Report("HalfCheetah-v5", 3, None, 5100.0)), encoding="utf-8")
        try:
            Run(cheetah, reference, configs)
            Check(False, "two reports for one seed are refused")
        except SystemExit as refused:
            Check("two reports" in str(refused), "two reports for one seed are refused")


def main() -> int:
    ReachRule()
    CommandLine()
    print(f"{len(FAILURES)} failed" if FAILURES else "all passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
