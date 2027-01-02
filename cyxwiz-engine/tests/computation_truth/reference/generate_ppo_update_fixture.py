#!/usr/bin/env python3
"""Whole updates of a real Stable-Baselines3 PPO, for PpoTrainer.

A tiny PPO (3 observations; 2 actions, or one choice of 3; a policy and a
value network of one hidden layer of 8 with Tanh each; 2 copies, rollouts of 6
steps) runs its own PPO.learn. Its environment shows recorded observations and
pays recorded rewards whatever is done, and the shuffles of its rollout buffer
(numpy.random.permutation) are pinned to recorded orders. Everything between
is SB3's: the actions it draws, the values, the worth of an episode cut by a
time limit, GAE, the learning rate it sets and the update. The fixture keeps
the starting weights and, for each update, the rollout as SB3's buffer holds
it, the orders, and SB3's weights, learning rate, count of optimizer steps and
logged numbers after, so a test can give PpoTrainer the same rollout and orders
and check the whole update, and can check the steps before it on the way (old
values and log-probabilities from the networks, advantages and returns from
the rewards, dones and last values).

The cases:
  constant         a constant learning rate, two updates
  linear           the learning rate times the progress left, three updates;
                   the last one trains at rate 0
  linear_to_final  a linear rate that ends above 0, two updates
  target_kl        the KL passes 1.5 times the target inside an epoch
  choice           a choice policy, one update: a clipped value, a gradient
                   clip that only some minibatches reach, and a short last
                   minibatch

How to read it: a table of a rollout is [steps, copies, ...], and an order
lists its rows as step * copies + copy. (SB3's buffer puts copy after copy; the
orders are turned into its indices on the way in.) Every order an update could
use is there; epochs_run says how many it used. "rewards" already hold gamma
times the value of the final observation where a time limit cut an episode;
"cut" has what was paid and that observation. crossing_minibatch counts the
update's minibatches from 0: SB3 works its losses out, which are in the logged
means, and does not step it. SB3 logs approx_kl as the mean of the last epoch's
minibatches only, where the losses and the clip fraction are means over all of
the update's, so minibatches.approx_kl keeps one a minibatch. The first and
final learning rates are powers of two, the same in Float32 and Float64.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

SCHEMA_VERSION = 1
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "ppo_update_sb3.json"
OBS, ACT, CHOICES, HIDDEN, COPIES, STEPS = 3, 2, 3, 8, 2, 6
ROWS = STEPS * COPIES

# How episodes end, by (step of the run, copy): in the middle of a rollout and at its last step, both ways
ENDS = {(2, 0): "terminated", (3, 1): "truncated", (7, 0): "truncated", (11, 1): "terminated",
        (14, 1): "terminated", (17, 0): "truncated"}

# Under the names of the Engine's PPO settings; clip_range_vf 0: the value is not clipped, target_kl 0: no target
SETTINGS = {"batch_size": 4, "n_epochs": 2, "learning_rate": 2.0**-7, "rate_schedule": "constant", "final_rate": 0.0,
            "adam_epsilon": 1e-5, "gamma": 0.99, "gae_lambda": 0.95, "max_grad_norm": 0.5, "clip_range": 0.2,
            "clip_range_vf": 0.0, "ent_coef": 0.01, "vf_coef": 0.5, "normalize_advantage": True, "target_kl": 0.0}
CASES = [
    {"name": "constant", "policy": "gaussian", "updates": 2},
    {"name": "linear", "policy": "gaussian", "updates": 3, "rate_schedule": "linear"},
    {"name": "linear_to_final", "policy": "gaussian", "updates": 2, "rate_schedule": "linear", "final_rate": 2.0**-9},
    {"name": "target_kl", "policy": "gaussian", "updates": 1, "n_epochs": 4, "target_kl": 0.01},
    {"name": "choice", "policy": "choice", "updates": 1, "batch_size": 5, "learning_rate": 2.0**-6,
     "clip_range_vf": 0.1, "max_grad_norm": 1.1},
]


class Scripted(gym.Env):
    """One copy: the recorded observations and rewards, whatever the action."""

    observation_space = gym.spaces.Box(-10.0, 10.0, (OBS,), np.float32)

    def __init__(self, script: dict[str, np.ndarray], copy: int, action_space: gym.Space):
        self.script, self.copy, self.action_space, self.at = script, copy, action_space, 0

    def reset(self, *, seed=None, options=None):
        return self.script["observations"][self.at, self.copy], {}

    def step(self, action):
        step, self.at = self.at, self.at + 1
        end = ENDS.get((step, self.copy))
        seen = self.script["final_observations"][step] if end else self.script["observations"][self.at]
        return (seen[self.copy], float(self.script["rewards"][step, self.copy]), end == "terminated",
                end == "truncated", {})


def tensor_fixture(values: Any) -> dict[str, Any]:
    value = torch.as_tensor(values).detach().cpu().contiguous().float()
    return {"shape": list(value.shape), "values": value.reshape(-1).tolist()}


def weights(model: PPO) -> dict[str, Any]:
    """SB3's parameters under the Engine's names: policy and value layer0 / layer2, log_std."""
    p = dict(model.policy.named_parameters())
    out = {}
    for name, hidden, head in (("policy", "mlp_extractor.policy_net.0", "action_net"),
                               ("value", "mlp_extractor.value_net.0", "value_net")):
        for layer, source in (("layer0", hidden), ("layer2", head)):
            out[f"{name}.{layer}.weight"] = p.pop(f"{source}.weight")
            out[f"{name}.{layer}.bias"] = p.pop(f"{source}.bias")
    if "log_std" in p:
        out["log_std"] = p.pop("log_std")
    assert not p, "every parameter of SB3's policy is in the fixture"
    return {k: tensor_fixture(v) for k, v in out.items()}


def adam_steps(model: PPO) -> int:
    """How many steps SB3's optimizer has taken, by its own count (the same for every parameter)."""
    counts = {int(state["step"]) for state in model.policy.optimizer.state.values()}
    assert len(counts) <= 1, "one optimizer steps every parameter"
    return counts.pop() if counts else 0


def run(case: dict[str, Any], seed: int) -> dict[str, Any]:
    s = SETTINGS | {k: v for k, v in case.items() if k in SETTINGS}
    gaussian, updates = case["policy"] == "gaussian", case["updates"]
    total = updates * ROWS  # a whole number of rollouts: the progress left is 0 at the last update
    generator = torch.Generator().manual_seed(seed)
    script = {"observations": torch.randn(total // COPIES + 1, COPIES, OBS, generator=generator).numpy(),
              "final_observations": torch.randn(total // COPIES, COPIES, OBS, generator=generator).numpy(),
              "rewards": torch.randn(total // COPIES, COPIES, generator=generator).numpy()}
    orders = [[torch.randperm(ROWS, generator=generator).numpy() for _ in range(s["n_epochs"])] for _ in range(updates)]

    first, final = s["learning_rate"], s["final_rate"]
    rate = first if s["rate_schedule"] == "constant" else lambda progress: final + (first - final) * progress
    space = gym.spaces.Box(-1.0, 1.0, (ACT,), np.float32) if gaussian else gym.spaces.Discrete(CHOICES)
    model = PPO("MlpPolicy", DummyVecEnv([lambda c=c: Scripted(script, c, space) for c in range(COPIES)]),
                learning_rate=rate, n_steps=STEPS, batch_size=s["batch_size"], n_epochs=s["n_epochs"],
                gamma=s["gamma"], gae_lambda=s["gae_lambda"], clip_range=s["clip_range"],
                clip_range_vf=s["clip_range_vf"] or None, normalize_advantage=s["normalize_advantage"],
                ent_coef=s["ent_coef"], vf_coef=s["vf_coef"], max_grad_norm=s["max_grad_norm"],
                target_kl=s["target_kl"] or None,
                policy_kwargs=dict(net_arch=dict(pi=[HIDDEN], vf=[HIDDEN]), optimizer_kwargs=dict(eps=s["adam_epsilon"])),
                device="cpu", seed=3)
    model.set_logger(configure(None, []))
    buffer, policy = model.rollout_buffer, model.policy
    before, records = weights(model), []

    # What an update does, seen from outside: its orders, and each minibatch's rows, KL and gradient norm
    pending: list[np.ndarray] = []
    used: list[np.ndarray] = []
    batches: list[Any] = []
    kls: list[np.ndarray] = []
    norms: list[float] = []
    last: dict[str, Any] = {}
    real_permutation, real_clip = np.random.permutation, torch.nn.utils.clip_grad_norm_
    real_samples, real_evaluate = buffer._get_samples, policy.evaluate_actions
    real_gae, real_train = buffer.compute_returns_and_advantage, model.train

    def pinned_permutation(count):
        assert count == ROWS
        order = pending.pop(0)
        return order % COPIES * STEPS + order // COPIES

    def seen_samples(indices, env=None):
        used.append(indices % STEPS * COPIES + indices // STEPS)
        batches.append(real_samples(indices, env))
        return batches[-1]

    def seen_evaluate(observations, actions):
        values, log_prob, entropy = real_evaluate(observations, actions)
        with torch.no_grad():
            log_ratio = log_prob - batches[-1].old_log_prob
            kls.append(torch.mean((torch.exp(log_ratio) - 1) - log_ratio).numpy())
            # No row sits on an edge of a clip, where rounding would choose the gradient
            edges = [(torch.exp(log_ratio) - 1).abs() - s["clip_range"]]
            if s["clip_range_vf"]:
                edges.append((values.flatten() - batches[-1].old_values).abs() - s["clip_range_vf"])
            assert min(float(e.abs().min()) for e in edges) > 1e-4, "a row on the edge of a clip"
        return values, log_prob, entropy

    def seen_clip(parameters, max_norm):
        norms.append(float(real_clip(parameters, max_norm)))
        return norms[-1]

    def seen_gae(last_values, dones):
        last.update(values=last_values.flatten().clone(), dones=dones.copy())
        real_gae(last_values=last_values, dones=dones)

    def seen_train():
        update, start = len(records), len(records) * STEPS
        dones = np.concatenate([buffer.episode_starts[1:], last["dones"][None].astype(np.float32)])
        rollout = {"observations": buffer.observations, "actions": buffer.actions, "rewards": buffer.rewards,
                   "dones": dones, "old_values": buffer.values, "old_log_prob": buffer.log_probs,
                   "last_observations": model._last_obs, "last_values": last["values"],
                   "advantages": buffer.advantages, "returns": buffer.returns}
        rollout = {k: tensor_fixture(v) for k, v in rollout.items()}
        cut = [{"step": t - start, "copy": c, "paid": float(script["rewards"][t, c]),
                "final_observation": tensor_fixture(script["final_observations"][t, c])}
               for (t, c), end in ENDS.items() if end == "truncated" and start <= t < start + STEPS]
        for seen in (used, batches, kls, norms):
            seen.clear()
        pending[:] = orders[update]
        steps_before, n_updates_before = adam_steps(model), model._n_updates

        real_train()

        steps, epochs = adam_steps(model) - steps_before, model._n_updates - n_updates_before
        learning_rate = model.policy.optimizer.param_groups[0]["lr"]
        logged = {k.split("/")[-1]: float(v) for k, v in model.logger.name_to_value.items() if k.startswith("train/")}
        per_epoch = -(-ROWS // s["batch_size"])
        given = np.concatenate(orders[update])
        assert np.array_equal(np.concatenate(used), given[:sum(map(len, used))]), "SB3 took the pinned orders"
        assert steps == len(norms) and logged["learning_rate"] == learning_rate
        assert logged["approx_kl"] == float(np.mean(kls[(epochs - 1) * per_epoch:])), "the last epoch's mean"
        crossed = None
        if len(kls) > steps:  # the minibatch that ended the update: looked at, not stepped
            crossed = len(kls) - 1
            assert steps == crossed and kls[crossed] > 1.5 * s["target_kl"] and len(pending) == s["n_epochs"] - epochs
        else:
            assert len(kls) == s["n_epochs"] * per_epoch and not pending
        records.append({
            "timesteps": int(model.num_timesteps), "rollout": rollout, "cut": cut,
            "orders": [order.tolist() for order in orders[update]],
            "learning_rate": learning_rate, "optimizer_steps": steps, "epochs_run": epochs,
            "crossing_minibatch": crossed,
            "minibatches": {"approx_kl": [float(kl) for kl in kls], "grad_norm": list(norms)},
            "after": weights(model), "logged": logged})

    buffer._get_samples, policy.evaluate_actions = seen_samples, seen_evaluate
    buffer.compute_returns_and_advantage, model.train = seen_gae, seen_train
    np.random.permutation, torch.nn.utils.clip_grad_norm_ = pinned_permutation, seen_clip
    try:
        model.learn(total_timesteps=total, log_interval=None)
    finally:
        np.random.permutation, torch.nn.utils.clip_grad_norm_ = real_permutation, real_clip
    assert len(records) == updates
    if s["rate_schedule"] == "linear":
        assert records[-1]["learning_rate"] == final, "the last update trains at the final rate"
    if s["rate_schedule"] == "linear" and final == 0.0:
        assert records[-1]["after"] == records[-2]["after"] and records[-1]["optimizer_steps"] > 0, "steps of size 0"

    settings = {"observations": OBS, "actions": ACT if gaussian else 1, "choices": 0 if gaussian else CHOICES,
                "hidden": HIDDEN, "copies": COPIES, "n_steps": STEPS, "total_timesteps": total} | s
    return {"name": case["name"], "policy": case["policy"], "settings": settings, "before": before, "updates": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output = parser.parse_args().output

    torch.set_num_threads(1)
    fixture = {
        "schema_version": SCHEMA_VERSION,
        "generator": "cyxwiz-engine/tests/computation_truth/reference/generate_ppo_update_fixture.py",
        "torch_version": torch.__version__,
        "reference": f"stable_baselines3 {stable_baselines3.__version__} PPO.learn",
        "cases": [run(case, 920 + k) for k, case in enumerate(CASES)],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # A list of numbers takes one line: with a line for each number the file is twice the size
    text = re.sub(r"\[\s+([-+.\de,\s]+?)\s+\]", lambda m: f"[{' '.join(m[1].split())}]", json.dumps(fixture, indent=1))
    assert json.loads(text) == fixture
    output.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {output}")
    for case in fixture["cases"]:
        for k, update in enumerate(case["updates"]):
            print(f"{case['name']} update {k + 1}: rate {update['learning_rate']}, {update['optimizer_steps']} steps, "
                  f"{update['epochs_run']} epochs, crossing minibatch {update['crossing_minibatch']}, "
                  f"logged {update['logged']}")


if __name__ == "__main__":
    main()
