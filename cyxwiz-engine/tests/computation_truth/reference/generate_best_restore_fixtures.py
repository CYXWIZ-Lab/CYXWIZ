"""The restored best checkpoint continues as PyTorch's (TOFIX242 2.6d, TRN-20).

A run keeps the best epoch's weights and optimizer state; at the end it puts
them back. PyTorch's equivalent: save the model's and the optimizer's
state_dict at the best step, train on, then load_state_dict both and take one
more step. This writes, per optimizer (Adam, SGD with momentum), a float32
layer (a weight of 12 and a bias of 3 values, a Linear(4, 3)), a gradient
stream of STEPS steps, the best step, the optimizer's state at it (exp_avg,
exp_avg_sq, step / momentum_buffer), the parameters after the last step, and
the parameters after one more step from the restored best with the extra
gradients. The Engine's test (test_training_checkpoint) saves its model and
optimizer at the best step as a best checkpoint, trains on, restores the
checkpoint into a new model and optimizer and takes the same step: the
parameters must agree within the optimizer fixture's float32 tolerance.

Run with Python 3.12 and torch (CPU):
    py -3.12 generate_best_restore_fixtures.py
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

SCHEMA_VERSION = 1
SEED = 2026
STEPS = 6
BEST_STEP = 3
SHAPES = {"weight": (3, 4), "bias": (3,)}
TOLERANCE = {"atol": 2.0e-6, "rtol": 2.0e-5}
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "fixtures" / "best_restore_pytorch.json"

OPTIMIZERS = {
    "adam": (lambda p, h: torch.optim.Adam(p, lr=h["learning_rate"], betas=(h["beta1"], h["beta2"]), eps=h["epsilon"],
                                           foreach=False),
             {"learning_rate": 0.05, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8}),
    "sgd_momentum": (lambda p, h: torch.optim.SGD(p, lr=h["learning_rate"], momentum=h["momentum"], foreach=False),
                     {"learning_rate": 0.1, "momentum": 0.9}),
}


def values(tensor: torch.Tensor) -> list[float]:
    return tensor.detach().cpu().contiguous().reshape(-1).tolist()


def draw(shape, generator) -> torch.Tensor:
    return (torch.rand(shape, generator=generator, dtype=torch.float64) * 2.0 - 1.0).to(torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    generator = torch.Generator().manual_seed(SEED)
    initial = {name: draw(shape, generator) for name, shape in SHAPES.items()}
    gradients = [{name: draw(shape, generator) for name, shape in SHAPES.items()} for _ in range(STEPS)]
    extra = {name: draw(shape, generator) for name, shape in SHAPES.items()}
    names = list(SHAPES)

    cases = []
    for name, (factory, hyperparameters) in OPTIMIZERS.items():
        params = {n: torch.nn.Parameter(initial[n].clone()) for n in names}
        optimizer = factory([params[n] for n in names], hyperparameters)
        best_params = None
        best_state = None
        recorded = None
        for step in range(1, STEPS + 1):
            optimizer.zero_grad()
            for n in names:
                params[n].grad = gradients[step - 1][n].clone()
            optimizer.step()
            if step == BEST_STEP:
                best_params = {n: params[n].detach().clone() for n in names}
                best_state = copy.deepcopy(optimizer.state_dict())
                # Recorded now: load_state_dict below shares these tensors
                # with the restored optimizer, whose step changes them.
                recorded = {}
                for index, n in enumerate(names):
                    state = best_state["state"][index]
                    entry = {}
                    for key in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
                        if key in state and state[key] is not None:
                            entry[key] = values(state[key])
                    if "step" in state:
                        entry["step"] = int(state["step"])
                    recorded[n] = entry
        last = {n: params[n].detach().clone() for n in names}

        # The restore: a model and an optimizer of the same run load the best
        # step's state, then take one more step.
        restored = {n: torch.nn.Parameter(torch.zeros(SHAPES[n], dtype=torch.float32)) for n in names}
        restored_optimizer = factory([restored[n] for n in names], hyperparameters)
        with torch.no_grad():
            for n in names:
                restored[n].copy_(best_params[n])
        restored_optimizer.load_state_dict(best_state)
        restored_optimizer.zero_grad()
        for n in names:
            restored[n].grad = extra[n].clone()
        restored_optimizer.step()

        cases.append({
            "name": name,
            "optimizer": name,
            "hyperparameters": hyperparameters,
            "best_step": BEST_STEP,
            "best_parameters": {n: values(best_params[n]) for n in names},
            "best_state": recorded,
            "last_parameters": {n: values(last[n]) for n in names},
            "after_restore_step": {n: values(restored[n].detach()) for n in names},
        })

    fixture = {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_best_restore_fixtures.py",
        "torch_version": torch.__version__,
        "seed": SEED,
        "steps": STEPS,
        "shapes": {n: list(shape) for n, shape in SHAPES.items()},
        "tolerance": TOLERANCE,
        "initial_parameters": {n: values(initial[n]) for n in names},
        "gradients": [{n: values(g[n]) for n in names} for g in gradients],
        "extra_gradients": {n: values(extra[n]) for n in names},
        "cases": cases,
    }
    args.output.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
