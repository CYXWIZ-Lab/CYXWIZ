"""A run resumed from a checkpoint continues as PyTorch's own resume does (TOFIX242 2.6g).

PyTorch resumes a run by saving the model's, the optimizer's and the learning
rate scheduler's state_dict and loading them into new ones. This writes, for
two optimizer / scheduler pairs (Adam with ReduceLROnPlateau, stepped each
epoch on a validation loss; SGD with momentum and OneCycleLR, stepped each
optimizer step), a float32 Linear(4, 3) (a weight of 12 and a bias of 3
values), a fixed gradient stream of EPOCHS x STEPS_PER_EPOCH steps and a
validation loss per epoch:
  - the run straight through: the parameters and the learning rate after every
    step and every epoch;
  - for each k in 1 .. EPOCHS - 1, the state saved at the end of epoch k
    (exp_avg, exp_avg_sq, step / momentum_buffer per parameter; the
    scheduler's last_epoch and _last_lr, and ReduceLROnPlateau's best,
    num_bad_epochs and cooldown_counter) and the run resumed from it with new
    parameters, optimizer and scheduler after load_state_dict: its parameters
    and learning rate after every later step (the generator checks they are
    the straight run's, bit for bit: PyTorch's own resume is exact).
The Engine's test (test_oracle_resume) runs the same steps through its
optimizers and TrainingSchedulerController, saves a checkpoint v2 at the end of
epoch k (SaveTrainingCheckpoint), restores it into a new model, optimizer and
controller (OpenCheckpoint, LoadTrainingState, the scheduler's state) and
continues: the state at k and every later step must agree within the optimizer
fixture's float32 tolerance, and the resumed run must be its own straight run
bit for bit (CPU).

The Engine's ReduceLROnPlateau compares with an absolute threshold, so torch's
runs with threshold_mode="abs"; its OneCycleLR anneals with cosine and does not
cycle the momentum, as torch's with cycle_momentum=False.

Run with Python 3.12 and torch (CPU):
    py -3.12 generate_resume_fixtures.py
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

SCHEMA_VERSION = 1
SEED = 2027
EPOCHS = 4
STEPS_PER_EPOCH = 3
SHAPES = {"weight": (3, 4), "bias": (3,)}
# Better, better, worse, worse: with patience 1 the plateau halves the rate
# after epoch 4's second non-improving epoch. The one-cycle schedule spans one
# step more than the run takes, so every rate the run reads is on the cycle.
VALIDATION_LOSSES = [1.0, 0.9, 0.95, 0.97]
TOLERANCE = {"atol": 2.0e-6, "rtol": 2.0e-5}
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "fixtures" / "resume_pytorch.json"

CASES = {
    "adam_plateau": {
        "optimizer": "adam",
        "hyperparameters": {"learning_rate": 0.05, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8},
        "scheduler": "ReduceLROnPlateau",
        "scheduler_parameters": {"factor": 0.5, "patience": 1, "threshold": 1e-4, "min_lr": 1e-8},
    },
    "sgd_one_cycle": {
        "optimizer": "sgd",
        "hyperparameters": {"learning_rate": 0.1, "momentum": 0.9},
        "scheduler": "OneCycleLR",
        "scheduler_parameters": {"max_lr": 0.1, "total_steps": EPOCHS * STEPS_PER_EPOCH + 1, "pct_start": 0.3,
                                 "div_factor": 25.0, "final_div_factor": 10000.0},
    },
}


def values(tensor: torch.Tensor) -> list[float]:
    return tensor.detach().cpu().contiguous().reshape(-1).tolist()


def draw(shape, generator) -> torch.Tensor:
    return (torch.rand(shape, generator=generator, dtype=torch.float64) * 2.0 - 1.0).to(torch.float32)


def make(case: dict, initial: dict[str, torch.Tensor]):
    names = list(SHAPES)
    params = {n: torch.nn.Parameter(initial[n].clone()) for n in names}
    h = case["hyperparameters"]
    if case["optimizer"] == "adam":
        optimizer = torch.optim.Adam([params[n] for n in names], lr=h["learning_rate"], betas=(h["beta1"], h["beta2"]),
                                     eps=h["epsilon"], foreach=False)
    else:
        optimizer = torch.optim.SGD([params[n] for n in names], lr=h["learning_rate"], momentum=h["momentum"],
                                    foreach=False)
    s = case["scheduler_parameters"]
    if case["scheduler"] == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=s["factor"],
                                                               patience=s["patience"], threshold=s["threshold"],
                                                               threshold_mode="abs", cooldown=0, min_lr=s["min_lr"])
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=s["max_lr"], total_steps=s["total_steps"],
                                                        pct_start=s["pct_start"], anneal_strategy="cos",
                                                        cycle_momentum=False, div_factor=s["div_factor"],
                                                        final_div_factor=s["final_div_factor"])
    return params, optimizer, scheduler


def lr_of(optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def run(case, params, optimizer, scheduler, gradients, first_epoch, on_epoch=None):
    """Epochs first_epoch .. EPOCHS; per step the parameters and the rate after it."""
    names = list(SHAPES)
    steps = []
    for epoch in range(first_epoch, EPOCHS + 1):
        for b in range(STEPS_PER_EPOCH):
            index = (epoch - 1) * STEPS_PER_EPOCH + b
            optimizer.zero_grad()
            for n in names:
                params[n].grad = gradients[index][n].clone()
            optimizer.step()
            if case["scheduler"] == "OneCycleLR":
                scheduler.step()
            steps.append({"epoch": epoch, "step": index + 1, "learning_rate": lr_of(optimizer),
                          "parameters": {n: values(params[n]) for n in names}})
        if case["scheduler"] == "ReduceLROnPlateau":
            scheduler.step(VALIDATION_LOSSES[epoch - 1])
            steps[-1]["learning_rate_after_epoch"] = lr_of(optimizer)
        if on_epoch:
            on_epoch(epoch)
    return steps


def state_at(case, params, optimizer, scheduler) -> dict:
    names = list(SHAPES)
    saved = optimizer.state_dict()
    out = {"parameters": {}, "optimizer": {}, "learning_rate": lr_of(optimizer)}
    for index, n in enumerate(names):
        out["parameters"][n] = values(params[n])
        state = saved["state"].get(index, {})
        entry = {}
        for key in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
            if key in state and state[key] is not None:
                entry[key] = values(state[key])
        if "step" in state:
            entry["step"] = int(state["step"])
        out["optimizer"][n] = entry
    s = scheduler.state_dict()
    scheduler_state = {"last_epoch": int(s["last_epoch"]), "last_lr": [float(v) for v in s["_last_lr"]]}
    if case["scheduler"] == "ReduceLROnPlateau":
        scheduler_state.update({"best": float(s["best"]), "num_bad_epochs": int(s["num_bad_epochs"]),
                                "cooldown_counter": int(s["cooldown_counter"])})
    out["scheduler"] = scheduler_state
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    generator = torch.Generator().manual_seed(SEED)
    initial = {name: draw(shape, generator) for name, shape in SHAPES.items()}
    gradients = [{name: draw(shape, generator) for name, shape in SHAPES.items()}
                 for _ in range(EPOCHS * STEPS_PER_EPOCH)]
    names = list(SHAPES)

    cases = []
    for name, case in CASES.items():
        params, optimizer, scheduler = make(case, initial)
        saved = {}

        def keep(epoch: int) -> None:
            if epoch < EPOCHS:
                saved[epoch] = (state_at(case, params, optimizer, scheduler),
                                {n: params[n].detach().clone() for n in names},
                                copy.deepcopy(optimizer.state_dict()), copy.deepcopy(scheduler.state_dict()))

        straight = run(case, params, optimizer, scheduler, gradients, 1, keep)

        resumes = []
        for k in range(1, EPOCHS):
            recorded, weights, optimizer_state, scheduler_state = saved[k]
            # PyTorch's resume: new parameters, optimizer and scheduler, then
            # load_state_dict (optimizer first, as torch's examples do).
            new_params, new_optimizer, new_scheduler = make(case, {n: torch.zeros(SHAPES[n]) for n in names})
            with torch.no_grad():
                for n in names:
                    new_params[n].copy_(weights[n])
            new_optimizer.load_state_dict(copy.deepcopy(optimizer_state))
            new_scheduler.load_state_dict(copy.deepcopy(scheduler_state))
            continued = run(case, new_params, new_optimizer, new_scheduler, gradients, k + 1)
            expected = [s for s in straight if s["epoch"] > k]
            if continued != expected:
                raise SystemExit(f"{name}: torch's own resume after epoch {k} is not its straight run")
            resumes.append({"after_epoch": k, "state": recorded, "steps": continued})

        cases.append({
            "name": name,
            "optimizer": case["optimizer"],
            "hyperparameters": case["hyperparameters"],
            "scheduler": case["scheduler"],
            "scheduler_parameters": case["scheduler_parameters"],
            "straight": straight,
            "resumes": resumes,
        })

    fixture = {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_resume_fixtures.py",
        "torch_version": torch.__version__,
        "seed": SEED,
        "epochs": EPOCHS,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "shapes": {n: list(shape) for n, shape in SHAPES.items()},
        "tolerance": TOLERANCE,
        "validation_losses": VALIDATION_LOSSES,
        "initial_parameters": {n: values(initial[n]) for n in names},
        "gradients": [{n: values(g[n]) for n in names} for g in gradients],
        "cases": cases,
    }
    args.output.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(cases)} cases, {EPOCHS - 1} resumes each)")


if __name__ == "__main__":
    main()
