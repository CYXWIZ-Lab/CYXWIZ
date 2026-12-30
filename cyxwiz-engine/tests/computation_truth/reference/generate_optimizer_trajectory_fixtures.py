"""Long optimizer trajectories in which epsilon matters (TOFIX228 1.4, ORA-03).

The older optimizer fixtures (training_core_pytorch.json) run 3 steps on a
3-element parameter with gradients of 0.1 to 1: there a 1000x wrong epsilon,
or epsilon inside the square root, stays under the tolerance. These cases run
50 steps on a rank-2 parameter with gradients from 1e-8 to 1e-4, and with
exact zeros (whole steps, a column that never gets a gradient), in float32
and float64. Every case with an epsilon also records how far the run moves
when epsilon is 10x; the generator refuses to write a case that a 10x
epsilon would not move by at least 10 tolerances (the test checks the same
on the Engine).

Run with Python 3.12 and torch (CPU):
    py -3.12 generate_optimizer_trajectory_fixtures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import torch

SCHEMA_VERSION = 1
SEED = 228
STEPS = 50
SHAPE = (4, 5)
CHECKPOINTS = [1, 5, 10, 25, 50]
RESUME_AFTER = 25
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1] / "fixtures" / "optimizer_trajectory_pytorch.json"
)

TOLERANCE = {
    "float32": {"atol": 2.0e-6, "rtol": 2.0e-5},
    "float64": {"atol": 1.0e-12, "rtol": 1.0e-9},
}
DTYPES = {"float32": torch.float32, "float64": torch.float64}


def values(tensor: torch.Tensor) -> list[float]:
    return tensor.detach().cpu().contiguous().reshape(-1).tolist()


def gradient_stream(regime: str, dtype: torch.dtype, generator: torch.Generator) -> list[torch.Tensor]:
    """The gradients of one regime, drawn in float64 and rounded to dtype."""
    stream = []
    for step in range(STEPS):
        sign = torch.where(torch.rand(SHAPE, generator=generator, dtype=torch.float64) < 0.5, -1.0, 1.0)
        if regime == "tiny":
            # |g| from 1e-8 to 1e-4: sqrt(v) is near epsilon.
            exponent = -8.0 + 4.0 * torch.rand(SHAPE, generator=generator, dtype=torch.float64)
            gradient = sign * torch.pow(10.0, exponent)
        elif regime == "zeros":
            # |g| from 1e-6 to 1: 40 % zeros each step, column 0 never gets a
            # gradient, steps 10-14 get none at all.
            exponent = -6.0 + 6.0 * torch.rand(SHAPE, generator=generator, dtype=torch.float64)
            gradient = sign * torch.pow(10.0, exponent)
            keep = torch.rand(SHAPE, generator=generator, dtype=torch.float64) >= 0.4
            gradient = gradient * keep
            gradient[:, 0] = 0.0
            if 10 <= step < 15:
                gradient = torch.zeros(SHAPE, dtype=torch.float64)
        else:
            raise ValueError(regime)
        stream.append(gradient.to(dtype))
    return stream


# name -> (torch factory, hyperparameters, epsilon key or None)
OPTIMIZERS: dict[str, tuple[Callable[..., torch.optim.Optimizer], dict[str, float], str | None]] = {
    "sgd_momentum": (
        lambda p, h: torch.optim.SGD(p, lr=h["learning_rate"], momentum=h["momentum"], foreach=False),
        {"learning_rate": 0.1, "momentum": 0.9},
        None,
    ),
    "sgd_nesterov_decay": (
        lambda p, h: torch.optim.SGD(p, lr=h["learning_rate"], momentum=h["momentum"],
                                     weight_decay=h["weight_decay"], nesterov=True, foreach=False),
        {"learning_rate": 0.1, "momentum": 0.9, "weight_decay": 0.01},
        None,
    ),
    "adam": (
        lambda p, h: torch.optim.Adam(p, lr=h["learning_rate"], betas=(h["beta1"], h["beta2"]),
                                      eps=h["epsilon"], foreach=False),
        {"learning_rate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1.0e-8},
        "epsilon",
    ),
    "adamw": (
        lambda p, h: torch.optim.AdamW(p, lr=h["learning_rate"], betas=(h["beta1"], h["beta2"]),
                                       eps=h["epsilon"], weight_decay=h["weight_decay"], foreach=False),
        {"learning_rate": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1.0e-8, "weight_decay": 0.01},
        "epsilon",
    ),
    "nadam": (
        lambda p, h: torch.optim.NAdam(p, lr=h["learning_rate"], betas=(h["beta1"], h["beta2"]),
                                       eps=h["epsilon"], momentum_decay=h["momentum_decay"], foreach=False),
        {"learning_rate": 0.002, "beta1": 0.9, "beta2": 0.999, "epsilon": 1.0e-8, "momentum_decay": 0.004},
        "epsilon",
    ),
    "rmsprop": (
        lambda p, h: torch.optim.RMSprop(p, lr=h["learning_rate"], alpha=h["alpha"], eps=h["epsilon"],
                                         momentum=h["momentum"], foreach=False),
        {"learning_rate": 0.001, "alpha": 0.99, "epsilon": 1.0e-8, "momentum": 0.9},
        "epsilon",
    ),
    "adagrad": (
        lambda p, h: torch.optim.Adagrad(p, lr=h["learning_rate"], eps=h["epsilon"], foreach=False),
        {"learning_rate": 0.01, "epsilon": 1.0e-10},
        "epsilon",
    ),
    "adadelta": (
        lambda p, h: torch.optim.Adadelta(p, lr=h["learning_rate"], rho=h["rho"], eps=h["epsilon"],
                                          foreach=False),
        {"learning_rate": 1.0, "rho": 0.9, "epsilon": 1.0e-6},
        "epsilon",
    ),
    "adamax": (
        lambda p, h: torch.optim.Adamax(p, lr=h["learning_rate"], betas=(h["beta1"], h["beta2"]),
                                        eps=h["epsilon"], foreach=False),
        {"learning_rate": 0.002, "beta1": 0.82, "beta2": 0.97, "epsilon": 1.0e-7},
        "epsilon",
    ),
    "radam": (
        lambda p, h: torch.optim.RAdam(p, lr=h["learning_rate"], betas=(h["beta1"], h["beta2"]),
                                       eps=h["epsilon"], foreach=False),
        {"learning_rate": 0.003, "beta1": 0.85, "beta2": 0.98, "epsilon": 1.0e-7},
        "epsilon",
    ),
    "adafactor": (
        lambda p, h: torch.optim.Adafactor(p, lr=h["learning_rate"], beta2_decay=-h["decay_rate"],
                                           eps=(h["epsilon"], h["eps2"]), d=h["clip_threshold"], foreach=False),
        {"learning_rate": 0.01, "decay_rate": 0.75, "epsilon": 1.0e-7, "eps2": 0.001, "clip_threshold": 1.1},
        "epsilon",
    ),
    "asgd": (
        lambda p, h: torch.optim.ASGD(p, lr=h["learning_rate"], lambd=h["lambd"], t0=h["t0"],
                                      alpha=h["power"], weight_decay=h["weight_decay"], foreach=False),
        {"learning_rate": 0.08, "lambd": 0.025, "t0": 3, "power": 0.65, "weight_decay": 0.01},
        None,
    ),
    "rprop": (
        lambda p, h: torch.optim.Rprop(p, lr=h["learning_rate"], etas=(h["eta_minus"], h["eta_plus"]),
                                       step_sizes=(h["min_step"], h["max_step"]), foreach=False),
        {"learning_rate": 0.01, "eta_minus": 0.45, "eta_plus": 1.4, "min_step": 0.0001, "max_step": 0.04},
        None,
    ),
}


# Tensor equations for three algorithms with no stock torch.optim class
# and for CyxWiz's Float32 Muon variant. Expose the variant in the fixture.
EQUATIONS = {
    "lion": ({"learning_rate": 0.003, "beta1": 0.85, "beta2": 0.96, "weight_decay": 0.02}, None),
    "lamb": ({"learning_rate": 0.005, "beta1": 0.9, "beta2": 0.98, "epsilon": 1e-6,
              "weight_decay": 0.01}, "epsilon"),
    "lars": ({"learning_rate": 0.2, "momentum": 0.8, "trust_coefficient": 0.01,
              "epsilon": 1e-6}, "epsilon"),
    "muon": ({"learning_rate": 0.01, "momentum": 0.9, "ns_steps": 4, "epsilon": 1e-5,
              "weight_decay": 0.1}, "epsilon"),
}


def tensor_steps(name, h, initial, gradients):
    p = initial.clone()
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    lr, wd = h["learning_rate"], h.get("weight_decay", 0.0)
    for t, g in enumerate(gradients, 1):
        if name == "lion":
            direction = m.lerp(g, 1 - h["beta1"]).sign()
            m.lerp_(g, 1 - h["beta2"])
            p.mul_(1 - lr * wd).add_(direction, alpha=-lr)
        elif name == "lamb":
            m.lerp_(g, 1 - h["beta1"])
            v.lerp_(g.square(), 1 - h["beta2"])
            mean = m / (1 - h["beta1"] ** t)
            rms = (v / (1 - h["beta2"] ** t)).sqrt()
            direction = mean / (rms + h["epsilon"]) + wd * p
            trust = p.norm() / direction.norm() if p.norm() and direction.norm() else 1
            p.sub_(lr * trust * direction)
        elif name == "lars":
            ratio = 1
            if p.norm() and g.norm():
                ratio = h["trust_coefficient"] * p.norm() / (g.norm() + wd * p.norm() + h["epsilon"])
            m.mul_(h["momentum"]).add_(ratio * (g + wd * p))
            p.add_(m, alpha=-lr)
        elif name == "muon":
            m.lerp_(g, 1 - h["momentum"])
            x = g.lerp(m, h["momentum"])
            x = x / x.norm().clamp(min=h["epsilon"])
            # 4x5 input. Apply the quintic via the right Gram matrix
            # to keep the expression independent of the production kernel.
            for _ in range(h["ns_steps"]):
                gram = x.T @ x
                x = 3.4445 * x + x @ (-4.775 * gram + 2.0315 * (gram @ gram))
            p.mul_(1 - lr * wd).add_(x, alpha=-lr)
        else:
            raise ValueError(name)
        yield p.clone()


# The regime in which each optimizer's epsilon must show. "tiny" (|g| 1e-8 to
# 1e-4, sqrt(v) near epsilon) for all but Adadelta: its step is
# sqrt(acc_delta + eps) / sqrt(v + eps) * g, and with gradients far below
# sqrt(eps) both roots are sqrt(eps), so epsilon cancels; in "zeros"
# (gradients up to 1, acc_delta starting from 0) it does not. In the other
# regime the case is a plain 50-step trajectory ("zeros": gradients up to 1
# hide epsilon for the Adam family, as they should).
EPSILON_REGIME = {"adadelta": "zeros"}


def run(name: str, hyperparameters: dict[str, float], initial: torch.Tensor,
        gradients: list[torch.Tensor], averages: dict[str, list[float]] | None = None) -> list[torch.Tensor]:
    """The parameter after every step."""
    if name in EQUATIONS:
        return list(tensor_steps(name, hyperparameters, initial, gradients))
    factory = OPTIMIZERS[name][0]
    parameter = torch.nn.Parameter(initial.clone())
    optimizer = factory([parameter], hyperparameters)
    after = []
    for gradient in gradients:
        optimizer.zero_grad(set_to_none=True)
        parameter.grad = gradient.clone()
        optimizer.step()
        after.append(parameter.detach().clone())
        if averages is not None and name == "asgd" and len(after) in CHECKPOINTS:
            averages[str(len(after))] = values(optimizer.state[parameter]["ax"])
    return after


def worst_excess(reference: list[torch.Tensor], other: list[torch.Tensor], tolerance: dict[str, float]) -> float:
    """max over steps and elements of |a - b| / (atol + rtol |a|)."""
    worst = 0.0
    for a, b in zip(reference, other):
        a64, b64 = a.double(), b.double()
        excess = (a64 - b64).abs() / (tolerance["atol"] + tolerance["rtol"] * a64.abs())
        worst = max(worst, float(excess.max()))
    return worst


def generate() -> dict[str, Any]:
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator().manual_seed(SEED)
    initial64 = torch.randn(SHAPE, generator=generator, dtype=torch.float64)

    streams: dict[str, Any] = {}
    cases: dict[str, Any] = {}
    for regime in ("tiny", "zeros"):
        draws = gradient_stream(regime, torch.float64, generator)
        for dtype_name, dtype in DTYPES.items():
            stream_name = f"{regime}_{dtype_name}"
            gradients = [g.to(dtype) for g in draws]
            initial = initial64.to(dtype)
            streams[stream_name] = {
                "dtype": dtype_name,
                "shape": list(SHAPE),
                "initial_parameter": values(initial),
                "gradients": [values(g) for g in gradients],
            }
            tolerance = TOLERANCE[dtype_name]
            specs = {name: (h, key) for name, (_, h, key) in OPTIMIZERS.items()}
            for name, (hyperparameters, epsilon_key) in {**specs, **EQUATIONS}.items():
                averages = {}
                after = run(name, hyperparameters, initial, gradients, averages)
                operation = f"torch tensor equations: {name}"
                if name in OPTIMIZERS:
                    reference = OPTIMIZERS[name][0]([torch.nn.Parameter(initial.clone())], hyperparameters)
                    operation = f"torch.optim.{type(reference).__name__}"
                case = {
                    "optimizer": name,
                    "operation": operation,
                    "stream": stream_name,
                    "dtype": dtype_name,
                    "hyperparameters": hyperparameters,
                    "tolerance": tolerance,
                    "resume_after": RESUME_AFTER,
                    "expected": {str(step): values(after[step - 1]) for step in CHECKPOINTS},
                }
                if averages:
                    case["expected_average"] = averages
                if epsilon_key is not None and EPSILON_REGIME.get(name, "tiny") == regime:
                    wrong = dict(hyperparameters)
                    wrong[epsilon_key] = hyperparameters[epsilon_key] * 10.0
                    excess = worst_excess(after, run(name, wrong, initial, gradients), tolerance)
                    if excess < 10.0:
                        raise SystemExit(
                            f"{name} / {stream_name}: a 10x epsilon moves the run by only "
                            f"{excess:.2f} tolerances; the case cannot catch a wrong epsilon")
                    case["epsilon_x10_tolerances"] = excess
                cases[f"{name}_{stream_name}"] = case
    return {
        "schema_version": SCHEMA_VERSION,
        "oracle": {"name": "PyTorch", "version": torch.__version__, "device": "cpu"},
        "seed": SEED,
        "steps": STEPS,
        "checkpoints": CHECKPOINTS,
        "streams": streams,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    fixture = generate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for name, case in fixture["cases"].items():
        note = case.get("epsilon_x10_tolerances")
        print(f"{name}: epsilon x10 = {note:.0f} tolerances" if note is not None else f"{name}: no epsilon")
    print(args.output)


if __name__ == "__main__":
    main()
