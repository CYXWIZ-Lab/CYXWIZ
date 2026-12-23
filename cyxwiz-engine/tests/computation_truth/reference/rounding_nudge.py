"""How far PyTorch itself moves over the steps a training fixture records when
only rounding changes.

A ReLU input next to 0, or a gradient next to 0 that Adam scales to a full step,
falls on either side by rounding alone, and a value then jumps by far more than
a tolerance. So the generators train again from the starting weights moved by
NUDGE, NUDGES times. NUDGE stands for a graphics card's rounding over the steps,
not one float32 rounding: at 6e-8 a start looked smooth on which CUDA then made
one of these jumps, the same one PyTorch makes at 3e-6."""

from __future__ import annotations

from typing import Any, Callable

import torch

NUDGES, NUDGE, HELD_SHARE = 32, 3e-6, 0.75

Parameters = dict[str, torch.Tensor]


def reach(train: Callable[[Parameters], dict[int, Parameters]], start: Parameters,
          held: dict[int, Parameters]) -> dict[int, Parameters]:
    """The most each value of `held` (the parameters after each kept step, as
    train gives them) moves when `start` is nudged."""
    furthest = {step: {n: torch.zeros_like(p) for n, p in parameters.items()} for step, parameters in held.items()}
    for seed in range(NUDGES):
        generator = torch.Generator().manual_seed(seed)
        again = train({n: p * (1 + NUDGE * torch.randn(p.shape, generator=generator, dtype=p.dtype))
                       for n, p in start.items()})
        for step, parameters in held.items():
            for name, p in parameters.items():
                furthest[step][name] = torch.maximum(furthest[step][name], (again[step][name] - p).abs())
    return furthest


def in_tolerances(moved: Parameters, parameters: Parameters, tolerance: dict[str, float]) -> Parameters:
    return {n: moved[n] / (tolerance["atol"] + tolerance["rtol"] * p.abs()) for n, p in parameters.items()}


def nudged_apart(train: Callable[[Parameters], dict[int, Parameters]], start: Parameters,
                 held: dict[int, Parameters], tolerance: dict[str, float]) -> float:
    """The most tolerances any value moves."""
    furthest = reach(train, start, held)
    return max(float(v.max()) for step, p in held.items() for v in in_tolerances(furthest[step], p, tolerance).values())


def first_seed_that_holds(first: int, attempt: Callable[[int], tuple[Any, float]], tries: int = 20) -> tuple[int, Any, float]:
    """attempt(seed) gives its run and nudged_apart of it: the first seed that
    holds, its run and that figure. One thread: more would round otherwise."""
    torch.set_num_threads(1)
    for seed in range(first, first + tries):
        run, apart = attempt(seed)
        print(f"seed {seed}: a nudge moves it {apart:.3f} tolerances", flush=True)
        if apart <= HELD_SHARE:
            return seed, run, apart
    raise ValueError("no seed whose steps hold under a nudge")


def record(apart: float) -> dict[str, float]:
    """What the fixture says about it."""
    return {"runs": NUDGES, "relative": NUDGE, "tolerances_apart": apart}
