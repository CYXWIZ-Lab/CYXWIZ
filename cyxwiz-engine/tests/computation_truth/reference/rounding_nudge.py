"""Whether PyTorch holds itself over the steps a training fixture records.

A ReLU input next to 0, or a maximum shared by two steps, falls on either side
by rounding alone, and the steps after it then end apart: no float32 engine can
match such a start. So a generator trains again from the starting weights moved
by about one float32 rounding, NUDGES times, and passes over a seed whose steps
leave HELD_SHARE of the fixture's tolerance. Shared by the generators that
compare many steps."""

from __future__ import annotations

from typing import Any, Callable

import torch

# A start beside a kink can pass by luck: one held within 0.39 on three threads
# and ended 17.7 tolerances apart on four. A smooth one stays far below 0.1.
NUDGES, NUDGE, HELD_SHARE = 16, 6e-8, 0.1

Parameters = dict[str, torch.Tensor]


def nudged_apart(train: Callable[[Parameters], dict[int, Parameters]], start: Parameters,
                 held: dict[int, Parameters], tolerance: dict[str, float], noise: Parameters | None = None) -> float:
    """The most tolerances a rounding-sized nudge of `start` moves a value of
    `held` (the parameters after each kept step, as train gives them). `noise`
    is 1 where a value is not compared, 0 elsewhere."""
    worst = 0.0
    for seed in range(NUDGES):
        generator = torch.Generator().manual_seed(seed)
        moved = {n: p * (1 + NUDGE * torch.randn(p.shape, generator=generator, dtype=p.dtype)) for n, p in start.items()}
        again = train(moved)
        for step, parameters in held.items():
            for name, p in parameters.items():
                off = (again[step][name] - p).abs() / (tolerance["atol"] + tolerance["rtol"] * p.abs())
                worst = max(worst, float((off * (1 - noise[name])).max() if noise else off.max()))
        if worst > HELD_SHARE:
            break
    return worst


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
