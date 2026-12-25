#!/usr/bin/env python3
"""PyTorch fixtures for the layers and the loss of a speaker model:
AttentivePoolLayer (cyxwiz/layers/pooling.h), CosineDenseLayer
(cyxwiz/layers/linear.h), SequenceSqueezeExcitationModule (cyxwiz/sequential.h)
and AngularMarginLoss (cyxwiz/losses/classification.h).

The reference is each formula written with torch on each row alone, cut to its
own length, in float64, with autograd for every gradient. Everything is made here
from seeded noise; the inputs have four decimals, so the file holds them exactly
and the Engine reads the same float32 values.

  attentive pool   ECAPA-TDNN (Desplanques et al. 2020), equations 1 to 4:
                   a = softmax over time of V tanh(W h + b) + k; the mean m =
                   sum(a x) and the std sqrt(sum(a (x - m)^2) + eps), compared
                   here with the paper's sum(a x^2) - m^2. h is the step, with
                   the context the step, x.mean(0) and
                   sqrt(x.var(0, unbiased=False) + eps). A row of length 0 gives
                   0. The gradient of k is 0 (a softmax does not see a value
                   added to all of its scores): asserted here, not stored
  cosine dense     scale * F.linear(F.normalize(x, eps=1e-6), F.normalize(w, eps=1e-6))
  squeeze-excitation
                   x * gate(F.linear(act(F.linear(x.mean(0), ...)), ...))
  angular margin   F.cross_entropy of scale * cos with the true class's cosine c
                   replaced by c cos(m) - sqrt(max(1 - c^2, 1e-7)) sin(m), or by
                   c - m sin(m) where c <= cos(pi - m); compared here with
                   cos(acos(c) + m), which it is short of |c| = 1

Cases (fixtures/speaker_layers_pytorch.json):
  attentive_pool   padded with and without the context (a full row, a short one,
                   one step, no step, a row whose steps are all the same), no
                   lengths, one channel, one step, and scores in the hundreds,
                   whose exponentials float32 does not hold
  cosine_dense     rows; a sequence; one class; a zero row, a row shorter than the
                   floor and a zero class weight
  squeeze          the paper's gate; Hardswish with Hardsigmoid and no bias
  margin           a class won, a class lost to a near one, the straight line,
                   both sides of where it starts, a cosine of 1 and of -1, an
                   ignored row; margins 0.2, 0.5 and 0; a sequence of targets
  chain            pool, cosine dense and margin together
  cost             the pool's multiply-adds by torch's FLOP counter, halved

"noise" is how far torch's own float32 result is from its float64 one: the
largest difference in a row (of an output or an input's gradient) over the row's
largest value, the worst row of a case; for a weight's gradient and the margin
loss, whose won rows have next to no gradient, over the whole tensor.

Run it with the oracle venv (see the computation_truth README), then record the
fixture:

    <venv>/Scripts/python generate_speaker_layer_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update speaker_layers_pytorch.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "speaker_layers_pytorch.json"

STD_EPS = 1e-5
NORM_FLOOR = 1e-6
SINE_FLOOR = 1e-7
IGNORED = -100

Tensors = dict[str, torch.Tensor]
# From the leaves to what comes out.
Function = Callable[[Tensors], torch.Tensor]


def values(a: torch.Tensor) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in a.detach().reshape(-1).double().tolist()]


def rounded(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.round(a, 4).astype(np.float32))


def drawn(rng: np.random.Generator, *shape: int, size: float = 1.0) -> torch.Tensor:
    return rounded(rng.normal(0.0, size, shape))


def off(actual: torch.Tensor, expected: torch.Tensor, by_row: bool) -> float:
    """The largest difference over the largest value, in a row or in all."""
    a, e = actual.double(), expected.double()
    if by_row:
        a, e = a.reshape(a.shape[0], -1), e.reshape(e.shape[0], -1)
    else:
        a, e = a.reshape(1, -1), e.reshape(1, -1)
    largest = e.abs().amax(1)
    return float(((a - e).abs().amax(1) / torch.where(largest > 0, largest, 1.0)).max())


def measured(function: Function, leaves: Tensors, upstream: torch.Tensor | None, by_row: bool = True) -> dict[str, Any]:
    """The output and each leaf's gradient (of k: that it is 0), and their float32 noise."""

    def run(dtype: torch.dtype) -> tuple[torch.Tensor, Tensors]:
        given = {name: leaf.to(dtype).clone().requires_grad_() for name, leaf in leaves.items()}
        out = function(given)
        out.backward(torch.ones_like(out) if upstream is None else upstream.to(dtype))
        return out.detach(), {name: leaf.grad for name, leaf in given.items()}

    out, gradients = run(torch.float64)
    out32, gradients32 = run(torch.float32)
    if "score_bias" in gradients:
        assert float(gradients.pop("score_bias").abs().max()) < 1e-12
    noise = {"output": off(out32, out, by_row and out.dim() > 1)}
    noise |= {name: off(gradients32[name], g, by_row and name == "x") for name, g in gradients.items()}
    return {"output": values(out), "gradient": {name: values(g) for name, g in gradients.items()},
            "noise": {name: float(f"{v:.3g}") for name, v in noise.items()}}


def stored(leaves: Tensors) -> dict[str, Any]:
    return {name: values(leaf) for name, leaf in leaves.items()}


# ---- Attentive pool ---------------------------------------------------------


def attentive_pool(p: Tensors, lengths: list[int], context: bool) -> torch.Tensor:
    rows = []
    for x, n in zip(p["x"], lengths):
        if n == 0:
            rows.append(torch.zeros(2 * x.shape[1], dtype=x.dtype))
            continue
        x = x[:n]
        h = x
        if context:
            mean, std = x.mean(0), torch.sqrt(x.var(0, unbiased=False) + STD_EPS)
            h = torch.cat([x, mean.expand_as(x), std.expand_as(x)], dim=1)
        e = F.linear(torch.tanh(F.linear(h, p["attention_weight"], p["attention_bias"])), p["score_weight"],
                     p["score_bias"])
        a = torch.softmax(e, dim=0)
        mean = (a * x).sum(0)
        variance = (a * (x - mean) ** 2).sum(0)
        if x.dtype == torch.float64:
            assert torch.allclose(variance, (a * x * x).sum(0) - mean * mean, atol=1e-12, rtol=0.0)
        rows.append(torch.cat([mean, torch.sqrt(variance + STD_EPS)]))
    return torch.stack(rows)


def attention_weights(rng: np.random.Generator, channels: int, attention: int, context: bool,
                      steep: float = 1.0) -> Tensors:
    read = 3 * channels if context else channels
    return {"attention_weight": drawn(rng, attention, read, size=0.5), "attention_bias": drawn(rng, attention, size=0.3),
            "score_weight": drawn(rng, channels, attention, size=steep), "score_bias": drawn(rng, channels, size=0.3)}


def pool_case(rng: np.random.Generator, name: str, steps: int, channels: int, attention: int, context: bool,
              lengths: list[int] | None, batch: int = 0, steep: float = 1.0, flat_row: int = -1) -> dict[str, Any]:
    batch = batch or len(lengths or [])
    x = drawn(rng, batch, steps, channels)
    own = lengths or [steps] * batch
    if flat_row >= 0:
        x[flat_row, :] = x[flat_row, 0].clone()
    for row, n in enumerate(own):
        x[row, n:] = 0.0  # the test puts what it likes here
    leaves = {"x": x} | attention_weights(rng, channels, attention, context, steep)
    upstream = drawn(rng, batch, 2 * channels)
    if steep > 1.0:
        with torch.no_grad():
            e = F.linear(torch.tanh(F.linear(x[0], leaves["attention_weight"][:, :channels], leaves["attention_bias"])),
                         leaves["score_weight"])
        assert float(e.max()) > 100.0, "the steep case's scores should not fit an exponential of float32"
    return {"name": name, "batch": batch, "steps": steps, "channels": channels, "attention": attention,
            "context": context, "lengths": lengths, "leaves": stored(leaves), "upstream": values(upstream)} | measured(
                lambda p: attentive_pool(p, own, context), leaves, upstream)


def pool_cases(rng: np.random.Generator) -> list[dict[str, Any]]:
    return [
        pool_case(rng, "context_padded", 9, 5, 3, True, [9, 4, 1, 0, 6], flat_row=4),
        pool_case(rng, "plain_padded", 9, 5, 3, False, [2, 9, 0, 1]),
        pool_case(rng, "context_unpadded", 6, 4, 2, True, None, batch=3),
        pool_case(rng, "one_channel", 7, 1, 1, True, [7, 3]),
        pool_case(rng, "one_step", 1, 3, 2, True, None, batch=2),
        pool_case(rng, "steep_scores", 8, 3, 4, False, [8, 5], steep=200.0),
    ]


# ---- Cosine dense -----------------------------------------------------------


def cosine_dense(x: torch.Tensor, w: torch.Tensor, scale: float) -> torch.Tensor:
    return scale * F.linear(F.normalize(x, dim=-1, eps=NORM_FLOOR), F.normalize(w, dim=-1, eps=NORM_FLOOR))


def cosine_case(name: str, x: torch.Tensor, w: torch.Tensor, scale: float, upstream: torch.Tensor) -> dict[str, Any]:
    leaves = {"x": x, "weight": w}
    return {"name": name, "shape": list(x.shape), "classes": w.shape[0], "scale": scale, "leaves": stored(leaves),
            "upstream": values(upstream)} | measured(lambda p: cosine_dense(p["x"], p["weight"], scale), leaves, upstream)


def cosine_cases(rng: np.random.Generator) -> list[dict[str, Any]]:
    short = drawn(rng, 5, 4)
    short[1] = 0.0
    short[3] = torch.tensor([3e-7, -2e-7, 1e-7, 4e-7])  # length 5.5e-7, under the floor
    weight = drawn(rng, 3, 4)
    weight[2] = 0.0
    return [
        cosine_case("rows", drawn(rng, 4, 6), drawn(rng, 5, 6), 30.0, drawn(rng, 4, 5)),
        cosine_case("sequence", drawn(rng, 2, 3, 4), drawn(rng, 3, 4), 15.0, drawn(rng, 2, 3, 3)),
        cosine_case("one_class", drawn(rng, 3, 4), drawn(rng, 1, 4), 30.0, drawn(rng, 3, 1)),
        cosine_case("short_vectors", short, weight, 30.0, drawn(rng, 5, 3)),
    ]


# ---- Squeeze-excitation over time -------------------------------------------


def squeeze_excitation(p: Tensors, lengths: list[int], act: Callable, gate: Callable) -> torch.Tensor:
    rows = []
    for x, n in zip(p["x"], lengths):
        out = torch.zeros_like(x)
        if n > 0:
            squeezed = F.linear(x[:n].mean(0), p["reduce_weight"], p.get("reduce_bias"))
            g = gate(F.linear(act(squeezed), p["expand_weight"], p.get("expand_bias")))
            out = torch.cat([x[:n] * g, out[n:]])
        rows.append(out)
    return torch.stack(rows)


def squeeze_case(rng: np.random.Generator, name: str, hard: bool, lengths: list[int], steps: int) -> dict[str, Any]:
    channels, squeeze, batch = 6, 4, len(lengths)
    x = drawn(rng, batch, steps, channels)
    for row, n in enumerate(lengths):
        x[row, n:] = 0.0
    leaves = {"x": x, "reduce_weight": drawn(rng, squeeze, channels), "expand_weight": drawn(rng, channels, squeeze)}
    if not hard:
        leaves |= {"reduce_bias": drawn(rng, squeeze, size=0.3), "expand_bias": drawn(rng, channels, size=0.3)}
    upstream = drawn(rng, batch, steps, channels)
    act, gate = (F.hardswish, F.hardsigmoid) if hard else (F.relu, torch.sigmoid)
    return {"name": name, "batch": batch, "steps": steps, "channels": channels, "squeeze": squeeze, "hard": hard,
            "lengths": lengths, "leaves": stored(leaves), "upstream": values(upstream)} | measured(
                lambda p: squeeze_excitation(p, lengths, act, gate), leaves, upstream)


# ---- Angular margin ---------------------------------------------------------


def with_margin(scores: torch.Tensor, targets: torch.Tensor, scale: float, margin: float) -> torch.Tensor:
    """scale * cos, [M, classes], with the margin on each row's true class."""
    if margin == 0.0:
        return scores
    cosine = scores / scale
    sine = torch.sqrt((1.0 - cosine * cosine).clamp_min(SINE_FLOOR))
    curve = cosine * math.cos(margin) - sine * math.sin(margin)
    on_curve = cosine > math.cos(math.pi - margin)
    if scores.dtype == torch.float64:
        inside = on_curve & (cosine.abs() < 1.0 - 1e-6)
        assert torch.allclose(curve[inside], torch.cos(torch.acos(cosine[inside]) + margin), atol=1e-9, rtol=0.0)
    moved = torch.where(on_curve, curve, cosine - margin * math.sin(margin))
    rows = torch.arange(scores.shape[0])
    true_class = torch.zeros_like(scores, dtype=torch.bool)
    true_class[rows[targets != IGNORED], targets[targets != IGNORED]] = True
    return scale * torch.where(true_class, moved, cosine)


def margin_loss(scores: torch.Tensor, targets: torch.Tensor, scale: float, margin: float,
                reduction: str) -> torch.Tensor:
    rows = scores.reshape(-1, scores.shape[-1])
    loss = F.cross_entropy(with_margin(rows, targets.reshape(-1), scale, margin), targets.reshape(-1),
                           ignore_index=IGNORED, reduction=reduction)
    return loss


def margin_case(name: str, scores: torch.Tensor, targets: torch.Tensor, scale: float, margin: float) -> dict[str, Any]:
    out = {"name": name, "shape": list(scores.shape), "scale": scale, "margin": margin, "scores": values(scores),
           "targets": targets.reshape(-1).tolist()}
    for reduction in ["none", "mean", "sum"]:
        out[reduction] = measured(lambda p, r=reduction: margin_loss(p["x"], targets, scale, margin, r), {"x": scores},
                                  None, by_row=False)
    return out


def margin_cases(rng: np.random.Generator) -> list[dict[str, Any]]:
    scale = 30.0
    edge = -math.cos(0.2)  # where the straight line starts for a margin of 0.2
    cosine = rng.uniform(-0.6, 0.6, (10, 5))
    targets = torch.tensor([0, 1, 2, 3, 4, IGNORED, 1, 2, 0, 3])
    cosine[0, 0] = 0.97                         # won
    cosine[1, 1], cosine[1, 3] = 0.70, 0.71     # lost to a class just nearer
    cosine[2, 2] = -0.995                       # on the straight line
    cosine[3, 3], cosine[4, 4] = 1.0, -1.0
    cosine[6, 1], cosine[7, 2] = edge + 1e-4, edge - 1e-4
    scores = rounded(scale * cosine)
    assert float(scores[6, 1]) > scale * edge > float(scores[7, 2])
    sequence = rounded(16.0 * rng.uniform(-0.99, 0.99, (2, 4, 3)))
    steps = torch.tensor([[0, 2, IGNORED, 1], [1, 1, 0, IGNORED]])
    return [
        margin_case("margin_0.2", scores, targets, scale, 0.2),
        margin_case("margin_0.5", scores, targets, scale, 0.5),
        margin_case("margin_0", scores, targets, scale, 0.0),
        margin_case("sequence", sequence, steps, 16.0, 0.3),
    ]


# ---- Together, and the cost -------------------------------------------------


def chain_case(rng: np.random.Generator) -> dict[str, Any]:
    lengths, steps, channels, attention, classes, scale, margin = [7, 3, 5], 7, 4, 3, 4, 20.0, 0.25
    x = drawn(rng, len(lengths), steps, channels)
    for row, n in enumerate(lengths):
        x[row, n:] = 0.0
    leaves = {"x": x} | attention_weights(rng, channels, attention, True) | {"weight": drawn(rng, classes, 2 * channels)}
    targets = torch.tensor([2, 0, 2])

    def run(p: Tensors) -> torch.Tensor:
        return margin_loss(cosine_dense(attentive_pool(p, lengths, True), p["weight"], scale), targets, scale, margin,
                           "mean")

    return {"batch": len(lengths), "steps": steps, "channels": channels, "attention": attention, "classes": classes,
            "scale": scale, "margin": margin, "lengths": lengths, "targets": targets.tolist(),
            "leaves": stored(leaves)} | measured(run, leaves, None)


def cost_cases() -> list[dict[str, Any]]:
    out = []
    for context in [False, True]:
        steps, channels, attention = 50, 24, 8
        read = 3 * channels if context else channels
        layers = torch.nn.Sequential(torch.nn.Linear(read, attention), torch.nn.Tanh(),
                                     torch.nn.Linear(attention, channels))
        with FlopCounterMode(display=False) as counter:
            layers(torch.zeros(steps, read))
        out.append({"steps": steps, "channels": channels, "attention": attention, "context": context,
                    "multiply_adds": counter.get_total_flops() // 2})
    return out


def payload() -> dict[str, Any]:
    rng = np.random.default_rng(25121)
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_speaker_layer_fixtures.py",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
        "std_epsilon": STD_EPS,
        "attentive_pool": pool_cases(rng),
        "cosine_dense": cosine_cases(rng),
        "squeeze": [squeeze_case(rng, "sigmoid", False, [7, 3, 0, 1], 7),
                    squeeze_case(rng, "hard_no_bias", True, [5, 2], 5)],
        "margin": margin_cases(rng),
        "chain": chain_case(rng),
        "cost": cost_cases(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.write_text(json.dumps(payload(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.output.name}")


if __name__ == "__main__":
    main()
