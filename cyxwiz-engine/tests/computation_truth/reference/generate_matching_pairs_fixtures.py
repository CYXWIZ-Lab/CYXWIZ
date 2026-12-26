#!/usr/bin/env python3
"""PyTorch fixtures for two encoders that learn matching pairs: PairedEmbeddings
(cyxwiz/layers/paired_embeddings.h) and MatchingPairsLoss
(cyxwiz/losses/matching_pairs.h).

The reference is written with torch's own functions in float64, with autograd for
every gradient. The loss is made from the cosines, not from the layer's output,
so a mistake the layer and the loss share does not cancel. The inputs have four
decimals, so the file holds them exactly and the Engine reads the same float32
values.

  output    [N, 2, K]: exp(s) F.normalize(a, eps=1e-6), with a column of c for the
            Sigmoid form, and F.normalize(b, eps=1e-6), with a column of ones
  scores    exp(s) F.normalize(a) F.normalize(b)' (+ c)
  Softmax   the mean of F.cross_entropy(scores, arange(N)) and
            F.cross_entropy(scores', arange(N)), the scores of two rows of one
            item set to -inf first
  Sigmoid   -F.logsigmoid(z scores) summed over a row, z = 1 for the partner and -1
            for the others, two rows of one item set to 0

Cases, each for both forms (fixtures/matching_pairs_pytorch.json, "softmax" and
"sigmoid"):
  plain         every row another item
  repeated      two rows of one item and three of another
  batch         32 rows, some items twice
  all_same      every row the same item: no wrong answer is left
  one_row       one row: no wrong answer at all
  zero_vector   a row of zeros in a, another in b
  below_floor   a row shorter than the length floor in a, another in b
  scores_100    scores of exactly 100 and -100: pairs won, tied and lost
  scale_100     random rows at the largest scale, where rounding is largest
  steps         log_scale given above ln 100, then steps of SGD on log_scale and
                bias, each followed by torch's clamp_: once where every step wants
                a larger scale, once where it wants a smaller one

"gradient" holds the mean loss's gradient of a, b, log_scale and bias, and of
"pairs": of the output as float32 holds it, given to the loss on its own.

"noise" is how far torch's own float32 result is from its float64 one: the largest
difference over the largest value, in the whole tensor, or in a row where a case
says by_row (a row below the floor has a gradient a million times the others').

Run it with the oracle venv (see the computation_truth README), then record the
fixture:

    <venv>/Scripts/python generate_matching_pairs_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update matching_pairs_pytorch.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCHEMA_VERSION = 1
OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "matching_pairs_pytorch.json"

NORM_FLOOR = 1e-6
MOST_LOG_SCALE = math.log(100.0)
FORMS = ("softmax", "sigmoid")

Tensors = dict[str, torch.Tensor]


def values(a: torch.Tensor) -> list[float]:
    """Nine significant digits: every float32 value exactly."""
    return [float(f"{v:.9g}") for v in a.detach().reshape(-1).double().tolist()]


def rounded(a: Any) -> torch.Tensor:
    return torch.from_numpy(np.round(np.asarray(a, dtype=np.float64), 4).astype(np.float32))


def drawn(rng: np.random.Generator, *shape: int) -> torch.Tensor:
    return rounded(rng.normal(0.0, 1.0, shape))


def off(actual: torch.Tensor, expected: torch.Tensor, by_row: bool) -> float:
    """The largest difference over the largest value, in a row or in all."""
    rows = expected.shape[0] if by_row else 1
    a, e = actual.double().reshape(rows, -1), expected.double().reshape(rows, -1)
    largest = e.abs().amax(1)
    return float(((a - e).abs().amax(1) / torch.where(largest > 0, largest, 1.0)).max())


# ---- The reference ----------------------------------------------------------


def unit(rows: torch.Tensor) -> torch.Tensor:
    return F.normalize(rows, dim=1, eps=NORM_FLOOR)


def paired(p: Tensors) -> torch.Tensor:
    left, right = p["log_scale"].exp() * unit(p["a"]), unit(p["b"])
    if "bias" in p:
        ones = torch.ones(left.shape[0], 1, dtype=left.dtype)
        left, right = torch.cat([left, p["bias"] * ones], dim=1), torch.cat([right, ones], dim=1)
    return torch.stack([left, right], dim=1)


def scores_of(p: Tensors) -> torch.Tensor:
    scores = p["log_scale"].exp() * (unit(p["a"]) @ unit(p["b"]).T)
    return scores + p["bias"] if "bias" in p else scores


def loss_of_rows(scores: torch.Tensor, items: list[int], form: str) -> torch.Tensor:
    ids = torch.tensor(items)
    partner = torch.eye(len(items), dtype=torch.bool)
    left_out = (ids[:, None] == ids[None, :]) & ~partner
    if form == "softmax":
        choices, own = scores.masked_fill(left_out, -math.inf), torch.arange(len(items))
        return (F.cross_entropy(choices, own, reduction="none") + F.cross_entropy(choices.T, own, reduction="none")) / 2
    signed = torch.where(partner, scores, -scores)
    return -F.logsigmoid(signed).masked_fill(left_out, 0.0).sum(1)


# ---- Cases ------------------------------------------------------------------


def run(leaves: Tensors, items: list[int], form: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    given = {name: leaf.to(dtype).clone().requires_grad_() for name, leaf in leaves.items()}
    rows = loss_of_rows(scores_of(given), items, form)
    rows.mean().backward()
    output = paired(given).detach()
    pairs = output.float().to(dtype).clone().requires_grad_()
    loss_of_rows(pairs[:, 0] @ pairs[:, 1].T, items, form).mean().backward()
    return {"output": output, "rows": rows.detach(), "loss": rows.detach().mean(), "pairs": pairs.grad} | {
        name: leaf.grad for name, leaf in given.items()}


def leaves_of(a: torch.Tensor, b: torch.Tensor, scale: float, bias: float, form: str) -> Tensors:
    leaves = {"a": a, "b": b, "log_scale": torch.tensor([math.log(scale)], dtype=torch.float32)}
    return leaves | ({"bias": torch.tensor([bias], dtype=torch.float32)} if form == "sigmoid" else {})


def stored(leaves: Tensors) -> dict[str, Any]:
    return {name: values(leaf) for name, leaf in leaves.items()}


def case(name: str, form: str, a: torch.Tensor, b: torch.Tensor, items: list[int], scale: float | None = None,
         bias: float = -10.0, by_row: bool = False) -> dict[str, Any]:
    scale = scale or (1 / 0.07 if form == "softmax" else 10.0)  # the papers' start
    leaves = leaves_of(a, b, scale, bias, form)
    exact, single = run(leaves, items, form, torch.float64), run(leaves, items, form, torch.float32)
    noise = {what: off(single[what], value, by_row and what in ("a", "b", "output", "pairs"))
             for what, value in exact.items()}
    assert all(bool(torch.isfinite(value).all()) for value in exact.values())
    return {"name": name, "rows": a.shape[0], "numbers": a.shape[1], "items": items, "by_row": by_row,
            "leaves": stored(leaves), "output": values(exact["output"]), "loss_of_rows": values(exact["rows"]),
            "loss": values(exact["loss"]),
            "gradient": {what: values(exact[what]) for what in [*leaves, "pairs"]},
            "noise": {what: float(f"{v:.3g}") for what, v in noise.items()}}


def cases(form: str) -> list[dict[str, Any]]:
    rng = np.random.default_rng(22205)
    zero_a, zero_b, short_a, short_b = (drawn(rng, 5, 4) for _ in range(4))
    zero_a[1], zero_b[3] = 0.0, 0.0
    short_a[2] = torch.tensor([3e-7, -2e-7, 1e-7, 4e-7])  # length 5.5e-7, under the floor
    short_b[0] = torch.tensor([-1e-7, 2e-7, 5e-7, 2e-7])
    way, other = np.array([0.36, -0.48, 0.8]), np.array([0.8, 0.6, 0.0])  # unit rows at a right angle
    # Against way, way, -way and other: a pair tied with the next row, its tie, a
    # pair lost at -100 to two rows at 100, and one won.
    ends_a, ends_b = rounded([2 * way, 0.5 * way, way, other]), rounded([way, 3 * way, -way, 5 * other])
    batch_items = [i % 26 for i in range(32)]
    out = [
        case("plain", form, drawn(rng, 6, 5), drawn(rng, 6, 5), list(range(6))),
        case("repeated", form, drawn(rng, 8, 5), drawn(rng, 8, 5), [0, 1, 0, 2, 1, 1, 3, 4]),
        case("batch", form, drawn(rng, 32, 12), drawn(rng, 32, 12), batch_items),
        case("all_same", form, drawn(rng, 4, 3), drawn(rng, 4, 3), [7] * 4),
        case("one_row", form, drawn(rng, 1, 5), drawn(rng, 1, 5), [3]),
        case("zero_vector", form, zero_a, drawn(rng, 5, 4), list(range(5)), by_row=True),
        case("zero_partner", form, drawn(rng, 5, 4), zero_b, list(range(5)), by_row=True),
        case("below_floor", form, short_a, short_b, list(range(5)), by_row=True),
        case("scores_100", form, ends_a, ends_b, list(range(4)), scale=100.0, bias=0.0),
        case("scale_100", form, drawn(rng, 16, 8), drawn(rng, 16, 8), list(range(16)), scale=100.0),
    ]
    by_name = {c["name"]: c for c in out}
    left = np.array(by_name["scores_100"]["output"]).reshape(4, 2, -1)
    ends = left[:, 0] @ left[:, 1].T
    assert np.allclose(np.abs(ends[:3, :3]), 100.0, atol=1e-6) and np.diag(ends)[2] < 0
    return out


# ---- The scale held at 100 --------------------------------------------------


def steps_case(name: str, form: str, a: torch.Tensor, b: torch.Tensor, upwards: bool) -> dict[str, Any]:
    given = 4.9  # exp: 134

    def trained(dtype: torch.dtype, rate: float) -> list[list[float]]:
        p = {k: v.to(dtype) for k, v in leaves_of(a, b, 1.0, -10.0, form).items()}
        p["log_scale"] = torch.tensor([given], dtype=torch.float32).to(dtype)
        learned = [p[k].requires_grad_() for k in ("log_scale", "bias") if k in p]
        optimizer = torch.optim.SGD(learned, lr=rate)
        out = []
        for _ in range(4):
            with torch.no_grad():
                p["log_scale"].clamp_(max=MOST_LOG_SCALE)
            optimizer.zero_grad()
            loss = loss_of_rows(scores_of(p), list(range(a.shape[0])), form).mean()
            out.append([float(v.detach()) for v in [loss, *learned]])
            loss.backward()
            slope = float(p["log_scale"].grad)
            assert slope < 0 if upwards else slope > 0
            optimizer.step()
            if upwards:
                assert float(p["log_scale"].detach()) > MOST_LOG_SCALE + 0.01, "the step should pass the bound"
        return out

    # A rate that moves log_scale by about 0.05 in the first step.
    p = {k: v.double().requires_grad_() for k, v in leaves_of(a, b, 100.0, -10.0, form).items()}
    loss_of_rows(scores_of(p), list(range(a.shape[0])), form).mean().backward()
    rate = float(f"{0.05 / abs(float(p['log_scale'].grad)):.3g}")
    exact, single = trained(torch.float64, rate), trained(torch.float32, rate)
    noise = max(abs(s - e) / max(abs(e), 1e-30) for one, two in zip(single, exact) for s, e in zip(one, two))
    return {"name": name, "rows": a.shape[0], "numbers": a.shape[1], "given_log_scale": given, "rate": rate,
            "leaves": {"a": values(a), "b": values(b)},
            "steps": [[float(f"{v:.9g}") for v in step] for step in exact], "noise": {"steps": float(f"{noise:.3g}")}}


def steps_cases(form: str) -> list[dict[str, Any]]:
    rng = np.random.default_rng(22206)
    # Partners a little nearer than the others, which lie at a right angle: a
    # larger scale tells them apart better, in both forms.
    rows, noise = np.eye(6), rng.normal(0.0, 0.004, (2, 6, 12))
    a = rounded(np.hstack([rows, 0 * rows]) + noise[0])
    b = rounded(np.hstack([0.03 * rows, rows]) + noise[1])
    return [steps_case("wants_larger", form, a, b, True),
            steps_case("wants_smaller", form, drawn(rng, 6, 4), drawn(rng, 6, 4), False)]


def payload() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_matching_pairs_fixtures.py",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
    } | {form: {"cases": cases(form), "steps": steps_cases(form)} for form in FORMS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = payload()
    args.output.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.output.name}")
    for form in FORMS:
        for c in [*data[form]["cases"], *data[form]["steps"]]:
            print(f"  {form:8} {c['name']:14}", "  ".join(f"{k} {v:.1e}" for k, v in c["noise"].items()))


if __name__ == "__main__":
    main()
