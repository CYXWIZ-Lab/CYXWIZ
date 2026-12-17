#!/usr/bin/env python3
"""PyTorch fixtures for branched graphs (TOFIX140 A2): Split fans a tensor out
into two branches that merge again. Each case stores the input, every Linear
layer's weight [out, in] and bias, a fixed upstream gradient, the forward
output and the gradients PyTorch computes for the input and every layer.

Split follows the node's contract: Output 1 = the first split_size entries
along dim, Output 2 = the rest, i.e. torch.split(x, [s, n - s], dim).

The split_broadcast_* cases merge a size-1 slice with the rest: Add, Multiply
and Average broadcast it as torch does, and the slice's gradient is summed
over the broadcast axis.

The multi_head_cases (TOFIX251 251.15) are graphs with several losses: a
trunk feeds a head per loss, each loss reads the labels, and the graph trains
on the sum of each loss times its weight. Each stores the input, the target,
every layer's weight and bias, each head's prediction and loss, the total,
and the gradients of the total for the input and every layer. Their own seed
keeps the cases above as they were.

    py -3.12 generate_branch_graph_fixtures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

SCHEMA_VERSION = 1
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent.parent / "fixtures" / "branch_graph_pytorch.json"
)


def plain(tensor: torch.Tensor) -> dict[str, Any]:
    value = tensor.detach().contiguous()
    return {"shape": list(value.shape), "values": value.reshape(-1).tolist()}


def split(x: torch.Tensor, size: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    first, second = torch.split(x, [size, x.shape[dim] - size], dim)
    return first, second


TOLERANCE = {"absolute": 1e-5, "relative": 1e-4}
# An element-wise merge and one Linear: float32 rounding only.
BROADCAST_TOLERANCE = {"absolute": 1e-6, "relative": 1e-6}


def case(name: str, split_size: int, dim: int, layers: dict[str, torch.nn.Linear],
         x: torch.Tensor, forward, grad_shape: tuple[int, ...],
         tolerance: dict[str, float] = TOLERANCE) -> dict[str, Any]:
    x = x.clone().requires_grad_(True)
    output = forward(x)
    grad = torch.randn(grad_shape)
    output.backward(grad)
    return {
        "name": name,
        "split_size": split_size,
        "dim": dim,
        "input": plain(x),
        "output": plain(output),
        "grad_output": plain(grad),
        "grad_input": plain(x.grad),
        "layers": {
            layer_name: {
                "weight": plain(layer.weight),
                "bias": plain(layer.bias),
                "grad_weight": plain(layer.weight.grad),
                "grad_bias": plain(layer.bias.grad),
            }
            for layer_name, layer in layers.items()
        },
        "tolerance": tolerance,
    }


def build() -> list[dict[str, Any]]:
    torch.manual_seed(140)
    cases = []

    # Split 2 | 4 -> Dense A (3), Dense B (3) -> Concatenate -> Dense C (2).
    a, b, c = torch.nn.Linear(2, 3), torch.nn.Linear(4, 3), torch.nn.Linear(6, 2)

    def split_concat(x):
        first, second = split(x, 2, 1)
        return c(torch.cat([a(first), b(second)], 1))

    cases.append(case("split_concat", 2, 1, {"Dense A": a, "Dense B": b, "Dense C": c},
                      torch.randn(4, 6), split_concat, (4, 2)))

    # Split 2 | 4 with Output 2 unused: its gradient is zero.
    d = torch.nn.Linear(2, 3)
    cases.append(case("split_one_branch", 2, 1, {"Dense A": d},
                      torch.randn(4, 6), lambda x: d(split(x, 2, 1)[0]), (4, 3)))

    # Split 3 | 3 on dim -1 -> Dense A (2), Dense B (2) -> Add.
    e, f = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)

    def split_add(x):
        first, second = split(x, 3, -1)
        return e(first) + f(second)

    cases.append(case("split_add_last_dim", 3, -1, {"Dense A": e, "Dense B": f},
                      torch.randn(4, 6), split_add, (4, 2)))

    # Tensor Batch MatMul (TOFIX140 Group C): rows [N, 5, 3] split 2 | 3 into
    # A [2, 3] and B [3, 3]; torch.bmm(A, B) [2, 3] -> flatten -> Dense C (2).
    g = torch.nn.Linear(6, 2)

    def split_bmm(x):
        first, second = split(x, 2, 1)
        return g(torch.bmm(first, second).flatten(1))

    cases.append(case("split_bmm", 2, 1, {"Dense C": g}, torch.randn(4, 5, 3), split_bmm, (4, 2)))

    # No Split: the data itself feeds three branches (the multi-branch example
    # graph, examples/cyxgraph/branching): Dense A1 -> ReLU -> Dense A2, plus a
    # Projection, Add -> ReLU; Wide -> Tanh; Concatenate -> Dense C.
    a1, a2, p = torch.nn.Linear(6, 5), torch.nn.Linear(5, 5), torch.nn.Linear(6, 5)
    w, cc = torch.nn.Linear(6, 3), torch.nn.Linear(8, 2)

    def fanout(x):
        deep = torch.relu(a2(torch.relu(a1(x))) + p(x))
        return cc(torch.cat([deep, torch.tanh(w(x))], 1))

    cases.append(case("fanout_residual_concat", 0, 1,
                      {"Dense A1": a1, "Dense A2": a2, "Projection": p, "Wide": w, "Dense C": cc},
                      torch.randn(4, 6), fanout, (4, 2)))

    # Broadcasting merges (appended: the cases above keep their values).
    # Rows [N, 4, 3] split 1 | 3 on the steps: Add (Output 2 [3, 3], Output 1
    # [1, 3]) -> Flatten -> Dense C (2).
    h = torch.nn.Linear(9, 2)

    def broadcast_add(x):
        first, second = split(x, 1, 1)
        return h(torch.flatten(second + first, 1))

    cases.append(case("split_broadcast_add", 1, 1, {"Dense C": h}, torch.randn(4, 4, 3), broadcast_add, (4, 2),
                      BROADCAST_TOLERANCE))

    # Multiply with the size-1 input first: Output 1 [1, 3] * Output 2 [3, 3].
    m = torch.nn.Linear(9, 2)

    def broadcast_multiply(x):
        first, second = split(x, 1, 1)
        return m(torch.flatten(first * second, 1))

    cases.append(case("split_broadcast_multiply", 1, 1, {"Dense C": m}, torch.randn(4, 4, 3), broadcast_multiply,
                      (4, 2), BROADCAST_TOLERANCE))

    # On the features: rows [N, 3, 4] split 1 | 3 on dim 2, Average (Output 2
    # [3, 3], Output 1 [3, 1]).
    v = torch.nn.Linear(9, 2)

    def broadcast_average(x):
        first, second = split(x, 1, 2)
        return v(torch.flatten((second + first) / 2, 1))

    cases.append(case("split_broadcast_average_features", 1, 2, {"Dense C": v}, torch.randn(4, 3, 4),
                      broadcast_average, (4, 2), BROADCAST_TOLERANCE))
    return cases


MULTI_HEAD_TOLERANCE = {"absolute": 1e-6, "relative": 1e-6}


def build_multi_head() -> list[dict[str, Any]]:
    torch.manual_seed(251)
    cases = []

    # Data -> Trunk (5) -> ReLU -> Head A (2) -> MSE (weight 1) and
    # -> Head B (2) -> L1 (weight 0.5), both on the labels [4, 2].
    trunk, head_a, head_b = torch.nn.Linear(6, 5), torch.nn.Linear(5, 2), torch.nn.Linear(5, 2)
    x = torch.randn(4, 6).requires_grad_(True)
    target = torch.randn(4, 2)
    hidden = torch.relu(trunk(x))
    prediction_a, prediction_b = head_a(hidden), head_b(hidden)
    losses = [
        {"head": "Head A", "loss": "mse", "weight": 1.0,
         "value": torch.nn.functional.mse_loss(prediction_a, target)},
        {"head": "Head B", "loss": "l1", "weight": 0.5,
         "value": torch.nn.functional.l1_loss(prediction_b, target)},
    ]
    total = sum(loss["weight"] * loss["value"] for loss in losses)
    total.backward()
    layers = {"Trunk": trunk, "Head A": head_a, "Head B": head_b}
    cases.append({
        "name": "trunk_two_heads",
        "input": plain(x),
        "target": plain(target),
        "predictions": {"Head A": plain(prediction_a), "Head B": plain(prediction_b)},
        "losses": [{"head": loss["head"], "loss": loss["loss"], "weight": loss["weight"],
                    "value": loss["value"].item()} for loss in losses],
        "total": total.item(),
        "grad_input": plain(x.grad),
        "layers": {
            layer_name: {
                "weight": plain(layer.weight),
                "bias": plain(layer.bias),
                "grad_weight": plain(layer.weight.grad),
                "grad_bias": plain(layer.bias.grad),
            }
            for layer_name, layer in layers.items()
        },
        "tolerance": MULTI_HEAD_TOLERANCE,
    })
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generator": "generate_branch_graph_fixtures.py",
        "torch_version": torch.__version__,
        "cases": build(),
        "multi_head_cases": build_multi_head(),
    }
    args.output.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(payload['cases'])} cases to {args.output}")


if __name__ == "__main__":
    main()
