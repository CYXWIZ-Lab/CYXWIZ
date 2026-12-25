#!/usr/bin/env python3
"""Conv1D, 1-D pools, Flatten, an LSTM and a Transformer Encoder in graphs that
branch and in chains, trained by PyTorch (TOFIX251 251.20a).

Each case is a torch.nn model run one row at a time, each row cut to its own
length, so no padding exists on this side. A row shorter than a branch's window
has no step there: the pool or the LSTM after it gives 0. The Engine runs the padded batch
at once and must give the same numbers.

  text_cnn_345_padded       Embedding -> Conv1d of 3, 4 and 5 (no padding) ->
                            ReLU -> max over the row's steps, joined -> Linear;
                            rows of 3 and 4 tokens under the longer windows
  conv1d_residual_padded    Embedding -> Conv1d 3 -> ReLU, plus Conv1d 5 of it
                            -> mean over the row's steps -> Linear
  conv1d_residual_strided   the same sum of Conv1d 3 stride 2 padding 1 and
                            Conv1d 1 stride 2, both of the Embedding
  flatten_two_branches      rows of 10 values: Conv1d 3 -> flatten, and Conv1d
                            5 -> max pool 2 -> flatten, joined -> Linear; its
                            weights are torch's own flatten(1) order
  lstm_beside_conv1d        Embedding -> LSTM's last own step, beside Conv1d 3
                            -> ReLU -> max, joined -> Linear
  conv1d_into_lstm          a chain: Embedding -> Conv1d 5 stride 2 (no padding)
                            -> ReLU -> LSTM's last step -> Linear; rows of 3 and
                            4 tokens leave the LSTM no step
  conv1d_into_transformer   a chain: Embedding -> Conv1d 5 (no padding) ->
                            TransformerEncoderLayer -> mean -> Linear; the same rows
  conv1d_after_transformer  a chain: Embedding -> TransformerEncoderLayer ->
                            Conv1d 3 -> LayerNorm -> LSTM's last step -> Linear

float64, mean squared error, SGD (learning rate 0.05, momentum 0.9), 20 steps
over three batches in turn. Written for each case: the batches, the starting
parameters, the first step's output and every gradient, the loss of each step,
and every parameter after steps 1, 10 and 20. Parameters are named "<graph
node>/<the Engine module's key>"; no value is reordered. The start is one
PyTorch itself holds over the 20 steps (rounding_nudge.py).

    py -3.12 generate_conv1d_paths_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from engine_names import named
from rounding_nudge import first_seed_that_holds, nudged_apart, record

OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "conv1d_paths_pytorch.json"

SEED = 25121
STEPS = 20
HELD = (1, 10, 20)
TOLERANCE = {"atol": 2e-5, "rtol": 1e-4}
LEARNING_RATE, MOMENTUM = 0.05, 0.9
VOCABULARY, WIDTH, TOKENS = 15, 4, 12
ROW_VALUES, OUTPUTS = 10, 2
LENGTHS = [[12, 3, 7, 5], [9, 12, 4, 6], [3, 8, 12, 10]]


def over_steps(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor | None:
    """conv of one row [1, C, L]; None when the row is shorter than the window."""
    span = conv.kernel_size[0] - 2 * conv.padding[0]
    return conv(x) if x.shape[2] >= span else None


def pooled(steps: torch.Tensor | None, channels: int, how: str) -> torch.Tensor:
    if steps is None:
        return torch.zeros(1, channels, dtype=torch.float64)
    return steps.amax(2) if how == "max" else steps.mean(2)


class TextCnn(nn.ModuleDict):
    def __init__(self):
        super().__init__({"Embedding": nn.Embedding(VOCABULARY, WIDTH), "Conv 3": nn.Conv1d(WIDTH, 5, 3),
                          "Conv 4": nn.Conv1d(WIDTH, 5, 4), "Conv 5": nn.Conv1d(WIDTH, 5, 5),
                          "Out": nn.Linear(15, OUTPUTS)})

    def forward(self, row):
        x = self["Embedding"](row).transpose(1, 2)
        parts = []
        for name in ("Conv 3", "Conv 4", "Conv 5"):
            steps = over_steps(self[name], x)
            parts.append(pooled(None if steps is None else steps.relu(), 5, "max"))
        return self["Out"](torch.cat(parts, 1))


class Residual(nn.ModuleDict):
    def __init__(self, strided: bool):
        super().__init__({"Embedding": nn.Embedding(VOCABULARY, WIDTH),
                          "Conv a": nn.Conv1d(WIDTH, 5, 3, stride=2 if strided else 1, padding=1),
                          "Conv b": nn.Conv1d(WIDTH, 5, 1, stride=2) if strided else nn.Conv1d(5, 5, 5, padding=2),
                          "Out": nn.Linear(5, OUTPUTS)})
        self.strided = strided

    def forward(self, row):
        x = self["Embedding"](row).transpose(1, 2)
        a = self["Conv a"](x).relu()
        return self["Out"](pooled(a + self["Conv b"](x if self.strided else a), 5, "mean"))


class TwoFlattens(nn.ModuleDict):
    def __init__(self):
        super().__init__({"Conv a": nn.Conv1d(1, 3, 3), "Conv b": nn.Conv1d(1, 4, 5, padding=2),
                          "Out": nn.Linear(3 * 8 + 4 * 5, OUTPUTS)})

    def forward(self, row):
        x = row[:, None, :]
        half = nn.functional.max_pool1d(self["Conv b"](x), 2)
        return self["Out"](torch.cat((self["Conv a"](x).flatten(1), half.flatten(1)), 1))


class LstmBesideConv(nn.ModuleDict):
    def __init__(self):
        super().__init__({"Embedding": nn.Embedding(VOCABULARY, WIDTH), "Reader": nn.LSTM(WIDTH, 6, batch_first=True),
                          "Conv": nn.Conv1d(WIDTH, 5, 3, padding=1), "Out": nn.Linear(11, OUTPUTS)})

    def forward(self, row):
        x = self["Embedding"](row)
        last = self["Reader"](x)[0][:, -1]
        return self["Out"](torch.cat((last, pooled(self["Conv"](x.transpose(1, 2)).relu(), 5, "max")), 1))


class ConvIntoLstm(nn.ModuleDict):
    def __init__(self):
        super().__init__({"Embedding": nn.Embedding(VOCABULARY, WIDTH), "Conv": nn.Conv1d(WIDTH, 5, 5, stride=2),
                          "Reader": nn.LSTM(5, 6, batch_first=True), "Out": nn.Linear(6, OUTPUTS)})

    def forward(self, row):
        steps = over_steps(self["Conv"], self["Embedding"](row).transpose(1, 2))
        if steps is None:
            return self["Out"](torch.zeros(1, 6, dtype=torch.float64))
        return self["Out"](self["Reader"](steps.relu().transpose(1, 2))[0][:, -1])


class ConvIntoTransformer(nn.ModuleDict):
    def __init__(self):
        super().__init__({"Embedding": nn.Embedding(VOCABULARY, WIDTH), "Conv": nn.Conv1d(WIDTH, 6, 5),
                          "Encoder": nn.TransformerEncoderLayer(6, 2, 12, dropout=0.0, batch_first=True),
                          "Out": nn.Linear(6, OUTPUTS)})

    def forward(self, row):
        steps = over_steps(self["Conv"], self["Embedding"](row).transpose(1, 2))
        encoded = None if steps is None else self["Encoder"](steps.transpose(1, 2)).transpose(1, 2)
        return self["Out"](pooled(encoded, 6, "mean"))


class ConvAfterTransformer(nn.ModuleDict):
    def __init__(self):
        super().__init__({"Embedding": nn.Embedding(VOCABULARY, WIDTH),
                          "Encoder": nn.TransformerEncoderLayer(WIDTH, 2, 8, dropout=0.0, batch_first=True),
                          "Conv": nn.Conv1d(WIDTH, 5, 3, padding=1), "Norm": nn.LayerNorm(5),
                          "Reader": nn.LSTM(5, 6, batch_first=True), "Out": nn.Linear(6, OUTPUTS)})

    def forward(self, row):
        steps = self["Conv"](self["Encoder"](self["Embedding"](row)).transpose(1, 2)).transpose(1, 2)
        return self["Out"](self["Reader"](self["Norm"](steps))[0][:, -1])


CASES = {
    "text_cnn_345_padded": TextCnn,
    "conv1d_residual_padded": lambda: Residual(False),
    "conv1d_residual_strided": lambda: Residual(True),
    "flatten_two_branches": TwoFlattens,
    "lstm_beside_conv1d": LstmBesideConv,
    "conv1d_into_lstm": ConvIntoLstm,
    "conv1d_into_transformer": ConvIntoTransformer,
    "conv1d_after_transformer": ConvAfterTransformer,
}


def plain(tensor: torch.Tensor) -> dict[str, Any]:
    return {"shape": list(tensor.shape), "values": tensor.detach().reshape(-1).tolist()}


def batches_of(tokens: bool) -> list[dict[str, Any]]:
    batches = []
    for lengths in LENGTHS:
        if tokens:
            # Token 0 is the padding, and no row holds it.
            x = torch.randint(1, VOCABULARY, (len(lengths), TOKENS))
            for row, length in zip(x, lengths):
                row[length:] = 0
        else:
            x = torch.randn(len(lengths), ROW_VALUES, dtype=torch.float32).double()
        target = torch.randn(len(lengths), OUTPUTS, dtype=torch.float32).double()
        batches.append({"x": x, "target": target, "lengths": lengths if tokens else None})
    return batches


def outputs_of(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
    lengths = batch["lengths"] or [batch["x"].shape[1]] * len(batch["x"])
    return torch.cat([model(row[None, :length]) for row, length in zip(batch["x"], lengths)])


def snapshot(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: t.clone() for name, t in tensors.items()}


def train(build, start: dict[str, torch.Tensor], batches: list[dict[str, Any]]) -> dict[str, Any]:
    model = build().double()
    parameters = named(model, lambda p: p.data)
    for name, p in parameters.items():
        p.copy_(start[name])
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
    run: dict[str, Any] = {"losses": [], "held": {}}
    for step in range(1, STEPS + 1):
        batch = batches[(step - 1) % len(batches)]
        optimizer.zero_grad()
        output = outputs_of(model, batch)
        loss = nn.functional.mse_loss(output, batch["target"])
        loss.backward()
        if step == 1:
            run["output"] = output.detach().clone()
            run["gradients"] = snapshot(named(model, lambda p: p.grad))
        optimizer.step()
        run["losses"].append(float(loss.detach()))
        if step in HELD:
            run["held"][step] = snapshot(parameters)
    return run


def case_of(name: str, build) -> dict[str, Any]:
    def attempt(seed: int):
        torch.manual_seed(seed)
        batches = batches_of(name != "flatten_two_branches")
        # The Engine holds float32 weights: start from what it can hold.
        start = {n: p.double() for n, p in named(build(), lambda p: p.data).items()}
        run = train(build, start, batches)
        apart = nudged_apart(lambda moved: train(build, moved, batches)["held"], start, run["held"], TOLERANCE)
        return (batches, start, run), apart

    print(name)
    seed, (batches, start, run), apart = first_seed_that_holds(SEED, attempt)
    print(f"  loss {run['losses'][0]:.6f} -> {run['losses'][-1]:.6f}")
    return {
        "name": name, "seed": seed, "nudged": record(apart),
        "batches": [{"input": plain(b["x"]), "target": plain(b["target"]),
                     **({"lengths": b["lengths"]} if b["lengths"] else {})} for b in batches],
        "parameters": {n: plain(p) for n, p in start.items()},
        "output": plain(run["output"]),
        "parameter_gradients": {n: plain(g) for n, g in run["gradients"].items()},
        "losses": run["losses"],
        "held": {str(step): {n: plain(p) for n, p in held.items()} for step, held in run["held"].items()},
    }


def main() -> None:
    fixture = {
        "summary": "Conv1D before and beside an LSTM, a Transformer Encoder, Flatten and pools, 20 steps, each row alone",
        "torch_version": torch.__version__,
        "tolerance": TOLERANCE,
        "optimizer": {"learning_rate": LEARNING_RATE, "momentum": MOMENTUM},
        "cases": [case_of(name, build) for name, build in CASES.items()],
    }
    OUTPUT.write_text(json.dumps(fixture) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.name}")


if __name__ == "__main__":
    main()
