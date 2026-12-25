#!/usr/bin/env python3
"""A model that tells classes apart, trained by PyTorch (TOFIX251 251.21e).

The graph of tests/test_speaker_graph_training.cpp: padded token rows, each with
its own number of tokens,

    Embedding -> Conv1d 3 (stride 2, padding 1) -> ReLU -> Squeeze-Excitation
    -> Attentive Pool (context) -> Linear ("Voice") -> Cosine Dense -> Angular
    Margin Loss

The layers are the formulas of generate_speaker_layer_fixtures.py. Every row runs
alone here, cut to its own length, so no padding exists on this side; the Engine
runs the padded batch at once and must give the same numbers.

float64, SGD with momentum, five epochs of four batches in file order: 20 steps.
The margin grows with the epoch: 0 in the first, half in the second, whole from
the third on. The Validation rows' loss always has the whole margin. After each
epoch the equal error rate of every pair of the Validation rows is taken on the
numbers "Voice" gives (their cosine), by generate_pair_verification_fixtures.py's
count, and so for the Test rows.

Written: the rows (Train, then Validation, then Test, as a split in file order
takes them), the starting parameters, each step's loss, and after each epoch
every parameter, and the loss, the equal error rate and its threshold of the
Validation and of the Test rows. Parameters are named "<graph node>/<the Engine
module's key>", in the Engine's layouts (they are torch's own here).

The start is one PyTorch itself holds over the 20 steps (rounding_nudge.py): a
nudged start also gives the same equal error rates, so that no two pairs change
places where the rate is read. The rate falls and rises over the epochs: the best
epoch is neither the last one nor the one with the lowest loss.

Run it with the oracle venv (see the computation_truth README), then record the
fixture:

    <venv>/Scripts/python generate_speaker_graph_fixtures.py
    py -3.12 scripts/checks/check_oracle_fixtures.py . --update speaker_graph_pytorch.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from generate_pair_verification_fixtures import verification
from generate_speaker_layer_fixtures import attentive_pool, cosine_dense, margin_loss, squeeze_excitation
from rounding_nudge import first_seed_that_holds, nudged_apart, record

OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "speaker_graph_pytorch.json"

SEED = 25141
EPOCHS, BATCH = 5, 4
TRAIN, VALIDATION, TEST = 16, 12, 12  # rows: 16 / 12 / 12 of 40
CLASSES, VOCABULARY, TOKENS = 4, 15, 12
WIDTH, FILTERS, SQUEEZE, ATTENTION, VOICE = 5, 8, 4, 3, 6
SCALE, MARGIN, GROW_EPOCHS = 12.0, 0.3, 3
LEARNING_RATE, MOMENTUM = 0.02, 0.9
TOLERANCE = {"atol": 2e-5, "rtol": 1e-4}

Parameters = dict[str, torch.Tensor]


def start_of(generator: torch.Generator) -> Parameters:
    def drawn(*shape: int, size: float) -> torch.Tensor:
        # What the Engine's float32 weights can hold.
        return (size * torch.randn(shape, generator=generator, dtype=torch.float32)).double()

    return {
        "Embedding/weight": drawn(VOCABULARY, WIDTH, size=1.0),
        "Conv/weights": drawn(FILTERS, WIDTH, 3, size=0.3),
        "Conv/bias": drawn(FILTERS, size=0.1),
        "Gate/reduce_weight": drawn(SQUEEZE, FILTERS, size=0.5),
        "Gate/reduce_bias": drawn(SQUEEZE, size=0.1),
        "Gate/expand_weight": drawn(FILTERS, SQUEEZE, size=0.5),
        "Gate/expand_bias": drawn(FILTERS, size=0.1),
        "Pool/attention_weight": drawn(ATTENTION, 3 * FILTERS, size=0.4),
        "Pool/attention_bias": drawn(ATTENTION, size=0.1),
        "Pool/score_weight": drawn(FILTERS, ATTENTION, size=0.6),
        "Pool/score_bias": drawn(FILTERS, size=0.1),
        "Voice/weight": drawn(VOICE, 2 * FILTERS, size=0.4),
        "Voice/bias": drawn(VOICE, size=0.1),
        "People/weight": drawn(CLASSES, VOICE, size=0.5),
    }


def of(p: Parameters, node: str) -> Parameters:
    return {name.split("/")[1]: value for name, value in p.items() if name.startswith(node + "/")}


def voices(p: Parameters, tokens: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    """What "Voice" gives each row, the row run alone."""
    out = []
    for row, length in zip(tokens, lengths):
        x = F.embedding(row[:length], p["Embedding/weight"]).T[None]
        x = F.relu(F.conv1d(x, p["Conv/weights"], p["Conv/bias"], stride=2, padding=1)).transpose(1, 2)
        steps = [x.shape[1]]
        x = squeeze_excitation({"x": x} | of(p, "Gate"), steps, F.relu, torch.sigmoid)
        x = attentive_pool({"x": x} | of(p, "Pool"), steps, True)
        out.append(F.linear(x, p["Voice/weight"], p["Voice/bias"]))
    return torch.cat(out)


def loss_of(p: Parameters, rows: dict[str, Any], margin: float) -> torch.Tensor:
    scores = cosine_dense(voices(p, rows["tokens"], rows["lengths"]), p["People/weight"], SCALE)
    return margin_loss(scores, rows["classes"], SCALE, margin, "mean")


def margin_in(epoch: int) -> float:
    return MARGIN if epoch >= GROW_EPOCHS else MARGIN * (epoch - 1) / (GROW_EPOCHS - 1)


def rows_of(generator: torch.Generator, first: int, count: int, noise: float) -> dict[str, Any]:
    """Rows whose tokens lean to their class's own few; every class in turn."""
    classes = torch.tensor([(first + i) % CLASSES for i in range(count)])
    lengths = torch.randint(1, TOKENS + 1, (count,), generator=generator)
    lengths[0], lengths[1] = TOKENS, 1  # the whole row, and one token
    own = 1 + 3 * classes[:, None] + torch.randint(0, 3, (count, TOKENS), generator=generator)
    other = torch.randint(1, VOCABULARY, (count, TOKENS), generator=generator)
    tokens = torch.where(torch.rand((count, TOKENS), generator=generator) < noise, other, own)
    tokens[torch.arange(TOKENS)[None, :] >= lengths[:, None]] = 0  # the padding, which no row holds
    return {"tokens": tokens, "lengths": lengths.tolist(), "classes": classes}


def part(rows: dict[str, Any], start: int, count: int) -> dict[str, Any]:
    return {"tokens": rows["tokens"][start:start + count], "lengths": rows["lengths"][start:start + count],
            "classes": rows["classes"][start:start + count]}


def pairs_of(p: Parameters, rows: dict[str, Any]) -> dict[str, float]:
    """The equal error rate, its threshold and the detection cost of every pair."""
    with torch.no_grad():
        numbers = voices(p, rows["tokens"], rows["lengths"]).numpy()
    found = verification(numbers.astype(np.float32), rows["classes"].numpy(), True, 1)
    return {key: found[key] for key in ("equal_error_rate", "threshold", "min_detection_cost")}


def train(start: Parameters, parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    p = {name: value.clone().requires_grad_() for name, value in start.items()}
    optimizer = torch.optim.SGD(list(p.values()), lr=LEARNING_RATE, momentum=MOMENTUM)
    run: dict[str, Any] = {"losses": [], "held": {}, "epochs": []}
    for epoch in range(1, EPOCHS + 1):
        for first in range(0, TRAIN, BATCH):
            optimizer.zero_grad()
            loss = loss_of(p, part(parts["train"], first, BATCH), margin_in(epoch))
            loss.backward()
            optimizer.step()
            run["losses"].append(float(loss.detach()))
        run["held"][epoch] = {name: value.detach().clone() for name, value in p.items()}
        after = {"margin": margin_in(epoch)}
        for name in ("validation", "test"):
            with torch.no_grad():
                # The mean of the batches' means: they are of one size.
                after[name] = {"loss": float(loss_of(p, parts[name], MARGIN))} | pairs_of(p, parts[name])
        run["epochs"].append(after)
    return run


def rates_of(run: dict[str, Any]) -> list[float]:
    return [e[name]["equal_error_rate"] for e in run["epochs"] for name in ("validation", "test")]


def tells(run: dict[str, Any]) -> bool:
    """The best epoch by the equal error rate is one of its own: neither the
    last nor the one with the lowest loss, and no other epoch ties with it."""
    rates = [e["validation"]["equal_error_rate"] for e in run["epochs"]]
    losses = [e["validation"]["loss"] for e in run["epochs"]]
    best = int(np.argmin(rates))
    return rates.count(rates[best]) == 1 and best != len(rates) - 1 and best != int(np.argmin(losses)) and best > 0


def attempt(seed: int):
    generator = torch.Generator().manual_seed(seed)
    start = start_of(generator)
    parts = {"train": rows_of(generator, 0, TRAIN, 0.35), "validation": rows_of(generator, 0, VALIDATION, 0.55),
             "test": rows_of(generator, 0, TEST, 0.55)}
    run = train(start, parts)
    if not tells(run):
        return None, float("inf")

    def again(moved: Parameters) -> dict[int, Parameters]:
        other = train(moved, parts)
        if not np.allclose(rates_of(other), rates_of(run), rtol=0.0, atol=1e-9):
            raise ArithmeticError("a nudge changes an equal error rate")
        return other["held"]

    try:
        return (start, parts, run), nudged_apart(again, start, run["held"], TOLERANCE)
    except ArithmeticError:
        return None, float("inf")


def plain(tensor: torch.Tensor) -> dict[str, Any]:
    return {"shape": list(tensor.shape), "values": [float(f"{v:.12g}") for v in tensor.reshape(-1).tolist()]}


def main() -> None:
    seed, (start, parts, run), apart = first_seed_that_holds(SEED, attempt, tries=2000)
    everything = [parts[name] for name in ("train", "validation", "test")]
    fixture = {
        "summary": "token rows -> Conv1d -> Squeeze-Excitation -> Attentive Pool -> Linear -> Cosine Dense, trained 20 "
                   "steps with an Angular Margin Loss whose margin grows, each row alone",
        "torch_version": torch.__version__, "numpy_version": np.__version__, "python_version": sys.version.split()[0],
        "seed": seed, "nudged": record(apart), "tolerance": TOLERANCE,
        "optimizer": {"learning_rate": LEARNING_RATE, "momentum": MOMENTUM},
        "epochs": EPOCHS, "batch_size": BATCH, "tokens": TOKENS, "vocabulary": VOCABULARY,
        "sizes": {"embedding": WIDTH, "filters": FILTERS, "squeeze": SQUEEZE, "attention": ATTENTION, "voice": VOICE,
                  "classes": CLASSES},
        "scale": SCALE, "margin": MARGIN, "grow_epochs": GROW_EPOCHS,
        "rows": {"train": TRAIN, "validation": VALIDATION, "test": TEST},
        "x": torch.cat([rows["tokens"] for rows in everything]).tolist(),
        "y": torch.cat([rows["classes"] for rows in everything]).tolist(),
        "parameters": {name: plain(value) for name, value in start.items()},
        "losses": run["losses"], "after_epoch": run["epochs"],
        "held": {str(epoch): {name: plain(value) for name, value in held.items()} for epoch, held in run["held"].items()},
    }
    OUTPUT.write_text(json.dumps(fixture, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.name}: seed {seed}, loss {run['losses'][0]:.4f} -> {run['losses'][-1]:.4f}")
    for e in run["epochs"]:
        print(f"  margin {e['margin']:.2f}: " + "; ".join(
            f"{name} loss {e[name]['loss']:.4f}, equal error rate {e[name]['equal_error_rate']:.4f} at "
            f"{e[name]['threshold']:.4f}" for name in ("validation", "test")))


if __name__ == "__main__":
    main()
