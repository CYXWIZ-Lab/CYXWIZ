#!/usr/bin/env python3
"""A voice model with Conv1D blocks on its characters and its frames, trained
and speaking in PyTorch (TOFIX251 251.20a).

The graph is VoiceGraph of tests/paired_speech_graph_test_util.h, from torch's
own modules and run one recording at a time, cut to its own characters and
frames, so no padding exists on this side:

  characters  Embedding + the speaker's Embedding -> TransformerEncoderLayer ->
              block(3); block(k) of x is LayerNorm(x + Conv1d k (ReLU (Conv1d k (x)))),
              both padded to keep the length
  aligner     Linear to the Mel bins (the means); the durations are the monotonic
              alignment search of the means against the recording's frames
              (generate_monotonic_alignment_fixtures.mas_row), with no gradient
  prior       each mean repeated by its duration, mean squared error
  durations   Conv1d 3 -> ReLU -> LayerNorm -> Linear 1, mean squared error
              against log(1 + duration), weight 0.1
  frames      the characters repeated by the durations -> TransformerEncoderLayer
              -> block(5) -> Linear to the bins, mean absolute error

Each loss is the mean over the batch's real values. float64, SGD (learning rate
0.05, momentum 0.9), 10 steps over three batches in turn. Written: the batches,
the starting parameters, the first step's gradients, each step's three losses
and durations, every parameter after steps 1, 5 and 10; then what the model
speaks after step 10, by its own durations round((e^p - 1) / speed), at least 1.
Parameters are named "<graph node>/<the Engine module's key>". The start is one
PyTorch itself holds over the steps (rounding_nudge.py), and one whose spoken
durations are not within MARGIN of a half.

    py -3.12 generate_speech_conv_fixtures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from engine_names import named
from generate_monotonic_alignment_fixtures import mas_row, score_of
from rounding_nudge import first_seed_that_holds, nudged_apart, record

OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "speech_conv_pytorch.json"

SEED = 25123
STEPS = 10
HELD = (1, 5, 10)
TOLERANCE = {"atol": 2e-5, "rtol": 1e-4}
LEARNING_RATE, MOMENTUM = 0.05, 0.9
WIDTH, HEADS, FEEDFORWARD, BINS, DURATION_WIDTH = 8, 2, 16, 12, 6
DURATION_WEIGHT = 0.1
SPECIALS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
TOKENS = SPECIALS + list(" abcdehilorstwy")
SPEAKERS = ["ann", "bob", "cid"]
# (characters, frames) of each row: rows of 1 and 2 characters and of 3 and 4
# frames, shorter than the kernels.
SIZES = [[(7, 17), (4, 9), (6, 13), (2, 4)], [(5, 11), (1, 3), (9, 20), (3, 14)], [(2, 6), (8, 19), (3, 3), (6, 10)]]
SPOKEN = [("one speed", "the cat sat", "bob", 1.0), ("fast", "a cold day", "ann", 2.0), ("slow", "toy boat", "cid", 0.5),
          ("one character", "a", "bob", 0.25)]
MARGIN = 0.01


class Voice(nn.ModuleDict):
    def __init__(self):
        def encoder():
            return nn.TransformerEncoderLayer(WIDTH, HEADS, FEEDFORWARD, dropout=0.0, batch_first=True)

        def conv(kernel):
            return nn.Conv1d(WIDTH, WIDTH, kernel, padding=kernel // 2)

        super().__init__({
            "Text embedding": nn.Embedding(len(TOKENS), WIDTH), "Speaker embedding": nn.Embedding(len(SPEAKERS), WIDTH),
            "Text encoder": encoder(), "Text conv 1": conv(3), "Text conv 2": conv(3), "Text norm": nn.LayerNorm(WIDTH),
            "Means head": nn.Linear(WIDTH, BINS),
            "Duration conv": nn.Conv1d(WIDTH, DURATION_WIDTH, 3, padding=1),
            "Duration norm": nn.LayerNorm(DURATION_WIDTH), "Duration head": nn.Linear(DURATION_WIDTH, 1),
            "Frame encoder": encoder(), "Frame conv 1": conv(5), "Frame conv 2": conv(5), "Frame norm": nn.LayerNorm(WIDTH),
            "Frames head": nn.Linear(WIDTH, BINS)})

    def over(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return self[name](x.transpose(1, 2)).transpose(1, 2)

    def block(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return self[f"{name} norm"](x + self.over(f"{name} conv 2", self.over(f"{name} conv 1", x).relu()))

    def characters(self, ids: torch.Tensor, speaker: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One row's characters [1, T, D] and predicted log(1 + duration) [T]."""
        x = self["Text embedding"](ids)[None] + self["Speaker embedding"](speaker)[None, None]
        x = self.block("Text", self["Text encoder"](x))
        return x, self["Duration head"](self["Duration norm"](self.over("Duration conv", x).relu()))[0, :, 0]

    def mel(self, x: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
        frames = torch.repeat_interleave(x[0], durations, dim=0)[None]
        return self["Frames head"](self.block("Frame", self["Frame encoder"](frames)))[0]


def snapshot(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: t.clone() for name, t in tensors.items()}


def batches_of() -> list[list[dict[str, torch.Tensor]]]:
    return [[{"text": torch.randint(len(SPECIALS), len(TOKENS), (characters,)), "speaker": torch.randint(len(SPEAKERS), ()),
              "audio": torch.randn(frames, BINS, dtype=torch.float32).double()} for characters, frames in sizes]
            for sizes in SIZES]


def step_of(model: Voice, rows: list[dict[str, torch.Tensor]]) -> tuple[list[torch.Tensor], list[list[int]]]:
    """The batch's Mel, prior and duration losses, and each row's durations."""
    sums, counts, found = [0.0, 0.0, 0.0], [0, 0, 0], []
    for row in rows:
        x, predicted = model.characters(row["text"], row["speaker"])
        means, audio = model["Means head"](x)[0], row["audio"]
        score = score_of(means.detach().numpy()[None], audio.numpy()[None])[0]
        durations = torch.from_numpy(mas_row(score, len(row["text"]), len(audio)))
        found.append(durations.tolist())
        parts = ((model.mel(x, durations) - audio).abs(), (torch.repeat_interleave(means, durations, dim=0) - audio) ** 2,
                 (predicted - torch.log1p(durations.double())) ** 2)
        for i, part in enumerate(parts):
            sums[i] = sums[i] + part.sum()
            counts[i] += part.numel()
    return [s / n for s, n in zip(sums, counts)], found


def train(start: dict[str, torch.Tensor], batches, make=Voice, step_of=step_of, weights=(1.0, 1.0, DURATION_WEIGHT),
          steps: int = STEPS, held=HELD) -> dict[str, Any]:
    """`make`'s model from `start`; `step_of` gives a batch's losses, each
    counted by its weight, and what else is compared at every step."""
    model = make().double()
    parameters = named(model, lambda p: p.data)
    for name, p in parameters.items():
        p.copy_(start[name])
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
    run: dict[str, Any] = {"model": model, "losses": [], "durations": [], "held": {}}
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        losses, found = step_of(model, batches[(step - 1) % len(batches)])
        sum(w * loss for w, loss in zip(weights, losses)).backward()
        if step == 1:
            run["gradients"] = snapshot(named(model, lambda p: p.grad))
        optimizer.step()
        run["losses"].append([float(v.detach()) for v in losses])
        run["durations"].append(found)
        if step in held:
            run["held"][step] = snapshot(parameters)
    return run


def speak(model: Voice, said=SPOKEN, decoder_reads=lambda x, case: x) -> list[dict[str, Any]] | None:
    """What the model says of `said`, its decoder on what `decoder_reads` makes
    of the characters; None when a duration could round either way."""
    spoken = []
    with torch.no_grad():
        for case in said:
            name, text, speaker, speed = case[:4]
            ids = torch.tensor([TOKENS.index(c) for c in text])
            x, predicted = model.characters(ids, torch.tensor(SPEAKERS.index(speaker)))
            frames = torch.expm1(predicted) / speed
            if float((frames - frames.floor() - 0.5).abs().min()) < MARGIN:
                return None
            durations = (frames + 0.5).floor().clamp(min=1).long()
            spoken.append({"name": name, "text": text, "speaker": speaker, "speed": speed,
                           "frames": durations.tolist(),
                           "mel": plain(model.mel(decoder_reads(x, case), durations))})
    return spoken


def plain(tensor: torch.Tensor) -> dict[str, Any]:
    return {"shape": list(tensor.shape), "values": tensor.detach().reshape(-1).tolist()}


def attempt(seed: int):
    torch.manual_seed(seed)
    batches = batches_of()
    model = Voice()
    with torch.no_grad():
        model["Duration head"].bias.fill_(1.2)  # about two frames a character
    # The Engine holds float32 weights: start from what it can hold.
    start = {n: p.double() for n, p in named(model, lambda p: p.data).items()}
    run = train(start, batches)
    spoken = speak(run["model"])
    if spoken is None:
        return None, math.inf
    apart = nudged_apart(lambda moved: train(moved, batches)["held"], start, run["held"], TOLERANCE)
    return (batches, start, run, spoken), apart


def main() -> None:
    seed, (batches, start, run, spoken), apart = first_seed_that_holds(SEED, attempt)
    first, last = run["losses"][0], run["losses"][-1]
    print(f"Mel, prior and duration loss {first} -> {last}")
    print("spoken frames", [s["frames"] for s in spoken])
    fixture = {
        "summary": "a voice model with Conv1D blocks on its characters and frames, 10 steps, each recording alone",
        "torch_version": torch.__version__, "seed": seed, "nudged": record(apart), "tolerance": TOLERANCE,
        "optimizer": {"learning_rate": LEARNING_RATE, "momentum": MOMENTUM},
        "tokens": TOKENS, "bins": BINS,
        "batches": [[{"text": row["text"].tolist(), "speaker": int(row["speaker"]), "audio": plain(row["audio"])}
                     for row in rows] for rows in batches],
        "parameters": {n: plain(p) for n, p in start.items()},
        "parameter_gradients": {n: plain(g) for n, g in run["gradients"].items()},
        "losses": run["losses"], "durations": run["durations"],
        "held": {str(step): {n: plain(p) for n, p in held.items()} for step, held in run["held"].items()},
        "spoken": spoken,
    }
    OUTPUT.write_text(json.dumps(fixture) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.name} ({OUTPUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
