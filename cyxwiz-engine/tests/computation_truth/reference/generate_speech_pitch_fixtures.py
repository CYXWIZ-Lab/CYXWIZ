#!/usr/bin/env python3
"""The voice model of generate_speech_conv_fixtures.py that reads the
recordings' pitch, trained in PyTorch (TOFIX251 251.20b).

The graph is VoiceGraph with AddPitch of tests/paired_speech_graph_test_util.h:

  average     each character's mean of its voiced frames' pitch (the frames the
              aligner gives it), 0 without a voiced frame; no gradient
  sum         the characters + Conv1d 3 (average), padded to keep the length:
              only the decoder reads it
  pitch       Linear 1 on the characters before the sum, mean squared error
              against the average, weight 0.1

One recording at a time, cut to its own characters and frames, so no padding
exists on this side. The pitch and the voiced marks are drawn here as the speech
batch gives them (already normalized), with two traps: the frames marked
unvoiced hold large values, which no average may count, and one recording has no
voiced frame at all. float64, SGD (learning rate 0.05, momentum 0.9), 20 steps
over three batches in turn. Written: the batches, the starting parameters, the
first step's gradients, each step's four losses, durations and averages, every
parameter after steps 1, 10 and 20; then what the model speaks after step 20:
the characters read its pitch head's own values in the average's place, moved by
some semitones, each ln 2 / 12 over the speaker's std (PITCH_SCALE, made up: one
speaker was never heard voiced and takes the whole set's). The start is one
PyTorch itself holds over the steps (rounding_nudge.py).

    py -3.12 generate_speech_pitch_fixtures.py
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
from generate_speech_conv_fixtures import (BINS, DURATION_WEIGHT, LEARNING_RATE, MOMENTUM, SPEAKERS, TOKENS, WIDTH, Voice,
                                           batches_of, plain, speak, train)
from rounding_nudge import first_seed_that_holds, nudged_apart, record

OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "speech_pitch_pytorch.json"

SEED = 25220
STEPS = 20
HELD = (1, 10, 20)
TOLERANCE = {"atol": 2e-5, "rtol": 1e-4}
PITCH_WEIGHT = 0.1
UNVOICED = 40.0  # what an unvoiced frame holds
SILENT = (1, 2)  # batch, row of the recording without a voiced frame
# The mean and std of ln Hz and the voiced frames they are over: the whole set's, and each speaker's.
PITCH_SCALE = {"whole": [5.1, 0.35, 900], "speakers": [[5.3, 0.125, 400], [4.8, 0.2, 500], [0.0, 1.0, 0]]}
# name, text, speaker, speed, semitones
SPOKEN = [("at its own pitch", "the cat sat", "bob", 1.0, 0.0), ("4 semitones up", "the cat sat", "bob", 1.0, 4.0),
          ("7 semitones down", "a cold day", "ann", 1.0, -7.0),
          ("an octave up, a speaker without a pitch of their own", "toy boat", "cid", 0.5, 12.0)]


class PitchVoice(Voice):
    def __init__(self):
        super().__init__()
        self["Pitch conv"] = nn.Conv1d(1, WIDTH, 3, padding=1)
        self["Pitch head"] = nn.Linear(WIDTH, 1)


def average_of(pitch: torch.Tensor, voiced: torch.Tensor, durations: list[int]) -> torch.Tensor:
    """One value per character [T]: the plain mean of its voiced frames."""
    out, at = [], 0
    for frames in durations:
        own = pitch[at : at + frames][voiced[at : at + frames] > 0]
        out.append(own.mean() if own.numel() else pitch.new_zeros(()))
        at += frames
    return torch.stack(out)


def step_of(model: PitchVoice, rows: list[dict[str, torch.Tensor]]) -> tuple[list[torch.Tensor], dict[str, list]]:
    """The batch's Mel, prior, duration and pitch losses; each row's durations
    and averages."""
    sums, counts, found = [0.0] * 4, [0] * 4, {"durations": [], "averages": []}
    for row in rows:
        x, predicted = model.characters(row["text"], row["speaker"])
        means, audio = model["Means head"](x)[0], row["audio"]
        score = score_of(means.detach().numpy()[None], audio.numpy()[None])[0]
        durations = torch.from_numpy(mas_row(score, len(row["text"]), len(audio)))
        average = average_of(row["pitch"], row["voiced"], durations.tolist())
        found["durations"].append(durations.tolist())
        found["averages"].append(average.tolist())
        with_pitch = x + model.over("Pitch conv", average[None, :, None])
        parts = ((model.mel(with_pitch, durations) - audio).abs(),
                 (torch.repeat_interleave(means, durations, dim=0) - audio) ** 2,
                 (predicted - torch.log1p(durations.double())) ** 2,
                 (model["Pitch head"](x)[0, :, 0] - average) ** 2)
        for i, part in enumerate(parts):
            sums[i] = sums[i] + part.sum()
            counts[i] += part.numel()
    return [s / n for s, n in zip(sums, counts)], found


def pitched(batches) -> list[list[dict[str, torch.Tensor]]]:
    for b, rows in enumerate(batches):
        for r, row in enumerate(rows):
            frames = len(row["audio"])
            row["voiced"] = (torch.rand(frames) < 0.6).double() * float((b, r) != SILENT)
            row["pitch"] = torch.where(row["voiced"] > 0, torch.randn(frames, dtype=torch.float32).double(), UNVOICED)
    return batches


def run_from(start, batches) -> dict[str, Any]:
    return train(start, batches, PitchVoice, step_of, (1.0, 1.0, DURATION_WEIGHT, PITCH_WEIGHT), STEPS, HELD)


def with_spoken_pitch(model: PitchVoice):
    """The characters with the pitch head's own values, moved by the case's semitones."""

    def read(x: torch.Tensor, case) -> torch.Tensor:
        _, std, frames = PITCH_SCALE["speakers"][SPEAKERS.index(case[2])]
        shift = case[4] * math.log(2) / 12 / (std if frames else PITCH_SCALE["whole"][1])
        return x + model.over("Pitch conv", model["Pitch head"](x) + shift)

    return read


def attempt(seed: int):
    torch.manual_seed(seed)
    batches = pitched(batches_of())
    start = {n: p.double() for n, p in named(PitchVoice(), lambda p: p.data).items()}
    run = run_from(start, batches)
    return (batches, start, run), nudged_apart(lambda moved: run_from(moved, batches)["held"], start, run["held"], TOLERANCE)


def main() -> None:
    seed, (batches, start, run), apart = first_seed_that_holds(SEED, attempt)
    print(f"Mel, prior, duration and pitch loss {run['losses'][0]} -> {run['losses'][-1]}")
    zeros = sum(v == 0.0 for step in run["durations"] for row in step["averages"] for v in row)
    print(f"characters without a voiced frame over the steps: {zeros}")
    spoken = speak(run["model"], SPOKEN, with_spoken_pitch(run["model"]))
    if spoken is None:
        raise ValueError("a spoken duration could round either way: choose another text")
    print("spoken frames", [s["frames"] for s in spoken])
    fixture = {
        "summary": "a voice model that reads each character's voiced pitch, 20 steps, each recording alone",
        "torch_version": torch.__version__, "seed": seed, "nudged": record(apart), "tolerance": TOLERANCE,
        "optimizer": {"learning_rate": LEARNING_RATE, "momentum": MOMENTUM}, "tokens": TOKENS, "bins": BINS,
        "pitch_scale": PITCH_SCALE,
        "batches": [[{"text": row["text"].tolist(), "speaker": int(row["speaker"]), "audio": plain(row["audio"]),
                      "pitch": row["pitch"].tolist(), "voiced": row["voiced"].tolist()} for row in rows] for rows in batches],
        "parameters": {n: plain(p) for n, p in start.items()},
        "parameter_gradients": {n: plain(g) for n, g in run["gradients"].items()},
        "losses": run["losses"], "durations": [step["durations"] for step in run["durations"]],
        "averages": [step["averages"] for step in run["durations"]],
        "held": {str(step): {n: plain(p) for n, p in held.items()} for step, held in run["held"].items()},
        "spoken": [{**s, "semitones": case[4]} for s, case in zip(spoken, SPOKEN)],
    }
    OUTPUT.write_text(json.dumps(fixture) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.name} ({OUTPUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
