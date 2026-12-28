"""PyTorch fixtures for the average per character (text to speech's pitch).

The Engine's DurationAverageModule (cyxwiz/sequential.h) takes one value per
frame v [B, Tm], optionally a weight per frame w [B, Tm], and whole durations
d [B, Tt] (0 on padded characters), and gives [B, Tt, 1]: for each character

    sum of v x w over its frames / sum of w over its frames,  0 where the
    weights sum to 0

w is 1 without weights. A row's characters own its first sum(d) frames, in
order; one whose durations sum past Tm is cut there. Here each character's
frames are taken as a slice and averaged in float64, one character at a time.
Frames no character owns hold NaN (stored as null), in v and in w.

The "round_trip" case is torch.repeat_interleave of one value per character:
its average is that value again.

    python generate_duration_average_fixtures.py      (in an environment with torch)
"""

import json
import math
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "duration_average_pytorch.json"


def tensor_json(t):
    return {"shape": list(t.shape),
            "values": [None if math.isnan(v) else v for v in t.to(torch.float64).reshape(-1).tolist()]}


def average(v, w, d):
    out = torch.zeros(d.shape[0], d.shape[1], 1, dtype=torch.float64)
    for b in range(d.shape[0]):
        start = 0
        for t, frames in enumerate(d[b].tolist()):
            own = slice(start, min(start + frames, v.shape[1]))
            start += frames
            weight = w[b, own]
            if weight.numel() > 0 and float(weight.sum()) != 0.0:
                out[b, t, 0] = torch.sum(v[b, own] * weight) / torch.sum(weight)
    return out


def case(name, durations, frames, seed, weights=None, values=None):
    generator = torch.Generator().manual_seed(seed)
    d = torch.tensor(durations, dtype=torch.long)
    batch = d.shape[0]
    # Values float32 holds exactly.
    v = torch.randn(batch, frames, generator=generator, dtype=torch.float32).double() if values is None else values
    if weights == "voiced":
        w = (torch.rand(batch, frames, generator=generator) < 0.6).double()
    elif weights == "any":
        w = torch.rand(batch, frames, generator=generator, dtype=torch.float32).double()
    elif weights is None:
        w = torch.ones(batch, frames, dtype=torch.float64)
    else:
        w = torch.tensor(weights, dtype=torch.float64)
    for b, row in enumerate(d.tolist()):
        v[b, sum(row):] = float("nan")
        w[b, sum(row):] = float("nan")
    result = {"name": name, "values": tensor_json(v), "durations": durations, "output": tensor_json(average(v, w, d))}
    if weights is not None:
        result["weights"] = tensor_json(w)
    return result


def main():
    rows = [[3, 1, 4, 2, 5], [2, 6, 1, 0, 0], [4, 0, 0, 0, 0]]
    per_character = torch.tensor([[1.5, -0.25, 0.0, 2.0], [0.75, -3.0, 0.5, 0.0]], dtype=torch.float64)
    spans = torch.tensor([[2, 3, 1, 4], [1, 5, 2, 0]])
    repeated = torch.zeros(2, 12, dtype=torch.float64)
    for b in range(2):
        row = torch.repeat_interleave(per_character[b], spans[b])
        repeated[b, :row.numel()] = row
    cases = [
        # Padding on both axes: characters of 0 frames, frames nobody owns.
        case("padded", rows, 17, 1),
        case("voiced", rows, 17, 2, weights="voiced"),
        case("weighted", rows, 15, 3, weights="any"),
        # A character without a voiced frame, one with a single one, and a row
        # whose weights are all 0.
        case("unvoiced_character", [[2, 3, 2], [3, 3, 1]], 7, 4,
             weights=[[1, 1, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0]]),
        # A real character of 0 frames between others, and one with them all.
        case("zero_and_all", [[3, 0, 4], [0, 7, 0]], 7, 5, weights="voiced"),
        case("one_character", [[6], [1]], 6, 6),
        case("many_frames", [[180, 1, 319], [250, 250, 0]], 500, 7, weights="voiced"),
        # The first row's durations pass the frames: cut there, so its last
        # character has none left.
        case("cut_row", [[4, 4, 3], [2, 2, 2]], 8, 8, weights="any"),
        case("round_trip", spans.tolist(), 12, 9, values=repeated),
    ]
    OUT.write_text(json.dumps({"schema_version": 1, "torch_version": torch.__version__.split("+")[0], "cases": cases})
                   + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}: {len(cases)} cases, {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
