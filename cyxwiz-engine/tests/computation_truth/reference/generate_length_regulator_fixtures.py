"""PyTorch fixtures for the Length Regulator (FastSpeech's length regulator).

The Engine's LengthRegulatorModule (cyxwiz/sequential.h) takes token encodings
x [B, Tt, D] and whole durations d [B, Tt] (0 on padded tokens) and gives
frames [B, Tm, D]: each row its tokens in order, token t repeated d[b, t]
times (torch.repeat_interleave), then zero frames up to the batch's frame count
Tm. A row whose durations sum past Tm is cut at Tm. Tm is the frames the output
must match (the recordings' padded length while training), or, when none is
given, the longest row's sum (Speak). Each row's frames, min(sum d, Tm), are
the lengths it makes. The gradient of x comes from autograd through
repeat_interleave; the durations have none.

The Speak rule on a duration head's prediction p [B, Tt]: on a real token
max(1, round(scale x (e^p - 1))) (log1p form) or max(1, round(scale x p))
(frames form), 0 on a padded token. The Engine rounds halves away from zero
(af::round); torch.round rounds them to even, so the reference is
floor(x + 0.5), the same for x >= 0 (below 0.5 both give at least 1 after the
bound), and no case has a value within 1e-3 of a half, where float32 and
float64 could round apart.

Each regulator case stores x, d, the token lengths, Tm (or none), the output,
a fixed upstream gradient and dL/dx, computed in float64; each Speak case p,
the form, the scale, the token lengths and the durations. A "speak" regulator
case reads the Speak rule's durations and no Tm.

    python generate_length_regulator_fixtures.py      (in an environment with torch)
"""

import json
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "length_regulator_pytorch.json"


def tensor_json(t):
    return {"shape": list(t.shape), "values": [round(v, 12) for v in t.detach().to(torch.float64).reshape(-1).tolist()]}


def int_json(t):
    return {"shape": list(t.shape), "values": [int(v) for v in t.reshape(-1).tolist()]}


def regulate(x, d, frames):
    rows = []
    for b in range(x.shape[0]):
        row = torch.repeat_interleave(x[b], d[b], dim=0)[:frames]
        pad = torch.zeros(frames - row.shape[0], x.shape[2], dtype=x.dtype)
        rows.append(torch.cat([row, pad], dim=0))
    return torch.stack(rows)


def speak_durations(p, form, scale, lengths):
    frames = torch.expm1(p) if form == "log1p" else p
    scaled = frames * scale
    # No value near a half: float32 and float64 round alike.
    distance = (scaled - torch.floor(scaled) - 0.5).abs()
    assert bool((distance > 1e-3).all()), "a Speak value lies within 1e-3 of a half: change the seed"
    d = torch.clamp(torch.floor(scaled + 0.5), min=1).to(torch.long)
    valid = torch.arange(p.shape[1])[None, :] < torch.tensor(lengths)[:, None]
    return torch.where(valid, d, torch.zeros_like(d))


def regulator_case(name, durations, lengths, features, seed, frames=None):
    torch.manual_seed(seed)
    d = torch.tensor(durations, dtype=torch.long)
    batch, tokens = d.shape
    x = torch.randn(batch, tokens, features, dtype=torch.float64)
    for b, n in enumerate(lengths):
        assert int(d[b, n:].abs().sum()) == 0, name + ": a padded token has frames"
    sums = d.sum(1)
    count = int(sums.max()) if frames is None else frames
    x.requires_grad_(True)
    y = regulate(x, d, count)
    grad = torch.randn_like(y)
    y.backward(grad)
    case = {
        "name": name, "encodings": tensor_json(x), "durations": int_json(d), "token_lengths": lengths,
        "output": tensor_json(y), "grad_output": tensor_json(grad), "grad_encodings": tensor_json(x.grad),
        "made_lengths": [min(int(s), count) for s in sums.tolist()],
    }
    if frames is not None:
        case["frames"] = frames
    return case


def random_durations(lengths, tokens, generator, high=4):
    rows = []
    for n in lengths:
        row = torch.randint(1, high + 1, (tokens,), generator=generator)
        row[n:] = 0
        rows.append(row.tolist())
    return rows


def speak_case(name, batch, tokens, lengths, form, scale, seed, trailing_one=False, spread=1.5):
    generator = torch.Generator().manual_seed(seed)
    p = (torch.rand(batch, tokens, generator=generator, dtype=torch.float64) * 2.0 - 0.5) * spread
    if form == "frames":
        p = p * 4.0
    p = p.to(torch.float32).to(torch.float64)  # values float32 holds exactly
    d = speak_durations(p, form, scale, lengths)
    shown = p[:, :, None] if trailing_one else p
    return {"name": name, "predicted": tensor_json(shown), "form": form, "scale": scale,
            "token_lengths": lengths, "durations": int_json(d)}


def main():
    generator = torch.Generator().manual_seed(7)
    padded = random_durations([5, 3, 1], 5, generator)
    below = random_durations([6, 4, 2], 6, generator)
    wide = random_durations([17, 11, 3, 9], 17, generator, high=6)
    cases = [
        # Padded tokens get 0 frames; Tm two frames past the longest row, so
        # every row ends in zero frames.
        regulator_case("padded", padded, [5, 3, 1], 4, 1, frames=max(map(sum, padded)) + 2),
        regulator_case("rows_below_frames", below, [6, 4, 2], 3, 2, frames=30),
        regulator_case("one_token", [[4], [2]], [1, 1], 3, 3, frames=4),
        # A real token of 0 frames, and one token holding every frame.
        regulator_case("one_token_every_frame", [[0, 6, 0, 0], [1, 1, 1, 1]], [4, 4], 3, 4, frames=6),
        # A row whose sum (9) passes Tm (5): cut at Tm, its lengths Tm.
        regulator_case("cut_row", [[3, 3, 3], [1, 2, 1]], [3, 3], 3, 5, frames=5),
        # No Tm given: the longest row's sum.
        regulator_case("wide", wide, [17, 11, 3, 9], 8, 6),
    ]

    speak = [
        speak_case("log1p", 3, 6, [6, 4, 1], "log1p", 1.0, 11),
        speak_case("log1p_scaled", 2, 5, [5, 3], "log1p", 1.7, 12),
        speak_case("log1p_slow", 2, 4, [4, 4], "log1p", 0.25, 13, trailing_one=True),
        speak_case("frames", 3, 5, [5, 2, 5], "frames", 1.0, 14),
        speak_case("frames_fast", 2, 6, [6, 1], "frames", 4.0, 15, trailing_one=True),
    ]
    # The regulator reading the Speak rule's durations, no Tm given: the
    # longest row's sum.
    torch.manual_seed(21)
    s = speak[0]
    d = torch.tensor(s["durations"]["values"]).reshape(s["durations"]["shape"])
    case = regulator_case("speak", d.tolist(), s["token_lengths"], 4, 22)
    case["predicted"] = s["predicted"]
    case["form"] = s["form"]
    case["scale"] = s["scale"]
    cases.append(case)

    OUT.write_text(json.dumps({"schema_version": 1, "torch_version": torch.__version__, "cases": cases,
                               "speak_cases": speak}))
    print(f"wrote {OUT} ({len(cases)} regulator and {len(speak)} Speak cases, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
