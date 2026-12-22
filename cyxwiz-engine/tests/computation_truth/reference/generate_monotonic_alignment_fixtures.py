"""Reference fixtures for Monotonic Alignment (monotonic alignment search, MAS).

The Engine's MonotonicAlignmentModule (cyxwiz/sequential.h) finds, for each
row, the monotonic path of tokens over frames with the highest total score
(Glow-TTS / VITS / Grad-TTS) and returns each token's frames along it. The
reference is the straight VITS loops (monotonic_align/core.pyx), here in NumPy
float32 scalars, one add per cell, max_neg = -1e9:

    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            v_cur = max_neg if x == y else value[y - 1, x]
            v_prev = (0 if y == 0 else max_neg) if x == 0 else value[y - 1, x - 1]
            value[y, x] += max(v_prev, v_cur)
    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[y, index] = 1
        if index != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
            index -= 1

value is the score S of one row cropped to its own frames t_y and tokens t_x.
Fed the same S (float32 values, written exactly), the Engine's durations are
the same integers.

The score from the model's per-token means mu [B, Tt, F] and the recordings'
frames y [B, Tm, F] is Grad-TTS's unit-variance Gaussian log-likelihood,
S[b, j, t] = -0.5 |y_bj|^2 + y_bj . mu_bt - 0.5 |mu_bt|^2 - 0.5 F log(2 pi),
computed here in float64 (the Engine: float32, within 1e-5).

Cases ("score_cases", S [B, Tm, Tt] given): random S; integer S with exact ties
at decision cells; all-zero S (every cell a tie); Tt = Tm (one frame each);
Tt = 1 (every frame to the one token); padding on both axes with large values
in the padded cells (read, they would pull the path); one row much shorter than
the other; frame counts that are not a multiple of the Engine's frames per
evaluation. "score_from_means": mu, y and S. "templates": each token a
distinct Mel template, the frames its templates repeated by known durations
plus small noise, the means the templates: MAS must return the known
durations exactly (checked here on the float32 S as well).

    python generate_monotonic_alignment_fixtures.py      (in an environment with numpy)
"""

import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "monotonic_alignment_reference.json"
MAX_NEG = np.float32(-1e9)


def mas_row(value, t_x, t_y):
    """The VITS loops on one row's score value [frames, tokens] (float32)."""
    v = value[:t_y, :t_x].astype(np.float32).copy()
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            v_cur = MAX_NEG if x == y else v[y - 1, x]
            if x == 0:
                v_prev = np.float32(0.0) if y == 0 else MAX_NEG
            else:
                v_prev = v[y - 1, x - 1]
            v[y, x] = np.float32(v[y, x] + max(v_prev, v_cur))
    durations = np.zeros(t_x, dtype=np.int64)
    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        durations[index] += 1
        if index != 0 and (index == y or v[y - 1, index] < v[y - 1, index - 1]):
            index -= 1
    return durations


def mas(score, token_lengths, frame_lengths):
    """score [B, Tm, Tt] float32 -> durations [B, Tt], 0 on padded tokens."""
    batch, _, tokens = score.shape
    out = np.zeros((batch, tokens), dtype=np.int64)
    for b in range(batch):
        t_x, t_y = token_lengths[b], frame_lengths[b]
        assert 1 <= t_x <= t_y, "a row needs at least as many frames as tokens"
        out[b, :t_x] = mas_row(score[b], t_x, t_y)
        assert int(out[b].sum()) == t_y
    return out


def score_of(means, frames):
    """Grad-TTS's log prior in float64: [B, Tm, Tt]."""
    mu = means.astype(np.float64)
    y = frames.astype(np.float64)
    features = mu.shape[2]
    y_square = -0.5 * np.sum(y * y, axis=2)[:, :, None]
    mu_square = -0.5 * np.sum(mu * mu, axis=2)[:, None, :]
    y_mu = np.einsum("bjf,btf->bjt", y, mu)
    return y_square + y_mu + mu_square - 0.5 * features * math.log(2.0 * math.pi)


def floats_json(a):
    a = np.asarray(a)
    return {"shape": list(a.shape), "values": [float(v) for v in a.astype(np.float64).reshape(-1)]}


def ints_json(a):
    a = np.asarray(a)
    return {"shape": list(a.shape), "values": [int(v) for v in a.reshape(-1)]}


def padded(score, token_lengths, frame_lengths, fill):
    """Large values in every padded cell: a path that read one would go there."""
    s = score.copy()
    for b in range(s.shape[0]):
        s[b, frame_lengths[b]:, :] = fill
        s[b, :, token_lengths[b]:] = fill
    return s


def score_case(name, score, token_lengths, frame_lengths):
    score = np.asarray(score, dtype=np.float32)
    durations = mas(score, token_lengths, frame_lengths)
    return {"name": name, "score": floats_json(score), "token_lengths": list(map(int, token_lengths)),
            "frame_lengths": list(map(int, frame_lengths)), "durations": ints_json(durations)}


def ties_at_decisions(score, token_lengths, frame_lengths):
    """How many decision cells the backtrack met with value[y-1, i] == value[y-1, i-1]."""
    ties = 0
    for b in range(score.shape[0]):
        t_x, t_y = token_lengths[b], frame_lengths[b]
        v = score[b, :t_y, :t_x].astype(np.float32).copy()
        for y in range(t_y):
            for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
                v_cur = MAX_NEG if x == y else v[y - 1, x]
                v_prev = (np.float32(0.0) if y == 0 else MAX_NEG) if x == 0 else v[y - 1, x - 1]
                v[y, x] = np.float32(v[y, x] + max(v_prev, v_cur))
        index = t_x - 1
        for y in range(t_y - 1, 0, -1):
            if index != 0 and index != y and v[y - 1, index] == v[y - 1, index - 1]:
                ties += 1
            if index != 0 and (index == y or v[y - 1, index] < v[y - 1, index - 1]):
                index -= 1
    return ties


def main():
    rng = np.random.default_rng(251)
    cases = []

    s = rng.standard_normal((3, 13, 5)).astype(np.float32) * 2.0
    cases.append(score_case("random", s, [5, 5, 5], [13, 13, 13]))

    # Small integers: many sums are equal, exactly, at the backtrack's
    # decision cells (a tie stays on the same token).
    s = rng.integers(0, 2, size=(3, 11, 4)).astype(np.float32)
    assert ties_at_decisions(s, [4, 4, 4], [11, 11, 11]) > 0, "no exact tie at a decision cell: change the seed"
    cases.append(score_case("ties", s, [4, 4, 4], [11, 11, 11]))

    # Every path scores the same: the path keeps the last token until it must.
    cases.append(score_case("all_ties", np.zeros((2, 9, 4), np.float32), [4, 3], [9, 9]))

    s = rng.standard_normal((2, 6, 6)).astype(np.float32)
    cases.append(score_case("tokens_equal_frames", s, [6, 6], [6, 6]))

    s = rng.standard_normal((2, 7, 1)).astype(np.float32)
    cases.append(score_case("one_token", s, [1, 1], [7, 5]))

    tl, fl = [5, 3, 1, 4], [12, 7, 3, 9]
    s = padded(rng.standard_normal((4, 12, 5)).astype(np.float32), tl, fl, 1000.0)
    cases.append(score_case("padding_both_axes", s, tl, fl))

    tl, fl = [6, 2], [41, 6]
    s = padded(rng.standard_normal((2, 41, 6)).astype(np.float32), tl, fl, 1000.0)
    cases.append(score_case("one_row_much_shorter", s, tl, fl))

    # Frame counts 1 to 3 past a multiple of 4, tokens to the frame count.
    tl, fl = [20, 13, 9], [67, 50, 21]
    s = padded((rng.standard_normal((3, 67, 20)) * 3.0).astype(np.float32), tl, fl, 1000.0)
    cases.append(score_case("wide", s, tl, fl))

    s = rng.standard_normal((2, 5, 3)).astype(np.float32)
    cases.append(score_case("few_frames", s, [3, 2], [5, 2]))

    # The score from the means and the frames.
    means = rng.standard_normal((2, 4, 5)).astype(np.float32)
    frames = rng.standard_normal((2, 9, 5)).astype(np.float32)
    score_from_means = {"name": "score_from_means", "means": floats_json(means), "frames": floats_json(frames),
                        "score": floats_json(score_of(means, frames))}

    # Templates: the known durations come back exactly.
    features = 8
    known = np.array([[3, 1, 4, 2, 5], [2, 6, 1, 3, 0]], dtype=np.int64)
    tl = [5, 4]
    fl = [int(r.sum()) for r in known]
    tm = max(fl)
    templates = rng.standard_normal((2, 5, features)).astype(np.float32) * 2.0
    frames = np.zeros((2, tm, features), dtype=np.float32)
    for b in range(2):
        rows = np.repeat(templates[b, :tl[b]], known[b, :tl[b]], axis=0)
        frames[b, :rows.shape[0]] = rows + 0.01 * rng.standard_normal(rows.shape).astype(np.float32)
    s32 = score_of(templates, frames).astype(np.float32)
    assert (mas(s32, tl, fl) == known).all(), "the reference does not find the known durations"
    template_case = {"name": "templates", "means": floats_json(templates), "frames": floats_json(frames),
                     "token_lengths": tl, "frame_lengths": fl, "durations": ints_json(known)}

    OUT.write_text(json.dumps({"schema_version": 1, "numpy_version": np.__version__, "score_cases": cases,
                               "score_from_means": score_from_means, "templates": template_case}))
    print(f"wrote {OUT} ({len(cases)} score cases, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
