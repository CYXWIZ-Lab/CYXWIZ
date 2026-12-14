"""PyTorch fixtures for pooling over time that reads each row's length.

The Engine's SequencePoolLayer (cyxwiz/layers/pooling.h) behind Global Avg Pool
(statistics mean, or mean and std) and Global Max Pool on a batch-first
[N, T, F] sequence padded at the end, each row holding lengths[b] real steps:

    valid = arange(T)[None, :] < lengths[:, None]          (True: a real step)
    count = lengths.clamp(1, T)
    mean  = where(valid, x, 0).sum(1) / count
    max   = where(valid, x, -inf).max(1).values             (torch.max(dim): the
            gradient goes to the first step holding the maximum), 0 for a row
            with no real step
    std   = sqrt(where(valid, x - mean, 0).pow(2).sum(1) / count + 1e-5)
            (population std, the epsilon inside the root)
    mean and std: cat([mean, std], dim=1)

Without lengths every step is real (x.mean(1), x.max(1).values,
sqrt(x.var(1, unbiased=False) + 1e-5)). The padded steps hold values larger
than every real one (1000), so a max that read them would give 1000. A tie
case puts equal values in a row, compared against torch.max(dim)'s gradient
(one step, the first); another has three equal maxima not starting at step 0,
and real steps equal to the padding's value. NaN among the real steps (stored
as 0 with its index in "nan_at": JSON has no NaN): torch.max(dim) gives NaN
with the gradient at the first NaN step, and the mean and std are NaN; a NaN
in the padding is never read. A row with lengths 0 pools to 0 with no gradient (the
Engine's guard; the batchers never give one). Each case stores the input, the
lengths (none: every step is real), the output, a fixed upstream gradient and
dL/dx, all computed in float64.

    python generate_sequence_pool_fixtures.py      (in an environment with torch)
"""

import json
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "sequence_pool_pytorch.json"
EPS = 1e-5
PAD = 1000.0


def tensor_json(t):
    # JSON has no NaN: a NaN is stored as 0 and its flat index in "nan_at".
    shape = list(t.shape)
    t = t.detach().to(torch.float64).contiguous().reshape(-1)
    nan = torch.isnan(t)
    out = {"shape": shape, "values": [round(v, 9) for v in torch.where(nan, 0.0, t).tolist()]}
    if nan.any():
        out["nan_at"] = torch.nonzero(nan).reshape(-1).tolist()
    return out


def pool(x, lengths, statistic):
    batch, steps, _ = x.shape
    if lengths is None:
        lengths = torch.full((batch,), steps, dtype=torch.long)
    valid = (torch.arange(steps)[None, :] < lengths[:, None])[:, :, None]
    count = lengths.clamp(1, steps).to(x.dtype)[:, None]
    if statistic == "max":
        values = torch.where(valid, x, torch.full_like(x, float("-inf"))).max(dim=1).values
        any_real = valid.any(dim=1)
        return torch.where(any_real, values, torch.zeros_like(values))
    mean = torch.where(valid, x, torch.zeros_like(x)).sum(dim=1) / count
    if statistic == "mean":
        return mean
    centred = torch.where(valid, x - mean[:, None, :], torch.zeros_like(x))
    std = torch.sqrt(centred.pow(2).sum(dim=1) / count + EPS)
    return torch.cat([mean, std], dim=1)


def make_case(name, statistic, batch, steps, features, lengths, seed, ties=False, edit=None):
    torch.manual_seed(seed)
    x = torch.randn(batch, steps, features, dtype=torch.float64)
    if ties:
        x = torch.round(x * 2.0) / 2.0  # few distinct values: equal maxima within a row
    if lengths is not None:
        for b, n in enumerate(lengths):
            x[b, n:, :] = PAD
    if edit is not None:
        edit(x)
    x.requires_grad_(True)
    length_tensor = None if lengths is None else torch.tensor(lengths, dtype=torch.long)
    y = pool(x, length_tensor, statistic)
    grad = torch.randn_like(y)
    y.backward(grad)
    case = {
        "name": name, "statistic": statistic, "epsilon": EPS,
        "input": tensor_json(x), "output": tensor_json(y),
        "grad_output": tensor_json(grad), "grad_input": tensor_json(x.grad),
    }
    if lengths is not None:
        case["lengths"] = lengths
    return case


def main():
    cases = []
    for statistic, seed in (("mean", 1), ("max", 2), ("mean_std", 3)):
        cases.append(make_case(statistic + "_padded", statistic, 3, 7, 4, [7, 3, 1], seed))
        cases.append(make_case(statistic + "_unpadded", statistic, 2, 5, 3, None, seed + 10))
        cases.append(make_case(statistic + "_wide_padded", statistic, 4, 33, 13, [33, 20, 2, 17], seed + 20))
        cases.append(make_case(statistic + "_empty_row", statistic, 2, 4, 3, [4, 0], seed + 30))
    cases.append(make_case("max_ties", "max", 3, 9, 5, [9, 6, 4], 41, ties=True))

    def late_ties(x):
        # Three equal maxima, the first not at step 0; and in row 1 real steps
        # equal to the padding's value, which must not win the gradient.
        x[0, [2, 5, 7], 1] = 9.0
        x[1, [1, 3, 4], 2] = 9.0
        x[1, [2, 4], 3] = PAD

    cases.append(make_case("max_ties_late", "max", 2, 8, 4, [8, 6], 42, edit=late_ties))

    def real_nans(x):
        # NaN among real steps (two in row 0, feature 1: the first at step 2)
        # and one in row 1's padding (never read).
        x[0, 2, 1] = float("nan")
        x[0, 4, 1] = float("nan")
        x[1, 3, 0] = float("nan")
        x[1, 5, 2] = float("nan")

    for statistic, seed in (("max", 43), ("mean", 44), ("mean_std", 45)):
        cases.append(make_case(statistic + "_nan", statistic, 2, 6, 3, [6, 4], seed, edit=real_nans))
    OUT.write_text(json.dumps({"schema_version": 1, "torch_version": torch.__version__, "cases": cases}))
    print(f"wrote {OUT} ({len(cases)} cases, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
