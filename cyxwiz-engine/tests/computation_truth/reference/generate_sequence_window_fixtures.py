"""PyTorch fixtures for the Conv1D section's windows reading each row's length.

The Engine's Conv1DLayer (cyxwiz/layers/convolution.h, with dilation and
groups) and MaxPool1DLayer / AvgPool1DLayer (cyxwiz/layers/pooling.h) on a
time-first [L, C, N] batch, against torch.nn.functional.conv1d (stride,
padding, dilation, groups), max_pool1d and avg_pool1d (ceil_mode False,
count_include_pad True), in float64.

Unpadded cases: the whole batch through torch: the output, a fixed upstream
gradient's dL/dx, and for Conv1D dL/dW and dL/db. Groups 2, depthwise (groups
= channels) and a depthwise multiplier 2 (groups = channels, twice the
filters); dilation 2 and 3 with strides 1 to 3.

Padded cases (each row holding lengths[b] real steps, the rest of the batch's
L steps holding 1000, larger than every real value, so a window that read them
would show): each row through torch alone, cut to its own steps, as if the
batch had no padding. The row's output fills its own
floor((l + 2p - d(k - 1) - 1) / s) + 1 output steps and the rest are 0; its
dL/dx fills its own steps and the padding gets 0; dL/dW and dL/db add the
rows' own (the upstream gradient after a row's own output steps is never
read). A row too short for the window has no output step: all 0, and no
gradient.

Max pool rules (torch's CPU kernel, update if val > max or isnan(val)): a tie
goes to the first step, a NaN to the last NaN of the window; overlapping
windows add their gradients. A tie case (rounded values, windows overlapping)
and a NaN case (two NaN in one window) are kept; JSON has no NaN, so a NaN is
stored as 0 with its flat index in "nan_at". A padded tie case has real steps
equal to the padding's value next to it.

Section cases: Conv1D (dilation 2) -> ReLU -> MaxPool1D 2 -> Conv1D (groups
2, stride 2) -> AvgPool1D 3 (stride 1, padding 1) -> the closing pool (mean +
std, or max) over each row's own steps; each row alone through torch, a row
with no step left after the windows pooling to 0 (std sqrt(1e-5)), as the
Engine's masked pool. The weights and the outputs' and parameters'
gradients are stored. Three more sections (their layers stored with the case)
empty a row in their first Conv1D (no padding, kernel 5) and then pad it:
Max Pool 1D 2 with padding 1, Avg Pool 1D 2 with padding 1, a Conv1D padded
above "same" (padding 2, kernel 3). torch's formula would give the empty row
steps back there (2p >= the window's span); a row with no step has none, so
it pools to 0 with no gradient, as the row alone (it has no step to run).

Layouts as the Engine holds them: x and outputs [L, C, N] (torch's
[N, C, L].permute(2, 1, 0)); weights [F, C / groups, k], torch's own order;
row-major values.

    python generate_sequence_window_fixtures.py      (in an environment with torch)
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "sequence_window_pytorch.json"
PAD = 1000.0
EPS = 1e-5


def tensor_json(t):
    # JSON has no NaN: a NaN is stored as 0 and its flat index in "nan_at".
    shape = list(t.shape)
    t = t.detach().to(torch.float64).contiguous().reshape(-1)
    nan = torch.isnan(t)
    out = {"shape": shape, "values": [round(v, 10) for v in torch.where(nan, 0.0, t).tolist()]}
    if nan.any():
        out["nan_at"] = torch.nonzero(nan).reshape(-1).tolist()
    return out


def lcn(t):
    """torch [N, C, L] -> the Engine's [L, C, N]."""
    return tensor_json(t.permute(2, 1, 0))


def steps_after(length, k, s, p, d):
    spare = length + 2 * p - d * (k - 1) - 1
    return 0 if spare < 0 else spare // s + 1


def window_op(kind, geometry, weight=None, bias=None):
    k, s, p = geometry["kernel_size"], geometry["stride"], geometry["padding"]
    if kind == "Conv1D":
        d, g = geometry["dilation"], geometry["groups"]
        return lambda x: F.conv1d(x, weight, bias, stride=s, padding=p, dilation=d, groups=g)
    if kind == "MaxPool1D":
        return lambda x: F.max_pool1d(x, k, stride=s, padding=p)
    return lambda x: F.avg_pool1d(x, k, stride=s, padding=p, ceil_mode=False, count_include_pad=True)


def make_window_case(name, kind, geometry, n, c, length, seed, lengths=None, ties=False, edit=None):
    torch.manual_seed(seed)
    x = torch.randn(n, c, length, dtype=torch.float64)
    if ties:
        x = torch.round(x * 2.0) / 2.0  # few distinct values: equal maxima within a window
    params = {}
    weight = bias = None
    if kind == "Conv1D":
        f, g = geometry["filters"], geometry["groups"]
        weight = (torch.randn(f, c // g, geometry["kernel_size"], dtype=torch.float64) * 0.4).requires_grad_(True)
        if geometry["use_bias"]:
            bias = (torch.randn(f, dtype=torch.float64) * 0.1).requires_grad_(True)
        params["weights"] = weight
        if bias is not None:
            params["bias"] = bias
    if lengths is not None:
        for b, own in enumerate(lengths):
            x[b, :, own:] = PAD
    if edit is not None:
        edit(x)
    op = window_op(kind, geometry, weight, bias)
    k, s, p = geometry["kernel_size"], geometry["stride"], geometry["padding"]
    d = geometry.get("dilation", 1)
    out_steps = steps_after(length, k, s, p, d)
    channels_out = geometry["filters"] if kind == "Conv1D" else c
    torch.manual_seed(seed + 1000)
    upstream = torch.randn(n, channels_out, out_steps, dtype=torch.float64)
    x.requires_grad_(True)
    if lengths is None:
        y = op(x)
        y.backward(upstream)
        dx = x.grad
    else:
        y = torch.zeros(n, channels_out, out_steps, dtype=torch.float64)
        dx = torch.zeros_like(x)
        for b, own in enumerate(lengths):
            own_out = steps_after(own, k, s, p, d)
            if own_out == 0:
                continue  # no output step: 0, and no gradient
            row = x.detach()[b:b + 1, :, :own].clone().requires_grad_(True)
            row_y = op(row)
            assert row_y.shape[2] == own_out
            row_y.backward(upstream[b:b + 1, :, :own_out])
            y[b, :, :own_out] = row_y.detach()[0]
            dx[b, :, :own] = row.grad[0]
    case = {
        "name": name, "layer": kind, "geometry": geometry,
        "input": lcn(x), "output": lcn(y), "grad_output": lcn(upstream), "grad_input": lcn(dx),
    }
    if lengths is not None:
        case["lengths"] = lengths
    if params:
        case["parameters"] = {key: tensor_json(value) for key, value in params.items()}
        case["parameter_gradients"] = {key: tensor_json(value.grad) for key, value in params.items()}
    return case


def conv(filters, k, s, p, d, g, use_bias=True):
    return {"filters": filters, "kernel_size": k, "stride": s, "padding": p, "dilation": d, "groups": g,
            "use_bias": use_bias}


def pool(k, s, p):
    return {"kernel_size": k, "stride": s, "padding": p}


SECTION = [
    ("Conv1D", conv(6, 3, 1, 2, 2, 1)),
    ("ReLU", {}),
    ("MaxPool1D", pool(2, 2, 0)),
    ("Conv1D", conv(4, 3, 2, 1, 1, 2)),
    ("AvgPool1D", pool(3, 1, 1)),
]


def close_pool(x, statistic):
    """[1, C, L] -> [1, C] (max) or [1, 2C] (mean then population std)."""
    if x.shape[2] == 0:
        c = x.shape[1]
        if statistic == "max":
            return torch.zeros(1, c, dtype=x.dtype)
        return torch.cat([torch.zeros(1, c, dtype=x.dtype), torch.full((1, c), EPS ** 0.5, dtype=x.dtype)], dim=1)
    if statistic == "max":
        return x.max(dim=2).values
    mean = x.mean(dim=2)
    return torch.cat([mean, torch.sqrt(x.var(dim=2, unbiased=False) + EPS)], dim=1)


def make_section_case(name, statistic, n, c, length, lengths, seed, layers=None):
    own_layers = layers is not None
    layers = SECTION if layers is None else layers
    torch.manual_seed(seed)
    x = torch.randn(n, c, length, dtype=torch.float64)
    for b, own in enumerate(lengths):
        x[b, :, own:] = PAD
    channels = c
    params = []
    for kind, geometry in layers:
        if kind != "Conv1D":
            continue
        weight = (torch.randn(geometry["filters"], channels // geometry["groups"], geometry["kernel_size"],
                              dtype=torch.float64) * 0.4).requires_grad_(True)
        bias = (torch.randn(geometry["filters"], dtype=torch.float64) * 0.1).requires_grad_(True)
        params.append((weight, bias))
        channels = geometry["filters"]
    width = channels if statistic == "max" else 2 * channels
    torch.manual_seed(seed + 1000)
    upstream = torch.randn(n, width, dtype=torch.float64)
    y = torch.zeros(n, width, dtype=torch.float64)
    dx = torch.zeros_like(x)
    for b, own in enumerate(lengths):
        row = x[b:b + 1, :, :own].clone().requires_grad_(True)
        h, steps, conv_at = row, own, 0
        for kind, geometry in layers:
            if kind == "ReLU":
                h = torch.relu(h)
                continue
            k, s, p = geometry["kernel_size"], geometry["stride"], geometry["padding"]
            steps = steps_after(steps, k, s, p, geometry.get("dilation", 1))
            if steps == 0:
                h = h[:, :, :0]
                if kind == "Conv1D":
                    h = torch.zeros(1, geometry["filters"], 0, dtype=x.dtype)
                break
            if kind == "Conv1D":
                weight, bias = params[conv_at]
                h = window_op(kind, geometry, weight, bias)(h)
            else:
                h = window_op(kind, geometry)(h)
            if kind == "Conv1D":
                conv_at += 1
        if h.shape[1] != channels:  # stopped before the last Conv1D: its channels
            h = torch.zeros(1, channels, 0, dtype=x.dtype)
        pooled = close_pool(h, statistic)
        y[b] = pooled.detach()[0]
        if pooled.requires_grad:
            pooled.backward(upstream[b:b + 1])
            dx[b, :, :own] = row.grad[0]
    names = [f"conv{i + 1}" for i in range(len(params))]
    case = {
        "name": name, "statistic": statistic, "epsilon": EPS, "lengths": lengths,
        "input": lcn(x), "output": tensor_json(y), "grad_output": tensor_json(upstream), "grad_input": lcn(dx),
        "parameters": {f"{names[i]}.{key}": tensor_json(t)
                       for i, (w, bb) in enumerate(params) for key, t in (("weights", w), ("bias", bb))},
        "parameter_gradients": {f"{names[i]}.{key}": tensor_json(t.grad if t.grad is not None else torch.zeros_like(t))
                                for i, (w, bb) in enumerate(params) for key, t in (("weights", w), ("bias", bb))},
    }
    if own_layers:
        case["layers"] = [{"layer": kind, "geometry": g} for kind, g in layers]
    return case


def main():
    cases = []
    # Conv1D: dilation, groups, depthwise, the whole batch
    cases.append(make_window_case("conv_d2", "Conv1D", conv(4, 3, 1, 2, 2, 1), 2, 3, 12, 1))
    cases.append(make_window_case("conv_g2_s2", "Conv1D", conv(6, 3, 2, 1, 1, 2), 2, 4, 11, 2))
    cases.append(make_window_case("conv_depthwise_d2", "Conv1D", conv(4, 5, 1, 4, 2, 4), 2, 4, 13, 3))
    cases.append(make_window_case("conv_depthwise_m2_nobias", "Conv1D", conv(6, 3, 1, 0, 1, 3, False), 2, 3, 9, 4))
    cases.append(make_window_case("conv_s3_d3", "Conv1D", conv(3, 3, 3, 1, 3, 1), 3, 2, 20, 5))
    # Conv1D on padded rows: each row as it computes alone
    cases.append(make_window_case("conv_d2_padded", "Conv1D", conv(4, 3, 1, 2, 2, 1), 3, 3, 12, 11, [12, 7, 3]))
    cases.append(make_window_case("conv_g2_s2_padded", "Conv1D", conv(6, 3, 2, 1, 1, 2), 3, 4, 11, 12, [11, 6, 2]))
    cases.append(make_window_case("conv_depthwise_padded", "Conv1D", conv(4, 5, 1, 4, 2, 4), 2, 4, 13, 13, [13, 5]))
    cases.append(make_window_case("conv_short_row", "Conv1D", conv(3, 5, 1, 0, 2, 1), 2, 2, 10, 14, [10, 4]))
    # Max / Avg Pool 1D
    cases.append(make_window_case("max_k2_s2", "MaxPool1D", pool(2, 2, 0), 2, 3, 10, 21))
    cases.append(make_window_case("max_k3_s2_p1", "MaxPool1D", pool(3, 2, 1), 2, 3, 11, 22))
    cases.append(make_window_case("max_k4_s1_p2", "MaxPool1D", pool(4, 1, 2), 2, 2, 9, 23))
    cases.append(make_window_case("max_ties_k3_s1_p1", "MaxPool1D", pool(3, 1, 1), 2, 4, 12, 24, ties=True))

    def nans(x):
        # Two NaN in the windows of row 0, channel 1 (steps 3 and 4): torch's
        # gradient goes to the last NaN of each window.
        x[0, 1, 3] = float("nan")
        x[0, 1, 4] = float("nan")

    cases.append(make_window_case("max_nan_k3_s1_p1", "MaxPool1D", pool(3, 1, 1), 2, 2, 8, 25, edit=nans))
    cases.append(make_window_case("avg_k3_s2_p1", "AvgPool1D", pool(3, 2, 1), 2, 3, 11, 31))
    cases.append(make_window_case("avg_k2_s1_p0", "AvgPool1D", pool(2, 1, 0), 2, 3, 7, 32))
    cases.append(make_window_case("avg_k4_s3_p2", "AvgPool1D", pool(4, 3, 2), 2, 2, 12, 33))
    # Pools on padded rows
    cases.append(make_window_case("max_k3_s2_p1_padded", "MaxPool1D", pool(3, 2, 1), 3, 3, 11, 41, [11, 6, 1]))
    cases.append(make_window_case("max_k4_s1_p2_padded", "MaxPool1D", pool(4, 1, 2), 2, 2, 9, 42, [9, 4]))

    def pad_valued(x):
        # Real steps equal to the padding's value, next to it: they win the
        # window, the padding never does.
        x[1, 0, 4:6] = PAD
        x[1, 1, 5] = PAD

    cases.append(make_window_case("max_ties_padded", "MaxPool1D", pool(3, 1, 1), 2, 2, 9, 43, [9, 6], ties=True,
                                  edit=pad_valued))
    cases.append(make_window_case("avg_k3_s2_p1_padded", "AvgPool1D", pool(3, 2, 1), 3, 3, 11, 44, [11, 5, 2]))
    cases.append(make_window_case("avg_k4_s3_p2_padded", "AvgPool1D", pool(4, 3, 2), 2, 2, 12, 45, [12, 3]))
    sections = [make_section_case("section_mean_std", "mean_std", 4, 3, 24, [24, 15, 7, 1], 51),
                make_section_case("section_max", "max", 3, 3, 20, [20, 9, 4], 52)]
    # A row emptied by the first window, then a window whose padding alone
    # would give it steps back: it keeps none.
    emptied = ("Conv1D", conv(4, 5, 1, 0, 1, 1))
    sections += [
        make_section_case("emptied_then_max_pool_p1", "max", 3, 2, 12, [12, 3, 8], 53,
                          [emptied, ("MaxPool1D", pool(2, 2, 1))]),
        make_section_case("emptied_then_avg_pool_p1", "mean_std", 3, 2, 12, [12, 4, 9], 54,
                          [emptied, ("AvgPool1D", pool(2, 2, 1))]),
        make_section_case("emptied_then_padded_conv", "mean_std", 3, 2, 12, [11, 2, 12], 55,
                          [emptied, ("ReLU", {}), ("Conv1D", conv(3, 3, 1, 2, 1, 1))]),
    ]
    OUT.write_text(json.dumps({"schema_version": 1, "torch_version": torch.__version__, "cases": cases,
                               "section": {"layers": [{"layer": kind, "geometry": g} for kind, g in SECTION],
                                           "cases": sections}}))
    print(f"wrote {OUT} ({len(cases)} window cases, {len(sections)} section cases, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
