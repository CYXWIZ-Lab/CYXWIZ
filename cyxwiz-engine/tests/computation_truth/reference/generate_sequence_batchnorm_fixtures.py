"""PyTorch fixtures for Batch Norm inside a Conv1D section.

The Engine's SequenceBatchNormLayer / SequenceBatchNormModule
(cyxwiz/layers/normalization.h, cyxwiz/sequential.h) on a time-first
[L, C, N] batch, against torch.nn.BatchNorm1d in float64.

Unmasked cases: the whole batch through torch.nn.BatchNorm1d on [N, C, L].
Masked cases (each row holding lengths[b] real steps, the rest of the batch's
L steps holding 1000, so a statistic that read them would show): torch's
BatchNorm1d on the [R, C] real steps of the batch put together
(x.transpose(1, 2)[valid]), scattered back with 0 at the padding; R is the
real steps of all rows, so a row of 0 steps adds nothing. The running
variance takes torch's unbiased variance with that R.

Each case runs four training batches (one module: the running statistics
carry from batch to batch) and then one evaluation batch (the running
statistics). For every batch: the input, the output, a fixed upstream
gradient and dL/dx, dL/dgamma and dL/dbeta, and the running statistics after
it. gamma and beta are set (not 1 and 0) so they show. Inputs and parameters are
rounded to float32 first, the values the Engine reads.

Section case: Conv1D (kernel 3, stride 2, padding 1) -> Batch Norm -> ReLU ->
MaxPool1D 2 -> the closing pool (mean + population std over each row's own
steps). Each row goes through the Conv1D and the pools alone (cut to its own
steps), and the Batch Norm sees every row's real steps after the Conv1D
together, one training batch, with the weights' gradients.

Layouts as the Engine holds them: x and outputs [L, C, N] (torch's
[N, C, L].permute(2, 1, 0)); Conv1D weights [F, C, k]; row-major values.

    python generate_sequence_batchnorm_fixtures.py      (in an environment with torch)
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_sequence_window_fixtures import lcn, steps_after, tensor_json  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "sequence_batchnorm_pytorch.json"
PAD = 1000.0
CLOSE_EPS = 1e-5


def as_float32(t):
    """The values the Engine reads (float32), kept in float64 for torch."""
    return t.to(torch.float32).to(torch.float64)


def valid_of(n, length, lengths):
    if lengths is None:
        return torch.ones(n, length, dtype=torch.bool)
    return torch.arange(length)[None, :] < torch.tensor(lengths)[:, None]


def masked_bn(bn, x, valid):
    """torch's BatchNorm1d on the real steps of [N, C, L], 0 at the padding."""
    steps = x.transpose(1, 2)  # [N, L, C]
    out = torch.zeros_like(steps)
    out = out.index_put((valid,), bn(steps[valid]))
    return out.transpose(1, 2)


def make_bn_case(name, n, c, length, seed, lengths=None, eps=1e-5, momentum=0.1, near_eps=False):
    torch.manual_seed(seed)
    bn = torch.nn.BatchNorm1d(c, eps=eps, momentum=momentum, dtype=torch.float64)
    with torch.no_grad():
        bn.weight.copy_(as_float32(torch.rand(c, dtype=torch.float64) + 0.5))
        bn.bias.copy_(as_float32(torch.randn(c, dtype=torch.float64) * 0.3))
    parameters = {"gamma": tensor_json(bn.weight), "beta": tensor_json(bn.bias)}
    valid = valid_of(n, length, lengths)
    batches = []
    for step in range(5):
        training = step < 4
        bn.train(training)
        x = torch.randn(n, c, length, dtype=torch.float64) * (1.0 + step) + 0.5 * step
        if near_eps:
            # A variance near eps: the step from the mean is ~1e-3.
            x = 2.0 + x * 1e-3
        x = as_float32(x)
        if lengths is not None:
            for b, own in enumerate(lengths):
                x[b, :, own:] = PAD
        x.requires_grad_(True)
        bn.zero_grad()
        y = masked_bn(bn, x, valid) if lengths is not None else bn(x)
        upstream = torch.randn(n, c, length, dtype=torch.float64)
        y.backward(upstream)
        batches.append({
            "training": training,
            "input": lcn(x), "output": lcn(y), "grad_output": lcn(upstream), "grad_input": lcn(x.grad),
            "grad_gamma": tensor_json(bn.weight.grad), "grad_beta": tensor_json(bn.bias.grad),
            "running_mean": tensor_json(bn.running_mean), "running_var": tensor_json(bn.running_var),
        })
    case = {"name": name, "channels": c, "epsilon": eps, "momentum": momentum, "parameters": parameters,
            "batches": batches}
    if lengths is not None:
        case["lengths"] = lengths
    return case


def close_pool(h):
    """[1, C, L] -> [1, 2C]: mean then population std (std sqrt(eps) for no step)."""
    c = h.shape[1]
    if h.shape[2] == 0:
        return torch.cat([torch.zeros(1, c, dtype=h.dtype), torch.full((1, c), CLOSE_EPS ** 0.5, dtype=h.dtype)], 1)
    return torch.cat([h.mean(dim=2), torch.sqrt(h.var(dim=2, unbiased=False) + CLOSE_EPS)], dim=1)


def make_section_case(name, n, c, filters, length, lengths, seed):
    torch.manual_seed(seed)
    conv = {"filters": filters, "kernel_size": 3, "stride": 2, "padding": 1, "dilation": 1, "groups": 1,
            "use_bias": True}
    pool = {"kernel_size": 2, "stride": 2, "padding": 0}
    x = as_float32(torch.randn(n, c, length, dtype=torch.float64))
    for b, own in enumerate(lengths):
        x[b, :, own:] = PAD
    weight = as_float32(torch.randn(filters, c, 3, dtype=torch.float64) * 0.4).requires_grad_(True)
    bias = as_float32(torch.randn(filters, dtype=torch.float64) * 0.1).requires_grad_(True)
    bn = torch.nn.BatchNorm1d(filters, dtype=torch.float64)
    with torch.no_grad():
        bn.weight.copy_(as_float32(torch.rand(filters, dtype=torch.float64) + 0.5))
        bn.bias.copy_(as_float32(torch.randn(filters, dtype=torch.float64) * 0.3))
    bn.train(True)
    x.requires_grad_(True)
    convolved = []
    for b, own in enumerate(lengths):
        convolved.append(F.conv1d(x[b:b + 1, :, :own], weight, bias, stride=2, padding=1)[0].transpose(0, 1))
    real = torch.cat(convolved, dim=0)  # [R, F]: every row's real steps after the Conv1D
    normalised = bn(real)
    torch.manual_seed(seed + 1000)
    upstream = torch.randn(n, 2 * filters, dtype=torch.float64)
    outputs = []
    at = 0
    for b, rows in enumerate(convolved):
        h = normalised[at:at + rows.shape[0]].transpose(0, 1)[None]  # [1, F, own steps]
        at += rows.shape[0]
        h = torch.relu(h)
        own = steps_after(h.shape[2], 2, 2, 0, 1)
        h = F.max_pool1d(h, 2, stride=2) if own > 0 else h[:, :, :0]
        outputs.append(close_pool(h))
    y = torch.cat(outputs, dim=0)
    y.backward(upstream)
    return {
        "name": name, "conv": conv, "pool": pool, "epsilon": CLOSE_EPS, "lengths": lengths,
        "input": lcn(x), "output": tensor_json(y), "grad_output": tensor_json(upstream), "grad_input": lcn(x.grad),
        "parameters": {"conv.weights": tensor_json(weight), "conv.bias": tensor_json(bias),
                       "bn.gamma": tensor_json(bn.weight), "bn.beta": tensor_json(bn.bias)},
        "parameter_gradients": {"conv.weights": tensor_json(weight.grad), "conv.bias": tensor_json(bias.grad),
                                "bn.gamma": tensor_json(bn.weight.grad), "bn.beta": tensor_json(bn.bias.grad)},
        "running_mean": tensor_json(bn.running_mean), "running_var": tensor_json(bn.running_var),
    }


def main():
    cases = [
        make_bn_case("unmasked_c3_l9_n4", 4, 3, 9, 1),
        make_bn_case("unmasked_eps_momentum", 3, 2, 7, 2, eps=1e-3, momentum=0.3),
        make_bn_case("masked_lengths", 4, 3, 10, 3, lengths=[10, 6, 3, 1]),
        make_bn_case("masked_row_empty", 3, 2, 8, 4, lengths=[8, 0, 5]),
        make_bn_case("masked_near_eps", 3, 2, 9, 5, lengths=[9, 4, 2], near_eps=True),
    ]
    sections = [make_section_case("section_conv_bn_pool", 4, 2, 3, 20, [20, 13, 7, 4], 11)]
    OUT.write_text(json.dumps({"schema_version": 1, "torch_version": torch.__version__, "cases": cases,
                               "sections": sections}))
    print(f"wrote {OUT} ({len(cases)} cases, {len(sections)} section, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
