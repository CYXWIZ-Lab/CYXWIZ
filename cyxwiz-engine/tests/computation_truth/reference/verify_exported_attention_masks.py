"""Run the packed attention models emitted by a trusted local test_code_export.

Use --runtime <build>/bin/Release or --dump <UTF-8 --dump-attention-masks output>.
The CPU reference selects keys by index in Float64 and never softmaxes an empty row.
"""

import argparse
import copy
import math
from pathlib import Path
import subprocess

import torch
from torch import nn
import torch.nn.functional as F


def reference(attention, x, lengths, kv, mode):
    """Four query heads, using a separate key/value head per contiguous group."""
    if isinstance(attention, nn.MultiheadAttention):
        q, k, v = F.linear(x, attention.in_proj_weight, attention.in_proj_bias).chunk(3, -1)
    else:
        q, k, v = attention.q_proj(x), attention.k_proj(x), attention.v_proj(x)
    heads, head_dim = 4, 4
    kv = kv or heads
    q, k, v = (z.reshape(*x.shape[:2], -1, head_dim) for z in (q, k, v))
    rows = []
    for row, length in enumerate(lengths):
        queries = []
        for t in range(x.size(1)):
            # Native causal windows ignore right padding even on padded queries.
            start, end = (max(0, t - 1), t + 1) if mode == 2 else (0, min(t + 1, length) if mode else length)
            if start == end:
                queries.append(x.new_zeros(x.size(-1)))
                continue
            context = []
            for h in range(heads):
                shared = h // (heads // kv)
                logits = k[row, start:end, shared] @ q[row, t, h] / math.sqrt(head_dim)
                context.append(logits.softmax(0) @ v[row, start:end, shared])
            queries.append(torch.cat(context))
        rows.append(torch.stack(queries))
    return attention.out_proj(torch.stack(rows))


def check(source, kv, mode, compare_before):
    torch.manual_seed(86)
    x = torch.randn(3, 5, 16, requires_grad=True)
    lengths = [5, 2, 0]
    namespace = {"__name__": "exported_attention"}
    exec(compile(source, "<exported attention>", "exec"), namespace)
    model = namespace["GeneratedModel"]().train()
    layer = model.layer0
    assert isinstance(layer, nn.MultiheadAttention) == (kv == mode == 0)
    assert (layer.out_proj.bias is None) == (kv == 1)
    if layer.out_proj.bias is not None:
        with torch.no_grad():
            layer.out_proj.bias.copy_(torch.linspace(-0.1, 0.1, x.size(-1)))
    ref_layer = copy.deepcopy(layer).double()
    ref_x = x.detach().double().requires_grad_()
    wanted = reference(ref_layer, ref_x, lengths, kv, mode)
    actual = model(x, torch.tensor(lengths))
    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, *model.parameters()), upstream)
    ref_grads = torch.autograd.grad(wanted, (ref_x, *ref_layer.parameters()), upstream.double())
    before = ""
    if compare_before:
        # Pre-fix packed call, using the very same parameters, input and upstream gradient.
        mask = torch.arange(x.size(1))[None, :] >= torch.tensor(lengths)[:, None]
        old, _ = layer(x, x, x, key_padding_mask=mask)
        old_dx, = torch.autograd.grad(old, x, upstream)
        before = (f" previous_nonfinite_queries={(~torch.isfinite(old).all(-1)).sum().item()}"
                  f" previous_nonfinite_dx={(~torch.isfinite(old_dx)).sum().item()}")
    assert len(actual_grads) == len(ref_grads)
    errors = []
    for value, target in zip((actual, *actual_grads), (wanted, *ref_grads)):
        torch.testing.assert_close(value.double(), target, atol=3e-6, rtol=3e-5)
        errors.append((value.double() - target).abs().max().item())
    if mode != 2:
        assert torch.count_nonzero(actual_grads[0][2]) == 0
    # A genuinely nonfinite visible score must remain visible to training diagnostics.
    with torch.no_grad():
        query_weight = layer.in_proj_weight if isinstance(layer, nn.MultiheadAttention) else layer.q_proj.weight
        query_weight[0, 0] = torch.nan
        assert torch.isnan(model(x, torch.tensor(lengths))[0]).any()
    print(f"kv={kv} mode={mode} max_output={errors[0]:.3g} max_gradient={max(errors[1:]):.3g}{before}")


def check_after_conv(source, kv, mode):
    """Compare packed tokens to independent unpadded convolutions, including a row too short for one window."""
    torch.manual_seed(86)
    namespace = {"__name__": "exported_attention"}
    exec(compile(source, "<exported attention after Conv1D>", "exec"), namespace)
    model = namespace["GeneratedModel"]().train()
    lengths = (13, 7, 4)
    tokens = torch.arange(1, 14).expand(3, -1).clone()
    tokens[tokens > torch.tensor(lengths)[:, None]] = 0
    actual = model(tokens)
    # LazyConv1d owns real parameters only after its first forward.
    ref = copy.deepcopy(model).double()
    rows = []
    for row, size in zip(tokens, lengths):
        if size < 5:
            rows.append(torch.zeros(5, 16, dtype=torch.float64))
            continue
        embedded = ref.layer0(row[:size])
        steps = ref.layer1(embedded.T).T
        rows.append(F.pad(steps, (0, 0, 0, 5 - steps.size(0))))
    wanted = reference(ref.layer2, torch.stack(rows), [5, 2, 0], kv, mode)
    upstream = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, tuple(model.parameters()), upstream)
    expected = torch.autograd.grad(wanted, tuple(ref.parameters()), upstream.double())
    assert len(grads) == len(expected)
    errors = []
    for value, target in zip((actual, *grads), (wanted, *expected)):
        torch.testing.assert_close(value.double(), target, atol=3e-6, rtol=3e-5)
        errors.append((value.double() - target).abs().max().item())
    print(f"conv kv={kv} mode={mode} max_output={errors[0]:.3g} max_gradient={max(errors[1:]):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--runtime", type=Path)
    inputs.add_argument("--dump", type=Path)
    parser.add_argument("--compare-before", action="store_true", help="also run the former packed call")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.dump:
        text = args.dump.read_text(encoding="utf-8-sig")
    else:
        exe = args.runtime / "test_code_export.exe"
        text = subprocess.check_output([exe, "--dump-attention-masks"], text=True, encoding="utf-8")
    for kv in (0, 4, 2, 1):
        for mode in (0, 1, 2):
            name = f"attention_{kv}_{mode}"
            source = text.split(f"BEGIN {name}\n", 1)[1].split(f"\nEND {name}", 1)[0]
            check(source, kv, mode, args.compare_before)
            source = text.split(f"BEGIN conv_{name}\n", 1)[1].split(f"\nEND conv_{name}", 1)[0]
            check_after_conv(source, kv, mode)
