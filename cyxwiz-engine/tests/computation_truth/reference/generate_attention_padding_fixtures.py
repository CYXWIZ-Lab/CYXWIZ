"""PyTorch fixtures for Multi-Head Attention over padded keys (TOFIX242 2.5j).

torch.nn.MultiheadAttention(embed_dim, num_heads, bias=True, batch_first=True)
as self-attention, nn.MultiheadAttention(x, x, x, key_padding_mask=pad) with
pad True at each row's keys past its length (rows padded at the end); the
causal cases add the causal mask (attn_mask with is_causal=True), so a padded
query attends to its row's real keys only. The
standard path (fast path off) computes the padded queries from the real keys,
as the Engine does. Each case stores the input, the lengths, the weights under
CyxWiz's MultiHeadAttentionModule keys (W_q, W_k, W_v, W_o [out, in], b_q,
b_k, b_v, b_o: torch's in_proj split in three, out_proj), the output, a fixed
upstream gradient over every position (the padded queries' too), dL/dx and
every weight / bias gradient. Sizes cover the fused kernels' tiles (32 keys,
64 / 128 rows per block) and head widths 4, 16, 32 and 64.

    py -3.12 generate_attention_padding_fixtures.py
"""

import json
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "attention_padding_pytorch.json"


def tensor_json(t):
    t = t.detach().to(torch.float32).contiguous()
    return {"shape": list(t.shape), "values": [round(v, 7) for v in t.reshape(-1).tolist()]}


def make_case(name, embed, heads, batch, seq, lengths, seed, causal=False):
    torch.manual_seed(seed)
    net = torch.nn.MultiheadAttention(embed, heads, bias=True, batch_first=True).double()
    with torch.no_grad():
        for p in net.parameters():
            p.uniform_(-0.4, 0.4)
    x = torch.randn(batch, seq, embed, dtype=torch.float64, requires_grad=True)
    pad = torch.arange(seq)[None, :] >= torch.tensor(lengths)[:, None]  # True: a padded key
    if causal:
        future = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)  # True: a later key
        y, _ = net(x, x, x, key_padding_mask=pad, need_weights=False, attn_mask=future, is_causal=True)
    else:
        y, _ = net(x, x, x, key_padding_mask=pad, need_weights=False)
    grad = torch.randn_like(y)
    y.backward(grad)
    e = embed
    w, b = net.in_proj_weight, net.in_proj_bias
    params = {"W_q": w[:e], "W_k": w[e:2 * e], "W_v": w[2 * e:], "W_o": net.out_proj.weight,
              "b_q": b[:e], "b_k": b[e:2 * e], "b_v": b[2 * e:], "b_o": net.out_proj.bias}
    gw, gb = net.in_proj_weight.grad, net.in_proj_bias.grad
    grads = {"W_q": gw[:e], "W_k": gw[e:2 * e], "W_v": gw[2 * e:], "W_o": net.out_proj.weight.grad,
             "b_q": gb[:e], "b_k": gb[e:2 * e], "b_v": gb[2 * e:], "b_o": net.out_proj.bias.grad}
    case = {
        "name": name, "embed_dim": embed, "num_heads": heads, "lengths": lengths,
        "input": tensor_json(x), "parameters": {k: tensor_json(v) for k, v in params.items()},
        "output": tensor_json(y), "grad_output": tensor_json(grad), "grad_input": tensor_json(x.grad),
        "parameter_gradients": {k: tensor_json(v) for k, v in grads.items()},
    }
    if causal:
        case["causal"] = True
    return case


def main():
    torch.backends.mha.set_fastpath_enabled(False)
    cases = [
        make_case("mha_e8_h2_padded", 8, 2, 3, 6, [6, 3, 1], 1),
        make_case("mha_e64_h4_padded_40", 64, 4, 2, 40, [40, 17], 2),
        make_case("mha_e64_h2_padded_70", 64, 2, 3, 70, [70, 33, 1], 3),
        make_case("mha_e64_h1_padded_66", 64, 1, 2, 66, [66, 31], 4),
        make_case("mha_e8_h2_padded_causal", 8, 2, 3, 6, [6, 3, 1], 5, causal=True),
        make_case("mha_e64_h2_padded_70_causal", 64, 2, 3, 70, [70, 33, 1], 6, causal=True),
    ]
    OUT.write_text(json.dumps({"schema_version": 1, "torch_version": torch.__version__, "cases": cases}))
    print(f"wrote {OUT} ({len(cases)} cases, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
