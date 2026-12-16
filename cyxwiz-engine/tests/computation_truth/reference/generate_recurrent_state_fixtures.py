"""PyTorch fixtures for the recurrent layers' final and initial states (Engine 2.0 core: LSTM / GRU / RNN h_n, c_n
and (h0, c0) in torch's order).

torch.nn.LSTM / nn.GRU / nn.RNN with batch_first=True, uni- and bidirectional, 1-2 layers. Each case stores the
input, the weights under the CyxWiz layer's parameter keys, the output and the final states h_n (and c_n for an
LSTM), shaped (num_layers * num_directions, batch, hidden) with index level * directions + direction, as torch
orders them. Cases with "h0" / "c0" start from those states (same order); the others from zero.

Layer keys (cyxwiz-backend/include/cyxwiz/layers/recurrent.h):
  layer{L}_W_ih, layer{L}_W_hh, layer{L}_b_ih, layer{L}_b_hh, and with "_reverse" for the reverse direction

    py -3.12 generate_recurrent_state_fixtures.py
"""

import json
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "recurrent_states_pytorch.json"


def tensor_json(t):
    t = t.detach().to(torch.float32).contiguous()
    return {"shape": list(t.shape), "values": [round(v, 7) for v in t.reshape(-1).tolist()]}


def make_net(kind, input_size, hidden, layers, bidirectional, dropout=0.0):
    if kind == "RNN":
        return torch.nn.RNN(input_size, hidden, num_layers=layers, nonlinearity="tanh", batch_first=True,
                            bidirectional=bidirectional, dropout=dropout)
    cls = torch.nn.LSTM if kind == "LSTM" else torch.nn.GRU
    return cls(input_size, hidden, num_layers=layers, batch_first=True, bidirectional=bidirectional, dropout=dropout)


def layer_parameters(net, layers, bidirectional):
    params = {}
    for layer in range(layers):
        for reverse in ([False, True] if bidirectional else [False]):
            suffix = f"_l{layer}" + ("_reverse" if reverse else "")
            for torch_name, ours in [("weight_ih", "W_ih"), ("weight_hh", "W_hh"), ("bias_ih", "b_ih"),
                                     ("bias_hh", "b_hh")]:
                params[f"layer{layer}_{ours}" + ("_reverse" if reverse else "")] = tensor_json(
                    getattr(net, torch_name + suffix))
    return params


def state_case(name, kind, layers, bidirectional, initial_state, seed, input_size=4, hidden=3, batch=2, seq=5):
    torch.manual_seed(seed)
    net = make_net(kind, input_size, hidden, layers, bidirectional)
    with torch.no_grad():
        for p in net.parameters():
            p.uniform_(-0.5, 0.5)
    x = torch.randn(batch, seq, input_size)
    directions = 2 if bidirectional else 1
    case = {"name": name, "kind": kind, "input_size": input_size, "hidden_size": hidden, "num_layers": layers,
            "bidirectional": bidirectional, "input": tensor_json(x),
            "parameters": layer_parameters(net, layers, bidirectional)}
    with torch.no_grad():
        if initial_state:
            h0 = torch.randn(layers * directions, batch, hidden)
            case["h0"] = tensor_json(h0)
            if kind == "LSTM":
                c0 = torch.randn(layers * directions, batch, hidden)
                case["c0"] = tensor_json(c0)
                out, (h_n, c_n) = net(x, (h0, c0))
            else:
                out, h_n = net(x, h0)
        else:
            out, state = net(x)
            h_n, c_n = state if kind == "LSTM" else (state, None)
    case["output"] = tensor_json(out)
    case["h_n"] = tensor_json(h_n)
    if kind == "LSTM":
        case["c_n"] = tensor_json(c_n)
    return case


def main():
    cases = []
    seed = 100
    for kind in ["LSTM", "GRU", "RNN"]:
        k = kind.lower()
        for layers, bi in [(2, True), (1, True), (2, False)]:
            for initial_state in ([False, True] if kind != "RNN" else [False]):
                seed += 1
                name = f"{k}_{'bi_' if bi else ''}l{layers}_{'h0' if initial_state else 'zero'}"
                cases.append(state_case(name, kind, layers, bi, initial_state, seed))
    OUT.write_text(json.dumps({"schema_version": 1, "torch_version": torch.__version__, "cases": cases}))
    print(f"wrote {OUT} ({len(cases)} cases, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
