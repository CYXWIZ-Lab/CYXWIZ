"""PyTorch fixtures for dropout between stacked recurrent layers (Engine 2.0 core: LSTM / GRU / RNN dropout with
PyTorch's rules).

torch.nn.LSTM / nn.GRU / nn.RNN(num_layers=2, dropout=0.3, batch_first=True), uni- and bidirectional, in .eval():
dropout is off, so the output is the plain stacked recurrence (the masks are random in training; the Engine's test
checks the training rules itself: between levels only, the run's seed, the backward through the forward's mask).
Each case stores the input, the weights under the CyxWiz module's parameter keys and the eval output.

Module keys (cyxwiz-backend/include/cyxwiz/sequential.h, LSTMModule):
  unidirectional:  layer{L}_W_ih, layer{L}_W_hh, layer{L}_b_ih, layer{L}_b_hh
  bidirectional:   layer{L}.forward.W_ih ... layer{L}.reverse.b_hh

    py -3.12 generate_recurrent_dropout_fixtures.py
"""

import json
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "recurrent_dropout_pytorch.json"


def tensor_json(t):
    t = t.detach().to(torch.float32).contiguous()
    return {"shape": list(t.shape), "values": [round(v, 7) for v in t.reshape(-1).tolist()]}


def key(layer, name, bidirectional, reverse):
    if not bidirectional:
        return f"layer{layer}_{name}"
    return f"layer{layer}.{'reverse' if reverse else 'forward'}.{name}"


def make_case(name, kind, bidirectional, seed, input_size=4, hidden=3, layers=2, batch=2, seq=5, dropout=0.3):
    torch.manual_seed(seed)
    if kind == "RNN":
        net = torch.nn.RNN(input_size, hidden, num_layers=layers, nonlinearity="tanh", batch_first=True,
                           bidirectional=bidirectional, dropout=dropout)
    else:
        cls = torch.nn.LSTM if kind == "LSTM" else torch.nn.GRU
        net = cls(input_size, hidden, num_layers=layers, batch_first=True, bidirectional=bidirectional,
                  dropout=dropout)
    with torch.no_grad():
        for p in net.parameters():
            p.uniform_(-0.5, 0.5)
    x = torch.randn(batch, seq, input_size)
    net.eval()
    with torch.no_grad():
        out, _ = net(x)
    params = {}
    for layer in range(layers):
        for reverse in ([False, True] if bidirectional else [False]):
            suffix = f"_l{layer}" + ("_reverse" if reverse else "")
            for torch_name, ours in [("weight_ih", "W_ih"), ("weight_hh", "W_hh"), ("bias_ih", "b_ih"),
                                     ("bias_hh", "b_hh")]:
                params[key(layer, ours, bidirectional, reverse)] = tensor_json(getattr(net, torch_name + suffix))
    return {"name": name, "kind": kind, "input_size": input_size, "hidden_size": hidden, "num_layers": layers,
            "bidirectional": bidirectional, "dropout": dropout, "input": tensor_json(x), "parameters": params,
            "eval_output": tensor_json(out)}


def main():
    cases = []
    seed = 200
    for kind in ["LSTM", "GRU", "RNN"]:
        for bi in [False, True]:
            seed += 1
            cases.append(make_case(f"{kind.lower()}_{'bi_' if bi else ''}l2_dropout", kind, bi, seed))
    OUT.write_text(json.dumps({"schema_version": 1, "torch_version": torch.__version__, "cases": cases}))
    print(f"wrote {OUT} ({len(cases)} cases, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
