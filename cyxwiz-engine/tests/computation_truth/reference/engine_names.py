"""torch modules' tensors under the names the Engine's modules give them."""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn

KEYS = {
    nn.Embedding: {"weight": "weight"},
    nn.Conv1d: {"weight": "weights", "bias": "bias"},
    nn.Linear: {"weight": "weight", "bias": "bias"},
    nn.LayerNorm: {"weight": "gamma", "bias": "beta"},
    nn.LSTM: {"weight_ih_l0": "layer0_W_ih", "weight_hh_l0": "layer0_W_hh", "bias_ih_l0": "layer0_b_ih",
              "bias_hh_l0": "layer0_b_hh"},
}

Of = Callable[[nn.Parameter], torch.Tensor]


def _encoder(layer: nn.TransformerEncoderLayer, of: Of) -> dict[str, torch.Tensor]:
    attention = layer.self_attn
    weight, bias, d = of(attention.in_proj_weight), of(attention.in_proj_bias), attention.embed_dim
    out = {}
    for i, letter in enumerate("qkv"):
        out[f"self_attn.W_{letter}"], out[f"self_attn.b_{letter}"] = weight[i * d:(i + 1) * d], bias[i * d:(i + 1) * d]
    out["self_attn.W_o"], out["self_attn.b_o"] = of(attention.out_proj.weight), of(attention.out_proj.bias)
    for part in ("linear1", "linear2"):
        out[f"{part}.weights"], out[f"{part}.bias"] = of(getattr(layer, part).weight), of(getattr(layer, part).bias)
    for part in ("norm1", "norm2"):
        out[f"{part}.gamma"], out[f"{part}.beta"] = of(getattr(layer, part).weight), of(getattr(layer, part).bias)
    return out


def named(model: nn.ModuleDict, of: Of) -> dict[str, torch.Tensor]:
    """of(parameter) of every parameter, as "<graph node>/<the Engine module's
    key>". With `of` a parameter's data or grad these share its memory."""
    out = {}
    for node, module in model.items():
        if isinstance(module, nn.TransformerEncoderLayer):
            tensors = _encoder(module, of)
        else:
            tensors = {ours: of(getattr(module, theirs)) for theirs, ours in KEYS[type(module)].items()}
        out.update({f"{node}/{key}": tensor for key, tensor in tensors.items()})
    return out
