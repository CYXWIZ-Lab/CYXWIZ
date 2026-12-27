#!/usr/bin/env python3
# TOFIX283
"""A tiny language model in the layout published ones use, for the Engine's import and its weight matcher.

Llama's architecture with random weights: 2 blocks, 16 wide, 4 heads with 2 key/value heads, a gated SiLU
feed-forward, RMSNorm, RoPE, no biases, and an output that shares the embedding table. Stored as bfloat16.

Files (tests/computation_truth/fixtures/published_lm):
  config.json, model.safetensors   as the model library saves them
  expected.json                    every tensor's shape and values, and the scores (logits) of one sequence of
                                   token ids, computed in float32 on the CPU

Run: python generate_published_lm_fixture.py   (needs torch, transformers and safetensors)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "published_lm"
IDS = [5, 17, 63, 0, 1, 42, 8, 8, 30, 2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    out: Path = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(28304)
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=24, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, hidden_act="silu", max_position_embeddings=32, rms_norm_eps=1e-5,
                         rope_theta=100000.0, tie_word_embeddings=True, attention_bias=False, mlp_bias=False,
                         bos_token_id=1, eos_token_id=2, pad_token_id=2, initializer_range=0.3)
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    (out / "generation_config.json").unlink(missing_ok=True)

    model = LlamaForCausalLM.from_pretrained(out, dtype=torch.float32, attn_implementation="eager").eval()
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0]
    tensors = {name: {"shape": list(t.shape), "values": t.to(torch.float32).reshape(-1).tolist()}
               for name, t in sorted(load_file(out / "model.safetensors").items())}
    expected = {"generator": Path(__file__).name, "torch_version": torch.__version__, "ids": IDS,
                "logits_shape": list(logits.shape), "logits": logits.reshape(-1).tolist(), "tensors": tensors}
    (out / "expected.json").write_text(json.dumps(expected) + "\n", encoding="utf-8")
    print({p.name: p.stat().st_size for p in sorted(out.iterdir())}, len(tensors), "tensors")


if __name__ == "__main__":
    main()
