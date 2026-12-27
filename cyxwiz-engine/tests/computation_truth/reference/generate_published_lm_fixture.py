#!/usr/bin/env python3
# TOFIX283
"""A tiny language model in the layout published ones use, for the Engine's import and its weight matcher.

Llama's architecture with random weights: 2 blocks, 16 wide, 4 heads with 2 key/value heads, a gated SiLU
feed-forward, RMSNorm, RoPE, no biases, and an output that shares the embedding table. Stored as bfloat16.
And one of Qwen2's: the same, with biases on the query, key and value but not on the attention's output.

Files (tests/computation_truth/fixtures/published_lm, and published_lm_qwen2):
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
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
IDS = [5, 17, 63, 0, 1, 42, 8, 8, 30, 2]


def write(out: Path, kind, config) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(28304)
    made = kind(config)
    with torch.no_grad():
        for name, value in made.named_parameters():
            if name.endswith(".bias"):  # the library starts them at zero
                value.normal_(0.0, 0.3)
    made.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    (out / "generation_config.json").unlink(missing_ok=True)

    model = kind.from_pretrained(out, dtype=torch.float32, attn_implementation="eager").eval()
    with torch.no_grad():
        logits = model(torch.tensor([IDS])).logits[0]
    tensors = {name: {"shape": list(t.shape), "values": t.to(torch.float32).reshape(-1).tolist()}
               for name, t in sorted(load_file(out / "model.safetensors").items())}
    expected = {"generator": Path(__file__).name, "torch_version": torch.__version__, "ids": IDS,
                "logits_shape": list(logits.shape), "logits": logits.reshape(-1).tolist(), "tensors": tensors}
    (out / "expected.json").write_text(json.dumps(expected) + "\n", encoding="utf-8")
    print({p.name: p.stat().st_size for p in sorted(out.iterdir())}, len(tensors), "tensors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIXTURES)
    out: Path = parser.parse_args().output
    same = dict(vocab_size=64, hidden_size=16, intermediate_size=24, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, hidden_act="silu", max_position_embeddings=32, bos_token_id=1, eos_token_id=2,
                pad_token_id=2, initializer_range=0.3)
    write(out / "published_lm", LlamaForCausalLM,
          LlamaConfig(**same, rms_norm_eps=1e-5, rope_theta=100000.0, tie_word_embeddings=True, attention_bias=False,
                      mlp_bias=False))
    write(out / "published_lm_qwen2", Qwen2ForCausalLM,
          Qwen2Config(**same, rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True))


if __name__ == "__main__":
    main()
