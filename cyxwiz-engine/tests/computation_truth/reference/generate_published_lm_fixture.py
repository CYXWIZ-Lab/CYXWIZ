#!/usr/bin/env python3
# TOFIX283
"""A tiny language model in the layout published ones use, for the Engine's import and its weight matcher.

Llama's architecture with random weights: 2 blocks, 16 wide, 4 heads with 2 key/value heads, a gated SiLU
feed-forward, RMSNorm, RoPE, no biases, and an output that shares the embedding table. Stored as bfloat16.
And one of Qwen2's: the same, with biases on the query, key and value but not on the attention's output.
And one of Llama's whose output has weights of its own (no bias), as larger models do.

Files (tests/computation_truth/fixtures/published_lm, published_lm_qwen2 and published_lm_untied):
  config.json, model.safetensors   as the model library saves them
  expected.json                    every tensor's shape and values, and the scores (logits) of one sequence of
                                   token ids, computed in float32 on the CPU

And a whole model folder to chat with (published_lm_chat): the same architecture with a small tokenizer of
published_tokenizers, a chat template with a system prompt of its own, a padding token that is the end token, a second
end token, a repetition penalty, and more scores than the tokenizer has tokens.
  chat.json                        chats, with the text and the ids the library makes of them and its greedy reply

--model FOLDER --chat FILE writes a chat.json for a downloaded model instead; without its weights, only the prompts.

Run: python generate_published_lm_fixture.py   (needs torch, transformers and safetensors)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import (AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM, Qwen2Config,
                          Qwen2ForCausalLM)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
IDS = [5, 17, 63, 0, 1, 42, 8, 8, 30, 2]
CHAT_TEMPLATE = (
    "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}"
    "{{ '<|im_start|>system\\nYou are the graph\\'s \"small\" model.<|im_end|>\\n' }}{% endif %}"
    "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}")
CHATS = [
    [{"role": "user", "content": "What is a graph?"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "\n\n    for (int i = 0; i < 3; ++i) {\n"}],
    [{"role": "user", "content": "Größe naïve 2026"}, {"role": "assistant", "content": " The graph's nodes are layers.\n"},
     {"role": "user", "content": "And the weights?  "}],
]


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


def write_chats(folder: Path, chat_file: Path, new_tokens: int) -> None:
    tokenizer = AutoTokenizer.from_pretrained(folder)
    scores = json.loads((folder / "config.json").read_text(encoding="utf-8"))["vocab_size"]
    model = None
    if (folder / "model.safetensors").exists():
        model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32, attn_implementation="eager").eval()
    unnamed = list(range(len(tokenizer), scores))  # scores without a token
    items = []
    for messages in CHATS:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        items.append({"messages": messages, "text": text, "ids": ids})
        if model is None:
            continue
        with torch.no_grad():
            made = model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                                  do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=new_tokens,
                                  suppress_tokens=unnamed or None)[0, len(ids):].tolist()
        items[-1].update(reply_ids=made, reply=tokenizer.decode(made, skip_special_tokens=True))
    result = {"generator": Path(__file__).name, "torch_version": torch.__version__, "tokens": len(tokenizer),
              "scores": scores, "new_tokens": new_tokens, "items": items}
    chat_file.write_text(json.dumps(result) + "\n", encoding="utf-8")
    print(chat_file.name, len(tokenizer), "tokens,", scores, "scores;",
          [(len(item["ids"]), len(item.get("reply_ids", []))) for item in items])


def write_chat_model(out: Path, same: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = FIXTURES / "published_tokenizers" / "gpt2_each_digit"
    (out / "tokenizer.json").write_bytes((tokenizer / "tokenizer.json").read_bytes())
    settings = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|im_start|>", "eos_token": "<|im_end|>",
                "pad_token": "<|im_end|>", "unk_token": "<|endoftext|>", "chat_template": CHAT_TEMPLATE}
    (out / "tokenizer_config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    end, other = AutoTokenizer.from_pretrained(out).convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    torch.manual_seed(28305)
    made = LlamaForCausalLM(LlamaConfig(**{**same, "vocab_size": 448, "max_position_embeddings": 256, "eos_token_id": end,
                                           "pad_token_id": end}, rms_norm_eps=1e-5, tie_word_embeddings=True))
    made.generation_config.repetition_penalty = 1.3
    made.generation_config.eos_token_id = [end, other]
    made.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    write_chats(out, out / "chat.json", 24)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FIXTURES)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--chat", type=Path)
    parser.add_argument("--new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.model:
        write_chats(args.model, args.chat, args.new_tokens)
        return
    out: Path = args.output
    same = dict(vocab_size=64, hidden_size=16, intermediate_size=24, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, hidden_act="silu", max_position_embeddings=32, bos_token_id=1, eos_token_id=2,
                pad_token_id=2, initializer_range=0.3)
    write(out / "published_lm", LlamaForCausalLM,
          LlamaConfig(**same, rms_norm_eps=1e-5, rope_theta=100000.0, tie_word_embeddings=True, attention_bias=False,
                      mlp_bias=False))
    write(out / "published_lm_qwen2", Qwen2ForCausalLM,
          Qwen2Config(**same, rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True))
    write(out / "published_lm_untied", LlamaForCausalLM,
          LlamaConfig(**same, rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=False, attention_bias=False,
                      mlp_bias=False))
    write_chat_model(out / "published_lm_chat", same)


if __name__ == "__main__":
    main()
