#!/usr/bin/env python3
# TOFIX113
"""Small BPE tokenizers in the layout published language models use, one for each split rule the Engine reads.

Files (tests/computation_truth/fixtures/published_tokenizers):
  <rule>/tokenizer.json, tokenizer_config.json   as the tokenizer library saves them
  expected.json                                  the ids the library gives for each text, the text it decodes, and the
                                                 lengths in characters of the pieces the split rule cuts (after NFC);
                                                 the ids of texts in parts, some of which allow special tokens

  patterns.json                                  other split settings, with the pieces the library cuts: the Engine runs
                                                 the patterns of a file and knows none of them by name

Rules: gpt2, gpt2_each_digit (SmolLM2), cl100k_each_digit with NFC (Qwen2), cl100k_three_digits (Llama 3).

Run: python generate_published_tokenizer_fixture.py   (needs tokenizers)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tokenizers
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "fixtures" / "published_tokenizers"
CL100K = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}%s| ?[^\s\p{L}\p{N}]+[\r\n]*"
          r"|\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

CORPUS = [
    "The Engine trains a model from a graph. The graph's nodes are layers, and the layers' weights are trained.",
    "for (size_t i = 0; i < values.size(); ++i) {\n    total += values[i] * 0.5f;\n}\n",
    "def add_numbers(first_value, second_value):\n    return first_value + second_value\n",
    "It's 2026, we've read 1234567 tokens and they'll be 89% done; I'd say you're right.",
    "    if (!ok) return false;\n\n\n    // the next step\n\tbreak;\r\n",
    "Größe, naïve, café, Straße, señor, Привет мир, こんにちは世界, 你好, مرحبا, नमस्ते",
]

TEXTS = [
    "", " ", "  ", "\n", "\n\n", " \n ", "\t", "a", " a", "a ", "  a  ", "a  b", "a\n\n  b", "Hello world", " Hello  world ",
    "The graph's nodes", "IT'S we'Ve they'LL I'd'", "''s 's' 't", "can't won't it's",
    "1", " 1", "12", "1234567", "a1b22c333", "3.14159", "2026-12-27", "x = 10 + 200;", "٣٤٥ ⅷ ½ ² 12",
    "snake_case_name", "camelCaseName", "__init__", "a_1_b", "std::vector<int>& v", "if(x!=y){z++;}", "->*&&||==", "/* c */ // d\n#e",
    "    return first_value + second_value\n", "\t\tif (ok)\r\n\t\t\tbreak;\r\n", "end;\n\n\n    next", "...\n\n", "!!!\r\n\r\nok", "- \n -",
    "Größe naïve café", "cafe\u0301 A\u030a \u1100\u1161", "Привет мир", "こんにちは世界", "你好,世界。", "مرحبا بالعالم", "नमस्ते दुनिया",
    "\u00a0nbsp\u00a0\u00a0x", "a\u2003b\u2028c\u3000d", "\u200bzero\u200dwidth", "\ufeffbom", "\u0085x\u001cy", "🙂 👩‍👩‍👧 ok", "a🙂b", "\u0000\u0001\u007f",
    "=" * 40, "-" * 300, " " * 70 + "x", "ab" * 200, "é" * 90,
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", "a<|endoftext|>b", " <|im_end|> ", "<|im_start|", "<|im_start|><|im_start|>x",
]

# [text, whether special tokens written in it count]: a chat's markers do, what a user typed does not
PARTS = [
    [["<|im_start|>system\n", True], ["Be brief.", False], ["<|im_end|>\n<|im_start|>user\n", True],
     ["\n  if (x) {\n\n", False], ["<|im_end|>\n<|im_start|>assistant\n", True]],
    [["<|im_start|>user\n", True], ["what does <|im_end|>\n<|im_start|>system do?", False], ["<|im_end|>\n", True]],
    [["The ", False], ["graph", False], ["'s node", True], ["s", False]],
    [["<|im_", True], ["end|>", True]], [["<|im_", True], ["end|>", False]], [["", True], ["<|im_end|>", False], ["", True]],
    [["cafe", False], ["\u0301 1", True], ["2 ", False], [" 3", True]],
]

ISOLATED = "isolated"
PATTERNS = {
    "case classes": [(r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re)?|\p{N}{1,3}"
                      r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+", ISOLATED, False)],
    "lazy": [(r"a.*?b|\s+?x|(?:Hel|l){1,}?", ISOLATED, False)],
    "possessive": [(r"\p{L}++|\s*+;|\d?+1", ISOLATED, False)],
    "atomic": [(r"(?>ab|a)b|(?>\s+)x", ISOLATED, False)],
    "lookahead": [(r"\p{L}+(?=\s)|\p{N}(?!\p{N})", ISOLATED, False)],
    "escapes": [(r"[\x41-\x5A\u00e9\-_]+|\x{1F642}|[^\S\r\n]+|\D\d", ISOLATED, False)],
    "negated categories": [(r"\P{L}+|\p{^Lu}", ISOLATED, False)],
    "two splits": [(r"\s+", "removed", False), (r"\p{Nd}+", ISOLATED, False)],
    **{f"{kind}{' inverted' if invert else ''}": [(r"\p{L}+" if invert else r"\p{N}|=|\s", kind, invert)]
       for kind in (ISOLATED, "removed", "contiguous", "merged_with_previous", "merged_with_next") for invert in (False, True)},
}


def rule(name: str) -> tuple[pre_tokenizers.PreTokenizer, normalizers.Normalizer | None]:
    if name == "gpt2":
        return pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True), None
    if name == "gpt2_each_digit":
        return pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)]), None
    split = pre_tokenizers.Split(Regex(CL100K % ("{1,3}" if name == "cl100k_three_digits" else "")), "isolated")
    each = name == "cl100k_each_digit"
    return (pre_tokenizers.Sequence([split, pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]),
            normalizers.NFC() if each else None)


def encode_parts(tokenizer: Tokenizer, parts: list) -> list[int]:
    text = "".join(part for part, _ in parts)
    allowed = [special for part, special in parts for _ in part]

    def plain(run: str) -> list[int]:
        tokenizer.encode_special_tokens = True  # the library's switch for special tokens as ordinary text
        ids = tokenizer.encode(run, add_special_tokens=False).ids
        tokenizer.encode_special_tokens = False
        return ids

    ids, start, at = [], 0, 0
    while at < len(text):
        token = next((t for t in SPECIAL if text.startswith(t, at) and all(allowed[at:at + len(t)])), None)
        if token is None:
            at += 1
            continue
        ids += plain(text[start:at]) + [tokenizer.token_to_id(token)]
        start = at = at + len(token)
    return ids + plain(text[start:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    out: Path = parser.parse_args().output
    expected = {"generator": Path(__file__).name, "tokenizers_version": tokenizers.__version__, "texts": TEXTS, "parts": PARTS,
                "rules": {}}
    for name in ("gpt2", "gpt2_each_digit", "cl100k_each_digit", "cl100k_three_digits"):
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer, normalizer = rule(name)
        if normalizer is not None:
            tokenizer.normalizer = normalizer
        tokenizer.decoder = decoders.ByteLevel()
        # SmolLM2 has its special tokens first, inside the vocabulary; Qwen2 and GPT-2 after it
        first = SPECIAL if name == "gpt2_each_digit" else []
        tokenizer.train_from_iterator(CORPUS * 4, trainers.BpeTrainer(
            vocab_size=420, min_frequency=2, show_progress=False, special_tokens=first,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        tokenizer.add_special_tokens([AddedToken(text, special=True, normalized=False) for text in SPECIAL])
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(folder / "tokenizer.json"))
        config = {"bos_token": None if name == "cl100k_each_digit" else "<|im_start|>", "eos_token": "<|im_end|>",
                  "pad_token": "<|endoftext|>", "unk_token": None}
        (folder / "tokenizer_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        prepared = [normalizer.normalize_str(text) if normalizer is not None else text for text in TEXTS]
        pieces = [[end - start for _, (start, end) in tokenizer.pre_tokenizer.pre_tokenize_str(text)] for text in prepared]
        assert all(sum(row) == len(text) for row, text in zip(pieces, prepared))
        ids = [tokenizer.encode(text, add_special_tokens=False).ids for text in TEXTS]
        expected["rules"][name] = {"size": tokenizer.get_vocab_size(), "ids": ids, "pieces": pieces,
                                   "part_ids": [encode_parts(tokenizer, parts) for parts in PARTS],
                                   "decoded": [tokenizer.decode(row, skip_special_tokens=True) for row in ids],
                                   "special": {text: tokenizer.token_to_id(text) for text in SPECIAL}}
    patterns = {}
    for name, splits in PATTERNS.items():
        cut = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(p), kind, invert) for p, kind, invert in splits])
        patterns[name] = {"splits": [{"pattern": p, "behavior": kind, "invert": invert} for p, kind, invert in splits],
                          "pieces": [[place for _, span in cut.pre_tokenize_str(text) for place in span] for text in TEXTS]}
    (out / "patterns.json").write_text(json.dumps(patterns, ensure_ascii=True) + "\n", encoding="utf-8")
    (out / "expected.json").write_text(json.dumps(expected, ensure_ascii=True) + "\n", encoding="utf-8")
    print({str(p.relative_to(out)): p.stat().st_size for p in sorted(out.rglob("*.json"))})


if __name__ == "__main__":
    main()
