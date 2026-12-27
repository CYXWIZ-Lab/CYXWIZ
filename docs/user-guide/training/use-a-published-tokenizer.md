---
title: Use a published model's tokenizer
description: Point a Text Tokenizer at the tokenizer.json of a downloaded language model, so the Engine gives the same token ids as the model was trained with.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-27
related:
  - fine-tuning.md
  - start-from-pretrained-weights.md
  - fine-tune-language-models.md
  - ../../reference/nodes/text/tokenizer.md
---

A language model only understands its own token ids. The Engine reads the
tokenizer that comes with a published model and gives the same ids, so you can
prepare text for that model without another tool.

To use the whole model, [import it](import-a-published-language-model.md): the
package gets its tokenizer by itself.

## Before you start

Download these two files of the model into one folder:

- `tokenizer.json`: the vocabulary, the merges and the rules;
- `tokenizer_config.json`: which tokens are for padding, start and end. Without
  it the tokenizer has none of the three.

## Use it in a Text Tokenizer

1. Double-click the **Text Tokenizer** node.
2. Set **Split into** to **Byte BPE**.
3. In **Vocabulary**, type the path of `tokenizer.json` in **Vocabulary file**.
   The line below shows how many tokens it holds.
4. Leave **Starting units** and **Space handling** on **Follow saved
   vocabulary**.
5. Set **Pad value** to the model's padding token. A run tells you the number
   when it is another one.
6. Open **Try it** and type a sentence: you see its tokens and ids.

**Minimum pair frequency** and **Maximum size** are for training a vocabulary;
a published one is not changed. A model you export takes the tokenizer with it.

## What is read from the file

Nothing depends on the model's name. The Engine follows these settings of the
file:

| Setting | What the Engine does |
| --- | --- |
| Split patterns | Runs the file's own regular expressions, in their order |
| Digits | Cuts numbers into single digits or whole numbers, as the file says |
| Normalizer | None, or NFC (one form for each accented letter) |
| Special tokens | Finds them in the text, the longest first |
| Token ids | Keeps every id |
| Start and end tokens | Adds those of the file's template when you ask for them |

GPT-2, SmolLM2, Qwen2.5 and Llama 3 style files work this way. On 53,458
pieces of code and prose, SmolLM2's and Qwen2.5-Coder's files gave the same ids
as the tokenizers library, every one.

A file with something the Engine cannot do the same way is refused, and the
message names it. Examples are a Unigram or WordPiece model, another normalizer,
or a pattern with a lookbehind.

## Special tokens in your text

Text such as `<|im_end|>` becomes the special token itself. Some models have
special tokens that look like ordinary text: `<filename>` is one in SmolLM2.

In a chat (the **LM Generation** panel and the samples made during training)
only the template's own markers are special tokens, and a message is always
text. When you encode a user's text in Python, turn special tokens off, so that
nobody can write a control token into a prompt:

```python
import pycyxwiz as cx

folder = "models/my-model/"
vocabulary = cx.Vocabulary.from_published(
    open(folder + "tokenizer.json", encoding="utf-8").read(),
    open(folder + "tokenizer_config.json", encoding="utf-8").read())

tokenizer = cx.Tokenizer(cx.TokenizerType.ByteBPE)
tokenizer.set_vocabulary(vocabulary)
tokenizer.set_padding(False)
tokenizer.set_truncation(False)
tokenizer.set_special_tokens_in_text(False)

ids = tokenizer.encode("def add(a, b):\n    return a + b")
print(tokenizer.decode(ids))
```

`vocabulary.save_to_file("my-model.vocab")` writes it as an Engine vocabulary,
one file with the settings in a readable line at the top.

## Limits

- A tokenizer whose padding token is also its end token (SmolLM2) cannot be
  used for **Causal document windows** when the text holds that token: the run
  stops and says so. Chatting with such a model works.
- Special tokens that take the spaces beside them, or that only match whole
  words, are refused.
- A byte the tokenizer has no token for is left out, as in the model's own
  library.

## Related

- [How fine-tuning works](fine-tuning.md)
- [Start from pretrained weights](start-from-pretrained-weights.md)
- [Fine-tune a language model](fine-tune-language-models.md)
- [Text Tokenizer](../../reference/nodes/text/tokenizer.md)
