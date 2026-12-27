kind: fixed
area: evaluation
page: user-guide/training/generation-previews.md

**Replies from published models.** A special token typed in a chat message, such as `<|im_end|>`, stays text and no longer ends the turn. A model whose padding token is its end token can be chatted with, and one with a second end token can stop at it: add it as a stop text. The Engine never picks an id the tokenizer has no token for. This holds in the **LM Generation** panel and in the samples made during training; `/v1/generate` has the last two.
