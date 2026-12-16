---
kind: added
area: training
page: reference/nodes/text/tokenizer.md
---

**Preference pairs from the Tokenizer.** The Tokenizer node's `causal_windows` output gains a **Rejected column** (`rejected_text_col`), used with the **Response column**. Each row then becomes one preference pair: the prompt with the response as the chosen answer and the prompt with the rejected column as the rejected answer, kept together in one row (`token_ids` and `rejected_token_ids`, each with its own target mask), so no shuffle or split can part the two halves. Token windows with pairs read back into training batches that carry both halves with the same padding. The preference loss that trains on them is the next step.
