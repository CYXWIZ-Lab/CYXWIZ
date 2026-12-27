kind: fixed
area: deployment
page: user-guide/deployment/serve-a-model.md

**Generated text never holds the padding token.** Generation previews, the **LM Generation** panel and `/v1/generate` could write `[PAD]`: every token ID was a candidate, and a model whose output layer is tied to an Embedding with a padding index scores `[PAD]` exactly 0 at every position (the table keeps that row at zero), so it won wherever every real token scored lower. `[PAD]` decodes to nothing, so the text silently lost a piece, for example the first part of a file name. The padding token is now never chosen, under greedy, sampling and beam search. `/v1/generate` takes `blocked_token_ids` (up to 64 token IDs, `[]` for none) to change what is blocked and returns the list it used; the end token cannot be blocked.
