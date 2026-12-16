kind: changed
area: engine
page: user-guide/evaluation/language-model-generation.md

Greedy and sampled generation in `GenerateTokenIdsWithConfig`, including
the embedded `/v1/generate` endpoint, now releases each token's candidate
list before the next step. Streaming callbacks still receive the complete
current step, and full generation reports keep their history. Cancelling
before the first model call clears the cache so a later turn cannot
skip prompt tokens the model never processed.
