kind: added
area: deployment
page: user-guide/deployment/serve-a-model.md

**`/v1/generate` takes decoding options.** The embedded server's generate route accepted only `max_new_tokens` and `eos_token_id` and always decoded greedily, so a model that ends its turn under sampling could loop under serving. The request now takes `decoding` (`greedy` or `sampling`), `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `no_repeat_ngram_size`, `seed` and up to 8 `stop` texts, the same settings the **LM Generation** panel has. The reply adds `new_text`, `decoding` and `stop_reason`.
