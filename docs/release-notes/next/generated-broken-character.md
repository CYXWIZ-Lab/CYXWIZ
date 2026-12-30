kind: fixed
area: deployment
page: user-guide/deployment/serve-a-model.md

A language model that writes part of a character (one byte token of it) no longer makes `POST /v1/generate` fail with a 500 and lose the answer. The reply shows a replacement character there; `new_token_ids` has the token as generated.
