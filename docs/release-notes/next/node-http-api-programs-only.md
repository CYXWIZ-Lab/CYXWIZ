kind: security
area: server-and-cloud
page: server-and-cloud/server-node/http-api.md

**The server node's HTTP API answers programs, not web pages.** It gives web pages no permission to read its answers any more, and refuses their requests. If a page of your own called it, have a program on this computer ask in its place. `/v1/completions`, `/v1/chat/completions` and `/v1/embeddings` now answer for GGUF models with real token counts and obey `max_tokens` and `temperature`; the error codes are listed on the page.
