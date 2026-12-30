kind: changed
area: deployment
page: user-guide/deployment/serve-a-model.md

**Model Serving writes text faster, and only as far as the model can read.** A chat that goes on is read from where it stopped, not from its beginning, and each token costs less. A text now ends where the tokenizer's maximum length does, and a prompt that leaves no room for a new token is refused with that reason. When a program ends its connection, its text ends too, and the next request does not wait for it.
