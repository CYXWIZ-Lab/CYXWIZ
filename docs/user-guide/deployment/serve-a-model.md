---
title: Serve a model on this machine
description: Start the Engine's embedded inference server on an exported package with Deploy > Model Serving, and call its HTTP routes, including text generation.
type: how-to
area: deployment
audience: user
status: experimental
since: 1.0.8
owner: deployment
last_reviewed: 2026-12-27
related:
  - export-a-model.md
  - ../evaluation/language-model-generation.md
  - ../../server-and-cloud/server-node/http-api.md
---

Use this when you want to call a trained model from a script or another
program on the same computer, without a server node or an account. The
Engine runs the server in its own process; it stops when the Engine quits.

## Before you start

- A model exported as a CyxWiz package (`.cyxmodel`): see
  [Export a model](export-a-model.md). The package must hold the graph;
  for text generation it must also hold the tokenizer, which the export
  includes when the graph has a Text Tokenizer node whose vocabulary file
  exists at export time.
- A free TCP port on this machine (the default is 8080).

## Steps

1. Choose **Deploy > Model Serving**. The **Deploy Model** window opens with
   **Embedded** selected. You do not need to be signed in; only the
   **Server Node** tab of this window asks for a login.
2. Check **Model**. The Engine remembers the last package you exported or
   selected in this session. Otherwise it suggests the newest `.cyxmodel`
   in the current project's `exports` folder. That suggestion refreshes
   when you switch projects or reopen the window. Changing the selection
   leaves any running server on its loaded model. **File**
   picks another package; **Folder** picks a package in the folder layout
   older Engines wrote. The line under the field says **Binary format** and
   the size when the path is a readable file, or **Path not found**.
3. Set **Port** (1024 to 65535).
4. Click **Start Server**. The package is loaded into memory and the server
   starts: **Server started on port 8080**. **Active Deployments** then
   lists the model as **Running** with its port, the number of requests
   served and the predict endpoint, for example
   `http://localhost:8080/v1/predict`; the other routes are on the same
   address. For a language model, **Text written by** says
   [what computes its replies](#what-writes-the-text).
5. Call the server. Every route answers JSON:

   | Route | What it does |
   | --- | --- |
   | `GET /health` | Says the server is up. |
   | `GET /v1/model` | Describes the loaded package: name, layers, and under `language_model_contract` whether it can generate text (`compatible`), its `eos_token_id`, `max_sequence_length` and the vocabulary size. |
   | `POST /v1/predict` | Runs the model on a tensor given as `input` with its `shape`. |
   | `POST /v1/generate` | Continues a text prompt with a language model (below). |

6. To stop, click **Stop** in **Active Deployments**, or quit the Engine.

The server answers at full speed with the Engine's window covered or
minimised, on macOS too. It does not keep the computer awake.

## Generate text

`POST /v1/generate` takes `input` (the prompt, required) and, all optional:

| Field | Meaning | Default |
| --- | --- | --- |
| `max_new_tokens` | Tokens to add, 1 to 256 | 16 |
| `eos_token_id` | The token that ends the reply; `-1` for none | the tokenizer's own |
| `decoding` | `greedy` (the most likely token every step) or `sampling` | `greedy` |
| `temperature`, `top_k`, `top_p`, `min_p` | Sampling settings, as in the **LM Generation** panel; ignored under `greedy` | 1.0, 0 (off), 1.0, 0.0 |
| `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `no_repeat_ngram_size` | Penalties on tokens already generated; they apply under both decodings | 1.0, 0.0, 0.0, 0 (off) |
| `seed` | The sampler's seed, for a repeatable sample | 5489 |
| `stop` | Up to 8 stop texts; generation ends when the new text holds one, or at the special token with that text | none |
| `blocked_token_ids` | Up to 64 token IDs that are never written; `[]` blocks nothing | the tokenizer's padding token |

```bash
curl -s http://localhost:8080/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"input": "def main():\n", "max_new_tokens": 64,
       "decoding": "sampling", "temperature": 0.8, "top_k": 40,
       "repetition_penalty": 1.2, "stop": ["\n\n"]}'
```

The reply holds `text` (the prompt followed by the continuation), `new_text`
(the continuation alone, with the stop text when one matched: cut it on the
client), `prompt_token_ids`, `new_token_ids`, `generated_token_ids` (both
together), `eos_token_id`, `blocked_token_ids`, `max_new_tokens`, `decoding`,
`stop_reason` (`max_tokens`, `eos`, `stop_text`) and `latency_ms`. A value out
of range is refused with `invalid_parameter` and a message naming the field. A
token that is only part of a character reads as `�` in the texts; the token
IDs have it as generated.

A stop text is checked on the decoded new tokens after every step, so a stop
text that spans the end of the prompt and the first new token is not seen.

The padding token is never written. It is not text (it decodes to nothing, so
a reply that held it would silently lose a piece), yet a model can prefer it:
with an Embedding that has a padding index and an output layer tied to it, the
padding token scores exactly 0 at every position, above every real token
wherever the model is unsure of them all. To see what the model itself would
write, send `"blocked_token_ids": []`; the end token cannot be blocked.

The prompt is tokenized with the package's tokenizer and must fit the
tokenizer's maximum length (`max_sequence_length` in `/v1/model`); a longer
prompt is refused with `invalid_prompt`.

## What writes the text

The server's card in **Active Deployments** has one more line for a model that
can write text, **Text written by**:

- **Text runtime (CPU, AVX2)** and its memory: the text runtime writes the
  replies. It is faster on the processor than the model's layers. The memory is
  all it holds beside the model: its own copy of the weights, room for the
  longest text, and space to work in.
- **The model's layers**: the layers the model was trained with write the
  replies, slower on the processor. Point at the line to read why, and what to
  do when something can be done.

One reason means that the server cannot write text with this model at all: when
the model gives scores for fewer tokens than its tokenizer has, every
`/v1/generate` request is refused with `generation_output_contract_error`.

The choice is made when the server starts. To change it, click **Stop**, do
what the reason says (for example choose the CPU in **Preferences > Devices**),
then click **Start Server** again. The LM Generation panel gives the other
reasons too, and its page
[lists them](../evaluation/language-model-generation.md#what-writes-the-text).

## If something goes wrong

- **Start Server** stays greyed out: the **Model** path is empty or does not
  exist. Export a package first, or pick one with **File**.
- **Failed to load model: Failed to import model: ...**: the file is not a
  CyxWiz package the Engine can read, or its graph uses a node the server
  cannot rebuild. The reason follows the colon.
- **Failed to start server: Could not create server listener**: the port is
  in use. Pick another port.
- `/v1/generate` answers `generation_contract_error` with "package is
  missing tokenizer/config.json": the package has no tokenizer. Export again
  from a graph whose Text Tokenizer node has a vocabulary file on disk.
- `/v1/generate` answers `generation_output_contract_error` with "model output
  vocab size is smaller than tokenizer vocabulary": the package's tokenizer has
  tokens the model gives no score for. Export the model with the tokenizer it
  was trained with.
- `/v1/generate` answers `invalid_prompt`: the prompt has more tokens than
  the tokenizer's maximum length. Shorten it.

## Related

- [Export a model](export-a-model.md)
- [Server node HTTP API](../../server-and-cloud/server-node/http-api.md)
- [Generate text from a language model](../evaluation/language-model-generation.md)
