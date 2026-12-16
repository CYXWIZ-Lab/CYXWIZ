---
title: Serve a model on this machine
description: Start the Engine's embedded inference server on an exported package with Deploy > Model Serving, and call its HTTP routes, including text generation.
type: how-to
area: deployment
audience: user
status: experimental
since: 1.0.8
owner: deployment
last_reviewed: 2026-12-16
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
2. Check **Model**. It holds the package you exported last in this session,
   else the newest `.cyxmodel` in the project's `exports` folder. **File**
   picks another package; **Folder** picks a package in the folder layout
   older Engines wrote. The line under the field says **Binary format** and
   the size when the path is a readable file, or **Path not found**.
3. Set **Port** (1024 to 65535).
4. Click **Start Server**. The package is loaded into memory and the server
   starts: **Server started on port 8080**. **Active Deployments** then
   lists the model as **Running** with its port, the number of requests
   served and the predict endpoint, for example
   `http://localhost:8080/v1/predict`; the other routes are on the same
   address.
5. Call the server. Every route answers JSON:

   | Route | What it does |
   | --- | --- |
   | `GET /health` | Says the server is up. |
   | `GET /v1/model` | Describes the loaded package: name, layers, and under `language_model_contract` whether it can generate text (`compatible`), its `eos_token_id`, `max_sequence_length` and the vocabulary size. |
   | `POST /v1/predict` | Runs the model on a tensor given as `input` with its `shape`. |
   | `POST /v1/generate` | Continues a text prompt with a language model (below). |

6. To stop, click **Stop** in **Active Deployments**, or quit the Engine.

## Generate text

`POST /v1/generate` takes `input` (the prompt, required), `max_new_tokens`
(1 to 256; the default is 16) and `eos_token_id` (the token that ends the
reply; the default is the tokenizer's own, `-1` for none):

```bash
curl -s http://localhost:8080/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"input": "def main():\n", "max_new_tokens": 64}'
```

The reply holds `text` (the prompt followed by the continuation),
`prompt_token_ids`, `new_token_ids`, `generated_token_ids` (both together),
`eos_token_id`, `max_new_tokens` and `latency_ms`.

Generation here is greedy: the most likely token at every step, with no
sampling, no repetition penalty and no stop texts. The **LM Generation**
panel ([Generate text from a language model](../evaluation/language-model-generation.md))
has those settings for trying a model by hand; the server is for programs,
which cut the reply where they need to.

The prompt is tokenized with the package's tokenizer and must fit the
tokenizer's maximum length (`max_sequence_length` in `/v1/model`); a longer
prompt is refused with `invalid_prompt`.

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
- `/v1/generate` answers `invalid_prompt`: the prompt has more tokens than
  the tokenizer's maximum length. Shorten it.

## Related

- [Export a model](export-a-model.md)
- [Server node HTTP API](../../server-and-cloud/server-node/http-api.md)
- [Generate text from a language model](../evaluation/language-model-generation.md)
