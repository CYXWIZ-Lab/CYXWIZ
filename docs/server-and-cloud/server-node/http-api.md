---
title: Server node HTTP API
description: The HTTP routes through which programs ask the models a server node serves, with the requests, the answers and the errors.
type: reference
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.7
owner: server-and-cloud
last_reviewed: 2026-12-30
related:
  - serve-models.md
  - settings.md
  - ../ports.md
  - ../security.md
---

A server node answers your own programs with the [models it serves](serve-models.md),
over HTTP on port 8082 (`--http-port`, **Port** in the node's settings, or
`network.http_api_port`).

> **Experimental, and without a sign-in.** Every program on this computer can ask (no
> key is checked), and there is no TLS. Other machines cannot reach it unless you set
> `network.http_api_address` to a network's address; do that only for a network you
> trust.

## Who can ask

Programs on this computer. The node refuses a request that a web page makes in your
browser: one with an `Origin` header, or one that calls this computer by another name than
`localhost`, `127.0.0.1` or `[::1]`. It answers 403 with the code `not_a_program`, and it
gives no page permission to read an answer. When you open the address to a network, other
names are accepted, and web pages are still refused.

## Routes

| Method and path | What it does |
| --- | --- |
| `GET /health` | `{"status": "healthy", "server_type": "cyxwiz-server-node", "active_deployments": N}`, with the number of models that answer |
| `GET /v1/models` | The models that answer, in the OpenAI list format |
| `GET /v1/deployments` | Every model on the list, also one that loads or could not be loaded, with its reason |
| `GET /v1/deployments/:id` | One of them, by its id or its name |
| `POST /v1/predict` | Runs a model on numbers (below) |
| `POST /v1/completions`, `POST /v1/chat/completions` | A language model in the GGUF format goes on with a text, in the OpenAI format (below) |
| `POST /v1/embeddings` | The embedding of a text, or of each text of an array, from a GGUF model made for that |

## Predict

```bash
curl -s http://localhost:8082/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"model": "Flowers", "input": [[5.1, 3.5, 1.4, 0.2]]}'
```

| Field | Meaning |
| --- | --- |
| `model` | The model's name or its id. `deployment_id` works too |
| `input` | The numbers, nested as the model takes them, with the rows first: `[[5.1, 3.5], [4.9, 3.0]]` is two rows of two |
| `shape` | With `input` as one flat array: its shape, for example `[1, 28, 28, 1]` |
| `inputs` | In place of `input`, for a model with several: an object with each input by its name, as an array or as `{"values": [...], "shape": [...]}` |

The answer:

```json
{
  "deployment_id": "dep_5f0c...",
  "model": "Flowers",
  "latency_ms": 8.3,
  "output": [0.02, 0.95, 0.03],
  "shape": [1, 3]
}
```

`output` holds the values flat, in the order of `shape`. They are what the model's last
layer gives: for a classifier these can be raw scores, as in the Engine. Each number has
the digits that a 32-bit float needs. Of a model with several outputs it is the first.
`GET /v1/deployments` tells the names and shapes of a model's inputs and outputs
(`input_specs`, `output_specs`; -1 is the number of rows) and how many rows one request
can have (`rows_at_once`).

A model that reads [padded token rows](../../concepts/padded-token-rows.md) reads each
row up to its padding: fill short rows with the pad ID that it trained with.

A model answers one request after the other. The numbers are computed as the Engine
computes them for the same package on the same device.

A program that ends its connection takes its request back: one that waits is not worked
on, and a text that is being written ends. This does not count as a request.

## Text

```bash
curl -s http://localhost:8082/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Small talk", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'
```

`max_tokens` (256 when left out) and `temperature` (0.8) count for one request. The
messages are given to the model in the ChatML form. The answer comes in one piece:
`"stream": true` is refused. `usage` counts the tokens, and `finish_reason` is `length`
when the text was cut at `max_tokens`.

A chat sends all its messages each time. The model keeps the beginning that it has read
for the request before and reads only the rest, so a long chat goes on quickly. This
changes the time alone: nothing of another request gets into a text.

A language model that you trained in the Engine and exported as a CyxWiz package takes
token ids at `/v1/predict` and gives scores back. To have it write text, use
[Model Serving](../../user-guide/deployment/serve-a-model.md#generate-text) in the Engine.

## Errors

An error comes as `{"error": {"message": "...", "type": "...", "code": "..."}}`:

| Status | Code | Meaning |
| --- | --- | --- |
| 400 | `invalid_request` | The request is no JSON object, or a field is missing or of the wrong kind |
| 400 | `invalid_input` | The model does not take this: the wrong shape, too many rows, too long a text |
| 403 | `not_a_program` | A website asked ([Who can ask](#who-can-ask)) |
| 404 | `model_not_found` | No model of this name or id is served |
| 500 | `inference_error` | The model did not get through; the message says why |
| 503 | `model_not_ready` | It still loads, it could not be loaded, or it was stopped while the request waited |

A request can have up to 256 MB.

## Which models load

- **CyxWiz packages** (`.cyxmodel`, one file) from this version of the Engine on. An
  older one, or one in the folder layout, is refused with that reason: open it in the
  Engine and export it again.
- A package whose graph uses a plugin node or a Python node is not loaded; the reason
  says so. The Engine's own server runs those that are installed there.
- **ONNX** and **GGUF** models, when the node was built with these libraries (the
  default). TorchScript only in a build with LibTorch.

## Related

- [Serve your models from a server node](serve-models.md)
- [Ports](../ports.md): the gRPC services for the same models: deployment (50056),
  which the Engine uses, and inference (50057).
- [Security notes](../security.md)
