---
title: Serve your models from a server node
description: Have the server node on your computer answer your own programs with models you trained, next to the jobs it trains for others.
type: how-to
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.8
owner: server-and-cloud
last_reviewed: 2026-12-30
related:
  - http-api.md
  - settings.md
  - commands.md
  - ../../user-guide/deployment/export-a-model.md
---

The server node on your computer can keep models you trained in its memory and
answer your own programs with them: a script, an app, a home automation. It goes on
after you close the Engine, comes back after a restart, and trains jobs for others at
the same time.

This is for your own programs on this computer. It needs no account: it works signed
out, and while the node is offline by your choice. Other computers cannot ask the
models.

## Before you start

- The node runs: see [Run a server node](run-a-server-node.md).
- A model file on this computer: a CyxWiz package (`.cyxmodel`) that you
  [exported](../../user-guide/deployment/export-a-model.md), an ONNX model, or a
  language model in the GGUF format.

## Serve a model

1. In the Engine, choose **Deploy > Deploy to Server Node...**. The **Deploy Model**
   window opens on its **Server Node** tab, with the package you exported last.
2. Click **Connect**. The address is the node on this computer; no sign-in is needed.
3. Click **Deploy**. **Active Deployments** shows the model while it loads and when
   it answers.

The node serves a package under the **Name** you gave it when you exported it, and
anything else under the name of its file. When a name is taken, it adds a number.

The Engine tells the node where the file is; the node opens it there and makes no copy.
Leave the file where it is while the node serves it.

The model then shows on the **Models** page of the node's window, and in
`cyxwiz-node models`:

```text
  Model                       State                 Runs on                  Memory         Requests   Time
  Flowers, image classifier   answers since 09:12   Intel Iris Xe Graphics   about 412 MB   1,284      8.3 ms
  House prices                not loaded            It uses a plugin node that this node does not have. Serve it from the Engine instead.
  Address for programs on this computer: http://localhost:8082/v1/predict
```

## Ask it

**Copy** on the **Models** page takes the address your programs call: `localhost`, or the
network's address when `network.http_api_address` names one. **Copy an
example** takes a whole command that asks this model once, with input of the right
shape: for PowerShell when the window runs on Windows, for a shell elsewhere.

```powershell
Invoke-RestMethod http://localhost:8082/v1/predict -Method Post -ContentType 'application/json; charset=utf-8' -Body '{"model": "House prices", "input": [[0,0,0,0]]}'
```

The numbers of the example are zeros; put your own in their place. Every route, and
what the answer holds, is on [Server node HTTP API](http-api.md).

The [server node example](../../../examples/server-node/README.md) has a small graph
to train and serve, and a Python script that asks it about a whole table.

A served model gets its numbers as it got them in training, **after** the steps of the
graph that prepare the data. When your graph scales the inputs (**Normalize**, for
example), scale them the same way before you send them.

## The memory of models and jobs

Models that you serve and jobs that others train share the memory you lend. The
**Models** page shows it as one bar: your models, the jobs, and what is free.

- What does not fit is refused, with the reason, for a model and for a job. The node
  tells the server what is free beside your models, so nobody is promised memory that a
  model has.
- While somebody has the device reserved, a model that would take of its memory is not
  loaded: what was free then is theirs until the reservation ends. A model on another
  device is not affected.
- **Settings > Models > Memory for models, at most** bounds all models together. It
  begins with a quarter of the memory you lend of the device that jobs train on.

The memory shown for a model is reckoned: the model itself, and what a request needs
besides. For an ONNX model the node measures one run. For a CyxWiz package it counts as
it does for a job, and for a language model it adds the weights and the context.
Because the memory is set aside beforehand, one request can only have so many rows; one
with more is refused with that number. Send it in parts.

## Where a model runs

- **CyxWiz packages** run on the device that jobs train on.
- **ONNX and GGUF models** run on the processor, or on an NVIDIA graphics card when the
  libraries the node was built with can use one.

Asked for a language model, the Engine's **GPU Layers** and **Context Size** go to the
node with it.

On the processor an ONNX or GGUF model computes with the threads that you lend, and with at
most as many as the processor has cores. When you change the number, a GGUF model follows at
its next request, and an ONNX model when it loads again.

## Stop a model

**Stop** on the **Models** page, `cyxwiz-node models stop NAME`, or **Stop** in the
Engine's window takes a model out of the memory. Its file stays. A request that waits
then is told that the model was stopped.

Going offline does not stop models. Stopping the node or restarting it does; that has
no cost for your machine's reputation. After a restart the node loads the models again by
itself, one after another, unless **Settings > Models > Serve them again after a restart** is
off. Each keeps the memory that it had, before any job and also while somebody has the computer
reserved. One that no longer fits what you lend now is not loaded, and the list says why.

## If something goes wrong

A model that could not be loaded stays on the list with the reason, **Try again** and
**Remove**.

| Reason | What to do |
| --- | --- |
| "It uses a plugin node that this node does not have. Serve it from the Engine instead." | The node runs no plugin nodes and no Python nodes. Use **Deploy > [Model Serving](../../user-guide/deployment/serve-a-model.md)** in the Engine |
| "Its file is gone", or "Its file has changed since it was loaded here" | Put the file back; **Try again** takes it as it is now |
| "It needs about ... MB, and models may take ... MB together" | Stop another model, or allow more in **Settings > Models** |
| "It needs about ... MB, and ... MB of the ... MB that you lend are free" | Wait for the job to end, stop another model, or lend more |
| "This computer is reserved until ..." | Serve it after that |
| "It is a package of an older Engine, or one without its graph." | Open it in the Engine and [export it](../../user-guide/deployment/export-a-model.md) again |
| "Its file cannot be read as a CyxWiz model" | The file was cut off, or is something else under that name: export the model again. The node's log has the detail |

| Symptom | Cause and fix |
| --- | --- |
| The Engine cannot connect | The node does not run, or **Serve models** is off in its settings, or it listens at another address: compare `network.deployment_address` with the address in the Engine |
| The node's state says "It serves no models: A port for the models is not free", and the **Models** page that the node serves none | Another program uses it. The node works on without its models, and remembers them. Choose another **Port** under **Settings > Models** and restart the node; or end that program, then restart the node or save the settings again |
| A program gets "The node answers programs, not websites." | A web page asked. The node refuses pages of any website; see [Who can ask](http-api.md#who-can-ask) |
