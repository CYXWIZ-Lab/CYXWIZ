---
title: Export a trained model
description: Write a trained model to a CyxWiz package or a weights file with File > Export Model, and open a model file's graph again.
type: how-to
area: deployment
audience: user
status: stable
since: 1.0.7
owner: deployment
last_reviewed: 2026-12-30
related:
  - ../../concepts/model-formats.md
  - serve-a-model.md
  - ../../tutorials/save-export-and-use.md
  - ../training/checkpoints-and-early-stopping.md
redirect_from:
  - ../../usage/export_import.md
---

Use this when a graph has trained and you want to keep the model, use its
weights in another framework, or open it again later. What each format
holds is explained in [Model formats](../../concepts/model-formats.md).
A graph that trains no network and fits a **Cox Model** or trees is exported
another way: see
[Run a table model without the Engine](run-a-table-model-without-the-engine.md).

## Before you start

- A graph that has finished training in this session. Without a trained
  model the dialog says **No trained model** and asks you to train first.

## Export the model

1. Choose **File > Export Model** (also in **Deploy > Export Model**) and
   pick the format, or press Ctrl+E for a CyxWiz package. The **Export
   Model** dialog opens.
2. Under **Format**, choose one:

   | Format | What the file holds |
   | --- | --- |
   | **CyxWiz package (.cyxmodel)** | The weights with the graph, configuration and, as you choose, the training history. Its graph opens again in CyxWiz. A CyxWiz package is how any trained model is saved; there is no separate Save Model. |
   | **Weights only (.safetensors)** | The parameter tensors only, readable by PyTorch and the safetensors library. No graph. |

3. Check **File**. It starts as `<project>/exports/<graph name><extension>`;
   switching the format changes the extension. **Browse...** picks another
   file.
4. For a package, set **Include**: **Graph** and **Training history**
   (loss and accuracy per epoch, the run's own measure when it has one, such
   as a C-index, and the epoch the run judged best).
   - **Graph** is ticked and cannot be cleared for a graph with branches
     (Split, Add, Concatenate, multi-input layers) or with an extension
     node: the graph is what rebuilds the model around the weights. Hover
     it for the reason.
   - The optimizer state is not saved in a package; training checkpoints
     keep it.
5. Optional: change **Name** (it starts as the trained model's name, else
   the graph's file name), and fill **Author (optional)** and **Description
   (optional)**. Left empty, they keep what the trained model already
   carries.
6. Click **Export**. The file is written in the background.

The result lists the file, its size, the parameters and layers, and the
time, with **Show in folder**, **Export another** and **Close**. If the
export fails, the reason is shown with **Try again**.

For a CyxWiz package, the Engine checks the saved graph and metadata
together after export. This check does not run the model.

A model trained on padded token rows (a Tokenizer's table, token tagging)
whose layers read each row's length ([padded token
rows](../../concepts/padded-token-rows.md)) keeps its pad id and those layers
in the package. The inference server then reads each request row up to its
length. An optional `attention_mask` must put its 1s before its 0s. The
server replaces masked tokens with the model's pad ID and checks the
visible IDs too. With pad ID `0`, the row `[7, 0, 8]` is refused even with
mask `[1, 1, 1]`. Mask `[1, 0, 0]` leaves only `7` visible. A package
written before this has no such entry and is served as it trained, without
lengths.

For `/v1/predict`, send `word_ids` as rows of tokens and one optional
`sequence_lengths` entry per row. Raw scores retain their model shape.
For taggers, `sequence.batch_first` reports which axis holds the batch.
If both axes match the row count, the saved layout decides. Decoded tag
IDs and labels always follow request row order.

## Serve a package in the Engine

When loading a package, the local server reads the weights, tokenizer and
sequence vocabularies together. To use a newer export, stop the server and
load the updated package.

1. Choose **Deploy > Model Serving**. **Embedded** opens without a sign-in.
   See [Serve a model](serve-a-model.md) for package and port settings.
2. Choose **File**, open a `.cyxmodel` package with its graph, and select
   **Start Server**. **Active Deployments** shows the prediction endpoint.
3. To change the model or device, choose **Stop** under **Active Deployments**.
   Select the device in **Preferences > Devices** if needed, then start the
   server again with the package you want.

Each inference request uses the ArrayFire backend and device on which the
model was loaded. If a worker cannot activate that device, the request
returns HTTP 503 with `error.code` set to `model_device_unavailable`. Stop the
server and reload the package on an available device. A successful health
check confirms that the server is listening. It does not run the model.

## Open a model file's graph

1. Choose **File > Open Model File...** (Ctrl+I).
2. Click **Browse...** (it starts in the project's `exports` folder), or
   type the file's path and press Enter. The file is read in the
   background, once per chosen file.
3. Read what the dialog shows:
   - the format (*CyxWiz package (CYXW v3)* or *Weights only
     (safetensors)*);
   - **Name**, **Author** and **Description** when the file has them,
     **Parameters** (for example "519,719 in 6 layers"), **Trained**
     (epochs, final accuracy and loss), **Contains** (graph, weights,
     training history, tokenizer, vocabulary) and **Size**;
   - the layers with their shapes (the first 40, then "and N more").
4. Click **Open its graph**. The package's graph loads onto the canvas and
   the dialog closes. A package of a graph with branches loads back as that
   graph, with the same outputs.

The weights are not loaded: train the graph, or load one of its training
checkpoints with **Train > Test > Load Checkpoint for Testing**. A
weights-only file has no graph, so **Open its graph** stays off and says
why. To start a graph from a weights file instead, see
[Start from pretrained weights](../training/start-from-pretrained-weights.md).
The `.safetensors` file of a published language model, with its settings and
tokenizer beside it, is
[imported](../training/import-a-published-language-model.md) instead.

## Convert between a file and a folder

The Engine verifies each asset's checksum when it reads a binary package.
If a checksum fails, use a known good copy or export the model again.
Existing v3 packages work without conversion.

Older Engines saved a `.cyxmodel` package as a folder. **Deploy > Convert
Model** turns one layout into the other:

- **Binary to Directory...**: pick a `.cyxmodel` file, then the folder to
  write into. The Engine writes a `<name>.cyxmodel` folder there.
- **Directory to Binary...**: pick a `.cyxmodel` folder, then where to save
  the file.

The result is written to the [Console](../../main-window/console.md) log,
not shown in a dialog: "Successfully converted ..." or "Conversion failed:"
with the reason. A file that is not a package, or a folder that is not a
package folder, is refused with a log line and nothing is written.

## ONNX and GGUF

- **Export**: the released packages are built without the ONNX exporter.
  **File > Export Model > ONNX model (.onnx)** is shown greyed with "ONNX
  export is not compiled into this build.", and the dialog offers only the
  package and weights only. **GGUF LLM package (.gguf)** is shown greyed
  too: the Engine does not write GGUF. See
  [ONNX](../../concepts/model-formats.md#onnx).
- **Open Model File**: the file picker lists `.onnx` and `.gguf` files,
  but the Engine cannot read them. The dialog says **This file could not
  be read**, with a reason saying that reading this format is not
  implemented. Only CyxWiz packages and weights-only files open.

## If something goes wrong

- **No trained model**: train the graph in this session first; the
  trained model is what gets exported.
- **This file could not be read** with "[CW-F-0201] Unknown model format":
  the file is not a model the Engine knows.

## Related

- [Model formats](../../concepts/model-formats.md)
- [Save, export and use a model](../../tutorials/save-export-and-use.md)
- [Checkpoints and early stopping](../training/checkpoints-and-early-stopping.md)
