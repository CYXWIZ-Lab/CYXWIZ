# Exporting a model

Train the graph, then **File > Export Model** (Ctrl+E). Without a trained
model the dialog says *No trained model* and asks you to train first.

## Format

Pick one; only the formats this build can write are shown:

| Format | What the file holds |
| --- | --- |
| CyxWiz package (`.cyxmodel`) | The weights with the graph, configuration and, as you choose, the training history. Its graph opens again in CyxWiz. |
| Weights only (`.safetensors`) | The parameter tensors only, readable by other frameworks (PyTorch, safetensors). No graph. |
| ONNX (`.onnx`) | A model for inference in other runtimes, with an opset version. Shown only when the build includes the ONNX exporter. |

A graph with branches (Split, Add, Concatenate, multi-input layers) exports
to a CyxWiz package or to weights only. The package always includes its
graph (the **Graph** box stays on and says why): the graph is what rebuilds
the model around the weights. ONNX is not offered for such a graph yet. The
footer reads "9 layers, with branches" (the 17-node example
`blobs_multibranch_classifier`: 1,972 parameters, 26.2 KB). A CyxWiz package
is how any trained model is saved; there is no separate Save Model.

## File and details

- **File** starts as `<project>/exports/<graph name><extension>`; switching
  the format changes the extension. **Browse...** picks another file.
- **Include** (package only): Graph, Training history. The optimizer state
  is not saved in a package yet; checkpoints keep it.
- **Name** starts as the trained model's name, else the graph's file name.
  **Author** and **Description** are optional; left empty, they keep what the
  trained model already carries.

**Export** writes the file in the background. The result lists the file, its
size, the parameters and layers, and the time, with **Show in folder**,
**Export another** and **Close**. If it fails, the reason is shown with
**Try again**.

Example (sentiment LSTM with word vectors, 1 epoch): `exports/
sentiment_analysis_lstm_word_vectors.cyxmodel`, 2.07 MB, 519,719 parameters
in 6 layers.

A model trained on padded token rows (a Tokenizer's table, token tagging)
whose layers read each row's length ([padding](text.md#padding)) keeps its
pad id and those layers in the package. The inference server then reads each
request row up to its length, as training did: from the request's
`attention_mask` (its 1s first, then its 0s) or, without one, from the token
ids up to the first pad id. A row with a token after its padding is refused
with the row. A package written before this has no such entry and is served
as it trained, without lengths.

# Opening a model file

**File > Open Model File...** (Ctrl+I) reads a model file and opens its graph
in Studio. Choose the file with **Browse...** (it starts in the project's
`exports` folder) or type its path and press Enter. The file is read in the
background, once per chosen file, and the dialog shows:

- the format (*CyxWiz package (CYXW v3)*, *Weights only (safetensors)*, ONNX,
  GGUF);
- Name, Author and Description when the file has them, Parameters ("519,719
  in 6 layers"), Trained (epochs, final accuracy and loss), Contains (graph,
  weights, training history, tokenizer, vocabulary) and Size;
- the layers with their shapes (the first 40, then "and N more").

**Open its graph** loads the package's graph onto the canvas and closes the
dialog. A package of a graph with branches loads back as that graph model
(ModelImporter::ImportExecutableModel), with the same outputs; read as a
layer stack it is refused ("the package holds a graph with branches"), where
it used to keep the layers and drop the branches. The weights are not loaded: train the graph, or load one of its
training checkpoints with **Train > Test > Load Checkpoint for Testing**. A
weights-only file has no graph, so the button stays off and says why. A file
that is not a model says *This file could not be read* with the reason
("[CW-F-0201] Unknown model format").
