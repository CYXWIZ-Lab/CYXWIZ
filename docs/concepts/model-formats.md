---
title: Model formats
description: What a .cyxmodel package, a training checkpoint, a weights file, exported code and a table package each hold, which formats the Engine reads and writes, and their limits.
type: explanation
area: training
audience: user
status: stable
since: 1.0.7
owner: training
last_reviewed: 2026-12-30
related:
  - ../user-guide/training/checkpoints-and-early-stopping.md
  - ../user-guide/training/start-from-pretrained-weights.md
  - ../user-guide/deployment/export-a-model.md
  - ../user-guide/deployment/run-a-table-model-without-the-engine.md
  - numerical-accuracy.md
---

A trained model leaves the Engine in one of five forms: a **CyxWiz
package** (`.cyxmodel`) that can be opened and used again, a **training
checkpoint** kept by a run, a **weights file** for other frameworks,
**Python code** that rebuilds the model elsewhere, or, for a Cox model or
trees on a table, a **table package** that scores new rows without the Engine.
The graph itself is saved separately, as a `.cyxgraph` file in the project.

## The forms at a glance

| Form | Written by | Holds | Opens again in CyxWiz |
| --- | --- | --- | --- |
| `.cyxgraph` | Saving the graph | Nodes, settings and links; no weights | Yes, as the graph |
| `.cyxmodel` | **File > Export Model** (Ctrl+E) | The graph, the weights, the training configuration, optionally the training history, and the assets the model needs | Yes: **File > Open Model File** |
| Checkpoint folder | A training run (the best validation checkpoint) | The weights and the run's metadata | Yes: **Train > Test > Load Checkpoint for Testing**, or as the start of a new run |
| `.safetensors` | **File > Export Model** | The weight tensors only | As starting weights for a matching graph |
| Python code | **Code** on the Studio bar | The model as PyTorch, TensorFlow, Keras or PyCyxWiz code | No |
| Table package folder | The command `cyxwiz-engine --export-package` | The graph's data steps, the values and models they fitted, and the Python program that runs them | No: Python runs it |

## The CyxWiz package

A `.cyxmodel` file is a single binary package (format version 3, "CYXW
v3"). Packages saved by older Engines as a folder can still be read. Inside
it:

```mermaid
flowchart TB
    P[".cyxmodel"] --> M[manifest.json<br/>name, author, versions]
    P --> G[graph.cyxgraph<br/>the graph]
    P --> C[config.json<br/>optimizer, loss, batch, input shape]
    P --> H[history.json<br/>training history, optional]
    P --> W[weights/<br/>one file per tensor + manifest]
    P --> A[assets the model needs]
```

The assets depend on the model:

- a text model's **tokenizer** (its configuration, vocabulary, and a
  SentencePiece model when it used one);
- a sequence-tagging model's **token, part-of-speech and tag vocabularies**;
- a tree model's **fitted trees**;
- a reinforcement-learning policy's **environment and observation
  normalisation**.

`history.json` holds the loss and accuracy of every epoch, and the values of
the run's own measure when it has one, under that measure's name: `c_index`
and `val_c_index` for a time-to-event run (`null` for an epoch with nothing to
measure). Its `best` part says what the run was judged by and which epoch
that chose: `best.by` is `val_` and the measure's name when the measure judges
the run, `val_loss` for every other run with validation, and `loss` for a run
without; `best.epoch` is that epoch, counted from 1 as on the Training
Dashboard (0: not known). `best.loss` and `best.accuracy` are the lowest
training loss and the highest training accuracy of any epoch. A package from
an older Engine has no `best.by`: its `best.epoch` is the epoch of the lowest
training loss, counted from 0.

The history of a model trained on another computer and saved from the
**P2P Training** panel holds the loss and accuracy of each progress report,
not of each epoch, so nothing in it says which epoch was the best:
`best.by` is `not_known`, `best.epoch` is 0, and there is no `best.loss` or
`best.accuracy`.

The graph is included by default, because the graph is what rebuilds the
model around the weights. Only a plain stack of layers can leave it out; a
graph with branches (Split, Add, Concatenate) or an extension node always
includes it, and is rebuilt as that graph, with the same outputs. Opening a package loads its
graph onto the canvas, not its weights: train the graph, or load one of its
checkpoints for testing. How to export and open a package is in
[Exporting a model](../user-guide/deployment/export-a-model.md).

A model of recordings needs no data set to be rebuilt: how many values a
frame has follows from the feature node's settings, and recurrent, Conv1D,
attention and pooling layers take any number of frames. A layer that reads a
whole recording at once, such as a **Flatten** before a Dense, is sized by
the number of frames. A package exported by the Engine keeps that number and
opens. One without it opens only while a data set of that name is loaded, and
is refused otherwise, naming the layer; so is a checkpoint. The same holds
for a speaker model whose **Cosine Dense** counts its classes from the data.
An **Attentive Pool** or a **Global Avg Pool** in place of the Flatten, and a
typed number of classes, make the model open anywhere.

For an older package folder without a graph, the model importer can rebuild
a Dense stack with ReLU between layers. It pairs each weight and bias by
layer number, including when two layers have the same shape. Keep the
graph in a new package so the importer can rebuild the original model.

The optimizer's state is not saved in a package. A package holds up to
2 GB of content in up to 100,000 files; larger models do not fit.

## Training checkpoints

A run with **Save the best validation checkpoint** on keeps one checkpoint,
`best`, and replaces it whenever validation improves. A checkpoint folder
holds `metadata.json` (the epoch and step, losses and metrics, the learning
rate, the seeds, the Data Split it trained on), a `model/` folder with one
`.bin` file per weight tensor and a manifest naming each layer's parameter,
and a language model's tokenizer. It stores the weights, not the optimizer's
state.

Where checkpoints go and how to start a new run from one is in
[Checkpoints, early stopping and resume](../user-guide/training/checkpoints-and-early-stopping.md).

## Weights from and for other frameworks

**Export** to `.safetensors` writes the parameter tensors only, readable by
PyTorch and the safetensors library. It has no graph, so CyxWiz cannot open
it as a model on its own.

**Start from** reads pretrained weights into a matching graph: a PyTorch
state-dict (`.pth` or `.pt`, in the current and the pre-1.6 format) or a
`.safetensors` file. The Engine reads these files without PyTorch. A
PyTorch file contains a pickle, which in Python can run code when loaded;
the Engine reads it as data only, knows the few constructions a state-dict
uses, never imports or calls anything the file names, and refuses any other
object with the reason. See
[Start from pretrained weights](../user-guide/training/start-from-pretrained-weights.md).

Image layers store their data as height, width, channel; PyTorch uses
channels first. Importing and exporting weights convert between the two.

## ONNX

Builds with the optional ONNX exporter can write models with Float32 predictions.
Released packages without that exporter offer the CyxWiz package and
weights only. The batch size can vary. Each sample has a fixed shape.

- Dense stacks use the trained weights, biases and supported activations.
  LayerNorm requires opset 17 or later. For an input with several dimensions
  before Flatten, keep the trained sample shape.
- Attention and branched graphs use opsets 13 through 20. Split, Add,
  Average, Multiply, Concatenate and Batch MatMul can feed a single
  prediction. Feed every input the same nonempty batch.
- The BERT sequence classifier uses opset 17 through 20. Its initial
  Embedding takes Int32 token IDs in `input` with shape `[batch, steps]`.
  Use the trained number of steps and IDs in the vocabulary range.
  The saved eight-step example adds sinusoidal positions, runs a Transformer
  Encoder, selects the first token and returns two raw class scores per row.
  The token classifier instead applies the same Dense head to every step,
  returning five class scores per token in the saved example.
  The batch size can be one. When the trained model derives lengths
  from token IDs, right-pad shorter rows with its padding ID. Attention
  reads the prefix before the first pad. An all-pad row reads one position.
  The ONNX graph derives those lengths from `input` too.
- Multi-Head Attention takes a sample shaped `[steps, embed_dim]`. The
  exporter preserves causal masks, causal sliding windows and grouped
  or shared Key and Value heads. Sliding windows with an explicit padding
  route, rotary embeddings, ALiBi, QK normalization and logit softcaps
  are unsupported.
- Cross Attention can use a Split or separate named inputs. Query can
  have a different number of steps from Key. Key and Value must have
  the same shape and the same number of valid steps in every row.
- When a layer reads padding lengths, supply an Int64 vector of shape
  `[batch]` named `lengths` for a single input or `<field>_lengths` for
  each named input it reads. For example, feed `key_lengths` and
  `value_lengths` with `[3, 1]` for two rows with three and one real
  context steps. Each length must be between one and the fixed number
  of steps. Padding follows the real steps. The mask excludes padded
  keys and leaves the number of query rows unchanged.
- Export rejects unsupported operators, computed lengths, row conversion
  to steps, extension nodes and arbitrary external masks. Use a CyxWiz
  package to preserve the full graph for training.

Opening an ONNX or GGUF file with **File > Open Model File** is not
implemented: the dialog says the file could not be read.

GGUF is not written.

## Python code

**Code** writes the graph as Python for PyTorch, TensorFlow, Keras or
PyCyxWiz (the Engine's own Python module), into the Script Editor or a `.py`
file. A reinforcement-learning graph exports as Stable-Baselines3 PPO, SAC,
TD3 or DQN, the algorithm its node trains (PyTorch code, whichever framework
is chosen). The code holds the model's
definition, loss and optimizer, not the trained weights. PyTorch writes the
training loop as comments, PyCyxWiz writes a `train` method, and TensorFlow
and Keras compile the model and leave `fit` commented out.

The example code scales the data as the graph's **Normalize** node does, before
the model and the loss read it. It has the mean and std that are set on the
node, or those of the trained model in use, when that model measured them for
the same node. Otherwise the line says that you have to put them there: a run
measures them on the training rows, and the code has not seen those rows. For
audio, the steps at the top of the file name the Normalize instead. Code
that reads the graph's CSV file itself measures them as a run does.

For a fixed input shape, PyCyxWiz can generate **Tensor Index Select**
followed by an optional **Squeeze**. Call `model.forward(x, training=True)`
then `model.backward(gradient)` once with a gradient matching the output.
Axis 0 selects steps in `[batch, steps, features]`. Selecting the same step
twice adds both gradient contributions. The batch axis stays in place.

For a selected vector feeding a Dense head, the generated model also supports
`train_batch` with constant Adam and unweighted mean Cross Entropy or MSE.
For classification, supply one Int32 class label per sample. This path
takes prepared samples with no separate length vector.

### Train a BERT classifier in PyCyxWiz

The two **Task 51 BERT** starters generate a trainable `GeneratedModel`.
Supply prepared Int32 token IDs shaped `[batch, 8]` for their default
settings. Each row uses the same vocabulary as the graph. Right-pad shorter
rows with ID 0. The model reads up to the first pad, with a minimum of one
step per row. To set explicit lengths, pass one integer per row in the
range 1 through 8.

| Starter | Int32 targets | Float32 logits |
| --- | --- | --- |
| Sequence classifier | `[batch]` | `[batch, 2]` from token zero |
| Token classifier | `[batch, 8]` | `[batch, 8, 5]` |

For example, after generating the sequence classifier, run this in the
same Python session.

```python
import numpy as np
import pycyxwiz as cx

model = GeneratedModel()
ids = cx.Tensor.from_numpy(np.array([[2, 8, 9, 0, 0, 0, 0, 0],
                                     [1, 4, 6, 7, 3, 0, 0, 0]], dtype=np.int32))
labels = cx.Tensor.from_numpy(np.array([1, 0], dtype=np.int32))
loss = model.train_batch(ids, labels)
logits = model.predict(ids)
```

Both starters train the embedding, encoder and classifier together
with mean cross entropy and Adam. The token classifier masks targets
past the supplied or inferred lengths and honors the loss ignore index.
For multiple epochs, pass `model.train` a function of the epoch number
that yields `(ids, labels, lengths)` batches. Use `None` for inferred lengths.
The caller supplies tokenization and the train and validation split.
Use ONNX export on a trained run for a portable inference model.

### What each framework writes

| Framework | The model | Branches and merges | Loss and optimizer |
| --- | --- | --- | --- |
| PyTorch | An `nn.Module` class and its `forward` | Yes: an output read by several layers is kept, and **Add**, **Multiply**, **Average** and **Concatenate** combine their inputs. **Split** is written as `torch.split`, each output going to the layer it is linked to. **Unsqueeze** is written as `unsqueeze`, one axis later than the node's `dim` of 0 or more: the node counts a sample's axes, torch counts the batch first. A graph with several input nodes, or a word and a part-of-speech **Embedding** joined by a **Concatenate**, is written as a chain, and a **Split** in it is refused, as is a Split of image data | The graph's loss nodes and optimizer node, with their settings; with several losses, a criterion each and a loss of each times its **Weight**, summed; one loss of another weight than 1 times its weight |
| PyCyxWiz | A class whose `forward` names every node's output | Yes, **Split** included | Adam and cross-entropy in the example loop, times the loss's **Weight** when it is not 1; a graph with several losses is refused |
| TensorFlow | A `tf.keras.Model` subclass | No: one straight chain. A branched graph is refused, naming the node where it branches | Adam and sparse categorical cross-entropy, with `loss_weights` when the loss's **Weight** is not 1; a graph with several losses is refused |
| Keras | A `keras.Sequential` list | No: one straight chain. A branched graph is refused, naming the node where it branches | Adam and sparse categorical cross-entropy, with `loss_weights` when the loss's **Weight** is not 1; a graph with several losses is refused |

PyTorch alone writes **Squeeze-Excitation**, **Attentive Pool**, **Cosine Dense**
and the **Angular Margin Loss**, each as a class in the file; the number of people
or classes a Cosine Dense counts from the data is written as it is when you
export, so load the data first.

PyTorch alone writes **Paired Embeddings** and the **Matching Pairs Loss**, a class
each, in the form set on the layer: see
[Export the graph's code](../user-guide/training/speech-data.md#export-the-graphs-code).

PyTorch alone writes **Conv1D**, **Max Pool 1D** and **Avg Pool 1D**, in a
chain or a branched graph, and an **LSTM**, **GRU** or **RNN** on a **Time
Series Window**'s rows (the code turns each row into its steps first); the other
frameworks refuse both by name. With padded rows the code reads each row's own
steps, as the Engine does. A graph of 1-D layers needs a loss: its compiled plan
says whose steps each layer reads.

Every framework refuses a graph that holds **Cross Attention**, **Linear Attention**, **Conv3D**, an image
transform or augmentation node, the **Quality Analyzer**, or an extension
node that is a layer or a loss: the file then holds a comment naming the
node and the reason. TensorFlow and Keras also stop at a **Transformer
Encoder**, **Transformer Decoder** or **Positional Encoding**, and at a
**LayerNorm** with a set `normalized_shape`. PyCyxWiz stops at a
**BatchNorm**, and at a **LayerNorm** set to `AUTO` whose width the graph
does not give. Those files raise `NotImplementedError` with the reason.
PyTorch also stops at a layer it cannot write yet (an **Upsample**, for
example), naming it, and at a graph with no model layers (a data or
analysis pipeline: run it in the Studio); TensorFlow, Keras and PyCyxWiz
write an empty model for such a graph. Every framework stops at a
reinforcement-learning graph that does not compile.
[Known issues](../known-issues.md) lists the exports that can write a model
other than the graph's.

The PyTorch export is tested: small models trained in the Engine and through
their exported code must agree step by step (see
[Numerical accuracy](numerical-accuracy.md)). **Code** runs its own checks
and can refuse a graph that the compile report calls ready.

## The table package

A graph that prepares a table and fits a **Cox Model**, trees or a blend of
them has no network, so none of the forms above holds what it learned together
with the steps before it. The table package does. It is a folder, not one file:

| File | What it holds |
| --- | --- |
| `plan.json` | The Data Inputs with their columns and types, and each step in order: its query, or the values it fitted |
| `model/` | One file for each model the steps fitted |
| `predict.py`, `prepare.py` | The program that reads new rows, runs the steps and writes the answers |
| `requirements.txt` | The Python packages the program needs, with their versions: DuckDB, PyArrow and NumPy |
| `README.md` | The files of new rows it needs, their columns and the command to run |
| `LICENSE` | The program's licence, Apache 2.0 |

Python 3.10 to 3.13 reads it, on any computer; the Engine does not. It differs
from a `.cyxmodel` in three ways:

- it holds the **data steps** too, so it takes the raw files, where a
  `.cyxmodel` holds the network and what turns its input into numbers;
- it **runs without CyxWiz**, and cannot be opened in it: it does not hold the
  graph, so keep the `.cyxgraph`;
- it holds **no network**: a graph that trains one is refused, and exports as a
  `.cyxmodel`.

It holds none of the training rows, only the names and digests of their files.
Not every step has a place in it: a graph with another one is refused, with the
reason and what to do instead, and nothing is written. How to write and run one
is in
[Run a table model without the Engine](../user-guide/deployment/run-a-table-model-without-the-engine.md).

## Design choices

- **The graph travels with the weights.** A `.cyxmodel` can always be opened
  again, and the weights never lose the structure that gives them meaning.
- **Weight files are data.** Reading PyTorch files without unpickling them
  as code lets you use published weights without running what is in them.
- **Say when a format cannot hold the model.** A model a format cannot
  describe is refused with the reason, never written incomplete. The Python
  code exports are not there yet: [Known issues](../known-issues.md) lists
  where TensorFlow, Keras and PyCyxWiz code still differs from the graph.

## Limits

- No optimizer state in a package or in the best checkpoint: a new run from
  them starts its optimizer fresh.
- A `.cyxmodel` package holds at most 2 GB.
- No ONNX or GGUF export in the released packages, and no ONNX or GGUF
  import.
- A table package is written by a command only; no menu entry writes one.

## Related

- [Exporting a model](../user-guide/deployment/export-a-model.md)
- [Run a table model without the Engine](../user-guide/deployment/run-a-table-model-without-the-engine.md)
- [Checkpoints, early stopping and resume](../user-guide/training/checkpoints-and-early-stopping.md)
- [Start from pretrained weights](../user-guide/training/start-from-pretrained-weights.md)
