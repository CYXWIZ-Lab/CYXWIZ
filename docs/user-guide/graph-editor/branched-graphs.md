---
title: Split and merge branches in a graph
description: Send a tensor down several branches with Split or fan-out, and join them again with Concatenate, Add, Multiply or Average.
type: how-to
area: graph-editor
audience: user
status: stable
since: 1.0.7
owner: graph-editor
last_reviewed: 2026-12-24
related:
  - connect-nodes.md
  - compile-and-run.md
  - ../../concepts/model-formats.md
  - ../training/speech-data.md
redirect_from:
  - ../../usage/branched_graphs.md
---

Use this when a model should not be one straight chain: when parts of a
row need their own layers, or a residual (skip) connection adds a block's
input to its output. **Split** sends one tensor down two branches; a merge
node (**Concatenate**, **Add**, **Multiply**, **Average**) joins branches
again. Each branch has its own layers and its own shapes.

## Before you start

- A graph with a Data Input, a Data Split and a Data Loader, as in
  [Compile and run](compile-and-run.md).

## Give two branches different parts of a row

1. On the canvas, add a **Split** node after the Data Loader (or after any
   layer) and connect its input.
2. In **Properties**, set **Split size** (`split_size`): the entries that go
   to **Output 1**. **Output 2** takes the rest.
3. Optional: set **Dimension** (`dim`), the batched dimension to split.
   `1` is the features of a row (the default), `-1` the last dimension. `0`
   is the batch and is refused.
4. Connect each output to the first layer of its branch.
5. Add a merge node and connect the last layer of each branch to it.
6. Compile. **Properties** shows each branch layer with its own input shape.

For **Concatenate**, connect the branch whose values should appear first to
the first input pin. Training uses the same pin order for every batch and
returns each gradient to its original branch.

Split matches PyTorch's `torch.split(x, [split_size, n - split_size], dim)`.
For example, rows of 6 features, Split size 2, Dimension 1:

```text
Data [6] -> Split -> Output 1 [2] -> Dense A (3) --\
                  -> Output 2 [4] -> Dense B (3) ---> Concatenate [6] -> Dense C (2) -> MSE
```

Properties shows Dense A with input `[2]`, Dense B with `[4]`, and the
Concatenate output `[6]`.

## Send the whole tensor down several branches

A node's output can feed several nodes at once: link the Data Loader (or
any layer) to each branch. Every branch receives the whole tensor, and the
gradients that come back from the branches are summed. Split is only needed
to give the branches different parts of a tensor.

## Merge inputs of different sizes

**Add**, **Multiply** and **Average** take inputs of one shape, or of one
rank where every axis that differs is 1 in one of them. The size-1 axis is
repeated to meet the other, as PyTorch broadcasts: a speaker's `[1, 64]`
added to a text's `[T, 64]` adds the speaker to every token, and a `[T, 1]`
gate multiplies every feature of its step. The merge gives the larger size on
each axis. In training, the gradient of the size-1 input is summed over the
axis it was repeated on. Use **Unsqueeze** to give an input the size-1 axis it
lacks (`[64]` to `[1, 64]`): inputs of different ranks are refused.

A merge passes on each row's length from the inputs that have every step: an
input with one step where the merge has more (the speaker above) gives none.

## Combine two inputs in order

Besides the merges, two nodes combine branches in a way that needs their
inputs in order (Input 1, or A, first):

| Node | Per sample | PyTorch |
| --- | --- | --- |
| **Tensor Dot** | A · B, one value per row | `(a * b).sum(-1)` |
| **Tensor Batch MatMul** | A `[rows, inner]` × B `[inner, columns]` → `[rows, columns]` | `torch.bmm(a, b)` |
| **Cross Attention** | Query over Key / Value (see [Cross Attention](../../reference/nodes/attention/cross-attention.md)) | `nn.MultiheadAttention(q, k, v)` |

For example, rows of `[5, 3]`, Split size 2, give A `[2, 3]` and B
`[3, 3]`; Tensor Batch MatMul gives `[2, 3]`; Flatten gives `[6]` for a
Dense.

Inputs are taken by pin, never by the order the links were drawn: linking
Input 2 before Input 1 changes nothing.

## Several inputs

A model has several inputs when one Data Input gives its rows in named
parts, each on its own pin of the Data Loader after it. Today that is a
paired speech Data Input: its Data Loader's **text**, **speaker**,
**audio** and **durations** pins (see
[Load recordings with their text](../training/speech-data.md)). Wire each part you use
into its own branch, and join the branches as any others:

- **Concatenate** after each branch has one vector per row (a Global Avg
  Pool on the text's tokens and one on the audio's frames).
- **Add** to put a speaker's `[1, 64]` vector on every token of a
  `[T, 64]` text (the size-1 axis is broadcast).
- **Cross Attention** to read one part from another (the audio frames
  attending over the text).

The text and the audio carry each row's length, and each part's lengths
reach only the layers its own pin feeds: an LSTM, attention, Transformer
Encoder or Global Avg / Max Pool on the text reads each row up to its text
length, one on the audio frames up to its frames. A layer that reads lengths
and that both padded parts reach is refused at Compile (*a layer masks by
one*): join them with Cross Attention, or after a pool. The speaker has no
length, and a speaker broadcast over every token passes none on.

Inputs from two Data Inputs are refused: rows of two files are not joined.
The PyTorch export writes one `forward` argument per part, in pin order
(`forward(self, text, speaker)`); see
[Export the graph's code](../training/speech-data.md#export-the-graphs-code).

## Try the example

`examples/cyxgraph/branching/blobs_multibranch_classifier.cyxgraph` (17
nodes, 19 links) classifies `examples/datasets/metric_blobs.csv` (480 rows,
8 features, 4 classes; made-up data, no download needed). Every batch goes
three ways:

```text
Data Input -> Data Split -> Data Loader -+-> Dense 32 -> ReLU -> Dense 32 -+
                                         |                                 +-> Add -> ReLU -+
                                         +-> Dense 32 (projection) --------+                +-> Concatenate [48]
                                         |                                                  |
                                         +-> Dense 16 -> Tanh ------------------------------+

Concatenate -> Dropout -> Dense 4 -> Cross Entropy -> Adam -> Output
```

The deep branch and the projection are added (a residual connection, so
they have the same width), and the wide Tanh branch is concatenated beside
them.

1. Open the graph from the Asset Browser or **File > Open**.
2. Double-click **Metric blobs** and click **Apply**. If the dialog does
   not find the file, choose `examples/datasets/metric_blobs.csv` in it.
3. Click **Train**.

It usually stops early, before its 30 epochs, at a validation accuracy near
98 %. Your numbers vary with the device.

### Several kernels over one text

`examples/cyxgraph/branching/text_cnn_word_order.cyxgraph` is a text CNN: three
**Conv1D** layers read the same sentence side by side, with kernels of 3, 4 and
5 words.

```text
Embedding -+-> Conv1D, kernel 3 -> ReLU -> Global Max Pool -+
           +-> Conv1D, kernel 4 -> ReLU -> Global Max Pool -+-> Concatenate -> Dropout -> Dense 2
           +-> Conv1D, kernel 5 -> ReLU -> Global Max Pool -+
```

Each branch ends in one row of 16 values, so **Concatenate** with **Dimension**
1 gives 48. An even kernel, such as 4, needs **Padding** `valid`. The third
branch goes into the merge node's **Input 3+** pin.

The data is `examples/datasets/word_order.csv`: 1,800 made-up sentences whose
class only the order of the words tells. The example's
[README](../../../examples/cyxgraph/branching/README.md#the-text-cnn) has the
steps, the expected results and their limits.

## How a branched graph trains

Every layer runs once, tensors are kept per output pin, and gradients flow
back to each pin separately. A Split's backward pass concatenates its two
branch gradients. The data steps before the layers (Data Split, Data
Loader) hand the batch on unchanged. The results match PyTorch, including a
Data Loader feeding three branches.

## If something goes wrong

The compiler reports each problem on the node, with the shapes involved:

- Split needs its input connected. **Split size** must be at least 1 and
  less than the split dimension, so both outputs keep entries.
- **Add**, **Multiply** and **Average** need inputs of one shape, or of one
  rank whose differing axes are 1 in one input; the error names both shapes.
  **Concatenate** inputs must agree on every dimension except `dim`.
- **Tensor Batch MatMul** needs two matrices per sample, with A's columns
  equal to B's rows.
- An output you leave unconnected is fine: its branch passes a zero
  gradient back.
- In a CNN, put Split after **Flatten**: before it the tensors are images
  `[H, W, C]` and Split cuts rows. Fan-out and **Add** do work on images:
  that is a residual block (see
  [Convolutional layers](../../reference/nodes/categories/ml-layers.md#residual-blocks)).
- **Conv1D** and the 1-D pools run on every branch, each with its own kernel
  and stride: kernels 3, 4 and 5 over the same text, or a residual **Add**
  around a Conv1D. Before an **Add**, or a **Concatenate** with `dim` 2, the
  branches must keep the same steps. When the rows have their own lengths,
  they must do so for every length: a Conv1D with kernel 3 and stride 2 and a
  Max Pool 1D of 2 both make 20 steps of 40, and 20 and 19 steps of 39.
  Compile then names both layers and both counts. Give the branches the same
  stride, and padding that keeps as many steps (`same` with odd kernels), or end
  each one with a global pool first.
- A **Dense** reads one row of values: after a Conv1D or a pool, use **Time
  Distributed** (a Dense on every step), or end the steps with a **Flatten** or
  a global pool.
- A layer that needs every step of a row (a Length Regulator, a Monotonic
  Alignment, or a loss with one target per character, frame or token) needs
  padding `same` and stride 1 in the Conv1D and pool layers before it. Compile
  says which layer changes the steps. An LSTM, GRU, RNN, attention or
  Transformer Encoder reads the steps any stride leaves.
- A **Flatten** after a Conv1D needs rows of one length. On Whole clip audio,
  end the branch with a global pool.
- **Code** writes the graph for PyTorch only, each layer with its own branch's
  steps of every row.
- An **LSTM**, **GRU** or **RNN** that reads a **Time Series Window**'s rows
  gets them as steps: input width steps, with one feature per column. Several
  layers can read the same windows side by side, and a **Dense** beside them
  still reads the plain row. **Code** writes such a graph for PyTorch only.

## Export a branched graph

- **Export Model** writes a branched graph as a CyxWiz package or weights
  only; see [Export a trained model](../deployment/export-a-model.md).
- **Code**: the PyTorch and PyCyxWiz exports write the branches, the
  merges and **Split**. PyTorch writes a Split as `torch.split` and gives
  each output to the layer it is linked to. It does so for a graph with one
  Data Input and no word + part-of-speech fusion, and refuses a Split
  elsewhere. It also refuses a Split of image data (a feature map, flattened
  or not): torch keeps channels first, so the parts would differ. PyCyxWiz
  refuses a **Conv1D**, a 1-D pool and a recurrent layer on a **Time Series
  Window**'s rows.
- TensorFlow and Keras write a straight chain of layers only. They refuse a
  branched graph and name the node where it branches; a Plot or a statistics
  node beside the model does not count. Export such a graph to PyTorch. See
  [What each framework writes](../../concepts/model-formats.md#what-each-framework-writes).

Example: `examples/cyxgraph/branching/blobs_split_heads_classifier.cyxgraph`
splits a shared Dense layer's 16 outputs into 6 and 10 for two heads, then
concatenates them before the classifier: 356 parameters, the same in the
Engine and in its PyTorch export.

## Heads with a loss each

Two heads need not be merged: each can end in a loss of its own, both
linked to the optimizer, which trains on their weighted sum (see
[Several losses](../training/losses-and-optimizers.md#several-losses)).
`examples/cyxgraph/branching/blobs_auxiliary_loss_classifier.cyxgraph`
adds an auxiliary head straight from the shared layer, with its own Cross
Entropy at **Weight** 0.3, beside the main head. The PyTorch export writes
both losses; TensorFlow, Keras and PyCyxWiz refuse a graph with several
losses by name.

## Changes

- Changed in 1.0.8: **Add**, **Multiply** and **Average** broadcast a size-1
  axis.
- Added in 1.0.8: several inputs from one Data Input's named parts (paired
  speech).

## Related

- [Connect nodes](connect-nodes.md)
- [Compile and run](compile-and-run.md)
- [Model formats](../../concepts/model-formats.md)
- [Load recordings with their text](../training/speech-data.md)
