---
title: Padded token rows in training
description: How training reads padded token rows, sizes the Embedding from the vocabulary, and masks padding in recurrent and attention layers.
type: explanation
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-25
related:
  - ../user-guide/data-studio/text.md
  - gpu-providers.md
  - ../user-guide/deployment/export-a-model.md
redirect_from: []
---

A Tokenizer's table gives every row the same length: the row's tokens, then
padding. Training reads each row only up to its real tokens, so a padded row
gives the same result as the row alone.

## Padding

The Tokenizer pads each row after its tokens with **Pad value** (`pad_value`,
the vocabulary's [PAD], 0, by default) up to **Max length**. Training counts
each row's real tokens up to its first pad, and every batch carries each
row's length (the Studio Debugger's first batch shows them, and the padding
share). So:

- Rows must be padded at the end. A token table with a token after a pad in
  a row (padded at the front, as Keras `pad_sequences` does by default, or a
  pad inside the text) stops the run with the role and the row: pad the text
  after its tokens (`padding='post'`).
- A row with no tokens (an empty review) reads as one token, its first pad;
  the run warns once per role with the number of such rows.
- **Pad value** cannot be a real token's id (such as [UNK]'s): the Tokenizer
  refuses it, since padding and that token would read the same. Use the
  vocabulary's pad id, or an id no token has.
- A table of token ids without a Tokenizer has no padding: its rows are read
  as they are, with no lengths.

The NER Sequence Builder's table gives each sentence's real tokens in its
`sequence_length` column (at most the maximum length), as training counts
them.

## Batch length

Token tagging and language-model batches (token windows, preference pairs)
are padded to the batch's longest row, never past the maximum length or the
window context; above a context of 256 the length is rounded up to a
multiple of 64, so the device keeps buffers for a few lengths only: a batch of short rows is built and trained at its own
length, so rows much shorter than the context train in a fraction of the
time. The loss and the gradients are those of the full-length batch: the
padded targets are not counted, and every layer the steps pass keeps each
row's real steps apart from its padding (the layers listed in [pool the
tokens](#pool-the-tokens), causal attention included). A preference pair's
two windows share one length. A model with a layer that reads the padded
steps (a Flatten, a Dense over the steps, a Cross Attention, a recurrent
layer without **Return Sequences**) pads every batch to the full length; the
run log names the layer. A Tokenizer's table read as rows (classification)
keeps its **Max length**.

## The Embedding's rows

The Embedding that reads the Tokenizer's ids needs a row for every id: its
`num_embeddings` must be at least the vocabulary's size (ids run from 0 to the
size - 1, the four special tokens [PAD], [UNK], [BOS] and [EOS] included). The
Tokenizer writes its vocabulary size and pad id with its table, so:

- when the run starts, an Embedding with fewer rows than the vocabulary stops
  it before the first step, naming the node and both numbers;
- compiling the graph says the same when the tokenized table is loaded, and
  warns when `num_embeddings` is below the Tokenizer's **Max vocabulary size**
  (the real vocabulary, checked when the run starts, may be smaller);
- an Embedding `padding_idx` that is set and is not the Tokenizer's pad value
  is warned: the padding would be learned as a token. The warning advises
  the pad value as `padding_idx` when the Embedding has that row; when the
  pad value is past its rows, it advises raising `num_embeddings` first
  (or `padding_idx` -1), since `padding_idx` must name a row of the table.

A table of token ids made elsewhere carries no vocabulary size: it is not
checked. Token tagging and language models build their vocabularies from the
data, and the run sets the Embedding's rows (and the tag or token head's
units) from them; the run log names the node and the typed and set values.

## The padding is always masked

There is no switch to train on the padding. Every forward of a model that
reads the lengths reads them the same way: training and Run Test from the
batch, and the Studio Debugger, explanations, layer views and the inference
server from the token ids (each row up to its first pad). Where it looks
keeps each sentence's own length while it covers a token with the pad id, so
the covered token stays inside the sentence. A saved model (`.cyxmodel`)
keeps the pad id and which layers read the lengths ([export a
model](../user-guide/deployment/export-a-model.md)).

## Recurrent layers on tokens

An LSTM, GRU or RNN reads the token ids through an Embedding. Its **Dropout**
(`dropout`, 0 by default, below 1) drops that share of each stacked layer's
outputs while training, between the layers: never after the last layer, and
never in validation, Run Test or inference, as PyTorch's `nn.LSTM(dropout=...)`.
With **Layers** 1 there is nothing between layers to drop: the compile warns
and nothing is dropped; put a Dropout node after the layer instead. A stacked
one-direction layer with dropout trains on ArrayFire on the chosen device (the
GPU providers run no dropout between layers); a bidirectional one keeps its
provider ([GPU providers](gpu-providers.md)).

With **Return Sequences** off a recurrent layer gives the next layer one
vector per row: one direction, its output after the last step; a
bidirectional layer, the forward direction after the last step joined with
the reverse direction after the first step, where it has read the whole
sequence (PyTorch's `torch.cat([h_n[-2], h_n[-1]], 1)`, Keras'
`Bidirectional(return_sequences=False)`).

On padded token rows (a Tokenizer's table, token tagging, language-model
windows) an LSTM, GRU or RNN reads each row up to its length, as PyTorch's
packed sequences (`pack_padded_sequence`): a row's state stops at its last
real step (the padding never steps it, so a long run of padding after a short
row cannot overflow it), the steps past a row's length give 0 and get no
gradient, the reverse direction of a bidirectional layer
reads the row backwards from its last real token, and without **Return
Sequences** the layer gives the row's last real step. Layers after the time
axis ends (after a layer without Return Sequences, a Flatten, a Dense, a
convolution or a pool) do not read the lengths. In a graph with branches the lengths
follow the links: an Add, Multiply or Average of branches, and a Concatenate
or Split on the last (feature) axis, keep the time axis; another graph
operation ends it for what comes after. Such a layer trains on ArrayFire on
the chosen device ([GPU providers](gpu-providers.md)). The PyTorch export
packs the rows the same way.

## Attention on tokens

On padded token rows a Multi-Head Attention, a Transformer Encoder and a
Linear Attention give the padded keys no attention, as PyTorch's
`key_padding_mask` / `src_key_padding_mask`: each row's real tokens give what
the row gives alone, and a padded token gets no gradient when its own output
takes none. The padded positions themselves are still computed (from the real
keys), as PyTorch's standard path does, so a Flatten after the encoder reads
them. A causal attention (a language model) masks them too, as PyTorch's
`is_causal` with `key_padding_mask`: its real tokens are unchanged (no real
token sees a later pad), and a padded position attends to the row's real
tokens only. With a sliding window a causal Multi-Head Attention leaves the
padding unmasked (a padded position past the window would see no token); its
real tokens see no pad either way. On a CUDA or OpenCL GPU a
Multi-Head Attention over padded keys runs the providers' fused kernels,
which stop each row's keys at its length; on oneAPI and on the CPU it runs
ArrayFire's masked path on the chosen device ([GPU
providers](gpu-providers.md)). The PyTorch export passes the same masks.

## Pool the tokens

A **Global Avg Pool** or **Global Max Pool** after the tokens (an Embedding,
a recurrent layer with **Return Sequences**, an attention or Transformer
layer) pools each row over its own real tokens: the mean divides by the row's
length, the maximum never comes from a pad, and the pads get no gradient.
With **Statistics** set to **Mean + std**, Global Avg Pool gives each
feature's mean, then its standard deviation, so the Dense after it reads twice
the features. An **Attentive Pool** gives the same two, weighted by how much the
model finds each step counts; the pads get no weight.

The lengths reach the pool through the layers that keep each step apart from
the padding: Embedding, Positional Encoding, Layer Norm, Dropout, Time
Distributed, activations and Softmax, and the recurrent and attention layers
above (causal ones too: the pads come after every real token). A **Cross
Attention** keeps the steps but stops the lengths: it attends to its Key and
Value inputs without a mask, so their pads are mixed into the real steps. A
pool after it pools every step, pads included, and **Compile** warns, naming
the layer where the lengths stopped. A Dense ends the steps: it reads each
row's tokens as one row of values (use **Time Distributed** for a Dense on
every token).

## Related

- [Text in Data Studio](../user-guide/data-studio/text.md)
- [GPU providers](gpu-providers.md)
- [Export a model](../user-guide/deployment/export-a-model.md)
