---
title: Train a looped language model with the Cyx Transformer Decoder
description: Build a character-level language model on enwik8 around the Cyx Transformer Decoder, one decoder block run several times with one set of weights.
type: tutorial
area: training
audience: user
status: experimental
since: 1.0.8
owner: docs
last_reviewed: 2026-12-06
related:
  - index.md
  - text-classification.md
  - ../reference/nodes/attention/cyx-transformer-decoder.md
  - ../reference/nodes/attention/transformer-decoder.md
  - ../reference/nodes/text/tokenizer.md
---

In this lesson you train a model that writes Wikipedia text one character at
a time. Its core is the **Cyx Transformer Decoder** node: one Transformer
Decoder block that the model runs several times in a row, with the same
weights every time. Four passes through one Cyx node cost the computation of
four blocks but only the parameters of one.

**You need:** lessons 1 to 5 done and the example folder
`examples/cyxgraph/cyx_transformer_enwik8/` (Python 3 only for step 5). A GPU helps: on
a GTX 1050 Ti one epoch takes about 21 minutes; on a CPU it is much slower.

## What the Cyx Transformer Decoder is

A Transformer Decoder node is one block: masked self-attention, then a
feed-forward network, each with its normalization. A model usually gets
depth by stacking several of these nodes, each with its own weights.

The Cyx Transformer Decoder has every setting of the Transformer Decoder and
two more:

| Setting | What it does |
| --- | --- |
| **Repeat** (1-64) | How many times the block runs in a row. Every pass uses the same weights; in training the gradients of all passes are added into those weights. The canvas shows the count as an ×N badge on the node. |
| **Step Signal** | How the block knows which pass it is on. `none`: it does not. `step_embedding`: a learned vector per pass is added before each pass. `input_injection`: the node's input is added again before every pass after the first. Needs Repeat 2 or more. |

With **Repeat** 1 the node computes exactly what a Transformer Decoder
computes. While the model generates text, each pass keeps its own key/value
cache, so generation stays fast.

When to use it: when you want the depth of several blocks at the parameter
count of one, for example to fit a model in a small memory or a small
download. In our tests on enwik8 the loop beat a stack with the same number
of parameters, and lost to a stack with the same computation (which has more
parameters). To spend fewer passes, train with a lower Repeat.

## 1. Get the data

enwik8 is the first 100 million bytes of an English Wikipedia dump (XML and
wiki markup). It is not shipped with the Engine. Download `enwik8.zip`
(36 MB) from [the benchmark site](http://mattmahoney.net/dc/textdata.html)
into the example folder's `data/` folder, for example:

```
curl -o data/enwik8.zip http://mattmahoney.net/dc/enwik8.zip
```

Nothing to unzip or convert: the graph's **enwik8 corpus** Data Input
reads the ZIP's one file as a **Text file** and cuts the first 5,000,000
characters into 2,809 rows of about 2,000 characters, each ending at a line
end, with the columns `document_id`, `split` (always `train`) and `text`.
Double-click it to see the rows: **Use the first** sets how much of the
text to use (0 for all of enwik8, 20 times longer to train) and **Piece
length** the row length. See
[A text file cut into documents](../main-window/data-input-formats.md#a-text-file-cut-into-documents).

## 2. Open the graph

Open `examples/cyxgraph/cyx_transformer_enwik8/cyx_transformer_enwik8.cyxgraph`
in any project. Its data path is relative to the repository; the Engine
finds it from the graph's folder. The graph has 13 nodes in three rows:

```
enwik8 corpus -> Characters (causal windows) -> Split 90/5/5 -> Causal LM loader
Character embedding 256x192 -> Entry block -> Cyx loop x4 -> Exit block -> Final norm
Character logits 256 -> Causal LM output -> Next-character cross entropy -> AdamW
```

- **Characters (causal windows)** (Tokenizer): one token per character,
  windows of 128 characters. The vocabulary is fitted on the train rows:
  4 special tokens and the 252 most frequent characters, which cover 99.9%
  of the text; the rest become the unknown token.
- **Entry block** and **Exit block** are ordinary Transformer Decoder
  nodes. **Cyx loop x4** is the Cyx Transformer Decoder with Repeat 4 and
  Step Signal `step_embedding`. That is 3 blocks of weights run as 6 block
  passes.
- Every block: width 192, 4 heads, pre-norm RMSNorm, a SwiGLU feed-forward
  of 512, RoPE positions, QK-norm, no biases.
- **AdamW** uses a warmup and cosine schedule, clips gradients at 1.0, and
  skips weight decay for norms, biases and embeddings, including the Cyx
  node's step embedding (`weight_decay_exclude = norms_biases_embeddings`).
- The **Causal LM loader** writes generation previews: three prompts (a
  page title, "The history of the", a category link) continued by 100
  characters, once before training and after every epoch.

Click the Cyx node: **Properties** shows **Repeat** and **Step Signal**
after **Feed-forward Width**, and the **Info** panel explains each part.

## 3. Build it yourself instead

To place the nodes by hand, start from a Transformer Decoder graph (lesson 4
shows how to place and connect nodes):

1. Find **Cyx Transformer Decoder** in the **Attention** category of the
   node palette, or search for "cyx" or "loop".
2. Put it where a Transformer Decoder would go: its input and output are
   `[batch, sequence, width]`, the same as the Transformer Decoder's.
3. Give it the same block settings as its neighbours, then set **Repeat**
   and **Step Signal**.
4. Several Cyx nodes may follow each other; each has its own weights and its
   own step embedding.

The Memory input stays unconnected, as on the Transformer Decoder: a Cyx
node with Memory connected does not compile.

## 4. Train

Click **Train**. Training prepares the windows first (about 40,000 windows:
90% train, 5% validation, 5% test), then runs 2 epochs at batch 32. The
log shows the block as
`CyxTransformerDecoder(d_model=192, heads=4, repeat=4, step_signal=step_embedding)`.

Watch the **Training Dashboard**: the loss is in nats per character. The
generation previews are under the project's
`checkpoints/cyx_transformer_enwik8/` folder; the untrained model writes
random characters, and after each epoch the text looks more like wiki
markup.

One run on a GTX 1050 Ti (about 21 minutes per epoch):

| | Train loss | Validation loss | Validation accuracy |
| --- | --- | --- | --- |
| Epoch 1 | 1.927 | 1.598 | 53.9% |
| Epoch 2 | 1.505 | 1.505 | 56.4% |

Test loss 1.449 (58.5% of characters right). What the model wrote after
epoch 2, given the prompt `[[Category:`:

```
Mac systems]]
[[Category:Academy Andrew as at the Overline de Arabic]]
[[Category:English metrest pr
```

The markup is right and the words are almost English: two epochs on 5
million characters is a small model's start, not a finished one.

The validation windows come from the same 5,000,000 characters as the
training windows (the split is by window, not by position in enwik8), so
the numbers are not comparable with published enwik8 results, which test on
the last 5 million bytes.

## 5. Try other settings

`make_graph.py` in the example folder rewrites the graph with other
settings, for example:

```
py -3 -I make_graph.py --repeat 2              # fewer passes, the same parameters
py -3 -I make_graph.py --step-signal none      # no step signal
py -3 -I make_graph.py --layout cyx-stack      # three Cyx nodes of Repeat 2 in a row
py -3 -I make_graph.py --epochs 4 --width 256
```

Compare two runs by their validation loss after the same number of epochs.

To compare with a normal decoder, the example folder also has
`plain_decoder_6.cyxgraph` (6 ordinary Transformer Decoder blocks: the same
computation as the Cyx model, twice its block weights) and
`plain_decoder_3.cyxgraph` (3 blocks: the same weights, half the
computation). Everything else is the same, including the generation
prompts and seed, so the generated text compares directly
(`make_graph.py --layout plain --blocks N` writes them).

## Export

**PyTorch** export writes the Cyx node as a `RepeatedDecoderBlock` that
runs one block Repeat times, with the step embedding. In Python,
`pycyxwiz.TransformerDecoderLayer` takes `repeat=` and `step_signal=`.

## Next

- [Cyx Transformer Decoder node](../reference/nodes/attention/cyx-transformer-decoder.md):
  every setting.
- [Tokenizer node](../reference/nodes/text/tokenizer.md): the causal windows
  and the vocabulary.
