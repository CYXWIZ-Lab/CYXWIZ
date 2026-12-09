# Cyx Transformer Decoder on enwik8

A character-level language model of Wikipedia text built around the **Cyx
Transformer Decoder** node: one Transformer Decoder block run Repeat times
in a row with one set of weights. The lesson
[Train a looped language model with the Cyx Transformer Decoder](../../../docs/tutorials/cyx-transformer-decoder-enwik8.md)
walks through it.

## Files

| File | What it is |
| --- | --- |
| `make_graph.py` | Writes `cyx_transformer_enwik8.cyxgraph`; options `--repeat --step-signal --layout --blocks --epochs --width --heads --context --batch --vocab --chars --doc-chars --corpus` |
| `cyx_transformer_enwik8.cyxgraph` | The graph, `make_graph.py` with its defaults (13 nodes) |
| `plain_decoder_6.cyxgraph` | Baseline: 6 ordinary Transformer Decoder blocks (`--layout plain --blocks 6`): the Cyx model's computation, twice its block weights |
| `plain_decoder_3.cyxgraph` | Baseline: 3 ordinary Transformer Decoder blocks (`--layout plain --blocks 3`): the Cyx model's block weights, half its computation |
| `data/` | Where you put `enwik8.zip`; ignored by git (enwik8 is not shipped) |

## Run it

Download `enwik8.zip` (36 MB) from
[the benchmark site](http://mattmahoney.net/dc/textdata.html) into `data/`:

```
curl -o data/enwik8.zip http://mattmahoney.net/dc/enwik8.zip
```

Then open `cyx_transformer_enwik8.cyxgraph` in any project of the Engine and
click **Train**. No preparation step: the **enwik8 corpus** Data Input reads
the ZIP's one file as a **Text file** and cuts the first 5,000,000
characters into 2,809 rows of about 2,000 characters, each ending at a line
end (`document_id, split, text`). Its dialog sets how much of the text to
use and the row length; a copy of enwik8 elsewhere works too (point the
Data Input at it, or `make_graph.py --corpus <path>`). The headless `cyxwiz-training-profile` cannot run this
graph: it refuses graphs with a data-preparation node (the Tokenizer).

## The graph

```
enwik8 corpus -> Characters (causal windows of 128, vocabulary 256) -> Split 90/5/5
-> Causal LM loader (batch 32, 2 epochs, generation previews)
-> Character embedding 256x192
-> Entry block (Transformer Decoder)
-> Cyx loop x4 (Cyx Transformer Decoder, Repeat 4, Step Signal step_embedding)
-> Exit block (Transformer Decoder)
-> Final norm -> Character logits 256 -> Causal LM output -> cross entropy -> AdamW
```

3 blocks of weights run as 6 block passes. Every block: width 192, 4 heads,
pre-norm RMSNorm, SwiGLU feed-forward 512, RoPE, QK-norm, no biases. AdamW:
learning rate 1e-3, warmup and cosine, gradient clip 1.0, weight decay 0.1
except norms, biases, embeddings and the step embedding.

`--layout cyx-stack` writes three Cyx nodes of Repeat 2 in a row instead
(the same 6 passes; each Cyx node has its own weights).

## Compare with a normal decoder

The two `plain_decoder_*` graphs are the same graph with ordinary
Transformer Decoder nodes in place of the entry block, Cyx loop and exit
block: the same data, block settings, optimizer, seed, split and generation
prompts (sampling seed 7), so their losses and generated text compare
directly with the Cyx model's. Each saves its checkpoints in its own folder
(`checkpoints/plain_decoder_6`, `checkpoints/plain_decoder_3`). Train one,
then compare validation loss after the same epoch, and the generation
previews for the same prompt.

## A run

2026-12-06, the defaults above, GTX 1050 Ti (6 of 6 layers on the GPU):
40,478 windows (1,141 batches per epoch), about 21 minutes per epoch.

| | Train loss | Validation loss | Validation accuracy |
| --- | --- | --- | --- |
| Epoch 1 | 1.927 | 1.598 | 53.9% |
| Epoch 2 | 1.505 | 1.505 | 56.4% |

Test: loss 1.449, 58.5% of characters right. Losses are nats per character.

Generation previews (sampling, temperature 0.8, top-k 40):

| Prompt | Before training | After epoch 2 |
| --- | --- | --- |
| `  <page>\n    <title>` | `чρัל°Cnεyل)eáäUúOgW'ī$z...` | `American Football</title>\n    <id>983</id>\n    <revision>\n      <id>654</id>` |
| `The history of the` | `рMίDーçАνQrsïمeأ}2ั...` | ` ball point of generally, sometimes for central control as the most person and realition` |
| `[[Category:` | `הOهzlγั์-աOá0Éνф-åé...` | `Mac systems]]\n[[Category:Academy Andrew as at the Overline de Arabic]]` |

The validation windows come from the same 5,000,000 characters as the
training windows (the split is by window), so these numbers are not
comparable with published enwik8 results.
