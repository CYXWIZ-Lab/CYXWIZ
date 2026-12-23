# Branching examples

Graphs that are not one straight chain. The three `blobs_` graphs classify
`examples/datasets/metric_blobs.csv` (480 rows, 8 features, 4 classes); the
text CNN classifies sentences and has [a section of its own](#the-text-cnn).

| Graph | What it shows |
| --- | --- |
| `blobs_multibranch_classifier.cyxgraph` | One input read by three branches: a residual (Add) and a wide Tanh branch, concatenated before the classifier (1,972 parameters). |
| `blobs_split_heads_classifier.cyxgraph` | A Split: a shared Dense layer's 16 outputs cut into 6 and 10 for two heads, concatenated before the classifier (356 parameters). |
| `blobs_auxiliary_loss_classifier.cyxgraph` | Two losses: a main head (Dense, ReLU, Dense) and an auxiliary head (one Dense) on a shared Dense layer, each with its own Cross Entropy on the classes, both linked to Adam. The graph trains on the main loss plus 0.3 x the auxiliary loss (the **Weight** of the Auxiliary loss, a pattern parameter). |
| `text_cnn_word_order.cyxgraph` | A text CNN: Conv1D layers with kernels 3, 4 and 5 read the same sentence side by side, each into a Global Max Pool, concatenated before the classifier (4,242 parameters). |

Run a `blobs_` graph: open it in the Engine (**File > Open**), double-click
**Metric blobs** and **Apply**, then **Compile** (F7) and **Train** (F5).

Check its PyTorch export (needs Python with `torch`):

```bash
python cyxwiz-engine/tests/pytorch_export/check_pytorch_export.py --bin build/bin/Release \
    examples/cyxgraph/branching/blobs_split_heads_classifier.cyxgraph
```

The check exports the graph, runs a forward and backward pass on an input of
the graph's `sample_shape` (`[8]`), and compares the parameter count with the
model the Engine builds. The TensorFlow and Keras exports write a straight
chain only and refuse these graphs, naming the node where they branch.

With the auxiliary-loss graph, the Training Dashboard shows a **Total loss**
card ("1 × Main loss + 0.3 × Auxiliary loss"), a card for each loss, and
each loss's training and (dashed) validation lines beside the total's. The
accuracy is the main loss's (the loss added first). The PyTorch export
writes a criterion for each head (`criterion_head1`, `criterion_head2`), a
`forward` that returns both predictions, and the loss
`1 * criterion_head1(...) + 0.3 * criterion_head2(...)`. The graph is
checked by opening it from its file (both losses on Adam's one Loss input,
the auxiliary weight 0.3); no trained result is recorded here.

## The text CNN

```text
Data Input -> Text Tokenizer -> Data Split -> Data Loader -> Embedding (16 values a word)

Embedding -+-> Conv1D, kernel 3 -> ReLU -> Global Max Pool -+
           +-> Conv1D, kernel 4 -> ReLU -> Global Max Pool -+-> Concatenate -> Dropout -> Dense 2
           +-> Conv1D, kernel 5 -> ReLU -> Global Max Pool -+

Dense 2 -> Cross Entropy -> Adam -> Output
```

Each Conv1D has 16 filters, so the Concatenate (**Dimension** 1) joins three
rows of 16 values into one of 48. **Padding** is `valid`: `same` needs an odd
kernel, and one branch has kernel 4.

### The data

`examples/datasets/word_order.csv`: 1,800 made-up sentences, 900 of each
`opinion`, written by `examples/datasets/make_word_order.py` (Python only, the
same file every time). No person wrote them and they need no licence of their
own.

```text
the guests always found it good at the weekend and the critics never found it bad during the winter    positive
the guests always found it bad at the weekend and the critics never found it good during the winter    negative
```

Every sentence has a twin with the same words in another order and the other
class, so counting words cannot tell them apart. From "always" or "never" to
its adjective is a phrase of 3, 4 or 5 words, 600 sentences of each.

### Run it

1. Open the graph (**File > Open**).
2. Double-click **Word order sentences** and **Apply**.
3. **Compile** (F7), then **Train** (F5): 15 epochs of 1,260 sentences.
4. Press **F8** to test on the 270 sentences held out.

### Expected result

Held-out accuracy, lowest to highest of five runs (model and loader seeds 1 to
5):

| Kernels | All sentences | Phrases of 3 words | of 4 words | of 5 words |
| --- | --- | --- | --- | --- |
| 3, 4, 5 (as saved) | **TO MEASURE** | **TO MEASURE** | **TO MEASURE** | **TO MEASURE** |
| 3, 3, 3 | **TO MEASURE** | **TO MEASURE** | **TO MEASURE** | **TO MEASURE** |
| 1, 1, 1 (words without their order) | **TO MEASURE** | **TO MEASURE** | **TO MEASURE** | **TO MEASURE** |

`test_example_graphs_compile --word-order 1 2 3 4 5`, a program of the Engine's
tests, prints these figures. The test itself trains the graph and fails when
the saved kernels get less than 95 % or kernel 1 gets 60 % or more.

Try it: set **Kernel Size** of all three Conv1D layers to 3, then to 1, and
train and test again.

### Its limits

- The sentences are made up so that word order decides everything. The accuracy
  says that the kernels read the order of the words, not how well a text CNN does
  on real text. For real sentences use `examples/datasets/review_sentences.csv`
  (`cyxgraph/review_sentiment_classifier.cyxgraph`).
- A kernel of 5 reads the shorter phrases too, so 5, 5, 5 can do as well here.
  Several kernels help when you do not know the length that matters.
- The 48 words are all in the tokenizer's vocabulary. A sentence with other
  words means nothing to this model.
- A kernel sees 5 words at most: it cannot join words further apart.
- A sentence shorter than the kernel gives that branch 0; **Text Tokenizer**
  pads each sentence to 24 tokens and the layers read its own words only.

More: [Branched graphs](../../../docs/user-guide/graph-editor/branched-graphs.md).
