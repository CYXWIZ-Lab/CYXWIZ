# Branching examples

Graphs that are not one straight chain. All three classify
`examples/datasets/metric_blobs.csv` (480 rows, 8 features, 4 classes).

| Graph | What it shows |
| --- | --- |
| `blobs_multibranch_classifier.cyxgraph` | One input read by three branches: a residual (Add) and a wide Tanh branch, concatenated before the classifier (1,972 parameters). |
| `blobs_split_heads_classifier.cyxgraph` | A Split: a shared Dense layer's 16 outputs cut into 6 and 10 for two heads, concatenated before the classifier (356 parameters). |
| `blobs_auxiliary_loss_classifier.cyxgraph` | Two losses: a main head (Dense, ReLU, Dense) and an auxiliary head (one Dense) on a shared Dense layer, each with its own Cross Entropy on the classes, both linked to Adam. The graph trains on the main loss plus 0.3 x the auxiliary loss (the **Weight** of the Auxiliary loss, a pattern parameter). |

Run one: open it in the Engine (**File > Open**), double-click **Metric blobs**
and **Apply**, then **Compile** (F7) and **Train** (F5).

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

More: [Branched graphs](../../../docs/user-guide/graph-editor/branched-graphs.md).
