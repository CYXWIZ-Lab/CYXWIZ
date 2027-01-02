kind: added
area: training
page: user-guide/training/recall-of-matching-pairs.md

**An example of two encoders that learn matching pairs.** Open a graph of `examples/cyxgraph/matching_pairs/` and train it to find the recording of a text, and the text of a recording. One graph has the Softmax form of the loss (CLIP), the other the Sigmoid form (SigLIP), and both train on made-up recordings that come with the Engine. A new **Paired Embeddings** has the Sigmoid form: on 5,024 recordings of a real voice it found more of the partners in each of three runs.
