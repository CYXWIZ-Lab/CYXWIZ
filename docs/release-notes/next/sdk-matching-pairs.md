kind: added
area: extending
page: sdk/cpp-api/cyxwiz/layers/paired_embeddings.md

The backend has the layer and the loss of two encoders that learn which of their rows belong together (contrastive training, as CLIP and SigLIP), on the device and checked against PyTorch: `PairedEmbeddings` in `cyxwiz/layers/paired_embeddings.h` (both encoders' rows at length 1, with a learned scale held at 100 and, for the Sigmoid form, a learned bias) and `MatchingPairsLoss` in `cyxwiz/losses/matching_pairs.h` (each row's partner against the other rows of the batch; rows of the same item are left out). A module can name the parameters that weight decay must leave alone, such as a learned scale: override `Module::GetNoDecayNames` (in Python `get_no_decay_names`). SGD, AdamW and LAMB skip them whatever an optimizer's own list holds, and so does a graph's L1 or L2 penalty.
