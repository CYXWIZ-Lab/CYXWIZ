kind: changed
area: training
page: user-guide/graph-editor/branched-graphs.md

The graph executor prepares input connections and output pins when the model
is built. Training reuses them for forward and backward passes. This avoids
rebuilding and sorting the same connections on each batch. Duplicate node
IDs in a manually constructed plan are rejected before execution.
