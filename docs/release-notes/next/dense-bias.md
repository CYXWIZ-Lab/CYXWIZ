kind: added
area: graph-editor
page: reference/nodes/ml-layers/dense.md

**Bias on Dense.** The **Dense** node has a **Bias** setting, on as before. Turn it off for a published layer that has no bias, or before a Batch Norm. A graph file that already said `use_bias` false was trained with a bias until now; it is read as written from this version on.
