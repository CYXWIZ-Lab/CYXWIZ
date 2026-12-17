kind: fixed
area: graph-editor
page: concepts/model-formats.md

The PyTorch code export writes an **Unsqueeze** node. Before, it refused a graph that held one ("code export does not write Unsqueeze layers yet"), so a paired speech model that adds a speaker's vector to every token could not be exported. The node's `dim` counts a sample's axes and torch counts the batch first, so a `dim` of 0 is written `x.unsqueeze(1)`; a negative `dim` is the same axis in both.
