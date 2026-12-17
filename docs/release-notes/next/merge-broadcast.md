kind: changed
area: graph-editor
page: user-guide/graph-editor/branched-graphs.md

Add, Multiply and Average now merge inputs of one rank whose sizes differ where one of them is 1, as PyTorch broadcasts: a speaker's `[1, 64]` is added to every token of a `[T, 64]` text, and its gradient is summed over the tokens. Before, they needed inputs of one shape. Inputs of different ranks, or two sizes other than 1 on an axis, are still refused, and the error names both shapes. A merge passes on each row's length only from the inputs that have every step. Merges of equal shapes work and cost as before, and the PyTorch export writes the same line for them. The PyTorch and PyCyxWiz exports now give a LayerNorm or recurrent layer after an Add the width of its input that is not 1.
