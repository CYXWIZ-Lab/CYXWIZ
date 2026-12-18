kind: fixed
area: training
page: user-guide/training/studio-debugger.md

The graph canvas reads the current node once per frame and clears its training badge when the run ends. Lowering the trace history limit now trims both recent events and retained node events immediately.

The toolbar and dashboard now both show epoch 1 while the first training batch starts. The toolbar omits the total until it is known.
