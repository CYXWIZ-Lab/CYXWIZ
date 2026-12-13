kind: fixed
area: evaluation
page: user-guide/evaluation/decision-boundary.md

**Unloading the data no longer says the graph changed.** After **Unload from memory** in a Data Input, a trained network's plot said *The graph changed after this model was trained*, **Put it on the canvas** was refused, and Run Test on a loaded checkpoint asked for it to be loaded again. Whether the data is in memory is no longer part of the graph's measure; a change to a Data Input's file or settings still is.
