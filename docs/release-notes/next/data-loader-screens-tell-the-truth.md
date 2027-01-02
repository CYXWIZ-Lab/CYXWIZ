kind: fixed
area: data
page: main-window/data-split-and-loader-dialogs.md

**Graphs whose Data Loader has named pins are no longer shown as faulty or unfinished.**

- A table without a label column is no fault when the loss reads its targets from a pin: **Properties** and the **Audit** tab do not warn about it.
- **See a batch** works in Data Pipeline mode. It waited there with "Compiling the graph...".
- The **As compiled** card says **Compile failed** when Compile refuses a graph that has a loss, not "No model to compile".
- Data Studio sees the end of a pipeline run while the Studio window is closed.
- The speech, matching pairs, noise removal, pictures and texts, and speaker verification examples open in Local Training mode.
