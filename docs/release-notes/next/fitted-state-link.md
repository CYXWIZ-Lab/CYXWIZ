kind: added
area: graph-editor
page: user-guide/graph-editor/fit-on-training-apply-to-test.md

**Fitted values travel over a State link.** Every step that fits (the scalers, Quantile and Power Transform, Missing Value, PCA, Truncated SVD, Whitening, Count and TF-IDF) has a **State** output in *Fit + Transform*: it saves its values in the project at each run. Link it to a copy of the step in *Transform Only* on the test rows, and the copy applies the training rows' values and never fits. Without a link, *Transform Only* reads a state file; with neither it says it is not ready. The canvas and Compile refuse rows on a State pin and a State from another kind of step, with the reason. The **Save fitted state** and **Overwrite** settings are gone: a step that fits always saves. **Properties > Fitted state** shows where the values come from and who uses them.
