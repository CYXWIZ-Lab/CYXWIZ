kind: fixed
area: training
page: user-guide/training/class-imbalance.md

The Studio Debugger's Loss and Metric Explainer now shows the class weights' values, each beside its class name when the classes have names (`class weights: delta 0.825, east 0.825, ...`), instead of only their count. A run with `class_weight = balanced` no longer logs "the loss is unweighted" on every epoch, Run Test and compile: its loss was weighted. Image and audio runs now word their class log lines by the dataset's folder or labels-file classes instead of an empty label column name.
