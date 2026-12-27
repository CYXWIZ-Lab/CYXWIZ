kind: fixed
area: training
page: concepts/steps-learn-from-train-rows.md

**A split that cannot be made stops a run whose steps learn from the Train rows.** When a stratified Data Split cannot mark the Data Input's rows (a regression target that holds text, say) and a step after the Data Input learns from the Train rows (a scaler, Missing Value, PCA, a vectorizer, the Cox Model and the others the page lists), the run now stops and says why, naming the column and the step. Before, it went on with a warning in the log, and the step learned from every row, the Validation and Test rows too. With no step that learns, the run goes on as before. An empty label no longer stops the marking: the rows without one are a group of their own, so a Row Filter or Missing Value step after the Data Input can drop or fill them, and the steps after it learn from the Train rows only (before, the marking failed and they learned from every row).
