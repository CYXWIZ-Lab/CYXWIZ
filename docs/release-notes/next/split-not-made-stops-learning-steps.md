kind: fixed
area: training
page: concepts/steps-learn-from-train-rows.md

**A split that cannot be made stops a run whose steps learn from the Train rows.** When a stratified Data Split cannot mark the Data Input's rows (a class label with an empty cell, say) and a step after the Data Input learns from the Train rows (a scaler, Missing Value, PCA, a vectorizer, the Cox Model and the others the page lists), the run now stops and says why, naming the column and the step. Before, it went on with a warning in the log, and the step learned from every row, the Validation and Test rows too. With no step that learns, the run goes on as before.
