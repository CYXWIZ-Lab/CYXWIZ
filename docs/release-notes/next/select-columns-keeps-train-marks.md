kind: fixed
area: data
page: concepts/steps-learn-from-train-rows.md

**Select Columns no longer makes the steps after it learn from the Validation and Test rows.** In a graph with a Data Split the rows carry a hidden mark, Train, Validation or Test, and a step that learns (a scaler, Fill Missing, the Cox Model, a tree model) learns from the Train rows only. Select Columns dropped that mark without a word, so such a step after it learned from every row and its scores could read better than new data would. The mark now stays. A SQL step whose query names its own columns drops it too, as does a Group By; the run now says so in the log, names the step and says what to do (add `__partition__` to the query's columns, or prepare the table in a graph of its own). If one of your graphs has a Select Columns before a step that learns, run it again: its scores can change.
