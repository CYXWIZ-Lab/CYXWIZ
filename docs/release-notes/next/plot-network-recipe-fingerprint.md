kind: fixed
area: evaluation
page: user-guide/evaluation/decision-boundary.md

**A network's plot no longer says the graph changed when it did not.** In a graph with a Preparation Recipe, training and the Plot node measured the graph differently, so a Plot on the output layer said *The graph changed after this model was trained* right after Train. Both now measure the graph with its recipes opened to their steps, and an edit inside a recipe now counts as a change; Run Test's and Load Checkpoint's check of the graph use the same measure.
