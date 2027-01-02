kind: fixed
area: evaluation
page: user-guide/evaluation/test-a-trained-model.md

Run Test refuses a table whose number columns are not those the model learned, and names the first that differs. A model knows a table's columns by their place, so a table with two columns exchanged, or one renamed, gave a result that looked right and was not. The names are kept with the trained model and its checkpoints; a model from before is tested without the check. A stopped run, and one that starts from a checkpoint's weights, take only the number columns the checkpoint learned. Run Test of a loaded checkpoint whose run had no classes now also refuses a graph that changed since, as it did for one with classes.
