kind: changed
area: training
page: main-window/data-split-and-loader-dialogs.md

**Any table can keep the rows of a speaker, a patient or a session in one part of the split.** Choose the column under **Keep together** in the Data Split's Properties, or give it the use **Group** on the Data Input. All rows of a value then train, or are all held out, so Validation and Test are about ones the model has never met.

- The same column can be a pin of the Data Loader as well, such as a speaker that the model reads.
- The rule is the one that recordings with a labels file had: each group goes to the part furthest below its share, drawn from the seed. Compile warns when a part is more than 5 points off its share.
- It works for tables in memory and on disk. Compile refuses fewer groups than parts, a row without a value in the column, and cross-validation with such a column.
- **Stratified** has no effect then. Properties hides it, the Data Split's dialog turns it off, and both say why.
- Run Test reads the test part of the split the model trained with, also when the column kept together changed since. The log names the column.
- Parts that a step before the Data Split has marked are kept. Training refuses them when they put rows of one group in two parts.

**A graph that gave a column the use Group before is now split by it.** The use only kept the column out of the model until now. Compile and the run's log say so. To divide each row on its own as before, set the use to **Not used**. A checkpoint of such a run does not go on with the new parts. Tables without a Group column are divided as before, row for row.
