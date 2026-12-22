kind: added
area: training
page: user-guide/training/time-to-event.md

**Time-to-event models (also called survival analysis).** A table with a time column and an event column (1 = the event happened, 0 = censored) can train a model that ranks rows by how soon the event comes. Set the Data Input's new **Event column** beside the **Label column** (the time), and use the new **Cox Loss** node (Breslow ties, the mean over the batch's events). The Training Dashboard shows the validation and train **C-index** (Harrell's, as lifelines computes it) and the batches with no event; the best epoch, the best checkpoint and early stopping follow the highest validation C-index, and **Run Test** reports the test C-index. An optional strata column scores the C-index inside each group and averages it. An example is in `examples/cyxgraph/time_to_event/`.
