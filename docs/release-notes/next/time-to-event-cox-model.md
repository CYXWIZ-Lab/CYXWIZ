kind: added
area: training
page: user-guide/training/classic-cox-model.md

**Cox Model node (time to event).** The new **Cox Model** node (Analytics) fits the classic Cox proportional hazards model on a time column and an event column (1 = the event happened, 0 = censored), by Newton-Raphson with an optional L2 **Penalizer** that means what lifelines' `penalizer` means, and Efron (default) or Breslow ties. It learns from the Train rows when a Data Split marks them, appends each row's **risk** (the log partial hazard), gives one row per feature with its coefficient, hazard ratio, standard error, z and p-value, and reports the C-index of the Train, Validation and Test rows. The **Classic Model Predictor** scores other rows with the saved model. An example graph is `examples/cyxgraph/time_to_event/time_to_event_cox_model.cyxgraph`.
