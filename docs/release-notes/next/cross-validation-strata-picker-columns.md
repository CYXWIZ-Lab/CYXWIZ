kind: changed
area: evaluation
page: user-guide/evaluation/cross-validation-and-learning-curves.md

**Cross-validation's strata picker lists the columns the data steps make.** In Data Studio > Results > Cross-validation, the **Strata column** list holds the Data Input's columns, and once the graph's data steps have run (and until one of them is changed) it holds the columns of their table instead, so a column a step adds (a Column Appender, a SQL step) can be picked and a column a step removes is no longer offered. The time, the event and the split's own column stay out of the list, as does the Cox Model's risk column in a graph that trains nothing. The time-to-event example gains a graph that keeps its cross-validation settings in a Cross-Validation node (`examples/cyxgraph/time_to_event/time_to_event_cross_validation.cyxgraph`); its README shows the figures of a cross-validation, of **Train on all rows** and of the classic Cox model's **Fit on all rows**.
