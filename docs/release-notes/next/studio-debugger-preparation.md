kind: changed
area: training
page: tutorials/studio-debugger.md

Studio Debugger shows recorded table preparation in Runtime. Inspect a selected row's partition, missing-value replacements and normalization parameters. Local Debug and tabular Smoke use the training partition for measured normalization. Ordered splits now assign membership before connected preprocessing steps fit their parameters. This prevents held-out rows from influencing the fitted values.
