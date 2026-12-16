kind: fixed
area: engine
page: user-guide/evaluation/test-results.md

Data Studio now distinguishes large integer class labels when both
prediction columns are integers. Reading a table as a test shares repeated
labels, reads scores one row at a time and avoids building a temporary
Arrow table for regression. Clearing a required selection hides the old
report. Replacing a table refreshes its column mapping.
