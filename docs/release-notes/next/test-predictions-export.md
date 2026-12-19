kind: added
area: evaluation
page: user-guide/evaluation/test-results.md

**Export predictions with an ID.** **Results > Test** has a new **Export predictions** tab that writes one `<id>,prediction` line per test row for any model: the tested table's ID column (it starts on the column with the ID role, or one named like an ID), then a time-to-event model's risk, a regression's value, or a classifier's class or probabilities. The **Export CSV...** and **Export JSON...** of a time-to-event test now name its objective and C-index and write each row's risk, no longer an empty accuracy.
