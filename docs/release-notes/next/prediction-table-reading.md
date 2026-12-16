kind: fixed
area: engine
page: user-guide/evaluation/test-results.md

Reopening test results preserves large integer row IDs. Multi-target
regression reads Arrow chunks directly without staging two full copies
of the target columns in double precision.
