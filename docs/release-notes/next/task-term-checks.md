kind: fixed
area: engine
page: sdk/guides/reward-terms.md

Repeated resets preserve the consistency check for the first observation
step. Training now stops if the combined reward exceeds the finite
Float32 range, even when the individual weighted terms fit. The Engine
releases temporary comparison buffers after each startup check.
