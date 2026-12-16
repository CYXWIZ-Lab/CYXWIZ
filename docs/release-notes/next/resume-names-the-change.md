kind: fixed
area: training
page: user-guide/training/checkpoints-and-early-stopping.md

A resume refused for a changed setting now names it. The graph's fingerprint holds every node's settings, and it was compared first, so a changed learning rate, optimizer setting or loss setting was refused as "the checkpoint belongs to a different graph". The named settings are now compared first ("the learning rate is 0.02; the checkpoint's run trained with 0.05"), and "a different graph" is the reason only when no named setting changed.
