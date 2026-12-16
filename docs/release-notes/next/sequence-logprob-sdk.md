---
kind: added
area: sdk
page: sdk/cpp-api/cyxwiz/losses/classification.md
---

**Per-sequence log-probabilities in the SDK.** `cyxwiz/losses/classification.h` gains `SequenceTargetLogProbSums`, which returns for each sequence in a `[batch, seq, classes]` batch the summed log-probability of its class-index targets (positions set to the ignore index are left out) and how many positions counted, and `ScaledTokenLogProbGradient`, the gradient of a per-sequence weighted sum of those log-probabilities with respect to the logits. They are the building blocks of a preference-tuning step for language models.
