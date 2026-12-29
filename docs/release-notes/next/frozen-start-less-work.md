kind: improved
area: training
page: user-guide/training/fine-tuning.md

**Fine-tuning does less work.** When the first layers are frozen, a training step no longer computes gradients for them. It stops at the lowest layer that trains.
