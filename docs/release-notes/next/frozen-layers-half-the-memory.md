kind: improved
area: training
page: user-guide/training/fine-tuning.md

**Frozen layers take half the memory.** A frozen layer no longer keeps gradients between training steps, so each of its weights takes about 4 bytes, not 8. **Compile** counts them the same way.
