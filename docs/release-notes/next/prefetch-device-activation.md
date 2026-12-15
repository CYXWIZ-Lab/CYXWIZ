kind: fixed
area: training
page: training/index.md

Training prefetch now reports worker-device activation failures to the training
caller before reading a batch. It no longer continues on an unintended ArrayFire
route after activation fails. Resetting the batcher starts a fresh activation
attempt.
