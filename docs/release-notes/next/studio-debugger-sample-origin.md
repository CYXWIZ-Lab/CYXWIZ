kind: added
area: training
page: tutorials/studio-debugger-sample-detail.md

Sample origin distinguishes repeated draws of a row and shows which
transformations were retained. Replay checks distinguish saved samples
from private optimizer verification. New recordings can verify local image,
audio, sparse and token window inputs across restarts. The debugger explains
when a missing or changed reader prevents verification.
CUDA sparse training now groups contributions by feature to prevent
different weight gradients from the same recorded batch.
The NVIDIA Dense provider now combines partial gradients at higher
precision to reduce rounding errors on large batches. Training logs
preserve evidence of provider calls when some layers use ArrayFire.
