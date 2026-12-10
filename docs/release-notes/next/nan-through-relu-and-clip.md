kind: fixed
area: training
page: known-issues.md

**A NaN stays NaN through ReLU, Clip and Binary Cross-Entropy on the ArrayFire route of every device.** On Intel GPUs (OpenCL and oneAPI), a NaN that reached a Clip step came out as the bound, and one that reached ReLU, ReLU6, Leaky ReLU, ELU, SELU, PReLU, Squared ReLU or a ReLU recurrent layer came out as 0, so a run that showed NaN on the CPU could show numbers there. The triplet and cosine embedding losses could turn a NaN into 0 the same way, and Binary Cross-Entropy turned a NaN prediction into a loss of 100. These now keep NaN, as PyTorch does. The gradient of these activations at a NaN input now also follows PyTorch: ReLU, ReLU6, ELU and SELU pass the incoming gradient (scaled by SELU's scale), Leaky ReLU and PReLU scale it by their slope. The networks the GPU providers run as one fused step still turn NaN into 0 at ReLU; that is listed in the known issues.
