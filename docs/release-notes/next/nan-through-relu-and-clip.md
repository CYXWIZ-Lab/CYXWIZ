kind: fixed
area: training
page: known-issues.md

**A NaN stays NaN through ReLU and Clip on every GPU.** On Intel GPUs (OpenCL and oneAPI), a NaN that reached a Clip step came out as the bound, and one that reached ReLU, ReLU6, Leaky ReLU, ELU, SELU, PReLU, Squared ReLU or a ReLU recurrent layer came out as 0, so a run that showed NaN on the CPU could show numbers there; the triplet and cosine embedding losses could turn a NaN into 0 the same way. These now keep NaN on every device, as PyTorch does. The gradient of these activations at a NaN input now also follows PyTorch: ReLU, ReLU6, ELU and SELU pass the incoming gradient (scaled by SELU's scale), Leaky ReLU and PReLU scale it by their slope.
