kind: changed
area: training

Training a large model in the Engine needs less device memory. Each layer now takes its new weights before the next layer is updated, so the old and the new weights of the whole model no longer exist together: at its peak **Adam** holds about 16 bytes a trained weight instead of 20, plus a few of the largest tensors and the activations. Gradient clipping no longer makes a second copy of every gradient. On OpenCL devices the Engine also waits for large matrix products, because some drivers keep a hidden copy of the weights they read. Nothing needs to be switched on, and on the CPU the trained values are the same as before. On a GPU a model with 64 MiB of trained weights or more no longer uses the combined Adam step, so its values can differ in the last digits.
