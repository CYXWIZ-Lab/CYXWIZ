kind: fixed
area: training
page: main-window/model-window.md

**Training no longer stops at its second progress report on a GPU with a small kernel parameter limit.** The gradient norms behind the **Health** view were evaluated sixteen weight tensors to a launch. From the second sample on, each of them has one more input, and together they passed the 1024 bytes of kernel parameters that Intel's integrated GPU takes under macOS: a model of fifteen or more weight tensors stopped with CW-T-0501, "OpenCL Error (-48): Invalid Kernel when calling clCreateKernel". Each weight's figure is now evaluated by itself.
