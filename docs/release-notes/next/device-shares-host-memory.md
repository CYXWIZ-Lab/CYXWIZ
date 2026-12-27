kind: added
area: sdk
page: python/reference/tensors-and-devices.md

`DeviceInfo` says whether a device uses the computer's own RAM as its memory (`shares_host_memory`, with `shares_host_memory_known`), as a processor and most built-in graphics chips do. OpenCL and CUDA devices report it; for a oneAPI graphics chip it is not known.
