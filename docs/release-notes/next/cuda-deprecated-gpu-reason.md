kind: changed
area: install
page: install/supported-gpus.md

On an NVIDIA GPU below compute capability 7.5 (for example the GeForce GTX 10 series), the recommendation in Preferences > Devices now says that CUDA marks the GPU as deprecated, with its compute capability, and that OpenCL is the other route. The Engine reads the compute capability when it lists the devices, so the sentence shows before any Verify; once Verify has checked the NVIDIA provider there, the figure that check read is used. The recommended route itself does not change: it is still the verified one.
