kind: changed
area: install
page: install/supported-gpus.md

On an NVIDIA GPU below compute capability 7.5 (for example the GeForce GTX 10 series), the recommendation in Preferences > Devices now says that CUDA marks the GPU as deprecated, with its compute capability, and that OpenCL is the other route. The compute capability is the one Verify's NVIDIA provider check read on that GPU, so the sentence shows once Verify has checked the provider there. The recommended route itself does not change: it is still the verified one.
