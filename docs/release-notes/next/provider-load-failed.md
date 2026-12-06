kind: fixed
area: training
page: concepts/gpu-providers.md

A GPU provider whose file is installed but cannot be loaded, because a library it needs is missing (often the GPU driver's) or the file is damaged, is no longer reported as not installed. The run, Compile and the log now say "NVIDIA provider did not load" (or OpenCL), name the file and the system's error, and say to check the driver or reinstall the GPU pack, then start the Engine again, instead of telling you to install a pack you already have. The reason code is `provider_load_failed`; `provider_not_installed` is kept for a provider that is truly absent. No system dialog is shown for such a file.
