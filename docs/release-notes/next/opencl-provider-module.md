kind: changed
area: training
page: usage/gpu_providers.md

The OpenCL GPU provider (`cyxwiz.opencl-cell`, recurrent layers and attention on an OpenCL GPU) is now a module of its own, `cyxwiz-opencl-provider`, as the NVIDIA provider is: the Engine's core library no longer needs an OpenCL library to start. When a build made the module and it is missing, an OpenCL run says "OpenCL provider not installed. Install the OpenCL GPU pack." and runs on ArrayFire, as before. The Engine also finds the oneAPI kernel library on the library path, where a oneAPI GPU pack puts it, as well as beside its core library.
