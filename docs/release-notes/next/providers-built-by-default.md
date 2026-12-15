kind: changed
area: internals
page: internals/architecture/compute-path-standard.md

Building from source: every neural provider option (NVIDIA, OpenCL, oneAPI) is ON by default on every platform; a provider whose toolkit is missing warns and is left out, as before. A `macos-gpu-dev` preset joins `gpu-dev` and `linux-gpu-dev`. The OpenCL provider now builds and loads on macOS (it includes the system's OpenCL framework header, and the Engine looks for `libcyxwiz-opencl-provider.dylib`); the Linux CI jobs install the OpenCL headers so they compile it too.
