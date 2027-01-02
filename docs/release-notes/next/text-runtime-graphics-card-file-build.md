kind: changed
area: internals
page: internals/build-from-source.md

Building from source can also build a text runtime module file for graphics cards (`cyxwiz-text-runtime-vulkan`), which computes a language model's scores through Vulkan on NVIDIA, Intel and AMD graphics. It is built when a Vulkan SDK is found (`CYXWIZ_TEXT_RUNTIME_VULKAN`, `AUTO` by default; `CYXWIZ_VULKAN_SDK` names the SDK's folder; `OFF` leaves it out), and its first build compiles the shaders, which takes several minutes. The file is built and tested by itself: the Engine does not load it, so nothing changes for a user.
