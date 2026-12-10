kind: fixed
area: install
page: install/gpu-packs.md

**Starting the Engine without a GPU pack no longer writes a `sym` folder.** On a Windows PC without the CUDA or OpenCL pack, starting the Engine could create a `sym` folder in the folder the Engine was started from (usually the Engine's own folder) and download Windows debugging files into it. The Engine now skips a GPU backend whose pack is not installed and starts on the CPU without that step. Starting with a GPU pack installed is unchanged.
