---
title: Supported GPUs
description: Which GPUs the Engine computes on, through which route (CUDA, OpenCL, oneAPI), which are verified, and which computers train on the CPU only.
type: reference
area: install
audience: user
status: stable
since: 1.0.7
owner: install
last_reviewed: 2026-12-26
related:
  - gpu-packs.md
  - ../concepts/compute-back-ends.md
  - ../concepts/gpu-providers.md
  - ../reference/compute-paths-by-device.md
  - ../known-issues.md
redirect_from: []
---

Every computer can train on the CPU. A GPU is used through one of three
**routes**, each installed as a GPU pack on Windows: CUDA, OpenCL or oneAPI.
This page says which GPUs each route serves and how far each combination is
tested. To install a pack, see [Add a GPU pack and verify it](gpu-packs.md).

## By GPU

| GPU | Routes | Recommended | Status |
| --- | --- | --- | --- |
| NVIDIA, compute capability 7.5 and newer (GeForce GTX 16 and RTX 20 series and newer) | CUDA, OpenCL | CUDA | Supported |
| NVIDIA, compute capability below 7.5 (for example GeForce GTX 10 and 900 series) | CUDA, OpenCL | The faster verified route | Verified (GTX 1050 Ti), deprecated by CUDA |
| Intel Iris Xe | OpenCL, oneAPI | OpenCL | Verified (OpenCL); oneAPI passes Verify but can train wrongly |
| Intel UHD 630 and older Intel graphics | OpenCL | OpenCL | Verified (OpenCL only) |
| AMD | OpenCL | OpenCL | Untested |
| Apple Silicon and Intel Macs | None | CPU | CPU only |
| Any GPU on Linux | None yet | CPU | CPU only |

- **Verified:** the routes pass the Engine's checks on that hardware before
  a pack is published: an NVIDIA GeForce GTX 1050 Ti (CUDA and OpenCL), an
  Intel Iris Xe (OpenCL and oneAPI) and an Intel UHD 630 (OpenCL).
- **Supported:** the route is built and tested for this kind of GPU and
  problems on it are fixed, but no such GPU is in the verification set yet.
- **Untested:** the route may work; verify it on your machine and compare a
  short run with the CPU route before you rely on it.

Whatever the table says, training uses only routes that passed
**Verify all** in **File > Preferences... > Devices** on your own computer.
The **Recommended** route there is the fastest verified one. oneAPI is never
recommended, because [longer training runs on it can give wrong
results](../known-issues.md).

## NVIDIA

- **The CUDA pack** brings ArrayFire's CUDA runtime and CyxWiz's NVIDIA
  provider, which computes Conv2D, PPO's networks and other parts on
  CyxWiz's own kernels. See [What runs where on a GPU](../concepts/gpu-providers.md).
- **Compute capability below 7.5.** The CUDA runtime in the pack marks
  these GPUs as deprecated and warns when it compiles kernels for them.
  They still compute. Verify both CUDA and OpenCL and use the route
  **Preferences > Devices** recommends. On such a GPU the recommendation
  says that CUDA marks it as deprecated, with its compute capability, and
  that OpenCL is the other route, already before Verify (the Engine reads
  the compute capability when it lists the devices; after Verify, the
  figure the NVIDIA provider check read is used). The recommended route
  itself stays the verified one. NVIDIA
  lists each GPU's compute capability on its
  [CUDA GPUs page](https://developer.nvidia.com/cuda-gpus).
- **OpenCL on NVIDIA** runs every layer through ArrayFire. One known issue
  affects it: a graph with a **BatchNorm** can stop after some epochs; see
  the [known issues](../known-issues.md).
- **One GPU job at a time.** A training run holds its GPU for its whole
  life, so two runs never share one card. Many small launches from several
  programs at once are what strain a graphics driver.

## Intel

- **OpenCL** is the recommended route on Intel GPUs. The OpenCL pack is
  small (about 7 MB) and uses the driver's own OpenCL.
- **oneAPI** passes Verify on Iris Xe, but longer training runs on it can
  give wrong results or stop: train on OpenCL. See the
  [known issues](../known-issues.md). It fails while the device activates on
  UHD 630 and other older Intel graphics.
- **No float64.** Iris Xe and other Intel integrated GPUs compute in
  float32 only. Neural networks train in float32 everywhere; analysis that
  uses float64 on other devices runs in float32 there. See
  [Compute back ends](../concepts/compute-back-ends.md).
- ArrayFire's oneAPI runtime also has wrong-result bugs on Iris Xe that the
  Engine works around; the known issues list them.

## AMD

AMD GPUs are reached through the OpenCL pack and the AMD driver's OpenCL.
No AMD GPU is in the verification set, so verify the route and compare a
short run with the CPU route before you rely on it.

## macOS and Linux

- **macOS** installs train on the CPU, on Intel and Apple Silicon Macs.
  ArrayFire, which the Engine computes with, has no Metal back end, and
  Apple has deprecated OpenCL on macOS.
- **Linux** installs train on the CPU. No GPU pack is published for Linux
  yet; see [Install on Linux](linux.md).

## Related

- [Add a GPU pack and verify it](gpu-packs.md)
- [Compute back ends](../concepts/compute-back-ends.md)
- [What runs where on a GPU](../concepts/gpu-providers.md)
- [What runs on my hardware](../reference/compute-paths-by-device.md)
- [GPU and driver problems](../troubleshooting/gpu-and-drivers.md)
