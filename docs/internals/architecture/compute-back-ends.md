---
title: Compute back ends and neural providers
description: What executes tensors in CyxWiz, how the native neural providers plug in, and why LibTorch is a test oracle and not a back end.
type: explanation
area: internals
audience: contributor
status: stable
since: 1.0.7
owner: internals
last_reviewed: 2026-12-10
related:
  - overview.md
  - compute-path-standard.md
  - ../parity-oracle.md
  - ../../concepts/compute-back-ends.md
redirect_from:
  - ../../architecture/backend-compute-frameworks.md
---

CyxWiz executes tensors through **ArrayFire** plus a small set of **native
neural providers** that register behind one interface. This page is the
contributor view: which executor runs what, how a provider is built and
loaded, and the decision record behind it. For the user view (what runs where
on a GPU, how to read the placement), see
[Compute back ends](../../concepts/compute-back-ends.md).

## Who executes what

ArrayFire is the general executor on every route: CPU (`AF_BACKEND_CPU`),
CUDA, OpenCL and oneAPI. CPU compute in the Engine means ArrayFire CPU; a
hand-written C++ loop is a recorded compatibility or debug path, not the
normal runtime.

The providers implement `INeuralNetworkProvider`
(`cyxwiz-backend/include/cyxwiz/neural_provider.h`) and are chosen per run
by the device the run targets:

| Provider id | Serves | Selected when | Build option |
| --- | --- | --- | --- |
| ArrayFire (no provider) | Every layer, loss, optimizer and normalisation on every device, the CPU included (the CPU route is ArrayFire's CPU back end; there is no native CPU path) | Default for everything, and whatever no provider runs | always |
| `cyxwiz.nvidia-cublas-cell` | Recurrent training (RNN, LSTM, GRU, stacked, bidirectional), Conv2D forward and backward, attention, the joint Adam step (plain Adam of graph training and of RL, up to 32 tensors), and for RL the fused small networks (Dense + activations) and PPO's sampling, loss and GAE, on CUDA | The run targets a CUDA device and the `cyxwiz-nvidia-provider` module is installed | `CYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER` (OFF) |
| `cyxwiz.opencl-cell` | Recurrent training, attention, Conv2D and the joint Adam step (plain Adam of graph training and of RL) on OpenCL GPUs, and for RL the fused small networks and PPO's sampling, loss and GAE | The run targets an OpenCL GPU and the `cyxwiz-opencl-provider` module is installed; recurrent hidden size 16 or more; Conv2D kernel side 16 or less and at most 4,000,000,000 multiply-adds a launch, its backward only up to k x k x Cin x Cout 8,192 (`opencl_conv2d_limits.h`) | `CYXWIZ_ENABLE_OPENCL_DNN_PROVIDER` (OFF); `CYXWIZ_ENABLE_OPENCL_CLBLAST` adds CLBlast GEMMs |
| `cyxwiz.oneapi-sycl-attention` | Fused attention on ArrayFire's oneAPI back end | The run targets a oneAPI device and `cyxwiz-oneapi-kernels` of this version is installed (on the library path, as a GPU pack's `runtime/` is, or beside `cyxwiz-backend`) | `CYXWIZ_ENABLE_ONEAPI_DNN_PROVIDER` (OFF) |

Below a hidden size of 16 the OpenCL provider declines recurrent layers,
because it is slower than the portable path there, and the layer keeps the
ArrayFire route.

`CYXWIZ_DISABLE_NEURAL_PROVIDERS=1` hides every provider for one process (the
portable path everywhere), for diagnosis and tests.

```mermaid
flowchart LR
  L[Layer forward or backward] --> D{Provider registered<br/>for this device and op?}
  D -- yes --> P[Native provider<br/>cuBLAS cells, OpenCL cells,<br/>SYCL attention]
  D -- no --> A[ArrayFire on the run's back end]
  A --> C{Back end can run it?}
  C -- yes --> R[Result on the device]
  C -- no, Compatibility policy --> F[ArrayFire CPU, with the reason recorded]
  C -- no, Strict policy --> X[Run refused with the reason]
```

The execution policy (`core/execution_policy.h`) is one setting with three
levels: **Compatibility**, **Strict** and **Strict + path**. Under
Compatibility a run that cannot stay on its device moves to ArrayFire CPU and
says why; under Strict it refuses. Strict + path also refuses a run whose
part should run on a shipped provider and is placed elsewhere (see
[The compute path standard](compute-path-standard.md)). The oracle tests run
Strict, so a test can never pass by silently changing device.

## The NVIDIA provider

CyxWiz's own CUDA kernels, not cuDNN: fused RNN, LSTM and GRU cells and
im2col for 2D convolution, compiled at run time with NVRTC, with cuBLAS for
the matrix multiplies.

- **Why it exists.** ArrayFire's JIT flattens an expression tree into one
  kernel and cannot run recurrent training at useful sizes on any back end.
  ArrayFire 3.10's CUDA back end also fails to compile its own convolution
  kernel at real image sizes (`NVRTC_ERROR_COMPILATION`); its OpenCL and CPU
  back ends run Conv2D fine.
- **Device-resident Conv2D.** The provider runs convolution on ArrayFire's
  CUDA stream and device buffers with no host copies. The recurrent ops still
  stage data through the host. The log says `Conv2D: convolution via
  cyxwiz.nvidia-cublas-cell (...)`.
- **A module of its own.** `cyxwiz-nvidia-provider` (`.dll` / `.so`) is built
  beside `cyxwiz-backend` in `bin`. `cyxwiz-backend` links no CUDA library,
  so the base build runs on every machine. The release packaging ships the
  module only in the CUDA GPU pack (in `runtime/`, beside ArrayFire's CUDA
  library).
- **Loading.** The provider registry loads it at start, by name (the pack's
  `runtime/` is on the Engine's library path), then from beside
  `cyxwiz-backend`. The module exports `cyxwiz_nvidia_provider_abi` (must
  equal `CYXWIZ_NEURAL_PROVIDER_MODULE_ABI`, currently 5),
  `cyxwiz_nvidia_provider_register` and
  `cyxwiz_nvidia_provider_device_memory`. A missing module counts as not
  found: one Info log line per process in a build with the CUDA route, with
  the reason (`provider_not_installed` when this build made the module,
  `provider_not_built` otherwise) and what to do. A module file that is there
  and does not load (a library it needs is missing, such as the NVIDIA
  driver's `nvcuda.dll`, or the file is damaged) is `provider_load_failed`, a
  warning whose words name the file and the system's error, and say to check
  the driver or reinstall the pack rather than to install it. The loader
  shows no system dialog for such a file. A module with another ABI number is
  not used (`provider_abi_mismatch`, a warning). A loaded one logs
  `NVIDIA neural provider module loaded: <path>`.
- **Without it**, a CUDA run of a model with Conv2D does not stay on CUDA:
  Compatibility moves it to ArrayFire CPU and says why, Strict refuses.

## The OpenCL and oneAPI providers

The OpenCL provider is a module of its own too, `cyxwiz-opencl-provider`
(`.dll` / `.so`), built with `CYXWIZ_ENABLE_OPENCL_DNN_PROVIDER=ON` and an
OpenCL SDK (headers and the `OpenCL` import library; the vcpkg port `opencl`
or a GPU toolkit's). `cyxwiz-backend` imports no OpenCL library: the module
imports the system's OpenCL ICD loader, which the GPU driver installs.
Building `cyxwiz-engine` also builds the OpenCL and NVIDIA modules this
configuration has: nothing links them, so an older one would stay in use.

- **One loader for both modules.** The registry loads each module once per
  process, at its first use, from a two-row table
  (`neural_provider_registry.cpp`, `neural_provider_modules.h`): by name,
  then from beside the backend. The OpenCL module exports
  `cyxwiz_opencl_provider_abi` (the same `CYXWIZ_NEURAL_PROVIDER_MODULE_ABI`),
  `cyxwiz_opencl_provider_register`, and optional entry points for its own
  GPU index of ArrayFire's device (the runtime-local device in the placement
  record), its retention floor (`OpenclProviderRetentionFloorHidden`
  reads it through the module; 16 while the module is not loaded) and its
  small-network ceiling (`opencl_mlp_ceiling.h`: a small-network call above
  5,000,000 rows x weights is declined with
  `opencl_provider_above_retention_ceiling`; `OpenclProviderMlpCeilingWork`
  reads it, 5,000,000 while the module is not loaded, and tests set it with
  `SetOpenclProviderMlpCeilingForTesting`, 0 for none). The learners plan
  their networks against it once per run (`FusedMlp::PlanFor` with the calls
  in `rl/learner_networks.h`), and Compile's forecast asks the same
  (`FusedMlp::PlanChains`). The absence reasons are the NVIDIA module's: `provider_not_installed` ("OpenCL
  provider not installed. Install the OpenCL GPU pack.") when this build made
  the module and it is not there, `provider_not_built`,
  `provider_load_failed` when its file is there and does not load (no OpenCL
  ICD loader, `OpenCL.dll`, for example), `provider_abi_mismatch`, and
  `opencl_provider_unavailable` when it loaded and found no OpenCL GPU.
- **The oneAPI kernels** (`cyxwiz-oneapi-kernels`) are loaded by the oneAPI
  provider in the backend. It looks for them where the modules are looked
  for: on the library search path (the oneAPI GPU pack's `runtime/`), then
  beside `cyxwiz-backend`. Its attention floor is a rule of its own
  (`oneapi_attention_floor.h`): attention with fewer than 1,024 x 1,024
  scores (`seq * kv_seq`) is declined with
  `oneapi_provider_below_retention_floor`, because the host-staged calls are
  slower than ArrayFire there. The value is the provider's, in the backend
  (`OneapiProviderAttentionFloorScores`; tests set it with
  `SetOneapiProviderAttentionFloorForTesting`), and its registry-of-record
  row's reference (`AttentionLong`, 1,024 tokens) is at the floor.

- `cyxwiz.opencl-cell` uses hand-written tiled OpenCL GEMM kernels and the
  same fused cell kernels ported to OpenCL C. Its only requirement is an
  OpenCL ICD. It picks the device by the run's device index over all OpenCL
  GPU devices in platform order, the order ArrayFire uses on a single-vendor
  machine.
- `cyxwiz.oneapi-sycl-attention` keeps its kernels in a separate library,
  `cyxwiz-oneapi-kernels`, built with the Intel DPC++ compiler
  (`cyxwiz-backend/oneapi/`, compiler root in `CYXWIZ_ONEAPI_COMPILER_ROOT`).
  The provider loads it through a C ABI only while ArrayFire's oneAPI back
  end is loaded, so it binds the same SYCL runtime and the backend still
  builds with the host compiler. ArrayFire 3.10 exposes no SYCL queue to
  share, so data is staged through the host while the kernels run on the
  device.

## Which pack carries which module

`redist/scripts/package_release.py` reads the registry of record
(`kDeclaredComputePaths`, through `scripts/docs/generate_compute_paths.py`)
for the GPU pack it builds: every provider of a row of the pack's device
family that runs on a provider goes into the pack's `runtime/` when the build
made its module. A provider of a **shipped** row that the build did not make
fails the pack (today the NVIDIA module in the CUDA pack); one of an
**experimental** row is printed in the pack summary (`[PROVIDER] opencl pack:
cyxwiz.opencl-cell (experimental) not carried: ...`) and the pack goes
without it. The only hand-kept piece is the map from a provider id to its
module file (`PROVIDER_MODULES`); a provider the registry names that is not
in it fails packaging. The CPU base never carries a provider module or the
oneAPI kernels; the full package puts them beside ArrayFire's libraries, as
the packs do. The release workflow that makes the packs
(`cpu-base-native.yml`) builds the NVIDIA module; it does not build the
OpenCL module or the oneAPI kernels (both experimental), so its OpenCL and
oneAPI packs go without them.

How a build says which providers it made, the registry of record, the
placement record, the provider checks of Verify and the test switches are in
[The compute path standard](compute-path-standard.md).

## No windows from ArrayFire

With a graphics card, ArrayFire opens a hidden window for its own drawing
functions. CyxWiz uses none of them, so `cyxwiz-backend` sets
`AF_DISABLE_GRAPHICS` to 1 when it is loaded, unless the variable is set. The
window belongs to a thread that computes and does not answer Windows, which
then ends the program at a shutdown before it has saved.

## Memory kept for reuse

ArrayFire keeps the buffers of arrays that are gone and gives them to later
arrays of the same size. It bounds how many buffers it holds, in use or not,
and past that count it frees every unused one at each allocation. It does not
bound their bytes.

- **The count.** `cyxwiz-backend` sets `AF_MAX_BUFFERS` to 20000 when it is
  loaded, unless the variable is set. ArrayFire's own 1000 is less than a model
  of 200 parameter arrays holds with Adam.
- **The bytes.** `BoundKeptDeviceMemory()` (`cyxwiz/device_memory.h`) frees the
  unused buffers when all that is held passes 60 % of the device's memory and
  the unused part 10 %. Where the device's memory is not known, it frees them
  when they pass 1 GB and what is in use. `SequentialModel` and the graph model
  call it after each layer, forward and backward. Without it, arrays of ever new
  sizes outgrow a graphics card, and on Windows the driver then moves them to the
  computer's memory and back.

A loop of your own that makes arrays of ever new sizes outside a model needs the
same call.

## Decision: LibTorch is not an Engine back end

LibTorch is the numerical oracle of the parity tests, nothing more. No Engine
compute target (`cyxwiz-backend`, `cyxwiz-engine`, `pycyxwiz`) may link it.
The tests that link it are guarded by `CYXWIZ_HAS_PYTORCH`.

One other linker exists and is outside this decision: the server node's model
loader (`cyxwiz-server-node/src/model_loader.cpp`) can import external
TorchScript models for serving, as it imports ONNX and GGUF models. That is
format interoperability for models built elsewhere, off unless the build
finds LibTorch. It shares the `CYXWIZ_ENABLE_PYTORCH` option with the oracle.

Why not add LibTorch as another back end:

- **The gaps a provider exists for are closed without it.** Recurrent
  training is served by the native providers with CPU parity, leak checks
  and an end-to-end training gate. The ArrayFire CUDA transformer block runs
  fully on the GPU at scale (sequence 512, width 256: 16 to 20 times faster
  than ArrayFire CPU, with no fallbacks).
- **The provider boundary neutralises LibTorch's strengths.** Providers run
  single ops; CyxWiz keeps autograd, the optimizer and checkpoints. At that
  boundary LibTorch brings no fused autograd, subgraph execution or mixed
  precision.
- **The cost is concrete.** LibTorch 2.7.0 is 1.1 GB (CPU) or 4.7 GB in 36
  libraries (CUDA 12.6), pins a CUDA and compiler toolchain per release, and
  bundles cuBLAS and cuDNN libraries with the same names ArrayFire's CUDA
  back end loads (the first loaded wins; a mismatch is a crash or a silent
  numerical change).
- **Modern transformer variants do not need it.** RMSNorm, RoPE and ALiBi,
  GLU-family feed-forward layers, norm position and bias policy are small
  primitives implemented natively and checked against PyTorch fixtures.
- **Policy.** PyTorch is the numerical reference, kept outside the runtime,
  never a required Engine dependency.

### What would reopen it

Any one of these:

1. A measured ArrayFire failure at a shape the product needs, for a variant
   the native path cannot fix, recorded as placement evidence first.
2. A move to subgraph-level provider binding, where LibTorch's fusion and
   autograd would pay.
3. A device platform neither ArrayFire nor the native providers can serve.

If reopened, the shape is fixed: LibTorch enters as another provider behind
the same interface, for the transformer-block family only, shipped as an
optional pack the core installer never requires. ArrayFire stays first; the
provider is asked only for a contract the native path declares unsupported,
with an explicit per-run override, and the placement record shows requested
and effective provider so a switch is never silent. No duplicate palette
nodes per back end.

## Keep the oracle live

The oracle compares against LibTorch only when the build finds it; otherwise
the tests use the committed fixtures. For a developer build, use a dedicated
build directory (the reconfigure rebuilds broadly):

```bash
cmake -S . -B build-oracle -DCYXWIZ_ENABLE_PYTORCH=ON -DTORCH_DIR=<libtorch>/libtorch
```

Put `<libtorch>/libtorch/lib` on the library path when you run
`test_computation_truth_transformer_primitives`. See
[The parity oracle](../parity-oracle.md) for the whole harness.

## Related

- [Architecture overview](overview.md)
- [The compute path standard](compute-path-standard.md)

- [The parity oracle](../parity-oracle.md)
- [Compute back ends (user view)](../../concepts/compute-back-ends.md)
