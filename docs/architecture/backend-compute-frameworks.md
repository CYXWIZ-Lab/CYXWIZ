# Backend compute frameworks: what executes tensors in CyxWiz

Status: decision record, ruled 2026-09-24. Internal detail and evidence live
in the private engineering tickets tofix68 (native neural providers),
tofix114 (LibTorch question) and done28 (PyTorch reference policy).

## The decision

CyxWiz executes tensors through **ArrayFire** (CPU, CUDA, OpenCL, oneAPI backends)
plus **native neural providers** that register behind one interface
(`INeuralNetworkProvider`, `cyxwiz-backend/include/cyxwiz/neural_provider.h`)
and are selected per run by the device the run targets:

| Executor | Role | Selected when |
| --- | --- | --- |
| ArrayFire | every layer, loss, optimizer and normalisation on every device, the CPU included (the CPU route is ArrayFire's CPU backend; there is no native CPU path) | default for everything, and whatever no provider runs |
| `cyxwiz.nvidia-cublas-cell` | recurrent training (RNN/LSTM/GRU, stacked, bidirectional), Conv2D forward / backward, attention, and for RL the fused small networks (Dense + activations), PPO's sampling, loss and GAE and the joint Adam step, on CUDA | run targets a CUDA device and the `cyxwiz-nvidia-provider` module is installed |
| `cyxwiz.opencl-cell` | recurrent training, attention and Conv2D on OpenCL GPUs, and for RL the fused small networks, PPO's sampling, loss and GAE and the joint Adam step | run targets an OpenCL GPU and the `cyxwiz-opencl-provider` module is installed; recurrent hidden >= 16; Conv2D kernel side <= 16 and <= 4G multiply-adds a call, its backward only up to k*k*Cin*Cout 8,192 (`opencl_conv2d_limits.h`) |
| `cyxwiz.oneapi-sycl-attention` | attention on oneAPI | run targets a oneAPI device and `cyxwiz-oneapi-kernels` of this version is installed (on the library path, as a GPU pack's `runtime/` is, or beside `cyxwiz-backend`) |

**LibTorch is not a backend compute framework of the engine.** It is the
numerical oracle for parity tests: `test_computation_truth_transformer_primitives`
links it when `CYXWIZ_HAS_PYTORCH` is set. No engine compute target
(`cyxwiz-backend`, `cyxwiz-engine`, `pycyxwiz`) may link it.

One other linker exists and is out of this decision's scope: the server
node's model loader (`cyxwiz-server-node/src/model_loader.cpp`) can import
external TorchScript models for serving, the same way it imports ONNX and
GGUF models. That is model-format interoperability for models built
elsewhere, not execution of CyxWiz graphs, and it is off unless the build
finds LibTorch. It shares the `CYXWIZ_ENABLE_PYTORCH` option with the
oracle test; split the option when the server node loader is next touched
so a developer can enable the oracle without building the loader.

## The NVIDIA provider (`cyxwiz.nvidia-cublas-cell`)

CyxWiz's own provider for NVIDIA GPUs (tofix68), not cuDNN: our CUDA kernels,
compiled at run time with NVRTC (fused RNN / LSTM / GRU cells, im2col for 2D
convolution), with NVIDIA cuBLAS for the matrix multiplies.

- **Recurrent layers**: ArrayFire's JIT cannot run recurrent training at
  useful sizes on any backend (it flattens the expression tree into one
  kernel); the provider runs the cells.
- **Conv2D** (TOFIX140 A1b): ArrayFire 3.10's CUDA backend cannot compile its
  own convolution kernel (unwrap / moddims) for real image sizes
  (`NVRTC_ERROR_COMPILATION`); ArrayFire's OpenCL and CPU backends run Conv2D
  fine. The provider runs the convolution device-resident: on ArrayFire's CUDA
  stream, on ArrayFire's device buffers, with no host copies (the v2
  `device_resident` boundary; the recurrent ops still use the v1 boundary
  with explicit host copies). The Console says "Conv2D: convolution via
  cyxwiz.nvidia-cublas-cell".
- **Built** with `CYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER=ON` and the CUDA Toolkit
  (CUDA runtime, cuBLAS, NVRTC, driver API) as a module of its own,
  `cyxwiz-nvidia-provider` (`.dll` / `.so`), beside the backend in `bin`
  (TOFIX178 1.0(c), option 1, 2026-10-28). `cyxwiz-backend` links no CUDA
  library, so the base runs on every machine. The release workflow
  (`cpu-base-native.yml`) builds the module against pinned CUDA 12.6
  redistributable archives, and `package_release.py` ships it only in the
  CUDA GPU pack (`runtime/`, beside afcuda); a CUDA pack without it fails to
  package.
- **Loaded** by the provider registry when it starts: by name (the pack's
  `runtime/` is on the Engine's PATH), then from beside `cyxwiz-backend`. The
  module exports `cyxwiz_nvidia_provider_abi` (must equal
  `CYXWIZ_NEURAL_PROVIDER_MODULE_ABI`, `neural_provider.h`),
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
  not used (`provider_abi_mismatch`, a warning). A loaded one logs "NVIDIA
  neural provider module loaded: <path>".
- **Without it**, a CUDA run of a model with Conv2D does not start on CUDA:
  under the Compatibility policy it moves to ArrayFire CPU and says why;
  under Strict it refuses with the reason (TOFIX178 1.0(d)).
- `CYXWIZ_DISABLE_NEURAL_PROVIDERS=1` hides every provider for a process (the
  portable path everywhere), for diagnosis and tests.

## The OpenCL provider (`cyxwiz.opencl-cell`) and the oneAPI kernels

The OpenCL provider is a module of its own too, `cyxwiz-opencl-provider`
(`.dll` / `.so`), built with `CYXWIZ_ENABLE_OPENCL_DNN_PROVIDER=ON` and an
OpenCL SDK (headers and the `OpenCL` import library; the vcpkg port `opencl`
or a GPU toolkit's). `cyxwiz-backend` imports no OpenCL library: the module
imports the system's OpenCL ICD loader, which the GPU driver installs.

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
  (`FusedMlp::PlanChains`). The
  absence reasons are the NVIDIA module's: `provider_not_installed` ("OpenCL
  provider not installed. Install the OpenCL GPU pack.") when this build made
  the module and it is not there, `provider_not_built`,
  `provider_load_failed` when its file is there and does not load (no OpenCL
  ICD loader, `OpenCL.dll`, for example), `provider_abi_mismatch`, and
  `opencl_provider_unavailable` when it loaded and found no OpenCL GPU.
- **The oneAPI kernels** (`cyxwiz-oneapi-kernels`, built with the Intel DPC++
  compiler) are loaded by the oneAPI provider in the backend. It looks for
  them where the modules are looked for: on the library search path (the
  oneAPI GPU pack's `runtime/`), then beside `cyxwiz-backend`. Its attention
  floor is a rule of its own (`oneapi_attention_floor.h`): attention with
  fewer than 1,024 x 1,024 scores (`seq * kv_seq`) is declined with
  `oneapi_provider_below_retention_floor`, because the host-staged calls are
  slower than ArrayFire there. The value is the provider's, in the backend
  (`OneapiProviderAttentionFloorScores`; tests set it with
  `SetOneapiProviderAttentionFloorForTesting`), and its registry-of-record
  row's reference (`AttentionLong`, 1,024 tokens) is at the floor.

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
module file (`PROVIDER_MODULES`); a provider the registry names that is not in
it fails packaging. The CPU base never carries a provider module or the oneAPI
kernels; the full package puts them beside ArrayFire's libraries, as the
packs do. The release workflow that makes the packs (`cpu-base-native.yml`)
builds the NVIDIA module; it does not build the OpenCL module or the oneAPI
kernels (both experimental), so its OpenCL and oneAPI packs go without them.

## Building with the providers, and saying which path ran

Every provider option is OFF by default, so a plain configure builds none of
them: a CUDA run of that build computes on ArrayFire alone. Two things keep
that from going unnoticed.

**The provider table.** Every configure prints which providers the build
makes and why one is missing:

```text
-- Neural providers (optional accelerators; ArrayFire runs whatever they do not):
--   OpenCL (cyxwiz.opencl-cell): built (OpenCL 3.0, module cyxwiz-opencl-provider)
--   oneAPI (cyxwiz.oneapi-sycl-attention): not built (no DPC++ compiler root is set; set -DCYXWIZ_ONEAPI_COMPILER_ROOT=<the folder that holds bin/icx and the environment script, for example <oneAPI>/compiler/latest>, or set CMPLR_ROOT (or ONEAPI_ROOT) in the environment, as oneAPI's setvars script does)
--   NVIDIA (cyxwiz.nvidia-cublas-cell): built (CUDA Toolkit 12.6.20, module cyxwiz-nvidia-provider)
```

**The `gpu-dev` preset** (`linux-gpu-dev` on Linux) asks for all three
(`CYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER`, `CYXWIZ_ENABLE_OPENCL_DNN_PROVIDER`,
`CYXWIZ_ENABLE_ONEAPI_DNN_PROVIDER`). A provider whose toolkit is missing
warns and is left out; the configure does not fail, and the table says which.
The build goes to `build-gpu-dev`.
Use it for GPU tests, gates and benchmarks, so they measure what the GPU
packs ship:

```bash
cmake --preset gpu-dev
cmake --build --preset gpu-dev --parallel 4
```

The oneAPI provider needs the DPC++ compiler. Give the configure its root
with `-DCYXWIZ_ONEAPI_COMPILER_ROOT=<folder>` (the folder that holds `bin/icx`
and the environment script). When that variable is empty, the configure reads
`CMPLR_ROOT`, then `ONEAPI_ROOT` (with `/compiler/latest`), from the
environment at every configure, so a build folder first configured without
them picks the compiler up once they are set (oneAPI's `setvars` script sets
both). When no compiler is found, the warning and the table row say how to
set the root.

**The registry of record.** `cyxwiz/gpu_execution_modes.h` declares, for each
operation family on each device family, the expected path (a provider id, or
ArrayFire as an explicit decision), the reference request the path is
promised for, a status (`shipped`: in released packages, and a pack of that
device family fails to package without its provider; `experimental`: in
developer builds and packs made from them, never required; `planned`:
decided, and ArrayFire today) and its
evidence (the parity test and the benchmark record). The rule: no provider
operation without an entry, a parity test and a benchmark. Tests in
`cyxwiz-tests` (`[gpu_execution]`) keep it true: every `NeuralOp` belongs to
a family with an entry, and for every shipped entry the registered provider
answers `supported` to the reference request. A new provider operation
raises `kNeuralOpCount` (beside the `NeuralOp` enum); a `static_assert` then
stops the build until `NeuralOpFamily` gives it a family, and an operation
with no family is never classed as another's. The entry names one provider:
another provider that serves the same device family is not the expected
path.
[What runs on my hardware](../usage/compute_paths_by_device.md) is generated
from the table by `scripts/docs/generate_compute_paths.py`, and
`scripts/docs/check_docs.py` fails when the two differ.

**The placement record.** Every run builds a placement plan
(`ExecutionPlacementPlan`; a reinforcement learning run builds one too), and
each entry carries its operation family, the expected path for the device the
run was asked for, the path it is placed on, the reason when they differ
(`BackendFallbackReason`) and the device's physical and runtime-local
identity. At the end of the run the plan is joined with the run's dispatch
counts (`NeuralDispatchTally`) into the compute path record
(`compute_path_record.h`): expected, planned and ran, per family.

**The policy** is one setting with three levels (`execution_policy.h`):
Compatibility, Strict and Strict + path. Strict + path adds one Strict
placement blocker to the run's preflight: an entry whose expected path is a
shipped provider and that is placed on something else. A provider that
declines a request mid-run does not stop the run; the decline is counted and
the record is judged at the end.

**At run time** an absent provider has a reason from the one taxonomy
(`cyxwiz/backend_fallback_reason.h`): `provider_not_built`,
`provider_not_installed`, `provider_load_failed` (the module file is there
and the system could not load it), `provider_abi_mismatch`,
`provider_disabled`, `provider_failed_verification` (the provider failed its
check on that device) or `provider_not_offered` (no provider implements the
operation for that device family: the designed ArrayFire path).
`WhyNoNeuralProviderServes(target, op)` (`neural_provider.h`) decides it for
a device (`NeuralDeviceTarget`: the device family and ArrayFire's device
id). "Built" is judged by the compile define only when no module is found: a
module that is found is used whatever the build flag says.
`DispatchNeuralProviderOp` reports an operation no provider serves as
`NotServed`, once per operation and observer scope (a run), not per call,
and builds nothing when no one observes.

**A failed check is per device.** `NeuralProviderRegistry::
MarkFailedVerification(provider_id, target, detail)` records that a provider
failed its check on one device; `ListServing` and `FindSupporting` then leave
it out for that device only, so placement, Strict + path, the dispatch, the
RL plans and the run record follow with no change of their own, and
`WhyNoNeuralProviderServes` answers `provider_failed_verification` there.
Another device of the same family keeps the provider.
`ClearFailedVerification` takes the mark off; `FailedVerification` reads it.
The identity a check is recorded against is the provider module's
(`provider_modules::DescribeNeuralProviderModule`, internal to the backend):
the provider id, the module file and where it was loaded from, its ABI
number, the provider's `Version()` and the file's SHA-256, computed once per
process (the backend's file hash, which needs OpenSSL in the build; without
it the hash is empty and says why). For the oneAPI provider it is its kernel
library's.

**The check is part of Verify.** `QualifyDeclaredComputePath(entry, target)`
(`neural_provider_dispatch.h`) checks one Shipped or Experimental provider
entry on the device the thread's ArrayFire is on: the provider must serve
the device and take every reference request (`ReferenceProviderRequests`);
the device probe must be exact; otherwise a small sample runs through the
run's own entry point (the layer, `FusedMlp`, `AdamOptimizer::StepTogether`,
the PPO kernels) under the `Fail` provider policy, the dispatch tally must
show the entry's provider ran each op, and the result must match the same
code on ArrayFire's CPU backend within `kComputePathCheckTolerance` (1e-4 of
the reference's largest value). The answer is `Verified`, `Failed` (reason
`provider_failed_verification`, with the step: contract, sample, path or
parity), `Absent` (the absence's own reason) or `NotChecked` (another
device, another provider found first, no CPU reference). It never throws,
puts the thread back on its device and changes no registry state. The route
probe (`cyxwiz-route-probe`) runs it for each entry of the route's device
family after the whole operation manifest passed, in the same process:
`provider_plan_json=`, then per entry a `provider_event ... check=begin`
line and a `provider_result_json=` line. The route qualification service
reads them into `RouteQualificationRecord::compute_paths`, an optional key
of the evidence file (schema 1): a check the process ended in becomes
`crashed`, `timed_out` or `failed`, the ones after it `not_checked`, and the
route stays certified, so a pack install is neither refused nor rolled back
for a provider.

**The evidence becomes the veto.** `ApplyComputePathEvidence(snapshot,
devices)` (`core/compute_path_evidence.h`, training core; the installer never
compiles it) applies the evidence of each GPU route that is current for this
machine, by the snapshot's own rule (`EvaluateRouteQualification` against
the discovered route: the physical device, the runtime pack, the driver, the
operation contract). An entry judges only the provider module loaded now
(file, `Version()`, ABI and SHA-256 equal to
`DescribeNeuralProviderModule`'s; an unknown hash judges nothing).
`failed`, `timed_out` and `crashed` mark the provider failed on that device
(`MarkFailedVerification`), with a detail that names the checks and says the
provider is left out there for every operation; `verified` takes a mark off
(`ClearFailedVerification`) unless another entry of the same provider and
device failed. Evidence for another module, a route that is not current,
`absent` and `not_checked` change nothing, and a provider with no evidence is
used (the run's record judges it). It returns a summary (each entry's use:
vetoed, verified, other module, stale route, not judged) whose
`OutcomeLine()` the caller logs at Info. The Engine applies it after the
evidence is installed at start, and after each Verify that publishes, on the
first frame no run holds a device (a mark takes effect at once for every
reader of the registry). The loaded-module lookup is a parameter, so the
tests judge stub providers against a stand-in module.

**The target is the run's bound device.** Wherever the Engine binds a run's
device (`ScopedExecutionDeviceContext`: training, Run Test, RL training; the
policy's device for playback and the stress test), it also binds the
provider target (`ScopedNeuralRunTarget`). `CaptureCurrentNeuralDeviceTarget`
returns that device inside a run, and the dispatch serves a request only
when both the request and the thread's ArrayFire device are on it; otherwise
it reports `NotServed` with `target_mismatch` (a trace warning) and ArrayFire
runs the operation where its data is. Compile's placement report asks about
the route chosen in Preferences > Devices (`RequestedRouteNeuralTarget`).

**In tests**, the device is not the compute path: a comparison of results
passes on either. `CYXWIZ_EXPECT_PATH=registry` requires the registry of
record's path on the device the test runs on, as a Strict + path run does:
the provider tests fail instead of skipping when a shipped entry's provider
is absent, `test_ppo_trainer` builds the run's placement plan and asserts its
record, and the gate tool (which runs under Strict + path) fails when its
record shows a part off its expected path or a declined provider call. On a
device where the registry expects ArrayFire it requires nothing, so one
setting serves every machine of a lab run. A build with the NVIDIA provider
(the `gpu-dev` build) registers ctest `RegistryShippedEntriesServed` (label
`compute_path`), which runs the registry check with the switch set: there a
shipped entry whose provider is absent on a device family the machine has
fails the build's tests instead of being skipped.
`CYXWIZ_EXPECT_PATH=nvidia|opencl|oneapi|<provider id>`
names the provider every reinforcement-learning operation must have run on.
With it set, `test_ppo_trainer`, `test_fused_ppo` and
`cyxwiz-rl-stability-gate` fail, naming the operation and the reason,
instead of skipping or passing on another path. It is read beside
`CYXWIZ_TEST_ARRAYFIRE_BACKEND`, which picks the device
(`cyxwiz-engine/tests/computation_truth/`). Unset, the tests behave as
before.

## Why not LibTorch as an additional backend

- **The gaps a provider exists for are closed without it.** Recurrent
  training, which ArrayFire's JIT could not run, is served by the two native
  tenants with CPU parity, leak gates and an end-to-end training gate. The
  ArrayFire CUDA transformer block runs fully on the GPU at scale
  (S512/D256: 16-20x over ArrayFire CPU, zero fallbacks), so a transformer
  provider would be a speed option over a working path.
- **The v1 provider boundary neutralizes LibTorch's strengths.** Providers
  execute single ops with explicit host copies; CyxWiz keeps autograd,
  optimizer and checkpoint ownership. At that boundary LibTorch cannot bring
  fused autograd, subgraph execution or mixed precision, and pays the same
  copies our own tenants pay.
- **Cost is concrete.** LibTorch 2.7.0 is 1.1 GB (CPU) or 4.7 GB across 36
  DLLs (CUDA 12.6), pins a CUDA+MSVC toolchain per PyTorch release, bundles
  cuBLAS/cuDNN DLLs with the same names ArrayFire's CUDA backend loads
  (first-loaded wins; a mismatch is a crash or a silent numerical change),
  and needs an installer, ABI and redistribution review of its own.
- **The modern transformer variants do not need it.** RMSNorm, RoPE/ALiBi,
  GLU-family FFNs, norm position and bias policy are small primitives that
  are implemented natively and validated against PyTorch fixtures, which is
  what the done28 reference policy already prescribes.
- **Policy.** done28: PyTorch is the numerical reference, kept outside the
  runtime boundary, never a required engine dependency.

## What would change the decision

Any one of these reopens tofix114 phase 2:

1. A measured ArrayFire failure or regression at a shape the product
   needs, for a variant the native path cannot fix within its budget,
   recorded as placement evidence first.
2. A decision to move to subgraph-level provider binding (the v2
   boundary), which is where LibTorch's fusion and autograd would pay.
3. A device platform neither ArrayFire nor the two native tenants can
   serve.

If reopened, the shape is fixed: LibTorch enters as a **third tenant**
behind the existing provider interface, serving the transformer-block
family only (forward and backward, LibTorch autograd inside the op,
gradients returned as CyxWiz tensors), registered for CPU and CUDA
targets, shipped as an **optional pack** that the core installer never
requires. Selection would be capability-gap by default (ArrayFire first;
the tenant is queried only for a contract the native path declares
unsupported) with an explicit per-run override, and the placement audit
would show requested versus effective provider so the switch is never
silent. Duplicate palette nodes per backend are not permitted.

## How to keep the oracle live

The oracle compares against LibTorch only when the build finds it; otherwise
the truth test uses baked fixtures. For a developer build:

```
cmake -S . -B build-oracle -DCYXWIZ_ENABLE_PYTORCH=ON -DTORCH_DIR=<libtorch>/libtorch
```

and put `<libtorch>/libtorch/lib` on PATH when running
`test_computation_truth_transformer_primitives`. Use a dedicated build
directory; the reconfigure rebuilds broadly.
