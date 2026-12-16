---
title: The compute path standard
description: How a build says which neural providers it made, the registry of record, the placement and compute path records, the provider checks of Verify, and the test switches.
type: explanation
area: internals
audience: contributor
status: experimental
since: 1.0.8
owner: internals
last_reviewed: 2026-12-15
related:
  - compute-back-ends.md
  - ../parity-oracle.md
  - ../../concepts/expected-compute-path.md
  - ../../concepts/provider-checks.md
  - ../../reference/compute-paths-by-device.md
---

A run on a GPU can compute a part on a CyxWiz provider or on ArrayFire, and
both give correct results. This page is the contributor view of how the
Engine says which path a part took, which path it should have taken, and
how that is kept true. For the user view, see
[The expected compute path and Strict + path](../../concepts/expected-compute-path.md)
and [Verify checks the GPU providers](../../concepts/provider-checks.md).

## Building with the providers

Every provider option is ON by default on every platform
(`CYXWIZ_ENABLE_NVIDIA_DNN_PROVIDER`, `CYXWIZ_ENABLE_OPENCL_DNN_PROVIDER`,
`CYXWIZ_ENABLE_ONEAPI_DNN_PROVIDER`): a configure builds every provider whose
toolkit it finds, and a provider whose toolkit is missing warns and is left
out; the configure does not fail. So every build, CI's included, compiles
whatever it can, and a build error in a provider that only shows on one
platform shows there at once. The NVIDIA option exists only when
`CYXWIZ_ENABLE_CUDA` is ON. Two things say what a build made.

**The provider table.** Every configure prints which providers the build
makes and why one is missing:

```text
-- Neural providers (optional accelerators; ArrayFire runs whatever they do not):
--   OpenCL (cyxwiz.opencl-cell): built (OpenCL 3.0, module cyxwiz-opencl-provider)
--   oneAPI (cyxwiz.oneapi-sycl-attention): not built (no DPC++ compiler root is set; set -DCYXWIZ_ONEAPI_COMPILER_ROOT=<the folder that holds bin/icx and the environment script, for example <oneAPI>/compiler/latest>, or set CMPLR_ROOT (or ONEAPI_ROOT) in the environment, as oneAPI's setvars script does)
--   NVIDIA (cyxwiz.nvidia-cublas-cell): built (CUDA Toolkit 12.6.20, module cyxwiz-nvidia-provider)
```

**The `gpu-dev` preset** (`linux-gpu-dev` on Linux, `macos-gpu-dev` on
macOS) pins all three ON, so a cache that turned one off cannot hide it, and
builds to `build-gpu-dev`. Use it for GPU tests, gates and benchmarks, so
they measure what the GPU packs ship:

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
[What runs on my hardware](../../reference/compute-paths-by-device.md) is generated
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
(`MarkFailedVerification`), with a detail that names the checks. How far the
mark reaches depends on what failed: a `failed` check (wrong numbers) in an
operation family leaves the provider out for that family's ops only, and the
detail says its other operations still run on it; `timed_out`, `crashed` and
a failed `device_probe` leave it out for every operation, since the driver
itself is in doubt. The registry answers per op (`FailedVerificationFor`,
`ListServing(target, op)`, which `FindSupporting` and the dispatch use), so
a provider whose fused-MLP check failed still serves attention on that
device. `verified` takes a mark off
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
`CYXWIZ_TEST_ARRAYFIRE_BACKEND`, which picks the device for every test
([Tests and checks](../testing.md#devices)). Unset, the tests behave as
before.

## Related

- [Compute back ends and neural providers](compute-back-ends.md)
- [The parity oracle](../parity-oracle.md)
- [What runs on my hardware](../../reference/compute-paths-by-device.md)
