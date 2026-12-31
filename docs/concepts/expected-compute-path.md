---
title: The expected compute path and Strict + path
description: How the Engine compares every run with the compute path expected on its device, where you read the record, and what the Strict + path policy refuses.
type: explanation
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-10
related:
  - gpu-providers.md
  - provider-checks.md
  - ../reference/compute-paths-by-device.md
  - ../main-window/devices.md
---

For each kind of operation on each device family the Engine has an
**expected path**: a provider, or ArrayFire.
[What runs on my hardware](../reference/compute-paths-by-device.md) lists
them. Every run is compared with it, under every policy, and the result is
the run's **compute path record**: for each part of the run, the path that
was expected on the device you chose, the path the run planned before its
first batch, and the path that ran, with the number of provider calls and
how many were declined or failed. A part that left its expected path has a
reason, in the words of
[When a provider is missing](gpu-providers.md#when-a-provider-is-missing).

## Where you read the record

- **RL Training Dashboard**: **Run details > Expected path**.
- **Training Dashboard** (a model graph): **Run details > Where it ran >
  Expected path**, when the run has ended.
- **Console**, once when the run ends: information when the run kept to its
  expected path, a warning when a part left it.
- **Compile**, per layer: the row's details give **Operation family**,
  **Expected path**, **Planned path** and, when they differ, **Path reason**.
- A saved checkpoint (`runtime.json`, `compute_path`; see
  [Checkpoints](../reference/user-files.md#checkpoints)) and a saved policy
  (`compute_path`) keep the record of the run that made them. A checkpoint
  from an older Engine keeps it in its `metadata.json`, which is still
  read.

A run on its expected path reads:

```text
Compute path as expected on CUDA: networks, Adam, PPO sample, PPO loss, PPO GAE on the NVIDIA provider.
```

and one that left it:

```text
Compute path off the expected path on CUDA (5 of 5 provider parts): networks, Adam, PPO sample, PPO loss, PPO GAE: expected the NVIDIA provider, planned ArrayFire, ran ArrayFire (0 provider calls, not served): NVIDIA provider not installed. Install the CUDA GPU pack.
```

A part that did no work in the run is not judged: a SAC, TD3 or DQN run
stopped before learning starts makes no optimizer step, and its record reads

```text
Compute path as expected on CUDA: networks on the NVIDIA provider; Adam did not run (no optimizer step was made).
```

The expected path is judged against the device you chose. A run that asked
for CUDA and recovered on the CPU (Compatibility) is still compared with
CUDA's expected paths. Its record then says one thing: why the run is not
on the device you chose, and what to do about it.

```text
The run was set for CUDA and ran on the CPU: CUDA is not verified on this PC. Verify it in Preferences > Devices to train on it. 2 of its 2 provider parts are off the path expected on CUDA.
```

The reason is the real one: the device is not verified, its verification
no longer holds (for example after a driver update), the model cannot run
on it, it is no longer on this PC, or it did not start. The parts are not
listed one by one, because each is where it is for the same reason. The log
keeps each part with its codes.

## What each policy does about it

| Policy | Before the run | During the run |
| --- | --- | --- |
| **Compatibility** (the default) | The run starts. | The record shows the part and why. |
| **Strict** | The run starts: it is on its device. | The same. A provider that fails stops the run. |
| **Strict + path** | The run is refused when a part whose expected path is a provider that ships (today: the NVIDIA provider on CUDA) is not planned on it. | A provider that fails stops the run. A request the provider declines does not: it is counted, and the record shows it at the end. |

For a recurrent layer that reads a different length for each padded row,
the Engine plans ArrayFire on the selected device. The specialized
recurrent provider processes whole sequences only. The report explains
this choice when the device normally uses a provider. **Strict + path**
still requires the shipped provider where the table above says so.

A refused run says, in plain words, which part it is, the path it should
take, where it would run instead, why, and what to do:

```text
The run was refused before it started (policy Strict + path): The recurrent layer LSTM should run on the NVIDIA provider on CUDA, but would run on ArrayFire: NVIDIA provider not installed. Install the CUDA GPU pack.
```

Parts that are off their path for the same cause are named together, in one
sentence. A PPO run on CUDA without the provider reads:

```text
The run was refused before it started (policy Strict + path): The networks, the Adam step, PPO's sampling, PPO's loss and PPO's advantages (GAE) should run on the NVIDIA provider on CUDA, but would run on ArrayFire: NVIDIA provider not installed. Install the CUDA GPU pack.
```

The lines you read first use plain names. The provider's id
(`cyxwiz.nvidia-cublas-cell`), the operation family and the reason code
(`provider_not_installed`) are kept beside them: in the Console (a second
line after the refusal or the outcome line), in Compile's placement details
and in the saved record.

The expected path is one named provider. When another provider that serves
the device takes the layer first (a plugin's), the run is not on its
expected path: the record shows it, and Strict + path refuses the run and
names the provider it found (*... but would run on another provider (its
id): only the provider this Engine ships for the device is its expected
path.*). Use Strict or Compatibility to run with it.

## What Strict + path is for

Strict + path is for benchmarks and tests: it makes sure a measurement taken
on a GPU is a measurement of the provider's path, not of ArrayFire alone.
On the CPU, and on OpenCL and oneAPI (whose providers are experimental),
Strict + path requires nothing more than Strict: a layer under one of their
floors (see
[Sizes a provider leaves to ArrayFire](gpu-providers.md#sizes-a-provider-leaves-to-arrayfire))
runs on ArrayFire, and the record shows it with the floor's reason.

What counts as a part that should run on the provider:

- A layer the provider declines for its size or its settings (a
  reinforcement learning network wider than the provider's limit, a
  learner's joint Adam step over more than 32 tensors) is refused, with the
  provider's own reason: use Strict or Compatibility for such a run.
- A model graph's Adam is planned before the model is built, so its tensor
  count and size are not known then: a graph with more than 32 weight tensors,
  or with 64 MiB of trained weights or more, is not refused: its Adam steps
  tensor by tensor on ArrayFire, and the record says the Adam step did not run
  on the provider and why.
- A model's Dense layers on CUDA (chains of them fused on the NVIDIA
  provider) are an experimental path: a chain the provider does not run
  (above the size the fused kernels are faster for on the GPU, which Verify
  measures, 8,000,000 rows x weights per call until it has; a layer wider than the provider
  takes, a branched graph's Dense layers) runs on ArrayFire, the record says
  why, and the run is never refused for it. Reinforcement learning networks
  that are not a chain of Dense layers and activations (with a Layer Norm or
  a Dropout) are such Dense layers too: they run on ArrayFire layer by
  layer, under every policy, and are not refused.
- Reinforcement learning networks on CUDA whose largest call is above the
  size the fused kernels are faster for on the GPU (which Verify measures;
  20,000,000 rows x weights per network until it has), where ArrayFire is
  faster, run on ArrayFire by design: the run is not refused, and its
  record says "as expected", naming the networks, their size and the figure
  used, measured or reference (`dense_chain_above_ceiling`).
- A layer whose shapes are only known during the run is not judged before
  it: the run starts, and its record says at the end whether the layer ran
  on the provider.

Choose the policy in **Preferences > Devices > Execution Policy > Next runs**
(see [Devices](../main-window/devices.md#execution-policy)). An Engine older
than 1.0.8 reads Strict + path as Strict (it calls it Strict residency), and
when it saves a device or policy choice of its own the level is dropped from
the saved file: it is Strict from then on.

## Related

- [What runs where on a GPU](gpu-providers.md)
- [What runs on my hardware](../reference/compute-paths-by-device.md)
- [Verify checks the GPU providers](provider-checks.md)
- [Compute back ends](compute-back-ends.md)
