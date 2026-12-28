---
title: What runs where on a GPU
description: How ArrayFire and CyxWiz's own providers share the work on a GPU, why small networks are slow there, and how Strict treats providers.
type: explanation
area: training
audience: user
status: stable
since: 1.0.7
owner: training
last_reviewed: 2026-12-10
related:
  - ../install/gpu-packs.md
  - ../reference/compute-paths-by-device.md
  - expected-compute-path.md
  - provider-checks.md
  - seeds-and-reproducibility.md
  - ../user-guide/training/studio-debugger.md
redirect_from:
  - ../usage/gpu_providers.md
---

CyxWiz computes with **ArrayFire** on the device you choose in
**Preferences > Devices** (CUDA, OpenCL or CPU). A few layers ArrayFire
cannot run well on a GPU are run by CyxWiz's own **providers** on the same
device; nothing else changes for you.

## Who runs each layer

```mermaid
flowchart LR
    L[Layer] --> Q{A provider serves it<br/>on this device and shape?}
    Q -- yes --> P[CyxWiz provider<br/>on the device]
    Q -- no --> A[ArrayFire<br/>on the device]
```

| On | Who runs it |
| --- | --- |
| Every layer, by default | ArrayFire on the chosen device |
| RNN / LSTM / GRU on an NVIDIA GPU (CUDA) | `cyxwiz.nvidia-cublas-cell` (a stacked one-direction layer with dropout: ArrayFire, which drops between its layers; a layer reading padded token rows' lengths: ArrayFire, the provider runs whole sequences) |
| Conv2D on an NVIDIA GPU (CUDA) | `cyxwiz.nvidia-cublas-cell` |
| Conv2D on an OpenCL GPU (its backward up to 8,192 weights) | `cyxwiz.opencl-cell` |
| RNN / LSTM / GRU on an OpenCL GPU | `cyxwiz.opencl-cell` (with dropout and padded token rows as on CUDA) |
| Attention (MultiHeadAttention with a causal or no mask, a decoder block's self-attention) on CUDA | `cyxwiz.nvidia-cublas-cell` (over padded token rows too: the kernels stop each row's keys at its length) |
| Attention on an OpenCL GPU | `cyxwiz.opencl-cell` (padded keys as on CUDA) |
| Attention on oneAPI | `cyxwiz.oneapi-sycl-attention` (attention over padded token rows' keys: ArrayFire's masked path on the device, until the kernel is checked on a oneAPI device; Compile's placement says so) |
| PPO's networks (Dense + activations, up to 256 units), its sampling, loss and GAE on an NVIDIA GPU (CUDA) | `cyxwiz.nvidia-cublas-cell` |
| Reinforcement learning networks (Dense + activations, up to 512 units), PPO's sampling, loss and advantages (GAE), on an OpenCL GPU | `cyxwiz.opencl-cell` |
| The Adam step (plain Adam, in graph training and in reinforcement learning): every weight tensor of a step in one launch, with the gradient clip | `cyxwiz.nvidia-cublas-cell` on CUDA; `cyxwiz.opencl-cell` on an OpenCL GPU |
| A model's chains of Dense layers and their activations, in training on an NVIDIA GPU (CUDA), up to the size the fused kernels are faster for on your GPU, which Verify measures (8,000,000 rows x weights per call until it has; experimental; see [Dense layers on CUDA](#dense-layers-on-cuda)) | `cyxwiz.nvidia-cublas-cell` |

The full table, per device family, with the request each path is promised
for and its limits, is [What runs on my hardware](../reference/compute-paths-by-device.md).
The Engine keeps that table itself and checks every run against it: see
[The expected compute path](expected-compute-path.md).

A provider is optional. When the one for your device is not there, the run
still trains, on ArrayFire alone, and the Engine says so with the reason and
what to do: see [When a provider is missing](#when-a-provider-is-missing).

## The NVIDIA provider

`cyxwiz.nvidia-cublas-cell` is CyxWiz's own provider for NVIDIA GPUs (not
cuDNN): CyxWiz's CUDA kernels plus NVIDIA cuBLAS for the matrix multiplies.
It comes with the **CUDA GPU pack** (see [GPU packs](../install/gpu-packs.md)).
For Conv2D it works on the GPU data ArrayFire already holds, so no data goes
back to the host. It is needed for Conv2D on CUDA because ArrayFire cannot
compile its CUDA convolution kernel for real image sizes. The Console shows
when it is used:

```text
Conv2D: convolution via cyxwiz.nvidia-cublas-cell (3 -> 16, kernel 3, stride 1, padding 1)
```

For PPO it runs the policy and value networks whole and together (one GPU
launch forward for both, two backward), reads each minibatch in place, and
runs PPO's own steps as single launches: about a seventeenth of the GPU
launches of the layer-by-layer path, and three to four times faster. The
Console says which path a run takes
(`PPO: the networks run as fused small-network kernels (cyxwiz.nvidia-cublas-cell)`).
The RL Training Dashboard says it under **Run details**, in the row
**Computes as**. The row lists each part of the run with what computes it:
the networks, the Adam step, and PPO's sampling, loss and advantages (GAE):

```text
fused small-network kernels (cyxwiz.nvidia-cublas-cell); Adam, PPO sample, PPO loss, PPO GAE: cyxwiz.nvidia-cublas-cell
```

On a CUDA device without the provider the same row reads:

```text
ArrayFire operations (NVIDIA provider not installed. Install the CUDA GPU pack.); Adam: ArrayFire, per tensor; PPO sample, PPO loss, PPO GAE: ArrayFire
```

The run's trace (Studio Debugger, Runtime) records it as `PPO.ComputePath`
at the start, and again as a warning if the run falls back to ArrayFire
operations partway through.

## Conv2D on an OpenCL GPU

The OpenCL provider (`cyxwiz.opencl-cell`, experimental) runs Conv2D on an
OpenCL GPU with its own kernels. It works on the GPU data ArrayFire already
holds and reads the image and the weights where they are, so no data goes
back to the host and no column matrix is built. The Console shows when it is
used:

```text
Conv2D: convolution via cyxwiz.opencl-cell (3 -> 16, kernel 3, stride 1, padding 1)
```

The forward runs on the provider. The backward runs on the provider up to
8,192 weights (kernel side x kernel side x input channels x output
channels), and on ArrayFire above that, where the provider's backward was
measured slower. Both give the same gradients. Compile's row for such a
layer says the provider declined its backward, with the reason
`opencl_provider_above_retention_ceiling`.

Measured against ArrayFire's OpenCL path on a GTX 1050 Ti, the forward is
1.2x to 4.0x faster, and the forward and backward together 1.1x to 4.4x
(1.1x to 1.2x where the backward runs on ArrayFire). On an Intel Iris Xe the
forward is up to 19x faster, and the forward and backward together up to
13x.

The provider leaves the whole layer to ArrayFire, with the reason
`opencl_provider_unsupported_contract`, when:

- the kernel side is above 16, or
- one call is above 4,000,000,000 multiply-adds (kernel side x kernel side
  x input channels x output pixels x batch x output channels). One GPU
  launch that long could take longer than the system gives a GPU to answer.
  A batch of 32 images of 56 x 56 with 64 channels in and out is about
  3,700,000,000.

## When a provider is missing

A run on a GPU whose provider is not there computes correctly on ArrayFire,
and often much more slowly: a PPO run on CUDA without the NVIDIA provider
leaves the GPU almost idle. The Engine names the cause wherever it shows how
a run computes, with one sentence saying what to do:

| Reason | What you read | What to do |
| --- | --- | --- |
| `provider_not_installed` | NVIDIA provider not installed | Install the CUDA GPU pack. |
| `provider_load_failed` | NVIDIA provider did not load | The provider's file is installed and the system could not load it; the message names the file and the system's error. A library it needs may be missing (often the GPU driver's), or the file may be damaged: check the NVIDIA driver or reinstall the CUDA GPU pack, then start the Engine again. |
| `provider_not_built` | NVIDIA provider not built | This build has no NVIDIA provider: install the CUDA GPU pack, or build with the `gpu-dev` preset. |
| `provider_abi_mismatch` | NVIDIA provider from another Engine version | Install the CUDA GPU pack of this Engine version. |
| `provider_disabled` | Neural providers turned off | Unset `CYXWIZ_DISABLE_NEURAL_PROVIDERS` and start again to use them. |
| `nvidia_provider_unavailable` | NVIDIA provider found no CUDA device | Check the NVIDIA driver, then start the Engine again. |
| `provider_not_offered` | No provider is offered for this on OpenCL (or oneAPI, the CPU) | Nothing: ArrayFire runs it by design. |

The OpenCL and oneAPI providers have the same reasons in their own words
(*OpenCL provider not installed. Install the OpenCL GPU pack.*, *OpenCL
provider not built*, *OpenCL provider did not load*, *oneAPI kernel library
not installed*, *oneAPI kernel library from another Engine version*). A
provider that is installed and does not load is reported as such, not as
missing: installing the pack again does not help when a library it needs,
such as the GPU driver's, is not on the machine. The OpenCL provider is a
module of its own, like the NVIDIA one (`cyxwiz-opencl-provider`): it comes
with the OpenCL GPU pack when the pack was made from a build that has it.
The released OpenCL GPU pack does not carry it yet (the provider is
experimental), so in a released Engine an OpenCL run reads *OpenCL provider
not built* and runs on ArrayFire.

The oneAPI kernel library (`cyxwiz-oneapi-kernels`) is loaded and its version
checked once per Engine start, the first time anything asks for a neural
provider (usually the first Compile or run): from then on Compile and a run
only read that verdict. The oneAPI provider is registered only if ArrayFire's
oneAPI backend is available at that moment; otherwise oneAPI devices have no
provider until the Engine is started again. A library that is missing, does
not load or is from another Engine version also stays unused until the
Engine is started again, so restart the Engine after installing or replacing
it.

Where you read it:

- **Compile**, on a model graph: the row of a layer that asks for a provider
  (RNN, LSTM, GRU, Conv2D, attention) says *No native provider runs it:* and
  the reason.
- **Compile**, on a reinforcement learning graph on a GPU: a note says how
  the networks will compute and why.
- **RL Training Dashboard**: **Run details > Computes as**, and the note
  under the header.
- **Console**, once per Engine start: *NVIDIA neural provider module not
  found ...* (or *OpenCL neural provider module not found ...*), and once per
  run for each operation that runs on ArrayFire for that reason.
- **Studio Debugger, Runtime**: an event `NeuralProvider.NotServed` for each
  such operation, once per run. It is information, not a warning: nothing is
  wrong with the results.

A provider that is there and declines one network or one batch (a layer
wider than its limit, a shorter last batch) is a different case and reads
differently: the provider is named, with its own reason.

## Sizes a provider leaves to ArrayFire

Two providers keep a floor: under it they were measured slower than the path
they replace, so they decline the layer and ArrayFire runs it on the same
device. The OpenCL provider also keeps two ceilings, one for the
reinforcement learning networks and one for Conv2D's backward: above them
ArrayFire was measured faster. The Engine keeps two more ceilings of its
own on CUDA, where the provider itself takes larger calls: one for a model's
chains of Dense layers and one for the reinforcement learning networks.
These two follow your GPU: Verify times the fused kernels beside ArrayFire
on it (see
[How large a network the fused kernels speed up](provider-checks.md#how-large-a-network-the-fused-kernels-speed-up)),
and until it has, the reference figures in the table, measured on a GTX
1050 Ti, are used. Nothing is wrong and there is nothing to do.

| Provider | Leaves to ArrayFire | Measured | Reason code |
| --- | --- | --- | --- |
| `cyxwiz.opencl-cell` | RNN, LSTM and GRU with a hidden size under 16 | 0.82x of the CPU path at hidden size 8, 2.4x at 16 | `opencl_provider_below_retention_floor` |
| `cyxwiz.opencl-cell` | Reinforcement learning network calls above 5,000,000 rows x weights (the call's rows times the sum, over its networks and layers, of inputs x units), forward and backward alike | 0.3x to 0.9x of ArrayFire above it on an Intel Iris Xe | `opencl_provider_above_retention_ceiling` |
| `cyxwiz.opencl-cell` | Conv2D's backward above 8,192 weights (kernel side x kernel side x input channels x output channels); the forward stays on the provider | 0.7x to 0.9x of ArrayFire above it on a GTX 1050 Ti, forward and backward together | `opencl_provider_above_retention_ceiling` |
| `cyxwiz.nvidia-cublas-cell` | A model's chain of Dense layers in training whose call is above the size the fused kernels are faster for on your GPU, as Verify measured it (its figure times 1.3); before Verify has measured, 8,000,000 rows x weights (the batch's rows times the sum of inputs x units over its Dense layers); the chain is cut there, and a single Dense layer above it runs alone on ArrayFire | Over whole training runs on a GTX 1050 Ti: 1.1x to 1.4x of ArrayFire up to 19,900,000 in one session; in another, where the CPU ran faster, 1.0x at 14,100,000, 0.9x at 24,700,000 and 0.7x at 42,800,000 (ArrayFire's time follows the CPU, the fused kernels' the GPU) | `dense_chain_above_ceiling` |
| `cyxwiz.nvidia-cublas-cell` | Reinforcement learning networks whose largest call is above the size the fused kernels are faster for on your GPU, as Verify measured it (its figure times 1.3); before Verify has measured, 20,000,000 rows x weights per network (the call's rows times the sum of inputs x units over one network's layers; the two networks of a pair are counted one by one); all of the learner's networks then run on ArrayFire | Over whole SAC and TD3 updates on a GTX 1050 Ti, ArrayFire took 1.3x to 1.7x the fused kernels' time up to 12,000,000, the same at 18,400,000 and 18,700,000, and 0.69x to 0.75x at 25,000,000 and 0.55x at 33,000,000 | `dense_chain_above_ceiling` |
| `cyxwiz.oneapi-sycl-attention` | Attention under 1,024 x 1,024 tokens (query tokens times key tokens under 1,048,576) | 0.45x of ArrayFire at 256 tokens, 0.57x at 512, 1.3x at 1,024 and 3.1x at 2,048 on an integrated GPU (one decoder layer, batch 4, 8 heads of 32, forward and backward) | `oneapi_provider_below_retention_floor` |

The oneAPI provider is host-staged: each call copies its inputs to the host
and back (ArrayFire shares no SYCL queue with it), and only long sequences
earn that copy back. Compile's row for such a layer says the provider
declined it, with the sizes and the measurements, and the run's record shows
it off its expected path with the same reason. Both providers are
experimental, so Strict + path does not refuse such a run.

A reinforcement learning run decides its networks' path once, when it
starts: it asks the provider about every call it will send, at the most rows
it sends it with (a rollout step's copies, a minibatch or batch). PPO runs
its two networks in one launch when every call is taken, one network at a
time when only the pair is too large, and on ArrayFire when a network's own
minibatch is; SAC, TD3 and DQN run all their networks on the provider or
none. On CUDA the Engine first checks its own limit, before any provider is
asked: when a network's call is above it, every network runs on ArrayFire
by design, and the run's record says the path is as expected:

```text
Compute path as expected on CUDA: networks on ArrayFire; Adam on the NVIDIA provider. ArrayFire by design for networks: critic, twin critic, target critic and twin target critic: 33,152,000 rows x weights per call each. The fused small-network kernels are faster up to 20,000,000 rows x weights (a reference figure from a GTX 1050 Ti; Verify measures your GPU).
```

Strict + path does not refuse such a run. Compile asks the same questions,
so its forecast is the run's path:

```text
The networks run as ArrayFire operations on OpenCL: actor: cyxwiz.opencl-cell declined this network: this call is 18,677,760 rows x weights; above 5,000,000 the provider is slower than ArrayFire (measured 0.3x to 0.9x on an Intel Iris Xe), so it stays on ArrayFire.
```

The **Computes as** row says the same in brackets. A short last minibatch is
always served: fewer rows are never refused.

## Dense layers on CUDA

In training on an NVIDIA GPU with the CUDA GPU pack, a model's Dense layers
that follow each other, each with the activation right after it, run as one
fused call of the provider's small-network kernels: one launch forward and
one backward (with the layers' gradients and, for a chain inside the model,
the gradient of its input), instead of a matrix multiply, a bias and an
activation per layer. This is experimental: Compile and the run's record
show it, and Strict + path never requires it.

- A chain holds up to 8 Dense layers, with an input up to 1,024 wide and
  layers up to 512 wide. It takes ReLU, Leaky ReLU, ELU, SELU, GELU, Swish,
  Tanh and Sigmoid after a Dense layer; any other layer (Dropout, a
  normalisation, Softmax, Mish, ...) ends the chain.
- A chain is cut where one call would pass the size the fused kernels are
  faster for on your GPU: Verify measures it, and until it has, the chain
  is cut at 8,000,000 rows x weights, a reference figure from a GTX 1050 Ti
  (see
  [Sizes a provider leaves to ArrayFire](#sizes-a-provider-leaves-to-arrayfire)).
  This is the Engine's planning, not the provider's. Reinforcement learning
  networks have a figure of their own, measured on their whole update.
- Only training steps run fused. Validation, testing, inference and Explain
  run the layers one by one on ArrayFire, and so does a training step while
  the Studio Debugger or a layer capture watches the layers, a sparse batch,
  and a batch with more rows than the run planned for.
- A branched graph's Dense layers, and a Dense layer over a sequence, run on
  ArrayFire.
- If the provider fails during a run, the chain runs on ArrayFire for the
  rest of the run (under Strict the run stops with the provider's error).

On a GTX 1050 Ti this takes a sixth to a quarter off a training step of a
small Dense model:

| Model, batch | Layer by layer | Fused chain |
| --- | --- | --- |
| 64-128-64-10, 128 | 1.90 ms, 93 GPU launches a step | 1.46 ms, 65 launches |
| 64-64-64-10, 256 | 1.88 ms, 93 launches | 1.37 ms, 65 launches |
| 784-128-64-10, 32 | 1.88 ms, 95 launches | 1.57 ms, 67 launches |

The losses match the layer-by-layer run to rounding, not bit for bit. The
run's record says how many training steps ran fused and which chains ran
on ArrayFire and why; Compile's report gives each Dense layer the same
verdict before the run. On the CPU, OpenCL and oneAPI every Dense layer runs
on ArrayFire, as before.

## Why small networks are slow on a GPU

Every GPU operation costs a few microseconds to launch, however little it
computes. A PPO network is small (two layers of 64 units for CartPole, 256
for HalfCheetah), and during the rollout it runs on one row per environment
copy (8 rows for CartPole), so each multiply, bias and activation is far
less work than its launch. Run layer by layer, the GPU spends most of its
time waiting for the next launch: on a GTX 1050 Ti, about 23,600 launches a
second with the GPU 11 % busy. On top of that, every environment step waits
for the GPU, because the environment runs on the CPU and needs the actions
back.

This is not particular to CyxWiz. Any framework that runs one GPU kernel
per operation has it: PyTorch in its default (eager) mode runs each `Linear`
as its own matrix multiply and each activation as its own kernel, which is
why Stable-Baselines3 advises running MLP policies on the CPU. PyTorch's
ways around it are a fused or multi-tensor Adam, `torch.compile` (which
merges the element-wise operations but keeps one matrix multiply per layer)
and CUDA Graphs (which replay a recorded step).

On an NVIDIA GPU with the CUDA GPU pack, CyxWiz removes the launches
instead:

- each network runs whole in one kernel (every layer, bias and
  activation), and the policy and value networks share that launch; the
  backward pass is two launches for both;
- Adam updates every tensor of both networks in two launches (one for the
  gradient norm used by clipping, one for the update);
- PPO's sampling, loss and advantage (GAE) steps are one launch each;
- each minibatch is read in place, without copying its columns.

| On a GTX 1050 Ti | Layer by layer | CyxWiz kernels |
| --- | --- | --- |
| CartPole, GPU launches per update | 4,595 | 268 |
| HalfCheetah, GPU launches per update | 41,590 | 2,317 |
| CartPole, seconds to a mean return of 475 (seed 1) | 31.9 | 7.9 |

HalfCheetah's 1,000,000 steps take 10-13 minutes on that GPU with the
kernels. What is left is the environment's round trip: the actions go back
to the CPU every step, as in any framework with CPU environments. On oneAPI
no provider is offered for these kernels: PPO runs layer by layer, and small
networks may train as fast on the CPU. On CUDA without the NVIDIA provider
PPO runs layer by layer too, and the cause is the missing provider, not the
size of the networks: install the CUDA GPU pack (see
[When a provider is missing](#when-a-provider-is-missing)).

### On an OpenCL GPU

The OpenCL provider (experimental) runs the same pieces as on CUDA: the
policy and value networks whole and together (one launch forward for both,
two backward), PPO's sampling, its loss and its advantages (GAE) as one
launch each, and the Adam step over every tensor of both networks in a few
launches: one for the gradient norm used by clipping, and one update launch
for each eight tensors. The networks, one call against the same step on
ArrayFire:

| Step | Size | GTX 1050 Ti: provider | ArrayFire | Intel Iris Xe: provider | ArrayFire |
| --- | --- | --- | --- | --- | --- |
| Networks, forward | CartPole's two (4-64-64-2 and 4-64-64-1), 8 rows | 0.14-0.17 ms | 1.0-1.1 ms | 0.24-0.26 ms | 0.80-0.86 ms |
| Networks, forward and backward | CartPole's two, 256 rows | 0.32-0.43 ms | 2.8-3.3 ms | 0.9-1.0 ms | 1.4-1.7 ms |

The provider's lead shrinks as a call grows: forward and backward, ArrayFire
catches up near 36,000,000 rows x weights on the GTX 1050 Ti, and between
5,000,000 and 9,000,000 on the Iris Xe, where above that the provider runs
at 0.3x to 0.9x of ArrayFire. So the provider takes calls up to 5,000,000
rows x weights (see
[Sizes a provider leaves to ArrayFire](#sizes-a-provider-leaves-to-arrayfire)).
CartPole's pair at a 256-row minibatch is 2,277,376 and runs on the
provider. Standard SAC and TD3 sizes, 256-wide networks at a batch of 256,
stay on ArrayFire on OpenCL: a 17-256-256-12 SAC actor alone is 18,677,760
at 256 rows, its two critics together 36,700,160.

The other steps, measured on a GTX 1050 Ti through OpenCL:

| Step | Size | Provider | ArrayFire |
| --- | --- | --- | --- |
| Sampling | 8 rows, 2 choices | 0.09 ms | 1.0 ms |
| Loss | 256 rows, 2 choices | 0.08 ms | 1.6 ms |
| Advantages (GAE) | 256 steps of 8 copies | 0.05 ms | 25 ms |
| Adam, clipped | CartPole's 12 tensors (4-64-64-2 and 4-64-64-1) | 0.92-0.97 ms | 6.1-6.3 ms |
| Adam, clipped | 12 tensors of two 17-256-256-6 networks | 0.90-0.98 ms | 6.4-6.7 ms |

Each step is compared with ArrayFire's path as a trainer takes it without the
provider: the networks layer by layer, each network's own forward and
backward; for Adam, one clip over every gradient, then each optimizer's step,
tensor by tensor. The networks take the same Dense layers and activations as
on CUDA, up to 8 layers of up to 512 units. The advantages are a few percent
of an update at short rollouts, so a run's time changes little from them
alone. The sampling draws come from the provider's own generator, as on
CUDA: a seed gives the same run again on the same device and provider, but
not the run ArrayFire's generator gives. The **Computes as** row names each
part:

```text
fused small-network kernels (cyxwiz.opencl-cell); Adam, PPO sample, PPO loss, PPO GAE: cyxwiz.opencl-cell
```

## Strict and the providers

The execution policy **Strict (stays on the selected device)** means every
layer runs on the device the run is on, by the route the run declared
before its first batch. Whether ArrayFire or a CyxWiz provider computes a
layer does not matter; both run on that device. So an LSTM, a GRU or a CNN
trains under Strict on CUDA with the NVIDIA provider.

Before the first batch the run asks the providers about each layer, for the
device the run is on and the shapes it will train. A layer whose forward and
backward a provider serves is placed on that provider (the compile report's
Placement and the run's trace name it); every other layer on ArrayFire.
During the run:

- **The provider runs the layer**: counted in the run's trace (Studio
  Debugger, Runtime: provider groups).
- **The provider declines a batch** (a shape it does not take, such as a
  shorter last batch): ArrayFire runs that batch on the same device. The
  trace counts it and warns once per layer.
- **The provider fails** (it tried and broke): a Strict run stops at that
  batch and names the provider, the operation and the layer
  (`provider_route_changed: cyxwiz.nvidia-cublas-cell lstm_forward failed in LSTM (...)`).
  A Compatibility run (the default) runs the layer on ArrayFire instead,
  and the trace records the failure. That layer then stays on ArrayFire for
  as long as the model lives: the rest of the run, and a Run Test or more
  training on the same trained model. A new run builds a new model and asks
  the provider again.
- **No provider serves the device** (it is not installed, not built, from
  another version, or turned off): ArrayFire runs the layer on the same
  device, under both policies. The trace records it once per operation and
  run as `not_served`, with the reason and what to do. Strict does not stop
  the run for it: Strict keeps a run on its device, and it is on its device.

A graph whose optimizer is **Adam** steps all of its weights in one launch
on the provider: the gradient clip, the moments and the new weights of every
tensor together, up to 32 tensors and below 64 MiB of trained weights. A
model with more tensors or larger weights steps layer by layer on ArrayFire,
which holds less memory, and its compute path says so. The weights match the
tensor-by-tensor step to rounding (about 1e-5 of a weight), not bit for bit.
If the provider declines the step or no provider serves the device, the run
steps tensor by tensor on ArrayFire for the rest of that run; if the
provider fails, a Strict run stops and a Compatibility run goes on tensor by
tensor. With clipping on, the norm the log shows comes from the same launch,
read from the GPU only on the batches the log reports. AdamW, SGD and the
other optimizers step tensor by tensor on every device.

Reinforcement learning runs (PPO, SAC, TD3, DQN) count their provider
kernels in the trace the same way, named `fused MLP` (the policy, value and
Q networks), `Adam` (the joint optimizer step) and `PPO` (sampling, the
loss, the advantages), and a Strict run stops at a provider failure in the
same words. An RL run declares its placement before its first step too: its
networks, its Adam step and, for PPO, its sampling, loss and advantages each
have an entry in the run's placement plan. One thing differs: under
Compatibility a fused network, the joint Adam step or a PPO kernel whose
provider failed stays on ArrayFire for the rest of that run. The next run
asks the provider again: a failure in one run never changes the path of a
later one. The compute path then names that part *turned off for this run
after a provider failure* (reason `provider_latched`). See
[Where it trains](../usage/rl_training.md#where-it-trains).

Policy playback and the stress test follow the same policy as training: they
run the policy on its device with its providers, and under Strict a provider
failure stops the playback or the stress test with the same message instead
of moving it to ArrayFire. Under Compatibility they go on on ArrayFire. The
RL Training Dashboard's preview of a running training is never counted in
that training's trace.

The policy **Strict + path** goes one step further: a run must also take the
compute path expected on its device. See
[The expected compute path](expected-compute-path.md). **Verify** in
Preferences > Devices checks each provider on the device: see
[Verify checks the GPU providers](provider-checks.md).

## One training run per GPU

A training run on a GPU (a model graph's Train, cross-validation, or PPO)
holds that GPU for the whole run, across every Engine and tool you run on
the computer. A second run on the same GPU waits until the first ends and
says why, in the Console, on the Studio toolbar, on the Training or RL
Training Dashboard, and in cross-validation's progress line:
*Waiting for the GPU: another training run is using <GPU name>*.

Stop ends the wait (the run is cancelled). A run on the CPU, or on another
GPU (also a second card of the same model), does not wait. The same card is
one GPU whether a run reaches it through CUDA or OpenCL. Runs started under
another user account of the computer are not always seen. Many small runs at
once on one GPU are what strain a graphics driver, so the Engine never
stacks them.

## Without the NVIDIA provider

A CNN (any graph with Conv2D) trained on CUDA where the NVIDIA provider is
not installed does not stop half-way. Training starts on ArrayFire CPU
instead, and the Console says why: *Conv2D cannot run on ArrayFire CUDA
here: ArrayFire cannot compile its CUDA convolution kernel and the NVIDIA
provider (cyxwiz.nvidia-cublas-cell) is not installed. Install the CUDA GPU
pack, or choose ArrayFire OpenCL on this GPU in Preferences > Devices
(faster than the CPU)*. Under **Strict** or **Strict + path** the run does
not start and shows the same reason.

ArrayFire OpenCL runs Conv2D on the same NVIDIA GPU without the NVIDIA
provider: slower than the provider and faster than the CPU. A build with the
OpenCL provider runs it there with that provider instead (see
[Conv2D on an OpenCL GPU](#conv2d-on-an-opencl-gpu)).

For diagnosis, `CYXWIZ_DISABLE_NEURAL_PROVIDERS=1` in the environment turns
every provider off for that Engine; each layer then runs on ArrayFire alone.

## Changes

- Changed in 1.0.8: PPO's fused kernels on CUDA, one training run per GPU
  (the wait), a Strict run stopping when a provider fails, the reason a
  provider is missing, the **Computes as** row, and reinforcement learning
  runs declaring their placement before the first step. The OpenCL provider
  (experimental) runs Conv2D and, for reinforcement learning, the networks,
  PPO's sampling, loss and advantages and the Adam step; the sizes a provider
  leaves to ArrayFire, among them the oneAPI attention floor; a run plans its
  networks once, when it starts. A model's chains of Dense layers run fused
  on the NVIDIA provider in training on CUDA (experimental).

## Related

- [GPU packs](../install/gpu-packs.md)
- [What runs on my hardware](../reference/compute-paths-by-device.md)
- [The expected compute path](expected-compute-path.md)
- [Verify checks the GPU providers](provider-checks.md)

- [Seeds and reproducibility](seeds-and-reproducibility.md)
- [Check a graph with Local Debug](../user-guide/training/studio-debugger.md)
