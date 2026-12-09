# What runs where on a GPU

CyxWiz computes with **ArrayFire** on the device you choose in Preferences >
Devices (CUDA, OpenCL or CPU). A few layers ArrayFire cannot run well on a
GPU are run by CyxWiz's own **providers** on the same device; nothing else
changes for you.

| On | Who runs it |
|---|---|
| Every layer, by default | ArrayFire on the chosen device |
| RNN / LSTM / GRU on an NVIDIA GPU (CUDA) | `cyxwiz.nvidia-cublas-cell` |
| Conv2D on an NVIDIA GPU (CUDA) | `cyxwiz.nvidia-cublas-cell` |
| Conv2D on an OpenCL GPU (its backward up to 8,192 weights) | `cyxwiz.opencl-cell` |
| RNN / LSTM / GRU on an OpenCL GPU | `cyxwiz.opencl-cell` |
| Attention (MultiHeadAttention with a causal or no mask, a decoder block's self-attention) on CUDA | `cyxwiz.nvidia-cublas-cell` |
| Attention on an OpenCL GPU | `cyxwiz.opencl-cell` |
| Attention on oneAPI | `cyxwiz.oneapi-sycl-attention` |
| PPO's networks (Dense + activations, up to 256 units), its sampling, loss, GAE and Adam on an NVIDIA GPU (CUDA) | `cyxwiz.nvidia-cublas-cell` |
| Reinforcement learning networks (Dense + activations, up to 512 units), PPO's sampling, loss and advantages (GAE), and the Adam step, on an OpenCL GPU | `cyxwiz.opencl-cell` |

The full table, per device family, with the request each path is promised
for and its limits, is [What runs on my hardware](compute_paths_by_device.md).
The Engine keeps that table itself and checks every run against it: see
[Strict + path and the expected path](#strict--path-and-the-expected-path).

A provider is optional. When the one for your device is not there, the run
still trains, on ArrayFire alone, and the Engine says so with the reason and
what to do: see [When a provider is missing](#when-a-provider-is-missing).

## Sizes a provider leaves to ArrayFire

Two providers keep a floor: under it they were measured slower than the path
they replace, so they decline the layer and ArrayFire runs it on the same
device. The OpenCL provider also keeps two ceilings, one for the
reinforcement learning networks and one for Conv2D's backward: above them
ArrayFire was measured faster. Nothing is wrong and there is nothing to do.

| Provider | Leaves to ArrayFire | Measured | Reason code |
|---|---|---|---|
| `cyxwiz.opencl-cell` | RNN, LSTM and GRU with a hidden size under 16 | 0.82x of the CPU path at hidden size 8, 2.4x at 16 | `opencl_provider_below_retention_floor` |
| `cyxwiz.opencl-cell` | Reinforcement learning network calls above 5,000,000 rows x weights (the call's rows times the sum, over its networks and layers, of inputs x units), forward and backward alike | 0.3x to 0.9x of ArrayFire above it on an Intel Iris Xe | `opencl_provider_above_retention_ceiling` |
| `cyxwiz.opencl-cell` | Conv2D's backward above 8,192 weights (kernel side x kernel side x input channels x output channels); the forward stays on the provider | 0.7x to 0.9x of ArrayFire above it on a GTX 1050 Ti, forward and backward together | `opencl_provider_above_retention_ceiling` |
| `cyxwiz.oneapi-sycl-attention` | Attention under 1,024 x 1,024 tokens (query tokens times key tokens under 1,048,576) | 0.45x of ArrayFire at 256 tokens, 0.57x at 512, 1.3x at 1,024 and 3.1x at 2,048 on an integrated GPU (one decoder layer, batch 4, 8 heads of 32, forward and backward) | `oneapi_provider_below_retention_floor` |

The oneAPI provider is host-staged: each call copies its inputs to the host
and back (ArrayFire shares no SYCL queue with it), and only long sequences
earn that copy back. Compile's row for such a layer says the provider
declined it, with the sizes and the measurements, and the run's record shows
it off its expected path with the same reason. Both providers are experimental,
so Strict + path does not refuse such a run.

A reinforcement learning run decides its networks' path once, when it
starts: it asks the provider about every call it will send, at the most rows
it sends it with (a rollout step's copies, a minibatch or batch). PPO runs
its two networks in one launch when every call is taken, one network at a
time when only the pair is too large, and on ArrayFire when a network's own
minibatch is; SAC, TD3 and DQN run all their networks on the provider or
none. Compile asks the same questions, so its forecast is the run's path:

> The networks run as ArrayFire operations on OpenCL: actor: cyxwiz.opencl-cell declined this network: this call is 18,677,760 rows x weights; above 5,000,000 the provider is slower than ArrayFire (measured 0.3x to 0.9x on an Intel Iris Xe), so it stays on ArrayFire.

The **Computes as** row says the same in brackets. A short last minibatch is
always served: fewer rows are never refused.

## The NVIDIA provider

`cyxwiz.nvidia-cublas-cell` is CyxWiz's own provider for NVIDIA GPUs (not
cuDNN): CyxWiz's CUDA kernels plus NVIDIA cuBLAS for the matrix multiplies.
For Conv2D it works on the GPU data ArrayFire already holds, so no data goes
back to the host. The Console shows when it is used:

> Conv2D: convolution via cyxwiz.nvidia-cublas-cell (3 -> 16, kernel 3, stride 1, padding 1)

It is needed for Conv2D on CUDA because ArrayFire cannot compile its CUDA
convolution kernel for real image sizes. It comes with the **CUDA GPU pack**.

For PPO it runs the policy and value networks whole and together (one GPU
launch forward for both, two backward), reads each minibatch in place, and
runs PPO's own steps as single launches: about a seventeenth of the GPU
launches of the layer-by-layer path, and three to four times faster. The
Console says which path a run takes:

> PPO: the networks run as fused small-network kernels (cyxwiz.nvidia-cublas-cell)

and the RL Training Dashboard says it under **Run details**, in the row
**Computes as**. The row lists each part of the run with what computes it:
the networks, the Adam step, and PPO's sampling, loss and advantages (GAE):

> fused small-network kernels (cyxwiz.nvidia-cublas-cell); Adam, PPO sample, PPO loss, PPO GAE: cyxwiz.nvidia-cublas-cell

On a CUDA device without the provider the same row reads:

> ArrayFire operations (NVIDIA provider not installed. Install the CUDA GPU pack.); Adam: ArrayFire, per tensor; PPO sample, PPO loss, PPO GAE: ArrayFire

The run's trace (Studio Debugger, Runtime) records it as `PPO.ComputePath`
at the start, and again as a warning if the run falls back to ArrayFire
operations partway through.

## Conv2D on an OpenCL GPU

The OpenCL provider (`cyxwiz.opencl-cell`, experimental) runs Conv2D on an
OpenCL GPU with its own kernels. It works on the GPU data ArrayFire already
holds and reads the image and the weights where they are, so no data goes
back to the host and no column matrix is built. The Console shows when it is
used:

> Conv2D: convolution via cyxwiz.opencl-cell (3 -> 16, kernel 3, stride 1, padding 1)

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
|---|---|---|
| `provider_not_installed` | NVIDIA provider not installed | Install the CUDA GPU pack. |
| `provider_load_failed` | NVIDIA provider did not load | The provider's file is installed and the system could not load it; the message names the file and the system's error. A library it needs may be missing (often the GPU driver's), or the file may be damaged: check the NVIDIA driver or reinstall the CUDA GPU pack, then start the Engine again. |
| `provider_not_built` | NVIDIA provider not built | This build has no NVIDIA provider: install the CUDA GPU pack, or build with the `gpu-dev` preset. |
| `provider_abi_mismatch` | NVIDIA provider from another Engine version | Install the CUDA GPU pack of this Engine version. |
| `provider_disabled` | Neural providers turned off | Unset `CYXWIZ_DISABLE_NEURAL_PROVIDERS` and start again to use them. |
| `nvidia_provider_unavailable` | NVIDIA provider found no CUDA device | Check the NVIDIA driver, then start the Engine again. |
| `provider_not_offered` | No provider is offered for this on OpenCL (or oneAPI, the CPU) | Nothing: ArrayFire runs it by design. |

The OpenCL and oneAPI providers have the same reasons in their own words
("OpenCL provider not installed. Install the OpenCL GPU pack.", "OpenCL
provider not built", "OpenCL provider did not load", "oneAPI kernel library
not installed", "oneAPI kernel library from another Engine version"). A
provider that is installed and does not load is reported as such, not as
missing: installing the pack again does not help when a library it needs,
such as the GPU driver's, is not on the machine. The OpenCL provider is a module of its
own, like the NVIDIA one (`cyxwiz-opencl-provider`): it comes with the OpenCL
GPU pack when the pack was made from a build that has it. The released OpenCL
GPU pack does not carry it yet (the provider is experimental), so in a
released Engine an OpenCL run reads "OpenCL provider not built" and runs on
ArrayFire.

The oneAPI kernel library (`cyxwiz-oneapi-kernels`) is loaded and its version
checked once per Engine start, the first time anything asks for a neural
provider (usually the first Compile or run): from then on Compile and a run
only read that verdict. The oneAPI provider is registered only if ArrayFire's
oneAPI backend is available at that moment; otherwise oneAPI devices have no
provider until the Engine is started again. A library that is missing, does
not load or is from another Engine version also stays unused until the Engine
is started again, so restart the Engine after installing or replacing it.

Where you read it:

- **Compile**, on a model graph: the row of a layer that asks for a provider
  (RNN, LSTM, GRU, Conv2D, attention) says "No native provider runs it:" and
  the reason.
- **Compile**, on a reinforcement learning graph on a GPU: a note says how
  the networks will compute and why.
- **RL Training Dashboard**: **Run details > Computes as**, and the note
  under the header.
- **Console**, once per Engine start: "NVIDIA neural provider module not
  found ..." (or "OpenCL neural provider module not found ..."), and once per
  run for each operation that runs on ArrayFire for that reason.
- **Studio Debugger, Runtime**: an event `NeuralProvider.NotServed` for each
  such operation, once per run. It is information, not a warning: nothing is
  wrong with the results.

A provider that is there and declines one network or one batch (a layer wider
than its limit, a shorter last batch) is a different case and reads
differently: the provider is named, with its own reason.

## Why small networks are slow on a GPU, and what CyxWiz does about it

Every GPU operation costs a few microseconds to launch, however little it
computes. A PPO network is small (two layers of 64 units for CartPole, 256
for HalfCheetah), and during the rollout it runs on one row per environment
copy (8 rows for CartPole), so each multiply, bias and activation is far less
work than its launch. Run layer by layer, the GPU spends most of its time
waiting for the next launch: measured on a GTX 1050 Ti, about 23,600 launches
a second with the GPU 11 % busy. On top of that, every environment step waits
for the GPU, because the environment runs on the CPU and needs the actions
back.

This is not particular to CyxWiz. Any framework that runs one GPU kernel per
operation has it: PyTorch in its default (eager) mode runs each `Linear` as
its own matrix multiply and each activation as its own kernel, which is why
Stable-Baselines3 warns against running MLP policies on the GPU and suggests
the CPU. PyTorch's ways around it are a fused or multi-tensor Adam,
`torch.compile` (which merges the element-wise operations but keeps one
matrix multiply per layer) and CUDA Graphs (which replay a recorded step).

On an NVIDIA GPU with the CUDA GPU pack, CyxWiz removes the launches instead:

- each network runs **whole in one kernel** (every layer, bias and
  activation), and the policy and value networks share that one launch; the
  backward pass is two launches for both;
- Adam updates **every tensor of both networks in two launches** (one for the
  gradient norm used by clipping, one for the update);
- PPO's sampling, loss and advantage (GAE) steps are **one launch each**;
- each minibatch is **read in place**, without copying its columns.

Measured on a GTX 1050 Ti (GPU launches counted per PPO update):

| | Layer by layer | CyxWiz kernels |
|---|---|---|
| CartPole, GPU launches per update | 4,595 | 268 |
| HalfCheetah, GPU launches per update | 41,590 | 2,317 |
| CartPole, seconds to a mean return of 475 (seed 1) | 31.9 | 7.9 |

HalfCheetah's 1,000,000 steps take 10-13 minutes on that GPU with the
kernels (about 77 minutes on the CPU, with three runs sharing the computer).

What is left is the environment's round trip: the actions go back to the CPU
every step, as in any framework with CPU environments. On oneAPI no provider
is offered for these kernels: PPO runs layer by layer and the advice above
holds, small networks may train as fast on the CPU. On an OpenCL GPU the
OpenCL provider (experimental) runs the same pieces as on CUDA: the policy
and value networks whole and together (one launch forward for both, two
backward), PPO's sampling, its loss and its advantages (GAE) as one launch
each, and the Adam step over every tensor of both networks in a few
launches: one for the gradient norm used by clipping, and one update launch
for each eight tensors. The networks, one call against the same step on
ArrayFire:

| Step | Size | GTX 1050 Ti: provider | ArrayFire | Intel Iris Xe: provider | ArrayFire |
|---|---|---|---|---|---|
| Networks, forward | CartPole's two (4-64-64-2 and 4-64-64-1), 8 rows | 0.14-0.17 ms | 1.0-1.1 ms | 0.24-0.26 ms | 0.80-0.86 ms |
| Networks, forward and backward | CartPole's two, 256 rows | 0.32-0.43 ms | 2.8-3.3 ms | 0.9-1.0 ms | 1.4-1.7 ms |

The provider's lead shrinks as a call grows: forward and backward, ArrayFire
catches up near 36,000,000 rows x weights on the GTX 1050 Ti, and between
5,000,000 and 9,000,000 on the Iris Xe, where above that the provider runs
at 0.3x to 0.9x of ArrayFire. So the provider takes calls up to 5,000,000
rows x weights (see [Sizes a provider leaves to
ArrayFire](#sizes-a-provider-leaves-to-arrayfire)). CartPole's pair at a
256-row minibatch is 2,277,376 and runs on the provider. Standard SAC and
TD3 sizes, 256-wide networks at a batch of 256, stay on ArrayFire on OpenCL:
a 17-256-256-12 SAC actor alone is 18,677,760 at 256 rows, its two critics
together 36,700,160.

The other steps, measured on a GTX 1050 Ti through OpenCL:

| Step | Size | Provider | ArrayFire |
|---|---|---|---|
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

> fused small-network kernels (cyxwiz.opencl-cell); Adam, PPO sample, PPO loss, PPO GAE: cyxwiz.opencl-cell

On CUDA without the NVIDIA provider PPO runs layer by layer too, and the cause is the
missing provider, not the size of the networks: install the CUDA GPU pack
(see [When a provider is missing](#when-a-provider-is-missing)).

## Strict and the providers

The execution policy **Strict (stays on the selected device)** means: every
layer runs on the device the run is on, by the route the run declared before
its first batch. Whether ArrayFire or a CyxWiz provider computes a layer does
not matter; both run on that device. So an LSTM, a GRU or a CNN trains under
Strict on CUDA with the NVIDIA provider.

Before the first batch the run asks the providers about each layer, for the
device the run is on, with the shapes it will train: a layer whose forward
and backward a provider serves is placed on that provider (the Compile
report's Placement, and the run's trace, name it); every other layer on
ArrayFire.

During the run:

- **The provider runs the layer**: counted in the run's trace (Studio
  Debugger, Runtime: provider groups).
- **The provider declines a batch** (a shape it does not take, for example a
  shorter last batch): ArrayFire runs that batch on the same device. The
  trace counts it and warns once per layer.
- **The provider fails** (it tried and broke): a Strict run stops at that
  batch and names the provider, the operation and the layer:

  > provider_route_changed: cyxwiz.nvidia-cublas-cell lstm_forward failed in LSTM (...): ...

  A Compatibility run (the default) runs the layer on ArrayFire instead and
  the trace records the failure. That layer then stays on ArrayFire for as
  long as the model lives: the rest of the run, and a Run Test or more
  training on the same trained model. A new run builds a new model and asks
  the provider again.
- **No provider serves the device** (it is not installed, not built, from
  another version, or turned off): ArrayFire runs the layer on the same
  device, under both policies. The trace records it once per operation and
  run as `not_served`, with the reason and what to do. Strict does not stop
  the run for it: Strict keeps a run on its device, and it is on its device.

Reinforcement learning runs (PPO, SAC, TD3, DQN) count their provider kernels
in the trace the same way, named `fused MLP` (the policy, value and Q
networks), `Adam` (the joint optimizer step) and `PPO` (sampling, the loss,
the advantages), and a Strict run stops at a provider failure in the same
words. An RL run declares its placement before its first step too: its
networks, its Adam step and, for PPO, its sampling, loss and advantages each
have an entry in the run's placement plan. One thing differs: under
Compatibility a fused
network, the joint Adam step or a PPO kernel whose provider failed stays on
ArrayFire for the rest of that run. The next run asks the provider again: a
failure in one run never changes the path of a later one. The compute path
then names that part "turned off for this run after a provider failure"
(reason `provider_latched`). See
[Where it trains](rl_training.md#where-it-trains).

Policy playback and the stress test follow the same policy as training: they
run the policy on its device with its providers, and under Strict a provider
failure stops the playback or the stress test with the same message instead
of moving it to ArrayFire. Under Compatibility they go on on ArrayFire. The
RL Training Dashboard's preview of a running training is never counted in
that training's trace.

## Strict + path and the expected path

For each kind of operation on each device family the Engine has an **expected
path**: a provider, or ArrayFire. [What runs on my hardware](compute_paths_by_device.md)
lists them. Every run is compared with it, under every policy, and the result
is the run's **compute path record**: for each part of the run, the path that
was expected on the device you chose, the path the run planned before its
first batch, and the path that ran, with the number of provider calls and how
many were declined or failed. A part that left its expected path has a
reason, in the words of [When a provider is missing](#when-a-provider-is-missing).

You read the record in one line:

- **RL Training Dashboard**: **Run details > Expected path**.
- **Training Dashboard** (a model graph): **Run details > Where it ran > Expected path**,
  when the run has ended.
- **Console**, once when the run ends: information when the run kept to its
  expected path, a warning when a part left it.
- **Compile**, per layer: the row's details give **Operation family**,
  **Expected path**, **Planned path** and, when they differ, **Path reason**.
- A saved checkpoint (`metadata.json`, `compute_path`) and a saved policy
  (`compute_path`) keep the record of the run that made them.

A run on its expected path reads:

> Compute path as expected on CUDA: networks, Adam, PPO sample, PPO loss, PPO GAE on the NVIDIA provider.

and one that left it:

> Compute path off the expected path on CUDA (5 of 5 provider parts): networks, Adam, PPO sample, PPO loss, PPO GAE: expected the NVIDIA provider, planned ArrayFire, ran ArrayFire (0 provider calls, not served): NVIDIA provider not installed. Install the CUDA GPU pack.

A part that did no work in the run is not judged: a SAC, TD3 or DQN run
stopped before learning starts makes no optimizer step, and its record reads

> Compute path as expected on CUDA: networks on the NVIDIA provider; Adam did not run (no optimizer step was made).

The expected path is judged against the device you chose. A run that asked
for CUDA and recovered on the CPU (Compatibility) is still compared with
CUDA's expected paths, and its record says it ran on the CPU.

What the execution policy does about a part off its expected path:

| Policy | Before the run | During the run |
|---|---|---|
| **Compatibility** (the default) | The run starts. | The record shows the part and why. |
| **Strict** | The run starts: it is on its device. | The same. A provider that fails stops the run. |
| **Strict + path** | The run is refused when a part whose expected path is a provider that ships (today: the NVIDIA provider on CUDA) is not planned on it. | A provider that fails stops the run. A request the provider declines does not: it is counted, and the record shows it at the end. |

A refused run says, in plain words, which part it is, the path it should
take, where it would run instead, why, and what to do:

> The run was refused before it started (policy Strict + path): The recurrent layer LSTM should run on the NVIDIA provider on CUDA, but would run on ArrayFire: NVIDIA provider not installed. Install the CUDA GPU pack.

Parts that are off their path for the same cause are named together, in one
sentence. A PPO run on CUDA without the provider reads:

> The run was refused before it started (policy Strict + path): The networks, the Adam step, PPO's sampling, PPO's loss and PPO's advantages (GAE) should run on the NVIDIA provider on CUDA, but would run on ArrayFire: NVIDIA provider not installed. Install the CUDA GPU pack.

The lines you read first use plain names. The provider's id
(`cyxwiz.nvidia-cublas-cell`), the operation family and the reason code
(`provider_not_installed`) are kept beside them: in the Console (a second
line after the refusal or the outcome line), in Compile's placement details
and in the saved record.

The expected path is one named provider. When another provider that serves
the device takes the layer first (a plugin's), the run is not on its
expected path: the record shows it, and Strict + path refuses the run and
names the provider it found ("... but would run on another provider
(<its id>): only the provider this Engine ships for the device is its
expected path."). Use Strict or Compatibility to run with it.

Strict + path is for benchmarks and tests: it makes sure a measurement taken
on a GPU is a measurement of the provider's path, not of ArrayFire alone.
On the CPU, and on OpenCL and oneAPI (whose providers are experimental),
Strict + path requires nothing more than Strict: a layer under one of their
floors (see [Sizes a provider leaves to ArrayFire](#sizes-a-provider-leaves-to-arrayfire))
runs on ArrayFire, and the record shows it with the floor's reason.

What counts as a part that should run on the provider:

- A layer the provider declines for its size or its settings (a
  reinforcement learning network wider than the provider's limit, a joint
  Adam step over more than 32 tensors) is refused, with the provider's own
  reason: use Strict or Compatibility for such a run.
- Reinforcement learning networks that are not a chain of Dense layers and
  activations (with a Layer Norm or a Dropout) are not a provider's part:
  they run on ArrayFire by design, under every policy, and are not refused.
- A layer whose shapes are only known during the run is not judged before
  it: the run starts, and its record says at the end whether the layer ran
  on the provider.

Choose the policy in **Preferences > Devices > Execution Policy > Next runs**.
An Engine older than 1.0.8 reads Strict + path as Strict (it calls it Strict
residency), and when it saves a device or policy choice of its own the level
is dropped from the saved file: it is Strict from then on.

## Verify checks the providers too

**Verify** in Preferences > Devices runs the device's operations in a
separate process. On a GPU, when every one of them has passed, the same
process then checks each provider the Engine expects on that device (the
NVIDIA one on CUDA, the OpenCL one on OpenCL, the oneAPI kernel library on
oneAPI; never on the CPU). Each entry of
[What runs on my hardware](compute_paths_by_device.md) that names a provider
is checked once:

1. The device probe: the provider doubles 1024 numbers, and the result must
   be exact.
2. The provider must take the entry's reference request (for example an
   LSTM of batch 32, 64 steps, 128 units, or attention of 8 heads over 256
   positions; on oneAPI attention over 1,024 positions, the provider's floor).
3. A small sample runs through the same code a run uses (the layer, the
   fused network, the joint Adam step, PPO's sampling, loss and advantages),
   and the provider must be the one that computed it.
4. The same sample is computed again on ArrayFire's CPU backend, and the two
   must agree within 1e-4 of the result's largest value.

Each check ends as **verified**, **failed** (the step that failed and why),
**timed out**, **crashed**, **absent** (no provider serves the device, with
the reason from [When a provider is missing](#when-a-provider-is-missing))
or **not checked** (for example when an earlier check ended the process).
A check that fails, hangs or crashes is the provider's: the device stays
verified, and an install of a GPU pack is neither refused nor rolled back
for it.

The results are saved with the device's verification evidence (in the
`compute/` folder of [your user files](user_files.md)), with the provider
module checked: its file, version, ABI and SHA-256. An evidence file saved by
an earlier Engine has no provider results and loads as before.

### What Preferences > Devices shows

Each GPU route row has one **GPU provider** line under its summary: the
provider's name and short version (for example "NVIDIA provider 0.8.0" or
"OpenCL provider 0.9.0 (experimental)"), a status word, and one more line. A
processor route, also OpenCL on a processor, has no provider line. The line
names what the provider runs, never the individual checks:

| Status | What the line says |
|---|---|
| **verified** | What the provider runs on this device, for example "Runs recurrent layers, attention and PPO on this device." PPO's sampling, loss and advantages read "PPO" together when the provider runs all three, and are named one by one ("PPO advantages") when it runs only some. |
| **failed its check**, **timed out** or **crashed** | What went wrong (for example "Attention gave a wrong result (largest difference 0.31, limit 0.0001)."), that the provider is left out on this device for every operation and ArrayFire runs them instead, which is slower, and the fix: update the GPU pack, then Verify again. The route stays verified and ready for training, with a **Provider failed** badge. |
| **not checked yet** | The route was verified before provider checks existed. Verify again to check the provider; until then it is used as before. |
| **checked when you verify the route** | The route is not verified yet. |
| **not installed** | No provider serves the device, and ArrayFire runs every layer there. This is not a warning. |
| **checked with another module** | The saved check was made with another provider module than the one loaded now (after an update). Verify again to check this one; until then it is used as before. |

**Details** adds a **GPU provider** block: the provider's id and status
(shipped or experimental), the result, the module file, its version and ABI,
a short SHA-256, what it was built for (the toolkit versions from the
module), when the checks ran and how long they took. Below it, one row per
check: what it runs (device access, recurrent layers, attention, Conv2D, RL
networks, Adam, PPO's sampling, loss and advantages), the result, the largest
difference from ArrayFire's CPU backend, and the check's time. Hover a result
that did not verify for why.

While Verify runs, the progress line under **Verify all** and the route's row
say which check runs, for example "Checking the NVIDIA provider: attention
(3 of 9). The 23 operations passed." The hovers of **Verify**, **Verify
again** and **Verify all** say that Verify also checks the provider.

The installer's **Verification** tab shows the same provider lines and
Details from the saved evidence. It reads the evidence only: whether the
Engine left a provider out is decided when the Engine starts.

### When a provider failed its check

The Engine uses the results when it starts and after each Verify that saves
new evidence (once no run is training; a run that is going keeps the
providers it started with). A provider whose check **failed**, **timed out**
or **crashed** on a device is left out on that device: ArrayFire computes
what it would have, on the same device. It is left out for every operation
on that device, not only the one whose check failed. Another device keeps
it, also one of the same family.

What you see:

- **Console** (and the Engine log): one line naming the provider, the device,
  the check that failed and why, with `provider_failed_verification`, and one
  line saying what the Engine applied.
- **Preferences > Devices**: the route's provider line says what failed and
  the fix, with a **Provider failed** badge (see
  [What Preferences > Devices shows](#what-preferences--devices-shows)).
- **Compile**: the layer's row says "No native provider runs it:" with
  "NVIDIA provider failed its check on this device. Preferences > Devices
  shows what failed and the fix; Verify again there once it is fixed." (or
  the OpenCL or oneAPI provider).
- **Strict + path**: a run that expects the provider is refused before it
  starts, with the same words.
- **Training Dashboard**: the run's **Expected path** row ends with the same
  words.
- **The run's trace** (Studio Debugger): the operations ArrayFire ran in its
  place, with the same reason.

To use the provider again, fix the cause (often the GPU driver or the GPU
pack), then run **Verify** again: a check that passes lifts it at once.
Evidence is applied only to the provider module it checked (the same file,
version, ABI and SHA-256): after an update of the GPU pack or the Engine, old
results judge nothing, and the provider is used until a Verify checks the new
module. A provider that has no results yet is used. Results of a device whose
evidence is no longer current (another GPU in the slot, another driver or
runtime) are not applied either.

A **Server Node** on the same machine reads the same evidence: it applies the
results the same way when it starts, `cyxwiz-server-daemon --doctor` prints
one line per provider check (a warning when the check was made with another
module than the node loads), and the node reports each check (family,
provider, result, reason, and the module's version and SHA-256) with its
verified routes when it registers. The provider modules and results are part
of the node's environment fingerprint. The central server does not choose
nodes by them.

## One training run per GPU

A training run on a GPU (a model graph's Train, cross-validation, or PPO)
holds that GPU for the whole run, across every Engine and tool you run on
the computer. A second run on the same GPU waits until the first ends and
says why: in the Console, on the Studio toolbar, on the Training or RL
Training Dashboard, and in cross-validation's progress line:

> Waiting for the GPU: another training run is using NVIDIA GeForce GTX 1050 Ti

Stop ends the wait (the run is cancelled). A run on the CPU, or on another
GPU (also a second card of the same model), does not wait. The same card is
one GPU whether a run reaches it through CUDA or OpenCL. Runs started under
another user account of the computer are not always seen. Many small runs
at once on one GPU are what strain a graphics driver, so the Engine never
stacks them.

## Without it

A CNN (any graph with Conv2D) trained on CUDA where the NVIDIA provider is
not installed does not stop half-way. Training starts on ArrayFire CPU
instead, and the Console says why:

> Conv2D cannot run on ArrayFire CUDA here: ArrayFire cannot compile
> its CUDA convolution kernel and the NVIDIA provider
> (cyxwiz.nvidia-cublas-cell) is not installed. Install the CUDA GPU pack, or
> choose ArrayFire OpenCL on this GPU in Preferences > Devices (faster than
> the CPU)

With the execution policy **Strict** or **Strict + path** in
Preferences the run does not start and shows the same reason.

ArrayFire OpenCL runs Conv2D on the same NVIDIA GPU without the NVIDIA
provider; it is slower than the provider and faster than the CPU. A build
with the OpenCL provider runs it there with that provider instead (see
[Conv2D on an OpenCL GPU](#conv2d-on-an-opencl-gpu)).

For diagnosis, `CYXWIZ_DISABLE_NEURAL_PROVIDERS=1` in the environment turns
every provider off for that Engine (each layer then runs on ArrayFire alone).
