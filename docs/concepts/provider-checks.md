---
title: Verify checks the GPU providers
description: What Verify in Preferences > Devices checks on each GPU provider, what the GPU provider line shows, and what the Engine does with a provider that failed its check.
type: explanation
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-15
related:
  - gpu-providers.md
  - expected-compute-path.md
  - ../main-window/devices.md
  - ../install/gpu-packs.md
  - ../reference/compute-paths-by-device.md
---

**Verify** in **Preferences > Devices** runs the device's operations in a
separate process. On a GPU, when every one of them has passed, the same
process then checks each provider the Engine expects on that device (the
NVIDIA one on CUDA, the OpenCL one on OpenCL, the oneAPI kernel library on
oneAPI; never on the CPU). Each entry of
[What runs on my hardware](../reference/compute-paths-by-device.md) that
names a provider is checked once.

## What each check does

1. The device probe: the provider doubles 1024 numbers, and the result must
   be exact.
2. The provider must take the entry's reference request (for example an
   LSTM of batch 32, 64 steps, 128 units, or attention of 8 heads over 256
   positions; on oneAPI attention over 1,024 positions, the provider's
   floor).
3. A small sample runs through the same code a run uses (the layer, the
   fused network, the joint Adam step, PPO's sampling, loss and advantages),
   and the provider must be the one that computed it.
4. The same sample is computed again on ArrayFire's CPU backend, and the two
   must agree within 1e-4 of the result's largest value.

Each check ends as **verified**, **failed** (the step that failed and why),
**timed out**, **crashed**, **absent** (no provider serves the device, with
the reason from
[When a provider is missing](gpu-providers.md#when-a-provider-is-missing))
or **not checked** (for example when an earlier check ended the process).
A check that fails, hangs or crashes is the provider's: the device stays
verified, and an install of a GPU pack is neither refused nor rolled back
for it.

The results are saved with the device's verification evidence (in the
`compute/` folder of [your user files](../reference/user-files.md)), with the
provider module checked: its file, version, ABI and SHA-256. An evidence file
saved by an earlier Engine has no provider results and loads as before.

## How large a network the fused kernels speed up

When the check of the reinforcement learning networks (the provider's
fused small-network kernels) passes, the same process then times them
beside ArrayFire on the same GPU. It times a training step's calls (the
forward, kept, then the backward, waited for once as a training step waits)
of one network at four sizes, about 2,000,000, 8,000,000, 16,000,000 and
32,000,000 rows x weights (the rows times the inputs x units of the
network's layers), and finds the size where the fused kernels stop being
faster. This takes under a second a GPU. The fused kernels' time grows
with the size while ArrayFire's stays nearly flat, so a faster GPU moves
that size up. ArrayFire's time follows the CPU's speed, so the figure is for
the PC as it was when Verify ran: on one GTX 1050 Ti it was about 15,500,000
in one session and about 7,700,000 in another where the CPU ran faster. Run
Verify again after a change to the PC's speed, such as a power plan or a
repair.

On CUDA the Engine uses the figure on that GPU for the sizes it sends to the
fused kernels: a model's chains of Dense layers and the reinforcement
learning networks (see
[Sizes a provider leaves to ArrayFire](gpu-providers.md#sizes-a-provider-leaves-to-arrayfire)).
Each scales the figure to its own kind of run, measured against whole
training runs. Compile, the run and the run's record say which figure they
used, for example:

```text
On NVIDIA GeForce GTX 1050 Ti, the fused small-network kernels are faster up to 20,100,000 rows x weights (measured by Verify on 2026-12-11)
```

Until Verify has timed the GPU, or when the saved figure is for another
provider module or a route whose evidence is no longer current, they use a
reference figure measured on a GTX 1050 Ti, and say so:

```text
The fused small-network kernels are faster up to 20,000,000 rows x weights (a reference figure from a GTX 1050 Ti; Verify measures your GPU)
```

This is speed, not memory: a network above the figure still trains, on
ArrayFire, which is faster for it, and Strict + path does not refuse it. The
timing never changes the check's result. On OpenCL the provider declines
calls above its own ceiling, so only the sizes it takes are timed there, and
the figure is saved but not used yet.

## What Preferences > Devices shows

Each GPU route row has one **GPU provider** line under its summary: the
provider's name and short version (for example *NVIDIA provider 0.8.0* or
*OpenCL provider 0.9.0 (experimental)*), a status word, and one more line. A
processor route, also OpenCL on a processor, has no provider line. The line
names what the provider runs, never the individual checks:

| Status | What the line says |
| --- | --- |
| **verified** | What the provider runs on this device, for example *Runs recurrent layers, attention and PPO on this device.* PPO's sampling, loss and advantages read *PPO* together when the provider runs all three, and are named one by one (*PPO advantages*) when it runs only some. |
| **failed its check**, **timed out** or **crashed** | What went wrong (for example *Attention gave a wrong result (largest difference 0.31, limit 0.0001).*), which operations the provider is left out for on this device (after a wrong result, the failed operations only, and its other operations still run on it; after a timeout or a crash, every operation) and that ArrayFire runs those instead, which is slower, and the fix: update the GPU pack, then Verify again. The route stays verified and ready for training, with a **Provider failed** badge. |
| **not checked yet** | The route was verified before provider checks existed. Verify again to check the provider; until then it is used as before. |
| **checked when you verify the route** | The route is not verified yet. |
| **not installed** | No provider serves the device, and ArrayFire runs every layer there. This is not a warning. |
| **checked with another module** | The saved check was made with another provider module than the one loaded now (after an update). Verify again to check this one; until then it is used as before. |

**Details** adds a **GPU provider** block: the provider's id and status
(shipped or experimental), the result, the module file, its version and ABI,
a short SHA-256, what it was built for (the toolkit versions from the
module), when the checks ran and how long they took. Below it, one row per
check: what it runs (device access, recurrent layers, attention, Conv2D, RL
networks, Adam, PPO's sampling, loss and advantages), the result, the
largest difference from ArrayFire's CPU backend, and the check's time. Hover
a result that did not verify for why.

While Verify runs, the progress line under **Verify all** and the route's
row say which check runs, for example *Checking the NVIDIA provider:
attention (3 of 9). The 23 operations passed.* The hovers of **Verify**,
**Verify again** and **Verify all** say that Verify also checks the provider.

The installer's **Verification** tab shows the same provider lines and
Details from the saved evidence. It reads the evidence only: whether the
Engine left a provider out is decided when the Engine starts.

## When a provider failed its check

The Engine uses the results when it starts and after each Verify that saves
new evidence (once no run is training; a run that is going keeps the
providers it started with). A provider whose check **failed**, **timed out**
or **crashed** on a device is left out on that device: ArrayFire computes
what it would have, on the same device. How much is left out depends on
what failed. A check that **failed** (wrong numbers) in one operation
leaves the provider out for that operation only (attention, say, or the
fused small networks), and the operations whose checks passed still run on
it. A check that **timed out** or **crashed**, or a failed device probe,
leaves it out for every operation on that device, since the driver itself
is in doubt. Another device keeps it, also one of the same family.

What you see:

- **Console** (and the Engine log): one line naming the provider, the
  device, the check that failed and why, with `provider_failed_verification`,
  and one line saying what the Engine applied.
- **Preferences > Devices**: the route's provider line says what failed and
  the fix, with a **Provider failed** badge (see
  [What Preferences > Devices shows](#what-preferences--devices-shows)).
- **Compile**: the layer's row says *No native provider runs it:* with
  *NVIDIA provider failed its check on this device. Preferences > Devices
  shows what failed and the fix; Verify again there once it is fixed.* (or
  the OpenCL or oneAPI provider).
- **Strict + path**: a run that expects the provider is refused before it
  starts, with the same words (see
  [The expected compute path](expected-compute-path.md)).
- **Training Dashboard**: the run's **Expected path** row ends with the same
  words.
- **The run's trace** (Studio Debugger): the operations ArrayFire ran in its
  place, with the same reason.

To use the provider again, fix the cause (often the GPU driver or the GPU
pack), then run **Verify** again: a check that passes lifts it at once.
Evidence is applied only to the provider module it checked (the same file,
version, ABI and SHA-256): after an update of the GPU pack or the Engine,
old results judge nothing, and the provider is used until a Verify checks
the new module. A provider that has no results yet is used. Results of a
device whose evidence is no longer current (another GPU in the slot, another
driver or runtime) are not applied either.

## On a Server Node

A **Server Node** on the same machine reads the same evidence: it applies
the results the same way when it starts, `cyxwiz-server-daemon --doctor`
prints one line per provider check (a warning when the check was made with
another module than the node loads), and the node reports each check
(family, provider, result, reason, and the module's version and SHA-256)
with its verified routes when it registers. The provider modules and results
are part of the node's environment fingerprint. The central server does not
choose nodes by them.

## Related

- [What runs where on a GPU](gpu-providers.md)
- [Devices](../main-window/devices.md)
- [Add a GPU pack and verify it](../install/gpu-packs.md)
