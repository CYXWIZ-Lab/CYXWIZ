---
title: Devices
description: "The Preferences > Devices page: the backend in use, the execution policy, installed packs and their actions, the compute devices and selection errors."
type: reference
area: general
audience: user
status: experimental
since: 1.0.7
owner: main-window
last_reviewed: 2026-12-06
related:
  - preferences.md
  - viewport.md
  - ../install/gpu-packs.md
  - ../install/update-and-uninstall.md
  - ../concepts/compute-back-ends.md
  - ../concepts/expected-compute-path.md
  - ../concepts/provider-checks.md
redirect_from: []
---

**File > Preferences... > Devices** chooses where training computes. From
top to bottom it holds the backend in use, the execution policy,
**Installed packs**, **Compute devices** and **Refresh devices**. To add a
GPU pack and verify it step by step, see
[Add a GPU pack and verify it](../install/gpu-packs.md).

While a training run or a playing policy holds the device, the page says
so and its device and policy changes are greyed out until it ends.

On Windows, the Engine disables ArrayFire's optional Forge windows by
default to reduce device discovery time. The Studio interface and plots
use their own renderer. If a plugin needs ArrayFire graphics, leave
`AF_DISABLE_GRAPHICS` unset and set `CYXWIZ_ENABLE_ARRAYFIRE_GRAPHICS=1`
before launching the Engine. The Engine preserves any existing
`AF_DISABLE_GRAPHICS` value. ArrayFire 3.10 treats even `0` as disabled.
Importing PyCyxWiz in another application leaves its graphics policy unchanged.

## The backend line

The first line says which ArrayFire backend computes, and where that
answer comes from:

| Label | When | Shows |
| --- | --- | --- |
| **Current Training Backend:** | A training run is going | The run's backend and device, for example `arrayfire_cuda device 0 - <name>` |
| **Last Training Backend:** | A run has been recorded and none is going | The same, for the last run |
| **Currently Active Backend:** | No run is recorded | The Engine process's device: **CPU**, **CUDA (NVIDIA)**, **OpenCL** or **oneAPI**; **Not Set (using default)** when no device is chosen yet; **Unable to query** when the question failed |

For a recorded run, grey lines under it give **Requested:** (what the run
asked for), **Execution preflight:**, **Requested verification:** and
**Effective verification:** (**Passed**, **Failed** or **No evidence**),
**Selection fallback: Applied to ArrayFire CPU** when the run fell back,
and **Placement:** with its number of entries. The run's own device is the
true answer: each run binds its device on its own thread.

## Execution Policy

- **Current run** or **Last run**: the policy that run used.
- **Next runs**: how far a training run may stray from the device you
  chose. One setting with three levels, saved for this computer and used by
  every later run (a model graph's Train, Run Test, reinforcement learning,
  policy playback), also by the Server Node on the same computer. The
  control is disabled while a run trains.

| Level | What it does |
| --- | --- |
| **Compatibility** (the default) | A run may finish on ArrayFire's CPU backend when the selected GPU is not verified. It runs stages the placement plan does not put on the device, and dumps the first batch's debug samples. |
| **Strict** | A run stays on the selected device: no ArrayFire CPU recovery, and it is refused before training if any stage is not placed on the device. A provider that fails stops the run. |
| **Strict + path** | Strict, and the run must take the compute path expected on the device: it is refused before training when a part that should run on a GPU provider would run on ArrayFire instead, with the reason and what to do. For benchmarks and tests. A request the provider declines during the run does not stop it; the run's compute path says so at the end. |

Hover the control for a one-line summary of each level; the line under it
describes the level that is chosen. See
[The CPU fallback and the execution policy](../concepts/compute-back-ends.md#the-cpu-fallback-and-the-execution-policy),
[The expected compute path and Strict + path](../concepts/expected-compute-path.md)
and the table [What runs on my hardware](../reference/compute-paths-by-device.md).

An Engine older than 1.0.8 reads Strict + path as Strict (it calls it Strict
residency). When it saves a device or policy choice of its own, the level
becomes Strict.

## Installed packs

A table of the backend packs of this install: name and size, pack id,
state (**Active**, **Next launch**, **Update available**, **Available**),
catalog support, and whether its routes are verified. **Details** shows the
pack id, download size, licence, provider requirement and local
verification. In a development build the section says "Development
runtime: signed backend-pack installation and maintenance are unavailable."

Each row's **Actions** menu:

| Item | What it does |
| --- | --- |
| **Verify this pack's routes** | Runs the verification for this pack's routes only, as **Verify all** does for every route |
| **Install...** | Opens the CyxWiz Installer with this pack selected |
| **Update...** | Opens the CyxWiz Installer with this pack selected, to install the newer signed pack |
| **Repair...** | Asks **Repair backend pack after exit?**: the pack is replaced, its routes verified, and it is turned on again only if they pass |
| **Remove...** | Asks **Remove backend pack after exit?** |

A greyed-out item says why when you hover it. **Repair...** and **Remove...**
are queued: **Queue for Exit** in **Confirm Backend Maintenance** records
the action, and **Exit and Apply** closes the Engine so the action is
applied before the next start. The device choice does not change. See
[Update or uninstall](../install/update-and-uninstall.md), which also
covers **Roll back runtime** and **Open CyxWiz Installer...**. **Refresh
signed catalog** reads the signed pack list again.

## Compute devices

Each physical device is a card that lists its routes with their status,
**Verify all** and **Cancel verification**, and the **Latest verification
result** with **Use fastest route**. These are described in
[Verify the GPU in the Engine](../install/gpu-packs.md#verify-the-gpu-in-the-engine).

Selecting a route makes it the **Candidate:**. **Use this device** checks
it, then uses it; **Keep the current one** drops the candidate.

A GPU route's row also has a **GPU provider** line: the provider, its
version and whether its check passed. **Verify** and **Verify again** check
the provider too. See
[Verify checks the GPU providers](../concepts/provider-checks.md#what-preferences--devices-shows)
for each status and the provider's **Details**.

### Compute Route Warning

Choosing a oneAPI route that is not authorized for normal training opens
**Compute Route Warning**: "This compute route is not authorized for normal
training.", the **Compatibility result** (pack, device enumeration,
evidence, what was observed and the advised action) and whether the route
failed its verification or a policy blocks it. **Select ArrayFire CPU**
makes the CPU route the candidate instead; **Cancel** keeps the selection
as it was.

### Device Selection Failed

When **Use this device** fails, **Device Selection Failed** says
**Selection was not changed** and gives the reason, as a stage and a cause
(for example `stage=inventory reason=Selected candidate is unavailable`).
Under **Matrix-passed alternatives**, each **Select <backend> / <device>**
button makes a route that passed verification the candidate ("The
alternative remains a candidate until Use this device."). **Close** closes
the dialog. The device in use does not change.

## Refresh devices

**Refresh devices**, at the bottom, asks ArrayFire for the devices again,
for example after you install a driver. While a run holds a device the list
waits until it ends.

## Related

- [Preferences](preferences.md)
- [Viewport](viewport.md)
- [Add a GPU pack and verify it](../install/gpu-packs.md)
- [Update or uninstall](../install/update-and-uninstall.md)
- [Verify checks the GPU providers](../concepts/provider-checks.md)
- [The expected compute path and Strict + path](../concepts/expected-compute-path.md)

- [Compute back ends](../concepts/compute-back-ends.md)
