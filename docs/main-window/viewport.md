---
title: Viewport
description: The Engine's Viewport panel shows the Engine version, the compute device in use or used by the last run, every device found, and a training summary.
type: reference
area: general
audience: user
status: experimental
since: 1.0.8
owner: main-window
last_reviewed: 2026-11-27
related:
  - devices.md
  - background-tasks.md
  - training-dashboard.md
  - ../concepts/compute-back-ends.md
redirect_from: []
---

The **Viewport** panel is a read-only summary of the compute side of the
Engine: which device runs training, which devices exist, and how the latest
run is doing. It is not the 3D view of a simulation plugin, which has its
own window.

Open it with **View > Panels > Viewport** or the cube icon in the tool
sidebar. It is shown by default, as a tab beside the **Console**.

## System Information

**Engine version**: the version of this Engine.

## Active Compute Runtime

A coloured line names the device and where the answer comes from:

- **ACTIVE RUN** or **LAST RUN** when a training run has been recorded:
  the Engine shows the device that run used. Each run picks its device on
  its own thread, so this is the true answer, not the window's own device.
- **ACTIVE** when no run is recorded: the device the Engine process uses
  now.
- "ArrayFire runtime device is unavailable" when neither is known.

The table under it:

| Row | Shows |
| --- | --- |
| **Source** | **Current training trace**, **Last training trace** or **Process runtime** |
| **Requested backend**, **Effective backend** (or **Backend**) | What the run asked for and what it ran on, for example `arrayfire_cuda` |
| **Device** | The device's name |
| **Execution**, **Preflight** | Whether the run's device check passed (**Validated** or **Not validated**) and its last stage |
| **Selection fallback** | **Applied to ArrayFire CPU** when the requested route was replaced by the CPU |
| **Requested verification**, **Effective verification** | **Passed**, **Failed** or **No evidence**: the route's result from **Verify all** |
| **Qualification evidence**, **Identity**, **Physical identity** | Which verification record applies, and how surely the device was identified |
| **Device kind**, **Provider**, **Driver**, **Metadata** | What the driver reports about the device, or **Unknown** |
| **Route verification**, **Training authorization** | (No run recorded) whether this route passed verification and may train |
| **Device ID**, **Total memory** | The device's number in its back end, and its memory in GB, or **Unknown** |
| **Placement**, **Placement entries**, **Run policy** | (Run recorded) where the layers ran, and the run's execution policy |
| **Next policy** | The execution policy the next run uses; **(default)** when you have not chosen one |
| **Next backend**, **Next device**, **Next device ID** | The device chosen in **Preferences > Devices** for the next run, when one is queued |

### Available Devices

**Available Devices (n)** lists every device found, one line each: the
name, `[back end:id]`, its kind, identity and provider, and badges:

- **Verification passed**, **Verification failed** or **No verification
  evidence**; hover for the evidence and the training authorization;
- **Training ready** or **Diagnostic only**, for a route that passed;
- **Active run**, **Last run** or **Active** on the device in use;
- **Next run** on the device chosen for the next run;
- **Fallback label**, **Evidence identity** or **Metadata limited** when
  the driver gave no usable name or details.

**Refresh** ("Re-enumerate available devices; queued selection is applied
at training start") looks for devices again. While a run holds a device,
the list waits until it ends.

The note under the list repeats the rule: the training trace gives the
run's device when a run exists, the process runtime only when none does,
and the Preferences choice shows as **Next run** and applies when training
starts. To change the device, use [Devices](devices.md).

## Training Summary

From the [Training Dashboard](training-dashboard.md):

- **Status:** **Preparing**, **Training**, **Preparation failed** or
  **Last run**, with the run's message;
- the epoch (**Executed epochs: n / m** after a stop, **Stopped during
  epoch n**) and **Batch: n / m**;
- a table of **Loss** and **Accuracy** for **Train** and **Validation**
  (`--` when there is no value), then any custom metrics;
- **Throughput** in samples a second, **Run time**, the restored checkpoint
  epoch and step, the active model's provenance and checkpoint;
- **Metric samples**: how many points the dashboard holds.

With no run it says **No active or completed training run**.

**Engine status:** at the bottom reads **Preparing**, **Training** or
**Ready**.

## Related

- [Devices](devices.md)
- [Background tasks](background-tasks.md)
- [Training Dashboard](training-dashboard.md)
- [Compute back ends](../concepts/compute-back-ends.md)
