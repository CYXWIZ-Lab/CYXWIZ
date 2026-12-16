---
title: Monitor window and diagnostics
description: The Tools > Monitoring window (system, memory, loaded data, frames), Clear Caches, Free Unused Memory and the Tools > Diagnostics switches.
type: reference
area: general
audience: user
status: experimental
since: 1.0.8
owner: main-window
last_reviewed: 2026-11-25
related:
  - ../concepts/loaded-data.md
  - ../concepts/disk-caches.md
  - ../user-guide/training/studio-debugger.md
  - ../python/reference/system.md
redirect_from:
  - ../usage/monitoring.md
---

**Tools > Monitoring** opens one **Monitor** window with four tabs. Each
menu item opens it on its own tab:

| Tab | What it shows | Menu item |
| --- | --- | --- |
| System | The machine, the compute device and this Engine: CPU, memory, threads, with trends | **System** |
| Memory | The Engine's memory over time, and now / lowest / highest for each kind | **Memory** |
| Loaded data | Every dataset the Engine holds, in memory and on disk (see [Loaded data](../concepts/loaded-data.md)) | **Loaded Data** |
| Frames | Frame times and the windows they go to | **Frames** |

The same menu has **Performance Profiler** (opens the Studio Debugger's
Runtime view, where a training run spends its time), **Clear Caches...**
and **Free Unused Memory**. **Tools > Diagnostics** holds three switches,
described in [Diagnostics](#diagnostics).

Every figure is measured. A figure the system does not give reads **Not
available**, and a device whose driver does not report its free memory
reads **Not reported by this driver**. Nothing is estimated or filled in.

## How the readings are taken

A reader on its own thread takes one reading every **Sample every** seconds
(1 by default, 0.25 to 60) and keeps them for **Keep** (5 minutes, 15
minutes or 1 hour). It runs for as long as the Engine does, also while the
window is closed, so the history is already there when you open it.

**Save as my default** keeps the tab, the interval and the history length
for next time. The same three settings are in **Preferences > Tools**,
under **Monitoring** (**Sample every**, **Keep readings for**, **Opens
on**).

## System

Four cards:

- **CPU**: the share of all cores in use, and the number of cores.
- **Memory**: used and total main memory, and how much programs can still
  take ("free" counts memory the system would give up, as Task Manager's
  "available" does).
- **Compute device**: the device the Engine computes on, in three lines.
  - **Held by the Engine**: what the Engine's memory manager has allocated
    on the device, and how much of that is in use. The rest is kept for
    reuse.
  - **Device memory**: free and total for every program, as the driver
    reports it. NVIDIA cards answer through the NVIDIA management library
    (what `nvidia-smi` reads). Other drivers do not report the free part;
    the card then shows the total alone.
  - **Other programs**: the device's used memory less what the Engine holds
    (browsers, other training jobs, the desktop).

  With no graphics device in use the card reads **CPU only**.
- **This Engine**: the process's memory (its working set), its share of the
  machine's CPU, and its threads.

The meters turn amber from 70 % and red from 90 %.

Under the cards: **Free unused memory** and **Clear caches...** (the same
as the menu items, described next) and the **Open the run profiler** link,
which opens **Studio Debugger > Runtime** like **Performance Profiler**
(see [The Runtime Timeline](#the-runtime-timeline)).

## Free Unused Memory

Returns the device memory the Engine keeps for reuse to the driver, asks
Python to collect its garbage, and says what happened, for example:

> Freed 412 MB of device memory the Engine was holding but not using.
> Python collected 96 objects.

The Python count comes from the completed collection. A count of zero means
the collection ran and found no unreachable objects.

Memory in use stays: this does not make a running job smaller. It helps
when another program needs the device memory the Engine is only keeping.

## Clear Caches

Lists every cache with its size and what it holds; tick the ones to clear.
It opens at any time, also before the first training run. It is the same
set as **Preferences > Storage**: the temporary Parquet copies of large
files on this PC and, with a project open, the project's prepared data and
query results. Files that loaded data still reads are kept. See
[Disk caches](../concepts/disk-caches.md).

## Memory

One chart of five series, each with a checkbox:

| Series | What it is | Measured by |
| --- | --- | --- |
| Engine process | The whole process in main memory | The operating system |
| Device, allocated | Held on the compute device (in use plus kept for reuse) | ArrayFire's memory manager |
| Device, in use | The part of that in use by live arrays | ArrayFire's memory manager |
| Tables (Arrow) | Loaded tables | Arrow's memory pool |
| Tensors on the host | Tensors in main memory | The tensor allocator |

The table under it gives **Now**, **Lowest** and **Highest** over the kept
history. A reading that did not have a figure is left out of the chart and
the table; it is not drawn as zero.

**Export CSV...** asks where to save and writes one line per reading (an
unknown figure is an empty cell). **Clear history** starts the history
again.

While a training run owns the device, its own thread reports the device
figures, so they stay live during the run. When nobody has reported for a
few readings (the Engine minimised, for example), the device series has a
gap instead of a flat line.

## Frames

Two times, kept apart:

- **Whole frame**: what the screen shows. It includes waiting for the
  display and the pauses the Engine takes when idle, so 10 or 30 frames a
  second here does not mean the Engine is slow.
- **Building the interface**: the Engine's own work each frame, now, on
  average and at worst over the last 180 frames.

The table lists the windows drawn in this frame with their time, as
measured, and their running average. **Frame rate now** says which pace the
Engine is in: full speed, 30 frames a second (another window is in front),
10 frames a second (idle: no input for a second) or not drawing
(minimised). Training, and a running simulation, keep a focused Engine at
full speed.

Frames are recorded only while this tab is open or the overlay is on, and
the history starts again each time.

## Diagnostics

Three switches in **Tools > Diagnostics**. They are saved, so they are
still on after a restart, and are also in **Preferences > Tools**, under
**Diagnostics**.

| Switch | What it does |
| --- | --- |
| **Log Frame-rate Changes** | One log line each time the pace changes, for example `Frame rate: 10 frames a second (idle: no input for a second)` |
| **Log Every Python Command** | A log line when a command, script or run sent to Python starts and one when it ends, with its duration: `Python command took 3.2 ms: x = 1 + 1`. A command that never ends still shows its start |
| **Frame Time Overlay** | A small panel at the top right with the two frame times and the three costliest windows; its link opens Monitor > Frames |

## The Runtime Timeline

**Performance Profiler** opens **Studio Debugger > Runtime**. Its
**Timeline** shows the events of the last training run, one lane per
thread, on a time axis from the run's start. A run recorded before events
carried their time is drawn in order, without an axis, and the view says
so.

- **Zoom**: drag across the lanes to show that time range. The range is
  named beside the title (`3.590 s - 3.613 s of 3.48 s - 4.36 s`); **Whole
  run**, or a double-click, goes back. The axis marks get finer as you zoom
  in (down to thousandths of a millisecond).
- **Clusters**: short events of one thread that would be drawn on top of
  each other at this zoom merge into one grey bar marked with their count
  (`x84`). Hover it for what is inside (each stage, how many, time in all,
  the longest); click it to zoom into it.
- **Spans**: a long event that other events of its thread happened during
  (a validation pass and the steps inside it) is a thinner band along the
  lane's bottom, under them.
- **Colours**: Forward green, Backward lavender, batch and data blue,
  validation pink; a failed event red and a warning amber. Any other
  status, such as `device_resident` or `early_stopped`, keeps its stage's
  colour. A legend sits under the lanes.
- The trace keeps the 200 most recent events, and every one is drawn. Hover
  a bar for its stage, thread, epoch and batch, duration, end time, status
  and message; click it to show it in **Selected Runtime Event** below.

A dense model trained on the fused fast path records no per-batch events,
so its Timeline shows only the run's setup events. More on the debugger in
[The Studio Debugger](../user-guide/training/studio-debugger.md).

## From Python

`pycyxwiz.system` gives the Engine's memory figures to scripts:

```python
import pycyxwiz as cx
s = cx.system

cx.initialize()
s.device_memory_held()            # {'known': True, 'allocated_bytes': 0, 'in_use_bytes': 0, 'buffers': 0, 'buffers_in_use': 0}
batch = cx.Tensor.random([4096, 1024], seed=1)
s.device_memory_held()            # allocated 16 MB, in use 16 MB, 1 buffer
del batch
s.device_memory_held()            # allocated 16 MB, in use 0: kept for reuse
s.release_unused_device_memory()  # {'ran': True, 'allocated_before': 16777216, 'allocated_after': 0, 'freed_bytes': 16777216}
s.device_memory_free()            # {'known': True, 'total_bytes': ..., 'free_bytes': ..., 'source': 'NVIDIA management library'}
s.host_tensor_bytes(), s.host_tensor_peak_bytes()
s.reset_host_tensor_peak()
```

`device_memory_free(hardware_uuid="")` takes a device's
`DeviceInfo.hardware_uuid`; without one it answers for the machine's only
card. When the driver does not report, `known` is False and `source` says
"Not reported by this driver". For the machine's CPU and main memory use
`psutil`; the Monitor window's own figures agree with it.

The example `examples/python/system_memory.py` runs these and prints one
line per step. The full list is in
[pycyxwiz.system](../python/reference/system.md).

## From C++ (plugin SDK)

`cyxwiz/device_memory.h` has `ReadDeviceMemoryHeld`,
`LastDeviceMemoryHeld` (the last reading, for a watcher thread: no device
call), `ReadDeviceMemoryFree` and `FreeUnusedDeviceMemory`, which answers
what it gave back (`ReleaseUnusedDeviceMemory` in `cyxwiz.h` is the same
call without the answer).

## Related

- [Loaded data](../concepts/loaded-data.md)
- [Disk caches](../concepts/disk-caches.md)
- [The Studio Debugger](../user-guide/training/studio-debugger.md)
- [pycyxwiz.system](../python/reference/system.md)
