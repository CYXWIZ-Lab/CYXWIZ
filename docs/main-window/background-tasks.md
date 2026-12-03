---
title: Background tasks
description: The Background Tasks panel lists the Engine's running and finished background work, with progress, duration, Cancel and the last training run.
type: reference
area: general
audience: user
status: experimental
since: 1.0.8
owner: main-window
last_reviewed: 2026-12-03
related:
  - status-bar.md
  - console.md
  - viewport.md
  - ../concepts/compute-back-ends.md
redirect_from:
  - ../usage/background_tasks.md
---

Long work runs off the screen's thread so the Engine stays responsive:
loading a dataset, profiling, sorting a big table, building a cache, a
pipeline run, a Studio Debugger run, a training launch. **Background Tasks**
lists that work while it runs and keeps the last tasks that finished.

## Open it

- **Background Tasks** (hourglass) in the tool sidebar.
- **View > Panels**, under *Training*: **Background Tasks**.
- Click **N tasks running** at the right end of the
  [status bar](status-bar.md#tasks). It shows only while a task runs: a
  spinner and the number of running tasks. Hover it for each task's
  progress ("Click to open Background Tasks").

Other windows that start such work say "Background Tasks shows it".

## What it shows

- **The summary** at the top: how many tasks run and how many finished ones
  the Engine holds (it keeps the last 100 of this session), for example
  *1 running, 2 finished*.
- **The last training run**, in one line: its outcome (*finished*, *stopped
  early*, *stopped*, *cancelled*, *failed*, or *Training now*), where it ran (*on CUDA,
  NVIDIA GeForce GTX 1050 Ti*) and when it ended. **Open in Training
  Dashboard** opens that window; the run's placement, residency, transfers
  and synchronisations are under **Run details > Where it ran** there. A run
  saved as running while nothing trains in this Engine reads *no end
  recorded* (it ended without a record, or runs in another Engine).
- **Running**: the tasks in the order they were started (a task waiting for
  a worker is listed in its place). Each shows its name, its latest
  message, a progress bar with the percentage and the time so far, and a
  cancel button when the task can stop. A task that waits for a worker says
  *waiting to start*. With nothing running the list says so.
- **Finished**: the last 20, newest first, each with its message, how long
  it took (*took 12.6 s*, *cancelled after 2.5 s*) and the time it ended. A
  failed task says why in the failure colour. When the Engine holds more
  than 20, the heading says *last 20 of 57*.

See [Compute back ends](../concepts/compute-back-ends.md) for what the
back end, the policy and residency of a run mean.

## Controls

| Control | What it does |
| --- | --- |
| **Show finished** | Shows or hides the finished list for this session. Hidden, the window says how many are hidden. Your default is in **Preferences > Tools > Background Tasks**. |
| **Cancel all** | Asks every task that can stop to stop. Off, with the reason on hover, when nothing running can be cancelled. |
| **x** on a row | Cancels that one task (hover: *Cancel <task>*). |
| **Open in Training Dashboard** | Opens the Training Dashboard (its Run details show where the run ran). |

Cancelling is cooperative: a task stops at its next check, so it can take a
moment to end. A task that cannot be cancelled has no **x**, and **Cancel
all** does not stop it.

## Related

- [Status bar](status-bar.md)
- [Training Dashboard](training-dashboard.md)
- [Console and logs](console.md)
