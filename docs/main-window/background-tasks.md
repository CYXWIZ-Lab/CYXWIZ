---
title: Background tasks
description: The Background Tasks panel lists the Engine's running and recent background work, with progress, duration, Cancel and the last training run.
type: reference
area: general
audience: user
status: experimental
since: 1.0.8
owner: main-window
last_reviewed: 2026-11-27
related:
  - status-bar.md
  - console.md
  - viewport.md
  - ../concepts/compute-back-ends.md
redirect_from: []
---

Long work runs in the background so the window keeps answering: loading a
dataset, a pipeline run, a Studio Debugger run, a log export.
The **Background Tasks** panel lists that work.

## Open it

- **View > Panels > Tasks**, or **Tasks** in the tool sidebar.
- Click the task indicator at the right end of the
  [status bar](status-bar.md#tasks). It shows only while a task runs: a
  spinner and the number of running tasks. Hover it for each task's
  progress ("Click to view all tasks").

The panel opens as a tab in the bottom-left dock area, beside the Console.

## The last training run

When a training run has been recorded (in this session, or the last one
saved from an earlier session), the top of the panel shows **Current Training Run** (while it runs) or **Last Training
Run**:

| Line | Shows |
| --- | --- |
| **Status** | The run's state, for example `running` |
| **Requested** | The compute back end the run asked for, or **not recorded** |
| **Effective** | The back end it ran on, with the device name |
| **Policy** | The execution policy of the run |
| **Placement** | A short fingerprint of where each layer ran, and the number of entries |
| **Residency** | Whether the data stayed on the device, or **not recorded** |
| **Transfers** | Copies between the computer and the device: events and known bytes |
| **Syncs** | Waits for the device: events and known bytes |

See [Compute back ends](../concepts/compute-back-ends.md) for what the
back end, the policy and residency mean.

## The task list

- **Cancel All** asks every running or waiting task to stop.
- **Show Completed** (on by default) also lists the tasks that have ended.

The panel shows the ten most recent tasks: first **Active Tasks**, then,
with **Show Completed** on, **Recent Tasks**. With none it says **No
active tasks**. Each task shows:

- an icon for its state: waiting (clock), running (spinner), completed
  (tick), failed or cancelled (cross);
- its name and its latest status message;
- while it runs, a progress bar and a percentage;
- **Duration:** in milliseconds, seconds, or minutes and seconds;
- **x** (Cancel task) on a running or waiting task that can be cancelled;
- for a failed task, **Error:** and the reason.

A task stops at the next point where it checks for a cancel, so it can take
a moment to end. A task that cannot be cancelled has no **x**, and **Cancel
All** does not stop it.

## Related

- [Status bar](status-bar.md)
- [Console and logs](console.md)
- [Viewport](viewport.md)
