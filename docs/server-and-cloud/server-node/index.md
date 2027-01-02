---
title: Server node
description: What a CyxWiz server node is, its daemon, window and commands, and the pages that set one up and run it.
type: landing
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.7
owner: server-and-cloud
last_reviewed: 2026-12-30
related:
  - install.md
  - run-a-server-node.md
  - start-with-the-computer.md
  - sign-in.md
  - settings.md
  - ../security.md
---

A server node lends a machine's compute to CyxWiz. It registers with the
central server under your account; a user who reserves it in the Engine then
sends training jobs straight to it, peer to peer. A node can also
[serve your own models](serve-models.md) to programs on its computer.

> **Experimental.** Server nodes are not in the release packages: you build
> them from source. Their network services are not all authenticated, and on
> Linux and macOS jobs run without a sandbox. Read [Security notes](../security.md) before
> you open a node's ports to anyone.

## Three programs

| Program | What it does |
| --- | --- |
| `cyxwiz-server-daemon` | The node itself: runs jobs, talks to the central server and to the Engine, serves deployed models. Runs without a window. |
| `cyxwiz-server-gui` | The window you use to sign in, choose what to lend, and watch jobs. It asks the daemon over a local connection (`localhost:50054`), and can start it. Closing the window does not end the node. |
| `cyxwiz-node` | The same without a window: commands for a terminal and for scripts. See [Server node commands](commands.md). |

Two more files lie beside them, and you never start them yourself. Keep them
there:

- `cyxwiz-node-job` trains one job. The daemon starts it for each training job and
  ends it with the job, so you see one more program in the Task Manager for each
  job that trains. See [How a reserved job runs](run-a-server-node.md#how-a-reserved-job-runs).
- `cyxwiz-node-starter` (Windows) starts the daemon without a window when you
  sign in.

One daemon runs per machine. A second one refuses to start because the
first already owns the node's ports.

## The path to a running node

```mermaid
flowchart LR
    A[Build] --> B[--doctor]
    B --> C[Start the daemon]
    C --> D[Sign in]
    D --> E[Devices: Apply]
    E --> F[Listed for reservation]
```

1. **Build** the node's programs. [Build and install a server node](install.md)
2. **Check the machine** with `--doctor`, then start the daemon.
   [Run a server node](run-a-server-node.md)
3. **Sign in** in the window with your CyxWiz account, or with
   `cyxwiz-node sign-in`. [Sign in](sign-in.md)
4. **Choose what to lend** on the **Devices** page and click **Apply**, or
   use `cyxwiz-node lend`. The node registers and starts its heartbeat.

## Pages

- [Server node quick start](quick-start.md): lend a machine and train a first graph on it
- [Build and install a server node](install.md)
- [Run a server node](run-a-server-node.md)
- [Start the server node with the computer](start-with-the-computer.md)
- [Server node commands](commands.md)
- [Sign in to a server node](sign-in.md)
- [Server node settings](settings.md)
- [Serve your models from a server node](serve-models.md)
- [Server node HTTP API](http-api.md)
- [Datasets from CyxCloud on a node](cloud-datasets.md)
- [Temperature and power on macOS](macos-sensors.md)
- [Ports](../ports.md) and [Security notes](../security.md)
