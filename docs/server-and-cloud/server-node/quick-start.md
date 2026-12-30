---
title: Server node quick start
description: Lend a machine as a server node and train a first graph on it from the Engine, start to finish.
type: tutorial
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.8
owner: server-and-cloud
last_reviewed: 2026-12-27
related:
  - index.md
  - install.md
  - run-a-server-node.md
  - ../../distributed-training/run-a-remote-job.md
  - ../security.md
---

A server node lends a machine's CPU or GPU to CyxWiz. It registers with the
central server under your account. You reserve it in the Engine, send it a
graph, and it trains the graph and sends the results back. Use one when
another machine has a better GPU, more memory, or time to spare.

In this tutorial you build a node, put it online, and train the small
example graph `examples/server-node/blobs_remote.cyxgraph` on it.

> **Experimental. Use only machines and networks you control.** A server
> node accepts some jobs without checking who sent them, and it runs every
> job inside its own process with no sandbox. Do not open its ports to the
> internet. Read [Security notes](../security.md) first.

**You need:**

- One machine, or two: the node and the Engine can share one. With two, the
  Engine's machine must reach the node's port 50052.
- On the node machine: a clone of the repository with the build
  requirements in [INSTALL.md](../../../INSTALL.md) (the release packages
  contain the Engine only).
- On the machine you train from: the CyxWiz Engine 1.0.8 or later and the
  repository's `examples/` folder, which holds
  [examples/server-node](../../../examples/server-node/README.md).
- The [server address](../server-address.md) of a server side you can use
  (`<central-server-address>` below), its P2P secret from whoever runs it,
  and a CyxWiz account on it.

About 15 minutes of reading, plus the build.

## 1. Build the node

1. On the node machine, open a terminal at the repository root.
2. Build the node's programs:

   ```powershell
   .\build.bat --server-node -j 8
   ```

   ```bash
   ./build.sh --server-node -j 8
   ```

You see **Build Summary** with the paths of `cyxwiz-server-daemon` and
`cyxwiz-server-gui`: in `build/windows-release/bin/Release/` on Windows,
`build/linux-release/bin/` or `build/macos-release/bin/` elsewhere. Details
are in [Build and install a server node](install.md).

## 2. Give the node its settings

1. Go to the folder that holds the programs, make a `config` folder, and
   copy the example config into it. On Windows:

   ```powershell
   cd build\windows-release\bin\Release
   New-Item -ItemType Directory -Force config
   Copy-Item ..\..\..\..\examples\server-node\server_config.yaml config\
   ```

   On Linux:

   ```bash
   cd build/linux-release/bin
   mkdir -p config
   cp ../../../examples/server-node/server_config.yaml config/
   ```

2. Open `config/server_config.yaml` and replace `<central-server-address>`
   with your server address.
3. Save the P2P secret next to it, readable by your user only:

   ```powershell
   Set-Content -NoNewline -Path config\p2p.secret -Value '<P2P secret>'
   ```

   ```bash
   printf '%s' '<P2P secret>' > config/p2p.secret && chmod 600 config/p2p.secret
   ```

Both programs read `./config/server_config.yaml` first, so start them from
this folder. Every key is on [Server node settings](settings.md).

## 3. Check the machine and start the daemon

1. Run the check:

   ```powershell
   .\cyxwiz-server-daemon.exe --doctor
   ```

   Each check prints **OK**, **WARN** or **FAIL**. A FAIL on **Verified
   routes** means the devices are not checked yet: step 3 does that.
2. Start the daemon:

   ```powershell
   .\cyxwiz-server-daemon.exe
   ```

   On Linux and macOS, run `./cyxwiz-server-daemon`. The log says
   "P2P secret read from ...", then "Server Daemon is ready!" with the address
   of each service, and "Press Ctrl+C to shutdown".
   Leave this terminal open.
3. In a second terminal in the same folder, check the devices, once on a new
   machine:

   ```powershell
   .\cyxwiz-node.exe check-devices
   ```

   Each device trains small tests, and the results are compared with known
   answers; then its speed is measured. It takes some minutes and ends with
   the list of devices. You can lend those that say **Checked**.

If the daemon exits, the reason is in its last lines; the common ones are in
[Run a server node](run-a-server-node.md#if-something-goes-wrong).

## 4. Sign in and lend the machine

Without a desktop, run `cyxwiz-node sign-in`, enter the code that it shows on
the website and allow the machine; then run `cyxwiz-node lend gpu`
(or `lend cpu`). See [Server node commands](commands.md). With one:

1. In the second terminal, start the window: `.\cyxwiz-server-gui.exe` (or
   `./cyxwiz-server-gui`).
2. Check that the line under **Sign in** names your server, and click
   **Sign in**. The website opens, and the window shows a code.
3. Enter the code on the website and click **Allow**. A few seconds later the
   window shows the node, and your account on the website lists the machine
   under **Devices**.
4. Click **Choose what you lend**. On **Devices**, tick **Lend it** for a
   device, type the memory or the threads for jobs, and click **Apply**.

The node registers with the central server and starts its heartbeat. It is
now listed for reservation. See [Sign in to a server node](sign-in.md) for
every message.

## 5. Open the example graph in the Engine

On the machine you train from:

1. Choose **File > Preferences...**, open **Servers**, type your server
   address in **Server address** and click **Use this server**. **What the
   Engine connects to** shows whether central and sign-in answer.
2. Sign in: click **Sign in** at the top-right corner of the menu bar and
   choose **Sign in...**.
3. On the Studio bar, click the graph's button and choose **Load...**. Pick
   `examples/server-node/blobs_remote.cyxgraph`. Keep it inside `examples/`,
   so its Data Input finds `examples/datasets/`.
4. Double-click the **Metric blobs** node and click **Apply**. It loads
   `examples/datasets/metric_blobs.csv`: 480 rows, 8 number columns and the
   label `class`.
5. Press **F7**. The compile report should read **Ready to train**. Close
   it.

A remote job needs every Data Input applied in this session. The graph has
no data preparation step, which a node would refuse; see
[Limits](../../distributed-training/limits.md#graphs).

## 6. Reserve the node and train

1. Choose **Deploy > Connect to Server...**. The **Server Connection**
   window opens.
2. Under **Connection Settings**, click **Connect**.
3. In **Available Compute Nodes**, click your node. Its **Device** and
   **VRAM** match the machine you lent; **Refresh** reloads the list if it
   is not there yet.
4. In its card, drag **How long** to the left end (**10 min**, the
   shortest; it starts at 1 hour), and set **Epochs** to `20` and **Batch
   size** to `32`. The quote shows a price, but payments are not
   live: nothing is charged.
5. Click **Reserve for 10 min**. The reservation card shows **Time left**.
6. Under **Training on the node**, click **Connect to node**. The card reads
   **Connected to node**.
7. Read **Will this job fit?**, then click **Start training**.

The Engine sends the graph and the table. The **P2P Training** panel opens
and shows the job's progress, metrics and log. On the node, the daemon log
says "[RESERVATION] Starting training job #1 within reservation", and
"Graph training job: loaded '...' (480 rows)" once the table has arrived.
When the job ends, the window reads "Job finished: ready for the next one".

## 7. Keep the model

1. In the **P2P Training** panel, type a file path in **Save to:**.
2. Click **Export**.

The Engine downloads the trained model from the node as a `.cyxmodel` file.
More on the panel and on extending a reservation is in
[Run a remote job](../../distributed-training/run-a-remote-job.md).

## Clean up

1. In the **Server Connection** window, click **Leave node** and confirm.
   The reservation's clock keeps running until its end time.
2. On the node, press **Ctrl+C** in the daemon's terminal. The log ends with
   "Server Daemon shutdown complete". Close the window.
3. Optional: delete the Engine's copy of the table it sent, under the
   project's `.cyxwiz/remote-datasets/` folder (the system temp folder's
   `cyxwiz-remote-datasets` when no project is open).

The node deletes a finished job's dataset files and checkpoints itself, and
its model five minutes after the reservation's end. It stays signed in and remembers what you lend, so the next start puts it online
by itself. Stop the daemon whenever you are not lending the machine.

## Next steps

- [Run a server node](run-a-server-node.md): every daemon option, and how a
  reserved job runs.
- [Run a remote job](../../distributed-training/run-a-remote-job.md):
  extend, leave and come back, and the error messages.
- [Set up a test lab](../../distributed-training/set-up-a-lab.md): several
  machines, ports and firewall rules.
- [Train from a CyxCloud dataset](../../distributed-training/cloud-datasets.md)
- [Ports](../ports.md) and [Security notes](../security.md)
