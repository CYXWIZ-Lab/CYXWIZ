---
title: Run a server node
description: Start the server node, put the machine on the network from its window or with commands, set its options, and follow how a reserved job runs.
type: how-to
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.7
owner: server-and-cloud
last_reviewed: 2026-12-31
related:
  - install.md
  - commands.md
  - start-with-the-computer.md
  - sign-in.md
  - settings.md
  - ../ports.md
  - ../security.md
redirect_from:
  - cyxwiz-server-node/docs/usage/running.md
---

Use this when the node's programs are built and `--doctor` passes (see
[Build and install a server node](install.md)), and you want the machine
listed for others to reserve.

> **Experimental.** Run nodes only on machines and networks you control:
> some of the node's services accept calls without a sign-in, and on Linux and
> macOS jobs run with the daemon's rights and no sandbox. See
> [Security notes](../security.md).

## What the node needs

- **The server address**: where the central server and sign-in are. Set it
  with `--server=ADDR`, or as `network.cyxwiz_server` in the config file, or
  in the window under **Settings > CyxWiz server**. The forms are on
  [The server address](../server-address.md). `--central-server=ADDR` sets
  the central server alone (default `localhost:50051`).
- **A CyxWiz account**: you sign in to it in the window or with
  `cyxwiz-node sign-in`, and the node is registered to it.

There is no secret to copy. The node checks every job's ticket with a public key
that it gets from the central server when it registers.

## Start the node

1. Start the daemon:

   ```powershell
   .\cyxwiz-server-daemon.exe --server=https://cloud.example.com
   ```

   It logs the address of each service it opens and ends with "Server Daemon
   is ready!".
2. Start the window: `.\cyxwiz-server-gui.exe`. When no node runs yet, it
   says so, and **Start the node** starts it in the background. It uses only the
   settings file that step 1 would find in this folder, and none of the options of
   step 1. So write the server into the settings file
   (`config/server_config.yaml`) first:

   ```yaml
   network:
     cyxwiz_server: https://cloud.example.com
   ```

3. Sign in with your CyxWiz account. See [Sign in](sign-in.md).
4. On the **Devices** page, choose the devices, memory and threads to lend
   and click **Apply**. The node registers with the central server; from
   then on it is listed in the Engine's **Server Connection** window. Jobs
   train only on what you lend: see [What you lend](settings.md#what-you-lend).

Without a desktop, use the commands in place of steps 2 to 4; see
[Server node commands](commands.md):

```bash
./cyxwiz-node sign-in
./cyxwiz-node devices
./cyxwiz-node lend gpu
```

`sign-in` shows a [code](sign-in.md#sign-in-with-a-code) that you enter on the
website, from any device; no password is typed on this machine.

You do this once. The node remembers its sign-in and what you lend: after a
restart it goes online by itself, also without the window and after weeks off.
[How long a sign-in lasts](sign-in.md#how-long-a-sign-in-lasts) names what ends
it.

The window only shows the node and steers it: close it, and the node goes on.
The daemon is the node. When you started it in a console window, that one has
to stay open; started from the window or
[with the computer](start-with-the-computer.md), it needs no window at all. The
node also
[keeps the computer awake](start-with-the-computer.md#the-computer-stays-awake)
while it is on its cable.

When your own programs need the graphics card, the node
[notices it](#when-you-use-the-machine-yourself) and is not offered to others
meanwhile. You can also [go offline](#online-or-offline) yourself. To take the machine
off the network for longer, lend none of its devices.

`cyxwiz-node service on` starts the node with the computer from then on: see
[Start the server node with the computer](start-with-the-computer.md).

On another machine of your network, start the daemon there with the same
server address.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--server=ADDR` | none | The one server address (sets central and sign-in). The window then shows it and offers [no other one](settings.md#the-windows-settings) |
| `--central-server=ADDR` | `localhost:50051` | The central server alone; overrides `--server` for central |
| `--config=PATH` | the first that exists of `./config/server_config.yaml`, `./server_config.yaml`, `../config/server_config.yaml`, `%APPDATA%\CyxWiz\server_config.yaml` (`~/.config/cyxwiz/` outside Windows) | The config file; the options here override it. A `--config` file that does not exist stops the daemon, and so does a settings file that cannot be read. |
| `--ipc-address=ADDR` | `localhost:50054` | Where the window and the commands connect. It does not check who asks, so [keep it on this machine](../../security/server-node-hardening.md#harden-the-node-now) |
| `--http-port=PORT` | `8082` | The [HTTP API](http-api.md) for the models it serves, on this machine only unless `network.http_api_address` says otherwise |
| `--inference-addr=ADDR` | `127.0.0.1:50057` | The gRPC inference service |
| `--benchmark` | | Measure training throughput on each verified route, save it, exit |
| `--help` | | Print the options |

The ports the daemon opens are listed on [Ports](../ports.md); the config
file keys on [Server node settings](settings.md).

## The window

`cyxwiz-server-gui` shows and controls the node that runs on this machine. You
can close it at any time: the node goes on in the background, and the window
shows it again when you open it. The navigation at the left has six pages, and
at its foot how the node is doing and what the machine is called, or **Start**
while no node runs.

| Page | What it shows |
| --- | --- |
| **Overview** | How the node is doing, with the buttons for what you can do now; the running job with its time left and the curve of its loss; what you lend; how busy the machine is; the last three jobs |
| **Devices** | Each device with its check, and how much of it you lend. See [What you lend](settings.md#what-you-lend). Under it what the machine has and how busy it is |
| **Jobs** | The running job, with **Stop this job**, and every job the node remembers |
| **Models** | The models that [your own programs](serve-models.md) can ask: their address, a command to try each, the memory they share with the jobs, and **Stop** |
| **Logs** | The last 500 lines of the node's log, from the level you choose, with a search |
| **Settings** | See [The window's settings](settings.md#the-windows-settings) |

While the node is signed out, the window shows the [sign-in](sign-in.md) instead.
While no node runs, it says so and offers **Start the node**, and **Start** at the
foot of the navigation from every page. That starts it for now, without a window; `cyxwiz-node service on` starts it
[with the computer](start-with-the-computer.md) from then on.

**Settings > Stop the node** ends it. The window stays, and starts it again when
you want. It asks first, and says what is lost when
[somebody uses the machine](#leaving-a-reservation-early).

### The icon on Windows

On Windows the node has an icon at the clock of the taskbar, among the hidden icons:
the small arrow beside the clock opens them, and you can drag the icon out of there
to keep it in sight. It belongs to the node and not to the window: while the node
runs it is there, and when it is gone no node runs. It is grey while nobody can use
the machine.

| What you do | What happens |
| --- | --- |
| Point at it | It says how the node is doing, in the words of the **Overview** page |
| Click it | The window opens. A node has one window: an open one comes to the front |
| Right-click, **Go offline** or **Go online** | See [Online or offline](#online-or-offline) |
| Right-click, **Exit** | The node ends, its window closes and the icon goes. It asks first, and says what is lost when [somebody uses the machine](#leaving-a-reservation-early) |

A node that runs where there is no taskbar, such as in an ssh session, has no icon
and works the same. On macOS and Linux there is none: the window and
`cyxwiz-node status` say how the node is doing, and `cyxwiz-node stop` ends it.

### What an open window costs

A window asks only for what its page shows, more rarely while you work in another
window, and nothing while it is minimised. It draws when something changed, so a
window that stays open costs next to nothing.
A node that answers slowly does not hold it up: every page then says since when the
node has not answered and shows how it was then, and the times on it stand still.

## Options of the window, and the terminal interface

`cyxwiz-server-gui` also runs in a terminal, which suits a machine with no
desktop, such as a headless Linux node.

| Option | Default | Meaning |
| --- | --- | --- |
| `--tui`, or `--mode=tui` | | The terminal interface |
| `--gui`, or `--mode=gui` | the window | The window |
| `--daemon=ADDR` | `network.ipc_address` from the config file, else `localhost:50054` | The daemon to connect to; match the daemon's `--ipc-address` |
| `--help`, `-h` | | Print the options |

```bash
./cyxwiz-server-gui --tui
```

The terminal interface has four views: **Dashboard**, **Jobs**, **Settings**
and **Logs**. Press `1` to `4` (or `Tab`) to switch views, `r` to refresh
and `q` to quit. It cannot sign in or change what you lend: use
[`cyxwiz-node`](commands.md) or the window for that.

The terminal interface is part of every build of `cyxwiz-server-gui` on
Windows, Linux and macOS while the CMake option `CYXWIZ_BUILD_TUI` is on
(the default). A client built with only one of the two interfaces starts
that one, whichever is asked for.

## How the node is doing

The node says its state in one line, the same on the window's **Overview** page,
in `cyxwiz-node status` and in the header of the terminal interface. The window
shows the reason under it, and a button for what you can do.

| State | What it means | What to do |
| --- | --- | --- |
| Online and free | The central server answers; anyone with an account can reserve the machine | Nothing |
| Training for someone, Reserved for someone | A job is here, or someone has the machine reserved, with the time it ends. The node hears of a reservation within some seconds, before its first job | Nothing; the job goes on also while the server is away |
| Training in a group | The machine belongs to a training group and takes no other jobs | Nothing |
| Busy with your own work | Your own programs keep the graphics card busy that you lend: nobody can reserve the machine meanwhile. See [When you use the machine yourself](#when-you-use-the-machine-yourself) | Nothing: the node offers it again by itself |
| Offline, by your choice | You took it offline: nobody can reserve it | **Go online**, or `cyxwiz-node online`, when others may use it again |
| Checking devices | The devices are being checked, with the device and how far it is; no job gets in meanwhile | Nothing; a whole check takes some minutes, trying whether the devices you lend work closed in less than that |
| No connection | The central server does not answer, with the time since when; or the sign-in is due for renewal and the sign-in service does not answer | Nothing: the node tries again every 10 seconds by itself, also when it has never reached the server yet. **Try now** asks at once |
| Needs attention | No checked device, a device you lent before no longer passes its check, training switched off in the settings, or the central server refused the node, with its reason (it asks again once a minute) | What the state says: check the devices (**Check devices**, or `cyxwiz-node check-devices`), change the setting, or sign in with the account the machine belongs to |
| Not set up | Signed in, and the machine is not offered to others: nothing is lent | On a new machine check the devices first (**Check devices**, or `cyxwiz-node check-devices`); then choose what you lend and **Apply** |
| Signed out | Nobody signed in, or the sign-in ended, with the reason: the machine was removed from its account on the website, the password was changed, or the account is suspended | [Sign in](sign-in.md) |

"Offline" is always your own choice; a server or a network that does not answer is
"No connection". "Online" is the server's last answer, at most 10 seconds old. While the server
is away the log says so once, and then once an hour.

## How a reserved job runs

1. A user reserves the node in the Engine (**Deploy > Connect to
   Server...**). The central server marks the node busy and gives the Engine
   a token naming the reservation, this node and when the reservation ends.
   Only the central server can sign one.
2. The Engine connects to the node's P2P port (50052) with that token. The
   node checks the signature with the server's public key and refuses an
   invalid or expired token ("Invalid or expired auth token"). Logs carry no
   token text: the node logs the job id, the Engine's version and address,
   and whether the token was accepted; the Engine logs the node and when the
   token ends. A log file can be shared without a credential in it.
3. The Engine sends the graph. The node fetches the job's dataset files,
   whole, from the Engine or from CyxCloud, and trains them with the same
   training code as the Engine. See
   [How data reaches the node](../../distributed-training/data-shipping.md).
   The training runs in a program of its own, `cyxwiz-node-job`, which the daemon
   starts for this job and ends with it; on Windows the Task Manager lists it as "CyxWiz Server
   Node (training job)". A job whose program breaks off ends alone: the node and its
   other jobs go on. On Windows and Linux the program is [closed in](../security.md#what-is-protected):
   it gets to the job's own folders and to little else. On Windows the node gives jobs the right
   to read its program and its libraries, and no other file beside them (of an installed Engine's
   runtime pack, the whole folder); Windows shows it on those
   files as an unknown account whose name begins with `S-1-15-3-1024`. The node needs to be allowed
   to change these rights: keep its programs in a folder of your own, or in Program Files, where
   Windows opens them already. On Linux closing in needs Linux 6.2 or newer with Landlock, which
   most distributions switch on, and no rights of an administrator. Some devices
   [do not work that way](#devices-that-do-not-work-closed-in).
4. Jobs run until the reservation ends. When time runs out mid-job, the node
   saves a checkpoint at the batch the job stops on (any kind of data),
   stops the job and tells the Engine "Reservation ended". The checkpoint
   stays on the node (under the job data folder), so the job resumes when it
   is sent again in a new reservation and continues from that batch. An extension
   bought in the Engine moves the node's deadline at once.
5. When a training has finished, the node writes the model to its disk, tells the
   Engine, and only then removes the job's checkpoints. If it cannot write the
   model, because the disk is full for example, the Engine shows the reason. Then,
   and when the connection was lost in that moment, the checkpoints stay, and the
   job goes on from the last one when it is sent again.
6. The node reports each job's result and the end of the reservation to the
   central server. The next job does not wait for that. While the server is away the
   node keeps the reports and sends them when it answers again, until a day after the
   reservation's end. It keeps them in memory: a node that is stopped before then
   says in its log how many the server has not heard of.

**When the connection is lost**, the job stops with a checkpoint and the
reservation keeps its place on the node until its end. The Engine connects
again with the same reservation and sends the job again, and it goes on from
that batch; it can also send another job. Whatever it sends takes over from
the earlier run, which never stands in its way.

**When the node is stopped** (`cyxwiz-node stop`, Ctrl+C, its console closed,
you signed out, or the computer shut down), a running job stops with a
checkpoint too, and the Engine shows "The node was stopped". With gradient
accumulation it first finishes the step it is in.
The checkpoint stays on the node. Windows gives a program only
[about 5 seconds](start-with-the-computer.md#when-the-computer-shuts-down)
when a console closes or the computer shuts down. For the central server
the node has then [left the reservation early](#leaving-a-reservation-early).

**When the power fails**, the job goes on from its last checkpoint once it is sent
again. A job keeps one at each epoch end, and inside a long epoch as often as the
Data Loader's [Checkpoint every (minutes)](../../user-guide/training/checkpoints-and-early-stopping.md)
says, 15 minutes unless it was changed.

**What a training said** is in a log of its own, one file for each run of a job.
The node's log names the file when the job starts:

```text
Job 7f3a2c trains in a program of its own (process 11840); its log: /home/node/.cache/cyxwiz-node/logs/7f3a2c-20270101-101500-042.log
```

The node's log keeps the start and the end of the job and its epochs. What the
training itself says, such as a warning about the graph or a layer that runs on
another compute path, is in the job's file. `logging.level` counts for both. The node
deletes these files after seven days.

A Parquet file larger than a quarter of the node's data budget stays on
disk and is read one row group at a time, as in the Engine. See
[Data bigger than memory](../../concepts/data-bigger-than-memory.md).

### Devices that do not work closed in

Some graphics drivers refuse a program that is closed in. So on Windows and Linux the node tries
it: the program of jobs trains one step on the device, closed in like a job. The node does this for
what you lend as soon as nobody has the machine, and for every device that passed when you check the
devices. It remembers the answer, and tries again only with another driver, with another version
of the node, or when a job could not begin there. The state is then "Checking devices", and no job gets
in meanwhile. When another program has the card, or memory or the disk is full, the device is not
blamed: it stays lent, and the node tries again 10 minutes later, and then less and less often.
While somebody has the machine reserved, the node tries only after a job of theirs could not begin, and
only what their next job would use.

The **Devices** page and `cyxwiz-node devices` say what came of it:

| What they say | What jobs do |
| --- | --- |
| Jobs use it through OpenCL, closed in | They are closed in |
| The same, and "CUDA does not work closed in" | They are closed in and use the card through OpenCL, which can be slower |
| It does not work closed in, so it is not lent | None uses it. **Why** shows the reason. The other devices that you lend stay lent |

You can use such a device all the same: tick **Lend it**, or click **Use CUDA all the same**, and
confirm; or `cyxwiz-node lend DEVICE --not-closed-in`. A job on it then runs with all the rights of your
account on this computer: one that somebody made for it can read, change and delete your files, and use
your network. Do it only when you trust everybody who can reserve this machine. The node's state
goes on saying it, and jobs on your other devices stay closed in. To end it, click **Close them in**, or
stop lending the device (`cyxwiz-node lend DEVICE off`); where another way works closed in,
`cyxwiz-node lend DEVICE` goes back to that one. Your yes ends by itself when the device works closed in
again, when you sign out or lend nothing any more, and at another server: then the node asks again.

### The jobs a node had

The node keeps one list of its jobs: the ones that wait, fetch their data or
train, and the last 200 that ended. Each entry has the job's name (the graph's
file name, as its Engine sends it), the reservation, the Engine's address, the
device and compute path, the epochs, the last loss and accuracy, the curve of
the loss (of each epoch; of every second, fourth and so on in a job of more
than 200 epochs), when it came, started and ended, and how long its data took.
A job that did not finish says why: "The reservation ended.", "Its Engine
stopped it.", "The connection to its Engine was lost.", "The node was stopped.",
the reason it was refused, or the error of its training. A job that an Engine sent
and did not start within a minute leaves the node: "Its Engine sent the job and did
not come back for it."

The list survives a restart. A job that was there when the machine lost its
power or the node crashed says "The node ended without
stopping this job". The list is the file `jobs.jsonl` in the node's user folder,
beside its log; delete the file while the node is stopped to forget the old
jobs.

## Online or offline

You decide whether others can have the machine: **Go offline** and **Go online** on
the **Overview** page, or `cyxwiz-node offline` and `cyxwiz-node online`. The server
is told at once. Offline, the node takes no new jobs, also after a restart, until you
go online again.

Whoever has the machine when you go offline keeps it. The node says until when their
reservation goes on, and that this can move: they can still extend it.

| What | Who can do it |
| --- | --- |
| Go offline, go online | You, at any time. A job that runs goes on |
| Pause and resume a training | Only the person who sent it, from their Engine |
| Extend the reservation | The person who has it, also after you went offline |
| Stop a job, stop the node, sign out | You, at any time. While somebody has the machine this [lowers its reputation score](#leaving-a-reservation-early). The person who sent the job can stop it too |

### When you use the machine yourself

On Windows the node sees how much of the graphics card that jobs train on your own
programs use. A 3D program, a game or a training in the Engine that keeps it busy for 3
minutes makes the node say "Busy with your own work": nobody can reserve the machine.
After 5 quiet minutes the node offers it again by itself. The **Overview** page and
`cyxwiz-node status` name the program that uses the most.

- **What counts as busy**: your programs together use at least half of what the node's
  own work leaves of the card, and at least a quarter of the card. Quiet is less than a
  quarter. A short peak, the desktop, a video that plays or a file that is copied does
  not count, and neither do the models that the node serves.
- **A job that runs is never stopped for it.** Whoever has the machine keeps it. The job
  is slower while you use the card, the node says so, and your reputation score stays as
  it is.
- **The names of your programs stay on your computer.** The central server hears that you
  use the card, and the Engine's list of nodes shows the machine as "Busy with its owner's
  own work" meanwhile. Nobody hears with which program, and the node's log does not name it
  either. Your account's **Devices** page shows the machine as offline. When you rather want
  nobody to know that you are at work, go offline: that gives no reason.
- **Only the card.** A program that uses the processor, or another card than the one
  jobs train on, does not make the node busy. With two cards of the same name the node
  takes the first of them for the first, which can be the other one.

To offer the machine all the same, switch off **Offer this machine only while I don't
use its graphics card** under [Settings > Jobs](settings.md#the-windows-settings), or
use `cyxwiz-node set offer-while-in-use yes`.

macOS and Linux do not tell the node which programs use the card: there the machine
stays offered, and you [go offline](#online-or-offline) yourself.

### Leaving a reservation early

A reservation is a promise to the person who made it. You can break it: it is your
machine. But the central server keeps a reputation score for each machine, people
see it when they choose one, and it goes down when the node leaves them early. The
window asks before each of these; the commands `stop`, `sign-out`, `stop-job` and
`lend DEVICE off` (the last device) want `--now`:

| What you do | The job that runs | The reservation |
| --- | --- | --- |
| Stop the node, or change its server | Ends with a checkpoint, and the sender is told | Ends early |
| Sign out, or lend the last device no more | Goes on to its end | Ends early |
| Restart the node | Ends with a checkpoint, and the sender is told | Goes on when the node is back before the server missed it, and ends early otherwise |
| Stop a job | Ends with a checkpoint, and the sender is told | Goes on; the server counts the job as one that did not finish |

These cost nothing, because whoever has the machine keeps it: going offline, lending
another device less, and every change that only counts for the next job. The
devices cannot be checked before the reservation is over.

A job that did not finish counts against the score only when it is this machine's
doing: you stopped it, or a device or the node itself failed. It does not count when
the person who sent the job stopped it or lost the connection, when their
reservation ran out, or when the job could not train at all: its graph has an error,
its data did not come or does not fit the graph, or it needs more memory than it said.
The node tells the server which it was, and the server keeps the reason with the job.
However many jobs a device or the node fails in one reservation, they count once. Each
job that you stop counts.

**Stop this job** on the **Jobs** page (or `cyxwiz-node stop-job`) stops a job at
any point, also while it still fetches its data. A job that trained keeps a
checkpoint, the reservation goes on, and the Engine shows "The node's owner
stopped this job".

## If something goes wrong

| Symptom | Cause and fix |
| --- | --- |
| Engine: "Invalid or expired auth token" | The reservation is over, or the node registered under another id since: reserve it again. If it goes on, set the clocks: the node's and the server's may differ by two minutes at most. |
| The node says that the server "is older than this node" | The central server is of an older version, and nobody can reserve this node there. Update the server. |
| The node says "the disk of this node is full", or a job is refused with it | The node keeps a tenth of its disk free, or 10 GB of a large one, and takes jobs again with 1 GB more than that. Make room, or name another folder for the jobs' data: `CYXWIZ_NODE_DATA_DIR` ([settings](settings.md)). |
| The node says "the disk for the data of jobs does not answer" | The drive with the jobs' data is away or fails. Connect it again, or name another folder: `CYXWIZ_NODE_DATA_DIR`. |
| The node is not in the Engine's list | Its state says why: see [How the node is doing](#how-the-node-is-doing). |
| `--doctor` FAIL on **Verified routes** | Verify this machine's devices: `cyxwiz-node check-devices` while the node runs, `cyxwiz-server-daemon --verify-devices` while it does not (or Engine **Preferences > Devices**, or the installer: a node that runs counts their results after a restart). After a graphics driver update the evidence is out of date: verify again. |
| A job is refused "This node cannot train now" | The words after it say why: the disk, as above, or a device the owner lent that no longer passes its check, for example after a driver update. The node's state says which device: check the devices (`cyxwiz-node check-devices`), or choose again what you lend. |
| The node says "Busy with your own work", and you want it offered | The program that it names uses the card. Close it and wait 5 minutes, or [offer the machine all the same](#when-you-use-the-machine-yourself). |
| A job is refused "This node is offline by its owner's choice" | Nobody new gets in until its owner [goes online](#online-or-offline) again. |
| Engine: "The training finished, but this node could not save the model: the disk of this node is full" | Make room on the disk that holds the node's data folder. Then the person who sent the job sends it again: it goes on from its last checkpoint. |
| Engine: "Crashed", "the program that trained this job broke off" | The training failed in a way it could not report. The end of the job's [log](#how-a-reserved-job-runs) may say where. The node goes on, and the job can be sent again: it goes on from its last checkpoint. When it happens to every job, check the devices (`cyxwiz-node check-devices`). |
| The node says "the program that trains jobs, cyxwiz-node-job, is missing", and nobody can reserve it | `cyxwiz-node-job` is not in the folder of `cyxwiz-server-daemon`; a virus scanner may have taken it away. Put it back, or build the node again. The node takes jobs again at once. |
| A job fails with "this node could not start the program that trains jobs" | Something keeps `cyxwiz-node-job` from starting, such as a virus scanner. The reason comes after these words. |
| The node says "jobs cannot be closed in on this computer", and nobody can reserve it | On Windows and Linux the node tries this when it starts, and every 10 minutes while it does not work; the reason comes after these words. Linux has to be 6.2 or newer (`uname -r`) with Landlock switched on: `cat /sys/kernel/security/lsm` names it. On Windows the node's files have to belong to the account that the node runs under: when an administrator copied them to their place, copy them again as that user. There the data of jobs has to be on an NTFS disk of this computer, not on a USB stick or a network drive: name another folder in `CYXWIZ_NODE_DATA_DIR`. When something else is in the way and you trust everybody who can reserve the node, set [`jobs.closed_in: false`](settings.md#what-a-job-may-take) and start the node again. |
| A device "passed its check, but does not work closed in" | See [Devices that do not work closed in](#devices-that-do-not-work-closed-in). A newer graphics driver may help: after an update check the devices again. |
| The node says "Jobs on ... are not closed in" | You lend that device without closing jobs in. **Close them in** on the **Devices** page ends it, and so does `cyxwiz-node lend DEVICE off`. |
| The node says "Jobs are not closed in here" | `jobs.closed_in` is `false` in the settings file: a job's program has all of your rights. Take the line out and start the node again. |
| Engine: "Out of memory", "this node had no memory left for the program that trained this job" | The job took more of the computer's memory than it may, or the computer had none left. On Windows and Linux [`jobs.memory_mb`](settings.md#what-a-job-may-take) is the limit. A smaller batch needs less. |
| Engine: "Crashed", "this job wrote more than the 50 GB that a job may write on this node" | The job's checkpoints and other files grew past [`jobs.disk_gb`](settings.md#what-a-job-may-take). |
| The machine is on another network now, with another address | Nothing to do: with its next heartbeat, about every 10 seconds, the node tells the central server where it is. |
| A job is refused "This node is checking its devices" | The check takes some minutes. Send the job again after it. |
| `cyxwiz-node` says "No node runs" | The daemon is not started: start it, or let `cyxwiz-node service on` do it now and with the computer. Or it listens at another address: give it with `--node ADDRESS`. |
| A job is refused "Device problem" or "Out of memory" | The node's admission check: the job needs more memory than you lend and your [served models](serve-models.md) leave free, or its route is not verified. |
| **Apply** says that a device "has not passed this machine's checks" | Check it with `cyxwiz-node check-devices`, or switch the device off. |
| A model on the **Models** page could not be loaded | The page says why; [Serve your models from a server node](serve-models.md#if-something-goes-wrong) says what to do. |
| The daemon exits: "... cannot be read, for the reason above" | The settings file has a fault; the line before names the place. The node does not start with other settings than yours. |
| Nobody reaches the node when nobody uses the computer | The computer went to sleep. The node [keeps it awake](start-with-the-computer.md#the-computer-stays-awake) on its cable only; a closed lid still sends it to sleep. |
| The node should start with the computer and does not | `cyxwiz-node service` says what is wrong with the entry; the [log](start-with-the-computer.md#when-the-node-cannot-start) says why a node ended. |
| The log says that `network.p2p_secret_file` is no longer used | That setting is from before 1.0.8 and does nothing. Take it out, and delete the secret's file. |
| The daemon exits: "Failed to start the service for the window and the commands on localhost:50054; is the port in use (another cyxwiz-server-daemon already running)?" | Another daemon owns the node's ports. One daemon per machine: stop the old one (`cyxwiz-node stop`), or keep using it. |
| The daemon exits: "Failed to start the job service on 0.0.0.0:50052; is the port in use ..." | Another program has the port for jobs. End it, or give the node another one with `network.p2p_address`. |
| **Apply** says "The node is not online yet", or the daemon log says "No route to host" | The machine cannot reach the server side (often right after waking from sleep). Your choice is saved, and the node goes online by itself when the server answers. If it stays without a connection, check the network and the server address. |
