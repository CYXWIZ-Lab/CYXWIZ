---
title: Server node settings
description: The settings in the server node's window, what lending a device means, and every key of server_config.yaml with its default.
type: reference
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.7
owner: server-and-cloud
last_reviewed: 2027-01-02
related:
  - run-a-server-node.md
  - serve-models.md
  - sign-in.md
  - ../server-address.md
  - ../ports.md
---

The node reads its settings from `server_config.yaml`; the window's
**Settings** page has the node write the same file. Command-line options override the
file (see [Run a server node](run-a-server-node.md#options)).

## What you lend

The **Devices** page lists this machine's graphics cards and its processor, as
the node sees them; `cyxwiz-node devices` and `cyxwiz-node lend` show and change
the same choice. Jobs train only on a device that you lend, from the moment you
click **Apply**:

- **Which path.** A job takes the path you prefer for this machine
  (**Preferences > Devices** in the Engine) when you lend that device.
  Otherwise it takes the path the Engine would recommend on what you lend: a
  graphics card before the processor, the fastest verified path first. On Windows
  a path [that does not work closed in](run-a-server-node.md#devices-that-do-not-work-closed-in)
  is left out, unless you say that jobs may use it all the same.
- **Only checked devices.** A device that has not passed this machine's
  device check cannot be lent; **Apply** names it. Check it with
  `cyxwiz-node check-devices`, or switch it off. The same goes for a path that
  fails the training test at the end of that check: small tests can pass on a
  driver that then crashes in training.
- **Memory.** What you lend is the limit: with 4,000 MB a job gets 4,000 MB.
  A graphics driver can count more memory for a card than jobs can use of it;
  then the lower number counts, and the node shows that one everywhere. A job
  that needs more is refused before it starts, and the Engine shows why. Jobs share the amount
  from the moment the node takes them, also while their data still arrives, and
  [models that you serve](serve-models.md#the-memory-of-models-and-jobs) have their
  part of it. It is a check before the start: a job that turns out to need more than it said
  is not stopped for that. On Windows and Linux [what its program may take](#what-a-job-may-take) of the
  computer's own memory has a limit besides.
- **Threads.** The node and the jobs it trains keep to the number of the
  processor's threads that you lend, on Windows and Linux; see
  [Lending some of the processor](commands.md#lending-some-of-the-processor).
  With only a graphics card lent, there is no such limit.
  The Engine shows the number to whoever chooses a node.

A change on the page counts once you click **Apply**: the central server then
shows the new devices. A job that is running goes on where it is; one that has
not started yet, and the next ones, follow the change. To stop lending, untick
every **Lend it** and click **Apply**, which asks first while somebody uses the
machine; for a while only, **Go offline** on the **Overview** page is enough. The choice counts over a restart. When a device you lent no
longer passes its check then, the node says so and takes no job until you
check the device or choose again.

## The window's settings

The window writes no settings file: the node checks a change and saves it in the
file it was started with, also when that lies in another folder. **Save** and
**Undo** appear as soon as you change something. A save writes the whole file
again: comments, and keys the node does not know, are not kept. The node puts a new
file in the place of the old one, so it needs the right to write in that folder.
When something does not work with what you saved, such as a port that another program
has, the page says so in a line of its own: the setting is saved all the same.

An option on the node's command line goes before the file. A node that was started
with `--server=` or `--central-server=` shows the address it uses in place of the
address fields, and one with `--http-port=` its port, each with the option that
decides it. To choose them here, start the node without the option.

**This machine**: **Name** and **Region**, which the Engine's node list
shows. Everyone who can list nodes sees them, so leave out anything private.
Left empty, a node is listed as "CyxWiz-Node-" and the first 8 characters of
its id, with the region "unknown".

**CyxWiz server**:

- **Address**, its examples, and whether central and sign-in answer (**Check
  again**). See [The server address](../server-address.md). Datasets come from
  the CyxCloud at that address; `network.cloud_gateway` in the file names one that
  runs elsewhere.
- **Certificate authority (optional)**, for an `https://` server whose
  certificate comes from a private CA: **Browse...**, **Clear**, and the
  CA's SHA-256 fingerprint.
- **Separate addresses, for development**: **Central server** and **Accounts
  service**, used only while the address is empty.

**Jobs**: **Take training jobs** and **Jobs at once**. The node follows them as soon
as you save. A job that runs goes on when you turn jobs off;
only new ones are refused, and the Engine shows why. Jobs that run together share
the device, so one job at a time is the safe choice for a single graphics card. A
reservation keeps its place between two of its jobs.

**Offer this machine only while I don't use its graphics card** is on from the start.
While your own programs keep the card busy, nobody can reserve the machine; a job that
already runs goes on. See
[When you use the machine yourself](run-a-server-node.md#when-you-use-the-machine-yourself).
Where the system does not tell the node which programs use the card (macOS and Linux),
the switch cannot be used and says so.

**Models**, for [your own programs](serve-models.md):

- **Serve models**: whether the node answers programs on this computer with models that
  you deploy from the Engine. Off, every model leaves the memory; on again, the node
  loads them again. **Save** asks before it switches this off while models answer.
- **Memory for models, at most**: how much of the memory you lend all models together may
  have. 0 is a quarter of what you lend of the device that jobs train on, in whole
  hundreds of MB; the field shows that number. Models that are loaded stay when you lower it.
- **Serve them again after a restart**: off, the node forgets its models when it ends.
- **Port** of the [HTTP API](http-api.md).

The first three count as soon as you save. The name, the region, the addresses, the CA
and the port count from the node's next start. The page says so and offers **Restart the node**. It asks first while
somebody uses the machine: a restart ends a job and the part in a training group,
and it can [end a reservation early](run-a-server-node.md#leaving-a-reservation-early).

A sign-in belongs to the server and the accounts service that gave it. So **Save**
asks before it changes one of them: the node signs out, leaves your account's
**Devices** page and starts again at the new server. Sign in there, and choose what
you lend.

**Account**: **Sign out**. See [Sign out](sign-in.md#sign-out).

**The node**: **Stop the node** ends the node itself, which goes on working when you
only close the window. It asks first: nobody can reserve the machine until the node
is started again, and whoever uses it now
[loses it](run-a-server-node.md#leaving-a-reservation-early). The question also says
whether the node starts by itself [with the computer](start-with-the-computer.md).

**Appearance**: **Dark** or **Light**, for this window only.

## server_config.yaml

The daemon looks for the file in this order: `--config=PATH`, then
`./config/server_config.yaml`, `./server_config.yaml`,
`../config/server_config.yaml`, then `%APPDATA%\CyxWiz\server_config.yaml`
on Windows (`~/.config/cyxwiz/server_config.yaml` elsewhere).

```yaml
node:
  name: ""                                    # empty: CyxWiz-Node- and the start of its id
  region: ""                                  # empty: unknown
network:
  cyxwiz_server: https://cloud.example.com   # the one server address; empty: the two keys below
  server_ca_file: ""                          # private CA (PEM) for an https:// server
  central_server: localhost:50051
  auth_api_url: http://127.0.0.1:3002/api
  cloud_gateway: ""                           # empty: beside the central server
  ipc_address: localhost:50054
  p2p_address: 0.0.0.0:50052
  deployment_address: 127.0.0.1:50056
  inference_address: 127.0.0.1:50057
  http_api_address: 127.0.0.1
  http_api_port: 8082
training:
  enabled: true
  max_concurrent_jobs: 2
  offered_while_in_use: false
jobs:                                         # Windows and Linux
  closed_in: true
  memory_mb: 0                                # 0: half of this computer's
  disk_gb: 50
deployment:
  enabled: true
  memory_for_models_mb: 0                     # 0: a quarter of what you lend
  again_after_restart: true
logging:
  level: info
  file: ""                                    # empty: the "Log" row below
```

| Key | Default | Meaning |
| --- | --- | --- |
| `network.cyxwiz_server` | empty | The [server address](../server-address.md). When set it decides `central_server` and `auth_api_url`. |
| `network.server_ca_file` | empty | A private CA's certificate; empty trusts the system's roots |
| `network.central_server`, `network.auth_api_url` | `localhost:50051`, `http://127.0.0.1:3002/api` | Used only while `cyxwiz_server` is empty |
| `network.cloud_gateway` | empty | The CyxCloud that jobs' data comes from, when it is not at the server address (or on port 50060 of the central server's machine). The node asks no other, whatever a job names. |
| `network.*_address`, `network.http_api_port` | as above | The services the daemon opens. `127.0.0.1` answers this machine only, `0.0.0.0` every network; see [Ports](../ports.md) before you open one |
| `node.name`, `node.region` | empty | What the Engine's node list shows |
| `training.enabled` | `true` | `false`: the node refuses every new training job and says so |
| `training.max_concurrent_jobs` | `2` | How many training jobs the node takes at once; at least 1 |
| `training.offered_while_in_use` | `false` | `true`: others can reserve the machine also while [your own programs](run-a-server-node.md#when-you-use-the-machine-yourself) keep the graphics card busy |
| `jobs.closed_in` | `true` | `false`: the program that trains a job has all of your rights, as it always has on macOS; the log and the node's state then say so. For one device only, see [devices that do not work closed in](run-a-server-node.md#devices-that-do-not-work-closed-in). See also [what a job may take](#what-a-job-may-take) |
| `jobs.memory_mb` | `0` | The memory that the program of one job may take, in MB, at least 1024. `0`: half of this computer's |
| `jobs.disk_gb` | `50` | What one job may write to the disk, in GB, at least 1 |
| `deployment.enabled` | `true` | `false`: the node serves no models, and model deployment, inference and the HTTP API are not opened (ports 50056, 50057 and 8082) |
| `deployment.memory_for_models_mb` | `0` | The most memory that all [served models](serve-models.md#the-memory-of-models-and-jobs) together may have, in MB. `0`: a quarter of what you lend |
| `deployment.again_after_restart` | `true` | `false`: the node does not load its models again after a restart |
| `logging.level` | `info` | `trace`, `debug`, `info`, `warn`, `error` or `off` |
| `logging.file` | empty | The daemon's log file, relative to this file's folder. At 10 MB a new one is started; the last five are kept |

When you change the server in the file of a node that is signed in, sign it out
first (`cyxwiz-node sign-out`). At another server, or with another accounts service,
the node starts signed out, and your old account would go on listing the machine
until you remove it there.

A key that is not in this list does nothing, and the daemon's log names it at
start: "... is not a setting of this node; it does nothing". Files written by
earlier versions can hold `node.id`, `training.gpu_allocation`,
`deployment.models_directory`, `deployment.max_loaded_models` and an `api`
section, which never had an effect.

### What a job may take

On Windows and Linux a job's program is closed in: it gets to its own folders and to little else, as
[the security notes](../security.md#what-is-protected) say. What it takes has a limit too:

- **Memory.** When the program wants more than `jobs.memory_mb`, its job ends with "Out of memory"
  and the node goes on. This is the memory of the computer, not a card's own. The processor, and a
  graphics chip without memory of its own, work in it too: a job there may take what you lend of
  that device and 1 GB, when that is more. What the driver of such a chip keeps for a job does not
  count on Linux. The processor is lent with all its memory today, so
  `jobs.memory_mb` holds only for jobs on a graphics card. The node remembers which card does not work
  closed in, so check the devices again after you change this limit.
- **Disk.** While a job trains, the node looks every 2 seconds at its checkpoints, its model, its
  log and what it compiled; among very many files it looks less often. A job with more than
  `jobs.disk_gb` of them ends, and they are deleted. When the disk has only left what the node keeps
  free for you (a tenth, or 10 GB of a large one), the jobs on it end as well. For the central
  server that is the node's fault, unless the job wrote more than it may. The limit is for one job:
  several unfinished ones, whose checkpoints stay for seven days, can fill the disk down to what
  the node keeps free. It takes no job until there is room again.

These settings count after a restart of the node. On macOS they do nothing yet: a
job's program there has the rights of the node and none of these limits.

## Where else the node keeps things

| What | Where |
| --- | --- |
| What the node remembers over a restart: its server and accounts service, its id there, its sign-in, the machine's key in your account, what you lend, which devices work closed in, whether it takes part, and the models it serves with the place of their files | `node.json`, in `%APPDATA%\CyxWiz\server-node` on Windows, `~/Library/Application Support/CyxWiz/server-node` on macOS, `~/.config/cyxwiz/server-node` on Linux |
| The window's appearance, and which note it has shown | `window.json` in the same folder |
| The jobs it had | `jobs.jsonl` in the same folder |
| The log of the window, and of the terminal interface | `logs/server-node-window.log` and `logs/server-node-terminal.log` in the same folder |
| What the last device check printed, and the speed test after it | `logs/device-check.log` and `logs/device-speed.log` in the same folder |
| Log, when `logging.file` is empty | `%APPDATA%\CyxWiz\server-node\logs\server-node.log` on Windows, `~/Library/Application Support/CyxWiz/server-node/logs` on macOS, `~/.config/cyxwiz/server-node/logs` on Linux |
| Dataset files of remote jobs (deleted when the job ends), their models (until five minutes after the reservation) and the checkpoints of unfinished ones (seven days) | `cyxwiz-node` in `CYXWIZ_NODE_DATA_DIR`; when that is not set, in `%TEMP%` on Windows, `~/Library/Caches` on macOS, `~/.cache` (or `XDG_CACHE_HOME`) on Linux |
| What the jobs of a reservation compiled for the device, on Windows and Linux (deleted when the reservation ends) | `kernels` in that same `cyxwiz-node` folder |
| The names of the containers that jobs are closed in, on Windows (one while its job runs) | `containers` in that same `cyxwiz-node` folder |
| The log of each run of a job (seven days): what its training said | `logs` in that same `cyxwiz-node` folder, one file for each run, named after the job and the time it started |
| Device verification results | Shared with the Engine on the same machine |
