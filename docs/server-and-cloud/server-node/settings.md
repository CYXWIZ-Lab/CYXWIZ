---
title: Server node settings
description: The server node GUI's pages, the Settings tabs, and every key of server_config.yaml with its default.
type: reference
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.7
owner: server-and-cloud
last_reviewed: 2026-12-26
related:
  - run-a-server-node.md
  - sign-in.md
  - ../server-address.md
  - ../ports.md
---

The node reads its settings from `server_config.yaml`; the GUI's
**Settings** page edits the same file. Command-line options override the
file (see [Run a server node](run-a-server-node.md#options)).

## The GUI's pages

The sidebar on the left of `cyxwiz-server-gui`:

| Page | What it shows |
| --- | --- |
| **Dashboard** | The system overview: devices, load, jobs, connection |
| **Hardware** | The detected CPU, GPUs, memory and disks |
| **Allocation** | What to lend; see [What you lend](#what-you-lend). **Apply** registers the node and starts its heartbeat, and later sends each change; **Retry** sends Apply again after a failure. |
| **Jobs** | Training jobs on this node |
| **Settings** | The tabs below |
| **Logs** | The daemon's log |
| **Account** | Who is signed in; sign in or out |

## What you lend

**Allocation** lists this machine's graphics cards and its processor, as the
node sees them; `cyxwiz-node devices` and `cyxwiz-node lend` show and change
the same choice. Jobs train only on a device that you lend, from the moment you
press **Apply**:

- **Which path.** A job takes the path you prefer for this machine
  (**Preferences > Devices** in the Engine) when you lend that device.
  Otherwise it takes the path the Engine would recommend on what you lend: a
  graphics card before the processor, the fastest verified path first.
- **Only checked devices.** A device that has not passed this machine's
  device check cannot be lent; **Apply** names it. Check it with
  `cyxwiz-node check-devices`, or switch it off. The same goes for a path that
  fails the training test at the end of that check: small tests can pass on a
  driver that then crashes in training.
- **Memory.** What you lend is the limit: with 4,000 MB a job gets 4,000 MB.
  A graphics driver can count more memory for a card than jobs can use of it;
  then the lower number counts, and the node shows that one everywhere. A job
  that needs more is refused before it starts, and the Engine shows why. Jobs share the amount
  from the moment the node takes them, also while their data still arrives. It
  is a check before the start: a job that turns out to need more than it said
  is not stopped.
- **Cores.** The node and the jobs it trains keep to the number of the
  processor's threads that you lend, on Windows and Linux; see
  [Lending some of the processor](commands.md#lending-some-of-the-processor).
  With only a graphics card lent, there is no such limit.
  The Engine shows the number to whoever chooses a node.

Press **Apply** again after a change: the central server then shows the new
devices. A job that is running goes on where it is; one that has not started
yet, and the next ones, follow the change. To stop lending, press
**Disconnect**. The choice counts over a restart. When a device you lent no
longer passes its check then, the node says so and takes no job until you
check the device or choose again.

## Settings tabs

**General**: **Node Name** and **Region**, which the Engine's node list
shows. Everyone who can list nodes sees them, so leave out anything private.
Left empty, a node is listed as "CyxWiz-Node-" and the first 8 characters of
its id, with the region "unknown". The node list shows a new name or region
once you restart the daemon.

**Network**:

- **CyxWiz server**: **Server address**, its examples, and whether central
  and sign-in answer (**Check again**). See
  [The server address](../server-address.md). Datasets come from the
  gateway address in each job, so there is no gateway field.
- **Certificate authority (optional)**, for an `https://` server whose
  certificate comes from a private CA: **Browse...**, **Clear**, and the
  CA's SHA-256 fingerprint.
- **Separate addresses (development)**: **Central server** and **Sign-in**,
  used only while the server address is empty.
- **This node's own API**: **HTTP API port**, and **Serve this node's API
  over TLS** (writes `network.enable_tls`; see
  [Security notes](../security.md#what-is-not-protected-yet) for what it covers).

**Remote Connection**: connect this GUI to a daemon on another machine
(**Daemon Address**, **TLS Security Settings**). Prefer an ssh tunnel to the daemon's IPC
port; leave **Skip Certificate Verification** off.

**Training**: **Take training jobs**, and **Jobs at once**. The daemon on
this machine follows both as soon as you save. A job that runs goes on when
you turn jobs off; only new ones are refused, and the Engine shows why. Jobs
that run together share the device, so one job at a time is the safe choice
for a single graphics card. A reservation keeps its place between two of its
jobs. What a node lends is set on **Allocation**.

**Save changes** writes the config file the node loaded and names it
("Saved to ..."); **Discard** drops the edits. Saving a new server address
signs you out of the GUI, because a sign-in belongs to the server that issued
it. The daemon goes on at the old server until it restarts, and then starts
anew at the new one: sign in and press **Apply** there.
The note beside the button says whether the daemon uses the new settings now
or after it restarts.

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
  p2p_secret_file: p2p.secret                 # relative to this file's folder
  ipc_address: localhost:50054
  p2p_address: 0.0.0.0:50052
  node_service_address: 0.0.0.0:50055         # keep its port 3 above p2p_address's: jobs are sent there
  deployment_address: 127.0.0.1:50056
  inference_address: 127.0.0.1:50057
  http_api_address: 127.0.0.1
  http_api_port: 8082
  enable_tls: false
  cert_path: ""
  key_path: ""
  ca_path: ""
training:
  enabled: true
  max_concurrent_jobs: 2
deployment:
  enabled: true
logging:
  level: info
  file: ""                                    # empty: the "Log" row below
```

| Key | Default | Meaning |
| --- | --- | --- |
| `network.cyxwiz_server` | empty | The [server address](../server-address.md). When set it decides `central_server` and `auth_api_url`. |
| `network.server_ca_file` | empty | A private CA's certificate; empty trusts the system's roots |
| `network.central_server`, `network.auth_api_url` | `localhost:50051`, `http://127.0.0.1:3002/api` | Used only while `cyxwiz_server` is empty |
| `network.p2p_secret_file` | empty (required) | The file holding the P2P secret. A secret written into the config as `network.p2p_secret` is not read; the daemon logs an error. |
| `network.*_address`, `network.http_api_port` | as above | The services the daemon opens. `127.0.0.1` answers this machine only, `0.0.0.0` every network; see [Ports](../ports.md) before you open one |
| `network.enable_tls`, `cert_path`, `key_path`, `ca_path` | off | TLS for the node service (port 50055) |
| `node.name`, `node.region` | empty | What the Engine's node list shows |
| `training.enabled` | `true` | `false`: the node refuses every new training job and says so |
| `training.max_concurrent_jobs` | `2` | How many training jobs the node takes at once; at least 1 |
| `deployment.enabled` | `true` | `false`: model deployment, inference and the HTTP API are not opened (ports 50056, 50057 and 8082) |
| `logging.level` | `info` | `trace`, `debug`, `info`, `warn`, `error` or `off` |
| `logging.file` | empty | The daemon's log file, relative to this file's folder. At 10 MB a new one is started; the last five are kept |

A key that is not in this list does nothing, and the daemon's log names it at
start: "... is not a setting of this node; it does nothing". Files written by
earlier versions can hold `node.id`, `training.gpu_allocation`,
`deployment.models_directory`, `deployment.max_loaded_models` and an `api`
section, which never had an effect.

## Where else the node keeps things

| What | Where |
| --- | --- |
| The GUI's session | `%APPDATA%\CyxWiz\server-node\auth.json` on Windows, `~/Library/Application Support/CyxWiz/server-node` on macOS, `~/.config/cyxwiz/server-node` on Linux |
| What the node remembers over a restart: its server, its id there, its sign-in, the machine's key in your account, what you lend and whether it takes part | `node.json` in the same folder |
| The jobs it had | `jobs.jsonl` in the same folder |
| The terminal interface's log | `logs/server-node-terminal.log` in the same folder |
| What the last device check printed, and the speed test after it | `logs/device-check.log` and `logs/device-speed.log` in the same folder |
| Log, when `logging.file` is empty | `%APPDATA%\CyxWiz\server-node\logs\server-node.log` on Windows, `~/Library/Application Support/CyxWiz/server-node/logs` on macOS, `~/.config/cyxwiz/server-node/logs` on Linux |
| Dataset files and resume checkpoints of remote jobs | `CYXWIZ_NODE_DATA_DIR`, else `<temp>/cyxwiz-node` |
| Device verification results | Shared with the Engine on the same machine |
