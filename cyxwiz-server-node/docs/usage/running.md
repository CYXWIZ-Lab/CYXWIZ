# Running a server node

A server node lends a machine's compute to the CyxWiz network. It registers with
the central server, and the Engine sends it training jobs directly (peer to peer)
once a user has reserved it.

It has two programs:

| Program | What it does |
|---|---|
| `cyxwiz-server-daemon.exe` | the node itself: runs jobs, talks to the central server and the Engine |
| `cyxwiz-server-gui.exe` | the window you use to sign in, choose devices and watch jobs; it controls the daemon |

## 1. Build

From the repository root, in a Release build tree (here `build/windows-release`; see [INSTALL.md](../../../INSTALL.md) for the presets):

```powershell
cmake --build build/windows-release --config Release --target cyxwiz-server-daemon cyxwiz-server-gui -- /m:4
```

Binaries land in `build\windows-release\bin\Release\`. Tests:
`cmake --build build/windows-release --config Release --target test_job_execution_service`
then `build\windows-release\bin\Release\test_job_execution_service.exe`.

## 2. Check the machine first

```powershell
cd build\windows-release\bin\Release
.\cyxwiz-server-daemon.exe --doctor      # can this node take training jobs?
.\cyxwiz-server-daemon.exe --benchmark   # measure throughput on each verified device, save it
```

`--doctor` prints OK / WARN / FAIL per check and exits 0 when the node is ready.
The benchmark result is reported to the central server at registration, so
nodes are ranked by measured speed.

### GPU provider checks

When the Engine's or the installer's **Verify** has checked the GPU providers
of a device (see the Engine's docs/usage/gpu_providers.md, "Verify checks the
providers too"), `--doctor` prints one `Provider check` line per check:

```text
  OK    Provider check: arrayfire_cuda:0 recurrent: cyxwiz.nvidia-cublas-cell verified
  WARN  Provider check: arrayfire_cuda:0 attention_normalization: cyxwiz.nvidia-cublas-cell failed - provider_failed_verification at parity: largest difference 0.31
```

Each line names the route, the operation family, the provider and the result
(verified, failed, timed out, crashed, absent, not checked), and for any
result but verified the reason code, the check step and what it found. A
provider line is never a FAIL: the node still takes jobs, and ArrayFire runs
what a provider left out would have. A route with no provider results prints
no provider line.

A check counts for this node only when it was made with the provider module
the node loads (same file, version and SHA-256). A check made with another
module, for example by an Engine installed elsewhere on the machine, is a
WARN that says so and what differs, even when its result was verified:

```text
  WARN  Provider check: arrayfire_cuda:0 recurrent: cyxwiz.nvidia-cublas-cell verified with another provider module than this node loads (the module's SHA-256 differs from the one checked); not verified for this node's module
```

A check on a route whose evidence is no longer current (a new driver, a
changed GPU pack) is a WARN that names the reason.

The daemon applies the same results when it starts, after it has loaded the
route evidence and found its devices, and logs one line at Info ("Provider
checks applied: ..."): a provider whose check failed, timed out or crashed
on a device, for the provider module the daemon loads, is left out on that
device for every operation. Results checked against another module (after a
GPU pack or node update) change nothing, and a provider with no results is
used. The `--benchmark` route measurement applies them the same way, so it
measures the path jobs take.

### What the node reports at registration

Per verified route: the backend and device, the device's identity, driver
and runtime, whether every route operation passed, the training benchmark,
and each provider check of the route (operation family, provider, the
entry's status, the provider module's version and SHA-256, the result, and
the reason when not verified). The environment fingerprint, also attached to
every job result, covers the build, the OS, each route's identity, driver,
runtime and verdict, and each provider check's module (file, version, ABI,
SHA-256) and result. It changes when a provider module is updated or a check
gives another result; the time a check took, its measured difference and its
wording do not change it, and a route with no provider results adds nothing
to it. The central server does not choose nodes by provider checks.

## 3. Run it

What a node needs to agree on with the network:

- **Central server address** (`--central-server=`): `localhost:50051` on the same
  PC; another machine on the LAN uses this PC's address, e.g. `192.168.1.10:50051`.
- **P2P secret**: a file holding the central server's `jwt.p2p_secret`, passed
  with `--p2p-secret-file=` (or `network.p2p_secret_file` in the config). The
  daemon does not start without it, and outside Windows the file must be
  readable by its owner only (`chmod 600`). Never pass the secret itself on the
  command line: every user of the machine can read it in the process list. A
  wrong secret makes the Engine's connection fail with "Invalid or expired auth
  token".
- **An account** on the website: the GUI signs in with it (web API at
  `http://127.0.0.1:3002/api`), and the node is registered to that owner.

### Start it

```powershell
cd <repository>\build\windows-release\bin\Release
# once: the secret in a file only you can read (P2P_SECRET of the server side)
Set-Content -NoNewline -Path p2p.secret -Value '<P2P secret>'
.\cyxwiz-server-daemon.exe --central-server=localhost:50051 --p2p-secret-file=p2p.secret
.\cyxwiz-server-gui.exe     # second window
```

In the GUI: sign in with your website account, choose the devices (and how much
of each) to lend, then **Apply**. Applying registers the node with the central
server and starts its heartbeat; until then the daemon logs "not connected -
waiting for user allocation".

### On another machine on your network

Copy the node build to the machine, then start the daemon with the central
server PC's LAN address for `--central-server` and a copy of the same secret
file for `--p2p-secret-file` (`chmod 600` it on macOS and Linux). The central server's gRPC port (50051) must be reachable through
the Windows firewall.

## 4. Options

| Option | Default | Meaning |
|---|---|---|
| `--central-server=ADDR` | `localhost:50051` | central server gRPC address |
| `--p2p-secret-file=PATH` | `network.p2p_secret_file` (relative to the config file) | file holding the secret that verifies the Engine's tokens (central `jwt.p2p_secret`); required |
| `--ipc-address=ADDR` | `localhost:50054` | where the GUI connects |
| `--http-port=PORT` | `8082` | REST inference API (`/v1/predict`) |
| `--inference-addr=ADDR` | `0.0.0.0:50057` | gRPC inference service |
| `--config=PATH` | the first of `./config/server_config.yaml`, `./server_config.yaml`, `../config/server_config.yaml`, `%APPDATA%\CyxWiz\server_config.yaml` (`~/.config/cyxwiz/` elsewhere) | config file; the options above override it. A `--config` file that does not exist stops the daemon |
| `--tls`, `--tls-cert=`, `--tls-key=`, `--tls-ca=`, `--tls-auto` | off | TLS for the gRPC servers |
| `--doctor`, `--benchmark` | | one-shot checks (section 2) |

Ports the daemon opens (from the config file):

| Port | Service |
|---|---|
| 50052 | P2P: the Engine connects here to send jobs |
| 50053 | terminal access |
| 50054 | IPC for the GUI |
| 50055 | node service |
| 50056 | model deployment |
| 50057 | inference gRPC |
| 8082 | inference REST |

## 5. How a job runs (reservation flow)

1. A user reserves the node in the Engine (Server Connection). The central server
   marks it busy and gives the Engine a token naming the reservation, this node and
   when the reservation ends.
2. The Engine connects to port 50052 with that token; the node checks it with the
   P2P secret.
3. Jobs run until the reservation ends. If time runs out mid-job, the node saves a
   checkpoint, stops the job and tells the Engine "Reservation ended"; the job can
   be resumed in a new reservation. Extending the reservation in the Engine moves
   the node's deadline.
4. The node reports each job's result and the end of the reservation to the
   central server.

Data a job brings is Parquet or Arrow IPC. A Parquet file larger than a quarter
of the node's data budget (half of its memory) stays on disk and is read one
row group at a time while training, so a node can train on data larger than
its memory. Token windows on disk need each split share as its own file (a
ratio split of a file on disk is refused with the reason); see the Engine's
docs/usage/big_data.md.

## 5b. Sign-in

The GUI signs in with your CyxWiz account and hands the token to the daemon
when you click Apply. Tokens last 24 hours; the daemon renews its own copy
through the web API (`network.cyxwiz_server` when set, else
`network.auth_api_url`, default `http://127.0.0.1:3002/api`; see the Engine's
docs/usage/server-address.md) when less than 2 hours remain, so a node can run
for days. If renewal fails after the token has expired, sign in again in the
GUI.

Live check against a running central server and web API:

```powershell
$env:CYXWIZ_TEST_API = 'http://127.0.0.1:3002/api'
$env:CYXWIZ_TEST_EMAIL = '<account email>'
$env:CYXWIZ_TEST_PASSWORD = '<account password>'
$env:CYXWIZ_TEST_CENTRAL_SERVER = 'localhost:50051'
$env:CYXWIZ_TEST_CENTRAL_JWT_SECRET = '<central server jwt.secret>'
.	est_job_execution_service.exe "[e2e_signin]"
```

## 6. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Engine: "Invalid or expired auth token" | the secret in `--p2p-secret-file` differs from the central server's `jwt.p2p_secret`, or the node registered under another id (restart the GUI and Apply again) |
| Node never appears in the Engine's list | not registered yet (Apply in the GUI), or it cannot reach the central server address |
| `--doctor` FAIL on a device route | the device's compute route is not verified on this machine; see the Engine's Compute Devices preferences |
| Job refused "Device problem" / "Out of memory" | the node's admission check: the job does not fit or the route is not verified |
| Job refused "compute route arrayfire_oneapi:0 is not verified" while `--doctor` lists another verified route (for example `arrayfire_opencl:0`) | a daemon older than 2026-11-11 checked the wrong route on Intel-only machines; update the node. Jobs are checked against, and train on, the route the daemon activated at startup (or the saved compute preference) |
| Deployed model not loaded, log "the Server Node cannot run extension nodes yet" | the model has an extension node (a user's C++ plugin or Python node) whose code the node does not have; serve it from the Engine for now |
| Daemon exits at start: "No P2P secret" or "P2P secret: ... can be read by other users; run chmod 600 on it" | give it the secret file (`--p2p-secret-file=`), readable by its owner only |
| Daemon exits at start: "--p2p-secret= puts the secret where every user ... can read it" | write the secret to a file and pass `--p2p-secret-file=PATH` instead |
| Daemon exits at start: "Failed to start NodeService gRPC server on 0.0.0.0:50055; is the port in use (another cyxwiz-server-daemon already running)?" | another daemon already owns the node's ports. One daemon per machine: stop the old one (by its PID) or keep using it. Before this check, macOS and Linux let a second daemon share the ports and the GUI talked to either one at random |
| Apply fails with "Failed to connect to Central Server", daemon log "No route to host" | the machine cannot reach the server side (often right after waking from sleep). Check the network, then press Retry: Retry sends Apply again, with the allocations and your sign-in |

## Related

- `docs/usage/` of the central server and of the local ecosystem setup are kept
  with those (private) projects.
