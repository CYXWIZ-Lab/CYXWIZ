---
title: The protocol
description: The gRPC services between the Engine, the server node, the CyxWiz server and CyxCloud, who serves and calls each, and the rules for changing a message.
type: reference
area: internals
audience: contributor
status: stable
since: 1.0.7
owner: internals
last_reviewed: 2026-12-26
related:
  - architecture/overview.md
  - code-layout.md
  - ../concepts/ecosystem.md
---

Every message between CyxWiz processes is defined in
`cyxwiz-protocol/proto/` as protobuf with gRPC services. The
`cyxwiz-protocol` static library (`cyxwiz-protocol/CMakeLists.txt`)
generates the C++ for the files in its `PROTO_FILES` list; the Engine and the
server node both link it. This page maps the services. The protocol is
pre-release: fields marked deprecated in the files are on their way out, and
some messages carry fields no current code reads.

## Who talks to whom

```mermaid
flowchart LR
  E[Engine]
  N[Server node daemon]
  G[Server node GUI / TUI]
  S[CyxWiz server]
  C[CyxCloud gateway]

  E -->|JobService<br/>NodeDiscoveryService<br/>JobReservationService| S
  E -->|JobExecutionService<br/>DeploymentService| N
  E -->|DataStreamService| C
  N -->|NodeService<br/>JobStatusService<br/>JobReservationService| S
  N -->|DataService| C
  G -->|DaemonService| N
```

Sign-in is not gRPC: the Engine and the node sign in through the CyxWiz
server's HTTP sign-in API and send the token they get with their gRPC calls.

The Engine applies a background refresh only while the original sign-in
and server selection are current. Signing out takes effect even if a refresh
is still pending. A late reply cannot change a newer sign-in.

## Services

| File | Package | Service | Served by | Called by |
| --- | --- | --- | --- | --- |
| `common.proto` | `cyxwiz.protocol` | (messages only) | | |
| `job.proto` | `cyxwiz.protocol` | `JobService` | CyxWiz server | Engine (`network/grpc_client.cpp`) |
| `node.proto` | `cyxwiz.protocol` | `NodeService` | CyxWiz server (registration, heartbeat, reports) | Server node (`node_client.cpp`) |
| `node.proto` | `cyxwiz.protocol` | `NodeDiscoveryService` | CyxWiz server | Engine (`grpc_client.cpp`) |
| `node.proto` | `cyxwiz.protocol` | `JobStatusService` | CyxWiz server | Server node (`node_client.cpp`) |
| `reservation.proto` | `cyxwiz.protocol` | `JobReservationService` | CyxWiz server | Engine (`network/reservation_client.cpp`), server node (`node_client.cpp`) |
| `execution.proto` | `cyxwiz.protocol` | `JobExecutionService` | Server node (`job_execution_service.h`) | Engine (`network/p2p_client.cpp`) |
| `deployment.proto` | `cyxwiz.protocol` | `DeploymentService` | Server node (`deployment_handler.h`) | Engine (`network/deployment_client.cpp`) |
| `inference.proto` | `cyxwiz.protocol` | `InferenceService` | Server node (`inference_handler.h`) | Clients of a deployed model |
| `daemon.proto` | `cyxwiz.daemon` | `DaemonService` | Server node daemon (`ipc/daemon_service.h`) | Server node window (`ipc/node_watch.cpp`), commands (`cli/node_commands.cpp`) and terminal interface (`ipc/daemon_client.cpp`) |
| `node_job.proto` | `cyxwiz.nodejob` | (messages only) | | Between the daemon (`job_program.h`) and the program that trains one job (`node_job_main.cpp`), over that program's stdin and stdout |
| `datastream.proto` | `cyxcloud.datastream` | `DataStreamService` | CyxCloud gateway | Engine (`network/datastream_client.cpp`) |
| `cyxcloud_data.proto` | `cyxcloud.data` | `DataService` | CyxCloud gateway | Server node (`cloud_dataset_fetcher.cpp`) |
| `compute.proto` | `cyxwiz.protocol` | `ComputeService` | none in this repository | none |
| `deployment.proto` | `cyxwiz.protocol` | `ModelService`, `TerminalService` | none in this repository | none |

`datastream.proto` and `cyxcloud_data.proto` are copies of the gateway's own
files. gRPC routes by package and service name, so their package and service
names must stay identical to the gateway's.

## The main calls

**Remote training** (`execution.proto`, Engine to node):

| Call | Purpose |
| --- | --- |
| `ConnectToNode`, `DisconnectFromNode` | Open and close a session with the token the reservation gave |
| `SendJob` | Send the job (`JobConfig` from `job.proto`: the graph and its settings) |
| `StreamTrainingMetrics` | One two-way stream for the whole job. The Engine sends `TrainingCommand` (pause, resume, stop, checkpoint request, new hyperparameters, a new job in the same reservation, the reservation's end or extension, dataset file chunks). The node sends `TrainingUpdate` (progress, checkpoint, completion, error, log lines, and requests for dataset files) |
| `DownloadWeights` | Stream the trained weights back |

For raw weights, start at byte zero. The current node reads from the beginning
even when a different offset is requested, so the Engine rejects resume requests.
The Engine treats the requested chunk size (1 MiB by default) as an upper bound.
It checks contiguous offsets, a stable total size, a final marker at exactly that
size, end of stream and successful RPC completion. Only after the staged file
flushes and closes successfully does it replace the destination. An interruption
leaves the previous file in place. The node's weight checksum is a placeholder,
so these checks establish stream completeness only.

For a `.cyxmodel` export, the Engine reads named Float32 parameters from the
completed raw download and packs them into an uncompressed CYXW v3 archive.
The raw Server Node file has a different layout from the archive. Its byte
order and native size field must match the Engine host. A raw file saved with
the panel's `.pt` suffix still uses the node's format. To reopen an exported
model in CyxWiz, choose **CyxModel (.cyxmodel)**.

Dataset files travel on the training stream: the node asks with
`DatasetFileRequest` (dataset name, byte offset to resume from) and the
Engine answers with ordered `DatasetFileChunk` messages carrying the whole
file's size and SHA-256 (`network/dataset_file_server.h` on the Engine,
`remote_dataset_fetcher.h` on the node). A supplied Test input never leaves
the Engine. A dataset that lives in CyxCloud is fetched by the node from the
gateway instead, with an access token the Engine obtained for it.

**Reservations** (`reservation.proto`, Engine and node to the CyxWiz server):
`ReserveNode`, `ExtendReservation`, `ReleaseReservation`, `GetReservation`,
`ListReservations`, `EngineHeartbeat`, `GetActiveReservations` and
`GetReconnectionToken` (to reconnect to a reservation that is still active),
and the end reports `ReportJobCompleteFromNode`,
`ReportReservationEndFromEngine`, `ReportReservationEndFromNode`.
Disconnecting from a node closes the stream but keeps the reservation;
releasing it ends the reservation.

**Nodes** (`node.proto`): the node calls `RegisterNode`, `Heartbeat`,
`ReportProgress`, `ReportCompletion` and `NotifyJobAccepted`. `AssignJob` is
still declared, but no node serves it: jobs come from the Engine that reserved
the node. The Engine finds nodes with `FindNodes`,
`ListNodes` and `GetNodeInfo`.

**Jobs** (`job.proto`): `SubmitJob`, `GetJobStatus`, `StreamJobUpdates`,
`CancelJob`, `ListJobs`, `DeleteJob`.

**Deployment and inference** (`deployment.proto`, `inference.proto`): create,
list, stop and delete deployments and read their metrics; run predictions
with `Infer` and read a model's inputs with `GetModelInfo`. No node serves
`TerminalService`.

**Operator IPC** (`daemon.proto`): status with how busy the machine is, a log stream, jobs,
configuration, resource allocation, the connection to the CyxWiz server, shutdown and restart, between the
daemon and its GUI or TUI on the same machine. `GetStatus` carries the node's
state in words (`NodeStatus`, made in `core/node_status.h`), so every client
shows the same. `ListJobs` answers from the node's one list of jobs
(`core/node_jobs.h`), with the reason a job was stopped or failed. `GetLogs`
gives every line its number, and only the lines after `after` to a reader that
has the others. `SetConfig` answers with `success` when the settings are saved;
`problem` then says what does not work with them yet. `GetDevices` says of each device through which
path jobs use it closed in (`closed_in_path`), and which better one does not work that way
(`open_path`, with the reason in `open_because`); `not_closed_in` in `SetAllocations` is the owner's word
to use that one all the same.

**A job's program** (`node_job.proto`): the daemon starts `cyxwiz-node-job` for each
training job and gives it the graph, its files and its device; then it tells it to
stop, to pause or to write the model. The program reports its batches, epochs and
checkpoints and how the training ended. Each message comes after its length in four
bytes. The daemon takes at most 64 KB at once from the program, and checks the order of
the messages, their numbers and the model file before it uses them
(`JobWords` and `WrongWithModelFile` in `job_program.h`). What makes no sense ends that
job. On Windows the program runs in an AppContainer: `core/closed_in.h` opens its folders to it,
and `ClosedIn` in the Engine's `core/child_process.h` starts it there. With `is_trial` the program
trains one step of the node's standard training test instead of a job: that is how the node finds
out whether a path works closed in (`JobExecutor::TryPath`). It remembers the answer for that
device, driver and build of the node.

**CyxCloud** (`datastream.proto`, `cyxcloud_data.proto`): list, create,
verify, share, publish, report and delete datasets, upload files, create and
revoke access tokens, stream data, and fetch whole files.

## Default ports of the server node daemon

From `cyxwiz-server-node/src/core/backend_manager.h`; each can be changed in
the node's configuration file:

| Port | Service |
| --- | --- |
| 50052 | `JobExecutionService` (Engine connections) |
| 50054 | `DaemonService` (IPC; on `localhost` by default) |
| 50056 | `DeploymentService` (this machine only by default) |
| 50057 | `InferenceService` (this machine only by default) |
| 8082 | HTTP REST API for deployed models (this machine only by default) |

The CyxWiz server's gRPC interface listens on 50051 and its sign-in API on
3002 by default.

## Changing the protocol

The Engine, the node, the CyxWiz server and the gateway are released
separately, so old and new versions talk to each other. Keep every change
wire-compatible:

1. **Never renumber or reuse a field.** A field's number is its identity on
   the wire.
2. **Removing a field:** delete it and add `reserved <number>;` and
   `reserved "<name>";` in its place, so nobody reuses it.
   `JobConfig` in `job.proto` shows the pattern.
3. **Adding a field:** use a new number. Readers that do not know it skip
   it, so give it a meaning where its default (zero, empty, false) means
   "not sent".
4. **Do not change a field's type**, or move it into or out of a `oneof`.
5. **Adding an RPC** is compatible; removing or renaming one breaks older
   callers. Mark it deprecated in a comment for a release first.
6. **Keep the gateway's copies identical** to the gateway's files.
7. **Add the file to `PROTO_FILES`** in `cyxwiz-protocol/CMakeLists.txt`, or
   it is not built.
8. Test both sides of a changed call: the server node's
   `test_job_execution_service`, the Engine's network tests, and a protocol
   round trip where you add one.

## Related

- [Architecture overview](architecture/overview.md)
- [Code layout](code-layout.md)
- [The CyxWiz ecosystem](../concepts/ecosystem.md)
