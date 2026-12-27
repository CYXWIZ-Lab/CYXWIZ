---
title: Harden a server node
description: What a CyxWiz server node exposes on the network, which services check who is calling, the limits today, and the steps that protect a node now.
type: explanation
area: security
audience: operator
status: stable
since: 1.0.7
owner: server-and-cloud
last_reviewed: 2026-12-27
related:
  - index.md
  - report-a-vulnerability.md
  - ../about/privacy.md
redirect_from: []
---

A server node runs training jobs that other people send to it. This page
lists what the node daemon (`cyxwiz-server-daemon`) opens on the network,
what each service checks, and what you must do to keep the machine safe
today. Read it before you lend a machine outside your own network.

## What the daemon listens on

Defaults, from the daemon's built-in configuration. A config file or the
command line can change each address.

| Port | Service | Bound to | Checks the caller |
| --- | --- | --- | --- |
| 50052 | P2P job service: the Engine connects here to send a job | `0.0.0.0` | Yes: a reservation token signed with the P2P secret |
| 50054 | IPC for the node's own GUI | `localhost` | No (local only) |
| 50056 | Deployment service | `127.0.0.1` | No (local only) |
| 50057 | Inference service (gRPC) | `127.0.0.1` | No (local only) |
| 8082 | Inference REST API | `127.0.0.1` | No (local only) |

The node also connects out: to the central server (registration,
heartbeats, job results), to the sign-in service (token renewal) and, for
jobs that use cloud datasets, to the CyxCloud gateway.

## What is protected

**Engine connections (port 50052).** Every connection must carry a token the
central server issued for one reservation, naming this node and the end of
the reservation. The node checks its signature with the **P2P secret**, its
expiry, the job and the node id, and refuses anything else ("Invalid or
expired auth token"). With no validator configured, the node refuses every
token. Commands sent later on the connection, such as a reservation
extension, are checked the same way.

**The P2P secret.** The daemon does not start without it. It reads the
secret from a file (`--p2p-secret-file=` or `network.p2p_secret_file`), never
from the config itself, and outside Windows refuses a file that other users
can read. Passing the secret on the command line is refused, because every
user of the machine could read it in the process list.

**Sign-in.** The daemon signs itself in with your CyxWiz account: with a code
that you allow on the website, so that no password is typed on the machine, or
with an email and a password, which are never saved. It keeps the session token
in `node.json` (in `%APPDATA%\CyxWiz\server-node` on Windows) and renews it, so
that it goes online by itself after a restart. The window keeps no sign-in.
Outside Windows the file is readable by its owner only (mode 600); on Windows the rights of the user's profile
folder count. The token is not encrypted: whoever can read the profile of the
user who runs the node can use the sign-in. **Sign out** while the node runs
removes it. The file names the central server and the accounts service that the
sign-in is for, and the node shows it to no others. An earlier window kept a session of its own in `auth.json` beside
`node.json`: delete that file.

**One daemon per machine.** The daemon takes its ports exclusively and stops
if another daemon holds them.

## Limits today

State these to anyone who sends jobs to your node:

- **The deployment service (50056) and inference services (50057, 8082) do
  not check who is calling.** They answer this machine only, unless
  you set their address to a network; the daemon's log then warns at start.
- **The REST API checks no API key**, and it answers requests from any web
  origin (`Access-Control-Allow-Origin: *`). `deployment.enabled: false` keeps
  it, model deployment and inference closed.
- **The node's own ports have no TLS**, so jobs, data and tokens to and from
  the node travel unencrypted.
- **No sandbox.** Jobs run inside the daemon's process with the daemon's
  user rights. Jobs are graph descriptions and data, not code: a node cannot
  run C++ plugin or Python nodes from a job ("the Server Node cannot run
  extension nodes yet").

## Harden the node now

1. **Run the daemon as its own, unprivileged user.** Never as an
   administrator or root. Give that user only the node's folders.
2. **Firewall everything but the P2P port.** Allow inbound 50052 only from the
   networks your Engine users connect from. The other ports answer this
   machine only; if you serve models to a network you control, open them only
   to that network.
3. **Keep the IPC port local.** Leave `network.ipc_address` (`--ipc-address`) at
   `localhost:50054`. The port does not check who asks, and whoever reaches it
   steers the node. The daemon's log warns at start when it answers other machines.
4. **Protect the secret file.** Readable by the daemon's user only
   (`chmod 600` on Linux and macOS; on Windows, restrict the file's
   permissions to that user). Rotate it with the central server's operator
   if it may have leaked.
5. **Check the machine** with `cyxwiz-server-daemon --doctor` before you lend
   it, and keep the node on the newest release (see
   [Support and versions](../about/support-and-versioning.md)).
6. **Watch the daemon's log** for refused tokens ("Invalid or expired auth
   token", "SendJob rejected").

## Related

- [How CyxWiz handles security](index.md)
- [What CyxWiz sends over the network](../about/privacy.md)
- [Report a vulnerability](report-a-vulnerability.md)
