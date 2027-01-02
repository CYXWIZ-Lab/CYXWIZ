---
title: Security notes for server operators
description: What protects a server node, CyxCloud and their clients today, what does not yet, and how to run a node safely meanwhile.
type: explanation
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.7
owner: server-and-cloud
last_reviewed: 2027-01-02
related:
  - ports.md
  - server-node/run-a-server-node.md
  - cyxcloud/tls.md
  - ../distributed-training/limits.md
---

Remote training and the server node are experimental. This page says what
the current build protects and what it does not, so you can decide where to
run a node. Until the gaps below are closed, run server nodes only on
machines and networks you control, for people you trust.

## What is protected

- **Reserved training sessions.** The Engine connects to a node's P2P port
  with a token the central server signed for that reservation. The node
  checks the signature with the server's public key, which makes no token, and
  refuses a missing, invalid or expired one. The session ends at the reservation's end time on the
  node's own clock: the node checkpoints and stops a running job, and an
  extension only moves that time when a new signed token says so.
- **A job and its model belong to one reservation.** Only the Engine that
  holds the reservation can follow the job and download the model it trained.
- **The files of the node's computer stay out of a job.** A job trains only on
  data that the Engine sends or that CyxCloud delivers for it. A graph that
  names any other file to read or write is refused.
- **Nothing stays for good.** The node deletes a job's data when the job ends,
  its model when the reservation's token has run out (five minutes after the
  reservation), and the checkpoints of an unfinished job after seven days. When a job's program
  kept the node out of a folder, the node's log names the folder; an administrator can delete it.
- **A job cannot send the node elsewhere.** The node reads cloud data only from
  the CyxCloud of its own server, whatever address a job names.
- **A job's word is not enough for device memory.** The program that trains the job
  counts what the graph needs before it trains it, and the node refuses a job that
  needs more than you lend. The count is an estimate; the log names the layers that it knows nothing of.
- **Datasets do not fill the disk.** The node takes no data that would leave less than
  a tenth of its disk free, or 10 GB on a large one, and is not offered while it has
  no room.
- **No user code runs on a node.** A graph arrives as node types and
  parameters. A graph or model with an extension node (a C++ plugin node or
  a Python node) is refused, and data preparation steps the node cannot run
  are refused before training.
- **A job that breaks off ends alone.** Each job trains in a program of its own.
  When that one fails or makes no sense, its job ends and its sender hears why; the
  node and its other jobs go on. The program is given no sign-in, no server address and
  no token of the node. The node looks at all it says before it believes it. Only the part
  that a node trains in a training group still trains inside the node itself.
- **On Windows and Linux a job is closed in.** Windows runs the job's program in a container
  (an AppContainer); on Linux the program is under rules of the kernel that it cannot take off
  again (Landlock, and a filter of system calls):
  - It reads and writes the job's own folders: the data that was sent for it, its checkpoints,
    its model, and what the jobs of its reservation compiled for the device.
  - It reads the node's program and libraries, and what the system has for every program. On
    Linux that is the system's libraries and shared files, the drivers of cards, and what the kernel
    says of the computer. On Windows it is Windows itself, Program Files, and parts of the registry, among them
    the names of files you opened lately, what you typed into the Run box, and the variables set for
    your Windows account. Keep no keys or passwords in those variables.
  - It cannot read your other files or the node's settings and sign-in, open a connection (also not
    to this computer), start a program, look into another program, or see the clipboard and the
    windows of others. On Linux it can find out whether a file is there whose full name it
    knows, and what a list of files shows of it: its size, its dates and its owner. On Windows, files on a FAT or exFAT drive, such as most USB sticks,
    have no such protection: leave none in the computer.
  - Its [memory and what it writes to the disk](server-node/settings.md#what-a-job-may-take) have a
    limit.

  A node that cannot do this takes no jobs, and says so. It also tries each device that you lend:
  one that does not work closed in is not lent, until you
  [switch it on by hand](server-node/run-a-server-node.md#devices-that-do-not-work-closed-in). Jobs on
  that device then have all the rights of your account on this computer.
- **Dataset access.** A CyxCloud dataset reaches a node only with an access
  token scoped to that one dataset and valid until the reservation ends plus
  a few minutes. Streamed files are checked whole (byte count and SHA-256)
  before use.
- **Clients and the server side.** An `https://` [server address](server-address.md)
  is always checked against trusted certificates (or the CA you give);
  plain `http://` is refused to anything but this machine or a private
  network. No client has a switch that skips the check.

## What is not protected yet

| Gap | What it means for you |
| --- | --- |
| **Deployment, inference and the HTTP API do not check callers.** Ports 50056, 50057 and 8082 have no TLS and check no key. They answer this machine only, until you set their address to a network. The HTTP API refuses requests that a web page makes. | Leave them on this machine, or turn them off with `deployment.enabled: false`. Open them only to clients you trust. |
| **Jobs are not closed in on macOS.** There, and elsewhere with `jobs.closed_in: false` or on a device that you lend without closing jobs in, a job's program (`cyxwiz-node-job`) has the rights and the network of the daemon's user: it could read the node's files. The part that a node trains in a training group is not closed in on any system. | Run the daemon as an ordinary user with no access to data you would not share, on a machine set aside for it. Never run it as root or administrator. |
| **No TLS on the node's own ports.** The P2P, deployment, inference and HTTP ports are plain. | Keep node traffic on a private network or a VPN. |
| **No limit on a running job's share** of processor time, and on macOS of ordinary memory and the disk. On Windows and Linux the limits are for jobs that go wrong; they do not stop one that is made to slow the computer down. | A large or malformed graph can slow the computer down until the reservation ends. |
| **CyxCloud storage nodes**: their shard port is plain on the network; the shared secret that guards it travels in clear. | Keep storage nodes and the gateway on a private network. See [CyxCloud architecture](cyxcloud/architecture.md#who-a-node-is). |
| **Payments are not live.** Reservations show a price but nothing is charged or paid. | Do not offer a node to strangers expecting to be paid. |

## Run a node safely meanwhile

1. Use a machine (or a virtual machine) that holds nothing private.
2. Create an ordinary user for the daemon and start it as that user.
3. In the firewall, allow 50052 from the machines whose Engines will train
   here. The other ports answer this machine only. See [Ports](ports.md).
4. Prefer a private network or a VPN between the Engine, the node and the
   server side, and an `https://` server address.
5. Stop the daemon when you are not lending the machine.

## Report a problem

Report security problems as the repository's `SECURITY.md` asks, not in a
public issue.
