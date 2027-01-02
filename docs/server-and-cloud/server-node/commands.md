---
title: Server node commands
description: Every command of cyxwiz-node, the program that shows and controls a server node from a terminal or a script, with its options and exit codes.
type: reference
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.8
owner: server-and-cloud
last_reviewed: 2026-12-30
related:
  - run-a-server-node.md
  - start-with-the-computer.md
  - settings.md
  - sign-in.md
  - serve-models.md
---

`cyxwiz-node` shows and controls the server node that runs on this machine. It
does what the window does, without a window: over SSH, on a machine with no
desktop, and in scripts. It lies beside `cyxwiz-server-daemon` and asks it, so
the daemon must run; see [Run a server node](run-a-server-node.md).

```powershell
.\cyxwiz-node.exe status
```

```text
Online and free
  Ready for the next job. People with a CyxWiz account can reserve this machine; the node takes their job by itself.

  Server     cloud.example.com, answers
  Lending    NVIDIA GeForce RTX 3060, 10,240 MB
  Last job   Speech commands: Finished (Today 17:05, 31 min)
  Starts     when you sign in to Windows
```

## From a new machine to the first job

```bash
./cyxwiz-node check-devices      # some minutes: which devices train correctly, and how fast
./cyxwiz-node sign-in            # shows a code: enter it on the website and allow this machine
./cyxwiz-node devices            # what the machine has
./cyxwiz-node lend gpu           # the machine is offered to others from here on
./cyxwiz-node service on         # and it starts with the computer
./cyxwiz-node status
```

The node remembers all of it: after a restart it goes online by itself.

## Commands

| Command | What it does |
| --- | --- |
| `status` | How the node is doing, with the reason and the next step, its server, what it lends, the job that runs or ran last, and whether it starts with the computer. The states are on [Run a server node](run-a-server-node.md#how-the-node-is-doing). |
| `devices` | The machine's devices, numbered: whether each passed its check, the way jobs use it and whether they are closed in, its measured speed, and what you lend of it. |
| `lend DEVICE` | Lends a device; the others stay as they are. `DEVICE` is its number, `cpu`, `gpu`, or a part of its name. `--memory MB` lends some of a card's memory, `--threads N` some of the processor's threads. Without them the node keeps your last choice, or lends all but a part that it leaves to you. |
| `lend DEVICE --not-closed-in` | Lends a device also where jobs on it [cannot be closed in](run-a-server-node.md#devices-that-do-not-work-closed-in): they have all the rights of your account on this computer. Without the option jobs are closed in, and a device that does not work that way is refused with the reason. |
| `lend DEVICE off` | Does not lend it any more. After the last one the node is not offered to others; while somebody uses the machine that one needs `--now`. |
| `check-devices` | Checks every device: each trains small tests, and the results are compared with known answers. Then it measures the speed of those that passed and, on Windows and Linux, tries whether they work closed in. It takes some minutes, and the node takes no job meanwhile. It does not begin while a job is there or somebody has the machine reserved. `check-devices --stop` ends it; what it has not finished keeps its earlier result. |
| `offline` | Nobody new gets in, and the server is told at once. Whoever has the machine reserved keeps it to the end of the reservation, also when they extend it. It counts over a restart. |
| `online` | Others can reserve the machine again. |
| `set offer-while-in-use yes` | Others can reserve the machine also while [your own programs](run-a-server-node.md#when-you-use-the-machine-yourself) keep its graphics card busy. `no`, as it is from the start: not meanwhile. It counts at once. |
| `jobs` | The last ten jobs, how each ended and why. `--last N` shows as many as you say. |
| `stop-job [ID] --now` | Stops the job that runs, with a checkpoint. With several jobs, give the id it prints. Without `--now` it only says that this [lowers the machine's reputation score](run-a-server-node.md#leaving-a-reservation-early). |
| `logs` | The last 20 lines of the node's log. `--last N`, `--level warning` (only warnings and errors; also `debug`, `info`, `error`), `--follow` (goes on until Ctrl+C; when the node stops it ends with 3). |
| `models` | The [models that the node serves](serve-models.md) to programs on this computer: since when each answers, where it runs, its memory, its requests and the mean time of one; or why it could not be loaded. Then the address that programs call. When the node serves none, it says why. |
| `models stop NAME` | Takes a model out of the memory. `NAME` is the one in the list, or its id. Its file stays. |
| `sign-in` | Shows an address and a code, and waits until you have entered the code there and allowed the machine. See [Sign in with a code](sign-in.md#sign-in-with-a-code). Your account then lists the machine under [Devices](sign-in.md#your-machines-on-the-website). It works without a terminal, and with `--node` for another machine: nothing secret passes through it. |
| `sign-in --password` | Asks for the email and password instead. The password does not show, and it cannot be given on the command line, where every user of the machine could read it. Only on the node's own machine. |
| `sign-out` | Signs the node out, and takes the machine out of the central server's list and off your account's **Devices** page. While somebody uses the machine it refuses; `--now` does it all the same. |
| `stop` | Ends the node, and waits until its jobs have their checkpoints and its ports are free. While a job trains or the machine is reserved it refuses and says what [leaving a reservation early](run-a-server-node.md#leaving-a-reservation-early) costs; `--now` ends it all the same, and the job keeps a checkpoint. |
| `service on` | The node starts with this computer from now on: on Windows and macOS when you sign in, on Linux before that. It starts now too when none runs. See [Start the server node with the computer](start-with-the-computer.md). |
| `service off` | It does not any more. A node that runs goes on running. |
| `service` | How it is: what would start, and what is wrong with it. Only on the node's own machine, as `on` and `off`. |
| `help` | The list of commands. |

## Options for every command

| Option | Meaning |
| --- | --- |
| `--json` | The node's whole answer as JSON, for a script. `logs --json` writes one line for each entry. `sign-in --json` writes two: `address`, `code` and `seconds` at once, then `success` with the `account` or the `errorMessage`. |
| `--node ADDRESS` | Another address than `localhost:50054`; it matches the daemon's `--ipc-address`. |

An option takes its value after a space or `=`: `--threads 4`, `--threads=4`.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Done |
| 1 | The node refused, or it did not work; the reason is on the error output |
| 2 | The command was written wrongly; nothing was asked |
| 3 | No node answers at that address |

```bash
# Nobody new gets in while the backup runs. A node that lends nothing says that
# nobody can reserve it and ends with 1, and the backup runs all the same.
./cyxwiz-node offline
./backup.sh
./cyxwiz-node online
```

## Lending some of the processor

`lend cpu --threads 4` keeps the whole node, with the jobs it trains, to four
of the processor's threads, on Windows and Linux. The first threads stay yours.
macOS cannot limit a program's threads, so there the processor is lent whole or
not at all; the same holds on Windows for a machine with more than 64 threads.
There a smaller number is refused, and the window shows "All 8 threads" without a
field.

- With only a graphics card lent there is no limit: preparing the data for it may
  use the whole processor.
- The processor's speed is measured on the threads that are lent. After a change
  of their number, `check-devices` measures it anew.
- After a higher number, restart the node (`cyxwiz-node stop`, then start it) so
  that all of its parts use the new threads.
