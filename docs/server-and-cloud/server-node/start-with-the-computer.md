---
title: Start the server node with the computer
description: Let a server node start by itself on Windows, Linux and macOS, keep its computer awake, and know what happens to a job when the computer shuts down.
type: how-to
area: server-and-cloud
audience: operator
status: experimental
since: 1.0.8
owner: server-and-cloud
last_reviewed: 2026-12-27
related:
  - run-a-server-node.md
  - commands.md
  - settings.md
---

A node that starts with its computer is there after every restart, without
anybody typing a command. It remembers its sign-in and what you lend, so it
goes online by itself.

## Switch it on

Start the node once as you want it, [sign in and lend](run-a-server-node.md#start-the-node).
Then type, on the same machine:

```powershell
.\cyxwiz-node.exe service on
```

```text
The node starts when you sign in to Windows and goes online by itself.

  Program    C:\CyxWiz\cyxwiz-server-daemon.exe
  Folder     C:\CyxWiz
  Settings   C:\CyxWiz\config\server_config.yaml
```

- The entry holds what the running node was started with: its program, folder,
  settings file and options. A training group's options stay out, because a
  group ends.
- When no node runs, the command takes the settings file that the daemon would
  find in the folder you type it in, and starts the node too.
- `service off` takes the entry away. A node that runs goes on running.
- `service` alone says how it is, and what is wrong with the entry: for example
  that the program was moved. `service on` puts it right.

A secret is never in the entry: the daemon takes it from
[a file](run-a-server-node.md#what-the-node-needs) only.

## What each system does

| System | When the node starts | Where the entry is | After a crash |
| --- | --- | --- | --- |
| Windows | When you sign in, without a window; [its icon](run-a-server-node.md#the-icon-on-windows) is at the clock | The value **CyxWiz Server Node** under `HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Run`. Task Manager lists it under **Startup apps** | At the next sign-in |
| Linux with systemd | With the computer, before anybody signs in | `~/.config/systemd/user/cyxwiz-server-node.service` | After 15 seconds; after five crashes in ten minutes it is left alone |
| macOS | When you sign in | `~/Library/LaunchAgents/ai.cyxwiz.server-node.plist` | After 15 seconds |

Windows starts the programs of its list one after the other, some seconds apart.
With several of them the node comes last: on our test laptop it was online about
three minutes after the sign-in.

No administrator rights are needed. A node that you stop with
`cyxwiz-node stop` stays stopped until the next start of the computer, or the
next sign-in.

**Windows** starts nothing whose command is longer than 260 characters. With
long folder names or many options `service on` says so: put the options in the
[settings file](settings.md), or the node in a folder with a shorter name.

**Linux** starts your programs without a sign-in only when *lingering* is on
for your user. `service on` switches it on. When the system does not allow
that, the node starts when you sign in, and the command shows what an
administrator can type:

```bash
sudo loginctl enable-linger NAME
```

`service off` leaves lingering as it is, because other programs may need it.

### A graphics card on Linux with nobody signed in

Many distributions give the graphics card to whoever sits at the desktop. With
nobody signed in, only members of the groups `render` and `video` may use it.
When the node trains on the card while you are signed in, and finds no card
after a restart, add your user to both and restart the computer:

```bash
sudo usermod -aG render,video "$USER"
```

## When the node cannot start

Nobody sees a node that starts without a window. Its
[log](commands.md#commands) says what was wrong, also when the node ended
before it was ready: a settings file that is missing or cannot be read, a
missing secret file, or a port that another program has. Only a port for
[models](serve-models.md) does not end it: the node then works on without them.

- Windows: `%APPDATA%\CyxWiz\server-node\logs\server-node.log`
- Linux: `~/.config/cyxwiz/server-node/logs/server-node.log`
- macOS: `~/Library/Application Support/CyxWiz/server-node/logs/server-node.log`

A `logging.file` in the settings file is used instead once the node has read
its settings. On Linux, `systemctl --user status cyxwiz-server-node` shows the
last lines too.

## The computer stays awake

Nobody reaches a node on a sleeping computer, and a job on it stops. So while
others may use the computer, the node asks the system not to go to sleep by
itself. That holds with or without the node's window, from the moment it is
online until you take it offline, sign it out or stop it. After that your own sleep
setting counts again.

- **The screen** goes dark as you set it. Only sleep is held off.
- **On its battery** a laptop goes to sleep as you set it, because a node must
  not empty it. `cyxwiz-node status` then asks you to plug it in. Leave a lent
  laptop on its cable.
- **You decide.** A closed lid, the power button and **Sleep** in the menu work
  as always. To lend a laptop with its lid closed, set the lid to do nothing in
  the system's power settings.

| System | See what holds the computer awake |
| --- | --- |
| Windows | `powercfg /requests`, as administrator |
| Linux | `systemd-inhibit --list` |
| macOS | `pmset -g assertions` |

On Linux the node asks systemd. A desktop with a sleep setting of its own, such
as **Automatic Suspend** in GNOME, may not follow that: switch it off there for
a computer that you lend.

## When the computer shuts down

You sign out, the computer shuts down, or you close the node's console window:
the node ends as with `cyxwiz-node stop`. In this order it

1. stops the job at its next batch and saves a checkpoint,
2. tells the central server and your account that the machine goes,
3. closes its ports and its devices.

Linux and macOS give the node 90 seconds for that. **Windows gives a program
about 5 seconds** and then ends it. For a small model the checkpoint was
written within a second in our measurements, and the whole end took 1 to 5
seconds. A large model on a slow disk can need longer than Windows gives. Then
the job goes on from its last complete checkpoint, and the central server
notices by itself that the machine is gone. To be sure of the last batch, stop
the node first with `cyxwiz-node stop --now`: it waits for the checkpoint.
