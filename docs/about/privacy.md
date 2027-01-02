---
title: What CyxWiz sends over the network
description: Exactly when the Engine, the installer and the server node contact a server, what they send, and what stays on your computer.
type: reference
area: about
audience: user
status: stable
since: 1.0.7
owner: general
last_reviewed: 2026-12-30
related:
  - ../security/index.md
  - ../security/server-node-hardening.md
  - support-and-versioning.md
redirect_from: []
---

**The Engine sends nothing on its own.** It has no telemetry, no usage
statistics, no update check and no crash upload. It contacts a server only
when you sign in, use a cloud or remote feature, download a dataset, install
something, or use a plugin that downloads. This page lists every such contact
found in the source code.

## The Engine

| When | Contacts | Sends |
| --- | --- | --- |
| You sign in (Account) | The sign-in address in your server settings | Your email and password, once, to `/auth/login`. The password is not saved. |
| You stay signed in | The same address | Every 5 minutes the Engine checks the token's expiry on your computer. When less than 2 hours remain it sends the token to `/auth/refresh` for a new one. |
| You open the server settings in **Preferences** | The server address shown there | A request to each CyxWiz service at that address, to say whether it answers. |
| You open the Cloud Browser or the cloud dataset manager while signed in, or load a cloud dataset in Data Input | The CyxCloud gateway | Your sign-in token, then the dataset listings you ask for and the files of a dataset you load or train on. |
| You click **Show files**, **Download** or **Download again** for a Kaggle dataset in Data Input | `api.kaggle.com`, then the storage address that Kaggle gives for a file | The name of the dataset or competition you typed, the version and the names of the files you ticked. Your Kaggle token, when you saved one, goes to Kaggle's own addresses only (`api.kaggle.com` and `www.kaggle.com`), never to the storage address. |
| You click the same buttons for a Hugging Face dataset | `huggingface.co`, then the storage address that Hugging Face gives for a file | The dataset's name, the version and the names of the files you ticked. Your Hugging Face token, when you saved one, goes to Hugging Face's own addresses only (`huggingface.co` and `hf.co`), never to the storage address. |
| You click **Test** on **Preferences > Data sources** | `api.kaggle.com` or `huggingface.co` | The saved token of that provider, to ask whether it is accepted. |
| You share a cloud dataset with a person in the Cloud Browser | The sign-in address, then the CyxCloud gateway | The email address you typed and your sign-in token, to `/users/find`; then the found account's id, what they may do, and the address as the label only you see. |
| You make a cloud dataset public | The CyxCloud gateway | The description, the license and your confirmation. Every signed-in account can then read the data and sees your username. |
| You use **Server Connection**, reserve a node or train remotely | The central server, then the reserved server node | Your sign-in token and the reservation; the job (the graph and its settings) and its dataset to the node, or the dataset to CyxCloud. Metrics and the trained model come back. |
| You deploy a model to a server | The central server and the deployment server you choose | The deployment request: the model and the settings you chose. |
| You run `pip install` in the console or Python settings | The Python package index pip is set to use | What pip sends. |
| You run a Python script | Whatever the script contacts | Whatever the script sends. |
| You click a Help link, **Create an account** or a download link | Your web browser opens the page | Nothing from the Engine itself. |

Requests to Kaggle and Hugging Face carry the user agent `CyxWiz-Engine/1.0`
and nothing else about you or your project. Where their tokens are kept
depends on your system; see
[Where a token is kept](../main-window/preferences.md#where-a-token-is-kept).

The sign-in token is stored on your computer in `session.json`:
`%APPDATA%\CyxWiz\Engine` on Windows and `~/.cyxwiz/Engine` on Linux and
macOS, where only your user can read it (the folder is `0700`, the file
`0600`).

### Plugins that ship with CyxWiz

| Plugin | When | Contacts | Sends |
| --- | --- | --- | --- |
| MuJoCo | You download a model from the model list | GitHub (`api.github.com`, `raw.githubusercontent.com`) | Requests for the model's files, with the user agent `CyxWiz-Engine/1.0` |
| Assistant (not in the release packages; only in a build from source with the assistant plugin turned on) | You ask it a question in the Console's **Agent LLM** session | A model runtime on this computer only (`localhost` or `127.0.0.1`; other addresses are refused) | Your question and the context it gathered |

When you send a command in **Agent LLM**, the Engine hands a snapshot of the
workspace (the project folder, the open graph's path, the selected node,
and the Studio Debugger and training context) to every loaded plugin, not
only to the assistant.

A plugin you install yourself can do what its code does; see
[Plugins, Python nodes and opened files](../security/untrusted-files-and-plugins.md).

## The setup and the installer

- **cyxwiz-setup**, when you run it, downloads the CyxWiz Installer from the
  GitHub release and checks its signature.
- **The installer** reads the signed package list (the catalog) it came with.
  It downloads a newer catalog only when you click **Refresh catalog** or
  **Check for updates**, and downloads GPU packs only when you install or
  update them. These requests use the user agent
  `CyxWiz Backend Pack Service/1.0`.

## The server node

When you sign in on a server node and choose what you lend, the node sends the
central server:

- your sign-in (a code that you enter on the website, or your email and
  password once; then the token, renewed when half of its 24 hours have
  passed);
- its registration: a node name, the number of CPU cores, total and free
  memory, its local network address, each device's model and memory, the
  shares you lend, and its measured benchmark;
- heartbeats with its status and free memory. The status also says when you use
  the lent graphics card yourself, never with which program, and people who look
  for a machine then see "Busy with its owner's own work". Go offline, or keep the
  machine on offer meanwhile (`cyxwiz-node set offer-while-in-use yes`), and it is
  not said;
- the result of each job and the end of each reservation.

After a restart it does so by itself, until you lend none of its devices or
sign it out.

Jobs and their data come to the node from the Engine or from CyxCloud and
are kept in the node's data folder. To serve ONNX models the node uses
Microsoft's ONNX Runtime; Microsoft documents that its official Windows
builds can emit trace events to the Windows diagnostic system, which sends
them to Microsoft according to your Windows diagnostic data settings. The
node does not turn these events off today.

**Work offline** on the node's sign-in card keeps the node local: it does not
register with the central server, is not listed and cannot be reserved.

## What stays on your computer

- Projects, graphs, datasets, trained models and checkpoints, unless you
  upload them or train remotely.
- Logs, the Engine's settings and preferences, plugin permission choices and
  Python node approvals.
- Crash dumps that Windows writes, and diagnostic bundles you build in the
  Engine: they are files for you to share, never uploaded.

## Related

- [How CyxWiz handles security](../security/index.md)
- [Harden a server node](../security/server-node-hardening.md)
- [Support and versions](support-and-versioning.md)
