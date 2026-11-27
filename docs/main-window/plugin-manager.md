---
title: Plugin Manager
description: The panel that lists your plugins and Python node bundles, starts, stops and unloads plugins, and asks for plugin permissions.
type: reference
area: plugins
audience: user
status: stable
since: 1.0.7
owner: plugins
last_reviewed: 2026-11-27
related:
  - ../usage/extension_nodes.md
  - ../security/untrusted-files-and-plugins.md
  - ../sdk/get-started/first-cpp-plugin.md
  - ../sdk/guides/data-plugins.md
redirect_from: []
---

The **Plugin Manager** lists the plugins loaded in the Engine, one card per
plugin, and the Python node bundles below them. From it you install a plugin
from a folder, start or stop it, unload it, and choose whether it loads when
the Engine starts.

Open it from **Apps > Plugin Manager**, from **View > Panels**, or from the
plug icon in the sidebar (group *Extensions*).

For writing a plugin, see [Your first C++ plugin](../sdk/get-started/first-cpp-plugin.md).
For Python node bundles and their **Approve code...** step, see
[Your own nodes](../usage/extension_nodes.md).

## Toolbar

| Control | What it does |
| --- | --- |
| **Search plugins...** | Filters the list as you type. A plugin matches when its name, id, author or description contains the text, in any case. The same text filters the Python node bundles. With no match, the list says *No plugins match '&lt;text&gt;'*. |
| **Refresh** | Loads every plugin found in your user plugin folder and in the Engine's own `plugins` folder, starts them, and rescans the Python node bundles. Plugins already loaded are skipped. |
| **Install...** | Opens **Install Plugin**: enter or **Browse** to a folder that holds `plugin.json`, then press **Install**. The install runs in the background; **Cancel** stops it. Errors appear in **Install Error** with **OK**. The messages are listed in [Load it in the Engine](../sdk/get-started/first-cpp-plugin.md#4-load-it-in-the-engine). |

With no plugin loaded, the list says *No plugins loaded.*

## The plugin card

Each card shows, from the top:

| Part | What it shows |
| --- | --- |
| State dot | The plugin's state, by colour: green for **Initialized** or **Active**, yellow for **Loaded**, red for **Failed**, grey for **Disabled**. Hover the dot for *State: &lt;state&gt;*. |
| Name and version | The plugin's name, and its version (`v1.2.0`) at the right. |
| **Author:** | The author from `plugin.json`, when there is one. |
| Description | The description from `plugin.json`. |
| **ERROR:** | For a **Failed** plugin, why it failed (for example a missing dependency or *OnLoad() returned false*). |
| **Adds:** | What the plugin contributes: windows, trainable nodes, simulation nodes (with their node categories), dataset formats and analytics, for example *Adds: 1 trainable node (Activations)*. |
| **Load when the Engine starts** | Ticked, the Engine loads this plugin at every start. The line under it says what happens after a restart, for example *After a restart its nodes show as not installed until you load it here.* |
| Permission badges | One badge per permission the plugin asks for (see below). |
| Action buttons | Depend on the state (see below), then **Unload**. |

### Permission badges

A badge is a label, not a button. Hover it for what the permission allows.
The dot is red for the four permissions you must approve and green for the
others.

| Badge | Allows | Needs your approval |
| --- | --- | --- |
| **File System** | Read and write files on your computer | Yes |
| **Network Access** | Make network connections to remote servers | Yes |
| **System Commands** | Execute system commands and processes | Yes |
| **Python Execution** | Run arbitrary Python code in the embedded interpreter | Yes |
| **GPU Compute** | Access GPU compute resources | No |
| **Dataset Access** | Access and modify loaded datasets | No |
| **Training Hooks** | Hook into the training pipeline | No |
| **UI Modification** | Add custom panels and nodes to the UI | No |

What each permission does and does not limit is in
[Untrusted files and plugins](../security/untrusted-files-and-plugins.md).

### Actions

The button before **Unload** depends on the plugin's state:

| State | Button | What it does |
| --- | --- | --- |
| **Initialized** or **Active** | **Disable** | Shuts the plugin down and marks it **Disabled**. It stays loaded. |
| **Loaded** | **Initialize** | Starts the plugin. If it asks for permissions you have not decided yet, the **Plugin Permissions** dialog opens first. |
| **Failed** | **Retry** | Tries to start the plugin again. |
| **Disabled** | **Enable** | Starts the plugin again. |

**Unload** removes the plugin at once, without asking: its nodes, windows,
formats and hooks go, and it is taken off the plugins loaded at start. A
graph that uses its nodes shows them as **Not installed** until you load the
plugin again. To load a new build of a plugin, **Unload** it, then
**Install...** the same folder. While a trained model still uses the
plugin's nodes, restart the Engine instead of pressing **Unload**.

## Status line

The line at the bottom counts the plugins and their states, for example
*3 plugins: 2 active, 1 failed, 0 disabled*. **Active** counts both
**Initialized** and **Active** plugins; a **Loaded** plugin is in the total
only.

## Plugin Permissions dialog

When a plugin starts and asks for **File System**, **Network Access**,
**System Commands** or **Python Execution** that you have not decided for
this version of the plugin, the Engine opens **Plugin Permissions** before
the plugin runs. The other permissions are never asked.

The dialog, headed *Plugin Permission Request*, shows the plugin's name,
author and version, then one checkbox per permission. Hover **(?)** beside a
permission for what it allows. Every box starts unticked.

1. Tick the permissions you allow.
2. Press **Allow Selected** to allow the ticked ones and deny the rest, or
   **Deny All** to deny them all.

The Engine then starts the plugin. It refuses every service that needs a
denied permission, so a plugin that cannot work without one may end up
**Failed**; its card then says why. Your decisions
are saved per plugin id and version in `plugin_permissions.json` (in
`%APPDATA%\cyxwiz\` on Windows, `~/.cyxwiz/` elsewhere), so the dialog asks
again for a new version. Several plugins waiting for approval are asked one
after another.

## Python node bundles

Below the plugins, the Plugin Manager lists the Python node bundles it found,
with their status, **Approve code...**, **View code** and **Details**. They
are described in [Your own nodes](../usage/extension_nodes.md#python-node-bundles).
