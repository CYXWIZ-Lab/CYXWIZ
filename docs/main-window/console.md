---
title: Console and logs
description: The Console panel's sessions (Logs, Commands, Agent LLM, the local shells), log levels and categories, log export and the log files.
type: reference
area: general
audience: user
status: experimental
since: 1.0.7
owner: main-window
last_reviewed: 2026-12-16
related:
  - status-bar.md
  - ../user-guide/scripting/python-console.md
  - ../troubleshooting/crash-dumps-and-logs.md
  - ../reference/error-messages.md
  - ../security/untrusted-files-and-plugins.md
redirect_from:
  - ../usage/console_logs.md
---

The **Console** (bottom dock) holds sessions as tabs. **Logs** lists what
the Engine logs, newest last; **Commands** answers questions about the
logs, the devices and training; the **Python REPL** is described in
[Use the Python console](../user-guide/scripting/python-console.md).

## Sessions

**+** at the right of the tab bar (**New Console session**) opens the
**New Console Session** list:

| Session | Needs a project | Tabs | What it is |
| --- | --- | --- | --- |
| **Python REPL** | Yes | One | Python, see [Use the Python console](../user-guide/scripting/python-console.md) |
| **Agent LLM** | Yes | One | Questions to an assistant plugin, see [Agent LLM](agent-llm-and-shells.md#agent-llm) |
| **Commands** | No | One | See [Searching from Commands](#searching-from-commands) |
| **Logs** | No | One | The Engine's log; open when the Engine starts |
| **PowerShell**, **Git Bash**, **Command Prompt** (Windows); **Shell** (Linux, macOS) | Yes | Any number, numbered (**PowerShell 1**, **PowerShell 2**) | A terminal in the project folder, see [Local shells](agent-llm-and-shells.md#local-shells) |

- Without an open project, the project sessions are greyed out: "Open a
  project to create this session."
- Picking a one-tab session that is already open brings its tab to the
  front.
- A dot on a tab means new output in a session you are not looking at; a
  red number counts its new errors.
- The **x** on a tab closes the session. With none left the bar says **No
  active session**.
- Closing the project, or opening another, closes its Python REPL, Agent
  LLM and shell sessions.

## The log files

The messages also go to `engine_log.txt` in your logs folder
(`%LOCALAPPDATA%\CyxWiz\Engine\logs` on Windows; a development build keeps
it in its build folder; see
[Where the Engine keeps your files](../reference/user-files.md)). Each
start keeps the four before it as `engine_log.1.txt` (the previous launch)
to `engine_log.4.txt`, so the log of a launch that crashed is still there
after the restart.

## Levels

The chips above the list count and show each level: **Trace**, **Debug**,
**Info**, **Warn**, **Error**, **Critical**. Click a chip to hide or show
that level. **Search messages** filters by text; the structured filter
takes expressions such as `level >= warn and category = "device"`.
**Pause** stops the list from moving, **Auto-scroll** follows new messages.

- **Info**: what happened, once per action: a run started and finished,
  each node's outcome (a check passed with its count, an SQL step's rows in
  and out, a Data Input's rows), a node completed.
- **Debug**: the detail behind it: every node starting, each dataset
  registered or added to the catalog, which operator ran a node, the
  pipeline sent to the executor (one line of JSON), canvas selection.
- **Warn** and **Error**: something needs a look.

At start the Engine writes one Info line per step (the Engine and its
folder, the compute backend, the devices, the window, the plugins, Python,
the project and its files, the account and the network). The detail behind
each step (fonts, panels, each device and plugin path, Python's paths) is
at Debug. Nothing is logged while the Engine is idle.

## Categories

Each line has a **category** naming the part of the Engine it comes from:

| Category | Lines about |
| --- | --- |
| `engine` | The Engine itself |
| `compute` | Back ends, ArrayFire, the saved compute choice |
| `device` | The compute devices |
| `ui` | The window, fonts, panels |
| `plugin` | Plugins |
| `python` | Python |
| `project` | The project and its files |
| `account` | Your account |
| `network` | Servers and connections |
| `training` | Training runs, checkpoints, generation previews |
| `data` | Datasets |
| `graph` | The graph |
| `system` | Lines no rule names yet |

A plugin's own lines carry its logger's name. Filter by category, for
example `category = "training" and level >= warn`.

## The list and the details

While Logs is hidden, its badge counts new errors and critical events. Opening Logs clears the count. During a burst, the count can include older events that have already left the buffer.

The list shows **Time**, **Level**, **Category** and **Message**, one line
per event. **Source** and **Code** appear when a shown row has a value for
them (Source only for a logger other than the Engine's own). A cell with
nothing to say stays blank.

- **Time** is the local time in a fixed-width font; hover it for the UTC
  time and the date.
- **Message** is the first line of the event. Pairs written as `key=value`
  (a training step's `seq_loss=60.4670`) show as a muted key and a
  highlighted value. A message that goes on ends with "..."; select the
  row to read all of it.
- **Identical consecutive lines** fold into one row that ends with how
  many there were; hover the count for the first and last time.
- **A run's lines sit under a header.** A line logged from a task's
  thread carries the task; when a training run starts, the lines its
  thread logs carry the run and its device as well, and the list puts a
  header above them: the run id, the executor, the device and
  the start time. A line from another thread (a task notification) can sit
  between the run's lines without repeating the header; a line from another
  run opens that run's header. The header's run is the one in the **Run** and **Device** filters. Tick
  **Show Run and Device columns** in **Actions** to see the two as columns
  as well.

Click a row for its details: beside the list when the Console is wide (the
list keeps its height), under it otherwise. They show:

- the whole message in a field you can select from;
- a JSON ending formatted (tick **Show raw** for it as written);
- the fields in four groups, **When** (local and UTC time, sequence),
  **Where** (run, task, device, node, dataset, thread), **What** (level,
  category, source, event, codes, phase, component and the event's own
  details) and **Source** (the file, line and function of the logging
  call); click a value to copy it;
- **Copy message**, **Copy row** and **Copy as JSON**.

Esc or **Close** closes them.

The status line under the toolbar says what the list shows in one sentence,
for example "Live · showing all 1,915 events kept". Hover the sentence for
the counts: events retained against the capacity, evicted, dropped,
rejected, suppressed and the high-water mark.

## The Actions menu

**Actions** on the Logs toolbar holds:

- **Copy selected row** (Ctrl+C) and **Copy filtered rows** (the rows
  shown, up to 1,000);
- **Export...**, see [Export the logs](#export-the-logs);
- **Clear view** hides the rows so far without deleting them; **Show
  retained** brings them back; **Reset filters** clears the search, the
  levels, the field and structured filters and the selection;
- **Show Run and Device columns**, off by default: the run header and
  the details carry them;
- **Open log file** and **Show log file in folder** (`engine_log.txt`).

## Export the logs

**Actions > Export...** freezes the rows that match the current filters
and opens **Export runtime logs**. Its first lines say how many rows are
shown and matched, and the filter.

- **Filtered rows** or **Selected row** (the row selected when you opened
  the dialog; greyed out when none was).
- **JSON Lines** (`.jsonl`, the default) or **Readable text** (`.txt`).
- **Redaction**: **Secrets**, **Paths**, **Dataset names**, **Query text**
  and **Python/package output**, all ticked when the dialog opens. A ticked
  kind is replaced by a marker such as `[REDACTED_PATH]` or
  `[REDACTED_DATASET]`. **Shareable preset** ticks them all; **Raw preset**
  clears them all, and the dialog warns that the file may then contain
  credentials, local paths, dataset names, queries or Python output.
- **Preview**: one row as **Original** and **Exported**.

**Save export...** asks where to save (the project's `exports` folder,
`runtime_logs_<number>.jsonl` or `.txt`) and writes the file as a
[background task](background-tasks.md). Logs then says "Exported n runtime-log event(s) to ..."
with **Show in folder** and **Dismiss**. **Cancel** closes the dialog. The
file stays on your computer until you share it.

## Searching from Commands

Open a **Commands** session with **+** and type `show logs ...`, for
example:

- `show logs grep generation`
- `show logs warnings`
- `show logs last 50`
- `show logs where category=training and level>=warn`

`help` lists every form. Each command is a block:

- its first line shows the command, then at the right the outcome (a dot
  and a word: **done**, **error**, **unknown command**, **running**,
  **cancelled**), the number of rows, how long the command took and the
  time it ran;
- the matches come back as a table: the event number, the local time
  (hover it for the full UTC time), the level, the category and the
  message, plus a **Source**, **Code** or **Run** column when any row has
  one. The newest 25 rows show; a line above the table says how many older
  rows are folded, with **Show all here** and **Open in Logs**;
- **Wrap** (the default, top right) wraps a long message inside its
  column; **One line** keeps each to one line, cut with "..." (hover for
  the whole message);
- a message that ends in JSON (a generation sample, a provenance record)
  shows its text and a **Show JSON** link with the size and number of
  entries. The JSON opens formatted, arrays of numbers on one line, in a
  field you can select and copy from;
- click a row to open its message under it, as in the Logs tab: the whole
  message, wrapped, in a field as tall as it needs that you can select
  from, with **Copy message**, **Copy row** and **Close** and the event's
  other fields (a task, a node, a backend, a device, its details) under it.
  Click the row again to close it. Right-click a message for **Copy
  message** and **Copy row**.

**Open in Logs** on the command's line shows the same events in the Logs
session, with the command's filter in its structured filter. When every
row that names a run names the same one, **Open in Logs with this run**
narrows that filter to the run.

A command the Engine does not know says so in its own words: `No command
"logs". Did you mean show logs last <n>? Type help show for the show
commands.` The suggested form goes to the prompt when you click it; the
help command runs when you click it. A wrong form of a known command shows
its usage line instead.

## Recording Debug

The Engine records Debug messages in every build. **Preferences > General >
Logs > Record Debug messages** turns them off (Info, warnings and errors
only), at once and for the next starts. It applies to every project and is
saved in the Engine settings (`engine_config.json`,
`observability.record_debug_logs`).

## Agent LLM and the local shells

The **Agent LLM** session and the PowerShell, Git Bash and Command Prompt
sessions have their own page: [Agent LLM and local shells](agent-llm-and-shells.md).

## Related

- [Status bar](status-bar.md)
- [Use the Python console](../user-guide/scripting/python-console.md)
- [Crash dumps and logs](../troubleshooting/crash-dumps-and-logs.md)
- [Error messages](../reference/error-messages.md)
- [Background tasks](background-tasks.md)
- [Agent LLM and local shells](agent-llm-and-shells.md)
- [What CyxWiz sends over the network](../about/privacy.md)
