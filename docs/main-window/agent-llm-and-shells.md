---
title: Agent LLM and local shells
description: The Console's Agent LLM session, which sends commands to an assistant plugin, and its PowerShell, Git Bash and Command Prompt sessions.
type: reference
area: general
audience: user
status: experimental
since: 1.0.8
owner: main-window
last_reviewed: 2026-11-27
related:
  - console.md
  - ../user-guide/scripting/python-console.md
  - ../about/privacy.md
redirect_from: []
---

Besides **Logs**, **Commands** and the Python REPL, the
[Console](console.md) can open these sessions from its **+** list.

## Agent LLM

**Agent LLM** passes your question to an *assistant provider*: a plugin
that answers questions about CyxWiz. The Engine has no assistant of its
own, and the release builds include no assistant plugin. Without one,
every question gets "No assistant provider plugin is loaded." With one
loaded (see the Plugin Manager), the session uses the first that answers.

The header shows the project, then:

- **Context**: **General** (your question, "Ask CyxWiz"; empty input gives
  "Enter a question before sending."), **Trace** ("Explain the selected
  debugger trace.": the trace selected in the Studio Debugger) or
  **Training** ("Explain the selected training stop reason."). For Trace
  and Training the text is optional.
- **Retrieval only**: "Search the assistant knowledge pack without model
  generation." It asks the plugin for sources only, whatever the Context.
- **Provider: on demand**, or **Assistant working...** while it answers.

Type in the box at the bottom and press **Enter** or **Send**. Each entry
is **You**, **Agent LLM** or **Agent LLM error**. An answer can carry
**Backend:** (the plugin's state), **Evidence:** (**retrieved** or **not
found**), **Local model:** (**not requested**, **completed** or
**unavailable**), titled sections, and **Sources (n)**: each source's file
and lines, with a **Retrieved excerpt** to unfold. **Copy conversation**
copies the whole conversation as text; **Clear** empties it. The session
keeps the last 64 entries in memory only; changing or closing the project
clears it.

### What a plugin receives

When you send, the Engine gives every loaded plugin a snapshot of the
workspace: the project folder, the open graph's file path, its node and
link counts, the selected node (id, name, type), and from the Studio
Debugger the selected trace and a summary of the last training run. Then
it hands the question to the provider. The Engine itself sends nothing over
the network for this session; the provider plugin decides what happens
next.

The assistant plugin in the CyxWiz source (not in the release builds)
answers from a local knowledge pack. With **Retrieval only** off, it also
sends your question, the snapshot and the matching excerpts to a model
runtime on this computer (`http://127.0.0.1:8768/completion`), and refuses
any address but `localhost` or `127.0.0.1`. A plugin from anyone else can
send what it receives wherever its code says; see
[Untrusted files and plugins](../security/untrusted-files-and-plugins.md).

## Local shells

A shell session is a real terminal (a Windows pseudo console, or a
pseudo-terminal on Linux and macOS) started in the project folder, with
your own permissions, as if you had opened it yourself.

| Session | Starts |
| --- | --- |
| **PowerShell** | Windows PowerShell with `-NoLogo -NoProfile -NoExit`: your PowerShell profile is not loaded |
| **Git Bash** | `bash.exe --login -i` from Git for Windows, found from `git.exe` on `PATH` or in Program Files |
| **Command Prompt** | `cmd.exe /D /Q`: AutoRun commands are skipped |
| **Shell** | Your `SHELL`, else `/bin/zsh`, `/bin/bash` or `/bin/sh`, as a login shell, with `TERM=xterm-256color` |

The header names the shell and its state (**Starting...**, **Running**,
**Stopped**):

- **Restart** stops the shell, clears the screen and starts a new one.
- **Stop** ends the shell.
- **Copy** copies the screen and its scrollback (up to 2,000 lines) as
  text.
- **Clear** clears the screen; the shell keeps running.

A start or write error shows in red beside them, for example "Git Bash
executable was not found."

Click in the terminal to type. Keys go to the shell, so **Ctrl+C**
interrupts the running command. **Ctrl+Shift+C** copies the screen text
(there is no mouse selection), **Ctrl+Shift+V** pastes, and the mouse wheel
scrolls back. The text uses **Code text size** from **Preferences >
Appearance**. Closing the tab ends its shell.

## Related

- [Console and logs](console.md)
- [Use the Python console](../user-guide/scripting/python-console.md)
- [What CyxWiz sends over the network](../about/privacy.md)
