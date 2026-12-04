# Preferences

**File > Preferences...** (Ctrl+,). Every setting here is Engine-wide and is
saved the moment you change it, so the dialog has only **Close**. Two choices
are taken with their own button because they are checked first: **Use this
device** (Devices) and **Use this Python** (Python).

The pages are in a rail on the left, in four groups: **Engine** (General,
Appearance, Shortcuts, Storage, Servers), **Studio** (Studio, Script Editor,
Python, Nodes panel), **Training** (Training, Search, Studio Debugger,
Simulation, Devices) and **Tools**. **Search settings** at the top of the
rail keeps the pages whose settings match every word typed (for example
`minimap` leaves Studio and Script Editor).

Every page with settings ends with **Restore this page's defaults**; it asks
first (**Restore defaults** / **Keep my settings**). What is yours is kept:
the Python interpreter, the Nodes panel's Favourites and Recent, and plugin
sections on the Simulation page. Appearance's restore is the old "Reset
appearance": CyxWiz Dark, 15 px interface text, 16 px code text, sidebar on
the right, Font Awesome node icons. Python's restore empties **Packages to
install**.

## General

### Starting

- **When the Engine starts**: **Show the start page** (the default) or
  **Reopen the last project**. Reopening opens the newest project in the
  recent list whose folder still exists, with the scripts that were open and
  the graph that was on the canvas; if no recent project is left, the start
  page shows. A project named on the command line (`cyxwiz-engine
  myproject.cyxwiz`) always wins, and a graph named there wins over the
  project's.
- **Recent projects kept**: how many projects **File > Open Recent** and the
  start page list, 1 to 50 (10 by default). A smaller number trims the list
  at once.

A project remembers its open scripts and graph when you save it (File >
Save) and when the Engine closes.

### Closing

- **Ask before closing**: **When something would be lost** (the default) or
  **Always**. Unsaved scripts, an unsaved graph, a running script, a node
  being made (a Check or Create in Make a Python node or Create node from
  script) or data in memory always bring up the close dialog, which lists
  them under **Unsaved work**, **Running script**, **Making a node** and
  **Datasets in memory**, with **Save and close**, **Close without saving**
  and **Keep working**. **Always** shows it also when nothing is open.
  A node step cannot be stopped midway: closing then waits for it ("Closing
  when the node step finishes...") and the Engine closes when it is done;
  **Keep working** still takes the close back.

### Logs, Windows, Data

- **Record Debug messages**: see [Console logs](console_logs.md).
- **Any window can have a window of its own**: see [Windows of their own](windows.md).
- **Data budget (MB)**: see [Big data](big_data.md).

## Studio

How the Studio starts. The menus change these for the session; here is what
every start uses.

- **Auto Save on when the Engine starts** (off by default): File > Auto Save
  then saves, every minute, the open scripts and the graph that already have
  a file. An untitled graph or script waits for File > Save (it never brings
  up a Save dialog by itself).
- **Show the canvas minimap** (on by default): View > Minimaps > Studio
  Minimap (M) still shows or hides it for the session.
- **Require a passing Local Debug run before Train** (off by default): off,
  Train warns when the graph has no passing Local Debug (F6) run or changed
  since; on, Train refuses to start until it has one.

## Script Editor

For every project (they used to be saved into the open project only, and
only on OK). The Script Editor's **View** menu and **View > Minimaps >
Script Editor Minimap** change the same settings and they are saved the same
way.

- **Text**: **Tab size** (2, 4 or 8 spaces), **Show whitespace**, **Syntax
  colours**, **Minimap**, **Word wrap**, **Auto indent**. The code text size
  is set under **Appearance** (the line shows it, with a link). Line numbers
  are always shown and the current line is highlighted; code colours follow
  the Engine theme.
- **Saving files**:
  - **Line endings of new files**: as the system (CRLF on Windows, LF
    elsewhere), LF or CRLF. A file you open keeps the line endings it has;
    the Script Editor's status bar changes them for that one file.
  - **Trim trailing whitespace on save** (off by default): spaces and tabs at
    the end of each line are not written.
  - **Insert a final newline on save** (on by default): the file ends with
    exactly one line break.
  - Trimming and the final newline happen in the editor, as one step that
    **Ctrl+Z** takes back, and the file gets exactly what the editor shows.
    Lines with the cursor are left as they are (a space you just typed, blank
    lines you opened at the end), and the cursor stays before the added final
    line break. Notebooks and cell mode are saved as they are.
  - Files are written as UTF-8; a file with a byte-order mark keeps it.

## Python

- **Interpreter**: the Python the Engine uses (empty: the one shipped with
  the Engine, when there is one). Type a path and press Enter, **Browse...**,
  or **Find Python** (looks on this PC for a supported version; pick one in
  the list). The line under the field says whether it can be used; **Use
  this Python** takes it. Project environments are made from it, and Python
  runs in it when a project has none. Python that is already running keeps
  its interpreter until the Engine restarts. **Runtime details** shows the
  running Python (paths, version, packages folder), with **Copy**.
- **New projects**:
  - **Create a virtual environment for each new project** (on by default):
    in the project's `python` folder. Off, a new project (and one opened
    without an environment) runs in the interpreter above.
  - **Packages to install**: names separated by spaces (or commas), for
    example `numpy pandas`, installed with pip into each new environment
    before Python starts there. A version stays with its name
    (`numpy==2.1`, `pandas>=2,<3`). Words starting with `-` are pip options and are not
    passed. A package that fails to install is reported in the Console log;
    the environment is still used.
- **When Python starts** (each Python session: before its first command or
  script, and again after **Restart**; a change applies to the next session):
  - **Startup scripts**: `.py` files run in the order listed, in the
    session's namespace, so what they define is there in the Python console
    and in scripts. **Add a script...** adds one; the arrow moves it up, the
    cross removes it from the list. One that is missing or stops with an
    error is reported in the Console log; the session starts anyway and the
    next one still runs. Example and notes: `scripts/startup/` next to the
    Engine.
  - **Imports**: **import numpy as np**, and **import pycyxwiz** (with its
    short names: `cyx`, `svd`, `eig`, `zeros`...). Both on by default.
- **Python console > Commands kept**: how many commands, each with its
  output, the Python console keeps (100 to 10,000; 500 by default).

## Devices

**Execution Policy > Next runs** chooses how far a training run may stray
from the device you chose. It is one setting with three levels, saved for
this computer and used by every later run (a model graph's Train, Run Test,
reinforcement learning, policy playback), also by the Server Node on the same
computer:

| Level | What it does |
|---|---|
| **Compatibility** (the default) | A run may finish on ArrayFire's CPU backend when the selected GPU is not verified. It runs stages the placement plan does not put on the device, and dumps the first batch's debug samples. |
| **Strict** | A run stays on the selected device: no ArrayFire CPU recovery, and it is refused before training if any stage is not placed on the device. A provider that fails stops the run. |
| **Strict + path** | Strict, and the run must take the compute path expected on the device: it is refused before training when a part that should run on a GPU provider would run on ArrayFire instead, with the reason and what to do. For benchmarks and tests. A request the provider declines during the run does not stop it; the run's compute path says so at the end. |

Hover the control for a one-line summary of each level; the line under it
describes the level that is chosen. The control is disabled while a run
trains. **Current run** (or **Last run**) above it shows the policy that run
used.

See [Strict + path and the expected path](gpu_providers.md#strict--path-and-the-expected-path)
for what a run's expected path is, and
[What runs on my hardware](compute_paths_by_device.md) for the table.

Below the policy, each device has a card with one row per route. A GPU
route's row also has a **GPU provider** line: the provider, its version and
whether its check passed. **Verify** and **Verify again** check the provider
too. See
[What Preferences > Devices shows](gpu_providers.md#what-preferences--devices-shows)
for each status and the provider's Details.

An Engine older than 1.0.8 reads Strict + path as Strict (it calls it Strict
residency). When it saves a device or policy choice of its own, the level
becomes Strict.

## Training

- **Fine-tuning > A frozen BatchNorm**: what a new BatchNorm node's "When
  frozen" setting starts as.
- **Training Dashboard**: how its charts start each time the Engine starts:
  **Auto scale**, **Follow the latest epoch** (with the epochs shown, 3 to
  50), **Log loss axis**, **Smooth** (with the points in the moving average,
  2 to 50). The dashboard's View options change them for the session.

## Servers

Besides the server address, what the Engine connects to and the account:

- **Deployment > Server node**: the address Deploy opens with; each
  deployment can still change it.
- **Deployment > P2P port**: used when a server node does not say its own
  (50052 by default).

## Tools

How the Tools windows open when the Engine starts (they were under General
before; each window also has "Save as my default"):

- **Utilities**: the tab it opens on, the calculator's digits and degrees,
  the unit category, the hash, the JSON indent, the regex flags.
- **Monitoring**: how often it samples, how long it keeps readings (5 min,
  15 min, 1 hour) and the tab it opens on.
- **Diagnostics**: log frame-rate changes, log every Python command, and the
  frame time overlay; on at once and kept.
