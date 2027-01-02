# Preferences

**File > Preferences...** (Ctrl+,). Every setting here is Engine-wide and is
saved the moment you change it, so the dialog has only **Close**. Two choices
are taken with their own button because they are checked first: **Use this
device** (Devices) and **Use this Python** (Python). A token is kept when you
select **Save** (Data sources).

The pages are in a rail on the left, in four groups: **Engine** (General,
Appearance, Shortcuts, Storage, Servers, Data sources), **Studio** (Studio,
Script Editor, Python, Nodes panel), **Training** (Training, Search, Studio
Debugger, Simulation, Devices) and **Tools**. **Search settings** at the top
of the rail keeps the pages whose settings match every word typed (for
example `minimap` leaves Studio and Script Editor).

Every page with settings ends with **Restore this page's defaults**; it asks
first (**Restore defaults** / **Keep my settings**). What is yours is kept:
the Python interpreter, the Nodes panel's Favourites and Recent, plugin
sections on the Simulation page, and the tokens saved on the Data sources
page. Appearance's restore is the old "Reset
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

- **Record Debug messages**: see [Console logs](../main-window/console.md).
- **Any window can have a window of its own**: see [Windows of their own](../main-window/layouts-and-docking.md#windows-of-their-own).
- **Data budget (MB)**: see [Big data](../concepts/data-bigger-than-memory.md).

## Studio

How the Studio starts. The menus change these for the session; here is what
every start uses.

- **Auto Save on when the Engine starts** (off by default): File > Auto Save
  then saves, every minute, the open scripts and the graph that already have
  a file. An untitled graph or script waits for File > Save (it never brings
  up a Save dialog by itself).
- **Show the canvas minimap** (on by default): View > Minimaps > Studio
  Minimap (M) still shows or hides it for the session.
- **Plot node decision boundary**: what a new Decision boundary plot draws.
  **Grid points a side** (200 by default, 50 to 300), **Shading** (**Class**
  or **Probability**, the default), **Rows on top** (**Test rows**, the
  default, or **Training sample**) with **Only the wrong rows** (off by
  default), **View** with three or more features (**Slice**, the default,
  or **PCA map**) and **Others held at** (**Median**, the default, or **A
  row**: the first training row). Each node's Plot window can change its
  own; see [Draw a classifier's decision boundary](../user-guide/evaluation/decision-boundary.md).
- **Animate the canvas while training** (on by default): lights run along the
  training path, the data forward and the gradients back. Off, the path's
  links take the running colour and hold still. See
  [The canvas while a graph trains](../user-guide/graph-editor/canvas-while-training.md).
- **Show values on the wires** (on by default): while a graph trains, the
  batch shapes, the loss and the accuracy or mean return on the canvas.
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

**Execution Policy > Next runs** (Compatibility, Strict, Strict + path), the
compute devices and their **GPU provider** line are described in
[Devices](../main-window/devices.md); what Strict + path checks is in
[The expected compute path](../concepts/expected-compute-path.md).

## Training

- **Fine-tuning > A frozen BatchNorm**: what a new BatchNorm node's "When
  frozen" setting starts as.
- **Resume checkpoints**: how many a new Data Loader node keeps, and what a
  new PPO, SAC, TD3 or DQN node's **Checkpoints** settings start as: the
  minutes between two checkpoints (0 to 1440; 0 writes them only at Stop and
  at the run's end), how many the run keeps (0 to 100; 0 writes none), and
  whether the run's best policy and its last one are compared at its end, on
  how many starts (10 to 1000). A node on the canvas keeps its own values.
- **Audio clips**: the clip mode (**Head**, **Centre**, **Random (Train)**,
  **Whole clip**) and the length a Data Input starts with when it reads audio
  and has never cut clips; one that has keeps its own. See [Train on
  audio](../user-guide/training/audio.md#cut-or-keep-the-clips).
- **Training Dashboard**: how its charts start each time the Engine starts:
  **Auto scale**, **Follow the latest epoch** (with the epochs shown, 3 to
  50), **Log loss axis**, **Smooth** (with the points in the moving average,
  2 to 50), and **Show each loss**: for a graph with several losses, whether
  the loss chart starts with each loss's lines beside the total (off: the
  total only). The dashboard's View options and chips change them for the
  session.

## Servers

Besides the server address, what the Engine connects to and the account:

- **Deployment > Server node**: the address Deploy opens with; each
  deployment can still change it.
- **Deployment > P2P port**: used when a server node does not say its own
  (50052 by default).

## Data sources

Your own tokens for downloading datasets, one for **Kaggle** and one for
**Hugging Face**. What each control does and where a token is kept on each
system is in [The Data sources page](../main-window/preferences.md#the-data-sources-page).

- **API token**, with **Save**, **Test** and **Remove**: a saved token shows
  its last four characters only, and is never shown again. **Test** asks the
  provider whether it accepts the saved token. A public dataset needs no
  token.
- **Downloads > Ask before downloading more than**: 1 to 1000 GB (2 by
  default). A larger download asks first. One larger than the free space on
  the disk is refused.

## Tools

How the Tools windows open when the Engine starts (they were under General
before; each window also has "Save as my default"):

- **Utilities**: the tab it opens on, the calculator's digits and degrees,
  the unit category, the hash, the JSON indent, the regex flags.
- **Monitoring**: how often it samples, how long it keeps readings (5 min,
  15 min, 1 hour) and the tab it opens on.
- **Background Tasks**: whether it lists the finished tasks
  ([Background Tasks](../main-window/background-tasks.md)).
- **Diagnostics**: log frame-rate changes, log every Python command, and the
  frame time overlay; on at once and kept.
