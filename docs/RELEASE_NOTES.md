# CyxWiz Studio release notes

Notable user-facing changes, newest first. Engineering detail lives in the
private Data Studio tickets (`tofix*/track*`).

## Unreleased

### Changed

- **Background Tasks, redesigned.** One name everywhere (messages that said
  "Task View" now say Background Tasks). Running tasks are listed first in
  the order they started, then the last 20 finished on their own count, so
  ten running tasks no longer hide every finished one. With **Show finished**
  off the window says how many are hidden instead of going blank; its
  default is in Preferences > Tools. **Cancel all** is off, with the reason,
  when nothing can be cancelled. The last training run is one line (outcome,
  device, time) with **Open in Training Dashboard**, where its placement and
  residency already are; the developer codes left this window. The status
  bar shows *N tasks running* once (its width now fits the text).
- **Plugin Manager, redesigned.** Plugins and Python node bundles share one
  card. Each card says its state and why: a plugin waiting for another one
  now says so (it only offered Initialize before), a failure says why. Under
  its name a card says where the plugin comes from, *Signed add-on, verified
  at start* or *Developer plugin, not signed*, and **Details** lists the
  facts behind it (the pack, what the check read, the folder). One main
  button for the state (Disable, Start, Try again, Enable); **Actions**
  holds Open the plugin folder, Copy its id and **Unload...**, which says
  what goes and asks first. An installed add-on the Engine refused comes
  first, as **Not loaded**, with **Repair add-on...** and **Open Installed
  packs**; the plugins follow in name order and keep their place. The status
  line under the list counts every state that has a plugin (it left out
  loaded ones), the add-ons the check refused and the signed add-ons
  verified. A card's buttons wrap in a narrow window instead of being cut
  off. **Apps > a plugin** with no nodes opens its card. See
  [Plugin Manager](main-window/plugin-manager.md).
- **Plugin permissions you can see and change.** A card's **Permissions**
  lists what the plugin asked for and your answer; the ones that need an
  answer can be set to Allowed, Denied or Ask again. The request when a
  plugin starts says the plugin starts either way, opens once per plugin
  (a second Start no longer stacked a second request whose answer overwrote
  the first), keeps **Allow selected** off until something is ticked (it did
  the same as Deny All before) and takes Esc as Start without these.
- **Install a plugin keeps its dialog.** A problem (no folder, no
  plugin.json, already installed) and a partial install show inside the
  dialog under the path you typed; before, an error popup replaced the
  dialog and the path was lost.
- **Interactive Tutorials match today's Engine.** The step card sits beside
  the window it points at, which is outlined only while it is shown (Training
  Basics pointed at a "Node Editor" window that does not exist, and a closed
  or hidden window could be outlined). The text names today's menus and keys
  (F5 trains, the Data menu, the 12 menus). The list shows each description,
  **Resume** for a tutorial closed before its end and **Reset progress...**;
  while the step card has the focus, Esc closes the tutorial and the arrow
  keys step. Progress is kept with your settings (see the user files entry
  below); progress saved next to the program before is not read.
- **Installed add-ons are checked against their signed package before they
  load.** The Engine loaded an add-on's files (Simulation (MuJoCo)) without
  comparing them with anything signed, so a damaged or changed library loaded,
  and the Plugin Manager called every plugin unsigned. Now every file of an
  installed add-on (none missing or added, each one's size and SHA-256) and
  the library copies the Engine loads (held against changes until loaded) are
  checked first. A damaged add-on is not loaded: the log names the file, the
  Plugin Manager shows it as **Not loaded** with **Repair add-on...**, and its
  card in **Preferences > Installed packs** and in the CyxWiz Installer reads
  **Damaged**; ticked, the installer repairs it from its signed package
  (**Review & repair**). Plugin Manager cards say *Signed add-on, verified at
  start* or *Developer plugin, not signed*, and the add-on is called
  **Simulation (MuJoCo)** there too. See [Add-ons](install/add-ons.md).
- **The installed Engine no longer writes into its own folder.** Its log,
  layout (`imgui.ini`), tutorial state, Python bytecode and MuJoCo's warnings
  were written into the installed base folder, where an update or a rollback
  lost them and an installation for all users could not write them at all
  (the Engine then ran with no log file and forgot its layout). The log is
  now in your logs folder (`%LOCALAPPDATA%\CyxWiz\Engine\logs` on Windows,
  `~/Library/Logs/CyxWiz` on macOS, `~/.local/state/cyxwiz/engine/logs` on
  Linux), the layout and tutorial state with your settings, Python bytecode
  (also of the Pythons the Engine starts: the Python check, new environments,
  pip) in your cache folder, and MuJoCo's warnings in the Engine log and the
  Console (each kind once, with the number of repeats when the add-on
  unloads; no more `MUJOCO_LOG.TXT`). Runs with no project open keep their
  artifacts, checkpoints and prepared data in `no-project/` of your cache
  folder. The config is only your own `engine_config.json`: none beside the
  Engine is read, and no `engine_config.template.json` is written. A
  development build keeps its log and layout in its build folder. The
  CyxCloud dataset cache moves from `.cyxwiz/cloud_cache` in your home folder
  to `cloud/` in your cache folder (it is filled again when needed). Your layout
  starts from the default once after this update. See
  [Where the Engine keeps your files](reference/user-files.md).
- **Closing while a node is being made asks first, then waits.** A Check
  or Create still running in Make a Python node or Create node from script
  is listed in the close dialog under **Making a node**. Close waits for
  it, with the window still drawn ("Closing when the node step
  finishes..."), and **Keep working** takes the close back. Before, the
  Engine closed straight into an unexplained wait.
- **The Pattern Browser, redesigned.** Category chips that wrap (they ran off
  the panel's edge), with counts and a new Reinforcement learning category
  (PPO was filed under Custom); search across every category; a card per
  pattern with Full graph or Block, its node count and two lines of
  description; patterns that cannot be used yet greyed at the end with the
  reason; settings typed or stepped with - / + instead of dragged. Insert
  says what it added, or why nothing was added (it was a log line). A full
  graph inserted onto a canvas that has nodes asks first: Replace the canvas
  (Undo brings it back), Add beside it, or Cancel; it used to land on top of
  the graph. A double-click on a Nodes panel example opens it in the
  browser. See [Patterns](main-window/pattern-browser.md).
- **A pattern with a link to a missing pin is refused.** The link was
  skipped and the rest inserted, leaving a hole in the graph; now nothing is
  added and the browser names the pin and the node.
- **Patterns insert and train again.** 26 of the 28 shipped patterns still
  used the retired Dataset Input node and failed to insert (with only a log
  line); the others were model pieces with no loss or optimizer, so Train
  stayed off. The whole models are now full graphs: Data Input, Data Split,
  DataLoader, the image or text steps, the layers, a loss, an optimizer and
  Output; point Data Input at your data, Apply, then Train. Conv-BN-ReLU,
  Residual Block and Multi-Head Attention Block are blocks that start with a
  Block input node. The GAN, autoencoder, VAE, U-Net and sequence-to-sequence
  patterns need training the Engine does not have yet: inserting one is
  refused with the reason. The old "Phase 3 Demo" is now "Skip Connections
  and Merges". See [Patterns](main-window/pattern-browser.md).
- **An RNN layer reads its nonlinearity in any case.** "Tanh" passed the
  compile check but stopped the model build with "RNNLayer nonlinearity must
  be tanh or relu"; it now means tanh.
- **Preferences: "Restore this page's defaults" on every page with
  settings** (only Appearance and Search could go back before). It asks
  first and keeps what is yours (the Python interpreter, Favourite and Recent
  nodes, plugin settings).
- **Preferences: pages in a rail, with a search, and Close.** The 14 tabs
  scrolled (Storage and Servers were hidden behind arrows); the pages are
  now in a rail in four groups with **Search settings**. Settings were
  already saved at once, so OK / Cancel (Cancel undid only a device pick)
  are replaced by **Close**; a compute device is taken with **Use this
  device** on the Devices page.
- **Preferences: defaults for choices that had none.** A new **Studio** page
  sets whether Auto Save is on and the canvas minimap shows when the Engine
  starts, and whether Train requires a passing Local Debug run (saved
  before only by editing the config file). **Training** sets how the
  Training Dashboard's charts start (auto scale, follow, log loss axis,
  smoothing). **Servers** shows the deployment server node and P2P port.
- **Preferences > Python: the settings that did nothing now work.** The
  venv switch and the packages for new projects were saved but never read
  (every project got an environment, with no packages); the startup script,
  the two imports and the console limit were not even saved. Now a new
  project gets an environment only when the switch is on, with the listed
  packages installed before Python starts in it; each Python session runs
  the chosen imports and startup scripts; the Python console keeps the chosen
  number of commands. The interpreter is taken with **Use this Python**
  (no separate Apply / Revert), and checking or finding interpreters no
  longer freezes the window.
- **Startup scripts are set in Preferences > Python.** The list of scripts
  each Python session runs first is set there (Add a script..., order,
  remove) and saved with the Engine settings. The old `startup_scripts.txt`
  next to the Engine is no longer read: add its scripts in Preferences.
  They run in each session (after Restart too), not once on the window's
  thread at start.
- **Preferences > Script Editor: one place for the editor's settings, for
  every project.** Tab size, whitespace, syntax colours, minimap, word wrap
  and auto indent were saved into the open project only, on OK, and were
  lost with no project open; they are Engine-wide now and the Script
  Editor's View menu saves the same values. The Files tab (all four
  settings did nothing) is folded in and real: **Line endings of new
  files**, **Trim trailing whitespace on save**, **Insert a final newline on
  save**; files are written as UTF-8.
- **A Plot or Dashboard on an image Data Input reads its images.** It said
  "Data Input has no data yet: open it, choose a file and Apply" even with
  the images loaded (it looked for a file, and an image folder has a
  folder). Loaded, it reads the folder's list of images (file, class, width,
  height, channels, size); before that it says to open the Data Input and
  Apply. A folder of sounds says it has no table to plot. A table loaded
  disk-backed (a large file) also counts as loaded now; the plot used to
  read it again in a run of its own.
- **Preferences > General does what it says.** Restore last session, Check
  for updates, Recent Files Limit and Confirm before exit were switches
  nothing read. Now: **When the Engine starts** (show the start page, or
  reopen the last project with its scripts and the graph that was open),
  **Recent projects kept** (1 to 50; File > Open Recent and the start page),
  and **Ask before closing** (when something would be lost, or always).
  Check for updates is gone until the Engine has an update check (the
  installer has one). A project now remembers its open graph, and its open
  scripts and graph are kept when the Engine closes.
- **Closing the Engine asks about an unsaved graph.** The close dialog
  listed unsaved scripts only, so a changed graph on the canvas closed
  without a word. It is listed under **Unsaved work** now, and **Save and
  close** (and File > Save All) saves it too; an untitled graph asks where.
- **Release packages carry the examples.** The start page's starter graphs
  (and their sample datasets), the RL graphs and the example scripts ship in
  `examples/` beside the Engine; the start page said "No starter graphs
  found" in an installed Engine. Only the files the repository tracks ship,
  without its test folders.
- **A chart's legend no longer hides a rising curve.** On line and scatter
  charts the legend goes to the corner the data leaves free (a falling loss
  keeps it top right; a rising accuracy curve moves it out of the way) and
  keeps off a target line's label.
- **A chart's toolbar fits a narrow place.** Fit, Log Y, Legend, Export and
  the window button move under the data label when they do not fit beside
  it, and wrap when the place is narrower than all of them; they ran past
  the edge.
- **Figure cards break lines between words.** "0.09s each" split after the
  full stop in a narrow card (ImGui's wrap also breaks after punctuation).
- **The RL Training Dashboard says what happened, on the Training
  Dashboard's parts.** The pill reads Training, Paused, Waiting for the GPU,
  Reached its target, Ran all its steps, Stopped or Failed (a run that
  stopped at its target read a grey "Finished", with the bar stuck part way);
  a sentence says how the run ended, a line says where it runs, and Run
  details holds the route and how the networks compute. New cards: Mean
  return (change over 10 updates, best, target, the SB3 reference at this
  step), Episode length, Time (the updates' own time, speed, at most what is
  left) and Updates (losses, KL, clip fraction). The charts scroll with the
  wheel (Ctrl + wheel zooms), sit side by side in a wide window, the return
  chart draws the target as a dashed line, and its "all N values" counts the
  run's own updates (it counted the reference too). More > **Export updates
  (CSV)...** writes every update's figures; **Clear all...** asks first and
  replaces Reset metrics, which cleared at once and took Play / Save policy
  with it. **Train > RL Training Dashboard** opens it at any time.
- **Any window can have a window of its own.** File > Preferences >
  General > Windows: with **Any window can have a window of its own** on,
  every panel (Properties, Nodes, Info, the tool panels, ...) can leave the
  main window as the big windows do: drag its tab out, or right-click its tab:
  **Move to its own window** / **Dock back into the main window**. Off by
  default; the sidebar, status bar, menus and canvas overlays always stay.
- **Dock back showed nothing** when the window had been alone in its place
  (its place left with it): it docked into the dock space's root and was not
  drawn. It comes back as a tab in the middle of the main window.
- **The Training Dashboard uses the Engine's own buttons, chips and cards.**
  Its cards, pills, toggles, progress bars and run tabs were copies with
  their own sizes and colours; they are the shared ones now (the figure
  card and the run tab joined them), so the dashboard follows the theme
  like the rest of the Engine. In a narrow dashboard the Charts row wraps,
  so View is no longer pushed past the edge by "smoothed (5)".
- **The Training Dashboard scrolls with the mouse wheel over its charts.**
  A wheel over a chart zoomed it, so a narrow dashboard could not be
  scrolled past its charts; the wheel now scrolls and Ctrl + wheel zooms (a
  chart in its own window still zooms with the wheel). The Epoch window and
  Smooth window are typed numbers with - and + instead of sliders, in the
  View menu and the chart windows.
- **The Training Dashboard's Accuracy chart shows every epoch.** Its epoch
  axis was set once from the first points drawn, so it stayed at 0..2 for
  the rest of a run; it now covers the planned epochs, as the Loss chart.
  A plot whose range is set once (the user may pan) takes a new range again
  when it changes, for example a new run with more epochs.
- **The Training Dashboard's Runs table shows the key columns.** Run (when
  it ended and the dataset), Result, best validation loss and accuracy, test
  accuracy, epochs ("7 of 10" when it ended early), time and the device it
  ran on (new); **All columns** shows the other 20. It keeps its own height
  (rows scroll inside), has no outlines, and the Run column stays while it
  scrolls sideways. **Export** saves the metrics or the runs as CSV;
  **Clear runs...** asks first. The runs CSV gains the finish time, epochs
  run and device columns.
- **The Training Dashboard's exports ask where to save and say where they
  saved.** More > Export metrics wrote `training_metrics.csv` into the
  Engine's working folder without a word; it now asks, like Export runs, and
  the dashboard says where each file went. **Clear all...** asks first and
  says that the Runs table and the trained model stay. The save dialog no
  longer holds up a running training while it is open.
- **The Training Dashboard's header says where the run ran and how it
  ended.** "Ran on the CPU (ArrayFire CPU) · compatibility policy"; the
  dataset with its training, validation and test rows and the batch size;
  "Finished: every epoch ran." (or why it stopped); the active model with its
  validation figures; and the held-out test ("accuracy 94.15%, loss 0.2220
  (188 rows the model never saw)"). The stop code, checkpoint step and path,
  Execution Truth's rows, the data preparation's file, cache key and memory
  figures and the engine tasks moved under **Run details** (nothing was
  dropped). The run's buttons wrap in a narrow dashboard instead of being cut
  off, and read Pause / Resume, Stop and More. Long paths wrap.
- **The Training Dashboard's cards show the finished epoch.** They showed the
  last batch window (0.2322 while epoch 10 ended at 0.2223), and the
  validation card's gap was measured against it. While an epoch runs, the
  latest batches are a second figure. "How the run is going" says what the
  curves did in plain words; a short run's time keeps a tenth of a second.
- **The Nodes panel, redone.** The node groups fold, with their counts,
  and the panel remembers which are open (no more three rows and a "Show
  all" page). A grid or list switch (the list is one row per node; File >
  Preferences > Nodes panel sets the view a session starts in). The filter
  in plain words: All, Trains a model, Data steps, Views and panels, Can't
  run yet, Favourites, with the number of nodes listed. Studio Tools in one
  row (Group is off until nodes are selected); Favourites (in the order you
  starred them) and Recent as chips; Plugins, Advanced operations, Can't run
  yet and Examples fold at the end. A node's tooltip says what it does, its
  pins and what each carries, and where it runs ("Runs in training") instead
  of the support table that showed red "Fail closed" on a loss that trains.
  The search has a clear button; **/** and **Esc** work while the panel has
  focus. The panel is called Nodes in View > Panels too.
- **The Nodes panel's training filter listed no loss or optimizer.** Its
  rule wanted a fact those nodes do not carry; *Trains a model* lists them.
- **The five starter examples train right after they open.** Binary and
  multiclass image, text, audio and time-series starters (start page, and
  **Open an example graph** on an empty canvas) each read a small sample now
  in `examples/datasets` (60 photos of cats and dogs, 1,797 8x8 handwritten
  digits, 3,000 review sentences, 400 spoken digits, the airline passengers
  series): press Train, offline. A starter saved with Save As keeps its data.
  Before, four had no data and the text one pointed at a file on one PC. The text starter is now a
  positive / negative review classifier; the audio starter classifies spoken
  digits and has a BatchNorm after Flatten (without it, it barely learned).
- **Opening an example graph from the empty canvas crashed the Engine.** It
  opens now (it was loaded while the canvas drew, and the minimap read nodes
  the canvas had not placed yet).
- **A windowed time series compiles.** A Data Input with only a date and the
  value column, feeding a Time Series Window, was refused ("no numeric
  feature columns"); the window builds the features from the value itself.
- **Starring a node in the Nodes panel** no longer gives its two cards
  (Favourites and its group) the same ID.
- **Fields follow the theme.** Text fields, search boxes and drop-downs in a
  dark theme were near black (the window mixed 28 % toward black), a colour
  no theme has. They are now a step lighter than the window, in the theme's
  own tone and quieter than a button; light themes keep their near-white
  fields. The theme picker's swatches show the field colour you get.

- **A data file opens in the Table Viewer.** Double-click a CSV (or TSV,
  Parquet, JSON Lines, Feather, ...) in the Asset Browser to look at its
  first rows in the Table Viewer, read in a task; nothing is loaded into
  the graph. A file a Data Input loaded opens as that dataset. Before, a
  double-click added a Data Input node; that is now **Create Data Input**
  in the file's menu and preview. The menu's **Open** for data files is
  **Open as text**.
- **The Nodes panel fits its column.** Cards take as many columns as the
  panel holds and names use two lines ("Depthwise Conv2D", "Instance
  Norm") instead of being cut after ten letters; a narrow panel no longer
  cuts a third column at its edge. The "Real" chip over every icon is
  gone: a small dot marks only the nodes that run in part or are blocked.
  The panel's search lists nodes named by the words first, and nodes that
  only mention them under **Related**.
- **New nodes and notes go to a free spot.** A node added from the Nodes
  panel or the canvas search, a Data Input from the Asset Browser and a new
  note no longer land on top of the nodes at the centre of the view; the
  view moves to show them when they are outside it (the right-click menu
  still adds where you clicked). The minimap fades while a node is under
  it.
- **Notes can be edited, deleted and undone.** Right-click a note for
  Edit, Minimise and Delete; the Delete key removes a selected note; the
  note dialog has a title, text, a colour and Save / Cancel / Delete
  (its buttons fell below the window, so a note could not be deleted);
  adding, moving, minimising, editing and deleting a note are each one
  Undo step.
- **The Console shows a terminal's output.** In the default layout the
  Console is taller (the Viewport is a tab beside it instead of a strip
  below), the Python REPL's empty input is two lines, and the REPL and
  Commands inputs have no outline.
- **The Info panel follows Undo.** It kept showing a node that Undo or
  Delete had removed from the canvas.
- **The Theme Editor shows every colour the Engine draws, and every row
  changes the screen.** Engine colours: the accent, the 24 node families,
  the data types (pins, links, plot series) and the status words, with a
  warning when one is hard to read on the window. Surfaces: window, text,
  fields, buttons, bars, tabs, tables. Canvas: the grid (the old Node Editor
  tab had 19 rows of which 14 changed nothing). Colours are typed: a hex
  field and R, G, B with - / + steps (no drag fields); the Shape tab uses
  typed numbers instead of sliders.
- **Colours follow the chosen theme.** Train, OK, Publish and every
  primary button, selection, check marks, links, the selected tab's line
  and the canvas box selector use the theme's one accent: purple in
  CyxWiz Dark and Cream, blue in CyxWiz Light, orange in Unreal Engine,
  each preset its own (before,
  the purple was fixed on every theme while Unreal marked choices in
  orange). Text on the accent picks black or white to stay readable.
  Secondary buttons (Save, Edit, Cancel ...) are the theme's Button fill,
  a step off the window, in every theme. A saved custom theme keeps the
  accent, the node colours, the data-type colours and the status colours.
- **Safetensors import reads each tensor's type.** Importing a
  `.safetensors` model took every tensor for float32. Float16 and float64
  tensors are now converted, integer tensors are skipped with a warning, and a
  header whose sizes do not fit the file is refused with the reason.
- **Frozen layers are kept in checkpoints and exports.** A frozen layer (today
  an Embedding with **Freeze Loaded Weights**) was left out of the model's
  parameter list, so checkpoints, exported models and "Start from" lost its
  weights. It is now saved and loaded with the rest; only the optimizer skips
  it. A checkpoint written before by a model with a frozen layer lacks those
  weights and no longer loads: train or save it again. In `pycyxwiz`,
  `SequentialModel.get_parameters()` returns frozen layers too;
  `get_trainable_parameters()` and `get_frozen_parameter_names()` are new.
- **"Start from" works on graphs with branches.** Starting a run from a
  checkpoint, and leaving normalisation, bias and embedding weights out of
  weight decay, needed a plain layer stack; both now work on residual and
  other branched graphs.
- **Saved defaults for the layer views' choices.** Top images (Channels,
  Ranked by), Embedding (Method, Colour by) and Unit weights (Order) each
  have a **Save as my default** link beside their controls, and
  Preferences > Studio Debugger > Layer views sets them too. A change in a
  view lasts for the session until it is saved.
- **The Studio Debugger reads image MLPs right.** A model that flattens the
  image first (no convolution before its Dense layers) takes images in
  another layout than a CNN; the debugger now keeps one layout for both. On
  such a model the Inspector shows the sample's picture, the views say Top
  images, and Where it looks (occlusion and saliency), Top images and
  Embedding run the model on the right pixels. Captures saved before are
  read the same way.
- **Saliency through BatchNorm1d.** An input gradient through a model with
  BatchNorm1d in eval mode (saliency) stopped with "backward requires a
  matching training-mode forward pass"; it now uses the running statistics,
  as PyTorch does.
- **PCA, t-SNE and UMAP are fast on wide data.** With more features than
  samples (a layer's 8,192 values for a few hundred images) PCA works from
  the samples' Gram matrix; it took minutes before and now takes well under
  a second, with the same result. t-SNE and UMAP start from it too.
- **Neural Architecture Search counts like the Model window.**
  - Each version is compiled the way the canvas compiles; its parameters
    come from the built model and its FLOPs from each compiled layer, so
    NAS and Tools > Model > Summary give the same numbers. Before, an MLP
    of 109,386 parameters was counted as 158,570.
  - A version that does not compile is not scored, and the reason is shown.
  - "Start from a suggestion" is gone: its generated models had no data to
    be compiled from. Guide: `docs/usage/neural_architecture_search.md`.
- **Neural Architecture Search changes the model, not a copy of it.**
  - **Apply to CyxWiz Studio** (and **Apply Best Architecture**) now
    replace the canvas graph: unchanged nodes keep their place and group,
    new ones are placed between their neighbours, and Ctrl+Z undoes it.
    Before, a second copy of the whole graph was pasted on the canvas with
    the same node ids, which broke the canvas and the compile.
  - Add / Remove Layer keep the graph linked; Remove Layer and Change
    Units no longer touch the head (the layer that sets the class count).
  - **Swap Layer** now works (it did nothing).
  - Added and swapped layers fit their place (no Conv2D in a Dense model).
  - The score counts model layers only, names every layer type, and counts
    Add / Concatenate joins as skip connections.
  - Patterns added to the canvas get fresh node ids.
  - Guide: `docs/usage/neural_architecture_search.md`.
- **Canvas: groups can be named, frames copied, nodes renamed.**
  - Double-click a group's name band (or right-click it > **Rename...**) to
    name the group. Its right-click menu also has **Ungroup**.
  - A node's **Rename...** now renames it (it did nothing before).
  - A frame's **Copy** and **Cut** take the frame and the nodes inside it,
    and **Ctrl+V** pastes them in the same layout. Pasted nodes now keep
    their layout relative to each other.
  - A node inside a frame keeps its own clicks and right-click menu.
  - **Generate** says why when the graph cannot be turned into code,
    instead of only writing it to the log.
  - Guide: `docs/user-guide/graph-editor/groups-frames-and-names.md`.
- **Studio Debugger Local Debug runs the sample you pick**, item N of your
  data prepared the way validation sees it (fixed steps and Normalize, no
  random augmentation), for images, tables in memory or on disk, sparse
  features and audio; the Overview's Sample line names it and its part of the
  split ("row 7 of blobs, test"). Other data kinds still run a synthetic
  sample and say so. Local Debug also runs branched graphs (skip connections,
  Add, Concatenate) by their graph plan, as training does. On a reopened
  project, Local Debug (and the other Studio Debugger runs) loads the graph's
  data first, the way Train does, instead of stopping with "Data is not
  loaded".
- **Device names read as names everywhere.** ArrayFire reports CUDA and OpenCL
  devices as "NVIDIA_GeForce_GTX_1050_Ti"; the backend now gives them with
  spaces, so the Training Dashboard, the Studio Debugger, logs and Compile show
  "NVIDIA GeForce GTX 1050 Ti". Plugin SDK: `cyxwiz::DeviceDisplayName`.
- **Compile (F7) estimates a training step's memory for every layer kind.**
  The old note counted only Dense layers on image graphs (3 MB for the 1.2 M
  parameter ResNet example, and an error above a guessed 3 GB). The estimate
  now comes from the built model: weights, gradients, the optimizer's state,
  kept state and the batch's activations, including attention weights,
  recurrent gates and convolution columns; on the ResNet example it is
  1.35 GB against 1.41 GB measured. It shows as a tile and a breakdown, with
  the device's share when known, and never blocks training. The parameter
  count leaves BatchNorm's running statistics out. Plugin SDK:
  `Module::CachedElementsPerSample` and `BackwardWorkingElementsPerSample`
  let a module report what it keeps; `Optimizer::StateTensorsPerParameter`.
- **BatchNorm's running mean and variance are state, not parameters missing
  a gradient.** Local Debug no longer reports them (24 on the ResNet example)
  as "parameters missing gradient", and Gradient Health no longer says needs
  attention for them. Plugin SDK: `Module::GetStateNames()` names the
  `GetParameters` keys a module keeps but does not train; the gradient check
  and training skip them. Python modules declare such a tensor with
  `add_state(name, value)` and update it with `set_state`.
- **Audio augmentation applies to training clips only.** The AudioAugmentation
  node's noise, time stretch and pitch shift used to alter validation and
  test clips too, so their metrics changed from run to run.
- **The CyxWiz Studio bar is one row that never hides Train** (guide in
  `docs/main-window/toolbar.md`). What does not fit folds into **More**
  instead of being cut off; Compile and Local Debug keep their names.
  - **Code** (Generate into Script Editor, Save as .py) replaces the gear
    and Export icons. It says why when the graph cannot be turned into
    code, and a line under the bar says what was written where and when.
    Generated files carry the time they were generated (they carried the
    time the Engine was built).
  - The framework shows only in Code Gen mode; in the other modes the Code
    menu names the one it uses.
  - **Pause** / **Resume** and **Stop** are on the bar while a model or a
    PPO policy trains. Train is greyed, with the reason, while a Data Input
    loads its data.
  - The Studio's tab names the graph, with a dot while it has unsaved
    changes.
  - An empty canvas says how to start, with Search nodes, the Nodes panel
    and the example graphs.
  - **Find** (Ctrl+F) sits in the canvas corner, marks every match and
    keeps Enter, F3 and Esc working while you type.
  - Save on an empty canvas says why nothing was saved; the graph menu has
    **Export a copy of the graph**.
- **Studio fixes.**
  - Delete no longer removes the selected nodes while you type in another
    panel.
  - Undo removes a Flatten that Insert Flatten added.
  - Duplicate keeps what you copied.
  - Zoom stops at 25% and 200% and keeps the view centred; + and - zoom.
  - Local Debug cannot start twice.
  - Clear and Load wait while the graph is busy, and say why.
  - Nodes, notes and frames dropped on the canvas land under the pointer.
    Notes in saved graphs show a little higher than before.
  - A graph opened from the start page, the Asset Browser or the command
    line comes to the front instead of staying behind the Script Editor.
  - Ctrl+Z right after Load no longer brings back the previous canvas
    under the loaded graph's name (Save would have written it over the
    loaded file).
  - Moving nodes is an undo step (one per drag); after an undo the links
    keep their compile colours instead of turning grey.
  - When Compile folds into **More**, a dot in Compile's colour on **More**
    keeps its state on the bar.
  - Undoing back to the saved layout clears the unsaved dot (positions are
    saved to a hundredth of a grid unit).
- **The menu bar's right end** (guide in `docs/main-window/menus.md`): your
  account sits in the window's top-right corner as initials, name and plan
  (it was a bare icon with the email as a tooltip), its menu says who you are
  and adds **Servers...**; the project name opens Show in Explorer, Copy Path
  and Close Project. New items: File > Show Project Folder, View > Full
  Screen (F11), Help > Documentation (F1), API Reference, What's New, Known
  Issues and Open Logs Folder (the first two were planned).
- **Studio Debugger > Runtime > Timeline zooms and clusters** (guide in
  `docs/main-window/monitor.md`): drag across the lanes to zoom, **Whole run**
  to go back; short events that would overlap merge into a bar with their
  count (hover lists them, click zooms in); a long event others happened
  during is a band under them; only failed events are red and warnings
  amber (a `device_resident` loss step was drawn red); every event the
  trace keeps is drawn, not the last 42 a thread; a legend.
- **The font atlas uses a quarter of the GPU memory** (32 MB instead of
  128 MB): glyphs are no longer oversampled (they are pixel-snapped, so it
  bought nothing), and the five extra icon packs keep only the node icons
  the canvas draws.
- **A seed repeats on every operating system and device** (guide in
  `docs/usage/seeds_and_reproducibility.md`). Splits, folds, batch order,
  balancing, augmentation, samples and weight initialisation draw the same
  numbers on Windows, Linux and macOS and on CPU, CUDA and OpenCL; until now
  they repeated only on one platform. **The same seed now gives different
  splits, batches and initial weights than in earlier releases, once**, so a
  rerun old project's metrics can move a little.
  - Audio augmentation repeats from the DataLoader seed, and Add Noise no
    longer adds the same noise to every clip (`add_noise(seed=...)`).
  - Plugin SDK: new header `cyxwiz/portable_random.h` (shuffle and draws
    that are the same with every compiler).
- **Tools > Monitoring is one Monitor window** (guide in
  `docs/main-window/monitor.md`, example `examples/python/system_memory.py`)
  with tabs System, Memory, Loaded data and Frames. It replaces Memory
  Visualization and System Monitor.
  - Every figure is measured, on Windows, Linux and macOS. The old System
    Monitor showed made-up numbers on Linux and macOS, and the old memory
    charts were never filled in.
  - The compute device card says what the Engine holds on the device and,
    for NVIDIA cards, what the device has free for every program. Other
    drivers read "Not reported by this driver".
  - The Engine's memory is recorded all the time (process, device, tables,
    tensors), so the Memory chart has a history when you open it. Export
    asks where to save.
  - **Clear Caches...** opens at any time and lists every cache with its
    size (it did nothing before the first training run). **Free Unused
    Memory** (was Garbage Collection) says what it freed.
  - The Engine no longer re-lists the compute devices several times a second
    while these windows are open.
- **Tools > Diagnostics switches are kept** between sessions and are also in
  Preferences > General.
  - **Log Frame-rate Changes** (was Log Idle Mode Transitions) logs every
    change of pace: idle, another window in front, minimised.
  - **Log Every Python Command** (was Verbose Python Logging, which changed
    nothing) logs each command with its duration.
  - **Frame Time Overlay** shows the whole frame and the Engine's own
    interface-building time as two figures (they shared one label).
- **Studio Debugger > Runtime**: the Timeline is drawn on a time axis (new
  runs), the memory bars are named for what they measure (host tensors,
  with a peak per run), and the Crash view no longer reads a file every
  frame.
  - Plugin SDK: new header `cyxwiz/device_memory.h`
    (`FreeUnusedDeviceMemory` answers what it gave back;
    `ReleaseUnusedDeviceMemory` is unchanged). Python: `pycyxwiz.system`.
- **Tools > Model is one window** (guide in `docs/usage/model_tools.md`,
  example `examples/cyxgraph/model_tools`) with tabs Summary, Learning
  rate, Explain, Health and Projector; its menu items open it on a tab.
  - Summary counts parameters and multiply-adds the way PyTorch does
    (checked on five models), with the memory of a batch's activations.
  - Learning rate runs a real range test on a copy of the model and
    suggests a rate (steepest fall or lowest / 10); **Use** writes it into
    the optimizer node.
  - Explain shows Grad-CAM, saliency and Integrated Gradients for any kept
    test row, as Captum computes them, on the model's own device.
  - Health is recorded during every training: weight and gradient size by
    epoch, a weight histogram and dead ReLU units; the Training Dashboard
    warns and links to it.
  - Projector maps a layer's features of the test rows (PCA, t-SNE, UMAP).
  - The Model Summary, Architecture Diagram, Learning Rate Finder, Grad-CAM,
    NAS and DNN Inference windows are gone (the diagram is the canvas; NAS
    had no search; DNN Inference ran fixed demo networks). The Grad-CAM and
    Saliency Map nodes are no longer in the node list.
- **Results > Test has Errors, Threshold and Calibration**: the mistakes by
  pair with their images, thresholds by F1, recall or cost, a confidence
  floor for several classes, and temperature / Platt / isotonic calibration
  (checked against scikit-learn). A threshold and a calibration can be kept
  with the model: the next test applies it, checkpoints and exports carry
  it, and the local inference server returns calibrated probabilities.
- A graph that reads a CSV of pixel columns into a CNN through a leading
  Reshape (784 -> 28,28,1) trains, and compiles before its data is loaded.
- **pycyxwiz.model**: the Model window from Python on a `Sequential`:
  `summary` (the same multiply-add counter), `lr_range_test` /
  `LearningRateRange`, `saliency`, `smooth_grad`, `integrated_gradients`,
  and the calibration fits (`reliability`, `fit_temperature`, `fit_platt`,
  `fit_isotonic`); numpy optional. Example `examples/python/model_tools.py`.
- **Plugin SDK**: new headers `cyxwiz/calibration.h`,
  `cyxwiz/learning_rate_range.h` and `cyxwiz/model_cost.h`
  (`CountMultiplyAdds`, `ModuleCostInput`); the convolution, dense,
  recurrent and attention modules gain a non-virtual `CostInput`.
  Layout changes: `SequentialModel` gains a member (`SetForwardObserver`),
  and `GradCAMResult` is rewritten (the `overlay` field is gone; maps are
  the gradient at the layer's output, as pytorch-grad-cam). A plugin that
  subclasses or holds a `SequentialModel` by value, or reads
  `GradCAMResult`, must be rebuilt against these headers.

- **Tools > Optimization and Calculus is one window** (guide in
  `docs/main-window/optimization-and-calculus.md`). Its six menu items open it on
  Optimizers, Curvature, Linear, Quadratic, Derivative or Integral. It takes
  typed formulas with exact derivatives, follows the training optimizers on
  a formula's contour map, solves linear and quadratic programs of any size
  with HiGHS (shadow prices, infeasible and unbounded in words), and gives
  adaptive integrals with an error estimate. The six separate windows are
  gone.
- The Template nodes GD Visualizer, Convexity Analyzer, LP Solver, QP
  Solver, Differentiation and Integration are no longer in the node list. They had no executor; the window does that
  work, and the Portfolio Weights node brings a program into a graph.
- **Plugin SDK (`cyxwiz/optimization.h`) is rewritten**: `LinearProgram`,
  `QuadraticProgram`, `ProgramResult`, `Optimization::SolveLinearProgram`,
  `SolveQuadraticProgram`, `PortfolioProgram` and `FollowOptimizer`.
  Removed: `GradientDescent`, `MomentumGD`, `Adam`, `RMSprop`,
  `AnalyzeConvexity`, `ComputeHessian`, `SolveLP`, `SolveLPWithBounds`,
  `SolveQP`, `SolveUnconstrainedQP`, the numerical derivative and integral
  functions, the test functions (Rosenbrock, Sphere, ...), `VectorNorm` and
  their result structs. Their replacements are in `cyxwiz/calculus.h` (`Calculus::
  Integrate`, `Differentiate`, `ErrorByStep`, `CurvatureAt`,
  `CurvatureOverRange`) and `cyxwiz/expression.h` (`Expression`).

- **Tools > Text opens Data Studio's Explore > Text** (Tokenization: Tokens,
  Word Frequency: Words, TF-IDF Analysis: Terms, Word Embeddings: Embeddings,
  Sentiment Analysis: Sentiment; Data > Tokenization: Tokens). The five
  separate text windows are gone; Language Model Generation stays a window.
- **The Sentiment Analysis node is VADER** (vaderSentiment 3.3.2, checked
  rule for rule): it adds `<text>_compound`, `<text>_positive`,
  `<text>_neutral`, `<text>_negative` and `<text>_sentiment` ("positive" from
  0.05, "negative" at -0.05 and below, else "neutral") beside the input
  columns and keeps the label and the split. The Simple and AFINN methods are
  gone: a saved graph's `method` and `label_col` settings are ignored, and a
  graph that read the old output columns needs the new names.
- **The TF-IDF and Count Vectorizer nodes split words by one rule** shared
  with Explore > Text: letters and digits of any script, lower-cased, two or
  more long, an apostrophe inside a word kept ("don't"); the English stop
  words are scikit-learn's `ENGLISH_STOP_WORDS` and their contractions. The
  feature columns can differ from before: refit a saved vectorizer state
  rather than reusing it.
- **Text Clean keeps the letters, digits and marks of every script** when it
  removes special characters (it kept ASCII only).
- **The t-SNE node's `learning_rate` defaults to 0 = auto** (scikit-learn's
  rows / 48, at least 50); a typed value still wins. Small data now
  separates in 3D as it does in scikit-learn.
- The Template nodes Word Frequency and the second Tokenizer are no longer in
  the node list (Explore > Text > Words and the Tokenizer node do that work).
- **Plugin SDK (`cyxwiz/text_processing.h`)**: `Stem` is the Porter (1980)
  algorithm (NLTK's ORIGINAL_ALGORITHM); `GetStopwords` returns
  scikit-learn's list and the contractions; `ComputeTFIDF` / `ComputeTF` use
  raw counts on `Words`. Removed: `SentimentResult` and the lexicon sentiment
  functions (use `Vader`), the sample text generators, and
  `CreateOneHotEmbeddings` / `CreateRandomEmbeddings`. Added: `Words`,
  `NGrams`, `Terms`, `Vader` and `VaderScores`.

- **Training Dashboard points are the mean since the previous point**, not
  the epoch's running mean, so the curves no longer jump at each epoch start;
  the training cards' "best" names a whole epoch, never one batch.
- **Data Studio ML readiness follows the flow back from each Data Split
  input**: through a Quality Analyzer to its Data Input, or to a step's run
  result (SQL, Text Clean, ...), and says which one has not been loaded or run.
- **Canvas groups follow the zoom**, and a group's name no longer sits on its
  first node's title.
- **Plugin SDK: `cyxwiz::image::RandAugmentOp` is now `AugmentOp`** in
  `cyxwiz/image_augmentation.h`, with a new `Invert` value: AutoAugment,
  TrivialAugment and AugMix pick from the same list as RandAugment. A plugin
  that names `RandAugmentOp` needs the new name; `kRandAugmentOps` (14)
  still counts RandAugment's own ops, `kAugmentOps` (15) the whole list.
- **Image Rotate fills the corners outside the image with 0 through
  torchvision's fill mask** (RandomRotation's default), which changes
  bilinear borders slightly.
- **Recurrent layers (RNN, LSTM, GRU) now reset their state at the start of
  every forward call.** Each batch starts from a zero hidden (and cell)
  state, matching PyTorch and TensorFlow defaults and making CPU and GPU
  training numerically identical. Previously the CPU path carried the
  final state of the previous batch into the next one; training numerics
  may shift slightly if a workflow relied on that. Streaming inference or
  deliberate truncated BPTT can still seed a call explicitly through the
  layer's hidden/cell state setters, which apply to the next forward call
  only.
- Bidirectional LSTM (and RNN) training no longer fail closed: both run as
  split forward/reverse branches, like GRU, on the CPU reference or the
  native neural provider.

### Added

- **A Plot node shows what a node does to images.** On an image-folder Data
  Input it is a gallery: the images a page at a time with their class, a
  class filter with counts, file order or random, and the page and picture
  size. On an image step (Resize, Image Edges, a flip) it shows a few
  samples, each the picture entering the step beside what it makes; an
  output of more than three channels shows each channel, a per-batch step
  four draws. Click a picture for full size. **File list (table)** still
  gives the table and its plots. Change a step (a threshold, a size) and
  the open window reads the pictures again by itself; the defaults are in
  Preferences > Studio.
- **Image Edges takes your own kernel.** Pick **Custom kernel** as the
  method, set the size (up to 31 x 31) and type the numbers in a grid, or
  start from Sobel, Prewitt, Scharr, Laplacian or Roberts and change them.
  The kernel finds the x changes and, turned, the y changes (joined by
  Direction, as Sobel's are), or runs on its own like a Laplacian. The sum
  under the grid says whether it is an edge kernel. Image Edges' Properties
  now show only the settings the chosen method reads.
- **Thrown objects in training and the Stress test.** A MuJoCo task's
  Environment node gains **Throw every**, **Object** (Ball, Box, Capsule,
  Cylinder or Any) and Size, Mass and Speed ranges under Robustness
  (training): each copy throws objects at the robot at its own random times,
  from any side, aimed where the robot will be, so a policy learns to stay
  up under them. Policy Playback's Stress test has **Thrown objects** again
  (a throw every 1.5 s of up to 5 kg at up to 10 m/s times the difficulty).
  A choice row that does not fit a narrow panel now wraps instead of
  cutting off its last options.
- **SAC (Soft Actor-Critic) trains policies from the canvas.** A second RL
  learner beside PPO, for continuous actions: the **SAC (MLP 256-256)**
  pattern (Environment, actor layers to a Policy Head, Q layers to the new
  **Q Head**, the **SAC** node) trains with Stable-Baselines3's SAC from a
  replay buffer on the training device, its settings SB3's with **Tuned
  for HalfCheetah-v5** loading RL Zoo's. The dashboard shows critic and
  actor loss, the entropy weight and the replay buffer, with SB3's
  recorded curve under the reward; the trained policy plays, saves and
  loads as PPO's does, and Code Gen writes it as an SB3 SAC script. On an
  NVIDIA GPU with the CUDA GPU pack the actor, both Q networks and their
  targets run as fused kernels. Checked against SB3 on three seeds:
  InvertedPendulum reaches a mean return of 950 at about 105,000 steps
  (SB3 105,600-108,700) and HalfCheetah ends 1,000,000 steps at
  8,300-11,100 (SB3 7,800-10,700), about twice PPO's. Examples:
  `examples/cyxgraph/rl/sac_inverted_pendulum.cyxgraph` and
  `sac_half_cheetah.cyxgraph`. **Preferences > Simulation > Replay buffer
  size** sets a new SAC node's buffer. See `docs/usage/rl_training.md`.
- **TD3 (Twin Delayed DDPG) trains policies from the canvas.** A third RL
  learner, for continuous actions: the **TD3 (MLP 400-300)** pattern has
  the same shape as SAC's with the new **TD3** node, which trains with
  Stable-Baselines3's TD3 (two Q networks, a delayed policy update, target
  smoothing) and explores with Gaussian noise of 0.1 or none; **Tuned for
  HalfCheetah-v5** loads RL Zoo's settings. The dashboard shows critic and
  actor loss, the exploration noise and the replay buffer, with SB3's
  recorded curve under the reward; the policy plays, saves and loads as
  SAC's does, and Code Gen writes an SB3 TD3 script. The GPU's fused
  kernels now take layers of up to 512 units, so TD3's 400-300 networks
  run fused as well. Checked against SB3 on three seeds: InvertedPendulum
  reaches 950 at 101,000-121,000 steps (SB3 109,000-123,100) and
  HalfCheetah ends 1,000,000 steps at 8,900-9,800 (SB3 over six seeds
  7,700-10,400; the Engine's mean 98.7 % of SB3's).
  Examples: `examples/cyxgraph/rl/td3_inverted_pendulum.cyxgraph` and
  `td3_half_cheetah.cyxgraph`. See `docs/usage/rl_training.md`.
- **DQN (Deep Q-Network) trains policies from the canvas.** A fourth RL
  learner, for a choice of actions: the **DQN (MLP 64-64)** pattern is an
  Environment, Q layers ending in a **Q Head** (one value per choice under
  DQN) and the new **DQN** node, which trains with Stable-Baselines3's DQN
  (a target network, Huber loss, the gradients' norm clipped,
  epsilon-greedy exploration falling over the first part of the run);
  **Tuned for CartPole-v1** loads RL Zoo's settings. The dashboard shows the
  loss, the exploration rate, the chosen actions' mean Q and the replay
  buffer, with SB3's recorded curve under the reward when the settings and
  layers match; the policy plays the highest-Q choice, saves and loads, and
  Code Gen writes an SB3 DQN script. Checked against SB3: four gradient
  steps and two target updates match to 6e-8, and over 8 seeds on CartPole
  the Engine's mean return over the second half of the run is SB3's (CUDA
  154.4, CPU 165.5, SB3 154.6). Example:
  `examples/cyxgraph/rl/dqn_cartpole.cyxgraph`. See `docs/usage/rl_training.md`.
- **The SB3 reference curve needs the same layers too.** The dashboard drew
  a recorded Stable-Baselines3 curve under any run with the same settings;
  it now also needs the networks' layer widths to be the recorded ones (RL
  Zoo's 256-256 for CartPole's DQN, for example).
- **Fixed: a two-choice setting turned into a dropdown once changed.** The
  reset button beside a changed value took the room the toggle needed; the
  toggle now stays a toggle, flowing onto two lines in a narrow panel.
- **Make a Python node.** **Nodes > Make a Python node...** (also in the
  Studio toolbar's More menu) writes a node in Python from a form: pick the
  kind (Activation, Layer or Loss, which fixes the pins), name it, add
  settings, and type the method bodies; each kind starts from a node that
  works. **Check** runs the gradient check, **Create node** writes the source
  to the project's `nodes_src` and the bundle to its `nodes`, approved for
  you, and the node is in the Nodes panel at once (under Plugins). It
  replaces the Custom Node Editor, whose nodes never reached the Nodes panel.
  Example: `examples/python_nodes/node_maker`.
- **Save selection as pattern, and My patterns.** Select nodes, right-click
  the canvas and choose Actions > Save selection as pattern...: the dialog
  says which links are kept and which leave the selection, and saves a block
  (with a Block input where an outside link fed it) or, with a Data Input
  and an Output, a full graph. Your patterns are listed under My patterns,
  saved in `%APPDATA%\CyxWiz\patterns` (`~/.cyxwiz/patterns` on Linux and
  macOS) whatever folder the Engine starts in, with Show in folder and
  Delete (to the Recycle Bin or Trash). See
  [Patterns](main-window/pattern-browser.md#my-patterns-saving-your-own).

- **ResNet-18, MobileNetV2 and MobileNetV3 Small patterns.** Full graphs of
  torchvision's networks, every layer named as torchvision names it, so
  torchvision's ImageNet weight files fill them through **Start from > A
  weights file**. **num_classes** sets the head (other than 1000, it starts
  fresh) and **freeze_backbone** trains only the head. See
  [Patterns](main-window/pattern-browser.md#starting-from-torchvisions-weights).
- **CyxWiz Cream theme.** A warm light theme beside CyxWiz Light: a cream
  window, ivory fields and menus, warm brown text, the CyxWiz purple accent
  (View > Theme or Preferences > Appearance; the Theme Editor changes any
  of it).
- **Squeeze-Excitation node.** Scales each channel of a feature map by a
  learned gate (mean over the map, Dense - ReLU - Dense - Sigmoid), as
  torchvision's SqueezeExcitation. Settings: the hidden width (channels /
  reduction or an exact number), the inner activation (ReLU, Hardswish,
  Swish), the gate (Sigmoid, Hardsigmoid) and bias. Properties lists the
  six steps inside the node with their outputs and weights ("Inside this
  layer").
- **Nodes menu commands work from the menu bar.** Group Selected, Duplicate,
  Delete Selected and Freeze in the Nodes menu were always greyed when the
  menu was opened, because the open menu took the focus from the canvas; the
  canvas now keeps it while a menu is open.
- **Frozen layers.** Every layer node with weights (Dense, the convolutions,
  the normalisations, Squeeze-Excitation, recurrent and attention layers) has
  a **Frozen** setting: the layer keeps its weights while the rest trains.
  BatchNorm adds **When frozen**: keep its running statistics (default) or
  keep updating them. Both are checked against PyTorch with `requires_grad`
  off. The As compiled card shows "Weights: N frozen".
- **Freezing from the canvas.** A frozen node is dimmed with a snowflake
  mark, and the line under the canvas shows "Trainable N · Frozen M".
  **Nodes > Freeze** (also in the canvas right-click menu under Actions)
  freezes or unfreezes the selection, every layer loaded from the weights
  file, all but the head, or all but the last N layers. **Preferences >
  Training** sets what a new BatchNorm does with its statistics when frozen.
- **MobileNetV2 and MobileNetV3 checked against PyTorch.** Built from canvas
  nodes and started from torchvision's published ImageNet files, both give
  torchvision's outputs, as ResNet-18 does. Squeeze-Excitation takes
  torchvision's `fc1` / `fc2` weights by name, and weight files in PyTorch's
  format from before 1.6 (torchvision's MobileNetV2 file) are read.
- **ResNet-18 fine-tuning example.** `cats_dogs_resnet18_finetune.cyxgraph`
  is torchvision's ResNet-18 node for node, started from the published
  ImageNet weights with the backbone frozen (86.29 % test accuracy on cats vs
  dogs after three epochs; 92.60 % after three more with every layer
  training). Checked against PyTorch: with those weights the
  graph's outputs equal torchvision's.
- **Start training from a published weights file.** Data Loader >
  Checkpoints > **Start from** is now one choice: random weights, a
  checkpoint of an earlier run, or **a weights file** (a PyTorch state-dict
  `.pth` / `.pt`, or `.safetensors`). Layers are matched by node name and
  PyTorch's layouts are converted; a layer the file has no fitting weights
  for starts fresh. The dialog shows what the file gives the graph before
  training, with a match report per layer. PyTorch is not needed and the
  file is never run. See docs/usage/pretrained_weights.md.
- **ReLU6 activation node.** `min(max(x, 0), 6)` (torch.nn.ReLU6), the
  activation of MobileNetV1 and MobileNetV2; also `pycyxwiz.relu6`, `ReLU6`
  and `ReLU6Module`.
- **Bias switch on the convolution nodes.** Conv2D, Depthwise Conv2D, Conv1D,
  Conv3D and ConvTranspose2D have a **Bias** setting (on by default). Off is
  what a convolution followed by BatchNorm uses in ResNet and MobileNet.
- **Padding on MaxPool2D and AvgPool2D.** A **Padding** setting (0 by
  default, at most half the pool size), as `torch.nn.MaxPool2d(padding=...)`.
- **Hardsigmoid activation node.** `relu6(x + 3) / 6` (torch.nn.Hardsigmoid),
  a sigmoid made of straight pieces; also `pycyxwiz.hardsigmoid`,
  `Hardsigmoid` and `HardsigmoidModule`.
- **Hardswish activation node.** `x * relu6(x + 3) / 6` (torch.nn.Hardswish),
  the activation of MobileNetV3; also `pycyxwiz.hardswish` and
  `HardswishModule`.
- **One-cycle learning-rate schedule.** `lr_schedule = one_cycle` on any
  optimizer node: torch's OneCycleLR over the run's optimizer updates, with
  `learning_rate` as the peak and `warmup_ratio` as the rising share.
- **SGD: Nesterov momentum and weight decay.** The SGD node gains
  `nesterov`, `weight_decay` and `weight_decay_exclude` (none /
  norms_and_biases), with torch.optim.SGD's arithmetic. Before, a
  `weight_decay` on SGD was ignored with a warning.
- **Image Gabor node.** A bank of striped kernels over every image, done
  once when the images are prepared: one channel per orientation and
  wavelength (4 x 2 by default), as the energy of both phases or one phase.
  With Keep image the model reads the photo and the bank (`[H, W, 3 + 8]`);
  the channels are named and shown as a sheet. Example:
  `examples/cyxgraph/cats_dogs_gabor_bank.cyxgraph`.
- **Images with more than three channels.** Image Edges can keep the image
  and add the edge map as a 4th channel (`keep_image`); the model then
  reads RGB + edges. Steps after it run on each channel; colour steps and
  ImageNet statistics say why they need RGB; Normalize's per-channel rows
  are named (R, G, B, edges). Such an image is shown as a sheet: the colour
  picture and one named grey tile per further channel, in Data Studio >
  Prepare (thumbnail with `+1`, hover for the sheet), Explore > Images and
  the Studio Debugger's Inspector, Top images, Embedding and Where it looks.
- **Image Edges: one direction, the angle, LoG and DoG.** Sobel and Scharr
  take `direction` (magnitude, x, y or angle); two new methods are `log`
  (Laplacian of Gaussian, with `sigma`) and `dog` (Difference of Gaussians,
  `sigma` and `sigma2`). Image sets prepared before stay valid.
- **Image Filter node.** One fixed kernel over every image, done once when
  the images are prepared: a classic one (identity, box, sharpen, emboss,
  outline, Prewitt x / y, Roberts x / y, Kirsch and Robinson in eight
  directions) or the numbers you type (`0 -1 0; -1 5 -1; 0 -1 0`), with
  Normalize, a border choice and three ways to store answers outside 0 to
  255 (clip, absolute, around mid-grey). On the canvas and in Data Studio >
  Prepare. Example: `examples/cyxgraph/cats_dogs_image_filter.cyxgraph`.
- **Neural Architecture Search trains its best versions.** Tools > Model >
  Neural Architecture Search reads the input and output sizes from the
  graph (no typed Input Configuration). It shows the quick score as a card
  with its parts. Each change (add, remove, swap a layer, units, activation)
  is a step with its score; Apply puts the version on the canvas (Ctrl+Z
  undoes) and "Back to the graph's version" drops the steps. The search
  keeps the 10 best different versions; **Train the best N** trains them
  the way Train does (data prepared once, the model in use untouched) and
  gives each one's validation loss and accuracy, with Apply per row. Search
  defaults are in Preferences > Search. Guide:
  `docs/usage/neural_architecture_search.md`.
- **Hyperparameter Search trains the graph.** Train > Hyperparameter
  Search picks what to vary from the compiled graph (layer sizes, the
  optimizer's rates, the DataLoader's batch size and epochs; not the output
  layer) with a starting range around each value, and searches by Grid,
  Random or Bayesian. Each trial trains the way Train does, on data
  prepared once; the Trials view shows progress (Stop keeps the trials
  done, and the line says whether a search finished, was stopped, reached
  its time limit or had three trials in a row fail), the best trial (Apply best
  to the graph, Ctrl+Z undoes; Export CSV), the score per trial and every
  trial's values, scores and failures. Before, the panel took free-text
  parameter names and never trained. Preferences > Search sets how a new
  search starts (method, trials, time limit, score). Guide:
  `docs/usage/hyperparameter_search.md`.
- **Favourites and Recent in the Nodes panel.** Star a card (or right-click
  it) to keep the node under Favourites at the top of the panel; Recent
  lists the last nodes you added, newest first, as chips to click or drag.
  The filter gains *Favourites*. Both are saved with your Engine settings
  (every project); **Preferences > Nodes panel** turns Recent off, sets how
  many it shows and clears it. Guide: `docs/main-window/nodes-panel.md`.
- **Layer capture for the Studio Debugger** (Preferences > Studio Debugger,
  off to start). Local Debug and training can keep every layer's input and
  output, weights and gradients. Training takes a snapshot every N epochs and
  after the last one, on the debugger's picked sample or a batch of 8, and
  training comes out exactly the same with it on or off. Captures are saved
  with their run, and only the last 10 runs keep theirs; Model > Layers shows
  them (below). Your defaults for when, what, which input and the
  feature-map colour (Heat or Grayscale) are kept in Preferences; Layer
  capture in the debugger's toolbar changes them for the session, shows one
  snapshot's size for the model on the canvas and saves them as your
  defaults. Guide: `docs/user-guide/training/studio-debugger.md`, "Layer capture".
- **Studio Debugger Full size**: a toolbar button hides the side panels
  while the debugger is shown and brings them back afterwards.
- **Studio Debugger > Model > Layers**: every captured layer with the views
  its tensors support. Feature maps (strongest channels first, Heat or
  Grayscale), each unit's value, a histogram of the values, and weights and
  gradients as a heatmap whose cells give their index and value. The
  Inspector shows the sample as the model received it and the clicked map
  enlarged. Saved runs show their captures too, and a batch of 8 steps
  through its items. The view names the picked item, its label and the
  model's prediction ("predicted cat, 99.0 %", read the way the loss reads
  the output), groups the layers by the graph's canvas groups, gives each
  layer's kernel, stride and parameter count, orders feature maps by mean,
  peak or number (a Preferences default too) and slices conv weights by
  kernel position. The first convolution's **Filters** view draws each
  learned filter as a small RGB (or grey) picture with its weight norm.
  **Where it looks** shows which parts of the input the model relies on:
  each image patch, token or table feature is covered in turn and the
  model runs again on the GPU; the change in the picked class's score is
  drawn over the input. The prediction shown now comes from the evaluation
  pass (dropout off), the same one Where it looks scores. **Saliency** is
  the second method: the gradient of the picked class's logit with respect
  to the input, as its size or gradient × input, from one forward and one
  backward pass (for text, at each token's embedding); checked against
  PyTorch. The method and what saliency shows are Preferences defaults.
  **Training snapshots** can be browsed: Overview > Runs lists training runs
  that kept layer snapshots beside Local Debug runs; Overview > Compare shows
  a training run's snapshots with each epoch's loss and validation accuracy;
  Model > Layers steps through them keeping the layer and channel, and
  **Compare with** draws the same view for two epochs side by side.
  **Top images** shows, for a layer's channels, the 9 images (of 320 spread
  over the data) that excite each most: the Dense head's strongest votes per
  class, the clicked channel, or this sample's strongest channels; ranked by
  a channel's maximum or mean over its map.
  **Contributions** shows how a Dense layer's output was computed for the
  sample: its largest w × x terms, the sum, bias and value, and where an
  input comes from.
  **Embedding** projects 320 items' values at a flat layer to 2-D (PCA,
  t-SNE or UMAP), coloured by true or predicted class with the mistakes
  ringed; click a point to inspect its item.
  **Unit weights** draws each unit of a Dense layer that reads the image
  flattened as the picture of what it looks for, the strongest units first;
  click one for it large with its bias, value and top images.
  Guide: `docs/user-guide/training/studio-debugger.md`, "Model > Layers".
- **The Portfolio Weights node** (Analytics): the least risky mix of assets
  from a table of returns, with an optional target return and long only,
  fitted on the Train rows; one row per asset with its weight, mean, sd and
  share of the risk. Quadratic > From a returns table in the window reads
  the same problem and adds this node (example:
  `examples/cyxgraph/portfolio/`).
- **Python: `pycyxwiz.calculus`** (`Expression`, `integrate`, `derivative`,
  `step_errors`, `curvature`, `curvature_over_range`, `gauss_legendre`) and
  **`pycyxwiz.optimize`** (`linprog`, `qp`, `portfolio`, `follow`), checked
  against scipy and torch (example: `examples/python/optimization_calculus.py`).

- SDK: `cyxwiz::TimeSeriesStop` (time_series.h): while one lives, the time
  series fits of the thread (exponential smoothing, ARIMA, STL, the ADF
  test) ask its stop query between passes and end with "Cancelled.".
- **Data Studio Explore > Text**: one text column, grouped by a category or
  the label, in five looks: Words, Terms (TF-IDF: what sets each group apart,
  a row's terms and the rows most like it, the text quality), Sentiment
  (VADER per row and group), Tokens (the Tokenizer node's tokenizer: lengths,
  the rows a limit cuts, the vocabulary's coverage) and Embeddings (word2vec /
  fastText skip-gram or CBOW, GloVe, from a sample by default; nearest words).
  Each look adds its node to the graph. Guide in `docs/usage/text.md`.
- **The word map**: word vectors in 3D (t-SNE, UMAP or PCA, k-means clusters
  named by their words), the word looked up and its neighbours ringed and
  joined, labels clear of each other, in a window of its own; also the **Map**
  tab of the Word Embeddings node's dialog.
- **Python: `pycyxwiz.text`** with `words`, `terms`, `english_stop_words`,
  `stem` and `vader`, the same rules as the tab and the nodes (example:
  `examples/python/text_words_and_sentiment.py`).
- **Example: cats vs dogs ResNet from scratch**
  (`examples/cyxgraph/cats_dogs_resnet_scratch.cyxgraph`, guide in
  `docs/tutorials/image-classifier-resnet.md`): 92.6 % test accuracy on one
  GTX 1050 Ti.
- **Python: `BCEWithLogitsLoss(reduction, pos_weight, label_smoothing)`** and
  a `label_smoothing` property.
- **BCE with Logits has `label_smoothing`**: training targets become
  target x (1 - e) + e / 2, the two-class form of CrossEntropy's label
  smoothing; checked against PyTorch. Plugin SDK: `BCEWithLogitsLoss` takes it
  as a third constructor argument (`GetLabelSmoothing` / `SetLabelSmoothing`).
- `KNOWN_ISSUES.md` ships in every release package, next to `LICENSE`. It lists known problems
  in the GPU runtimes and what to do about them. The first entry is an ArrayFire oneAPI bug in
  indexed min / max along rows (arrayfire/arrayfire#3732), which CyxWiz already works around.
- Environment switch `CYXWIZ_DISABLE_NEURAL_PROVIDERS=1` forces every
  recurrent layer onto the portable path for the process, as an escape
  hatch when diagnosing a GPU provider.
- Native neural providers for recurrent training on NVIDIA (CUDA) and
  OpenCL GPUs, selected per run by the device you choose. Stacked and
  bidirectional RNN, LSTM and GRU train on the GPU; the placement audit
  shows which path each layer took.
- On OpenCL devices, recurrent layers with fewer than 16 hidden units
  stay on the portable path because the OpenCL provider measured slower
  than the CPU there; the placement audit says so
  (`opencl_provider_below_retention_floor`). NVIDIA CUDA has no such floor.
- The OpenCL provider is verified on NVIDIA and on Intel integrated
  graphics (UHD 630). When a machine has several OpenCL GPUs, the run's
  selected device decides which one serves it.

### Removed

- **The Wallet panel.** It is gone from View > Panels, the account menu and
  the default layout. It showed made-up balances; paying for compute is not
  done with crypto.
- **Token prices and stakes in the node lists.** Connect to Server and
  Deploy show a node's hourly price without a token name and no longer show
  a staked amount. The Engine no longer reads escrow accounts or lamport
  amounts from a reservation.
- **Deploy > Publish to Marketplace.** The planned item is gone; models are
  not published to a marketplace.
- **The Hugging Face Dataset node and script template.** The node was a
  preview that could not run; the `huggingface_datasets.cyx` script template
  no longer ships. A saved graph with that node does not load and names the
  node to remove; load the data with a Data Input node instead.
- **Server Node: Marketplace, Pool Mining and Wallet.** The three sidebar
  pages, the wallet address in the status bar, the Models page's Marketplace
  tab and the unused Solana wallet code are gone, as are the
  `pool_mining` and `wallet` sections of `server_config.yaml` (an old
  file with them still loads; the sections are ignored). Earnings no longer
  carry a token name.

### Fixed

- **Save selection as pattern names the pattern it would replace.** Two names
  that share a file ("Foo Bar" and "foo-bar") now warn with the existing
  pattern's name.
- **A pattern whose file was moved or deleted outside the Engine can be
  deleted.** Delete takes it out of My patterns instead of refusing with "the
  file is no longer there".
- **A settings folder whose name Windows cannot spell in its code page no longer
  stops the Engine starting.** My patterns are off in that case, and a file in
  the patterns folder with such a name is skipped instead of stopping the load.
- **The Nodes panel's Examples follow the pattern library.** The list and its
  count update after a pattern is saved or deleted, and My patterns stay in the
  Pattern Browser instead of mixing with the shipped examples.
- **A CyxQL count groups by the other columns.** `RETURN type(n) AS type,
  count(n) AS count` gave one row (the first node's type beside the count of
  every node); it now gives one row per type, as in Cypher.
- Query Console: Run on an example puts the query in the editor, so a
  result or an error's line and column read against the text on screen; an
  error says its line and column once.
- **Every Query Console example runs.** "Count nodes by type" stopped with
  "Expected alias after AS" and "List optimizers" with "Expected clause":
  CyxQL refused function words (type, count, size...) as an alias, property,
  label or key, and has no UNION. Function words now work as names, and
  "List optimizers" lists the optimizer types in one query.
- **Edit > Undo, Redo, Cut, Copy, Paste, Delete, Select All and Find work on
  the Studio canvas.** The menu said "Editing: Studio canvas" but sent them
  to the Script Editor, so nothing happened on the canvas; only the keys
  (Ctrl+Z and the rest) worked there.
- **Canvas menus read at the normal size at any zoom.** The right-click
  menus (canvas, node, note, group, frame) and the rename, description and
  freeze dialogs were drawn at the canvas zoom: zoomed out, too small to read.
- A text link beside a button (Cancel beside Replace, Show in folder beside
  Insert) sits on the button's line; it was 4 px higher.
- **Arabic text is drawn.** The interface fonts had no Arabic, so Arabic
  data (dashboard cards, tables, plot labels, legends and hover) showed as
  "???". Noto Sans Arabic is now part of the interface fonts, and the
  dashboard and plots draw Arabic with its letters joined and right to left
  (numbers inside stay left to right). Other windows show the letters but do
  not join them yet.
- **Plot legend colours match the Colour list.** After changing the plot's
  kind or columns, scatter, pie and grouped-bar legends could be one colour
  (or more) off the swatches in the Plot window's Colour list; they now
  always show the colour each series is drawn in, also a colour you picked.
- **The decoder example graph compiles.** `examples/cyxgraph/text` (and
  `task50_gpt_generation_controls`) `causal_lm_decoder_generation_experiment`
  still used the old split Data/Labels pins with its label links removed, so
  it opened with compile errors (and a data path from another machine). It
  is rebuilt on the current graph: a text corpus, a Tokenizer making causal
  windows, Split, Loader, two decoder blocks, a per-position token head, the
  loss and Adam.
- **A language model that tokenizes its text in the graph can be trained.**
  Train refused a graph whose Tokenizer (Causal document windows) sits
  before the Data Split, saying the source table had no token column: it
  checked the raw text before the Tokenizer had run. That check now waits
  for the prepared windows.
- The node icon pack you choose is kept: View > Node Icon Pack and the new
  Node icons row of Preferences > Appearance set it, the next launch starts
  with it, and Reset appearance goes back to Font Awesome.
- The node icon packs (View > Node Icon Pack: Tabler, Remix, Lucide, Iconoir,
  Phosphor) drew the right icons only by chance: most nodes showed "?",
  nothing, or a Font Awesome icon. Each pack now draws the icons it names,
  from a font of its own.
- Font Awesome icons that showed the wrong picture or nothing: the circle of
  nodes (an envelope before), circle pause (an exit arrow), share, compare,
  ranking, left-right arrows, the poll chart, the rockslide (a money
  transfer), the Cosine LR node (empty) and the Scatter item of a table
  column's Plot menu (a ventilator mask, now dots).
- The Calculator bound a leading minus tighter than `^`, so `-2^2` gave 4 and
  `exp(-x^2)` gave exp(x^2). It now reads formulas through the same parser
  as the Optimization and Calculus window: `-2^2` is -4.
- Training with NAdam no longer stops with "NAdam has invalid continuation
  state" after about a thousand steps: the product of its momentum terms
  reaches 0 in float32 there, which is a valid state (PyTorch carries on
  the same way).
- Language Model Generation: a Generate from IDs run started with Details
  open now finishes when Details is closed (the panel stayed "Generating");
  Regenerate, Generate again and Continue further are off while another run
  or a speed measurement runs, or training runs on the session's model, with
  the reason on hover; Regenerate keeps the reply when the prompt cannot be
  built, and Send keeps a chat message that could not start.
- Data Studio Signal > Spectrogram labels its frequencies beside the cells,
  not on top of them.
- The TF-IDF and Count Vectorizer nodes and Explore > Text's Terms count a
  large column in a fraction of the memory: each term is kept once, and a
  row holds its term ids and counts, not a table of strings (300,000 rows of
  words and word pairs, min_df 1: 1.8 GB instead of 6.3 GB, and 29 s instead
  of 102 s, with the same figures).
- Linear algebra on a table of many rows no longer runs the GPU out of
  memory: the SVD (and rank, condition, least squares) of a tall matrix
  comes from its small Gram matrix instead of the full SVD, whose U is rows
  x rows (160,000 rows: 200 GB). Tools > Linear Algebra's From a table and
  the new steps use it.
- The PCA node learns from the Train rows only (it learned from every row,
  validation and test rows included, and dropped the split column when it
  output pc_* alone): its means, deviations and components come from the
  Train rows, every row is projected, the split is carried, and it can save
  and reuse its fitted values like the scalers.
- Data Studio Series and Forecast: Stop ends the fit running in the
  background (it ran on to its end, up to minutes on a long series).
- Training Dashboard: the Active model card no longer shows the internal
  provenance key (`restored_best_checkpoint`, wrapped mid-word) under the
  State line that says it in words.
