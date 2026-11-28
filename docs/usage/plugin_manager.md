# Plugin Manager

**Apps > Plugin Manager** lists every C++ plugin the Engine has loaded, every
installed add-on it refused to load, and every Python node bundle it found,
one card each. **Apps > Loaded plugins > a plugin** with no nodes opens it on
that plugin's card (one with nodes opens the Nodes panel on them). Data
Studio > Explore > Plugins and a graph with a missing extension node also
open it.

At the top: a search box (name, id, author, description; it filters the
bundles too, and a refused add-on by name and id), **Refresh** (looks in the
plugin folders again and starts what is not running) and **Install...**. An
add-on the Engine refused comes first. The plugins follow in name order, so a
card keeps its place when another plugin loads or goes.

The status line under the list counts the plugins in every state that has
one, e.g. *3 plugins: 1 active, 1 waiting, 1 failed*. A refused add-on counts
as *not loaded (check failed)*: *2 plugins: 1 active, 1 not loaded (check
failed)*. When an installed add-on passed its check, the line adds *1 signed
add-on verified*. In a narrow window the two parts go one under the other.

## A plugin's card

- **Its name**, version and author, and its state at the right in words:

  | State | What it means | Its button |
  | --- | --- | --- |
  | Active | Started; its nodes, windows, formats and analytics are there | Disable |
  | Not started | Loaded but not started | Start |
  | Waiting | It waits for a plugin it needs (named in its `plugin.json`) and starts when that one does; or it waits for your answer to its permission request | Start (not while it waits for your answer) |
  | Failed | It could not start; the card says why | Try again |
  | Disabled | You turned it off; its nodes and windows are hidden | Enable |

- **Where it comes from**, on the line under its name:

  | Line | What it means |
  | --- | --- |
  | *Signed add-on, verified at start* (green), then its package version | An installed [add-on](addons.md). Every file matched its signed package before the Engine loaded it |
  | *Signed add-on, verified when it loaded* | The same, for an add-on loaded after the Engine started |
  | *Developer plugin, not signed* (muted), then *loaded from* its folder | A plugin from a plugin folder or from **Install...**, loaded as built. Nothing checks its files |

- Its description, then why it is in that state (nothing when Active), then
  what it adds (*Adds: 2 windows, 3 simulation nodes ...*).
- **Load when the Engine starts**, and what that means for its nodes and
  windows after a restart. An installed add-on loads at every start, so its
  box is ticked until you clear it.
- **Permissions (2 allowed)** opens the permissions it asks for, each with
  your answer (below). **Hide permissions** closes them.
- **Details** opens the facts behind the line under its name; **Hide** closes
  them. A signed add-on: its pack, what the check read (*15 files, 8.7 MB, in
  42 ms*), what it is signed with, the CPU Engine it is built for, its folder
  and that the Engine loaded a checked copy of it. A developer plugin: its
  folder, and that the Engine loaded a copy of it from its plugin cache. A
  click on a value copies it.
- **Actions**: **Open the plugin folder**, **Copy its id**, and
  **Unload...**, which first says what goes (its windows close; graphs with
  its nodes cannot run until it is loaded again) and asks *Keep it* or
  *Unload*.

In a narrow window the buttons of a card go onto another line; none is cut
off.

## An add-on the Engine refused

Before the Engine loads an installed add-on it checks every file against the
add-on's signed package. When a file was changed, removed or added, the
add-on is not loaded and gets its own card, before the plugins:

- Its name and id, **Not loaded** at the right, and *Signed add-on, check
  failed at start* (red) with its package version (*check failed when it
  loaded* when the check ran after the Engine started).
- What happened, naming the file (*bin\mujoco.dll does not match its signed
  package, so the Engine did not load this add-on. Graphs that use its nodes
  show them as not installed.*), then what to do.
- **Repair add-on...** opens the CyxWiz Installer with the add-on selected
  for repair. The installer applies the repair once this Engine is closed. In
  a development build, which has no installer, the button is off and says
  why. If the installer does not start, the card says so under its buttons.
- **Open Installed packs** opens **Preferences > Devices**, where
  **Installed packs** lists the add-on as **Damaged**.
- **Details** lists the pack, how many files differ (*1 of 15 files differs
  from the signed list*), each file with its problem (missing, its size
  differs, same size and different contents, could not be read, not in the
  signed list), when it was checked and its folder.

[Add-ons](addons.md) has the repair steps.

## Permissions

A plugin declares what it needs in its `plugin.json`. Low-risk permissions
(GPU compute, dataset access, training hooks, UI changes) are allowed without
a question: the card shows *Allowed (low risk, not asked)*. For the others
(files on your computer, the network, system commands, Python)
the Engine asks when the plugin first starts:

- The request names the plugin, its id, version and author, and lists what
  it wants with a line on each. Tick the ones to allow.
- **Allow selected** stores your answers (it is off, with the reason, until
  something is ticked). **Start without these** (also Esc) denies them all.
- The plugin starts either way: without a permission, the parts that need it
  stay off. One request is shown per plugin; pressing Start or Refresh again
  while it asks does not open another.

On the card, each permission that needs an answer has **Allowed**,
**Denied** and **Ask again** (asks at the next start). Answers are kept per
plugin version in `%APPDATA%\CyxWiz\plugin_permissions.json`
(`~/.cyxwiz/` elsewhere). A change takes effect the next time the plugin
starts (Disable, then Enable). While the plugin's request is open, its
answers on the card are read-only: answer in the request.

## Installing a plugin

**Install...** opens *Install a plugin*: type or **Browse...** to the folder
that holds the plugin's `plugin.json`, then **Install** (or Enter).

- A problem shows under the path and the dialog stays open with the path as
  you typed it: no folder there, a file instead of a folder, no
  `plugin.json`, a `plugin.json` that cannot be read, or a plugin already
  installed (disabled: press Enable on its card; failed: Try again; loaded:
  Unload it first to load a new build).
- While it installs, the Engine stays responsive and **Cancel** stops it
  before loading starts.
- When some of the plugin's nodes were refused, the dialog says how many and
  why, and stays open; otherwise it closes and the card appears.

An add-on is not installed here: the CyxWiz Installer installs it
([Add-ons](addons.md)).

To build a plugin see [Extension nodes](extension_nodes.md) and the SDK's
quick start.
