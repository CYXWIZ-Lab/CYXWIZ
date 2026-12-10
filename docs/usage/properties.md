# Properties

The Properties panel (right column; sidebar **Properties**, or View > Panels)
shows the node selected on the CyxWiz Studio canvas: what it is, its
settings and where each value comes from, what the compiler built for it,
and what the graph file stores. With nothing selected it shows the graph in
one line: name, node and link counts, and the compile state with the first
error's node.

## The header

Icon and name. Click the name to rename the node; Enter or clicking away
saves it. Under it, one line: type · category · #id · implementation status
(quiet when *Implemented*; *Planned*, *Deprecated* and *External* are
coloured) and the type's badge when it has one (for example *Coming Soon*).

Nodes that are set up in a window of their own have the primary button:
**Open Dialog...** (Data Input, Data Output, Data Convert, Data Loader, Data
Split, Embedding, Tokenizer, Filter rows, SQL Query, Quality Analyzer, Word
Embeddings), **Open Plot window** (Plot) or **Open Dashboard** (Dashboard).

**Actions** holds everything else:

- **Apply preset**: the built-in presets of the type (Dense: Small / Medium /
  Large; Conv2D: VGG-, ResNet-, MobileNet-style; Adam: Default / Fast
  learning / Fine-tuning) and the ones you saved. Hover a preset to see its
  values.
- **Save current as preset...**: saves the node's settings under a name, for
  this node type, in `%APPDATA%\CyxWiz\node_presets.json` (Linux and macOS:
  `~/.cyxwiz/node_presets.json`). A saved preset with a built-in's name
  replaces it. **Delete saved preset** removes one.
- **Reset all settings to defaults**, **Copy settings as JSON** (name, type,
  parameters), **Remove unused keys** (stored keys the rules no longer map to
  a setting), **Show node in canvas**.

## Settings

One row per setting: the label, the editor, and a status mark at the right
when the Engine's rules know the setting:

- ✓ the value is used as shown;
- *dialog* the value is set in the node's dialog;
- *default* the node has no value of its own, the default applies;
- *alias* the value came from an older key that the rules still read;
- *missing*, *conflict*, *stale*, *unsupported* need attention.

Hover the mark for the source key, the owner (Compiler, Runtime, Loader,
Materializer, ...) and the rule's message. **▸ Details** under the rows shows
them under every row. Settings are grouped as their node type declares
(Training, Generation previews, Advanced settings, ...); a group's words are
dropped from its labels ("Max new tokens" under Generation previews). A reset
arrow appears after the label of a row whose value differs from its default
(beside the value when the label fills its column); hover it for the default,
click it to go back. The value keeps its - / + steps. A value is written to
the node only when you change it: looking at a node changes nothing.

Numbers are typed fields with - / + steps, never sliders: type the exact
value, or step it. A setting with a range keeps its value in the range;
its step is 0.01 for a range up to 1 (the Data Split's ratios), 0.1 up to
10, and 1 beyond.

Settings the rules know but no editor shows (for example a Data Input's
label column, owned by the loader) are listed read-only below the rows. A
Data Input also gets a **Data** row: the file, whether it is loaded, and the
rows × columns (or images and classes) once it is. Its **Dataset classes**
row counts the classes of the label column as training reads them: its
different labels (texts, true / false, or whole numbers: labels 1 to 3 are
3 classes, -1 / +1 are 2). A label with fractions, or with more than 65,536
different values (an id or a measurement), is not classes: the row says
*unknown* and why. An Output node's class count is checked against it: fewer
classes than the label's is marked **Conflicting** (training refuses it);
more trains, and the row notes that an output no row has is never chosen.
The count is read once per loaded table, not on every look.

Plot and Dashboard nodes show the settings saved by their window, in words;
they are changed in the window.

## As compiled

The card shows what the graph compiler built for this node from the latest
background compile of the canvas: the status (*Compiled*, *Compile failed*,
*Compiling...*, *Not compiled yet*), the node's role, its own compiler
issues, and for a model layer the input and output shapes per sample and per
batch, the output memory per batch, the learnable parameters and their
memory. **▸ Details** adds the layer's parameters and the node type's support
(local training, remote training, export). The shapes come from the
compiler's dimension rules, not from the panel.

A Data Split on an image or audio graph shows its parts instead of shapes:
a row per part and a column per class, the images left out, and **Show the
split in Data Studio** (see image_split.md).

A Concatenate fed by an Embedding also gets the *Word + POS fusion* card with
the compiler's verdict and the fix when it will not compile.

## Advanced

Position and connections, then **Raw parameters**: every key the graph file
stores for this node, its value, which setting it maps to, the cleanup
advice, and **Remove** where the rules allow it.
