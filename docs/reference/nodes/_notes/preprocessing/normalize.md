## Per-channel statistics

Normalize comes last, after the image steps, and runs on each batch on the
GPU: every value becomes `(x - mean) / std`. **Statistics** picks the
numbers:

| Statistics | Numbers | For |
| --- | --- | --- |
| From the training rows (new nodes, except on audio) | Measured at the start of every run on the training part of the split only; **Per**: *One value*, *Each channel* or *Each column* | Tables and images (not audio: it would count each clip's padding); *Each channel* for images, *Each column* for tables (new nodes on a table start there) |
| Same for every channel | `mean`, `std` | Tables, audio, text features, and images when one pair is enough |
| Per channel | `channel_mean`, `channel_std`: one typed row per channel (R, G, B, or grey) | Images, with each channel's own statistics |
| ImageNet | 0.485, 0.456, 0.406 and 0.229, 0.224, 0.225 (torchvision), read-only | Models pretrained on ImageNet; pick Per channel to change a value, and the numbers carry over |

- The rows follow the images' channels where Normalize sits: after
  Grayscale or Image Edges there is one (grey); after a step that adds
  channels there is one row per channel, with the channel's name.
- Data Studio's **Explore > Profile > Channel statistics > Use in
  Normalize** fills Per channel from the training images of this graph's
  split ([Profile](../../../user-guide/data-studio/profile.md)).
- The compiler refuses Per channel, ImageNet and *Each channel* on data
  that is not images, *Each column* on data that is not a table (images,
  audio, text, time series), a count of rows that does not match the channels,
  ImageNet on images that are not RGB, and a std that is not above 0
  (the typed **Std** of Same for every channel, or a channel's). ImageNet
  adds an Info note: for training from scratch, the data's own statistics
  centre it better.
- A std of 0 cannot be measured either: when every training value is the
  same the run stops before the first epoch and says so. A std that still
  reaches the data (a model saved before these checks) divides by 1: the
  mean is still subtracted, so a constant feature becomes 0, as
  scikit-learn's StandardScaler treats it. Training, Run Test, Feature
  Importance and the decision boundary all follow this one rule.
- The Compile popup's setup list and the **As compiled** card show the
  values used.

## From the training rows

With **From the training rows**, nothing is typed: each run measures the
mean and std before training starts, on the training part of the Data
Split only, so the validation and test rows never shape them.

- Images are measured from the prepared images (after the Resize and the
  steps done once), as Data Studio's Channel statistics measure them:
  *One value* over every channel, or *Each channel*. Tables are measured
  over the feature values of the training rows: *One value* pools them,
  *Each column* gives every feature column its own mean and std (as
  scikit-learn's `StandardScaler`), so columns in different units each get
  a spread of 1. A column that holds one value in the training rows is
  divided by 1 and becomes 0. With *One value* on a table whose column
  stds differ more than 100 times, a note names the narrowest and widest
  columns: in the run log, in Properties and, for a loaded table (in memory or on disk), in
  Compile (a sample of at most 1,000,000 values, or Data Studio's Profile
  of that table when it has one that settles it). A table whose feature
  columns share one range (at least 16, every one whole numbers 0 to 255,
  or every one within 0..1, such as an image kept as a table) is the
  exception: a new Normalize on it stays at *One value*, *One value* gets
  no spread note there, and *Each column* gets a note that *One value*
  fits it. The feature columns are the number columns less the Label
  column (with Label *(none)* every number column counts), the Event
  column when a time-to-event loss is on the graph, and the columns whose
  role is id, group, weight or ignore; so one other column (an id or index
  without a role) makes the table mixed: give it a role to leave it out.
  The Engine can look only at a loaded table (in memory; on disk, once the
  canvas's background compile has read up to 16 slices of rows spread over
  the whole file, with each column's range from the file's statistics, or
  Data Studio's Profile has profiled it: a new Normalize never reads a file
  itself), or at the table the steps before the Data Split
  made in their last run while no step or Data Input changed since, and
  whose chosen Label column is in it; otherwise
  a new Normalize on a table starts at *Each column*.
- Validation and test use the same values, and the trained model keeps
  them with its other settings (its checkpoints and its `.cyxmodel`).
  **Run Test**, a supplied test file and a loaded checkpoint use the
  model's values and never measure the test rows. A model trained with
  typed values cannot be tested on a graph that measures: train it again.
- Properties shows the values the last run used, per channel, with what
  they were measured on (*from 20,000 training images of 25,000 · run of
  2026-12-10 14:02*), or *Not measured yet* before the first run.
- Sparse features and sequence batches of tokens cannot be measured: Compile refuses the graph on this node and
  says to choose Same for every channel and type the mean and std. Data
  whose batches cannot be read back row by row stops the run before the
  first epoch with the same words; it never trains on 0 and 1.
- Training again measures again: a change to the split or to the steps
  before Normalize changes the values at the next run. Typed values stay
  as they are until you type or measure new ones.
- New Normalize nodes start with From the training rows; on a graph that
  trains on a table, with **Per: Each column** (a Text Tokenizer on the
  table keeps *One value*). On a graph that
  reads audio they start with **Per bin, fitted on Train** instead: added
  after a node, the data that feeds it decides (audio, or a feature node,
  upstream: Per bin; a table or images: From the training rows); added from
  the Nodes panel or a menu, the Data Input the run trains on decides. A
  pasted or duplicated node keeps its copied choice. A graph saved before
  keeps its typed mean and std (a saved Normalize without the choice reads
  as Same for every channel).
