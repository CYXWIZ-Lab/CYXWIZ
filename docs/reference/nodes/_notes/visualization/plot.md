## A classifier's decision boundary

Linked to a classic classifier's **Model** output (SVM, KNN, Logistic
Regression, Naive Bayes), the Plot node opens on **Decision boundary** (under
**Model results**). A Decision Tree, Random Forest or Gradient Boosting with
the objective Classes opens on its tree: pick **Decision boundary** in the
type list. The boundary is the fitted model run on a grid over two of its features, the others held at
their training median or a training row's values, with the test rows of a
**Classic Model Predictor** linked from the same Model output on top and the
wrong ones ringed. With three or more features **View > PCA map** places the
rows by their two widest directions instead (a map of the rows, not a
boundary). The grid size, shading and rows on top default to **Preferences >
Studio > Plot node decision boundary**. See
[Draw a classifier's decision boundary](../../../user-guide/evaluation/decision-boundary.md).

## Images

On an image graph the Plot node shows pictures instead of a table:

- **On the image-folder Data Input: Gallery.** The images a page at a
  time with their class, a class filter with counts, in file order or
  random (seeded: the same images each time), the page size and the
  picture size. Hover a picture for its file and size; click it for the
  full-size viewer.
- **On an image step (Resize, Center Crop, Image Edges, Horizontal Flip,
  the other image steps): Before and after.** A few samples (8 by
  default), each as the picture entering the step beside what it makes,
  through the graph's own steps up to that node, with the code Data
  Studio's Prepare runs. An output that is neither grey nor RGB shows each
  channel as its own picture; a per-batch step shows four draws, named
  *Draw 1* to *Draw 4*. A strip
  names the steps up to the node; the per-batch steps after it are dimmed.
  **Other samples** reads the next ones; click a pair for full size.
- **No Resize in the graph:** each image at its own size, its longest side
  at most 256 px; the header says so.
- **File list (table)** shows the images' list (path, class, size) as a
  table with every table plot type; **Before and after** or **Gallery**
  in the type list goes back. While pictures show, the table types are
  listed but off.

A graph edit reads the pictures again by itself while the window is open
(a read still running is stopped and started again); a closed window reads
when it opens. The header's time is that of the pictures shown. A step that
fails on one image shows its error on that image; the others still show.
Nodes that run only inside training (the layers) still cannot be plotted.
The defaults (images shown, picture size, page size, picture size in the
gallery, file order or random) are in **Preferences > Studio > Plot node
pictures**; each node's window keeps its own in `plot_spec`.
