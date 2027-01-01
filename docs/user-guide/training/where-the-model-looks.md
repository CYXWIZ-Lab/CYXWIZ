---
title: See where the model looks
description: Use the Studio Debugger's Where it looks, Top images and Embedding views to see what a trained model relies on and what each layer responds to.
type: how-to
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2027-01-01
related:
  - inspect-layers.md
  - layer-capture.md
  - studio-debugger.md
---

Three views of **Model > Layers** in the Studio Debugger run the captured
model again on your data: **Where it looks** (which parts of the input the
model relies on), **Top images** (the items that excite a channel most) and
**Embedding** (where the items land in a layer's features). Results are not
saved.

## Before you start

- A run with a layer capture that kept **Parameters**. See
  [Capture what every layer holds](layer-capture.md).
- For a trained model, a capture from a training run (**Layer capture:
  Training, every N epochs**). A Local Debug run's model has its starting
  weights, so its views show what an untrained model does.
- The graph of the run open on the canvas and compiling cleanly. These
  views rebuild the model from the capture's weights and the canvas's
  graph. With no graph open, or while it compiles or has errors, the view
  says which and continues by itself once the graph compiles. A saved run
  of a graph you changed since says so; run Local Debug again.

## Find where the model looks

Keep **Activations** as well as **Parameters** in Layer capture. Open
the recorded project and its matching graph. The debugger checks the
recorded first layer against the compiled graph. If the input identity
or required padding rule is missing, follow the message in the view
before interpreting any scores.

1. In **Model > Layers**, select the layer that receives the input.
   Choose **Where it looks**, then check the snapshot and item.
2. Choose the predicted class, true class or another available output
   from the list. Choose **Occlusion** or **Saliency** and select
   **Compute**. The model runs in evaluation mode.
3. Hover an image map or choose a feature or token row. On a narrow
   dock, open **Inspector** to read the selected position and result.
4. Choose **Compute again** to repeat the calculation. While a job runs,
   **Stop** discards the result after the current device pass.
   **Retry** repeats the same selection after a stop or failure.
   Small inputs can finish before the button appears.

### Read a replacement score

**Occlusion** replaces one part at a time. Blue means the chosen
score fell and red means it rose. **Inspector** shows the original
score, the replacement score and their difference. Probabilities
use percentage points (pp) for the change. Other outputs keep their
model units. The engine evaluates up to 64 replacements per batch.

| Recorded input | What changes |
| --- | --- |
| Image | A 12 × 12 patch moves in steps of 4 pixels. The fill is the image mean for each channel. |
| IDs entering an Embedding | The matching tokenizer supplies the pad ID. Each real token is replaced in turn at the original sequence length. Padding is excluded from scores and scaling. |
| Numeric vector, including vectorized text | Each feature is replaced by its mean from the recorded training partition when available. |

For supported Arrow and Parquet tables, the recording keeps the
mean of up to 512 training rows in model input units. The reference
has a limit of 8,192 features and 1,048,576 sampled values. Validation
and test rows stay out of the mean, even when supplied separately.
Opening a saved snapshot uses this reference. Browsing another dataset
does not recompute it.

Older recordings, unsupported sources and missing or incompatible
references can prevent feature occlusion. Choose **Use saliency** to
inspect the captured input, or capture a new run with a supported
training partition. The explanation itself is temporary.

### Read a gradient

**Saliency** takes one forward and one backward pass. The text above
**Compute** identifies the differentiated output. For softmax this is
the chosen logit. For a single sigmoid, the opposite class uses the
negative logit.

- **Gradient size** measures sensitivity to a small change at the
  captured input. Images show the largest magnitude across channels.
  Tokens show the length of the gradient at the embedding output.
- **Gradient × input** gives a signed value. Image channels are summed.
  For a token the value is the dot product with its embedding vector.
  A feature uses its input value times its derivative.

A gradient is local to one input. Occlusion measures a finite replacement.
Neither method establishes what caused an outcome in the real world.

## Find the items a channel responds to

**Top images** (named **Top samples** when the model's input is not
pictures) is offered on every layer with channels or units.

1. Pick the layer and open **Top images**.
2. Pick **Channels**:
   - **The Dense head's strongest votes**, when the model's last layer is a
     Dense reading these channels (after a Global Avg Pool): for each class,
     the two channels with the largest weight towards it;
   - **The clicked channel**: the one last clicked in Feature maps or
     Units;
   - **The 16 strongest for this sample** (conv layers).
3. On a conv layer, pick **Ranked by**: a channel's **Maximum** over the map
   (it fires somewhere) or its **Mean** (it fires all over).
4. Select **Compute**. It takes 320 items spread over the data (every k-th,
   as validation prepares them, so a folder sorted by class gives both
   classes) and runs them through the run's model in batches on the device.
   A card shows the steps: **Load the data** (a reopened project's Data
   Inputs load first), **Prepare 320 images**, and **Run this snapshot's
   model** with a bar and the count. **Stop** ends it.

The result is one card per channel: how it was picked, a summary (*4 ×
class 0, 5 × class 1 · 15.9 to 11.7*) and the 9 strongest items, each with
its rank, label and value. Click a picture to see it large in the Inspector
with its file, label, rank and value, and **Make it the picked sample** (run
Local Debug to see it).

## See how a layer separates the classes

**Embedding** is offered on a flat output with more than one feature, such
as a Flatten, a Dense or a pooled vector.

1. Pick the layer and open **Embedding**.
2. Pick the **Method**: **PCA** (in a moment; it keeps the large distances,
   and the caption says how much of the variance the two components hold),
   **t-SNE** or **UMAP** (a few seconds; they keep neighbours together, and
   the gaps between their clusters mean little).
3. Pick **Colour by**: **True class** or **Predicted class**. With the
   predicted class, the items the model gets wrong are ringed in amber.
4. Select **Compute**. It takes 320 items spread over the data, runs them
   through the snapshot's model and projects the layer's output to 2-D; the
   steps show in a card as for Top images.

The white ring is the picked sample. Hover a point for its item, label and
prediction; click it to see it in the Inspector, with **Make it the picked
sample**. Separate clouds per class mean the layer already tells the classes
apart; mixed ones mean the layers after it still have work to do.

## Keep your choices

Each view has a **Save as my default** link beside its controls (Method and
Show; Channels and Ranked by; Method and Colour by). **Preferences > Studio
Debugger > Layer views** lists them all. A layer that does not offer the
saved Top images channels starts on the first choice it has.

## Related

- [Inspect the layers](inspect-layers.md)
- [Capture what every layer holds](layer-capture.md)
- [Check a graph with Local Debug](studio-debugger.md)
- [Training](index.md)
