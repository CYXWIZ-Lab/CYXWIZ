---
title: Debug a digit classifier with Studio Debugger
description: Check one sample, capture training, follow a digit through seven layers and replay the same value at two epochs.
type: tutorial
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2027-01-01
related:
  - studio-debugger-differences.md
  - studio-debugger-backward.md
  - studio-debugger-sample-trace.md
  - studio-debugger-watches.md
  - ../user-guide/training/studio-debugger.md
  - ../user-guide/training/layer-capture.md
  - ../user-guide/training/inspect-layers.md
---

Follow one handwritten digit through a classifier. By the end you can
point to the exact value that entered and left an attention layer,
then check how that value changed during training.

Allow about 20 minutes. Use a build with **Runtime > Watches** and the
[Digits sequence example](../../examples/cyxgraph/digits_sequence/README.md).
A CPU is enough. Use epoch 3, the final epoch in this example, wherever
the screenshots show epoch 60. Your values can differ.

![Model view with seven recorded layers, Cyx Attention selected and a histogram of 64 values for one digit](images/studio-debugger-layers-1.0.8.jpg)

## 1. Open the project and check the input

1. Copy the whole `examples/cyxgraph/digits_sequence` folder somewhere
   writable. Keep `seq_digits.csv` beside `DigitsSequence.cyxwiz`.
2. In **File > Open Project**, select the copied `DigitsSequence.cyxwiz`.
   If the canvas is empty, open `digits_sequence.cyxgraph` in **Asset Browser**.
3. On the canvas, choose **Fit**. Follow **Data Input** to
   **Train/Val/Test Split**.
   Each row has 64 pixel intensities and a digit label named `class`.
4. In **View > Panels > Studio Debugger**, pick **Preflight** and select
   **Run**. Check **Overview > Summary** for problems with the data,
   shapes or loss before the model executes.
5. In **Settings**, enable **Show trace timeline**. Drag the pane divider
   to make room. **Reset pane sizes** restores the initial layout.

## 2. Check one digit before training

1. Choose **Full Workflow** and set **Sample** to `0`.
   Open **Layer capture** and choose
   **Training**. Set **Every N epochs** to `1`.
2. Select **Batch of 8**. Keep activations, parameters and gradients
   enabled. These settings also enable capture for Local Debug.
   In **Plan**, select the final **Dense** layer. Star its output and
   find the ten class scores in **Inspector**. Eight samples with ten
   32-bit scores each need 320 bytes for that output. The input,
   parameters and gradients have separate entries. Leave the limit high
   enough for the other layers in this exercise. Review **Storage &
   retention** before starting. [Read the capture plan](../user-guide/training/layer-capture.md#read-the-plan).
3. In **Training subset**, leave **Sample target** at `100` and select **Run**.
   The debugger checks the graph, tries real Train batches on a temporary
   model, checks the selected digit with **Local Debug** and looks for
   runtime events. **Partial coverage** can mean no live training events
   were available. Read the individual steps in **Overview**.
4. In **Training subset**, select a batch to see shapes, loss and gradients
   in **Inspector**. Compare the first and last batches. **Sample target** is
   a sample budget for **Smoke Run**. **Sample** chooses the digit for
   **Local Debug**. In **Model > Construction** and **Shape comparison**,
   check the model the engine built.
5. In **Training > Local debug**, check **Loss and metrics** for the
   sample's loss, then **Gradient health** for how the backward pass went.
6. On the canvas, open **Debug** on **Train/Val/Test Split**. Find the partition
   containing the selected row. The partition counts cover the prepared
   data before class balancing.

If a step fails, read **Issues** and **Fixes** in the inspector. On the
canvas, right-click the affected node and choose **Explain in Studio Debugger**
to check it with Preflight. After a correction, repeat **Local Debug**
on the same sample.

### Try one mode at a time

Hover over each mode or select the information icon beside the chooser
to see what it checks. To repeat the batch test by itself, choose
**Smoke Run**, enter `33` in **Sample target** and select **Run**. With batches
of 32 and enough Train rows, you get 64 rows. Open **Saved runs** and
compare the target and result with your **Full Workflow** run.

Select a step in the strip to read its result in **Inspector**. Select a
node in **Graph outline** to see its findings. Expand **Graph trace** to
see the connections. On a narrow panel, switch between **Workspace**,
**Outline** and **Inspector**.

For example, the spoken-digit graph uses batches of 16. With a target
of 100 and 320 available training clips, the debugger checks seven
batches. Select **Batch 7**. Its input has 16 clips, 32 frames and 40
features per frame. Each clip has ten class scores. Select **Workspace**
to return to the split and batch choices.

![Compact CUDA inspector showing the last of seven spoken-digit batches, tensor shapes, loss, gradients and host timings](images/studio-debugger-batch-1.0.8.jpg)

### Check what a batch really contains

1. Open `examples/cyxgraph/timeseries/airline_passengers_dense.cyxgraph`.
   Choose **Smoke Run**, set **Sample target** to `1` and select **Run**.
2. In **Overview**, select **Batch 1**. With the example's batch size of
   16 you inspect a whole batch. In **Forecast windows**, pick a source
   row. Read the target range and, when recorded, the preceding input
   range. The row number identifies the prepared window. It is different
   from the source positions of the months it covers.
3. Open `examples/cyxgraph/speech/tiny_tts.cyxgraph` and repeat the check.
   In **Paired inputs**, change the row. Compare the text and duration
   lengths with the audio length. Each character has a duration, while
   audio uses frames. Padding can make the tensor wider than the selected
   row.
4. In **Training objectives**, follow each loss number to its graph node.
   Read the prediction and target pins. Multiply each batch loss by its
   weight and add the contributions. Compare your result with **Weighted
   total**. Both heads contribute to the same backward pass. **Local
   Debug** still needs a single objective.
5. Open the run in **Saved runs**. Change batches in **Overview** to inspect
   the retained rows and loss contributions. Older recordings may contain
   only the totals. Run the current graph again to record missing detail.

For a **Sequence Batcher** graph, select a position under **Next token**
or **Token tags**. Read the input and target together. An ignored prompt
can provide context without contributing to the loss. A zero label is
valid unless the label policy explicitly uses zero as its ignore value.
The preview shows up to 32 positions per row. Training uses the full window.
For example, open `examples/cyxgraph/text/causal_lm_decoder_generation_experiment.cyxgraph`.
Use **Smoke Run** to compare the last real position with a padded one.
A target of `-100` here means **Ignored**. Earlier tokens can still use
that last real token as their next target. **Full Workflow** skips
**Local Debug** because it cannot select a row with its sequence mask.

On a narrow dock, selecting a batch or loss opens the Inspector.
Choose **Workspace** to return to the same batch. When the canvas has
changed, a saved objective still shows the recorded pins and values.
The canvas shortcut is available only when the graph matches.

### Check a review with Local Debug

Open **Review Sentiment Classifier** and select **Local Debug**. Set
**Sample** to `7` and select **Run**. Read the input description in the
**Local Debug** card. It should name the prepared row and its split. With
a batch capture, the description lists a range and the first row's split.

The tokenizer converts the sentence to token IDs. **Local Debug** uses the
graph's prepared features and the matching sentiment label. Choose
**Inspect layers** to follow the input through the embedding and classifier.
Under **Full Workflow**, the Smoke step checks Train batches while Local
Debug still starts at the row you chose. A validation or test row can be
inspected without adding it to Train.

![Full Workflow showing four training batches and a separate Local Debug capture starting at Test row 7](images/studio-debugger-sentiment-1.0.8.jpg)

In this example, **Local Debug** shows rows 7–14 of `review_sentences`
and 48 prepared features per row. The first review belongs to Test.
The **Smoke** step checked 128 of the 2,400 Train rows. Both steps passed.
The **Runtime** step has historical events only, which explains the
**Partial coverage** result.

### Reopen an image prediction

For an image graph, choose **Preflight**. In **Data Pipeline Check**, turn
on **Include in run** and select **Run**. Check the image shape in **Data**.
This check prepares one Train batch and stops before the first layer.
The digit example reads a table, so the image option stays hidden.

On a supported image classifier, run **Smoke Run**. Compare the split
bar with **Checked examples**. For example, 48 Train images, 6 validation
images and 6 test images give two Train batches of 32 and 16 when the
target is 100, batch size is 32 and **Drop last** is off. Select **Batch 2**
to check the shorter input shape.

For class-index labels and multiclass predictions, **Training images**
shows the first batch. Select **Misclassified** and click a thumbnail.
Compare **Label** with **Predicted** and check the class probabilities.
The thumbnail shows the source before transforms. The scores come from
the model's transformed input.

Note the run ID and row number. Restart the engine, reopen the same
project and choose that ID in **Saved runs**. Under **Training images**,
select the same row and compare its scores. The debugger reads a saved
preview and the original prediction, so this works even if the source
image has moved. Older recordings without previews keep their batch
measurements. Run **Smoke Run** again to capture a new gallery.

New image recordings can contain recognizable pictures. Treat the local
run folder as dataset material when sharing or backing it up.

![Smoke Run with 48 Train images, two batches and the selected dog's class probabilities in Inspector](images/studio-debugger-run-modes-1.0.8.jpg)

In this run, the image in row 53 is a dog. The temporary model gave
the cat class 57.78%. **Passed** means that the training checks ran
successfully. To judge the trained model, check the validation and test
metrics after training.

![Reopened Smoke results in Full Workflow with the Misclassified filter and the stored probabilities for dog image 40](images/studio-debugger-saved-images-1.0.8.jpg)

This second recording shows **Saved previews before transforms**.
With **Misclassified** selected, row 40 still shows the original dog's
thumbnail and the 65.13% score for cat. Select **Return to Batch 1**
to go back to the measurements for that batch.

Choose **Runtime Trace** to inspect available events without starting
another model step. See [the run modes](../user-guide/training/studio-debugger.md)
for supported sources and limits.

### Follow a missing value through a table

For this optional exercise, use a copy of a numeric classification table.
Give it three numeric inputs and a label. Leave one input blank in row 0.
Connect **Data Input**, **Missing Value**, **Data Split**, **Data Loader**
and **Normalize** in that order, then connect your classifier. Choose a
mean fill for the affected feature and set Normalize to measure each
column on the training rows.

1. Set **Sample** to 0 and run **Local Debug**. Open **Runtime > Data
   preparation**. Check the recording ID and the source row. Row numbers
   start at zero.
2. Choose **Data Split**. Check which partition owns row 0 and how many
   rows went to Train, Validation and Test. The engine assigns membership
   before fitting the mean, even when the fill node appears first on the
   canvas.
3. Choose **Fill missing**, then the affected column. **Before** should
   say **Missing**. Compare **After** with the fill value in **Inspector**.
   Use **Missing values** to visit the other recorded blanks. Select a
   column that had a value and check that it passed through unchanged.
4. Choose **Normalize**. Check the mean, standard deviation, scale and
   offset. Multiply the prepared input by the scale and add the offset
   to reproduce the displayed result. This is a calculation from the
   fitted parameters. Use the tensor capture for the model's actual
   floating-point output.
5. Expand **Materialization details**. A **Cache hit** means the engine
   reused prepared data. Earlier preparation time belongs to the run that
   built the table. Open **Saved runs** and select the original recording
   to inspect its steps.

On a supported numeric table, **Smoke Run** starts the history at the
first row actually drawn for its first batch. **Local Debug** uses the
toolbar sample. In **Full Workflow**, check the row number again after
the Local Debug step. The two selections can differ.

In a synthetic example with 1,500 rows, Train had 1,050 rows and three
blanks in one feature. The other 1,047 Train values averaged 0.01067116.
The mean across all nonempty rows was 0.01050401. Seeing the first
number in the filled cell helped verify that held-out rows did not
influence the fit.

![Row zero shows a missing x2 replaced with 0.010671156 and the Train distribution](images/studio-debugger-preparation-1.0.8.jpg)

In the same example, press the right arrow in **All rows** to reach
row 1. This row belongs to Validation. Select **Normalize** and **x2**.
The Inspector still reports 1,050 Train rows for the fit. Its scale and
offset transform 1.087 into approximately 1.0841544.

![Normalize Inspector for a validation row using statistics fitted on Train](images/studio-debugger-normalize-1.0.8.jpg)

### Check a time-to-event prediction

Open the [synthetic time-to-event example](../../examples/cyxgraph/time_to_event/README.md)
and choose `time_to_event.cyxgraph`. The network predicts one log risk per
row. A higher score means the model expects the event sooner.

1. Set **Sample** to `0` and run **Local Debug**. Check the row number
   and split in **Overview**. Cox Loss compares rows, so the debugger
   places your row first and adds up to 31 others from the same split.
2. Open **Training > Local debug > Gradient health**. Add **Events** and
   **Censored**. The sum should equal **Rows**. A censored row can still
   contribute to a comparison while it remains at risk.
3. Select **Loss and metrics**. For 32 rows, expect scores of shape
   `[32, 1]` and targets of shape `[32, 2]`. The two target fields are
   duration and event. Each row has one score.
4. Return to **Gradient health**. Inspect the last Dense layer. Adding
   the same bias to every score leaves their ranking unchanged, so a
   zero bias gradient can be expected. Check the weight gradient separately.
   A **Penalty-only** update means regularization moved a parameter
   whose data gradient was zero or missing.

![Loss and metrics for a 32-row validation batch with 16 events, 16 censored rows and compatible scores and targets](images/studio-debugger-risk-1.0.8.jpg)

In this recording, **Sample 1** belongs to Validation. All 32 rows
come from that split. Counts depend on the split and selected row.

If you see **Gradient check unavailable**, try another sample. The batch
needs an observed event with another row still at risk at that time.
A single row, an entirely censored batch or an isolated final event
cannot establish whether the model learns. A local loss can differ from
the loss on the whole training split.

Return to the digit graph before continuing.

## 3. Record training and compare epochs

1. On the unchanged graph, start **Train** with **F5**. Wait for completion.
2. In **Overview > Compare**, choose **Open saved runs**. If a run is
   already open, choose **Change run**. Find the training recording by
   project and time. If another window saved the recording, choose
   **Refresh** in **Overview > Runs**. Use **All projects** to include
   older recordings without a project identity. Choose **Compare** on
   the matching row. Check the run ID and snapshot count in **Inspector**.
   **Snapshots** lists the recorded epochs.
3. In **Training > Loss & metrics**, select the last epoch on the curve.
   The point summarizes the epoch. It cannot identify which digit
   contributed most to the loss. You need a snapshot to inspect tensors.
4. In **Model > Layers**, select **Cyx Attention** and **Item** 1.
   Set **Compare with** to the first epoch. Compare **Values**, **Weights**
   and **Gradients** for that layer.
5. Select **Flatten**. It turns four positions of 16 values into 64 values.
   The shape changes without any learned weights. **Dense** then gives
   ten class scores. Check the predicted digit against the label in the
   inspector.

Open **Layer capture > Performance** for the selected recording. Compare
**Recorded tensor payload** with **Plan** and check **Omitted tensors**.
An output and the next layer’s input can share one saved file. Both pins
still count toward the snapshot limit, so **Snapshot files** can be smaller
than the recorded payload. Select each pin to inspect its value.

The two timers show where the snapshot spent time. Measuring the whole
slowdown requires a matching run with capture off.

For a lighter recording, choose **Every N epochs** and set it to **2**.
A three-epoch run then keeps snapshots at epochs 2 and 3. The curve
still contains all three points. To protect an output when the limit
is tight, star it in **Plan** before training. After the first data load,
check **Starred tensors retained** in **Performance** for the saved epoch.
If a whole tensor exceeds the limit, the star cannot make it fit.

The batch dimensions in this example are `8 × 4 × 16` at attention.
Each digit contributes 64 numbers to the histogram. Compare **Item** 1
across epochs to follow the same digit. Its gradients come from a fixed
evaluation pass. To inspect gradients from the first training batch,
enable [**Record backward history**](studio-debugger-backward.md) before
training. The first digit in that batch can differ from **Item** 1.

### Check which epoch was tested

Try the time-to-event graph from section 2. Run **Train**. During a
batch, the loss node says **C-index after pass** because the engine
needs the complete pass to compare outcomes.

After training, run **Runtime Trace** or **Full Workflow** to inspect
the latest trace. Open **Runtime > Execution**. Check the historical
run ID against the training recording in the recording picker. A
debug check and a training recording have separate IDs.

Suppose early stopping ends training at epoch 108 and the highest
validation C-index occurred at epoch 68. Read the results in this order.

| Result | What to check |
| --- | --- |
| **Training** | The last training epoch is 108. During a batch, C-index can remain pending until the epoch ends. |
| **Validation** | Check the epoch printed beside the score. A skipped validation leaves the earlier measurement at its original epoch. |
| **Best saved** | The checkpoint at 68 won on validation C-index, even if loss fell later. A resume file lets training continue and does not choose the winner. |
| **Restored** | Confirm that the engine actually loaded the weights from 68. Saving a checkpoint alone cannot confirm this. |
| **Held-out test** | Check the epoch and sample count. If the engine tested the restored weights, the test result belongs to 68. Test data plays no part in choosing the checkpoint. |

Check the **Validation C-index** card on the Training Dashboard. Its
best epoch should agree with the checkpoint decision in the console.
The dashboard rounds the score for display. Two checkpoints can look
tied even when the stored scores differ.

![Training Dashboard and console both identify epoch 2 as the best checkpoint by validation C-index](images/studio-debugger-checkpoint-selection-1.0.8.jpg)

In **Runtime > Execution**, select a result button to inspect the retained
event. If the detailed event has expired, its saved result can still be
visible. The inspector distinguishes the event's device from the device
reported for the whole run. Use the **Checkpoints** filter to see saves
and restores. Choose **Clear** to include all events again.

In **Replay**, choose **Go to restored** when that epoch is available.
The diamond marks the restored validation point. The solid training
line and dashed validation line can coincide. The gap is validation
minus training. For example, C-index values of 0.73 and 0.70 give a
gap of +0.03. For accuracy, 73% and 70% give +3 percentage points.
Regression runs show MAE and offer **Show RMSE**. Classification and
regression checkpoints follow the lowest validation loss.

Expand **Training log**. Select **All epochs**, then click another
epoch on the curve. Its entry moves into view. Turn on **Original
messages** to compare the summary with the saved epoch line. These
choices carry across runs. Clear **Original messages** if an older
recording has no saved messages.

![Replay at epoch 2 with the restored validation point marked on both curves and epoch 2 highlighted in the training log](images/studio-debugger-run-metrics-1.0.8.jpg)

In this short recording the model restored epoch 2. Its validation
C-index was 0.4099 and its held-out C-index was 0.3988. The two scores
measure different samples. Selecting epoch 1 changes the displayed
snapshot and log entry while the diamond stays at epoch 2.

A measured zero is a result. **No comparable pairs** means C-index
could not be calculated. **Not recorded** means the evidence is missing
or the metric type is unknown. You can still inspect the loss when it
was saved.

### Find a slow training step

Open **Runtime > Timeline > Find stalls**. The **Events** page still
shows the thread timeline. Start with **All samples** and check the
training ID. A sample here is one retained batch request, not a single
image or table row. **Preparation** belongs to the run.

1. Select the link beside **Longest queue wait**. Check **Queue at
   request** and **Share of fetch** in the inspector. In a narrow panel,
   choose **Inspect** and return with **Back to timeline**.
2. Choose the epoch and batch in the sample list. The arrows move between
   retained samples. Use the stage list, **Timed only** or a search such
   as `#42` to narrow the event list. **Clear** restores the full window.
3. Select a bar to inspect the measured interval. A numbered group opens
   a searchable list of nearby events. Choose a specific ID. **Zoom**
   shows that interval across lanes. **This batch** isolates the selected
   request. A host read is a point with approximate
   batch context. A recording without a clock shows event order only.
4. For a loader request, open **Data Loader** to check the worker limits
   and queue. **Open in Events** follows the same request to the thread
   timeline when the session retains it. Under **Browse graph**, follow
   an input or output and choose **Owner** to return. The timing stays
   with the original request. Editing the graph can disable these links.

For example, if a 10 ms fetch waited 8 ms, the consumer spent 80% of
that fetch waiting. Check other batches before changing prefetch depth.
Producer preparation can overlap computation. Adding it to the fetch
would count some work twice. A measured 0 ms wait differs from an
unobserved queue.

**Covered / span** counts overlapping host intervals once. Gaps do not
prove the GPU was idle. GPU dispatch can return before work finishes.
Host read and upload totals cover the whole run, including events that
have expired. A saved recording can have layer snapshots without a
matching retained trace. Select another run or record fresh training
when **No matching events** appears.

### Separate capture cost from launch delays

- **Capture cost** opens a local paired benchmark log. In a developer
  build, save the standard output of `test_regularization_node_training --capture-benchmark-long`
  to a text file. Choose **Open log** or **Use path** to load one complete
  log at a time. Each trial compares
  training with capture off and on, with matching final weights and
  equal step counts. Select a trial to inspect evaluation, file work,
  tensor reads and stored bytes. The median uses each pair's percentage
  change. Run-to-run noise can make an individual change negative.
- **Startup** reads paired timestamps from the current engine log and
  recent rotated logs. **Open log** accepts an archived debug log. Select
  a row for its start and end. A Studio bar to frame gap measures the
  time between two messages. Compare launches of the same graph at the
  same width. Overlapping background tasks can help narrow an investigation,
  but the timestamps alone cannot identify a blocked thread. This view
  examines up to the first 2 MiB and 128 matched intervals per log.
  It stops at the first graph training launch message.

## 4. Follow a value through the recording

1. In **Model > Graph path**, follow the saved connections from **LSTM**
   through **Transformer Encoder** to **Cyx Attention**.
2. Return to **Layers**, choose **Cyx Attention**, and set **Compare with**
   to **None**. Open **Recorded tensor**.
3. Select the output at **Offset** `0`. Read the two grids at the same
   coordinate. In this run, the input was `2.36469626` and the output
   was `-0.0318297595` for the first item.

   ![Recorded tensor for item 1 with the first cell selected in both the input and output grids](images/studio-debugger-tensor-1.0.8.jpg)

4. Select **Return to replay**. Use **Previous node** and **Next node**
   to follow recorded calls. **Step In** reveals the call's saved tensors.
   **Step Out** returns to that call. Internal operations are visible
   only if the recording kept them.
5. Choose **Nodes** and select **Replay**. Pause at **Flatten**. Switch to
   **Epochs** to follow changes over training. **Events** appears when
   the recording includes trace events. Playback speed controls the display.
6. Use **Exit replay** to return to the layers. Open **Node Debug** on
   the selected layer to revisit its recorded call.

Reopen the copied project and select the same recording under **Saved runs**.
In **Model > Layers**, check the inspector. With the matching graph and
the original CSV available, the engine can reload the data and evaluate
the saved model without another Local Debug run. Check whether the
inspector reports a fresh evaluation or a recorded result.
If **Only input memory estimates differ** appears, you can still
follow the [saved result to its inputs](studio-debugger-sample-detail.md#trace-a-result-to-its-inputs).

### Explain one prediction

Stay on the same training recording. Under **Model > Layers**, choose the
first layer, then **Where it looks**. Confirm the epoch and item. The
digit enters as 64 numeric features. Each bar represents one input
coordinate. A model that receives an image tensor shows a patch map.

1. Select the predicted class in the output list. Choose **Occlusion**
   and check how many training rows supplied the replacement mean.
   Select **Compute**. Pick a feature that lowered the probability.
2. In **Inspector**, compare its input value with the training mean.
   Subtract **Original** from **Replaced**. A fall from 50.53% to
   46.59%, for example, is a change of −3.94 percentage points (pp).
   Your digit and scores will differ.
3. Keep that feature selected. Choose **Saliency**, then **Compute**.
   **Gradient size** measures local sensitivity. Switch to
   **Gradient × input** to see the signed product from the same pass.
   The Inspector gives the selected value with more precision.
4. Pick another output and compute again. Check which features now
   matter most. A large gradient and a large response to replacement
   answer different questions and can occur at different positions.

If the recording has no verified training mean, choose **Use saliency**
to work from the captured input. For a longer calculation, choose
**Stop** and wait for the current device pass to finish. **Retry** starts
over on the same selection. A stopped calculation leaves no partial map.

For token IDs, padding rules and the limits of each method, see
[See where the model looks](../user-guide/training/where-the-model-looks.md).

### Check a saved run against the open graph

Open the recording, then choose **Overview > Runs**. Select a node on
the **Reference canvas** to see the recorded input and output pins.

- **Link available** means the project, graph revision and pins match.
  Choose **Focus in Studio** to select that node on the live canvas.
- **Reference only** keeps navigation inside the recording. If you see
  **Connections changed**, choose **Inspect changed input**. Compare the
  source node and pin in the warning with the recorded route below the
  canvas. Choose **Inspect recording** to open that node in replay.

New graph files save the identities of every pin, including unused inputs.
Older files may lack enough information to verify a match after reopening.
If that happens, inspect the recording before editing any wires. Two nodes
with the same name can represent different computations.

### Try one change in Controlled replay

Use the [two-head classifier](studio-debugger-backward.md#1-record-a-training-batch)
for this exercise. The sequence model above has recurrent state that
Controlled replay cannot reproduce.

1. Open the branching classifier and choose **Layer capture > Next run**.
   Keep activations and parameters at training epochs. Choose a small
   fixed sample and check that the snapshot budget covers every layer.
   Train with **F5** and wait for training to finish.
2. In **Studio Debugger**, choose the training recording under **Saved runs**.
   Open **Replay > Controlled replay**, pick a saved epoch and select
   **Verify baseline**. Keep the original project and graph open.
3. Look for **Matched**. The debugger recomputes the calls from the
   recorded inputs and weights. It compares every input and output
   against the saved tensor. The largest allowed absolute error is
   `0.00001`. If verification fails, follow **Inspect mismatch** to
   the first differing value. Its offset and coordinates start at zero.
   Item numbers start at one.
4. Select **Mask a branch** and choose the main Dense input just after
   the shared ReLU. Select **Run experiment**. On the evaluation path,
   choose that Dense call and **Inspect values > Input**. Its trial
   input is zero for every item. Switch to **Output** to see the bias
   that remains. The auxiliary branch still receives the shared signal.
5. In **Predictions**, switch heads and select an item. Compare the
   predicted classes and the probability of the target. A change from
   80% to 60% is a drop of 20 percentage points. **Weighted loss**
   always covers all fixed items, even when you inspect just one.
6. Select **Clear**. Choose **Change a loss weight**, select the
   auxiliary loss and enter zero. Run again. The predicted classes
   stay the same. The new total is the main head's contribution alone.
   Each contribution is the head's mean cross-entropy times its weight.
7. To test a saved ReLU output, choose **Replace an activation** and
   select a second run at the same epoch. The project, graph, call,
   pins, shapes, weights, biases, item order, inputs and labels must
   agree. Both baselines must pass. Identical captures can give an
   unchanged result.

In a narrow dock, switch between **Setup**, **Path** and **Results**.
**Recording details** shows the device, time and tensor sizes. The time
includes reading the snapshot and checking the baseline. Trials use
private copies. They leave the live graph, optimizer and checkpoints
unchanged. The reported loss concerns the fixed items only.

This first version supports one data loader, float32 Dense and ReLU
calls with two-dimensional inputs and outputs, and mean cross-entropy
heads with shared class labels. It requires distinct pins and one
captured call per layer. Class weighting, label smoothing, missing
parameters and truncated snapshots block the calculation.

For a large model, reduce the fixed item count in **Layer capture**
before recording again. Each snapshot can hold up to 64 MiB of tensor
data for this check. The evaluator accepts up to 128 layer calls, 16
loss heads and 4,096 label values. It checks at most 1,048,576 input
and output values in total. A shared output counts again at each
consumer input. Use **Node replay** or **Sample trace** to inspect calls
outside these limits.

### Turn an experiment into a regression test

Use this check when a future engine change could break a relationship you
verified in **Controlled replay**. For example, masking one input after
a split should leave the other branch's output unchanged.

1. Follow the [branch experiment](#try-one-change-in-controlled-replay)
   through **Run experiment**. In **Results**, select **Create regression
   test**. The baseline and the experiment must both succeed. Changing
   the experiment clears the earlier result.
2. Choose the relationship to check. For a branch mask, select an
   unaffected sibling output or check that a masked Dense layer keeps
   its bias. For a loss changed from a positive weight to zero, check
   that its contribution vanishes and all class probabilities stay fixed.
   Activation replacement and nonzero weight changes have no test recipe yet.
3. Choose **Synthetic** for a small reproducible case. The generator
   preserves the selected Dense and ReLU connections and pin identities.
   It uses two generated items, three features and fixed parameters.
   Choose **Local recording** to check the original items and weights.
   Keep the recording, matching project and saved epoch available.
4. Review the diagram, **Graph details and state** and required device.
   Set **Absolute tolerance** between zero and 0.01. This applies to the
   assertion. The baseline still requires agreement within 0.00001.
5. Choose **Run both versions** for synthetic data. **Fault simulation**
   deliberately supplies a wrong result to show where the check fails.
   Select **Current engine** to see the actual calculation. For a local
   test choose **Run test**. A blocked check needs its dependencies.
   A skipped check needs the recorded device.
6. Open **Preview definition**. Check the exact JSON, select **I reviewed
   this definition** and choose **Save test locally**. This replaces the
   previous test in this profile. Both formats retain the graph section,
   rule, device and tolerance. Local tests add a recording fingerprint,
   epoch and loss coefficients. Neither file contains sample values,
   learned weights, run names, credentials or private paths.
7. After restarting, return to **Replay > Controlled replay**, choose
   **Open saved test** and run it again. For a local check open the
   original training run first. The debugger recomputes the result.

The engine also runs the same check without opening a window. From the
engine runtime folder use the command that matches your test.

```powershell
.\cyxwiz-engine.exe --studio-regression last
.\cyxwiz-engine.exe --studio-regression last --negative-control
.\cyxwiz-engine.exe --studio-regression last --run <original-run-id>
```

Use the first command for a generated test and the second to check that
the simulated fault fails. In the third, replace `<original-run-id>` with
the full training run ID for a local recording. You can replace `last`
with the path to a reviewed definition. The default file is
`regression/last.json` under the debug run folder. The command reports
the result as JSON. Exit codes are 0 for passed, 1 for failed, 2 for
blocked and 77 for a skipped device. Treat a missing result as an
infrastructure error.

### Check a derivative on the same recording

1. Keep the [two-head classifier](studio-debugger-backward.md#1-record-a-training-batch)
   open. Pick a training recording from **Saved runs** at the top of
   Studio Debugger. In **Replay > Gradient check**, choose an epoch.
   Wait for the original inputs and outputs to match. If you see a
   mismatch, reopen the original graph and recording before choosing
   **Recheck original**.
2. Under **Check at**, choose the shared ReLU output. Keep **One
   coordinate**, **Step size (h)** at `0.01` and **Relative tolerance**
   at `0.02`. In **Tensor inspector**, select a cell or enter its
   zero-based offset. Compare **Saved value** with **Probe center**,
   the value replay recomputed before changing it. Try a different
   cell if this direction is flat.
3. In **Slope comparison**, compare **Backward** with **Measured slope**.
   The debugger recomputes backward on the fixed evaluation items.
   It also changes the selected element by `+h` and `-h` on private
   copies. Dividing the difference between those losses by `2h` gives
   the measured slope. Expand **Calculation details** to see the losses.
4. In **Gradient contributions**, follow each **Input** link, then
   choose **Return to shared output**. The main contribution plus the
   weighted auxiliary contribution should equal the shared gradient.
   Each input alone excludes the other branch. In a narrow panel, use
   **Setup**, **Result**, **Path** and **Tensor** to switch views.
5. Under **Check at**, try a Dense weight or bias. Select **Unit vector**
   to test a repeatable combination of coordinates. Changing the inspected
   cell now leaves the direction fixed. Agreement applies to this direction
   and these items only. When the inspector already appears beside
   the results, select a cell there directly.

This check supports a fixed batch through Dense and ReLU with a shared
target for mean cross-entropy, or a single Cox loss. It needs a complete
layer recording with one call per layer. A missing call, edited graph
or unavailable random state can block the check. The debugger keeps
the original recording and training weights intact.

If the slopes differ, choose nearby step sizes. Tiny steps can disappear
in Float32. A step across a ReLU boundary can sample two different
slopes. Check for a persistent difference away from both cases.
**Source and precision** shows the device, time and size of the check.

For a [time-to-event prediction](#check-a-time-to-event-prediction),
record a batch with **Record backward history** enabled so the debugger
can verify split membership. Choose the final Dense output. Under
**Risk sets**, select an item to inspect its time, event and derivative.
The Cox check keeps every fixed row from one split, includes tied times
and averages over observed events. It needs at least one event with
another row at risk. The result describes the fixed batch only.

### Check one saved output on another device

1. In **Overview > Compare**, open the training recording and select
   **Device & export**. Keep the matching project and graph open.
2. Choose a saved epoch. On the digit graph, choose the final **Dense**
   call under **Saved evaluation**. This checks the classifier from its
   saved input. Attention and Flatten are outside that comparison.
3. Set **A Reference** to the device that ran the evaluation. Set
   **B Target** to another available device and verify the device index.
   Choose **Compare**. The reader first checks that A recovers the
   saved output within `1e-5`. Adjusting the display tolerances cannot
   bypass this check.
4. Choose **Exact** to see even small rounding differences. **Defaults**
   restores the absolute allowance of `1e-6` and relative allowance of
   `1e-5`. A value passes when its absolute difference is at most
   `absolute + relative × |A|`.
5. Choose **First difference** to visit the earliest mismatch in recorded
   call order. If every value passes, choose **Largest difference**.
   Select a cell to inspect both values at the same zero-based row and
   channel. **Evidence & repeat checks** shows the actual routes and
   timings. A route that fails or varies between repeats stops the check.

On a graph made of Dense and ReLU calls, select **All Dense and ReLU
calls**. Choose **ONNX mapped** as B when available. **Compare** builds
a new ONNX graph in memory and evaluates it on the CPU using the saved
weights. A separate process checks that graph. It cannot certify a file
previously saved by the Export dialog.

Open **Call mapping** to check the node, output pin, shape and ONNX
operation. **Inspect output** returns to the selected element.
**Replay this call** uses the original input for that operation. If
the mismatch disappears, inspect its predecessor. Use **Follow** to
track a coordinate through a directly connected ReLU.

**ONNX fused** combines eligible Dense and ReLU pairs. **ONNX outputs
only** exposes terminal outputs. **First visible difference** can only
identify a measured boundary. Matching outputs leave hidden operations
unverified. Choose **Use mapped export** and compare again to expose
individual calls.

Choose a complete Float32 recording with at most 128 calls and 64 MiB.
Repeated invocations, ambiguous pins and missing parameters prevent a
comparison. No training settings, model weights or saved files change.

**Evidence & repeat checks** reports the saved payload, result values
and temporary shared memory separately. The reader time includes
loading the saved evaluation and starting the ONNX helper. The three
trial times exclude setup. They give a useful check for repeatability,
but they do not measure training throughput. The helper accepts up to
256 MiB of shared data and stops after 60 seconds.

### Compare paired inputs

Use **Studio Debugger > Replay > Paired inputs** to ask whether changing
one part of a saved input affects a value that should stay the same.
A is the original evaluation. B uses the same weights on a private copy.
Neither pass trains the model or edits your recording.

1. Use the [two-head classifier](studio-debugger-backward.md#1-record-a-training-batch).
   Save activations and parameters for every layer at a training epoch.
   Include at least two items with different classes. Open the saved
   training run after training finishes.
2. Choose **Row alignment**, set **Rotate left by** to `1` and select
   **Compare inputs**. In a batch of eight, A row 0 now appears at B row 7.
   The labels move with the inputs. The grid compares corresponding items
   at each Dense and ReLU output, including both branches. It then checks
   each head's cross-entropy per item, before weighting or averaging.
3. Select **Leave labels in place** and compare again. This negative
   control deliberately breaks the pairing on the copy. Model outputs
   should still agree. A loss can change where the target changed.
   Identical labels or tied logits can leave a loss unchanged.
   Select **Use aligned labels** to restore the original test.
4. Choose **Inspect first** to jump to the earliest difference by call,
   row and channel. Select any cell or enter a zero-based **Element**
   offset to inspect A, B, the absolute difference and its allowance.
   A dash means the value was excluded. In a narrow dock use **Setup**,
   **Result**, **Path** and **Tensor** to move between views.
5. Try zero for both tolerances to see even small rounding differences.
   **Reset tolerances** restores an allowance of
   `0.00001 + 0.0001 × |A|`. Equality at the limit passes. Changing
   tolerances rescans the existing values and keeps your selection.

For a sequence, select the recorded call and a zero-based batch row.
The check covers the chosen module's output for that item. It cannot
locate the first internal operation within a compressed node.

| Check | Change in B | Values expected to agree |
| --- | --- | --- |
| **Future token** | Add 2 to feature 0 of one real key in causal self-attention or a decoder. Position 0 selects the last real key automatically. | All earlier queries. The changed position and later queries are excluded. |
| **Padding mask** | Change feature 0 at a padded key of self-attention. Position 0 selects the first pad automatically. | All real queries on the chosen row. **Inspect attention mask** shows declared key access. |
| **LSTM reset** | Run a reversed, sign-flipped or shifted (+0.75) window between two evaluations of the same input. Try the LSTM in the [digits example](../../examples/cyxgraph/digits_sequence/README.md). | The final output or the real sequence steps, depending on the module setting. |

For example, take a four-token sentence padded to 24 positions, with
16 output channels. In **Padding mask**, enter `0` for **Key position**
and choose **Compare inputs**. The debugger changes key 4, the first
pad. It checks 64 values across queries 0–3 and excludes 320 values
across queries 4–23. Select a dash to see why that value was excluded.
Selecting key 3 instead should give **No comparison** because it is a
real token.

If the Training Dashboard says the LSTM used ArrayFire for per-row
lengths, check the device in **Run details**. ArrayFire can run on CUDA.
The specialized NVIDIA recurrent provider handles whole sequences only.
See [expected compute paths](../concepts/expected-compute-path.md#what-each-policy-does-about-it)
for how this affects **Strict + path**.

Keep the original graph open. Before checking B, the debugger must reproduce
the saved baseline within `0.00001`, regardless of your display tolerances.
**Evidence** reports the device, time, saved bytes, numeric values retained
and device reads. **No comparison** means the check could not establish
its prerequisites. Restore missing calls or repeat the recording with
complete tensors. Padding requires recorded effective lengths from a
padded batch. A zero value alone cannot establish padding. Bidirectional
attention has no future-key restriction. Explicit recurrent state,
unreproducible dropout and a shared Cox risk set need different checks.
Agreement describes this input pair only.

## Clean up and continue

To check a second recording, [find the first numerical difference between
two training runs](studio-debugger-differences.md). Save **Activations** and
**Gradients** to compare both forward outputs and parameter gradients.
Use the same project, graph, device and seeds for both runs.

To inspect the rows behind a training point, [trace a sample in Replay](studio-debugger-sample-trace.md).
Open [Visuals](studio-debugger-sample-trace.md#explore-a-recording-visually) to compare fixed predictions, check which gradients were retained and follow the recorded backward path.
For a graph with several losses, [compare prediction heads](studio-debugger-sample-trace.md#compare-prediction-heads) on the same item and trace the selected output.
Use [Trace this result](studio-debugger-sample-detail.md#trace-a-result-to-its-inputs) to follow one saved value through a branch or inspect the class score behind a prediction.

Use [Explain one optimizer update](studio-debugger-sample-detail.md#explain-one-optimizer-update) to see how the recorded gradients, penalties and optimizer state changed a weight.
[Inspect training and validation samples](studio-debugger-sample-detail.md) to follow pin gradients, transformations and loss contributions across heads.
Use [Split audit](studio-debugger-sample-trace.md#check-split-evidence) to compare recordings and check which source supplied an item.
[Investigate a split](studio-debugger-sample-trace.md#investigate-a-split) to look for shared targets, check group separation and follow a feature back to its preprocessing history.
To see how two loss heads contribute to one gradient, follow the
[branching classifier tutorial](studio-debugger-backward.md).

Use the same project in [Watch tensors and pause training](studio-debugger-watches.md)
to stop on a specific input or output, follow its gradient and find the
matching event in Console.
To investigate a change across multiple batches, [check for sustained changes](studio-debugger-watches.md#6-check-for-sustained-changes).
Compare activation shifts, small incoming gradients and persistently
inactive ReLU units, then reopen the first warning in the saved run.
To finish here, restore your [layer capture settings](../user-guide/training/layer-capture.md)
and close the copy. Keep its run folder if you want to reopen these snapshots.

For other architectures, see [Inspect the layers](../user-guide/training/inspect-layers.md)
and [See where the model looks](../user-guide/training/where-the-model-looks.md).
