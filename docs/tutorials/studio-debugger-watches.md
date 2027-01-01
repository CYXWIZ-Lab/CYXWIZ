---
title: Watch tensors and pause training in Studio Debugger
description: Scan saved outputs, pause a live forward or backward pass, inspect loader timing and check whether you can verify an optimizer update.
type: tutorial
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2027-01-01
related:
  - studio-debugger.md
  - ../user-guide/training/layer-capture.md
  - ../user-guide/training/studio-debugger.md
---

Use the recording from [Debug a digit classifier](studio-debugger.md)
to answer two questions. Did any saved output contain an invalid number?
What gradient reaches the attention layer during training?

Allow about 15 minutes for a scan and two short local training runs.
Keep the project, graph and dataset unchanged. The screenshots here use
a three-epoch copy of the Digits example with capture every epoch.
Your values and the location of the maximum can differ.

## 1. Scan the saved outputs

1. In **Saved runs**, select the Digits training recording.
2. In **Runtime > Watches**, choose its last snapshot. This recording
   contains forward outputs.
3. Choose **Pin all**. Check that each row says **NaN or infinity**.
   Select **Scan enabled**.
   NaN means a calculation produced an undefined numerical result.
4. Read **Last scan** in the inspector. Here all seven observed outputs
   passed. That result covers only the enabled outputs at this snapshot.
   A missing value or an incomplete scan leaves a gap in the evidence.

   ![Native Watches with seven enabled outputs and the result No match in 7 observed outputs](images/studio-debugger-watches-1.0.8.jpg)

5. On **Cyx Attention**, select **Maximum exceeds**. Enter a limit
   smaller than the maximum in **Model > Layers**.
6. Set **LSTM** to **Call completes**. Scan again. On a finite run,
   LSTM matches first in capture order. Clear its checkbox to mute
   that watch. Scan again to find the attention maximum. The debugger
   selects the first location of the largest signed value. Use
   **Go to match** to return after exploring other cells.
7. In **Compare with**, choose the first epoch. Read **Comparison** and
   **Change** at the same offset. Both values can exceed the limit.
   The earlier observation need not be healthy.
8. Select **Inspect tensor**. Check the item and coordinate. With shape
   `8 × 4 × 16`, flat offset `337` in our batch is `[5, 1, 1]`, the sixth
   item at offset `17` within that item. Indices start at zero. The value
   rose from 1.7962 at epoch one to 3.6250 at epoch three. Both exceed
   the example limit of 1.

Each watch has its own condition. The first observed breach tells you
where to investigate. The cause may lie upstream. **Reset rules** restores
the nonfinite check and enables all pinned outputs.

### When a call is missing

Switch snapshots while the outputs are pinned. If a watched call is
absent, its row shows **Call or output unavailable**. With seven enabled
watches and one missing call, a scan can report six observed outputs and
one unavailable. The scan says nothing about the missing value. Return
to a snapshot containing the call to inspect it.

## 2. Pause after a forward call

1. Return to the canvas and compile with **F7**. Open **Runtime > Breakpoints**
   in Studio Debugger.
2. In **Add a pin watch...**, select the **Cyx Attention** output with
   **Backward arrival**. Under **Configured watch**, choose **Gradient
   arrives**. Leave **Call** at `0` to consider every invocation.
3. Add the **LSTM** output with **Forward output**. Choose **Call completes**
   and start **Train**. LSTM runs first, even though you added it second.
4. Select **Step next**. In this graph the next observable call is the
   encoder. Check its input against the preceding LSTM output.
5. Choose **Previous recorded** to review the earlier call, then
   **Return to stop**. The training worker stays paused at the encoder.
6. Select **Continue** to release the pause and let training finish.

## 3. Catch an incoming gradient

1. In **Breakpoints**, change the LSTM output to **NaN or infinity**.
   Keep **Gradient arrives** on Cyx Attention. Editing a rule clears
   the previous stop.
2. Start **Train** again. With finite LSTM outputs, the debugger pauses
   before attention runs its backward calculation. Read the incoming
   gradient `dL/dY`. It measures how the loss changes with the layer's
   output. Here the first value is approximately −0.01122. A negative
   gradient by itself does not indicate a failure.

   ![A live pause before Cyx Attention backward with an incoming gradient grid and two independent rules](images/studio-debugger-breakpoints-1.0.8.jpg)

3. Choose **Step next**. Look for **Backward return** on the layer's input.
   The value is now `dL/dX`, the derivative handed back to the previous
   layer before any other branch adds its contribution. The shape can
   change. A layer with frozen weights can still return this derivative.
4. Choose **Go to match**. Verify that the original output pin, call and
   coordinate are still selected. **Return to stop** shows the latest
   observation. **Continue** releases all live watches for this run.

### Keep the batches around a match

Use **Rolling capture** to see whether a peak was isolated or grew over
several training batches. Try the Digits graph with one enabled watch.

1. In **Runtime > Breakpoints**, select an **OUT** pin with **Backward
   arrival**. Choose **Gradient arrives** and set **Call** to `1`.
2. Open **Rolling capture** and choose **Set up**. Check the pin and
   direction. Keep six **Earlier batches**, two **Later batches** and
   an 8 KiB limit. Choose **Hit page (up to 64 values)**.
3. Read the estimate. Select **Arm for Train** and start **Train** in
   Studio. This arms one run. The first enabled watch that matches
   pauses training, so mute competing watches for this exercise.
4. Look at the first match. An arrival establishes that the gradient
   reached the pin. It does not imply a numerical failure. A hit on
   the first batch has no earlier history.
5. If you want training to advance, choose **Continue + record 2**.
   Training resumes and can update the weights. The hit stays fixed.
   Recording ends after two more batches, or earlier if training ends.
6. Select a later point on the chart. In a narrow dock, choose **Inspect**
   to see the batch, call, pass order and number of prior updates.
   Choose **Chart**, then **Go to hit** to return to the original offset.
7. Open **Cost**. Compare the packed size with the allowance. Host reads
   count extra transfers by the recorder. Collection time excludes the
   pause. Neither figure measures the change in training speed.
8. After training, choose the training recording in the run selector.
   Return to **Runtime > Breakpoints > Rolling capture** to read it.

For a second run, use **Maximum exceeds** with a limit near the observed
peaks. The comparison is strict. The current reading occupies its own
slot even when **Earlier batches** is zero. A missing call leaves a gap.
With **Call** set to zero, the first observation represents a batch until
a call matches. Follow-up tracks that invocation. A peak can move to a
different offset and a sample slot can hold a different example.

Only the hit can retain individual values. **Full tensor if it fits** falls
back to the page containing the hit. The recorder reserves the hit, then
later summaries, then recent history. The allowance includes a 256-byte
header, 96 bytes per batch and four bytes per retained value. The actual
batch shape determines what fits. Live previews and temporary device
memory have separate costs.

**Cancel capture** discards temporary history while leaving the watch
enabled. **End capture** keeps the available evidence without changing
the worker's pause state. Ordinary **Continue** releases the watch
without requesting later batches. A nonfinite tensor blocks follow-up.
If **Cost** shows **No space**, the hit left no room for a later summary.
Choose a smaller hit page or a larger limit for the next run.
Use **Breakpoints** to step, continue or stop training.

No match means no saved interval. Earlier recordings without rolling
capture cannot supply one. Sparse CSR and preference-pair training lack
this live observer.

### Stop on one input

In **Add a pin watch...**, choose an **IN** pin with **Backward return**.
Set **Gradient returns**. For example, on a graph with **Cross Attention**
you can watch **Key** and **Value** independently even when one upstream
tensor feeds both. Read the input slot and upstream **OUT** pin. Watch
that upstream pin with **Backward arrival** to inspect the sum. For a
saved run, [check both contributions](studio-debugger-backward.md).

A graph operation can have a pin without a module number. A sequential
boundary uses the compiled module and an unambiguous canvas connection.
**Module only** means there is no verified pin. A call counts one visit to
this target in a pass. It does not count internal recurrent steps. To stop
only on the second invocation, set **Call** to `2` and start a new run.

### Read pin coverage

| Status | What it tells you |
| --- | --- |
| First hit, Stepped | A rule paused training, or you advanced to a later observation. A step does not test the rule again. |
| No match | The tensor was observed and the condition did not trigger. A measured zero is a value. |
| Zero fill | An unused Split output received a structural zero when the gradients were joined. |
| Skipped | The executor confirmed no loss gradient reached this node. |
| Unwired, No derivative | An optional input has no connection, or an input such as a token index has no derivative. |
| Waiting, No observation | The callback may still arrive, or the selected call was never seen before the pass ended or the watches were released. |
| No binding, Unsupported, Payload unavailable | The target could not bind, the execution path bypasses observation, or the tensor could not be inspected. Sparse CSR batches and preference pairs bypass live watches. Their gradient coverage is unknown. |

**Event** counts observed tensors in pass order. **Observation** indexes
the retained stops. The debugger keeps the first match and up to 31 later
stops. While paused at the current stop, use the page controls to inspect
the tensor. Earlier stops keep a preview and the matching page.

Watching a tensor adds work on each observed batch. Start with one pin
and a specific call. For a timing comparison, repeat the same training
run with watches disarmed. Exclude time spent paused at a stop.

### Try a numerical stop

For an optional third run, mute the LSTM rule. Keep the gradient watch.
Add **Cyx Attention** with **Forward output** and choose **Maximum exceeds** with a
limit of `1`. Start **Train**. In this example the output reached 2.51029
at `[3, 1, 3]` before the gradient arrived. **First observed breach**
points to that cell at offset 211. The first batch has no previous value.
The low limit is for practice. A value above 1 can be normal for this layer.

![CUDA training paused after forward with the maximum highlighted on page four of the Cyx Attention output](images/studio-debugger-first-breach-1.0.8.jpg)

Use **Step next** to reach Flatten. Choose **Go to match** to review
the original output, then **Return to stop** and **Continue**. Continue
releases the watches for the rest of this run.

### After a graph edit

Editing the graph disarms its rules. Recompile, review the targets in
**Breakpoints** and select **Rebind reviewed pins**. Confirm each node,
direction, pin and call. Muted watches stay muted. If a pin or node type
changed or the project is different, use **Reset rules** and choose new
targets. Previous hits stay with the run that produced them.

### Find the stop in the Console

Open **Console**, add a **Commands** session and run these commands
one at a time.

```text
show logs grep "Studio Debugger"
show training current
show training last
show logs where category=training and level>=warn
```

Match the run, node, directed pin, epoch, batch and call to the stop.
Use **Open in Logs** to inspect nearby messages. Breakpoint stops use
Info. For more detail, enable **Preferences > General > Logs > Record
Debug messages** before reproducing the issue, then check **Debug** in
[Console logs](../main-window/console.md). The setting applies across
projects. Restore the previous setting when you finish. Commands search
recorded events. They cannot recover an uncaptured gradient.

### Pause between batches

To inspect a batch boundary instead, choose **Pause between batches**
while training runs. Wait for confirmation. When available, **Capture now**
evaluates the scheduled sample with the current weights. It skips backward
and the weight update. Select **Resume** to continue.

A normal pause uses the information colour. A numerical breach uses the
error colour. Check the direction, call, batch and coordinate. The previous
value is from the same slot in the preceding batch, which may contain a
different digit. The debugger retains up to 512 previous values for each
of 64 watched call identities. Missing history appears as unavailable.
Saved parameter gradients in **Training > Gradients** describe weights.

## 4. Investigate a slow batch or warning

1. Select **Runtime Trace** and **Run** to read the latest training trace.
   Check the run identity in **Runtime > Execution**.
2. In **Data Loader**, select a batch request. Compare **Requested**,
   **Allowed** and **Helpers launched**. A request can reuse resident
   data without launching helpers.
3. Compare the ready count with **Consumer wait**. An empty queue and
   a long wait suggest the trainer waited for data. Producer preparation
   can overlap that wait. Older recordings can lack these measurements.
4. Choose **Open in Timeline**. Use **Previous**, **Next** and **Latest**
   to inspect surrounding events. Check **Data preparation** for memory
   budgets, **Backend** for placement, **Tensors** for consumers,
   **Memory** for allocations and **Crash** for recovery evidence.
5. In **Diagnostics**, search for a node or message. Filter by severity
   or event status. Select a row to read **Diagnostic details**.
   Choose **Clear** if filters hide the selection. **Focus node** requires
   a matching project and graph.

## 5. Check what an optimizer checkpoint can prove

1. Reopen the training recording. In **Training > Gradients**, expand
   **Optimizer checkpoint**. If there is no retained checkpoint, stop
   here. A loss curve alone cannot reconstruct optimizer state.
2. Select a saved step and parameter. Use **Full precision** to read
   small changes. **Inspect recorded node** takes you to the owner.
3. Select **Check replay**. Verification needs an earlier exact resume
   point. After restarting, use **Load local data** if offered, then
   **Check local inputs** and **Rebuild recipe** when available.
4. If checks pass, select **Verify replay**. This computes on a private
   copy. Use **Inspect difference** if a mismatch appears. If inputs,
   seeds, partition, device or graph cannot be verified, keep the saved
   state for inspection.

### Cancel a check and try again

1. In **Replay**, choose an epoch with a retained **Resume** point.
   Under **Optimizer state**, start verification as in steps 3 and 4.
   While Studio Debugger checks a private copy, the Training Dashboard
   keeps the result of your last run. The **Train** menu explains why
   training controls are unavailable.
2. Select **Cancel verification**. Wait for **Verification cancelled**.
   Your saved checkpoints stay unchanged. Select **Check replay** to try
   again, or **Check local inputs** if you reopened the project.
3. During another check, select a different epoch on the loss curve.
   Studio Debugger cancels the old check and loads the selected epoch.
   Compare the step numbers before reading the parameter change.
4. Select a recorded layer in **Forward pass**. Choose its output or
   weight gradient. In a narrow dock, look under the tensor picker for
   the full shape and data type when they need a second line.

## 6. Check for sustained changes

Use **Runtime > Watches > Health over time** when a single tensor cannot
tell you whether a change persists. Allow one more short training run.
A warning marks a window worth investigating. Training keeps running.

1. Open a graph that compiles. The [branching classifier](studio-debugger-backward.md)
   gives you a shared representation and two heads. Use a local training
   run with several full batches and known row IDs.
2. Open **Next run**. Under **Activation shift**, choose a classifier
   output and select **Enable this check**. Choose the same output for
   **Vanishing gradients**. For **Inactive ReLU units**, choose a ReLU
   that returns a matrix of rows by units. Skip this check if your
   model has no such layer.
3. Expand **Rule settings**. Verify the node, output pin and **Call**.
   Call 1 means the first invocation in each batch. Leave **Window**
   at 3 and **Min. rows** at 16 for this exercise. If you edit the
   graph, review the bindings and use **Reset for this graph** when
   prompted. Enable the checks again on the new outputs.
4. Start **Train**. In **Live run**, inspect the run ID, then select
   a check. Use **First warning** when available, or click a point.
   The shaded range ends at the selected observation. Use **Previous**
   and **Next** to check when the change began. **Latest** follows the
   newest measurement. **Play history** steps through recorded points.
5. In the inspector, compare recorded observations with the total.
   A cross marks a gap. A short final batch can change the tensor
   shape and end a window, even if the previous window gave a warning.
   Select the gap to compare expected and observed shapes.
6. Change a limit in the review panel and check the same point again.
   In a narrow pane, use **Rules** and **Chart** to move between the
   settings and the plot. Review changes affect only this view. Return
   to **Next run** to change what the next training run will collect.

| Check | Default live rule | What to inspect |
| --- | --- | --- |
| Activation shift | The largest change exceeds 0.8 reference standard deviations for three consecutive observations. | Compare the mean, population standard deviation, 10th percentile, median and 90th percentile with a fixed reference. Check the batch composition and loss before diagnosing instability. |
| Vanishing gradients | The unscaled L2 norm of the incoming output gradient stays below 0.001 for three observations. | Check the raw norm, loss scale, upstream path and loss weights. This is the derivative with respect to the chosen output. Parameter gradients are separate. |
| Inactive ReLU units | At least 20% of the same units have no positive response across all rows in the window. | Compare the single observation with the persistent units in the grid. Test a wider range of samples before concluding a unit is dead. |

For activation shift the first observation is the default reference.
The debugger divides each absolute difference by the reference standard
deviation and uses the largest ratio. Select a comparable **Reference**
with nonzero spread. The window starts after that reference.

For example, a three-epoch run of the branching classifier produced
33 batches. Each epoch ended with a batch of 16 rows after ten
batches of 32. The inspector showed 30 of 33 observations recorded
for each check. **First warning** opened epoch 2, batch 8. The
activation shift measured 1.5148 standard deviations and the three
batches covered 96 distinct rows. The incoming gradient norm at
that point was 0.10301, well above the default lower limit. A shift
in activations can occur while gradients remain within the limit.

The minimum row count applies across the window. Repeated row IDs count
once. Three batches containing the same eight rows still cover eight
rows. A missing call, a changed shape or a nonfinite tensor breaks
the window. Unknown loss scaling prevents a gradient verdict.

### Reopen a health recording

Open the training recording in **Saved runs**, return to **Health over
time** and choose **Saved run**. Check the run ID before comparing
results. When a saved training record is available, the debugger
keeps the selected summaries with that run. It does not need to
train again to show them.

For older recordings, select a captured output and choose **Read history**
if available. Evaluation snapshots cover the same sample range at each
epoch. The review counts that range once and uses a two-observation
window. The default minimum is eight rows for shift and 16 for ReLU.
The shift limit starts at 0.3 standard deviations. A partial backward
preview cannot give a full norm. Even a complete older gradient needs
verified loss scaling before it can trigger a warning.

### Check the cost and coverage

Open **Recording details** to see the history estimate, summary time
and bytes read back for the selected live check. Device waits can
contribute to that time. The history estimate excludes temporary
device buffers, the row counter and copies used to draw the view.
Open **Coverage and cost** before training to see how each check
reads its output.

- **GPU and smaller CPU outputs** use ArrayFire reductions. The
  debugger reads the resulting summaries. Activation shift sorts
  the values on the selected device.
- **CPU outputs with 65,536 or more values** use a temporary local
  copy for each check. Activation shift selects the exact values
  needed for the three percentiles and interpolates between adjacent
  ranks. Mean, deviation and gradient norm use double precision
  accumulation, which can change the last few digits.

**Readback** adds up all reads for the selected check. For example,
32 rows by 4,096 units use 512 KiB per local copy. After 30 matching
batches, the check reports 15 MiB. The worker releases each copy
before the next check. One copy is at most 4 MiB, plus about 40 KiB
of lookup tables for percentiles. Saved health history contains
summaries only.

To measure the cost on your model, warm up the same device, time
several batches with checks off and repeat with just the checks you
need. Keep the batch size and training settings fixed. On an Intel
Core i7-8750H, all three checks together added about 1.1 ms per batch
at 32 rows by 128 units and 13.2 ms at 256 rows by 4,096 units.
These are median forward and backward timing differences across
three runs. They exclude optimizer work and data loading. Results
depend on hardware, output shape and the distribution of values.

- Live capture retains the first 256 training batches. Each check
  follows one output and one call. Windows can cover up to 64 observations.
- A batch needs at most 512 identified rows. The check accepts up to
  1,048,576 float32 values per tensor and up to 4,096 ReLU units.
  Padded or sequence batches without verified masks, named fields,
  sparse inputs and preference pairs are excluded.
- Older evaluation history is limited to 32 observations, with a
  32 MiB limit per snapshot and a 128 MiB total reading budget.
  Missing epochs break the window.
- Health checks are off by default. Use **Tensor watches** to return
  to individual tensor checks and **Breakpoints** to pause training.

## Clean up

In **Health over time > Next run**, clear each enabled check.
Choose **Reset rules** in **Runtime > Breakpoints** to clear live watches.
In **Watches**, use each row's cross to remove recorded pins. Select **Layer capture > Use my defaults** if available.
Keep the project copy for later replay. See [Debugger options](../user-guide/training/studio-debugger.md#debugger-options)
for trace retention and pane settings.
