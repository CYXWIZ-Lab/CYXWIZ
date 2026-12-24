---
title: Debug a digit classifier with Studio Debugger
description: Check one sample, capture training, follow a digit through seven layers and replay the same value at two epochs.
type: tutorial
area: training
audience: user
status: experimental
since: 1.0.8
owner: training
last_reviewed: 2026-12-21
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

1. Set **Sample** to `0`. Open **Layer capture** and choose
   **Training, every N epochs**. Set the interval to `1`.
2. Select **A batch of 8**. Keep activations, parameters and gradients
   enabled. These settings also enable capture for Local Debug.
3. Choose **Full Workflow** and select **Run**. It compiles the graph,
   runs preflight and Local Debug, and collects runtime evidence.
   Expect **Smoke Run** to be skipped here. That step supports text graphs.
4. Open **Data**. Expect no stored first batch because the graph skipped
   the smoke test. In **Model > Construction**
   and **Shape comparison**, check the model the engine built.
5. In **Training > Local debug**, check **Loss and metrics** for the
   sample's loss, then **Gradient health** for how the backward pass went.
6. On the canvas, open **Debug** on **Train/Val/Test Split**. Find the partition
   containing the selected row. The partition counts cover the prepared
   data before class balancing.

If a step fails, read **Issues** and **Fixes** in the inspector. On the
canvas, right-click the affected node and choose **Explain in Studio Debugger**
to check it with Preflight. After a correction, repeat **Local Debug**
on the same sample.

## 3. Record training and compare epochs

1. On the unchanged graph, start **Train** with **F5**. Wait for completion.
2. In **Overview > Compare**, choose **Open saved runs**. If a run is
   already open, choose **Change run**. Find the training recording by
   project and time, then choose **Compare** on its row. Check the run ID
   and snapshot count in **Inspector**. **Snapshots** lists the recorded epochs.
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

The batch dimensions in this example are `8 × 4 × 16` at attention.
Each digit contributes 64 numbers to the histogram. Compare **Item** 1
across epochs to follow the same digit. Its gradients come from a fixed
evaluation pass. To inspect gradients from the first training batch,
enable [**Record backward history**](studio-debugger-backward.md) before
training. The first digit in that batch can differ from **Item** 1.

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

If the project or graph changed, use the saved **Reference canvas**.
A similarly named node on the current canvas can represent a different
computation.

## Clean up and continue

To check a second recording, [find the first numerical difference between
two training runs](studio-debugger-differences.md). Save **Activations** and
**Gradients** to compare both forward outputs and parameter gradients.
Use the same project, graph, device and seeds for both runs.

To inspect the rows behind a training point, [trace a sample in Replay](studio-debugger-sample-trace.md).
[Inspect training and validation samples](studio-debugger-sample-detail.md) to follow pin gradients, transformations and loss contributions across heads.
Use [Split audit](studio-debugger-sample-trace.md#check-split-evidence) to compare recordings and check which source supplied an item.
To see how two loss heads contribute to one gradient, follow the
[branching classifier tutorial](studio-debugger-backward.md).

Keep the project copy and recording for [Watch tensors and pause training](studio-debugger-watches.md).
To finish here, restore your [layer capture settings](../user-guide/training/layer-capture.md)
and close the copy. Keep its run folder if you want to reopen these snapshots.

For other architectures, see [Inspect the layers](../user-guide/training/inspect-layers.md)
and [See where the model looks](../user-guide/training/where-the-model-looks.md).
