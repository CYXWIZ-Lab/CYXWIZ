# Classify handwritten digits with four learned tokens

Given one 8 × 8 grayscale image, which digit does it show? The answer is one
of ten labels, 0 through 9. A prediction of 8 for a 9 counts as a mistake
just as a prediction of 2 does. The model learns a score for each class.

## Run the example

1. Copy this folder to a writable location so Studio can save checkpoints.
2. In CyxWiz Engine, choose **File > Open Project** and select
   [DigitsSequence.cyxwiz](DigitsSequence.cyxwiz).
3. If the canvas is empty, open [digits_sequence.cyxgraph](cyxgraph/digits_sequence.cyxgraph)
   from the project's **Asset Browser**. Choose **Fit** to see the full path.
4. Check **Data Input**. The included [seq_digits.csv](seq_digits.csv) has
   320 examples, 64 pixel columns and one label column named `class`.
   Keep the CSV beside the project file.
5. Optional: in **Studio Debugger > Layer capture**, choose **Training, every N epochs**,
   set N to 1 and select **A batch of 8**. Keep activations, parameters and gradients.
6. Select **Train**. The graph runs three epochs with batches of 16. Read the
   held-out result in **Training Dashboard** after the last epoch.

The CSV contains the first 320 data rows of the repository's
[Digits dataset](../../datasets/digits_8x8.csv), in the original order.
The split uses seed 42 and assigns 256 rows to training, 32 to validation
and 32 to testing. The model seed is 671. Each test image changes accuracy
by 3.125 percentage points. Use this small run to inspect the model and
debug training. For a model comparison, use more data and a common split.

## Follow one image through the graph

| Stage | Shape per image | What happens |
| --- | --- | --- |
| Normalize | 64 | Divide pixel intensities by 16 to map 0–16 to 0–1. |
| Project tokens → Tokens | 4 × 16 | A Dense layer learns 64 features from the whole image. Reshape groups them into four positions. |
| LSTM | 4 × 16 | Read positions in order, carry a memory state forward and return a vector at every position. |
| Transformer Encoder | 4 × 16 | Two attention heads mix information across the four positions. A feed-forward layer expands each vector to 32 values and projects it back to 16. Residual connections and normalization preserve and refine the representation. |
| Cyx Attention | 4 × 16 | Two heads of eight features reweight the sequence. Rotary position encoding supplies position information and query/key normalization controls scale. |
| Flatten → Dense | 10 | Join the four vectors into 64 features and compute one score per digit. The largest score gives the predicted class. |

The loader sends the correct label directly to **CrossEntropy** on a
separate wire. The loss compares all ten raw scores with that label.
**Adam** uses the gradients to adjust the weights at a learning rate of 0.002.

The four positions are learned groups of features. A single position can
contain information from any pixel. This arrangement lets you compare a
recurrent layer and two forms of attention on the same tensor shape.
For a baseline that directly uses neighboring pixels, try a small CNN.

## Why Cyx Attention shows 1/4

The count describes the four input sockets. Only **Query** needs a wire for
self-attention. The node learns three projections of the encoder output.
Queries describe what each position seeks, keys determine how strongly it
matches each position, and values carry the information to combine.
Both heads run. Studio rejects external **Key**, **Value** and **Mask**
connections on this node. Use **Cross Attention** for separate sequences.

The **Causal** setting lets positions 1, 2, 3 and 4 attend to the first
1, 2, 3 and 4 positions respectively. The preceding encoder already used
the entire sequence. This classifier therefore has access to the whole
image. **Cyx Attention** is a configured **Multi-Head Attention** node.
The separate **Cyx Transformer Decoder** node has a **Repeat** setting.

## Inspect a training run

In **Studio Debugger**, use **Choose recording** to select the training run.
Under **Training > Loss & metrics**, pick an epoch on the curve. In **Model > Layers**, compare the output of **LSTM** with the input
of **Transformer Encoder**, then compare the encoder's output with the input
of **Cyx Attention**. Each connected pair should agree within the same
snapshot. With eight captured examples, the shape is `[8, 4, 16]`.
Choose another recorded epoch to see how the features change. **Training >
Gradients** shows the parameter gradients from that snapshot's evaluation
pass. These can differ from the gradients of the last training batch.

The **Debug** button on a node shows findings from a separate **Local Debug**
run. Press **F6**, then open **Debug** on **Data Split**. Check that the
trace shows 256 training rows, 32 validation rows and 32 test rows. Change
**Sample** and press **F6** again to check which part contains that row.
Use the saved training run to inspect the seven model layers.
