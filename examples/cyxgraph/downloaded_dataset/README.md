# Train on a file downloaded from Hugging Face

**Project:** `DownloadedDataset.cyxwiz`. **Graph:** `cyxgraph/iris_from_hugging_face.cyxgraph`.
**Guide:** [Download a dataset from Kaggle or Hugging Face](../../../docs/user-guide/data-studio/download-a-dataset.md).

This project ships without its data. The graph's Data Input names a file that
was downloaded from Hugging Face: the dataset `scikit-learn/iris` (150 flowers
of three species, four measurements each; licence CC0-1.0 as its page states),
one fixed revision, and the file `Iris.csv`. The graph carries those three
facts and the file's place in the project, never the file, a web address or a
token. It is what a colleague receives when you send them a graph that reads
a downloaded dataset.

```
Iris.csv (label Species) -> Data Split -> Data Loader -> Dense 16 -> ReLU -> Dense 3
                                               | labels                        |
                                               +------> Cross-entropy <--------+ -> Adam
```

## Run the example

1. Copy this folder to a writable place: the download goes into it.
2. In CyxWiz Engine choose **File > Open Project** and select
   `DownloadedDataset.cyxwiz`. The graph opens on the canvas.
3. Double-click **Data Input** and choose **Open Dialog...**. The **From** line
   reads "Hugging Face: scikit-learn/iris, revision 0bda0ce", and below it:
   "It is not on this computer. Download again gets it from Hugging Face."
4. Press **Download again**. The dataset is public, so no token is needed.
   `Iris.csv` (5 KB) arrives in
   `datasets/huggingface/scikit-learn--iris/0bda0ce801be/`, beside a
   `source.json` that records the dataset, the revision, the licence and the
   file's size and SHA-256.
5. The label column is `Species` and the `Id` column is left out, as saved
   in the graph. Press **Apply**: 150 rows, 5 columns, 3 classes.
6. Press **Train**. The graph splits the rows 70 / 15 / 15 by species and
   trains for 60 epochs with batches of 16.

The Engine never downloads by itself: until step 4 the Data Input shows that
the file is missing, and nothing leaves or reaches the computer.

## Try the other parts of the dialog

- Choose **Hugging Face** in the source switch, type `scikit-learn/iris` and
  press **Show files** to see the list with sizes and what the Data Input
  reads each file as. Nothing is downloaded before you press **Download**.
- Press **Download again** a second time: the file is here and unchanged, so
  nothing is downloaded.
- Delete `Iris.csv` in the project's folder and press **Download again**: the
  same revision's file comes back.
