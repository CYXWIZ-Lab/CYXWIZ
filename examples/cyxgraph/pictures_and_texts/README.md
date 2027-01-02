# Which picture a caption describes

**Graph:** `pictures_and_texts.cyxgraph`. **Guides:**
[Pictures beside other columns](../../../docs/main-window/data-split-and-loader-dialogs.md#pictures-beside-other-columns),
[Read the recall of matching pairs](../../../docs/user-guide/training/recall-of-matching-pairs.md).

One table names a picture file and a caption in each row, and one Data Loader gives
both. Two small encoders learn which caption belongs to which picture. The test:
given a caption, find its picture among rows the model never saw, and given a
picture, find its caption. Nothing tells the model what a circle or a color is. It
only learns from whole pairs.

```
Data Input (captions.csv) -> Data Split -> Data Loader
  text ----+--> Embedding -> Conv1D (5 characters) -> Global Max Pool -> Dense 32 ---- A --+
           |                                                                               +--> Paired Embeddings --+
  picture -|--> Resize 32 -> Random Crop 28 -> Normalize                                   |                        |
           |      -> Conv2D 16 -> pool -> Conv2D 32 -> pool -> Flatten -> Dense 32 --- B --+                        |
           |                                                                                                        |
           +-- Same item --------------------------------------------------------------------> Matching Pairs Loss <-+
                                                                                                        -> AdamW
```

The picture's pin goes to two places. The model reads its pixels. **Same item** of
the loss only asks which picture a row has: two captions of one picture in a batch
are then not each other's wrong answer.

## The data

`examples/datasets/tiny_shapes`: 200 pictures of 32 x 32, each of one shape on a dark
ground, and a table with two captions for each.

| file | caption | shape |
| --- | --- | --- |
| `pictures/000.png` | a small purple cross on the left | cross |
| `pictures/000.png` | left: little cross in purple | cross |
| `pictures/001.png` | a small blue cross on the right | cross |

- The names are relative to the table's file.
- A picture's shape (4), color (6), size (2) and place (5) are never all four the same
  as another's, so a caption describes one picture.
- A program draws the pictures and writes the captions
  (`examples/datasets/make_tiny_shapes.py`), so there is no licence to follow but the
  repository's.
- The **shape** column is for trying a class beside the two; the graph does not read it.

The two rows of a picture stand together, and the Data Split does not shuffle. It
therefore cuts between pictures: 160 for Train, 20 for Validation and 20 for Test.
With **Shuffle** on, most pictures would be in two parts, and Compile says so.

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. Select **Train** (F5). It runs 20 epochs of 10 batches: 27 seconds
   on a laptop's CPU.
3. Watch **Validation mean recall** in the Training Dashboard.
4. Select **Run Test** for the recalls over the 40 rows kept for it.

**See a batch** on the Data Loader shows the pictures with their captions, as a run
reads them.

## What to expect

Three runs from three seeds, on the 40 Test rows (20 pictures with two captions each):

| Over the 40 Test rows | Mean recall | Caption to picture @1 / @5 / @10 | Picture to caption @1 / @5 / @10 | Best epoch |
| --- | --- | --- | --- | --- |
| Luck | 24.3 % | 5.0 / 23.7 / 44.2 % | 5.0 / 23.7 / 44.2 % | |
| Seed 7 (the graph's own) | 97.1 % | 92.5 / 100.0 / 100.0 % | 90.0 / 100.0 / 100.0 % | 19 |
| Seed 1 | 98.3 % | 95.0 / 100.0 / 100.0 % | 95.0 / 100.0 / 100.0 % | 15 |
| Seed 2 | 98.3 % | 95.0 / 100.0 / 100.0 % | 95.0 / 100.0 / 100.0 % | 16 |

**@1** is how often the first answer is right, **@5** how often a right one is among
the first five. Another machine gives slightly other figures.

Do not read much into a few points: 20 pictures are few.

## Limits

- The captions follow two patterns with 24 words. The numbers say that the graph
  works, not how well such a model does on photos and free text.
- The text is read letter by letter, 5 at a time, and the pool forgets their order.
  That is enough for these captions. Longer text needs a recurrent or attention
  layer.

## Try

- Set **Shuffle** of the Data Split on, and read what Compile says.
- Put a **Horizontal Flip** behind the Random Crop. "On the left" is then wrong for
  half the pictures, and the recall falls: not every random change fits every task.
- Take the wire off **Same item**. Two captions of one picture now count as wrong for
  each other when they share a batch.
- Use your own table: a CSV with a column of picture files and a column of texts.
  Choose it on the Data Input, and **Match to the data again** on the Data Loader.
