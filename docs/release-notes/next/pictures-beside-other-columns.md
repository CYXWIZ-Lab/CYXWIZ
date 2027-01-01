kind: added
area: training
page: main-window/data-split-and-loader-dialogs.md

**A table can name a picture in each row, and train on it beside its other columns.** Give the column a pin of type **Picture** on the Data Loader and put a Resize, crops, flips or Normalize behind it. The pictures then come in one batch with the texts, numbers or classes of the same rows.

- Any layer reads such a pin: convolutions and pools stand behind it, beside an Embedding behind a Text pin, and the two meet in a Concatenate, a Paired Embeddings or any other merge.
- A model can end on pictures and learn them from a second Picture pin, pixel by pixel.
- A file that many rows name is read once. Compile reads no picture, and says when one is in more than one part of the split.
- Two Picture pins with the same steps get the same random changes for a row, such as a picture and its mask.
- A missing or damaged file leaves its rows out, and the Console says how many.
- **See a batch** shows the pictures with the other columns of their rows.
- A new example, `examples/cyxgraph/pictures_and_texts/`, learns which caption belongs to which picture.
