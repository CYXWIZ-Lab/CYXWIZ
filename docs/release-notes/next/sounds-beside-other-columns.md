kind: added
area: training
page: main-window/data-split-and-loader-dialogs.md

**A table can name a sound file in each row, and train on it beside its other columns.** Give the column a pin of type **Sound** on the Data Loader, and put a Mel Spectrogram or another feature node and Normalize behind it. The sounds then come in one batch with the texts, numbers, categories, number lists and pictures of the same rows, each sound with its own length.

- Two Sound pins of one graph each have their own feature node.
- A file that many rows name is prepared once, and its features are kept in the project.
- Apply on the Data Input reads the files. A graph that is trained before that reads them when the run starts.
- A number list can count something in the sound of its row, such as how long each character of a text lasts: in the frames of the feature node, frames of another size, seconds or milliseconds.
- A Pitch node gives `pitch` and `voiced` for such a pin.
- The names may leave out the extension (`LJ001-0001` for `LJ001-0001.wav`).
- A missing or damaged file leaves its rows out, and the Console says how many.
