kind: added
area: graph-editor
page: main-window/data-split-and-loader-dialogs.md

**The Data Loader gives a pin for each column you choose, and shows the batches it makes.**

- **Pins** in Properties and in the dialog lists each pin with its type of data (numbers, category, text, number list, picture, sound) and what it is wired to. Add, remove, rename and order them: each wire stays on its pin, and Undo brings a removed one back. **Match to the data again** says what it would change before it does it.
- **The pins are what trains.** Each wired pin is a part of the batch with its own type and lengths: several inputs, several answers with a loss for each, texts and number lists beside columns of numbers. Compile says on the node what a pin cannot do. The PyTorch script takes the same parts.
- **The answer stays out of the model.** Compile refuses a column that one pin gives the model and another gives the loss, and names both pins; a column of pictures may be both. Run Test refuses a graph whose losses learn other pins than the model learned, and a table whose number columns differ where one pin reads them all.
- **See a batch** shows the rows a run would read, from the same code and in the same order: texts as texts, pictures as pictures, sounds to play with their waves. It measures how much of a batch is filler.
- New settings: **Stop after** a number of steps or minutes, **Rows to use**, **Batches an epoch**, **Batch size to validate**, **Count by** rows or length, **Similar lengths together**, **Rows per class**, **Views of a row** and a **Weight column**. A setting that does nothing for your data is dimmed, with the reason.
- The dialog has two more tabs and keeps every setting it had. It now writes only what you changed, and nothing before **Apply**; it used to write a value for every setting, also into graphs that had none.

Graphs saved before have the pins they had, and train as before.
