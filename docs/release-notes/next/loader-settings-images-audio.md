kind: changed
area: training
page: main-window/data-split-and-loader-dialogs.md

**The Data Loader's settings now work for images and audio.** Prefetch, Worker threads and class balancing used to do nothing there, and nothing said so.

- **Balance training classes** draws images and audio clips by class, by the same rules as a table. With pins of your own it takes the label's pin, or the first **Category** pin. Validation and Test keep their real mix.
- **Prefetch** makes the next batches ahead on a thread of their own, as for a table. In a test with clips changed for each batch, the wait for a batch fell from 68 to 17 ms.
- **Worker threads** is how many threads decode the files when a set is prepared; 0 still takes every CPU core.
- **Similar lengths together** and **Count by**: **Length** (in seconds) apply to recordings read whole, so less of a batch is filler. A new Data Loader has the first one on.
- **Rows to use**, **Batches an epoch**, **Rows per class**, **Views of a row** and **Batch size to validate** apply to images and audio. The views of a row each get random changes of their own.
- A setting the data cannot follow stops the run with the reason: a **Weight column** on images, **Rows per class** on data without classes. **Count by**: **Length** changes nothing where every row has one size, as images do and sounds cut to one length.
- The Compile report's memory estimate and **Find the largest that fits** count the batches **Prefetch** makes ahead, which wait in the device's memory.
- With **Count by**: **Length** the epochs can differ in their number of batches. The optimizer's learning rate schedule is laid by the first one; a run that takes more steps goes on at its last rate.

A graph with images or audio and **Balance training classes** on now trains on other batches than before. With the settings off, every batch is the one it was, bit for bit.
