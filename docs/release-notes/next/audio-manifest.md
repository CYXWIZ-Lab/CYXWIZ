kind: fixed
area: training
page: user-guide/training/audio.md

**Audio recordings are checked once, when the Data Input is applied.**

- Every recording is decoded once at Apply, and the dialog says how many it loaded and how many it leaves out; **Audit** names them with the reason (cannot be decoded, empty, fewer frames than its header says, values that are not numbers, a type that is not read). They are taken out before the Data Split, so every batch has its full size; they used to be left out batch by batch, so batches were smaller and the parts' shares moved.
- The check is kept in the project's `cache/audio`: applying the same files again decodes none of them.
- Training and Run Test stop when the files are no longer the ones that were applied, and name the change (`'dog/3.wav' was added`). A class folder added after Apply used to reach the batches with a label the model has no output for.
- Silent recordings are used as they are, and counted under **Audit**. They were left out.
- A labels CSV numbers its classes in the order of their names (`2` before `10`), as class folders do, instead of the order its rows name them. A model trained from a labels CSV in another order has its outputs in that order: train it again before testing it on the same data.
