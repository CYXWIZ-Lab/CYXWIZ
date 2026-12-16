kind: changed
area: training
page: user-guide/training/audio.md

**Audio clips: choose which part the model reads; nothing scales the features but Normalize.**

- **Clip length** on the Data Input: **Head** (the start, as before), **Centre**, **Random (Train)** (a window drawn each epoch from the run's seed, the epoch and the clip's row; a resumed run draws the same; Validation and Test take the middle) or **Whole clip** (every recording whole, a batch padded to its longest clip with each clip's length carried). The dialog says how many clips are longer than the length and how many frames the feature node gives. **Preferences > Training > Audio clips** sets what a new Data Input starts with.
- With **Whole clip**, LSTM, GRU, RNN, attention and Transformer Encoder layers leave the padding out; Conv1D and global pooling are allowed with a warning (they read it as silence); Flatten, Reshape and Conv2D are refused at Compile.
- Each clip's features are its own: a 1 s clip gives the same frames in a 1 s or a 5 s window, the frames after a shorter clip's end are 0, and the dB floor is below the clip's own loudest frame.
- **No hidden scaling.** The loader used to bring every clip to mean 0 and standard deviation 1 (its padding included) whether the graph asked or not. Add a **Normalize** after the feature node: **Per bin, fitted on Train** (one mean and std per band, measured on the Train clips' own frames when training starts, kept with the model and its checkpoints for Run Test, a warm start and a resume) or **Per clip** (each clip by its own frames, the old behaviour without the padding). The committed audio examples have a per-clip Normalize.
- Models trained with the hidden scaling are refused by name: train again.
- Properties shows **What it does** for Spectrogram, Mel Spectrogram, MFCC and Normalize, and Normalize's statistics as a list with the state of the per-bin statistics.
- Cancel after a successful Apply on a Data Input keeps what Apply loaded (it used to show "Not loaded" with the data loaded). Properties shows the right title after opening a graph whose node ids are the same as the last one's. The first batch's debug lines are no longer written at Info level.
