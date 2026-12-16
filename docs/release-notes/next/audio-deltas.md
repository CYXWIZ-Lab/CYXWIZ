kind: added
area: training
page: user-guide/training/audio.md

The **Spectrogram**, **Mel Spectrogram** and **MFCC** nodes have a **Deltas** setting: **Delta** appends each value's change over time (torchaudio's `compute_deltas`, over a **Delta window** of 5 frames by default), **Delta and delta-delta** also appends the change of that, so 13 MFCCs give the classic 39 values a frame. Each clip's deltas use its own frames, so a shorter clip in a padded batch gets the deltas it has alone. **Per clip** Normalize scales the values, the deltas and the delta-deltas each by their own statistics, and an **Audio Augmentation** frequency mask removes the same band from all three. Checkpoints record the setting, so **Run Test** refuses a model tested with other deltas than it trained with. Graphs saved before have no deltas and compute as before.
