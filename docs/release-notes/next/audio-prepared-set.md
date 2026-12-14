kind: changed
area: training
page: user-guide/training/audio.md

**Audio is decoded once: the prepared audio set.**

- When training starts, every recording is decoded once and its features are computed on the run's device, with progress in the Console ("Preparing audio: 2400 of 11704 recordings"). **Stop** ends the preparation, in a training run and in **Run Test** (which prepares the set when no run made it on this device). The result is kept in the project's `cache/audio`. Recordings used to be decoded again, on the CPU, for every batch of every epoch.
- The next run, **Run Test**, **Local Debug**, a warm start, a resumed run and the **Per bin** statistics read the same set and decode nothing, while the recordings, the clip settings, the feature node and the device are the same.
- With **Random (Train)** or an **Audio Augmentation**, the set holds every recording whole at the sample rate, and each batch computes the features of its windows. A Random window of a recording at another sample rate is now cut from the whole recording after resampling, so its first and last few samples can differ from before; an augmentation now changes the clip after resampling, not before.
- On a GPU the set stays in the device's memory when it fits; otherwise, and on the CPU, each batch is read from the file. A damaged or cut file is refused and prepared again.
- **num_workers** on the Data Loader no longer changes audio runs: the preparation decodes on every CPU core.
- **Preferences > Storage** lists **Prepared audio (this project)** with its size and **Clear...**; the set a run is reading stays.
- The Data Input dialog says the recordings are "prepared once with its features into cache/audio when training starts".
