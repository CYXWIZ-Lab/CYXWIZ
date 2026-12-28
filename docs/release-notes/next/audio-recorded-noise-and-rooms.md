kind: added
area: training
page: user-guide/training/audio.md

The **Audio Augmentation** node can now add your own noise recordings and a room's echo to Train clips. Connect a Data Input with a folder of noises (**Labels from** set to the new **No labels**) straight to the new **Noise** pin, and one with room recordings to the new **Rooms** pin, or let the Engine make the rooms. Each has its own probability; the noise level, the length of a made room's echo and how far the sound stands above it are drawn per clip, so a resumed run draws the same. The recordings are resampled to the run's rate, prepared once and read by training only: Validation, Test and Run Test hear every clip as it is. The group that was called **Noise** is now **Gaussian noise**. A graph saved before trains exactly as it did. The example is `examples/cyxgraph/audio/test_14_noise_and_rooms.cyxgraph`, with made noises and rooms.
