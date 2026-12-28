kind: added
area: training
page: user-guide/training/audio.md

The **Audio Augmentation** node has an **Applies to** setting. **Train** (the default) changes Train clips only, as before. **Train, Validation and Test** changes the held-out clips too, each by one draw that is the same in every epoch and every run, so epochs and models can be compared. A model that takes noise out of recordings needs it. A graph saved before keeps **Train**.
