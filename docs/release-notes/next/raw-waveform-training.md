kind: added
area: training
page: user-guide/training/audio.md

An audio graph can train on the raw waveform: with no Spectrogram, Mel Spectrogram or MFCC node, each clip reaches the model as its samples, one value a step, and a strided **Conv1D** opens the model as a learned filter bank. **Whole clip** carries each clip's length in samples, **Normalize** Per clip scales each clip by its own samples, and an **Audio Augmentation**'s gain and noise run on it. A **Dense** or **Batch Norm** first is refused with `CW-C-0205` (its quick fix still adds a feature node), as are **Normalize** Per bin and the augmentation's masks, each saying what to do. New example: `examples/cyxgraph/audio/test_11_raw_waveform_m5.cyxgraph`, an M5-style network on whole spoken digits (its README says how it differs from M5).
