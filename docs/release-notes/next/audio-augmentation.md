kind: added
area: training
page: user-guide/training/audio.md

**Audio Augmentation trains: gain, noise at an SNR, and SpecAugment masks, on the training device.**

- The **Audio Augmentation** node, until now a blocked template, changes each Train clip of a training pass: a gain drawn in dB, Gaussian noise at a signal-to-noise ratio drawn in dB (over the clip's own samples; a silent clip gets none), and frequency and time masks (bands and runs of frames set to 0, time masks inside the clip's own frames). Each step has its own probability; the results are torchaudio's `gain`, `add_noise` and `mask_along_axis`.
- Draws come from the run's seed, the epoch and the clip, so a resumed run draws the same. Validation, Test, Run Test, Local Debug's sample and the per-bin Normalize statistics read every clip unchanged.
- Gain and noise run on each batch's waveforms before the feature node (the prepared audio set keeps the recordings whole); masks run on the features after Normalize, and masks alone keep the prepared features. Everything runs on the training device (CUDA, OpenCL or the ArrayFire CPU); the Console says where once per run.
- Properties shows **What it does** for the node. A graph with two Audio Augmentation nodes is refused at Compile. Compile warns when the masks are on for dB, log or MFCC features and no per-clip or per-bin Normalize follows the feature node: there a mask's 0 is a loud value, not silence.
- The node's earlier settings (noise level, time stretch, pitch shift) are gone: they never trained, and the time stretch and pitch shift gave wrong results. A graph file that holds them is refused when it opens, naming the node; delete it and add a new one. The audio example `test_05_audio_augmentation` is rebuilt on the new node and compiles.
