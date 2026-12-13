kind: changed
area: training
page: user-guide/training/audio.md

**The audio feature nodes have torchaudio's settings, and a model remembers them.**

- **Spectrogram**, **Mel Spectrogram** and **MFCC** set the window (its length and shape), centred frames and padding, power or magnitude, the mel scale and norm, F min and F max, and the scale: dB with a Top dB limit, the natural logarithm, or linear. Each gives torchaudio's values. The defaults are torchaudio's (N FFT 400, half-window hops, 128 mels, 40 coefficients), in dB.
- **log_scale is gone.** The nodes used to give the natural logarithm of the magnitude whatever you expected; a saved graph now gives dB of the power. For the old values set **Power** to Magnitude and **Scale** (**Mel input** on an MFCC) to Natural log. Train audio models again.
- Two feature nodes in one graph are refused at Compile. The second used to replace the first without a word.
- Compile warns when mel bands hold no frequency (too many mels for N FFT).
- A run's checkpoints record the sample rate, the clips' length and the node's settings. Run Test, a warm start and a resumed run refuse a graph or a recording folder that differs, and name the setting. They used to go on, so a model could be scored on features it had never seen. Checkpoints of audio runs without this record are refused: train again.
- A resumed run that reads a folder of recordings or images checks that its files are those the run started with. A file written again in its place used to go unnoticed. Checkpoints saved before this version do not record these files, so a run on a folder of images or recordings cannot be resumed from them: start the run again, or warm start from the checkpoint (images).
- A Validation or Test Dataset of recordings must be loaded with the training recordings' sample rate and length.
- The **Audio Input** and **Audio Folder** nodes are removed: **Data Input** loads recordings. A graph that holds one is refused with its name.
