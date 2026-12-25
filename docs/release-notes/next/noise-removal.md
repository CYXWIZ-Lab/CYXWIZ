kind: added
area: training
page: user-guide/training/remove-noise.md

**Train a model that takes noise out of recordings.** Clean recordings and a folder of noises are enough: an **Audio Augmentation** adds the noise, the model makes a mask, and the losses compare its sound with the clip as it was.

- **Apply Mask** (Audio) puts the model's mask on the noisy sound's spectrum and turns it back into sound. A mask is **Magnitude** (one value per frequency) or **Complex** (two, which can also mend the phase). N FFT, window and hop come from the Spectrogram the mask was made from.
- **SI-SDR Loss** and **Multi-Resolution STFT Loss** compare the cleaned sound with the clean clip, each clip over its own samples. The Targets are the wire that feeds the Audio Augmentation. MSE, L1, Smooth L1 and Huber Loss can read the clean clips too.
- The run is judged by its **SI-SDR gain**: how many dB closer to the clean clip the sound is after the model than before it. It is in the Console, on the Training Dashboard and in **Run Test** (with the figures before and after the model), and the best checkpoint and early stopping follow it.
- Compile refuses the wirings such a model cannot learn from (Targets from the noisy sound, no noise at all, a mask with the wrong number of values), and says what to change.
