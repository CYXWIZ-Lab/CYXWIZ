kind: changed
area: extending
page: sdk/cpp-api/cyxwiz/audio_processing.md

`AudioProcessing::ComputeSpectrogram`, `ComputeMelSpectrogram` and `ComputeMFCC` (`cyxwiz/audio_processing.h`, and `compute_spectrogram`, `compute_mel_spectrogram`, `compute_mfcc` in Python) are the audio DSP core's results (`cyxwiz/audio_dsp.h`) on the ArrayFire device the calling thread is on, read back to the host. Signatures, the `[rows, frames]` layout, magnitude (power 1) and the natural logarithm stay. What changes:

- The window is periodic (it was symmetric), `center` mirrors the clip's ends (it padded zeros), and a `win_length` shorter than `n_fft` is centred in it: `torch.stft`'s conventions.
- `SpectrogramConfig::window_type` 2 is a rectangular window, as documented; it gave a Hann window. Any other value is refused.
- A clip not longer than `n_fft / 2` (or shorter than `n_fft` with `center` off) gives an invalid result with the reason.
- `MFCCConfig::use_energy` is removed: nothing read it, and the first coefficient was never replaced.

A plugin that uses `MFCCConfig` must be rebuilt. The plugin API version does not change.
