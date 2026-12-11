kind: fixed
area: training
page: main-window/data-input-formats.md

**Audio clips at another sample rate are resampled without aliasing.** A clip whose rate differs from the Data Input's sample rate is now resampled band-limited on the ArrayFire device, as torchaudio's `resample` (a Hann-windowed sinc, 6 zero crossings, cut-off at 0.99 of the lower Nyquist frequency). Before, it was linearly interpolated: sound above the new Nyquist frequency folded back into the band the model reads (a 10 kHz tone in a 44.1 kHz file came out as a 6 kHz tone at 85 % of its level when taken to 16 kHz; now it is removed, 43 dB down, as in torchaudio). Features of such datasets change, so a model trained on them should be trained again; clips already at the sample rate are unchanged. A rate pair whose resampling filter would be very large (two rates sharing only a small common divisor, such as 44100 and 16001 Hz) is refused with the reason.
