kind: added
area: extending
page: sdk/sdk-contents.md

`cyxwiz/audio_dsp.h` gains `cyxwiz::audio::Resample(waveforms, orig_rate, new_rate)` and `ResampledLength`: torchaudio's band-limited `resample` (sinc_interp_hann, 6 zero crossings, rolloff 0.99, integer positions from the rates' greatest common divisor) on the ArrayFire device, batched over clips, checked against torchaudio on CPU, CUDA and OpenCL. `AudioProcessing::Resample` (`cyxwiz/audio_processing.h`) now uses it instead of linear interpolation; its output has torchaudio's length, `ceil(new x samples / orig)`, and it returns an invalid `AudioData` with the reason for rates the core refuses. `SignalProcessing::Resample` (`cyxwiz/signal_processing.h`, linear, to a sample count) now returns an empty vector for fewer than 2 samples, where it divided by zero. Additive otherwise: the plugin API version does not change.
