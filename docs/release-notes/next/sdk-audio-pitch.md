kind: added
area: extending
page: sdk/cpp-api/cyxwiz/audio_dsp.md

`cyxwiz/audio_dsp.h` adds `MeasurePitch(waveforms, mel, pitch = {})`: the pitch of speech in Hz at each frame of a mel spectrogram, on the device and batched over clips, 0 where a frame has none (silence, noise, an unvoiced sound). It is YIN. The frames are the ones `MelSpectrogram` makes for the `AudioFeatureSpec` you pass, so the two line up one to one. `PitchSpec` holds the lowest and highest pitch looked for (65 and 600 Hz) and the voicing threshold (0.15); `ValidatePitch(pitch, sample_rate)` says why settings cannot be used. An overload takes each clip's own length and never reads the samples after it. Each frame is measured on its own, so in real speech some frames can be an octave or more too high.
