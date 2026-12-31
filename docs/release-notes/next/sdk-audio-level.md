kind: added
area: extending
page: sdk/cpp-api/cyxwiz/audio_dsp.md

`cyxwiz/audio_dsp.h` adds `EvenLevel(waveforms, lengths, level, gains)`, which brings each clip of a batch to one level (`LevelSpec`: root mean square in dB, a peak limit and a most gain) by one gain per clip over its own samples, and `ValidateLevel(level)`, which says why settings cannot work. Checked against torch and torchaudio in float64. Additive: the plugin API version does not change.
