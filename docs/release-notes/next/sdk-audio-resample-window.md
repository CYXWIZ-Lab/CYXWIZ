kind: added
area: extending
page: sdk/sdk-contents.md

`cyxwiz/audio_dsp.h` gains `audio::ResampleWindowOf(first, orig_rate, new_rate)`. It gives the input sample to start decoding from (a block boundary of the reduced rates, far enough back for the filter) and how many resampled samples to leave out. The window from `first` then holds the samples of the whole recording resampled, and only the window is decoded. Additive: the plugin API version does not change.
