kind: added
area: extending
page: sdk/sdk-contents.md

`cyxwiz/audio_processing.h` gains `AudioProcessing::CheckAudio(path)`: decodes a whole audio file a block at a time, keeping none of it, and returns its sample rate, channels, decoded frames and RMS level, or why it cannot be used. In Python, `AudioProcessing.check_audio`. Additive: the plugin API version does not change.
