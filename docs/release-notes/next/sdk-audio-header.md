kind: added
area: extending
page: sdk/sdk-contents.md

`cyxwiz/audio_processing.h` gains `AudioProcessing::ReadAudioHeader(path)`: an audio file's rate, channels, length and sample format from its header, without decoding it. The new `AudioFileHeader` holds them; `frames` is -1 when the header does not say.
