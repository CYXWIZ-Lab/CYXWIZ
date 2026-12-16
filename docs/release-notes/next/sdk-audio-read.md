kind: changed
area: extending
page: sdk/sdk-contents.md

`cyxwiz/audio_processing.h` gains `AudioProcessing::ReadAudio(path, first_frame, samples, sample_rate)`: one channel of an audio file at the file's own rate, only the frames the first `samples` samples at `sample_rate` need, with memory that follows the audio in the file and not the frame count its header claims. `LoadAudio` takes a `std::filesystem::path` instead of a `std::string` (a string still converts; rebuild the plugin), so any Unicode name opens on Windows, and a file whose decoding fails part-way is invalid with the reason. `AudioData::filepath` is UTF-8. `cyxwiz/audio_dsp.h` gains `audio::ValidateResample` (why a rate pair is refused) and `audio::ResampleInputLength` (the input samples that decide the first outputs); `audio::Resample` works in blocks, with the same values. In Python, `AudioProcessing.read_audio` is new and `load_audio` takes a string or a `pathlib.Path`.
