// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cyxwiz/audio_processing.h>

#include <functional>
#include <memory>
#include <span>

namespace cyxwiz::audio {

// AudioProcessing::CheckAudio's reasons for a file with nothing in it.
inline constexpr const char* kNoBytes = "the file is empty (0 bytes)";
inline constexpr const char* kNoSamples = "the file holds no audio";
// How its reason starts for a file that does not open: no recording, or one
// that is out of reach just now (another program has it).
inline constexpr const char* kNotOpened = "the file cannot be opened as audio";

// What a file says of itself before any of it is decoded.
struct AudioFileStart {
    int sample_rate = 0;
    int channels = 0;
    int64_t frames = -1;     // -1: it does not say; an MP3's can be a little off
    float full_scale = 1.0f; // the largest sample its format has: 127/128 for 8 bits
};

// AudioProcessing::CheckAudio for a caller that listens too, in the one decode:
// `start` before the first sample, then `hear` with the channels' average, in
// order, in blocks of one size but for the last. A file that cannot be opened
// calls neither.
CYXWIZ_API AudioFileFacts CheckAudio(const std::filesystem::path& path, const std::function<void(const AudioFileStart&)>& start,
                                     const std::function<void(std::span<const float>)>& hear);

// Read a previously checked file in order, preserving codec history. A
// short read or an extra frame at the verified end invalidates the read.
class SequentialMonoReader {
public:
    CYXWIZ_API SequentialMonoReader(const std::filesystem::path& path, const AudioFileFacts& facts);
    CYXWIZ_API ~SequentialMonoReader();

    CYXWIZ_API void Read(std::span<float> output);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace cyxwiz::audio
