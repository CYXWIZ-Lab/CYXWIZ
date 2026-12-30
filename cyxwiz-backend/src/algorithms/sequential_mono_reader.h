// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cyxwiz/audio_processing.h>

#include <memory>
#include <span>

namespace cyxwiz::audio {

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
