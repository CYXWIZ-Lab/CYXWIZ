// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "audio_processing.h"
#include "audio_training_draws.h"

#include <algorithm>
#include <array>
#include <memory>
#include <limits>
#include <stdexcept>

namespace cyxwiz::audio::training {

// A contiguous source-rate range. Resample it with the ordinary DSP kernel,
// discard skip output samples, then take at most the requested crop length.
struct SourceRange {
    int64_t frames = 0;
    int64_t first = 0;
    int64_t count = 0;
    int64_t skip = 0;
};

struct CropRequest {
    int rate;
    int samples;
    bool random;
    uint64_t round;
    int64_t row;

    SourceRange Range(int64_t frames, int hz) const {
        if (samples < 1 || frames < 1) throw std::invalid_argument("Empty audio crop or source");
        if (auto error = ValidateResample(hz, rate); !error.empty()) throw std::invalid_argument(error);
        if (frames > std::numeric_limits<int32_t>::max())
            throw std::overflow_error("Recording exceeds the window index range");
        const auto first = CropStart(ResampledLength(frames, hz, rate) - samples, random, round, row);
        const auto window = ResampleWindowOf(first, hz, rate);
        const int64_t count = std::min(frames - window.input_first,
                                       ResampleInputLength(window.skip + samples, hz, rate));
        return {frames, window.input_first, count, window.skip};
    }
};

// Read a center or seeded random crop. Compressed lengths are verified
// while collecting the predicted range. No resampling or padding on host.
CYXWIZ_API AudioData ReadCrop(const std::filesystem::path& path, const CropRequest& crop, SourceRange& range);

// Source-rate audio for one row, including the resampler's filter context.
struct DecodedCrop {
    SourceRange range;
    AudioData audio;
};

// Group draws from one file in caller order. A nonzero verified_frames
// must come from a previous decode of the unchanged file, never its header.
CYXWIZ_API std::vector<DecodedCrop> ReadCrops(const std::filesystem::path& path,
                                             const std::vector<CropRequest>& crops,
                                             int64_t verified_frames = 0);

// Optional metadata for repeated, single-position reads from a large Ogg
// Vorbis recording. Keep it only while the file stamp and decoded length
// are unchanged. A failed verification always replays from a fresh decoder.
struct VorbisSeekIndex {
    using Digest = std::array<unsigned char, 32>;
    int64_t frames;
    int rate;
    std::vector<Digest> blocks;
};

CYXWIZ_API std::vector<DecodedCrop> ReadCachedCrops(
    const std::filesystem::path& path, const std::vector<CropRequest>& crops, int64_t verified_frames,
    size_t max_index_bytes, std::shared_ptr<const VorbisSeekIndex>& index, bool* used_seek = nullptr);

}  // namespace cyxwiz::audio::training
