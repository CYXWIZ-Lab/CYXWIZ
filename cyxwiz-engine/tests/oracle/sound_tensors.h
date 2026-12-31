#pragma once

// What test_oracle_apply_mask and test_oracle_sound_losses share: a fixture's
// clips of different lengths as one padded batch, and a padded result against
// each clip's own reference.

#include "audio_oracle.h"

#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/tensor.h>

#include <cstdint>
#include <memory>

namespace cyxwiz::test::audio_oracle {

using Shape = std::vector<size_t>;

// What the batch holds after a clip's own values: anything that reads it shows.
inline constexpr float kAfterTheClip = std::numeric_limits<float>::quiet_NaN();

inline Tensor FloatTensor(const Shape& shape, const std::vector<float>& values) {
    return Tensor(shape, values.data(), DataType::Float32);
}

inline std::vector<float> HostOf(const Tensor& t) {
    const float* data = t.ReadData<float>();
    return std::vector<float>(data, data + t.NumElements());
}

inline std::shared_ptr<const SequenceLengths> LengthsOf(const std::vector<int>& lengths, size_t longest) {
    const std::vector<int32_t> values(lengths.begin(), lengths.end());
    return std::make_shared<const SequenceLengths>(Tensor({values.size()}, values.data(), DataType::Int32), longest);
}

// Each clip's values, one row of `stride` values per clip, `after` behind them.
inline std::vector<float> Padded(const std::vector<std::vector<float>>& clips, size_t stride,
                                 float after = kAfterTheClip) {
    std::vector<float> out;
    for (const auto& clip : clips) {
        out.insert(out.end(), clip.begin(), clip.end());
        out.resize(out.size() + stride - clip.size(), after);
    }
    return out;
}

// One list of every clip's values, one after another, cut into the clips.
inline std::vector<std::vector<float>> Cut(const std::vector<float>& all, const std::vector<size_t>& sizes) {
    std::vector<std::vector<float>> out;
    size_t at = 0;
    for (const size_t size : sizes) {
        if (at + size > all.size()) throw std::runtime_error("the fixture holds fewer values than its clips need");
        out.emplace_back(all.begin() + static_cast<std::ptrdiff_t>(at),
                         all.begin() + static_cast<std::ptrdiff_t>(at + size));
        at += size;
    }
    if (at != all.size()) throw std::runtime_error("the fixture holds more values than its clips need");
    return out;
}

// A padded result against each clip's reference: the worst clip's error, and
// exactly 0 behind every clip.
inline void CompareClips(const std::string& name, const std::vector<float>& actual,
                         const std::vector<std::vector<float>>& expected, double tolerance) {
    const size_t stride = expected.empty() ? 0 : actual.size() / expected.size();
    double worst = 0.0;
    bool silent = true;
    for (size_t c = 0; c < expected.size(); ++c) {
        const auto first = actual.begin() + static_cast<std::ptrdiff_t>(c * stride);
        const auto end = first + static_cast<std::ptrdiff_t>(expected[c].size());
        worst = std::max(worst, Worst(std::vector<float>(first, end), expected[c]));
        const auto next = first + static_cast<std::ptrdiff_t>(stride);
        silent = silent && std::all_of(end, next, [](float v) { return v == 0.0f; });
    }
    Within(name, worst, tolerance);
    Expect(silent, name + ": not 0 after a clip's own values");
}

// Seeded values in -1 .. 1, the same on every machine.
inline std::vector<float> Drawn(size_t count, uint32_t seed) {
    std::vector<float> out(count);
    uint32_t state = seed * 2654435761u + 1u;
    for (float& v : out) {
        state = state * 1664525u + 1013904223u;
        v = static_cast<float>(static_cast<double>(state >> 8) / 8388608.0 - 1.0);
    }
    return out;
}

// The sum of the products, in float64.
inline double Dot(const std::vector<float>& a, const std::vector<float>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) sum += static_cast<double>(a[i]) * b[i];
    return sum;
}

}  // namespace cyxwiz::test::audio_oracle
