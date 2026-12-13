#include "audio_clip_policy.h"

#include "audio_features.h"

#include <algorithm>

namespace cyxwiz {

namespace {

// SplitMix64: one well-mixed number per (seed, row), the same on every
// platform and compiler.
uint64_t Mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

}  // namespace

AudioClipWindow AudioClipWindowOf(AudioClipMode mode, int64_t total, int64_t cap, bool train, uint64_t seed,
                                  int64_t row) {
    total = std::max<int64_t>(0, total);
    if (mode == AudioClipMode::Whole || total <= cap) return {0, total};
    const int64_t spare = total - cap;  // samples left out
    switch (mode) {
        case AudioClipMode::Head:
            return {0, cap};
        case AudioClipMode::Random:
            if (train) {
                const uint64_t draw = Mix(seed ^ Mix(static_cast<uint64_t>(row)));
                return {static_cast<int64_t>(draw % static_cast<uint64_t>(spare + 1)), cap};
            }
            [[fallthrough]];
        case AudioClipMode::Centre:
        case AudioClipMode::Whole:
            break;
    }
    return {spare / 2, cap};
}

int64_t RecordingSamples(const AudioManifestRow& row, int rate) {
    if (row.frames <= 0 || row.sample_rate <= 0 || rate <= 0) return 0;
    return row.sample_rate == rate ? row.frames : audio::ResampledLength(row.frames, row.sample_rate, rate);
}

int64_t AudioSetClipSamples(const DataRegistry::AudioDatasetEntry& entry) {
    if (entry.clip_mode != AudioClipMode::Whole || !entry.manifest)
        return AudioClipSamples(entry.target_sr, entry.max_duration);
    int64_t longest = 1;
    for (const auto& row : entry.manifest->rows)
        if (row.Usable()) longest = std::max(longest, RecordingSamples(row, entry.target_sr));
    return longest;
}

size_t AudioClipsLongerThanCap(const DataRegistry::AudioDatasetEntry& entry) {
    if (!entry.manifest) return 0;
    const int64_t cap = AudioClipSamples(entry.target_sr, entry.max_duration);
    return static_cast<size_t>(std::count_if(entry.manifest->rows.begin(), entry.manifest->rows.end(), [&](const auto& row) {
        return row.Usable() && RecordingSamples(row, entry.target_sr) > cap;
    }));
}

int64_t MinimumClipSamples(const audio::AudioFeatureSpec& spec) {
    if (!spec.center) return std::max(1, spec.n_fft);
    return spec.pad_mode == audio::PadMode::Reflect ? spec.n_fft / 2 + 1 : 1;
}

}  // namespace cyxwiz
