#include "sound_spectrum.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "clip_preview.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cyxwiz {

namespace {
// The frames computed at once.
constexpr int64_t kFramesAtOnce = 4096;
}  // namespace

SpectrumColumns SpectrumOf(const std::vector<float>& samples, int sample_rate, size_t max_width) {
    SpectrumColumns columns;
    if (samples.empty() || max_width == 0) return columns;
    audio::AudioFeatureSpec spec = clip::FinerSpec(sample_rate);
    spec.scale = audio::FeatureScale::Linear;
    // Each part's frames are taken where the whole sound's centred ones lie,
    // with silence before its start and after its end.
    spec.center = false;
    const auto count = static_cast<int64_t>(samples.size());
    const int64_t hop = spec.HopLength(), before = spec.n_fft / 2, frames = 1 + count / hop;
    columns.bins = static_cast<size_t>(spec.Bins());
    columns.width = std::min(static_cast<size_t>(frames), max_width);
    columns.power.assign(columns.width * columns.bins, 0.0f);
    for (int64_t first = 0; first < frames; first += kFramesAtOnce) {
        const int64_t part = std::min(kFramesAtOnce, frames - first);
        const int64_t from = first * hop - before, length = (part - 1) * hop + spec.n_fft;
        std::vector<float> heard(static_cast<size_t>(length), 0.0f);
        const int64_t start = std::max<int64_t>(from, 0), end = std::min(from + length, count);
        if (end > start) std::copy(samples.begin() + start, samples.begin() + end, heard.begin() + (start - from));
        const af::array power = audio::Spectrogram(af::array(static_cast<dim_t>(length), heard.data()), spec);
        std::vector<float> host(static_cast<size_t>(part) * columns.bins);  // frame by frame
        MaterializeArrayFireToHost(power.as(f32), host.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                                   "SpectrumOf", "arrayfire_sound_spectrum");
        for (int64_t f = 0; f < part; ++f) {
            const auto column = static_cast<size_t>((first + f) * static_cast<int64_t>(columns.width) / frames);
            const float* frame = host.data() + static_cast<size_t>(f) * columns.bins;
            float* at = columns.power.data() + column * columns.bins;
            for (size_t b = 0; b < columns.bins; ++b) at[b] = std::max(at[b], frame[b]);
        }
    }
    columns.highest = *std::max_element(columns.power.begin(), columns.power.end());
    return columns;
}

MelPicture SpectrumPictureOf(const SpectrumColumns& columns, float highest) {
    MelPicture picture;
    picture.width = columns.width;
    picture.height = columns.bins;
    picture.values.assign(columns.power.size(), 0.0f);
    if (!(highest > 0.0f)) return picture;  // silence
    for (size_t x = 0; x < columns.width; ++x)
        for (size_t b = 0; b < columns.bins; ++b) {
            const float power = columns.power[x * columns.bins + b];
            if (!(power > 0.0f)) continue;
            const float down = 10.0f * std::log10(power / highest) / kSpectrumDecibels;  // 0 at the highest, -1 at the lowest
            picture.values[(columns.bins - 1 - b) * columns.width + x] = std::clamp(1.0f + down, 0.0f, 1.0f);
        }
    return picture;
}

}  // namespace cyxwiz
