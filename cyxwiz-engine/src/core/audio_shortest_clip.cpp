#include "audio_shortest_clip.h"

#include "audio_clip_policy.h"
#include "audio_features.h"
#include "spatial_layer_shapes.h"

#include <cyxwiz/sequence_lengths.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace cyxwiz {

namespace {

// Seconds of `samples` at `rate`, to the hundredth (the thousandth under 0.1 s);
// `up`: rounded up, so a recording of the given seconds has the samples.
std::string ClipSecondsText(int64_t samples, int rate, bool up) {
    const double seconds = static_cast<double>(samples) / rate;
    const double scale = seconds < 0.1 ? 1000.0 : 100.0;
    const double shown = up ? std::ceil(seconds * scale - 1e-9) / scale : std::round(seconds * scale) / scale;
    char text[32];
    std::snprintf(text, sizeof(text), scale > 100.0 ? "%.3f s" : "%.2f s", shown);
    return text;
}

}  // namespace

std::optional<ShortClipRefusal> RefuseShortestClip(const TrainingConfiguration& config,
                                                   const SequenceConvSection& section, const AudioSetLengths& lengths,
                                                   const std::string& set) {
    if (config.preprocessing_domain != PreprocessingDomain::Audio ||
        config.audio_preprocessing.clip_mode != AudioClipMode::Whole || section.open_index != 0 || section.from_rows ||
        section.close_index >= section.windows.size() || lengths.shortest <= 0 || lengths.sample_rate <= 0)
        return std::nullopt;
    const AudioPreprocessingConfig& sound = config.audio_preprocessing;
    const bool features = sound.has_feature_node;
    const audio::AudioFeatureSpec spec =
        features ? AudioFeatureSpecOf(sound, lengths.sample_rate) : audio::AudioFeatureSpec{};
    const std::vector<SequenceWindow>& windows = section.windows[section.close_index];  // all of them, in order
    // The steps a recording of `samples` keeps after the section's first
    // `count` windows.
    const auto steps_after = [&](int64_t samples, size_t count) {
        size_t steps = features ? static_cast<size_t>(audio::FrameCount(spec, std::max(samples, MinimumClipSamples(spec))))
                                : static_cast<size_t>(samples);
        for (size_t w = 0; w < count && w < windows.size(); ++w) steps = SequenceLengthAfterWindow(steps, windows[w]);
        return steps;
    };
    if (steps_after(lengths.shortest, windows.size()) > 0) return std::nullopt;

    // The first window layer that leaves it none.
    size_t window = 0;
    for (size_t i = section.open_index; i < section.close_index && i < config.layers.size(); ++i) {
        const CompiledLayer& layer = config.layers[i];
        if (!spatial::IsSequenceWindowLayer(layer.type)) continue;
        const size_t before = steps_after(lengths.shortest, window), after = steps_after(lengths.shortest, window + 1);
        ++window;
        if (after > 0) continue;
        // The fewest samples that keep a step through every window: steps
        // grow with the samples, and the set's longest recording keeps some.
        std::string remove;
        if (steps_after(lengths.longest, windows.size()) > 0) {
            int64_t low = lengths.shortest, high = lengths.longest;  // low fails, high keeps a step
            while (high - low > 1) {
                const int64_t middle = low + (high - low) / 2;
                (steps_after(middle, windows.size()) > 0 ? high : low) = middle;
            }
            remove = ", or take out its recordings under " + ClipSecondsText(high, lengths.sample_rate, true);
        }
        const std::string word = features ? "frames" : "samples";
        const size_t input = steps_after(lengths.shortest, 0);
        return ShortClipRefusal{
            i, "'" + layer.name + "' leaves the shortest recording of " + set + " no step: it is " +
                   ClipSecondsText(lengths.shortest, lengths.sample_rate, false) + " (" + std::to_string(input) + " " +
                   word + "), and with Whole clip on the Data Input each clip keeps its own " + word +
                   " through the Conv1D section, so '" + layer.name + "' gets " + std::to_string(before) +
                   (before == 1 ? " step" : " steps") + " of it, too few for its window. Use a smaller kernel, "
                   "stride or pool, or padding 'same'" + remove};
    }
    return std::nullopt;
}

std::optional<ShortClipRefusal> RefuseShortestClip(const TrainingConfiguration& config, const AudioSetLengths& lengths,
                                                   const std::string& set) {
    std::optional<SequenceConvSection> section;
    try {
        section = ResolveSequenceConvSection(config);
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
    return section ? RefuseShortestClip(config, *section, lengths, set) : std::nullopt;
}

}  // namespace cyxwiz
