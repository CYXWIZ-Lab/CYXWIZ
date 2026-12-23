#include "audio_shortest_clip.h"

#include "audio_clip_policy.h"
#include "audio_features.h"
#include "paired_speech_text.h"
#include "sequence_conv_section.h"
#include "sequence_paths.h"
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

// The 1-D windows the clips go through, each with its layer, in order: a
// chain's Conv1D section on the model's input, or in a graph that branches the
// path that needs the longest clip. Empty when no window reads the clips.
std::vector<SequencePathWindow> ClipWindows(const TrainingConfiguration& config) {
    std::vector<SequencePathWindow> windows;
    if (config.RunsOnGraphRuntime()) {
        int clips = SequencePath::kModelInput;
        for (const CompiledFieldPin& field : config.fields)
            if (field.name == kSpeechAudioField) clips = field.pin_id;
        const SequencePaths paths = ResolveSequencePaths(config);
        int64_t needs = 1;
        for (const CompiledLayer& layer : config.layers) {
            const auto after = paths.outputs.find(layer.node_id);
            if (!spatial::IsSequenceWindowLayer(layer.type) || after == paths.outputs.end() ||
                after->second.origin != clips || after->second.rule.shortest <= needs)
                continue;
            needs = after->second.rule.shortest;
            windows = after->second.windows;
        }
        return windows;
    }
    try {
        const auto section = ResolveSequenceConvSection(config);
        if (!section || section->open_index != 0 || section->from_rows) return {};
        for (size_t i = 0; i < section->close_index && i < config.layers.size(); ++i)
            if (spatial::IsSequenceWindowLayer(config.layers[i].type))
                windows.push_back({SequenceWindowOf(config.layers[i]), i});
    } catch (const std::invalid_argument&) {
        return {};
    }
    return windows;
}

}  // namespace

std::optional<ShortClipRefusal> RefuseShortestClip(const TrainingConfiguration& config, const AudioSetLengths& lengths,
                                                   const std::string& set) {
    if (config.preprocessing_domain != PreprocessingDomain::Audio ||
        config.audio_preprocessing.clip_mode != AudioClipMode::Whole || lengths.shortest <= 0 ||
        lengths.sample_rate <= 0)
        return std::nullopt;
    const std::vector<SequencePathWindow> windows = ClipWindows(config);
    if (windows.empty()) return std::nullopt;
    const AudioPreprocessingConfig& sound = config.audio_preprocessing;
    const bool features = sound.has_feature_node;
    const audio::AudioFeatureSpec spec =
        features ? AudioFeatureSpecOf(sound, lengths.sample_rate) : audio::AudioFeatureSpec{};
    // The steps a recording of `samples` keeps after the first `count` windows.
    const auto steps_after = [&](int64_t samples, size_t count) {
        size_t steps = features ? static_cast<size_t>(audio::FrameCount(spec, std::max(samples, MinimumClipSamples(spec))))
                                : static_cast<size_t>(samples);
        for (size_t w = 0; w < count && w < windows.size(); ++w) steps = SequenceLengthAfterWindow(steps, windows[w].window);
        return steps;
    };
    if (steps_after(lengths.shortest, windows.size()) > 0) return std::nullopt;

    // The first window layer that leaves it none.
    for (size_t window = 0; window < windows.size(); ++window) {
        if (steps_after(lengths.shortest, window + 1) > 0) continue;
        const size_t before = steps_after(lengths.shortest, window);
        const CompiledLayer& layer = config.layers[windows[window].layer];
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
            windows[window].layer, "'" + layer.name + "' leaves the shortest recording of " + set + " no step: it is " +
                   ClipSecondsText(lengths.shortest, lengths.sample_rate, false) + " (" + std::to_string(input) + " " +
                   word + "), and " +
                   (config.HasFields() ? "each recording" : "with Whole clip on the Data Input each clip") +
                   " keeps its own " + word + " through the " +
                   (config.RunsOnGraphRuntime() ? "layers before it" : "Conv1D section") + ", so '" + layer.name + "' gets " + std::to_string(before) +
                   (before == 1 ? " step" : " steps") + " of it, too few for its window. Use a smaller kernel, "
                   "stride or pool, or padding 'same'" + remove};
    }
    return std::nullopt;
}

}  // namespace cyxwiz
