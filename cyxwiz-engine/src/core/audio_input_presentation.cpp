#include "audio_input_presentation.h"

#include "audio_clip_policy.h"
#include "audio_features.h"
#include "audio_formats.h"
#include "normalize_from_training.h"
#include "prepared_audio_set.h"
#include "sequence_length_readers.h"
#include "sequence_pool_layers.h"
#include "../gui/node_editor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <set>

namespace cyxwiz::audio_input_view {

namespace {

const char* const kDot = " \xC2\xB7 ";

// 1 -> "1.0", 0.25 -> "0.25", 1.3125 -> "1.31": seconds as typed.
std::string Seconds(double seconds) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.2f", seconds);
    std::string s = text;
    while (s.size() > 3 && s.back() == '0' && s[s.size() - 2] != '.') s.pop_back();
    return s;
}

std::string Count(size_t n, const char* one, const char* many) {
    return std::to_string(n) + " " + (n == 1 ? one : many);
}

int HopOf(const audio::AudioFeatureSpec& spec) {
    const int window = spec.win_length > 0 ? spec.win_length : spec.n_fft;
    return spec.hop_length > 0 ? spec.hop_length : (std::max)(1, window / 2);
}

int WindowOf(const audio::AudioFeatureSpec& spec) { return spec.win_length > 0 ? spec.win_length : spec.n_fft; }

const char* NodeName(AudioFeatureType type) {
    switch (type) {
        case AudioFeatureType::Spectrogram: return "Spectrogram";
        case AudioFeatureType::MelSpectrogram: return "Mel Spectrogram";
        case AudioFeatureType::MFCC: return "MFCC";
        case AudioFeatureType::None: break;
    }
    return "";
}

const char* BinWord(AudioFeatureType type) {
    return type == AudioFeatureType::MFCC ? "coefficients"
           : type == AudioFeatureType::MelSpectrogram ? "mel bins"
                                                      : "frequency bins";
}

const char* ScaleWord(audio::FeatureScale scale) {
    switch (scale) {
        case audio::FeatureScale::Decibel: return "dB";
        case audio::FeatureScale::Log: return "natural log";
        case audio::FeatureScale::Linear: break;
    }
    return "linear";
}

const char* WindowWord(audio::WindowType window) {
    switch (window) {
        case audio::WindowType::Hamming: return "Hamming";
        case audio::WindowType::Rectangular: return "rectangular";
        case audio::WindowType::Hann: break;
    }
    return "Hann";
}

const char* PadWord(audio::PadMode mode) {
    switch (mode) {
        case audio::PadMode::Constant: return "zeros";
        case audio::PadMode::Replicate: return "repeating the edge sample";
        case audio::PadMode::Reflect: break;
    }
    return "reflection";
}

// "in dB, values more than 80 dB below the clip's peak raised to it"
std::string ScalePart(const audio::AudioFeatureSpec& spec) {
    if (spec.scale == audio::FeatureScale::Decibel) {
        char text[96];
        if (spec.top_db > 0.0f)
            std::snprintf(text, sizeof(text), "in dB, values more than %g dB below the clip's peak raised to it",
                          spec.top_db);
        else
            std::snprintf(text, sizeof(text), "in dB");
        return text;
    }
    if (spec.scale == audio::FeatureScale::Log) return "as the natural log";
    return "as computed (linear)";
}

// "the short-time Fourier transform: n_fft 512 (257 frequency bins), a
// 512-sample Hann window every 256 samples, frames centred by reflection"
std::string StftPart(const audio::AudioFeatureSpec& spec) {
    std::string text = "n_fft " + std::to_string(spec.n_fft) + " (" + std::to_string(spec.n_fft / 2 + 1) +
                       " frequency bins), a " + std::to_string(WindowOf(spec)) + "-sample " + WindowWord(spec.window) +
                       " window every " + std::to_string(HopOf(spec)) + " samples, ";
    text += spec.center ? std::string("frames centred by ") + PadWord(spec.pad_mode) : "frames not centred";
    return text;
}

std::string MelPart(const audio::AudioFeatureSpec& spec, int sample_rate) {
    char text[160];
    const double top = spec.f_max > 0.0f ? spec.f_max : (sample_rate > 0 ? sample_rate / 2 : 0);
    if (top > 0)
        std::snprintf(text, sizeof(text), "%d %s mel bands from %g to %g Hz", spec.n_mels,
                      spec.mel_scale == audio::MelScale::Slaney ? "Slaney" : "HTK", spec.f_min, top);
    else
        std::snprintf(text, sizeof(text), "%d %s mel bands from %g Hz to half the rate", spec.n_mels,
                      spec.mel_scale == audio::MelScale::Slaney ? "Slaney" : "HTK", spec.f_min);
    return text;
}

// "120 values (40 coefficients, their deltas and delta-deltas)", or "40
// coefficients" without deltas.
std::string ValuesPart(const AudioPreprocessingConfig& feature) {
    const std::string base = std::to_string(AudioFeatureBaseBins(feature)) + " " + BinWord(feature.feature_type);
    if (feature.deltas == AudioDeltas::None) return base;
    return std::to_string(AudioFeatureBins(feature)) + " values (" + base +
           (feature.deltas == AudioDeltas::Delta ? " and their deltas)" : ", their deltas and delta-deltas)");
}

// ", then the deltas of each value over 5 frames (and the deltas of those),
// appended after them"; empty without deltas.
std::string DeltaPart(const AudioPreprocessingConfig& feature) {
    if (feature.deltas == AudioDeltas::None) return {};
    return "; then each value's deltas over " + std::to_string(feature.delta_win_length) + " frames" +
           (feature.deltas == AudioDeltas::DeltaDelta ? " and the deltas of those" : "") +
           ", over each clip's own frames (its first and last frame repeated past its ends), appended after them";
}

}  // namespace

std::vector<FormatChip> FormatChips(const std::vector<std::string>& paths) {
    std::vector<FormatChip> chips;
    const auto chip_of = [&](std::string_view name, bool read) -> FormatChip& {
        for (auto& chip : chips)
            if (chip.name == name) return chip;
        chips.push_back({std::string(name), read, 0, {}});
        return chips.back();
    };
    for (const auto& format : audio_formats::kFormats)
        if (format.read) chip_of(format.name, true);
    for (const auto& path : paths) {
        const size_t dot = path.find_last_of('.');
        if (dot == std::string::npos) continue;
        if (const auto* format = audio_formats::Find(std::string_view(path).substr(dot)))
            ++chip_of(format->name, format->read).files;
    }
    for (auto& chip : chips) {
        chip.text = chip.name + (chip.read ? "" : ": not read");
        if (chip.files > 0) chip.text += kDot + Count(chip.files, "file", "files");
    }
    return chips;
}

std::string SummaryText(const SetFacts& facts) {
    if (facts.seconds.empty()) return "No usable clip";
    const auto [shortest, longest] = std::minmax_element(facts.seconds.begin(), facts.seconds.end());
    const double total = std::accumulate(facts.seconds.begin(), facts.seconds.end(), 0.0);
    char lengths[96];
    std::snprintf(lengths, sizeof(lengths), "%.2f to %.2f s, mean %.2f s", *shortest, *longest,
                  total / static_cast<double>(facts.seconds.size()));
    char all[32];
    std::snprintf(all, sizeof(all), "%.1f s in all", total);
    std::string text = Count(facts.seconds.size(), "clip", "clips");
    if (facts.classes > 0) text += kDot + Count(facts.classes, "class", "classes");
    if (facts.sample_rate > 0) text += kDot + std::to_string(facts.sample_rate) + " Hz mono";
    return text + kDot + lengths + kDot + all;
}

size_t LongerThan(const SetFacts& facts, double seconds) {
    return static_cast<size_t>(std::count_if(facts.seconds.begin(), facts.seconds.end(),
                                             [&](double s) { return s > seconds + 1e-9; }));
}

ClipView MakeClipView(AudioClipMode mode, double cap_seconds, int sample_rate, const SetFacts* facts,
                      const AudioPreprocessingConfig* feature) {
    ClipView view;
    const std::string cap = Seconds(cap_seconds) + " s";
    const bool known = facts && !facts->seconds.empty();
    const size_t longer = known ? LongerThan(*facts, cap_seconds) : 0;
    const std::string of_all = known ? std::to_string(longer) + " of " + std::to_string(facts->seconds.size()) : "";
    view.shows_length = mode != AudioClipMode::Whole;
    view.length_note = "seconds";
    if (known && view.shows_length) view.length_note += kDot + of_all + (longer == 1 ? " clip is longer" : " clips are longer");
    switch (mode) {
        case AudioClipMode::Head:
            view.mode_text = "Each clip starts at its beginning and is cut at " + cap +
                             ", or padded with silence after its end.";
            if (known)
                view.mode_text += longer == 0 ? "\nNo clip is longer than " + cap + ": none loses its end."
                                              : "\n" + of_all + " clips are longer than " + cap + " and lose their end.";
            break;
        case AudioClipMode::Centre:
            view.mode_text = "Each longer clip is cut around its middle to " + cap +
                             "; a shorter one is padded with silence after its end.";
            if (known)
                view.mode_text += longer == 0 ? "\nNo clip is longer than " + cap + ": none loses its edges."
                                              : "\n" + of_all + " clips lose their edges.";
            break;
        case AudioClipMode::Random:
            view.mode_text = "Train: a " + cap +
                             " window at a random place in each longer clip, drawn again each epoch from the run's "
                             "seed, the epoch and the clip's row, so a resumed run draws the same windows.\n"
                             "Validation and Test: the middle. Shorter clips are padded with silence after their end.";
            break;
        case AudioClipMode::Whole: {
            std::string lengths;
            if (known) {
                const auto [shortest, longest] = std::minmax_element(facts->seconds.begin(), facts->seconds.end());
                lengths = " (" + Seconds(*shortest) + " to " + Seconds(*longest) + " s)";
            }
            view.mode_text = "Every clip keeps its whole length" + lengths +
                             ". A batch is padded to its longest clip and carries each clip's length: Normalize "
                             "leaves the padding out, LSTM, GRU and RNN layers stop at each clip's end, attention "
                             "and Transformer Encoder layers do not look at it, Conv1D and Max / Avg Pool 1D read each "
                             "clip's own frames, and Global Avg / Max Pool pools each clip's own frames. Flatten, "
                             "Reshape and Conv2D need one length for every clip, and the graph says so.\nSpeech of different lengths needs this mode.";
            break;
        }
    }
    if (!feature || sample_rate <= 0) return view;
    if (!feature->has_feature_node) {
        const std::string head = "No feature node: the model reads the raw waveform, ";
        if (mode != AudioClipMode::Whole) {
            view.frame_text = head + std::to_string(AudioClipSamples(sample_rate, static_cast<float>(cap_seconds))) +
                              " samples x 1 value for every clip.";
        } else if (known) {
            const auto [shortest, longest] = std::minmax_element(facts->seconds.begin(), facts->seconds.end());
            view.frame_text = head + std::to_string(AudioClipSamples(sample_rate, static_cast<float>(*shortest))) +
                              " to " + std::to_string(AudioClipSamples(sample_rate, static_cast<float>(*longest))) +
                              " samples x 1 value, each clip's own.";
        } else {
            view.frame_text = head + "as many samples as each clip has, x 1 value.";
        }
        return view;
    }
    audio::AudioFeatureSpec spec = feature->spec;
    spec.sample_rate = sample_rate;
    const std::string head = std::string(NodeName(feature->feature_type)) + " (n_fft " + std::to_string(spec.n_fft) +
                             ", hop " + std::to_string(HopOf(spec)) + "): ";
    const std::string bins = ValuesPart(*feature);
    if (mode != AudioClipMode::Whole) {
        const int64_t frames = audio::FrameCount(spec, AudioClipSamples(sample_rate, static_cast<float>(cap_seconds)));
        view.frame_text = frames < 1 ? head + "a " + cap + " clip is too short for n_fft " + std::to_string(spec.n_fft)
                                     : head + std::to_string(frames) + " frames x " + bins + " for every clip.";
    } else if (known) {
        const auto [shortest, longest] = std::minmax_element(facts->seconds.begin(), facts->seconds.end());
        const int64_t least = (std::max)(MinimumClipSamples(spec), AudioClipSamples(sample_rate, static_cast<float>(*shortest)));
        const int64_t most = (std::max)(least, AudioClipSamples(sample_rate, static_cast<float>(*longest)));
        view.frame_text = head + std::to_string(audio::FrameCount(spec, least)) + " to " +
                          std::to_string(audio::FrameCount(spec, most)) + " frames x " + bins + ", each clip's own.";
    } else {
        view.frame_text = head + "as many frames as each clip has, x " + bins + ".";
    }
    return view;
}

FeatureAfterInput FindFeatureAfterInput(const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links,
                                        int input_id, AudioPreprocessingConfig& feature) {
    std::set<int> seen{input_id};
    std::vector<int> frontier{input_id};
    for (size_t i = 0; i < frontier.size(); ++i) {
        for (const auto& link : links) {
            if (link.from_node != frontier[i] || !seen.insert(link.to_node).second) continue;
            const auto next =
                std::find_if(nodes.begin(), nodes.end(), [&](const ::gui::MLNode& n) { return n.id == link.to_node; });
            if (next == nodes.end()) continue;
            if (next->type == ::gui::NodeType::Spectrogram || next->type == ::gui::NodeType::MelSpectrogram ||
                next->type == ::gui::NodeType::MFCC)
                return ReadAudioFeatureNode(*next, feature).empty() ? FeatureAfterInput::Feature
                                                                    : FeatureAfterInput::Invalid;
            frontier.push_back(next->id);
        }
    }
    return FeatureAfterInput::None;
}

std::string FeatureFacts(const AudioPreprocessingConfig& feature) {
    const auto& spec = feature.spec;
    std::string text = std::string(NodeName(feature.feature_type)) + kDot;
    if (feature.feature_type == AudioFeatureType::MFCC)
        text += std::to_string(spec.n_mfcc) + " coefficients of " + std::to_string(spec.n_mels) + " mel bins, ";
    else if (feature.feature_type == AudioFeatureType::MelSpectrogram)
        text += std::to_string(spec.n_mels) + " mel bins, ";
    text += "n_fft " + std::to_string(spec.n_fft) + ", hop " + std::to_string(HopOf(spec)) + ", " + ScaleWord(spec.scale);
    if (feature.deltas == AudioDeltas::Delta) text += ", with deltas";
    if (feature.deltas == AudioDeltas::DeltaDelta) text += ", with deltas and delta-deltas";
    return text;
}

const std::vector<StatisticsChoice>& StatisticsChoices() {
    static const std::vector<StatisticsChoice> choices = {
        {"per_bin", "Per bin, fitted on Train",
         "audio features: one mean and std per feature row, from the Train clips (not for the raw waveform)"},
        {"per_clip", "Per clip",
         "audio: each clip by its own mean and std (the raw waveform too; with deltas, each block by its own)"},
        {"same", "Same for every channel", "one mean and std typed here"},
        {"per_channel", "Per channel", "image channels"},
        {"imagenet", "ImageNet", "pretrained image models"},
        {"training", "From the training rows",
         "tables and images: measured on the Train part at each run's start (not for audio)"},
    };
    return choices;
}

std::string ScalingFacts(const std::string& statistics) {
    if (statistics == "per_bin") return "per bin, fitted on the Train clips";
    if (statistics == "per_clip") return "per clip, each by its own frames";
    if (statistics == "per_channel") return "per image channel (not for audio features)";
    if (statistics == "imagenet") return "ImageNet (not for audio features)";
    if (statistics == "training") return "from the training rows, measured at each run's start (not for audio)";
    return "one mean and std typed on the node";
}

std::string NormalizeState(const std::string& statistics, const std::string& node,
                           const TrainingConfiguration* trained, size_t bins) {
    if (trained && statistics == "per_bin") {
        for (auto it = trained->fitted_steps.rbegin(); it != trained->fitted_steps.rend(); ++it)
            if (it->kind == kAudioBinStatistics && it->node == node) return StatisticsState(statistics, &*it, bins);
    }
    return StatisticsState(statistics, nullptr, bins);
}

std::string StatisticsState(const std::string& statistics, const FittedStep* fitted, size_t bins) {
    if (statistics == "per_bin") {
        const std::string kept = " kept with the model and its checkpoints, so Run Test, a warm start and a resume "
                                 "use the same.";
        if (fitted && fitted->kind == kAudioBinStatistics) {
            const auto mean = fitted->state.find("mean");
            const auto frames = fitted->state.find("frames");
            const size_t rows = mean == fitted->state.end() ? 0 : mean->second.size();
            std::string text = "Fitted on " + Count(fitted->fitted_on, "Train clip", "Train clips");
            if (frames != fitted->state.end() && !frames->second.empty())
                text += " over " + std::to_string(static_cast<size_t>(frames->second[0])) + " real frames";
            return text + ": " + std::to_string(rows) + " means and " + std::to_string(rows) +
                   " standard deviations," + kept;
        }
        return "Not fitted yet: fitted when training starts, from the Train clips over their real frames (padding "
               "left out), each clip as Validation and Test read it (with Random (Train), its middle window).\n" +
               (bins > 0 ? std::to_string(bins) + " means and " + std::to_string(bins) + " standard deviations are"
                         : std::string("One mean and std per feature row is")) +
               kept;
    }
    if (statistics == "per_clip")
        return "Each clip is scaled by the mean and std of its own real frames. Nothing is fitted or kept.\n"
               "An older Engine did much the same to every audio graph without a node (it counted the padding too); "
               "this is how to keep that.";
    if (statistics == "per_channel") return "For images: one mean and std per channel. Not for audio features.";
    if (statistics == "imagenet")
        return "For images: mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225). Not for audio features.";
    if (statistics == "training")
        return std::string("Measured at the start of every run on the Train part only, and kept with the model and "
                           "its checkpoints: Run Test, a warm start and a resume use those values, never measured "
                           "again. Per, below, picks one value or one pair per image channel and shows what the last "
                           "run measured.\n") +
               kNormalizeTrainingNotForAudio;
    return "The mean and std typed here, the same for every value.";
}

namespace {

// A row's real steps in words: a clip's own frames (features), a clip's own
// samples (the raw waveform: no feature node), a row's real tokens.
std::string OwnSteps(const TrainingConfiguration& compiled) {
    if (compiled.preprocessing_domain != PreprocessingDomain::Audio) return "each row's real tokens";
    return compiled.audio_preprocessing.has_feature_node ? "each clip's own frames" : "each clip's own samples";
}

// Why a layer over steps reads no lengths. A recording set that is not loaded
// has no shape yet, so nothing is claimed about it.
std::string NoLengths(const TrainingConfiguration& compiled, const char* not_needed) {
    if (compiled.preprocessing_domain == PreprocessingDomain::Audio && compiled.input_shape.size() != 2)
        return "Known when the Data Input is loaded (Apply in its dialog): Whole clip carries each clip's length.";
    return not_needed;
}

// Global Avg / Max Pool: what it pools in the compiled graph, and whether it
// reads each row's length.
std::vector<Row> GlobalPoolRows(const ::gui::MLNode& node, const TrainingConfiguration* compiled) {
    std::vector<Row> rows;
    const bool average = node.type == ::gui::NodeType::GlobalAvgPool;
    const SequencePoolStatistic statistic = GlobalPoolStatisticOr(node.type, node.parameters);
    const bool with_std = statistic == SequencePoolStatistic::MeanStd;
    size_t index = compiled ? compiled->layers.size() : 0;
    if (compiled)
        for (size_t i = 0; i < compiled->layers.size(); ++i)
            if (compiled->layers[i].node_id == node.id) index = i;
    const bool known = compiled && index < compiled->layers.size();
    const bool conv = known && ClosesSequenceConvSection(*compiled, index);
    const bool steps = known && !conv && PoolsSequenceSteps(*compiled, index);
    const std::string what = !average ? "maximum" : with_std ? "mean, then its standard deviation," : "mean";
    if (!known) {
        rows.push_back({"Computes", "Each channel's " + what + " over a feature map, a Conv1D's output or a "
                                    "sequence's steps, as the graph decides when it compiles."});
    } else if (steps) {
        rows.push_back({"Computes", "Each feature's " + what + " over the sequence's steps" +
                                        (!average  ? ": the gradient goes to the first step holding it."
                                         : with_std ? std::string(": sqrt(variance + ") + kSequencePoolStdEpsilonText +
                                                          "), the variance over the same steps as the mean."
                                                    : ".")});
    } else if (conv) {
        rows.push_back({"Computes", "Each channel's " + what + " over the Conv1D section's output, [L, C]" +
                                        (with_std ? std::string(": sqrt(variance + ") + kSequencePoolStdEpsilonText +
                                                        "), over the same steps as the mean."
                                                  : ".")});
    } else {
        rows.push_back({"Computes", "Each channel's " + what + " over the feature map's height and width."});
    }
    const auto& output = known ? compiled->layers[index].output_shape : std::vector<size_t>{};
    rows.push_back({"Gives", output.size() == 1 ? "[" + std::to_string(output[0]) + "] per sample" +
                                                      (with_std ? ": the means, then the stds" : "")
                             : with_std         ? "Twice its input's features: the means, then the stds."
                                                : "One value per channel."});
    std::string lengths;
    if (!known) {
        lengths = "Known when the graph compiles.";
    } else if (steps && LayersReadingSequenceLengths(*compiled)[index]) {
        lengths = "Read: each row is pooled over its own steps (" + OwnSteps(*compiled) +
                  "), and the padding is never read; its gradient is 0.";
    } else if (steps && RunHasSequenceLengths(*compiled)) {
        const auto stop = SequencePoolLengthsStop(*compiled, index);
        lengths = "Not read: every step is pooled, the padding included" +
                  (stop && *stop != index ? ": they stop at '" + compiled->layers[*stop].name + "'." : std::string("."));
    } else if (steps) {
        lengths = NoLengths(*compiled,
                            "Not needed: every row has the same steps (Head, Centre or Random clips, or rows without "
                            "padding).");
    } else if (conv && LayersReadingSequenceLengths(*compiled)[index]) {
        lengths = "Read: each row is pooled over its own steps after the section's convolutions and pools (" +
                  OwnSteps(*compiled) + " through floor((L + 2p - d(k - 1) - 1) / s) + 1), and the padding is never read; its gradient "
                  "is 0.";
    } else if (conv) {
        lengths = NoLengths(*compiled, "Not needed: every row has the same steps.");
    } else {
        lengths = "Not used: a feature map has no steps.";
    }
    rows.push_back({"Sequence lengths", lengths});
    rows.push_back({"Runs on", "The run's training device, on every batch."});
    rows.push_back({"Matches", conv ? std::string("PyTorch: ") +
                                          (!average   ? "x.max(dim=2).values"
                                           : with_std ? "torch.cat([mean, sqrt(var(unbiased=False) + " +
                                                            std::string(kSequencePoolStdEpsilonText) + ")], 1)"
                                                      : "x.mean(dim=2)") +
                                          " on [N, C, L] over each row's own steps (masked), float64"
                             : steps ? std::string("PyTorch: ") +
                                           (!average   ? "x.max(dim=1).values"
                                            : with_std ? "torch.cat([mean, sqrt(var(unbiased=False) + " +
                                                             std::string(kSequencePoolStdEpsilonText) + ")], 1)"
                                                       : "x.mean(dim=1)") +
                                           " over each row's own steps (masked), float64"
                                     : std::string("PyTorch: adaptive_") + (average ? "avg" : "max") +
                                           "_pool(x, 1).flatten(1)"});
    return rows;
}

// Conv1D, Max Pool 1D, Avg Pool 1D: what they compute in the Conv1D
// section, and whether they read each row's length.
std::vector<Row> SequenceWindowRows(const ::gui::MLNode& node, const TrainingConfiguration* compiled) {
    std::vector<Row> rows;
    const bool conv = node.type == ::gui::NodeType::Conv1D;
    const bool max = node.type == ::gui::NodeType::MaxPool1D;
    size_t index = compiled ? compiled->layers.size() : 0;
    if (compiled)
        for (size_t i = 0; i < compiled->layers.size(); ++i)
            if (compiled->layers[i].node_id == node.id) index = i;
    const bool known = compiled && index < compiled->layers.size();
    const char* const steps_rule = "floor((L + 2p - d(k - 1) - 1) / s) + 1";
    rows.push_back({"Computes", conv ? std::string("A 1-D convolution along the steps, each output channel over its "
                                                   "group's input channels (groups 1: all of them; groups = input "
                                                   "channels: depthwise), its taps dilation steps apart.")
                                : max ? std::string("Each window's largest value along the steps; the gradient goes "
                                                    "to the first step holding it.")
                                      : std::string("Each window's average along the steps; the zero padding counts "
                                                    "(the window size divides).")});
    const auto& output = known ? compiled->layers[index].output_shape : std::vector<size_t>{};
    rows.push_back({"Gives", output.size() == 2 ? "[" + std::to_string(output[0]) + ", " + std::to_string(output[1]) +
                                                      "] per sample: " + steps_rule + " steps"
                                                : std::string("[L_out, C] per sample: ") + steps_rule + " steps"});
    std::string lengths;
    if (!known) {
        lengths = "Known when the graph compiles.";
    } else if (LayersReadingSequenceLengths(*compiled)[index]) {
        lengths = std::string("Read: each row reads its own steps only (") + OwnSteps(*compiled) +
                  "; the padding is read as " + (max ? "-inf" : "0") + ", as the row alone is padded), its own " +
                  "output steps are " + steps_rule + " of its length, the ones after them are 0, and no gradient " +
                  "reaches the padding.";
    } else {
        lengths = NoLengths(*compiled, "Not needed: every row has the same steps.");
    }
    rows.push_back({"Sequence lengths", lengths});
    rows.push_back({"Runs on", "The run's training device, on every batch."});
    rows.push_back({"Matches", conv  ? "PyTorch: torch.nn.Conv1d(kernel_size, stride, padding, dilation, groups) on "
                                       "[N, C, L], float64"
                               : max ? "PyTorch: torch.nn.MaxPool1d(kernel_size, stride, padding) on [N, C, L], float64"
                                     : "PyTorch: torch.nn.AvgPool1d(kernel_size, stride, padding) on [N, C, L], "
                                       "float64"});
    return rows;
}

// A Batch Norm inside the Conv1D section (TOFIX251 251.10d): each channel
// over the batch's real steps. No rows anywhere else: what it does there
// (BatchNorm1d / 2d) is on the node's page, and these rows speak of steps.
std::vector<Row> SequenceBatchNormRows(const ::gui::MLNode& node, const TrainingConfiguration* compiled) {
    std::vector<Row> rows;
    if (!compiled) return rows;
    size_t index = compiled->layers.size();
    for (size_t i = 0; i < compiled->layers.size(); ++i)
        if (compiled->layers[i].node_id == node.id) index = i;
    if (!BuildsSequenceBatchNorm(*compiled, index)) return rows;
    const bool lengths = LayersReadingSequenceLengths(*compiled)[index];
    rows.push_back({"Computes", std::string("Each channel becomes gamma (x - mean) / sqrt(variance + eps) + beta, the "
                                            "mean and variance over the batch and ") +
                                    (lengths ? "each row's real steps (the padding left out)" : "every step") +
                                    " in training, the running estimates in evaluation."});
    const auto& output = compiled->layers[index].output_shape;
    rows.push_back({"Gives", output.size() == 2 ? "[" + std::to_string(output[0]) + ", " + std::to_string(output[1]) +
                                                      "] per sample: the same shape as its input."
                                                : std::string("The same shape as its input, [L, C] per sample.")});
    rows.push_back({"Sequence lengths",
                    lengths ? "Read: " + OwnSteps(*compiled) + " after the windows before it; the steps after them "
                                  "stay 0 and get no gradient, and the running estimates count the real steps only "
                                  "(the variance times R / (R - 1))."
                            : NoLengths(*compiled, "Not needed: every row has the same steps.")});
    rows.push_back({"Runs on", "The run's training device, on every batch."});
    rows.push_back({"Matches", "PyTorch: torch.nn.BatchNorm1d on [N, C, L]" +
                                   std::string(lengths ? ", over the real steps gathered as [R, C]" : "") +
                                   ", float64. One real step in all: the Engine gives beta with no gradient, where "
                                   "PyTorch raises."});
    return rows;
}

}  // namespace

std::vector<Row> WhatItDoes(const ::gui::MLNode& node, const TrainingConfiguration* compiled) {
    std::vector<Row> rows;
    if (node.type == ::gui::NodeType::GlobalAvgPool || node.type == ::gui::NodeType::GlobalMaxPool)
        return GlobalPoolRows(node, compiled);
    if (node.type == ::gui::NodeType::BatchNorm) return SequenceBatchNormRows(node, compiled);
    if (node.type == ::gui::NodeType::Conv1D || node.type == ::gui::NodeType::MaxPool1D ||
        node.type == ::gui::NodeType::AvgPool1D)
        return SequenceWindowRows(node, compiled);
    const char* const runs_in = "Train, Validation, Test, Run Test and Local Debug";
    if (node.type == ::gui::NodeType::Normalize) {
        const auto it = node.parameters.find("statistics");
        const std::string statistics = it == node.parameters.end() || it->second.empty() ? "same" : it->second;
        const bool audio = statistics == "per_bin" || statistics == "per_clip";
        std::string computes =
            statistics == "per_bin"    ? "Each value becomes (x - mean[bin]) / std[bin], one pair per feature row, "
                                         "fitted on the Train clips' real frames"
            : statistics == "per_clip" ? "Each value becomes (x - mean) / std, with each clip's own mean and std over "
                                         "its real frames (with deltas: the feature's values, the deltas and the "
                                         "delta-deltas each by their own mean and std)"
            : statistics == "per_channel" ? "Each pixel becomes (x - mean[c]) / std[c] for its channel c"
            : statistics == "imagenet"    ? "Each pixel becomes (x - mean[c]) / std[c] with torchvision's ImageNet values"
            : statistics == "training"    ? "Each value becomes (x - mean) / std with the mean and std measured at "
                                            "the start of every run on the Train part only (one pair, or one per "
                                            "image channel), kept with the model"
                                          : "Each value becomes (x - mean) / std with the mean and std typed here";
        const bool audio_graph = compiled && compiled->preprocessing_domain == PreprocessingDomain::Audio;
        if (audio_graph && statistics == "training") {
            rows.push_back({"Computes", std::string("Nothing: Compile refuses it. ") + kNormalizeTrainingNotForAudio});
            return rows;
        }
        const bool waveform = audio_graph && !compiled->audio_preprocessing.has_feature_node;
        if (waveform && statistics == "per_clip")
            computes = "Each sample becomes (x - mean) / std, with each clip's own mean and std over its real samples "
                       "(the raw waveform: no feature node)";
        computes += audio || audio_graph ? std::string("; the padding after ") +
                                               (waveform ? "each clip's own samples" : "each clip's own frames") +
                                               " is 0 afterwards, and the clip lengths carry it."
                                         : ".";
        rows.push_back({"Computes", computes});
        rows.push_back({"Gives", "The same shape as its input."});
        rows.push_back({"Runs on", "The run's training device, on every batch."});
        rows.push_back({"Runs in", runs_in});
        rows.push_back({"Matches", audio ? "PyTorch: the mean and std over the real frames only (masked), float64"
                                                 : "PyTorch: the same formula"});
        return rows;
    }
    if (node.type == ::gui::NodeType::AudioAugmentation) {
        AudioPreprocessingConfig read;
        if (!ReadAudioAugmentationNode(node, read).empty()) return rows;  // the settings say what is wrong
        const AudioAugmentationSpec& spec = read.augmentation;
        rows.push_back({"Computes", "Per Train clip, each step with its own probability: " +
                                        AudioAugmentationSummary(spec) +
                                        ". Drawn from the run's seed, the epoch and the clip: a resumed run draws "
                                        "the same."});
        std::string where;
        if (spec.OnWaveforms())
            where = "gain then noise on each batch's waveforms, before the feature node (the prepared audio set keeps "
                    "the recordings whole and the features are computed every batch)";
        if (spec.OnFeatures())
            where += std::string(where.empty() ? "" : "; ") +
                     "masks on each batch's features after Normalize, set to 0 (the mean after a per-clip or per-bin "
                     "Normalize; without one, 0 is a loud value for dB, log or MFCC features)" +
                     (spec.OnWaveforms() ? "" : "; the prepared audio set keeps the features");
        const bool deltas = compiled && compiled->audio_preprocessing.has_feature_node &&
                            compiled->audio_preprocessing.deltas != AudioDeltas::None;
        if (deltas && spec.freq_mask_probability > 0.0f && spec.freq_masks > 0)
            where += "; a frequency band is drawn over the feature's own bins and set to 0 there and at the same bins "
                     "of its deltas" +
                     std::string(compiled->audio_preprocessing.deltas == AudioDeltas::DeltaDelta ? " and delta-deltas" : "") +
                     " (the Engine's rule; torchaudio has none for it)";
        if (where.empty()) where = "nothing: every probability is 0";
        rows.push_back({"Runs on", "The run's training device (CUDA, OpenCL or the ArrayFire CPU): " + where + "."});
        rows.push_back({"Runs in", "Train only. Validation, Test, Run Test, Local Debug's sample and the per-bin "
                                   "Normalize statistics read every clip unchanged."});
        rows.push_back({"Matches", "torchaudio gain, add_noise (the noise added inside each clip's own samples; a "
                                   "silent clip is left as it is) and mask_along_axis"});
        return rows;
    }
    if (node.type != ::gui::NodeType::Spectrogram && node.type != ::gui::NodeType::MelSpectrogram &&
        node.type != ::gui::NodeType::MFCC)
        return rows;
    AudioPreprocessingConfig feature;
    if (!ReadAudioFeatureNode(node, feature).empty()) return rows;  // the settings say what is wrong
    const bool same_node = compiled && compiled->audio_preprocessing.feature_node_id == node.id &&
                           compiled->audio_preprocessing.clip_samples > 0 && compiled->audio_preprocessing.spec.sample_rate > 0;
    const int rate = same_node ? compiled->audio_preprocessing.spec.sample_rate : 0;
    const auto& spec = feature.spec;
    std::string computes;
    switch (feature.feature_type) {
        case AudioFeatureType::Spectrogram:
            computes = std::string(spec.power == 1.0f ? "The magnitude" : "The power") +
                       " of each clip's short-time Fourier transform: " + StftPart(spec) + "; " + ScalePart(spec) + ".";
            break;
        case AudioFeatureType::MelSpectrogram:
            computes = std::string(spec.power == 1.0f ? "The magnitude" : "The power") + " spectrum of each clip (" +
                       StftPart(spec) + ") folded into " + MelPart(spec, rate) + ", " + ScalePart(spec) + ".";
            break;
        default:
            computes = "A mel spectrogram (" + MelPart(spec, rate) + ", " +
                       (spec.scale == audio::FeatureScale::Log ? std::string("natural log") : ScalePart(spec)) +
                       "), then a type-2 orthonormal DCT keeping " + std::to_string(spec.n_mfcc) + " coefficients.";
            break;
    }
    if (!computes.empty() && computes.back() == '.') computes.pop_back();
    computes += DeltaPart(feature) + ".";
    rows.push_back({"Computes", computes});
    std::string gives = "[frames x " + std::to_string(AudioFeatureBins(feature)) + "] per clip" +
                        (feature.deltas == AudioDeltas::None ? std::string() : ": " + ValuesPart(feature)) +
                        ", each clip's own frames (0 after them, its length carried with the batch).";
    if (same_node) {
        audio::AudioFeatureSpec at = spec;
        at.sample_rate = rate;
        const int64_t frames = audio::FrameCount(at, compiled->audio_preprocessing.clip_samples);
        gives += compiled->audio_preprocessing.clip_mode == AudioClipMode::Whole
                     ? " Whole clips: up to " + std::to_string(frames) + " frames."
                     : " " + Seconds(static_cast<double>(compiled->audio_preprocessing.clip_samples) / rate) +
                           " s clips: " + std::to_string(frames) + " frames.";
    }
    rows.push_back({"Gives", gives});
    // Where the prepared audio set computes them (prepared_audio_set.h):
    // once, or per batch from the whole recordings for a Random window or an
    // Audio Augmentation's gain or noise.
    std::string when = "once when training starts, kept in the project's prepared audio set (on every batch with "
                       "Random (Train) or an Audio Augmentation's gain or noise)";
    if (same_node)
        when = PreparedAudioKindFor(compiled->audio_preprocessing.clip_mode, compiled->audio_preprocessing) ==
                       PreparedAudioKind::Waveform
                   ? "on every batch, from the recordings kept whole in the project's prepared audio set"
                   : "once when training starts, kept in the project's prepared audio set";
    rows.push_back({"Runs on", "The run's training device (CUDA, OpenCL or the ArrayFire CPU), each clip alone, " + when + "."});
    rows.push_back({"Runs in", std::string(runs_in) + ". Not in a pipeline run or a code export (the exported model "
                                                      "reads the features)."});
    // "Matches": the oracle the features are tested against ("Checked
    // against" did not fit the facts table's label column).
    rows.push_back({"Matches",
                    std::string(feature.feature_type == AudioFeatureType::Spectrogram      ? "torchaudio Spectrogram"
                                : feature.feature_type == AudioFeatureType::MelSpectrogram ? "torchaudio MelSpectrogram"
                                                                                           : "torchaudio MFCC") +
                        (feature.feature_type == AudioFeatureType::MFCC
                             ? ", clip by clip"
                             : " and its scale (AmplitudeToDB or the natural log), clip by clip") +
                        (feature.deltas == AudioDeltas::None
                             ? std::string()
                             : "; the deltas torchaudio compute_deltas on each clip's own frames")});
    return rows;
}

}  // namespace cyxwiz::audio_input_view
