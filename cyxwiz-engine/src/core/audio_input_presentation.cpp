#include "audio_input_presentation.h"

#include "audio_clip_policy.h"
#include "audio_features.h"
#include "audio_formats.h"
#include "datasets/class_order.h"
#include "graph_node_factory.h"
#include "graph_topology_utils.h"
#include "loss_node_types.h"
#include "matching_pairs.h"
#include "noise_removal.h"
#include "normalize_from_training.h"
#include "paired_speech_text.h"
#include "path_text.h"
#include "prepared_audio_set.h"
#include "sample_split.h"
#include "sequence_length_readers.h"
#include "sequence_pool_layers.h"
#include "speaker_presentation.h"
#include "../gui/node_editor.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <map>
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
        case AudioFeatureType::Pitch: return "Pitch";
        case AudioFeatureType::KaldiFilterbank: return "Kaldi Filterbank";
        case AudioFeatureType::Chroma: return "Chroma";
        case AudioFeatureType::None: break;
    }
    return "";
}

const char* BinWord(AudioFeatureType type) {
    switch (type) {
        case AudioFeatureType::MFCC: return "coefficients";
        case AudioFeatureType::MelSpectrogram:
        case AudioFeatureType::KaldiFilterbank: return "mel bins";
        case AudioFeatureType::Chroma: return "pitch classes";
        default: return "frequency bins";
    }
}

const char* ScaleWord(const AudioPreprocessingConfig& feature) {
    if (feature.options.pcen) return "PCEN";
    switch (feature.spec.scale) {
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

// "a", "a and b", "a, b and c".
std::string Listed(const std::vector<std::string>& parts) {
    std::string text;
    for (size_t i = 0; i < parts.size(); ++i)
        text += (i == 0 ? "" : i + 1 == parts.size() ? " and " : ", ") + parts[i];
    return text;
}

// A number as short as it reads: "0.98", "1e-06".
std::string Plain(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%g", value);
    return text;
}

// "in dB, values more than 80 dB below the clip's peak raised to it"
std::string ScalePart(const AudioPreprocessingConfig& feature) {
    const audio::AudioFeatureSpec& spec = feature.spec;
    if (feature.options.pcen) {
        const audio::PcenSpec& p = *feature.options.pcen;
        return "evened out by PCEN: (E / (" + Plain(p.epsilon) + " + M)^" + Plain(p.gain) + " + " + Plain(p.bias) +
               ")^" + Plain(p.power) + " - " + Plain(p.bias) + "^" + Plain(p.power) +
               ", M the mean of E over about " + Plain(p.time_constant) + " s so far";
    }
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

std::string ExtraPart(int count) { return std::to_string(count) + (count == 1 ? " extra value" : " extra values"); }

// A frame's values in the order it holds them: "40 coefficients", "their
// deltas", "delta-deltas", "2 extra values".
std::vector<std::string> ValueParts(const AudioPreprocessingConfig& feature, const char* bins) {
    std::vector<std::string> parts{std::to_string(AudioFeatureBaseBins(feature)) + " " + bins};
    if (feature.deltas != AudioDeltas::None) parts.push_back("their deltas");
    if (feature.deltas == AudioDeltas::DeltaDelta) parts.push_back("delta-deltas");
    if (const int extra = feature.options.frame_values.Count(); extra > 0) parts.push_back(ExtraPart(extra));
    return parts;
}

// Where the frames lie: "n_fft 512, hop 256", "25 ms frames every 10 ms".
std::string FramesPart(const AudioPreprocessingConfig& feature) {
    const audio::KaldiFbankSpec& kaldi = feature.options.kaldi;
    return feature.feature_type == AudioFeatureType::KaldiFilterbank
               ? Plain(kaldi.frame_length_ms) + " ms frames every " + Plain(kaldi.frame_shift_ms) + " ms"
               : "n_fft " + std::to_string(feature.spec.n_fft) + ", hop " + std::to_string(HopOf(feature.spec));
}

// "Each clip's frames of 25 ms every 10 ms, ...": the steps of
// audio::KaldiFbank that are on.
std::string KaldiPart(const AudioFeatureOptions& options, int sample_rate) {
    const audio::KaldiFbankSpec& k = options.kaldi;
    std::string text = "Each clip's frames of " + Plain(k.frame_length_ms) + " ms every " + Plain(k.frame_shift_ms) +
                       " ms" + (k.snip_edges ? " that lie in the clip whole" : ", the clip mirrored at its ends");
    if (options.kaldi_sixteen_bit) text += ", the samples times 32768";
    if (k.remove_dc_offset) text += ", less their mean";
    if (k.preemphasis != 0.0f) text += ", pre-emphasised by " + Plain(k.preemphasis);
    static constexpr std::array<const char*, 4> kWindows{"Povey", "Hann", "Hamming", "rectangular"};
    text += ", through a " + std::string(kWindows.at(static_cast<size_t>(k.window))) + " window; the " +
            (k.use_power ? "power" : "magnitude") + " of their spectrum in " + std::to_string(k.n_mels) +
            " Kaldi mel bands from " + Plain(k.f_min) + " Hz to " +
            (k.f_max > 0.0f       ? Plain(k.f_max) + " Hz"
             : sample_rate > 0 ? Plain(AudioKaldiSpecOf(options, sample_rate).FMax()) + " Hz"
             : k.f_max == 0.0f ? std::string("half the rate")
                               : Plain(-k.f_max) + " Hz below half the rate");
    return text + (k.use_log ? ", as the natural log" : ", as computed (linear)");
}

// "120 values (40 coefficients, their deltas and delta-deltas)", or "40
// coefficients" with nothing appended.
std::string ValuesPart(const AudioPreprocessingConfig& feature) {
    const std::vector<std::string> parts = ValueParts(feature, BinWord(feature.feature_type));
    return parts.size() == 1 ? parts.front()
                             : std::to_string(AudioFeatureBins(feature)) + " values (" + Listed(parts) + ")";
}

// ", then the deltas of each value over 5 frames (and the deltas of those),
// appended after them"; empty without deltas.
std::string DeltaPart(const AudioPreprocessingConfig& feature) {
    if (feature.deltas == AudioDeltas::None) return {};
    return "; then each value's deltas over " + std::to_string(feature.delta_win_length) + " frames" +
           (feature.deltas == AudioDeltas::DeltaDelta ? " and the deltas of those" : "") +
           ", over each clip's own frames (its first and last frame repeated past its ends), appended after them";
}

// "; then the loudness (RMS) and the spectral centroid of each frame, a value
// each, appended"; empty with none.
std::string FrameValuesPart(const AudioFrameValues& values) {
    static constexpr std::array<const char*, 5> kNames{"the loudness (RMS)", "the share of zero crossings",
                                                       "the spectral centroid (Hz)", "the spectral bandwidth (Hz)",
                                                       "the spectral rolloff (Hz)"};
    const auto on = AudioFrameValueFlags(values);
    std::vector<std::string> names;
    for (size_t i = 0; i < on.size(); ++i)
        if (on[i]) names.push_back(kNames[i]);
    if (names.empty()) return {};
    return "; then " + Listed(names) + " of each frame, one value each, appended last";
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
    const auto frames_of = [&](int64_t samples) { return AudioFeatureFrames(*feature, sample_rate, samples); };
    const bool kaldi = feature->feature_type == AudioFeatureType::KaldiFilterbank;
    const std::string frame = kaldi ? "a frame of " + Plain(feature->options.kaldi.frame_length_ms) + " ms"
                                    : "n_fft " + std::to_string(feature->spec.n_fft);
    const std::string head = std::string(NodeName(feature->feature_type)) + " (" + FramesPart(*feature) + "): ";
    const std::string bins = ValuesPart(*feature);
    if (mode != AudioClipMode::Whole) {
        const int64_t frames = frames_of(AudioClipSamples(sample_rate, static_cast<float>(cap_seconds)));
        view.frame_text = frames < 1 ? head + "a " + cap + " clip is too short for " + frame
                                     : head + std::to_string(frames) + " frames x " + bins + " for every clip.";
    } else if (known) {
        const auto [shortest, longest] = std::minmax_element(facts->seconds.begin(), facts->seconds.end());
        const int64_t least = (std::max)(AudioFeatureLeastSamples(*feature, sample_rate),
                                         AudioClipSamples(sample_rate, static_cast<float>(*shortest)));
        const int64_t most = (std::max)(least, AudioClipSamples(sample_rate, static_cast<float>(*longest)));
        view.frame_text = head + std::to_string(frames_of(least)) + " to " + std::to_string(frames_of(most)) +
                          " frames x " + bins + ", each clip's own.";
    } else {
        view.frame_text = head + "as many frames as each clip has, x " + bins + ".";
    }
    return view;
}

FeatureAfterInput FindFeatureAfterInput(const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links,
                                        int input_id, AudioPreprocessingConfig& feature, int* node_id) {
    if (node_id) *node_id = -1;
    std::set<int> seen{input_id};
    std::vector<int> frontier{input_id};
    if (RecordingsInputIds(nodes, links).count(input_id)) return FeatureAfterInput::Recordings;
    const auto rows = LinksOfRows(nodes, links);
    for (size_t i = 0; i < frontier.size(); ++i) {
        for (const auto& link : rows) {
            if (link.from_node != frontier[i] || !seen.insert(link.to_node).second) continue;
            const auto next =
                std::find_if(nodes.begin(), nodes.end(), [&](const ::gui::MLNode& n) { return n.id == link.to_node; });
            if (next == nodes.end()) continue;
            if (IsAudioFeatureNode(next->type)) {
                if (node_id) *node_id = next->id;
                return ReadAudioFeatureNode(*next, feature).empty() ? FeatureAfterInput::Feature
                                                                    : FeatureAfterInput::Invalid;
            }
            frontier.push_back(next->id);
        }
    }
    return FeatureAfterInput::None;
}

std::string FeatureNodeKey(const std::vector<::gui::MLNode>& nodes, FeatureAfterInput found, int node_id) {
    std::string key = std::to_string(static_cast<int>(found)) + '|' + std::to_string(node_id);
    const auto node = std::find_if(nodes.begin(), nodes.end(), [&](const ::gui::MLNode& n) { return n.id == node_id; });
    if (node == nodes.end()) return key;
    key += '|' + std::to_string(static_cast<int>(node->type));
    for (const auto& [name, value] : node->parameters) key += '\n' + name + '=' + value;
    return key;
}

std::string FeatureFacts(const AudioPreprocessingConfig& feature) {
    const auto& spec = feature.spec;
    const AudioFeatureOptions& options = feature.options;
    std::string text = std::string(NodeName(feature.feature_type)) + kDot;
    if (feature.feature_type == AudioFeatureType::MFCC)
        text += std::to_string(spec.n_mfcc) + " coefficients of " + std::to_string(spec.n_mels) + " mel bins, ";
    else if (feature.feature_type != AudioFeatureType::Spectrogram)
        text += std::to_string(AudioFeatureBaseBins(feature)) + " " + BinWord(feature.feature_type) + ", ";
    text += FramesPart(feature);
    if (feature.feature_type == AudioFeatureType::KaldiFilterbank)
        return text + (options.kaldi.use_log ? ", natural log" : ", linear") +
               (options.kaldi_sixteen_bit ? ", samples times 32768" : "");
    if (feature.feature_type == AudioFeatureType::Chroma) return text;
    text += std::string(", ") + ScaleWord(feature);
    if (options.preemphasis != 0.0f) text += ", pre-emphasis " + Plain(options.preemphasis);
    if (feature.deltas == AudioDeltas::Delta) text += ", with deltas";
    if (feature.deltas == AudioDeltas::DeltaDelta) text += ", with deltas and delta-deltas";
    if (options.frame_values.Count() > 0) text += ", " + ExtraPart(options.frame_values.Count());
    return text;
}

std::string FrameValuesLine(const AudioPreprocessingConfig& feature) {
    return "The model reads " + std::to_string(AudioFeatureBins(feature)) + " values per frame: " +
           Listed(ValueParts(feature, feature.feature_type == AudioFeatureType::MelSpectrogram
                                          ? "Mel bands"
                                          : BinWord(feature.feature_type))) +
           ".";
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
                           "again. Per, below, picks one value, one pair per image channel or one pair per table "
                           "column, and shows what the last run measured.\n") +
               kNormalizeTrainingNotForAudio;
    return "The mean and std typed here, the same for every value.";
}

namespace {

// A row's real steps in words: a clip's own frames (features), a clip's own
// samples (the raw waveform: no feature node), a row's real tokens. A
// source with named parts (TOFIX251 251.13): the part whose lengths reach
// layer `index`, by its pin's name.
std::string OwnSteps(const TrainingConfiguration& compiled, size_t index) {
    if (compiled.HasFields() && !UsesSoundTargets(compiled)) {
        const auto input = LayersSequenceLengthsInput(compiled);
        if (index < input.size() && input[index] && *input[index] < compiled.fields.size())
            return "each row up to its " + compiled.fields[*input[index]].name + " length";
    }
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
        const bool after_windows = !ResolveSequencePaths(*compiled).inputs[index].windows.empty();
        lengths = "Read: each row is pooled over its own steps (" + OwnSteps(*compiled, index) +
                  (after_windows ? ", after the convolutions and pools before it" : "") + "), and the padding is never read; its gradient is 0.";
    } else if (steps && RunHasSequenceLengths(*compiled)) {
        const auto stop = SequenceLengthsStop(*compiled, index);
        lengths = "Not read: every step is pooled, the padding included" +
                  (stop && *stop != index ? ": they stop at '" + compiled->layers[*stop].name + "'." : std::string("."));
    } else if (steps) {
        lengths = NoLengths(*compiled,
                            "Not needed: every row has the same steps (Head, Centre or Random clips, or rows without "
                            "padding).");
    } else if (conv && LayersReadingSequenceLengths(*compiled)[index]) {
        lengths = "Read: each row is pooled over its own steps after the section's convolutions and pools (" +
                  OwnSteps(*compiled, index) + " through floor((L + 2p - d(k - 1) - 1) / s) + 1), and the padding is never read; its gradient "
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

// Conv1D, Max Pool 1D, Avg Pool 1D: what they compute, and whether they read each row's length.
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
        lengths = std::string("Read: each row reads its own steps only (") + OwnSteps(*compiled, index) +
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

// A Batch Norm on a Conv1D's steps (TOFIX251 251.10d): each channel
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
                    lengths ? "Read: " + OwnSteps(*compiled, index) + " after the windows before it; the steps after them "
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

namespace {

// A Mel to Audio node (approved mockup M2): what it reads, the Mel node's
// settings, and that only Speak runs it.
std::vector<Row> MelToAudioRows(const ::gui::MLNode& node, const TrainingConfiguration* compiled,
                                const std::vector<::gui::MLNode>* nodes) {
    std::vector<Row> rows;
    const std::string later = "Known when the graph compiles";
    const CompiledMelToAudio* read = nullptr;
    if (compiled)
        for (const auto& found : compiled->mel_to_audio)
            if (found.node_id == node.id) read = &found;
    using Reads = CompiledMelToAudio::Reads;
    std::string reads = later;
    if (read) {
        reads = read->reads == Reads::Nothing ? "Nothing yet" : "'" + read->from_name + "'";
        if (read->reads == Reads::Recording) reads += ", the recording's own";
        if (read->reads == Reads::Data) reads += ", not made by the model";
        if (read->reads == Reads::Model && read->values > 0)
            reads += ", " + std::to_string(read->values) + (read->values == 1 ? " value a frame" : " values a frame");
    }
    rows.push_back({"Reads", reads});

    const bool mel = compiled && compiled->audio_preprocessing.has_feature_node &&
                     compiled->audio_preprocessing.feature_type == AudioFeatureType::MelSpectrogram;
    std::string settings = compiled ? "No Mel Spectrogram in the graph" : later, undoes = later,
                gives = "One sound per text";
    if (mel) {
        const audio::AudioFeatureSpec& spec = compiled->audio_preprocessing.spec;
        const bool decibel = spec.scale == audio::FeatureScale::Decibel;
        const std::string scale = ScaleWord(compiled->audio_preprocessing);
        // The rate is the recordings': known once they are loaded.
        const std::string rate = compiled->audio_preprocessing.clip_samples > 0 && spec.sample_rate > 0
                                     ? std::to_string(spec.sample_rate) + " Hz"
                                     : std::string();
        settings = std::to_string(spec.n_mels) + " bins \xC2\xB7 n_fft " + std::to_string(spec.n_fft) +
                   " \xC2\xB7 hop " + std::to_string(spec.HopLength()) + (rate.empty() ? "" : " \xC2\xB7 " + rate) +
                   " \xC2\xB7 " + scale;
        if (nodes)
            for (const auto& other : *nodes)
                if (other.id == compiled->audio_preprocessing.feature_node_id)
                    settings += ", from the node '" + other.name + "'";
        const std::string power = spec.power == 1.0f ? "magnitude" : "power";
        undoes = (compiled->audio_preprocessing.options.pcen
                      ? std::string("PCEN cannot be undone: choose dB or natural log")
                  : spec.scale == audio::FeatureScale::Linear
                      ? std::string("Nothing: the Mel is linear")
                      : std::string(decibel ? "dB" : "Natural log") + ", back to " + power) +
                 ". A Normalize node too, when the graph has one";
        gives += (rate.empty() ? "" : ", " + rate) + ": " + std::to_string(spec.HopLength()) + " samples a frame";
    }
    rows.push_back({"Mel settings", settings});
    rows.push_back({"Undoes first", undoes});
    rows.push_back({"Gives", gives});
    rows.push_back({"Runs in", "Speak only"});
    rows.push_back({"In training", "Does nothing: no loss reads it, so results and speed stay the same"});
    return rows;
}

// An Apply Mask's: the frames are its Spectrogram's, named by the node.
std::vector<Row> ApplyMaskRows(const ::gui::MLNode& node, const std::vector<::gui::MLNode>* nodes,
                               const std::vector<::gui::NodeLink>* links) {
    std::vector<Row> rows{{"Computes", "The Spectrogram of the Sound, times the mask, turned back into sound of the "
                                       "same length."}};
    const ::gui::MLNode* feature = nodes && links ? MaskFeatureNodeOf(node, *nodes, *links) : nullptr;
    AudioPreprocessingConfig read;
    if (feature && feature->type == ::gui::NodeType::Spectrogram && ReadAudioFeatureNode(*feature, read).empty())
        rows.push_back({"Frames", "N FFT " + std::to_string(read.spec.n_fft) + ", window " +
                                      std::to_string(read.spec.WinLength()) + ", hop " +
                                      std::to_string(read.spec.HopLength()) + ", from " + feature->name + " #" +
                                      std::to_string(feature->id) + ". Change them there."});
    else
        rows.push_back({"Frames", "From the Spectrogram the mask was made from: none is wired yet."});
    rows.push_back({"Runs on", "The run's training device, in Train, Validation, Test and Clean a Recording."});
    return rows;
}

std::vector<Row> SoundLossRows(const ::gui::MLNode& node) {
    if (node.type == ::gui::NodeType::SISDRLoss)
        return {{"Computes", "How far the clean sound stands above everything else in the prediction, in dB, for each "
                             "clip. Lower is better, so -12 means 12 dB."},
                {"Level", "It does not see how loud the prediction is. Add a Multi-Resolution STFT Loss with it, or the "
                          "level can drift."},
                {"Silence", "A silent clean clip counts 0."}};
    return {{"Computes", "How far the prediction's Spectrogram is from the clean sound's, for each clip at three "
                         "resolutions: the shape of the spectrum, and the log of its magnitudes. 0 means the same sound."},
            {"Level", "It sees how loud the prediction is, which the SI-SDR Loss does not."},
            {"Length", "Each clip is compared over its own samples; the zeros after a shorter clip count nothing."}};
}

// Two encoders that learn matching pairs (TOFIX222): a Paired Embeddings' two
// sides, by the parts that reach them.
std::vector<Row> PairedEmbeddingsRows(const ::gui::MLNode& node, const TrainingConfiguration* compiled) {
    PairedEmbeddingsSettings settings;
    ReadPairedEmbeddings(node.parameters, settings);
    const bool sigmoid = settings.form == MatchingPairsForm::Sigmoid;
    std::vector<Row> rows{{"Computes", std::string("Each row of A and of B at length 1. The score of two rows is the scale "
                                                   "times the cosine of the angle between them") +
                                           (sigmoid ? ", plus the bias." : ".")}};
    const auto sides = compiled ? PairSideParts(compiled->graph_plan, node.id) : std::array<std::vector<std::string>, 2>{};
    if (!sides[0].empty() && !sides[1].empty())
        rows.push_back({"Sides", "A is made from " + PartsText(sides[0]) + ", B from " + PartsText(sides[1]) + "."});
    rows.push_back({"Learned", std::string(sigmoid ? "The scale and the bias, from their start values on."
                                                   : "The scale, from its start value on.") +
                                   " The scale never goes above 100."});
    return rows;
}

std::vector<Row> MatchingPairsLossRows(const ::gui::MLNode& node, const TrainingConfiguration* compiled,
                                       const std::vector<::gui::MLNode>* nodes,
                                       const std::vector<::gui::NodeLink>* links) {
    const ::gui::MLNode* before = nodes && links ? PredictionSourceOf(node, *nodes, *links) : nullptr;
    if (!before || before->type != ::gui::NodeType::PairedEmbeddings)
        return {{"Form", "The Paired Embeddings' before it: none is wired yet."}};
    PairedEmbeddingsSettings settings;
    ReadPairedEmbeddings(before->parameters, settings);
    const bool softmax = settings.form == MatchingPairsForm::Softmax;
    std::vector<Row> rows{
        {"Computes", softmax ? "Each row picks its partner among the rows of its batch, from A to B and from B to A: the "
                               "mean of the two cross entropies."
                             : "Each row of A with each row of B on its own: matching, or not."},
        {"Form", std::string(softmax ? "Softmax" : "Sigmoid") + ", from " + before->name + " #" +
                     std::to_string(before->id) + ". Change it there."}};
    if (compiled && LossComparesPairs(compiled->loss_type) && compiled->batch_size > 1) {
        const std::string batch = std::to_string(compiled->batch_size);
        rows.push_back({"Batch", "Each row is compared with the " + std::to_string(compiled->batch_size - 1) +
                                     " other rows of its batch. A larger batch is a harder and better task; use the "
                                     "largest that fits the card."});
        char guess[32];
        std::snprintf(guess, sizeof(guess), "%.2f", std::log(static_cast<double>(compiled->batch_size)));
        if (softmax) rows.push_back({"Guessing", "A model that guesses has a loss of " + std::string(guess) + " (ln " +
                                                     batch + ")."});
    }
    rows.push_back({"Same item", std::string("Rows whose ") + kSameItemPart +
                                     " is the same are left out of each other's wrong answers."});
    return rows;
}

}  // namespace

std::vector<Row> WhatItDoes(const ::gui::MLNode& node, const TrainingConfiguration* compiled,
                            const std::vector<::gui::MLNode>* nodes, const std::vector<::gui::NodeLink>* links) {
    std::vector<Row> rows;
    if (::gui::IsPairedSpeechDataLoader(node)) return PairedPinRows(node, compiled, nodes, links);
    if (::gui::IsPairedSpeechDataInput(node)) {
        if (nodes && links) rows.push_back(PairedPartsRow(node, *nodes, *links));
        return rows;
    }
    if (node.type == ::gui::NodeType::GlobalAvgPool || node.type == ::gui::NodeType::GlobalMaxPool)
        return GlobalPoolRows(node, compiled);
    if (node.type == ::gui::NodeType::MelToAudio) return MelToAudioRows(node, compiled, nodes);
    if (node.type == ::gui::NodeType::ApplyMask) return ApplyMaskRows(node, nodes, links);
    if (IsSoundLossType(node.type)) return SoundLossRows(node);
    if (node.type == ::gui::NodeType::PairedEmbeddings) return PairedEmbeddingsRows(node, compiled);
    if (LossComparesPairs(node.type)) return MatchingPairsLossRows(node, compiled, nodes, links);
    if (node.type == ::gui::NodeType::BatchNorm) return SequenceBatchNormRows(node, compiled);
    if (rows = speaker_view::WhatItDoes(node, compiled); !rows.empty()) return rows;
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
    if (node.type == ::gui::NodeType::VoiceActivity) {
        AudioPreprocessingConfig read;
        if (!ReadVoiceActivityNode(node, read).empty()) return rows;  // the settings say what is wrong
        const AudioVoiceActivity& silence = *read.voice_activity;
        rows.push_back({"Computes",
                        "Every 10 ms, how far the power in 40 mel bands stands above the recording's own quietest tenth; a "
                        "frame above " + Plain(silence.spec.threshold) + " is sound. " +
                            (silence.trim == audio::SilenceTrim::All
                                 ? "All silence is taken out, and what is left is joined without a cross-fade."
                                 : "The silence before the first sound and after the last is taken out.") +
                            " The clip is cut from what is left."});
        rows.push_back({"Runs on", "The run's training device (CUDA, OpenCL or the ArrayFire CPU), once for every recording, "
                                   "into the prepared audio set."});
        rows.push_back({"Runs in", "Train, Validation, Test, Run Test and Local Debug: every recording is trimmed alike."});
        rows.push_back({"Matches", "The rule written out frame by frame in float64; no library computes it."});
        return rows;
    }
    if (node.type == ::gui::NodeType::EvenLevel) {
        AudioPreprocessingConfig read;
        if (!ReadEvenLevelNode(node, read).empty()) return rows;  // the settings say what is wrong
        const audio::LevelSpec& level = read.level->spec;
        rows.push_back({"Computes",
                        "One gain for each recording: what brings its root mean square to " + Plain(level.target_db) +
                            " dB, but no sample above " + Plain(level.peak_db) + " dB and no more than " +
                            Plain(level.most_gain_db) + " dB. The clip is cut from the result."});
        rows.push_back({"Runs on", "The run's training device (CUDA, OpenCL or the ArrayFire CPU), once for every recording, "
                                   "into the prepared audio set."});
        rows.push_back({"Runs in", "Train, Validation, Test, Run Test and Local Debug: every recording alike."});
        rows.push_back({"Matches", "torch's root mean square and peak, and torchaudio.functional.gain."});
        return rows;
    }
    if (node.type == ::gui::NodeType::Pitch) {
        AudioPitchConfig pitch;
        if (!ReadPitchNode(node, pitch).empty()) return rows;  // the settings say what is wrong
        rows.push_back({"Computes",
                        "How high the voice is at each frame of the Mel Spectrogram on the same pin, from " +
                            Plain(pitch.spec.f_min) + " to " + Plain(pitch.spec.f_max) +
                            " Hz (YIN, then the least-cost path through the clip's frames). It gives (ln Hz - mean) / std by " +
                            (pitch.per_speaker ? "each speaker's own mean and std" : "one mean and std of the whole set") +
                            ", and 0 where a frame has no pitch."});
        rows.push_back({"Fitted on", "The voiced frames of the Train recordings; kept with the checkpoint."});
        rows.push_back({"Runs on", "The run's training device (CUDA, OpenCL or the ArrayFire CPU), once for every recording, "
                                   "into the prepared audio set."});
        rows.push_back({"Runs in", "Train, Validation, Test and Run Test. Speak has no recording: there the model's own "
                                   "predicted pitch stands in."});
        rows.push_back({"Matches", "The same sums and the same path written out in float64, and tones of known pitch."});
        return rows;
    }
    if (node.type == ::gui::NodeType::AudioAugmentation) {
        AudioPreprocessingConfig read;
        if (!ReadAudioAugmentationNode(node, read).empty()) return rows;  // the settings say what is wrong
        AudioAugmentationSpec& spec = read.augmentation;
        if (compiled) {  // what its Noise and Rooms pins read
            spec.noise_dataset = compiled->audio_preprocessing.augmentation.noise_dataset;
            spec.rooms_dataset = compiled->audio_preprocessing.augmentation.rooms_dataset;
        }
        const bool held_out = spec.applies_to == AudioAppliesTo::AllParts;
        rows.push_back({"Computes", "Per clip, each step with its own probability: " + AudioAugmentationSummary(spec) +
                                        ". Drawn from the run's seed, the epoch and the clip: a resumed run draws "
                                        "the same." +
                                        (held_out ? " A Validation or Test clip has one draw for every epoch and run."
                                                  : "")});
        std::string where;
        if (spec.OnWaveforms())
            where = "the steps before the masks, in that order, on each batch's waveforms, before the feature node (the "
                    "prepared audio set keeps the recordings whole and the features are computed every batch)";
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
        if (compiled && compiled->audio_preprocessing.options.frame_values.Count() > 0 &&
            spec.freq_mask_probability > 0.0f && spec.freq_masks > 0)
            where += "; the extra values per frame are no bins, and only a time mask sets them to 0";
        if (where.empty()) where = "nothing: every probability is 0";
        rows.push_back({"Runs on", "The run's training device (CUDA, OpenCL or the ArrayFire CPU): " + where + "."});
        rows.push_back({"Runs in", held_out ? "Train, Validation, Test and Run Test. The per-bin Normalize statistics are "
                                              "fitted on the clips unchanged."
                                            : "Train only. Validation, Test, Run Test, Local Debug's sample and the "
                                              "per-bin Normalize statistics read every clip unchanged."});
        rows.push_back({"Matches", "torchaudio gain, add_noise (the noise added inside each clip's own samples; a "
                                   "silent clip is left as it is) and mask_along_axis; a room's echo is its "
                                   "fftconvolve with the response after its direct sound, added to the clip"});
        return rows;
    }
    if (!IsAudioFeatureNode(node.type)) return rows;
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
                       " of each clip's short-time Fourier transform: " + StftPart(spec) + "; " + ScalePart(feature) + ".";
            break;
        case AudioFeatureType::MelSpectrogram:
            computes = std::string(spec.power == 1.0f ? "The magnitude" : "The power") + " spectrum of each clip (" +
                       StftPart(spec) + ") folded into " + MelPart(spec, rate) + ", " + ScalePart(feature) + ".";
            break;
        case AudioFeatureType::KaldiFilterbank:
            computes = KaldiPart(feature.options, rate) + ".";
            break;
        case AudioFeatureType::Chroma:
            computes = "The power of each clip's short-time Fourier transform: " + StftPart(spec) + "; summed into " +
                       std::to_string(feature.options.chroma_classes) +
                       " pitch classes, the same note in every octave together" +
                       (feature.options.chroma_classes % 12 == 0 ? ", C first" : "") + ", A = 440 Hz moved by " +
                       Plain(feature.options.chroma_tuning) + " classes; each frame divided by its largest value.";
            break;
        default:
            computes = "A mel spectrogram (" + MelPart(spec, rate) + ", " +
                       (spec.scale == audio::FeatureScale::Log ? std::string("natural log") : ScalePart(feature)) +
                       "), then a type-2 orthonormal DCT keeping " + std::to_string(spec.n_mfcc) + " coefficients.";
            break;
    }
    if (!computes.empty() && computes.back() == '.') computes.pop_back();
    computes += DeltaPart(feature) + FrameValuesPart(feature.options.frame_values) + ".";
    if (feature.options.preemphasis != 0.0f)
        computes = "First " + Plain(feature.options.preemphasis) +
                   " of each sample before is taken off each sample of the clip (pre-emphasis). " + computes;
    rows.push_back({"Computes", computes});
    std::string gives = "[frames x " + std::to_string(AudioFeatureBins(feature)) + "] per clip" +
                        (AudioFeatureBins(feature) == AudioFeatureBaseBins(feature) ? std::string()
                                                                                    : ": " + ValuesPart(feature)) +
                        ", each clip's own frames (0 after them, its length carried with the batch).";
    if (same_node) {
        const int64_t frames = AudioFeatureFrames(feature, rate, compiled->audio_preprocessing.clip_samples);
        gives += compiled->audio_preprocessing.clip_mode == AudioClipMode::Whole
                     ? " Whole clips: up to " + std::to_string(frames) + " frames."
                     : " " + Seconds(static_cast<double>(compiled->audio_preprocessing.clip_samples) / rate) +
                           " s clips: " + std::to_string(frames) + " frames.";
    }
    rows.push_back({"Gives", gives});
    // Where the prepared audio set computes them (prepared_audio_set.h):
    // once, or per batch from the whole recordings for a Random window or an
    // Audio Augmentation's gain, noise or echo.
    std::string when = "once when training starts, kept in the project's prepared audio set (on every batch with "
                       "Random (Train) or an Audio Augmentation's gain, noise or echo)";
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
    if (feature.feature_type == AudioFeatureType::KaldiFilterbank || feature.feature_type == AudioFeatureType::Chroma) {
        rows.push_back({"Matches", feature.feature_type == AudioFeatureType::Chroma
                                       ? "librosa chroma_stft with the tuning given, clip by clip"
                                       : "torchaudio compliance.kaldi.fbank without dither, clip by clip"});
        return rows;
    }
    const AudioFeatureOptions& options = feature.options;
    std::string more;
    if (feature.deltas != AudioDeltas::None) more += "; the deltas torchaudio compute_deltas on each clip's own frames";
    if (options.preemphasis != 0.0f) more += "; the pre-emphasis torchaudio's";
    if (options.pcen) more += "; PCEN librosa's, its average started at the clip's first frame";
    if (options.frame_values.Count() > 0) more += "; the extra values librosa's, on this node's frames";
    rows.push_back({"Matches",
                    std::string(feature.feature_type == AudioFeatureType::Spectrogram      ? "torchaudio Spectrogram"
                                : feature.feature_type == AudioFeatureType::MelSpectrogram ? "torchaudio MelSpectrogram"
                                                                                           : "torchaudio MFCC") +
                        (feature.feature_type == AudioFeatureType::MFCC
                             ? ", clip by clip"
                         : options.pcen ? ", clip by clip"
                                        : " and its scale (AmplitudeToDB or the natural log), clip by clip") +
                        more});
    return rows;
}

// --- Paired speech ------------------------------------------------------

namespace {

const char* const kCategory = "paired_speech";

std::string ParamOr(const Parameters& params, const char* key, const std::string& fallback) {
    const auto it = params.find(key);
    return it == params.end() ? fallback : it->second;
}

// A cell for a picker or a table: one line, cut to `most` characters (bytes
// of a UTF-8 lead kept whole).
std::string Short(const std::string& cell, size_t most) {
    std::string line = cell;
    std::replace(line.begin(), line.end(), '\n', ' ');
    if (line.size() <= most) return line;
    size_t cut = most;
    while (cut > 0 && (static_cast<unsigned char>(line[cut]) & 0xC0) == 0x80) --cut;
    return line.substr(0, cut) + "...";
}

std::string Tenths(double seconds) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", seconds);
    return text;
}

std::string Quoted(const std::string& text) { return "'" + text + "'"; }

std::string Join(const std::vector<std::string>& parts, const char* between) {
    std::string text;
    for (const auto& part : parts) text += (text.empty() ? "" : between) + part;
    return text;
}

const char* RoleLabel(PairedSpeechRole role) {
    switch (role) {
        case PairedSpeechRole::Audio: return "Audio";
        case PairedSpeechRole::Text: return "Text";
        case PairedSpeechRole::Speaker: return "Speaker";
        case PairedSpeechRole::Durations: return "Durations column";
        case PairedSpeechRole::Group: return "Group";
    }
    return "";
}

const std::string& Picked(const PairedSpeechSettings& s, PairedSpeechRole role) {
    switch (role) {
        case PairedSpeechRole::Audio: return s.audio_column;
        case PairedSpeechRole::Text: return s.text_column;
        case PairedSpeechRole::Speaker: return s.speaker_column;
        case PairedSpeechRole::Durations: return s.durations_column;
        case PairedSpeechRole::Group: break;
    }
    return s.group_column;
}

// The usable rows' texts as the fit reads them.
std::vector<std::string> UsableTexts(const AudioManifest& manifest, bool lowercase) {
    std::vector<std::string> texts;
    for (const auto& row : manifest.rows)
        if (row.Usable()) texts.push_back(NormalizeSpeechText(row.text, lowercase));
    return texts;
}

// The characters of `texts` (one code point each).
std::set<std::string> CharactersOf(const std::vector<std::string>& texts) {
    std::set<std::string> characters;
    for (const auto& text : texts) {
        for (size_t i = 0; i < text.size();) {
            size_t n = 1;
            while (i + n < text.size() && (static_cast<unsigned char>(text[i + n]) & 0xC0) == 0x80) ++n;
            characters.insert(text.substr(i, n));
            i += n;
        }
    }
    return characters;
}

}  // namespace

bool IsPairedSpeech(const Parameters& params) { return ParamOr(params, "file_category", "") == kCategory; }

PairedSpeechSettings ReadPairedSpeechSettings(const Parameters& params) {
    PairedSpeechSettings s;
    s.audio_column = ParamOr(params, "audio_filename_col", "");
    s.text_column = ParamOr(params, "audio_text_col", "");
    s.speaker_column = ParamOr(params, "audio_speaker_col", "");
    s.group_column = ParamOr(params, "audio_group_col", "");
    s.durations_column = ParamOr(params, "audio_durations_col", "");
    ReadAudioDurationsMode(ParamOr(params, "audio_durations", "align"), s.durations);
    ReadAudioDurationsUnit(ParamOr(params, "audio_durations_unit", "mel_frames"), s.durations_count.unit);
    const auto whole = [&params](const char* key, int& value) {  // one that is not a number keeps the default
        const std::string text = ParamOr(params, key, "");
        const bool digits = !text.empty() && text.size() <= 7 && text.find_first_not_of("0123456789") == std::string::npos;
        if (digits && std::stoi(text) > 0) value = std::stoi(text);
    };
    whole("audio_durations_hop", s.durations_count.hop);
    whole("audio_durations_rate", s.durations_count.rate);
    s.lowercase = ParamOr(params, "audio_lowercase", "true") != "false";
    const std::string delimiter = ParamOr(params, "delimiter", "");
    s.delimiter = delimiter == "\\t" ? '\t' : delimiter.empty() ? '\0' : delimiter[0];
    s.has_header = ParamOr(params, "has_header", "true") != "false";
    const auto quote = params.find("quote_char");
    if (quote != params.end()) s.quote = quote->second.empty() ? '\0' : quote->second[0];
    return s;
}

void WritePairedSpeechSettings(const PairedSpeechSettings& s, Parameters& params) {
    params["file_category"] = kCategory;
    params["audio_filename_col"] = s.audio_column;
    params["audio_text_col"] = s.text_column;
    params["audio_speaker_col"] = s.speaker_column;
    params["audio_group_col"] = s.group_column;
    params["audio_durations"] = AudioDurationsModeWord(s.durations);
    params["audio_durations_col"] = s.durations_column;
    const bool frames = s.durations_count.unit == AudioDurationsUnit::Frames;
    params["audio_durations_unit"] = AudioDurationsUnitWord(s.durations_count.unit);
    params["audio_durations_hop"] = frames ? std::to_string(s.durations_count.hop) : std::string();
    params["audio_durations_rate"] = frames ? std::to_string(s.durations_count.rate) : std::string();
    params["audio_lowercase"] = s.lowercase ? "true" : "false";
    params["delimiter"] = s.delimiter == '\0' ? std::string() : std::string(1, s.delimiter);
    params["has_header"] = s.has_header ? "true" : "false";
    params["quote_char"] = s.quote == '\0' ? std::string() : std::string(1, s.quote);
    // Read whole: a sentence is never cut to a length.
    params["audio_clip_mode"] = AudioClipModeWord(AudioClipMode::Whole);
}

const std::vector<std::string>& PairedSpeechOnlyKeys() {
    static const std::vector<std::string> keys = {"audio_text_col", "audio_speaker_col", "audio_durations",
                                                  "audio_durations_col", "audio_durations_unit", "audio_durations_hop",
                                                  "audio_durations_rate", "audio_lowercase"};
    return keys;
}

int PairedDelimiterIndex(char delimiter) {
    switch (delimiter) {
        case ',': return 1;
        case '\t': return 2;
        case ';': return 3;
        case '|': return 4;
        default: return 0;
    }
}

char PairedDelimiterAt(int index) {
    static const char kDelimiters[] = {'\0', ',', '\t', ';', '|'};
    return index >= 0 && index < 5 ? kDelimiters[index] : '\0';
}

std::vector<PairedColumnRow> PairedColumnRows(const PairedSpeechHead& head, const PairedSpeechSettings& settings) {
    std::vector<PairedColumnRow> rows;
    const bool header = settings.has_header;
    const auto first_cell = [&](size_t column) -> std::string {
        if (head.rows.empty() || column >= head.rows.front().size()) return {};
        return head.rows.front()[column];
    };
    for (const PairedSpeechRole role : {PairedSpeechRole::Audio, PairedSpeechRole::Text, PairedSpeechRole::Speaker,
                                        PairedSpeechRole::Group, PairedSpeechRole::Durations}) {
        PairedColumnRow row;
        row.role = role;
        row.label = RoleLabel(role);
        const bool by_name = role != PairedSpeechRole::Group;
        row.choices.push_back({"", by_name ? "Find by name" : "None"});
        for (size_t c = 0; c < head.columns.size(); ++c) {
            const std::string cell = first_cell(c);
            row.choices.push_back({head.columns[c], header || cell.empty() ? head.columns[c]
                                                                            : head.columns[c] + kDot + Short(cell, 32)});
        }
        const std::string& picked = Picked(settings, role);
        const int found = FindPairedSpeechColumn(head.columns, role, picked);
        const auto first_row = [&](int column) {
            const std::string cell = first_cell(static_cast<size_t>(column));
            return header || cell.empty() ? std::string() : "first row: " + Quoted(Short(cell, 48));
        };
        if (!picked.empty()) {
            row.shown = picked;
            if (head.error.empty() && found < 0) {
                row.note = Quoted(picked) + " is not a column of this file.";
                row.tone = Tone::Error;
            } else if (found >= 0) {
                row.note = first_row(found);
            }
        } else if (found >= 0) {
            row.shown = head.columns[static_cast<size_t>(found)] + " (by its name)";
            const bool named = !PairedSpeechColumnNames(role).empty() &&
                               std::any_of(PairedSpeechColumnNames(role).begin(), PairedSpeechColumnNames(role).end(),
                                           [&](const std::string& n) {
                                               std::string lower = head.columns[static_cast<size_t>(found)];
                                               std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
                                                   return static_cast<char>(std::tolower(c));
                                               });
                                               return lower == n;
                                           });
            if (!named) row.shown = head.columns[static_cast<size_t>(found)] + " (the first column)";
            row.note = first_row(found);
            row.tone = Tone::Ok;
        } else {
            row.shown = by_name ? "Find by name" : "None";
            if (!head.error.empty()) {
                // The file's own error says why.
            } else if (role == PairedSpeechRole::Text) {
                row.note = header ? "No column is named text, transcript, transcription, normalized_text or sentence: "
                                    "pick the column of the transcripts."
                                  : "Without a header, pick the column of the transcripts.";
                row.tone = Tone::Warning;
            } else if (role == PairedSpeechRole::Durations) {
                row.note = "No column is named durations: pick the column of the durations, or let the Engine align.";
                row.tone = Tone::Warning;
            } else if (role == PairedSpeechRole::Speaker) {
                row.note = "None: every recording is read as one voice.";
            } else if (role == PairedSpeechRole::Group) {
                row.note = "Optional: rows of one group stay in one part of the split.";
            }
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

size_t PairedLjSpeechColumns(const PairedSpeechHead& head, const PairedSpeechSettings& settings) {
    if (!head.error.empty() || (settings.delimiter == '|' && !settings.has_header)) return 0;
    // Its first line split at every pipe (its quotes are text): an id without
    // spaces, then the text (and the normalized text), no header naming them.
    // Its commas can outnumber its pipes, so the line's own delimiter is not asked.
    std::vector<std::string> cells(1);
    for (const char c : head.first_line) {
        if (c == '|') cells.emplace_back();
        else cells.back() += c;
    }
    if (cells.size() < 2 || cells.size() > 3) return 0;
    if (cells.front().empty() || cells.front().find_first_of(" \t") != std::string::npos) return 0;
    if (FindPairedSpeechColumn(cells, PairedSpeechRole::Text, {}) >= 0) return 0;
    return cells.size();
}

std::string PairedLjSpeechHint(const PairedSpeechHead& head, const PairedSpeechSettings& settings) {
    const size_t columns = PairedLjSpeechColumns(head, settings);
    if (columns == 0) return {};
    return "This looks like LJSpeech's metadata.csv: cells split by |, no header line, quotes as ordinary text, and the "
           "text in column " + std::to_string(columns) + ". Use these settings to read it so.";
}

PairedSpeechSettings WithLjSpeechSettings(PairedSpeechSettings settings, size_t columns) {
    settings.delimiter = '|';
    settings.has_header = false;
    settings.quote = '\0';
    settings.audio_column = "column 1";
    settings.text_column = "column " + std::to_string(columns < 2 ? 2 : columns);
    settings.speaker_column.clear();
    return settings;
}

std::string PairedDurationsText(const PairedSpeechSettings& settings) {
    if (settings.durations == AudioDurationsMode::Align)
        return "Align: a Monotonic Alignment node in the graph finds each character's frames while training; "
               "nothing is read from the file, and the Data Loader's durations pin gives nothing in this mode.";
    const std::string column = settings.durations_column.empty() ? "durations" : settings.durations_column;
    const std::string within = std::to_string(kSpeechDurationsTolerance) + ".";
    const std::string converted = " The Engine converts them to this Mel's frames; a row must add up to its recording, "
                                  "within " + within;
    switch (settings.durations_count.unit) {
        case AudioDurationsUnit::Frames:
            return "Column " + Quoted(column) + ": one whole number per character, counted at another hop or sample "
                   "rate." + converted;
        case AudioDurationsUnit::Seconds:
            return "Column " + Quoted(column) + ": one number per character, such as 0.081. Use 3 decimals or more: with "
                   "2, long recordings add up too far off." + converted;
        case AudioDurationsUnit::Milliseconds:
            return "Column " + Quoted(column) + ": one number per character, such as 81." + converted;
        case AudioDurationsUnit::MelFrames: break;
    }
    return "Column " + Quoted(column) + ": one whole number of Mel frames per character, separated by spaces; a row's "
           "numbers must add up to its recording's Mel frames, within " + within;
}

std::string FrameLengthText(int hop, int rate) {
    if (hop < 1 || rate < 1) return "-";
    char text[48];
    std::snprintf(text, sizeof(text), "%.2f ms", 1000.0 * hop / rate);
    return text;
}

PairedOutputPinsView PairedOutputPins(const PairedSpeechSettings& settings, const std::vector<std::string>* loaders) {
    PairedOutputPinsView view;
    const bool align = settings.durations == AudioDurationsMode::Align;
    // The pins' order is the node's (gui::kPairedSpeechFieldPins); the words are M2's card.
    for (const char* name : ::gui::kPairedSpeechFieldPins) {
        PairedPin pin;
        pin.name = name;
        pin.lengths = pin.name != kSpeechSpeakerField;
        if (pin.name == kSpeechTextField) {
            pin.contract = "Int64 [batch, tokens] + lengths";
        } else if (pin.name == kSpeechSpeakerField) {
            pin.contract = "Int64 [batch]";
        } else if (pin.name == kSpeechAudioField) {
            pin.contract = "Float32 [batch, frames, bins] + lengths, from the Mel node after it";
        } else {
            pin.contract = std::string("Int32 [batch, tokens]") + kDot +
                           (align ? "nothing in Align mode" : "from the column");
            if (align) {
                pin.tone = PinLabelTone::Disabled;
                pin.hover_note = "Align: a Monotonic Alignment node in the graph finds each character's frames while "
                                 "training; this pin gives nothing in this mode.";
            } else {
                pin.hover_note = "From the column " +
                                 Quoted(settings.durations_column.empty() ? "durations" : settings.durations_column) +
                                 ".";
            }
        }
        pin.line = pin.name + kDot + pin.contract;
        view.pins.push_back(std::move(pin));
    }
    if (loaders && !loaders->empty()) {
        std::string names;
        for (size_t i = 0; i < loaders->size(); ++i)
            names += (i == 0 ? "" : i + 1 == loaders->size() ? " and " : ", ") + Quoted((*loaders)[i]);
        view.where = "On the right edge of " + names +
                     (loaders->size() == 1 ? ", the Data Loader" : ", the Data Loaders") + " this set reaches, in this order.";
    } else {
        view.where = "On the right edge of the Data Loader this set reaches (through a Data Split, or linked "
                     "straight), in this order.";
        if (loaders) view.where += " None is linked yet.";
    }
    return view;
}

Row PairedPartsRow(const ::gui::MLNode& data_input, const std::vector<::gui::MLNode>& nodes,
                   const std::vector<::gui::NodeLink>& links) {
    const auto named = [](const ::gui::MLNode* node) {
        return Quoted(node->name) + " (#" + std::to_string(node->id) + ")";
    };
    std::vector<std::string> giving, plain;
    for (const ::gui::MLNode* loader : ::gui::DataLoadersOf(data_input, nodes, links))
        (::gui::IsPairedSpeechDataLoader(*loader) ? giving : plain).push_back(named(loader));
    const auto joined = [](const std::vector<std::string>& names) {
        std::string text;
        for (size_t i = 0; i < names.size(); ++i)
            text += (i == 0 ? "" : i + 1 == names.size() ? " and " : ", ") + names[i];
        return text;
    };
    std::string value;
    if (!giving.empty()) value = "text, speaker, audio and durations leave by " + joined(giving);
    for (const auto& name : plain)
        value += (value.empty() ? "" : "; ") + name + " gives Data and Labels: unwire them, and it gives the four parts";
    if (value.empty())
        value = "text, speaker, audio and durations leave by the Data Loader it reaches: none is linked yet; link a "
                "Data Split, then a Data Loader";
    return {"Parts", value};
}

std::vector<CanvasPinLabel> CanvasPinLabels(const ::gui::MLNode& node, const std::vector<::gui::MLNode>& nodes,
                                            const std::vector<::gui::NodeLink>& links) {
    std::vector<CanvasPinLabel> labels;
    if (node.type != ::gui::NodeType::DataLoader) return labels;
    if (!::gui::IsPairedSpeechDataLoader(node)) {
        for (const auto& output : node.outputs) labels.push_back({output.name, PinLabelTone::Text, {}});
        return labels;
    }
    // The durations' tone and note are the source's setting: none upstream,
    // plain, and the hover says where the setting is.
    const ::gui::MLNode* source = ::gui::PairedSpeechSourceOf(node, nodes, links);
    const PairedOutputPinsView view =
        PairedOutputPins(ReadPairedSpeechSettings(source ? source->parameters : std::map<std::string, std::string>{}));
    for (const auto& output : node.outputs) {
        CanvasPinLabel label;
        label.text = output.name;
        for (const PairedPin& pin : view.pins) {
            if (pin.name != output.name) continue;
            label.tone = source ? pin.tone : PinLabelTone::Text;
            label.hover_note = source || pin.name != kSpeechDurationsField
                                   ? pin.hover_note
                                   : "Where the durations come from is the paired speech Data Input's setting; none "
                                     "reaches this Data Loader";
        }
        labels.push_back(std::move(label));
    }
    return labels;
}

std::vector<Row> PairedPinRows(const ::gui::MLNode& node, const TrainingConfiguration* compiled,
                               const std::vector<::gui::MLNode>* nodes, const std::vector<::gui::NodeLink>* links) {
    std::vector<Row> rows;
    // What the compiled graph says holds for the node that carries its parts only.
    const bool known = compiled && compiled->HasFields() && compiled->field_node_id == node.id;
    const auto reaching = known ? FieldsReachingLayers(*compiled) : std::vector<std::vector<size_t>>{};
    const auto named = [&](int id) {
        if (nodes)
            for (const auto& n : *nodes)
                if (n.id == id) return n.name + " (#" + std::to_string(id) + ")";
        return "#" + std::to_string(id);
    };
    const auto joined = [](const std::vector<std::string>& names) {
        std::string text;
        for (size_t i = 0; i < names.size(); ++i)
            text += (i == 0 ? "" : i + 1 == names.size() ? " and " : ", ") + names[i];
        return text;
    };
    // The contracts follow the settings of the paired speech Data Input
    // upstream; without the canvas, or with none upstream, the defaults.
    const ::gui::MLNode* source = nodes && links ? ::gui::PairedSpeechSourceOf(node, *nodes, *links) : nullptr;
    const PairedSpeechSettings settings =
        ReadPairedSpeechSettings(source ? source->parameters : std::map<std::string, std::string>{});
    for (const PairedPin& pin : PairedOutputPins(settings).pins) {
        std::string value = pin.contract;
        int pin_id = -1;
        for (const auto& output : node.outputs)
            if (output.name == pin.name) pin_id = output.id;
        // What the pin is wired to, from the canvas (not said without it).
        std::vector<std::string> wired_to;
        if (links)
            for (const auto& link : *links)
                if (pin_id >= 0 && link.from_pin == pin_id) wired_to.push_back(named(link.to_node));
        if (links) value += kDot + (wired_to.empty() ? std::string("not wired") : "wired to " + joined(wired_to));
        const bool may_be_read = !links || !wired_to.empty();

        const CompiledFieldPin* field = nullptr;
        size_t index = 0;
        if (known)
            for (size_t f = 0; f < compiled->fields.size(); ++f)
                if (compiled->fields[f].name == pin.name) {
                    field = &compiled->fields[f];
                    index = f;
                }
        if (!field) {
            if (pin.lengths && may_be_read) value += kDot + std::string("its lengths: known when the graph compiles");
        } else if (field->role == FieldRole::Target) {
            value += kDot + std::string("feeds the loss's targets");
        } else if (field->role == FieldRole::Unwired) {
            if (!wired_to.empty()) value += kDot + std::string("not read by the model");
        } else if (pin.lengths) {
            // Each layer the pin's padded rows reach and that masks by them.
            std::vector<std::string> readers;
            for (size_t i = 0; i < reaching.size(); ++i)
                if (std::find(reaching[i].begin(), reaching[i].end(), index) != reaching[i].end() &&
                    ReadsSequenceLengths(*compiled, i))
                    readers.push_back(compiled->layers[i].name + " (#" + std::to_string(compiled->layers[i].node_id) +
                                      ")");
            value += kDot + (readers.empty() ? "its lengths read by no layer: the padding after each row's " +
                                                   std::string(pin.name == kSpeechAudioField ? "frames" : "text") +
                                                   " is read as values"
                                             : "its lengths read by " + joined(readers));
        }
        rows.push_back({pin.name, value});
    }
    return rows;
}

PairedLoadedSet PairedSettingsOf(const DataRegistry::AudioDatasetEntry& entry) {
    PairedLoadedSet loaded;
    loaded.file = PathText(entry.csv_path);
    loaded.sample_rate = entry.target_sr;
    auto& s = loaded.settings;
    s.audio_column = entry.filename_col;
    s.text_column = entry.text_col;
    s.speaker_column = entry.speaker_col;
    s.group_column = entry.group_col;
    s.durations_column = entry.durations_col;
    s.durations = entry.durations_mode;
    s.durations_count = entry.durations_count;
    s.lowercase = entry.lowercase;
    s.delimiter = entry.delimiter;
    s.has_header = entry.has_header;
    s.quote = entry.quote;
    return loaded;
}

std::string PairedReadAgainText(const PairedLoadedSet& loaded, const PairedLoadedSet& now) {
    const auto& a = loaded.settings;
    const auto& b = now.settings;
    const bool same_file =
        PathFromText(loaded.file).lexically_normal() == PathFromText(now.file).lexically_normal();
    const bool same_durations =
        a.durations == b.durations && (a.durations != AudioDurationsMode::Column ||
                                         (a.durations_column == b.durations_column &&
                                          a.durations_count == b.durations_count));
    const bool same = same_file && loaded.sample_rate == now.sample_rate && a.audio_column == b.audio_column &&
                      a.text_column == b.text_column && a.speaker_column == b.speaker_column &&
                      a.group_column == b.group_column && same_durations && a.lowercase == b.lowercase &&
                      a.delimiter == b.delimiter && a.has_header == b.has_header && a.quote == b.quote;
    return same ? std::string() : std::string(kPairedReadAgain);
}

PairedChecks MakePairedChecks(const AudioManifest& manifest, const PairedSpeechSettings& settings) {
    PairedChecks checks;
    using P = PairedSpeechProblem;
    std::map<P, size_t> count;
    std::map<P, std::string> example;
    size_t usable = 0;
    for (const auto& row : manifest.rows) {
        const P problem = PairedSpeechProblemOf(row.unusable);
        if (problem == P::None) {
            ++usable;
            continue;
        }
        if (count[problem]++ == 0) example[problem] = row.path + ": " + row.WhyLeftOut();
    }
    checks.headline = "Checked: " + std::to_string(usable) + " of " + std::to_string(manifest.rows.size()) +
                      (manifest.rows.size() == 1 ? " row usable" : " rows usable");
    const auto add = [&](const char* label, P problem) {
        const size_t n = count.count(problem) ? count.at(problem) : 0;
        checks.rows.push_back({label, std::to_string(n), n > 0 ? example.at(problem) : std::string(),
                               n > 0 ? Tone::Warning : Tone::Ok});
    };
    checks.rows.push_back({"Rows", std::to_string(manifest.rows.size()), "", Tone::Plain});
    checks.rows.push_back({"Usable", std::to_string(usable), "", usable > 0 ? Tone::Ok : Tone::Error});
    add("Missing or unreadable audio", P::Audio);
    add("Empty text", P::EmptyText);
    add("Rows that cannot be read", P::Unreadable);
    if (!settings.speaker_column.empty() || count.count(P::NoSpeaker)) add("No speaker", P::NoSpeaker);
    if (!settings.group_column.empty()) add("No group", P::NoGroup);
    if (settings.durations == AudioDurationsMode::Column) add("Durations that cannot be read", P::Durations);
    else checks.rows.push_back({"Durations", "aligned in the Engine; none read", "", Tone::Plain});
    if (count.count(P::ListedAgain)) add("Listed again", P::ListedAgain);
    checks.note = "A row that fails a check is left out, and the run says how many. Audit names the first five with "
                  "their line numbers; the Console's Debug messages name every one.";
    return checks;
}

std::string PairedFactsText(const AudioManifest& manifest, int sample_rate) {
    size_t usable = 0;
    double seconds = 0.0;
    std::set<std::string> speakers;
    for (const auto& row : manifest.rows) {
        if (!row.Usable()) continue;
        ++usable;
        seconds += row.Seconds();
        if (!row.speaker.empty()) speakers.insert(row.speaker);
    }
    std::string text = Count(usable, "utterance", "utterances");
    if (!speakers.empty()) text += kDot + Count(speakers.size(), "speaker", "speakers");
    text += kDot + Tenths(seconds) + " s of audio";
    if (sample_rate > 0) text += kDot + std::to_string(sample_rate) + " Hz mono";
    return text;
}

std::string PairedVocabularyText(const AudioManifest& manifest, bool lowercase) {
    const std::vector<std::string> texts = UsableTexts(manifest, lowercase);
    if (texts.empty()) return "No usable text";
    size_t shortest = static_cast<size_t>(-1), longest = 0;
    for (const auto& text : texts) {
        const size_t n = SpeechCharacterCount(text);
        shortest = (std::min)(shortest, n);
        longest = (std::max)(longest, n);
    }
    return Count(CharactersOf(texts).size(), "character", "characters") + ", plus padding, unknown, start and end" +
           kDot + "texts of " + std::to_string(shortest) + " to " + std::to_string(longest) + " characters" + kDot +
           "fitted on the Train rows when training starts";
}

std::string PairedCharactersText(const AudioManifest& manifest, bool lowercase) {
    const std::vector<size_t> usable = manifest.UsableRows();
    if (usable.empty()) return {};
    // The fit's own order (by count, then by bytes), over every usable row.
    const CharacterVocabulary vocabulary = CharacterVocabularyOf(FitCharacterVocabulary(manifest, usable, lowercase, "Data Input"));
    std::vector<std::string> shown;
    for (size_t i = 4; i < vocabulary.tokens.size(); ++i)
        shown.push_back(vocabulary.tokens[i] == " " ? "space" : vocabulary.tokens[i]);
    return "By count: " + Join(shown, " ");
}

std::vector<SpeakerChip> PairedSpeakers(const AudioManifest& manifest) {
    std::map<std::string, std::pair<size_t, double>> of;
    for (const auto& row : manifest.rows) {
        if (!row.Usable() || row.speaker.empty()) continue;
        auto& [rows, seconds] = of[row.speaker];
        ++rows;
        seconds += row.Seconds();
    }
    std::vector<std::string> names;
    for (const auto& [name, unused] : of) names.push_back(name);
    SortClassNames(names);
    std::vector<SpeakerChip> chips;
    for (const auto& name : names) {
        const auto& [rows, seconds] = of.at(name);
        chips.push_back({name, std::to_string(rows) + kDot + Tenths(seconds) + " s"});
    }
    return chips;
}

std::string PairedSpeakersNote(size_t speakers) {
    if (speakers == 0) return "No speaker column: every recording is read as one voice.";
    // No count: how many of them Train holds is the split's (the parts say it).
    return "When training starts, each speaker of the Train rows gets an id, from 0 in this order; a speaker only in "
           "Validation or Test has none.";
}

std::string PairedPartsText(const AudioManifest& manifest, const SampleSplitSettings& split, bool lowercase) {
    const std::vector<size_t> usable = manifest.UsableRows();
    if (usable.empty()) return {};
    const SampleSplitParts parts = SplitSamples(usable, manifest.Labels(), split, manifest.Groups());
    const auto speakers_of = [&](const std::vector<size_t>& rows) {
        std::set<std::string> names;
        for (const size_t r : rows)
            if (!manifest.rows[r].speaker.empty()) names.insert(manifest.rows[r].speaker);
        return names;
    };
    const auto characters_of = [&](const std::vector<size_t>& rows) {
        std::vector<std::string> texts;
        for (const size_t r : rows) texts.push_back(NormalizeSpeechText(manifest.rows[r].text, lowercase));
        return CharactersOf(texts);
    };
    const auto train_speakers = speakers_of(parts.train);
    const auto train_characters = characters_of(parts.train);
    std::vector<std::string> counts, unseen;
    bool unknown_characters = false;
    const std::pair<const char*, const std::vector<size_t>*> named[] = {
        {"Train", &parts.train}, {"Validation", &parts.val}, {"Test", &parts.test}};
    for (const auto& [name, rows] : named) {
        const auto speakers = speakers_of(*rows);
        std::string part = std::string(name) + " " + Count(rows->size(), "row", "rows");
        if (!speakers.empty()) part += ", " + Count(speakers.size(), "speaker", "speakers");
        counts.push_back(part);
        if (rows == &parts.train) continue;
        size_t new_speakers = 0, new_characters = 0;
        for (const auto& speaker : speakers) new_speakers += train_speakers.count(speaker) ? 0 : 1;
        for (const auto& character : characters_of(*rows)) new_characters += train_characters.count(character) ? 0 : 1;
        std::vector<std::string> what;
        if (new_speakers > 0) what.push_back(Count(new_speakers, "speaker", "speakers"));
        if (new_characters > 0) what.push_back(Count(new_characters, "character", "characters"));
        unknown_characters = unknown_characters || new_characters > 0;
        if (!what.empty()) unseen.push_back(std::string(name) + " has " + Join(what, " and ") + " the Train rows do not have");
    }
    std::string text = Join(counts, kDot);
    if (!unseen.empty()) text += "\n" + Join(unseen, "; ") + ".";
    if (unknown_characters) text += " A character the Train rows do not have is read as unknown.";
    return text;
}

MelTargets PairedMelTargets(FeatureAfterInput found, const AudioPreprocessingConfig& feature, const AudioManifest* manifest,
                            int sample_rate) {
    MelTargets mel;
    if (found == FeatureAfterInput::None || found == FeatureAfterInput::Recordings) {
        mel.warning = "No Mel Spectrogram after this input: a speech model's targets are the Mel frames of each recording.";
        return mel;
    }
    if (found == FeatureAfterInput::Invalid) {
        mel.warning = "The feature node after this input has settings that are not valid: open it.";
        return mel;
    }
    // "Made by the Mel Spectrogram node · 40 mel bins, n_fft 256, hop 64, dB"
    std::string facts_text = FeatureFacts(feature);
    facts_text.replace(facts_text.find(kDot), 0, " node");
    mel.made_by = "Made by the " + facts_text;
    if (feature.feature_type != AudioFeatureType::MelSpectrogram)
        mel.warning = std::string("The feature node after this input is ") + NodeName(feature.feature_type) +
                      "; a speech model's targets are Mel frames.";
    SetFacts facts;
    facts.sample_rate = sample_rate;
    if (manifest)
        for (const auto& row : manifest->rows)
            if (row.Usable()) facts.seconds.push_back(row.Seconds());
    mel.frames = MakeClipView(AudioClipMode::Whole, 0.0, sample_rate, manifest ? &facts : nullptr, &feature).frame_text;
    return mel;
}

PairedDurationsView MakePairedDurationsView(const AudioManifest& manifest, const PairedSpeechSettings& settings,
                                            FeatureAfterInput found, const AudioPreprocessingConfig& feature,
                                            int sample_rate, size_t count) {
    PairedDurationsView view;
    if (settings.durations != AudioDurationsMode::Column) return view;
    const std::string label = "Durations add up to the recording";
    if (found == FeatureAfterInput::None || found == FeatureAfterInput::Invalid || !feature.has_feature_node ||
        sample_rate <= 0) {
        view.checks.push_back({label, "known with a Mel Spectrogram after this input", "", Tone::Plain});
        return view;
    }
    // Each recording's frames as the prepared set has them.
    const int hop = AudioFeatureHop(feature, sample_rate);
    const int64_t least = AudioFeatureLeastSamples(feature, sample_rate);
    const std::vector<size_t> rows = manifest.UsableRows();
    std::vector<int64_t> frames;
    frames.reserve(rows.size());
    for (const size_t row : rows)
        frames.push_back(AudioFeatureFrames(
            feature, sample_rate, std::max(RecordingSamples(manifest.rows[row], sample_rate), least)));
    const AudioDurationsCount& counted = settings.durations_count;
    const SpeechDurationsCheck check = CheckSpeechDurations(manifest, rows, frames, counted, hop, sample_rate);
    const auto off_text = [&manifest](const SpeechDurationsCheck::Off& off) {
        return "Line " + std::to_string(manifest.rows[off.row].line) + " adds up to " +
               Count(static_cast<size_t>(off.sum), "frame", "frames") + " for a recording of " + std::to_string(off.frames);
    };
    const size_t off = check.off.size();
    view.checks.push_back({label, std::to_string(check.checked - off) + " of " + std::to_string(check.checked),
                           off > 0 ? off_text(check.off.front()) : std::string(), off > 0 ? Tone::Error : Tone::Ok});
    view.checks.push_back({"Of those, moved by 1 or 2 frames to fit", std::to_string(check.moved), "", Tone::Plain});
    view.checks.push_back({"Characters left with 0 frames", std::to_string(check.emptied), "", Tone::Plain});
    if (off > 0) {
        view.refused = Count(off, "recording is", "recordings are") + " more than " +
                       std::to_string(kSpeechDurationsTolerance) + " frames off, so training will not start. " +
                       off_text(check.off.front()) + ".";
        view.suggested = SuggestSpeechDurationsCount(manifest, rows, frames, hop, sample_rate);
        if (view.suggested) {
            const std::string counted_hop = std::to_string(view.suggested->hop),
                              rate = std::to_string(view.suggested->rate);
            view.hint = "Every row adds up at " + counted_hop + " samples and " + rate + " Hz (" +
                        FrameLengthText(view.suggested->hop, view.suggested->rate) + " a frame).";
            view.use_hint = "Use " + counted_hop + " at " + rate;
        }
    }

    view.rows.columns = {"text", "in the file", "Mel frames", "sum / recording"};
    for (size_t i = 0; i < rows.size() && view.rows.rows.size() < count; ++i) {
        const AudioManifestRow& row = manifest.rows[rows[i]];
        const std::vector<int32_t> converted =
            SpeechDurationsToMelFrames(row.durations, counted, hop, sample_rate);
        const int64_t sum = std::accumulate(converted.begin(), converted.end(), int64_t{0});
        const auto fitted = FitSpeechDurations(converted, frames[i]);
        const int64_t moved = std::llabs(frames[i] - sum);
        const std::string of = " / " + std::to_string(frames[i]);
        view.rows.rows.push_back(
            {row.text, SpeechDurationsText(row.durations), fitted ? SpeechDurationsText(*fitted) : std::string("-"),
             fitted ? std::to_string(frames[i]) + of +
                          (moved > 0 ? " (moved " + std::to_string(moved) + ")" : std::string())
                    : std::to_string(sum) + of + ", off"});
    }
    return view;
}

FirstRows PairedFirstRows(const PairedSpeechHead& head, const PairedSpeechSettings& settings, const AudioManifest* manifest,
                          size_t count) {
    FirstRows view;
    if (manifest) {
        const bool speakers = std::any_of(manifest->rows.begin(), manifest->rows.end(),
                                          [](const AudioManifestRow& r) { return !r.speaker.empty(); });
        view.columns = {"file", "text"};
        if (speakers) view.columns.push_back("speaker");
        view.columns.push_back("length");
        for (size_t i = 0; i < manifest->rows.size() && view.rows.size() < count; ++i) {
            const auto& row = manifest->rows[i];
            std::vector<std::string> cells = {row.path, row.text};
            if (speakers) cells.push_back(row.speaker);
            cells.push_back(row.Usable() ? Seconds(row.Seconds()) + " s" : "left out: " + row.WhyLeftOut());
            view.rows.push_back(std::move(cells));
        }
        return view;
    }
    std::vector<int> columns;
    for (const PairedSpeechRole role : {PairedSpeechRole::Audio, PairedSpeechRole::Text, PairedSpeechRole::Speaker}) {
        const int c = FindPairedSpeechColumn(head.columns, role, Picked(settings, role));
        if (c < 0) continue;
        columns.push_back(c);
        view.columns.push_back(role == PairedSpeechRole::Audio ? "file" : role == PairedSpeechRole::Text ? "text" : "speaker");
    }
    for (const auto& cells : head.rows) {
        if (view.rows.size() >= count) break;
        std::vector<std::string> row;
        for (const int c : columns) row.push_back(static_cast<size_t>(c) < cells.size() ? cells[static_cast<size_t>(c)] : "");
        view.rows.push_back(std::move(row));
    }
    return view;
}

const char* PairedHover(PairedField field) {
    switch (field) {
        case PairedField::Use:
            return "Paired speech: each row is a recording and the text spoken in it, with its speaker when the file "
                   "has one.";
        case PairedField::Delimiter:
            return "What separates the cells; From the file takes the most common of comma, semicolon, tab and pipe on "
                   "the first line.";
        case PairedField::Header:
            return "Off when the first line is already a row (LJSpeech's metadata.csv): the columns are then column 1, "
                   "column 2, ...";
        case PairedField::Quote:
            return "On: a cell in double quotes may hold the delimiter, and two quotes are one; off (LJSpeech): quotes "
                   "are ordinary text.";
        case PairedField::Audio:
            return "The recording's path relative to this file's folder, with or without its extension; a bare name is "
                   "found anywhere below the folder when one file has it.";
        case PairedField::Text:
            return "What is said in the recording; a row without text is left out.";
        case PairedField::Speaker:
            return "Who speaks; optional, and a row with an empty speaker cell is left out.";
        case PairedField::Group:
            return "Rows with the same value stay in one part of the split; pick the speaker column to test on voices "
                   "never heard in training.";
        case PairedField::Durations:
            return "How long each character lasts: found by alignment, or read from a column of numbers, one per "
                   "character.";
        case PairedField::CountedIn:
            return "What the column's numbers count: frames of the Mel node after this input, frames made at another hop "
                   "or sample rate, seconds or milliseconds. The Engine makes them this Mel's frames; the file is not "
                   "changed.";
        case PairedField::Tokenizer:
            return "Each character of the text is one token.";
        case PairedField::LowerCase:
            return "Read every text in lower case, so 'A' and 'a' are one token.";
        case PairedField::Vocabulary:
            return "The characters the usable texts hold; the vocabulary is fitted on the Train rows when training "
                   "starts, and a character only in Validation or Test is read as unknown.";
        case PairedField::MelTargets:
            return "A speech model learns to give each recording's Mel frames; the Mel Spectrogram node after this input "
                   "makes them.";
        case PairedField::Checks:
            return "Apply reads every row and opens every recording; a row that fails a check is left out and listed "
                   "under Audit with its line.";
        case PairedField::Speakers:
            return "The speakers of the usable rows, each with its rows and seconds of audio.";
        case PairedField::OutputPins:
            return "The parts this set gives on the pins of its Data Loader, each with its type and shape: wire each "
                   "into the model or to the loss's Targets; Dataset goes to the Data Split, or straight to the Data "
                   "Loader.";
        case PairedField::Parts:
            return "The rows each part of the linked Data Split gets, by its rule and seed; a group column keeps each "
                   "group in one part.";
        case PairedField::FirstRows:
            return "The first rows as they are read; after Apply, each recording's length or why it is left out.";
    }
    return "";
}

}  // namespace cyxwiz::audio_input_view
