#include "audio_features.h"

#include "audio_clip_policy.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace cyxwiz {

namespace {

// The whole of `text` as a number; false for anything else.
template <typename Number>
bool ReadNumber(const std::string& text, Number& out) {
    std::istringstream in(text);
    in.imbue(std::locale::classic());
    Number value{};
    if (!(in >> value) || !(in >> std::ws).eof()) return false;
    out = value;
    return true;
}

// Reads one node's parameters; keeps the first one that cannot be used.
struct NodeReader {
    const std::map<std::string, std::string>& parameters;
    std::string error{};

    // Null when the node does not hold it (or holds nothing): the default stays.
    const std::string* Find(const char* name) const {
        const auto it = parameters.find(name);
        return it == parameters.end() || it->second.empty() ? nullptr : &it->second;
    }
    void Refuse(const char* name, const std::string& text, const std::string& wanted) {
        if (error.empty()) error = std::string(name) + " must be " + wanted + ", not '" + text + "'";
    }
    void Whole(const char* name, int least, int& out) {
        const std::string* text = Find(name);
        if (!text) return;
        int value = 0;
        if (ReadNumber(*text, value) && value >= least) out = value;
        else Refuse(name, *text, "a whole number, " + std::to_string(least) + " or more");
    }
    void Real(const char* name, float& out) {
        const std::string* text = Find(name);
        if (!text) return;
        float value = 0.0f;
        if (ReadNumber(*text, value) && std::isfinite(value)) out = value;
        else Refuse(name, *text, "a number");
    }
    void Flag(const char* name, bool& out) {
        const std::string* text = Find(name);
        if (!text) return;
        if (*text == "true" || *text == "false") out = *text == "true";
        else Refuse(name, *text, "true or false");
    }
    template <typename Enum, size_t Count>
    void Choice(const char* name, const std::array<const char*, Count>& words, Enum& out) {
        const std::string* text = Find(name);
        if (!text) return;
        std::string wanted;
        for (size_t i = 0; i < Count; ++i) {
            if (*text == words[i]) {
                out = static_cast<Enum>(i);
                return;
            }
            wanted += (i == 0 ? "" : i + 1 == Count ? " or " : ", ") + std::string(words[i]);
        }
        Refuse(name, *text, wanted);
    }
};

}  // namespace

std::string ReadAudioFeatureNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config) {
    config.has_feature_node = true;
    config.feature_node_id = node.id;
    config.feature_type = node.type == gui::NodeType::Spectrogram ? AudioFeatureType::Spectrogram
                          : node.type == gui::NodeType::MFCC      ? AudioFeatureType::MFCC
                                                                  : AudioFeatureType::MelSpectrogram;
    audio::AudioFeatureSpec spec;
    spec.scale = audio::FeatureScale::Decibel;
    NodeReader read{node.parameters};
    read.Whole("n_fft", 2, spec.n_fft);
    read.Whole("win_length", 0, spec.win_length);
    read.Whole("hop_length", 0, spec.hop_length);
    read.Choice("window", kAudioWindowWords, spec.window);
    read.Flag("center", spec.center);
    read.Choice("pad_mode", kAudioPadWords, spec.pad_mode);
    constexpr std::array<const char*, 2> powers{"1", "2"};
    int power = spec.power == 1.0f ? 0 : 1;
    read.Choice("power", powers, power);
    spec.power = static_cast<float>(power + 1);
    read.Choice("scale", kAudioScaleWords, spec.scale);
    read.Real("floor", spec.floor);
    read.Real("top_db", spec.top_db);
    if (config.feature_type != AudioFeatureType::Spectrogram) {
        read.Whole("n_mels", 1, spec.n_mels);
        read.Real("fmin", spec.f_min);
        read.Real("fmax", spec.f_max);
        read.Choice("mel_scale", kAudioMelScaleWords, spec.mel_scale);
        read.Choice("mel_norm", kAudioMelNormWords, spec.mel_norm);
    }
    if (config.feature_type == AudioFeatureType::MFCC) {
        read.Whole("n_mfcc", 1, spec.n_mfcc);
        if (spec.scale == audio::FeatureScale::Linear) read.Refuse("scale", "linear", "db or log for MFCC");
    }
    config.spec = spec;
    config.deltas = AudioDeltas::None;
    config.delta_win_length = 5;
    read.Choice("deltas", kAudioDeltaWords, config.deltas);
    if (const std::string* window = read.Find("delta_win_length")) {
        int value = 0;
        if (ReadNumber(*window, value) && value >= kMinDeltaWindow && value <= kMaxDeltaWindow && value % 2 == 1)
            config.delta_win_length = value;
        else
            read.Refuse("delta_win_length", *window,
                        "an odd whole number from " + std::to_string(kMinDeltaWindow) + " to " +
                            std::to_string(kMaxDeltaWindow));
    }
    return read.error;
}

std::string ReadAudioAugmentationNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config) {
    config.has_augmentation = true;
    AudioAugmentationSpec spec;
    NodeReader read{node.parameters};
    const auto text = [&read](const char* name) {  // the node's own text (a value out of range is the node's)
        const std::string* held = read.Find(name);
        return held ? *held : std::string();
    };
    const auto probability = [&](const char* name, float& out) {
        read.Real(name, out);
        if (out < 0.0f || out > 1.0f) read.Refuse(name, text(name), "a probability from 0 to 1");
    };
    const auto range = [&](const char* low_name, const char* high_name, float& low, float& high) {
        read.Real(low_name, low);
        read.Real(high_name, high);
        if (low > high) read.Refuse(low_name, text(low_name), std::string("at most ") + high_name + " (" + text(high_name) + ")");
    };
    probability("gain_probability", spec.gain_probability);
    range("gain_min_db", "gain_max_db", spec.gain_min_db, spec.gain_max_db);
    probability("noise_probability", spec.noise_probability);
    range("snr_min_db", "snr_max_db", spec.snr_min_db, spec.snr_max_db);
    probability("freq_mask_probability", spec.freq_mask_probability);
    read.Whole("freq_masks", 0, spec.freq_masks);
    read.Whole("freq_mask_bins", 1, spec.freq_mask_bins);
    probability("time_mask_probability", spec.time_mask_probability);
    read.Whole("time_masks", 0, spec.time_masks);
    read.Whole("time_mask_frames", 1, spec.time_mask_frames);
    for (const auto& [name, count] : {std::pair<const char*, int>{"freq_masks", spec.freq_masks}, {"time_masks", spec.time_masks}})
        if (count > kMaxAudioMasks) read.Refuse(name, text(name), "at most " + std::to_string(kMaxAudioMasks));
    config.augmentation = spec;
    return read.error;
}

std::string ReadMelToAudioNode(const ::gui::MLNode& node, CompiledMelToAudio& compiled) {
    NodeReader read{node.parameters};
    read.Whole("griffin_lim_steps", 0, compiled.griffin_lim_steps);
    read.Real("momentum", compiled.momentum);
    if (compiled.momentum < 0.0f || compiled.momentum >= 1.0f)
        read.Refuse("momentum", *read.Find("momentum"), "0 or more and below 1");
    read.Whole("refine_steps", 0, compiled.refine_steps);
    return read.error;
}

std::string ReadPitchNode(const ::gui::MLNode& node, AudioPitchConfig& pitch) {
    NodeReader read{node.parameters};
    read.Real("fmin", pitch.spec.f_min);
    read.Real("fmax", pitch.spec.f_max);
    read.Real("voicing_threshold", pitch.spec.threshold);
    if (!(pitch.spec.threshold > 0.0f && pitch.spec.threshold < 1.0f))
        read.Refuse("voicing_threshold", *read.Find("voicing_threshold"), "above 0 and below 1");
    constexpr std::array<const char*, 2> scales{"per_speaker", "whole_set"};
    int scale = pitch.per_speaker ? 0 : 1;
    read.Choice("normalization", scales, scale);
    pitch.per_speaker = scale == 0;
    return read.error;
}

int64_t AudioClipSamples(int sample_rate, float seconds) {
    return std::max<int64_t>(1, static_cast<int64_t>(static_cast<float>(sample_rate) * seconds));
}

audio::AudioFeatureSpec AudioFeatureSpecOf(const AudioPreprocessingConfig& config, int sample_rate) {
    audio::AudioFeatureSpec spec = config.spec;
    spec.sample_rate = sample_rate;
    return spec;
}

size_t AudioFeatureBaseBins(const AudioPreprocessingConfig& config) {
    const audio::AudioFeatureSpec& spec = config.spec;
    if (config.feature_type == AudioFeatureType::Pitch) return 1;
    return static_cast<size_t>(config.feature_type == AudioFeatureType::MFCC            ? spec.n_mfcc
                               : config.feature_type == AudioFeatureType::MelSpectrogram ? spec.n_mels
                                                                                         : spec.Bins());
}

size_t AudioFeatureBlocks(const AudioPreprocessingConfig& config) {
    return 1 + static_cast<size_t>(config.deltas);
}

size_t AudioFeatureBins(const AudioPreprocessingConfig& config) {
    return AudioFeatureBaseBins(config) * AudioFeatureBlocks(config);
}

AudioPreprocessingConfig PitchFeatureOf(const AudioPreprocessingConfig& config) {
    if (!config.pitch) throw std::invalid_argument("the graph asks for no pitch");
    AudioPreprocessingConfig pitch = config;
    pitch.feature_type = AudioFeatureType::Pitch;
    pitch.deltas = AudioDeltas::None;
    pitch.has_augmentation = false;
    return pitch;
}

AudioFeatureShape AudioFeatureShapeOf(const AudioPreprocessingConfig& config, int sample_rate, int64_t samples) {
    AudioFeatureShape shape;
    shape.sample_rate = sample_rate;
    shape.samples = samples;
    shape.clip_mode = config.clip_mode;
    if (!config.has_feature_node) {
        // The raw waveform: a step a sample, one value each.
        if (samples < 1) {
            shape.error = std::string(config.clip_mode == AudioClipMode::Whole ? "the longest clip has "
                                                                                : "a clip has ") +
                          "no samples";
            return shape;
        }
        shape.frames = static_cast<size_t>(samples);
        shape.bins = 1;
        return shape;
    }
    const audio::AudioFeatureSpec spec = AudioFeatureSpecOf(config, sample_rate);
    shape.error = audio::ValidateSpec(spec);
    if (shape.error.empty() && config.feature_type == AudioFeatureType::MFCC && spec.n_mfcc > spec.n_mels)
        shape.error = "n_mfcc (" + std::to_string(spec.n_mfcc) + ") must not be more than n_mels (" +
                      std::to_string(spec.n_mels) + ")";
    if (shape.error.empty() && config.feature_type == AudioFeatureType::Pitch)
        shape.error = config.pitch ? audio::ValidatePitch(config.pitch->spec, sample_rate) : "the pitch has no settings";
    if (!shape.error.empty()) return shape;
    const int64_t frames = audio::FrameCount(spec, samples);
    if (frames < 1) {
        const bool whole = config.clip_mode == AudioClipMode::Whole;
        shape.error = std::string(whole ? "the longest clip is " : "a clip is ") + std::to_string(samples) +
                      " samples long at " + std::to_string(sample_rate) + " Hz, and n_fft " +
                      std::to_string(spec.n_fft) + " needs " +
                      (spec.center ? "more than " + std::to_string(spec.n_fft / 2) +
                                         " (half of it is mirrored past each end of the clip)"
                                   : "as many (the frames are not centred)") +
                      (whole ? ": use a smaller n_fft here" : ": set a longer Length on the Data Input, or a smaller n_fft here");
        return shape;
    }
    shape.frames = static_cast<size_t>(frames);
    shape.bins = AudioFeatureBins(config);
    return shape;
}

void ApplyAudioInputShape(const AudioFeatureShape& shape, TrainingConfiguration& config) {
    size_t known = config.input_shape.empty() ? 0 : 1;
    for (const size_t d : config.input_shape) known *= d;
    config.audio_preprocessing.spec.sample_rate = shape.sample_rate;
    config.audio_preprocessing.clip_samples = shape.samples;
    config.audio_preprocessing.clip_mode = shape.clip_mode;
    config.input_size = shape.frames * shape.bins;
    if (config.input_shape.size() != 3 || known != config.input_size) config.input_shape = {shape.frames, shape.bins};
}

std::string EmptyMelBandsWarning(const AudioPreprocessingConfig& config, int sample_rate) {
    if (config.feature_type != AudioFeatureType::MelSpectrogram && config.feature_type != AudioFeatureType::MFCC)
        return {};
    const audio::AudioFeatureSpec spec = AudioFeatureSpecOf(config, sample_rate);
    const int empty = audio::EmptyMelBands(spec);
    if (empty == 0) return {};
    return std::to_string(empty) + " of the " + std::to_string(spec.n_mels) + " mel bands " +
           (empty == 1 ? "holds" : "hold") + " no frequency: n_fft " + std::to_string(spec.n_fft) + " at " +
           std::to_string(sample_rate) + " Hz has " + std::to_string(spec.Bins()) +
           " frequencies, too far apart for bands this narrow. An empty band is the same in every frame: use fewer "
           "mels or a larger n_fft";
}

namespace {

// (samples, clips) -> (samples + pad, clips): each clip's `own[c]` samples, then
// `pad` samples as `mode` pads past an end (torch.nn.functional.pad: Reflect
// mirrors without repeating the last sample, Replicate repeats it), then zeros.
af::array PadClipEnds(const af::array& waves, const std::vector<int32_t>& own, dim_t pad, audio::PadMode mode) {
    const dim_t samples = waves.dims(0), clips = waves.dims(1), length = samples + pad;
    const af::dim4 shape(length, clips);
    const af::array ends = af::tile(af::array(1, clips, own.data()), static_cast<unsigned>(length));
    const af::array at = af::range(shape, 0, s32);
    const af::array column = af::range(shape, 1, s32);
    af::array from = af::select(at < ends, at, mode == audio::PadMode::Reflect ? 2 * (ends - 1) - at : ends - 1);
    from = af::max(af::min(from, af::constant(static_cast<int>(samples - 1), shape, s32)), af::constant(0, shape, s32));
    const af::array taken = af::moddims(af::lookup(af::flat(waves), af::flat(from + column * static_cast<int>(samples))),
                                        length, clips);
    return af::select(at < ends + static_cast<int>(pad), taken, 0.0);
}

}  // namespace

af::array AudioFrameMask(const std::vector<int32_t>& own, int64_t rows, int64_t frames) {
    const auto count = static_cast<dim_t>(own.size());
    const af::array ends = af::moddims(af::array(count, own.data()), 1, 1, count);
    return (af::range(af::dim4(rows, frames, count), 1, s32) <
            af::tile(ends, static_cast<unsigned>(rows), static_cast<unsigned>(frames)))
        .as(f32);
}

af::array ComputeAudioFeatures(const Tensor& waveforms, const std::vector<int32_t>& lengths, int sample_rate,
                               const AudioPreprocessingConfig& config, std::vector<int32_t>& own_frames) {
    const auto& shape = waveforms.Shape();
    if (shape.size() != 2 || waveforms.GetDataType() != DataType::Float32)
        throw std::invalid_argument("audio features: waveforms must be Float32 [clips, samples]");
    const auto clips = static_cast<dim_t>(shape[0]), samples = static_cast<dim_t>(shape[1]);
    if (lengths.size() != static_cast<size_t>(clips))
        throw std::invalid_argument("audio features: one length is needed for each clip");
    const audio::AudioFeatureSpec spec = AudioFeatureSpecOf(config, sample_rate);
    const int64_t minimum = MinimumClipSamples(spec);
    if (samples < minimum)
        throw std::invalid_argument("audio features: a batch of " + std::to_string(samples) + " samples is shorter than the " +
                                    std::to_string(minimum) + " n_fft " + std::to_string(spec.n_fft) + " needs");
    own_frames.assign(lengths.size(), 0);
    af::array out;
    std::vector<int32_t> own(lengths.size());
    for (size_t c = 0; c < lengths.size(); ++c) {
        own[c] = static_cast<int32_t>(std::clamp<int64_t>(lengths[c], minimum, samples));
        own_frames[c] = static_cast<int32_t>(audio::FrameCount(spec, own[c]));
    }
    const auto frames = static_cast<dim_t>(audio::FrameCount(spec, samples));
    if (config.feature_type == AudioFeatureType::Pitch) {
        if (!config.pitch) throw std::invalid_argument("audio features: the pitch has no settings");
        // Measured in blocks of its own, 0 after each clip's own frames.
        return audio::MeasurePitch(af::moddims(waveforms.GetRowMajorFlatArray(), samples, clips),
                                   af::array(clips, own.data()), spec, config.pitch->spec);
    }
    const dim_t pad = spec.center && spec.pad_mode != audio::PadMode::Constant ? spec.n_fft / 2 : 0;
    // The power spectrum first: frames after a clip's own are zeroed before
    // the scale, so its top dB is over its own frames.
    audio::AudioFeatureSpec power = spec;
    power.scale = audio::FeatureScale::Linear;
    audio::AudioFeatureSpec mfcc_scale = spec;  // torchaudio's MFCC: dB of power, whatever the power
    mfcc_scale.power = 2.0f;
    const bool mfcc = config.feature_type == AudioFeatureType::MFCC;
    // One clip per column is the row-major order of [clips, samples].
    const af::array waves = af::moddims(waveforms.GetRowMajorFlatArray(), samples, clips);
    const dim_t framed = std::max<dim_t>(1, static_cast<dim_t>(audio::FrameCount(spec, samples + pad)) * spec.n_fft);
    const dim_t at_once = std::max<dim_t>(1, (dim_t{1} << 25) / framed);
    for (dim_t first = 0; first < clips; first += at_once) {
        const dim_t last = std::min(clips, first + at_once) - 1;
        const std::vector<int32_t> part_own(own.begin() + first, own.begin() + last + 1);
        const std::vector<int32_t> part_frames(own_frames.begin() + first, own_frames.begin() + last + 1);
        af::array part = at_once >= clips ? waves : waves(af::span, af::seq(static_cast<double>(first), static_cast<double>(last)));
        if (pad > 0) part = PadClipEnds(part, part_own, pad, spec.pad_mode);
        af::array linear = config.feature_type == AudioFeatureType::Spectrogram ? audio::Spectrogram(part, power)
                                                                                : audio::MelSpectrogram(part, power);
        linear = linear(af::span, af::seq(0, static_cast<double>(frames - 1)), af::span);
        const af::array mask = AudioFrameMask(part_frames, linear.dims(0), frames);
        linear *= mask;
        af::array scaled = mfcc ? audio::MfccFromMel(audio::ScaleFeatures(linear, spec.scale == audio::FeatureScale::Decibel
                                                                                          ? mfcc_scale
                                                                                          : spec),
                                                     spec.n_mfcc)
                                : audio::ScaleFeatures(linear, spec);
        if (mfcc) scaled *= mask(af::seq(0, static_cast<double>(spec.n_mfcc - 1)), af::span, af::span);
        else scaled *= mask;
        if (config.deltas != AudioDeltas::None) {
            // Over each clip's own frames, appended after the feature's values.
            const af::array part_lengths(static_cast<dim_t>(part_frames.size()), part_frames.data());
            scaled.eval();
            const af::array delta = audio::ComputeDeltas(scaled, part_lengths, config.delta_win_length);
            scaled = config.deltas == AudioDeltas::DeltaDelta
                         ? af::join(0, scaled, delta, audio::ComputeDeltas(delta, part_lengths, config.delta_win_length))
                         : af::join(0, scaled, delta);
        }
        scaled.eval();
        out = first == 0 ? scaled : af::join(2, out, scaled);
    }
    out.eval();
    return out;
}

const char* AudioFeatureName(AudioFeatureType type) {
    switch (type) {
        case AudioFeatureType::Spectrogram: return "Spectrogram";
        case AudioFeatureType::MelSpectrogram: return "MelSpectrogram";
        case AudioFeatureType::MFCC: return "MFCC";
        case AudioFeatureType::Pitch: return "Pitch";
        case AudioFeatureType::None: break;
    }
    return "None";
}

}  // namespace cyxwiz
