#include "audio_features.h"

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

AudioFeatureShape AudioFeatureShapeOf(const AudioPreprocessingConfig& config, int sample_rate, int64_t samples) {
    AudioFeatureShape shape;
    shape.sample_rate = sample_rate;
    shape.samples = samples;
    const audio::AudioFeatureSpec spec = AudioFeatureSpecOf(config, sample_rate);
    shape.error = audio::ValidateSpec(spec);
    if (shape.error.empty() && config.feature_type == AudioFeatureType::MFCC && spec.n_mfcc > spec.n_mels)
        shape.error = "n_mfcc (" + std::to_string(spec.n_mfcc) + ") must not be more than n_mels (" +
                      std::to_string(spec.n_mels) + ")";
    if (!shape.error.empty()) return shape;
    const int64_t frames = audio::FrameCount(spec, samples);
    if (frames < 1) {
        shape.error = "a clip is " + std::to_string(samples) + " samples long at " + std::to_string(sample_rate) +
                      " Hz, and n_fft " + std::to_string(spec.n_fft) + " needs " +
                      (spec.center ? "more than " + std::to_string(spec.n_fft / 2) +
                                         " (half of it is mirrored past each end of the clip)"
                                   : "as many (the frames are not centred)") +
                      ": set a longer Length on the Data Input, or a smaller n_fft here";
        return shape;
    }
    shape.frames = static_cast<size_t>(frames);
    shape.bins = static_cast<size_t>(config.feature_type == AudioFeatureType::MFCC            ? spec.n_mfcc
                                     : config.feature_type == AudioFeatureType::MelSpectrogram ? spec.n_mels
                                                                                               : spec.Bins());
    return shape;
}

void ApplyAudioInputShape(const AudioFeatureShape& shape, TrainingConfiguration& config) {
    size_t known = config.input_shape.empty() ? 0 : 1;
    for (const size_t d : config.input_shape) known *= d;
    config.audio_preprocessing.spec.sample_rate = shape.sample_rate;
    config.audio_preprocessing.clip_samples = shape.samples;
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

af::array ComputeAudioFeatures(const Tensor& waveforms, int sample_rate, const AudioPreprocessingConfig& config) {
    const auto& shape = waveforms.Shape();
    if (shape.size() != 2 || waveforms.GetDataType() != DataType::Float32)
        throw std::invalid_argument("audio features: waveforms must be Float32 [clips, samples]");
    const auto clips = static_cast<dim_t>(shape[0]), samples = static_cast<dim_t>(shape[1]);
    const audio::AudioFeatureSpec spec = AudioFeatureSpecOf(config, sample_rate);
    const auto compute = config.feature_type == AudioFeatureType::Spectrogram ? audio::Spectrogram
                         : config.feature_type == AudioFeatureType::MFCC      ? audio::Mfcc
                                                                              : audio::MelSpectrogram;
    // One clip per column is the row-major order of [clips, samples].
    const af::array waves = af::moddims(waveforms.GetRowMajorFlatArray(), samples, clips);
    const dim_t framed = std::max<dim_t>(1, static_cast<dim_t>(audio::FrameCount(spec, samples)) * spec.n_fft);
    const dim_t at_once = std::max<dim_t>(1, (dim_t{1} << 25) / framed);
    af::array features;
    for (dim_t first = 0; first < clips; first += at_once) {
        const dim_t last = std::min(clips, first + at_once) - 1;
        af::array part = compute(
            at_once >= clips ? waves : waves(af::span, af::seq(static_cast<double>(first), static_cast<double>(last))),
            spec);
        part.eval();
        features = first == 0 ? part : af::join(2, features, part);
    }
    features.eval();
    return features;
}

const char* AudioFeatureName(AudioFeatureType type) {
    switch (type) {
        case AudioFeatureType::Spectrogram: return "Spectrogram";
        case AudioFeatureType::MelSpectrogram: return "MelSpectrogram";
        case AudioFeatureType::MFCC: return "MFCC";
        case AudioFeatureType::None: break;
    }
    return "None";
}

}  // namespace cyxwiz
