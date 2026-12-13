#include "audio_features.h"

#include <arrayfire.h>

#include <algorithm>
#include <stdexcept>

namespace cyxwiz {

int64_t AudioClipSamples(int sample_rate, float seconds) {
    return std::max<int64_t>(1, static_cast<int64_t>(static_cast<float>(sample_rate) * seconds));
}

audio::AudioFeatureSpec AudioFeatureSpecOf(const AudioPreprocessingConfig& config, int sample_rate) {
    audio::AudioFeatureSpec spec;
    spec.sample_rate = sample_rate;
    spec.n_fft = config.n_fft;
    spec.hop_length = std::max(config.hop_length, 0);  // 0: half of n_fft
    spec.power = 1.0f;
    spec.n_mels = config.n_mels;
    spec.f_min = config.fmin;
    spec.f_max = config.fmax;
    spec.n_mfcc = config.n_mfcc;
    spec.floor = 1e-10f;
    spec.scale = config.feature_type == AudioFeatureType::Spectrogram ? audio::FeatureScale::Linear
                                                                      : audio::FeatureScale::Log;
    return spec;
}

AudioFeatureShape AudioFeatureShapeOf(const AudioPreprocessingConfig& config, int sample_rate, int64_t samples) {
    AudioFeatureShape shape;
    const audio::AudioFeatureSpec spec = AudioFeatureSpecOf(config, sample_rate);
    shape.error = audio::ValidateSpec(spec);
    if (shape.error.empty() && config.feature_type == AudioFeatureType::MFCC && spec.n_mfcc > spec.n_mels)
        shape.error = "n_mfcc (" + std::to_string(spec.n_mfcc) + ") must not be more than n_mels (" +
                      std::to_string(spec.n_mels) + ")";
    if (!shape.error.empty()) return shape;
    const int64_t frames = audio::FrameCount(spec, samples);
    if (frames < 1) {
        shape.error = "a clip is " + std::to_string(samples) + " samples long at " + std::to_string(sample_rate) +
                      " Hz, and n_fft " + std::to_string(spec.n_fft) + " needs more than " +
                      std::to_string(spec.n_fft / 2) + " (half of it is mirrored past each end of the clip): set a " +
                      "longer Length on the Data Input, or a smaller n_fft here";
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
    config.input_size = shape.frames * shape.bins;
    if (config.input_shape.size() != 3 || known != config.input_size) config.input_shape = {shape.frames, shape.bins};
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
