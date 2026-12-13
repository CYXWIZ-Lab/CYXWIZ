#pragma once

// What the graph's Spectrogram, Mel Spectrogram or MFCC node computes: its
// settings for the DSP core (cyxwiz/audio_dsp.h), the shape they give, and the
// features of a batch of clips on the run's device. The compiler, the audio
// batcher and the placement plan all read the node through these.

#include "graph_compiler.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace cyxwiz {

// The samples every clip of a set is cut or padded to: `seconds` at
// `sample_rate`, at least one.
int64_t AudioClipSamples(int sample_rate, float seconds);

// The DSP core's spec for the node's settings on clips at `sample_rate`:
// magnitude (power 1), and for the mel energies and MFCC ln(max(x, 1e-10)).
audio::AudioFeatureSpec AudioFeatureSpecOf(const AudioPreprocessingConfig& config, int sample_rate);

// One clip's features, [frames, bins]: bins are the frequency bins, the mel
// bands or the coefficients. `error`: why these settings give none (a clip not
// longer than half of n_fft has nothing to mirror past its ends).
struct AudioFeatureShape {
    size_t frames = 0;
    size_t bins = 0;
    std::string error;
    bool operator==(const AudioFeatureShape& other) const { return frames == other.frames && bins == other.bins; }
};
AudioFeatureShape AudioFeatureShapeOf(const AudioPreprocessingConfig& config, int sample_rate, int64_t samples);

// The model input the features give: samples of [frames, bins], torch's
// [N, T, F]. Where the compiler read a first Reshape as the image's shape, that
// shape is kept.
void ApplyAudioInputShape(const AudioFeatureShape& shape, TrainingConfiguration& config);

// Whether a batch reaches the model as [length, features] samples, not as rows:
// audio features.
inline bool ReadsFrameSequences(const TrainingConfiguration& config) {
    return config.preprocessing_domain == PreprocessingDomain::Audio && config.input_shape.size() == 2;
}

// The features of `waveforms` (Float32 [clips, samples] at `sample_rate`):
// (bins, frames, clips), which is the row-major [clips, frames, bins],
// evaluated on the calling thread's ArrayFire device. A clip's features do not
// depend on the other clips; a batch whose frames pass 2^25 values is computed
// some clips at a time, so the memory beside its input and output is bounded.
af::array ComputeAudioFeatures(const Tensor& waveforms, int sample_rate, const AudioPreprocessingConfig& config);

// "MelSpectrogram": the feature node's kind, for the trace and the placement.
const char* AudioFeatureName(AudioFeatureType type);

}  // namespace cyxwiz
