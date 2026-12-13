#pragma once

// What the graph's Spectrogram, Mel Spectrogram or MFCC node computes: its
// parameters as the DSP core's spec (cyxwiz/audio_dsp.h), the shape they give,
// and the features of a batch of clips on the run's device. The compiler, the
// audio batcher, the checkpoint's record and the placement plan all read the
// node through these.

#include "graph_compiler.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/tensor.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace cyxwiz {

// The words of the node's choices, in the order of the spec's enums: its
// parameter values, the checkpoint's record and the messages use these.
inline constexpr std::array<const char*, 3> kAudioWindowWords{"hann", "hamming", "rectangular"};
inline constexpr std::array<const char*, 3> kAudioPadWords{"reflect", "constant", "replicate"};
inline constexpr std::array<const char*, 2> kAudioMelScaleWords{"htk", "slaney"};
inline constexpr std::array<const char*, 2> kAudioMelNormWords{"none", "slaney"};
inline constexpr std::array<const char*, 3> kAudioScaleWords{"linear", "log", "db"};

// The samples every clip of a set is cut or padded to: `seconds` at
// `sample_rate`, at least one.
int64_t AudioClipSamples(int sample_rate, float seconds);

// Reads a Spectrogram, Mel Spectrogram or MFCC node into `config`: its feature
// and spec. A parameter the node does not hold takes its default: torchaudio's
// (transforms.Spectrogram, MelSpectrogram, MFCC), with the values in dB, at
// most 80 below the clip's largest. Empty, or the parameter that cannot be
// used and why.
std::string ReadAudioFeatureNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config);

// The node's spec on clips at `sample_rate`.
audio::AudioFeatureSpec AudioFeatureSpecOf(const AudioPreprocessingConfig& config, int sample_rate);

// One clip's features, [frames, bins]: bins are the frequency bins, the mel
// bands or the coefficients. `error`: why these settings give none (a clip not
// longer than half of n_fft has nothing to mirror past its ends).
struct AudioFeatureShape {
    size_t frames = 0;
    size_t bins = 0;
    int sample_rate = 0;  // the clips it is for
    int64_t samples = 0;
    std::string error;
};
AudioFeatureShape AudioFeatureShapeOf(const AudioPreprocessingConfig& config, int sample_rate, int64_t samples);

// The model input the features give: samples of [frames, bins], torch's
// [N, T, F]. Where the compiler read a first Reshape as the image's shape, that
// shape is kept. The clips' rate and length go into the configuration with it.
void ApplyAudioInputShape(const AudioFeatureShape& shape, TrainingConfiguration& config);

// Mel bands that hold no frequency of the FFT, and so never change (more mels
// than n_fft can tell apart), as a sentence with the fix; empty when every
// band holds one.
std::string EmptyMelBandsWarning(const AudioPreprocessingConfig& config, int sample_rate);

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
