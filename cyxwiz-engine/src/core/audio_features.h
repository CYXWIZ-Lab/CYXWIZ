#pragma once

// What the graph's feature node (Spectrogram, Mel Spectrogram, MFCC, Kaldi
// Filterbank or Chroma) computes: its parameters as the DSP core's specs
// (cyxwiz/audio_dsp.h), the shape they give, and the features of a batch of
// clips on the run's device. The compiler, the audio batcher, the checkpoint's
// record and the placement plan all read the node through these.

#include "graph_compiler.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/tensor.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz {

// The words of the node's choices, in the order of the spec's enums: its
// parameter values, the checkpoint's record and the messages use these.
inline constexpr std::array<const char*, 3> kAudioWindowWords{"hann", "hamming", "rectangular"};
inline constexpr std::array<const char*, 3> kAudioPadWords{"reflect", "constant", "replicate"};
inline constexpr std::array<const char*, 2> kAudioMelScaleWords{"htk", "slaney"};
inline constexpr std::array<const char*, 2> kAudioMelNormWords{"none", "slaney"};
inline constexpr std::array<const char*, 3> kAudioScaleWords{"linear", "log", "db"};
inline constexpr std::array<const char*, 3> kAudioDeltaWords{"none", "delta", "delta_delta"};
inline constexpr std::array<const char*, 4> kAudioKaldiWindowWords{"povey", "hann", "hamming", "rectangular"};
// The Scale of a Spectrogram and a Mel Spectrogram that is no FeatureScale:
// AudioFeatureOptions::pcen.
inline constexpr const char* kAudioPcenWord = "pcen";
inline constexpr std::array<const char*, 2> kAudioTrimWords{"ends", "all"};  // audio::SilenceTrim
inline constexpr std::array<const char*, 2> kAudioRoomsWords{"recorded", "made"};  // AudioRooms
inline constexpr std::array<const char*, 2> kAudioAppliesToWords{"train", "all"};  // AudioAppliesTo
inline constexpr const char* kAppliesToParameter = "applies_to";
// AudioFrameValues, in the order a frame holds them.
inline constexpr std::array<const char*, 5> kAudioFrameValueWords{"rms", "zero_crossings", "spectral_centroid",
                                                                  "spectral_bandwidth", "spectral_rolloff"};
std::array<bool, 5> AudioFrameValueFlags(const AudioFrameValues& values);

// The node's delta window in frames: odd (an even one would compute as one
// frame less, as torchaudio does) and at most kMaxDeltaWindow.
inline constexpr int kMinDeltaWindow = 3;
inline constexpr int kMaxDeltaWindow = 99;
inline constexpr int kMaxChromaClasses = 1024;  // audio::ChromaFilterbank's most

// A node that turns the clips into features: Spectrogram, Mel Spectrogram,
// MFCC, Kaldi Filterbank or Chroma.
bool IsAudioFeatureNode(::gui::NodeType type);

// The samples every clip of a set is cut or padded to: `seconds` at
// `sample_rate`, at least one.
int64_t AudioClipSamples(int sample_rate, float seconds);

// Reads a feature node into `config`: its feature, spec, deltas and options. A
// parameter the node does not hold takes its default: torchaudio's
// (transforms.Spectrogram, MelSpectrogram, MFCC), with the values in dB, at
// most 80 below the clip's largest, and none of the options; Kaldi's
// (compliance.kaldi.fbank, without dither); librosa's chroma_stft with a
// tuning of 0. Empty, or the parameter that cannot be used and why.
std::string ReadAudioFeatureNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config);

// Reads a Mel to Audio node's Griffin-Lim steps, momentum and Mel refinement.
// Empty, or the parameter that cannot be used and why.
std::string ReadMelToAudioNode(const ::gui::MLNode& node, CompiledMelToAudio& compiled);

// Reads a Pitch node's range, voicing threshold and normalization. Empty, or
// the parameter that cannot be used and why; ValidatePitch says whether the
// range fits the recordings.
std::string ReadPitchNode(const ::gui::MLNode& node, AudioPitchConfig& pitch);

// Reads an Audio Augmentation node into config.augmentation (audio_augmentation.h)
// and sets has_augmentation. Probabilities are 0 to 1, a range's minimum at most
// its maximum, a made room's echo above 0 and at most kMaxMadeEchoSeconds, mask
// counts 0 to kMaxAudioMasks and widths 1 or more. What feeds its Noise and
// Rooms pins is Compile's (noise_dataset, rooms_dataset). Empty, or the
// parameter that cannot be used and why.
std::string ReadAudioAugmentationNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config);

// Reads a Voice Activity node into config.voice_activity; as above.
std::string ReadVoiceActivityNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config);

// Reads an Even Out the Level node into config.level; as above. Whether it
// comes after a Voice Activity is Compile's (after_voice_activity).
std::string ReadEvenLevelNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config);

// The nodes whose step is done once on every recording, whole, before anything
// else reads it (recording_steps.h).
inline bool IsRecordingStepNode(::gui::NodeType type) {
    return type == ::gui::NodeType::VoiceActivity || type == ::gui::NodeType::EvenLevel;
}

// Every node that changes sounds, or makes features of them, before a model
// reads them.
inline bool IsSoundStepNode(::gui::NodeType type) {
    return IsAudioFeatureNode(type) || IsRecordingStepNode(type) || type == ::gui::NodeType::AudioAugmentation;
}

// The frames voice activity is judged on, the same whatever the feature node's
// are: 25 ms through a Hann window every 10 ms, centred. So a recording is
// trimmed alike for every feature.
audio::AudioFeatureSpec AudioActivityFrames(int sample_rate);

// The node's spec on clips at `sample_rate`.
audio::AudioFeatureSpec AudioFeatureSpecOf(const AudioPreprocessingConfig& config, int sample_rate);
// A Kaldi Filterbank's, which places its frames itself.
audio::KaldiFbankSpec AudioKaldiSpecOf(const AudioFeatureOptions& options, int sample_rate);

// The node's frames, whatever its kind: how many a clip of `samples` at
// `sample_rate` gives (0: too short), the fewest samples that give one (a
// shorter clip is padded with zeros to it), and the samples from one to the
// next.
int64_t AudioFeatureFrames(const AudioPreprocessingConfig& config, int sample_rate, int64_t samples);
int64_t AudioFeatureLeastSamples(const AudioPreprocessingConfig& config, int sample_rate);
int AudioFeatureHop(const AudioPreprocessingConfig& config, int sample_rate);

// The feature's own values per frame: the frequency bins (n_fft / 2 + 1), the
// mel bands, the coefficients or the pitch classes.
size_t AudioFeatureBaseBins(const AudioPreprocessingConfig& config);

// The blocks of a frame: 1 (the feature), 2 (and its deltas) or 3 (and the
// deltas of the deltas), each AudioFeatureBaseBins wide, in that order.
size_t AudioFeatureBlocks(const AudioPreprocessingConfig& config);

// The values each frame of the node's features holds: AudioFeatureBaseBins x
// AudioFeatureBlocks, then the extra values (AudioFrameValues::Count), which
// have no deltas. The compiler's shape, Properties and the code export read
// the width here.
size_t AudioFeatureBins(const AudioPreprocessingConfig& config);

// Why no sound can be made from what a Mel Spectrogram with these settings
// gives, and what to set, as "adds deltas, which are no sound. Set its Deltas
// to none"; empty when it can.
std::string MelIsNoSound(AudioDeltas deltas, const AudioFeatureOptions& options);

// The configuration that computes config.pitch (set) on the frames of
// config's own feature: AudioFeatureType::Pitch, one value in Hz a frame, 0
// where unvoiced, nothing scaled, added or augmented. Not of a Kaldi
// Filterbank, whose frames the pitch cannot be measured on.
AudioPreprocessingConfig PitchFeatureOf(const AudioPreprocessingConfig& config);

// One clip's features, [frames, bins]: bins are the feature's own values,
// their deltas and the extra ones (AudioFeatureBins). `error`: why these
// settings give none (a clip not longer than half of n_fft has nothing to
// mirror past its ends). With no
// feature node (has_feature_node false) the model reads the raw waveform:
// [samples, 1], a step a sample.
struct AudioFeatureShape {
    size_t frames = 0;
    size_t bins = 0;
    int sample_rate = 0;  // the clips it is for
    int64_t samples = 0;
    AudioClipMode clip_mode = AudioClipMode::Head;  // Whole: frames and samples are the longest clip's
    std::string error;
};
AudioFeatureShape AudioFeatureShapeOf(const AudioPreprocessingConfig& config, int sample_rate, int64_t samples);

// The model input the features give: samples of [frames, bins], torch's
// [N, T, F]. Where the compiler read a first Reshape as the image's shape, that
// shape is kept. The clips' rate, length and clip mode go into the
// configuration with it.
void ApplyAudioInputShape(const AudioFeatureShape& shape, TrainingConfiguration& config);

// Mel bands that hold no frequency of the FFT, and so never change (more mels
// than n_fft can tell apart), as a sentence with the fix; empty when every
// band holds one.
std::string EmptyMelBandsWarning(const AudioPreprocessingConfig& config, int sample_rate);

// Why a pin of sounds cannot be read with these nodes behind it; empty when it can.
inline constexpr char kAugmentationBehindAPin[] =
    "the Audio Augmentation is not read behind a pin of sounds: its gain, noise and masks would change the frames a model learns to make";
std::string SoundNodesRefusal(const AudioPreprocessingConfig& sound);

// Whether a batch reaches the model as [length, features] samples, not as rows:
// audio features.
inline bool ReadsFrameSequences(const TrainingConfiguration& config) {
    return config.preprocessing_domain == PreprocessingDomain::Audio && config.input_shape.size() == 2;
}

// (rows, frames, clips): 1 in each clip's own `own[c]` frames, 0 after them.
af::array AudioFrameMask(const std::vector<int32_t>& own, int64_t rows, int64_t frames);

// The features of `waveforms` (Float32 [clips, samples] at `sample_rate`, zeros
// after each clip's end), clip i being `lengths[i]` samples long, evaluated on
// the calling thread's ArrayFire device: (bins, frames, clips), the row-major
// [clips, frames, bins]; `frames` gets each clip's own frames (1 .. frames,
// the frames after them are 0). Each clip is computed as if it were
// alone, so its frames are the same in any window and beside any batchmates: a
// clip shorter than AudioFeatureLeastSamples is padded with zeros to it, its centred
// frames past its own end are padded as the spec pads (by reflection at its
// own end), the scale's top dB is taken over its own frames, and the frames
// after its own are 0. A batch whose frames pass 2^25 values is computed some
// clips at a time, so the memory beside its input and output is bounded.
// With deltas, each clip's deltas (and the deltas of those) are computed over
// its own frames (audio::ComputeDeltas with its frame count: the last frame
// repeated is its own) and appended after the feature's values: (bins x
// blocks, frames, clips), 0 after its frames in every block. The options:
// pre-emphasis of each clip's own samples before anything else; PCEN of the
// linear values in place of the scale; the extra values after the blocks, a
// row each, on the frames of the feature: the loudness (RMS) and the zero
// crossings of each frame's samples, not windowed, and the centroid,
// bandwidth and rolloff in Hz of its magnitude spectrum (librosa's), whatever
// the node's Power.
// Pitch is audio::MeasurePitch on each clip's own samples: (1, frames, clips).
// Throws when the batch is shorter than AudioFeatureLeastSamples.
af::array ComputeAudioFeatures(const Tensor& waveforms, const std::vector<int32_t>& lengths, int sample_rate,
                               const AudioPreprocessingConfig& config, std::vector<int32_t>& frames);

// "MelSpectrogram": the feature node's kind, for the trace and the placement.
const char* AudioFeatureName(AudioFeatureType type);
// Every setting of the feature node, in words: another value is another
// prepared set. The deltas and the options are named only when there are some,
// so the sets made before them keep their keys.
std::string AudioFeatureText(const AudioPreprocessingConfig& features);

}  // namespace cyxwiz
