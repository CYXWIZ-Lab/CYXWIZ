#pragma once

// A model that takes noise out of recordings (TOFIX251 251.21d). The Audio
// Augmentation makes the noisy sound, the model reads its Spectrogram and gives
// a mask, Apply Mask turns mask and noisy sound into the cleaned sound, and the
// losses compare that with the clean clip: what entered the Audio Augmentation.
// Here: the parts of the batch such a run reads, and what its three nodes
// (Apply Mask, SI-SDR Loss, Multi-Resolution STFT Loss) are set to. Compile, the
// model builder, Properties and the code export read the nodes through these.

#include "graph_compiler.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_layers.h>
#include <cyxwiz/losses/audio.h>

#include <array>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

// The batch's parts beside what the model reads (kSpeechAudioField, "audio"),
// each [clips, samples, 1] with every clip's own samples, only when the graph
// reads them.
inline constexpr const char* kSoundPart = "sound";  // what leaves the Audio Augmentation
inline constexpr const char* kCleanPart = "clean";  // what enters it, at the clip's gain: no noise, no room

// The wire into `pin` of `node` when it brings the clips of a plain audio set
// as sound: from a data pin of its Data Input, Data Split, Data Loader, Voice
// Activity or Audio Augmentation. Null for anything else (labels, features, a
// layer's output, other data) and for no pin.
const ::gui::NodeLink* ClipsWireInto(const ::gui::MLNode& node, const ::gui::NodePin* pin,
                                     const std::vector<::gui::MLNode>& nodes, const std::vector<::gui::NodeLink>& links);

// An Apply Mask's `mask`, in ApplyMaskModule::MaskKind's order.
inline constexpr const char* kMaskKindParameter = "mask";
inline constexpr std::array<const char*, 2> kMaskKindWords{"magnitude", "complex"};
// An SI-SDR Loss's.
inline constexpr const char* kZeroMeanParameter = "zero_mean";

// The compiled layer's: whether its Sound comes from another Apply Mask, which
// then learns through this one. The batch's own sound needs no gradient.
inline constexpr const char* kSoundGradientParameter = "sound_gradient";

// The compiled layer holds the frames of the Spectrogram its mask was made
// from, under that node's own names, so a saved model rebuilds without it.
struct ApplyMaskSettings {
    ApplyMaskModule::MaskKind kind = ApplyMaskModule::MaskKind::Magnitude;
    bool sound_gradient = false;
    audio::AudioFeatureSpec frames;  // n_fft, win_length, hop_length, window, center, pad_mode

    size_t Bins() const { return static_cast<size_t>(frames.n_fft / 2 + 1); }
    // The mask's values per frame: the bins, or twice as many for Complex.
    size_t MaskColumns() const { return kind == ApplyMaskModule::MaskKind::Complex ? 2 * Bins() : Bins(); }
};
// Empty, or the parameter that cannot be used and why.
std::string ReadApplyMask(const std::map<std::string, std::string>& parameters, ApplyMaskSettings& settings);
void KeepMaskFrames(const audio::AudioFeatureSpec& frames, std::map<std::string, std::string>& parameters);

// The audio feature node an Apply Mask's mask was made from, up its Mask pin's
// wires; null when none is. Compile takes the frames from it and Properties
// names it.
const ::gui::MLNode* MaskFeatureNodeOf(const ::gui::MLNode& apply_mask, const std::vector<::gui::MLNode>& nodes,
                                       const std::vector<::gui::NodeLink>& links);
// The words beside Kind: what the last layer before the mask gives, for a
// Spectrogram of `bins` frequencies.
std::string MaskKindNote(const ApplyMaskSettings& settings);

// Whether bringing a clip back is not exact at its end with these frames: a
// Hann window with a hop of half of it or more divides the last samples by a
// window close to 0.
bool InverseIsRoughAtTheEnd(const audio::AudioFeatureSpec& frames);

std::string ReadSiSdrLoss(const std::map<std::string, std::string>& parameters, bool& zero_mean);

// The Multi-Resolution STFT Loss's three resolutions, in milliseconds, so that
// they fit any sample rate.
struct StftLossSettings {
    struct Resolution {
        const char* name;    // "Short"
        const char* window;  // its parameters
        const char* hop;
        float window_ms = 0.0f;
        float hop_ms = 0.0f;
    };
    std::array<Resolution, 3> resolutions{{{"Short", "short_window_ms", "short_hop_ms", 10.0f, 2.0f},
                                           {"Middle", "middle_window_ms", "middle_hop_ms", 25.0f, 5.0f},
                                           {"Long", "long_window_ms", "long_hop_ms", 50.0f, 10.0f}}};
    MultiResolutionStftOptions options;  // convergence_weight, magnitude_weight
};
std::string ReadStftLoss(const std::map<std::string, std::string>& parameters, StftLossSettings& settings);
// In samples at `sample_rate`: windows and hops rounded to whole samples, each
// FFT the next power of two at or above its window (DefaultStftResolutions' rule).
std::vector<StftResolution> StftLossResolutions(const StftLossSettings& settings, int sample_rate);
// Why a resolution cannot be used at `sample_rate`; empty when all can.
std::string StftLossRefusal(const StftLossSettings& settings, int sample_rate);
// "At 16000 Hz: FFT 256, 512 and 1024. In milliseconds, so they fit any sample
// rate."; without the first sentence for a rate that is not known (0).
std::string StftLossRateNote(const StftLossSettings& settings, int sample_rate);

}  // namespace cyxwiz
