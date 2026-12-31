#pragma once

// Normalize on audio features, applied and undone: the formula and its inverse
// side by side, for the batches a model trains on (PreparedAudioReader), a
// recording a trained model reads (CleanModel) and the Mel a speech model makes
// (SpeakModel). Features are (bins, frames, clips) on the calling thread's
// ArrayFire device.

#include "fitted_step.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace af {
class array;
}

namespace cyxwiz {

struct AudioPreprocessingConfig;
struct RoleTransform;

// Same: one mean and one standard deviation for every bin. `std_dev` as
// NormalizeDivisor gives it (never 0).
af::array NormalizeAudio(const af::array& features, float mean, float std_dev);
af::array UndoNormalizeAudio(const af::array& normalized, float mean, float std_dev);

// Per bin: each bin by its own, (bins) values each (AudioBinValues).
af::array NormalizeAudio(const af::array& features, const af::array& mean, const af::array& std_dev);
af::array UndoNormalizeAudio(const af::array& normalized, const af::array& mean, const af::array& std_dev);

// The fitted statistics as the device reads them: float32 (bins), the means
// and the standard deviations.
void AudioBinValues(const AudioBinStatistics& statistics, af::array& mean, af::array& std_dev);

// A graph's Normalize node on the features of its clips, by its statistics:
// none, same (one mean and one standard deviation), per_clip (each clip's own
// real frames) or per_bin (fitted on the Train clips).
class AudioNormalizer {
public:
    // The node's part of the role transform. Statistics fitted before stay
    // only for per_bin.
    void Set(const RoleTransform& transform);
    const std::string& Statistics() const { return statistics_; }
    // per_bin: what it scales by; unset until given (and for the others).
    const std::optional<AudioBinStatistics>& Bins() const { return bins_; }
    void SetBins(AudioBinStatistics statistics);
    // Per bin: takes the statistics a checkpoint kept, for features of `bins`
    // bins (another count is refused). The step taken, or null when `fitted`
    // has none.
    const FittedStep* TakeBins(const std::vector<FittedStep>& fitted, size_t bins);

    // `features` scaled, the frames after each clip's own staying 0. `made_by`:
    // the feature node's settings, which say where its deltas and extra values
    // are.
    af::array Apply(const af::array& features, const std::vector<int32_t>& own_frames,
                    const AudioPreprocessingConfig& made_by);

private:
    std::string statistics_ = "none";
    float mean_ = 0.0f, std_ = 1.0f;  // same
    std::optional<AudioBinStatistics> bins_;
    // bins_ as float on the device that assembles the batches (device_; -1:
    // not uploaded yet).
    std::shared_ptr<const af::array> bin_mean_, bin_std_;
    int device_ = -1;
};

}  // namespace cyxwiz
