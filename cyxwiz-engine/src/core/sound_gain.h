#pragma once

// What a noise removal run is judged by (TOFIX251 251.21d): the SI-SDR gain,
// how much closer to the clean clip each sound is after the model than before
// it. For one clip it is the SI-SDR of the model's sound less that of the noisy
// one, both against the clean clip over its own samples, in dB; a pass's is the
// mean over its clips, each counting once.
//
// Two kinds of clip have no gain and are left out: one whose clean sound is
// silent (nothing to compare with), and one the Audio Augmentation added
// nothing to (its noisy sound is the clean one: an SI-SDR of up to 110 dB that
// no model can better, and that would outweigh every other clip).
//
// Summed on the device; read at the pass's end, and for a checkpoint inside an
// epoch.

#include "metric_accumulator.h"
#include "run_measure.h"

#include <cyxwiz/losses/audio.h>

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace cyxwiz {

struct Batch;
struct TrainingConfiguration;

inline constexpr const char* kSiSdrGainKey = "si_sdr_gain";

// The figures of its passes: "before_db" and "after_db" (Run Test's tiles),
// "clips" and "clips_left_out".
RunMeasure SiSdrGainMeasure();

// Whether the graph's SI-SDR Loss takes each clip's mean off first; false
// without one.
bool SiSdrZeroMean(const TrainingConfiguration& config);

// The SI-SDR of one recording against its clean one, over the first `samples`
// samples of both, in dB; nullopt when the clean one is silent there (nothing
// to compare with). On the calling thread's device.
std::optional<double> SiSdrOf(const std::vector<float>& sound, const std::vector<float>& clean, size_t samples,
                              bool zero_mean);

class SoundGain {
public:
    // Before the model, after it: each the sums of its clips' SI-SDR.
    using Totals = std::array<MetricTotals, 2>;

    // Each clip's mean is taken off first when the graph's SI-SDR Loss does.
    explicit SoundGain(const TrainingConfiguration& config);

    // A batch and the model's sound for it: the clean part, and the `sound`
    // part or, where the model reads the samples themselves, its audio.
    void Add(const Tensor& prediction, const Batch& batch);
    void Restore(const Totals& totals);
    Totals Read(std::string_view operation);
    RunMeasureValue Value(std::string_view operation);

private:
    bool zero_mean_ = false;
    SISDRLoss loss_;
    MetricAccumulator before_, after_;
};

}  // namespace cyxwiz
