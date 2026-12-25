#include "audio_normalize.h"

#include <arrayfire.h>

#include <vector>

namespace cyxwiz {

namespace {

// One value per bin, for every frame and clip of `features`.
af::array EveryFrame(const af::array& per_bin, const af::array& features) {
    return af::tile(per_bin, 1, static_cast<unsigned>(features.dims(1)), static_cast<unsigned>(features.dims(2)));
}

}  // namespace

af::array NormalizeAudio(const af::array& features, float mean, float std_dev) { return (features - mean) / std_dev; }

af::array UndoNormalizeAudio(const af::array& normalized, float mean, float std_dev) {
    return normalized * std_dev + mean;
}

af::array NormalizeAudio(const af::array& features, const af::array& mean, const af::array& std_dev) {
    return (features - EveryFrame(mean, features)) / EveryFrame(std_dev, features);
}

af::array UndoNormalizeAudio(const af::array& normalized, const af::array& mean, const af::array& std_dev) {
    return normalized * EveryFrame(std_dev, normalized) + EveryFrame(mean, normalized);
}

void AudioBinValues(const AudioBinStatistics& statistics, af::array& mean, af::array& std_dev) {
    std::vector<float> means, deviations;
    for (const double value : statistics.mean) means.push_back(static_cast<float>(value));
    for (const double value : statistics.std) deviations.push_back(static_cast<float>(value));
    mean = af::array(static_cast<dim_t>(means.size()), means.data());
    std_dev = af::array(static_cast<dim_t>(deviations.size()), deviations.data());
}

}  // namespace cyxwiz
