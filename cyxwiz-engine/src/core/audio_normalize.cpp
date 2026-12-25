#include "audio_normalize.h"

#include "audio_features.h"
#include "graph_compiler.h"
#include "normalize_divisor.h"
#include "role_transform.h"

#include <arrayfire.h>

#include <stdexcept>
#include <utility>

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

void AudioNormalizer::Set(const RoleTransform& transform) {
    statistics_ = transform.normalize ? transform.statistics : "none";
    if (statistics_ != "per_bin") bins_.reset();
    mean_ = transform.norm_mean;
    std_ = NormalizeDivisor(transform.norm_std);
}

void AudioNormalizer::SetBins(AudioBinStatistics statistics) {
    bins_ = std::move(statistics);
    device_ = -1;
}

const FittedStep* AudioNormalizer::TakeBins(const std::vector<FittedStep>& fitted, size_t bins) {
    const FittedStep* step = FindFittedStep(fitted, kAudioBinStatistics);
    if (!step) return nullptr;
    AudioBinStatistics statistics = AudioBinStatisticsOf(*step);
    if (statistics.mean.size() != bins)
        throw std::runtime_error("the per-bin statistics the model was trained with are for " +
                                 std::to_string(statistics.mean.size()) + " bins, and the features have " +
                                 std::to_string(bins) + " here: train again");
    SetBins(std::move(statistics));
    return step;
}

af::array AudioNormalizer::Apply(const af::array& features, const std::vector<int32_t>& own_frames,
                                 const AudioPreprocessingConfig& made_by) {
    if (statistics_ == "none") return features;  // 0 after each clip's own frames already
    const dim_t bins = features.dims(0), frames = features.dims(1);
    const af::array mask = AudioFrameMask(own_frames, bins, frames);
    af::array scaled;
    if (statistics_ == "per_clip") {
        // The population mean and std of each clip's own frames; a clip whose
        // values are all the same is only centred. With deltas, each block
        // (the feature, its deltas, its delta-deltas) by its own, and each
        // extra value (a loudness, a frequency in Hz) by its own: their
        // values lie on other scales.
        const auto per_clip = [&](const af::array& block, const af::array& block_mask) {
            const auto over = [&](const af::array& per) {
                return af::tile(per, static_cast<unsigned>(block.dims(0)), static_cast<unsigned>(frames));
            };
            const af::array count = af::sum(af::sum(block_mask, 0), 1);  // (1, 1, clips): the clip's real values
            const af::array mean = af::sum(af::sum(block * block_mask, 0), 1) / count;
            const af::array centred = (block - over(mean)) * block_mask;
            const af::array variance = af::sum(af::sum(centred * centred, 0), 1) / count;
            return centred / over(af::select(variance > 1e-8f, af::sqrt(variance), 1.0));
        };
        const auto width = static_cast<dim_t>(AudioFeatureBaseBins(made_by));
        const dim_t in_blocks =
            made_by.has_feature_node ? width * static_cast<dim_t>(AudioFeatureBlocks(made_by)) : bins;
        if (bins == width || !made_by.has_feature_node) {
            scaled = per_clip(features, mask);
        } else {
            for (dim_t first = 0; first < bins;) {
                const dim_t next = first + (first < in_blocks ? width : 1);
                const af::seq rows(static_cast<double>(first), static_cast<double>(next - 1));
                af::array part = per_clip(features(rows, af::span, af::span), mask(rows, af::span, af::span));
                part.eval();
                scaled = first == 0 ? part : af::join(0, scaled, part);
                first = next;
            }
        }
    } else if (statistics_ == "per_bin") {
        if (!bins_) throw std::runtime_error("Normalize scales by per-bin statistics, and it was given none");
        // Up once per device, as float: every batch scales by them there (a
        // prefetch worker assembles the batches on the run's device, maybe not
        // the one they were fitted or read on).
        if (device_ != af::getDevice()) {
            af::array mean, std_dev;
            AudioBinValues(*bins_, mean, std_dev);
            bin_mean_ = std::make_shared<const af::array>(mean);
            bin_std_ = std::make_shared<const af::array>(std_dev);
            device_ = af::getDevice();
        }
        scaled = NormalizeAudio(features, *bin_mean_, *bin_std_);
    } else {
        scaled = NormalizeAudio(features, mean_, std_);  // same
    }
    return scaled * mask;
}

}  // namespace cyxwiz
