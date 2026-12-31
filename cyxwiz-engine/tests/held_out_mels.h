#pragma once

// The Mels a trained speech model makes for held-out recordings, from each
// recording's own durations and pitch (TOFIX251 251.20b): the forward Evaluate
// and Run Test read, so the frames line up with the recording's one by one.
// Its error is the Mel loss; its detail is how far neighbouring bins differ, in
// the recording and in what the model makes: a model that averages over what
// the text does not tell makes a smooth Mel.

#include "../src/core/audio_normalize.h"
#include "../src/core/executable_model.h"
#include "../src/core/normalize_divisor.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/recordings_batcher.h"
#include "../src/core/training_pass.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace cyxwiz::test::held_out {

struct Mel {
    size_t row = 0;  // of the set
    size_t frames = 0, bins = 0;
    std::vector<float> made, recorded;  // [frames, bins], as the loss reads them
};

// Every recording of `phase` (the first `most` of them) through `model`; `loss`
// is the index in config.losses of the one on the audio whose prediction is
// wanted. The batcher's fitted steps are prepared.
inline std::vector<Mel> MelsOf(IExecutableModel& model, const TrainingConfiguration& config, RecordingsBatcher& batcher,
                               BatcherPhase phase, size_t loss, size_t most = static_cast<size_t>(-1)) {
    std::vector<Mel> mels;
    model.SetTraining(false);
    batcher.PrepareData();
    batcher.SetPhase(phase);
    batcher.Reset();
    TrainingPassBatches batches(batcher, config);
    TrainingStepInput step;
    while (mels.size() < most && batches.Next(step)) {
        Tensor made = ForwardStep(model, config, step);
        if (loss > 0) made = model.Prediction(loss);
        const BatchField* audio = step.batch->FindField(kSpeechAudioField);
        if (!audio || made.Shape() != audio->values.Shape())
            throw std::runtime_error("the loss's prediction is not a Mel as wide and long as the recordings'");
        const size_t frames = made.Shape()[1], bins = made.Shape()[2];
        const float* ours = made.ReadData<float>();
        const float* theirs = audio->values.ReadData<float>();
        const int32_t* own = audio->lengths.ReadData<int32_t>();
        for (size_t b = 0; b < step.size && mels.size() < most; ++b) {
            Mel mel;
            mel.row = static_cast<size_t>(step.batch->row_ids.at(b));
            mel.frames = static_cast<size_t>(own[b]);
            mel.bins = bins;
            const size_t from = b * frames * bins, count = mel.frames * bins;
            mel.made.assign(ours + from, ours + from + count);
            mel.recorded.assign(theirs + from, theirs + from + count);
            mels.push_back(std::move(mel));
        }
    }
    return mels;
}

// Both Mels before Normalize (`transform`, with the run's fitted steps).
inline void UndoNormalize(std::vector<Mel>& mels, const RoleTransform* transform, const std::vector<FittedStep>& steps) {
    if (mels.empty() || !transform || !transform->normalize) return;
    const size_t bins = mels.front().bins;
    std::vector<float> mean(bins, transform->norm_mean), scale(bins, NormalizeDivisor(transform->norm_std));
    if (transform->statistics == "per_bin") {
        const FittedStep* step = FindFittedStep(steps, kAudioBinStatistics);
        if (!step) throw std::runtime_error("the statistics of Normalize were not kept with the model");
        af::array means, scales;
        AudioBinValues(AudioBinStatisticsOf(*step), means, scales);
        if (static_cast<size_t>(means.elements()) != bins)
            throw std::runtime_error("the statistics of Normalize are of another number of bins");
        means.host(mean.data());
        scales.host(scale.data());
    }
    for (Mel& mel : mels)
        for (auto* values : {&mel.made, &mel.recorded})
            for (size_t i = 0; i < values->size(); ++i) (*values)[i] = (*values)[i] * scale[i % bins] + mean[i % bins];
}

// The mean absolute difference over every real value: L1 Loss's.
inline double MeanError(const std::vector<Mel>& mels) {
    double sum = 0.0;
    size_t count = 0;
    for (const Mel& mel : mels) {
        for (size_t i = 0; i < mel.made.size(); ++i) sum += std::fabs(static_cast<double>(mel.made[i]) - mel.recorded[i]);
        count += mel.made.size();
    }
    return count ? sum / static_cast<double>(count) : 0.0;
}

struct Detail {
    double made = 0.0, recorded = 0.0;
};

// The mean absolute difference between neighbouring bins from `from` up to
// `to`, over the frames of each recording that are not quiet: within 4 of its
// loudest one's mean (natural log Mels, Normalize undone). The recording says
// which frames, so both are over the same ones.
inline Detail DetailOf(const std::vector<Mel>& mels, size_t from, size_t to) {
    Detail detail;
    size_t count = 0;
    for (const Mel& mel : mels) {
        std::vector<double> level(mel.frames, 0.0);
        for (size_t i = 0; i < mel.recorded.size(); ++i)
            level[i / mel.bins] += mel.recorded[i] / static_cast<double>(mel.bins);
        const double loudest = level.empty() ? 0.0 : *std::max_element(level.begin(), level.end());
        for (size_t f = 0; f < mel.frames; ++f) {
            if (level[f] <= loudest - 4.0) continue;
            for (size_t k = f * mel.bins + from; k + 1 < f * mel.bins + std::min(to, mel.bins); ++k, ++count) {
                detail.made += std::fabs(static_cast<double>(mel.made[k + 1]) - mel.made[k]);
                detail.recorded += std::fabs(static_cast<double>(mel.recorded[k + 1]) - mel.recorded[k]);
            }
        }
    }
    if (count) {
        detail.made /= static_cast<double>(count);
        detail.recorded /= static_cast<double>(count);
    }
    return detail;
}

}  // namespace cyxwiz::test::held_out
