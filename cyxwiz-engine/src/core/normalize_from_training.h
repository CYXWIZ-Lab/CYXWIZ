#pragma once

// Normalize from the training rows (TOFIX253 Part B, IMG-05): at the start of
// every run the mean and std are measured on the Train part of the Data Split
// only, the same values go to validation and test, and they are kept with the
// trained model (its checkpoints, as one of the run's fitted steps, and the
// .cyxmodel), so Run Test and a supplied test file (from the checkpoint) reuse
// them, and a resume or a warm start takes its checkpoint's; serving a
// .cyxmodel with them is TOFIX188's. A new run measures again.
//
//   images  - from the prepared images (Resize and the fixed steps done), as
//             Data Studio's Channel statistics measure them: one value or one
//             per channel;
//   tables  - from the Train rows as validation sees them before Normalize:
//             one value over every feature value.
// Audio has its own Train statistics (Per bin, fitted_step.h): Compile
// refuses this choice on audio, whose padding would count.

#include "fitted_step.h"
#include "graph_compiler.h"

#include <array>
#include <optional>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz {

class IBatcher;

// The muted note under Per in Properties.
extern const char* const kNormalizeFromTrainingNote;

// The refusal for audio: its own statistics are fitted on the Train clips'
// real frames (Per bin); measured here, every clip's padding would count.
extern const char* const kNormalizeTrainingNotForAudio;

// Whether the data can be measured from its training rows: the one check
// Compile and the run start share. Images and tables (in memory or on disk)
// can; audio, sparse features and sequence (token) batches cannot. "" when
// nothing says it cannot (data not loaded yet, batches that cannot be read
// back: the run start finds out from its batcher); else the refusal in words.
std::string NormalizeMeasureRefusal(DatasetStorageKind train_storage, bool sequence_batches, bool sparse_features);
// The refusal when the data cannot be measured, `why` in brackets.
std::string NormalizeCannotMeasureWords(const std::string& why);

// Measures the statistics on the Train part of `train` into `pre`
// (norm_mean / norm_std, or norm_channel_mean / norm_channel_std per channel)
// and records what they were measured on. False with `error` when the
// batcher cannot reach its Train items or the values do not vary.
bool MeasureNormalizationOnTrain(IBatcher& train, GraphPreprocessingConfig& pre, std::string& error);

// Gives a batcher the statistics in `pre` through its role transform (the one
// it reads with, Normalize's values replaced; set again before its first
// batch): one per channel to an image batcher when there are, else the one
// pair. Throws when the batcher has no role transform yet.
void ApplyNormalization(const GraphPreprocessingConfig& pre, IBatcher& batcher);

// The measured statistics as kept with the model (checkpoint metadata,
// .cyxmodel); "" when `pre` holds none measured.
std::string NormalizationJson(const GraphPreprocessingConfig& pre);
// Puts statistics kept with a model back into `pre` (Normalize from the
// training rows, measured). False with `error` when the text is not such
// statistics.
bool RestoreNormalization(const std::string& json, GraphPreprocessingConfig& pre, std::string* error = nullptr);

// The measured statistics as the run's fitted step (kNormalizeTrainingStatistics),
// kept with its checkpoints; nullopt when `pre` holds none measured.
std::optional<FittedStep> NormalizationStep(const GraphPreprocessingConfig& pre);
// Puts such a step back into `pre`. False with `error` when it is not one.
bool RestoreNormalization(const FittedStep& step, GraphPreprocessingConfig& pre, std::string* error = nullptr);

// Run Test (a supplied test file too) takes the values the model was trained
// with (`trained`, kept with it) into `config`, never measuring again. "" when
// ready; why not when `config` measures from the training rows and the model
// kept no measured values.
std::string TakeTrainedNormalization(const GraphPreprocessingConfig& trained, GraphPreprocessingConfig& config);

// What Properties shows for a Normalize node that measures from the training
// rows: the values the last run used, or the card before the first run.
struct NormalizeRunView {
    bool measured = false;
    std::vector<std::array<std::string, 3>> rows;  // channel, mean, std ("All values" for one pair)
    std::string footer;  // "from 20,000 training images of 25,000 · run of 2026-12-10 14:02"
    std::string card;    // before the first run
};
// `last_run`: the active model's preprocessing (null when none); `node_id`:
// the Normalize node shown; `images`: it sits on images (the card says how
// long measuring takes).
NormalizeRunView BuildNormalizeRunView(const GraphPreprocessingConfig* last_run, int node_id, bool images);

}  // namespace cyxwiz
