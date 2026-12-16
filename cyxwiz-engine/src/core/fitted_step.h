#pragma once

// A step fitted on the Train rows (TOFIX251 251.7): what it learnt from them is
// part of the model's input, so the run keeps it with its checkpoints
// (preparation.json, "fitted_steps") and every reader takes it from there: Run
// Test, a warm start and a resume use the model's, never fit again. Fit on the
// Train view, keep the state, Apply on every batch.
//
// The kinds: Normalize's statistics per feature bin over the real frames of
// the Train clips (kAudioBinStatistics), and Normalize's values measured from
// the training rows (kNormalizeTrainingStatistics, normalize_from_training.h).

#include <nlohmann/json_fwd.hpp>

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz {

struct FittedStep {
    std::string kind;      // which step: kAudioBinStatistics
    std::string node;      // the graph node it belongs to, by name (for messages)
    size_t fitted_on = 0;  // the Train rows it was fitted on
    std::map<std::string, std::vector<double>> state;  // the kind's numbers, by name
    // The kind's words, by name (what fitted_on counts, when it was fitted);
    // empty for most kinds.
    std::map<std::string, std::string> words;
};

inline constexpr const char* kAudioBinStatistics = "audio_bin_statistics";
inline constexpr const char* kNormalizeTrainingStatistics = "normalize_training_statistics";

// Normalize's statistics of each feature bin: the population mean and standard
// deviation over the real frames of the Train clips, computed in float64 where
// the device has it. A bin whose values are all the same gets std 1.
struct AudioBinStatistics {
    std::vector<double> mean;
    std::vector<double> std;
    size_t frames = 0;  // the real frames they are over
};

nlohmann::json FittedStepsToJson(const std::vector<FittedStep>& steps);
// Throws when a step misses a field.
std::vector<FittedStep> FittedStepsFromJson(const nlohmann::json& j);

// The step of `kind`, or null.
const FittedStep* FindFittedStep(const std::vector<FittedStep>& steps, const std::string& kind);

FittedStep AudioBinStatisticsStep(const AudioBinStatistics& statistics, const std::string& node, size_t clips);
// Throws when the state is not one (a bin count of 0, or the two lists of
// different lengths).
AudioBinStatistics AudioBinStatisticsOf(const FittedStep& step);

}  // namespace cyxwiz
