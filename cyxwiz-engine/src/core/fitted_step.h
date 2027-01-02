#pragma once

// A step fitted on the Train rows (TOFIX251 251.7): what it learnt from them is
// part of the model's input, so the run keeps it with its checkpoints
// (preparation.json, "fitted_steps") and every reader takes it from there: Run
// Test, a warm start and a resume use the model's, never fit again. Fit on the
// Train view, keep the state, Apply on every batch.
//
// Kinds: Normalize's statistics per feature bin over the real frames of the
// Train clips (kAudioBinStatistics); Normalize's values measured from the
// training rows (kNormalizeTrainingStatistics, normalize_from_training.h); the
// mean and std of the speakers' pitch (kAudioPitchStatistics,
// pitch_statistics.h, TOFIX251 251.20b); a Text pin's characters
// (kTextCharacters, paired_speech_text.h, TOFIX251 251.11); a Category pin's
// values (kCategoryValues, part_reader.h); the columns a pin of every number
// column read (kNumberColumns, part_reader.h).

#include <nlohmann/json_fwd.hpp>

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

struct FittedStep {
    std::string kind;      // which step: kAudioBinStatistics
    std::string node;      // the graph node or the Data Loader's pin it belongs to, by name
    size_t fitted_on = 0;  // the Train rows it was fitted on
    std::map<std::string, std::vector<double>> state;  // the kind's numbers, by name
    // The kind's lists of text, by name (a vocabulary's tokens); written only
    // when there are any, so a step without them is the file it always was.
    std::map<std::string, std::vector<std::string>> text;
};

inline constexpr const char* kAudioBinStatistics = "audio_bin_statistics";
inline constexpr const char* kAudioPitchStatistics = "audio_pitch_statistics";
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
// Throws when a step misses a field ("text" may be absent: none). Kinds this
// Engine does not know are kept; their readers are a later Engine's.
std::vector<FittedStep> FittedStepsFromJson(const nlohmann::json& j);

// The step of `kind`, or null; the one of node or pin `of`, when it is given.
const FittedStep* FindFittedStep(const std::vector<FittedStep>& steps, std::string_view kind,
                                 std::optional<std::string_view> of = std::nullopt);

FittedStep AudioBinStatisticsStep(const AudioBinStatistics& statistics, const std::string& node, size_t clips);
// Throws when the state is not one (a bin count of 0, or the two lists of
// different lengths).
AudioBinStatistics AudioBinStatisticsOf(const FittedStep& step);

}  // namespace cyxwiz
