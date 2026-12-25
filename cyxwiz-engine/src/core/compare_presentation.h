#pragma once

// What the window Compare Voices says besides model_window_presentation.h: the
// model's facts, the threshold and how sure an answer is, the answer, and why
// Compare is off. Pure: no ImGui, no device, no model.

#include "clip_preview.h"
#include "compare_session.h"
#include "model_window_presentation.h"
#include "pair_scores_chart.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::compare {

// Its line: "192 numbers a voice · 16000 Hz · equal error rate 9.8 % on people not in Train".
model_window::Description Describe(const VoiceModel::Facts& facts, const std::string& device);

// The score from which on two voices are one person. Unset: the model has no
// Test, and none was typed.
using Threshold = std::optional<double>;
// The model's own, from its Test.
Threshold TestThreshold(const VoiceModel::Facts& facts);
// "0.37" of a cosine, "1.24" of a distance.
std::string ScoreText(double score, bool cosine);

// The settings beside the answer, each its own paragraphs.
std::vector<std::string> ThresholdTexts(const VoiceModel::Facts& facts, const Threshold& threshold);
std::vector<std::string> HowSureTexts(const VoiceModel::Facts& facts, const Threshold& threshold);
std::vector<std::string> BetterAnswersTexts(const VoiceModel::Facts& facts);
std::string SampleRateText(const VoiceModel::Facts& facts);
inline constexpr const char* kNotProof = "Not proof of who someone is.";

// Why `file` is not taken into `voice` (1 or 2) beside what the two hold; ""
// when it is. The files Choose put in Voice 2 replace what is there:
// `voices.voice2` then holds those taken before it.
std::string NotTaken(const TwoVoices& voices, int voice, const std::filesystem::path& file);

// A recording as the window lists it.
struct Listed {
    const clip::Recording* recording = nullptr;
    double seconds = -1.0;  // below 0: not known yet
};
// Why Compare is off, "" when it can be pressed.
std::string CompareBlocker(const CompareSession::Status& now, const std::vector<Listed>& voice1,
                           const std::vector<Listed>& voice2, const std::string& device_busy);
// "short.wav has less than a second of sound: ..."; "" when none is so short.
std::string ShortRecordingsNote(const std::vector<Listed>& voice1, const std::vector<Listed>& voice2);

// The answer for the voices in the window; Nothing while there is none for
// them (`outdated` says so of an answer for others).
struct Answer {
    enum class Kind { Nothing, Same, Different, NoThreshold };
    Kind kind = Kind::Nothing;
    std::string headline;  // "Same person", "Different people", "Score 0.71"
    std::string line;      // "Score 0.71, threshold 0.37"
    std::string outdated;
};
Answer AnswerOf(const ComparedVoices* result, const TwoVoices& voices, const VoiceModel::Facts& facts,
                const Threshold& threshold);

// The model's Test pairs with the threshold in use, and the answer's score
// marked; empty without a Test.
PairScoresChart ChartOf(const VoiceModel::Facts& facts, const Threshold& threshold, const Answer& answer, double score);

}  // namespace cyxwiz::compare
