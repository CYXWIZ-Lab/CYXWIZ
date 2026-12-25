#include "compare_presentation.h"

#include "path_text.h"
#include "run_measure.h"
#include "sound_presentation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>

namespace cyxwiz::compare {

namespace {

constexpr const char* kDot = " \xC2\xB7 ";
// Less sound than this says little about a voice.
constexpr double kShortSeconds = 1.0;

std::string Fixed(double value, int decimals) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", decimals, value);
    return text;
}

std::string ScoreText(double score, bool cosine, int decimals) {
    if (cosine) return Fixed(score, decimals);
    char text[64];
    std::snprintf(text, sizeof(text), "%.*g", decimals + 1, score);
    return text;
}

std::string Hz(int rate) { return std::to_string(rate) + " Hz"; }

// "3 s", "0.25 s".
std::string Seconds(double seconds) {
    std::string text = Fixed(seconds, 2);
    text.erase(text.find_last_not_of('0') + 1);
    if (text.back() == '.') text.pop_back();
    return text + " s";
}

// How often, in round words before what it counts: "about 1 in 10", "almost no".
std::string HowOften(double share) {
    if (share >= 0.995) return "all";
    if (share >= 0.95) return "almost all";
    if (share > 0.3) return "about " + std::to_string(static_cast<int>(std::lround(share * 10.0))) + " in 10";
    if (share < 0.0005) return "almost no";
    double of = std::round(1.0 / share);
    if (of >= 100.0) {  // two figures are all it is good for
        const double step = std::pow(10.0, std::floor(std::log10(of)) - 1.0);
        of = std::round(of / step) * step;
    }
    return "about 1 in " + GroupedCount(static_cast<int64_t>(of));
}

std::string Capital(std::string text) {
    if (!text.empty() && text.front() >= 'a' && text.front() <= 'z') text.front() -= 'a' - 'A';
    return text;
}

std::string RateText(double rate) {
    return Fixed(rate * 100.0, 1) + " %";
}

bool FromTest(const VoiceModel::Facts& facts, const Threshold& threshold) {
    return facts.scores && threshold && *threshold == facts.scores->threshold;
}

std::string WhomTested(const VoiceModel::Facts& facts) {
    return facts.tested_on_others ? "people not in Train" : "its Test recordings";
}

}  // namespace

std::string ScoreText(double score, bool cosine) { return ScoreText(score, cosine, 2); }

Threshold TestThreshold(const VoiceModel::Facts& facts) {
    return facts.scores ? Threshold(facts.scores->threshold) : std::nullopt;
}

model_window::Description Describe(const VoiceModel::Facts& facts, const std::string& device) {
    model_window::Description model;
    model.checkpoint = facts.checkpoint;
    if (facts.numbers > 0) model.line = GroupedCount(static_cast<int64_t>(facts.numbers)) + " numbers a voice" + kDot;
    model.line += Hz(facts.sample_rate) + kDot +
                  (facts.scores ? "equal error rate " + RateText(facts.scores->equal_error_rate) + " on " + WhomTested(facts)
                                : std::string("not tested yet"));
    std::string test;
    if (const auto& scores = facts.scores)
        test = Counted(static_cast<int64_t>(scores->rows), "recording") + " of " +
               GroupedCount(static_cast<int64_t>(scores->classes)) + " people, " +
               Counted(static_cast<int64_t>(scores->Pairs()), "pair");
    model.details = {
        {"The voice", "the numbers of '" + facts.embedding_layer + "'"},
        {"Compared by", facts.cosine ? "the cosine: 1 is the same direction" : "the distance: 0 is the same voice"},
        {"Hears", facts.clip_seconds <= 0.0 ? std::string("each recording whole")
                  : facts.clip_mode == AudioClipMode::Head
                      ? "the first " + Seconds(facts.clip_seconds) + " of each recording"
                      : Seconds(facts.clip_seconds) + " from the middle of each recording"},
        {"Test", test},
        {"Detection cost", facts.scores ? Fixed(facts.scores->min_detection_cost, 2) + " (P 0.01, as papers report it)" : ""},
        {"Device", device}};
    model.checks = {"The stored weights fit the stored graph",
                    "A recording becomes the model's input as the recordings did in training"};
    return model;
}

std::vector<std::string> ThresholdTexts(const VoiceModel::Facts& facts, const Threshold& threshold) {
    const std::string effect = std::string(facts.cosine ? "Higher" : "Lower") +
                               ": fewer strangers taken for the same person, more real matches missed.";
    if (FromTest(facts, threshold)) return {"From the model's Test: both mistakes are equally likely here. " + effect};
    if (facts.scores)
        return {"Typed here. The model's Test gives " + ScoreText(facts.scores->threshold, facts.cosine) +
                ", where both mistakes are equally likely. " + effect};
    const std::string scale = facts.cosine ? "The score goes from -1 to 1, and 1 is the same direction. "
                                           : "The score is a distance from 0 up, and 0 is the same voice. ";
    std::string why = "This model has no threshold of its own: " + facts.no_scores + ".";
    if (!threshold) return {std::move(why), "Or type one. " + scale + effect};
    return {"Typed here. " + scale + effect, std::move(why)};
}

std::vector<std::string> HowSureTexts(const VoiceModel::Facts& facts, const Threshold& threshold) {
    if (!facts.scores || !threshold)
        return {std::string("Without a Test nobody knows how often this model is wrong. ") + kNotProof};
    const std::string on = facts.tested_on_others ? ", on people the model never heard. "
                                                  : ", on the recordings of its Test. Where those people are in Train "
                                                    "too, others are harder. ";
    const PairMistakes wrong = PairMistakesAt(*facts.scores, *threshold);
    std::string text;
    if (FromTest(facts, threshold)) {
        const std::string often = HowOften(wrong.two_for_one);
        text = Capital(often) + " answers " + (often.rfind("about 1 in", 0) == 0 ? "is" : "are") + " wrong at this threshold";
    } else {
        text = "At this threshold " + HowOften(wrong.two_for_one) + " pairs of different people are taken for one person, "
               "and " + HowOften(wrong.one_for_two) + " pairs of the same person are missed";
    }
    return {text + on + kNotProof};
}

std::vector<std::string> BetterAnswersTexts(const VoiceModel::Facts& facts) {
    std::vector<std::string> texts = {"Add more recordings of Voice 1: their numbers are averaged. Three seconds of "
                                      "speech or more in each is best."};
    if (facts.clip_seconds > 0.0)
        texts.push_back("This model hears " + Seconds(facts.clip_seconds) + " of a recording" +
                        (facts.clip_mode == AudioClipMode::Head ? ", from its start." : ", from its middle."));
    return texts;
}

std::string SampleRateText(const VoiceModel::Facts& facts) {
    return "Recordings are changed to the model's " + Hz(facts.sample_rate) + ". Your files are never changed.";
}

std::string NotTaken(const TwoVoices& voices, int voice, const std::filesystem::path& file) {
    const std::string name = PathText(file.filename());
    const auto& own = voice == 1 ? voices.voice1 : voices.voice2;
    const auto& other = voice == 1 ? voices.voice2 : voices.voice1;
    if (HoldsRecording(own, file)) return name + " is already in Voice " + std::to_string(voice) + ".";
    if (HoldsRecording(other, file))
        return name + " is already in Voice " + std::to_string(3 - voice) +
               ", and a recording always fits itself. Choose another one, or take it out there first.";
    return {};
}

std::string CompareBlocker(const CompareSession::Status& now, const std::vector<Listed>& voice1,
                           const std::vector<Listed>& voice2, const std::string& device_busy) {
    std::string input;
    if (voice1.empty()) input = "Add a recording of Voice 1";
    else if (voice2.empty()) input = "Choose a recording for Voice 2";
    for (const auto* voice : {&voice1, &voice2})
        for (const Listed& listed : *voice)
            if (input.empty() && !listed.recording->error.empty())
                input = listed.recording->name + " cannot be read: take it out or choose another";
    return model_window::RunBlocker(now, "a speaker model", input, device_busy, "compare");
}

std::string ShortRecordingsNote(const std::vector<Listed>& voice1, const std::vector<Listed>& voice2) {
    std::vector<std::string> names;
    for (const auto* voice : {&voice1, &voice2})
        for (const Listed& listed : *voice)
            if (listed.recording->error.empty() && listed.seconds >= 0.0 && listed.seconds < kShortSeconds)
                names.push_back(listed.recording->name);
    if (names.empty()) return {};
    return (names.size() == 1 ? names.front() + " has" : std::to_string(names.size()) + " recordings have") +
           " less than a second of sound: an answer from so little is weak.";
}

Answer AnswerOf(const ComparedVoices* result, const TwoVoices& voices, const VoiceModel::Facts& facts,
                const Threshold& threshold) {
    Answer answer;
    if (!result) return answer;
    if (!(result->voices == voices)) {
        answer.outdated = "The recordings are not those of the last answer. Press Compare.";
        return answer;
    }
    if (!threshold) {
        answer.kind = Answer::Kind::NoThreshold;
        answer.headline = "Score " + ScoreText(result->score, facts.cosine);
        answer.line = "no threshold to judge it by: type one, or run a Test";
        return answer;
    }
    PairScores rule;
    rule.cosine = facts.cosine;
    const bool same = rule.TakesForOneAt(result->score, *threshold);
    answer.kind = same ? Answer::Kind::Same : Answer::Kind::Different;
    answer.headline = same ? "Same person" : "Different people";
    // More figures where two would show both alike.
    int decimals = 2;
    std::string score, limit;
    do {
        score = ScoreText(result->score, facts.cosine, decimals);
        limit = ScoreText(*threshold, facts.cosine, decimals);
    } while (score == limit && result->score != *threshold && ++decimals <= 6);
    answer.line = "Score " + score + ", threshold " + limit;
    return answer;
}

PairScoresChart ChartOf(const VoiceModel::Facts& facts, const Threshold& threshold, const Answer& answer, double score) {
    if (!facts.scores) return {};
    PairScoresChart chart = PairScoresChartOf(*facts.scores);
    chart.title = "Test pairs of this model:";
    if (threshold) chart.threshold = *threshold;
    if (answer.kind == Answer::Kind::Same || answer.kind == Answer::Kind::Different)
        chart.mark = {score, ScoreText(score, facts.cosine), answer.kind == Answer::Kind::Same};
    return chart;
}

}  // namespace cyxwiz::compare
