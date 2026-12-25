// What the window Compare Voices says (compare_presentation.h; TOFIX251
// 251.21e), in the words of the approved board: the model's line and facts, the
// threshold and how sure an answer is (from the Test, typed, without a Test, by
// the distance), the answer and when it is over, which recordings are taken,
// why Compare is off, and the picture of the Test pairs with the score marked.
// No device, no model.

#include "../src/core/compare_presentation.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace compare = cyxwiz::compare;
using namespace cyxwiz;
using Kind = compare::Answer::Kind;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

void Same(const std::string& got, const std::string& expected) {
    Check(got == expected, "'" + expected + "'" + (got == expected ? "" : ", got '" + got + "'"));
}
void Same(const std::vector<std::string>& got, const std::vector<std::string>& expected) {
    Check(got.size() == expected.size(), std::to_string(expected.size()) + " paragraphs, got " + std::to_string(got.size()));
    for (size_t i = 0; i < got.size() && i < expected.size(); ++i) Same(got[i], expected[i]);
}
bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// Ten steps of a tenth: the pairs of two people below, those of one above, and
// both between 0.3 and 0.5.
PairScores BoardScores() {
    PairScores s;
    s.cosine = s.people = true;
    s.rows = 240;
    s.classes = 6;
    s.equal_error_rate = 0.098;
    s.threshold = 0.37;
    s.min_detection_cost = 0.61;
    s.from = 0.0;
    s.to = 1.0;
    s.other = {100, 300, 400, 100, 100, 0, 0, 0, 0, 0};
    s.same = {0, 0, 0, 5, 15, 20, 30, 20, 10, 0};
    s.other_pairs = 1000;
    s.same_pairs = 100;
    return s;
}

// The board's model.
VoiceModel::Facts BoardModel() {
    VoiceModel::Facts facts;
    facts.checkpoint = fs::path("runs") / "voices-22-people" / "best-0022";
    facts.embedding_layer = "Voice";
    facts.numbers = 192;
    facts.tested_on_others = true;
    facts.sample_rate = 16000;
    facts.clip_mode = AudioClipMode::Head;
    facts.clip_seconds = 3.0;
    facts.scores = BoardScores();
    return facts;
}
VoiceModel::Facts WithoutTest() {
    VoiceModel::Facts facts = BoardModel();
    facts.scores.reset();
    facts.no_scores = "no whole Test of it was kept. Run Train > Test > Run Test with it, then choose it again";
    return facts;
}
VoiceModel::Facts ByDistance() {
    VoiceModel::Facts facts = BoardModel();
    facts.cosine = facts.scores->cosine = false;
    facts.scores->threshold = 1.2345;
    facts.scores->to = 2.0;
    return facts;
}

const TwoVoices kVoices = {{fs::path("a") / "one.wav", fs::path("a") / "two.wav"}, {fs::path("b") / "asked.wav"}};
ComparedVoices Scored(double score) { return {kVoices, score}; }

void TestModel() {
    std::puts("the model");
    const auto model = compare::Describe(BoardModel(), "CPU \xC2\xB7 Intel");
    Same(model.line, "192 numbers a voice \xC2\xB7 16000 Hz \xC2\xB7 equal error rate 9.8 % on people not in Train");
    const std::vector<std::pair<std::string, std::string>> facts = {
        {"The voice", "the numbers of 'Voice'"},
        {"Compared by", "the cosine: 1 is the same direction"},
        {"Hears", "the first 3 s of each recording"},
        {"Test", "240 recordings of 6 people, 1,100 pairs"},
        {"Detection cost", "0.61 (P 0.01, as papers report it)"},
        {"Device", "CPU \xC2\xB7 Intel"}};
    Check(model.details.size() == facts.size(), "its facts");
    for (size_t i = 0; i < facts.size() && i < model.details.size(); ++i) {
        Check(model.details[i].key == facts[i].first, facts[i].first);
        Same(model.details[i].value, facts[i].second);
    }
    Same(compare::Describe(WithoutTest(), "").line, "192 numbers a voice \xC2\xB7 16000 Hz \xC2\xB7 not tested yet");
    auto same_people = BoardModel();
    same_people.tested_on_others = false;
    same_people.clip_mode = AudioClipMode::Whole;
    same_people.clip_seconds = 0.0;
    const auto whole = compare::Describe(same_people, "");
    Check(Has(whole.line, "9.8 % on its Test recordings"), "rows apart: no word of people it never heard");
    Same(whole.details[2].value, "each recording whole");
    Same(compare::SampleRateText(BoardModel()), "Recordings are changed to the model's 16000 Hz. Your files are never changed.");
    Same(compare::BetterAnswersTexts(BoardModel()),
         {"Add more recordings of Voice 1: their numbers are averaged. Three seconds of speech or more in each is best.",
          "This model hears 3 s of a recording, from its start."});
    Check(compare::BetterAnswersTexts(same_people).size() == 1, "a model of whole recordings hears all of them");
}

void TestThreshold() {
    std::puts("the threshold, and how sure");
    const auto facts = BoardModel();
    const auto own = compare::TestThreshold(facts);
    Check(own && *own == 0.37, "the Test's threshold is used at first");
    Same(compare::ThresholdTexts(facts, own),
         {"From the model's Test: both mistakes are equally likely here. Higher: fewer strangers taken for the same "
          "person, more real matches missed."});
    Same(compare::HowSureTexts(facts, own), {"About 1 in 10 answers is wrong at this threshold, on people the model never "
                                             "heard. Not proof of who someone is."});
    // At 0.45: 50 of 1000 strangers above, 5 + 7.5 of 100 matches below.
    const auto wrong = PairMistakesAt(*facts.scores, 0.45);
    Check(std::fabs(wrong.two_for_one - 0.05) < 1e-9 && std::fabs(wrong.one_for_two - 0.125) < 1e-9,
          "another threshold's mistakes are counted from the Test's pairs");
    Same(compare::ThresholdTexts(facts, 0.45),
         {"Typed here. The model's Test gives 0.37, where both mistakes are equally likely. Higher: fewer strangers taken "
          "for the same person, more real matches missed."});
    Same(compare::HowSureTexts(facts, 0.45),
         {"At this threshold about 1 in 20 pairs of different people are taken for one person, and about 1 in 8 pairs of "
          "the same person are missed, on people the model never heard. Not proof of who someone is."});
    Check(Has(compare::HowSureTexts(facts, 0.95)[0], "almost no pairs of different people") &&
              Has(compare::HowSureTexts(facts, 0.95)[0], "and all pairs of the same person are missed"),
          "at the ends: almost no, and all");
    auto most = facts;
    most.scores->same.assign(most.scores->same.size(), 0);
    most.scores->same.front() = 97;
    most.scores->same.back() = 3;
    most.scores->same_pairs = 100;
    Check(Has(compare::HowSureTexts(most, 0.45)[0], "and almost all pairs of the same person are missed"),
          "97 of 100 are almost all: " + compare::HowSureTexts(most, 0.45)[0]);

    const auto none = WithoutTest();
    Check(!compare::TestThreshold(none), "without a Test there is none");
    Same(compare::ThresholdTexts(none, std::nullopt),
         {"This model has no threshold of its own: no whole Test of it was kept. Run Train > Test > Run Test with it, then "
          "choose it again.",
          "Or type one. The score goes from -1 to 1, and 1 is the same direction. Higher: fewer strangers taken for the "
          "same person, more real matches missed."});
    for (const compare::Threshold& threshold : {compare::Threshold(), compare::Threshold(0.5)})
        Same(compare::HowSureTexts(none, threshold),
             {"Without a Test nobody knows how often this model is wrong. Not proof of who someone is."});

    const auto distance = ByDistance();
    Check(Has(compare::ThresholdTexts(distance, 1.2345)[0], "Lower: fewer strangers"), "by the distance, lower is stricter");
    // At 0.8, a step of 0.2 later: strangers below it, matches above it.
    const auto by = PairMistakesAt(*distance.scores, 0.8);
    Check(std::fabs(by.two_for_one - 0.9) < 1e-9 && std::fabs(by.one_for_two - 0.95) < 1e-9, "and so are its mistakes");
}

void TestAnswer() {
    std::puts("the answer");
    const auto facts = BoardModel();
    const auto same = Scored(0.7134), other = Scored(0.12), close = Scored(0.3712);
    auto answer = compare::AnswerOf(&same, kVoices, facts, 0.37);
    Check(answer.kind == Kind::Same, "0.71 is over 0.37");
    Same(answer.headline, "Same person");
    Same(answer.line, "Score 0.71, threshold 0.37");
    answer = compare::AnswerOf(&other, kVoices, facts, 0.37);
    Check(answer.kind == Kind::Different, "0.12 is under it");
    Same(answer.headline, "Different people");
    Same(compare::AnswerOf(&close, kVoices, facts, 0.37).line, "Score 0.371, threshold 0.370");
    Check(compare::AnswerOf(&same, kVoices, facts, 0.8).kind == Kind::Different, "another threshold, another answer");

    answer = compare::AnswerOf(&same, kVoices, WithoutTest(), std::nullopt);
    Check(answer.kind == Kind::NoThreshold && answer.headline == "Score 0.71" && Has(answer.line, "type one, or run a Test"),
          "without a threshold: the score, and no verdict");
    const auto far = Scored(1.3), near = Scored(0.6);
    answer = compare::AnswerOf(&near, kVoices, ByDistance(), 1.2345);
    Check(answer.kind == Kind::Same && answer.line == "Score 0.6, threshold 1.23" &&
              compare::AnswerOf(&far, kVoices, ByDistance(), 1.2345).kind == Kind::Different,
          "by the distance: less is the same person (" + answer.line + ")");

    Check(compare::AnswerOf(nullptr, kVoices, facts, 0.37).kind == Kind::Nothing, "nothing before the first Compare");
    TwoVoices more = kVoices;
    more.voice1.push_back("three.wav");
    answer = compare::AnswerOf(&same, more, facts, 0.37);
    Check(answer.kind == Kind::Nothing && answer.outdated == "The recordings are not those of the last answer. Press Compare.",
          "another recording: the answer goes, and it says so");
}

void TestRecordings(const fs::path& root) {
    std::puts("recordings");
    const fs::path one = root / "one.wav", two = root / "two.wav";
    for (const auto& file : {one, two}) std::ofstream(file) << "x";
    const TwoVoices voices{{one}, {two}};
    const fs::path again = root / "sub" / ".." / "one.wav";
    fs::create_directories(root / "sub");
    Same(compare::NotTaken(voices, 1, again), "one.wav is already in Voice 1.");
    Same(compare::NotTaken(voices, 2, one), "one.wav is already in Voice 1, and a recording always fits itself. Choose "
                                            "another one, or take it out there first.");
    Same(compare::NotTaken(voices, 1, root / "three.wav"), "");

    CompareSession::Status now;
    const auto recording = [](const char* name, const char* error = "") {
        clip::Recording r;
        r.name = name;
        r.error = error;
        return r;
    };
    const auto good = recording("one.wav"), short_one = recording("short.wav"), bad = recording("words.wav", "not a sound");
    const compare::Listed listed{&good, 3.0}, brief{&short_one, 0.4}, unread{&bad, -1.0};
    Check(!compare::CompareBlocker(now, {listed}, {listed}, "").empty(), "no model: Compare is off");
    now.loaded = true;
    Same(compare::CompareBlocker(now, {}, {listed}, ""), "Add a recording of Voice 1");
    Same(compare::CompareBlocker(now, {listed}, {}, ""), "Choose a recording for Voice 2");
    Same(compare::CompareBlocker(now, {listed}, {unread}, ""), "words.wav cannot be read: take it out or choose another");
    Same(compare::CompareBlocker(now, {listed}, {brief}, ""), "");
    Check(!compare::CompareBlocker(now, {listed}, {brief}, "Training is using the device.").empty(), "the device is taken");
    Same(compare::ShortRecordingsNote({listed}, {brief}),
         "short.wav has less than a second of sound: an answer from so little is weak.");
    Same(compare::ShortRecordingsNote({listed, brief}, {brief}),
         "2 recordings have less than a second of sound: an answer from so little is weak.");
    Same(compare::ShortRecordingsNote({listed}, {unread}), "");
}

void TestChart() {
    std::puts("the picture");
    const auto facts = BoardModel();
    const auto same = Scored(0.7134);
    const auto chart = compare::ChartOf(facts, 0.37, compare::AnswerOf(&same, kVoices, facts, 0.37), same.score);
    Same(chart.title, "Test pairs of this model:");
    Check(chart.other_name == "different people" && chart.same_name == "the same person" && chart.axis == "cosine" &&
              chart.threshold == 0.37 && chart.at.size() == 10,
          "the Test's pairs, as Run Test draws them");
    Check(chart.mark && chart.mark->score == 0.7134 && chart.mark->text == "0.71" && chart.mark->same, "the score marked");
    Check(chart.other[2] == 1.0 && chart.same[6] == 1.0 && chart.other[1] == 0.75, "each kind drawn to its own height");
    const auto before = compare::ChartOf(facts, 0.5, {}, 0.0);
    Check(!before.mark && before.threshold == 0.5, "before an answer: no mark, the typed threshold");
    Check(compare::ChartOf(WithoutTest(), 0.5, {}, 0.0).Empty(), "without a Test: no picture");
}

}  // namespace

int main() {
    std::puts("test_compare_presentation");
    const fs::path root = fs::temp_directory_path() / "cyxwiz_test_compare_presentation";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    TestModel();
    TestThreshold();
    TestAnswer();
    TestRecordings(root);
    TestChart();
    fs::remove_all(root, ec);
    std::printf("%s\n", failures ? ("FAILED: " + std::to_string(failures) + " checks").c_str() : "all checks passed");
    return failures ? 1 : 0;
}
