// The jobs of the window Compare Voices (compare_session.h; TOFIX251 251.21e),
// and what the voice model does for it:
//
//   - Two voices compared on a worker, with the stages told: the cosine between
//     the means of their recordings' embeddings, each brought to length 1.
//   - A recording that was heard is not heard again, unless the file changed.
//   - A model whose Test compares by the distance: the distance between the
//     means of the embeddings as the layer gives them.
//   - Refused in plain words, with the recording's name: none chosen, the same
//     one in both voices, one that is missing, no sound, silent, or too short.
//   - Cancel, an error and then a good run.
//   - A model that is no speaker model; one without a Test, and with one.
//
// Checkpoints of the graphs' first weights, no training. Runs on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "model_session_test_util.h"
#include "oracle/training_oracle_test.h"
#include "speaker_checkpoint_test_util.h"

#include "../src/core/async_task_manager.h"
#include "../src/core/compare_session.h"
#include "../src/core/project_cache_dir.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace made_of = cyxwiz::test::speaker_checkpoint;
using cyxwiz::CompareSession;
using cyxwiz::TwoVoices;
using cyxwiz::VoiceModel;
using cyxwiz::test::Stages;
using made_of::kRate;
using Job = CompareSession::Job;
using Rows = std::vector<std::vector<float>>;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

CompareSession::Status Over(const CompareSession& session) {
    Check(cyxwiz::test::JobOver(session), "the job ended within 5 minutes");
    return session.Now();
}

double Length(const std::vector<double>& v) {
    double sum = 0.0;
    for (const double value : v) sum += value * value;
    return std::sqrt(sum);
}
// The mean of the rows, each brought to length 1 first when `unit`.
std::vector<double> Mean(const Rows& rows, bool unit) {
    std::vector<double> mean(rows.front().size(), 0.0);
    for (const auto& row : rows) {
        const double length = unit ? Length({row.begin(), row.end()}) : 1.0;
        for (size_t i = 0; i < row.size(); ++i) mean[i] += row[i] / length / static_cast<double>(rows.size());
    }
    return mean;
}
double Cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum / (Length(a) * Length(b));
}
double Distance(std::vector<double> a, const std::vector<double>& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] -= b[i];
    return Length(a);
}

struct Files {
    fs::path root, checkpoint;
    fs::path first, second, third, other;  // recordings
};

const std::vector<std::string> kHeard = {"Reading the recordings", "Hearing the recordings"};

fs::path Written(const fs::path& file, const std::vector<float>& samples) {
    cyxwiz::test::WriteAudio(file, cyxwiz::test::kWav, kRate, samples);
    return file;
}
std::vector<float> Louder(std::vector<float> samples, float gain) {
    for (float& value : samples) value *= gain;
    return samples;
}

void TestCompares(const Files& files) {
    std::puts("compared");
    Stages stages;
    CompareSession session(stages.Watch());
    const TwoVoices voices{{files.first, files.second}, {files.other}};
    Check(Has(session.Compare(voices), "Load a speaker model first"), "comparing needs a model");
    Check(session.Load(files.checkpoint).empty() && Over(session).facts != nullptr,
          "the model loads " + session.Now().load_error);
    stages.Take();
    Check(session.Compare(voices).empty() && session.Now().job == Job::Running, "two voices are compared on a worker");
    auto now = Over(session);
    Check(now.result && now.run_error.empty() && now.result->voices == voices, "and there is an answer " + now.run_error);
    if (!now.result) return;
    Check(stages.Take() == kHeard && stages.Steps() == 3, "its stages are told, of 3 recordings");

    const auto model = VoiceModel::Load(files.checkpoint);
    const Rows rows = model->Embed({files.first, files.second, files.third, files.other});
    Check(rows.size() == 4 && rows[0].size() == 8 && model->About().cosine && model->About().numbers == 8,
          "the model gives 8 numbers for each recording, compared by the cosine");
    if (rows.size() != 4) return;
    const double expected = Cosine(Mean({rows[0], rows[1]}, true), Mean({rows[3]}, true));
    Check(std::fabs(now.result->score - expected) < 1e-4,
          "the score is the cosine between the means of the recordings, each brought to length 1 (" +
              std::to_string(now.result->score) + ", by hand " + std::to_string(expected) + ")");
    // By length, the first recording would count three times the second.
    const double equal = model->Score({{3.0f, 0.0f}, {0.0f, 1.0f}}, {{2.0f, 0.0f}});
    Check(std::fabs(equal - std::sqrt(0.5)) < 1e-6, "each recording counts alike (" + std::to_string(equal) + ")");

    // The other way round, and with one more: only that one is heard.
    const double before = now.result->score;
    Check(session.Compare({voices.voice2, voices.voice1}).empty(), "compared the other way round");
    now = Over(session);
    Check(stages.Take().empty() && now.result && std::fabs(now.result->score - before) < 1e-6,
          "nothing is heard again, and the score is the same");
    session.Compare({{files.first, files.second, files.third}, {files.other}});
    now = Over(session);
    Check(stages.Take() == kHeard && stages.Steps() == 1 && now.result &&
              std::fabs(now.result->score - Cosine(Mean({rows[0], rows[1], rows[2]}, true), Mean({rows[3]}, true))) < 1e-4,
          "with one more recording only that one is heard, and it counts");

    // A file that changed is another recording.
    const fs::path changing = Written(files.root / "changing.wav", cyxwiz::test::speaker_graph::VoiceSamples(1, 5));
    session.Compare({{files.first}, {changing}});
    const auto old = Over(session).result;
    Written(changing, cyxwiz::test::speaker_graph::VoiceSamples(9, 4));
    stages.Take();
    session.Compare({{files.first}, {changing}});
    now = Over(session);
    Check(stages.Take() == kHeard && old && now.result && std::fabs(now.result->score - old->score) > 1e-4,
          "a file that changed since is heard again");

    // Closed: the model and what it heard are gone.
    session.Close();
    now = Over(session);
    Check(!now.facts && !now.result, "closing lets the model go");
}

void TestDistance(const Files& files) {
    std::puts("a model judged by the distance");
    const auto graph = made_of::SpeakerGraph("voices", made_of::EveryPair(false));
    const fs::path checkpoint = made_of::Made(graph).Save(files.root);
    Check(cyxwiz::WriteCheckpointPairScores(checkpoint, made_of::TestScores(false)).empty(), "its Test is kept");
    CompareSession session;
    session.Load(checkpoint);
    Over(session);
    session.Compare({{files.first, files.second}, {files.other}});
    const auto now = Over(session);
    const auto model = VoiceModel::Load(checkpoint);
    const Rows rows = model->Embed({files.first, files.second, files.other});
    if (!now.result || rows.size() != 3) {
        Check(false, "it compares " + now.run_error);
        return;
    }
    // Its loss trains directions, its Test compares the numbers as they are.
    const double expected = Distance(Mean({rows[0], rows[1]}, false), Mean({rows[2]}, false));
    Check(!now.facts->cosine && std::fabs(now.result->score - expected) < 1e-4 * std::max(1.0, expected),
          "the score is the distance between the means (" + std::to_string(now.result->score) + ", by hand " +
              std::to_string(expected) + ")");
    const double as_they_are = model->Score({{3.0f, 0.0f}, {0.0f, 1.0f}}, {{0.0f, 0.0f}});
    Check(std::fabs(as_they_are - std::sqrt(2.5)) < 1e-6,
          "the numbers as they are, none brought to length 1 (" + std::to_string(as_they_are) + ")");
    Check(now.facts->scores && now.facts->scores->threshold == 1.2 && !now.facts->scores->cosine &&
              now.facts->scores->TakesForOne(1.0) && !now.facts->scores->TakesForOne(1.3),
          "less than the threshold is one person");
}

void TestRefusals(const Files& files) {
    std::puts("refused");
    CompareSession session;
    session.Load(files.checkpoint);
    Over(session);
    Check(session.Compare({{}, {files.other}}) == "Add a recording of Voice 1", "Voice 1 needs a recording");
    Check(session.Compare({{files.first}, {}}) == "Choose a recording for Voice 2", "Voice 2 needs a recording");
    const fs::path same = files.first.parent_path() / ".." / files.first.parent_path().filename() / files.first.filename();
    Check(session.Compare({{files.second, files.first}, {same}}) ==
              files.first.filename().string() + " is in both voices, and a recording always fits itself: take it out of one",
          "one recording in both voices, by another path too");

    session.Compare({{files.first}, {files.other}});
    const auto good = Over(session).result;
    Check(good != nullptr, "an answer to keep");
    const auto refused = [&](const fs::path& file, const std::string& why, const std::string& what) {
        session.Compare({{files.first}, {file}});
        const auto now = Over(session);
        Check(Has(now.run_error, file.filename().string() + "'") && Has(now.run_error, why) && now.result == good && now.facts,
              what + ": " + now.run_error);
    };
    refused(files.root / "gone.wav", "no recording", "missing");
    const fs::path text = files.root / "words.wav";
    std::ofstream(text) << "no sound";
    refused(text, "cannot be used", "no sound file");
    refused(Written(files.root / "silent.wav", std::vector<float>(4000, 0.0f)), "is silent", "silent");
    refused(Written(files.root / "nearly.wav", Louder(cyxwiz::test::speaker_graph::VoiceSamples(0, 0), 1e-4f)), "is silent",
            "a converter's last bits only");
    session.Compare({{files.second}, {files.other}});
    const auto now = Over(session);
    Check(now.run_error.empty() && now.result && now.result != good, "a good one clears the error");

    // A model that takes recordings whole and needs nine frames of each.
    auto graph = made_of::SpeakerGraph("voices", made_of::EveryPair());
    graph.g.Node(graph.conv).parameters["padding"] = "valid";
    graph.g.Node(graph.conv).parameters["kernel_size"] = "9";
    CompareSession whole;
    whole.Load(made_of::Made(graph, cyxwiz::AudioClipMode::Whole).Save(files.root));
    Check(Over(whole).facts != nullptr, "a model of whole recordings loads " + whole.Now().load_error);
    whole.Compare({{files.first}, {files.other}});
    Check(Over(whole).result != nullptr, "it compares recordings of a quarter of a second " + whole.Now().run_error);
    const auto voice = cyxwiz::test::speaker_graph::VoiceSamples(2, 0);
    const fs::path brief = Written(files.root / "brief.wav", {voice.begin(), voice.begin() + 600});
    whole.Compare({{files.first}, {brief}});
    Check(Over(whole).run_error == "'brief.wav' is too short for this model: it has 0.07 s. Choose a longer recording." ||
              Over(whole).run_error == "'brief.wav' is too short for this model: it has 0.08 s. Choose a longer recording.",
          "too short: " + whole.Now().run_error);
}

void TestCancel(const Files& files) {
    std::puts("cancelled");
    Stages stages;
    CompareSession session(stages.Watch());
    session.Load(files.checkpoint);
    Over(session);
    session.Compare({{files.first}, {files.second}});
    const auto first = Over(session).result;
    for (const std::string& stage : kHeard) {
        stages.Take();
        stages.Arm(stage);
        Check(session.Compare({{files.third}, {files.other}}).empty() && stages.Reached(), "comparing is at: " + stage);
        session.Cancel();
        stages.Open();
        const auto now = Over(session);
        const auto told = stages.Take();
        Check(first && now.result == first && now.run_error.empty() && now.facts && !told.empty() && told.back() == stage,
              "cancelled there: it goes no further, the answer before stays, and no error " + now.run_error);
    }
    session.Compare({{files.third}, {files.other}});
    const auto now = Over(session);
    Check(now.result && now.result != first && now.run_error.empty(), "then it is compared");
}

// Whole recordings are as long as they are: only so many seconds of them go
// through the model together.
void TestLongRecordings(const Files& files) {
    std::puts("long recordings, whole");
    std::vector<fs::path> files_of;
    for (size_t p = 0; p < 3; ++p) {
        const auto voice = cyxwiz::test::speaker_graph::VoiceSamples(p, 0);
        std::vector<float> samples;
        while (samples.size() < 200u * kRate) samples.insert(samples.end(), voice.begin(), voice.end());
        samples.resize(200u * kRate);
        files_of.push_back(Written(files.root / ("long" + std::to_string(p) + ".wav"), samples));
    }
    const fs::path checkpoint =
        made_of::Made(made_of::SpeakerGraph("voices", made_of::EveryPair()), cyxwiz::AudioClipMode::Whole).Save(files.root);
    std::vector<int> begun;
    const Rows rows = VoiceModel::Load(checkpoint)->Embed(files_of, {}, [&](const std::string& stage, int step, int) {
        if (stage == kHeard[1]) begun.push_back(step);
    });
    Check(begun == std::vector<int>{0, 2}, "three of 200 s go through as two and one");
    const auto alone = VoiceModel::Load(checkpoint);
    double off = 0.0;
    for (size_t i = 0; i < rows.size(); ++i) {
        const Rows one = alone->Embed({files_of[i]});
        for (size_t n = 0; n < one[0].size(); ++n) off = std::max(off, std::fabs(static_cast<double>(one[0][n]) - rows[i][n]));
    }
    Check(rows.size() == 3 && off < 1e-4, "each as heard alone (" + std::to_string(off) + " apart)");
}

void TestModels(const Files& files) {
    std::puts("models");
    auto facts = VoiceModel::Load(files.checkpoint)->About();
    Check(!facts.scores && Has(facts.no_scores, "Run Train > Test > Run Test"),
          "without a Test it says how to get one: " + facts.no_scores);
    Check(facts.tested_on_others && facts.embedding_layer == "Voice" && std::fabs(facts.clip_seconds - 0.25) < 1e-6,
          "whole people apart, the first quarter of a second");
    const fs::path tested = made_of::Made(made_of::SpeakerGraph("voices", made_of::EveryPair())).Save(files.root);
    Check(cyxwiz::WriteCheckpointPairScores(tested, made_of::TestScores()).empty(), "a Test is kept with it");
    facts = VoiceModel::Load(tested)->About();
    Check(facts.scores && facts.scores->threshold == 0.37 && facts.no_scores.empty(), "then its threshold is there");
    Check(cyxwiz::WriteCheckpointPairScores(tested, made_of::TestScores(false)).empty(), "a Test by the distance");
    facts = VoiceModel::Load(tested)->About();
    Check(!facts.scores && Has(facts.no_scores, "its last Test compared by the distance. Run Train > Test > Run Test"),
          "its threshold is none for the cosine: " + facts.no_scores);

    // Pairs within a batch give no threshold for any two recordings.
    made_of::Settings within;
    within.split = {{cyxwiz::kSplitPartsOfParameter, cyxwiz::kSplitPartsOfRows}};
    within.pairs = {{cyxwiz::kPairsParameter, cyxwiz::kPairsWithinBatch}};
    facts = VoiceModel::Load(made_of::Made(made_of::SpeakerGraph("voices", within)).Save(files.root))->About();
    Check(!facts.scores && Has(facts.no_scores, "Pair Metrics") && Has(facts.no_scores, "train again"),
          "a Pair Metrics within batches: " + facts.no_scores);

    made_of::Settings none;
    none.split = {{cyxwiz::kSplitPartsOfParameter, cyxwiz::kSplitPartsOfRows}};
    none.pair_metrics = false;
    CompareSession session;
    session.Load(made_of::Made(made_of::SpeakerGraph("voices", none)).Save(files.root));
    const auto now = Over(session);
    Check(!now.facts && Has(now.load_error, "This model cannot compare voices") && Has(now.load_error, "Pair Metrics"),
          "no speaker model: " + now.load_error);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_compare_session")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_compare_session_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const auto voice = [](size_t person, size_t recording) {
            return cyxwiz::test::speaker_graph::VoiceSamples(person, recording);
        };
        Files files;
        files.root = root;
        files.checkpoint = made_of::Made(made_of::SpeakerGraph("voices", made_of::EveryPair())).Save(root);
        files.first = Written(root / "p1" / "first.wav", voice(1, 0));
        files.second = Written(root / "p1" / "second.wav", voice(8, 1));
        files.third = Written(root / "p1" / "third.wav", voice(1, 2));
        files.other = Written(root / "p2" / "other.wav", voice(5, 0));
        TestCompares(files);
        TestDistance(files);
        TestRefusals(files);
        TestCancel(files);
        TestLongRecordings(files);
        TestModels(files);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("%s\n", failures ? ("FAILED: " + std::to_string(failures) + " checks").c_str() : "all checks passed");
    return failures ? 1 : 0;
}
