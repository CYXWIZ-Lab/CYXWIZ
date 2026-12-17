// Audio features are scaled only by the graph's Normalize: nothing hidden.
// Per bin, its statistics are fitted on the Train clips' real frames (a
// Validation clip does not move them, a Train clip does) and kept with the
// run's checkpoints, where Run Test, a warm start and a resume take them;
// per clip, each clip by its own real frames; the padding after a clip's own
// frames is 0, so a clip's normalised frames are the same in a 1 s and a 5 s
// window. A Normalize statistic that does not fit the data is refused, and a
// model an older Engine trained with its hidden per-clip scaling is refused by
// name.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"
#include "role_transform_test_util.h"

#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/audio_preparation.h"
#include "../src/core/fitted_step.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/gui/loaders/data_loader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace cyxwiz::test::audio_graph;
using nlohmann::json;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

// Eight recordings at 8 kHz in two classes, 0.3 s to 1.0 s; "one.wav" is the
// 1 s one. `changed` (a file name): written with another tone.
Entry WriteSet(const fs::path& folder, float cap, const std::string& changed = {}) {
    for (size_t i = 0; i < 8; ++i) {
        const std::string name = i == 7 ? "one.wav" : "r" + std::to_string(i) + ".wav";
        const size_t samples = i == 7 ? kRate : 2400 + 600 * i;
        const double hz = (i % 2 ? 1700.0 : 450.0) + 20.0 * static_cast<double>(i) + (name == changed ? 900.0 : 0.0);
        cyxwiz::test::WriteAudio(folder / (i % 2 ? "high" : "low") / name, cyxwiz::test::kWav, kRate,
                                 cyxwiz::test::Tone(samples, hz, kRate, 0.1 + 0.04 * static_cast<double>(i)));
    }
    Entry entry;
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.max_duration = cap;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

cyxwiz::AudioPreprocessingConfig MelSettings() {
    cyxwiz::AudioPreprocessingConfig settings;
    settings.has_feature_node = true;
    settings.feature_type = cyxwiz::AudioFeatureType::MelSpectrogram;
    settings.spec.n_fft = 256;
    settings.spec.hop_length = 128;
    settings.spec.n_mels = static_cast<int>(kMels);
    settings.spec.scale = cyxwiz::audio::FeatureScale::Decibel;
    return settings;
}

const cyxwiz::SampleSplitSettings kSplit{0.5f, 0.25f, 0.25f, true, 3};

std::unique_ptr<cyxwiz::AudioDatasetBatcher> Batcher(const Entry& entry, const std::string& statistics) {
    auto batcher = std::make_unique<cyxwiz::AudioDatasetBatcher>(entry, MelSettings(), 4, kSplit, true, 5);
    cyxwiz::RoleTransform transform = cyxwiz::test::ClassIndexTargets();
    transform.normalize = !statistics.empty();
    transform.statistics = statistics.empty() ? "same" : statistics;
    batcher->SetRoleTransform(transform);
    batcher->PrepareFittedSteps({}, true);
    return batcher;
}

size_t RowOf(const Entry& entry, const std::string& name) {
    for (size_t i = 0; i < entry.manifest->rows.size(); ++i)
        if (entry.manifest->rows[i].path.find(name) != std::string::npos) return i;
    throw std::runtime_error("no recording " + name);
}

double Largest(const std::vector<double>& a, const std::vector<double>& b) {
    double worst = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
    return a.size() == b.size() ? worst : 1e30;
}

// A 1 s clip in a 1 s and a 5 s window: its real frames normalise to the same
// values, and the frames after them are 0.
void TestWindowsAgree(const fs::path& root) {
    std::cout << "a clip's normalised frames do not depend on its window\n";
    const Entry one = WriteSet(root / "window", 1.0f);
    Entry five = one;
    five.max_duration = 5.0f;
    const size_t row = RowOf(one, "one.wav");
    for (const std::string statistics : {"", "same", "per_clip", "per_bin"}) {
        auto short_window = Batcher(one, statistics), long_window = Batcher(five, statistics);
        const auto a = short_window->GetSourceSamples({row}), b = long_window->GetSourceSamples({row});
        const size_t bins = kMels, own = a->data.Shape()[1], frames = b->data.Shape()[1];
        const float* x = a->data.ReadData<float>();
        const float* y = b->data.ReadData<float>();
        double worst = 0.0, after = 0.0, largest = 0.0;
        for (size_t i = 0; i < frames * bins; ++i) {
            if (i < own * bins) {
                worst = std::max(worst, std::fabs(static_cast<double>(x[i]) - y[i]));
                largest = std::max(largest, std::fabs(static_cast<double>(x[i])));
            } else {
                after = std::max(after, std::fabs(static_cast<double>(y[i])));
            }
        }
        const std::string name = statistics.empty() ? "no Normalize" : statistics;
        std::printf("    %-12s %zu frames of %zu, difference %.2e (largest %.2f), after them %.2e\n", name.c_str(), own,
                    frames, worst, largest, after);
        bool same_statistics = true;
        if (statistics == "per_bin") {
            const auto& s = *short_window->BinStatistics();
            const auto& l = *long_window->BinStatistics();
            same_statistics = Largest(s.mean, l.mean) <= 1e-6 * std::max(1.0, largest) && Largest(s.std, l.std) <= 1e-6 * std::max(1.0, largest) &&
                              s.frames == l.frames;
        }
        Check(own < frames && worst <= 1e-5 * std::max(1.0, largest) && after == 0.0 && same_statistics,
              name + ": the 1 s clip's frames are the same in a 1 s and a 5 s window, 0 after them" +
                  (statistics == "per_bin" ? ", the statistics too" : ""));
    }
}

// Per-bin statistics come from the Train clips alone.
void TestTrainNotValidation(const fs::path& root) {
    std::cout << "per-bin statistics come from the Train clips\n";
    const Entry base = WriteSet(root / "base", 1.0f);
    auto reference = Batcher(base, "per_bin");
    std::string train_name, val_name;
    for (size_t i = 0; i < base.manifest->rows.size(); ++i) {
        const std::string name = fs::path(base.manifest->rows[i].path).filename().string();
        const auto part = reference->SourceSamplePart(i);
        if (part == cyxwiz::BatcherPhase::Train && train_name.empty()) train_name = name;
        if (part == cyxwiz::BatcherPhase::Val && val_name.empty()) val_name = name;
    }
    if (train_name.empty() || val_name.empty()) {
        Check(false, "the split has a Train and a Validation clip");
        return;
    }
    const Entry val_changed = WriteSet(root / "val_changed", 1.0f, val_name);
    const Entry train_changed = WriteSet(root / "train_changed", 1.0f, train_name);
    // The batchers are held: a reference into a temporary's statistics
    // dangles once the statement ends (it read freed memory on Linux).
    const auto again_batcher = Batcher(base, "per_bin");
    const auto val_batcher = Batcher(val_changed, "per_bin");
    const auto train_batcher = Batcher(train_changed, "per_bin");
    const auto& s = *reference->BinStatistics();
    const auto& again = *again_batcher->BinStatistics();
    const auto& v = *val_batcher->BinStatistics();
    const auto& t = *train_batcher->BinStatistics();
    // A fresh run on the same files fits the same statistics (the same Train
    // rows in the same order, the same chunks), as replay needs.
    Check(s.mean == again.mean && s.std == again.std && s.frames == again.frames,
          "the same files read again give them bit for bit");
    Check(s.mean == v.mean && s.std == v.std && s.frames == v.frames,
          "another Validation clip (" + val_name + ") leaves them as they were, bit for bit");
    Check(Largest(s.mean, t.mean) > 1e-3, "another Train clip (" + train_name + ") moves them");
    size_t real = 0;
    for (const size_t i : reference->Part(cyxwiz::BatcherPhase::Train))
        real += static_cast<size_t>(cyxwiz::audio::FrameCount(cyxwiz::AudioFeatureSpecOf(MelSettings(), kRate),
                                                              base.manifest->rows[i].frames));
    Check(s.frames == real, "they are over the Train clips' real frames (" + std::to_string(s.frames) + " of " +
                                std::to_string(real) + "), the padding left out");
}

json ReadJson(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return json::parse(in);
}

// A copy of the checkpoint with its preparation record edited, the manifest
// naming the changed file.
template <typename Edit>
fs::path WithPreparation(const fs::path& checkpoint, const fs::path& to, Edit edit) {
    fs::create_directories(to.parent_path());
    fs::copy(checkpoint, to, fs::copy_options::recursive);
    json preparation = ReadJson(to / "preparation.json");
    edit(preparation);
    std::ofstream(to / "preparation.json", std::ios::binary | std::ios::trunc) << preparation.dump(2);
    json manifest = ReadJson(to / "manifest.json");
    for (auto& payload : manifest.at("payloads")) {
        if (payload.at("relative_path") != "preparation.json") continue;
        std::string digest, error;
        if (!cyxwiz::Sha256File(to / "preparation.json", digest, error)) throw std::runtime_error(error);
        payload["sha256"] = digest;
        payload["byte_size"] = fs::file_size(to / "preparation.json");
    }
    std::ofstream(to / "manifest.json", std::ios::binary | std::ios::trunc) << manifest.dump(2);
    return to;
}

// Its per-bin statistics moved (bin 0's mean + 1000): a run that takes the
// checkpoint's statistics shows it, one that fitted its own would not.
fs::path WithMovedStatistics(const fs::path& checkpoint, const fs::path& to) {
    return WithPreparation(checkpoint, to, [](json& preparation) {
        for (auto& step : preparation.at("fitted_steps"))
            step["state"]["mean"][0] = step["state"]["mean"][0].get<double>() + 1000.0;
    });
}

// A per-bin record without its statistics.
fs::path WithoutStatistics(const fs::path& checkpoint, const fs::path& to) {
    return WithPreparation(checkpoint, to, [](json& preparation) { preparation["fitted_steps"] = json::array(); });
}

cyxwiz::TrainingConfiguration Config(const std::string& statistics) {
    auto config = Compile(AudioGraph("audio_normalize", {{T::Flatten, {}}, {T::Dense, kScores}}, {}, T::MelSpectrogram,
                                     statistics));
    if (!config.is_valid) throw std::runtime_error("the graph does not compile: " + ErrorsOf(config));
    config.epochs = 2;
    config.save_best_checkpoint = false;
    return config;
}

cyxwiz::RunIdentity Identity(const Entry& entry, const std::string& statistics) {
    Graph graph = AudioGraph("audio_normalize", {{T::Flatten, {}}, {T::Dense, kScores}}, {}, T::MelSpectrogram, statistics);
    for (auto& node : graph.nodes)
        if (node.type == T::DataInput) node.parameters["folder_path"] = entry.folder_path.string();
    auto identity = cyxwiz::GraphRunIdentity("{}", graph.nodes, graph.links, "");
    identity.run_id = "audio-normalize-run";
    return identity;
}

// The run's statistics go with its checkpoints, and its readers take them.
void TestRunKeepsStatistics(const Entry& entry, const fs::path& root) {
    std::cout << "the run keeps its per-bin statistics, and its readers take them\n";
    const fs::path run_folder = root / "run";
    const Trained trained = Train(entry, Config("per_bin"), root, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(run_folder);
        run.EnableResumeCheckpoints(Identity(entry, "per_bin"), 100);
    });
    const auto checkpoint = cyxwiz::FindRunCheckpoint(run_folder, cyxwiz::RunCheckpoint::LatestResume);
    const auto& steps = trained.run ? trained.run->config.fitted_steps : std::vector<cyxwiz::FittedStep>{};
    Check(trained.metrics.terminal_status == "completed" && checkpoint && steps.size() == 1 &&
              steps[0].kind == cyxwiz::kAudioBinStatistics && steps[0].node == "Scaling" &&
              cyxwiz::AudioBinStatisticsOf(steps[0]).mean.size() == kMels,
          "a per-bin run fits one mean and std per mel bin, named after its Normalize " + trained.error +
              trained.metrics.terminal_reason);
    if (!checkpoint || steps.empty()) return;
    std::string error;
    const auto view = cyxwiz::OpenCheckpoint(*checkpoint, error);
    const auto& kept = view->Preparation().fitted_steps;
    Check(kept.size() == 1 && kept[0].state == steps[0].state && kept[0].fitted_on == steps[0].fitted_on &&
              view->Preparation().audio && view->Preparation().audio->normalization == "per_bin",
          "its checkpoint keeps them, value for value, and names the scaling");

    // Run Test after training scales by the run's; a batcher given none
    // refuses rather than fit the tested clips.
    cyxwiz::TestExecutor tester(Config("per_bin"), cyxwiz::AudioTrainingRecipe(entry).make_test);
    tester.SetModel(trained.model);
    tester.SetTrainedRun(*trained.run);
    std::string tested;
    try {
        tester.Test(4);
    } catch (const std::exception& e) {
        tested = e.what();
    }
    Check(tested.empty() && tester.GetMetrics().is_complete, "Run Test reads the run's statistics " + tested);
    auto config = Config("per_bin");
    auto batcher = cyxwiz::MakeAudioTrainingBatcher(entry, config, 4, cyxwiz::AudioTrainingSplit(config));
    std::string refused;
    try {
        batcher->PrepareFittedSteps({}, false);
    } catch (const std::exception& e) {
        refused = e.what();
    }
    Check(Has(refused, "train again"), "without the model's statistics it refuses: " + refused);
    std::string stopped;
    try {
        batcher->PrepareFittedSteps({}, true, [] { return true; });
    } catch (const std::exception& e) {
        stopped = e.what();
    }
    Check(Has(stopped, "stopped while fitting"), "a stop asked during the fit ends it: " + stopped);

    // A resume and a warm start take the checkpoint's statistics, not their own.
    const fs::path moved = WithMovedStatistics(*checkpoint, root / "moved" / checkpoint->filename());
    auto resume_config = Config("per_bin");
    resume_config.epochs = 3;
    const Trained resumed = Train(entry, resume_config, root, [&](cyxwiz::TrainingExecutor& run) {
        run.SetResumeFrom(moved);
        run.EnableResumeCheckpoints(Identity(entry, "per_bin"), 100);
    });
    const auto resumed_steps = resumed.run ? resumed.run->config.fitted_steps : std::vector<cyxwiz::FittedStep>{};
    Check(resumed.metrics.terminal_status == "completed" && resumed_steps.size() == 1 &&
              cyxwiz::AudioBinStatisticsOf(resumed_steps[0]).mean[0] ==
                  cyxwiz::AudioBinStatisticsOf(steps[0]).mean[0] + 1000.0,
          "a resume scales by its checkpoint's statistics " + resumed.metrics.terminal_reason);
    auto warm_config = Config("per_bin");
    warm_config.initialize_from_checkpoint = moved.string();
    const Trained warm = Train(entry, warm_config, root);
    const auto warm_steps = warm.run ? warm.run->config.fitted_steps : std::vector<cyxwiz::FittedStep>{};
    Check(warm.metrics.terminal_status == "completed" && warm_steps.size() == 1 &&
              cyxwiz::AudioBinStatisticsOf(warm_steps[0]).mean[0] == cyxwiz::AudioBinStatisticsOf(steps[0]).mean[0] + 1000.0,
          "a warm start too " + warm.metrics.terminal_reason);

    // A per-bin checkpoint without its statistics: a resume and a warm start
    // refuse, as Run Test does, rather than fit new ones under weights trained
    // on others.
    const fs::path bare = WithoutStatistics(*checkpoint, root / "bare" / checkpoint->filename());
    const Trained bare_resume = Train(entry, resume_config, root, [&](cyxwiz::TrainingExecutor& run) {
        run.SetResumeFrom(bare);
        run.EnableResumeCheckpoints(Identity(entry, "per_bin"), 100);
    });
    Check(bare_resume.metrics.terminal_status == "failed" && Has(bare_resume.metrics.terminal_reason, "train again"),
          "a resume from a checkpoint without the statistics is refused: " + bare_resume.metrics.terminal_reason);
    auto bare_warm_config = Config("per_bin");
    bare_warm_config.initialize_from_checkpoint = bare.string();
    const Trained bare_warm = Train(entry, bare_warm_config, root);
    Check(bare_warm.metrics.terminal_status == "failed" && Has(bare_warm.metrics.terminal_reason, "train again"),
          "a warm start from it too: " + bare_warm.metrics.terminal_reason);

    // A checkpoint that cannot be opened (TOFIX251 251.10d audit 4): a resume
    // and a warm start say why, as their loaders do, not that the statistics
    // were not kept. And a warm start that names a run folder takes its best
    // checkpoint's statistics, as its loader takes that checkpoint's weights.
    // Fail-first: all three ended "... were not kept with it: train again".
    const fs::path broken = root / "broken" / checkpoint->filename();
    fs::create_directories(broken.parent_path());
    fs::copy(*checkpoint, broken, fs::copy_options::recursive);
    std::ofstream(broken / "manifest.json", std::ios::binary | std::ios::trunc) << "{";
    const Trained broken_resume = Train(entry, resume_config, root, [&](cyxwiz::TrainingExecutor& run) {
        run.SetResumeFrom(broken);
        run.EnableResumeCheckpoints(Identity(entry, "per_bin"), 100);
    });
    const std::string& resume_reason = broken_resume.metrics.terminal_reason;
    Check(broken_resume.metrics.terminal_status == "failed" && Has(resume_reason, "resume_failed: ") &&
              !Has(resume_reason, "train again"),
          "a resume from a checkpoint that cannot be opened says why: " + resume_reason);
    auto broken_warm_config = Config("per_bin");
    broken_warm_config.initialize_from_checkpoint = broken.string();
    const Trained broken_warm = Train(entry, broken_warm_config, root);
    const std::string& warm_reason = broken_warm.metrics.terminal_reason;
    Check(broken_warm.metrics.terminal_status == "failed" && Has(warm_reason, "warm_start_failed: ") &&
              !Has(warm_reason, "train again"),
          "a warm start from it says why: " + warm_reason);

    const fs::path best_folder = root / "best_run";
    auto best_config = Config("per_bin");
    best_config.save_best_checkpoint = true;
    const Trained best = Train(entry, best_config, root, [&](cyxwiz::TrainingExecutor& run) { run.SetRunFolder(best_folder); });
    const auto best_checkpoint = cyxwiz::FindRunCheckpoint(best_folder, cyxwiz::RunCheckpoint::Best);
    const auto best_steps = best.run ? best.run->config.fitted_steps : std::vector<cyxwiz::FittedStep>{};
    Check(best.metrics.terminal_status == "completed" && best_checkpoint && best_steps.size() == 1,
          "a per-bin run keeps a best checkpoint in its run folder " + best.metrics.terminal_reason);
    auto folder_warm_config = Config("per_bin");
    folder_warm_config.initialize_from_checkpoint = best_folder.string();
    const Trained folder_warm = Train(entry, folder_warm_config, root);
    const auto folder_steps = folder_warm.run ? folder_warm.run->config.fitted_steps : std::vector<cyxwiz::FittedStep>{};
    Check(folder_warm.metrics.terminal_status == "completed" && folder_steps.size() == 1 && best_steps.size() == 1 &&
              folder_steps[0].state == best_steps[0].state,
          "a warm start naming the run folder takes its best checkpoint's statistics " +
              folder_warm.metrics.terminal_reason);

    // Publish a valid newer best after fitting, then change the original
    // archive without changing its size. Resolving the folder a second time
    // would silently switch weights. Trusting the old hash would miss the edit.
    if (best_checkpoint) {
        struct SwitchingBatcher final : cyxwiz::AudioDatasetBatcher {
            using AudioDatasetBatcher::AudioDatasetBatcher;
            fs::path original;
            std::vector<cyxwiz::FittedStep> PrepareFittedSteps(const std::vector<cyxwiz::FittedStep>& given,
                                                              bool may_fit, const std::function<bool()>& stopped) override {
                auto steps = AudioDatasetBatcher::PrepareFittedSteps(given, may_fit, stopped);
                fs::copy(original, original.parent_path() / "best-9999", fs::copy_options::recursive);
                std::fstream weights(original / "model/parameters.bin", std::ios::binary | std::ios::in | std::ios::out);
                const int first = weights.get();
                weights.seekp(0);
                weights.put(static_cast<char>(first ^ 1));
                return steps;
            }
        };
        cyxwiz::test::PinTrainingDevice();
        auto switching_batcher = std::make_shared<SwitchingBatcher>(entry, MelSettings(), 4, kSplit, true, 5);
        switching_batcher->original = *best_checkpoint;
        auto transform = cyxwiz::test::ClassIndexTargets();
        transform.normalize = true;
        transform.statistics = "per_bin";
        switching_batcher->SetRoleTransform(transform);
        cyxwiz::RoleBatchers roles;
        roles.train = switching_batcher;
        cyxwiz::TrainingExecutor run(folder_warm_config, cyxwiz::RunBatchers::Roles(std::move(roles)));
        run.Train(1, 4);
        const auto metrics = run.GetMetrics();
        Check(metrics.terminal_status == "failed" && Has(metrics.terminal_reason, "warm_start_failed: ") &&
                  Has(metrics.terminal_reason, "SHA-256 mismatch") && Has(metrics.terminal_reason, "parameters.bin"),
              "warm start checks the original weights even after a newer best appears: " + metrics.terminal_reason);
    }

    const auto other = Train(entry, Config("per_clip"), root, [&](cyxwiz::TrainingExecutor& run) {
        run.SetResumeFrom(*checkpoint);
        run.EnableResumeCheckpoints(cyxwiz::RunIdentity{}, 100);
    });
    Check(other.metrics.terminal_status == "failed" && Has(other.metrics.terminal_reason, "(per clip)") &&
              Has(other.metrics.terminal_reason, "(per bin)"),
          "a resume with other statistics is refused by name: " + other.metrics.terminal_reason);
}

void TestRecordAndRefusals() {
    std::cout << "the record and the refusals\n";
    cyxwiz::PreparationManifest preparation;
    cyxwiz::AudioBinStatistics statistics;
    statistics.mean = {0.1, -2.5, 1.0 / 3.0};
    statistics.std = {1.5, 0.25, 2.0 / 3.0};
    statistics.frames = 177;
    preparation.fitted_steps.push_back(cyxwiz::AudioBinStatisticsStep(statistics, "Scaling", 12));
    cyxwiz::RoleTransform transform = cyxwiz::test::ClassIndexTargets();
    transform.normalize = true;
    transform.statistics = "per_bin";
    preparation.role_transform = transform;
    std::string error;
    const auto read = cyxwiz::PreparationManifestFromJson(cyxwiz::PreparationManifestJson(preparation), error);
    const auto back = read && !read->fitted_steps.empty() ? cyxwiz::AudioBinStatisticsOf(read->fitted_steps[0])
                                                          : cyxwiz::AudioBinStatistics{};
    Check(read && back.mean == statistics.mean && back.std == statistics.std && back.frames == 177 &&
              read->fitted_steps[0].node == "Scaling" && read->fitted_steps[0].fitted_on == 12 &&
              read->role_transform && read->role_transform->statistics == "per_bin",
          "the fitted steps and the statistics' name read back, every digit " + error);
    json older = json::parse(cyxwiz::PreparationManifestJson(preparation));
    older.erase("fitted_steps");
    older["role_transform"]["normalize"].erase("statistics");
    const auto old_read = cyxwiz::PreparationManifestFromJson(older.dump(), error);
    Check(old_read && old_read->fitted_steps.empty() && old_read->role_transform->statistics == "same",
          "a checkpoint written before reads as none fitted and Same " + error);

    cyxwiz::AudioPreparation trained;
    trained.feature = cyxwiz::AudioFeatureType::MelSpectrogram;
    trained.normalization = "clip";  // an older Engine's hidden per-clip scaling
    cyxwiz::AudioPreparation now = trained;
    now.normalization = "per_clip";
    const std::string hidden = cyxwiz::AudioPreparationChange(trained, now);
    Check(Has(hidden, "an older Engine") && Has(hidden, "(per clip)"),
          "a model trained with the hidden scaling is refused by name: " + hidden);
    now.normalization = "none";
    Check(Has(cyxwiz::AudioPreparationChange(trained, now), "none, the features as the node gives them"),
          "and without a Normalize: " + cyxwiz::AudioPreparationChange(trained, now));

    // Per bin and per clip are for audio features; per channel is not.
    const auto issues = [](const cyxwiz::TrainingConfiguration& config) { return ErrorsOf(config); };
    const auto audio_channel = Compile(AudioGraph("audio_normalize", {{T::Flatten, {}}, {T::Dense, kScores}}, {},
                                                  T::MelSpectrogram, "per_channel"));
    Check(!audio_channel.is_valid && Has(issues(audio_channel), "Use Per clip or Same for every channel (or Per bin after a feature node)"),
          "Per channel on audio is refused, naming what fits: " + issues(audio_channel));
    // From the training rows is refused on audio once: where the node is read,
    // not again by the check of what a run can measure.
    const auto audio_training = Compile(AudioGraph("audio_normalize", {{T::Flatten, {}}, {T::Dense, kScores}}, {},
                                                   T::MelSpectrogram, "training"));
    const std::string training_errors = issues(audio_training);
    const size_t first = training_errors.find(cyxwiz::kNormalizeTrainingNotForAudio);
    Check(!audio_training.is_valid && first != std::string::npos &&
              training_errors.find(cyxwiz::kNormalizeTrainingNotForAudio, first + 1) == std::string::npos,
          "From the training rows on audio is refused once: " + training_errors);
    Graph before = AudioGraph("audio_normalize", {{T::Flatten, {}}, {T::Dense, kScores}}, {}, T::MelSpectrogram, "");
    int loader = 0, features = 0;
    for (const auto& node : before.nodes) {
        if (node.type == T::DataLoader) loader = node.id;
        if (node.type == T::MelSpectrogram) features = node.id;
    }
    // Normalize per bin before the feature node: there are no features yet,
    // and a run would scale them after it (the order, not the statistics).
    before.links.erase(std::remove_if(before.links.begin(), before.links.end(),
                                      [&](const ::gui::NodeLink& l) { return l.from_node == loader && l.to_node == features; }),
                       before.links.end());
    const int scaling = before.Add(T::Normalize, "Early", {{"statistics", "per_bin"}});
    before.Link(loader, scaling);
    before.Link(scaling, features);
    const auto early = Compile(before);
    Check(!early.is_valid && Has(issues(early), "'Early' comes before 'Features'") &&
              !Has(issues(early), "raw waveform"),
          "per bin before the feature node is refused for its place: " + issues(early));
}

// A node's place on the canvas means what it says (TOFIX251 251.10d, B1): a
// run scales the features after the feature node and runs the Audio
// Augmentation's gain and noise on the waveforms before it, wherever the nodes
// stand. A Normalize before the feature node, or an Audio Augmentation after
// it, compiled and ran in the run's order instead: both are refused by name.
void TestNodeOrder() {
    std::cout << "the nodes' order\n";
    const auto issues = [](const cyxwiz::TrainingConfiguration& config) { return ErrorsOf(config); };
    const auto ids = [](const Graph& g, int& loader, int& features, int& scaling) {
        for (const auto& node : g.nodes) {
            if (node.type == T::DataLoader) loader = node.id;
            if (node.type == T::MelSpectrogram) features = node.id;
            if (node.type == T::Normalize) scaling = node.id;
        }
    };
    const auto unlink = [](Graph& g, int from, int to) {
        g.links.erase(std::remove_if(g.links.begin(), g.links.end(),
                                     [&](const ::gui::NodeLink& l) { return l.from_node == from && l.to_node == to; }),
                      g.links.end());
    };
    {
        // Same, typed before the feature node: the run scaled the features.
        Graph g = AudioGraph("audio_normalize", {{T::Flatten, {}}, {T::Dense, kScores}}, {}, T::MelSpectrogram, "");
        int loader = 0, features = 0, scaling = 0;
        ids(g, loader, features, scaling);
        unlink(g, loader, features);
        const int early = g.Add(T::Normalize, "Early", {{"statistics", "same"}, {"mean", "0.5"}, {"std", "2"}});
        g.Link(loader, early);
        g.Link(early, features);
        const auto config = Compile(g);
        Check(!config.is_valid && Has(issues(config), "'Early'") && Has(issues(config), "after 'Features'"),
              "a Normalize before the feature node is refused, naming where it goes: " + issues(config));
    }
    {
        // An Audio Augmentation after the feature node: the run put its gain
        // and noise on the waveforms before it.
        Graph g = AudioGraph("audio_normalize", {{T::Flatten, {}}, {T::Dense, kScores}});
        int loader = 0, features = 0, scaling = 0;
        ids(g, loader, features, scaling);
        unlink(g, features, scaling);
        const int late = g.Add(T::AudioAugmentation, "Late", {});
        g.Link(features, late);
        g.Link(late, scaling);
        const auto config = Compile(g);
        Check(!config.is_valid && Has(issues(config), "'Late'") && Has(issues(config), "before 'Features'"),
              "an Audio Augmentation after the feature node is refused, naming where it goes: " + issues(config));
    }
    {
        // In the run's order: before the feature node, Normalize after it.
        Graph g = AudioGraph("audio_normalize", {{T::Flatten, {}}, {T::Dense, kScores}});
        int loader = 0, features = 0, scaling = 0;
        ids(g, loader, features, scaling);
        unlink(g, loader, features);
        const int augment = g.Add(T::AudioAugmentation, "Augment", {});
        g.Link(loader, augment);
        g.Link(augment, features);
        const auto config = Compile(g);
        Check(config.is_valid, "the Audio Augmentation before the feature node compiles: " + issues(config));
    }
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_audio_normalize")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_audio_normalize_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        TestWindowsAgree(root);
        TestTrainNotValidation(root);
        const Entry entry = WriteClips(root / "tones");
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset("audio_normalize", entry);
        TestRecordAndRefusals();
        TestNodeOrder();
        TestRunKeepsStatistics(entry, root);
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("audio_normalize");
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    std::error_code ignored;
    fs::remove_all(root, ignored);
    if (failures > 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Audio normalize passed\n";
    return 0;
}
