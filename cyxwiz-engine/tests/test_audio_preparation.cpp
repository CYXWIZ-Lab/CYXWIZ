// What an audio run's checkpoint records about its recordings and their
// features, and who reads it: Run Test, a warm start and a resume refuse a
// feature node, a clip or a folder that is no longer the trained run's, by
// name, and a checkpoint that does not record them. They used to compare
// nothing: a model trained on one feature was scored, or trained on, with
// another.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"

#include "../src/core/audio_preparation.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_manager.h"
#include "../src/gui/loaders/data_loader.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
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

const char* const kDataset = "audio_preparation";

Graph MelGraph(const Params& changed = {}, T type = T::MelSpectrogram) {
    return AudioGraph(kDataset, {{T::Flatten, {}}, {T::Dense, kScores}}, changed, type);
}

cyxwiz::TrainingConfiguration Config(const Graph& graph) {
    auto config = Compile(graph);
    if (!config.is_valid) throw std::runtime_error("the graph does not compile: " + ErrorsOf(config));
    config.epochs = 2;
    config.save_best_checkpoint = false;
    return config;
}

// The graph's run as the Engine names it, its Data Input applied on the folder.
cyxwiz::RunIdentity Identity(Graph graph, const Entry& entry) {
    for (auto& node : graph.nodes)
        if (node.type == T::DataInput) node.parameters["folder_path"] = entry.folder_path.string();
    auto identity = cyxwiz::GraphRunIdentity("{}", graph.nodes, graph.links, "");
    identity.run_id = "audio-run";
    return identity;
}

json ReadJson(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return json::parse(in);
}

// The checkpoint as an Engine before this record wrote it: preparation.json
// without its audio part, the manifest naming that file.
fs::path WithoutAudioRecord(const fs::path& checkpoint, const fs::path& to) {
    fs::create_directories(to.parent_path());
    fs::copy(checkpoint, to, fs::copy_options::recursive);
    json preparation = ReadJson(to / "preparation.json");
    preparation.erase("audio");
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

void TestRecord(const fs::path& checkpoint) {
    std::cout << "the record\n";
    const json preparation = ReadJson(checkpoint / "preparation.json");
    const json audio = preparation.value("audio", json());
    std::cout << "    " << audio.dump() << "\n";
    Check(audio.is_object() && audio.at("decode").at("sample_rate") == kRate && audio.at("clip").at("samples") == 2000 &&
              audio.at("dsp_version") == cyxwiz::audio::kDspVersion && audio.at("feature").at("type") == "MelSpectrogram" &&
              audio.at("feature").at("n_fft") == 256 && audio.at("feature").at("hop_length") == 128 &&
              audio.at("feature").at("n_mels") == static_cast<int>(kMels) && audio.at("feature").at("scale") == "db",
          "preparation.json holds the decoding, the clip, the node's spec and the DSP version");
    std::string error;
    const auto read = cyxwiz::PreparationManifestFromJson(preparation.dump(), error);
    Check(read && read->audio && cyxwiz::AudioPreparationToJson(*read->audio) == audio, "and reads back as it was " + error);
    Check(audio.at("feature").at("deltas") == "none" && audio.at("feature").at("delta_win_length") == 5,
          "the record holds the deltas (none) and their window");
    // A record written before deltas has neither field: it reads as none.
    json before = audio;
    before["feature"].erase("deltas");
    before["feature"].erase("delta_win_length");
    const cyxwiz::AudioPreparation old = cyxwiz::AudioPreparationFromJson(before);
    Check(old.deltas == cyxwiz::AudioDeltas::None && cyxwiz::AudioPreparationChange(old, cyxwiz::AudioPreparationFromJson(audio)).empty(),
          "a record from before deltas reads as none and matches a graph without them");
    // The pitch: no field without it, so older records stay as they are.
    Check(!audio.contains("pitch") && !read->audio->pitch, "a run without pitch records none");
    cyxwiz::AudioPreparation spoken = *read->audio;
    spoken.pitch.emplace();
    // None at its default: a setting that is not read back would be one.
    cyxwiz::AudioPreparation set = spoken;
    set.pitch->spec.f_min = 90.0f;
    set.pitch->spec.f_max = 700.0f;
    set.pitch->spec.threshold = 0.35f;
    set.pitch->spec.pitch_version += 1;
    set.pitch->per_speaker = false;
    const auto kept = cyxwiz::AudioPreparationFromJson(cyxwiz::AudioPreparationToJson(set));
    const std::string lost = kept.pitch ? cyxwiz::AudioPreparationChange(set, kept) : "no pitch";
    Check(lost.empty(), "the pitch settings read back as they were: " + lost);
    Check(Has(cyxwiz::AudioPreparationChange(*read->audio, spoken), "the model trained without it") &&
              Has(cyxwiz::AudioPreparationChange(spoken, *read->audio), "the model trained with it"),
          "a graph that reads pitch, or stops reading it, is refused");
    const auto pitch_change = [&](const std::function<void(cyxwiz::AudioPitchConfig&)>& edit) {
        cyxwiz::AudioPreparation now = spoken;
        edit(*now.pitch);
        return cyxwiz::AudioPreparationChange(spoken, now);
    };
    Check(pitch_change([](auto& p) { p.spec.f_min = 80.0f; }) ==
                  "the Pitch's lowest pitch is now 80 Hz; the model trained with 65 Hz" &&
              Has(pitch_change([](auto& p) { p.spec.f_max = 500.0f; }), "highest pitch is now 500 Hz") &&
              Has(pitch_change([](auto& p) { p.spec.threshold = 0.2f; }), "voicing threshold is now 0.2") &&
              Has(pitch_change([](auto& p) { p.per_speaker = false; }), "normalization is now whole set") &&
              Has(pitch_change([](auto& p) { ++p.spec.pitch_version; }), "measures pitch by version"),
          "each pitch setting is compared by name");
    json unknown = preparation;
    unknown["audio"]["feature"]["scale"] = "loud";
    Check(!cyxwiz::PreparationManifestFromJson(unknown.dump(), error) && Has(error, "unknown audio scale 'loud'"),
          "a word this Engine does not know is refused: " + error);
}

// Each setting alone, against the run's. A 0 that follows another setting is
// the value it gives.
void TestChanges() {
    std::cout << "what differs\n";
    const auto preparation = [](const Params& changed, T type = T::MelSpectrogram) {
        return *cyxwiz::RunAudioPreparation(Config(MelGraph(changed, type)));
    };
    const auto base = preparation({});
    const auto change = [&](const Params& changed, T type = T::MelSpectrogram) {
        return cyxwiz::AudioPreparationChange(base, preparation(changed, type));
    };
    Check(change({}).empty(), "the same node " + change({}));
    Check(change({{"win_length", "256"}, {"fmax", "4000"}}).empty(), "the values a 0 stands for " + change({{"win_length", "256"}}));
    Check(change({{"scale", "log"}}) == "the Mel Spectrogram's scale is now log; the model trained with db",
          "the scale: " + change({{"scale", "log"}}));
    const std::vector<std::pair<Params, std::string>> cases = {
        {{{"n_fft", "512"}}, "n_fft is now 512"},
        {{{"win_length", "200"}}, "window length is now 200"},
        {{{"hop_length", "64"}}, "hop length is now 64"},
        {{{"window", "hamming"}}, "window is now hamming"},
        {{{"center", "false"}}, "centre frames is now off"},
        {{{"pad_mode", "constant"}}, "padding is now constant"},
        {{{"power", "1"}}, "power is now 1"},
        {{{"n_mels", "10"}}, "n_mels is now 10"},
        {{{"fmin", "50"}}, "fmin is now 50"},
        {{{"fmax", "3000"}}, "fmax is now 3000"},
        {{{"mel_scale", "slaney"}}, "mel scale is now slaney"},
        {{{"mel_norm", "slaney"}}, "mel norm is now slaney"},
        {{{"top_db", "60"}}, "top dB is now 60"},
        {{{"floor", "1e-8"}}, "floor is now 1e-08"},
    };
    std::string missed;
    for (const auto& [changed, named] : cases)
        if (!Has(change(changed), named)) missed += named + " (" + change(changed) + ") ";
    Check(missed.empty(), "every setting by its name: " + missed);
    Check(Has(change({{"n_mfcc", "5"}}, T::MFCC), "feature node is now an MFCC; the model trained with a Mel Spectrogram"),
          "another node: " + change({{"n_mfcc", "5"}}, T::MFCC));
    Check(cyxwiz::AudioPreparationChange(preparation({{"scale", "log"}, {"top_db", "60"}}), preparation({{"scale", "log"}})).empty(),
          "top dB without dB does not matter");
    // Deltas, both ways, and their window.
    Check(change({{"deltas", "delta"}}) == "the Mel Spectrogram's deltas is now its deltas; the model trained with none",
          "deltas added: " + change({{"deltas", "delta"}}));
    const std::string removed = cyxwiz::AudioPreparationChange(preparation({{"deltas", "delta_delta"}}), base);
    Check(removed == "the Mel Spectrogram's deltas is now none; the model trained with its deltas and delta-deltas",
          "deltas taken away: " + removed);
    const std::string window = cyxwiz::AudioPreparationChange(preparation({{"deltas", "delta"}}),
                                                              preparation({{"deltas", "delta"}, {"delta_win_length", "9"}}));
    Check(Has(window, "delta window is now 9 frames; the model trained with 5 frames"), "another delta window: " + window);
    Check(change({{"delta_win_length", "9"}}).empty(), "the window without deltas does not matter");
    // As a checkpoint's file gives them back.
    const auto with_deltas = preparation({{"deltas", "delta_delta"}, {"delta_win_length", "9"}});
    const auto read_back = cyxwiz::AudioPreparationFromJson(cyxwiz::AudioPreparationToJson(with_deltas));
    Check(read_back.deltas == cyxwiz::AudioDeltas::DeltaDelta && read_back.delta_win_length == 9 &&
              cyxwiz::AudioPreparationChange(read_back, with_deltas).empty(),
          "the saved record gives back the deltas and their window");
    auto other = base;
    other.spec.sample_rate = 16000;
    Check(Has(cyxwiz::AudioPreparationChange(base, other), "sample rate is now 16000 Hz; the model trained with 8000 Hz"),
          "the Data Input's rate: " + cyxwiz::AudioPreparationChange(base, other));
    other.clip_samples = 0;  // the data is not loaded
    Check(cyxwiz::AudioPreparationChange(base, other).empty(), "unless it is not known yet");
    other = base;
    other.clip_samples = 4000;
    Check(Has(cyxwiz::AudioPreparationChange(base, other), "clip length is now 4000 samples"), "the clips' length");
    other = base;
    other.spec.dsp_version = 0;
    Check(Has(cyxwiz::AudioPreparationChange(other, base), "by version 1; the model trained with version 0"),
          "the DSP version: " + cyxwiz::AudioPreparationChange(other, base));
}

// No feature node (TOFIX251 251.10d): the model reads the raw waveform, and
// the record says so ("waveform", no feature settings) and compares as one.
void TestWaveformRecord() {
    std::cout << "the raw waveform\n";
    cyxwiz::TrainingConfiguration config;
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    config.audio_preprocessing.has_feature_node = false;
    config.audio_preprocessing.spec.sample_rate = kRate;
    config.audio_preprocessing.clip_samples = 2000;
    config.audio_preprocessing.clip_mode = cyxwiz::AudioClipMode::Whole;
    const auto waveform = cyxwiz::RunAudioPreparation(config);
    Check(waveform && waveform->feature == cyxwiz::AudioFeatureType::None && waveform->clip == "whole",
          "an audio run without a feature node has a record");
    if (!waveform) return;
    const json j = cyxwiz::AudioPreparationToJson(*waveform);
    std::cout << "    " << j.dump() << "\n";
    Check(j.at("feature") == json{{"type", "waveform"}} && j.at("decode").at("sample_rate") == kRate &&
              j.at("clip").at("part") == "whole" && j.at("dsp_version") == cyxwiz::audio::kDspVersion,
          "the record names the waveform, with the decoding and the clip and no feature settings");
    const auto read = cyxwiz::AudioPreparationFromJson(j);
    Check(cyxwiz::AudioPreparationToJson(read) == j && cyxwiz::AudioPreparationChange(*waveform, read).empty(),
          "and reads back as it was");
    const auto mel = *cyxwiz::RunAudioPreparation(Config(MelGraph()));
    const std::string to_mel = cyxwiz::AudioPreparationChange(*waveform, mel);
    Check(to_mel == "the model's input is now a Mel Spectrogram; the model trained on the raw waveform (no feature node)",
          "a waveform model read by a graph with features: " + to_mel);
    const std::string to_waveform = cyxwiz::AudioPreparationChange(mel, *waveform);
    Check(Has(to_waveform, "the model's input is now the raw waveform (no feature node); the model trained on a Mel "
                           "Spectrogram"),
          "a features model read by a graph without: " + to_waveform);
    auto scaled = *waveform;
    scaled.normalization = "per_clip";
    Check(Has(cyxwiz::AudioPreparationChange(*waveform, scaled), "per clip"),
          "Normalize on the waveform is compared: " + cyxwiz::AudioPreparationChange(*waveform, scaled));
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Tabular;
    Check(!cyxwiz::RunAudioPreparation(config), "a graph whose data is not audio has none");
}

std::string RunTestError(const Entry& entry, const cyxwiz::TrainingConfiguration& config, const Trained& trained) {
    cyxwiz::TestExecutor tester(config, cyxwiz::AudioTrainingRecipe(entry).make_test);
    tester.SetModel(trained.model);
    tester.SetTrainedRun(*trained.run);
    try {
        tester.Test(4);
    } catch (const std::exception& e) {
        return e.what();
    }
    return tester.GetMetrics().is_complete ? "" : tester.GetMetrics().status_message;
}

void TestRunTest(const Entry& entry, const Trained& trained) {
    std::cout << "Run Test after training\n";
    Check(RunTestError(entry, Config(MelGraph()), trained).empty(),
          "the graph it trained on: " + RunTestError(entry, Config(MelGraph()), trained));
    // The same [frames, bins]: nothing else would tell.
    const std::string scale = RunTestError(entry, Config(MelGraph({{"scale", "log"}})), trained);
    Check(Has(scale, "the graph changed since training (the Mel Spectrogram's scale is now log; the model trained with db)"),
          "another scale is refused: " + scale);
    // The same data loaded at another length.
    Entry longer = entry;
    longer.max_duration = 0.256f;
    cyxwiz::LoadAudioManifest(longer);
    const std::string clips = RunTestError(longer, Config(MelGraph()), trained);
    Check(Has(clips, "clip length is now 2048 samples; the model trained with 2000"), "another clip length is refused: " + clips);
    const std::string deltas = RunTestError(entry, Config(MelGraph({{"deltas", "delta"}})), trained);
    Check(Has(deltas, "the Mel Spectrogram's deltas is now its deltas; the model trained with none"),
          "a model trained without deltas, tested with them, is refused: " + deltas);
}

// A model trained with deltas, tested without them (or with another window).
void TestTrainedWithDeltas(const Entry& entry, const fs::path& work) {
    std::cout << "Run Test of a model trained with deltas\n";
    const Params with = {{"deltas", "delta_delta"}, {"delta_win_length", "3"}};
    const Trained trained = Train(entry, Config(MelGraph(with)), work / "deltas");
    Check(trained.metrics.terminal_status == "completed", "it trains " + trained.error + trained.metrics.terminal_reason);
    if (!trained.run) return;
    Check(RunTestError(entry, Config(MelGraph(with)), trained).empty(),
          "the same graph tests: " + RunTestError(entry, Config(MelGraph(with)), trained));
    const std::string without = RunTestError(entry, Config(MelGraph()), trained);
    Check(Has(without, "the Mel Spectrogram's deltas is now none; the model trained with its deltas and delta-deltas"),
          "without the deltas it is refused: " + without);
    const std::string window = RunTestError(entry, Config(MelGraph({{"deltas", "delta_delta"}, {"delta_win_length", "5"}})), trained);
    Check(Has(window, "delta window is now 5 frames; the model trained with 3 frames"), "another window is refused: " + window);
}

void TestLoadedCheckpoint(const fs::path& checkpoint, const fs::path& older) {
    std::cout << "a checkpoint loaded for Run Test\n";
    auto& manager = cyxwiz::TrainingManager::Instance();
    const auto load = [&](const Params& changed, const fs::path& from) {
        return manager.LoadCheckpointForEvaluation(Config(MelGraph(changed)), nullptr, from.string());
    };
    const auto same = load({}, checkpoint);
    Check(same.success, "with the graph it trained on " + same.error_message);
    const auto snapshot = manager.GetActiveModelSnapshot();
    const auto info = manager.GetActiveModelInfo();
    Check(snapshot.model && snapshot.model == manager.GetActiveModel() &&
              snapshot.info == manager.GetActiveModelSnapshot().info &&
              snapshot.info->checkpoint_path == info.checkpoint_path &&
              snapshot.metrics->checkpoint_used == info.checkpoint_path && !snapshot.optimizer,
          "readers share the active checkpoint and its metadata");
    const auto recorded = info.evaluation_config ? cyxwiz::RunAudioPreparation(*info.evaluation_config) : std::nullopt;
    Check(recorded && recorded->clip_samples == 2000 && recorded->spec.sample_rate == kRate,
          "the model in use keeps the checkpoint's record");
    const auto scale = load({{"scale", "linear"}}, checkpoint);
    Check(!scale.success && Has(scale.error_message, "scale is now linear; the model trained with db"),
          "with another scale it is refused: " + scale.error_message);
    const auto unrecorded = load({}, older);
    Check(!unrecorded.success && Has(unrecorded.error_message, "does not record how recordings became its features") &&
              Has(unrecorded.error_message, "train again"),
          "without the record it is refused: " + unrecorded.error_message);
    Check(manager.GetActiveModelSnapshot().info == snapshot.info, "failed loads leave the published metadata intact");
    if (snapshot.info->evaluation_config) {
        const auto original = snapshot.info->evaluation_config->decision;
        auto edited = original;
        edited.has_threshold = !original.has_threshold;
        Check(manager.SetActiveModelDecision(edited).empty(), "update the checkpoint decision");
        const auto changed = manager.GetActiveModelSnapshot();
        Check(changed.model == snapshot.model && changed.info != snapshot.info &&
                  changed.info->evaluation_config->decision.has_threshold == edited.has_threshold &&
                  snapshot.info->evaluation_config->decision.has_threshold == original.has_threshold,
              "changing a decision leaves earlier readers intact");
        Check(manager.SetActiveModelDecision(original).empty(), "restore the original decision");
    }
    manager.ClearTrainedModel();
    const auto cleared = manager.GetActiveModelSnapshot();
    Check(!cleared.model && !cleared.info->evaluation_config && snapshot.model && snapshot.info->evaluation_config &&
              cleared.metrics->checkpoint_used.empty() && snapshot.metrics->checkpoint_used == info.checkpoint_path,
          "clearing the live model preserves the reader's snapshot");
}

void TestWarmStart(const Entry& entry, const fs::path& work, const fs::path& checkpoint, const fs::path& older) {
    std::cout << "a warm start\n";
    const auto start = [&](const Params& changed, const fs::path& from) {
        auto config = Config(MelGraph(changed));
        config.initialize_from_checkpoint = from.string();
        return Train(entry, config, work).metrics;
    };
    const auto same = start({}, checkpoint);
    Check(same.terminal_status == "completed", "from the same features " + same.terminal_reason);
    const auto scale = start({{"scale", "log"}}, checkpoint);
    Check(scale.terminal_status == "failed" && Has(scale.terminal_reason, "warm_start_failed: the Mel Spectrogram's scale is now log"),
          "from another scale is refused: " + scale.terminal_reason);
    const auto unrecorded = start({}, older);
    Check(unrecorded.terminal_status == "failed" && Has(unrecorded.terminal_reason, "train again"),
          "from a checkpoint without the record too: " + unrecorded.terminal_reason);
}

void TestResume(const Entry& entry, const fs::path& work, const fs::path& checkpoint, const fs::path& older) {
    std::cout << "a resume\n";
    const auto resume = [&](const Entry& data, const Params& changed, const fs::path& from, bool named) {
        auto config = Config(MelGraph(changed));
        config.epochs = 3;
        return Train(data, config, work, [&](cyxwiz::TrainingExecutor& run) {
            cyxwiz::RunIdentity identity;  // a host that states neither graph nor files
            if (named) identity = Identity(MelGraph(changed), data);
            run.SetResumeFrom(from);
            run.EnableResumeCheckpoints(identity, 100);
        }).metrics;
    };
    const auto same = resume(entry, {}, checkpoint, true);
    Check(same.terminal_status == "completed" && same.last_executed_epoch == 3, "the same run goes on " + same.terminal_reason);
    const auto scale = resume(entry, {{"scale", "log"}}, checkpoint, false);
    Check(scale.terminal_status == "failed" && Has(scale.terminal_reason, "resume_failed: the Mel Spectrogram's scale is now log"),
          "another scale is refused: " + scale.terminal_reason);
    const auto unrecorded = resume(entry, {}, older, true);
    Check(unrecorded.terminal_status == "failed" && Has(unrecorded.terminal_reason, "train again"),
          "a checkpoint without the record too: " + unrecorded.terminal_reason);

    // One recording written again in its place, with as many bytes: the folder
    // itself keeps its size and time.
    const fs::path recording = fs::path(entry.folder_path) / "a" / "c0.wav";
    const auto folder_time = fs::last_write_time(entry.folder_path);
    cyxwiz::test::WriteAudio(recording, cyxwiz::test::kWav, kRate, cyxwiz::test::Tone(1500, 305.0, kRate));
    fs::last_write_time(recording, fs::last_write_time(recording) + std::chrono::seconds(2));
    Check(fs::last_write_time(entry.folder_path) == folder_time, "the folder's own time does not tell");
    Entry again = entry;
    cyxwiz::LoadAudioManifest(again);
    cyxwiz::DataRegistry::Instance().RegisterAudioDataset(kDataset, again);
    const auto rewritten = resume(again, {}, checkpoint, true);
    Check(rewritten.terminal_status == "failed" && Has(rewritten.terminal_reason, "are not those the checkpoint's run read"),
          "a recording written again is refused: " + rewritten.terminal_reason);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_audio_preparation")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_audio_preparation_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const Entry entry = WriteClips(root / "tones");
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset(kDataset, entry);
        const fs::path run_folder = root / "run";
        const Trained trained = Train(entry, Config(MelGraph()), root, [&](cyxwiz::TrainingExecutor& run) {
            run.SetRunFolder(run_folder);
            run.EnableResumeCheckpoints(Identity(MelGraph(), entry), 100);
        });
        const auto checkpoint = cyxwiz::FindRunCheckpoint(run_folder, cyxwiz::RunCheckpoint::LatestResume);
        Check(trained.metrics.terminal_status == "completed" && checkpoint.has_value(),
              "a run trains and keeps its checkpoint " + trained.error + trained.metrics.terminal_reason);
        if (checkpoint) {
            const fs::path older = WithoutAudioRecord(*checkpoint, root / "older" / checkpoint->filename());
            TestRecord(*checkpoint);
            TestChanges();
            TestWaveformRecord();
            TestRunTest(entry, trained);
            TestTrainedWithDeltas(entry, root);
            TestLoadedCheckpoint(*checkpoint, older);
            TestWarmStart(entry, root, *checkpoint, older);
            TestResume(entry, root, *checkpoint, older);
        }
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset(kDataset);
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
    std::cout << "Audio preparation passed\n";
    return 0;
}
