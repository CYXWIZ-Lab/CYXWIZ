// A graph on a paired speech Data Loader's named pins trains, resumes and is
// tested (TOFIX251 251.13), through the Engine's own path: the Data Input's
// set registered as the loader registers it, the graph compiled, and the
// media recipe ResolveRun hands the Engine (AudioTrainingRecipe, the speech
// recipe for a paired entry) building the recordings batcher from the run.
//
// The graph is the design's acceptance graph (Q4 (b),
// paired_speech_graph_test_util.h): text -> Embedding -> Global Avg Pool,
// audio -> Mel Spectrogram -> Global Avg Pool, Concatenate -> Dense -> Cross
// Entropy on the speaker pin. The set: 16 tones at 8 kHz with their texts,
// three speakers, each speaker's tone at its own pitch; the Data Split gives
// 8 Train, 4 Validation and 4 Test rows in file order (every speaker in
// Train), the Data Loader shuffled batches of 2 for 5 epochs: 20 steps.
//
// Checked: the run trains its 20 steps and its loss falls; the character
// vocabulary and the speaker map are fitted on the 8 Train rows and kept
// with the model (the run's configuration and its checkpoints); a run
// resumed from a checkpoint inside epoch 3 ends with the straight run's
// parameters, bit for bit on the CPU; Run Test after training reports the
// 4 test rows' loss and accuracy, keeps no per-row results
// (kTestRowsNotKept), and reads the model's vocabulary, never fitting one
// again (a trained run without it is refused in the batcher's words).
//
// A durations model on a set with a durations column (TOFIX251 251.14): the
// model reads the text, and a Mel Spectrogram linked from the audio pin, its
// output unlinked, gives the frames the durations are counted in. Durations
// made with its settings fit; with its hop changed, the batcher refuses them.
// The model (text -> Embedding -> Transformer Encoder -> Time Distributed 1,
// a masked MSE on log(1 + durations)) trains its 20 steps and its loss falls,
// each epoch's loss the square of its RMSE; resumed inside epoch 3 it ends
// with the straight run's parameters and its epochs' loss, MAE and RMSE, bit
// for bit on the CPU; Run Test counts the test rows' real tokens only.
// Prints "test_speech_training: N ms". Runs on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "../src/core/debug_executor.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/layer_capture.h"
#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/audio_features.h"
#include "../src/core/audio_input_presentation.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/data_registry.h"
#include "../src/core/executable_model.h"
#include "../src/core/fitted_step.h"
#include "../src/core/loss_node_types.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/recordings_batcher.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Entry = cyxwiz::DataRegistry::AudioDatasetEntry;
namespace paired = cyxwiz::test::paired_graph;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

std::string ThrownBy(const std::function<void()>& call) {
    try {
        call();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

constexpr int kRate = 8000;
constexpr int kEpochs = 5;
constexpr int kBatch = 2;
const std::vector<std::string> kTexts = {"the cat",  "a dog",   "hello",   "ok then", "bird song", "sea",
                                         "go home",  "red",     "blue sky", "x y z",  "mind",      "fin",
                                         "low tide", "an owl",  "rain",    "quiet"};
const std::vector<std::string> kSpeakers = {"ann", "bob", "cid"};

size_t Samples(size_t row) { return 2000 + 500 * (row % 4); }

// Row r: speaker r % 3, a tone at that speaker's pitch, 0.25 to 0.44 s. With
// `durations`, a durations column made with that spec: each character the
// row's frames over its characters, the remainder on the last.
Entry WriteSet(const fs::path& folder, const cyxwiz::audio::AudioFeatureSpec* durations = nullptr) {
    fs::create_directories(folder / "wavs");
    std::ofstream out(folder / "metadata.csv", std::ios::binary);
    out << "file|text|speaker" << (durations ? "|durations" : "") << "\n";
    for (size_t r = 0; r < kTexts.size(); ++r) {
        const size_t speaker = r % kSpeakers.size();
        const std::string name = "wavs/r" + std::to_string(r) + ".wav";
        cyxwiz::test::WriteAudio(folder / name, cyxwiz::test::kWav, kRate,
                                 cyxwiz::test::Tone(Samples(r), 250.0 + 450.0 * static_cast<double>(speaker) +
                                                                    5.0 * static_cast<double>(r),
                                                    kRate, 0.3));
        out << name << '|' << kTexts[r] << '|' << kSpeakers[speaker];
        if (durations) {
            const int64_t frames = cyxwiz::audio::FrameCount(*durations, static_cast<int64_t>(Samples(r)));
            const int64_t characters = static_cast<int64_t>(kTexts[r].size());
            std::vector<int32_t> d(kTexts[r].size(), static_cast<int32_t>(frames / characters));
            d.back() += static_cast<int32_t>(frames % characters);
            out << '|' << cyxwiz::SpeechDurationsText(d);
        }
        out << "\n";
    }
    out.close();
    Entry entry;
    entry.paired = true;
    entry.labeled_subdirs = false;
    entry.csv_path = folder / "metadata.csv";
    entry.folder_path = folder;
    entry.target_sr = kRate;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    entry.durations_mode = durations ? cyxwiz::AudioDurationsMode::Column : cyxwiz::AudioDurationsMode::Align;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

std::vector<float> Floats(const cyxwiz::Tensor& tensor) {
    const float* data = tensor.ReadData<float>();
    return std::vector<float>(data, data + tensor.NumElements());
}

struct Run {
    std::string error;
    int batches = 0;
    cyxwiz::TrainingMetrics metrics;
    std::map<std::string, std::vector<float>> parameters;
    std::shared_ptr<cyxwiz::IExecutableModel> model;
    std::optional<cyxwiz::TrainedRun> trained;
};

// One run through the recipe the Engine hands a paired set to: a straight
// run keeping a resume checkpoint every 2 steps in `folder`, or a run
// resumed from `resume_from`.
Run TrainSpeech(const Entry& entry, cyxwiz::TrainingConfiguration config, const fs::path& folder,
                const fs::path& resume_from = {}) {
    Run out;
    config.model_seed = 7;
    config.dataloader_seed = 7;
    config.log_interval = 1;  // every batch
    config.num_workers = 0;
    config.early_stopping_patience = 0;
    config.save_best_checkpoint = false;  // the last weights, not a restored best
    config.checkpoint_dir = (folder / "checkpoints").string();
    cyxwiz::test::PinTrainingDevice();
    const cyxwiz::TrainingRecipe recipe = cyxwiz::AudioTrainingRecipe(entry);
    if (!recipe) {
        out.error = recipe.error;
        return out;
    }
    auto executor = recipe.make(config, config.batch_size, out.error);
    if (!executor) return out;
    if (resume_from.empty()) {
        // The resumed branch has capture off. Its parameters and metrics
        // must still agree with the uninterrupted, observed branch.
        cyxwiz::TrainingExecutor::LayerSnapshotSchedule snapshots;
        snapshots.save = false;
        snapshots.every_epochs = 1;
        snapshots.source_count = 2;
        executor->EnableLayerSnapshots(std::move(snapshots));
        executor->SetRunFolder(folder);
        executor->EnableResumeCheckpoints({"speech-training"}, 1000, 2);
    } else {
        executor->SetResumeFrom(resume_from);
    }
    executor->Train(config.epochs, config.batch_size, [&](int, int, int, float, float) { ++out.batches; });
    out.metrics = executor->GetMetrics();
    if (resume_from.empty()) {
        const auto snapshots = executor->LayerSnapshots();
        Check(snapshots.size() == static_cast<size_t>(config.epochs), "one named capture per epoch");
        for (const auto& snapshot : snapshots) {
            bool outputs = false, gradients = false;
            if (snapshot.capture) {
                for (const auto& layer : snapshot.capture->Layers()) {
                    outputs |= layer.Find(cyxwiz::CapturedTensorRole::Output) != nullptr;
                    gradients |= layer.Find(cyxwiz::CapturedTensorRole::Gradient) != nullptr;
                }
            }
            Check(outputs && gradients, "named inputs retain outputs and parameter gradients");
        }
    }
    if (cyxwiz::IExecutableModel* model = executor->GetExecutableModel())
        for (const auto& [name, tensor] : model->GetParameters()) out.parameters[name] = Floats(tensor);
    out.trained = cyxwiz::TrainedRun{executor->GetConfig(), executor->GetLabelPolicy()};
    out.model = std::shared_ptr<cyxwiz::IExecutableModel>(executor->ReleaseModel());
    return out;
}

// The straight run's first checkpoint inside epoch 3 (after its second
// step), as the run kept it; empty when it kept none.
std::string CheckpointInsideEpoch3(const fs::path& straight) {
    std::string inside;
    std::error_code ec;
    for (const auto& item : fs::directory_iterator(straight, ec)) {
        const std::string name = item.path().filename().string();
        if (name.rfind("resume-0003-", 0) == 0 && name != cyxwiz::TrainingResumeCheckpointName(3, 0) &&
            (inside.empty() || name < inside))
            inside = name;
    }
    return inside;
}

// A run resumed from the straight run's checkpoint `inside`, in work/resumed.
Run ResumeInside(const Entry& entry, const cyxwiz::TrainingConfiguration& config, const fs::path& work,
                 const std::string& inside) {
    fs::create_directories(work / "resumed");
    fs::copy(work / "straight" / inside, work / "resumed" / inside, fs::copy_options::recursive);
    return TrainSpeech(entry, config, work / "resumed", work / "resumed" / inside);
}

// The same on the CPU bit for bit; on another device within 1e-6 + 1e-5 |v|.
bool Same(float resumed, float straight) {
    return cyxwiz::test::TrainingTestDevice().name == "cpu"
               ? resumed == straight
               : std::fabs(resumed - straight) <= 1e-6 + 1e-5 * std::fabs(straight);
}

struct Gap {
    size_t compared = 0, differ = 0;
};

// Each named series of `straight` against `resumed`'s; a missing series or one
// of another length counts as one that differs.
Gap Compare(const std::map<std::string, std::vector<float>>& straight,
            const std::map<std::string, std::vector<float>>& resumed) {
    Gap gap;
    for (const auto& [name, values] : straight) {
        const auto it = resumed.find(name);
        if (it == resumed.end() || it->second.size() != values.size()) {
            ++gap.differ;
            continue;
        }
        for (size_t i = 0; i < values.size(); ++i, ++gap.compared)
            if (!Same(it->second[i], values[i])) ++gap.differ;
    }
    return gap;
}

// The steps' kinds and the Train rows each was fitted on.
std::string StepsText(const std::vector<cyxwiz::FittedStep>& steps) {
    std::string text;
    for (const auto& step : steps) text += step.kind + " (" + std::to_string(step.fitted_on) + ") ";
    return text;
}

bool KeepsTextSteps(const std::vector<cyxwiz::FittedStep>& steps) {
    const cyxwiz::FittedStep* vocabulary = cyxwiz::FindFittedStep(steps, cyxwiz::kTextCharacters);
    const cyxwiz::FittedStep* speakers = cyxwiz::FindFittedStep(steps, cyxwiz::kCategoryValues, "speaker");
    return vocabulary && speakers && vocabulary->fitted_on == 8 && speakers->fitted_on == 8;
}

void CheckNamedDebug(cyxwiz::TrainingConfiguration local) {
    cyxwiz::test::PinTrainingDevice();
    cyxwiz::DebugSampleRequest request;
    request.count = 2;
    const auto sample = cyxwiz::MakeDebugSample(local, request);
    Check(sample.ok() && sample.named_sample && sample.named_sample->HasFields(),
          "Local Debug resolves a real named sample " + sample.unavailable);
    if (sample.named_sample) {
        cyxwiz::DebugExecutor debug(local);
        debug.SetNamedSample(sample.named_sample, sample.description);
        debug.SetLayerCapture({});
        const auto result = debug.Run();
        Check(result.success && result.loss_finite && result.layer_capture && !result.layer_capture->Layers().empty(),
              "named Local Debug through backward and update " + result.failure_summary);
    }
}

void TestTrainResumeAndRunTest(const Entry& entry, const fs::path& work) {
    std::cout << "the acceptance graph trains, resumes and is tested\n";
    paired::Acceptance a = paired::AcceptanceGraph(
        "speaker", {}, "64",
        paired::PairedBase({}, "speech", {},
                           {{"batch_size", std::to_string(kBatch)}, {"epochs", std::to_string(kEpochs)}, {"shuffle", "true"}}));
    a.g.Node(a.adam).parameters["learning_rate"] = "0.01";
    const cyxwiz::TrainingConfiguration config = paired::Compile(a.g);
    Check(!config.HasErrors() && config.HasFields() && !config.losses.empty() &&
              config.losses.front().target_part == "speaker" && config.batch_size == kBatch && config.epochs == kEpochs,
          "it compiles on the registered set: " + paired::ErrorsOf(config));
    if (config.HasErrors()) return;

    CheckNamedDebug(config);
    const Run straight = TrainSpeech(entry, config, work / "straight");
    const auto& s = straight.metrics;
    Check(straight.error.empty() && s.terminal_status == "completed" && straight.batches == 20,
          "it trains its 20 steps (" + std::to_string(straight.batches) + ", " + s.terminal_status + ": " +
              s.terminal_reason + straight.error + ")");
    Check(s.loss_history.size() == static_cast<size_t>(kEpochs) && s.loss_history.back() < s.loss_history.front(),
          "the loss falls (" + (s.loss_history.empty() ? std::string("none")
                                                        : std::to_string(s.loss_history.front()) + " to " +
                                                              std::to_string(s.loss_history.back())) +
              ")");
    const std::vector<cyxwiz::FittedStep> steps =
        straight.trained ? straight.trained->config.fitted_steps : std::vector<cyxwiz::FittedStep>{};
    Check(KeepsTextSteps(steps), "the vocabulary and the speaker map, fitted on the 8 Train rows, are kept with the run: " +
                                     StepsText(steps));

    // The Normalize node's Properties find its statistics by the node's name.
    cyxwiz::TrainingConfiguration scaled = config;
    scaled.epochs = 1;
    scaled.preprocessing.has_normalization = true;
    scaled.preprocessing.norm_statistics = "per_bin";
    scaled.preprocessing.norm_node_name = "Scaling";
    const Run normalized = TrainSpeech(entry, scaled, work / "scaled");
    const std::string shown = cyxwiz::audio_input_view::NormalizeState(
        "per_bin", "Scaling", normalized.trained ? &normalized.trained->config : nullptr, 0);
    Check(normalized.error.empty() && Has(shown, "Fitted on 8 Train clips"),
          "a Normalize per bin shows the statistics of the 8 Train rows after training: " + shown + normalized.error);

    const std::string inside = CheckpointInsideEpoch3(work / "straight");
    Check(!inside.empty(), "the straight run kept a checkpoint inside epoch 3");
    if (inside.empty()) return;
    std::string open_error;
    const auto checkpoint = cyxwiz::OpenCheckpoint(work / "straight" / inside, open_error);
    Check(checkpoint && KeepsTextSteps(checkpoint->Preparation().fitted_steps),
          "the checkpoint keeps the vocabulary and the speaker map" + open_error);
    const Run resumed = ResumeInside(entry, config, work, inside);
    const Gap gap = Compare(straight.parameters, resumed.parameters);
    Check(resumed.error.empty() && resumed.metrics.terminal_status == "completed" && resumed.metrics.resume_exact &&
              gap.compared > 0 && gap.differ == 0,
          "resumed from " + inside + ", it ends with the straight run's parameters (" + std::to_string(gap.compared) +
              " values, " + std::to_string(gap.differ) + " differ" + resumed.error +
              (resumed.metrics.resume_exact ? "" : ", not exact: " + resumed.metrics.resume_not_exact_reason) + ")");

    // Run Test: the 4 test recordings, read with the model's vocabulary and map.
    if (!straight.model || !straight.trained) return;
    const cyxwiz::TrainingRecipe recipe = cyxwiz::AudioTrainingRecipe(entry);
    cyxwiz::TestExecutor tester(config, recipe.make_test);
    tester.SetModel(straight.model);
    tester.SetTrainedRun(*straight.trained);
    const std::string failed = ThrownBy([&] { tester.Test(kBatch); });
    const cyxwiz::TestingMetrics tested = tester.GetMetrics();
    Check(failed.empty() && tested.is_complete && tested.total_samples == 4 && std::isfinite(tested.test_loss) &&
              tested.test_loss > 0.0f && tested.test_accuracy >= 0.0f && tested.test_accuracy <= 1.0f,
          "Run Test reports the 4 test rows' loss " + std::to_string(tested.test_loss) + " and accuracy " +
              std::to_string(tested.test_accuracy) + failed);
    Check(tested.rows_note == cyxwiz::kTestRowsNotKept && tested.predictions.empty(),
          "and keeps no per-row results: " + tested.rows_note);

    // A trained run without its vocabulary: Run Test fits none of its own.
    cyxwiz::TrainedRun without = *straight.trained;
    without.config.fitted_steps.erase(
        std::remove_if(without.config.fitted_steps.begin(), without.config.fitted_steps.end(),
                       [](const cyxwiz::FittedStep& step) { return step.kind == cyxwiz::kTextCharacters; }),
        without.config.fitted_steps.end());
    cyxwiz::TestExecutor refused(config, recipe.make_test);
    refused.SetModel(straight.model);
    refused.SetTrainedRun(without);
    const std::string why = ThrownBy([&] { refused.Test(kBatch); });
    Check(Has(why, "Pin 'text': the trained model does not say which characters its texts have. Train it again."),
          "Run Test reads the model's vocabulary, never fitting one on the test rows: " + why);
}

// A durations model on the durations set `name`: text -> Embedding ->
// Transformer Encoder (d 8, 2 heads, ff 16, no dropout; the text's pad keys
// hidden) -> Time Distributed 1, the durations as log(1 + target) into a
// masked MSE Loss; the audio pin to a Mel Spectrogram (n_fft 256, hop 128)
// the model does not read. Batches of 2 for 5 epochs, shuffled; Adam at
// 0.01, as the acceptance graph's, so 20 steps show the loss fall.
paired::Graph TimedGraph(const std::string& name) {
    paired::Graph g = paired::DurationsGraph(
        {{gui::NodeType::MelSpectrogram, "Mel"}},
        paired::PairedBase({{"audio_durations", "column"}}, name, {},
                           {{"batch_size", std::to_string(kBatch)}, {"epochs", std::to_string(kEpochs)}, {"shuffle", "true"}},
                           gui::NodeType::MSELoss));
    g.Node(g.loss).parameters[cyxwiz::kLossTargetsParameter] = cyxwiz::kLossTargetsLog1p;
    int embedding = -1, head = -1;
    for (auto& node : g.nodes) {
        if (node.name == "Text embedding") embedding = node.id;
        if (node.name == "Head") head = node.id;
        if (node.type == gui::NodeType::Adam) node.parameters["learning_rate"] = "0.01";
    }
    const int encoder = g.Add(gui::NodeType::TransformerEncoder, "Text encoder",
                              {{"d_model", "8"}, {"num_heads", "2"}, {"dim_feedforward", "16"}, {"dropout", "0.0"},
                               {"ffn_dropout", "0.0"}});
    for (auto& link : g.links)
        if (link.from_node == embedding && link.to_node == head) {
            link.to_node = encoder;
            link.to_pin = g.Node(encoder).inputs.at(0).id;
        }
    g.Link(encoder, head);
    return g;
}

// The durations are counted in the frames of a feature node the model does
// not read (TOFIX251 251.14, Q15 R1): made with the unread Mel's settings,
// the set's durations fit its frames; with that Mel's hop at 64, the batcher
// refuses them in its words, naming hop 64.
void TestDurationsFitUnreadFeatureNode(const Entry& entry) {
    std::cout << "the durations fit the frames of a Mel the model does not read\n";
    const paired::Graph g = TimedGraph("timed");
    const cyxwiz::TrainingConfiguration config = paired::Compile(g);
    Check(!config.HasErrors() && config.audio_preprocessing.has_feature_node && !config.losses.empty() &&
              config.losses.front().target_part == "durations",
          "a durations model with an unread Mel compiles on the set: " + paired::ErrorsOf(config));
    if (config.HasErrors()) return;
    const std::string fitted = ThrownBy([&] {
        (void)cyxwiz::MakeRecordingsBatcher(entry, config, kBatch, cyxwiz::AudioTrainingSplit(config))->PrepareFittedSteps({}, true);
    });
    Check(fitted.empty(), "the durations fit the unread Mel's frames: " + fitted);

    paired::Graph other = TimedGraph("timed");
    for (auto& node : other.nodes)
        if (node.type == gui::NodeType::MelSpectrogram) node.parameters["hop_length"] = "64";
    const cyxwiz::TrainingConfiguration hop64 = paired::Compile(other);
    const std::string refused = ThrownBy([&] {
        (void)cyxwiz::MakeRecordingsBatcher(entry, hop64, kBatch, cyxwiz::AudioTrainingSplit(hop64))->PrepareFittedSteps({}, true);
    });
    Check(Has(refused, "frames from their Mel frames (hop 64 samples at 8000 Hz)"),
          "with its hop at 64 they do not, and the batcher says so: " + refused);
}

// The durations model trains, resumes and is tested (TOFIX251 251.14): 20
// steps whose loss falls; each epoch's loss is the square of its RMSE (both
// over the real tokens only); a run resumed inside epoch 3 ends with the
// straight run's parameters and epochs (the loss, MAE and RMSE: the real
// tokens counted before the stop are kept with the checkpoint); Run Test
// reports the loss, MAE and RMSE over the 23 real tokens of the 4 test rows.
void TestDurationsTrainResumeAndRunTest(const Entry& entry, const fs::path& work) {
    std::cout << "a durations model trains, resumes and is tested\n";
    const cyxwiz::TrainingConfiguration config = paired::Compile(TimedGraph("timed"));
    Check(!config.HasErrors() && !config.losses.empty() && config.losses.front().target_part == "durations" &&
              cyxwiz::LossTargetsLog1p(config.loss_params) && config.batch_size == kBatch && config.epochs == kEpochs,
          "it compiles, log(1 + durations) its target: " + paired::ErrorsOf(config));
    if (config.HasErrors()) return;
    // The square of an RMSE against its loss (float sums in two orders).
    const auto squares = [](float loss, float rmse) {
        return std::isfinite(loss) && loss > 0.0f && std::fabs(loss - rmse * rmse) <= 1e-4f * loss;
    };

    CheckNamedDebug(config);
    const Run straight = TrainSpeech(entry, config, work / "straight");
    const auto& s = straight.metrics;
    Check(straight.error.empty() && s.terminal_status == "completed" && straight.batches == 20,
          "it trains its 20 steps (" + std::to_string(straight.batches) + ", " + s.terminal_status + ": " +
              s.terminal_reason + straight.error + ")");
    Check(s.loss_history.size() == static_cast<size_t>(kEpochs) && s.mae_history.size() == s.loss_history.size() &&
              s.rmse_history.size() == s.loss_history.size() && s.loss_history.back() < s.loss_history.front(),
          "the loss falls, with an MAE and an RMSE each epoch (" +
              (s.loss_history.empty() ? std::string("none")
                                      : std::to_string(s.loss_history.front()) + " to " +
                                            std::to_string(s.loss_history.back())) +
              ")");
    bool squared = !s.loss_history.empty() && s.rmse_history.size() == s.loss_history.size();
    for (size_t e = 0; squared && e < s.loss_history.size(); ++e) squared = squares(s.loss_history[e], s.rmse_history[e]);
    Check(squared, "each epoch's loss is its RMSE squared: both over the real tokens");

    const std::string inside = CheckpointInsideEpoch3(work / "straight");
    Check(!inside.empty(), "the straight run kept a checkpoint inside epoch 3");
    if (inside.empty()) return;
    const Run resumed = ResumeInside(entry, config, work, inside);
    const auto& r = resumed.metrics;
    const Gap parameters = Compare(straight.parameters, resumed.parameters);
    const Gap epochs = Compare({{"loss", s.loss_history}, {"MAE", s.mae_history}, {"RMSE", s.rmse_history}},
                               {{"loss", r.loss_history}, {"MAE", r.mae_history}, {"RMSE", r.rmse_history}});
    Check(resumed.error.empty() && r.terminal_status == "completed" && r.resume_exact && parameters.compared > 0 &&
              parameters.differ == 0 && epochs.compared == 15 && epochs.differ == 0,
          "resumed from " + inside + ", it ends with the straight run's parameters (" +
              std::to_string(parameters.differ) + " of " + std::to_string(parameters.compared) +
              " differ) and epochs (" + std::to_string(epochs.differ) + " of " + std::to_string(epochs.compared) +
              " differ)" + resumed.error + (r.resume_exact ? "" : ", not exact: " + r.resume_not_exact_reason));

    if (!straight.model || !straight.trained) return;
    const cyxwiz::TrainingRecipe recipe = cyxwiz::AudioTrainingRecipe(entry);
    cyxwiz::TestExecutor tester(config, recipe.make_test);
    tester.SetModel(straight.model);
    tester.SetTrainedRun(*straight.trained);
    const std::string failed = ThrownBy([&] { tester.Test(kBatch); });
    const cyxwiz::TestingMetrics tested = tester.GetMetrics();
    size_t tokens = 0;
    for (size_t row = 12; row < kTexts.size(); ++row) tokens += kTexts[row].size();
    Check(failed.empty() && tested.is_complete && tested.regression_mode && tested.total_samples == 4 &&
              tested.total_target_values == tokens && std::isfinite(tested.test_mae) && tested.test_mae > 0.0f &&
              squares(tested.test_loss, tested.test_rmse),
          "Run Test reports the loss " + std::to_string(tested.test_loss) + ", MAE " +
              std::to_string(tested.test_mae) + " and RMSE " + std::to_string(tested.test_rmse) + " over the " +
              std::to_string(tested.total_target_values) + " real tokens of the 4 test rows (" +
              std::to_string(tokens) + ")" + failed);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_speech_training")) return 1;
    const auto start = std::chrono::steady_clock::now();
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_speech_training_" + std::to_string(start.time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const Entry entry = WriteSet(root / "speech");
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset("speech", entry);
        TestTrainResumeAndRunTest(entry, root / "runs");
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("speech");

        // The durations made with the graph's unread Mel's own settings.
        cyxwiz::AudioPreprocessingConfig mel;
        for (const auto& node : TimedGraph("timed").nodes)
            if (node.type == gui::NodeType::MelSpectrogram) cyxwiz::ReadAudioFeatureNode(node, mel);
        const cyxwiz::audio::AudioFeatureSpec spec = cyxwiz::AudioFeatureSpecOf(mel, kRate);
        const Entry timed = WriteSet(root / "timed", &spec);
        cyxwiz::DataRegistry::Instance().RegisterAudioDataset("timed", timed);
        TestDurationsFitUnreadFeatureNode(timed);
        TestDurationsTrainResumeAndRunTest(timed, root / "timed_runs");
        cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("timed");
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    const std::string device = cyxwiz::test::TrainingDeviceProblem();
    Check(device.empty(), "every run stayed on the test device " + device);
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ec;
    fs::remove_all(root, ec);
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    std::printf("test_speech_training: %lld ms\n", static_cast<long long>(ms));
    std::cout << (failures ? "FAILED: " + std::to_string(failures) + " checks\n" : std::string("all checks passed\n"));
    return failures ? 1 : 0;
}
