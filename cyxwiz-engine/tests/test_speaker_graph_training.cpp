// Training a graph that tells people apart (TOFIX251 251.21e).
//
// 1. Against PyTorch, step by step (fixtures/speaker_graph_pytorch.json, its
//    summary in generate_speaker_graph_fixtures.py): Embedding, Conv1D,
//    Squeeze-Excitation, Attentive Pool, Dense, Cosine Dense and an Angular
//    Margin Loss whose margin grows with the epoch, on padded rows of other
//    lengths. 20 steps: each loss, every parameter after each epoch, and each
//    epoch's Validation loss and equal error rate (Pair Metrics on the Dense in
//    the middle). The equal error rate, not the loss, picks the best epoch and
//    stops a run early; the Test rows are scored with that epoch's model. A
//    learning rate a tenth higher and a margin that does not grow are both told
//    from PyTorch's run, so the comparison can fail.
// 2. A run stopped inside an epoch and resumed ends as the run that was not.
// 3. Recordings, whole people kept apart (speaker_graph_test_util.h): the
//    people of Validation and Test are not in Train, the equal error rate judges
//    the run, the side nodes read the layer in the middle, Run Test repeats the
//    run's test, and the kept checkpoint gives a recording's voice (VoiceModel).
//    Compare Voices with that checkpoint tells the Test people apart, whom the
//    model never heard (CompareSession).
// 4. The committed example (examples/cyxgraph/speaker_verification) on made
//    voices in place of its download: it compiles, trains an epoch, and its
//    checkpoint opens in Compare Voices.
//
//   test_speaker_graph_training                       the checks
//   test_speaker_graph_training --example FOLDER [--split N] SEED...
//       trains the committed example with each seed of the Data Loader on the
//       voices make_librispeech_voices.py wrote to FOLDER, and prints the
//       figures of its README. --split: another seed of the Data Split.

#include "example_graph_test_util.h"
#include "model_session_test_util.h"
#include "speaker_graph_test_util.h"

#include "oracle/train_oracle_support.h"
#include "oracle/training_oracle_test.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/compare_presentation.h"
#include "../src/core/compare_session.h"
#include "../src/core/data_registry.h"
#include "../src/core/label_policy.h"
#include "../src/core/metric_learning_metrics.h"
#include "../src/core/path_text.h"
#include "../src/core/sample_split.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/core/trial_runner.h"
#include "../src/core/voice_model.h"
#include "../src/gui/loaders/data_loader.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

using namespace cyxwiz;
using namespace cyxwiz::test::speaker_graph;
using cyxwiz::test::Compare;
using cyxwiz::test::Difference;
using cyxwiz::test::audio_graph::Compile;
using cyxwiz::test::audio_graph::ErrorsOf;
using cyxwiz::test::audio_graph::Has;
using cyxwiz::test::audio_graph::Train;
using json = nlohmann::json;

namespace {

int failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++failures;
}

json Fixture() {
    std::ifstream in(fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures" /
                     "speaker_graph_pytorch.json");
    return json::parse(in);
}

template <typename Builder, typename Value>
std::shared_ptr<arrow::Array> ArrayOf(const std::vector<Value>& values) {
    Builder builder;
    std::shared_ptr<arrow::Array> array;
    if (!builder.AppendValues(values).ok() || !builder.Finish(&array).ok()) throw std::runtime_error("cannot build a column");
    return array;
}

// The fixture's rows as a Text Tokenizer's table, each marked with its part.
std::shared_ptr<ArrowDataset> RowsOf(const json& c) {
    const auto x = c.at("x").get<std::vector<std::vector<float>>>();
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    for (size_t t = 0; t < x.front().size(); ++t) {
        std::vector<float> column;
        for (const auto& row : x) column.push_back(row[t]);
        fields.push_back(arrow::field("tok_" + std::to_string(t), arrow::float32()));
        columns.push_back(ArrayOf<arrow::FloatBuilder>(column));
    }
    fields.push_back(arrow::field("label", arrow::int64()));
    columns.push_back(ArrayOf<arrow::Int64Builder>(c.at("y").get<std::vector<int64_t>>()));
    std::vector<int8_t> parts;
    int8_t part = 0;
    for (const char* name : {"train", "validation", "test"}) {
        parts.insert(parts.end(), c.at("rows").at(name).get<size_t>(), part);
        ++part;
    }
    fields.push_back(arrow::field(kSplitPartitionColumn, arrow::int8()));
    columns.push_back(ArrayOf<arrow::Int8Builder>(parts));
    return std::make_shared<ArrowDataset>(arrow::Table::Make(arrow::schema(fields), columns), "speaker_rows");
}

// The graph of the fixture, its margin grown over `grow_epochs`.
TrainingConfiguration ConfigOf(const json& c, int grow_epochs) {
    const auto size = [&c](const char* name) { return std::to_string(c.at("sizes").at(name).get<int>()); };
    test::GraphBuilder g;
    const int data = g.Data({c.at("tokens").get<size_t>()}, "speaker_rows");
    const int voice = g.Add(T::Dense, "Voice", {{"units", size("voice")}});
    const int last = g.Chain(
        data,
        {g.Add(T::Embedding, "Embedding", {{"num_embeddings", std::to_string(c.at("vocabulary").get<int>())},
                                           {"embedding_dim", size("embedding")}}),
         g.Add(T::Conv1D, "Conv", {{"filters", size("filters")}, {"kernel_size", "3"}, {"stride", "2"}, {"padding", "same"}}),
         g.Add(T::ReLU, "ReLU"),
         g.Add(T::SqueezeExcitation, "Gate", {{"width_mode", "exact"}, {"squeeze_channels", size("squeeze")}}),
         g.Add(T::AttentivePool, "Pool", {{kAttentionSizeParameter, size("attention")}}), voice,
         g.Add(T::CosineDense, "People", {{kCosineClassesParameter, kCosineClassesTyped},
                                          {kCosineClassCountParameter, size("classes")},
                                          {kCosineScaleParameter, std::to_string(c.at("scale").get<double>())}})});
    const int loss = g.Add(T::AngularMarginLoss, "Margin", {{kMarginParameter, std::to_string(c.at("margin").get<double>())},
                                                            {kMarginGrowParameter, std::to_string(grow_epochs)}});
    const int sgd = g.Add(T::SGD, "SGD", {{"learning_rate", std::to_string(c.at("optimizer").at("learning_rate").get<double>())},
                                          {"momentum", std::to_string(c.at("optimizer").at("momentum").get<double>())}});
    g.Finish(data, last, loss, sgd);
    const int pairs = g.Add(T::PairMetrics, "Pairs");
    g.Connect(voice, pairs, 0, 0);
    g.Connect(data, pairs, 1, 1);
    const auto graph = g.Take();
    auto config = GraphCompiler{}.Compile(graph.nodes, graph.links, true);
    if (!config.is_valid) throw std::runtime_error("the graph does not compile: " + ErrorsOf(config));
    config.token_padding = TokenPadding{0};
    config.dataset_name = "speaker_rows";
    config.epochs = c.at("epochs").get<int>();
    config.batch_size = c.at("batch_size").get<int>();
    config.has_data_split = true;
    const double all = static_cast<double>(c.at("y").size());
    config.train_ratio = static_cast<float>(c.at("rows").at("train").get<double>() / all);
    config.val_ratio = static_cast<float>(c.at("rows").at("validation").get<double>() / all);
    config.test_ratio = static_cast<float>(c.at("rows").at("test").get<double>() / all);
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = false;
    config.validation_freq = 1;
    config.early_stopping_patience = 0;
    config.num_workers = 0;
    config.log_interval = 1;  // the callback's loss is read back at every step
    config.model_seed = 7;
    config.dataloader_seed = 7;
    return config;
}

// The starting weights as a PyTorch model of the graph's node names saves
// them: the name of each in torch's module of that node.
void WriteStart(const json& c, const fs::path& file) {
    static const std::map<std::string, std::string> kTorchNames = {
        {"weights", "weight"},          {"reduce_weight", "fc1.weight"}, {"reduce_bias", "fc1.bias"},
        {"expand_weight", "fc2.weight"}, {"expand_bias", "fc2.bias"}};
    json header = json::object();
    std::vector<float> values;
    for (const auto& [name, tensor] : c.at("parameters").items()) {
        const size_t slash = name.find('/');
        const std::string key = name.substr(slash + 1);
        const auto torch_name = kTorchNames.find(key);
        const auto own = tensor.at("values").get<std::vector<float>>();
        const size_t begin = values.size() * sizeof(float);
        values.insert(values.end(), own.begin(), own.end());
        header[name.substr(0, slash) + "." + (torch_name == kTorchNames.end() ? key : torch_name->second)] = {
            {"dtype", "F32"}, {"shape", tensor.at("shape")}, {"data_offsets", {begin, values.size() * sizeof(float)}}};
    }
    const std::string text = header.dump();
    const uint64_t size = text.size();
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&size), 8);
    out << text;
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
}

// The model's parameters by "<graph node>/<the module's key>".
std::map<std::string, std::vector<float>> ParametersOf(IExecutableModel& model,
                                                       const std::vector<BuiltModuleProvenance>& provenance) {
    std::map<std::string, std::vector<float>> out;
    for (const auto& p : provenance) {
        if (!p.created()) continue;
        Module* const module = model.LayerModule(*p.module_index);
        if (!module || !module->HasParameters()) continue;
        for (const auto& [key, tensor] : module->GetParameters()) {
            const float* const data = tensor.ReadData<float>();
            out[p.node_name + "/" + key] = std::vector<float>(data, data + tensor.NumElements());
        }
    }
    return out;
}

struct Run {
    TrainingMetrics metrics;
    Difference losses, parameters;  // against the fixture's
    size_t steps = 0, compared = 0;
    std::map<std::string, std::vector<float>> last;  // the parameters after the last step
};

// `stop_at`: the step the run is stopped after, keeping a checkpoint (0: none).
// `taken`: the steps taken before it, by the run it goes on from.
Run TrainRows(const json& c, TrainingConfiguration config, const std::shared_ptr<ArrowDataset>& rows, const fs::path& folder,
              const std::function<void(TrainingExecutor&)>& prepare = {}, size_t stop_at = 0, size_t taken = 0) {
    const double atol = c.at("tolerance").at("atol").get<double>(), rtol = c.at("tolerance").at("rtol").get<double>();
    const auto losses = c.at("losses").get<std::vector<double>>();
    const size_t batches = c.at("rows").at("train").get<size_t>() / static_cast<size_t>(config.batch_size);
    config.checkpoint_dir = folder.string();
    test::PinTrainingDevice();
    TrainingExecutor executor(config, RunBatchers::Table(rows, "label"));
    if (prepare) prepare(executor);
    Run run;
    double sum = 0.0;
    executor.Train(
        config.epochs, config.batch_size,
        [&](int, int, int, float loss, float) {
            // The callback's loss is the epoch's so far, the mean of its steps.
            const size_t in_epoch = (taken + run.steps) % batches;
            if (in_epoch == 0) sum = 0.0;
            if (taken == 0 && run.steps < losses.size()) {
                sum += losses[run.steps];
                Compare({loss}, {static_cast<float>(sum / static_cast<double>(in_epoch + 1))}, atol, rtol,
                        "step " + std::to_string(run.steps + 1) + " loss", run.losses);
            }
            ++run.steps;
            if (run.steps == stop_at) executor.StopWithCheckpoint();
            IExecutableModel* const model = executor.GetExecutableModel();
            if (in_epoch + 1 < batches || !model) return;
            const std::string epoch = std::to_string((taken + run.steps) / batches);
            run.last = ParametersOf(*model, executor.GetModuleProvenance());
            if (!c.at("held").contains(epoch)) return;
            for (const auto& [name, tensor] : c.at("held").at(epoch).items()) {
                const auto have = run.last.find(name);
                Compare(have == run.last.end() ? std::vector<float>{} : have->second,
                        tensor.at("values").get<std::vector<float>>(), atol, rtol, "epoch " + epoch + " " + name, run.parameters);
                ++run.compared;
            }
        });
    run.metrics = executor.GetMetrics();
    return run;
}

std::string Of(const Difference& d) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.3g tolerances at ", d.excess);
    return d.where.empty() ? std::string("equal") : text + d.where;
}

bool Close(double a, double b, double within) { return std::isfinite(a) && std::fabs(a - b) <= within; }

void CheckAgainstTorch(const json& c, const std::shared_ptr<ArrowDataset>& rows, const fs::path& root) {
    std::cout << "20 steps against PyTorch\n";
    const fs::path start = root / "start.safetensors";
    WriteStart(c, start);
    auto config = ConfigOf(c, c.at("grow_epochs").get<int>());
    Check(config.layers.size() == 7 && config.output_size == 4 && config.pair_every_pair && config.embedding_layer == "Voice",
          "the graph compiles to seven layers, its Pair Metrics on the Dense in the middle");
    config.initialize_from_weights_file = start.string();

    const Run run = TrainRows(c, config, rows, root / "torch");
    const TrainingMetrics& m = run.metrics;
    Check(m.terminal_status == "completed" && run.steps == c.at("losses").size() &&
              run.compared == c.at("held").size() * c.at("parameters").size(),
          "the run trains the fixture's " + std::to_string(c.at("losses").size()) + " steps (" + std::to_string(run.steps) +
              " taken, " + std::to_string(run.compared) + " tensors compared; " + m.terminal_status + ": " + m.terminal_reason + ")");
    Check(run.losses.excess <= 1.0, "every step's loss, its margin grown with the epoch: " + Of(run.losses));
    Check(run.parameters.excess <= 1.0, "every parameter after each epoch: " + Of(run.parameters));

    // Validation: the whole margin at every epoch, and every pair of the rows.
    const json& epochs = c.at("after_epoch");
    bool validation_losses = m.val_loss_history.size() == epochs.size(), rates = m.val_measure_history.size() == epochs.size();
    std::string seen;
    for (size_t e = 0; e < epochs.size(); ++e) {
        const json& expected = epochs[e].at("validation");
        const double loss = expected.at("loss").get<double>();
        validation_losses = validation_losses && Close(m.val_loss_history[e], loss, 1e-4 * (1.0 + loss));
        rates = rates && Close(m.val_measure_history[e], expected.at("equal_error_rate").get<double>(), 1e-6);
        if (e < m.val_measure_history.size()) seen += " " + std::to_string(m.val_measure_history[e]);
    }
    Check(validation_losses, "the Validation loss of each epoch, with the whole margin");
    Check(rates, "the equal error rate of each epoch's Validation pairs:" + seen);

    // Epoch 3 has the lowest equal error rate, epoch 4 the lowest loss.
    Check(m.measure && m.measure->judges_run && m.measure->key == kEqualErrorRateKey && m.best_measure_epoch == 3 &&
              m.restored_checkpoint_epoch == 3,
          "the lowest equal error rate is the best epoch, not the lowest loss (epoch " +
              std::to_string(m.restored_checkpoint_epoch) + " kept)");
    const json& test = epochs[2].at("test");
    Check(m.test_measure.value && Close(*m.test_measure.value, test.at("equal_error_rate").get<double>(), 1e-6) &&
              Close(m.test_loss, test.at("loss").get<double>(), 1e-3),
          "Test is scored with the best epoch's model: " + m.test_measure.text + ", loss " + std::to_string(m.test_loss));
    Check(m.test_pair_scores && m.test_pair_scores->same_pairs == 12 && m.test_pair_scores->other_pairs == 54 &&
              m.test_pair_scores->cosine && Close(m.test_pair_scores->threshold, test.at("threshold").get<double>(), 1e-3) &&
              Close(m.test_pair_scores->min_detection_cost, test.at("min_detection_cost").get<double>(), 1e-6),
          "the 66 pairs of the 12 Test rows, their threshold and cost");

    // The comparison can fail.
    auto faster = config;
    faster.learning_rate *= 1.1f;
    const Run other = TrainRows(c, faster, rows, root / "faster");
    Check(other.steps == run.steps && other.parameters.excess > 10.0,
          "a learning rate a tenth higher is told from PyTorch's run: " + Of(other.parameters));
    auto whole = ConfigOf(c, 0);
    whole.initialize_from_weights_file = start.string();
    const Run at_once = TrainRows(c, whole, rows, root / "whole");
    Check(at_once.steps == run.steps && at_once.losses.excess > 10.0,
          "a margin that does not grow is told from it: " + Of(at_once.losses));

    // One epoch without a better rate ends the run: the second is worse than
    // the first, while its loss is lower.
    auto patient = config;
    patient.early_stopping_patience = 1;
    const Run stopped = TrainRows(c, patient, rows, root / "patient");
    Check(stopped.metrics.val_measure_history.size() == 2 && stopped.metrics.restored_checkpoint_epoch == 1,
          "early stopping follows the equal error rate (" + std::to_string(stopped.metrics.val_measure_history.size()) +
              " epochs, " + stopped.metrics.terminal_reason + ")");
}

void CheckResume(const json& c, const std::shared_ptr<ArrowDataset>& rows, const fs::path& root) {
    std::cout << "a resumed run\n";
    const auto config = ConfigOf(c, c.at("grow_epochs").get<int>());
    const auto keep = [](TrainingExecutor& run) { run.EnableResumeCheckpoints({"speaker"}, 100); };
    const Run straight = TrainRows(c, config, rows, root / "straight", keep);
    Check(straight.metrics.terminal_status == "completed" && straight.metrics.val_measure_history.size() == 5,
          "the run that is not stopped (" + straight.metrics.terminal_status + ": " + straight.metrics.terminal_reason + ")");
    // Inside epoch 2, whose margin is half the whole one, and at its end.
    for (const size_t at : {size_t{6}, size_t{8}}) {
        const std::string where = "stopped after step " + std::to_string(at);
        const fs::path folder = root / ("stopped_" + std::to_string(at));
        const Run stopped = TrainRows(c, config, rows, folder, keep, at);
        const std::string& kept = stopped.metrics.last_resume_checkpoint;
        Check(stopped.steps == at && stopped.metrics.terminal_status == "cancelled" && !kept.empty(),
              where + ": it keeps a checkpoint (" + stopped.metrics.terminal_status + ": " + stopped.metrics.terminal_reason + ")");
        if (kept.empty()) continue;
        const Run resumed = TrainRows(c, config, rows, folder, [&](TrainingExecutor& run) {
            keep(run);
            run.SetResumeFrom(kept);
        }, 0, at);
        Check(resumed.metrics.terminal_status == "completed" && resumed.metrics.resume_exact &&
                  resumed.steps == straight.steps - at,
              where + ": resumed, it trains the steps left (" + std::to_string(resumed.steps) + ", " +
                  resumed.metrics.terminal_status + ": " + resumed.metrics.terminal_reason +
                  resumed.metrics.resume_not_exact_reason + ")");
        Check(resumed.metrics.loss_history == straight.metrics.loss_history &&
                  resumed.metrics.val_measure_history == straight.metrics.val_measure_history &&
                  resumed.metrics.val_loss_history == straight.metrics.val_loss_history &&
                  resumed.metrics.best_measure_epoch == straight.metrics.best_measure_epoch &&
                  resumed.metrics.restored_checkpoint_epoch == straight.metrics.restored_checkpoint_epoch,
              where + ": its losses, equal error rates and best epoch are those of the run not stopped");
        Check(!straight.last.empty() && resumed.last == straight.last, where + ": and so is every parameter");
    }
}

// The rows of [n, ...] embeddings as one tensor.
Tensor RowsTensor(const std::vector<std::vector<float>>& rows) {
    std::vector<float> flat;
    for (const auto& row : rows) flat.insert(flat.end(), row.begin(), row.end());
    return Tensor({rows.size(), rows.front().size()}, flat.data());
}

void CheckRecordings(const fs::path& root) {
    std::cout << "recordings, whole people kept apart\n";
    constexpr const char* kVoices = "speaker_training_voices";
    const Entry entry = WriteVoices(root / "voices", 12, 6);
    DataRegistry::Instance().RegisterAudioDataset(kVoices, entry);
    SpeakerGraph s(kVoices);
    const fs::path file = root / "voices.parquet";
    s.AddBeside(T::RetrievalMetrics, "Neighbours", s.voice, {{"k", "3"}});
    s.AddBeside(T::EmbeddingOutput, "File", s.voice, {{"file_path", file.string()}, {"partition", "test"}});
    const auto config = Compile(s.g);
    Check(config.is_valid && config.output_size == 6, "the speaker graph compiles for the 6 people in Train: " + ErrorsOf(config));
    if (!config.is_valid) return;
    const auto trained = Train(entry, config, root / "run", [&s](TrainingExecutor& run) {
        RunIdentity identity;
        identity.run_id = "voices";
        identity.graph_json = s.Saved();
        run.SetRunIdentity(identity);
    });
    const TrainingMetrics& m = trained.metrics;
    Check(trained.error.empty() && m.terminal_status == "completed" && m.loss_history.size() == 4,
          "it trains 4 epochs (" + trained.error + m.terminal_status + ": " + m.terminal_reason + ")");
    if (m.loss_history.size() != 4 || !trained.run || !trained.model) return;
    Check(m.loss_history.back() < 0.7f * m.loss_history.front(),
          "it learns the people in Train (loss " + std::to_string(m.loss_history.front()) + " to " +
              std::to_string(m.loss_history.back()) + ")");

    // Who is in which part.
    const auto labels = trained.run->labels;
    std::set<std::string> known, others;
    if (labels) {
        known.insert(labels->classes.begin(), labels->classes.end());
        others.insert(labels->other_classes.begin(), labels->other_classes.end());
    }
    std::set<std::string> everyone = known;
    everyone.insert(others.begin(), others.end());
    Check(known.size() == 6 && others.size() == 6 && everyone.size() == 12, "6 people in Train and 6 others, no one in both");
    const SampleSplitParts parts = SplitSamples(
        entry.manifest->UsableRows(), entry.manifest->Labels(),
        SampleSplitSettings{config.train_ratio, config.val_ratio, config.test_ratio, false,
                            static_cast<uint32_t>(config.split_seed), config.dataset_roles.policy.shuffle, true},
        entry.manifest->Groups());
    bool apart = parts.train.size() == 36 && parts.val.size() == 18 && parts.test.size() == 18;
    const std::vector<int> classes = entry.manifest->Labels();
    const auto name_of = [&](size_t row) { return entry.manifest->class_names.at(static_cast<size_t>(classes[row])); };
    for (const size_t row : parts.train) apart = apart && known.count(name_of(row)) == 1;
    for (const size_t row : parts.val) apart = apart && others.count(name_of(row)) == 1;
    for (const size_t row : parts.test) apart = apart && others.count(name_of(row)) == 1;
    Check(apart, "36 recordings of the first, 18 and 18 of the others");

    // The equal error rate judges the run: there is no loss on people the
    // model has no output for.
    std::string rates;
    for (const float rate : m.val_measure_history) rates += " " + std::to_string(rate);
    const auto best = std::min_element(m.val_measure_history.begin(), m.val_measure_history.end());
    Check(m.measure && m.measure->key == kEqualErrorRateKey && m.measure->held_out_classes &&
              m.val_measure_history.size() == 4 && m.val_loss_history.empty() &&
              m.best_measure_epoch == static_cast<int>(best - m.val_measure_history.begin()) + 1 &&
              m.restored_checkpoint_epoch == m.best_measure_epoch,
          "each epoch's equal error rate over people not in Train, the first of the lowest kept:" + rates);
    Check(best != m.val_measure_history.end() && *best < 0.45f, "it tells people apart whom it never heard");

    // A trial of a search has the rate and neither a loss nor an accuracy.
    TrialSetup search;
    search.nodes = s.g.nodes;
    search.links = s.g.links;
    search.launched = config;
    search.recipe = AudioTrainingRecipe(entry);
    const TrialOutcome trial = RunTrial(search, {}, {});
    Check(trial.ok && trial.epochs == 4 && trial.score.has_validation && trial.score.measure &&
              trial.score.measure->key == kEqualErrorRateKey && trial.score.val_measure &&
              *trial.score.val_measure >= 0.0f && *trial.score.val_measure <= 1.0f &&
              std::isnan(trial.score.val_loss) && !IsAccuracy(trial.score.val_accuracy) &&
              std::isfinite(trial.score.train_loss),
          "a trial of it is scored by the rate: " +
              std::to_string(trial.score.val_measure.value_or(-1.0f)) + " " + trial.error);
    Check(m.test_measure.value && std::isnan(m.test_loss) && m.test_pair_scores && m.test_pair_scores->rows == 18 &&
              m.test_pair_scores->classes == 3 && m.test_pair_scores->same_pairs == 45 &&
              m.test_pair_scores->other_pairs == 108 && m.test_pair_scores->people &&
              m.test_pair_scores->equal_error_rate == *m.test_measure.value,
          "Test: 153 pairs of 18 recordings of 3 people, and no loss (" + m.test_measure.text + ")");
    Check(m.test_retrieval_metrics && m.test_retrieval_metrics->query_count == 18 && m.test_retrieval_metrics->k == 3,
          "Retrieval Metrics reads the same layer");
    Check(m.embedding_output_file == file.string() && m.embedding_output_rows == 18 && fs::exists(file),
          "Embedding Output writes the 18 Test recordings' numbers");

    // Run Test: the same part, the same model.
    TestExecutor tester(config, AudioTrainingRecipe(entry).make_test);
    tester.SetModel(trained.model);
    tester.SetTrainedRun(*trained.run);
    tester.Test(config.batch_size);
    const TestingMetrics tested = tester.GetMetrics();
    Check(tested.is_complete && tested.pair_scores && m.test_pair_scores &&
              tested.pair_scores->same_pairs == 45 && tested.pair_scores->other_pairs == 108 &&
              Close(tested.pair_scores->equal_error_rate, m.test_pair_scores->equal_error_rate, 1e-6) &&
              Close(tested.pair_scores->threshold, m.test_pair_scores->threshold, 1e-4),
          "Run Test gives the run's own equal error rate and threshold (" + tested.test_measure.text + ")");

    // The kept checkpoint, with its test's threshold, gives a recording's voice.
    std::string error;
    const auto kept = OpenChosenCheckpoint(m.checkpoint_used, error);
    const auto scores = kept ? kept->TestPairScores(error) : std::nullopt;
    Check(scores && m.test_pair_scores && scores->threshold == m.test_pair_scores->threshold &&
              scores->same == m.test_pair_scores->same && scores->other == m.test_pair_scores->other,
          "the best checkpoint keeps the test's scores (" + error + ")");
    const auto voices = VoiceModel::Load(m.checkpoint_used);
    Check(voices->About().embedding_layer == "Voice" && voices->About().sample_rate == test::speaker_graph::kRate &&
              Close(voices->About().clip_seconds, 0.25, 1e-3) && voices->About().scores.has_value(),
          "the checkpoint opens as a voice model, with its threshold");
    std::vector<fs::path> recordings;
    std::vector<int32_t> people;
    for (const size_t row : parts.test) {
        recordings.push_back(entry.folder_path / entry.manifest->rows[row].path);
        people.push_back(classes[row]);
    }
    const auto heard = voices->Embed(recordings);
    Check(heard.size() == 18 && heard.front().size() == 8, "it gives 8 numbers for each of the 18 Test recordings");
    if (heard.size() == 18 && m.test_measure.value) {
        const auto pairs = ComputePairVerification(RowsTensor(heard), Tensor({people.size()}, people.data(), DataType::Int32),
                                                   PairVerificationScore::Cosine);
        // Batches of another size: the cosines may differ in the last digits,
        // which can move a pair or two past another.
        Check(Close(pairs.equal_error_rate, *m.test_measure.value, 0.03) && m.test_pair_scores &&
                  Close(pairs.threshold, m.test_pair_scores->threshold, 0.01),
              "heard one by one, the Test recordings give the run's equal error rate (" +
                  std::to_string(pairs.equal_error_rate) + " and " + std::to_string(*m.test_measure.value) + ")");
    }

    // The window: three recordings of each Test person as Voice 1, each of the
    // other three people's as Voice 2.
    std::map<int32_t, std::vector<fs::path>> of_person;
    for (size_t i = 0; i < recordings.size(); ++i) of_person[people[i]].push_back(recordings[i]);
    CompareSession window;
    window.Load(m.checkpoint_used);
    Check(test::JobOver(window) && window.Now().facts, "Compare Voices loads the checkpoint " + window.Now().load_error);
    if (window.Now().facts && of_person.size() == 3) {
        const auto facts = window.Now().facts;
        const auto threshold = compare::TestThreshold(*facts);
        Check(facts->cosine && facts->numbers == 8 && facts->tested_on_others && threshold && m.test_pair_scores &&
                  *threshold == m.test_pair_scores->threshold,
              "it compares by the cosine, with the Test's threshold");
        double same = 0.0, other = 0.0;
        int same_right = 0, other_right = 0, answers = 0;
        for (const auto& [person, known_files] : of_person) {
            for (const auto& [asked, files] : of_person) {
                const TwoVoices asked_of{{known_files.begin(), known_files.begin() + 3}, {files.begin() + 3, files.end()}};
                const std::string refused = window.Compare(asked_of);
                const auto now = test::JobOver(window) ? window.Now() : CompareSession::Status();
                if (!refused.empty() || !now.result || !now.run_error.empty()) {
                    Check(false, "two Test voices are compared: " + refused + now.run_error);
                    continue;
                }
                ++answers;
                const auto answer = compare::AnswerOf(now.result.get(), asked_of, *facts, threshold);
                if (person == asked) {
                    same += now.result->score / 3.0;
                    if (answer.kind == compare::Answer::Kind::Same) ++same_right;
                } else {
                    other += now.result->score / 6.0;
                    if (answer.kind == compare::Answer::Kind::Different) ++other_right;
                }
            }
        }
        Check(answers == 9 && same > other && same_right >= 2 && other_right >= 4,
              "people it never heard are told apart: " + std::to_string(same_right) + " of 3 voices found again (cosine " +
                  std::to_string(same) + " on average), " + std::to_string(other_right) + " of 6 told apart (" +
                  std::to_string(other) + ")");
    }
    DataRegistry::Instance().UnregisterAudioDataset(kVoices);
}

constexpr const char* kExampleVoices = "speaker_example_voices";

fs::path ExampleFile() {
    return fs::path(CYXWIZ_SOURCE_ROOT) / "examples" / "cyxgraph" / "speaker_verification" / "speaker_verification.cyxgraph";
}

std::string ExampleText() {
    std::ifstream in(ExampleFile());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// The committed example's graph on `voices`, read as its Data Input asks and
// registered; false when it does not load.
bool OpenExample(Graph& g, Entry& voices) {
    std::string error;
    const bool loaded = test::LoadExampleGraph(ExampleFile(), g.nodes, g.links, error);
    Check(loaded, "it loads " + error);
    if (!loaded) return false;
    for (auto& node : g.nodes) {
        if (node.type != T::DataInput) continue;
        voices.target_sr = std::stoi(node.parameters.at("sample_rate"));
        voices.max_duration = std::stof(node.parameters.at("max_duration"));
        Check(ReadAudioClipMode(node.parameters.at("audio_clip_mode"), voices.clip_mode), "its clip mode is one the Engine reads");
        node.parameters["dataset_name"] = kExampleVoices;
        node.parameters["data_loaded"] = "true";
        node.parameters["configured"] = "true";
    }
    LoadAudioManifest(voices);
    DataRegistry::Instance().RegisterAudioDataset(kExampleVoices, voices);
    return true;
}

void CheckExample(const fs::path& root) {
    std::cout << "the committed example, on made voices\n";
    Graph g;
    Entry entry = WriteVoices(root / "example", 14, 4);
    if (!OpenExample(g, entry)) return;
    auto config = Compile(g);
    Check(config.is_valid && config.pair_metrics && config.pair_every_pair && config.pair_cosine &&
              config.embedding_size == 128 && config.dataset_roles.policy.whole_classes && config.output_size >= 8 &&
              config.output_size < 14,
          "it compiles: 128 numbers a voice, " + std::to_string(config.output_size) + " of 14 people in Train " +
              ErrorsOf(config));
    if (config.is_valid) {
        config.epochs = 1;
        const auto trained = Train(entry, config, root / "example_run", [](TrainingExecutor& run) {
            RunIdentity identity;
            identity.run_id = "example";
            identity.graph_json = ExampleText();
            run.SetRunIdentity(identity);
        });
        const TrainingMetrics& m = trained.metrics;
        Check(trained.error.empty() && m.terminal_status == "completed" && m.loss_history.size() == 1 &&
                  std::isfinite(m.loss_history.front()) && m.measure && m.measure->key == kEqualErrorRateKey &&
                  m.val_measure_history.size() == 1 && m.test_pair_scores,
              "an epoch trains, judged by the equal error rate (" + trained.error + m.terminal_status + ": " +
                  m.terminal_reason + ", " + m.test_measure.text + ")");
        CompareSession window;
        window.Load(m.checkpoint_used);
        Check(test::JobOver(window) && window.Now().facts, "its checkpoint opens in Compare Voices " + window.Now().load_error);
        if (const auto facts = window.Now().facts) {
            Check(facts->numbers == 128 && facts->sample_rate == 16000 && Close(facts->clip_seconds, 3.0, 1e-3) &&
                      facts->tested_on_others && facts->scores,
                  "128 numbers a voice, three seconds at 16000 Hz, and the threshold of its Test");
            const fs::path folder = root / "example";
            const std::string refused = window.Compare(
                {{folder / PersonName(0) / "r0.wav"}, {folder / PersonName(1) / "r0.wav", folder / PersonName(1) / "r1.wav"}});
            Check(refused.empty() && test::JobOver(window) && window.Now().result,
                  "and compares two voices " + refused + window.Now().run_error);
        }
    }
    DataRegistry::Instance().UnregisterAudioDataset(kExampleVoices);
}

// --example: the figures of the example's README, one line a run.
void MeasureExample(const fs::path& voices, int split_seed, const std::vector<int>& seeds, const fs::path& root) {
    Graph g;
    Entry entry;
    entry.folder_path = voices;
    if (!OpenExample(g, entry)) return;
    for (auto& node : g.nodes)
        if (split_seed >= 0 && node.type == T::DataSplit) node.parameters["seed"] = std::to_string(split_seed);
    const auto config = Compile(g);
    Check(config.is_valid, "it compiles " + ErrorsOf(config));
    if (!config.is_valid) return;
    const std::vector<int> classes = entry.manifest->Labels();
    const SampleSplitParts parts = SplitSamples(
        entry.manifest->UsableRows(), classes,
        SampleSplitSettings{config.train_ratio, config.val_ratio, config.test_ratio, false,
                            static_cast<uint32_t>(config.split_seed), config.dataset_roles.policy.shuffle, true},
        entry.manifest->Groups());
    const auto print = [&](const char* part, const std::vector<size_t>& rows, bool names) {
        std::map<std::string, size_t> people;
        for (const size_t row : rows) ++people[entry.manifest->class_names.at(static_cast<size_t>(classes[row]))];
        std::cout << "  " << part << ": " << people.size() << " people, " << rows.size() << " clips";
        if (names)
            for (const auto& [name, clips] : people) std::cout << (name == people.begin()->first ? ": " : ", ") << name;
        std::cout << "\n";
    };
    print("Train", parts.train, false);
    print("Validation", parts.val, false);
    print("Test", parts.test, true);
    for (const int seed : seeds) {
        auto run = config;
        run.model_seed = run.dataloader_seed = seed;
        run.checkpoint_dir = (root / ("seed" + std::to_string(seed))).string();
        test::PinTrainingDevice();
        std::string error;
        auto executor = AudioTrainingRecipe(entry).make(run, run.batch_size, error);
        Check(executor != nullptr, "seed " + std::to_string(seed) + " starts " + error);
        if (!executor) return;
        RunIdentity identity;
        identity.run_id = "example";
        identity.graph_json = ExampleText();
        executor->SetRunIdentity(identity);
        const auto start = std::chrono::steady_clock::now();
        executor->Train(run.epochs, run.batch_size);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const TrainingMetrics m = executor->GetMetrics();
        const bool whole = m.terminal_status == "completed" || m.terminal_status == "early_stopped";
        Check(whole && m.test_pair_scores && m.best_val_measure,
              "seed " + std::to_string(seed) + " trains (" + m.terminal_status + ": " + m.terminal_reason + ")");
        if (!whole || !m.test_pair_scores || !m.best_val_measure) continue;
        const auto model = executor->ReleaseModel();
        const auto trained = model->GetTrainableParameters();
        size_t numbers = 0;
        for (const auto& [name, values] : trained) numbers += values.NumElements();
        const size_t epochs = m.val_measure_history.size();
        std::printf("    seed %d: %zu numbers trained, %zu epochs in %.0f s (%.1f s each), best %d with %.2f %% in "
                    "Validation; Test: equal error rate %.2f %%, threshold %.3f, detection cost %.3f, %llu pairs\n",
                    seed, numbers, epochs, seconds, seconds / static_cast<double>(std::max<size_t>(epochs, 1)),
                    m.best_measure_epoch, 100.0 * *m.best_val_measure, 100.0 * m.test_pair_scores->equal_error_rate,
                    m.test_pair_scores->threshold, m.test_pair_scores->min_detection_cost,
                    static_cast<unsigned long long>(m.test_pair_scores->Pairs()));
        std::fflush(stdout);
    }
    DataRegistry::Instance().UnregisterAudioDataset(kExampleVoices);
}

}  // namespace

int main(int argc, char** argv) {
    if (!test::BeginTrainingOracleTest("test_speaker_graph_training")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_speaker_training_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    (void)loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const std::vector<std::string> arguments(argv + 1, argv + argc);
        if (arguments.size() > 1 && arguments[0] == "--example") {
            const bool other_split = arguments.size() > 3 && arguments[2] == "--split";
            std::vector<int> seeds;
            for (size_t i = other_split ? 4 : 2; i < arguments.size(); ++i) seeds.push_back(std::stoi(arguments[i]));
            MeasureExample(PathFromText(arguments[1]), other_split ? std::stoi(arguments[3]) : -1, seeds, root);
        } else {
            const json c = Fixture();
            const auto rows = RowsOf(c);
            CheckAgainstTorch(c, rows, root);
            CheckResume(c, rows, root);
            CheckRecordings(root);
            CheckExample(root);
        }
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    AsyncTaskManager::Instance().Shutdown();
    const std::string device_problem = test::TrainingDeviceProblem();
    if (!device_problem.empty()) {
        ++failures;
        std::cout << "  FAIL " << device_problem << "\n";
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    if (failures) {
        std::cout << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "speaker graph training: all checks passed\n";
    return 0;
}
