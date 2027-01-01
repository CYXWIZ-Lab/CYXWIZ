// Training loop benchmark (TOFIX178 0.6).
//
// cyxwiz-bench-training-data times the batcher and the model alone; this
// times an epoch of the Engine's own TrainingExecutor (validation, metrics,
// checkpoints, trace) on TF-IDF-shaped sparse rows, so the two together show
// what the loop adds around the steps. The model is the sentiment example's:
// features-128-ReLU-Dropout-64-ReLU-Dropout-classes, AdamW, cross entropy.
//
//   cyxwiz-bench-training-loop [--rows N] [--features F] [--nnz K] [--classes C]
//                              [--batch B] [--epochs E] [--checkpoint 0|1]
//                              [--warmup epochs] [--accum batches]
//                              [--reduction mean|sum] [--optimizer adam|adamw]
//                              [--dropout probability]
//
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu picks the device. Prints one
// JSON line per epoch.

#include "core/debug_run_paths.h"
#include "core/normalization_regularization_configuration_policy.h"
#include "core/sparse_feature_dataset.h"
#include "core/training_batcher_setup.h"
#include "core/training_executor.h"
#include "core/training_parameter_contract.h"
#include "core/training_trace_collector.h"
#include "core/training_scratch_directory.h"
#include "oracle/training_oracle_test.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

struct Options {
    int rows = 52681;
    int features = 8000;
    int nnz = 40;
    int classes = 7;
    int batch = 128;
    int epochs = 2;
    int accumulation = 1;
    int warmup = 0;
    bool checkpoint = true;
    bool sum = false;
    bool adam = false;
    std::string dropout = "0.3";
};

int Integer(const std::string& key, const std::string& value, int minimum = 1) {
    int number = 0;
    const auto* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, number);
    if (parsed.ec != std::errc{} || parsed.ptr != end || number < minimum)
        throw std::invalid_argument(key + " expects an integer >= " + std::to_string(minimum));
    return number;
}

Options Parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + key);
        const std::string value = argv[i + 1];
        if (key == "--rows") o.rows = Integer(key, value);
        else if (key == "--features") o.features = Integer(key, value);
        else if (key == "--nnz") o.nnz = Integer(key, value);
        else if (key == "--classes") o.classes = Integer(key, value, 2);
        else if (key == "--batch") o.batch = Integer(key, value);
        else if (key == "--epochs") o.epochs = Integer(key, value);
        else if (key == "--accum") o.accumulation = Integer(key, value);
        else if (key == "--warmup") o.warmup = Integer(key, value, 0);
        else if (key == "--dropout" && !value.empty()) o.dropout = value;
        else if (key == "--checkpoint" && (value == "0" || value == "1")) o.checkpoint = value == "1";
        else if (key == "--reduction" && (value == "mean" || value == "sum")) o.sum = value == "sum";
        else if (key == "--optimizer" && (value == "adam" || value == "adamw")) o.adam = value == "adam";
        else throw std::invalid_argument("unsupported option or value: " + key + " " + value);
    }
    if (o.warmup >= o.epochs) throw std::invalid_argument("--warmup must leave a measured epoch");
    if (o.accumulation > cyxwiz::training_contract::kGradientAccumulationStepsMaximum)
        throw std::invalid_argument("--accum exceeds the engine's gradient accumulation limit");
    constexpr int cap = (std::numeric_limits<int32_t>::max)();
    // CSR indices and the final row offset must fit the signed ArrayFire index type.
    if (o.rows == cap || o.rows > cap / std::min(o.nnz, o.features))
        throw std::invalid_argument("sparse row offsets could exceed the Int32 limit");
    return o;
}

std::shared_ptr<cyxwiz::SparseFeatureDataset> MakeDataset(int64_t rows, int features, int nnz, int classes) {
    cyxwiz::SparseFeatureDataset::Contents contents;
    contents.name = "bench_training_loop";
    contents.num_rows = rows;
    contents.num_features = features;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> column(0, features - 1);
    std::uniform_real_distribution<float> value(0.01f, 0.5f);
    arrow::Int32Builder labels;
    contents.row_offsets.push_back(0);
    std::vector<int32_t> cols;
    for (int64_t r = 0; r < rows; ++r) {
        cols.clear();
        for (int i = 0; i < nnz; ++i) cols.push_back(column(rng));
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        for (const int32_t c : cols) {
            contents.column_indices.push_back(c);
            contents.values.push_back(value(rng));
        }
        contents.row_offsets.push_back(static_cast<int32_t>(contents.column_indices.size()));
        const auto status = labels.Append(static_cast<int32_t>(r % classes));
        if (!status.ok()) throw std::runtime_error(status.ToString());
    }
    std::shared_ptr<arrow::Array> label_array;
    const auto status = labels.Finish(&label_array);
    if (!status.ok()) throw std::runtime_error(status.ToString());
    contents.labels = std::make_shared<arrow::ChunkedArray>(label_array);
    contents.label_name = "label";
    auto created = cyxwiz::SparseFeatureDataset::Create(std::move(contents));
    if (!created.ok()) throw std::runtime_error(created.status().ToString());
    return created.ValueOrDie();
}

cyxwiz::CompiledLayer Layer(gui::NodeType type, int units = 0) {
    cyxwiz::CompiledLayer layer;
    layer.type = type;
    layer.units = units;
    return layer;
}

cyxwiz::CompiledLayer Dropout(const std::string& rate) {
    auto layer = Layer(gui::NodeType::Dropout);
    layer.parameters["rate"] = rate;
    cyxwiz::NormalizationRegularizationConfiguration settings;
    if (const auto error = cyxwiz::ResolveNormalizationRegularizationConfiguration(
            layer.type, layer.parameters, settings))
        throw std::invalid_argument(*error);
    layer.dropout_rate = settings.dropout_rate;
    return layer;
}

}  // namespace

int main(int argc, char** argv) try {
    const Options options = Parse(argc, argv);
    const auto& [rows, features, nnz, classes, batch, epochs, accumulation,
                 warmup, checkpoint, sum, adam, dropout] = options;
    const auto dropout_layer = Dropout(dropout);
    const cyxwiz::TrainingScratchDirectory scratch;
    if (scratch.path().empty()) throw std::runtime_error("cannot create private benchmark directory");
    const auto& work_dir = scratch.path();
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work_dir / "debug_runs");
    std::optional<cyxwiz::test::RequestedTestDevice> selection;
    if (!cyxwiz::test::ReadRequestedTestDevice(selection)) return 1;
    const auto requested = selection.value_or(cyxwiz::test::RequestedTestDevice{cyxwiz::DeviceType::CPU, 0, "cpu"});
    if (!cyxwiz::test::ActivateTestDevice(requested)) return 1;
    cyxwiz::test::PinTrainingDevice();

    cyxwiz::TrainingConfiguration config;
    config.dataset_name = "bench_training_loop";
    config.input_size = static_cast<size_t>(features);
    config.input_shape = {static_cast<size_t>(features)};
    config.output_size = static_cast<size_t>(classes);
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.loss_params["reduction"] = sum ? "sum" : "mean";
    config.optimizer_type = adam ? gui::NodeType::Adam : gui::NodeType::AdamW;
    config.grad_accum_steps = accumulation;
    config.model_seed = 84;
    config.dataloader_seed = 84;
    config.learning_rate = 0.001f;
    config.batch_size = batch;
    config.epochs = epochs;
    config.shuffle = true;
    config.has_data_split = true;
    config.train_ratio = 0.8f;
    config.val_ratio = 0.1f;
    config.test_ratio = 0.1f;
    config.save_best_checkpoint = checkpoint;
    config.early_stopping_patience = 0;
    config.log_interval = 10;
    config.checkpoint_dir = (work_dir / "checkpoints").string();
    config.layers = {Layer(gui::NodeType::Dense, 128), Layer(gui::NodeType::ReLU),
                     dropout_layer, Layer(gui::NodeType::Dense, 64),
                     Layer(gui::NodeType::ReLU), dropout_layer,
                     Layer(gui::NodeType::Dense, classes)};

    auto batchers = cyxwiz::BuildSparseTrainingBatchers(config, MakeDataset(rows, features, nnz, classes), batch);
    auto resolved = cyxwiz::TakeRoleBatchers(std::move(batchers));
    if (!resolved.train) {
        std::cerr << "the sparse batchers could not be built\n";
        return 1;
    }
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Roles(std::move(resolved)));
    int previous_steps = 0;
    int completed = 0;
    int train_batches = 0;
    int64_t previous_samples = 0;
    executor.Train(
        epochs, batch, [&](int, int, int, float, float) { ++train_batches; },
        [&](int epoch, float loss, float, float, float val_acc, float epoch_time) {
            // One-time compilation can dominate even a long run. Start a
            // fresh set of stage totals after the final warmup epoch. Host
            // reads and transfers still account for the complete run.
            if (epoch == warmup) cyxwiz::TrainingTraceCollector::Instance().ResetTimings();
            const auto live = executor.GetLiveMetrics();
            const int steps = live.optimizer_step_count - previous_steps;
            const int64_t samples = live.samples_trained - previous_samples;
            if (train_batches <= 0 || samples <= 0 || steps != 1 + (train_batches - 1) / accumulation ||
                !std::isfinite(loss) || !std::isfinite(live.samples_per_second))
                throw std::runtime_error("incomplete epoch or invalid training measurement");
            std::cout << nlohmann::json{{"epoch", epoch}, {"seconds", epoch_time}, {"train_batches", train_batches},
                                        {"val_acc", val_acc}, {"rows", rows}, {"features", features},
                                        {"nnz", nnz}, {"checkpoint", checkpoint}, {"warmup", epoch <= warmup},
                                        {"train_samples", samples}, {"train_samples_per_second", live.samples_per_second},
                                        {"train_loss", loss}, {"optimizer_steps", steps}, {"accum", accumulation},
                                        {"optimizer", adam ? "adam" : "adamw"}, {"reduction", sum ? "sum" : "mean"},
                                        {"dropout", dropout_layer.dropout_rate},
                                        {"backend", requested.name}, {"device", requested.id}}
                             .dump()
                      << std::endl;
            previous_samples = live.samples_trained;
            previous_steps = live.optimizer_step_count;
            train_batches = 0;
            ++completed;
        },
        nullptr);
    const auto live = executor.GetLiveMetrics();
    if (live.terminal_status != "completed" || completed != epochs)
        throw std::runtime_error("benchmark did not complete: " + live.terminal_reason + " " + live.status_message);
    const std::string problem = cyxwiz::test::TrainingDeviceProblem();
    if (!problem.empty()) throw std::runtime_error(problem);
    // Where the time went, and the host syncs (with
    // CYXWIZ_PROFILE_STAGE_SYNC=1 the stages are device time).
    const auto trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    for (const auto& timing : trace.stage_timings)
        std::cout << nlohmann::json{{"stage", timing.stage}, {"count", timing.count}, {"total_ms", timing.total_ms},
                                    {"max_ms", timing.max_ms}, {"warmup_epochs_excluded", warmup}}
                         .dump()
                  << std::endl;
    for (const auto& group : trace.arrayfire_host_sync_groups)
        std::cout << nlohmann::json{{"host_sync", group.category}, {"reason", group.reason},
                                    {"operation", group.operation}, {"events", group.event_count},
                                    {"bytes", group.bytes}}
                         .dump()
                  << std::endl;
    std::cout << nlohmann::json{{"host_syncs", trace.arrayfire_host_sync_count},
                                {"host_sync_bytes", trace.arrayfire_host_sync_bytes},
                                {"transfers", trace.transfer_event_count},
                                {"transfer_bytes", trace.transfer_known_bytes}}
                     .dump()
              << std::endl;
    return 0;
} catch (const std::exception& error) {
    std::cerr << "training benchmark: " << error.what() << '\n';
    return 1;
}
