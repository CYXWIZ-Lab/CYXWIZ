// Normalize from the training rows (TOFIX253 Part B) kept with the
// checkpoint: a resume, a warm start and a checkpoint loaded for testing take
// the checkpoint's measured values and never measure the rows again. The
// checkpoint's values are moved (mean + 1000) before each reader opens it: a
// reader that measured its own would not show the move.
//
// Per: Each column (TOFIX270 gap 20) against PyTorch (fixtures/
// normalize_columns_pytorch.json, written by reference/
// generate_normalize_columns_fixtures.py): a table in different units with a
// constant column; each column's mean and std from the Train rows (relative
// 1e-6), every Train, Validation and Test row scaled by them in the table
// batchers and in the trained model's own scaling on the device (absolute
// 1e-5 plus relative 1e-5), One value's pooled pair and its note on the
// columns' spreads; then a run that trains with Each column keeps the values
// with its checkpoints, and a resume, a warm start and a checkpoint loaded
// for testing take them.

#include "support/moons_mlp_fixture.h"

#include "../src/core/fitted_step.h"
#include "../src/core/model_input_normalization.h"
#include "../src/core/normalize_divisor.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/table_feature_order.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_manager.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

bool Near(double a, double b) { return std::fabs(a - b) <= 1e-3 * std::max(1.0, std::fabs(b)); }

json ReadJson(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    return json::parse(in);
}

// A copy of the checkpoint with its preparation.json edited, the manifest's
// digest of it updated (a reader checks every payload against it).
template <typename Edit>
fs::path WithPreparation(const fs::path& checkpoint, const fs::path& to, Edit edit) {
    fs::remove_all(to);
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

const cyxwiz::FittedStep* NormalizeStep(const std::vector<cyxwiz::FittedStep>& steps, size_t* count = nullptr) {
    size_t found = 0;
    const cyxwiz::FittedStep* step = nullptr;
    for (const auto& s : steps)
        if (s.kind == cyxwiz::kNormalizeTrainingStatistics) {
            ++found;
            step = &s;
        }
    if (count) *count = found;
    return step;
}

// The Normalize mean the batchers scaled by, as the checkpoint records it:
// written from the Train batcher's role transform, so it moves only when the
// restored values reached the batchers. NaN when the checkpoint has none.
double TransformMean(const fs::path& checkpoint) {
    std::string error;
    const auto view = cyxwiz::OpenCheckpoint(checkpoint, error);
    if (!view || !view->Preparation().role_transform || !view->Preparation().role_transform->normalize)
        return std::nan("");
    return view->Preparation().role_transform->norm_mean;
}

struct Run {
    cyxwiz::TrainingMetrics metrics;
    cyxwiz::TrainingConfiguration config;
};

Run Train(cyxwiz::TrainingConfiguration config, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset, int epochs,
          const std::function<void(cyxwiz::TrainingExecutor&)>& prepare = {}) {
    config.epochs = epochs;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    if (prepare) prepare(executor);
    executor.Train(epochs, config.batch_size, nullptr, nullptr, nullptr);
    return {executor.GetMetrics(), executor.GetConfig()};
}

cyxwiz::RunIdentity Identity() {
    cyxwiz::RunIdentity identity;
    identity.run_id = "normalize-from-checkpoint";
    identity.graph_json = "{}";
    identity.dataset_manifest_json = "{}";
    return identity;
}

// ---- Per: Each column against PyTorch ----

bool Close(double engine, double reference, double absolute, double relative) {
    return std::fabs(engine - reference) <= absolute + relative * std::fabs(reference);
}

json LoadColumnsFixture() {
    const fs::path path = fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures" /
                          "normalize_columns_pytorch.json";
    std::ifstream in(path);
    if (!in) throw std::runtime_error("the Each column fixture does not open: " + path.string());
    return json::parse(in);
}

// The fixture's table: its features (float64), the label and the split it
// gives (__partition__), so the Train rows are the fixture's.
std::shared_ptr<cyxwiz::ArrowDataset> ColumnsDataset(const json& fixture) {
    const auto& table = fixture.at("table");
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const auto& name : table.at("feature_order")) {
        arrow::DoubleBuilder builder;
        for (const auto& v : table.at("features").at(name.get<std::string>())) (void)builder.Append(v.get<double>());
        std::shared_ptr<arrow::Array> array;
        (void)builder.Finish(&array);
        fields.push_back(arrow::field(name.get<std::string>(), arrow::float64()));
        arrays.push_back(array);
    }
    arrow::Int64Builder label;
    for (const auto& v : table.at("label")) (void)label.Append(v.get<int64_t>());
    arrow::Int8Builder partition;
    for (const auto& v : table.at("partition")) (void)partition.Append(static_cast<int8_t>(v.get<int>()));
    std::shared_ptr<arrow::Array> l, p;
    (void)label.Finish(&l);
    (void)partition.Finish(&p);
    fields.push_back(arrow::field("label", arrow::int64()));
    arrays.push_back(l);
    fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8()));
    arrays.push_back(p);
    return std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(arrow::schema(fields), arrays),
                                                  "normalize_columns");
}

cyxwiz::TrainingConfiguration ColumnsConfig(const std::string& dataset_name, size_t features) {
    auto config = cyxwiz::test::MoonsMlpConfig(dataset_name);
    config.input_size = features;
    config.input_shape = {features};
    config.shuffle = false;
    config.batch_size = 8;
    config.preprocessing.norm_per_column = true;
    return config;
}

// The largest difference from the reference (relative to it when
// `relative_worst`), and whether every value is within the tolerance.
double WorstAgainst(const std::vector<float>& engine, const json& reference, double absolute, double relative,
                    bool& within, bool relative_worst = false) {
    double worst = 0.0;
    within = engine.size() == reference.size();
    for (size_t i = 0; within && i < engine.size(); ++i) {
        const double r = reference[i].get<double>();
        const double difference = std::fabs(engine[i] - r);
        worst = std::max(worst, relative_worst ? difference / std::max(1e-300, std::fabs(r)) : difference);
        within = within && Close(engine[i], r, absolute, relative);
    }
    return worst;
}

// Each column measured on the Train rows of `set` (the fixture's table, `where`
// it is read from) and every Train, Validation and Test row it scales,
// against PyTorch; the measured values.
cyxwiz::GraphPreprocessingConfig CheckBatchersAgainstPyTorch(const json& fixture, cyxwiz::TrainingBatcherSet& set,
                                                             cyxwiz::GraphPreprocessingConfig pre,
                                                             const std::string& where) {
    const auto& each = fixture.at("cases").at("each_column");
    const double stat_tolerance = each.at("tolerance").at("statistics_relative").get<double>();
    const double scaled_absolute = each.at("tolerance").at("scaled_absolute").get<double>();
    const double scaled_relative = each.at("tolerance").at("scaled_relative").get<double>();
    const auto& order = fixture.at("table").at("feature_order");
    const size_t features = order.size();
    std::string error;
    Check(cyxwiz::MeasureNormalizationOnTrain(*set.train, pre, error) &&
              pre.norm_measured_samples == each.at("train_rows").get<size_t>(),
          "Each column measured on the fixture's Train rows " + where + ": " + error);
    bool means_within = false, scales_within = false;
    const double worst_mean =
        WorstAgainst(pre.norm_channel_mean, each.at("mean"), 0.0, stat_tolerance, means_within, true);
    const double worst_scale =
        WorstAgainst(pre.norm_channel_std, each.at("scale"), 0.0, stat_tolerance, scales_within, true);
    std::printf("  each column %s vs torch: worst relative difference, mean %.3g, std %.3g (tolerance %g)\n",
                where.c_str(), worst_mean, worst_scale, stat_tolerance);
    Check(means_within && scales_within, "each column's mean and std " + where + " match PyTorch's");
    for (size_t c = 0; c < features; ++c)
        if (each.at("constant")[c].get<bool>())
            Check(pre.norm_channel_std[c] == 1.0f, "the constant column keeps std 1, as scikit-learn");
    std::vector<std::string> names;
    for (const auto& name : order) names.push_back(name.get<std::string>());
    Check(pre.norm_channel_names == names, "the columns keep their names");

    // Every row through the batcher of its part, scaled by the Train values.
    for (cyxwiz::IBatcher* batcher : {set.train, set.val, set.test}) cyxwiz::ApplyNormalization(pre, *batcher);
    const auto& partition = fixture.at("table").at("partition");
    const auto& scaled = each.at("scaled");
    double worst_row = 0.0;
    bool rows_within = true;
    for (size_t row = 0; row < scaled.size(); ++row) {
        const int part = partition[row].get<int>();
        cyxwiz::IBatcher* batcher = part == 0 ? set.train : part == 1 ? set.val : set.test;
        const auto batch = batcher->GetSourceSamples({row});
        if (!batch || batch->data.NumElements() != features) {
            rows_within = false;
            break;
        }
        const float* values = batch->data.ReadData<float>();
        std::vector<float> got(values, values + features);
        bool within = false;
        worst_row = std::max(worst_row, WorstAgainst(got, scaled[row], scaled_absolute, scaled_relative, within));
        rows_within = rows_within && within;
    }
    std::printf("  every row in the batchers %s vs torch: worst difference %.3g (absolute %g + relative %g)\n",
                where.c_str(), worst_row, scaled_absolute, scaled_relative);
    Check(rows_within, "every Train, Validation and Test row " + where + " is scaled as PyTorch scales it");
    return pre;
}

// The values in the batchers and on the device against PyTorch.
void CheckColumnsAgainstPyTorch(const json& fixture, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset) {
    const auto& each = fixture.at("cases").at("each_column");
    const auto& one = fixture.at("cases").at("one_value");
    const double scaled_absolute = each.at("tolerance").at("scaled_absolute").get<double>();
    const double scaled_relative = each.at("tolerance").at("scaled_relative").get<double>();
    const auto& order = fixture.at("table").at("feature_order");
    const size_t features = order.size();
    const auto& scaled = each.at("scaled");
    const auto config = ColumnsConfig(dataset->GetName(), features);
    auto set = cyxwiz::BuildArrowTrainingBatchers(config, dataset, "label", 8);
    const cyxwiz::GraphPreprocessingConfig pre =
        CheckBatchersAgainstPyTorch(fixture, set, config.preprocessing, "in memory");
    std::string error;

    // The trained model's own scaling of raw rows, on the device.
    std::vector<float> raw;
    for (size_t row = 0; row < scaled.size(); ++row)
        for (const auto& name : order)
            raw.push_back(fixture.at("table").at("features").at(name.get<std::string>())[row].get<float>());
    const cyxwiz::Tensor scaled_rows =
        cyxwiz::NormalizeModelInput(cyxwiz::Tensor({scaled.size(), features}, raw.data()), pre, {features});
    const float* device = scaled_rows.ReadData<float>();
    double worst_device = 0.0;
    bool device_within = true;
    for (size_t row = 0; row < scaled.size(); ++row) {
        bool within = false;
        worst_device = std::max(worst_device, WorstAgainst(std::vector<float>(device + row * features,
                                                                              device + (row + 1) * features),
                                                           scaled[row], scaled_absolute, scaled_relative, within));
        device_within = device_within && within;
    }
    std::printf("  the model's scaling on the device vs torch: worst difference %.3g\n", worst_device);
    Check(device_within, "the trained model scales raw rows as PyTorch does");
    bool refused = false;
    try {
        (void)cyxwiz::NormalizeModelInput(cyxwiz::Tensor({2, 2}, raw.data()), pre, {2});
    } catch (const std::invalid_argument& e) {
        refused = Has(e.what(), "keeps values for 5 columns, but the rows have 2 features");
    }
    Check(refused, "rows of another width are refused");

    // Rows read from a table whose columns are in another order: refused by
    // the same name check as the batchers' (ColumnNamesChange), and the same
    // columns in the same order pass.
    std::vector<std::string> columns_read = pre.norm_channel_names;
    bool same_columns_pass = true;
    try {
        (void)cyxwiz::NormalizeModelInput(cyxwiz::Tensor({scaled.size(), features}, raw.data()), pre, {features},
                                          columns_read);
    } catch (const std::invalid_argument&) {
        same_columns_pass = false;
    }
    Check(same_columns_pass, "rows read from the measured columns in the same order are scaled");
    std::swap(columns_read[0], columns_read[1]);
    const std::string expected = cyxwiz::ColumnNamesChange(pre.norm_channel_names, columns_read);
    bool reordered_refused = false;
    try {
        (void)cyxwiz::NormalizeModelInput(cyxwiz::Tensor({scaled.size(), features}, raw.data()), pre, {features},
                                          columns_read);
    } catch (const std::invalid_argument& e) {
        reordered_refused = !expected.empty() && e.what() == expected &&
                            Has(e.what(), "feature column 1 was '" + pre.norm_channel_names[0] + "'");
    }
    Check(reordered_refused, "rows read from reordered columns are refused, naming the first column that moved");

    // One value: the pooled pair, and the note on the columns' spreads.
    auto fresh = cyxwiz::BuildArrowTrainingBatchers(config, dataset, "label", 8);
    cyxwiz::GraphPreprocessingConfig pooled = config.preprocessing;
    pooled.norm_per_column = false;
    const double one_tolerance = one.at("tolerance").at("statistics_relative").get<double>();
    const bool pooled_measured = cyxwiz::MeasureNormalizationOnTrain(*fresh.train, pooled, error);
    Check(pooled_measured && Close(pooled.norm_mean, one.at("mean").get<double>(), 0.0, one_tolerance) &&
              Close(pooled.norm_std, one.at("std").get<double>(), 0.0, one_tolerance),
          "One value pools every Train value as PyTorch: mean " + std::to_string(pooled.norm_mean) + ", std " +
              std::to_string(pooled.norm_std) + " " + error);
    Check(one.at("note_threshold").get<double>() == cyxwiz::kNormalizeColumnSpreadRatio &&
              one.at("note").get<bool>() == !pooled.norm_scale_note.empty(),
          "the note follows the spread ratio (" + std::to_string(one.at("column_std_ratio").get<double>()) +
              "): " + pooled.norm_scale_note);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_normalize_from_checkpoint")) return 1;
    cyxwiz::test::PinTrainingDevice();
    const fs::path root = fs::temp_directory_path() / "cyxwiz_normalize_from_checkpoint";
    fs::remove_all(root);
    fs::create_directories(root);
    // Far from 0: unscaled rows would be values the model never trained on.
    // The numeric ID is explicitly excluded. The text column is nonnumeric.
    // Neither belongs in the saved model order or its pooled statistics.
    auto table = cyxwiz::test::MoonsDataset(200, 3, 50.0)->GetArrowTable();
    arrow::Int64Builder ids;
    arrow::StringBuilder notes;
    for (int64_t i = 0; i < table->num_rows(); ++i) {
        (void)ids.Append(1000000 + i);
        (void)notes.Append(i % 2 ? "first" : "second");
    }
    const auto add = [&](int at, const std::string& name, const std::shared_ptr<arrow::Array>& values) {
        table = table->AddColumn(at, arrow::field(name, values->type()),
                                 std::make_shared<arrow::ChunkedArray>(values)).ValueOrDie();
    };
    add(1, "row_id", ids.Finish().ValueOrDie());
    add(3, "note", notes.Finish().ValueOrDie());
    const auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "moons");
    auto config = cyxwiz::test::MoonsMlpConfig(dataset->GetName());
    config.excluded_feature_columns = {"row_id"};

    std::cout << "the run keeps Normalize's measured values with its checkpoints\n";
    fs::path checkpoint;
    const Run trained = Train(config, dataset, 2, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "run");
        run.EnableResumeCheckpoints(Identity(), 10);
        run.SetResumeCheckpointCallback([&](const fs::path& path, int epoch, int) {
            if (epoch == 2) checkpoint = path;
        });
    });
    size_t kept_count = 0;
    const cyxwiz::FittedStep* kept = NormalizeStep(trained.config.fitted_steps, &kept_count);
    Check(trained.metrics.terminal_status == "completed" && trained.config.preprocessing.norm_measured &&
              kept_count == 1 && !checkpoint.empty(),
          "a run measures once and keeps one Normalize step: " + trained.metrics.terminal_reason);
    if (!kept || checkpoint.empty()) {
        std::cout << failures << " failure(s)\n";
        return 1;
    }
    const double measured_mean = trained.config.preprocessing.norm_mean;
    const double measured_std = trained.config.preprocessing.norm_std;
    Check(std::fabs(measured_mean - 50.0) < 2.0, "measured on the rows, about 50: " + std::to_string(measured_mean));
    {
        std::string error;
        const auto view = cyxwiz::OpenCheckpoint(checkpoint, error);
        const cyxwiz::FittedStep* in_checkpoint = view ? NormalizeStep(view->Preparation().fitted_steps) : nullptr;
        Check(in_checkpoint && in_checkpoint->state == kept->state && in_checkpoint->fitted_on == kept->fitted_on,
              "the checkpoint keeps the values, number for number " + error);
        const auto* names = view ? cyxwiz::CheckedTableFeatureOrder(view->Preparation().fitted_steps) : nullptr;
        Check(names && *names == std::vector<std::string>({"x1", "x2"}),
              "a single shared scale still keeps both features in model order");
    }

    // The checkpoint's mean moved by 1000: a reader that takes it shows it.
    const fs::path moved = WithPreparation(checkpoint, root / "moved" / checkpoint.filename(), [](json& preparation) {
        for (auto& step : preparation.at("fitted_steps"))
            if (step.at("kind") == cyxwiz::kNormalizeTrainingStatistics)
                step["state"]["mean"][0] = step["state"]["mean"][0].get<double>() + 1000.0;
    });
    const double moved_mean = measured_mean + 1000.0;

    std::cout << "a resume takes the checkpoint's values\n";
    fs::path resumed_checkpoint;
    const Run resumed = Train(config, dataset, 3, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "resumed");
        run.SetResumeFrom(moved);
        run.EnableResumeCheckpoints(Identity(), 10);
        run.SetResumeCheckpointCallback([&](const fs::path& path, int, int) { resumed_checkpoint = path; });
    });
    size_t resumed_count = 0;
    const cyxwiz::FittedStep* resumed_step = NormalizeStep(resumed.config.fitted_steps, &resumed_count);
    Check(resumed.metrics.terminal_status == "completed" && Near(resumed.config.preprocessing.norm_mean, moved_mean) &&
              Near(resumed.config.preprocessing.norm_std, measured_std),
          "the resumed run scales by the checkpoint's mean " + std::to_string(resumed.config.preprocessing.norm_mean) +
              ", not one it measured: " + resumed.metrics.terminal_reason);
    Check(resumed_count == 1 && resumed_step && Near(resumed_step->state.at("mean").front(), moved_mean),
          "and keeps that one step for its own checkpoints");
    const auto* resumed_names = cyxwiz::CheckedTableFeatureOrder(resumed.config.fitted_steps);
    Check(resumed_names && *resumed_names == std::vector<std::string>({"x1", "x2"}),
          "a matching resume keeps exactly one table order");
    Check(!resumed_checkpoint.empty() && Near(TransformMean(resumed_checkpoint), moved_mean),
          "the batchers scaled by it: the resumed run's checkpoint records mean " +
              std::to_string(TransformMean(resumed_checkpoint)));

    std::cout << "a warm start takes the checkpoint's values\n";
    auto warm_config = config;
    warm_config.initialize_from_checkpoint = moved.string();
    fs::path warm_checkpoint;
    const Run warm = Train(warm_config, dataset, 1, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "warm");
        run.EnableResumeCheckpoints(Identity(), 10);
        run.SetResumeCheckpointCallback([&](const fs::path& path, int, int) { warm_checkpoint = path; });
    });
    Check(warm.metrics.terminal_status == "completed" && Near(warm.config.preprocessing.norm_mean, moved_mean),
          "the warm-started run scales by the checkpoint's mean " +
              std::to_string(warm.config.preprocessing.norm_mean) + ": " + warm.metrics.terminal_reason);
    Check(!warm_checkpoint.empty() && Near(TransformMean(warm_checkpoint), moved_mean),
          "the batchers scaled by it: the warm-started run's checkpoint records mean " +
              std::to_string(TransformMean(warm_checkpoint)));

    // With one shared scale the statistics still fit the reversed table,
    // but column i would reach another feature's weights.
    const auto reversed = std::make_shared<cyxwiz::ArrowDataset>(
        table->SelectColumns({2, 1, 0, 3, 4}).ValueOrDie(), dataset->GetName());
    const Run swapped_resume = Train(config, reversed, 3, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "reversed");
        run.SetResumeFrom(moved);
        run.EnableResumeCheckpoints(Identity(), 10);
    });
    const Run swapped_warm = Train(warm_config, reversed, 1);
    for (const Run* bad : {&swapped_resume, &swapped_warm}) {
        const auto& status = bad->metrics;
        Check(status.terminal_status == "failed" && status.optimizer_step_count == 0 &&
                  Has(status.terminal_reason, "Training feature column 1") &&
                  Has(status.terminal_reason, "x1") && Has(status.terminal_reason, "x2"),
              "reordered features stop a resume or warm start before any update: " + status.terminal_reason);
    }

    std::cout << "a checkpoint without the values is refused, never measured again\n";
    const fs::path bare = WithPreparation(checkpoint, root / "bare" / checkpoint.filename(), [](json& preparation) {
        preparation["fitted_steps"] = json::array();
    });
    const Run bare_resume = Train(config, dataset, 3, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "bare_resumed");
        run.SetResumeFrom(bare);
        run.EnableResumeCheckpoints(Identity(), 10);
    });
    Check(bare_resume.metrics.terminal_status == "failed" &&
              Has(bare_resume.metrics.terminal_reason, "train from the start"),
          "a resume without them stops: " + bare_resume.metrics.terminal_reason);
    auto bare_warm_config = config;
    bare_warm_config.initialize_from_checkpoint = bare.string();
    const Run bare_warm = Train(bare_warm_config, dataset, 1);
    Check(bare_warm.metrics.terminal_status == "failed" && Has(bare_warm.metrics.terminal_reason, "train from the start"),
          "a warm start without them stops: " + bare_warm.metrics.terminal_reason);

    std::cout << "a checkpoint loaded for testing takes the checkpoint's values\n";
    // The fixture's configuration is what the compiler would make from the
    // graph; loading a checkpoint asks for a compiled one.
    auto load_config = config;
    load_config.is_valid = true;
    const cyxwiz::CheckpointModel loaded = cyxwiz::BuildModelFromCheckpoint(load_config, dataset, moved.string(), {});
    Check(cyxwiz::TrainedFeatureNames(loaded.prepared) == std::vector<std::string>({"x1", "x2"}),
          "Run Test restores feature order even when Normalize has a single shared scale");
    const fs::path duplicate = WithPreparation(checkpoint, root / "duplicate" / checkpoint.filename(),
                                               [](json& preparation) {
        for (auto& step : preparation.at("fitted_steps"))
            if (step.at("kind") == cyxwiz::kTableFeatureOrder) step["text"]["columns"] = {"x1", "x1"};
    });
    const auto malformed = cyxwiz::BuildModelFromCheckpoint(load_config, dataset, duplicate.string(), {});
    Check(!malformed.model && Has(malformed.error_message, "more than one feature named 'x1'"),
          "a malformed checkpoint cannot silently bind two positions to the same name: " + malformed.error_message);
    Check(loaded.error_message.empty() && loaded.model && loaded.prepared.preprocessing.norm_measured &&
              Near(loaded.prepared.preprocessing.norm_mean, moved_mean),
          "the loaded model's Normalize is the checkpoint's mean " +
              std::to_string(loaded.prepared.preprocessing.norm_mean) + " " + loaded.error_message);
    const cyxwiz::CheckpointModel loaded_bare = cyxwiz::BuildModelFromCheckpoint(load_config, dataset, bare.string(), {});
    Check(cyxwiz::TrainedFeatureNames(loaded_bare.prepared).empty(),
          "an older checkpoint without names keeps its positional behavior");
    Check(loaded_bare.error_message.empty() && loaded_bare.model &&
              !loaded_bare.prepared.preprocessing.norm_measured &&
              !cyxwiz::ModelInputNormalizationRefusal(loaded_bare.prepared.preprocessing).empty(),
          "without them the loaded model has no measured values, and scoring rows refuses it " +
              loaded_bare.error_message);

    std::cout << "Per: Each column against PyTorch\n";
    const json fixture = LoadColumnsFixture();
    const auto columns = ColumnsDataset(fixture);
    CheckColumnsAgainstPyTorch(fixture, columns);

    // The same table on disk (Parquet, row groups of 16 rows): read through
    // the Parquet batchers, the same values and rows.
    {
        const fs::path parquet = root / "normalize_columns.parquet";
        fs::create_directories(root);
        auto out = arrow::io::FileOutputStream::Open(parquet.string()).ValueOrDie();
        const bool written =
            parquet::arrow::WriteTable(*columns->GetArrowTable(), arrow::default_memory_pool(), out, 16).ok() &&
            out->Close().ok();
        const auto file = written ? cyxwiz::ParquetBackedDataset::Open(parquet.string(), "normalize_columns_disk")
                                  : nullptr;
        Check(file && file->GetNumRowGroups() == 4, "the fixture's table is written to disk in 4 row groups");
        const auto disk_config = ColumnsConfig(file->GetName(), fixture.at("table").at("feature_order").size());
        auto disk = cyxwiz::BuildParquetTrainingBatchers(disk_config, file, "label", 8);
        Check(disk.parquet_train && disk.parquet_val && disk.parquet_test,
              "the table on disk is read by the Parquet batchers");
        (void)CheckBatchersAgainstPyTorch(fixture, disk, disk_config.preprocessing, "on disk");
    }

    std::cout << "a run with Each column keeps the column values with its checkpoints\n";
    const size_t features = fixture.at("table").at("feature_order").size();
    const auto columns_config = ColumnsConfig(columns->GetName(), features);
    fs::path columns_checkpoint;
    const Run each = Train(columns_config, columns, 2, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "columns");
        run.EnableResumeCheckpoints(Identity(), 10);
        run.SetResumeCheckpointCallback([&](const fs::path& path, int epoch, int) {
            if (epoch == 2) columns_checkpoint = path;
        });
    });
    const auto& each_pre = each.config.preprocessing;
    const cyxwiz::FittedStep* each_step = NormalizeStep(each.config.fitted_steps);
    bool fixture_means = false;
    (void)WorstAgainst(each_pre.norm_channel_mean, fixture.at("cases").at("each_column").at("mean"), 0.0, 1e-6,
                       fixture_means);
    Check(each.metrics.terminal_status == "completed" && each_pre.norm_per_column &&
              each_pre.norm_channel_mean.size() == features && fixture_means && each_step &&
              each_step->state.count("per_column") && !columns_checkpoint.empty(),
          "the run measures each column (PyTorch's values) and keeps them as its fitted step: " +
              each.metrics.terminal_reason);
    if (!each_step || columns_checkpoint.empty()) {
        std::cout << failures << " failure(s)\n";
        return 1;
    }
    {
        std::string error;
        const auto view = cyxwiz::OpenCheckpoint(columns_checkpoint, error);
        const cyxwiz::FittedStep* kept_columns = view ? NormalizeStep(view->Preparation().fitted_steps) : nullptr;
        Check(kept_columns && kept_columns->state == each_step->state && kept_columns->text == each_step->text,
              "the checkpoint keeps each column's values and names " + error);
        const bool scaled_by_them = view && view->Preparation().role_transform &&
                                    view->Preparation().role_transform->normalize &&
                                    view->Preparation().role_transform->channel_mean == each_pre.norm_channel_mean;
        Check(scaled_by_them,
              "the batchers scaled by them: the checkpoint's role transform has each column's mean");
    }
    // Column 1 (the count) moved by 1000 in the checkpoint.
    const fs::path columns_moved =
        WithPreparation(columns_checkpoint, root / "columns_moved" / columns_checkpoint.filename(),
                        [](json& preparation) {
                            for (auto& step : preparation.at("fitted_steps"))
                                if (step.at("kind") == cyxwiz::kNormalizeTrainingStatistics)
                                    step["state"]["mean"][1] = step["state"]["mean"][1].get<double>() + 1000.0;
                        });
    const double moved_count = each_pre.norm_channel_mean[1] + 1000.0;
    const Run each_resumed = Train(columns_config, columns, 3, [&](cyxwiz::TrainingExecutor& run) {
        run.SetRunFolder(root / "columns_resumed");
        run.SetResumeFrom(columns_moved);
        run.EnableResumeCheckpoints(Identity(), 10);
    });
    Check(each_resumed.metrics.terminal_status == "completed" &&
              each_resumed.config.preprocessing.norm_per_column &&
              Near(each_resumed.config.preprocessing.norm_channel_mean[1], moved_count) &&
              Near(each_resumed.config.preprocessing.norm_channel_mean[0], each_pre.norm_channel_mean[0]),
          "a resume scales each column by the checkpoint's values: " + each_resumed.metrics.terminal_reason);
    auto each_warm_config = columns_config;
    each_warm_config.initialize_from_checkpoint = columns_moved.string();
    const Run each_warm = Train(each_warm_config, columns, 1);
    Check(each_warm.metrics.terminal_status == "completed" &&
              Near(each_warm.config.preprocessing.norm_channel_mean[1], moved_count),
          "a warm start too: " + each_warm.metrics.terminal_reason);
    auto columns_load = columns_config;
    columns_load.is_valid = true;
    const cyxwiz::CheckpointModel columns_loaded =
        cyxwiz::BuildModelFromCheckpoint(columns_load, columns, columns_moved.string(), {});
    Check(columns_loaded.error_message.empty() && columns_loaded.model &&
              columns_loaded.prepared.preprocessing.norm_per_column &&
              Near(columns_loaded.prepared.preprocessing.norm_channel_mean[1], moved_count) &&
              columns_loaded.prepared.preprocessing.norm_channel_names.size() == features,
          "a checkpoint loaded for testing (Run Test) scales each column by the checkpoint's values " +
              columns_loaded.error_message);

    const auto device_error = cyxwiz::test::TrainingDeviceProblem();
    Check(device_error.empty(), device_error);
    std::error_code ec;
    fs::remove_all(root, ec);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
