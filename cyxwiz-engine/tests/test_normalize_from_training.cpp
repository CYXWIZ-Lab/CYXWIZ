// Normalize from the training rows (TOFIX253 Part B, IMG-05): the values are
// measured on the Train part of the Data Split only, validation and test
// batches use the same ones, they are kept with the trained model (JSON for
// the checkpoint and .cyxmodel) and Run Test takes them from it; Properties'
// words. The images' measurement is checked in test_prepared_image_set.
// Per: Each column (TOFIX270 gap 20): one pair per feature column of a table,
// a constant column scaled by 1; One value on columns of very different
// spreads notes it. The values against PyTorch, training, checkpoints and the
// trained model: test_normalize_from_checkpoint.

#include "../src/core/arrow_dataset.h"
#include "../src/core/arrow_number.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/fitted_step.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/table_input_contract.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_export_metadata.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>
#include <parquet/column_page.h>
#include <parquet/column_reader.h>
#include <parquet/file_reader.h>
#include <parquet/properties.h>
#include <arrow/util/float16.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cyxwiz;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool Near(double a, double b, double tolerance = 1e-5) { return std::fabs(a - b) <= tolerance * std::max(1.0, std::fabs(b)); }

// 40 rows: x1 = i (or `first(i)`), x2 = 100 + 3 i, label alternating.
std::shared_ptr<ArrowDataset> Rows(const std::function<double(int)>& first = {}) {
    arrow::DoubleBuilder x1, x2;
    arrow::Int64Builder label;
    for (int i = 0; i < 40; ++i) {
        (void)x1.Append(first ? first(i) : i);
        (void)x2.Append(100.0 + 3.0 * i);
        (void)label.Append(i % 2);
    }
    std::shared_ptr<arrow::Array> a, b, c;
    (void)x1.Finish(&a);
    (void)x2.Finish(&b);
    (void)label.Finish(&c);
    auto schema = arrow::schema({arrow::field("x1", arrow::float64()), arrow::field("x2", arrow::float64()),
                                 arrow::field("label", arrow::int64())});
    return std::make_shared<ArrowDataset>(arrow::Table::Make(schema, {a, b, c}), "normalize_rows");
}

TrainingConfiguration TableConfig() {
    TrainingConfiguration config;
    config.train_ratio = 0.6f;
    config.val_ratio = 0.2f;
    config.test_ratio = 0.2f;
    config.has_data_split = true;
    config.shuffle = false;
    config.output_size = 2;
    config.preprocessing.has_normalization = true;
    config.preprocessing.norm_statistics = "training";
    return config;
}

void CheckTableInputContract() {
    TrainingConfiguration config;
    config.input_shape = {2};
    config.input_size = 2;
    auto& pre = config.preprocessing;
    pre.has_normalization = true;
    pre.norm_mean = 10.25f;
    pre.norm_std = 2.5f;
    const auto saved = TrainingExportMetadata(config).custom_metadata;
    Check(saved.count("table_input") && !saved.count("normalization"),
          "an export keeps typed Normalize values without inventing a fitting step");
    const auto typed = TableInputContractFromMetadata(saved);
    Check(typed && typed->width == 2 && typed->feature_names.empty() && typed->preprocessing.has_normalization &&
              !typed->preprocessing.norm_measured && typed->preprocessing.norm_mean == pre.norm_mean &&
              typed->preprocessing.norm_std == pre.norm_std,
          "the typed scalar round-trips without borrowing names from a current dataset");

    const auto read = [&] { return TableInputContractFromMetadata(TrainingExportMetadata(config).custom_metadata); };
    FittedStep order;
    order.kind = kTableFeatureOrder;
    order.text["columns"] = {"second", "first"};
    config.fitted_steps.push_back(order);
    const auto named = read();
    Check(named && named->feature_names == order.text.at("columns"),
          "even typed Normalize keeps the actual trained order");
    pre.norm_statistics = "training";
    Check(!read(), "missing measured values cannot be served as identity");
    pre.norm_measured = true;
    auto fitted = read();
    Check(fitted && fitted->preprocessing.norm_measured && fitted->preprocessing.norm_mean == pre.norm_mean &&
              fitted->preprocessing.norm_std == pre.norm_std,
          "a measured scalar reuses the model's statistics");
    Check(!TableInputContractFromMetadata({{"normalization", NormalizationJson(pre)}}),
          "legacy scalar statistics alone cannot distinguish a table from an image");

    pre = {};
    const auto plain = read();
    Check(plain && !plain->preprocessing.has_normalization && plain->feature_names == order.text.at("columns"),
          "a table without Normalize keeps identity and its feature order");
    config.preprocessing_domain = PreprocessingDomain::Image;
    Check(!read(), "an image never claims a table contract");
    config.preprocessing_domain = PreprocessingDomain::Tabular;
    config.sequence_batch.enabled = true;
    Check(!read(), "sequence rows are not raw numeric features");
    config.sequence_batch.enabled = false;
    config.layers.emplace_back().type = gui::NodeType::Embedding;
    Check(!read(), "token indices cannot request raw table preprocessing");

    const auto refused = [](const nlohmann::json& value) {
        try {
            (void)TableInputContractFromMetadata({{"table_input", value.dump()}});
        } catch (const std::invalid_argument&) {
            return;
        }
        Check(false, "invalid table_input accepted: " + value.dump());
    };
    const auto valid = nlohmann::json::parse(saved.at("table_input"));
    const auto change = [&](const char* field, const nlohmann::json& value) {
        auto invalid = valid;
        invalid[field] = value;
        refused(invalid);
    };
    change("version", 2);
    change("width", -1);
    change("width", 2.5);
    change("width", (std::numeric_limits<uint64_t>::max)());
    change("feature_names", {"x"});
    change("feature_names", {"x", "x"});
    change("feature_names", {"x", ""});
    change("normalization", "unknown");
    change("mean", true);
    change("mean", 1e-90);
    change("std", 0.0);
    change("std", 1e80);
    auto missing = valid;
    missing["normalization"] = "training";
    missing.erase("mean");
    missing.erase("std");
    refused(missing);
}

// 40 rows in different units: flag = i % 3 == 0, count = 1000 + 250 i, a
// constant column 7, label alternating.
std::shared_ptr<ArrowDataset> MixedRows() {
    arrow::DoubleBuilder flag, count, constant;
    arrow::Int64Builder label;
    for (int i = 0; i < 40; ++i) {
        (void)flag.Append(i % 3 == 0 ? 1.0 : 0.0);
        (void)count.Append(1000.0 + 250.0 * i);
        (void)constant.Append(7.0);
        (void)label.Append(i % 2);
    }
    std::shared_ptr<arrow::Array> a, b, c, d;
    (void)flag.Finish(&a);
    (void)count.Finish(&b);
    (void)constant.Finish(&c);
    (void)label.Finish(&d);
    auto schema = arrow::schema({arrow::field("flag", arrow::float64()), arrow::field("count", arrow::float64()),
                                 arrow::field("constant", arrow::float64()), arrow::field("label", arrow::int64())});
    return std::make_shared<ArrowDataset>(arrow::Table::Make(schema, {a, b, c, d}), "normalize_mixed_rows");
}

double MixedValue(size_t column, size_t row) {
    const double i = static_cast<double>(row);
    return column == 0 ? (row % 3 == 0 ? 1.0 : 0.0) : column == 1 ? 1000.0 + 250.0 * i : 7.0;
}

// Items read back as they are (a table batcher refuses missing values
// itself; another batcher may hand them on); `shape` after the item count
// ({1}: one feature per row).
class ItemsBatcher : public IBatcher {
public:
    explicit ItemsBatcher(std::vector<float> values, std::vector<size_t> shape = {1})
        : values_(std::move(values)), shape_(std::move(shape)) {}
    Batch GetNextBatch() override { return {}; }
    void Reset() override {}
    bool IsEpochComplete() const override { return true; }
    size_t GetNumBatches() const override { return 0; }
    size_t GetNumSamples() const override { return values_.size(); }
    void SetRoleTransform(const RoleTransform&) override {}
    void SetFlatten(bool) override {}
    std::optional<std::vector<size_t>> TrainSourceItems() const override {
        std::vector<size_t> items(values_.size());
        for (size_t i = 0; i < items.size(); ++i) items[i] = i;
        return items;
    }
    size_t SourceSampleCount() const override { return values_.size(); }
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override {
        size_t width = 1;
        for (const size_t d : shape_) width *= d;
        std::vector<float> picked;
        for (const size_t i : indices)
            for (size_t k = 0; k < width; ++k) picked.push_back(values_[i] + static_cast<float>(k));
        std::vector<size_t> shape = {indices.size()};
        shape.insert(shape.end(), shape_.begin(), shape_.end());
        Batch batch;
        batch.data = Tensor(shape, picked.data());
        batch.size = indices.size();
        return batch;
    }

private:
    std::vector<float> values_;
    std::vector<size_t> shape_;
};

// Rows of named feature columns, value by value (row-major), read back as
// they are.
class RowsBatcher : public IBatcher {
public:
    RowsBatcher(std::vector<float> values, std::vector<std::string> names)
        : values_(std::move(values)), names_(std::move(names)) {}
    Batch GetNextBatch() override { return {}; }
    void Reset() override {}
    bool IsEpochComplete() const override { return true; }
    size_t GetNumBatches() const override { return 0; }
    size_t GetNumSamples() const override { return Rows(); }
    void SetRoleTransform(const RoleTransform&) override {}
    void SetFlatten(bool) override {}
    std::optional<std::vector<size_t>> TrainSourceItems() const override {
        std::vector<size_t> items(Rows());
        for (size_t i = 0; i < items.size(); ++i) items[i] = i;
        return items;
    }
    size_t SourceSampleCount() const override { return Rows(); }
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override {
        std::vector<float> picked;
        for (const size_t i : indices)
            picked.insert(picked.end(), values_.begin() + static_cast<std::ptrdiff_t>(i * names_.size()),
                          values_.begin() + static_cast<std::ptrdiff_t>((i + 1) * names_.size()));
        Batch batch;
        batch.data = Tensor({indices.size(), names_.size()}, picked.data());
        batch.size = indices.size();
        return batch;
    }
    std::vector<std::string> FeatureColumnNames() const override { return names_; }

private:
    size_t Rows() const { return values_.size() / names_.size(); }
    std::vector<float> values_;
    std::vector<std::string> names_;
};

// Missing values are named as such, and the spread is exact far from 0.
void CheckMissingAndFarValues() {
    TrainingConfiguration config = TableConfig();
    ItemsBatcher with_nan({1.0f, 2.0f, std::nanf(""), 4.0f});
    GraphPreprocessingConfig pre = config.preprocessing;
    std::string error;
    const bool measured = MeasureNormalizationOnTrain(with_nan, pre, error);
    Check(!measured && error.find("have missing values") != std::string::npos && error.find("std 0") == std::string::npos,
          "a NaN is named a missing value: " + error);

    // x1 = 50,000 + i / 8: as float32, every value exact.
    auto far = BuildArrowTrainingBatchers(config, Rows([](int i) { return 50000.0 + i / 8.0; }), "label", 8);
    pre = config.preprocessing;
    pre.norm_per_channel = false;
    Check(MeasureNormalizationOnTrain(*far.train, pre, error), "far values measured: " + error);
    const auto items = far.train->TrainSourceItems();
    std::vector<double> values;
    for (const size_t i : *items) {
        values.push_back(50000.0 + static_cast<double>(i) / 8.0);
        values.push_back(100.0 + 3.0 * static_cast<double>(i));
    }
    double mean = 0.0, m2 = 0.0;
    for (const double v : values) mean += v;
    mean /= static_cast<double>(values.size());
    for (const double v : values) m2 += (v - mean) * (v - mean);
    const double sd = std::sqrt(m2 / static_cast<double>(values.size()));
    Check(Near(pre.norm_mean, mean, 1e-6) && Near(pre.norm_std, sd, 1e-6),
          "far from 0, the two-pass mean and std: " + std::to_string(pre.norm_std) + " vs " + std::to_string(sd));
}

void CheckTables() {
    TrainingConfiguration config;
    config.train_ratio = 0.6f;
    config.val_ratio = 0.2f;
    config.test_ratio = 0.2f;
    config.has_data_split = true;
    config.shuffle = false;
    config.output_size = 2;  // the two classes of `label`
    config.preprocessing.has_normalization = true;
    config.preprocessing.norm_statistics = "training";
    auto rows = Rows();
    auto set = BuildArrowTrainingBatchers(config, rows, "label", 8);
    Check(set.train && set.val && set.test, "a Train, a Validation and a Test batcher");

    // The Train part's rows, and their values as Normalize sees them.
    const auto items = set.train->TrainSourceItems();
    Check(items && !items->empty() && items->size() < 40, "the Train part's rows, not every row");
    Check(!set.val->TrainSourceItems() && !set.test->TrainSourceItems(), "the other parts have no Train items");
    double sum = 0.0, squares = 0.0;
    for (const size_t i : *items) {
        for (const double v : {static_cast<double>(i), 100.0 + 3.0 * static_cast<double>(i)}) {
            sum += v;
            squares += v * v;
        }
    }
    const double n = 2.0 * static_cast<double>(items->size());
    const double mean = sum / n, sd = std::sqrt(squares / n - mean * mean);

    GraphPreprocessingConfig pre = config.preprocessing;
    std::string error;
    Check(MeasureNormalizationOnTrain(*set.train, pre, error), "measured: " + error);
    Check(Near(pre.norm_mean, mean, 1e-5) && Near(pre.norm_std, sd, 1e-5),
          "the mean and std of the Train rows' values: " + std::to_string(pre.norm_mean) + " / " +
              std::to_string(pre.norm_std));
    Check(pre.norm_measured && pre.norm_measured_samples == items->size() && pre.norm_measured_total == 40 &&
              pre.norm_measured_unit == "rows" && !pre.norm_measured_at.empty(),
          "what they were measured on");

    // Validation and test batches use the same values.
    for (IBatcher* batcher : {set.train, set.val, set.test}) ApplyNormalization(pre, *batcher);
    for (IBatcher* part : {set.val, set.test}) {
        std::set<size_t> train(items->begin(), items->end());
        size_t row = 0;
        while (train.count(row)) ++row;
        const auto batch = part->GetSourceSamples({row});
        Check(batch && batch->data.NumElements() == 2, "a held-out row by number");
        const float* values = batch->data.ReadData<float>();
        Check(Near(values[0], (static_cast<double>(row) - mean) / sd, 1e-4) &&
                  Near(values[1], (100.0 + 3.0 * static_cast<double>(row) - mean) / sd, 1e-4),
              "a held-out row is scaled with the Train part's values");
    }

    // Nothing to measure: refused, with what to do.
    GraphPreprocessingConfig flat = config.preprocessing;
    const bool measured_val = MeasureNormalizationOnTrain(*set.val, flat, error);
    Check(!measured_val && error == NormalizeCannotMeasureWords("its batches cannot be read back row by row"),
          "a batcher without a Train part cannot measure: " + error);
}

// Each column: one mean and std per feature column of the Train rows, a
// constant column scaled by 1, the same values for validation and test, the
// columns named; kept with the model and given back; One value on the same
// columns notes their spreads.
void CheckEachColumn() {
    TrainingConfiguration config = TableConfig();
    config.preprocessing.norm_per_column = true;
    auto set = BuildArrowTrainingBatchers(config, MixedRows(), "label", 8);
    const auto items = set.train->TrainSourceItems();
    Check(items && !items->empty(), "the Train rows");
    std::vector<double> mean(3, 0.0), sd(3, 0.0);
    for (size_t c = 0; c < 3; ++c) {
        for (const size_t i : *items) mean[c] += MixedValue(c, i);
        mean[c] /= static_cast<double>(items->size());
        for (const size_t i : *items) sd[c] += (MixedValue(c, i) - mean[c]) * (MixedValue(c, i) - mean[c]);
        sd[c] = std::sqrt(sd[c] / static_cast<double>(items->size()));
    }

    GraphPreprocessingConfig pre = config.preprocessing;
    std::string error;
    Check(MeasureNormalizationOnTrain(*set.train, pre, error), "each column measured: " + error);
    Check(pre.norm_per_column && pre.norm_channel_mean.size() == 3 && pre.norm_channel_std.size() == 3,
          "one pair per feature column");
    for (size_t c = 0; c < 2; ++c)
        Check(Near(pre.norm_channel_mean[c], mean[c], 1e-6) && Near(pre.norm_channel_std[c], sd[c], 1e-6),
              "column " + std::to_string(c) + ": its own mean and std " + std::to_string(pre.norm_channel_std[c]));
    Check(pre.norm_channel_mean[2] == 7.0f && pre.norm_channel_std[2] == 1.0f,
          "a constant column keeps its mean and std 1 (scikit-learn's StandardScaler)");
    Check(pre.norm_channel_names == std::vector<std::string>({"flag", "count", "constant"}), "the columns are named");
    Check(pre.norm_scale_note.empty(), "no note for Each column");

    for (IBatcher* batcher : {set.train, set.val, set.test}) ApplyNormalization(pre, *batcher);
    std::set<size_t> train(items->begin(), items->end());
    size_t row = 0;
    while (train.count(row)) ++row;
    for (IBatcher* part : {set.val, set.test}) {
        const auto batch = part->GetSourceSamples({row});
        Check(batch && batch->data.NumElements() == 3, "a held-out row by number");
        const float* values = batch->data.ReadData<float>();
        Check(Near(values[0], (MixedValue(0, row) - mean[0]) / sd[0], 1e-4) &&
                  Near(values[1], (MixedValue(1, row) - mean[1]) / sd[1], 1e-4) && values[2] == 0.0f,
              "a held-out row is scaled column by column with the Train part's values; the constant becomes 0");
    }

    // Kept with the model (JSON and the run's fitted step) and given back.
    const std::string json = NormalizationJson(pre);
    {
        auto trained = config;
        trained.input_size = 3;
        trained.preprocessing = pre;
        auto metadata = TrainingExportMetadata(trained).custom_metadata;
        const auto restored = TableInputContractFromMetadata(metadata);
        Check(restored && restored->width == 3 && restored->feature_names == pre.norm_channel_names &&
                  restored->preprocessing.norm_channel_mean == pre.norm_channel_mean &&
                  restored->preprocessing.norm_channel_std == pre.norm_channel_std,
              "the table package preserves training column order and each column's fitted values");
        const auto legacy = TableInputContractFromMetadata({{"normalization", json}});
        Check(legacy && legacy->feature_names == pre.norm_channel_names && legacy->width == 3,
              "a prior package with Each column already identifies the table");
        auto contract = nlohmann::json::parse(metadata.at("table_input"));
        contract["feature_names"] = {"count", "flag", "constant"};
        metadata["table_input"] = contract.dump();
        bool refused = false;
        try {
            (void)TableInputContractFromMetadata(metadata);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        Check(refused, "refuse conflicting feature orders in the two saved records");
    }
    GraphPreprocessingConfig back;
    Check(RestoreNormalization(json, back, &error) && back.norm_per_column && !back.norm_per_channel &&
              back.norm_channel_mean == pre.norm_channel_mean && back.norm_channel_std == pre.norm_channel_std &&
              back.norm_channel_names == pre.norm_channel_names,
          "the JSON keeps each column's values and names: " + error);
    const auto step = NormalizationStep(pre);
    GraphPreprocessingConfig from_step;
    Check(step && RestoreNormalization(*step, from_step, &error) && from_step.norm_per_column &&
              from_step.norm_channel_mean == pre.norm_channel_mean &&
              from_step.norm_channel_names == pre.norm_channel_names,
          "so does the fitted step: " + error);
    Check(!RestoreNormalization("{\"statistics\":\"training\",\"per\":\"column\",\"columns\":[\"a\"],\"mean\":[1,2],"
                                "\"std\":[1,1]}",
                                back, &error),
          "columns and values of different counts are refused");
    GraphPreprocessingConfig one = pre;
    one.norm_per_column = false;
    one.norm_channel_mean.clear();
    one.norm_channel_std.clear();
    Check(NormalizationJson(one).find("\"per\"") == std::string::npos &&
              NormalizationStep(one)->state.count("per_column") == 0,
          "one value keeps the record it always kept");

    // Run Test takes them, whatever the graph says today.
    GraphPreprocessingConfig test;
    test.has_normalization = true;
    test.norm_statistics = "training";
    Check(TakeTrainedNormalization(pre, test).empty() && test.norm_per_column &&
              test.norm_channel_mean == pre.norm_channel_mean,
          "the test uses the model's column values");

    // Properties: a row per column, by name.
    pre.norm_node_id = 4;
    const auto view = BuildNormalizeRunView(&pre, 4, false);
    Check(view.measured && view.rows.size() == 3 && view.rows[1][0] == "count" && view.rows[2][2] == "1.0000" &&
              view.note.empty(),
          "one row per column, named");
    Check(view.more.empty(), "three columns are all listed");
    {
        // A wide table: Properties lists the first rows and says how many more.
        GraphPreprocessingConfig wide = pre;
        wide.norm_channel_mean.assign(784, 0.5f);
        wide.norm_channel_std.assign(784, 0.25f);
        wide.norm_channel_names.clear();
        const auto many = BuildNormalizeRunView(&wide, 4, false);
        Check(many.rows.size() == 784 && many.rows[783][0] == "column 784" &&
                  many.more == "and " + std::to_string(784 - kNormalizeRunRowsShown) + " more columns",
              "a wide table lists " + std::to_string(kNormalizeRunRowsShown) + " rows and the count of the rest: " +
                  many.more);
        wide.norm_channel_mean.resize(kNormalizeRunRowsShown + 1);
        wide.norm_channel_std.resize(kNormalizeRunRowsShown + 1);
        Check(BuildNormalizeRunView(&wide, 4, false).more == "and 1 more column", "one more column, in the singular");
    }

    // A batcher with other columns refuses them, in words.
    GraphPreprocessingConfig two = pre;
    two.norm_channel_mean.resize(2);
    two.norm_channel_std.resize(2);
    bool refused = false;
    try {
        ApplyNormalization(two, *set.val);
    } catch (const std::invalid_argument& e) {
        // In the user's words, without a class name before them.
        refused = std::string(e.what()) == "Normalize has values for 2 columns, but the table has 3 feature columns";
    }
    Check(refused, "values for another number of columns are refused");
    // The same width with the columns in another order: refused, naming the
    // first column that differs.
    GraphPreprocessingConfig reordered = pre;
    reordered.norm_channel_names = {"flag", "constant", "count"};
    std::string reorder_error;
    try {
        ApplyNormalization(reordered, *set.val);
    } catch (const std::invalid_argument& e) {
        reorder_error = e.what();
    }
    Check(reorder_error == "Normalize's values are for other columns: feature column 2 was 'constant' when they were "
                           "measured, and is 'count' in this table. Use a table with the same feature columns in the "
                           "same order",
          "columns in another order are refused by name: " + reorder_error);
    ApplyNormalization(pre, *set.val);

    // Channel values without Per: Each column never reach a table: the one
    // pair scales every column.
    GraphPreprocessingConfig typed = pre;
    typed.norm_per_column = false;
    typed.norm_mean = 1.0f;
    typed.norm_std = 2.0f;
    ApplyNormalization(typed, *set.val);
    {
        const auto batch = set.val->GetSourceSamples({row});
        const float* values = batch ? batch->data.ReadData<float>() : nullptr;
        Check(values && Near(values[0], (MixedValue(0, row) - 1.0) / 2.0, 1e-4) &&
                  Near(values[1], (MixedValue(1, row) - 1.0) / 2.0, 1e-4) &&
                  Near(values[2], (MixedValue(2, row) - 1.0) / 2.0, 1e-4),
              "channel values without Each column are not read by a table: the one pair scales");
    }
    ApplyNormalization(pre, *set.val);

    // A column one float step from constant is not constant (scikit-learn's
    // rule): it keeps its own tiny std, not 1.
    {
        std::vector<float> values;
        const float step_up = std::nextafter(1.0f, 2.0f);
        for (int i = 0; i < 40; ++i) {
            values.push_back(i % 2 ? 1.0f : step_up);
            values.push_back(static_cast<float>(i));
        }
        RowsBatcher near_rows(values, {"near", "index"});
        GraphPreprocessingConfig near = TableConfig().preprocessing;
        near.norm_per_column = true;
        const double half_step = (static_cast<double>(step_up) - 1.0) / 2.0;
        Check(MeasureNormalizationOnTrain(near_rows, near, error) && near.norm_channel_std.size() == 2 &&
                  Near(near.norm_channel_std[0], half_step, half_step * 1e-3),
              "a column one float step from constant keeps its std " + std::to_string(half_step) + ": " + error);
    }

    // A checkpoint written before Each column (one value, no per) tested
    // with Normalize now set to Each column: the model's one value wins.
    {
        GraphPreprocessingConfig old;
        Check(RestoreNormalization(R"({"statistics":"training","per_channel":false,"mean":[5.0],"std":[2.0],)"
                                   R"("measured_on":24,"of":40,"unit":"rows","measured_at":"2026-12-01 10:00"})",
                                   old, &error) &&
                  !old.norm_per_column,
              "an older checkpoint's one value reads back: " + error);
        GraphPreprocessingConfig now = TableConfig().preprocessing;
        now.norm_per_column = true;
        Check(TakeTrainedNormalization(old, now).empty() && !now.norm_per_column && now.norm_mean == 5.0f &&
                  now.norm_std == 2.0f && now.norm_channel_mean.empty(),
              "the older model's one value wins over the node's Each column");
        ApplyNormalization(now, *set.val);
        const auto batch = set.val->GetSourceSamples({row});
        const float* values = batch ? batch->data.ReadData<float>() : nullptr;
        Check(values && Near(values[1], (MixedValue(1, row) - 5.0) / 2.0, 1e-4),
              "and the table is scaled by that one pair");
        ApplyNormalization(pre, *set.val);
    }

    // Items that are not rows of columns cannot be measured per column.
    ItemsBatcher images({0.1f, 0.2f, 0.3f}, {2, 2, 1});
    GraphPreprocessingConfig image_pre = pre;
    Check(!MeasureNormalizationOnTrain(images, image_pre, error) &&
              error.find("Each column needs rows of feature columns") != std::string::npos,
          "image-shaped items are refused: " + error);

    // One value on the same columns (fresh batchers: these scale already):
    // their spreads differ past the threshold.
    auto unscaled = BuildArrowTrainingBatchers(config, MixedRows(), "label", 8);
    GraphPreprocessingConfig pooled = config.preprocessing;
    pooled.norm_per_column = false;
    Check(MeasureNormalizationOnTrain(*unscaled.train, pooled, error), "one value measured: " + error);
    Check(sd[1] / sd[0] > kNormalizeColumnSpreadRatio && !pooled.norm_scale_note.empty() &&
              pooled.norm_scale_note.find("'flag'") != std::string::npos &&
              pooled.norm_scale_note.find("'count'") != std::string::npos &&
              pooled.norm_scale_note.find("Each column") != std::string::npos &&
              pooled.norm_scale_note.find("'constant'") == std::string::npos,
          "one value notes the spreads, naming the narrowest and widest varying columns: " + pooled.norm_scale_note);
    pooled.norm_node_id = 4;
    Check(BuildNormalizeRunView(&pooled, 4, false).note == pooled.norm_scale_note, "Properties shows the note");
    auto close = BuildArrowTrainingBatchers(config, Rows(), "label", 8);
    GraphPreprocessingConfig near_spreads = config.preprocessing;
    near_spreads.norm_per_column = false;
    Check(MeasureNormalizationOnTrain(*close.train, near_spreads, error) && near_spreads.norm_scale_note.empty(),
          "columns of spreads within 100 times of each other get no note");

    Check(NormalizeEachColumnNeedsTableWords("images", true) ==
              "Per: Each column needs a table (one mean and std per feature column): this graph's data is images. "
              "Choose Per: One value or Each channel.",
          "Compile's words for images");
    Check(NormalizeEachColumnNeedsTableWords("text", false).find("data is text. Choose Per: One value.") !=
              std::string::npos,
          "and for other data");
}

// The one check Compile and the run start share: which data can be measured.
// Pixels kept as a table: 20 columns of whole numbers 0..255, 4 border
// columns always 0, a faint one 1 in a single row, one 255 in a single row,
// the rest spread over 0..255. Row-major, `rows` rows.
std::vector<float> PixelRows(int rows) {
    std::vector<float> values;
    for (int row = 0; row < rows; ++row) {
        for (int c = 0; c < 20; ++c) {
            float v = static_cast<float>((row * 37 + c * 11) % 256);
            if (c < 4) v = 0.0f;
            if (c == 4) v = row == 7 ? 1.0f : 0.0f;
            if (c == 5) v = row == 11 ? 255.0f : 0.0f;
            values.push_back(v);
        }
    }
    return values;
}

std::vector<std::string> PixelNames() {
    std::vector<std::string> names;
    for (int c = 0; c < 20; ++c) names.push_back("p" + std::to_string(c));
    return names;
}

// Columns of one kind (pixels kept as a table): the rule, the run start's
// note, and Compile's sample of a table.
void CheckColumnsOfOneKind() {
    const auto columns = [](size_t count, double low, double high, bool whole) {
        return std::vector<ColumnSpread>(count, ColumnSpread{(low + high) / 2, (high - low) / 4, low, high, whole, 50});
    };
    Check(ColumnsOfOneKind(columns(kOneKindMinColumns, 0, 255, true)) == ColumnsKind::Bytes,
          "16 columns of whole numbers 0..255 are 8-bit pixels");
    Check(ColumnsOfOneKind(columns(kOneKindMinColumns - 1, 0, 255, true)) == ColumnsKind::Mixed,
          "15 columns are not taken for pixels");
    Check(ColumnsOfOneKind(columns(20, 0, 1, false)) == ColumnsKind::UnitRange, "columns within 0..1");
    auto past = columns(20, 0, 255, true);
    past[3].high = 256;
    Check(ColumnsOfOneKind(past) == ColumnsKind::Mixed, "one column past 255 is not of the kind");
    auto fraction = columns(20, 0, 255, true);
    fraction[3].whole = false;
    Check(ColumnsOfOneKind(fraction) == ColumnsKind::Mixed, "one column of fractions past 1 is not of the kind");
    auto negative = columns(20, 0, 1, false);
    negative[0].low = -0.5;
    Check(ColumnsOfOneKind(negative) == ColumnsKind::Mixed, "a value below 0 is not of the kind");

    // The run start: One value says nothing on pixels although a faint
    // column's spread is far below the widest; Each column says One value fits.
    std::string error;
    TrainingConfiguration config = TableConfig();
    RowsBatcher pixels(PixelRows(60), PixelNames());
    GraphPreprocessingConfig one = config.preprocessing;
    Check(MeasureNormalizationOnTrain(pixels, one, error), "pixels measured with One value: " + error);
    Check(one.norm_scale_note.empty(), "One value on pixels kept as a table: no spread note: " + one.norm_scale_note);
    GraphPreprocessingConfig each = config.preprocessing;
    each.norm_per_column = true;
    Check(MeasureNormalizationOnTrain(pixels, each, error), "pixels measured with Each column: " + error);
    Check(each.norm_scale_note.find("Every feature column holds whole numbers from 0 to 255, so one mean and std "
                                    "fits them all") == 0 &&
              each.norm_scale_note.find("Per: One value") != std::string::npos,
          "Each column on pixels notes that One value fits them: " + each.norm_scale_note);
    std::vector<float> scaled;
    for (const float v : PixelRows(60)) scaled.push_back(v / 255.0f);
    RowsBatcher unit(scaled, PixelNames());
    GraphPreprocessingConfig unit_each = config.preprocessing;
    unit_each.norm_per_column = true;
    Check(MeasureNormalizationOnTrain(unit, unit_each, error) &&
              unit_each.norm_scale_note.find("Every feature column already lies within 0..1, so one mean and std "
                                             "fits them all") == 0,
          "columns within 0..1 too: " + unit_each.norm_scale_note);

    // Compile's sample: a bounded read, kept for the table and its columns.
    const auto table_of = [](const std::vector<float>& values, int rows) {
        std::vector<std::shared_ptr<arrow::Field>> fields;
        std::vector<std::shared_ptr<arrow::Array>> arrays;
        for (int c = 0; c < 20; ++c) {
            arrow::Int64Builder builder;
            for (int row = 0; row < rows; ++row) (void)builder.Append(static_cast<int64_t>(values[row * 20 + c]));
            std::shared_ptr<arrow::Array> array;
            (void)builder.Finish(&array);
            fields.push_back(arrow::field("p" + std::to_string(c), arrow::int64()));
            arrays.push_back(array);
        }
        return arrow::Table::Make(arrow::schema(fields), arrays);
    };
    const auto small = table_of(PixelRows(60), 60);
    const auto sample = SampleTableColumns("pixels_table", small, PixelNames());
    Check(sample && sample->rows == 60 && sample->of == 60 && ColumnsOfOneKind(sample->columns) == ColumnsKind::Bytes &&
              NormalizeColumnsNote(sample->columns, sample->names, false).empty(),
          "the sample of a small table reads every row and finds pixels");
    Check(SampleTableColumns("pixels_table", small, PixelNames()) == sample,
          "the same table and columns are not read again");
    std::vector<std::string> fewer = PixelNames();
    fewer.pop_back();
    const auto fewer_sample = SampleTableColumns("pixels_table", small, fewer);
    Check(fewer_sample && fewer_sample != sample, "other columns are read again");
    Check(SampleTableColumns("pixels_table", small, PixelNames()) == sample &&
              SampleTableColumns("pixels_table", small, fewer) == fewer_sample,
          "two Data Inputs on one dataset with other feature columns each keep their sample");
    const int many = static_cast<int>(kColumnSampleValues / 20) * 2 + 3;
    const auto large = table_of(PixelRows(many), many);
    const auto bounded = SampleTableColumns("pixels_table", large, PixelNames());
    Check(bounded && bounded->of == static_cast<size_t>(many) && bounded->rows * 20 <= kColumnSampleValues &&
              bounded->rows * 20 > kColumnSampleValues / 2,
          "a large table is read at most " + std::to_string(kColumnSampleValues) + " values, rows spread evenly: " +
              std::to_string(bounded ? bounded->rows : 0) + " rows");
    Check(SampleTableColumns("pixels_table", small, PixelNames()) != bounded,
          "a sample of another table is not served for this one");

    // A table no longer loaded leaves no sample behind: it goes at the next
    // sample of any dataset.
    std::weak_ptr<const TableColumnSample> unloaded_sample;
    {
        const auto unloaded = table_of(PixelRows(30), 30);
        unloaded_sample = SampleTableColumns("unloaded_table", unloaded, PixelNames());
    }
    Check(!unloaded_sample.expired(), "a sample stays until the next one is taken");
    (void)SampleTableColumns("pixels_table", table_of(PixelRows(30), 30), PixelNames());
    Check(unloaded_sample.expired(), "the sample of a table no longer loaded goes when the next sample is kept");

    // Half floats are read from their bits, each value exact: a subnormal
    // counts (the smallest, 2^-24); NaN, infinities and a missing value are
    // skipped.
    {
        const std::vector<double> halves = {0.5, 1.5, 2.25, -3.0};
        const double subnormal = std::ldexp(1.0, -24);
        arrow::HalfFloatBuilder builder;
        for (const double v : halves) (void)builder.Append(arrow::util::Float16(v).bits());
        (void)builder.Append(uint16_t{0x0001});  // the smallest subnormal
        (void)builder.Append(uint16_t{0x7E00});  // NaN
        (void)builder.Append(uint16_t{0x7C00});  // +infinity
        (void)builder.Append(uint16_t{0xFC00});  // -infinity
        (void)builder.AppendNull();
        std::shared_ptr<arrow::Array> array;
        (void)builder.Finish(&array);
        const auto half_table = arrow::Table::Make(arrow::schema({arrow::field("h", arrow::float16())}), {array});
        const auto half = SampleTableColumns("half_table", half_table, {"h"});
        const double mean = (0.5 + 1.5 + 2.25 - 3.0 + subnormal) / 5.0;
        Check(ArrowNumberAt(*array, 4) == subnormal, "the smallest half-float subnormal is read as 2^-24");
        Check(half && half->columns.size() == 1 && half->columns[0].count == 5.0 &&
                  std::fabs(half->columns[0].mean - mean) < 1e-12 && half->columns[0].low == -3.0 &&
                  half->columns[0].high == 2.25 && !half->columns[0].whole,
              "a half-float column is read from its bits, the subnormal counted, NaN, infinities and the missing "
              "value skipped");
    }
}

// A table on disk (Parquet): the heads of row groups spread over the file, at
// most kColumnSampleValues values; each column's range from the file's
// row-group statistics, so a rare value outside the rows read still counts.
void CheckParquetSample() {
    // 20 pixel columns, 100,000 rows in row groups of 10,000: 2,000,000
    // values, twice the sample.
    constexpr int kRows = 100000;
    const auto write = [](bool rare, const std::string& file_name) {
        std::vector<std::shared_ptr<arrow::Field>> fields;
        std::vector<std::shared_ptr<arrow::Array>> arrays;
        for (int c = 0; c < 20; ++c) {
            arrow::Int64Builder builder;
            for (int row = 0; row < kRows; ++row) {
                int64_t value = (row * 37 + c * 11) % 256;
                if (rare && c == 7 && row == 5000) value = 300;  // between the first two slices
                (void)builder.Append(value);
            }
            std::shared_ptr<arrow::Array> array;
            (void)builder.Finish(&array);
            fields.push_back(arrow::field("p" + std::to_string(c), arrow::int64()));
            arrays.push_back(array);
        }
        const auto table = arrow::Table::Make(arrow::schema(fields), arrays);
        const auto path = std::filesystem::temp_directory_path() / file_name;
        auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
        const bool written =
            parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, 10000).ok() && out->Close().ok();
        Check(written, "the Parquet sample table is written: " + path.string());
        return ParquetBackedDataset::Open(path.string(), file_name);
    };
    const auto plain = write(false, "normalize_sample_plain.parquet");
    Check(plain && plain->GetNumRowGroups() == 10, "the Parquet sample table has 10 row groups");
    const auto started = std::chrono::steady_clock::now();
    const auto sample = SampleParquetColumns("plain_on_disk", plain, PixelNames());
    std::printf("  sample of a table on disk (100,000 rows x 20 columns, 10 row groups): %.1f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
    const size_t budget_rows = kColumnSampleValues / 20;
    Check(sample && sample->of == static_cast<size_t>(kRows) && sample->rows >= budget_rows &&
              sample->rows < budget_rows + kColumnSampleSlices,
          "a table on disk is read in slices spread over it, about the sample's values: " +
              std::to_string(sample ? sample->rows : 0) + " rows");
    Check(sample && ColumnsOfOneKind(sample->columns) == ColumnsKind::Bytes &&
              NormalizeColumnsNote(sample->columns, sample->names, true).find("whole numbers from 0 to 255") !=
                  std::string::npos,
          "pixels on disk are found, and Each column on them gets the note");
    Check(SampleParquetColumns("plain_on_disk", plain, PixelNames()) == sample, "the file is not read again");
    const auto rare = write(true, "normalize_sample_rare.parquet");
    const auto rare_sample = SampleParquetColumns("rare_on_disk", rare, PixelNames());
    Check(rare_sample && rare_sample->columns[7].high == 300.0 &&
              ColumnsOfOneKind(rare_sample->columns) == ColumnsKind::Mixed,
          "a value past 255 outside the rows read is found in the statistics: the table is not pixels");
    std::vector<double> low, high;
    std::vector<uint8_t> known;
    rare->ColumnRanges({"p7", "p3"}, low, high, known);
    Check(known[0] && low[0] == 0.0 && high[0] == 300.0 && known[1] && high[1] == 255.0,
          "the columns' ranges over the whole file come from its row-group statistics");
    // Asked not to read the file (the GUI thread): a table never looked at
    // gives nothing, one looked at before gives its kept sample.
    const auto unread = write(false, "normalize_sample_unread.parquet");
    Check(SampleParquetColumns("unread_on_disk", unread, PixelNames(), false) == nullptr,
          "a table on disk not looked at yet is not read when reading is not allowed");
    Check(SampleParquetColumns("plain_on_disk", plain, PixelNames(), false) == sample,
          "a table on disk looked at before gives its kept sample without a read");
    Check(SampleParquetColumns("rare_on_disk", rare, {"p0", "no_such_column"}) == nullptr,
          "a column the file lacks: no sample");

    // Sorted rows in one row group (as most writers make a file of up to a
    // million rows): the slices cover the whole file, so the sample's mean is
    // the file's, not its first rows'.
    {
        constexpr int kSorted = 200000;
        std::vector<std::shared_ptr<arrow::Field>> fields;
        std::vector<std::shared_ptr<arrow::Array>> arrays;
        for (int c = 0; c < 20; ++c) {
            arrow::DoubleBuilder builder;
            for (int row = 0; row < kSorted; ++row) (void)builder.Append(row * 400.0 / kSorted);
            std::shared_ptr<arrow::Array> array;
            (void)builder.Finish(&array);
            fields.push_back(arrow::field("p" + std::to_string(c), arrow::float64()));
            arrays.push_back(array);
        }
        const auto table = arrow::Table::Make(arrow::schema(fields), arrays);
        const auto path = std::filesystem::temp_directory_path() / "normalize_sample_sorted.parquet";
        auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
        const bool written = parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, kSorted).ok() &&
                             out->Close().ok();
        const auto sorted = written ? ParquetBackedDataset::Open(path.string(), "sorted_on_disk") : nullptr;
        Check(sorted && sorted->GetNumRowGroups() == 1, "the sorted table is one row group");
        const auto sorted_started = std::chrono::steady_clock::now();
        const auto spread = sorted ? SampleParquetColumns("sorted_on_disk", sorted, PixelNames()) : nullptr;
        const double sorted_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sorted_started).count();
        std::printf("  sample of a sorted table on disk (200,000 rows x 20 columns, 1 row group): %.1f ms, mean %.2f\n",
                    sorted_ms, spread ? spread->columns[0].mean : 0.0);
        Check(spread && spread->rows >= kColumnSampleValues / 20 && spread->rows < kColumnSampleValues / 20 + 16 &&
                  std::abs(spread->columns[0].mean - 200.0) < 5.0 &&
                  spread->columns[19].high == 400.0 * (kSorted - 1) / kSorted,
              "the rows read are spread over the whole file: mean " +
                  std::to_string(spread ? spread->columns[0].mean : 0.0) + " (the first rows alone give 50)");
    }

    // A struct column before the pixels (two leaf columns of values in the
    // thousands): the pixels are still the columns read.
    {
        std::vector<std::shared_ptr<arrow::Field>> fields;
        std::vector<std::shared_ptr<arrow::Array>> arrays;
        const auto numbers = [](int64_t base, int64_t step) {
            arrow::Int64Builder builder;
            for (int row = 0; row < 1000; ++row) (void)builder.Append(base + step * row);
            std::shared_ptr<arrow::Array> array;
            (void)builder.Finish(&array);
            return array;
        };
        const auto inner = std::vector<std::shared_ptr<arrow::Field>>{arrow::field("a", arrow::int64()),
                                                                     arrow::field("b", arrow::int64())};
        fields.push_back(arrow::field("meta", arrow::struct_(inner)));
        arrays.push_back(arrow::StructArray::Make({numbers(1000, 7), numbers(5000, 3)}, inner).ValueOrDie());
        for (int c = 0; c < 20; ++c) {
            arrow::Int64Builder builder;
            for (int row = 0; row < 1000; ++row) (void)builder.Append((row * 37 + c * 11) % 256);
            std::shared_ptr<arrow::Array> array;
            (void)builder.Finish(&array);
            fields.push_back(arrow::field("p" + std::to_string(c), arrow::int64()));
            arrays.push_back(array);
        }
        const auto table = arrow::Table::Make(arrow::schema(fields), arrays);
        const auto path = std::filesystem::temp_directory_path() / "normalize_sample_nested.parquet";
        auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
        const bool written =
            parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, 250).ok() && out->Close().ok();
        const auto nested = written ? ParquetBackedDataset::Open(path.string(), "nested_on_disk") : nullptr;
        const auto nested_sample = nested ? SampleParquetColumns("nested_on_disk", nested, PixelNames()) : nullptr;
        Check(nested_sample && ColumnsOfOneKind(nested_sample->columns) == ColumnsKind::Bytes &&
                  nested_sample->columns[0].high <= 255.0,
              "a struct column before the features moves no feature onto its leaves");
    }
}

// A wide table on disk: 64 columns of 140,000 rows in one row group, each
// column chunk two pages of plain doubles (1.1 MB). A slice of rows unpacks
// a page of every column (36 MB) and the two pages hold the whole file
// (72 MB, past the 64 MB the sample unpacks): the sample still takes its
// slices from the whole file, so a sorted column's mean is the file's, not
// its first rows'.
void CheckWideParquetSample() {
    constexpr int kRows = 140000;
    constexpr int kColumns = 64;
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    std::vector<std::string> names;
    for (int c = 0; c < kColumns; ++c) {
        arrow::DoubleBuilder builder;
        (void)builder.Reserve(kRows);
        for (int row = 0; row < kRows; ++row)
            builder.UnsafeAppend(c == 0 ? static_cast<double>(row)
                                        : static_cast<double>((int64_t{row} * 7919 + c * 104729) % 1000003));
        std::shared_ptr<arrow::Array> array;
        (void)builder.Finish(&array);
        names.push_back("f" + std::to_string(c));
        fields.push_back(arrow::field(names.back(), arrow::float64()));
        arrays.push_back(array);
    }
    const auto path = std::filesystem::temp_directory_path() / "normalize_sample_wide.parquet";
    {
        const auto table = arrow::Table::Make(arrow::schema(fields), arrays);
        auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
        const auto properties = parquet::WriterProperties::Builder().disable_dictionary()->build();
        Check(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, kRows, properties).ok() &&
                  out->Close().ok(),
              "the wide table is written");
    }
    arrays.clear();
    {
        const auto metadata = parquet::ParquetFileReader::OpenFile(path.string())->metadata();
        int64_t bytes = 0;
        for (int c = 0; c < kColumns; ++c) bytes += metadata->RowGroup(0)->ColumnChunk(c)->total_uncompressed_size();
        Check(metadata->num_row_groups() == 1 &&
                  metadata->RowGroup(0)->ColumnChunk(0)->total_uncompressed_size() > (int64_t{1} << 20) &&
                  bytes > kColumnSampleBytes,
              "the wide table is one row group of column chunks past a page each, past the bytes a sample unpacks");
    }
    const auto wide = ParquetBackedDataset::Open(path.string(), "wide_on_disk");
    const auto started = std::chrono::steady_clock::now();
    const auto sample = wide ? SampleParquetColumns("wide_on_disk", wide, names) : nullptr;
    std::printf("  sample of a wide table on disk (140,000 rows x 64 columns, 1 row group): %.1f ms, mean %.1f\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count(),
                sample ? sample->columns[0].mean : 0.0);
    const size_t budget_rows = kColumnSampleValues / kColumns;
    Check(sample && sample->rows >= budget_rows && sample->rows < budget_rows + kColumnSampleSlices &&
              std::abs(sample->columns[0].mean - (kRows - 1) / 2.0) < 0.05 * kRows,
          "a wide table's slices are spread over the whole file: mean " +
              std::to_string(sample ? sample->columns[0].mean : 0.0) + " (its first rows alone give about 7,800)");
}

// The pages no slice is in are passed over: one row group of 100,000 rows of
// a whole-number column with every 7th row missing, in small pages (4 KB, no
// dictionary). The values read are exactly the slices' rows that are not
// missing, in order, slices starting inside a page and running over into the
// next.
void CheckSpreadPagesPassedOver() {
    constexpr int kRows = 100000;
    arrow::Int64Builder builder;
    for (int row = 0; row < kRows; ++row) (void)(row % 7 == 0 ? builder.AppendNull() : builder.Append(row));
    std::shared_ptr<arrow::Array> array;
    (void)builder.Finish(&array);
    const auto table = arrow::Table::Make(arrow::schema({arrow::field("n", arrow::int64())}), {array});
    const auto path = std::filesystem::temp_directory_path() / "normalize_sample_pages.parquet";
    {
        auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
        parquet::WriterProperties::Builder writer;
        const auto properties = writer.disable_dictionary()->data_pagesize(4096)->write_batch_size(256)->build();
        Check(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, kRows, properties).ok() &&
                  out->Close().ok(),
              "the small-page table is written");
    }
    int pages = 0;
    {
        const auto reader = parquet::ParquetFileReader::OpenFile(path.string());
        Check(reader->metadata()->num_row_groups() == 1, "the small-page table is one row group");
        const auto pager = reader->RowGroup(0)->GetColumnPageReader(0);
        while (const auto page = pager->NextPage())
            if (page->type() == parquet::PageType::DATA_PAGE || page->type() == parquet::PageType::DATA_PAGE_V2)
                ++pages;
    }
    Check(pages > 50, "the small-page table has many pages: " + std::to_string(pages));
    const auto file = ParquetBackedDataset::Open(path.string(), "pages_on_disk");
    // 4,500 rows in 3 slices: rows 0, 49,250 and 98,500 on, 1,500 each.
    std::vector<double> seen;
    const int64_t rows = file ? file->ReadSpreadValues({"n"}, 4500, 3, int64_t{1} << 30,
                                                       [&seen](size_t, double value) { seen.push_back(value); })
                              : -1;
    std::vector<double> expected;
    for (const int start : {0, 49250, 98500})
        for (int row = start; row < start + 1500; ++row)
            if (row % 7 != 0) expected.push_back(row);
    Check(rows == 4500 && seen == expected,
          "only the slices' rows are read, their missing values skipped: " + std::to_string(rows) + " rows, " +
              std::to_string(seen.size()) + " values of " + std::to_string(expected.size()));
}

// Half floats on disk (an image kept as a table of 0..1 values, two bytes
// each): read from their bits and their ranges from the statistics, a NaN
// and a missing value skipped; the table is found to be 0..1 columns.
void CheckHalfFloatParquetSample() {
    constexpr int kRows = 1000;
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (int c = 0; c < 20; ++c) {
        arrow::HalfFloatBuilder builder;
        for (int row = 0; row < kRows; ++row) {
            if (c == 3 && row == 10) (void)builder.Append(uint16_t{0x7E00});  // NaN
            else if (c == 5 && row == 20) (void)builder.AppendNull();
            else (void)builder.Append(arrow::util::Float16((row * 37 + c * 11) % 256 / 255.0).bits());
        }
        std::shared_ptr<arrow::Array> array;
        (void)builder.Finish(&array);
        fields.push_back(arrow::field("p" + std::to_string(c), arrow::float16()));
        arrays.push_back(array);
    }
    const auto table = arrow::Table::Make(arrow::schema(fields), arrays);
    const auto path = std::filesystem::temp_directory_path() / "normalize_sample_half.parquet";
    auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
    Check(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, 250).ok() && out->Close().ok(),
          "the half-float table is written");
    const auto half = ParquetBackedDataset::Open(path.string(), "half_on_disk");
    const auto sample = half ? SampleParquetColumns("half_on_disk", half, PixelNames()) : nullptr;
    double mean = 0.0;
    for (int row = 0; row < kRows; ++row)
        mean += static_cast<double>(arrow::util::Float16((row * 37) % 256 / 255.0).ToDouble()) / kRows;
    Check(sample && sample->rows == static_cast<size_t>(kRows) && sample->columns[0].count == kRows &&
              std::fabs(sample->columns[0].mean - mean) < 1e-12 && sample->columns[3].count == kRows - 1 &&
              sample->columns[5].count == kRows - 1 && ColumnsOfOneKind(sample->columns) == ColumnsKind::UnitRange,
          "half floats on disk are read from their bits, a NaN and a missing value skipped: 0..1 columns");
    std::vector<double> low, high;
    std::vector<uint8_t> known;
    if (half) half->ColumnRanges({"p0", "p3"}, low, high, known);
    Check(known.size() == 2 && known[0] && low[0] == 0.0 && high[0] == 1.0 && known[1] && high[1] == 1.0,
          "half floats' ranges come from the file's statistics");
}

// A table on disk's column ranges from its row-group statistics: unsigned
// integers, NaN values, a group where a column is empty in every row, a file
// written without statistics, and a nested schema.
void CheckColumnRanges() {
    constexpr int kRows = 400;  // four row groups of 100
    const auto write = [](const std::shared_ptr<arrow::Table>& table, const std::string& file_name,
                          bool statistics) {
        const auto path = std::filesystem::temp_directory_path() / file_name;
        auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
        parquet::WriterProperties::Builder properties;
        if (!statistics) properties.disable_statistics();
        const bool written = parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, 100,
                                                        properties.build())
                                 .ok() &&
                             out->Close().ok();
        Check(written, "the ranges table is written: " + file_name);
        return ParquetBackedDataset::Open(path.string(), file_name);
    };
    arrow::UInt8Builder small;
    arrow::UInt32Builder wide;
    arrow::UInt64Builder widest;
    arrow::DoubleBuilder with_nan, empty_group;
    for (int row = 0; row < kRows; ++row) {
        (void)small.Append(static_cast<uint8_t>(row % 251));
        (void)wide.Append(row == 7 ? 4000000000u : static_cast<uint32_t>(row));
        (void)widest.Append(row == 9 ? (uint64_t{1} << 63) + 4096 : static_cast<uint64_t>(row));
        if (row % 5 == 0) (void)with_nan.Append(std::numeric_limits<double>::quiet_NaN());
        else (void)with_nan.Append(row * 0.5);
        if (row >= 200 && row < 300) (void)empty_group.AppendNull();  // the third group: empty
        else (void)empty_group.Append(row - 150.0);
    }
    std::vector<std::shared_ptr<arrow::Array>> arrays(5);
    (void)small.Finish(&arrays[0]);
    (void)wide.Finish(&arrays[1]);
    (void)widest.Finish(&arrays[2]);
    (void)with_nan.Finish(&arrays[3]);
    (void)empty_group.Finish(&arrays[4]);
    const auto schema = arrow::schema({arrow::field("small", arrow::uint8()), arrow::field("wide", arrow::uint32()),
                                       arrow::field("widest", arrow::uint64()),
                                       arrow::field("with_nan", arrow::float64()),
                                       arrow::field("empty_group", arrow::float64())});
    const auto table = arrow::Table::Make(schema, arrays);
    const std::vector<std::string> names = {"small", "wide", "widest", "with_nan", "empty_group"};
    std::vector<double> low, high;
    std::vector<uint8_t> known;

    const auto stats = write(table, "normalize_ranges.parquet", true);
    Check(stats && stats->GetNumRowGroups() == 4, "the ranges table has four row groups");
    stats->ColumnRanges(names, low, high, known);
    Check(known[0] && low[0] == 0.0 && high[0] == 250.0, "an unsigned byte column's range");
    Check(known[1] && high[1] == 4000000000.0, "an unsigned 32-bit value past 2^31 reads as unsigned: " +
                                                   std::to_string(high[1]));
    Check(known[2] && high[2] == static_cast<double>((uint64_t{1} << 63) + 4096),
          "an unsigned 64-bit value past 2^63 reads as unsigned: " + std::to_string(high[2]));
    Check(known[3] && std::isfinite(low[3]) && high[3] == (kRows - 1) * 0.5,
          "NaN values leave the range of the other values: " + std::to_string(high[3]));
    Check(known[4] && low[4] == -150.0 && high[4] == kRows - 1 - 150.0,
          "a group where the column is empty in every row adds nothing and drops nothing");

    // Every value of a group NaN: that group has no min / max, the range is
    // not known, and the sample's own range stands.
    {
        arrow::DoubleBuilder nan_group;
        for (int row = 0; row < kRows; ++row)
            (void)nan_group.Append(row < 100 ? std::numeric_limits<double>::quiet_NaN() : row * 1.0);
        std::shared_ptr<arrow::Array> array;
        (void)nan_group.Finish(&array);
        const auto nan_file = write(arrow::Table::Make(arrow::schema({arrow::field("x", arrow::float64())}), {array}),
                                    "normalize_ranges_nan.parquet", true);
        nan_file->ColumnRanges({"x"}, low, high, known);
        Check(!known[0] || (low[0] == 100.0 && high[0] == kRows - 1.0),
              "a group of NaN values gives no wrong range: known " + std::to_string(known[0]));
    }

    const auto bare = write(table, "normalize_ranges_bare.parquet", false);
    bare->ColumnRanges(names, low, high, known);
    Check(std::none_of(known.begin(), known.end(), [](uint8_t k) { return k != 0; }),
          "a file written without statistics knows no range");
    const auto bare_sample = SampleParquetColumns("bare_ranges", bare, {"small", "wide"});
    Check(bare_sample && bare_sample->columns[0].high == 250.0 && bare_sample->columns[1].high == 4000000000.0,
          "without statistics the sample's own range stands (every row is read here)");

    // Nested: a struct column first; its leaves are not the features, and it
    // is no column of plain numbers itself.
    {
        const auto numbers = [](int64_t base) {
            arrow::Int64Builder builder;
            for (int row = 0; row < kRows; ++row) (void)builder.Append(base + row);
            std::shared_ptr<arrow::Array> array;
            (void)builder.Finish(&array);
            return array;
        };
        const auto inner = std::vector<std::shared_ptr<arrow::Field>>{arrow::field("a", arrow::int64()),
                                                                     arrow::field("b", arrow::int64())};
        const auto nested_table = arrow::Table::Make(
            arrow::schema({arrow::field("meta", arrow::struct_(inner)), arrow::field("small", arrow::uint8())}),
            {arrow::StructArray::Make({numbers(1000), numbers(9000)}, inner).ValueOrDie(), arrays[0]});
        const auto nested = write(nested_table, "normalize_ranges_nested.parquet", true);
        nested->ColumnRanges({"small", "meta", "meta.a", "a"}, low, high, known);
        Check(known[0] && high[0] == 250.0, "a column after a struct keeps its own range");
        Check(!known[1] && !known[2] && !known[3], "a struct and its leaves are not plain number columns");
        Check(nested->ReadSpreadValues({"meta"}, 10, 4, kColumnSampleBytes, [](size_t, double) {}) < 0,
              "a struct column is not read as numbers");
    }
}

// A profile of the whole table kept for it (Data Studio's Profile) is used
// in place of reading the rows while that table is loaded, and only when it
// settles the check.
void CheckProfiledColumns() {
    const auto pixels = [](int rows) {
        std::vector<std::shared_ptr<arrow::Field>> fields;
        std::vector<std::shared_ptr<arrow::Array>> arrays;
        for (int c = 0; c < 20; ++c) {
            arrow::Int64Builder builder;
            for (int row = 0; row < rows; ++row) (void)builder.Append((row * 37 + c * 11) % 256);
            std::shared_ptr<arrow::Array> array;
            (void)builder.Finish(&array);
            fields.push_back(arrow::field("p" + std::to_string(c), arrow::int64()));
            arrays.push_back(array);
        }
        return arrow::Table::Make(arrow::schema(fields), arrays);
    };
    // What a profile says: whole numbers 0..255, except p7 reaches 300 (a
    // value the rows read here never hold, so its use shows).
    const auto profile_of = [](bool integer, double top, const std::string& left_out) {
        std::vector<ProfiledColumnFacts> columns;
        for (const auto& name : PixelNames()) {
            if (name == left_out) continue;
            ProfiledColumnFacts facts;
            facts.name = name;
            facts.numeric = true;
            facts.integer = integer;
            facts.low = 0.0;
            facts.high = name == "p7" ? top * 300.0 / 255.0 : top;
            facts.mean = top / 2.0;
            facts.std = top / 4.0;
            facts.count = 600;
            columns.push_back(facts);
        }
        return columns;
    };
    // The profile's std (top / 4) is not the rows' (about 74 for 0..255).
    const auto uses_profile = [](const std::shared_ptr<const TableColumnSample>& sample, double top) {
        return sample && std::abs(sample->columns[3].std - top / 4.0) < 1e-12;
    };
    const auto table = pixels(600);
    const auto before = SampleTableColumns("profiled_table", table, PixelNames());
    Check(before && !uses_profile(before, 255.0) && ColumnsOfOneKind(before->columns) == ColumnsKind::Bytes,
          "without a profile the rows are read: pixels");
    KeepProfiledColumns("profiled_table", table, profile_of(true, 255.0, ""), 600);
    const auto profiled = SampleTableColumns("profiled_table", table, PixelNames());
    Check(uses_profile(profiled, 255.0) && profiled->of == 600 && profiled->columns[7].high == 300.0 &&
              ColumnsOfOneKind(profiled->columns) == ColumnsKind::Mixed,
          "a profile kept for the table is used in place of a sample taken before it");
    Check(profiled && std::abs(profiled->columns[3].mean - 127.5) < 1e-12 &&
              std::abs(profiled->columns[3].std - 63.75) < 1e-12,
          "its mean and std are the profile's");
    const auto reloaded = pixels(600);
    const auto other = SampleTableColumns("profiled_table", reloaded, PixelNames());
    Check(other && !uses_profile(other, 255.0) && ColumnsOfOneKind(other->columns) == ColumnsKind::Bytes,
          "a table reloaded since the profile is read, not taken from it");

    KeepProfiledColumns("partly_profiled", table, profile_of(true, 255.0, "p3"), 600);
    const auto partly = SampleTableColumns("partly_profiled", table, PixelNames());
    Check(partly && !uses_profile(partly, 255.0), "a profile without a feature column leaves the rows to be read");

    KeepProfiledColumns("decimal_profile", table, profile_of(false, 255.0, ""), 600);
    const auto decimal = SampleTableColumns("decimal_profile", table, PixelNames());
    Check(decimal && !uses_profile(decimal, 255.0),
          "decimal columns within 0..255 do not say whether they hold whole numbers: the rows are read");
    KeepProfiledColumns("unit_profile", table, profile_of(false, 0.85, ""), 600);
    const auto unit = SampleTableColumns("unit_profile", table, PixelNames());
    Check(uses_profile(unit, 0.85) && ColumnsOfOneKind(unit->columns) == ColumnsKind::UnitRange,
          "decimal columns all within 0..1 need no whole numbers: the profile is used");

    auto broken = profile_of(true, 255.0, "");
    broken[5].high = std::numeric_limits<double>::infinity();
    KeepProfiledColumns("broken_profile", table, broken, 600);
    const auto infinite = SampleTableColumns("broken_profile", table, PixelNames());
    Check(infinite && !uses_profile(infinite, 255.0), "a profile with an infinite range leaves the rows to be read");

    // On disk: the same, tied to the open file.
    const auto path = std::filesystem::temp_directory_path() / "normalize_profiled.parquet";
    auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
    const bool written = parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), out, 100).ok() &&
                         out->Close().ok();
    const auto file = written ? ParquetBackedDataset::Open(path.string(), "profiled_file") : nullptr;
    Check(file != nullptr, "the profiled table is written to disk");
    KeepProfiledColumns("profiled_file", std::shared_ptr<const void>(file), profile_of(true, 255.0, ""), 600);
    const auto on_disk = SampleParquetColumns("profiled_file", file, PixelNames());
    Check(uses_profile(on_disk, 255.0) && on_disk->columns[7].high == 300.0,
          "a profile kept for a table on disk is used in place of reading the file");

    // What the canvas's notes follow: the same profile kept again is no
    // change, other facts are; a profile of a table no longer held anywhere
    // is dropped, a change once.
    auto held = pixels(600);
    KeepProfiledColumns("generation_profile", held, profile_of(true, 255.0, ""), 600);
    const uint64_t kept = ColumnCheckSourcesGeneration();
    KeepProfiledColumns("generation_profile", held, profile_of(true, 255.0, ""), 600);
    Check(ColumnCheckSourcesGeneration() == kept, "the same profile kept again is no change");
    KeepProfiledColumns("generation_profile", held, profile_of(true, 200.0, ""), 600);
    const uint64_t other_facts = ColumnCheckSourcesGeneration();
    Check(other_facts != kept, "a profile of other facts is a change");
    held.reset();
    const uint64_t dropped = ColumnCheckSourcesGeneration();
    Check(dropped != other_facts && ColumnCheckSourcesGeneration() == dropped,
          "a profile of a table no longer held anywhere is dropped: a change, once");
}

void CheckWhatCanBeMeasured() {
    Check(NormalizeMeasureRefusal(DatasetStorageKind::InMemoryArrow, false, false).empty() &&
              NormalizeMeasureRefusal(DatasetStorageKind::DiskBackedParquet, false, false).empty() &&
              NormalizeMeasureRefusal(DatasetStorageKind::ImageCached, false, false).empty() &&
              NormalizeMeasureRefusal(DatasetStorageKind::Unknown, false, false).empty(),
          "tables and images can be measured; data not loaded yet is left to the run start");
    Check(NormalizeMeasureRefusal(DatasetStorageKind::AudioCached, false, false) == kNormalizeTrainingNotForAudio,
          "audio is not: its padding would count");
    Check(NormalizeMeasureRefusal(DatasetStorageKind::InMemoryArrow, true, false) ==
              "Normalize cannot measure this data's training rows (sequence batches of tokens): choose Statistics: "
              "Same for every channel and type the mean and std",
          "sequence batches cannot");
    Check(NormalizeMeasureRefusal(DatasetStorageKind::SparseFeatureCSR, false, false) ==
                  NormalizeCannotMeasureWords("sparse features") &&
              NormalizeMeasureRefusal(DatasetStorageKind::InMemoryArrow, false, true) ==
                  NormalizeCannotMeasureWords("sparse features"),
          "sparse features cannot");
    Check(NormalizeMeasureRefusal(DatasetStorageKind::AdapterDefined, false, false).empty(),
          "other batches: the run start reads them back or says it cannot");
}

void CheckKeptWithTheModel() {
    GraphPreprocessingConfig pre;
    pre.has_normalization = true;
    pre.norm_statistics = "training";
    pre.norm_node_id = 7;
    pre.norm_per_channel = true;
    pre.norm_channel_mean = {0.4884f, 0.455f, 0.4171f};
    pre.norm_channel_std = {0.2527f, 0.2459f, 0.2485f};
    pre.norm_channels = 3;
    pre.norm_measured = true;
    pre.norm_measured_samples = 20000;
    pre.norm_measured_total = 25000;
    pre.norm_measured_unit = "images";
    pre.norm_measured_at = "2026-12-10 14:02";
    const std::string json = NormalizationJson(pre);
    Check(!json.empty(), "measured values are kept");

    GraphPreprocessingConfig back;
    std::string error;
    Check(RestoreNormalization(json, back, &error), "read back: " + error);
    Check(back.has_normalization && back.norm_statistics == "training" && back.norm_per_channel &&
              back.norm_channel_mean == pre.norm_channel_mean && back.norm_channel_std == pre.norm_channel_std &&
              back.norm_measured_samples == 20000 && back.norm_measured_total == 25000 &&
              back.norm_measured_unit == "images" && back.norm_measured_at == "2026-12-10 14:02",
          "the same values and what they were measured on");
    Check(!RestoreNormalization("{\"statistics\":\"training\",\"mean\":[1],\"std\":[1,2]}", back, &error),
          "a damaged record is refused");
    for (const char* bad : {"{\"statistics\":\"training\",\"mean\":[1],\"std\":[0]}",
                            "{\"statistics\":\"training\",\"mean\":[1],\"std\":[-2]}",
                            "{\"statistics\":\"training\",\"per_channel\":true,\"mean\":[1,2],\"std\":[1,null]}"}) {
        GraphPreprocessingConfig refused;
        const bool restored = RestoreNormalization(bad, refused, &error);
        Check(!restored && !refused.norm_measured, std::string("a std that cannot scale is refused: ") + bad);
    }

    GraphPreprocessingConfig typed;
    typed.has_normalization = true;
    Check(NormalizationJson(typed).empty(), "typed values are not kept as measured");
    GraphPreprocessingConfig unmeasured = pre;
    unmeasured.norm_measured = false;
    Check(NormalizationJson(unmeasured).empty(), "nothing before a run measured them");

    // Run Test (a supplied file too): the model's values, never measured again.
    GraphPreprocessingConfig test;
    test.has_normalization = true;
    test.norm_statistics = "training";
    test.norm_node_id = 7;
    test.norm_per_channel = true;
    test.norm_channels = 3;
    Check(TakeTrainedNormalization(pre, test).empty() && test.norm_channel_mean == pre.norm_channel_mean &&
              test.norm_channel_std == pre.norm_channel_std && test.norm_measured,
          "the test uses the values the model trained with");
    GraphPreprocessingConfig grey = test;
    grey.norm_channels = 1;
    grey.norm_measured = false;
    grey.norm_channel_mean.clear();
    const std::string grey_refusal = TakeTrainedNormalization(pre, grey);
    Check(grey_refusal.find("trained on images with 3 channels at Normalize, but these have 1") != std::string::npos &&
              !grey.norm_measured,
          "values of another channel count are refused: " + grey_refusal);
    GraphPreprocessingConfig old_model;  // trained with typed values
    old_model.has_normalization = true;
    GraphPreprocessingConfig again = test;
    again.norm_measured = false;
    again.norm_channel_mean.clear();
    Check(TakeTrainedNormalization(old_model, again).find("train it again") != std::string::npos,
          "a model with no measured values cannot be tested from the training rows");
    GraphPreprocessingConfig plain;
    plain.has_normalization = true;
    plain.norm_mean = 0.5f;
    Check(TakeTrainedNormalization(old_model, plain).empty() && plain.norm_mean == 0.5f, "typed values stay as they are");
}

void CheckWords() {
    const auto before = BuildNormalizeRunView(nullptr, 7, true);
    Check(!before.measured && before.card ==
                                  "Not measured yet: the first run measures them before training starts (a few "
                                  "seconds per 10,000 images).",
          "before the first run: " + before.card);
    Check(BuildNormalizeRunView(nullptr, 7, false).card ==
              "Not measured yet: the first run measures them before training starts.",
          "tables: no images in the card");
    GraphPreprocessingConfig pre;
    pre.has_normalization = true;
    pre.norm_statistics = "training";
    pre.norm_node_id = 7;
    pre.norm_per_channel = true;
    pre.norm_channel_mean = {0.4884f, 0.455f, 0.4171f};
    pre.norm_channel_std = {0.2527f, 0.2459f, 0.2485f};
    pre.norm_measured = true;
    pre.norm_measured_samples = 20000;
    pre.norm_measured_total = 25000;
    pre.norm_measured_unit = "images";
    pre.norm_measured_at = "2026-12-10 14:02";
    const auto view = BuildNormalizeRunView(&pre, 7, true);
    Check(view.measured && view.rows.size() == 3 && view.rows[0][0] == "R" && view.rows[0][1] == "0.4884" &&
              view.rows[0][2] == "0.2527" && view.rows[2][0] == "B" && view.rows[2][1] == "0.4171",
          "one row per channel, four places");
    Check(view.footer == "from 20,000 training images of 25,000 \xC2\xB7 run of 2026-12-10 14:02", "footer: " + view.footer);
    Check(!BuildNormalizeRunView(&pre, 8, true).measured, "another Normalize node's values are not shown");
    pre.norm_per_channel = false;
    pre.norm_mean = 0.5f;
    pre.norm_std = 0.25f;
    const auto one = BuildNormalizeRunView(&pre, 7, true);
    Check(one.rows.size() == 1 && one.rows[0][0] == "All values" && one.rows[0][1] == "0.5000", "one value");
}

// The exported CSV scripts compare against the same measured, named columns
// and raw source rows as the Arrow trainer, including a constant column.
void DumpExportFit() {
    arrow::DoubleBuilder feature, target, constant;
    for (int i = 0; i < 31; ++i) {
        Check(feature.Append(i).ok() && target.Append((i % 9 - 4) * 0.25).ok() && constant.Append(7).ok(),
              "export fixture row");
    }
    auto schema = arrow::schema({arrow::field("feature", arrow::float64()), arrow::field("class", arrow::float64()),
                                 arrow::field("constant", arrow::float64())});
    auto table = arrow::Table::Make(schema, {feature.Finish().ValueOrDie(), target.Finish().ValueOrDie(),
                                             constant.Finish().ValueOrDie()});
    auto config = TableConfig();
    config.loss_type = gui::NodeType::MSELoss;
    config.output_size = 1;
    config.stratified = true;
    config.split_seed = 37;
    config.dataset_roles.policy.shuffle = true;
    config.dataloader_seed = 11;
    config.shuffle = true;
    auto data = std::make_shared<ArrowDataset>(table, "export_fit");
    for (const bool columns : {true, false}) {
        auto pre = config.preprocessing;
        pre.norm_per_column = columns;
        auto set = BuildArrowTrainingBatchers(config, data, "class", 3);
        std::string error;
        Check(MeasureNormalizationOnTrain(*set.train, pre, error), "measure exported fit: " + error);
        if (columns) {
            Check(pre.norm_channel_names == std::vector<std::string>({"feature", "constant"}), "CSV feature order");
        }
        const auto items = set.train->TrainSourceItems();
        Check(items && !items->empty(), "training partition");
        std::cout << "TRAIN_ROWS";
        for (auto i : *items) std::cout << ' ' << i;
        std::cout << '\n';
        ApplyNormalization(pre, *set.test);
        std::vector<size_t> indices;
        for (size_t i = 0; i < 31; ++i) indices.push_back(i);
        const auto batch = set.test->GetSourceSamples(indices);
        Check(batch && batch->data.NumElements() == 62, "normalized Arrow rows");
        const float* values = batch->data.ReadData<float>();
        std::cout << (columns ? "BY_COLUMN" : "POOLED") << std::setprecision(9);
        for (size_t i = 0; i < 62; ++i) std::cout << ' ' << values[i];
        std::cout << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--dump-export-fit") {
            DumpExportFit();
            return 0;
        }
        CheckTables();
        CheckTableInputContract();
        CheckEachColumn();
        CheckColumnsOfOneKind();
        CheckParquetSample();
        CheckWideParquetSample();
        CheckSpreadPagesPassedOver();
        CheckHalfFloatParquetSample();
        CheckColumnRanges();
        CheckProfiledColumns();
        CheckMissingAndFarValues();
        CheckWhatCanBeMeasured();
        CheckKeptWithTheModel();
        CheckWords();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "test_normalize_from_training: all checks passed\n";
    return 0;
}
