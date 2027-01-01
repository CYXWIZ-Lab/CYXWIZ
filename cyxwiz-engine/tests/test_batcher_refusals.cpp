// A batcher refuses what it cannot train on, with the reason, instead of
// returning something that trains silently wrong (TOFIX223 0.2 and 0.4):
// - a batch that cannot be built throws; it is never an empty batch, which
//   the training loop reads as the end of the epoch;
// - a class label outside the one-hot width throws; it is never an all-zero
//   target row (labels 1..K with K outputs, or -1 / +1);
// - a missing feature or label value (an empty cell, or NaN in a float
//   column) throws, naming the column; it is never trained on as 0 or class
//   0 (TOFIX223 0.3), in memory and from a Parquet file.
//
// CYXWIZ_TEST_ARRAYFIRE_BACKEND=cuda|opencl|cpu picks the device.

#include "core/arrow_dataset.h"
#include "role_transform_test_util.h"
#include "core/dataset_batcher.h"
#include "core/feature_column_gather.h"
#include "core/file_order_split.h"
#include "core/label_policy.h"
#include "core/missing_values.h"
#include "core/parquet_arrow_batcher.h"
#include "core/parquet_backed_dataset.h"
#include "computation_truth/test_device_selection.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>
#include <parquet/properties.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

std::shared_ptr<arrow::ChunkedArray> Ints(const std::vector<int64_t>& values) {
    arrow::Int64Builder builder;
    (void)builder.AppendValues(values);
    std::shared_ptr<arrow::Array> out;
    (void)builder.Finish(&out);
    return std::make_shared<arrow::ChunkedArray>(out);
}

// Doubles; a NaN becomes an empty cell when `empty_for_nan` is set.
std::shared_ptr<arrow::ChunkedArray> Doubles(const std::vector<double>& values, bool empty_for_nan) {
    arrow::DoubleBuilder builder;
    for (const double v : values) {
        if (std::isnan(v) && empty_for_nan) (void)builder.AppendNull();
        else (void)builder.Append(v);
    }
    std::shared_ptr<arrow::Array> out;
    (void)builder.Finish(&out);
    return std::make_shared<arrow::ChunkedArray>(out);
}

std::shared_ptr<arrow::ChunkedArray> Strings(const std::vector<std::string>& values) {
    arrow::StringBuilder builder;
    (void)builder.AppendValues(values);
    std::shared_ptr<arrow::Array> out;
    (void)builder.Finish(&out);
    return std::make_shared<arrow::ChunkedArray>(out);
}

// What GetNextBatch does: the error text when it throws, "" when it returns.
std::string FirstBatchError(cyxwiz::ArrowDatasetBatcher& batcher, size_t& batch_size) {
    batcher.Reset();
    try {
        batch_size = batcher.GetNextBatch().size;
        return "";
    } catch (const std::exception& e) {
        return e.what();
    }
}

}  // namespace

int main() {
    {
        bool oversized = false;
        try {
            (void)cyxwiz::TableFloatElements((std::numeric_limits<size_t>::max)(), 2);
        } catch (const std::overflow_error&) {
            oversized = true;
        }
        Check(oversized, "table row and feature products are bounded before allocation");
        using Ends = std::pair<int64_t, int64_t>;
        constexpr auto max_rows = (std::numeric_limits<int64_t>::max)();
        Check(cyxwiz::FileOrderSplitEnds(10, 0.7f, 0.f) == Ends{7, 10} &&
                  cyxwiz::FileOrderSplitEnds(16'777'219, 1.f, 0.f) == Ends{16'777'219, 16'777'219} &&
                  cyxwiz::FileOrderSplitEnds(16'777'219, 0.5f, 0.5f) == Ends{8'388'609, 16'777'218} &&
                  cyxwiz::FileOrderSplitEnds(max_rows, 1.f, 1.f) == Ends{max_rows, max_rows},
              "file-order split endpoints preserve large counts and cannot wrap");
    }
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) {
        std::cerr << "the requested device could not be activated\n";
        return 1;
    }

    // No numeric feature column: the batch cannot be built.
    {
        auto schema = arrow::schema({arrow::field("text", arrow::utf8()), arrow::field("label", arrow::int64())});
        auto table = arrow::Table::Make(schema, {Strings({"a", "b", "c"}), Ints({0, 1, 0})});
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "refusals_no_features");
        cyxwiz::ArrowDatasetBatcher batcher(dataset, "label", 2, false, 1.0f, true);
        batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        size_t size = 99;
        const std::string error = FirstBatchError(batcher, size);
        Check(!error.empty() && error.find("no numeric feature columns") != std::string::npos,
              "a table without feature columns throws with the reason (got: '" + error + "', batch size " +
                  std::to_string(size) + ")");
    }

    // Class labels against a one-hot width of 2.
    const auto run_labels = [](const std::vector<int64_t>& labels, size_t& size) {
        auto schema = arrow::schema({arrow::field("x", arrow::int64()), arrow::field("label", arrow::int64())});
        auto table = arrow::Table::Make(schema, {Ints({1, 2, 3, 4}), Ints(labels)});
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "refusals_labels");
        cyxwiz::ArrowDatasetBatcher batcher(dataset, "label", 4, false, 1.0f, true);
        batcher.SetRoleTransform(cyxwiz::test::OneHotTargets(2));
        return FirstBatchError(batcher, size);
    };
    {
        size_t size = 0;
        const std::string error = run_labels({0, 1, 1, 0}, size);
        Check(error.empty() && size == 4, "labels 0 and 1 with two outputs make a batch (" + error + ")");
    }
    {
        size_t size = 0;
        const std::string error = run_labels({1, 2, 1, 2}, size);
        Check(error.find("class label 2 is outside the model's 2 outputs") != std::string::npos,
              "labels 1..2 with two outputs are refused, naming the label (got: '" + error + "')");
    }
    {
        size_t size = 0;
        const std::string error = run_labels({-1, 1, -1, 1}, size);
        Check(error.find("class label -1") != std::string::npos,
              "labels -1 / +1 are refused (got: '" + error + "')");
    }

    // Missing values (TOFIX223 0.3).
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto missing_error = [&](const std::shared_ptr<arrow::ChunkedArray>& x,
                                   const std::shared_ptr<arrow::ChunkedArray>& label,
                                   const std::vector<std::string>& excluded) {
        auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("note", arrow::float64()),
                                     arrow::field("label", label->type())});
        auto table = arrow::Table::Make(schema, {x, Doubles({nan, 1, 2, 3}, true), label});
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "refusals_missing");
        cyxwiz::ArrowDatasetBatcher batcher(dataset, "label", 4, false, 1.0f, true);
        batcher.SetRoleTransform(cyxwiz::test::Excluding(cyxwiz::test::ClassIndexTargets(), excluded));
        size_t size = 0;
        return FirstBatchError(batcher, size);
    };
    {
        const std::string error = missing_error(Doubles({1, nan, 3, 4}, true), Ints({0, 1, 0, 1}), {"note"});
        Check(error.find("missing values") != std::string::npos && error.find("'x' 1 row") != std::string::npos,
              "an empty feature cell is refused, naming the column (got: '" + error + "')");
    }
    {
        const std::string error = missing_error(Doubles({1, nan, 3, 4}, false), Ints({0, 1, 0, 1}), {"note"});
        Check(error.find("'x' 1 row") != std::string::npos, "a NaN feature value is refused (got: '" + error + "')");
    }
    {
        arrow::Int64Builder labels;
        (void)labels.AppendValues({0, 1});
        (void)labels.AppendNull();
        (void)labels.Append(1);
        std::shared_ptr<arrow::Array> label_array;
        (void)labels.Finish(&label_array);
        const std::string error = missing_error(Doubles({1, 2, 3, 4}, true),
                                                std::make_shared<arrow::ChunkedArray>(label_array), {"note"});
        Check(error.find("label 'label' 1 row") != std::string::npos && error.find("IS NOT EMPTY") != std::string::npos,
              "an empty label is refused with the Row Filter hint (got: '" + error + "')");
    }
    {
        // The refusal carries its columns as data, for the fix the Engine
        // offers: name, count, NaN among them, text or number, label or not,
        // and the rows they are out of. Columns without a missing cell are
        // not listed.
        arrow::Int64Builder labels;
        (void)labels.AppendValues({0, 1});
        (void)labels.AppendNull();
        (void)labels.Append(0);
        std::shared_ptr<arrow::Array> label_array;
        (void)labels.Finish(&label_array);
        auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("y", arrow::float64()),
                                     arrow::field("label", arrow::int64())});
        auto table = arrow::Table::Make(
            schema, {Doubles({1, nan, nan, 4}, false), Doubles({1, 2, 3, 4}, true),
                     std::make_shared<arrow::ChunkedArray>(label_array)});
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "refusals_typed");
        bool typed = false;
        try {
            cyxwiz::ArrowDatasetBatcher batcher(dataset, "label", 4, false, 1.0f, true);
            batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
            batcher.Reset();
            (void)batcher.GetNextBatch();
        } catch (const cyxwiz::MissingValuesError& e) {
            const auto& c = e.Columns();
            typed = c.size() == 2 && c[0].name == "x" && c[0].rows == 2 && c[0].nan_rows == 2 && !c[0].label &&
                    !c[0].text && c[1].name == "label" && c[1].rows == 1 && c[1].nan_rows == 0 && c[1].label &&
                    !c[1].text && e.TotalRows() == 4 && e.Source() == "ArrowDatasetBatcher";
            if (!typed)
                std::cerr << "  columns " << c.size() << ", total " << e.TotalRows() << ", source " << e.Source()
                          << "\n";
        } catch (const std::exception& e) {
            std::cerr << "  untyped: " << e.what() << "\n";
        }
        Check(typed, "the refusal is a MissingValuesError holding the columns, counts and kinds");
        const auto text = cyxwiz::CountMissingColumn("city", *Strings({"a", "b"}), false);
        Check(text.text && text.rows == 0, "a text column is counted as text");

        // The check before training counts what the batcher refuses: the same
        // columns and counts, the label last; a column a role keeps out, a
        // "__" column and a text column (not a feature) are not counted.
        auto wider = arrow::Table::Make(
            arrow::schema({arrow::field("x", arrow::float64()), arrow::field("y", arrow::float64()),
                           arrow::field("label", arrow::int64()), arrow::field("kept_out", arrow::float64()),
                           arrow::field("__partition__", arrow::float64()), arrow::field("city", arrow::utf8())}),
            {Doubles({1, nan, nan, 4}, false), Doubles({1, 2, 3, 4}, true),
             std::make_shared<arrow::ChunkedArray>(label_array), Doubles({nan, 1, 2, 3}, true),
             Doubles({nan, 0, 0, 0}, true), Strings({"a", "b", "c", "d"})});
        const auto counted = cyxwiz::CountMissingTrainingColumns(*wider, {"label"}, {"kept_out"});
        Check(counted.size() == 2 && counted[0].name == "x" && counted[0].rows == 2 && counted[0].nan_rows == 2 &&
                  counted[1].name == "label" && counted[1].label && counted[1].rows == 1,
              "the check before training counts the batcher's columns (" + std::to_string(counted.size()) + ")");
        // An empty text label counts as missing before training too (as IS NOT
        // EMPTY drops it); a text of spaces does not.
        auto text_label = arrow::Table::Make(arrow::schema({arrow::field("x", arrow::float64()),
                                                            arrow::field("label", arrow::utf8())}),
                                             {Doubles({1, 2, 3, 4}, true), Strings({"a", "", " ", "b"})});
        const auto text_counted = cyxwiz::CountMissingTrainingColumns(*text_label, {"label"}, {});
        Check(text_counted.size() == 1 && text_counted[0].name == "label" && text_counted[0].rows == 1 &&
                  text_counted[0].text,
              "an empty text label is counted as missing before training");
        // A regression target of width 2 (y, y_1): NaN in y_1 is a missing
        // target, never a feature the fix would fill.
        auto targets = arrow::Table::Make(arrow::schema({arrow::field("x", arrow::float64()),
                                                         arrow::field("y", arrow::float64()),
                                                         arrow::field("y_1", arrow::float64())}),
                                          {Doubles({1, 2, 3, 4}, true), Doubles({1, 2, 3, 4}, true),
                                           Doubles({1, nan, 3, 4}, false)});
        const auto target_counted = cyxwiz::CountMissingTrainingColumns(*targets, {"y", "y_1"}, {});
        Check(target_counted.size() == 1 && target_counted[0].name == "y_1" && target_counted[0].label,
              "a regression target's further column is counted as a label");
    }
    {
        // The only empty cell is in a column the model does not use (a role
        // the Data Input excluded): the batch builds.
        const std::string error = missing_error(Doubles({1, 2, 3, 4}, true), Ints({0, 1, 0, 1}), {"note"});
        Check(error.empty(), "an empty cell in an excluded column is not refused (got: '" + error + "')");
    }
    {
        // From a Parquet file: the file's statistics hold the empty cell.
        const auto path = std::filesystem::temp_directory_path() / "cyxwiz_refusals_missing.parquet";
        auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("label", arrow::int64())});
        auto table = arrow::Table::Make(schema, {Doubles({1, nan, 3, 4}, true), Ints({0, 1, 0, 1})});
        cyxwiz::ArrowDataset source(table, "refusals_missing_source");
        Check(source.ExportParquet(path.string()), "the Parquet fixture is written");
        auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "refusals_missing_parquet");
        Check(dataset != nullptr, "the Parquet fixture opens");
        if (dataset) {
            Check(dataset->NullCount("x") == 1 && dataset->NullCount("label") == 0,
                  "the file's statistics count the empty cell");
            cyxwiz::ParquetArrowBatcher batcher(dataset, "label", 4, false, 1.0f, true);
            batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
            std::string error;
            try {
                batcher.Reset();
                (void)batcher.GetNextBatch();
            } catch (const std::exception& e) {
                error = e.what();
            }
            Check(error.find("missing values") != std::string::npos && error.find("'x' 1 row") != std::string::npos,
                  "a Parquet file with an empty feature cell is refused (got: '" + error + "')");
        }
        dataset.reset();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    // Without Parquet statistics, a missing value must still be refused
    // before a raw gather, including sample previews and resumed epochs.
    for (const bool label_null : {false, true}) {
        const auto path = std::filesystem::temp_directory_path() /
            ("cyxwiz_nulls_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".parquet");
        const auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("label", arrow::float64())});
        const auto clean = Doubles({0, 1, 1, 0}, false), missing = Doubles({0, nan, 1, 0}, true);
        const auto table = arrow::Table::Make(schema, {label_null ? clean : missing, label_null ? missing : clean});
        auto file = arrow::io::FileOutputStream::Open(path.string());
        parquet::WriterProperties::Builder properties;
        properties.disable_statistics();
        if (!file.ok() || !parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *file, 2,
                                                       properties.build()).ok() || !(*file)->Close().ok()) {
            Check(false, "write the no-statistics Parquet fixture");
            continue;
        }
        const std::string column = label_null ? "label" : "x";
        auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "no_statistics_" + column);
        Check(dataset && dataset->NullCount(column) < 0, "fixture omits null statistics for " + column);
        if (dataset) {
            cyxwiz::ParquetArrowBatcher batcher(dataset, "label", 4, false, 1.0f, true);
            batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
            for (int operation = 0; operation < 3; ++operation) {
                bool refused = false;
                try {
                    batcher.Reset();
                    if (operation == 0) (void)batcher.GetSourceSamples({1});
                    else if (operation == 1) (void)batcher.GetNextBatch();
                    else batcher.SkipBatches(1);
                } catch (const cyxwiz::MissingValuesError& e) {
                    const auto& columns = e.Columns();
                    refused = columns.size() == 1 && columns[0].name == column && columns[0].label == label_null &&
                              columns[0].rows == 1 && columns[0].at_least;
                }
                Check(refused, "missing " + column + " without statistics, operation " + std::to_string(operation));
            }
        }
        dataset.reset();
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    // From a Parquet file, the rest of TOFIX223 0.3b (TAB-18): a uint64 feature
    // column is read (it was all zeros), and a text label the run's label
    // policy does not hold is refused, naming it (it was trained as class 0).
    const auto parquet_batcher_of = [](const std::shared_ptr<arrow::Table>& table, const std::string& file,
                                       std::shared_ptr<const cyxwiz::LabelPolicy> policy,
                                       std::shared_ptr<cyxwiz::ParquetBackedDataset>& dataset) {
        const auto path = std::filesystem::temp_directory_path() / file;
        cyxwiz::ArrowDataset source(table, file + "_source");
        Check(source.ExportParquet(path.string()), file + ": the Parquet fixture is written");
        dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), file);
        Check(dataset != nullptr, file + ": the Parquet fixture opens");
        if (!dataset) return std::unique_ptr<cyxwiz::ParquetArrowBatcher>();
        auto transform = cyxwiz::test::ClassIndexTargets();
        transform.labels = policy;
        auto batcher = std::make_unique<cyxwiz::ParquetArrowBatcher>(dataset, "label", 4, false, 1.0f, true, "", 0,
                                                                     0, cyxwiz::BatcherPhase::Train, 0.0f, 42,
                                                                     std::move(policy));
        batcher->SetRoleTransform(transform);
        return batcher;
    };
    // A supplied role gets the Train target transform before any narrowing.
    // The residuals below are smaller than one Float32 ULP at the raw value.
    {
        const auto schema = arrow::schema({arrow::field("x", arrow::int64()), arrow::field("id", arrow::int64()),
                                           arrow::field("label", arrow::int64()), arrow::field("label_1", arrow::float64())});
        constexpr int64_t large = int64_t{1} << 53;
        const auto label = std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{
            Ints({large + 1, large - 1})->chunk(0), Ints({large + 2, large})->chunk(0)});
        const auto table = arrow::Table::Make(schema, {Ints({2, 4, 6, 8}), Ints({0, 1, 2, 3}), label,
            Doubles({16777217.0, 16777216.25, 16777215.5, 16777216.0}, false)});
        const auto verify = [&](auto& batcher, const std::string& what) {
            auto role = cyxwiz::test::Normalized(cyxwiz::test::Excluding(cyxwiz::test::FloatTargets(2), {"id"}), 2, 2);
            role.target_offsets = {static_cast<double>(large), 16777216.0};
            role.target_scales = {1, 0.25};
            try {
                batcher.SetRoleTransform(role);
                batcher.Reset();
                const auto batch = batcher.GetNextBatch();
                const auto matches = [](const cyxwiz::Tensor& tensor, const std::vector<float>& expected) {
                    if (tensor.GetDataType() != cyxwiz::DataType::Float32 || tensor.NumElements() != expected.size())
                        return false;
                    const float* v = tensor.ReadData<float>();
                    return std::vector<float>(v, v + expected.size()) == expected;
                };
                Check(matches(batch.labels, {1, 4, -1, 1, 2, -2, 0, 0}) &&
                          matches(batch.data, {0, 1, 2, 3}), what + " centers both targets before Float32 conversion");
                const auto sample = batcher.GetSourceSamples({2, 0, 2});
                Check(sample && matches(sample->labels, {2, -2, 1, 4, 2, -2}),
                      what + " scales reordered and repeated source rows once");
                auto invalid = role;
                invalid.target_scales[1] = 0;
                bool refused = false;
                try {
                    batcher.SetRoleTransform(invalid);
                } catch (const std::invalid_argument&) {
                    refused = true;
                }
                const auto* active = batcher.GetRoleTransform();
                Check(refused && active && active->target_scales == role.target_scales,
                      what + " rejects an invalid scale without replacing the active role");
                auto mismatched = role;
                mismatched.excluded_columns.clear();
                mismatched.per_column = true;
                mismatched.channel_mean = {1.f};
                mismatched.channel_std = {2.f};
                bool rejected_columns = false;
                try {
                    batcher.SetRoleTransform(mismatched);
                } catch (const std::invalid_argument&) {
                    rejected_columns = true;
                }
                const auto restored = batcher.GetSourceSamples({3, 0});
                Check(rejected_columns && restored && matches(restored->data, {3, 0}) &&
                          matches(restored->labels, {0, 0, 1, 4}),
                      what + " restores the previous selection after failed role replacement");
                auto plain = cyxwiz::test::FloatTargets(2);
                batcher.SetRoleTransform(plain);
                batcher.Reset();
                const auto raw = batcher.GetNextBatch();
                Check(matches(raw.data, {2, 0, 4, 1, 6, 2, 8, 3}),
                      what + " removing normalization and exclusions restores raw features");
                for (const double scale : {1e-100, 1e100}) {
                    role.target_scales[1] = scale;
                    batcher.SetRoleTransform(role);
                    batcher.Reset();
                    std::string error;
                    try {
                        (void)batcher.GetNextBatch();
                    } catch (const std::exception& e) {
                        error = e.what();
                    }
                    Check(error.find("Float32") != std::string::npos && error.find("label_1") != std::string::npos,
                          what + " rejects a transformed target beyond Float32 range, got '" + error + "'");
                }
            } catch (const std::exception& e) {
                Check(false, what + " scaled target check threw: " + e.what());
            }
        };
        auto source = std::make_shared<cyxwiz::ArrowDataset>(table, "scaled_roles");
        for (const bool resident : {false, true}) {
            cyxwiz::ArrowDatasetBatcher batcher(source, "label", 4, false, 1.0f, true);
            batcher.SetDeviceResidentFeatures(resident);
            verify(batcher, resident ? "Arrow resident" : "Arrow gathered");
        }
        const auto file = "cyxwiz_scaled_targets_" +
                          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".parquet";
        std::shared_ptr<cyxwiz::ParquetBackedDataset> dataset;
        auto disk = parquet_batcher_of(table, file, nullptr, dataset);
        if (disk) verify(*disk, "Parquet");
        disk.reset();
        dataset.reset();
        std::error_code ec;
        std::filesystem::remove(std::filesystem::temp_directory_path() / file, ec);
    }
    // Numeric class IDs are validated before narrowing. The same four rows
    // exercise Arrow gathers, resident features, and the Parquet reader.
    const auto check_labels = [&](const std::string& name, const std::shared_ptr<arrow::ChunkedArray>& labels,
                                  const cyxwiz::RoleTransform& transform, const std::vector<int32_t>& expected,
                                  const std::string& refusal) {
        const auto schema = arrow::schema({arrow::field("x", arrow::int64()), arrow::field("label", labels->type())});
        const auto table = arrow::Table::Make(schema, {Ints({10, 20, 30, 40}), labels});
        const auto verify = [&](cyxwiz::IBatcher& batcher, const std::string& route) {
            const std::string what = name + " " + route;
            std::string error;
            try {
                batcher.SetRoleTransform(transform);
                batcher.Reset();
                const auto batch = batcher.GetNextBatch();
                if (refusal.empty()) {
                    Check(batch.size == 4 && batch.labels.Shape() == std::vector<size_t>{4} &&
                              batch.labels.GetDataType() == cyxwiz::DataType::Int32,
                          what + " returns one Int32 ID per row");
                    if (batch.labels.NumElements() == 4 && batch.labels.GetDataType() == cyxwiz::DataType::Int32) {
                        const auto* values = batch.labels.ReadData<int32_t>();
                        Check(std::vector<int32_t>(values, values + 4) == expected, what + " preserves exact IDs");
                    }
                    const auto selected = batcher.GetSourceSamples({2, 0, 2, 1});
                    Check(selected && selected->labels.NumElements() == 4, what + " returns selected rows");
                    if (selected && selected->labels.NumElements() == 4) {
                        const auto* values = selected->labels.ReadData<int32_t>();
                        Check(std::vector<int32_t>(values, values + 4) ==
                                  std::vector<int32_t>{expected[2], expected[0], expected[2], expected[1]},
                              what + " keeps repeated and reordered IDs");
                    }
                }
            } catch (const std::exception& e) {
                error = e.what();
            }
            Check(refusal.empty() ? error.empty() : error.find(refusal) != std::string::npos,
                  what + " expected '" + refusal + "', got '" + error + "'");
        };
        auto source = std::make_shared<cyxwiz::ArrowDataset>(table, name);
        for (const bool resident : {false, true}) {
            cyxwiz::ArrowDatasetBatcher batcher(source, "label", 4, false, 1.0f, true, "", 0, 0,
                                                cyxwiz::BatcherPhase::Train, 0.f, 42, false, "none", "max", 42,
                                                transform.labels);
            batcher.SetDeviceResidentFeatures(resident);
            verify(batcher, resident ? "Arrow resident" : "Arrow gathered");
        }
        std::shared_ptr<cyxwiz::ParquetBackedDataset> dataset;
        const auto file = "cyxwiz_refusals_" + name + "_" +
                          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".parquet";
        auto disk = parquet_batcher_of(table, file, transform.labels, dataset);
        if (disk) verify(*disk, "Parquet");
        disk.reset();
        dataset.reset();
        std::error_code ec;
        std::filesystem::remove(std::filesystem::temp_directory_path() / file, ec);
    };
    {
        constexpr int32_t upper = (std::numeric_limits<int32_t>::max)();
        constexpr int32_t lower = (std::numeric_limits<int32_t>::min)();
        const auto raw = cyxwiz::test::ClassIndexTargets();
        const auto chunked = std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{
            Ints({16777217, -100})->chunk(0), Ints({})->chunk(0), Ints({upper, lower})->chunk(0)});
        check_labels("exact_signed", chunked, raw, {16777217, -100, upper, lower}, "");
        check_labels("exact_double", Doubles({0, 16777217, -100, upper}, false), raw,
                     {0, 16777217, -100, upper}, "");
        check_labels("fraction", Doubles({0, 1.00000001, 1, 0}, false), raw, {}, "whole number");
        check_labels("onehot_fraction", Doubles({0, 1.00000001, 1, 0}, false),
                     cyxwiz::test::OneHotTargets(2), {}, "whole number");
        check_labels("signed_overflow", Ints({0, 1, int64_t{upper} + 1, 0}), raw, {}, "Int32 range");
        check_labels("signed_underflow", Ints({0, 1, int64_t{lower} - 1, 0}), raw, {}, "Int32 range");
        check_labels("class_nan", Doubles({0, nan, 1, 0}, false), raw, {}, "missing values");
        check_labels("onehot_size", Ints({0, 1, 1, 0}),
                     cyxwiz::test::OneHotTargets((std::numeric_limits<size_t>::max)() / 4 + 1),
                     {}, "one-hot targets exceed");
        arrow::UInt64Builder wide;
        (void)wide.AppendValues({0, 1, (std::numeric_limits<uint64_t>::max)(), 0});
        std::shared_ptr<arrow::Array> array;
        (void)wide.Finish(&array);
        check_labels("unsigned_overflow", std::make_shared<arrow::ChunkedArray>(array), raw, {}, "Int32 range");
        // Policy labels use a double vocabulary. Preserve exact large IDs
        // and reject collisions in both signed and unsigned sources.
        const auto refuses_collision = [](const arrow::ChunkedArray& column) {
            cyxwiz::LabelPass vocabulary(cyxwiz::LabelMode::ClassIndex, "label", 2);
            try {
                vocabulary.Add(column);
            } catch (const std::runtime_error& e) {
                return std::string(e.what()).find("represented exactly") != std::string::npos;
            }
            return false;
        };
        constexpr int64_t large = int64_t{1} << 53;
        Check(refuses_collision(*Ints({large, large + 1})) && refuses_collision(*Ints({-large - 1})) &&
                  refuses_collision(arrow::ChunkedArray(array)), "mapped 64-bit labels cannot silently merge");
        cyxwiz::LabelPass precise(cyxwiz::LabelMode::ClassIndex, "label", 2);
        precise.Add(*Ints({large, large + 2}));
        const auto two_ids = precise.Finish();
        Check(two_ids->ClassOf(static_cast<double>(large)) == 0 &&
                  two_ids->ClassOf(static_cast<double>(large + 2)) == 1, "exact large class IDs stay distinct");
        arrow::BooleanBuilder flags;
        for (bool value : {true, false, false, true}) (void)flags.Append(value);
        (void)flags.Finish(&array);
        check_labels("bool_class", std::make_shared<arrow::ChunkedArray>(array), raw, {1, 0, 0, 1}, "");
        // The constructors already reject raw text. Exercise the gather's
        // own refusal if an unsupported type reaches it independently.
        const int64_t row = 0;
        int32_t id = 17;
        bool refused = false;
        try {
            (void)cyxwiz::GatherClassColumn("test", "label", *Strings({"dog"}), &row, 1, 1, &id);
        } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("cannot read as a number") != std::string::npos;
        }
        Check(refused && id == 17, "unsupported class types must not silently leave an output untouched");
        auto mapped = raw;
        cyxwiz::LabelPass pass(cyxwiz::LabelMode::ClassIndex, "label", 2);
        pass.Add(*Strings({"cat", "dog"}));
        mapped.labels = pass.Finish();
        check_labels("policy", Strings({"dog", "cat", "cat", "dog"}), mapped, {1, 0, 0, 1}, "");
    }
    {
        arrow::UInt64Builder wide;
        (void)wide.AppendValues({3, 5, 7, 9});
        std::shared_ptr<arrow::Array> wide_array;
        (void)wide.Finish(&wide_array);
        auto schema = arrow::schema({arrow::field("x", arrow::uint64()), arrow::field("label", arrow::int64())});
        auto table = arrow::Table::Make(schema, {std::make_shared<arrow::ChunkedArray>(wide_array), Ints({0, 1, 0, 1})});
        std::shared_ptr<cyxwiz::ParquetBackedDataset> dataset;
        auto batcher = parquet_batcher_of(table, "cyxwiz_refusals_uint64.parquet", nullptr, dataset);
        if (batcher) {
            batcher->Reset();
            const cyxwiz::Batch batch = batcher->GetNextBatch();
            std::string got;
            if (batch.size == 4 && batch.data.Shape() == std::vector<size_t>({4, 1})) {
                const float* data = batch.data.ReadData<float>();
                for (size_t b = 0; b < 4; ++b) got += (b ? "," : "") + std::to_string(static_cast<int>(data[b]));
            }
            Check(got == "3,5,7,9", "a uint64 feature column from Parquet is read (got '" + got + "')");
        }
    }
    {
        auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("label", arrow::utf8())});
        auto table = arrow::Table::Make(schema, {Doubles({1, 2, 3, 4}, true), Strings({"cat", "dog", "bird", "cat"})});
        // The classes of Train rows cat / dog.
        cyxwiz::LabelPass pass(cyxwiz::LabelMode::ClassIndex, "label", 2);
        pass.Add(*Strings({"cat", "dog"}));
        auto policy = pass.Finish();
        std::shared_ptr<cyxwiz::ParquetBackedDataset> dataset;
        auto batcher = parquet_batcher_of(table, "cyxwiz_refusals_unknown_label.parquet", policy, dataset);
        if (batcher) {
            std::string error;
            try {
                batcher->Reset();
                (void)batcher->GetNextBatch();
            } catch (const std::exception& e) {
                error = e.what();
            }
            Check(error.find("label 'bird'") != std::string::npos && error.find("not one of the training classes") !=
                                                                         std::string::npos,
                  "a text label outside the run's classes is refused, naming it (got: '" + error + "')");
        }
    }

    // In memory, every number type and bool reaches the label as it is: a
    // uint64 class label and a bool label read in scalar mode were 0 for
    // every row (the label reader had no case for them).
    {
        arrow::UInt64Builder wide;
        (void)wide.AppendValues({0, 1, 1, 0});
        std::shared_ptr<arrow::Array> wide_array;
        (void)wide.Finish(&wide_array);
        auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("label", arrow::uint64())});
        auto table = arrow::Table::Make(schema, {Doubles({1, 2, 3, 4}, true),
                                                 std::make_shared<arrow::ChunkedArray>(wide_array)});
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "refusals_uint64_label");
        cyxwiz::ArrowDatasetBatcher batcher(dataset, "label", 4, false, 1.0f, true);
        batcher.SetRoleTransform(cyxwiz::test::OneHotTargets(2));
        batcher.Reset();
        const cyxwiz::Batch batch = batcher.GetNextBatch();
        std::string got;
        if (batch.size == 4 && batch.labels.Shape() == std::vector<size_t>({4, 2})) {
            const float* labels = batch.labels.ReadData<float>();
            for (size_t b = 0; b < 4; ++b) got += (b ? "," : "") + std::to_string(labels[b * 2 + 1] > 0.5f ? 1 : 0);
        }
        Check(got == "0,1,1,0", "a uint64 class label in memory is read (got '" + got + "')");
    }
    {
        arrow::BooleanBuilder flags;
        (void)flags.AppendValues(std::vector<bool>{true, false, true, true});
        std::shared_ptr<arrow::Array> flag_array;
        (void)flags.Finish(&flag_array);
        auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("label", arrow::boolean())});
        auto table = arrow::Table::Make(schema, {Doubles({1, 2, 3, 4}, true),
                                                 std::make_shared<arrow::ChunkedArray>(flag_array)});
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "refusals_bool_label");
        cyxwiz::ArrowDatasetBatcher batcher(dataset, "label", 4, false, 1.0f, true);
        batcher.SetRoleTransform(cyxwiz::test::FloatTargets());
        batcher.Reset();
        const cyxwiz::Batch batch = batcher.GetNextBatch();
        std::string got;
        if (batch.size == 4 && batch.labels.NumElements() == 4) {
            const float* labels = batch.labels.ReadData<float>();
            for (size_t b = 0; b < 4; ++b) got += (b ? "," : "") + std::to_string(static_cast<int>(labels[b]));
        }
        Check(got == "1,0,1,1", "a bool label read as a scalar target in memory is 0 / 1 (got '" + got + "')");
    }

    // From a Parquet file a NaN is a missing value too: the file's statistics
    // do not count it, so the batch refuses it as it is read (it trained as a
    // NaN value until the loss became NaN).
    {
        auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("label", arrow::int64())});
        auto table = arrow::Table::Make(schema, {Doubles({1, nan, 3, 4}, false), Ints({0, 1, 0, 1})});
        std::shared_ptr<cyxwiz::ParquetBackedDataset> dataset;
        auto batcher = parquet_batcher_of(table, "cyxwiz_refusals_nan.parquet", nullptr, dataset);
        if (batcher) {
            std::string error;
            try {
                batcher->Reset();
                (void)batcher->GetNextBatch();
            } catch (const std::exception& e) {
                error = e.what();
            }
            Check(error.find("missing values") != std::string::npos && error.find("'x' at least 1 row") != std::string::npos,
                  "a NaN feature value from Parquet is refused, naming the column (got: '" + error + "')");
        }
    }

    if (failures == 0) std::cout << "test_batcher_refusals: all checks passed\n";
    return failures == 0 ? 0 : 1;
}
