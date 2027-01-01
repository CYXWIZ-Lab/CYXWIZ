// The graph's Normalize on raw rows outside training (TOFIX134 decision
// boundary slice S2, TOFIX145 G48): NormalizeModelInput gives the values the
// table batchers give the model, for typed values and for values measured on
// the training rows; measured values survive being kept with the model
// (NormalizationJson -> RestoreNormalization); a model that kept none is
// refused; per-channel values on image-shaped inputs. The table batchers
// name the columns they read, in order: the model's inputs.

#include "../src/core/arrow_dataset.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/model_input_normalization.h"
#include "../src/core/label_column_resolver.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/training_batcher_setup.h"
#include "computation_truth/test_device_selection.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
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

constexpr int kRows = 40;
double X1(int i) { return 0.5 * i - 3.0; }
double X2(int i) { return 100.0 + 3.0 * i; }

std::shared_ptr<ArrowDataset> Rows() {
    arrow::DoubleBuilder x1, x2;
    arrow::Int64Builder label;
    for (int i = 0; i < kRows; ++i) {
        (void)x1.Append(X1(i));
        (void)x2.Append(X2(i));
        (void)label.Append(i % 2);
    }
    std::shared_ptr<arrow::Array> a, b, c;
    (void)x1.Finish(&a);
    (void)x2.Finish(&b);
    (void)label.Finish(&c);
    auto schema = arrow::schema({arrow::field("x1", arrow::float64()), arrow::field("x2", arrow::float64()),
                                 arrow::field("label", arrow::int64())});
    return std::make_shared<ArrowDataset>(arrow::Table::Make(schema, {a, b, c}), "model_input_rows");
}

TrainingConfiguration Config() {
    TrainingConfiguration config;
    config.train_ratio = 0.6f;
    config.val_ratio = 0.2f;
    config.test_ratio = 0.2f;
    config.has_data_split = true;
    config.shuffle = false;
    config.output_size = 2;
    config.input_shape = {2};
    config.preprocessing.has_normalization = true;
    return config;
}

// Every row's raw values, in the model's feature order.
Tensor RawRows(const std::vector<size_t>& rows) {
    std::vector<float> values;
    for (const size_t r : rows) {
        values.push_back(static_cast<float>(X1(static_cast<int>(r))));
        values.push_back(static_cast<float>(X2(static_cast<int>(r))));
    }
    return Tensor({rows.size(), 2}, values.data());
}

// The helper's rows equal what `batcher` gives the model for the same rows.
void CheckParity(IBatcher& batcher, const GraphPreprocessingConfig& pre, const std::string& what) {
    std::vector<size_t> rows(kRows);
    for (int i = 0; i < kRows; ++i) rows[static_cast<size_t>(i)] = static_cast<size_t>(i);
    const auto batch = batcher.GetSourceSamples(rows);
    Check(batch && batch->data.NumElements() == rows.size() * 2, what + ": the batcher reads every row");
    const Tensor scaled = NormalizeModelInput(RawRows(rows), pre, {2});
    Check(scaled.Shape() == std::vector<size_t>({rows.size(), 2}), what + ": the shape is kept");
    const float* want = batch->data.ReadData<float>();
    const float* got = scaled.ReadData<float>();
    for (size_t i = 0; i < rows.size() * 2; ++i)
        Check(std::fabs(want[i] - got[i]) <= 1e-5f * std::max(1.0f, std::fabs(want[i])),
              what + ": value " + std::to_string(i) + " is " + std::to_string(got[i]) + ", the batcher gives " +
                  std::to_string(want[i]));
}

void CheckTyped() {
    TrainingConfiguration config = Config();
    config.preprocessing.norm_statistics = "same";
    config.preprocessing.norm_mean = 40.0f;
    config.preprocessing.norm_std = 25.0f;
    auto set = BuildArrowTrainingBatchers(config, Rows(), "label", 8);
    Check(ModelInputNormalizationRefusal(config.preprocessing).empty(), "typed values are ready");
    CheckParity(*set.train, config.preprocessing, "typed values");
    CheckParity(*set.test, config.preprocessing, "typed values, the test part");
}

// A typed std of 0 reaching the batchers (a model saved before Compile refused
// it): the Arrow and Parquet batchers and the helper scale alike.
void CheckStdZero() {
    TrainingConfiguration config = Config();
    config.preprocessing.norm_statistics = "same";
    config.preprocessing.norm_mean = 40.0f;
    config.preprocessing.norm_std = 0.0f;
    auto set = BuildArrowTrainingBatchers(config, Rows(), "label", 8);
    CheckParity(*set.train, config.preprocessing, "std 0, the Arrow batcher");
    const auto path = std::filesystem::temp_directory_path() / "cyxwiz_model_input_std_zero.parquet";
    {
        auto output = arrow::io::FileOutputStream::Open(path.string());
        Check(output.ok() && parquet::arrow::WriteTable(*Rows()->GetArrowTable(), arrow::default_memory_pool(),
                                                        *output, 8).ok(),
              "the std 0 Parquet file is written");
        (void)(*output)->Close();
    }
    {
        auto disk = BuildParquetTrainingBatchers(config, ParquetBackedDataset::Open(path.string(), "std_zero_disk"),
                                                 "label", 8);
        Check(disk.parquet_train != nullptr, "the Parquet batchers are built");
        CheckParity(*disk.parquet_train, config.preprocessing, "std 0, the Parquet batcher");
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

void CheckMeasuredAndKept() {
    TrainingConfiguration config = Config();
    config.preprocessing.norm_statistics = "training";
    Check(!ModelInputNormalizationRefusal(config.preprocessing).empty(), "not measured yet: refused");
    bool threw = false;
    try {
        (void)NormalizeModelInput(RawRows({0}), config.preprocessing, {2});
    } catch (const std::invalid_argument& e) {
        threw = std::string(e.what()) == ModelInputNormalizationRefusal(config.preprocessing);
    }
    Check(threw, "rows are not scaled with values never measured");

    auto set = BuildArrowTrainingBatchers(config, Rows(), "label", 8);
    GraphPreprocessingConfig pre = config.preprocessing;
    std::string error;
    Check(MeasureNormalizationOnTrain(*set.train, pre, error), "measured: " + error);
    for (IBatcher* batcher : {set.train, set.val, set.test}) ApplyNormalization(pre, *batcher);
    Check(ModelInputNormalizationRefusal(pre).empty(), "measured values are ready");
    CheckParity(*set.train, pre, "measured values");
    CheckParity(*set.test, pre, "measured values, the test part");

    // Kept with the model (checkpoint, .cyxmodel) and read back.
    GraphPreprocessingConfig restored;
    restored.has_normalization = true;
    restored.norm_statistics = "training";
    Check(RestoreNormalization(NormalizationJson(pre), restored, &error), "the kept values read back: " + error);
    CheckParity(*set.test, restored, "the values kept with the model");
}

void CheckRules() {
    GraphPreprocessingConfig none;
    const Tensor rows = RawRows({1, 2, 3});
    const Tensor same = NormalizeModelInput(rows, none, {2});
    Check(same.ReadData<float>()[1] == static_cast<float>(X2(1)), "no Normalize: the rows as they are");

    // A std it cannot divide by divides by 1, the mean still subtracted
    // (normalize_divisor.h): a constant feature becomes 0.
    GraphPreprocessingConfig flat;
    flat.has_normalization = true;
    flat.norm_mean = 5.0f;
    for (const float sd : {0.0f, -2.0f}) {
        flat.norm_std = sd;
        Check(NormalizeModelInput(rows, flat, {2}).ReadData<float>()[0] == static_cast<float>(X1(1)) - 5.0f,
              "a std of " + std::to_string(sd) + " divides by 1, the mean still subtracted");
    }

    // One value per channel on [H, W, C] inputs, the channel last.
    GraphPreprocessingConfig image;
    image.has_normalization = true;
    image.norm_channel_mean = {0.5f, 0.4f, 0.3f};
    image.norm_channel_std = {0.25f, 0.2f, 0.1f};
    std::vector<float> pixels(2 * 6, 0.0f);  // two images, 1 x 2 x 3
    pixels[6 + 5] = 1.0f;                     // second image, last pixel, blue
    const Tensor scaled = NormalizeModelInput(Tensor({2, 6}, pixels.data()), image, {1, 2, 3});
    const float* v = scaled.ReadData<float>();
    Check(std::fabs(v[0] + 2.0f) < 1e-6f && std::fabs(v[1] + 2.0f) < 1e-6f && std::fabs(v[2] + 3.0f) < 1e-6f &&
              std::fabs(v[3] + 2.0f) < 1e-6f && std::fabs(v[11] - 7.0f) < 1e-5f,
          "per channel: (0 - 0.5) / 0.25, (0 - 0.4) / 0.2, (1 - 0.3) / 0.1");
    // A channel whose std is 0: divided by 1, its mean still subtracted.
    image.norm_channel_std = {0.25f, 0.0f, 0.1f};
    const Tensor channel_zero = NormalizeModelInput(Tensor({2, 6}, pixels.data()), image, {1, 2, 3});
    const float* g = channel_zero.ReadData<float>();
    Check(std::fabs(g[1] + 0.4f) < 1e-6f && std::fabs(g[4] + 0.4f) < 1e-6f && std::fabs(g[0] + 2.0f) < 1e-6f,
          "per channel, a std of 0: (0 - 0.4) / 1");
    image.norm_channel_std = {0.25f, 0.2f, 0.1f};
    // Without an image-shaped input, channel values do not apply: the one pair.
    image.norm_mean = 1.0f;
    image.norm_std = 2.0f;
    Check(std::fabs(NormalizeModelInput(Tensor({2, 6}, pixels.data()), image, {6}).ReadData<float>()[0] + 0.5f) < 1e-6f,
          "a flat input takes the one pair");
}

void CheckChannelGroups() {
    GraphPreprocessingConfig image;
    image.has_normalization = true;
    image.norm_mean = 8.f;
    image.norm_std = 4.f;
    image.norm_channel_mean = {1.f, -2.f, 500.f};
    image.norm_channel_std = {2.f, 0.f};  // no complete pair for blue, so use the global pair
    for (const size_t width : {6u, 5u}) {
        std::vector<float> pixels(2 * width);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<float>(i + 10);
        const Tensor raw({2, width}, pixels.data());
        const Tensor result = NormalizeModelInput(raw, image, {1, 2, 3});
        Check(result.Shape() == raw.Shape(), "channel grouping keeps the original row shape");
        const float* got = result.ReadData<float>();
        for (size_t i = 0; i < pixels.size(); ++i) {
            const size_t channel = (i % width) % 3;
            const float expected = channel == 0 ? (pixels[i] - 1.f) / 2.f
                                 : channel == 1 ? pixels[i] + 2.f
                                                : (pixels[i] - 8.f) / 4.f;
            Check(got[i] == expected, "per-channel values restart on every row, including a partial final group");
        }
    }
    if constexpr (sizeof(size_t) > sizeof(unsigned)) {
        // A null data pointer constructs only the shape. Reject before touching the device.
        const size_t oversized = static_cast<size_t>((std::numeric_limits<unsigned>::max)()) + 1;
        for (const auto& shape : std::vector<std::vector<size_t>>{{oversized, 3}, {1, 3 * oversized}}) {
            const Tensor raw(shape, nullptr, DataType::Float32);
            bool refused = false;
            try {
                (void)NormalizeModelInput(raw, image, {1, 1, 3});
            } catch (const std::overflow_error&) {
                refused = true;
            }
            Check(refused, "row and channel repeats cannot narrow to the ArrayFire tile count");
        }
    }
}

void CheckSavedOrder() {
    GraphPreprocessingConfig trained;
    trained.has_normalization = trained.norm_measured = trained.norm_per_column = true;
    trained.norm_statistics = "training";
    trained.norm_channel_names = {"x1", "x2"};
    trained.norm_channel_mean = {1.f, 2.f};
    trained.norm_channel_std = {2.f, 4.f};
    trained.norm_measured_samples = 3;
    trained.norm_measured_total = 5;
    GraphPreprocessingConfig now;
    now.norm_channel_names = {"x2", "x1"};
    const auto reason = TakeTrainedNormalization(trained, now);
    Check(reason.find("x1") != std::string::npos && reason.find("x2") != std::string::npos && !now.norm_measured,
          "Run Test cannot relabel saved column statistics with the current graph's reordered names");
    now.norm_channel_names.clear();
    Check(TakeTrainedNormalization(trained, now).empty() && now.norm_channel_names == trained.norm_channel_names,
          "Run Test keeps the measured feature names on a graph without names");

    const auto before = NormalizationJson(now);
    for (const char* bad : {
             R"({"statistics":"training","mean":[1],"std":[2],"per_channel":true,"per":"column"})",
             R"({"statistics":"training","mean":[1],"std":[2],"per":"unknown"})",
             R"({"statistics":"training","mean":[1],"std":[2],"per_channel":"false"})",
             R"({"statistics":"training","mean":[1e-50],"std":[2]})",
             R"({"statistics":"training","mean":[1e100],"std":[2]})",
             R"({"statistics":"training","mean":[1],"std":[2],"measured_on":-1})",
             R"({"statistics":"training","mean":[1],"std":[2],"of":1.75})",
             R"({"statistics":"training","mean":[1],"std":[2],"unit":false})",
             R"({"statistics":1,"mean":[1],"std":[2]})"}) {
        std::string error;
        Check(!RestoreNormalization(bad, now, &error) && !error.empty() && NormalizationJson(now) == before,
              std::string("invalid saved values must leave the previous model intact: ") + bad);
    }
    const auto step = NormalizationStep(trained);
    Check(step.has_value(), "the model keeps a Normalize step");
    auto saved = FittedStepsToJson({*step});
    for (const auto& count : nlohmann::json::array({-1, 1.25, 0x1p64, false})) {
        saved[0]["fitted_on"] = count;
        bool rejected = false;
        try {
            (void)FittedStepsFromJson(saved);
        } catch (const std::invalid_argument& e) {
            rejected = std::string(e.what()).find("fitted_on") != std::string::npos;
        }
        Check(rejected, "a malformed fitted_on count cannot narrow before Normalize sees it");
    }
    saved[0]["fitted_on"] = (std::numeric_limits<size_t>::max)();
    Check(FittedStepsFromJson(saved).at(0).fitted_on == (std::numeric_limits<size_t>::max)(),
          "a full-width unsigned fitted_on count does not pass through a double");
    const auto bins = AudioBinStatisticsStep({{2.0}, {1.5}, 4}, "Normalize", 2);
    Check(AudioBinStatisticsOf(bins).frames == 4, "real frame count round-trips");
    for (const double count : {-1.0, 1.25, 0x1p64, (std::numeric_limits<double>::infinity)()}) {
        auto bad = *step;
        bad.state["of"] = {count};
        Check(!RestoreNormalization(bad, now) && NormalizationJson(now) == before,
              "checkpoint count must be an integer in range");
        auto audio = bins;
        audio.state["frames"] = {count};
        bool rejected = false;
        try {
            (void)AudioBinStatisticsOf(audio);
        } catch (const std::runtime_error& e) {
            rejected = std::string(e.what()).find("frames") != std::string::npos;
        }
        Check(rejected, "per-bin frame count must be an integer in range");
    }
    for (const auto* field : {"mean", "std"}) {
        auto audio = bins;
        audio.state[field] = {(std::numeric_limits<double>::infinity)()};
        bool rejected = false;
        try {
            (void)AudioBinStatisticsOf(audio);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        Check(rejected, "per-bin parameters must be finite");
    }
    auto bad = *step;
    bad.state["per_column"] = {0.5};
    Check(!RestoreNormalization(bad, now) && NormalizationJson(now) == before,
          "a fitted axis flag must be exactly zero or one");
    Check(RestoreNormalization(R"({"statistics":"training","mean":[0],"std":[1]})", now) &&
              !now.norm_per_column && now.norm_channel_names.empty() && now.norm_measured_samples == 0,
          "legacy scalar statistics without optional fields replace a named table cleanly");
}

void CheckInputContract() {
    auto refused = [](const Tensor& raw, const GraphPreprocessingConfig& pre, const std::vector<size_t>& shape) {
        try {
            (void)NormalizeModelInput(raw, pre, shape);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    GraphPreprocessingConfig pre;
    pre.has_normalization = true;
    const int32_t ids[] = {1, 2};
    Check(refused(Tensor({1, 2}, ids, DataType::Int32), pre, {2}), "raw model rows require Float32 features");
    const Tensor rows = RawRows({0, 1});
    pre.norm_mean = (std::numeric_limits<float>::infinity)();
    Check(refused(rows, pre, {2}), "a nonfinite mean cannot normalize a row");
    pre.norm_mean = 0;
    pre.norm_per_column = true;
    pre.norm_channel_mean = {1, 2};
    pre.norm_channel_std = {1, 2};
    const float values[] = {1, 2, 3, 4};
    Check(refused(Tensor({2, 1, 2}, values), pre, {2}), "each column requires matrix-shaped table rows");
    pre.norm_per_column = false;
    pre.norm_per_channel = pre.norm_measured = true;
    pre.norm_statistics = "training";
    Check(refused(rows, pre, {2}) && refused(rows, pre, {1, 1, 3}),
          "a saved channel layout cannot silently fall back to scalar normalization");
}

void CheckColumnOrder() {
    GraphPreprocessingConfig table;
    table.has_normalization = table.norm_per_column = true;
    table.norm_channel_mean = {1.f, 2.f};
    table.norm_channel_std = {2.f, 4.f};
    table.norm_channel_names = {"x1", "x2"};
    const std::vector<float> input{3.f, 10.f, 7.f, 18.f};
    const Tensor rows({2, 2}, input.data());
    const auto check_values = [&](const std::vector<std::string>& names) {
        const Tensor scaled = NormalizeModelInput(rows, table, {2}, names);
        const float* values = scaled.ReadData<float>();
        for (size_t i = 0; i < input.size(); ++i)
            Check(values[i] == static_cast<float>(i + 1), "column statistics follow the feature order");
    };
    check_values(table.norm_channel_names);
    check_values({});  // rows built directly in the model's own order
    for (const auto& names : std::vector<std::vector<std::string>>{{"x2"}, {"x2", "x1"}}) {
        bool refused = false;
        try {
            (void)NormalizeModelInput(rows, table, {2}, names);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        Check(refused, "partial and reordered column names cannot bypass the trained order");
    }
    table.norm_channel_names.clear();
    check_values({"x1", "x2"});  // a saved model without names
}

// The model's inputs by name, in training order: the columns the Arrow and
// Parquet batchers read (label, text, "__" and role-excluded columns out).
void CheckFeatureNames() {
    arrow::Int64Builder id, label;
    arrow::DoubleBuilder x1, x2;
    arrow::StringBuilder comment;
    for (int i = 0; i < 12; ++i) {
        (void)id.Append(1000 + i);
        (void)x1.Append(i);
        (void)label.Append(i % 2);
        (void)comment.Append("row");
        (void)x2.Append(2.0 * i);
    }
    std::vector<std::shared_ptr<arrow::Array>> arrays(5);
    (void)id.Finish(&arrays[0]);
    (void)x1.Finish(&arrays[1]);
    (void)label.Finish(&arrays[2]);
    (void)comment.Finish(&arrays[3]);
    (void)x2.Finish(&arrays[4]);
    auto schema = arrow::schema({arrow::field("id", arrow::int64()), arrow::field("x1", arrow::float64()),
                                 arrow::field("label", arrow::int64()), arrow::field("comment", arrow::utf8()),
                                 arrow::field("x2", arrow::float64())});
    auto table = arrow::Table::Make(schema, arrays);
    TrainingConfiguration config = Config();
    config.preprocessing.has_normalization = false;
    config.excluded_feature_columns = {"id"};
    const std::vector<std::string> want = {"x1", "x2"};
    const auto names = NumericBatchFeatureColumnNames(schema, {schema->GetFieldIndex("label")}, {},
                                                      config.excluded_feature_columns);
    Check(names == want, "the selection names x1, x2 (the id's role keeps it out)");
    auto memory = BuildArrowTrainingBatchers(config, std::make_shared<ArrowDataset>(table, "names"), "label", 4);
    Check(memory.arrow_train->FeatureColumnNames() == want && memory.arrow_test->FeatureColumnNames() == want,
          "the Arrow batcher reads x1, x2");

    const auto path = std::filesystem::temp_directory_path() / "cyxwiz_model_input_names.parquet";
    {
        auto output = arrow::io::FileOutputStream::Open(path.string());
        Check(output.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *output, 4).ok(),
              "the Parquet file is written");
        (void)(*output)->Close();
    }
    {
        auto disk = BuildParquetTrainingBatchers(config, ParquetBackedDataset::Open(path.string(), "names_disk"), "label", 4);
        Check(disk.parquet_train && disk.parquet_train->FeatureColumnNames() == want, "the Parquet batcher reads x1, x2");
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

}  // namespace

int main() {
    try {
        std::optional<cyxwiz::test::RequestedTestDevice> request;
        if (!cyxwiz::test::ReadRequestedTestDevice(request)) return 1;
        const cyxwiz::test::RequestedTestDevice cpu{cyxwiz::DeviceType::CPU, 0, "cpu"};
        if (!cyxwiz::test::ActivateTestDevice(request.value_or(cpu))) return 1;
        CheckTyped();
        CheckMeasuredAndKept();
        CheckRules();
        CheckChannelGroups();
        CheckColumnOrder();
        CheckSavedOrder();
        CheckInputContract();
        CheckStdZero();
        CheckFeatureNames();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "test_model_input_normalization: all checks passed\n";
    return 0;
}
