// The graph's Normalize on raw rows outside training (TOFIX134 decision
// boundary slice S2, TOFIX145 G48): NormalizeModelInput gives the values the
// table batchers give the model, for typed values and for values measured on
// the training rows; measured values survive being kept with the model
// (NormalizationJson -> RestoreNormalization); a model that kept none is
// refused; per-channel values on image-shaped inputs.

#include "../src/core/arrow_dataset.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/model_input_normalization.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/training_batcher_setup.h"

#include <arrow/api.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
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

    GraphPreprocessingConfig flat;
    flat.has_normalization = true;
    flat.norm_mean = 5.0f;
    flat.norm_std = 0.0f;
    Check(NormalizeModelInput(rows, flat, {2}).ReadData<float>()[0] == static_cast<float>(X1(1)),
          "a std of 0 leaves the rows as they are");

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
    // Without an image-shaped input, channel values do not apply: the one pair.
    image.norm_mean = 1.0f;
    image.norm_std = 2.0f;
    Check(std::fabs(NormalizeModelInput(Tensor({2, 6}, pixels.data()), image, {6}).ReadData<float>()[0] + 0.5f) < 1e-6f,
          "a flat input takes the one pair");
}

}  // namespace

int main() {
    try {
        CheckTyped();
        CheckMeasuredAndKept();
        CheckRules();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "test_model_input_normalization: all checks passed\n";
    return 0;
}
