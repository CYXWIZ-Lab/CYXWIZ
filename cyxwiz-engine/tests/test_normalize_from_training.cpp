// Normalize from the training rows (TOFIX253 Part B, IMG-05): the values are
// measured on the Train part of the Data Split only, validation and test
// batches use the same ones, they are kept with the trained model (JSON for
// the checkpoint and .cyxmodel) and Run Test takes them from it; Properties'
// words. The images' measurement is checked in test_prepared_image_set.

#include "../src/core/arrow_dataset.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/training_batcher_setup.h"

#include <arrow/api.h>

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <set>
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

// Items read back as they are (a table batcher refuses missing values
// itself; another batcher may hand them on).
class ItemsBatcher : public IBatcher {
public:
    explicit ItemsBatcher(std::vector<float> values) : values_(std::move(values)) {}
    Batch GetNextBatch() override { return {}; }
    void Reset() override {}
    bool IsEpochComplete() const override { return true; }
    size_t GetNumBatches() const override { return 0; }
    size_t GetNumSamples() const override { return values_.size(); }
    void SetNormalization(float, float) override {}
    void SetOneHotEncoding(size_t) override {}
    void SetFlatten(bool) override {}
    std::optional<std::vector<size_t>> TrainSourceItems() const override {
        std::vector<size_t> items(values_.size());
        for (size_t i = 0; i < items.size(); ++i) items[i] = i;
        return items;
    }
    size_t SourceSampleCount() const override { return values_.size(); }
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>& indices) override {
        std::vector<float> picked;
        for (const size_t i : indices) picked.push_back(values_[i]);
        Batch batch;
        batch.data = Tensor({picked.size(), 1}, picked.data());
        batch.size = picked.size();
        return batch;
    }

private:
    std::vector<float> values_;
};

// A read that gives nothing back.
class EmptyReadBatcher : public ItemsBatcher {
public:
    EmptyReadBatcher() : ItemsBatcher({1.0f, 2.0f}) {}
    std::optional<Batch> GetSourceSamples(const std::vector<size_t>&) override { return Batch{}; }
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

    // An empty read: refused in words, the values left as they were (never NaN).
    EmptyReadBatcher empty;
    GraphPreprocessingConfig kept = config.preprocessing;
    kept.norm_mean = 0.25f;
    kept.norm_std = 0.5f;
    const bool read_nothing = MeasureNormalizationOnTrain(empty, kept, error);
    Check(!read_nothing && error == "Normalize could not read the training rows to measure them" && kept.norm_mean == 0.25f &&
              kept.norm_std == 0.5f,
          "an empty read measures nothing: " + error);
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

// The one check Compile and the run start share: which data can be measured.
void CheckWhatCanBeMeasured() {
    Check(NormalizeMeasureRefusal(DatasetStorageKind::InMemoryArrow, false, false).empty() &&
              NormalizeMeasureRefusal(DatasetStorageKind::DiskBackedParquet, false, false).empty() &&
              NormalizeMeasureRefusal(DatasetStorageKind::ImageCached, false, false).empty() &&
              NormalizeMeasureRefusal(DatasetStorageKind::AudioCached, false, false).empty() &&
              NormalizeMeasureRefusal(DatasetStorageKind::Unknown, false, false).empty(),
          "tables, images and audio can be measured; data not loaded yet is left to the run start");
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

}  // namespace

int main() {
    try {
        CheckTables();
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
