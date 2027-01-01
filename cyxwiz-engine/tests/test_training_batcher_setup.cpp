#include "oracle/oracle_test.h"
#include "role_transform_test_util.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/classification_decision.h"
#include "../src/core/label_column_resolver.h"
#include "../src/core/data_budget.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_training_prep.h"
#include "../src/core/label_vocabulary.h"
#include "../src/core/model_builder.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/sparse_feature_dataset.h"
#include "../src/core/test_dataset_selection.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/sample_trace_sources.h"
#include "../src/core/training_executor.h"
#include "../src/core/worker_defaults.h"

#include <functional>
#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>
#include <cyxwiz/losses/probability.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::shared_ptr<arrow::Array> FinishFloatArray(const std::vector<float>& values) {
    arrow::FloatBuilder builder;
    for (float value : values) {
        auto st = builder.Append(value);
        Check(st.ok(), st.ToString());
    }
    std::shared_ptr<arrow::Array> array;
    auto st = builder.Finish(&array);
    Check(st.ok(), st.ToString());
    return array;
}

std::shared_ptr<arrow::Array> FinishIntArray(const std::vector<int32_t>& values) {
    arrow::Int32Builder builder;
    for (int32_t value : values) {
        auto st = builder.Append(value);
        Check(st.ok(), st.ToString());
    }
    std::shared_ptr<arrow::Array> array;
    auto st = builder.Finish(&array);
    Check(st.ok(), st.ToString());
    return array;
}

std::shared_ptr<arrow::Array> FinishInt8Array(const std::vector<int8_t>& values) {
    arrow::Int8Builder builder;
    for (int8_t value : values) {
        auto st = builder.Append(value);
        Check(st.ok(), st.ToString());
    }
    std::shared_ptr<arrow::Array> array;
    auto st = builder.Finish(&array);
    Check(st.ok(), st.ToString());
    return array;
}

json LoadTrainingCoreFixture(const std::filesystem::path& executable_path) {
    const auto fixture_path = std::filesystem::absolute(executable_path)
        .parent_path() / "computation_truth_fixtures" /
        "training_core_pytorch.json";
    std::ifstream stream(fixture_path);
    Check(stream.is_open(), "unable to open PyTorch fixture: " +
          fixture_path.string());

    json fixture;
    try {
        stream >> fixture;
    } catch (const std::exception& error) {
        Check(false, "unable to parse PyTorch fixture " +
              fixture_path.string() + ": " + error.what());
    }
    Check(fixture.value("schema_version", 0) == 1,
          "unsupported PyTorch fixture schema");
    Check(fixture.at("oracle").value("name", "") == "PyTorch",
          "weighted sampler fixture must identify PyTorch as its oracle");
    return fixture;
}

std::shared_ptr<cyxwiz::ArrowDataset>
MakeWeightedSamplerDistributionDataset(const std::vector<size_t>& class_counts) {
    std::vector<float> features;
    std::vector<int32_t> labels;
    size_t total_samples = 0;
    for (size_t count : class_counts) {
        total_samples += count;
    }
    features.reserve(total_samples);
    labels.reserve(total_samples);
    for (size_t label = 0; label < class_counts.size(); ++label) {
        for (size_t row = 0; row < class_counts[label]; ++row) {
            features.push_back(static_cast<float>(features.size()));
            labels.push_back(static_cast<int32_t>(label));
        }
    }

    auto schema = arrow::schema({
        arrow::field("x", arrow::float32()),
        arrow::field("label", arrow::int32()),
    });
    auto table = arrow::Table::Make(schema, {
        FinishFloatArray(features),
        FinishIntArray(labels),
    }, static_cast<int64_t>(total_samples));
    return std::make_shared<cyxwiz::ArrowDataset>(
        table, "weighted_sampler_pytorch_distribution");
}

std::shared_ptr<cyxwiz::ArrowDataset> MakeDataset() {
    auto schema = arrow::schema({
        arrow::field("x0", arrow::float32()),
        arrow::field("x1", arrow::float32()),
        arrow::field("label", arrow::int32()),
    });
    auto table = arrow::Table::Make(schema, {
        FinishFloatArray({1.0f, 2.0f, 3.0f, 4.0f}),
        FinishFloatArray({10.0f, 20.0f, 30.0f, 40.0f}),
        FinishIntArray({0, 1, 0, 1}),
    }, 4);
    return std::make_shared<cyxwiz::ArrowDataset>(table, "batcher_setup");
}

std::shared_ptr<cyxwiz::ArrowDataset> MakeMultiGroupDataset() {
    auto schema = arrow::schema({
        arrow::field("x0", arrow::float32()),
        arrow::field("x1", arrow::float32()),
        arrow::field("label", arrow::int32()),
    });
    auto table = arrow::Table::Make(schema, {
        FinishFloatArray({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}),
        FinishFloatArray({10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f}),
        FinishIntArray({0, 1, 0, 1, 0, 1}),
    }, 6);
    return std::make_shared<cyxwiz::ArrowDataset>(table, "batcher_setup_multi");
}

std::shared_ptr<cyxwiz::ArrowDataset> MakeStratifiedDataset() {
    auto schema = arrow::schema({
        arrow::field("x0", arrow::float32()),
        arrow::field("x1", arrow::float32()),
        arrow::field("label", arrow::int32()),
    });
    auto table = arrow::Table::Make(schema, {
        FinishFloatArray({1.0f, 2.0f, 3.0f, 4.0f,
                          5.0f, 6.0f, 7.0f, 8.0f,
                          9.0f, 10.0f, 11.0f, 12.0f}),
        FinishFloatArray({10.0f, 20.0f, 30.0f, 40.0f,
                          50.0f, 60.0f, 70.0f, 80.0f,
                          90.0f, 100.0f, 110.0f, 120.0f}),
        FinishIntArray({0, 0, 0, 0, 0, 0, 0, 0,
                        1, 1, 1, 1}),
    }, 12);
    return std::make_shared<cyxwiz::ArrowDataset>(
        table, "batcher_setup_stratified");
}

std::shared_ptr<cyxwiz::ArrowDataset> MakeWideStratifiedDataset(
    int64_t rows = 64,
    size_t features = 8000) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    fields.reserve(features + 1);
    columns.reserve(features + 1);

    std::vector<float> values(static_cast<size_t>(rows), 0.0f);
    for (size_t feature = 0; feature < features; ++feature) {
        for (int64_t row = 0; row < rows; ++row) {
            values[static_cast<size_t>(row)] =
                static_cast<float>((row + static_cast<int64_t>(feature)) % 17) /
                17.0f;
        }
        fields.push_back(arrow::field(
            "x" + std::to_string(feature), arrow::float32()));
        columns.push_back(FinishFloatArray(values));
    }

    std::vector<int32_t> labels(static_cast<size_t>(rows), 0);
    for (int64_t row = 0; row < rows; ++row) {
        labels[static_cast<size_t>(row)] = row % 4 == 0 ? 1 : 0;
    }
    fields.push_back(arrow::field("label", arrow::int32()));
    columns.push_back(FinishIntArray(labels));

    auto table = arrow::Table::Make(
        arrow::schema(fields), columns, rows);
    return std::make_shared<cyxwiz::ArrowDataset>(
        table, "batcher_setup_wide_stratified");
}

std::shared_ptr<cyxwiz::ArrowDataset> MakeTimeSeriesDataset() {
    auto schema = arrow::schema({
        arrow::field("x0", arrow::float32()),
        arrow::field("x1", arrow::float32()),
        arrow::field("y", arrow::float32()),
        arrow::field("__partition__", arrow::int8()),
    });
    auto table = arrow::Table::Make(schema, {
        FinishFloatArray({1.0f, 2.0f, 3.0f, 4.0f}),
        FinishFloatArray({10.0f, 20.0f, 30.0f, 40.0f}),
        FinishFloatArray({1.5f, 2.5f, 3.5f, 4.5f}),
        FinishInt8Array({0, 0, 0, 1}),
    }, 4);
    return std::make_shared<cyxwiz::ArrowDataset>(table, "batcher_setup_ts");
}

std::shared_ptr<cyxwiz::ArrowDataset> MakeMultiStepTimeSeriesDataset() {
    auto schema = arrow::schema({
        arrow::field("x0", arrow::float32()),
        arrow::field("x1", arrow::float32()),
        arrow::field("y", arrow::float32()),
        arrow::field("y_1", arrow::float32()),
        arrow::field("y_2", arrow::float32()),
        arrow::field("__partition__", arrow::int8()),
    });
    auto table = arrow::Table::Make(schema, {
        FinishFloatArray({1.0f, 2.0f, 3.0f, 4.0f}),
        FinishFloatArray({10.0f, 20.0f, 30.0f, 40.0f}),
        FinishFloatArray({1.5f, 2.5f, 3.5f, 4.5f}),
        FinishFloatArray({2.5f, 3.5f, 4.5f, 5.5f}),
        FinishFloatArray({3.5f, 4.5f, 5.5f, 6.5f}),
        FinishInt8Array({0, 0, 0, 1}),
    }, 4);
    return std::make_shared<cyxwiz::ArrowDataset>(
        table, "batcher_setup_ts_multistep");
}

std::shared_ptr<cyxwiz::ArrowDataset> MakeMultiGroupTimeSeriesDataset() {
    auto schema = arrow::schema({
        arrow::field("x0", arrow::float32()),
        arrow::field("x1", arrow::float32()),
        arrow::field("y", arrow::float32()),
        arrow::field("__partition__", arrow::int8()),
    });
    auto table = arrow::Table::Make(schema, {
        FinishFloatArray({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}),
        FinishFloatArray({10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f}),
        FinishFloatArray({1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f}),
        FinishInt8Array({0, 1, 0, 1, 0, 1}),
    }, 6);
    return std::make_shared<cyxwiz::ArrowDataset>(
        table, "batcher_setup_ts_multi");
}

// Train the first three quarters of the rows, Validation the rest, in file
// order: the split's own Shuffle is off (SplitPolicy::shuffle), and so is the
// Data Loader's batch shuffle. These checks once got that cut from "no Data
// Split": such a run is now split by the seeded rule at its three shares
// (TestSplitShuffleIsItsOwnSetting), so the cut is asked for here.
cyxwiz::TrainingConfiguration MakeConfig() {
    cyxwiz::TrainingConfiguration config;
    config.output_size = 2;
    config.train_ratio = 0.75f;
    config.val_ratio = 0.25f;
    config.test_ratio = 0.0f;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = false;
    config.num_workers = 0;
    return config;
}

// As the compiler makes a graph whose loss reads the Data Input's label
// column: the run then reads its class labels through a label policy
// (TOFIX242 2.4b).
void MarkLabelColumnTarget(cyxwiz::TrainingConfiguration& config, const std::string& label) {
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    config.target.primary_column = label;
    config.target.width = 1;
}

std::shared_ptr<cyxwiz::SparseFeatureDataset> MakeSparseDataset(
    const std::string& name,
    std::vector<std::string> feature_names = {
        "alpha", "beta", "delta", "gamma"}) {
    cyxwiz::SparseFeatureDataset::Contents contents;
    contents.name = name;
    contents.num_rows = 6;
    contents.num_features = 4;
    contents.row_offsets = {0, 1, 2, 2, 3, 4, 6};
    contents.column_indices = {0, 1, 2, 3, 0, 3};
    contents.values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    contents.feature_names = std::move(feature_names);
    contents.labels = std::make_shared<arrow::ChunkedArray>(
        FinishIntArray({0, 0, 0, 0, 1, 1}));
    contents.label_name = "label";
    auto dataset = cyxwiz::SparseFeatureDataset::Create(std::move(contents));
    Check(dataset.ok(), dataset.status().ToString());
    return dataset.ValueOrDie();
}

// As the compiler makes it for a Time Series Window graph: a continuous target
// (graph_compiler.cpp TimeSeriesWindow -> TargetValueKind::Continuous). The
// config once left the target unspecified with the default cross-entropy loss,
// so the targets (1.5, 2.5, ...) were one-hot encoded at width 1 into all-zero
// rows; the batchers now refuse a class label outside the width (TOFIX223 0.4).
cyxwiz::TrainingConfiguration MakeTimeSeriesConfig() {
    auto config = MakeConfig();
    config.is_time_series = true;
    config.input_size = 2;
    config.output_size = 1;
    config.loss_type = gui::NodeType::MSELoss;
    config.target.value_kind = cyxwiz::TargetValueKind::Continuous;
    return config;
}

cyxwiz::TrainingConfiguration MakeMultiStepTimeSeriesConfig() {
    auto config = MakeTimeSeriesConfig();
    config.output_size = 3;
    config.time_series_target_width = 3;
    config.target.value_kind = cyxwiz::TargetValueKind::Continuous;
    return config;
}

cyxwiz::TrainingConfiguration MakeTrainingLoopConfig(
    const std::filesystem::path& checkpoint_dir) {
    auto config = MakeConfig();
    // Four of the six rows train and two validate, in memory (the shared
    // split rule) and on disk (whole row groups of two) alike.
    config.train_ratio = 2.0f / 3.0f;
    config.val_ratio = 1.0f / 3.0f;
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 2;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::Adam;
    config.learning_rate = 0.001f;
    config.batch_size = 2;
    config.epochs = 1;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.checkpoint_dir = checkpoint_dir.string();

    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 2;
    config.layers.push_back(dense);
    return config;
}

void CheckFeatureAndLabelShapes(const cyxwiz::Batch& batch,
                                size_t batch_rows,
                                size_t feature_width,
                                size_t label_width,
                                const std::string& label) {
    Check(batch.IsValid(), label + " batch should be valid");
    Check(batch.data.Shape().size() == 2, label + " feature tensor should be 2D");
    Check(batch.data.Shape()[0] == batch_rows, label + " batch dimension should match");
    Check(batch.data.Shape()[1] == feature_width, label + " feature width should match");
    // label_width 0: class-index targets, int32 [N] (Cross Entropy, owner Q15).
    if (label_width == 0) {
        Check(batch.labels.Shape() == std::vector<size_t>{batch_rows} &&
                  batch.labels.GetDataType() == cyxwiz::DataType::Int32,
              label + " labels should be int class indices, one per row");
        return;
    }
    Check(batch.labels.Shape().size() == 2, label + " label tensor should be 2D");
    Check(batch.labels.Shape()[0] == batch_rows, label + " label rows should match");
    Check(batch.labels.Shape()[1] == label_width, label + " label width should match");
}

void CheckSparseFeatureAndLabelShapes(const cyxwiz::Batch& batch,
                                      size_t batch_rows,
                                      size_t feature_width,
                                      size_t label_width,
                                      const std::string& label) {
    Check(batch.IsValid() && batch.HasSparseFeatures(),
          label + " batch should contain typed sparse features");
    Check(batch.data.Shape().empty(),
          label + " batch must not allocate a dense feature Tensor");
    Check(batch.sparse_features->rows == batch_rows,
          label + " sparse batch dimension should match");
    Check(batch.sparse_features->columns == feature_width,
          label + " sparse feature width should match");
    // label_width 0: class-index targets, int32 [N] (Cross Entropy, owner Q15).
    if (label_width == 0) {
        Check(batch.labels.Shape() == std::vector<size_t>{batch_rows} &&
                  batch.labels.GetDataType() == cyxwiz::DataType::Int32,
              label + " labels should be int class indices, one per row");
        return;
    }
    Check(batch.labels.Shape().size() == 2,
          label + " label tensor should be 2D");
    Check(batch.labels.Shape()[0] == batch_rows,
          label + " label rows should match");
    Check(batch.labels.Shape()[1] == label_width,
          label + " label width should match");
}

// The class of each row of a batch's targets: int32 class indices [N]
// (Cross Entropy and the other class-index losses, owner Q15) or one-hot rows
// [N, K].
std::vector<size_t> BatchClasses(const cyxwiz::Batch& batch, size_t num_classes, const std::string& label) {
    std::vector<size_t> classes;
    if (batch.labels.GetDataType() == cyxwiz::DataType::Int32) {
        Check(batch.labels.Shape().size() == 1, label + " class-index labels should be [N]");
        const int32_t* ids = batch.labels.Data<int32_t>();
        for (size_t row = 0; row < batch.labels.Shape()[0]; ++row) {
            Check(ids[row] >= 0 && static_cast<size_t>(ids[row]) < num_classes,
                  label + " class index should be below the class count");
            classes.push_back(static_cast<size_t>(ids[row]));
        }
        return classes;
    }
    Check(batch.labels.Shape().size() == 2, label + " labels should be one-hot 2D");
    Check(batch.labels.Shape()[1] == num_classes, label + " one-hot width should match class count");
    const float* values = batch.labels.Data<float>();
    for (size_t row = 0; row < batch.labels.Shape()[0]; ++row) {
        size_t best = 0;
        float best_value = values[row * num_classes];
        for (size_t cls = 1; cls < num_classes; ++cls) {
            const float value = values[row * num_classes + cls];
            if (value > best_value) {
                best = cls;
                best_value = value;
            }
        }
        classes.push_back(best);
    }
    return classes;
}

std::vector<size_t> CountOneHotLabels(cyxwiz::IBatcher& batcher,
                                      size_t num_classes,
                                      const std::string& label) {
    std::vector<size_t> counts(num_classes, 0);
    batcher.Reset();
    while (!batcher.IsEpochComplete()) {
        auto batch = batcher.GetNextBatch();
        if (!batch.IsValid()) break;
        for (const size_t best : BatchClasses(batch, num_classes, label)) ++counts[best];
    }
    return counts;
}

std::vector<size_t> CountScalarBinaryLabels(cyxwiz::IBatcher& batcher,
                                            const std::string& label) {
    std::vector<size_t> counts(2, 0);
    batcher.Reset();
    while (!batcher.IsEpochComplete()) {
        auto batch = batcher.GetNextBatch();
        if (!batch.IsValid()) break;
        Check(batch.labels.Shape().size() == 2,
              label + " labels should be 2D");
        Check(batch.labels.Shape()[1] == 1,
              label + " labels should be scalar [batch, 1]");
        const float* values = batch.labels.Data<float>();
        for (size_t row = 0; row < batch.labels.Shape()[0]; ++row) {
            const float value = values[row];
            Check(value == 0.0f || value == 1.0f,
                  label + " labels should contain encoded 0/1 values");
            ++counts[static_cast<size_t>(value)];
        }
    }
    return counts;
}

std::vector<size_t> CollectOneHotLabels(cyxwiz::IBatcher& batcher,
                                        size_t num_classes,
                                        const std::string& label) {
    std::vector<size_t> labels;
    batcher.Reset();
    while (!batcher.IsEpochComplete()) {
        auto batch = batcher.GetNextBatch();
        if (!batch.IsValid()) break;
        for (const size_t best : BatchClasses(batch, num_classes, label)) labels.push_back(best);
    }
    return labels;
}

void TestWeightedSamplerPyTorchDistribution(const json& fixture) {
    const auto& sampler_case =
        fixture.at("cases").at("weighted_sampler_inverse_frequency");
    Check(sampler_case.value("operation", "") ==
              "torch.utils.data.WeightedRandomSampler",
          "weighted sampler fixture should name the PyTorch operation");
    Check(sampler_case.value("sample_weight_rule", "") ==
              "inverse_class_frequency",
          "weighted sampler fixture should use inverse-frequency weights");
    Check(sampler_case.value("replacement", false),
          "weighted sampler fixture should sample with replacement");

    const auto class_counts =
        sampler_case.at("class_counts").get<std::vector<size_t>>();
    const auto expected_probabilities = sampler_case
        .at("expected_class_probabilities").get<std::vector<double>>();
    const auto pytorch_counts = sampler_case
        .at("pytorch_empirical_class_counts").get<std::vector<size_t>>();
    const size_t num_samples = sampler_case.at("num_samples").get<size_t>();
    Check(class_counts.size() == expected_probabilities.size() &&
              class_counts.size() == pytorch_counts.size(),
          "weighted sampler fixture class vectors should have equal width");

    auto config = MakeConfig();
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.has_data_split = true;
    config.shuffle = false;
    config.balance_classes = true;
    config.balance_mode = "weighted_sampler";
    config.balance_target = "max";
    config.balance_seed = sampler_case.at("seed").get<int>();
    config.prefetch_factor = 0;

    auto batchers = cyxwiz::BuildArrowTrainingBatchers(
        config,
        MakeWeightedSamplerDistributionDataset(class_counts),
        "label",
        /*batch_size=*/256);
    Check(batchers.num_train_samples == num_samples,
          "weighted sampler should preserve the PyTorch fixture epoch length");
    const auto labels = CollectOneHotLabels(
        *batchers.train, class_counts.size(),
        "PyTorch weighted sampler distribution");
    Check(labels.size() == num_samples,
          "weighted sampler should emit the configured number of draws");

    std::vector<size_t> observed_counts(class_counts.size(), 0);
    for (size_t label : labels) {
        Check(label < observed_counts.size(),
              "weighted sampler emitted an out-of-range class");
        ++observed_counts[label];
    }

    const double probability_tolerance =
        sampler_case.at("absolute_probability_tolerance").get<double>();
    const double cross_rng_tolerance =
        sampler_case.at("cross_rng_probability_tolerance").get<double>();
    for (size_t label = 0; label < observed_counts.size(); ++label) {
        const double observed_probability =
            static_cast<double>(observed_counts[label]) / num_samples;
        const double pytorch_probability =
            static_cast<double>(pytorch_counts[label]) / num_samples;
        Check(std::abs(observed_probability - expected_probabilities[label]) <=
                  probability_tolerance,
              "weighted sampler class probability should match inverse-frequency mass");
        Check(std::abs(observed_probability - pytorch_probability) <=
                  cross_rng_tolerance,
              "weighted sampler distribution should match the seeded PyTorch reference");
    }
}

void WriteParquetWithRowGroupSize(const cyxwiz::ArrowDataset& dataset,
                                  const std::string& path,
                                  int64_t row_group_size) {
    auto table = dataset.GetArrowTable();
    Check(table != nullptr, "source table should exist for row-group parquet write");
    auto output = arrow::io::FileOutputStream::Open(path);
    Check(output.ok(), output.status().ToString());
    auto status = parquet::arrow::WriteTable(*table,
                                             arrow::default_memory_pool(),
                                             *output,
                                             row_group_size);
    Check(status.ok(), status.ToString());
}

void RunModelTrainValidationSmoke(cyxwiz::IBatcher& train,
                                  cyxwiz::IBatcher& val,
                                  const cyxwiz::TrainingConfiguration& config,
                                  const std::string& label) {
    auto built = cyxwiz::BuildSequentialFromConfig(config);
    Check(built.ok(), label + " model/loss/optimizer should build");
    Check(built.model != nullptr, label + " model should exist");
    Check(built.loss != nullptr, label + " loss should exist");
    Check(built.optimizer != nullptr, label + " optimizer should exist");

    built.model->SetTraining(true);
    train.Reset();
    int train_batches = 0;
    while (!train.IsEpochComplete()) {
        auto batch = train.GetNextBatch();
        if (!batch.IsValid()) break;
        auto predictions = built.model->Forward(batch.data);
        auto loss = built.loss->Forward(predictions, batch.labels);
        Check(loss.NumElements() == 1, label + " train loss should be scalar");
        Check(std::isfinite(loss.Data<float>()[0]),
              label + " train loss should be finite");
        auto grad = built.loss->Backward(predictions, batch.labels);
        built.model->Backward(grad);
        built.model->UpdateParameters(built.optimizer.get());
        ++train_batches;
    }
    Check(train_batches == 2, label + " train pass should consume two batches");

    built.model->SetTraining(false);
    val.Reset();
    int val_batches = 0;
    while (!val.IsEpochComplete()) {
        auto batch = val.GetNextBatch();
        if (!batch.IsValid()) break;
        auto predictions = built.model->Forward(batch.data);
        auto loss = built.loss->Forward(predictions, batch.labels);
        Check(loss.NumElements() == 1, label + " validation loss should be scalar");
        Check(std::isfinite(loss.Data<float>()[0]),
              label + " validation loss should be finite");
        ++val_batches;
    }
    Check(val_batches == 1, label + " validation pass should consume one batch");
}

} // namespace

// One split rule (TOFIX178 S0-g1): the same rows land in the same partition
// in memory (AddSplitPartitionColumn) and on disk (BuildParquetRowSplit),
// stratified or not; a shuffled split draws the shares exactly; and the rows
// drawn are pinned, so a C++ library that shuffles differently (Linux, macOS)
// is caught.
void CheckOneSplitRule(const std::shared_ptr<arrow::Table>& table, const cyxwiz::ParquetBackedDataset& dataset) {
    for (const bool stratified : {true, false}) {
        const std::string kind = stratified ? "stratified" : "unstratified";
        std::string error;
        auto disk = cyxwiz::BuildParquetRowSplit(dataset, stratified ? "label" : "", {0.8, 0.1, 0.1}, true, 17, error);
        Check(disk != nullptr, kind + " shuffled row split builds: " + error);
        auto memory = cyxwiz::AddSplitPartitionColumn(
            table, cyxwiz::SplitPartitionOptions{"label", 0.8f, 0.1f, 0.1f, true, 17, stratified, "split rule test"});
        Check(memory.ok(), kind + " in-memory split: " + memory.status().ToString());
        auto column = std::static_pointer_cast<arrow::Int8Array>(
            memory.ValueOrDie()->GetColumnByName(cyxwiz::kSplitPartitionColumn)->chunk(0));
        bool same = true;
        uint64_t checksum = 0;
        for (int64_t i = 0; i < column->length(); ++i) {
            same = same && static_cast<int>(column->Value(i)) == static_cast<int>(disk->bucket[static_cast<size_t>(i)]);
            checksum = checksum * 31 + static_cast<uint64_t>(column->Value(i)) + 1;
        }
        Check(same, kind + ": memory and disk put every row in the same partition");
        Check(disk->counts == std::array<size_t, 3>{800, 100, 100}, kind + ": shares 800 / 100 / 100");
        // Pinned on Windows (MSVC), 2026-10-27; every platform must draw these rows.
        const uint64_t pinned = stratified ? 2207020142659871470ULL : 10682958903946904628ULL;
        Check(checksum == pinned,
              kind + ": the rows drawn match the pinned split (" + std::to_string(checksum) + ")");
    }
}

// Text class labels (TOFIX145): one sorted vocabulary, encoded before the
// batchers; Arrow and Parquet paths agree; unencoded text is refused.
// A table on disk splits by row (TOFIX154): 1,000 rows sorted by class
// (700 of class 0, then 300 of class 1) in 10 row groups. Row-group slicing
// put only class 1 in validation and test; the row split gives the in-memory
// split: the same rows unshuffled, the same sizes per class shuffled.
void TestParquetRowSplit(const std::filesystem::path& work_dir) {
    constexpr int kRows = 1000;
    std::vector<float> ids, noise;
    std::vector<int32_t> labels;
    for (int i = 0; i < kRows; ++i) {
        ids.push_back(static_cast<float>(i));
        noise.push_back(static_cast<float>(i % 7));
        labels.push_back(i < 700 ? 0 : 1);
    }
    auto schema = arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                                 arrow::field("label", arrow::int32())});
    auto table = arrow::Table::Make(schema, {FinishFloatArray(ids), FinishFloatArray(noise), FinishIntArray(labels)},
                                    kRows);
    cyxwiz::ArrowDataset source(table, "row_split_source");
    const auto path = work_dir / "cyxwiz_parquet_row_split.parquet";
    WriteParquetWithRowGroupSize(source, path.string(), 100);
    auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "row_split");
    Check(dataset && dataset->GetNumRowGroups() == 10, "row split fixture has 10 row groups");

    std::string error;
    // Stratified, unshuffled: each class in file order (the in-memory rows).
    auto split = cyxwiz::BuildParquetRowSplit(*dataset, "label", {0.8, 0.1, 0.1}, false, 17, error);
    Check(split != nullptr, "row split builds: " + error);
    bool ordered = true;
    for (int i = 0; i < kRows; ++i) {
        const int within = i < 700 ? i : i - 700;
        const int train = i < 700 ? 560 : 240, val = i < 700 ? 70 : 30;
        ordered = ordered && split->bucket[i] == (within < train ? 0 : within < train + val ? 1 : 2);
    }
    Check(ordered, "unshuffled, each class fills train, validation, test in file order");
    // Shuffled: CountsFor's sizes per class (floor train, floor val, the
    // rest test), drawn by the seed.
    auto shuffled = cyxwiz::BuildParquetRowSplit(*dataset, "label", {0.8, 0.1, 0.1}, true, 17, error);
    Check(shuffled != nullptr, "shuffled row split builds: " + error);
    std::array<std::array<int, 3>, 2> per_class{};
    for (int i = 0; i < kRows; ++i) ++per_class[labels[i]][shuffled->bucket[i]];
    Check(per_class[0] == std::array<int, 3>{560, 70, 70}, "class 0 splits 560 / 70 / 70");
    Check(per_class[1] == std::array<int, 3>{240, 30, 30}, "class 1 splits 240 / 30 / 30");
    Check(shuffled->counts == std::array<size_t, 3>{800, 100, 100}, "split totals 800 / 100 / 100");
    Check(shuffled->bucket != split->bucket, "a shuffled split draws other rows than file order");
    auto again = cyxwiz::BuildParquetRowSplit(*dataset, "label", {0.8, 0.1, 0.1}, true, 17, error);
    Check(again && again->bucket == shuffled->bucket, "the same seed draws the same rows");
    auto other = cyxwiz::BuildParquetRowSplit(*dataset, "label", {0.8, 0.1, 0.1}, true, 18, error);
    Check(other && other->bucket != shuffled->bucket, "another seed draws other rows");
    // Unstratified, unshuffled: the shared rule in file order, contiguous slices.
    auto plain = cyxwiz::BuildParquetRowSplit(*dataset, "", {0.8, 0.1, 0.1}, false, 17, error);
    bool contiguous = plain != nullptr;
    for (int i = 0; contiguous && i < kRows; ++i) contiguous = plain->bucket[i] == (i < 800 ? 0 : i < 900 ? 1 : 2);
    Check(contiguous, "unstratified, unshuffled: rows 0-799 train, 800-899 validation, 900-999 test");
    CheckOneSplitRule(table, *dataset);
    Check(!cyxwiz::BuildParquetRowSplit(*dataset, "missing", {0.8, 0.1, 0.1}, false, 17, error) &&
              error.find("missing") != std::string::npos,
          "a missing column is refused with its name");

    // Through the training builder: each phase serves exactly its rows.
    auto config = MakeConfig();
    config.has_data_split = true;
    config.stratified = true;
    config.train_ratio = 0.8f;
    config.val_ratio = 0.1f;
    config.test_ratio = 0.1f;
    config.split_seed = 17;  // MakeConfig leaves shuffle off: the file-order split above
    auto batchers = cyxwiz::BuildParquetTrainingBatchers(config, dataset, "label", /*batch_size=*/64);
    Check(batchers.num_train_samples == 800 && batchers.num_val_samples == 100 && batchers.num_test_samples == 100,
          "the batchers report the row split's sizes");
    std::vector<int> seen(kRows, -1);
    bool overlap = false;
    int class1_held_out = 0;
    const std::array<cyxwiz::IBatcher*, 3> phases{batchers.train, batchers.val, batchers.test};
    for (int phase = 0; phase < 3; ++phase) {
        auto* batcher = phases[phase];
        batcher->Reset();
        while (!batcher->IsEpochComplete()) {
            auto batch = batcher->GetNextBatch();
            if (!batch.IsValid()) break;
            const auto rows = batch.data.Shape()[0];
            const auto* features = batch.data.Data<float>();
            for (size_t r = 0; r < rows; ++r) {
                const int id = static_cast<int>(features[r * 2]);
                Check(id >= 0 && id < kRows, "a served row id is in range");
                overlap = overlap || seen[id] >= 0;
                seen[id] = phase;
                if (phase > 0 && id >= 700) ++class1_held_out;
                Check(static_cast<int>(split->bucket[id]) == phase, "a row is served by its own split");
            }
        }
    }
    Check(!overlap, "no row is served twice");
    Check(std::count(seen.begin(), seen.end(), -1) == 0, "every row is served once");
    Check(class1_held_out == 60, "validation and test hold 60 rows of class 1");

    const auto items = batchers.parquet_train->TrainSourceItems();
    Check(items && items->size() == 800 && std::is_sorted(items->begin(), items->end()),
          "train items stay in file order");
    for (const size_t row : *items) Check(split->bucket.at(row) == 0, "train items use the train bucket");

    // Mixed groups exercise the permutation and the in-place regression transform.
    cyxwiz::ParquetArrowBatcher mixed(dataset, "label", 127, true, 1.0f, true);
    auto transform = cyxwiz::test::FloatTargets(1);
    transform.target_offsets = {1.0f};
    transform.target_scales = {2.0f};
    mixed.SetRoleTransform(transform);
    mixed.BeginEpoch(123);
    size_t served = 0;
    while (!mixed.IsEpochComplete()) {
        const auto batch = mixed.GetNextBatch();
        Check(batch.size > 0 && batch.size == batch.row_ids.size(), "every mixed row has an id");
        const auto* features = batch.data.Data<float>();
        const auto* targets = batch.labels.Data<float>();
        for (size_t i = 0; i < batch.size; ++i) {
            const auto row = batch.row_ids[i];
            Check(features[i * 2] == static_cast<float>(row) && features[i * 2 + 1] == static_cast<float>(row % 7),
                  "mixed features match the original row");
            Check(targets[i] == (row < 700 ? -0.5f : 0.0f), "mixed labels stay attached and scale once");
        }
        served += batch.size;
    }
    Check(served == kRows, "all mixed rows served including the partial batch");

    // Rows by number (TOFIX178 6.0b, Local Debug's picked sample): each file
    // row as the batchers read it, from its own row group, with its part.
    // Repeat and reverse rows within a group, cross groups and revisit the first one.
    const std::vector<size_t> picks{5, 3, 5, 565, 650, 705, 990, 0};
    const auto picked = batchers.parquet_val->GetSourceSamples(picks);
    Check(picked && picked->size == picks.size() && picked->data.Shape()[0] == picks.size(),
          "rows on disk are picked by number");
    for (size_t i = 0; i < picks.size(); ++i) {
        const float* row = picked->data.Data<float>() + i * 2;
        Check(row[0] == static_cast<float>(picks[i]) && row[1] == static_cast<float>(picks[i] % 7) &&
                  picked->row_ids[i] == static_cast<int64_t>(picks[i]),
              "a picked row is that file row");
        std::optional<cyxwiz::BatcherPhase> part;
        for (const cyxwiz::IBatcher* batcher :
             {static_cast<cyxwiz::IBatcher*>(batchers.parquet_train.get()),
              static_cast<cyxwiz::IBatcher*>(batchers.parquet_val.get()),
              static_cast<cyxwiz::IBatcher*>(batchers.parquet_test.get())})
            if (!part) part = batcher->SourceSamplePart(picks[i]);
        Check(part && static_cast<int>(*part) == static_cast<int>(split->bucket[picks[i]]),
              "a picked row names its part of the row split");
        const cyxwiz::sample_trace::Sources parts{batchers.parquet_train.get(),
            batchers.parquet_val.get(), batchers.parquet_test.get()};
        Check(cyxwiz::sample_trace::BoundRole(parts, parts[1], picks[i]) == split->bucket[picks[i]],
              "fixed Parquet roles follow the actual row map even from the validation reader");
    }
    bool refused = false;
    try {
        batchers.parquet_val->GetSourceSamples({static_cast<size_t>(kRows)});
    } catch (const std::out_of_range&) {
        refused = true;
    }
    Check(refused, "a row past the file is refused");

    std::error_code ignored;  // the batchers above still map the file
    std::filesystem::remove(path, ignored);
}

// Class balancing on disk (TOFIX157 A3): the in-memory rules on a table
// that stays on disk. The row-split fixture's train split holds 560 rows of
// class 0 and 240 of class 1 (rows 0-559 and 700-939, unshuffled).
// The rows of one epoch, in the order served, from BeginEpoch(seed)
std::vector<int64_t> RowsOfEpoch(cyxwiz::IBatcher& batcher, uint64_t seed) {
    batcher.BeginEpoch(seed);
    std::vector<int64_t> rows;
    while (!batcher.IsEpochComplete()) {
        auto batch = batcher.GetNextBatch();
        if (!batch.IsValid()) break;
        // The pass's final batch, and only it, says so (TOFIX242 2.1c)
        Check(batch.last == batcher.IsEpochComplete(), "only an epoch's final batch is marked last");
        rows.insert(rows.end(), batch.row_ids.begin(), batch.row_ids.end());
    }
    return rows;
}

// A resumed run replays a class-balanced epoch (TOFIX242 2.1a, TAB-20): a
// fresh batcher begun at epoch 3 serves the rows and order epoch 3 of an
// uninterrupted run served. The balance draw followed a count of rebuilds.
void CheckBalancedEpochReplays(const std::string& kind, const std::function<cyxwiz::IBatcher*()>& make) {
    cyxwiz::IBatcher* run = make();
    std::vector<int64_t> third;
    for (uint64_t epoch = 1; epoch <= 3; ++epoch) third = RowsOfEpoch(*run, 9000 + epoch);
    cyxwiz::IBatcher* resumed = make();
    const auto replayed = RowsOfEpoch(*resumed, 9003);
    Check(!third.empty() && replayed == third,
          kind + ": a run resumed at epoch 3 serves epoch 3's balanced rows, in its order");
    Check(RowsOfEpoch(*resumed, 9004) != replayed, kind + ": the next epoch draws other rows");
}

// The source rows a batcher serves in one pass, ascending.
std::vector<int64_t> SourceRowsOf(cyxwiz::IBatcher* batcher) {
    std::vector<int64_t> rows;
    if (!batcher) return rows;
    batcher->Reset();
    while (!batcher->IsEpochComplete()) {
        const auto batch = batcher->GetNextBatch();
        if (!batch.IsValid()) break;
        rows.insert(rows.end(), batch.row_ids.begin(), batch.row_ids.end());
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

// The rows a partition vector gives one part (0 train, 1 validation, 2 test), ascending.
std::vector<int64_t> RowsOfPart(const std::vector<int8_t>& partitions, int8_t part) {
    std::vector<int64_t> rows;
    for (size_t row = 0; row < partitions.size(); ++row)
        if (partitions[row] == part) rows.push_back(static_cast<int64_t>(row));
    return rows;
}

// A table whose rows a column keeps together (Keep together, or the use Group)
// trains, in memory and on disk, on the same rows, no speaker in two parts;
// marks that part a speaker are refused, and a file without that column is not
// asked. Without such a column each row's part is what it was.
void TestRowsKeptTogether(const std::filesystem::path& work_dir) {
    constexpr int kRows = 400;
    std::vector<float> ids, noise;
    std::vector<int32_t> labels, who;
    std::vector<int8_t> by_row, by_speaker;
    for (int i = 0; i < kRows; ++i) {
        ids.push_back(static_cast<float>(i));
        noise.push_back(static_cast<float>(i % 7));
        labels.push_back(i % 2);
        who.push_back((i * i + i / 7) % 23);
        by_row.push_back(static_cast<int8_t>(i % 10 < 6 ? 0 : i % 10 < 8 ? 1 : 2));
        by_speaker.push_back(static_cast<int8_t>(who.back() < 15 ? 0 : who.back() < 19 ? 1 : 2));
    }
    const auto table_of = [&](const std::vector<int8_t>* marks) {
        std::vector<std::shared_ptr<arrow::Field>> fields = {arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                                                             arrow::field("label", arrow::int32()), arrow::field("who", arrow::int32())};
        std::vector<std::shared_ptr<arrow::Array>> columns = {FinishFloatArray(ids), FinishFloatArray(noise), FinishIntArray(labels), FinishIntArray(who)};
        if (marks) fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8())), columns.push_back(FinishInt8Array(*marks));
        return arrow::Table::Make(arrow::schema(fields), columns, kRows);
    };
    auto config = MakeConfig();
    config.has_data_split = true;
    config.train_ratio = 0.6f;
    config.val_ratio = config.test_ratio = 0.2f;
    config.split_seed = 17;
    config.dataset_roles.policy.shuffle = true;
    config.excluded_feature_columns = {"who"};
    const auto path = work_dir / "cyxwiz_rows_kept_together.parquet";
    const auto parts = [&](const std::shared_ptr<arrow::Table>& table, const cyxwiz::TrainingConfiguration& run) {
        const auto memory = std::make_shared<cyxwiz::ArrowDataset>(table, "kept_together");
        WriteParquetWithRowGroupSize(*memory, path.string(), 64);
        const auto disk = cyxwiz::ParquetBackedDataset::Open(path.string(), "kept_together_disk");
        Check(disk != nullptr, "the fixture opens");
        auto in_memory = cyxwiz::BuildArrowTrainingBatchers(run, memory, "label", 32);
        auto on_disk = cyxwiz::BuildParquetTrainingBatchers(run, disk, "label", 32);
        std::array<std::vector<int64_t>, 3> rows = {SourceRowsOf(in_memory.train), SourceRowsOf(in_memory.val), SourceRowsOf(in_memory.test)};
        Check(rows[0] == SourceRowsOf(on_disk.train) && rows[1] == SourceRowsOf(on_disk.val) && rows[2] == SourceRowsOf(on_disk.test),
              "the same rows in the same parts in memory and on disk");
        return rows;
    };
    const auto speakers_apart = [&](const std::array<std::vector<int64_t>, 3>& rows) {
        std::vector<int> part(23, -1);
        size_t served = 0;
        for (int p = 0; p < 3; ++p)
            for (const int64_t row : rows[p]) {
                ++served;
                int& of = part[static_cast<size_t>(who[static_cast<size_t>(row)])];
                if (of >= 0 && of != p) return false;
                of = p;
            }
        return served == static_cast<size_t>(kRows);
    };
    const auto alone = parts(table_of(nullptr), config);
    Check(!speakers_apart(alone) && alone[0].size() == 240 && alone[1].size() == 80, "without a column kept together the rows are drawn one by one");
    config.dataset_roles.policy.group_column = "who";
    const auto together = parts(table_of(nullptr), config);
    Check(speakers_apart(together) && !together[1].empty() && !together[2].empty(), "each speaker's rows are in one part, and every row is served");
    config.stratified = true;
    Check(parts(table_of(nullptr), config) == together, "Stratified has no say then");
    config.stratified = false;

    // Rows marked before the data steps.
    const auto marked = parts(table_of(&by_speaker), config);
    Check(speakers_apart(marked) && marked[0] == RowsOfPart(by_speaker, 0), "marks that keep each speaker in one part are taken");
    const auto refusal = [](const auto& run) -> std::string {
        try {
            run();
        } catch (const std::exception& e) {
            return e.what();
        }
        return {};
    };
    const std::string words = "the marks give the rows of one 'who' to two parts";
    const auto foreign = std::make_shared<cyxwiz::ArrowDataset>(table_of(&by_row), "kept_together_marked");
    WriteParquetWithRowGroupSize(*foreign, path.string(), 64);
    {
        const auto disk = cyxwiz::ParquetBackedDataset::Open(path.string(), "kept_together_marked_disk");
        const std::string in_memory = refusal([&] { cyxwiz::BuildArrowTrainingBatchers(config, foreign, "label", 32); });
        const std::string on_disk = refusal([&] { cyxwiz::BuildParquetTrainingBatchers(config, disk, "label", 32); });
        Check(in_memory.find(words) != std::string::npos && on_disk.find(words) != std::string::npos,
              "marks that part a speaker are refused: " + in_memory + " | " + on_disk);
        config.dataset_roles.policy.group_column = "left_out";
        Check(refusal([&] { cyxwiz::BuildParquetTrainingBatchers(config, disk, "label", 32); }).empty(), "a step that left the column out is no reason to stop");
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

// The split is its own setting, and never a silent fallback (TOFIX242 2.3c;
// TRN-11, TRN-12). 1,000 rows sorted by class (700 of class 0, then 300 of
// class 1), in memory and in a file of 10 row groups:
// - without a Data Split the rows are split by the seeded rule at the default
//   shares (they were cut in file order, two ways: validation was the last
//   200 rows, one class);
// - the Data Split's own Shuffle (SplitPolicy::shuffle) decides between the
//   seeded draw and the file-order cut, whatever the Data Loader's batch
//   shuffle says (the batch shuffle once decided it);
// - a split that cannot be made stops the build with the reason (it went on
//   with slices in file order);
// - a file the pipeline run marked keeps its marks, as a table in memory
//   does (the marks were ignored on disk).
void TestSplitShuffleIsItsOwnSetting(const std::filesystem::path& work_dir) {
    constexpr int kRows = 1000;
    std::vector<float> ids, noise;
    std::vector<int32_t> labels;
    std::vector<int8_t> marks;
    for (int i = 0; i < kRows; ++i) {
        ids.push_back(static_cast<float>(i));
        noise.push_back(static_cast<float>(i % 7));
        labels.push_back(i < 700 ? 0 : 1);
        // Marks no ratio rule would give: every fifth row validation, the next one test.
        marks.push_back(static_cast<int8_t>(i % 5 == 3 ? 1 : i % 5 == 4 ? 2 : 0));
    }
    const auto schema = arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                                       arrow::field("label", arrow::int32())});
    const auto table = arrow::Table::Make(
        schema, {FinishFloatArray(ids), FinishFloatArray(noise), FinishIntArray(labels)}, kRows);
    const auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "split_setting");
    const auto path = work_dir / "cyxwiz_split_setting.parquet";
    const auto marked_path = work_dir / "cyxwiz_split_setting_marked.parquet";
    WriteParquetWithRowGroupSize(*dataset, path.string(), 100);
    auto on_disk = cyxwiz::ParquetBackedDataset::Open(path.string(), "split_setting_disk");
    Check(on_disk && on_disk->GetNumRowGroups() == 10, "the split fixture has 10 row groups");

    const auto in_order = cyxwiz::AssignSplitPartitions(kRows, {}, 0.8f, 0.1f, 0.1f, false, 42);
    const auto drawn = cyxwiz::AssignSplitPartitions(kRows, {}, 0.8f, 0.1f, 0.1f, true, 42);
    const auto redrawn = cyxwiz::AssignSplitPartitions(kRows, {}, 0.8f, 0.1f, 0.1f, true, 43);
    Check(RowsOfPart(in_order, 1).front() == 800 && RowsOfPart(in_order, 2).front() == 900 && drawn != in_order &&
              redrawn != drawn,
          "the fixture's file-order cut is rows 800-899 and 900-999; the seeds draw other rows");
    {
        const auto validation = RowsOfPart(drawn, 1);
        const auto class_one =
            std::count_if(validation.begin(), validation.end(), [](int64_t row) { return row >= 700; });
        Check(validation.size() == 100 && class_one > 0 && class_one < 100,
              "the seeded draw's validation rows hold both classes of the sorted file (" +
                  std::to_string(class_one) + " of class 1)");
    }

    // Each part's rows, in memory and on disk, against the rule's own answer.
    const auto check_split = [&](const cyxwiz::TrainingConfiguration& config, const std::vector<int8_t>& expected,
                                 const std::string& what) {
        auto memory = cyxwiz::BuildArrowTrainingBatchers(config, dataset, "label", /*batch_size=*/64);
        auto disk = cyxwiz::BuildParquetTrainingBatchers(config, on_disk, "label", /*batch_size=*/64);
        const std::array<cyxwiz::IBatcher*, 3> memory_parts{memory.train, memory.val, memory.test};
        const std::array<cyxwiz::IBatcher*, 3> disk_parts{disk.train, disk.val, disk.test};
        const char* names[3] = {"train", "validation", "test"};
        for (size_t part = 0; part < 3; ++part) {
            const auto rows = RowsOfPart(expected, static_cast<int8_t>(part));
            Check(SourceRowsOf(memory_parts[part]) == rows, what + ": the " + names[part] + " rows in memory");
            Check(SourceRowsOf(disk_parts[part]) == rows, what + ": the " + names[part] + " rows on disk");
        }
    };

    // No Data Split, as the compiler leaves the configuration: the default
    // shares, the split shuffled by its seed.
    cyxwiz::TrainingConfiguration unsplit;
    unsplit.output_size = 2;
    unsplit.num_workers = 0;
    unsplit.shuffle = false;  // the batch order: it has no say in the split
    Check(!unsplit.has_data_split && unsplit.dataset_roles.policy.shuffle && unsplit.train_ratio == 0.8f &&
              unsplit.val_ratio == 0.1f && unsplit.test_ratio == 0.1f && unsplit.split_seed == 42,
          "a configuration without a Data Split: 0.8 / 0.1 / 0.1, seed 42, the split shuffled");
    check_split(unsplit, drawn, "no Data Split is the seeded split at the default shares, not the last rows");
    check_split(unsplit, drawn, "the same seed splits the same rows again");
    auto reseeded = unsplit;
    reseeded.split_seed = 43;
    check_split(reseeded, redrawn, "another split seed draws other rows");
    auto batches_shuffled = unsplit;
    batches_shuffled.shuffle = true;
    check_split(batches_shuffled, drawn, "the Data Loader's shuffle does not change the split");

    // A Data Split: its own Shuffle decides, not the batch shuffle.
    auto cut = unsplit;
    cut.has_data_split = true;
    cut.dataset_roles.policy.shuffle = false;
    cut.shuffle = true;
    check_split(cut, in_order, "Data Split Shuffle off with shuffled batches is the file-order cut");
    auto split_shuffled = unsplit;
    split_shuffled.has_data_split = true;
    split_shuffled.dataset_roles.policy.shuffle = true;
    split_shuffled.shuffle = false;
    check_split(split_shuffled, drawn, "Data Split Shuffle on with batches in order is the seeded draw");

    // Sparse features follow the same setting (6 rows at 4 / 1 / 1).
    {
        const float train = 2.0f / 3.0f, share = 1.0f / 6.0f;
        const auto file_order = cyxwiz::AssignSplitPartitions(6, {}, train, share, share, false, 0);
        uint32_t seed = 1;
        while (cyxwiz::AssignSplitPartitions(6, {}, train, share, share, true, seed) == file_order) ++seed;
        const auto expected = cyxwiz::AssignSplitPartitions(6, {}, train, share, share, true, seed);
        auto sparse_config = MakeConfig();
        sparse_config.has_data_split = true;
        sparse_config.train_ratio = train;
        sparse_config.val_ratio = share;
        sparse_config.test_ratio = share;
        sparse_config.split_seed = static_cast<int>(seed);
        sparse_config.dataset_roles.policy.shuffle = true;
        sparse_config.shuffle = false;
        auto drawn_sparse =
            cyxwiz::BuildSparseTrainingBatchers(sparse_config, MakeSparseDataset("sparse_split_drawn"), 2);
        Check(SourceRowsOf(drawn_sparse.train) == RowsOfPart(expected, 0) &&
                  SourceRowsOf(drawn_sparse.val) == RowsOfPart(expected, 1) &&
                  SourceRowsOf(drawn_sparse.test) == RowsOfPart(expected, 2),
              "sparse: Data Split Shuffle on with batches in order is the seeded draw");
        sparse_config.dataset_roles.policy.shuffle = false;
        sparse_config.shuffle = true;
        auto cut_sparse = cyxwiz::BuildSparseTrainingBatchers(sparse_config, MakeSparseDataset("sparse_split_cut"), 2);
        Check(SourceRowsOf(cut_sparse.train) == RowsOfPart(file_order, 0) &&
                  SourceRowsOf(cut_sparse.val) == RowsOfPart(file_order, 1) &&
                  SourceRowsOf(cut_sparse.test) == RowsOfPart(file_order, 2),
              "sparse: Data Split Shuffle off with shuffled batches is the file-order cut");
    }

    // A split that cannot be made stops the build with the reason: a
    // stratified split over a label with an empty cell.
    {
        arrow::Int32Builder with_null;
        Check(with_null.AppendValues({0, 1, 0, 1, 0}).ok() && with_null.AppendNull().ok(), "null label append");
        std::shared_ptr<arrow::Array> null_labels;
        Check(with_null.Finish(&null_labels).ok(), "null label finish");
        const auto holed = std::make_shared<cyxwiz::ArrowDataset>(
            arrow::Table::Make(schema,
                               {FinishFloatArray({1, 2, 3, 4, 5, 6}), FinishFloatArray({1, 2, 3, 4, 5, 6}), null_labels}, 6),
            "split_setting_null_label");
        auto stratified = unsplit;
        stratified.has_data_split = true;
        stratified.stratified = true;
        std::string refusal;
        try {
            (void)cyxwiz::BuildArrowTrainingBatchers(stratified, holed, "label", /*batch_size=*/2);
        } catch (const std::exception& e) {
            refusal = e.what();
        }
        Check(refusal.find("split could not be prepared") != std::string::npos &&
                  refusal.find("non-null labels") != std::string::npos,
              "a split that cannot be made fails the build with the reason, not a file-order fallback: " + refusal);
        // Through the resolved roles the reason is the build's error.
        stratified.dataset_roles.train = {"split_setting_null_label", "label", 1, true};
        stratified.dataset_roles.policy.stratified = true;
        cyxwiz::ResolvedTabularDatasets roles;
        roles.train_arrow = holed;
        const auto resolved = cyxwiz::BuildResolvedTabularTrainingBatchers(stratified, roles, /*batch_size=*/2);
        Check(!resolved.ok() && resolved.error_message.find("split could not be prepared") != std::string::npos,
              "the resolved roles report a split that cannot be made: " + resolved.error_message);
    }

    // A file the pipeline run marked keeps its marks, as the table in memory does.
    {
        const auto marked_table = arrow::Table::Make(
            arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                           arrow::field("label", arrow::int32()),
                           arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8())}),
            {FinishFloatArray(ids), FinishFloatArray(noise), FinishIntArray(labels), FinishInt8Array(marks)}, kRows);
        const auto marked = std::make_shared<cyxwiz::ArrowDataset>(marked_table, "split_setting_marked");
        WriteParquetWithRowGroupSize(*marked, marked_path.string(), 100);
        auto marked_disk = cyxwiz::ParquetBackedDataset::Open(marked_path.string(), "split_setting_marked_disk");
        Check(marked_disk != nullptr, "the marked fixture opens");
        auto memory = cyxwiz::BuildArrowTrainingBatchers(unsplit, marked, "label", /*batch_size=*/64);
        auto disk = cyxwiz::BuildParquetTrainingBatchers(unsplit, marked_disk, "label", /*batch_size=*/64);
        Check(disk.num_train_samples == 600 && disk.num_val_samples == 200 && disk.num_test_samples == 200,
              "a marked file's parts are its marks' (600 / 200 / 200), not a new split: " +
                  std::to_string(disk.num_train_samples) + " / " + std::to_string(disk.num_val_samples) + " / " +
                  std::to_string(disk.num_test_samples));
        Check(SourceRowsOf(disk.train) == RowsOfPart(marks, 0) && SourceRowsOf(disk.val) == RowsOfPart(marks, 1) &&
                  SourceRowsOf(disk.test) == RowsOfPart(marks, 2),
              "a marked file on disk serves each part's marked rows");
        Check(SourceRowsOf(memory.train) == SourceRowsOf(disk.train) && SourceRowsOf(memory.val) == SourceRowsOf(disk.val) &&
                  SourceRowsOf(memory.test) == SourceRowsOf(disk.test),
              "a marked table splits alike in memory and on disk");
        disk.val->Reset();
        const auto batch = disk.val->GetNextBatch();
        Check(batch.IsValid() && batch.data.Shape()[1] == 2, "the partition column is not a feature");
        std::string error;
        const auto read = cyxwiz::ParquetRowSplitFromPartition(*marked_disk, error);
        Check(read && read->counts == std::array<size_t, 3>{600, 200, 200} && read->bucket[3] == 1 &&
                  read->bucket[4] == 2 && read->bucket[5] == 0,
              "the marks are read once into the row split: " + error);
        Check(!cyxwiz::ParquetRowSplitFromPartition(*on_disk, error) &&
                  error.find(cyxwiz::kSplitPartitionColumn) != std::string::npos,
              "a file without marks has no marked split: " + error);
    }

    // The label is the column the run names, and no other (TRN-10): a column
    // the table lacks is refused by name (the `label` column was once read in
    // its place), and no name is no label (the `label` column was once taken
    // by its name, so it left the features).
    {
        const auto in_file_order = MakeConfig();
        std::string refusal;
        try {
            (void)cyxwiz::BuildParquetTrainingBatchers(in_file_order, on_disk, "price", /*batch_size=*/64);
        } catch (const std::exception& e) {
            refusal = e.what();
        }
        Check(refusal.find("'price'") != std::string::npos && refusal.find("x0, x1, label") != std::string::npos,
              "a label column the file lacks is refused with its name and the file's columns: " + refusal);
        auto unlabelled = cyxwiz::BuildArrowTrainingBatchers(in_file_order, dataset, "", /*batch_size=*/64);
        auto unlabelled_disk = cyxwiz::BuildParquetTrainingBatchers(in_file_order, on_disk, "", /*batch_size=*/64);
        const auto first = unlabelled.train->GetNextBatch();
        const auto first_disk = unlabelled_disk.train->GetNextBatch();
        Check(first.IsValid() && first.data.Shape()[1] == 3 && first_disk.IsValid() && first_disk.data.Shape()[1] == 3,
              "with no label named, every numeric column is a feature, `label` among them");
        const auto missing = cyxwiz::ResolveTabularTrainingInputSize(in_file_order, schema, "price");
        const auto none = cyxwiz::ResolveTabularTrainingInputSize(in_file_order, schema, "");
        Check(missing.label_column_missing && !missing.has_separate_label_column,
              "a label the table lacks is reported missing, not silently dropped");
        Check(!none.label_column_missing && !none.has_separate_label_column && none.input_size == 3,
              "no label: every numeric column is an input");
    }

    std::error_code ignored;  // the batchers above may still map the files
    std::filesystem::remove(path, ignored);
    std::filesystem::remove(marked_path, ignored);
}

// The label a run reads from its run-time table (graph_training_prep.h;
// TOFIX242 2.3c, TRN-10, Q8): the column the graph names, or the one a step
// declares it wrote the target to; never another column picked by its name.
// The table here lost its `price` label (a step renamed it `cost`) and holds
// a `category` and a `y` column: the run once trained on `category`, the
// first column with a label-like name.
void TestRuntimeLabelIsNeverGuessed() {
    const std::string name = "runtime_label_renamed";
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("category", arrow::int32()),
                       arrow::field("cost", arrow::float32()), arrow::field("y", arrow::int32())}),
        {FinishFloatArray({1.0f, 2.0f, 3.0f, 4.0f}), FinishIntArray({0, 1, 0, 1}),
         FinishFloatArray({9.0f, 8.0f, 7.0f, 6.0f}), FinishIntArray({1, 0, 1, 0})},
        4);
    const auto renamed = std::make_shared<cyxwiz::ArrowDataset>(table, name);
    const cyxwiz::GraphDatasetCatalog host = cyxwiz::GetGraphDatasetCatalog();
    cyxwiz::GraphDatasetCatalog catalog;
    catalog.arrow_dataset = [&](const std::string& asked) -> std::shared_ptr<cyxwiz::ArrowDataset> {
        return asked == name ? renamed : nullptr;
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);

    // A loss needs the label, a column of the dataset.
    cyxwiz::TrainingConfiguration supervised;
    supervised.target.required_by_objective = true;
    supervised.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    supervised.target.primary_column = "price";

    auto label = cyxwiz::ResolveRuntimeLabelColumn(name, "price", supervised, nullptr);
    Check(label.column.empty() && label.error.find("'price'") != std::string::npos &&
              label.error.find("x0, category, cost, y") != std::string::npos,
          "a label the run-time table lacks refuses the run, naming it and the table's columns: '" + label.column +
              "' " + label.error);
    label = cyxwiz::ResolveRuntimeLabelColumn(name, "cost", supervised, nullptr);
    Check(label.column == "cost" && label.error.empty(), "the label the graph names is read when the table has it");

    // No label named is no label, though the table has `category` and `y`.
    cyxwiz::TrainingConfiguration unsupervised;
    label = cyxwiz::ResolveRuntimeLabelColumn(name, "", unsupervised, nullptr);
    Check(label.column.empty() && label.error.empty(), "no label named reads no label: '" + label.column + "'");
    // No loss needs the missing label: the run reads no label, and is not refused.
    label = cyxwiz::ResolveRuntimeLabelColumn(name, "price", unsupervised, nullptr);
    Check(label.column.empty() && label.error.empty(),
          "a missing label no loss needs is no label, not another column: '" + label.column + "' " + label.error);

    // Declared producers: a step that took the label as its label_col wrote it
    // out as `y`; a target the graph makes is read under its step's name.
    gui::MLNode step{};
    step.parameters["label_col"] = "price";
    const std::vector<gui::MLNode> with_step{step};
    label = cyxwiz::ResolveRuntimeLabelColumn(name, "price", supervised, &with_step);
    Check(label.column == "y" && label.error.empty(),
          "a step that took the label wrote it out as `y`: '" + label.column + "' " + label.error);
    gui::MLNode other_step{};
    other_step.parameters["label_col"] = "quantity";
    const std::vector<gui::MLNode> with_other_step{other_step};
    label = cyxwiz::ResolveRuntimeLabelColumn(name, "price", supervised, &with_other_step);
    Check(label.column.empty() && !label.error.empty(), "a step that took another column does not declare the label");
    cyxwiz::TrainingConfiguration series;
    series.target.required_by_objective = true;
    series.target.origin = cyxwiz::TargetOrigin::GraphGenerated;
    series.target.primary_column = "y";
    label = cyxwiz::ResolveRuntimeLabelColumn(name, "price", series, nullptr);
    Check(label.column == "y" && label.error.empty(), "a target the graph makes is read under its step's name");

    // The compiled target follows the label the run reads.
    cyxwiz::ReconcileRuntimeDatasetTarget(supervised, "cost", name);
    Check(supervised.target.primary_column == "cost", "the target column is the run-time label");

    cyxwiz::SetGraphDatasetCatalog(host);
}

// A file on disk sorted by class gives mixed batches (TOFIX242 2.1d, TAB-05):
// 40 row groups of 50 rows, each one class (group g holds class g % 4). Rows
// drawn from a window of 4 groups: few batches hold one class; read a group at
// a time, as before, most did. Every row is still served once an epoch.
void TestParquetShuffleWindow(const std::filesystem::path& work_dir) {
    Check(cyxwiz::ShuffleWindowParts(1ull << 30, 10ull << 20, 1000) == 25, "a quarter of 1 GB holds 25 parts of 10 MB");
    Check(cyxwiz::ShuffleWindowParts(1ull << 20, 10ull << 20, 1000) == 4, "a window holds at least 4 parts");
    Check(cyxwiz::ShuffleWindowParts(1ull << 30, 10ull << 20, 3) == 3, "a window holds at most the parts there are");
    Check(cyxwiz::ShuffleWindowParts(1ull << 30, 0, 7) == 7, "parts of unknown size: all of them");

    constexpr int kRows = 2000, kGroup = 50;
    const auto class_of = [](int64_t row) { return static_cast<int>((row / kGroup) % 4); };
    std::vector<float> ids, noise;
    std::vector<int32_t> labels;
    for (int i = 0; i < kRows; ++i) {
        ids.push_back(static_cast<float>(i));
        noise.push_back(static_cast<float>(i % 5));
        labels.push_back(class_of(i));
    }
    auto schema = arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                                 arrow::field("label", arrow::int32())});
    auto table = arrow::Table::Make(schema, {FinishFloatArray(ids), FinishFloatArray(noise), FinishIntArray(labels)},
                                    kRows);
    cyxwiz::ArrowDataset source(table, "sorted_source");
    const auto path = work_dir / "cyxwiz_parquet_sorted_by_class.parquet";
    WriteParquetWithRowGroupSize(source, path.string(), kGroup);
    auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "sorted_by_class");
    Check(dataset != nullptr && dataset->GetNumRowGroups() == kRows / kGroup, "the sorted fixture has 40 row groups");
    Check(dataset->RowGroupHoldsOneValue(7, "label") && !dataset->RowGroupHoldsOneValue(7, "x0"),
          "row-group statistics show a group of one class, and a feature column of many values");

    cyxwiz::SetDataBudgetBytes(1);  // the smallest window: 4 groups
    auto config = MakeConfig();
    config.output_size = 4;
    config.shuffle = true;
    config.has_data_split = true;
    config.dataset_roles.policy.shuffle = true;  // the split's own Shuffle (it once followed config.shuffle)
    config.train_ratio = 0.9f;
    config.val_ratio = 0.1f;
    config.test_ratio = 0.0f;
    config.split_seed = 3;
    auto built = cyxwiz::BuildParquetTrainingBatchers(config, dataset, "label", /*batch_size=*/20);
    Check(built.train != nullptr, "the sorted fixture's train batcher is built");
    for (const uint64_t seed : {77u, 78u}) {
        built.train->BeginEpoch(seed);
        size_t batches = 0, one_class = 0, run = 0, longest_run = 0;
        std::vector<int> served(kRows, 0);
        while (!built.train->IsEpochComplete()) {
            const auto batch = built.train->GetNextBatch();
            if (!batch.IsValid()) break;
            ++batches;
            bool same = true;
            for (const int64_t row : batch.row_ids) {
                ++served[static_cast<size_t>(row)];
                same = same && class_of(row) == class_of(batch.row_ids.front());
            }
            one_class += same ? 1 : 0;
            run = same ? run + 1 : 0;
            longest_run = std::max(longest_run, run);
        }
        // Read a group at a time every batch held one class: the whole epoch
        // was one run. A window keeps such runs short.
        Check(longest_run <= 2, "single-class batches of the sorted file come at most 2 in a row (" +
                                    std::to_string(longest_run) + ")");
        size_t rows = 0, repeated = 0;
        for (const int times : served) {
            rows += times > 0 ? 1 : 0;
            repeated += times > 1 ? 1 : 0;
        }
        Check(rows == built.num_train_samples && repeated == 0, "each train row of the sorted file is served once");
        Check(batches > 50 && one_class * 10 <= batches,
              "batches of a file sorted by class mix classes (" + std::to_string(one_class) + " of " +
                  std::to_string(batches) + " hold one class)");
    }
    cyxwiz::SetDataBudgetBytes(0);
}

void TestParquetClassBalancing(const std::filesystem::path& work_dir) {
    constexpr int kRows = 1000;
    std::vector<float> ids, noise;
    std::vector<int32_t> labels;
    for (int i = 0; i < kRows; ++i) {
        ids.push_back(static_cast<float>(i));
        noise.push_back(static_cast<float>(i % 7));
        labels.push_back(i < 700 ? 0 : 1);
    }
    auto schema = arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                                 arrow::field("label", arrow::int32())});
    auto table = arrow::Table::Make(schema, {FinishFloatArray(ids), FinishFloatArray(noise), FinishIntArray(labels)},
                                    kRows);
    cyxwiz::ArrowDataset source(table, "balance_source");
    const auto path = work_dir / "cyxwiz_parquet_class_balance.parquet";
    WriteParquetWithRowGroupSize(source, path.string(), 100);
    auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "balance");
    Check(dataset != nullptr, "class balancing fixture opens");

    auto balanced = [&](const std::string& mode, const std::string& target, int seed) {
        auto config = MakeConfig();
        config.has_data_split = true;
        config.stratified = true;
        config.train_ratio = 0.8f;
        config.val_ratio = 0.1f;
        config.test_ratio = 0.1f;
        config.split_seed = 17;
        config.balance_classes = true;
        config.balance_mode = mode;
        config.balance_target = target;
        config.balance_seed = seed;
        return cyxwiz::BuildParquetTrainingBatchers(config, dataset, "label", /*batch_size=*/64);
    };
    // How often each row is served in one epoch.
    auto served = [&](cyxwiz::IBatcher& batcher) {
        std::vector<int> times(kRows, 0);
        batcher.Reset();
        while (!batcher.IsEpochComplete()) {
            auto batch = batcher.GetNextBatch();
            if (!batch.IsValid()) break;
            const auto* features = batch.data.Data<float>();
            for (size_t r = 0; r < batch.data.Shape()[0]; ++r) ++times[static_cast<int>(features[r * 2])];
        }
        return times;
    };
    auto class_total = [](const std::vector<int>& times, int cls) {
        int total = 0;
        for (int i = 0; i < kRows; ++i)
            if ((i < 700 ? 0 : 1) == cls) total += times[i];
        return total;
    };

    // Oversample to the largest class: 560 each; every class-1 row twice,
    // 80 of them a third time; class 0 once each.
    auto over = balanced("oversample", "max", 11);
    Check(over.num_train_samples == 1120 && over.num_val_samples == 100 && over.num_test_samples == 100,
          "oversample: 1120 train rows, validation and test unchanged (" + std::to_string(over.num_train_samples) + ")");
    const auto over_times = served(*over.train);
    Check(class_total(over_times, 0) == 560 && class_total(over_times, 1) == 560, "oversample: 560 rows per class");
    int twice = 0, thrice = 0, once = 0;
    for (int i = 0; i < kRows; ++i) {
        if (i >= 700 && i < 940) (over_times[i] == 2 ? twice : over_times[i] == 3 ? thrice : once)++;
        if (i < 560) Check(over_times[i] == 1, "oversample: a class-0 train row once");
        if ((i >= 560 && i < 700) || i >= 940) Check(over_times[i] == 0, "oversample: no held-out row");
    }
    Check(twice == 160 && thrice == 80 && once == 0, "oversample: class-1 rows twice (160) or three times (80)");
    Check(served(*over.train) != over_times, "oversample: each epoch draws other rows for the third copy");

    // Undersample to the smallest: 240 distinct rows of each class.
    auto under = balanced("undersample", "min", 11);
    Check(under.num_train_samples == 480, "undersample: 480 train rows");
    const auto under_times = served(*under.train);
    Check(class_total(under_times, 0) == 240 && class_total(under_times, 1) == 240, "undersample: 240 per class");
    Check(std::all_of(under_times.begin(), under_times.end(), [](int t) { return t <= 1; }),
          "undersample: no row twice");

    // Weighted sampler: the epoch keeps its 800 rows, about half each class,
    // the same for the same seed.
    auto weighted = balanced("weighted_sampler", "max", 19);
    Check(weighted.num_train_samples == 800, "weighted sampler: 800 train rows");
    const auto weighted_times = served(*weighted.train);
    const int weighted_one = class_total(weighted_times, 1);
    Check(class_total(weighted_times, 0) + weighted_one == 800 && weighted_one > 340 && weighted_one < 460,
          "weighted sampler: about half the draws class 1 (" + std::to_string(weighted_one) + ")");
    auto weighted_again = balanced("weighted_sampler", "max", 19);
    Check(served(*weighted_again.train) == weighted_times, "weighted sampler: the same seed, the same rows");

    std::vector<cyxwiz::TrainingBatcherSet> kept;
    kept.reserve(2);
    CheckBalancedEpochReplays("Parquet weighted sampler", [&]() {
        kept.push_back(balanced("weighted_sampler", "max", 19));
        return kept.back().train;
    });

    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

void TestTextLabels(const std::filesystem::path& work_dir) {
    arrow::StringBuilder labels;
    for (const char* v : {"north", "east", "north", "delta", "east", "delta", "north", "east"})
        Check(labels.Append(v).ok(), "label append");
    std::shared_ptr<arrow::Array> label_array;
    Check(labels.Finish(&label_array).ok(), "label finish");
    auto schema = arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("segment", arrow::utf8())});
    auto table = arrow::Table::Make(schema, {FinishFloatArray({1, 2, 3, 4, 5, 6, 7, 8}), label_array}, 8);
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "text_labels");
    const std::vector<std::string> full =
        cyxwiz::SummarizeLabelClasses(*table->GetColumnByName("segment")).class_names;
    Check(cyxwiz::BuildLabelVocabulary(std::vector<std::string>{"north", "", "east", "delta", "east"}).names ==
              full,
          "plain values give the same sorted vocabulary (empty = missing)");
    {
        // An empty text is a missing label in a column too: no class "", and
        // a missing cell (refused by training). A text of spaces is a value.
        arrow::StringBuilder texts;
        (void)texts.AppendValues(std::vector<std::string>{"b", "", "a", " "});
        std::shared_ptr<arrow::Array> array;
        (void)texts.Finish(&array);
        const auto column = std::make_shared<arrow::ChunkedArray>(array);
        const std::vector<std::string> names = cyxwiz::SummarizeLabelClasses(*column).class_names;
        Check(names == std::vector<std::string>({" ", "a", "b"}), "an empty text is not a class");
        cyxwiz::LabelPass pass(cyxwiz::LabelMode::ClassIndex, "segment", 3);
        pass.Add(*column);
        const auto policy = pass.Finish();
        Check(policy->classes == names && policy->train_missing == 1,
              "the label policy has the same classes; the empty text is a missing Train label");
        const int64_t rows[] = {0, 1, 2, 3};
        int32_t classes[4] = {};
        Check(cyxwiz::ClassesOfRows(*policy, *column, rows, 4, classes) == 1 && classes[0] == 2 && classes[1] == -1 &&
                  classes[2] == 1 && classes[3] == 0,
              "an empty text reads as a missing label, the others as their classes");
    }

    auto config = MakeConfig();
    MarkLabelColumnTarget(config, "segment");
    config.output_size = 3;
    config.train_ratio = 1.0f;  // every row trains
    config.val_ratio = 0.0f;
    const std::vector<size_t> expected = {2, 3, 3};  // delta, east, north

    auto arrow_set = cyxwiz::BuildArrowTrainingBatchers(config, dataset, "segment", /*batch_size=*/3);
    Check(arrow_set.train->ClassNames() == std::vector<std::string>({"delta", "east", "north"}),
          "Arrow text labels: sorted class names");
    Check(CountOneHotLabels(*arrow_set.train, 3, "Arrow text labels") == expected,
          "Arrow text labels: each row keeps its class");

    const std::filesystem::path parquet_path = work_dir / "cyxwiz_text_labels.parquet";
    Check(dataset->ExportParquet(parquet_path.string()), "text labels export to Parquet");
    auto parquet_dataset = cyxwiz::ParquetBackedDataset::Open(parquet_path.string(), "text_labels_parquet");
    Check(parquet_dataset != nullptr, "text label Parquet opens");
    {
        auto parquet_set = cyxwiz::BuildParquetTrainingBatchers(config, parquet_dataset, "segment", /*batch_size=*/3);
        Check(parquet_set.train->ClassNames() == arrow_set.train->ClassNames(), "Parquet text labels: same class names");
        Check(CountOneHotLabels(*parquet_set.train, 3, "Parquet text labels") == expected,
              "Parquet text labels: each row keeps its class");
    }

    bool refused = false;
    try {
        cyxwiz::ArrowDatasetBatcher unencoded(dataset, "segment", 3);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    Check(refused, "a text label column without the run's label policy is refused, not read as class 0");

    const auto policy = arrow_set.label_policy;
    Check(policy && policy->ClassOf(std::string_view("east")) == 1, "east is class 1");
    bool unknown_refused = false;
    try {
        (void)policy->ClassOf(std::string_view("west"), "Test", 4);
    } catch (const std::exception& e) {
        unknown_refused = std::string(e.what()).find("'west'") != std::string::npos &&
                          std::string(e.what()).find("Test row 4") != std::string::npos;
    }
    Check(unknown_refused, "a value outside the classes is an error naming it, its role and row");

    arrow::StringBuilder with_null;
    Check(with_null.Append("east").ok() && with_null.AppendNull().ok(), "null append");
    std::shared_ptr<arrow::Array> null_array;
    Check(with_null.Finish(&null_array).ok(), "null finish");
    const int64_t null_rows[] = {0, 1};
    int32_t null_classes[2] = {};
    Check(cyxwiz::ClassesOfRows(*policy, arrow::ChunkedArray(null_array), null_rows, 2, null_classes) == 1 &&
              null_classes[0] == 1 && null_classes[1] == -1,
          "east reads as 1 and a null as a missing label");
    parquet_dataset.reset();
    std::filesystem::remove(parquet_path);
}

// The targets of one batch as numbers: a class index [B] (int32), a scalar
// [B, 1] or a one-hot row's class.
std::vector<float> BatchTargets(const cyxwiz::Batch& batch) {
    std::vector<float> targets;
    const auto& shape = batch.labels.Shape();
    if (batch.labels.GetDataType() == cyxwiz::DataType::Int32) {
        const int32_t* values = batch.labels.Data<int32_t>();
        for (size_t i = 0; i < shape[0]; ++i) targets.push_back(static_cast<float>(values[i]));
        return targets;
    }
    const float* values = batch.labels.Data<float>();
    const size_t width = shape.size() > 1 ? shape[1] : 1;
    for (size_t i = 0; i < shape[0]; ++i) {
        if (width == 1) {
            targets.push_back(values[i]);
            continue;
        }
        size_t best = 0;
        for (size_t c = 1; c < width; ++c)
            if (values[i * width + c] > values[i * width + best]) best = c;
        targets.push_back(static_cast<float>(best));
    }
    return targets;
}

// A text label read from disk gives the targets the same table gives in
// memory, in every label form (TOFIX242 2.4a L1): Parquet once filled only
// the class numbers, so BCE's scalar targets of a no / yes column stayed 0
// for every row.
void TestTextLabelsEveryTargetForm(const std::filesystem::path& work_dir) {
    arrow::StringBuilder labels;
    for (const char* v : {"no", "yes", "no", "yes"}) Check(labels.Append(v).ok(), "churn append");
    std::shared_ptr<arrow::Array> label_array;
    Check(labels.Finish(&label_array).ok(), "churn finish");
    auto schema = arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("churn", arrow::utf8())});
    auto table = arrow::Table::Make(schema, {FinishFloatArray({0.5f, -1.0f, 2.0f, 0.25f}), label_array}, 4);
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "churn_text");
    const std::filesystem::path parquet_path = work_dir / "cyxwiz_churn_text.parquet";
    Check(dataset->ExportParquet(parquet_path.string()), "churn exports to Parquet");
    auto parquet_dataset = cyxwiz::ParquetBackedDataset::Open(parquet_path.string(), "churn_text_parquet");
    Check(parquet_dataset != nullptr, "churn Parquet opens");

    struct Form {
        std::string name;
        gui::NodeType loss;
        size_t outputs;
        bool ignore_index;  // the GUI's Cross Entropy node: class-index targets
    };
    const std::vector<Form> forms = {
        {"BCEWithLogits (scalar)", gui::NodeType::BCEWithLogits, 1, false},
        {"BCE (scalar)", gui::NodeType::BCELoss, 1, false},
        {"Cross Entropy (class index)", gui::NodeType::CrossEntropyLoss, 2, true},
        {"Cross Entropy (one-hot)", gui::NodeType::CrossEntropyLoss, 2, false},
    };
    const std::vector<float> expected = {0.0f, 1.0f, 0.0f, 1.0f};  // no = 0, yes = 1
    const auto text = [](const std::vector<float>& values) {
        std::string out;
        for (float v : values) out += (out.empty() ? "" : ", ") + std::to_string(v);
        return out;
    };
    for (const Form& form : forms) {
        auto config = MakeConfig();
        MarkLabelColumnTarget(config, "churn");
        config.train_ratio = 1.0f;
        config.val_ratio = 0.0f;
        config.output_size = form.outputs;
        config.loss_type = form.loss;
        if (form.ignore_index) config.loss_params["ignore_index"] = "-100";
        auto arrow_set = cyxwiz::BuildArrowTrainingBatchers(config, dataset, "churn", /*batch_size=*/4);
        auto parquet_set = cyxwiz::BuildParquetTrainingBatchers(config, parquet_dataset, "churn", /*batch_size=*/4);
        const cyxwiz::Batch memory = arrow_set.train->GetNextBatch();
        const cyxwiz::Batch disk = parquet_set.train->GetNextBatch();
        Check(memory.IsValid() && disk.IsValid(), form.name + ": both paths give a batch");
        const auto memory_targets = BatchTargets(memory);
        const auto disk_targets = BatchTargets(disk);
        Check(memory_targets == expected,
              form.name + ": in memory reads 0, 1, 0, 1 (got " + text(memory_targets) + ")");
        Check(disk_targets == expected, form.name + ": on disk reads 0, 1, 0, 1 (got " + text(disk_targets) + ")");
        Check(memory.labels.Shape() == disk.labels.Shape() &&
                  memory.labels.GetDataType() == disk.labels.GetDataType(),
              form.name + ": the same target shape and type in memory and on disk");

        // The same predictions give the same loss on both paths.
        std::vector<float> outputs;
        for (size_t i = 0; i < 4 * form.outputs; ++i) outputs.push_back(0.1f + 0.2f * static_cast<float>(i % 3));
        const cyxwiz::Tensor predictions({4, form.outputs}, outputs.data());  // BCE: probabilities in (0, 1)
        auto loss = cyxwiz::BuildLossFromConfig(config);
        Check(loss != nullptr, form.name + ": the loss builds");
        const float memory_loss = loss->Forward(predictions, memory.labels).Data<float>()[0];
        const float disk_loss = loss->Forward(predictions, disk.labels).Data<float>()[0];
        Check(std::isfinite(memory_loss) && memory_loss == disk_loss,
              form.name + ": the same loss in memory and on disk (" + std::to_string(memory_loss) + " vs " +
                  std::to_string(disk_loss) + ")");
    }
    parquet_dataset.reset();
    std::error_code ignored;  // the file stays when it is still mapped
    std::filesystem::remove(parquet_path, ignored);
}

// A binary loss's number labels through the policy (TOFIX242 2.7d), in
// memory and on disk: 0..1 kept (0 / 1 and probabilities, as BCE takes them);
// two whole values otherwise numbered in number order ({1, 2} and -1 / +1
// read 0 and 1); anything else refused naming the values. Text no / yes as
// before. PyTorch (2.10): BCELoss refuses a target 2 ("all elements of target
// should be between 0 and 1"); BCEWithLogitsLoss takes it and returns 0.5043
// for these logits, so the Engine refuses it instead of training on it. The
// losses below on the mapped targets are torch's BCEWithLogitsLoss on logits
// 0.1, 0.3, 0.5, 0.1.
void TestBinaryNumberLabels(const std::filesystem::path& work_dir) {
    int failures = 0;
    const auto expect = [&failures](bool condition, const std::string& message) {
        if (!condition) {
            std::cerr << "FAIL: " << message << "\n";
            ++failures;
        }
    };
    struct Case {
        std::string name;
        std::vector<double> labels;
        std::vector<float> targets;  // empty: refused
        float torch_loss;            // BCEWithLogitsLoss on the targets
        std::string refusal;         // words of the refusal
    };
    const std::vector<Case> cases = {
        {"{1, 2}", {1, 2, 1, 2}, {0, 1, 0, 1}, 0.7293063402175903f, ""},
        {"-1 / +1", {-1, 1, 1, -1}, {0, 1, 1, 0}, 0.6293063759803772f, ""},
        {"{0, 0.3, 1} kept", {0, 0.3, 1, 0}, {0, 0.3f, 1, 0}, 0.6818063855171204f, ""},
        {"{0, 1, 2}", {0, 1, 2, 0}, {}, 0.0f, "0, 1, 2"},
        {"{0, 0.5, 2}", {0, 0.5, 2, 0}, {}, 0.0f, "0, 2, 0.5"},
    };
    for (const Case& c : cases) {
        arrow::DoubleBuilder labels;
        (void)labels.AppendValues(c.labels);
        std::shared_ptr<arrow::Array> label_array;
        (void)labels.Finish(&label_array);
        auto schema = arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("y", arrow::float64())});
        auto table = arrow::Table::Make(schema, {FinishFloatArray({0.5f, -1.0f, 2.0f, 0.25f}), label_array}, 4);
        auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "binary_numbers");
        const std::filesystem::path parquet_path = work_dir / "cyxwiz_binary_numbers.parquet";
        expect(dataset->ExportParquet(parquet_path.string()), c.name + ": exports to Parquet");
        auto parquet = cyxwiz::ParquetBackedDataset::Open(parquet_path.string(), "binary_numbers_parquet");
        for (const gui::NodeType loss_type : {gui::NodeType::BCEWithLogits, gui::NodeType::BCELoss}) {
            const std::string what = c.name + (loss_type == gui::NodeType::BCELoss ? " (BCE)" : " (BCE with Logits)");
            auto config = MakeConfig();
            MarkLabelColumnTarget(config, "y");
            config.train_ratio = 1.0f;
            config.val_ratio = 0.0f;
            config.output_size = 1;
            config.loss_type = loss_type;
            std::string error;
            std::vector<float> memory_targets, disk_targets;
            try {
                auto arrow_set = cyxwiz::BuildArrowTrainingBatchers(config, dataset, "y", /*batch_size=*/4);
                auto parquet_set = cyxwiz::BuildParquetTrainingBatchers(config, parquet, "y", /*batch_size=*/4);
                memory_targets = BatchTargets(arrow_set.train->GetNextBatch());
                disk_targets = BatchTargets(parquet_set.train->GetNextBatch());
            } catch (const std::exception& e) {
                error = e.what();
            }
            const auto text = [](const std::vector<float>& values) {
                std::string out;
                for (float v : values) out += (out.empty() ? "" : ", ") + std::to_string(v);
                return out;
            };
            if (c.targets.empty()) {
                expect(error.find(c.refusal) != std::string::npos && error.find("'y'") != std::string::npos,
                       what + ": refused naming the column and " + c.refusal + " (got '" + error + "'; targets " +
                           text(memory_targets) + ")");
                continue;
            }
            expect(error.empty(), what + ": builds (" + error + ")");
            expect(memory_targets == c.targets, what + ": in memory reads " + text(c.targets) + " (got " +
                                                    text(memory_targets) + ")");
            expect(disk_targets == c.targets, what + ": on disk reads " + text(c.targets) + " (got " +
                                                  text(disk_targets) + ")");
            if (loss_type == gui::NodeType::BCEWithLogits && memory_targets == c.targets) {
                const std::vector<float> logits = {0.1f, 0.3f, 0.5f, 0.1f};
                const cyxwiz::Tensor predictions({4, 1}, logits.data());
                const cyxwiz::Tensor targets({4, 1}, memory_targets.data());
                auto loss = cyxwiz::BuildLossFromConfig(config);
                const float value = loss->Forward(predictions, targets).Data<float>()[0];
                expect(std::fabs(value - c.torch_loss) <= 1e-6f,
                       what + ": BCEWithLogits loss " + std::to_string(value) + " equals PyTorch's " +
                           std::to_string(c.torch_loss));
            }
        }
        parquet.reset();
        std::error_code ignored;
        std::filesystem::remove(parquet_path, ignored);
    }
    // Text no / yes: as before (0, 1).
    {
        auto policy_config = MakeConfig();
        MarkLabelColumnTarget(policy_config, "y");
        policy_config.output_size = 1;
        policy_config.loss_type = gui::NodeType::BCEWithLogits;
        arrow::StringBuilder texts;
        (void)texts.AppendValues(std::vector<std::string>{"no", "yes", "yes"});
        std::shared_ptr<arrow::Array> array;
        (void)texts.Finish(&array);
        const auto table = arrow::Table::Make(arrow::schema({arrow::field("y", arrow::utf8())}), {array}, 3);
        const auto policy = cyxwiz::TableLabelPolicy(policy_config, table, "y");
        expect(policy && policy->classes == std::vector<std::string>({"no", "yes"}), "text no / yes: two classes");
    }
    if (failures > 0) {
        std::cerr << failures << " binary number label check(s) failed\n";
        std::exit(1);
    }
}

// One label policy per run, from the Train rows (TOFIX242 2.4b, TAB-04): a
// class label is a whole number or a text; whole numbers that are not 0..K-1
// are numbered in number order (owner Q13); a class that only Validation or
// Test holds is refused naming the role (Q14); a column of ids is refused
// before anything counts it (L11); texts that are all whole numbers sort as
// numbers (L12). PyTorch is the behaviour reference: nn.CrossEntropyLoss
// takes integer class targets only and refuses one outside its classes. Runs
// that read no class label (a continuous target, no label) read as before.
void TestLabelPolicyForTables(const std::filesystem::path& work_dir) {
    int failures = 0;
    const auto expect = [&failures](bool condition, const std::string& message) {
        if (!condition) {
            std::cerr << "FAIL: " << message << "\n";
            ++failures;
        }
    };
    const auto text = [](const std::vector<float>& values) {
        std::string out;
        for (float v : values) out += (out.empty() ? "" : ", ") + std::to_string(v);
        return out;
    };
    // As the compiler makes it: the loss reads the Data Input's label column.
    const auto class_config = [](size_t outputs, bool class_index) {
        auto config = MakeConfig();
        config.train_ratio = 1.0f;
        config.val_ratio = 0.0f;
        config.output_size = outputs;
        config.loss_type = gui::NodeType::CrossEntropyLoss;
        if (class_index) config.loss_params["ignore_index"] = "-100";
        config.target.required_by_objective = true;
        config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
        config.target.primary_column = "label";
        config.target.width = 1;
        return config;
    };
    const auto table_of = [](const std::shared_ptr<arrow::Array>& labels, const std::shared_ptr<arrow::DataType>& type,
                             const std::vector<int8_t>& partition = {}) {
        const int64_t n = labels->length();
        std::vector<float> x;
        for (int64_t i = 0; i < n; ++i) x.push_back(0.5f * static_cast<float>(i));
        std::vector<std::shared_ptr<arrow::Field>> fields = {arrow::field("x0", arrow::float32()),
                                                             arrow::field("label", type)};
        std::vector<std::shared_ptr<arrow::Array>> columns = {FinishFloatArray(x), labels};
        if (!partition.empty()) {
            fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8()));
            columns.push_back(FinishInt8Array(partition));
        }
        return arrow::Table::Make(arrow::schema(fields), columns, n);
    };
    const auto doubles = [](const std::vector<double>& values) {
        arrow::DoubleBuilder builder;
        (void)builder.AppendValues(values);
        std::shared_ptr<arrow::Array> out;
        (void)builder.Finish(&out);
        return out;
    };
    const auto int64s = [](const std::vector<int64_t>& values) {
        arrow::Int64Builder builder;
        (void)builder.AppendValues(values);
        std::shared_ptr<arrow::Array> out;
        (void)builder.Finish(&out);
        return out;
    };
    const auto strings = [](const std::vector<std::string>& values) {
        arrow::StringBuilder builder;
        (void)builder.AppendValues(values);
        std::shared_ptr<arrow::Array> out;
        (void)builder.Finish(&out);
        return out;
    };
    int file_number = 0;
    const auto on_disk = [&](const std::shared_ptr<arrow::Table>& table) {
        const auto path = work_dir / ("cyxwiz_label_policy_" + std::to_string(++file_number) + ".parquet");
        Check(cyxwiz::ArrowDataset(table, "label_policy_export").ExportParquet(path.string()), "policy table exports");
        return cyxwiz::ParquetBackedDataset::Open(path.string(), "label_policy_" + std::to_string(file_number));
    };
    // The targets of the Train batcher's first batch, or the build's refusal.
    struct Read {
        std::vector<float> targets;
        std::vector<std::string> classes;
        std::string error;
    };
    const auto read_memory = [&](const cyxwiz::TrainingConfiguration& config, const std::shared_ptr<arrow::Table>& table) {
        Read out;
        try {
            auto set = cyxwiz::BuildArrowTrainingBatchers(config, std::make_shared<cyxwiz::ArrowDataset>(table, "policy"),
                                                          "label", static_cast<int>(table->num_rows()));
            out.classes = set.train->ClassNames();
            out.targets = BatchTargets(set.train->GetNextBatch());
        } catch (const std::exception& e) {
            out.error = e.what();
        }
        return out;
    };
    const auto read_disk = [&](const cyxwiz::TrainingConfiguration& config, const std::shared_ptr<arrow::Table>& table) {
        Read out;
        try {
            auto set = cyxwiz::BuildParquetTrainingBatchers(config, on_disk(table), "label",
                                                            static_cast<int>(table->num_rows()));
            out.classes = set.train->ClassNames();
            out.targets = BatchTargets(set.train->GetNextBatch());
        } catch (const std::exception& e) {
            out.error = e.what();
        }
        return out;
    };
    const auto shown = [&](const Read& read) {
        return read.error.empty() ? "built; targets " + text(read.targets) : "'" + read.error + "'";
    };
    const auto has = [](const std::string& error, std::initializer_list<const char*> parts) {
        for (const char* part : parts)
            if (error.find(part) == std::string::npos) return false;
        return true;
    };

    // L4: a fractional class label is refused (it trained as class 1).
    for (const bool class_index : {true, false}) {
        const auto table = table_of(doubles({0.0, 1.0, 1.9, 0.0}), arrow::float64());
        const std::string form = class_index ? " (class index)" : " (one-hot)";
        const auto config = class_config(2, class_index);
        const Read memory = read_memory(config, table);
        const Read disk = read_disk(config, table);
        expect(has(memory.error, {"1.9", "'label'"}),
               "in memory, label 1.9 is refused naming it" + form + " (got " + shown(memory) + ")");
        expect(has(disk.error, {"1.9", "'label'"}),
               "on disk, label 1.9 is refused naming it" + form + " (got " + shown(disk) + ")");
    }

    // Q13: labels 1..3 with three outputs are classes 0..2, numbered in
    // number order from the Train rows; 0..K-1 keeps its numbers.
    for (const bool class_index : {true, false}) {
        const auto table = table_of(int64s({3, 1, 2, 1, 3, 2}), arrow::int64());
        const std::string form = class_index ? " (class index)" : " (one-hot)";
        const auto config = class_config(3, class_index);
        const std::vector<float> expected = {2, 0, 1, 0, 2, 1};
        const Read memory = read_memory(config, table);
        const Read disk = read_disk(config, table);
        expect(memory.error.empty() && memory.targets == expected,
               "in memory, labels 3, 1, 2 ... read 2, 0, 1 ..." + form + " (got " + shown(memory) + ")");
        expect(disk.error.empty() && disk.targets == expected,
               "on disk, labels 3, 1, 2 ... read 2, 0, 1 ..." + form + " (got " + shown(disk) + ")");
        expect(memory.classes == std::vector<std::string>({"1", "2", "3"}) && disk.classes == memory.classes,
               "mapped labels keep their numbers as the class names" + form);
        const Read kept = read_memory(config, table_of(int64s({2, 0, 1, 0}), arrow::int64()));
        expect(kept.error.empty() && kept.targets == std::vector<float>({2, 0, 1, 0}) && kept.classes.empty(),
               "labels 0..2 keep their numbers" + form + " (got " + shown(kept) + ")");
        const Read many = read_memory(config, table_of(int64s({1, 2, 3, 4}), arrow::int64()));
        expect(has(many.error, {"3 class outputs"}),
               "four label values with three outputs are refused" + form + " (got " + shown(many) + ")");
    }
    {
        // A sparse set (TF-IDF rows) with labels 2 / 1 and two outputs.
        cyxwiz::SparseFeatureDataset::Contents contents;
        contents.name = "policy_sparse";
        contents.num_rows = 4;
        contents.num_features = 2;
        contents.row_offsets = {0, 1, 2, 3, 4};
        contents.column_indices = {0, 1, 0, 1};
        contents.values = {1.0f, 2.0f, 3.0f, 4.0f};
        contents.feature_names = {"alpha", "beta"};
        contents.labels = std::make_shared<arrow::ChunkedArray>(int64s({2, 1, 2, 1}));
        contents.label_name = "label";
        auto sparse = cyxwiz::SparseFeatureDataset::Create(std::move(contents));
        Check(sparse.ok(), sparse.status().ToString());
        Read read;
        try {
            auto set = cyxwiz::BuildSparseTrainingBatchers(class_config(2, true), *sparse, 4);
            read.targets = BatchTargets(set.train->GetNextBatch());
        } catch (const std::exception& e) {
            read.error = e.what();
        }
        expect(read.error.empty() && read.targets == std::vector<float>({1, 0, 1, 0}),
               "a sparse set's labels 2, 1, 2, 1 read 1, 0, 1, 0 (got " + shown(read) + ")");
    }

    // Q14 / L6: a class only the Test rows hold is refused naming Test, the
    // value and its rows; it once joined the classes and renumbered Train's.
    {
        const auto table = table_of(strings({"cat", "dog", "cat", "dog", "ant"}), arrow::utf8(), {0, 0, 0, 0, 2});
        const auto config = class_config(2, true);
        const Read memory = read_memory(config, table);
        const Read disk = read_disk(config, table);
        expect(has(memory.error, {"Test", "'ant'", "1 row"}),
               "in memory, a class only Test holds is refused naming Test (got " + shown(memory) + ")");
        expect(has(disk.error, {"Test", "'ant'", "1 row"}),
               "on disk, a class only Test holds is refused naming Test (got " + shown(disk) + ")");

        auto roles = config;
        roles.dataset_roles.train = {"policy_train", "label", 1, true};
        roles.dataset_roles.test = {"policy_test", "label", 2, true};
        roles.dataset_roles.policy.train_ratio = 1.0f;
        roles.dataset_roles.policy.dev_ratio = 0.0f;
        roles.dataset_roles.policy.test_ratio = 0.0f;
        cyxwiz::ResolvedTabularDatasets datasets;
        datasets.train_arrow = std::make_shared<cyxwiz::ArrowDataset>(
            table_of(strings({"cat", "dog", "cat", "dog"}), arrow::utf8()), "policy_train");
        datasets.test_arrow = std::make_shared<cyxwiz::ArrowDataset>(
            table_of(strings({"ant", "cat", "dog", "ant"}), arrow::utf8()), "policy_test");
        const auto built = cyxwiz::BuildResolvedTabularTrainingBatchers(roles, datasets, 2);
        expect(has(built.error_message, {"Test", "'ant'", "2 rows"}),
               "a supplied Test table with a class Train lacks is refused naming Test (got '" + built.error_message +
                   "')");
    }

    // Owner Q-b1: with the class numbers kept as they are (0 to K-1), a
    // Validation / Test class number the Train rows lack is a class of the
    // model: accepted, with a warning naming the column, the part, the class
    // and its rows (logged once with the policy). The split's rows in memory
    // and on disk, the pass itself and a supplied Test table (CheckAgainst).
    {
        const auto table = table_of(int64s({0, 1, 0, 1, 2, 2, 2}), arrow::int64(), {0, 0, 0, 0, 2, 2, 2});
        const auto config = class_config(3, true);
        const auto warned = [&](const std::vector<std::string>& warnings) {
            return warnings.size() == 1 &&
                   has(warnings.front(), {"'label'", "Test", "class 2 (3 rows)", "never learns that class"});
        };
        const auto shown_warnings = [](const std::vector<std::string>& warnings) {
            std::string out;
            for (const auto& w : warnings) out += (out.empty() ? "'" : ", '") + w + "'";
            return out.empty() ? std::string("none") : out;
        };
        try {
            const auto memory = cyxwiz::BuildArrowTrainingBatchers(
                config, std::make_shared<cyxwiz::ArrowDataset>(table, "policy_untrained"), "label", 4);
            expect(memory.label_policy && warned(memory.label_policy->warnings),
                   "in memory, a Test class number below K the Train rows lack is kept with a warning (got " +
                       (memory.label_policy ? shown_warnings(memory.label_policy->warnings) : "no policy") + ")");
        } catch (const std::exception& e) {
            expect(false, std::string("in memory, a Test class number below K is accepted (got '") + e.what() + "')");
        }
        try {
            const auto disk = cyxwiz::BuildParquetTrainingBatchers(config, on_disk(table), "label", 4);
            expect(disk.label_policy && warned(disk.label_policy->warnings),
                   "on disk, a Test class number below K the Train rows lack is kept with a warning (got " +
                       (disk.label_policy ? shown_warnings(disk.label_policy->warnings) : "no policy") + ")");
        } catch (const std::exception& e) {
            expect(false, std::string("on disk, a Test class number below K is accepted (got '") + e.what() + "')");
        }

        // The supplied Test table, checked against the Training table's policy.
        cyxwiz::LabelPass train_pass(cyxwiz::LabelMode::ClassIndex, "label", 3);
        train_pass.Add(*int64s({0, 1, 0, 1}), int8_t{0});
        const auto policy = train_pass.Finish();
        expect(policy->warnings.empty(), "Train rows alone give no warning");
        cyxwiz::LabelPass supplied(cyxwiz::LabelMode::ClassIndex, "label", 3);
        supplied.Add(*int64s({2, 0, 2, 2}), int8_t{2});
        const auto warnings = supplied.CheckAgainst(*policy);
        expect(warned(warnings), "a supplied Test table's class 2 is kept with a warning (got " +
                                     shown_warnings(warnings) + ")");

        auto roles = config;
        roles.dataset_roles.train = {"policy_train", "label", 1, true};
        roles.dataset_roles.test = {"policy_test", "label", 2, true};
        roles.dataset_roles.policy.train_ratio = 1.0f;
        roles.dataset_roles.policy.dev_ratio = 0.0f;
        roles.dataset_roles.policy.test_ratio = 0.0f;
        cyxwiz::ResolvedTabularDatasets datasets;
        datasets.train_arrow =
            std::make_shared<cyxwiz::ArrowDataset>(table_of(int64s({0, 1, 0, 1}), arrow::int64()), "policy_train");
        datasets.test_arrow =
            std::make_shared<cyxwiz::ArrowDataset>(table_of(int64s({2, 0, 2, 2}), arrow::int64()), "policy_test");
        const auto built = cyxwiz::BuildResolvedTabularTrainingBatchers(roles, datasets, 2);
        expect(built.ok(), "a supplied Test table holding class 2 builds (got '" + built.error_message + "')");

        // Texts and renumbered numbers still refuse such a class (Q14).
        cyxwiz::LabelPass renumbered(cyxwiz::LabelMode::ClassIndex, "label", 2);
        renumbered.Add(*int64s({1, 2, 1, 2}), int8_t{0});
        renumbered.Add(*int64s({3}), int8_t{2});
        std::string refusal;
        try {
            (void)renumbered.Finish();
        } catch (const std::exception& e) {
            refusal = e.what();
        }
        expect(has(refusal, {"Test", "3 (1 row)"}),
               "renumbered classes still refuse a Test value the Train rows lack (got '" + refusal + "')");
    }

    // L11: a column of ids with balanced weights is refused before anything
    // counts its classes (the count once sized a vector by the largest id).
    {
        std::vector<int64_t> ids;
        for (int64_t i = 0; i < 8; ++i) ids.push_back(400000000 + i);
        const auto table = table_of(int64s(ids), arrow::int64());
        auto config = class_config(3, true);
        config.loss_params["class_weight"] = "balanced";
        const Read memory = read_memory(config, table);
        const Read disk = read_disk(config, table);
        expect(has(memory.error, {"3 class outputs"}),
               "in memory, an id column with 3 outputs is refused at the build (got " + shown(memory) + ")");
        expect(has(disk.error, {"3 class outputs"}),
               "on disk, an id column with 3 outputs is refused at the build (got " + shown(disk) + ")");
    }

    // L12: texts that are all whole numbers sort as numbers, as image and
    // audio class names do ("2" before "10").
    {
        const auto table = table_of(strings({"10", "2", "1", "2"}), arrow::utf8());
        const auto config = class_config(3, true);
        const Read memory = read_memory(config, table);
        const Read disk = read_disk(config, table);
        const std::vector<std::string> order = {"1", "2", "10"};
        expect(memory.classes == order && memory.targets == std::vector<float>({2, 1, 0, 1}),
               "in memory, '1', '2', '10' are classes 0, 1, 2 (got " + shown(memory) + ")");
        expect(disk.classes == order && disk.targets == std::vector<float>({2, 1, 0, 1}),
               "on disk, '1', '2', '10' are classes 0, 1, 2 (got " + shown(disk) + ")");
    }

    // Runs that read no class label: a continuous target keeps its values
    // (fractions too), and a run without a label column reads no label.
    {
        auto config = class_config(1, false);
        config.loss_type = gui::NodeType::MSELoss;
        config.target.value_kind = cyxwiz::TargetValueKind::Continuous;
        const auto table = table_of(doubles({0.25, 0.75, 1.9, -3.0}), arrow::float64());
        const std::vector<float> expected = {0.25f, 0.75f, 1.9f, -3.0f};
        const Read memory = read_memory(config, table);
        const Read disk = read_disk(config, table);
        expect(memory.error.empty() && memory.targets == expected,
               "in memory, a regression target reads its values (got " + shown(memory) + ")");
        expect(disk.error.empty() && disk.targets == expected,
               "on disk, a regression target reads its values (got " + shown(disk) + ")");

        auto unlabelled = MakeConfig();
        unlabelled.train_ratio = 1.0f;
        unlabelled.val_ratio = 0.0f;
        try {
            auto set = cyxwiz::BuildArrowTrainingBatchers(
                unlabelled, std::make_shared<cyxwiz::ArrowDataset>(table, "policy_no_label"), "", 4);
            const cyxwiz::Batch batch = set.train->GetNextBatch();
            const auto shape = batch.data.Shape();
            expect(batch.IsValid() && shape == std::vector<size_t>({4, 2}),
                   "a table without a label reads its two number columns as features (got " +
                       std::to_string(batch.size) + " rows, " + std::to_string(shape.size() > 1 ? shape[1] : 0) +
                       " features)");
        } catch (const std::exception& e) {
            expect(false, std::string("a table without a label builds (got '") + e.what() + "')");
        }
    }

    for (int i = 1; i <= file_number; ++i) {
        std::error_code ignored;  // the file stays when it is still mapped
        std::filesystem::remove(work_dir / ("cyxwiz_label_policy_" + std::to_string(i) + ".parquet"), ignored);
    }
    Check(failures == 0, std::to_string(failures) + " label policy check(s) failed");
}

// Properties' "Dataset classes" for any label type: text counts its vocabulary,
// whole numbers from 0 are class indices (max + 1), the rest is a regression target.
// The split's totals are the requested shares rounded by largest remainder,
// and each class is within one row of its exact shares (TOFIX223 0.18): 100
// classes of 5 rows at 0.8 / 0.1 / 0.1 split 400 / 50 / 50, where flooring
// each class gave 400 / 0 / 100.
void TestSplitCountsAcrossClasses() {
    const auto tally = [](const std::vector<int8_t>& parts) {
        std::array<size_t, 3> totals{};
        for (const int8_t p : parts) ++totals[static_cast<size_t>(p)];
        return totals;
    };
    for (const bool shuffle : {false, true}) {
        std::vector<uint32_t> classes;
        for (uint32_t c = 0; c < 100; ++c)
            for (int i = 0; i < 5; ++i) classes.push_back(c);
        const auto parts = cyxwiz::AssignSplitPartitions(classes.size(), classes, 0.8f, 0.1f, 0.1f, shuffle, 7);
        Check(tally(parts) == std::array<size_t, 3>{400, 50, 50},
              "100 classes of 5 rows split 400 / 50 / 50 (got " + std::to_string(tally(parts)[0]) + " / " +
                  std::to_string(tally(parts)[1]) + " / " + std::to_string(tally(parts)[2]) + ")");
        std::vector<std::array<size_t, 3>> per_class(100, std::array<size_t, 3>{0, 0, 0});
        for (size_t row = 0; row < parts.size(); ++row) ++per_class[classes[row]][static_cast<size_t>(parts[row])];
        bool within_one = true;
        for (const auto& c : per_class) within_one = within_one && c[0] == 4 && c[1] + c[2] == 1;
        Check(within_one, "each class keeps 4 Train rows and gives its fifth to Validation or Test");
    }
    // Unstratified: 7 rows at 0.7 / 0.15 / 0.15 -> 5 / 1 / 1 (largest remainder).
    Check(tally(cyxwiz::AssignSplitPartitions(7, {}, 0.7f, 0.15f, 0.15f, false, 1)) == std::array<size_t, 3>{5, 1, 1},
          "7 rows at 0.7 / 0.15 / 0.15 split 5 / 1 / 1");
    // A whole Test dataset keeps every row in Test; a tiny set still trains.
    Check(tally(cyxwiz::AssignSplitPartitions(4, {}, 0.0f, 0.0f, 1.0f, false, 1)) == std::array<size_t, 3>{0, 0, 4},
          "a 0 / 0 / 1 split keeps every row in Test");
    Check(tally(cyxwiz::AssignSplitPartitions(2, {}, 0.1f, 0.45f, 0.45f, false, 1))[0] == 1,
          "Train gets at least one row when it has a share");
    // One class of 4 rows at 1/16 / 3/16 / 3/4 (exact in float): the class's
    // Test floor (3) outweighed the Train total, so the leftover row went to
    // Validation and Train was empty (0 / 1 / 3).
    {
        const std::vector<uint32_t> one_class(4, 0);
        const auto small = tally(cyxwiz::AssignSplitPartitions(4, one_class, 0.0625f, 0.1875f, 0.75f, false, 1));
        Check(small[0] >= 1 && small[0] + small[1] + small[2] == 4,
              "a small Train share still gets a row (got " + std::to_string(small[0]) + " / " +
                  std::to_string(small[1]) + " / " + std::to_string(small[2]) + ")");
    }
    // Which classes get the Validation row and which the Test row (equal
    // remainders) follows the seed, not the label order: it once was always
    // classes 0-49 to Validation and 50-99 to Test.
    {
        std::vector<uint32_t> classes;
        for (uint32_t c = 0; c < 100; ++c)
            for (int i = 0; i < 5; ++i) classes.push_back(c);
        const auto val_classes = [&](uint32_t seed) {
            const auto parts = cyxwiz::AssignSplitPartitions(classes.size(), classes, 0.8f, 0.1f, 0.1f, false, seed);
            std::vector<uint32_t> out;
            for (size_t row = 0; row < parts.size(); ++row)
                if (parts[row] == 1) out.push_back(classes[row]);
            return out;
        };
        const auto first = val_classes(7);
        std::vector<uint32_t> low_half;
        for (uint32_t c = 0; c < 50; ++c) low_half.push_back(c);
        Check(first.size() == 50 && first != low_half, "the Validation classes are not simply the first 50");
        Check(val_classes(7) == first, "the same seed picks the same Validation classes");
        Check(val_classes(8) != first, "another seed picks other Validation classes");
    }
}

void TestLabelClassCount() {
    arrow::Int32Builder ints;
    Check(ints.AppendValues({0, 3, 1, 3}).ok() && ints.AppendNull().ok(), "int append");
    arrow::BooleanBuilder flags;
    Check(flags.Append(true).ok() && flags.Append(false).ok() && flags.AppendNull().ok() && flags.AppendNull().ok() &&
              flags.Append(true).ok(),
          "bool append");
    arrow::StringBuilder text;
    for (const char* v : {"cat", "dog", "cat", "bird", "dog"}) Check(text.Append(v).ok(), "text append");
    arrow::Int64Builder negative;
    Check(negative.AppendValues({-1, 0, 1, 2, 3}).ok(), "negative append");
    arrow::Int32Builder nulls;
    Check(nulls.AppendNulls(5).ok(), "null append");
    std::shared_ptr<arrow::Array> int_array, flag_array, text_array, negative_array, null_array;
    Check(ints.Finish(&int_array).ok() && flags.Finish(&flag_array).ok() && text.Finish(&text_array).ok() &&
              negative.Finish(&negative_array).ok() && nulls.Finish(&null_array).ok(),
          "label finish");
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("index", arrow::int32()), arrow::field("whole_float", arrow::float32()),
                       arrow::field("price", arrow::float32()), arrow::field("flag", arrow::boolean()),
                       arrow::field("name", arrow::utf8()), arrow::field("delta", arrow::int64()),
                       arrow::field("empty", arrow::int32())}),
        {int_array, FinishFloatArray({0, 1, 2, 2, 1}), FinishFloatArray({0.5f, 1, 2, 3, 4}), flag_array, text_array,
         negative_array, null_array},
        5);
    // As the run's label policy reads them (TOFIX242 2.7f): {0, 3, 1, 3} is 3
    // different labels (it counted max + 1 = 4); -1..3 is 5 labels numbered in
    // number order (it was "not classes").
    Check(cyxwiz::LabelClassCount(table, "index") == std::optional<size_t>(3),
          "int labels {0, 3, 1, 3}: 3 classes (the policy's reading, not max + 1)");
    Check(cyxwiz::LabelClassCount(table, "whole_float") == std::optional<size_t>(3),
          "whole floats 0..2 are indices: 3 classes");
    Check(cyxwiz::LabelClassCount(table, "flag") == std::optional<size_t>(2), "booleans: 2 classes");
    Check(cyxwiz::LabelClassCount(table, "name") == std::optional<size_t>(3), "text: its 3 distinct values");
    Check(!cyxwiz::LabelClassCount(table, "price"), "fractional values are a regression target");
    Check(cyxwiz::LabelClassCount(table, "delta") == std::optional<size_t>(5),
          "whole numbers -1..3 are 5 classes numbered in number order");
    Check(!cyxwiz::LabelClassCount(table, "empty"), "an all-null column has no classes");
    Check(!cyxwiz::LabelClassCount(table, "missing"), "a missing column has no classes");

    // 1..3 and -1 / +1, as the policy trains them.
    arrow::Int32Builder one_to_three, plus_minus;
    Check(one_to_three.AppendValues({1, 2, 3, 2, 1}).ok() && plus_minus.AppendValues({-1, 1, 1, -1, 1}).ok(),
          "policy labels append");
    std::shared_ptr<arrow::Array> one_to_three_array, plus_minus_array;
    Check(one_to_three.Finish(&one_to_three_array).ok() && plus_minus.Finish(&plus_minus_array).ok(),
          "policy labels finish");
    const auto policy_table = arrow::Table::Make(
        arrow::schema({arrow::field("grade", arrow::int32()), arrow::field("sign", arrow::int32())}),
        {one_to_three_array, plus_minus_array}, 5);
    Check(cyxwiz::LabelClassCount(policy_table, "grade") == std::optional<size_t>(3),
          "1..3 is 3 classes (it counted max + 1 = 4)");
    Check(cyxwiz::LabelClassCount(policy_table, "sign") == std::optional<size_t>(2),
          "-1 / +1 is 2 classes (it was not classes)");
    Check(cyxwiz::LabelClassCount(policy_table, "grade") == std::optional<size_t>(3),
          "the same count again, from the kept pass");
}

// The feature importance targets (TOFIX242 2.7f, Q-b2): the classes the
// model's outputs stand for. A text target in the policy's order ("1", "2",
// "10" are 0, 1, 2; std::set order made them 0, 2, 1); a number target
// through the trained run's policy when it renumbered them (1..3 trained as
// 0..2), else as it is.
void TestAnalysisClassTargets() {
    const auto texts = cyxwiz::AnalysisClassTargets({"1", "2", "10", "2"}, /*text=*/true, nullptr);
    Check(texts == std::vector<double>({0, 1, 2, 1}),
          "texts 1, 2, 10 read 0, 1, 2 (the policy's order), 2 again 1");
    const auto names = cyxwiz::AnalysisClassTargets({"cat", "", "ant"}, /*text=*/true, nullptr);
    Check(names.size() == 3 && names[0] == 1 && std::isnan(names[1]) && names[2] == 0,
          "texts in sorted order; an empty cell has no class (NaN, left out of the analysis)");

    arrow::Int32Builder grades;
    Check(grades.AppendValues({1, 2, 3}).ok(), "grades append");
    std::shared_ptr<arrow::Array> grade_array;
    Check(grades.Finish(&grade_array).ok(), "grades finish");
    cyxwiz::LabelPass pass(cyxwiz::LabelMode::ClassIndex, "grade", 3);
    pass.Add(*std::make_shared<arrow::ChunkedArray>(grade_array));
    const auto renumbered = pass.Finish();
    const auto trained = cyxwiz::AnalysisClassTargets({"1", "2", "3"}, /*text=*/false, renumbered.get());
    Check(trained == std::vector<double>({0, 1, 2}), "1..3 after a run that renumbered them read 0, 1, 2");
    const auto raw = cyxwiz::AnalysisClassTargets({"1", "2", "3"}, /*text=*/false, nullptr);
    Check(raw == std::vector<double>({1, 2, 3}), "numbers without a trained policy are as they are");
    // -1 is a class (-1 / +1 labels as they are), not "missing"; a value the
    // trained run does not know has no class.
    const auto signs = cyxwiz::AnalysisClassTargets({"-1", "1", ""}, /*text=*/false, nullptr);
    Check(signs.size() == 3 && signs[0] == -1 && signs[1] == 1 && std::isnan(signs[2]),
          "-1 read as it is is a class; an empty number cell has no class");
    const auto unknown = cyxwiz::AnalysisClassTargets({"1", "7"}, /*text=*/false, renumbered.get());
    Check(unknown.size() == 2 && unknown[0] == 0 && std::isnan(unknown[1]),
          "a number the trained run does not know has no class (NaN)");

    // A panel guesses the type from the cells it sees. A trained text
    // vocabulary wins, even on a subset with only numeric-looking names.
    arrow::StringBuilder labels;
    for (const char* name : {"10", "2", "1"}) Check(labels.Append(name).ok(), "text label append");
    std::shared_ptr<arrow::Array> label_array;
    Check(labels.Finish(&label_array).ok(), "text label finish");
    cyxwiz::LabelPass text_pass(cyxwiz::LabelMode::ClassIndex, "label", 3);
    text_pass.Add(*label_array, int8_t{0});
    const auto vocabulary = text_pass.Finish();
    const auto subset = cyxwiz::AnalysisClassTargets({"10", "2", "02", "1"}, false, vocabulary.get());
    Check(subset[0] == 2 && subset[1] == 1 && std::isnan(subset[2]) && subset[3] == 0,
          "numeric-looking text labels keep the trained indices, with exact text lookup");
    cyxwiz::PreparationManifest saved;
    saved.label_policy = vocabulary;
    std::string error;
    const auto restored = cyxwiz::PreparationManifestFromJson(cyxwiz::PreparationManifestJson(saved), error);
    Check(restored && restored->label_policy, "checkpoint preserves the label policy: " + error);
    const auto restored_subset = cyxwiz::AnalysisClassTargets({"10", "2"}, false, restored->label_policy.get());
    Check(restored_subset == std::vector<double>({2, 1}), "a subset uses the saved classes after reload");

    cyxwiz::LabelPass identity(cyxwiz::LabelMode::ClassIndex, "label", 3);
    identity.Add(*FinishIntArray({0, 1, 2}), int8_t{0});
    const auto ids = identity.Finish();
    const auto mixed = cyxwiz::AnalysisClassTargets(
        {"1", "2x", "bogus", "1.2", "-1", "3", "1e500", "nan", "inf", "1.00000000000000001", "2.0"}, true, ids.get());
    Check(mixed.front() == 1 && mixed.back() == 2, "one malformed cell does not change the numeric policy");
    for (size_t i = 1; i + 1 < mixed.size(); ++i)
        Check(std::isnan(mixed[i]), "invalid or out-of-range class omitted at " + std::to_string(i));

    cyxwiz::LabelPass binary(cyxwiz::LabelMode::Binary, "label", 1);
    binary.Add(*FinishFloatArray({0.1f, 0.9f}), int8_t{0});
    const auto soft = cyxwiz::AnalysisClassTargets({"0.2", "0.5", "0.8", "1.1", "-1"}, false, binary.Finish().get());
    Check(soft[0] == 0 && soft[1] == 1 && soft[2] == 1 && std::isnan(soft[3]) && std::isnan(soft[4]),
          "binary soft truth follows Run Test's Float32 threshold and rejects invalid values");

    cyxwiz::LabelPolicy wide;
    wide.mode = cyxwiz::LabelMode::ClassIndex;
    wide.classes = {"9007199254740992", "9007199254740994"};
    wide.number_classes = {{9007199254740992.0, 0}, {9007199254740994.0, 1}};
    const auto large = cyxwiz::AnalysisClassTargets(
        {"9007199254740992", "9007199254740993", "9.007199254740993e15", "9007199254740994.0"}, false, &wide);
    Check(large[0] == 0 && std::isnan(large[1]) && std::isnan(large[2]) && large[3] == 1,
          "large numeric classes cannot alias a neighbor through double rounding");

    Check(cyxwiz::AnalysisNumberText(1.00000001) == "1.00000001" &&
              cyxwiz::AnalysisNumberText(0x1p63) == "9223372036854775808" &&
              cyxwiz::AnalysisNumberText(std::numeric_limits<double>::infinity()).empty(),
          "table analysis preserves the actual double rather than its rounded display text");

    const auto decimals = cyxwiz::AnalysisClassTargets(
        {"+.5e+1", "-2.", " 1", "1 ", "+ 1", "++1", "+-1", "--1", "0x1p0", "-0X2", "1e-500",
         "1e+", "1,5", std::string("1\0x", 3)}, false, nullptr);
    Check(decimals[0] == 5 && decimals[1] == -2, "signed decimal and scientific labels are accepted");
    for (size_t i = 2; i < decimals.size(); ++i)
        Check(std::isnan(decimals[i]), "non-decimal or malformed label omitted at " + std::to_string(i));

    const auto raw_values = cyxwiz::AnalysisClassTargets({"1.25", "2x", "1e500", "nan", "inf"}, false, nullptr);
    Check(raw_values[0] == 1.25 && std::isnan(raw_values[1]) && std::isnan(raw_values[2]) &&
              std::isnan(raw_values[3]) && std::isnan(raw_values[4]),
          "raw measurements preserve fractions and require a complete finite value");
}

// Features narrow before Normalize. Regression targets narrow after their
// fitted center and scale. A value unsuitable as an input can be a valid target.
void TestFeatureFloatRange(const std::filesystem::path& work_dir) {
    const auto doubles = [](double a, double b) {
        arrow::DoubleBuilder builder;
        Check(builder.Append(a).ok() && builder.Append(b).ok(), "two source doubles");
        std::shared_ptr<arrow::Array> values;
        Check(builder.Finish(&values).ok(), "finish source doubles");
        return values;
    };
    const double offset = 0x1p140, scale = 0x1p90;
    const auto schema = arrow::schema({
        arrow::field("x", arrow::float64()), arrow::field("wide", arrow::float64()),
        arrow::field("tiny", arrow::float64()), arrow::field("infinite", arrow::float32()),
        arrow::field("y", arrow::float64()), arrow::field("y_1", arrow::float64())});
    const auto table = arrow::Table::Make(schema, {
        doubles(0.0, (std::numeric_limits<float>::max)()), doubles(1, 1e80), doubles(2, -1e-90),
        FinishFloatArray({3, -std::numeric_limits<float>::infinity()}),
        doubles(offset, offset + scale), doubles(0, 1e-90)});
    const auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "feature_float_range");
    const auto path = work_dir / "feature_float_range.parquet";
    WriteParquetWithRowGroupSize(*dataset, path.string(), 2);
    const auto disk = cyxwiz::ParquetBackedDataset::Open(path.string(), "feature_float_range_disk");
    Check(disk != nullptr, "open feature range fixture");
    const auto check = [](cyxwiz::IBatcher& batcher, bool streamed) {
        const std::vector<std::string> bad = {"wide", "tiny", "infinite"};
        auto transform = cyxwiz::test::FloatTargets(2);
        transform.target_offsets = {0x1p140, 0.0};
        transform.target_scales = {0x1p90, 1e-90};
        const auto accepted = [&] {
            transform.excluded_columns = bad;
            batcher.SetRoleTransform(transform);
            const auto row = batcher.GetSourceSamples({1});
            Check(row && row->data.NumElements() == 1 && row->data.ReadData<float>()[0] == (std::numeric_limits<float>::max)(),
                  "unselected out-of-range features stay out");
            const auto* targets = row->labels.ReadData<float>();
            Check(row->labels.NumElements() == 2 && targets[0] == 1.0f && targets[1] == 1.0f,
                  "both regression targets are transformed before narrowing");
        };
        accepted();
        for (const auto& name : bad) {
            transform.excluded_columns.clear();
            for (const auto& other : bad)
                if (other != name) transform.excluded_columns.push_back(other);
            batcher.SetRoleTransform(transform);
            if (streamed)
                Check(batcher.GetSourceSamples({0}).has_value(), "streaming checks only rows being read");
            std::string error;
            try {
                (void)batcher.GetSourceSamples({1});
            } catch (const std::exception& e) {
                error = e.what();
            }
            Check(error.find(name) != std::string::npos && error.find("Float32") != std::string::npos,
                  "refuse feature " + name + " before Float32 gather, got " + error);
        }
        accepted();
    };
    cyxwiz::ArrowDatasetBatcher memory(dataset, "y", 2, false, 1.0f, true, "", 0, 4);
    check(memory, false);
    memory.SetDeviceResidentFeatures(false);
    check(memory, false);
    cyxwiz::ParquetArrowBatcher streamed(disk, "y", 2, false, 1.0f, true, "", 0, 4);
    check(streamed, true);
}

// The model's inputs by name are what the batchers feed: every label of a
// continuous target (y, y_1), the partition column and the role-excluded
// columns stay out, by the one selection (label_column_resolver.h).
void TestFeatureNamesMatchBatchers(const std::filesystem::path& work_dir) {
    const std::vector<float> x1 = {0, 1, 2, 3, 4, 5, 6, 7}, x2 = {7, 6, 5, 4, 3, 2, 1, 0};
    const std::vector<float> y = {0.5f, 1, 1.5f, 2, 2.5f, 3, 3.5f, 4}, y1 = {1, 2, 3, 4, 5, 6, 7, 8};
    auto schema = arrow::schema({arrow::field("x1", arrow::float32()), arrow::field("y", arrow::float32()),
                                 arrow::field("fold", arrow::int8()), arrow::field("x2", arrow::float32()),
                                 arrow::field("y_1", arrow::float32()), arrow::field("id", arrow::int32())});
    auto table = arrow::Table::Make(schema, {FinishFloatArray(x1), FinishFloatArray(y),
                                             FinishInt8Array({0, 0, 0, 0, 0, 0, 0, 0}), FinishFloatArray(x2),
                                             FinishFloatArray(y1), FinishIntArray({10, 11, 12, 13, 14, 15, 16, 17})});
    auto dataset = std::make_shared<cyxwiz::ArrowDataset>(table, "feature_names_targets");
    const std::vector<std::string> features = {"x1", "x2"};

    // A batcher with a named partition column, two targets and a role.
    cyxwiz::ArrowDatasetBatcher direct(dataset, "y", 4, false, 1.0f, true, "fold", 0);
    direct.SetRoleTransform(cyxwiz::test::Excluding(cyxwiz::test::FloatTargets(2), {"id"}));
    Check(direct.FeatureColumnNames() == features &&
              cyxwiz::NumericBatchFeatureColumnNames(schema, {1, 4}, "fold", {"id"}) == features,
          "a named partition column, y, y_1 and the id stay out of the Arrow batcher and of the selection");
    const auto parquet_path = work_dir / "cyxwiz_feature_names_targets.parquet";
    WriteParquetWithRowGroupSize(*dataset, parquet_path.string(), 4);
    {
        auto disk = cyxwiz::ParquetBackedDataset::Open(parquet_path.string(), "feature_names_targets_disk");
        cyxwiz::ParquetArrowBatcher on_disk(disk, "y", 4, false, 1.0f, true, "fold", 0);
        on_disk.SetRoleTransform(cyxwiz::test::Excluding(cyxwiz::test::FloatTargets(2), {"id"}));
        Check(on_disk.FeatureColumnNames() == features, "the Parquet batcher reads x1, x2 too");

        // The training batchers of a two-target regressor, and the names the
        // model's inputs are given (Feature Importance, the decision boundary).
        auto config = MakeConfig();
        config.loss_type = gui::NodeType::MSELoss;
        config.output_size = 2;
        config.excluded_feature_columns = {"id"};
        const auto names = cyxwiz::TrainingFeatureColumnNames(config, schema, "y");
        Check(names == std::vector<std::string>({"x1", "fold", "x2"}),
              "the model's inputs: y and y_1 are its targets, the id is kept out");
        auto memory = cyxwiz::BuildArrowTrainingBatchers(config, dataset, "y", 4);
        Check(memory.arrow_train->FeatureColumnNames() == names && memory.arrow_test->FeatureColumnNames() == names,
              "the Arrow training batchers read the same columns");
        auto parquet = cyxwiz::BuildParquetTrainingBatchers(config, disk, "y", 4);
        Check(parquet.parquet_train->FeatureColumnNames() == names, "the Parquet training batchers read the same columns");
        Check(cyxwiz::ResolveTabularTrainingInputSize(config, schema, "y").input_size == names.size(),
              "the input width is their count");
    }
    std::filesystem::remove(parquet_path);
}

int main(int argc, char** argv) {
    if (!cyxwiz::test::BeginOracleTest("test_training_batcher_setup")) return 1;
    namespace fs = std::filesystem;

    const auto training_core_fixture = LoadTrainingCoreFixture(
        argc > 0 ? fs::path(argv[0]) : fs::path{});

    Check(cyxwiz::ClampNumWorkersToPlatform(-3) == 0,
          "negative workers should normalize to single-threaded");
    Check(cyxwiz::ClampNumWorkersToPlatform(0) == 0,
          "zero workers should remain single-threaded");
    Check(cyxwiz::ClampNumWorkersToPlatform(cyxwiz::GetDefaultNumWorkers() + 64) ==
              cyxwiz::GetDefaultNumWorkers(),
          "oversized workers should clamp to platform default");

    // Four numeric features, the label, a text column and the run's row
    // partition (TOFIX178 S0-g2): the model reads the four features, as the
    // batcher does (it was every column but one: 6, and a Linear layer of
    // the wrong width).
    const auto tabular_schema = arrow::schema(
        {arrow::field("f0", arrow::float64()), arrow::field("f1", arrow::float32()),
         arrow::field("f2", arrow::int64()), arrow::field("note", arrow::utf8()),
         arrow::field("f3", arrow::int32()), arrow::field("label", arrow::int32()),
         arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8())});
    auto tabular_resolution =
        cyxwiz::ResolveTabularTrainingInputSize(MakeConfig(), tabular_schema, "label");
    Check(tabular_resolution.input_size == 4,
          "tabular input size counts the numeric features, not the label, text or partition: " +
              std::to_string(tabular_resolution.input_size));
    Check(!tabular_resolution.used_compiled_override,
          "tabular input size should not use compiled override");
    Check(tabular_resolution.has_separate_label_column,
          "tabular multi-column data should report a separate label column");
    // The Data Input's roles keep columns out (TOFIX129 D7a G1): an ID role on
    // f2 and Ignore on f3 leave two features.
    auto roles_config = MakeConfig();
    roles_config.excluded_feature_columns = {"f2", "f3", "label"};
    Check(cyxwiz::ResolveTabularTrainingInputSize(roles_config, tabular_schema, "label").input_size == 2,
          "column roles keep f2 and f3 out of the input width");

    auto single_col_resolution = cyxwiz::ResolveTabularTrainingInputSize(
        MakeConfig(), arrow::schema({arrow::field("x", arrow::float64())}), "");
    Check(single_col_resolution.input_size == 1,
          "single-column input size should use the only column");
    Check(!single_col_resolution.has_separate_label_column,
          "single-column data should not report a separate label column");

    auto ts_config = MakeConfig();
    ts_config.is_time_series = true;
    ts_config.input_size = 12;
    auto ts_resolution =
        cyxwiz::ResolveTabularTrainingInputSize(ts_config, tabular_schema, "label");
    Check(ts_resolution.input_size == 12,
          "time-series input size should preserve GraphCompiler override");
    Check(ts_resolution.used_compiled_override,
          "time-series input size should mark compiled override");

    auto batchers = cyxwiz::BuildArrowTrainingBatchers(
        MakeConfig(),
        MakeDataset(),
        "label",
        /*batch_size=*/2);

    Check(batchers.arrow_train != nullptr, "train Arrow batcher should be owned");
    Check(batchers.arrow_val != nullptr, "val Arrow batcher should be owned");
    Check(batchers.train == batchers.arrow_train.get(), "train pointer should target train owner");
    Check(batchers.val == batchers.arrow_val.get(), "val pointer should target val owner");
    Check(batchers.num_train_samples == 3, "train split should contain 3 samples");

    auto batch = batchers.train->GetNextBatch();
    Check(batch.IsValid(), "train batch should be valid");
    Check(batch.data.Shape().size() == 2, "feature tensor should be 2D");
    Check(batch.data.Shape()[0] == 2, "batch dimension should be 2");
    Check(batch.data.Shape()[1] == 2, "feature width should be 2");
    Check(batch.labels.Shape() == std::vector<size_t>{2} && batch.labels.GetDataType() == cyxwiz::DataType::Int32,
          "Cross Entropy labels should be int class indices, one per row");

    auto prefetch_config = MakeConfig();
    prefetch_config.prefetch_factor = 2;
    auto prefetch_batchers = cyxwiz::BuildArrowTrainingBatchers(
        prefetch_config,
        MakeDataset(),
        "label",
        /*batch_size=*/2);
    Check(prefetch_batchers.prefetch_train != nullptr,
          "prefetch train wrapper should be owned when prefetch_factor is positive");
    Check(prefetch_batchers.prefetch_val != nullptr,
          "prefetch val wrapper should be owned when prefetch_factor is positive");
    Check(prefetch_batchers.train == prefetch_batchers.prefetch_train.get(),
          "train pointer should target prefetch wrapper");
    Check(prefetch_batchers.train != prefetch_batchers.arrow_train.get(),
          "prefetch wrapper should sit in front of Arrow train batcher");
    Check(prefetch_batchers.num_train_samples == 3,
          "prefetch train split should preserve sample count");
    auto prefetch_first = prefetch_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(prefetch_first, 2, 2, 0, "prefetch Arrow first");
    auto prefetch_second = prefetch_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(prefetch_second, 1, 2, 0, "prefetch Arrow second");
    auto prefetch_end = prefetch_batchers.train->GetNextBatch();
    Check(!prefetch_end.IsValid(),
          "prefetch train should return an invalid batch after epoch end");
    Check(prefetch_batchers.train->IsEpochComplete(),
          "prefetch train should complete after queued batches are consumed");
    prefetch_batchers.train->Reset();
    auto prefetch_after_reset = prefetch_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(prefetch_after_reset, 2, 2, 0,
                               "prefetch Arrow after reset");

    auto explicit_split_config = MakeConfig();
    explicit_split_config.has_data_split = true;
    explicit_split_config.train_ratio = 0.50f;
    explicit_split_config.val_ratio = 0.25f;
    explicit_split_config.test_ratio = 0.25f;
    auto explicit_split_batchers = cyxwiz::BuildArrowTrainingBatchers(
        explicit_split_config,
        MakeMultiGroupDataset(),
        "label",
        /*batch_size=*/2);
    // The shared split rule's counts (TOFIX228 1.6, ORA-23): 6 rows at
    // 0.5 / 0.25 / 0.25 are 3 / 1.5 / 1.5, and the half row left over goes to
    // Validation first (its tie order), as a pipeline-marked run splits them;
    // the batchers' floor slicing once gave 3 / 1 / 2.
    Check(explicit_split_batchers.num_train_samples == 3,
          "explicit Arrow DataSplit train split should contain 3 samples");
    Check(explicit_split_batchers.num_val_samples == 2,
          "explicit Arrow DataSplit val split should contain 2 samples");
    Check(explicit_split_batchers.num_test_samples == 1,
          "explicit Arrow DataSplit test split should contain 1 held-out sample");

    // Validation 0 with a Test share (TOFIX157): the rows after Train are
    // the Test set, and Validation is empty.
    auto test_only_config = explicit_split_config;
    test_only_config.val_ratio = 0.0f;
    test_only_config.test_ratio = 0.50f;
    auto test_only_batchers = cyxwiz::BuildArrowTrainingBatchers(
        test_only_config, MakeMultiGroupDataset(), "label", /*batch_size=*/2);
    Check(test_only_batchers.num_train_samples == 3 &&
              test_only_batchers.num_val_samples == 0 &&
              test_only_batchers.num_test_samples == 3,
          "Arrow DataSplit with Validation 0 should test the rows after Train");

    auto stratified_split_config = MakeConfig();
    stratified_split_config.has_data_split = true;
    stratified_split_config.train_ratio = 0.50f;
    stratified_split_config.val_ratio = 0.25f;
    stratified_split_config.test_ratio = 0.25f;
    stratified_split_config.stratified = true;
    stratified_split_config.split_seed = 7;
    stratified_split_config.shuffle = false;
    auto stratified_batchers = cyxwiz::BuildArrowTrainingBatchers(
        stratified_split_config,
        MakeStratifiedDataset(),
        "label",
        /*batch_size=*/3);
    Check(stratified_batchers.num_train_samples == 6,
          "stratified Arrow DataSplit train split should contain 6 samples");
    Check(stratified_batchers.num_val_samples == 3,
          "stratified Arrow DataSplit val split should contain 3 samples");
    Check(stratified_batchers.num_test_samples == 3,
          "stratified Arrow DataSplit test split should contain 3 samples");
    auto stratified_train_counts =
        CountOneHotLabels(*stratified_batchers.train, 2, "stratified train");
    auto stratified_val_counts =
        CountOneHotLabels(*stratified_batchers.val, 2, "stratified val");
    auto stratified_test_counts =
        CountOneHotLabels(*stratified_batchers.test, 2, "stratified test");
    Check(stratified_train_counts == std::vector<size_t>({4, 2}),
          "stratified train split should preserve 2:1 class ratio");
    Check(stratified_val_counts == std::vector<size_t>({2, 1}),
          "stratified val split should preserve 2:1 class ratio");
    Check(stratified_test_counts == std::vector<size_t>({2, 1}),
          "stratified test split should preserve 2:1 class ratio");

    auto balanced_loader_config = MakeConfig();
    balanced_loader_config.train_ratio = 0.75f;
    balanced_loader_config.shuffle = false;
    balanced_loader_config.balance_classes = true;
    balanced_loader_config.balance_mode = "oversample";
    balanced_loader_config.balance_target = "max";
    balanced_loader_config.balance_seed = 11;
    auto balanced_batchers = cyxwiz::BuildArrowTrainingBatchers(
        balanced_loader_config,
        MakeStratifiedDataset(),
        "label",
        /*batch_size=*/4);
    Check(balanced_batchers.num_train_samples == 16,
          "balanced Arrow oversampling should expand train split to max class count per class");
    Check(balanced_batchers.num_val_samples == 3,
          "balanced Arrow oversampling should not alter validation split");
    Check(balanced_batchers.num_test_samples == 0,
          "balanced Arrow oversampling should not create test samples");
    auto balanced_train_counts =
        CountOneHotLabels(*balanced_batchers.train, 2, "balanced train");
    Check(balanced_train_counts == std::vector<size_t>({8, 8}),
          "balanced Arrow oversampling should equalize train class counts");
    {
        auto replay_config = balanced_loader_config;
        replay_config.shuffle = true;
        replay_config.balance_mode = "weighted_sampler";
        std::vector<cyxwiz::TrainingBatcherSet> kept;
        kept.reserve(2);
        CheckBalancedEpochReplays("Arrow weighted sampler", [&]() {
            kept.push_back(cyxwiz::BuildArrowTrainingBatchers(replay_config, MakeStratifiedDataset(), "label", 4));
            return kept.back().train;
        });
        auto sparse_replay = MakeConfig();
        sparse_replay.has_data_split = true;
        sparse_replay.train_ratio = 2.0f / 3.0f;
        sparse_replay.val_ratio = 1.0f / 6.0f;
        sparse_replay.test_ratio = 1.0f / 6.0f;
        sparse_replay.stratified = true;  // Train holds both classes, so the sampler draws
        sparse_replay.split_seed = 5;
        sparse_replay.dataset_roles.policy.shuffle = true;  // a shuffled split, as when it followed config.shuffle
        sparse_replay.shuffle = true;
        sparse_replay.balance_classes = true;
        sparse_replay.balance_mode = "weighted_sampler";
        sparse_replay.balance_target = "max";
        sparse_replay.balance_seed = 11;
        std::vector<cyxwiz::TrainingBatcherSet> sparse_kept;
        sparse_kept.reserve(2);
        CheckBalancedEpochReplays("sparse weighted sampler", [&]() {
            sparse_kept.push_back(
                cyxwiz::BuildSparseTrainingBatchers(sparse_replay, MakeSparseDataset("sparse_replay"), 2));
            return sparse_kept.back().train;
        });
    }

    auto stale_target_config = balanced_loader_config;
    stale_target_config.target.required_by_objective = true;
    stale_target_config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    stale_target_config.target.value_kind = cyxwiz::TargetValueKind::Categorical;
    stale_target_config.target.primary_column = "status";
    stale_target_config.target.width = 1;
    // The compiled target names a column the table does not have (`status`,
    // renamed or removed since): the build is refused with its name. It once
    // went on with the table's `label` column, taken by its name (TRN-10).
    {
        std::string refusal;
        try {
            (void)cyxwiz::BuildArrowTrainingBatchers(stale_target_config, MakeStratifiedDataset(), "label",
                                                     /*batch_size=*/4);
        } catch (const std::exception& e) {
            refusal = e.what();
        }
        Check(refusal.find("'status'") != std::string::npos && refusal.find("x0, x1, label") != std::string::npos,
              "a target column the table lacks is refused with its name and the table's columns, not replaced "
              "by `label`: " + refusal);
    }

    auto weighted_sampler_config = MakeConfig();
    weighted_sampler_config.train_ratio = 0.75f;
    weighted_sampler_config.shuffle = false;
    weighted_sampler_config.balance_classes = true;
    weighted_sampler_config.balance_mode = "weighted_sampler";
    weighted_sampler_config.balance_target = "max";
    weighted_sampler_config.balance_seed = 19;
    auto weighted_sampler_batchers = cyxwiz::BuildArrowTrainingBatchers(
        weighted_sampler_config,
        MakeStratifiedDataset(),
        "label",
        /*batch_size=*/4);
    Check(weighted_sampler_batchers.num_train_samples == 9,
          "weighted sampler should preserve the configured Train epoch length");
    Check(weighted_sampler_batchers.train->GetNumBatches() == 3,
          "weighted sampler should preserve the configured optimizer-update count");
    Check(weighted_sampler_batchers.num_val_samples == 3,
          "weighted sampler should not alter validation split");
    Check(weighted_sampler_batchers.num_test_samples == 0,
          "weighted sampler should not create test samples");
    auto weighted_labels = CollectOneHotLabels(
        *weighted_sampler_batchers.train, 2, "weighted sampler train");
    auto weighted_sampler_batchers_repeat = cyxwiz::BuildArrowTrainingBatchers(
        weighted_sampler_config,
        MakeStratifiedDataset(),
        "label",
        /*batch_size=*/4);
    auto weighted_labels_repeat = CollectOneHotLabels(
        *weighted_sampler_batchers_repeat.train, 2, "weighted sampler repeat");
    Check(weighted_labels == weighted_labels_repeat,
          "weighted sampler should be deterministic for a fixed balance_seed");
    size_t weighted_minority_count = 0;
    for (size_t label : weighted_labels) {
        if (label == 1) {
            ++weighted_minority_count;
        }
    }
    Check(weighted_minority_count > 1,
          "weighted sampler should sample minority class rows with replacement");
    TestWeightedSamplerPyTorchDistribution(training_core_fixture);

    auto wide_sampler_config = MakeConfig();
    wide_sampler_config.train_ratio = 0.8f;
    wide_sampler_config.val_ratio = 0.1f;
    wide_sampler_config.test_ratio = 0.1f;
    wide_sampler_config.has_data_split = true;
    wide_sampler_config.stratified = true;
    wide_sampler_config.dataset_roles.policy.shuffle = true;  // a shuffled split, as when it followed config.shuffle
    wide_sampler_config.shuffle = true;
    wide_sampler_config.split_seed = 42;
    wide_sampler_config.balance_classes = true;
    wide_sampler_config.balance_mode = "weighted_sampler";
    wide_sampler_config.balance_target = "median";
    wide_sampler_config.balance_seed = 42;
    wide_sampler_config.prefetch_factor = 0;
    auto wide_batchers = cyxwiz::BuildArrowTrainingBatchers(
        wide_sampler_config,
        MakeWideStratifiedDataset(),
        "label",
        /*batch_size=*/8);
    Check(wide_batchers.num_train_samples > 0,
          "wide weighted sampler should create train samples");
    Check(wide_batchers.num_val_samples > 0,
          "wide weighted sampler should create validation samples");
    auto wide_first_batch = wide_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(wide_first_batch, 8, 8000, 0,
                               "wide weighted sampler first batch");

    auto balanced_loss_config = MakeConfig();
    balanced_loss_config.train_ratio = 0.75f;
    balanced_loss_config.output_size = 2;
    balanced_loss_config.loss_type = gui::NodeType::CrossEntropyLoss;
    balanced_loss_config.loss_params["class_weight"] = "balanced";
    MarkLabelColumnTarget(balanced_loss_config, "label");
    // The run's label policy counts the Train rows' classes and works the
    // weights out once (TOFIX242 2.4c); the configuration is not rewritten.
    const auto balanced_loss_batchers = cyxwiz::BuildArrowTrainingBatchers(
        balanced_loss_config,MakeStratifiedDataset(), "label", /*batch_size=*/4);
    Check(balanced_loss_config.loss_params["class_weight"] == "balanced" &&
              !balanced_loss_config.loss_params.contains("class_weights"),
          "the run's configuration keeps class_weight=balanced");
    Check(balanced_loss_batchers.label_policy &&
              balanced_loss_batchers.label_policy->class_weights == std::vector<float>({0.5625f, 4.5f}),
          "balanced class weights in the label policy use n_samples / (n_classes * class_count)");
    // The request picks class-index targets before the weights exist, as
    // manual weights do: the weighted loss is then PyTorch's weighted mean
    // (sum w_y l / sum w_y), not a mean over one-hot rows.
    {
        auto balanced_batch = balanced_loss_batchers.train->GetNextBatch();
        Check(balanced_batch.labels.GetDataType() == cyxwiz::DataType::Int32 &&
                  balanced_batch.labels.Shape() == std::vector<size_t>({balanced_batch.size}),
              "balanced class weights read class-index targets in memory");
    }

    auto stratified_loss_config = MakeConfig();
    stratified_loss_config.has_data_split = true;
    stratified_loss_config.train_ratio = 0.50f;
    stratified_loss_config.val_ratio = 0.25f;
    stratified_loss_config.test_ratio = 0.25f;
    stratified_loss_config.stratified = true;
    stratified_loss_config.split_seed = 7;
    stratified_loss_config.shuffle = false;
    stratified_loss_config.output_size = 2;
    stratified_loss_config.loss_type = gui::NodeType::CrossEntropyLoss;
    stratified_loss_config.loss_params["class_weight"] = "balanced";
    MarkLabelColumnTarget(stratified_loss_config, "label");
    const auto stratified_loss_batchers = cyxwiz::BuildArrowTrainingBatchers(
        stratified_loss_config, MakeStratifiedDataset(), "label", /*batch_size=*/4);
    Check(stratified_loss_batchers.label_policy &&
              stratified_loss_batchers.label_policy->class_weights == std::vector<float>({0.75f, 1.5f}),
          "stratified balanced class weights use the stratified Train counts");

    auto high_worker_config = MakeConfig();
    high_worker_config.num_workers = cyxwiz::GetDefaultNumWorkers() + 64;
    auto high_worker_batchers = cyxwiz::BuildArrowTrainingBatchers(
        high_worker_config,
        MakeDataset(),
        "label",
        /*batch_size=*/2);
    auto high_worker_batch = high_worker_batchers.train->GetNextBatch();
    Check(high_worker_batch.loader.allowed == cyxwiz::GetDefaultNumWorkers() &&
          high_worker_batch.loader.helpers == (cyxwiz::GetDefaultNumWorkers() > 1 ? 2 : 0) &&
          high_worker_batch.loader.conversion_ms >= 0 && high_worker_batch.loader.capacity == 0,
          "Arrow reports actual helpers and no producer for a direct request");
    Check(high_worker_batch.IsValid(),
          "oversized worker config should still produce a valid batch");

    const fs::path parquet_path =
        fs::temp_directory_path() / "cyxwiz_training_batcher_setup.parquet";
    const fs::path ts_parquet_path =
        fs::temp_directory_path() / "cyxwiz_training_batcher_setup_ts.parquet";
    const fs::path multi_step_ts_parquet_path =
        fs::temp_directory_path() /
        "cyxwiz_training_batcher_setup_ts_multistep.parquet";
    const fs::path multi_parquet_path =
        fs::temp_directory_path() / "cyxwiz_training_batcher_setup_multi.parquet";
    const fs::path multi_ts_parquet_path =
        fs::temp_directory_path() / "cyxwiz_training_batcher_setup_ts_multi.parquet";
    fs::remove(parquet_path);
    fs::remove(ts_parquet_path);
    fs::remove(multi_step_ts_parquet_path);
    fs::remove(multi_parquet_path);
    fs::remove(multi_ts_parquet_path);

    auto parquet_source = MakeDataset();
    Check(parquet_source->ExportParquet(parquet_path.string()),
          "tabular Arrow table should export to Parquet");
    auto parquet_dataset = cyxwiz::ParquetBackedDataset::Open(
        parquet_path.string(), "batcher_setup_parquet");
    Check(parquet_dataset != nullptr, "tabular Parquet dataset should open");
    auto parquet_batchers = cyxwiz::BuildParquetTrainingBatchers(
        MakeConfig(),
        parquet_dataset,
        "label",
        /*batch_size=*/2);
    Check(parquet_batchers.parquet_train != nullptr,
          "train Parquet batcher should be owned");
    Check(parquet_batchers.parquet_val != nullptr,
          "val Parquet batcher should be owned");
    Check(parquet_batchers.train == parquet_batchers.parquet_train.get(),
          "train pointer should target Parquet train owner");
    auto parquet_batch = parquet_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(parquet_batch, 2, 2, 0, "tabular Parquet");
    {
        auto balanced_parquet_config = MakeConfig();
        balanced_parquet_config.loss_type = gui::NodeType::CrossEntropyLoss;
        balanced_parquet_config.loss_params["class_weight"] = "balanced";
        auto balanced_parquet =
            cyxwiz::BuildParquetTrainingBatchers(balanced_parquet_config, parquet_dataset, "label", /*batch_size=*/2);
        auto balanced_batch = balanced_parquet.train->GetNextBatch();
        Check(balanced_batch.labels.GetDataType() == cyxwiz::DataType::Int32 &&
                  balanced_batch.labels.Shape() == std::vector<size_t>({balanced_batch.size}),
              "balanced class weights read class-index targets from Parquet");
    }

    // Validation 0 with a Test share on disk, as in memory.
    auto parquet_test_only_config = MakeConfig();
    parquet_test_only_config.has_data_split = true;
    parquet_test_only_config.train_ratio = 0.50f;
    parquet_test_only_config.val_ratio = 0.0f;
    parquet_test_only_config.test_ratio = 0.50f;
    auto parquet_test_only = cyxwiz::BuildParquetTrainingBatchers(
        parquet_test_only_config, parquet_dataset, "label", /*batch_size=*/2);
    const size_t parquet_rows = static_cast<size_t>(parquet_source->GetArrowTable()->num_rows());
    Check(parquet_test_only.num_val_samples == 0 && parquet_test_only.num_test_samples > 0 &&
              parquet_test_only.num_train_samples + parquet_test_only.num_test_samples == parquet_rows,
          "Parquet DataSplit with Validation 0 should test the rows after Train");

    auto parquet_prefetch_config = MakeConfig();
    parquet_prefetch_config.prefetch_factor = 2;
    auto parquet_prefetch_batchers = cyxwiz::BuildParquetTrainingBatchers(
        parquet_prefetch_config,
        parquet_dataset,
        "label",
        /*batch_size=*/2);
    Check(parquet_prefetch_batchers.prefetch_train != nullptr,
          "prefetch train wrapper should be owned for Parquet");
    Check(parquet_prefetch_batchers.train == parquet_prefetch_batchers.prefetch_train.get(),
          "Parquet train pointer should target prefetch wrapper");
    Check(parquet_prefetch_batchers.train != parquet_prefetch_batchers.parquet_train.get(),
          "Parquet prefetch wrapper should sit in front of train batcher");
    // The disk split is row-level (TOFIX154): 75% of 4 rows is 3, as in memory.
    Check(parquet_prefetch_batchers.num_train_samples == 3,
          "Parquet prefetch train split should preserve sample count");
    auto parquet_prefetch_first = parquet_prefetch_batchers.train->GetNextBatch();
    const auto& queue = parquet_prefetch_first.loader;
    Check(queue.parquet && queue.capacity > 0 && queue.ready >= 0 && queue.ready <= queue.capacity &&
          queue.wait_ms >= 0 && (queue.ready == 0 || queue.wait_ms == 0) && queue.producer_ms >= 0 &&
          queue.conversion_ms >= 0, "Parquet carries producer and consumer measurements on the same batch");
    CheckFeatureAndLabelShapes(parquet_prefetch_first, 2, 2, 0,
                               "prefetch Parquet first");
    auto parquet_prefetch_second = parquet_prefetch_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(parquet_prefetch_second, 1, 2, 0,
                               "prefetch Parquet second");
    auto parquet_prefetch_end = parquet_prefetch_batchers.train->GetNextBatch();
    Check(!parquet_prefetch_end.IsValid(),
          "Parquet prefetch train should return invalid batch after epoch end");
    Check(parquet_prefetch_batchers.train->IsEpochComplete(),
          "Parquet prefetch train should complete after queued batches are consumed");
    parquet_prefetch_batchers.train->Reset();
    auto parquet_prefetch_after_reset = parquet_prefetch_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(parquet_prefetch_after_reset, 2, 2, 0,
                               "prefetch Parquet after reset");

    auto resolved_prefetch_source = cyxwiz::BuildArrowTrainingBatchers(
        parquet_prefetch_config,
        MakeDataset(),
        "label",
        /*batch_size=*/2);
    auto resolved_prefetch = cyxwiz::TakeRoleBatchers(
        std::move(resolved_prefetch_source));
    Check(resolved_prefetch.train != nullptr &&
              resolved_prefetch.train->GetNumSamples() == 3,
          "resolved-role handoff must retain the prefetch source lifetime");
    auto resolved_prefetch_batch = resolved_prefetch.train->GetNextBatch();
    CheckFeatureAndLabelShapes(resolved_prefetch_batch, 2, 2, 0,
                               "resolved-role prefetch handoff");

    cyxwiz::ResolvedTabularDatasets resolved_datasets;
    resolved_datasets.train_arrow = MakeDataset();
    resolved_datasets.test_parquet = parquet_dataset;

    auto external_role_config = MakeConfig();
    external_role_config.has_data_split = true;
    external_role_config.prefetch_factor = 2;
    external_role_config.dataset_roles.train = {
        "resolved_train_arrow", "label", 1, true};
    external_role_config.dataset_roles.test = {
        "resolved_test_parquet", "label", 2, true};
    external_role_config.dataset_roles.policy.train_ratio = 0.75f;
    external_role_config.dataset_roles.policy.dev_ratio = 0.25f;
    external_role_config.dataset_roles.policy.test_ratio = 0.0f;
    external_role_config.dataset_roles.policy.seed = 17;
    auto resolved_build = cyxwiz::BuildResolvedTabularTrainingBatchers(
        external_role_config, resolved_datasets, /*batch_size=*/2);
    Check(resolved_build.ok(), resolved_build.error_message);
    Check(resolved_build.batchers.arrow_train != nullptr &&
              resolved_build.batchers.parquet_test != nullptr,
          "typed partition builder should support mixed Arrow Train and Parquet Test");
    Check(resolved_build.batchers.num_train_samples == 3 &&
              resolved_build.batchers.num_val_samples == 1 &&
              resolved_build.batchers.num_test_samples == 4,
          "typed partition builder must derive Dev only and preserve every external Test row");
    Check(external_role_config.dataset_roles.manifest.train_rows == 3 &&
              external_role_config.dataset_roles.manifest.dev_rows == 1 &&
              external_role_config.dataset_roles.manifest.test_rows == 4 &&
              external_role_config.dataset_roles.manifest.manifest_fingerprint.size() == 16,
          "typed partition builder must finalize exact runtime rows and manifest identity");
    Check(resolved_build.batchers.prefetch_train != nullptr &&
              resolved_build.batchers.prefetch_test != nullptr,
          "typed partition builder should attach prefetch only after final role assembly");
    auto resolved_external_role = cyxwiz::TakeRoleBatchers(
        std::move(resolved_build.batchers));
    Check(resolved_external_role.test != nullptr &&
              resolved_external_role.test->GetNumSamples() == 4,
          "typed external Test handoff must retain its Parquet owner");
    // Whole supplied tables use a Train reader even when bound to the Test pin.
    Check(resolved_external_role.test->SourceSamplePart(0) == cyxwiz::BatcherPhase::Train,
          "supplied Parquet fixture must exercise the internal Train reader");
    const cyxwiz::sample_trace::Sources readers{resolved_external_role.train.get(),
        resolved_external_role.dev.get(), resolved_external_role.test.get()};
    Check(cyxwiz::sample_trace::BoundRole(readers, readers[2], 0) == 2,
          "the graph Test binding takes priority over its internal Train phase");
    Check(cyxwiz::sample_trace::BoundRole(readers, readers[2], 4) == -1,
          "an absent supplied row must not borrow the role of a training row");
    auto resolved_external_test_batch =
        resolved_external_role.test->GetNextBatch();
    CheckFeatureAndLabelShapes(resolved_external_test_batch, 2, 2, 0,
                               "typed external Test prefetch handoff");

    auto train_only_config = MakeConfig();
    train_only_config.dataset_roles.train = {
        "train_only_arrow", "label", 10, true};
    train_only_config.dataset_roles.policy.train_ratio = 0.5f;
    train_only_config.dataset_roles.policy.dev_ratio = 0.25f;
    train_only_config.dataset_roles.policy.test_ratio = 0.25f;
    cyxwiz::ResolvedTabularDatasets train_only_datasets;
    train_only_datasets.train_arrow = MakeDataset();
    auto train_only_build = cyxwiz::BuildResolvedTabularTrainingBatchers(
        train_only_config, train_only_datasets, /*batch_size=*/2);
    Check(train_only_build.ok(), train_only_build.error_message);
    Check(train_only_build.batchers.num_train_samples == 2 &&
              train_only_build.batchers.num_val_samples == 1 &&
              train_only_build.batchers.num_test_samples == 1,
          "Train-only typed partitions must derive Dev and Test only from Train");

    auto train_dev_config = MakeConfig();
    train_dev_config.dataset_roles.train = {
        "train_dev_train_arrow", "label", 20, true};
    train_dev_config.dataset_roles.dev = {
        "train_dev_external_arrow", "label", 21, true};
    train_dev_config.dataset_roles.policy.train_ratio = 0.75f;
    train_dev_config.dataset_roles.policy.dev_ratio = 0.0f;
    train_dev_config.dataset_roles.policy.test_ratio = 0.25f;
    cyxwiz::ResolvedTabularDatasets train_dev_datasets;
    train_dev_datasets.train_arrow = MakeDataset();
    train_dev_datasets.dev_arrow = MakeDataset();
    auto train_dev_build = cyxwiz::BuildResolvedTabularTrainingBatchers(
        train_dev_config, train_dev_datasets, /*batch_size=*/2);
    Check(train_dev_build.ok(), train_dev_build.error_message);
    Check(train_dev_build.batchers.num_train_samples == 3 &&
              train_dev_build.batchers.num_val_samples == 4 &&
              train_dev_build.batchers.num_test_samples == 1,
          "Train+Dev typed partitions must preserve Dev and derive Test only from Train");
    {
        const auto& built = train_dev_build.batchers;
        const cyxwiz::sample_trace::Sources parts{built.train, built.val, built.test};
        Check(cyxwiz::sample_trace::BoundRole(parts, parts[1], 0) == 1, "supplied validation row");
        int held_out = 0;
        for (size_t row = 0; row < 4; ++row) {
            const int role = cyxwiz::sample_trace::BoundRole(parts, parts[0], row);
            Check(role == 0 || role == 2, "derived holdout is bound to Test");
            if (role == 2) ++held_out;
        }
        Check(held_out == 1, "one held-out source row");
    }

    auto all_external_config = MakeConfig();
    all_external_config.dataset_roles.train = {
        "all_external_train_arrow", "label", 30, true};
    all_external_config.dataset_roles.dev = {
        "all_external_dev_arrow", "label", 31, true};
    all_external_config.dataset_roles.test = {
        "all_external_test_parquet", "label", 32, true};
    all_external_config.dataset_roles.policy.train_ratio = 1.0f;
    all_external_config.dataset_roles.policy.dev_ratio = 0.0f;
    all_external_config.dataset_roles.policy.test_ratio = 0.0f;
    cyxwiz::ResolvedTabularDatasets all_external_datasets;
    all_external_datasets.train_arrow = MakeDataset();
    all_external_datasets.dev_arrow = MakeDataset();
    all_external_datasets.test_parquet = parquet_dataset;
    auto all_external_build = cyxwiz::BuildResolvedTabularTrainingBatchers(
        all_external_config, all_external_datasets, /*batch_size=*/2);
    Check(all_external_build.ok(), all_external_build.error_message);
    Check(all_external_build.batchers.num_train_samples == 4 &&
              all_external_build.batchers.num_val_samples == 4 &&
              all_external_build.batchers.num_test_samples == 4,
          "Train+Dev+Test typed partitions must preserve every external role in full");
    {
        const auto& built = all_external_build.batchers;
        const cyxwiz::sample_trace::Sources parts{built.train, built.val, built.test};
        for (int role = 0; role < 3; ++role)
            Check(cyxwiz::sample_trace::BoundRole(parts, parts[role], 0) == role,
                  "row zero is local to each separately supplied source");
    }

    // A regression graph's supplied Validation (Arrow) and Test (Parquet)
    // tables read their targets as Train does: the label values themselves,
    // not one-hot classes (TOFIX223 0.5). The tables' labels are 0, 1, 0, 1;
    // a one-hot read of width 1 would give 1, 0, 1, 0.
    {
        auto regression_config = all_external_config;
        regression_config.loss_type = gui::NodeType::MSELoss;
        regression_config.output_size = 1;
        auto regression_build = cyxwiz::BuildResolvedTabularTrainingBatchers(
            regression_config, all_external_datasets, /*batch_size=*/4);
        Check(regression_build.ok(), regression_build.error_message);
        const auto targets_of = [](cyxwiz::IBatcher* batcher) {
            std::vector<float> values;
            if (!batcher) return values;
            batcher->Reset();
            while (!batcher->IsEpochComplete()) {
                const cyxwiz::Batch batch = batcher->GetNextBatch();
                if (batch.size == 0) break;
                const float* labels = batch.labels.ReadData<float>();
                values.insert(values.end(), labels, labels + batch.labels.NumElements());
            }
            return values;
        };
        const std::vector<float> expected = {0.0f, 1.0f, 0.0f, 1.0f};
        Check(targets_of(regression_build.batchers.train) == expected,
              "regression Train role reads the label values as targets");
        Check(targets_of(regression_build.batchers.val) == expected,
              "regression supplied Validation role reads the label values, as Train does");
        Check(targets_of(regression_build.batchers.test) == expected,
              "regression supplied Test role (Parquet) reads the label values, as Train does");
    }

    // A supplied Validation joined to the Training table before the split is
    // a slice of the split: it already reads Train's targets ("y", "y_1",
    // "y_2" of a time-series window). It was transformed again with the
    // role's own label column and asked for "temp_1", which the table does not
    // have, so the build threw.
    {
        auto joined_config = MakeMultiStepTimeSeriesConfig();
        joined_config.dataset_roles.train = {"joined_train", "temp", 40, true};
        joined_config.dataset_roles.dev = {"joined_dev", "temp", 41, true};
        joined_config.dataset_roles.dev.joined_to_training = true;
        joined_config.dataset_roles.policy.train_ratio = 0.75f;
        joined_config.dataset_roles.policy.dev_ratio = 0.25f;
        joined_config.dataset_roles.policy.test_ratio = 0.0f;
        cyxwiz::ResolvedTabularDatasets joined_datasets;
        joined_datasets.train_arrow = MakeMultiStepTimeSeriesDataset();
        std::string error;
        try {
            auto joined_build =
                cyxwiz::BuildResolvedTabularTrainingBatchers(joined_config, joined_datasets, /*batch_size=*/2);
            if (!joined_build.ok()) error = joined_build.error_message;
            else if (!joined_build.batchers.val || joined_build.batchers.val->GetNumSamples() != 1)
                error = "the joined Validation slice holds the partition-1 row";
            else {
                joined_build.batchers.val->Reset();
                const auto joined_batch = joined_build.batchers.val->GetNextBatch();
                if (joined_batch.labels.Shape() != std::vector<size_t>({1, 3}) ||
                    joined_batch.labels.ReadData<float>()[2] != 6.5f)
                    error = "the joined Validation slice reads Train's three targets";
            }
        } catch (const std::exception& e) {
            error = e.what();
        }
        Check(error.empty(), "a joined supplied Validation keeps Train's targets: " + error);
    }

    auto sparse_config = MakeConfig();
    sparse_config.has_data_split = true;
    sparse_config.train_ratio = 2.0f / 3.0f;
    sparse_config.val_ratio = 1.0f / 6.0f;
    sparse_config.test_ratio = 1.0f / 6.0f;
    sparse_config.drop_last = true;
    sparse_config.prefetch_factor = 2;
    auto sparse_batchers = cyxwiz::BuildSparseTrainingBatchers(
        sparse_config, MakeSparseDataset("sparse_direct"), /*batch_size=*/3);
    Check(sparse_batchers.sparse_train != nullptr &&
              sparse_batchers.sparse_val != nullptr &&
              sparse_batchers.sparse_test != nullptr,
          "sparse training setup must retain typed Train/Dev/Test owners");
    Check(sparse_batchers.prefetch_train != nullptr &&
              sparse_batchers.train == sparse_batchers.prefetch_train.get(),
          "sparse training setup must attach prefetch after typed ownership");
    Check(sparse_batchers.num_train_samples == 4 &&
              sparse_batchers.num_val_samples == 1 &&
              sparse_batchers.num_test_samples == 1 &&
              sparse_batchers.train->GetNumBatches() == 1,
          "sparse split and drop-last counts must be exact");
    auto sparse_batch = sparse_batchers.train->GetNextBatch();
    CheckSparseFeatureAndLabelShapes(
        sparse_batch, 3, 4, 0, "sparse training");

    auto sparse_roles_config = MakeConfig();
    sparse_roles_config.dataset_roles.train = {
        "sparse_train", "label", 40, true};
    sparse_roles_config.dataset_roles.dev = {
        "sparse_dev", "label", 41, true};
    sparse_roles_config.dataset_roles.test = {
        "sparse_test", "label", 42, true};
    sparse_roles_config.dataset_roles.policy.train_ratio = 1.0f;
    sparse_roles_config.dataset_roles.policy.dev_ratio = 0.0f;
    sparse_roles_config.dataset_roles.policy.test_ratio = 0.0f;
    sparse_roles_config.prefetch_factor = 1;
    cyxwiz::ResolvedTabularDatasets sparse_role_datasets;
    sparse_role_datasets.train_sparse = MakeSparseDataset("sparse_train");
    sparse_role_datasets.dev_sparse = MakeSparseDataset("sparse_dev");
    sparse_role_datasets.test_sparse = MakeSparseDataset("sparse_test");
    auto sparse_roles_build = cyxwiz::BuildResolvedTabularTrainingBatchers(
        sparse_roles_config, sparse_role_datasets, /*batch_size=*/2);
    Check(sparse_roles_build.ok(), sparse_roles_build.error_message);
    Check(sparse_roles_build.batchers.num_train_samples == 6 &&
              sparse_roles_build.batchers.num_val_samples == 6 &&
              sparse_roles_build.batchers.num_test_samples == 6,
          "resolved sparse roles must preserve every supplied role row");
    Check(sparse_roles_config.dataset_roles.manifest.train_rows == 6 &&
              sparse_roles_config.dataset_roles.manifest.dev_rows == 6 &&
              sparse_roles_config.dataset_roles.manifest.test_rows == 6 &&
              sparse_roles_config.dataset_roles.manifest.manifest_fingerprint.size() == 16,
          "resolved sparse roles must finalize the runtime manifest");
    auto sparse_external = cyxwiz::TakeRoleBatchers(
        std::move(sparse_roles_build.batchers));
    Check(sparse_external.dev != nullptr && sparse_external.test != nullptr,
          "resolved sparse handoff must retain external role lifetimes");
    CheckSparseFeatureAndLabelShapes(
        sparse_external.test->GetNextBatch(), 2, 4, 0,
        "resolved sparse external Test");

    auto sparse_mismatch_config = sparse_roles_config;
    cyxwiz::ResolvedTabularDatasets sparse_mismatch_datasets;
    sparse_mismatch_datasets.train_sparse = MakeSparseDataset("mismatch_train");
    sparse_mismatch_datasets.dev_sparse = MakeSparseDataset(
        "mismatch_dev", {"alpha", "beta", "gamma", "delta"});
    sparse_mismatch_datasets.test_sparse = MakeSparseDataset("mismatch_test");
    auto sparse_mismatch_build = cyxwiz::BuildResolvedTabularTrainingBatchers(
        sparse_mismatch_config, sparse_mismatch_datasets, /*batch_size=*/2);
    Check(!sparse_mismatch_build.ok() &&
              sparse_mismatch_build.error_message.find("vocabulary/order") !=
                  std::string::npos,
          "resolved sparse roles must reject a different fitted vocabulary order");

    auto sparse_mixed_config = sparse_roles_config;
    cyxwiz::ResolvedTabularDatasets sparse_mixed_datasets;
    sparse_mixed_datasets.train_sparse = MakeSparseDataset("mixed_train");
    sparse_mixed_datasets.dev_arrow = MakeDataset();
    sparse_mixed_datasets.test_sparse = MakeSparseDataset("mixed_test");
    auto sparse_mixed_build = cyxwiz::BuildResolvedTabularTrainingBatchers(
        sparse_mixed_config, sparse_mixed_datasets, /*batch_size=*/2);
    Check(!sparse_mixed_build.ok() &&
              sparse_mixed_build.error_message.find("same sparse") !=
                  std::string::npos,
          "resolved roles must reject mixed sparse and dense representations");

    auto binary_config = MakeConfig();
    binary_config.output_size = 1;
    binary_config.loss_type = gui::NodeType::BCEWithLogits;
    auto binary_batchers = cyxwiz::BuildArrowTrainingBatchers(
        binary_config, MakeDataset(), "label", /*batch_size=*/2);
    auto binary_batch = binary_batchers.train->GetNextBatch();
    Check(binary_batch.labels.Shape() == std::vector<size_t>({2, 1}),
          "BCEWithLogits labels must be scalar float [batch, 1], not one-hot");
    const float* binary_labels = binary_batch.labels.Data<float>();
    Check(binary_labels[0] == 0.0f && binary_labels[1] == 1.0f,
          "binary scalar labels must preserve encoded 0/1 values");

    auto balanced_binary_config = balanced_loader_config;
    balanced_binary_config.output_size = 1;
    balanced_binary_config.loss_type = gui::NodeType::BCEWithLogits;
    auto balanced_binary_batchers = cyxwiz::BuildArrowTrainingBatchers(
        balanced_binary_config,
        MakeStratifiedDataset(),
        "label",
        /*batch_size=*/4);
    const auto balanced_binary_counts = CountScalarBinaryLabels(
        *balanced_binary_batchers.train, "balanced binary train");
    Check(balanced_binary_counts == std::vector<size_t>({8, 8}),
          "binary scalar-label mode must preserve class balancing after reset");

    auto test_role_config = binary_config;
    test_role_config.dataset_name = "train_dataset";
    test_role_config.data_source_node_id = 1;
    test_role_config.dataset_roles.train = {
        "train_dataset", "label", 1, true};
    test_role_config.dataset_roles.test = {
        "external_test_dataset", "label", 14, true};
    const auto entire_test_config = cyxwiz::ConfigureTestDatasetScope(
        test_role_config, cyxwiz::TestDatasetScope::EntireProvidedDataset);
    Check(entire_test_config.train_ratio == 1.0f &&
              entire_test_config.val_ratio == 0.0f &&
              entire_test_config.test_ratio == 0.0f &&
              !entire_test_config.shuffle &&
              !entire_test_config.balance_classes,
          "supplied Test role must consume every row without reshuffling or balancing");
    auto entire_test_batchers = cyxwiz::BuildArrowTrainingBatchers(
        entire_test_config, MakeDataset(), "label", /*batch_size=*/2);
    Check(entire_test_batchers.train->GetNumSamples() == 4,
          "entire provided Test dataset must retain all rows");

    test_role_config.loss_params["pos_weight"] = "59";
    auto configured_binary_loss =
        cyxwiz::BuildLossFromConfig(test_role_config);
    auto* weighted_binary_loss =
        dynamic_cast<cyxwiz::BCEWithLogitsLoss*>(
            configured_binary_loss.get());
    Check(weighted_binary_loss &&
              weighted_binary_loss->GetPosWeight() == 59.0f,
          "Tools > Test must reuse BCEWithLogits pos_weight from training");

    {
        auto binary_parquet_batchers =
            cyxwiz::BuildParquetTrainingBatchers(
                binary_config, parquet_dataset, "label", /*batch_size=*/2);
        auto binary_parquet_batch =
            binary_parquet_batchers.train->GetNextBatch();
        Check(binary_parquet_batch.labels.Shape() ==
                  std::vector<size_t>({2, 1}),
              "Parquet BCEWithLogits labels must be scalar float [batch, 1]");
        const float* binary_parquet_labels =
            binary_parquet_batch.labels.Data<float>();
        Check(binary_parquet_labels[0] == 0.0f &&
                  binary_parquet_labels[1] == 1.0f,
              "Parquet binary labels must preserve encoded 0/1 values");
    }

    const float binary_logits[] = {-2.0f, 2.0f, 0.1f, -0.1f};
    const float binary_targets[] = {0.0f, 1.0f, 0.0f, 1.0f};
    const auto binary_accuracy = cyxwiz::CountClassificationDecisions(
        binary_logits, binary_targets, 4, 1,
        cyxwiz::ClassificationDecisionMode::BinaryLogit);
    Check(binary_accuracy.correct == 2 && binary_accuracy.total == 4,
          "binary-logit accuracy must threshold logits instead of using argmax");

    const float multiclass_scores[] = {0.1f, 0.8f, 0.1f, 0.7f, 0.2f, 0.1f};
    const float multiclass_targets[] = {0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    const auto multiclass_accuracy = cyxwiz::CountClassificationDecisions(
        multiclass_scores, multiclass_targets, 2, 3,
        cyxwiz::ClassificationDecisionMode::MulticlassScores);
    Check(multiclass_accuracy.correct == 2 && multiclass_accuracy.total == 2,
          "multiclass accuracy must retain argmax behavior");

    cyxwiz::Tensor binary_logit_tensor(
        {4, 1}, binary_logits, cyxwiz::DataType::Float32);
    cyxwiz::Tensor binary_target_tensor(
        {4, 1}, binary_targets, cyxwiz::DataType::Float32);
    const auto binary_tensor_accuracy =
        cyxwiz::CountClassificationDecisionScalars(
            binary_logit_tensor,
            binary_target_tensor,
            4,
            1,
            cyxwiz::ClassificationDecisionMode::BinaryLogit);
    Check(binary_tensor_accuracy.correct == 2 &&
              binary_tensor_accuracy.total == 4,
          "binary tensor accuracy must read back only the scalar decision count");

    cyxwiz::Tensor multiclass_score_tensor(
        {2, 3}, multiclass_scores, cyxwiz::DataType::Float32);
    cyxwiz::Tensor multiclass_target_tensor(
        {2, 3}, multiclass_targets, cyxwiz::DataType::Float32);
    const auto multiclass_tensor_accuracy =
        cyxwiz::CountClassificationDecisionScalars(
            multiclass_score_tensor,
            multiclass_target_tensor,
            2,
            3,
            cyxwiz::ClassificationDecisionMode::MulticlassScores);
    Check(multiclass_tensor_accuracy.correct == 2 &&
              multiclass_tensor_accuracy.total == 2,
          "multiclass tensor accuracy must count argmax matches on tensor data");

    const float ignored_scores[] = {
        0.1f, 0.8f, 0.1f,
        0.9f, 0.05f, 0.05f,
        0.7f, 0.2f, 0.1f,
        0.1f, 0.8f, 0.1f,
    };
    const int32_t ignored_targets[] = {1, -100, 0, 2};
    cyxwiz::Tensor ignored_score_tensor(
        {4, 3}, ignored_scores, cyxwiz::DataType::Float32);
    cyxwiz::Tensor ignored_target_tensor(
        {4}, ignored_targets, cyxwiz::DataType::Int32);
    const auto ignored_tensor_accuracy =
        cyxwiz::CountClassificationDecisionScalars(
            ignored_score_tensor,
            ignored_target_tensor,
            4,
            3,
            cyxwiz::ClassificationDecisionMode::MulticlassScores,
            -100);
    Check(ignored_tensor_accuracy.correct == 2 &&
              ignored_tensor_accuracy.total == 3,
          "class-index accuracy must exclude ignored targets from both "
          "the numerator and denominator");

    // TOFIX140 F6: the device count takes any layout with batch x width
    // values ([batch, 1, width] here), breaks argmax ties at the first class
    // like std::max_element, and refuses a mismatched element count.
    const float tied_scores[] = {0.5f, 0.5f, 0.1f, 0.2f, 0.9f, 0.9f};
    const int32_t tied_targets[] = {0, 1};
    const auto tied_accuracy = cyxwiz::CountClassificationDecisionScalars(
        cyxwiz::Tensor({2, 1, 3}, tied_scores, cyxwiz::DataType::Float32),
        cyxwiz::Tensor({2}, tied_targets, cyxwiz::DataType::Int32),
        2, 3, cyxwiz::ClassificationDecisionMode::MulticlassScores);
    Check(tied_accuracy.correct == 2 && tied_accuracy.total == 2,
          "argmax ties must resolve to the first class on the device");
    bool mismatch_refused = false;
    try {
        (void)cyxwiz::CountClassificationDecisionScalars(
            cyxwiz::Tensor({2, 2}, tied_scores, cyxwiz::DataType::Float32),
            cyxwiz::Tensor({2}, tied_targets, cyxwiz::DataType::Int32),
            2, 3, cyxwiz::ClassificationDecisionMode::MulticlassScores);
    } catch (const std::invalid_argument&) {
        mismatch_refused = true;
    }
    Check(mismatch_refused, "a prediction element count that is not batch x width must be refused");

    auto ts_arrow_dataset = MakeTimeSeriesDataset();
    auto ts_arrow_batchers = cyxwiz::BuildArrowTrainingBatchers(
        MakeTimeSeriesConfig(),
        ts_arrow_dataset,
        "ignored_label",
        /*batch_size=*/2);
    Check(ts_arrow_batchers.num_train_samples == 3,
          "time-series Arrow train split should use partition 0 rows");
    Check(ts_arrow_batchers.val->GetNumSamples() == 1,
          "time-series Arrow val split should use partition 1 rows");
    auto ts_arrow_batch = ts_arrow_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(ts_arrow_batch, 2, 2, 1, "time-series Arrow");

    Check(ts_arrow_dataset->ExportParquet(ts_parquet_path.string()),
          "time-series Arrow table should export to Parquet");
    auto ts_parquet_dataset = cyxwiz::ParquetBackedDataset::Open(
        ts_parquet_path.string(), "batcher_setup_ts_parquet");
    Check(ts_parquet_dataset != nullptr, "time-series Parquet dataset should open");
    auto ts_parquet_batchers = cyxwiz::BuildParquetTrainingBatchers(
        MakeTimeSeriesConfig(),
        ts_parquet_dataset,
        "ignored_label",
        /*batch_size=*/2);
    Check(ts_parquet_batchers.num_train_samples == 3,
          "time-series Parquet train split should use partition 0 rows");
    Check(ts_parquet_batchers.val->GetNumSamples() == 1,
          "time-series Parquet val split should use partition 1 rows");
    auto ts_parquet_batch = ts_parquet_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(ts_parquet_batch, 2, 2, 1, "time-series Parquet");

    auto multi_step_arrow_dataset = MakeMultiStepTimeSeriesDataset();
    auto multi_step_arrow_batchers = cyxwiz::BuildArrowTrainingBatchers(
        MakeMultiStepTimeSeriesConfig(), multi_step_arrow_dataset,
        "ignored_label", /*batch_size=*/2);
    auto multi_step_arrow_batch =
        multi_step_arrow_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(
        multi_step_arrow_batch, 2, 2, 3, "multi-step time-series Arrow");
    const float* arrow_targets = multi_step_arrow_batch.labels.Data<float>();
    Check(arrow_targets[0] == 1.5f && arrow_targets[1] == 2.5f &&
              arrow_targets[2] == 3.5f && arrow_targets[3] == 2.5f,
          "Arrow multi-step labels should be row-major ordered horizons");

    Check(multi_step_arrow_dataset->ExportParquet(
              multi_step_ts_parquet_path.string()),
          "multi-step time-series table should export to Parquet");
    auto multi_step_parquet_dataset = cyxwiz::ParquetBackedDataset::Open(
        multi_step_ts_parquet_path.string(),
        "batcher_setup_ts_multistep_parquet");
    Check(multi_step_parquet_dataset != nullptr,
          "multi-step time-series Parquet dataset should open");
    auto multi_step_parquet_batchers = cyxwiz::BuildParquetTrainingBatchers(
        MakeMultiStepTimeSeriesConfig(), multi_step_parquet_dataset,
        "ignored_label", /*batch_size=*/2);
    auto multi_step_parquet_batch =
        multi_step_parquet_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(
        multi_step_parquet_batch, 2, 2, 3,
        "multi-step time-series Parquet");
    const float* parquet_targets = multi_step_parquet_batch.labels.Data<float>();
    Check(parquet_targets[0] == 1.5f && parquet_targets[1] == 2.5f &&
              parquet_targets[2] == 3.5f && parquet_targets[3] == 2.5f,
          "Parquet multi-step labels should be row-major ordered horizons");

    auto multi_step_model_config = MakeMultiStepTimeSeriesConfig();
    multi_step_model_config.input_shape = {2};
    multi_step_model_config.loss_type = gui::NodeType::MSELoss;
    multi_step_model_config.optimizer_type = gui::NodeType::Adam;
    multi_step_model_config.learning_rate = 0.001f;
    cyxwiz::CompiledLayer multi_step_dense;
    multi_step_dense.type = gui::NodeType::Dense;
    multi_step_dense.units = 3;
    multi_step_model_config.layers.push_back(multi_step_dense);
    RunModelTrainValidationSmoke(
        *multi_step_arrow_batchers.train,
        *multi_step_arrow_batchers.val,
        multi_step_model_config,
        "multi-step Arrow model-step");
    RunModelTrainValidationSmoke(
        *multi_step_parquet_batchers.train,
        *multi_step_parquet_batchers.val,
        multi_step_model_config,
        "multi-step Parquet model-step");

    auto multi_source = MakeMultiGroupDataset();
    WriteParquetWithRowGroupSize(*multi_source, multi_parquet_path.string(), 2);
    auto multi_parquet_dataset = cyxwiz::ParquetBackedDataset::Open(
        multi_parquet_path.string(), "batcher_setup_multi_parquet");
    Check(multi_parquet_dataset != nullptr, "multi-row-group Parquet dataset should open");
    Check(multi_parquet_dataset->GetNumRowGroups() == 3,
          "tabular Parquet test fixture should have three row groups");
    // Train the first two row groups (4 of the 6 rows), Validation the third.
    auto multi_parquet_config = MakeConfig();
    multi_parquet_config.train_ratio = 2.0f / 3.0f;
    multi_parquet_config.val_ratio = 1.0f / 3.0f;
    auto multi_parquet_batchers = cyxwiz::BuildParquetTrainingBatchers(
        multi_parquet_config,
        multi_parquet_dataset,
        "label",
        /*batch_size=*/3);
    Check(multi_parquet_batchers.num_train_samples == 4,
          "multi-row-group Parquet train split should use first two row groups");
    Check(multi_parquet_batchers.val->GetNumSamples() == 2,
          "multi-row-group Parquet val split should use remaining row group");
    auto multi_parquet_first = multi_parquet_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(multi_parquet_first, 3, 2, 0,
                               "multi-row-group tabular Parquet first");
    auto multi_parquet_second = multi_parquet_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(multi_parquet_second, 1, 2, 0,
                               "multi-row-group tabular Parquet second");

    auto multi_ts_source = MakeMultiGroupTimeSeriesDataset();
    WriteParquetWithRowGroupSize(*multi_ts_source,
                                 multi_ts_parquet_path.string(),
                                 2);
    auto multi_ts_parquet_dataset = cyxwiz::ParquetBackedDataset::Open(
        multi_ts_parquet_path.string(), "batcher_setup_ts_multi_parquet");
    Check(multi_ts_parquet_dataset != nullptr,
          "multi-row-group time-series Parquet dataset should open");
    Check(multi_ts_parquet_dataset->GetNumRowGroups() == 3,
          "time-series Parquet test fixture should have three row groups");
    auto multi_ts_parquet_batchers = cyxwiz::BuildParquetTrainingBatchers(
        MakeTimeSeriesConfig(),
        multi_ts_parquet_dataset,
        "ignored_label",
        /*batch_size=*/2);
    Check(multi_ts_parquet_batchers.num_train_samples == 3,
          "multi-row-group time-series Parquet train split should count partition 0 rows");
    Check(multi_ts_parquet_batchers.val->GetNumSamples() == 3,
          "multi-row-group time-series Parquet val split should count partition 1 rows");
    auto multi_ts_parquet_first = multi_ts_parquet_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(multi_ts_parquet_first, 2, 2, 1,
                               "multi-row-group time-series Parquet first");
    auto multi_ts_parquet_second = multi_ts_parquet_batchers.train->GetNextBatch();
    CheckFeatureAndLabelShapes(multi_ts_parquet_second, 1, 2, 1,
                               "multi-row-group time-series Parquet second");

    const fs::path work_dir =
        fs::temp_directory_path() / "cyxwiz_training_batcher_setup_work";
    fs::remove_all(work_dir);
    fs::create_directories(work_dir);
    auto training_config = MakeTrainingLoopConfig(work_dir / "checkpoints");
    auto loop_arrow_batchers = cyxwiz::BuildArrowTrainingBatchers(
        training_config,
        MakeMultiGroupDataset(),
        "label",
        /*batch_size=*/2);
    RunModelTrainValidationSmoke(
        *loop_arrow_batchers.train,
        *loop_arrow_batchers.val,
        training_config,
        "Arrow model-step");
    auto loop_parquet_batchers = cyxwiz::BuildParquetTrainingBatchers(
        training_config,
        multi_parquet_dataset,
        "label",
        /*batch_size=*/2);
    RunModelTrainValidationSmoke(
        *loop_parquet_batchers.train,
        *loop_parquet_batchers.val,
        training_config,
        "Parquet model-step");

    auto external_test = std::make_unique<cyxwiz::ArrowDatasetBatcher>(
        MakeMultiGroupDataset(), "label", 2, false, 1.0f, true, "", 0, 0,
        cyxwiz::BatcherPhase::Train, 0.0f, 42);
    Check(external_test->GetNumSamples() == 6,
          "external test batcher must preserve every supplied row");

    auto external_parquet_test = std::make_unique<cyxwiz::ParquetArrowBatcher>(
        multi_parquet_dataset, "label", 2, false, 1.0f, true, "", 0, 0,
        cyxwiz::BatcherPhase::Train, 0.0f, 42);
    Check(external_parquet_test->GetNumSamples() == 6,
          "external Parquet test batcher must preserve every supplied row group");
    external_test.reset();
    external_parquet_test.reset();

    parquet_batchers = cyxwiz::TrainingBatcherSet{};
    prefetch_batchers = cyxwiz::TrainingBatcherSet{};
    parquet_prefetch_batchers = cyxwiz::TrainingBatcherSet{};
    explicit_split_batchers = cyxwiz::TrainingBatcherSet{};
    test_only_batchers = cyxwiz::TrainingBatcherSet{};
    parquet_test_only = cyxwiz::TrainingBatcherSet{};
    stratified_batchers = cyxwiz::TrainingBatcherSet{};
    balanced_batchers = cyxwiz::TrainingBatcherSet{};
    ts_parquet_batchers = cyxwiz::TrainingBatcherSet{};
    multi_parquet_batchers = cyxwiz::TrainingBatcherSet{};
    multi_ts_parquet_batchers = cyxwiz::TrainingBatcherSet{};
    multi_step_arrow_batchers = cyxwiz::TrainingBatcherSet{};
    multi_step_parquet_batchers = cyxwiz::TrainingBatcherSet{};
    loop_arrow_batchers = cyxwiz::TrainingBatcherSet{};
    loop_parquet_batchers = cyxwiz::TrainingBatcherSet{};
    resolved_external_role = cyxwiz::RoleBatchers{};
    resolved_datasets = cyxwiz::ResolvedTabularDatasets{};
    train_only_build = cyxwiz::ResolvedTabularBatcherBuildResult{};
    train_only_datasets = cyxwiz::ResolvedTabularDatasets{};
    train_dev_build = cyxwiz::ResolvedTabularBatcherBuildResult{};
    train_dev_datasets = cyxwiz::ResolvedTabularDatasets{};
    all_external_build = cyxwiz::ResolvedTabularBatcherBuildResult{};
    all_external_datasets = cyxwiz::ResolvedTabularDatasets{};
    sparse_batchers = cyxwiz::TrainingBatcherSet{};
    sparse_external = cyxwiz::RoleBatchers{};
    sparse_role_datasets = cyxwiz::ResolvedTabularDatasets{};
    sparse_mismatch_build = cyxwiz::ResolvedTabularBatcherBuildResult{};
    sparse_mismatch_datasets = cyxwiz::ResolvedTabularDatasets{};
    sparse_mixed_build = cyxwiz::ResolvedTabularBatcherBuildResult{};
    sparse_mixed_datasets = cyxwiz::ResolvedTabularDatasets{};
    parquet_dataset.reset();
    ts_parquet_dataset.reset();
    multi_parquet_dataset.reset();
    multi_ts_parquet_dataset.reset();
    multi_step_parquet_dataset.reset();
    parquet_source.reset();
    ts_arrow_dataset.reset();
    multi_source.reset();
    multi_ts_source.reset();
    multi_step_arrow_dataset.reset();

    fs::remove(parquet_path);
    fs::remove(ts_parquet_path);
    fs::remove(multi_parquet_path);
    fs::remove(multi_ts_parquet_path);
    fs::remove(multi_step_ts_parquet_path);
    TestTextLabels(fs::temp_directory_path());
    TestTextLabelsEveryTargetForm(fs::temp_directory_path());
    TestLabelPolicyForTables(fs::temp_directory_path());
    TestBinaryNumberLabels(fs::temp_directory_path());
    TestLabelClassCount();
    TestAnalysisClassTargets();
    TestSplitCountsAcrossClasses();
    TestParquetRowSplit(fs::temp_directory_path());
    TestRowsKeptTogether(fs::temp_directory_path());
    TestSplitShuffleIsItsOwnSetting(fs::temp_directory_path());
    TestRuntimeLabelIsNeverGuessed();
    TestParquetClassBalancing(fs::temp_directory_path());
    TestFeatureNamesMatchBatchers(fs::temp_directory_path());
    TestFeatureFloatRange(work_dir);
    TestParquetShuffleWindow(fs::temp_directory_path());
    std::error_code ignored_error;  // the file stays when it is still mapped
    fs::remove(fs::temp_directory_path() / "cyxwiz_parquet_sorted_by_class.parquet", ignored_error);
    fs::remove_all(work_dir);

    std::cout << "Training batcher setup passed\n";
    return 0;
}
