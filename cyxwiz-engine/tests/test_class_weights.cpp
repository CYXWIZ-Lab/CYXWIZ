// Class weights in the run's label policy (Engine 2.0 core, TOFIX242 2.4c,
// TRN-02, L9): class_weight=balanced is worked out once from the Train part
// of every kind of data (a table in memory or on disk, images, audio), the
// loss is built once from it, and the Local Debug step reads the same
// weights, so its loss on a balanced graph is Train's first-batch loss.
//
// Oracle: torch.nn.CrossEntropyLoss(weight=w) with class-index targets on the
// 5:1 fixture (fixtures/class_weight_balanced_pytorch.json, written by
// reference/generate_class_weight_fixtures.py): the weights 0.6 / 3 and the
// loss to 1e-6, for a table (in memory, on disk, -1 / +1 labels), images and
// audio clips. Runs without class labels get no policy and train as before.

#include "oracle/training_oracle_test.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/data_registry.h"
#include "../src/core/debug_executor.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/image_batchers.h"
#include "../src/core/image_dataset_batcher.h"
#include "../src/core/gradient_window_weights.h"
#include "../src/core/label_policy.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/model_builder.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/prepared_image_set.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_executor.h"
#include "algorithms/arrayfire_backend_utils.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << what << "\n";
    }
}

std::string Shown(double value) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.9g", value);
    return text;
}

std::string Shown(const std::vector<float>& values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) out += (i ? ", " : "") + Shown(values[i]);
    return out + "]";
}

json LoadFixture() {
    const fs::path path = fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures" /
                          "class_weight_balanced_pytorch.json";
    std::ifstream in(path);
    if (!in) {
        Check(false, "the class weight fixture opens: " + path.string());
        return json::object();
    }
    return json::parse(in).at("cases").at("five_to_one");
}

// A table of two features and `labels`; `parts` (0 Train, 1 Validation,
// 2 Test) marks the rows as a pipeline run does, when given.
std::shared_ptr<cyxwiz::ArrowDataset> TableOf(const std::vector<int64_t>& labels, const std::string& name,
                                              const std::vector<int8_t>& parts = {}, bool zero_features = false) {
    arrow::FloatBuilder x0, x1;
    arrow::Int64Builder label;
    arrow::Int8Builder part;
    for (size_t row = 0; row < labels.size(); ++row) {
        (void)x0.Append(zero_features ? 0.f : 0.2f * static_cast<float>(row) - 0.5f);
        (void)x1.Append(zero_features ? 0.f : (labels[row] > 0 ? 0.75f : -0.25f + 0.1f * static_cast<float>(row)));
        (void)label.Append(labels[row]);
        if (!parts.empty()) (void)part.Append(parts[row]);
    }
    std::shared_ptr<arrow::Array> a, b, c, d;
    (void)x0.Finish(&a);
    (void)x1.Finish(&b);
    (void)label.Finish(&c);
    std::vector<std::shared_ptr<arrow::Field>> fields = {
        arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()), arrow::field("label", arrow::int64())};
    std::vector<std::shared_ptr<arrow::Array>> columns = {a, b, c};
    if (!parts.empty()) {
        (void)part.Finish(&d);
        fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8()));
        columns.push_back(d);
    }
    return std::make_shared<cyxwiz::ArrowDataset>(
        arrow::Table::Make(arrow::schema(fields), columns, static_cast<int64_t>(labels.size())), name);
}

// Six Train rows, five of class 0 and one of class 1 (5:1): balanced weights
// 6 / (2 x 5) = 0.6 and 6 / (2 x 1) = 3.
std::shared_ptr<cyxwiz::ArrowDataset> FiveToOneTable(const std::string& name) {
    return TableOf({0, 0, 0, 0, 0, 1}, name);
}

// A run as the graph compiler makes it: Cross Entropy with
// class_weight=balanced reading the label column, all rows Train, a Dense(2)
// classifier from a fixed start (model seed 7).
cyxwiz::TrainingConfiguration BalancedConfig(const fs::path& work, const std::string& name) {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = name;
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 2;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.loss_params["class_weight"] = "balanced";
    config.loss_params["ignore_index"] = "-100";
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.1f;
    config.has_data_split = true;
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.shuffle = false;
    config.dataset_roles.policy.shuffle = false;
    config.model_seed = 7;
    config.dataloader_seed = 11;
    config.num_workers = 0;
    config.prefetch_factor = 0;
    config.batch_size = 6;
    config.epochs = 1;
    config.log_interval = 1;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.strict_execution = true;
    config.checkpoint_dir = (work / "checkpoints" / name).string();
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    config.target.primary_column = "label";
    config.dataset_roles.train = {name, "label", 1, true};
    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 2;
    config.layers.push_back(dense);
    return config;
}

struct Trained {
    std::vector<double> batch_losses;
    cyxwiz::TrainingMetrics metrics;
    std::shared_ptr<const cyxwiz::LabelPolicy> policy;
    std::string error;
};

Trained Train(cyxwiz::TrainingExecutor& executor, int batch_size) {
    Trained run;
    try {
        executor.Train(
            1, batch_size, [&](int, int, int, float loss, float) { run.batch_losses.push_back(loss); }, nullptr,
            nullptr);
    } catch (const std::exception& e) {
        run.error = e.what();
    }
    run.metrics = executor.GetMetrics();
    if (run.error.empty() && run.metrics.terminal_status == "failed") run.error = run.metrics.terminal_reason;
    run.policy = executor.GetLabelPolicy();
    return run;
}

// A share of 1e-48 is below Float32, but its contribution is representable.
// Exercise both arrival orders and a zero denominator without a host divisor.
void TestExtremeWindowShares() {
    using cyxwiz::training_detail::NextGradientWeights;
    const auto mass = [](float value) {
        return cyxwiz::Tensor({1}, &value, cyxwiz::DataType::Float32);
    };
    for (const bool tiny_first : {true, false}) {
        const auto first = NextGradientWeights(mass(tiny_first ? 1e-24f : 1e24f), nullptr, true);
        const auto second = NextGradientWeights(mass(tiny_first ? 1e24f : 1e-24f), &first.total, true);
        const af::array large = mass(1e30f).GetSemanticArray();
        auto result = cyxwiz::Tensor::FromSemanticArray(
            tiny_first ? second.ScalePrevious(large) : second.ScaleCurrent(large), {1});
        Check(std::abs(result.ReadData<float>()[0] / 1e-18f - 1.f) < 2e-6f,
              "a representable weighted gradient survives an underflowing ratio");
    }
    const auto zero = NextGradientWeights(mass(0.f), nullptr, true);
    const auto empty = NextGradientWeights(mass(0.f), &zero.total, true);
    const af::array ones = mass(1.f).GetSemanticArray();
    auto sum = cyxwiz::Tensor::FromSemanticArray(empty.ScalePrevious(ones) + empty.ScaleCurrent(ones), {1});
    Check(sum.ReadData<float>()[0] == 0.f, "zero window gives no contribution");
}

// The zero inputs and zero initial biases give two equal logits. Each
// single-row mean is log(2), with gradients [-.5,.5] and [.5,-.5]. The
// short final window has gradient [.1,-.1] regardless of the weight scale.
void TestWeightedGradientWindow(const fs::path& work) {
    for (const auto& [name, weights] : {std::pair{"ordinary_window", "[2,3]"},
                                        std::pair{"large_window", "[2e38,3e38]"}}) {
        auto config = BalancedConfig(work, name);
        config.loss_params["class_weight"] = "manual";
        config.loss_params["class_weights"] = weights;
        config.batch_size = 1;
        config.grad_accum_steps = 3;
        config.momentum = 0.f;
        const auto dataset = TableOf({0, 1}, name, {}, true);
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
        const Trained run = Train(executor, 1);
        const std::string what = std::string(name) + ": ";
        Check(run.error.empty() && run.metrics.optimizer_step_count == 1,
              what + "two microbatches close one short window (" + run.error + ")");
        if (!run.error.empty() || !executor.GetModel()) continue;
        Check(std::abs(run.metrics.train_loss - std::log(2.0)) < 1e-6,
              what + "weighted mean loss is log(2), got " + Shown(run.metrics.train_loss));
        const auto parameters = executor.GetModel()->GetParameters();
        const auto bias = parameters.find("layer0.bias");
        Check(bias != parameters.end() && bias->second.NumElements() == 2, what + "classifier bias is present");
        if (bias == parameters.end() || bias->second.NumElements() != 2) continue;
        const float* b = bias->second.ReadData<float>();
        Check(std::abs(b[0] + 0.01f) < 1e-6f && std::abs(b[1] - 0.01f) < 1e-6f,
              what + "the weighted SGD bias update is [-0.01, 0.01], got [" + Shown(b[0]) + ", " + Shown(b[1]) + "]");
    }
}

// The class of each item of a batch's targets: class index (int32 or float
// [N]) or one-hot rows [N, K].
std::vector<int> TargetClasses(const cyxwiz::Tensor& labels) {
    std::vector<int> classes;
    const auto& shape = labels.Shape();
    if (shape.size() == 2 && shape[1] > 1) {
        const float* values = labels.ReadData<float>();
        for (size_t i = 0; i < shape[0]; ++i) {
            const float* row = values + i * shape[1];
            classes.push_back(static_cast<int>(std::max_element(row, row + shape[1]) - row));
        }
        return classes;
    }
    const size_t n = labels.NumElements();
    if (labels.GetDataType() == cyxwiz::DataType::Int32) {
        const int32_t* values = labels.ReadData<int32_t>();
        for (size_t i = 0; i < n; ++i) classes.push_back(values[i]);
    } else {
        const float* values = labels.ReadData<float>();
        for (size_t i = 0; i < n; ++i) classes.push_back(static_cast<int>(values[i]));
    }
    return classes;
}

double LossOf(const cyxwiz::TrainingConfiguration& config, const cyxwiz::LabelPolicy* policy,
              const cyxwiz::Tensor& predictions, const cyxwiz::Tensor& targets) {
    const auto loss = cyxwiz::BuildLossFromConfig(config, policy);
    return static_cast<double>(loss->Forward(predictions, targets).ReadData<float>()[0]);
}

// The kind's weights and its loss against PyTorch: the policy's weights are
// the fixture's, and the loss built from the policy (as the run builds it) on
// the fixture's logits is nn.CrossEntropyLoss(weight=w)'s, to 1e-6, for the
// kind's own Train targets as its batcher serves them (class index for
// every kind, a One-Hot node or not; one-hot rows, PyTorch's
// probability-target form, are checked when served) and for those classes as
// int class indices.
// Without the weights the loss is the unweighted one.
void CheckAgainstPyTorch(const std::string& kind, const json& fixture, const cyxwiz::TrainingConfiguration& config,
                         const std::shared_ptr<const cyxwiz::LabelPolicy>& policy, const cyxwiz::Tensor& targets) {
    const double tolerance = fixture.at("tolerance").get<double>();
    const auto expected = fixture.at("class_weights").get<std::vector<float>>();
    Check(policy != nullptr, kind + ": the run has a label policy");
    if (!policy) return;
    bool weights_match = policy->class_weights.size() == expected.size();
    for (size_t c = 0; weights_match && c < expected.size(); ++c)
        weights_match = std::fabs(policy->class_weights[c] - expected[c]) <= tolerance;
    Check(weights_match, kind + ": balanced weights are PyTorch's reference " + Shown(expected) + " (got " +
                             Shown(policy->class_weights) + ")");

    const auto classes = TargetClasses(targets);
    auto train_labels = fixture.at("train_labels").get<std::vector<int>>();
    auto sorted = classes;
    std::sort(sorted.begin(), sorted.end());
    std::sort(train_labels.begin(), train_labels.end());
    Check(sorted == train_labels, kind + ": the Train batch holds the fixture's six items, 5:1");
    if (sorted != train_labels) return;

    const auto by_class = fixture.at("logits_by_class").get<std::vector<std::vector<float>>>();
    std::vector<float> logits;  // row-major [N, 2]
    for (const int c : classes) logits.insert(logits.end(), by_class[static_cast<size_t>(c)].begin(),
                                              by_class[static_cast<size_t>(c)].end());
    const cyxwiz::Tensor predictions({classes.size(), by_class.front().size()}, logits.data(),
                                     cyxwiz::DataType::Float32);
    std::vector<int32_t> indices(classes.begin(), classes.end());
    const cyxwiz::Tensor class_indices({indices.size()}, indices.data(), cyxwiz::DataType::Int32);
    const bool one_hot = targets.Shape().size() == 2 && targets.Shape()[1] > 1;
    try {
        const double served = LossOf(config, policy.get(), predictions, targets);
        const double served_reference = fixture.at(one_hot ? "loss_one_hot_targets" : "loss").get<double>();
        Check(std::fabs(served - served_reference) <= tolerance,
              kind + ": on its targets as served (" + (one_hot ? "one-hot" : "class index") +
                  ") the loss is nn.CrossEntropyLoss(weight=w)'s " + Shown(served_reference) + " (got " +
                  Shown(served) + ")");
        const double indexed = LossOf(config, policy.get(), predictions, class_indices);
        const double reference = fixture.at("loss").get<double>();
        Check(std::fabs(indexed - reference) <= tolerance,
              kind + ": on class-index targets the loss is nn.CrossEntropyLoss(weight=w)'s " + Shown(reference) +
                  " (got " + Shown(indexed) + ")");
        const double plain = LossOf(config, nullptr, predictions, class_indices);
        Check(std::fabs(plain - fixture.at("unweighted_loss").get<double>()) <= tolerance &&
                  std::fabs(plain - indexed) > 1e-3,
              kind + ": without the policy the loss is the unweighted one (" + Shown(plain) + ")");
    } catch (const std::exception& e) {
        Check(false, kind + ": the loss runs (" + e.what() + ")");
    }
}

// L9: the Local Debug step on the picked rows (all six, as the debug sample
// source takes them: the batchers training builds, read by item number) gives
// Train's first-batch loss, from the same start (model seed 7). It once built
// its loss from the compiled settings: unweighted.
void TestDebugStepLossIsTrainsFirstBatchLoss(const fs::path& work) {
    const auto dataset = FiveToOneTable("five_to_one");
    const auto config = BalancedConfig(work, "five_to_one");

    std::vector<double> batch_losses;
    {
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
        const Trained run = Train(executor, 6);
        Check(run.error.empty(), "the balanced run trains (" + run.error + ")");
        batch_losses = run.batch_losses;
    }
    Check(batch_losses.size() == 1, "one Train batch of six rows (got " + std::to_string(batch_losses.size()) + ")");
    if (batch_losses.empty()) return;

    // The sample as the Local Debug step's source makes it (MakeDebugSample:
    // the batchers training builds, one item per batch, items by number, and
    // the batchers' label policy).
    auto sample_config = config;
    auto set = cyxwiz::BuildArrowTrainingBatchers(sample_config, dataset, "label", 1);
    cyxwiz::IBatcher* source = set.arrow_val ? static_cast<cyxwiz::IBatcher*>(set.arrow_val.get()) : set.train;
    size_t taken = 0;
    const auto sample = source ? cyxwiz::GetSourceSampleRange(*source, 0, 6, &taken) : std::nullopt;
    Check(sample && taken == 6, "the six rows are taken by number");
    if (!sample) return;

    cyxwiz::SeedCurrentArrayFireRandomEngine(static_cast<uint64_t>(config.model_seed));
    cyxwiz::DebugExecutor debug(sample_config);
    debug.SetInputSample(sample->data, sample->labels, "rows 0-5 of five_to_one", set.label_policy);
    const auto result = debug.Run();
    Check(result.success, "the debug step runs (" + result.failure_summary + ")");
    Check(std::fabs(static_cast<double>(result.loss_value) - batch_losses.front()) <= 1e-6,
          "the debug step's loss on a 5:1 balanced graph is Train's first-batch loss (debug " +
              Shown(result.loss_value) + ", Train " + Shown(batch_losses.front()) + ")");

    // A synthetic sample (no data to count) keeps the unweighted loss: the
    // same start and rows without the policy give another loss.
    cyxwiz::SeedCurrentArrayFireRandomEngine(static_cast<uint64_t>(config.model_seed));
    cyxwiz::DebugExecutor plain(sample_config);
    plain.SetInputSample(sample->data, sample->labels, "rows 0-5 of five_to_one");
    const auto unweighted = plain.Run();
    Check(unweighted.success && std::fabs(unweighted.loss_value - result.loss_value) > 1e-4,
          "without the run's policy the debug step's loss is unweighted (" + Shown(unweighted.loss_value) + ")");
}

// The table kinds: in memory, on disk, -1 / +1 labels (numbered in number
// order); the run's own policy (TrainingExecutor) holds the same weights.
void TestTablesAgainstPyTorch(const fs::path& work, const json& fixture) {
    const auto config = BalancedConfig(work, "five_to_one");
    {
        const auto set = cyxwiz::BuildArrowTrainingBatchers(config, FiveToOneTable("five_to_one"), "label", 6);
        CheckAgainstPyTorch("table in memory", fixture, config, set.label_policy, set.train->GetNextBatch().labels);
    }
    {
        const auto path = work / "five_to_one.parquet";
        Check(FiveToOneTable("five_to_one_export")->ExportParquet(path.string()), "the 5:1 table exports to Parquet");
        const auto disk = cyxwiz::ParquetBackedDataset::Open(path.string(), "five_to_one_parquet");
        Check(disk != nullptr, "the 5:1 Parquet file opens");
        if (disk) {
            const auto set = cyxwiz::BuildParquetTrainingBatchers(config, disk, "label", 6);
            CheckAgainstPyTorch("table on disk", fixture, config, set.label_policy, set.train->GetNextBatch().labels);
            cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(disk, "label"));
            const Trained run = Train(executor, 6);
            Check(run.error.empty() && run.policy && run.policy->class_weights == set.label_policy->class_weights,
                  "a Parquet run keeps the same weights in its policy (" + run.error + ")");
        }
    }
    {
        // -1 / +1 labels are classes 0 / 1 in number order (owner Q13).
        const auto set = cyxwiz::BuildArrowTrainingBatchers(config, TableOf({-1, -1, -1, -1, -1, 1}, "minus_plus"),
                                                            "label", 6);
        CheckAgainstPyTorch("table with -1 / +1 labels", fixture, config, set.label_policy,
                            set.train->GetNextBatch().labels);
    }
    {
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(FiveToOneTable("five_to_one"), "label"));
        const Trained run = Train(executor, 6);
        Check(run.error.empty() && run.policy && run.policy->class_weights == std::vector<float>({0.6f, 3.0f}),
              "the run's own policy holds the weights (" + run.error + ")");
        Check(executor.GetConfig().loss_params.at("class_weight") == "balanced" &&
                  !executor.GetConfig().loss_params.contains("class_weights"),
              "the run's configuration keeps class_weight=balanced, not rewritten");
    }
}

void WriteLe16(std::ofstream& out, uint16_t value) {
    out.put(static_cast<char>(value & 0xff));
    out.put(static_cast<char>((value >> 8) & 0xff));
}

void WriteLe32(std::ofstream& out, uint32_t value) {
    WriteLe16(out, static_cast<uint16_t>(value & 0xffff));
    WriteLe16(out, static_cast<uint16_t>(value >> 16));
}

// A 2 x 2 24-bit BMP of one colour.
void WriteBmp(const fs::path& path, uint8_t red, uint8_t green, uint8_t blue) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out.write("BM", 2);
    WriteLe32(out, 54 + 16);
    WriteLe32(out, 0);
    WriteLe32(out, 54);
    WriteLe32(out, 40);
    WriteLe32(out, 2);
    WriteLe32(out, 2);
    WriteLe16(out, 1);
    WriteLe16(out, 24);
    WriteLe32(out, 0);
    WriteLe32(out, 16);
    WriteLe32(out, 2835);
    WriteLe32(out, 2835);
    WriteLe32(out, 0);
    WriteLe32(out, 0);
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            out.put(static_cast<char>(blue));
            out.put(static_cast<char>(green));
            out.put(static_cast<char>(red));
        }
        out.put(0);
        out.put(0);
    }
}

// A 16-bit mono WAV of 128 samples at 8 kHz.
void WriteClip(const fs::path& path, int offset) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    constexpr uint32_t sample_rate = 8000;
    constexpr uint32_t samples = 128;
    out.write("RIFF", 4);
    WriteLe32(out, 36 + samples * 2);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    WriteLe32(out, 16);
    WriteLe16(out, 1);
    WriteLe16(out, 1);
    WriteLe32(out, sample_rate);
    WriteLe32(out, sample_rate * 2);
    WriteLe16(out, 2);
    WriteLe16(out, 16);
    out.write("data", 4);
    WriteLe32(out, samples * 2);
    for (uint32_t i = 0; i < samples; ++i)
        WriteLe16(out, static_cast<uint16_t>(static_cast<int16_t>((static_cast<int>((i + offset) % 8) - 4) * 2500)));
}

// A balanced classifier of image or audio items, as compiled: the classes
// come from the dataset's structure (folders).
// Their Cross Entropy graphs carry a One-Hot node (the class count); the
// batchers serve class indices all the same (owner Q15).
cyxwiz::TrainingConfiguration MediaConfig(const fs::path& work, const std::string& name) {
    auto config = BalancedConfig(work, name);
    config.loss_params.erase("ignore_index");
    config.preprocessing.has_onehot = true;
    config.preprocessing.num_classes = 2;
    config.target.origin = cyxwiz::TargetOrigin::DatasetStructure;
    config.target.primary_column.clear();
    config.dataset_roles.train = {};
    return config;
}

// Images: five of class_a, one of class_b, through the image recipe (the
// run's policy) and the batcher training builds (its Train targets).
void TestImagesAgainstPyTorch(const fs::path& work, const json& fixture) {
    const fs::path root = work / "images";
    for (int i = 0; i < 5; ++i)
        WriteBmp(root / "class_a" / ("a" + std::to_string(i) + ".bmp"), 200, static_cast<uint8_t>(i * 20), 0);
    WriteBmp(root / "class_b" / "b0.bmp", 0, 40, 200);
    cyxwiz::SetProjectCacheRoot((work / "project").string());
    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = root.string();
    entry.layout = 0;
    entry.num_images = 6;
    entry.num_classes = 2;
    entry.class_names = {"class_a", "class_b"};

    auto config = MediaConfig(work, "five_to_one_images");
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Image;
    config.image_preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
    config.image_preprocessing.target_width = 2;
    config.image_preprocessing.target_height = 2;
    config.input_shape = {2, 2, 3};
    config.input_size = 12;
    config.layers.clear();
    cyxwiz::CompiledLayer flatten;
    flatten.type = gui::NodeType::Flatten;
    flatten.input_shape = {2, 2, 3};
    flatten.output_shape = {12};
    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 2;
    dense.input_shape = {12};
    dense.output_shape = {2};
    config.layers = {flatten, dense};

    std::string error;
    const auto recipe = cyxwiz::ImageTrainingRecipe(entry);
    auto executor = recipe.make(config, 6, error);
    Check(executor != nullptr, "the image run is made (" + error + ")");
    if (!executor) return;
    const Trained run = Train(*executor, 6);
    Check(run.error.empty(), "the balanced image run trains (" + run.error + ")");
    auto batcher = cyxwiz::MakeImageBatcher(entry, config, 6, cyxwiz::ImageSplitOf(config));
    batcher->Reset();
    CheckAgainstPyTorch("images", fixture, config, run.policy, batcher->GetNextBatch().labels);
}

// Audio: five clips of class_a, one of class_b, through the audio recipe.
void TestAudioAgainstPyTorch(const fs::path& work, const json& fixture) {
    const fs::path root = work / "audio";
    for (int i = 0; i < 5; ++i) WriteClip(root / "class_a" / ("a" + std::to_string(i) + ".wav"), i);
    WriteClip(root / "class_b" / "b0.wav", 5);
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = root.string();
    entry.labeled_subdirs = true;
    entry.target_sr = 8000;
    entry.max_duration = 0.016f;
    cyxwiz::LoadAudioManifest(entry);

    auto config = MediaConfig(work, "five_to_one_audio");
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    config.audio_preprocessing.has_feature_node = true;
    config.audio_preprocessing.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    config.audio_preprocessing.spec.n_fft = 16;
    config.audio_preprocessing.spec.hop_length = 8;
    cyxwiz::CompiledLayer flatten;  // the features are [frames, bins]; a Dense reads one row
    flatten.type = gui::NodeType::Flatten;
    config.layers.insert(config.layers.begin(), flatten);

    std::string error;
    const auto recipe = cyxwiz::AudioTrainingRecipe(entry);
    auto executor = recipe.make(config, 6, error);
    Check(executor != nullptr, "the audio run is made (" + error + ")");
    if (!executor) return;
    const Trained run = Train(*executor, 6);
    Check(run.error.empty(), "the balanced audio run trains (" + run.error + ")");
    auto batcher = cyxwiz::MakeAudioTrainingBatcher(entry, config, 6, cyxwiz::AudioTrainingSplit(config));
    batcher->Reset();
    CheckAgainstPyTorch("audio", fixture, config, run.policy, batcher->GetNextBatch().labels);
}

// Runs without class labels get no policy and no weights, and train as
// before: a regression target, a hand-made run with no objective. A balanced
// request on graph-made targets (nothing to count) stops the run with the
// reason. (Forecast windows, causal LM and RL runs: their own tests.)
void TestRunsWithoutLabels(const fs::path& work) {
    {
        auto config = BalancedConfig(work, "regression");
        config.loss_type = gui::NodeType::MSELoss;
        config.loss_params.clear();
        config.output_size = 1;
        config.layers.front().units = 1;
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(FiveToOneTable("regression"), "label"));
        const Trained run = Train(executor, 6);
        Check(run.error.empty() && !run.policy && run.batch_losses.size() == 1,
              "a regression run has no label policy and trains (" + run.error + ")");
    }
    {
        auto config = BalancedConfig(work, "no_objective");
        config.loss_params.erase("class_weight");
        config.target = {};
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(FiveToOneTable("no_objective"), "label"));
        const Trained run = Train(executor, 6);
        Check(run.error.empty() && !run.policy && run.batch_losses.size() == 1,
              "a run with no compiled objective has no label policy and trains (" + run.error + ")");
    }
    {
        auto config = BalancedConfig(work, "graph_made");
        config.target.origin = cyxwiz::TargetOrigin::GraphGenerated;
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(FiveToOneTable("graph_made"), "label"));
        const Trained run = Train(executor, 6);
        Check(!run.policy && run.error.find("class_weight=balanced cannot be computed") != std::string::npos,
              "a balanced request on graph-made targets has nothing to count: it stops with the reason (got '" +
                  run.error + "')");
    }
}

// Owner Q-b1: class numbers kept as they are, a Test class number below K
// the Train rows lack: the run trains, and the policy carries the warning the
// run log shows.
void TestUntrainedTestClassWarns(const fs::path& work) {
    auto config = BalancedConfig(work, "untrained_test_class");
    config.loss_params.erase("class_weight");
    config.output_size = 3;
    config.layers.front().units = 3;
    const auto dataset = TableOf({0, 1, 0, 1, 2, 2}, "untrained_test_class", {0, 0, 0, 0, 2, 2});
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    const Trained run = Train(executor, 4);
    Check(run.error.empty() && !run.batch_losses.empty(), "the run trains (" + run.error + ")");
    Check(run.policy && run.policy->warnings.size() == 1 &&
              run.policy->warnings.front().find("Test rows hold class 2 (2 rows)") != std::string::npos &&
              run.policy->warnings.front().find("never learns that class") != std::string::npos,
          "the run's policy warns that the model never learns class 2 from Train");
}

}  // namespace

int main() {
    const fs::path work = fs::temp_directory_path() / "cyxwiz_class_weights";
    std::error_code ignored;
    fs::remove_all(work, ignored);
    fs::create_directories(work);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work / "debug_runs");
    if (!cyxwiz::test::BeginTrainingOracleTest("test_class_weights")) return 1;

    const json fixture = LoadFixture();
    TestExtremeWindowShares();
    TestWeightedGradientWindow(work);
    TestDebugStepLossIsTrainsFirstBatchLoss(work);
    if (!fixture.empty()) {
        TestTablesAgainstPyTorch(work, fixture);
        TestImagesAgainstPyTorch(work, fixture);
        TestAudioAgainstPyTorch(work, fixture);
    }
    TestRunsWithoutLabels(work);
    TestUntrainedTestClassWarns(work);

    if (const std::string problem = cyxwiz::test::TrainingDeviceProblem(); !problem.empty())
        Check(false, "training device: " + problem);
    fs::remove_all(work, ignored);
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "Class weights passed\n";
    return 0;
}
