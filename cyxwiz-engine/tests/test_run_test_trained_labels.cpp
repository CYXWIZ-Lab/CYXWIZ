// Run Test reads the trained run's labels (Engine 2.0 core, TOFIX242 2.4e,
// owner Q16 and Q17; L2, L5 and 2.4b's whole-table gap). A model trained in
// this session is tested with the run's label policy: on a balanced Cross
// Entropy graph Run Test's loss is the run's own test loss, for every kind of
// data (a table in memory, a table on disk, a supplied Test table, a sparse
// set, images, audio). A model with no kept policy (loaded from a file) gets
// it rebuilt from the training data's Train rows, as training made it. The
// classes are named for every kind. A graph whose loss or output width
// changed since training is refused, and so is a test whose training data
// now gives other classes. A table read whole as the Test set takes the
// trained run's classes instead of numbering its own. The Local Debug loss
// explainer shows the weights the debug step used.
//
// Oracle: the Train part of every kind is the 5:1 fixture of
// fixtures/class_weight_balanced_pytorch.json (written by
// reference/generate_class_weight_fixtures.py), whose balanced weights 0.6 /
// 3 are the ones torch.nn.CrossEntropyLoss(weight=w) is checked with there;
// the weights Run Test's loss reads are those, to the fixture's tolerance.
// Runs without class labels (a regression, a run with no objective) test as
// before.

#include "oracle/training_oracle_test.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/data_registry.h"
#include "../src/core/debug_loss_metric_explainer.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/image_batchers.h"
#include "../src/core/label_policy.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/prepared_image_set.h"
#include "../src/core/run_resolver.h"
#include "../src/core/sparse_feature_dataset.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/test_executor.h"
#include "../src/core/test_manager.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"

#include <spdlog/sinks/ringbuffer_sink.h>
#include <spdlog/spdlog.h>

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
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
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

template <typename T>
std::string Shown(const std::vector<T>& values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if constexpr (std::is_same_v<T, std::string>) out += (i ? ", '" : "'") + values[i] + "'";
        else out += (i ? ", " : "") + Shown(static_cast<double>(values[i]));
    }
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

std::shared_ptr<arrow::Array> Finish(arrow::ArrayBuilder& builder) {
    std::shared_ptr<arrow::Array> array;
    (void)builder.Finish(&array);
    return array;
}

// Two features, the label column and, when `parts` is given (0 Train,
// 1 Validation, 2 Test), the rows' marks as a pipeline run leaves them.
std::shared_ptr<arrow::Table> MakeTable(const std::shared_ptr<arrow::Array>& labels,
                                        const std::shared_ptr<arrow::DataType>& type, const std::vector<int8_t>& parts) {
    const int64_t rows = labels->length();
    arrow::FloatBuilder x0, x1;
    arrow::Int8Builder part;
    for (int64_t row = 0; row < rows; ++row) {
        (void)x0.Append(0.15f * static_cast<float>(row) - 0.6f);
        (void)x1.Append(static_cast<float>((row * 7) % 5) / 5.0f - 0.3f);
        if (!parts.empty()) (void)part.Append(parts[static_cast<size_t>(row)]);
    }
    std::vector<std::shared_ptr<arrow::Field>> fields = {arrow::field("x0", arrow::float32()),
                                                         arrow::field("x1", arrow::float32()),
                                                         arrow::field("label", type)};
    std::vector<std::shared_ptr<arrow::Array>> columns = {Finish(x0), Finish(x1), labels};
    if (!parts.empty()) {
        fields.push_back(arrow::field(cyxwiz::kSplitPartitionColumn, arrow::int8()));
        columns.push_back(Finish(part));
    }
    return arrow::Table::Make(arrow::schema(fields), columns, rows);
}

std::shared_ptr<cyxwiz::ArrowDataset> TableOf(const std::vector<int64_t>& labels, const std::string& name,
                                              const std::vector<int8_t>& parts = {}) {
    arrow::Int64Builder builder;
    for (const int64_t label : labels) (void)builder.Append(label);
    return std::make_shared<cyxwiz::ArrowDataset>(MakeTable(Finish(builder), arrow::int64(), parts), name);
}

std::shared_ptr<cyxwiz::ArrowDataset> TextTableOf(const std::vector<std::string>& labels, const std::string& name,
                                                  const std::vector<int8_t>& parts = {}) {
    arrow::StringBuilder builder;
    for (const auto& label : labels) (void)builder.Append(label);
    return std::make_shared<cyxwiz::ArrowDataset>(MakeTable(Finish(builder), arrow::utf8(), parts), name);
}

// The Train part is the fixture's six rows (five of class 0, one of class 1;
// balanced weights 0.6 and 3), the Test part four rows of both classes.
const std::vector<int64_t> kLabels = {0, 0, 0, 0, 0, 1, 0, 1, 1, 0};
const std::vector<int8_t> kParts = {0, 0, 0, 0, 0, 0, 2, 2, 2, 2};

// A balanced Cross Entropy graph as the compiler makes it: the label column
// read by the objective, a Dense(2) classifier from a fixed start.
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
    config.learning_rate = 0.5f;
    config.has_data_split = true;
    config.train_ratio = 0.6f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.4f;
    config.shuffle = false;
    config.dataset_roles.policy.shuffle = false;
    config.model_seed = 7;
    config.dataloader_seed = 11;
    config.split_seed = 3;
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
    cyxwiz::TrainingMetrics metrics;
    std::shared_ptr<cyxwiz::IExecutableModel> model;
    std::optional<cyxwiz::TrainedRun> run;
    std::string error;
};

// One epoch of a recipe's run: its test loss, its model and what Run Test
// keeps of it (the configuration it trained with, its label policy).
Trained TrainRecipe(const cyxwiz::TrainingRecipe& recipe, const cyxwiz::TrainingConfiguration& config) {
    Trained out;
    if (!recipe) {
        out.error = "no recipe: " + recipe.error;
        return out;
    }
    auto executor = recipe.make(config, config.batch_size, out.error);
    if (!executor) return out;
    try {
        executor->Train(1, config.batch_size, nullptr, nullptr, nullptr);
    } catch (const std::exception& e) {
        out.error = e.what();
    }
    out.metrics = executor->GetMetrics();
    if (out.error.empty() && out.metrics.terminal_status == "failed") out.error = out.metrics.terminal_reason;
    out.run = cyxwiz::TrainedRun{executor->GetConfig(), executor->GetLabelPolicy()};
    out.model = std::shared_ptr<cyxwiz::IExecutableModel>(executor->ReleaseModel());
    return out;
}

struct Tested {
    bool complete = false;
    float loss = 0.0f;
    std::string failure;
    std::vector<std::string> names;
    std::vector<int> truth;
};

// Run Test of `model` on a test role; `trained`: the run that trained it,
// null for a model with nothing kept (loaded from a file).
Tested RunTest(const cyxwiz::TrainingConfiguration& config, cyxwiz::TestRoleBuilder role,
               const std::shared_ptr<cyxwiz::IExecutableModel>& model, const cyxwiz::TrainedRun* trained,
               int batch_size) {
    Tested out;
    cyxwiz::TestExecutor tester(config, std::move(role));
    tester.SetModel(model);
    if (trained) tester.SetTrainedRun(*trained);
    try {
        tester.Test(batch_size);
    } catch (const std::exception& e) {
        out.failure = e.what();
    }
    const auto m = tester.GetMetrics();
    out.complete = m.is_complete;
    out.loss = m.test_loss;
    if (out.failure.empty() && !m.is_complete) out.failure = m.status_message;
    out.names = m.confusion_matrix.class_names;
    out.truth = m.ground_truth;
    return out;
}

// L2 for one kind: the run's policy holds the fixture's weights; Run Test of
// the run's model with the run kept gives the run's test loss, and so does a
// model with nothing kept (the policy rebuilt from the Train rows); without
// the weights the loss is another (the test rows weigh their classes).
void CheckBalancedRunTest(const std::string& kind, const json& fixture, const cyxwiz::TrainingRecipe& recipe,
                          const cyxwiz::TrainingConfiguration& config,
                          const std::vector<std::string>& expected_names = {}) {
    const Trained trained = TrainRecipe(recipe, config);
    Check(trained.error.empty() && trained.model && trained.metrics.has_test_metrics,
          kind + ": the balanced run trains and tests its held-out rows (" + trained.error + ")");
    if (!trained.model || !trained.run) return;
    const double tolerance = fixture.at("tolerance").get<double>();
    const auto expected = fixture.at("class_weights").get<std::vector<float>>();
    const auto& policy = trained.run->labels;
    bool weights = policy && policy->class_weights.size() == expected.size();
    for (size_t c = 0; weights && c < expected.size(); ++c)
        weights = std::fabs(policy->class_weights[c] - expected[c]) <= tolerance;
    Check(weights, kind + ": the run's weights are the PyTorch fixture's " + Shown(expected) + " (got " +
                       (policy ? Shown(policy->class_weights) : std::string("no policy")) + ")");

    const Tested kept = RunTest(config, recipe.make_test, trained.model, &*trained.run, config.batch_size);
    Check(kept.complete, kind + ": Run Test completes (" + kept.failure + ")");
    Check(std::fabs(kept.loss - trained.metrics.test_loss) <= 1e-6,
          kind + ": balanced Run Test loss equals the run's test loss (Run Test " + Shown(kept.loss) + ", run " +
              Shown(trained.metrics.test_loss) + ")");
    if (!expected_names.empty())
        Check(kept.names == expected_names,
              kind + ": Run Test names the classes " + Shown(expected_names) + " (got " + Shown(kept.names) + ")");

    const Tested loaded = RunTest(config, recipe.make_test, trained.model, nullptr, config.batch_size);
    Check(loaded.complete && std::fabs(loaded.loss - trained.metrics.test_loss) <= 1e-6,
          kind + ": a model with no kept policy gets it rebuilt from the Train rows: the run's test loss (Run Test " +
              Shown(loaded.loss) + ", run " + Shown(trained.metrics.test_loss) + "; " + loaded.failure + ")");

    auto unweighted = config;
    unweighted.loss_params["class_weight"] = "none";
    const Tested plain = RunTest(unweighted, recipe.make_test, trained.model, nullptr, config.batch_size);
    Check(plain.complete && std::fabs(plain.loss - trained.metrics.test_loss) > 1e-4,
          kind + ": the weights count here: unweighted the loss is another (" + Shown(plain.loss) + ")");
}

cyxwiz::RunDatasets DatasetsOf(const std::map<std::string, std::shared_ptr<cyxwiz::ArrowDataset>>& memory,
                               const std::map<std::string, std::shared_ptr<cyxwiz::ParquetBackedDataset>>& disk,
                               std::shared_ptr<const cyxwiz::SparseFeatureDataset> sparse) {
    cyxwiz::RunDatasets data;
    data.arrow = [memory](const std::string& name) -> std::shared_ptr<cyxwiz::ArrowDataset> {
        const auto it = memory.find(name);
        return it == memory.end() ? nullptr : it->second;
    };
    data.parquet = [disk](const std::string& name) -> std::shared_ptr<cyxwiz::ParquetBackedDataset> {
        const auto it = disk.find(name);
        return it == disk.end() ? nullptr : it->second;
    };
    data.sparse = [sparse](const std::string& name) -> std::shared_ptr<const cyxwiz::SparseFeatureDataset> {
        return sparse && name == sparse->GetName() ? sparse : nullptr;
    };
    return data;
}

// Ten rows of four sparse features, the codes kLabels named ham / spam, the
// rows marked as kParts.
std::shared_ptr<const cyxwiz::SparseFeatureDataset> MakeSparse() {
    cyxwiz::SparseFeatureDataset::Contents contents;
    contents.name = "tfidf";
    contents.num_rows = 10;
    contents.num_features = 4;
    for (int row = 0; row <= 10; ++row) contents.row_offsets.push_back(row * 2);
    for (int row = 0; row < 10; ++row) {
        // Two features per row, in column order.
        contents.column_indices.push_back(std::min(row % 4, (row + 2) % 4));
        contents.column_indices.push_back(std::max(row % 4, (row + 2) % 4));
        contents.values.push_back(0.1f * static_cast<float>(row + 1));
        contents.values.push_back(1.0f - 0.07f * static_cast<float>(row));
    }
    contents.feature_names = {"a", "b", "c", "d"};
    arrow::Int32Builder codes;
    for (const int64_t label : kLabels) (void)codes.Append(static_cast<int32_t>(label));
    contents.labels = std::make_shared<arrow::ChunkedArray>(Finish(codes));
    contents.label_name = "label";
    contents.class_names = {"ham", "spam"};
    contents.partition = kParts;
    auto sparse = cyxwiz::SparseFeatureDataset::Create(std::move(contents));
    if (!sparse.ok()) std::cout << "the sparse set: " << sparse.status().ToString() << '\n';
    return sparse.ok() ? *sparse : nullptr;
}

void TestTablesAndSparse(const fs::path& work, const json& fixture) {
    const auto memory_table = TableOf(kLabels, "in_memory", kParts);
    const auto disk_path = work / "on_disk.parquet";
    Check(memory_table->ExportParquet(disk_path.string()), "the marked table exports to Parquet");
    const auto disk_table = cyxwiz::ParquetBackedDataset::Open(disk_path.string(), "on_disk");
    Check(disk_table != nullptr, "the Parquet file opens");
    // A supplied Test table of texts: the Training table is all Train.
    const auto train_text = TextTableOf({"cat", "cat", "cat", "cat", "cat", "dog"}, "train_text");
    const auto test_text = TextTableOf({"cat", "dog", "dog", "cat"}, "test_text");
    const auto sparse = MakeSparse();
    Check(sparse != nullptr, "the sparse set is made");
    const auto data = DatasetsOf({{"in_memory", memory_table}, {"train_text", train_text}, {"test_text", test_text}},
                                 {{"on_disk", disk_table}}, sparse);

    {
        const auto config = BalancedConfig(work, "in_memory");
        CheckBalancedRunTest("table in memory", fixture, cyxwiz::ResolveRun(config, data), config);
    }
    if (disk_table) {
        const auto config = BalancedConfig(work, "on_disk");
        CheckBalancedRunTest("table on disk", fixture, cyxwiz::ResolveRun(config, data), config);
    }
    {
        // L5: the supplied Test table's classes are named (they were class
        // numbers: its batcher named none).
        auto config = BalancedConfig(work, "train_text");
        config.dataset_roles.test = {"test_text", "label", 3, true};
        config.dataset_roles.policy.train_ratio = 1.0f;
        config.dataset_roles.policy.dev_ratio = 0.0f;
        config.dataset_roles.policy.test_ratio = 0.0f;
        CheckBalancedRunTest("supplied Test table", fixture, cyxwiz::ResolveRun(config, data), config, {"cat", "dog"});
    }
    if (sparse) {
        auto config = BalancedConfig(work, "tfidf");
        config.input_size = 4;
        config.input_shape = {4};
        CheckBalancedRunTest("sparse set", fixture, cyxwiz::ResolveRun(config, data), config, {"ham", "spam"});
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

// Images or audio clips in two class folders, ten of class_a and two of
// class_b, split stratified half and half: Train five and one (the 5:1
// fixture), Test the same.
cyxwiz::TrainingConfiguration MediaConfig(const fs::path& work, const std::string& name) {
    auto config = BalancedConfig(work, name);
    config.loss_params.erase("ignore_index");
    config.preprocessing.has_onehot = true;
    config.preprocessing.num_classes = 2;
    config.target.origin = cyxwiz::TargetOrigin::DatasetStructure;
    config.target.primary_column.clear();
    config.dataset_roles.train = {};
    config.train_ratio = 0.5f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.5f;
    config.stratified = true;
    return config;
}

void TestImagesAndAudio(const fs::path& work, const json& fixture) {
    {
        const fs::path root = work / "images";
        for (int i = 0; i < 10; ++i)
            WriteBmp(root / "class_a" / ("a" + std::to_string(i) + ".bmp"), 200, static_cast<uint8_t>(i * 20), 0);
        for (int i = 0; i < 2; ++i)
            WriteBmp(root / "class_b" / ("b" + std::to_string(i) + ".bmp"), 0, static_cast<uint8_t>(40 + i * 30), 200);
        cyxwiz::SetProjectCacheRoot((work / "project").string());
        cyxwiz::DataRegistry::ImageDatasetEntry entry;
        entry.folder_path = root.string();
        entry.layout = 0;
        entry.num_images = 12;
        entry.num_classes = 2;
        entry.class_names = {"class_a", "class_b"};
        entry.display_names = {"Apples", ""};

        auto config = MediaConfig(work, "images");
        config.preprocessing_domain = cyxwiz::PreprocessingDomain::Image;
        config.image_preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
        config.image_preprocessing.target_width = 2;
        config.image_preprocessing.target_height = 2;
        config.input_shape = {2, 2, 3};
        config.input_size = 12;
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
        // The names shown are the Data Input's display names.
        CheckBalancedRunTest("images", fixture, cyxwiz::ImageTrainingRecipe(entry), config, {"Apples", "class_b"});
    }
    {
        const fs::path root = work / "audio";
        for (int i = 0; i < 10; ++i) WriteClip(root / "class_a" / ("a" + std::to_string(i) + ".wav"), i);
        for (int i = 0; i < 2; ++i) WriteClip(root / "class_b" / ("b" + std::to_string(i) + ".wav"), 3 + i * 2);
        cyxwiz::DataRegistry::AudioDatasetEntry entry;
        entry.folder_path = root.string();
        entry.labeled_subdirs = true;
        entry.target_sr = 8000;
        entry.max_duration = 0.016f;
        cyxwiz::LoadAudioManifest(entry);

        auto config = MediaConfig(work, "audio");
        config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
        config.audio_preprocessing.has_feature_node = true;
        config.audio_preprocessing.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
        config.audio_preprocessing.spec.n_fft = 16;
        config.audio_preprocessing.spec.hop_length = 8;
        cyxwiz::CompiledLayer flatten;  // the features are [frames, bins]; a Dense reads one row
        flatten.type = gui::NodeType::Flatten;
        config.layers.insert(config.layers.begin(), flatten);
        CheckBalancedRunTest("audio", fixture, cyxwiz::AudioTrainingRecipe(entry), config, {"class_a", "class_b"});
    }
}

// Q16: a graph whose loss or output width changed since training is refused
// by Run Test, naming what changed; so is training data whose Train rows now
// give other classes than the model trained on.
void TestChangedGraphOrDataRefused(const fs::path& work) {
    const auto table = TextTableOf({"cat", "cat", "dog", "cat", "dog", "cat", "dog", "cat"}, "pets",
                                   {0, 0, 0, 0, 0, 0, 2, 2});
    const auto other = TextTableOf({"cow", "cow", "dog", "cow", "dog", "cow", "dog", "cow"}, "pets_now",
                                   {0, 0, 0, 0, 0, 0, 2, 2});
    auto config = BalancedConfig(work, "pets");
    config.loss_params.erase("class_weight");
    const auto recipe = cyxwiz::ArrowTrainingRecipe(table, "label");
    const Trained trained = TrainRecipe(recipe, config);
    Check(trained.error.empty() && trained.model, "the pets run trains (" + trained.error + ")");
    if (!trained.model) return;
    const std::string refusal = "the graph changed since training";

    const Tested same = RunTest(config, recipe.make_test, trained.model, &*trained.run, 4);
    Check(same.complete, "the same graph tests (" + same.failure + ")");

    // The manager hands the UI one immutable result, including the full
    // class matrix and the nested inputs used by Explain. An explicit
    // by-value read must still be an independent copy.
    auto& tasks = cyxwiz::AsyncTaskManager::Instance();
    tasks.Initialize(1);
    auto& manager = cyxwiz::TestManager::Instance();
    bool published = false;
    Check(manager.StartTesting(config, recipe.make_test, 4, trained.model,
        [&](const cyxwiz::TestingMetrics& rows) {
            const auto saved = manager.GetLastResultsSnapshot();
            published = saved && saved.get() == &rows && rows.ground_truth == same.truth && !rows.predictions.empty() &&
                        !rows.class_probabilities.empty() && !rows.kept_inputs.empty() &&
                        !rows.kept_inputs.front().values.empty() &&
                        saved->predictions.data() == rows.predictions.data() &&
                        saved->class_probabilities.data() == rows.class_probabilities.data() &&
                        saved->kept_inputs.front().values.data() == rows.kept_inputs.front().values.data();
        }, std::nullopt, trained.run), "the pets test starts on the manager worker");
    manager.WaitForTestingStop();
    tasks.ProcessCompletedCallbacks();
    tasks.Shutdown();
    Check(published, "the callback and published pets test share prediction, score and Explain storage");
    if (published) {
        const auto copy = manager.GetCurrentMetrics();
        const auto& saved = manager.GetLastResults();
        Check(copy.class_probabilities == saved.class_probabilities &&
                  copy.class_probabilities.data() != saved.class_probabilities.data(),
              "an explicit by-value metrics read keeps its own scores");
    }

    auto loss_changed = config;
    loss_changed.loss_type = gui::NodeType::NLLLoss;
    const Tested by_loss = RunTest(loss_changed, recipe.make_test, trained.model, &*trained.run, 4);
    Check(!by_loss.complete && by_loss.failure.find(refusal) != std::string::npos &&
              by_loss.failure.find("train again or load the matching checkpoint") != std::string::npos,
          "a graph whose loss changed since training is refused by Run Test (got '" + by_loss.failure + "')");

    auto width_changed = config;
    width_changed.output_size = 3;
    width_changed.layers.back().units = 3;
    const Tested by_width = RunTest(width_changed, recipe.make_test, trained.model, &*trained.run, 4);
    Check(!by_width.complete && by_width.failure.find(refusal) != std::string::npos,
          "a graph whose output width changed since training is refused by Run Test (got '" + by_width.failure + "')");

    auto weights_changed = config;
    weights_changed.loss_params["class_weight"] = "balanced";
    const Tested by_weights = RunTest(weights_changed, recipe.make_test, trained.model, &*trained.run, 4);
    Check(!by_weights.complete && by_weights.failure.find(refusal) != std::string::npos,
          "a loss whose class weights changed since training is refused (got '" + by_weights.failure + "')");

    const Tested by_data =
        RunTest(config, cyxwiz::ArrowTrainingRecipe(other, "label").make_test, trained.model, &*trained.run, 4);
    Check(!by_data.complete && by_data.failure.find("the training data changed since training") != std::string::npos,
          "training data whose Train rows now give other classes is refused (got '" + by_data.failure + "')");
}

// 2.4b's gap: a table read whole as the Test set (EntireProvidedDataset)
// takes the trained run's classes. Labels 1..3 trained as classes 0..2: a
// Test table holding only 2 and 3 reads 1 and 2 (it numbered its own: 0, 1).
// With nothing kept there are no Train rows to number its classes from: a
// renumbered or text label is refused with the reason.
void TestWholeTestTableTakesTheTrainedClasses(const fs::path& work) {
    auto config = BalancedConfig(work, "one_to_three");
    config.loss_params.erase("class_weight");
    config.output_size = 3;
    config.layers.back().units = 3;
    config.train_ratio = 1.0f;
    config.test_ratio = 0.0f;
    const auto table = TableOf({1, 2, 3, 1, 2, 3}, "one_to_three");
    const Trained trained = TrainRecipe(cyxwiz::ArrowTrainingRecipe(table, "label"), config);
    Check(trained.error.empty() && trained.model, "the 1..3 run trains (" + trained.error + ")");
    if (!trained.model) return;
    const auto whole = TableOf({2, 3, 3, 2}, "two_and_three");
    const auto role = cyxwiz::ArrowTestRole(whole, "label", cyxwiz::TestDatasetScope::EntireProvidedDataset);
    const Tested kept = RunTest(config, role, trained.model, &*trained.run, 4);
    Check(kept.complete && kept.truth == std::vector<int>({1, 2, 2, 1}),
          "a whole Test table holding 2 and 3 reads the trained classes 1, 2, 2, 1 (got " + Shown(kept.truth) + "; " +
              kept.failure + ")");
    Check(kept.names == std::vector<std::string>({"1", "2", "3"}),
          "the whole Test table's classes are named as trained (got " + Shown(kept.names) + ")");
    const Tested loose = RunTest(config, role, trained.model, nullptr, 4);
    Check(!loose.complete && loose.failure.find("the trained run's classes") != std::string::npos,
          "with nothing kept, a whole Test table of renumbered labels is refused (got '" + loose.failure + "')");
}

// Runs without class labels test as before: a regression (no policy), a run
// with no compiled objective.
void TestRunsWithoutLabels(const fs::path& work) {
    {
        auto config = BalancedConfig(work, "regression");
        config.loss_type = gui::NodeType::MSELoss;
        config.loss_params.clear();
        config.output_size = 1;
        config.layers.back().units = 1;
        const auto table = TableOf(kLabels, "regression", kParts);
        const auto recipe = cyxwiz::ArrowTrainingRecipe(table, "label");
        const Trained trained = TrainRecipe(recipe, config);
        Check(trained.error.empty() && trained.model && trained.run && !trained.run->labels,
              "a regression run has no label policy and trains (" + trained.error + ")");
        if (trained.model) {
            const Tested tested = RunTest(config, recipe.make_test, trained.model, &*trained.run, 6);
            Check(tested.complete && std::fabs(tested.loss - trained.metrics.test_loss) <= 1e-6,
                  "a regression's Run Test loss is the run's test loss (" + Shown(tested.loss) + ", " +
                      Shown(trained.metrics.test_loss) + "; " + tested.failure + ")");
        }
    }
    {
        auto config = BalancedConfig(work, "no_objective");
        config.loss_params.erase("class_weight");
        config.target = {};
        const auto table = TableOf(kLabels, "no_objective", kParts);
        const auto recipe = cyxwiz::ArrowTrainingRecipe(table, "label");
        const Trained trained = TrainRecipe(recipe, config);
        Check(trained.error.empty() && trained.model && trained.run && !trained.run->labels,
              "a run with no compiled objective has no label policy and trains (" + trained.error + ")");
        if (trained.model) {
            const Tested tested = RunTest(config, recipe.make_test, trained.model, &*trained.run, 6);
            Check(tested.complete && std::fabs(tested.loss - trained.metrics.test_loss) <= 1e-6,
                  "its Run Test loss is the run's test loss (" + Shown(tested.loss) + ", " +
                      Shown(trained.metrics.test_loss) + "; " + tested.failure + ")");
        }
    }
}

// The Local Debug loss explainer shows the weights the debug step's loss
// used: the run's policy's (balanced was empty: the compiled settings hold
// none).
void TestLossExplainerShowsThePolicysWeights(const fs::path& work, const json& fixture) {
    const auto config = BalancedConfig(work, "explained");
    auto policy = std::make_shared<cyxwiz::LabelPolicy>();
    policy->mode = cyxwiz::LabelMode::ClassIndex;
    policy->num_classes = 2;
    policy->class_weights = fixture.at("class_weights").get<std::vector<float>>();
    cyxwiz::DebugLossMetricExplainer explainer;
    const auto with_policy = explainer.BuildTrace("explained-run", config, {}, {}, policy.get());
    const auto shown = with_policy.payload["rows"][0]["class_weights"].get<std::vector<float>>();
    Check(shown == policy->class_weights,
          "the loss explainer shows the policy's weights " + Shown(policy->class_weights) + " (got " + Shown(shown) + ")");
    const auto without = explainer.BuildTrace("explained-run", config, {}, {});
    Check(without.payload["rows"][0]["class_weights"].empty(),
          "without the run's policy (no Train part) the explainer shows none, as the debug step used none");
    // The Loss & metrics view words the values, named when the policy names
    // its classes.
    const std::string numbered = cyxwiz::DebugLossMetricExplainer::DescribeClassWeights(with_policy.payload["rows"][0]);
    Check(numbered == "class weights: 0.6, 3", "the view shows the weights by class number (got '" + numbered + "')");
    policy->classes = {"cat", "dog"};
    const auto named_trace = explainer.BuildTrace("explained-run", config, {}, {}, policy.get());
    const std::string named = cyxwiz::DebugLossMetricExplainer::DescribeClassWeights(named_trace.payload["rows"][0]);
    Check(named == "class weights: cat 0.6, dog 3", "the view names the weights' classes (got '" + named + "')");
    const std::string none = cyxwiz::DebugLossMetricExplainer::DescribeClassWeights(without.payload["rows"][0]);
    Check(none == "class weights: none", "the view says none for an unweighted loss (got '" + none + "')");
}

// Every message the runs log, Debug included, while `capture` is alive: a
// balanced run must not say its loss is unweighted (it is weighted).
class LogCapture {
public:
    LogCapture() : sink_(std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(100000)) {
        auto logger = spdlog::default_logger();
        level_ = logger->level();
        for (auto& sink : logger->sinks()) sink_levels_.push_back(sink->level());
        for (auto& sink : logger->sinks())
            if (sink->level() < level_) sink->set_level(level_);
        sink_->set_level(spdlog::level::debug);
        logger->sinks().push_back(sink_);
        logger->set_level(spdlog::level::debug);
    }
    ~LogCapture() {
        auto logger = spdlog::default_logger();
        auto& sinks = logger->sinks();
        sinks.erase(std::remove(sinks.begin(), sinks.end(), sink_), sinks.end());
        for (size_t i = 0; i < sinks.size() && i < sink_levels_.size(); ++i) sinks[i]->set_level(sink_levels_[i]);
        logger->set_level(level_);
    }
    std::vector<std::string> Lines() const { return sink_->last_formatted(); }

private:
    std::shared_ptr<spdlog::sinks::ringbuffer_sink_mt> sink_;
    spdlog::level::level_enum level_;
    std::vector<spdlog::level::level_enum> sink_levels_;
};

}  // namespace

int main() {
    const fs::path work = fs::temp_directory_path() / "cyxwiz_run_test_trained_labels";
    std::error_code ignored;
    fs::remove_all(work, ignored);
    fs::create_directories(work);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work / "debug_runs");
    if (!cyxwiz::test::BeginTrainingOracleTest("test_run_test_trained_labels")) return 1;

    const json fixture = LoadFixture();
    if (!fixture.empty()) {
        // The balanced runs (training, validation, Run Test) log nothing that
        // calls their weighted loss unweighted.
        std::vector<std::string> lines;
        {
            LogCapture capture;
            TestTablesAndSparse(work, fixture);
            TestImagesAndAudio(work, fixture);
            lines = capture.Lines();
        }
        size_t unweighted = 0;
        for (const auto& line : lines)
            if (line.find("the loss is unweighted") != std::string::npos) ++unweighted;
        Check(!lines.empty() && unweighted == 0,
              "a balanced run logs no 'the loss is unweighted' line (got " + std::to_string(unweighted) + " of " +
                  std::to_string(lines.size()) + " lines)");
        TestLossExplainerShowsThePolicysWeights(work, fixture);
    }
    TestChangedGraphOrDataRefused(work);
    TestWholeTestTableTakesTheTrainedClasses(work);
    TestRunsWithoutLabels(work);

    if (const std::string problem = cyxwiz::test::TrainingDeviceProblem(); !problem.empty())
        Check(false, "training device: " + problem);
    fs::remove_all(work, ignored);
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "Run Test with the trained run's labels passed\n";
    return 0;
}
