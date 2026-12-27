#include "../src/core/arrow_dataset.h"
#include "role_transform_test_util.h"
#include "../src/core/debug_sample_source.h"
#include "computation_truth/test_device_selection.h"
#include <algorithm>
#include "../src/core/dataset_batcher.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/model_builder.h"
#include "../src/core/data_registry.h"
#include "../src/core/training_input_preparation.h"
#include "../src/core/split_partitioning.h"

#include <arrow/api.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

void CheckFinite(float value, const std::string& message) {
    Check(std::isfinite(value), message);
}

std::filesystem::path WriteTextCsv(const std::filesystem::path& dir) {
    const auto path = dir / "runtime_text.csv";
    std::ofstream out(path, std::ios::binary);
    out << "text,label\n"
           "Small happy text sample,positive\n"
           "Another happy sample,positive\n"
           "Sad text pipeline example,negative\n"
           "Another sad example,negative\n";
    return path;
}

gui::MLNode WithPins(gui::MLNode node) {
    node.inputs = {{0, gui::PinType::Tensor, "in", true}};
    node.outputs = {{0, gui::PinType::Tensor, "out", false}};
    return node;
}

gui::MLNode MakeDataInputNode(const std::filesystem::path& csv) {
    gui::MLNode node;
    node.id = 1;
    node.type = gui::NodeType::DataInput;
    node.category = gui::NodeCategory::DataPipeline;
    node.name = "Data Input";
    node.parameters = {{"source_type", "file"}, {"file_path", csv.string()},
                       {"type", "csv"}, {"has_header", "true"}};
    return WithPins(node);
}

gui::MLNode MakeTokenizerNode() {
    gui::MLNode node;
    node.id = 2;
    node.type = gui::NodeType::TextTokenizer;
    node.category = gui::NodeCategory::TextProcessing;
    node.name = "Text Tokenizer";
    node.parameters = {
        {"text_col", "text"},
        {"label_col", "label"},
        {"tokenizer_type", "1"},
        {"max_length", "4"},
        {"lowercase", "true"},
        {"min_word_freq", "1"},
        {"max_vocab_size", "100"},
    };
    return WithPins(node);
}

cyxwiz::TrainingConfiguration MakeTrainingConfig(
    const std::filesystem::path& checkpoint_dir) {
    cyxwiz::TrainingConfiguration config;
    config.dataset_name = "runtime_text";
    config.input_size = 4;
    config.input_shape = {4};
    config.output_size = 2;
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Text;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::Adam;
    config.learning_rate = 0.001f;
    // Train the first three quarters, Validation the rest, in file order (the
    // cut a run without a Data Split once got; it is now the seeded rule at
    // its three shares, so the cut is asked for).
    config.train_ratio = 0.75f;
    config.val_ratio = 0.25f;
    config.test_ratio = 0.0f;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = false;
    config.num_workers = 0;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.checkpoint_dir = checkpoint_dir.string();

    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 2;
    config.layers.push_back(dense);
    return config;
}

void CheckPreparedTextSplit(const std::filesystem::path& dir) {
    const auto csv = dir / "sources.csv";
    {
        std::ofstream out(csv);
        out << "text,origin,other\n";
        for (int i = 0; i < 50; ++i)
            out << "document " << i << "," << (i < 20 ? "north" : "south") << "," << (i % 2) << "\n";
    }
    auto source = MakeDataInputNode(csv);
    source.parameters["file_category"] = "text";
    source.parameters["text_label_column"] = "origin";
    auto tokenizer = MakeTokenizerNode();
    tokenizer.parameters["label_col"] = "origin";
    gui::MLNode split{};
    split.id = 3;
    split.type = gui::NodeType::DataSplit;
    split.inputs = {{31, gui::PinType::Dataset, "Training Dataset", true}};
    split.parameters = {{"stratified", "true"}, {"seed", "73"}};
    const std::vector<gui::NodeLink> links = {{1, 1, 0, 2, 0}, {2, 2, 0, 3, 31}};
    auto& registry = cyxwiz::DataRegistry::Instance();
    // The GUI loads the source before computing the prepared-cache key.
    const std::string dataset_name = "review_sources";
    source.parameters["dataset_name"] = dataset_name;
    Check(registry.LoadTabularCSV(csv.string(), dataset_name, true, ',', 0, 0, false) ==
              cyxwiz::DataRegistry::TabularLoadBackend::InMemory, "register the source schema");
    cyxwiz::MaterializationCacheConfig cache;
    cache.cache_root = dir / "split_cache";
    cache.mode = cyxwiz::MaterializationCacheMode::Rebuild;
    const auto prepare = [&](bool cached) {
        const auto result = cyxwiz::PrepareStepResult({split, tokenizer, source}, links, 2, registry, {}, cache);
        Check(result.ok && result.from_disk == cached, "text split cache selection: " + result.error);
        const auto dataset = registry.GetArrowDataset(result.dataset);
        Check(dataset && dataset->GetArrowTable(), "prepared text table");
        const auto table = dataset->GetArrowTable();
        const auto field = table->schema()->GetFieldByName(cyxwiz::kSplitPartitionColumn);
        Check(field && field->metadata() &&
                  field->metadata()->Get("cyxwiz.partition.method").ValueOr("") == "By class",
              "class split survives tokenization and reload");
        const auto parts = cyxwiz::PartitionValues(table);
        Check(parts.size() == 50, "each source row keeps its role");
        registry.UnregisterTabularDataset(result.dataset);
        return parts;
    };
    const auto first = prepare(false);
    std::vector<int> counts(6);
    for (size_t i = 0; i < first.size(); ++i) {
        Check(first[i] >= 0 && first[i] < 3, "valid split role");
        ++counts[(i < 20 ? 0 : 3) + first[i]];
    }
    Check(counts == std::vector<int>({16, 2, 2, 24, 3, 3}), "preserve unequal class shares");
    cache.mode = cyxwiz::MaterializationCacheMode::Auto;
    Check(prepare(true) == first, "reload the identical assignments");
    split.parameters["seed"] = "74";
    cache.mode = cyxwiz::MaterializationCacheMode::Rebuild;
    const auto second = prepare(false);
    Check(second != first, "new seed changes assignments");
    cache.mode = cyxwiz::MaterializationCacheMode::Auto;
    split.parameters["seed"] = "73";
    Check(prepare(true) == first, "a different seed cannot overwrite the first split");
    // The compiler can leave the general preparation flag off for text.
    // Local Debug must still select the requested tokenized row, in file order.
    const std::vector<gui::MLNode> nodes = {split, tokenizer, source};
    const char* parts[] = {"train", "validation", "test"};
    for (int role = 0; role < 3; ++role) {
        auto config = MakeTrainingConfig(dir);
        config.dataset_name = dataset_name;
        config.dataset_roles.train.label_column = "origin";
        config.dataset_roles.train.dataset_name = dataset_name;
        config.data_source_node_id = source.id;
        config.data_split_node_id = split.id;
        config.has_data_split = true;
        config.training_data_needs_pipeline_run = false;
        config.input_size = 1;
        config.input_shape = {1};
        cyxwiz::DebugSampleRequest request;
        request.nodes = &nodes;
        request.links = &links;
        request.cache_config = cache;
        request.index = static_cast<size_t>(std::find(first.begin(), first.end(), role) - first.begin());
        const auto sample = cyxwiz::MakeDebugSample(config, request);
        Check(sample.ok(), "Local Debug on prepared text: " + sample.unavailable);
        Check(config.dataset_name != dataset_name && config.dataset_roles.train.label_column == "y" &&
              config.input_size == 4 && sample.features.Shape() == std::vector<size_t>{1, 4},
              "use the prepared token width and renamed target");
        Check(sample.description.find(dataset_name + " (4 prepared features)") != std::string::npos,
              "name the graph source and feature width in the sample description");
        Check(sample.item_indices == std::vector<size_t>{request.index} && sample.table_split &&
              sample.table_split->selected_part == parts[role] && sample.table_split->train == 40 &&
              sample.table_split->validation == 5 && sample.table_split->test == 5,
              "report the original selected row and real prepared split for " + std::string(parts[role]));
        registry.UnregisterTabularDataset(config.dataset_name);
    }
    registry.UnregisterTabularDataset(dataset_name);
}

} // namespace

int main() {
    const auto work_dir =
        std::filesystem::temp_directory_path() /
        "cyxwiz_text_arrow_training_launch";
    std::filesystem::create_directories(work_dir);
    std::filesystem::current_path(work_dir);
    Check(cyxwiz::test::SelectTestDeviceFromEnvironment(), "requested device");
    CheckPreparedTextSplit(work_dir);

    // The step before training runs in the pipeline run (TOFIX178 S0-e),
    // the same engine as the canvas; training reads its result.
    std::vector<gui::MLNode> nodes = {
        MakeDataInputNode(WriteTextCsv(work_dir)),
        MakeTokenizerNode(),
    };
    std::vector<gui::NodeLink> links = {
        {1, 1, 0, 2, 0, gui::LinkType::TensorFlow},
    };
    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto prepared = cyxwiz::PrepareStepResult(nodes, links, 2, registry, {}, {});
    Check(prepared.ok && prepared.ran, "the tokenizer step runs: " + prepared.error);
    auto dataset = registry.GetArrowDataset(prepared.dataset);
    Check(dataset != nullptr && dataset->GetArrowTable() != nullptr, "the prepared table should be registered");
    Check(dataset->GetArrowTable()->GetColumnByName("y") != nullptr,
          "the prepared table should expose the y label column");

    std::atomic<bool> started{false};
    std::atomic<bool> completed{false};
    std::atomic<bool> success{false};

    const auto checkpoint_dir = work_dir / "checkpoints";
    auto config = MakeTrainingConfig(checkpoint_dir);
    std::thread worker([&]() {
        started.store(true);

        cyxwiz::ArrowDatasetBatcher batcher(
            dataset,
            "y",
            /*batch_size=*/2,
            /*shuffle=*/false,
            config.train_ratio,
            /*is_training=*/true);
        batcher.SetRoleTransform(cyxwiz::test::OneHotTargets(2));

        auto batch = batcher.GetNextBatch();
        Check(batch.IsValid(), "worker training batch should be valid");
        Check(batch.data.Shape().size() == 2,
              "worker feature tensor should be 2D");
        Check(batch.data.Shape()[1] == 4,
              "worker feature width should equal max_length");

        auto built = cyxwiz::BuildSequentialFromConfig(config);
        Check(built.ok(), "worker should build model/loss/optimizer");
        Check(built.model != nullptr, "worker missing model");
        Check(built.loss != nullptr, "worker missing loss");
        Check(built.optimizer != nullptr, "worker missing optimizer");

        auto predictions = built.model->Forward(batch.data);
        auto loss = built.loss->Forward(predictions, batch.labels);
        Check(loss.NumElements() == 1, "worker loss should be scalar");
        CheckFinite(loss.Data<float>()[0], "worker loss should be finite");

        auto grad = built.loss->Backward(predictions, batch.labels);
        built.model->Backward(grad);
        built.model->UpdateParameters(built.optimizer.get());

        success.store(true);
        completed.store(true);
    });
    worker.join();

    Check(started.load(), "worker training launch should start");
    Check(completed.load(), "worker training launch should complete");
    Check(success.load(), "worker training launch should succeed");

    registry.UnregisterTabularDataset(prepared.dataset);
    std::cout << "Text Arrow runtime training launch passed\n";
    return 0;
}
