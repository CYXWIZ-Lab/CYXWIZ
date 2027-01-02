#include "../src/core/arrow_dataset.h"
#include "role_transform_test_util.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/data_registry.h"
#include "../src/core/gcc_diagnostics.h"
#include "../src/core/dataset_batcher.h"
#include "../src/core/model_builder.h"
#include "../src/core/node_executors/count_vectorizer_operator.h"
#include "../src/core/node_executors/pipeline_operator_factory.h"
#include "../src/core/node_executors/text_tokenizer_operator.h"
#include "../src/core/node_executors/text_column_utils.h"
#include "../src/core/parquet_arrow_batcher.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/data_budget.h"
#include "../src/core/pipeline_executor.h"
#include "../src/core/prepared_data_cache.h"
#include "../src/core/process_memory_snapshot.h"
#include "../src/core/training_input_preparation.h"
#include "../src/core/pipeline_runtime_capabilities.h"
#include "../src/core/sequence_arrow_batcher.h"
#include "../src/core/sequence_tag_metrics.h"
#include "../src/core/sparse_feature_dataset_batcher.h"
#include "../src/core/training_trace_collector.h"
#include "../src/core/training_run_comparison.h"
#include "../src/core/run_measure.h"
#include "../src/core/pair_recall_collector.h"
#include "../src/gui/graph_training_launcher.h"
#include "../src/gui/panels/training_plot_panel.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

#include <atomic>
#include <cmath>
#include <cctype>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <nlohmann/json.hpp>

namespace {

constexpr const char* kDatasetName = "gui_text_runtime";
constexpr const char* kUnusedDatasetName = "unused_gui_text_runtime";
constexpr const char* kScopeTextDatasetName = "gui_text_runtime_scope_legacy_text";
constexpr const char* kSavedNerDatasetName = "gui_text_runtime_scope_ner";

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

using json = nlohmann::json;

bool WaitFor(const std::function<bool()>& predicate,
             std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
        cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
        if (predicate()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (std::chrono::steady_clock::now() < deadline);

    cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
    return predicate();
}

bool HasActiveTaskNamed(const std::string& name) {
    const auto tasks = cyxwiz::AsyncTaskManager::Instance().GetActiveTasks();
    return std::any_of(
        tasks.begin(), tasks.end(), [&name](const cyxwiz::TaskInfo& task) {
            return task.name == name;
        });
}

std::filesystem::path FindRepoRoot() {
    auto dir = std::filesystem::current_path();
    while (!dir.empty()) {
        if (std::filesystem::exists(dir / "cyxwiz-engine" / "CMakeLists.txt") &&
            std::filesystem::exists(dir / "examples" / "cyxgraph")) {
            return dir;
        }
        const auto parent = dir.parent_path();
        if (parent == dir) {
            break;
        }
        dir = parent;
    }
    return std::filesystem::current_path();
}

std::string ReadFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    Check(in.is_open(), "could not open " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void CheckFinite(float value, const std::string& message) {
    Check(std::isfinite(value), message);
}

bool ParseBoolValue(const std::string& value, bool fallback) {
    std::string normalized = value;
    for (auto& ch : normalized) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }

    if (normalized == "true" || normalized == "1" || normalized == "yes" ||
        normalized == "on") {
        return true;
    }
    if (normalized == "false" || normalized == "0" || normalized == "off" ||
        normalized == "no") {
        return false;
    }
    return fallback;
}

std::string JsonToString(const json& value) {
    if (value.is_string()) {
        return value.get<std::string>();
    }
    if (value.is_number_integer()) {
        return std::to_string(value.get<long long>());
    }
    if (value.is_number_float()) {
        std::ostringstream out;
        out << value.get<double>();
        return out.str();
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? "true" : "false";
    }
    return value.dump();
}

std::map<std::string, std::string> ReadParametersFromJson(
    const json& params_json) {
    std::map<std::string, std::string> params;
    if (!params_json.is_object()) {
        return params;
    }
    for (auto it = params_json.begin(); it != params_json.end(); ++it) {
        params[it.key()] = JsonToString(it.value());
    }
    return params;
}

std::pair<std::vector<gui::MLNode>, std::vector<gui::NodeLink>>
LoadCyxGraphForTest(const std::filesystem::path& path) {
    const auto root = json::parse(ReadFile(path));
    Check(root.contains("nodes") && root["nodes"].is_array(),
          "saved graph should include nodes");
    Check(root.contains("links") && root["links"].is_array(),
          "saved graph should include links");

    std::vector<gui::MLNode> nodes;
    nodes.reserve(root["nodes"].size());
    for (const auto& node_json : root["nodes"]) {
        gui::MLNode node;
        node.id = node_json.value("id", 0);
        node.type = static_cast<gui::NodeType>(node_json.value("type", 0));
        node.name = node_json.value("name", std::string("node"));
        node.category = static_cast<gui::NodeCategory>(
            node_json.value("category", static_cast<int>(node.category)));
        if (node_json.contains("parameters")) {
            node.parameters = ReadParametersFromJson(node_json["parameters"]);
        }
        nodes.push_back(std::move(node));
    }

    std::vector<gui::NodeLink> links;
    links.reserve(root["links"].size());
    for (const auto& link_json : root["links"]) {
        gui::NodeLink link;
        link.id = link_json.value("id", 0);
        link.from_node = link_json.value("from_node", 0);
        link.to_node = link_json.value("to_node", 0);
        link.from_pin = link_json.value("from_pin", 0);
        link.to_pin = link_json.value("to_pin", 0);
        links.push_back(std::move(link));
    }

    return {nodes, links};
}

bool ParseBoolParam(const std::map<std::string, std::string>& params,
                   const std::string& key,
                   bool fallback) {
    auto it = params.find(key);
    if (it == params.end()) {
        return fallback;
    }
    return ParseBoolValue(it->second, fallback);
}

int ParseIntParam(const std::map<std::string, std::string>& params,
                 const std::string& key,
                 int fallback) {
    auto it = params.find(key);
    if (it == params.end()) {
        return fallback;
    }
    try {
        return std::stoi(it->second);
    } catch (...) {
        return fallback;
    }
}

float ParseFloatParam(const std::map<std::string, std::string>& params,
                     const std::string& key,
                     float fallback) {
    auto it = params.find(key);
    if (it == params.end()) {
        return fallback;
    }
    try {
        return std::stof(it->second);
    } catch (...) {
        return fallback;
    }
}

void AddLayerIfSequenceNode(const gui::MLNode& node,
                           cyxwiz::TrainingConfiguration& config) {
    if (node.type == gui::NodeType::Embedding ||
        node.type == gui::NodeType::Concatenate ||
        node.type == gui::NodeType::LSTM ||
        node.type == gui::NodeType::Dropout ||
        node.type == gui::NodeType::TimeDistributed) {
        cyxwiz::CompiledLayer layer;
        layer.type = node.type;
        layer.parameters = node.parameters;
        const auto it = node.parameters.find("units");
        if (it != node.parameters.end()) {
            try {
                layer.units = std::stoi(it->second);
            } catch (...) {
                layer.units = 0;
            }
        }
        config.layers.push_back(std::move(layer));
    }
}

cyxwiz::TrainingConfiguration MakeSavedNerGraphConfig(
    const std::vector<gui::MLNode>& nodes,
    const std::string& dataset_name,
    const std::filesystem::path& checkpoint_dir) {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = dataset_name;
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Text;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::Adam;
    config.learning_rate = 0.001f;
    config.train_ratio = 0.8f;
    config.val_ratio = 0.1f;
    config.test_ratio = 0.1f;
    config.split_seed = 42;
    config.batch_size = 32;
    config.epochs = 8;
    config.shuffle = true;
    config.drop_last = false;
    config.num_workers = 4;
    config.prefetch_factor = 2;
    config.log_interval = 10;
    config.validation_freq = 1;
    config.dataloader_seed = 42;
    config.grad_accum_steps = 1;
    config.save_best_checkpoint = true;
    config.early_stopping_patience = 5;
    config.checkpoint_dir = checkpoint_dir.string();
    config.sequence_batch.enabled = true;
    config.sequence_batch.token_column = "tokens";
    config.sequence_batch.pos_column = "pos_tags";
    config.sequence_batch.tag_column = "ner_tags";
    config.sequence_batch.sentence_id_column = "sentence_id";
    config.sequence_batch.ignore_index = 0;
    config.sequence_batch.target_ignore_index = 0;
    config.sequence_batch.max_sequence_length = 96;

    for (const auto& node : nodes) {
        if (node.type == gui::NodeType::DataInput) {
            config.data_source_node_id = node.id;
        } else if (node.type == gui::NodeType::DataSplit) {
            config.has_data_split = true;
            config.train_ratio =
                ParseFloatParam(node.parameters, "train_ratio", 0.80f);
            config.val_ratio = ParseFloatParam(node.parameters, "val_ratio", 0.10f);
            config.test_ratio = ParseFloatParam(node.parameters, "test_ratio", 0.10f);
            config.split_seed = ParseIntParam(node.parameters, "seed", 42);
        } else if (node.type == gui::NodeType::DataLoader) {
            config.has_data_loader = true;
            config.batch_size = ParseIntParam(node.parameters, "batch_size", 32);
            config.epochs = ParseIntParam(node.parameters, "epochs", 8);
            config.shuffle = ParseBoolParam(node.parameters, "shuffle", true);
            config.drop_last = ParseBoolParam(node.parameters, "drop_last", false);
            config.num_workers = ParseIntParam(node.parameters, "num_workers", 4);
            config.prefetch_factor =
                ParseIntParam(node.parameters, "prefetch_factor", 2);
            config.log_interval = ParseIntParam(node.parameters, "log_interval", 10);
            config.validation_freq =
                ParseIntParam(node.parameters, "validation_freq", 1);
            config.dataloader_seed = ParseIntParam(node.parameters, "seed", 42);
            config.grad_accum_steps =
                ParseIntParam(node.parameters, "grad_accum_steps", 1);
            config.save_best_checkpoint =
                ParseBoolParam(node.parameters, "save_best_checkpoint", true);
            config.early_stopping_patience =
                ParseIntParam(node.parameters, "early_stopping_patience", 5);
        } else if (node.type == gui::NodeType::NERSequenceBuilder) {
            if (node.parameters.count("token_column") > 0) {
                config.sequence_batch.token_column = node.parameters.at("token_column");
            }
            if (node.parameters.count("pos_column") > 0) {
                config.sequence_batch.pos_column = node.parameters.at("pos_column");
            }
            if (node.parameters.count("tag_column") > 0) {
                config.sequence_batch.tag_column = node.parameters.at("tag_column");
            }
            if (node.parameters.count("sentence_id_column") > 0) {
                config.sequence_batch.sentence_id_column =
                    node.parameters.at("sentence_id_column");
            }
            config.sequence_batch.ignore_index =
                ParseIntParam(node.parameters, "ignore_index",
                              config.sequence_batch.ignore_index);
            config.sequence_batch.target_ignore_index =
                ParseIntParam(node.parameters, "target_ignore_index",
                              config.sequence_batch.target_ignore_index);
            config.sequence_batch.max_sequence_length =
                ParseIntParam(node.parameters, "max_sequence_length",
                              config.sequence_batch.max_sequence_length);
        } else if (node.type == gui::NodeType::TextPadding) {
            config.sequence_batch.max_sequence_length =
                ParseIntParam(node.parameters, "max_length",
                              config.sequence_batch.max_sequence_length);
        } else if (node.type == gui::NodeType::CrossEntropyLoss) {
            config.sequence_batch.ignore_index =
                ParseIntParam(node.parameters, "ignore_index",
                              config.sequence_batch.ignore_index);
            config.sequence_batch.target_ignore_index =
                ParseIntParam(node.parameters, "target_ignore_index",
                              config.sequence_batch.target_ignore_index);
        } else if (node.type == gui::NodeType::Adam) {
            config.optimizer_node_id = node.id;
            config.learning_rate = ParseFloatParam(
                node.parameters, "learning_rate",
                ParseFloatParam(node.parameters, "lr", config.learning_rate));
        } else {
            AddLayerIfSequenceNode(node, config);
        }
    }

    return config;
}

std::shared_ptr<arrow::Array> FinishStringArray(
    const std::vector<std::string>& values) {
    arrow::StringBuilder builder;
    for (const auto& value : values) {
        auto st = builder.Append(value);
        Check(st.ok(), st.ToString());
    }

    std::shared_ptr<arrow::Array> array;
    auto st = builder.Finish(&array);
    Check(st.ok(), st.ToString());
    return array;
}

std::shared_ptr<arrow::Table> MakeTextTable() {
    auto text = FinishStringArray({
        "Small happy text sample",
        "Another happy sample",
        "Sad text pipeline example",
        "Another sad example",
    });
    auto label = FinishStringArray({"positive", "positive", "negative", "negative"});

    auto schema = arrow::schema({
        arrow::field("text", arrow::utf8()),
        arrow::field("label", arrow::utf8()),
    });
    return arrow::Table::Make(schema, {text, label}, 4);
}

std::shared_ptr<arrow::Table> MakeSequenceTable() {
    auto tokens = FinishStringArray({
        "John lives in Berlin",
        "Mary works in Paris",
    });
    auto ner_tags = FinishStringArray({
        "B-PER O O B-LOC",
        "B-PER O O B-LOC",
    });

    auto schema = arrow::schema({
        arrow::field("tokens", arrow::utf8()),
        arrow::field("ner_tags", arrow::utf8()),
    });
    return arrow::Table::Make(schema, {tokens, ner_tags}, 2);
}

std::vector<std::string> SplitSimpleCsvRow(const std::string& line) {
    std::vector<std::string> values;
    std::string value;
    bool in_quotes = false;

    for (size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (ch == '"') {
            if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                value.push_back('"');
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
            continue;
        }
        if (ch == ',' && !in_quotes) {
            values.push_back(value);
            value.clear();
            continue;
        }
        value.push_back(ch);
    }

    if (!value.empty() && value.back() == '\r') {
        value.pop_back();
    }
    values.push_back(value);
    return values;
}

std::shared_ptr<arrow::Table> LoadNerSentencesCsvTable(
    const std::filesystem::path& csv_path) {
    std::ifstream in(csv_path);
    Check(in.is_open(), "NER sentence CSV should open: " + csv_path.string());

    std::string line;
    Check(static_cast<bool>(std::getline(in, line)),
          "NER sentence CSV should include header");
    const auto header = SplitSimpleCsvRow(line);

    auto find_index = [&](const std::string& name) {
        for (int i = 0; i < static_cast<int>(header.size()); ++i) {
            if (header[i] == name) {
                return i;
            }
        }
        return -1;
    };

    const int token_idx = find_index("tokens");
    const int pos_idx = find_index("pos_tags");
    const int tag_idx = find_index("ner_tags");
    const int sentence_idx = find_index("sentence_id");

    Check(token_idx >= 0, "NER sentence CSV must include tokens column");
    Check(pos_idx >= 0, "NER sentence CSV must include pos_tags column");
    Check(tag_idx >= 0, "NER sentence CSV must include ner_tags column");

    std::vector<std::string> sentence_values;
    std::vector<std::string> token_values;
    std::vector<std::string> pos_values;
    std::vector<std::string> tag_values;
    const auto max_index = std::max(
        {token_idx, pos_idx, tag_idx, sentence_idx >= 0 ? sentence_idx : 0});
    const bool has_sentence_id = sentence_idx >= 0;

    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const auto values = SplitSimpleCsvRow(line);
        Check(static_cast<int>(values.size()) > max_index,
              "NER sentence CSV row should include required fields");
        if (has_sentence_id) {
            sentence_values.push_back(values[sentence_idx]);
        } else {
            sentence_values.push_back(std::to_string(sentence_values.size()));
        }
        token_values.push_back(values[token_idx]);
        pos_values.push_back(values[pos_idx]);
        tag_values.push_back(values[tag_idx]);
    }

    auto schema = arrow::schema({
        arrow::field("sentence_id", arrow::utf8()),
        arrow::field("tokens", arrow::utf8()),
        arrow::field("pos_tags", arrow::utf8()),
        arrow::field("ner_tags", arrow::utf8()),
    });
    return arrow::Table::Make(schema,
                              {FinishStringArray(sentence_values),
                               FinishStringArray(token_values),
                               FinishStringArray(pos_values),
                               FinishStringArray(tag_values)},
                              static_cast<int64_t>(token_values.size()));
}

// One input and one output pin, as the canvas's nodes have (the pipeline
// run's graph and the Split's feeder are read through them).
gui::MLNode WithPins(gui::MLNode node) {
    node.inputs = {{0, gui::PinType::Tensor, "in", true}};
    node.outputs = {{0, gui::PinType::Tensor, "out", false}};
    return node;
}

// `csv`: the file the pipeline run loads (as a Data Input after Apply).
gui::MLNode MakeDataInputNode(
    const std::string& dataset_name = kDatasetName,
    const std::filesystem::path& csv = {}) {
    gui::MLNode node;
    node.id = 1;
    node.type = gui::NodeType::DataInput;
    node.category = gui::NodeCategory::DataPipeline;
    node.name = "Data Input";
    node.parameters = {
        {"dataset_name", dataset_name},
        {"data_loaded", "true"},
        {"file_category", "text"},
        {"label_column", "label"},
    };
    if (!csv.empty()) {
        node.parameters["source_type"] = "file";
        node.parameters["file_path"] = csv.string();
        node.parameters["type"] = "csv";
        node.parameters["has_header"] = "true";
    }
    return WithPins(node);
}

gui::MLNode MakeSplitNode() {
    gui::MLNode node;
    node.id = 6;
    node.type = gui::NodeType::DataSplit;
    node.category = gui::NodeCategory::DataPipeline;
    node.name = "Data Split";
    return WithPins(node);
}

std::filesystem::path WriteTextCsv(const std::filesystem::path& dir) {
    const auto path = dir / "gui_text_runtime.csv";
    std::ofstream out(path, std::ios::binary);
    out << "text,label\n"
           "Small happy text sample,positive\n"
           "Another happy sample,positive\n"
           "Sad text pipeline example,negative\n"
           "Another sad example,negative\n";
    return path;
}

gui::MLNode MakeUnusedDataInputNode() {
    gui::MLNode node;
    node.id = 99;
    node.type = gui::NodeType::DataInput;
    node.category = gui::NodeCategory::DataPipeline;
    node.name = "Unused Data Input";
    node.parameters = {
        {"dataset_name", kUnusedDatasetName},
        {"data_loaded", "true"},
        {"file_category", "text"},
        {"label_column", "wrong_label"},
    };
    return node;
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

gui::MLNode MakeSparseCountVectorizerNode() {
    gui::MLNode node;
    node.id = 5;
    node.type = gui::NodeType::CountVectorizer;
    node.category = gui::NodeCategory::TextProcessing;
    node.name = "Sparse Count Vectorizer";
    node.parameters = {
        {"text_col", "text"},
        {"label_col", "label"},
        {"max_features", "8"},
        {"norm", "none"},
        {"stop_words", "none"},
        {"output_format", "sparse"},
    };
    return WithPins(node);
}

gui::MLNode MakeOptimizerNode(
    int id,
    const std::string& name,
    const std::string& epochs,
    const std::string& batch_size) {

    gui::MLNode node;
    node.id = id;
    node.type = gui::NodeType::Adam;
    node.category = gui::NodeCategory::Training;
    node.name = name;
    node.parameters = {
        {"epochs", epochs},
        {"batch_size", batch_size},
    };
    return node;
}

cyxwiz::TrainingConfiguration MakeTrainingConfig(
    const std::filesystem::path& checkpoint_dir) {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = kDatasetName;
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
    config.epochs = 1;
    config.batch_size = 2;
    config.data_source_node_id = 1;
    config.optimizer_node_id = 4;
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

void TestTrainingRunComparisonRecord() {
    cyxwiz::TrainingConfiguration config;
    config.dataset_name = "sentiment_v1";
    config.epochs = 8;
    config.batch_size = 32;
    config.learning_rate = 0.0002f;
    config.train_ratio = 0.70f;
    config.val_ratio = 0.15f;
    config.test_ratio = 0.15f;
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Text;
    config.sequence_batch.enabled = true;
    config.save_best_checkpoint = true;
    config.early_stopping_patience = 3;
    config.checkpoint_dir = "runs/sentiment";
    config.dataloader_seed = 123;
    config.split_seed = 17;
    config.shuffle = false;
    config.dataset_roles.train.dataset_name = "sentiment_v1";
    config.dataset_roles.train.label_column = "label";
    config.dataset_roles.test.dataset_name = "sentiment_test_v1";
    config.dataset_roles.test.label_column = "label";
    config.dataset_roles.test.externally_supplied = true;
    config.dataset_roles.policy.method =
        cyxwiz::PartitionSplitMethod::Random;
    config.dataset_roles.policy.shuffle = false;
    config.dataset_roles.manifest.training_source_fingerprint = "train-content-v1";
    config.dataset_roles.manifest.validation_source_fingerprint = "train-content-v1";
    config.dataset_roles.manifest.test_source_fingerprint = "test-content-v1";
    config.dataset_roles.manifest.feature_schema_fingerprint = "features-v1";
    config.dataset_roles.manifest.dev_compatibility =
        cyxwiz::PartitionCompatibility::Compatible;
    config.dataset_roles.manifest.test_compatibility =
        cyxwiz::PartitionCompatibility::Compatible;
    config.dataset_roles.manifest.dev_leakage =
        cyxwiz::PartitionLeakageStatus::Passed;
    config.dataset_roles.manifest.test_leakage =
        cyxwiz::PartitionLeakageStatus::Unavailable;
    config.dataset_roles.manifest.test_status_reason =
        "no shared stable identifier and exact-row scan limit exceeded";
    cyxwiz::CompiledLayer gru;
    gru.type = gui::NodeType::GRU;
    gru.parameters["hidden_size"] = "96";
    gru.parameters["num_layers"] = "2";
    gru.parameters["bidirectional"] = "true";
    config.layers.push_back(gru);

    cyxwiz::TrainingMetrics metrics;
    metrics.train_loss = 0.25f;
    metrics.train_accuracy = 0.91f;
    metrics.train_sample_count = 700;
    metrics.val_sample_count = 150;
    metrics.test_sample_count = 150;
    metrics.validated_epochs = {1, 3, 4};
    metrics.val_loss_history = {0.9f, 0.7f, 0.8f};
    metrics.val_accuracy_history = {0.65f, 0.72f, 0.70f};
    metrics.has_validation_metrics = true;
    metrics.test_loss = 0.68f;
    metrics.test_accuracy = 0.71f;
    metrics.has_test_metrics = true;
    metrics.checkpoint_used = "runs/sentiment/best_checkpoint.cyxckpt";
    metrics.last_executed_epoch = 4;

    const auto record = cyxwiz::MakeTrainingRunComparisonRecord(
        "run-001", config, metrics, 12.5f,
        metrics.checkpoint_used,
        "complete");

    Check(record.run_id == "run-001", "run comparison should keep run id");
    Check(record.run_status == "complete",
          "run comparison should keep run status");
    Check(record.dataset_name == "sentiment_v1",
          "run comparison should keep dataset");
    Check(record.preprocessing_domain == "text",
          "run comparison should keep preprocessing domain");
    Check(record.sequence_batch_enabled,
          "run comparison should preserve sequence batch mode");
    Check(record.primary_layer_type == "GRU",
          "run comparison should keep primary layer type");
    Check(record.architecture_summary == "GRU",
          "run comparison should summarize architecture");
    Check(record.model_layer_count == 1,
          "run comparison should count model layers");
    Check(record.model_family == "GRU",
          "run comparison should detect GRU family");
    Check(record.bidirectional,
          "run comparison should preserve bidirectional flag");
    Check(record.hidden_size == 96,
          "run comparison should preserve hidden size");
    Check(record.num_layers == 2,
          "run comparison should preserve recurrent layer count");
    Check(record.train_ratio == 0.70f,
          "run comparison should preserve train split ratio");
    Check(record.val_ratio == 0.15f,
          "run comparison should preserve validation split ratio");
    Check(record.test_ratio == 0.15f,
          "run comparison should preserve test split ratio");
    Check(record.train_sample_count == 700,
          "run comparison should preserve train sample count");
    Check(record.val_sample_count == 150,
          "run comparison should preserve validation sample count");
    Check(record.test_sample_count == 150,
          "run comparison should preserve test sample count");
    Check(record.train_source_name == "sentiment_v1",
          "run comparison should record training source name");
    Check(record.dev_source_name == "sentiment_v1",
          "run comparison should record derived dev source name");
    Check(record.test_source_name == "sentiment_test_v1",
          "run comparison should record external test source name");
    Check(record.train_origin == "external",
          "run comparison should mark training source external");
    Check(record.dev_origin == "derived",
          "run comparison should mark absent dev role derived");
    Check(record.test_origin == "external",
          "run comparison should mark supplied test role external");
    Check(record.train_label_column == "label" &&
              record.dev_label_column == "label" &&
              record.test_label_column == "label",
          "run comparison should record role label columns");
    Check(record.partition_manifest_fingerprint.size() == 16,
          "run comparison should include stable partition fingerprint");
    Check(record.dev_schema_compatibility == "compatible" &&
              record.test_schema_compatibility == "compatible" &&
              record.dev_leakage_status == "passed" &&
              record.test_leakage_status == "unavailable" &&
              !record.test_partition_status_reason.empty(),
          "run comparison should preserve structured role validation status");
    const auto repeated_record = cyxwiz::MakeTrainingRunComparisonRecord(
        "run-001", config, metrics, 12.5f,
        metrics.checkpoint_used,
        "complete");
    Check(repeated_record.partition_manifest_fingerprint ==
              record.partition_manifest_fingerprint,
          "same partition manifest inputs should produce same fingerprint");
    auto changed_loader_seed_config = config;
    changed_loader_seed_config.dataloader_seed = 999;
    const auto changed_loader_seed_record =
        cyxwiz::MakeTrainingRunComparisonRecord(
            "run-001", changed_loader_seed_config, metrics, 12.5f,
            metrics.checkpoint_used, "complete");
    Check(changed_loader_seed_record.partition_manifest_fingerprint ==
              record.partition_manifest_fingerprint,
          "Data Loader seed must not change the partition manifest");
    auto changed_split_seed_config = config;
    changed_split_seed_config.split_seed = 18;
    const auto changed_split_seed_record =
        cyxwiz::MakeTrainingRunComparisonRecord(
            "run-001", changed_split_seed_config, metrics, 12.5f,
            metrics.checkpoint_used, "complete");
    Check(changed_split_seed_record.partition_manifest_fingerprint !=
              record.partition_manifest_fingerprint,
          "Data Split seed must change the partition manifest");
    auto changed_source_config = config;
    changed_source_config.dataset_roles.manifest.test_source_fingerprint =
        "test-content-v2";
    const auto changed_source_record =
        cyxwiz::MakeTrainingRunComparisonRecord(
            "run-001", changed_source_config, metrics, 12.5f,
            metrics.checkpoint_used, "complete");
    Check(changed_source_record.partition_manifest_fingerprint !=
              record.partition_manifest_fingerprint,
          "source content identity must change the partition manifest");
    auto changed_schema_config = config;
    changed_schema_config.dataset_roles.manifest.feature_schema_fingerprint =
        "features-v2";
    const auto changed_schema_record =
        cyxwiz::MakeTrainingRunComparisonRecord(
            "run-001", changed_schema_config, metrics, 12.5f,
            metrics.checkpoint_used, "complete");
    Check(changed_schema_record.partition_manifest_fingerprint !=
              record.partition_manifest_fingerprint,
          "feature schema identity must change the partition manifest");
    auto changed_method_config = config;
    changed_method_config.dataset_roles.policy.method =
        cyxwiz::PartitionSplitMethod::TimeOrdered;
    const auto changed_method_record =
        cyxwiz::MakeTrainingRunComparisonRecord(
            "run-001", changed_method_config, metrics, 12.5f,
            metrics.checkpoint_used, "complete");
    Check(changed_method_record.partition_manifest_fingerprint !=
              record.partition_manifest_fingerprint,
          "split method must change the partition manifest");
    auto changed_stratified_config = config;
    changed_stratified_config.stratified = true;
    changed_stratified_config.dataset_roles.policy.stratified = true;
    changed_stratified_config.dataset_roles.policy.method =
        cyxwiz::PartitionSplitMethod::Stratified;
    const auto changed_stratified_record =
        cyxwiz::MakeTrainingRunComparisonRecord(
            "run-001", changed_stratified_config, metrics, 12.5f,
            metrics.checkpoint_used, "complete");
    Check(changed_stratified_record.partition_manifest_fingerprint !=
              record.partition_manifest_fingerprint,
          "stratification must change the partition manifest");
    auto changed_metrics = metrics;
    changed_metrics.test_sample_count = 151;
    const auto changed_record = cyxwiz::MakeTrainingRunComparisonRecord(
        "run-001", config, changed_metrics, 12.5f,
        metrics.checkpoint_used,
        "complete");
    Check(changed_record.partition_manifest_fingerprint !=
              record.partition_manifest_fingerprint,
          "resolved row-count changes should alter partition fingerprint");
    Check(cyxwiz::CompareTrainingRunPartitions(record, repeated_record) ==
              cyxwiz::TrainingRunPartitionCompatibility::SameManifest,
          "identical partition manifests should be directly comparable");
    Check(cyxwiz::CompareTrainingRunPartitions(record, changed_record) ==
              cyxwiz::TrainingRunPartitionCompatibility::DifferentManifest,
          "different partition manifests should not be directly comparable");
    auto unknown_partition_record = record;
    unknown_partition_record.partition_manifest_fingerprint.clear();
    Check(cyxwiz::CompareTrainingRunPartitions(
              record, unknown_partition_record) ==
              cyxwiz::TrainingRunPartitionCompatibility::Unknown,
          "missing partition provenance should produce unknown compatibility");
    Check(std::string(cyxwiz::TrainingRunPartitionCompatibilityLabel(
              cyxwiz::TrainingRunPartitionCompatibility::DifferentManifest)) ==
              "different",
          "comparison UI should label different partition manifests explicitly");
    Check(record.best_val_loss == 0.7f,
          "run comparison should compute best validation loss");
    Check(record.best_val_accuracy == 0.72f,
          "run comparison should compute best validation accuracy");
    Check(record.best_val_loss_epoch == 3,
          "run comparison should report best validation loss epoch");
    Check(record.best_val_accuracy_epoch == 3,
          "run comparison should report best validation accuracy epoch");
    Check(record.has_validation_metrics,
          "run comparison should mark validation metrics present");
    Check(record.has_test_metrics,
          "run comparison should mark test metrics present");
    Check(record.checkpoint_used == "runs/sentiment/best_checkpoint.cyxckpt",
          "run comparison should keep checkpoint used");
    Check(record.final_test_accuracy == 0.71f,
          "run comparison should keep final test accuracy");

    Check(record.epochs_run == 4, "run comparison should keep the epochs that ran");
    auto ended = record;
    ended.finished_at = "11:06";
    ended.device_backend = "arrayfire_cuda";
    ended.device_name = "GeForce GTX 1050 Ti";
    ended.device_fallback = true;
    ended.try_note = "A try on one batch.";
    const std::string ended_csv = cyxwiz::TrainingRunComparisonTableSummary({ended});
    const std::string ended_tail = ",11:06,4,arrayfire_cuda,GeForce GTX 1050 Ti,true,,,A try on one batch.";
    Check(ended_csv.find("elapsed_seconds,finished_at,epochs_run,device_backend,device_name,device_fallback,"
                         "val_measure,test_measure,note\n") !=
                  std::string::npos &&
              ended_csv.size() > ended_tail.size() &&
              ended_csv.compare(ended_csv.size() - ended_tail.size(), ended_tail.size(), ended_tail) == 0,
          "run comparison CSV ends with the finish time, epochs run, device, no measure of its own and the note of a try");

    // A run judged by its measure, whose Validation and Test classes are not in
    // Train: no loss and no accuracy, the measure instead.
    auto held_out_config = config;
    held_out_config.pair_metrics = true;
    held_out_config.pair_every_pair = true;
    held_out_config.dataset_roles.policy.whole_classes = true;
    auto held_out_metrics = metrics;
    held_out_metrics.val_loss_history.clear();
    held_out_metrics.val_accuracy_history.clear();
    held_out_metrics.test_loss = std::nanf("");
    held_out_metrics.measure = cyxwiz::RunMeasureOf(held_out_config);
    held_out_metrics.best_val_measure = 0.098f;
    held_out_metrics.best_measure_epoch = 2;
    held_out_metrics.test_measure.value = 0.125;
    const auto held_out = cyxwiz::MakeTrainingRunComparisonRecord(
        "run-held-out", held_out_config, held_out_metrics, 12.5f, metrics.checkpoint_used, "complete");
    Check(!held_out.has_test_metrics && held_out.val_measure == "equal error rate 9.8 % at epoch 2" &&
              held_out.test_measure == "equal error rate 12.5 %",
          "a run judged by its measure keeps it for the table of runs: " + held_out.val_measure + "; " +
              held_out.test_measure);
    const std::string held_out_csv = cyxwiz::TrainingRunComparisonTableSummary({held_out});
    const std::string held_out_tail = ",equal error rate 9.8 % at epoch 2,equal error rate 12.5 %,";
    Check(held_out_csv.size() > held_out_tail.size() &&
              held_out_csv.compare(held_out_csv.size() - held_out_tail.size(), held_out_tail.size(), held_out_tail) == 0,
          "and the CSV ends with it, and with no note for a run on every row");
    Check(held_out.partition_manifest_fingerprint != record.partition_manifest_fingerprint,
          "parts of whole classes are other parts than parts of rows");
    const std::string csv = cyxwiz::TrainingRunComparisonTableSummary({record});
    Check(csv.find("run_id,run_status,dataset_name,preprocessing_domain,"
                   "sequence_batch_enabled") == 0,
          "run comparison CSV should include stable header");
    Check(csv.find("partition_manifest_fingerprint") != std::string::npos,
          "run comparison CSV should include partition manifest column");
    Check(csv.find("test_leakage_status") != std::string::npos &&
              csv.find("exact-row scan limit exceeded") != std::string::npos,
          "run comparison CSV should include structured role-check disclosure");
    Check(csv.find("run-001,complete,sentiment_v1,text,true,GRU") !=
              std::string::npos,
          "run comparison CSV should include record row");
    Check(csv.find("sentiment_v1,sentiment_v1,sentiment_test_v1") !=
              std::string::npos,
          "run comparison CSV should include role source names");
    Check(csv.find("external,derived,external,label,label,label") !=
              std::string::npos,
          "run comparison CSV should include role origins and labels");
    const auto output_path =
        std::filesystem::temp_directory_path() /
        "cyxwiz_training_run_comparison" /
        "runs.csv";
    std::string error;
    Check(cyxwiz::WriteTrainingRunComparisonCsv(output_path, {record}, &error),
          "run comparison CSV export should succeed: " + error);
    Check(std::filesystem::exists(output_path),
          "run comparison CSV export should create output file");

    auto weaker = record;
    weaker.run_id = "run-002";
    weaker.final_test_accuracy = 0.60f;
    auto sorted = cyxwiz::SortTrainingRunComparisonsByBestMetric({weaker, record});
    Check(sorted.size() == 2,
          "run comparison sort should keep all records");
    Check(sorted.front().run_id == "run-001",
          "run comparison sort should prefer higher test accuracy");

    auto tried = record;
    tried.run_id = "run-a-try";
    tried.final_test_accuracy = 0.99f;
    tried.try_note = "A try on one batch.";
    Check(cyxwiz::SortTrainingRunComparisonsByBestMetric({tried, weaker, record}).back().run_id == "run-a-try",
          "a try on part of the rows comes last, however high its score");
    const std::string tried_csv = cyxwiz::TrainingRunComparisonTableSummary({tried});
    Check(tried_csv.find(",A try on one batch.") != std::string::npos, "and the CSV says it is a try");

    auto tie_b = record;
    tie_b.run_id = "run-tie-b";
    auto tie_a = record;
    tie_a.run_id = "run-tie-a";
    auto tied_sorted =
        cyxwiz::SortTrainingRunComparisonsByBestMetric({tie_b, tie_a});
    Check(tied_sorted.front().run_id == "run-tie-a",
          "run comparison sort should use run id as deterministic final tie-breaker");

    // Runs with a measure of their own go by it, whatever their losses say, and
    // stand together. An equal error rate is better when it is lower, and the
    // runs that have it in place of an accuracy have no loss at all.
    const auto measured = [&](const char* id, const std::shared_ptr<const cyxwiz::RunMeasure>& measure, float validation,
                              std::optional<double> test, float loss) {
        auto m = metrics;
        m.val_accuracy_history.clear();
        m.val_accuracy = m.test_accuracy = -1.0f;
        m.val_loss_history.assign(m.val_loss_history.size(), loss);
        m.test_loss = loss;
        m.has_test_metrics = test.has_value();
        m.measure = measure;
        m.best_val_measure = validation;
        m.best_measure_epoch = 2;
        m.test_measure.value = test;
        return cyxwiz::MakeTrainingRunComparisonRecord(id, config, m, 1.0f);
    };
    const auto recall = std::make_shared<const cyxwiz::RunMeasure>(*cyxwiz::RunMeasureByKey(cyxwiz::kMeanRecallKey));
    const auto error_rate = held_out_metrics.measure;
    std::string order;
    for (const auto& run : cyxwiz::SortTrainingRunComparisonsByBestMetric(
             {measured("rate-high", error_rate, 0.10f, 0.20, std::nanf("")), measured("recall-low", recall, 0.90f, 0.85, 0.30f),
              measured("recall-untested", recall, 0.99f, std::nullopt, 0.10f), measured("recall-high", recall, 0.80f, 0.91, 0.40f),
              measured("recall-tie", recall, 0.85f, 0.91, 0.50f), record, measured("rate-low", error_rate, 0.30f, 0.15, std::nanf(""))}))
        order += run.run_id + " ";
    Check(order == "run-001 rate-low rate-high recall-tie recall-high recall-low recall-untested ",
          "run comparison sort should go by a run's own measure, its test before its validation: " + order);

    config.checkpoint_dir.clear();
    const auto default_checkpoint_record =
        cyxwiz::MakeTrainingRunComparisonRecord(
            "run-default-checkpoint", config, metrics, 1.0f);
    Check(default_checkpoint_record.checkpoint_used ==
              "default .cyxwiz/checkpoints run folder",
          "run comparison should make default checkpoint root explicit");

    config.save_best_checkpoint = false;
    const auto final_state_record =
        cyxwiz::MakeTrainingRunComparisonRecord(
            "run-final-state", config, metrics, 1.0f);
    Check(final_state_record.checkpoint_used == "final epoch model state",
          "run comparison should not imply checkpoint use when checkpointing is disabled");

    cyxwiz::TrainingMetrics zero_metrics;
    zero_metrics.has_validation_metrics = true;
    zero_metrics.has_test_metrics = true;
    const auto zero_record = cyxwiz::MakeTrainingRunComparisonRecord(
        "run-zero", config, zero_metrics, 1.0f);
    Check(zero_record.has_validation_metrics,
          "run comparison should not infer validation availability from nonzero values");
    Check(zero_record.has_test_metrics,
          "run comparison should not infer test availability from nonzero values");
}

void TestTrainingStatusProvenanceContract() {
    cyxwiz::TrainingPlotPanel panel;
    panel.SetTrainingState(true, 2, 5, 0.25f, 16.0f);

    cyxwiz::TrainingMetrics metrics;
    metrics.current_epoch = 2;
    metrics.last_executed_epoch = 2;
    metrics.total_epochs = 5;
    metrics.is_complete = true;
    metrics.terminal_status = "early_stopped";
    metrics.terminal_reason = "validation_loss_plateau_patience_1";
    metrics.checkpoint_used = "runs/fixture/best";
    metrics.restored_checkpoint_epoch = 1;
    metrics.restored_checkpoint_step = 2;
    metrics.active_model_provenance = "restored_best_checkpoint";
    metrics.has_validation_metrics = true;
    metrics.val_loss = 0.75f;
    metrics.val_accuracy = 0.50f;
    panel.SetTrainingComplete(1.5f, metrics);

    const auto snapshot = panel.GetStatusSnapshot();
    Check(!snapshot.is_training &&
              snapshot.terminal_status == "early_stopped" &&
              snapshot.terminal_reason ==
                  "validation_loss_plateau_patience_1",
          "dashboard snapshot should preserve terminal status and reason");
    Check(snapshot.current_epoch == 2 &&
              snapshot.last_executed_epoch == 2 &&
              snapshot.total_epochs == 5,
          "dashboard snapshot should preserve executed-run epoch truth");
    Check(snapshot.checkpoint_epoch == 1 &&
              snapshot.checkpoint_step == 2 &&
              snapshot.checkpoint_used == "runs/fixture/best",
          "dashboard snapshot should preserve restored checkpoint identity");
    Check(snapshot.active_model_provenance ==
              "restored_best_checkpoint",
          "dashboard snapshot should preserve active-model provenance");
    Check(snapshot.status_message == metrics.terminal_reason,
          "viewport-facing status should expose the terminal reason");

    panel.Clear();
    const auto cleared = panel.GetStatusSnapshot();
    Check(cleared.terminal_status.empty() &&
              cleared.terminal_reason.empty() &&
              cleared.last_executed_epoch == 0 &&
              cleared.checkpoint_epoch == 0 &&
              cleared.checkpoint_step == 0 &&
              cleared.checkpoint_used.empty() &&
              cleared.active_model_provenance.empty(),
          "clearing the dashboard should remove stale lifecycle provenance");

    panel.SetActiveCheckpointLoaded(
        "runs/fixture/manual", 7, 0.42f, 0.88f, true, "", std::nullopt);
    const auto loaded = panel.GetStatusSnapshot();
    Check(loaded.checkpoint_epoch == 7 &&
              loaded.checkpoint_used == "runs/fixture/manual" &&
              loaded.active_model_provenance ==
                  "loaded_checkpoint_for_testing",
          "dashboard should distinguish a manually loaded checkpoint");

    // The active-model line gives the figure the run was judged by: a run its
    // own measure judges names that measure at the checkpoint's epoch.
    const auto active_model_detail = [&panel] {
        cyxwiz::training_dashboard::HeaderFacts facts;
        panel.GetStatusSnapshot(&facts);
        return cyxwiz::training_dashboard::BuildHeader({}, facts).active_model_detail;
    };
    Check(active_model_detail() == "(validation loss 0.4200, accuracy 88.00%)",
          "a checkpoint of a run judged by its loss: " + active_model_detail());
    metrics.measure = std::make_shared<const cyxwiz::RunMeasure>(cyxwiz::CIndexMeasure());
    metrics.best_val_measure = 0.7214f;
    metrics.best_measure_epoch = metrics.restored_checkpoint_epoch;
    metrics.restored_checkpoint_val_loss = 4.3125f;
    panel.SetTrainingComplete(1.5f, metrics);
    Check(active_model_detail() == "(validation C-index 0.721, loss 4.3125)",
          "the best checkpoint of a run judged by its measure: " + active_model_detail());
    // A checkpoint loaded after that run has its own run's measure, or none.
    panel.SetActiveCheckpointLoaded(
        "runs/fixture/manual", 7, 0.42f, 0.88f, true, "", std::nullopt);
    Check(active_model_detail() == "(validation loss 0.4200, accuracy 88.00%)",
          "a loaded checkpoint does not take the earlier run's measure: " + active_model_detail());
    panel.Clear();
    panel.SetActiveCheckpointLoaded(
        "runs/fixture/manual", 7, 4.25f, 0.0f, true, cyxwiz::kCIndexKey, 0.7018f);
    Check(active_model_detail() == "(validation C-index 0.702, loss 4.2500)",
          "a loaded checkpoint of a run judged by its measure: " + active_model_detail());
}

} // namespace


// TOFIX157 A4: a text table on disk tokenizes a row group at a time, and the
// result is the table the in-memory tokenizer makes: the same vocabulary, the
// same tok_i and y, the classes numbered in file order (a class first seen in
// a later row group keeps its place). Training reads it from disk.
void CheckTokenizerStreamsOnDisk(const std::filesystem::path& work_dir) {
    constexpr const char* kName = "tokenizer_on_disk";
    const std::vector<std::string> words = {"happy", "sad", "text", "sample", "pipeline", "example", "calm",
                                            "angry", "small", "another"};
    std::vector<std::string> texts, labels;
    for (int i = 0; i < 40; ++i) {
        std::string text;
        for (int w = 0; w < 2 + i % 4; ++w) text += (w ? " " : "") + words[(i * 3 + w * 7) % words.size()];
        if (i % 9 == 0) text += " Rare" + std::to_string(i);  // seen once: min_word_freq 2 drops it
        texts.push_back(text);
        labels.push_back(i < 12 ? (i % 2 ? "positive" : "negative") : i % 3 == 0 ? "neutral" : i % 2 ? "positive" : "negative");
    }
    auto schema = arrow::schema({arrow::field("text", arrow::utf8()), arrow::field("label", arrow::utf8())});
    auto table = arrow::Table::Make(schema, {FinishStringArray(texts), FinishStringArray(labels)}, 40);

    auto tokenizer = MakeTokenizerNode();
    tokenizer.parameters["max_length"] = "5";
    tokenizer.parameters["min_word_freq"] = "2";
    tokenizer.parameters["max_vocab_size"] = "10";  // a cap that cuts ties: the order must match too

    // The reference: the tokenizer applied to the whole table in memory.
    auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(gui::NodeType::TextTokenizer);
    std::string error;
    Check(op && op->Configure(tokenizer.parameters, error), "the tokenizer configures: " + error);
    auto applied = op->Apply(table);
    Check(applied.ok(), "in-memory tokenizer runs: " + applied.status().ToString());
    const auto memory = applied.ValueOrDie();

    // 7 row groups of 6 rows; "neutral" first appears in the third.
    const auto path = work_dir / "tokenizer_on_disk.parquet";
    std::remove(path.string().c_str());
    {
        auto out = arrow::io::FileOutputStream::Open(path.string());
        Check(out.ok() && parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), *out, 6).ok() &&
                  (*out)->Close().ok(),
              "write the text table in row groups of 6");
    }
    auto input = MakeDataInputNode(kName);
    input.parameters["source_type"] = "file";
    input.parameters["file_path"] = path.string();
    input.parameters["type"] = "parquet";
    input.parameters["force_disk_backed"] = "true";
    nlohmann::json pipeline;
    Check(cyxwiz::PipelineJsonFromGraph({input, tokenizer}, {{1, 1, 0, 2, 0, gui::LinkType::TensorFlow}}, pipeline,
                                        error),
          "pipeline JSON: " + error);

    // Under a 1-byte data budget nothing is read whole: a Word tokenizer
    // streams over the table on disk and its result stays there. (The memory
    // guard, whose limit is the budget, is out of the way.)
    auto& registry = cyxwiz::DataRegistry::Instance();
    cyxwiz::SetDataBudgetBytes(1);
    cyxwiz::PipelineExecutor executor;
    executor.SetIngestionCacheRoot((work_dir / "ingestion").string());
    executor.SetProcessMemoryProbe([] { return cyxwiz::ProcessMemorySnapshot{}; });
    Check(executor.ExecutePipeline(pipeline.dump()),
          "a Word tokenizer streams over a table on disk: " + executor.GetLastError());
    cyxwiz::SetDataBudgetBytes(0);
    Check(registry.IsParquetBackedDataset("ds_datainput_1") && !registry.GetArrowDataset("ds_datainput_1_in_memory"),
          "the input stayed on disk (not read whole)");
    auto result = registry.GetParquetBackedDataset("ds_operator_TextTokenizer_2");
    Check(result != nullptr, "the tokenized table stays on disk");
    if (result) {
        auto read = result->ReadAll();
        Check(read && read->Equals(*memory, /*check_metadata=*/false),
              "streamed tok_i and y equal the in-memory table");
        const auto memory_y = memory->schema()->GetFieldByName("y");
        const auto disk_y = result->GetSchema()->GetFieldByName("y");
        Check(memory_y && disk_y &&
                  cyxwiz::ClassNamesOfField(*memory_y) == std::vector<std::string>({"negative", "positive", "neutral"}),
              "the classes are numbered in file order");
        Check(cyxwiz::ClassNamesOfField(*disk_y) == cyxwiz::ClassNamesOfField(*memory_y),
              "the streamed y keeps its class names (for Run Test)");
        cyxwiz::ParquetArrowBatcher batcher(result, "y", 8, false, 1.0f, true);
        batcher.SetRoleTransform(cyxwiz::test::ClassIndexTargets());
        auto batch = batcher.GetNextBatch();
        Check(batch.IsValid() && batch.data.Shape().size() == 2 && batch.data.Shape()[1] == 5,
              "training reads 5 token columns from disk");
        Check(batcher.GetNumSamples() == 40, "training sees all 40 rows");
    }
    result.reset();
    executor.ReleaseAll();
    registry.UnregisterTabularDataset("ds_datainput_1");
    std::remove(path.string().c_str());
    std::cout << "Tokenizer streams on disk passed\n";
}

// Where the pipeline run prepares a step: a table loaded from a file runs
// the tokenizer; a tokenizer that needs every row (ByteBPE without a saved
// vocabulary) on a table kept on disk stops with the reason.
void CheckPreparedStepScope(const std::filesystem::path& work_dir, const std::filesystem::path& csv) {
    auto& registry = cyxwiz::DataRegistry::Instance();
    const std::vector<gui::NodeLink> links = {{1, 1, 0, 2, 0, gui::LinkType::TensorFlow}};
    const auto arrow_scope = cyxwiz::PrepareStepResult({MakeDataInputNode("gui_text_runtime_scope", csv),
                                                        MakeTokenizerNode()},
                                                       links, 2, registry, {}, {});
    Check(arrow_scope.ok && arrow_scope.ran, "a loaded text table runs the tokenizer step: " + arrow_scope.error);
    const auto arrow_table = registry.GetArrowDataset(arrow_scope.dataset);
    Check(arrow_table && arrow_table->GetArrowTable()->GetColumnByName("tok_0"),
          "the tokenizer step's result has token columns");
    registry.UnregisterTabularDataset(arrow_scope.dataset);

    const auto parquet_path = work_dir / "prepared_scope.parquet";
    std::remove(parquet_path.string().c_str());
    cyxwiz::ArrowDataset parquet_fixture(MakeTextTable(), "gui_text_runtime_scope_parquet");
    Check(parquet_fixture.ExportParquet(parquet_path.string()), "scope Parquet fixture should export");
    auto input = MakeDataInputNode("gui_text_runtime_scope_parquet");
    input.parameters["source_type"] = "file";
    input.parameters["file_path"] = parquet_path.string();
    input.parameters["type"] = "parquet";
    input.parameters["force_disk_backed"] = "true";
    auto bpe_node = MakeTokenizerNode();
    bpe_node.parameters["tokenizer_type"] = "3";
    bpe_node.parameters["lowercase"] = "false";
    bpe_node.parameters["max_vocab_size"] = "300";
    nlohmann::json pipeline;
    std::string error;
    Check(cyxwiz::PipelineJsonFromGraph({input, bpe_node}, links, pipeline, error), "pipeline JSON: " + error);
    cyxwiz::SetDataBudgetBytes(1);
    cyxwiz::PipelineExecutor executor;
    executor.SetIngestionCacheRoot((work_dir / "ingestion").string());
    const bool ran = executor.ExecutePipeline(pipeline.dump());
    cyxwiz::SetDataBudgetBytes(0);
    Check(!ran && executor.GetLastError().find("over the data budget") != std::string::npos,
          "a ByteBPE tokenizer on a table on disk stops with the reason: " + executor.GetLastError());
    executor.ReleaseAll();
    registry.UnregisterTabularDataset("ds_datainput_1");
    std::remove(parquet_path.string().c_str());
}

int main(int argc, char** argv) {
    if (argc == 2 &&
        std::string(argv[1]) == "--training-status-contract-only") {
        TestTrainingStatusProvenanceContract();
        std::cout << "Training status provenance contract passed\n";
        return 0;
    }
    TestTrainingRunComparisonRecord();

    const auto repo_root = FindRepoRoot();
    const auto work_dir =
        std::filesystem::temp_directory_path() /
        "cyxwiz_text_gui_training_launch";
    std::filesystem::create_directories(work_dir);
    std::filesystem::current_path(work_dir);

    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.UnregisterTabularDataset(kDatasetName);
    registry.UnregisterTabularDataset(kUnusedDatasetName);
    const auto text_csv = WriteTextCsv(work_dir);
    Check(registry.RegisterArrowTable(MakeTextTable(), kDatasetName) != nullptr,
          "raw text Arrow dataset should register");
    Check(registry.RegisterArrowTable(MakeTextTable(), kUnusedDatasetName) != nullptr,
          "unused raw text Arrow dataset should register");

    std::vector<gui::MLNode> nodes = {
        MakeUnusedDataInputNode(),
        MakeOptimizerNode(3, "Stale Adam", "99", "99"),
        MakeDataInputNode(kDatasetName, text_csv),
        MakeTokenizerNode(),
        MakeOptimizerNode(4, "Selected Adam", "", ""),
        MakeSplitNode(),
    };
    std::vector<gui::NodeLink> links = {
        {1, 1, 0, 2, 0, gui::LinkType::TensorFlow},
    };
    // The tokenizer feeds the Data Split: the step training reads.
    // libstdc++'s vector growth: GCC -Warray-bounds false positive (TOFIX187).
    CYXWIZ_GCC_IGNORE_BEGIN("-Warray-bounds")
    std::vector<gui::NodeLink> training_links = links;
    training_links.push_back({2, 2, 0, 6, 0, gui::LinkType::TensorFlow});
    CYXWIZ_GCC_IGNORE_END

    CheckPreparedStepScope(work_dir, text_csv);
    CheckTokenizerStreamsOnDisk(work_dir);

    cyxwiz::DataRegistry::TextDatasetEntry text_entry;
    text_entry.source_path = "legacy_text.csv";
    text_entry.text_column = "text";
    text_entry.label_column = "label";
    text_entry.num_samples = 3;

    std::atomic<bool> dispatch_called{false};
    std::atomic<bool> callback_started{false};
    std::atomic<bool> callback_finished{false};

    auto config = MakeTrainingConfig(work_dir / "checkpoints");
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    config.target.value_kind = cyxwiz::TargetValueKind::Categorical;
    config.target.primary_column = "label";
    config.target.width = 1;
    // Memory estimates are checked against an empty prepared-data cache: a
    // cached prepared dataset (from an earlier run) skips the estimate.
    const auto empty_cache_root = work_dir / "empty_prepared_data_cache";
    std::filesystem::remove_all(empty_cache_root);
    auto safe_memory_preflight = gui::PreflightGraphMaterialization(
        nodes, training_links, config, registry, {}, empty_cache_root);
    Check(safe_memory_preflight.checked &&
              safe_memory_preflight.estimate_available,
          "GUI pre-start check should reuse tokenizer memory evidence");
    Check(!safe_memory_preflight.blocked &&
              !safe_memory_preflight.requires_confirmation,
          "small tokenizer pre-start check should proceed without a prompt");
    Check(safe_memory_preflight.evidence.node_id == 2 &&
              safe_memory_preflight.evidence.node_name == "Text Tokenizer",
          "GUI pre-start evidence should identify the tokenizer node");

    const uint64_t estimated_peak =
        safe_memory_preflight.evidence.estimated_memory_bytes;
    Check(estimated_peak > 0,
          "GUI pre-start evidence should include an estimated peak");
    cyxwiz::MaterializationMemoryContext warning_memory_context;
    warning_memory_context.snapshot_override =
        cyxwiz::MaterializationMemorySnapshot{
            estimated_peak * 2ULL, estimated_peak * 2ULL, true};
    auto warning_memory_preflight = gui::PreflightGraphMaterialization(
        nodes, training_links, config, registry, warning_memory_context, empty_cache_root);
    Check(!warning_memory_preflight.blocked &&
              warning_memory_preflight.requires_confirmation,
          "warning estimate should require main-thread confirmation");
    Check(warning_memory_preflight.status_detail.find(
              "Downstream shapes") != std::string::npos,
          "GUI warning should state the truthful downstream scope");

    cyxwiz::MaterializationMemoryContext blocked_memory_context;
    blocked_memory_context.policy.hard_limit_bytes = 1;
    blocked_memory_context.snapshot_override =
        cyxwiz::MaterializationMemorySnapshot{1024, 1024, true};
    auto blocked_memory_preflight = gui::PreflightGraphMaterialization(
        nodes, training_links, config, registry, blocked_memory_context, empty_cache_root);
    Check(blocked_memory_preflight.blocked &&
              !blocked_memory_preflight.requires_confirmation,
          "hard-limit estimate should block before the launch worker");

    std::atomic<bool> release_preparation_guard{false};
    auto guarded_preparation = std::make_shared<cyxwiz::LambdaTask>(
        "Prepare graph training",
        [&release_preparation_guard](cyxwiz::LambdaTask& task) {
            while (!release_preparation_guard.load() && !task.ShouldStop()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            task.MarkCompleted("guard fixture complete");
        });
    cyxwiz::AsyncTaskManager::Instance().Submit(guarded_preparation);
    Check(WaitFor(
              [] { return HasActiveTaskNamed("Prepare graph training"); },
              std::chrono::seconds(2)),
          "preparation guard fixture should become active");
    auto duplicate_launch = gui::StartGraphTrainingFromCompiledConfig(
        nodes,
        links,
        config,
        registry,
        std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
        [](bool) {},
        [](cyxwiz::TrainingConfiguration,
           int,
           int,
           std::weak_ptr<cyxwiz::TrainingPlotPanel>,
           std::function<void(bool)>) { return true; });
    Check(!duplicate_launch.started &&
              duplicate_launch.status_title ==
                  "Training preparation already active",
          "a second launch should be blocked while graph preparation is active");
    release_preparation_guard.store(true);
    Check(WaitFor(
              [] { return !HasActiveTaskNamed("Prepare graph training"); },
              std::chrono::seconds(2)),
          "preparation guard fixture should finish cleanly");

    // The canvas run prepares the step before the Split (TOFIX178 S0-d);
    // training reads its result, the data steps do not run again.
    const auto canvas_run = cyxwiz::PrepareStepResult(nodes, training_links, 2, registry, {}, {});
    Check(canvas_run.ok && canvas_run.ran, "the canvas run prepares the tokenizer step: " + canvas_run.error);
    const std::string prepared_dataset = canvas_run.dataset;
    const auto prepared_key = cyxwiz::ComputePreparedDataKey(nodes, training_links, 2, registry, "");

    auto dispatch = [&](cyxwiz::TrainingConfiguration dispatch_config,
                        int epochs,
                        int batch_size,
                        std::weak_ptr<cyxwiz::TrainingPlotPanel>,
                        std::function<void(bool)> callback) {
        dispatch_called.store(true);
        // The dispatch reads the dataset and its label from the configuration.
        const std::string dataset_name = dispatch_config.dataset_name;
        const std::string label_column = dispatch_config.dataset_roles.train.label_column;
        Check(dataset_name == prepared_dataset,
              "dispatch should receive the prepared dataset in the configuration");
        Check(label_column == "y", "dispatch should receive runtime y label");
        Check(dispatch_config.target.primary_column == "y",
              "materialization should reconcile the canonical target column to y");
        Check(dispatch_config.dataset_roles.train.label_column == "y",
              "materialization should reconcile the train role label to y");
        Check(epochs == 1, "epochs should come from compiled config");
        Check(batch_size == 2, "batch size should come from compiled config");
        Check(!dispatch_config.save_best_checkpoint,
              "save_best_checkpoint should come from compiled config");
        Check(dispatch_config.early_stopping_patience == 0,
              "early stopping patience should come from compiled config");
        Check(dispatch_config.checkpoint_dir ==
                  (work_dir / "checkpoints").string(),
              "checkpoint directory should come from compiled config");

        if (callback) {
            callback(true);
            callback_started.store(true);
        }

        auto dataset = registry.GetArrowDataset(dataset_name);
        Check(dataset != nullptr, "materialized Arrow dataset should exist");
        auto table = dataset->GetArrowTable();
        Check(table != nullptr, "materialized table should exist");
        Check(table->GetColumnByName("tok_0") != nullptr,
              "materialized table should expose token columns");
        Check(table->GetColumnByName("y") != nullptr,
              "materialized table should expose y label");

        cyxwiz::ArrowDatasetBatcher batcher(
            dataset,
            label_column,
            batch_size,
            /*shuffle=*/false,
            dispatch_config.train_ratio,
            /*is_training=*/true);
        batcher.SetRoleTransform(cyxwiz::test::OneHotTargets(2));

        auto batch = batcher.GetNextBatch();
        Check(batch.IsValid(), "GUI launch batch should be valid");
        Check(batch.data.Shape().size() == 2, "GUI launch features should be 2D");
        Check(batch.data.Shape()[1] == 4,
              "GUI launch feature width should equal tokenizer max_length");

        auto built = cyxwiz::BuildSequentialFromConfig(dispatch_config);
        Check(built.ok(), "GUI launch should build model/loss/optimizer");
        auto predictions = built.model->Forward(batch.data);
        auto loss = built.loss->Forward(predictions, batch.labels);
        Check(loss.NumElements() == 1, "GUI launch loss should be scalar");
        CheckFinite(loss.Data<float>()[0], "GUI launch loss should be finite");

        auto grad = built.loss->Backward(predictions, batch.labels);
        built.model->Backward(grad);
        built.model->UpdateParameters(built.optimizer.get());

        if (callback) {
            callback(false);
            callback_finished.store(true);
        }
        return true;
    };

    auto result = gui::StartGraphTrainingFromCompiledConfig(
        nodes,
        training_links,
        std::move(config),
        registry,
        std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
        [](bool) {},
        dispatch,
        safe_memory_preflight.evidence,
        {},
        prepared_dataset,
        prepared_key);

    Check(result.started, result.error_message);
    Check(WaitFor([&] { return callback_finished.load(); },
                  std::chrono::seconds(20)),
          "dispatch should run through the training finish callback");
    Check(dispatch_called.load(), "dispatch should be called");
    Check(callback_started.load(), "training start callback should fire");
    Check(WaitFor(
              [] { return !HasActiveTaskNamed("Prepare graph training"); },
              std::chrono::seconds(2)),
          "graph preparation task should reach a terminal state");
    const auto launch_trace =
        cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    const auto preflight_event = std::find_if(
        launch_trace.materialization_events.begin(),
        launch_trace.materialization_events.end(),
        [](const cyxwiz::TrainingTraceEvent& event) {
            return event.node_id == 2 && event.estimated_memory_bytes > 0;
        });
    Check(preflight_event != launch_trace.materialization_events.end(),
          "launch preflight evidence should survive a materialization cache hit");
    Check(result.effective_dataset_name == kDatasetName,
          "queued result should report source dataset");
    Check(result.label_column == "label",
          "queued result should report source label column");
    Check(result.materialization_cache_enabled,
          "queued result should expose enabled materialization cache");
    Check(result.materialization_cache_mode == cyxwiz::MaterializationCacheMode::Auto,
          "queued result should expose automatic materialization cache mode");
    Check(result.epochs == 1, "result epochs should match config");
    Check(result.batch_size == 2, "result batch size should match config");

    cyxwiz::TrainingPlotPanel cache_status_panel;
    cache_status_panel.RecordMaterializationProgress(
        "MaterializationCache",
        "Preprocessing skipped: reused cached materialization (3 rows x 5 "
        "columns, 1.0 KB on disk -> 2.0 KB in memory, loaded in 0.1 s).",
        0.64f,
        0, 0, 0, -1, "", "", "cache_hit");
    cache_status_panel.SetMaterializationComplete(
        prepared_dataset, 1, "cache_hit");
    const auto cache_status_snapshot =
        cache_status_panel.GetStatusSnapshot();
    Check(cache_status_snapshot.materialization_status == "cache_hit",
          "training dashboard should preserve cache-hit status");
    Check(cache_status_snapshot.materialization_message.find(
              "Preprocessing skipped") != std::string::npos,
          "training dashboard should clearly report skipped preprocessing");

    registry.UnregisterTabularDataset(prepared_dataset);
    std::vector<gui::MLNode> sparse_nodes = {
        MakeDataInputNode(kDatasetName, text_csv),
        MakeSparseCountVectorizerNode(),
        MakeSplitNode(),
    };
    std::vector<gui::NodeLink> sparse_links = {
        {3, 1, 0, 5, 0, gui::LinkType::TensorFlow},
        {4, 5, 0, 6, 0, gui::LinkType::TensorFlow},
    };
    const auto sparse_run = cyxwiz::PrepareStepResult(sparse_nodes, sparse_links, 5, registry, {}, {});
    Check(sparse_run.ok && registry.IsSparseFeatureDataset(sparse_run.dataset),
          "the canvas run makes the sparse features: " + sparse_run.error);
    const std::string sparse_dataset = sparse_run.dataset;
    auto sparse_config =
        MakeTrainingConfig(work_dir / "sparse_launch_checkpoints");
    sparse_config.target.required_by_objective = true;
    sparse_config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    sparse_config.target.value_kind = cyxwiz::TargetValueKind::Categorical;
    sparse_config.target.primary_column = "label";
    sparse_config.target.width = 1;
    auto sparse_preflight = gui::PreflightGraphMaterialization(
        sparse_nodes, sparse_links, sparse_config, registry, {},
        work_dir / "empty_prepared_data_cache");
    Check(sparse_preflight.checked && !sparse_preflight.blocked && sparse_preflight.estimate_available,
          "the sparse vectorizer publishes its pre-start estimate (from its sparse path): " +
              sparse_preflight.status_detail);

    std::atomic<bool> sparse_dispatch_finished{false};
    auto sparse_dispatch = [&](
        cyxwiz::TrainingConfiguration dispatch_config,
        int,
        int batch_size,
        std::weak_ptr<cyxwiz::TrainingPlotPanel>,
        std::function<void(bool)> callback) {
        // The dispatch reads the dataset and its label from the configuration.
        const std::string dataset_name = dispatch_config.dataset_name;
        const std::string label_column = dispatch_config.dataset_roles.train.label_column;
        Check(dataset_name == sparse_dataset,
              "sparse dispatch must use the prepared dataset identity");
        auto dataset = registry.GetSparseFeatureDataset(dataset_name);
        Check(dataset != nullptr &&
                  !registry.IsArrowDataset(dataset_name),
              "sparse dispatch must resolve typed CSR without a dense table");
        Check(label_column == dataset->GetLabelName() &&
                  dispatch_config.target.primary_column == label_column,
              "sparse dispatch must reconcile the runtime label truth");
        Check(dispatch_config.input_size ==
                  static_cast<size_t>(dataset->GetNumFeatures()) &&
                  dispatch_config.input_shape ==
                      std::vector<size_t>({dispatch_config.input_size}),
              "sparse dispatch must reconcile the model input width from CSR");

        cyxwiz::SparseFeatureDatasetBatcher batcher(
            dataset, static_cast<size_t>(batch_size), false,
            dispatch_config.train_ratio, true);
        batcher.SetRoleTransform(cyxwiz::test::OneHotTargets(dispatch_config.output_size));
        auto batch = batcher.GetNextBatch();
        Check(batch.IsValid() && batch.data.Shape()[1] ==
                  dispatch_config.input_size,
              "sparse launch must densify only the selected training batch");
        auto built = cyxwiz::BuildSequentialFromConfig(dispatch_config);
        Check(built.ok(), "sparse GUI launch should build model/loss/optimizer");
        auto predictions = built.model->Forward(batch.data);
        auto loss = built.loss->Forward(predictions, batch.labels);
        Check(loss.NumElements() == 1,
              "sparse GUI launch loss should be scalar");
        CheckFinite(loss.Data<float>()[0],
                    "sparse GUI launch loss should be finite");
        auto grad = built.loss->Backward(predictions, batch.labels);
        built.model->Backward(grad);
        built.model->UpdateParameters(built.optimizer.get());
        if (callback) {
            callback(true);
            callback(false);
        }
        sparse_dispatch_finished.store(true);
        return true;
    };
    auto sparse_result = gui::StartGraphTrainingFromCompiledConfig(
        sparse_nodes, sparse_links, std::move(sparse_config), registry,
        std::weak_ptr<cyxwiz::TrainingPlotPanel>{}, [](bool) {},
        sparse_dispatch, sparse_preflight.evidence, work_dir, sparse_dataset,
        cyxwiz::ComputePreparedDataKey(sparse_nodes, sparse_links, 5, registry, work_dir.string()));
    Check(sparse_result.started, sparse_result.error_message);
    Check(WaitFor([&] { return sparse_dispatch_finished.load(); },
                  std::chrono::seconds(20)),
          "sparse graph preparation must reach batch/model dispatch");
    Check(WaitFor(
              [] { return !HasActiveTaskNamed("Prepare graph training"); },
              std::chrono::seconds(2)),
          "sparse graph preparation task should reach a terminal state");
    registry.UnregisterTabularDataset(sparse_dataset);

    auto sequence_config =
        MakeTrainingConfig(work_dir / "sequence_launch_checkpoints");
    const std::string sequence_dataset_name = "gui_sequence_runtime";
    Check(registry.RegisterArrowTable(MakeSequenceTable(), sequence_dataset_name) !=
              nullptr,
          "sequence runtime dataset should register");
    sequence_config.dataset_name = sequence_dataset_name;
    sequence_config.sequence_batch.enabled = true;
    sequence_config.sequence_batch.token_column = "tokens";
    sequence_config.sequence_batch.tag_column = "ner_tags";
    sequence_config.sequence_batch.max_sequence_length = 5;

    auto sequence_dataset = std::make_shared<cyxwiz::ArrowDataset>(
        MakeSequenceTable(), sequence_dataset_name);
    auto sequence_build = cyxwiz::BuildSequenceBatcherFromArrowDataset(
        sequence_dataset, sequence_config, 2);
    Check(sequence_build.success(),
          "sequence Arrow batcher bridge should build: " +
              sequence_build.error_message);
    Check(sequence_build.sample_count == 2,
          "sequence Arrow batcher bridge should preserve sample count");
    Check(sequence_build.sequence_length == 5,
          "sequence Arrow batcher bridge should expose sequence length");
    Check(sequence_build.token_vocabulary_size > 0,
          "sequence Arrow batcher bridge should expose token vocabulary size");
    Check(sequence_build.tag_vocabulary_size ==
              sequence_build.id_to_label.size(),
          "sequence Arrow batcher bridge should expose tag vocabulary size");
    Check(!sequence_build.id_to_label.empty(),
          "sequence Arrow batcher bridge should expose tag label vocabulary");
    auto sequence_batch = sequence_build.batcher->GetNextBatch();
    Check(sequence_batch.IsValid() && sequence_batch.labels.NumElements() > 0,
          "sequence Arrow batcher bridge should produce supervised sequence batches");
    Check(sequence_batch.labels.Shape().size() == 2 && sequence_batch.labels.Shape()[1] == 5,
          "sequence Arrow batcher bridge should honor max sequence length");

    auto normalized_sequence_config = sequence_config;
    normalized_sequence_config.input_size = 0;
    normalized_sequence_config.input_shape.clear();
    normalized_sequence_config.output_size = 99;
    normalized_sequence_config.layers.clear();

    cyxwiz::CompiledLayer sequence_embedding;
    sequence_embedding.type = gui::NodeType::Embedding;
    sequence_embedding.parameters["num_embeddings"] = "1";
    sequence_embedding.parameters["embedding_dim"] = "6";
    normalized_sequence_config.layers.push_back(sequence_embedding);

    cyxwiz::CompiledLayer sequence_head;
    sequence_head.type = gui::NodeType::TimeDistributed;
    sequence_head.units = 1;
    sequence_head.parameters["units"] = "1";
    normalized_sequence_config.layers.push_back(sequence_head);

    cyxwiz::ApplySequenceBatcherBuildResultToTrainingConfig(
        sequence_build, normalized_sequence_config);
    Check(normalized_sequence_config.input_size == 5,
          "sequence config normalization should set input sequence length");
    Check(normalized_sequence_config.output_size ==
              sequence_build.tag_vocabulary_size,
          "sequence config normalization should set tag output size");
    Check(normalized_sequence_config.layers[0]
              .parameters["num_embeddings"] ==
              std::to_string(sequence_build.token_vocabulary_size),
          "sequence config normalization should set embedding vocabulary size");
    Check(normalized_sequence_config.layers[1].units ==
              static_cast<int>(sequence_build.tag_vocabulary_size),
          "sequence config normalization should set token head units");
    Check(normalized_sequence_config.layers[1]
              .parameters["units"] ==
              std::to_string(sequence_build.tag_vocabulary_size),
          "sequence config normalization should set token head units parameter");

    std::atomic<bool> sequence_dispatch_called{false};
    auto sequence_dispatch = [&](
        cyxwiz::TrainingConfiguration dispatch_config,
        int,
        int,
        std::weak_ptr<cyxwiz::TrainingPlotPanel>,
        std::function<void(bool)>) {
        sequence_dispatch_called.store(true);
        Check(dispatch_config.sequence_batch.enabled,
              "sequence launch should preserve sequence_batch.enabled");
        Check(dispatch_config.sequence_batch.token_column == "tokens",
              "sequence launch should preserve token column");
        Check(dispatch_config.sequence_batch.tag_column == "ner_tags",
              "sequence launch should preserve tag column");
        return true;
    };
    auto sequence_result = gui::StartGraphTrainingFromCompiledConfig(
        {MakeDataInputNode(sequence_dataset_name)},
        {},
        std::move(sequence_config),
        registry,
        std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
        [](bool) {},
        sequence_dispatch);

    Check(sequence_result.started,
          sequence_result.error_message);
    Check(WaitFor([&] { return sequence_dispatch_called.load(); },
                  std::chrono::seconds(20)),
          "sequence batch launch should call dispatch");
    Check(WaitFor(
              [] { return !HasActiveTaskNamed("Prepare graph training"); },
              std::chrono::seconds(2)),
          "sequence preparation should reach a terminal state");

    // Exercise the GUI preparation boundary with token-only causal-LM data.
    // The same source must still be rejected for supervised sequence tagging.
    const std::string causal_dataset_name = "gui_causal_token_only";
    const auto token_only = MakeSequenceTable()->RemoveColumn(1);
    Check(token_only.ok(), "token-only fixture must remove the NER column");
    Check(registry.RegisterArrowTable(*token_only, causal_dataset_name) != nullptr,
          "token-only causal dataset must register");
    for (bool causal : {true, false}) {
        auto causal_launch_config = MakeTrainingConfig(work_dir / "causal_launch_checkpoints");
        causal_launch_config.dataset_name = causal_dataset_name;
        causal_launch_config.sequence_batch.enabled = true;
        causal_launch_config.sequence_batch.token_column = "tokens";
        causal_launch_config.sequence_batch.tag_column = "ner_tags";
        causal_launch_config.sequence_batch.create_causal_lm_targets = causal;
        causal_launch_config.sequence_batch.max_sequence_length = 5;
        std::atomic<bool> dispatched{false};
        auto causal_dispatch = [&](cyxwiz::TrainingConfiguration received,
                            int, int,
                            std::weak_ptr<cyxwiz::TrainingPlotPanel>,
                            std::function<void(bool)>) {
            Check(received.sequence_batch.create_causal_lm_targets,
                  "token-only causal_dispatch must retain causal targets");
            dispatched.store(true);
            return true;
        };
        auto launch = gui::StartGraphTrainingFromCompiledConfig(
            {MakeDataInputNode(causal_dataset_name)}, {}, std::move(causal_launch_config),
            registry, std::weak_ptr<cyxwiz::TrainingPlotPanel>{}, [](bool) {}, causal_dispatch);
        Check(launch.started, launch.error_message);
        Check(WaitFor([] { return !HasActiveTaskNamed("Prepare graph training"); },
                      std::chrono::seconds(20)),
              "token-only preparation must reach a terminal state");
        Check(dispatched.load() == causal,
              "token-only data must causal_dispatch for causal LM and fail for tagging");
    }
    registry.UnregisterTabularDataset(causal_dataset_name);

    const auto ner_graph_path =
        repo_root / "examples/cyxgraph/NER/ner_bilstm_sequence_tagger.cyxgraph";
    const auto ner_csv_path =
        repo_root / "examples/cyxgraph/NER/generated/ner_sentences.csv";

    registry.UnregisterTabularDataset(kSavedNerDatasetName);
    auto [saved_ners_nodes, saved_ners_links] =
        LoadCyxGraphForTest(ner_graph_path);
    auto ner_dataset = LoadNerSentencesCsvTable(ner_csv_path);
    Check(registry.RegisterArrowTable(ner_dataset, kSavedNerDatasetName) != nullptr,
          "saved NER Arrow dataset should register");
    auto saved_ners_config =
        MakeSavedNerGraphConfig(saved_ners_nodes, kSavedNerDatasetName,
                                work_dir / "saved_ner_checkpoints");
    for (auto& node : saved_ners_nodes) {
        if (node.type == gui::NodeType::DataInput) {
            node.parameters["dataset_name"] = kSavedNerDatasetName;
            break;
        }
    }

    std::atomic<bool> saved_ners_dispatch_called{false};
    std::atomic<bool> saved_ners_start_callback{false};
    std::atomic<bool> saved_ners_finish_callback{false};
    auto saved_ners_dispatch = [&](cyxwiz::TrainingConfiguration dispatch_config,
                                  int epochs,
                                  int batch_size,
                                  std::weak_ptr<cyxwiz::TrainingPlotPanel>,
                                  std::function<void(bool)> callback) {
        saved_ners_dispatch_called.store(true);
        // The dispatch reads the dataset and its label from the configuration.
        const std::string materialized_dataset_name = dispatch_config.dataset_name;
        const std::string label_column = dispatch_config.dataset_roles.train.label_column;
        Check(materialized_dataset_name == kSavedNerDatasetName,
              "saved NER launch should use registered dataset name");
        Check(label_column.empty(),
              "saved NER launch should keep empty label column without "
              "operator relabeling");
        Check(dispatch_config.sequence_batch.enabled,
              "saved NER launch should keep sequence enabled");
        Check(dispatch_config.sequence_batch.token_column == "tokens",
              "saved NER launch should use tokens as sequence input");
        Check(dispatch_config.sequence_batch.pos_column == "pos_tags",
              "saved NER launch should use pos_tags as POS input");
        Check(dispatch_config.sequence_batch.tag_column == "ner_tags",
              "saved NER launch should use ner_tags as target tags");
        Check(epochs == 8, "saved NER launch should keep DataLoader epochs");
        Check(batch_size == 32, "saved NER launch should keep DataLoader batch size");
        Check(dispatch_config.sequence_batch.max_sequence_length == 96,
              "saved NER launch should keep configured sequence length");

        if (callback) {
            callback(true);
            saved_ners_start_callback.store(true);
        }

        auto dataset = registry.GetArrowDataset(materialized_dataset_name);
        Check(dataset != nullptr, "saved NER dispatch should resolve Arrow dataset");
        auto sequence_build = cyxwiz::BuildSequenceBatcherFromArrowDataset(
            dataset, dispatch_config, batch_size);
        Check(sequence_build.success(),
              "saved NER launch should build sequence batcher: " +
                  sequence_build.error_message);
        Check(sequence_build.sample_count == static_cast<size_t>(ner_dataset->num_rows()),
              "saved NER launch should preserve row count");
        Check(sequence_build.id_to_label.size() == sequence_build.tag_vocabulary_size,
              "saved NER launch should expose full tag vocabulary");
        Check(sequence_build.tag_vocabulary_size > 0,
              "saved NER launch should infer a non-empty tag vocabulary");
        sequence_build.batcher->SetPhase(cyxwiz::BatcherPhase::Train);
        const auto saved_ner_train_samples = sequence_build.batcher->GetNumSamples();
        const size_t total_ner_samples =
            static_cast<size_t>(ner_dataset->num_rows());
        // The shared split rule over the rows (TOFIX242 2.1e), as every path
        Check(dispatch_config.has_data_split, "the saved NER graph has a Data Split");
        size_t part_counts[3] = {0, 0, 0};
        for (const int8_t part : cyxwiz::AssignSplitPartitions(
                 total_ner_samples, {}, dispatch_config.train_ratio, dispatch_config.val_ratio,
                 dispatch_config.test_ratio, dispatch_config.shuffle,
                 static_cast<uint32_t>(std::max(0, dispatch_config.split_seed))))
            ++part_counts[part];
        const size_t expected_train_samples = part_counts[0];
        const size_t expected_val_samples = part_counts[1];
        const size_t expected_test_samples = part_counts[2];

        Check(saved_ner_train_samples == expected_train_samples,
              "saved NER split should allocate expected train samples");
        Check(sequence_build.batcher->GetNumBatches() == 1u,
              "saved NER launch should have one train batch with batch size 32");
        sequence_build.batcher->SetPhase(cyxwiz::BatcherPhase::Val);
        const auto saved_ner_val_samples = sequence_build.batcher->GetNumSamples();
        Check(saved_ner_val_samples == expected_val_samples,
              "saved NER split should allocate expected val samples");
        Check(sequence_build.batcher->GetNumBatches() ==
              (expected_val_samples + batch_size - 1) / batch_size ||
              expected_val_samples == 0,
              "saved NER split should report expected val batch count");
        sequence_build.batcher->SetPhase(cyxwiz::BatcherPhase::Test);
        const auto saved_ner_test_samples = sequence_build.batcher->GetNumSamples();
        Check(saved_ner_test_samples == expected_test_samples,
              "saved NER split should allocate expected test samples");
        Check(sequence_build.batcher->GetNumBatches() ==
                  (expected_test_samples + batch_size - 1) / batch_size ||
              expected_test_samples == 0,
              "saved NER split should report expected test batch count");
        Check(saved_ner_train_samples + saved_ner_val_samples +
                  saved_ner_test_samples ==
                  total_ner_samples,
              "saved NER split should partition all rows across phases");
        // A Train batch (the Test part may be empty under the shared rule)
        sequence_build.batcher->SetPhase(cyxwiz::BatcherPhase::Train);
        sequence_build.batcher->Reset();
        auto batch = sequence_build.batcher->GetNextBatch();
        Check(batch.IsValid() && batch.labels.NumElements() > 0,
              "saved NER launch should build supervised sequence batches");
        cyxwiz::ApplySequenceBatcherBuildResultToTrainingConfig(
            sequence_build, dispatch_config);
        Check(dispatch_config.output_size == sequence_build.tag_vocabulary_size,
              "saved NER launch should align classifier width with sequence tags");

        const auto batch_shape = batch.labels.Shape();
        Check(batch_shape.size() == 2,
              "saved NER decode should use batched token ids");
        std::vector<float> logits(batch_shape[0] * batch_shape[1] *
                                      sequence_build.tag_vocabulary_size,
                                  -1.0f);
        const auto* gold_ids = batch.labels.Data<int64_t>();
        for (size_t i = 0; i < batch.labels.NumElements(); ++i) {
            const int64_t gold = gold_ids[i];
            if (gold < 0 ||
                static_cast<size_t>(gold) >= sequence_build.tag_vocabulary_size) {
                continue;
            }
            logits[i * sequence_build.tag_vocabulary_size +
                   static_cast<size_t>(gold)] = 1.0f;
        }
        const auto predictions =
            cyxwiz::Tensor({batch_shape[0], batch_shape[1],
                            sequence_build.tag_vocabulary_size},
                           logits.data(), cyxwiz::DataType::Float32);
        Check(predictions.Shape().size() == 3,
              "saved NER decode should produce sequence logits");
        Check(predictions.Shape()[0] == batch.labels.Shape()[0] &&
                  predictions.Shape()[1] == batch.labels.Shape()[1],
              "saved NER decode should preserve batch and token dimensions");
        Check(predictions.Shape()[2] == sequence_build.tag_vocabulary_size,
              "saved NER decode should produce logits for every BIO tag");
        const auto predicted_ids = cyxwiz::ArgmaxSequenceTagLogits(predictions);
        Check(predicted_ids.Shape() == batch.labels.Shape(),
              "saved NER decode should return per-token predicted ids");
        const auto metrics =
            cyxwiz::ComputeSequenceTagMetricsFromLogits(
                predictions, batch.labels, sequence_build.id_to_label,
                dispatch_config.sequence_batch.ignore_index);
        Check(std::isfinite(metrics.token_accuracy),
              "saved NER decode metrics should be finite");
        Check(predicted_ids.NumElements() == batch.labels.NumElements(),
              "saved NER decode ids should match target count");
        Check(!sequence_build.id_to_label.empty(),
              "saved NER decode should have label vocabulary available");

        const auto* predicted_data = predicted_ids.Data<int64_t>();
        const auto* gold_data = batch.labels.Data<int64_t>();
        bool observed_gold = false;
        for (size_t i = 0; i < batch.labels.NumElements(); ++i) {
            const int64_t gold = gold_data[i];
            if (gold == dispatch_config.sequence_batch.ignore_index) {
                continue;
            }
            Check(predicted_data[i] >= 0 &&
                      static_cast<size_t>(predicted_data[i]) <
                          sequence_build.id_to_label.size(),
                  "saved NER decode should map all predicted ids to vocab");
            Check(gold >= 0 &&
                      static_cast<size_t>(gold) < sequence_build.id_to_label.size(),
                  "saved NER decode should map gold ids to vocab");
            Check(!sequence_build.id_to_label[static_cast<size_t>(gold)].empty(),
                  "saved NER decode should map gold ids to a defined label");
            Check(!sequence_build.id_to_label[static_cast<size_t>(predicted_data[i])].empty(),
                  "saved NER decode should map predictions to a defined label");
            observed_gold = true;
            break;
        }
        Check(observed_gold,
              "saved NER decode should contain at least one non-padding token");

        if (callback) {
            callback(false);
            saved_ners_finish_callback.store(true);
        }
        return true;
    };
    auto saved_ner_result = gui::StartGraphTrainingFromCompiledConfig(
        saved_ners_nodes,
        saved_ners_links,
        std::move(saved_ners_config),
        registry,
        std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
        [](bool) {},
        saved_ners_dispatch);

    Check(saved_ner_result.started, saved_ner_result.error_message);
    Check(WaitFor([&] { return saved_ners_finish_callback.load(); },
                  std::chrono::seconds(20)),
          "saved NER launch should run through the finish callback");
    Check(saved_ners_dispatch_called.load(),
          "saved NER launch should call dispatch");
    Check(saved_ners_start_callback.load(),
          "saved NER launch should start callback");
    Check(WaitFor(
              [] { return !HasActiveTaskNamed("Prepare graph training"); },
              std::chrono::seconds(2)),
          "saved NER preparation should reach a terminal state");
    Check(saved_ner_result.effective_dataset_name == kSavedNerDatasetName,
          "saved NER result should use registered dataset name");

    registry.UnregisterTabularDataset(kSavedNerDatasetName);

    registry.UnregisterTabularDataset(kDatasetName);
    registry.UnregisterTabularDataset(kUnusedDatasetName);

    cyxwiz::DataRegistry::TextDatasetEntry launch_text_entry = text_entry;
    launch_text_entry.num_samples = 3;
    registry.RegisterTextDataset(kScopeTextDatasetName, launch_text_entry);

    auto legacy_text_config = MakeTrainingConfig(work_dir / "legacy_text_checkpoints");
    legacy_text_config.dataset_name = kScopeTextDatasetName;
    std::atomic<bool> legacy_text_dispatch_called{false};
    auto legacy_text_dispatch = [&](cyxwiz::TrainingConfiguration dispatch_config,
                                    int epochs,
                                    int batch_size,
                                    std::weak_ptr<cyxwiz::TrainingPlotPanel>,
                                    std::function<void(bool)> callback) {
        legacy_text_dispatch_called.store(true);
        Check(dispatch_config.dataset_name == kScopeTextDatasetName,
              "legacy text dispatch should receive original dataset");
        Check(dispatch_config.dataset_roles.train.label_column == "label",
              "legacy text dispatch should keep configured label column");
        Check(epochs == 1, "legacy text epochs should match config");
        Check(batch_size == 2, "legacy text batch size should match config");
        if (callback) {
            callback(true);
        }
        return true;
    };

    std::vector<gui::MLNode> legacy_text_nodes = {
        MakeDataInputNode(kScopeTextDatasetName),
        MakeTokenizerNode(),
        MakeOptimizerNode(4, "Text Adam", "", ""),
    };
    auto legacy_text_result = gui::StartGraphTrainingFromCompiledConfig(
        legacy_text_nodes,
        links,
        std::move(legacy_text_config),
        registry,
        std::weak_ptr<cyxwiz::TrainingPlotPanel>{},
        [](bool) {},
        legacy_text_dispatch);

    Check(legacy_text_result.started, legacy_text_result.error_message);
    Check(WaitFor([&] { return legacy_text_dispatch_called.load(); },
                  std::chrono::seconds(20)),
          "legacy text dispatch should be called");
    Check(WaitFor(
              [] { return !HasActiveTaskNamed("Prepare graph training"); },
              std::chrono::seconds(2)),
          "legacy text preparation should reach a terminal state");
    Check(legacy_text_result.effective_dataset_name == kScopeTextDatasetName,
          "legacy text result should keep original dataset");
    Check(legacy_text_result.status_title == "Training launch queued",
          "legacy text queued result should expose queued launch status");
    registry.UnregisterTextDataset(kScopeTextDatasetName);

    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    std::cout << "Text GUI training launch helper passed\n";
    return 0;
}
