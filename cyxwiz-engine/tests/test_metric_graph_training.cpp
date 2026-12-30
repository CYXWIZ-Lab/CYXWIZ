// Metric learning through the Engine's own path (TOFIX140 A5), against
// PyTorch: Data Input -> Pair / Triplet Dataset Builder -> Dense -> ReLU ->
// Dense -> Triplet, Contrastive or Cosine Embedding Loss -> SGD. The builder
// stacks [anchors; positives; negatives] or [firsts; seconds]
// (MetricBatchSampler), the encoder runs once over the stack, the loss splits
// it, and every batch loss and the trained parameters match torch's from the
// same start and the same picks: fixtures/metric_graph_pytorch.json
// (generate_metric_graph_fixtures.py). The start is the Engine's own seeded
// initialisation, which the fixture records and the test checks first.
// Also: the samplers' picks, the stacked losses, the pair/triplet accuracy
// decisions, and the compiler's refusals.
#include "oracle/training_oracle_test.h"
#include "../src/core/arrow_dataset.h"
#include "algorithms/arrayfire_backend_utils.h"
#include "../src/core/classification_decision.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/execution_device_context.h"
#include "../src/core/execution_device_preferences.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/metric_learning_inference_outputs.h"
#include "../src/core/metric_learning_mining.h"
#include "../src/core/metric_learning_sampling.h"
#include "../src/core/stacked_metric_loss.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_export_metadata.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_pass.h"
#include "route_qualification_test_fixture.h"

#include <cyxwiz/device.h>

#include <limits>
#include <stdexcept>
#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
using Parameters = std::map<std::string, std::vector<double>>;

constexpr int kModelSeed = 52;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside =
        std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" / "metric_graph_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return CYXWIZ_METRIC_GRAPH_FIXTURE;
}

std::shared_ptr<cyxwiz::ArrowDataset> MakeDataset(const json& fixture) {
    const auto x = fixture.at("x").get<std::vector<std::vector<float>>>();
    const auto label = fixture.at("label").get<std::vector<float>>();
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    for (size_t feature = 0; feature <= x.front().size(); ++feature) {
        const bool is_label = feature == x.front().size();
        arrow::FloatBuilder builder;
        for (size_t row = 0; row < x.size(); ++row) {
            Check(builder.Append(is_label ? label[row] : x[row][feature]).ok(), "append");
        }
        std::shared_ptr<arrow::Array> array;
        Check(builder.Finish(&array).ok(), "finish");
        fields.push_back(arrow::field(is_label ? "label" : "x" + std::to_string(feature), arrow::float32()));
        columns.push_back(array);
    }
    auto table = arrow::Table::Make(arrow::schema(fields), columns, static_cast<int64_t>(x.size()));
    return std::make_shared<cyxwiz::ArrowDataset>(std::move(table), "metric_rows");
}

gui::NodePin Pin(int id, gui::PinType type, const std::string& name, bool is_input) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    return pin;
}

gui::NodeLink Link(int id, int from_node, int from_pin, int to_node, int to_pin) {
    gui::NodeLink link;
    link.id = id;
    link.from_node = from_node;
    link.from_pin = from_pin;
    link.to_node = to_node;
    link.to_pin = to_pin;
    return link;
}

// A node from the node factory: its pins and defaults are the contract. Node
// `id` has input pins id*100+1.. and output pins id*100+11..
gui::MLNode FactoryNode(gui::NodeType type, int id, const std::string& name) {
    int next_node_id = id, next_pin_id = 0;
    auto node = gui::CreateGraphNode(type, name, next_node_id, next_pin_id);
    node.id = id;
    for (size_t i = 0; i < node.inputs.size(); ++i) node.inputs[i].id = id * 100 + 1 + static_cast<int>(i);
    for (size_t i = 0; i < node.outputs.size(); ++i) node.outputs[i].id = id * 100 + 11 + static_cast<int>(i);
    return node;
}

gui::MLNode Layer(int id, gui::NodeType type, const std::string& name, std::map<std::string, std::string> params) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
    node.inputs = {Pin(id * 100 + 1, gui::PinType::Tensor, "Input", true)};
    node.outputs = {Pin(id * 100 + 11, gui::PinType::Tensor, "Output", false)};
    node.parameters = std::move(params);
    return node;
}

struct Graph {
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
};

// Data -> [builder] -> Dense 4 -> ReLU -> Dense 2 -> loss -> SGD; the labels go
// to the loss. builder is PairDatasetBuilder, TripletDatasetBuilder or none.
// metrics: also Pair Metrics (threshold 0.5) and Retrieval Metrics (k 2) on
// `metrics_from` (default: the Embedding layer, which feeds the loss).
// outputs_path: also Embedding Output (writing there, all rows) and Pair Score
// Output (cosine_similarity, threshold 0.8) on the Embedding layer.
Graph BuildGraph(std::optional<gui::NodeType> builder, gui::NodeType loss_type, const std::string& margin,
                 double learning_rate, const std::string& mining = "random", bool metrics = false,
                 int metrics_from = 5, const std::string& k = "2", const std::string& outputs_path = "",
                 const std::string& partition = "all") {
    Graph g;
    gui::MLNode data;
    data.id = 1;
    data.type = gui::NodeType::DataInput;
    data.name = "Data";
    data.outputs = {Pin(111, gui::PinType::Tensor, "Data", false), Pin(112, gui::PinType::Labels, "Labels", false)};
    data.parameters = {{"dataset_name", "metric_rows"}, {"shape", "[3]"}};
    g.nodes.push_back(data);
    int from_node = 1, from_pin = 111;
    if (builder) {
        auto stacker = FactoryNode(*builder, 2, "Builder");
        Check(stacker.inputs.size() == 1 && stacker.inputs[0].type == gui::PinType::Tensor &&
                  stacker.outputs.size() == 1 && stacker.outputs[0].type == gui::PinType::Tensor &&
                  stacker.parameters.size() == 1 && stacker.parameters.at("mining") == "random",
              "Pair / Triplet Dataset Builder: one Tensor input, one Tensor output, mining random by default");
        stacker.parameters["mining"] = mining;
        g.nodes.push_back(stacker);
        g.links.push_back(Link(1, 1, 111, 2, 201));
        from_node = 2;
        from_pin = 211;
    }
    g.nodes.push_back(Layer(3, gui::NodeType::Dense, "Dense 4", {{"units", "4"}}));
    g.nodes.push_back(Layer(4, gui::NodeType::ReLU, "ReLU", {}));
    g.nodes.push_back(Layer(5, gui::NodeType::Dense, "Embedding", {{"units", "2"}}));
    g.links.push_back(Link(2, from_node, from_pin, 3, 301));
    g.links.push_back(Link(3, 3, 311, 4, 401));
    g.links.push_back(Link(4, 4, 411, 5, 501));

    auto loss = FactoryNode(loss_type, 9, "Loss");
    Check(loss.inputs.size() == 2 && loss.inputs[0].type == gui::PinType::Tensor &&
              loss.inputs[1].type == gui::PinType::Labels && loss.outputs.size() == 1 &&
              loss.outputs[0].type == gui::PinType::Loss,
          "loss node: Tensor + Labels in, Loss out");
    if (!margin.empty()) {
        Check(loss.parameters.count("margin") == 1, "the metric loss has a margin");
        loss.parameters["margin"] = margin;
    }
    g.nodes.push_back(loss);
    g.links.push_back(Link(5, 5, 511, 9, 901));
    g.links.push_back(Link(6, 1, 112, 9, 902));

    gui::MLNode sgd;
    sgd.id = 10;
    sgd.type = gui::NodeType::SGD;
    sgd.name = "SGD";
    sgd.inputs = {Pin(1001, gui::PinType::Loss, "Loss", true)};
    sgd.outputs = {Pin(1011, gui::PinType::Optimizer, "State", false)};
    sgd.outputs[0].is_required = false;  // as the SGD node's metadata says
    sgd.parameters = {{"learning_rate", std::to_string(learning_rate)}, {"momentum", "0"}};
    g.nodes.push_back(sgd);
    g.links.push_back(Link(7, 9, 911, 10, 1001));
    if (metrics) {
        auto pair = FactoryNode(gui::NodeType::PairMetrics, 11, "Pair Metrics");
        auto retrieval = FactoryNode(gui::NodeType::RetrievalMetrics, 12, "Retrieval Metrics");
        Check(pair.inputs.size() == 2 && pair.outputs.empty() && pair.parameters.at("threshold") == "0.5" &&
                  pair.parameters.at("pairs") == "all" && pair.parameters.at("compare_by") == "cosine" &&
                  retrieval.inputs.size() == 2 && retrieval.outputs.empty() && retrieval.parameters.at("k") == "10",
              "Pair / Retrieval Metrics: Embeddings + Class IDs in, nothing out, every pair by cosine / k 10");
        // A graph saved before Pair Metrics had these two settings: pairs
        // within each batch, by their distance.
        pair.parameters.erase("pairs");
        pair.parameters.erase("compare_by");
        retrieval.parameters["k"] = k;
        g.nodes.push_back(pair);
        g.nodes.push_back(retrieval);
        g.links.push_back(Link(8, metrics_from, metrics_from * 100 + 11, 11, 1101));
        g.links.push_back(Link(9, 1, 112, 11, 1102));
        g.links.push_back(Link(10, metrics_from, metrics_from * 100 + 11, 12, 1201));
        g.links.push_back(Link(11, 1, 112, 12, 1202));
    }
    if (!outputs_path.empty()) {
        auto embeddings = FactoryNode(gui::NodeType::EmbeddingOutput, 13, "Embedding Output");
        auto scores = FactoryNode(gui::NodeType::PairScoreOutput, 14, "Pair Score Output");
        Check(embeddings.inputs.size() == 2 && embeddings.outputs.empty() &&
                  embeddings.parameters.at("partition") == "all" && scores.inputs.size() == 1 &&
                  scores.outputs.empty() && scores.parameters.at("score_mode") == "distance",
              "Embedding / Pair Score Output: inputs from the encoder, nothing out");
        embeddings.parameters["file_path"] = outputs_path;
        embeddings.parameters["partition"] = partition;
        scores.parameters["score_mode"] = "cosine_similarity";
        scores.parameters["threshold"] = "0.8";
        g.nodes.push_back(embeddings);
        g.nodes.push_back(scores);
        g.links.push_back(Link(12, 5, 511, 13, 1301));
        g.links.push_back(Link(13, 1, 112, 13, 1302));
        g.links.push_back(Link(14, 5, 511, 14, 1401));
    }
    return g;
}

void PrintIssues(const cyxwiz::TrainingConfiguration& config) {
    for (const auto& issue : config.issues) {
        std::cerr << "  issue(" << (issue.level == cyxwiz::IssueLevel::Error ? "error" : "note") << "): "
                  << issue.node_name << ": " << issue.message << "\n";
    }
}

cyxwiz::TrainingConfiguration Compile(const Graph& graph) {
    cyxwiz::GraphCompiler compiler;
    return compiler.Compile(graph.nodes, graph.links, true);
}

cyxwiz::TrainingConfiguration CompileValid(const Graph& graph, const json& fixture, const std::string& what) {
    auto config = Compile(graph);
    if (!config.is_valid) PrintIssues(config);
    Check(config.is_valid, what + " compiles");
    // Every row trains, in order, in batches of batch_size.
    config.dataset_name = "metric_rows";
    config.batch_size = fixture.at("batch_size").get<int>();
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.shuffle = false;
    config.num_workers = 0;
    config.model_seed = kModelSeed;
    config.dataloader_seed = fixture.at("dataloader_seed").get<int>();
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 0;
    config.checkpoint_dir =
        (std::filesystem::temp_directory_path() / "cyxwiz_metric_graph_checkpoints").string();
    return config;
}

void CheckRefused(const Graph& graph, const std::string& text, const std::string& what) {
    const auto config = Compile(graph);
    bool reported = false;
    for (const auto& issue : config.issues) {
        if (issue.level == cyxwiz::IssueLevel::Error && issue.message.find(text) != std::string::npos) {
            reported = true;
        }
    }
    if (!reported) PrintIssues(config);
    Check(!config.is_valid && reported, what + ": refused with '" + text + "'");
}

struct Trained {
    Parameters parameters;
    std::vector<double> batch_losses;
    cyxwiz::TrainingMetrics metrics;
};

Trained Train(const cyxwiz::TrainingConfiguration& config, const std::shared_ptr<cyxwiz::ArrowDataset>& dataset,
              int epochs, const std::string& what) {
    cyxwiz::test::PinTrainingDevice();
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    Trained trained;
    bool completed = false;
    const auto on_batch = [&](int, int, int, float loss, float) { trained.batch_losses.push_back(loss); };
    executor.Train(epochs, config.batch_size, on_batch, nullptr, [&](const cyxwiz::TrainingMetrics& metrics) {
        trained.metrics = metrics;
        completed = true;
    });
    if (!completed) trained.metrics = executor.GetMetrics();
    Check(trained.metrics.terminal_status == "completed",
          what + " completes (" + trained.metrics.terminal_status + ": " + trained.metrics.terminal_reason + ")");
    Check(executor.GetModel() != nullptr, what + ": the trained model");
    for (const auto& [name, tensor] : executor.GetModel()->GetParameters()) {
        const float* values = tensor.ReadData<float>();
        trained.parameters[name].assign(values, values + tensor.NumElements());
    }
    return trained;
}

std::string Describe(const Parameters& parameters) {
    std::string text;
    for (const auto& [name, values] : parameters) {
        text += "    \"" + name + "\": [";
        for (size_t i = 0; i < values.size(); ++i) {
            char buffer[64];
            std::snprintf(buffer, sizeof(buffer), "%s%.9g", i ? ", " : "", values[i]);
            text += buffer;
        }
        text += "],\n";
    }
    return text;
}

void CheckParameters(const Parameters& actual, const json& expected, double tolerance, const std::string& what) {
    bool same = actual.size() == expected.size();
    for (const auto& [name, values] : actual) {
        if (!same || !expected.contains(name)) {
            same = false;
            break;
        }
        const auto reference = expected.at(name).get<std::vector<double>>();
        if (reference.size() != values.size()) {
            same = false;
            break;
        }
        for (size_t i = 0; i < values.size(); ++i) {
            if (std::abs(values[i] - reference[i]) > tolerance) same = false;
        }
    }
    if (!same) {
        std::cerr << what << ": Engine parameters\n" << Describe(actual) << "expected\n" << expected.dump(2) << "\n";
    }
    Check(same, what);
}

void CheckSampler(const json& fixture) {
    const auto label = fixture.at("label").get<std::vector<int64_t>>();
    const size_t batch = fixture.at("batch_size").get<size_t>();
    const std::vector<int64_t> first(label.begin(), label.begin() + static_cast<std::ptrdiff_t>(batch));
    const auto key = cyxwiz::TrainingEpochSeed(fixture.at("dataloader_seed").get<uint64_t>(), 1);
    const auto triplets = cyxwiz::SelectBatchTriplets(first, key, 0);
    const auto expected = fixture.at("first_batch_triplets").get<std::vector<std::array<int, 3>>>();
    Check(triplets == expected, "the sampler's first-batch picks are the fixture's");
    for (const auto& t : triplets) {
        Check(first[t[0]] == first[t[1]] && t[0] != t[1] && first[t[0]] != first[t[2]],
              "a triplet's positive shares the anchor's class and its negative does not");
    }
    // A class with one row in the batch gives no triplet; one class gives none.
    Check(cyxwiz::SelectBatchTriplets({0, 1, 1}, key, 0).size() == 2, "a lone class row is not an anchor");
    Check(cyxwiz::SelectBatchTriplets({3, 3, 3}, key, 0).empty(), "one class: no negatives, no triplets");
    Check(cyxwiz::SelectBatchTriplets(first, key, 0) == cyxwiz::SelectBatchTriplets(first, key, 0),
          "the picks replay");

    const auto pairs = cyxwiz::SelectBatchPairs(first, key, 0);
    const auto expected_pairs = fixture.at("first_batch_pairs").get<std::vector<std::array<int, 3>>>();
    Check(pairs == expected_pairs, "the pair sampler's first-batch picks are the fixture's");
    size_t similar = 0;
    for (const auto& p : pairs) {
        Check(p[0] != p[1] && (first[p[0]] == first[p[1]]) == (p[2] == 1),
              "a pair's label says whether its rows share a class");
        similar += static_cast<size_t>(p[2]);
    }
    Check(similar * 2 == pairs.size(), "rows take same-class and other-class partners in turn");
    // A row with no partner of its kind takes the other kind; a lone row none.
    const auto one_class = cyxwiz::SelectBatchPairs({3, 3, 3}, key, 0);
    Check(one_class.size() == 3 && one_class[0][2] == 1 && one_class[1][2] == 1, "one class: all similar");
    Check(cyxwiz::SelectBatchPairs({7}, key, 0).empty(), "one row: no pair");
}

// One batch of rows 10..15 (feature = the row, classes 0, 0, 1, 1, 2, 2).
class OneBatchSource final : public cyxwiz::IBatcher {
public:
    cyxwiz::Batch GetNextBatch() override {
        if (served_) return {};
        served_ = true;
        const float features[] = {10, 11, 12, 13, 14, 15};
        const float classes[] = {0, 0, 1, 1, 2, 2};
        cyxwiz::Batch batch;
        batch.data = cyxwiz::Tensor({6, 1}, features, cyxwiz::DataType::Float32);
        batch.labels = cyxwiz::Tensor({6}, classes, cyxwiz::DataType::Float32);
        batch.size = 6;
        batch.row_ids = {10, 11, 12, 13, 14, 15};
        batch.last = true;
        return batch;
    }
    void Reset() override { served_ = false; }
    bool IsEpochComplete() const override { return served_; }
    size_t GetNumBatches() const override { return 1; }
    size_t GetNumSamples() const override { return 6; }
    void SetRoleTransform(const cyxwiz::RoleTransform&) override {}
    void SetFlatten(bool) override {}

private:
    bool served_ = false;
};

// A stacked pair / triplet batch names the row of each stacked row (TOFIX242
// 2.1f): anchors, then positives, then negatives (or firsts, then seconds).
void CheckStackedRowIds() {
    for (const auto sampling : {cyxwiz::MetricSampling::Triplets, cyxwiz::MetricSampling::Pairs}) {
        OneBatchSource source;
        cyxwiz::MetricBatchSampler sampler(source, sampling, cyxwiz::MetricMining::Random, 7);
        sampler.Reset();
        const auto batch = sampler.GetNextBatch();
        const size_t rows = batch.data.Shape()[0];
        Check(batch.IsValid() && rows > batch.size && batch.row_ids.size() == rows,
              "a stacked batch names one row per stacked row");
        const float* features = batch.data.ReadData<float>();
        for (size_t r = 0; r < rows && r < batch.row_ids.size(); ++r)
            Check(batch.row_ids[r] == static_cast<int64_t>(features[r]), "a stacked row is its named row");
    }
}

void CheckStackedLoss() {
    // T = 1, D = 2: a = (0, 0), p = (3, 4) -> d_ap = 5; n = (0, 1) -> d_an = 1.
    const float values[] = {0, 0, 3, 4, 0, 1};
    const cyxwiz::Tensor embeddings({3, 2}, values, cyxwiz::DataType::Float32);
    const cyxwiz::Tensor ids = cyxwiz::Tensor::Zeros({1}, cyxwiz::DataType::Float32);
    cyxwiz::StackedTripletLoss loss(1.0f);
    const float value = loss.Forward(embeddings, ids).ReadData<float>()[0];
    Check(std::abs(value - 5.0f) < 1e-4f, "max(0, 5 - 1 + 1) = 5, got " + std::to_string(value));
    const cyxwiz::Tensor gradient = loss.Backward(embeddings, ids);
    Check(gradient.Shape() == std::vector<size_t>{3, 2}, "the gradient is stacked like the embeddings");
    bool refused = false;
    try {
        (void)loss.Forward(cyxwiz::Tensor::Zeros({4, 2}, cyxwiz::DataType::Float32), ids);
    } catch (const std::exception& e) {
        refused = std::string(e.what()).find("[3T, D]") != std::string::npos;
    }
    Check(refused, "4 rows is not a stack of triplets");

    // P = 2, D = 2: (0,0)-(3,4) similar (d = 5), (0,0)-(0,1) dissimilar (d = 1).
    const float pair_values[] = {0, 0, 0, 0, 3, 4, 0, 1};
    const cyxwiz::Tensor pair_embeddings({4, 2}, pair_values, cyxwiz::DataType::Float32);
    const float flags[] = {1, 0};
    const cyxwiz::Tensor similar({2}, flags, cyxwiz::DataType::Float32);
    cyxwiz::StackedPairLoss contrastive(cyxwiz::StackedPairLoss::Kind::Contrastive, 2.0f);
    const float contrastive_value = contrastive.Forward(pair_embeddings, similar).ReadData<float>()[0];
    // (5^2 + max(0, 2 - 1)^2) / 2 = 13
    Check(std::abs(contrastive_value - 13.0f) < 1e-4f, "contrastive (25 + 1) / 2 = 13, got " +
                                                         std::to_string(contrastive_value));
    const cyxwiz::Tensor pair_gradient = contrastive.Backward(pair_embeddings, similar);
    Check(pair_gradient.Shape() == std::vector<size_t>{4, 2}, "the pair gradient is stacked like the embeddings");
    const float* g = pair_gradient.ReadData<float>();
    Check(std::abs(g[0] + g[4]) < 1e-6f && std::abs(g[1] + g[5]) < 1e-6f,
          "a contrastive pair's two gradients are opposite");

    // Accuracy: contrastive margin 2 -> threshold 1: d = 5 called dissimilar
    // (wrong), d = 1 not below 1 -> dissimilar (right): 1 of 2.
    const auto distance_count = cyxwiz::CountClassificationDecisionScalars(
        pair_embeddings, similar, 2, 2, cyxwiz::ClassificationDecisionMode::PairDistance, std::nullopt, 1.0f);
    Check(distance_count.correct == 1 && distance_count.total == 2, "pair distance decision: 1 of 2");
    // cos((1,0),(1,0.1)) ~ 0.995 similar (right), cos((1,0),(-1,0)) = -1
    // dissimilar (right) at threshold 0.5.
    const float cosine_values[] = {1, 0, 1, 0, 1, 0.1f, -1, 0};
    const auto cosine_count = cyxwiz::CountClassificationDecisionScalars(
        cyxwiz::Tensor({4, 2}, cosine_values, cyxwiz::DataType::Float32), similar, 2, 2,
        cyxwiz::ClassificationDecisionMode::PairCosine, std::nullopt, 0.5f);
    Check(cosine_count.correct == 2 && cosine_count.total == 2, "pair cosine decision: 2 of 2");
    // Triplet: d(a,p) = 5 > d(a,n) = 1 -> wrong.
    const auto triplet_count = cyxwiz::CountClassificationDecisionScalars(
        embeddings, ids, 1, 2, cyxwiz::ClassificationDecisionMode::TripletOrder);
    Check(triplet_count.correct == 0 && triplet_count.total == 1, "triplet order decision: 0 of 1");
}

void CheckRefusals() {
    using gui::NodeType;
    CheckRefused(BuildGraph(std::nullopt, NodeType::TripletLoss, "", 0.1), "Triplet Dataset Builder",
                 "Triplet Loss without the builder");
    CheckRefused(BuildGraph(NodeType::TripletDatasetBuilder, NodeType::MSELoss, "", 0.1), "Triplet Loss",
                 "the Triplet builder with another loss");
    CheckRefused(BuildGraph(NodeType::TripletDatasetBuilder, NodeType::ContrastiveLoss, "1.0", 0.1),
                 "Triplet Loss", "the Triplet builder with a pair loss");
    CheckRefused(BuildGraph(NodeType::TripletDatasetBuilder, NodeType::TripletLoss, "-1", 0.1), "margin",
                 "a negative triplet margin");
    // The backend Triplet Loss needs a positive margin.
    CheckRefused(BuildGraph(NodeType::TripletDatasetBuilder, NodeType::TripletLoss, "0", 0.1), "margin",
                 "a zero triplet margin");
    CheckRefused(BuildGraph(std::nullopt, NodeType::ContrastiveLoss, "1.0", 0.1), "Pair Dataset Builder",
                 "Contrastive Loss without the builder");
    CheckRefused(BuildGraph(std::nullopt, NodeType::CosineEmbeddingLoss, "0.0", 0.1), "Pair Dataset Builder",
                 "Cosine Embedding Loss without the builder");
    CheckRefused(BuildGraph(NodeType::PairDatasetBuilder, NodeType::TripletLoss, "1.0", 0.1),
                 "Contrastive or Cosine Embedding", "the Pair builder with the Triplet Loss");
    CheckRefused(BuildGraph(NodeType::PairDatasetBuilder, NodeType::ContrastiveLoss, "-0.5", 0.1), "margin",
                 "a negative contrastive margin");
    CheckRefused(BuildGraph(NodeType::PairDatasetBuilder, NodeType::CosineEmbeddingLoss, "1.5", 0.1), "margin",
                 "a cosine margin above 1");
    CheckRefused(BuildGraph(NodeType::PairDatasetBuilder, NodeType::ContrastiveLoss, "1.0", 0.1, "semi_hard"),
                 "mining", "semi-hard mining on pairs");
    CheckRefused(BuildGraph(NodeType::TripletDatasetBuilder, NodeType::TripletLoss, "1.0", 0.1, "hardest"),
                 "mining", "an unknown mining");
    CheckRefused(BuildGraph(std::nullopt, NodeType::MSELoss, "", 0.1, "random", true),
                 "Pair Metrics 'Pair Metrics' compares rows by their class, and this graph's targets are not one class "
                 "per row: remove it, or train on classes",
                 "metrics nodes on a model that does not learn classes");
    // Any layer that gives one row of numbers per row will do (TOFIX251 251.21e).
    const auto inner = Compile(BuildGraph(NodeType::TripletDatasetBuilder, NodeType::TripletLoss, "1.0", 0.1, "random",
                                          true, 3));
    if (!inner.is_valid) PrintIssues(inner);
    Check(inner.is_valid && inner.pair_metrics && inner.retrieval_metrics && inner.embedding_node_id == 3 &&
              inner.embedding_layer == "Dense 4" && inner.embedding_size == 4,
          "metrics nodes on a layer in the middle of the model read that layer");
    const auto output = Compile(BuildGraph(NodeType::TripletDatasetBuilder, NodeType::TripletLoss, "1.0", 0.1, "random",
                                           true));
    Check(output.is_valid && output.embedding_node_id == -1 && output.embedding_layer == "Embedding",
          "metrics nodes on the encoder output read the model's output");
    auto apart = BuildGraph(NodeType::TripletDatasetBuilder, NodeType::TripletLoss, "1.0", 0.1, "random", true);
    for (auto& link : apart.links)
        if (link.id == 8) link = Link(8, 3, 311, 11, 1101);
    CheckRefused(apart, "Retrieval Metrics 'Retrieval Metrics' reads 'Embedding' and 'Pair Metrics' reads 'Dense 4': link "
                        "both from the same layer",
                 "metrics nodes on two layers");
    CheckRefused(BuildGraph(NodeType::TripletDatasetBuilder, NodeType::TripletLoss, "1.0", 0.1, "random", true, 5,
                            "0"),
                 "k", "Retrieval Metrics k 0");
    CheckRefused(BuildGraph(std::nullopt, NodeType::MSELoss, "", 0.1, "random", false, 5, "2", "e.parquet"),
                 "Embedding Output 'Embedding Output' compares rows by their class",
                 "the outputs on a model that does not learn classes");
    CheckRefused(BuildGraph(NodeType::TripletDatasetBuilder, NodeType::TripletLoss, "1.0", 0.1, "random", false, 5,
                            "2", "e.parquet", "everything"),
                 "partition", "an unknown Embedding Output partition");
}

// The mining rules on a hand-made batch: rows 0, 1 class 0; rows 2, 3 class 1.
// Distances from row 0: row 1 at 4, row 2 at 1, row 3 at 6.
// The i-th pick of an Int32 index tensor, and a mined triplet / pair as an array.
int Pick(const cyxwiz::Tensor& indices, size_t i) { return indices.ReadData<int32_t>()[i]; }
std::array<int, 3> TripletAt(const cyxwiz::MinedTriplets& t, size_t i) {
    return {Pick(t.anchors, i), Pick(t.positives, i), Pick(t.negatives, i)};
}
std::array<int, 3> PairAt(const cyxwiz::MinedPairs& p, size_t i) {
    return {Pick(p.firsts, i), Pick(p.seconds, i), static_cast<int>(p.similar.ReadData<float>()[i])};
}
double DistanceAt(const cyxwiz::Tensor& distances, size_t i, size_t j) {
    const size_t n = distances.Shape()[1];
    return distances.GetDataType() == cyxwiz::DataType::Float64 ? distances.ReadData<double>()[i * n + j]
                                                                 : distances.ReadData<float>()[i * n + j];
}

// Mining runs on the device (TOFIX140 F7); the picks are the host rule's.
void CheckMining() {
    const float points[] = {0, 0, 4, 0, 0, 1, 6, 0};
    const float id_values[] = {0, 0, 1, 1};
    const cyxwiz::Tensor embeddings({4, 2}, points, cyxwiz::DataType::Float32);
    const cyxwiz::Tensor class_ids({4}, id_values, cyxwiz::DataType::Float32);
    const cyxwiz::Tensor ids = cyxwiz::BatchClassIds(class_ids, 4);
    const auto distances = cyxwiz::MiningDistances(embeddings, cyxwiz::MiningDistance::Euclidean);
    Check(std::abs(DistanceAt(distances, 0, 1) - 4.0) < 1e-6 && std::abs(DistanceAt(distances, 0, 3) - 6.0) < 1e-6,
          "Euclidean mining distances");
    const auto hard = cyxwiz::MineTriplets(ids, distances, cyxwiz::MetricMining::Hard);
    Check(hard.count == 4 && TripletAt(hard, 0) == std::array<int, 3>{0, 1, 2},
          "hard: row 0 takes its farthest positive (1) and closest negative (2)");
    // Semi-hard for (0, 1): negatives farther than 4 -> row 3 (6).
    const auto semi = cyxwiz::MineTriplets(ids, distances, cyxwiz::MetricMining::SemiHard);
    Check(semi.count == 4 && TripletAt(semi, 0) == std::array<int, 3>{0, 1, 3},
          "semi-hard: the closest negative farther than the positive");
    // Row 1 (4,0): positive 0 at 4; negatives 2 at sqrt(17) ~ 4.12, 3 at 2 ->
    // 2 is the only one farther than 4.
    Check(TripletAt(semi, 1) == std::array<int, 3>{1, 0, 2}, "semi-hard for row 1 takes row 2");
    // Row 3 (6,0): positive 2 at sqrt(37) ~ 6.08; negatives 0 at 6, 1 at 2: none
    // farther -> the farthest negative, row 0.
    Check(TripletAt(semi, 3) == std::array<int, 3>{3, 2, 0}, "semi-hard falls back to the farthest negative");
    const auto pairs = cyxwiz::MinePairs(ids, distances);
    Check(pairs.count == 8 && PairAt(pairs, 0) == std::array<int, 3>{0, 1, 1} &&
              PairAt(pairs, 1) == std::array<int, 3>{0, 2, 0},
          "hard pairs: per row, the farthest positive and the closest negative");
    const auto cosine = cyxwiz::MiningDistances(embeddings, cyxwiz::MiningDistance::Cosine);
    Check(std::abs(DistanceAt(cosine, 1, 3)) < 1e-6 && std::abs(DistanceAt(cosine, 1, 2) - 1.0) < 1e-6,
          "cosine mining distances: same direction 0, orthogonal 1");
    bool fractional_refused = false;
    try {
        const float fractional[] = {0, 0.5f, 1, 1};
        (void)cyxwiz::BatchClassIds(cyxwiz::Tensor({4}, fractional, cyxwiz::DataType::Float32), 4);
    } catch (const std::runtime_error&) {
        fractional_refused = true;
    }
    Check(fractional_refused, "fractional class ids are refused");

    // A mined loss sums each row's gradients over every pick it is in.
    cyxwiz::StackedTripletLoss mined(1.0f, cyxwiz::MetricMining::Hard);
    const cyxwiz::Tensor gradient = mined.Backward(embeddings, class_ids);
    Check(gradient.Shape() == std::vector<size_t>{4, 2}, "a mined loss's gradient covers the N batch rows");
    // Translating every row leaves the loss unchanged: the gradients sum to 0.
    const float* g = gradient.ReadData<float>();
    Check(std::abs(g[0] + g[2] + g[4] + g[6]) < 1e-5f && std::abs(g[1] + g[3] + g[5] + g[7]) < 1e-5f,
          "the mined triplet gradients sum to zero over the rows");
    const auto mined_count = cyxwiz::CountClassificationDecisionScalars(
        embeddings, class_ids, 4, 2, cyxwiz::ClassificationDecisionMode::TripletOrderHard);
    // Hard triplets: (0,1,2) 4<1 no; (1,0,3) 4<2 no; (2,3,0) sqrt37<1 no; (3,2,1) sqrt37<2 no.
    Check(mined_count.correct == 0 && mined_count.total == 4, "mined triplet decision: 0 of 4");
}

gui::NodeType BuilderFor(const std::string& kind) {
    return kind == "triplet" ? gui::NodeType::TripletDatasetBuilder : gui::NodeType::PairDatasetBuilder;
}

void CheckClassificationCounts() {
    using cyxwiz::ClassificationDecisionMode;
    using cyxwiz::CountClassificationDecisionScalars;
    const auto mode = ClassificationDecisionMode::MulticlassScores;
    const float scores[] = {3.f, 3.f, 0.f, 1.f, 1.f, 2.f, 7.f, 7.f};
    const cyxwiz::Tensor predictions({4, 2}, scores);
    // Both 64-bit labels alias legal 32-bit values if narrowed: zero
    // (a spurious hit) and -100 (a spurious ignored row).
    const int64_t labels[] = {int64_t{1} << 32, (int64_t{1} << 32) - 100, 1, -100};
    const cyxwiz::Tensor ids({4}, labels, cyxwiz::DataType::Int64);
    const auto counts = CountClassificationDecisionScalars(predictions, ids, 4, 2, mode, -100);
    Check(counts.correct == 1 && counts.total == 3, "metrics compare full-width class IDs before masking");
    const int32_t ordinary[] = {0, 1, 1, 0};
    const auto tied = CountClassificationDecisionScalars(
        predictions, cyxwiz::Tensor({4}, ordinary, cyxwiz::DataType::Int32), 4, 2, mode);
    Check(tied.correct == 4 && tied.total == 4, "the first maximum decides ties without an ignore index");
    const auto masked = CountClassificationDecisionScalars(
        predictions, cyxwiz::Tensor({4}, ordinary, cyxwiz::DataType::Int32), 4, 2, mode, 0);
    Check(masked.correct == 2 && masked.total == 2, "an ignored in-range class cannot count as a hit");
    bool overflow = false;
    try {
        (void)CountClassificationDecisionScalars(predictions, ids, (std::numeric_limits<size_t>::max)() / 2 + 5,
                                                  2, mode);
    } catch (const std::overflow_error&) {
        overflow = true;
    }
    Check(overflow, "row count times width cannot wrap to a valid element count");

    const float tokens[] = {-0x1p63f, -100.0f, 1.0f};
    Check(cyxwiz::CountValidTargetTokens(cyxwiz::Tensor({3}, tokens), -100) == 2,
          "valid integral Float32 tokens keep the lower Int64 boundary");
    const auto rejects_token = [](const cyxwiz::Tensor& target) {
        try {
            (void)cyxwiz::CountValidTargetTokens(target, -100);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    for (float id : {0.5f, 0x1p63f, -0x1p64f, std::numeric_limits<float>::infinity(),
                     std::numeric_limits<float>::quiet_NaN()}) {
        Check(rejects_token(cyxwiz::Tensor({1}, &id)), "invalid floating token rejected before conversion");
    }
    Check(rejects_token(cyxwiz::Tensor::Ones({1}, cyxwiz::DataType::Float64)),
          "Float64 targets cannot be reinterpreted as Float32 token IDs");
}

gui::NodeType LossFor(const std::string& kind) {
    if (kind == "triplet") return gui::NodeType::TripletLoss;
    return kind == "contrastive" ? gui::NodeType::ContrastiveLoss : gui::NodeType::CosineEmbeddingLoss;
}

}  // namespace

int RunChecks(char** argv) {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_metric_graph_training")) return 1;
    CheckClassificationCounts();
    namespace fs = std::filesystem;
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string&) { return false; };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);

    const fs::path work_dir = fs::temp_directory_path() / "cyxwiz_metric_graph_training";
    fs::remove_all(work_dir);
    fs::create_directories(work_dir);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work_dir / "debug_runs");

    std::ifstream in(FixturePath(argv[0]));
    Check(in.good(), "metric_graph_pytorch.json is readable");
    const json fixture = json::parse(in);
    const double tolerance = fixture.at("tolerance").get<double>();
    const double learning_rate = fixture.at("learning_rate").get<double>();
    const int epochs = fixture.at("epochs").get<int>();

    CheckSampler(fixture);
    CheckStackedRowIds();
    CheckStackedLoss();
    CheckRefusals();
    CheckMining();
    const auto dataset = MakeDataset(fixture);

    // The start: the Engine's seeded initialisation (learning rate 0 leaves
    // it untouched) is the one torch starts from.
    auto still = CompileValid(
        BuildGraph(gui::NodeType::TripletDatasetBuilder, gui::NodeType::TripletLoss, "1.0", learning_rate), fixture,
        "the start");
    still.learning_rate = 0.0f;
    const auto start = Train(still, dataset, 1, "the start");
    // 9 significant digits round-trip a float exactly.
    CheckParameters(start.parameters, fixture.at("initial_parameters"), 1.0e-8,
                    "the Engine's seed " + std::to_string(kModelSeed) +
                        " initialisation is the fixture's (if it changed, regenerate the fixture from these values)");

    // The Test step of the untrained triplet model (TestExecutor builds the
    // seeded start): the loss over the builder's picks, a 1-NN classifier over
    // all rows, and the Pair / Retrieval Metrics, each as torch computes them.
    {
        const json& expected = fixture.at("test_step");
        auto config = CompileValid(BuildGraph(gui::NodeType::TripletDatasetBuilder, gui::NodeType::TripletLoss,
                                              "1.0", learning_rate, "random", true),
                                   fixture, "the Test-step graph");
        Check(config.pair_metrics && !config.pair_every_pair && !config.pair_cosine && config.retrieval_metrics &&
                  config.retrieval_k == 2 &&
                  std::abs(config.pair_metric_threshold - 0.5) < 1e-12,
              "the Pair / Retrieval Metrics nodes compile into the evaluation");
        cyxwiz::test::PinTrainingDevice();
        // As training does before building the model, so the model the
        // TestExecutor builds is the seeded start.
        cyxwiz::SeedCurrentArrayFireRandomEngine(static_cast<uint64_t>(kModelSeed));
        cyxwiz::TestExecutor tester(config, dataset, "label", cyxwiz::TestDatasetScope::EntireProvidedDataset);
        cyxwiz::TestingMetrics result;
        tester.Test(config.batch_size, nullptr, [&](const cyxwiz::TestingMetrics& m) { result = m; });
        const auto close = [&](double actual, const char* key) {
            return std::abs(actual - expected.at(key).get<double>()) <= tolerance;
        };
        Check(result.is_complete && result.metric_learning_mode, "the Test step tests a metric model");
        Check(result.predictions == expected.at("nearest_classes").get<std::vector<int>>() &&
                  close(result.test_accuracy, "nn_accuracy"),
              "Test-step 1-NN classes and accuracy match torch");
        Check(result.retrieval_metrics && result.retrieval_metrics->k == 2 &&
                  close(result.retrieval_metrics->recall_at_k, "recall_at_k") &&
                  close(result.retrieval_metrics->mean_reciprocal_rank, "mrr") &&
                  close(result.retrieval_metrics->nearest_neighbor_class_agreement, "nn_agreement"),
              "Test-step Recall@2, MRR and 1-NN agreement match torch, got " +
                  (result.retrieval_metrics
                       ? std::to_string(result.retrieval_metrics->k) + " / " +
                             std::to_string(result.retrieval_metrics->recall_at_k) + " / " +
                             std::to_string(result.retrieval_metrics->mean_reciprocal_rank) + " / " +
                             std::to_string(result.retrieval_metrics->nearest_neighbor_class_agreement)
                       : std::string("none")));
        Check(result.pair_metrics && result.pair_metrics->pair_count == expected.at("pair_count").get<size_t>() &&
                  close(result.pair_metrics->accuracy, "pair_accuracy") &&
                  close(result.pair_metrics->positive_distance_mean, "positive_distance_mean") &&
                  close(result.pair_metrics->negative_distance_mean, "negative_distance_mean"),
              "Test-step pair metrics match torch");
        Check(close(result.test_loss, "loss"), "Test-step loss matches torch, got " + std::to_string(result.test_loss));

        // The loss node at Weight 0.5: the Test step's loss is the run's,
        // 0.5 x the loss, as training reports it.
        Graph weighted = BuildGraph(gui::NodeType::TripletDatasetBuilder, gui::NodeType::TripletLoss, "1.0",
                                    learning_rate, "random", true);
        for (auto& node : weighted.nodes)
            if (node.type == gui::NodeType::TripletLoss) node.parameters[cyxwiz::kLossWeightParameter] = "0.5";
        const auto weighted_config = CompileValid(weighted, fixture, "the weighted Test-step graph");
        cyxwiz::SeedCurrentArrayFireRandomEngine(static_cast<uint64_t>(kModelSeed));
        cyxwiz::TestExecutor weighted_tester(weighted_config, dataset, "label",
                                             cyxwiz::TestDatasetScope::EntireProvidedDataset);
        cyxwiz::TestingMetrics weighted_result;
        weighted_tester.Test(weighted_config.batch_size, nullptr,
                             [&](const cyxwiz::TestingMetrics& m) { weighted_result = m; });
        Check(weighted_result.is_complete &&
                  std::abs(weighted_result.test_loss - 0.5 * expected.at("loss").get<double>()) <= tolerance,
              "Test-step loss at Weight 0.5 is half the loss, got " + std::to_string(weighted_result.test_loss));
    }

    // Validation: with a validation split, every validated epoch carries the
    // Pair / Retrieval Metrics of the validation rows.
    {
        auto config = CompileValid(BuildGraph(gui::NodeType::PairDatasetBuilder, gui::NodeType::ContrastiveLoss,
                                              "1.0", learning_rate, "random", true),
                                   fixture, "the validated graph");
        config.train_ratio = 0.5f;
        config.val_ratio = 0.5f;
        const auto trained = Train(config, dataset, 2, "the validated run");
        Check(trained.metrics.val_pair_metrics && trained.metrics.val_retrieval_metrics &&
                  trained.metrics.val_retrieval_metrics->query_count == 6 &&
                  trained.metrics.val_pair_metrics->accuracy >= 0.0 &&
                  trained.metrics.val_pair_metrics->accuracy <= 1.0,
              "a validated epoch reports the Pair / Retrieval Metrics of the 6 validation rows");
    }

    // A learning rate range test on a graph with an Embedding Output writes no
    // file: its model trained at rising rates and is thrown away (push review
    // of TOFIX242 2.2e; the range test ends without a stop request).
    {
        const fs::path file = work_dir / "exports" / "range_test_embeddings.parquet";
        auto config = CompileValid(BuildGraph(gui::NodeType::TripletDatasetBuilder, gui::NodeType::TripletLoss,
                                              "1", learning_rate, "random", false, 5, "2", file.string()),
                                   fixture, "the range test graph");
        config.learning_rate_range.start = 1e-4;
        config.learning_rate_range.end = 1.0;
        config.learning_rate_range.steps = 4;
        config.learning_rate_range.enabled = true;
        const auto ranged = Train(config, dataset, 4, "the range test");
        Check(ranged.metrics.terminal_reason == "range_test_finished" && !fs::exists(file) &&
                  ranged.metrics.embedding_output_file.empty(),
              "a range test writes no Embedding Output file (" + ranged.metrics.terminal_reason + ")");
    }

    // Embedding Output and Pair Score Output: after training, the file holds
    // every row's embedding from the trained encoder (torch's, from the same
    // trained parameters), with class, partition and row; the pair-score
    // settings go into the exported model's metadata.
    {
        const json& c = fixture.at("cases").at(0);
        const fs::path file = work_dir / "exports" / "embeddings.parquet";
        auto config = CompileValid(BuildGraph(gui::NodeType::TripletDatasetBuilder, gui::NodeType::TripletLoss,
                                              "1", learning_rate, "random", false, 5, "2", file.string()),
                                   fixture, "the outputs graph");
        Check(config.embedding_output && config.embedding_output_partition == "all" && config.pair_score_output &&
                  config.pair_score_mode == "cosine_similarity" && std::abs(config.pair_score_threshold - 0.8) < 1e-12,
              "the outputs compile into the configuration");
        const auto metadata = cyxwiz::TrainingExportMetadata(config).custom_metadata;
        const auto defaults = cyxwiz::PairScoreDefaultsFromMetadata(metadata);
        Check(defaults && defaults->mode == cyxwiz::PairScoreMode::CosineSimilarity &&
                  std::abs(defaults->threshold - 0.8) < 1e-12,
              "the exported model carries the Pair Score Output defaults");
        const auto trained = Train(config, dataset, epochs, "the outputs run");
        Check(trained.metrics.embedding_output_file == file.string() && trained.metrics.embedding_output_rows == 12,
              "Embedding Output wrote the 12 rows");
        const auto written = cyxwiz::ArrowDataset::FromParquet(file.string(), "written");
        Check(written && written->GetArrowTable(), "the embeddings file reads back");
        const auto table = written->GetArrowTable();
        const auto expected = c.at("embeddings_after").get<std::vector<std::vector<double>>>();
        Check(table->num_rows() == 12 && table->num_columns() == 5 && table->schema()->field(0)->name() == "e0" &&
                  table->schema()->field(2)->name() == "class" && table->schema()->field(3)->name() == "partition" &&
                  table->schema()->field(4)->name() == "row",
              "columns e0, e1, class, partition, row");
        const auto column = [&](int i) { return table->column(i)->chunk(0); };
        const auto e0 = std::static_pointer_cast<arrow::FloatArray>(column(0));
        const auto e1 = std::static_pointer_cast<arrow::FloatArray>(column(1));
        const auto classes = std::static_pointer_cast<arrow::Int64Array>(column(2));
        const auto parts = std::static_pointer_cast<arrow::StringArray>(column(3));
        const auto rows = std::static_pointer_cast<arrow::Int64Array>(column(4));
        const auto label = fixture.at("label").get<std::vector<int64_t>>();
        bool same = true;
        for (int64_t i = 0; i < 12; ++i) {
            same = same && std::abs(e0->Value(i) - expected[i][0]) <= tolerance &&
                   std::abs(e1->Value(i) - expected[i][1]) <= tolerance && classes->Value(i) == label[i] &&
                   parts->GetString(i) == "train" && rows->Value(i) == i;
        }
        Check(same, "each row's embedding matches torch's trained encoder, with its class, partition and row");
    }

    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const std::string kind = c.at("kind").get<std::string>();
        const std::string mining = c.at("mining").get<std::string>();
        char margin[32];
        std::snprintf(margin, sizeof(margin), "%g", c.at("margin").get<double>());
        const auto config = CompileValid(BuildGraph(BuilderFor(kind), LossFor(kind), margin, learning_rate, mining),
                                         fixture, name);
        Check(config.metric_mining == (mining == "random" ? cyxwiz::MetricMining::Random
                                       : mining == "hard" ? cyxwiz::MetricMining::Hard
                                                          : cyxwiz::MetricMining::SemiHard),
              name + ": the mining is the builder's");
        Check(config.loss_type == LossFor(kind) &&
                  config.metric_sampling ==
                      (kind == "triplet" ? cyxwiz::MetricSampling::Triplets : cyxwiz::MetricSampling::Pairs),
              name + ": the loss and the sampling are the graph's");
        const auto trained = Train(config, dataset, epochs, name);
        // The batch callback reports the epoch's running mean loss.
        const auto batch_losses = c.at("batch_losses").get<std::vector<double>>();
        const size_t per_epoch = batch_losses.size() / static_cast<size_t>(epochs);
        std::vector<double> losses;
        double epoch_sum = 0.0;
        for (size_t i = 0; i < batch_losses.size(); ++i) {
            if (i % per_epoch == 0) epoch_sum = 0.0;
            epoch_sum += batch_losses[i];
            losses.push_back(epoch_sum / static_cast<double>(i % per_epoch + 1));
        }
        bool same_losses = trained.batch_losses.size() == losses.size();
        for (size_t i = 0; same_losses && i < losses.size(); ++i) {
            same_losses = std::abs(trained.batch_losses[i] - losses[i]) <= tolerance;
        }
        if (!same_losses) {
            std::cerr << name << ": Engine batch losses";
            for (double loss : trained.batch_losses) std::cerr << " " << loss;
            std::cerr << "\nexpected";
            for (double loss : losses) std::cerr << " " << loss;
            std::cerr << "\n";
        }
        Check(same_losses, name + ": every batch loss matches torch");
        CheckParameters(trained.parameters, c.at("parameters_after"), tolerance,
                        name + ": trained parameters match torch");
        const float accuracy = trained.metrics.train_accuracy;
        Check(accuracy >= 0.0f && accuracy <= 1.0f,
              name + ": the pair / triplet accuracy is a fraction, got " + std::to_string(accuracy));
    }

    fs::remove_all(work_dir);
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every run on the requested device: " + device_problem);
    std::cout << "Metric learning matches PyTorch: " << fixture.at("cases").size() << " cases\n";
    return 0;
}

// An exception names itself instead of aborting the run unexplained.
int main(int, char** argv) {
    try {
        return RunChecks(argv);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
