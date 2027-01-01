#include "../src/core/bert_encoder_contract.h"
#include "../src/core/execution_device_preferences.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/model_builder.h"
#include "../src/core/provider_placement.h"
#include "../src/gui/loaders/data_loader.h"
#include "example_graph_test_util.h"

#include <cyxwiz/tensor.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::loaders {

DataLoader* GetByCategory(FileCategory) {
    return nullptr;
}

DataLoader* GetByRegisteredDataset(const std::string&) {
    return nullptr;
}

DataLoader* GetByBackendTag(int) {
    return nullptr;
}

const std::vector<DataLoader*>& All() {
    static const std::vector<DataLoader*> loaders;
    return loaders;
}

FileCategory FileCategoryFromString(const std::string&) {
    return FileCategory::Tabular;
}

} // namespace cyxwiz::loaders

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

gui::NodePin Pin(int id,
                 gui::PinType type,
                 const std::string& name,
                 bool is_input) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    return pin;
}

gui::MLNode Node(int id,
                 gui::NodeType type,
                 const std::string& name,
                 std::vector<gui::NodePin> inputs,
                 std::vector<gui::NodePin> outputs) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
    node.inputs = std::move(inputs);
    node.outputs = std::move(outputs);
    return node;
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

bool HasIssueText(const cyxwiz::TrainingConfiguration& config,
                  const std::string& text) {
    for (const auto& issue : config.issues) {
        if (issue.message.find(text) != std::string::npos) {
            return true;
        }
    }
    return false;
}

const cyxwiz::BackendPlacementEntry* FindPlacement(
    const cyxwiz::TrainingConfiguration& config,
    int node_id) {
    for (const auto& placement : config.backend_placements) {
        if (placement.node_id == node_id) {
            return &placement;
        }
    }
    return nullptr;
}

void CheckEncoderPlacement(const cyxwiz::TrainingConfiguration& config) {
    const auto* placement = FindPlacement(config, 4);
    Check(placement && placement->node_type == "TransformerEncoder" &&
              placement->status == cyxwiz::BackendPlacementStatus::Gpu &&
              placement->compute_family == "fused_attention",
          "BERT should report a device-capable TransformerEncoder with fused attention");
    const auto layer = std::find_if(config.layers.begin(), config.layers.end(),
                                    [](const auto& l) { return l.node_id == 4; });
    Check(layer != config.layers.end(), "BERT should compile the encoder layer");
    const auto requests = cyxwiz::ProviderRequestsForLayer(
        config, static_cast<size_t>(layer - config.layers.begin()), cyxwiz::RequestedRouteNeuralTarget());
    Check(requests.size() == 2 && requests[0].op == cyxwiz::NeuralOp::AttentionForward &&
              requests[1].op == cyxwiz::NeuralOp::AttentionBackward && requests[0].heads == 2 &&
              requests[0].head_dim == 2 && requests[0].seq == 4 && requests[0].kv_seq == 4,
          "BERT should ask for training attention with two heads over four tokens");
    if (const auto provider = cyxwiz::SelectLayerProvider(requests).provider) {
        Check(placement->reason_code == cyxwiz::BackendPlacementReason::NativeProviderSelected &&
                  placement->planned_path == provider->ProviderId() && placement->fallback_backend == "ArrayFire",
              "BERT should name the selected provider and its ArrayFire fallback");
    } else {
        Check(placement->reason_code == cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable &&
                  placement->planned_path == "arrayfire" && placement->fallback_backend == "none",
              "BERT should report direct ArrayFire when no provider takes its training attention");
    }
}

gui::MLNode DataNode() {
    auto data = Node(1,
                     gui::NodeType::DataInput,
                     "BERT Tokens",
                     {},
                     {Pin(101, gui::PinType::Tensor, "Data", false),
                      Pin(102, gui::PinType::Labels, "Labels", false)});
    data.parameters["dataset_name"] = "bert_encoder_contract_dataset";
    data.parameters["shape"] = "[4]";
    data.parameters["model_family"] = "bert_encoder";
    data.parameters["token_column"] = "token_ids";
    data.parameters["attention_mask"] = "true";
    return data;
}

gui::MLNode EmbeddingNode() {
    auto node = Node(2,
                     gui::NodeType::Embedding,
                     "Token Embedding",
                     {Pin(201, gui::PinType::Tensor, "Indices", true)},
                     {Pin(202, gui::PinType::Tensor, "Embeddings", false)});
    node.parameters["num_embeddings"] = "32";
    node.parameters["embedding_dim"] = "4";
    return node;
}

gui::MLNode PositionalNode() {
    auto node = Node(3,
                     gui::NodeType::PositionalEncoding,
                     "Position",
                     {Pin(301, gui::PinType::Tensor, "Input", true)},
                     {Pin(302, gui::PinType::Tensor, "Output", false)});
    node.parameters["d_model"] = "4";
    node.parameters["max_sequence_length"] = "4";
    return node;
}

gui::MLNode EncoderNode() {
    auto node = Node(4,
                     gui::NodeType::TransformerEncoder,
                     "BERT Encoder",
                     {Pin(401, gui::PinType::Tensor, "Input", true)},
                     {Pin(402, gui::PinType::Tensor, "Output", false)});
    node.parameters["d_model"] = "4";
    node.parameters["num_heads"] = "2";
    node.parameters["dim_feedforward"] = "8";
    node.parameters["dropout"] = "0";
    node.parameters["norm_first"] = "false";
    return node;
}

gui::MLNode CrossEntropyNode(int id = 20) {
    return Node(id,
                gui::NodeType::CrossEntropyLoss,
                "Cross Entropy",
                {Pin(id * 100 + 1, gui::PinType::Tensor, "Predictions", true),
                 Pin(id * 100 + 2, gui::PinType::Labels, "Targets", true)},
                {Pin(id * 100 + 3, gui::PinType::Loss, "Loss", false)});
}

gui::MLNode AdamNode(int id = 21) {
    return Node(id,
                gui::NodeType::Adam,
                "Adam",
                {Pin(id * 100 + 1, gui::PinType::Loss, "Loss", true)},
                {});
}

void TestBertSequenceClassificationGraphContract() {
    cyxwiz::GraphCompiler compiler;

    auto cls_select = Node(5,
                           gui::NodeType::TensorIndexSelect,
                           "CLS Select",
                           {Pin(501, gui::PinType::Tensor, "Input", true)},
                           {Pin(502, gui::PinType::Tensor, "Output", false)});
    cls_select.parameters["dim"] = "0";
    cls_select.parameters["indices"] = "0";

    auto squeeze = Node(6,
                        gui::NodeType::Squeeze,
                        "CLS Squeeze",
                        {Pin(601, gui::PinType::Tensor, "Input", true)},
                        {Pin(602, gui::PinType::Tensor, "Output", false)});
    squeeze.parameters["dim"] = "0";

    auto dense = Node(7,
                      gui::NodeType::Dense,
                      "Classifier",
                      {Pin(701, gui::PinType::Tensor, "Input", true)},
                      {Pin(702, gui::PinType::Tensor, "Output", false)});
    dense.parameters["units"] = "2";

    auto output = Node(8,
                       gui::NodeType::Output,
                       "Class Output",
                       {Pin(801, gui::PinType::Tensor, "Input", true)},
                       {});
    output.parameters["num_classes"] = "2";

    auto loss = CrossEntropyNode();
    auto optimizer = AdamNode();

    std::vector<gui::MLNode> nodes = {
        DataNode(), EmbeddingNode(), PositionalNode(), EncoderNode(),
        cls_select, squeeze, dense, output, loss, optimizer,
    };
    std::vector<gui::NodeLink> links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 3, 301),
        Link(3, 3, 302, 4, 401),
        Link(4, 4, 402, 5, 501),
        Link(5, 5, 502, 6, 601),
        Link(6, 6, 602, 7, 701),
        Link(7, 7, 702, 8, 801),
        Link(8, 7, 702, 20, 2001),
        Link(9, 1, 102, 20, 2002),
        Link(10, 20, 2003, 21, 2101),
    };

    const auto config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "BERT CLS sequence classifier graph should compile: " +
              config.error_message);
    Check(config.bert_encoder_graph.detected,
          "BERT sequence graph contract should be detected");
    Check(config.bert_encoder_graph.supported,
          "BERT sequence graph contract should be supported");
    Check(config.bert_encoder_graph.task ==
              cyxwiz::BertEncoderTask::SequenceClassification,
          "BERT sequence graph should identify sequence classification");
    Check(config.bert_encoder_graph.input_kind ==
              cyxwiz::BertEncoderInputKind::TokenIds,
          "BERT sequence graph should identify token-id input");
    Check(config.bert_encoder_graph.has_cls_extraction,
          "BERT sequence graph should record CLS extraction");
    Check(config.bert_encoder_graph.output_contract ==
              "Float32[batch,classes]",
          "BERT sequence graph should expose classifier output contract");
    const auto* positional_placement = FindPlacement(config, 3);
    // Since ce76ea05 the compiler promotes a rank-2 PositionalEncoding to
    // the ArrayFire tensor path (ClassifyLayer(const CompiledLayer&)); the
    // BERT sequence graph gives it a rank-2 input, so GPU-capable is the
    // truthful placement here.
    Check(positional_placement != nullptr &&
              positional_placement->status ==
                  cyxwiz::BackendPlacementStatus::Gpu &&
              positional_placement->reason_code ==
                  cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
          "BERT positional encoding should report the ArrayFire tensor placement "
          "for rank-2 input");
    CheckEncoderPlacement(config);
}

nlohmann::json TensorValues(const cyxwiz::Tensor& tensor) {
    const auto* data = tensor.ReadData<float>();
    return {{"shape", tensor.Shape()}, {"values", std::vector<float>(data, data + tensor.NumElements())}};
}

// Run the saved starter with two complete sequences. The head reads token 0
// of each row, and only that token receives a gradient at the encoder output.
void TestSavedSequenceClassifier(const char* dump_path) {
    using cyxwiz::Tensor;
    const auto path = cyxwiz::test::FindRepoRoot() / "examples/cyxgraph/task51_bert_encoder_contracts"
                                                   "/bert_sequence_classifier_contract.cyxgraph";
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    std::string error;
    if (!cyxwiz::test::LoadExampleGraph(path, nodes, links, error)) Check(false, path.string() + ": " + error);
    const auto config = cyxwiz::GraphCompiler{}.Compile(nodes, links, /*allow_unloaded_data=*/true);
    Check(config.is_valid && config.bert_encoder_graph.has_cls_extraction, "BERT starter: " + config.error_message);
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok() && built.loss && built.optimizer, "BERT starter build: " + built.error_message);
    auto& model = *built.model;
    model.SetTraining(true);
    auto params = model.GetParameters();
    Check(params.at("layer5.weight").Shape() == std::vector<size_t>{2, 32},
          "BERT classifier reads one token's features, expected [2,32]");
    std::mt19937 rng(9876);
    for (auto& [name, value] : params) {
        auto* data = value.MutableData<float>();
        const float center = name.ends_with(".gamma") ? 1.0f : 0.0f;
        for (size_t i = 0; i < value.NumElements(); ++i)
            data[i] = center + (static_cast<int>(rng() % 257) - 128) / 1024.0f;
    }
    std::fill_n(params.at("layer0.weight").MutableData<float>(), 32, 0.0f);  // padding_idx
    model.SetParameters(params);

    Tensor encoded, selected, squeezed, d_encoded, d_embedding;
    model.SetLayerForwardObserver([&](size_t i, const Tensor&, const Tensor& output, float) {
        if (i == 2) encoded = output;
        if (i == 3) selected = output;
        if (i == 4) squeezed = output;
    });
    model.SetLayerBackwardObserver([&](size_t i, const Tensor& gradient) {
        if (i == 2) d_encoded = gradient;
        if (i == 0) d_embedding = gradient;
    });
    const std::vector<int32_t> ids{1, 2, 3, 7, 4, 6, 2, 5, 1, 3, 8, 9, 5, 10, 11, 12};
    const std::vector<int32_t> labels{1, 0};
    const Tensor logits = model.Forward(Tensor({2, 8}, ids.data(), cyxwiz::DataType::Int32));
    Check(encoded.Shape() == std::vector<size_t>{2, 8, 32} && selected.Shape() == std::vector<size_t>{2, 1, 32} &&
              squeezed.Shape() == std::vector<size_t>{2, 32} && logits.Shape() == std::vector<size_t>{2, 2},
          "BERT starter must select and squeeze only the token axis");
    const Tensor targets({2}, labels.data(), cyxwiz::DataType::Int32);
    const Tensor loss = built.loss->Forward(logits, targets);
    const Tensor d_logits = built.loss->Backward(logits, targets);
    model.Backward(d_logits);
    const auto grads = model.GetGradients();
    Check(d_encoded.Shape() == encoded.Shape() && d_embedding.Shape() == encoded.Shape() &&
              grads.at("layer5.weight").Shape() == std::vector<size_t>{2, 32},
          "BERT starter should return classifier and sequence gradients");
    const auto* weight = params.at("layer5.weight").ReadData<float>();
    const auto* d_weight = grads.at("layer5.weight").ReadData<float>();
    const auto* d_output = d_logits.ReadData<float>();
    const auto* cls = squeezed.ReadData<float>();
    const auto* sequence = encoded.ReadData<float>();
    const auto* d_sequence = d_encoded.ReadData<float>();
    const auto* token = selected.ReadData<float>();
    for (size_t row = 0; row < 2; ++row) {
        for (size_t j = 0; j < 32; ++j) {
            const size_t start = row * 8 * 32 + j;
            Check(sequence[start] == token[row * 32 + j] && sequence[start] == cls[row * 32 + j],
                  "select and squeeze should preserve each row's first token");
            const float expected = weight[j] * d_output[row * 2] + weight[32 + j] * d_output[row * 2 + 1];
            Check(std::abs(d_sequence[start] - expected) < 1e-5f, "classifier gradient must reach the first token");
            for (size_t step = 1; step < 8; ++step)
                Check(d_sequence[start + step * 32] == 0.0f, "other tokens have no direct classifier gradient");
        }
    }
    for (size_t c = 0; c < 2; ++c)
        for (size_t j = 0; j < 32; ++j)
            Check(std::abs(d_weight[c * 32 + j] - (d_output[c] * cls[j] + d_output[2 + c] * cls[32 + j])) < 1e-5f,
                  "classifier gradient should use one token per row");
    Check(std::isfinite(loss.ReadData<float>()[0]) && loss.ReadData<float>()[0] > 0, "finite mean cross entropy");
    model.UpdateParameters(built.optimizer.get());
    const auto updated = model.GetParameters();
    Check(!std::equal(weight, weight + 64, updated.at("layer5.weight").ReadData<float>()),
          "the classifier should learn from this batch");
    if (dump_path) {
        nlohmann::json trace{{"ids", ids}, {"labels", labels}, {"encoded", TensorValues(encoded)},
                             {"selected", TensorValues(selected)}, {"logits", TensorValues(logits)},
                             {"loss", TensorValues(loss)}, {"d_logits", TensorValues(d_logits)},
                             {"d_encoded", TensorValues(d_encoded)}, {"d_embedding", TensorValues(d_embedding)}};
        for (const auto& [name, value] : params) {
            trace["params"][name] = TensorValues(value);
            trace["grads"][name] = TensorValues(grads.at(name));
            trace["updated"][name] = TensorValues(updated.at(name));
        }
        std::ofstream output(dump_path);
        output << trace;
        output.close();
        Check(output.good(), "could not write BERT numerical trace");
    }
}

void TestBertTokenClassificationGraphContract() {
    cyxwiz::GraphCompiler compiler;

    auto time_distributed = Node(
        5,
        gui::NodeType::TimeDistributed,
        "Token Classifier",
        {Pin(501, gui::PinType::Tensor, "Input", true)},
        {Pin(502, gui::PinType::Tensor, "Output", false)});
    time_distributed.parameters["units"] = "3";

    auto output = Node(6,
                       gui::NodeType::SequenceTagOutput,
                       "Tag Output",
                       {Pin(601, gui::PinType::Tensor, "Input", true)},
                       {});
    output.parameters["num_tags"] = "3";

    auto loss = CrossEntropyNode();
    auto optimizer = AdamNode();

    std::vector<gui::MLNode> nodes = {
        DataNode(), EmbeddingNode(), PositionalNode(), EncoderNode(),
        time_distributed, output, loss, optimizer,
    };
    std::vector<gui::NodeLink> links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 3, 301),
        Link(3, 3, 302, 4, 401),
        Link(4, 4, 402, 5, 501),
        Link(5, 5, 502, 6, 601),
        Link(6, 5, 502, 20, 2001),
        Link(7, 1, 102, 20, 2002),
        Link(8, 20, 2003, 21, 2101),
    };

    const auto config = compiler.Compile(nodes, links, true);
    Check(config.is_valid,
          "BERT token classifier graph should compile: " +
              config.error_message);
    Check(config.bert_encoder_graph.detected,
          "BERT token graph contract should be detected");
    Check(config.bert_encoder_graph.supported,
          "BERT token graph contract should be supported");
    Check(config.bert_encoder_graph.task ==
              cyxwiz::BertEncoderTask::TokenClassification,
          "BERT token graph should identify token classification");
    Check(config.bert_encoder_graph.output_contract ==
              "Float32[batch,seq,classes]",
          "BERT token graph should expose token-classifier output contract");
    CheckEncoderPlacement(config);
    const auto* head_placement = FindPlacement(config, 5);
    Check(head_placement != nullptr,
          "BERT token graph should report TimeDistributed placement");
    Check(head_placement->node_type == "TimeDistributed",
          "BERT token head placement should name TimeDistributed");
    // ce76ea05 also made the rank-2 TimeDistributed wrapper ArrayFire tensor
    // capable, so it is no longer reported as an explicit unknown.
    Check(head_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "BERT token TimeDistributed wrapper should report the ArrayFire tensor "
          "placement");
    Check(head_placement->reason_code ==
              cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
          "BERT token TimeDistributed should use the ArrayFire tensor reason");
    // No placement warning is raised for the wrapper any more: it is a
    // capable ArrayFire tensor layer rather than an explicit unknown.
}

// Embedding (2) -> Encoder (4), no positions -> a per-token head (5) and a
// mean over the steps (6), each into its own loss (10, 11).
cyxwiz::CompiledGraphPlan TwoHeadPlan(gui::NodeType per_token_loss, gui::NodeType pooled_loss) {
    cyxwiz::CompiledGraphPlan plan;
    plan.available = true;
    const auto node = [&plan](int id, gui::NodeType type) {
        cyxwiz::CompiledGraphNode compiled;
        compiled.node_id = id;
        compiled.type = type;
        if (type == gui::NodeType::TensorMean) compiled.parameters["dim"] = "0";
        plan.nodes.push_back(compiled);
    };
    node(2, gui::NodeType::Embedding);
    node(4, gui::NodeType::TransformerEncoder);
    node(5, gui::NodeType::TimeDistributed);
    node(6, gui::NodeType::TensorMean);
    node(7, gui::NodeType::Dense);
    node(10, per_token_loss);
    node(11, pooled_loss);
    plan.edges = {{2, 20, 4, 40}, {4, 41, 5, 50}, {4, 41, 6, 60}, {5, 51, 10, 100}, {6, 61, 7, 70}, {7, 71, 11, 110}};
    plan.heads.resize(2);
    plan.heads[0].loss_node_id = 10;
    plan.heads[1].loss_node_id = 11;
    return plan;
}

// An encoder whose heads learn numbers (a duration a token) is no BERT-style
// classifier, so it needs no positions; one class loss beside them keeps the
// rule for the head that leads to it.
void TestRegressionHeadsAreNoClassifier() {
    using T = gui::NodeType;
    const auto numbers = cyxwiz::AnalyzeBertEncoderGraphContract(TwoHeadPlan(T::MSELoss, T::HuberLoss));
    Check(!numbers.detected && numbers.blockers.empty(), "an encoder with regression losses only is no classifier");
    const auto tokens = cyxwiz::AnalyzeBertEncoderGraphContract(TwoHeadPlan(T::CrossEntropyLoss, T::L1Loss));
    Check(tokens.detected && tokens.task == cyxwiz::BertEncoderTask::TokenClassification && !tokens.blockers.empty(),
          "a per-token head into Cross Entropy stays a token classifier");
    const auto pooled = cyxwiz::AnalyzeBertEncoderGraphContract(TwoHeadPlan(T::SmoothL1Loss, T::CrossEntropyLoss));
    Check(pooled.detected && pooled.task == cyxwiz::BertEncoderTask::SequenceClassification,
          "a pooled head into Cross Entropy stays a sequence classifier beside a per-token regression");
    auto declared = TwoHeadPlan(T::MSELoss, T::MSELoss);
    declared.nodes[0].parameters["model_family"] = "bert_encoder";
    Check(cyxwiz::AnalyzeBertEncoderGraphContract(declared).detected, "a graph that says it is BERT is read as BERT");
}

void TestBertGraphRejectsUnsupportedSegmentIds() {
    cyxwiz::GraphCompiler compiler;

    auto data = DataNode();
    data.parameters["token_type_ids"] = "true";

    auto cls_select = Node(5,
                           gui::NodeType::TensorIndexSelect,
                           "CLS Select",
                           {Pin(501, gui::PinType::Tensor, "Input", true)},
                           {Pin(502, gui::PinType::Tensor, "Output", false)});
    cls_select.parameters["dim"] = "0";
    cls_select.parameters["indices"] = "0";

    auto squeeze = Node(6,
                        gui::NodeType::Squeeze,
                        "CLS Squeeze",
                        {Pin(601, gui::PinType::Tensor, "Input", true)},
                        {Pin(602, gui::PinType::Tensor, "Output", false)});
    squeeze.parameters["dim"] = "0";

    auto dense = Node(7,
                      gui::NodeType::Dense,
                      "Classifier",
                      {Pin(701, gui::PinType::Tensor, "Input", true)},
                      {Pin(702, gui::PinType::Tensor, "Output", false)});
    dense.parameters["units"] = "2";

    auto loss = CrossEntropyNode();
    auto optimizer = AdamNode();

    std::vector<gui::MLNode> nodes = {
        data, EmbeddingNode(), PositionalNode(), EncoderNode(),
        cls_select, squeeze, dense, loss, optimizer,
    };
    std::vector<gui::NodeLink> links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 3, 301),
        Link(3, 3, 302, 4, 401),
        Link(4, 4, 402, 5, 501),
        Link(5, 5, 502, 6, 601),
        Link(6, 6, 602, 7, 701),
        Link(7, 7, 702, 20, 2001),
        Link(8, 1, 102, 20, 2002),
        Link(9, 20, 2003, 21, 2101),
    };

    const auto config = compiler.Compile(nodes, links, true);
    Check(!config.is_valid,
          "BERT graph requiring token_type_ids should fail closed");
    Check(config.bert_encoder_graph.detected,
          "rejected BERT graph should still expose contract details");
    Check(!config.bert_encoder_graph.supported,
          "rejected BERT graph should not be marked supported");
    Check(HasIssueText(config, "token_type/segment IDs"),
          "BERT token_type/segment blocker should be surfaced");
}

void TestBertTokenInputContract() {
    const std::vector<int64_t> ids = {1, 2, 3, 4};
    const cyxwiz::Tensor token_ids({2, 2}, ids.data(), cyxwiz::DataType::Int64);
    const cyxwiz::Tensor attention({2, 2}, ids.data(), cyxwiz::DataType::Int64);

    const auto ok =
        cyxwiz::ValidateBertEncoderTokenInput(token_ids, &attention, nullptr, 4);
    Check(ok.compatible,
          "BERT token input with matching attention mask should pass: " +
              ok.error);
    Check(ok.batch_size == 2 && ok.sequence_length == 2,
          "BERT token input should surface batch and sequence length");
    Check(ok.has_attention_mask,
          "BERT token input should surface attention-mask presence");

    const cyxwiz::Tensor bad_attention({1, 4},
                                       ids.data(),
                                       cyxwiz::DataType::Int64);
    const auto bad_mask =
        cyxwiz::ValidateBertEncoderTokenInput(token_ids, &bad_attention);
    Check(!bad_mask.compatible,
          "BERT attention mask shape mismatch should fail");
    Check(bad_mask.error.find("attention_mask shape") != std::string::npos,
          "BERT attention mask error should be clear");

    const cyxwiz::Tensor token_type_ids({2, 2},
                                        ids.data(),
                                        cyxwiz::DataType::Int64);
    const auto unsupported_segments =
        cyxwiz::ValidateBertEncoderTokenInput(token_ids,
                                              nullptr,
                                              &token_type_ids);
    Check(!unsupported_segments.compatible,
          "BERT token_type_ids should fail closed");
    Check(unsupported_segments.error.find("token_type/segment") !=
              std::string::npos,
          "BERT token_type_ids error should be clear");
}

void TestBertRuntimeOutputContract() {
    const std::vector<float> sequence_logits(2 * 3, 0.0f);
    const cyxwiz::Tensor sequence_output({2, 3},
                                         sequence_logits.data(),
                                         cyxwiz::DataType::Float32);
    const auto sequence_contract =
        cyxwiz::ValidateBertEncoderRuntimeOutput(
            sequence_output,
            cyxwiz::BertEncoderTask::SequenceClassification,
            2,
            0,
            3);
    Check(sequence_contract.compatible,
          "BERT sequence output should pass: " +
              sequence_contract.error);
    Check(sequence_contract.batch_size == 2 &&
              sequence_contract.class_count == 3,
          "BERT sequence output should surface [batch, classes]");

    const std::vector<float> token_logits(2 * 4 * 5, 0.0f);
    const cyxwiz::Tensor token_output({2, 4, 5},
                                      token_logits.data(),
                                      cyxwiz::DataType::Float32);
    const auto token_contract =
        cyxwiz::ValidateBertEncoderRuntimeOutput(
            token_output,
            cyxwiz::BertEncoderTask::TokenClassification,
            2,
            4,
            5);
    Check(token_contract.compatible,
          "BERT token output should pass: " + token_contract.error);
    Check(token_contract.sequence_length == 4 &&
              token_contract.class_count == 5,
          "BERT token output should surface [batch, seq, classes]");

    const auto wrong_rank =
        cyxwiz::ValidateBertEncoderRuntimeOutput(
            sequence_output,
            cyxwiz::BertEncoderTask::TokenClassification,
            2,
            4,
            5);
    Check(!wrong_rank.compatible,
          "BERT token output should reject rank-2 logits");
    Check(wrong_rank.error.find("rank 3") != std::string::npos,
          "BERT token output rank error should be clear");

    const auto wrong_classes =
        cyxwiz::ValidateBertEncoderRuntimeOutput(
            token_output,
            cyxwiz::BertEncoderTask::TokenClassification,
            2,
            4,
            6);
    Check(!wrong_classes.compatible,
          "BERT token output should reject class metadata mismatch");
    Check(wrong_classes.error.find("class count") != std::string::npos,
          "BERT class mismatch error should be clear");
}

} // namespace

int main(int argc, char** argv) {
    Check(argc == 1 || (argc == 3 && std::string(argv[1]) == "--dump-bert"),
          "usage: test_bert_encoder_contracts [--dump-bert trace.json]");
    TestBertSequenceClassificationGraphContract();
    TestBertTokenClassificationGraphContract();
    TestRegressionHeadsAreNoClassifier();
    TestBertGraphRejectsUnsupportedSegmentIds();
    TestBertTokenInputContract();
    TestBertRuntimeOutputContract();
    TestSavedSequenceClassifier(argc == 3 ? argv[2] : nullptr);

    std::cout << "BERT encoder contract test passed\n";
    return 0;
}
