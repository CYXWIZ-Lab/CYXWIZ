// Checks BERT sequence and token classifiers, training gradients, padding and optional ONNX inference.
#include "../src/core/arrow_dataset.h"
#include "../src/core/bert_encoder_contract.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include <arrow/api.h>
#include "../src/core/execution_device_preferences.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/model_builder.h"
#include "../src/core/provider_placement.h"
#include "../src/core/token_lengths.h"
#include "../src/gui/loaders/data_loader.h"
#include "example_graph_test_util.h"
#ifdef CYXWIZ_HAS_ONNX_EXPORT
#include "../src/core/model_exporter.h"
#include "../src/core/training_export_metadata.h"
#include <chrono>
#include <filesystem>
#include <onnx/onnx_pb.h>
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
#include <onnxruntime_cxx_api.h>
#endif
#endif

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

#ifdef CYXWIZ_HAS_ONNX_EXPORT
namespace cyxwiz {
// The focused target omits the tree runtime, as in the other export tests.
std::string ReadTreeModelArtifactType(const std::string&, std::string*) { return {}; }
}
#endif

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

void TestInferredTokenLengths() {
    using namespace cyxwiz;
    const int32_t ids[] = {7, 7, 7, 7, 1, 2, 7, 7, 1, 2, 3, 4};
    const auto lengths = SequenceLengthsFromTokenIds(Tensor({3, 4}, ids, DataType::Int32), 7);
    const auto* counts = lengths->Lengths().ReadData<int32_t>();
    Check(counts[0] == 1 && counts[1] == 2 && counts[2] == 4,
          "inferred lengths must match the batcher's one-step minimum for all-pad rows");

    const int32_t pairs[] = {7, 1, 7, 2, 1, 7, 2, 7};
    const auto tagged = SequenceLengthsFromTokenIds(Tensor({2, 2, 2}, pairs, DataType::Int32), 7);
    const auto* words = tagged->Lengths().ReadData<int32_t>();
    Check(words[0] == 1 && words[1] == 2, "infer lengths from words independently of POS tags");
}

nlohmann::json TensorValues(const cyxwiz::Tensor& tensor) {
    const auto* data = tensor.ReadData<float>();
    return {{"shape", tensor.Shape()}, {"values", std::vector<float>(data, data + tensor.NumElements())}};
}

#ifdef CYXWIZ_HAS_ONNX_EXPORT
// Run before the optimizer step so native, ONNX Runtime and the independent
// PyTorch trace all see exactly the same parameters.
std::vector<float> CheckBertOnnx(cyxwiz::IExecutableModel& model, const cyxwiz::TrainingConfiguration& config,
                                 [[maybe_unused]] const std::vector<int32_t>& ids,
                                 [[maybe_unused]] const cyxwiz::Tensor& logits, uint64_t parameters,
                                 [[maybe_unused]] nlohmann::json* token_trace,
                                 [[maybe_unused]] bool& matches) {
    using namespace cyxwiz;
    namespace fs = std::filesystem;
    const auto folder = fs::temp_directory_path() /
                        ("cyxwiz-bert-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Check(fs::create_directory(folder), "create ONNX BERT test directory");
    const auto path = folder / "sequence.onnx";
    ModelExporter writer;
    const auto input_contract = ModelExporter::DescribeOnnxInput(model);
    Check(input_contract.token_ids && input_contract.minimum_opset == 17 && input_contract.attention,
          "the GUI must identify the BERT input and encoder opset");
    auto options = TrainingExportMetadata(config);
    Check(options.trained_config && options.trained_config->input_shape == std::vector<int64_t>{8},
          "use the same input dimensions as the trained GUI export");
    options.format = ModelFormat::ONNX;
    options.dynamic_axes = {"input:0", "output:0"};
    std::string reason;
    const bool valid = writer.ValidateForExport(model, ModelFormat::ONNX, reason, options);
    Check(valid, "validate BERT ONNX: " + reason);
    const auto saved = writer.Export(model, nullptr, nullptr, "", path.string(), options);
    Check(saved.success && saved.num_parameters == parameters && saved.total_tensor_bytes == parameters * sizeof(float),
          "BERT export counts only the trained parameters: " + saved.error_message);
    onnx::ModelProto proto;
    std::ifstream file(path, std::ios::binary);
    Check(proto.ParseFromIstream(&file), "read BERT ONNX");
    file.close();
    const auto& graph = proto.graph();
    Check(graph.input_size() == 1 && graph.output_size() == 1, "BERT ONNX token and prediction endpoints");
    const auto& tokens = graph.input(0).type().tensor_type();
    const auto& output = graph.output(0).type().tensor_type();
    Check(tokens.elem_type() == onnx::TensorProto::INT32 && tokens.shape().dim_size() == 2 &&
              tokens.shape().dim(0).dim_param() == "batch_size" && tokens.shape().dim(1).dim_value() == 8 &&
              output.elem_type() == onnx::TensorProto::FLOAT && output.shape().dim_size() == 2 &&
              output.shape().dim(0).dim_param() == "batch_size" && output.shape().dim(1).dim_value() == 2,
          "BERT ONNX must accept Int32 [B,8] and return Float32 [B,2]");

    const auto reject = [&](const ExportOptions& bad, const std::string& expected) {
        Check(!writer.ValidateForExport(model, ModelFormat::ONNX, reason, bad) &&
                  reason.find(expected) != std::string::npos, "missing BERT diagnostic for " + expected + ": " + reason);
        const auto refused = writer.Export(model, nullptr, nullptr, "", path.string(), bad);
        Check(!refused.success && refused.error_message.find(expected) != std::string::npos,
              "a failed BERT validation must also fail export");
    };
    Check(options.token_pad_id == 0 && model.TokenPadId() == options.token_pad_id,
          "the trained token graph must keep its padding id");
    auto bad = options;
    bad.token_pad_id = 1;
    reject(bad, "padding metadata");
    bad = options;
    bad.sequence_length_readers = {false};
    reject(bad, "reader flags");
    bad = options;
    bad.onnx_opset_version = 16;
    reject(bad, "opset 17");
    bad = options;
    bad.trained_config->input_shape = {9};
    reject(bad, "max_sequence_length");
    bad.trained_config->input_shape = {8, 32};
    reject(bad, "Embedding");
    bad.trained_config->input_shape = {int64_t{1} << 31};
    reject(bad, "Embedding");
    std::ifstream after(path, std::ios::binary);
    onnx::ModelProto previous;
    Check(previous.ParseFromIstream(&after) && previous.SerializeAsString() == proto.SerializeAsString(),
          "refused export must preserve the previous ONNX file");
    after.close();

    std::vector<float> result;
#ifdef CYXWIZ_TEST_ONNX_RUNTIME
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cyxwiz-bert");
    Ort::SessionOptions cpu;
    cpu.SetIntraOpNumThreads(1);
    cpu.SetInterOpNumThreads(1);
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* names[] = {"input", "lengths"};
    const char* outputs[] = {"output"};
    auto run = [&](Ort::Session& session, std::vector<int32_t> data, size_t steps, const Tensor& expected,
                   std::vector<int64_t> lengths = {}) {
        const int64_t dims[] = {static_cast<int64_t>(data.size() / steps), static_cast<int64_t>(steps)};
        std::vector<Ort::Value> inputs;
        inputs.push_back(Ort::Value::CreateTensor<int32_t>(memory, data.data(), data.size(), dims, 2));
        if (!lengths.empty())
            inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory, lengths.data(), lengths.size(), dims, 1));
        auto out = session.Run(Ort::RunOptions{nullptr}, names, inputs.data(), inputs.size(), outputs, 1);
        const auto info = out.at(0).GetTensorTypeAndShapeInfo();
        std::vector<int64_t> expected_shape(expected.Shape().begin(), expected.Shape().end());
        expected_shape.front() = dims[0];
        Check(info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                  info.GetShape() == expected_shape, "BERT ONNX Runtime prediction shape");
        const auto* values = out[0].GetTensorData<float>();
        const auto* reference = expected.ReadData<float>();
        const size_t count = info.GetElementCount();
        Check(count <= expected.NumElements(), "BERT reference output size");
        for (size_t j = 0; j < count; ++j) {
            if (std::abs(values[j] - reference[j]) < 2e-5f) continue;
            // Finish writing the oracle trace so a discrepancy can be
            // attributed to the native model or to the exported graph.
            std::cerr << "BERT batch=" << dims[0] << " steps=" << steps << " outputs=" << count
                      << " token[2]=" << data.at(2) << " mismatch at " << j << " native=" << reference[j]
                      << " ONNX=" << values[j] << '\n';
            matches = false;
            break;
        }
        return std::vector<float>(values, values + count);
    };
    {
        Ort::Session session(env, path.c_str(), cpu);
        run(session, std::vector<int32_t>(ids.begin(), ids.begin() + 8), 8, logits);
        result = run(session, ids, 8, logits);
    }
    // The second saved graph reuses the encoder but classifies every
    // position. Share the exact embedding and encoder weights with the
    // sequence classifier so the independent oracle can check both heads.
    {
        const auto source = test::FindRepoRoot() / "examples/cyxgraph/task51_bert_encoder_contracts"
                                                   "/bert_token_classifier_contract.cyxgraph";
        std::vector<gui::MLNode> nodes;
        std::vector<gui::NodeLink> links;
        std::string error;
        if (!test::LoadExampleGraph(source, nodes, links, error)) Check(false, source.string() + ": " + error);
        const auto token_config = GraphCompiler{}.Compile(nodes, links, /*allow_unloaded_data=*/true);
        Check(token_config.is_valid, "BERT token classifier compile: " + token_config.error_message);
        auto token = BuildExecutableFromConfig(token_config);
        Check(token.ok(), "BERT token classifier build: " + token.error_message);
        auto weights = token.model->GetParameters();
        const auto shared = model.GetParameters();
        for (auto& [name, value] : weights) {
            if (auto source_weight = shared.find(name); source_weight != shared.end()) {
                Check(source_weight->second.Shape() == value.Shape(), "shared encoder shape mismatch");
                value = source_weight->second;
            } else {
                auto* data = value.MutableData<float>();
                for (size_t j = 0; j < value.NumElements(); ++j)
                    data[j] = static_cast<float>(static_cast<int>(j % 19) - 9) / 64.0f;
            }
        }
        token.model->SetParameters(weights);
        token.model->SetTraining(false);
        const auto native = token.model->Forward(Tensor({2, 8}, ids.data(), DataType::Int32));
        Check(native.Shape() == std::vector<size_t>{2, 8, 5}, "expect one five-class prediction per token");
        auto token_options = TrainingExportMetadata(token_config);
        token_options.format = ModelFormat::ONNX;
        const auto saved_token = writer.Export(*token.model, nullptr, nullptr, "", path.string(), token_options);
        Check(saved_token.success, "BERT token classifier ONNX export: " + saved_token.error_message);
        Ort::Session session(env, path.c_str(), cpu);
        run(session, std::vector<int32_t>(ids.begin(), ids.begin() + 8), 8, native);
        const auto scores = run(session, ids, 8, native);
        // A pad ends a row. A completely empty row retains the first
        // position as in SequenceLengthsFromTokenIds.
        const std::vector<int32_t> padded_ids{1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const auto padded_scores = token.model->Forward(Tensor({2, 8}, padded_ids.data(), DataType::Int32));
        const auto ort_padded = run(session, padded_ids, 8, padded_scores);
        if (token_trace) {
            *token_trace = {{"native", TensorValues(native)},
                            {"onnx", {{"shape", native.Shape()}, {"values", scores}}},
                            {"padded_ids", padded_ids},
                            {"padded_native", TensorValues(padded_scores)},
                            {"padded_onnx", {{"shape", padded_scores.Shape()}, {"values", ort_padded}}},
                            {"weight", TensorValues(weights.at("layer3.weight"))},
                            {"bias", TensorValues(weights.at("layer3.bias"))}};
        }
    }
    // Also cover pre-norm, explicit key lengths, nonzero padding id, out-of-range
    // tokens, negative selection and a dropout configuration in inference mode.
    auto stack = std::make_shared<SequentialModel>();
    stack->Add<EmbeddingModule>(12, 4, 1);
    stack->Add<PositionalEncodingModule>(4, 8);
    stack->Add<TransformerEncoderModule>(4, 2, 7, 0.25f, true);
    stack->Add<TensorShapeModule>(TensorShapeOp::IndexSelect, std::vector<size_t>{}, -2, std::vector<int>{-4});
    stack->Add<ReshapeModule>(std::vector<size_t>{4});
    stack->Add<LinearModule>(4, 2);
    SequentialExecutableModel padded(stack);
    padded.RouteSequenceLengths({{2, 0}});
    padded.SetTraining(false);
    const std::vector<int32_t> mixed{5, 1, 3, 8, 9, 4, 10, 2};
    const int32_t real[] = {2, 4};
    padded.SetSequenceLengths(std::make_shared<SequenceLengths>(Tensor({2}, real, DataType::Int32), 4));
    const auto native = padded.Forward(Tensor({2, 4}, mixed.data(), DataType::Int32));
    options = ExportOptions{};
    options.format = ModelFormat::ONNX;
    options.onnx_opset_version = 20;
    options.trained_config.emplace().input_shape = {4};
    const auto masked = writer.Export(padded, nullptr, nullptr, "", path.string(), options);
    Check(masked.success, "masked BERT ONNX export: " + masked.error_message);
    {
        Ort::Session session(env, path.c_str(), cpu);
        run(session, mixed, 4, native, {2, 4});
        auto perturbed = mixed;
        perturbed[2] = 10;
        perturbed[3] = 11;
        run(session, perturbed, 4, native, {2, 4});
        for (int invalid : {-1, 12}) {
            perturbed[0] = invalid;
            bool refused = false;
            try {
                run(session, perturbed, 4, native, {2, 4});
            } catch (const Ort::Exception&) {
                refused = true;
            }
            Check(refused, "ONNX must reject invalid token ids instead of wrapping them");
        }
    }
    if (matches) std::cout << "BERT ONNX Runtime parity passed for saved and padded encoders\n";
#endif
    fs::remove(path);
    fs::remove(folder);
    return result;
}
#endif

void TestPreparedSequenceTable(std::vector<gui::MLNode> nodes, std::vector<gui::NodeLink> links) {
    for (auto& n : nodes) {
        if (n.type != gui::NodeType::DataInput) continue;
        n.parameters["dataset_name"] = "prepared_bert";
        n.parameters["file_category"] = "tabular";
    }
    const auto compile = [&](bool reordered, bool floating) {
        arrow::Int64Builder ids;
        arrow::DoubleBuilder decimals;
        for (int i = 0; i < 40; ++i) {
            Check(ids.Append(i % 2).ok() && decimals.Append(i + 0.5).ok(), "Append prepared BERT row");
        }
        std::shared_ptr<arrow::Array> integers, fractions;
        Check(ids.Finish(&integers).ok() && decimals.Finish(&fractions).ok(), "Finish prepared BERT columns");
        arrow::FieldVector fields;
        arrow::ArrayVector columns;
        for (int i = 0; i < 8; ++i) {
            const auto& values = floating && i == 3 ? fractions : integers;
            fields.push_back(arrow::field("tok_" + std::to_string(i), values->type()));
            columns.push_back(values);
        }
        if (reordered) std::swap(fields[1], fields[2]);
        fields.push_back(arrow::field("label", arrow::int64()));
        columns.push_back(integers);
        auto table = arrow::Table::Make(arrow::schema(fields), columns);
        auto data = std::make_shared<cyxwiz::ArrowDataset>(table, "prepared_bert");
        auto hooks = cyxwiz::GetGraphCompilerDatasetHooks();
        auto registered = hooks;
        registered.is_dataset_registered = [](const std::string& name) { return name == "prepared_bert"; };
        cyxwiz::SetGraphCompilerDatasetHooks(std::move(registered));
        auto previous = cyxwiz::GetGraphDatasetCatalog();
        auto catalog = previous;
        catalog.arrow_dataset = [data](const std::string& name) { return name == "prepared_bert" ? data : nullptr; };
        cyxwiz::SetGraphDatasetCatalog(std::move(catalog));
        auto result = cyxwiz::GraphCompiler{}.Compile(nodes, links, /*allow_unloaded_data=*/false);
        cyxwiz::SetGraphDatasetCatalog(std::move(previous));
        cyxwiz::SetGraphCompilerDatasetHooks(std::move(hooks));
        return result;
    };
    const auto wide = compile(false, false);
    Check(wide.is_valid && !wide.sequence_batch.enabled && wide.token_padding && wide.token_padding->pad_id == 0,
          "BERT prepared table needs one class per row and padding lengths: " + wide.error_message);
    Check(!compile(true, false).is_valid, "Refuse reordered BERT steps");
    Check(!compile(false, true).is_valid, "Refuse fractional BERT steps before Float32 conversion");
    for (auto& n : nodes)
        if (n.type == gui::NodeType::Embedding) n.parameters["num_embeddings"] = "16777217";
    Check(!compile(false, false).is_valid, "Refuse BERT vocabulary beyond exact Float32 IDs");
    for (auto& n : nodes)
        if (n.type == gui::NodeType::Embedding) n.parameters["num_embeddings"] = "2147483648";
    Check(!compile(false, false).is_valid, "Report overflowing BERT vocabulary as a compiler error");
    for (auto& n : nodes)
        if (n.type == gui::NodeType::Embedding) n.parameters["num_embeddings"] = "128";
    const auto input = std::find_if(nodes.begin(), nodes.end(), [](const auto& n) {
        return n.type == gui::NodeType::DataInput;
    });
    Check(input != nodes.end(), "Starter needs a data input");
    auto edge = std::find_if(links.begin(), links.end(), [&](const auto& link) { return link.from_node == input->id; });
    Check(edge != links.end(), "Starter needs a connected data input");
    auto norm = Node(9901, gui::NodeType::Normalize, "Normalize",
                     {Pin(9902, gui::PinType::Dataset, "Data", true)},
                     {Pin(9903, gui::PinType::Dataset, "Data", false)});
    norm.parameters = {{"mean", "1"}, {"std", "1"}};
    const auto before = Link(9904, edge->from_node, edge->from_pin, norm.id, 9902);
    edge->from_node = norm.id;
    edge->from_pin = 9903;
    nodes.push_back(std::move(norm));
    links.push_back(before);
    Check(HasIssueText(compile(false, false), "normalize BERT token IDs"), "Refuse normalization of BERT IDs");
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
    Check(config.sequence_batch.tag_column.empty(), "The CLS label is a row target, never a tag column");
    TestPreparedSequenceTable(nodes, links);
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
#ifdef CYXWIZ_HAS_ONNX_EXPORT
    uint64_t parameter_count = 0;
    for (const auto& entry : params) parameter_count += entry.second.NumElements();
    bool matches = true;
    nlohmann::json token_trace;
    const auto onnx_logits = CheckBertOnnx(model, config, ids, logits, parameter_count,
                                          dump_path ? &token_trace : nullptr, matches);
#endif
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
#ifdef CYXWIZ_HAS_ONNX_EXPORT
        if (!onnx_logits.empty()) trace["onnx_logits"] = {{"shape", logits.Shape()}, {"values", onnx_logits}};
        if (!token_trace.is_null()) trace["token_classifier"] = std::move(token_trace);
#endif
        std::ofstream output(dump_path);
        output << trace;
        output.close();
        Check(output.good(), "could not write BERT numerical trace");
    }
#ifdef CYXWIZ_HAS_ONNX_EXPORT
    Check(matches, "BERT ONNX Runtime logits differ from native");
#endif
}

void TestSavedTokenColumns() {
    using T = gui::NodeType;
    const auto path = cyxwiz::test::FindRepoRoot() / "examples/cyxgraph/task51_bert_encoder_contracts"
                                                   "/bert_token_classifier_contract.cyxgraph";
    std::vector<gui::MLNode> nodes;
    std::vector<gui::NodeLink> links;
    std::string error;
    if (!cyxwiz::test::LoadExampleGraph(path, nodes, links, error)) Check(false, path.string() + ": " + error);
    const auto input = std::find_if(nodes.begin(), nodes.end(), [](const auto& n) { return n.type == T::DataInput; });
    const auto split = std::find_if(nodes.begin(), nodes.end(), [](const auto& n) { return n.type == T::DataSplit; });
    Check(input != nodes.end() && split != nodes.end(), "BERT token starter needs a source and a split");
    const auto compile = [&] { return cyxwiz::GraphCompiler{}.Compile(nodes, links, /*allow_unloaded_data=*/true); };
    const auto saved = compile();
    Check(saved.is_valid && saved.sequence_batch.enabled && saved.sequence_batch.token_column == "token_ids" &&
              saved.sequence_batch.tag_column == "tag_ids" && saved.sequence_batch.max_sequence_length == 8,
          "Saved BERT token classifier should read its aligned labels without requiring ner_tags: " + saved.error_message);
    split->parameters["label_column"] = "split_tags";
    Check(compile().sequence_batch.tag_column == "split_tags", "The connected split's label wins");
    input->parameters["tag_column"] = "explicit_tags";
    Check(compile().sequence_batch.tag_column == "explicit_tags", "Explicit tag mapping wins over table labels");
    input->parameters.erase("tag_column");
    input->parameters["causal_lm"] = "true";
    const auto causal = compile();
    Check(causal.sequence_batch.create_causal_lm_targets && causal.sequence_batch.tag_column.empty(),
          "Causal targets must not acquire a tag mapping");
    input->parameters.erase("causal_lm");
    for (auto& n : nodes) {
        n.name = "NER";
        n.parameters.erase("model_family");
        n.parameters.erase("bert_style");
    }
    const auto ner = compile();
    Check(ner.is_valid && ner.sequence_batch.enabled && ner.sequence_batch.tag_column.empty(),
          "An ordinary tagging graph keeps the default ner_tags column even with an encoder");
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
    TestSavedTokenColumns();
    TestBertTokenClassificationGraphContract();
    TestRegressionHeadsAreNoClassifier();
    TestBertGraphRejectsUnsupportedSegmentIds();
    TestBertTokenInputContract();
    TestBertRuntimeOutputContract();
    TestInferredTokenLengths();
    TestSavedSequenceClassifier(argc == 3 ? argv[2] : nullptr);

    std::cout << "BERT encoder contract test passed\n";
    return 0;
}
