#include "../src/core/graph_compiler.h"
#include "../src/core/backend_placement_capabilities.h"
#include "../src/core/execution_device_preferences.h"
#include "../src/core/execution_placement_plan.h"
#include "../src/core/provider_placement.h"
#include "../src/gui/loaders/data_loader.h"
#include "../../cyxwiz-backend/src/algorithms/arrayfire_backend_utils.h"
#include "../../cyxwiz-backend/src/core/device_enumeration_count.h"
#include "cross_attention_graph_test_util.h"
#include "cyxwiz/recurrent_cuda_placement.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mutex>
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
                 bool is_input,
                 bool required = true) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    pin.is_required = required;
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

bool HasWarningText(const cyxwiz::TrainingConfiguration& config,
                    const std::string& text) {
    for (const auto& issue : config.issues) {
        if (issue.level == cyxwiz::IssueLevel::Warning &&
            issue.message.find(text) != std::string::npos) {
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

cyxwiz::CompiledLayer TensorLayer(gui::NodeType type,
                                  int node_id,
                                  std::vector<size_t> input_shape,
                                  std::vector<size_t> output_shape) {
    cyxwiz::CompiledLayer layer;
    layer.type = type;
    layer.node_id = node_id;
    layer.input_shape = std::move(input_shape);
    layer.output_shape = std::move(output_shape);
    return layer;
}

cyxwiz::TrainingConfiguration CompileRecurrentGraph(gui::NodeType recurrent_type,
                                                    int hidden_size,
                                                    bool bidirectional) {
    auto data = Node(1,
                     gui::NodeType::DataInput,
                     "Data",
                     {},
                     {Pin(101, gui::PinType::Tensor, "Data", false),
                      Pin(102, gui::PinType::Labels, "Labels", false)});
    data.parameters["dataset_name"] = "placement_test_dataset";
    data.parameters["data_loaded"] = "true";
    data.parameters["file_category"] = "tabular";
    data.parameters["label_column"] = "label";
    data.parameters["shape"] = "[64]";

    auto loader = Node(2,
                       gui::NodeType::DataLoader,
                       "Loader",
                       {Pin(201, gui::PinType::Tensor, "Data", true),
                        Pin(202, gui::PinType::Labels, "Labels", true)},
                       {Pin(203, gui::PinType::Tensor, "Data", false),
                        Pin(204, gui::PinType::Labels, "Labels", false)});
    loader.parameters["batch_size"] = "64";
    loader.parameters["epochs"] = "1";

    auto embedding = Node(3,
                          gui::NodeType::Embedding,
                          "Embedding",
                          {Pin(301, gui::PinType::Tensor, "Indices", true)},
                          {Pin(302, gui::PinType::Tensor, "Embeddings", false)});
    embedding.parameters["num_embeddings"] = "1000";
    embedding.parameters["embedding_dim"] = "64";

    auto recurrent = Node(4,
                          recurrent_type,
                          recurrent_type == gui::NodeType::GRU
                              ? "GRU 32"
                              : (recurrent_type == gui::NodeType::RNN ? "RNN 32"
                                                                      : "LSTM 8"),
                          {Pin(401, gui::PinType::Tensor, "Input", true)},
                          {Pin(402, gui::PinType::Tensor, "Output", false),
                           Pin(403, gui::PinType::Tensor, "Hidden", false, false)});
    recurrent.parameters["input_size"] = "64";
    recurrent.parameters["hidden_size"] = std::to_string(hidden_size);
    recurrent.parameters["num_layers"] = "1";
    recurrent.parameters["bidirectional"] = bidirectional ? "true" : "false";
    recurrent.parameters["return_sequences"] = "false";

    auto dense = Node(5,
                      gui::NodeType::Dense,
                      "Classifier",
                      {Pin(501, gui::PinType::Tensor, "Input", true)},
                      {Pin(502, gui::PinType::Tensor, "Output", false)});
    dense.parameters["units"] = "2";

    auto loss = Node(6,
                     gui::NodeType::CrossEntropyLoss,
                     "Loss",
                     {Pin(601, gui::PinType::Tensor, "Predictions", true),
                      Pin(602, gui::PinType::Labels, "Targets", true)},
                     {Pin(603, gui::PinType::Loss, "Loss", false)});

    auto optimizer = Node(7,
                          gui::NodeType::Adam,
                          "Adam",
                          {Pin(701, gui::PinType::Loss, "Loss", true)},
                          {});

    std::vector<gui::MLNode> nodes = {
        data, loader, embedding, recurrent, dense, loss, optimizer,
    };
    std::vector<gui::NodeLink> links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 1, 102, 2, 202),
        Link(3, 2, 203, 3, 301),
        Link(4, 3, 302, 4, 401),
        Link(5, 4, 402, 5, 501),
        Link(6, 5, 502, 6, 601),
        Link(7, 2, 204, 6, 602),
        Link(8, 6, 603, 7, 701),
    };

    cyxwiz::GraphCompiler compiler;
    return compiler.Compile(nodes, links, true);
}

cyxwiz::TrainingConfiguration CompileUnclassifiedLayerGraph() {
    auto data = Node(1,
                     gui::NodeType::DataInput,
                     "Sequence Data",
                     {},
                     {Pin(101, gui::PinType::Tensor, "Data", false),
                      Pin(102, gui::PinType::Labels, "Labels", false)});
    data.parameters["dataset_name"] = "placement_test_dataset";
    data.parameters["data_loaded"] = "true";
    data.parameters["file_category"] = "tabular";
    data.parameters["label_column"] = "label";
    data.parameters["shape"] = "[8, 4]";

    auto time_distributed = Node(
        8,
        gui::NodeType::TimeDistributed,
        "Token Head",
        {Pin(801, gui::PinType::Tensor, "Input", true)},
        {Pin(802, gui::PinType::Tensor, "Output", false)});
    time_distributed.parameters["units"] = "2";

    auto loss = Node(6,
                     gui::NodeType::CrossEntropyLoss,
                     "Loss",
                     {Pin(601, gui::PinType::Tensor, "Predictions", true),
                      Pin(602, gui::PinType::Labels, "Targets", true)},
                     {Pin(603, gui::PinType::Loss, "Loss", false)});

    auto optimizer = Node(7,
                          gui::NodeType::Adam,
                          "Adam",
                          {Pin(701, gui::PinType::Loss, "Loss", true)},
                          {});

    std::vector<gui::MLNode> nodes = {
        data, time_distributed, loss, optimizer,
    };
    std::vector<gui::NodeLink> links = {
        Link(1, 1, 101, 8, 801),
        Link(2, 8, 802, 6, 601),
        Link(3, 1, 102, 6, 602),
        Link(4, 6, 603, 7, 701),
    };

    cyxwiz::GraphCompiler compiler;
    return compiler.Compile(nodes, links, true);
}

// tofix68 placement wiring: when a provider claims the exact tuple, the
// placement entry becomes provider-backed. Exercised with a stub provider
// bound to a deliberately absurd tuple so it can never collide with real
// compiles or the real provider in this process.
class StubSelectingProvider final : public cyxwiz::INeuralNetworkProvider {
public:
    const char* ProviderId() const override { return "cyxwiz.test-stub"; }
    cyxwiz::DeviceType Platform() const override {
        return cyxwiz::DeviceType::CUDA;
    }
    std::string Version() const override {
        return "cyxwiz.test-stub 9.9.9 / placement-wiring fixture";
    }
    cyxwiz::NeuralCapability QueryCapability(
        const cyxwiz::NeuralOpRequest& request) const override {
        // The fixture is Float64 (see the request below), which the REAL
        // provider refuses, so only the stub can claim it; the stub itself
        // ignores dtype.
        cyxwiz::NeuralCapability capability;
        capability.supported =
            request.op == cyxwiz::NeuralOp::LstmForward &&
            request.batch == 7777 && request.hidden == 7777 &&
            request.layers == 3;
        if (!capability.supported) {
            capability.detail = "stub supports only the fixture tuple";
        }
        return capability;
    }
    cyxwiz::NeuralResourceEstimate EstimateResources(
        const cyxwiz::NeuralOpRequest&) const override {
        return {};
    }
    cyxwiz::NeuralOpStatus Execute(const cyxwiz::NeuralOpRequest&,
                                   cyxwiz::NeuralOpBuffers&) override {
        return {};
    }
};

// Compile asks the providers about the selected route without enumerating
// devices: enumeration probes every ArrayFire backend (one crashes on
// activation on some machines), and Compile runs on the GUI thread, in NAS,
// model import and the server node's graph jobs. A saved physical device
// identity used to make every Compile enumerate.
void TestCompileNeverEnumeratesDevices() {
    {
        std::lock_guard<std::mutex> lock(cyxwiz::PendingExecutionDeviceSelectionMutex());
        cyxwiz::SavedExecutionDeviceSelectionSlot() =
            cyxwiz::PendingExecutionDeviceSelection{cyxwiz::DeviceType::CPU, 0, "test-physical-identity"};
    }
    const uint64_t before = cyxwiz::detail::DeviceEnumerationCount();
    const auto config = CompileRecurrentGraph(gui::NodeType::LSTM, 32, false);
    const uint64_t enumerated = cyxwiz::detail::DeviceEnumerationCount() - before;
    cyxwiz::ClearSavedExecutionDeviceSelection();
    Check(config.is_valid && config.backend_placements.size() == 3,
          "the LSTM graph compiles with its placements under a saved device identity");
    Check(enumerated == 0, "Compile enumerated the devices " + std::to_string(enumerated) + " times");
}

void TestNativeProviderSelectionPlacement() {
    cyxwiz::NeuralProviderRegistry::Instance().Register(
        std::make_shared<StubSelectingProvider>());

    cyxwiz::BackendPlacementEntry placement;
    placement.status = cyxwiz::BackendPlacementStatus::Cpu;
    placement.explanation = "base explanation.";

    cyxwiz::NeuralOpRequest request;
    request.target = {cyxwiz::DeviceType::CUDA, 0};
    request.dtype = cyxwiz::DataType::Float64;  // real provider refuses
    request.op = cyxwiz::NeuralOp::LstmForward;
    request.training = true;
    request.batch = 7777;
    request.seq = 4;
    request.input = 8;
    request.hidden = 7777;
    request.layers = 3;
    cyxwiz::ApplyProviderPlacement(placement, gui::NodeType::LSTM, request.target, {request});

    Check(placement.status == cyxwiz::BackendPlacementStatus::Gpu,
          "provider-supported tuple should place as gpu");
    Check(placement.reason_code ==
              cyxwiz::BackendPlacementReason::NativeProviderSelected,
          "provider-supported tuple should use the native_provider reason");
    Check(placement.expected_backend == "native provider cyxwiz.test-stub",
          "provider-supported tuple should name the selected provider");
    Check(placement.explanation.find("cyxwiz.test-stub 9.9.9") !=
              std::string::npos,
          "selection should record the provider version");

    // Device-keyed dispatch: the SAME tuple for a run the user pointed at
    // an OpenCL device must not select the CUDA stub (nor any CUDA
    // provider present in this process); placement stays on the portable
    // path and the explanation says why.
    cyxwiz::BackendPlacementEntry opencl_placement;
    opencl_placement.status = cyxwiz::BackendPlacementStatus::Cpu;
    opencl_placement.expected_backend = "CPU";
    opencl_placement.reason_code = "base_reason";
    opencl_placement.explanation = "base explanation.";
    auto opencl_request = request;
    opencl_request.target = {cyxwiz::DeviceType::OPENCL, 0};
    cyxwiz::ApplyProviderPlacement(opencl_placement, gui::NodeType::LSTM, opencl_request.target, {opencl_request});
    // The registry of record's expectation for the layer's family on each device family
    Check(placement.compute_family == "recurrent" && placement.expected_path == "cyxwiz.nvidia-cublas-cell" &&
              placement.expected_path_status == "shipped" && placement.planned_path == "cyxwiz.test-stub",
          "a recurrent layer on CUDA expects the NVIDIA provider (shipped) and records what it is placed on");
    Check(opencl_placement.compute_family == "recurrent" && opencl_placement.expected_path == "cyxwiz.opencl-cell" &&
              opencl_placement.expected_path_status == "experimental" && opencl_placement.planned_path == "arrayfire" &&
              !opencl_placement.path_reason.empty(),
          "on OpenCL it expects the OpenCL provider (experimental); off it, the entry says why: " +
              opencl_placement.path_reason);
    Check(opencl_placement.status == cyxwiz::BackendPlacementStatus::Cpu,
          "opencl-targeted run must not be placed on a cuda provider");
    Check(opencl_placement.reason_code == "base_reason",
          "opencl-targeted run must keep its portable placement reason");
    Check(opencl_placement.expected_backend == "CPU",
          "opencl-targeted run must keep its portable expected backend");
    // Either no tenant serves OpenCL (the OpenCL provider module is not
    // there: the note says why) or the OpenCL tenant is registered and
    // declines the fixture tuple itself; both are explained, and neither
    // selects the CUDA stub.
    Check(opencl_placement.explanation.find("No native provider serves the run's device (opencl") !=
                  std::string::npos ||
              opencl_placement.explanation.find(
                  "Native provider (cyxwiz.opencl-cell) declined") !=
                  std::string::npos,
          "mismatch must be explained, not silent");
}

// The placement asks what the layer asks (PyTorch's dropout rules): a
// stacked unidirectional layer with dropout trains on ArrayFire (no request);
// one level, no dropout or a bidirectional layer (its children are single
// levels, the dropout sits between them) ask as before.
void TestRecurrentDropoutPlacement() {
    cyxwiz::TrainingConfiguration config;
    config.batch_size = 4;
    cyxwiz::CompiledLayer lstm;
    lstm.type = gui::NodeType::LSTM;
    lstm.input_shape = {6, 4};
    lstm.parameters = {{"hidden_size", "3"}, {"num_layers", "2"}, {"dropout", "0.3"}};
    config.layers = {lstm};
    const cyxwiz::NeuralDeviceTarget target{cyxwiz::DeviceType::CUDA, 0};
    Check(cyxwiz::ProviderRequestsForLayer(config, 0, target).empty(),
          "a stacked LSTM with dropout asks no provider (ArrayFire drops between its levels)");
    config.layers[0].parameters["dropout"] = "0";
    Check(cyxwiz::ProviderRequestsForLayer(config, 0, target).size() == 2,
          "a stacked LSTM without dropout asks for its forward and backward");
    config.layers[0].parameters["dropout"] = "0.3";
    config.layers[0].parameters["num_layers"] = "1";
    Check(cyxwiz::ProviderRequestsForLayer(config, 0, target).size() == 2,
          "one LSTM level with dropout asks as before (nothing to drop)");
    config.layers[0].parameters["num_layers"] = "2";
    config.layers[0].parameters["bidirectional"] = "true";
    Check(cyxwiz::ProviderRequestsForLayer(config, 0, target).size() == 4,
          "a bidirectional stacked LSTM with dropout asks for its single-level children");
    config.layers[0].type = gui::NodeType::GRU;
    config.layers[0].parameters["bidirectional"] = "false";
    Check(cyxwiz::ProviderRequestsForLayer(config, 0, target).empty(), "a stacked GRU with dropout asks no provider");
    config.layers[0].type = gui::NodeType::RNN;
    Check(cyxwiz::ProviderRequestsForLayer(config, 0, target).empty(), "a stacked RNN with dropout asks no provider");
}

// A layer that reads a padded batch's lengths runs on ArrayFire (the
// providers run whole sequences), so the placement asks no provider for it;
// the same layer without lengths, or after the time axis ends, asks as before
// (TOFIX242 2.5f, Q24).
void TestSequenceLengthPlacement() {
    cyxwiz::TrainingConfiguration config;
    config.batch_size = 4;
    cyxwiz::CompiledLayer embedding;
    embedding.type = gui::NodeType::Embedding;
    cyxwiz::CompiledLayer lstm;
    lstm.type = gui::NodeType::LSTM;
    lstm.input_shape = {6, 4};
    lstm.parameters = {{"hidden_size", "3"}, {"num_layers", "1"}, {"return_sequences", "false"}};
    config.layers = {embedding, lstm, lstm};
    const cyxwiz::NeuralDeviceTarget target{cyxwiz::DeviceType::CUDA, 0};
    Check(cyxwiz::ProviderRequestsForLayer(config, 1, target).size() == 2,
          "an LSTM on rows without lengths asks for its forward and backward");
    config.sequence_batch.enabled = true;
    Check(cyxwiz::ProviderRequestsForLayer(config, 1, target).empty(),
          "an LSTM reading token sequences' lengths asks no provider");
    const auto reads = cyxwiz::LayersReadingSequenceLengths(config);
    cyxwiz::BackendPlacementEntry placement;
    cyxwiz::ApplyProviderPlacement(placement, lstm.type, target,
                                    cyxwiz::ProviderRequestsForLayer(config, 1, target, reads[1]), true, reads[1]);
    Check(placement.planned_path == "arrayfire" && placement.expected_path != placement.planned_path &&
              placement.path_detail.find("sequence length") != std::string::npos,
          "the CUDA report explains padded recurrence without changing the expected path");
    cyxwiz::ApplyProviderPlacement(placement, lstm.type, target, {}, true, false);
    Check(placement.path_detail.empty(), "unrelated provider decisions do not inherit the padding explanation");
    Check(cyxwiz::ProviderRequestsForLayer(config, 2, target).size() == 2,
          "an LSTM after the last step (the time axis ended) reads no lengths and asks as before");
    config.sequence_batch.enabled = false;
    config.token_padding = cyxwiz::TokenPadding{0};
    Check(cyxwiz::ProviderRequestsForLayer(config, 1, target).empty(),
          "an LSTM reading a Text Tokenizer table's lengths asks no provider");

    // Attention over padded keys asks for the fused kernels with the keys'
    // lengths (TOFIX242 2.5h); a causal one reads no lengths and asks as
    // before (2.5g, Q26).
    cyxwiz::CompiledLayer attention;
    attention.type = gui::NodeType::MultiHeadAttention;
    attention.input_shape = {6, 8};
    attention.parameters = {{"embed_dim", "8"}, {"num_heads", "2"}, {"dropout", "0.0"}};
    config.layers = {embedding, attention};
    config.token_padding.reset();
    Check(cyxwiz::ProviderRequestsForLayer(config, 1, target).size() == 2,
          "a Multi-Head Attention on rows without lengths asks for its fused forward and backward");
    Check(!cyxwiz::ProviderRequestsForLayer(config, 1, target).front().key_lengths,
          "a Multi-Head Attention on rows without lengths passes no key lengths");
    config.token_padding = cyxwiz::TokenPadding{0};
    const auto padded = cyxwiz::ProviderRequestsForLayer(config, 1, target);
    Check(padded.size() == 2 && padded[0].key_lengths && padded[1].key_lengths,
          "a Multi-Head Attention over padded keys asks for its fused forward and backward with the keys' lengths");
    config.layers[1].parameters["causal"] = "true";
    const auto causal = cyxwiz::ProviderRequestsForLayer(config, 1, target);
    Check(causal.size() == 2 && !causal[0].key_lengths,
          "a causal Multi-Head Attention reads no lengths and asks as before");

    auto& encoder = config.layers[1];
    encoder.type = gui::NodeType::TransformerEncoder;
    encoder.parameters = {{"d_model", "8"}, {"nhead", "2"}, {"dropout", "0.125"}, {"ffn_dropout", "0.25"}};
    const auto requests = cyxwiz::ProviderRequestsForLayer(config, 1, target);
    Check(requests.size() == 2 && requests[0].op == cyxwiz::NeuralOp::AttentionForward &&
              requests[1].op == cyxwiz::NeuralOp::AttentionBackward,
          "the encoder requests both training attention passes");
    for (const auto& request : requests)
        Check(request.training && request.device_resident && request.batch == 4 && request.seq == 6 &&
                  request.kv_seq == 6 && request.heads == 2 && request.kv_heads == 2 && request.head_dim == 4 &&
                  !request.causal && request.key_lengths && request.attention_dropout == 0.125f,
              "the padded encoder uses its attention dropout and passes each row's lengths");
    cyxwiz::ApplyProviderPlacement(placement, encoder.type, target, requests);
    Check(placement.compute_family == "fused_attention" && placement.planned_path == "arrayfire" &&
              placement.expected_path == "cyxwiz.nvidia-cublas-cell",
          "a disabled provider leaves encoder attention on ArrayFire and preserves the expected path");
}

void TestCrossAttentionPlacement() {
    // Separate Key and Value pins, wired before Query. Only Query has two steps.
    auto graph = cyxwiz::test::cross_attention_graph::CrossAttentionGraph({10, 8}, {2, 4}, 8, 2, 3, true);
    for (auto& node : graph.nodes)
        if (node.type == gui::NodeType::CrossAttention) node.parameters["dropout"] = "0.25";
    cyxwiz::GraphCompiler compiler;
    auto config = compiler.Compile(graph.nodes, graph.links, true);
    Check(config.is_valid, "the split Cross Attention graph should compile: " + config.error_message);
    const auto layer = std::find_if(config.layers.begin(), config.layers.end(),
                                    [](const auto& l) { return l.type == gui::NodeType::CrossAttention; });
    Check(layer != config.layers.end(), "the compiler kept the Cross Attention layer");
    const size_t index = static_cast<size_t>(layer - config.layers.begin());
    const auto* placed = FindPlacement(config, layer->node_id);
    Check(placed && placed->compute_family == "fused_attention" && placed->planned_path == "arrayfire" &&
              placed->reason_code == cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
          "the compiler retains Cross Attention's ArrayFire path while providers are disabled");
    const cyxwiz::NeuralDeviceTarget target{cyxwiz::DeviceType::CUDA, 0};
    const auto requests = cyxwiz::ProviderRequestsForLayer(config, index, target);
    Check(cyxwiz::LayerProviderShapesKnown(config, index) && requests.size() == 2 &&
              requests[0].op == cyxwiz::NeuralOp::AttentionForward &&
              requests[1].op == cyxwiz::NeuralOp::AttentionBackward,
          "the Cross Attention training passes have known input shapes");
    for (const auto& request : requests)
        Check(request.training && request.device_resident && request.seq == 2 && request.kv_seq == 4 &&
                  request.heads == 2 && request.kv_heads == 2 && request.head_dim == 4 &&
                  !request.causal && !request.key_lengths && request.attention_dropout == 0.25f,
              "Cross Attention uses the length of the Key pin independently of the Query pin");

    // Without the pin shapes a preflight cannot assume the keys match the queries.
    config.output_pin_shapes.clear();
    const auto unresolved = cyxwiz::ProviderRequestsForLayer(config, index, target);
    const bool known = cyxwiz::LayerProviderShapesKnown(config, index);
    Check(!known && unresolved.empty(), "an unknown key length defers the provider request");
    cyxwiz::BackendPlacementEntry pending;
    cyxwiz::ApplyProviderPlacement(pending, layer->type, target, unresolved, known);
    Check(pending.compute_family == "fused_attention" && pending.planned_path.empty(),
          "the provider choice stays open until Cross Attention receives the key shape");
}

// Which provider takes a padded Multi-Head Attention (TOFIX242 2.5h, Q25 as
// amended): the CUDA and OpenCL fused kernels take the keys' lengths; the
// oneAPI kernel declines them, so the layer stays on ArrayFire's masked path
// and the placement says why. Each target is checked where its provider is
// registered.
void TestKeyLengthProviders() {
    cyxwiz::TrainingConfiguration config;
    config.batch_size = 4;
    config.token_padding = cyxwiz::TokenPadding{0};
    cyxwiz::CompiledLayer embedding;
    embedding.type = gui::NodeType::Embedding;
    cyxwiz::CompiledLayer attention;
    attention.type = gui::NodeType::MultiHeadAttention;
    attention.input_shape = {6, 8};
    attention.parameters = {{"embed_dim", "8"}, {"num_heads", "2"}, {"dropout", "0.0"}};
    config.layers = {embedding, attention};
    auto& registry = cyxwiz::NeuralProviderRegistry::Instance();
    for (const auto platform : {cyxwiz::DeviceType::CUDA, cyxwiz::DeviceType::OPENCL, cyxwiz::DeviceType::ONEAPI}) {
        const cyxwiz::NeuralDeviceTarget target{platform, 0};
        const std::string name = cyxwiz::NeuralDevicePlatformName(platform);
        if (registry.ListServing(target).empty()) {
            std::cout << "no " << name << " provider registered: padded attention placement not checked there" << std::endl;
            continue;
        }
        const auto selection = cyxwiz::SelectLayerProvider(cyxwiz::ProviderRequestsForLayer(config, 1, target));
        if (platform == cyxwiz::DeviceType::ONEAPI) {
            Check(!selection.provider && selection.note.find("key lengths") != std::string::npos,
                  "the oneAPI provider declines padded keys and the placement says so (" + selection.note + ")");
        } else {
            Check(selection.provider != nullptr,
                  "the " + name + " provider runs a padded Multi-Head Attention (" + selection.note + ")");
        }
    }
}

} // namespace

int main() {
    // The legacy AF/CPU placement-policy sections below run with the
    // neural providers hidden — a real provider now truthfully claims
    // supported LSTM training tuples (tofix68 P2), which would rewrite
    // the placements these sections assert. Provider-selection behavior
    // is tested explicitly at the end with the seam lifted.
    cyxwiz::SetNeuralProvidersDisabledForTesting(true);
    Check(cyxwiz::ClassifyArrayFireBackendFallbackReason(
              "Formal parameter space overflowed") ==
              cyxwiz::BackendFallbackReason::CudaJitParamOverflow,
          "fallback classifier should preserve CUDA formal-parameter overflow");
    Check(cyxwiz::ClassifyArrayFireBackendFallbackReason(
              "CUDA_ERROR_MEMORY_ALLOCATION: out of memory") ==
              cyxwiz::BackendFallbackReason::GpuOutOfMemory,
          "fallback classifier should detect GPU out-of-memory");
    Check(cyxwiz::ClassifyArrayFireBackendFallbackReason(
              "unsupported dtype for this ArrayFire kernel") ==
              cyxwiz::BackendFallbackReason::UnsupportedDtype,
          "fallback classifier should detect unsupported dtype");
    Check(cyxwiz::ClassifyArrayFireBackendFallbackReason(
              "invalid dimension / shape not supported") ==
              cyxwiz::BackendFallbackReason::UnsupportedShape,
          "fallback classifier should detect unsupported shape");
    Check(cyxwiz::ClassifyArrayFireBackendFallbackReason(
              "NVRTC compile timeout while building generated kernel") ==
              cyxwiz::BackendFallbackReason::BackendCompileTimeout,
          "fallback classifier should detect backend compile timeout");
    Check(cyxwiz::ClassifyArrayFireBackendFallbackReason(
              "NVRTC compilation failed") ==
              cyxwiz::BackendFallbackReason::ArrayFireJitCompileFailure,
          "fallback classifier should detect generic JIT compile failures");
    Check(cyxwiz::ClassifyArrayFireBackendFallbackReason(
              "driver returned an unexpected backend error") ==
              cyxwiz::BackendFallbackReason::BackendInternalError,
          "fallback classifier should classify unknown backend errors");
    // Model layers run on ArrayFire only (TOFIX140): no CPU fallback.
    auto embedding_layer = TensorLayer(
        gui::NodeType::Embedding, 30, {16}, {16, 32});
    embedding_layer.parameters["num_embeddings"] = "500";
    embedding_layer.parameters["embedding_dim"] = "32";
    for (const auto& layer : {embedding_layer, TensorLayer(gui::NodeType::ReLU, 31, {4, 8}, {4, 8})}) {
        const auto placement = cyxwiz::backend_placement::BuildArrayFireTensorPlacement(layer);
        Check(placement.status == cyxwiz::BackendPlacementStatus::Gpu &&
                  placement.fallback_backend == "none" &&
                  placement.reason_code == cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
              "a model layer is placed on ArrayFire with no CPU fallback");
    }

    Check(cyxwiz::backend_placement::IsKnownArrayFireTensorLayer(
              gui::NodeType::Embedding),
          "Embedding should be classified as ArrayFire tensor-capable");
    Check(!cyxwiz::backend_placement::IsKnownArrayFireTensorLayer(
              gui::NodeType::TimeDistributed),
          "TimeDistributed should not be classified as direct ArrayFire tensor-capable");
    Check(cyxwiz::backend_placement::IsRecurrentLayer(gui::NodeType::GRU),
          "GRU should be classified as recurrent placement layer");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::Embedding).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "Embedding capability kind should be ArrayFireTensor");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::GRU).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::Recurrent,
          "GRU capability kind should be Recurrent");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::LayerNorm).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "LayerNorm runs on ArrayFire only: ArrayFireTensor");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::MultiHeadAttention).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "MultiHeadAttention retains an ArrayFire tensor path");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::CrossAttention).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "CrossAttention retains an ArrayFire tensor path");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::TransformerEncoder).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "TransformerEncoder retains an ArrayFire tensor path");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::TransformerDecoder).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "TransformerDecoder retains an ArrayFire tensor path");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::PositionalEncoding).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "PositionalEncoding runs on ArrayFire only: ArrayFireTensor");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::Dropout).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "Dropout capability kind should remain ArrayFireTensor");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::BatchNorm).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "BatchNorm capability kind should remain ArrayFireTensor");
    cyxwiz::CompiledLayer supported_decoder;
    supported_decoder.type = gui::NodeType::TransformerDecoder;
    supported_decoder.name = "Supported Causal Decoder";
    supported_decoder.input_shape = {256, 128};
    supported_decoder.output_shape = {256, 128};
    supported_decoder.parameters["dropout"] = "0";
    Check(cyxwiz::backend_placement::ClassifyLayer(supported_decoder).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "TransformerDecoder dropout=0 sequence path should be classified as ArrayFireTensor");
    auto supported_decoder_placement =
        cyxwiz::backend_placement::BuildArrayFireTensorPlacement(
            supported_decoder);
    Check(supported_decoder_placement.reason_code ==
              cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
          "supported TransformerDecoder placement should be ArrayFire-capable");
    cyxwiz::CompiledLayer dropout_decoder = supported_decoder;
    dropout_decoder.name = "Dropout Decoder";
    dropout_decoder.parameters["dropout"] = "0.1";
    Check(cyxwiz::backend_placement::ClassifyLayer(dropout_decoder).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "TransformerDecoder dropout>0 sequence path should be classified as ArrayFireTensor after residency proof");
    auto dropout_decoder_placement =
        cyxwiz::backend_placement::BuildArrayFireTensorPlacement(
            dropout_decoder);
    Check(dropout_decoder_placement.reason_code ==
              cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
          "TransformerDecoder dropout placement should be ArrayFire-capable");
    dropout_decoder.parameters["ffn_dropout"] = "0.25";
    Check(cyxwiz::backend_placement::ClassifyLayer(dropout_decoder).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "TransformerDecoder attention and FFN dropout path should be ArrayFireTensor");
    cyxwiz::CompiledLayer supported_encoder = supported_decoder;
    supported_encoder.type = gui::NodeType::TransformerEncoder;
    supported_encoder.name = "Supported Encoder";
    supported_encoder.parameters["dropout"] = "0.1";
    supported_encoder.parameters["ffn_dropout"] = "0.25";
    Check(cyxwiz::backend_placement::ClassifyLayer(supported_encoder).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "TransformerEncoder dropout sequence path should be classified as ArrayFireTensor");
    cyxwiz::CompiledLayer supported_attention = supported_decoder;
    supported_attention.type = gui::NodeType::MultiHeadAttention;
    supported_attention.name = "Supported Attention";
    supported_attention.parameters["dropout"] = "0.25";
    Check(cyxwiz::backend_placement::ClassifyLayer(supported_attention).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::ArrayFireTensor,
          "MultiHeadAttention dropout sequence path should be classified as ArrayFireTensor");
    Check(cyxwiz::backend_placement::ClassifyLayer(
              gui::NodeType::TimeDistributed).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::TimeDistributedSequenceWrapper,
          "TimeDistributed capability kind should be an explicit sequence wrapper");

    auto gru_config = CompileRecurrentGraph(gui::NodeType::GRU, 32, false);
    Check(gru_config.is_valid, "GRU placement graph should compile");
    Check(!gru_config.compiler_placement_fingerprint.empty(),
          "compiler should produce a placement capability fingerprint");
    Check(gru_config.compiler_placement_fingerprint ==
              cyxwiz::FingerprintPlacementEntries(
                  gru_config.backend_placements),
          "compiler placement fingerprint should match its emitted entries");
    Check(gru_config.backend_placements.size() == 3,
          "GRU graph should produce placement entries for Embedding, GRU, Dense");
    const auto gru_summary = gru_config.SummarizeBackendPlacements();
    Check(gru_summary.total == 3, "GRU placement summary should count all entries");
    Check(gru_summary.gpu == 3, "GRU placement summary should count every layer as device");
    Check(gru_summary.cpu == 0, "GRU placement summary should have no CPU entries");
    Check(gru_summary.unknown == 0, "GRU placement summary should have no unknown entries");

    // The simple RNN is a recurrent device layer like LSTM / GRU (TOFIX140):
    // provider op or ArrayFire per-timestep plan, never a CPU reference.
    auto rnn_config = CompileRecurrentGraph(gui::NodeType::RNN, 32, false);
    Check(rnn_config.is_valid, "RNN placement graph should compile");
    Check(rnn_config.backend_placements.size() == 3,
          "RNN graph should produce placement entries for Embedding, RNN, Dense");
    const auto* rnn_placement = FindPlacement(rnn_config, 4);
    Check(rnn_placement != nullptr, "RNN placement entry should reference node 4");
    Check(rnn_placement->node_type == "RNN", "RNN placement should name the layer");
    Check(rnn_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "RNN should be placed on the device");
    Check(cyxwiz::backend_placement::ClassifyLayer(gui::NodeType::RNN).kind ==
              cyxwiz::backend_placement::LayerCapabilityKind::Recurrent,
          "RNN should be classified as a recurrent layer");
    Check(rnn_placement->explanation.find(cyxwiz::RecurrentStagedArrayFirePlanName) !=
              std::string::npos,
          "RNN placement should name the staged ArrayFire plan");
    Check(rnn_placement->declared_execution_mode ==
              cyxwiz::GpuExecutionModeName(cyxwiz::DeclaredGpuExecutionMode(
                  cyxwiz::GpuOperationFamily::Recurrent)),
          "RNN should declare the recurrent family execution mode");
    const auto rnn_summary = rnn_config.SummarizeBackendPlacements();
    Check(rnn_summary.cpu == 0 && rnn_summary.gpu == 3 && rnn_summary.unknown == 0,
          "RNN placement summary should count every layer as device");

    auto rnn_bidirectional_config =
        CompileRecurrentGraph(gui::NodeType::RNN, 32, true);
    Check(rnn_bidirectional_config.is_valid,
          "bidirectional RNN compiles");
    const auto* rnn_bi_placement = FindPlacement(rnn_bidirectional_config, 4);
    Check(rnn_bi_placement != nullptr &&
              rnn_bi_placement->explanation.find("split forward/reverse") !=
                  std::string::npos,
          "bidirectional RNN placement should disclose the per-branch provider verdict");

    cyxwiz::ExecutionDeviceContext cpu_context;
    cpu_context.requested_backend = "arrayfire_cpu";
    cpu_context.effective_backend = "arrayfire_cpu";
    cpu_context.device_name = "Contract CPU";
    cpu_context.valid = true;
    cpu_context.execution_policy =
        cyxwiz::ExecutionPolicy::Strict;
    const auto gru_cpu_plan =
        cyxwiz::BuildExecutionPlacementPlan(gru_config, cpu_context);
    const auto gru_cpu_plan_repeat =
        cyxwiz::BuildExecutionPlacementPlan(gru_config, cpu_context);
    Check(gru_cpu_plan.fingerprint == gru_cpu_plan_repeat.fingerprint,
          "context-resolved placement fingerprint should be deterministic");
    Check(gru_cpu_plan.compiler_fingerprint ==
              gru_config.compiler_placement_fingerprint,
          "executable plan should retain the compiler capability identity");
    Check(gru_cpu_plan.StrictBlockerSummary().find("GRU") ==
              std::string::npos,
          "strict preflight should accept the device GRU stage: " +
              gru_cpu_plan.StrictBlockerSummary());

    cyxwiz::TrainingConfiguration dense_config;
    cyxwiz::CompiledLayer dense_layer;
    dense_layer.node_id = 50;
    dense_layer.name = "DenseContract";
    dense_layer.type = gui::NodeType::Dense;
    dense_layer.input_shape = {8};
    dense_layer.output_shape = {2};
    dense_layer.units = 2;
    dense_config.layers.push_back(dense_layer);
    cyxwiz::BackendPlacementEntry dense_capability;
    dense_capability.node_id = dense_layer.node_id;
    dense_capability.node_name = dense_layer.name;
    dense_capability.node_type = "Dense";
    dense_capability.status = cyxwiz::BackendPlacementStatus::Gpu;
    dense_capability.reason_code =
        cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable;
    dense_config.backend_placements.push_back(dense_capability);
    dense_config.compiler_placement_fingerprint =
        cyxwiz::FingerprintPlacementEntries(dense_config.backend_placements);

    const auto dense_cpu_plan =
        cyxwiz::BuildExecutionPlacementPlan(dense_config, cpu_context);
    Check(dense_cpu_plan.IsExecutable(),
          "known dense loss/metric/optimizer stages should pass executable preflight");
    Check(dense_cpu_plan.IsStrictlyExecutable(),
          "ArrayFire CPU dense plan should not be classified as native CPU fallback");
    {
        // A branched graph's Add is a graph-runtime op on the active ArrayFire
        // backend: Strict accepts it on the CPU (it blocked every branched graph).
        auto branched_config = dense_config;
        cyxwiz::BackendPlacementEntry add;
        add.node_id = 51;
        add.node_name = "Add";
        add.node_type = "Add";
        add.status = cyxwiz::BackendPlacementStatus::Gpu;
        add.reason_code = cyxwiz::BackendPlacementReason::GraphRuntimeArrayFire;
        branched_config.backend_placements.push_back(add);
        const auto branched_plan = cyxwiz::BuildExecutionPlacementPlan(branched_config, cpu_context);
        Check(branched_plan.IsExecutable() && branched_plan.IsStrictlyExecutable(),
              "a graph-runtime Add runs on the bound ArrayFire CPU under Strict: " +
                  branched_plan.StrictBlockerSummary());
    }
    size_t dense_forward_entries = 0;
    bool saw_gradient_accumulation = false;
    bool saw_gradient_averaging = false;
    bool saw_optimizer_state = false;
    bool saw_optimizer_update = false;
    for (const auto& entry : dense_cpu_plan.entries) {
        Check(entry.fallback_backend.empty(),
              "executable plan entries must not predict an unobserved fallback");
        if (entry.node_id == dense_layer.node_id) {
            ++dense_forward_entries;
            Check(entry.node_type == "ModelForward.Dense",
                  "resolved dense entry should carry its executable stage name");
            Check(entry.expected_backend == "arrayfire_cpu",
                  "resolved dense entry should bind ArrayFire CPU exactly");
            Check(entry.status == cyxwiz::ExecutionPlacementStatus::ArrayFire,
                  "ArrayFire CPU should use the ArrayFire execution status");
        }
        saw_gradient_accumulation = saw_gradient_accumulation ||
            entry.node_type == "GradientTransform.Accumulate";
        saw_gradient_averaging = saw_gradient_averaging ||
            entry.node_type == "GradientTransform.Average";
        saw_optimizer_state = saw_optimizer_state ||
            entry.node_type == "OptimizerState.Adam";
        saw_optimizer_update = saw_optimizer_update ||
            entry.node_type == "OptimizerUpdate.Adam";
    }
    Check(dense_forward_entries == 1,
          "executable plan should not duplicate compiler and runtime Dense entries");
    Check(saw_gradient_accumulation,
          "executable plan should declare gradient accumulation");
    Check(saw_gradient_averaging,
          "executable plan should declare gradient averaging");
    Check(saw_optimizer_state,
          "executable plan should declare optimizer state placement");
    Check(saw_optimizer_update,
          "executable plan should declare optimizer update placement");
    {
        // A plain Adam's update is the joint Adam family (every tensor in one
        // launch where a provider takes it); the CPU has no provider for it,
        // so ArrayFire is both its expected and its planned path. Every other
        // optimizer's update is the optimizer family.
        const auto update_of = [](const cyxwiz::ExecutionPlacementPlan& plan) {
            const cyxwiz::BackendPlacementEntry* found = nullptr;
            for (const auto& entry : plan.entries)
                if (entry.node_name == "optimizer_update") found = &entry;
            return found;
        };
        const auto* adam_update = update_of(dense_cpu_plan);
        Check(adam_update && adam_update->compute_family == "joint_adam" &&
                  adam_update->expected_path == "arrayfire" && adam_update->planned_path == "arrayfire",
              "a plain Adam's update is the joint Adam family, on ArrayFire on the CPU: " +
                  (adam_update ? adam_update->compute_family + " " + adam_update->planned_path : std::string("none")));
        auto sgd_config = dense_config;
        sgd_config.optimizer_type = gui::NodeType::SGD;
        const auto sgd_plan = cyxwiz::BuildExecutionPlacementPlan(sgd_config, cpu_context);
        const auto* sgd_update = update_of(sgd_plan);
        Check(sgd_update && sgd_update->compute_family == "optimizer" && sgd_update->planned_path == "arrayfire" &&
                  sgd_plan.IsStrictlyExecutable(),
              "another optimizer's update stays the optimizer family, on ArrayFire");
    }

    // SoftDice / Tversky / Jaccard run on ArrayFire only (58a94b3c): strict runs allow them.
    for (const auto loss : {gui::NodeType::SoftDiceLoss, gui::NodeType::TverskyLoss, gui::NodeType::JaccardLoss}) {
        auto overlap_loss_config = dense_config;
        overlap_loss_config.loss_type = loss;
        const auto overlap_loss_plan =
            cyxwiz::BuildExecutionPlacementPlan(overlap_loss_config, cpu_context);
        Check(overlap_loss_plan.IsExecutable() && overlap_loss_plan.IsStrictlyExecutable(),
              "overlap losses run on ArrayFire and pass strict placement");
    }

    auto sequence_metrics_config = dense_config;
    sequence_metrics_config.sequence_batch.enabled = true;
    sequence_metrics_config.target.value_kind =
        cyxwiz::TargetValueKind::TokenIds;
    const auto sequence_metrics_plan =
        cyxwiz::BuildExecutionPlacementPlan(
            sequence_metrics_config, cpu_context);
    // Sequence metrics run on the device (TOFIX140 F3), so strict runs pass.
    Check(sequence_metrics_plan.IsExecutable() && sequence_metrics_plan.IsStrictlyExecutable(),
          "sequence metrics run on ArrayFire and pass strict placement");
    bool saw_sequence_metrics = false;
    for (const auto& entry : sequence_metrics_plan.entries) {
        if (entry.node_type != "Metrics.SequenceTokenAccuracy") {
            continue;
        }
        saw_sequence_metrics = true;
        Check(entry.status == cyxwiz::ExecutionPlacementStatus::ArrayFire &&
                  entry.reason_code == "metrics_arrayfire_scalar_reduction",
              "sequence token metrics are declared on the ArrayFire device");
    }
    Check(saw_sequence_metrics,
          "sequence plan should include the token-accuracy metric stage");

    auto unsupported_config = dense_config;
    unsupported_config.loss_type = gui::NodeType::Output;
    unsupported_config.optimizer_type = gui::NodeType::Output;
    const auto unsupported_plan =
        cyxwiz::BuildExecutionPlacementPlan(unsupported_config, cpu_context);
    Check(!unsupported_plan.IsExecutable(),
          "unknown loss and optimizer node types should fail executable preflight");
    Check(unsupported_plan.FatalBlockerSummary().find("loss_unsupported") !=
              std::string::npos,
          "fatal preflight should identify an unsupported loss");
    Check(unsupported_plan.FatalBlockerSummary().find("optimizer_unsupported") !=
              std::string::npos,
          "fatal preflight should identify an unsupported optimizer");

    auto metric_mismatch_config = dense_config;
    metric_mismatch_config.target.value_kind =
        cyxwiz::TargetValueKind::Continuous;
    const auto metric_mismatch_plan =
        cyxwiz::BuildExecutionPlacementPlan(metric_mismatch_config, cpu_context);
    Check(!metric_mismatch_plan.IsExecutable(),
          "continuous targets with classification loss should fail metric preflight");
    Check(metric_mismatch_plan.FatalBlockerSummary().find(
              "metrics_loss_target_contract_unsupported") !=
              std::string::npos,
          "fatal preflight should identify the loss/metric target mismatch");

    const auto* gru_embedding_placement = FindPlacement(gru_config, 3);
    Check(gru_embedding_placement != nullptr,
          "GRU graph should report Embedding placement");
    Check(gru_embedding_placement->node_type == "Embedding",
          "Embedding placement should name the layer");
    Check(gru_embedding_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "Embedding should be marked GPU-capable");
    Check(gru_embedding_placement->reason_code ==
              cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
          "Embedding should use the generic tensor placement reason");

    const auto* gru_placement = FindPlacement(gru_config, 4);
    Check(gru_placement != nullptr, "GRU placement entry should reference node 4");
    Check(gru_placement->node_type == "GRU", "GRU placement should name the layer");
    Check(gru_placement->expected_backend == "ArrayFire active backend",
          "GRU should run on the active ArrayFire device");
    Check(gru_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "GRU placement status should be gpu");
    Check(gru_placement->reason_code ==
              cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
          "GRU placement should use the ArrayFire tensor reason code");
    Check(gru_placement->declared_execution_mode == "staged_arrayfire",
          "recurrent placement should carry the declared staged_arrayfire "
          "execution mode");
    Check(gru_placement->explanation.find(
              "Declared execution mode: staged_arrayfire") !=
              std::string::npos,
          "recurrent placement explanation should name the declared mode");
    Check(gru_placement->explanation.find(
              std::string("Staged plan: ") +
              cyxwiz::RecurrentStagedArrayFirePlanName) != std::string::npos,
          "recurrent placement explanation should name the staged plan");
#ifdef CYXWIZ_HAS_NVIDIA_DNN_PROVIDER
    if (!cyxwiz::NeuralProviderRegistry::Instance().List().empty()) {
        Check(gru_placement->explanation.find("Native provider") !=
                  std::string::npos,
              "recurrent placement should record the native provider "
              "verdict when a provider is registered");
    }
#endif

    const auto* gru_dense_placement = FindPlacement(gru_config, 5);
    Check(gru_dense_placement != nullptr,
          "GRU graph should report Dense placement");
    Check(gru_dense_placement->node_type == "Dense",
          "Dense placement should name the layer");
    Check(gru_dense_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "Dense should be marked GPU-capable");

    auto lstm_config = CompileRecurrentGraph(gui::NodeType::LSTM, 8, false);
    Check(lstm_config.is_valid, "small LSTM placement graph should compile");
    Check(lstm_config.backend_placements.size() == 3,
          "LSTM graph should produce placement entries for Embedding, LSTM, Dense");
    const auto lstm_summary = lstm_config.SummarizeBackendPlacements();
    Check(lstm_summary.total == 3, "LSTM placement summary should count all entries");
    Check(lstm_summary.gpu == 3, "LSTM placement summary should count all layers as GPU");
    Check(lstm_summary.cpu == 0, "LSTM placement summary should have no CPU entries");

    const auto* lstm_placement = FindPlacement(lstm_config, 4);
    Check(lstm_placement != nullptr, "LSTM placement entry should reference node 4");
    Check(lstm_placement->node_type == "LSTM", "LSTM placement should name the layer");
    Check(lstm_placement->expected_backend == "ArrayFire active backend",
          "LSTM should run on the active ArrayFire device");
    Check(lstm_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "LSTM placement status should be gpu");
    Check(lstm_placement->reason_code ==
              cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
          "LSTM placement should use the ArrayFire tensor reason code");

    const auto* dense_placement = FindPlacement(lstm_config, 5);
    Check(dense_placement != nullptr &&
              dense_placement->status == cyxwiz::BackendPlacementStatus::Gpu &&
              dense_placement->declared_execution_mode == "direct_arrayfire",
          "Dense is placed on ArrayFire (direct execution)");

    cyxwiz::TrainingConfiguration unknown_config;
    cyxwiz::BackendPlacementEntry unknown_placement;
    unknown_placement.status = cyxwiz::BackendPlacementStatus::Unknown;
    unknown_config.backend_placements.push_back(unknown_placement);
    const auto unknown_summary = unknown_config.SummarizeBackendPlacements();
    Check(unknown_summary.total == 1,
          "unknown placement summary should count the entry");
    Check(unknown_summary.unknown == 1,
          "unknown placement summary should classify unknown status");
    Check(unknown_summary.HasNonGpu(),
          "unknown placement summary should be treated as non-GPU");
    Check(unknown_config.backend_placements.front().NeedsUserAttention(),
          "unknown placement should require user attention");

    auto unclassified_config = CompileUnclassifiedLayerGraph();
    Check(unclassified_config.is_valid,
          "unclassified layer graph should still compile");
    Check(unclassified_config.backend_placements.size() == 1,
          "unclassified graph should produce one backend placement");
    const auto* unclassified_placement =
        FindPlacement(unclassified_config, 8);
    Check(unclassified_placement != nullptr,
          "unclassified placement should reference TimeDistributed node");
    Check(unclassified_placement->node_type == "TimeDistributed",
          "unclassified placement should name the layer");
    Check(unclassified_placement->status == cyxwiz::BackendPlacementStatus::Gpu,
          "Rank-3 TimeDistributed should be ArrayFire-capable");
    Check(unclassified_placement->reason_code ==
              cyxwiz::BackendPlacementReason::ArrayFireTensorOpCapable,
          "Supported TimeDistributed should use the shared ArrayFire reason code");
    Check(!unclassified_placement->NeedsUserAttention(),
          "Supported TimeDistributed should not require compatibility attention");
    Check(!HasWarningText(unclassified_config,
              cyxwiz::BackendPlacementReason::TimeDistributedSequenceWrapper),
          "Supported TimeDistributed should not emit the obsolete wrapper warning");
    Check(unclassified_config.SummarizeBackendPlacements().unknown == 0,
          "Supported TimeDistributed should not count as unknown");

    TestRecurrentDropoutPlacement();
    TestSequenceLengthPlacement();
    TestCrossAttentionPlacement();
    cyxwiz::SetNeuralProvidersDisabledForTesting(false);
    TestKeyLengthProviders();
    TestCompileNeverEnumeratesDevices();
    TestNativeProviderSelectionPlacement();

    std::cout << "Recurrent backend placement tests passed\n";
    return 0;
}
